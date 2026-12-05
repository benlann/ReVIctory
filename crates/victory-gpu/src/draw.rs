//! Draws on the host GPU (decision 0007, step 3). A list keeps the state
//! the title sets for its draws (pipeline, descriptor heaps, root
//! arguments, vertex and index buffers, targets); each draw then brings the
//! host list up to date: the host pipeline and our root signature, the
//! user data the translated shaders read, the host copies of the buffers
//! and descriptors they read, and the states of the textures involved.
//! State the host keeps across draws (viewports, scissors, blend factor,
//! stencil reference, topology, targets) is set on the host list as the
//! title sets it.

use std::sync::atomic::{AtomicU64, Ordering};

use victory_shader::resource::RootIndexedView;
use victory_shader::{ResourceType, RootType, UsedResource};

use crate::descriptor::View;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::Interface;

use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::HostPipeline;

/// Shader interface metadata shared by every pipeline variant and draw.
pub(crate) struct TablePlan {
    groups: Vec<TableGroup>,
    // Direct entries can interleave slots. Preserve their declaration order
    // when recording resource reads, writes, and transitions.
    direct: Vec<(usize, usize)>,
}

struct TableGroup {
    slot: u8,
    has_cbv: bool,
    has_uav: bool,
    max_dword: u32,
    entries: Vec<UsedResource>,
    indexed: Vec<RootIndexedView>,
    // Descriptor number -> first declaration, matching the bind-time search.
    by_descriptor: Vec<(u32, usize)>,
    /// The descriptors whose first declaration is a constant buffer, in
    /// order: what a table's shape leaves out ([`State::tables`], templates).
    cbvs: Vec<u32>,
}

impl TablePlan {
    pub(crate) fn new(used: &[UsedResource], indexed: &[RootIndexedView]) -> Self {
        let mut slots: Vec<_> = used
            .iter()
            .filter(|u| u.root == RootType::Table)
            .map(|u| u.slot)
            .collect();
        slots.sort_unstable();
        slots.dedup();
        let mut groups: Vec<_> = slots
            .iter()
            .map(|&slot| TableGroup {
                slot,
                has_cbv: false,
                has_uav: false,
                max_dword: 0,
                entries: Vec::new(),
                by_descriptor: Vec::new(),
                cbvs: Vec::new(),
                indexed: indexed.iter().filter(|v| v.table_slot == slot).copied().collect(),
            })
            .collect();
        let mut direct = Vec::new();
        for &u in used.iter().filter(|u| u.root == RootType::Table) {
            let i = slots
                .binary_search(&u.slot)
                .expect("table slot collected from these declarations");
            let group = &mut groups[i];
            group.has_cbv |= u.kind == ResourceType::Cbv;
            group.has_uav |= u.kind == ResourceType::Uav;
            group.max_dword = group.max_dword.max(u.table_offset_dwords);
            direct.push((i, group.entries.len()));
            group
                .by_descriptor
                .push((u.table_offset_dwords / 8, group.entries.len()));
            group.entries.push(u);
        }
        for group in &mut groups {
            group.by_descriptor.sort_unstable();
            group.by_descriptor.dedup_by_key(|item| item.0);
            group.cbvs = group
                .by_descriptor
                .iter()
                .filter(|&&(_, i)| group.entries[i].kind == ResourceType::Cbv)
                .map(|&(d, _)| d)
                .collect();
        }
        Self { groups, direct }
    }
}

impl TableGroup {
    fn entry(&self, descriptor: u32) -> Option<&UsedResource> {
        let i = self
            .by_descriptor
            .binary_search_by_key(&descriptor, |item| item.0)
            .ok()?;
        Some(&self.entries[self.by_descriptor[i].1])
    }

    fn needs_snapshot(&self, heap: &crate::descriptor::Heap, host_count: u32, table: u64) -> bool {
        let index_at = |dword: u32| {
            table
                .checked_add(u64::from(dword) * 4)
                .and_then(|end| heap.index(end))
        };
        match index_at(self.max_dword) {
            Some(i) => i >= host_count,
            None => self
                .entries
                .iter()
                .any(|u| index_at(u.table_offset_dwords).is_some_and(|i| i >= host_count)),
        }
    }
}

/// A root argument as the title set it.
#[derive(Debug, Clone, Default)]
enum Root {
    #[default]
    None,
    /// A descriptor table's first descriptor (an address in a heap).
    Table(u64),
    Constants(Vec<u32>),
    /// A root view's GPU address.
    View(u64),
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct VertexView {
    address: u64,
    size: u32,
    stride: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct IndexView {
    address: u64,
    size: u32,
    format: u32,
}

/// Host states of a depth target, and of a texture shaders read.
const DEPTH_WRITE: u32 = 0x10;
const DEPTH_READ: u32 = 0x20;
const SHADER_RESOURCE: u32 = 0x40 | 0x80;

thread_local! {
    /// While a draw is prepared (`State::bind`, then its targets' states):
    /// the depth target the draw only tests (0: none, or one it writes),
    /// and whether a view its shaders read is of that same texture.
    static TESTED_DEPTH: std::cell::Cell<(usize, bool)> =
        const { std::cell::Cell::new((0, false)) };
    /// While a stage's tables are walked (`State::tables`): whether that
    /// stage's shader can store to buffers (`Translated::stores`).
    static STORES: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    /// While `State::early_textures` runs the texture pass: the
    /// milliseconds and the bytes that run may take, in place of the
    /// pass's own per frame.
    static PASS_BUDGET: std::cell::Cell<Option<(u64, u64, bool)>> = const { std::cell::Cell::new(None) };
    /// While it does so before a bake draw whose textures are known: the
    /// slots the run is for (`crate::bake`).
    static PASS_SLOTS: std::cell::RefCell<Option<Vec<u32>>> = const { std::cell::RefCell::new(None) };
}

/// The milliseconds of every frame the pass that uploads textures picked
/// by index takes before a shader that picks by index has asked for it
/// (`VICTORY_EARLY_TEXTURES_MS`, 12; 0: never, as before), and the
/// milliseconds it may take just before a draw of the title's decoration
/// bake (`VICTORY_BAKE_TEXTURES_MS`, 1500; 0: nothing special).
///
/// The pass ran only from the first world frame on, where it met some
/// 24,000 slots at once and needed 60-80 frames for them. The title bakes
/// its characters' skin and decorations into textures of its own while it
/// loads, 159-1,165 frames before that (runs 156-174), with a pixel shader
/// that picks its sources by index: whatever was not on the card then was
/// baked as nothing, once, for the run. On the console a texture is there
/// when its bytes are.
fn early_budgets() -> (u64, u64) {
    static MS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        let ms = |name: &str, default: u64| {
            std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(default)
        };
        (ms("VICTORY_EARLY_TEXTURES_MS", 12), ms("VICTORY_BAKE_TEXTURES_MS", 1500))
    })
}

/// Whether a draw of the title's bake finds the textures it picks by index
/// as title memory has them at that moment (`VICTORY_BAKE_EXACT=0`: as the
/// pass leaves them, as before). The pass looks at a slot whose memory was
/// written or mapped a frame or two later, by when the rest of it has
/// landed, and at one uploaded whole a few frames later again, for a title
/// that fills memory unnoticed: a bake in between took the bytes from before
/// (another texture's), and what it bakes stays: coloured specks all over
/// the waitress's face for the whole diner scene (run n01), none in other
/// runs. So the pass ahead of a bake takes those slots too, and its uploads
/// wait for title memory that is being remapped (`crate::texture` `BAKING`).
const fn bake_exact() -> bool {
    true
}

/// Whether a texture found changed since its upload by a look is looked at
/// again in the next frame (`VICTORY_RECHECK_SOON=0`: after four, as
/// before).
fn recheck_soon() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RECHECK_SOON").is_none_or(|v| v != "0"))
}

/// Frames ahead the pass before a bake takes slots from that are due only
/// then ([`bake_exact`]): those of notices (1 and 2), and the first looks
/// again ([`RECHECK_FRAMES`]), these at the frame's first bake alone (a
/// look reads 48 KiB, and a frame bakes up to sixteen times).
const BAKE_AHEAD: [u64; 2] = [12, 2];

/// What [`crate::descriptor::host::HostHeap::texture_news`] said when the
/// pass before a bake last served all there was, plus one (0: it did not):
/// until something is new, the next bakes of the frame need no pass.
static BAKE_SERVED: AtomicU64 = AtomicU64::new(0);

/// The pixel shaders of the title's decoration bake whose draws upload the
/// textures they sample ahead (`crate::bake`): the title's
/// `PS_BakeDecorations_*` and the `PS_DecorationBlend_*` variants that were
/// known when the list was written, by the first 16 hex digits of their hash
/// as the frame listings print it. They draw into a 256x256 corner of
/// 2048x2048 targets and name no texture in a table.
pub(crate) const DECORATION_BAKE_PIXEL_SHADERS: [&str; 4] =
    ["c0a7fe77b1862e10", "0d1575a396dfe513", "b7cfd8dda91ebb6b", "280967ad158cee0b"];

/// The pixel shaders whose draws write targets that later passes and frames
/// read, so a draw with one dropped while its pipeline is being made loses
/// that work for good (`crate::pipeline::lasting`): the decoration bake and
/// the one-time passes, by the first 16 hex digits of their hash as the frame
/// listings print it. Dropped once, their targets stay zeroed: black skin,
/// crushed interiors, broken hair lighting.
///
/// Ported from gamingwithhomie/larp commit c048b3a (GPL-3.0-or-later), which
/// added the two `PS_DecorationBlend_*` variants and the one-time env BRDF /
/// area light / hair phase LUT passes (`e4d137db`) to its one list. LARP uses
/// that list only for its lasting check; ours also picks the draws that upload
/// their textures ahead ([`DECORATION_BAKE_PIXEL_SHADERS`]), so the two stay
/// apart here: the LUT passes name no texture in a table. The names are the
/// title's own, from `known-shaders.bin` of this build.
pub(crate) const BAKE_PIXEL_SHADERS: [&str; 12] = [
    // PS_BakeDecorations_*
    "c0a7fe77b1862e10",
    // PS_DecorationBlend_* (one-time character decoration passes, #335)
    "0d1575a396dfe513",
    "b7cfd8dda91ebb6b",
    "280967ad158cee0b",
    "fcee612943c008e0", // PS_DecorationBlend_0011_ff00f5de
    "d126bcae5d5d8d26", // PS_DecorationBlend_0000_ff00f5de
    // One-time env BRDF / area light / hair phase LUT integration (e4d137db, #335):
    // dropped once, these targets stay zeroed (black skin, crushed interiors).
    "a467d848ace5810d", // PS_IntegrateEnvBRDF
    "8992ac65c3b6b5eb", // PS_IntegrateEnvBRDF_Beckmann
    "f9b6e2728e0628b0", // PS_IntegrateEnvBRDF_ThinFilm
    "1b86ffadd1d70850", // PS_IridescenceSpectralIntegration
    "8919e24c5ce2816a", // PS_AreaLightIlluminance
    "2a0d503ba0532798", // PS_AnisotropicPhaseFunction
];

/// Since the start: early runs of the texture pass, and those of them
/// made for a bake draw.
pub(crate) static EARLY_TEXTURE_PASSES: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Whether a buffer range a shader names through an unordered access view
/// is given to shaders as written (snapshot before the submission, compare
/// and write back after) only if that shader's code can store to buffers.
/// The title binds buffers its shaders only read through such views, and
/// every range declared costs a snapshot and a compare of its bytes: 3.97
/// GB a frame in 31 submissions, 0.49 s of snapshots and 0.28 s of
/// comparing (run 28). On by default; `VICTORY_WRITE_SKIP=0` declares
/// every such range, as before.
const fn write_skip() -> bool {
    true
}

/// A run of indirect records clamped in one pass ([`windows`]): the host
/// copy they came from (its number), their kind and stride, the offset of
/// the first in that copy, how many, and the list's scratch buffer that
/// holds them clamped, record `i` at `i * step`.
#[derive(Clone)]
struct Window {
    copy: u64,
    kind: u32,
    stride: u32,
    /// How far apart the records are in the copy, and in the scratch
    /// buffer: what the title walks them by ([`windows`]).
    step: u32,
    base: u64,
    records: u32,
    scratch: ID3D12Resource,
}

/// The most records clamped in one pass ([`windows`]).
const WINDOW_MOST: u64 = 64;

/// Whether indirect draws that read record after record of one argument
/// buffer are clamped a window at a time (`VICTORY_INDIRECT_WINDOW=1`; off
/// by default).
///
/// The title issues its mesh draws one record per call, each from the next
/// slot of the same argument buffer: 3,460 a frame in gameplay, and before
/// each our clamp ran as a compute dispatch of its own between two waits,
/// so the card went from drawing to compute and back for every record. In
/// the timing run of the lit scene (run 79) a shadow draw of next to
/// nothing cost 14-16 microseconds, 4,126 records a frame.
///
/// With the switch, when a draw asks for a record a short step after the
/// one drawn before, the clamp takes that record and the ones that step
/// apart after it (16, then twice as many each time, [`WINDOW_MOST`] at
/// most, never past the buffer) into
/// the list's scratch buffer in one pass, and the draws that follow read
/// their record there with no pass of ours and no barrier (the scratch
/// buffer stays readable as arguments until the next clamp), until one of
/// these: a compute
/// dispatch, a direct draw, an indirect call with a count buffer or more
/// than one record, a draw whose shaders can store to buffers, a record
/// outside the window, another host list.
///
/// The step is the one the title is seen to take, not the stride its
/// command signature names: it draws one record a call, for which the
/// stride means nothing, and the title names 12 bytes (the three
/// words of a mesh dispatch) for records it keeps 32 bytes apart (2,173 of
/// a frame's 3,349 mesh records in run 87's listed frame; 283 are 16
/// apart, which ends a window). Walked by the named stride the window
/// never opened: run 87, with the switch, still clamped 5,068 records a
/// frame one at a time.
///
/// What it costs the guard against garbage records: nothing against a
/// hang (every record is bounded as before and charged to the list's
/// budget as before), but the budget is charged when a window is clamped,
/// so also for records of the window's tail that are never drawn. Those
/// hold garbage in this title (slots of all ones: run 93 spent lists'
/// budgets on them and emptied the draws after), so in a window a record
/// that asks for more than can run is left empty and charges nothing
/// (`crate::indirect::bound_ahead`); a tail record that looks real is
/// charged what it asks, a few thousand of 2^27. And arguments the title's CPU side changes are seen as
/// before, at the next submission.
const fn windows() -> bool {
    true
}

/// Whether indirect executions read the title's arguments directly, without
/// the clamp pass (`VICTORY_INDIRECT_CLAMP`: `0` or `off` always, `auto` once
/// past frame 120; `1`, `on` or unset: never, every card).
///
/// Direct execution saves the clamp dispatches and their scratch barriers,
/// but the clamp pass also bounds the records and is the full wait between
/// the commands that write the arguments and the execution that reads them.
/// Without it (AMD's default from f6c1302 until this; NVIDIA kept the clamp)
/// the water surface on an RX 9070 XT kept older frames' waves in blocks that
/// trailed behind a moving camera; `VICTORY_INDIRECT_CLAMP=1` alone cleared
/// it. Which of the two the water needs is not known yet.
fn indirect_clamp_skip() -> bool {
    static MODE: std::sync::OnceLock<ClampMode> = std::sync::OnceLock::new();
    match *MODE.get_or_init(|| clamp_mode(std::env::var("VICTORY_INDIRECT_CLAMP").ok().as_deref())) {
        ClampMode::Never => true,
        ClampMode::AfterStartup => crate::frame::current() > 120,
        ClampMode::Always => false,
    }
}

/// When indirect arguments are clamped ([`indirect_clamp_skip`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ClampMode {
    Always,
    AfterStartup,
    Never,
}

/// The clamp mode `VICTORY_INDIRECT_CLAMP` asks for: always, unless named.
fn clamp_mode(setting: Option<&str>) -> ClampMode {
    match setting.map(str::trim) {
        Some("0") | Some("off") => ClampMode::Never,
        Some("auto") => ClampMode::AfterStartup,
        _ => ClampMode::Always,
    }
}

#[cfg(test)]
mod clamp_tests {
    use super::{ClampMode, clamp_mode};

    /// Unset clamps on every card: skipping it lost the water's tile lists
    /// on AMD.
    #[test]
    fn arguments_are_clamped_unless_asked_not_to() {
        assert_eq!(clamp_mode(None), ClampMode::Always);
        assert_eq!(clamp_mode(Some("1")), ClampMode::Always);
        assert_eq!(clamp_mode(Some("on")), ClampMode::Always);
        assert_eq!(clamp_mode(Some("other")), ClampMode::Always);
        assert_eq!(clamp_mode(Some(" auto ")), ClampMode::AfterStartup);
        assert_eq!(clamp_mode(Some("0")), ClampMode::Never);
        assert_eq!(clamp_mode(Some("off")), ClampMode::Never);
    }
}

/// Which in-place indirect executions are clamped alone, outside any batch
/// (`VICTORY_IN_PLACE_ALONE`): off (`none` / `0` / unset) by default until
/// verified in visual A/B; `shadow` clamps only the title's ray-traced shadow
/// and trace dispatches alone; `dispatch` clamps every in-place dispatch alone;
/// `all` clamps every in-place indirect draw/dispatch alone.
///
/// A batch's clamp is recorded where the batch opens, before the commands
/// between it and the execution that reads the record. An in-place argument
/// buffer is backed by title memory: a culling or sun-shadow pass recorded
/// between the batch open and the dispatch can write the record the dispatch
/// should read, leaving the batched scratch with a stale or empty record on
/// triple-buffered argument buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InPlaceAlone {
    None,
    Shadow,
    Dispatch,
    All,
}

/// Parses `VICTORY_IN_PLACE_ALONE` (trimmed, case-insensitive). Defaults to
/// [`InPlaceAlone::None`] (opt-in) when unset, empty, `0`, `none`, `off`, or
/// unrecognized.
fn in_place_alone_mode(setting: Option<&str>) -> InPlaceAlone {
    match setting.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        Some("shadow") => InPlaceAlone::Shadow,
        Some("dispatch") => InPlaceAlone::Dispatch,
        Some("all") => InPlaceAlone::All,
        _ => InPlaceAlone::None,
    }
}

/// Cached `VICTORY_IN_PLACE_ALONE` mode for this process.
fn in_place_alone() -> InPlaceAlone {
    static MODE: std::sync::OnceLock<InPlaceAlone> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let set = std::env::var("VICTORY_IN_PLACE_ALONE").ok();
        let mode = in_place_alone_mode(set.as_deref());
        if mode != InPlaceAlone::None {
            let label = match mode {
                InPlaceAlone::None => "none",
                InPlaceAlone::Shadow => "shadow",
                InPlaceAlone::Dispatch => "dispatch",
                InPlaceAlone::All => "all",
            };
            tracing::info!(
                mode = label,
                "in-place indirect executions clamped alone (VICTORY_IN_PLACE_ALONE)"
            );
        }
        mode
    })
}

/// The shaders of the title's ray-traced shadow and trace passes (1.0.2.1),
/// by the first 16 hex digits of their hashes. They are the in-place
/// dispatches whose records a later pass writes before a batch clamp runs.
const RT_TRACE_SHADERS: [&str; 5] = [
    "0873f80dd84a3c5c",
    "e8c962358d862e3f",
    "afeea48bbb9913ad",
    "a1b20bc47e3c9597",
    "17829ac71aab4e8d",
];

/// Whether an indirect execution of `kind` (PC kind 2 is a compute dispatch)
/// with `in_place` arguments and compute shader `hash` is clamped alone under
/// `mode`.
fn in_place_alone_for(mode: InPlaceAlone, kind: u32, in_place: bool, hash: Option<&str>) -> bool {
    if !in_place {
        return false;
    }
    match mode {
        InPlaceAlone::None => false,
        InPlaceAlone::Shadow => kind == 2 && hash.is_some_and(|h| RT_TRACE_SHADERS.contains(&h)),
        InPlaceAlone::Dispatch => kind == 2,
        InPlaceAlone::All => true,
    }
}

/// Routing outcome for [`resolve_in_place_alone`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IndirectRoute {
    /// Bypass direct execution, batching, and windowing; clear open batch and
    /// window state so single-record `bound_split` runs right before execution.
    Alone,
    /// Follow the normal direct / batch / window routing.
    Normal,
}

/// Applies the `VICTORY_IN_PLACE_ALONE` rule to the open `batch` and `window`
/// slots, returning whether the call must be clamped alone.
fn resolve_in_place_alone<B, W>(
    mode: InPlaceAlone,
    kind: u32,
    in_place: bool,
    hash: Option<&str>,
    batch: &mut Option<B>,
    window: &mut Option<W>,
) -> IndirectRoute {
    if mode != InPlaceAlone::None && in_place_alone_for(mode, kind, in_place, hash) {
        *batch = None;
        *window = None;
        IndirectRoute::Alone
    } else {
        IndirectRoute::Normal
    }
}

/// Targeted in-place indirect executions clamped alone (`VICTORY_IN_PLACE_ALONE`)
/// since startup (zero hot-path overhead when off).
static IN_PLACE_ALONE_COUNT: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
mod in_place_alone_tests {
    use super::{
        InPlaceAlone, IndirectRoute, RT_TRACE_SHADERS, in_place_alone_for, in_place_alone_mode,
        resolve_in_place_alone,
    };

    #[test]
    fn in_place_alone_mode_parses_settings_with_off_default() {
        assert_eq!(in_place_alone_mode(None), InPlaceAlone::None);
        assert_eq!(in_place_alone_mode(Some("")), InPlaceAlone::None);
        assert_eq!(in_place_alone_mode(Some("   ")), InPlaceAlone::None);
        assert_eq!(in_place_alone_mode(Some("0")), InPlaceAlone::None);
        assert_eq!(in_place_alone_mode(Some("off")), InPlaceAlone::None);
        assert_eq!(in_place_alone_mode(Some("none")), InPlaceAlone::None);
        assert_eq!(in_place_alone_mode(Some("NONE")), InPlaceAlone::None);
        assert_eq!(in_place_alone_mode(Some("shadow")), InPlaceAlone::Shadow);
        assert_eq!(in_place_alone_mode(Some("SHADOW")), InPlaceAlone::Shadow);
        assert_eq!(in_place_alone_mode(Some("  Shadow  ")), InPlaceAlone::Shadow);
        assert_eq!(in_place_alone_mode(Some("dispatch")), InPlaceAlone::Dispatch);
        assert_eq!(in_place_alone_mode(Some("DISPATCH")), InPlaceAlone::Dispatch);
        assert_eq!(in_place_alone_mode(Some("all")), InPlaceAlone::All);
        assert_eq!(in_place_alone_mode(Some(" ALL ")), InPlaceAlone::All);
        assert_eq!(in_place_alone_mode(Some("changed")), InPlaceAlone::None);
        assert_eq!(in_place_alone_mode(Some("unknown")), InPlaceAlone::None);
    }

    #[test]
    fn in_place_alone_shadow_matches_only_five_rt_trace_dispatches_in_place() {
        for hash in RT_TRACE_SHADERS {
            assert!(in_place_alone_for(InPlaceAlone::Shadow, 2, true, Some(hash)));
            // Non-in-place host copies must stay batched.
            assert!(!in_place_alone_for(InPlaceAlone::Shadow, 2, false, Some(hash)));
            // Non-dispatch kinds (draw=0, indexed=1, mesh=10) must not trigger.
            assert!(!in_place_alone_for(InPlaceAlone::Shadow, 0, true, Some(hash)));
            assert!(!in_place_alone_for(InPlaceAlone::Shadow, 1, true, Some(hash)));
            assert!(!in_place_alone_for(InPlaceAlone::Shadow, 10, true, Some(hash)));
            // Default None mode never triggers even for verified hashes.
            assert!(!in_place_alone_for(InPlaceAlone::None, 2, true, Some(hash)));
        }
        assert!(!in_place_alone_for(InPlaceAlone::Shadow, 2, true, Some("0000000000000000")));
        assert!(!in_place_alone_for(InPlaceAlone::Shadow, 2, true, Some("a1b20bc47e3c9598")));
        assert!(!in_place_alone_for(InPlaceAlone::Shadow, 2, true, None));
    }

    #[test]
    fn in_place_alone_dispatch_and_all_modes() {
        assert!(in_place_alone_for(InPlaceAlone::Dispatch, 2, true, None));
        assert!(in_place_alone_for(InPlaceAlone::Dispatch, 2, true, Some("deadbeefcafebabe")));
        assert!(!in_place_alone_for(InPlaceAlone::Dispatch, 2, false, Some("deadbeefcafebabe")));
        assert!(!in_place_alone_for(InPlaceAlone::Dispatch, 0, true, None));
        assert!(!in_place_alone_for(InPlaceAlone::Dispatch, 1, true, None));
        assert!(!in_place_alone_for(InPlaceAlone::Dispatch, 10, true, None));

        for kind in [0, 1, 2, 10] {
            assert!(in_place_alone_for(InPlaceAlone::All, kind, true, None));
            assert!(!in_place_alone_for(InPlaceAlone::All, kind, false, None));
        }
    }

    #[test]
    fn producer_after_batch_then_target_dispatch_clears_batch_and_avoids_stale_scratch() {
        // Open batch + window from earlier indirect work.
        let mut batch = Some("batched_scratch");
        let mut window = Some("window_scratch");

        // Unrelated producer dispatch runs after the batch opened: keeps batching.
        let producer = resolve_in_place_alone(
            InPlaceAlone::Shadow,
            2,
            true,
            Some("1111111111111111"),
            &mut batch,
            &mut window,
        );
        assert_eq!(producer, IndirectRoute::Normal);
        assert_eq!(batch, Some("batched_scratch"));
        assert_eq!(window, Some("window_scratch"));

        // Target RT shadow dispatch with in-place args: clears batch and window
        // so stale batched scratch cannot be reused and bound_split runs alone.
        let target = resolve_in_place_alone(
            InPlaceAlone::Shadow,
            2,
            true,
            Some("a1b20bc47e3c9597"),
            &mut batch,
            &mut window,
        );
        assert_eq!(target, IndirectRoute::Alone);
        assert_eq!(batch, None);
        assert_eq!(window, None);

        // Same target hash backed by a host copy (not in-place) keeps batching.
        let mut host_batch = Some("host_scratch");
        let mut host_window = Some("host_window");
        let host_copy = resolve_in_place_alone(
            InPlaceAlone::Shadow,
            2,
            false,
            Some("a1b20bc47e3c9597"),
            &mut host_batch,
            &mut host_window,
        );
        assert_eq!(host_copy, IndirectRoute::Normal);
        assert_eq!(host_batch, Some("host_scratch"));
        assert_eq!(host_window, Some("host_window"));

        // Default off mode leaves batching untouched even for targeted hashes.
        let mut off_batch = Some("off_scratch");
        let mut off_window = Some("off_window");
        let off = resolve_in_place_alone(
            InPlaceAlone::None,
            2,
            true,
            Some("a1b20bc47e3c9597"),
            &mut off_batch,
            &mut off_window,
        );
        assert_eq!(off, IndirectRoute::Normal);
        assert_eq!(off_batch, Some("off_scratch"));
        assert_eq!(off_window, Some("off_window"));
    }
}

/// Indirect executions of one record are clamped in batches
/// (`crate::indirect::batch`, stage 2: a dispatch does not end the batch
/// before the title waits for it via a barrier/pipeline sync or draws).
///
/// The widest table (in slots) copied when recorded for its unordered
/// access views (`VICTORY_SNAPSHOT_UAV_TABLES`).
const UAV_SNAPSHOT_MOST: u32 = 256;

/// Tables copied when recorded for their unordered access views, since the
/// start.
static UAV_SNAPSHOTS: AtomicU64 = AtomicU64::new(0);

/// The records clamped by the pass opened last ([`batches`]).
struct Batch {
    table: crate::indirect::batch::Table,
    scratch: ID3D12Resource,
    /// Dispatches since, which may have written arguments
    /// (`VICTORY_INDIRECT_BATCH=2`).
    wrote: bool,
}

/// The host copies arguments were read from last: what a batch opens with,
/// as the executions after the first may read theirs from another one.
static ARGUMENT_COPIES: std::sync::Mutex<Vec<std::sync::Weak<crate::shadow::Shadow>>> = std::sync::Mutex::new(Vec::new());

/// [`ARGUMENT_COPIES`] that live, and `first` put in front of them.
fn argument_copies(first: &std::sync::Arc<crate::shadow::Shadow>) -> Vec<(u64, ID3D12Resource)> {
    let mut copies = ARGUMENT_COPIES.lock().unwrap_or_else(|e| e.into_inner());
    let live: Vec<_> = copies.iter().filter_map(std::sync::Weak::upgrade).filter(|s| s.id() != first.id()).collect();
    *copies = std::iter::once(first)
        .chain(&live)
        .take(crate::indirect::batch::Shape::current().sources)
        .map(std::sync::Arc::downgrade)
        .collect();
    live.iter().map(|s| (s.id(), s.buffer.clone())).collect()
}

/// What one title list has set, and what its host list was last given.
#[derive(Default)]
pub(crate) struct State {
    pipeline: usize,
    /// The pixels of each 2x2 quad the title's sample mask keeps (`OMSetSampleMaskX`,
    /// [`State::set_sample_mask`]), when it leaves some out: draws then take their pipeline's
    /// masked twin (`crate::pipeline::host_pipeline_masked`). `None`: every pixel.
    pixel_mask: Option<u32>,

    /// View heap, sampler heap.
    heaps: [usize; 2],
    graphics: Vec<Root>,
    compute: Vec<Root>,
    vertex: [VertexView; 32],
    index: IndexView,
    /// Bound render target and depth resources, for their host states.
    targets: Vec<usize>,
    depth: usize,
    /// The host state the bound depth view needs ([`depth_state`]).
    depth_state: u32,
    /// `(list.epoch(), effective_depth_state)` when bound RTVs and DSV were
    /// last transitioned in `prepare_with` (avoids redundant per-draw mutex
    /// lookups when targets and list epoch are unchanged).
    targets_ready: Option<(u64, u32)>,
    /// The title's primitive topology (the host's may differ).
    topology: u32,
    /// What the title set that goes straight onto the host list, kept for
    /// the host list that continues this one after a cut ([`State::replay`]):
    /// whether a topology was set, the render target and depth handles, the
    /// viewports, the scissors, the blend factor and the stencil reference.
    topology_set: bool,
    target_handles: Vec<u64>,
    depth_handle: u64,
    targets_set: bool,
    /// The render target views and the depth view the host list has, once
    /// it has any ([`State::set_targets`]): per view the host texture (0:
    /// a null view) and what its descriptor says.
    host_targets: Option<(Few<TargetKey, 8>, Option<TargetKey>)>,
    viewports: Vec<D3D12_VIEWPORT>,
    scissors: Vec<RECT>,
    blend: Option<[f32; 4]>,
    stencil: Option<u32>,
    depth_bounds: Option<[f32; 2]>,
    /// Fixed-function state last sent to the host list (`bind_cache`).
    host_topology: Option<u32>,
    host_viewports_set: bool,
    host_scissors_set: bool,
    host_blend_set: bool,
    host_stencil_set: bool,
    host_depth_bounds_set: bool,
    /// The indirect records clamped last, if later draws may still read
    /// them ([`windows`]).
    window: Option<Window>,
    /// `HostList::use_id()` when `window` was last validated.
    window_list_id: u64,
    /// The records clamped in a batch, if later executions may still read
    /// them ([`batches`]).
    batch: Option<Batch>,
    /// `HostList::use_id()` when `batch` was last validated.
    batch_list_id: u64,
    /// `HostList::use_id()` and strides GPU VA already registered by
    /// `State::heap_buffers` (skips locking `list.deferred` on every draw).
    heap_buffers_done: std::cell::Cell<(u64, u64)>,
    /// The user data bound last, of the last stage that has some (for the
    /// report of a removed device, `crate::host::indirects`).
    #[cfg(feature = "diagnostics")]
    user: Vec<u32>,
    /// The tables the last bind made afresh for a program the stand-in for
    /// the indirect light follows (`crate::ambient`): root parameter, bytes
    /// into the view heap.
    ambient_tables: Vec<(u8, u32)>,
    /// The same for a watched program (`crate::watchdraw`).
    #[cfg(feature = "diagnostics")]
    watch_tables: Vec<(u8, u32)>,
    /// What the host list has: pipeline, root signature, heaps.
    host_pipeline: usize,
    /// Graphics, compute.
    host_roots: [usize; 2],
    host_heaps: [usize; 2],
    host_heaps_set: bool,
    /// Tables made afresh in this list: (table, slot count, contents) â†’ first
    /// dynamic slot.
    fresh_tables: std::collections::HashMap<(u64, u32, u64), FreshTable, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// Which of the parts the list is cut into at its waits
    /// ([`State::replay`]) records now.
    part: u32,
    /// The dynamic slots the list holds: title heap, first, count; given
    /// back when the list has run, is reset or released.
    dynamic: Vec<(usize, u32, u32)>,
    /// Per-list 32-slot dynamic descriptor slab under `VICTORY_NVIDIA`:
    /// `(title heap, next_slot, remaining)` so small tables sub-allocate
    /// without hitting the global heap lock or pinning 1024-slot chunks.
    dyn_slab: (usize, u32, u32),
    /// Root SRVs bound as one-view tables in this list: (title heap, title
    /// address; 0 for none) â†’ dynamic slot, and the host copy the slot
    /// shows: later draws of the list bring that one up to date, whatever
    /// copy the address would find by then (`shadow.rs` `tails`).
    root_srv_slots: std::collections::HashMap<(usize, u64), RootSlot, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// Root UAVs bound as one-view tables in this list, likewise.
    root_uav_slots: std::collections::HashMap<(usize, u64), RootSlot, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// The list ran and its dynamic slots were given back.
    tables_gone: bool,
    /// This recording, for [`crate::descriptor::host::HostHeap::make_listed`]
    /// (0: it has none yet).
    recording: u64,
    /// [`State::bind`] binds again from the start, after a pass of ours
    /// recorded in the middle of it took the title's state.
    rebinding: bool,
    /// The table entries [`readable`] went through in this list
    /// ([`State::entry_readable`], [`memo_on`]).
    entries_ready: EntriesReady,
    /// The vertex buffers the host list was given last: the input slots the
    /// pipeline read, the title's views in them, and when.
    host_vertex: Option<(u32, [VertexView; 32], MemoStamp)>,
    /// The index buffer the host list was given last, and when.
    host_index: Option<(IndexView, MemoStamp)>,
    /// Root views [`root_view`] brought up to date in this list: title
    /// address, whether a shader resource view, when, the host address and
    /// the bytes.
    root_views: Vec<(u64, bool, MemoStamp, u64, u64)>,
    /// What the host list holds in each root parameter of our root
    /// signatures, graphics and compute ([`HostArgs`]).
    host_args: [HostArgs; 2],
    /// The resources its fresh tables show (`crate::descriptor::host::Held`).
    held: crate::descriptor::host::Held,
    /// Its dynamic slots made so: made null before they are given back.
    nulled: Vec<(usize, u32, u32)>,
    /// Tables made afresh in it, found made already, unused, and tables with
    /// constant buffers that kept the title's slots (renderer port 5).
    table_counts: [u64; 4],
}

impl Drop for State {
    fn drop(&mut self) {
        self.let_go_held();
    }
}

impl State {
    /// Before its dynamic slots are given back: those its tables made so are
    /// made null, and what they showed is let go once the submissions
    /// running now have finished (`crate::descriptor::host::Held`).
    ///
    /// Then its dynamic slots are given back. With slots to make null, all
    /// of it goes to `victory-later` in that order (nulls, slots given back,
    /// what they showed retired): on the landing thread it was a fifth of
    /// that thread's time, and without the nulls a slot given back showed
    /// freed memory to a shader that picks a slot by a wrong index (the
    /// device loss of session n02, `HostHeap::constant_at`).
    fn let_go_held(&mut self) {
        crate::descriptor::host::list_views_done(self.recording);
        let started = std::time::Instant::now();
        let had = !self.nulled.is_empty() || !self.held.is_empty();
        self.dyn_slab = (0, 0, 0);
        let nulled = std::mem::take(&mut self.nulled);
        let dynamic = std::mem::take(&mut self.dynamic);
        let held = std::mem::take(&mut self.held);
        if nulled.is_empty() {
            crate::descriptor::release_dynamic_batch(&dynamic);
            if !held.is_empty() {
                crate::host::retire(held);
            }
        } else {
            struct Sent(crate::descriptor::host::Held);
            // SAFETY: D3D12 objects are free-threaded; each is let go once.
            unsafe impl Send for Sent {}
            let held = Sent(held);
            dyn_release_later(move || {
                let held = held;
                crate::descriptor::null_dynamic_batch(nulled);
                crate::descriptor::release_dynamic_batch(&dynamic);
                if !held.0.is_empty() {
                    crate::host::retire(held.0);
                }
            });
        }
        if had {
            LET_GO_MICROS.fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        let counts = std::mem::take(&mut self.table_counts);
        for (total, c) in TABLE_COUNTS.iter().zip(counts).filter(|&(_, c)| c > 0) {
            total.fetch_add(c, Ordering::Relaxed);
        }
    }
}

/// Dedicated worker for nulling and releasing dynamic descriptor slots
/// (`State::let_go_held`) so completed lists never sit behind 100-250 ms VRAM
/// sweeps or COM drops on `victory-later` and starve the dynamic descriptor
/// ring on any GPU (AMD or NVIDIA).
struct DynReleaseQueue {
    jobs: std::sync::Mutex<std::collections::VecDeque<Box<dyn FnOnce() + Send>>>,
    wake: std::sync::Condvar,
    pending: AtomicU64,
}

static DYN_RELEASE: std::sync::OnceLock<std::sync::Arc<DynReleaseQueue>> = std::sync::OnceLock::new();

fn dyn_release_queue() -> &'static std::sync::Arc<DynReleaseQueue> {
    DYN_RELEASE.get_or_init(|| {
        let queue = std::sync::Arc::new(DynReleaseQueue {
            jobs: std::sync::Mutex::new(std::collections::VecDeque::new()),
            wake: std::sync::Condvar::new(),
            pending: AtomicU64::new(0),
        });
        let q = queue.clone();
        let _ = std::thread::Builder::new().name("victory-dyn-release".into()).spawn(move || loop {
            let job = {
                let mut jobs = q.jobs.lock().unwrap_or_else(|e| e.into_inner());
                while jobs.is_empty() {
                    jobs = q.wake.wait(jobs).unwrap_or_else(|e| e.into_inner());
                }
                jobs.pop_front()
            };
            if let Some(job) = job {
                job();
                q.pending.fetch_sub(1, Ordering::Release);
            }
        });
        queue
    })
}

fn dyn_release_later(job: impl FnOnce() + Send + 'static) {
    let q = dyn_release_queue();
    q.pending.fetch_add(1, Ordering::AcqRel);
    q.jobs.lock().unwrap_or_else(|e| e.into_inner()).push_back(Box::new(job));
    q.wake.notify_one();
}

/// Waits for all queued dynamic-slot release batches to finish so
/// `take_dynamic` sees every slot from settled submissions before giving up.
fn drain_dyn_releases() {
    let Some(q) = DYN_RELEASE.get() else {
        return;
    };
    if q.pending.load(Ordering::Acquire) == 0 {
        return;
    }
    let done = std::sync::Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
    let signal = done.clone();
    dyn_release_later(move || {
        *signal.0.lock().unwrap_or_else(|e| e.into_inner()) = true;
        signal.1.notify_all();
    });
    let mut finished = done.0.lock().unwrap_or_else(|e| e.into_inner());
    while !*finished {
        finished = done.1.wait(finished).unwrap_or_else(|e| e.into_inner());
    }
}

/// Tables made afresh, found made already in their list, unused, and with
/// constant buffers kept direct (renderer port 5), since the last line
/// ([`State::let_go_held`], [`memo_line`]).
static TABLE_COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Microseconds spent making lists' slots null and letting go of what they
/// held, since the last line ([`State::let_go_held`]).
static LET_GO_MICROS: AtomicU64 = AtomicU64::new(0);

impl State {
    /// The list's submission has run (submissions are waited for): the
    /// dynamic slots its tables were made in are given back, not kept
    /// until the title resets the list. A frame of the opening cutscene
    /// asks for 12,500 tables; held until the resets they ran the 131,072
    /// slots out, and up to 4,900 draws a frame went without their tables.
    /// shortcut: a list the title runs a second time without a reset then
    /// reads slots others may have taken (logged once).
    pub(crate) fn tables_done(&mut self) {
        if self.tables_gone && self.dynamic.is_empty() {
            return;
        }
        if self.tables_gone {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("a list ran again after its descriptor tables were given back"));
        }
        self.let_go_held();
        // (Freed on `victory-later`: a frame's tables freed one by one were a
        // tenth of the landing thread's time.)
        let room = self.fresh_tables.len();
        let tables = std::mem::replace(
            &mut self.fresh_tables,
            std::collections::HashMap::with_capacity_and_hasher(room, Default::default()),
        );
        crate::host::later(move || drop(tables));
        self.recording = 0;
        self.root_srv_slots.clear();
        self.root_uav_slots.clear();
        self.entries_ready.clear();
        self.root_views.clear();
        self.tables_gone = true;
    }
}

/// An experiment on the title's scissor rectangles (`VICTORY_SCISSOR_TEST=full`):
/// they are all widened to the whole target. The title's room at
/// the start of the prologue lost its walls in five runs of seven, and in
/// those runs the player's body and the world outside were cut by one
/// rectangle around the window (run 85, frame 2046): one run with this on
/// says whether the walls are drawn and cut away by such a rectangle, or
/// not drawn at all. Off by default: a rectangle the title sets is part of
/// its picture.
fn scissor_test() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_SCISSOR_TEST").as_deref() == Ok("full"))
}

/// An experiment on mesh draws (`VICTORY_MESH_TEST`): 1 for `skip` (none
/// is issued), 2 for `scissor` (each runs its shaders but rasterises one
/// pixel), 0 otherwise. It tells a card hung by a mesh shader from one hung
/// by what the shader's triangles cover.
fn mesh_test() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_MESH_TEST").as_deref() {
        Ok("skip") => 1,
        Ok("scissor") => 2,
        _ => 0,
    })
}

/// `VICTORY_MESH_TEST=keep:<hex digits>[:<hex digits>]`: only the mesh
/// draws whose mesh shader's hash ends in one of the first digits (and
/// whose digit before it is one of the second, if given) are issued: a
/// search for the shaders that stop the card.
fn mesh_kept(pipeline: usize) -> bool {
    static KEEP: std::sync::OnceLock<Option<(String, String)>> = std::sync::OnceLock::new();
    let Some((last, before)) = KEEP.get_or_init(|| {
        let value = std::env::var("VICTORY_MESH_TEST").ok()?;
        let mut parts = value.strip_prefix("keep:")?.split(':');
        Some((parts.next()?.to_owned(), parts.next().unwrap_or("").to_owned()))
    }) else {
        return true;
    };
    let Some(p) = crate::pipeline::host_pipeline(pipeline as This) else {
        return true;
    };
    let Some(at) = p.name.find("mesh ") else {
        return true;
    };
    let hash = p.name[at + 5..].as_bytes();
    if hash.len() < 16 {
        return true;
    }
    last.as_bytes().contains(&hash[15]) && (before.is_empty() || before.as_bytes().contains(&hash[14]))
}

/// Draws recorded on the host GPU since the last frame line.
static DRAWN: AtomicU64 = AtomicU64::new(0);

/// Draws run on the host so far.
pub(crate) fn drawn() -> u64 {
    DRAWN.load(Ordering::Relaxed)
}

/// The draws traced since the last present (diagnostics builds, with
/// debug logging for this module): logged when the frame comes out black.
#[cfg(feature = "diagnostics")]
static FRAME: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// The draws traced since the last call.
#[cfg(feature = "diagnostics")]
pub(crate) fn take_frame() -> Vec<String> {
    std::mem::take(&mut *FRAME.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Why a draw, mesh dispatch, or compute dispatch was dropped on the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DropReason {
    Builder,
    NoPipeline,
    Bind,
    Prepare,
    Other,
}

/// Per-reason counts of draws and dispatches dropped since the last snapshot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DropCounts {
    pub builder: u64,
    pub no_pipeline: u64,
    pub bind: u64,
    pub prepare: u64,
    pub other: u64,
}

impl DropCounts {
    pub(crate) const fn total(self) -> u64 {
        self.builder + self.no_pipeline + self.bind + self.prepare + self.other
    }
}

/// The draws dropped since [`take_dropped_reasons`].
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn dropped_now() -> u64 {
    DROPPED_BUILDER.load(Ordering::Relaxed)
        + DROPPED_NO_PIPELINE.load(Ordering::Relaxed)
        + DROPPED_BIND.load(Ordering::Relaxed)
        + DROPPED_PREPARE.load(Ordering::Relaxed)
        + DROPPED_OTHER.load(Ordering::Relaxed)
}

/// Per-reason draws, mesh dispatches and dispatches recorded but not run on
/// the host since the last call.
pub(crate) fn take_dropped_reasons() -> DropCounts {
    DropCounts {
        builder: DROPPED_BUILDER.swap(0, Ordering::Relaxed),
        no_pipeline: DROPPED_NO_PIPELINE.swap(0, Ordering::Relaxed),
        bind: DROPPED_BIND.swap(0, Ordering::Relaxed),
        prepare: DROPPED_PREPARE.swap(0, Ordering::Relaxed),
        other: DROPPED_OTHER.swap(0, Ordering::Relaxed),
    }
}

/// Draws, mesh dispatches and dispatches recorded but not run on the host
/// since the last call.
#[allow(dead_code)]
pub(crate) fn take_dropped() -> u64 {
    take_dropped_reasons().total()
}
/// A root SRV's dynamic slot in a list, and the host copy it shows.
type RootSlot = (u32, Option<std::sync::Arc<crate::shadow::Shadow>>);

/// Buffer views of the heap whose slot showed another host buffer than
/// the copy the pass brought up to date for them, since the start
/// (diagnostics; for the memory line). It stays 0 while the pass and the
/// slots agree; with `VICTORY_VIEW_EXTENT=0` it counts the views that were
/// read stale.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_VIEWS_ELSEWHERE: AtomicU64 = AtomicU64::new(0);
/// Passes over the view heap's buffer views for shaders that pick them by
/// index ([`State::heap_buffers`]), and the microseconds they took.
pub(crate) static HEAP_BUFFER_PASSES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_BUFFER_MICROS: AtomicU64 = AtomicU64::new(0);
/// Of the passes, nanoseconds since the last frame line: looking at slots,
/// the spans and refreshes of their copies, the texture side.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_SPLIT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Passes after which every buffer slot of the heap was looked at again.
const HEAP_ROUND: u64 = 16;

/// Whether the slots looked at again for no write are a part of them at
/// every pass, each slot at every sixteenth (`VICTORY_HEAP_SPREAD=0`: all of
/// them at every sixteenth pass, as before).
///
/// All at once was some 115 ms on a thread that records the frame, every
/// sixteenth frame (72,000 slots; run record-1: 11 ms a pass in the lines
/// without such a pass, 22 in those of ten frames with one). A slot is
/// looked at as often as before.
const fn heap_spread() -> bool {
    true
}

/// The host copy and range the buffer view of each of a heap's slots reads
/// ([`State::heap_buffers`]), by slot, stored in a compact dense array with an
/// O(1) slot-to-index table so full-heap sweeps scan only active slots
/// sequentially (~2 MB) instead of taking tens of thousands of random cache
/// misses across a million-slot sparse array.
struct HeapRanges<T> {
    dense: Vec<(u32, T, u64, u64)>,
    pos: Vec<u32>,
}

impl<T> Default for HeapRanges<T> {
    fn default() -> Self {
        Self { dense: Vec::new(), pos: Vec::new() }
    }
}

/// Whether the heap buffer pass runs once a frame for each view heap a list
/// binds, not once for all of them, and a list holds each heap's table of
/// strides by its own key (`VICTORY_SWEEP_PER_HEAP=1`, from codec-d/cool_fox
/// c64fc9b4; off by default).
fn sweep_per_heap() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SWEEP_PER_HEAP").is_some_and(|v| v == "1"))
}

/// What the heap buffer pass keeps of a view heap, on the heap
/// ([`crate::descriptor::host::HostHeap`]), so that a heap made where one was
/// let go starts afresh (codec-d/cool_fox c64fc9b4).
#[derive(Default)]
pub(crate) struct BufferSweep {
    passes: u64,
    ranges: HeapRanges<std::sync::Arc<crate::shadow::Shadow>>,
    // Last refresh frame and covered interval for throttled, unwatched copies.
    unwatched: std::collections::HashMap<u64, (u64, u64, u64)>,
}

impl<T> HeapRanges<T> {
    const ABSENT: u32 = u32::MAX;

    #[inline]
    fn has(&self, slot: u32) -> bool {
        self.pos.get(slot as usize).is_some_and(|&p| p != Self::ABSENT)
    }

    fn clear(&mut self) {
        for &(slot, _, _, _) in &self.dense {
            self.pos[slot as usize] = Self::ABSENT;
        }
        self.dense.clear();
    }

    fn set(&mut self, slot: u32, range: Option<(T, u64, u64)>) {
        let idx = slot as usize;
        match range {
            None => {
                let Some(&p) = self.pos.get(idx) else {
                    return;
                };
                if p == Self::ABSENT {
                    return;
                }
                let p = p as usize;
                self.pos[idx] = Self::ABSENT;
                let last = self.dense.len() - 1;
                self.dense.swap_remove(p);
                if p != last {
                    let moved_slot = self.dense[p].0 as usize;
                    self.pos[moved_slot] = p as u32;
                }
            }
            Some((value, from, to)) => {
                if idx >= self.pos.len() {
                    self.pos.resize(idx + 1, Self::ABSENT);
                }
                let p = self.pos[idx];
                if p != Self::ABSENT {
                    self.dense[p as usize] = (slot, value, from, to);
                } else {
                    let next = self.dense.len() as u32;
                    self.dense.push((slot, value, from, to));
                    self.pos[idx] = next;
                }
            }
        }
    }

    /// Forgets the slots of one of `parts` parts
    /// (`HostHeap::buffer_slots_of`).
    fn forget_part(&mut self, part: u32, parts: u32) {
        if parts == 0 {
            return;
        }
        let target = part % parts;
        let mut i = 0;
        while i < self.dense.len() {
            let slot = self.dense[i].0;
            if slot % parts == target {
                self.pos[slot as usize] = Self::ABSENT;
                let last = self.dense.len() - 1;
                self.dense.swap_remove(i);
                if i != last {
                    let moved_slot = self.dense[i].0 as usize;
                    self.pos[moved_slot] = i as u32;
                }
            } else {
                i += 1;
            }
        }
    }

    fn ranges(&self) -> impl Iterator<Item = (&T, u64, u64)> {
        self.dense.iter().map(|(_, value, from, to)| (value, *from, *to))
    }
}

#[cfg(test)]
mod heap_range_tests {
    use super::{HEAP_ROUND, HeapRanges};

    /// Round by round every slot is looked at again once, whatever was
    /// written between, and what a slot holds is what was found last.
    #[test]
    fn every_slot_is_looked_at_again_in_a_round() {
        const SLOTS: u32 = 1000;
        let mut ranges = HeapRanges::default();
        ranges.set(7, None);
        assert_eq!(ranges.ranges().count(), 0);
        assert!(!ranges.has(7));
        for slot in (0..SLOTS).step_by(3) {
            ranges.set(slot, Some(((), 0, 1)));
            assert!(ranges.has(slot));
        }
        let parts = HEAP_ROUND as u32;
        for pass in 1..=HEAP_ROUND {
            let part = (pass % HEAP_ROUND) as u32;
            ranges.forget_part(part, parts);
            for slot in (0..SLOTS).step_by(3).filter(|slot| slot % parts == part) {
                assert!(!ranges.has(slot), "slot {slot} not forgotten");
                ranges.set(slot, Some(((), pass, pass)));
            }
            assert_eq!(ranges.ranges().count(), SLOTS.div_ceil(3) as usize);
        }
        assert!(ranges.ranges().all(|r| r.1 != 0), "a slot not looked at in a round");
        ranges.set(3, None);
        assert!(!ranges.has(3));
        assert_eq!(ranges.ranges().count(), SLOTS.div_ceil(3) as usize - 1);
        // Non-divisor part count exercises general modulo removal too.
        ranges.forget_part(2, 5);
        for slot in (0..SLOTS).step_by(3) {
            let expected = slot != 3 && slot % 5 != 2;
            assert_eq!(ranges.has(slot), expected, "slot {slot}");
        }
        ranges.clear();
        assert_eq!(ranges.ranges().count(), 0);
    }
}

/// Textures brought up to date for shaders that pick them by index
/// ([`State::heap_textures`]), the bytes of their memory, and the slots
/// still waiting.
pub(crate) static HEAP_TEXTURES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURE_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURES_WAITING: AtomicU64 = AtomicU64::new(0);
/// Passes that made no texture because the card had no room
/// (`crate::resource::room`), for the memory line.
pub(crate) static HEAP_TEXTURES_FULL: AtomicU64 = AtomicU64::new(0);

/// Frames after a whole upload of a texture picked by index at which its
/// memory is looked at again, each counted from the look before.
const RECHECK_FRAMES: [u64; 5] = [4, 12, 40, 120, 400];

/// Looks at uploaded textures picked by index that found the memory as it
/// was, and that found it changed (uploaded again), since the start.
pub(crate) static HEAP_TEXTURES_RECHECKED: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Slots picked by index whose texture a look again found changed at least
/// once (by heap and slot), at most [`UNSTEADY_MOST`]: past the last of
/// [`RECHECK_FRAMES`] they go on being looked at every
/// `RECHECK_FRAMES[4]` frames (`VICTORY_RECHECK_ALWAYS`, on; `0`: done
/// after the last, as before). Of the 200 such findings of a run of eleven
/// minutes (play-20261127-125754), the textures were found changed 4 to
/// 600 frames after their upload: one the title fills again later than the
/// schedule looks showed what its memory held at the last look for good.
static UNSTEADY: std::sync::LazyLock<std::sync::Mutex<std::collections::HashSet<(usize, u32)>>> =
    std::sync::LazyLock::new(Default::default);

/// The most slots kept in [`UNSTEADY`]: each look reads 48 KiB, so at
/// most some 0.5 MB a frame.
const UNSTEADY_MOST: usize = 4096;

/// Since the start: slots kept in [`UNSTEADY`], looks past the schedule,
/// and those of them that found the texture changed.
pub(crate) static UNSTEADY_LOOKS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn recheck_always() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RECHECK_ALWAYS").is_none_or(|v| v != "0"))
}

/// Uploads of textures already on the card made while it had no room for
/// new ones, since the start.
pub(crate) static HEAP_TEXTURES_REUPLOADED_FULL: AtomicU64 = AtomicU64::new(0);

/// Whether a pass over the textures picked by index on a full card holds
/// back the slots that need a new host copy (`VICTORY_FULL_CARD_PASS=0`:
/// no, as before: they stay due, each pass looks at the same ones again
/// and stops at the 257th). Held back, such a slot is looked at again
/// after about four seconds or as soon as the card has room, and the pass
/// goes on to the slots behind it: the ones whose host copy exists and
/// only wants bringing up to date, and the ones whose memory went (letting
/// their host copies go is what makes room). What is uploaded while the
/// card has room is the same either way.
const fn full_card_pass() -> bool {
    true
}

const fn reupload_when_full() -> bool {
    true
}

pub(crate) const fn full_known_copy() -> bool {
    true
}

/// Slots made while the card had no room because their texture's host copy
/// was there already ([`full_known_copy`]), since the start.
pub(crate) static HEAP_TEXTURES_FULL_KNOWN: AtomicU64 = AtomicU64::new(0);

/// The most bytes a new host copy may take to be made while the card has no
/// room ([`small_on_full_card`]; `VICTORY_FULL_SMALL_KB`, 1,024; 0: none, as
/// before).
fn full_small_bytes() -> u64 {
    static KB: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *KB.get_or_init(|| {
        std::env::var("VICTORY_FULL_SMALL_KB").ok().and_then(|v| v.trim().parse::<u64>().ok()).map_or(1024, |kb| kb.min(16 << 10))
    }) << 10
}

/// [`full_small_bytes`] in KiB, for the log.
pub(crate) fn full_small_kb() -> u64 {
    full_small_bytes() >> 10
}

/// What one pass may make of [`small_on_full_card`] copies in all.
const FULL_SMALL_A_PASS: u64 = 64 << 20;

/// Whether the texture of `view` (a slot's, the card has no room for new
/// copies) is made all the same, and the bytes its copy takes: a texture the
/// title fills whose copy, at the levels the card's pressure leaves it now
/// (`resource::over_cap`: 256 texels a side from the line new textures stop
/// at), takes at most [`full_small_bytes`]; while what is in use is under
/// the budget itself (`memory`), and this pass made under
/// [`FULL_SMALL_A_PASS`] of them (`spent`).
///
/// Held back, the slot showed nothing (black) or another texture for the
/// seconds the card stayed full: play-20261128-011753 stood at 98 % of its
/// budget with 1,344,000 askings answered "no room". A 256 by 256 BC7
/// texture with its levels is 87 KB. The title writes the texture's view
/// again as it streams levels in, and once the card has room
/// ([`regrow_small`]) the copy is made again with them.
fn small_on_full_card(view: &View, memory: Option<[u64; 4]>, spent: u64) -> Option<u64> {
    let most = full_small_bytes();
    let [budget, used, ..] = memory?;
    if most == 0 || used >= budget || spent >= FULL_SMALL_A_PASS {
        return None;
    }
    let bytes = match view {
        View::Placed(false, resource, desc) if resource[0] != 1 => {
            crate::resource::copy_bytes_now(resource, crate::resource::first_mip(desc))?
        }
        View::Shader(object, _) if crate::resource::title_fills(*object as This) => {
            crate::resource::title_texture_bytes(*object as This)
        }
        _ => return None,
    };
    (bytes > 0 && bytes <= most).then_some(bytes)
}

#[cfg(test)]
mod regrow_tests {
    use super::regrow_count;

    const MB: u64 = 1 << 20;

    #[test]
    fn the_small_ones_take_back_half_the_room_latest_first() {
        // 300 textures of 400 KB whole: 256 at most, here 117 MB of them.
        let made: Vec<(u64, u64)> = (0..300).map(|i| (i, 400 << 10)).collect();
        assert_eq!(regrow_count(&made, 2_000 * MB), 256);
        // 590 MB left (85 to 90 % of 11,817 MB): 256 of them, 100 MB.
        assert_eq!(regrow_count(&made, 590 * MB), 256);
        // 40 MB left: 20 MB of them, 51.
        assert_eq!(regrow_count(&made, 40 * MB), 51);
        // No room, or one too large for half of it: none.
        assert_eq!(regrow_count(&made, 0), 0);
        assert_eq!(regrow_count(&[(0, 64 * MB)], 100 * MB), 0);
        assert_eq!(regrow_count(&[], 100 * MB), 0);
    }
}

/// Whether a texture made small on a full card ([`small_on_full_card`])
/// asks the next sweep to let go of as much of copies nothing holds and
/// nothing used for half a second as its levels would take
/// (`crate::vram::want_room`, as a texture held back does;
/// `VICTORY_SMALL_ASKS_ROOM`, on; `0`: it waits for the line's own drain).
///
/// A texture made small is one a slot shows now; the copies the sweep lets
/// go for it are ones nothing showed for half a second. In
/// play-20261128-105108-fast-softpages 11,337 textures were made small in
/// the 32 seconds after the budget fell, and the sweep let go for textures
/// held back 10 times in four minutes (459 MB): a small copy asked nothing,
/// so its levels waited until the card was back under the policy's line
/// ([`regrow_small`]), while the line's drain let go of 3.8 GB of idle
/// copies by its own order in those seconds.
const fn small_asks_room() -> bool {
    true
}

/// The bytes a slot's texture the card had no room for would take
/// (`crate::vram::want_room`): its title memory from the level it is viewed
/// from, an estimate of its copy.
fn wanted_bytes(view: &View) -> u64 {
    match view {
        View::Placed(false, resource, desc) if resource[0] != 1 => {
            crate::resource::placed_bytes_from(resource, crate::resource::first_mip(desc)).unwrap_or(0)
        }
        View::Shader(object, _) => crate::resource::title_texture_bytes(*object as This),
        _ => 0,
    }
}

/// Since the start: copies made small on a full card ([`small_on_full_card`])
/// and their bytes; their memory made due again once the card had room
/// ([`regrow_small`]).
pub(crate) static HEAP_TEXTURES_SMALL: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The title memory (start, bytes) of the placed textures made small on a
/// full card, for [`regrow_small`].
static SMALL_MADE: std::sync::Mutex<Vec<(u64, u64)>> = std::sync::Mutex::new(Vec::new());

/// Notes placed texture memory `at` of `len` bytes made small.
fn note_small(at: u64, len: u64) {
    let mut made = SMALL_MADE.lock().unwrap_or_else(|e| e.into_inner());
    if made.len() < 1 << 16 {
        made.push((at, len));
    }
}

/// The card has room: as many of the textures made small on a full card as
/// half the room left takes ([`regrow_count`], `VICTORY_REGROW_BY_ROOM`;
/// with `0`, 256 of them while under the policy's line) are due again from
/// the next frame,
/// as memory the runtime mapped under them would make them
/// (`descriptor::host::remapped`); the pass then makes their copy again with
/// the levels their view shows, and the slot shows the small one until that
/// one is uploaded (`resource::want_level`).
fn regrow_small(memory: Option<[u64; 4]>) {
    let Some([budget, used, ..]) = memory else { return };
    let due: Vec<(u64, u64)> = if regrow_by_room() {
        let room = crate::resource::room_left(memory);
        let mut made = SMALL_MADE.lock().unwrap_or_else(|e| e.into_inner());
        let n = regrow_count(&made, room);
        let keep = made.len() - n;
        made.split_off(keep)
    } else {
        let line = crate::vram::on().then(crate::vram::target_percent).unwrap_or(85);
        if budget == 0 || u128::from(used) * 100 >= u128::from(budget) * u128::from(line) {
            return;
        }
        let mut made = SMALL_MADE.lock().unwrap_or_else(|e| e.into_inner());
        let keep = made.len().saturating_sub(256);
        made.split_off(keep)
    };
    HEAP_TEXTURES_SMALL[2].fetch_add(due.len() as u64, Ordering::Relaxed);
    for (at, len) in due {
        crate::descriptor::host::remapped(at as usize, len as usize);
    }
}

/// Whether [`regrow_small`] gives the textures made small their levels by
/// the room new textures have (`VICTORY_REGROW_BY_ROOM`, on; `0`: only
/// under the policy's line, 256 at a time, as before): [`regrow_count`].
///
/// The sweep holds what is in use at the policy's line (85 %), and new
/// textures are made up to the room's (90 %): in
/// play-20261128-105108-fast-softpages the card stood at 85 to 88 % for
/// minutes, so the small ones got their levels only in the moments the
/// card dipped under 85 %, while new textures were made whole beside them.
const fn regrow_by_room() -> bool {
    true
}

/// How many of the textures made small (`made`: title memory start and
/// bytes from the level viewed, the latest last) are due again now with
/// `room` bytes left before new textures stop (`resource::room_left`): the
/// latest first, at most 256, whose whole bytes come to at most half of
/// that room. The other half is left to new textures, so the levels of
/// those made small do not fill the card back to the line where textures
/// are made small again.
fn regrow_count(made: &[(u64, u64)], room: u64) -> usize {
    let mut taken = 0u64;
    made.iter()
        .rev()
        .take(256)
        .take_while(|&&(_, len)| {
            taken = taken.saturating_add(len);
            taken <= room / 2
        })
        .count()
}

/// How long a texture only some of whose levels' memory is mapped is waited
/// for, in milliseconds, before what is there is uploaded with zeros for the
/// rest (`VICTORY_WHOLE_LEVELS_MS`, 500; 0: uploaded at once, as before).
///
/// The title views a texture from a level only once that level's batch is
/// done, and maps a level's pages before it reads into them; when it lets a
/// level go it rewrites the view first and takes the pages out after (its
/// streamer, image +0x121c70 and +0x43c4850, docs/detail-in-place.md). So a
/// view of levels not all mapped is a moment in between: the next look finds
/// them, or another view. Uploaded with what was there, the level not there
/// was zeros, the first level the view shows: a texture went black for the
/// look or two until its pages came (700 such uploads in the four minutes of
/// play-20261128-164643-fast-softpages). Until then the slot shows what it
/// showed, or the stand-in.
pub(crate) fn whole_levels_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("VICTORY_WHOLE_LEVELS_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(500u64).min(10_000)
    })
}

/// Whether a look that found `mapped` of a texture's `len` bytes waits for
/// the rest ([`whole_levels_ms`]): the slot waits since `since` (ms), the
/// look is at `now`.
fn waits_whole(mapped: u64, len: u64, since: u64, now: u64, most: u64) -> bool {
    mapped < len && now.saturating_sub(since) < most
}

/// Looks that waited so, since the start.
pub(crate) static WHOLE_WAITS: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
mod whole_levels_tests {
    use super::waits_whole;

    #[test]
    fn a_texture_not_all_mapped_is_waited_for_half_a_second() {
        let (mapped, len) = (64 << 10, 1 << 20);
        assert!(waits_whole(mapped, len, 1_000, 1_000, 500));
        assert!(waits_whole(mapped, len, 1_000, 1_499, 500));
        // Long enough: what is there.
        assert!(!waits_whole(mapped, len, 1_000, 1_500, 500));
        // All there; and the switch off.
        assert!(!waits_whole(len, len, 1_000, 1_000, 500));
        assert!(!waits_whole(mapped, len, 1_000, 1_000, 0));
    }
}

/// Whether textures picked by index are looked at again after their upload
/// (`VICTORY_HEAP_RECHECK=0`: no).
fn heap_recheck() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_RECHECK").is_none_or(|v| v != "0"))
}
/// Times a placed texture's slot was passed over because its memory is not
/// mapped.
pub(crate) static HEAP_TEXTURES_SAME: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURES_AWAY: AtomicU64 = AtomicU64::new(0);
/// Slots the pass found up to date already: their texture is uploaded by
/// the draws that read it through a table (it has a staging buffer).
pub(crate) static HEAP_TEXTURES_TABLED: AtomicU64 = AtomicU64::new(0);
/// The queue of textures picked by index at the last pass
/// (`TextureQueue::census`): slots in it, due, waiting for their memory,
/// uploaded in part, and the frames the oldest due one has waited.
pub(crate) static HEAP_TEXTURES_QUEUE: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// Since the start: looks at a slot uploaded in part that found no more of
/// its memory mapped; uploads of textures not all mapped; and of those,
/// the ones whose first page was not there (asked by the first page alone,
/// as before, they counted as not there at all).
pub(crate) static HEAP_TEXTURES_PARTLY: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Since the last frame line: nanoseconds of the texture pass over the
/// heap's views on the thread beside the lists, on the lists' threads (the
/// whole pass: switched off, or for the decoration bake), and of that on
/// the lists' threads the slots handed back to them.
pub(crate) static TEXTURE_PASS_NS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Since the last frame line: slots whose texture the texture pass gave to
/// the uploads ahead (`crate::texture::ahead`), and slots the pass beside
/// the lists handed back to them.
pub(crate) static AHEAD_SLOTS: AtomicU64 = AtomicU64::new(0);
pub(crate) static HANDED_BACK: AtomicU64 = AtomicU64::new(0);
/// Since the last frame line: buffer slots of the heap the pass over its
/// buffer views looked at, and of them those written since the pass before.
pub(crate) static HEAP_BUFFER_LOOKED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// What [`State::texture_pass`] is to do.
#[derive(Clone, Copy, Debug)]
enum How {
    /// The whole pass, its uploads recorded into the list.
    Whole,
    /// A piece of it on the thread beside the lists, with no list: until
    /// `until`, within the pass's time counted from `began`; the queue's
    /// own steps at the `first` piece.
    Aside { first: bool, began: std::time::Instant, until: std::time::Instant },
    /// The slots the pass beside the lists handed back, until `until`, their
    /// uploads recorded into the list.
    Handed { until: std::time::Instant },
}

/// How [`State::texture_pass`] ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum End {
    /// All it was given was served.
    Done,
    /// Its bytes or time were spent, or what it needs is refused now.
    Budget,
    /// Its piece's time was over, or a list wants the pass.
    Piece,
}

/// Whether the texture pass over the heap's views runs beside the lists
/// (`crate::host::aside::textures_switch`): with the uploads ahead and the
/// slots shown after their upload (asked each time: the first may change
/// with `VICTORY_AB`).
pub(crate) fn textures_aside() -> bool {
    if !crate::host::aside::textures_switch() {
        return false;
    }
    let can = crate::texture::ahead::on() && crate::descriptor::host::show_after();
    static TOLD: std::sync::Once = std::sync::Once::new();
    TOLD.call_once(|| {
        if can {
            tracing::info!(
                "textures picked by index are made and uploaded by a thread beside the lists (VICTORY_HEAP_TEXTURES_ASIDE=0: by the lists' threads)"
            );
        } else {
            tracing::info!(
                "textures picked by index are made by the lists' threads: the thread beside them (VICTORY_HEAP_TEXTURES_ASIDE) needs VICTORY_UPLOAD_AHEAD=1 and VICTORY_SHOW_AFTER=1"
            );
        }
    });
    can
}

/// Milliseconds of the slots handed back that a list takes on
/// (`VICTORY_HEAP_TEXTURES_HANDED_MS`, 2), and four times that for all the
/// lists of a frame.
fn handed_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("VICTORY_HEAP_TEXTURES_HANDED_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(2)
    })
}

/// Milliseconds of a piece of the texture pass beside the lists
/// (`VICTORY_HEAP_TEXTURES_PIECE_MS`, 4): the heap is held for that long,
/// and a list that runs the pass itself waits at most that.
fn piece_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("VICTORY_HEAP_TEXTURES_PIECE_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(4).max(1)
    })
}

/// The texture pass over the view heap at `at` on the thread beside the
/// lists (`crate::host::aside::texture_pass`): piece by piece, each with
/// the heap held, until the pass's bytes or time are spent or all that was
/// due is served. A list that runs the pass itself has it between pieces.
pub(crate) fn aside_texture_pass(at: usize) {
    use crate::host::aside::{TEXTURE_PASS, TEXTURE_PASS_WANTED};
    let began = std::time::Instant::now();
    let piece = std::time::Duration::from_millis(piece_ms());
    let mut first = true;
    loop {
        // (Bounded: two seconds of lists that run the pass themselves.)
        let mut waited = 0;
        while TEXTURE_PASS_WANTED.load(Ordering::SeqCst) > 0 && waited < 2000 {
            std::thread::sleep(std::time::Duration::from_millis(1));
            waited += 1;
        }
        let end = {
            let _held = TEXTURE_PASS.lock().unwrap_or_else(|e| e.into_inner());
            let started = std::time::Instant::now();
            let how = How::Aside { first, began, until: started + piece };
            let end = crate::descriptor::with_heap(at, |heap| {
                heap.host().map(|host| State::texture_pass(None, heap, host, how))
            })
            .flatten();
            TEXTURE_PASS_NS[0].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
            end
        };
        first = false;
        if end != Some(End::Piece) {
            break;
        }
    }
}

/// Some of the slots the texture pass beside the lists handed back to them
/// ([`crate::host::aside::Handed`]), their uploads recorded into `list`:
/// for at most `ms` milliseconds, and four times [`handed_ms`] for all the
/// lists of a frame.
fn handed_textures(list: &HostList, heap: &crate::descriptor::Heap, host: &crate::descriptor::host::HostHeap, ms: u64) {
    if ms == 0 || host.handed.lock().unwrap_or_else(|e| e.into_inner()).len() == 0 {
        return;
    }
    // Keep at most one thin translating thread in texture handback at a time:
    // without this guard, multiple thin workers enter concurrently before
    // SPENT_US updates and burn 20+ ms of thin-list budget during cruise.
    static BUSY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if BUSY.swap(true, Ordering::Acquire) {
        return;
    }
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            BUSY.store(false, Ordering::Release);
        }
    }
    let _busy = Guard;
    static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
    static SPENT_US: AtomicU64 = AtomicU64::new(0);
    let frame = crate::frame::current();
    if FRAME.load(Ordering::Relaxed) != frame && FRAME.swap(frame, Ordering::Relaxed) != frame {
        SPENT_US.store(0, Ordering::Relaxed);
    }
    let left = (4 * handed_ms() * 1000).saturating_sub(SPENT_US.load(Ordering::Relaxed));
    if left == 0 {
        return;
    }
    let began = std::time::Instant::now();
    let until = began + std::time::Duration::from_micros(left.min(ms * 1000));
    let _stage = crate::timeline::span("the heap pass: textures handed back");
    State::texture_pass(Some(list), heap, host, How::Handed { until });
    let took = began.elapsed();
    SPENT_US.fetch_add(took.as_micros() as u64, Ordering::Relaxed);
    TEXTURE_PASS_NS[2].fetch_add(took.as_nanos() as u64, Ordering::Relaxed);
}

static DROPPED_BUILDER: AtomicU64 = AtomicU64::new(0);
static DROPPED_NO_PIPELINE: AtomicU64 = AtomicU64::new(0);
static DROPPED_BIND: AtomicU64 = AtomicU64::new(0);
static DROPPED_PREPARE: AtomicU64 = AtomicU64::new(0);
static DROPPED_OTHER: AtomicU64 = AtomicU64::new(0);

#[inline]
fn record_drop(reason: DropReason) {
    let counter = match reason {
        DropReason::Builder => &DROPPED_BUILDER,
        DropReason::NoPipeline => &DROPPED_NO_PIPELINE,
        DropReason::Bind => &DROPPED_BIND,
        DropReason::Prepare => &DROPPED_PREPARE,
        DropReason::Other => &DROPPED_OTHER,
    };
    counter.fetch_add(1, Ordering::Relaxed);
}

/// The depth pyramid's texture, as the frame recording found it last.
#[cfg(feature = "diagnostics")]
static PYRAMID: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Marks the last traced draw as not run on the host.
#[cfg(feature = "diagnostics")]
fn dropped(pipeline: usize) {
    crate::pipeline::note_drop(pipeline as This);
    if let Some(last) = FRAME.lock().unwrap_or_else(|e| e.into_inner()).last_mut() {
        last.push_str(" DROPPED");
    }
}

/// Dispatches run on the host so far.
static DISPATCHED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn dispatched() -> u64 {
    DISPATCHED.load(Ordering::Relaxed)
}

/// What a render target or depth view of the host is made from: the host
/// texture, and [`crate::descriptor::RtvRecord::key`].
type TargetKey = (usize, (usize, [u32; 7]));

/// The host address of a root view: its buffer's host copy, or for a
/// constant buffer not 256-byte aligned there (the console needs 16) a
/// copy in upload memory.
/// shortcut: a root view has no size; constant buffers are taken as 64 KiB
/// (cut at their buffer's end), other views as all that is left of their
/// buffer. (They were taken as 1 MiB: 1,452 of the 2,021 mesh vertex
/// streams of a cutscene frame reach further, and what lay past the first
/// megabyte was never brought up to date - meshes without bodies, exploded
/// triangles. `VICTORY_ROOT_VIEW_MB` sets a limit again.)
/// With the host address, the bytes brought up to date in the buffer's
/// copy, or 0 for a copy in upload memory.
fn root_view(list: &HostList, address: u64, srv: bool) -> Option<(u64, u64)> {
    static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let limit = *LIMIT.get_or_init(|| {
        std::env::var("VICTORY_ROOT_VIEW_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map_or(u64::MAX, |mb| mb << 20)
    });
    let found = crate::shadow::find_root_with(address, |shadow| {
        let len = shadow
            .left(address)
            .min(if srv { limit } else { 1 << 16 });
        let gpu = shadow.gpu(address);
        if srv || gpu % 256 == 0 {
            shadow.refresh(list, address, len);
            #[cfg(feature = "diagnostics")]
            crate::book::root(gpu, len);
            (gpu, len, true)
        } else {
            (gpu, len, false)
        }
    })?;
    if found.2 {
        return Some((found.0, found.1));
    }
    list.fill_scratch(address as *const u8, found.1).map(|gpu| (gpu, 0))
}

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

fn set(roots: &mut Vec<Root>, slot: u32, root: Root) {
    let slot = slot as usize;
    if roots.len() <= slot {
        roots.resize(slot + 1, Root::None);
    }
    roots[slot] = root;
}

/// The pass over the buffer views of `heap` that shaders pick by index
/// ([`State::heap_buffers`]): their host slots are made, and the host copies
/// they show are to be refreshed.
fn heap_buffer_pass(heap: &crate::descriptor::Heap, host: &crate::descriptor::host::HostHeap, frame: u64) -> Vec<crate::host::aside::Refresh> {
    let started = std::time::Instant::now();
    // Per host heap: the host copy and range each slot's buffer view
    // reads, kept from pass to pass. Only the slots written since the
    // last pass are looked at again (83,000 slots a pass otherwise, 0.1 s
    // at best); all of them every 16 passes, because a view of a
    // released resource goes stale without a write, and a slot written
    // before its memory had a host copy is only made then.
    let mut kept = host.buffer_sweep.lock().unwrap_or_else(|e| e.into_inner());
    let BufferSweep { passes, ranges, unwatched } = &mut *kept;
    let changed = host.buffer_changes();
    HEAP_BUFFER_LOOKED[1].fetch_add(changed.len() as u64, Ordering::Relaxed);
    let all = *passes == 0 || (*passes % HEAP_ROUND == 0 && !heap_spread());
    let slots = if all {
        ranges.clear();
        host.buffer_slots()
    } else if heap_spread() {
        // The written ones, and this pass's part of the others.
        let (part, parts) = ((*passes % HEAP_ROUND) as u32, HEAP_ROUND as u32);
        ranges.forget_part(part, parts);
        let mut slots = host.buffer_slots_of::<{ HEAP_ROUND as u32 }>(part);
        slots.extend(changed.into_iter().filter(|&s| s % parts != part));
        slots
    } else {
        changed
    };
    HEAP_BUFFER_LOOKED[0].fetch_add(slots.len() as u64, Ordering::Relaxed);
    *passes += 1;
    // Whether the device was there before the pass: a view that removes
    // it is named below.
    static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let alive = !GONE.load(Ordering::Relaxed) && crate::descriptor::host::device_removed().is_none();
    let mut unordered = Vec::new();
    /// The title's heap, for the threads that look.
    struct Shared<'a>(&'a crate::descriptor::Heap);
    // SAFETY: a heap is free-threaded (its methods are called by any thread of
    // the title's), and it lives until all of them have looked.
    unsafe impl Sync for Shared<'_> {}
    impl Shared<'_> {
        fn handle(&self, index: u32) -> Option<u64> {
            self.0.handle(index)
        }
    }
    let heap = Shared(heap);
    // What a slot of the title's shows: its copy and range, and whether it is
    // an unordered view.
    let look = |index: u32| {
        // A draw's table's: the draw brings what it reads up to date.
        if host.copied_tabled(index, frame) {
            return None;
        }
        let view = host.mirror_for_pass(index, heap.handle(index)?)?;
        // The copy the slot shows (`buffer_copy`), not the one the
        // view's range alone would find.
        let (shadow, address, len) = crate::descriptor::host::buffer_copy(&view)?;
        #[cfg(feature = "diagnostics")]
        if host.shows(index, &shadow.buffer) == Some(false) {
            HEAP_VIEWS_ELSEWHERE.fetch_add(1, Ordering::Relaxed);
        }
        let written = crate::picked::on() && view_kind(&view) == Some(ResourceType::Uav);
        Some(((shadow, address, address + len), written))
    };
    // Some slots at a time, on several threads. Skip pushing no-op `None`
    // updates for slots not currently present in `ranges` (most draw-table
    // slots), avoiding tens of thousands of wasted writes on the aside thread.
    const AT_A_TIME: usize = 256;
    let parts: Vec<&[u32]> = slots.chunks(AT_A_TIME).collect();
    let found: Vec<std::sync::OnceLock<Vec<_>>> = parts.iter().map(|_| Default::default()).collect();
    {
        let ranges_ref: &HeapRanges<_> = ranges;
        crate::land::each_view(false, parts.len(), &|n| {
            let mut looked = Vec::new();
            crate::shadow::with_held_scope(|| {
                for &index in parts[n] {
                    let res = look(index);
                    if res.is_some() || ranges_ref.has(index) {
                        looked.push((index, res));
                    }
                }
            });
            let _ = found[n].set(looked);
        });
    }
    // Check once per pass instead of once per 256-slot chunk (saves ~530
    // `GetDeviceRemovedReason` COM calls per frame).
    if alive
        && let Some(why) = crate::descriptor::host::device_removed()
        && !GONE.swap(true, Ordering::Relaxed)
    {
        let last: Vec<String> = slots
            .iter()
            .rev()
            .take(AT_A_TIME)
            .filter_map(|&i| crate::descriptor::view(heap.handle(i)?).map(|v| format!("{i}: {v:?}")))
            .map(|s| s.chars().take(200).collect())
            .collect();
        tracing::error!(why, "the host device went while buffer views of the heap were made; perhaps one of: {last:#?}");
        crate::host::log_removal_context();
    }
    for (index, shows) in found.into_iter().filter_map(std::sync::OnceLock::into_inner).flatten() {
        let range = shows.map(|(range, written)| {
            if written {
                unordered.push(range.clone());
            }
            range
        });
        ranges.set(index, range);
    }
    if crate::picked::on() {
        crate::picked::shown(unordered, all);
    }
    #[cfg(feature = "diagnostics")]
    let looked = std::time::Instant::now();
    // Per host copy, the span its picked views cover (borrow `&Arc<Shadow>`
    // from `ranges` and keep a 1-entry cache for adjacent slots sharing a copy
    // to skip redundant hash lookups).
    let mut spans: crate::host::ByCopy<(&std::sync::Arc<crate::shadow::Shadow>, u64, u64)> = Default::default();
    let mut views = 0u32;
    let mut last: Option<(usize, &std::sync::Arc<crate::shadow::Shadow>, u64, u64)> = None;
    for (shadow, from, to) in ranges.ranges() {
        views += 1;
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        if let Some((lk, _, lf, lt)) = &mut last
            && *lk == key
        {
            *lf = (*lf).min(from);
            *lt = (*lt).max(to);
            continue;
        }
        if let Some((lk, ls, lf, lt)) = last.replace((key, shadow, from, to)) {
            let span = spans.entry(lk).or_insert((ls, lf, lt));
            span.1 = span.1.min(lf);
            span.2 = span.2.max(lt);
        }
    }
    if let Some((lk, ls, lf, lt)) = last {
        let span = spans.entry(lk).or_insert((ls, lf, lt));
        span.1 = span.1.min(lf);
        span.2 = span.2.max(lt);
    }
    let bytes: u64 = spans.values().map(|s| s.2 - s.1).sum();
    // Memory that is not write-watched is copied whole by every refresh.
    // It was once refreshed only every 120 frames (unmapped pages read
    // one by one cost 14 GB a frame in run 11, before they were
    // remembered): streamed geometry then drew from stale buffers, and
    // the garbage ended runs (the card stopped answering 14-90 frames
    // into the opening cutscene; with every frame it ran on). The pass
    // costs some 30 ms a frame this way.
    static EVERY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let every = *EVERY.get_or_init(|| {
        std::env::var("VICTORY_UNWATCHED_FRAMES").ok().and_then(|v| v.parse().ok()).unwrap_or(1)
    });
    let mut found = Vec::with_capacity(spans.len());
    let mut next_unwatched = std::collections::HashMap::new();
    for &(shadow, from, to) in spans.values() {
        if every > 1 && shadow.unwatched() {
            let id = shadow.id();
            if let Some(&(last, low, high)) = unwatched.get(&id)
                && frame >= last && frame - last < every && low <= from && to <= high
            {
                next_unwatched.insert(id, (last, low, high));
                continue;
            }
            next_unwatched.insert(id, (frame, from, to));
        }
        found.push((shadow.clone(), from, to.min(from + shadow.left(from))));
    }
    let copies = spans.len();
    drop(spans);
    *unwatched = next_unwatched;
    drop(kept);
    #[cfg(feature = "diagnostics")]
    let refreshed = std::time::Instant::now();
    crate::watch::look_at_holes();
    #[cfg(feature = "diagnostics")]
    for (sum, time) in HEAP_SPLIT.iter().zip([looked - started, refreshed - looked]) {
        sum.fetch_add(time.as_nanos() as u64, Ordering::Relaxed);
    }
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    // The first pass and every growth of the set by half.
    let seen = LOGGED.load(Ordering::Relaxed);
    if u64::from(views) > seen + seen / 2 {
        LOGGED.store(u64::from(views), Ordering::Relaxed);
        tracing::info!(
            slots = slots.len(),
            views,
            copies,
            mb = bytes >> 20,
            ms = started.elapsed().as_millis(),
            "buffer views of the heap made ready for shaders that pick them by index"
        );
    }
    found
}

impl State {
    pub(crate) fn reset(&mut self, pipeline: This) {
        // The table entries gone through keep their room (`VICTORY_MEMO_ROOM`,
        // on; `0`: begun empty): begun empty with each recording, the map
        // grew again draw by draw, each growth rehashing it (2 % of the
        // translating threads' time in a profile while driving).
        let mut entries = std::mem::take(&mut self.entries_ready);
        *self = State::default();
        // (The map holds as much as it did until this reset anyway.)
        if crate::toggled!("VICTORY_MEMO_ROOM") && entries.0.capacity() <= EntriesReady::ROOM {
            entries.clear();
            self.entries_ready = entries;
        }
        self.pipeline = pipeline as usize;
    }

    /// The title's topology; console-only ones become host lists (see
    /// [`crate::primitive`]).
    pub(crate) fn set_topology(&mut self, list: &HostList, topology: u32) {
        self.topology = topology;
        self.topology_set = true;
        let host = match topology {
            RECTANGLES => 4,
            TRIANGLE_FAN | LINE_LOOP | QUADS | QUAD_STRIP => {
                once!(topology, "console topology drawn as a triangle list");
                4
            }
            t => t,
        };
        if bind_cache() && self.host_topology == Some(host) {
            return;
        }
        self.host_topology = Some(host);
        // SAFETY: an open list.
        unsafe {
            list.list
                .quiet()
                .IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(host as i32))
        };
    }

    pub(crate) fn set_pipeline(&mut self, pipeline: This) {
        self.pipeline = pipeline as usize;
    }

    /// A host compute library bound its own pipeline, root signature and heaps.
    pub(crate) fn external_compute(&mut self) {
        self.host_pipeline = 0;
        self.host_roots = [0; 2];
        self.host_heaps = [usize::MAX; 2];
        self.host_heaps_set = false;
        // (Forgotten with the root signatures anyway, when `bind` sets ours
        // again: said here too, for whoever reads this first.)
        self.host_args = Default::default();
    }

    /// Masked copies keep the original shaders and PSOs reusable. ReVIctory's
    /// guarded worker queue builds a twin only when a draw needs it.
    pub(crate) fn set_sample_mask(&mut self, mask: u64) {
        self.pixel_mask = victory_shader::emit::quad_pixels(mask);
    }

    fn graphics_pipeline<'a>(&self) -> Option<&'a HostPipeline> {
        let plain = crate::pipeline::host_pipeline(self.pipeline as This)?;
        if self.pixel_mask.is_none() || plain.compute {
            return Some(plain);
        }
        let masked = crate::pipeline::host_pipeline_masked(self.pipeline as This);
        if masked.is_some() {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| tracing::info!("experimental vegetation sample mask active (VICTORY_SAMPLE_MASK=0: baseline)"));
        }
        // Preserve the guarded compiler workers and their frame budget. Never
        // force the driver's compiler onto the submitting thread.
        masked.or(Some(plain))
    }

    pub(crate) fn set_heaps(&mut self, heaps: &[This]) {
        self.heaps = [0; 2];
        for &h in heaps {
            if !h.is_null() {
                let samplers = crate::descriptor::heap(h).samplers();
                self.heaps[usize::from(samplers)] = h as usize;
            }
        }
    }

    fn roots(&mut self, compute: bool) -> &mut Vec<Root> {
        if compute {
            &mut self.compute
        } else {
            &mut self.graphics
        }
    }

    pub(crate) fn set_table(&mut self, compute: bool, slot: u32, handle: u64) {
        set(self.roots(compute), slot, Root::Table(handle));
    }

    pub(crate) fn set_view(&mut self, compute: bool, slot: u32, address: u64) {
        set(self.roots(compute), slot, Root::View(address));
    }

    pub(crate) fn set_constants(&mut self, compute: bool, slot: u32, values: &[u32], offset: u32) {
        let roots = self.roots(compute);
        let s = slot as usize;
        if !matches!(roots.get(s), Some(Root::Constants(_))) {
            set(roots, slot, Root::Constants(Vec::new()));
        }
        if let Root::Constants(c) = &mut roots[s] {
            let end = offset as usize + values.len();
            if c.len() < end {
                c.resize(end, 0);
            }
            c[offset as usize..end].copy_from_slice(values);
        }
    }

    pub(crate) fn set_vertex_buffers(&mut self, start: u32, views: &[VertexView]) {
        for (i, v) in views.iter().enumerate() {
            if let Some(slot) = self.vertex.get_mut(start as usize + i) {
                *slot = *v;
            }
        }
    }

    pub(crate) fn clear_vertex_buffers(&mut self, start: u32, count: u32) {
        for slot in self.vertex.iter_mut().skip(start as usize).take(count as usize) {
            *slot = VertexView::default();
        }
    }

    pub(crate) fn set_index_buffer(&mut self, view: Option<&IndexView>) {
        self.index = view.copied().unwrap_or_default();
    }

    /// Render targets and depth, set on the host list at once, unless it has
    /// the same ones already: the title sets the same targets again and
    /// again, each time a host view per target and a call of the driver
    /// (25,662 times in a frame of another fork). `VICTORY_BIND_CACHE=0`
    /// sets them every time.
    pub(crate) fn set_targets(&mut self, list: &HostList, handles: &[u64], depth: u64) {
        let Some(host) = crate::host::host() else {
            return;
        };
        let prev_targets = if crate::phone_screen::is_youtube_open() && !self.targets.is_empty() {
            let mut prev = Few::<usize, 8>::default();
            for &t in &self.targets {
                prev.push(t);
            }
            Some(prev)
        } else {
            None
        };
        self.target_handles.clear();
        self.target_handles.extend_from_slice(handles);
        self.depth_handle = depth;
        self.targets_set = true;
        self.targets.clear();
        let mut views = Few::<Option<(Option<&'static ID3D12Resource>, Option<D3D12_RENDER_TARGET_VIEW_DESC>)>, 8>::default();
        let mut keys = Few::<TargetKey, 8>::default();
        for &h in handles {
            let Some(record) = crate::descriptor::rtv_record(h) else {
                once!(
                    handle = format_args!("{h:#x}"),
                    "render target without a recorded view"
                );
                continue;
            };
            let Some(texture) = crate::resource::host_resource(record.resource) else {
                // A typed null view (or a target without a host copy) still
                // takes its slot: left out, the next live target would move
                // into it and the pixel shader's outputs reach the wrong
                // targets.
                // shortcut: a view without a description or a format has no
                // null view to stand for it and is left out, as before.
                let null = record
                    .desc()
                    .filter(|d| d.Format.0 != 0 && d.ViewDimension.0 != 0);
                if let Some(desc) = null {
                    views.push(Some((None, Some(desc))));
                    keys.push((0, record.key()));
                }
                continue;
            };
            self.targets.push(record.resource as usize);
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            views.push(Some((Some(texture), record.desc())));
            keys.push((texture.as_raw() as usize, record.key()));
        }
        self.depth = 0;
        self.depth_state = DEPTH_WRITE;
        let dsv = crate::descriptor::dsv_record(depth).and_then(|record| {
            let texture = crate::resource::host_resource(record.resource)?;
            self.depth = record.resource as usize;
            self.depth_state = depth_state(texture, record.depth_desc().as_ref());
            if crate::resource::depth_and_unordered(record.resource) {
                crate::resource::DEPTH_UNORDERED[1].fetch_add(1, Ordering::Relaxed);
            }
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            Some((texture, record))
        });
        let now = (keys, dsv.as_ref().map(|(texture, record)| (texture.as_raw() as usize, record.key())));
        if bind_cache() && self.host_targets.as_ref() == Some(&now) {
            return;
        }
        self.targets_ready = None;
        self.host_targets = Some(now);
        let mut rtvs = Few::<D3D12_CPU_DESCRIPTOR_HANDLE, 8>::default();
        for (texture, desc) in views.iter().flatten() {
            rtvs.push(host.rtv(*texture, desc.as_ref()));
        }
        let dsv = dsv.map(|(texture, record)| host.dsv(texture, record.depth_desc().as_ref()));
        // SAFETY: an open list; the views were just made.
        unsafe {
            list.list.quiet().OMSetRenderTargets(
                rtvs.len() as u32,
                (!rtvs.is_empty()).then_some(rtvs.as_ptr()),
                false,
                dsv.as_ref().map(std::ptr::from_ref),
            )
        };
        if let Some(prev) = prev_targets {
            for &rt in prev.iter() {
                if !self.targets.contains(&rt) {
                    crate::phone_screen::maybe_blit_after_rt(list, rt as This, "rt_switch");
                }
            }
        }
    }

    /// Blits the YouTube phone screen onto any currently bound matching render
    /// target right before a command list closes.
    pub(crate) fn blit_phone_targets(&self, list: &HostList) {
        if !crate::phone_screen::is_youtube_open() {
            return;
        }
        for &rt in &self.targets {
            crate::phone_screen::maybe_blit_after_rt(list, rt as This, "list_close");
        }
    }

    /// Viewports, scissors, the blend factor and the stencil reference: set
    /// on the host list at once, and kept for [`State::replay`].
    pub(crate) fn set_viewports(&mut self, list: &HostList, viewports: &[D3D12_VIEWPORT]) {
        #[cfg(feature = "diagnostics")]
        if let Some(v) = viewports.first() {
            crate::host::spans::viewport(v.Width as u32, v.Height as u32);
        }
        if bind_cache() && self.host_viewports_set && same_viewports(&self.viewports, viewports) {
            return;
        }
        self.viewports.clear();
        self.viewports.extend_from_slice(viewports);
        self.host_viewports_set = true;
        crate::draw::viewports(list, viewports);
    }

    pub(crate) fn set_scissors(&mut self, list: &HostList, rects: &[RECT]) {
        if bind_cache()
            && self.host_scissors_set
            && (if scissor_test() { self.scissors.len() == rects.len() } else { self.scissors.as_slice() == rects })
        {
            if scissor_test() {
                self.scissors.clear();
                self.scissors.extend_from_slice(rects);
            }
            return;
        }
        self.scissors.clear();
        self.scissors.extend_from_slice(rects);
        self.host_scissors_set = true;
        if scissor_test() {
            // The experiment: every rectangle the title sets is widened to
            // the largest target there is, so nothing is cut by one. What
            // the listing shows (`op_text`) stays the title's own.
            let full = RECT {
                left: 0,
                top: 0,
                right: 16384,
                bottom: 16384,
            };
            crate::draw::scissors(list, &vec![full; rects.len()]);
            return;
        }
        crate::draw::scissors(list, rects);
    }

    pub(crate) fn set_blend_factor(&mut self, list: &HostList, factor: Option<&[f32; 4]>) {
        let next = factor.copied();
        if bind_cache() && self.host_blend_set && same_blend(self.blend, next) {
            return;
        }
        self.blend = next;
        self.host_blend_set = true;
        crate::draw::blend_factor(list, factor);
    }

    pub(crate) fn set_stencil_ref(&mut self, list: &HostList, reference: u32) {
        if bind_cache() && self.host_stencil_set && self.stencil == Some(reference) {
            return;
        }
        self.stencil = Some(reference);
        self.host_stencil_set = true;
        crate::draw::stencil_ref(list, reference);
    }

    pub(crate) fn set_depth_bounds(&mut self, list: &HostList, min: f32, max: f32) {
        let next = [min, max];
        if bind_cache() && self.host_depth_bounds_set && same_bounds(self.depth_bounds, next) {
            return;
        }
        self.depth_bounds = Some(next);
        self.host_depth_bounds_set = true;
        crate::draw::depth_bounds(list, min, max);
    }

    /// `list` is a new host list that continues the title's list (it was
    /// cut at a wait for a memory value, `crate::list::cut`): a new host
    /// list has nothing set, so what the title set so far is set again.
    /// The pipeline, the root signatures and the heaps are set by the next
    /// draw or dispatch (`bind`, which is told here that the host list has
    /// none); root arguments, vertex and index buffers by the next draw that
    /// reads them, as what the host list was given is forgotten here
    /// ([`memo_on`]). The dynamic descriptor slots and the tables made in
    /// them stay: the parts before the cut have not run yet, and they are
    /// given back when the title's list is reset.
    /// shortcut: the render target views are made again from the handles'
    /// descriptors as they are now, not as they were when the title set
    /// the targets (a descriptor rewritten in between names another view).
    pub(crate) fn replay(&mut self, list: &HostList) {
        self.part = self.part.wrapping_add(1);
        self.host_pipeline = 0;
        self.host_roots = [0; 2];
        self.host_heaps = [0; 2];
        self.host_heaps_set = false;
        // A new host list has no buffers and no root arguments, and nothing
        // brought up to date in it (its epoch is another anyway).
        self.host_vertex = None;
        self.host_index = None;
        self.targets_ready = None;
        self.host_args = Default::default();
        self.entries_ready.clear();
        self.root_views.clear();
        self.host_topology = None;
        self.host_viewports_set = false;
        self.host_scissors_set = false;
        self.host_blend_set = false;
        self.host_stencil_set = false;
        self.host_depth_bounds_set = false;
        if self.topology_set {
            self.set_topology(list, self.topology);
        }
        self.host_targets = None;
        if self.targets_set {
            let handles = std::mem::take(&mut self.target_handles);
            self.set_targets(list, &handles, self.depth_handle);
        }
        if !self.viewports.is_empty() {
            self.host_viewports_set = true;
            crate::draw::viewports(list, &self.viewports);
        }
        if !self.scissors.is_empty() {
            let rects = std::mem::take(&mut self.scissors);
            self.set_scissors(list, &rects);
        }
        if let Some(factor) = self.blend {
            self.host_blend_set = true;
            crate::draw::blend_factor(list, Some(&factor));
        }
        if let Some(reference) = self.stencil {
            self.host_stencil_set = true;
            crate::draw::stencil_ref(list, reference);
        }
        if let Some([min, max]) = self.depth_bounds {
            self.host_depth_bounds_set = true;
            crate::draw::depth_bounds(list, min, max);
        }
    }

    /// The user-data value of a root argument, as translated shaders read
    /// it: a table's byte offset in its heap, a constant's value.
    fn user_value(&self, compute: bool, slot: u8, root: RootType, dword: u32) -> u32 {
        match (self.roots_ref(compute).get(usize::from(slot)), root) {
            (Some(Root::Table(handle)), RootType::Table) => match self.heap_of(*handle) {
                Some(heap) => (handle - heap.start) as u32,
                None => {
                    once!(
                        handle = format_args!("{handle:#x}"),
                        "descriptor table outside the bound heaps"
                    );
                    0
                }
            },
            (Some(Root::Constants(c)), RootType::Constants) => {
                c.get(dword as usize).copied().unwrap_or(0)
            }
            // The host's own ([`Self::host_word`]): no root argument.
            (_, RootType::Other(_)) => 0,
            _ => {
                once!(
                    slot,
                    ?root,
                    "a shader reads a root argument the title did not set"
                );
                0
            }
        }
    }

    /// A user-data dword the host computes for a translated shader
    /// (`victory_shader::emit::USER_MEMORY_BASE`, `USER_VIEW_ADDRESS`).
    fn host_word(
        &self,
        compute: bool,
        kind: u32,
        slot: u8,
        dword: u32,
        memory: Option<&crate::memory::Ready>,
    ) -> u32 {
        use victory_shader::emit::{USER_MEMORY_BASE, USER_ROOT_ADDRESS, USER_VIEW_ADDRESS, USER_VIEW_BIAS};
        if kind == USER_MEMORY_BASE {
            return memory.map_or(0, |m| m.base);
        }
        // The pixels of each quad a masked pixel shader keeps (all four without a mask).
        if kind == victory_shader::emit::USER_PIXEL_MASK {
            return self.pixel_mask.unwrap_or(0xf);
        }
        // All of every group, unless the dispatch says otherwise. (A split
        // mesh program's mark says nothing to it: `dispatch_mesh`.)
        if kind == victory_shader::emit::USER_DISPATCH_THREADS_X || kind == victory_shader::emit::USER_MESH_SPLIT {
            return 0;
        }
        if kind == USER_ROOT_ADDRESS || kind == USER_ROOT_ADDRESS + 1 {
            return match self.roots_ref(compute).get(usize::from(slot)) {
                Some(&Root::View(address)) if kind == USER_ROOT_ADDRESS => address as u32,
                Some(&Root::View(address)) => (address >> 32) as u32,
                _ => 0,
            };
        }
        if kind == USER_VIEW_BIAS {
            // The view begins on 16 bytes of the copy the address finds
            // (`root_uav`, `root_srv_table`).
            // shortcut: found again here, not taken from the list's slot.
            return match self.roots_ref(compute).get(usize::from(slot)) {
                Some(&Root::View(address)) => crate::shadow::find(address, 1)
                    .map_or(0, |s| (s.offset(address) & 15) as u32),
                _ => 0,
            };
        }
        if kind != USER_VIEW_ADDRESS && kind != USER_VIEW_ADDRESS + 1 {
            once!(kind, "a shader reads a host value this build does not know");
            return 0;
        }
        let address = self.view_address(compute, slot, dword);
        if address == 0 {
            // The first few say what lies there instead.
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
                let view = match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4),
                    _ => None,
                };
                tracing::warn!(slot, dword, ?view, "a shader takes the address of a buffer view that is not there: it reads 0");
            }
        }
        if kind == USER_VIEW_ADDRESS {
            address as u32
        } else {
            (address >> 32) as u32
        }
    }

    /// The title address the view at dword `dword` of the table in root
    /// slot `slot` starts at, 0 without one.
    fn view_address(&self, compute: bool, slot: u8, dword: u32) -> u64 {
        match self.roots_ref(compute).get(usize::from(slot)) {
            Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4)
                .and_then(|view| crate::descriptor::host::view_address(&view))
                .unwrap_or(0),
            _ => 0,
        }
    }

    /// For a shader that reads title memory by address
    /// ([`crate::memory`]): its directory, fault notes and view slots,
    /// with the pages made ready of the root views the list has set and of
    /// the views whose addresses it takes (`t`: the ray-tracing structures
    /// it walks).
    fn memory_ready(
        &self,
        list: &HostList,
        t: &crate::pipeline::Translated,
        compute: bool,
        use_: crate::memory::Use,
    ) -> Option<crate::memory::Ready> {
        let heap = match self.heaps[0] {
            0 => None,
            h => crate::descriptor::heap(h as This).host(),
        }?;
        let (mut addresses, mut constants) = (Vec::new(), Vec::new());
        // (What it may write: its root views of unordered access.)
        let written: Vec<u64> = t
            .used
            .iter()
            .filter(|u| u.kind == ResourceType::Uav && u.root == RootType::Descriptor)
            .filter_map(|u| match self.roots_ref(compute).get(usize::from(u.slot)) {
                Some(&Root::View(address)) => Some(address),
                _ => None,
            })
            .collect();
        for root in self.roots_ref(compute) {
            match root {
                // (Of a program that only walks structures, the structures'
                // views below: its root views are constants and tables.)
                Root::View(address) if use_ != crate::memory::Use::Reads => addresses.push(*address),
                Root::Constants(values) => constants.extend_from_slice(values),
                _ => {}
            }
        }
        for u in &t.host.user_data {
            if u.root == RootType::Other(victory_shader::emit::USER_VIEW_ADDRESS) {
                addresses.push(self.view_address(compute, u.slot, u.dword));
            }
        }
        crate::memory::ready(list, heap, &addresses, &written, &constants, use_, t.threads)
    }

    /// The bound heap holding `handle`.
    fn heap_of(&self, handle: u64) -> Option<&'static crate::descriptor::Heap> {
        self.heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| h.index(handle).is_some())
    }

    /// Diagnostics (`VICTORY_WATCH_DRAW`, `crate::watchdraw`): what a draw
    /// or dispatch of a watched program binds, noted with its list, to be
    /// compared with title memory once the submission's refreshes are done:
    /// the views its tables hold (buffer ranges, constant buffers, the
    /// memory of placed textures), its root views, and the vertex and index
    /// buffers of a draw, and the views it picks from a table by a root
    /// constant. Unordered views count as any other: their ranges are
    /// compared beside what the card wrote (`crate::watchdraw`'s
    /// `look_written`). Views a shader picks from the heap by an index it
    /// computes are not known here.
    /// With `watched` false, for the stale check alone
    /// (`VICTORY_STALE_DRAW`, `crate::watchdraw::stale_bound`): the buffer
    /// ranges only, not the texture slots and memory.
    #[cfg(feature = "diagnostics")]
    fn watch_bound(&self, list: &HostList, p: &HostPipeline, compute: bool, indexed: bool, watched: bool) {
        use crate::watchdraw::{Read, What};
        let copy = |address: u64, len: u64, what: What| -> Option<Read> {
            let shadow = crate::shadow::find(address, len.max(1))?;
            let len = len.min(shadow.left(address));
            Some(if shadow.in_place() {
                Read::InPlace(address as usize, len as usize, what)
            } else {
                Read::Copy(shadow, address as usize, len as usize, what)
            })
        };
        let mut reads = Vec::new();
        let roots = self.roots_ref(compute);
        // A watched program's table views carry where it takes them, for
        // `VICTORY_WATCH_MOTION`.
        let program = if watched { crate::watchdraw::program_index(p.name.as_str()) } else { 0 };
        for (number, stage) in p.stages.iter().enumerate() {
            let t = stage.translated();
            for group in &t.tables.groups {
                let Some(&Root::Table(table)) = roots.get(usize::from(group.slot)) else {
                    continue;
                };
                for u in &group.entries {
                    let handle = table + u64::from(u.table_offset_dwords) * 4;
                    let Some(view) = crate::descriptor::view(handle) else {
                        continue;
                    };
                    let entry = (number as u8, group.slot, u.table_offset_dwords);
                    let what_of = |view: &View| {
                        let what = What::of_view(view);
                        if watched { what.at(entry, program) } else { what }
                    };
                    // A texture's slot: what the host slot shows against the
                    // title's record, now and at the submission.
                    if watched
                        && crate::descriptor::host::is_texture_view(&view)
                        && let Some(heap) = self.heap_of(handle)
                        && let (Some(host), Some(index)) = (heap.host(), heap.index(handle))
                        && index < host.count()
                    {
                        // The slot the card reads: in the table made afresh
                        // for the draw (its bytes into the heap, as
                        // `ambient_tables` has them), else the title's.
                        let made = self.watch_tables.iter().find(|m| m.0 == group.slot).map(|m| m.1).filter(|&m| m != u32::MAX);
                        let read_at = made.map_or(index, |start| (start + u.table_offset_dwords * 4) / 32);
                        let (shown, fresh) = host.watch_bytes(read_at, handle);
                        reads.push(Read::Slot(crate::watchdraw::Slot {
                            heap: std::ptr::from_ref(heap) as usize,
                            index,
                            handle,
                            entry,
                            at_draw: host.watch_slot(index, handle),
                            read_at,
                            fresh: made.is_some(),
                            class_at_draw: crate::watchdraw::classify(&shown, fresh.as_deref()),
                        }));
                    }
                    match &view {
                        View::Constant(address, size) => reads.extend(copy(*address, u64::from(*size), what_of(&view))),
                        View::Sampler(_) | View::ConsoleSampler(_) => {}
                        _ => {
                            if let Some(View::Placed(false, resource, desc)) = crate::descriptor::host::placed_texture(&view) {
                                if !watched {
                                    continue;
                                }
                                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                                let first = crate::resource::first_mip(&desc);
                                if let Some(len) = crate::resource::placed_bytes_from(&resource, first) {
                                    reads.push(Read::Texture(address as usize, len as usize));
                                }
                            } else if let Some(read) = crate::descriptor::host::buffer_copy_with(&view, |shadow, address, len| {
                                if shadow.in_place() {
                                    Read::InPlace(address as usize, len as usize, what_of(&view))
                                } else {
                                    Read::Copy(shadow.clone(), address as usize, len as usize, what_of(&view))
                                }
                            }) {
                                reads.push(read);
                            }
                        }
                    }
                }
                // Views the shader picks from the table by a root constant
                // (`State::tables`' `selected`) that its entries do not name:
                // their buffer ranges too, taken at the descriptor's dword.
                for index in &group.indexed {
                    let constant = self.user_value(compute, index.constant_slot, RootType::Constants, index.constant_dword);
                    let k = index.byte_offset.wrapping_add(constant << index.shift) / 32;
                    if group.entry(k).is_some() {
                        continue;
                    }
                    let Some(view) = crate::descriptor::view(table + u64::from(k) * 32) else {
                        continue;
                    };
                    let what = What::of_view(&view);
                    let what = if watched { what.at((number as u8, group.slot, k * 8), program) } else { what };
                    if !matches!(view, View::Constant(..) | View::Sampler(_) | View::ConsoleSampler(_))
                        && let Some(read) = crate::descriptor::host::buffer_copy_with(&view, |shadow, address, len| {
                            if shadow.in_place() {
                                Read::InPlace(address as usize, len as usize, what)
                            } else {
                                Read::Copy(shadow.clone(), address as usize, len as usize, what)
                            }
                        })
                    {
                        reads.push(read);
                    }
                }
            }
        }
        for root in roots {
            if let Root::View(address) = *root
                && address != 0
            {
                reads.extend(copy(address, 1 << 16, What::of("root view")));
            }
        }
        if !compute {
            for s in 0..32 {
                let v = self.vertex[s];
                if p.slots & 1 << s != 0 && v.address != 0 && v.size != 0 {
                    let what = What { kind: "vertex buffer", slot: s as u32, stride: v.stride, ..What::default() };
                    reads.extend(copy(v.address, u64::from(v.size), what));
                }
            }
            if indexed && self.index.address != 0 && self.index.size != 0 {
                let what = What { kind: "index buffer", format: self.index.format, ..What::default() };
                reads.extend(copy(self.index.address, u64::from(self.index.size), what));
            }
        }
        if crate::watchdraw::stale_level() > 0 {
            crate::watchdraw::stale_bound(list, &reads, self.pipeline);
        }
        if watched {
            crate::watchdraw::bound(list, reads, p.name.as_str());
        }
    }

    /// Whether [`State::watch_bound`] is wanted for a draw of `p`: a watched
    /// program's, or any with the stale check (`VICTORY_STALE_DRAW`). Which.
    #[cfg(feature = "diagnostics")]
    fn watching(p: &HostPipeline) -> Option<bool> {
        let watched = p.any_watched;
        (watched || crate::watchdraw::stale_level() > 0).then_some(watched)
    }

    /// As [`State::prepare_with`], resolving the bound pipeline first.
    fn prepare_with(&mut self, list: &HostList, p: &HostPipeline, indexed: bool, mesh: bool) -> bool {
        if p.compute || p.mesh != mesh {
            once!(mesh, "a draw or mesh dispatch with another kind of pipeline");
            return false;
        }
        if p.rects && self.topology != RECTANGLES {
            // Its geometry stage would turn each triangle into a rectangle.
            once!("a rectangle pipeline drawn with another topology");
        }
        if !self.bind(list, p, false) {
            return false;
        }
        #[cfg(feature = "diagnostics")]
        if let Some(watched) = Self::watching(p) {
            self.watch_bound(list, p, false, indexed, watched);
        }
        let l = &list.list;
        // Vertex buffers the input layout reads: unless the host list was
        // given these same ones last, with nothing changed since that the
        // copies found and brought up to date for them depend on
        // ([`memo_on`]).
        let now = MemoStamp::now_buffer(list);
        let same = |(slots, vertex, stamp): &(u32, [VertexView; 32], MemoStamp)| {
            *slots == p.slots && *stamp == now && (0..32).all(|s| p.slots & 1 << s == 0 || vertex[s] == self.vertex[s])
        };
        if memo_on() && self.host_vertex.as_ref().is_some_and(same) {
            memo_count(Memo::Vertex, true);
        } else {
            let mut views = [D3D12_VERTEX_BUFFER_VIEW::default(); 32];
            let mut count = 0;
            for (slot, (view, &v)) in views.iter_mut().zip(&self.vertex).enumerate() {
                if p.slots & 1 << slot == 0 {
                    continue;
                }
                count = slot + 1;
                if v.address == 0 || v.size == 0 {
                    continue;
                }
                let Some(vb) = crate::shadow::find_any_with(v.address, u64::from(v.size), |shadow| {
                    shadow.refresh(list, v.address, u64::from(v.size));
                    D3D12_VERTEX_BUFFER_VIEW {
                        BufferLocation: shadow.gpu(v.address),
                        SizeInBytes: v.size.min(u32::try_from(shadow.left(v.address)).unwrap_or(u32::MAX)),
                        StrideInBytes: v.stride,
                    }
                }) else {
                    continue;
                };
                *view = vb;
            }
            // SAFETY: an open list; the views name live host buffers.
            unsafe {
                if count > 0 {
                    l.quiet().IASetVertexBuffers(0, Some(&views[..count]));
                }
            }
            self.host_vertex = Some((p.slots, self.vertex, MemoStamp { epoch: list.buffer_epoch(), ..now }));
            memo_count(Memo::Vertex, false);
        }
        if indexed {
            let v = self.index;
            if memo_on() && self.host_index == Some((v, now)) {
                memo_count(Memo::Index, true);
            } else {
                let Some(view) = crate::shadow::find_any_with(v.address, u64::from(v.size), |shadow| {
                    shadow.refresh(list, v.address, u64::from(v.size));
                    D3D12_INDEX_BUFFER_VIEW {
                        BufferLocation: shadow.gpu(v.address),
                        SizeInBytes: v.size.min(u32::try_from(shadow.left(v.address)).unwrap_or(u32::MAX)),
                        Format: DXGI_FORMAT(v.format as i32),
                    }
                }) else {
                    return false;
                };
                // SAFETY: an open list; the view names a live host buffer.
                unsafe { l.quiet().IASetIndexBuffer(Some(&view)) };
                self.host_index = Some((v, MemoStamp { epoch: list.buffer_epoch(), ..now }));
                memo_count(Memo::Index, false);
            }
        }
        const RENDER_TARGET: u32 = 0x4;
        let depth_target_state = if self.depth == 0 {
            0
        } else if self.depth_state == DEPTH_READ {
            let (tested, read) = TESTED_DEPTH.get();
            if read && tested == self.depth {
                DEPTH_READ | SHADER_RESOURCE
            } else {
                DEPTH_READ
            }
        } else {
            DEPTH_WRITE
        };
        let list_epoch = list.epoch();
        if self.targets_ready != Some((list_epoch, depth_target_state)) {
            for &t in &self.targets {
                crate::list::ensure_state(list, t as This, RENDER_TARGET);
                if crate::resource::is_linear_2d_capture_rt(t as This) {
                    list.texture_written(t as This);
                }
            }
            if self.depth != 0 {
                // A depth texture shaders also write: what they wrote, first.
                // Read-only depth draws still pull any pending twin -> depth
                // update without dirtying depth for a redundant depth -> twin copy.
                list.twin_use(self.depth as This, false, self.depth_state != DEPTH_READ);
                crate::list::ensure_state(list, self.depth as This, depth_target_state);
            }
            self.targets_ready = Some((list.epoch(), depth_target_state));
        }
        true
    }

    /// A descriptor a shader reads through a table: its host slot made if
    /// it changed, constant data copied, textures made readable.
    /// What draws and dispatches share: heaps, our root signature, the
    /// pipeline, and per stage the user data, root views and the
    /// descriptors its tables hold.
    /// False if the draw or dispatch must not run: a root SRV it reads
    /// could not be given a view.
    pub(crate) fn bind(&mut self, list: &HostList, p: &HostPipeline, compute: bool) -> bool {
        #[cfg(feature = "diagnostics")]
        self.watch_tables.clear();
        // A pass of ours since the last draw (a depth plane drawn for a
        // copy's use): the title's targets, viewports and the rest again.
        if list.take_title_state_lost() {
            self.replay(list);
        }
        let l = &list.list;
        // Textures picked by index, before anything asks for them.
        self.early_textures(list, p, compute);
        if crate::host::walls_trace() {
            self.walls_census(p, compute);
        }
        // A list without a view heap: one of the title's for the views the
        // host itself puts into heap slots.
        if self.heaps[0] == 0
            && p.needs_view_heap
            && let Some(heap) = crate::descriptor::lent_heap()
        {
            once!("a dispatch without a view heap that needs one gets the title's");
            self.heaps[0] = heap;
        }
        // Heaps first: a root signature with directly indexed heaps must be
        // set after them, with both a view heap and a sampler heap bound.
        // (`VICTORY_FALLBACK_HEAPS=1`, codec-d/cool_fox 641835a4: a host
        // heap of one slot for one the title did not set; else only those it
        // set, as before.)
        let fallback = crate::host::fallback_heaps();
        if (fallback && !self.host_heaps_set) || self.host_heaps != self.heaps {
            let mut view_heap: Option<ID3D12DescriptorHeap> = None;
            let mut sampler_heap: Option<ID3D12DescriptorHeap> = None;
            for &h in &self.heaps {
                if h == 0 {
                    continue;
                }
                let title_heap = crate::descriptor::heap(h as This);
                if let Some(host_heap) = title_heap.host() {
                    if title_heap.samplers() {
                        sampler_heap = Some(host_heap.heap.clone());
                    } else {
                        view_heap = Some(host_heap.heap.clone());
                    }
                }
            }
            if fallback && view_heap.is_none() {
                view_heap = crate::host::host().and_then(|h| h.fallback_view_heap().cloned());
            }
            if fallback && sampler_heap.is_none() {
                sampler_heap = crate::host::host().and_then(|h| h.fallback_sampler_heap().cloned());
            }
            let mut heaps: Vec<Option<ID3D12DescriptorHeap>> = Vec::with_capacity(2);
            if let Some(h) = view_heap {
                list.keep(&h);
                heaps.push(Some(h));
            }
            if let Some(h) = sampler_heap {
                list.keep(&h);
                heaps.push(Some(h));
            }
            if !heaps.is_empty() {
                // SAFETY: an open list and shader-visible heaps.
                unsafe { l.quiet().SetDescriptorHeaps(&heaps) };
            }
            self.host_heaps = self.heaps;
            self.host_heaps_set = true;
            self.host_roots = [0; 2];
        }
        // The depth target a draw only tests, for the views of it that the
        // draw's shaders read (`readable`).
        let tested = if !compute && self.depth_state == DEPTH_READ {
            self.depth
        } else {
            0
        };
        TESTED_DEPTH.set((tested, false));
        let root = p.root.as_raw() as usize;
        if self.host_roots[usize::from(compute)] != root {
            // SAFETY: an open list and a live root signature.
            unsafe {
                if compute {
                    l.quiet().SetComputeRootSignature(&p.root);
                } else {
                    l.quiet().SetGraphicsRootSignature(&p.root);
                }
            }
            self.host_roots[usize::from(compute)] = root;
            // A root signature set leaves no root argument set.
            self.host_args[usize::from(compute)].clear();
        }
        // By host object: a title pipeline released and another made at its
        // address is another host pipeline (the list keeps the old one).
        if self.host_pipeline != p.pso.as_raw() as usize {
            // SAFETY: an open list and a live pipeline.
            unsafe { l.quiet().SetPipelineState(&p.pso) };
            self.host_pipeline = p.pso.as_raw() as usize;
            // The title may release the pipeline before it submits the list.
            list.bind_pipeline(&p.name, &p.pso, &p.root);
            list.time_pipeline(&p.name);
        }
        for stage in &p.stages {
            let t = stage.translated();
            STORES.set(t.stores);
            if t.stores && crate::picked::on() && crate::picked::picks(&stage.shader, &t.picks) {
                crate::picked::runs_in(list);
            }
            let made = self.tables(list, &t.tables, compute);
            STORES.set(true);
            // A depth plane this draw reads was drawn just now
            // (`HostList::twin_use`): our pass took the pipeline, root
            // signature, targets and the rest that were set above. The
            // title's again, and bound from the start (the plane is up to
            // date then, and nothing draws it again).
            if list.take_title_state_lost() && !self.rebinding {
                self.replay(list);
                self.rebinding = true;
                let bound = self.bind(list, p, compute);
                self.rebinding = false;
                return bound;
            }
            if made.iter().any(|m| m.1 == u32::MAX) {
                once!("a draw whose descriptor table found no free slots is dropped");
                return false;
            }
            if stage.shader.ambient.is_some() || stage.shader.probe.is_some() {
                self.ambient_tables.clear();
                self.ambient_tables.extend(made.iter().copied());
            }
            #[cfg(feature = "diagnostics")]
            if stage.shader.watched {
                self.watch_tables.retain(|w| !made.iter().any(|m| m.0 == w.0));
                self.watch_tables.extend(made.iter().copied());
            }
            // What the shader stores through root views and raw addresses is
            // copied back into title memory afterwards.
            let writes = (t.stores || !write_skip())
                && !crate::pipeline::builder_quarantined(self.pipeline as This);
            // Title memory by address: what the shader finds it by.
            let needs_vas = t.host.root_srvs.contains(&victory_shader::emit::SLOT_MEMORY_VAS);
            let memory = if t.host.root_srvs.contains(&victory_shader::emit::SLOT_MEMORY) || needs_vas {
                // Only through a store by address: what it stores through
                // views is declared with them.
                let use_ = if crate::pipeline::is_builder(self.pipeline as This) || writes && t.stores_by_address {
                    crate::memory::Use::Builds { back: writes }
                } else {
                    crate::memory::Use::Reads
                };
                let Some(ready) = self.memory_ready(list, t, compute, use_) else {
                    once!("a shader that reads title memory by address without a view heap to hold its views: the draw is dropped");
                    return false;
                };
                if needs_vas && ready.vas.is_none() {
                    once!("a shader requires the AMD hardware BVH page VA table, which is unavailable: the draw is dropped");
                    return false;
                }
                Some(ready)
            } else {
                None
            };
            if let Some((param, dwords)) = stage.user_data {
                // (A root signature holds 64 dwords.)
                let mut room = [0u32; 64];
                let mut more = Vec::new();
                let values: &mut [u32] = match room.get_mut(..dwords as usize) {
                    Some(values) => values,
                    None => {
                        more.resize(dwords as usize, 0);
                        &mut more
                    }
                };
                for u in &t.host.user_data {
                    if let RootType::Other(kind) = u.root {
                        values[u.index as usize] =
                            self.host_word(compute, kind, u.slot, u.dword, memory.as_ref());
                        continue;
                    }
                    let fresh = made
                        .iter()
                        .find(|m| m.0 == u.slot && u.root == RootType::Table);
                    values[u.index as usize] = match fresh {
                        Some(&(_, offset)) => offset,
                        None => self.user_value(compute, u.slot, u.root, u.dword),
                    };
                }
                #[cfg(feature = "diagnostics")]
                {
                    self.user.clear();
                    self.user.extend_from_slice(values);
                }
                // (Unless the host list holds these values there already.)
                if !self.host_args[usize::from(compute)].holds(param, HostArg::Constants(values)) {
                    // SAFETY: an open list; `values` covers the parameter.
                    unsafe {
                        if compute {
                            l.quiet().SetComputeRoot32BitConstants(param, dwords, values.as_ptr().cast(), 0);
                        } else {
                            l.quiet().SetGraphicsRoot32BitConstants(param, dwords, values.as_ptr().cast(), 0);
                        }
                    }
                }
            }
            for (views, srv) in [(&stage.root_cbvs, false), (&stage.root_srvs, true)] {
                for &(slot, param) in views {
                    if srv && slot == victory_shader::emit::SLOT_MEMORY {
                        // Ours: the directory of title memory by address.
                        // (It lives as long as the process and the list
                        // holds it.)
                        if let Some(m) = &memory {
                            self.set_root_view(list, compute, param, RootKind::Srv, m.directory);
                        }
                        continue;
                    }
                    if srv && slot == victory_shader::emit::SLOT_MEMORY_VAS {
                        // Ours: the page GPU VA table for AMD hardware BVH.
                        if let Some(vas) = memory.as_ref().and_then(|m| m.vas) {
                            self.set_root_view(list, compute, param, RootKind::Srv, vas);
                        }
                        continue;
                    }
                    if srv && slot == victory_shader::emit::SLOT_STRIDES {
                        // Ours, not the title's: the shader picks buffers
                        // from the view heap by an index it computes.
                        match self.heap_buffers(list) {
                            // (The table lives as long as the heap the list
                            // holds.)
                            Some(gpu) => self.set_root_view(list, compute, param, RootKind::Srv, gpu),
                            None => once!("a shader picks buffers from a view heap that is not set"),
                        }
                        continue;
                    }
                    let tabled = srv && crate::pipeline::host::bounded_root_srvs();
                    let Some(&Root::View(address)) = self.roots_ref(compute).get(usize::from(slot))
                    else {
                        once!(slot, "a shader reads a root view the title did not set");
                        // A table left unset is undefined: a null view.
                        if tabled && !self.root_srv_table(list, None, param, compute, false) {
                            return false;
                        }
                        continue;
                    };
                    // The shader adds the bytes a raw view begins early by.
                    let biased = srv
                        && t.host.user_data.iter().any(|u| {
                            u.slot == slot
                                && u.root == RootType::Other(victory_shader::emit::USER_VIEW_BIAS)
                        });
                    if tabled {
                        if !self.root_srv_table(list, Some(address), param, compute, biased) {
                            return false;
                        }
                        continue;
                    }
                    let Some(mut gpu) = self.root_view_ready(list, address, srv) else {
                        continue;
                    };
                    if biased {
                        gpu -= u64::from(self.host_word(
                            compute,
                            victory_shader::emit::USER_VIEW_BIAS,
                            slot,
                            0,
                            None,
                        ));
                    }
                    // (The address is in live memory.)
                    self.set_root_view(list, compute, param, if srv { RootKind::Srv } else { RootKind::Cbv }, gpu);
                }
            }
            for &(slot, param) in &stage.root_uavs {
                if slot == victory_shader::emit::SLOT_FAULTS {
                    // Ours: where shaders note the pages they found empty.
                    // (The buffer lives as long as the process and the list
                    // holds it.)
                    if let Some(m) = &memory {
                        self.set_root_view(list, compute, param, RootKind::Uav, m.faults);
                    }
                    continue;
                }
                if slot == victory_shader::emit::SLOT_AMD_EXT {
                    // AMD shader-extension magic UAV (`u0, space2147420894`):
                    // intercepted at PSO compile time and never dereferenced by
                    // the GPU, but D3D12 requires a valid bound root descriptor.
                    if let Some(m) = &memory {
                        self.set_root_view(list, compute, param, RootKind::Uav, m.faults);
                    }
                    continue;
                }
                let address = match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::View(address)) => Some(address),
                    _ => {
                        once!(slot, "a shader writes through a root view the title did not set");
                        None
                    }
                };
                if !self.root_uav(list, address, param, compute, writes) {
                    return false;
                }
            }
        }
        // Depth textures it writes through unordered access: their colour
        // twins hold what they lack from here on.
        list.twins_written();
        true
    }

    /// Binds a root UAV: a raw unordered access view of the title buffer's
    /// host copy from `address` on, as a one-view table (a null view
    /// without an address, without a host copy shaders can write, or at an
    /// address not on 16 bytes), or as a root descriptor with
    /// `VICTORY_ROOT_SRV_DIRECT=1` (the dispatch is dropped then if there
    /// is nothing to bind). With `writes`, what the shader stored is copied
    /// back into title memory when the list has run. False if the draw
    /// must be dropped.
    /// shortcut: a root view has no size: the view, the refresh and the
    /// copy back cover all that is left of the title's buffer
    /// (`VICTORY_ROOT_UAV_MB` sets a limit for all three).
    fn root_uav(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        param: u32,
        compute: bool,
        writes: bool,
    ) -> bool {
        const UNORDERED: i32 = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0;
        static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let limit = *LIMIT.get_or_init(|| {
            std::env::var("VICTORY_ROOT_UAV_MB")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .map_or(u64::MAX, |mb| mb << 20)
        });
        let find = |a: u64| {
            let s = crate::shadow::find(a, 1)?;
            // SAFETY: a live buffer.
            let flags = unsafe { s.buffer.GetDesc() }.Flags;
            if flags.0 & UNORDERED == 0 {
                once!("a root UAV of a buffer whose host copy shaders cannot write");
                return None;
            }
            Some(s)
        };
        let ready = |a: u64, s: &std::sync::Arc<crate::shadow::Shadow>| {
            let len = s.left(a).min(limit);
            s.refresh(list, a, len);
            if writes {
                #[cfg(feature = "diagnostics")]
                crate::host::wide_write(a, len, self.pipeline);
                s.shader_writes(list, a, len);
            }
        };
        if !crate::pipeline::host::bounded_root_srvs() {
            let Some((a, s)) = address.and_then(|a| Some((a, find(a)?))) else {
                once!("a root UAV with nothing to bind: the draw is dropped");
                return false;
            };
            ready(a, &s);
            // From the 16 bytes below: the shader adds the rest.
            let gpu = s.gpu(a) - (s.offset(a) & 15);
            // (The address is in a live buffer.)
            self.set_root_view(list, compute, param, RootKind::Uav, gpu);
            return true;
        }
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some((heap, host)) = heap.and_then(|h| Some((h, h.host()?))) else {
            once!("a root UAV without a bound view heap: the draw is dropped");
            return false;
        };
        let key = (std::ptr::from_ref(heap) as usize, address.unwrap_or(0));
        let (index, shadow) = match self.root_uav_slots.get(&key) {
            Some((index, shadow)) => (*index, address.zip(shadow.clone())),
            None => {
                let shadow = address.and_then(|a| find(a).map(|s| (a, s)));
                let Some(index) = Self::take_dynamic(host, 1) else {
                    return false;
                };
                self.dynamic.push((key.0, index, 1));
                if let Some((a, s)) = &shadow {
                    let offset = s.offset(*a);
                    // Raw views start on 16 bytes: from the 16 bytes
                    // below, and the shader adds the rest to its offsets
                    // (`victory_shader::emit::USER_VIEW_BIAS`). (An address
                    // not on 16 bytes got a null view at first: the
                    // builder's counters are at such addresses.)
                    let bias = offset & 15;
                    host.raw_uav_at(index, &s.buffer, offset - bias, s.left(*a).min(limit) + bias);
                }
                if shadow.is_none() {
                    host.null_raw_uav_at(index);
                }
                self.root_uav_slots
                    .insert(key, (index, shadow.as_ref().map(|(_, s)| s.clone())));
                (index, shadow)
            }
        };
        if let Some((a, s)) = &shadow {
            ready(*a, s);
        }
        let handle = host.gpu_handle(index);
        // (The slot is in the bound view heap.)
        self.set_root_view(list, compute, param, RootKind::Table, handle.ptr);
        true
    }

    /// Allocates `count` dynamic descriptor slots from `host`. On exhaustion,
    /// first drains any queued dynamic-slot releases on the dedicated
    /// `victory-dyn-release` worker and reclaims idle per-lane chunks, then
    /// settles completed GPU fences and drains again so retired submissions
    /// return their slots immediately instead of dropping draws or smearing
    /// frames.
    fn take_dynamic(host: &crate::descriptor::host::HostHeap, count: u32) -> Option<u32> {
        host.dynamic(count).or_else(|| {
            drain_dyn_releases();
            host.reclaim_lane_chunks();
            host.dynamic(count).or_else(|| {
                crate::host::settle_for_fence();
                drain_dyn_releases();
                host.reclaim_lane_chunks();
                host.dynamic(count)
            })
        })
    }

/// Binds a root SRV as a one-view table
    /// ([`crate::pipeline::host::bounded_root_srvs`]): a raw view of the
    /// title buffer's host copy from `address` to the copy's end, or a null
    /// view (no address, no host copy, or an address not on 16 bytes). One
    /// dynamic slot per address per list, given back with the list's
    /// others. False if no slot could be had or no view heap is bound.
    fn root_srv_table(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        param: u32,
        compute: bool,
        biased: bool,
    ) -> bool {
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some((heap, host)) = heap.and_then(|h| Some((h, h.host()?))) else {
            once!("a root SRV without a bound view heap: the draw is dropped");
            return false;
        };
        // A view that begins early is another view than one that does not
        // (title addresses stay below bit 63).
        let key = (
            std::ptr::from_ref(heap) as usize,
            address.unwrap_or(0) | u64::from(biased) << 63,
        );
        let (index, shadow) = match self.root_srv_slots.get(&key) {
            Some((index, shadow)) => (*index, address.zip(shadow.clone())),
            None => {
                let shadow = address.and_then(|a| crate::shadow::find_root(a).map(|s| (a, s)));
                let Some(index) = Self::take_dynamic(host, 1) else {
                    return false;
                };
                self.dynamic.push((key.0, index, 1));
                self.root_srv_slots
                    .insert(key, (index, shadow.as_ref().map(|(_, s)| s.clone())));
                match &shadow {
                    Some((a, s)) => {
                        let offset = s.offset(*a);
                        if biased {
                            // From the 16 bytes below; the shader adds the
                            // rest (`victory_shader::emit::USER_VIEW_BIAS`).
                            let bias = offset & 15;
                            host.raw_at(index, &s.buffer, offset - bias, s.left(*a) + bias);
                        } else if offset.is_multiple_of(16) {
                            host.raw_at(index, &s.buffer, offset, s.left(*a));
                        } else {
                            // Raw views start on 16 bytes; one from the
                            // aligned start would shift every read.
                            once!(
                                address = format_args!("{a:#x}"),
                                "a root SRV not on 16 bytes reads zeros"
                            );
                            host.null_raw_at(index);
                        }
                    }
                    None => host.null_raw_at(index),
                }
                (index, shadow)
            }
        };
        // As for root descriptors (`root_view`): all that is left of the
        // buffer is brought up to date. The first 1 MiB only left what lay
        // past it stale (most mesh vertex streams reach further).
        if let Some((a, s)) = &shadow {
            s.refresh(list, *a, s.left(*a));
        }
        let handle = host.gpu_handle(index);
        // (The slot is in the bound view heap.)
        self.set_root_view(list, compute, param, RootKind::Table, handle.ptr);
        true
    }

    /// For a shader that picks buffers from the view heap by an index it
    /// computes (SM 6.6 dynamic resources): the GPU address of the heap's
    /// table of element strides, with every buffer view of the heap given
    /// its host slot and its memory brought up to date when `list` is
    /// submitted. Tables tell us which views a draw reads; nothing tells
    /// us which of the heap's a computed index names, so all of them are
    /// made ready, once per list.
    /// shortcut: the buffers are read, not written: what such a shader
    /// writes through a picked unordered access view stays in the host
    /// copy. A list refreshes them where it first runs such a shader;
    /// title writes recorded later in the same list are not seen.
    fn heap_buffers(&self, list: &HostList) -> Option<u64> {
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let host = heap.host()?;
        let gpu = host.strides_gpu()?;
        // One key per list, as textures have: no title resource is there.
        // (`VICTORY_SWEEP_PER_HEAP=1`, codec-d/cool_fox c64fc9b4: one per
        // heap's table of strides, whose GPU address is aligned; tagged so it
        // is not a title resource's.)
        const ONCE: usize = usize::MAX - 0x5e;
        let per_heap = sweep_per_heap();
        let use_id = list.use_id();
        let done = self.heap_buffers_done.get();
        if done.0 == use_id && (!per_heap || done.1 == gpu) {
            return Some(gpu);
        }
        self.heap_buffers_done.set((use_id, gpu));
        if !list.first_use(if per_heap { gpu as usize | 1 } else { ONCE }) {
            return Some(gpu);
        }
        // The refreshes of the pass go to the first such list submitted in a
        // frame, whichever began it.
        if !per_heap && crate::host::aside::on() && crate::host::aside::sweep_first() {
            list.picks_from(std::ptr::from_ref(heap) as usize);
        }
        // The list may outlive the title's heap object, which owns the table.
        if let Some(buffer) = host.strides_buffer() {
            list.keep(buffer);
        }
        // With the texture pass beside the lists: a few of the slots it handed
        // back, in each list that comes here.
        let textures_aside = textures_aside();
        if textures_aside {
            handed_textures(list, heap, host, handed_ms());
        }
        // The pass itself once per frame: per list it ran up to 51 times a
        // frame over 81,000 views and 4,100 host copies, 18 s of every
        // frame (2026-11-24, run 11).
        // shortcut: what the title writes into such buffers between lists
        // of one frame is seen a frame late.
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        let frame = crate::frame::current();
        let last = if per_heap { &host.buffer_frame } else { &FRAME };
        if last.swap(frame, Ordering::Relaxed) == frame {
            return Some(gpu);
        }
        let started = std::time::Instant::now();
        let mut stage = crate::timeline::span("the heap pass: begun, or done here");
        if crate::host::aside::on() {
            let at = std::ptr::from_ref(heap) as usize;
            list.refreshes_coming(at, move || {
                crate::descriptor::with_heap(at, |heap| {
                    // The list retains the original stride buffer. A newly
                    // allocated heap at the same CPU address has another one.
                    heap.host()
                        .filter(|h| !per_heap || h.strides_gpu() == Some(gpu))
                        .map(|h| heap_buffer_pass(heap, h, frame))
                })
                    .flatten()
                    .unwrap_or_default()
            });
        } else {
            for (shadow, from, to) in heap_buffer_pass(heap, host, frame) {
                shadow.refresh(list, from, to - from);
            }
        }
        #[cfg(feature = "diagnostics")]
        let refreshed = std::time::Instant::now();
        stage.next("the heap pass: textures");
        // Beside the lists: asked for, and this list goes on.
        if !(textures_aside && crate::host::aside::texture_pass(std::ptr::from_ref(heap) as usize)) {
            self.heap_textures(list, heap, host);
        }
        stage.end();
        #[cfg(feature = "diagnostics")]
        HEAP_SPLIT[2].fetch_add(refreshed.elapsed().as_nanos() as u64, Ordering::Relaxed);
        HEAP_BUFFER_PASSES.fetch_add(1, Ordering::Relaxed);
        HEAP_BUFFER_MICROS.fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        Some(gpu)
    }

    /// Runs the pass that uploads textures picked by index
    /// ([`State::heap_textures`]) where nothing has asked for it yet
    /// ([`early_budgets`]): once a frame for a few milliseconds, at the
    /// frame's first draw with a view heap set, and with a larger budget
    /// of its own before every draw whose pixel shader is one of the
    /// title's bake programs. The uploads are recorded into `list` ahead
    /// of the draw being bound, as the world's pass records them.
    fn early_textures(&self, list: &HostList, p: &HostPipeline, compute: bool) {
        let (early_ms, bake_ms) = early_budgets();
        if compute || (early_ms == 0 && bake_ms == 0) {
            return;
        }
        let bake = bake_ms > 0 && p.is_bake;
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        // The milliseconds this frame's bake draws have taken so far: a
        // frame has several, and together they get `bake_ms`.
        static BAKED_MS: AtomicU64 = AtomicU64::new(0);
        let frame = crate::frame::current();
        // Looked at before it is written: every graphics draw of all the
        // list threads passes here, and a swap writes the line each time.
        let first = FRAME.load(Ordering::Relaxed) != frame && FRAME.swap(frame, Ordering::Relaxed) != frame;
        if first {
            BAKED_MS.store(0, Ordering::Relaxed);
        }
        let left = bake_ms.saturating_sub(BAKED_MS.load(Ordering::Relaxed));
        let budget = if bake && left > 0 {
            // What a bake may read must be there now: up to 2 GiB.
            (left, 2 << 30)
        } else if first && early_ms > 0 {
            (early_ms, 64 << 20)
        } else {
            return;
        };
        let Some(heap) = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
        else {
            return;
        };
        let Some(host) = heap.host() else {
            return;
        };
        let bake = bake && left > 0;
        let aside = textures_aside();
        // What it samples, if that can be told. (The frame's first draw stands
        // for the whole pass of the frame: with no thread beside the lists to
        // ask for it, this one does it.)
        let picks = match bake && bake_exact() && (aside || !first) {
            true => self.bake_picks(p, host.count()),
            false => crate::bake::Picks::All,
        };
        let alone = matches!(picks, crate::bake::Picks::These(..));
        if bake && !alone && !first && bake_exact() {
            let (writes, noted) = host.texture_news();
            if !noted && BAKE_SERVED.load(Ordering::Relaxed) == writes + 1 {
                return;
            }
        }
        let n = EARLY_TEXTURE_PASSES[usize::from(bake)].fetch_add(1, Ordering::Relaxed) + 1;
        if bake && n.is_power_of_two() {
            let [slots, due, ..] = HEAP_TEXTURES_QUEUE.each_ref().map(|c| c.load(Ordering::Relaxed));
            tracing::info!(
                frame,
                bakes = n,
                queued_at_the_last_pass = slots,
                due_at_the_last_pass = due,
                uploaded_so_far = HEAP_TEXTURES.load(Ordering::Relaxed),
                "a draw of the title's decoration bake: textures picked by index are uploaded first (VICTORY_BAKE_TEXTURES_MS=0: not)"
            );
        }
        let began = std::time::Instant::now();
        if aside && !bake {
            // The frame's first draw: the pass beside the lists is asked for
            // (no list waits for it), and this list takes on a few of the
            // slots it handed back.
            handed_textures(list, heap, host, early_ms.min(handed_ms()));
            if crate::host::aside::texture_pass(std::ptr::from_ref(heap) as usize) {
                return;
            }
        }
        // Fast path for exact decoration bakes (`Picks::These`): flip any
        // already-completed upload-ahead slots non-blockingly and check if all
        // sampled slots are already shown & up to date. Avoids blocking every
        // bake draw on `texture_pass_here()` and `ahead::wait_idle()` (waiting
        // for unrelated world texture uploads) when this draw's own slots are
        // ready — which previously stacked up to 100+ ms inside a single list.
        let slots_ready = |slots: &[u32]| {
            slots.iter().all(|&s| heap.handle(s).is_some_and(|h| host.texture_slot_made_from(s, h)))
        };
        if let crate::bake::Picks::These(ref slots, _) = picks {
            host.texture_slots_flip();
            if slots_ready(slots)
                && host.texture_slots_due_of(slots, frame + BAKE_AHEAD[0]).is_empty()
                && !host.texture_news_touches_slots(slots)
            {
                if let crate::bake::Picks::These(_, read) = picks {
                    list.defer_host(move || crate::bake::submitted(&read));
                }
                if bake {
                    let elapsed = began.elapsed();
                    BAKED_MS.fetch_add(elapsed.as_millis() as u64, Ordering::Relaxed);
                    crate::bake::took(true, elapsed);
                }
                if first {
                    crate::host::aside::texture_pass(std::ptr::from_ref(heap) as usize);
                }
                return;
            }
        }
        // A bake samples what it picks now: the pass beside the lists ends
        // its piece and waits until this one is done, any pending uploads ahead
        // needed by this bake land (within the bake's time) and their slots
        // show them, and this pass serves the rest, its uploads in this list.
        let held = (aside && bake).then(|| {
            let held = crate::host::aside::texture_pass_here();
            host.texture_slots_flip();
            match &picks {
                crate::bake::Picks::These(slots, _) => {
                    let serials: Vec<u64> = slots
                        .iter()
                        .filter_map(|&s| {
                            let h = heap.handle(s)?;
                            if host.texture_slot_made_from(s, h) {
                                return None;
                            }
                            let texture = match crate::descriptor::view(h)? {
                                View::Placed(false, resource, desc) if resource[0] != 1 => {
                                    let address = u64::from(desc[10]) | (u64::from(desc[11]) << 32);
                                    crate::resource::placed_known(address, &resource)?
                                }
                                View::Shader(object, _)
                                    if object != 0 && crate::resource::title_fills(object as This) =>
                                {
                                    object as This
                                }
                                _ => return None,
                            };
                            crate::resource::made_copy(texture).map(|c| c.serial)
                        })
                        .collect();
                    if !serials.is_empty() {
                        let until = began + std::time::Duration::from_millis(budget.0);
                        let landed = crate::texture::ahead::wait_for_serials(&serials, until);
                        host.texture_slots_flip();
                        if !landed {
                            once!("a draw of the title's decoration bake went on before every upload ahead had landed");
                        }
                    }
                }
                _ => {
                    let until = began + std::time::Duration::from_millis(budget.0);
                    let landed = crate::texture::ahead::wait_idle(until);
                    host.texture_slots_flip();
                    if !landed {
                        once!("a draw of the title's decoration bake went on before every upload ahead had landed");
                    }
                }
            }
            held
        });
        // (What the waiting took is the bake's too.)
        let budget = if aside && bake {
            (budget.0.saturating_sub(began.elapsed().as_millis() as u64).max(1), budget.1)
        } else {
            budget
        };
        let read = match picks {
            crate::bake::Picks::These(slots, read) => {
                PASS_SLOTS.set(Some(slots));
                Some(read)
            }
            crate::bake::Picks::Watch(read) => Some(read),
            crate::bake::Picks::All => None,
        };
        if let Some(read) = read {
            list.defer_host(move || crate::bake::submitted(&read));
        }
        PASS_BUDGET.set(Some((budget.0, budget.1, bake)));
        crate::texture::BAKING.set(bake && bake_exact());
        self.heap_textures(list, heap, host);
        crate::texture::BAKING.set(false);
        PASS_BUDGET.set(None);
        PASS_SLOTS.set(None);
        if bake {
            BAKED_MS.fetch_add(began.elapsed().as_millis() as u64, Ordering::Relaxed);
            crate::bake::took(alone, began.elapsed());
        }
        drop(held);
        if alone && first {
            crate::host::aside::texture_pass(std::ptr::from_ref(heap) as usize);
        }
    }

    /// The slots a draw of the decoration bake samples, of a heap of `count`
    /// (`crate::bake`): from the constant buffer and the decorations its pixel
    /// shader reads through tables.
    fn bake_picks(&self, p: &HostPipeline, count: u32) -> crate::bake::Picks {
        let range = |t: &crate::pipeline::Translated, kind: ResourceType, stride: u32| {
            let mut of = t.used.iter().filter(|u| u.kind == kind && u.root == RootType::Table && u.stride == stride);
            let u = of.next().filter(|_| of.next().is_none())?;
            let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(u.slot)) else {
                return None;
            };
            match crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4)? {
                View::Constant(address, size) if kind == ResourceType::Cbv => Some((address, u64::from(size))),
                view if kind == ResourceType::Srv => crate::descriptor::host::buffer_range(&view),
                _ => None,
            }
        };
        let stage = p
            .stages
            .iter()
            .find(|s| DECORATION_BAKE_PIXEL_SHADERS.contains(&s.shader.hash.as_str()));
        let of = stage.map(|stage| {
            let t = stage.translated();
            (range(t, ResourceType::Cbv, 0), range(t, ResourceType::Srv, crate::bake::RECORD))
        });
        let (constants, records) = of.unwrap_or_default();
        crate::bake::picks(constants, records, count)
    }

    /// The queue's side of the card accounting line
    /// (`crate::resource::card_accounting`, which says what the line
    /// holds): the slots that are due, by what their texture has on the
    /// card. Off unless `VICTORY_CARD_ACCOUNTING=1`; then at the first pass
    /// that finds the card without room, and every five seconds after it.
    /// Nothing is made, uploaded or counted as used here. For 18,000 due
    /// slots: 18,000 looks at a title slot and at the texture it views, a
    /// lock each, some milliseconds of the thread that records the frame.
    fn card_accounting(
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        frame: u64,
        room: bool,
    ) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_CARD_ACCOUNTING").is_some_and(|v| v == "1")) {
            return;
        }
        // When the next line is due (0: none yet, the card has had room).
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let now = crate::host::now_ms().max(1);
        let next = NEXT.load(Ordering::Relaxed);
        // (With levels on demand the card may never be without room: the
        // lines then start with the first texture made that way.)
        let by_level = crate::tiles::STATS[4].load(Ordering::Relaxed) > 0;
        let due_now = if next == 0 { !room || by_level } else { now >= next };
        if !due_now || NEXT.compare_exchange(next, now + 5000, Ordering::Relaxed, Ordering::Relaxed).is_err() {
            return;
        }
        // Due slots; of them uploaded before; of them viewing nothing the
        // title fills; and the textures (each once) whose host copy is
        // alive, with their bytes on the card.
        let mut due = [0u64; 5];
        // Textures (each once) that never had a host copy, and ones whose
        // host copy was let go: where their memory is, and its bytes.
        let (mut never, mut gone) = (Vec::new(), Vec::new());
        let mut seen = std::collections::BTreeSet::new();
        for (index, uploaded) in host.texture_slots_all_due(frame) {
            due[0] += 1;
            due[1] += u64::from(uploaded);
            let state = match heap.handle(index).and_then(crate::descriptor::view) {
                Some(View::Placed(false, resource, desc)) if resource[0] != 1 => {
                    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                    match crate::resource::placed_known(address, &resource) {
                        Some(texture) => crate::resource::copy_state(texture),
                        // No title texture was made for it: the pass never
                        // got as far as making one.
                        None => Some((0, crate::resource::placed_bytes(&resource).unwrap_or(0), address)),
                    }
                }
                Some(View::Shader(object, _)) if crate::resource::title_fills(object as This) => {
                    crate::resource::copy_state(object as This)
                }
                _ => None,
            };
            let Some((state, bytes, memory)) = state else {
                due[2] += 1;
                continue;
            };
            if !seen.insert(memory) {
                continue;
            }
            match state {
                2 => {
                    due[3] += 1;
                    due[4] += bytes;
                }
                1 => gone.push((memory, bytes)),
                _ => never.push((memory, bytes)),
            }
        }
        crate::resource::card_accounting(room, due, never, gone);
    }

    /// The texture side of [`State::heap_buffers`]: textures the title fills
    /// itself (streamed pages, layout-library copies) whose views sit in the
    /// view heap are created (placed textures have no host texture until
    /// something reads them) and uploaded, as a table read would do, for
    /// shaders that pick them by a computed index. Within a budget of bytes
    /// per frame and in all; the rest waits for later lists and frames.
    /// The most recently written slots first (`TextureQueue::due`); slots
    /// draws read through tables are not in the queue.
    /// shortcut: uploaded once, and again only when the title rewrites the
    /// slot. A placed texture not all mapped yet is uploaded with what is
    /// there and looked at again (1, 2, 4, ... frames later, at most about
    /// a second): uploaded again when more of it is mapped. Pages mapped
    /// in place of others, and contents changed with no descriptor write,
    /// are missed (hook the page-mapping events for those).
    /// `VICTORY_HEAP_TEXTURES=0` turns it off.
    /// The whole pass, here and now, its uploads recorded into `list`.
    fn heap_textures(
        &self,
        list: &HostList,
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
    ) {
        let began = std::time::Instant::now();
        Self::texture_pass(Some(list), heap, host, How::Whole);
        TEXTURE_PASS_NS[1].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    /// [`State::heap_textures`], as `how` says: the whole pass with a list;
    /// a piece of it on the thread beside the lists, without one (slots
    /// that need a list are handed back to the lists, `HostHeap::handed`);
    /// or the slots handed back, with a list.
    fn texture_pass(
        list: Option<&HostList>,
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        how: How,
    ) -> End {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_TEXTURES").is_none_or(|v| v != "0")) {
            return End::Done;
        }
        // (The queue's own steps once a pass: not again for each piece of
        // one beside the lists, nor for the slots handed back.)
        let first_piece = match how {
            How::Whole => true,
            How::Aside { first, .. } => first,
            How::Handed { .. } => false,
        };
        let aside = matches!(how, How::Aside { .. });
        let handed_back = matches!(how, How::Handed { .. });
        let memory = crate::host::host().and_then(|h| h.video_memory());
        // `VICTORY_TEXTURE_STAGE_MB` sets it: a backlog of tens of thousands of
        // textures (a scene's first minutes) then drains in fewer frames.
        static PER_FRAME_MB: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
        let asked = *PER_FRAME_MB.get_or_init(|| {
            std::env::var("VICTORY_TEXTURE_STAGE_MB").ok().and_then(|v| v.trim().parse::<u64>().ok())
        });
        let per_frame = match asked {
            Some(mb) => mb << 20,
            None => {
                let base = staging_budget_per_frame(memory.map(|[budget, ..]| budget));
                // (`VICTORY_RESIDENCY=1` with 32 GiB of RAM or less: 128 MiB.)
                if crate::residency::limited_host_ram() { base.min(128 << 20) } else { base }
            }
        };
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        static SPENT: AtomicU64 = AtomicU64::new(0);
        let frame = crate::frame::current();
        if FRAME.swap(frame, Ordering::Relaxed) != frame {
            SPENT.store(0, Ordering::Relaxed);
        }
        // No more of them are made while the card has no room
        // (`resource::room`): by what is alive now, not by what was ever
        // staged (4 GB in all, after which later textures stayed empty for
        // the run). The ones nothing names any more are let go, which
        // makes room again: so the slots are still looked at (the pass
        // returned here, and a slot whose texture had been streamed out
        // kept its host copy for as long as the card was full).
        let mut room = crate::resource::room(memory);
        // Bytes uploaded by this pass since the card was last asked
        // whether it has room: asked again every 32 MiB (a pass may upload
        // 192 MB and more, and one asking a pass let the queue run some
        // 400 MB past its line while the world loaded: run 193).
        let mut since_asked = 0u64;
        if !room {
            HEAP_TEXTURES_FULL.fetch_add(1, Ordering::Relaxed);
            once!("textures picked by index: the card has no room for more; they wait");
        }
        let mut refused = 0;
        // Bytes of copies made small on a full card by this pass.
        let mut small_spent = 0u64;
        if first_piece {
            // Room again: the slots held back while the card was full are due
            // now (`full_card_pass`), and the textures made small then are
            // made again with their levels (`regrow_small`).
            if room {
                host.texture_slots_room(frame);
                regrow_small(memory);
            }
            // Slots whose texture's memory the runtime mapped, unmapped or
            // wrote since the last pass are due again.
            host.texture_slots_remapped(frame);
            host.texture_slots_short(frame);
            // The slots of textures whose first level with memory (levels on
            // demand), or whose host copy for one with more levels, changed since
            // the last pass are made again from it; those whose new view's upload
            // has run are made from that.
            host.texture_views_remade();
            host.texture_slots_flip();
            // And with room, the textures whose upload left a held level
            // without the card's memory are uploaded again.
            if room {
                host.texture_slots_waiting(frame);
            }
        }
        let baking = crate::texture::BAKING.get();
        // A bake whose textures are known: those of them that are due, or
        // would be looked at within the frames a bake looks ahead.
        let picked = if baking { PASS_SLOTS.take() } else { None };
        let of_a_bake = picked.is_some();
        // Slots handed back to the lists by the pass beside them, each with
        // what that pass found of it (`HostHeap::handed`).
        let mut handed: Vec<(u32, crate::host::aside::HandedSlot)> = Vec::new();
        let (mut due, on_time) = if let Some(slots) = picked {
            (host.texture_slots_due_of(&slots, frame + BAKE_AHEAD[0]), 0)
        } else if let How::Handed { .. } = how {
            handed = host.handed.lock().unwrap_or_else(|e| e.into_inner()).take(512);
            // (Served since by another pass, or written again: what the
            // queue holds now is the pass's.)
            let (now, gone): (Vec<_>, Vec<_>) =
                handed.into_iter().partition(|&(index, slot)| host.texture_slot_due_as(index, slot.write, frame));
            handed = now;
            host.handed.lock().unwrap_or_else(|e| e.into_inner()).release(&gone);
            let due: Vec<(u32, u64)> = handed.iter().map(|&(index, slot)| (index, slot.write)).collect();
            (due, HEAP_TEXTURES_QUEUE[1].load(Ordering::Relaxed) as usize)
        } else {
            let (mut due, census) = host.texture_slots_due(frame, if baking { 1 << 16 } else { 4096 });
            // (Those that are due later after all that are due.)
            let on_time = due.len();
            if aside {
                // Not those handed back to the lists and waiting there.
                let handed = host.handed.lock().unwrap_or_else(|e| e.into_inner());
                if handed.len() > 0 {
                    due.retain(|&(index, write)| !handed.holds(index, write));
                }
            }
            HEAP_TEXTURES_WAITING.store(census[0], Ordering::Relaxed);
            for (count, now) in HEAP_TEXTURES_QUEUE.iter().zip(census) {
                count.store(now, Ordering::Relaxed);
            }
            (due, on_time)
        };
        if baking && !of_a_bake {
            let known: std::collections::HashSet<u32> = due.iter().map(|&(index, _)| index).collect();
            static AHEAD: AtomicU64 = AtomicU64::new(u64::MAX);
            let again = AHEAD.swap(frame, Ordering::Relaxed) == frame;
            let (ahead, _) = host.texture_slots_due(frame + BAKE_AHEAD[usize::from(again)], 1 << 16);
            due.extend(ahead.into_iter().filter(|(index, _)| !known.contains(index)));
        }
        // Where the card's memory is, and what the due slots would need
        // (`VICTORY_CARD_ACCOUNTING=1`; a line when the card first has no
        // room, and every five seconds after it).
        if first_piece {
            Self::card_accounting(heap, host, frame, room);
        }
        // The frames in about four seconds, between 16 and 256: how long a
        // slot with nothing to upload waits at most for its next look. In
        // frames alone it was 120: four minutes at the opening cutscene's
        // half a frame per second, while the title streams by the clock.
        // (About a second before the runtime told of the memory it maps:
        // the looks are now only for what that does not tell.)
        static PASSED: AtomicU64 = AtomicU64::new(0);
        // (What the last pass found, for the pieces of a pass after its first
        // and the slots handed back: their `took` would be a piece's.)
        static MOST: AtomicU64 = AtomicU64::new(16);
        let now = crate::host::now_ms();
        let most = if first_piece {
            let took = now.saturating_sub(PASSED.swap(now, Ordering::Relaxed)).max(1);
            // (`took` is since the last pass, of any heap and list: several a
            // frame, so this was often 256 frames, 13-18 s at 14-20 frames a
            // second; `VICTORY_TEXTURE_LOOK_MS` counts by the frame's time.)
            let most = match look_ms() {
                Some(ms) => (ms / frame_ms(frame, now)).clamp(1, 256),
                None => (4000 / took).clamp(16, 256),
            };
            MOST.store(most, Ordering::Relaxed);
            most
        } else {
            MOST.load(Ordering::Relaxed)
        };
        // What a table entry of a texture a shader samples says.
        let sampled = UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot: 0,
        };
        // Also within a time per pass: the pass runs on a thread that
        // records the frame, and making and staging 192 MB of textures took
        // 1.6-2.2 s of each of the world's first twenty frames (run 20).
        // The rest waits for the next frames, as it does past the bytes.
        static SPAN_MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let span = std::time::Duration::from_millis(*SPAN_MS.get_or_init(|| {
            std::env::var("VICTORY_TEXTURE_STAGE_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(250)
        }));
        // A backlog (a scene's first minutes: 22,000 slots due, 2-3 minutes of black
        // surfaces at 192 MB a frame) gets three times the bytes and the time until it
        // drains; `VICTORY_TEXTURE_CATCHUP=0` keeps the plain budget.
        static CATCHUP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let catchup = *CATCHUP.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_CATCHUP").is_none_or(|v| v != "0"));
        let (per_frame, span) = if catchup && on_time >= 1024 { (per_frame * 3, span * 3) } else { (per_frame, span) };
        // A run made early (`State::early_textures`) has a budget of its
        // own: its bytes on top of what the frame has spent so far.
        // (Not `most`: that is the longest wait between looks, used below.)
        let (span, bytes_at_most) = match PASS_BUDGET.get() {
            Some((ms, bytes, _)) => {
                (std::time::Duration::from_millis(ms), SPENT.load(Ordering::Relaxed).saturating_add(bytes))
            }
            None => (span, per_frame),
        };
        // (`VICTORY_RESIDENCY=1`, codec-d/cool_fox: the frame's ceiling while
        // the system is short of memory, after the catch-up and early budgets;
        // not for a bake, which samples its textures at once.)
        let required = PASS_BUDGET.get().is_some_and(|(_, _, bake)| bake);
        let bytes_at_most = if required || asked.is_some() {
            bytes_at_most
        } else {
            crate::residency::prefetch_limit(
                bytes_at_most,
                crate::residency::pressured(),
                crate::residency::critical_commit(),
                crate::residency::limited_host_ram(),
                crate::texture::live_staging_bytes(),
            )
        };
        // A pass beside the lists counts its time from its first piece, and
        // ends a piece at its end (or when a list wants to run the pass
        // itself); the slots handed back have a time of their own.
        let (began, until) = match how {
            How::Whole => (std::time::Instant::now(), None),
            How::Aside { began, until, .. } => (began, Some(until)),
            How::Handed { until } => (std::time::Instant::now(), Some(until)),
        };
        if !handed_back {
            BAKE_SERVED.store(0, Ordering::Relaxed);
        }
        let mut served = true;
        let mut end = End::Done;
        // Where in `due` the pass is, for the slots handed back it did not
        // get to.
        let mut reached = 0usize;
        for (index, write) in due {
            reached += 1;
            if SPENT.load(Ordering::Relaxed) >= bytes_at_most || began.elapsed() > span {
                served = false;
                end = End::Budget;
                break;
            }
            if until.is_some_and(|until| std::time::Instant::now() >= until)
                || (aside && crate::host::aside::TEXTURE_PASS_WANTED.load(Ordering::Relaxed) > 0)
            {
                served = false;
                end = End::Piece;
                break;
            }
            let handed_slot = handed.get(reached - 1).map(|&(_, slot)| slot);
            // A slot that needs a list, on the thread beside the lists: left to
            // them, the queue as it is ([`crate::host::aside::Handed`]).
            let hand_back = |same: bool, soon: bool| {
                HANDED_BACK.fetch_add(1, Ordering::Relaxed);
                host.handed
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .hand(index, crate::host::aside::HandedSlot { write, same, soon });
            };
            // A placed texture whose memory is not mapped (not streamed in
            // yet, or streamed out again: the heap keeps tens of thousands
            // of such views) gets no host texture; looked at again soon (a
            // title writes a texture's view before its pages are mapped,
            // and the pass runs early in a frame). One of which some is
            // mapped (a texture streaming in: its smaller mips lie at the
            // start of its memory and arrive first) is uploaded with what
            // is there, and again when more is. (It was uploaded again
            // every 120 frames, changed or not; and asked by its first
            // page alone, one whose first page is the one missing counted
            // as not there.)
            // A slot uploaded whole is looked at again a few times
            // (`RECHECK_FRAMES`): the title writes a texture's view, and
            // may fill the texture's memory itself only afterwards, with
            // no descriptor write and nothing from the runtime to tell of
            // it. The host copy then kept what the memory held at the
            // first look for the rest of the run. The look reads 48 KiB;
            // only a changed texture is uploaded again.
            // `VICTORY_HEAP_RECHECK=0`: uploaded once, as before.
            // One found changed by such a look is looked at in the next frame
            // again: the textures left that change unnoticed are ones the
            // title paints all the time through another view of their pages
            // (all their blocks are shown at other addresses too), and each
            // was shown four frames late, over and over.
            let mut again_in = RECHECK_FRAMES[0];
            // (A slot handed back was looked at by the pass that handed it:
            // found changed, if it was one to look at again.)
            if handed_slot.is_some_and(|slot| slot.soon) {
                again_in = 1;
            }
            if handed_slot.is_none()
                && !host.shows_none(index)
                && let Some((at, len, print, looks, uploaded)) = host.texture_slot_checked(index)
            {
                let key = (std::ptr::from_ref(host) as usize, index);
                let unsteady = || {
                    recheck_always() && UNSTEADY.lock().unwrap_or_else(|e| e.into_inner()).contains(&key)
                };
                let past = usize::from(looks) + 1 >= RECHECK_FRAMES.len();
                if past {
                    UNSTEADY_LOOKS[1].fetch_add(1, Ordering::Relaxed);
                }
                if crate::texture::fingerprint(at, len) == print {
                    HEAP_TEXTURES_RECHECKED[0].fetch_add(1, Ordering::Relaxed);
                    match RECHECK_FRAMES.get(usize::from(looks) + 1) {
                        Some(wait) => {
                            host.texture_slot_recheck(index, write, frame + wait, (at, len), print, looks + 1, uploaded)
                        }
                        // One found changed before: looked at again at the
                        // last step, for as long as it stays in the queue.
                        None if unsteady() => {
                            let wait = RECHECK_FRAMES[RECHECK_FRAMES.len() - 1];
                            host.texture_slot_recheck(index, write, frame + wait, (at, len), print, looks, uploaded)
                        }
                        None => host.texture_slot_done(index, write, None),
                    }
                    continue;
                }
                if past {
                    UNSTEADY_LOOKS[2].fetch_add(1, Ordering::Relaxed);
                }
                if recheck_always() {
                    let mut set = UNSTEADY.lock().unwrap_or_else(|e| e.into_inner());
                    if set.len() < UNSTEADY_MOST && set.insert(key) {
                        UNSTEADY_LOOKS[0].fetch_add(1, Ordering::Relaxed);
                    }
                }
                if recheck_soon() {
                    again_in = 1;
                }
                let n = HEAP_TEXTURES_RECHECKED[1].fetch_add(1, Ordering::Relaxed);
                if n < 200 || n.is_multiple_of(1000) {
                    // Whether its pages are the title's at other addresses
                    // too: what is written there is told of there alone.
                    let elsewhere = crate::inplace::shown_elsewhere(at as usize & !0xffff, (at + len) as usize);
                    let first = heap.handle(index).and_then(crate::descriptor::view).map_or(0, |view| match view {
                        View::Placed(false, _, desc) => crate::resource::first_mip(&desc),
                        _ => 0,
                    });
                    // Of its pages, those the runtime's table of streamed pages
                    // shows (VICTORY_SOFT_PAGES), and how long ago one of them
                    // was last changed there (each change tells this pass).
                    let (table_pages, stamped) = crate::soft::texture_pages(at as usize, len as usize);
                    tracing::warn!(
                        first_level = first,
                        blocks_shown_elsewhere = elsewhere.len(),
                        table_pages,
                        table_changed_frames_ago = ?stamped.map(|at| frame.saturating_sub(at)),
                        slot = index,
                        address = format_args!("{at:#x}"),
                        bytes = len,
                        frames_after_upload = frame.saturating_sub(uploaded),
                        looks,
                        changed = n + 1,
                        "a texture picked by index was found changed since its upload by a look at its bytes (told by a notice if table_changed_frames_ago is \
                         that small; gone if none of its pages is there): looked at and uploaded again"
                    );
                }
            }
            let mut partly = None;
            let mut there = None;
            let mut placed_clamp: Option<(u64, u32)> = None;
            let mut unclamp_after: Option<(u64, u32)> = None;
            let slot_handle = heap.handle(index);
            let slot_view = slot_handle.and_then(crate::descriptor::view);
            if let Some(View::Placed(false, resource, desc)) = &slot_view {
                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let first = crate::resource::first_mip(desc);
                let len = crate::resource::placed_bytes_from(resource, first).unwrap_or(1);
                let mapped = crate::texture::mapped_bytes(address as *const u8, len as usize);
                if mapped == 0 {
                    HEAP_TEXTURES_AWAY.fetch_add(1, Ordering::Relaxed);
                    // Streamed out: what the slot showed is let go.
                    host.texture_slot_gone(index);
                    host.texture_slot_later(index, write, frame, most);
                    continue;
                }
                host.texture_slot_here(index);
                there = Some(mapped);
                // Not read while bytes come into it ([`crate::soft::coming_waits`]).
                if crate::soft::coming_waits() && !baking && crate::soft::coming(address as usize, (address + len) as usize) {
                    let since = host.texture_slot_since(index).map_or(0, |(since, ..)| since);
                    if waits_whole(0, len, since, crate::host::now_ms(), 500) {
                        crate::soft::COMING_READ[1].fetch_add(1, Ordering::Relaxed);
                        host.texture_slot_later(index, write, frame, 4);
                        continue;
                    }
                }
                if mapped < len {
                    // Not shown before all its levels are there ([`whole_levels_ms`]).
                    // When coarse levels are already completely mapped and `partly_clamp`
                    // can clamp the view to them, show the coarse mips immediately if
                    // the slot is currently empty/grey instead of holding a grey stand-in
                    // for 500 ms.
                    let clamp_ready =
                        crate::resource::partly_clamp() && crate::resource::has_whole_level(resource, first, mapped);
                    let wait_cap = if clamp_ready {
                        if host.shows_none(index) { 0 } else { whole_levels_ms().min(50) }
                    } else {
                        whole_levels_ms()
                    };
                    let since = host.texture_slot_since(index).map_or(0, |(since, ..)| since);
                    if !baking && waits_whole(mapped, len, since, crate::host::now_ms(), wait_cap) {
                        WHOLE_WAITS.fetch_add(1, Ordering::Relaxed);
                        // (Soon again, whatever the looks before.)
                        host.texture_slot_later(index, write, frame, 4);
                        continue;
                    }
                    if mapped <= host.texture_slot_mapped(index) {
                        HEAP_TEXTURES_PARTLY[0].fetch_add(1, Ordering::Relaxed);
                        host.texture_slot_later(index, write, frame, most);
                        continue;
                    }
                    if !crate::texture::committed(address as *const u8, 1) {
                        HEAP_TEXTURES_PARTLY[2].fetch_add(1, Ordering::Relaxed);
                    }
                    partly = Some(mapped);
                    if crate::resource::partly_clamp() {
                        // Show the first level whose memory is all there: the
                        // rest reads as black until it arrives. Tightening the
                        // clamp (or clamping a brand-new texture) happens before
                        // showing; relaxing an existing clamp waits until the
                        // newly arrived levels have been uploaded.
                        let whole = crate::resource::first_whole_level(resource, first, mapped);
                        match crate::resource::placed_known(address, resource) {
                            Some(texture) if crate::resource::partly_shown(texture) > whole => {
                                unclamp_after = Some((address, whole));
                            }
                            known => {
                                placed_clamp = Some((address, whole));
                                if let Some(texture) = known
                                    && crate::resource::show_whole_from(texture, whole)
                                {
                                    crate::descriptor::host::levels_changed(address);
                                }
                            }
                        }
                    }
                } else {
                    // Defer unclamping (`show_whole_from(..., 0)`) until after
                    // the newly arrived top levels finish uploading on the GPU,
                    // preventing 1-frame black/corrupt flashes of unuploaded mip 0.
                    unclamp_after = Some((address, 0));
                }
            }
            // A texture object the host renders to or writes holds the
            // host's own contents: nothing to bring up to date, and this
            // pass is no use of it (its host copy is made when something
            // uses it, and its slots then: `descriptor::make_waiting`).
            if let Some(&View::Shader(object, _)) = slot_view.as_ref()
                && crate::resource::buffer_bytes(object as This).is_none()
                && !crate::resource::title_fills(object as This)
            {
                host.texture_slot_done(index, write, None);
                continue;
            }
            let holds_texture = !full_known_copy()
                || slot_view.as_ref().is_none_or(crate::descriptor::host::is_texture_view);
            if !room && holds_texture {
                let has_its_texture = reupload_when_full()
                    && slot_handle.is_some_and(|handle| host.texture_slot_made_from(index, handle));
                let has_its_texture = has_its_texture
                    || (full_known_copy()
                        && slot_view.as_ref().is_some_and(|view| match view {
                            View::Placed(false, resource, desc) if resource[0] != 1 => {
                                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                                crate::resource::placed_known(address, resource).is_some_and(|texture| {
                                    crate::resource::copy_covers(texture, crate::resource::first_mip(desc))
                                })
                            }
                            _ => false,
                        })
                        && {
                            HEAP_TEXTURES_FULL_KNOWN.fetch_add(1, Ordering::Relaxed);
                            true
                        });
                let small = !has_its_texture
                    && slot_view.as_ref().is_some_and(|view| {
                        let Some(bytes) = small_on_full_card(view, memory, small_spent) else {
                            return false;
                        };
                        small_spent += bytes;
                        HEAP_TEXTURES_SMALL[0].fetch_add(1, Ordering::Relaxed);
                        HEAP_TEXTURES_SMALL[1].fetch_add(bytes, Ordering::Relaxed);
                        if small_asks_room() {
                            crate::vram::want_room(wanted_bytes(view).saturating_sub(bytes));
                        }
                        if let View::Placed(false, resource, desc) = view {
                            let at = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                            let first = crate::resource::first_mip(desc);
                            note_small(at, crate::resource::placed_bytes_from(resource, first).unwrap_or(1));
                        }
                        true
                    });
                if !has_its_texture && !small {
                    refused += 1;
                    if let Some(handle) = slot_handle {
                        if let Some(view) = &slot_view {
                            crate::vram::want_room(wanted_bytes(view));
                        }
                        host.texture_slot_unkeep(index, handle);
                    }
                    if full_card_pass() {
                        host.texture_slot_held(index, write, frame + most);
                        if refused > 1024 {
                            end = End::Budget;
                            break;
                        }
                    } else if refused > 256 {
                        end = End::Budget;
                        break;
                    }
                    continue;
                }
                let n = if small { 0 } else { HEAP_TEXTURES_REUPLOADED_FULL.fetch_add(1, Ordering::Relaxed) + 1 };
                if n == 1 || (n > 0 && n.is_multiple_of(500)) {
                    tracing::info!(
                        so_far = n,
                        slot = index,
                        "a texture already on the card is brought up to date although the card has no room for new ones"
                    );
                }
            }
            if !crate::residency::admit_texture_pass(required) {
                served = false;
                end = End::Budget;
                break;
            }
            let shows_other = !baking
                && crate::resource::held_only()
                && slot_handle.is_some_and(|handle| host.texture_slot_shows_other(index, handle));
            let late = !shows_other
                && !baking
                && crate::descriptor::host::show_after()
                && slot_handle.is_some_and(|handle| !host.texture_slot_made_from(index, handle));
            let view = if shows_other || late {
                slot_view
            } else {
                slot_handle.and_then(|handle| host.mirror(index, handle, true))
            };
            let at_once = || {
                if late && let Some(handle) = slot_handle {
                    let _ = host.mirror(index, handle, true);
                }
            };
            let placed = view.as_ref().and_then(crate::descriptor::host::placed_texture);
            let resource = match placed.as_ref().or(view.as_ref()) {
                Some(&View::Shader(resource, _)) => resource as This,
                _ => {
                    at_once();
                    host.texture_slot_done(index, write, None);
                    continue;
                }
            };
            if placed.is_some()
                && let Some((address, target)) = placed_clamp
                && crate::resource::show_whole_from(resource, target)
            {
                crate::descriptor::host::levels_changed(address);
            }
            let texture = crate::resource::host_resource(resource);
            let title_fills = texture.is_some_and(crate::texture::title_written);
            if !title_fills {
                at_once();
                // a render target, a depth or unordered access texture: the host's own
                host.texture_slot_done(index, write, None);
                continue;
            }
            // A texture that has a staging buffer now is one draws read
            // through a table: they upload it, and check it at every
            // submission that samples it.
            let tabled = crate::texture::is_staged(resource);
            // The host copy holds these very bytes: nothing to upload.
            let first = match (&placed, &view) {
                (Some(_), Some(View::Placed(_, _, desc))) => crate::resource::first_mip(desc),
                _ => 0,
            };
            // (A slot handed back as one to upload is not read through
            // again here: the pass that handed it back found it changed.)
            let same = !tabled
                && handed_slot.is_none_or(|slot| slot.same)
                && crate::texture::unchanged(resource, first);
            if same {
                // Its bytes are in, or on the way there in a list before:
                // shown after a list of ours, which the pass beside the lists
                // has not. Also defer if the copy's upload has not landed on
                // the GPU yet (prevents mirroring in-flight/recycled VRAM).
                let landed = crate::resource::copy_landed(resource);
                let after_list = !landed
                    || (late && texture.is_some_and(crate::pool::fresh) && !crate::texture::ahead::there(resource));
                if after_list && list.is_none() {
                    hand_back(true, again_in == 1);
                    continue;
                }
                HEAP_TEXTURES_SAME.fetch_add(1, Ordering::Relaxed);
                if placed.is_some()
                    && let Some((address, whole)) = unclamp_after
                    && crate::resource::partly_shown(resource) > whole
                {
                    if after_list {
                        if let Some(list) = list {
                            let raw = resource as usize;
                            list.defer_host(move || {
                                crate::descriptor::host::levels_unclamp_after(raw, address, whole);
                            });
                        }
                    } else if crate::resource::show_whole_from(resource, whole) {
                        crate::descriptor::host::levels_changed(address);
                    }
                }
                if shows_other && let Some(handle) = heap.handle(index) {
                    if after_list {
                        if let Some(list) = list {
                            host.texture_slot_flip(list, index, handle);
                        }
                    } else {
                        let _ = host.mirror(index, handle, true);
                    }
                }
                if after_list {
                    if !shows_other
                        && let Some(handle) = heap.handle(index)
                        && let Some(list) = list
                    {
                        host.texture_slot_show_after(list, index, handle);
                    }
                } else {
                    at_once();
                }
                let again = partly.map(|mapped| (frame + 1, mapped));
                let memory = if again.is_none() && heap_recheck() { crate::texture::title_span(resource, first) } else { None };
                match memory {
                    Some((at, len)) => {
                        let print = crate::texture::fingerprint(at, len);
                        host.texture_slot_recheck(index, write, frame + again_in, (at, len), print, 0, frame);
                    }
                    None => host.texture_slot_done(index, write, again),
                }
                continue;
            }
            // The first upload of a texture no list has used: on a queue of
            // its own, and the slot shows it as soon as that has run.
            let to_ahead = late && !tabled && texture.is_some_and(crate::pool::fresh);
            // On the thread beside the lists, what the copy queue turns down
            // for the bytes on their way, or for commit, is not handed back
            // (the lists would make it): it waits for room, within this
            // piece, or stays due for the next.
            if aside && to_ahead {
                if !crate::residency::allow_staging_growth(false) {
                    served = false;
                    end = End::Budget;
                    break;
                }
                let wait_until = until.unwrap_or_else(std::time::Instant::now).min(began + span);
                if crate::texture::ahead::busy() && !crate::texture::ahead::wait_room(wait_until) {
                    served = false;
                    end = End::Piece;
                    break;
                }
                let _ = crate::residency::take_staging_deferred();
            }
            let ahead = if to_ahead {
                crate::texture::ahead::take(resource, first, there.filter(|_| partly.is_none()).unwrap_or(u64::MAX))
            } else {
                None
            };
            if let Some(ahead) = &ahead {
                use crate::texture::ahead::Taken;
                let (Taken::New(job) | Taken::Known(job)) = ahead;
                if placed.is_some()
                    && let Some((address, whole)) = unclamp_after
                    && crate::resource::partly_shown(resource) > whole
                {
                    let raw = resource as usize;
                    job.then(move || {
                        if crate::resource::show_whole_from(raw as This, whole) {
                            crate::descriptor::host::levels_changed(address);
                        }
                    });
                }
                if let Some(handle) = heap.handle(index) {
                    host.texture_slot_show_ahead(job, index, handle);
                    AHEAD_SLOTS.fetch_add(1, Ordering::Relaxed);
                }
                if let Taken::New(job) = ahead {
                    crate::texture::ahead::send(job);
                }
            }
            let late = late && ahead.is_none();
            if ahead.is_none() {
                let Some(list) = list else {
                    // Beside the lists: a staging buffer refused or put off
                    // leaves the slot due, as below; else it is the lists'.
                    if crate::residency::take_staging_deferred() || crate::residency::upload_refused() {
                        served = false;
                        end = End::Budget;
                        break;
                    }
                    hand_back(false, again_in == 1);
                    continue;
                };
                if let Some(view) = &view {
                    // (What was found mapped of it a moment ago is not asked
                    // again, unless the host copy may need more.)
                    crate::texture::PICKING.set(Some(there.filter(|_| partly.is_none()).unwrap_or(u64::MAX)));
                    let _ = crate::residency::take_staging_deferred();
                    readable(list, sampled.kind, view);
                    crate::texture::PICKING.set(None);
                }
            }
            // A staging buffer refused or put off (`crate::residency`) leaves
            // the slot due: marking it served would lose its only retry.
            if ahead.is_none()
                && (crate::residency::take_staging_deferred() || crate::residency::upload_refused())
            {
                served = false;
                end = End::Budget;
                break;
            }
            if let Some((since, waited, away, looked)) = host.texture_slot_since(index) {
                use crate::texlate::{Kind, note};
                note(if waited { Kind::Waited } else { Kind::Ready }, since);
                note(Kind::Noticed, away);
                if looked {
                    note(Kind::Looked, away);
                }
            }
            // (Without a list here only an upload ahead, which shows the slot
            // itself: neither of these.)
            if placed.is_some()
                && ahead.is_none()
                && let Some((address, whole)) = unclamp_after
                && crate::resource::partly_shown(resource) > whole
                && let Some(list) = list
            {
                let raw = resource as usize;
                list.defer_host(move || {
                    crate::descriptor::host::levels_unclamp_after(raw, address, whole);
                });
            }
            if shows_other
                && let Some(handle) = heap.handle(index)
                && let Some(list) = list
            {
                host.texture_slot_flip(list, index, handle);
            }
            if late
                && let Some(handle) = heap.handle(index)
                && let Some(list) = list
            {
                host.texture_slot_show_after(list, index, handle);
            }
            #[cfg(feature = "diagnostics")]
            if crate::book::on()
                && let Some(texture) = texture.filter(|t| crate::pool::fresh(t))
                && let Some(list) = list
            {
                use windows::core::Interface;
                let raw = texture.as_raw() as usize;
                let asked = crate::host::submissions();
                list.defer_host(move || {
                    let (started, finished) = crate::host::submissions();
                    crate::book::note(raw, || {
                        format!(
                            "; upload for slot {index} recorded at submissions {asked:?}, sent as submission {started} (finished {finished}) at {:.3} s",
                            crate::host::now_ms() as f64 / 1e3
                        )
                    });
                });
            }
            // A texture view the host refuses removes the device: name it.
            static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !GONE.load(Ordering::Relaxed)
                && let Some(why) = crate::descriptor::host::device_removed()
            {
                GONE.store(true, Ordering::Relaxed);
                let text: String = format!("{view:?}").chars().take(300).collect();
                tracing::error!(why, slot = index, "the host device went while textures picked by index were made ready; last: {text}");
                crate::host::log_removal_context();
                return End::Done;
            }
            let (bytes, whole) = crate::texture::staged(resource, there.is_none()).unwrap_or((0, true));
            // Not all of it there: looked at again next frame, and from
            // then on as a slot with nothing new (a placed texture: until
            // more of it is mapped; a texture object at an address the
            // title mapped: again in 120 frames, as before).
            let again = match partly {
                Some(mapped) => Some((frame + 1, mapped)),
                None => (!whole).then_some((frame + 120, 0)),
            };
            if again.is_some() {
                HEAP_TEXTURES_PARTLY[1].fetch_add(1, Ordering::Relaxed);
            }
            if tabled {
                // Nothing was staged here, so nothing is counted or spent,
                // and the staging buffer stays: taking it away made the
                // next draw that reads the texture through a table stage,
                // detile and upload all of it once more.
                HEAP_TEXTURES_TABLED.fetch_add(1, Ordering::Relaxed);
                host.texture_slot_done(index, write, again);
                continue;
            }
            // Uploaded: the list holds the staging buffer until it has run;
            // a table read, or the next look at a texture not all mapped
            // yet, makes it anew. (Kept for those until now: every partly
            // streamed texture of the heap held a staging buffer of its full
            // size for good.)
            let memory = if again.is_none() && heap_recheck() {
                crate::texture::staged_memory(resource)
            } else {
                None
            };
            crate::texture::unstage(resource);
            SPENT.fetch_add(bytes, Ordering::Relaxed);
            since_asked += bytes;
            if room && since_asked >= 32 << 20 {
                since_asked = 0;
                room = crate::resource::room(crate::host::host().and_then(|h| h.video_memory()));
            }
            HEAP_TEXTURE_BYTES.fetch_add(bytes, Ordering::Relaxed);
            HEAP_TEXTURES.fetch_add(1, Ordering::Relaxed);
            match memory {
                // Whole and uploaded: looked at again (see above).
                Some((at, len)) => {
                    let print = crate::texture::fingerprint(at, len);
                    host.texture_slot_recheck(index, write, frame + again_in, (at, len), print, 0, frame);
                }
                None => host.texture_slot_done(index, write, again),
            }
        }
        if baking && served && !of_a_bake {
            BAKE_SERVED.store(host.texture_news().0 + 1, Ordering::Relaxed);
        }
        // The slots handed back this list did not get to: the next list's.
        if handed_back {
            // (Every break says why in `end`.)
            let upto = if end == End::Done { handed.len() } else { reached.saturating_sub(1) };
            let mut back = host.handed.lock().unwrap_or_else(|e| e.into_inner());
            back.release(&handed[..upto]);
            back.put_back(&handed[upto..]);
        }
        end
    }

    /// For the frame listing, after a dropped dispatch's line: its group
    /// counts and the compute root arguments it was recorded with (root
    /// constants as hex dwords, root views with the title buffer they
    /// point into). A program that does not translate has no bindings to
    /// list; these say which memory it would have read and written (the
    /// ray-tracing structure builder passes its buffers this way).
    #[cfg(feature = "diagnostics")]
    fn list_dropped_roots(&self, groups: [u32; 3]) {
        crate::capture::op(0, || {
            use std::fmt::Write;
            let [x, y, z] = groups;
            let mut text = format!("  its roots ({x}x{y}x{z}):");
            for (slot, root) in self.compute.iter().enumerate() {
                match root {
                    Root::None => {}
                    Root::Table(a) => {
                        let _ = write!(text, " {slot}=table {a:#x}");
                    }
                    Root::Constants(v) => {
                        let _ = write!(text, " {slot}=constants {:x?}", &v[..v.len().min(48)]);
                    }
                    Root::View(a) => {
                        let _ = write!(text, " {slot}=view {a:#x}");
                        match crate::shadow::extent(*a) {
                            Some((start, len)) => {
                                let _ = write!(text, " in buffer {start:#x}+{len:#x}");
                            }
                            None => text.push_str(" in no buffer"),
                        }
                    }
                }
            }
            text
        });
    }

    /// Runs a dispatch on the host.
    pub(crate) fn dispatch(&mut self, list: &HostList, x: u32, y: u32, z: u32, flags: u32) {
        // It may write the arguments a window holds clamped.
        self.window = None;
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            record_drop(DropReason::Other);
            crate::pipeline::note_drop(self.pipeline as This);
            return;
        }
        // The ray-tracing structure builder's stages run all or none.
        if crate::pipeline::is_builder(self.pipeline as This) && !crate::pipeline::builder_runs() {
            record_drop(DropReason::Builder);
            #[cfg(feature = "diagnostics")]
            {
                crate::pipeline::note_why("a stage of the ray-tracing structure builder, which is off".to_owned());
                self.list_dropped_roots([x, y, z]);
            }
            return;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            once!(
                pipeline = format_args!("{:#x}", self.pipeline),
                "a dispatch without a host pipeline dropped"
            );
            record_drop(DropReason::NoPipeline);
            #[cfg(feature = "diagnostics")]
            {
                crate::pipeline::note_drop(self.pipeline as This);
                self.list_dropped_roots([x, y, z]);
            }
            return;
        };
        if !p.compute {
            once!("a dispatch with a graphics pipeline");
            return;
        }
        if !self.bind(list, p, true) {
            record_drop(DropReason::Bind);
            // A stage of the structure builder that cannot be bound is a
            // dropped stage: the others stop too.
            if crate::pipeline::is_builder(self.pipeline as This) {
                crate::pipeline::builder_rests("one of its dispatches could not be bound");
            }
            return;
        }
        #[cfg(feature = "diagnostics")]
        if let Some(watched) = Self::watching(p) {
            self.watch_bound(list, p, true, false, watched);
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| self.op_text(format!("dispatch {x}x{y}x{z}"), true));
        #[cfg(feature = "diagnostics")]
        if crate::flashrec::recording()
            && let Some(name) = p.stages.iter().find_map(|s| crate::flashrec::culls(s.shader.hash.as_str()))
        {
            crate::flashrec::in_list(list.list.as_raw() as usize, || self.culling_text(name, [x, y, z]));
            self.culling_watched(list, name);
            if name == "tree" {
                self.inspect_tree_hzb(list);
            }
            if crate::flashrec::keeps_pyramid() && matches!(name, "tree" | "prop") {
                Self::keep_levels(list);
            }
        }
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_builder(self.pipeline as This) {
            crate::capture::op(list as *const _ as usize, || format!("builder {}", p.name));
            self.list_dropped_roots([x, y, z]);
        }
        // Counted in threads: whole groups of them, and the program is told
        // how many of the last one run, where it asks (its `bind` set that to
        // all of them).
        let size = (flags & THREAD_DIMENSIONS != 0 && thread_dimensions())
            .then(|| p.stages.first().and_then(|s| s.translated().threads))
            .flatten();
        let threads = [x, y, z];
        let [x, y, z] = size.map_or(threads, |size| dispatch_groups(threads, size));
        if size.is_some() {
            if !crate::pipeline::is_builder(self.pipeline as This) {
                once!(pipeline = p.name, "a dispatch counted in threads that is not the structure builder's");
            }
            if let Some((param, word)) = compute_word(p, victory_shader::emit::USER_DISPATCH_THREADS_X) {
                // SAFETY: an open list; the root signature has the word.
                unsafe { list.list.quiet().SetComputeRoot32BitConstant(param, threads[0], word) };
                // The parameter no longer holds what `bind` gave it.
                self.host_args[1].forget(param);
            }
        }
        #[cfg(feature = "diagnostics")]
        let rt = self.rt_begin(list, p);
        // SAFETY: an open list with everything set.
        unsafe { list.list.Dispatch(x, y, z) };
        #[cfg(feature = "diagnostics")]
        list.rt_end(rt);
        self.buffers_written();
        #[cfg(feature = "diagnostics")]
        if crate::flashrec::keeps_pyramid()
            && p.stages.iter().any(|s| crate::flashrec::culls(s.shader.hash.as_str()) == Some("pyramid"))
        {
            self.keep_pyramid(list);
        }
        DISPATCHED.fetch_add(1, Ordering::Relaxed);
        if let Some(role) = p.stages.first().and_then(|s| s.shader.ambient)
            && (crate::ambient::on()
                || (crate::ambient::glass_debug() > 0
                    && matches!(
                        role,
                        crate::ambient::Role::Reflect(crate::ambient::ReflectKind {
                            target: crate::ambient::ReflectTarget::Glass,
                            ..
                        }) | crate::ambient::Role::UpscaleAlpha
                    )))
            && self.ambient(list, p, role, [x, y, z])
        {
            self.host_pipeline = 0;
            self.host_roots[1] = 0;
        }
        if p.stages.first().is_some_and(|s| s.shader.probe.is_some()) {
            self.light_probe(list, p, true);
        }
    }

    /// With `VICTORY_RT_STAMPS`, a timestamp ahead of a dispatch of `p` if
    /// it is a stage of the structure builder or reads title memory by
    /// address (`crate::host::rtstamps`); the place for the one behind it.
    #[cfg(feature = "diagnostics")]
    fn rt_begin(&self, list: &HostList, p: &HostPipeline) -> Option<u32> {
        use crate::host::rtstamps::{Kind, name_of, on};
        if !on() || !p.compute {
            return None;
        }
        let stage = p.stages.first()?;
        let builder = crate::pipeline::is_builder(self.pipeline as This);
        if !builder
            && !stage.translated().host.root_srvs.contains(&victory_shader::emit::SLOT_MEMORY)
            && !stage.translated().host.root_srvs.contains(&victory_shader::emit::SLOT_MEMORY_VAS)
        {
            return None;
        }
        let kind = if builder { Kind::Builder } else { Kind::Traces };
        let name = name_of(p.pso.as_raw() as usize, || match stage.shader.program_name() {
            n if n == "unnamed" => p.name.clone(),
            n => n,
        });
        list.rt_begin(kind, name)
    }

    /// The stand-in for the indirect light after a dispatch of `p`
    /// (`crate::ambient`). Whether it recorded anything.
    fn ambient(&self, list: &HostList, p: &HostPipeline, role: crate::ambient::Role, groups: [u32; 3]) -> bool {
        use crate::ambient::{
            AIR, ALPHA, DEPTH, GBUF_NORMAL, LASER_LIST, LASER_MASK, LASER_OUT, LIGHT, LIGHT_CB, LIGHT_COLORS,
            LIGHT_LIST, PARTICLE_COUNTS, PARTICLE_EMITTERS, PARTICLE_STATE, PROBE_HEADERS, PROBE_RAY_DIST,
            PROBE_RAY_RAD, PROBE_RAYDIRS, RADIANCE, RAW_LIGHT, RAW_LIGHT_CB, RAYMISS_DEPTH, RAYMISS_META,
            RAYMISS_OUT, ROUGH_SPEC, ROUGH_SPEC_CB, ReflectKind, ReflectTarget, Role, SECONDARY_F32, SECONDARY_U32,
            SKY_PROBE, STENCIL, UPSCALE_ALPHA_OUT, VIEW_LIGHTS, VIEW_PROBE_RAYMISS, VIEW_RAYMISS, VIEW_RESOLVE,
            VIEW_SECONDARY, Views,
        };
        let Some(t) = p.stages.first().map(|s| s.translated()) else {
            return false;
        };
        let entry = |kind: ResourceType, at: (u8, u32)| self.table_view(t, true, kind, at);
        let handle = |kind: ResourceType, at: (u8, u32)| self.table_handle(t, true, kind, at);
        match role {
            Role::ProbeRayMiss => {
                let rad = self.table_buffer(t, true, ResourceType::Uav, PROBE_RAY_RAD).filter(|(b, _)| *b >= 4);
                let dist = self.table_buffer(t, true, ResourceType::Uav, PROBE_RAY_DIST).filter(|(b, _)| *b >= 2);
                let hdr = self.table_buffer(t, true, ResourceType::Srv, PROBE_HEADERS).filter(|(b, _)| *b >= 12);
                let dirs = handle(ResourceType::Srv, PROBE_RAYDIRS);
                let view = handle(ResourceType::Srv, VIEW_PROBE_RAYMISS);
                let (
                    Some((rad_bytes, rad_h)),
                    Some((dist_bytes, dist_h)),
                    Some((hdr_bytes, hdr_h)),
                    Some(dirs_h),
                    Some(view_h),
                ) = (rad, dist, hdr, dirs, view)
                else {
                    once!(
                        rad = rad.is_some(),
                        dist = dist.is_some(),
                        hdr = hdr.is_some(),
                        dirs = dirs.is_some(),
                        view = view.is_some(),
                        "no probe raymiss buffers after CS_ScreenProbe_RayMiss"
                    );
                    return false;
                };
                // `probe_rad` is R32_UINT (4 B/ray); `probe_dist` may be R16_FLOAT
                // (2 B/ray) or R32_FLOAT (4 B/ray), and `clean_probe_raymiss`
                // clamps further to exact typed `GetDimensions()` on the GPU.
                let max_by_rad = rad_bytes / 4;
                let max_by_dist = dist_bytes / 2;
                let max_by_hdr = (hdr_bytes / 12).saturating_mul(128);
                let ray_count = max_by_rad.min(max_by_dist).min(max_by_hdr).min(2_097_152) as u32;
                if ray_count == 0 {
                    return false;
                }
                let camera = crate::live::AMBIENT_CAMERA
                    .get()
                    .then(|| self.table_camera(t, VIEW_PROBE_RAYMISS))
                    .flatten();
                return crate::ambient::after(list, role, &Views {
                    image: rad_h,
                    depth: hdr_h,
                    aux0: Some(dirs_h),
                    aux1: Some(view_h),
                    stencil: None,
                    normal: None,
                    aux_uav: Some(dist_h),
                    format: 0,
                    size: [ray_count, 1],
                    slices: 1,
                    probe: None,
                    camera,
                    flags: 0,
                });
            }
            Role::RayMiss => {
                let probe = entry(ResourceType::Srv, SKY_PROBE)
                    .filter(|(p, _)| {
                        p.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && p.Format.0 == 67 && p.DepthOrArraySize == 6
                    })
                    .map(|(_, h)| h);
                let raymiss_views = (
                    entry(ResourceType::Uav, RAYMISS_OUT)
                        .filter(|(d, _)| d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && d.Format.0 == 26),
                    entry(ResourceType::Srv, RAYMISS_DEPTH)
                        .filter(|(d, _)| d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && d.Format.0 == 41),
                    entry(ResourceType::Srv, RAYMISS_META)
                        .filter(|(d, _)| d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && d.Format.0 == 42),
                    handle(ResourceType::Srv, VIEW_RAYMISS),
                );
                if let (Some((out_d, out_h)), Some((dep_d, dep_h)), Some((meta_d, meta_h)), Some(view_h)) = raymiss_views
                    && (out_d.Width, out_d.Height) == (dep_d.Width, dep_d.Height)
                    && (out_d.Width, out_d.Height) == (meta_d.Width, meta_d.Height)
                {
                    let camera = crate::live::AMBIENT_CAMERA
                        .get()
                        .then(|| self.table_camera(t, VIEW_RAYMISS))
                        .flatten();
                    // Root constant slot 2, dword 0 carries `reflect_type`
                    // (`0 = Opaque`, `1 = Alpha/Glass`, `2 = Water`).
                    let reflect_type = match self.roots_ref(true).get(2) {
                        Some(Root::Constants(c)) => c.first().copied().unwrap_or(0),
                        _ => 0,
                    };
                    return crate::ambient::after(list, role, &Views {
                        image: out_h,
                        depth: dep_h,
                        aux0: Some(meta_h),
                        aux1: Some(view_h),
                        stencil: None,
                        normal: None,
                        aux_uav: None,
                        format: out_d.Format.0 as u32,
                        size: [out_d.Width as u32, out_d.Height],
                        slices: 1,
                        probe,
                        camera,
                        flags: reflect_type,
                    });
                }
                let Some(probe) = probe else {
                    once!("no sky probe after CS_RayMiss: another table");
                    return false;
                };
                return crate::ambient::after(list, role, &Views {
                    image: probe,
                    depth: probe,
                    aux0: None,
                    aux1: None,
                    stencil: None,
                    normal: None,
                    aux_uav: None,
                    format: 0,
                    size: [0, 0],
                    slices: 6,
                    probe: Some(probe),
                    camera: None,
                    flags: 0,
                });
            }
            Role::Secondary => {
                let Some((seen, depth)) = entry(ResourceType::Srv, DEPTH) else {
                    once!("no depth for secondary view stand-in: another table");
                    return false;
                };
                let target = entry(ResourceType::Uav, SECONDARY_U32)
                    .filter(|(of, _)| {
                        of.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
                            && of.Format.0 == 42
                            && (of.Width, of.Height) == (seen.Width, seen.Height)
                    })
                    .or_else(|| {
                        entry(ResourceType::Uav, SECONDARY_F32).filter(|(of, _)| {
                            of.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
                                && matches!(of.Format.0, 26 | 10)
                                && (of.Width, of.Height) == (seen.Width, seen.Height)
                        })
                    });
                let Some((of, image)) = target else {
                    once!("no output image for secondary view stand-in");
                    return false;
                };
                let camera = crate::live::AMBIENT_CAMERA
                    .get()
                    .then(|| self.table_camera(t, VIEW_SECONDARY))
                    .flatten();
                return crate::ambient::after(list, role, &Views {
                    image,
                    depth,
                    aux0: None,
                    aux1: None,
                    stencil: None,
                    normal: None,
                    aux_uav: None,
                    format: of.Format.0 as u32,
                    size: [of.Width as u32, of.Height],
                    slices: 1,
                    probe: None,
                    camera,
                    flags: 0,
                });
            }
            Role::Lights => {
                let (Some(list_h), Some(colors_h), Some(view_h)) = (
                    handle(ResourceType::Srv, LIGHT_LIST),
                    handle(ResourceType::Srv, LIGHT_COLORS),
                    handle(ResourceType::Srv, VIEW_LIGHTS),
                ) else {
                    once!("no local light buffers after CS_ShadowTileBalanceRTCost");
                    return false;
                };
                return crate::ambient::after(list, role, &Views {
                    image: list_h,
                    depth: list_h,
                    aux0: Some(colors_h),
                    aux1: Some(view_h),
                    stencil: None,
                    normal: None,
                    aux_uav: None,
                    format: 0,
                    size: [384, 1],
                    slices: 1,
                    probe: None,
                    camera: None,
                    flags: 0,
                });
            }
            Role::Laser => {
                let (Some(list_h), Some(mask_h), Some(out_h)) = (
                    handle(ResourceType::Srv, LASER_LIST),
                    handle(ResourceType::Srv, LASER_MASK),
                    handle(ResourceType::Uav, LASER_OUT),
                ) else {
                    once!("no laser buffers after CS_LaserLightShadowRaytracing");
                    return false;
                };
                return crate::ambient::after(list, role, &Views {
                    image: out_h,
                    depth: list_h,
                    aux0: Some(mask_h),
                    aux1: None,
                    stencil: None,
                    normal: None,
                    aux_uav: None,
                    format: 0,
                    size: [384, 1],
                    slices: 1,
                    probe: None,
                    camera: None,
                    flags: 0,
                });
            }
            Role::Particle => {
                let (Some(counts_h), Some(emitters_h), Some(state_h)) = (
                    handle(ResourceType::Srv, PARTICLE_COUNTS),
                    handle(ResourceType::Srv, PARTICLE_EMITTERS),
                    handle(ResourceType::Uav, PARTICLE_STATE),
                ) else {
                    once!("no particle buffers after CS_CollisionRaytraced");
                    return false;
                };
                let emitter_idx = match self.roots_ref(true).get(2) {
                    Some(Root::Constants(c)) => c.first().copied().unwrap_or(0),
                    _ => 0,
                };
                return crate::ambient::after(list, role, &Views {
                    image: state_h,
                    depth: counts_h,
                    aux0: Some(emitters_h),
                    aux1: None,
                    stencil: None,
                    normal: None,
                    aux_uav: None,
                    format: 0,
                    size: [groups[0], emitter_idx],
                    slices: 1,
                    probe: None,
                    camera: None,
                    flags: 0,
                });
            }
            Role::UpscaleAlpha => {
                if crate::ambient::glass_debug() != 3 {
                    return false;
                }
                let Some((out_d, out_h)) = entry(ResourceType::Uav, UPSCALE_ALPHA_OUT)
                    .filter(|(d, _)| d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && d.Width > 0 && d.Height > 0)
                else {
                    once!("no output UAV after CS_UpscaleAlpha");
                    return false;
                };
                return crate::ambient::after(list, role, &Views {
                    image: out_h,
                    depth: out_h,
                    aux0: None,
                    aux1: None,
                    stencil: None,
                    normal: None,
                    aux_uav: None,
                    format: out_d.Format.0 as u32,
                    size: [out_d.Width as u32, out_d.Height],
                    slices: 1,
                    probe: None,
                    camera: None,
                    flags: 0,
                });
            }
            _ => {}
        }
        let image = match role {
            Role::Resolve { cb: false } => entry(ResourceType::Uav, LIGHT),
            Role::Resolve { cb: true } => entry(ResourceType::Uav, LIGHT_CB),
            Role::Radiance => entry(ResourceType::Uav, RADIANCE),
            Role::Air => entry(ResourceType::Uav, AIR),
            Role::Alpha => entry(ResourceType::Uav, ALPHA),
            Role::Reflect(kind) => {
                kind.slots.iter().find_map(|&at| entry(ResourceType::Uav, at).filter(|(d, _)| d.Format.0 == 42))
            }
            Role::ProbeRayMiss
            | Role::RayMiss
            | Role::Secondary
            | Role::Lights
            | Role::Laser
            | Role::Particle
            | Role::UpscaleAlpha => unreachable!(),
        };
        let depth = match role {
            Role::Resolve { .. } => entry(ResourceType::Srv, DEPTH),
            Role::Reflect(kind) => entry(ResourceType::Srv, kind.depth),
            Role::Radiance | Role::Air | Role::Alpha => image,
            Role::ProbeRayMiss
            | Role::RayMiss
            | Role::Secondary
            | Role::Lights
            | Role::Laser
            | Role::Particle
            | Role::UpscaleAlpha => unreachable!(),
        };
        let (Some((of, image)), Some((seen, depth))) = (image, depth) else {
            once!(?role, "no stand-in for the indirect light: other tables");
            return false;
        };
        // (R32_UINT holding R9G9B9E5; R11G11B10_FLOAT.)
        let format = if matches!(role, Role::Resolve { .. } | Role::Reflect(_)) { 42 } else { 26 };
        let volume = of.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        let is_glass = matches!(role, Role::Reflect(ReflectKind { target: ReflectTarget::Glass, .. }));
        let size_ok = if is_glass {
            seen.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && seen.Width > 0 && seen.Height > 0
        } else {
            (seen.Width, seen.Height) == (of.Width, of.Height)
        };
        if of.Format.0 != format || !size_ok || volume != matches!(role, Role::Air | Role::Alpha) {
            once!(?role, format = of.Format.0, "no stand-in for the indirect light: another image");
            return false;
        }
        // Alpha Depth (`t58`) stores reversed-Z glass depth in channel `.y` on
        // multi-channel formats; single-channel depth formats use `.x`.
        let flags = if is_glass && !matches!(seen.Format.0, 20 | 41 | 46 | 54 | 56) { 4 } else { 0 };
        let camera = role
            .view_slot()
            .filter(|_| crate::live::AMBIENT_CAMERA.get())
            .and_then(|at| self.table_camera(t, at));
        if role.view_slot().is_some() && crate::live::AMBIENT_CAMERA.get() && camera.is_none() {
            once!(?role, "no camera constants for the stand-in: using fallback 0.1 m / 0.45");
        }
        let raw_light = match role {
            Role::Resolve { cb } => entry(ResourceType::Srv, if cb { RAW_LIGHT_CB } else { RAW_LIGHT })
                .filter(|(d, _)| {
                    d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
                        && d.Format.0 == 67
                        && (d.Width, d.Height) == (of.Width, of.Height)
                })
                .map(|(_, h)| h),
            _ => None,
        };
        let view_buf = matches!(role, Role::Resolve { .. })
            .then(|| handle(ResourceType::Srv, VIEW_RESOLVE))
            .flatten();
        let stencil = matches!(role, Role::Resolve { .. })
            .then(|| {
                entry(ResourceType::Srv, STENCIL)
                    .filter(|(d, _)| {
                        d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
                            && matches!(d.Format.0, 19 | 20 | 21 | 44 | 45 | 47)
                            && (d.Width, d.Height) == (of.Width, of.Height)
                    })
                    .map(|(_, h)| h)
            })
            .flatten();
        let normal = matches!(role, Role::Resolve { .. })
            .then(|| {
                entry(ResourceType::Srv, GBUF_NORMAL)
                    .filter(|(d, _)| {
                        d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
                            && (d.Width, d.Height) == (of.Width, of.Height)
                    })
                    .map(|(_, h)| h)
            })
            .flatten();
        let rough_spec = match role {
            Role::Resolve { cb } => entry(ResourceType::Uav, if cb { ROUGH_SPEC_CB } else { ROUGH_SPEC })
                .filter(|(d, _)| {
                    d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
                        && d.Format.0 == 42
                        && (d.Width, d.Height) == (of.Width, of.Height)
                })
                .map(|(_, h)| h),
            _ => None,
        };
        crate::ambient::after(list, role, &Views {
            image,
            depth,
            aux0: raw_light,
            aux1: view_buf,
            stencil,
            normal,
            aux_uav: rough_spec,
            format: if is_glass { seen.Format.0 as u32 } else { of.Format.0 as u32 },
            size: [of.Width as u32, of.Height],
            slices: u32::from(of.DepthOrArraySize),
            probe: None,
            camera,
            flags,
        })
    }

    /// Reads `[near, tan_y]` from the title's 288-byte view constants buffer
    /// SRV at `(slot, offset)` of the bound compute table.
    fn table_camera(&self, t: &crate::pipeline::Translated, (slot, offset): (u8, u32)) -> Option<[f32; 2]> {
        t.used.iter().find(|u| {
            u.kind == ResourceType::Srv
                && u.root == RootType::Table
                && (u.slot, u.table_offset_dwords) == (slot, offset)
        })?;
        let Some(Root::Table(table)) = self.roots_ref(true).get(usize::from(slot)) else {
            return None;
        };
        let view = crate::descriptor::view(table + u64::from(offset) * 4)?;
        let (address, len) = match &view {
            View::Constant(address, size) => (*address, u64::from(*size)),
            other => crate::descriptor::host::buffer_range(other)?,
        };
        if len < 60 {
            return None;
        }
        let mut bytes = [0u8; 60];
        if !crate::host::read_into(address as *const u8, &mut bytes) {
            return None;
        }
        crate::ambient::camera_from_view(&bytes)
    }

    /// The view a shader of the bound pipeline reads through a table, at
    /// (root parameter, dwords into the table): its texture's or buffer's
    /// description and its place in the bound view heap. Tables made afresh
    /// for the draw are found where they were made (`ambient_tables`).
    fn table_view(
        &self,
        t: &crate::pipeline::Translated,
        compute: bool,
        kind: ResourceType,
        (slot, offset): (u8, u32),
    ) -> Option<(D3D12_RESOURCE_DESC, D3D12_GPU_DESCRIPTOR_HANDLE)> {
        let heap = (self.heaps[0] != 0).then(|| crate::descriptor::heap(self.heaps[0] as This).host()).flatten()?;
        t.used.iter().find(|u| {
            u.kind == kind && u.root == RootType::Table && (u.slot, u.table_offset_dwords) == (slot, offset)
        })?;
        let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
            return None;
        };
        let resource = match crate::descriptor::view(table + u64::from(offset) * 4)? {
            View::Shader(r, _) | View::Unordered(r, ..) => r,
            _ => return None,
        };
        let start = match self.ambient_tables.iter().find(|m| m.0 == slot) {
            Some(m) => m.1,
            None => self.user_value(compute, slot, RootType::Table, 0),
        };
        let host = crate::resource::host_resource(resource as This)?;
        // SAFETY: a live resource.
        let desc = unsafe { host.GetDesc() };
        Some((desc, heap.gpu_handle((start + offset * 4) / 32)))
    }

    /// The place in the bound view heap of the view a shader of the bound
    /// pipeline reads through a table at (root parameter, dwords into the
    /// table), whatever it views (buffers too).
    fn table_handle(
        &self,
        t: &crate::pipeline::Translated,
        compute: bool,
        kind: ResourceType,
        (slot, offset): (u8, u32),
    ) -> Option<D3D12_GPU_DESCRIPTOR_HANDLE> {
        let heap = (self.heaps[0] != 0).then(|| crate::descriptor::heap(self.heaps[0] as This).host()).flatten()?;
        t.used.iter().find(|u| {
            u.kind == kind && u.root == RootType::Table && (u.slot, u.table_offset_dwords) == (slot, offset)
        })?;
        let start = match self.ambient_tables.iter().find(|m| m.0 == slot) {
            Some(m) => m.1,
            None => self.user_value(compute, slot, RootType::Table, 0),
        };
        Some(heap.gpu_handle((start + offset * 4) / 32))
    }

    /// Byte length and bound view-heap handle of a buffer SRV/UAV at
    /// `(slot, offset)` in the bound descriptor table.
    fn table_buffer(
        &self,
        t: &crate::pipeline::Translated,
        compute: bool,
        kind: ResourceType,
        (slot, offset): (u8, u32),
    ) -> Option<(u64, D3D12_GPU_DESCRIPTOR_HANDLE)> {
        let heap = (self.heaps[0] != 0).then(|| crate::descriptor::heap(self.heaps[0] as This).host()).flatten()?;
        t.used.iter().find(|u| {
            u.kind == kind && u.root == RootType::Table && (u.slot, u.table_offset_dwords) == (slot, offset)
        })?;
        let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
            return None;
        };
        let view = crate::descriptor::view(table + u64::from(offset) * 4)?;
        let (_, len) = crate::descriptor::host::buffer_range(&view)?;
        let start = match self.ambient_tables.iter().find(|m| m.0 == slot) {
            Some(m) => m.1,
            None => self.user_value(compute, slot, RootType::Table, 0),
        };
        Some((len, heap.gpu_handle((start + offset * 4) / 32)))
    }

    /// The light probe after a draw or dispatch (`crate::lightprobe`).
    fn light_probe(&mut self, list: &HostList, p: &HostPipeline, compute: bool) {
        use crate::lightprobe::{AVERAGE, BEFORE, LUX_IN, LUX_OUT, Role};
        let Some(stage) = p.stages.iter().find(|s| s.shader.probe.is_some()) else {
            return;
        };
        let t = stage.translated();
        let done = match (stage.shader.probe, compute) {
            (Some(Role::Exposure), false) => match (
                self.table_handle(t, false, ResourceType::Srv, AVERAGE),
                self.table_handle(t, false, ResourceType::Srv, BEFORE),
            ) {
                (Some(a), Some(b)) => crate::lightprobe::after_exposure(list, a, b),
                _ => {
                    once!("light probe: the exposure program's inputs are not where they were");
                    false
                }
            },
            (Some(Role::Lux), true) => match (
                self.table_handle(t, true, ResourceType::Srv, LUX_IN),
                self.table_handle(t, true, ResourceType::Uav, LUX_OUT),
            ) {
                (Some(a), Some(b)) => crate::lightprobe::after_lux(list, a, b),
                _ => {
                    once!("light probe: the lux program's views are not where they were");
                    false
                }
            },
            _ => false,
        };
        if done {
            self.host_pipeline = 0;
            self.host_roots[1] = 0;
        }
    }

    /// What a draw or dispatch runs, for the device-removed report
    /// (diagnostics): the pipeline, then per stage the user data it gets
    /// (with the view at that heap index, if one is), the host addresses
    /// of its root views and the views its tables name.
    #[cfg(feature = "diagnostics")]
    fn op_text(&self, kind: String, compute: bool) -> String {
        use std::fmt::Write;
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return kind;
        };
        let mut text = format!("{kind} {}", p.name);
        // What it draws into (a dispatch writes through its views below).
        if !compute {
            let described = |t: usize| {
                crate::resource::host_made(t as This).map(|r| {
                    // SAFETY: a live resource.
                    let d = unsafe { r.GetDesc() };
                    format!("{t:#x} {}x{} f{}", d.Width, d.Height, d.Format.0)
                })
            };
            let targets: Vec<String> = self.targets.iter().filter_map(|&t| described(t)).collect();
            let _ = write!(text, " targets {targets:?} depth {:?} state [{}]", described(self.depth), p.state);
            // The title's scissor and viewport at this draw (the first of
            // each): the title draws what it sees through a
            // portal (a window, from inside a room) under the portal's
            // rectangle, and the listing did not say which draws those are.
            if let Some(r) = self.scissors.first() {
                let _ = write!(text, " scissor [{} {} {} {}]", r.left, r.top, r.right, r.bottom);
            }
            if let Some(v) = self.viewports.first() {
                let _ = write!(
                    text,
                    " viewport [{} {} {} {} depth {}..{}]",
                    v.TopLeftX, v.TopLeftY, v.Width, v.Height, v.MinDepth, v.MaxDepth
                );
            }
        }
        let views = (self.heaps[0] != 0)
            .then(|| crate::descriptor::heap(self.heaps[0] as This).host())
            .flatten();
        for stage in &p.stages {
            let t = stage.translated();
            let _ = write!(text, " | {}:", stage.shader.hash);
            for u in &t.host.user_data {
                let v = match u.root {
                    RootType::Other(kind) => self.host_word(compute, kind, u.slot, u.dword, None),
                    _ => self.user_value(compute, u.slot, u.root, u.dword),
                };
                let _ = write!(text, " u{}={v:#x}", u.index);
                let index = if u.root == RootType::Table { v / 32 } else { v };
                if let Some(slot) = views.and_then(|h| h.describe_slot(index)) {
                    let _ = write!(text, " [heap {index}: {slot}]");
                }
            }
            for &(slot, _) in stage.root_cbvs.iter().chain(&stage.root_srvs).chain(&stage.root_uavs) {
                if let Some(Root::View(address)) = self.roots_ref(compute).get(usize::from(slot)) {
                    let host = crate::shadow::find(*address, 1)
                        .map(|s| (s.gpu(*address), s.left(*address)));
                    let _ = write!(text, " root{slot}={address:#x} host {host:#x?}");
                }
            }
        }
        let _ = write!(text, " tables {:?}", self.reads(compute));
        if !compute && !list_slots().is_empty() {
            text.push_str(&self.slots_text());
        }
        text
    }

    /// For the frame listing, after a draw whose shader `VICTORY_LIST_SLOTS`
    /// names: the heap slots it will pick textures from by index, and what
    /// the title and the host hold there (one `~slot` line each), with the
    /// words they were read from (`~raw` lines, to decode offline what is
    /// not decoded here).
    ///
    /// Where the slots are, for the title's character shaders
    /// (`PS_DeferredPedTexturedNC`, from their native code): in the small
    /// buffers and constants of the draw's own table (every word of those
    /// that names a texture view gets a line); in the material record, at
    /// the byte offset the draw's constants (table 1, dword 56) hold at
    /// 0x1c, of the buffer at table 0, dword 160; and in the record at the
    /// byte offset the second root constant holds of the buffer at table 0,
    /// dword 688. A word that is a small number by chance and names a
    /// texture gets a line too.
    #[cfg(feature = "diagnostics")]
    fn slots_text(&self) -> String {
        use std::fmt::Write;
        const MATERIALS: u32 = 160;
        const GLOBAL: u32 = 688;
        const DRAW_CONSTANTS: u32 = 56;
        let wanted = list_slots();
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return String::new();
        };
        let Some(stage) = p.stages.iter().find(|s| wanted.iter().any(|w| s.shader.hash.starts_with(w.as_str())))
        else {
            return String::new();
        };
        let Some(heap) = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
        else {
            return String::new();
        };
        let t = stage.translated();
        let mut text = String::new();
        let entry = |slot: u8, dwords: u32| -> Option<View> {
            let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(slot)) else {
                return None;
            };
            crate::descriptor::view(table + u64::from(dwords) * 4)
        };
        let mut material = None;
        for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind != ResourceType::Sampler) {
            let label = format!("s{}+{}", u.slot, u.table_offset_dwords);
            let Some(view) = entry(u.slot, u.table_offset_dwords) else {
                let _ = write!(text, "\n    ~table {label} no view");
                continue;
            };
            let range = match &view {
                View::Constant(address, size) => Some((*address, u64::from(*size))),
                other => crate::descriptor::host::buffer_range(other),
            };
            match range {
                // A small buffer or constants: its words.
                Some((address, len)) if len <= 2048 => {
                    Self::slot_words(&mut text, heap, &label, address, len as usize);
                    if u.slot == 1 && u.table_offset_dwords == DRAW_CONSTANTS && len >= 0x20 {
                        let mut word = [0u8; 4];
                        if crate::host::read_into((address + 0x1c) as *const u8, &mut word) {
                            material = Some(u32::from_le_bytes(word));
                        }
                    }
                }
                Some(_) => {}
                // A texture read through the table: the title slot it sits in.
                None => {
                    let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(u.slot)) else {
                        continue;
                    };
                    match heap.index(table + u64::from(u.table_offset_dwords) * 4) {
                        Some(index) => text.push_str(&Self::slot_line(heap, &format!("table:{label}"), 0, index)),
                        None => {
                            let _ = write!(text, "\n    ~table {label} title=[{}]", view_state(Some(&view)));
                        }
                    }
                }
            }
        }
        let uses = |slot: u8, dwords: u32| {
            t.used.iter().any(|u| u.root == RootType::Table && u.slot == slot && u.table_offset_dwords == dwords)
        };
        if let Some(at) = material
            && uses(0, MATERIALS)
            && let Some((base, len)) = entry(0, MATERIALS).as_ref().and_then(crate::descriptor::host::buffer_range)
        {
            let at = u64::from(at);
            let _ = write!(text, "\n    ~material record at {at:#x} of the buffer at {base:#x} bytes {len}");
            if at + 64 <= len {
                Self::slot_words(&mut text, heap, "M", base + at, 64);
            }
            if at + 1936 + 512 <= len {
                Self::slot_words(&mut text, heap, "M+1936", base + at + 1936, 512);
            }
        }
        if uses(0, GLOBAL)
            && let Some(slot) = t.used.iter().find(|u| u.root == RootType::Constants).map(|u| u.slot)
            && let Some(Root::Constants(words)) = self.roots_ref(false).get(usize::from(slot))
            && let Some(&at) = words.get(1)
            && let Some((base, len)) = entry(0, GLOBAL).as_ref().and_then(crate::descriptor::host::buffer_range)
        {
            let at = u64::from(at);
            let _ = write!(text, "\n    ~root constants {words:08x?}: record at {at:#x} of the buffer at {base:#x} bytes {len}");
            if at + 64 <= len {
                Self::slot_words(&mut text, heap, "G", base + at, 64);
            }
        }
        text
    }

    /// Up to 512 bytes of title memory at `address` as hex words (a `~raw`
    /// line), and a `~slot` line for every word of them that names a
    /// texture view in `heap`.
    #[cfg(feature = "diagnostics")]
    fn slot_words(text: &mut String, heap: &crate::descriptor::Heap, label: &str, address: u64, len: usize) {
        use std::fmt::Write;
        let mut bytes = vec![0u8; len.min(512) & !3];
        if bytes.is_empty() || !crate::host::read_into(address as *const u8, &mut bytes) {
            let _ = write!(text, "\n    ~raw {label} at {address:#x} bytes {len}: unreadable");
            return;
        }
        let words: Vec<u32> =
            bytes.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
        let _ = write!(text, "\n    ~raw {label} at {address:#x} bytes {len}:");
        for w in &words {
            let _ = write!(text, " {w:08x}");
        }
        for (i, &index) in words.iter().enumerate() {
            let names = index != 0
                && heap
                    .handle(index)
                    .and_then(crate::descriptor::view)
                    .as_ref()
                    .is_some_and(crate::descriptor::host::is_texture_view);
            if names {
                text.push_str(&Self::slot_line(heap, label, i * 4, index));
            }
        }
    }

    /// One `~slot` line: where the slot number was read (`from`, byte
    /// `at`), what the title's heap holds in slot `index` with the state
    /// of that texture ([`view_state`]), what the host slot was made from,
    /// and what the queue of textures picked by index knows of it.
    #[cfg(feature = "diagnostics")]
    fn slot_line(heap: &crate::descriptor::Heap, from: &str, at: usize, index: u32) -> String {
        let title = heap.handle(index).and_then(crate::descriptor::view);
        let host: String = heap
            .host()
            .and_then(|h| h.describe_slot(index))
            .unwrap_or_else(|| "none".into())
            .chars()
            .take(90)
            .collect();
        let queue = match heap.host() {
            Some(h) => h.texture_slot_state(index, crate::frame::current()),
            None => "no host heap".into(),
        };
        format!(
            "\n    ~slot from={from}+{at:#x} slot={index} title=[{}] host=[{host}] queue=[{queue}]",
            view_state(title.as_ref())
        )
    }

    /// A mesh draw under `VICTORY_MESH_TEST=scissor` rasterises one pixel:
    /// the scissors before it (`on`), the title's after it.
    fn mesh_scissor(&self, list: &HostList, on: bool) {
        if mesh_test() != 2 {
            return;
        }
        if on {
            let one = RECT { left: 0, top: 0, right: 1, bottom: 1 };
            crate::draw::scissors(list, &vec![one; self.scissors.len().max(1)]);
        } else if !self.scissors.is_empty() {
            crate::draw::scissors(list, &self.scissors);
        }
    }

    /// Runs a mesh dispatch of `x` groups on the host (the title's mesh
    /// programs are one-dimensional).
    pub(crate) fn dispatch_mesh(&mut self, list: &HostList, x: u32) {
        self.window = None;
        #[cfg(feature = "diagnostics")]
        let skipped = crate::pipeline::is_skipped(self.pipeline as This);
        #[cfg(not(feature = "diagnostics"))]
        let skipped = false;
        let pipeline = (!skipped).then(|| self.graphics_pipeline()).flatten();
        // A program that runs each console group as several host groups
        // (`victory_shader::emit::USER_MESH_SPLIT`).
        let x = x.saturating_mul(pipeline.map_or(1, |p| p.mesh_split));
        #[cfg(feature = "diagnostics")]
        self.trace("mesh", x, 0);
        let drop_reason = if skipped {
            Some(DropReason::Other)
        } else if let Some(p) = pipeline {
            if mesh_test() == 1 || !mesh_kept(self.pipeline) {
                Some(DropReason::Other)
            } else if !self.prepare_with(list, p, false, true) {
                Some(DropReason::Prepare)
            } else if let Some(l6) = list.list.list6() {
                #[cfg(feature = "diagnostics")]
                list.note_op(|| self.op_text(format!("mesh {x}"), false));
                self.mesh_scissor(list, true);
                #[cfg(feature = "diagnostics")]
                list.ran_indirect(p.pso.as_raw() as usize, &p.name, crate::host::indirects::DIRECT, x, &self.user);
                // (The host takes 65,535 groups in a dimension: more is
                // undefined there.)
                if x > 65_535 {
                    once!(x, "a mesh dispatch of more groups than the host takes: cut");
                }
                // SAFETY: an open list with everything set.
                unsafe { l6.DispatchMesh(x.min(65_535), 1, 1) };
                self.drew(list, Some(p));
                self.mesh_scissor(list, false);
                DRAWN.fetch_add(1, Ordering::Relaxed);
                #[cfg(feature = "diagnostics")]
                self.flash_direct(p, x, 0);
                None
            } else {
                Some(DropReason::Other)
            }
        } else {
            Some(DropReason::NoPipeline)
        };
        if let Some(reason) = drop_reason {
            record_drop(reason);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    /// For the frame recording: copies out the first level of what the pass
    /// that makes the depth pyramid wrote.
    #[cfg(feature = "diagnostics")]
    fn keep_pyramid(&self, list: &HostList) {
        use crate::descriptor::View;
        let Some(host) = crate::host::host() else { return };
        let tables = self.compute.iter().filter_map(|r| match r {
            Root::Table(at) if *at != 0 => Some(*at),
            _ => None,
        });
        let written = tables.flat_map(|at| (0..8).map(move |k| at + k * 32)).find_map(|at| {
            let mut there = [0u8; 32];
            if !crate::host::read_into(at as *const u8, &mut there) {
                return None;
            }
            match crate::descriptor::view(at)? {
                View::Unordered(resource, ..) if crate::resource::buffer_bytes(resource as This).is_none() => Some(resource as This),
                View::Placed(true, resource, desc) if resource[0] != 1 => {
                    crate::resource::texture_at(u64::from(desc[10]) | u64::from(desc[11]) << 32, &resource)
                }
                _ => None,
            }
        });
        let Some(resource) = written else { return };
        PYRAMID.store(resource as usize, Ordering::Relaxed);
        let Some(copy) = crate::resource::host_copy(resource) else { return };
        let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut total = 0;
        // SAFETY: a live texture; outputs for one subresource.
        unsafe {
            let desc = copy.texture.GetDesc();
            host.device.GetCopyableFootprints(&desc, 0, 1, 0, Some(&mut footprint), None, None, Some(&mut total));
        }
        if total == 0 || total > 16 << 20 {
            return;
        }
        let Some(back) = host.read_back_pooled(total) else { return };
        let bring = |wanted: D3D12_RESOURCE_STATES| {
            if let Some((texture, before)) = list.transition(resource, wanted.0 as u32) {
                let barrier = crate::host::transition(texture, D3D12_RESOURCE_STATES(before as i32), wanted);
                // SAFETY: an open list, a live texture.
                unsafe { list.list.ResourceBarrier(&[barrier]) };
            }
        };
        bring(D3D12_RESOURCE_STATE_COPY_SOURCE);
        let buffer: &ID3D12Resource = &back;
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(&copy.texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        // SAFETY: an open list, live resources.
        unsafe { list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
        bring(D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        let image = crate::flashrec::Image { what: "pyramid", back, levels: vec![footprint] };
        crate::flashrec::image(list.list.as_raw() as usize, image);
    }

    /// For the frame recording: copies out the pyramid's levels behind the
    /// first, as the first culling dispatch of a list finds them.
    #[cfg(feature = "diagnostics")]
    fn keep_levels(list: &HostList) {
        const LEVELS: usize = usize::MAX - 0x5d;
        let resource = PYRAMID.load(Ordering::Relaxed) as This;
        let Some(host) = crate::host::host() else { return };
        if resource.is_null() || !list.first_use(LEVELS) {
            return;
        }
        let Some(copy) = crate::resource::host_copy(resource) else { return };
        // SAFETY: a live texture.
        let desc = unsafe { copy.texture.GetDesc() };
        let levels = u32::from(desc.MipLevels).saturating_sub(1).min(12);
        if levels == 0 {
            return;
        }
        let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); levels as usize];
        let mut total = 0;
        // SAFETY: outputs for that many subresources.
        unsafe {
            host.device.GetCopyableFootprints(&desc, 1, levels, 0, Some(footprints.as_mut_ptr()), None, None, Some(&mut total));
        }
        if total == 0 || total > 16 << 20 {
            return;
        }
        let Some(back) = host.read_back_pooled(total) else { return };
        let bring = |wanted: u32| {
            let (texture, before) = list.transition(resource, wanted)?;
            let state = |s: u32| D3D12_RESOURCE_STATES(s as i32);
            // SAFETY: an open list, a live texture.
            unsafe { list.list.ResourceBarrier(&[crate::host::transition(texture, state(before), state(wanted))]) };
            Some(before)
        };
        // (Bound for the dispatch by now, in a state of its own, which it goes
        // back to; or not a texture of this list's yet, read through a slot:
        // it begins as what is copied here and goes on as what shaders read.)
        let shaders = (D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE).0 as u32;
        let before = bring(D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32).unwrap_or(shaders);
        let buffer: &ID3D12Resource = &back;
        for (i, footprint) in footprints.iter().enumerate() {
            let to = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: a borrowed pointer the location never releases.
                pResource: unsafe { std::mem::transmute_copy(buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *footprint },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(&copy.texture) },
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 1 + i as u32 },
            };
            // SAFETY: an open list, live resources.
            unsafe { list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
        }
        bring(before);
        let image = crate::flashrec::Image { what: "level", back, levels: footprints };
        crate::flashrec::image(list.list.as_raw() as usize, image);
    }

    /// For the frame recording: inspects the real `55679a0547649d0b` (`cull tree`)
    /// inputs — `t0[16]`, `t0[25]`, `t0[86]`, `t0[89]`, and the two bindless depth
    /// pyramids `(s8, s9)` referenced from `t0[86][s33 + 0x39c]` — and copies out
    /// every mip of both pyramids right before `cull tree` runs on the GPU.
    #[cfg(feature = "diagnostics")]
    fn inspect_tree_hzb(&self, list: &HostList) {
        use crate::descriptor::View;
        let (Some(Root::Table(t0)), Some(Root::Table(t1))) = (self.compute.first(), self.compute.get(1)) else {
            return;
        };
        if *t0 == 0 || *t1 == 0 {
            return;
        }
        let key = list.list.as_raw() as usize;
        let read_u32 = |addr: u64| -> Option<u32> {
            let mut b = [0u8; 4];
            crate::host::read_into(addr as *const u8, &mut b).then(|| u32::from_le_bytes(b))
        };
        let range_of = |handle: u64| -> Option<(u64, u64)> {
            let view = crate::descriptor::view(handle)?;
            match &view {
                View::Constant(at, len) => Some((*at, u64::from(*len))),
                v => crate::descriptor::host::buffer_range(v),
            }
        };
        // Watch the real `UsedResource` slots in t0 (16, 25, 86, 89).
        for k in [16u64, 25, 86, 89] {
            if let Some((at, len)) = range_of(*t0 + k * 32) {
                crate::flashrec::watch(key, format!("tree 0.{k} of {len:#x}"), at, len);
            }
        }
        let (Some((base86, len86)), Some((base_jobs, _))) = (range_of(*t0 + 86 * 32), range_of(*t1)) else {
            return;
        };
        let Some(s88) = read_u32(base_jobs) else { return };
        if u64::from(s88).saturating_add(64) > len86 {
            return;
        }
        let (Some(s32), Some(s33)) = (read_u32(base86 + u64::from(s88)), read_u32(base86 + u64::from(s88) + 4)) else {
            return;
        };
        crate::flashrec::watch(key, format!("tree job86+{s88:#x}"), base86 + u64::from(s88), 64);
        if u64::from(s32).saturating_add(0x400) <= len86 {
            crate::flashrec::watch(key, format!("tree view32+{s32:#x}"), base86 + u64::from(s32), 0x400);
        }
        if u64::from(s33).saturating_add(0x400) <= len86 {
            crate::flashrec::watch(key, format!("tree view33+{s33:#x}"), base86 + u64::from(s33), 0x400);
        }
        let s8 = read_u32(base86 + u64::from(s33) + 0x39c).unwrap_or(0);
        let s9 = read_u32(base86 + u64::from(s33) + 0x3a0).unwrap_or(0);
        let s8_alt = read_u32(base86 + u64::from(s32) + 0x39c).unwrap_or(0);
        let heap = (self.heaps[0] != 0).then(|| crate::descriptor::heap(self.heaps[0] as This));
        let describe = |idx: u32| -> (Option<This>, String) {
            if idx == 0 {
                return (None, "zero".into());
            }
            let Some(h) = heap.and_then(|hp| hp.handle(idx)) else {
                return (None, "no-handle".into());
            };
            let txt = crate::descriptor::view_text(h);
            let res = crate::descriptor::view(h).and_then(|v| match v {
                View::Shader(r, ..) | View::Unordered(r, ..) if crate::resource::buffer_bytes(r as This).is_none() => {
                    Some(r as This)
                }
                View::Placed(_, resource, desc) if resource[0] != 1 => {
                    crate::resource::texture_at(u64::from(desc[10]) | u64::from(desc[11]) << 32, &resource)
                }
                _ => None,
            });
            (res, txt)
        };
        let (res8, txt8) = describe(s8);
        let (res9, txt9) = describe(s9);
        let (_, txt8a) = describe(s8_alt);
        crate::flashrec::in_list(key, || {
            format!("hzb_slots s88={s88:#x} s32={s32:#x} s33={s33:#x} s8={s8}({txt8}) s9={s9}({txt9}) s8alt={s8_alt}({txt8a})")
        });
        if !crate::flashrec::keeps_pyramid() {
            return;
        }
        // Only copy the main-camera pass (the one that binds `1.4w`).
        if crate::descriptor::view(*t1 + 4 * 32).is_none() {
            return;
        }
        for (what, res) in [("hzb_s8", res8), ("hzb_s9", res9)] {
            let Some(resource) = res else { continue };
            Self::keep_all_mips(list, what, resource);
        }
    }

    /// For the frame recording: copies out all mip levels (0..min(mips, 8)) of a
    /// texture right before `cull tree` samples it.
    #[cfg(feature = "diagnostics")]
    fn keep_all_mips(list: &HostList, what: &'static str, resource: This) {
        let Some(host) = crate::host::host() else { return };
        let Some(copy) = crate::resource::host_copy(resource) else { return };
        // SAFETY: a live texture.
        let desc = unsafe { copy.texture.GetDesc() };
        let levels = u32::from(desc.MipLevels).min(10);
        if levels == 0 {
            return;
        }
        let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); levels as usize];
        let mut total = 0;
        // SAFETY: outputs for `levels` subresources.
        unsafe {
            host.device.GetCopyableFootprints(&desc, 0, levels, 0, Some(footprints.as_mut_ptr()), None, None, Some(&mut total));
        }
        if total == 0 || total > 16 << 20 {
            return;
        }
        let Some(back) = host.read_back_pooled(total) else { return };
        let bring = |wanted: u32| {
            let (texture, before) = list.transition(resource, wanted)?;
            let state = |s: u32| D3D12_RESOURCE_STATES(s as i32);
            // SAFETY: an open list, a live texture.
            unsafe { list.list.ResourceBarrier(&[crate::host::transition(texture, state(before), state(wanted))]) };
            Some(before)
        };
        let shaders = (D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE).0 as u32;
        let before = bring(D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32).unwrap_or(shaders);
        let buffer: &ID3D12Resource = &back;
        for (i, footprint) in footprints.iter().enumerate() {
            let to = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: a borrowed pointer the location never releases.
                pResource: unsafe { std::mem::transmute_copy(buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *footprint },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(&copy.texture) },
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: i as u32 },
            };
            // SAFETY: an open list, live resources.
            unsafe { list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
        }
        bring(before);
        let image = crate::flashrec::Image { what, back, levels: footprints };
        crate::flashrec::image(list.list.as_raw() as usize, image);
    }

    /// For the frame recording: the buffers a culling dispatch is given.
    #[cfg(feature = "diagnostics")]
    fn culling_watched(&self, list: &HostList, name: &str) {
        if !matches!(name, "tree" | "prop" | "slod" | "pyramid" | "meshlet_args") {
            return;
        }
        let key = list.list.as_raw() as usize;
        for (slot, root) in self.compute.iter().enumerate() {
            match root {
                Root::Table(at) if *at != 0 => {
                    for k in 0..16 {
                        let mut there = [0u8; 32];
                        if !crate::host::read_into((at + k * 32) as *const u8, &mut there) {
                            break;
                        }
                        let Some(view) = crate::descriptor::view(at + k * 32) else { continue };
                        let range = match &view {
                            crate::descriptor::View::Constant(at, len) => Some((*at, u64::from(*len))),
                            view => crate::descriptor::host::buffer_range(view),
                        };
                        if let Some((at, len)) = range {
                            let kind = if matches!(view, crate::descriptor::View::Unordered(..) | crate::descriptor::View::Placed(true, ..)) { "w" } else { "" };
                            crate::flashrec::watch(key, format!("{name} {slot}.{k}{kind} of {len:#x}"), at, len);
                        }
                    }
                }
                Root::View(at) => crate::flashrec::watch(key, format!("{name} v{slot}"), *at, 256),
                _ => {}
            }
        }
    }

    /// For the frame recording: a dispatch of one of the title's culling
    /// programs, and what it is given, as the list is made.
    #[cfg(feature = "diagnostics")]
    fn culling_text(&self, name: &str, groups: [u32; 3]) -> String {
        use std::fmt::Write as _;
        let mut out = format!("cull {name} {}x{}x{}", groups[0], groups[1], groups[2]);
        for (slot, root) in self.compute.iter().enumerate() {
            let _ = match root {
                Root::None => Ok(()),
                Root::Table(at) => write!(out, " t{slot}={}", crate::flashrec::table(*at)),
                Root::Constants(words) => write!(out, " w{slot}={:x?}", &words[..words.len().min(12)]),
                Root::View(at) => write!(out, " v{slot}={}", crate::flashrec::constants(*at, 256)),
            };
            if let (Root::Table(at), "pyramid") = (root, name) {
                for k in 0..8 {
                    let shown = crate::descriptor::view_text(at + k * 32);
                    let _ = write!(out, " [{slot}.{k} {shown}]");
                }
            }
        }
        out
    }

    /// The walls trace (`crate::host::walls_trace`): one log line per
    /// frame with the draws of its main pass (four or more colour targets)
    /// by scissor rectangle, and how often each of the title's culling
    /// programs was dispatched. The title clips what it draws
    /// through a window or door to that opening's rectangle while it holds
    /// the camera to be in a room (run 182, frame 1529: 1,386 draws under
    /// `531 0 1789 1337`); in a launch without the room's walls the same
    /// shot has no such rectangle (run 187, frame 1414). The line shows
    /// the frame in which that changes.
    fn walls_census(&self, p: &HostPipeline, compute: bool) {
        const CULL: [(&str, &str); 9] = [
            ("55679a0547649d0b", "tree"),
            ("89d08e561897d4e5", "tree_imposter"),
            ("9209777e8face9dd", "grass"),
            ("17af15c4015cb4b6", "prop"),
            ("fdd56d97a806bcca", "prop_nocull"),
            ("42f717f1b4d18e94", "simple"),
            ("1c4b3c0547e3e6fa", "slod"),
            ("9146291b38ea9ce1", "meshlet_args"),
            ("42683eebec081520", "depth_pyramid_cpu_occlusion"),
        ];
        type Census = (u64, std::collections::BTreeMap<[i32; 4], u32>, [u32; 9]);
        static CENSUS: std::sync::Mutex<Census> =
            std::sync::Mutex::new((u64::MAX, std::collections::BTreeMap::new(), [0; 9]));
        let frame = crate::frame::current();
        let mut census = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
        if census.0 != frame {
            let draws: u32 = census.1.values().sum();
            if draws > 0 {
                let mut rects: Vec<([i32; 4], u32)> = census.1.iter().map(|(r, n)| (*r, *n)).collect();
                rects.sort_unstable_by_key(|r| std::cmp::Reverse(r.1));
                let scissors: Vec<String> = rects
                    .iter()
                    .take(5)
                    .map(|(r, n)| format!("{} {} {} {} x{n}", r[0], r[1], r[2], r[3]))
                    .collect();
                let counts = census.2;
                let culling: Vec<String> = CULL
                    .iter()
                    .zip(counts)
                    .filter(|(_, n)| *n > 0)
                    .map(|(c, n)| format!("{}={n}", c.1))
                    .collect();
                tracing::info!(
                    frame = census.0,
                    main_pass_draws = draws,
                    rectangles = rects.len(),
                    scissors = ?scissors,
                    culling = ?culling,
                    "walls trace: the frame's main pass by scissor rectangle, and its culling dispatches"
                );
            }
            census.0 = frame;
            census.1.clear();
            census.2 = [0; 9];
        }
        if compute {
            for (i, c) in CULL.iter().enumerate() {
                if p.stages.iter().any(|s| s.shader.hash.as_str() == c.0) {
                    census.2[i] += 1;
                }
            }
        } else if self.targets.iter().filter(|&&t| t != 0).count() >= 4 {
            let r = self.scissors.first().map_or([0; 4], |r| [r.left, r.top, r.right, r.bottom]);
            *census.1.entry(r).or_insert(0) += 1;
        }
    }

    fn roots_ref(&self, compute: bool) -> &Vec<Root> {
        if compute {
            &self.compute
        } else {
            &self.graphics
        }
    }

    /// `kept`: the entry's table keeps the title's slots though it holds
    /// constant buffers ([`State::constants_in_place`]): its constant buffers
    /// are in title memory in place, the card's to read where they are, with
    /// nothing to refresh (as for a fresh table's, `constant_raw_at`).
    #[allow(clippy::too_many_arguments)]
    fn table_entry(
        &mut self,
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        index: u32,
        handle: u64,
        kind: ResourceType,
        kept: bool,
        frame: u64,
        entry_quick: bool,
        stores: bool,
        tested_depth: usize,
        now: &mut MemoStamp,
        buf_epoch: &mut u64,
    ) {
        // (Said before the record is read: `HostHeap::table_reads`.)
        if crate::tablewrite::on() {
            host.table_reads(index, frame);
        }
        // SAFETY: a descriptor slot in title memory, as `mirror` reads it.
        let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        // Made from this record already, as `mirror` would find first, and
        // gone through by this list with nothing changed since: nothing to
        // do but say so, without the view (`VICTORY_ENTRY_QUICK`, on; `0`:
        // the view made each time). Most entries of most draws (105,925 of
        // 185,417 a frame, play-1127-1026), each a view looked up and copied
        // for nothing (4 % of the translating threads' time).
        if kept
            && kind == ResourceType::Cbv
            && entry_quick
            && host.made_from(index, words)
            && let Some(size) = crate::descriptor::inline_constant_size(words)
        {
            crate::port_cbv::in_place(size);
            host.tabled_in(index, false, frame);
            return;
        }
        if !(kept && kind == ResourceType::Cbv)
            && entry_quick
            && host.made_from(index, words)
            && let Some(texture) = self.entry_done(*now, *buf_epoch, kind, words, stores, tested_depth)
        {
            host.tabled_in(index, texture, frame);
            return;
        }
        // The host slot is made every time (other threads make and unmake
        // slots too); only what `readable` does is remembered.
        host.mirror_for_table_with(index, handle, frame, |view| {
            if kept && kind == ResourceType::Cbv {
                crate::port_cbv::in_place(match *view {
                    View::Constant(_, size) => size,
                    _ => 0,
                });
                host.tabled_in(index, false, frame);
                return;
            }
            self.entry_readable(list, kind, handle, words, view);
            now.epoch = list.epoch();
            *buf_epoch = list.buffer_epoch();
            now.copies = crate::shadow::copies_changed();
            // Up to date by this draw: not the texture pass's to make.
            host.tabled_in(index, crate::descriptor::host::is_texture_view(view), frame);
        });
    }

    /// [`State::constants_in_place`] without port 5 (shaders read constant
    /// buffers through constant buffer views): every constant buffer the
    /// table names is in title memory in place and on 256 bytes, so the view
    /// `table_entry`'s mirror makes in the title's slot is the host's as
    /// well, read where the title wrote it when the list runs (the title's
    /// constant ring is written once per allocation, and a page is used
    /// again only after the card is past it). With the title's constant
    /// buffers put on 256 bytes (`VICTORY_TITLE_CBV_ALIGN`, the loader),
    /// most tables with constant buffers stay direct; without, the few on
    /// 256 bytes by chance do.
    fn constants_direct(&self, group: &TableGroup, compute: bool) -> Result<(), crate::port_cbv::Afresh> {
        use crate::port_cbv::Afresh;
        if !group.indexed.is_empty() {
            return Err(Afresh::Indexed);
        }
        let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(group.slot)) else {
            return Err(Afresh::Heap);
        };
        let Some(heap) = self.heap_of(table).filter(|h| !h.samplers()) else {
            return Err(Afresh::Heap);
        };
        let Some(host) = heap.host() else {
            return Err(Afresh::Heap);
        };
        for u in group.entries.iter().filter(|u| u.kind == ResourceType::Cbv) {
            let handle = table + u64::from(u.table_offset_dwords) * 4;
            let Some(index) = heap.index(handle).filter(|&i| i < host.count()) else {
                return Err(Afresh::Slot);
            };
            let Some(View::Constant(address, size)) = crate::descriptor::view(handle).filter(|v| matches!(v, View::Constant(_, size) if *size > 0)) else {
                return Err(Afresh::View);
            };
            // (The copy lent, `crate::shadow::find_with`.)
            let fits = crate::shadow::find_with(address, u64::from(size), |shadow| {
                if !shadow.in_place() {
                    Err(Afresh::NotInPlace)
                } else {
                    let gpu = shadow.gpu(address);
                    if !gpu.is_multiple_of(256) {
                        Err(Afresh::Unaligned)
                    } else if !host.shows_or_unmade(index, handle, &shadow.buffer) {
                        Err(Afresh::Stale)
                    } else {
                        // Commit the direct CBV slot right here while we hold
                        // `(gpu, &shadow.buffer)` so `table_entry` immediately
                        // hits `host.made_from` instead of repeating `view_at`
                        // + `find_with` + staged `CopyDescriptorsSimple`.
                        host.commit_direct_cbv(index, handle, address, size, gpu, &shadow.buffer);
                        Ok(())
                    }
                }
            });
            fits.unwrap_or(Err(Afresh::NotInPlace))?;
        }
        Ok(())
    }

    /// Whether a table holding constant buffers can keep the title's own
    /// slots, as tables without them do (renderer port 5,
    /// [`crate::port_cbv::tables_on`]): every constant buffer it names is in
    /// title memory in place, on 16 bytes, in a slot of the host's range that
    /// has a raw twin; and the shader picks none of its slots by index. Then
    /// the title slot's raw twin, made by `table_entry`'s mirror, shows the
    /// very bytes a fresh slot's would, and nothing is copied either way.
    /// Whatever else (another heap, a slot past the host's, a buffer copied as
    /// before, a title slot made earlier from the same record with another
    /// copy than the one found now): afresh, as before, and why.
    fn constants_in_place(&self, group: &TableGroup, compute: bool) -> Result<(), crate::port_cbv::Afresh> {
        use crate::port_cbv::Afresh;
        if !group.indexed.is_empty() {
            return Err(Afresh::Indexed);
        }
        let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(group.slot)) else {
            return Err(Afresh::Heap);
        };
        let Some(heap) = self.heap_of(table) else {
            return Err(Afresh::Heap);
        };
        if heap.samplers() {
            return Err(Afresh::Heap);
        }
        let Some(host) = heap.host() else {
            return Err(Afresh::Heap);
        };
        for u in group.entries.iter().filter(|u| u.kind == ResourceType::Cbv) {
            let handle = table + u64::from(u.table_offset_dwords) * 4;
            let Some(index) = heap.index(handle).filter(|&i| i < host.count() && host.has_twin(i)) else {
                return Err(Afresh::Slot);
            };
            let Some(View::Constant(address, size)) = crate::descriptor::view(handle).filter(|v| matches!(v, View::Constant(_, size) if *size > 0)) else {
                return Err(Afresh::View);
            };
            // (The copy lent, `crate::shadow::find_with`.)
            let fits = crate::shadow::find_with(address, u64::from(size), |shadow| {
                if !shadow.in_place() {
                    Err(Afresh::NotInPlace)
                } else {
                    let offset = shadow.offset(address);
                    let width = shadow.width();
                    if !crate::descriptor::host::constant_raw_offset_fits(offset, width) {
                        Err(Afresh::Unaligned)
                    } else if !host.shows_or_unmade(index, handle, &shadow.buffer) {
                        Err(Afresh::Stale)
                    } else {
                        // Commit CBV + raw SRV twin directly here while we hold
                        // `(gpu, offset, width, &shadow.buffer)` so `table_entry`
                        // hits `host.made_from` immediately without a second
                        // `find_with`, `GetGPUVirtualAddress`/`GetDesc`, or staging copy.
                        host.commit_in_place_cbv(
                            index,
                            handle,
                            address,
                            size,
                            shadow.gpu(address),
                            offset,
                            width,
                            &shadow.buffer,
                        );
                        Ok(())
                    }
                }
            });
            fits.unwrap_or(Err(Afresh::NotInPlace))?;
        }
        Ok(())
    }

    /// [`readable`] for the table entry at `handle`, which held `words`
    /// before its host slot was made from it, unless this list went through
    /// the same record for the same reader with nothing changed since
    /// ([`memo_on`]). A draw of the world names a dozen such entries, and
    /// the next draw the same ones: each a texture's host copy, its upload,
    /// its twin and its state looked up again, or a buffer's copy found and
    /// its range noted again, to find all of it as the last draw left it.
    ///
    /// What it went through is kept by the record words (another view
    /// written into the slot is another record), the kind the shader reads
    /// it as, whether the shader stores, and the depth target the draw only
    /// tests, which is all `readable` goes by besides the view; and with
    /// when ([`MemoStamp`]): the list's epoch after it (what it changed
    /// itself it need not do again; anything else that changes the list
    /// moves the epoch), the tables of copies and the moment before.
    /// Whether this list went through the record `words` at `handle` for
    /// the same reader with nothing changed since ([`State::entry_readable`]'s
    /// memo, counted as found): then whether its view is a texture's.
    #[inline]
    fn entry_done(
        &mut self,
        now: MemoStamp,
        buf_epoch: u64,
        kind: ResourceType,
        words: [u32; 3],
        stores: bool,
        tested_depth: usize,
    ) -> Option<bool> {
        let key = (words, kind, stores, tested_depth);
        let &(stamp, depth, texture, tex_epoch) = self.entries_ready.get(&key)?;
        let expected_epoch = if tex_epoch { now.epoch } else { buf_epoch };
        if stamp.epoch != expected_epoch || stamp.copies != now.copies || stamp.moment != now.moment {
            return None;
        }
        if depth {
            TESTED_DEPTH.set((tested_depth, true));
        }
        memo_count(Memo::Entry, true);
        Some(texture)
    }

    fn entry_readable(&mut self, list: &HostList, kind: ResourceType, handle: u64, words: [u32; 3], view: &View) {
        let tested = TESTED_DEPTH.get();
        let key = (words, kind, STORES.get(), tested.0);
        let now = MemoStamp::now(list);
        let buf_epoch = list.buffer_epoch();
        if memo_on()
            && let Some(&(stamp, depth, _, tex_epoch)) = self.entries_ready.get(&key)
            && stamp.epoch == if tex_epoch { now.epoch } else { buf_epoch }
            && stamp.copies == now.copies
            && stamp.moment == now.moment
        {
            if depth {
                TESTED_DEPTH.set((tested.0, true));
            }
            memo_count(Memo::Entry, true);
            return;
        }
        TESTED_DEPTH.set((tested.0, false));
        let tex_epoch = readable(list, kind, view);
        let depth = TESTED_DEPTH.get().1;
        TESTED_DEPTH.set((tested.0, tested.1 || depth));
        // SAFETY: as in `table_entry`.
        let after = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        // A record the title rewrote meanwhile may not be the one the view
        // came from: not kept.
        if after == words {
            let texture = crate::descriptor::host::is_texture_view(view);
            let epoch = if tex_epoch { list.epoch() } else { list.buffer_epoch() };
            self.entries_ready.note(key, (MemoStamp { epoch, ..now }, depth, texture, tex_epoch));
        }
        memo_count(Memo::Entry, false);
    }

    /// [`root_view`], unless this list brought the same root view up to date
    /// with nothing changed since ([`memo_on`]): the copy found is the one
    /// found before, and its range is noted already. A copy in upload
    /// memory is made every time.
    fn root_view_ready(&mut self, list: &HostList, address: u64, srv: bool) -> Option<u64> {
        let now = MemoStamp::now_buffer(list);
        let known = self.root_views.iter().position(|r| (r.0, r.1) == (address, srv));
        if memo_on()
            && let Some(&(_, _, stamp, gpu, _len)) = known.map(|at| &self.root_views[at])
            && stamp == now
        {
            #[cfg(feature = "diagnostics")]
            crate::book::root(gpu, _len);
            memo_count(Memo::RootView, true);
            return Some(gpu);
        }
        let found = root_view(list, address, srv);
        memo_count(Memo::RootView, false);
        let kept = found.filter(|&(_, len)| len != 0).map(|(gpu, len)| (address, srv, MemoStamp { epoch: list.buffer_epoch(), ..now }, gpu, len));
        match (known, kept) {
            (Some(at), Some(kept)) => self.root_views[at] = kept,
            (Some(at), None) => {
                self.root_views.swap_remove(at);
            }
            (None, Some(kept)) => {
                // (A few a draw: the oldest go first.)
                if self.root_views.len() >= ROOT_VIEWS_KEPT {
                    self.root_views.remove(0);
                }
                self.root_views.push(kept);
            }
            (None, None) => {}
        }
        found.map(|(gpu, _)| gpu)
    }

    /// Sets root parameter `param` to the view or one-view table at `gpu`
    /// on the host list, unless it holds that already ([`HostArgs`]).
    fn set_root_view(&mut self, list: &HostList, compute: bool, param: u32, kind: RootKind, gpu: u64) {
        if self.host_args[usize::from(compute)].holds(param, HostArg::View(kind, gpu)) {
            return;
        }
        let l = list.list.quiet();
        let table = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu };
        // SAFETY: an open list; the callers say what lives at `gpu`.
        unsafe {
            match (compute, kind) {
                (false, RootKind::Cbv) => l.SetGraphicsRootConstantBufferView(param, gpu),
                (false, RootKind::Srv) => l.SetGraphicsRootShaderResourceView(param, gpu),
                (false, RootKind::Uav) => l.SetGraphicsRootUnorderedAccessView(param, gpu),
                (false, RootKind::Table) => l.SetGraphicsRootDescriptorTable(param, table),
                (true, RootKind::Cbv) => l.SetComputeRootConstantBufferView(param, gpu),
                (true, RootKind::Srv) => l.SetComputeRootShaderResourceView(param, gpu),
                (true, RootKind::Uav) => l.SetComputeRootUnorderedAccessView(param, gpu),
                (true, RootKind::Table) => l.SetComputeRootDescriptorTable(param, table),
            }
        }
    }

    /// The descriptors a shader reads through tables. Tables holding a
    /// constant buffer are made afresh for the draw in dynamic slots, with
    /// the constant data copied to upload memory when the list is
    /// submitted: the host wants constant buffers 256-byte aligned, the
    /// console only 16. Returns those tables' new byte offsets by root
    /// parameter; the other tables' slots are made from the title's.
    ///
    /// Within a list, the same table holding the same descriptors is made
    /// once: its constant data is copied at submission either way, and the
    /// big tables the world binds would otherwise take hundreds of slots per
    /// draw, wrapping the dynamic slots onto lists not yet submitted.
    pub(crate) fn tables(
        &mut self,
        list: &HostList,
        plan: &TablePlan,
        compute: bool,
    ) -> Few<(u8, u32), 16> {
        let mut fresh = [0u64; 4];
        // Tables with constant buffers that keep the title's slots (port 5).
        let mut kept_mask = [0u64; 4];
        let selected_slot = |mask: &[u64; 4], slot: u8| mask[usize::from(slot / 64)] & (1u64 << (slot % 64)) != 0;
        let tables_on = crate::port_cbv::tables_on();
        for group in &plan.groups {
            let slot = group.slot;
            // A table with unordered access views, copied now rather than
            // read from the title's slots when the card runs the list
            // (`VICTORY_SNAPSHOT_UAV_TABLES`, live; from VIda): lists run
            // frames after they are recorded, and the title writes its slots
            // anew for its next frame meanwhile; a culling pass then wrote
            // its results into the next frame's buffer, or into a null view,
            // and what it culled for was drawn from an empty list (trees,
            // terrain pieces and shadows gone for a frame). Not for tables
            // picked by index (they can be wide).
            let uav_snapshot = group.has_uav
                && group.indexed.is_empty()
                && group.max_dword / 8 < UAV_SNAPSHOT_MOST
                && crate::live::SNAPSHOT_UAV_TABLES.get();
            if uav_snapshot {
                let n = UAV_SNAPSHOTS.fetch_add(1, Ordering::Relaxed) + 1;
                if n == 1 || n == 1 << 20 {
                    tracing::info!(
                        times = n,
                        "tables with unordered access views copied when recorded (VICTORY_SNAPSHOT_UAV_TABLES)"
                    );
                }
            }
            let in_place = if uav_snapshot {
                None
            } else if group.has_cbv && tables_on {
                Some(self.constants_in_place(group, compute))
            } else if group.has_cbv
                && cbv_direct()
                && (!crate::port_cbv::on() || victory_shader::emit::raw_views() == 0)
            {
                Some(self.constants_direct(group, compute))
            } else {
                None
            };
            let kept = in_place == Some(Ok(()));
            // (Afresh anyway: not looked at.)
            let past_host = !(group.has_cbv && !kept)
                && match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::Table(table)) => self.heap_of(table).is_some_and(|heap| {
                        heap.host()
                            .is_some_and(|host| group.needs_snapshot(heap, host.count(), table))
                    }),
                    _ => false,
                };
            let needs_snapshot = (group.has_cbv && !kept) || past_host || uav_snapshot;
            match in_place {
                Some(Ok(())) if !past_host => {
                    crate::port_cbv::table_direct();
                    self.table_counts[3] += 1;
                    kept_mask[usize::from(slot / 64)] |= 1u64 << (slot % 64);
                }
                Some(Ok(())) => crate::port_cbv::table_afresh(crate::port_cbv::Afresh::Span),
                Some(Err(why)) => crate::port_cbv::table_afresh(why),
                None => {}
            }
            if needs_snapshot {
                fresh[usize::from(slot / 64)] |= 1u64 << (slot % 64);
            }
        }
        if !plan.direct.is_empty() {
            let mut now = MemoStamp::now(list);
            let mut buf_epoch = list.buffer_epoch();
            let frame = now.moment >> 32;
            let entry_quick = memo_on();
            let stores = STORES.get();
            let tested_depth = TESTED_DEPTH.get().0;
            let mut last: (usize, Option<(u64, &'static crate::descriptor::Heap, &'static crate::descriptor::host::HostHeap)>) =
                (usize::MAX, None);
            for &(g, e) in &plan.direct {
                let group = &plan.groups[g];
                if selected_slot(&fresh, group.slot) {
                    continue;
                }
                if last.0 != g {
                    let resolved = self
                        .roots_ref(compute)
                        .get(usize::from(group.slot))
                        .and_then(|root| match *root {
                            Root::Table(table) => {
                                let heap = self.heap_of(table)?;
                                let host = heap.host()?;
                                Some((table, heap, host))
                            }
                            _ => None,
                        });
                    last = (g, resolved);
                }
                let Some((table, heap, host)) = last.1 else {
                    continue;
                };
                let u = &group.entries[e];
                let handle = table + u64::from(u.table_offset_dwords) * 4;
                let Some(index) = heap.index(handle) else {
                    continue;
                };
                self.table_entry(
                    list,
                    host,
                    index,
                    handle,
                    u.kind,
                    selected_slot(&kept_mask, group.slot),
                    frame,
                    entry_quick,
                    stores,
                    tested_depth,
                    &mut now,
                    &mut buf_epoch,
                );
            }
        }
        let mut made = Few::default();
        for group in &plan.groups {
            let slot = group.slot;
            if !selected_slot(&fresh, slot) {
                continue;
            }
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
                continue;
            };
            let entries = &group.entries;
            let Some(heap) = self.heap_of(table) else {
                continue;
            };
            if heap.samplers() || (table - heap.start) % 32 != 0 {
                continue;
            }
            let Some(host) = heap.host() else {
                continue;
            };
            let mut selected: Vec<u32> = group
                .indexed
                .iter()
                .map(|index| {
                    let constant = self.user_value(
                        compute,
                        index.constant_slot,
                        RootType::Constants,
                        index.constant_dword,
                    );
                    // The shader adds i32 byte offsets and shifts by 5.
                    index.byte_offset.wrapping_add(constant << index.shift) / 32
                })
                .collect();
            selected.sort_unstable();
            selected.dedup();
            let n = (group.max_dword / 8).max(selected.last().copied().unwrap_or(0)) + 1;
            let last = table.checked_add(u64::from(n - 1) * 32);
            if n > crate::descriptor::host::DYNAMIC
                || last.and_then(|handle| heap.index(handle)).is_none()
            {
                once!(slot, n, "fresh descriptor table exceeds the available span");
                continue;
            }
            let list_views = crate::descriptor::host::list_views();
            let holds = crate::descriptor::host::list_holds();
            // SAFETY: descriptor slots in title memory.
            let read = |at: u64| unsafe { (at as *const [u32; 3]).read_unaligned() };
            // The table and what its entries hold (record words).
            let key = table_key(table, n, read);
            // Who reads of it, and as what, as far as [`readable`] goes by it.
            let reader = (std::ptr::from_ref(plan) as usize, plan.direct.len(), STORES.get(), TESTED_DEPTH.get().0);
            let part = self.part;
            if let Some(known) = self.fresh_tables.get_mut(&key).filter(|known| known.part == part || !made_before_a_cut(crate::toggled!("VICTORY_CUT_TABLES"))) {
                let first = known.first;
                self.table_counts[1] += 1;
                // This reader had it brought up to date, and nothing in the
                // list changed since: nothing to do again.
                let once = ready_once() && selected.is_empty() && !group.has_uav;
                if once
                    && known.epoch == list.epoch()
                    && let Some((_, depth)) = known.ready.iter().find(|(r, _)| *r == reader)
                {
                    if *depth {
                        TESTED_DEPTH.set((reader.3, true));
                    }
                    made.push((slot, first * 32));
                    continue;
                }
                let depth_before = TESTED_DEPTH.get();
                TESTED_DEPTH.set((depth_before.0, false));
                for u in entries.iter().filter(|u| u.kind != ResourceType::Cbv) {
                    let handle = table + u64::from(u.table_offset_dwords) * 4;
                    if let Some(view) = crate::descriptor::view(handle) {
                        readable(list, u.kind, &view);
                    }
                }
                for k in selected {
                    if group.entry(k).is_some() {
                        continue;
                    }
                    let handle = table + u64::from(k) * 32;
                    if let Some(view) = crate::descriptor::view(handle)
                        && let Some(kind) = view_kind(&view)
                    {
                        readable(list, kind, &view);
                    }
                }
                let depth = TESTED_DEPTH.get().1;
                TESTED_DEPTH.set((depth_before.0, depth_before.1 || depth));
                if once && let Some(known) = self.fresh_tables.get_mut(&key) {
                    // (The epoch as it is now: what this changed itself it
                    // need not do again.)
                    let epoch = list.epoch();
                    if known.epoch != epoch {
                        known.epoch = epoch;
                        known.ready.clear();
                    }
                    if known.ready.len() < 16 {
                        known.ready.push((reader, depth));
                    }
                }
                made.push((slot, first * 32));
                continue;
            }
            if self.recording == 0 {
                static NEXT: AtomicU64 = AtomicU64::new(1);
                self.recording = NEXT.fetch_add(1, Ordering::Relaxed);
            }
            let recording = self.recording;
            let heap_ptr = std::ptr::from_ref(heap) as usize;
            let mut from_slab = false;
            let first_opt = if victory_shader::emit::nvidia_mode()
                && self.dyn_slab.0 == heap_ptr
                && self.dyn_slab.2 >= n
            {
                let f = self.dyn_slab.1;
                self.dyn_slab.1 += n;
                self.dyn_slab.2 -= n;
                from_slab = true;
                Some(f)
            } else if victory_shader::emit::nvidia_mode() && n < 32 {
                const SLAB: u32 = 32;
                if let Some(slab_first) = Self::take_dynamic(host, SLAB) {
                    self.dynamic.push((heap_ptr, slab_first, SLAB));
                    if holds && crate::descriptor::host::null_released() {
                        self.nulled.push((heap_ptr, slab_first, SLAB));
                    }
                    self.dyn_slab = (heap_ptr, slab_first + n, SLAB - n);
                    from_slab = true;
                    Some(slab_first)
                } else {
                    Self::take_dynamic(host, n)
                }
            } else {
                Self::take_dynamic(host, n)
            };
            let Some(first) = first_opt else {
                // No room: the draw must not run with the title's own
                // offsets (slots never made for it); `bind` drops it.
                made.push((slot, u32::MAX));
                continue;
            };
            self.fresh_tables.insert(key, FreshTable { first, epoch: 0, ready: Vec::new(), part });
            if !from_slab {
                self.dynamic.push((heap_ptr, first, n));
                if holds && crate::descriptor::host::null_released() {
                    self.nulled.push((heap_ptr, first, n));
                }
            }
            // The title's own slots of this table: what the draw reads of
            // them it brings up to date here, in the dynamic slots.
            let title_first = heap.index(table).filter(|first| first + n <= host.count());
            self.table_counts[0] += 1;
            // They are such a table's, whatever they hold. (Of a big one,
            // which may lie over slots shaders pick by index, only the ones
            // the shader names.)
            if let Some(title) = title_first {
                for k in (0..n).filter(|&k| n <= 64 || group.entry(k).is_some()) {
                    host.slot_tabled(title + k);
                }
            }
            // The whole range: a shader may index past the entries its
            // used-resource list names (descriptor arrays).
            let mut pending = crate::descriptor::host::PendingCopies::new();
            for k in 0..n {
                let index = first + k;
                // A view this list has made before: its descriptor copied,
                // and nothing more if nothing changed in the list since.
                if list_views
                    && let Some(words) = crate::descriptor::record_at(table + u64::from(k) * 32)
                    && let Some(listed) = host.make_listed(recording, words, index, holds.then_some(&mut self.held), &mut pending)
                {
                    listed_ready(list, host, group, &selected, title_first, table, recording, k, words, listed);
                    continue;
                }
                let used = group.entry(k);
                match crate::descriptor::view(table + u64::from(k) * 32) {
                    Some(View::Constant(address, size)) => {
                        fresh_constant(list, heap, host, index, address, size, holds.then_some(&mut self.held));
                    }
                    Some(view) => {
                        host.make_at(index, &view);
                        let kind = used.map(|u| u.kind).or_else(|| {
                            selected.binary_search(&k).ok().and_then(|_| view_kind(&view))
                        });
                        if let Some(kind) = kind {
                            readable(list, kind, &view);
                        }
                        // The title's slot is a table's: out of the queue
                        // of textures picked by index if the draw read it
                        // (its texture is up to date now), and made in
                        // place as the texture pass would have made it,
                        // for a shader that picks it by index all the same.
                        if let Some(title) = title_first
                            && crate::descriptor::host::is_texture_view(&view)
                        {
                            host.texture_slot_tabled(title + k, kind.is_some());
                            if kind.is_some() {
                                host.mirror_after(list, title + k, table + u64::from(k) * 32);
                            }
                        }
                    }
                    None => {
                        host.make_null(index);
                        if used.is_some() {
                            once!(slot, "a table entry without a view");
                        }
                    }
                }
            }
            pending.flush();
            made.push((slot, first * 32));
        }
        made
    }

    /// The first draws, at debug level: what they bind and read
    /// (diagnostics builds).
    #[cfg(feature = "diagnostics")]
    fn trace(&self, kind: &str, count: u32, first: u32) {
        static TRACED: AtomicU64 = AtomicU64::new(0);
        if !tracing::enabled!(tracing::Level::DEBUG) {
            return;
        }
        let listed = crate::capture::listed(crate::queue::presented() + 1);
        let logged = listed || TRACED.fetch_add(1, Ordering::Relaxed) < 64;
        let targets: Vec<String> = self
            .targets
            .iter()
            .filter_map(|&t| crate::resource::host_made(t as This))
            .map(|t| {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                format!("{}x{} f{}", d.Width, d.Height, d.Format.0)
            })
            .collect();
        let v = self.vertex[0];
        let line = format!(
            "{kind} {count} from {first} topology {} pipeline {:#x} targets {targets:?} vb {:#x}+{} stride {} reads {:?}",
            self.topology,
            self.pipeline,
            v.address,
            v.size,
            v.stride,
            self.reads(false)
        );
        if logged {
            tracing::debug!("draw {line}");
        }
        let mut frame = FRAME.lock().unwrap_or_else(|e| e.into_inner());
        if frame.len() < 256 {
            frame.push(line);
        }
    }

    /// What a draw's shaders read, one line per used resource (diagnostics
    /// builds).
    #[cfg(feature = "diagnostics")]
    fn reads(&self, compute: bool) -> Vec<String> {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return vec!["no host pipeline".into()];
        };
        let mut out = Vec::new();
        for stage in &p.stages {
            let t = stage.translated();
            for u in &t.used {
                let what = match (u.root, self.roots_ref(compute).get(usize::from(u.slot))) {
                    (RootType::Table, Some(Root::Table(table))) => {
                        let handle = table + u64::from(u.table_offset_dwords) * 4;
                        describe(crate::descriptor::view(handle).as_ref())
                    }
                    (root, _) => format!("{root:?}"),
                };
                out.push(format!(
                    "{} {:?} s{}+{}: {what}",
                    stage.shader.hash, u.kind, u.slot, u.table_offset_dwords
                ));
            }
        }
        out
    }

    pub(crate) fn draw(
        &mut self,
        list: &HostList,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        self.window = None;
        #[cfg(feature = "diagnostics")]
        self.trace("draw", vertices, first);
        #[cfg(feature = "diagnostics")]
        let skipped = crate::pipeline::is_skipped(self.pipeline as This);
        #[cfg(not(feature = "diagnostics"))]
        let skipped = false;
        let pipeline = (!skipped).then(|| self.graphics_pipeline()).flatten();
        let drop_reason = if skipped {
            Some(DropReason::Other)
        } else if let Some(p) = pipeline {
            if !self.prepare_with(list, p, false, false) {
                Some(DropReason::Prepare)
            } else {
                // A pipeline with the rectangle geometry stage draws the title's
                // vertices as they are; any other gets its rectangles expanded.
                let rects = self.topology == RECTANGLES && !p.rects;
                if !rects || self.rectangles(list, p, vertices, first) {
                    // Rectangles were expanded into their own vertex buffers.
                    let (count, from) = if rects {
                        (vertices / 3 * 6, 0)
                    } else {
                        (vertices, first)
                    };
                    #[cfg(feature = "diagnostics")]
                    list.note_op(|| self.op_text(format!("draw {count}x{instances}"), false));
                    // The title's UI composite is a triangle over the screen: frame
                    // generation's HUD-less picture is taken right before it.
                    if vertices == 3 && instances == 1 {
                        self.before_ui_composite(list, p);
                    }
                    // SAFETY: an open list with everything set.
                    unsafe {
                        list.list
                            .DrawInstanced(count, instances, from, first_instance)
                    };
                    self.drew(list, Some(p));
                    DRAWN.fetch_add(1, Ordering::Relaxed);
                    #[cfg(feature = "diagnostics")]
                    self.flash_direct(p, count, instances);
                    None
                } else {
                    Some(DropReason::Other)
                }
            }
        } else {
            Some(DropReason::NoPipeline)
        };
        if let Some(reason) = drop_reason {
            record_drop(reason);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    /// Before a draw of the title's UI composite (both its programs, its
    /// first target the presented picture's): frame generation takes the
    /// picture as it is, without the UI (`crate::framegen::capture_hudless`).
    fn before_ui_composite(&self, list: &HostList, p: &HostPipeline) {
        if !p.is_ui_composite {
            return;
        }
        let Some(&target) = self.targets.first() else { return };
        if let Some(texture) = crate::resource::host_resource(target as This) {
            crate::framegen::capture_hudless(list, target as This, texture);
        }
    }

    /// Binds vertex buffers holding the rectangles of vertices `first..first
    /// + count` as triangles, made when the list is submitted.
    fn rectangles(&mut self, list: &HostList, p: &HostPipeline, count: u32, first: u32) -> bool {
        // The host list's vertex buffers are these from here on, not the
        // ones `prepare_with` gave it.
        self.host_vertex = None;
        let rects = u64::from(count / 3);
        for slot in 0..32 {
            let elements: Vec<(u32, u32)> = p
                .inputs
                .iter()
                .filter(|e| e.slot == slot && !e.per_instance)
                .map(|e| (e.offset, e.format))
                .collect();
            if elements.is_empty() {
                continue;
            }
            let v = self.vertex[slot as usize];
            let stride = u64::from(v.stride);
            let from = v.address + u64::from(first) * stride;
            if v.address == 0
                || stride == 0
                || u64::from(first + count) * stride > u64::from(v.size)
                || crate::shadow::find(from, rects * 3 * stride).is_none()
            {
                once!(slot, "rectangle vertices outside their buffer");
                return false;
            }
            let Some((gpu, to)) = list.scratch(rects * 6 * stride) else {
                return false;
            };
            let (from, to, stride) = (from as usize, to as usize, stride as usize);
            let n = rects as usize;
            list.defer_host_read(from, n * 3 * stride, move || {
                // The vertices are read through the kernel, at submission; in
                // place only if that fails, with no change of mapping under
                // the read (see `crate::watch::title_memory_reading`): while
                // the world streams a change is under way most of the time,
                // and this is the thread that submits.
                let mut read = vec![0u8; n * 3 * stride];
                let held = (!crate::host::read_into(from as *const u8, &mut read)).then(crate::watch::title_memory_reading);
                // SAFETY: the vertices lie in a title buffer (checked when
                // recorded) and the scratch memory is the list's.
                let (src, dst) = unsafe {
                    (
                        if held.is_some() { std::slice::from_raw_parts(from as *const u8, n * 3 * stride) } else { &read[..] },
                        std::slice::from_raw_parts_mut(to as *mut u8, n * 6 * stride),
                    )
                };
                crate::primitive::expand_rects(src, dst, stride, &elements);
            });
            let view = D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: gpu,
                SizeInBytes: (rects * 6 * stride as u64) as u32,
                StrideInBytes: v.stride,
            };
            // SAFETY: an open list; the view names live scratch memory.
            unsafe { list.list.quiet().IASetVertexBuffers(slot, Some(&[view])) };
        }
        true
    }

    pub(crate) fn draw_indexed(
        &mut self,
        list: &HostList,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        self.window = None;
        #[cfg(feature = "diagnostics")]
        self.trace("indexed", indices, first);
        #[cfg(feature = "diagnostics")]
        let skipped = crate::pipeline::is_skipped(self.pipeline as This);
        #[cfg(not(feature = "diagnostics"))]
        let skipped = false;
        let pipeline = (!skipped).then(|| self.graphics_pipeline()).flatten();
        // Indexed rectangles are drawn by the rectangle geometry stage
        // alone (nothing expands them on the CPU).
        let lost = self.topology == RECTANGLES && !pipeline.is_some_and(|p| p.rects);
        if lost {
            once!("indexed rectangles not drawn");
        }
        let drop_reason = if skipped {
            Some(DropReason::Other)
        } else if let Some(p) = pipeline {
            if lost {
                Some(DropReason::Other)
            } else if !self.prepare_with(list, p, true, false) {
                Some(DropReason::Prepare)
            } else {
                #[cfg(feature = "diagnostics")]
                list.note_op(|| self.op_text(format!("indexed {indices}x{instances}"), false));
                // SAFETY: an open list with everything set.
                unsafe {
                    list.list
                        .DrawIndexedInstanced(indices, instances, first, base, first_instance)
                };
                self.drew(list, Some(p));
                DRAWN.fetch_add(1, Ordering::Relaxed);
                #[cfg(feature = "diagnostics")]
                self.flash_direct(p, indices, instances);
                None
            }
        } else {
            Some(DropReason::NoPipeline)
        };
        if let Some(reason) = drop_reason {
            record_drop(reason);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }
}

impl State {
    /// A direct draw or mesh dispatch (`instances` 0) was recorded, for the
    /// flash detector (`crate::flash`).
    #[cfg(feature = "diagnostics")]
    fn flash_direct(&self, p: &HostPipeline, vertices: u32, instances: u32) {
        if crate::flash::on() {
            crate::flash::direct(p, vertices, instances);
        }
    }

    /// Shaders that can write buffers were recorded: arguments may be others
    /// from here on.
    fn buffers_written(&mut self) {
        if let Some(batch) = &mut self.batch {
            batch.wrote = true;
        }
    }

    /// A draw with the pipeline `p` was recorded (as [`State::buffers_written`]
    /// if its shaders can store to buffers).
    fn drew(&mut self, list: &HostList, p: Option<&HostPipeline>) {
        if p.is_none_or(|p| p.any_stores) {
            self.batch = None;
        }
        if let Some(p) = p
            && p.has_probe
        {
            self.light_probe(list, p, false);
        }
    }

    /// A buffer was copied to: what was clamped of it ahead is clamped anew.
    pub(crate) fn copied(&mut self) {
        self.window = None;
        self.batch = None;
    }

    /// The title waits for earlier work (a barrier or a pipeline sync).
    pub(crate) fn synced(&mut self) {
        if self.batch.as_ref().is_some_and(|b| b.wrote) {
            self.batch = None;
        }
    }

    /// The title waits for earlier work without holding the prefetch parser
    /// (`crate::list::syncs::batch_pfp`): what was written since the batch's
    /// clamp pass is not the title's to read as arguments yet, so the batch
    /// stays open (counted when it would have ended).
    pub(crate) fn waited_without_parser(&mut self) {
        if self.batch.as_ref().is_some_and(|b| b.wrote) {
            crate::list::syncs::kept_open();
        }
    }

    /// Where the clamped record of `kind` at `arguments` of the copy `args`
    /// is, from the open batch or a new one ([`batches`]). `None` if it
    /// cannot be clamped in one.
    fn batched(
        &mut self,
        list: &HostList,
        args: &std::sync::Arc<crate::shadow::Shadow>,
        arguments: u64,
        kind: u32,
    ) -> Option<(ID3D12Resource, u64)> {
        const DISPATCH: u32 = 2;
        // Another host list, or this one after its reset ([`windows`]).
        let use_id = list.use_id();
        if self.batch_list_id != use_id {
            self.batch_list_id = use_id;
            self.batch = None;
        }
        // A draw after dispatches waits for them.
        if kind != DISPATCH {
            self.synced();
        }
        let (id, offset) = (args.id(), args.offset(arguments));
        if let Some(b) = &mut self.batch
            && let Some(at) = b.table.place(id, offset, kind)
        {
            return Some((b.scratch.clone(), at));
        }
        self.batch = None;
        let (mut table, scratch) = crate::indirect::open_batch(list, (id, &args.buffer), &argument_copies(args))?;
        self.host_pipeline = 0;
        self.host_roots[1] = 0;
        let at = table.place(id, offset, kind)?;
        self.batch = Some(Batch { table, scratch: scratch.clone(), wrote: false });
        Some((scratch, at))
    }

    /// Indirect execution of a one-argument signature of `kind` (PC
    /// numbering: 0 draw, 1 indexed draw, 2 dispatch, 10 mesh dispatch) with
    /// records `stride` bytes apart at title address `arguments`, and the
    /// record count at `count` if the title gives one: the GPU reads them
    /// from the buffer's host copy, where earlier dispatches may have
    /// written them. False if it cannot run on the host.
    pub(crate) fn execute_indirect(
        &mut self,
        list: &HostList,
        (kind, stride, max): (u32, u32, u32),
        arguments: u64,
        count: Option<u64>,
    ) -> bool {
        // Skip before the argument clamp can mutate the indirect buffer.
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            crate::pipeline::note_drop(self.pipeline as This);
            return false;
        }
        if crate::pipeline::is_builder(self.pipeline as This) && !crate::pipeline::builder_runs() {
            return false;
        }
        const DRAW: u32 = 0;
        const INDEXED: u32 = 1;
        const DISPATCH: u32 = 2;
        const MESH: u32 = 10;
        #[cfg(feature = "diagnostics")]
        let why = |what: &str| {
            crate::flashrec::left_out(list.list.as_raw() as usize, || format!("indirect {kind}: {what}"));
            crate::pipeline::note_why(format!("indirect kind {kind}: {what}"));
        };
        #[cfg(not(feature = "diagnostics"))]
        let why = |_: &str| {};
        let Some(p) = self.graphics_pipeline() else {
            #[cfg(feature = "diagnostics")]
            crate::flashrec::left_out(list.list.as_raw() as usize, || format!("indirect {kind}: no host pipeline"));
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This);
            return false;
        };
        // Indirect rectangles (the title's tiled lighting, 256
        // indirect draws a frame, makes their corners from the vertex
        // number) are completed by the pipeline's geometry stage: the
        // arguments stay the title's, three vertices a rectangle. They
        // cannot be expanded on the CPU, which does not know their count.
        // shortcut: in a pipeline without that stage, a rectangle with no
        // per-vertex inputs is drawn as its first triangle (three vertices,
        // half of it), and one with vertex buffers is not drawn.
        let made_rects = !p.rects
            && kind == DRAW
            && self.topology == RECTANGLES
            && !p.inputs.iter().any(|e| !e.per_instance);
        if made_rects {
            once!("indirect rectangles without vertex inputs drawn as their first triangle");
        }
        let matches_kind = match kind {
            DRAW | INDEXED => {
                (self.topology != RECTANGLES || made_rects || p.rects) && !p.compute && !p.mesh
            }
            MESH => !p.compute && p.mesh,
            DISPATCH => p.compute,
            _ => false,
        };
        if !matches_kind {
            why(&format!(
                "pipeline mismatch (compute {}, mesh {}, topology {})",
                p.compute, p.mesh, self.topology
            ));
            return false;
        }
        let len = u64::from(stride) * u64::from(max.max(1));
        let Some(args) = crate::shadow::find_any(arguments, len) else {
            why("arguments outside title buffers");
            return false;
        };
        let counter = match count {
            Some(at) => match crate::shadow::find_any(at, 4) {
                Some(s) => Some((s, at)),
                None => {
                    why("count outside title buffers");
                    return false;
                }
            },
            None => None,
        };
        let Some(signature) = matches!(kind, DRAW | INDEXED | DISPATCH | MESH)
            .then(|| host_signature(kind, stride))
            .flatten()
        else {
            why("no host signature");
            return false;
        };
        if kind == MESH && (mesh_test() == 1 || !mesh_kept(self.pipeline)) {
            why("mesh draws are switched off (VICTORY_MESH_TEST=skip)");
            return false;
        }
        // A mesh program that runs each console group as several host
        // groups: its records' counts are multiplied in the clamp
        // (`crate::indirect::bound_split`), which the batches and windows do
        // not do, so it is clamped alone. (Before, such a program run
        // indirectly drew the first quarter of its console groups alone.)
        let split = if kind == MESH { p.mesh_split } else { 1 };
        if split > 1 {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::info!(
                    split,
                    "an indirect mesh execution of a program split over host groups: its group counts multiplied (VICTORY_MESH_SPLIT)"
                );
            });
        }
        // Opt-in targeted in-place indirect unclamping (`VICTORY_IN_PLACE_ALONE`):
        // off by default (`InPlaceAlone::None`) with zero hot-path overhead.
        // When triggered, clears open batch/window state and skips direct bypass,
        // batching, and windowing so single-record `bound_split` runs immediately
        // before `ExecuteIndirect` with fresh arguments and its barrier.
        let alone_mode = in_place_alone();
        let alone = alone_mode != InPlaceAlone::None
            && resolve_in_place_alone(
                alone_mode,
                kind,
                args.in_place(),
                p.stages.first().map(|s| s.shader.hash.as_str()),
                &mut self.batch,
                &mut self.window,
            ) == IndirectRoute::Alone;
        if alone {
            let n = IN_PLACE_ALONE_COUNT.fetch_add(1, Ordering::Relaxed) + 1;
            if n == 1 || n == 1 << 20 {
                tracing::info!(
                    times = n,
                    "in-place indirect executions clamped alone (VICTORY_IN_PLACE_ALONE)"
                );
            }
        }
        // Optional direct indirect execution (`VICTORY_INDIRECT_CLAMP=0` or `auto`
        // after startup): skips clamp compute passes and scratch UAV barriers when
        // `split == 1` and arguments are 4-byte aligned within `args`.
        // Bypassed when `alone` is active so opt-in `VICTORY_IN_PLACE_ALONE` always
        // runs the targeted single-record `bound_split` clamp right before execution.
        let direct = if !alone && split == 1 && indirect_clamp_skip() && arguments.is_multiple_of(4) && args.left(arguments) >= len {
            args.refresh(list, arguments, len);
            if let Some((s, at)) = &counter {
                s.refresh(list, *at, 4);
            }
            if list.first_use(1 << 62 | std::sync::Arc::as_ptr(&args) as usize) {
                list.keep(&args.buffer);
            }
            self.window = None;
            Some((args.buffer.clone(), args.offset(arguments)))
        } else {
            None
        };
        // One record without a count: clamped in a batch.
        let batch = if !alone && direct.is_none() && split == 1 && max == 1 && count.is_none() {
            args.refresh(list, arguments, len);
            self.batched(list, &args, arguments, kind)
        } else {
            None
        };
        if batch.is_some() {
            self.window = None;
        }
        #[cfg(feature = "diagnostics")]
        let from_batch = batch.is_some();
        // A window of records clamped in one pass (`windows`): for single
        // records without a count buffer, drawn by shaders that store to no
        // buffer. Anything else ends the window: it uses the scratch buffer
        // or may write the arguments.
        let offset = args.offset(arguments);
        let windowed = !alone
            && direct.is_none()
            && windows()
            && split == 1
            && kind != DISPATCH
            && max == 1
            && count.is_none()
            && !p.any_stores;
        // Another host list (a new one after a cut, or this one after its
        // reset) has another scratch buffer, or this one's with old bytes.
        let use_id = list.use_id();
        if !windowed || self.window_list_id != use_id {
            self.window = None;
            if windowed {
                self.window_list_id = use_id;
            }
        }
        let same = |w: &Window| w.copy == args.id() && w.kind == kind && w.stride == stride;
        let hit = self
            .window
            .as_ref()
            .filter(|w| same(w) && offset >= w.base)
            .filter(|w| (offset - w.base) % u64::from(w.step) == 0 && (offset - w.base) / u64::from(w.step) < u64::from(w.records))
            .map(|w| (w.scratch.clone(), offset - w.base));
        let (bounded, at) = match direct.or(batch).or(hit) {
            Some(hit) => hit,
            None => {
                // A record a short step after the last window's last one
                // (the same step as that window's, if it had one): the
                // title walks the buffer, so the ones that step apart
                // after it are clamped with it.
                let (step, records) = match &self.window {
                    Some(w) if windowed && same(w) => {
                        let last = w.base + u64::from(w.records - 1) * u64::from(w.step);
                        let step = offset.saturating_sub(last);
                        let walks = step >= u64::from(stride)
                            && step <= 256
                            && step % 4 == 0
                            && (w.records == 1 || step == u64::from(w.step));
                        if walks {
                            let fit = (args.left(arguments) / step).min(WINDOW_MOST) as u32;
                            (step as u32, (if w.records == 1 { 16 } else { w.records * 2 }).min(fit).max(1))
                        } else {
                            (stride, max)
                        }
                    }
                    _ => (stride, max),
                };
                args.refresh(list, arguments, len.max(u64::from(step) * u64::from(records)));
                if let Some((s, at)) = &counter {
                    s.refresh(list, *at, 4);
                }
                // Bounded first: the clamp binds a compute pipeline of its
                // own and copies clamped active records into a scratch
                // buffer at offset 0.
                let count_arg = counter.as_ref().map(|(s, at)| (&s.buffer, s.offset(*at)));
                // More than the record asked for: a window clamped ahead,
                // whose unfilled slots must not spend the list's budget.
                let bounded = if windowed && records > 1 {
                    crate::indirect::bound_ahead(list, (&args.buffer, offset), (kind, step, records))
                } else {
                    crate::indirect::bound_split(list, (&args.buffer, offset), count_arg, (kind, step, records), split)
                };
                let Some(bounded) = bounded else {
                    self.window = None;
                    why("not bounded (no clamp, or arguments not 4-byte aligned)");
                    return false;
                };
                self.host_pipeline = 0;
                self.host_roots[1] = 0;
                self.window = windowed.then(|| Window {
                    copy: args.id(),
                    kind,
                    stride,
                    step,
                    base: offset,
                    records,
                    scratch: bounded.clone(),
                });
                (bounded, 0)
            }
        };
        let ran = match kind {
            DRAW | INDEXED => self.prepare_with(list, p, kind == INDEXED, false),
            MESH => self.prepare_with(list, p, false, true),
            DISPATCH => self.bind(list, p, true),
            _ => false,
        };
        if !ran {
            why("prepare failed");
            return false;
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| {
            self.op_text(format!("indirect kind {kind} max {max} at {arguments:#x}"), kind == DISPATCH)
        });
        #[cfg(feature = "diagnostics")]
        list.ran_indirect(p.pso.as_raw() as usize, &p.name, kind, max, &self.user);
        #[cfg(feature = "diagnostics")]
        crate::flashrec::executed(
            list.list.as_raw() as usize,
            &p.name,
            crate::flashrec::Exec { pipeline: p.pso.as_raw() as usize, kind, stride, max, arguments },
        );
        if kind == MESH {
            self.mesh_scissor(list, true);
        }
        #[cfg(feature = "diagnostics")]
        let rt = if kind == DISPATCH { self.rt_begin(list, p) } else { None };
        // SAFETY: an open list with everything set; the scratch buffer and
        // host copies are kept alive by the list, and the signature is cached.
        unsafe {
            list.list.ExecuteIndirect(
                signature,
                max,
                &bounded,
                at,
                counter.as_ref().map(|(s, _)| &s.buffer),
                counter.as_ref().map_or(0, |(s, at)| s.offset(*at)),
            )
        };
        #[cfg(feature = "diagnostics")]
        list.rt_end(rt);
        if kind == MESH {
            self.mesh_scissor(list, false);
        }
        // What the execution ran, read back once the list has run.
        #[cfg(feature = "diagnostics")]
        if crate::flash::on() {
            crate::flash::executed(list, p, (kind, stride, max), arguments, &args, (&bounded, at), from_batch);
        }
        if kind == DISPATCH {
            self.buffers_written();
            // The reflections' resolve runs indirectly (`crate::ambient`).
            if let Some(role) = p.stages.first().and_then(|s| s.shader.ambient)
                && (crate::ambient::on()
                    || (crate::ambient::glass_debug() > 0
                        && matches!(
                            role,
                            crate::ambient::Role::Reflect(crate::ambient::ReflectKind {
                                target: crate::ambient::ReflectTarget::Glass,
                                ..
                            }) | crate::ambient::Role::UpscaleAlpha
                        )))
                && self.ambient(list, p, role, [0, 0, 0])
            {
                self.host_pipeline = 0;
                self.host_roots[1] = 0;
            }
        } else {
            self.drew(list, Some(p));
        }
        // The scratch buffer stays readable as arguments: the next draw of
        // the window reads it with no barrier, and the next clamp moves it
        // back (`crate::indirect`).
        if kind == DISPATCH {
            DISPATCHED.fetch_add(1, Ordering::Relaxed);
        } else {
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        true
    }
}

/// `DispatchX`: the counts are threads (the console's dispatch initiator bit
/// "use thread dimensions"; DexNom/VIctory bc3cd4b0). Taken for groups, a
/// rehydration stage of the structure builder ran up to 64 times its threads
/// and stored over the structures after its own (runs light-1 to light-9).
const THREAD_DIMENSIONS: u32 = 0x20;

/// `VICTORY_THREAD_DIMENSIONS=0`: such counts are taken for groups, as before.
fn thread_dimensions() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_THREAD_DIMENSIONS").is_none_or(|v| v != "0"))
}

/// The groups of `size` threads that hold `threads`.
fn dispatch_groups(threads: [u32; 3], size: [u32; 3]) -> [u32; 3] {
    std::array::from_fn(|i| threads[i].div_ceil(size[i]))
}

/// Where a compute pipeline's user data has a word the host computes: the
/// root parameter and the dword in it.
fn compute_word(p: &HostPipeline, kind: u32) -> Option<(u32, u32)> {
    let stage = p.stages.first().filter(|_| p.compute)?;
    let (param, _) = stage.user_data?;
    let word = stage.translated().host.user_data.iter().find(|u| u.root == RootType::Other(kind))?;
    Some((param, word.index))
}

#[cfg(test)]
mod thread_tests {
    use super::*;

    #[test]
    fn threads_are_counted_in_the_programs_groups() {
        assert_eq!(dispatch_groups([8847, 1, 1], [64, 1, 1]), [139, 1, 1]);
        assert_eq!(dispatch_groups([74, 1, 1], [64, 1, 1]), [2, 1, 1]);
        assert_eq!(dispatch_groups([32, 1, 1], [32, 1, 1]), [1, 1, 1]);
        assert_eq!(dispatch_groups([0, 12, 9], [64, 4, 4]), [0, 3, 3]);
    }
}

/// The host command signature for one argument of `kind` with records
/// `stride` bytes apart (no root arguments, so no root signature), made
/// once and cached per thread to avoid cross-thread mutex and COM refcount
/// contention on every indirect execution.
fn host_signature(kind: u32, stride: u32) -> Option<&'static ID3D12CommandSignature> {
    struct SyncSig(&'static ID3D12CommandSignature);
    // SAFETY: D3D12 command signatures are immutable, free-threaded COM objects
    // that live for the duration of the process once created.
    unsafe impl Send for SyncSig {}
    unsafe impl Sync for SyncSig {}

    thread_local! {
        static LOCAL: std::cell::RefCell<Vec<((u32, u32), &'static ID3D12CommandSignature)>> =
            const { std::cell::RefCell::new(Vec::new()) };
    }
    if let Some(sig) = LOCAL.with(|local| {
        local
            .borrow()
            .iter()
            .find(|(k, _)| *k == (kind, stride))
            .map(|&(_, s)| s)
    }) {
        return Some(sig);
    }
    static MADE: std::sync::Mutex<Vec<((u32, u32), SyncSig)>> = std::sync::Mutex::new(Vec::new());
    let sig = {
        let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, s)) = made.iter().find(|(k, _)| *k == (kind, stride)) {
            s.0
        } else {
            let argument = D3D12_INDIRECT_ARGUMENT_DESC {
                Type: D3D12_INDIRECT_ARGUMENT_TYPE(kind as i32),
                ..Default::default()
            };
            let desc = D3D12_COMMAND_SIGNATURE_DESC {
                ByteStride: stride,
                NumArgumentDescs: 1,
                pArgumentDescs: &argument,
                NodeMask: 0,
            };
            let mut signature: Option<ID3D12CommandSignature> = None;
            // SAFETY: a description of one argument; no root arguments.
            let result = unsafe {
                crate::host::host()?.device.CreateCommandSignature(
                    &desc,
                    None::<&ID3D12RootSignature>,
                    &mut signature,
                )
            };
            if let Err(e) = result {
                once!(error = %e, kind, stride, "host command signature refused");
                return None;
            }
            let sig: &'static ID3D12CommandSignature = Box::leak(Box::new(signature?));
            made.push(((kind, stride), SyncSig(sig)));
            sig
        }
    };
    LOCAL.with(|local| local.borrow_mut().push(((kind, stride), sig)));
    Some(sig)
}

/// Gets what a shader reads or writes through a view ready: buffer data
/// copied, textures moved to the state they need.
pub(crate) fn view_kind(view: &View) -> Option<ResourceType> {
    match view {
        View::Shader(..) | View::Placed(false, ..) => Some(ResourceType::Srv),
        View::Unordered(..) | View::Placed(true, ..) => Some(ResourceType::Uav),
        _ => None,
    }
}

/// The host state a depth view needs of its texture: the read state if the
/// view writes no plane the format has (the title's read-only flags), else
/// the write state.
/// shortcut: whole textures have one state, so a view that writes one of
/// two planes counts as writing.
fn depth_state(texture: &ID3D12Resource, desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>) -> u32 {
    // D16_UNORM and D32_FLOAT: depth formats without a stencil plane.
    const ONE_PLANE: [i32; 2] = [55, 40];
    let Some(desc) = desc else {
        return DEPTH_WRITE;
    };
    let format = if desc.Format.0 == 0 {
        // SAFETY: a live texture; a view without a format has its own.
        unsafe { texture.GetDesc() }.Format.0
    } else {
        desc.Format.0
    };
    let mut needed = D3D12_DSV_FLAG_READ_ONLY_DEPTH.0;
    if !ONE_PLANE.contains(&format) {
        needed |= D3D12_DSV_FLAG_READ_ONLY_STENCIL.0;
    }
    if desc.Flags.0 & needed == needed {
        DEPTH_READ
    } else {
        DEPTH_WRITE
    }
}

/// A few things, up to `N` of them without memory of the heap: what a draw's
/// tables are gone through with, some six lists a stage.
#[derive(Debug)]
pub(crate) struct Few<T, const N: usize> {
    few: [T; N],
    len: usize,
    /// All of them, if they are more.
    many: Vec<T>,
}

impl<T: Copy + Default, const N: usize> Default for Few<T, N> {
    fn default() -> Self {
        Few { few: [T::default(); N], len: 0, many: Vec::new() }
    }
}

impl<T: Copy, const N: usize> Few<T, N> {
    fn push(&mut self, what: T) {
        if self.many.is_empty() && self.len < N {
            self.few[self.len] = what;
            self.len += 1;
        } else {
            if self.many.is_empty() {
                self.many.extend_from_slice(&self.few);
            }
            self.many.push(what);
        }
    }
}

impl<T, const N: usize> std::ops::Deref for Few<T, N> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        if self.many.is_empty() { &self.few[..self.len] } else { &self.many }
    }
}

impl<T, const N: usize> std::ops::DerefMut for Few<T, N> {
    fn deref_mut(&mut self) -> &mut [T] {
        if self.many.is_empty() { &mut self.few[..self.len] } else { &mut self.many }
    }
}

impl<T: PartialEq, const N: usize> PartialEq for Few<T, N> {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

impl<T: Eq, const N: usize> Eq for Few<T, N> {}

/// A table made afresh in dynamic slots, in a list ([`State::tables`]).
struct FreshTable {
    first: u32,
    /// The part of the list it was made in ([`State::part`]).
    part: u32,
    /// The list's epoch ([`HostList::epoch`]) at which all its entries that
    /// these readers (a stage's list of what it reads, whether it stores, the
    /// tested depth target) read were brought up to date, and whether that read the
    /// tested depth target.
    epoch: u64,
    ready: Vec<((usize, usize, bool, usize), bool)>,
}

/// Since the last frame-rate line: draws and dispatches whose table was made
/// in a part of their list ahead of a cut.
pub(crate) static CUT_TABLES: AtomicU64 = AtomicU64::new(0);

/// A draw's table was made by a part of its list ahead of a cut: whether it is
/// made again (`VICTORY_CUT_TABLES`, on; `0`: used as it is, as before).
///
/// A list is cut at its waits for memory values into host lists that are
/// submitted, land and are reset each on its own (`crate::list`). Their dynamic
/// slots are kept until the last has run, but the constant buffers those show
/// are in scratch memory of the host list that recorded them
/// ([`fresh_constant`]), which is another list's as soon as that one has run
/// and was reset: the pool gives the chunk given back last, so the next list
/// recorded takes it, and writes its own constants there when it is submitted.
/// A part behind the cut stands at its wait meanwhile, or is on the card: its
/// draws read that list's constants. With one frame at a time on the card
/// little is recorded between the two; with the next frame's lists recorded by
/// then it is a matter of which comes first. (In the frame of capture-2 no
/// table is read across a cut; [`CUT_TABLES`] counts them.)
fn made_before_a_cut(again: bool) -> bool {
    CUT_TABLES.fetch_add(1, Ordering::Relaxed);
    again
}

/// Whether a table a list reads again, with nothing changed in the list
/// since, is left as it is (`VICTORY_READY_ONCE=0`: every entry is gone
/// through again at every draw).
fn ready_once() -> bool {
    crate::toggled!("VICTORY_READY_ONCE")
}

/// Whether per-draw work a list did already, with nothing changed since that
/// it depends on, is left as it is (`VICTORY_DRAW_MEMO=0`: all of it done
/// at every draw, as before). The translating threads spent 5 to 6 Âµs a
/// call in busy scenes, 265 to 336 ms a frame between them, and most draws
/// of a list bind what the draw before bound:
/// - the table entries a shader reads, made readable ([`State::entry_readable`]);
/// - the vertex and index buffers: their copies found and their ranges
///   noted, and the host list given them ([`State::prepare_for`]);
/// - root views: their copies found and their ranges noted
///   ([`State::root_view_ready`]);
/// - root arguments set on the host list ([`HostArgs`]).
///
/// What a memo keeps is what the host list was given, or what the work
/// found, with what it went by; it is used only while all of that is the
/// same and, for work on copies and states, while the [`MemoStamp`] is.
/// What is remembered is noted with the switch off too, so that it can be
/// turned on while the title runs (`VICTORY_AB`).
const fn memo_on() -> bool {
    true
}

/// When a memo of [`memo_on`] was made: the list's epoch after the work
/// ([`HostList::epoch`]: anything that changes what bringing a draw's
/// textures and buffers up to date depends on moves it, the list's reset
/// and title memory it writes among them, and each list starts with an
/// epoch no other had), and before it, the count of changes to the tables
/// copies are found in ([`crate::shadow::copies_changed`]) and the moment
/// ([`crate::host::moment`], which the copies of memory outside buffers note
/// when they are asked for).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MemoStamp {
    epoch: u64,
    copies: u64,
    moment: u64,
}

impl MemoStamp {
    fn now(list: &HostList) -> Self {
        MemoStamp { epoch: list.epoch(), copies: crate::shadow::copies_changed(), moment: crate::host::moment() }
    }

    fn now_buffer(list: &HostList) -> Self {
        MemoStamp { epoch: list.buffer_epoch(), copies: crate::shadow::copies_changed(), moment: crate::host::moment() }
    }
}

/// Root views kept by a list ([`State::root_view_ready`]).
const ROOT_VIEWS_KEPT: usize = 16;

/// A table entry as [`readable`] goes by it: its record words (`[a, b]` as
/// one `u64`, `c` packed with `kind` and `stores` in the second `u64`), and
/// the depth target the draw only tests.
type EntryKey = (u64, u64, usize);

/// The table entries [`readable`] went through in a list
/// ([`State::entry_readable`]): when, whether that read the tested depth
/// target, and whether the view was a texture's ([`State::entry_done`]).
#[derive(Default)]
struct EntriesReady(EntryMap);

impl EntriesReady {
    /// Entries kept; past that, all are let go and kept anew.
    ///
    /// Under half of [`EntriesReady::ROOM`]: the map then never grows past
    /// that room. Entries are taken out as well as put in, and a map whose
    /// free room the taken-out ones used up grows only if it is more than half
    /// full (else it is put in order where it is). With 16,384 it grew to
    /// 65,536 places (3.7 MB), was let go at the list's next reset as too big,
    /// and grew again from nothing: those growths' blocks, made under the
    /// process heap's lock, held it 2.2 s of 65 s of the threads' time in the
    /// profile of play-20261127-160853, while every allocation of every thread
    /// waited (`crate::bigalloc`).
    const MOST: usize = 14_000;
    /// The room of a map of 32,768 places, which holds [`EntriesReady::MOST`]
    /// entries: a map with no more room keeps it from list to list.
    const ROOM: usize = 28_672;

    #[inline]
    fn key(([a, b, c], kind, stores, tested): ([u32; 3], ResourceType, bool, usize)) -> EntryKey {
        let kind_bits = match kind {
            ResourceType::Cbv => 0u64,
            ResourceType::Srv => 1u64,
            ResourceType::Uav => 2u64,
            ResourceType::Sampler => 3u64,
            ResourceType::Other(v) => 4u64 | (u64::from(v) << 3),
        };
        (u64::from(a) << 32 | u64::from(b), u64::from(c) | (kind_bits << 32) | (u64::from(stores) << 43), tested)
    }

    fn get(&self, key: &([u32; 3], ResourceType, bool, usize)) -> Option<&(MemoStamp, bool, bool, bool)> {
        self.0.get(&Self::key(*key))
    }

    fn note(&mut self, key: ([u32; 3], ResourceType, bool, usize), done: (MemoStamp, bool, bool, bool)) {
        let key = Self::key(key);
        if self.0.capacity() == 0
            && let Some(kept) = rooms().then(|| ROOMS.lock().unwrap_or_else(|e| e.into_inner()).pop()).flatten()
        {
            self.0 = kept;
            ROOM_COUNTS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        if self.0.len() >= Self::MOST && !self.0.contains_key(&key) {
            self.0.clear();
        }
        self.0.insert(key, done);
    }

    #[cfg(test)]
    fn remove(&mut self, key: &([u32; 3], ResourceType, bool, usize)) {
        self.0.remove(&Self::key(*key));
    }

    fn clear(&mut self) {
        self.0.clear();
    }
}

type EntryMap = std::collections::HashMap<EntryKey, (MemoStamp, bool, bool, bool), std::hash::BuildHasherDefault<crate::host::AddressHash>>;

/// Maps of [`EntriesReady`] whose list went, kept for the next to need one
/// (`VICTORY_MEMO_ROOMS`, on; `0`: let go with their list, as before).
///
/// A list's state goes when its submission has run (`list::recycle`), and
/// its map with it: a block of up to 1.9 MB given back to the system, and
/// one made again by the next list, page by page (the bigger ones by
/// `VirtualAlloc`/`VirtualFree`, which wait for the process's address-space
/// lock beside the page copier's mappings: 1.2 s of 26 s in the freezes of
/// play-20261127-165235). Never on the streaming path of 11:55 (the table
/// of streamed pages off, `crate::soft::streaming_1155`), which had no such
/// keeping.
static ROOMS: std::sync::Mutex<Vec<EntryMap>> = std::sync::Mutex::new(Vec::new());
/// Maps kept at most.
const ROOMS_MOST: usize = 32;
/// Since the start: maps taken from [`ROOMS`], maps put there.
pub(crate) static ROOM_COUNTS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

fn rooms() -> bool {
    !crate::soft::streaming_1155()
}

impl Drop for EntriesReady {
    fn drop(&mut self) {
        let room = self.0.capacity();
        if room == 0 || room > Self::ROOM || !rooms() {
            return;
        }
        let mut map = std::mem::take(&mut self.0);
        map.clear();
        let mut kept = ROOMS.lock().unwrap_or_else(|e| e.into_inner());
        if kept.len() < ROOMS_MOST {
            kept.push(map);
            ROOM_COUNTS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// What a root parameter is set to with a GPU address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RootKind {
    Cbv,
    Srv,
    Uav,
    /// A descriptor table (a one-view one: `root_uav`, `root_srv_table`).
    Table,
}

/// A root argument to be set on the host list.
#[derive(Clone, Copy, Debug)]
enum HostArg<'a> {
    Constants(&'a [u32]),
    View(RootKind, u64),
}

/// What the host list holds in a root parameter, as far as it is known.
#[derive(Clone, Debug, Default, PartialEq)]
enum Held {
    #[default]
    Unknown,
    Inline([u32; 16], u8),
    Constants(Vec<u32>),
    View(RootKind, u64),
}

/// What the host list holds in each root parameter of one of our root
/// signatures (graphics or compute), as [`State::bind`] set them: a draw
/// sets them all, and the next draw mostly the same values again (in
/// D3D12 a root argument stays set until the list sets that parameter or
/// another root signature). Forgotten whenever `bind` sets the root
/// signature: every other user of the list that sets one of its own, or
/// heaps, says so by forgetting the root signature the list has
/// (`host_roots`), and `bind` sets ours again; and by a parameter set
/// beside `bind` ([`State::dispatch`]'s count of threads), a new host list
/// ([`State::replay`]) and the title's reset of its list (a new `State`).
#[derive(Default)]
struct HostArgs(Vec<Held>);

impl HostArgs {
    /// Whether `param` holds `arg` already and the memos are on: then it
    /// need not be set. Else it is taken to hold `arg` from here on (the
    /// caller sets it).
    fn holds(&mut self, param: u32, arg: HostArg) -> bool {
        let at = param as usize;
        if self.0.len() <= at {
            self.0.resize_with(at + 1, Held::default);
        }
        let held = &mut self.0[at];
        let same = match (&*held, arg) {
            (Held::Inline(buf, n), HostArg::Constants(v)) => &buf[..usize::from(*n)] == v,
            (Held::Constants(c), HostArg::Constants(v)) => c[..] == *v,
            (Held::View(kind, gpu), HostArg::View(k, g)) => (*kind, *gpu) == (k, g),
            _ => false,
        };
        if same && memo_on() {
            memo_count(Memo::RootArg, true);
            return true;
        }
        match (held, arg) {
            (Held::Inline(buf, n), HostArg::Constants(v)) if v.len() <= 16 => {
                buf[..v.len()].copy_from_slice(v);
                *n = v.len() as u8;
            }
            (held, HostArg::Constants(v)) if v.len() <= 16 => {
                let mut buf = [0u32; 16];
                buf[..v.len()].copy_from_slice(v);
                *held = Held::Inline(buf, v.len() as u8);
            }
            (Held::Constants(c), HostArg::Constants(v)) => {
                c.clear();
                c.extend_from_slice(v);
            }
            (held, HostArg::Constants(v)) => *held = Held::Constants(v.to_vec()),
            (held, HostArg::View(kind, gpu)) => *held = Held::View(kind, gpu),
        }
        memo_count(Memo::RootArg, false);
        false
    }

    /// `param` was set beside [`HostArgs::holds`].
    fn forget(&mut self, param: u32) {
        if let Some(held) = self.0.get_mut(param as usize) {
            *held = Held::Unknown;
        }
    }

    fn clear(&mut self) {
        self.0.clear();
    }
}

/// The memos of [`memo_on`], for their counts.
#[derive(Clone, Copy)]
enum Memo {
    Entry,
    Vertex,
    Index,
    RootView,
    RootArg,
}

const MEMOS: usize = 5;

/// Per memo, since the last frame line: work found done already, and work
/// done.
static MEMO_COUNTS: [[AtomicU64; 2]; MEMOS] = [const { [const { AtomicU64::new(0) }; 2] }; MEMOS];

thread_local! {
    /// [`MEMO_COUNTS`] of this thread not added yet, and their sum: added
    /// now and then, not by every draw of twelve threads at once.
    /// (Counts of their own: the whole array taken out and put back was 1 %
    /// of the translating threads' time in a profile while driving.)
    static MEMO_HERE: [std::cell::Cell<u32>; 2 * MEMOS + 1] = const { [const { std::cell::Cell::new(0) }; 2 * MEMOS + 1] };
}

fn memo_count(memo: Memo, hit: bool) {
    MEMO_HERE.with(|here| {
        let one = &here[memo as usize * 2 + usize::from(!hit)];
        one.set(one.get() + 1);
        let all = &here[2 * MEMOS];
        all.set(all.get() + 1);
        if all.get() >= 4096 {
            for (i, n) in here[..2 * MEMOS].iter().enumerate() {
                MEMO_COUNTS[i / 2][i % 2].fetch_add(u64::from(n.take()), Ordering::Relaxed);
            }
            all.set(0);
        }
    });
}

/// For the frame line of the translating threads (`crate::list::thin`): per
/// frame, of each memo, the work found done already and all asked for.
pub(crate) fn memo_line(frames: f64) -> String {
    let names = ["table entries", "vertex buffers", "index buffers", "root views", "root arguments"];
    let parts: Vec<String> = names
        .iter()
        .zip(&MEMO_COUNTS)
        .map(|(name, [hits, misses])| {
            let (hits, misses) = (hits.swap(0, Ordering::Relaxed) as f64, misses.swap(0, Ordering::Relaxed) as f64);
            format!("{name} {:.0} of {:.0}", hits / frames, (hits + misses) / frames)
        })
        .collect();
    let tables = TABLE_COUNTS.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    format!(
        "{}{}; tables made afresh {:.0}, found made in their list {:.0}, title slots copied from the mirror cache {:.0} (VICTORY_MIRROR_CACHE), with constant buffers kept direct at the title's slots {:.0} ({}) (list views full {}; lists holding what they show, VICTORY_LIST_HOLDS: {}; their slots made null and let go in {:.2} ms)",
        parts.join(", "),
        if memo_on() { "" } else { " (off: all done again)" },
        tables[0] as f64 / frames,
        tables[1] as f64 / frames,
        crate::descriptor::host::mirror_hits() as f64 / frames,
        tables[3] as f64 / frames,
        if crate::port_cbv::tables_on() {
            "renderer port 5"
        } else if cbv_direct() {
            "in place on 256 bytes, VICTORY_CBV_DIRECT"
        } else {
            "off"
        },
        crate::descriptor::host::views_full(),
        if crate::descriptor::host::list_holds() { "on" } else { "off" },
        LET_GO_MICROS.swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames
    )
}

/// A hash of records' words: 64 bits, two multiplications a record. (The
/// standard library's took 3 % of the recording threads' time.)
#[derive(Default)]
struct RecordHash(u64);

impl RecordHash {
    fn add(&mut self, [a, b, c]: [u32; 3]) {
        let fold = |x: u64, y: u64| {
            let p = u128::from(x) * u128::from(y);
            p as u64 ^ (p >> 64) as u64
        };
        let words = u64::from(a) << 32 | u64::from(b);
        let first = fold(self.0 ^ words ^ 0x2d35_8dcc_aa6c_78a5, 0x8bb8_4b93_962e_acc9 ^ u64::from(c));
        self.0 = fold(first ^ 0x4b33_a62e_d433_d4a3, 0x4d5a_2da5_1de1_aa47 ^ self.0.rotate_left(23)) ^ first;
    }
}

/// The key of the table of `n` slots at `table` ([`State::tables`]): its
/// address, its slot count and a hash of the records `read` finds in its
/// slots.
fn table_key(table: u64, n: u32, read: impl Fn(u64) -> [u32; 3]) -> (u64, u32, u64) {
    let mut whole = RecordHash::default();
    for k in 0..n {
        whole.add(read(table + u64::from(k) * 32));
    }
    (table, n, whole.0)
}

/// Makes dynamic slot `index` of `host` (behind the title's `heap`) the
/// constant buffer of `size` bytes at `address`, for this draw: title memory
/// in place where renderer port 5 reads it there, else its bytes copied at
/// submission ([`State::tables`]).
fn fresh_constant(
    list: &HostList,
    heap: &crate::descriptor::Heap,
    host: &crate::descriptor::host::HostHeap,
    index: u32,
    address: u64,
    size: u32,
    held: Option<&mut crate::descriptor::host::Held>,
) {
    // Renderer port 5: title memory in place is the card's to read where it
    // is; nothing is copied.
    if crate::port_cbv::in_place_on() {
        // (The copy lent, `crate::shadow::find_with`.)
        let made = crate::shadow::find_with(address, u64::from(size), |shadow| {
            shadow.in_place().then(|| host.constant_raw_at(index, &shadow.buffer, shadow.gpu(address), size))
        });
        match made.flatten() {
            Some(true) => {
                crate::port_cbv::in_place(size);
                return;
            }
            Some(false) => crate::port_cbv::copied(false),
            None => crate::port_cbv::copied(true),
        }
    }
    let Some((buffer, gpu, to)) = list.scratch_held(u64::from(size)) else {
        host.make_null(index);
        return;
    };
    let slot = (std::ptr::from_ref(heap) as usize, index);
    list.defer_constants(to, address as *const u8, size as usize, slot);
    host.constant_at(index, &buffer, gpu, size, held);
}

/// What the draw reads of slot `k` of a table made in dynamic slots, whose
/// record `words` names a view this list keeps (`listed`,
/// [`crate::descriptor::host::HostHeap::make_listed`]), brought up to date,
/// and nothing more if nothing changed in the list since; and the title's
/// slot of it a table's (`title_first`: the title's first slot of the table).
#[allow(clippy::too_many_arguments)]
fn listed_ready(
    list: &HostList,
    host: &crate::descriptor::host::HostHeap,
    group: &TableGroup,
    selected: &[u32],
    title_first: Option<u32>,
    table: u64,
    recording: u64,
    k: u32,
    words: [u32; 3],
    mut listed: crate::descriptor::host::Listed,
) {
    let kind = group
        .entry(k)
        .map(|u| u.kind)
        .or_else(|| selected.binary_search(&k).ok().and(listed.kind));
    let was = (listed.ready, listed.tabled);
    if let Some(kind) = kind {
        let tested = TESTED_DEPTH.get();
        let listed_epoch = if listed.texture { list.epoch() } else { list.buffer_epoch() };
        if kind == ResourceType::Srv && listed.ready.0 == listed_epoch && listed.ready.1 == tested.0 {
            if listed.ready.2 {
                TESTED_DEPTH.set((tested.0, true));
            }
        } else if let Some(view) = crate::descriptor::host::listed_view(recording, words) {
            TESTED_DEPTH.set((tested.0, false));
            let tex_epoch = readable(list, kind, &view);
            let depth = TESTED_DEPTH.get().1;
            TESTED_DEPTH.set((tested.0, tested.1 || depth));
            if kind == ResourceType::Srv {
                let epoch = if listed.texture || tex_epoch { list.epoch() } else { list.buffer_epoch() };
                listed.ready = (epoch, tested.0, depth);
            }
        }
    }
    if let Some(title) = title_first
        && listed.texture
        && listed.tabled != Some((title + k, kind.is_some()))
    {
        listed.tabled = Some((title + k, kind.is_some()));
        host.texture_slot_tabled(title + k, kind.is_some());
        if kind.is_some() {
            host.mirror_after(list, title + k, table + u64::from(k) * 32);
        }
    }
    if was != (listed.ready, listed.tabled) {
        crate::descriptor::host::note_listed(recording, words, listed);
    }
}

fn readable(list: &HostList, kind: ResourceType, view: &View) -> bool {
    const UNORDERED_ACCESS: u32 = 0x8;
    let placed = crate::descriptor::host::placed_texture(view);
    let view = placed.as_ref().unwrap_or(view);
    // Buffer views read title memory: their range is copied at submission;
    // what shaders write through unordered access goes back to it after.
    // (The copy lent where this thread holds it: a new reference to the same
    // few copies from every translating thread was one shared count.)
    let _ = crate::descriptor::host::buffer_copy_with(view, |shadow, address, len| {
        shadow.refresh(list, address, len);
        if kind == ResourceType::Uav {
            // A shader that cannot store to buffers leaves the range as
            // the title has it: nothing to find afterwards.
            if STORES.get() || !write_skip() {
                #[cfg(feature = "diagnostics")]
                crate::host::wide_write(address, len, 0);
                shadow.shader_writes(list, address, len);
            } else {
                #[cfg(feature = "diagnostics")]
                {
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOut, 1);
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOutBytes, len);
                }
            }
        }
    });
    match (view, kind) {
        (View::Shader(resource, _), ResourceType::Srv) => {
            // A view the title placed, in another format, in the memory of
            // a texture the host writes: either cast directly on the source
            // texture (zero-copy via RelaxedFormatCasting), or copied on the
            // host (title memory does not have what shaders wrote).
            let direct = crate::resource::direct_alias_of(*resource as This);
            let aliased = direct.is_some()
                || crate::resource::alias_of(*resource as This)
                    .is_some_and(|source| crate::texture::alias(list, *resource as This, source));
            let tracked = direct.unwrap_or(*resource as This);
            // (Its flags looked at under the resource's lock, without a new
            // reference to the copy.)
            if !aliased && crate::resource::host_copy_with(*resource as This, |t| t.flags() & 0x7 == 0) == Some(true) {
                // (A texture the title writes: no target, depth or unordered
                // access, `crate::texture::title_written`.)
                // Of a texture the title placed, the levels the view shows.
                let first = match (&placed, view) {
                    (Some(_), View::Shader(_, Some(desc))) => crate::resource::first_mip(desc),
                    _ => 0,
                };
                crate::texture::upload_from(list, *resource as This, first);
            }
            // A depth texture shaders also write: what they wrote, first.
            list.twin_use(tracked, false, false);
            // The depth target the draw only tests is read in both ways at
            // once: both read states, which its preparation asks for too.
            let (tested, _) = TESTED_DEPTH.get();
            let state = if tested != 0 && tested == *resource {
                TESTED_DEPTH.set((tested, true));
                DEPTH_READ | SHADER_RESOURCE
            } else {
                SHADER_RESOURCE
            };
            crate::phone_screen::maybe_blit(list, tracked);
            crate::list::ensure_state(list, tracked, state);
            #[cfg(feature = "diagnostics")]
            if tracing::enabled!(tracing::Level::DEBUG)
                && let Some(t) = crate::resource::host_resource(*resource as This)
            {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                if d.Flags.0 & 7 == 0 {
                    tracing::debug!(
                        resource = format_args!("{resource:#x}"),
                        ?d,
                        "a shader reads a texture the title fills"
                    );
                }
            }
            true
        }
        (View::Unordered(resource, _, _), ResourceType::Uav) => {
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(*resource as This);
            // Some compute-written textures are also read by the title CPU.
            list.texture_written(*resource as This);
            // Unordered access to a depth texture is its colour twin's.
            if !list.twin_use(*resource as This, true, true) {
                crate::list::ensure_state(list, *resource as This, UNORDERED_ACCESS);
            }
            true
        }
        _ => false,
    }
}

/// The pixel shaders whose draws get their slots listed
/// ([`State::slots_text`]): `VICTORY_LIST_SLOTS`, hash prefixes separated
/// by commas. None by default.
#[cfg(feature = "diagnostics")]
fn list_slots() -> &'static [String] {
    static LIST: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    LIST.get_or_init(|| {
        std::env::var("VICTORY_LIST_SLOTS")
            .unwrap_or_default()
            .split(',')
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect()
    })
}

/// A fingerprint of the 4 KiB of title memory at `at` (FNV-1a, 64 bits; of
/// 4 KiB of zeros it is always the same value, which `slots.py` knows), or
/// "unreadable".
#[cfg(feature = "diagnostics")]
fn print_4k(at: u64) -> String {
    let mut bytes = [0u8; 4096];
    if at == 0 || !crate::host::read_into(at as *const u8, &mut bytes) {
        return "unreadable".into();
    }
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for b in bytes {
        hash = (hash ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

/// The `bytes` of title memory at `at`: how many are mapped, and the
/// fingerprints of the first and the last 4 KiB (a texture's smallest
/// levels lie first, its largest last).
#[cfg(feature = "diagnostics")]
fn memory_state(at: u64, bytes: u64) -> String {
    let mapped = crate::texture::mapped_bytes(at as *const u8, bytes as usize);
    let last = at + bytes.saturating_sub(4096);
    format!("memory={at:#x} mapped={mapped}/{bytes} first4k={} last4k={}", print_4k(at), print_4k(last))
}

/// Title texture `this` for the frame listing: its size, whether it has a
/// host copy (not made here), its staging buffer's state, whether the host
/// copied into it, and its memory ([`memory_state`]).
#[cfg(feature = "diagnostics")]
fn texture_state(this: This) -> String {
    let Some((at, desc)) = crate::resource::texture_memory(this) else {
        return "not a texture".into();
    };
    // SAFETY: 56 bytes in the description's layout.
    let words = unsafe { std::ptr::from_ref(&desc).cast::<[u32; 14]>().read_unaligned() };
    let bytes = crate::resource::placed_bytes(&words).unwrap_or(0);
    let staged = match crate::texture::staged_state(this) {
        Some((uploaded, dirty)) => format!("staged=yes uploaded={uploaded} dirty={dirty}"),
        None => "staged=no".into(),
    };
    format!(
        "{}x{} f{} levels={} host_copy={} {staged} host_written={} title_fills={} {}",
        u64::from(words[4]) | u64::from(words[5]) << 32,
        words[6],
        words[8],
        words[7] >> 16,
        crate::resource::host_made(this).is_some(),
        crate::texture::host_wrote(this as usize),
        crate::resource::title_fills(this),
        memory_state(at as u64, bytes)
    )
}

/// A view of the title's heap for the frame listing: a texture with its
/// state ([`texture_state`]; a placed one that has no resource yet with
/// its memory alone), anything else in a few words.
#[cfg(feature = "diagnostics")]
fn view_state(view: Option<&View>) -> String {
    match view {
        None => "no view".into(),
        Some(View::Placed(false, r, d)) if r[0] != 1 => {
            let address = u64::from(d[10]) | u64::from(d[11]) << 32;
            let state = match crate::resource::texture_at_made(address, r) {
                Some(this) => texture_state(this),
                None => format!(
                    "{}x{} f{} levels={} resource=none {}",
                    u64::from(r[4]) | u64::from(r[5]) << 32,
                    r[6],
                    r[8],
                    r[7] >> 16,
                    memory_state(address, crate::resource::placed_bytes(r).unwrap_or(0))
                ),
            };
            // (Last, so that readers of the older lines still find
            // theirs: the level the view starts at, and how many it shows.)
            format!("placed texture view_format={} {state} view_levels={}+{}", d[0], d[4], d[5] as i32)
        }
        Some(View::Shader(r, d)) if crate::resource::texture_memory(*r as This).is_some() => {
            format!(
                "texture object {r:#x} view_format={} {} view_levels={}",
                d.as_ref().map_or(0, |d| d[0]),
                texture_state(*r as This),
                d.as_ref().map_or("all".to_owned(), |d| format!("{}+{}", d[4], d[5] as i32))
            )
        }
        Some(v) => format!("{v:?}").chars().take(80).collect(),
    }
}

/// A view in a few words (diagnostics builds).
#[cfg(feature = "diagnostics")]
fn describe(view: Option<&View>) -> String {
    let texture = |r: This| {
        crate::resource::host_made(r).map(|t| {
            // SAFETY: a live resource.
            let d = unsafe { t.GetDesc() };
            format!("{}x{} f{} flags {:#x} of {r:?}", d.Width, d.Height, d.Format.0, d.Flags.0)
        })
    };
    match view {
        None => "no view".into(),
        Some(v @ View::Shader(r, _)) => texture(*r as This)
            .unwrap_or_else(|| format!("buffer {:?}", crate::descriptor::host::buffer_range(v))),
        Some(v @ View::Unordered(r, ..)) => match texture(*r as This) {
            Some(t) => format!("uav texture {t}"),
            None => format!(
                "uav resource {r:#x} buffer {:?}",
                crate::descriptor::host::buffer_range(v)
            ),
        },
        Some(View::Placed(u, r, d)) => format!(
            "placed uav={u} dim {} {}x{} f{} layout {:#x} at {:#x}",
            r[0],
            u64::from(r[4]) | u64::from(r[5]) << 32,
            r[6],
            r[8],
            r[11],
            u64::from(d[10]) | u64::from(d[11]) << 32
        ),
        // The first four values, as a colour rectangle's constants are.
        Some(View::Constant(address, size))
            if *size >= 16 && crate::texture::committed(*address as *const u8, 16) =>
        {
            // SAFETY: 16 committed bytes of title memory.
            let v = unsafe { (*address as *const [f32; 4]).read_unaligned() };
            format!("Constant({address:#x}, {size}) {v:?}")
        }
        Some(v) => format!("{v:?}").chars().take(60).collect(),
    }
}

/// The console's own primitive topologies.
const TRIANGLE_FAN: u32 = 6;
const RECTANGLES: u32 = 17;
const LINE_LOOP: u32 = 18;
const QUADS: u32 = 19;
const QUAD_STRIP: u32 = 20;

/// Whether redundant host state-setting calls (targets, topology, viewports,
/// scissors, blend factor, stencil ref, depth bounds) are skipped when the
/// host list already holds the same state (`VICTORY_BIND_CACHE=0`: set every
/// time).
const fn bind_cache() -> bool {
    true
}

fn same_viewport(a: &D3D12_VIEWPORT, b: &D3D12_VIEWPORT) -> bool {
    a.TopLeftX.to_bits() == b.TopLeftX.to_bits()
        && a.TopLeftY.to_bits() == b.TopLeftY.to_bits()
        && a.Width.to_bits() == b.Width.to_bits()
        && a.Height.to_bits() == b.Height.to_bits()
        && a.MinDepth.to_bits() == b.MinDepth.to_bits()
        && a.MaxDepth.to_bits() == b.MaxDepth.to_bits()
}

fn same_viewports(a: &[D3D12_VIEWPORT], b: &[D3D12_VIEWPORT]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| same_viewport(x, y))
}

fn same_blend(a: Option<[f32; 4]>, b: Option<[f32; 4]>) -> bool {
    match (a, b) {
        (Some(x), Some(y)) => x.map(f32::to_bits) == y.map(f32::to_bits),
        (None, None) => true,
        _ => false,
    }
}

fn same_bounds(a: Option<[f32; 2]>, b: [f32; 2]) -> bool {
    a.is_some_and(|x| x.map(f32::to_bits) == b.map(f32::to_bits))
}

/// Fixed-function state, straight onto the host list.
pub(crate) fn viewports(list: &HostList, viewports: &[D3D12_VIEWPORT]) {
    // SAFETY: an open list.
    unsafe { list.list.quiet().RSSetViewports(viewports) };
}

pub(crate) fn scissors(list: &HostList, rects: &[RECT]) {
    // SAFETY: an open list.
    unsafe { list.list.quiet().RSSetScissorRects(rects) };
}

pub(crate) fn blend_factor(list: &HostList, factor: Option<&[f32; 4]>) {
    // SAFETY: an open list.
    unsafe { list.list.quiet().OMSetBlendFactor(factor) };
}

pub(crate) fn stencil_ref(list: &HostList, reference: u32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || format!("STENCIL REF {reference:#x}"));
    // SAFETY: an open list.
    unsafe { list.list.quiet().OMSetStencilRef(reference) };
}

pub(crate) fn depth_bounds(list: &HostList, min: f32, max: f32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || {
        format!("DEPTH BOUNDS {min}..{max}")
    });
    if crate::host::host().is_some_and(|h| h.depth_bounds())
        && let Some(l1) = list.list.list1_quiet()
    {
        // SAFETY: an open list on a device that supports depth bounds.
        unsafe { l1.OMSetDepthBounds(min, max) };
    }
}

/// The longest wait, in milliseconds, between two looks at a texture slot
/// whose memory is not there yet (`VICTORY_TEXTURE_LOOK_MS`; unset:
/// [`LOOK_CAP_MS`], or with `VICTORY_TEXTURE_LOOK_CAP=0` about four seconds
/// counted in passes, as before). The looks back off 1, 2, 4, ... frames up
/// to it. Measured (run light-22, `crate::texlate`): from the last look
/// that found a slot's memory away to its upload, half under 0.5 s but nine
/// in ten under 32 s: the memory had come long before.
fn look_ms() -> Option<u64> {
    static MS: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    let asked = *MS.get_or_init(|| {
        let ms = std::env::var("VICTORY_TEXTURE_LOOK_MS").ok()?.trim().parse::<u64>().ok().filter(|&ms| ms > 0)?;
        tracing::info!(ms, "texture slots waiting for their memory are looked at at least this often (VICTORY_TEXTURE_LOOK_MS)");
        Some(ms)
    });
    // (Asked each pass: an A/B run turns the switch on and off.)
    asked.or_else(|| {
        if !crate::toggled!("VICTORY_TEXTURE_LOOK_CAP") {
            return None;
        }
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::info!(
                ms = LOOK_CAP_MS,
                "texture slots waiting for their memory are looked at at least this often (VICTORY_TEXTURE_LOOK_CAP; 0: up to 256 frames apart, as before)"
            )
        });
        Some(LOOK_CAP_MS)
    })
}

/// [`look_ms`] by default (`VICTORY_TEXTURE_LOOK_CAP`, on unless 0).
/// "Four seconds counted in passes" was 256 frames: the pass runs several
/// times a frame, so the time since the last one is a few milliseconds.
/// That is 8.5 s at the world's 30 frames a second and 17-21 s at its 12-15
/// (play-20261127-013509: "the last look that found the memory away to the
/// upload" a mean of 2.6 s, nine in ten under 8 s; waited for memory, a
/// mean of 6.7 s, where DirectStorage's requests take 4 ms and their status
/// entries are written 5 ms after they are enqueued, stream-20261126-224848).
/// Most slots that waited are found by such a look, not woken by news of
/// their memory (31,000 slots made due by mapped ranges for 108,000 that
/// waited). A look at a slot whose memory is away is a lookup in the
/// runtime's record of its views and costs no bytes: the world's 10,000-15,000
/// such slots are some 1,000 looks a frame at 15 frames a second, where
/// the pass found 1,000-13,000 away every five seconds (and spent 1-3 ms
/// a frame on its uploads); "passed over unmapped" in the frame line counts
/// them.
const LOOK_CAP_MS: u64 = 1000;

/// The milliseconds of a frame lately (a mean over the last frames), from
/// the pass's frame number and clock.
fn frame_ms(frame: u64, now: u64) -> u64 {
    use std::sync::Mutex;
    static LAST: Mutex<(u64, u64, f64)> = Mutex::new((0, 0, 50.0));
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let (was_frame, was_ms, mean) = *last;
    if frame > was_frame {
        if was_frame != 0 {
            let each = now.saturating_sub(was_ms) as f64 / (frame - was_frame) as f64;
            last.2 = mean * 0.9 + each.clamp(1.0, 2000.0) * 0.1;
        }
        last.0 = frame;
        last.1 = now;
    }
    (last.2 as u64).max(1)
}

/// Per-frame texture staging byte budget scaled from the adapter's local VRAM
/// budget (`None` keeps the 192 MiB 12 GiB baseline).
fn staging_budget_per_frame(vram_budget: Option<u64>) -> u64 {
    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;
    match vram_budget {
        Some(budget) if budget <= 6 * GIB => 96 * MIB,
        Some(budget) if budget >= 20 * GIB => 384 * MIB,
        Some(budget) if budget > 12 * GIB => 256 * MIB,
        _ => 192 * MIB,
    }
}

#[cfg(test)]
mod tests {
    use super::staging_budget_per_frame;

    /// A table differing from another only in the slots the shader reads as
    /// constant buffers has another key and the same shape; one differing
    /// anywhere else another shape too. A plan's constant buffers are the
    /// descriptors first declared so.
    #[test]
    fn table_key_changes_with_any_slot_or_length() {
        use super::{ResourceType, RootType, TablePlan, UsedResource, table_key};
        let used = |kind, dword| UsedResource {
            kind,
            root: RootType::Table,
            table_offset_dwords: dword,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot: 3,
        };
        let plan = TablePlan::new(
            &[
                used(ResourceType::Srv, 0),
                used(ResourceType::Cbv, 16),
                used(ResourceType::Srv, 8),
                used(ResourceType::Srv, 24),
                used(ResourceType::Cbv, 24),
                used(ResourceType::Cbv, 40),
            ],
            &[],
        );
        assert_eq!(plan.groups[0].cbvs, [2, 5]);

        let table = 0x1000;
        let records = |changed: Option<(u32, u32)>| {
            move |at: u64| {
                let k = ((at - table) / 32) as u32;
                let word = match changed {
                    Some((slot, word)) if slot == k => word,
                    _ => 100 + k,
                };
                [crate::descriptor::VIEW_TAG, word, 1]
            }
        };
        let key = table_key(table, 6, records(None));
        for slot in 0..6 {
            assert_ne!(table_key(table, 6, records(Some((slot, 7)))), key);
        }
        assert_ne!(table_key(table, 7, records(None)), key);
    }

    #[test]
    fn staging_budget_scales_with_vram_budget() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        assert_eq!(staging_budget_per_frame(None), 192 * MIB);
        assert_eq!(staging_budget_per_frame(Some(4 * GIB)), 96 * MIB);
        assert_eq!(staging_budget_per_frame(Some(6 * GIB)), 96 * MIB);
        assert_eq!(staging_budget_per_frame(Some(8 * GIB)), 192 * MIB);
        assert_eq!(staging_budget_per_frame(Some(12 * GIB)), 192 * MIB);
        assert_eq!(staging_budget_per_frame(Some(13 * GIB)), 256 * MIB);
        assert_eq!(staging_budget_per_frame(Some(14 * GIB)), 256 * MIB);
        assert_eq!(staging_budget_per_frame(Some(16 * GIB)), 256 * MIB);
        assert_eq!(staging_budget_per_frame(Some(20 * GIB)), 384 * MIB);
        assert_eq!(staging_budget_per_frame(Some(24 * GIB)), 384 * MIB);
        assert_eq!(staging_budget_per_frame(Some(32 * GIB)), 384 * MIB);
    }
}

#[cfg(test)]
mod record_hash_tests {
    use super::{Few, RecordHash};

    #[test]
    fn a_few_things_are_kept_in_order_however_many() {
        for n in 0..10u32 {
            let mut few: Few<u32, 4> = Few::default();
            (0..n).for_each(|i| few.push(n - i));
            assert_eq!(few.to_vec(), (0..n).map(|i| n - i).collect::<Vec<_>>());
            few.sort_unstable();
            assert_eq!(few.to_vec(), (1..=n).collect::<Vec<_>>());
        }
    }

    #[test]
    fn records_that_differ_hash_apart() {
        let of = |records: &[[u32; 3]]| {
            let mut h = RecordHash::default();
            records.iter().for_each(|r| h.add(*r));
            h.0
        };
        let mut seen = std::collections::HashSet::new();
        // One record, one word or two of it different; runs of zeros; order.
        for a in 0..64u32 {
            for b in 0..64u32 {
                for c in [0, 1, 0x8000_0000, u32::MAX] {
                    assert!(seen.insert(of(&[[a, b, c]])));
                    assert!(seen.insert(of(&[[1, 2, 3], [a, b, c]])));
                    assert!(seen.insert(of(&[[a, b, c], [1, 2, 3], [0, 0, 0]])));
                }
            }
        }
        assert!(seen.insert(of(&[])));
        // (One record of zeros is among the above.)
        let zeros: Vec<u64> = (2..100).map(|n| of(&vec![[0; 3]; n])).collect();
        assert!(zeros.iter().all(|h| seen.insert(*h)));
    }
}

#[cfg(test)]
mod memo_tests {
    use super::{EntriesReady, HostArg, HostArgs, MEMO_COUNTS, Memo, MemoStamp, RootKind, memo_count, memo_on};
    use victory_shader::ResourceType;

    /// A root argument is set again only when it is another, or once what
    /// the host list holds there is no longer known.
    #[test]
    fn a_root_argument_is_set_again_only_when_it_changed() {
        // (`VICTORY_DRAW_MEMO=0` sets every one.)
        let on = memo_on();
        let mut args = HostArgs::default();
        assert!(!args.holds(3, HostArg::Constants(&[1, 2, 3])), "nothing known at first");
        assert_eq!(args.holds(3, HostArg::Constants(&[1, 2, 3])), on);
        assert!(!args.holds(3, HostArg::Constants(&[1, 2, 4])), "another value");
        assert!(!args.holds(3, HostArg::Constants(&[1, 2])), "fewer values");
        assert_eq!(args.holds(3, HostArg::Constants(&[1, 2])), on);
        // Parameters apart, and views by kind and address.
        assert!(!args.holds(0, HostArg::View(RootKind::Srv, 0x1000)));
        assert_eq!(args.holds(0, HostArg::View(RootKind::Srv, 0x1000)), on);
        assert!(!args.holds(0, HostArg::View(RootKind::Cbv, 0x1000)), "another kind");
        assert!(!args.holds(0, HostArg::View(RootKind::Cbv, 0x1100)), "another address");
        assert!(!args.holds(0, HostArg::Constants(&[0x1100])), "constants where a view was");
        assert_eq!(args.holds(3, HostArg::Constants(&[1, 2])), on, "left as it was");
        // Set beside it; a root signature set.
        args.forget(3);
        assert!(!args.holds(3, HostArg::Constants(&[1, 2])));
        args.forget(40);
        args.clear();
        assert!(!args.holds(0, HostArg::Constants(&[0x1100])));
        assert!(!args.holds(3, HostArg::Constants(&[1, 2])));
    }

    /// Table entries are told apart by every word of their record, the kind
    /// they are read as, whether the shader stores and the tested depth
    /// target; and kept no further than a bound.
    #[test]
    fn table_entries_are_kept_by_all_they_are_read_by() {
        let stamp = MemoStamp { epoch: 7, copies: 3, moment: 1 };
        let mut ready = EntriesReady::default();
        let key = ([5u32, 6, 7], ResourceType::Srv, true, 0usize);
        ready.note(key, (stamp, true, false, false));
        assert_eq!(ready.get(&key), Some(&(stamp, true, false, false)));
        for other in [
            ([6, 5, 7], ResourceType::Srv, true, 0),
            ([5, 6, 8], ResourceType::Srv, true, 0),
            ([5, 6, 7], ResourceType::Uav, true, 0),
            ([5, 6, 7], ResourceType::Srv, false, 0),
            ([5, 6, 7], ResourceType::Srv, true, 9),
        ] {
            assert_eq!(ready.get(&other), None, "{other:?}");
        }
        ready.remove(&key);
        assert_eq!(ready.get(&key), None);
        for rec in 0..EntriesReady::MOST as u32 {
            ready.note(([1, rec, 3], ResourceType::Srv, true, 0), (stamp, false, true, true));
        }
        assert_eq!(ready.0.len(), EntriesReady::MOST);
        // One known is noted again in place; a new one past the bound lets
        // the others go.
        ready.note(([1, 0, 3], ResourceType::Srv, true, 0), (stamp, true, true, true));
        assert_eq!(ready.0.len(), EntriesReady::MOST);
        ready.note(key, (stamp, false, true, true));
        assert_eq!(ready.0.len(), 1);
        assert_eq!(ready.get(&key), Some(&(stamp, false, true, true)));
    }

    /// Entries put in and taken out over and over never grow the map past
    /// the room it keeps from list to list.
    #[test]
    fn table_entries_coming_and_going_keep_the_room() {
        let stamp = MemoStamp { epoch: 1, copies: 0, moment: 0 };
        let mut ready = EntriesReady::default();
        let key = |n: u32| ([1, n, 3], ResourceType::Srv, false, 0);
        // Nearly full, then a new entry in and an old one out, over and
        // over: what is taken out leaves its place unusable until the map is
        // put in order.
        let full = EntriesReady::MOST as u32 - 1;
        for n in 0..400_000u32 {
            ready.note(key(n), (stamp, false, false, false));
            if n >= full {
                ready.remove(&key(n - full));
            }
            assert!(ready.0.capacity() <= EntriesReady::ROOM, "{} at {n}", ready.0.capacity());
        }
    }

    /// A list's map of table entries is kept when its list goes, empty, and
    /// the next list's first entry takes one kept. (None are kept on the
    /// streaming path of 11:55: `VICTORY_SOFT_PAGES=1` runs this.)
    #[test]
    fn maps_of_lists_gone_are_taken_by_the_next() {
        use std::sync::atomic::Ordering::Relaxed;
        if !super::rooms() {
            return;
        }
        let stamp = MemoStamp { epoch: 1, copies: 0, moment: 0 };
        let mut ready = EntriesReady::default();
        for n in 0..1000u32 {
            ready.note(([1, n, 3], ResourceType::Srv, false, 0), (stamp, false, false, false));
        }
        let kept = super::ROOM_COUNTS[1].load(Relaxed);
        drop(ready);
        assert!(super::ROOM_COUNTS[1].load(Relaxed) > kept || super::ROOMS.lock().unwrap().len() >= super::ROOMS_MOST);
        let taken = super::ROOM_COUNTS[0].load(Relaxed);
        let mut next = EntriesReady::default();
        next.note(([1, 0, 3], ResourceType::Srv, false, 0), (stamp, false, false, false));
        assert_eq!(next.0.len(), 1, "taken empty");
        assert!(super::ROOM_COUNTS[0].load(Relaxed) > taken || next.0.capacity() > 0);
    }

    /// A thread's counts reach the frame line once there are enough of them.
    #[test]
    fn counts_are_added_now_and_then() {
        use std::sync::atomic::Ordering::Relaxed;
        let before = MEMO_COUNTS[Memo::Index as usize][1].load(Relaxed);
        std::thread::spawn(|| (0..4096).for_each(|_| memo_count(Memo::Index, false))).join().expect("counted");
        // (Other tests count too, and the frame line takes them.)
        let after = MEMO_COUNTS[Memo::Index as usize][1].load(Relaxed);
        assert!(after >= before + 4096, "{before} {after}");
    }

    /// Fixed-function state comparisons are bit-exact (distinguishing -0.0 and
    /// NaN patterns) and `Few` compares inline and spilled storage alike.
    #[test]
    fn fixed_state_comparisons_are_bit_exact() {
        use super::{D3D12_VIEWPORT, Few, same_blend, same_bounds, same_viewports};
        let vp = |x: f32| D3D12_VIEWPORT {
            TopLeftX: x,
            TopLeftY: 0.0,
            Width: 1920.0,
            Height: 1080.0,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        };
        assert!(same_viewports(&[vp(0.0)], &[vp(0.0)]));
        assert!(!same_viewports(&[vp(0.0)], &[vp(-0.0)]));
        assert!(!same_viewports(&[vp(0.0)], &[vp(1.0)]));
        assert!(same_blend(Some([1.0, 0.0, 0.5, 1.0]), Some([1.0, 0.0, 0.5, 1.0])));
        assert!(!same_blend(Some([0.0; 4]), Some([-0.0, 0.0, 0.0, 0.0])));
        assert!(!same_blend(Some([0.0; 4]), None));
        assert!(same_blend(None, None));
        assert!(same_bounds(Some([0.0, 1.0]), [0.0, 1.0]));
        assert!(!same_bounds(Some([0.0, 1.0]), [-0.0, 1.0]));
        assert!(!same_bounds(None, [0.0, 1.0]));

        let mut a = Few::<u32, 2>::default();
        let mut b = Few::<u32, 2>::default();
        assert_eq!(a, b);
        for v in [10, 20, 30] {
            a.push(v);
            b.push(v);
        }
        assert_eq!(a, b);
        b.push(40);
        assert_ne!(a, b);
    }

    /// `host_signature` returns the same cached static signature across threads.
    #[test]
    fn host_signature_is_cached_across_threads() {
        use super::host_signature;
        let Some(first) = host_signature(2, 12) else {
            return;
        };
        let second = host_signature(2, 12).expect("cached locally");
        assert!(std::ptr::eq(first, second));
        let other = std::thread::spawn(|| host_signature(2, 12).map(|s| s as *const _ as usize))
            .join()
            .expect("thread");
        assert_eq!(other, Some(first as *const _ as usize));
    }
}

/// Whether tables whose constant buffers are all in place on 256 bytes keep
/// the title's slots without port 5 ([`State::constants_direct`],
/// `VICTORY_CBV_DIRECT`).
fn cbv_direct() -> bool {
    crate::toggled!("VICTORY_CBV_DIRECT")
}

#[cfg(test)]
mod sample_mask_tests {
    use super::*;

    /// `OMSetSampleMaskX`: the pixels of each quad the title's mask keeps reach the masked pixel
    /// shader's dword (`USER_PIXEL_MASK`) by their sample 0 bits; a mask that keeps every pixel's
    /// sample 0, and a list's reset, keep all four (draws then take the title's pipeline).
    #[test]
    fn the_sample_mask_reaches_the_masked_pixel_shader() {
        let word = |s: &State| s.host_word(false, victory_shader::emit::USER_PIXEL_MASK, 0, 0, None);
        let mut s = State::default();
        assert_eq!((s.pixel_mask, word(&s)), (None, 0xf));
        // The fade's complementary pairs.
        s.set_sample_mask(0x0000_ffff_ffff_0000);
        assert_eq!((s.pixel_mask, word(&s)), (Some(0b0110), 0b0110));
        s.set_sample_mask(0xffff_0000_0000_ffff);
        assert_eq!((s.pixel_mask, word(&s)), (Some(0b1001), 0b1001));
        s.set_sample_mask(0x0000_0000_0000_ffff);
        assert_eq!(word(&s), 0b0001);
        s.set_sample_mask(0);
        assert_eq!((s.pixel_mask, word(&s)), (Some(0), 0));
        // Every pixel's sample 0: no mask for the host.
        s.set_sample_mask(0x0001_0001_0001_0001);
        assert_eq!((s.pixel_mask, word(&s)), (None, 0xf));
        s.set_sample_mask(0x0000_ffff_ffff_0000);
        s.set_sample_mask(u64::MAX);
        assert_eq!((s.pixel_mask, word(&s)), (None, 0xf));
        s.set_sample_mask(0x0000_ffff_ffff_0000);
        s.reset(std::ptr::null());
        assert_eq!((s.pixel_mask, word(&s)), (None, 0xf));
    }
}

/// What the title set in a list, followed from its words without
/// translating them (`VICTORY_THIN_SPLIT_CHECK`, stage 1 of splitting a list
/// across translating threads: a part begun on another thread would start
/// from this). [`TitleShadow`] keeps what [`State`] keeps of the title's
/// calls, by the same rules; [`State::title_digest`] and
/// [`TitleShadow::digest`] say it in the same 8 hashes: pipeline and sample
/// mask, heaps, graphics roots, compute roots, vertex and index buffers,
/// targets, viewports and scissors, the rest (blend, stencil, depth bounds,
/// topology).
pub(crate) mod checkpoint {
    use super::*;

    pub(crate) const PARTS: usize = 8;
    pub(crate) const NAMES: [&str; PARTS] =
        ["pipeline", "heaps", "graphics roots", "compute roots", "vertex/index buffers", "targets", "viewports/scissors", "blend/stencil/bounds/topology"];

    #[derive(Clone, Default)]
    pub(crate) struct TitleShadow {
        pipeline: usize,
        pixel_mask: Option<u32>,
        sample_mask: Option<u64>,
        heaps: [usize; 2],
        roots: [Vec<Root>; 2],
        vertex: [VertexView; 32],
        index: IndexView,
        /// The targets' records (none: no view), the depth's; whether set.
        targets: Vec<Option<Vec<u8>>>,
        depth: Option<Vec<u8>>,
        targets_set: bool,
        topology: u32,
        topology_set: bool,
        viewports: Vec<D3D12_VIEWPORT>,
        scissors: Vec<RECT>,
        blend: Option<[f32; 4]>,
        stencil: Option<u32>,
        depth_bounds: Option<[f32; 2]>,
    }

    struct Fnv(u64);
    impl Fnv {
        fn new() -> Self {
            Fnv(0xcbf2_9ce4_8422_2325)
        }
        fn bytes(&mut self, b: &[u8]) {
            for &x in b {
                self.0 = (self.0 ^ u64::from(x)).wrapping_mul(0x100_0000_01b3);
            }
        }
        fn u64(&mut self, v: u64) {
            self.bytes(&v.to_le_bytes());
        }
        fn pod<T: Copy>(&mut self, v: &[T]) {
            // SAFETY: plain data, read as bytes.
            self.bytes(unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) });
        }
    }

    fn roots_hash(roots: &[Root]) -> u64 {
        let mut h = Fnv::new();
        // (Trailing unset roots say nothing.)
        let used = roots.iter().rposition(|r| !matches!(r, Root::None)).map_or(0, |i| i + 1);
        for r in &roots[..used] {
            match r {
                Root::None => h.u64(0),
                Root::Table(t) => {
                    h.u64(1);
                    h.u64(*t);
                }
                Root::Constants(c) => {
                    h.u64(2);
                    h.pod(c);
                }
                Root::View(a) => {
                    h.u64(3);
                    h.u64(*a);
                }
            }
        }
        h.0
    }

    #[allow(clippy::too_many_arguments)]
    fn digest_of(
        pipeline: usize,
        pixel_mask: Option<u32>,
        heaps: [usize; 2],
        roots: [&[Root]; 2],
        vertex: &[VertexView; 32],
        index: &IndexView,
        targets: &mut dyn Iterator<Item = Option<&[u8]>>,
        depth: Option<&[u8]>,
        targets_set: bool,
        viewports: &[D3D12_VIEWPORT],
        scissors: &[RECT],
        rest: (Option<[f32; 4]>, Option<u32>, Option<[f32; 2]>, u32, bool),
    ) -> [u64; PARTS] {
        let mut out = [0u64; PARTS];
        let mut h = Fnv::new();
        h.u64(pipeline as u64);
        h.u64(pixel_mask.map_or(u64::MAX, u64::from));
        out[0] = h.0;
        let mut h = Fnv::new();
        h.pod(&heaps);
        out[1] = h.0;
        out[2] = roots_hash(roots[0]);
        out[3] = roots_hash(roots[1]);
        let mut h = Fnv::new();
        h.pod(&vertex[..]);
        h.pod(std::slice::from_ref(index));
        out[4] = h.0;
        let mut h = Fnv::new();
        h.u64(u64::from(targets_set));
        for t in targets {
            match t {
                Some(b) => h.bytes(b),
                None => h.u64(0),
            }
        }
        h.u64(7);
        if let Some(d) = depth {
            h.bytes(d);
        }
        out[5] = h.0;
        let mut h = Fnv::new();
        h.pod(viewports);
        h.u64(9);
        h.pod(scissors);
        out[6] = h.0;
        let mut h = Fnv::new();
        let (blend, stencil, bounds, topology, topology_set) = rest;
        h.pod(&[blend.unwrap_or([f32::NAN; 4])]);
        h.u64(u64::from(blend.is_some()));
        h.u64(stencil.map_or(u64::MAX, u64::from));
        h.pod(&[bounds.unwrap_or([f32::NAN; 2])]);
        h.u64(u64::from(bounds.is_some()));
        h.u64(if topology_set { u64::from(topology) } else { u64::MAX });
        out[7] = h.0;
        out
    }

    /// The record of a render target or depth view behind `handle`.
    fn record_bytes(handle: u64) -> Option<Vec<u8>> {
        (handle != 0).then(|| {
            let n = size_of::<crate::descriptor::RtvRecord>();
            // SAFETY: a record in a list's words, as `State::set_targets` reads it.
            unsafe { std::slice::from_raw_parts(handle as *const u8, n) }.to_vec()
        })
    }

    impl TitleShadow {
        pub(crate) fn reset(&mut self, pipeline: u64) {
            *self = TitleShadow::default();
            self.pipeline = pipeline as usize;
        }
        pub(crate) fn set_pipeline(&mut self, pipeline: u64) {
            self.pipeline = pipeline as usize;
        }
        pub(crate) fn set_sample_mask(&mut self, mask: u64) {
            self.pixel_mask = victory_shader::emit::quad_pixels(mask);
            self.sample_mask = Some(mask);
        }

        /// Sets `state`, just reset with host list `list`, to what the title
        /// set (`VICTORY_THIN_SPLIT`). The targets' records are put in
        /// `records`, which the state's handles point into: kept by the
        /// caller until the list is translated. Whether the state then says
        /// what this says ([`State::title_digest`]).
        pub(crate) fn apply(&self, list: &HostList, state: &mut State, records: &mut Box<[u64]>) -> bool {
            state.set_pipeline(self.pipeline as This);
            if let Some(mask) = self.sample_mask {
                state.set_sample_mask(mask);
            }
            let heaps: Vec<This> = self.heaps.iter().filter(|&&h| h != 0).map(|&h| h as This).collect();
            state.set_heaps(&heaps);
            for (compute, roots) in [(false, &self.roots[0]), (true, &self.roots[1])] {
                for (slot, root) in roots.iter().enumerate() {
                    let slot = slot as u32;
                    match root {
                        Root::None => {}
                        Root::Table(h) => state.set_table(compute, slot, *h),
                        Root::View(a) => state.set_view(compute, slot, *a),
                        Root::Constants(c) => state.set_constants(compute, slot, c, 0),
                    }
                }
            }
            state.set_vertex_buffers(0, &self.vertex);
            state.set_index_buffer(Some(&self.index));
            if self.topology_set {
                state.set_topology(list, self.topology);
            }
            if self.targets_set {
                let words = size_of::<crate::descriptor::RtvRecord>().div_ceil(8);
                let all: Vec<&Vec<u8>> = self.targets.iter().flatten().chain(self.depth.as_ref()).collect();
                let mut buffer = vec![0u64; all.len() * words].into_boxed_slice();
                for (k, bytes) in all.iter().enumerate() {
                    // SAFETY: room for the record's bytes in its words.
                    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), buffer[k * words..].as_mut_ptr().cast::<u8>(), bytes.len()) };
                }
                let mut k = 0;
                let mut handles = Vec::with_capacity(self.targets.len());
                for t in &self.targets {
                    handles.push(match t {
                        Some(_) => {
                            k += 1;
                            buffer[(k - 1) * words..].as_ptr() as u64
                        }
                        None => 0,
                    });
                }
                let depth = if self.depth.is_some() { buffer[k * words..].as_ptr() as u64 } else { 0 };
                state.set_targets(list, &handles, depth);
                *records = buffer;
            }
            if !self.viewports.is_empty() {
                state.set_viewports(list, &self.viewports);
            }
            if !self.scissors.is_empty() {
                state.set_scissors(list, &self.scissors);
            }
            if let Some(b) = self.blend {
                state.set_blend_factor(list, Some(&b));
            }
            if let Some(s) = self.stencil {
                state.set_stencil_ref(list, s);
            }
            if let Some([min, max]) = self.depth_bounds {
                state.set_depth_bounds(list, min, max);
            }
            state.title_digest() == self.digest()
        }
        pub(crate) fn set_heaps(&mut self, heaps: &[u64]) {
            self.heaps = [0; 2];
            for &h in heaps {
                if h != 0 {
                    let samplers = crate::descriptor::heap(h as This).samplers();
                    self.heaps[usize::from(samplers)] = h as usize;
                }
            }
        }
        pub(crate) fn set_table(&mut self, compute: bool, slot: u32, handle: u64) {
            set(&mut self.roots[usize::from(compute)], slot, Root::Table(handle));
        }
        pub(crate) fn set_view(&mut self, compute: bool, slot: u32, address: u64) {
            set(&mut self.roots[usize::from(compute)], slot, Root::View(address));
        }
        pub(crate) fn set_constants(&mut self, compute: bool, slot: u32, values: &[u32], offset: u32) {
            let roots = &mut self.roots[usize::from(compute)];
            let s = slot as usize;
            if !matches!(roots.get(s), Some(Root::Constants(_))) {
                set(roots, slot, Root::Constants(Vec::new()));
            }
            if let Root::Constants(c) = &mut roots[s] {
                let end = offset as usize + values.len();
                if c.len() < end {
                    c.resize(end, 0);
                }
                c[offset as usize..end].copy_from_slice(values);
            }
        }
        pub(crate) fn set_vertex_buffers(&mut self, start: u32, views: Option<&[VertexView]>, count: u32) {
            match views {
                Some(views) => {
                    for (i, v) in views.iter().enumerate() {
                        if let Some(slot) = self.vertex.get_mut(start as usize + i) {
                            *slot = *v;
                        }
                    }
                }
                None => {
                    for slot in self.vertex.iter_mut().skip(start as usize).take(count as usize) {
                        *slot = VertexView::default();
                    }
                }
            }
        }
        pub(crate) fn set_index_buffer(&mut self, view: Option<&IndexView>) {
            self.index = view.copied().unwrap_or_default();
        }
        pub(crate) fn set_targets(&mut self, handles: &[u64], depth: u64) {
            if crate::host::host().is_none() {
                return;
            }
            self.targets = handles.iter().map(|&h| record_bytes(h)).collect();
            self.depth = record_bytes(depth);
            self.targets_set = true;
        }
        pub(crate) fn set_topology(&mut self, topology: u32) {
            self.topology = topology;
            self.topology_set = true;
        }
        pub(crate) fn set_viewports(&mut self, viewports: &[D3D12_VIEWPORT]) {
            self.viewports.clear();
            self.viewports.extend_from_slice(viewports);
        }
        pub(crate) fn set_scissors(&mut self, rects: &[RECT]) {
            self.scissors.clear();
            self.scissors.extend_from_slice(rects);
        }
        pub(crate) fn set_blend_factor(&mut self, factor: Option<&[f32; 4]>) {
            self.blend = factor.copied();
        }
        pub(crate) fn set_stencil_ref(&mut self, reference: u32) {
            self.stencil = Some(reference);
        }
        pub(crate) fn set_depth_bounds(&mut self, min: f32, max: f32) {
            self.depth_bounds = Some([min, max]);
        }

        pub(crate) fn digest(&self) -> [u64; PARTS] {
            digest_of(
                self.pipeline,
                self.pixel_mask,
                self.heaps,
                [&self.roots[0], &self.roots[1]],
                &self.vertex,
                &self.index,
                &mut self.targets.iter().map(|t| t.as_deref()),
                self.depth.as_deref(),
                self.targets_set,
                &self.viewports,
                &self.scissors,
                (self.blend, self.stencil, self.depth_bounds, self.topology, self.topology_set),
            )
        }
    }

    impl State {
        /// What the title set, as [`TitleShadow::digest`] says it.
        pub(crate) fn title_digest(&self) -> [u64; PARTS] {
            let targets: Vec<Option<Vec<u8>>> = self.target_handles.iter().map(|&h| record_bytes(h)).collect();
            digest_of(
                self.pipeline,
                self.pixel_mask,
                self.heaps,
                [&self.graphics, &self.compute],
                &self.vertex,
                &self.index,
                &mut targets.iter().map(|t| t.as_deref()),
                record_bytes(self.depth_handle).as_deref(),
                self.targets_set,
                &self.viewports,
                &self.scissors,
                (self.blend, self.stencil, self.depth_bounds, self.topology, self.topology_set),
            )
        }
    }

    /// Since the last line: pieces checked, found the same, not checked (the
    /// following threads behind), and by part found different.
    pub(crate) static COUNTS: [AtomicU64; 3 + PARTS] = [const { AtomicU64::new(0) }; 3 + PARTS];

    pub(crate) fn compared(shadow: [u64; PARTS], state: [u64; PARTS]) {
        COUNTS[0].fetch_add(1, Ordering::Relaxed);
        if shadow == state {
            COUNTS[1].fetch_add(1, Ordering::Relaxed);
            return;
        }
        for (k, (a, b)) in shadow.iter().zip(&state).enumerate() {
            if a != b {
                COUNTS[3 + k].fetch_add(1, Ordering::Relaxed);
            }
        }
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
            let parts: Vec<&str> = (0..PARTS).filter(|&k| shadow[k] != state[k]).map(|k| NAMES[k]).collect();
            tracing::info!(?parts, "split check: what the words say the title set differs from the translating thread's state (VICTORY_THIN_SPLIT_CHECK)");
        }
    }

    pub(crate) fn line(frames: f64) -> String {
        let v = COUNTS.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
        if !crate::live::THIN_SPLIT_CHECK.get() && v[0] == 0 {
            return String::from("off");
        }
        let diff: Vec<String> = (0..PARTS).filter(|&k| v[3 + k] > 0).map(|k| format!("{} {:.1}", NAMES[k], v[3 + k] as f64 / frames)).collect();
        format!(
            "pieces checked {:.1}, the same {:.1}, not checked (followed late or begun before the check) {:.1}, different in: {}",
            v[0] as f64 / frames,
            v[1] as f64 / frames,
            v[2] as f64 / frames,
            if diff.is_empty() { String::from("none") } else { diff.join(", ") },
        )
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// The title's calls, kept by the translating thread's state and by a
        /// state followed from the words, say the same; a call one of them
        /// missed is told apart, in its part.
        #[test]
        fn a_followed_state_says_what_the_translating_state_says() {
            let mut state = State::default();
            let mut shadow = TitleShadow::default();
            state.reset(0x1000 as This);
            shadow.reset(0x1000);
            assert_eq!(state.title_digest(), shadow.digest());
            let vertex = VertexView { address: 0x8000, size: 256, stride: 16 };
            let index = IndexView { address: 0x9000, size: 64, format: 42 };
            state.set_pipeline(0x2000 as This);
            shadow.set_pipeline(0x2000);
            state.set_table(false, 2, 0xabc0);
            shadow.set_table(false, 2, 0xabc0);
            state.set_view(true, 1, 0x5000);
            shadow.set_view(true, 1, 0x5000);
            state.set_constants(false, 0, &[1, 2, 3], 1);
            shadow.set_constants(false, 0, &[1, 2, 3], 1);
            state.set_constants(false, 0, &[9], 0);
            shadow.set_constants(false, 0, &[9], 0);
            state.set_vertex_buffers(3, &[vertex, vertex]);
            shadow.set_vertex_buffers(3, Some(&[vertex, vertex]), 2);
            state.clear_vertex_buffers(4, 1);
            shadow.set_vertex_buffers(4, None, 1);
            state.set_index_buffer(Some(&index));
            shadow.set_index_buffer(Some(&index));
            state.set_sample_mask(u64::MAX);
            shadow.set_sample_mask(u64::MAX);
            assert_eq!(state.title_digest(), shadow.digest());

            shadow.set_table(true, 0, 0x40);
            let (a, b) = (state.title_digest(), shadow.digest());
            assert_ne!(a[3], b[3], "compute roots");
            assert_eq!((a[0], a[1], a[2], a[4]), (b[0], b[1], b[2], b[4]), "the other parts");

            // A reset leaves what was set behind, in both.
            state.reset(0x1000 as This);
            shadow.reset(0x1000);
            assert_eq!(state.title_digest(), shadow.digest());
        }

        /// Roots never set after the last one set say nothing; one unset
        /// before a set one does.
        #[test]
        fn unset_roots_at_the_end_say_nothing() {
            assert_eq!(roots_hash(&[Root::Table(1)]), roots_hash(&[Root::Table(1), Root::None, Root::None]));
            assert_ne!(roots_hash(&[Root::Table(1)]), roots_hash(&[Root::None, Root::Table(1)]));
            assert_ne!(roots_hash(&[Root::Table(1)]), roots_hash(&[Root::View(1)]));
        }
    }
}
