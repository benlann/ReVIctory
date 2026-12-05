//! The title's enhanced barrier groups, read and turned into host barriers
//! (`VICTORY_PRECISE_BARRIERS=1`; off by default; A/B-able with
//! `VICTORY_AB=<s>,VICTORY_PRECISE_BARRIERS`).
//!
//! The title's format (slot 146 of a newer list, `(group count, groups)`)
//! is the PC's `ID3D12GraphicsCommandList7::Barrier`, value for value:
//! 16-byte groups `(type, count, barriers)` with types 0 global, 1 texture,
//! 2 buffer; 16-byte global barriers `(sync before, sync after, access
//! before, access after)`; 64-byte texture barriers (those four, layouts
//! before and after, the resource, six words of subresources, flags); 40-byte
//! buffer barriers (the four, the resource, offset, size). Its code turns
//! its own resource states into the PC's sync, access and layout values
//! (title+0x4e3a780, +0x4e3a820, +0x4dbffb0); buffer barriers are built at
//! title+0x95e0 (whole buffers: offset 0, size `u64::MAX`), texture barriers
//! at title+0x99f0, global ones at title+0x36550 (merged into the last one
//! when two follow each other).
//!
//! Before, every group was one unordered access barrier on every resource:
//! a full drain of the card, some 750 a frame. Here a call's groups become:
//!
//! - nothing, when no barrier in them orders anything the host does not
//!   order already: reads before reads, and texture hazards the host's own
//!   state changes cover (every host use of a title texture moves its host
//!   copy to the state that use needs, `crate::list::ensure_state`);
//! - with enhanced barriers on the host: one global barrier with the
//!   title's sync and access scopes, joined and widened for the work the
//!   host does in the title's stead ([`widen`], [`widen_access`]), then
//!   made one the runtime takes ([`valid`]: a sync bit no access bit goes
//!   with, or common access before with anything but common access after,
//!   fails the list's close);
//! - without: unordered access barriers on the host copies of the textures
//!   named, when that is all they need;
//! - else, or when anything is not understood, the full drain as before
//!   ([`Why`] says why; counted per frame on the barrier line).
//!
//! Texture layouts are not turned into enhanced texture barriers: the host
//! keeps its textures' states with legacy transitions, and a global barrier
//! changes no layout.

use crate::object::This;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Whether the title's groups become precise host barriers.
pub(crate) fn on() -> bool {
    #[cfg(all(windows, feature = "diagnostics"))]
    if let Some(on) = crate::ab::pick("VICTORY_PRECISE_BARRIERS") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PRECISE_BARRIERS").is_some_and(|v| v == "1"))
}

/// Whether a texture written as a render target or resolve destination
/// before a barrier group goes into the group's global barrier (its target
/// access and sync before) instead of a full drain
/// (`VICTORY_TARGET_BARRIERS=1`, with enhanced barriers on the host; off by
/// default; A/B-able). Every group drained in run 2026-11-27 10:38 was one
/// of those (231 a frame, 105 full drains). The drain is a null unordered
/// access barrier: by the specification it orders shader writes, not a
/// target's; the global barrier asks for the target writes to be done and
/// made visible, and only the stages after it that read to wait. Depth
/// writes before stay a drain: the runtime refuses them in a global barrier
/// (measured).
pub(crate) fn targets() -> bool {
    #[cfg(all(windows, feature = "diagnostics"))]
    if let Some(on) = crate::ab::pick("VICTORY_TARGET_BARRIERS") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TARGET_BARRIERS").is_some_and(|v| v == "1"))
}

pub(crate) const GLOBAL: u32 = 0;
pub(crate) const TEXTURE: u32 = 1;
pub(crate) const BUFFER: u32 = 2;

/// `D3D12_BARRIER_SYNC` values.
pub(crate) mod sync {
    pub(crate) const NONE: u32 = 0;
    pub(crate) const ALL: u32 = 0x1;
    pub(crate) const DRAW: u32 = 0x2;
    pub(crate) const INDEX_INPUT: u32 = 0x4;
    pub(crate) const VERTEX_SHADING: u32 = 0x8;
    pub(crate) const PIXEL_SHADING: u32 = 0x10;
    pub(crate) const DEPTH_STENCIL: u32 = 0x20;
    pub(crate) const RENDER_TARGET: u32 = 0x40;
    pub(crate) const COMPUTE_SHADING: u32 = 0x80;
    pub(crate) const COPY: u32 = 0x200;
    pub(crate) const RESOLVE: u32 = 0x400;
    pub(crate) const EXECUTE_INDIRECT: u32 = 0x800;
    pub(crate) const ALL_SHADING: u32 = 0x1000;
    pub(crate) const NON_PIXEL_SHADING: u32 = 0x2000;
    pub(crate) const CLEAR_UNORDERED_ACCESS_VIEW: u32 = 0x8000;
    pub(crate) const SPLIT: u32 = 0x8000_0000;
    /// What [`super::widen`] knows; anything else becomes [`ALL`].
    pub(crate) const KNOWN: u32 = DRAW
        | INDEX_INPUT
        | VERTEX_SHADING
        | PIXEL_SHADING
        | DEPTH_STENCIL
        | RENDER_TARGET
        | COMPUTE_SHADING
        | COPY
        | RESOLVE
        | EXECUTE_INDIRECT
        | ALL_SHADING
        | NON_PIXEL_SHADING
        | CLEAR_UNORDERED_ACCESS_VIEW;
}

/// `D3D12_BARRIER_ACCESS` values.
pub(crate) mod access {
    pub(crate) const COMMON: u32 = 0;
    pub(crate) const VERTEX_BUFFER: u32 = 0x1;
    pub(crate) const CONSTANT_BUFFER: u32 = 0x2;
    pub(crate) const INDEX_BUFFER: u32 = 0x4;
    pub(crate) const RENDER_TARGET: u32 = 0x8;
    pub(crate) const UNORDERED_ACCESS: u32 = 0x10;
    pub(crate) const DEPTH_STENCIL_WRITE: u32 = 0x20;
    pub(crate) const DEPTH_STENCIL_READ: u32 = 0x40;
    pub(crate) const SHADER_RESOURCE: u32 = 0x80;
    pub(crate) const STREAM_OUTPUT: u32 = 0x100;
    pub(crate) const INDIRECT_ARGUMENT: u32 = 0x200;
    pub(crate) const COPY_DEST: u32 = 0x400;
    pub(crate) const COPY_SOURCE: u32 = 0x800;
    pub(crate) const RESOLVE_DEST: u32 = 0x1000;
    pub(crate) const RESOLVE_SOURCE: u32 = 0x2000;
    pub(crate) const SHADING_RATE_SOURCE: u32 = 0x10000;
    pub(crate) const NO_ACCESS: u32 = 0x8000_0000;
    /// Accesses a buffer may have: what a global barrier is given.
    pub(crate) const BUFFER: u32 = VERTEX_BUFFER
        | CONSTANT_BUFFER
        | INDEX_BUFFER
        | UNORDERED_ACCESS
        | SHADER_RESOURCE
        | STREAM_OUTPUT
        | INDIRECT_ARGUMENT
        | COPY_DEST
        | COPY_SOURCE;
    /// Accesses only textures have, whose hazards the host's state changes
    /// cover.
    pub(crate) const TEXTURE_ONLY: u32 =
        RENDER_TARGET | DEPTH_STENCIL_WRITE | DEPTH_STENCIL_READ | RESOLVE_DEST | RESOLVE_SOURCE | SHADING_RATE_SOURCE;
    /// Fixed-function writes to targets.
    pub(crate) const TARGET_WRITES: u32 = RENDER_TARGET | DEPTH_STENCIL_WRITE | RESOLVE_DEST;
    /// Writes among [`BUFFER`].
    pub(crate) const WRITES: u32 = UNORDERED_ACCESS | STREAM_OUTPUT | COPY_DEST;
    pub(crate) const KNOWN: u32 = BUFFER | TEXTURE_ONLY | NO_ACCESS;
}

/// A group as the title passes it (`D3D12_BARRIER_GROUP`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Group {
    pub(crate) kind: u32,
    pub(crate) count: u32,
    pub(crate) barriers: *const u8,
}

/// The four scopes every barrier starts with (all of `D3D12_GLOBAL_BARRIER`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Scopes {
    pub(crate) sync_before: u32,
    pub(crate) sync_after: u32,
    pub(crate) access_before: u32,
    pub(crate) access_after: u32,
}

/// `D3D12_TEXTURE_BARRIER`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct TextureBarrier {
    pub(crate) scopes: Scopes,
    pub(crate) layout_before: u32,
    pub(crate) layout_after: u32,
    pub(crate) resource: This,
    /// First level, levels, first slice, slices, first plane, planes.
    pub(crate) subresources: [u32; 6],
    pub(crate) flags: u32,
}

/// `D3D12_BUFFER_BARRIER`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct BufferBarrier {
    pub(crate) scopes: Scopes,
    pub(crate) resource: This,
    pub(crate) offset: u64,
    pub(crate) size: u64,
}

const _: () = assert!(size_of::<Group>() == 16);
const _: () = assert!(size_of::<Scopes>() == 16);
const _: () = assert!(size_of::<TextureBarrier>() == 64);
const _: () = assert!(size_of::<BufferBarrier>() == 40);

/// The bytes of one barrier of a group of `kind`, if it is a known kind.
pub(crate) fn barrier_size(kind: u32) -> Option<usize> {
    match kind {
        GLOBAL => Some(size_of::<Scopes>()),
        TEXTURE => Some(size_of::<TextureBarrier>()),
        BUFFER => Some(size_of::<BufferBarrier>()),
        _ => None,
    }
}

/// One barrier of a group, copied out.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Item {
    Global(Scopes),
    Texture(TextureBarrier),
    Buffer(BufferBarrier),
}

/// More barriers in one call than this are not read (the title makes at
/// most 256 groups and 1,024 barriers of a kind before it calls).
const MOST: usize = 1 << 14;

/// The barriers of `count` groups at `groups`; `None` if there are none to
/// read or a group is of an unknown kind.
///
/// # Safety
/// `groups` is null or holds `count` groups whose barriers are readable.
pub(crate) unsafe fn items(count: u32, groups: *const Group) -> Option<Vec<Item>> {
    if groups.is_null() || count as usize > MOST {
        return None;
    }
    let mut out = Vec::new();
    for g in 0..count as usize {
        // SAFETY: the caller's; possibly unaligned (copied out).
        let group = unsafe { groups.add(g).read_unaligned() };
        let size = barrier_size(group.kind)?;
        if group.count == 0 {
            continue;
        }
        if group.barriers.is_null() || out.len() + group.count as usize > MOST {
            return None;
        }
        for b in 0..group.count as usize {
            // SAFETY: the caller's: `count` barriers of `size` bytes.
            let at = unsafe { group.barriers.add(b * size) };
            // SAFETY: as above.
            out.push(unsafe {
                match group.kind {
                    GLOBAL => Item::Global(at.cast::<Scopes>().read_unaligned()),
                    TEXTURE => Item::Texture(at.cast::<TextureBarrier>().read_unaligned()),
                    _ => Item::Buffer(at.cast::<BufferBarrier>().read_unaligned()),
                }
            });
        }
    }
    Some(out)
}

/// The bytes to carry of `count` groups at `groups` (`crate::list::thin`):
/// the groups, then each group's barriers. `None` if they cannot be carried
/// (none given, an unknown kind, too many).
///
/// # Safety
/// As [`items`].
pub(crate) unsafe fn blobs<'a>(count: u32, groups: *const Group) -> Option<Vec<&'a [u8]>> {
    if groups.is_null() || count as usize > MOST {
        return None;
    }
    let mut out = Vec::with_capacity(count as usize + 1);
    // SAFETY: the caller's.
    out.push(unsafe { std::slice::from_raw_parts(groups.cast::<u8>(), count as usize * size_of::<Group>()) });
    let mut total = 0usize;
    for g in 0..count as usize {
        // SAFETY: the caller's.
        let group = unsafe { groups.add(g).read_unaligned() };
        let size = barrier_size(group.kind)?;
        total += group.count as usize;
        if total > MOST || (group.count > 0 && group.barriers.is_null()) {
            return None;
        }
        out.push(if group.count == 0 {
            &[]
        } else {
            // SAFETY: the caller's.
            unsafe { std::slice::from_raw_parts(group.barriers, group.count as usize * size) }
        });
    }
    Some(out)
}

/// The groups of a carried call (the words [`blobs`] became, each blob
/// padded to whole words), pointing into `words`; `None` if they do not
/// fit.
pub(crate) fn rebuild(count: u32, words: &[u64]) -> Option<Vec<Group>> {
    let count = count as usize;
    let head = count * size_of::<Group>() / 8;
    if count > MOST || words.len() < head {
        return None;
    }
    let mut groups = Vec::with_capacity(count);
    let mut at = head;
    for g in 0..count {
        // SAFETY: inside `words` (checked above); plain data.
        let mut group = unsafe { words.as_ptr().cast::<Group>().add(g).read_unaligned() };
        let bytes = barrier_size(group.kind)? * group.count as usize;
        let len = bytes.div_ceil(8);
        if at + len > words.len() {
            return None;
        }
        group.barriers = if group.count == 0 { std::ptr::null() } else { words[at..].as_ptr().cast() };
        at += len;
        groups.push(group);
    }
    Some(groups)
}

/// Why a call's groups were a full drain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Why {
    /// Their contents did not come (written down while the switch was off,
    /// an unknown group kind, none given).
    Uncarried,
    /// An access or sync scope not understood.
    Unknown,
    /// A split barrier's half.
    Split,
    /// A texture written as a target before (render target, depth, resolve
    /// destination).
    Target,
    /// A global barrier, without enhanced barriers on the host.
    Global,
    /// A buffer barrier, without enhanced barriers on the host: buffers
    /// have host copies that a barrier cannot name.
    Buffer,
    /// A texture hazard more than an unordered access barrier on it orders,
    /// without enhanced barriers on the host.
    Texture,
    /// A texture with a colour twin.
    Twin,
    /// A texture placed in another's memory.
    Alias,
    /// A texture without a host copy.
    Unresolved,
    /// The host list does not take enhanced barriers.
    NoList7,
    /// The global barrier could not be made one the runtime takes
    /// ([`valid`]).
    Invalid,
}

impl Why {
    pub(crate) const ALL: [Why; 12] = [
        Why::Uncarried,
        Why::Unknown,
        Why::Split,
        Why::Target,
        Why::Global,
        Why::Buffer,
        Why::Texture,
        Why::Twin,
        Why::Alias,
        Why::Unresolved,
        Why::NoList7,
        Why::Invalid,
    ];

    pub(crate) fn name(self) -> &'static str {
        match self {
            Why::Uncarried => "uncarried",
            Why::Unknown => "unknown",
            Why::Split => "split",
            Why::Target => "target",
            Why::Global => "global",
            Why::Buffer => "buffer",
            Why::Texture => "texture",
            Why::Twin => "twin",
            Why::Alias => "alias",
            Why::Unresolved => "unresolved",
            Why::NoList7 => "no-list7",
            Why::Invalid => "invalid",
        }
    }
}

/// What a title texture is on the host (for barriers without enhanced
/// barriers).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Texture {
    /// A host copy commands use as it is.
    Plain,
    Twin,
    Alias,
    Missing,
}

/// What a call's groups become.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Plan {
    /// No barrier.
    Nothing,
    /// One global barrier with these (host) scopes.
    Global(Scopes),
    /// Unordered access barriers on these textures' host copies.
    Uav(Vec<This>),
    /// The full drain.
    Drain(Why),
}

/// The host sync scope for a title sync scope: the title's, and the host
/// work that may stand in for it. Draws and indirect commands may have host
/// compute work before them (argument clamps, expansions) and indirect ones
/// host copies; copies, resolves and clears may be done by host shaders.
/// Anything not known is everything.
#[cfg(test)]
pub(crate) fn widen(scope: u32) -> u32 {
    use sync::*;
    if scope == NONE {
        return NONE;
    }
    if scope & ALL != 0 || scope & !KNOWN != 0 {
        return ALL;
    }
    let mut out = scope;
    if scope & (DRAW | INDEX_INPUT | VERTEX_SHADING | PIXEL_SHADING | DEPTH_STENCIL | RENDER_TARGET | EXECUTE_INDIRECT) != 0
    {
        out |= COMPUTE_SHADING;
    }
    if scope & EXECUTE_INDIRECT != 0 {
        out |= COPY;
    }
    if scope & (COPY | RESOLVE | CLEAR_UNORDERED_ACCESS_VIEW) != 0 {
        out |= ALL_SHADING | COPY;
    }
    out
}

/// Asymmetric host sync scope for `SyncBefore`: host argument clamps and
/// vertex/index expansions write private host scratch (not title outputs),
/// so only `COPY | RESOLVE | CLEAR_UNORDERED_ACCESS_VIEW` need widening to
/// `ALL_SHADING | COPY`.
pub(crate) fn widen_before(scope: u32) -> u32 {
    use sync::*;
    if scope == NONE {
        return NONE;
    }
    if scope & ALL != 0 || scope & !KNOWN != 0 {
        return ALL;
    }
    let mut out = scope;
    if scope & (COPY | RESOLVE | CLEAR_UNORDERED_ACCESS_VIEW) != 0 {
        out |= ALL_SHADING | COPY;
    }
    out
}

/// Asymmetric host sync scope for `SyncAfter`: only draw/indirect/vertex/index
/// inputs may have host compute clamps or expansions ahead of them (pure
/// `PIXEL_SHADING` / `DEPTH_STENCIL` / `RENDER_TARGET` waits do not stall
/// subsequent compute dispatches).
pub(crate) fn widen_after(scope: u32) -> u32 {
    use sync::*;
    if scope == NONE {
        return NONE;
    }
    if scope & ALL != 0 || scope & !KNOWN != 0 {
        return ALL;
    }
    let mut out = scope;
    if scope & (DRAW | INDEX_INPUT | VERTEX_SHADING | EXECUTE_INDIRECT) != 0 {
        out |= COMPUTE_SHADING;
    }
    if scope & EXECUTE_INDIRECT != 0 {
        out |= COPY;
    }
    if scope & (COPY | RESOLVE | CLEAR_UNORDERED_ACCESS_VIEW) != 0 {
        out |= ALL_SHADING | COPY;
    }
    out
}

/// The host accesses for title accesses (of a buffer), as [`widen`] does
/// the sync scope: host shaders may read indirect arguments (clamps),
/// vertices and indices (expansions) and copy sources, and write copy
/// destinations; indirect arguments may be copied. (Each sync bit
/// [`widen`] adds needs an access it goes with, or [`valid`] drops it.)
pub(crate) fn widen_access(a: u32) -> u32 {
    use access::*;
    let mut out = a;
    if a & (INDIRECT_ARGUMENT | COPY_SOURCE | VERTEX_BUFFER | INDEX_BUFFER) != 0 {
        out |= SHADER_RESOURCE;
    }
    if a & INDIRECT_ARGUMENT != 0 {
        out |= COPY_SOURCE;
    }
    if a & COPY_DEST != 0 {
        out |= UNORDERED_ACCESS;
    }
    out
}

/// Per access bit: the sync bits it goes with (besides `ALL`), from the
/// enhanced barriers specification's table, as the runtime checks it.
const COMPATIBLE: [(u32, u32); 15] = {
    use sync::*;
    const SHADERS: u32 = DRAW | VERTEX_SHADING | PIXEL_SHADING | COMPUTE_SHADING | ALL_SHADING | NON_PIXEL_SHADING;
    [
        (access::VERTEX_BUFFER, DRAW | VERTEX_SHADING | ALL_SHADING | NON_PIXEL_SHADING),
        (access::CONSTANT_BUFFER, SHADERS),
        (access::INDEX_BUFFER, DRAW | INDEX_INPUT),
        (access::RENDER_TARGET, DRAW | RENDER_TARGET),
        (access::UNORDERED_ACCESS, SHADERS | CLEAR_UNORDERED_ACCESS_VIEW),
        (access::DEPTH_STENCIL_WRITE, DRAW | DEPTH_STENCIL),
        (access::DEPTH_STENCIL_READ, DRAW | DEPTH_STENCIL),
        (access::SHADER_RESOURCE, SHADERS),
        (access::STREAM_OUTPUT, DRAW | VERTEX_SHADING | ALL_SHADING | NON_PIXEL_SHADING),
        (access::INDIRECT_ARGUMENT, DRAW | EXECUTE_INDIRECT),
        (access::COPY_DEST, COPY),
        (access::COPY_SOURCE, COPY),
        (access::RESOLVE_DEST, RESOLVE),
        (access::RESOLVE_SOURCE, RESOLVE),
        (access::SHADING_RATE_SOURCE, DRAW | PIXEL_SHADING | ALL_SHADING),
    ]
};

/// The sync bit added for an access no sync bit of its side goes with.
fn usual_sync(access_bit: u32) -> u32 {
    use sync::*;
    match access_bit {
        access::VERTEX_BUFFER | access::STREAM_OUTPUT => VERTEX_SHADING,
        access::INDEX_BUFFER => INDEX_INPUT,
        access::RENDER_TARGET => RENDER_TARGET,
        access::DEPTH_STENCIL_WRITE | access::DEPTH_STENCIL_READ => DEPTH_STENCIL,
        access::INDIRECT_ARGUMENT => EXECUTE_INDIRECT,
        access::COPY_DEST | access::COPY_SOURCE => COPY,
        access::RESOLVE_DEST | access::RESOLVE_SOURCE => RESOLVE,
        access::SHADING_RATE_SOURCE => PIXEL_SHADING,
        _ => ALL_SHADING,
    }
}

/// The sync bits `access` goes with (`None`: an access bit not in the
/// table).
fn compatible_syncs(access: u32) -> Option<u32> {
    let mut left = access;
    let mut syncs = 0;
    for &(a, s) in &COMPATIBLE {
        if access & a != 0 {
            syncs |= s;
            left &= !a;
        }
    }
    (left == 0).then_some(syncs)
}

/// Whether one side of a global barrier is one the runtime takes: `NONE`
/// with `NO_ACCESS` only; otherwise every access bit goes with a sync bit
/// and every sync bit but `ALL` with an access bit (the runtime refuses a
/// sync bit nothing accessed goes with: measured, e.g. compute and copy
/// sync with unordered access alone).
pub(crate) fn side_valid(sync: u32, access: u32) -> bool {
    if sync == sync::NONE || access == access::NO_ACCESS {
        return sync == sync::NONE && access == access::NO_ACCESS;
    }
    if sync & sync::SPLIT != 0 || access & access::NO_ACCESS != 0 {
        return false;
    }
    if access == access::COMMON {
        return true;
    }
    let all = sync & sync::ALL != 0;
    let others = sync & !sync::ALL;
    if all && others != 0 {
        return false;
    }
    let mut per_sync = 0;
    for &(a, s) in &COMPATIBLE {
        if access & a != 0 {
            if !all && s & others == 0 {
                return false;
            }
            per_sync |= s;
        }
    }
    compatible_syncs(access).is_some() && (all || others & !per_sync == 0)
}

/// Whether a global barrier is one the runtime takes: both sides valid
/// ([`side_valid`]); `COMMON` before only with `COMMON` after (measured: the
/// runtime refuses it otherwise); never depth writes before (measured).
pub(crate) fn scopes_valid(s: &Scopes) -> bool {
    side_valid(s.sync_before, s.access_before)
        && side_valid(s.sync_after, s.access_after)
        && (s.access_before != access::COMMON || s.access_after == access::COMMON)
        && s.access_before & access::DEPTH_STENCIL_WRITE == 0
}

/// One side made valid: sync bits nothing accessed goes with dropped, a
/// usual sync bit added for an access none goes with, `ALL` alone.
fn valid_side(sync: u32, access: u32) -> Option<(u32, u32)> {
    if sync == sync::NONE || access == access::NO_ACCESS {
        return Some((sync::NONE, access::NO_ACCESS));
    }
    let access = access & !access::NO_ACCESS;
    if access == access::COMMON {
        return Some((sync::ALL, access::COMMON));
    }
    let with = compatible_syncs(access)?;
    if sync & (sync::ALL | sync::SPLIT) != 0 || sync & !(sync::KNOWN | sync::ALL) != 0 {
        return Some((sync::ALL, access));
    }
    let mut sync = sync & with;
    for &(a, s) in &COMPATIBLE {
        if access & a != 0 && sync & s == 0 {
            sync |= usual_sync(a);
        }
    }
    Some((sync, access))
}

/// The global barrier made one the runtime takes ([`scopes_valid`]), as
/// wide as asked or wider in what it waits for; `None` if it cannot be.
pub(crate) fn valid(s: Scopes) -> Option<Scopes> {
    if s.access_before & access::DEPTH_STENCIL_WRITE != 0 {
        return None;
    }
    let (mut sb, mut ab) = valid_side(s.sync_before, s.access_before)?;
    let (mut sa, mut aa) = valid_side(s.sync_after, s.access_after)?;
    if sb == sync::NONE || sa == sync::NONE {
        // A side without access: nothing to order.
        return None;
    }
    if ab == access::COMMON {
        (sb, ab, sa, aa) = (sync::ALL, access::COMMON, sync::ALL, access::COMMON);
    }
    let v = Scopes { sync_before: sb, sync_after: sa, access_before: ab, access_after: aa };
    scopes_valid(&v).then_some(v)
}

/// Legacy `D3D12_RESOURCE_STATES` corresponding to an enhanced barrier's
/// depth post-write `(access_after, sync_after)` scopes, or `None` if any
/// unsupported/write access bit or inactive `COMMON` is present.
pub(crate) fn depth_after_state(access_after: u32, sync_after: u32) -> Option<u32> {
    const ALLOWED: u32 = access::DEPTH_STENCIL_READ | access::SHADER_RESOURCE | access::COPY_SOURCE;
    const LEGACY_DEPTH_READ: u32 = 0x20;
    const LEGACY_SHADER_RESOURCE: u32 = 0x40 | 0x80;
    const LEGACY_COPY_SOURCE: u32 = 0x800;
    if access_after & access::NO_ACCESS != 0 {
        return None;
    }
    if access_after == access::COMMON {
        return (sync_after != sync::NONE).then_some(0);
    }
    if access_after & !ALLOWED != 0 {
        return None;
    }
    let mut state = 0u32;
    if access_after & access::DEPTH_STENCIL_READ != 0 {
        state |= LEGACY_DEPTH_READ;
    }
    if access_after & access::SHADER_RESOURCE != 0 {
        state |= LEGACY_SHADER_RESOURCE;
    }
    if access_after & access::COPY_SOURCE != 0 {
        state |= LEGACY_COPY_SOURCE;
    }
    (state != 0).then_some(state)
}

/// Strips `DEPTH_STENCIL_WRITE` from a texture barrier's `before` scopes after
/// `ensure_state` has emitted the legacy transition on the host depth copy.
/// Uses `(sync::NONE, access::NO_ACCESS)` when nothing remains so `side()` does
/// not treat `COMMON` (`0`) as an all-access global barrier.
pub(crate) fn strip_depth_write(mut s: Scopes) -> Scopes {
    let rest = s.access_before & !access::DEPTH_STENCIL_WRITE;
    if rest == 0 {
        s.sync_before = sync::NONE;
        s.access_before = access::NO_ACCESS;
    } else {
        s.access_before = rest;
        if rest & access::DEPTH_STENCIL_READ == 0 && s.sync_before & !sync::DEPTH_STENCIL != 0 {
            s.sync_before &= !sync::DEPTH_STENCIL;
        }
    }
    s
}

/// Strips `UNORDERED_ACCESS` from a texture barrier's `before` scopes after
/// `ensure_state_from` has emitted a legacy transition out of
/// `UNORDERED_ACCESS` on the plain host texture. Uses `(sync::NONE,
/// access::NO_ACCESS)` when nothing remains so `side()` does not treat
/// `COMMON` (`0`) as an all-access global barrier.
pub(crate) fn strip_uav_write(mut s: Scopes) -> Scopes {
    let rest = s.access_before & !access::UNORDERED_ACCESS;
    if rest == 0 {
        s.sync_before = sync::NONE;
        s.access_before = access::NO_ACCESS;
    } else {
        s.access_before = rest;
    }
    s
}

/// One side of a barrier: no access, every access, or these accesses of a
/// buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Side {
    No,
    Every,
    Some(u32),
    /// A texture's target writes (render target, resolve destination) and
    /// whatever buffer accesses came with them ([`targets`]).
    Targets(u32),
}

fn side(sync: u32, access: u32) -> Side {
    // (Global barriers the title merges may hold `NO_ACCESS` beside other
    // accesses: those count.)
    let access = if access == access::NO_ACCESS { access } else { access & !access::NO_ACCESS };
    if sync == sync::NONE || access == access::NO_ACCESS {
        Side::No
    } else if access == access::COMMON {
        Side::Every
    } else {
        match access & access::BUFFER {
            0 => Side::No,
            a => Side::Some(a),
        }
    }
}

/// What one barrier asks of the host beyond what it orders already: its
/// host scopes, `None` for nothing.
fn needs(s: &Scopes, texture: bool, targets: bool) -> Result<Option<(Side, Side)>, Why> {
    if (s.sync_before | s.sync_after) & sync::SPLIT != 0 {
        return Err(Why::Split);
    }
    if (s.access_before | s.access_after) & !access::KNOWN != 0 {
        return Err(Why::Unknown);
    }
    let before = side(s.sync_before, s.access_before);
    let after = side(s.sync_after, s.access_after);
    if texture
        && s.sync_before != sync::NONE
        && s.access_before & access::NO_ACCESS == 0
        && s.access_before & access::TARGET_WRITES != 0
    {
        // Nothing after (a discard or texture-only access like
        // `DEPTH_STENCIL_READ` handled by `ensure_state`): nothing to order.
        if after == Side::No {
            return Ok(None);
        }
        if !targets || s.access_before & access::DEPTH_STENCIL_WRITE != 0 {
            return Err(Why::Target);
        }
        let written = s.access_before & (access::BUFFER | access::RENDER_TARGET | access::RESOLVE_DEST);
        return Ok(Some((Side::Targets(written), after)));
    }
    let hazard = match (before, after) {
        (Side::No, _) | (_, Side::No) => false,
        (Side::Every, _) | (_, Side::Every) => true,
        (Side::Targets(_), _) | (_, Side::Targets(_)) => true,
        // A texture: a shader or copy write before, whoever reads after (a
        // shader may read it through a heap the host does not look at), or
        // a shader write after. The rest the host's state changes cover.
        (Side::Some(b), Side::Some(a)) if texture => {
            b & access::WRITES != 0 || a & access::UNORDERED_ACCESS != 0
        }
        (Side::Some(b), Side::Some(a)) => (b | a) & access::WRITES != 0,
    };
    Ok(hazard.then_some((before, after)))
}

/// One side of a host global barrier, joined.
#[derive(Default)]
struct Joined {
    sync: u32,
    access: u32,
    every: bool,
}

impl Joined {
    fn add(&mut self, title_sync: u32, side: Side, is_before: bool) {
        let widen_side = if is_before { widen_before } else { widen_after };
        match side {
            Side::Every => self.every = true,
            Side::Some(a) => {
                self.sync |= widen_side(title_sync);
                self.access |= widen_access(a);
            }
            Side::Targets(a) => {
                // The target writes' own sync (a resolve may be a host
                // shader's: `widen_side` adds that), the title's other bits.
                let own = if a & access::RENDER_TARGET != 0 { sync::RENDER_TARGET } else { 0 }
                    | if a & access::RESOLVE_DEST != 0 { sync::RESOLVE } else { 0 };
                self.sync |= widen_side(title_sync | own);
                self.access |= widen_access(a);
            }
            Side::No => {}
        }
    }

    /// Sync and access.
    fn get(&self) -> (u32, u32) {
        if self.every { (sync::ALL, access::COMMON) } else { (self.sync, self.access) }
    }
}

/// What the barriers of a call become: with enhanced barriers on the host,
/// or else with `texture` telling what a title texture is.
pub(crate) fn plan(items: &[Item], enhanced: bool, texture: impl Fn(This) -> Texture) -> Plan {
    plan_with(items, enhanced, false, texture)
}

/// [`plan`], and with `targets` ([`targets`]; enhanced barriers only) a
/// texture's target writes before go into the global barrier.
pub(crate) fn plan_with(items: &[Item], enhanced: bool, targets: bool, texture: impl Fn(This) -> Texture) -> Plan {
    plan_with_info(items, enhanced, targets, texture).0
}

/// Like [`plan_with`], also returning whether any item used target-write
/// folding (`Side::Targets`), avoiding a second `plan()` pass for stats.
pub(crate) fn plan_with_info(
    items: &[Item],
    enhanced: bool,
    targets: bool,
    texture: impl Fn(This) -> Texture,
) -> (Plan, bool) {
    let (mut before, mut after, mut any, mut used_targets) = (Joined::default(), Joined::default(), false, false);
    let mut uav: Vec<This> = Vec::new();
    for item in items {
        let (scopes, is_texture) = match item {
            Item::Global(s) => (s, false),
            Item::Texture(t) => (&t.scopes, true),
            Item::Buffer(b) => (&b.scopes, false),
        };
        let need = match needs(scopes, is_texture, targets && enhanced) {
            Ok(Some(need)) => need,
            Ok(None) => continue,
            Err(why) => return (Plan::Drain(why), false),
        };
        if enhanced {
            if matches!(need.0, Side::Targets(_)) {
                used_targets = true;
            }
            before.add(scopes.sync_before, need.0, true);
            after.add(scopes.sync_after, need.1, false);
            any = true;
            continue;
        }
        let Item::Texture(t) = item else {
            return (Plan::Drain(if matches!(item, Item::Global(_)) { Why::Global } else { Why::Buffer }), false);
        };
        // Without enhanced barriers: shader writes before, and nothing else
        // to order, are an unordered access barrier on the texture.
        let uav_only = matches!(need.0, Side::Some(b) if b & access::WRITES == access::UNORDERED_ACCESS);
        if !uav_only {
            return (Plan::Drain(Why::Texture), false);
        }
        match texture(t.resource) {
            Texture::Plain => {
                if !uav.contains(&t.resource) {
                    uav.push(t.resource);
                }
            }
            Texture::Twin => return (Plan::Drain(Why::Twin), false),
            Texture::Alias => return (Plan::Drain(Why::Alias), false),
            Texture::Missing => return (Plan::Drain(Why::Unresolved), false),
        }
    }
    let plan = if any {
        let ((sync_before, access_before), (sync_after, access_after)) = (before.get(), after.get());
        match valid(Scopes { sync_before, sync_after, access_before, access_after }) {
            Some(s) => Plan::Global(s),
            None => Plan::Drain(Why::Invalid),
        }
    } else if !uav.is_empty() {
        Plan::Uav(uav)
    } else {
        Plan::Nothing
    };
    (plan, used_targets)
}

/// Since the last barrier line: groups made precise (no barrier, a global
/// barrier, unordered access barriers), groups drained by reason, and the
/// full drains the groups made.
pub(crate) struct Stats {
    pub(crate) nothing: AtomicU64,
    pub(crate) global: AtomicU64,
    pub(crate) uav: AtomicU64,
    pub(crate) drained: [AtomicU64; Why::ALL.len()],
    pub(crate) drains: AtomicU64,
    /// Of `global`, groups with target writes before ([`targets`]).
    pub(crate) targets: AtomicU64,
}

pub(crate) static STATS: Stats = Stats {
    nothing: AtomicU64::new(0),
    global: AtomicU64::new(0),
    uav: AtomicU64::new(0),
    drained: [const { AtomicU64::new(0) }; Why::ALL.len()],
    drains: AtomicU64::new(0),
    targets: AtomicU64::new(0),
};

/// `groups` groups with target writes before became a global barrier
/// ([`targets`]) instead of a drain.
pub(crate) fn targets_made_global(groups: u32) {
    STATS.targets.fetch_add(u64::from(groups), Relaxed);
}

/// `groups` groups became `plan` (for [`line`]).
pub(crate) fn count(groups: u32, plan: &Plan) {
    let n = u64::from(groups);
    match plan {
        Plan::Nothing => STATS.nothing.fetch_add(n, Relaxed),
        Plan::Global(_) => STATS.global.fetch_add(n, Relaxed),
        Plan::Uav(_) => STATS.uav.fetch_add(n, Relaxed),
        Plan::Drain(why) => {
            let at = Why::ALL.iter().position(|w| w == why).unwrap_or(0);
            STATS.drained[at].fetch_add(n, Relaxed)
        }
    };
}

/// A full drain was recorded for a call's groups.
pub(crate) fn drained() {
    STATS.drains.fetch_add(1, Relaxed);
}

/// For the frame-rate line, beside the barrier calls'.
pub(crate) fn line(frames: f64) {
    let take = |a: &AtomicU64| a.swap(0, Relaxed) as f64 / frames;
    let (nothing, global, uav) = (take(&STATS.nothing), take(&STATS.global), take(&STATS.uav));
    let drained: Vec<(Why, f64)> = Why::ALL.iter().zip(&STATS.drained).map(|(w, a)| (*w, take(a))).collect();
    let drains = take(&STATS.drains);
    let targets_global = take(&STATS.targets);
    let fell: f64 = drained.iter().map(|d| d.1).sum();
    if nothing + global + uav + fell + drains <= 0.0 {
        return;
    }
    let reasons = drained
        .iter()
        .filter(|d| d.1 > 0.0)
        .map(|(w, n)| format!("{} {n:.0}", w.name()))
        .collect::<Vec<_>>()
        .join(", ");
    tracing::info!(
        "barrier groups per frame (VICTORY_PRECISE_BARRIERS={}): {:.0} precise ({nothing:.0} needing no barrier, {global:.0} in global barriers, {uav:.0} in unordered access barriers; {targets_global:.0} of them with target writes before, VICTORY_TARGET_BARRIERS={}), {fell:.0} drained ({reasons}); {drains:.0} full drains made",
        u8::from(on()),
        nothing + global + uav,
        u8::from(targets()),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    const UAV: u32 = access::UNORDERED_ACCESS;
    const SRV: u32 = access::SHADER_RESOURCE;

    fn scopes(sync_before: u32, access_before: u32, sync_after: u32, access_after: u32) -> Scopes {
        Scopes { sync_before, sync_after, access_before, access_after }
    }

    fn buffer(s: Scopes, resource: usize) -> BufferBarrier {
        BufferBarrier { scopes: s, resource: resource as This, offset: 0, size: u64::MAX }
    }

    fn texture(s: Scopes, layouts: (u32, u32), resource: usize) -> TextureBarrier {
        TextureBarrier {
            scopes: s,
            layout_before: layouts.0,
            layout_after: layouts.1,
            resource: resource as This,
            subresources: [0, 1, 0, 1, 0, 1],
            flags: 0,
        }
    }

    /// What `crate::list::thin` makes of the blobs: each one padded to
    /// whole words, one after the other.
    fn pack(blobs: &[&[u8]]) -> Vec<u64> {
        let mut words = Vec::new();
        for blob in blobs {
            let from = words.len();
            words.resize(from + blob.len().div_ceil(8), 0);
            // SAFETY: room made above.
            unsafe { std::ptr::copy_nonoverlapping(blob.as_ptr(), words.as_mut_ptr().add(from).cast(), blob.len()) };
        }
        words
    }

    /// A call as the title makes them: a buffer group, a texture group and
    /// a global group (its struct layouts, title+0x95e0 and +0x99f0).
    struct Call {
        buffers: Vec<BufferBarrier>,
        textures: Vec<TextureBarrier>,
        globals: Vec<Scopes>,
        groups: Vec<Group>,
    }

    impl Call {
        fn new() -> Box<Self> {
            let mut call = Box::new(Call {
                buffers: vec![
                    buffer(scopes(sync::ALL_SHADING, UAV, sync::COMPUTE_SHADING, SRV), 0x1000),
                    buffer(scopes(sync::ALL_SHADING, UAV, sync::EXECUTE_INDIRECT, access::INDIRECT_ARGUMENT), 0x2000),
                ],
                textures: vec![texture(scopes(sync::ALL_SHADING, UAV, sync::ALL_SHADING, SRV), (3, 6), 0x3000)],
                globals: vec![scopes(sync::COPY, access::COPY_DEST, sync::ALL_SHADING, SRV)],
                groups: Vec::new(),
            });
            call.groups = vec![
                Group { kind: BUFFER, count: 2, barriers: call.buffers.as_ptr().cast() },
                Group { kind: TEXTURE, count: 1, barriers: call.textures.as_ptr().cast() },
                Group { kind: GLOBAL, count: 0, barriers: std::ptr::null() },
                Group { kind: GLOBAL, count: 1, barriers: call.globals.as_ptr().cast() },
            ];
            call
        }
    }

    #[test]
    fn the_title_layouts_are_the_pc_ones() {
        assert_eq!(std::mem::offset_of!(TextureBarrier, resource), 24);
        assert_eq!(std::mem::offset_of!(TextureBarrier, flags), 56);
        assert_eq!(std::mem::offset_of!(BufferBarrier, resource), 16);
        assert_eq!(std::mem::offset_of!(BufferBarrier, size), 32);
        assert_eq!(std::mem::offset_of!(Group, barriers), 8);
    }

    #[test]
    fn groups_are_read() {
        let call = Call::new();
        // SAFETY: a call made above.
        let items = unsafe { items(call.groups.len() as u32, call.groups.as_ptr()) }.unwrap();
        assert_eq!(items.len(), 4);
        assert!(matches!(items[0], Item::Buffer(b) if b.resource as usize == 0x1000 && b.size == u64::MAX));
        assert!(matches!(items[1], Item::Buffer(b) if b.scopes.access_after == access::INDIRECT_ARGUMENT));
        assert!(matches!(items[2], Item::Texture(t) if t.layout_before == 3 && t.layout_after == 6));
        assert!(matches!(items[3], Item::Global(s) if s.access_before == access::COPY_DEST));
        // SAFETY: null.
        assert!(unsafe { super::items(1, std::ptr::null()) }.is_none());
        let odd = [Group { kind: 7, count: 1, barriers: call.globals.as_ptr().cast() }];
        // SAFETY: a group made above.
        assert!(unsafe { super::items(1, odd.as_ptr()) }.is_none(), "an unknown kind is not read");
        // SAFETY: as above.
        assert!(unsafe { blobs(1, odd.as_ptr()) }.is_none(), "nor carried (the translator drains)");
        // SAFETY: null.
        assert!(unsafe { blobs(1, std::ptr::null()) }.is_none());
        let lost = [Group { kind: BUFFER, count: 1, barriers: std::ptr::null() }];
        // SAFETY: a group made above (its barriers missing).
        assert!(unsafe { blobs(1, lost.as_ptr()) }.is_none());
    }

    #[test]
    fn carried_groups_come_back_the_same() {
        let call = Call::new();
        let n = call.groups.len() as u32;
        // SAFETY: a call made above.
        let blobs = unsafe { blobs(n, call.groups.as_ptr()) }.unwrap();
        assert_eq!(blobs.len(), 5);
        let words = pack(&blobs);
        assert_eq!(words.len(), (4 * 16 + 2 * 40 + 64 + 16) / 8);
        let groups = rebuild(n, &words).unwrap();
        // SAFETY: rebuilt into `words`, alive.
        let back = unsafe { items(n, groups.as_ptr()) }.unwrap();
        // SAFETY: a call made above.
        let first = unsafe { items(n, call.groups.as_ptr()) }.unwrap();
        assert_eq!(format!("{back:?}"), format!("{first:?}"));
        // Cut short: not rebuilt.
        assert!(rebuild(n, &words[..words.len() - 1]).is_none());
        assert!(rebuild(n, &words[..3]).is_none());
    }

    #[test]
    fn widening_covers_host_work() {
        assert_eq!(widen(sync::NONE), sync::NONE);
        assert_eq!(widen(sync::COMPUTE_SHADING), sync::COMPUTE_SHADING);
        assert_eq!(widen(sync::ALL_SHADING), sync::ALL_SHADING);
        assert_eq!(widen(sync::PIXEL_SHADING), sync::PIXEL_SHADING | sync::COMPUTE_SHADING);
        assert_eq!(
            widen(sync::EXECUTE_INDIRECT),
            sync::EXECUTE_INDIRECT | sync::COMPUTE_SHADING | sync::COPY
        );
        assert_eq!(widen(sync::COPY), sync::COPY | sync::ALL_SHADING);
        assert_eq!(widen(sync::ALL | sync::COPY), sync::ALL);
        assert_eq!(widen(0x100), sync::ALL, "ray tracing is not known");
        assert_eq!(widen_access(UAV), UAV);
        assert_eq!(
            widen_access(access::INDIRECT_ARGUMENT),
            access::INDIRECT_ARGUMENT | SRV | access::COPY_SOURCE
        );
        assert_eq!(widen_access(access::COPY_DEST), access::COPY_DEST | UAV);
    }

    #[test]
    fn enhanced_groups_are_one_global_barrier() {
        let call = Call::new();
        // SAFETY: a call made above.
        let items = unsafe { items(call.groups.len() as u32, call.groups.as_ptr()) }.unwrap();
        let plan = plan(&items, true, |_| unreachable!("resources are not looked at"));
        assert_eq!(
            plan,
            Plan::Global(Scopes {
                sync_before: sync::ALL_SHADING | sync::COPY,
                sync_after: sync::ALL_SHADING | sync::EXECUTE_INDIRECT | sync::COMPUTE_SHADING | sync::COPY,
                access_before: UAV | access::COPY_DEST,
                access_after: SRV | access::INDIRECT_ARGUMENT | access::COPY_SOURCE,
            })
        );
    }

    #[test]
    fn reads_before_reads_need_nothing() {
        let items = [
            Item::Buffer(buffer(scopes(sync::COMPUTE_SHADING, SRV, sync::EXECUTE_INDIRECT, access::INDIRECT_ARGUMENT), 1)),
            Item::Buffer(buffer(scopes(sync::NONE, access::NO_ACCESS, sync::COMPUTE_SHADING, UAV), 2)),
            Item::Buffer(buffer(scopes(sync::ALL_SHADING, UAV, sync::NONE, access::NO_ACCESS), 3)),
        ];
        assert_eq!(plan(&items, true, |_| Texture::Plain), Plan::Nothing);
        assert_eq!(plan(&items, false, |_| Texture::Plain), Plan::Nothing);
    }

    #[test]
    fn a_read_before_a_write_waits_without_flushing() {
        // The title's state 2 to state 5: compute reads, then all shaders
        // write.
        let items = [Item::Buffer(buffer(scopes(sync::COMPUTE_SHADING, SRV, sync::ALL_SHADING, UAV), 1))];
        assert_eq!(
            plan(&items, true, |_| Texture::Plain),
            Plan::Global(scopes(sync::COMPUTE_SHADING, SRV, sync::ALL_SHADING, UAV))
        );
        assert_eq!(plan(&items, false, |_| Texture::Plain), Plan::Drain(Why::Buffer));
    }

    #[test]
    fn texture_hazards_the_host_orders_need_nothing() {
        // Read, then written as a target: the host moves its copy to the
        // target state, which waits for the reads.
        let to_target = Item::Texture(texture(
            scopes(sync::PIXEL_SHADING, SRV, sync::RENDER_TARGET, access::RENDER_TARGET),
            (6, 2),
            1,
        ));
        // Written by a shader, then a target.
        let uav_to_target = Item::Texture(texture(
            scopes(sync::ALL_SHADING, UAV, sync::RENDER_TARGET, access::RENDER_TARGET),
            (3, 2),
            2,
        ));
        // Discarded.
        let discard = Item::Texture(texture(
            scopes(sync::NONE, access::NO_ACCESS, sync::RENDER_TARGET, access::RENDER_TARGET),
            (0xffff_ffff, 2),
            3,
        ));
        let items = [to_target, uav_to_target, discard];
        assert_eq!(plan(&items, true, |_| Texture::Plain), Plan::Nothing);
        assert_eq!(plan(&items, false, |_| Texture::Plain), Plan::Nothing);
    }

    #[test]
    fn target_writes_before_stay_a_drain() {
        let items = [Item::Texture(texture(
            scopes(sync::RENDER_TARGET, access::RENDER_TARGET, sync::PIXEL_SHADING, SRV),
            (2, 6),
            1,
        ))];
        assert_eq!(plan(&items, true, |_| Texture::Plain), Plan::Drain(Why::Target));
        assert_eq!(plan(&items, false, |_| Texture::Plain), Plan::Drain(Why::Target));
        // Without enhanced barriers the switch changes nothing.
        assert_eq!(plan_with(&items, false, true, |_| Texture::Plain), Plan::Drain(Why::Target));
    }

    #[test]
    fn target_writes_before_go_into_the_global_barrier_with_the_switch() {
        let rt = Item::Texture(texture(
            scopes(sync::RENDER_TARGET, access::RENDER_TARGET, sync::PIXEL_SHADING, SRV),
            (2, 6),
            1,
        ));
        let Plan::Global(s) = plan_with(&[rt], true, true, |_| Texture::Plain) else {
            panic!("not a global barrier");
        };
        assert_eq!((s.sync_before, s.access_before), (sync::RENDER_TARGET, access::RENDER_TARGET));
        assert_eq!(s.access_after, SRV);
        assert!(s.sync_after & sync::PIXEL_SHADING != 0);
        assert!(scopes_valid(&s));
        // Joined with a buffer's compute writes in the same call.
        let compute = Item::Buffer(buffer(scopes(sync::COMPUTE_SHADING, UAV, sync::COMPUTE_SHADING, SRV), 2));
        let Plan::Global(s) = plan_with(&[rt, compute], true, true, |_| Texture::Plain) else {
            panic!("not a global barrier");
        };
        assert_eq!(s.access_before, access::RENDER_TARGET | UAV);
        assert!(s.sync_before & sync::RENDER_TARGET != 0 && s.sync_before & sync::COMPUTE_SHADING != 0);
        // A resolve destination, then read.
        let resolved = Item::Texture(texture(
            scopes(sync::RESOLVE, access::RESOLVE_DEST, sync::PIXEL_SHADING, SRV),
            (0x21, 6),
            3,
        ));
        let Plan::Global(s) = plan_with(&[resolved], true, true, |_| Texture::Plain) else {
            panic!("not a global barrier");
        };
        assert!(s.access_before & access::RESOLVE_DEST != 0 && s.sync_before & sync::RESOLVE != 0);
        // Depth writes before: the runtime refuses them, still a drain.
        let depth = Item::Texture(texture(
            scopes(sync::DEPTH_STENCIL, access::DEPTH_STENCIL_WRITE, sync::PIXEL_SHADING, SRV),
            (0xf, 6),
            4,
        ));
        assert_eq!(plan_with(&[depth], true, true, |_| Texture::Plain), Plan::Drain(Why::Target));
        // Written as a target, then discarded: nothing to order.
        let discarded = Item::Texture(texture(
            scopes(sync::RENDER_TARGET, access::RENDER_TARGET, sync::NONE, access::NO_ACCESS),
            (2, 0xffff_ffff),
            5,
        ));
        assert_eq!(plan_with(&[discarded], true, true, |_| Texture::Plain), Plan::Nothing);
    }

    #[test]
    fn legacy_textures_get_their_own_barriers() {
        let written = |r| {
            Item::Texture(texture(scopes(sync::ALL_SHADING, UAV, sync::COMPUTE_SHADING, SRV), (3, 6), r))
        };
        let items = [written(1), written(2), written(1)];
        assert_eq!(plan(&items, false, |_| Texture::Plain), Plan::Uav(vec![1 as This, 2 as This]));
        let kind = |r: This| match r as usize {
            1 => Texture::Plain,
            _ => Texture::Twin,
        };
        assert_eq!(plan(&items, false, kind), Plan::Drain(Why::Twin));
        assert_eq!(plan(&items, false, |_| Texture::Alias), Plan::Drain(Why::Alias));
        assert_eq!(plan(&items, false, |_| Texture::Missing), Plan::Drain(Why::Unresolved));
        // A copy into a texture, then read: more than a UAV barrier.
        let copied = [Item::Texture(texture(
            scopes(sync::COPY, access::COPY_DEST, sync::PIXEL_SHADING, SRV),
            (8, 6),
            1,
        ))];
        assert_eq!(plan(&copied, false, |_| Texture::Plain), Plan::Drain(Why::Texture));
        assert!(matches!(plan(&copied, true, |_| Texture::Plain), Plan::Global(_)));
    }

    #[test]
    fn what_is_not_understood_is_a_drain() {
        let split = [Item::Global(scopes(sync::ALL_SHADING, UAV, sync::SPLIT, SRV))];
        assert_eq!(plan(&split, true, |_| Texture::Plain), Plan::Drain(Why::Split));
        let rtas = [Item::Global(scopes(sync::ALL_SHADING, 0x8000, sync::ALL_SHADING, SRV))];
        assert_eq!(plan(&rtas, true, |_| Texture::Plain), Plan::Drain(Why::Unknown));
        let global = [Item::Global(scopes(sync::ALL_SHADING, UAV, sync::ALL_SHADING, UAV))];
        assert_eq!(plan(&global, false, |_| Texture::Plain), Plan::Drain(Why::Global));
    }

    #[test]
    fn common_access_is_every_access() {
        // The title's unknown states: sync all, access common. (The runtime
        // takes common access before only with common access after.)
        let items = [
            Item::Buffer(buffer(scopes(sync::ALL, access::COMMON, sync::COMPUTE_SHADING, SRV), 1)),
            Item::Buffer(buffer(scopes(sync::ALL_SHADING, UAV, sync::ALL_SHADING, UAV), 2)),
        ];
        assert_eq!(
            plan(&items, true, |_| Texture::Plain),
            Plan::Global(Scopes {
                sync_before: sync::ALL,
                sync_after: sync::ALL,
                access_before: access::COMMON,
                access_after: access::COMMON,
            })
        );
        // The other order joins the same.
        let swapped = [items[1], items[0]];
        assert_eq!(plan(&swapped, true, |_| Texture::Plain), plan(&items, true, |_| Texture::Plain));
    }

    /// What the runtime (Windows 11, RX 9070 XT) took of one side, the
    /// other side `(ALL_SHADING, UNORDERED_ACCESS)`: per access bit, the
    /// sync bits it closed with, of those tried.
    const MEASURED: [(u32, &[u32]); 16] = [
        (0x0, &[0x1, 0x2, 0x4, 0x8, 0x10, 0x20, 0x40, 0x80, 0x200, 0x400, 0x800, 0x1000, 0x2000, 0x8000]),
        (0x1, &[0x1, 0x2, 0x8, 0x1000, 0x2000]),
        (0x2, &[0x1, 0x2, 0x8, 0x10, 0x80, 0x1000, 0x2000]),
        (0x4, &[0x1, 0x2, 0x4]),
        (0x8, &[0x1, 0x2, 0x40]),
        (0x10, &[0x1, 0x2, 0x8, 0x10, 0x80, 0x1000, 0x2000, 0x8000]),
        (0x20, &[0x1, 0x2, 0x20]),
        (0x40, &[0x1, 0x2, 0x20]),
        (0x80, &[0x1, 0x2, 0x8, 0x10, 0x80, 0x1000, 0x2000]),
        (0x100, &[0x1, 0x2, 0x8, 0x1000, 0x2000]),
        (0x200, &[0x1, 0x2, 0x800]),
        (0x400, &[0x1, 0x200]),
        (0x800, &[0x1, 0x200]),
        (0x1000, &[0x1, 0x400]),
        (0x2000, &[0x1, 0x400]),
        (0x10000, &[0x1, 0x2, 0x10, 0x1000]),
    ];
    const TRIED: [u32; 14] = [0x1, 0x2, 0x4, 0x8, 0x10, 0x20, 0x40, 0x80, 0x200, 0x400, 0x800, 0x1000, 0x2000, 0x8000];

    #[test]
    fn the_compatibility_table_is_the_measured_one() {
        for (a, took) in MEASURED {
            for s in TRIED {
                assert_eq!(side_valid(s, a), took.contains(&s), "sync {s:#x} with access {a:#x}");
            }
        }
    }

    #[test]
    fn sync_bits_need_an_access_and_none_needs_no_access() {
        // Measured, both ways: a sync bit no access goes with is refused.
        for (s, a, ok) in [
            (0x1200, 0x410, true),
            (0x1080, 0x90, true),
            (0x880, 0x280, true),
            (0x1080, 0x10, true),
            (0x1, 0x10, true),
            (0x10a0, 0x80, false),
            (0xa80, 0x280, false),
            (0x1200, 0x10, false),
            (0x1200, 0x400, false),
        ] {
            assert_eq!(side_valid(s, a), ok, "({s:#x}, {a:#x})");
        }
        assert!(side_valid(sync::NONE, access::NO_ACCESS));
        assert!(!side_valid(sync::NONE, UAV));
        assert!(!side_valid(sync::ALL_SHADING, access::NO_ACCESS));
        assert!(!side_valid(sync::ALL_SHADING, UAV | access::NO_ACCESS));
        assert!(!side_valid(sync::SPLIT | sync::ALL_SHADING, UAV));
        // Common before only with common after; never depth writes before.
        assert!(scopes_valid(&scopes(sync::ALL, 0, sync::ALL, 0)));
        assert!(!scopes_valid(&scopes(sync::ALL, 0, sync::ALL_SHADING, SRV)));
        assert!(scopes_valid(&scopes(sync::ALL_SHADING, UAV, sync::ALL, 0)));
        assert!(!scopes_valid(&scopes(sync::DEPTH_STENCIL, access::DEPTH_STENCIL_WRITE, sync::ALL_SHADING, UAV)));
    }

    #[test]
    fn everything_planned_is_valid() {
        let made = super::title::planned();
        assert!(made.len() > 100);
        for s in &made {
            assert!(scopes_valid(s), "{s:x?}");
        }
    }

    #[test]
    fn valid_keeps_what_is_asked_and_only_drops_unmatched_sync() {
        for &(sb, ab) in super::title::SIDES.iter() {
            for &(sa, aa) in super::title::SIDES.iter() {
                let s = scopes(sb, ab, sa, aa);
                let Some(v) = valid(s) else { continue };
                assert!(scopes_valid(&v), "{s:x?} -> {v:x?}");
                if v.access_before == access::COMMON {
                    assert_eq!(v, scopes(sync::ALL, 0, sync::ALL, 0));
                    continue;
                }
                for (asked, made) in [(ab, v.access_before), (aa, v.access_after)] {
                    assert_eq!(made, asked & !access::NO_ACCESS, "{s:x?} -> {v:x?}");
                }
                for (asked, access, made) in [(sb, ab, v.sync_before), (sa, aa, v.sync_after)] {
                    let kept = asked & compatible_syncs(access & !access::NO_ACCESS).unwrap_or(0);
                    assert!(made == sync::ALL || made & kept == kept, "{s:x?} -> {v:x?}");
                }
            }
        }
        // The title's depth-and-shader-read state on a buffer: the depth
        // sync goes with the depth read, which a global barrier leaves out.
        let read = Item::Buffer(buffer(scopes(sync::ALL_SHADING | sync::DEPTH_STENCIL, access::DEPTH_STENCIL_READ | SRV, sync::ALL_SHADING, UAV), 1));
        assert_eq!(
            plan(&[read], true, |_| Texture::Plain),
            Plan::Global(scopes(sync::ALL_SHADING, SRV, sync::ALL_SHADING, UAV))
        );
    }
}

/// On the card (returns early without one that takes enhanced barriers): a
/// chain of compute passes, each adding to what the one before wrote, kept
/// in order by what [`plan`] makes of the title's buffer barrier between
/// them (state 5 to state 5) and, to compare, by the full drain.
#[cfg(all(test, windows))]
mod gpu {
    use super::*;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
    use windows::Win32::Graphics::Dxgi::*;
    use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
    use windows::core::Interface;

    const SOURCE: &str = r#"
        #define ROOT "UAV(u0)"
        RWStructuredBuffer<uint> b : register(u0);
        [RootSignature(ROOT)]
        [numthreads(64, 1, 1)]
        void main(uint i : SV_DispatchThreadID) {
            uint v = b[i];
            uint w = v ^ i;
            // Enough work that passes left unordered overlap (kept: stored
            // past the counters).
            [loop] for (uint k = 0; k < 256; k++) { w = w * 1664525u + 1013904223u; }
            b[i] = v + 1;
            b[i + 262144] = w;
        }
    "#;
    const ELEMENTS: u32 = 1 << 18;
    const PASSES: u32 = 200;

    fn buffer(device: &ID3D12Device, bytes: u64, heap: D3D12_HEAP_TYPE, flags: D3D12_RESOURCE_FLAGS) -> ID3D12Resource {
        let mut out: Option<ID3D12Resource> = None;
        let state = if heap == D3D12_HEAP_TYPE_READBACK { D3D12_RESOURCE_STATE_COPY_DEST } else { D3D12_RESOURCE_STATE_COMMON };
        // SAFETY: plain creation.
        unsafe {
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: bytes,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        Format: DXGI_FORMAT_UNKNOWN,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        Flags: flags,
                        ..Default::default()
                    },
                    state,
                    None,
                    &mut out,
                )
                .unwrap();
        }
        out.unwrap()
    }

    #[test]
    fn a_planned_global_barrier_orders_compute_passes() {
        let Ok(code) = crate::host::compile(SOURCE, windows::core::s!("main"), windows::core::s!("cs_5_1")) else {
            return;
        };
        // SAFETY: objects of our own device, used on this thread; each list
        // is waited for before anything is read or released.
        unsafe {
            let mut device: Option<ID3D12Device> = None;
            if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).is_err() {
                return;
            }
            let Some(device) = device else { return };
            let software = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
                .and_then(|f| f.EnumAdapterByLuid::<IDXGIAdapter1>(device.GetAdapterLuid()))
                .and_then(|a| a.GetDesc1())
                .map_or(true, |d| d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0);
            let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
            let enhanced = device
                .CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS12,
                    (&raw mut o).cast(),
                    size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS12>() as u32,
                )
                .is_ok()
                && o.EnhancedBarriersSupported.as_bool();
            if software || !enhanced {
                return;
            }
            // What the title's barrier between two compute passes becomes.
            let title = Item::Buffer(BufferBarrier {
                scopes: Scopes {
                    sync_before: sync::ALL_SHADING,
                    sync_after: sync::ALL_SHADING,
                    access_before: access::UNORDERED_ACCESS,
                    access_after: access::UNORDERED_ACCESS,
                },
                resource: 1 as This,
                offset: 0,
                size: u64::MAX,
            });
            let Plan::Global(s) = plan(&[title], true, |_| Texture::Missing) else {
                panic!("one global barrier");
            };
            let global = D3D12_GLOBAL_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC(s.sync_before as i32),
                SyncAfter: D3D12_BARRIER_SYNC(s.sync_after as i32),
                AccessBefore: D3D12_BARRIER_ACCESS(s.access_before as i32),
                AccessAfter: D3D12_BARRIER_ACCESS(s.access_after as i32),
            };

            let root: ID3D12RootSignature = device.CreateRootSignature(0, &code).unwrap();
            let pso: ID3D12PipelineState = device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                    ..Default::default()
                })
                .unwrap();
            let bytes = u64::from(ELEMENTS) * 4;
            let words = buffer(&device, 2 * bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
            let back = buffer(&device, 2 * bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE);
            let stamps_back = buffer(&device, 16, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE);
            let mut stamps: Option<ID3D12QueryHeap> = None;
            device
                .CreateQueryHeap(
                    &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: 2, NodeMask: 0 },
                    &mut stamps,
                )
                .unwrap();
            let stamps = stamps.unwrap();
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .unwrap();
            let frequency = queue.GetTimestampFrequency().unwrap() as f64;
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let event = CreateEventW(None, false, false, None).unwrap();
            let read = |r: &ID3D12Resource, len: usize| -> Vec<u8> {
                let mut p = std::ptr::null_mut();
                r.Map(0, None, Some(&mut p)).unwrap();
                let v = std::slice::from_raw_parts(p.cast::<u8>(), len).to_vec();
                r.Unmap(0, None);
                v
            };

            // Each pass adds 1 to every word: with the passes kept in order
            // every word grows by the number of passes.
            let run = |precise: bool, round: u64| -> (Vec<u32>, f64) {
                let allocator: ID3D12CommandAllocator =
                    device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
                let list: ID3D12GraphicsCommandList =
                    device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, &pso).unwrap();
                let rec = crate::host::rec::Rec::new(list.clone());
                list.SetComputeRootSignature(&root);
                list.SetComputeRootUnorderedAccessView(0, words.GetGPUVirtualAddress());
                list.EndQuery(&stamps, D3D12_QUERY_TYPE_TIMESTAMP, 0);
                for pass in 0..PASSES {
                    if pass > 0 {
                        if precise {
                            assert!(rec.global(&global), "the list takes enhanced barriers");
                        } else {
                            rec.barriers(&[D3D12_RESOURCE_BARRIER {
                                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                                    UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                                        pResource: std::mem::ManuallyDrop::new(None),
                                    }),
                                },
                            }]);
                        }
                    }
                    list.Dispatch(ELEMENTS / 64, 1, 1);
                }
                list.EndQuery(&stamps, D3D12_QUERY_TYPE_TIMESTAMP, 1);
                list.ResolveQueryData(&stamps, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, &stamps_back, 0);
                assert!(rec.global(&D3D12_GLOBAL_BARRIER {
                    SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                    SyncAfter: D3D12_BARRIER_SYNC_COPY,
                    AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    AccessAfter: D3D12_BARRIER_ACCESS_COPY_SOURCE,
                }));
                list.CopyResource(&back, &words);
                list.Close().unwrap();
                queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
                queue.Signal(&fence, round).unwrap();
                fence.SetEventOnCompletion(round, event).unwrap();
                WaitForSingleObject(event, INFINITE);
                assert!(device.GetDeviceRemovedReason().is_ok(), "the device lives");
                let values: Vec<u32> = read(&back, bytes as usize)
                    .chunks_exact(4)
                    .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                let t: Vec<u64> = read(&stamps_back, 16)
                    .chunks_exact(8)
                    .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                (values, t[1].wrapping_sub(t[0]) as f64 / frequency * 1e3)
            };
            // (A committed buffer starts as zeros.)
            let (first, precise_ms) = run(true, 1);
            assert!(first.iter().all(|&w| w == PASSES), "every pass saw the one before");
            let (second, drain_ms) = run(false, 2);
            assert!(second.iter().all(|&w| w == 2 * PASSES));
            let (third, again_ms) = run(true, 3);
            assert!(third.iter().all(|&w| w == 3 * PASSES));
            eprintln!(
                "{PASSES} dependent compute passes: {precise_ms:.3} ms with the planned global barrier ({again_ms:.3} again), {drain_ms:.3} ms with full drains"
            );
        }
    }

    /// Every global barrier the plan makes of the title's barriers (each
    /// pair of its states, as buffer, texture and global barriers, and its
    /// merged global barriers, alone and two by two) is one the runtime
    /// takes: the list closes.
    #[test]
    fn every_planned_global_barrier_closes() {
        // SAFETY: objects of our own device; nothing runs.
        unsafe {
            let mut device: Option<ID3D12Device> = None;
            if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).is_err() {
                return;
            }
            let Some(device) = device else { return };
            let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
            let enhanced = device
                .CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS12,
                    (&raw mut o).cast(),
                    size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS12>() as u32,
                )
                .is_ok()
                && o.EnhancedBarriersSupported.as_bool();
            if !enhanced {
                return;
            }
            let allocator: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            // (A list that did not close cannot be reset: one each.)
            let closes = |s: &Scopes| -> bool {
                let list: ID3D12GraphicsCommandList7 = device
                    .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                    .unwrap();
                let barrier = [D3D12_GLOBAL_BARRIER {
                    SyncBefore: D3D12_BARRIER_SYNC(s.sync_before as i32),
                    SyncAfter: D3D12_BARRIER_SYNC(s.sync_after as i32),
                    AccessBefore: D3D12_BARRIER_ACCESS(s.access_before as i32),
                    AccessAfter: D3D12_BARRIER_ACCESS(s.access_after as i32),
                }];
                list.Barrier(&[D3D12_BARRIER_GROUP {
                    Type: D3D12_BARRIER_TYPE_GLOBAL,
                    NumBarriers: 1,
                    Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: barrier.as_ptr() },
                }]);
                list.Close().is_ok()
            };
            let made = super::title::planned();
            let refused: Vec<String> = made.iter().filter(|s| !closes(s)).map(|s| format!("{s:x?}")).collect();
            eprintln!("{} global barriers planned, {} refused", made.len(), refused.len());
            assert!(refused.is_empty(), "refused: {refused:#?}");
            // And what the sanitizer passes of anything at all.
            let mut wild = 0;
            for &(sb, ab) in super::title::SIDES.iter() {
                for &(sa, aa) in super::title::SIDES.iter() {
                    let s = Scopes { sync_before: sb, sync_after: sa, access_before: ab, access_after: aa };
                    if let Some(v) = valid(s) {
                        wild += 1;
                        assert!(closes(&v), "sanitized {s:x?} into {v:x?}, refused");
                    }
                }
            }
            eprintln!("{wild} sanitized barriers taken");
        }
    }

    #[test]
    fn depth_after_state_maps_allowed_reads_or_common_and_rejects_others() {
        assert_eq!(depth_after_state(access::SHADER_RESOURCE, sync::ALL_SHADING), Some(0x40 | 0x80));
        assert_eq!(depth_after_state(access::DEPTH_STENCIL_READ, sync::DEPTH_STENCIL), Some(0x20));
        assert_eq!(
            depth_after_state(access::DEPTH_STENCIL_READ | access::SHADER_RESOURCE, sync::ALL_SHADING),
            Some(0x20 | 0x40 | 0x80)
        );
        assert_eq!(depth_after_state(access::COPY_SOURCE, sync::COPY), Some(0x800));
        assert_eq!(depth_after_state(access::COMMON, sync::ALL), Some(0));
        assert_eq!(depth_after_state(access::COMMON, sync::NONE), None);
        for bad in [
            access::NO_ACCESS,
            access::UNORDERED_ACCESS,
            access::DEPTH_STENCIL_WRITE,
            access::RENDER_TARGET,
            access::COPY_DEST,
            access::SHADER_RESOURCE | access::NO_ACCESS,
            access::SHADER_RESOURCE | access::UNORDERED_ACCESS,
        ] {
            assert_eq!(depth_after_state(bad, sync::ALL), None, "unexpected mapping for {bad:#x}");
        }
    }

    #[test]
    fn strip_depth_write_avoids_target_drain_and_preserves_companion_or_other_writes() {
        let depth_item = Item::Texture(TextureBarrier {
            scopes: Scopes {
                sync_before: sync::DEPTH_STENCIL,
                sync_after: sync::COMPUTE_SHADING,
                access_before: access::DEPTH_STENCIL_WRITE,
                access_after: access::SHADER_RESOURCE,
            },
            layout_before: 0,
            layout_after: 0,
            resource: 1 as This,
            subresources: [0; 6],
            flags: 0,
        });
        assert_eq!(
            plan_with_info(&[depth_item], true, true, |_| Texture::Plain),
            (Plan::Drain(Why::Target), false)
        );

        let Item::Texture(mut stripped_tb) = depth_item else { unreachable!() };
        stripped_tb.scopes = strip_depth_write(stripped_tb.scopes);
        assert_eq!(stripped_tb.scopes.sync_before, sync::NONE);
        assert_eq!(stripped_tb.scopes.access_before, access::NO_ACCESS);
        let stripped_item = Item::Texture(stripped_tb);
        assert_eq!(
            plan_with_info(&[stripped_item], true, true, |_| Texture::Plain),
            (Plan::Nothing, false)
        );

        let depth_common = Item::Texture(TextureBarrier {
            scopes: Scopes {
                sync_before: sync::DEPTH_STENCIL,
                sync_after: sync::ALL,
                access_before: access::DEPTH_STENCIL_WRITE,
                access_after: access::COMMON,
            },
            layout_before: 0,
            layout_after: 0,
            resource: 1 as This,
            subresources: [0; 6],
            flags: 0,
        });
        let Item::Texture(mut stripped_common) = depth_common else { unreachable!() };
        stripped_common.scopes = strip_depth_write(stripped_common.scopes);
        assert_eq!(
            plan_with_info(&[Item::Texture(stripped_common)], true, true, |_| Texture::Plain),
            (Plan::Nothing, false)
        );

        let companion = Item::Buffer(BufferBarrier {
            scopes: Scopes {
                sync_before: sync::COMPUTE_SHADING,
                sync_after: sync::PIXEL_SHADING,
                access_before: access::UNORDERED_ACCESS,
                access_after: access::SHADER_RESOURCE,
            },
            resource: 2 as This,
            offset: 0,
            size: u64::MAX,
        });
        let (with_companion, _) = plan_with_info(&[stripped_item, companion], true, true, |_| Texture::Plain);
        assert!(matches!(with_companion, Plan::Global(_)), "got {with_companion:?}");

        let mixed = strip_depth_write(Scopes {
            sync_before: sync::DEPTH_STENCIL | sync::RENDER_TARGET,
            sync_after: sync::PIXEL_SHADING,
            access_before: access::DEPTH_STENCIL_WRITE | access::RENDER_TARGET,
            access_after: access::SHADER_RESOURCE,
        });
        assert_eq!(mixed.sync_before, sync::RENDER_TARGET);
        assert_eq!(mixed.access_before, access::RENDER_TARGET);
    }

    #[test]
    fn strip_uav_write_clears_single_or_combined_access() {
        let pure_uav = Item::Texture(TextureBarrier {
            scopes: Scopes {
                sync_before: sync::COMPUTE_SHADING,
                sync_after: sync::COMPUTE_SHADING,
                access_before: access::UNORDERED_ACCESS,
                access_after: access::SHADER_RESOURCE,
            },
            layout_before: 0,
            layout_after: 0,
            resource: 1 as This,
            subresources: [0; 6],
            flags: 0,
        });
        let Item::Texture(mut stripped_tb) = pure_uav else { unreachable!() };
        stripped_tb.scopes = strip_uav_write(stripped_tb.scopes);
        assert_eq!(stripped_tb.scopes.sync_before, sync::NONE);
        assert_eq!(stripped_tb.scopes.access_before, access::NO_ACCESS);
        assert_eq!(
            plan_with_info(&[Item::Texture(stripped_tb)], true, true, |_| Texture::Plain),
            (Plan::Nothing, false)
        );

        let mixed = strip_uav_write(Scopes {
            sync_before: sync::COMPUTE_SHADING | sync::RENDER_TARGET,
            sync_after: sync::PIXEL_SHADING,
            access_before: access::UNORDERED_ACCESS | access::RENDER_TARGET,
            access_after: access::SHADER_RESOURCE,
        });
        assert_eq!(mixed.sync_before, sync::COMPUTE_SHADING | sync::RENDER_TARGET);
        assert_eq!(mixed.access_before, access::RENDER_TARGET);
    }
}

/// The title's tables (title+0x4e3a780 sync, +0x4e3a820 access, both for
/// either value of their extra argument), and what the plan makes of them.
#[cfg(test)]
mod title {
    use super::*;

    pub(super) fn sync(state: u32, p: bool) -> u32 {
        match state {
            1 | 5 | 7 | 0xb => 0x1000,
            2 => 0x80 | if p { 8 } else { 0 },
            6 => 0x800,
            8 => 4,
            9 => 8,
            10 => 0x1004,
            0xe | 0x1d => 0x40,
            0xf..=0x12 | 0x1e => 0x20,
            0x13 => 0x1020,
            0x14 => if p { 0x20 } else { 0x1000 },
            0x15 => if p { 0x1000 } else { 0x20 },
            0x16 | 0x1c => 0,
            0x17 => 0x10,
            0x18..=0x1b => 0x200,
            0x20 | 0x21 => 0x400,
            _ => 1,
        }
    }

    pub(super) fn access(state: u32, p: bool) -> u32 {
        match state {
            1 | 2 => 0x80,
            5 => 0x10,
            6 => 0x200,
            7 => 2,
            8 => 4,
            9 => 1,
            10 => 0x84,
            0xb => 0x81,
            0xe | 0x1d => 8,
            0xf | 0x1e => 0x20,
            0x10 => 0x40,
            0x11 => if p { 0x20 } else { 0x40 },
            0x12 => if p { 0x40 } else { 0x20 },
            0x13 => 0xc0,
            0x14 => if p { 0x20 } else { 0xc0 },
            0x15 => if p { 0xc0 } else { 0x20 },
            0x16 | 0x1c => 0x8000_0000,
            0x17 => 0x10000,
            0x18 | 0x1a => 0x800,
            0x19 | 0x1b => 0x400,
            0x20 => 0x2000,
            0x21 => 0x1000,
            _ => 0,
        }
    }

    /// Every (sync, access) the title gives one side of a barrier.
    pub(super) fn sides() -> Vec<(u32, u32)> {
        let mut out = Vec::new();
        for state in 0..0x24 {
            for (ps, pa) in [(false, false), (true, true), (false, true), (true, false)] {
                let side = (sync(state, ps), access(state, pa));
                if !out.contains(&side) {
                    out.push(side);
                }
            }
        }
        out
    }

    /// A spread of sides, valid or not, for the sanitizer.
    pub(super) const SIDES: [(u32, u32); 16] = [
        (0, 0x8000_0000),
        (0, 0),
        (1, 0),
        (0x1000, 0x10),
        (0x20, 0xc0),
        (0x1000, 0xc0),
        (0x40, 0x88),
        (0x800, 0x210),
        (0x200, 0xc00),
        (0x400, 0x3000),
        (0x10, 0x10000),
        (0x4, 0x5),
        (0x8, 0x103),
        (0x8000, 0x10),
        (0x80, 0x8000_0010),
        (0x1001, 0x1),
    ];

    /// The title's barriers: every pair of sides, and global barriers
    /// merged two by two (title+0x36550 ors them).
    pub(super) fn items() -> Vec<Item> {
        let sides = sides();
        let mut out = Vec::new();
        for &(sb, ab) in &sides {
            for &(sa, aa) in &sides {
                let s = Scopes { sync_before: sb, sync_after: sa, access_before: ab, access_after: aa };
                out.push(Item::Buffer(BufferBarrier { scopes: s, resource: 1 as This, offset: 0, size: u64::MAX }));
                out.push(Item::Texture(TextureBarrier {
                    scopes: s,
                    layout_before: 0,
                    layout_after: 0,
                    resource: 2 as This,
                    subresources: [0, 1, 0, 1, 0, 1],
                    flags: 0,
                }));
                out.push(Item::Global(s));
            }
        }
        out
    }

    /// Every global barrier the plan makes of [`items`], alone, merged as
    /// the title merges, and two by two.
    pub(super) fn planned() -> Vec<Scopes> {
        fn add(made: &mut Vec<Scopes>, p: Plan) -> bool {
            match p {
                Plan::Global(s) => {
                    if !made.contains(&s) {
                        made.push(s);
                    }
                    true
                }
                _ => false,
            }
        }
        let mut made: Vec<Scopes> = Vec::new();
        let items = items();
        let mut useful = Vec::new();
        for item in &items {
            if add(&mut made, plan(std::slice::from_ref(item), true, |_| Texture::Plain)) {
                useful.push(*item);
            }
            // With target writes before in the barrier (VICTORY_TARGET_BARRIERS).
            if add(&mut made, plan_with(std::slice::from_ref(item), true, true, |_| Texture::Plain)) {
                useful.push(*item);
            }
        }
        let globals: Vec<Scopes> = items
            .iter()
            .filter_map(|i| if let Item::Global(s) = i { Some(*s) } else { None })
            .collect();
        for (i, a) in globals.iter().enumerate().step_by(7) {
            for b in globals.iter().skip(i).step_by(5) {
                let merged = Scopes {
                    sync_before: a.sync_before | b.sync_before,
                    sync_after: a.sync_after | b.sync_after,
                    access_before: a.access_before | b.access_before,
                    access_after: a.access_after | b.access_after,
                };
                add(&mut made, plan(&[Item::Global(merged)], true, |_| Texture::Plain));
            }
        }
        for (i, a) in useful.iter().enumerate().step_by(3) {
            for b in useful.iter().skip(i).step_by(11) {
                add(&mut made, plan(&[*a, *b], true, |_| Texture::Plain));
                add(&mut made, plan_with(&[*a, *b], true, true, |_| Texture::Plain));
            }
        }
        made
    }
}
