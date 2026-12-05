//! Host descriptor heaps behind the title's shader-visible heaps (decision
//! 0007, step 3). Translated shaders index the heaps directly at the
//! title's descriptor positions, so each host heap keeps the title heap's
//! order: slot `i` is made from what the title wrote at slot `i`, when it
//! writes it (view creation and descriptor copies) and again when a draw
//! reads it through a table and finds the slot changed.

use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::{VIEW_TAG, View, view_at};
use crate::host::host;

/// A set of a heap's slots, a bit for each: no lock (a pass that went through
/// a set of 70,000 under its lock kept everyone who writes slots waiting for
/// 5 ms of a frame, timeline thin-6).
struct Slots(Vec<std::sync::atomic::AtomicU64>);

impl Slots {
    fn new(count: usize) -> Self {
        let mut bits = Vec::new();
        bits.resize_with(count.div_ceil(64), Default::default);
        Slots(bits)
    }

    fn put(&self, slot: u32) {
        if let Some(bits) = self.0.get(slot as usize / 64) {
            let bit = 1 << (slot % 64);
            // (Read first: set already, nearly always, and a write of the
            // word from every thread that makes slots near it is a line
            // they all pass between them.)
            if bits.load(std::sync::atomic::Ordering::Acquire) & bit == 0 {
                bits.fetch_or(bit, std::sync::atomic::Ordering::AcqRel);
            }
        }
    }

    /// Whether it was there.
    fn remove(&self, slot: u32) -> bool {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        let bit = 1 << (slot % 64);
        self.0.get(slot as usize / 64).is_some_and(|bits| {
            bits.load(Acquire) & bit != 0 && bits.fetch_and(!bit, AcqRel) & bit != 0
        })
    }

    fn of(n: usize, mut bits: u64, out: &mut Vec<u32>) {
        while bits != 0 {
            out.push(n as u32 * 64 + bits.trailing_zeros());
            bits &= bits - 1;
        }
    }

    /// The set slots selected by the same mask in each 64-slot word, in order.
    fn all(&self, mask: u64) -> Vec<u32> {
        let mut out = Vec::new();
        for (n, bits) in self.0.iter().enumerate() {
            Self::of(n, bits.load(std::sync::atomic::Ordering::Acquire) & mask, &mut out);
        }
        out
    }

    /// One part of a round-robin scan. The pattern repeats at every word boundary.
    fn part<const PARTS: u32>(&self, part: u32) -> Vec<u32> {
        const { assert!(PARTS > 0 && u64::BITS % PARTS == 0) };
        if part >= PARTS {
            return Vec::new();
        }
        let mask = (part..u64::BITS)
            .step_by(PARTS as usize)
            .fold(0, |mask, bit| mask | (1 << bit));
        self.all(mask)
    }

    /// All of them, and none is left.
    fn take(&self) -> Vec<u32> {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        let mut out = Vec::new();
        for (n, bits) in self.0.iter().enumerate() {
            if bits.load(Acquire) != 0 {
                Self::of(n, bits.swap(0, AcqRel), &mut out);
            }
        }
        out
    }
}

/// The record each slot of a heap was last made from, and a lock for every
/// few thousandth of the slots: whoever makes a slot holds its lock, and no
/// other.
///
/// One lock for the heap was what everything of a frame waited for once the
/// lists were translated by threads of ours: half of what those did, two
/// thirds of the heaps' records and half of the pass over the buffer views
/// (profile thin-2).
struct Made {
    keys: Vec<std::sync::atomic::AtomicU64>,
    /// The locks, every `spread`th of them used.
    locks: Box<[Mutex<()>]>,
    /// log2 of the locks used.
    bits: u32,
    spread: usize,
}

impl Made {
    const LOCKS: u32 = 14;
    /// Locks on lines of their own, at most (fewer for a heap of fewer slots).
    const PADDED: u32 = 14;

    fn new(count: usize) -> Self {
        let mut keys = Vec::new();
        keys.resize_with(count, Default::default);
        // Each lock on lines of its own (`VICTORY_MADE_PADDED`, on; `0`:
        // 16,384 locks of two bytes side by side, as before). Packed, 32
        // locks shared a line: in a profile while driving, taking and letting
        // go of them was 4 % of the translating threads' time, the line taken
        // away while the lock was held (a slot is made under it) by threads
        // taking its neighbours. 128 bytes apart: the cores fetch lines in
        // pairs.
        let (bits, spread) = if crate::toggled!("VICTORY_MADE_PADDED") {
            (count.next_power_of_two().trailing_zeros().clamp(6, Self::PADDED), 128 / size_of::<Mutex<()>>().max(1))
        } else {
            (Self::LOCKS, 1)
        };
        let locks = (0..(1usize << bits) * spread).map(|_| Mutex::new(())).collect();
        Made { keys, locks, bits, spread }
    }

    /// The lock slot `index` is made under. Neighbours have different ones,
    /// and so have the slots that threads which go through parts of a heap in
    /// step are at (with one of 512 by the slot's lowest bits, they stood 2 to
    /// 4 ms a frame of each in each other's way, run b5-small).
    fn lock(&self, index: u32) -> std::sync::MutexGuard<'_, ()> {
        let lock = index.wrapping_mul(0x9E37_79B1) as usize >> (32 - self.bits);
        crate::list::thin::locked(&self.locks[lock * self.spread], crate::list::thin::Cost::Slot)
    }

    fn get(&self, index: u32) -> Option<u64> {
        Some(self.keys.get(index as usize)?.load(std::sync::atomic::Ordering::Acquire))
    }

    /// Under the slot's lock.
    fn set(&self, index: u32, key: u64) {
        if let Some(k) = self.keys.get(index as usize) {
            k.store(key, std::sync::atomic::Ordering::Release);
        }
    }
}

pub(crate) struct HostHeap {
    pub(crate) buffer_sweep: Mutex<crate::draw::BufferSweep>,
    pub(crate) buffer_frame: std::sync::atomic::AtomicU64,
    /// Slots the texture pass beside the lists left to them
    /// (`crate::host::aside::textures_switch`).
    pub(crate) handed: Mutex<crate::host::aside::Handed>,
    pub(crate) heap: ID3D12DescriptorHeap,
    cpu: usize,
    gpu_start: u64,
    step: u32,
    /// Slots mirroring the title's; view heaps have `dynamic` more.
    count: u32,
    /// Dynamic slots past `count`: [`DYNAMIC`] in view heaps, none in
    /// sampler heaps. (Upstream falls back to 2^16 on a capped host heap;
    /// ours keeps 2^18 there: 2^16 and 2^17 both ran out in this title.)
    dynamic: u32,
    sampler: bool,
    /// Where the raw twins of the title's slots start
    /// (`victory_shader::emit::raw_views`; 0: there are none), and which of
    /// them are not null.
    raw: u32,
    twins: Vec<std::sync::atomic::AtomicBool>,
    /// When each slot was written last (with `crate::book`; else empty).
    #[cfg(feature = "diagnostics")]
    written: Vec<std::sync::atomic::AtomicU32>,
    /// The record (view index and generation) each slot was last made from.
    made: Made,
    /// The same for a slot whose descriptor is made and stays (else 0): what
    /// [`HostHeap::mirror`] asks first, without the lock. Changed under it.
    quick: Vec<std::sync::atomic::AtomicU64>,
    /// The records of the title's heap as the pass over records copied in
    /// as bytes last saw them ([`Copied::changes`]). Made on first
    /// use.
    copied: Mutex<Vec<u8>>,
    /// New ones of them that wait for a draw ([`HostHeap::copied_wait`]),
    /// by the frame they were found in.
    waiting: Mutex<std::collections::VecDeque<(u64, Vec<u32>)>>,
    /// The slots made from a texture whose memory was found away, with what
    /// they were made from and when that was
    /// ([`HostHeap::texture_slot_gone`]).
    away: Mutex<std::collections::HashMap<u32, (u64, u64)>>,
    /// The host resource each slot views, held while the slot does: shaders
    /// index heaps directly, so a slot the title has not rewritten since it
    /// released the resource may still be read, and a freed host resource
    /// read there is a GPU page fault (the console reads stale memory).
    ///
    /// A lock for each slot: one for the heap was what the recording threads
    /// waited for most (5.6 % of their time, profile waits-1: each descriptor
    /// made for a draw takes it, and lets go of what the slot held under it).
    ///
    /// Lock-free since the views threads and translators made slots side by
    /// side (`keep` and `kept_in` a tenth of the views threads' time, 2026-11-27):
    /// each slot holds one reference, as a raw pointer.
    kept: Box<[std::sync::atomic::AtomicPtr<std::ffi::c_void>]>,
    /// Where the search for free dynamic slots starts, per lane (the
    /// threads that translate lists each have their own, [`lane`]; every
    /// other thread the first), and which are taken (by lists not yet reset).
    next: Mutex<([u32; LANES], Vec<bool>)>,
    /// Per chunk of [`CHUNK`] dynamic slots a translating thread took whole
    /// ([`HostHeap::dynamic_chunked`]): the slots it handed out and not got
    /// back, plus one while the thread still takes from it; 0: the chunk is
    /// nobody's (its slots are taken one range at a time, as before).
    chunk_out: Box<[std::sync::atomic::AtomicU32]>,
    /// Per lane ([`lane`]): the chunk it takes from and its next free slot.
    lane_chunks: Box<[LaneChunk]>,
    /// How many dynamic slots are free (changed under `next`'s lock): with
    /// fewer than a table needs, the search is not made. Once the world
    /// had taken them all, every later table of the frame searched every
    /// slot before it was refused.
    free: std::sync::atomic::AtomicU32,
    /// The shortest table that found no run of free slots since slots were
    /// last given back (changed under `next`'s lock; `u32::MAX`: none).
    /// Until something is given back the free runs only shrink, so a table
    /// of that length or longer is refused without the search. Enough
    /// slots were free, but in pieces, and every such table walked the
    /// whole ring before it was refused: 0.33 ms each with 131,072 slots,
    /// 1.0 s of the recording threads in a frame that refused 3,143 (run
    /// 45), under the lock all of them need. (A free run that lies across
    /// the place the search starts from is seen by neither.)
    too_long: std::sync::atomic::AtomicU32,
    /// View heaps: the bytes per element of the buffer view at each title
    /// slot, for shaders that pick a buffer by an index they compute
    /// (`victory_shader::emit::SLOT_STRIDES`): an upload buffer of
    /// `SLOT_STRIDES_COUNT` dwords, its GPU address and its mapping.
    strides: Option<(ID3D12Resource, u64, usize)>,
    /// RAM shadow of title-slot entries in `strides` (`stride_kind`,
    /// `address`, `size`) so unchanged fields skip scattered WC
    /// `write_volatile` flushes across 0 / 8 MiB / 24 MiB offsets.
    title_meta: Box<[(std::sync::atomic::AtomicU32, std::sync::atomic::AtomicU64, std::sync::atomic::AtomicU32)]>,
    /// Per dynamic slot, its entry in the table of view sizes
    /// ([`HostHeap::size_is`]): the table is memory the CPU only writes, and
    /// most slots are made again with a view of the same size.
    sizes: Vec<std::sync::atomic::AtomicU32>,
    /// Title slots holding buffer views. Such a view gets its host slot
    /// (and its memory a host copy) only when something reads it: a draw
    /// through a table, or [`HostHeap::buffer_slots`] for shaders that pick
    /// buffers from the whole heap.
    buffers: Slots,
    /// Of those and of the slots that left the set: the ones written since
    /// [`HostHeap::buffer_changes`] last took them.
    changed: Slots,
    /// Title slots holding a view of a texture the title may fill itself (a
    /// placed texture, a texture object), with the frame from which they
    /// are due: such a texture is uploaded when a draw reads it through a
    /// table; one a shader picks by a computed index is brought up to date
    /// from here ([`HostHeap::texture_slots_due`]).
    textures: TextureShards,
    /// Its slots ([`Queued`]).
    queued: std::sync::Arc<Queued>,
    /// Per title slot, the frame (plus one; 0: never) in which a draw last
    /// read it through a table, or made a table it lies in (with
    /// [`TABLED_READ`] set if the draw read it). The draw that
    /// reads such a slot brings its texture up to date itself and the slot
    /// then leaves `textures`; a write of a slot that was a table's within
    /// the last [`TABLED_FRAMES`] frames is due only [`TABLED_GRACE`]
    /// frames later, by when its draw has read it. A title that builds a
    /// table per draw writes thousands of texture views a frame into slots
    /// only tables read (the title: some 2,500 a frame in its
    /// opening cutscene, a few hundred textures over and over), and every
    /// one of them stood in the queue of textures picked by index, ahead
    /// of or behind the ones shaders do pick by index.
    tabled: Vec<std::sync::atomic::AtomicU32>,
    /// Per title slot, the frame (plus one; 0: never) in which a draw last
    /// read it through the title's own table ([`HostHeap::table_reads`]).
    /// Apart from `tabled`, which also holds the slots that only lie in
    /// the span of a table made afresh: a buffer view the title writes
    /// into a slot a draw of the frame read is made as it is written
    /// (`crate::tablewrite`), and the title writes some thousand buffer
    /// views a frame into slots that are a table's by `tabled` alone
    /// (43,000 a second in play-20261205-204004), which no translated
    /// draw waits for.
    table_read: Vec<std::sync::atomic::AtomicU32>,
    /// The title memory each placed texture view of this heap describes,
    /// by slot and by address ([`Spans`]): which slots a newer view of
    /// other memory there makes stale, and which to look at again when the
    /// runtime maps, unmaps or writes memory ([`remapped`]).
    placed: std::sync::Arc<Mutex<Spans>>,
    /// The slots that may be in `placed` (a slot noted there is put here
    /// under its lock, and taken out when it is forgotten there; a slot
    /// another's view made stale stays, which says only "may"): a write of
    /// any other view needs nothing of `placed` ([`spans_quick`]).
    spanned: Slots,
}

/// Whether a slot's write of no placed texture view leaves `placed` alone
/// when the slot is not in it ([`HostHeap::spanned`]; `VICTORY_SPANS_QUICK=0`:
/// its lock is taken for every write, as before).
///
/// Every record the pass over records copied as bytes mirrors went by that
/// one lock of the heap, from six threads, with the title's own threads and
/// the texture passes: 4 of the 16 ms a frame the submitting thread waited
/// for that pass were its threads waiting there (run city4, timeline 113).
/// What is done is the same: forgetting a slot that is not there does
/// nothing.
///
/// Run heapsync-ab3 (A/B in the street): 13,300 of 13,500 such writes a
/// frame left it alone; making views 1.7 ms a frame against 2.4, the pass
/// 11.7-12.0 ms against 13.2-13.8; the picture the same.
/// Since the last frame line: writes that left `placed` alone
/// ([`spans_quick`]), writes that took its lock.
pub(crate) static SPANS_QUICK: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

const fn spans_quick() -> bool {
    true
}

/// The spans of every view heap made ([`HostHeap::placed`]), for the
/// texture code, which has no heap at hand ([`next_start`],
/// [`first_viewed`]).
static PLACED_SPANS: Mutex<Vec<std::sync::Weak<Mutex<Spans>>>> = Mutex::new(Vec::new());

/// Where the next texture placed inside `[start, end)` starts, past the
/// first bytes of the one at `start` ([`HEAD`]): what is there of the
/// texture at `start` ends there, whatever its full size. `None`: no view
/// in a slot shaders pick by index describes memory in that range.
pub(crate) fn next_start(start: u64, end: u64) -> Option<u64> {
    let heaps = PLACED_SPANS.lock().unwrap_or_else(|e| e.into_inner());
    heaps
        .iter()
        .filter_map(std::sync::Weak::upgrade)
        .filter_map(|spans| spans.lock().unwrap_or_else(|e| e.into_inner()).next_start(start, end))
        .min()
}

/// Counts (`crate::late`): whether a slot's view is read from all of
/// `[start, end)`, and whether the memory is of a texture a slot views.
#[cfg(feature = "diagnostics")]
pub(crate) fn views_of(start: u64, end: u64) -> (bool, bool) {
    let heaps = PLACED_SPANS.lock().unwrap_or_else(|e| e.into_inner());
    let mut found = (false, false);
    for spans in heaps.iter().filter_map(std::sync::Weak::upgrade) {
        let spans = spans.lock().unwrap_or_else(|e| e.into_inner());
        for at in spans.overlapping(start, end) {
            // (One that starts there ends the one before it.)
            if at < start && spans.by_start.contains_key(&start) {
                continue;
            }
            let Some((_, slots)) = spans.by_start.get(&at) else { continue };
            found.1 |= !slots.is_empty();
            found.0 |= at <= start && slots.iter().any(|slot| spans.first.get(slot).is_some_and(|&(_, held)| held >= end));
        }
    }
    found
}

/// The lowest level that a view of the placed texture at `start` shows,
/// over the slots shaders pick by index that hold one now. The title
/// views a texture from the first level it holds. `None`: no such slot.
pub(crate) fn first_viewed(start: u64) -> Option<u32> {
    let heaps = PLACED_SPANS.lock().unwrap_or_else(|e| e.into_inner());
    heaps
        .iter()
        .filter_map(std::sync::Weak::upgrade)
        .filter_map(|spans| spans.lock().unwrap_or_else(|e| e.into_inner()).first_viewed(start))
        .min()
}

/// Levels on demand (`crate::tiles`): where the placed textures start
/// whose first level with memory changed since a texture pass last took
/// them ([`HostHeap::texture_views_remade`]).
static RESHOWN: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// The first level with memory of the placed texture at `start` changed:
/// its slots are made again at the next texture pass.
pub(crate) fn levels_changed(start: u64) {
    RESHOWN.lock().unwrap_or_else(|e| e.into_inner()).push(start);
}

/// [`levels_changed`] once the submissions begun so far (that of the list
/// whose step calls this among them) have run.
pub(crate) fn levels_changed_after(start: u64) {
    let after = crate::host::submissions().0;
    RESHOWN_AFTER.lock().unwrap_or_else(|e| e.into_inner()).push((after, start, None));
}

/// Updates the partial-mip clamp on `resource` to `whole` and triggers
/// [`levels_changed`] only once the submissions begun so far have finished on
/// the GPU, avoiding any 1-frame flash of unuploaded top mips.
pub(crate) fn levels_unclamp_after(resource: usize, start: u64, whole: u32) {
    let after = crate::host::submissions().0;
    RESHOWN_AFTER.lock().unwrap_or_else(|e| e.into_inner()).push((after, start, Some((resource, whole))));
}

static RESHOWN_AFTER: Mutex<Vec<(u64, u64, Option<(usize, u32)>)>> = Mutex::new(Vec::new());

/// Slots that show a placed texture from another level than the title's view
/// in them says now, and are made from that view when the upload it needs
/// has run ([`HostHeap::texture_slot_flip`]).
struct Flip {
    /// The submission to wait for.
    after: u64,
    /// The heap (its address), the slot, where its record is and which
    /// record it was.
    heap: usize,
    index: u32,
    handle: u64,
    key: u64,
    /// The frame it was asked in, of a slot that shows nothing of the
    /// texture until then ([`HostHeap::texture_slot_show_after`]).
    late: Option<u64>,
    /// When it was asked (`crate::host::now_ms`), for `crate::texlate`.
    asked: u64,
}

/// Whether a title slot shows a texture that is new to it only once the
/// submission with its upload has finished (`VICTORY_SHOW_AFTER=1`; off).
/// Shown at once, the lists already on the card read it by index while it is
/// made: all three losses whose report had the address book (n08, n11, n15)
/// were page faults in a texture made and shown in the last tenth of a
/// second.
pub(crate) const fn show_after() -> bool {
    true
}

pub(crate) const fn show_new_later() -> bool {
    true
}

/// Slots [`show_new_later`] holds back now: heap, slot, record.
static NEW_PENDING: std::sync::LazyLock<Mutex<std::collections::HashSet<(usize, u32, u64)>>> =
    std::sync::LazyLock::new(Default::default);

/// Slots held back by [`show_new_later`] since the start.
pub(crate) static NEW_LATER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The submissions begun when the host texture `view` shows was made, if
/// one begun before that may still run ([`crate::pool::begun_before`]). The
/// host texture is made here if it is not yet, as [`make`] would.
fn begun_before(view: &View) -> Option<u64> {
    // (Resolved first: the texture made here, a moment ago, is the case.)
    let shader = match view {
        View::Placed(false, resource, _) if resource[0] != 1 => placed_texture(view)?,
        View::Shader(..) => view.clone(),
        _ => return None,
    };
    let View::Shader(resource, _) = shader else {
        return None;
    };
    let texture = crate::resource::host_resource(resource as crate::object::This)?;
    crate::pool::begun_before(texture)
}

/// Slots shown late ([`show_after`]), the frames they waited, the longest;
/// those that were given the neutral texture meanwhile; those not shown any
/// more when their time came.
static LATE: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// What a texture slot showed before its last write: its record (0: null or
/// the neutral texture), when (ms), and the submissions begun and finished.
#[cfg(feature = "diagnostics")]
type BeforeEntry = (u64, u64, (u64, u64), &'static str);

#[cfg(feature = "diagnostics")]
const BEFORE_SHARDS: usize = 64;

#[cfg(feature = "diagnostics")]
#[repr(align(64))]
struct BeforeShard(
    Mutex<Option<std::collections::HashMap<u32, BeforeEntry, std::hash::BuildHasherDefault<crate::host::AddressHash>>>>,
);

#[cfg(feature = "diagnostics")]
static BEFORE: [BeforeShard; BEFORE_SHARDS] = [const { BeforeShard(Mutex::new(None)) }; BEFORE_SHARDS];

#[cfg(feature = "diagnostics")]
#[inline]
fn before_shard(index: u32) -> &'static BeforeShard {
    &BEFORE[(index as usize) & (BEFORE_SHARDS - 1)]
}

#[cfg(feature = "diagnostics")]
thread_local! {
    /// What [`HostHeap::keep_safely`] or [`HostHeap::keep_other`] said last on
    /// this thread, and of which slot.
    static KEEP_SAID: std::cell::RefCell<(u32, String)> = const { std::cell::RefCell::new((u32::MAX, String::new())) };
}

/// For the frame recording: why a slot is kept or not.
#[cfg(feature = "diagnostics")]
fn keep_said(index: u32, what: impl FnOnce() -> String) {
    if crate::flashrec::recording() {
        let what = what();
        KEEP_SAID.with(|s| *s.borrow_mut() = (index, what));
    }
}

/// A texture's view in a few words: where, its size and levels, the first and
/// the count shown, its format.
#[cfg(feature = "diagnostics")]
fn view_said(key: u64) -> String {
    match view_at(key as u32, (key >> 32) as u32) {
        Some(View::Placed(_, r, d)) => format!(
            "{:#x} {}x{} {}/{} format {} view {:x?}",
            placed_address(&d),
            r[4],
            r[6],
            r[7] & 0xffff,
            r[7] >> 16,
            r[8],
            &d[..6]
        ),
        Some(view) => format!("{view:?}").chars().take(120).collect(),
        None => "no view".into(),
    }
}

/// For the frame recording: slot `index`, which showed the texture of `shown`
/// and is written with that of `key`, shows the stand-in now, by `by`.
#[cfg(feature = "diagnostics")]
fn swapped(index: u32, shown: u64, key: u64, by: &str) {
    if !crate::flashrec::recording() || !texture_shown(shown) {
        return;
    }
    let of = |key: u64| view_at(key as u32, (key >> 32) as u32);
    let kin = match (of(shown), of(key)) {
        (Some(a), Some(b)) => match kin(&a, &b) {
            Kin::Same => "same",
            Kin::Moved => "moved",
            Kin::Sized => "sized",
            Kin::Other => "other",
            Kin::None => "none",
        },
        _ => "unknown",
    };
    let why = KEEP_SAID.with(|s| {
        let s = s.borrow();
        if s.0 == index { s.1.clone() } else { "not asked".into() }
    });
    crate::flashrec::note(|| {
        format!(
            "swap slot {index} {by} {kin} room {} keep [{why}] from {} to {}",
            u8::from(crate::resource::room_lately()),
            view_said(shown),
            view_said(key)
        )
    });
}

#[cfg(feature = "diagnostics")]
fn note_before(index: u32, was: u64, by: &'static str) {
    if crate::book::on() {
        let entry = (was, crate::host::coarse_ms(), crate::host::submissions(), by);
        before_shard(index)
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_or_insert_with(Default::default)
            .insert(index, entry);
    }
}

/// Number of array slices in the 2D-array 1x1 gray stand-in texture
/// ([`Stand::FlatArray`]), so `Texture2DArray` stand-ins cover up to 256 slices
/// instead of clamping to 1 (which caused slices >= 1 to sample out-of-bounds
/// black while streaming).
const NEUTRAL_SLICES: u32 = 256;

/// The shapes of the 1x1 gray stand-ins ([`neutral_of`]): a 1-slice 2D texture
/// (for 2D views), six slices of one (cubes and cube arrays), a 1D texture (1D
/// views and their arrays), a 3D texture, and a 256-slice 2D texture array
/// (for 2D array views).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stand {
    Flat = 0,
    Cube = 1,
    Line = 2,
    Volume = 3,
    FlatArray = 4,
}

/// The stand-ins made so far, for [`HostHeap::neutral_census`]: the five
/// shapes with alpha 0.5, then with alpha 1 ([`standin_opaque`]).
static NEUTRALS: [std::sync::OnceLock<Option<ID3D12Resource>>; 10] = [const { std::sync::OnceLock::new() }; 10];

/// Whether the gray stand-in is opaque, alpha 1 (`VICTORY_STANDIN_OPAQUE`,
/// on; `0`: alpha 0.5, as before; A/B-able).
///
/// Leaves, grass and fences are cut out by their textures' alpha: a slot of
/// theirs that shows the stand-in for a frame while its texture is replaced
/// (play-20261128-020321: 190,053 stand-ins given to slots that had shown a
/// texture, gray road patches seen, a class of trees gone for one frame) can
/// leave every tree that reads it out of that frame where their test asks
/// for more than one half. Opaque, they are gray for that frame instead.
const fn standin_opaque() -> bool {
    true
}

/// A 1x1 gray texture of shape `stand`, in the place of one that is not there
/// yet; made at its first use.
fn neutral_of(stand: Stand) -> Option<&'static ID3D12Resource> {
    let opaque = standin_opaque();
    NEUTRALS[stand as usize + 5 * usize::from(opaque)].get_or_init(|| make_neutral(stand, opaque)).as_ref()
}

/// The texel of the stand-in: gray, with alpha 1 if `opaque`, else 0.5.
const fn standin_texel(opaque: bool) -> [u8; 4] {
    [0x80, 0x80, 0x80, if opaque { 0xff } else { 0x80 }]
}

fn make_neutral(stand: Stand, opaque: bool) -> Option<ID3D12Resource> {
    let host = host()?;
    let device = &host.device;
    let (from, data) = host.upload_buffer(256)?;
    let (dimension, slices) = match stand {
        Stand::Flat => (D3D12_RESOURCE_DIMENSION_TEXTURE2D, 1u16),
        Stand::Cube => (D3D12_RESOURCE_DIMENSION_TEXTURE2D, 6),
        Stand::Line => (D3D12_RESOURCE_DIMENSION_TEXTURE1D, 1),
        Stand::Volume => (D3D12_RESOURCE_DIMENSION_TEXTURE3D, 1),
        Stand::FlatArray => (D3D12_RESOURCE_DIMENSION_TEXTURE2D, NEUTRAL_SLICES as u16),
    };
    // SAFETY: the buffer's mapping; plain creation and recording,
    // waited for before what it names goes.
    unsafe {
        for texel in 0..64 {
            std::ptr::copy_nonoverlapping(standin_texel(opaque).as_ptr(), data.add(4 * texel), 4);
        }
        let mut made: Option<ID3D12Resource> = None;
        device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: dimension,
                    Width: 1,
                    Height: 1,
                    DepthOrArraySize: slices,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut made,
            )
            .ok()?;
        let made = made?;
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COPY, ..Default::default() })
            .ok()?;
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY).ok()?;
        let list: ID3D12GraphicsCommandList =
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None).ok()?;
        let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                Width: 1,
                Height: 1,
                Depth: 1,
                RowPitch: 256,
            },
        };
        // Every slice from the same 256 bytes.
        for slice in 0..u32::from(slices) {
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&made),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: slice },
            };
            let source = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&from),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
            };
            list.CopyTextureRegion(&to, 0, 0, 0, &source, None);
        }
        list.Close().ok()?;
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
        queue.ExecuteCommandLists(&[Some(windows::core::Interface::cast(&list).ok()?)]);
        queue.Signal(&fence, 1).ok()?;
        // (Without an event: this waits.)
        fence.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).ok()?;
        Some(made)
    }
}

/// The title's CPU occlusion image (`CS_InitDepthPyramidWithCpuOcclusion3x3`
/// reads it: 128x72 R32_FLOAT, linear depths about 1 to 2,300): a view of
/// it that would be null while its texture waits reads 0, an occluder
/// nearer than anything, and the GPU's occlusion culling then drops most of
/// the scene for that frame (trees, buildings, vehicles gone for a blink).
/// With `VICTORY_OCCLUSION_FAR` (on; the menu) it gets a texture of a depth
/// farther than anything instead: no CPU occluders for that frame. From
/// VIda (Zelbrad/VIda 471c423, its flash watch runs of 2026-11-30); there
/// the stand-in is one texel, here it has the image's size, so that a read
/// by texel index finds the far depth at every texel as a sampled read does.
const OCCLUSION_SIZE: (u64, u32) = (128, 72);
const OCCLUSION_FAR_DEPTH: f32 = 1.0e6;

/// Views of the occlusion image that would have been null, since the start:
/// given the far stand-in, left null.
static OCCLUSION_NULLS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

fn note_occlusion_null(far: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    let n = OCCLUSION_NULLS[usize::from(!far)].fetch_add(1, Relaxed) + 1;
    if n.is_power_of_two() {
        tracing::info!(
            far = OCCLUSION_NULLS[0].load(Relaxed),
            null = OCCLUSION_NULLS[1].load(Relaxed),
            "views of the CPU occlusion image made while its texture was not there: given a far depth, left null (VICTORY_OCCLUSION_FAR)"
        );
    }
}

/// Whether `view` (of host DXGI `format`, view `dimension`) is of the
/// occlusion image: 2D, R32_FLOAT, 128x72.
fn is_occlusion_image(view: &View, format: u32, dimension: u32) -> bool {
    const TEXTURE2D: u32 = 4;
    if dimension != TEXTURE2D || DXGI_FORMAT(format as i32) != DXGI_FORMAT_R32_FLOAT {
        return false;
    }
    let size = match view {
        View::Placed(false, resource, _) if resource[0] != 1 => crate::resource::placed_size(resource),
        View::Shader(resource, _) if *resource != 0 => crate::resource::texture_size(*resource as crate::object::This),
        _ => None,
    };
    size == Some(OCCLUSION_SIZE)
}

static FAR_OCCLUSION: std::sync::OnceLock<Option<ID3D12Resource>> = std::sync::OnceLock::new();

/// The R32_FLOAT texture of [`OCCLUSION_FAR_DEPTH`], of [`OCCLUSION_SIZE`];
/// made at its first use.
fn far_occlusion() -> Option<&'static ID3D12Resource> {
    FAR_OCCLUSION.get_or_init(make_far_occlusion).as_ref()
}

fn make_far_occlusion() -> Option<ID3D12Resource> {
    let host = host()?;
    let device = &host.device;
    let (width, height) = (OCCLUSION_SIZE.0 as u32, OCCLUSION_SIZE.1);
    // (A row of 128 texels is 512 bytes, a multiple of the 256 a row's
    // pitch has to be.)
    let pitch = 4 * width;
    let (from, data) = host.upload_buffer(u64::from(pitch) * u64::from(height))?;
    // SAFETY: the buffer's mapping, of `pitch * height` bytes; plain creation
    // and recording, waited for before it returns (as `make_neutral`).
    unsafe {
        for texel in 0..(width * height) as usize {
            std::ptr::copy_nonoverlapping(OCCLUSION_FAR_DEPTH.to_le_bytes().as_ptr(), data.add(4 * texel), 4);
        }
        let mut made: Option<ID3D12Resource> = None;
        device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: u64::from(width),
                    Height: height,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_R32_FLOAT,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut made,
            )
            .ok()?;
        let made = made?;
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COPY, ..Default::default() })
            .ok()?;
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY).ok()?;
        let list: ID3D12GraphicsCommandList =
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None).ok()?;
        let to = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&made),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        let source = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&from),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT_R32_FLOAT,
                        Width: width,
                        Height: height,
                        Depth: 1,
                        RowPitch: pitch,
                    },
                },
            },
        };
        list.CopyTextureRegion(&to, 0, 0, 0, &source, None);
        list.Close().ok()?;
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
        queue.ExecuteCommandLists(&[Some(windows::core::Interface::cast(&list).ok()?)]);
        queue.Signal(&fence, 1).ok()?;
        // (Without an event: this waits.)
        fence.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).ok()?;
        Some(made)
    }
}

/// Whether a slot written with a view of a texture that is on the card
/// already, whole and as title memory has it, shows it at once
/// (`VICTORY_SHOW_KNOWN`, on; `0`: when the texture pass gets to it, as
/// before; A/B-able).
///
/// A slot written with a placed texture's view was left for the texture
/// pass whatever it views: null, the stand-in or what it showed before, for
/// the frame or more until the pass looked. In
/// play-20261128-164643-fast-softpages the pass made 1,234,675 slots whose
/// memory was there (a mean of 78 ms after they were written, half within
/// 33), and recorded 439,289 uploads for them: two slots in three viewed a
/// texture the card had whole, and showed something else for a frame or two
/// nevertheless. On the console a slot shows what it is written with from
/// the next draw on. (Only of memory the runtime's table of streamed pages
/// shows, `VICTORY_SOFT_PAGES`: its changes are all told.)
const fn show_known() -> bool {
    true
}

/// Since the start, slots written with a placed texture's view that are not
/// a table's: shown at once ([`show_known`]), and left for the pass as the
/// card has no copy with those levels, as its upload has not run (or what
/// it was filled from is not known), as its memory changed since or nothing
/// tells.
pub(crate) static SHOWN_KNOWN: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Whether the stand-in of a view not there yet has the view's dimension
/// for 1D, 3D and cube views too, and integer views read zeros
/// (`VICTORY_NEUTRAL_KINDS`, on; `0`: gray for 2D views and their arrays
/// alone, also when their format is an integer one, and a null view, read as
/// zeros, for the others, as before). A cube or 3D texture not there yet
/// read as black; and an integer view of the gray float texture is a
/// mismatch whose reads the host leaves undefined.
const fn neutral_kinds() -> bool {
    true
}

/// Whether a texture slot that would show nothing while its texture waits
/// shows the gray stand-in instead (`VICTORY_WAIT_STANDIN`, on; `0`: a null
/// view, read as zeros, as before; A/B-able). A slot is left or made null
/// - when it is written with a view whose texture waits: until the texture
///   pass makes it, for as long as the texture's memory is not mapped
///   ([`HostHeap::mirror`]);
/// - when its texture's memory stays away ([`HostHeap::texture_slot_gone`]);
/// - when a newer view placed in its memory makes it stale
///   ([`HostHeap::unmake_stale`]);
/// - when its texture cannot be made, as a title slot or as one of a table
///   made for a draw ([`HostHeap::make_at`]).
///
/// In play-20261128-164643-fast-softpages 400 to 1,255 slots of textures
/// not looked at yet showed nothing at a time, and 3,378 made slots were
/// made null as their memory was found away: sampled, black with alpha 0.
/// Which views keep the null one, and why: [`waits_gray`].
pub(crate) const fn wait_standin() -> bool {
    true
}

/// Whether a slot of `view` that would show nothing shows the gray stand-in
/// ([`wait_standin`]): a view of a texture the title fills. Not
/// - the title's own null view (resource 0): zeros are what it asked for;
/// - a view made before its texture has memory (address 0): the title writes
///   the slot again when the texture has some, and draws nothing with it
///   until then;
/// - a texture the host renders to or writes, not made yet: what nothing was
///   rendered into reads as zeros, and passes that read their own last
///   picture (exposure, history, depth) start from that;
/// - a view whose format is not a picture's ([`gray_fits`]) or that no gray
///   texture has the shape of: [`neutral_for`] says so itself.
fn waits_gray(view: &View) -> bool {
    wait_standin() && is_texture_view(view) && match view {
        View::Placed(_, _, desc) => placed_address(desc) != 0,
        View::Shader(0, _) => false,
        View::Shader(resource, _) => crate::resource::title_fills(*resource as crate::object::This),
        _ => false,
    }
}

/// Whether only views of pictures get the gray stand-in, and data a shader
/// reads as numbers a null view (`VICTORY_STANDIN_PICTURES`, on; `0`: all
/// but integer formats, as before; A/B-able): [`gray_fits`].
fn standin_pictures() -> bool {
    crate::toggled!("VICTORY_STANDIN_PICTURES")
}

/// Whether gray (0.5 in every channel) is a fair stand-in for a texture of
/// DXGI `format` (the host's numbering): colour formats, and the
/// block-compressed ones. Not
/// - 16- and 32-bit float and 16-bit normalized formats of one or two
///   channels, and 32-bit ones of more: heights, distances, depths,
///   look-up tables. Numbers: 0.5 is a value among them like any other. The
///   occlusion image the title's depth pyramid begins with
///   (`CS_InitDepthPyramidWithCpuOcclusion3x3`, 128x72 R32_FLOAT) is one. The
///   depths measured in it are linear, about 1 to 2,300: there neither 0.5
///   nor the null view's 0 is the far plane, both are nearer than anything
///   in it. Zeros are what it read before, and stay;
/// - depth formats as they are read;
/// - signed formats: 0 is their middle (a flat normal), which is what the
///   null view gives.
fn gray_fits(format: u32) -> bool {
    !matches!(
        DXGI_FORMAT(format as i32),
        DXGI_FORMAT_R32G32B32A32_FLOAT
            | DXGI_FORMAT_R32G32B32_FLOAT
            | DXGI_FORMAT_R32G32_FLOAT
            | DXGI_FORMAT_R32_FLOAT
            | DXGI_FORMAT_R16G16_FLOAT
            | DXGI_FORMAT_R16_FLOAT
            | DXGI_FORMAT_R16G16_UNORM
            | DXGI_FORMAT_R16_UNORM
            | DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS
            | DXGI_FORMAT_R24_UNORM_X8_TYPELESS
            | DXGI_FORMAT_D32_FLOAT
            | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
            | DXGI_FORMAT_D24_UNORM_S8_UINT
            | DXGI_FORMAT_D16_UNORM
            | DXGI_FORMAT_R16G16B16A16_SNORM
            | DXGI_FORMAT_R16G16_SNORM
            | DXGI_FORMAT_R16_SNORM
            | DXGI_FORMAT_R8G8B8A8_SNORM
            | DXGI_FORMAT_R8G8_SNORM
            | DXGI_FORMAT_R8_SNORM
            | DXGI_FORMAT_BC4_SNORM
            | DXGI_FORMAT_BC5_SNORM
    )
}

/// Diagnostics: why a slot stopped showing the texture it showed
/// ([`flap_note`]).
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
enum Unshown {
    /// Written with a view that waits (its texture has no host copy yet,
    /// or a buffer view): null, or the stand-in.
    Waits = 0,
    /// The texture pass shows the new view after its upload: the stand-in
    /// meanwhile.
    ShowAfter,
    /// Made while lists sent before may still run: the stand-in until
    /// they have.
    NewLater,
    /// Its texture's memory went away.
    Away,
    /// A view placed in its memory made it stale.
    Stale,
}

/// Diagnostics: whether slots that stop showing a texture are watched for
/// doing so again and again (`VICTORY_WATCH_FLAP=1`).
#[cfg(feature = "diagnostics")]
fn flap_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WATCH_FLAP").is_some_and(|v| v == "1"))
}

/// Diagnostics: per slot (heap, index) that stopped showing a texture since
/// the last line: how often, how often two frames after the time before,
/// why (by [`Unshown`]), the frame of the last time, and the view it showed.
#[cfg(feature = "diagnostics")]
struct Flap {
    times: u32,
    two_apart: u32,
    why: [u32; 5],
    last: u64,
    view: View,
    /// The view it was written with that waited, the last time.
    next: Option<View>,
}

/// Diagnostics: whether `view` counts as a texture for [`flap_note`]: a
/// texture view ([`is_texture_view`]) other than the title's null view
/// (resource 0). Capture-1: the lamp slots 331509 and 331537 were counted
/// 150 times in 300 frames as "stopped showing a texture", but they held
/// the title's null view in one frame and a placed buffer view (511 words of
/// title memory) in the other: a table slot the title uses for buffers, not
/// a texture blinking. A slot written with a buffer view that waits for a
/// draw is no texture waiting either.
#[cfg(feature = "diagnostics")]
fn flap_texture(view: &View) -> bool {
    !matches!(view, View::Shader(0, _)) && is_texture_view(view)
}

/// The slot (`heap`, `index`) whose stop [`flap_note`] just counted was
/// written with `view`, which waits.
#[cfg(feature = "diagnostics")]
fn flap_next(heap: usize, index: u32, view: &View) {
    let mut flaps = FLAPS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(f) = flaps.as_mut().and_then(|f| f.get_mut(&(heap, index))) {
        f.next = Some(view.clone());
    }
}

#[cfg(feature = "diagnostics")]
static FLAPS: Mutex<Option<std::collections::HashMap<(usize, u32), Flap>>> = Mutex::new(None);

/// A slot (`heap`, `index`) stops showing the texture view `view` for `why`.
/// Every 300 frames the slots that did so most often are logged: a lamp's
/// glass or any texture blinking black or gray frame after frame shows as a
/// slot made and unmade over and over, two frames apart.
#[cfg(feature = "diagnostics")]
fn flap_note(heap: usize, index: u32, view: &View, why: Unshown) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static LAST: AtomicU64 = AtomicU64::new(0);
    let frame = crate::frame::current();
    let mut flaps = FLAPS.lock().unwrap_or_else(|e| e.into_inner());
    let flaps = flaps.get_or_insert_with(std::collections::HashMap::new);
    if flaps.len() < 200_000 {
        let f = flaps.entry((heap, index)).or_insert_with(|| Flap { times: 0, two_apart: 0, why: [0; 5], last: 0, view: view.clone(), next: None });
        f.times += 1;
        f.two_apart += u32::from(f.last != 0 && frame == f.last + 2);
        f.why[why as usize] += 1;
        f.last = frame;
        f.view = view.clone();
    }
    let last = LAST.load(Relaxed);
    if frame < last + 300 || LAST.compare_exchange(last, frame, Relaxed, Relaxed).is_err() {
        return;
    }
    let mut all: Vec<((usize, u32), Flap)> = flaps.drain().collect();
    let slots = all.len();
    let events: u64 = all.iter().map(|(_, f)| u64::from(f.times)).sum();
    all.sort_by_key(|(_, f)| std::cmp::Reverse(f.times));
    let top: Vec<String> = all
        .iter()
        .take(16)
        .map(|((_, index), f)| {
            let next = match &f.next {
                Some(View::Shader(r, _) | View::Unordered(r, _, _)) => {
                    let this = *r as crate::object::This;
                    let (memory, desc) = crate::resource::texture_memory(this).map_or((std::ptr::null(), None), |(m, d)| (m, Some(d)));
                    format!(
                        "; then written with a view of texture {r:#x} (host copy {}, memory {memory:?}, title fills {}, alias of {:?}, {desc:?})",
                        if crate::resource::host_waits(this) { "not made" } else { "made" },
                        crate::resource::title_fills(this),
                        crate::resource::alias_of(this),
                    )
                }
                Some(View::Placed(_, _, desc)) => format!("; then written with a placed view at {:#x}", u64::from(desc[10]) | u64::from(desc[11]) << 32),
                Some(_) => "; then written with another view".into(),
                None => String::new(),
            };
            let what = match &f.view {
                View::Placed(_, resource, desc) => format!(
                    "placed {:#x} {}x{} format {}",
                    u64::from(desc[10]) | u64::from(desc[11]) << 32,
                    resource[4],
                    resource[6],
                    desc[0]
                ),
                View::Shader(r, _) => format!("resource {r:#x}"),
                _ => "other".into(),
            };
            format!("slot {index}: {} times ({} two frames apart), why [waits, after upload, new later, away, stale] {:?}, it showed {what}{next}", f.times, f.two_apart, f.why)
        })
        .collect();
    tracing::info!(
        "slots that stopped showing a texture (VICTORY_WATCH_FLAP), frames {last}-{frame}: {events} times in {slots} slots; the most: {}",
        top.join("; ")
    );
}

/// Whether a slot that showed a texture, written with a view of another
/// texture that waits for its host copy and that the slot cannot go on
/// showing ([`keeps_shown`]), shows the gray stand-in of the new view's
/// dimension meanwhile rather than a null view (`VICTORY_SHOWN_STANDIN`, on;
/// `0`: null, black with alpha 0, as before). The pop watch of
/// play-20261127-182610 counted 550-1500 such slots made null every two
/// frames. A texture that went black for the frame or two its new one
/// waited is one way an object blinks; the stand-in has no host copy to
/// hold either (integer and multisampled views still get a null one).
/// With `VICTORY_AB` naming it, on and off while the title runs.
const fn shown_standin() -> bool {
    true
}

/// Whether DXGI `format` (the host's numbering) is read as integers.
fn integer_format(format: u32) -> bool {
    matches!(
        DXGI_FORMAT(format as i32),
        DXGI_FORMAT_R32G32B32A32_UINT
            | DXGI_FORMAT_R32G32B32A32_SINT
            | DXGI_FORMAT_R32G32B32_UINT
            | DXGI_FORMAT_R32G32B32_SINT
            | DXGI_FORMAT_R16G16B16A16_UINT
            | DXGI_FORMAT_R16G16B16A16_SINT
            | DXGI_FORMAT_R32G32_UINT
            | DXGI_FORMAT_R32G32_SINT
            | DXGI_FORMAT_X32_TYPELESS_G8X24_UINT
            | DXGI_FORMAT_R10G10B10A2_UINT
            | DXGI_FORMAT_R8G8B8A8_UINT
            | DXGI_FORMAT_R8G8B8A8_SINT
            | DXGI_FORMAT_R16G16_UINT
            | DXGI_FORMAT_R16G16_SINT
            | DXGI_FORMAT_R32_UINT
            | DXGI_FORMAT_R32_SINT
            | DXGI_FORMAT_X24_TYPELESS_G8_UINT
            | DXGI_FORMAT_R8G8_UINT
            | DXGI_FORMAT_R8G8_SINT
            | DXGI_FORMAT_R16_UINT
            | DXGI_FORMAT_R16_SINT
            | DXGI_FORMAT_R8_UINT
            | DXGI_FORMAT_R8_SINT
    )
}

/// Since the start: slots given a gray stand-in; of them, slots that had
/// shown a texture until then; null stand-ins for views no gray texture can
/// stand for (integer formats, multisampled, unknown); and slots that went
/// on showing their old texture of the same kind while the card had no room
/// (`VICTORY_KEEP_SHOWN_FULL`).
pub(crate) static NEUTRAL: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Slots written with a view of a texture that waits, and showing the
/// stand-in for it, since a round of the heaps' records last asked for a
/// texture pass for them ([`fresh_textures`]).
static FRESH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Since the last frame line: passes asked for by rounds, and the slots they
/// were asked for.
static FRESH_ASKED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether the texture pass is asked for as soon as the slots that need it are
/// written (`VICTORY_TEXTURES_AT_ONCE`, on; `0`: once a frame, by the first
/// list translated that needs the heap, as before; A/B-able).
///
/// The title fills a small texture's memory, writes its view into a slot and
/// draws with it in the same frame: the console's card reads the memory as it
/// is. Here the slot shows the gray stand-in until the pass has made a copy,
/// and what was written after the frame's pass had begun waited for the next
/// frame's: in a recording 23,703 slots were written about 40 % into a frame
/// and shown 26 ms later in the mean, one frame gray. Trees whose blossoms
/// became pale cards, road decals that became gray patches.
pub(crate) const fn textures_at_once() -> bool {
    true
}

/// Whether a round of the heaps' records that just ended asks for a pass: how
/// many slots wait for one.
fn take_fresh(fresh: &std::sync::atomic::AtomicU64, on: bool) -> Option<u64> {
    let n = fresh.swap(0, std::sync::atomic::Ordering::Relaxed);
    (on && n > 0).then_some(n)
}

/// A round of the heaps' records is over: where it wrote slots whose textures
/// wait, the pass that makes them begins now ([`textures_at_once`]), on its own
/// thread. The submission the round is for, and those ahead of it, are still to
/// be prepared: by the time it goes to the card most are there, and those on
/// their way are waited for a moment (`crate::texture::ahead::land`).
pub(crate) fn fresh_textures(heap: impl FnOnce() -> Option<usize>) {
    let on = textures_at_once() && crate::draw::textures_aside();
    if let Some(n) = take_fresh(&FRESH, on)
        && let Some(heap) = heap()
        && crate::host::aside::texture_pass(heap)
    {
        FRESH_ASKED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        FRESH_ASKED[1].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    }
}

/// For the frame-rate line.
pub(crate) fn fresh_log(frames: f64) {
    let [passes, slots] = FRESH_ASKED.each_ref().map(|n| n.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    if passes > 0.0 {
        tracing::info!(
            "texture passes asked for as slots were written (VICTORY_TEXTURES_AT_ONCE), per frame: {passes:.2}, for {slots:.1} slots"
        );
    }
}

/// What gave a slot the gray stand-in: the counts of [`NEUTRAL_BY`].
#[derive(Clone, Copy)]
enum Gave {
    /// Written with a view that waits ([`HostHeap::mirror`]).
    Written,
    /// Its new view waits for its upload ([`HostHeap::show_later`]).
    Upload,
    /// For lists sent before its texture was made ([`show_new_later`]).
    Lists,
    /// What it showed went: its memory, or another view took its place
    /// ([`HostHeap::unmake`]; null until [`wait_standin`]).
    Gone,
    /// For want of room, or as the copy it kept changed.
    Kept,
}

/// Since the start, by [`Gave`]: slots given the gray stand-in, and of them
/// those that had shown a texture until then. (Until 2026-11-28 a slot that
/// had shown a buffer's view counted among those too: a table's slot the
/// title wrote a texture's view into.)
static NEUTRAL_BY: [[std::sync::atomic::AtomicU64; 2]; 5] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; 5];

/// Slots whose upload had run but whose memory was not mapped at that moment:
/// in the queue again ([`HostHeap::texture_slots_flip`]).
static FLIP_AWAY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether `shown`, what a slot was made from, is a view of a texture.
fn texture_shown(shown: u64) -> bool {
    shown != 0 && view_at(shown as u32, (shown >> 32) as u32).is_some_and(|view| is_texture_view(&view))
}

/// The slots given a gray stand-in, by heap and slot: when (ms), and whether
/// the slot had shown a texture until then. Gone through by
/// [`HostHeap::neutral_census`], which keeps those that still show one.
static NEUTRAL_SHOWN: std::sync::LazyLock<Mutex<std::collections::HashMap<(usize, u32), (u64, bool)>>> =
    std::sync::LazyLock::new(Default::default);

/// Since the start, slots given a null view instead of the stand-in: of an
/// integer format, multisampled, a view with no description whose texture
/// was not told, any other (a dimension not known here), and of a format
/// gray does not stand for ([`gray_fits`]).
static NULL_KINDS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// The "other" null views ([`NULL_KINDS`] 3) by what they are: the view's
/// kind (constant buffer, shader view of a resource, of a buffer resource,
/// unordered access, placed in memory as a texture, as a buffer, unordered
/// placed, sampler), its dimension (0 where it has none), and whether the
/// no-room path ([`HostHeap::texture_slot_unkeep`]) gave it.
static NULL_OTHERS: std::sync::LazyLock<Mutex<std::collections::HashMap<(&'static str, u32, bool), u64>>> =
    std::sync::LazyLock::new(Mutex::default);

thread_local! {
    /// Set while [`HostHeap::texture_slot_unkeep`] gives a slot its stand-in.
    static UNKEEPING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Counts an "other" null view ([`NULL_OTHERS`]).
fn null_other(view: &View, dimension: u32) {
    let kind = match view {
        View::Constant(..) => "constant buffer",
        View::Shader(r, _) if crate::resource::buffer_bytes(*r as crate::object::This).is_some() => "buffer view",
        View::Shader(..) => "shader view",
        View::Unordered(..) => "unordered",
        View::Placed(true, ..) => "unordered placed",
        View::Placed(false, resource, _) if resource[0] == 1 => "placed buffer",
        View::Placed(false, ..) => "placed texture",
        View::Sampler(..) | View::ConsoleSampler(..) => "sampler",
    };
    let key = (kind, dimension, UNKEEPING.with(std::cell::Cell::get));
    *NULL_OTHERS.lock().unwrap_or_else(|e| e.into_inner()).entry(key).or_insert(0) += 1;
}

/// The most common "other" null views, for the stand-in line.
fn null_others_text() -> String {
    let others = NULL_OTHERS.lock().unwrap_or_else(|e| e.into_inner());
    let mut all: Vec<_> = others.iter().map(|(&(kind, dimension, unkeep), &n)| (n, kind, dimension, unkeep)).collect();
    all.sort_unstable_by(|a, b| b.cmp(a));
    let parts: Vec<String> = all
        .iter()
        .take(6)
        .map(|(n, kind, dimension, unkeep)| format!("{n} {kind} of dimension {dimension}{}", if *unkeep { " (no room)" } else { "" }))
        .collect();
    if parts.is_empty() { "none".into() } else { parts.join(", ") }
}
/// Whether a view with no description (the whole texture) gets the stand-in
/// of its texture's dimension (`VICTORY_DEFAULT_STANDIN`, on; `0`: a null
/// view, black with alpha 0, as before; A/B-able).
fn default_kinds() -> bool {
    crate::toggled!("VICTORY_DEFAULT_STANDIN")
}
/// Makes the descriptor of a gray stand-in ([`neutral_of`]) for a slot of
/// `view` at `at`, of the view's dimension (2D textures and arrays; with
/// [`neutral_kinds`] 1D, 3D and cubes too, but no integer view); else a null
/// one of its kind.
fn neutral_for(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<ID3D12Resource> {
    const TEXTURE1D: u32 = 2;
    const TEXTURE1D_ARRAY: u32 = 3;
    const TEXTURE2D: u32 = 4;
    const TEXTURE2D_ARRAY: u32 = 5;
    const TEXTURE3D: u32 = 8;
    const TEXTURECUBE: u32 = 9;
    const TEXTURECUBE_ARRAY: u32 = 10;
    let (format, dimension) = match view {
        View::Shader(_, Some(desc)) => (desc[0], desc[1]),
        View::Placed(false, resource, desc) if resource[0] != 1 => (desc[0], desc[1]),
        // A view with no description shows its whole texture: of the
        // texture's dimension (`default_kinds`).
        View::Shader(resource, None) if default_kinds() => {
            crate::resource::default_view_kind(*resource as crate::object::This).unwrap_or((0, 0))
        }
        _ => (0, 0),
    };
    let kinds = neutral_kinds();
    let integer = kinds && integer_format(crate::resource::pc_format(format));
    let data = !integer && standin_pictures() && !gray_fits(crate::resource::pc_format(format));
    let srv = |dimension, anonymous| D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: dimension,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: anonymous,
    };
    let (stand, desc) = match dimension {
        _ if integer || data => (None, None),
        TEXTURE2D => (
            Some(Stand::Flat),
            Some(srv(
                D3D12_SRV_DIMENSION_TEXTURE2D,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() } },
            )),
        ),
        TEXTURE2D_ARRAY => (
            Some(Stand::FlatArray),
            Some(srv(
                D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_SRV { MipLevels: 1, ArraySize: NEUTRAL_SLICES, ..Default::default() },
                },
            )),
        ),
        TEXTURE1D if kinds => (
            Some(Stand::Line),
            Some(srv(
                D3D12_SRV_DIMENSION_TEXTURE1D,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture1D: D3D12_TEX1D_SRV { MipLevels: 1, ..Default::default() } },
            )),
        ),
        TEXTURE1D_ARRAY if kinds => (
            Some(Stand::Line),
            Some(srv(
                D3D12_SRV_DIMENSION_TEXTURE1DARRAY,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture1DArray: D3D12_TEX1D_ARRAY_SRV { MipLevels: 1, ArraySize: 1, ..Default::default() },
                },
            )),
        ),
        TEXTURE3D if kinds => (
            Some(Stand::Volume),
            Some(srv(
                D3D12_SRV_DIMENSION_TEXTURE3D,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture3D: D3D12_TEX3D_SRV { MipLevels: 1, ..Default::default() } },
            )),
        ),
        TEXTURECUBE if kinds => (
            Some(Stand::Cube),
            Some(srv(
                D3D12_SRV_DIMENSION_TEXTURECUBE,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 { TextureCube: D3D12_TEXCUBE_SRV { MipLevels: 1, ..Default::default() } },
            )),
        ),
        TEXTURECUBE_ARRAY if kinds => (
            Some(Stand::Cube),
            Some(srv(
                D3D12_SRV_DIMENSION_TEXTURECUBEARRAY,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    TextureCubeArray: D3D12_TEXCUBE_ARRAY_SRV { MipLevels: 1, NumCubes: 1, ..Default::default() },
                },
            )),
        ),
        _ => (None, None),
    };
    let (Some(stand), Some(desc)) = (stand, desc) else {
        NEUTRAL[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        const MULTISAMPLED: [u32; 2] = [6, 7];
        let why = match (view, dimension) {
            _ if integer => 0,
            _ if data => 4,
            (_, d) if MULTISAMPLED.contains(&d) => 1,
            (View::Shader(_, None), _) => 2,
            _ => 3,
        };
        NULL_KINDS[why].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if why == 3 {
            null_other(view, dimension);
        }
        // The CPU occlusion image: far, not 0 ([`OCCLUSION_SIZE`]).
        if why == 4 && is_occlusion_image(view, crate::resource::pc_format(format), dimension) {
            let far = if crate::live::OCCLUSION_FAR.get() { far_occlusion().zip(host()) } else { None };
            note_occlusion_null(far.is_some());
            if let Some((texture, host)) = far {
                let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_FLOAT,
                    ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
                    },
                };
                // SAFETY: a slot of our heap, a live texture.
                unsafe { host.device.CreateShaderResourceView(texture, Some(&desc), at) };
                return Some(texture.clone());
            }
        }
        null_for(view, at);
        return None;
    };
    let (Some(texture), Some(host)) = (neutral_of(stand), host()) else {
        null_for(view, at);
        return None;
    };
    // SAFETY: a slot of our heap, a live texture.
    unsafe { host.device.CreateShaderResourceView(texture, Some(&desc), at) };
    Some(texture.clone())
}

/// Whether a slot written with a view of another texture of the same kind
/// in another place or size (`Kin::Moved`, `Kin::Sized`) goes on showing the
/// one it shows while the card has no room (`VICTORY_KEEP_SHOWN_FULL=1`;
/// off: only with room, and the gray stand-in without, `shown_standin`).
///
/// It was on so a slot would not be null, black, for the seconds a new
/// texture waits on a full card (session play-20261127-033951). But "of the
/// same kind" is a texture of the same description, most often another one
/// the title streamed in: shown for seconds, it is the wrong texture (roads
/// with other roads' surfaces, play-20261128-011753). The stand-in is gray,
/// and textures the card has no room for are made with fewer levels rather
/// than held back where they can be (`draw.rs` `small_on_full_card`).
fn keep_shown_full() -> bool {
    crate::switch::on("VICTORY_KEEP_SHOWN_FULL")
}

/// Whether a slot held back for want of room stops showing another texture
/// ([`HostHeap::texture_slot_unkeep`]; `VICTORY_FULL_STANDIN`, on; `0`: off).
fn full_standin() -> bool {
    crate::toggled!("VICTORY_FULL_STANDIN")
}

/// Whether `old`, which a slot shows, is another texture than the one `new`
/// views: not the same placed texture (another level of it is the same
/// texture), and a texture view at all.
fn shows_another(old: &View, new: &View) -> bool {
    old != new && is_texture_view(old) && kin(old, new) != Kin::Same
}

/// Slots that stopped showing another texture for want of room
/// ([`HostHeap::texture_slot_unkeep`]), since the start.
pub(crate) static UNKEPT_FULL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Of [`UNKEPT_FULL`], by [`Kin`] of what they showed: moved, sized, other.
static UNKEPT_KINDS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// The line of the stand-ins and of what keeps slots from them (with the
/// memory lines).
pub(crate) fn neutral_line() -> String {
    use std::sync::atomic::Ordering::Relaxed;
    let (now, had, longest) = super::with_view_heap(HostHeap::neutral_census).unwrap_or_default();
    let [given, after, nulls, kept_full] = NEUTRAL.each_ref().map(|n| n.load(Relaxed));
    let by = NEUTRAL_BY.each_ref().map(|n| n.each_ref().map(|n| n.load(Relaxed)));
    tracing::info!(
        "the gray stand-in, by what gave it (of them after having shown a texture): {} ({}) as the slot was written with a view that \
         waits, {} ({}) until its upload had run, {} ({}) until the lists before it had, {} ({}) as what it showed went, {} ({}) for \
         want of room or as a kept copy changed",
        by[0][0],
        by[0][1],
        by[1][0],
        by[1][1],
        by[2][0],
        by[2][1],
        by[3][0],
        by[3][1],
        by[4][0],
        by[4][1],
    );
    #[cfg(feature = "diagnostics")]
    if let Some([other, unmapped, partly, queued, flip, tabled, stuck]) =
        super::with_view_heap_of(|title, host| host.neutral_waits(|index| title.handle(index)))
    {
        tracing::info!(
            "the slots that show the gray stand-in now: {unmapped} of textures whose memory is not mapped, {partly} mapped in part, \
             {queued} mapped and in the queue, {flip} uploaded and shown after a submission, {tabled} a table's (their draw makes them), \
             {stuck} mapped and waiting for nothing; {other} hold another record by now; {} put back in the queue as their memory was \
             away when their upload had run",
            FLIP_AWAY.load(Relaxed)
        );
    }
    #[cfg(feature = "diagnostics")]
    for slot in super::with_view_heap_of(|title, host| host.neutral_longest(3, crate::host::now_ms(), |index| title.handle(index))).unwrap_or_default() {
        tracing::info!("a slot gray for long: {slot}");
    }
    format!(
        "slots showing a gray stand-in now: {now} ({had} of them after having shown a texture), the longest for {longest} ms; \
         since the start: {given} given one ({after} after having shown a texture), {nulls} given a null view instead \
         (integer, multisampled or unknown views; VICTORY_NEUTRAL_KINDS={}: 1D, 3D and cubes get one), {kept_full} \
         went on showing their old texture of the same kind while the card had no room (VICTORY_KEEP_SHOWN_FULL={}), \
         {} stopped showing another texture and showed the stand-in while the card had no room (VICTORY_FULL_STANDIN={}); \
         {} askings of room answered yes only by the holes of sparse blocks (VICTORY_ROOM_HOLES={}); {} slots made on \
         a full card from a host copy there already (VICTORY_FULL_KNOWN_COPY={}) (textures made small on a full \
         card: the residency line, VICTORY_FULL_SMALL_KB={}); slots that went on showing the same texture until its \
         new copy came (VICTORY_KEEP_MOVED={}): kept {} (both places alike) and {} (the new place holds what the copy \
         was filled from), refused though both were alike {} (the copy holds other bytes) and {} (not known), refused {} (other bytes), {} (nothing readable), {} (zeros), {} (what the copy holds not \
         known), {} given the stand-in as their old copy changed; of the slots given the stand-in for want of room, \
         {} had a texture of the same description elsewhere, {} of another size, {} another; null views given: \
         {} integer, {} multisampled, {} no description (VICTORY_DEFAULT_STANDIN={}), {} of data formats \
         (VICTORY_STANDIN_PICTURES={}), {} other ({}); slots that \
         went on showing another texture until the new one was shown (VICTORY_KEEP_OTHER={}): {} kept, refused {} \
         (another dimension or format) and {} (the copy's fills not told), {} given the stand-in after {} ms; stand-in alpha 1 (VICTORY_STANDIN_OPAQUE): {}; \
         slots written with another view of the texture they show, once its memory had changed: {}, of {} asked {} had a copy with \
         other bytes (VICTORY_SAME_CHECKED={}); slots written with a texture's view and no table's: {} showed it at once as the card had it whole \
         (VICTORY_SHOW_KNOWN={}), left for the pass: {} as the card had no copy with those levels, {} as its upload had \
         not run, {} as its memory had changed or nothing told; looks that found a texture's levels not all mapped and \
         waited for them (VICTORY_WHOLE_LEVELS_MS={}): {}; textures read for their upload while bytes came into their memory: {}, \
         looks that waited for those (VICTORY_COMING_WAITS={}): {}; submissions that waited for uploads on their way \
         (VICTORY_TEXTURES_LAND_US={}): {}, {} ms in all, {} had all of them by then",
        u8::from(neutral_kinds()),
        u8::from(keep_shown_full()),
        UNKEPT_FULL.load(Relaxed),
        u8::from(full_standin()),
        crate::resource::ROOM_BY_HOLES.load(Relaxed),
        u8::from(crate::resource::room_holes()),
        crate::draw::HEAP_TEXTURES_FULL_KNOWN.load(Relaxed),
        u8::from(crate::draw::full_known_copy()),
        crate::draw::full_small_kb(),
        u8::from(keep_moved()),
        SAFE_COUNTS[0].load(Relaxed),
        SAFE_COUNTS[1].load(Relaxed),
        ALIKE_REFUSED[0].load(Relaxed),
        ALIKE_REFUSED[1].load(Relaxed),
        SAFE_COUNTS[2].load(Relaxed),
        SAFE_COUNTS[3].load(Relaxed),
        SAFE_COUNTS[4].load(Relaxed),
        SAFE_COUNTS[5].load(Relaxed),
        SAFE_COUNTS[6].load(Relaxed),
        UNKEPT_KINDS[0].load(Relaxed),
        UNKEPT_KINDS[1].load(Relaxed),
        UNKEPT_KINDS[2].load(Relaxed),
        NULL_KINDS[0].load(Relaxed),
        NULL_KINDS[1].load(Relaxed),
        NULL_KINDS[2].load(Relaxed),
        u8::from(default_kinds()),
        NULL_KINDS[4].load(Relaxed),
        u8::from(standin_pictures()),
        NULL_KINDS[3].load(Relaxed),
        null_others_text(),
        u8::from(keep_other()),
        OTHER_COUNTS[0].load(Relaxed),
        OTHER_COUNTS[1].load(Relaxed),
        OTHER_COUNTS[2].load(Relaxed),
        OTHER_COUNTS[3].load(Relaxed),
        keep_other_ms(),
        u8::from(standin_opaque()),
        SAME_CHANGED[0].load(Relaxed),
        SAME_CHANGED[1].load(Relaxed),
        SAME_CHANGED[2].load(Relaxed),
        u8::from(same_checked()),
        SHOWN_KNOWN[0].load(Relaxed),
        u8::from(show_known()),
        SHOWN_KNOWN[1].load(Relaxed),
        SHOWN_KNOWN[2].load(Relaxed),
        SHOWN_KNOWN[3].load(Relaxed),
        crate::draw::whole_levels_ms(),
        crate::draw::WHOLE_WAITS.load(Relaxed),
        crate::soft::COMING_READ[0].load(Relaxed),
        u8::from(crate::soft::coming_waits()),
        crate::soft::COMING_READ[1].load(Relaxed),
        crate::texture::ahead::land_us(),
        crate::texture::ahead::LANDED_FOR[0].load(Relaxed),
        crate::texture::ahead::LANDED_FOR[1].load(Relaxed) / 1000,
        crate::texture::ahead::LANDED_FOR[2].load(Relaxed),
    )
}

/// Whether a slot that shows a texture and is written with a view of
/// another of kin `kin` goes on showing it until the new one is shown
/// ([`keep_shown`], [`keep_shown_full`]).
fn keeps_shown(kin: Kin) -> bool {
    match kin {
        Kin::Same => true,
        // `Kin::Sized` matches two differently-sized textures at different
        // addresses in a recycled slot — almost always unrelated assets (e.g.
        // a roadside decal recycled into a road strip). Never keep an unchecked
        // unrelated texture on a recycled slot.
        Kin::Sized => false,
        kin if !kin.kept(keep_shown()) => false,
        _ if crate::resource::room_lately() => true,
        Kin::Moved if keep_shown_full() => {
            NEUTRAL[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            true
        }
        _ => false,
    }
}

/// Whether a slot that shows a texture and is written with a view of the
/// same texture elsewhere goes on showing it until the new one is made,
/// room or not (`VICTORY_KEEP_MOVED`, on; `0`: [`keeps_shown`] alone, as
/// before; A/B-able): the same texture when the two views describe it alike
/// ([`Kin::Moved`]) and sampled bytes of the two places are the same
/// ([`same_content`]). (One of another size, [`Kin::Sized`], is kept by
/// [`keeps_shown`] as before: its bytes cannot be laid side by side.)
///
/// Without room such slots showed the gray stand-in until the new copy was
/// made, for up to seconds (play-20261128-020321: the stand-in given 190,053
/// times to slots that had shown a texture; roads flickered gray). Of the
/// slots that kept a texture of the same description, 15,850 got the new
/// one's very bytes and 53 another's (the same run's census): another's
/// bytes is what `VICTORY_KEEP_SHOWN_FULL` showed for seconds, roads with
/// other roads' surfaces, and what the byte test here refuses.
///
/// While the slot keeps its old copy, the copy itself must not change under
/// it: the title may place another texture of the same description at the
/// old address, and a slot showing that one fills the same host copy with
/// it. So each slot so kept is watched ([`SafeKeep`]): once its copy holds
/// other bytes than when it was kept, or the card has no copy of it any
/// more, it shows the stand-in until the new one is made.
const fn keep_moved() -> bool {
    true
}

/// See [`HostHeap::keep_safely`].
const fn keep_moved_held() -> bool {
    true
}

/// Whether a slot that shows a texture, and is written with another view of
/// it once its memory changed, is asked whether what it shows is still what is
/// there, and shows the stand-in if not (`VICTORY_SAME_CHECKED=1`; off: it
/// shows what it showed, until the texture pass comes to it). Of the memory of
/// the levels its copy holds, so that a larger level arriving asks nothing.
fn same_checked() -> bool {
    #[cfg(test)]
    if let Some(on) = SAME_CHECKED_IN_TEST.get() {
        return on;
    }
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_SAME_CHECKED") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_SAME_CHECKED"))
}

#[cfg(test)]
thread_local! {
    static SAME_CHECKED_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Since the start, slots written with another view of the texture they show
/// whose memory had changed ([`same_checked`]): all, those asked (one in eight
/// in diagnostics builds, each with the switch), those of them whose copy
/// holds other bytes than are there.
static SAME_CHANGED: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Whether the copy of the texture that `view` places holds other bytes than
/// lie there now: asked of a slot that shows that texture and whose memory
/// changed. Without the switch one in eight is asked, for the count alone.
fn holds_other(view: &View) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let n = SAME_CHANGED[0].fetch_add(1, Relaxed);
    if !same_checked() && (cfg!(not(feature = "diagnostics")) || !n.is_multiple_of(8)) {
        return false;
    }
    let View::Placed(false, resource, desc) = view else { return false };
    let at = placed_address(desc);
    SAME_CHANGED[1].fetch_add(1, Relaxed);
    let Some(texture) = crate::resource::texture_at(at, resource) else { return false };
    if crate::texture::holds_at(texture, at, 0) != crate::texture::HeldThere::Other {
        return false;
    }
    let n = SAME_CHANGED[2].fetch_add(1, Relaxed);
    if n < 32 {
        tracing::info!(
            at = format_args!("{at:#x}"),
            bytes = crate::resource::placed_bytes(resource),
            first = crate::resource::first_mip(desc),
            "a slot written with another view of the texture it shows: its copy holds other bytes than are there now (VICTORY_SAME_CHECKED)"
        );
    }
    same_checked()
}

/// Whether a slot that shows a texture and is written with a view of
/// another texture of the same dimension and format ([`Kin::Other`]: another
/// level of detail of a tree, say) goes on showing the old one until the new
/// one is shown (`VICTORY_KEEP_OTHER=1`; off by default; A/B-able). The
/// console shows the new one at once; here it waits for its copy, and the
/// slot showed the stand-in meanwhile, alpha 0.5 or 1 (and leaves cut out by
/// it). The old copy is watched as [`keep_moved`]'s are, and kept for
/// [`keep_other_ms`] at most: another texture's look, but its own bytes, for
/// no longer than that.
fn keep_other() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_KEEP_OTHER") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_KEEP_OTHER"))
}

/// The most a slot shows another texture by [`keep_other`]
/// (`VICTORY_KEEP_OTHER_MS`, 1,000).
fn keep_other_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| std::env::var("VICTORY_KEEP_OTHER_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1000))
}

/// Since the start, slots asked about by [`keep_other`]: kept, refused as
/// the views differ in dimension or format, refused as the copy's fills are
/// not told, and kept ones that showed the stand-in once their time was up.
static OTHER_COUNTS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// A texture view's effective format and dimension (`None` for others).
/// When the SRV format is 0 (`DXGI_FORMAT_UNKNOWN`, inherit from resource),
/// resolve the resource's actual format (`resource[8]`) so BC5 normal maps
/// never match BC7 albedos.
fn view_shape(view: &View) -> Option<(u32, u32)> {
    match view {
        View::Shader(_, Some(desc)) => Some((desc[0], desc[1])),
        View::Placed(false, resource, desc) if resource[0] != 1 => {
            let fmt = if desc[0] != 0 { desc[0] } else { resource[8] };
            Some((fmt, desc[1]))
        }
        _ => None,
    }
}
/// A slot that goes on showing its old texture by [`keep_moved`] (kept by
/// heap and slot in [`SAFE_KEPT`]): the record it is made from (the old
/// view's) and the one the title wrote, the title's slot, and the old texture's host copy with what
/// its last upload put in it when it was kept (`None`: the slot shows an
/// older copy than the texture's, which nothing fills any more).
struct SafeKeep {
    shown: u64,
    new: u64,
    handle: u64,
    copy: Option<(std::sync::Arc<crate::resource::Holds>, Option<(u32, crate::texture::Digest)>)>,
    /// Kept; else refused, and asked again after [`REFUSED_MS`].
    kept: bool,
    /// When it was answered (`crate::host::now_ms`).
    at: u64,
    /// Kept as another texture ([`keep_other`]): until when (ms), after
    /// which it shows the stand-in.
    until: Option<u64>,
}

impl SafeKeep {
    /// Whether it is kept now: its switch on ([`keep_moved`], [`keep_other`]),
    /// its copy as it was, and its time not up.
    fn holds_now(&self, now: u64) -> bool {
        let on = if self.until.is_some() { keep_other() } else { keep_moved() };
        self.kept && on && self.intact() && self.until.is_none_or(|until| now < until)
    }

    /// Whether the copy it shows still holds what it held when kept.
    fn intact(&self) -> bool {
        self.copy.as_ref().is_none_or(|(holds, held)| *holds.lock().unwrap_or_else(|e| e.into_inner()) == *held)
    }
}

/// The slots kept by [`keep_moved`], by heap and slot.
static SAFE_KEPT: std::sync::LazyLock<Mutex<std::collections::HashMap<(usize, u32), SafeKeep>>> =
    std::sync::LazyLock::new(Mutex::default);

/// Since the start, slots asked about by [`keep_moved`]: kept as both places
/// hold the same bytes, kept as the new place holds what the copy was filled
/// from; refused as it holds other bytes, nothing readable, zeros, or what the
/// copy was filled from is not known; and kept slots that stopped keeping
/// because their copy changed.
static SAFE_COUNTS: [std::sync::atomic::AtomicU64; 7] = [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// Since the start, slots [`HostHeap::keep_safely`] refused though both places
/// were alike: as their copy holds other bytes, and as it is not known what it
/// holds (an older copy than the texture's, or one whose fills are not told).
static ALIKE_REFUSED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// How long a refusal of [`keep_moved`] stands before the slot is asked
/// about again (ms).
const REFUSED_MS: u64 = 250;

/// The bytes compared of two places ([`same_content`]): so many pieces of
/// so many bytes, spread over the texture, its last bytes (the small levels)
/// among them.
const SAME_PIECES: u64 = 16;
const SAME_PIECE: u64 = 4096;

/// Whether `bytes` of title memory at `a` and at `b` hold the same texture,
/// by [`SAME_PIECES`] pieces read through `read` (title memory may be away):
/// `None` if a piece cannot be read, or every piece read is zeros (memory
/// nothing was put in yet says nothing).
fn same_content(read: impl Fn(u64, &mut [u8]) -> bool, a: u64, b: u64, bytes: u64) -> Option<bool> {
    if bytes == 0 {
        return None;
    }
    let spots: Vec<(u64, u64)> = if bytes <= SAME_PIECE * SAME_PIECES {
        vec![(0, bytes)]
    } else {
        (0..SAME_PIECES).map(|i| (((bytes - SAME_PIECE) * i / (SAME_PIECES - 1)) & !3, SAME_PIECE)).collect()
    };
    let (mut x, mut y) = (Vec::new(), Vec::new());
    let mut any = false;
    for (at, len) in spots {
        x.resize(len as usize, 0);
        y.resize(len as usize, 0);
        if !read(a + at, &mut x) || !read(b + at, &mut y) {
            return None;
        }
        if x != y {
            return Some(false);
        }
        any |= x.iter().any(|&v| v != 0);
    }
    any.then_some(true)
}

/// The address of a view of memory the title placed a texture in.
fn placed_address(desc: &[u32; 16]) -> u64 {
    u64::from(desc[10]) | u64::from(desc[11]) << 32
}

static FLIPS: Mutex<Vec<Flip>> = Mutex::new(Vec::new());

/// Makes the slots whose new texture's upload has run
/// ([`HostHeap::texture_slots_flip`]); on any thread. Not if the heap is at
/// something else: the next texture pass does.
pub(crate) fn flip_now() {
    let _ = super::with_view_heap(|host| {
        host.texture_views_remade();
        host.texture_slots_flip()
    });
}

/// Since the start: slots made from their new view after its upload had run,
/// and those the title had written again by then.
pub(crate) static FLIPPED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Slots made from their new view once its upload had run, shown late or
/// flipped from an earlier view, since the last frame line.
pub(crate) static FLIPS_MADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The key of the record at `handle`, a view's descriptor slot; 0: none.
fn record_key(handle: u64) -> u64 {
    // SAFETY: the handle is a descriptor slot in title memory.
    let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    if tag == VIEW_TAG { u64::from(generation) << 32 | u64::from(i) } else { 0 }
}

/// Levels on demand (`crate::tiles`): where the placed textures start
/// whose last upload left a held level without tiles (the card had no
/// room, or no heap could be had), and when (`crate::host::moment`). A
/// texture pass makes their slots due again once the card has room
/// ([`HostHeap::texture_slots_waiting`]).
static WAITING: Mutex<std::collections::BTreeMap<u64, u64>> = Mutex::new(std::collections::BTreeMap::new());

/// The last upload of the placed texture at `start` left a held level
/// without tiles. A texture picked by index is uploaded once and then
/// only when its memory is found changed, and its staging buffer goes
/// with the upload: without this the level stayed empty (the texture
/// blurred, or black if no level had tiles) for as long as the title left
/// its memory alone, where a texture refused for want of room is tried
/// again.
pub(crate) fn levels_waiting(start: u64) {
    WAITING.lock().unwrap_or_else(|e| e.into_inner()).insert(start, crate::host::moment());
}

/// Placed textures (by the start of their memory) filled while the runtime
/// was remapping with less than was mapped of them
/// (`crate::texture::fill_unlocked`), whose slots the next texture pass
/// makes due again; and how often in a row that was, which ends it: memory
/// that is shown and cannot be read would be uploaded again every frame.
static SHORT: Mutex<(std::collections::BTreeSet<u64>, std::collections::BTreeMap<u64, u32>)> =
    Mutex::new((std::collections::BTreeSet::new(), std::collections::BTreeMap::new()));

/// Fillings in a row of one texture that got less than was mapped, after
/// which its slots wait for the next notice of its memory.
const SHORT_IN_A_ROW: u32 = 32;

/// The placed texture at `start` was filled with less than was mapped.
pub(crate) fn read_short(start: u64) {
    let mut short = SHORT.lock().unwrap_or_else(|e| e.into_inner());
    let times = short.1.entry(start).or_insert(0);
    *times += 1;
    if *times <= SHORT_IN_A_ROW {
        short.0.insert(start);
    }
}

/// The placed texture at `start` was filled with all that was mapped.
pub(crate) fn read_all(start: u64) {
    let mut short = SHORT.lock().unwrap_or_else(|e| e.into_inner());
    if !short.1.is_empty() {
        short.1.remove(&start);
    }
}

/// Title memory by the placed texture views that describe it: per span of
/// memory (its start, its end at full size) the title slots holding a
/// view of a texture that takes exactly that span. A console title need
/// not clear a descriptor when it streams a texture out, so a newer view
/// that cannot be there together with an older one is all that says the
/// older one is stale ([`Rule`] says when that is). Views of one span with
/// different descriptions (the formats of one family, say) are one
/// texture's.
///
/// Spans may overlap: a texture's smallest levels lie at the start of its
/// memory, and a title that holds only those puts the next texture where
/// the larger ones would be (the title: three 512x256 textures
/// of 0x2c000 bytes each whose starts are 0x2000 and 0x4000 apart, all
/// three read by the same frame's draws, run 188). What is there of a
/// texture ends where the next one starts.
/// No host heap is needed, so it is tested without one.
#[derive(Default)]
pub(crate) struct Spans {
    /// When a newer view makes an older one stale.
    rule: Rule,
    by_start: std::collections::BTreeMap<u64, (u64, std::collections::BTreeSet<u32>)>,
    by_slot: std::collections::HashMap<u32, u64>,
    /// The level each slot's view starts at, and where what it is read from
    /// ends ([`Spans::shows`]).
    first: std::collections::HashMap<u32, (u32, u64)>,
    /// The bytes a placed texture takes, by resource description: worked
    /// out once for each (a title writes the views of a few thousand
    /// descriptions, thousands of times a frame).
    sizes: std::collections::HashMap<[u32; 14], Option<u64>>,
}

/// When a view the title writes makes an older view of other memory stale.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Rule {
    /// When it starts where the older one starts: at the same address
    /// with another length, or within the older one's first [`HEAD`]
    /// bytes (or the older within its own) and the two overlap. A view
    /// that only reaches into the address range of an older texture's
    /// larger levels says nothing, and neither does one of a texture
    /// beside it in the same block: textures smaller than [`HEAD`] are
    /// packed several to a block (run play-20261128-012153: slots 11863
    /// and 11931, 0x300 bytes each at 0xb4945e300 and 0xb4945f000, made
    /// each other null at every write, for good).
    #[default]
    Start,
    /// [`Rule::Start`] without the overlap: any start within [`HEAD`]
    /// bytes of the older one's (`VICTORY_STALE_TEXTURES=head`, the rule
    /// until 2026-11-28).
    Head,
    /// Whenever their spans at full size overlap (the rule until run
    /// 188, where it made null the slots of textures packed as above:
    /// each view written took its neighbours out of the queue and off the
    /// card, for good). `VICTORY_STALE_TEXTURES=overlap`.
    Overlap,
    /// Never; a view that would be stale under [`Rule::Overlap`] is left
    /// out of the spans instead. `VICTORY_STALE_TEXTURES=0`, as before.
    Never,
}

/// The first bytes of a placed texture that are its own under
/// [`Rule::Start`]: the 4 KiB block its smallest levels share. (Of 129
/// pairs of overlapping neighbours in the listings of runs 188 and 189,
/// none starts closer than 0x2000 to the one before it.)
const HEAD: u64 = 4096;

impl Spans {
    /// The bytes of title memory a placed texture with the resource
    /// description `desc` takes (`crate::resource::placed_bytes`).
    fn bytes(&mut self, desc: &[u32; 14]) -> Option<u64> {
        if let Some(&known) = self.sizes.get(desc) {
            return known;
        }
        let bytes = crate::resource::placed_bytes(desc);
        self.sizes.insert(*desc, bytes);
        bytes
    }

    /// The starts of the spans that overlap `[start, end)`, each taken to
    /// end where the next one starts: the last span that starts before
    /// `start`, if it reaches past it at full size, and every span that
    /// starts inside.
    fn overlapping(&self, start: u64, end: u64) -> Vec<u64> {
        let before = self
            .by_start
            .range(..start)
            .next_back()
            .filter(|(_, span)| span.0 > start)
            .map(|(at, _)| *at);
        before.into_iter().chain(self.by_start.range(start..end).map(|(at, _)| *at)).collect()
    }

    /// Slot `index` holds a view of a texture in `[start, end)`. `newer`:
    /// the title wrote it now, so the slots whose views cannot be there
    /// with it ([`Rule`]) are stale: they are returned, and forgotten.
    /// Otherwise (a draw made the slot from what it held), and under
    /// [`Rule::Never`], a view that clashes with other spans is left out.
    fn note(&mut self, index: u32, start: u64, end: u64, newer: bool) -> Vec<u32> {
        let same = |span: Option<&(u64, std::collections::BTreeSet<u32>)>| span.is_some_and(|s| s.0 == end);
        if self.by_slot.get(&index) == Some(&start) && same(self.by_start.get(&start)) {
            return Vec::new();
        }
        self.forget(index);
        // (Address 0 is no memory: a view the title wrote before it placed
        // its texture. Every such view made every other one stale.)
        if start == 0 || end <= start {
            return Vec::new();
        }
        let rule = self.rule;
        // The spans the view cannot be there with.
        let near = self.by_start.range(start.saturating_sub(HEAD - 1)..start.saturating_add(HEAD));
        let clashing: Vec<u64> = match rule {
            Rule::Start => near.filter(|&(&at, span)| at == start || (at < end && start < span.0)).map(|(at, _)| *at).collect(),
            Rule::Head => near.map(|(at, _)| *at).collect(),
            Rule::Overlap | Rule::Never => self.overlapping(start, end),
        };
        let mut stale = Vec::new();
        for at in clashing {
            if at == start && same(self.by_start.get(&at)) {
                continue;
            }
            if !newer || rule == Rule::Never {
                return stale;
            }
            if let Some((old_end, slots)) = self.by_start.remove(&at) {
                // The first of them are said with both spans, to tell a
                // replacement from a neighbour in one launch's log.
                static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 48 {
                    tracing::info!(
                        slot = index,
                        start = format_args!("{start:#x}"),
                        end = format_args!("{end:#x}"),
                        stale_start = format_args!("{at:#x}"),
                        stale_end = format_args!("{old_end:#x}"),
                        stale_slots = slots.len(),
                        rule = ?rule,
                        "a placed texture view makes older views of other memory stale"
                    );
                }
                for slot in slots {
                    self.by_slot.remove(&slot);
                    stale.push(slot);
                }
            }
        }
        self.by_start.entry(start).or_insert_with(|| (end, Default::default())).1.insert(index);
        self.by_slot.insert(index, start);
        stale
    }

    /// The view in slot `index` starts at level `first` of its texture; the
    /// memory of that and the smaller levels ends at `end`.
    fn shows(&mut self, index: u32, first: u32, end: u64) {
        self.first.insert(index, (first, end));
    }

    /// Whether slot `index`'s view is read from memory at or past `start`.
    fn reaches(&self, index: u32, start: u64) -> bool {
        self.first.get(&index).is_none_or(|&(_, end)| end > start)
    }

    /// The lowest level a view of the texture at `start` starts at.
    fn first_viewed(&self, start: u64) -> Option<u32> {
        self.by_start.get(&start)?.1.iter().filter_map(|slot| self.first.get(slot)).map(|&(first, _)| first).min()
    }

    /// The first span that starts inside `[start, end)` past the first
    /// [`HEAD`] bytes of it.
    fn next_start(&self, start: u64, end: u64) -> Option<u64> {
        self.by_start.range(start.saturating_add(HEAD)..end).next().map(|(at, _)| *at)
    }

    /// The slots that hold a view of the texture at `start`.
    fn slots_at(&self, start: u64) -> Vec<u32> {
        self.by_start.get(&start).map(|span| span.1.iter().copied().collect()).unwrap_or_default()
    }

    /// Slot `index` holds no placed texture view any more.
    fn forget(&mut self, index: u32) {
        self.first.remove(&index);
        let Some(start) = self.by_slot.remove(&index) else {
            return;
        };
        if let Some(span) = self.by_start.get_mut(&start) {
            span.1.remove(&index);
            if span.1.is_empty() {
                self.by_start.remove(&start);
            }
        }
    }

    /// The slots whose texture's memory overlaps `[start, end)`.
    fn slots_in(&self, start: u64, end: u64) -> Vec<u32> {
        self.overlapping(start, end)
            .iter()
            .filter_map(|at| self.by_start.get(at))
            .flat_map(|span| span.1.iter().copied())
            .filter(|&slot| self.reaches(slot, start))
            .collect()
    }

    /// The slots of the textures that hold bytes of `[start, end)`, for a
    /// write there: as [`Spans::slots_in`], but when a texture starts at
    /// `start` itself the one before it is left out (it ends where that
    /// one starts, and a request that fills a texture begins at its first
    /// byte: `slots_in` would name its neighbour with every such write).
    fn slots_holding(&self, start: u64, end: u64) -> Vec<u32> {
        if end <= start {
            return Vec::new();
        }
        let before = if self.by_start.contains_key(&start) {
            None
        } else {
            self.by_start.range(..start).next_back().filter(|(_, span)| span.0 > start).map(|(_, span)| span)
        };
        before
            .into_iter()
            .chain(self.by_start.range(start..end).map(|(_, span)| span))
            .flat_map(|span| span.1.iter().copied())
            .filter(|&slot| self.reaches(slot, start))
            .collect()
    }
}

/// Title memory written behind the guards' back whose bytes are there
/// (DirectStorage's reads into physical pages, at the addresses the title
/// has them mapped; `crate::watch::title_memory_written`), since a texture
/// pass last took the ranges ([`page_written`]). Kept apart from
/// [`REMAPPED`] so that what such writes do is counted by itself.
static PAGE_WRITTEN: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// Since the start: such ranges kept for a pass; ranges dropped because no
/// pass took them; slots of placed textures that held bytes of them when a
/// pass took them; of those, the slots whose texture had been uploaded
/// before the write (out of the queue, or in it after an upload): they are
/// the ones that kept the bytes from before, and the ones made due when
/// `VICTORY_PAGE_WRITES` asks for it.
pub(crate) static PAGE_WRITES: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Frames from the pass that takes a written range to the look at its
/// slots: the levels of one texture arrive in a few requests, and a look
/// two frames on takes those of the next frame with it.
const PAGE_WRITE_AFTER: u64 = 2;

/// The bytes of a write the guards do not see are in title memory `[at,
/// at + len)`: the placed textures there changed with no descriptor
/// written and nothing mapped. Kept for the next texture pass
/// ([`HostHeap::texture_slots_page_written`]), as [`remapped`] keeps its
/// ranges; locks one mutex and calls nothing.
pub(crate) fn page_written(at: usize, len: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    /// Ranges kept until a pass takes them.
    const MOST: usize = 1 << 15;
    let (start, end) = (at as u64, at.saturating_add(len) as u64);
    if end <= SPANNED[0].load(Relaxed) || start >= SPANNED[1].load(Relaxed) {
        return;
    }
    let mut ranges = PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
    PAGE_WRITES[0].fetch_add(1, Relaxed);
    if let Some(last) = ranges.last_mut()
        && last.1 == start
    {
        last.1 = end;
        return;
    }
    if ranges.len() >= MOST {
        PAGE_WRITES[1].fetch_add(ranges.len() as u64, Relaxed);
        ranges.clear();
    }
    ranges.push((start, end));
}

/// Title memory the runtime mapped, unmapped or is about to write since a
/// texture pass last took the ranges ([`remapped`]).
static REMAPPED: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// The lowest start and the highest end of any span of [`Spans`] so far
/// (the start is `u64::MAX` until there is one): what the runtime does to
/// memory outside is none of the texture pass's business.
static SPANNED: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(u64::MAX),
    std::sync::atomic::AtomicU64::new(0),
];

/// Since the start: slots whose view a newer view of other memory there
/// made stale; ranges of memory noted as mapped, unmapped or written;
/// ranges dropped because no pass took them; slots made due by such
/// ranges; and made slots whose memory was found unmapped (made null).
pub(crate) static STALE: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// When a view the title writes makes older views of other memory stale
/// ([`Rule`]): where it starts in the block of their smallest levels and
/// overlaps them, by default; `VICTORY_STALE_TEXTURES=head`: wherever it
/// starts in that block; `=0`: never, as before; `=overlap`: wherever their
/// spans overlap, the rule until run 188.
fn stale_rule() -> Rule {
    static RULE: std::sync::OnceLock<Rule> = std::sync::OnceLock::new();
    *RULE.get_or_init(|| match std::env::var("VICTORY_STALE_TEXTURES").as_deref() {
        Ok("0") => Rule::Never,
        Ok("overlap") => Rule::Overlap,
        Ok("head") => Rule::Head,
        _ => Rule::Start,
    })
}

/// The runtime mapped or unmapped title memory `[at, at + len)`, or is
/// about to write it through the kernel (`crate::watch`): the placed
/// textures there may have arrived, gone, or changed with no descriptor
/// written. The range is kept for the next texture pass
/// ([`HostHeap::texture_slots_remapped`]). Called with the runtime's own
/// locks held: this locks one mutex of its own and calls nothing.
pub(crate) fn remapped(at: usize, len: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    /// Ranges kept until a pass takes them. Raised above 32 Ki and coalesced
    /// with [`join`] before ever dropping so bursty multi-threaded streaming
    /// while driving does not lose texture arrival notifications.
    const MOST: usize = 1 << 17;
    let (start, end) = (at as u64, at.saturating_add(len) as u64);
    if end <= SPANNED[0].load(Relaxed) || start >= SPANNED[1].load(Relaxed) {
        return;
    }
    let mut ranges = REMAPPED.lock().unwrap_or_else(|e| e.into_inner());
    STALE[1].fetch_add(1, Relaxed);
    // Pages are mapped one after the other.
    if let Some(last) = ranges.last_mut()
        && last.1 == start
    {
        last.1 = end;
        return;
    }
    if ranges.len() >= MOST {
        join(&mut ranges);
        if ranges.len() >= MOST {
            // No pass runs (no shader that picks textures by index is bound):
            // the slots there are looked at when they are due, as before.
            STALE[2].fetch_add(ranges.len() as u64, Relaxed);
            ranges.clear();
        }
    }
    ranges.push((start, end));
}

/// Ranges of memory, those that touch made one (DexNom/VIctory 921d8d3b:
/// several threads map and write, some 5,000 ranges a frame, the same
/// textures' over and over, and each was looked up).
fn join(ranges: &mut Vec<(u64, u64)>) {
    ranges.sort_unstable();
    ranges.dedup_by(|next, last| {
        if next.0 > last.1 {
            return false;
        }
        last.1 = last.1.max(next.1);
        true
    });
}

/// Frames for which a slot a draw read through a table counts as a table's
/// slot ([`HostHeap::tabled`]).
const TABLED_FRAMES: u64 = 240;

/// Frames a write of a table's slot waits in the queue for the draw that
/// reads it, before the slot is taken for one shaders pick by index.
/// Frames as `crate::frame::current` counts them: in its opening cutscene
/// The title begins two or three of them per frame it presents
/// (435 begun in the 353 s of run 52's, for some 140 presented).
const TABLED_GRACE: u64 = 8;

/// Frames for which a record copied into a slot a draw read through a
/// table is left to such a draw ([`HostHeap::copied_tabled`]).
const COPIED_FRAMES: u32 = 8;

/// Frames a record copied into any other slot waits for one, before it is
/// taken for one shaders pick by index ([`HostHeap::copied_wait`]).
const COPIED_GRACE: u64 = 4;

/// In [`HostHeap::tabled`]: a draw read the slot in that frame.
const TABLED_READ: u32 = 1 << 31;

/// Since the start: writes of texture views into slots that count as a
/// table's (due later), and slots that left the queue because a draw read
/// them through a table.
pub(crate) static TABLED_WRITES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether slots draws read through tables leave the queue of textures
/// picked by index; `VICTORY_TABLED_TEXTURES=1` keeps them in it as
/// before.
fn tabled_out() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TABLED_TEXTURES").is_none_or(|v| v != "1"))
}

/// What the queue of textures picked by index knows of a title slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Waiting {
    /// The frame from which the slot is due.
    due: u64,
    /// The frame it was written in.
    written: u64,
    /// Which write of the queue put it here: the pass hands it back with
    /// what it did, so a slot written again meanwhile stays as written.
    write: u64,
    /// Looks in a row that found nothing to upload (its memory not mapped,
    /// or no more of it than at the last upload).
    looks: u8,
    /// Bytes of its memory that were mapped when it was last uploaded
    /// without all of it there; 0: not uploaded yet.
    mapped: u64,
    /// For a slot uploaded whole and looked at again
    /// ([`TextureQueue::recheck`]): where its memory is (address, bytes),
    /// the fingerprint it had at the upload, how many looks found it
    /// unchanged, and the frame of the upload. A fingerprint of 0: none.
    checked: (u64, u64, u64, u8, u64),
    /// When the slot first waited for this (`crate::host::now_ms`), for
    /// `crate::texlate`: kept over writes until it is brought up to date;
    /// and whether it waited for its memory meanwhile.
    since: u64,
    waited: bool,
    /// When a look last found its memory away (or no more of it): 0 none.
    away: u64,
}

/// Whether a slot of the queue waited for its memory: a look found it away
/// (or no more of it than before), or it was uploaded in part. Not a slot
/// uploaded whole that waits for a look again (`TextureQueue::recheck`),
/// whose `looks` is 1 too.
fn waited(w: &Waiting) -> bool {
    w.waited || (w.looks > 0 && w.checked.2 == 0) || w.mapped > 0
}

/// The queue of title slots whose texture view waits to be brought up to
/// date for shaders that pick textures by index: which are due, and in
/// which order (no host heap needed, so it is tested without one).
#[derive(Default)]
pub(crate) struct TextureQueue {
    slots: std::collections::HashMap<u32, Waiting, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// Writes counted over the run, shared by the shards of a heap's queue
    /// ([`TextureShards`]): each write's number is the run's order.
    writes: std::sync::Arc<std::sync::atomic::AtomicU64>,
    /// Slots held back because the card had no room for the host copy
    /// they need ([`TextureQueue::hold`]), each with the write it was
    /// held as.
    held: std::collections::BTreeMap<u32, u64>,
    /// Which slots are in `slots`, for those who only want one out
    /// ([`Queued`]).
    queued: std::sync::Arc<Queued>,
}

/// A bit for each slot of a heap's [`TextureQueue`], changed under its lock
/// and read without it: most of the 50,000 descriptors a frame written,
/// looked at and made are not textures, and all of them took that lock to
/// take nothing out of the queue (12 ms a frame of waiting, run city1).
/// Empty: not known.
#[derive(Default)]
pub(crate) struct Queued(Box<[std::sync::atomic::AtomicU64]>);

impl Queued {
    fn new(slots: u32) -> Queued {
        Queued((0..slots.div_ceil(64)).map(|_| std::sync::atomic::AtomicU64::new(0)).collect())
    }

    fn set(&self, slot: u32, there: bool) {
        use std::sync::atomic::Ordering::SeqCst;
        if let Some(word) = self.0.get(slot as usize / 64) {
            let bit = 1 << (slot % 64);
            if there {
                word.fetch_or(bit, SeqCst);
            } else {
                word.fetch_and(!bit, SeqCst);
            }
        }
    }

    /// Whether `slot` may be in the queue.
    fn may(&self, slot: u32) -> bool {
        let word = self.0.get(slot as usize / 64);
        word.is_none_or(|w| w.load(std::sync::atomic::Ordering::Acquire) >> (slot % 64) & 1 != 0)
    }
}

/// Slots due of a [`TextureQueue`], of those looked at before and of the
/// others: the frame each was written in, the slot and its write's number.
type Due = [Vec<(u64, u32, u64)>; 2];

impl TextureQueue {
    /// The number of a new write ([`TextureQueue::writes`]).
    fn next_write(&self) -> u64 {
        self.writes.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1
    }

    fn insert(&mut self, index: u32, waiting: Waiting) {
        if self.slots.insert(index, waiting).is_none() {
            self.queued.set(index, true);
        }
    }

    fn take_out(&mut self, index: u32) -> bool {
        let was = self.slots.remove(&index).is_some();
        if was {
            self.queued.set(index, false);
        }
        was
    }

    /// A texture view was written into slot `index` in `frame`, due from
    /// frame `due`. `seen`: it was not written, a draw or the pass made
    /// the host slot from a view the queue may hold already, which then
    /// stays as it is.
    fn written(&mut self, index: u32, frame: u64, due: u64, seen: bool) {
        if seen && self.slots.contains_key(&index) {
            return;
        }
        let write = self.next_write();
        let (since, waited, away) = self.kept(index);
        self.insert(index, Waiting { due, written: frame, write, looks: 0, mapped: 0, checked: (0, 0, 0, 0, 0), since, waited, away });
    }

    /// What a slot written again keeps of its wait.
    fn kept(&self, index: u32) -> (u64, bool, u64) {
        match self.slots.get(&index) {
            // A slot uploaded whole that waits for a look again (`recheck`)
            // was up to date: a write now starts a wait of its own. (It kept
            // the first write's time, and counted as one that waited for its
            // memory, `looks` being 1: a texture the title wrote again with
            // more levels some seconds after its first upload made the
            // line's "after waiting for memory" 16 s at the half.)
            Some(w) if w.checked.2 == 0 => (w.since, waited(w), w.away),
            _ => (crate::host::now_ms(), false, 0),
        }
    }

    /// When slot `index` began to wait, whether it waited for its memory,
    /// when a look last found that away, and whether this look is a timed
    /// one ([`TextureQueue::later`]) rather than one news of the slot
    /// asked for (a write, [`TextureQueue::changed`]; both start the looks
    /// again from 0) or a look again after an upload.
    fn since(&self, index: u32) -> Option<(u64, bool, u64, bool)> {
        // (A slot uploaded whole and found changed by a look again was
        // written long before: not timed, `crate::texlate::note` passes over
        // a time of 0.)
        self.slots.get(&index).map(|w| {
            let since = if w.checked.2 != 0 { 0 } else { w.since };
            (since, waited(w), w.away, w.looks > 0 && w.checked.2 == 0)
        })
    }

    fn remove(&mut self, index: u32) {
        self.take_out(index);
    }

    /// Up to `max` slots due at `frame`, each with its write number, in
    /// the order to serve them:
    /// - first the ones looked at before (their memory was not mapped, or
    ///   only part of it): the look is a query, and memory that has
    ///   arrived since is what the title streamed in last;
    /// - then the others, the newest write first and the oldest next, in
    ///   turns: slot order served the low slots of a backlog of
    ///   25,000-40,000 while the textures of the shot on screen waited
    ///   (run 52: 98% of the drawn pixels had no colour texture in the
    ///   first 3D frames).
    #[cfg(test)]
    fn due(&self, frame: u64, max: usize) -> Vec<(u32, u64)> {
        Self::in_order(self.all_due(frame), max)
    }

    /// The slots due at `frame`, for [`TextureQueue::in_order`].
    #[cfg(test)]
    fn all_due(&self, frame: u64) -> Due {
        let mut due = Due::default();
        for (&index, w) in self.slots.iter().filter(|(_, w)| w.due <= frame) {
            due[usize::from(w.looks == 0 && w.mapped == 0)].push((w.written, index, w.write));
        }
        due
    }

    /// What [`TextureQueue::due`] says of `due` (with nothing held: some
    /// ten thousand slots are partially selected in O(N) rather than fully
    /// sorted when `max` is smaller than the backlog).
    fn in_order([mut again, mut fresh]: Due, max: usize) -> Vec<(u32, u64)> {
        if max == 0 {
            return Vec::new();
        }
        // By the number of the write, counted over the run.
        let newest_first = |a: &(u64, u32, u64), b: &(u64, u32, u64)| b.2.cmp(&a.2);
        // Reserve at least half of `max` for brand-new (`fresh`) textures when
        // any are waiting so a backlog of `recheck` / `handed` / `again` slots
        // can never starve newly streamed world/road textures.
        let fresh_reserve = if fresh.is_empty() { 0 } else { fresh.len().min(max / 2) };
        let again_cap = max - fresh_reserve;
        if again.len() > again_cap {
            again.select_nth_unstable_by(again_cap, newest_first);
            again.truncate(again_cap);
        }
        again.sort_unstable_by(newest_first);
        let need = max - again.len();
        let mut order = Vec::with_capacity(again.len() + need.min(fresh.len()));
        order.extend(again.iter().map(|&(_, index, write)| (index, write)));
        if need == 0 || fresh.is_empty() {
            return order;
        }
        if fresh.len() <= need {
            fresh.sort_unstable_by(newest_first);
            let (mut new, mut old) = (0, fresh.len());
            while new < old && order.len() < max {
                order.push((fresh[new].1, fresh[new].2));
                new += 1;
                if new < old && order.len() < max {
                    old -= 1;
                    order.push((fresh[old].1, fresh[old].2));
                }
            }
            return order;
        }
        let hi = need.div_ceil(2);
        let lo = need / 2;
        fresh.select_nth_unstable_by(hi, newest_first);
        fresh[..hi].sort_unstable_by(newest_first);
        if lo > 0 {
            let tail = &mut fresh[hi..];
            let split = tail.len() - lo;
            tail.select_nth_unstable_by(split, newest_first);
            tail[split..].sort_unstable_by(newest_first);
        }
        let len = fresh.len();
        for i in 0..hi {
            order.push((fresh[i].1, fresh[i].2));
            if i < lo {
                let oldest = fresh[len - 1 - i];
                order.push((oldest.1, oldest.2));
            }
        }
        order
    }

    /// The entry of `index` if it is still the write the pass was handed.
    fn same(&mut self, index: u32, write: u64) -> Option<&mut Waiting> {
        self.slots.get_mut(&index).filter(|w| w.write == write)
    }

    /// Whether slot `index` is here as `write` and due at `frame`.
    fn due_as(&self, index: u32, write: u64, frame: u64) -> bool {
        self.slots.get(&index).is_some_and(|w| w.write == write && w.due <= frame)
    }

    /// The write as which slot `index` is here, if it is due by `frame`.
    fn due_by(&self, index: u32, frame: u64) -> Option<u64> {
        self.slots.get(&index).filter(|w| w.due <= frame).map(|w| w.write)
    }

    /// Slot `index` is up to date: out of the queue until written again.
    fn done(&mut self, index: u32, write: u64) {
        if self.same(index, write).is_some() {
            self.take_out(index);
        }
    }

    /// Nothing to upload at slot `index` now: looked at again after 1, 2,
    /// 4, ... frames, at most `most`.
    fn later(&mut self, index: u32, write: u64, frame: u64, most: u64) {
        if let Some(w) = self.same(index, write) {
            w.due = frame + (1u64 << w.looks.min(16)).min(most.max(1));
            w.looks = w.looks.saturating_add(1);
            w.away = crate::host::now_ms();
        }
    }

    /// The card has no room for the host copy slot `index` needs: it is
    /// not handed out again before frame `due`, or before the card has
    /// room again ([`TextureQueue::room`]). Nothing else of it changes: it
    /// is not a slot "waiting for its memory", and when it is due it has
    /// its old place among the slots never looked at. (It stayed due, so
    /// every pass on a full card looked at the same few hundred slots
    /// again and stopped there, and the slots behind them were never
    /// reached: the ones whose host copy exists and only wants bringing up
    /// to date, and the ones whose memory went, which is what lets host
    /// copies go and makes room.)
    fn hold(&mut self, index: u32, write: u64, due: u64) {
        if let Some(w) = self.same(index, write) {
            w.due = w.due.max(due);
            self.held.insert(index, write);
        }
    }

    /// The card has room again at `frame`: the slots held back for lack of
    /// it are due now, as if they had never been held. Returns how many.
    fn room(&mut self, frame: u64) -> usize {
        let held = std::mem::take(&mut self.held);
        let mut back = 0;
        for (index, write) in held {
            if let Some(w) = self.same(index, write) {
                w.due = w.due.min(frame);
                back += 1;
            }
        }
        back
    }

    /// Slot `index` was uploaded with `mapped` bytes of its memory there,
    /// not all of it: looked at again from frame `due`.
    fn partly(&mut self, index: u32, write: u64, due: u64, mapped: u64) {
        if let Some(w) = self.same(index, write) {
            (w.due, w.looks, w.mapped) = (due, 0, mapped.max(1));
        }
    }

    /// Slot `index` was uploaded whole from memory `at` (address, bytes)
    /// with fingerprint `print`: looked at again from frame `due`, for a
    /// title that fills a texture's memory after it wrote the view (the
    /// `looks`-th such look; `uploaded` is the upload's frame).
    #[allow(clippy::too_many_arguments)]
    fn recheck(&mut self, index: u32, write: u64, due: u64, at: (u64, u64), print: u64, looks: u8, uploaded: u64) {
        if let Some(w) = self.same(index, write) {
            (w.due, w.looks, w.mapped) = (due, 1, 0);
            w.checked = (at.0, at.1, print, looks, uploaded);
        }
    }

    /// What [`TextureQueue::recheck`] noted of slot `index`, if it is
    /// waiting for such a look.
    fn checked(&self, index: u32) -> Option<(u64, u64, u64, u8, u64)> {
        self.slots.get(&index).map(|w| w.checked).filter(|c| c.2 != 0)
    }

    /// The memory slot `index`'s texture lies in was mapped, unmapped or
    /// written in `frame`: the slot is looked at from frame `due` as one
    /// written now, whatever was known of it (a pass at work on it does
    /// not take it out).
    fn changed(&mut self, index: u32, frame: u64, due: u64) {
        let write = self.next_write();
        let due = self.slots.get(&index).map_or(due, |w| w.due.min(due));
        let (since, waited, away) = self.kept(index);
        self.insert(index, Waiting { due, written: frame, write, looks: 0, mapped: 0, checked: (0, 0, 0, 0, 0), since, waited, away });
    }

    /// Bytes of slot `index`'s memory that were mapped at its last upload
    /// (0: not uploaded, or all of it was).
    fn mapped(&self, index: u32) -> u64 {
        self.slots.get(&index).map_or(0, |w| w.mapped)
    }

    /// Single-pass collection of slots due at `frame` (when `collect_due`) and
    /// [`TextureQueue::census`] counts, avoiding scanning `self.slots` twice
    /// per shard on every texture pass piece.
    fn due_and_census(&self, frame: u64, collect_due: bool, due: &mut Due) -> [u64; 5] {
        let mut c = [self.slots.len() as u64, 0, 0, 0, 0];
        for (&index, w) in &self.slots {
            if w.mapped > 0 {
                c[3] += 1;
            } else if w.looks > 0 && w.checked.2 == 0 {
                // (Not a slot uploaded whole that waits for a look again,
                // `recheck`: its `looks` is 1 too, and those were counted
                // here as waiting for their memory.)
                c[2] += 1;
            }
            if w.due <= frame {
                c[1] += 1;
                c[4] = c[4].max(frame.saturating_sub(w.written));
                if collect_due {
                    due[usize::from(w.looks == 0 && w.mapped == 0)].push((w.written, index, w.write));
                }
            }
        }
        c
    }

    /// For the frame line: slots in the queue; of them due at `frame`;
    /// waiting for their memory (looked at, never uploaded); uploaded in
    /// part; and the frames the oldest due one has waited since its write.
    #[cfg(test)]
    fn census(&self, frame: u64) -> [u64; 5] {
        let mut unused = Due::default();
        self.due_and_census(frame, false, &mut unused)
    }
}

/// A heap's queue of textures picked by index, in shards by slot, each
/// under a lock of its own (`VICTORY_TEXTURE_SHARDS`, on; `0`: one, as
/// before).
///
/// With one lock, every texture view a translating thread wrote or made
/// waited there behind the others and behind the texture pass, which holds
/// it while it goes through the whole queue (some 8,000 slots) for what is
/// due: `queue_texture` and `texture_slot_tabled` waiting for it were 3.6 %
/// of the translating threads' wall time in steady driving and the largest
/// lock wait they had (profile of play-20261127-152416, 12 threads). Slot by
/// slot, nothing of the queue looks at two slots together but the passes
/// over all of them, which now take the shards one after another; the
/// writes' numbers stay one count over the run ([`TextureQueue::writes`]).
#[repr(align(128))]
struct PaddedTextureQueue(Mutex<TextureQueue>);

pub(crate) struct TextureShards {
    shards: Box<[PaddedTextureQueue]>,
    writes: std::sync::Arc<std::sync::atomic::AtomicU64>,
    /// log2 of the shards.
    bits: u32,
}

impl TextureShards {
    /// Shards when sharded: cache-line-padded, 64 of them (4x lower contention across 12 list threads).
    const BITS: u32 = 6;

    fn new(queued: &std::sync::Arc<Queued>) -> TextureShards {
        Self::with_bits(queued, if crate::toggled!("VICTORY_TEXTURE_SHARDS") { Self::BITS } else { 0 })
    }

    fn with_bits(queued: &std::sync::Arc<Queued>, bits: u32) -> TextureShards {
        let writes = std::sync::Arc::<std::sync::atomic::AtomicU64>::default();
        let shards = (0..1usize << bits)
            .map(|_| PaddedTextureQueue(Mutex::new(TextureQueue { queued: queued.clone(), writes: writes.clone(), ..Default::default() })))
            .collect();
        TextureShards { shards, writes, bits }
    }

    /// The shard of slot `index`, locked. Slots side by side (a table's) lie
    /// in different shards.
    fn of(&self, index: u32) -> std::sync::MutexGuard<'_, TextureQueue> {
        let shard = if self.bits == 0 { 0 } else { index.wrapping_mul(0x9E37_79B1) as usize >> (32 - self.bits) };
        crate::list::thin::locked(&self.shards[shard].0, crate::list::thin::Cost::TextureQueue)
    }

    /// Every shard in turn, each locked while `f` looks at it.
    fn each(&self, mut f: impl FnMut(&mut TextureQueue)) {
        for shard in self.shards.iter() {
            f(&mut shard.0.lock().unwrap_or_else(|e| e.into_inner()));
        }
    }

    /// Writes counted so far.
    fn writes(&self) -> u64 {
        self.writes.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Up to `max` slots due at `frame` over all the shards, in the order
    /// one queue would serve them ([`TextureQueue::in_order`]), and the
    /// census of all ([`TextureQueue::census`]).
    fn due(&self, frame: u64, max: usize) -> (Vec<(u32, u64)>, [u64; 5]) {
        let mut due = Due::default();
        let mut census = [0u64; 5];
        self.each(|textures| {
            let c = textures.due_and_census(frame, max != 0, &mut due);
            for (sum, n) in census.iter_mut().zip(c).take(4) {
                *sum += n;
            }
            census[4] = census[4].max(c[4]);
        });
        (TextureQueue::in_order(due, max), census)
    }
}

/// Whether `view` is of a texture the title may fill itself: a texture it
/// placed in memory, or a texture object.
pub(crate) fn is_texture_view(view: &View) -> bool {
    match view {
        View::Placed(false, resource, _) => resource[0] != 1,
        View::Shader(r, _) => crate::resource::buffer_bytes(*r as crate::object::This).is_none(),
        _ => false,
    }
}

/// Buffer views left null because the host would refuse them
/// ([`buffer_view_ok`]), since the start.
pub(crate) static REFUSED_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether the host device is gone, and why (the first time it is asked
/// after that): for passes that make many views, to name the one that did
/// it.
pub(crate) fn device_removed() -> Option<String> {
    let host = host()?;
    // SAFETY: a plain query.
    let reason = unsafe { host.device.GetDeviceRemovedReason() };
    reason.err().map(|e| e.to_string())
}

/// Writes of title view-heap slots with a placed texture view and with a
/// view of a texture object, since the start (diagnostic counts).
pub(crate) static PLACED_TEXTURE_SLOTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static OBJECT_TEXTURE_SLOTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Bytes per element of a buffer view, as the console's descriptor holds
/// them for indexed reads (structured: the stride; raw: 1, the index is the
/// byte; typed: the format's); `None` if `view` is not a buffer view.
fn view_stride(view: &View) -> Option<u32> {
    let (stride, raw, format) = view_elements(view)?;
    Some(if stride > 0 {
        stride
    } else if raw {
        1
    } else {
        crate::resource::element(format).map_or(0, |(bytes, _)| bytes as u32)
    })
}

/// Integer format flags (`VIEW_INTEGER`, `VIEW_SIGNED`) for a PC DXGI format.
fn format_integer_kind(format: u32) -> u32 {
    use victory_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
    match format {
        3 | 7 | 12 | 17 | 25 | 30 | 36 | 42 | 50 | 57 | 62 => VIEW_INTEGER,
        4 | 8 | 14 | 18 | 32 | 38 | 43 | 52 | 59 | 64 => VIEW_INTEGER | VIEW_SIGNED,
        _ => 0,
    }
}

/// What else the table of strides says of a view: whether a typed buffer or
/// texture view has an integer format (`VIEW_INTEGER`, `VIEW_SIGNED`), and
/// whether a view is a UAV (`VIEW_UAV`).
fn view_kind(view: &View) -> u32 {
    use victory_shader::emit::VIEW_UAV;
    let uav = match view {
        View::Unordered(..) | View::Placed(true, ..) => VIEW_UAV,
        _ => 0,
    };
    if let Some((stride, raw, format)) = view_elements(view) {
        let int = if stride == 0 && !raw { format_integer_kind(format) } else { 0 };
        return uav | int;
    }
    let format = match view {
        View::Shader(r, desc) | View::Unordered(r, _, desc) => match desc {
            Some(d) if d[0] != 0 => crate::resource::pc_format(d[0]),
            _ => crate::resource::default_view_kind(*r as crate::object::This)
                .map_or(0, |(f, _)| crate::resource::pc_format(f)),
        },
        View::Placed(_, resource, desc) if resource[0] != 1 => {
            let raw = if desc[0] != 0 { desc[0] } else { resource[8] };
            crate::resource::pc_format(raw)
        }
        _ => 0,
    };
    uav | format_integer_kind(format)
}

/// A buffer view's structure stride, whether it is raw, and its format;
/// `None` if `view` is not a buffer view.
pub(crate) fn view_elements(view: &View) -> Option<(u32, bool, u32)> {
    const BUFFER: u32 = 1;
    let (words, unordered): (&[u32; 10], bool) = match view {
        View::Shader(_, Some(d)) if d[1] == BUFFER => (d, false),
        View::Unordered(_, _, Some(d)) if d[1] == BUFFER => (d, true),
        View::Placed(unordered, resource, d) if resource[0] == BUFFER => {
            (d[..10].try_into().ok()?, *unordered)
        }
        _ => return None,
    };
    // SAFETY: buffer views' union members.
    Some(unsafe {
        if unordered {
            let d = uav_desc(words);
            let b = d.Anonymous.Buffer;
            (b.StructureByteStride, b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0, d.Format.0 as u32)
        } else {
            let d = srv_desc(words);
            let b = d.Anonymous.Buffer;
            (b.StructureByteStride, b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0, d.Format.0 as u32)
        }
    })
}

/// Whether a buffer view that begins `offset` bytes into its host copy begins
/// where no host view can: raw views begin on 16 bytes, others on a multiple
/// of their elements (`stride` of a structured one, which is made raw where it
/// can be, `element` of a typed one). The console's begin on any dword, and
/// the title puts parameter blocks at ring positions: a raw view of 128 bytes
/// at 8 (the colour table bakes'), structured ones of elements that are no
/// divisor of their place (the culling's 456-byte constants). Such a view gets
/// a copy of its own bytes ([`crate::shadow::exact`]). With no raw twin,
/// an untyped structured view also needs that copy to be 16-byte aligned.
/// A typed view of 12-byte elements also needs its own copy when its start
/// is a multiple of 16 but not a multiple of 12.
fn off_elements(offset: u64, stride: u32, raw: bool, element: u64, has_raw_twins: bool) -> bool {
    let needs_raw = stride > 0 && stride.is_multiple_of(4) && !has_raw_twins;
    if raw || needs_raw {
        !offset.is_multiple_of(16)
    } else if stride > 0 {
        !offset.is_multiple_of(16) && !offset.is_multiple_of(u64::from(stride))
    } else {
        element > 0 && !offset.is_multiple_of(element)
    }
}

/// Whether `view` has a raw twin when its host slot is made ([`raw_twins`]):
/// a buffer view or a constant buffer's.
fn twinned(view: &View) -> bool {
    matches!(view, View::Constant(..)) || view_elements(view).is_some()
}

/// Whether views off their copy's elements get a copy of their own bytes. On by
/// default; `VICTORY_VIEW_BYTES=0` leaves them null, as before.
fn view_bytes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_BYTES").is_none_or(|v| v != "0"))
}

/// `VICTORY_OFF16_COPIES=1` (off): a shader view of a buffer that does not
/// begin on 16 bytes of its host copy gets a copy of its own bytes, which
/// begins where it does, so that its raw twin needs no moving
/// ([`move_raw`]). For a host whose raw views cannot be moved (the frame
/// line's "null" twins): shaders read zeros through those twins. Costs a
/// copy of at least 64 KiB for each such view (over 1,000 a frame in the
/// world on an RX 9070 XT), and a copy made from title memory does not
/// show what a shader wrote into the buffer's own copy. Not for views
/// shaders write.
fn off16_copies() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_OFF16_COPIES").is_some_and(|v| v == "1"))
}

/// The copy the buffer view of `[start, start + len)` is made on: `shadow`, the one
/// its buffer has, or one of the view's own bytes ([`off_elements`]).
/// `None`: `shadow` itself, as nearly always.
fn view_home(
    shadow: &std::sync::Arc<crate::shadow::Shadow>,
    start: u64,
    len: u64,
    (stride, raw, format): (u32, bool, u32),
    unordered: bool,
) -> Option<std::sync::Arc<crate::shadow::Shadow>> {
    let offset = shadow.offset_in(start).map(|_| shadow.offset(start))?;
    if !view_bytes() {
        return None;
    }
    let element = crate::resource::element(format).map_or(0, |(bytes, _)| bytes);
    // Pick the same copy when creating the descriptor and when refreshing it,
    // even if the latter lookup comes before the title creates its view heap.
    if stride > 0 {
        probe_view_limit();
    }
    let has_raw_twins = victory_shader::emit::raw_views() != 0;
    // (`VICTORY_OFF16_COPIES=1`: a shader view off 16 bytes too, whose raw
    // twin would have to be moved, [`off16_copies`].)
    let off16 = has_raw_twins && !unordered && !offset.is_multiple_of(16) && off16_copies();
    if !off16 && !off_elements(offset, stride, raw, element, has_raw_twins) {
        return None;
    }
    crate::shadow::exact(start, len).filter(|exact| !std::sync::Arc::ptr_eq(exact, shadow))
}

/// For device-removed reports: what the slots of the title's view heap that
/// the words of user data may name hold now ([`crate::host::indirects`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn describe_slots(words: &[u32]) -> Vec<(usize, u32, String)> {
    super::with_view_heap(|host| {
        crate::host::indirects::slots(words, host.count, 6)
            .into_iter()
            .take(24)
            .map(|(word, slot)| (word, slot, host.describe_slot(slot).unwrap_or_default()))
            .collect()
    })
    .unwrap_or_default()
}

/// For `crate::book`: the bytes of up to `n` descriptors of the view heap from
/// slot `at` on (from the first twin on, where `at` lies before it and past
/// the others), as the card's heap has them: the first slot, the bytes, and
/// the slot behind the last one worth reading.
#[cfg(feature = "diagnostics")]
pub(crate) fn shown_bytes(at: u32, n: u32) -> Option<(u32, Vec<u8>, u32)> {
    super::with_view_heap(|host| {
        let own = host.count + host.dynamic;
        let end = if host.raw == 0 { own } else { host.raw + own };
        let at = if at >= own && at < host.raw { host.raw } else { at };
        let stop = if at < own { own } else { end };
        let n = n.min(stop.saturating_sub(at));
        if n == 0 || host.step != 32 {
            return None;
        }
        let mut bytes = vec![0u8; n as usize * 32];
        crate::host::read_into(host.cpu(at).ptr as *const u8, &mut bytes).then_some((at, bytes, end))
    })?
}

/// For `crate::book`: what our books say of a slot of the view heap.
#[cfg(feature = "diagnostics")]
pub(crate) fn slot_story(slot: u32) -> String {
    use std::sync::atomic::Ordering::Relaxed;
    use windows::core::Interface;
    super::with_view_heap(|host| {
        let (index, twin) = if host.raw != 0 && slot >= host.raw { (slot - host.raw, true) } else { (slot, false) };
        let mut text = if index < host.count {
            format!("title slot {index}, made from {}", host.describe_slot(index).unwrap_or_default())
        } else {
            let taken = host.next.lock().unwrap_or_else(|e| e.into_inner()).1.get((index - host.count) as usize).copied();
            format!("dynamic slot {} (taken {taken:?})", index - host.count)
        };
        if twin {
            let made = host.twins.get(index as usize).map(|t| t.load(Relaxed));
            text.push_str(&format!(", its raw twin (made {made:?})"));
        }
        if let Some(at) = host.written.get(slot as usize) {
            text.push_str(&format!(", written last at {:.1} s", f64::from(at.load(Relaxed)) / 1e3));
        }
        let before = before_shard(index)
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .and_then(|map| map.get(&index).copied());
        if let Some((was, at, (started, finished), by)) = before {
            let what = match view_at(was as u32, (was >> 32) as u32) {
                _ if was == 0 => "nothing (or the neutral texture)".into(),
                None => "a view that is gone".into(),
                Some(view) => format!("{view:?}").chars().take(160).collect::<String>(),
            };
            text.push_str(&format!(
                ", changed ({by}) at {:.3} s with submissions {started} begun and {finished} finished, showed before: {what}",
                at as f64 / 1e3
            ));
        }
        let kept = host.kept_in(index);
        match kept {
            None => text.push_str(", holds nothing"),
            Some(resource) => {
                // SAFETY: a resource the slot holds.
                let d = unsafe { resource.GetDesc() };
                let gpu = if d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
                    // SAFETY: as above.
                    unsafe { resource.GetGPUVirtualAddress() }
                } else {
                    0
                };
                text.push_str(&format!(
                    ", holds {:#x}: dimension {} {}x{}x{} levels {} f{} at {gpu:#x}, {} references",
                    resource.as_raw() as usize,
                    d.Dimension.0,
                    d.Width,
                    d.Height,
                    d.DepthOrArraySize,
                    d.MipLevels,
                    d.Format.0,
                    crate::host::references(&resource)
                ));
            }
        }
        text
    })
    .unwrap_or_default()
}

/// Host heaps' GPU ranges (start, bytes, bytes per slot, sampler), for
/// device-removed reports: a shader indexing a heap past its end faults.
static GPU_RANGES: Mutex<Vec<(u64, u64, u64, bool)>> = Mutex::new(Vec::new());

/// For device-removed reports: where host GPU address `va` lies against
/// the host descriptor heaps.
pub(crate) fn near_heaps(va: u64) -> String {
    let ranges = GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner());
    let mut text = String::new();
    for &(start, bytes, step, sampler) in ranges.iter() {
        let kind = if sampler { "sampler" } else { "view" };
        let place = if va < start {
            format!("{:#x} below", start - va)
        } else if va < start + bytes {
            format!("inside, slot {}", (va - start) / step)
        } else {
            format!("{:#x} past its end (slot {})", va - start - bytes, (va - start) / step)
        };
        text.push_str(&format!("; {kind} heap {start:#x}+{bytes:#x}: {place}"));
    }
    text
}

/// The host's limit for shader-visible view heaps on resource binding
/// tiers 1 and 2; tier 3 hardware may take more.
const PORTABLE_VIEWS: u32 = 1_000_000;

/// The size of every host view heap on a host that takes more than
/// [`PORTABLE_VIEWS`] (AMD): the title's heap (a little over 1,000,000
/// views in the retail game) plus [`DYNAMIC`] fits with room to spare, and
/// the last slot is the null slot every view index at or past it reads.
const UNCAPPED_VIEWS: u32 = 1 << 21;

/// Where the raw twins of the title's slots start in a heap that has them
/// ([`raw_twins`]): past every slot a title's heap and the dynamic ones take.
const RAW_TWINS: u32 = 1 << 21;

/// Whether view heaps keep a raw twin of every buffer view of the title's
/// slots, which shaders read that pick buffers by an index they compute
/// (`victory_shader::emit::raw_views` says why; `VICTORY_RAW_VIEWS=0`: they
/// read the title's slots themselves, as before). Needs a host that takes
/// heaps of 2^22 views.
fn raw_twins() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RAW_VIEWS").is_none_or(|v| v != "0"))
}

/// Picks, once, the null slot at the end of every host view heap and tells
/// the translator now (`set_view_heap_limit`) instead of when the title's
/// heap is made: a shader keeps the limit it was translated with, and the
/// title makes 25 pipelines (their shaders translated at once) before it
/// makes its view heap. Called before a shader is translated and before a
/// view heap is made.
///
/// Every host clamps. A host that caps view heaps at [`PORTABLE_VIEWS`]
/// (NVIDIA) hung on a view index past the heap; one that does not (AMD
/// RDNA3, RX 7900 XT) took a page fault and removed the device on entering
/// the world: a compute program read view slot 16,777,088 (0xffff80) of a
/// heap of 1,507,328, past its end. Unclamped, that index is undefined on
/// any host.
pub(crate) fn probe_view_limit() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let Some(host) = host() else { return };
        let fits = |count: u32| {
            // SAFETY: plain heap creation; the heap is released at once.
            let made: windows::core::Result<ID3D12DescriptorHeap> = unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: count,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
            };
            made.is_ok()
        };
        let twins = raw_twins() && fits(2 * RAW_TWINS);
        if twins {
            victory_shader::emit::set_raw_views(RAW_TWINS);
        }
        // (The twins lie past the null slot.)
        let views = if twins {
            RAW_TWINS
        } else if fits(UNCAPPED_VIEWS) {
            UNCAPPED_VIEWS
        } else {
            PORTABLE_VIEWS
        };
        tracing::info!(
            views,
            raw_twins = twins,
            "host view heaps hold {views} views; view indices are clamped to the null slot at the end from the first shader on"
        );
        victory_shader::emit::set_view_heap_limit(views - 1);
        // (Its line with this one, at the start of the log.)
        if twins {
            let _ = raw_layout();
        }
    });
}

/// Slots past the title's in a view heap, for tables a draw needs made
/// afresh (constant buffers copied per draw). A list holds the slots it
/// took until it is reset (its submissions have run) or released.
/// 2^16 ran out in the world ("no free dynamic descriptor slots", run 11;
/// upstream PR #336 takes 2^18). On a host heap capped at 1,000,000 views
/// (NVIDIA) these come out of the title's slots, whose highest seen is
/// about 720,000: 2^17 left 868,000 of them, and ran out in the opening
/// cutscene (a frame asks for up to 16,000 tables while the frame before
/// still holds its own; a draw refused its table read slots never made
/// for it, and the card stopped within frames). 2^18 leaves 737,000; a
/// table past them is made afresh in these slots like any other.
pub(crate) const DYNAMIC: u32 = 1 << 18;

/// Maximum dynamic slots permitted on a host view heap capped at
/// [`PORTABLE_VIEWS`] (`1_000_000`, e.g. NVIDIA where `null == 999_999`):
/// `524,288` leaves nearly half the heap for direct title slots.
const PORTABLE_DYNAMIC_CAP: u32 = DYNAMIC << 1;

/// Default dynamic slots on a [`PORTABLE_VIEWS`]-capped host heap (NVIDIA)
/// without `VICTORY_DYNAMIC_SLOTS`: `393,216` (`1.5 * DYNAMIC`), leaving
/// `606,783` direct title slots. `DYNAMIC >> 1` (`131,072`) and even `DYNAMIC`
/// (`262,144`) ran out mid-frame on NVIDIA when 2-3 frames were in flight,
/// dropping hundreds of draws/frame (flashing geometry + late-list stalls).
const PORTABLE_DYNAMIC_DEFAULT: u32 = DYNAMIC + (DYNAMIC >> 1);

/// [`DYNAMIC`] for a heap of `count` title slots whose null slot is `null`
/// (0: none): up to four times as many where the host heap has the room (a
/// host that takes more than [`PORTABLE_VIEWS`]; `VICTORY_DYNAMIC_SLOTS`
/// sets the most). On a [`PORTABLE_VIEWS`]-capped host (NVIDIA), defaults to
/// [`PORTABLE_DYNAMIC_DEFAULT`] (`393,216`) and honours `VICTORY_DYNAMIC_SLOTS`
/// up to [`PORTABLE_DYNAMIC_CAP`] (`524,288`).
fn dynamic_slots_for(count: u32, null: u32, asked: Option<u32>, _nvidia_mode: bool) -> u32 {
    if null < PORTABLE_VIEWS {
        let ceiling = PORTABLE_DYNAMIC_CAP.min(null.saturating_sub(1));
        let floor = DYNAMIC.min(ceiling);
        return match asked {
            Some(n) => n.clamp(floor, ceiling),
            None => PORTABLE_DYNAMIC_DEFAULT.min(ceiling).max(floor),
        };
    }
    let most = asked.unwrap_or(DYNAMIC << 2);
    null.saturating_sub(count).min(most).max(DYNAMIC)
}

fn dynamic_slots(count: u32, null: u32) -> u32 {
    static ASKED: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    let asked = *ASKED.get_or_init(|| {
        std::env::var("VICTORY_DYNAMIC_SLOTS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
    });
    dynamic_slots_for(count, null, asked, victory_shader::emit::nvidia_mode())
}

impl Drop for HostHeap {
    /// The references its slots held ([`HostHeap::keep`]).
    fn drop(&mut self) {
        use windows::core::Interface;
        for slot in self.kept.iter() {
            let raw = slot.swap(std::ptr::null_mut(), std::sync::atomic::Ordering::AcqRel);
            if !raw.is_null() {
                // SAFETY: the slot owned this reference.
                drop(unsafe { ID3D12Resource::from_raw(raw) });
            }
        }
    }
}

impl HostHeap {
    pub(crate) fn new(sampler: bool, count: u32) -> Option<Self> {
        let host = host()?;
        let kind = if sampler {
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
        } else {
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        };
        let make = |count: u32| -> windows::core::Result<ID3D12DescriptorHeap> {
            // SAFETY: plain heap creation.
            unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: kind,
                        NumDescriptors: count,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
            }
        };
        // A view heap ends at the null slot shaders clamp view indices to
        // (`probe_view_limit`), whatever the title's own count: the title's
        // slots, then the dynamic ones, then null up to and with that slot.
        // Sampler heaps always back the full 2,048 hardware limit and reserve
        // slot 2,047 as a permanent null point sampler so `umin(index, 2047)`
        // in `victory-shader` never reads past smaller title sampler heaps.
        const SAMPLERS: u32 = 2048;
        if !sampler {
            probe_view_limit();
        }
        let null = if sampler {
            SAMPLERS - 1
        } else {
            victory_shader::emit::view_heap_limit()
        };
        let raw = if sampler { 0 } else { victory_shader::emit::raw_views() };
        let extra = if sampler { 0 } else { dynamic_slots(count, null) };
        let (heap, count, size) = if sampler {
            let fitted = count.min(SAMPLERS - 1);
            match make(SAMPLERS) {
                Ok(heap) => (heap, fitted, SAMPLERS),
                Err(e) => {
                    tracing::warn!(error = %e, count, sampler, "no host descriptor heap");
                    return None;
                }
            }
        } else if null == 0 {
            match make(count + extra) {
                Ok(heap) => (heap, count, count + extra),
                Err(e) => {
                    tracing::warn!(error = %e, count, sampler, "no host descriptor heap");
                    return None;
                }
            }
        } else {
            let size = if raw == 0 { null + 1 } else { 2 * raw };
            let fitted = if count + extra <= null {
                count
            } else {
                // shortcut: descriptors past the host's limit are left out; a title that reaches
                // them needs remapping. They read the null slot instead.
                tracing::warn!(count, "host view heap capped at {size}; views past it read a null slot");
                null - extra
            };
            match make(size) {
                Ok(heap) => (heap, fitted, size),
                Err(e) => {
                    tracing::warn!(error = %e, count, size, "no host view heap");
                    return None;
                }
            }
        };
        // SAFETY: a live heap.
        let (cpu, step) = unsafe {
            (
                heap.GetCPUDescriptorHandleForHeapStart().ptr,
                host.device.GetDescriptorHandleIncrementSize(kind),
            )
        };
        tracing::debug!(count, sampler, "host descriptor heap");
        // For the policy's "rest" (`crate::vram::tick`): a view heap is made
        // for 2^21 slots, twice that with raw twins, whatever the title's
        // count; the driver keeps shader-visible heaps in the card's memory.
        // Noted at the slots' size, the least the driver can take for them.
        {
            static SLOT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            let slot = crate::ledger::slot_in(&SLOT, "descriptor heaps the shaders see (slots times their size)", true);
            crate::ledger::note(&heap, slot, u64::from(size) * u64::from(step), || {
                format!("a {} heap of {size} slots", if sampler { "sampler" } else { "view" })
            });
        }
        // SAFETY: a live shader-visible heap.
        let gpu = unsafe { heap.GetGPUDescriptorHandleForHeapStart().ptr };
        GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner()).push((
            gpu,
            u64::from(size) * u64::from(step),
            u64::from(step),
            sampler,
        ));
        let strides = (!sampler)
            .then(|| {
                // The strides, then the views' title addresses
                // (`victory_shader::emit::VIEW_ADDRESSES`).
                let bytes = u64::from(victory_shader::emit::SLOT_STRIDES_BYTES);
                let (buffer, data) = host.upload_buffer(bytes)?;
                // SAFETY: the buffer's whole mapping; a live buffer.
                let gpu = unsafe {
                    std::ptr::write_bytes(data, 0, bytes as usize);
                    buffer.GetGPUVirtualAddress()
                };
                crate::host::name(&buffer, || "element strides by view heap slot".to_owned());
                Some((buffer, gpu, data as usize))
            })
            .flatten();
        let queued = std::sync::Arc::new(Queued::new(if sampler { 0 } else { count }));
        let h = HostHeap {
            buffer_sweep: Mutex::default(),
            buffer_frame: std::sync::atomic::AtomicU64::new(u64::MAX),
            handed: Mutex::default(),
            heap,
            cpu,
            gpu_start: gpu,
            step,
            count,
            dynamic: extra,
            sampler,
            raw,
            twins: (0..if raw == 0 { 0 } else { count + extra }).map(|_| std::sync::atomic::AtomicBool::new(false)).collect(),
            #[cfg(feature = "diagnostics")]
            written: (0..if sampler || !crate::book::on() { 0 } else { size })
                .map(|_| std::sync::atomic::AtomicU32::new(0))
                .collect(),
            made: Made::new(count as usize),
            quick: (0..count).map(|_| std::sync::atomic::AtomicU64::new(0)).collect(),
            copied: Mutex::new(Vec::new()),
            waiting: Mutex::default(),
            away: Mutex::default(),
            kept: (0..count + extra).map(|_| std::sync::atomic::AtomicPtr::new(std::ptr::null_mut())).collect(),
            next: Mutex::new(([u32::MAX; LANES], vec![false; extra as usize])),
            chunk_out: (0..extra.div_ceil(CHUNK)).map(|_| std::sync::atomic::AtomicU32::new(0)).collect(),
            lane_chunks: (0..LANES).map(|_| LaneChunk(Mutex::new((u32::MAX, 0)))).collect(),
            free: std::sync::atomic::AtomicU32::new(extra),
            too_long: std::sync::atomic::AtomicU32::new(u32::MAX),
            title_meta: (0..if strides.is_some() { count.min(victory_shader::emit::SLOT_STRIDES_COUNT) } else { 0 })
                .map(|_| {
                    (
                        std::sync::atomic::AtomicU32::new(0),
                        std::sync::atomic::AtomicU64::new(0),
                        std::sync::atomic::AtomicU32::new(0),
                    )
                })
                .collect(),
            strides,
            sizes: (0..if sampler { 0 } else { extra }).map(|_| std::sync::atomic::AtomicU32::new(0)).collect(),
            buffers: Slots::new(count as usize),
            changed: Slots::new(count as usize),
            textures: TextureShards::new(&queued),
            queued,
            tabled: (0..if sampler { 0 } else { count })
                .map(|_| std::sync::atomic::AtomicU32::new(0))
                .collect(),
            table_read: (0..if sampler { 0 } else { count })
                .map(|_| std::sync::atomic::AtomicU32::new(0))
                .collect(),
            placed: {
                let spans = std::sync::Arc::<Mutex<Spans>>::default();
                if !sampler {
                    PLACED_SPANS
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(std::sync::Arc::downgrade(&spans));
                }
                spans
            },
            spanned: Slots::new((count + extra) as usize),
        };
        // A slot never written is undefined: shaders reading one (a slot
        // the title wrote in a way we do not know, or a table entry no
        // used-resource entry names) read a wild address. Every slot starts
        // null instead.
        let started = std::time::Instant::now();
        if let Err(e) = h.fill_null(kind, size) {
            tracing::warn!(error = %e, "host descriptor heap not made null");
        }
        tracing::debug!(ms = started.elapsed().as_millis(), "host descriptor heap made null");
        Some(h)
    }

    /// Makes the first `total` slots null: one null slot in a CPU-side heap,
    /// doubled by copies to a block, the block copied over the heap.
    fn fill_null(&self, kind: D3D12_DESCRIPTOR_HEAP_TYPE, total: u32) -> windows::core::Result<()> {
        const BLOCK: u32 = 1 << 16;
        let Some(host) = host() else { return Ok(()) };
        // SAFETY: plain heap creation and copies inside live heaps.
        unsafe {
            let block: ID3D12DescriptorHeap =
                host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: BLOCK,
                    ..Default::default()
                })?;
            let start = block.GetCPUDescriptorHandleForHeapStart();
            let at = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: start.ptr + (i * self.step) as usize,
            };
            // (The twins are null buffer views.)
            let ends = if self.raw == 0 { [total, total] } else { [self.raw.min(total), total] };
            let mut done = 0;
            for (twin, end) in ends.into_iter().enumerate() {
                if done == end {
                    continue;
                }
                if self.sampler {
                    null_sampler(start);
                } else if twin == 1 {
                    null_buffer_view(start);
                } else {
                    null_view(start);
                }
                let mut filled = 1;
                while filled < BLOCK {
                    let n = filled.min(BLOCK - filled);
                    host.device.CopyDescriptorsSimple(n, at(filled), start, kind);
                    filled += n;
                }
                while done < end {
                    let n = BLOCK.min(end - done);
                    host.device.CopyDescriptorsSimple(n, self.cpu(done), start, kind);
                    done += n;
                }
            }
        }
        Ok(())
    }

    /// A plain point sampler at slot `index`, for sampler slots without a
    /// view.
    fn null_sampler(&self, index: u32) {
        null_sampler(self.at(index));
        self.put(index);
    }
}

/// A plain point sampler at `at`.
fn null_sampler(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MaxAnisotropy: 1,
        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
        ..Default::default()
    };
    // SAFETY: a slot of a sampler heap of ours.
    unsafe { host.device.CreateSampler(&desc, at) };
}

/// Cursors of the dynamic slots ([`HostHeap::dynamic`]): one for each thread
/// that translates lists and one for all other threads.
const LANES: usize = 33;

/// This thread's cursor of the dynamic slots: its own for a thread that
/// translates lists, so that the slots each takes lie together, away from
/// those of the others (`VICTORY_DYNAMIC_LANES`, on; `0`: one cursor for
/// all). Taken in turns from one cursor, neighbouring slots went to
/// different threads, and the lines of memory the slots' records, kept
/// resources and twin bits share went back and forth between them: in a
/// profile while moving, a tenth of the threads' time was the lock of a
/// kept resource's slot (`keep`).
fn lane() -> usize {
    crate::list::thin::lane().min(LANES - 1)
}

/// Dynamic slots a translating thread takes at a time ([`HostHeap::dynamic_chunked`]).
const CHUNK: u32 = 1024;

/// A lane's chunk and its next free slot, on a line of its own.
#[repr(align(64))]
struct LaneChunk(Mutex<(u32, u32)>);

/// Whether translating threads take dynamic slots a chunk at a time
/// (`VICTORY_DYNAMIC_CHUNKS`, on; `0`: every table searches under the one
/// lock). Each table made afresh took that lock: in a profile while moving,
/// the threads waited for it 5 % of their time, and searched under it 3 %.
fn chunks_on() -> bool {
    crate::toggled!("VICTORY_DYNAMIC_CHUNKS")
}

impl HostHeap {
    /// `n` slots from this lane's chunk, taking a new chunk when it has no
    /// room (the old one is given back once all its ranges are). `None`: no
    /// whole chunk is free; the caller searches as before.
    fn dynamic_chunked(&self, lane: usize, n: u32) -> Option<u32> {
        use std::sync::atomic::Ordering::AcqRel;
        let lane_chunk = self.lane_chunks.get(lane)?;
        let mut chunk = lane_chunk.0.lock().unwrap_or_else(|e| e.into_inner());
        let (c, k) = *chunk;
        if c != u32::MAX {
            if k + n <= CHUNK {
                self.chunk_out[c as usize].fetch_add(n, AcqRel);
                chunk.1 = k + n;
                return Some(self.count + c * CHUNK + k);
            }
            // (The lane's own count of it.)
            *chunk = (u32::MAX, 0);
            self.chunk_let_go(c, 1);
        }
        let c = self.take_chunk(lane)?;
        self.chunk_out[c as usize].store(1 + n, std::sync::atomic::Ordering::Release);
        *chunk = (c, n);
        Some(self.count + c * CHUNK)
    }

    /// A chunk whose slots are all free, taken whole for `lane`, if one of
    /// the first few looked at is.
    fn take_chunk(&self, lane: usize) -> Option<u32> {
        use std::sync::atomic::Ordering::Relaxed;
        let whole = self.dynamic / CHUNK;
        if whole == 0 || self.free.load(Relaxed) < CHUNK * 4 {
            return None;
        }
        let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
        let (cursors, taken) = &mut *guard;
        if cursors[lane] == u32::MAX {
            cursors[lane] = (u64::from(self.dynamic) * lane as u64 / LANES as u64) as u32;
        }
        let start = cursors[lane] / CHUNK;
        for step in 0..whole.min(64) {
            let c = (start + step) % whole;
            let range = (c * CHUNK) as usize..((c + 1) * CHUNK) as usize;
            if taken[range.clone()].iter().any(|t| *t) {
                continue;
            }
            taken[range].fill(true);
            self.free.fetch_sub(CHUNK, Relaxed);
            cursors[lane] = ((c + 1) % whole) * CHUNK;
            return Some(c);
        }
        None
    }

    /// `n` slots of chunk `c` (or its lane's own count) given back: the
    /// chunk is nobody's once none are out.
    fn chunk_let_go(&self, c: u32, n: u32) {
        use std::sync::atomic::Ordering::{AcqRel, Relaxed};
        let Some(out) = self.chunk_out.get(c as usize) else {
            return;
        };
        if out.fetch_sub(n, AcqRel) != n {
            return;
        }
        let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
        let range = (c * CHUNK) as usize..((c + 1) * CHUNK) as usize;
        if let Some(slots) = guard.1.get_mut(range) {
            let given = slots.iter().filter(|t| **t).count() as u32;
            slots.fill(false);
            self.free.fetch_add(given, Relaxed);
            self.too_long.store(u32::MAX, Relaxed);
        }
    }

    /// Detaches all per-lane dynamic chunks so any idle chunk whose slots have
    /// already been released immediately returns to the free bitmap. Called
    /// only on the cold exhaustion path in `draw::State::take_dynamic`.
    pub(crate) fn reclaim_lane_chunks(&self) {
        for lane_chunk in self.lane_chunks.iter() {
            let c = {
                let mut chunk = lane_chunk.0.lock().unwrap_or_else(|e| e.into_inner());
                let (c, _) = *chunk;
                if c != u32::MAX {
                    *chunk = (u32::MAX, 0);
                }
                c
            };
            if c != u32::MAX {
                self.chunk_let_go(c, 1);
            }
        }
    }

    /// `n` consecutive free dynamic slots (view heaps only), taken until
    /// [`HostHeap::release`]: the first's index.
    pub(crate) fn dynamic(&self, n: u32) -> Option<u32> {
        if self.sampler || n == 0 || n > self.dynamic {
            return None;
        }
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::DynamicAsked, 1);
        let lane = lane();
        if lane > 0
            && n <= CHUNK / 4
            && chunks_on()
            && let Some(first) = self.dynamic_chunked(lane, n)
        {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::DynamicNs, started.elapsed().as_nanos() as u64);
            return Some(first);
        }
        let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
        let (cursors, taken) = &mut *guard;
        // A lane starts its own part of the slots (the first at 0).
        if cursors[lane] == u32::MAX {
            cursors[lane] = (u64::from(self.dynamic) * lane as u64 / LANES as u64) as u32;
        }
        let next = &mut cursors[lane];
        let enough = self.free.load(std::sync::atomic::Ordering::Relaxed) >= n
            && n < self.too_long.load(std::sync::atomic::Ordering::Relaxed);
        let n = n as usize;
        // Search from `next` on, then from the start (extending past cursor by
        // n - 1 so contiguous runs crossing the cursor are not missed).
        let cursor = *next as usize;
        let end = self.dynamic as usize;
        let found = if enough { find_free_run(&taken[..end], cursor, n) } else { None };
        let Some(first) = found else {
            if enough {
                self.too_long.fetch_min(n as u32, std::sync::atomic::Ordering::Relaxed);
            }
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(n, "no free dynamic descriptor slots: a table is not made"));
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                add(C::DynamicRefused, 1);
                add(C::DynamicNs, started.elapsed().as_nanos() as u64);
            }
            return None;
        };
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::DynamicNs, started.elapsed().as_nanos() as u64);
        taken[first..first + n].fill(true);
        self.free.fetch_sub(n as u32, std::sync::atomic::Ordering::Relaxed);
        *next = ((first + n) % end) as u32;
        Some(self.count + first as u32)
    }

    /// The title slots this heap has host slots for; fewer than the title's
    /// when the host caps its size.
    pub(crate) fn count(&self) -> u32 {
        self.count
    }

    /// Diagnostics (`VICTORY_WATCH_FLAP=1`): slot `index`, which showed the
    /// view of record `key`, stops showing it for `why` ([`flap_note`]).
    #[cfg(feature = "diagnostics")]
    fn unshown(&self, index: u32, key: u64, why: Unshown) {
        if key == 0 || self.sampler || !flap_on() {
            return;
        }
        let Some(view) = view_at(key as u32, (key >> 32) as u32).filter(flap_texture) else {
            return;
        };
        flap_note(std::ptr::from_ref(self) as usize, index, &view, why);
    }

    /// Diagnostics (`crate::watchdraw`): slot `index` against the title's
    /// record at `handle`: the record's key, the key the host slot was made
    /// from (0: null or a stand-in), and what each view's resource is (its
    /// object, or a placed view's memory; 0: none).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn watch_slot(&self, index: u32, handle: u64) -> [u64; 4] {
        let title = record_key(handle);
        let shown = self.made.get(index).unwrap_or(0);
        let resource = |key: u64| -> u64 {
            match view_at(key as u32, (key >> 32) as u32) {
                Some(View::Shader(r, _) | View::Unordered(r, _, _)) => r as u64,
                Some(View::Placed(_, _, desc)) => u64::from(desc[10]) | u64::from(desc[11]) << 32,
                Some(View::Constant(a, _)) => a,
                _ => 0,
            }
        };
        [title, shown, if title == 0 { 0 } else { resource(title) }, if shown == 0 { 0 } else { resource(shown) }]
    }

    /// Diagnostics (`crate::watchdraw`): the bytes of host slot `index`'s
    /// descriptor (what the card reads there), and those of one made now
    /// from the title's record at `handle` in a slot the card does not see
    /// (`None`: no view there, or none could be made).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn watch_bytes(&self, index: u32, handle: u64) -> (Vec<u8>, Option<Vec<u8>>) {
        let step = self.step as usize;
        // SAFETY: a slot of our heap, whose descriptors lie in memory the CPU
        // reads (diagnostics only: never in a timed run).
        let shown = if index < self.count {
            unsafe { std::slice::from_raw_parts(self.cpu(index).ptr as *const u8, step) }.to_vec()
        } else {
            Vec::new()
        };
        let key = record_key(handle);
        let fresh = (key != 0)
            .then(|| view_at(key as u32, (key >> 32) as u32))
            .flatten()
            .and_then(|view| {
                static SCRATCH: Mutex<Option<ID3D12DescriptorHeap>> = Mutex::new(None);
                let host = host()?;
                let mut scratch = SCRATCH.lock().unwrap_or_else(|e| e.into_inner());
                if scratch.is_none() {
                    let desc = D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: 2,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                        NodeMask: 0,
                    };
                    // SAFETY: a plain heap of ours.
                    *scratch = unsafe { host.device.CreateDescriptorHeap(&desc) }.ok();
                }
                let heap = scratch.as_ref()?;
                // SAFETY: a live heap.
                let at = unsafe { heap.GetCPUDescriptorHandleForHeapStart() };
                make_twinned(&view, at, None)?;
                // SAFETY: the slot just written, in CPU memory.
                Some(unsafe { std::slice::from_raw_parts(at.ptr as *const u8, step) }.to_vec())
            });
        (shown, fresh)
    }

    /// The GPU address of the table of element strides by title slot (view
    /// heaps).
    pub(crate) fn strides_gpu(&self) -> Option<u64> {
        self.strides.as_ref().map(|s| s.1)
    }

    /// The table's buffer, for a list to hold.
    pub(crate) fn strides_buffer(&self) -> Option<&ID3D12Resource> {
        self.strides.as_ref().map(|s| &s.0)
    }

    /// Up to `max` title slots whose texture view is due at `frame`, each
    /// with its write number, in the order to serve them
    /// ([`TextureQueue::due`]), and the queue's counts
    /// ([`TextureQueue::census`]).
    pub(crate) fn texture_slots_due(&self, frame: u64, max: usize) -> (Vec<(u32, u64)>, [u64; 5]) {
        self.textures.due(frame, max)
    }

    /// A number that changes when a slot is written or made due anew, and
    /// whether memory was noted since a pass last took the notes.
    pub(crate) fn texture_news(&self) -> (u64, bool) {
        let writes = self.textures.writes();
        let noted = |ranges: &Mutex<Vec<(u64, u64)>>| !ranges.lock().unwrap_or_else(|e| e.into_inner()).is_empty();
        (writes, noted(&REMAPPED) || noted(&PAGE_WRITTEN))
    }

    /// Whether any pending `REMAPPED` or `PAGE_WRITTEN` range overlaps the
    /// title memory of any slot in `slots`. Lets exact decoration bakes skip
    /// blocking on `aside::texture_pass_here()` when unrelated world textures
    /// are streaming in.
    pub(crate) fn texture_news_touches_slots(&self, slots: &[u32]) -> bool {
        if slots.is_empty() {
            return false;
        }
        let slot_ranges: Vec<(u64, u64)> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            slots
                .iter()
                .filter_map(|&slot| {
                    let &start = placed.by_slot.get(&slot)?;
                    let end = placed
                        .first
                        .get(&slot)
                        .map(|&(_, end)| end)
                        .or_else(|| placed.by_start.get(&start).map(|&(end, _)| end))?;
                    (end > start).then_some((start, end))
                })
                .collect()
        };
        if slot_ranges.is_empty() {
            return false;
        }
        let overlaps = |ranges: &Mutex<Vec<(u64, u64)>>| {
            let guard = ranges.lock().unwrap_or_else(|e| e.into_inner());
            guard
                .iter()
                .any(|&(r_start, r_end)| slot_ranges.iter().any(|&(s_start, s_end)| r_start < s_end && s_start < r_end))
        };
        overlaps(&REMAPPED) || overlaps(&PAGE_WRITTEN)
    }

    /// Every title slot of the queue that is due at `frame`, and whether
    /// it was uploaded before (in part, or whole and waiting for another
    /// look): for the card accounting line
    /// (`crate::resource::card_accounting`).
    pub(crate) fn texture_slots_all_due(&self, frame: u64) -> Vec<(u32, bool)> {
        let mut all = Vec::new();
        self.textures.each(|textures| {
            all.extend(
                textures.slots.iter().filter(|(_, w)| w.due <= frame).map(|(&index, w)| (index, w.mapped > 0 || w.checked.2 != 0)),
            );
        });
        all.sort_unstable_by_key(|s| s.0);
        all
    }

    /// The texture view of title slot `index` (as handed out with `write`)
    /// was brought up to date: due again from frame `again` (uploaded with
    /// that many bytes of its memory there, not all), or not until the
    /// slot is written again.
    pub(crate) fn texture_slot_since(&self, index: u32) -> Option<(u64, bool, u64, bool)> {
        self.textures.of(index).since(index)
    }

    /// The texture view of title slot `index` (as handed out with `write`)
    /// was brought up to date: see [`HostHeap::texture_slot_done`].
    pub(crate) fn texture_slot_done(&self, index: u32, write: u64, again: Option<(u64, u64)>) {
        let mut textures = self.textures.of(index);
        match again {
            Some((frame, mapped)) => textures.partly(index, write, frame, mapped),
            None => textures.done(index, write),
        }
    }

    /// Title slot `index` was uploaded whole: see [`TextureQueue::recheck`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn texture_slot_recheck(
        &self,
        index: u32,
        write: u64,
        due: u64,
        at: (u64, u64),
        print: u64,
        looks: u8,
        uploaded: u64,
    ) {
        let mut textures = self.textures.of(index);
        textures.recheck(index, write, due, at, print, looks, uploaded);
    }

    /// See [`TextureQueue::checked`].
    pub(crate) fn texture_slot_checked(&self, index: u32) -> Option<(u64, u64, u64, u8, u64)> {
        self.textures.of(index).checked(index)
    }

    /// Whether title slot `index` is in the queue as `write` and due at
    /// `frame`: nothing has served it since it was handed out so.
    pub(crate) fn texture_slot_due_as(&self, index: u32, write: u64, frame: u64) -> bool {
        self.textures.of(index).due_as(index, write, frame)
    }

    /// Of `slots`, those in the queue that are due by `frame`, each with its
    /// write number.
    pub(crate) fn texture_slots_due_of(&self, slots: &[u32], frame: u64) -> Vec<(u32, u64)> {
        slots.iter().filter_map(|&index| Some((index, self.textures.of(index).due_by(index, frame)?))).collect()
    }

    /// Nothing to upload at title slot `index` now (its memory is not
    /// mapped, or no more of it than before): looked at again after 1, 2,
    /// 4, ... frames, at most `most`.
    pub(crate) fn texture_slot_later(&self, index: u32, write: u64, frame: u64, most: u64) {
        let mut textures = self.textures.of(index);
        textures.later(index, write, frame, most);
    }

    /// See [`TextureQueue::hold`].
    pub(crate) fn texture_slot_held(&self, index: u32, write: u64, due: u64) {
        self.textures.of(index).hold(index, write, due);
    }

    /// See [`TextureQueue::room`].
    pub(crate) fn texture_slots_room(&self, frame: u64) -> usize {
        let mut back = 0;
        self.textures.each(|textures| back += textures.room(frame));
        back
    }

    /// Bytes of title slot `index`'s memory that were mapped when it was
    /// last uploaded in part (0: not uploaded, or whole).
    pub(crate) fn texture_slot_mapped(&self, index: u32) -> u64 {
        self.textures.of(index).mapped(index)
    }

    /// Takes the ranges of title memory the runtime mapped, unmapped or
    /// wrote since the last call ([`remapped`]) and makes the slots whose
    /// placed texture lies there due from the next frame (by when a write
    /// under way has landed): memory that arrived is uploaded, memory that
    /// went makes the slot null ([`HostHeap::texture_slot_gone`]), and a
    /// texture streamed into the place of another of the same description
    /// is uploaded although no descriptor says so. Slots tables read are
    /// left to their draws. Returns how many slots it made due.
    /// shortcut: the ranges are kept in one place for all heaps; the heap
    /// whose pass runs first takes them (a title has one view heap).
    pub(crate) fn texture_slots_remapped(&self, frame: u64) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        // The runtime's table of streamed pages: pages another view of which
        // was opened, or could not be guarded, are looked at once a frame,
        // and what changed is told here before the notes are taken
        // (`crate::soft::each_frame`).
        crate::soft::each_frame();
        #[cfg(feature = "diagnostics")]
        crate::late::tick();
        self.texture_slots_page_written(frame);
        let mut ranges = std::mem::take(&mut *REMAPPED.lock().unwrap_or_else(|e| e.into_inner()));
        if ranges.is_empty() {
            return 0;
        }
        join(&mut ranges);
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            ranges.iter().flat_map(|&(start, end)| placed.slots_in(start, end)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        for &slot in &slots {
            self.textures.of(slot).changed(slot, frame, frame + 1);
        }
        STALE[3].fetch_add(slots.len() as u64, Relaxed);
        slots.len()
    }

    /// Makes the slots of the textures filled with less than was mapped
    /// ([`read_short`]) due from the next frame on. Returns how many.
    pub(crate) fn texture_slots_short(&self, frame: u64) -> usize {
        if self.sampler {
            return 0;
        }
        let starts = std::mem::take(&mut SHORT.lock().unwrap_or_else(|e| e.into_inner()).0);
        if starts.is_empty() {
            return 0;
        }
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            starts.iter().flat_map(|&start| placed.slots_at(start)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        for &slot in &slots {
            self.textures.of(slot).changed(slot, frame, frame + 1);
        }
        slots.len()
    }

    /// Takes the ranges of title memory written behind the guards' back
    /// since the last call ([`page_written`]) and finds the slots whose
    /// placed texture holds bytes of them ([`Spans::slots_holding`]). A
    /// slot whose texture was uploaded before the write shows the bytes
    /// from before: with `VICTORY_PAGE_WRITES` (`crate::watch::page_writes`,
    /// bit 2) it is due again [`PAGE_WRITE_AFTER`] frames on, as memory
    /// mapped under it would make it ([`HostHeap::texture_slots_remapped`]);
    /// its host copy exists, so the upload needs no room on the card. A
    /// slot still waiting for its first upload is left as it is: that
    /// upload takes the bytes that are there by then. Slots tables read
    /// are left to their draws. Counted either way; returns how many slots
    /// it made due.
    fn texture_slots_page_written(&self, frame: u64) -> usize {
        let ranges = std::mem::take(&mut *PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner()));
        if ranges.is_empty() {
            return 0;
        }
        self.slots_written_under(&ranges, frame, crate::watch::page_writes() & 2 != 0)[2]
    }

    /// [`HostHeap::texture_slots_page_written`] for `ranges` (start, end):
    /// the slots that held bytes of them, those of them uploaded before,
    /// and those made due (the latter, if `due`).
    fn slots_written_under(&self, ranges: &[(u64, u64)], frame: u64, due: bool) -> [usize; 3] {
        use std::sync::atomic::Ordering::Relaxed;
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            ranges.iter().flat_map(|&(start, end)| placed.slots_holding(start, end)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        let held = slots.len();
        // Uploaded before: out of the queue, or in it after an upload (in
        // part, or whole and being looked at again). Each looked at and made
        // due under its shard's lock.
        slots.retain(|&slot| {
            let mut textures = self.textures.of(slot);
            let before = textures.slots.get(&slot).is_none_or(|w| w.mapped > 0 || w.checked.2 != 0);
            if before && due {
                textures.changed(slot, frame, frame + PAGE_WRITE_AFTER);
            }
            before
        });
        PAGE_WRITES[2].fetch_add(held as u64, Relaxed);
        PAGE_WRITES[3].fetch_add(slots.len() as u64, Relaxed);
        if !due {
            return [held, slots.len(), 0];
        }
        [held, slots.len(), slots.len()]
    }

    /// Whether host slot `index` is made from the very record the title
    /// has at `handle` now. Its host texture then exists (a slot keeps what
    /// it views), so bringing that texture up to date takes no memory of
    /// the card.
    pub(crate) fn texture_slot_made_from(&self, index: u32, handle: u64) -> bool {
        if index >= self.count {
            return false;
        }
        // SAFETY: the handle is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        let key = u64::from(generation) << 32 | u64::from(i);
        if tag != VIEW_TAG {
            return false;
        }
        // And the slot holds a host resource: a slot is also noted as made
        // from a view the host could not make (`make` gave nothing, the
        // slot is null and keeps nothing). The host copy of such a
        // texture is held by no slot, may have been let go, and would be
        // made anew here, with the card full.
        if key == 0 || self.made.get(index) != Some(key) {
            return false;
        }
        // Lock-free seqlock fast path: every writer under `made.lock` clears
        // `quick[index] = 0` before altering `made`/`kept` and publishes `key`
        // (Release) only after both are settled. Avoids contending on
        // `made.lock(index)` across all translating threads under
        // `VICTORY_SHOW_AFTER=1` for already-made slots.
        if quick_mirror()
            && self.quick.get(index as usize).is_some_and(|k| k.load(std::sync::atomic::Ordering::Acquire) == key)
            && self.keeps(index)
            && self.quick.get(index as usize).is_some_and(|k| k.load(std::sync::atomic::Ordering::Acquire) == key)
        {
            return true;
        }
        let _made = self.made.lock(index);
        self.made.get(index) == Some(key) && self.keeps(index)
    }

    /// Levels on demand (`crate::tiles`): makes again the host slots of the
    /// placed textures whose first level with memory changed since the
    /// last call ([`levels_changed`]), each from the view it was made
    /// from, so that it shows the texture from that level ([`make`]). Only
    /// slots that are made; a slot draws read through a table is made by
    /// its draw. Returns how many it made.
    /// shortcut: the starts are kept in one place for all heaps; the heap
    /// whose pass runs first takes them (a title has one view heap).
    /// Levels on demand (`crate::tiles`): the card has room, so the slots
    /// of up to [`Self::WAITING_A_PASS`] placed textures whose upload left
    /// a held level without tiles at least a second ago
    /// ([`levels_waiting`]) are due again from the next frame, as memory
    /// mapped under them would make them
    /// ([`HostHeap::texture_slots_remapped`]): the upload then gives the
    /// level its tiles. To be called only while the card has room: without
    /// it the upload would give nothing again. Slots tables read are left
    /// to their draws (`texture.rs` `upload` asks again for those). Returns
    /// how many slots it made due.
    /// shortcut: kept in one place for all heaps, as the starts below.
    pub(crate) fn texture_slots_waiting(&self, frame: u64) -> usize {
        if self.sampler {
            return 0;
        }
        let starts: Vec<u64> = {
            let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
            if waiting.is_empty() {
                return 0;
            }
            let starts: Vec<u64> = waiting
                .iter()
                .filter(|&(_, &since)| crate::host::long_ago(since, 1000, 2))
                .map(|(&start, _)| start)
                .take(Self::WAITING_A_PASS)
                .collect();
            for start in &starts {
                waiting.remove(start);
            }
            starts
        };
        if starts.is_empty() {
            return 0;
        }
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            starts.iter().flat_map(|&start| placed.slots_at(start)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        for &slot in &slots {
            self.textures.of(slot).changed(slot, frame, frame + 1);
        }
        crate::tiles::STATS[10].fetch_add(slots.len() as u64, std::sync::atomic::Ordering::Relaxed);
        slots.len()
    }

    /// Textures a pass asks again for their levels
    /// ([`HostHeap::texture_slots_waiting`]): the first ones given tiles
    /// may take the room the others were asked for, and an upload that
    /// gives nothing is a whole texture staged and copied for nothing.
    const WAITING_A_PASS: usize = 128;

    pub(crate) fn texture_views_remade(&self) -> usize {
        if self.sampler {
            return 0;
        }
        {
            let mut after = RESHOWN_AFTER.lock().unwrap_or_else(|e| e.into_inner());
            if !after.is_empty() {
                let finished = crate::host::submissions().1;
                let mut now = RESHOWN.lock().unwrap_or_else(|e| e.into_inner());
                after.retain(|&(at, start, unclamp)| {
                    if at <= finished {
                        if let Some((res, whole)) = unclamp {
                            // Only relax the partial-mip clamp if the host copy actually
                            // received uploaded levels covering `whole` (never unclamp
                            // onto unuploaded stale VRAM when `Staging::refresh` aborted).
                            if crate::resource::copy_uploaded_covers(res as crate::object::This, whole)
                                && crate::resource::show_whole_from(res as crate::object::This, whole)
                            {
                                now.push(start);
                            }
                        } else {
                            now.push(start);
                        }
                    }
                    at > finished
                });
            }
        }
        let starts = std::mem::take(&mut *RESHOWN.lock().unwrap_or_else(|e| e.into_inner()));
        if starts.is_empty() {
            return 0;
        }
        let slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            starts.iter().flat_map(|&start| placed.slots_at(start)).collect()
        };
        let mut remade = 0;
        for slot in slots {
            let _made = self.made.lock(slot);
            let Some(key) = self.made.get(slot).filter(|&key| key != 0) else {
                continue;
            };
            // A slot that keeps a texture moved away ([`keep_moved`]) stays
            // on the copy it keeps: a new copy of the old place is made from
            // what lies there now, which may be another texture.
            if self.kept_moved(slot, key) {
                continue;
            }
            let Some(view) = view_at(key as u32, (key >> 32) as u32) else {
                continue;
            };
            // (A sampler's record in a heap of views is not made:
            // [`sampler_in_views`].)
            if !self.sampler && sampler_in_views(&view, "a slot made again") {
                continue;
            }
            if let Some(kept) = make(&view, self.at(slot)) {
                self.put(slot);
                self.keep(slot, kept);
                remade += 1;
            }
        }
        remade
    }

    /// The memory of the texture title slot `index` views is not mapped
    /// (any more): a host slot made from it becomes null again, so that
    /// the host copy can be let go (`crate::resource::let_go_idle`; a slot
    /// keeps what it views). True if the slot was made.
    ///
    /// Not at the first look: a title that moves a texture in its streaming
    /// memory unmaps it before it maps it again, and what was shown went
    /// black for the pictures in between (session play-1125-0127: faces,
    /// books, posters and sleeves for 0.3 to 2 s). Only when it is still
    /// away `AWAY_MS` after it was first found away
    /// (`VICTORY_TEXTURE_AWAY_MS`; 0: at once, as before).
    pub(crate) fn texture_slot_gone(&self, index: u32) -> bool {
        const AWAY_MS: u64 = 3000;
        static WAIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let wait = *WAIT.get_or_init(|| {
            std::env::var("VICTORY_TEXTURE_AWAY_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(AWAY_MS)
        });
        let _made = self.made.lock(index);
        let Some(key) = self.made.get(index).filter(|&key| key != 0) else {
            return false;
        };
        // Kept as the same texture moved elsewhere ([`keep_moved`]): the old
        // place goes away as a rule, and the copy holds the texture still.
        if self.kept_moved(index, key) {
            return false;
        }
        let now = crate::host::now_ms();
        {
            let mut away = self.away.lock().unwrap_or_else(|e| e.into_inner());
            match away.get(&index) {
                Some(&(was, since)) if was == key && now.saturating_sub(since) < wait => return false,
                Some(&(was, _)) if was == key => {
                    away.remove(&index);
                }
                _ if wait == 0 => {}
                _ => {
                    away.insert(index, (key, now));
                    return false;
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        self.unshown(index, key, Unshown::Away);
        // (The gray stand-in rather than nothing; it holds no host copy
        // either.)
        self.unmake(index);
        STALE[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        true
    }

    /// Whether host slot `index` shows the placed texture the title's record
    /// at `handle` views, by an earlier view of it.
    pub(crate) fn texture_slot_shows_other(&self, index: u32, handle: u64) -> bool {
        let key = record_key(handle);
        let Some(shown) = self.made.get(index) else {
            return false;
        };
        if key == 0 || shown == 0 || shown == key {
            return false;
        }
        let view = |key: u64| view_at(key as u32, (key >> 32) as u32);
        matches!((view(shown), view(key)), (Some(a), Some(b)) if same_placed_texture(&a, &b))
    }

    /// The card has no room for the texture of the record at `handle`, which
    /// slot `index` is written with: if the slot goes on showing another
    /// texture meanwhile ([`keeps_shown`]: one of the same description
    /// elsewhere, or of another size, kept while the card had room a moment
    /// ago), it shows the gray stand-in instead, until the new one is made
    /// (`VICTORY_FULL_STANDIN`, on; `0`: it goes on showing the other, as
    /// before). Another level of the same texture stays: that is the right
    /// texture, sharper or blurrier. True: the slot was changed.
    ///
    /// The slot is held back for seconds while the card has no room
    /// (`draw.rs` `texture_pass`), and a texture of the same description is
    /// most often another one the title streamed into the place: in
    /// play-20261128-011753 (1,344,000 askings answered "no room") roads
    /// showed other roads' textures and car bodies other textures.
    pub(crate) fn texture_slot_unkeep(&self, index: u32, handle: u64) -> bool {
        if self.sampler || !full_standin() {
            return false;
        }
        // Kept as the same texture ([`keep_moved`]): its own bytes, sharper
        // once there is room.
        if self.safely_kept(index, record_key(handle)) {
            return false;
        }
        let key = record_key(handle);
        let Some(view) = (key != 0).then(|| view_at(key as u32, (key >> 32) as u32)).flatten() else {
            return false;
        };
        let stale = {
            let _made = self.made.lock(index);
            let shown = self.made.get(index).unwrap_or(0);
            if shown == 0 || shown == key {
                return false;
            }
            let Some(old) = view_at(shown as u32, (shown >> 32) as u32) else {
                return false;
            };
            if !shows_another(&old, &view) {
                return false;
            }
            // The same texture moved, which the pass found first: it needs
            // no room to go on showing what it shows ([`keep_moved`]).
            let kin = kin(&old, &view);
            if keep_moved() && kin == Kin::Moved && self.keep_safely(index, (shown, &old), (key, &view), handle) {
                return false;
            }
            if kin == Kin::Other && self.keep_other(index, (shown, &old), (key, &view), handle) {
                return false;
            }
            let class = match kin {
                Kin::Moved => 0,
                Kin::Sized => 1,
                _ => 2,
            };
            UNKEPT_KINDS[class].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let stale = self.note_buffer(index, Some(&view), true);
            #[cfg(feature = "diagnostics")]
            note_before(index, shown, "neutral, no room");
            self.quick_is(index, 0);
            self.made.set(index, 0);
            UNKEEPING.with(|u| u.set(true));
            let kept = neutral_for(&view, self.at(index));
            UNKEEPING.with(|u| u.set(false));
            self.put(index);
            self.clear_twin(index);
            self.neutral_given(index, kept.is_some(), true, Gave::Kept);
            #[cfg(feature = "diagnostics")]
            swapped(index, shown, key, "no room");
            self.keep(index, kept);
            stale
        };
        UNKEPT_FULL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.unmake_stale(index, stale);
        true
    }

    /// Whether slot `index`, written with the view of record `new` and
    /// showing that of `shown` (`old`), goes on showing it as the same
    /// texture ([`keep_moved`]); if so it is watched from now on. Asked
    /// again by each draw that reads the slot while it waits: answered from
    /// the watch then, without reading memory again.
    fn keep_safely(&self, index: u32, (shown, old): (u64, &View), (new, view): (u64, &View), handle: u64) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        use crate::texture::HeldThere;
        let own = std::ptr::from_ref(self) as usize;
        let now = crate::host::now_ms();
        {
            let kept = SAFE_KEPT.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(k) = kept.get(&(own, index)).filter(|k| k.shown == shown && k.new == new) {
                // A refusal is asked again after a while: the new place may
                // be filled by then.
                if k.kept || now.saturating_sub(k.at) < REFUSED_MS {
                    let keeps = k.kept && k.intact();
                    #[cfg(feature = "diagnostics")]
                    keep_said(index, || format!("moved: asked before, kept {} intact {}", k.kept, k.intact()));
                    return keeps;
                }
            }
        }
        let (View::Placed(false, resource, from), View::Placed(false, _, to)) = (old, view) else {
            return false;
        };
        let (a, b) = (placed_address(from), placed_address(to));
        let shows = self.kept.get(index as usize).map_or(std::ptr::null_mut(), |p| p.load(std::sync::atomic::Ordering::Acquire));
        if shows.is_null() {
            return false;
        }
        // The copy the slot shows, if it is the texture's copy now (the one
        // a slot showing the old address fills): watched, and what it was
        // filled from is known.
        let texture = crate::resource::texture_at(a, resource);
        let current = texture
            .and_then(crate::resource::made_copy)
            .filter(|c| windows::core::Interface::as_raw(&c.texture) == shows);
        // The new place holds what the copy was filled from (the old one may
        // be unmapped by now: with soft pages a move remaps its pages). That
        // both places are alike says nothing of the copy: both may hold
        // another texture by now, which it was not filled from; and of a slot
        // that shows an older copy than the texture's nothing is known at all.
        // Both were kept, with the wrong picture until the new copy came: 28
        // to 737 slots a run were (`VICTORY_KEEP_MOVED_HELD=0`: as before).
        let alike = if !keep_moved_held() {
            let read = |at: u64, into: &mut [u8]| crate::host::read_into(at as *const u8, into);
            crate::resource::placed_bytes(resource).and_then(|bytes| same_content(read, a, b, bytes)) == Some(true)
        } else {
            false
        };
        // A copy whose fills are not told by a digest (levels on demand, a
        // refresh that took none) could change unseen: not kept.
        let blind = current.as_ref().is_some_and(|c| c.holds.lock().unwrap_or_else(|e| e.into_inner()).is_none());
        let there = match (alike, texture, &current) {
            _ if blind => HeldThere::Unknown,
            (true, ..) if !keep_moved_held() => HeldThere::Same,
            (_, Some(texture), Some(_)) => crate::texture::holds_at(texture, b, crate::resource::first_mip(to)),
            _ => HeldThere::Unknown,
        };
        let kept = there == HeldThere::Same;
        #[cfg(feature = "diagnostics")]
        keep_said(index, || {
            let held = current.as_ref().and_then(|c| *c.holds.lock().unwrap_or_else(|e| e.into_inner())).map(|h| h.0);
            let first = crate::resource::first_mip(to);
            let (shown, whole) =
                (crate::resource::placed_bytes_from(resource, first), crate::resource::placed_bytes(resource));
            // Of what the view shows, at each place: how much can be read, and whether it is the same.
            let (mut x, mut y) = (vec![0u8; shown.unwrap_or(0) as usize], vec![0u8; shown.unwrap_or(0) as usize]);
            let got = [(a, &mut x), (b, &mut y)].map(|(at, into)| crate::host::read_there(at as *const u8, into));
            format!(
                "moved: alike {alike} blind {blind} its copy {} there {there:?} held from {held:?} shown from {first}, {shown:?} of {whole:?} bytes, \
                 read {got:?} same {} zeros {}",
                current.is_some(),
                x == y,
                y.iter().all(|&v| v == 0)
            )
        });
        if alike && !kept {
            let n = ALIKE_REFUSED[usize::from(current.is_none() || there != HeldThere::Other)].fetch_add(1, Relaxed);
            if n < 16 {
                tracing::info!(
                    slot = index,
                    from = format_args!("{a:#x}"),
                    to = format_args!("{b:#x}"),
                    shows_its_copy = current.is_some(),
                    ?there,
                    "a texture moved, both places alike, and the copy the slot shows is not told to hold that (VICTORY_KEEP_MOVED_HELD)"
                );
            }
        }
        let counted = match there {
            HeldThere::Same if alike => 0,
            HeldThere::Same => 1,
            HeldThere::Other => 2,
            HeldThere::Unreadable => 3,
            HeldThere::Zeros => 4,
            HeldThere::Unknown => 5,
        };
        SAFE_COUNTS[counted].fetch_add(1, Relaxed);
        let copy = current.map(|c| {
            let held = *c.holds.lock().unwrap_or_else(|e| e.into_inner());
            (c.holds.clone(), held)
        });
        let entry = SafeKeep { shown, new, handle, copy, kept, at: now, until: None };
        SAFE_KEPT.lock().unwrap_or_else(|e| e.into_inner()).insert((own, index), entry);
        kept
    }

    /// Whether slot `index`, made from the record `shown`, keeps it by
    /// [`keep_moved`] with its copy as it was.
    fn kept_moved(&self, index: u32, shown: u64) -> bool {
        let own = std::ptr::from_ref(self) as usize;
        let now = crate::host::now_ms();
        let kept = SAFE_KEPT.lock().unwrap_or_else(|e| e.into_inner());
        kept.get(&(own, index)).is_some_and(|k| k.shown == shown && k.holds_now(now))
    }

    /// Whether slot `index` goes on showing its old texture by
    /// [`keep_moved`] for the record `new`, with that copy as it was.
    fn safely_kept(&self, index: u32, new: u64) -> bool {
        let own = std::ptr::from_ref(self) as usize;
        let now = crate::host::now_ms();
        let Some(shown) = self.made.get(index) else {
            return false;
        };
        let kept = SAFE_KEPT.lock().unwrap_or_else(|e| e.into_inner());
        kept.get(&(own, index)).is_some_and(|k| k.shown == shown && k.new == new && k.holds_now(now))
    }

    /// Whether slot `index`, written with the view of another texture
    /// (`new`, `view`; [`Kin::Other`]) of the same dimension and format as
    /// the one of `shown` (`old`), goes on showing that one until the new
    /// one is shown ([`keep_other`]): watched as [`HostHeap::keep_safely`]'s,
    /// and for [`keep_other_ms`] at most.
    fn keep_other(&self, index: u32, (shown, old): (u64, &View), (new, view): (u64, &View), handle: u64) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        if !keep_other() {
            return false;
        }
        let own = std::ptr::from_ref(self) as usize;
        let now = crate::host::now_ms();
        {
            let kept = SAFE_KEPT.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(k) = kept.get(&(own, index)).filter(|k| k.shown == shown && k.new == new)
                && (k.kept || now.saturating_sub(k.at) < REFUSED_MS)
            {
                return k.kept && k.intact() && k.until.is_none_or(|until| now < until);
            }
        }
        let refuse = |why: usize| {
            #[cfg(feature = "diagnostics")]
            keep_said(index, || format!("other: refused, {why}"));
            OTHER_COUNTS[why].fetch_add(1, Relaxed);
            let entry = SafeKeep { shown, new, handle, copy: None, kept: false, at: now, until: None };
            SAFE_KEPT.lock().unwrap_or_else(|e| e.into_inner()).insert((own, index), entry);
            false
        };
        let (Some(a), Some(b)) = (view_shape(old), view_shape(view)) else {
            return refuse(1);
        };
        if a != b {
            return refuse(1);
        }
        let shows = self.kept.get(index as usize).map_or(std::ptr::null_mut(), |p| p.load(std::sync::atomic::Ordering::Acquire));
        if shows.is_null() {
            return refuse(2);
        }
        // The old texture's copy: watched if it is the one its texture has
        // now (filled from what lies at its place), and only if a digest
        // tells its fills.
        let texture = match old {
            View::Placed(false, resource, desc) => crate::resource::texture_at(placed_address(desc), resource),
            View::Shader(resource, _) => Some(*resource as crate::object::This),
            _ => None,
        };
        let current = texture
            .and_then(crate::resource::made_copy)
            .filter(|c| windows::core::Interface::as_raw(&c.texture) == shows);
        let copy = match current {
            Some(c) => {
                let held = *c.holds.lock().unwrap_or_else(|e| e.into_inner());
                if held.is_none() {
                    return refuse(2);
                }
                Some((c.holds.clone(), held))
            }
            None => None,
        };
        OTHER_COUNTS[0].fetch_add(1, Relaxed);
        let entry = SafeKeep { shown, new, handle, copy, kept: true, at: now, until: Some(now + keep_other_ms()) };
        SAFE_KEPT.lock().unwrap_or_else(|e| e.into_inner()).insert((own, index), entry);
        true
    }
    /// The slots of this heap kept by [`keep_moved`]: those that show
    /// something else by now are forgotten, and those whose copy holds other
    /// bytes than when they were kept show the stand-in until their new one
    /// is made. At every texture pass.
    fn check_kept(&self) {
        let own = std::ptr::from_ref(self) as usize;
        let now = crate::host::now_ms();
        // Those that show something else by now go; those whose copy changed
        // go too, and are given the stand-in below (the slots' locks are not
        // taken under the watch's).
        let changed: Vec<(u32, u64, u64)> = {
            let mut kept = SAFE_KEPT.lock().unwrap_or_else(|e| e.into_inner());
            let mut changed = Vec::new();
            kept.retain(|&(heap, index), k| {
                if heap != own {
                    return true;
                }
                if self.made.get(index) != Some(k.shown) {
                    return false;
                }
                let expired = k.until.is_some_and(|until| now >= until);
                if !k.kept || k.holds_now(now) {
                    return true;
                }
                if expired {
                    OTHER_COUNTS[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                changed.push((index, k.handle, k.shown));
                false
            });
            changed
        };
        for (index, handle, shown) in changed {
            if self.standin_until_made(index, handle, shown) {
                SAFE_COUNTS[6].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }

    /// Slot `index`, made from the record `shown`, shows the stand-in for the
    /// title's record at `handle` until that is made. False if the slot shows
    /// something else by now, or the record is not a texture's.
    fn standin_until_made(&self, index: u32, handle: u64, shown: u64) -> bool {
        let key = record_key(handle);
        let Some(view) = (key != 0).then(|| view_at(key as u32, (key >> 32) as u32)).flatten() else {
            return false;
        };
        if !is_texture_view(&view) {
            return false;
        }
        let stale = {
            let _made = self.made.lock(index);
            if self.made.get(index) != Some(shown) || shown == key {
                return false;
            }
            let stale = self.note_buffer(index, Some(&view), true);
            #[cfg(feature = "diagnostics")]
            note_before(index, shown, "neutral, kept copy changed");
            self.quick_is(index, 0);
            self.made.set(index, 0);
            let kept = neutral_for(&view, self.at(index));
            self.put(index);
            self.clear_twin(index);
            self.neutral_given(index, kept.is_some(), true, Gave::Kept);
            #[cfg(feature = "diagnostics")]
            swapped(index, shown, key, "kept copy changed");
            self.keep(index, kept);
            stale
        };
        self.unmake_stale(index, stale);
        true
    }

    /// Slot `index` is made from the record at `handle` (what it is now)
    /// when `list`, which holds the upload of what that view shows, has run:
    /// until then it shows what it showed. (Made at once, the frames on the
    /// card read the new view before its levels were filled.)
    pub(crate) fn texture_slot_flip(&self, list: &crate::host::HostList, index: u32, handle: u64) {
        self.flip(list, index, handle, None);
    }

    /// The same of a slot that shows nothing of the texture the record at
    /// `handle` views, or something else: until then it shows the neutral
    /// texture ([`show_after`]).
    pub(crate) fn texture_slot_show_after(&self, list: &crate::host::HostList, index: u32, handle: u64) {
        if self.show_later(index, handle) {
            self.flip(list, index, handle, Some(crate::frame::current()));
        }
    }

    /// What slot `index` shows until the texture the record at `handle` views
    /// is shown. False: it shows it, or there is none.
    fn show_later(&self, index: u32, handle: u64) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        let key = record_key(handle);
        let view = view_at(key as u32, (key >> 32) as u32);
        let (true, Some(view)) = (key != 0, view) else {
            return false;
        };
        let stale = {
            let _made = self.made.lock(index);
            let Some(shown) = self.made.get(index) else {
                return false;
            };
            if shown == key {
                return false;
            }
            // (As `mirror`.)
            let stale = self.note_buffer(index, Some(&view), true);
            let old = view_at(shown as u32, (shown >> 32) as u32);
            let kept = old.is_some_and(|old| keeps_shown(kin(&old, &view)));
            if shown == 0 || !kept {
                #[cfg(feature = "diagnostics")]
                note_before(index, shown, "neutral");
                #[cfg(feature = "diagnostics")]
                self.unshown(index, shown, Unshown::ShowAfter);
                self.quick_is(index, 0);
                self.made.set(index, 0);
                let kept = neutral_for(&view, self.at(index));
                self.put(index);
                self.clear_twin(index);
                LATE[3].fetch_add(u64::from(kept.is_some()), Relaxed);
                self.neutral_given(index, kept.is_some(), texture_shown(shown), Gave::Upload);
                #[cfg(feature = "diagnostics")]
                swapped(index, shown, key, "upload");
                self.keep(index, kept);
            }
            stale
        };
        self.unmake_stale(index, stale);
        true
    }

    /// [`HostHeap::texture_slot_show_after`] of a texture whose upload `job`
    /// makes: shown when that has run.
    pub(crate) fn texture_slot_show_ahead(&self, job: &crate::texture::ahead::Job, index: u32, handle: u64) {
        if !self.show_later(index, handle) {
            return;
        }
        let (heap, key) = (std::ptr::from_ref(self) as usize, record_key(handle));
        let late = Some(crate::frame::current());
        let asked = crate::host::now_ms();
        job.then(move || {
            let flip = Flip { after: 0, heap, index, handle, key, late, asked };
            FLIPS.lock().unwrap_or_else(|e| e.into_inner()).push(flip);
        });
    }

    /// [`HostHeap::mirror`] of a slot whose table a draw read: a texture made
    /// a moment ago is shown after the draw's list ([`show_after`]; the draw
    /// reads the table's dynamic slots).
    pub(crate) fn mirror_after(&self, list: &crate::host::HostList, index: u32, handle: u64) {
        if show_after()
            && index < self.count
            && !self.texture_slot_made_from(index, handle)
            && let Some(view) = super::view(handle)
            && let Some(View::Shader(resource, _)) = placed_texture(&view).or(Some(view))
            && crate::resource::buffer_bytes(resource as crate::object::This).is_none()
            && crate::resource::host_resource(resource as crate::object::This).is_some_and(crate::pool::fresh)
            && !crate::texture::ahead::there(resource as crate::object::This)
        {
            return self.texture_slot_show_after(list, index, handle);
        }
        self.mirror(index, handle, true);
    }

    fn flip(&self, list: &crate::host::HostList, index: u32, handle: u64, late: Option<u64>) {
        let (heap, key) = (std::ptr::from_ref(self) as usize, record_key(handle));
        let asked = crate::host::now_ms();
        list.defer_host(move || {
            let after = crate::host::submissions().0;
            let flip = Flip { after, heap, index, handle, key, late, asked };
            FLIPS.lock().unwrap_or_else(|e| e.into_inner()).push(flip);
        });
    }

    /// Makes the slots whose new view's upload has run
    /// ([`HostHeap::texture_slot_flip`]); returns how many.
    pub(crate) fn texture_slots_flip(&self) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        self.check_kept();
        let finished = crate::host::submissions().1;
        let ready: Vec<Flip> = {
            let mut flips = FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            if flips.is_empty() {
                return 0;
            }
            let own = std::ptr::from_ref(self) as usize;
            let (ready, wait): (Vec<Flip>, Vec<Flip>) =
                flips.drain(..).partition(|f| f.after <= finished && f.heap == own);
            *flips = wait;
            ready
        };
        {
            let mut pending = NEW_PENDING.lock().unwrap_or_else(|e| e.into_inner());
            if !pending.is_empty() {
                for f in &ready {
                    pending.remove(&(f.heap, f.index, f.key));
                }
            }
        }
        let mut flipped = 0;
        let mut retry_flips = Vec::new();
        for mut f in ready {
            let _made = self.made.lock(f.index);
            let Some(shown) = self.made.get(f.index) else {
                continue;
            };
            if shown == f.key {
                continue;
            }
            // Written again since, or made null: that write is in the queue.
            // (A slot shown late is null until now.)
            let view = view_at(f.key as u32, (f.key >> 32) as u32);
            let there = shown != 0 || f.late.is_some();
            let (true, true, Some(view)) = (f.key != 0 && record_key(f.handle) == f.key, there, view) else {
                FLIPPED[1].fetch_add(1, Relaxed);
                LATE[4].fetch_add(u64::from(f.late.is_some()), Relaxed);
                continue;
            };
            // Its memory went meanwhile: the texture pass finds that. Pass
            // `seen = false` so any stale `recheck` entry is replaced and the
            // slot is immediately retried instead of staying permanently grey.
            if f.late.is_some()
                && let View::Placed(_, resource, desc) = &view
            {
                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let len = crate::resource::placed_bytes(resource).unwrap_or(1);
                if crate::texture::mapped_bytes(address as *const u8, len as usize) == 0 {
                    LATE[4].fetch_add(1, Relaxed);
                    FLIP_AWAY.fetch_add(1, Relaxed);
                    self.queue_texture(f.index, true, false, crate::frame::current());
                    continue;
                }
            }
            // Never flip a live GPU descriptor to a newly placed `pool.rs` host
            // texture whose submission-time `Staging::refresh()` aborted without
            // recording any `CopyTextureRegion` (exposing raw recycled VRAM from
            // previously evicted textures — purple/green striped mosaic flashes).
            let target_res = match &view {
                View::Placed(false, resource, desc) if resource[0] != 1 => {
                    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                    Some(crate::resource::placed_known(address, resource))
                }
                View::Shader(res, _) => Some(Some(*res as crate::object::This)),
                _ => None,
            };
            if let Some(maybe_res) = target_res {
                match maybe_res.and_then(|res| crate::resource::copy_ready_for_flip(res, finished)) {
                    None => {
                        LATE[4].fetch_add(u64::from(f.late.is_some()), Relaxed);
                        self.queue_texture(f.index, true, false, crate::frame::current());
                        continue;
                    }
                    Some(wait) if wait > finished => {
                        f.after = wait;
                        retry_flips.push(f);
                        continue;
                    }
                    Some(_) => {}
                }
            }
            if let Some(kept) = make(&view, self.at(f.index)) {
                #[cfg(feature = "diagnostics")]
                note_before(f.index, shown, if f.late.is_some() { "shown after its upload" } else { "flip" });
                self.put(f.index);
                #[cfg(feature = "diagnostics")]
                let was = shown;
                self.quick_is(f.index, 0);
                self.made.set(f.index, f.key);
                self.keep(f.index, kept);
                self.quick_is(f.index, f.key);
                #[cfg(feature = "diagnostics")]
                if f.late.is_some() && was == 0 {
                    crate::flashrec::note(|| format!("shown slot {} {}", f.index, view_said(f.key)));
                }
                FLIPS_MADE.fetch_add(1, Relaxed);
                #[cfg(feature = "diagnostics")]
                if f.late.is_some() && was != 0 {
                    same_bytes(was, f.key);
                }
                crate::texlate::note(
                    if f.late.is_some() { crate::texlate::Kind::New } else { crate::texlate::Kind::Sharper },
                    f.asked,
                );
                if let Some(since) = f.late {
                    let frames = crate::frame::current().saturating_sub(since);
                    let n = LATE[0].fetch_add(1, Relaxed) + 1;
                    let all = LATE[1].fetch_add(frames, Relaxed) + frames;
                    let most = LATE[2].fetch_max(frames, Relaxed).max(frames);
                    if n == 1 || n.is_multiple_of(5000) {
                        tracing::info!(
                            "slots shown after their texture's upload (VICTORY_SHOW_AFTER=1), since the start: {n}, {:.2} frames after they were asked for, the longest {most}; the neutral texture meanwhile in {}; {} not shown any more by then",
                            all as f64 / n as f64,
                            LATE[3].load(Relaxed),
                            LATE[4].load(Relaxed)
                        );
                    }
                } else {
                    flipped += 1;
                }
            } else {
                // `make` could not create the host view yet: re-queue so the
                // slot does not get dropped on grey.
                self.queue_texture(f.index, true, false, crate::frame::current());
            }
        }
        if !retry_flips.is_empty() {
            FLIPS.lock().unwrap_or_else(|e| e.into_inner()).extend(retry_flips);
        }
        FLIPPED[0].fetch_add(flipped as u64, Relaxed);
        flipped
    }

    /// Slot `index` was given a gray stand-in (`given`; else a null view),
    /// having shown a texture until then (`had`): counted, and noted for
    /// [`HostHeap::neutral_census`].
    fn neutral_given(&self, index: u32, given: bool, had: bool, by: Gave) {
        use std::sync::atomic::Ordering::Relaxed;
        if !given {
            return;
        }
        NEUTRAL_BY[by as usize][0].fetch_add(1, Relaxed);
        NEUTRAL_BY[by as usize][1].fetch_add(u64::from(had), Relaxed);
        NEUTRAL[0].fetch_add(1, Relaxed);
        NEUTRAL[1].fetch_add(u64::from(had), Relaxed);
        let mut shown = NEUTRAL_SHOWN.lock().unwrap_or_else(|e| e.into_inner());
        if shown.len() < 1 << 20 {
            let key = (std::ptr::from_ref(self) as usize, index);
            let since = crate::host::now_ms();
            // (Given again while it waits: since the first time.)
            shown.entry(key).and_modify(|e| e.1 |= had).or_insert((since, had));
        }
    }

    /// Diagnostics: the slots that show a gray stand-in now (at most 4,096
    /// of them looked at), by what they wait for: the title's record there is
    /// no texture's view any more, or names no memory; its memory is not
    /// mapped; mapped in part; mapped, and the slot is in the queue of
    /// textures picked by index; mapped, and it is in no queue and no flip is
    /// on its way (a table's slot waits for its draw; another would stay
    /// gray). `handle`: where the title's record of a slot lies.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn neutral_waits(&self, handle: impl Fn(u32) -> Option<u64>) -> [u64; 7] {
        let own = std::ptr::from_ref(self) as usize;
        let slots: Vec<u32> = {
            let shown = NEUTRAL_SHOWN.lock().unwrap_or_else(|e| e.into_inner());
            shown.keys().filter(|&&(heap, _)| heap == own).map(|&(_, index)| index).take(4096).collect()
        };
        let flips: std::collections::HashSet<u32> = {
            let flips = FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            flips.iter().filter(|f| f.heap == own).map(|f| f.index).collect()
        };
        let mut c = [0u64; 7];
        for index in slots {
            if self.made.get(index) != Some(0) {
                continue;
            }
            let at = match handle(index).and_then(super::view) {
                Some(View::Placed(false, resource, desc)) if resource[0] != 1 && placed_address(&desc) != 0 => {
                    let len = crate::resource::placed_bytes_from(&resource, crate::resource::first_mip(&desc)).unwrap_or(1);
                    let mapped = crate::texture::mapped_bytes(placed_address(&desc) as *const u8, len as usize);
                    if mapped == 0 {
                        1
                    } else if mapped < len {
                        2
                    } else if self.textures.of(index).slots.contains_key(&index) {
                        3
                    } else if flips.contains(&index) {
                        4
                    } else if self.tabled_lately(index, crate::frame::current()) {
                        5
                    } else {
                        6
                    }
                }
                _ => 0,
            };
            c[at] += 1;
        }
        c
    }

    /// Diagnostics: the slots that have shown a gray stand-in the longest, at
    /// most `most` of those at it for five seconds or more: what each is and
    /// what the queue has of it. (After [`HostHeap::neutral_census`], which
    /// forgets those that show something else by now.)
    #[cfg(feature = "diagnostics")]
    pub(crate) fn neutral_longest(&self, most: usize, now: u64, handle: impl Fn(u32) -> Option<u64>) -> Vec<String> {
        let own = std::ptr::from_ref(self) as usize;
        let mut slots: Vec<(u64, u32, bool)> = {
            let shown = NEUTRAL_SHOWN.lock().unwrap_or_else(|e| e.into_inner());
            shown
                .iter()
                .filter(|((heap, _), (since, _))| *heap == own && now.saturating_sub(*since) >= 5_000)
                .map(|(&(_, index), &(since, had))| (since, index, had))
                .collect()
        };
        slots.sort_unstable();
        slots.truncate(most);
        slots
            .into_iter()
            .map(|(since, index, had)| {
                let words = handle(index).map(|at| {
                    // SAFETY: the handle is a descriptor slot in title memory.
                    unsafe { (at as *const [u32; 3]).read_unaligned() }
                });
                let view = handle(index).and_then(super::view);
                let what = match &view {
                    Some(View::Placed(false, resource, desc)) => {
                        let (at, first) = (placed_address(desc), crate::resource::first_mip(desc));
                        let len = crate::resource::placed_bytes_from(resource, first).unwrap_or(0);
                        let mapped = if at == 0 { 0 } else { crate::texture::mapped_bytes(at as *const u8, len as usize) };
                        let copy = crate::resource::placed_known(at, resource).map(|t| crate::resource::copy_covers(t, first));
                        format!(
                            "a placed texture at {at:#x}, {}x{}x{} levels {} format {}, from level {first}, {mapped} of {len} bytes mapped, changed at frame {:?}, its copy has the level: {copy:?}",
                            resource[4],
                            resource[6],
                            resource[7] & 0xffff,
                            resource[7] >> 16,
                            resource[8],
                            crate::soft::texture_pages(at as usize, len as usize).1,
                        )
                    }
                    Some(View::Placed(true, ..)) => "an unordered view placed in memory".to_owned(),
                    Some(View::Shader(0, _)) => "the title's null view".to_owned(),
                    Some(View::Shader(r, _)) => match crate::resource::buffer_bytes(*r as crate::object::This) {
                        Some((_, bytes)) => format!("a buffer of {bytes} bytes"),
                        None => format!(
                            "a texture object {r:#x}, filled by the title: {}, with a host copy: {}",
                            crate::resource::title_fills(*r as crate::object::This),
                            crate::resource::copy_state(*r as crate::object::This).is_some_and(|c| c.0 == 2)
                        ),
                    },
                    Some(_) => "another kind of view".to_owned(),
                    None => format!("no view of ours: {words:x?}"),
                };
                let queue = match self.textures.of(index).slots.get(&index) {
                    Some(w) => format!(
                        "in the queue: due at frame {}, written in {}, {} looks, {} bytes of it uploaded, away since {}",
                        w.due, w.written, w.looks, w.mapped, w.away
                    ),
                    None => "not in the queue".to_owned(),
                };
                format!(
                    "slot {index}, {:.1} s{}: {what}; {queue}; a table's at {} (frame {})",
                    now.saturating_sub(since) as f64 / 1000.0,
                    if had { ", had shown a texture" } else { "" },
                    self.tabled_stamp(index),
                    crate::frame::current()
                )
            })
            .collect()
    }

    /// The slots of this heap that show a gray stand-in now: how many, of
    /// them those that had shown a texture before, and the longest any has
    /// shown it (ms). Forgets those that show something else by now.
    pub(crate) fn neutral_census(&self) -> (u64, u64, u64) {
        use windows::core::Interface;
        let stands: Vec<*mut std::ffi::c_void> =
            NEUTRALS.iter().filter_map(|n| n.get().and_then(Option::as_ref)).map(Interface::as_raw).collect();
        let own = std::ptr::from_ref(self) as usize;
        let now = crate::host::now_ms();
        let (mut count, mut had, mut longest) = (0, 0, 0);
        let mut shown = NEUTRAL_SHOWN.lock().unwrap_or_else(|e| e.into_inner());
        shown.retain(|&(heap, index), &mut (since, after)| {
            if heap != own {
                // (Another heap's: until that heap is counted, or forgotten
                // past a minute.)
                return now.saturating_sub(since) < 60_000;
            }
            let raw = self.kept.get(index as usize).map_or(std::ptr::null_mut(), |p| p.load(std::sync::atomic::Ordering::Acquire));
            let still = self.made.get(index) == Some(0) && !raw.is_null() && stands.contains(&raw);
            if still {
                count += 1;
                had += u64::from(after);
                longest = longest.max(now.saturating_sub(since));
            }
            still
        });
        (count, had, longest)
    }

    /// What the slots of the queue of textures picked by index show while
    /// they wait, now: for the slots waiting for their memory (a look found
    /// it away) and for those not looked at yet, how many show nothing (a
    /// null view: zeros, black with alpha 0), how many the gray stand-in, and
    /// how many something made (an older view or texture they keep, or this
    /// one's); and how many slots uploaded whole wait for a look again. A
    /// shader that reads one of the first kind reads black: if the title
    /// draws with such textures, these are the black surfaces of an area
    /// still loading.
    pub(crate) fn queue_shown(&self) -> [u64; 7] {
        use windows::core::Interface;
        let stands: Vec<*mut std::ffi::c_void> =
            NEUTRALS.iter().filter_map(|n| n.get().and_then(Option::as_ref)).map(Interface::as_raw).collect();
        let mut slots: Vec<(u32, bool, bool)> = Vec::new();
        self.textures.each(|textures| {
            slots.extend(
                textures
                    .slots
                    .iter()
                    .map(|(&index, w)| (index, w.checked.2 != 0, w.looks > 0 && w.checked.2 == 0 && w.mapped == 0)),
            );
        });
        // [rechecks, away: null, gray, made, fresh: null, gray, made]
        let mut c = [0u64; 7];
        for (index, recheck, away) in slots {
            if recheck {
                c[0] += 1;
                continue;
            }
            let base = if away { 1 } else { 4 };
            let raw = self.kept.get(index as usize).map_or(std::ptr::null_mut(), |p| p.load(std::sync::atomic::Ordering::Acquire));
            let shown = match self.made.get(index) {
                Some(0) | None if raw.is_null() || !stands.contains(&raw) => 0,
                Some(0) | None => 1,
                Some(_) => 2,
            };
            c[base + shown] += 1;
        }
        c
    }

    /// The memory of the texture title slot `index` views is there (again):
    /// see [`HostHeap::texture_slot_gone`].
    pub(crate) fn texture_slot_here(&self, index: u32) {
        let mut away = self.away.lock().unwrap_or_else(|e| e.into_inner());
        if !away.is_empty() {
            away.remove(&index);
        }
    }

    /// Makes host slot `index` as it is before its view is made: a null
    /// view of the kind it held, or the gray stand-in ([`waits_gray`]). Under
    /// its lock ([`Made`]).
    fn unmake(&self, index: u32) {
        self.quick_is(index, 0);
        let Some(key) = self.made.get(index) else {
            return;
        };
        self.made.set(index, 0);
        if key == 0 {
            return;
        }
        let stand = match view_at(key as u32, (key >> 32) as u32) {
            Some(view) if waits_gray(&view) => neutral_for(&view, self.at(index)),
            Some(view) => {
                null_for(&view, self.at(index));
                None
            }
            None => {
                null_view(self.at(index));
                None
            }
        };
        self.put(index);
        self.clear_twin(index);
        self.neutral_given(index, stand.is_some(), true, Gave::Gone);
        #[cfg(feature = "diagnostics")]
        swapped(index, key, 0, "gone");
        self.keep(index, stand);
    }

    /// The slots [`HostHeap::note_buffer`] found stale for slot `index`, with
    /// what they were made from then, become null. None of their locks is
    /// held here; one made from another record meanwhile is left as it is.
    fn unmake_stale(&self, index: u32, stale: Vec<(u32, u64)>) {
        for (slot, key) in stale {
            if slot == index || key == 0 {
                continue;
            }
            let _made = self.made.lock(slot);
            if self.made.get(slot) == Some(key) {
                #[cfg(feature = "diagnostics")]
                self.unshown(slot, key, Unshown::Stale);
                self.unmake(slot);
            }
        }
    }

    /// Title slot `index` is a table's ([`HostHeap::tabled`]). `read`: a
    /// draw read it through the table and brought what it views up to
    /// date, so the slot leaves the queue of textures picked by index; the
    /// caller makes the host slot in place ([`HostHeap::mirror`]), as the
    /// pass would have, for a shader that picks it by index all the same.
    pub(crate) fn texture_slot_tabled(&self, index: u32, read: bool) {
        self.tabled_in(index, read, crate::frame::current());
    }

    /// [`HostHeap::texture_slot_tabled`] in frame `frame`.
    pub(crate) fn tabled_in(&self, index: u32, read: bool, frame: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        let Some(stamp) = self.tabled.get(index as usize) else {
            return;
        };
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        let old = stamp.load(Relaxed);
        if !read {
            if old & !TABLED_READ != now {
                stamp.store(now, Relaxed);
            }
            return;
        }
        // Once per slot and frame: tables are read by every draw.
        if old != now | TABLED_READ {
            stamp.store(now | TABLED_READ, Relaxed);
        }
        // Check `queued.may(index)` outside `old != now | TABLED_READ` (a single
        // Acquire bit load, false once removed) so no slot can stay orphaned in
        // `TextureQueue` across duplicate calls in the same frame.
        if tabled_out() && self.queued.may(index) {
            let mut textures = self.textures.of(index);
            if textures.take_out(index) {
                TABLED_WRITES[1].fetch_add(1, Relaxed);
            }
        }
    }

    /// Whether title slot `index` was a table's within the last
    /// [`TABLED_FRAMES`] frames before `frame` (never, if such slots are
    /// to be queued as any other).
    fn tabled_lately(&self, index: u32, frame: u64) -> bool {
        self.tabled_within(index, frame, TABLED_FRAMES)
    }

    /// Whether slot `index` was read through a descriptor table within `window` frames.
    fn tabled_within(&self, index: u32, frame: u64, window: u64) -> bool {
        let stamp = self.tabled_stamp(index) & !TABLED_READ;
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        tabled_out() && stamp != 0 && u64::from(now.wrapping_sub(stamp)) <= window
    }

    /// A draw of `frame` is about to read title slot `index` through the
    /// title's own table: said before it reads the slot's record, so that
    /// the title's write of the slot either is the record the draw then
    /// reads (and the draw makes the slot from it), or finds the slot read
    /// in this frame ([`HostHeap::table_read_now`]) and makes it itself
    /// (`crate::tablewrite`). For that, the stamp is stored with a full
    /// barrier before the record is read; the writer's is the slot's lock,
    /// taken between its write of the record and its look at the stamp.
    /// Once per slot and frame.
    #[inline]
    pub(crate) fn table_reads(&self, index: u32, frame: u64) {
        use std::sync::atomic::Ordering::{Relaxed, SeqCst};
        let Some(stamp) = self.table_read.get(index as usize) else {
            return;
        };
        let now = (frame as u32).wrapping_add(1).max(1);
        let old = stamp.load(Relaxed);
        if old != now {
            // (Lost to another thread's stamp: as good as this one.)
            let _ = stamp.compare_exchange(old, now, SeqCst, Relaxed);
        }
    }

    /// Whether a draw of the frame under way has read title slot `index`
    /// through the title's own table ([`HostHeap::table_reads`]). (Never
    /// for a title that does not wait for frames: it has no frame count,
    /// and a slot read once would count as read for good.)
    fn table_read_now(&self, index: u32) -> bool {
        let frame = crate::frame::current();
        let now = (frame as u32).wrapping_add(1).max(1);
        frame != 0
            && self
                .table_read
                .get(index as usize)
                .is_some_and(|stamp| stamp.load(std::sync::atomic::Ordering::SeqCst) == now)
    }

    /// What `tabled` holds for title slot `index`; 0: never a table's.
    fn tabled_stamp(&self, index: u32) -> u32 {
        self.tabled
            .get(index as usize)
            .map_or(0, |s| s.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// The queue's part of a write of title slot `index` in `frame`:
    /// `texture`, whether it now holds a view of a texture the title may
    /// fill; `seen` as for [`HostHeap::note_buffer`].
    fn queue_texture(&self, index: u32, texture: bool, seen: bool, frame: u64) {
        self.queue_texture_with(index, texture, seen, false, frame);
    }

    /// [`HostHeap::queue_texture`] with `tabled_read`: whether this call is
    /// directly from a draw-table read (avoids inserting into `TextureQueue`
    /// only for `tabled_in` to remove it immediately after).
    fn queue_texture_with(&self, index: u32, texture: bool, seen: bool, tabled_read: bool, frame: u64) {
        if !texture && !self.queued.may(index) {
            return;
        }
        let stamp = if tabled_out() { self.tabled_stamp(index) } else { 0 };
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        // A table's slot lately: the draw that reads it uploads its
        // texture, so its write waits for that draw.
        let lately = stamp != 0 && u64::from(now.wrapping_sub(stamp & !TABLED_READ)) <= TABLED_FRAMES;
        // Made now by a draw of this frame that read it through a table:
        // up to date.
        let read_now = seen && ((tabled_read && tabled_out()) || stamp == now | TABLED_READ);
        // (A slot is written by one thread at a time.)
        if !(texture && !read_now) && !self.queued.may(index) {
            return;
        }
        let mut textures = self.textures.of(index);
        if texture && !read_now {
            let due = if lately && !seen {
                TABLED_WRITES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                frame + TABLED_GRACE
            } else {
                0
            };
            textures.written(index, frame, due, seen);
        } else {
            textures.remove(index);
        }
    }

    /// Title slot `index` lies in a table a draw reads or had made afresh:
    /// what it holds is the draw's to make ([`HostHeap::copied_tabled`]).
    pub(crate) fn slot_tabled(&self, index: u32) {
        self.tabled_in(index, false, crate::frame::current());
    }

    /// The title slots that hold buffer views.
    pub(crate) fn buffer_slots(&self) -> Vec<u32> {
        self.buffers.all(u64::MAX)
    }

    /// Of [`HostHeap::buffer_slots`], those of one of `PARTS` parts: every
    /// slot is in the same part each time.
    pub(crate) fn buffer_slots_of<const PARTS: u32>(&self, part: u32) -> Vec<u32> {
        self.buffers.part::<PARTS>(part)
    }

    /// The title slots whose buffer view was written, or went, since the
    /// last call.
    pub(crate) fn buffer_changes(&self) -> Vec<u32> {
        self.changed.take()
    }

    /// Records what title slot `index` now holds for shaders that pick
    /// buffers from the heap: its element stride in the table, and whether
    /// it is a buffer view at all.
    /// `seen`: the slot was not written now, a draw or a pass made its
    /// host slot from what it held.
    /// Returns the title slots whose placed texture view the write made
    /// stale ([`Spans`]), each with the record its host slot is made from:
    /// out of the queue of textures already, their host slots are the
    /// caller's to make null when it has let go of its own slot's lock
    /// ([`HostHeap::unmake_stale`]).
    fn note_buffer(&self, index: u32, view: Option<&View>, seen: bool) -> Vec<(u32, u64)> {
        self.note_buffer_with(index, view, seen, true, false)
    }

    fn note_buffer_with(&self, index: u32, view: Option<&View>, seen: bool, note_change: bool, tabled_read: bool) -> Vec<(u32, u64)> {
        if self.sampler {
            return Vec::new();
        }
        // Measured for the texture side of the same gap (textures a shader
        // picks by a computed index are neither made, if placed, nor
        // uploaded): slots written with a placed texture view, and with a
        // view of a texture object.
        let texture = match view {
            Some(View::Placed(false, resource, _)) if resource[0] != 1 => {
                bump(&PLACED_TEXTURE_SLOTS, 0);
                true
            }
            Some(View::Shader(r, _)) if crate::resource::buffer_bytes(*r as crate::object::This).is_none() => {
                bump(&OBJECT_TEXTURE_SLOTS, 1);
                true
            }
            _ => false,
        };
        if texture || self.queued.may(index) {
            self.queue_texture_with(index, texture, seen, tabled_read, crate::frame::current());
        }
        #[cfg(feature = "diagnostics")]
        if !seen
            && let Some(View::Placed(false, resource, desc)) = view
            && resource[0] != 1
        {
            let bytes = |first: u32| crate::resource::placed_bytes_from(resource, first);
            crate::late::viewed(placed_address(desc), resource, crate::resource::first_mip(desc), bytes);
        }
        // The memory a placed texture view describes. Not for a slot
        // tables read (thousands of writes a frame, each read by its
        // draw): no pass looks at it, and the same texture's view in a
        // slot shaders pick by index says what it says.
        let placed_view = match view {
            Some(View::Placed(false, resource, desc))
                if resource[0] != 1 && !self.tabled_lately(index, crate::frame::current()) =>
            {
                // (And the level the view starts at: word 4 of a texture
                // view's description, after format, dimension, mapping
                // and a pad.)
                let at = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let held = crate::resource::placed_bytes_from(resource, crate::resource::first_mip(desc));
                // (Address 0: no memory yet, no span: `Spans::note`.)
                (at != 0).then(|| (resource, at, desc[4], held.map_or(u64::MAX, |held| at.saturating_add(held))))
            }
            _ => None,
        };
        // (Under the slot's lock, as every write of it: whether it is in
        // `spanned` changes only here.)
        let in_spans = |index: u32| {
            let bit = 1u64 << (index % 64);
            self.spanned.0.get(index as usize / 64).is_none_or(|w| w.load(std::sync::atomic::Ordering::Acquire) & bit != 0)
        };
        let stale = if placed_view.is_none() && !in_spans(index) && spans_quick() {
            bump(&SPANS_QUICK[0], 2);
            Vec::new()
        } else {
            use std::sync::atomic::Ordering::Relaxed;
            bump(&SPANS_QUICK[1], 3);
            let mut placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            let span = placed_view.and_then(|(resource, start, first, held)| {
                Some((start, start.saturating_add(placed.bytes(resource)?), first, held))
            });
            match span {
                Some((start, end, first, held)) => {
                    SPANNED[0].fetch_min(start, Relaxed);
                    SPANNED[1].fetch_max(end, Relaxed);
                    placed.rule = stale_rule();
                    self.spanned.put(index);
                    let stale = placed.note(index, start, end, !seen);
                    placed.shows(index, first, held);
                    // (Under the lock of `placed`: a later write of one of
                    // them comes by here before it makes the slot.)
                    stale.into_iter().map(|slot| (slot, self.made.get(slot).unwrap_or(0))).collect()
                }
                None => {
                    placed.forget(index);
                    self.spanned.remove(index);
                    Vec::new()
                }
            }
        };
        if !stale.is_empty() {
            STALE[0].fetch_add(stale.len() as u64, std::sync::atomic::Ordering::Relaxed);
            for &(slot, _) in &stale {
                self.textures.of(slot).remove(slot);
            }
        }
        let stride = view.and_then(view_stride);
        let kind = view.map_or(0, view_kind);
        let address = view.and_then(view_address).unwrap_or(0);
        let size = view.map_or(0, view_size);
        self.write_title_meta(index, stride.unwrap_or(0) | kind, address, size);
        let was = if stride.is_some() && !(tabled_read && self.copied_waits()) {
            self.buffers.put(index);
            true
        } else {
            self.buffers.remove(index)
        };
        if was && note_change {
            self.changed.put(index);
        }
        stale
    }

    /// Writes `(stride_kind, address, size)` into the WC `self.strides` upload
    /// buffer only for fields that differ from our RAM shadow `self.title_meta`,
    /// avoiding redundant scattered WC bus flushes across 0 / 8 MiB / 24 MiB.
    #[inline]
    fn write_title_meta(&self, index: u32, stride_kind: u32, address: u64, size: u32) {
        let Some((_, _, data)) = &self.strides else {
            return;
        };
        let Some((s_cached, a_cached, z_cached)) = self.title_meta.get(index as usize) else {
            return;
        };
        use std::sync::atomic::Ordering::Relaxed;
        use victory_shader::emit::{VIEW_ADDRESSES, VIEW_SIZES};
        const _: () = assert!(VIEW_ADDRESSES.is_multiple_of(8));
        // SAFETY: `index < title_meta.len() <= SLOT_STRIDES_COUNT`, so all
        // three offsets lie within `SLOT_STRIDES_BYTES`; shaders read while we
        // write (each word is one the slot had or has).
        unsafe {
            if s_cached.load(Relaxed) != stride_kind {
                s_cached.store(stride_kind, Relaxed);
                (*data as *mut u32).add(index as usize).write_volatile(stride_kind);
            }
            if a_cached.load(Relaxed) != address {
                a_cached.store(address, Relaxed);
                ((*data + VIEW_ADDRESSES as usize) as *mut u64).add(index as usize).write_volatile(address);
            }
            if z_cached.load(Relaxed) != size {
                z_cached.store(size, Relaxed);
                ((*data + VIEW_SIZES as usize) as *mut u32).add(index as usize).write_volatile(size);
            }
        }
    }

    /// Fast-path [`HostHeap::note_buffer_with`] for a buffer view whose
    /// [`BufferMeta`] was already computed or cached in [`MirrorCache`]:
    /// skips texture checks, placed-view parsing, and redundant `view_stride`/
    /// `view_kind`/`view_address`/`view_size` parses.
    fn note_buffer_meta(&self, index: u32, meta: BufferMeta, seen: bool, note_change: bool, tabled_read: bool, write_wc: bool) {
        if self.sampler {
            return;
        }
        if self.queued.may(index) {
            self.queue_texture(index, false, seen, crate::frame::current());
        }
        let in_spans = |index: u32| {
            let bit = 1u64 << (index % 64);
            self.spanned
                .0
                .get(index as usize / 64)
                .is_none_or(|w| w.load(std::sync::atomic::Ordering::Acquire) & bit != 0)
        };
        if !in_spans(index) && spans_quick() {
            bump(&SPANS_QUICK[0], 2);
        } else {
            bump(&SPANS_QUICK[1], 3);
            let mut placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            placed.forget(index);
            self.spanned.remove(index);
        }
        if write_wc {
            self.write_title_meta(index, meta.stride.unwrap_or(0) | meta.kind, meta.address, meta.size);
        }
        let was = if meta.stride.is_some() && !(tabled_read && self.copied_waits()) {
            self.buffers.put(index);
            true
        } else {
            self.buffers.remove(index)
        };
        if was && note_change {
            self.changed.put(index);
        }
    }

    /// Gives back `n` dynamic slots from `first` (an index [`dynamic`]
    /// returned).
    ///
    /// [`dynamic`]: HostHeap::dynamic
    pub(crate) fn release(&self, first: u32, n: u32) {
        let Some(at) = first.checked_sub(self.count) else {
            return;
        };
        if let Some(out) = self.chunk_out.get((at / CHUNK) as usize)
            && out.load(std::sync::atomic::Ordering::Acquire) > 0
        {
            self.chunk_let_go(at / CHUNK, n);
            return;
        }
        let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
        let end = (at + n).min(self.dynamic) as usize;
        if let Some(slots) = guard.1.get_mut(at as usize..end) {
            let given = slots.iter().filter(|taken| **taken).count() as u32;
            self.free.fetch_add(given, std::sync::atomic::Ordering::Relaxed);
            self.too_long.store(u32::MAX, std::sync::atomic::Ordering::Relaxed);
            slots.fill(false);
        }
    }

    /// Sweeps currently-free dynamic descriptor slots (`index >= self.count`)
    /// that still hold strong COM references in `self.kept`, overwrites them
    /// (and their raw twins) with static null descriptors, and retires unique
    /// displaced COM handles via [`crate::host::retire_resources`].
    ///
    /// Runs asynchronously on `victory-later` right before `shadow::let_go_idle`
    /// so hot `release()` calls pay zero descriptor-copy or COM-drop overhead,
    /// while idle `LOOSE`/`EXACT` windows pinned solely by unused high-watermark
    /// dynamic slots are reclaimed cleanly.
    pub(crate) fn unpin_free_dynamic_slots(&self) -> usize {
        use std::collections::HashSet;
        use std::sync::atomic::Ordering;
        use windows::core::Interface;

        if self.sampler || self.dynamic == 0 {
            return 0;
        }
        const WINDOW: usize = 8192;
        let base = self.count as usize;
        let total = (self.dynamic as usize).min(self.kept.len().saturating_sub(base));
        if total == 0 {
            return 0;
        }
        let host_ref = host();
        let step = self.step as usize;
        let mut dropped: Vec<ID3D12Resource> = Vec::new();
        let mut seen_ptrs: HashSet<usize> = HashSet::new();
        let mut cleared_slots = 0usize;

        let mut win_start = 0usize;
        while win_start < total {
            let win_end = (win_start + WINDOW).min(total);
            // Lock-free fast skip: never lock `self.next` for untouched regions.
            let any_kept = (base + win_start..base + win_end)
                .any(|slot_idx| !self.kept[slot_idx].load(Ordering::Acquire).is_null());
            if !any_kept {
                win_start = win_end;
                continue;
            }
            // Temporarily claim only free+dirty slots in this window so
            // concurrent `dynamic()` / `take_chunk()` calls cannot allocate
            // them while we null their descriptors and swap out `self.kept`.
            let runs = {
                let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
                let (runs, claimed) = claim_free_runs_in(&mut guard.1, win_start, win_end, |rel| {
                    !self.kept[base + rel].load(Ordering::Acquire).is_null()
                });
                if claimed != 0 {
                    self.free.fetch_sub(claimed, Ordering::Relaxed);
                }
                runs
            };
            if runs.is_empty() {
                win_start = win_end;
                continue;
            }
            for &(rel_start, run_len) in &runs {
                let slot_start = base + rel_start;
                let slot_end = slot_start + run_len;
                let count = run_len as u32;
                let batched = host_ref
                    .is_some_and(|h| copy_static_null_run(h, self.cpu(slot_start as u32), step, count));
                if !batched {
                    for slot_idx in slot_start..slot_end {
                        let slot = slot_idx as u32;
                        null_buffer_view(self.at(slot));
                        self.put(slot);
                    }
                }
                let mut twin_lo = usize::MAX;
                let mut twin_hi = 0usize;
                for slot_idx in slot_start..slot_end {
                    if let Some(made) = self.twins.get(slot_idx)
                        && made.load(Ordering::Relaxed)
                    {
                        if twin_lo == usize::MAX {
                            twin_lo = slot_idx;
                        }
                        twin_hi = slot_idx + 1;
                    }
                }
                if twin_lo < twin_hi {
                    for slot_idx in twin_lo..twin_hi {
                        if let Some(made) = self.twins.get(slot_idx) {
                            made.store(false, Ordering::Relaxed);
                        }
                    }
                    let twin_count = (twin_hi - twin_lo) as u32;
                    let dst_first = self.raw + twin_lo as u32;
                    let twin_batched = host_ref
                        .is_some_and(|h| copy_static_null_run(h, self.cpu(dst_first), step, twin_count));
                    if !twin_batched {
                        for slot_idx in twin_lo..twin_hi {
                            let to = self.raw + slot_idx as u32;
                            null_buffer_view(self.at(to));
                            self.put(to);
                        }
                    }
                }
                for slot_idx in slot_start..slot_end {
                    let old = self.kept[slot_idx].swap(std::ptr::null_mut(), Ordering::AcqRel);
                    if !old.is_null() {
                        cleared_slots += 1;
                        // SAFETY: `self.kept[slot_idx]` owned this COM reference.
                        let res = unsafe { ID3D12Resource::from_raw(old) };
                        let raw = Interface::as_raw(&res) as usize;
                        if seen_ptrs.insert(raw) {
                            dropped.push(res);
                        }
                    }
                }
            }
            {
                let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
                let mut given = 0u32;
                for (rel_start, run_len) in runs {
                    if let Some(slots) = guard.1.get_mut(rel_start..rel_start + run_len) {
                        given = given.saturating_add(slots.iter().filter(|t| **t).count() as u32);
                        slots.fill(false);
                    }
                }
                if given != 0 {
                    self.free.fetch_add(given, Ordering::Relaxed);
                    self.too_long.store(u32::MAX, Ordering::Relaxed);
                }
            }
            win_start = win_end;
        }
        if cleared_slots != 0 {
            DYN_KEPT_CLEARED.fetch_add(cleared_slots as u64, Ordering::Relaxed);
        }
        if !dropped.is_empty() {
            crate::host::retire_resources(dropped);
        }
        cleared_slots
    }

    /// Opt-in telemetry breakdown (`VICTORY_MEM_BREAKDOWN=1`) of slots holding
    /// strong COM refs in `self.kept`:
    /// `(title_slots, title_unique_ptrs, dyn_slots, dyn_unique_ptrs, dyn_cleared_total)`.
    pub(crate) fn kept_breakdown(&self) -> (usize, usize, usize, usize, u64) {
        use std::collections::HashSet;
        use std::sync::atomic::Ordering;
        let split = (self.count as usize).min(self.kept.len());
        let mut title_slots = 0usize;
        let mut title_unique = HashSet::new();
        for c in &self.kept[..split] {
            let raw = c.load(Ordering::Relaxed) as usize;
            if raw != 0 {
                title_slots += 1;
                title_unique.insert(raw);
            }
        }
        let mut dyn_slots = 0usize;
        let mut dyn_unique = HashSet::new();
        for c in &self.kept[split..] {
            let raw = c.load(Ordering::Relaxed) as usize;
            if raw != 0 {
                dyn_slots += 1;
                dyn_unique.insert(raw);
            }
        }
        (
            title_slots,
            title_unique.len(),
            dyn_slots,
            dyn_unique.len(),
            DYN_KEPT_CLEARED.load(Ordering::Relaxed),
        )
    }

    /// Makes slot `index` (a dynamic one) from `view`; a null view if the
    /// host cannot.
    pub(crate) fn make_at(&self, index: u32, view: &View) {
        // (A sampler's record in a heap of views: a null view,
        // [`sampler_in_views`].)
        let kept = if !self.sampler && sampler_in_views(view, "a slot made for a draw") {
            None
        } else {
            make_twinned(view, self.at(index), self.twin(index))
        };
        let stand = match &kept {
            Some(_) => None,
            None if waits_gray(view) => neutral_for(view, self.at(index)),
            None => {
                null_for(view, self.at(index));
                None
            }
        };
        self.put(index);
        self.size_is(index, shown_size(view, matches!(kept, Some(Some(_)))));
        self.twin_made(index, kept.is_some() && twinned(view));
        self.keep(index, kept.flatten().or(stand));
    }

    /// Makes slot `index` (a dynamic one) the view the record `words` names,
    /// from this thread's descriptor of it if the recording `recording` has
    /// made one, else as [`HostHeap::make_at`] does, and keeps that
    /// ([`ListViews`]). Descriptor copies are appended to `pending` so a whole
    /// fresh table flushes in one `CopyDescriptors` call. What is known of the
    /// record in this recording; `None` (the slot is not made): not a view kept so.
    pub(crate) fn make_listed(
        &self,
        recording: u64,
        words: [u32; 3],
        index: u32,
        held: Option<&mut Held>,
        pending: &mut PendingCopies,
    ) -> Option<Listed> {
        if self.sampler {
            return None;
        }
        LIST_VIEWS.with(|views| {
            let mut views = views.borrow_mut();
            if views.as_ref().is_none_or(|v| v.recording != recording) {
                pending.flush();
                *views = Some(switch_list_views(views.take(), recording)?);
            }
            let views = views.as_mut()?;
            let twins = self.twins.get(index as usize).is_some();
            if !views.made.contains_key(&words) {
                let view = super::view_at(words[1], words[2])?;
                // (Not kept so: `make_at` gives its slot a null view,
                // [`sampler_in_views`].)
                if sampler_in_views(&view, "a list's views") {
                    return None;
                }
                let mut at = 2 * views.made.len() as u32;
                // (A constant buffer's bytes are copied for each draw.)
                if matches!(view, View::Constant(..)) {
                    return None;
                }
                if at >= ListViews::SLOTS {
                    VIEWS_FULL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    // Full: begun anew, with the list holding what the old
                    // ones showed (`VICTORY_VIEWS_RESTART`, on; `0`: every
                    // later view of the recording made slot by slot, and
                    // its tables without templates). Kept per recording,
                    // the busiest recordings ran out a few thousand views
                    // a second.
                    if held.is_none() || !crate::toggled!("VICTORY_VIEWS_RESTART") {
                        return None;
                    }
                    // Flush any buffered copies referencing old slots before
                    // overwriting `views.heap` from slot 0.
                    pending.flush();
                    views.begin_anew();
                    at = 0;
                }
                let twin = twinned(&view);
                let kept = with_own_twin(views.slot(at + 1), || make_twinned(&view, views.slot(at), Some(views.slot(at + 1))))?;
                let listed = Listed {
                    kind: crate::draw::view_kind(&view),
                    texture: is_texture_view(&view),
                    ready: (0, 0, false),
                    tabled: None,
                };
                let size = shown_size(&view, kept.is_some());
                views.made.insert(words, ListView { view, at, twin, size, kept, listed });
            }
            let made = &views.made[&words];
            self.note_written(index);
            pending.push(self.cpu(index), views.slot(made.at));
            self.size_is(index, made.size);
            if made.twin && twins {
                self.note_written(self.raw + index);
                pending.push(self.cpu(self.raw + index), views.slot(made.at + 1));
                self.twins[index as usize].store(true, std::sync::atomic::Ordering::Relaxed);
            } else {
                self.clear_twin(index);
            }
            match held {
                // The list holds what its slots show ([`Held`]).
                Some(held) => hold(held, made.kept.as_ref()),
                None => self.keep_ref(index, made.kept.as_ref()),
            }
            Some(made.listed)
        })
    }

    #[inline]
    fn note_written(&self, to: u32) {
        #[cfg(feature = "diagnostics")]
        if let Some(written) = self.written.get(to as usize) {
            written.store(crate::host::coarse_ms() as u32, std::sync::atomic::Ordering::Relaxed);
        }
        let _ = to;
    }

    /// As [`HostHeap::copy_to`], from the slot `from`, which the card does not
    /// see.
    fn copy_from(&self, to: u32, from: D3D12_CPU_DESCRIPTOR_HANDLE) {
        self.note_written(to);
        let Some(host) = host() else { return };
        // SAFETY: a slot of our heap, and one of this thread's heap.
        unsafe { host.device.CopyDescriptorsSimple(1, self.cpu(to), from, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
    }

    /// Enters the bytes the buffer view in dynamic slot `index` spans (0: no
    /// buffer's, or a null view) in the table of view sizes
    /// (`victory_shader::emit::VIEW_SIZES`).
    ///
    /// A translated program reads the record count of a raw buffer there,
    /// whether it picks the view by an index or through a table, and a table
    /// is made in dynamic slots for most draws. Only the title's slots were
    /// entered ([`write_view_address`]), so every buffer read through such a
    /// table had a size of 0. The title's ped skinning
    /// (`CS_PedStandardSkinning_11`) asks that of its blendshape buffer to
    /// know whether there is one, and skinned every head from its rest shape:
    /// no face's skin moved, mouths least of all, while brows, lashes and
    /// eyes, which other programs draw, did (capture-1 of 2026-11-28: with
    /// the size asked of the view, the same frame's face follows its
    /// controls). `VICTORY_TABLE_SIZES=0`: not entered, as before.
    fn size_is(&self, index: u32, size: u32) {
        let Some(at) = index.checked_sub(self.count) else { return };
        let (Some(entered), Some((_, _, data))) = (self.sizes.get(at as usize), &self.strides) else {
            return;
        };
        if index >= victory_shader::emit::SLOT_STRIDES_COUNT
            || !table_sizes()
            || entered.load(std::sync::atomic::Ordering::Relaxed) == size
        {
            return;
        }
        entered.store(size, std::sync::atomic::Ordering::Relaxed);
        let sizes = (*data + victory_shader::emit::VIEW_SIZES as usize) as *mut u32;
        // SAFETY: inside the mapping (`SLOT_STRIDES_BYTES`); the slot is the
        // caller's until its list is reset, and no list the card still runs
        // reads it.
        unsafe { sizes.add(index as usize).write_volatile(size) };
    }

    /// Makes slot `index` read nothing: a null view, or a plain sampler.
    pub(crate) fn make_null(&self, index: u32) {
        if self.sampler {
            self.null_sampler(index);
        } else {
            if let Some(from) = null_made(0) {
                self.copy_from(index, from);
            } else {
                null_view_made(self.at(index));
                self.put(index);
            }
            self.size_is(index, 0);
        }
        self.clear_twin(index);
        self.keep(index, None);
    }

    /// Whether slot `index` has a raw twin ([`HostHeap::twin`]), asked
    /// without making anything.
    pub(crate) fn has_twin(&self, index: u32) -> bool {
        index < self.twins.len() as u32
    }

    /// Renderer port 5 (`crate::port_cbv::tables_on`): whether title slot
    /// `index`, once [`HostHeap::mirror`] has seen the record at `handle`,
    /// shows `buffer`: it is not made from that record yet (the mirror makes
    /// it now, from the copy found now), or it was and holds `buffer`. A slot
    /// made from the same record earlier keeps the copy found then (the mirror
    /// does nothing for a record it made already): title memory let go and
    /// opened again in place, or a host copy then and in place now, is not
    /// the buffer a table kept in place must show.
    pub(crate) fn shows_or_unmade(&self, index: u32, handle: u64, buffer: &ID3D12Resource) -> bool {
        let key = record_key(handle);
        if key == 0 || self.made.get(index) != Some(key) {
            return true;
        }
        self.kept
            .get(index as usize)
            .is_some_and(|p| p.load(std::sync::atomic::Ordering::Acquire) == windows::core::Interface::as_raw(buffer))
    }

    /// Where the raw twin of slot `index` is made.
    fn twin(&self, index: u32) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
        (index < self.twins.len() as u32).then(|| staged(self.sampler, 1).unwrap_or_else(|| self.cpu(self.raw + index)))
    }

    /// The raw twin of slot `index` was made by this thread ([`make_twinned`]),
    /// or is a null view if it was not.
    fn twin_made(&self, index: u32, made: bool) {
        if !made {
            return self.clear_twin(index);
        }
        if let Some(shown) = self.twins.get(index as usize) {
            self.put_twin(index);
            shown.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// The raw twin of slot `index` is a null view again.
    fn clear_twin(&self, index: u32) {
        if let Some(made) = self.twins.get(index as usize)
            && made.load(std::sync::atomic::Ordering::Relaxed)
            && made.swap(false, std::sync::atomic::Ordering::Relaxed)
        {
            if let Some(from) = null_made(1) {
                self.copy_from(self.raw + index, from);
            } else {
                null_buffer_view_made(self.at(self.raw + index));
                self.put(self.raw + index);
            }
        }
    }

    /// Slot `index` now views `resource` (or nothing of the host's).
    fn keep(&self, index: u32, resource: Option<ID3D12Resource>) {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        use windows::core::Interface;
        let Some(slot) = self.kept.get(index as usize) else {
            return;
        };
        // The same again: nothing to retire.
        let raw = resource.as_ref().map_or(std::ptr::null_mut(), Interface::as_raw);
        if slot.load(Acquire) == raw {
            return;
        }
        let old = slot.swap(resource.map_or(std::ptr::null_mut(), Interface::into_raw), AcqRel);
        // A running submission may still read the old resource through
        // this slot.
        if !old.is_null() {
            // SAFETY: the slot owned this reference.
            crate::host::retire_resource(unsafe { ID3D12Resource::from_raw(old) });
        }
    }

    /// [`HostHeap::keep`] of a resource the caller holds: a new reference
    /// to it is taken only if the slot held another. (Taking one and letting
    /// it go again touched the resource's count from every translating
    /// thread at once.)
    fn keep_ref(&self, index: u32, resource: Option<&ID3D12Resource>) {
        use windows::core::Interface;
        let Some(slot) = self.kept.get(index as usize) else {
            return;
        };
        if slot.load(std::sync::atomic::Ordering::Acquire) == resource.map_or(std::ptr::null_mut(), Interface::as_raw) {
            return;
        }
        self.keep(index, resource.cloned());
    }

    /// What slot `index` views.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    fn kept_in(&self, index: u32) -> Option<ID3D12Resource> {
        use windows::core::Interface;
        let raw = self.kept.get(index as usize)?.load(std::sync::atomic::Ordering::Acquire);
        // SAFETY: a reference the slot held when read; one it let go since
        // is retired, alive until the submissions running then have finished
        // (`crate::host::retire_resource`), so another may be taken now.
        unsafe { ID3D12Resource::from_raw_borrowed(&raw) }.cloned()
    }

    /// Whether slot `index` holds a resource.
    fn keeps(&self, index: u32) -> bool {
        self.kept.get(index as usize).is_some_and(|p| !p.load(std::sync::atomic::Ordering::Acquire).is_null())
    }

    /// Makes slot `index` (a dynamic one) a raw buffer view of `len` bytes
    /// of `buffer` from byte `offset` (a multiple of 16): a root SRV with a
    /// size, whose reads past it return zeros instead of reaching whatever
    /// the host placed after the buffer.
    pub(crate) fn raw_at(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64) {
        let Some(host) = host() else { return };
        let elements = (len / 4).clamp(1, u64::from(u32::MAX)) as u32;
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: offset / 4,
                    NumElements: elements,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        // SAFETY: a slot of our heap and a live buffer covering the range.
        unsafe {
            host.device
                .CreateShaderResourceView(buffer, Some(&desc), self.at(index))
        };
        self.put(index);
        // (Bound by its handle, not read by index.)
        self.clear_twin(index);
        self.keep(index, Some(buffer.clone()));
    }

    /// Makes slot `index` (a dynamic one) a raw buffer view that reads
    /// zeros.
    pub(crate) fn null_raw_at(&self, index: u32) {
        null_buffer_view(self.at(index));
        self.put(index);
        self.clear_twin(index);
        self.keep(index, None);
    }

    /// Makes slot `index` (a dynamic one) a raw unordered access view of
    /// `len` bytes of `buffer` from byte `offset` (a multiple of 16): a
    /// root UAV with a size, whose accesses past it do nothing instead of
    /// reaching whatever the host placed after the buffer.
    pub(crate) fn raw_uav_at(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64) {
        let Some(host) = host() else { return };
        let elements = (len / 4).clamp(1, u64::from(u32::MAX)) as u32;
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    FirstElement: offset / 4,
                    NumElements: elements,
                    StructureByteStride: 0,
                    CounterOffsetInBytes: 0,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                },
            },
        };
        // SAFETY: a slot of our heap and a live buffer covering the range.
        unsafe {
            host.device.CreateUnorderedAccessView(
                buffer,
                None::<&ID3D12Resource>,
                Some(&desc),
                self.at(index),
            )
        };
        self.put(index);
        self.clear_twin(index);
        self.keep(index, Some(buffer.clone()));
    }

    /// Makes slot `index` (a dynamic one) a raw unordered access view of
    /// nothing: reads give zeros, writes are dropped.
    pub(crate) fn null_raw_uav_at(&self, index: u32) {
        let Some(host) = host() else { return };
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    NumElements: 1,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                    ..Default::default()
                },
            },
        };
        // SAFETY: a slot of our heap; a null resource is allowed with a desc.
        unsafe {
            host.device.CreateUnorderedAccessView(
                None::<&ID3D12Resource>,
                None::<&ID3D12Resource>,
                Some(&desc),
                self.at(index),
            )
        };
        self.put(index);
        self.clear_twin(index);
        self.keep(index, None);
    }

    /// The shader-visible handle of slot `index`.
    #[inline]
    pub(crate) fn gpu_handle(&self, index: u32) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: self.gpu_start + u64::from(index) * u64::from(self.step),
        }
    }

    /// Makes slot `index` (a dynamic one) a constant buffer view of host
    /// memory, `size` bytes at `gpu` of `buffer`, which the slot holds.
    ///
    /// The list holds it too, until it is reset; the slot shows it until it
    /// is made again, and a shader that picks the slot by an index it
    /// computes from wrong data reads it through there. The list's scratch
    /// chunks go back to the pool and are freed past its limit: session n02
    /// lost the device to a page fault in the memory of three freed ones.
    /// `VICTORY_SLOT_HOLDS=0`: only the list holds it, as before.
    pub(crate) fn constant_at(&self, index: u32, buffer: &ID3D12Resource, gpu: u64, size: u32, held: Option<&mut Held>) {
        static HOLDS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let holds = *HOLDS.get_or_init(|| std::env::var_os("VICTORY_SLOT_HOLDS").is_none_or(|v| v != "0"));
        let Some(host) = host() else { return };
        let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
            BufferLocation: gpu,
            SizeInBytes: constant_bytes(size),
        };
        let dst = self.cpu(index);
        // SAFETY: valid CPU handle of our shader-visible heap; the memory is
        // the caller's. Writing directly skips staging + `CopyDescriptorsSimple`.
        unsafe {
            host.device.CreateConstantBufferView(Some(&desc), dst);
        }
        self.note_written(index);
        self.size_is(index, desc.SizeInBytes);
        // A program that reads it as raw bytes reads its twin.
        let has_twin = desc.SizeInBytes > 0 && index < self.twins.len() as u32;
        if has_twin {
            let dst_twin = self.cpu(self.raw + index);
            // SAFETY: a live buffer that holds the range.
            let first = (gpu - unsafe { buffer.GetGPUVirtualAddress() }) / 4;
            let raw = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV {
                        FirstElement: first,
                        NumElements: desc.SizeInBytes / 4,
                        StructureByteStride: 0,
                        Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                    },
                },
            };
            // SAFETY: as above, and a valid slot of our raw twin heap.
            unsafe { host.device.CreateShaderResourceView(buffer, Some(&raw), dst_twin) };
            self.note_written(self.raw + index);
            self.twins[index as usize].store(true, std::sync::atomic::Ordering::Relaxed);
        } else {
            self.clear_twin(index);
        }
        // After the descriptor: what it showed is let go when nothing shows
        // it any more.
        // (A list that holds what its tables show holds its scratch buffer
        // once, instead of a reference and a retirement per slot: the
        // slot is made null before it is given back.)
        match held {
            Some(held) if null_released() => hold(held, Some(buffer)),
            _ => self.keep(index, holds.then(|| buffer.clone())),
        }
    }

    /// Renderer port 5 (`crate::port_cbv`): makes slot `index` (a dynamic
    /// one) show the constant buffer of `size` bytes at `gpu` of `buffer`
    /// (title memory in place) with nothing copied: its raw twin a raw view
    /// of those bytes, which translated shaders read; the slot itself a
    /// constant buffer view of them where that can be (on 256 bytes), else a
    /// null one. Whether the twin was made (`false`: the caller copies the
    /// bytes as before).
    pub(crate) fn constant_raw_at(&self, index: u32, buffer: &ID3D12Resource, gpu: u64, size: u32) -> bool {
        let Some(host) = host() else { return false };
        let Some(twin) = self.twin(index) else { return false };
        // SAFETY: a live buffer.
        let (base, width) = unsafe { (buffer.GetGPUVirtualAddress(), buffer.GetDesc().Width) };
        let Some(offset) = gpu.checked_sub(base).filter(|&o| o < width && crate::port_cbv::raw_ok(o)) else {
            return false;
        };
        let bytes = u64::from(constant_bytes(size)).min(width - offset) & !3;
        if bytes == 0 {
            return false;
        }
        let raw = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: offset / 4,
                    NumElements: (bytes / 4) as u32,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        let cbv = D3D12_CONSTANT_BUFFER_VIEW_DESC {
            BufferLocation: if gpu.is_multiple_of(256) { gpu } else { 0 },
            SizeInBytes: if gpu.is_multiple_of(256) { constant_bytes(size).min(((width - offset) & !255) as u32) } else { 0 },
        };
        let cbv = if cbv.SizeInBytes == 0 { D3D12_CONSTANT_BUFFER_VIEW_DESC::default() } else { cbv };
        // SAFETY: slots of our heaps; the ranges lie in the live buffer (a
        // zero location makes a null constant buffer view).
        unsafe {
            host.device.CreateConstantBufferView(Some(&cbv), self.at(index));
            self.put(index);
            host.device.CreateShaderResourceView(buffer, Some(&raw), twin);
        }
        self.twin_made(index, true);
        self.size_is(index, bytes as u32);
        self.keep(index, Some(buffer.clone()));
        true
    }

    /// Where a descriptor for slot `index` is made, then [`HostHeap::put`]:
    /// a slot of this thread's in a heap the card does not see
    /// ([`staged`]), or the slot itself.
    fn at(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        staged(self.sampler, 0).unwrap_or_else(|| self.cpu(index))
    }

    /// The descriptor this thread made last ([`HostHeap::at`]) goes to slot
    /// `index`.
    fn put(&self, index: u32) {
        self.copy_to(index, 0);
    }

    /// The raw twin this thread made last goes to that of slot `index`.
    fn put_twin(&self, index: u32) {
        if self.twin(index).is_some() {
            self.copy_to(self.raw + index, 1);
        }
    }

    fn copy_to(&self, to: u32, which: u32) {
        #[cfg(feature = "diagnostics")]
        if let Some(written) = self.written.get(to as usize) {
            written.store(crate::host::coarse_ms() as u32, std::sync::atomic::Ordering::Relaxed);
        }
        let (Some(from), Some(host)) = (staged(self.sampler, which), host()) else {
            return; // made in place
        };
        let kind = if self.sampler {
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
        } else {
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        };
        // SAFETY: a slot of our heap, and one of this thread's heap slots.
        unsafe { host.device.CopyDescriptorsSimple(1, self.cpu(to), from, kind) };
    }

    fn cpu(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.cpu + index as usize * self.step as usize,
        }
    }

    /// The records last seen of the title's heap, `step` bytes each, held for
    /// threads that compare what they read of its changed pages beside one
    /// another ([`Copied::changes`]; `super::sync_heaps`: the title copies
    /// records into its heap as bytes).
    ///
    /// The page says only that something on it was written, and `mirror`
    /// by itself would take every buffer or placed-texture record on it for
    /// newly written each time (it leaves such a slot unmade until a draw
    /// or a pass uses it): the texture queue's entry for the slot would
    /// start again, and the buffer pass would look at 2,048 slots for one
    /// that changed.
    pub(crate) fn copied_begin(&self, step: usize) -> Copied<'_> {
        let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        if copied.is_empty() {
            // Nothing there: a slot never looked at that holds nothing is
            // as it was.
            copied.resize(self.count as usize * step, 0);
        }
        let (at, len) = (copied.as_mut_ptr(), copied.len());
        Copied { at, len, step, _held: copied }
    }

    /// Whether new records of draws' tables are left to the draws
    /// (`VICTORY_HEAP_SYNC=all`: every new record is mirrored at once, as
    /// it first was).
    ///
    /// The title builds each draw's tables in its heap by copying records
    /// there as bytes: 60,000 to 210,000 a frame in its world (session
    /// play-1125-0127), 0.9 microseconds each on the submitting thread and
    /// 1.4 more in the buffer pass they were all handed to, 120 to 600 ms
    /// of every frame, and the draws make what they read of them anyway.
    pub(crate) fn copied_waits(&self) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SYNC").is_none_or(|v| v != "all"))
    }

    /// Whether a draw read title slot `index` through a table within the
    /// last few frames before `frame` ([`HostHeap::tabled`]): what it holds
    /// is such a draw's to make.
    pub(crate) fn copied_tabled(&self, index: u32, frame: u64) -> bool {
        if !self.copied_waits() {
            return false;
        }
        let stamp = self.tabled_stamp(index) & !TABLED_READ;
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        stamp != 0 && now.wrapping_sub(stamp) & !TABLED_READ <= COPIED_FRAMES
    }

    /// New records the title copied into slots `slots` in `frame` wait for
    /// the draw that may read them through a table.
    pub(crate) fn copied_wait(&self, frame: u64, slots: Vec<u32>) {
        self.waiting.lock().unwrap_or_else(|e| e.into_inner()).push_back((frame, slots));
    }

    /// The slots that have waited long enough at `frame`
    /// ([`HostHeap::copied_wait`]), each once.
    pub(crate) fn copied_before(&self, frame: u64) -> Vec<u32> {
        let mut waiting = self.waiting.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::new();
        while waiting.front().is_some_and(|(written, _)| written + COPIED_GRACE <= frame) {
            out.extend(waiting.pop_front().into_iter().flat_map(|(_, slots)| slots));
        }
        drop(waiting);
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Makes host slot `index` from the record the title has at `handle`
    /// if it changed since, and returns the view recorded there. Buffer
    /// views are made only for draws (`for_draw`), which also copy their
    /// data: a host copy of a buffer is made on first use.
    pub(crate) fn mirror(&self, index: u32, handle: u64, for_draw: bool) -> Option<View> {
        self.mirror_inner(index, handle, for_draw, true, false)
    }

    /// [`HostHeap::mirror`] for a draw-table read in `frame`, lending `&View`
    /// to `f` directly on `MirrorCache` hits so hot direct-table buffer slots
    /// skip cloning the 128-byte `View` enum (~53k slots/frame) and avoid the
    /// insert-then-remove double lock on `TextureQueue`.
    pub(crate) fn mirror_for_table_with(&self, index: u32, handle: u64, _frame: u64, f: impl FnOnce(&View)) {
        if index >= self.count {
            let _ = self.mirror_inner(index, handle, true, true, true);
            return;
        }
        // SAFETY: the handle is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        let key = u64::from(generation) << 32 | u64::from(i);
        let mut f = Some(f);
        if tag == VIEW_TAG
            && !self.sampler
            && mirror_cache_on()
            && !(quick_mirror()
                && self.quick.get(index as usize).is_some_and(|k| k.load(std::sync::atomic::Ordering::Acquire) == key))
            && self.mirror_cached_buffer_hit_with(index, key, i, generation, true, true, &mut f)
        {
            return;
        }
        if let Some(view) = self.mirror_inner(index, handle, true, true, true)
            && let Some(f) = f
        {
            f(&view);
        }
    }

    /// Fast commit of a validated 256-byte-aligned in-place CBV straight from
    /// `draw::State::constants_direct`: writes `CreateConstantBufferView`
    /// directly to the host slot (and its raw twin) without a second `view_at`,
    /// second `shadow::find_with`, or staging copy.
    pub(crate) fn commit_direct_cbv(
        &self,
        index: u32,
        handle: u64,
        address: u64,
        size: u32,
        gpu: u64,
        buffer: &ID3D12Resource,
    ) {
        if self.sampler || index >= self.count {
            return;
        }
        let key = record_key(handle);
        if key == 0 {
            return;
        }
        if quick_mirror()
            && self.quick.get(index as usize).is_some_and(|k| k.load(std::sync::atomic::Ordering::Acquire) == key)
        {
            return;
        }
        let Some(host) = host() else { return };
        let _held = self.made.lock(index);
        if self.made.get(index).unwrap_or(0) == key {
            return;
        }
        let meta = BufferMeta {
            stride: None,
            kind: 0,
            address,
            size,
            stamp_range: (address, u64::from(size)),
        };
        self.note_buffer_meta(index, meta, true, true, true, false);
        self.quick_is(index, 0);
        self.made.set(index, key);
        let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
            BufferLocation: gpu,
            SizeInBytes: constant_bytes(size),
        };
        let dst = self.cpu(index);
        let dst_twin = (index < self.twins.len() as u32).then(|| self.cpu(self.raw + index));
        // SAFETY: valid CPU descriptor handles of our shader-visible heap;
        // `gpu..gpu+SizeInBytes` lies in `buffer`.
        unsafe {
            host.device.CreateConstantBufferView(Some(&desc), dst);
            if let Some(twin) = dst_twin {
                host.device.CreateConstantBufferView(Some(&desc), twin);
            }
        }
        if keep_lent() {
            self.keep_ref(index, Some(buffer));
        } else {
            self.keep(index, Some(buffer.clone()));
        }
        self.note_written(index);
        if dst_twin.is_some() {
            self.note_written(self.raw + index);
            if let Some(shown) = self.twins.get(index as usize) {
                shown.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        }
        self.quick_is(index, key);
    }

    /// Fast commit of a validated port-5 in-place CBV straight from
    /// `draw::State::constants_in_place`: writes the CBV (when 256B-aligned)
    /// and its raw SRV twin directly into the shader-visible heap using cached
    /// `(gpu, offset, width)` from `Shadow` â€” zero `GetGPUVirtualAddress` /
    /// `GetDesc` COM calls, zero staging `CopyDescriptorsSimple`, and zero
    /// second `view_at` / `shadow::find_with` / `mirror_inner` round-trip.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn commit_in_place_cbv(
        &self,
        index: u32,
        handle: u64,
        address: u64,
        size: u32,
        gpu: u64,
        offset: u64,
        width: u64,
        buffer: &ID3D12Resource,
    ) {
        if self.sampler || index >= self.count || index >= self.twins.len() as u32 {
            return;
        }
        let key = record_key(handle);
        if key == 0 {
            return;
        }
        if quick_mirror()
            && self.quick.get(index as usize).is_some_and(|k| k.load(std::sync::atomic::Ordering::Acquire) == key)
        {
            return;
        }
        let Some(host) = host() else { return };
        let Some(room) = width.checked_sub(offset).filter(|&r| r >= 4 && crate::port_cbv::raw_ok(offset)) else {
            return;
        };
        let _held = self.made.lock(index);
        if self.made.get(index).unwrap_or(0) == key {
            return;
        }
        let meta = BufferMeta {
            stride: None,
            kind: 0,
            address,
            size,
            stamp_range: (address, u64::from(size)),
        };
        self.note_buffer_meta(index, meta, true, true, true, false);
        self.quick_is(index, 0);
        self.made.set(index, key);
        let bytes = u64::from(constant_bytes(size)).min(room) & !3;
        let dst_twin = self.cpu(self.raw + index);
        // SAFETY: valid CPU descriptor handle of our shader-visible heap;
        // `offset..offset+bytes` lies in `buffer`. Under `VICTORY_PORT_CBV=1`
        // (`port_cbv::tables_on`), shaders read tabled CBVs strictly through
        // the raw SRV twin, so the main CBV slot needs no COM write.
        unsafe {
            if bytes == 0 {
                null_buffer_view(dst_twin);
            } else {
                let raw = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_SRV {
                            FirstElement: offset / 4,
                            NumElements: (bytes / 4) as u32,
                            StructureByteStride: 0,
                            Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                        },
                    },
                };
                host.device.CreateShaderResourceView(buffer, Some(&raw), dst_twin);
            }
        }
        let _ = gpu;
        crate::port_cbv::twinned();
        if keep_lent() {
            self.keep_ref(index, Some(buffer));
        } else {
            self.keep(index, Some(buffer.clone()));
        }
        self.note_written(self.raw + index);
        if let Some(shown) = self.twins.get(index as usize) {
            shown.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        self.quick_is(index, key);
    }

    /// [`HostHeap::mirror`] from the heap buffer pass itself (`for_draw = true`,
    /// without re-marking `self.changed` since the pass immediately records the
    /// slot's new range in the same pass).
    pub(crate) fn mirror_for_pass(&self, index: u32, handle: u64) -> Option<View> {
        self.mirror_inner(index, handle, true, false, false)
    }

    fn mirror_inner(&self, index: u32, handle: u64, for_draw: bool, note_change: bool, tabled_read: bool) -> Option<View> {
        if index >= self.count {
            // Diagnostic (NVIDIA heap cap): the highest title slot past the
            // host heap seen so far.
            static HIGHEST: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if HIGHEST.fetch_max(index, std::sync::atomic::Ordering::Relaxed) < index {
                tracing::warn!(
                    index,
                    count = self.count,
                    for_draw,
                    "title slot past the host heap"
                );
            }
            return None;
        }
        // SAFETY: the handle is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        // Generations start at 1, so a made slot's key is never 0.
        let key = u64::from(generation) << 32 | u64::from(i);
        // Made from this record, and nothing has changed it: most of the
        // asks, from five recording threads, behind one lock while another
        // held it to make a descriptor (15 % of a recording thread's time in
        // the opening, profile cpu-1).
        if tag == VIEW_TAG
            && quick_mirror()
            && self.quick.get(index as usize).is_some_and(|k| k.load(std::sync::atomic::Ordering::Acquire) == key)
            && let Some(view) = view_at(i, generation)
        {
            return Some(view);
        }
        if tag != VIEW_TAG && !for_draw && self.made.get(index) == Some(0) {
            return None;
        }
        // Fast path for `for_draw` buffer views already cached in this thread's
        // `MirrorCache`: checks `MIRROR_CACHE` + lock-free `record_live` BEFORE
        // calling `view_at(i, generation)` (avoiding `VIEWS` lookup on ~55k
        // hits/frame), then takes `self.made.lock(index)` only for the final
        // copy + metadata commit.
        if tag == VIEW_TAG
            && for_draw
            && !self.sampler
            && mirror_cache_on()
            && let Some(view) = self.mirror_cached_buffer_hit(index, key, i, generation, note_change, tabled_read)
        {
            return Some(view);
        }
        // Look up the view record outside `self.made.lock(index)` so readers do
        // not serialize on the slot mutex during `VIEWS` lookups or TLS cache
        // preparation.
        let view = (tag == VIEW_TAG).then(|| view_at(i, generation)).flatten();
        if let Some(view) = view {
            if for_draw
                && !self.sampler
                && mirror_cache_on()
                && self.mirror_cached_buffer_fill(index, key, &view, note_change, tabled_read)
            {
                return Some(view);
            }
            // Pre-evaluate `begun_before(&view)` OUTSIDE `self.made.lock(index)`
            // so host texture creation / residency waits (1-4 ms) do not hold
            // the sharded slot mutex and stall concurrent translating threads.
            let pre_begun = if for_draw
                && !self.sampler
                && show_new_later()
                && is_texture_view(&view)
                && self.made.get(index) != Some(key)
            {
                Some(begun_before(&view))
            } else {
                None
            };
            return self.mirror_inner_locked(index, handle, key, for_draw, note_change, tabled_read, Some(view), pre_begun);
        }
        self.mirror_inner_locked(index, handle, key, for_draw, note_change, tabled_read, None, None)
    }

    /// Commits a prepared [`MirrorCache`] entry into slot `index` under
    /// `self.made.lock(index)`.
    #[allow(clippy::too_many_arguments)]
    fn commit_cached_buffer(
        &self,
        index: u32,
        key: u64,
        twinned: bool,
        meta: BufferMeta,
        kept: &Kept,
        src: D3D12_CPU_DESCRIPTOR_HANDLE,
        src_twin: D3D12_CPU_DESCRIPTOR_HANDLE,
        note_change: bool,
        tabled_read: bool,
        hit: bool,
    ) {
        let Some(host) = host() else { return };
        let dst = self.cpu(index);
        let dst_twin = (index < self.twins.len() as u32).then(|| self.cpu(self.raw + index));
        let _held = self.made.lock(index);
        if self.made.get(index).unwrap_or(0) == key {
            return;
        }
        self.note_buffer_meta(index, meta, true, note_change, tabled_read, true);
        self.quick_is(index, 0);
        self.made.set(index, key);
        // SAFETY: a slot of a heap the card does not see, and one of ours.
        unsafe {
            if twinned && let Some(dst_twin) = dst_twin {
                let dsts = [dst, dst_twin];
                let srcs = [src, src_twin];
                host.device.CopyDescriptors(
                    2,
                    dsts.as_ptr(),
                    None,
                    2,
                    srcs.as_ptr(),
                    None,
                    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                );
            } else {
                host.device
                    .CopyDescriptorsSimple(1, dst, src, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            }
        }
        if hit {
            bump(&MIRROR_HITS, 4);
        }
        if keep_lent() {
            self.keep_ref(index, kept.as_ref());
        } else {
            self.keep(index, kept.clone());
        }
        #[cfg(feature = "diagnostics")]
        if !self.written.is_empty() {
            let now = crate::host::coarse_ms() as u32;
            if let Some(written) = self.written.get(index as usize) {
                written.store(now, std::sync::atomic::Ordering::Relaxed);
            }
            if twinned
                && let Some(written) = self.written.get((self.raw + index) as usize)
            {
                written.store(now, std::sync::atomic::Ordering::Relaxed);
            }
        }
        if twinned {
            if let Some(shown) = self.twins.get(index as usize) {
                shown.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        } else {
            self.clear_twin(index);
        }
        self.quick_is(index, key);
    }

    /// Zero-`view_at` fast path for `for_draw` buffer views already present in
    /// this thread's [`MirrorCache`].
    fn mirror_cached_buffer_hit(
        &self,
        index: u32,
        key: u64,
        i: u32,
        generation: u32,
        note_change: bool,
        tabled_read: bool,
    ) -> Option<View> {
        let mut out = None;
        self.mirror_cached_buffer_hit_with(
            index,
            key,
            i,
            generation,
            note_change,
            tabled_read,
            &mut Some(|v: &View| out = Some(v.clone())),
        );
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn mirror_cached_buffer_hit_with<F: FnOnce(&View)>(
        &self,
        index: u32,
        key: u64,
        i: u32,
        generation: u32,
        note_change: bool,
        tabled_read: bool,
        f: &mut Option<F>,
    ) -> bool {
        let round = MIRROR_ROUND.load(std::sync::atomic::Ordering::Relaxed);
        MIRROR_CACHE.with(|cache| {
            {
                let c = cache.borrow();
                let Some(c) = c.as_ref() else {
                    return false;
                };
                if c.round == round {
                    let Some((place, twinned, made_at, kept, meta, view)) = c.made.get(&key) else {
                        return false;
                    };
                    if !super::record_live(i, generation) {
                        return false;
                    }
                    if crate::shadow::copies_stamp(meta.stamp_range.0, meta.stamp_range.1.max(1)) != Some(*made_at) {
                        return false;
                    }
                    self.commit_cached_buffer(
                        index,
                        key,
                        *twinned,
                        *meta,
                        kept,
                        c.slot(*place),
                        c.slot(*place + 1),
                        note_change,
                        tabled_read,
                        true,
                    );
                    if let Some(f) = f.take() {
                        f(view);
                    }
                    return true;
                }
            }
            let mut c = cache.borrow_mut();
            if let Some(c) = c.as_mut()
                && c.round != round
            {
                c.round = round;
                c.begun = crate::frame::current();
                c.begin_anew();
            }
            false
        })
    }

    /// Miss/refill path for `for_draw` buffer views backed by this thread's
    /// [`MirrorCache`]: runs `make_twinned` and `BufferMeta` parsing completely
    /// outside `self.made.lock(index)`.
    fn mirror_cached_buffer_fill(&self, index: u32, key: u64, view: &View, note_change: bool, tabled_read: bool) -> bool {
        if matches!(
            view,
            View::Constant(..) | View::Sampler(_) | View::ConsoleSampler(_)
        ) || matches!(view, View::Placed(_, r, _) if r[0] != 1)
        {
            return false;
        }
        let Some((address, len)) = mirror_cache_range(view) else {
            return false;
        };
        let Some(stamp) = crate::shadow::copies_stamp(address, len.max(1)) else {
            return false;
        };
        MIRROR_CACHE.with(|cache| {
            let mut cache = cache.borrow_mut();
            if cache.is_none() {
                *cache = MirrorCache::new();
            }
            let Some(cache) = cache.as_mut() else {
                return false;
            };
            let round = MIRROR_ROUND.load(std::sync::atomic::Ordering::Relaxed);
            if cache.round != round {
                cache.round = round;
                cache.begun = crate::frame::current();
                cache.begin_anew();
            }
            let frame = crate::frame::current();
            if 2 * cache.made.len() as u32 + 2 > MirrorCache::SLOTS || frame >= cache.begun + MirrorCache::FRAMES {
                cache.begun = frame;
                cache.begin_anew();
            }
            let place = cache.made.get(&key).map_or(2 * cache.made.len() as u32, |e| e.0);
            let Some(kept) = with_own_twin(cache.slot(place + 1), || {
                make_twinned(view, cache.slot(place), Some(cache.slot(place + 1)))
            }) else {
                return false;
            };
            let twinned = twinned(view);
            let meta = BufferMeta::from_view(view, (address, len));
            let src = cache.slot(place);
            let src_twin = cache.slot(place + 1);
            let entry = cache
                .made
                .entry(key)
                .insert_entry((place, twinned, stamp, kept, meta, view.clone()))
                .into_mut();
            self.commit_cached_buffer(
                index,
                key,
                twinned,
                entry.4,
                &entry.3,
                src,
                src_twin,
                note_change,
                tabled_read,
                false,
            );
            true
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn mirror_inner_locked(
        &self,
        index: u32,
        handle: u64,
        key: u64,
        for_draw: bool,
        note_change: bool,
        tabled_read: bool,
        view: Option<View>,
        pre_begun: Option<Option<u64>>,
    ) -> Option<View> {
        let held = self.made.lock(index);
        let shown = self.made.get(index).unwrap_or(0);
        let Some(view) = view else {
            // Not a view of ours (never written, or of a resource the
            // title released): nothing to read.
            if shown != 0 {
                self.quick_is(index, 0);
                self.made.set(index, 0);
                self.make_null(index);
                let _ = self.note_buffer_with(index, None, false, note_change, false);
            } else if for_draw {
                // Left for later and stale since: out of the sets and the stride table.
                let _ = self.note_buffer_with(index, None, false, note_change, false);
            }
            return None;
        };
        if shown != key {
            // Views of other textures in the memory this one describes
            // are stale: their host slots read nothing from here on, and
            // let go of the host copies they held.
            // (When this slot's lock is let go: a lock at a time.)
            let stale = self.note_buffer_with(index, Some(&view), for_draw, note_change, tabled_read);
            // A view of a texture object that has no host copy yet waits
            // for it, as buffer views wait for a draw: the slot is made
            // when the texture is first used (`super::make_waiting`), or
            // here when a draw reads the slot through a table.
            let waiting = if for_draw { None } else { view.waiting_texture() };
            if let Some(texture) = waiting {
                super::wait_for(texture, handle, matches!(view, View::Unordered(..)));
            }
            let waits = !for_draw && (view.is_buffer() || waiting.is_some());
            let known = if waits { self.known_now(index, &view) } else { None };
            // A buffer view written into a slot that a draw of this frame
            // has read through the title's table: the draws that read it
            // may all be translated, with none to come that would make
            // it. Made now (`crate::tablewrite`).
            let at_once = waits && waiting.is_none() && self.table_read_now(index) && crate::tablewrite::on();
            let later = waits && known != Some(crate::resource::There::Yes) && !at_once;
            // Another view of the placed texture the slot shows already (a
            // title that streams a texture in writes its view again with
            // more mips each time some arrive): the slot goes on showing
            // the old view until a draw or the texture pass makes the new
            // one and uploads what it shows. Made null here, the texture
            // read as nothing for as long as it waited in the queue, every
            // time it got sharper.
            if later
                && keep_views()
                && let Some(old) = view_at(shown as u32, (shown >> 32) as u32)
            {
                let kin = kin(&old, &view);
                let another = kin == Kin::Same && known == Some(crate::resource::There::Changed) && holds_other(&view);
                if kin == Kin::Same && !another {
                    KEPT_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    drop(held);
                    self.unmake_stale(index, stale);
                    return Some(view);
                }
                // And of another texture that can stand for it
                // ([`keep_shown`]): black, then grey for a frame or two is
                // what popped.
                if is_texture_view(&old) && !another {
                    // A slot read through a descriptor table within the last few frames
                    // (e.g. HZB occlusion culling on R32_FLOAT slots 341409/341413)
                    // will be remade at `for_draw = true` before the next draw uses it;
                    // avoid overwriting its live GPU descriptor with NULL/neutral on a
                    // CPU store while in-flight GPU work may still sample it — ONLY when
                    // the incoming view has the exact same format & dimension so a
                    // recycled bindless slot never displays an unrelated BC4/BC5/BC7 or
                    // mismatched-dimension texture for 1 frame (rainbow/B&W mosaic flash).
                    let tabled_keep = is_texture_view(&view)
                        && self.tabled_within(index, crate::frame::current(), 4)
                        && view_shape(&old).is_some_and(|shape| view_shape(&view) == Some(shape))
                        && self
                            .kept
                            .get(index as usize)
                            .is_some_and(|p| !p.load(std::sync::atomic::Ordering::Acquire).is_null());
                    // The same texture moved: kept, room or not, while its
                    // copy stays as it is ([`keep_moved`]).
                    let kept = tabled_keep
                        || match kin {
                            Kin::Moved if keep_moved() => self.keep_safely(index, (shown, &old), (key, &view), handle),
                            Kin::Other => self.keep_other(index, (shown, &old), (key, &view), handle) || keeps_shown(kin),
                            _ => keeps_shown(kin),
                        };
                    rewritten(kin, kept);
                    if kept {
                        drop(held);
                        self.unmake_stale(index, stale);
                        return Some(view);
                    }
                }
            }
            // A texture made while lists sent before it may still run: those
            // read this slot by index, and must not find it ([`show_new_later`]).
            // The slot shows what it showed (or the neutral texture), and the
            // new view when they have all run.
            if !later
                && !self.sampler
                && show_new_later()
                && is_texture_view(&view)
                && let Some(after) = pre_begun.unwrap_or_else(|| begun_before(&view))
            {
                // Asked again (each draw that reads the slot, each pass)
                // while it waits: nothing more to do.
                let own = (std::ptr::from_ref(self) as usize, index, key);
                if !NEW_PENDING.lock().unwrap_or_else(|e| e.into_inner()).insert(own) {
                    drop(held);
                    self.unmake_stale(index, stale);
                    return Some(view);
                }
                let old = view_at(shown as u32, (shown >> 32) as u32);
                let kept = old.is_some_and(|old| {
                    let kin = kin(&old, &view);
                    keeps_shown(kin)
                        || kin == Kin::Moved
                            && keep_moved()
                            && is_texture_view(&old)
                            && self.keep_safely(index, (shown, &old), (key, &view), handle)
                        || kin == Kin::Other && is_texture_view(&old) && self.keep_other(index, (shown, &old), (key, &view), handle)
                });
                if shown == 0 || !kept {
                    #[cfg(feature = "diagnostics")]
                    note_before(index, shown, "neutral, new texture");
                    #[cfg(feature = "diagnostics")]
                    self.unshown(index, shown, Unshown::NewLater);
                    self.quick_is(index, 0);
                    self.made.set(index, 0);
                    let kept = neutral_for(&view, self.at(index));
                    self.put(index);
                    self.clear_twin(index);
                    self.neutral_given(index, kept.is_some(), texture_shown(shown), Gave::Lists);
                    #[cfg(feature = "diagnostics")]
                    swapped(index, shown, key, "lists");
                    self.keep(index, kept);
                }
                let late = Some(crate::frame::current());
                let flip = Flip { after, heap: std::ptr::from_ref(self) as usize, index, handle, key, late, asked: crate::host::now_ms() };
                FLIPS.lock().unwrap_or_else(|e| e.into_inner()).push(flip);
                NEW_LATER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                drop(held);
                self.unmake_stale(index, stale);
                return Some(view);
            }
            #[cfg(feature = "diagnostics")]
            if !self.sampler && is_texture_view(&view) {
                note_before(index, shown, if later { "null, waits" } else { "at once" });
            }
            #[cfg(feature = "diagnostics")]
            if later && !self.sampler && flap_texture(&view) {
                self.unshown(index, shown, Unshown::Waits);
                if flap_on() {
                    flap_next(std::ptr::from_ref(self) as usize, index, &view);
                }
            }
            self.quick_is(index, 0);
            self.made.set(index, if later { 0 } else { key });
            // (What the slot keeps, kept as soon as it is made: lent by this
            // thread's cache of made views where it can be, `keep_lent`.)
            let dst_twin = (index < self.twins.len() as u32).then(|| self.cpu(self.raw + index));
            // (A sampler's record in a heap of views is not made, and the
            // slot gets a null view below: [`sampler_in_views`].)
            let made_in = if later || (!self.sampler && sampler_in_views(&view, "a title slot mirrored")) {
                MadeIn::None
            } else if at_once {
                // (Not from this thread's cache of made views, which a
                // title thread would begin for a view a frame.)
                let twin = dst_twin.map(|twin| staged(self.sampler, 1).unwrap_or(twin));
                let mut keep = |kept: KeepIt<'_>| match kept {
                    KeepIt::Owned(kept) => self.keep(index, kept),
                    KeepIt::Lent(kept) => self.keep_ref(index, kept),
                };
                if make_twinned_keep(&view, self.at(index), twin, &mut keep) {
                    MadeIn::Staged
                } else {
                    MadeIn::None
                }
            } else {
                made_view_keep(key, &view, self.sampler, self.cpu(index), dst_twin, |kept| match kept {
                    KeepIt::Owned(kept) => self.keep(index, kept),
                    KeepIt::Lent(kept) => self.keep_ref(index, kept),
                })
            };
            let made = made_in != MadeIn::None;
            // ([`waits_gray`]: a texture slot left to wait, or whose texture
            // cannot be made, shows the gray stand-in rather than nothing;
            // [`shown_standin`]: so does one that showed a texture until now,
            // and goes from it to the stand-in and to its new one, not through
            // black.)
            let standin = !made
                && !self.sampler
                && is_texture_view(&view)
                && (waits_gray(&view)
                    || later
                        && shown_standin()
                        && shown != 0
                        && view_at(shown as u32, (shown >> 32) as u32).is_some_and(|old| is_texture_view(&old)));
            let mut stand = None;
            if !made && !self.sampler {
                if standin {
                    stand = neutral_for(&view, self.at(index));
                } else {
                    null_for(&view, self.at(index));
                }
            }
            match made_in {
                MadeIn::Direct { twinned } => {
                    #[cfg(feature = "diagnostics")]
                    {
                        let now = crate::host::coarse_ms() as u32;
                        if let Some(written) = self.written.get(index as usize) {
                            written.store(now, std::sync::atomic::Ordering::Relaxed);
                        }
                        if twinned
                            && let Some(written) = self.written.get((self.raw + index) as usize)
                        {
                            written.store(now, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                    if twinned {
                        if let Some(shown) = self.twins.get(index as usize) {
                            shown.store(true, std::sync::atomic::Ordering::Relaxed);
                        }
                    } else {
                        self.clear_twin(index);
                    }
                }
                MadeIn::Staged => {
                    self.put(index);
                    self.twin_made(index, twinned(&view));
                }
                MadeIn::None => {
                    if !self.sampler {
                        self.put(index);
                    }
                    self.clear_twin(index);
                }
            }
            if !made {
                if standin {
                    self.neutral_given(index, stand.is_some(), texture_shown(shown), Gave::Written);
                    // (A table's slot waits for the draw that reads it.)
                    if !for_draw && !self.tabled_lately(index, crate::frame::current()) {
                        let waiting = FRESH.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                        // Wake `victory-textures` proactively mid-frame once a small batch
                        // of bindless texture writes accumulates, rather than leaving slots
                        // on grey until the end of the next `sync_heaps` round.
                        if waiting >= 16 {
                            fresh_textures(super::view_heap_at);
                        }
                    }
                    #[cfg(feature = "diagnostics")]
                    swapped(index, shown, key, "written");
                }
                self.keep(index, stand);
            }
            self.quick_is(index, if later { 0 } else { key });
            drop(held);
            self.unmake_stale(index, stale);
            // What it views is brought up to date with the submissions
            // that follow.
            if at_once && made {
                crate::tablewrite::made(handle, key);
            }
        }
        Some(view)
    }

    /// Whether slot `index`, written with `view`, can show it now
    /// ([`show_known`]). Not a slot of a table draws read lately: the draw
    /// that reads it makes it.
    /// `None`: not asked.
    fn known_now(&self, index: u32, view: &View) -> Option<crate::resource::There> {
        let View::Placed(false, resource, desc) = view else {
            return None;
        };
        let address = placed_address(desc);
        if resource[0] == 1 || address == 0 || self.sampler || !show_known() || self.tabled_lately(index, crate::frame::current()) {
            return None;
        }
        let found = crate::resource::there_now(address, resource, crate::resource::first_mip(desc));
        SHOWN_KNOWN[found as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        if found == crate::resource::There::NoCopy {
            crate::resource::no_copy_why(address, resource, crate::resource::first_mip(desc));
        }
        Some(found)
    }

    /// Whether slot `index` is made from the record `words` and stays so, as
    /// [`HostHeap::mirror`] finds first (when it then does nothing but give
    /// the view): without looking the view up.
    pub(crate) fn made_from(&self, index: u32, [tag, i, generation]: [u32; 3]) -> bool {
        let key = u64::from(generation) << 32 | u64::from(i);
        tag == VIEW_TAG
            && quick_mirror()
            && index < self.count
            && self.quick.get(index as usize).is_some_and(|k| k.load(std::sync::atomic::Ordering::Acquire) == key)
            && super::record_live(i, generation)
    }

    /// Whether slot `index` was made from no record: what [`HostHeap::mirror`]
    /// would find before it did nothing for one that holds no view.
    pub(crate) fn shows_none(&self, index: u32) -> bool {
        self.made.get(index).unwrap_or(0) == 0
    }

    /// Slot `index` is made from record `key` and stays so (0: not). Under
    /// the lock of `made`.
    fn quick_is(&self, index: u32, key: u64) {
        if let Some(quick) = self.quick.get(index as usize) {
            quick.store(key, std::sync::atomic::Ordering::Release);
        }
    }

    /// Whether slot `index` is backed by a made host descriptor (tests).
    #[cfg(test)]
    pub(crate) fn made(&self, index: u32) -> bool {
        self.made.get(index).is_some_and(|key| key != 0)
    }

    /// Whether host slot `index` shows `buffer`; `None` if it shows no
    /// resource (diagnostics: a buffer view's slot must show the host copy
    /// that is brought up to date for it).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn shows(&self, index: u32, buffer: &ID3D12Resource) -> Option<bool> {
        let raw = self.kept.get(index as usize)?.load(std::sync::atomic::Ordering::Acquire);
        if raw.is_null() {
            return None;
        }
        Some(raw == windows::core::Interface::as_raw(buffer))
    }

    /// What the queue of textures picked by index knows of title slot
    /// `index` at `frame`, in a few words (diagnostics).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn texture_slot_state(&self, index: u32, frame: u64) -> String {
        let textures = self.textures.of(index);
        match textures.slots.get(&index) {
            None => "not queued".into(),
            Some(w) => format!(
                "queued due={} written@{} looks={} part_mapped={} recheck={}",
                if w.due <= frame { "now".to_string() } else { format!("@{}", w.due) },
                w.written,
                w.looks,
                w.mapped,
                w.checked.2 != 0
            ),
        }
    }

    /// The view host slot `index` was made from, in a few words, with the
    /// title and host addresses of a buffer view (diagnostics). "null" for
    /// a slot never made or left null.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn describe_slot(&self, index: u32) -> Option<String> {
        let key = self.made.get(index)?;
        if key == 0 {
            return Some("null".into());
        }
        let view = view_at(key as u32, (key >> 32) as u32)?;
        let mut text: String = format!("{view:?}").chars().take(120).collect();
        if let Some((address, len)) = buffer_range(&view) {
            let host = crate::shadow::find(address, len.max(1)).map(|s| s.gpu(address));
            text.push_str(&format!(" title {address:#x}+{len:#x} host {host:#x?}"));
        }
        Some(text)
    }
}

/// Slots of this thread's own in heaps the card does not see, two of views
/// and two of samplers (`which` 0 or 1): descriptors are made there and
/// copied whole into the heaps it does see. Made in place they are seen half
/// written: an RX 7900 XTX saw a texture of no size in 4 % of its reads of
/// slots whose views a thread made over and over (the driver clears the
/// descriptor and fills it step by step), and none in 8,500 million with the
/// same descriptors copied, three times as fast
/// (`indirect::tests::descriptors_written_under_readers`). Title threads and
/// our passes rewrite slots while submissions run whose shaders pick them;
/// three device losses of 2026-11-25 (play-1125-0203, n02, n03) were reads of
/// memory no view names. `VICTORY_VIEW_COPY=0`: made in place, as before.
fn staged(sampler: bool, which: u32) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
    /// Threads at a time that have slots; more make views in place.
    const THREADS: u32 = 4096;
    struct Stage {
        starts: [usize; 2],
        steps: [usize; 2],
        _heaps: [ID3D12DescriptorHeap; 2],
    }
    // SAFETY: descriptor heaps are free-threaded; each thread has slots of
    // its own.
    unsafe impl Send for Stage {}
    // SAFETY: as above.
    unsafe impl Sync for Stage {}
    static STAGE: std::sync::OnceLock<Option<Stage>> = std::sync::OnceLock::new();
    /// Places given back, and how many were ever given out.
    static PLACES: Mutex<(Vec<u32>, u32)> = Mutex::new((Vec::new(), 0));
    struct Place(Option<u32>);
    impl Drop for Place {
        fn drop(&mut self) {
            if let Some(place) = self.0 {
                PLACES.lock().unwrap_or_else(|e| e.into_inner()).0.push(place);
            }
        }
    }
    thread_local! {
        static PLACE: Place = {
            let mut places = PLACES.lock().unwrap_or_else(|e| e.into_inner());
            Place(places.0.pop().or_else(|| {
                (places.1 < THREADS).then(|| {
                    places.1 += 1;
                    places.1 - 1
                })
            }))
        };
    }
    let stage = STAGE
        .get_or_init(|| {
            if std::env::var_os("VICTORY_VIEW_COPY").is_some_and(|v| v == "0") {
                return None;
            }
            let host = host()?;
            let make = |kind: D3D12_DESCRIPTOR_HEAP_TYPE| -> Option<ID3D12DescriptorHeap> {
                // SAFETY: plain heap creation.
                unsafe {
                    host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: kind,
                        NumDescriptors: 2 * THREADS,
                        ..Default::default()
                    })
                }
                .inspect_err(|e| tracing::warn!(error = %e, "no heap to make views in: they are made in place"))
                .ok()
            };
            let kinds = [D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER];
            let heaps = [make(kinds[0])?, make(kinds[1])?];
            // SAFETY: live heaps, plain queries.
            let (starts, steps) = unsafe {
                (
                    [0, 1].map(|i: usize| heaps[i].GetCPUDescriptorHandleForHeapStart().ptr),
                    kinds.map(|kind| host.device.GetDescriptorHandleIncrementSize(kind) as usize),
                )
            };
            Some(Stage { starts, steps, _heaps: heaps })
        })
        .as_ref()?;
    // (A thread that is ending has none any more.)
    let place = PLACE.try_with(|p| p.0).ok().flatten()?;
    let kind = usize::from(sampler);
    Some(D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: stage.starts[kind] + (2 * place + which) as usize * stage.steps[kind],
    })
}

/// Logs `what` the first time it happens.
macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// A view description from its words, with the format as the host has it.
fn srv_desc(words: &[u32; 10]) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_SHADER_RESOURCE_VIEW_DESC>()
            .read_unaligned()
    }
}

fn uav_desc(words: &[u32; 10]) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_UNORDERED_ACCESS_VIEW_DESC>()
            .read_unaligned()
    }
}

/// A buffer view of title memory at `address` on its host copy: the first
/// element moves by the copy's offset.
/// Bytes per element of a buffer view.
fn element_size(desc: &D3D12_SHADER_RESOURCE_VIEW_DESC) -> u64 {
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    }
}

/// The title memory a buffer shader or unordered access view reads: its
/// address and length.
pub(crate) fn buffer_range(view: &View) -> Option<(u64, u64)> {
    let (base, words): (u64, &[u32; 10]) = match view {
        View::Shader(r, Some(desc)) => (
            crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64,
            desc,
        ),
        View::Placed(false, resource, desc) if resource[0] == 1 => (
            u64::from(desc[10]) | u64::from(desc[11]) << 32,
            desc[..10].try_into().ok()?,
        ),
        View::Unordered(r, _, Some(desc)) => {
            let base = crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64;
            return unordered_range(base, desc);
        }
        View::Placed(true, resource, desc) if resource[0] == 1 => {
            let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            return unordered_range(base, desc[..10].try_into().ok()?);
        }
        _ => return None,
    };
    let desc = srv_desc(words);
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    Some((
        base + buffer.FirstElement * element,
        u64::from(buffer.NumElements) * element,
    ))
}

/// The address a shader finds in a descriptor of title memory: where a
/// buffer view starts, or the ray-tracing structure of a structure's view
/// (no resource: the view's description holds the address, and the shader
/// walks the structure from there itself).
pub(crate) fn view_address(view: &View) -> Option<u64> {
    const STRUCTURE: u32 = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32;
    match view {
        View::Shader(_, Some(desc)) if desc[1] == STRUCTURE => {
            Some(u64::from(desc[4]) | u64::from(desc[5]) << 32)
        }
        _ => buffer_range(view).map(|range| range.0),
    }
}

#[cfg(test)]
fn write_view_address(data: usize, index: u32, view: Option<&View>) {
    use victory_shader::emit::{SLOT_STRIDES_COUNT, VIEW_ADDRESSES, VIEW_SIZES};
    if index >= SLOT_STRIDES_COUNT {
        return;
    }
    let address = view.and_then(view_address).unwrap_or(0);
    let size = view.map_or(0, view_size);
    let at = (data + VIEW_ADDRESSES as usize) as *mut u32;
    let sizes = (data + VIEW_SIZES as usize) as *mut u32;
    // SAFETY: inside the mapping (`SLOT_STRIDES_BYTES`); shaders read it
    // while we write (each dword is one the slot had or has).
    unsafe {
        at.add(2 * index as usize).write_volatile(address as u32);
        at.add(2 * index as usize + 1).write_volatile((address >> 32) as u32);
        sizes.add(index as usize).write_volatile(size);
    }
}

/// Whether the sizes of buffer views in dynamic slots are entered in the
/// table ([`HostHeap::size_is`]; `VICTORY_TABLE_SIZES=0`: not, as before).
const fn table_sizes() -> bool {
    true
}

/// [`view_size`] of a view just made, 0 if what was made shows no resource
/// (`shown`): `getDimensions` of a null view says 0, and the title takes
/// another size to mean that there is a buffer.
fn shown_size(view: &View, shown: bool) -> u32 {
    if shown { view_size(view) } else { 0 }
}

/// The bytes a buffer view spans, as `getDimensions` of the raw view the
/// host makes of it counts them: its elements times their size, rounded up
/// to whole dwords (a constant buffer view: its size); 0 for a view that is
/// no buffer's. Translated programs read it as the record count of a raw
/// buffer they pick from the heap (`victory_shader::emit::size_from_table`).
fn view_size(view: &View) -> u32 {
    let bytes = match view {
        View::Constant(_, size) => u64::from(*size),
        _ if view_elements(view).is_none() => 0,
        View::Shader(_, Some(d)) => buffer_bytes_of(&srv_desc(d)),
        View::Placed(false, _, d) => d[..10].try_into().map_or(0, |d| buffer_bytes_of(&srv_desc(d))),
        View::Unordered(_, _, Some(d)) => unordered_range(0, d).map_or(0, |r| r.1),
        View::Placed(true, _, d) => d[..10]
            .try_into()
            .ok()
            .and_then(|d| unordered_range(0, d))
            .map_or(0, |r| r.1),
        _ => 0,
    };
    u32::try_from(bytes.next_multiple_of(4)).unwrap_or(0xFFFF_FFFC)
}

/// The bytes of a buffer shader resource view's elements.
fn buffer_bytes_of(desc: &D3D12_SHADER_RESOURCE_VIEW_DESC) -> u64 {
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    u64::from(buffer.NumElements) * element_size(desc)
}

/// The title memory the host slot of buffer view `view` is made on
/// (address, bytes): the whole buffer the view is of, which is what
/// [`make`] finds the host copy by. [`buffer_range`] is the part of it the
/// view reads.
pub(crate) fn buffer_extent(view: &View) -> Option<(u64, u64)> {
    match view {
        View::Shader(r, Some(_)) | View::Unordered(r, _, Some(_)) => {
            let (data, len) = crate::resource::buffer_bytes(*r as crate::object::This)?;
            Some((data as u64, len))
        }
        View::Placed(_, resource, desc) if resource[0] == 1 => {
            let width = u64::from(resource[4]) | u64::from(resource[5]) << 32;
            Some((
                u64::from(desc[10]) | u64::from(desc[11]) << 32,
                if width == 0 { placed_width(view) } else { width },
            ))
        }
        _ => None,
    }
}

/// The bytes of a buffer the title placed whose resource description has no
/// width (0), by its view: up to the end of the elements the view shows; 0
/// where the view shows none either. From VIda (Zelbrad/VIda 471c423), which
/// has it from MTrv0's VIctory-AMD-UM (base 07b7bc1, `VICTORY_PLACED_BY_VIEW`).
///
/// The title's culling programs for props and trees (`CS_Prop_BatchCull`,
/// `CS_Tree_BatchCull`, `CS_Tree_BatchCull_ImposterOnly`) store the records
/// of what they let through into such a view (their Uav at root 1, dword
/// 16; four dwords a record), and count them into two others that do have a
/// width. Made null, the records were lost and the counts were not: what
/// came after drew by right counts over records nobody had written, and
/// props, plants and trees were there or not by where the camera pointed.
/// `VICTORY_PLACED_BY_VIEW=0`: such a view is null, as before.
fn placed_width(view: &View) -> u64 {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static SEEN: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];
    let View::Placed(unordered, resource, desc) = view else {
        return 0;
    };
    let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    let width = buffer_range(view)
        .filter(|&(start, bytes)| bytes != 0 && start >= base)
        .map_or(0, |(start, bytes)| start - base + bytes);
    use std::sync::atomic::Ordering::Relaxed;
    let seen = SEEN[usize::from(width != 0)].fetch_add(1, Relaxed) + 1;
    let on = *ON.get_or_init(|| std::env::var_os("VICTORY_PLACED_BY_VIEW").is_none_or(|v| v != "0"));
    if seen.is_power_of_two() {
        tracing::info!(
            unordered,
            address = format_args!("{base:#x}"),
            width,
            on,
            without_elements = SEEN[0].load(Relaxed),
            with_elements = SEEN[1].load(Relaxed),
            "placed buffer views whose description has no width (VICTORY_PLACED_BY_VIEW; with elements: made by the view's range): resource {resource:?}, view {:?}",
            &desc[..10]
        );
    }
    if on { width } else { 0 }
}

/// Whether a buffer view is brought up to date in the host copy its slot
/// shows ([`buffer_copy`]). On by default; `VICTORY_VIEW_EXTENT=0` looks the
/// copy up by the view's range alone, as before.
fn view_extent() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_EXTENT").is_none_or(|v| v != "0"))
}

/// The host copy buffer view `view` reads, and the title range (address,
/// bytes) it reads there; `None` for other views and empty ranges.
///
/// The copy is the one the view's slot shows: [`make`] finds it by the
/// whole buffer the view is of ([`buffer_extent`]). Looked up by the range
/// the view reads, as it was, the copy is another one wherever the two
/// lookups differ: for memory outside buffer objects, a view of a part of a
/// buffer that crosses a window line (the buffer's window is two cells, the
/// part's one), and for buffer objects, a part that also lies in a smaller
/// buffer object. The slot then showed a copy nothing brought up to date,
/// and what shaders wrote through it was looked for in the other copy.
pub(crate) fn buffer_copy(view: &View) -> Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)> {
    buffer_copy_with(view, |shadow, address, len| (shadow.clone(), address, len))
}

/// [`buffer_copy`], with `f` given the copy (lent where the thread holds it,
/// `crate::shadow::find_with`) and the range.
pub(crate) fn buffer_copy_with<T>(
    view: &View,
    f: impl FnOnce(&std::sync::Arc<crate::shadow::Shadow>, u64, u64) -> T,
) -> Option<T> {
    let (address, len) = buffer_range(view)?;
    if len == 0 {
        return None;
    }
    let kind = view_elements(view)?;
    let mut f = Some(f);
    // The copy the view is made on (its own bytes', or the one found).
    let mut at_home = |shadow: &std::sync::Arc<crate::shadow::Shadow>| {
        let f = f.take()?;
        let unordered = matches!(view, View::Unordered(..) | View::Placed(true, ..));
        Some(match view_home(shadow, address, len, kind, unordered) {
            Some(own) => f(&own, address, len),
            None => f(shadow, address, len),
        })
    };
    if view_extent()
        && let Some((base, width)) = buffer_extent(view)
        // (The console is lax: a view may begin past its buffer's end.)
        && address >= base
        && address - base < width.max(1)
        && let Some(out) = crate::shadow::find_with(base, width, &mut at_home)
    {
        return out;
    }
    crate::shadow::find_with(address, len, at_home).flatten()
}

/// [`buffer_range`] of an unordered access view of memory at `base`.
fn unordered_range(base: u64, words: &[u32; 10]) -> Option<(u64, u64)> {
    let desc = uav_desc(words);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    let element = if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32)?.0
    };
    Some((
        base + buffer.FirstElement * element,
        u64::from(buffer.NumElements) * element,
    ))
}

/// The host resource a slot made by [`make`] views, if any.
type Kept = Option<ID3D12Resource>;

/// A structured buffer view (`first`, `count` elements of `stride` bytes,
/// `offset` bytes into its host copy) as a raw view of the same bytes:
/// its first dword and its dwords. Translated shaders read untyped buffers
/// as raw bytes at `element * stride + offset` (the stride from the
/// used-resource entry, or from the table by heap slot for a buffer picked
/// by index), and a raw read through a structured view gives zeros on
/// NVIDIA (reported upstream with PR #193; structured reads through raw
/// views were right there). So the host's view is raw whenever it can be:
/// the bytes must start on 16 (the host's raw view alignment) and be whole
/// dwords. A view that cannot stays structured.
fn raw_window(offset: u64, first: u64, count: u32, stride: u32) -> Option<(u64, u32)> {
    if stride == 0 {
        return None;
    }
    let start = first.checked_mul(u64::from(stride))?.checked_add(offset)?;
    let bytes = u64::from(count) * u64::from(stride);
    (start % 16 == 0 && bytes % 4 == 0)
        .then(|| u32::try_from(bytes / 4).ok().map(|dwords| (start / 4, dwords)))
        .flatten()
}

/// Whether the host accepts a buffer view with these fields of a buffer of
/// `width` bytes. It removes the device for one it does not (view creation
/// returns nothing), and the console is laxer: the title's heap holds
/// views past their memory's end, of no elements, of typeless formats
/// without the raw flag, with strides the host has no structured buffers
/// for. Since every buffer view of the heap is made for shaders that pick
/// them by index, one such view ended the run (2026-11-24, run 10).
fn buffer_view_ok(format: DXGI_FORMAT, first: u64, count: u32, stride: u32, raw: bool, width: u64) -> bool {
    use crate::resource::family;
    let f = format.0 as u32;
    let element = if raw {
        // raw: R32 typeless, counted in dwords, starting on 16 bytes
        if format != DXGI_FORMAT_R32_TYPELESS || stride != 0 || !first.is_multiple_of(4) {
            return false;
        }
        4
    } else if stride > 0 {
        // structured: no format, a stride the host takes
        if format != DXGI_FORMAT_UNKNOWN || stride > 2048 || !stride.is_multiple_of(4) {
            return false;
        }
        u64::from(stride)
    } else {
        // typed: a format with a size that is not typeless
        let typeless = family(f) == f && family(f + 1) == f;
        match crate::resource::element(f) {
            Some((bytes, 1)) if f != 0 && !typeless && bytes > 0 => bytes,
            _ => return false,
        }
    };
    count > 0
        && first
            .checked_add(u64::from(count))
            .and_then(|end| end.checked_mul(element))
            .is_some_and(|end| end <= width)
}

/// Raw twins ([`raw_twins`]) made since the last frame line, and those of them that
/// do not begin on 16 bytes, as a raw view must ([`move_raw`]), and those of
/// these that could not be moved there (null).
pub(crate) static TWINS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

thread_local! {
    /// A twin slot of a heap the card does not see that this thread alone
    /// writes, besides its staged one ([`with_own_twin`]): 0 for none.
    static OWN_TWIN: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Runs `make` with `twin` counted as this thread's own twin slot
/// ([`own_twin`]): the slots of a list's views ([`ListViews`]) and of a
/// thread's mirror cache ([`MirrorCache`]), heaps the card does not see,
/// whose descriptors are copied whole into the heaps it sees.
fn with_own_twin<R>(twin: D3D12_CPU_DESCRIPTOR_HANDLE, make: impl FnOnce() -> R) -> R {
    let was = OWN_TWIN.with(|own| own.replace(twin.ptr));
    let made = make();
    OWN_TWIN.with(|own| own.set(was));
    made
}

/// Whether the twin at `twin` may be moved ([`move_raw`]): this thread's
/// staged slot, or a slot of its own of a heap the card does not see
/// ([`with_own_twin`]; `VICTORY_MOVE_CACHED_TWINS`, on; `0`: the staged slot
/// only, as before).
///
/// Twins made in a list's views or a thread's mirror cache were left null
/// when their view did not begin on 16 bytes, and shaders read zeros through
/// them: about 200 such twins a frame in play-20261127-225017. A title ring
/// of 28-byte records in halves 280,028 bytes apart (12 past 16) begins on
/// 16 bytes in one frame and 4 past it in the next, so what a shader reads
/// through such a twin was there one frame and zeros the next (capture-1:
/// the car's per-instance override records, slot [8]+70, frame A).
fn own_twin(twin: D3D12_CPU_DESCRIPTOR_HANDLE) -> bool {
    staged(false, 1).is_some_and(|s| s.ptr == twin.ptr)
        || (crate::toggled!("VICTORY_MOVE_CACHED_TWINS") && twin.ptr != 0 && OWN_TWIN.with(|own| own.get()) == twin.ptr)
}

/// Moves the raw view at `at`, a slot of our heaps the card does not see,
/// which shows `bytes` from `start` on (GPU address), `by` bytes on: for a
/// twin whose view begins between two multiples of 16, where the host makes
/// no raw view. An AMD descriptor of a raw buffer is its address (48 bits),
/// its bytes and flags; only one that says just that is changed, and only
/// where what the handle points at is the descriptor. False: not moved.
pub fn move_raw(at: D3D12_CPU_DESCRIPTOR_HANDLE, start: u64, bytes: u32, by: u32) -> bool {
    // (Off dwords too, as the typed view it stands for begins there: a view
    // of 16 bit values at an odd one.)
    if by >= bytes {
        return false;
    }
    let mut words = [0u8; 16];
    if !crate::host::read_into(at.ptr as *const u8, &mut words) {
        return false;
    }
    let word = |i: usize| u32::from_le_bytes([words[4 * i], words[4 * i + 1], words[4 * i + 2], words[4 * i + 3]]);
    let address = u64::from(word(0)) | u64::from(word(1)) << 32;
    if address != start || word(2) != bytes || start >> 48 != 0 {
        // Not that descriptor: as this host's were found to be, if they were.
        return move_raw_probed(at, start, bytes, by);
    }
    let moved = start + u64::from(by);
    // SAFETY: this thread's own slot (it has slots of its own: the caller
    // asks only for those), read just now.
    unsafe {
        let words = at.ptr as *mut u32;
        words.write(moved as u32);
        words.add(1).write((moved >> 32) as u32);
        words.add(2).write(bytes - by);
    }
    true
}

/// Whether raw views are moved on a host whose descriptors are not the ones
/// [`move_raw`] knows, by a layout found at the start ([`raw_layout`];
/// `VICTORY_RAW_MOVE_PROBE`, on, 1; `0`: only those it knows, as before;
/// `2`: a layout through a pointer is also used where its trial could not
/// read back what a heap the card sees got).
fn raw_move_probe() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_RAW_MOVE_PROBE").as_deref().map(str::trim) {
        Ok("0") => 0,
        Ok("2") => 2,
        _ => 1,
    })
}

/// The low 48 bits of a descriptor's address field: a GPU address.
const ADDRESS_BITS: u64 = (1 << 48) - 1;

/// Where a host's descriptor of a raw buffer view holds the view's first
/// byte and its length ([`raw_layout_of`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RawLayout {
    /// Bytes of a descriptor that were looked at (at most 64).
    len: usize,
    /// Where the descriptor is: `None`, where the handle points; or the
    /// byte offset there of a pointer to it (an RX 9070 XT: the handle
    /// points at a pointer, a hash, the resource and an offset).
    through: Option<usize>,
    /// Byte offset of the address: its low 48 bits, the 16 above are kept.
    address: usize,
    /// Byte offset of the length (32 bits).
    size: usize,
    /// Bytes one count of the length stands for: 1 or 4.
    unit: u32,
}

fn le_u32(bytes: &[u8], at: usize) -> Option<u32> {
    bytes.get(at..at + 4).and_then(|b| b.try_into().ok()).map(u32::from_le_bytes)
}

fn le_u64(bytes: &[u8], at: usize) -> Option<u64> {
    bytes.get(at..at + 8).and_then(|b| b.try_into().ok()).map(u64::from_le_bytes)
}

/// The layout three descriptors of raw views of one buffer show: `a` of
/// `bytes` bytes from GPU address `start`, `b` of as many from 16 bytes on,
/// `c` of 16 bytes fewer from `start`. One field must hold the address (48
/// bits on a dword; what is above them the same in all three), one the
/// length in bytes or dwords, and every other byte must be the same in all
/// three: a descriptor that differs anywhere else holds something that is
/// not understood (an end address, a checksum), and is left alone.
fn raw_layout_of(a: &[u8], b: &[u8], c: &[u8], start: u64, bytes: u32) -> Option<RawLayout> {
    let len = a.len().min(b.len()).min(c.len()).min(64);
    let (a, b, c) = (a.get(..len)?, b.get(..len)?, c.get(..len)?);
    if start >> 48 != 0 || bytes < 32 || !bytes.is_multiple_of(4) {
        return None;
    }
    let mut address = None;
    for at in (0..len.saturating_sub(7)).step_by(4) {
        let (qa, qb, qc) = (le_u64(a, at)?, le_u64(b, at)?, le_u64(c, at)?);
        if qa & ADDRESS_BITS == start && qb & ADDRESS_BITS == start + 16 && qc == qa && qa >> 48 == qb >> 48 {
            if address.is_some() {
                return None;
            }
            address = Some(at);
        }
    }
    let address = address?;
    let mut size = None;
    for at in (0..len.saturating_sub(3)).step_by(4) {
        // (Not the address's own dwords.)
        if at + 4 > address && at < address + 8 {
            continue;
        }
        let (wa, wb, wc) = (le_u32(a, at)?, le_u32(b, at)?, le_u32(c, at)?);
        for unit in [1, 4] {
            if wa == bytes / unit && wb == wa && wc == (bytes - 16) / unit {
                if size.is_some() {
                    return None;
                }
                size = Some((at, unit));
            }
        }
    }
    let (size, unit) = size?;
    let explained = |i: usize| (address..address + 6).contains(&i) || (size..size + 4).contains(&i);
    let same = (0..len).all(|i| explained(i) || (a.get(i) == b.get(i) && a.get(i) == c.get(i)));
    same.then_some(RawLayout { len, through: None, address, size, unit })
}

/// A descriptor's bytes as hexadecimal digits, for the log.
fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut text = String::with_capacity(2 * bytes.len());
    for byte in bytes {
        let _ = write!(text, "{byte:02x}");
    }
    text
}

/// Whether `[at, at + len)` is committed memory that is read and written
/// like any other (asked of the system; this thread's last answer is kept).
fn writable(at: usize, len: usize) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_READWRITE, VirtualQuery};
    thread_local! {
        static KNOWN: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
    }
    let Some(end) = at.checked_add(len) else { return false };
    let (from, to) = KNOWN.get();
    if at >= from && end <= to {
        return true;
    }
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    if n == 0 || info.State != MEM_COMMIT || info.Protect & 0xff != PAGE_READWRITE || info.Protect & PAGE_GUARD != 0 {
        return false;
    }
    let from = info.BaseAddress as usize;
    let to = from + info.RegionSize;
    if at < from || end > to {
        return false;
    }
    KNOWN.set((from, to));
    true
}

/// The memory of the descriptor the handle at `at` stands for, by `layout`.
fn descriptor_at(at: usize, layout: &RawLayout) -> Option<usize> {
    let Some(through) = layout.through else { return Some(at) };
    let mut pointer = [0u8; 8];
    crate::host::read_into((at + through) as *const u8, &mut pointer)
        .then(|| u64::from_le_bytes(pointer) as usize)
        .filter(|p| *p >= 1 << 16 && p.is_multiple_of(4))
}

/// The memory of the descriptor at `at` if, by `layout`, it says exactly
/// `bytes` from GPU address `start`.
fn raw_shows(at: usize, layout: &RawLayout, start: u64, bytes: u32) -> Option<usize> {
    let descriptor = descriptor_at(at, layout)?;
    let mut held = [0u8; 64];
    let held = held.get_mut(..layout.len)?;
    if !crate::host::read_into(descriptor as *const u8, held) {
        return None;
    }
    let (address, size) = (le_u64(held, layout.address)?, le_u32(held, layout.size)?);
    (bytes.is_multiple_of(layout.unit) && address & ADDRESS_BITS == start && size == bytes / layout.unit).then_some(descriptor)
}

/// [`move_raw`] by `layout`: only a descriptor that says exactly `bytes`
/// from `start`, and one reached through a pointer only in memory that is
/// surely there to write. False: not moved, and nothing written.
fn move_by_layout(at: usize, layout: &RawLayout, start: u64, bytes: u32, by: u32) -> bool {
    let moved = start + u64::from(by);
    if by >= bytes || moved >> 48 != 0 || !by.is_multiple_of(layout.unit) {
        return false;
    }
    let Some(descriptor) = raw_shows(at, layout, start, bytes) else { return false };
    if layout.through.is_some() && !writable(descriptor, layout.len) {
        return false;
    }
    // SAFETY: this thread's own slot (as in `move_raw`), read just now, and
    // where it is reached through a pointer, memory asked about just now;
    // both fields lie in the descriptor's first `layout.len` bytes.
    unsafe {
        let address = (descriptor + layout.address) as *mut u64;
        address.write_unaligned(address.read_unaligned() & !ADDRESS_BITS | moved);
        ((descriptor + layout.size) as *mut u32).write_unaligned((bytes - by) / layout.unit);
    }
    true
}

/// This host's [`RawLayout`], found once ([`probe_view_limit`], or the first
/// view to be moved) by [`probe_raw_layout`]. `None`: nothing understood, or
/// not proven; then, as before, only a descriptor [`move_raw`] knows is
/// moved.
fn raw_layout() -> Option<RawLayout> {
    static LAYOUT: std::sync::OnceLock<Option<RawLayout>> = std::sync::OnceLock::new();
    *LAYOUT.get_or_init(|| if raw_move_probe() == 0 { None } else { probe_raw_layout() })
}

/// Finds this host's [`RawLayout`]: raw views of a small buffer of our own
/// are made in a heap the card does not see, and what their handles point
/// at is read. Where that is no descriptor [`raw_layout_of`] understands,
/// each pointer in it is followed and what lies behind is looked at the
/// same way; a layout found so is used only once a trial in these heaps of
/// our own has shown that the same view made in another slot has a
/// descriptor of its own, that a moved one is copied as moved (over an
/// older copy too, in a heap the card sees too) and that nothing else
/// changes. The lines say what was seen.
///
/// An RX 9070 XT left every raw twin that does not begin on 16 bytes null
/// (the frame line: 1,000 to 1,400 a frame in the world, all of them null,
/// in each of nine logs of 2026-12-02), where RX 7900 cards moved them: its
/// handles point at a pointer, a hash, the resource and an offset, not at
/// the address, bytes and flags `move_raw` asks for. Shaders read zeros
/// through a null twin, and a title ring is on 16 bytes in one frame and
/// off them in the next ([`own_twin`]): with such views given copies that
/// begin on 16 bytes (`VICTORY_OFF16_COPIES=1`) trees flickered far less
/// there (2026-12-03).
fn probe_raw_layout() -> Option<RawLayout> {
    use std::fmt::Write as _;
    /// The first view: `DWORDS` dwords from dword `FIRST` of the buffer.
    const FIRST: u64 = 16;
    const DWORDS: u32 = 256;
    const KIND: D3D12_DESCRIPTOR_HEAP_TYPE = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    let host = host()?;
    let (buffer, _) = host.upload_buffer(64 << 10)?;
    let heap_of = |count: u32, seen: bool| -> Option<(ID3D12DescriptorHeap, usize)> {
        let flags = if seen { D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE } else { D3D12_DESCRIPTOR_HEAP_FLAG_NONE };
        // SAFETY: plain heap creation and a plain query of it.
        unsafe {
            let heap: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: KIND, NumDescriptors: count, Flags: flags, NodeMask: 0 })
                .ok()?;
            let start = heap.GetCPUDescriptorHandleForHeapStart().ptr;
            Some((heap, start))
        }
    };
    let (heap, slots) = heap_of(6, false)?;
    // SAFETY: plain queries.
    let (step, base) = unsafe { (host.device.GetDescriptorHandleIncrementSize(KIND) as usize, buffer.GetGPUVirtualAddress()) };
    let len = step.min(64);
    let slot = |i: usize| slots + i * step;
    let handle = |ptr: usize| D3D12_CPU_DESCRIPTOR_HANDLE { ptr };
    let make = |i: usize, first: u64, count: u32| {
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: first,
                    NumElements: count,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        // SAFETY: a live buffer and a slot of the heap made above.
        unsafe { host.device.CreateShaderResourceView(&buffer, Some(&desc), handle(slot(i))) };
    };
    // (Read as memory that may not be there: a handle need not point at any.)
    let bytes_at = |at: usize, n: usize| -> Option<Vec<u8>> {
        let mut held = vec![0u8; n];
        crate::host::read_into(at as *const u8, &mut held).then_some(held)
    };
    let shown = |bytes: &Option<Vec<u8>>| bytes.as_deref().map_or_else(|| "unreadable".to_owned(), hex);
    // The view, one 16 bytes on, one 16 bytes shorter, and the first again.
    make(0, FIRST, DWORDS);
    make(1, FIRST + 4, DWORDS);
    make(2, FIRST, DWORDS - 4);
    make(3, FIRST, DWORDS);
    let (start, bytes) = (base + 4 * FIRST, 4 * DWORDS);
    let records = [0, 1, 2, 3].map(|i| bytes_at(slot(i), len));
    let mut notes = String::new();
    let layout = 'found: {
        let [Some(a), Some(b), Some(c), Some(again)] = &records else { break 'found None };
        if let Some(direct) = raw_layout_of(a, b, c, start, bytes) {
            break 'found Some(direct);
        }
        for through in (0..len.saturating_sub(7)).step_by(8) {
            let pointers = [a, b, c, again].map(|record| le_u64(record, through).unwrap_or(0) as usize);
            let [pa, pb, pc, pagain] = pointers;
            if pa == pb || pa == pc || pb == pc || pointers.iter().any(|p| *p < 1 << 16 || !p.is_multiple_of(4)) {
                continue;
            }
            // (Twice the bytes for the line; the first `len` are looked at.)
            let behind = pointers.map(|p| bytes_at(p, 2 * len).or_else(|| bytes_at(p, len)));
            let _ = write!(notes, " | behind the pointers at +{through} ({pa:#x}, {pb:#x}, {pc:#x}, again {pagain:#x}): {}, {}, {}, again {}", shown(&behind[0]), shown(&behind[1]), shown(&behind[2]), shown(&behind[3]));
            let [Some(ia), Some(ib), Some(ic), Some(_)] = &behind else { continue };
            let (Some(ia), Some(ib), Some(ic)) = (ia.get(..len), ib.get(..len), ic.get(..len)) else { continue };
            let Some(found) = raw_layout_of(ia, ib, ic, start, bytes) else {
                let _ = write!(notes, ": not understood");
                continue;
            };
            let found = RawLayout { through: Some(through), ..found };
            let _ = write!(notes, ": {found:?}");
            if pagain == pa {
                let _ = write!(notes, "; the same view made again has the same descriptor, which so cannot be moved for one slot alone");
                continue;
            }
            // The trial: slot 0 is copied, moved 8 bytes on, and copied again.
            let copy = |to: usize, from: usize| {
                // SAFETY: slots of live heaps of our own that nothing else uses.
                unsafe { host.device.CopyDescriptorsSimple(1, handle(to), handle(from), KIND) };
            };
            let seen = heap_of(2, true);
            let seen_slot = |i: usize| seen.as_ref().map(|(_, slots)| slots + i * step);
            copy(slot(4), slot(0));
            if let Some(to) = seen_slot(0) {
                copy(to, slot(0));
            }
            let moved = move_by_layout(slot(0), &found, start, bytes, 8);
            copy(slot(4), slot(0));
            copy(slot(5), slot(0));
            for to in [seen_slot(0), seen_slot(1)].into_iter().flatten() {
                copy(to, slot(0));
            }
            let direct = RawLayout { through: None, ..found };
            let (on, left) = (start + 8, bytes - 8);
            let shows = |at: usize, start: u64, bytes: u32| raw_shows(at, &found, start, bytes).is_some();
            let seen_shows = |at: usize| shows(at, on, left) || raw_shows(at, &direct, on, left).is_some();
            let ours = [
                ("moved", moved),
                ("its slot says so", shows(slot(0), on, left)),
                ("a copy over an older copy says so", shows(slot(4), on, left)),
                ("a new copy says so", shows(slot(5), on, left)),
                ("the same view in another slot is as it was", shows(slot(3), start, bytes)),
                ("the next slot is as it was", shows(slot(1), start + 16, bytes)),
            ];
            let theirs = [
                ("a copy over an older copy in a heap the card sees says so", seen_slot(0).is_some_and(seen_shows)),
                ("a new copy there says so", seen_slot(1).is_some_and(seen_shows)),
            ];
            let _ = write!(notes, "; trial:");
            for (what, held) in ours.iter().chain(&theirs) {
                let _ = write!(notes, " {what}: {held};");
            }
            for (name, at) in [("slot 0", Some(slot(0))), ("the copy over a copy", Some(slot(4))), ("the card's heap's slot 0", seen_slot(0)), ("its slot 1", seen_slot(1))] {
                let Some(at) = at else { continue };
                let record = bytes_at(at, len);
                let behind = descriptor_at(at, &found).and_then(|p| bytes_at(p, len));
                let _ = write!(notes, " {name} at {at:#x}: {}, behind it {};", shown(&record), shown(&behind));
            }
            drop(seen);
            let ours = ours.iter().all(|(_, held)| *held);
            let theirs = theirs.iter().all(|(_, held)| *held);
            if ours && (theirs || raw_move_probe() == 2) {
                break 'found Some(found);
            }
            let _ = write!(notes, " not proven{}", if ours && !theirs { " for a heap the card sees (VICTORY_RAW_MOVE_PROBE=2 uses the layout all the same)" } else { "" });
        }
        None
    };
    tracing::info!(
        step,
        handles = format_args!("{slots:#x}"),
        address = format_args!("{start:#x}"),
        bytes,
        first = %shown(&records[0]),
        sixteen_on = %shown(&records[1]),
        sixteen_fewer = %shown(&records[2]),
        first_again = %shown(&records[3]),
        layout = ?layout,
        "raw buffer view descriptors of this host, for moving raw twins that do not begin on 16 bytes (VICTORY_RAW_MOVE_PROBE=0: not looked at): {}{notes}",
        match layout {
            Some(RawLayout { through: None, address: 0, size: 8, unit: 1, .. }) => "the address, then the bytes, as known",
            Some(RawLayout { through: None, .. }) => "another layout, understood: such twins are moved by it",
            Some(_) => "behind a pointer, understood and tried: such twins are moved by it",
            None => "not understood or not proven: such twins stay null unless they are the layout known (VICTORY_OFF16_COPIES=1 gives their views copies that begin on 16 bytes)",
        }
    );
    drop(heap);
    layout
}

/// [`move_raw`] of a descriptor that is not the one it knows: by this host's
/// layout ([`raw_layout`]), and only where the descriptor says exactly
/// `bytes` from `start`. False: not moved, and nothing written.
fn move_raw_probed(at: D3D12_CPU_DESCRIPTOR_HANDLE, start: u64, bytes: u32, by: u32) -> bool {
    let Some(layout) = raw_layout() else { return false };
    let moved = move_by_layout(at.ptr, &layout, start, bytes, by);
    if moved {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::info!(by, bytes, "the first raw twin that does not begin on 16 bytes moved by this host's layout"));
    } else {
        once!(
            start = format_args!("{start:#x}"),
            bytes,
            by,
            "a raw twin that does not begin on 16 bytes was not moved (left null): its descriptor is not as this host's layout says"
        );
    }
    moved
}

/// The bytes a buffer view the host takes ([`buffer_view_ok`]) shows as a raw
/// view (first dword, dwords, and the bytes past that dword it begins: a raw
/// view begins on 16 bytes); of a buffer of `width` bytes.
fn twin_window(format: DXGI_FORMAT, first: u64, count: u32, stride: u32, raw: bool, width: u64) -> Option<(u64, u32, u32)> {
    use std::sync::atomic::Ordering::Relaxed;
    TWINS[0].fetch_add(1, Relaxed);
    let element = if raw {
        4
    } else if stride > 0 {
        u64::from(stride)
    } else {
        crate::resource::element(format.0 as u32).map_or(0, |(bytes, _)| bytes)
    };
    let (start, end) = (first * element, ((first + u64::from(count)) * element).next_multiple_of(4));
    let end = end.min(width & !3);
    let from = start & !15;
    if end <= start {
        return None;
    }
    let dwords = u32::try_from((end - from) / 4).ok()?;
    if from != start {
        TWINS[1].fetch_add(1, Relaxed);
    }
    Some((from / 4, dwords, (start - from) as u32))
}

fn buffer_srv(
    address: u64,
    len: u64,
    desc: D3D12_SHADER_RESOURCE_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
) -> Option<Kept> {
    // (The copy lent where this thread holds it, `crate::shadow::find_with`.)
    crate::shadow::find_with(address, len, |found| {
        let mut desc = desc;
        let unit = element_size(&desc);
        // SAFETY: a buffer view's union member.
        let own = unsafe { &mut desc.Anonymous.Buffer };
        let start = address + own.FirstElement * unit;
        let kind = (own.StructureByteStride, own.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0, desc.Format.0 as u32);
        match view_home(found, start, u64::from(own.NumElements) * unit, kind, false) {
            // Its own bytes: it begins where they do.
            Some(home) => {
                own.FirstElement = 0;
                buffer_srv_on(&home, 0, desc, at, twin)
            }
            None => buffer_srv_on(found, found.offset(address), desc, at, twin),
        }
    })
    .flatten()
}

/// [`buffer_srv`] on the copy `shadow`, where the view's memory begins
/// `offset` bytes in.
fn buffer_srv_on(
    shadow: &std::sync::Arc<crate::shadow::Shadow>,
    offset: u64,
    mut desc: D3D12_SHADER_RESOURCE_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
) -> Option<Kept> {
    // A structured view as a raw view of the same bytes (see `raw_window`).
    // SAFETY: a buffer view's union member.
    let structured = unsafe { desc.Anonymous.Buffer };
    let window = (desc.Format == DXGI_FORMAT_UNKNOWN)
        .then(|| raw_window(offset, structured.FirstElement, structured.NumElements, structured.StructureByteStride))
        .flatten();
    if let Some((first, count)) = window {
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
        desc.Anonymous.Buffer = D3D12_BUFFER_SRV {
            FirstElement: first,
            NumElements: count,
            StructureByteStride: 0,
            Flags: D3D12_BUFFER_SRV_FLAG_RAW,
        };
    }
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { &mut desc.Anonymous.Buffer };
    if window.is_none() {
        if element == 0 || !offset.is_multiple_of(element) {
            once!(
                offset,
                element,
                "buffer view not on an element of its host copy"
            );
            return None;
        }
        buffer.FirstElement += offset / element;
    }
    let (first, count, stride) = (buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride);
    let raw = buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
    let width = shadow.width();
    if !buffer_view_ok(desc.Format, first, count, stride, raw, width) {
        REFUSED_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        once!(
            format = desc.Format.0,
            first,
            count,
            stride,
            raw,
            width,
            "buffer view the host would refuse left null"
        );
        return None;
    }
    // The console has no component mapping; one the host does not know is the default's.
    if desc.Shader4ComponentMapping != D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING {
        desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    }
    let host = host()?;
    // SAFETY: a live buffer and a slot of our heap.
    unsafe {
        host.device
            .CreateShaderResourceView(&shadow.buffer, Some(&desc), at)
    };
    if let Some(twin) = twin {
        let window = twin_window(desc.Format, first, count, stride, raw, width);
        if let Some((first, count, by)) = window {
            desc.Format = DXGI_FORMAT_R32_TYPELESS;
            desc.Anonymous.Buffer = D3D12_BUFFER_SRV {
                FirstElement: first,
                NumElements: count,
                StructureByteStride: 0,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
            };
            // SAFETY: a live buffer and a slot of our heap.
            let start = unsafe {
                host.device
                    .CreateShaderResourceView(&shadow.buffer, Some(&desc), twin);
                shadow.buffer.GetGPUVirtualAddress() + first * 4
            };
            if by > 0 && !(own_twin(twin) && move_raw(twin, start, count.saturating_mul(4), by)) {
                TWINS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                null_buffer_view(twin);
            }
        } else {
            null_buffer_view(twin);
        }
    }
    Some(Some(shadow.buffer.clone()))
}

/// An unordered access view of title buffer memory at `address` (`len`
/// bytes) on its host copy, as [`buffer_srv`]; false if the copy cannot be
/// written by shaders (upload memory).
/// shortcut: what shaders write stays in the host copy; title memory (and
/// so the CPU, and copies run on the CPU) does not see it.
fn buffer_uav(
    address: u64,
    len: u64,
    desc: D3D12_UNORDERED_ACCESS_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
) -> Option<Kept> {
    // (The copy lent where this thread holds it, `crate::shadow::find_with`.)
    crate::shadow::find_with(address, len, |found| {
        let mut desc = desc;
        let unit = {
            // SAFETY: a buffer view's union member.
            let b = unsafe { desc.Anonymous.Buffer };
            if b.StructureByteStride > 0 {
                u64::from(b.StructureByteStride)
            } else if b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
                4
            } else {
                crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
            }
        };
        // SAFETY: a buffer view's union member.
        let own = unsafe { &mut desc.Anonymous.Buffer };
        let start = address + own.FirstElement * unit;
        let kind = (own.StructureByteStride, own.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0, desc.Format.0 as u32);
        match view_home(found, start, u64::from(own.NumElements) * unit, kind, true) {
            // Its own bytes: it begins where they do.
            Some(home) => {
                own.FirstElement = 0;
                buffer_uav_on(&home, start, desc, at, twin)
            }
            None => buffer_uav_on(found, address, desc, at, twin),
        }
    })
    .flatten()
}

/// [`buffer_uav`] on the copy `shadow`, of memory at `address`.
fn buffer_uav_on(
    shadow: &std::sync::Arc<crate::shadow::Shadow>,
    address: u64,
    mut desc: D3D12_UNORDERED_ACCESS_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
) -> Option<Kept> {
    // SAFETY: a live buffer.
    let flags = unsafe { shadow.buffer.GetDesc() }.Flags;
    if flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0 {
        once!("unordered access to a buffer whose host copy shaders cannot write");
        return None;
    }
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { &mut desc.Anonymous.Buffer };
    let element = if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    };
    let offset = shadow.offset(address);
    // A structured view as a raw view of the same bytes (see `raw_window`).
    let window = (desc.Format == DXGI_FORMAT_UNKNOWN)
        .then(|| raw_window(offset, buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride))
        .flatten();
    if let Some((first, count)) = window {
        buffer.FirstElement = first;
        buffer.NumElements = count;
        buffer.StructureByteStride = 0;
        buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
    } else {
        if element == 0 || !offset.is_multiple_of(element) {
            once!(offset, element, "unordered buffer view not on an element of its host copy");
            return None;
        }
        buffer.FirstElement += offset / element;
    }
    buffer.CounterOffsetInBytes = 0;
    let (first, count, stride) = (buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride);
    let raw = buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
    if window.is_some() {
        // (Left out at first: every structured unordered access view was then
        // refused by `buffer_view_ok` and left null, runs 15 and 16.)
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
    }
    // SAFETY: a live buffer.
    let width = unsafe { shadow.buffer.GetDesc() }.Width;
    if !buffer_view_ok(desc.Format, first, count, stride, raw, width) {
        REFUSED_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        once!(
            format = desc.Format.0,
            first,
            count,
            stride,
            raw,
            width,
            "unordered buffer view the host would refuse left null"
        );
        return None;
    }
    let host = host()?;
    // SAFETY: a live buffer and a slot of our heap.
    unsafe {
        host.device
            .CreateUnorderedAccessView(&shadow.buffer, None::<&ID3D12Resource>, Some(&desc), at)
    };
    if let Some(twin) = twin {
        let window = twin_window(desc.Format, first, count, stride, raw, width);
        if let Some((first, count, by)) = window {
            desc.Format = DXGI_FORMAT_R32_TYPELESS;
            desc.Anonymous.Buffer = D3D12_BUFFER_UAV {
                FirstElement: first,
                NumElements: count,
                StructureByteStride: 0,
                CounterOffsetInBytes: 0,
                Flags: D3D12_BUFFER_UAV_FLAG_RAW,
            };
            // SAFETY: a live buffer and a slot of our heap.
            let start = unsafe {
                host.device
                    .CreateUnorderedAccessView(&shadow.buffer, None::<&ID3D12Resource>, Some(&desc), twin);
                shadow.buffer.GetGPUVirtualAddress() + first * 4
            };
            if by > 0 && !(own_twin(twin) && move_raw(twin, start, count.saturating_mul(4), by)) {
                TWINS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                null_buffer_view(twin);
            }
        } else {
            null_buffer_view(twin);
        }
    }
    Some(Some(shadow.buffer.clone()))
}

/// Whether the host can make a shader (or unordered access) view of
/// `texture` in `format` (none: the texture's own). The console allows any
/// view; the host refuses (and removes the device for) views without the
/// resource's permission, of typed depth, and in another format than a
/// typed resource's. A view of a typed texture in another format of its
/// family takes the texture's format.
/// shortcut: such a view (sRGB of UNORM, say) reads without its
/// conversion; cast with castable formats if colors come out wrong.
fn fits(
    texture: &ID3D12Resource,
    mut format: Option<&mut DXGI_FORMAT>,
    unordered: bool,
    castable_r9g9b9e5: bool,
) -> bool {
    use crate::resource::{DEPTH_FORMATS, family};
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    let allowed = if unordered {
        d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0
    } else {
        d.Flags.0 & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE.0 == 0
    };
    let own = d.Format.0 as u32;
    if !allowed || DEPTH_FORMATS.iter().any(|&(typed, _)| typed == own) {
        if unordered {
            crate::resource::DEPTH_UNORDERED[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        once!(
            unordered,
            format = own,
            flags = d.Flags.0,
            "view the host does not allow"
        );
        return false;
    }
    // Every family has more than one format, its typeless one first.
    let typeless = family(own) == own && family(own + 1) == own;
    if let Some(format) = format.as_deref_mut()
        && unordered
        && let Some(&(_, linear)) = crate::resource::SRGB
            .iter()
            .find(|&&(s, _)| s == format.0 as u32)
    {
        format.0 = linear as i32;
    }
    let view = format.as_ref().map_or(0, |f| f.0 as u32);
    if view == 0 {
        return !typeless;
    }
    // Relaxed format casting: R32_UINT / R32_TYPELESS UAV texture viewed
    // directly as R9G9B9E5_SHAREDEXP SRV (preserve the cast view format).
    if !unordered && castable_r9g9b9e5 && view == 67 && (own == 42 || own == 39) {
        return true;
    }
    // A view of a target whose format the host refuses, in the title's
    // format: in the stand-in the host copy has.
    if view != own && crate::resource::target_format(view) == own {
        if let Some(format) = format {
            *format = d.Format;
        }
        return true;
    }
    if family(view) != family(own) {
        once!(view, own, "view format of another family");
        return false;
    }
    if let Some(format) = format
        && !typeless
    {
        *format = d.Format;
    }
    true
}

/// The title's unordered access view of a depth texture, as a view of the
/// texture's colour twin `twin` ([`crate::resource::Twin`]): the same mip
/// and slices, in the colour format of the twin's family for a depth or
/// typeless format (R16_UNORM for 16-bit depth, R32_FLOAT for 32-bit; the
/// bits are the same). Without a description: mip 0 of every slice.
/// The twin of a stencil plane (R8) stands for the views of that plane
/// only, which become R8_UINT views of its one plane; `None` for a view of
/// the depth plane, which the twin does not stand for. The depth plane has
/// a twin of its own, viewed as a depth texture's without stencil: a view
/// in the format of the depth plane of a depth-stencil format (21, 46)
/// takes the twin's colour format too.
fn twin_uav(
    twin: &ID3D12Resource,
    desc: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>,
) -> Option<D3D12_UNORDERED_ACCESS_VIEW_DESC> {
    // SAFETY: a live resource.
    let d = unsafe { twin.GetDesc() };
    let mut desc = desc.cloned().unwrap_or_else(|| {
        let mut all = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        if d.DepthOrArraySize > 1 {
            all.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            all.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: u32::from(d.DepthOrArraySize),
                ..Default::default()
            };
        }
        all
    });
    // A stencil plane's twin (R8 typeless, 60): the title's view is of the
    // stencil plane if it names plane 1 or a stencil view format (22, 47).
    if d.Format.0 == 60 {
        let mut plane = 0;
        match desc.ViewDimension {
            D3D12_UAV_DIMENSION_TEXTURE2D => {
                // SAFETY: the member the dimension names.
                let mut view = unsafe { desc.Anonymous.Texture2D };
                plane = std::mem::take(&mut view.PlaneSlice);
                desc.Anonymous.Texture2D = view;
            }
            D3D12_UAV_DIMENSION_TEXTURE2DARRAY => {
                // SAFETY: the member the dimension names.
                let mut view = unsafe { desc.Anonymous.Texture2DArray };
                plane = std::mem::take(&mut view.PlaneSlice);
                desc.Anonymous.Texture2DArray = view;
            }
            _ => {}
        }
        if plane != 1 && !matches!(desc.Format.0, 22 | 47) {
            return None;
        }
        desc.Format.0 = 62;
        return Some(desc);
    }
    // None, typeless and depth formats (R16: 0, 53, 55; R32: 0, 39, 40),
    // and those of a depth-stencil format's depth plane (19 to 21, 44 to
    // 46), for the twin of such a plane.
    desc.Format.0 = match (desc.Format.0, d.Format.0) {
        (0 | 53 | 55 | 19..=21 | 44..=46, 53) => 56,
        (0 | 39 | 40 | 19..=21 | 44..=46, 39) => 41,
        (other, _) => other,
    };
    Some(desc)
}

/// The bytes of the host's constant buffer view for a title's of `size`:
/// whole 256s, and at most the 64 KiB a shader can index. The host removes
/// the device for a larger view, and the title's heap holds such sizes in
/// slots it does not use.
fn constant_bytes(size: u32) -> u32 {
    const LARGEST: u32 = 64 << 10;
    size.min(LARGEST).next_multiple_of(256)
}

/// Zero-COM-call check matching `constant_twinned` using cached
/// `(offset, width)` from `Shadow`.
#[inline]
pub(crate) fn constant_raw_offset_fits(offset: u64, width: u64) -> bool {
    offset < width && crate::port_cbv::raw_ok(offset) && (width - offset) >= 4
}

/// Renderer port 5 ([`crate::port_cbv`]): the constant buffer of `size` bytes
/// at `gpu` of `buffer` as a constant buffer view at `at` where it can be (on
/// 256 bytes; else a null one) and a raw view of its bytes at `twin`, which
/// translated shaders read. `false` (nothing made): not on 16 bytes.
fn constant_twinned(
    buffer: &ID3D12Resource,
    gpu: u64,
    size: u32,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
) -> bool {
    let Some(host) = host() else { return false };
    // SAFETY: a live buffer.
    let (base, width) = unsafe { (buffer.GetGPUVirtualAddress(), buffer.GetDesc().Width) };
    let Some(offset) = gpu.checked_sub(base).filter(|&o| o < width && crate::port_cbv::raw_ok(o)) else {
        return false;
    };
    let room = width - offset;
    let cbv = if gpu.is_multiple_of(256) && room >= 256 {
        D3D12_CONSTANT_BUFFER_VIEW_DESC {
            BufferLocation: gpu,
            SizeInBytes: constant_bytes(size).min((room & !255) as u32),
        }
    } else {
        D3D12_CONSTANT_BUFFER_VIEW_DESC::default()
    };
    let bytes = u64::from(constant_bytes(size)).min(room) & !3;
    // SAFETY: slots of our heaps; the ranges lie in the live buffer.
    unsafe {
        host.device.CreateConstantBufferView(Some(&cbv), at);
        if let Some(twin) = twin {
            let raw = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV {
                        FirstElement: offset / 4,
                        NumElements: (bytes / 4) as u32,
                        StructureByteStride: 0,
                        Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                    },
                },
            };
            if bytes == 0 {
                null_buffer_view(twin);
            } else {
                host.device.CreateShaderResourceView(buffer, Some(&raw), twin);
            }
            crate::port_cbv::twinned();
        }
    }
    true
}

/// Makes the host descriptor for `view` at `at`: the host resource it
/// views, or `None` if it cannot.
fn make(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<Kept> {
    make_twinned(view, at, None)
}

/// Whether `view` is a sampler's, asked where a slot of a heap of views is
/// about to be made from it (`place`: on which path), and said in the log
/// (the first 16 times, then at each doubling).
///
/// Why it is asked: the title's heap of views lies in its frame allocator's
/// memory, and a slot of it can hold the record of a sampler (left there
/// from an earlier use of the memory, or put there by the title: which is
/// not known). Nothing else tells a record's kind from its heap's, and
/// [`make_twinned`] calls `CreateSampler` at whatever slot it is given.
///
/// What that does in a heap of views: D3D12 allows `CreateSampler` only at
/// a slot of a sampler heap. On the AMD driver (RX 9070 XT; as read from a
/// crash dump, not from the driver's source) a CPU handle of a heap the
/// card does not see points at a 32-byte entry that begins with the address
/// of the descriptor's bytes, and `CreateSampler` writes its 16 bytes of
/// sampler state over that entry. The `CopyDescriptorsSimple` that then
/// takes the slot to the heap the card sees reads the state as an address
/// and faults inside the driver (amdxc64.dll+0x361d946, a read of
/// 0xffffffffffffffff, on a `victory-views` thread; the bad entry held
/// `0180000008000800 8000000028f00000` between sound neighbours, and its
/// first qword was the pointer the driver followed). That was 17 of the 48
/// crashes in one machine's log.
///
/// What is done: such a slot is not made and gets a null view, as one the
/// host cannot make. A sampler is never read through a slot of a heap of
/// views, so nothing drawn changes. With the check at the four places that
/// make a view slot from a record, that log's next eleven hours hold other
/// crashes and none of this kind.
fn sampler_in_views(view: &View, place: &'static str) -> bool {
    if !matches!(view, View::Sampler(_) | View::ConsoleSampler(_)) {
        return false;
    }
    static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seen = SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if seen <= 16 || seen.is_power_of_two() {
        tracing::warn!(seen, place, "a sampler's record in a heap of views: a null view there instead");
    }
    true
}

/// [`make_twinned`], lending the host resource to `keep` without cloning for
/// direct constant buffer views (`View::Constant`) so translating threads skip
/// cross-core COM `AddRef`/`Release` on the shared constant-ring buffer when
/// the slot already holds it.
fn make_twinned_keep(
    view: &View,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
    keep: &mut dyn FnMut(KeepIt<'_>),
) -> bool {
    if let &View::Constant(address, size) = view {
        let Some(host) = host() else { return false };
        let device = &host.device;
        return crate::shadow::find_with(address, u64::from(size), |shadow| {
            let gpu = shadow.gpu(address);
            if crate::port_cbv::on() {
                if !constant_twinned(&shadow.buffer, gpu, size, at, twin) {
                    return false;
                }
                keep(KeepIt::Lent(Some(&shadow.buffer)));
                return true;
            }
            if gpu % 256 != 0 {
                once!(
                    address = format_args!("{address:#x}"),
                    "constant buffer not 256-byte aligned on the host"
                );
                return false;
            }
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
                BufferLocation: gpu,
                SizeInBytes: constant_bytes(size),
            };
            // SAFETY: slots of our heap; the range lies in the host copy.
            unsafe {
                device.CreateConstantBufferView(Some(&desc), at);
                if let Some(twin) = twin {
                    device.CreateConstantBufferView(Some(&desc), twin);
                }
            }
            keep(KeepIt::Lent(Some(&shadow.buffer)));
            true
        })
        .unwrap_or(false);
    }
    match make_twinned(view, at, twin) {
        Some(kept) => {
            keep(KeepIt::Owned(kept));
            true
        }
        None => false,
    }
}

/// [`make`]; `twin`: where the raw twin of a buffer view goes
/// ([`raw_twins`]; a constant buffer's is the same view again, other views
/// have none).
fn make_twinned(
    view: &View,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
) -> Option<Kept> {
    let host = host()?;
    let device = &host.device;
    match view {
        // (The copy lent where this thread holds it, `crate::shadow::find_with`.)
        &View::Constant(address, size) => crate::shadow::find_with(address, u64::from(size), |shadow| {
            let gpu = shadow.gpu(address);
            if crate::port_cbv::on() {
                // Renderer port 5: shaders read constant buffers as raw bytes
                // through the twin; a constant buffer view there would be read
                // raw, with no end on AMD.
                return constant_twinned(&shadow.buffer, gpu, size, at, twin).then(|| Some(shadow.buffer.clone()));
            }
            if gpu % 256 != 0 {
                once!(
                    address = format_args!("{address:#x}"),
                    "constant buffer not 256-byte aligned on the host"
                );
                return None;
            }
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
                BufferLocation: gpu,
                SizeInBytes: constant_bytes(size),
            };
            // SAFETY: slots of our heap; the range lies in the host copy.
            unsafe {
                device.CreateConstantBufferView(Some(&desc), at);
                if let Some(twin) = twin {
                    device.CreateConstantBufferView(Some(&desc), twin);
                }
            }
            Some(Some(shadow.buffer.clone()))
        })
        .flatten(),
        View::Shader(resource, desc) => {
            let resource = *resource as crate::object::This;
            let direct_source = crate::resource::direct_alias_of(resource);
            let view_resource = direct_source.unwrap_or(resource);
            if let Some(copy) = crate::resource::host_copy(view_resource) {
                let texture = &copy.texture;
                let cast_r9g9b9e5 = direct_source.is_some();
                // The title's views of textures with a stencil plane, as it
                // describes them (format, dimension, component mapping, a
                // pad, then first level, levels, plane): each distinct one
                // once. They say how its shaders read the stencil plane
                // (the lighting takes each pixel's material class and its
                // "inside a room" bit from it).
                #[cfg(feature = "diagnostics")]
                {
                    // SAFETY: a live resource.
                    let own = unsafe { texture.GetDesc() }.Format.0;
                    if matches!(own, 19..=22 | 44..=47) {
                        static SEEN: Mutex<Vec<(i32, Option<[u32; 10]>)>> = Mutex::new(Vec::new());
                        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                        if seen.len() < 64 && !seen.contains(&(own, *desc)) {
                            seen.push((own, *desc));
                            tracing::info!(
                                ?resource,
                                texture_format = own,
                                view = ?desc,
                                "shader view of a depth-stencil texture"
                            );
                        }
                    }
                }
                let mut desc = desc.as_ref().map(srv_desc);
                if cast_r9g9b9e5 {
                    match &mut desc {
                        Some(d) => {
                            if d.Format.0 == 0 {
                                d.Format = DXGI_FORMAT_R9G9B9E5_SHAREDEXP;
                            }
                        }
                        None => {
                            // SAFETY: a live resource.
                            let own = unsafe { texture.GetDesc() };
                            let mut whole = D3D12_SHADER_RESOURCE_VIEW_DESC {
                                Format: DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
                                Shader4ComponentMapping: 5768,
                                ..Default::default()
                            };
                            if own.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
                                whole.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
                                whole.Anonymous = D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                                    Texture3D: D3D12_TEX3D_SRV {
                                        MostDetailedMip: 0,
                                        MipLevels: u32::MAX,
                                        ResourceMinLODClamp: 0.0,
                                    },
                                };
                            } else if own.DepthOrArraySize > 1 {
                                whole.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
                                whole.Anonymous = D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                                    Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                                        MostDetailedMip: 0,
                                        MipLevels: u32::MAX,
                                        FirstArraySlice: 0,
                                        ArraySize: u32::from(own.DepthOrArraySize),
                                        PlaneSlice: 0,
                                        ResourceMinLODClamp: 0.0,
                                    },
                                };
                            } else {
                                whole.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
                                whole.Anonymous = D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                                    Texture2D: D3D12_TEX2D_SRV {
                                        MostDetailedMip: 0,
                                        MipLevels: u32::MAX,
                                        PlaneSlice: 0,
                                        ResourceMinLODClamp: 0.0,
                                    },
                                };
                            }
                            desc = Some(whole);
                        }
                    }
                }
                if !fits(texture, desc.as_mut().map(|d| &mut d.Format), false, cast_r9g9b9e5) {
                    return None;
                }
                // Cube array views: the translator reads them as cube arrays
                // where the code shows one (`victory_shader` `emit/cube.rs`,
                // `VICTORY_CUBE_ARRAYS`; before, as a 2D array through this
                // cube array view, reading cube 0 and a face it did not know).
                // Each distinct shape said once (the first 32), with how many
                // such views were made: whether the title has any.
                #[cfg(feature = "diagnostics")]
                if let Some(d) = desc.as_ref().filter(|d| d.ViewDimension == D3D12_SRV_DIMENSION_TEXTURECUBEARRAY) {
                    static SEEN: Mutex<Vec<(u32, u32, u32)>> = Mutex::new(Vec::new());
                    static MADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                    let n = MADE.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                    // SAFETY: the member its dimension says.
                    let a = unsafe { d.Anonymous.TextureCubeArray };
                    // SAFETY: a live resource.
                    let slices = u32::from(unsafe { texture.GetDesc() }.DepthOrArraySize);
                    let shape = (a.First2DArrayFace, a.NumCubes, slices);
                    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                    if (seen.len() < 32 && !seen.contains(&shape)) || n.is_power_of_two() {
                        if !seen.contains(&shape) {
                            seen.push(shape);
                        }
                        tracing::info!(
                            made = n,
                            first_face = a.First2DArrayFace,
                            cubes = a.NumCubes,
                            slices,
                            levels = a.MipLevels,
                            "a cube array view (shaders read cube 0 of it: the translator takes cube arrays as cubes)"
                        );
                    }
                }
                // Levels on demand (`crate::tiles`): a texture made level by
                // level is shown from the first level that is the title's
                // and has memory, if the title's view starts before it (a
                // level without memory reads zeros: a black texture). The
                // title's own view mostly starts there already.
                // Levels on demand (`crate::tiles`) and partly mapped placed
                // textures (`VICTORY_PARTLY_CLAMP`): clamp to whichever starts
                // at a coarser level so unmapped levels do not read as black.
                let first = crate::resource::first_shown(resource)
                    .unwrap_or(0)
                    .max(crate::resource::partly_shown(resource));
                if first > 0 {
                    // SAFETY: a live resource.
                    let own = unsafe { texture.GetDesc() };
                    // The texture's own view (the title gave none): all of it.
                    let whole = D3D12_SHADER_RESOURCE_VIEW_DESC {
                        Format: own.Format,
                        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        Shader4ComponentMapping: 5768,
                        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                            Texture2D: D3D12_TEX2D_SRV {
                                MostDetailedMip: 0,
                                MipLevels: u32::MAX,
                                PlaneSlice: 0,
                                ResourceMinLODClamp: 0.0,
                            },
                        },
                    };
                    crate::tiles::show_from(
                        desc.get_or_insert(whole),
                        first,
                        u32::from(own.MipLevels) + copy.base,
                    );
                }
                if copy.base > 0
                    && let Some(desc) = &mut desc
                {
                    // SAFETY: a live resource.
                    let own_mips = u32::from(unsafe { texture.GetDesc() }.MipLevels);
                    from_base(desc, copy.base, own_mips);
                }
                // Made whole from the store: all its levels.
                let prefilled = copy.prefilled.load(std::sync::atomic::Ordering::Relaxed);
                if prefilled > 0
                    && let Some(desc) = &mut desc
                {
                    show_prefilled(desc, prefilled);
                }
                // SAFETY: a live texture and a slot of our heap.
                unsafe {
                    device.CreateShaderResourceView(
                        texture,
                        desc.as_ref().map(std::ptr::from_ref),
                        at,
                    )
                };
                Some(Some(texture.clone()))
            } else if let (Some((data, len)), Some(desc)) =
                (crate::resource::buffer_bytes(resource), desc)
            {
                buffer_srv(data as u64, len, srv_desc(desc), at, twin)
            } else {
                None
            }
        }
        View::Unordered(resource, _counter, desc) => {
            let resource = *resource as crate::object::This;
            let Some(texture) = crate::resource::host_resource(resource) else {
                return match (crate::resource::buffer_bytes(resource), desc) {
                    (Some((data, len)), Some(desc)) => {
                        buffer_uav(data as u64, len, uav_desc(desc), at, twin)
                    }
                    _ => None,
                };
            };
            // The first such views of depth textures are logged as the
            // title describes them (format, dimension, then mip, slices and
            // plane): they say which planes shaders write, and as what.
            if crate::resource::depth_and_unordered(resource) {
                static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 512 {
                    tracing::info!(
                        ?resource,
                        view = ?desc,
                        "unordered access view of a depth texture"
                    );
                }
            }
            let mut desc = desc.as_ref().map(uav_desc);
            // A depth texture's unordered access is its colour twin's: the
            // host gives a depth texture none.
            let twin = crate::resource::twin_resource(resource)
                .and_then(|twin| Some((twin, twin_uav(twin, desc.as_ref())?)))
                // A view of the depth plane of a texture with a stencil
                // plane: of that plane's own twin.
                .or_else(|| {
                    let twin = crate::resource::twin_plane_resource(resource)?;
                    Some((twin, twin_uav(twin, desc.as_ref())?))
                });
            let texture = match twin {
                Some((twin, view)) => {
                    desc = Some(view);
                    twin
                }
                None => texture,
            };
            if !fits(texture, desc.as_mut().map(|d| &mut d.Format), true, false) {
                return None;
            }
            // SAFETY: a live texture and a slot of our heap.
            unsafe {
                device.CreateUnorderedAccessView(
                    texture,
                    None::<&ID3D12Resource>,
                    desc.as_ref().map(std::ptr::from_ref),
                    at,
                )
            };
            Some(Some(texture.clone()))
        }
        View::Sampler(words) => {
            // SAFETY: 13 words in the host's layout.
            let desc = unsafe {
                std::ptr::from_ref(words)
                    .cast::<D3D12_SAMPLER_DESC>()
                    .read_unaligned()
            };
            // SAFETY: a slot of our sampler heap.
            unsafe { device.CreateSampler(&desc, at) };
            Some(None)
        }
        View::ConsoleSampler(words) => {
            let desc = crate::sampler::console(words);
            // SAFETY: a slot of our sampler heap.
            unsafe { device.CreateSampler(&desc, at) };
            Some(None)
        }
        View::Placed(unordered, resource, desc) => {
            if let Some(view) = placed_texture(view) {
                return make(&view, at);
            }
            const BUFFER: u32 = 1;
            if resource[0] != BUFFER {
                // shortcut: unordered access to a texture the title placed
                // itself is not mirrored; give it a resource as shader
                // views of such textures get when a dispatch writes one.
                // Each texture is said once (the first 64), with how many times
                // such a view was asked for so far: what shaders write through
                // them is lost.
                static SAID: Mutex<std::collections::BTreeSet<u64>> = Mutex::new(std::collections::BTreeSet::new());
                static TIMES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                let at = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                // A shader view of a streamed texture made before the
                // texture has memory (address 0: image +0x144ecc8f0 gives
                // the texture's pointer, not set yet): null until the title
                // writes the slot again when its levels stream in (+0x144ecc510),
                // which is mirrored then. Not a write lost: counted quietly.
                if !*unordered && at == 0 {
                    static EARLY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                    let n = EARLY.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                    if n.is_power_of_two() {
                        tracing::debug!(n, "placed texture views made before their texture's memory (null until the title writes them again)");
                    }
                    return None;
                }
                let times = TIMES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
                if (said.len() < 64 && said.insert(at)) || times.is_power_of_two() {
                    tracing::warn!(
                        address = format_args!("{at:#x}"),
                        times,
                        "placed {} texture view not mirrored (null{}): resource {resource:?}, view {:?}",
                        if *unordered { "unordered" } else { "shader" },
                        if *unordered { ": writes through it are lost" } else { "" },
                        &desc[..10]
                    );
                }
                return None;
            }
            // The resource description's width, after the alignment.
            let len = u64::from(resource[4]) | u64::from(resource[5]) << 32;
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            let words: &[u32; 10] = desc[..10].try_into().unwrap_or(&[0; 10]);
            // A description without a width whose view has elements: the
            // view's own range is the buffer ([`placed_width`]).
            let len = if len == 0 { placed_width(view) } else { len };
            // An empty title buffer: nothing to view, and no host copy to
            // look for (#70: such views were in flight at device removals).
            if len == 0 {
                return None;
            }
            if *unordered {
                buffer_uav(address, len, uav_desc(words), at, twin)
            } else {
                buffer_srv(address, len, srv_desc(words), at, twin)
            }
        }
    }
}

/// The view `desc` of a host copy whose levels below `levels` the store
/// filled (`crate::texstore`): from level 0, if it showed from one of them.
fn show_prefilled(desc: &mut D3D12_SHADER_RESOURCE_VIEW_DESC, levels: u32) {
    if desc.ViewDimension != D3D12_SRV_DIMENSION_TEXTURE2D {
        return;
    }
    // SAFETY: the member its dimension says.
    let t = unsafe { &mut desc.Anonymous.Texture2D };
    if t.MostDetailedMip == 0 || t.MostDetailedMip > levels {
        return;
    }
    if t.MipLevels != u32::MAX {
        t.MipLevels += t.MostDetailedMip;
    }
    t.MostDetailedMip = 0;
    t.ResourceMinLODClamp = 0.0;
}

/// The view `desc` of a texture, of a host copy of its levels from `base`
/// on (`crate::resource::held_only`). What it shows of larger ones, if any,
/// is left out.
fn from_base(desc: &mut D3D12_SHADER_RESOURCE_VIEW_DESC, base: u32, own_mips: u32) {
    let clamp_mips = |most: &mut u32, levels: &mut u32, lod: &mut f32| {
        let lost = base.saturating_sub(*most);
        *most = most.saturating_sub(base);
        if own_mips > 0 {
            *most = (*most).min(own_mips - 1);
        }
        if *levels != u32::MAX {
            *levels = levels.saturating_sub(lost).max(1);
            if own_mips > 0 {
                *levels = (*levels).min(own_mips.saturating_sub(*most)).max(1);
            }
        }
        *lod = (*lod - base as f32).max(0.0);
    };
    match desc.ViewDimension {
        D3D12_SRV_DIMENSION_TEXTURE2D => {
            // SAFETY: the member its dimension says.
            let t = unsafe { &mut desc.Anonymous.Texture2D };
            clamp_mips(&mut t.MostDetailedMip, &mut t.MipLevels, &mut t.ResourceMinLODClamp);
        }
        D3D12_SRV_DIMENSION_TEXTURE2DARRAY => {
            // SAFETY: the member its dimension says.
            let t = unsafe { &mut desc.Anonymous.Texture2DArray };
            clamp_mips(&mut t.MostDetailedMip, &mut t.MipLevels, &mut t.ResourceMinLODClamp);
        }
        _ => {}
    }
}

/// Writes of a slot with another view of the placed texture it showed,
/// since the start: the slot kept showing the old view.
pub(crate) static KEPT_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether a slot written with another view of the placed texture it
/// shows keeps showing the old one until the new is made;
/// `VICTORY_KEEP_VIEWS=0` makes it null at once, as before.
fn keep_views() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KEEP_VIEWS").is_none_or(|v| v != "0"))
}

/// What the texture view a slot is written with has to do with the one it
/// shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kin {
    /// A view of the same placed texture ([`same_placed_texture`]).
    Same,
    /// A texture of the same description placed elsewhere (moved, or one of
    /// its kind).
    Moved,
    /// One of the same format and shape in another size: the same texture
    /// with more or fewer levels, as a title streams it.
    Sized,
    /// A view of the same dimension, of another texture.
    Other,
    /// A view no shader that reads the one can read.
    None,
}

impl Kin {
    /// Whether the slot goes on showing what it shows, by [`keep_shown`].
    fn kept(self, keep: u8) -> bool {
        match self {
            Kin::Same => true,
            Kin::Moved | Kin::Sized => keep >= 1,
            Kin::Other => keep >= 2,
            Kin::None => false,
        }
    }
}

/// [`Kin`] of the view `old`, which a slot shows, and `new`.
fn kin(old: &View, new: &View) -> Kin {
    if same_placed_texture(old, new) {
        return Kin::Same;
    }
    if let (View::Placed(false, a, from), View::Placed(false, b, to)) = (old, new) {
        if a[0] == 1 || b[0] == 1 || from[1] != to[1] {
            return Kin::None;
        }
        // (Width, 64 bits, height, depth and levels, format: words 4 to 8.)
        if a[0] == b[0] && a[2..13] == b[2..13] {
            return Kin::Moved;
        }
        let (wide, high) = ([a[4], b[4]].map(u64::from), [a[6], b[6]].map(u64::from));
        let fmt_a = if from[0] != 0 { from[0] } else { a[8] };
        let fmt_b = if to[0] != 0 { to[0] } else { b[8] };
        return if fmt_a == fmt_b && a[0] == b[0] && wide[0] * high[1] == wide[1] * high[0] {
            Kin::Sized
        } else {
            Kin::Other
        };
    }
    let dimension = |view: &View| match view {
        View::Placed(false, resource, desc) if resource[0] != 1 => desc[1],
        View::Shader(r, Some(desc)) if crate::resource::buffer_bytes(*r as crate::object::This).is_none() => desc[1],
        _ => 0,
    };
    match (dimension(old), dimension(new)) {
        (0, _) | (_, 0) => Kin::None,
        (a, b) if a == b => Kin::Other,
        _ => Kin::None,
    }
}

/// Whether a slot that is written with a view of another texture goes on
/// showing the one it shows until the new one is made and its upload has run
/// (`VICTORY_KEEP_SHOWN`): 0: never, it reads as zeros, then as the neutral
/// texture; 1: one of the same kind in another place or size; 2: any of the
/// same dimension.
fn keep_shown() -> u8 {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_KEEP_SHOWN") {
        return if on { 2 } else { 0 };
    }
    static KEEP: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *KEEP.get_or_init(|| std::env::var("VICTORY_KEEP_SHOWN").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1))
}

/// Slots that showed a texture and were written with a view of another,
/// since the start, by [`Kin`] (moved, sized, other, none), and those of
/// them that kept what they showed.
static REWRITTEN: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

fn rewritten(kin: Kin, kept: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    let class = match kin {
        Kin::Moved | Kin::Same => 0,
        Kin::Sized => 1,
        Kin::Other => 2,
        Kin::None => 3,
    };
    REWRITTEN[class].fetch_add(1, Relaxed);
    REWRITTEN[4].fetch_add(u64::from(kept), Relaxed);
    let n: u64 = REWRITTEN[..4].iter().map(|n| n.load(Relaxed)).sum();
    if n.is_multiple_of(5000) {
        tracing::info!(
            "slots that showed a texture and were written with another, since the start: {} of the same kind elsewhere, {} of another size, {} others, {} of another dimension; {} of them kept what they showed meanwhile (VICTORY_KEEP_SHOWN)",
            REWRITTEN[0].load(Relaxed),
            REWRITTEN[1].load(Relaxed),
            REWRITTEN[2].load(Relaxed),
            REWRITTEN[3].load(Relaxed),
            REWRITTEN[4].load(Relaxed)
        );
    }
}

/// Diagnostics: whether a texture that a slot showed until its new one came
/// holds the new one's bytes (the title moved it), by the bytes their host
/// copies were filled from: equal, different, not known.
#[cfg(feature = "diagnostics")]
fn same_bytes(old: u64, new: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    static SEEN: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];
    let view = |key: u64| view_at(key as u32, (key >> 32) as u32);
    let (Some(old), Some(new)) = (view(old), view(new)) else {
        return;
    };
    let held = |view: &View| {
        let View::Placed(false, resource, desc) = view else {
            return None;
        };
        let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
        crate::resource::texture_held(crate::resource::texture_at_made(address, resource)?)
    };
    let class = match kin(&old, &new) {
        Kin::Moved => 0,
        Kin::Same | Kin::None => return,
        _ => 3,
    };
    let which = match (held(&old), held(&new)) {
        (Some(a), Some(b)) if a == b => 0,
        (Some(a), Some(b)) if a.0 == b.0 => 1,
        _ => 2,
    };
    SEEN[class + which].fetch_add(1, Relaxed);
    let n: u64 = SEEN.iter().map(|n| n.load(Relaxed)).sum();
    if n.is_multiple_of(1000) {
        let seen: Vec<u64> = SEEN.iter().map(|n| n.load(Relaxed)).collect();
        tracing::info!(
            "slots that went on showing another texture until the new one came, since the start: of one of the same kind elsewhere {} had the new one's bytes, {} others, {} not known; of others {}, {}, {}",
            seen[0], seen[1], seen[2], seen[3], seen[4], seen[5]
        );
    }
}

/// For `crate::popwatch`, since the start: slots made null as they were
/// written with another texture, such that kept the old one, slots given the
/// neutral texture, slots made null as their memory was another's.
#[cfg(feature = "diagnostics")]
pub(crate) fn pop_causes() -> [u64; 4] {
    use std::sync::atomic::Ordering::Relaxed;
    let all: u64 = REWRITTEN[..4].iter().map(|n| n.load(Relaxed)).sum();
    let kept = REWRITTEN[4].load(Relaxed);
    [all.saturating_sub(kept), kept, LATE[3].load(Relaxed), STALE[0].load(Relaxed)]
}

/// Whether a slot already made from its record is told so without the lock
/// (`VICTORY_QUICK_MIRROR=0`: with it, as before).
const fn quick_mirror() -> bool {
    true
}

/// The records last seen of a heap, held ([`HostHeap::copied_begin`]).
pub(crate) struct Copied<'a> {
    at: *mut u8,
    len: usize,
    step: usize,
    _held: std::sync::MutexGuard<'a, Vec<u8>>,
}

// SAFETY: the bytes are reached through `changes` alone, whose callers take
// parts apart from one another; the guard stays with the thread that has it.
unsafe impl Sync for Copied<'_> {}

impl Copied<'_> {
    /// The slots of `records` (as the title has them now, from slot `first`
    /// on) that are not the ones last seen, which they are from here on.
    /// (`records`: as the caller read them, through the kernel, which fails on
    /// a page the title unmapped meanwhile where a read in place would fault:
    /// the title unmaps heap pages too.)
    ///
    /// # Safety
    /// No other call beside this one has any of these slots.
    pub(crate) unsafe fn changes(&self, first: u32, records: &[u8], out: &mut Vec<u32>) {
        let at = first as usize * self.step;
        let end = (at + records.len()).min(self.len);
        if at >= end {
            return;
        }
        // SAFETY: within the records held; the caller's slots alone.
        let last = unsafe { std::slice::from_raw_parts_mut(self.at.add(at), end - at) };
        changed_records(last, &records[..end - at], self.step, first, out);
    }

    /// As [`Copied::changes`] for the `count` records of title memory at
    /// `title` (slot `first` on), 32 bytes each, read where they are, each
    /// once ([`crate::safecopy::changed`]); `bits` is room. False when a page
    /// of them could not be read: those before it are done, the others
    /// stay as last seen.
    ///
    /// # Safety
    /// As [`Copied::changes`]; `title` is title memory (read by a copy that
    /// fails where a page is not there).
    pub(crate) unsafe fn changes_in_place(&self, first: u32, title: *const u8, count: usize, bits: &mut Vec<u64>, out: &mut Vec<u32>) -> bool {
        let at = first as usize * self.step;
        let count = count.min(self.len.saturating_sub(at) / 32);
        if self.step != 32 || count == 0 {
            return true;
        }
        bits.clear();
        bits.resize(count.div_ceil(64), 0);
        // SAFETY: within the records held; the caller's slots alone.
        let whole = unsafe { crate::safecopy::changed(title, self.at.add(at), count, bits) };
        for (n, &word) in bits.iter().enumerate() {
            let mut word = word;
            while word != 0 {
                out.push(first + (n * 64) as u32 + word.trailing_zeros());
                word &= word - 1;
            }
        }
        whole
    }

    /// The `count` records last seen from slot `first` on (fewer where the
    /// heap ends).
    ///
    /// # Safety
    /// As [`Copied::changes`]: no other call beside this one has any of
    /// these slots.
    pub(crate) unsafe fn seen(&self, first: u32, count: usize) -> &[u8] {
        let at = (first as usize * self.step).min(self.len);
        let len = (count * self.step).min(self.len - at);
        // SAFETY: within the records held; the caller's slots alone.
        unsafe { std::slice::from_raw_parts(self.at.add(at), len) }
    }
}

/// The records (`step` bytes each, the first is slot `first`) that differ
/// between `last` and `records` (of one length) go into `out` and `last`.
/// Most of a changed page is as it was: it is looked at sixteen records at a
/// time.
///
/// A slot whose record is the same as before ([`RECORD_HEAD`] bytes: the tag
/// and the two words that name the view) and only changed behind it is not
/// a changed record ([`record_tails`]): the title's frame allocator hands out
/// table memory, 8- and 16-byte list nodes and constants from one range, and
/// those land over the unused tail of a stale record (renderer port 2's
/// fallback took them for records no store told of, 150-270 a frame, and made
/// each again). Its view is the one already made for it.
fn changed_records(last: &mut [u8], records: &[u8], step: usize, first: u32, out: &mut Vec<u32>) {
    const AT_A_TIME: usize = 16;
    let tails = record_tails() && step >= RECORD_HEAD;
    let tag = VIEW_TAG.to_le_bytes();
    let mut kept = 0u64;
    let block = AT_A_TIME * step;
    for (b, (old, new)) in last.chunks_mut(block).zip(records.chunks(block)).enumerate() {
        if old == new {
            continue;
        }
        for (n, (old, new)) in old.chunks_exact_mut(step).zip(new.chunks_exact(step)).enumerate() {
            if old != new {
                let same_record = tails && old[..4] == tag && old[..RECORD_HEAD] == new[..RECORD_HEAD];
                old.copy_from_slice(new);
                if same_record {
                    kept += 1;
                    continue;
                }
                out.push(first + (b * AT_A_TIME + n) as u32);
            }
        }
    }
    if kept > 0 {
        RECORD_TAILS.fetch_add(kept, std::sync::atomic::Ordering::Relaxed);
    }
}

/// The bytes of a slot that are its record: the tag, then the two words
/// (`crate::descriptor` `record`).
const RECORD_HEAD: usize = 12;

/// Slots whose record stayed as it was while bytes behind it changed, since
/// [`take_record_tails`] last ran.
static RECORD_TAILS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether a slot changed only behind its record is left alone
/// ([`changed_records`]); `VICTORY_RECORD_TAILS=0`: made again, as before
/// (A/B-able with `VICTORY_AB=<s>,VICTORY_RECORD_TAILS`).
fn record_tails() -> bool {
    crate::toggled!("VICTORY_RECORD_TAILS")
}

/// Slots changed only behind their record since the last call.
pub(crate) fn take_record_tails() -> u64 {
    RECORD_TAILS.swap(0, std::sync::atomic::Ordering::Relaxed)
}

#[cfg(test)]
mod changed_records_tests {
    use super::changed_records;

    #[test]
    fn changed_records_are_those_that_differ_one_by_one() {
        for (step, count) in [(32usize, 128usize), (32, 2048), (16, 77), (32, 5), (32, 17)] {
            let mut seed = 7u64;
            let mut random = move || {
                seed = seed.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
                (seed >> 33) as usize
            };
            let mut last: Vec<u8> = (0..step * count).map(|_| random() as u8).collect();
            let mut now = last.clone();
            let mut differ = Vec::new();
            for slot in 0..count {
                if random() % 9 == 0 {
                    now[slot * step + random() % step] ^= 1 + (random() % 255) as u8;
                    differ.push(1000 + slot as u32);
                }
            }
            let mut out = Vec::new();
            changed_records(&mut last, &now, step, 1000, &mut out);
            assert_eq!(out, differ);
            assert_eq!(last, now);
            out.clear();
            changed_records(&mut last, &now, step, 1000, &mut out);
            assert!(out.is_empty());
        }
    }

    /// A record whose tail is written over (list nodes, constants) is not a
    /// changed record; a changed word of the record is, and so is a slot
    /// that was not a record before.
    #[test]
    fn a_record_changed_only_behind_it_is_not_changed() {
        let tag = super::VIEW_TAG.to_le_bytes();
        let record = |i: u8| {
            let mut slot = [0u8; 32];
            slot[..4].copy_from_slice(&tag);
            slot[4] = i;
            slot[8] = 1;
            slot
        };
        let mut last: Vec<u8> = [record(1), record(2), [7u8; 32], record(4)].concat();
        let mut now = last.clone();
        now[12..32].fill(0xab); // slot 0: tail only
        now[32 + 4] = 9; // slot 1: the record's index
        now[64] = 3; // slot 2: no record before
        now[96 + 20] = 1; // slot 3: tail only
        let mut out = Vec::new();
        changed_records(&mut last, &now, 32, 100, &mut out);
        assert_eq!(out, [101, 102]);
        assert_eq!(last, now, "what was seen is kept whole, tails too");
    }
}

/// Whether both are shader views of one texture the title placed in
/// memory: the same address and the same resource description, whatever
/// part of it each shows.
fn same_placed_texture(a: &View, b: &View) -> bool {
    match (a, b) {
        (View::Placed(false, resource, desc), View::Placed(false, other, other_desc)) => {
            // (Words 1 and 13 are the filler of the description's layout, not
            // part of what a texture is: `crate::resource::texture_at`.)
            let same = |from: usize, to: usize| resource[from..to] == other[from..to];
            resource[0] != 1 && resource[0] == other[0] && same(2, 13) && desc[10..12] == other_desc[10..12]
        }
        _ => false,
    }
}

/// A shader view of a texture the title placed in memory itself, as a view
/// of the resource made for that memory (on first use).
pub(crate) fn placed_texture(view: &View) -> Option<View> {
    const BUFFER: u32 = 1;
    let View::Placed(false, resource, desc) = view else {
        return None;
    };
    if resource[0] == BUFFER {
        return None;
    }
    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    let texture = crate::resource::texture_at(address, resource)?;
    crate::resource::want_level(texture, crate::resource::first_mip(desc));
    Some(View::Shader(texture as usize, desc[..10].try_into().ok()))
}

/// A null view of the kind `view` is, for a slot whose view the host
/// cannot make: unordered access (to a buffer or a 2D texture) or a shader
/// view. Writes to it are dropped, reads give zeros.
fn null_for(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let is_buffer = |r: &usize| crate::resource::buffer_bytes(*r as crate::object::This).is_some();
    // Unordered views: whether a buffer, and the title's view dimension.
    let (buffer, dimension) = match view {
        View::Unordered(r, _, desc) => (
            is_buffer(r) || desc.is_some_and(|d| d[1] == 1),
            desc.map(|d| d[1]),
        ),
        View::Placed(true, resource, desc) => (resource[0] == 1, Some(desc[1])),
        // Shader views of buffers read nothing through a null buffer view:
        // a null 2D view where the shader expects a buffer is a mismatch
        // the hardware does not survive in general (GPU-based validation
        // reports it).
        View::Shader(r, desc) if is_buffer(r) || desc.is_some_and(|d| d[1] == 1) => {
            return null_buffer_view(at);
        }
        View::Placed(false, resource, _) if resource[0] == 1 => return null_buffer_view(at),
        // Textures: a null view of the title's dimension (1D, arrays, 3D,
        // cubes), not always 2D.
        View::Shader(_, Some(desc)) => return null_like(desc, at),
        View::Placed(false, _, desc) => {
            return null_like(desc[..10].try_into().unwrap_or(&[0; 10]), at);
        }
        View::Constant(..) => {
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC::default();
            // SAFETY: a slot of our heap; a zero location makes a null view.
            return unsafe { host.device.CreateConstantBufferView(Some(&desc), at) };
        }
        _ => return null_view(at),
    };
    let desc = if buffer {
        D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            ..Default::default()
        }
    } else {
        null_uav_desc(dimension)
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device.CreateUnorderedAccessView(
            None::<&ID3D12Resource>,
            None::<&ID3D12Resource>,
            Some(&desc),
            at,
        )
    };
}

/// A null texture UAV of the title's view dimension (1D, 1D or 2D arrays,
/// 3D), 2D if it names none: a 2D null view where the shader writes a 3D
/// texture is a mismatch GPU-based validation reports (the world's wind
/// field, CS_CopyWindFieldBeforeUpdateWithSmooth, 2026-11-24).
fn null_uav_desc(dimension: Option<u32>) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_UINT,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        ..Default::default()
    };
    match dimension.map(|d| D3D12_UAV_DIMENSION(d as i32)) {
        Some(D3D12_UAV_DIMENSION_TEXTURE1D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1D;
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE1DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1DARRAY;
            desc.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE2DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE3D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
            desc.Anonymous.Texture3D = D3D12_TEX3D_UAV {
                WSize: u32::MAX,
                ..Default::default()
            };
        }
        _ => {}
    }
    desc
}

/// The null views [`null_view`] (0) and [`null_buffer_view`] (1) make, made
/// once in a heap the card does not see and copied from there
/// (`VICTORY_NULL_COPY`, on; `0`: made each time). 11,000 slots a frame went
/// null on the heap-view threads alone (play-1127-1010), each a view made
/// through the driver (`make_null`, a seventh of `HostHeap::mirror` there).
fn null_made(which: usize) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
    struct Nulls {
        _heap: ID3D12DescriptorHeap,
        at: [D3D12_CPU_DESCRIPTOR_HANDLE; 2],
    }
    // SAFETY: descriptor heaps are free-threaded; the slots are written once,
    // before any copy from them.
    unsafe impl Send for Nulls {}
    // SAFETY: as above.
    unsafe impl Sync for Nulls {}
    static NULLS: std::sync::OnceLock<Option<Nulls>> = std::sync::OnceLock::new();
    NULLS
        .get_or_init(|| {
            if !crate::toggled!("VICTORY_NULL_COPY") {
                return None;
            }
            let host = host()?;
            // SAFETY: plain heap creation and queries.
            unsafe {
                let heap: ID3D12DescriptorHeap = host
                    .device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: 2,
                        ..Default::default()
                    })
                    .ok()?;
                let step = host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
                let start = heap.GetCPUDescriptorHandleForHeapStart().ptr;
                let at = [D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start }, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start + step }];
                null_view_made(at[0]);
                null_buffer_view_made(at[1]);
                Some(Nulls { _heap: heap, at })
            }
        })
        .as_ref()
        .map(|nulls| nulls.at[which])
}

/// Total idle dynamic-slot COM resource references unpinned by
/// [`HostHeap::unpin_free_dynamic_slots`].
static DYN_KEPT_CLEARED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Temporarily marks free slots in `taken[start..end]` that satisfy `pred(index)`
/// as taken, returning coalesced contiguous `(first, len)` runs and the total
/// count claimed. Callers must later clear every returned run back to `false`.
fn claim_free_runs_in(
    taken: &mut [bool],
    start: usize,
    end: usize,
    mut pred: impl FnMut(usize) -> bool,
) -> (Vec<(usize, usize)>, u32) {
    let end = end.min(taken.len());
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut claimed = 0u32;
    for (idx, slot) in taken[start..end].iter_mut().enumerate() {
        if *slot {
            continue;
        }
        let abs = start + idx;
        if pred(abs) {
            *slot = true;
            claimed += 1;
            if let Some(last) = runs.last_mut()
                && last.0 + last.1 == abs
            {
                last.1 += 1;
            } else {
                runs.push((abs, 1));
            }
        }
    }
    (runs, claimed)
}

const NULL_SRV_RUN_LEN: u32 = 256;

/// Pre-created contiguous slab of [`NULL_SRV_RUN_LEN`] raw-buffer null SRVs
/// (`null_made(1)`) in a CPU-only heap so [`HostHeap::unpin_free_dynamic_slots`]
/// clears wide dynamic runs in a single `CopyDescriptorsSimple` call per 256 slots.
fn null_srv_buffer_run() -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
    struct NullRun {
        start: usize,
        _heap: ID3D12DescriptorHeap,
    }
    // SAFETY: CPU descriptor heap handles are read-only once populated.
    unsafe impl Send for NullRun {}
    // SAFETY: as above.
    unsafe impl Sync for NullRun {}
    static RUN: std::sync::OnceLock<Option<NullRun>> = std::sync::OnceLock::new();
    let host = host()?;
    let run = RUN
        .get_or_init(|| {
            let template = null_made(1)?;
            // SAFETY: plain non-shader-visible CPU descriptor heap creation.
            let heap: ID3D12DescriptorHeap = unsafe {
                host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: NULL_SRV_RUN_LEN,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                    NodeMask: 0,
                })
            }
            .ok()?;
            // SAFETY: live heap, plain queries and static template copies.
            let (start, step) = unsafe {
                (
                    heap.GetCPUDescriptorHandleForHeapStart().ptr,
                    host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize,
                )
            };
            for i in 0..NULL_SRV_RUN_LEN as usize {
                let dst = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start + i * step };
                // SAFETY: both handles point into valid CBV_SRV_UAV CPU heaps.
                unsafe {
                    host.device.CopyDescriptorsSimple(
                        1,
                        dst,
                        template,
                        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    );
                }
            }
            Some(NullRun { start, _heap: heap })
        })
        .as_ref()?;
    Some(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: run.start })
}

fn copy_static_null_run(
    host: &crate::host::Host,
    start: D3D12_CPU_DESCRIPTOR_HANDLE,
    step: usize,
    count: u32,
) -> bool {
    let Some(src) = null_srv_buffer_run() else {
        return false;
    };
    let mut done = 0u32;
    while done < count {
        let chunk = (count - done).min(NULL_SRV_RUN_LEN);
        let dst = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: start.ptr + (done as usize) * step,
        };
        // SAFETY: `dst` spans `chunk` valid slots in our CBV_SRV_UAV heap and
        // `src` spans `NULL_SRV_RUN_LEN >= chunk` pre-built null buffer SRVs.
        unsafe {
            host.device.CopyDescriptorsSimple(
                chunk,
                dst,
                src,
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            );
        }
        done += chunk;
    }
    true
}

/// Copies the null view `which` of [`null_made`] to `at`; false if there is
/// none to copy.
fn null_copied(which: usize, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> bool {
    let (Some(from), Some(host)) = (null_made(which), host()) else {
        return false;
    };
    // SAFETY: a slot of a heap the card does not see, and one of ours.
    unsafe { host.device.CopyDescriptorsSimple(1, at, from, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
    true
}

/// A buffer view that reads zeros (raw, as translated shaders mostly read
/// buffers).
fn null_buffer_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    if !null_copied(1, at) {
        null_buffer_view_made(at);
    }
}

/// [`null_buffer_view`], made through the driver.
fn null_buffer_view_made(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                NumElements: 1,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                ..Default::default()
            },
        },
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

/// A texture view that reads zeros with the dimension (and mip and array
/// counts) of the title's description `words`; 2D if it names none.
fn null_like(words: &[u32; 10], at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    const TEXTURES: std::ops::RangeInclusive<u32> = 2..=10;
    if !TEXTURES.contains(&words[1]) {
        return null_view(at);
    }
    let Some(host) = host() else { return };
    // One mip, one slice or cube, plane 0: fields a null view still checks.
    let mut w = [0u32; 10];
    w[1] = words[1];
    match words[1] {
        6 => {}
        7 => w[5] = 1,
        3 | 5 | 10 => (w[5], w[7]) = (1, 1),
        _ => w[5] = 1,
    }
    let mut desc = srv_desc(&w);
    desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

/// A view that reads zeros, for slots whose view the host cannot make.
/// shortcut: slots with no view at all (kind unknown) get this null 2D
/// view; null buffer views there did not stop the world's low-address
/// page faults (2026-11-24, run w10), so they are not the cause.
fn null_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    if !null_copied(0, at) {
        null_view_made(at);
    }
}

/// [`null_view`], made through the driver.
fn null_view_made(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MipLevels: 1,
                ..Default::default()
            },
        },
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

#[cfg(test)]
mod tests;

mod templates;
pub(crate) use templates::*;
