//! Descriptor heaps: zeroed memory, with handles that are plain addresses
//! (CPU and GPU alike, as on the console).
//!
//! Descriptor sizes: views 32 bytes and samplers 16, the size of RDNA 2's
//! image and sampler descriptors, so a title that copies descriptors itself
//! moves whole ones. Render target and depth views are ours alone; 128 bytes
//! leaves room for whatever stride a title assumes.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use crate::object::{self, DESCRIPTOR_HEAP, E_INVALIDARG, HRESULT, Iid, Object, Table, This, guid};
use crate::resource::{Memory, PAGEABLE_IIDS};

#[cfg(windows)]
pub(crate) mod host;

const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x8efb471d,
        0x616c,
        0x4f49,
        [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    kind: u32,
    count: u32,
    flags: u32,
    nodes: u32,
}

/// Newer titles (the title) pass the description followed by
/// memory of their own for the descriptors: an address and its size in
/// bytes, or a null address to have the heap allocate (inferred from the
/// title's call sites; older titles pass the plain description).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Placement {
    address: u64,
    size: u64,
}

#[repr(C)]
pub(crate) struct Heap {
    object: Object,
    desc: HeapDesc,
    /// The first descriptor: in `memory`, or in the title's own memory.
    pub(crate) start: u64,
    memory: Option<Memory>,
    /// Shader-visible view and sampler heaps get a host heap with the same
    /// descriptor order when a draw first uses them (decision 0007, step
    /// 3); slots written before wait in `pending`.
    #[cfg(windows)]
    host: std::sync::OnceLock<Option<host::HostHeap>>,
    #[cfg(windows)]
    pending: std::sync::Mutex<Vec<u32>>,
    /// Changed pages of a placed shader-visible heap. Some titles copy
    /// descriptor records into it as bytes, without a descriptor API call.
    #[cfg(windows)]
    written: Option<crate::watch::Tracked>,
}

pub(crate) fn heap<'a>(this: This) -> &'a Heap {
    // SAFETY: called from descriptor heap methods only.
    unsafe { &*this.cast::<Heap>() }
}

impl Heap {
    /// Whether this is a sampler heap.
    pub(crate) fn samplers(&self) -> bool {
        self.desc.kind == SAMPLERS
    }

    /// The host heap, made on first use from what the title wrote so far.
    /// Made late because a host view heap the size of the title's
    /// costs over 100 MB of commit, which its boot needs for its page pool.
    #[cfg(windows)]
    pub(crate) fn host(&self) -> Option<&host::HostHeap> {
        if let Some(h) = self.host.get() {
            return h.as_ref();
        }
        if self.desc.flags & SHADER_VISIBLE == 0 || !matches!(self.desc.kind, VIEWS_KIND | SAMPLERS)
        {
            return None;
        }
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        // A recorder can take the fast path as soon as the OnceLock is
        // initialized. Publish only after replaying the queued writes.
        self.host
            .get_or_init(|| {
                let step = u64::from(increment(self.desc.kind)?);
                let h = host::HostHeap::new(self.samplers(), self.desc.count)?;
                for i in pending.drain(..) {
                    h.mirror(i, self.start + u64::from(i) * step, false);
                }
                Some(h)
            })
            .as_ref()
    }

    /// The handle of descriptor `index` of this heap.
    #[cfg(windows)]
    #[inline]
    pub(crate) fn handle(&self, index: u32) -> Option<u64> {
        let shift = increment_shift(self.desc.kind)?;
        (index < self.desc.count).then(|| self.start + (u64::from(index) << shift))
    }

    /// The descriptor index of `handle` in this heap, if it lies in it.
    #[inline]
    pub(crate) fn index(&self, handle: u64) -> Option<u32> {
        let shift = increment_shift(self.desc.kind)?;
        let at = handle.checked_sub(self.start)?;
        let index = at >> shift;
        (index < u64::from(self.desc.count)).then_some(index as u32)
    }
}

const VIEWS_KIND: u32 = 0;
const SAMPLERS: u32 = 1;
const SHADER_VISIBLE: u32 = 1;

/// Shader-visible heaps by address range, for mirroring descriptor writes:
/// start, end, heap.
#[cfg(windows)]
///
/// Held shared while a heap found here is used (by every thread that writes
/// descriptors, and by [`sync_heaps`]), alone only where heaps come and go.
static SHADER_HEAPS: std::sync::RwLock<Vec<(u64, u64, usize)>> = std::sync::RwLock::new(Vec::new());

/// Makes the host descriptor for what the title wrote at `handle`, if it
/// is in a shader-visible heap. Keeps `SHADER_HEAPS` locked for the duration
/// so `Heap::drop` cannot free the heap concurrently.
#[cfg(windows)]
fn mirror(handle: u64) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let Some(&(_, _, at)) = heaps
        .iter()
        .find(|&&(start, end, _)| (start..end).contains(&handle))
    else {
        return;
    };
    // SAFETY: registered heaps stay alive until `Heap::drop`, which takes
    // the `SHADER_HEAPS` lock we hold here.
    let heap = unsafe { &*(at as *const Heap) };
    let Some(index) = heap.index(handle) else {
        return;
    };
    // Renderer port #2: its record is looked at again with the title's own.
    crate::port_descriptors::mark(handle);
    let mut pending = heap.pending.lock().unwrap_or_else(|e| e.into_inner());
    match heap.host.get() {
        None => pending.push(index),
        Some(host) => {
            drop(pending);
            if let Some(host) = host {
                host.mirror(index, handle, false);
            }
        }
    }
}

/// Whether [`sync_heaps`] is done (`VICTORY_HEAP_SYNC=0`: not).
#[cfg(windows)]
fn sync_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SYNC").is_none_or(|v| v != "0"))
}

/// Whether a submission's [`sync_heaps`] is done by a thread of its own
/// beside the rest of the preparing (`VICTORY_HEAP_SYNC_ASIDE=0`: in front of
/// it, as before).
///
/// It took 13 ms a frame of the submitting thread (session play-1125-0203:
/// 230 changed heap pages and 470,000 slots in 30 submissions). What it makes
/// are the host heap's descriptors, which the card reads: it has to be done
/// before the lists go to the queue, and nothing of the preparing looks at
/// them (what a draw reads through a table it made itself, when recorded).
#[cfg(windows)]
fn sync_aside() -> bool {
    sync_on()
}

/// How long that thread waits for a submission before it makes a round of its
/// own (`VICTORY_HEAP_SYNC_EARLY=<ms>`, 4 if not given; `0`: none). The title
/// copies its records while it records, and the first submission of a frame
/// found all of them: 8 ms waited for (run cpu-2). A round made meanwhile
/// leaves it those written since.
#[cfg(windows)]
fn sync_early() -> Option<std::time::Duration> {
    static EVERY: std::sync::OnceLock<Option<std::time::Duration>> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| {
        let ms = std::env::var("VICTORY_HEAP_SYNC_EARLY").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(4u64);
        (ms > 0).then(|| std::time::Duration::from_millis(ms))
    })
}

/// The thread's work: rounds asked for, rounds done.
#[cfg(windows)]
static SYNC_ROUNDS: (std::sync::Mutex<(u64, u64)>, std::sync::Condvar) = (std::sync::Mutex::new((0, 0)), std::sync::Condvar::new());

/// [`sync_heaps`], begun; done when it is dropped (with [`sync_aside`]), or
/// when this returns.
#[cfg(windows)]
pub(crate) struct SyncedHeaps(Option<u64>);

#[cfg(windows)]
pub(crate) fn begin_sync_heaps() -> SyncedHeaps {
    if !sync_aside() {
        sync_heaps();
        return SyncedHeaps(None);
    }
    static STARTED: std::sync::Once = std::sync::Once::new();
    static THREAD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    STARTED.call_once(|| {
        let made = std::thread::Builder::new().name("victory-heap-sync".into()).spawn(|| {
            crate::cores::keep_on_fast_cores("victory-heap-sync");
            let rounds = || SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
            /// A round is over, however it ends.
            struct Over;
            impl Drop for Over {
                fn drop(&mut self) {
                    SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner()).1 += 1;
                    SYNC_ROUNDS.1.notify_all();
                }
            }
            // Between the rounds asked for, while submissions come.
            let mut last = std::time::Instant::now();
            loop {
                let mut r = rounds();
                let mut asked = r.0 != r.1;
                while !asked {
                    let Some(every) = sync_early().filter(|_| last.elapsed().as_millis() < 500) else {
                        r = SYNC_ROUNDS.1.wait(r).unwrap_or_else(|e| e.into_inner());
                        asked = r.0 != r.1;
                        continue;
                    };
                    let (back, over) = SYNC_ROUNDS.1.wait_timeout(r, every).unwrap_or_else(|e| e.into_inner());
                    r = back;
                    asked = r.0 != r.1;
                    if over.timed_out() {
                        break;
                    }
                }
                drop(r);
                let _over = asked.then(|| {
                    last = std::time::Instant::now();
                    Over
                });
                let _round =
                    crate::timeline::span(if asked { "the heaps' records, for a submission" } else { "the heaps' records, early" });
                let _ = std::panic::catch_unwind(sync_heaps);
                // (What waits for the round has waited long enough.)
                drop(_over);
                host::fresh_textures(view_heap_at);
            }
        });
        THREAD.store(made.is_ok(), std::sync::atomic::Ordering::Release);
    });
    if !THREAD.load(std::sync::atomic::Ordering::Acquire) {
        sync_heaps();
        return SyncedHeaps(None);
    }
    let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    rounds.0 += 1;
    let mine = rounds.0;
    drop(rounds);
    SYNC_ROUNDS.1.notify_all();
    SyncedHeaps(Some(mine))
}

/// Renderer port #7 (`crate::port_journal`, from renderer patch #4): [`begin_sync_heaps`] for a
/// submission that needs round `mark` (one that began after what it waits
/// for was written, `crate::port_journal::round_after`): asked for if it has not
/// been. 0: as [`begin_sync_heaps`].
#[cfg(windows)]
pub(crate) fn begin_sync_heaps_after(mark: u64) -> SyncedHeaps {
    if mark == 0 || !sync_aside() {
        return begin_sync_heaps();
    }
    // (The thread is started by the first `begin_sync_heaps`.)
    let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    if rounds.1 == 0 && rounds.0 == 0 {
        drop(rounds);
        return begin_sync_heaps();
    }
    let asked = rounds.0 < mark;
    rounds.0 = rounds.0.max(mark);
    drop(rounds);
    if asked {
        SYNC_ROUNDS.1.notify_all();
        crate::port_journal::STATS[crate::port_journal::LATE_ROUNDS].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    } else {
        crate::port_journal::STATS[crate::port_journal::EARLY_ROUNDS].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    SyncedHeaps(Some(mark))
}

/// Renderer port #7: the number of a round of the heaps' records that
/// begins after this call, asked for if none is waiting to begin (at the
/// title's submit: the round runs while the submission waits in the line).
/// 0 if the records are not synced by a thread of their own (or it has not
/// started yet).
#[cfg(windows)]
pub(crate) fn round_after_now() -> u64 {
    if !sync_aside() {
        return 0;
    }
    let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    if rounds.1 == 0 && rounds.0 == 0 {
        return 0;
    }
    let (round, ask) = crate::port_journal::round_after(rounds.0, rounds.1);
    if ask {
        rounds.0 = round;
        drop(rounds);
        SYNC_ROUNDS.1.notify_all();
        crate::port_journal::STATS[crate::port_journal::ROUNDS_ASKED].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    round
}

/// Renderer port #7: the number of the first round that begins after this
/// call, not asked for ([`begin_sync_heaps_after`] asks for it if nobody did).
#[cfg(windows)]
pub(crate) fn round_mark() -> u64 {
    if !sync_aside() {
        return 0;
    }
    let rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    if rounds.1 == 0 && rounds.0 == 0 {
        return 0;
    }
    rounds.0 + 1
}

/// Whether `[at, at + len)` touches the title memory of a placed
/// shader-visible heap of descriptors.
#[cfg(windows)]
pub(crate) fn in_shader_heap(at: usize, len: usize) -> bool {
    let (from, to) = (at as u64, at as u64 + len as u64);
    SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner()).iter().any(|&(start, end, _)| from < end && start < to)
}

#[cfg(windows)]
impl SyncedHeaps {
    /// Nothing to wait for (lists that read no title heap).
    pub(crate) fn none() -> SyncedHeaps {
        SyncedHeaps(None)
    }

    /// The round it waits for when dropped; `None` if it was done at once.
    pub(crate) fn round(&self) -> Option<u64> {
        self.0
    }
}

/// Waits until round `mark` of the heaps' records is done (0: none);
/// whether it had to wait.
#[cfg(windows)]
pub(crate) fn wait_round(mark: u64) -> bool {
    if mark == 0 {
        return false;
    }
    let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    if rounds.1 >= mark {
        return false;
    }
    while rounds.1 < mark {
        rounds = SYNC_ROUNDS.1.wait(rounds).unwrap_or_else(|e| e.into_inner());
    }
    true
}

#[cfg(windows)]
impl Drop for SyncedHeaps {
    fn drop(&mut self) {
        let Some(mine) = self.0 else {
            return;
        };
        let began = std::time::Instant::now();
        let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
        while rounds.1 < mine {
            rounds = SYNC_ROUNDS.1.wait(rounds).unwrap_or_else(|e| e.into_inner());
        }
        drop(rounds);
        SYNCED[6].fetch_add(began.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Mirrors records copied directly into placed shader-visible heaps. Calls
/// to `Create*View` are already mirrored by [`mirror`]; raw CPU copies leave
/// only write-watch pages to reveal which slots changed.
///
/// Upstream VIctory 86a5ed6 does the same and counts 1,300 to 14,400 such
/// slots a frame in the world of the title this fork works on, against a
/// few hundred views made by calls; without it those host slots stayed
/// null, or went on showing what they showed before.
/// `VICTORY_HEAP_SYNC=0`: no pages are synced, as before; idle-view eviction
/// still runs. [`SYNCED`] counts.
#[cfg(windows)]
pub(crate) fn sync_heaps() {
    maybe_sweep_idle_views();
    use std::sync::atomic::Ordering::Relaxed;
    if !sync_on() {
        return;
    }
    let started = std::time::Instant::now();
    let (mut pages, mut looked, mut mirrored, mut tabled, mut later) = (0u64, 0u64, 0u64, 0u64, 0u64);
    let (mut views, mut bytes) = (0u64, 0u64);
    let mut spent = [0u64; 3];
    let since = |at: std::time::Instant| at.elapsed().as_nanos() as u64;
    let mut kinds = [0u64; 5];
    let mut job_ns = [0u64; 3];
    let mut short = 0u64;
    let mut wait: Vec<u32> = Vec::new();
    let frame = crate::frame::current();
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    for &(start, end, at) in heaps.iter() {
        // SAFETY: registered heaps are live (removed when dropped).
        let heap = unsafe { &*(at as *const Heap) };
        let (Some(Some(host)), Some(written), Some(step)) =
            (heap.host.get(), &heap.written, increment(heap.desc.kind))
        else {
            continue;
        };
        let step = u64::from(step);
        // Capped host heaps have no counterparts for the title slots reserved
        // for per-draw tables; raw writes there must not be mirrored.
        let mirrored_count = heap.desc.count.min(host.count());
        // The records of some frames ago that no draw read through a table
        // since: a shader may pick them by index.
        let before = host.copied_before(frame);
        let of_tables = std::sync::atomic::AtomicU64::new(0);
        let (pages_a_job, records_a_job) = sync_jobs();
        let phase = crate::timeline::span("the heaps' records: those that waited");
        crate::land::each_view(true, before.len().div_ceil(records_a_job), &|n| {
            for &index in before.chunks(records_a_job).nth(n).unwrap_or_default() {
                if host.copied_tabled(index, frame) {
                    of_tables.fetch_add(1, Relaxed);
                } else {
                    host.mirror(index, start + u64::from(index) * step, false);
                }
            }
        });
        phase.end();
        let of_tables = of_tables.into_inner();
        tabled += of_tables;
        mirrored += before.len() as u64 - of_tables;
        kinds[4] += before.len() as u64 - of_tables;
        // Those of the changed pages, made together at the end.
        let mut make: Vec<u32> = Vec::new();
        let mut taken_in_check: Vec<(u32, u32)> = Vec::new();
        // Ranges of the heap to look at, and whether a range is one the
        // fallback of renderer port #2 looks at whole.
        let mut parts: Vec<(usize, usize, bool)> = Vec::new();
        let port = crate::port_descriptors::adopted(start);
        if port {
            // Renderer port #2: the slots the title's patched stores and our
            // calls marked, in place of the changed pages; and a few of the
            // pages the watch says were written, looked at whole.
            let phase = crate::timeline::span("the heaps' records: the marks taken (renderer port 2)");
            let runs = crate::port_descriptors::take(start).unwrap_or_default();
            phase.end();
            if crate::port_descriptors::ask_due(frame) {
                let began = std::time::Instant::now();
                let phase = crate::timeline::span("the heaps' records: asking (renderer port 2's fallback)");
                let taken = written.take(start as usize, end as usize);
                phase.end();
                spent[0] += since(began);
                crate::port_descriptors::asked(&taken);
            }
            let pages = crate::port_descriptors::to_check(frame);
            (parts, taken_in_check) = crate::port_descriptors::plan_parts(start, end, step, mirrored_count, &runs, &pages, crate::watch::PAGE);
        } else {
            let began = std::time::Instant::now();
            let phase = crate::timeline::span("the heaps' records: asking");
            let taken = written.take(start as usize, end as usize);
            phase.end();
            spent[0] += since(began);
            for (range_from, range_end) in taken {
                let mut page = range_from & !(crate::watch::PAGE - 1);
                while page < range_end {
                    parts.push((page.max(range_from), (page + crate::watch::PAGE).min(range_end), false));
                    page += crate::watch::PAGE;
                }
            }
        }
        // The marks' runs are short: more of them a job.
        let pages_a_job = if port { pages_a_job.max(parts.len() / 48) } else { pages_a_job };
        // A few pages a thread at a time: read, compared with what was last
        // seen there and sorted out, beside one another (14 ms a frame of one
        // thread at 160 pages, run faults-6).
        let began = std::time::Instant::now();
        let copied = host.copied_begin(step as usize);
        let samplers = heap.samplers();
        let in_place = sync_in_place() && step == 32 && crate::safecopy::on();
        let found: Vec<std::sync::Mutex<SyncPart>> = parts.chunks(pages_a_job).map(|_| Default::default()).collect();
        let phase = crate::timeline::span("the heaps' records: pages read and compared");
        crate::land::each_view(true, found.len(), &|n| {
            let mut out = SyncPart::default();
            let mut page_bytes: Vec<u8> = Vec::new();
            let mut changed: Vec<u32> = Vec::new();
            let mut bits: Vec<u64> = Vec::new();
            for &(from, to, check) in parts.chunks(pages_a_job).nth(n).unwrap_or_default() {
                let checking = check.then(std::time::Instant::now);
                let slots = changed_slots(from, to, start as usize, step, mirrored_count);
                // A record that straddles the range's ends is left
                // to the range that holds its first byte.
                let first = ((from - start as usize) as u64).div_ceil(step).max(slots.start);
                let lead = (start + first * step) as usize;
                let records: &[u8] = if in_place {
                    // Read where they are, each record once, and compared
                    // as it is read (`host::Copied::changes_in_place`).
                    let at = std::time::Instant::now();
                    let count = (to.saturating_sub(lead) as u64 / step).min(slots.end.saturating_sub(first));
                    changed.clear();
                    // SAFETY: as below; title memory is read by a copy that
                    // fails where a page is not there.
                    let whole = unsafe { copied.changes_in_place(first as u32, lead as *const u8, count as usize, &mut bits, &mut changed) };
                    out.ns[1] += since(at);
                    // (A run of marked slots is no page; nor does it ask the guards.)
                    if !port || check {
                        out.pages += 1;
                        out.views += u64::from(crate::watch::guarded(from, to));
                    }
                    out.bytes += (to - from) as u64;
                    out.looked += count;
                    out.short += u64::from(!whole);
                    // What was read of the changed records is in the records
                    // last seen now.
                    // SAFETY: this part's records alone, which nothing else
                    // writes meanwhile.
                    unsafe { copied.seen(first as u32, count as usize) }
                } else {
                    // The page's records are read through the kernel, into a
                    // copy: a page the title unmaps meanwhile fails the read
                    // where 2,048 reads in place would fault.
                    let at = std::time::Instant::now();
                    page_bytes.resize(to - from, 0);
                    if !crate::host::read_into(from as *const u8, &mut page_bytes) {
                        continue;
                    }
                    out.ns[0] += since(at);
                    out.pages += 1;
                    out.views += u64::from(crate::watch::guarded(from, to));
                    out.bytes += (to - from) as u64;
                    let Some(records) = page_bytes.get(lead.wrapping_sub(from)..) else {
                        continue;
                    };
                    let count = (records.len() as u64 / step).min(slots.end.saturating_sub(first));
                    out.looked += count;
                    // Only the records that are not the ones last seen
                    // there (`host::Copied::changes`).
                    changed.clear();
                    let at = std::time::Instant::now();
                    // SAFETY: the parts are ranges of the heap apart from one
                    // another, and only records that lie whole in one are its.
                    unsafe { copied.changes(first as u32, &records[..(count * step) as usize], &mut changed) };
                    out.ns[1] += since(at);
                    records
                };
                let at = std::time::Instant::now();
                for &index in &changed {
                    let at = (u64::from(index) - first) as usize * step as usize;
                    let word = |n: usize| {
                        records
                            .get(at + 4 * n..at + 4 * n + 4)
                            .and_then(|b| b.try_into().ok())
                            .map_or(0, u32::from_le_bytes)
                    };
                    if check
                        && !crate::port_descriptors::was_taken_in_check(&taken_in_check, index)
                        && !(word(0) == VIEW_TAG && (word(2) >> KIND_SHIFT) == CONSTANT)
                    {
                        // Renderer port #2's fallback: what no mark told of.
                        crate::port_descriptors::missed(index, start + u64::from(index) * step, !samplers && word(0) == VIEW_TAG, host.copied_tabled(index, frame));
                    }
                    if !samplers && word(0) == VIEW_TAG {
                        // A draw's own table: the draw makes what it
                        // reads of it (`draw.rs` `tables`).
                        if host.copied_tabled(index, frame) {
                            out.tabled += 1;
                            continue;
                        }
                        // Buffer views and placed textures get no host
                        // slot from this anyway, they wait for a draw
                        // or a pass: noted some frames on, unless a
                        // draw's table turns out to hold them.
                        if matches!(word(2) >> KIND_SHIFT, CONSTANT | PLACED) && host.copied_waits() {
                            out.wait.push(index);
                            continue;
                        }
                    }
                    // No view, in a slot that shows none: nothing to make or
                    // unmake (32,000 of 41,000 a frame on the water, run
                    // b2-water).
                    if word(0) != VIEW_TAG && host.shows_none(index) {
                        out.nothing += 1;
                        continue;
                    }
                    out.make.push(index);
                    out.kinds[if samplers {
                        3
                    } else if word(0) != VIEW_TAG {
                        0
                    } else if word(2) >> KIND_SHIFT == 0 {
                        1
                    } else {
                        2
                    }] += 1;
                }
                out.ns[2] += since(at);
                if let Some(began) = checking {
                    crate::port_descriptors::CHECKED[4].fetch_add(since(began), Relaxed);
                }
            }
            *found[n].lock().unwrap_or_else(|e| e.into_inner()) = out;
        });
        phase.end();
        drop(copied);
        for part in found {
            let mut part = part.into_inner().unwrap_or_else(|e| e.into_inner());
            pages += part.pages;
            views += part.views;
            bytes += part.bytes;
            looked += part.looked;
            short += part.short;
            tabled += part.tabled;
            kinds[0] += part.nothing;
            later += part.wait.len() as u64;
            mirrored += part.make.len() as u64;
            wait.append(&mut part.wait);
            make.append(&mut part.make);
            for (kind, n) in kinds.iter_mut().zip(part.kinds) {
                *kind += n;
            }
            for (ns, n) in job_ns.iter_mut().zip(part.ns) {
                *ns += n;
            }
        }
        spent[1] += since(began);
        let began = std::time::Instant::now();
        let phase = crate::timeline::span("the heaps' records: made");
        crate::land::each_view(true, make.len().div_ceil(records_a_job), &|n| {
            for &index in make.chunks(records_a_job).nth(n).unwrap_or_default() {
                host.mirror(index, start + u64::from(index) * step, false);
            }
        });
        phase.end();
        spent[2] += since(began);
        if !wait.is_empty() {
            host.copied_wait(frame, std::mem::take(&mut wait));
        }
    }
    drop(heaps);
    let micros = started.elapsed().as_micros() as u64;
    for (count, n) in SYNCED.iter().zip([pages, looked, mirrored, micros, tabled, later]) {
        count.fetch_add(n, Relaxed);
    }
    let [taking, reading, making] = spent;
    for (count, n) in SYNC_SPLIT.iter().zip([views, bytes, taking, reading, making]) {
        count.fetch_add(n, Relaxed);
    }
    for (count, n) in SYNCED_KINDS.iter().zip(kinds) {
        count.fetch_add(n, Relaxed);
    }
    for (count, n) in SYNC_JOBS_NS.iter().zip(job_ns) {
        count.fetch_add(n, Relaxed);
    }
    SYNC_SHORT.fetch_add(short, Relaxed);
}

/// Pages [`sync_heaps`] read in place of which a part could not be read
/// ([`sync_in_place`]), since the last frame line.
#[cfg(windows)]
static SYNC_SHORT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether [`sync_heaps`] reads a changed page's records where they are, each
/// once, and compares each with the one last seen as it reads it, 32 bytes at
/// a time (`VICTORY_SYNC_IN_PLACE=0`: into a copy of the page first, then
/// compared, as before).
///
/// The copy and the compare were each a pass over all of the page: 7.4 and
/// 5.3 ms a frame of the six threads for 35 MB (run heapsync-ab1, in the
/// street). A page the title unmaps meanwhile fails where the copy failed;
/// the records before the place are taken as they were read.
///
/// On by default since run heapsync-ab2 (A/B in the street: the pass 12.7 ms
/// a frame against 15.7-16.2, the copy and compare 7.4 ms of its threads
/// against 13.3, the submitting thread's wait for it 2.0 ms against 2.2-2.6;
/// the picture the same).
#[cfg(windows)]
const fn sync_in_place() -> bool {
    true
}

/// Of [`sync_heaps`]'s page jobs since the last frame line, on all threads:
/// nanoseconds reading pages, comparing them with what was last seen, and
/// sorting out the records that changed.
#[cfg(windows)]
static SYNC_JOBS_NS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Pages and records [`sync_heaps`] gives a thread at a time
/// (`VICTORY_SYNC_FINE=1`: [`SYNC_PAGES_FINE`] and [`SYNC_AT_A_TIME_FINE`];
/// otherwise [`SYNC_PAGES`] and [`SYNC_AT_A_TIME`], as before).
///
/// A round for a submission finds a dozen pages or so: by eight a job that
/// was two jobs, on two of the six threads, while the submission waited
/// for the round (2 to 3.4 ms at a time, run city4).
#[cfg(windows)]
fn sync_jobs() -> (usize, usize) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let default_fine = || *ON.get_or_init(|| std::env::var_os("VICTORY_SYNC_FINE").is_some_and(|v| v != "0"));
    #[cfg(feature = "diagnostics")]
    let fine = crate::ab::pick("VICTORY_SYNC_FINE").unwrap_or_else(default_fine);
    #[cfg(not(feature = "diagnostics"))]
    let fine = default_fine();
    if fine { (SYNC_PAGES_FINE, SYNC_AT_A_TIME_FINE) } else { (SYNC_PAGES, SYNC_AT_A_TIME) }
}

#[cfg(windows)]
const SYNC_PAGES_FINE: usize = 2;

#[cfg(windows)]
const SYNC_AT_A_TIME_FINE: usize = 64;

/// Of those mirrored, since the last frame line: no view, a view of an object,
/// another, a sampler; waited and no draw came.
#[cfg(windows)]
static SYNCED_KINDS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// What a thread found on its pages of a heap, for [`sync_heaps`].
#[cfg(windows)]
#[derive(Default)]
struct SyncPart {
    pages: u64,
    views: u64,
    bytes: u64,
    looked: u64,
    tabled: u64,
    nothing: u64,
    make: Vec<u32>,
    wait: Vec<u32>,
    kinds: [u64; 5],
    /// Nanoseconds reading, comparing, sorting out ([`SYNC_JOBS_NS`]).
    ns: [u64; 3],
    /// Pages read in place not all there ([`SYNC_SHORT`]).
    short: u64,
}

/// Pages [`sync_heaps`] gives a thread at a time.
#[cfg(windows)]
const SYNC_PAGES: usize = 8;

/// Records [`sync_heaps`] gives a thread at a time.
#[cfg(windows)]
const SYNC_AT_A_TIME: usize = 256;

/// Since the last frame line, of [`sync_heaps`]: changed pages of placed
/// shader-visible heaps looked at, slots on them, slots whose record was
/// not the one last seen and was mirrored, the microseconds it took; then
/// new records left to the draws that read them through a table, and new
/// records that waited for one ([`host::HostHeap::copied_wait`]); and the
/// microseconds submissions waited for it ([`sync_aside`]).
#[cfg(windows)]
pub(crate) static SYNCED: [std::sync::atomic::AtomicU64; 7] = [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// The same, of [`SYNCED`]'s pages: those in view memory that was guarded;
/// bytes read; nanoseconds asking what was written, reading it and comparing
/// it with what was last seen, making views.
#[cfg(windows)]
static SYNC_SPLIT: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// With the frame line: what [`sync_heaps`] did per frame over `frames`.
/// Nothing while no heap page changed.
#[cfg(windows)]
pub(crate) fn sync_line(frames: f64) {
    crate::port_descriptors::line(frames);
    let [twins, moved, lost] = [0, 1, 2].map(|i| host::TWINS[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    if twins > 0 {
        tracing::info!(
            "raw twins of buffer views made per frame (VICTORY_RAW_VIEWS=0: none): {:.0}, of them {:.1} that do not begin on 16 bytes ({:.1} null)",
            twins as f64 / frames,
            moved as f64 / frames,
            lost as f64 / frames
        );
    }
    let [pages, looked, mirrored, micros, tabled, later, waited] = [0, 1, 2, 3, 4, 5, 6].map(|i| SYNCED[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    let split = [0, 1, 2, 3, 4].map(|i| SYNC_SPLIT[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64);
    let kinds = [0, 1, 2, 3, 4].map(|i| SYNCED_KINDS[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    let jobs = [0, 1, 2].map(|i| SYNC_JOBS_NS[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e6 / frames);
    let quick = [0, 1].map(|i| host::SPANS_QUICK[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    let short = SYNC_SHORT.swap(0, std::sync::atomic::Ordering::Relaxed);
    if pages == 0 {
        return;
    }
    tracing::info!(
        "the heaps' records' jobs per frame (VICTORY_SYNC_FINE={}, VICTORY_SYNC_IN_PLACE={}): on all threads {:.2} ms reading pages, \
         {:.2} comparing (in place: reading too), {:.2} sorting out; writes of slots {:.0} leaving the spans alone (VICTORY_SPANS_QUICK), \
         {:.0} under their lock; {} pages read in place not all there",
        u8::from(sync_jobs().0 == SYNC_PAGES_FINE),
        u8::from(sync_in_place()),
        jobs[0],
        jobs[1],
        jobs[2],
        quick[0],
        quick[1],
        short
    );
    tracing::info!(
        "descriptor records the title copied into its heap as bytes (VICTORY_HEAP_SYNC=0: not looked for): per frame \
         {:.1} changed heap pages, {:.0} slots looked at, {:.1} whose record was new and was mirrored, {:.1} new ones of \
         draws' tables left to the draws, {:.1} that waited for a draw first, {:.2} ms ({:.2} ms waited for); of the mirrored \
         {:.0} no views (with those of slots that show none), {:.0} of objects, {:.0} others, {:.0} samplers, {:.0} that waited and no draw came; \
         {:.1} of the pages guarded views, {:.1} MB read; {:.2} ms asking, {:.2} reading and comparing, {:.2} making",
        pages as f64 / frames,
        looked as f64 / frames,
        mirrored as f64 / frames,
        tabled as f64 / frames,
        later as f64 / frames,
        micros as f64 / 1000.0 / frames,
        waited as f64 / 1000.0 / frames,
        kinds[0],
        kinds[1],
        kinds[2],
        kinds[3],
        kinds[4],
        split[0] / frames,
        split[1] / (1 << 20) as f64 / frames,
        split[2] / 1e6 / frames,
        split[3] / 1e6 / frames,
        split[4] / 1e6 / frames
    );
}

/// Title descriptor slots in a changed byte range that have host counterparts.
/// `range_end` is exclusive.
#[cfg(windows)]
fn changed_slots(
    range_from: usize,
    range_end: usize,
    heap_start: usize,
    step: u64,
    mirrored_count: u32,
) -> std::ops::Range<u64> {
    let from = (range_from - heap_start) as u64;
    let to = (range_end - heap_start) as u64;
    let first = from / step;
    let last = to.div_ceil(step).min(u64::from(mirrored_count));
    first.min(last)..last
}

/// The title's view heap that shaders of a list without one get their views
/// from (`draw.rs`, `bind`): the title's structure builder binds root views
/// only, and the host shows those, and memory by address, through heap slots.
/// The biggest there is. `VICTORY_LENT_HEAP=0`: none, such a dispatch is
/// dropped, as before.
#[cfg(windows)]
pub(crate) fn lent_heap() -> Option<usize> {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    heaps
        .iter()
        // SAFETY: registered heaps are live (removed when dropped).
        .map(|&(_, _, h)| (h, unsafe { &*(h as *const Heap) }))
        .filter(|(_, heap)| !heap.samplers() && matches!(heap.host.get(), Some(Some(_))))
        .max_by_key(|(_, heap)| heap.desc.count)
        .map(|(h, _)| h)
}

/// `f` of the title heap at `heap`, if that heap still exists; it stays
/// until `f` is done.
#[cfg(windows)]
pub(crate) fn with_heap<T>(heap: usize, f: impl FnOnce(&Heap) -> T) -> Option<T> {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    // SAFETY: registered heaps are live (removed when dropped).
    heaps.iter().any(|&(_, _, h)| h == heap).then(|| f(unsafe { &*(heap as *const Heap) }))
}

/// Gives back dynamic slots of the host heap behind each title heap in
/// `ranges`, acquiring [`SHADER_HEAPS`] once for the batch.
#[cfg(windows)]
pub(crate) fn release_dynamic_batch(ranges: &[(usize, u32, u32)]) {
    if ranges.is_empty() {
        return;
    }
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let mut last: (usize, Option<&host::HostHeap>) = (0, None);
    for &(heap, first, n) in ranges {
        let host = if heap == last.0 {
            last.1
        } else {
            let found = heaps
                .iter()
                .any(|&(_, _, h)| h == heap)
                // SAFETY: registered heaps are live (removed when dropped).
                .then(|| unsafe { &*(heap as *const Heap) }.host.get().and_then(Option::as_ref))
                .flatten();
            last = (heap, found);
            found
        };
        if let Some(host) = host {
            host.release(first, n);
        }
    }
}

/// Makes dynamic slots of the host heap behind each title heap in `ranges`
/// null views ([`host::Held`]), acquiring [`SHADER_HEAPS`] once and coalescing
/// adjacent ranges on the same heap into single `CopyDescriptorsSimple` calls.
#[cfg(windows)]
pub(crate) fn null_dynamic_batch(mut ranges: Vec<(usize, u32, u32)>) {
    if ranges.is_empty() {
        return;
    }
    if ranges.len() > 1 {
        ranges.sort_unstable_by_key(|&(h, first, _)| (h, first));
    }
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let mut i = 0;
    while i < ranges.len() {
        let (heap, first, mut n) = ranges[i];
        i += 1;
        while i < ranges.len() && ranges[i].0 == heap && ranges[i].1 <= first.saturating_add(n) {
            let end = ranges[i].1.saturating_add(ranges[i].2);
            n = n.max(end.saturating_sub(first));
            i += 1;
        }
        if heaps.iter().any(|&(_, _, h)| h == heap)
            // SAFETY: registered heaps are live (removed when dropped).
            && let Some(Some(host)) = unsafe { &*(heap as *const Heap) }.host.get()
        {
            host.null_range(first, n);
        }
    }
}

/// Runs `f` with the host heap of the title's largest view heap, if there is
/// one (nothing is waited for).
#[cfg(windows)]
pub(crate) fn with_view_heap<T>(f: impl FnOnce(&host::HostHeap) -> T) -> Option<T> {
    let heaps = SHADER_HEAPS.try_read().ok()?;
    let host = heaps
        .iter()
        // SAFETY: registered heaps are live (removed when dropped).
        .map(|&(_, _, at)| unsafe { &*(at as *const Heap) })
        .filter(|heap| !heap.samplers())
        .filter_map(|heap| heap.host.get()?.as_ref())
        .max_by_key(|host| host.count())?;
    Some(f(host))
}

/// Hardware ray tracing: points the shader-visible heaps' slots that view the
/// console structure at `console_va` at the host structure `host_va`, just
/// built or made again elsewhere ([`host::HostHeap::refresh_tlas`]). (Port of
/// VIctory-NVIDIA PR #3706, GPL-3.0.)
#[cfg(windows)]
pub(crate) fn refresh_tlas_views(
    console_va: u64,
    host_va: u64,
    kept: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    for &(_, _, at) in heaps.iter() {
        // SAFETY: registered heaps are live (removed when dropped).
        let heap = unsafe { &*(at as *const Heap) };
        if !heap.samplers()
            && let Some(Some(host)) = heap.host.get()
        {
            host.refresh_tlas(console_va, host_va, kept);
        }
    }
}

/// For the frame recording: what the record at `handle` views, in short.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn view_text(handle: u64) -> String {
    let mut there = [0u8; 32];
    if handle == 0 || !crate::host::read_into(handle as *const u8, &mut there) {
        return "not there".into();
    }
    match view(handle) {
        Some(View::Placed(write, r, d)) => format!(
            "{}placed {:#x} kind {} {}x{} {}/{} format {} view {:x?}",
            if write { "rw " } else { "" },
            u64::from(d[10]) | u64::from(d[11]) << 32,
            r[0],
            r[4],
            r[6],
            r[7] & 0xffff,
            r[7] >> 16,
            r[8],
            &d[..6]
        ),
        Some(view) => format!("{view:?}").chars().take(90).collect(),
        None => "none".into(),
    }
}

/// The address of that heap.
#[cfg(windows)]
fn view_heap_at() -> Option<usize> {
    let heaps = SHADER_HEAPS.try_read().ok()?;
    heaps
        .iter()
        // SAFETY: registered heaps are live (removed when dropped).
        .map(|&(_, _, at)| (at, unsafe { &*(at as *const Heap) }))
        .filter(|(_, heap)| !heap.samplers())
        .filter_map(|(at, heap)| Some((heap.host.get()?.as_ref()?.count(), at)))
        .max_by_key(|&(count, _)| count)
        .map(|(_, at)| at)
}

/// As [`with_view_heap`], with the title's heap too.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn with_view_heap_of<T>(f: impl FnOnce(&Heap, &host::HostHeap) -> T) -> Option<T> {
    let heaps = SHADER_HEAPS.try_read().ok()?;
    let (title, host) = heaps
        .iter()
        // SAFETY: registered heaps are live (removed when dropped).
        .map(|&(_, _, at)| unsafe { &*(at as *const Heap) })
        .filter(|heap| !heap.samplers())
        .filter_map(|heap| Some((heap, heap.host.get()?.as_ref()?)))
        .max_by_key(|(_, host)| host.count())?;
    Some(f(title, host))
}

/// Makes dynamic slot `index` of the host heap behind the title heap at
/// `heap`, if that heap still exists, the constant buffer view of `size`
/// bytes of `buffer` at `gpu`.
#[cfg(windows)]
pub(crate) fn constant_slot(
    heap: usize,
    index: u32,
    buffer: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    gpu: u64,
    size: u32,
) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    if heaps.iter().any(|&(_, _, h)| h == heap)
        // SAFETY: registered heaps are live (removed when dropped).
        && let Some(Some(host)) = unsafe { &*(heap as *const Heap) }.host.get()
    {
        host.constant_at(index, buffer, gpu, size, None);
    }
}

#[cfg(windows)]
impl Drop for Heap {
    fn drop(&mut self) {
        let at = std::ptr::from_ref::<Heap>(self) as usize;
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.retain(|&(_, _, h)| h != at);
        crate::port_descriptors::let_go(self.start);
    }
}

/// Bytes per descriptor, by heap type (views, samplers, render targets,
/// depth, and the console's unbounded samplers, sized as samplers).
#[inline]
fn increment(kind: u32) -> Option<u32> {
    [32, 16, 128, 128, 16].get(kind as usize).copied()
}

/// Log2 of [`increment`] so `Heap::index` / `Heap::handle` use 1-cycle shifts
/// instead of runtime 64-bit integer division (~300k calls/frame).
#[inline]
fn increment_shift(kind: u32) -> Option<u32> {
    [5u32, 4, 7, 7, 4].get(kind as usize).copied()
}

/// The console's heap type 4: samplers without a size limit (GDK gen9).
const UNBOUNDED_SAMPLERS: u32 = 4;

/// Device method.
pub(crate) extern "system" fn increment_size(_: This, kind: u32) -> u32 {
    increment(kind).unwrap_or(0)
}

/// What our render target views hold: the resource and the view
/// description, turned into a host view when a command uses them.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct RtvRecord {
    tag: u32,
    described: u32,
    pub(crate) resource: This,
    desc: [u32; 6],
}
const RTV_TAG: u32 = u32::from_le_bytes(*b"vRTV");
const _: () = assert!(size_of::<RtvRecord>() <= 112);

impl RtvRecord {
    /// All the view it records is made from: records with equal keys have
    /// equal views (of the same host texture).
    #[cfg(windows)]
    pub(crate) fn key(&self) -> (usize, [u32; 7]) {
        let mut words = [self.described; 7];
        words[1..].copy_from_slice(&self.desc);
        (self.resource as usize, words)
    }

    /// The view description in the host's type (the same layout).
    #[cfg(windows)]
    pub(crate) fn desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_RENDER_TARGET_VIEW_DESC> {
        const TEXTURE_2D: u32 = 4;
        self.host_desc(TEXTURE_2D)
    }

    /// The depth view description in the host's type (the same layout).
    #[cfg(windows)]
    pub(crate) fn depth_desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_DEPTH_STENCIL_VIEW_DESC> {
        const TEXTURE_2D: u32 = 3;
        self.host_desc(TEXTURE_2D)
    }

    /// The description words as a host type, the format as the host has it.
    /// Without one, a typeless host copy gets a 2D view (`dimension`) in
    /// the title's format, which the host needs spelled out.
    #[cfg(windows)]
    fn host_desc<T>(&self, dimension: u32) -> Option<T> {
        assert!(size_of::<T>() <= size_of::<[u32; 6]>());
        let mut words = if self.described != 0 {
            self.desc
        } else {
            [
                crate::resource::view_format(self.resource)?,
                dimension,
                0,
                0,
                0,
                0,
            ]
        };
        // A target or depth view: of a target, in its stand-in format.
        words[0] = crate::resource::target_format(crate::resource::pc_format(words[0]));
        // SAFETY: both host view descriptions are 24 bytes in this layout.
        Some(unsafe { (&raw const words).cast::<T>().read_unaligned() })
    }
}

/// Device method: records the view at `handle` (descriptor memory).
pub(crate) extern "system" fn create_rtv(
    _: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    if handle == 0 {
        return;
    }
    // SAFETY: the title passes a description or null.
    let described = unsafe { desc.as_ref() };
    let record = RtvRecord {
        tag: RTV_TAG,
        described: u32::from(described.is_some()),
        resource,
        desc: described.copied().unwrap_or_default(),
    };
    // SAFETY: the handle is a descriptor slot, at least 112 bytes.
    unsafe { (handle as *mut RtvRecord).write_unaligned(record) };
}

/// Device method: a depth view, recorded as render target views are.
pub(crate) extern "system" fn create_dsv(
    this: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    create_rtv(this, resource, desc, handle);
    if handle != 0 {
        // SAFETY: just written by `create_rtv`.
        unsafe { (handle as *mut u32).write_unaligned(DSV_TAG) };
    }
}
const DSV_TAG: u32 = u32::from_le_bytes(*b"vDSV");

/// A shader view or sampler as the title described it (descriptions in the
/// host's layout, kept as words), for the host to build its own from.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum View {
    /// Constant buffer: GPU address and size.
    Constant(u64, u32),
    /// Shader resource: resource, description (none: the resource's own).
    Shader(usize, Option<[u32; 10]>),
    /// Unordered access: resource, counter resource, description.
    Unordered(usize, usize, Option<[u32; 10]>),
    Sampler([u32; 13]),
    /// The console's own sampler description: flags, filters per axis,
    /// addressing, LOD and anisotropy settings, border color, then
    /// console-only tuning words.
    ConsoleSampler([u32; 27]),
    /// A view of memory without a resource object: whether it is unordered
    /// access, the resource description, then the view's (the plain one
    /// followed by the memory address and console fields).
    Placed(bool, [u32; 14], [u32; 16]),
}

impl View {
    /// Whether the view reads buffer memory (constant buffers, buffer views
    /// of resources or of memory) or memory the title placed a texture in:
    /// such views get host slots only for draws.
    #[cfg(windows)]
    pub(crate) fn is_buffer(&self) -> bool {
        match self {
            View::Constant(..) | View::Placed(..) => true,
            View::Shader(r, _) | View::Unordered(r, _, _) => {
                crate::resource::buffer_bytes(*r as This).is_some()
            }
            View::Sampler(_) | View::ConsoleSampler(_) => false,
        }
    }
}

/// A single slot in [`Views::list`].
struct ViewEntry {
    view: View,
    generation: u32,
    /// Last frame this entry was written or looked up; updated atomically
    /// under the read lock so hot lookups never contend for a write lock.
    last_used: std::sync::atomic::AtomicU64,
    /// False while the slot sits in [`Views::free`].
    live: bool,
}

impl ViewEntry {
    fn new(view: View, generation: u32, frame: u64) -> Self {
        Self {
            view,
            generation,
            last_used: std::sync::atomic::AtomicU64::new(frame),
            live: true,
        }
    }

    #[inline]
    fn touch(&self, frame: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        if self.last_used.load(Relaxed) != frame {
            self.last_used.store(frame, Relaxed);
        }
    }
}

/// Every distinct view in use; a descriptor holds a tag, an index into it
/// and the entry's generation, which survive titles copying descriptors as
/// bytes. A view of a resource lives as long as the resource: when the
/// title releases it, its entries are freed for reuse under a new
/// generation, so descriptors (and host slots made from them) naming the
/// old one go stale instead of naming whatever is made at the same address
/// next.
///
/// Views without a resource object have nothing that releases them, and a
/// title copies descriptors as bytes, so nothing says when the last
/// descriptor naming an entry is gone: such entries were kept for the run.
/// The title writes some 14,000 constant buffer views a frame,
/// each at the address its constants have that frame: 2,450,139 entries
/// after four minutes of play, 1,047 MB with the index, and 11,000 more
/// every second (run 65). So the two kinds that carry an address are not
/// entries any more: their records name them whole ([`constant_words`],
/// [`placed_words`]), and the table holds only what is bounded: views of
/// resource objects (freed with the resource), samplers (as many as there
/// are sampler states), and the shapes of placed views (their descriptions
/// without the address: as many as the title has kinds of textures and
/// buffers, however often it moves them).
///
/// Entries without a resource object that still reach the table (shapes
/// past [`PLACED_SHAPE_CAP`], or constant views that do not fit inline)
/// are retired after [`IDLE_EVICT_FRAMES`] unused frames, so the table is
/// bounded as well.
struct Views {
    /// Each entry's view, generation and last-used frame.
    list: Vec<ViewEntry>,
    index: std::collections::HashMap<View, u32>,
    /// Entries naming each resource.
    by_resource: std::collections::BTreeMap<usize, Vec<u32>>,
    free: Vec<u32>,
    /// The shapes of views of placed memory, and where each is.
    shapes: Vec<Shape>,
    shape_index: std::collections::HashMap<Shape, u32>,
    /// Maximum number of placed-view shapes kept inline before overflowing
    /// into the evictable table.
    shape_cap: usize,
    /// Cursor for sliced idle-eviction sweeps across `list`.
    sweep_cursor: usize,
    /// Last frame a sweep slice ran.
    last_sweep_frame: u64,
}

impl Views {
    fn with_shape_cap(shape_cap: usize) -> Self {
        Self {
            list: Vec::new(),
            index: std::collections::HashMap::new(),
            by_resource: std::collections::BTreeMap::new(),
            free: Vec::new(),
            shapes: Vec::new(),
            shape_index: std::collections::HashMap::new(),
            shape_cap: shape_cap.min(SHAPES),
            sweep_cursor: 0,
            last_sweep_frame: 0,
        }
    }
}

/// Read far more often than written: every slot a draw reads through a
/// table is looked up here, on several recording threads at once in the
/// world. Readers share it; only a view not seen before (a new table entry
/// or shape), idle eviction, and a released resource take it alone.
static VIEWS: std::sync::LazyLock<std::sync::RwLock<Views>> = std::sync::LazyLock::new(|| {
    let cap = if view_evict_on() { PLACED_SHAPE_CAP } else { SHAPES };
    std::sync::RwLock::new(Views::with_shape_cap(cap))
});
pub(crate) const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");

/// A record is the tag and two words, `i` and `generation` (the host keeps
/// them as one 64-bit key per slot). The top two bits of `generation` say
/// what the other 62 bits are: 0, entry `i` of the table at that
/// generation; [`CONSTANT`], a constant buffer view, whole; [`PLACED`], a
/// view of placed memory: its address and the number of its shape.
const KIND_SHIFT: u32 = 30;
/// Table generations stay below the kind bits (and above 0).
const GENERATIONS: u32 = (1 << KIND_SHIFT) - 1;
const CONSTANT: u32 = 1;
const PLACED: u32 = 2;
/// Bits of a constant buffer view's address in its record: any address a
/// program can have. The 15 bits above them are its size.
const CONSTANT_ADDRESS_BITS: u32 = 47;
/// Bits of a placed view's address in its record: placed memory is title
/// memory, which lies below 1 TiB. The 22 bits above them number its shape.
const PLACED_ADDRESS_BITS: u32 = 40;
const SHAPES: usize = 1 << (62 - PLACED_ADDRESS_BITS);
/// Bounded cap on inline placed-view shapes so long sessions cannot grow
/// `shapes` / `shape_index` without bound; shapes past this cap overflow
/// into the evictable table.
const PLACED_SHAPE_CAP: usize = 262_144;
/// Idle frame age before a resource-less table entry (`View::Placed` or
/// `View::Constant`) is retired and its slot recycled (~60 s at 30 FPS).
const IDLE_EVICT_FRAMES: u64 = 1_800;
/// Minimum table size before periodic or on-insert idle eviction runs.
const EVICT_HIGH_WATER: usize = 65_536;
/// Minimum/maximum table entries inspected per sliced idle-eviction sweep.
const SWEEP_SLICE: usize = 4_096;
const SWEEP_SLICE_MAX: usize = 32_768;
/// Minimum frames between periodic background sweep slices in `sync_heaps`.
const SWEEP_PERIOD_FRAMES: u64 = 4;

/// A view of placed memory without its address: whether it is unordered
/// access, the resource description, and the view's words but the two that
/// hold the address (10 and 11).
type Shape = (bool, [u32; 14], [u32; 14]);

/// Whether constant buffer views and views of placed memory are named whole
/// in their records ([`Views`]). Always enabled.
const fn inline() -> bool {
    true
}

/// Whether the bounded placed-view shape cap and idle eviction are active
/// (`VICTORY_VIEW_EVICT=1`: enable; off by default because retiring static
/// title slots can cause objects to flash/cull). Resource-backed views and
/// samplers are never evicted.
fn view_evict_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_EVICT").is_some_and(|v| v == "1"))
}

/// Views named whole in their records since the start: constant buffer
/// views, views of placed memory (for the memory line).
static NAMED_WHOLE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];
/// Append-only count of published placed-view shapes in [`VIEWS`]: lets
/// [`record_live`] check `PLACED` records with one atomic load (no TLS or lock).
static SHAPE_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

thread_local! {
    static NAMED_WHOLE_LOCAL: std::cell::Cell<[u32; 2]> = const { std::cell::Cell::new([0; 2]) };
    /// Direct-mapped TLS cache from placed-view [`Shape`] to its immutable
    /// shape index (shapes are never removed, so hits never go stale).
    static KEPT_SHAPE_INDEX: std::cell::RefCell<Option<Box<[Option<(Shape, u32)>]>>> = const { std::cell::RefCell::new(None) };
}

const KEPT_SHAPE_INDEX_LEN: usize = 512;

#[inline]
fn bump_named_whole(which: usize) {
    NAMED_WHOLE_LOCAL.with(|cell| {
        let mut counts = cell.get();
        counts[which] += 1;
        if counts[which] >= 64 {
            NAMED_WHOLE[which].fetch_add(u64::from(counts[which]), std::sync::atomic::Ordering::Relaxed);
            counts[which] = 0;
        }
        cell.set(counts);
    });
}

#[inline]
fn hash_shape(shape: &Shape) -> usize {
    let mut h = 0x9E37_79B9_7F4A_7C15u64 ^ u64::from(shape.0);
    for &w in &shape.1 {
        h = (h.rotate_left(5) ^ u64::from(w)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
    for &w in &shape.2 {
        h = (h.rotate_left(5) ^ u64::from(w)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
    ((h ^ (h >> 32)) as usize) & (KEPT_SHAPE_INDEX_LEN - 1)
}

fn kept_shape_index(shape: &Shape) -> Option<u32> {
    let slot = hash_shape(shape);
    KEPT_SHAPE_INDEX.with(|cell| {
        let cache = cell.borrow();
        cache
            .as_ref()
            .and_then(|slots| slots[slot].as_ref())
            .filter(|(s, _)| s == shape)
            .map(|&(_, idx)| idx)
    })
}

fn keep_shape_index(shape: Shape, idx: u32) {
    let slot = hash_shape(&shape);
    KEPT_SHAPE_INDEX.with(|cell| {
        let mut cache = cell.borrow_mut();
        let slots = cache.get_or_insert_with(|| vec![None; KEPT_SHAPE_INDEX_LEN].into_boxed_slice());
        slots[slot] = Some((shape, idx));
    });
}

/// The two record words of the 62 bits `payload` of kind `kind`.
fn kind_words(kind: u32, payload: u64) -> [u32; 2] {
    [payload as u32, kind << KIND_SHIFT | (payload >> 32) as u32]
}

/// The 62 bits two record words carry beside their kind.
fn payload(i: u32, generation: u32) -> u64 {
    u64::from(generation & GENERATIONS) << 32 | u64::from(i)
}

/// The record words that name the constant buffer view of `size` bytes at
/// `address` whole; `None` if they cannot: an address past 47 bits, or a
/// size of 16 KiB or more that is no multiple of 256 or reaches 4 MiB (the
/// size has 15 bits: bytes below 16 KiB, else units of 256 bytes). Such a
/// view is a table entry.
fn constant_words(address: u64, size: u32) -> Option<[u32; 2]> {
    if address >> CONSTANT_ADDRESS_BITS != 0 {
        return None;
    }
    let code = if size < 1 << 14 {
        u64::from(size)
    } else if size.is_multiple_of(256) && size >> 8 < 1 << 14 {
        1 << 14 | u64::from(size >> 8)
    } else {
        return None;
    };
    Some(kind_words(CONSTANT, code << CONSTANT_ADDRESS_BITS | address))
}

/// The constant buffer view [`constant_words`] named.
fn constant_of(i: u32, generation: u32) -> View {
    let payload = payload(i, generation);
    let code = (payload >> CONSTANT_ADDRESS_BITS) as u32;
    let size = if code >> 14 == 0 { code } else { (code & 0x3fff) << 8 };
    View::Constant(payload & ((1 << CONSTANT_ADDRESS_BITS) - 1), size)
}

/// Fast-path inline decode of a constant buffer view's byte size from its 3
/// record words without touching `VIEWS` (`None` if not an inline CBV record).
pub(crate) fn inline_constant_size([tag, i, generation]: [u32; 3]) -> Option<u32> {
    if tag != VIEW_TAG || (generation >> KIND_SHIFT) != CONSTANT {
        return None;
    }
    let payload = payload(i, generation);
    let code = (payload >> CONSTANT_ADDRESS_BITS) as u32;
    Some(if code >> 14 == 0 { code } else { (code & 0x3fff) << 8 })
}

/// A placed view's shape and its address.
fn shape_of(unordered: bool, resource: &[u32; 14], desc: &[u32; 16]) -> (Shape, u64) {
    let mut rest = [0u32; 14];
    rest[..10].copy_from_slice(&desc[..10]);
    rest[10..].copy_from_slice(&desc[12..]);
    (
        (unordered, *resource, rest),
        u64::from(desc[10]) | u64::from(desc[11]) << 32,
    )
}

/// Whether the words of a placed view that mean nothing are blanked before
/// its shape is looked up ([`meaningful`]). On by default;
/// `VICTORY_VIEW_FILLER=1` keeps them, as before.
fn blanks_filler() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_FILLER").is_none_or(|v| v != "1"))
}

/// The placed view without the words that mean nothing: the filler of both
/// descriptions, the words of the view's union that its dimension does not
/// have, and what follows the address (the console's image format, memory
/// type and tuning words, an unordered view's counter), which nothing here
/// reads. The title builds the descriptions on its stack, so the filler is
/// whatever lay there. With it in the shape there were as many shapes as
/// garbage: 1.6 million after 3.5 minutes of play. Past the 2^22 that have
/// numbers (after 10 to 14 minutes) every view was an entry of the table for
/// good: 17 million of them, 8.8 GB, after 22 minutes, on a PC that then
/// paged (a tester's two runs of 2026-11-28: 25 fps at first, 10 at the end).
/// A view of a dimension not known here keeps its words.
fn meaningful(unordered: bool, resource: &[u32; 14], desc: &[u32; 16]) -> ([u32; 14], [u32; 16]) {
    let (mut resource, mut view) = (*resource, *desc);
    // Dimension, (filler), alignment, width, height, depth and levels,
    // format, samples (2), layout, flags, (filler).
    (resource[1], resource[13]) = (0, 0);
    // The words of the view that mean something, before the address: format,
    // dimension, then (a shader view) the component mapping and a filler word
    // before the union, which is at word 4 (an unordered view's: at 2).
    let kept: &[std::ops::Range<usize>] = match (unordered, view[1]) {
        // Buffer: first element (2 words), elements, stride, flags.
        (false, 1) => &[0..3, 4..9],
        // Levels and the clamp of a 1D, 3D or cube texture; a 2D one has
        // its plane besides.
        (false, 2 | 8 | 9) => &[0..3, 4..7],
        (false, 4) => &[0..3, 4..8],
        // Arrays: levels, first slice and slices, the clamp; a 2D one has
        // its plane besides. Cube arrays: first face and cubes.
        (false, 3 | 10) => &[0..3, 4..9],
        (false, 5) => &[0..3, 4..10],
        // Multisampled (one word, unused), and arrays of them.
        (false, 6) => &[0..3, 3..3],
        (false, 7) => &[0..3, 4..6],
        // Buffer: first element (2), elements, stride, counter offset (2),
        // flags.
        (true, 1) => &[0..2, 2..9],
        // Level; arrays: first slice and slices; a 2D one its plane; 3D:
        // first slice and slices.
        (true, 2) => &[0..2, 2..3],
        (true, 3 | 8) => &[0..2, 2..5],
        (true, 4) => &[0..2, 2..4],
        (true, 5) => &[0..2, 2..6],
        _ => &[0..2, 2..10],
    };
    for (k, word) in view.iter_mut().enumerate() {
        let address = k == 10 || k == 11;
        if !address && !kept.iter().any(|r| r.contains(&k)) {
            *word = 0;
        }
    }
    (resource, view)
}

/// What `shapes` differ in, for the log: how many are of buffers and of
/// textures, shader and unordered views, and how many values each word takes
/// (a word with many is what makes them many).
#[cfg(any(test, all(windows, feature = "diagnostics")))]
fn shapes_differ_in(shapes: &[Shape]) -> String {
    let mut kinds = [0usize; 4];
    for (unordered, resource, _) in shapes {
        kinds[usize::from(*unordered) * 2 + usize::from(resource[0] != 1)] += 1;
    }
    let values = |of: &dyn Fn(&Shape) -> u32| shapes.iter().map(of).collect::<std::collections::BTreeSet<u32>>().len();
    let resource: Vec<usize> = (0..14).map(|k| values(&|s: &Shape| s.1[k])).collect();
    let view: Vec<usize> = (0..14).map(|k| values(&|s: &Shape| s.2[k])).collect();
    format!(
        "of {} looked at: shader views {} of buffers, {} of textures, unordered {} and {}; values each word takes: \
         resource {resource:?}, view (without the address) {view:?}",
        shapes.len(),
        kinds[0],
        kinds[1],
        kinds[2],
        kinds[3]
    )
}

/// Says what the shapes differ in when there are twice as many as when it
/// last did (from 1,024 on).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn say_shapes() {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    static NEXT: AtomicUsize = AtomicUsize::new(1024);
    // (Copied out: the recording threads read the table meanwhile.)
    let (n, shapes): (usize, Vec<Shape>) = {
        let views = views_read();
        let n = views.shapes.len();
        if n < NEXT.load(Relaxed) {
            return;
        }
        (n, views.shapes.iter().rev().step_by((n / 16_384).max(1)).copied().collect())
    };
    NEXT.store(n * 2, Relaxed);
    tracing::info!("shapes of placed views: {n} (VICTORY_VIEW_FILLER=1: with what means nothing); {}", shapes_differ_in(&shapes));
}

/// The record words that name the view of placed memory at `address` with
/// shape number `shape`.
fn placed_words(shape: u32, address: u64) -> [u32; 2] {
    kind_words(PLACED, u64::from(shape) << PLACED_ADDRESS_BITS | address)
}

impl Views {
    /// The number of `shape`, a new one if it is not there yet; `None` when
    /// the shapes are full (the view is then a table entry).
    fn shape(&mut self, shape: Shape) -> Option<u32> {
        if let Some(&at) = self.shape_index.get(&shape) {
            return Some(at);
        }
        if self.shapes.len() >= self.shape_cap {
            return None;
        }
        let at = self.shapes.len() as u32;
        self.shapes.push(shape);
        self.shape_index.insert(shape, at);
        SHAPE_COUNT.store(self.shapes.len(), std::sync::atomic::Ordering::Release);
        Some(at)
    }

    /// The record words of `view` as a table entry, if it has one.
    fn entry_of(&self, view: &View, now: u64) -> Option<[u32; 2]> {
        let &i = self.index.get(view)?;
        let slot = &self.list[i as usize];
        slot.touch(now);
        Some([i, slot.generation])
    }

    /// Look up table entry `i` at `generation`, touching `last_used` on a
    /// hit. `None` once the entry is idle-retired or given to another view.
    fn lookup_entry(&self, i: u32, generation: u32, now: u64) -> Option<View> {
        let slot = self.list.get(i as usize)?;
        if slot.live && slot.generation == generation {
            slot.touch(now);
            return Some(slot.view.clone());
        }
        None
    }

    /// Retire up to `slice` idle resource-less entries (`View::Placed` or
    /// `View::Constant`) whose `last_used` is at least `idle_frames` old.
    /// The generation grows so any stale record still naming the slot
    /// resolves to `None`; the lock-free generation check is told at once.
    fn evict_idle_slice(&mut self, now: u64, idle_frames: u64, slice: usize) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        let len = self.list.len();
        if len == 0 || slice == 0 {
            return 0;
        }
        if self.sweep_cursor >= len {
            self.sweep_cursor = 0;
        }
        let steps = slice.min(len);
        let mut evicted = 0usize;
        for _ in 0..steps {
            let idx = self.sweep_cursor;
            self.sweep_cursor += 1;
            if self.sweep_cursor >= len {
                self.sweep_cursor = 0;
            }
            let slot = &mut self.list[idx];
            if !slot.live || !slot.view.is_evictable() {
                continue;
            }
            let age = now.saturating_sub(slot.last_used.load(Relaxed));
            if age < idle_frames {
                continue;
            }
            if self.index.get(&slot.view) == Some(&(idx as u32)) {
                self.index.remove(&slot.view);
            }
            let old_gen = slot.generation;
            slot.live = false;
            slot.generation = ((old_gen + 1) & GENERATIONS).max(1);
            // (Readers without the lock see no view, as `forget` leaves it.)
            publish_generation(idx as u32, 0);
            self.free.push(idx as u32);
            evicted += 1;
        }
        evicted
    }

    /// The record words of `view` as a table entry: its entry (a new or a
    /// freed one if the view is not there yet) and that entry's generation.
    fn entry(&mut self, view: View, now: u64) -> [u32; 2] {
        let i = match self.index.get(&view) {
            Some(&i) => {
                self.list[i as usize].touch(now);
                i
            }
            None => {
                if view_evict_on()
                    && self.free.is_empty()
                    && self.list.len() >= EVICT_HIGH_WATER
                    && self.last_sweep_frame != now
                {
                    self.last_sweep_frame = now;
                    let slice = (self.list.len() / 64).clamp(SWEEP_SLICE, SWEEP_SLICE_MAX);
                    self.evict_idle_slice(now, IDLE_EVICT_FRAMES, slice);
                }
                let i = match self.free.pop() {
                    Some(i) => {
                        let slot = &mut self.list[i as usize];
                        slot.view = view.clone();
                        slot.touch(now);
                        slot.live = true;
                        i
                    }
                    None => {
                        self.list.push(ViewEntry::new(view.clone(), 1, now));
                        self.list.len() as u32 - 1
                    }
                };
                // Only now, with the view in place, may readers without the
                // lock take (i, generation) for it ([`view_at`]).
                publish_generation(i, self.list[i as usize].generation);
                for r in view.resources().into_iter().filter(|&r| r != 0) {
                    self.by_resource.entry(r).or_default().push(i);
                }
                self.index.insert(view, i);
                i
            }
        };
        [i, self.list[i as usize].generation]
    }
}

/// Periodically sweeps a bounded slice of [`VIEWS`] from [`sync_heaps`] so
/// idle placed/constant entries are recycled even when no new table entries
/// are being allocated. One thread a sweep; a frame at most.
#[cfg(windows)]
fn maybe_sweep_idle_views() {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    if !view_evict_on() {
        return;
    }
    static LAST_SWEEP_FRAME: AtomicU64 = AtomicU64::new(0);
    let now = crate::frame::current();
    let prev = LAST_SWEEP_FRAME.load(Relaxed);
    if now.saturating_sub(prev) < SWEEP_PERIOD_FRAMES {
        return;
    }
    if LAST_SWEEP_FRAME
        .compare_exchange(prev, now, Relaxed, Relaxed)
        .is_err()
    {
        return;
    }
    let len = views_read().list.len();
    if len < EVICT_HIGH_WATER {
        return;
    }
    let slice = (len / 64).clamp(SWEEP_SLICE, SWEEP_SLICE_MAX);
    let mut views = views_write();
    if views.last_sweep_frame != now {
        views.last_sweep_frame = now;
        views.evict_idle_slice(now, IDLE_EVICT_FRAMES, slice);
    }
}

/// The two words that name `view` in a record: the view itself where its
/// kind allows ([`Views`]), else its table entry.
fn words_for(mut view: View) -> [u32; 2] {
    if let View::Placed(unordered, resource, desc) = &mut view
        && blanks_filler()
    {
        (*resource, *desc) = meaningful(*unordered, resource, desc);
    }
    if inline() {
        match &view {
            View::Constant(address, size) => {
                if let Some(words) = constant_words(*address, *size) {
                    bump_named_whole(0);
                    return words;
                }
            }
            View::Placed(unordered, resource, desc) => {
                let (shape, address) = shape_of(*unordered, resource, desc);
                if address >> PLACED_ADDRESS_BITS == 0 {
                    // Nearly every placed view has a shape seen before: check
                    // the thread-local append-only cache before touching VIEWS.
                    let idx = kept_shape_index(&shape).or_else(|| {
                        let known = views_read().shape_index.get(&shape).copied();
                        let found = known.or_else(|| views_write().shape(shape))?;
                        keep_shape_index(shape, found);
                        Some(found)
                    });
                    if let Some(idx) = idx {
                        bump_named_whole(1);
                        return placed_words(idx, address);
                    }
                }
            }
            _ => {}
        }
    }
    let now = crate::frame::current();
    // A view written before keeps its entry and generation.
    if let Some(words) = views_read().entry_of(&view, now) {
        return words;
    }
    views_write().entry(view, now)
}

fn views_read() -> std::sync::RwLockReadGuard<'static, Views> {
    VIEWS.read().unwrap_or_else(|e| e.into_inner())
}

fn views_write() -> std::sync::RwLockWriteGuard<'static, Views> {
    VIEWS.write().unwrap_or_else(|e| e.into_inner())
}

/// For the memory line: the distinct views kept ([`Views`]), those of them
/// free for reuse, and the bytes the table and its index hold for them (an
/// estimate: an entry of the table, and one of the index with its share of
/// a tree node; the shapes likewise); then the entries that are constant
/// buffer views and views of placed memory (those that did not fit a
/// record), the shapes of
/// placed views kept, and the views named whole in their records since the
/// start: constant buffer views, views of placed memory.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn views_kept() -> [u64; 8] {
    use std::sync::atomic::Ordering::Relaxed;
    let views = views_read();
    let each = size_of::<ViewEntry>() as u64;
    let shape = size_of::<Shape>() as u64;
    let (mut constants, mut placed) = (0, 0);
    for entry in &views.list {
        if !entry.live {
            continue;
        }
        match &entry.view {
            View::Constant(..) => constants += 1,
            View::Placed(..) => placed += 1,
            _ => {}
        }
    }
    [
        views.list.len() as u64,
        views.free.len() as u64,
        views.list.capacity() as u64 * each
            + views.index.len() as u64 * each * 3 / 2
            + views.shapes.capacity() as u64 * shape
            + views.shape_index.len() as u64 * shape * 3 / 2,
        constants,
        placed,
        views.shapes.len() as u64,
        NAMED_WHOLE[0].load(Relaxed),
        NAMED_WHOLE[1].load(Relaxed),
    ]
}

impl View {
    /// Whether this view has no owning resource object and may be retired by
    /// idle eviction when stored in [`Views::list`].
    fn is_evictable(&self) -> bool {
        matches!(self, View::Placed(..) | View::Constant(..))
    }

    /// The resource objects the view names.
    fn resources(&self) -> [usize; 2] {
        match *self {
            View::Shader(r, _) => [r, 0],
            View::Unordered(r, counter, _) => [r, counter],
            _ => [0, 0],
        }
    }

    /// The texture object the view is of, if that texture has no host copy
    /// yet (`crate::resource::host_waits`): a slot written with such a
    /// view is left null until the texture is first used.
    #[cfg(windows)]
    fn waiting_texture(&self) -> Option<usize> {
        match *self {
            View::Shader(r, _) | View::Unordered(r, _, _)
                if crate::resource::host_waits(r as This) =>
            {
                Some(r)
            }
            _ => None,
        }
    }
}

/// Title slots (their handles) written with a view of a texture object
/// that had no host copy then, by texture. A title texture gets its host
/// copy on first use (`resource.rs` `Hosted`), and the title
/// writes each texture's views into its view heap when it creates the
/// texture: making those host slots would make every host copy at once.
/// They are made when the texture is: translated shaders index the heap
/// directly, so a slot is not always made again by the draw that reads it.
/// (Each slot with the frame it was last written in.)
#[cfg(windows)]
static WAITING: std::sync::Mutex<std::collections::BTreeMap<usize, Vec<(u64, u64)>>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Whether a texture whose view the title writes into a slot again, in a
/// later frame, while the texture still has no host copy is given its host
/// copy then (`VICTORY_WAITING_AGAIN`, on; `0`: only once more than
/// [`wait_for`]'s many slots wait, as before).
///
/// The title writes its draws' tables into slots it uses again two frames
/// later; a texture its shaders pick from the heap by index is never made by
/// a draw reading it through a table, and the texture pass that would make
/// it finds the slot written with another view by then. play-20261127-210430
/// (`VICTORY_WATCH_FLAP=1`): two slots of a car lamp's glass, written with a
/// view of a texture without a host copy every other frame and with a null
/// view between, waited 150 times in 300 frames each; the glass showed the
/// stand-in (dull grey discs over the lamps) every other frame and nothing
/// in the others, never its texture. A texture written into a slot once more
/// in a later frame is one the title draws with: made then. Textures whose
/// views are written once when they are made (most of them) stay as they
/// were.
#[cfg(windows)]
const fn waiting_again() -> bool {
    true
}

/// Whether [`waiting_again`] also makes the host copy of a texture the host
/// renders to or writes (target, depth, unordered access) for a slot that
/// only reads it (`VICTORY_WAITING_AGAIN_TARGETS=1`; off).
///
/// Such a copy is never filled from title memory (`crate::texture::title_written`)
/// and is never let go by the sweep: made before anything on the host wrote
/// it, it holds nothing a shader could read, and stays on the card until the
/// title releases the texture. The title rewrites its draws' tables every
/// frame with views of targets no pass of the host has rendered yet: with
/// all of them made, play-20261128-010052 held 1,170 such copies of 4,297 MB
/// against 734 of 2,618 MB without (play-20261128-010321), at the same place,
/// and the card stood at 93 % of its budget against 87 %. The lamp glass the
/// switch is for is a texture the title fills; a target is made, and its
/// waiting slots with it (`make_waiting`), by the first pass that renders or
/// copies into it.
#[cfg(windows)]
fn waiting_again_targets() -> bool {
    crate::switch::on("VICTORY_WAITING_AGAIN_TARGETS")
}

/// Whether a target whose unordered access view is written into a slot
/// again is made then too (`VICTORY_WAITING_AGAIN_WRITES=1`; off: it waits,
/// as one a slot only reads, for the first recorded command that binds it
/// for writing: a draw or dispatch through a table, a clear, a copy).
///
/// A slot holding a view that could write a texture is no sign that a
/// dispatch writes it: with them made, play-20261128-014226 held 856 such
/// copies of 2,593 MB, the targets 3,619 MB in all against some 2,600 MB
/// with `VICTORY_WAITING_AGAIN=0`, and the card stood at 94 % of its budget.
/// How many of those left waiting a pass makes later is counted
/// ([`AGAIN_KINDS`]).
#[cfg(windows)]
fn waiting_again_writes() -> bool {
    crate::switch::on("VICTORY_WAITING_AGAIN_WRITES")
}

/// Whether a texture whose view was written into a slot again in a later
/// frame (or into many slots) is given its host copy now: one the title
/// fills; one the slot writes (`writes`: an unordered access view) with
/// `make_writes` ([`waiting_again_writes`]); with `targets`
/// ([`waiting_again_targets`]) any.
#[cfg_attr(not(windows), allow(dead_code))]
fn made_again(title_fills: bool, writes: bool, targets: bool, make_writes: bool) -> bool {
    title_fills || (writes && make_writes) || targets
}

/// Since the start, of the textures [`waiting_again`] looked at: made, the
/// title fills them (count, host bytes); made, targets
/// ([`waiting_again_writes`], [`waiting_again_targets`]); left waiting,
/// targets slots only read (count, bytes of title memory); left waiting,
/// targets a slot writes (count, bytes of title memory); of the targets left
/// waiting, those a recorded command made later.
#[cfg(windows)]
pub(crate) static AGAIN_KINDS: [std::sync::atomic::AtomicU64; 9] = [const { std::sync::atomic::AtomicU64::new(0) }; 9];

/// The targets left waiting ([`made_again`]), until made or released.
#[cfg(windows)]
static LEFT_WAITING: std::sync::Mutex<std::collections::BTreeSet<usize>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

/// Slot `handle` was written with a view of a texture whose waiting slots
/// are `slots` (each with the frame it was last written in), in `frame`:
/// whether it was written in an earlier frame already ([`waiting_again`]).
/// (Another slot written earlier does not count: a texture's views written
/// once when it is made, and copied into a table of the title's later, are
/// no sign of a draw.)
#[cfg_attr(not(windows), allow(dead_code))]
fn note_waiting(slots: &mut Vec<(u64, u64)>, handle: u64, frame: u64) -> bool {
    match slots.iter_mut().find(|(h, _)| *h == handle) {
        Some((_, at)) => {
            let again = *at < frame;
            *at = frame;
            again
        }
        None => {
            slots.push((handle, frame));
            false
        }
    }
}

/// Since the start: textures given their host copy as their view was written
/// into a slot again ([`waiting_again`]), and the microseconds it took.
#[cfg(windows)]
pub(crate) static MADE_AGAIN: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Textures given their host copy since [`make_waiting`] last ran.
#[cfg(windows)]
static MADE_LATE: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

/// Title texture `resource` was given its host copy (called under that
/// texture's own lock: nothing else is locked here).
#[cfg(windows)]
pub(crate) fn texture_made(resource: usize) {
    if LEFT_WAITING.lock().unwrap_or_else(|e| e.into_inner()).remove(&resource) {
        AGAIN_KINDS[8].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    MADE_LATE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(resource);
}

/// The slot at `handle` was written with a view of texture `resource`,
/// which has no host copy: it waits for one. `writes`: the view is an
/// unordered access view.
#[cfg(windows)]
fn wait_for(resource: usize, handle: u64, writes: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    /// A texture with more slots waiting than this is in use for all we
    /// know (its views are being copied about): its host copy is made.
    const MOST: usize = 64;
    let frame = crate::frame::current();
    let (many, again) = {
        let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
        let slots = waiting.entry(resource).or_default();
        let again = note_waiting(slots, handle, frame);
        (slots.len() > MOST, again && waiting_again())
    };
    // (`VICTORY_WAITING_AGAIN_TARGETS`, `VICTORY_WAITING_AGAIN_WRITES`: only
    // those whose copy holds or will hold something, `made_again`; for many
    // slots as for one written again: a target's copy made early is as
    // empty.)
    let fills = crate::resource::title_fills(resource as This);
    let make = (many || again) && {
        let made = made_again(fills, writes, waiting_again_targets(), waiting_again_writes());
        if !made {
            let kind = if writes { 6 } else { 4 };
            let first = LEFT_WAITING.lock().unwrap_or_else(|e| e.into_inner()).insert(resource);
            if first {
                AGAIN_KINDS[kind].fetch_add(1, Relaxed);
                AGAIN_KINDS[kind + 1].fetch_add(crate::resource::title_texture_bytes(resource as This), Relaxed);
            }
        }
        made
    };
    let (many, again) = (many && make, again && make);
    if many || again {
        // Makes it, and notes it made.
        let began = std::time::Instant::now();
        let copy = crate::resource::host_copy(resource as This);
        let made = copy.is_some();
        if again && !many {
            let kind = if fills { 0 } else { 2 };
            AGAIN_KINDS[kind].fetch_add(u64::from(made), Relaxed);
            AGAIN_KINDS[kind + 1].fetch_add(copy.as_ref().map_or(0, |c| c.host_bytes()), Relaxed);
            let n = MADE_AGAIN[0].fetch_add(u64::from(made), Relaxed) + u64::from(made);
            MADE_AGAIN[1].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
            if made && (n <= 8 || n.is_power_of_two()) {
                tracing::info!(
                    resource = format_args!("{resource:#x}"),
                    made = n,
                    us = MADE_AGAIN[1].load(Relaxed),
                    "a texture whose view was written into a slot again while it had no host copy is made (VICTORY_WAITING_AGAIN): textures so far, microseconds in all"
                );
            }
        }
    } else if !crate::resource::host_waits(resource as This) {
        // Made by another thread since the slot was looked at: that making
        // may have been taken by `make_waiting` before this slot was noted.
        texture_made(resource);
    }
}

/// Makes the host slots that waited for a texture's host copy, for the
/// textures made since the last call. Called before a submission runs, by
/// the thread that submits: a slot is read when a list runs.
#[cfg(windows)]
pub(crate) fn make_waiting() {
    make_waiting_of(take_made_late());
}

/// The textures made since the last call, for [`make_waiting_of`]: taken
/// when a submission is prepared (`VICTORY_SEND_STAGE`), their slots made
/// once its round of the heaps' records is done, before it runs.
#[cfg(windows)]
pub(crate) fn take_made_late() -> Vec<usize> {
    std::mem::take(&mut *MADE_LATE.lock().unwrap_or_else(|e| e.into_inner()))
}

/// [`make_waiting`] for the textures `made`.
#[cfg(windows)]
pub(crate) fn make_waiting_of(made: Vec<usize>) {
    for resource in made {
        let handles = WAITING
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&resource);
        for (handle, _) in handles.into_iter().flatten() {
            // Only if the slot still holds a view of that texture: the
            // title may have written it since (and a view of another
            // texture without a host copy must go on waiting).
            // (Looked up first: the handle is read only while its heap is
            // there.)
            // (The heap stays while the lock is held: `mirror`.)
            let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
            let Some(&(_, _, at)) = heaps.iter().find(|&&(start, end, _)| (start..end).contains(&handle)) else {
                continue;
            };
            // SAFETY: a registered heap, live while the lock is held.
            let heap = unsafe { &*(at as *const Heap) };
            let Some(index) = heap.index(handle) else {
                continue;
            };
            let same = match view(handle) {
                Some(View::Shader(r, _) | View::Unordered(r, _, _)) => r == resource,
                _ => false,
            };
            if same && let Some(Some(host)) = heap.host.get() {
                host.mirror(index, handle, true);
            }
        }
    }
}

fn record(handle: u64, view: View) {
    if handle == 0 {
        return;
    }
    let [i, generation] = words_for(view);
    // SAFETY: the handle is a descriptor slot, at least 16 bytes.
    unsafe { (handle as *mut [u32; 3]).write_unaligned([VIEW_TAG, i, generation]) };
    #[cfg(windows)]
    mirror(handle);
}

/// The title released `resource`: the views naming it go stale.
pub(crate) fn forget(resource: usize) {
    #[cfg(windows)]
    WAITING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&resource);
    #[cfg(windows)]
    LEFT_WAITING.lock().unwrap_or_else(|e| e.into_inner()).remove(&resource);
    let mut views = views_write();
    let Some(entries) = views.by_resource.remove(&resource) else {
        return;
    };
    for i in entries {
        let slot = &views.list[i as usize];
        // Idle eviction may have freed it since, for another view.
        if !slot.live {
            continue;
        }
        let view = slot.view.clone();
        let generation = slot.generation;
        // Entries freed through a view's other resource may hold another
        // view by now.
        if views.index.get(&view) != Some(&i) || !view.resources().contains(&resource) {
            continue;
        }
        views.index.remove(&view);
        let slot = &mut views.list[i as usize];
        slot.live = false;
        // (Below the bits that say a record is no table entry.)
        slot.generation = ((generation + 1) & GENERATIONS).max(1);
        // Kept views of it stop being taken ([`view_at`]); the entry is
        // published again when it holds a view once more.
        publish_generation(i, 0);
        // The view's other resource (a counter) keeps a stale entry, which
        // `forget` of that resource skips.
        views.free.push(i);
    }
}

/// The view the record words `i` and `generation` name: the one they hold
/// whole, or the view of entry `i` if `generation` is still its own.
///
/// Every slot a draw reads is looked up here, several times a draw, by all
/// the list threads at once: even shared, [`VIEWS`]'s lock is a line every
/// reader writes. So each thread keeps the views it looked up ([`KEPT`]) and
/// takes one again while its entry's generation, readable without the lock
/// ([`GENERATIONS_SEEN`]), is still the record's: an entry's view changes only
/// with its generation (released: [`forget`]; then given again: `entry`), and
/// generations only grow, so that is the very test the lock's reading makes.
/// The shapes of placed views never change once made: kept without a test.
fn view_at(i: u32, generation: u32) -> Option<View> {
    match generation >> KIND_SHIFT {
        0 => {
            let key = u64::from(i) << 32 | u64::from(generation);
            let current = || generation_of(i) == Some(generation);
            if let Some(view) = kept_view(key, current)
                && !view.is_evictable()
            {
                return Some(view);
            }
            // An evictable view is never taken from the cache: a cached hit
            // would not refresh its entry's `last_used`, so idle eviction
            // could retire a view still being read. ([`lookup_entry`] touches.)
            let view = views_read().lookup_entry(i, generation, crate::frame::current())?;
            if !view.is_evictable() {
                keep_view(key, &view);
            }
            Some(view)
        }
        CONSTANT => Some(constant_of(i, generation)),
        PLACED => {
            let n = shape_number(i, generation);
            let shape = match kept_shape(n) {
                Some(shape) => shape,
                None => {
                    let shape = *views_read().shapes.get(n)?;
                    keep_shape(n, shape);
                    shape
                }
            };
            Some(placed_view(i, generation, shape))
        }
        _ => None,
    }
}

/// The number of the shape a placed view's record words name.
fn shape_number(i: u32, generation: u32) -> usize {
    (payload(i, generation) >> PLACED_ADDRESS_BITS) as usize
}

/// The placed view of `shape` at the address the record words hold.
fn placed_view(i: u32, generation: u32, (unordered, resource, rest): Shape) -> View {
    let address = payload(i, generation) & ((1 << PLACED_ADDRESS_BITS) - 1);
    let mut desc = [0u32; 16];
    desc[..10].copy_from_slice(&rest[..10]);
    (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
    desc[12..].copy_from_slice(&rest[10..]);
    View::Placed(unordered, resource, desc)
}

/// Entries of [`Views`] whose generation [`view_at`] can read without the
/// lock: chunks of [`GENERATION_CHUNK`], made when first needed (under the
/// write lock) and never freed. 0: the entry holds no view (released) or
/// was never published. Entries beyond these are always looked up under the
/// lock.
static GENERATIONS_SEEN: [std::sync::atomic::AtomicPtr<std::sync::atomic::AtomicU32>; GENERATION_CHUNKS] =
    [const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; GENERATION_CHUNKS];
const GENERATION_CHUNK: usize = 4096;
const GENERATION_CHUNKS: usize = 4096;

/// Entry `i`'s generation as last published, if it has a cell.
/// Whether the record of `i` and `generation` still names a view: whether
/// [`view_at`] finds one, without making it.
pub(crate) fn record_live(i: u32, generation: u32) -> bool {
    match generation >> KIND_SHIFT {
        0 => generation_of(i) == Some(generation),
        CONSTANT => true,
        // (Shapes are append-only and never taken out.)
        PLACED => shape_number(i, generation) < SHAPE_COUNT.load(std::sync::atomic::Ordering::Acquire),
        _ => false,
    }
}

fn generation_of(i: u32) -> Option<u32> {
    use std::sync::atomic::Ordering::Acquire;
    let chunk = GENERATIONS_SEEN.get(i as usize / GENERATION_CHUNK)?.load(Acquire);
    // SAFETY: a published chunk of GENERATION_CHUNK cells, never freed.
    (!chunk.is_null()).then(|| unsafe { &*chunk.add(i as usize % GENERATION_CHUNK) }.load(Acquire))
}

/// Entry `i` now holds its view at `generation` (0: none). Only under
/// [`VIEWS`]'s write lock, which also keeps chunks from being made twice.
fn publish_generation(i: u32, generation: u32) {
    use std::sync::atomic::Ordering::{Acquire, Release};
    let Some(slot) = GENERATIONS_SEEN.get(i as usize / GENERATION_CHUNK) else {
        return;
    };
    let mut chunk = slot.load(Acquire);
    if chunk.is_null() {
        if generation == 0 {
            return;
        }
        let cells: Box<[std::sync::atomic::AtomicU32]> =
            (0..GENERATION_CHUNK).map(|_| std::sync::atomic::AtomicU32::new(0)).collect();
        chunk = Box::leak(cells).as_mut_ptr();
        slot.store(chunk, Release);
    }
    // SAFETY: as in `generation_of`.
    unsafe { &*chunk.add(i as usize % GENERATION_CHUNK) }.store(generation, Release);
}

/// Views a thread looked up, by record words, a slot for each hash of them
/// (one replaces another of the same hash).
const KEPT_VIEWS: usize = 4096;
/// Shapes of placed views a thread looked up, by number, likewise.
const KEPT_SHAPES: usize = 1024;

thread_local! {
    static KEPT: std::cell::RefCell<(Vec<Option<(u64, View)>>, Vec<Option<(usize, Shape)>>)> =
        std::cell::RefCell::new((vec![None; KEPT_VIEWS], vec![None; KEPT_SHAPES]));
}

#[inline]
fn kept_slot<const SLOTS: usize>(key: u64) -> usize {
    debug_assert!(SLOTS.is_power_of_two());
    (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40) as usize & (SLOTS - 1)
}

/// The view this thread kept under `key`, if `current` says its entry still
/// has the record's generation. Checks the thread-local slot first so cache
/// misses avoid two cross-cacheline atomic loads in `generation_of`.
fn kept_view(key: u64, current: impl FnOnce() -> bool) -> Option<View> {
    KEPT.try_with(|kept| {
        let kept = kept.try_borrow().ok()?;
        match &kept.0[kept_slot::<KEPT_VIEWS>(key)] {
            Some((k, view)) if *k == key && current() => Some(view.clone()),
            _ => None,
        }
    })
    .ok()
    .flatten()
}

fn keep_view(key: u64, view: &View) {
    let _ = KEPT.try_with(|kept| {
        if let Ok(mut kept) = kept.try_borrow_mut() {
            kept.0[kept_slot::<KEPT_VIEWS>(key)] = Some((key, view.clone()));
        }
    });
}

fn kept_shape(n: usize) -> Option<Shape> {
    KEPT.try_with(|kept| {
        let kept = kept.try_borrow().ok()?;
        match kept.1[kept_slot::<KEPT_SHAPES>(n as u64)] {
            Some((k, shape)) if k == n => Some(shape),
            _ => None,
        }
    })
    .ok()
    .flatten()
}

fn keep_shape(n: usize, shape: Shape) {
    let _ = KEPT.try_with(|kept| {
        if let Ok(mut kept) = kept.try_borrow_mut() {
            kept.1[kept_slot::<KEPT_SHAPES>(n as u64)] = Some((n, shape));
        }
    });
}

/// The words of the record at `handle`, if they are a view's.
pub(crate) fn record_at(handle: u64) -> Option<[u32; 3]> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    (words[0] == VIEW_TAG).then_some(words)
}

/// The view recorded at `handle`, if one is (and its resource is alive).
pub(crate) fn view(handle: u64) -> Option<View> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    if tag != VIEW_TAG {
        return None;
    }
    view_at(i, generation)
}

/// A description of `N` words, if the title passes one.
fn words<const N: usize>(desc: *const [u32; N]) -> Option<[u32; N]> {
    // SAFETY: the title passes a description or null.
    (!desc.is_null()).then(|| unsafe { desc.read_unaligned() })
}

/// Device method.
pub(crate) extern "system" fn create_cbv(_: This, desc: *const [u32; 4], handle: u64) {
    if let Some([lo, hi, size, _]) = words(desc) {
        let address = u64::from(lo) | u64::from(hi) << 32;
        record(handle, View::Constant(address, size));
    }
}

/// Device method.
pub(crate) extern "system" fn create_srv(
    _: This,
    resource: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    record(handle, View::Shader(resource as usize, words(desc)));
}

/// Device method.
pub(crate) extern "system" fn create_uav(
    _: This,
    resource: This,
    counter: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    let view = View::Unordered(resource as usize, counter as usize, words(desc));
    record(handle, view);
}

/// Device methods 0x230 and 0x238: shader resource and unordered access
/// views of memory the title placed itself, `(resource desc, view desc,
/// handle)`.
pub(crate) extern "system" fn create_placed_srv(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        record(handle, View::Placed(false, resource, desc));
    }
}

pub(crate) extern "system" fn create_placed_uav(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        record(handle, View::Placed(true, resource, desc));
    }
}

/// Device method.
pub(crate) extern "system" fn create_sampler(_: This, desc: *const [u32; 13], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::Sampler(desc));
    }
}

/// Device method 0x1e8.
pub(crate) extern "system" fn create_sampler_x(_: This, desc: *const [u32; 27], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::ConsoleSampler(desc));
    }
}

/// Device method: `count` descriptors of `kind` from `src` to `dst`.
pub(crate) extern "system" fn copy_simple(_: This, count: u32, dst: u64, src: u64, kind: u32) {
    let Some(step) = increment(kind).map(u64::from) else {
        return;
    };
    let len = u64::from(count) * step;
    if dst != 0 && src != 0 {
        // SAFETY: both ranges are descriptor slots the title owns.
        #[cfg(windows)]
        unsafe {
            crate::titlewrite::put(dst as *mut u8, src as *const u8, len as usize)
        };
        // SAFETY: as above.
        #[cfg(not(windows))]
        unsafe {
            std::ptr::copy(src as *const u8, dst as *mut u8, len as usize)
        };
        #[cfg(windows)]
        for i in 0..u64::from(count) {
            mirror(dst + i * step);
        }
    }
}

/// Device method: ranges of descriptors (start and count each) gathered
/// from the sources and scattered to the destinations, in order.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn copy(
    _: This,
    dst_ranges: u32,
    dst_starts: *const u64,
    dst_sizes: *const u32,
    src_ranges: u32,
    src_starts: *const u64,
    src_sizes: *const u32,
    kind: u32,
) {
    let Some(step) = increment(kind) else {
        return;
    };
    // Each range as (start, count); a null size array means one descriptor
    // per range.
    let ranges = |n: u32, starts: *const u64, sizes: *const u32| -> Vec<(u64, u32)> {
        (0..n as usize)
            .map(|i| {
                // SAFETY: the title passes `n` starts and sizes (or null sizes).
                unsafe {
                    (
                        *starts.add(i),
                        if sizes.is_null() { 1 } else { *sizes.add(i) },
                    )
                }
            })
            .collect()
    };
    if dst_starts.is_null() || src_starts.is_null() {
        return;
    }
    let src = ranges(src_ranges, src_starts, src_sizes);
    let mut dst = ranges(dst_ranges, dst_starts, dst_sizes).into_iter();
    let (mut to, mut room) = dst.next().unwrap_or((0, 0));
    for (mut from, mut left) in src {
        while left > 0 {
            while room == 0 {
                let Some(next) = dst.next() else { return };
                (to, room) = next;
            }
            let n = left.min(room);
            copy_simple(std::ptr::null(), n, to, from, kind);
            let bytes = u64::from(n) * u64::from(step);
            (to, from, room, left) = (to + bytes, from + bytes, room - n, left - n);
        }
    }
}

/// The view recorded at `handle`, if one is.
pub(crate) fn rtv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, RTV_TAG)
}

/// The depth view recorded at `handle`, if one is.
pub(crate) fn dsv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, DSV_TAG)
}

fn tagged_record(handle: u64, tag: u32) -> Option<RtvRecord> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let record = unsafe { (handle as *const RtvRecord).read_unaligned() };
    (record.tag == tag).then_some(record)
}

/// Device method.
pub(crate) extern "system" fn create_heap(
    _: This,
    desc_ptr: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&(mut desc)) = (unsafe { desc_ptr.as_ref() }) else {
        return E_INVALIDARG;
    };
    if desc.kind == UNBOUNDED_SAMPLERS {
        // Samplers whose border colours come from a short table: kept as
        // a plain sampler heap.
        desc.kind = SAMPLERS;
    }
    let Some(size) = increment(desc.kind).map(|i| u64::from(i) * u64::from(desc.count.max(1)))
    else {
        return E_INVALIDARG;
    };
    // SAFETY: read only as a hint: a title that passes the plain
    // description has its own stack or data after it.
    let placement = unsafe { desc_ptr.add(1).cast::<Placement>().read_unaligned() };
    // shortcut: a placement is recognised by its size matching the count,
    // since the plain and extended descriptions share the slot and the
    // interface version; find the flag that tells them apart if a title
    // trips over this.
    let placed = placement.address != 0 && placement.size == size;
    tracing::debug!(?desc, placed, "descriptor heap");
    let (start, memory) = if placed {
        if placement.address.checked_add(size).is_none() {
            return E_INVALIDARG;
        }
        (placement.address, None)
    } else {
        match Memory::zeroed(size, 64) {
            Ok(memory) => (memory.address(), Some(memory)),
            Err(hr) => return hr,
        }
    };
    let visible = desc.flags & SHADER_VISIBLE != 0 && matches!(desc.kind, VIEWS_KIND | SAMPLERS);
    let heap = Box::new(Heap {
        object: Object::new(&FUNCTIONS),
        desc,
        start,
        memory,
        #[cfg(windows)]
        host: std::sync::OnceLock::new(),
        #[cfg(windows)]
        pending: Default::default(),
        #[cfg(windows)]
        written: (placed && visible)
            .then(|| crate::watch::track(start as usize, size as usize, true))
            .flatten(),
    });
    // Renderer port #2: the title's own stores tell this heap's slots.
    #[cfg(windows)]
    if placed && visible && desc.kind == VIEWS_KIND {
        crate::port_descriptors::adopt(start, desc.count);
    }
    #[cfg(windows)]
    if visible {
        let at = std::ptr::from_ref::<Heap>(&heap) as usize;
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.push((start, start + size, at));
    }
    #[cfg(not(windows))]
    let _ = visible;
    object::hand_out(DESCRIPTOR_HEAP, heap, iid, &HEAP_IIDS, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &HEAP_IIDS).then_some(this);
    object::answer(DESCRIPTOR_HEAP, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}
extern "system" fn desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(heap(this).desc) };
    }
}
/// The same address for the CPU and the GPU start.
extern "system" fn start(this: This) -> u64 {
    heap(this).start
}

/// IUnknown 3, object 4, device child 1, heap 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<DESCRIPTOR_HEAP, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = desc as *const (); // 0x40
    f[9] = start as *const (); // 0x48 CPU
    f[10] = start as *const (); // 0x50 GPU
    Table(f)
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::{S_OK, slot};

    /// A waiting texture's slot written again in a later frame is a draw's
    /// (made); written twice in one frame, or another slot written, is not.
    #[test]
    fn a_slot_written_again_in_a_later_frame_with_a_waiting_texture_is_told() {
        let mut slots = Vec::new();
        assert!(!note_waiting(&mut slots, 0x100, 10));
        assert!(!note_waiting(&mut slots, 0x100, 10));
        assert!(!note_waiting(&mut slots, 0x200, 11));
        assert!(note_waiting(&mut slots, 0x100, 12));
        assert!(!note_waiting(&mut slots, 0x100, 12));
        assert!(note_waiting(&mut slots, 0x200, 13));
        assert_eq!(slots, vec![(0x100, 12), (0x200, 13)]);
    }

    /// Written again, a texture the title fills is made; a target, whether
    /// a slot reads or writes it, waits for the recorded command that
    /// renders, dispatches into, clears or copies into it, unless switched.
    #[test]
    fn only_textures_whose_copy_holds_something_are_made_when_written_again() {
        // The title fills it: made.
        assert!(made_again(true, false, false, false));
        assert!(made_again(true, true, false, false));
        // A target a slot reads, or writes: it waits for a recorded command.
        assert!(!made_again(false, false, false, false));
        assert!(!made_again(false, true, false, false));
        // `VICTORY_WAITING_AGAIN_WRITES=1`: the one a slot writes is made.
        assert!(made_again(false, true, false, true));
        assert!(!made_again(false, false, false, true));
        // `VICTORY_WAITING_AGAIN_TARGETS=1`: any.
        assert!(made_again(false, false, true, false));
    }

    /// What newer titles pass; tests use it throughout, so that reading the
    /// placement stays inside the value.
    #[repr(C)]
    struct Extended(HeapDesc, Placement);

    fn create(desc: HeapDesc, placement: Placement, out: &mut This) -> HRESULT {
        let extended = Extended(desc, placement);
        create_heap(std::ptr::null(), &extended.0, &HEAP_IIDS[0], out)
    }

    #[cfg(windows)]
    #[test]
    fn raw_heap_sync_stops_before_dynamic_host_slots() {
        let start = 0x1000usize;
        let step = 32;
        let capped = 5;
        assert_eq!(
            changed_slots(
                start + 3 * step + 4,
                start + 4 * step + 8,
                start,
                step as u64,
                capped
            ),
            3..5
        );
        assert_eq!(
            changed_slots(
                start + 6 * step,
                start + 9 * step,
                start,
                step as u64,
                capped
            ),
            5..5
        );
    }

    #[test]
    fn heaps_hold_count_descriptors_from_their_start() {
        let null = std::ptr::null();
        let desc = HeapDesc {
            kind: 0,
            count: 1000,
            flags: 1,
            nodes: 0,
        };
        let none = Placement {
            address: 0,
            size: 0,
        };
        let mut h = null;
        assert_eq!(create(desc, none, &mut h), S_OK);
        let cpu = slot::<extern "system" fn(This) -> u64>(h, 0x48)(h);
        assert_eq!(cpu % 64, 0);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), cpu);
        assert_eq!(increment_size(null, 0), 32);
        // SAFETY: the heap holds 1000 descriptors of 32 bytes.
        unsafe { (cpu as *mut u8).add(999 * 32 + 31).write(1) };
        assert_eq!(increment_size(null, 9), 0);
        let bad = HeapDesc { kind: 9, ..desc };
        assert_eq!(create(bad, none, &mut h), E_INVALIDARG);
    }

    /// A descriptor copied into a placed heap as bytes is mirrored before
    /// the next submission, even though no descriptor method saw the copy.
    #[cfg(windows)]
    #[test]
    fn records_copied_as_bytes_are_made_at_the_next_sync() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        // SAFETY: reserves and commits a single write-watch page with valid Win32 flags.
        let memory = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                crate::watch::PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        };
        assert!(!memory.is_null());
        let desc = HeapDesc {
            kind: SAMPLERS,
            count: 64,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let placement = Placement {
            address: memory as u64,
            size: 64 * 16,
        };
        let mut h: This = std::ptr::null();
        assert_eq!(create(desc, placement, &mut h), S_OK);
        if let Some(host) = heap(h).host() {
            let mut elsewhere = [0u64; 2];
            let source = elsewhere.as_mut_ptr() as u64;
            let sampler = [21, 3, 3, 3, 0, 1, 0, 0, 0, 0, 0, 0x7f7f_ffff, 0];
            create_sampler(std::ptr::null(), &sampler, source);
            // SAFETY: the heap slot and source both hold 16 descriptor bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    source as *const u8,
                    memory.cast::<u8>().add(5 * 16),
                    16,
                )
            };
            assert!(!host.made(5));
            sync_heaps();
            assert!(host.made(5));
        }
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
        // SAFETY: this allocation belongs to the test.
        unsafe { VirtualFree(memory, 0, MEM_RELEASE) };
    }

    #[test]
    fn views_survive_copies() {
        let null = std::ptr::null();
        let mut heap = vec![0u64; 4 * 8]; // four 32-byte slots
        let at = |i: usize| heap.as_ptr() as u64 + 32 * i as u64;
        let (s0, s1, s2, s3) = (at(0), at(1), at(2), at(3));
        create_cbv(null, &[0x1000, 1, 256, 0], s0);
        assert_eq!(view(s0), Some(View::Constant(0x1_0000_1000, 256)));
        create_srv(null, null, std::ptr::null(), s1);
        assert_eq!(view(s1), Some(View::Shader(0, None)));
        // The same view twice is one entry.
        create_srv(null, null, std::ptr::null(), s2);
        // SAFETY: both slots are in `heap`.
        assert_eq!(unsafe { *(s1 as *const [u32; 3]) }, unsafe {
            *(s2 as *const [u32; 3])
        });
        // Two ranges of one into one range of two.
        let (dst, dst_n, src, src_n) = ([s2], [2u32], [s0, s1], [1u32, 1]);
        copy(
            null,
            1,
            dst.as_ptr(),
            dst_n.as_ptr(),
            2,
            src.as_ptr(),
            src_n.as_ptr(),
            0,
        );
        assert_eq!(view(s2), view(s0));
        assert_eq!(view(s3), view(s1));
        assert_eq!(view(at(0) + 8), None);
        heap[0] = 0;
    }

    /// Constant buffer views are named whole in their records: any address
    /// a program can have, any size below 16 KiB, multiples of 256 bytes
    /// up to 4 MiB; what does not fit says so.
    #[test]
    fn constant_views_fit_their_records() {
        let top = (1u64 << CONSTANT_ADDRESS_BITS) - 1;
        for address in [0u64, 0x100, 0x2602_0000, 0xd_6b60_0000, 0x7ffd_a34f_0000, top] {
            for size in [0u32, 1, 255, 256, 4000, (1 << 14) - 1, 1 << 14, 65536, (1 << 22) - 256] {
                let [i, generation] = constant_words(address, size).expect("fits");
                assert_eq!(generation >> KIND_SHIFT, CONSTANT);
                assert_eq!(view_at(i, generation), Some(View::Constant(address, size)), "{address:#x} {size}");
            }
        }
        assert_eq!(constant_words(top + 1, 256), None, "an address past 47 bits");
        assert_eq!(constant_words(0x1000, (1 << 14) + 1), None, "16 KiB or more, no multiple of 256");
        assert_eq!(constant_words(0x1000, 1 << 22), None, "4 MiB");
        // Different views never share their words.
        assert_ne!(constant_words(0x1000, 256), constant_words(0x1000, 512));
        assert_ne!(constant_words(0x1000, 256), constant_words(0x1100, 256));
        assert_ne!(constant_words(0x1000, 1 << 14), constant_words(0x1000, 64));
    }

    /// The leak of 2026-11-28: descriptions made on the title's stack, with
    /// other garbage in their filler each time, are one shape. What means
    /// something is kept: each such word makes another shape, and comes back.
    #[test]
    fn filler_makes_no_shapes() {
        if !inline() || !blanks_filler() {
            return;
        }
        let slots = [0u64; 4];
        let at = slots.as_ptr() as u64;
        let null = std::ptr::null();
        // A 2D texture of a size no other test uses, and a view of it.
        let resource = |g: u32| -> [u32; 14] { [3, g, 0, 0, 7877, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, g] };
        let shader = |g: u32, level: u32| -> [u32; 16] { [98, 4, 0x1688, g, level, 5, 0, 0, g, g, 0x1000, 13, g, g, g, g] };
        let unordered = |g: u32| -> [u32; 16] { [28, 4, 1, 0, g, g, g, g, g, g, 0x1000, 13, g, g, g, g] };
        let shapes = || VIEWS.read().unwrap().shapes.iter().filter(|s| s.1[4] == 7877).count();
        for g in 1..5_000 {
            create_placed_srv(null, &resource(g), &shader(g, 0), at);
            create_placed_uav(null, &resource(g), &unordered(g), at);
        }
        assert_eq!(shapes(), 2, "one shader view's shape, one unordered one's");
        create_placed_srv(null, &resource(9), &shader(9, 3), at);
        assert_eq!(shapes(), 3, "another level is another shape");
        assert_eq!(view(at), Some(View::Placed(false, resource(0), shader(0, 3))));
    }

    /// Every word of every dimension that means something is kept: what the
    /// host makes its view of is what the title described.
    #[test]
    fn meaningful_words_are_kept() {
        let kept = |unordered: bool, dimension: u32| {
            let mut d: [u32; 16] = std::array::from_fn(|k| 0x100 + k as u32);
            d[1] = dimension;
            let r: [u32; 14] = std::array::from_fn(|k| 0x200 + k as u32);
            let (resource, v) = meaningful(unordered, &r, &d);
            assert_eq!((v[0], v[1], v[10], v[11]), (d[0], d[1], d[10], d[11]), "format, dimension and the address");
            assert_eq!(v[12..], [0; 4], "nothing reads what follows it");
            let same: Vec<usize> = (0..14).filter(|&k| resource[k] == r[k]).collect();
            assert_eq!(same, [0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
            (2..10).filter(|&k| v[k] == d[k]).collect::<Vec<_>>()
        };
        assert_eq!(kept(false, 1), [2, 4, 5, 6, 7, 8]);
        assert_eq!(kept(false, 2), [2, 4, 5, 6]);
        assert_eq!(kept(false, 3), [2, 4, 5, 6, 7, 8]);
        assert_eq!(kept(false, 4), [2, 4, 5, 6, 7]);
        assert_eq!(kept(false, 5), [2, 4, 5, 6, 7, 8, 9]);
        assert_eq!(kept(false, 6), [2]);
        assert_eq!(kept(false, 7), [2, 4, 5]);
        assert_eq!(kept(false, 8), [2, 4, 5, 6]);
        assert_eq!(kept(false, 9), [2, 4, 5, 6]);
        assert_eq!(kept(false, 10), [2, 4, 5, 6, 7, 8]);
        assert_eq!(kept(true, 1), [2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(kept(true, 2), [2]);
        assert_eq!(kept(true, 3), [2, 3, 4]);
        assert_eq!(kept(true, 4), [2, 3]);
        assert_eq!(kept(true, 5), [2, 3, 4, 5]);
        assert_eq!(kept(true, 8), [2, 3, 4]);
        for unknown in [0, 11, 12, 0x7a70_0001] {
            assert_eq!(kept(false, unknown), (2..10).collect::<Vec<_>>());
        }
    }

    /// The layouts are what [`meaningful`] goes by.
    #[cfg(windows)]
    #[test]
    fn meaningful_words_are_where_the_layouts_say() {
        use std::mem::offset_of;
        use windows::Win32::Graphics::Direct3D12::*;
        assert_eq!(offset_of!(D3D12_SHADER_RESOURCE_VIEW_DESC, Anonymous), 16);
        assert_eq!(offset_of!(D3D12_UNORDERED_ACCESS_VIEW_DESC, Anonymous), 8);
        assert_eq!((size_of::<D3D12_TEX2D_SRV>(), size_of::<D3D12_TEX2D_ARRAY_SRV>()), (16, 24));
        assert_eq!((size_of::<D3D12_TEX1D_ARRAY_SRV>(), size_of::<D3D12_TEXCUBE_ARRAY_SRV>()), (20, 20));
        assert_eq!((size_of::<D3D12_TEX1D_SRV>(), size_of::<D3D12_TEX3D_SRV>(), size_of::<D3D12_TEXCUBE_SRV>()), (12, 12, 12));
        assert_eq!((size_of::<D3D12_TEX2DMS_ARRAY_SRV>(), offset_of!(D3D12_BUFFER_SRV, Flags)), (8, 16));
        assert_eq!((size_of::<D3D12_TEX1D_UAV>(), size_of::<D3D12_TEX2D_UAV>(), size_of::<D3D12_TEX3D_UAV>()), (4, 8, 12));
        assert_eq!((size_of::<D3D12_TEX1D_ARRAY_UAV>(), size_of::<D3D12_TEX2D_ARRAY_UAV>()), (12, 16));
        assert_eq!(offset_of!(D3D12_BUFFER_UAV, Flags), 24);
        assert_eq!(offset_of!(D3D12_RESOURCE_DESC, Alignment), 8);
        assert_eq!((offset_of!(D3D12_RESOURCE_DESC, Flags), size_of::<D3D12_RESOURCE_DESC>()), (48, 56));
    }

    /// The log's summary counts the values each word takes.
    #[test]
    fn shapes_are_summed_up_word_by_word() {
        let shapes: Vec<Shape> = (0..10).map(|n| (n % 2 == 1, [n % 5; 14], [n; 14])).collect();
        let text = shapes_differ_in(&shapes);
        assert!(text.contains("resource [5, 5,") && text.contains("[10, 10,"), "{text}");
    }

    /// The leak of run 65: a title that writes constant buffer views and
    /// views of placed memory at ever new addresses adds nothing to the
    /// table; one shape stands for all the placed views alike.
    #[test]
    fn views_at_new_addresses_add_no_entries() {
        if !inline() {
            return;
        }
        let null = std::ptr::null();
        let slots = [0u64; 4];
        let at = slots.as_ptr() as u64;
        // A resource description and a view no other test uses.
        // (Of words that mean something: the others do not come back.)
        let resource: [u32; 14] = std::array::from_fn(|k| if matches!(k, 1 | 13) { 0 } else { 0x5ee0_0000 + k as u32 });
        let mut desc: [u32; 16] = std::array::from_fn(|k| if k > 11 { 0 } else { 0x7a70_0000 + k as u32 });
        let mine = |v: &View| match v {
            View::Constant(address, _) => (0x6_0000_0000..0x6_1000_0000).contains(address),
            View::Placed(_, r, _) => *r == resource,
            _ => false,
        };
        let entries = || VIEWS.read().unwrap().list.iter().filter(|e| e.live && mine(&e.view)).count();
        let shapes = || VIEWS.read().unwrap().shapes.iter().filter(|s| s.1 == resource).count();
        for n in 0..20_000u64 {
            let address = 0x6_0000_0000 + n * 0x100;
            create_cbv(null, &[address as u32, (address >> 32) as u32, 512, 0], at);
            assert_eq!(view(at), Some(View::Constant(address, 512)));
            let placed = 0xd_4940_0000 + n * 0x1_0000;
            (desc[10], desc[11]) = (placed as u32, (placed >> 32) as u32);
            create_placed_srv(null, &resource, &desc, at);
            assert_eq!(view(at), Some(View::Placed(false, resource, desc)));
        }
        assert_eq!(entries(), 0, "no table entries");
        assert_eq!(shapes(), 1, "one shape for 20,000 placed views");
        // The same shape, unordered: another shape.
        create_placed_uav(null, &resource, &desc, at);
        assert_eq!(view(at), Some(View::Placed(true, resource, desc)));
        assert_eq!(shapes(), 2);
        // Placed memory past 1 TiB (not title memory) is a table entry.
        (desc[10], desc[11]) = (0, 0x100);
        create_placed_srv(null, &resource, &desc, at);
        assert_eq!(view(at), Some(View::Placed(false, resource, desc)));
        assert_eq!(entries(), 1);
        // A record's words are the same for the same view (the host knows
        // a slot's view by them), and differ with the address.
        // SAFETY: both handles are slots of 32 bytes above.
        let words = |handle: u64| unsafe { *(handle as *const [u32; 3]) };
        let other = [0u64; 4];
        create_cbv(null, &[0x40, 6, 512, 0], at);
        create_cbv(null, &[0x40, 6, 512, 0], other.as_ptr() as u64);
        assert_eq!(words(at), words(other.as_ptr() as u64));
        create_cbv(null, &[0x140, 6, 512, 0], other.as_ptr() as u64);
        assert_ne!(words(at), words(other.as_ptr() as u64));
    }

    /// A released resource's views go stale; the same view of a new
    /// resource at the same address is a new record.
    #[test]
    fn views_die_with_their_resource() {
        let null = std::ptr::null();
        let slots = [0u64; 2 * 4];
        let (a, b) = (slots.as_ptr() as u64, slots.as_ptr() as u64 + 32);
        let resource = 0x7777_0000usize as This;
        create_srv(null, resource, std::ptr::null(), a);
        assert_eq!(view(a), Some(View::Shader(0x7777_0000, None)));
        forget(0x7777_0000);
        assert_eq!(view(a), None, "stale after release");
        create_srv(null, resource, std::ptr::null(), b);
        assert_eq!(view(b), Some(View::Shader(0x7777_0000, None)));
        // SAFETY: both slots are in `slots`.
        let (old, new) = unsafe { (*(a as *const [u32; 3]), *(b as *const [u32; 3])) };
        assert_ne!(old, new, "a new generation");
    }

    /// Views this thread keeps ([`view_at`]) go stale with their entry: a
    /// view looked up many times, its resource released and its entry given
    /// to a view of another resource, is never seen through the old record,
    /// here or on another thread, and the new record gives the new view.
    #[test]
    fn kept_views_die_with_their_entry() {
        let null = std::ptr::null();
        let slots = [0u64; 3 * 4];
        let (a, b, c) = (slots.as_ptr() as u64, slots.as_ptr() as u64 + 32, slots.as_ptr() as u64 + 64);
        let first = 0x7778_0000usize as This;
        create_srv(null, first, std::ptr::null(), a);
        for _ in 0..3 {
            assert_eq!(view(a), Some(View::Shader(0x7778_0000, None)));
        }
        // SAFETY: the slots are in `slots`.
        let old = unsafe { *(a as *const [u32; 3]) };
        forget(0x7778_0000);
        assert_eq!(view(a), None, "stale after release, though kept");
        // The freed entry (or another) for a view of another resource.
        let second = 0x7779_0000usize as This;
        create_srv(null, second, std::ptr::null(), b);
        assert_eq!(view(b), Some(View::Shader(0x7779_0000, None)));
        assert_eq!(view(a), None, "the old record names nothing, whatever its entry holds now");
        let (a2, b2) = (a, b);
        std::thread::spawn(move || {
            assert_eq!(view(a2), None);
            assert_eq!(view(b2), Some(View::Shader(0x7779_0000, None)));
        })
        .join()
        .unwrap();
        // The old words written into another slot still name nothing.
        // SAFETY: as above.
        unsafe { (c as *mut [u32; 3]).write(old) };
        assert_eq!(view(c), None);
    }

    /// A record is live ([`record_live`]) exactly when [`view_at`] finds its
    /// view: a table entry's until its resource is released, a constant
    /// buffer's always.
    #[test]
    fn a_record_is_live_while_its_view_is_found() {
        let slots = [0u64; 3 * 2];
        let (a, b) = (slots.as_ptr() as u64, slots.as_ptr() as u64 + 32);
        let texture = 0x777a_0000usize as This;
        create_srv(std::ptr::null(), texture, std::ptr::null(), a);
        // SAFETY: the slots are in `slots`.
        let [_, i, generation] = unsafe { *(a as *const [u32; 3]) };
        assert!(record_live(i, generation) && view_at(i, generation).is_some());
        assert!(!record_live(i, generation + 1) && view_at(i, generation + 1).is_none());
        forget(0x777a_0000);
        assert!(!record_live(i, generation) && view_at(i, generation).is_none());
        // A constant buffer view's description: its address (two words) and size.
        let constant = [0x10_0000u32, 0, 256, 0];
        create_cbv(std::ptr::null(), &constant, b);
        // SAFETY: as above.
        let [_, i, generation] = unsafe { *(b as *const [u32; 3]) };
        assert!(record_live(i, generation) && view_at(i, generation).is_some());
    }

    /// The title places its shader-visible heap in its own memory
    /// and checks that the heap starts there.
    #[test]
    fn placed_heaps_start_at_the_title_memory() {
        let mut memory = vec![0u8; 64 * 32];
        let address = memory.as_mut_ptr() as u64;
        let desc = HeapDesc {
            kind: 0,
            count: 64,
            flags: 1,
            nodes: 1,
        };
        let mut h = std::ptr::null();
        assert_eq!(
            create(
                desc,
                Placement {
                    address,
                    size: 64 * 32
                },
                &mut h
            ),
            S_OK
        );
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), address);
        // A size that does not match the count is not a placement.
        assert_eq!(create(desc, Placement { address, size: 7 }, &mut h), S_OK);
        assert_ne!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
    }

    /// Inline placed-view shapes are bounded: once the cap is reached, new
    /// shapes overflow into the evictable table instead of growing the shape
    /// list and its index for the rest of the run.
    #[test]
    fn placed_shapes_are_bounded() {
        let mut views = Views::with_shape_cap(4);
        let mut overflowed = Vec::new();
        for n in 0..10u32 {
            let mut resource = [0u32; 14];
            resource[0] = n;
            let mut desc = [0u32; 16];
            let address = 0x1_0000_0000u64 + u64::from(n) * 0x1000;
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            let (shape, _) = shape_of(false, &resource, &desc);
            let view = View::Placed(false, resource, desc);
            match views.shape(shape) {
                Some(at) => assert!(at < 4, "an inline shape below the cap"),
                None => {
                    let words = views.entry(view.clone(), 1);
                    overflowed.push((words[0], words[1], view));
                }
            }
        }
        assert_eq!(views.shapes.len(), 4, "shapes capped at 4");
        assert_eq!(views.list.len(), 6, "the other 6 overflowed into the table");
        for (i, generation, expected) in overflowed {
            assert_eq!(views.lookup_entry(i, generation, 2), Some(expected));
        }
    }

    /// Idle placed/constant entries are retired a slice at a time, and their
    /// slots reused; stale records of a retired entry resolve to nothing,
    /// never to the view that took its slot.
    #[test]
    fn idle_eviction_retires_stale_views_and_reuses_slots() {
        let mut views = Views::with_shape_cap(0);
        let mut handles = Vec::new();
        for n in 0..100u32 {
            let mut resource = [0u32; 14];
            resource[0] = 0x1000 + n;
            let mut desc = [0u32; 16];
            desc[0] = n;
            let view = View::Placed(false, resource, desc);
            let words = views.entry(view.clone(), 10);
            handles.push((words, view));
        }
        assert_eq!(views.list.len(), 100);
        // Keep the first 10 entries active at the idle horizon.
        for ([i, generation], expected) in &handles[..10] {
            assert_eq!(views.lookup_entry(*i, *generation, 1_800), Some(expected.clone()));
        }
        // Two 64-entry slices cover all 100 entries at frame 1_810.
        let evicted = views.evict_idle_slice(1_810, IDLE_EVICT_FRAMES, 64)
            + views.evict_idle_slice(1_810, IDLE_EVICT_FRAMES, 64);
        assert_eq!(evicted, 90);
        assert_eq!(views.free.len(), 90);
        for ([i, generation], expected) in &handles[..10] {
            assert_eq!(views.lookup_entry(*i, *generation, 1_811), Some(expected.clone()));
        }
        for ([i, generation], _) in &handles[10..] {
            assert_eq!(views.lookup_entry(*i, *generation, 1_811), None, "a retired entry names nothing");
        }
        // Fresh views reuse the 90 freed slots without growing the table.
        for n in 0..90u32 {
            let mut resource = [0u32; 14];
            resource[0] = 0x2000 + n;
            let view = View::Placed(true, resource, [n; 16]);
            let [i, generation] = views.entry(view.clone(), 1_812);
            assert_eq!(views.lookup_entry(i, generation, 1_812), Some(view));
        }
        assert_eq!(views.list.len(), 100, "the table did not grow");
        assert_eq!(views.free.len(), 0);
        for ([i, generation], _) in &handles[10..] {
            assert_eq!(views.lookup_entry(*i, *generation, 1_813), None, "stale after reuse");
        }
    }

    /// Eviction only retires views without an owning resource: buffers,
    /// textures, unordered access and samplers stay for the run.
    #[test]
    fn idle_eviction_never_retires_resource_views_or_samplers() {
        let mut views = Views::with_shape_cap(0);
        let srv = views.entry(View::Shader(0xdead_beef, None), 1);
        let uav = views.entry(View::Unordered(0xdead_beef, 0, None), 1);
        let sampler = views.entry(View::Sampler([1; 13]), 1);
        let console_sampler = views.entry(View::ConsoleSampler([2; 27]), 1);
        let constant = views.entry(View::Constant(0x1000, 256), 1);
        let evicted = views.evict_idle_slice(10_000, IDLE_EVICT_FRAMES, 64);
        assert_eq!(evicted, 1, "only the resource-less constant entry retired");
        assert!(views.lookup_entry(srv[0], srv[1], 10_001).is_some());
        assert!(views.lookup_entry(uav[0], uav[1], 10_001).is_some());
        assert!(views.lookup_entry(sampler[0], sampler[1], 10_001).is_some());
        assert!(views.lookup_entry(console_sampler[0], console_sampler[1], 10_001).is_some());
        assert_eq!(views.lookup_entry(constant[0], constant[1], 10_001), None);
    }
}
