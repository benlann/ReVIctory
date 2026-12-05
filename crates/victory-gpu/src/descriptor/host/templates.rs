//! Per-list descriptor caches, pending copy batches, table templates, and thread-local MirrorCache.

use super::*;

/// The resources a list's fresh tables show, one reference each, held by the
/// list until it has run (`crate::draw::State`, `VICTORY_LIST_HOLDS`, on; `0`:
/// each dynamic slot keeps its own, [`HostHeap::keep`]). A slot keeping its
/// own took a lock, a reference and a retirement for every entry of every
/// table made afresh, the references to the same few resources from every
/// translating thread at once: in a profile while moving, a fifth of those
/// threads' time. The list's slots are made null before they are given back
/// ([`HostHeap::null_range`]), so that none shows what the list let go of.
/// (A slot made so keeps whatever it kept before until made otherwise.)
pub(crate) type Held = std::collections::HashMap<usize, ID3D12Resource, std::hash::BuildHasherDefault<crate::host::AddressHash>>;

/// Whether a list's dynamic slots are made null views before they are
/// given back (`VICTORY_NULL_RELEASED`, on; `0`: not). Done on
/// `victory-later`, before the slots are given back (`crate::draw::State`):
/// on the thread that lands flights it was a fifth of that thread's time.
/// Without it a slot given back shows what its list held, freed later, to a
/// shader that picks a slot by a wrong index (session n02).
pub(crate) const fn null_released() -> bool {
    true
}

/// Whether lists hold what their tables show ([`Held`]).
pub(crate) const fn list_holds() -> bool {
    true
}

/// `resource` held by `held`, a reference taken the first time.
pub(super) fn hold(held: &mut Held, resource: Option<&ID3D12Resource>) {
    if let Some(r) = resource {
        held.entry(windows::core::Interface::as_raw(r) as usize).or_insert_with(|| r.clone());
    }
}

/// A block of null buffer views in a heap the card does not see, copied over
/// ranges of slots ([`HostHeap::null_range`]).
pub(super) fn nulls() -> Option<(D3D12_CPU_DESCRIPTOR_HANDLE, u32)> {
    const N: u32 = 4096;
    struct Block {
        _heap: ID3D12DescriptorHeap,
        start: usize,
    }
    // SAFETY: descriptor heaps are free-threaded; the block is only read.
    unsafe impl Send for Block {}
    // SAFETY: as above.
    unsafe impl Sync for Block {}
    static BLOCK: std::sync::OnceLock<Option<Block>> = std::sync::OnceLock::new();
    let block = BLOCK.get_or_init(|| {
        let host = host()?;
        // SAFETY: plain object creation; views made in its own slots.
        unsafe {
            let heap: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: N,
                    ..Default::default()
                })
                .ok()?;
            let step = host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let start = heap.GetCPUDescriptorHandleForHeapStart().ptr;
            for i in 0..N as usize {
                null_buffer_view(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start + i * step });
            }
            Some(Block { _heap: heap, start })
        }
    });
    block.as_ref().map(|b| (D3D12_CPU_DESCRIPTOR_HANDLE { ptr: b.start }, N))
}

impl HostHeap {
    /// Slots `first..first + n` and their raw twins are null views (a
    /// list's, before they are given back: [`Held`]).
    pub(crate) fn null_range(&self, first: u32, n: u32) {
        if self.sampler {
            return;
        }
        for index in first..first + n {
            self.size_is(index, 0);
        }
        let (Some(host), Some((nulls, most))) = (host(), nulls()) else {
            return;
        };
        let copy = |to: u32, count: u32| {
            let mut done = 0;
            while done < count {
                let k = (count - done).min(most);
                // SAFETY: slots of our heap, and null views of a heap the
                // card does not see.
                unsafe {
                    host.device
                        .CopyDescriptorsSimple(k, self.cpu(to + done), nulls, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                };
                done += k;
            }
        };
        copy(first, n);
        let end = (first + n).min(self.twins.len() as u32);
        if first < end {
            let mut twin_min = u32::MAX;
            let mut twin_max = 0u32;
            for (offset, made) in self.twins[first as usize..end as usize].iter().enumerate() {
                if made.load(std::sync::atomic::Ordering::Relaxed) {
                    made.store(false, std::sync::atomic::Ordering::Relaxed);
                    let idx = first + offset as u32;
                    twin_min = twin_min.min(idx);
                    twin_max = twin_max.max(idx);
                }
            }
            if twin_min <= twin_max {
                copy(self.raw + twin_min, twin_max - twin_min + 1);
            }
        }
    }
}

/// What is known of a record a list's tables hold, in that recording of the
/// list ([`HostHeap::make_listed`]).
#[derive(Clone, Copy)]
pub(crate) struct Listed {
    pub(crate) kind: Option<victory_shader::native::ResourceType>,
    pub(crate) texture: bool,
    /// Read at this epoch of the list ([`crate::host::HostList::epoch`]) with
    /// this depth target tested: up to date; and whether it is that target's.
    pub(crate) ready: (u64, usize, bool),
    /// The title's slot last noted for it, and whether the draw read it.
    pub(crate) tabled: Option<(u32, bool)>,
}

/// Stack-buffered batch of single-descriptor CBV/SRV/UAV copies flushed in one
/// `ID3D12Device::CopyDescriptors` call per fresh table or template.
pub(crate) struct PendingCopies {
    pub(super) dst: [D3D12_CPU_DESCRIPTOR_HANDLE; 64],
    pub(super) src: [D3D12_CPU_DESCRIPTOR_HANDLE; 64],
    pub(super) len: usize,
}

impl PendingCopies {
    pub(crate) const fn new() -> Self {
        Self {
            dst: [D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0 }; 64],
            src: [D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0 }; 64],
            len: 0,
        }
    }

    #[inline]
    pub(crate) fn push(&mut self, dst: D3D12_CPU_DESCRIPTOR_HANDLE, src: D3D12_CPU_DESCRIPTOR_HANDLE) {
        if self.len == self.dst.len() {
            self.flush();
        }
        self.dst[self.len] = dst;
        self.src[self.len] = src;
        self.len += 1;
    }

    pub(crate) fn flush(&mut self) {
        let n = self.len;
        if n == 0 {
            return;
        }
        self.len = 0;
        let Some(host) = host() else { return };
        // SAFETY: all handles are valid slots of live CBV/SRV/UAV heaps;
        // flushed before any `ListViews` switch or restart.
        unsafe {
            if n == 1 {
                host.device.CopyDescriptorsSimple(1, self.dst[0], self.src[0], D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            } else {
                host.device.CopyDescriptors(
                    n as u32,
                    self.dst.as_ptr(),
                    None,
                    n as u32,
                    self.src.as_ptr(),
                    None,
                    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                );
            }
        }
    }
}

impl Drop for PendingCopies {
    fn drop(&mut self) {
        self.flush();
    }
}

pub(super) struct ListView {
    pub(super) view: View,
    /// Its descriptor's slot in [`ListViews`]; its raw twin's is the next.
    pub(super) at: u32,
    pub(super) twin: bool,
    /// Its entry in the table of view sizes ([`HostHeap::size_is`]).
    pub(super) size: u32,
    pub(super) kept: Kept,
    pub(super) listed: Listed,
}

/// The descriptors a thread made for one recording of a list, by the record
/// they were made from, in a heap the card does not see.
///
/// The title's culling and lighting dispatches each bind a table of their own
/// that differs in one constant buffer, and the same thirty views beside it:
/// each was found, checked, made and brought up to date anew for every
/// dispatch, some 2,500 indirect dispatches in the one recording job the
/// frame waits for last (timeline waits-2: 24 of 65 ms). Here a list makes a
/// view once, as it makes a table once (`crate::draw::State::tables`), and
/// copies its descriptor.
pub(super) struct ListViews {
    pub(super) recording: u64,
    pub(super) heap: ID3D12DescriptorHeap,
    pub(super) step: usize,
    pub(super) start: usize,
    pub(super) made: std::collections::HashMap<[u32; 3], ListView, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
}

impl ListViews {
    pub(super) const SLOTS: u32 = 8192;

    /// Emptied for another recording.
    pub(super) fn clear(&mut self) {
        self.made.clear();
    }

    /// Empties the cache, keeping the map's room (the same fix as
    /// [`MirrorCache::begin_anew`]). What the views keep is let go later, off
    /// this thread.
    pub(super) fn begin_anew(&mut self) {
        if self.made.is_empty() {
            return;
        }
        let mut old = Vec::with_capacity(self.made.len());
        old.extend(self.made.drain().map(|(_, entry)| entry));
        crate::host::later(move || drop(old));
    }

    pub(super) fn new() -> Option<ListViews> {
        let host = host()?;
        // SAFETY: plain object creation.
        unsafe {
            let heap: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: Self::SLOTS,
                    ..Default::default()
                })
                .ok()?;
            let step = host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let start = heap.GetCPUDescriptorHandleForHeapStart().ptr;
            Some(ListViews {
                recording: 0,
                heap,
                step,
                start,
                made: Default::default(),
            })
        }
    }

    pub(super) fn slot(&self, i: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        debug_assert!(i < Self::SLOTS && !windows::core::Interface::as_raw(&self.heap).is_null());
        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.start + i as usize * self.step }
    }
}

thread_local! {
    pub(super) static LIST_VIEWS: std::cell::RefCell<Option<ListViews>> = const { std::cell::RefCell::new(None) };
}

/// Each recording's own [`ListViews`] while a thread of another holds the
/// thread's place, and those of recordings done since a thread put them
/// down (`VICTORY_LIST_VIEWS_OWNED`, on; `0`: a thread's views are made
/// anew whenever it turns to another recording). A recording is translated
/// in pieces of [`crate::list::thin`]'s chunk by whichever thread is free,
/// one at a time, so a thread turned to another recording after nearly
/// every piece and made every view again: in a profile while moving, a
/// tenth of the translating threads' time.
pub(super) static PARKED: Mutex<Option<Parked>> = Mutex::new(None);

#[derive(Default)]
pub(super) struct Parked {
    pub(super) by_recording: std::collections::HashMap<u64, ListViews>,
    /// Recordings done while a thread held their views.
    pub(super) done: std::collections::HashSet<u64>,
    /// Emptied views to use again.
    pub(super) pool: Vec<ListViews>,
}

/// Views kept for this many recordings at most; beyond, a recording's views
/// are made anew.
pub(super) const PARKED_MOST: usize = 512;

/// The views of `recording` for this thread, `held` (another recording's,
/// or none) put down.
pub(super) fn switch_list_views(held: Option<ListViews>, recording: u64) -> Option<ListViews> {
    let mut guard = PARKED.lock().unwrap_or_else(|e| e.into_inner());
    let parked = guard.get_or_insert_with(Parked::default);
    if let Some(mut put) = held {
        // (Room made by emptying any other: it is made anew if needed.)
        if parked.by_recording.len() >= PARKED_MOST
            && let Some(&other) = parked.by_recording.keys().next()
            && let Some(mut views) = parked.by_recording.remove(&other)
        {
            views.clear();
            if parked.pool.len() < 64 {
                parked.pool.push(views);
            }
        }
        if parked.done.remove(&put.recording) {
            put.clear();
            if parked.pool.len() < 64 {
                parked.pool.push(put);
            }
        } else {
            parked.by_recording.insert(put.recording, put);
        }
    }
    if let Some(found) = parked.by_recording.remove(&recording) {
        return Some(found);
    }
    let mut views = match parked.pool.pop() {
        Some(v) => v,
        None => {
            drop(guard);
            ListViews::new()?
        }
    };
    views.recording = recording;
    Some(views)
}

/// `recording` is done: its views are emptied for another, now or when the
/// thread holding them puts them down.
pub(crate) fn list_views_done(recording: u64) {
    if recording == 0 {
        return;
    }
    let mut guard = PARKED.lock().unwrap_or_else(|e| e.into_inner());
    let parked = guard.get_or_insert_with(Parked::default);
    match parked.by_recording.remove(&recording) {
        // Emptied on a thread of its own (`crate::host::later`): letting
        // go of a list's views took a tenth of the landing thread.
        Some(mut views) => {
            drop(guard);
            crate::host::later(move || {
                views.clear();
                let mut guard = PARKED.lock().unwrap_or_else(|e| e.into_inner());
                let parked = guard.get_or_insert_with(Parked::default);
                if parked.pool.len() < 64 {
                    parked.pool.push(views);
                }
            });
        }
        // (Held by a thread now, or never made.)
        None => {
            if parked.done.len() >= 4096 {
                parked.done.clear();
            }
            parked.done.insert(recording);
        }
    }
}

/// The view the record `words` names, as this thread made it for `recording`.
pub(crate) fn listed_view(recording: u64, words: [u32; 3]) -> Option<View> {
    LIST_VIEWS.with(|views| {
        let views = views.borrow();
        let views = views.as_ref().filter(|v| v.recording == recording)?;
        views.made.get(&words).map(|m| m.view.clone())
    })
}

/// Notes what is known of the record `words` in `recording`.
pub(crate) fn note_listed(recording: u64, words: [u32; 3], listed: Listed) {
    LIST_VIEWS.with(|views| {
        if let Some(views) = views.borrow_mut().as_mut().filter(|v| v.recording == recording)
            && let Some(made) = views.made.get_mut(&words)
        {
            made.listed = listed;
        }
    });
}

/// Views a recording's [`ListViews`] had no room left for since the last
/// line (made slot by slot instead, and its tables get no template).
pub(super) static VIEWS_FULL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// [`VIEWS_FULL`], taken.
pub(crate) fn views_full() -> u64 {
    VIEWS_FULL.swap(0, std::sync::atomic::Ordering::Relaxed)
}

/// Whether a list makes a view its tables hold once.
pub(crate) const fn list_views() -> bool {
    true
}

/// Buffer views a thread made for title slots, by their record (`key`: the
/// entry and its generation), in a heap the card does not see, with the host
/// copy's counts they were made at (`crate::shadow::copies_stamp`)
/// (`VICTORY_MIRROR_CACHE`, on; `0`: made every time). A draw's table lies in
/// new title slots each draw (the title's ring of tables), with the same
/// records as the draw before: each buffer view was found, checked and made
/// again (`make_twinned`, a seventh of the translating threads' time in a
/// profile with tables kept at the title's slots). Copied from here while
/// the record still names that view and no copy in its memory changed.
/// Pre-parsed metadata for a buffer view cached in [`MirrorCache`] so repeat
/// draws skip re-parsing `view_stride`, `view_kind`, `view_address`,
/// `view_size`, and `buffer_range` on cache hits.
#[derive(Clone, Copy)]
pub(super) struct BufferMeta {
    pub(super) stride: Option<u32>,
    pub(super) kind: u32,
    pub(super) address: u64,
    pub(super) size: u32,
    pub(super) stamp_range: (u64, u64),
}

impl BufferMeta {
    pub(super) fn from_view(view: &View, stamp_range: (u64, u64)) -> Self {
        Self {
            stride: view_stride(view),
            kind: view_kind(view),
            address: view_address(view).unwrap_or(0),
            size: view_size(view),
            stamp_range,
        }
    }
}

/// Title range `(address, len)` for [`MirrorCache`] stamp tracking, or `None`
/// if `view` is not a cacheable buffer view.
pub(super) fn mirror_cache_range(view: &View) -> Option<(u64, u64)> {
    match view {
        View::Constant(..) => None,
        View::Placed(_, resource, desc) if resource[0] == 1 => {
            let len = u64::from(resource[4]) | u64::from(resource[5]) << 32;
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            (len > 0).then_some((address, len))
        }
        View::Placed(..) => None,
        _ if view.is_buffer() => buffer_range(view),
        _ => None,
    }
}

pub(super) struct MirrorCache {
    pub(super) heap: ID3D12DescriptorHeap,
    pub(super) start: usize,
    pub(super) step: usize,
    /// Record â†’ (place, whether a twin was made, the stamp, what it keeps, cached buffer metadata, cached View).
    pub(super) made: std::collections::HashMap<u64, (u32, bool, (u64, u64, u64), Kept, BufferMeta, View), std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// The frame it was last begun anew in.
    pub(super) begun: u64,
    /// [`MIRROR_ROUND`] when it was begun anew.
    pub(super) round: u64,
}

/// Moved on when the PC's memory runs short ([`mirror_caches_anew`]): every
/// thread's [`MirrorCache`] then begins anew at its next use.
pub(super) static MIRROR_ROUND: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Has every thread's [`MirrorCache`] begin anew at its next use, letting go
/// of the host copies its views keep. Each of the twelve translating threads
/// keeps up to 32,768 views for up to 240 frames (10 s), and a window of
/// title memory one of them keeps is not let go (`crate::shadow::let_go_idle`
/// sees it held): with the commit running out, that is 10 s more of windows.
pub(crate) fn mirror_caches_anew() {
    MIRROR_ROUND.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

impl MirrorCache {
    /// Room for 32,768 views a thread. With 4,096 (8,192 slots), each of the
    /// twelve translating threads made 4,500 buffer views a frame and began
    /// its cache anew about once a frame: 9,510 views a frame found in it of
    /// 64,000 (play-1127-1010), the rest made again (`make_twinned`, a
    /// seventh of the translating threads' time).
    pub(super) const SLOTS: u32 = 65536;
    /// Frames after which a cache is begun anew whether full or not, so the
    /// host copies its views keep are not held long after the title let
    /// them go.
    pub(super) const FRAMES: u64 = 240;

    pub(super) fn new() -> Option<Self> {
        let host = host()?;
        // SAFETY: plain object creation.
        unsafe {
            let heap: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: Self::SLOTS,
                    ..Default::default()
                })
                .ok()?;
            let step = host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let start = heap.GetCPUDescriptorHandleForHeapStart().ptr;
            Some(MirrorCache {
                heap,
                start,
                step,
                made: Default::default(),
                begun: crate::frame::current(),
                round: MIRROR_ROUND.load(std::sync::atomic::Ordering::Relaxed),
            })
        }
    }

    /// Empties the cache, keeping the map's room. Taking the map left it with
    /// none, and refilling it to 32,768 views grew it a dozen times over,
    /// rehashing each time on the translating thread (`reserve_rehash`, with
    /// the page faults of its fresh tables: 1.4% of the process, all of it on
    /// the lists' critical path, in a CPU profile of open-world play). What
    /// the views keep is still let go later, off this thread.
    pub(super) fn begin_anew(&mut self) {
        if self.made.is_empty() {
            return;
        }
        let mut old = Vec::with_capacity(self.made.len());
        old.extend(self.made.drain().map(|(_, entry)| entry));
        crate::host::later(move || drop(old));
    }

    pub(super) fn slot(&self, i: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let _ = &self.heap;
        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.start + i as usize * self.step }
    }
}

thread_local! {
    pub(super) static MIRROR_CACHE: std::cell::RefCell<Option<MirrorCache>> = const { std::cell::RefCell::new(None) };
}

pub(super) const fn mirror_cache_on() -> bool {
    true
}

/// What a slot made by [`made_view`] is to keep: the host resource it views,
/// as [`make_twinned`] gave it, or lent by this thread's [`MirrorCache`].
pub(super) enum KeepIt<'a> {
    Owned(Kept),
    Lent(Option<&'a ID3D12Resource>),
}

/// Whether a slot made from this thread's [`MirrorCache`] keeps the
/// resource the cache holds without a reference of its own when it keeps
/// that one already (`VICTORY_KEEP_LENT`, on; `0`: a new reference handed
/// out each time, let go again at once when the slot held the same). The
/// title's per-draw views lie in a few big buffers: the slot held the same
/// buffer nearly always, and taking and letting go of a reference to it from
/// every translating thread was one count all of them shared (3 % of their
/// time in a profile while driving).
pub(super) const fn keep_lent() -> bool {
    true
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum MadeIn {
    None,
    Staged,
    Direct { twinned: bool },
}

/// [`made_view_with`], with what the slot is to keep handed to `keep` (lent
/// where it can be, [`keep_lent`]) instead of cloned. Copies directly from
/// [`MirrorCache`] into `dst`/`dst_twin` without hopping through the staging
/// slot, returning [`MadeIn::Direct`] so the caller skips `put`/`put_twin`.
pub(super) fn made_view_keep(
    key: u64,
    view: &View,
    sampler: bool,
    dst: D3D12_CPU_DESCRIPTOR_HANDLE,
    dst_twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
    keep: impl FnOnce(KeepIt<'_>),
) -> MadeIn {
    if !keep_lent() {
        let mut out = None;
        let made = made_view_with(key, view, sampler, dst, dst_twin, &mut |kept| {
            out = Some(match kept {
                KeepIt::Owned(kept) => kept,
                KeepIt::Lent(kept) => kept.cloned(),
            });
        });
        if let Some(kept) = out {
            keep(KeepIt::Owned(kept));
        }
        return made;
    }
    let mut keep = Some(keep);
    made_view_with(key, view, sampler, dst, dst_twin, &mut |kept| {
        if let Some(keep) = keep.take() {
            keep(kept);
        }
    })
}

/// [`make_twinned`] for a title slot made from record `key`, from this
/// thread's [`MirrorCache`] when it holds the view made at the same counts,
/// handing what the slot keeps to `keep` (once, if made).
pub(super) fn made_view_with(
    key: u64,
    view: &View,
    sampler: bool,
    dst: D3D12_CPU_DESCRIPTOR_HANDLE,
    dst_twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
    keep: &mut dyn FnMut(KeepIt<'_>),
) -> MadeIn {
    let make_staged = |keep: &mut dyn FnMut(KeepIt<'_>)| {
        let at = staged(sampler, 0).unwrap_or(dst);
        let twin = dst_twin.map(|t| staged(sampler, 1).unwrap_or(t));
        if make_twinned_keep(view, at, twin, keep) {
            MadeIn::Staged
        } else {
            MadeIn::None
        }
    };
    let range = mirror_cache_range(view);
    let Some((address, len)) = mirror_cache_on().then_some(range).flatten() else {
        return make_staged(keep);
    };
    let Some(stamp) = crate::shadow::copies_stamp(address, len.max(1)) else {
        return make_staged(keep);
    };
    let Some(host) = host() else { return MadeIn::None };
    let copy = |from: D3D12_CPU_DESCRIPTOR_HANDLE, to: D3D12_CPU_DESCRIPTOR_HANDLE| {
        // SAFETY: a slot of a heap the card does not see, and one of ours.
        unsafe { host.device.CopyDescriptorsSimple(1, to, from, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
    };
    MIRROR_CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        if cache.is_none() {
            *cache = MirrorCache::new();
        }
        let Some(cache) = cache.as_mut() else {
            return make_staged(keep);
        };
        // Memory short ([`mirror_caches_anew`]): begun anew first.
        let round = MIRROR_ROUND.load(std::sync::atomic::Ordering::Relaxed);
        if cache.round != round {
            cache.round = round;
            cache.begun = crate::frame::current();
            cache.begin_anew();
        }
        if let Some((place, twinned, made_at, kept, _, _)) = cache.made.get(&key)
            && *made_at == stamp
        {
            copy(cache.slot(*place), dst);
            if *twinned && let Some(dst_twin) = dst_twin {
                copy(cache.slot(*place + 1), dst_twin);
            }
            bump(&MIRROR_HITS, 4);
            keep(KeepIt::Lent(kept.as_ref()));
            return MadeIn::Direct { twinned: *twinned };
        }
        // Full, or old: begun anew (what it kept goes with it, let go on the
        // thread of things let go later).
        let frame = crate::frame::current();
        if 2 * cache.made.len() as u32 + 2 > MirrorCache::SLOTS || frame >= cache.begun + MirrorCache::FRAMES {
            cache.begun = frame;
            cache.begin_anew();
        }
        let place = cache.made.get(&key).map_or(2 * cache.made.len() as u32, |e| e.0);
        let Some(kept) = with_own_twin(cache.slot(place + 1), || make_twinned(view, cache.slot(place), Some(cache.slot(place + 1)))) else {
            return MadeIn::None;
        };
        let twinned = twinned(view);
        let meta = BufferMeta::from_view(view, (address, len));
        copy(cache.slot(place), dst);
        if twinned && let Some(dst_twin) = dst_twin {
            copy(cache.slot(place + 1), dst_twin);
        }
        // (The cache keeps the reference made; the slot is lent it.)
        let entry = cache.made.entry(key).insert_entry((place, twinned, stamp, kept, meta, view.clone())).into_mut();
        keep(KeepIt::Lent(entry.3.as_ref()));
        MadeIn::Direct { twinned }
    })
}

/// Title slots made from [`MirrorCache`] since the last line.
pub(super) static MIRROR_HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// [`MIRROR_HITS`].
pub(crate) fn mirror_hits() -> u64 {
    MIRROR_HITS.swap(0, std::sync::atomic::Ordering::Relaxed)
}

thread_local! {
    /// Counts of this thread not added to their counters yet ([`bump`]).
    pub(super) static BUMPS: std::cell::Cell<[u32; 5]> = const { std::cell::Cell::new([0; 5]) };
}

/// One more for `counter` (the `which`th of [`BUMPS`]), added in batches of
/// 64: `note_buffer` counted each slot made, from every thread that makes
/// slots, on the same few lines (with the rest of it, a tenth of the views
/// threads' time).
pub(super) fn bump(counter: &std::sync::atomic::AtomicU64, which: usize) {
    BUMPS.with(|b| {
        let mut all = b.get();
        all[which] += 1;
        if all[which] >= 64 {
            counter.fetch_add(u64::from(all[which]), std::sync::atomic::Ordering::Relaxed);
            all[which] = 0;
        }
        b.set(all);
    });
}

/// Finds the first contiguous run of `n` `false` entries in `taken`, searching
/// `[cursor, len)` and then `[0, (cursor + n - 1).min(len))` without wrapping a
/// single run past `len`. Skips 8-byte all-`true` words in one comparison so
/// fragmented 393K-slot NVIDIA heaps scan ~8-12x faster than byte-by-byte.
pub(super) fn find_free_run(taken: &[bool], cursor: usize, n: usize) -> Option<usize> {
    fn scan_slice(slice: &[bool], n: usize) -> Option<usize> {
        let len = slice.len();
        if n == 0 || len < n {
            return None;
        }
        // SAFETY: `bool` has size 1, alignment 1, and representation `0` or `1`.
        let bytes = unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), len) };
        const ALL_TAKEN: u64 = 0x0101_0101_0101_0101;
        let mut i = 0usize;
        let mut run = 0usize;
        while i < len {
            if run == 0 && i + 8 <= len {
                let word = u64::from_ne_bytes(bytes[i..i + 8].try_into().unwrap());
                if word == ALL_TAKEN {
                    i += 8;
                    continue;
                }
            }
            if bytes[i] == 0 {
                run += 1;
                if run == n {
                    return Some(i + 1 - n);
                }
            } else {
                run = 0;
            }
            i += 1;
        }
        None
    }
    let end = taken.len();
    if n == 0 || n > end {
        return None;
    }
    let cursor = cursor.min(end);
    if let Some(off) = scan_slice(&taken[cursor..end], n) {
        return Some(cursor + off);
    }
    let second_end = cursor.saturating_add(n.saturating_sub(1)).min(end);
    scan_slice(&taken[..second_end], n)
}

#[cfg(test)]
#[test]
pub(super) fn portable_view_heaps_reserve_enough_dynamic_slots_for_nvidia() {
    let null = PORTABLE_VIEWS - 1;
    assert_eq!(dynamic_slots_for(1_500_000, null, None, false), PORTABLE_DYNAMIC_DEFAULT);
    assert_eq!(dynamic_slots_for(1_500_000, null, None, true), PORTABLE_DYNAMIC_DEFAULT);
    assert_eq!(dynamic_slots_for(1_500_000, null, Some(400_000), true), 400_000);
    assert_eq!(dynamic_slots_for(1_500_000, null, Some(900_000), true), PORTABLE_DYNAMIC_CAP);
    // Uncapped AMD heap still scales up to 4x DYNAMIC.
    assert_eq!(dynamic_slots_for(1_000_000, UNCAPPED_VIEWS - 1, None, false), DYNAMIC << 2);
}

#[cfg(test)]
#[test]
pub(super) fn find_free_run_matches_linear_scan_with_word_skip_and_wraparound() {
    let mut taken = vec![true; 64];
    // Free run crossing cursor=5 without wrapping end.
    taken[3..8].fill(false);
    assert_eq!(find_free_run(&taken, 5, 5), Some(3));
    assert_eq!(find_free_run(&taken, 5, 6), None);
    // Free run near end after multiple all-true 8-byte words.
    taken[57..62].fill(false);
    assert_eq!(find_free_run(&taken, 10, 5), Some(57));
    // Must not wrap a single run across index 63 -> 0.
    taken.fill(true);
    taken[61..64].fill(false);
    taken[0..3].fill(false);
    assert_eq!(find_free_run(&taken, 32, 4), None);
    assert_eq!(find_free_run(&taken, 32, 3), Some(61));
    assert_eq!(find_free_run(&taken, 62, 3), Some(0));
}
