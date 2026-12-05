//! Scratch, shared-resident, and list-upload buffer pools.

use super::*;

/// One in [`ALIVE`]`[0]` while it lives (a host list), and one in
/// [`LISTS`]`[3]` until it is first reset.
pub(super) struct Counted {
    /// Not reset since it was made.
    pub(super) fresh: std::sync::atomic::AtomicBool,
    /// The list has a prelude of its own (counted in [`OWN_PRELUDES`]).
    pub(super) prelude: std::sync::atomic::AtomicBool,
}

/// Host lists alive that have a prelude of their own (an allocator and a
/// list: [`preludes`] off), for the memory line's command memory.
pub(crate) static OWN_PRELUDES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl Counted {
    pub(super) fn new() -> Counted {
        ALIVE[0].fetch_add(1, Ordering::Relaxed);
        LISTS[3].fetch_add(1, Ordering::Relaxed);
        Counted {
            fresh: std::sync::atomic::AtomicBool::new(true),
            prelude: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// The list made a prelude of its own.
    pub(super) fn has_prelude(&self) {
        if !self.prelude.swap(true, Ordering::Relaxed) {
            OWN_PRELUDES.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// The list is reset: it is in use.
    pub(super) fn used(&self) {
        if self.fresh.swap(false, Ordering::Relaxed) {
            LISTS[3].fetch_sub(1, Ordering::Relaxed);
        }
    }
}

impl Drop for Counted {
    fn drop(&mut self) {
        ALIVE[0].fetch_sub(1, Ordering::Relaxed);
        if *self.prelude.get_mut() {
            OWN_PRELUDES.fetch_sub(1, Ordering::Relaxed);
        }
        self.used();
    }
}

/// A chunk of upload memory for lists' scratch data: the buffer, its
/// mapping.
pub(super) struct Chunk {
    pub(super) buffer: ID3D12Resource,
    pub(super) data: usize,
}

// SAFETY: a D3D12 resource (free-threaded) and its persistent mapping,
// written only by the list that holds the chunk.
unsafe impl Send for Chunk {}

/// Upload chunks handed out front to back: the chunks (each with its
/// bytes), the one in use and the bytes used in it.
#[derive(Default)]
pub(super) struct Scratch {
    pub(super) chunks: Vec<(Chunk, u64)>,
    pub(super) current: usize,
    pub(super) used: u64,
}

// SAFETY: the chunk pointers are persistent mappings of upload buffers.
unsafe impl Send for Scratch {}

impl Drop for Scratch {
    fn drop(&mut self) {
        give_chunks(std::mem::take(&mut self.chunks));
    }
}

pub(super) const SCRATCH_CHUNK: u64 = 4 << 20;
/// A list's first chunk when the chunks are shared ([`scratch_pool`]): most
/// lists put a few constants or a rectangle's corners there, and every
/// list that did took 4 MiB of the PC's memory for it.
pub(super) const SCRATCH_FIRST: u64 = 256 << 10;
pub(super) const SPARE_MOST: u64 = 64 << 20;
pub(super) const SPARE_KEPT: u64 = 256 << 20;

/// Whether lists share their scratch chunks: a list takes a chunk when it
/// first needs one, a small one first, and gives all of them back when it
/// is reset or dropped, for the next list. Before, a list kept every chunk
/// it ever took (4 MiB each) for as long as it lived, used or not, and the
/// host lists of held submissions, which live for one submission, each
/// made theirs anew: some 57 upload buffers of 4 MiB made, zeroed and
/// freed per frame of gameplay (run 60).
/// `VICTORY_SCRATCH_POOL=0`: chunks of 4 MiB kept by their list, as before.
pub(super) const fn scratch_pool() -> bool {
    true
}

/// Things of some sizes that nothing holds now, kept for whoever next asks
/// for one of the same size.
pub(super) struct Spare<T> {
    pub(super) kept: Vec<(T, u64)>,
    pub(super) bytes: u64,
}

impl<T> Spare<T> {
    pub(super) const fn new() -> Self {
        Spare { kept: Vec::new(), bytes: 0 }
    }

    /// A kept thing of `size` bytes, the one given last.
    pub(super) fn take(&mut self, size: u64) -> Option<T> {
        let at = self.kept.iter().rposition(|(_, s)| *s == size)?;
        self.bytes -= size;
        Some(self.kept.remove(at).0)
    }

    /// Keeps `thing` (`size` bytes) unless that takes the kept bytes past
    /// `most`: then it comes back.
    pub(super) fn give(&mut self, thing: T, size: u64, most: u64) -> Option<T> {
        if self.bytes + size > most {
            return Some(thing);
        }
        self.bytes += size;
        self.kept.push((thing, size));
        None
    }
}

/// Scratch chunks no list holds.
pub(super) static SPARE: Mutex<Spare<Chunk>> = Mutex::new(Spare::new());

/// A scratch chunk of `size` bytes: one kept ([`SPARE`]) or a new one.
pub(super) fn take_chunk(host: &Host, size: u64) -> Option<Chunk> {
    if scratch_pool()
        && let Some(chunk) = SPARE.lock().unwrap_or_else(|e| e.into_inner()).take(size)
    {
        ALIVE[3].fetch_sub(1, Ordering::Relaxed);
        ALIVE[4].fetch_sub(size, Ordering::Relaxed);
        ALIVE[5].fetch_add(1, Ordering::Relaxed);
        return Some(chunk);
    }
    let (buffer, data) = host.upload_buffer(size)?;
    name(&buffer, || "list scratch".into());
    ALIVE[1].fetch_add(1, Ordering::Relaxed);
    ALIVE[2].fetch_add(size, Ordering::Relaxed);
    Some(Chunk {
        buffer,
        data: data as usize,
    })
}

/// A list is done with `chunks` (it was reset after its submissions ran,
/// or dropped): kept for the next list, or freed past [`SPARE_MOST`] and
/// without the pool.
pub(super) fn give_chunks(chunks: Vec<(Chunk, u64)>) {
    if chunks.is_empty() {
        return;
    }
    let mut freed = Vec::new();
    {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        for (chunk, size) in chunks {
            let back = if scratch_pool() {
                // (Under the commit's low line, `crate::commit`, the fewer.)
                let keep = keep_freed() && !crate::residency::limited_host_ram() && !crate::commit::low();
                let limit = if keep { SPARE_KEPT } else { SPARE_MOST };
                spare.give(chunk, size, limit)
            } else {
                Some(chunk)
            };
            match back {
                None => {
                    ALIVE[3].fetch_add(1, Ordering::Relaxed);
                    ALIVE[4].fetch_add(size, Ordering::Relaxed);
                }
                Some(chunk) => {
                    ALIVE[1].fetch_sub(1, Ordering::Relaxed);
                    ALIVE[2].fetch_sub(size, Ordering::Relaxed);
                    freed.push(chunk);
                }
            }
        }
    }
    // Freed outside the lock.
    drop(freed);
}

/// Lets go of the scratch chunks kept idle, when the system is short of
/// memory (`VICTORY_RESIDENCY=1`, [`crate::residency::pressured`]).
pub(super) fn trim_spare_chunks() {
    let freed: Vec<(Chunk, u64)> = {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        if spare.kept.is_empty() {
            Vec::new()
        } else {
            spare.bytes = 0;
            std::mem::take(&mut spare.kept)
        }
    };
    if !freed.is_empty() {
        let count = freed.len() as u64;
        let bytes: u64 = freed.iter().map(|(_, s)| *s).sum();
        ALIVE[1].fetch_sub(count, Ordering::Relaxed);
        ALIVE[2].fetch_sub(bytes, Ordering::Relaxed);
        ALIVE[3].fetch_sub(count, Ordering::Relaxed);
        ALIVE[4].fetch_sub(bytes, Ordering::Relaxed);
        drop(freed);
    }
    let freed_shared = {
        let mut spare = SHARED_RESIDENT_SPARE.lock().unwrap_or_else(|e| e.into_inner());
        spare.bytes = 0;
        std::mem::take(&mut spare.kept)
    };
    drop(freed_shared);
    for pool in &LIST_UPLOAD_SPARE {
        let freed_up = {
            let mut spare = pool.lock().unwrap_or_else(|e| e.into_inner());
            spare.bytes = 0;
            std::mem::take(&mut spare.kept)
        };
        drop(freed_up);
    }
}

pub(super) static SHARED_RESIDENT_SPARE: Mutex<Spare<Chunk>> = Mutex::new(Spare::new());
pub(super) const SHARED_SPARE_MIN_BUCKET: u64 = 64 << 10;
pub(super) const SHARED_SPARE_MAX_ONE: u64 = 8 << 20;
pub(super) const SHARED_SPARE_MOST: u64 = 128 << 20;
pub(super) const SHARED_SPARE_MOST_LIMITED: u64 = 64 << 20;

pub(super) fn shared_spare_limit(limited: bool) -> u64 {
    if limited { SHARED_SPARE_MOST_LIMITED } else { SHARED_SPARE_MOST }
}

pub(crate) fn shared_bucket_for(size: u64) -> u64 {
    if size > 0 && size <= SHARED_SPARE_MAX_ONE {
        size.max(SHARED_SPARE_MIN_BUCKET).next_power_of_two()
    } else {
        size
    }
}

pub(crate) fn take_shared_buffer(host: &Host, size: u64, zero: bool) -> Option<(ID3D12Resource, *mut u8)> {
    let alloc = shared_bucket_for(size);
    if alloc <= SHARED_SPARE_MAX_ONE
        && let Some(chunk) = SHARED_RESIDENT_SPARE.lock().unwrap_or_else(|e| e.into_inner()).take(alloc)
    {
        let data = chunk.data as *mut u8;
        if zero && size > 0 {
            // SAFETY: persistent mapping of `alloc >= size` bytes owned exclusively here.
            unsafe { std::ptr::write_bytes(data, 0, size as usize) };
        }
        return Some((chunk.buffer, data));
    }
    host.shared_buffer(alloc)
}

pub(crate) fn give_shared_buffer(buffer: ID3D12Resource, data: *mut u8, size: u64) {
    let alloc = shared_bucket_for(size);
    if alloc == 0 || alloc > SHARED_SPARE_MAX_ONE || crate::residency::pressured() || crate::commit::low() {
        return;
    }
    let limit = shared_spare_limit(crate::residency::limited_host_ram());
    let chunk = Chunk { buffer, data: data as usize };
    let back = SHARED_RESIDENT_SPARE.lock().unwrap_or_else(|e| e.into_inner()).give(chunk, alloc, limit);
    drop(back);
}

/// Pooled list upload buffers (`HostList::upload`), indexed by `[0]` upload
/// heap (`Host::upload_buffer`) and `[1]` later shared buffer
/// (`Host::later_shared_buffer`).
pub(super) static LIST_UPLOAD_SPARE: [Mutex<Spare<Chunk>>; 2] = [Mutex::new(Spare::new()), Mutex::new(Spare::new())];
pub(super) const LIST_UPLOAD_MAX_ONE: u64 = 4 << 20;
pub(super) const LIST_UPLOAD_MOST: u64 = 64 << 20;
pub(super) const LIST_UPLOAD_MOST_LIMITED: u64 = 32 << 20;

pub(super) fn list_upload_limit(limited: bool) -> u64 {
    if limited { LIST_UPLOAD_MOST_LIMITED } else { LIST_UPLOAD_MOST }
}

pub(super) fn take_list_upload(host: &Host, size: u64, shared: bool) -> Option<(ID3D12Resource, *mut u8, u64, bool)> {
    if size <= LIST_UPLOAD_MAX_ONE {
        let alloc = size.max(4096).next_power_of_two();
        if let Some(chunk) = LIST_UPLOAD_SPARE[usize::from(shared)]
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take(alloc)
        {
            return Some((chunk.buffer, chunk.data as *mut u8, alloc, true));
        }
        let (buffer, data) = if shared {
            host.later_shared_buffer(alloc)?
        } else {
            host.upload_buffer(alloc)?
        };
        return Some((buffer, data, alloc, true));
    }
    let (buffer, data) = if shared {
        host.later_shared_buffer(size)?
    } else {
        host.upload_buffer(size)?
    };
    Some((buffer, data, size, false))
}

pub(super) fn give_list_uploads(uploads: &mut Vec<HeldUpload>) {
    if uploads.is_empty() {
        return;
    }
    let can_keep = !crate::residency::pressured() && !crate::commit::low();
    let limit = list_upload_limit(crate::residency::limited_host_ram());
    let mut freed: Vec<ID3D12Resource> = Vec::new();
    let mut by_kind: [Vec<(Chunk, u64)>; 2] = [Vec::new(), Vec::new()];
    for u in uploads.drain(..) {
        if can_keep
            && let Some(shared) = u.pool
            && u.size <= LIST_UPLOAD_MAX_ONE
            && references(&u.buffer) == 1
        {
            by_kind[usize::from(shared)].push((Chunk { buffer: u.buffer, data: u.data }, u.size));
        } else {
            freed.push(u.buffer);
        }
    }
    for (kind, items) in by_kind.into_iter().enumerate() {
        if items.is_empty() {
            continue;
        }
        let mut spare = LIST_UPLOAD_SPARE[kind].lock().unwrap_or_else(|e| e.into_inner());
        for (chunk, size) in items {
            if let Some(rejected) = spare.give(chunk, size, limit) {
                freed.push(rejected.buffer);
            }
        }
    }
    drop(freed);
}
