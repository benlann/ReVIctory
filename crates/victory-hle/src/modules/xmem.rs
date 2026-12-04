//! `xmem.dll`: console memory, served from host memory. The GPU side works
//! from CPU addresses (unified memory), so memory types and bandwidth
//! classes change nothing here; what constrains addresses (alignment,
//! 2 MiB pages, address-bit limits) is honoured.
#![allow(non_snake_case)]
// Title code calls these through its import table, passing pointers the real
// API would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::{Layout, alloc, dealloc};
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard};

use windows_sys::Win32::Foundation::{
    CloseHandle, ERROR_COMMITMENT_LIMIT, HANDLE, INVALID_HANDLE_VALUE,
};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, MEM_ADDRESS_REQUIREMENTS, MEM_COMMIT, MEM_EXTENDED_PARAMETER,
    MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE,
    MEM_RESERVE_PLACEHOLDER, MEMORY_BASIC_INFORMATION, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile3,
    MemExtendedParameterAddressRequirements, PAGE_NOACCESS, PAGE_READWRITE, SEC_COMMIT,
    SEC_RESERVE, UnmapViewOfFile2, VirtualAlloc, VirtualAlloc2, VirtualFree, VirtualQueryEx,
};
use windows_sys::Win32::System::ProcessStatus::{
    K32GetPerformanceInfo, K32GetProcessMemoryInfo, PERFORMANCE_INFORMATION,
    PROCESS_MEMORY_COUNTERS,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;
use windows_sys::core::BOOL;

use crate::{HleModule, hle_export};

mod legacy;
mod soft;

const MIB: usize = 1 << 20;

/// Whether we run under Wine (its ntdll exports `wine_get_version`).
pub(crate) fn on_wine() -> bool {
    static WINE: LazyLock<bool> = LazyLock::new(|| {
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
        // SAFETY: plain lookups in ntdll, always loaded.
        unsafe {
            let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
            !ntdll.is_null() && GetProcAddress(ntdll, c"wine_get_version".as_ptr().cast()).is_some()
        }
    });
    *WINE
}

/// Standard memory the title has handed to the system.
static TRANSFERRED: AtomicUsize = AtomicUsize::new(0);

// Console additions to the host's flags.
/// 2 MiB pages; the host reads this bit as large pages, which need a
/// privilege.
const PAGES_2M: u32 = 0x2000_0000;
/// With `PAGES_2M`: 64 KiB pages; the host reads it as AWE memory.
const PAGES_64K_BIT: u32 = 0x40_0000;
const PAGES_64K: u32 = PAGES_2M | PAGES_64K_BIT;
/// The host's protection constants and `PAGE_GUARD`. Above them the console
/// adds GPU access bits (0x800-0x40000). Write-combining and uncached are
/// dropped too: our GPU side reads this memory through the CPU.
const HOST_PROTECTION: u32 = 0x1ff;
/// Console GPU page-protection bits in `XMemVirtualAlloc`'s `protect` argument.
/// Regions carrying a read-only GPU protection bit without either writable bit
/// cannot be written by shaders on console hardware.
const PAGE_GRAPHICS_NOACCESS: u32 = 0x0000_0800;
const PAGE_GRAPHICS_READONLY: u32 = 0x0000_1000;
const PAGE_GRAPHICS_READWRITE: u32 = 0x0000_2000;
const PAGE_GRAPHICS_EXECUTE: u32 = 0x0000_4000;
const PAGE_GRAPHICS_EXECUTE_READ: u32 = 0x0000_8000;
const PAGE_GRAPHICS_EXECUTE_READWRITE: u32 = 0x0001_0000;
const PAGE_GRAPHICS_RO_MASK: u32 =
    PAGE_GRAPHICS_READONLY | PAGE_GRAPHICS_EXECUTE | PAGE_GRAPHICS_EXECUTE_READ;
const PAGE_GRAPHICS_RW_MASK: u32 = PAGE_GRAPHICS_READWRITE | PAGE_GRAPHICS_EXECUTE_READWRITE;
const HOST_PAGE: usize = 4096;

fn page_aligned_range(at: usize, size: usize) -> Option<(usize, usize)> {
    if at == 0 || size == 0 {
        return None;
    }
    let start = at & !(HOST_PAGE - 1);
    let end = at.checked_add(size)?.checked_next_multiple_of(HOST_PAGE)?;
    Some((start, end - start))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GpuProtection {
    ReadOnly,
    Clear,
    Keep,
}

fn classify_gpu_protection(asked: u32) -> GpuProtection {
    if asked & PAGE_GRAPHICS_RO_MASK != 0 && asked & PAGE_GRAPHICS_RW_MASK == 0 {
        GpuProtection::ReadOnly
    } else if asked & PAGE_GRAPHICS_RW_MASK != 0
        || asked & (PAGE_GRAPHICS_NOACCESS | PAGE_GRAPHICS_RO_MASK) == 0
    {
        GpuProtection::Clear
    } else {
        GpuProtection::Keep
    }
}

fn note_gpu_protection(at: usize, size: usize, asked: u32) {
    let Some((at, size)) = page_aligned_range(at, size) else {
        return;
    };
    match classify_gpu_protection(asked) {
        GpuProtection::ReadOnly => victory_gpu::title_memory_gpu_readonly(at, size),
        GpuProtection::Clear => victory_gpu::title_memory_gpu_writable(at, size),
        GpuProtection::Keep => {}
    }
}

/// `VICTORY_NONCOHERENT_NO_BACK=1` (off by default, enabled under `-Nvidia`):
/// graphics memory without `PAGE_GRAPHICS_COHERENT` (`0x20000`) is noted like
/// write-combined memory (`VICTORY_WC_NO_BACK`), so shader writes into
/// non-coherent graphics pools (such as the 32-bit graphics heap's culling and
/// indirect buffers) stay on the card without 3+ ms compare/fetch/merge, while
/// coherent CPU-readback blocks (`0x22004`) continue to read back normally.
fn noncoherent_no_back(protect: u64, flags: u64, at: usize, size: usize) {
    const COHERENT: u64 = 0x2_0000;
    const GPU_ACCESS: u64 = (PAGE_GRAPHICS_RO_MASK | PAGE_GRAPHICS_RW_MASK) as u64;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| std::env::var_os("VICTORY_NONCOHERENT_NO_BACK").is_some_and(|v| v == "1"));
    if !on
        || at == 0
        || size == 0
        || flags & GRAPHICS != GRAPHICS
        || protect & COHERENT != 0
        || protect & GPU_ACCESS == 0
    {
        return;
    }
    tracing::info!(
        at = format_args!("{at:#x}"),
        size = format_args!("{size:#x}"),
        protect = format_args!("{protect:#x}"),
        flags = format_args!("{flags:#x}"),
        "graphics memory not kept coherent: shader writes stay on the card (VICTORY_NONCOHERENT_NO_BACK)"
    );
    victory_gpu::title_memory_write_combined(at, size);
}
/// XMem flags of memory both processors reach: all of ours.
const GRAPHICS: u64 = 3;
/// XMem flag bit of 32-bit graphics memory.
const ADDRESS_32BIT: u64 = 4;
/// The host's write watching (not in windows-sys' memory module).
const MEM_WRITE_WATCH: u32 = 0x20_0000;

/// The addresses XMem `flags` allow, first and last: the low 4 GiB for
/// 32-bit memory; else from 4 GiB (kept for 32-bit requests, which the
/// title's big pools would otherwise crowd out) up to 46 down to 40 bits
/// from the field at bit 12, or 40 bits without one: the console keeps
/// title memory there, and its ray-tracing structures must be (
/// the title's BVH builder refuses one above; the title asks for its GPU heap
/// with no field). Decision 0001.
fn address_range(flags: u64) -> (usize, usize) {
    let bits = match (flags & ADDRESS_32BIT, flags >> 12 & 7) {
        (0, 0) => 40,
        (0, field) => 47 - field,
        _ => return (0, u32::MAX as usize),
    };
    (1 << 32, (1 << bits) - 1)
}

pub extern "system" fn XMemVirtualAlloc(
    base: *mut c_void,
    size: usize,
    kind: u32,
    flags: u64,
    protect: u32,
) -> *mut c_void {
    let (lowest, highest) = address_range(flags);
    let mut requirements = MEM_ADDRESS_REQUIREMENTS {
        LowestStartingAddress: lowest as *mut c_void,
        HighestEndingAddress: highest as *mut c_void,
        Alignment: if kind & (PAGES_2M | PAGES_64K_BIT) == PAGES_2M {
            2 * MIB
        } else {
            0
        },
    };
    let asked = protect;
    // (The kind as the title asked, before it is made the host's below.)
    let asked_kind = kind;
    let mut protect = match protect & HOST_PROTECTION {
        0 => PAGE_NOACCESS,
        p => p,
    };
    // A reservation of 64 KiB pages takes physical pages later
    // (`XMemMapPhysicalPages`); on the host only a placeholder can.
    // shortcut: committing part of such a reservation later would fail
    // (the title's 23 calls never do); replace that part of the
    // placeholder then.
    let placeholder = kind & PAGES_64K == PAGES_64K && kind & MEM_COMMIT == 0;
    if placeholder {
        if kind & MEM_REPLACE_PLACEHOLDER != 0 {
            // Part of a placeholder the title split: it stays one. Still note
            // its console GPU page-protection bits (e.g. EXECUTE_READ vs
            // READWRITE on split sub-regions of the 32-bit graphics heap).
            if !base.is_null() {
                if asked & WRITE_COMBINED != 0 {
                    victory_gpu::title_memory_write_combined(base as usize, size);
                }
                note_gpu_protection(base as usize, size, asked);
                noncoherent_no_back(asked as u64, flags, base as usize, size);
            }
            return base;
        }
        protect = PAGE_NOACCESS;
    }
    let mut kind = kind & !(PAGES_2M | PAGES_64K_BIT);
    if placeholder {
        kind |= MEM_RESERVE | MEM_RESERVE_PLACEHOLDER;
    }
    let mut parameter = MEM_EXTENDED_PARAMETER::default();
    parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
    parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
    // Address requirements apply to reservations at an address of our choice.
    let constrained = base.is_null();
    if constrained {
        kind |= MEM_RESERVE;
        // The GPU side copies only the pages the title wrote since its last
        // copy (`victory_gpu`, decision 0007); placeholders cannot be
        // watched (their physical-page views are copied whole).
        if kind & MEM_RESERVE_PLACEHOLDER == 0 {
            kind |= MEM_WRITE_WATCH;
        }
    }
    // The title's 32-bit graphics heap (a placeholder reservation below
    // 4 GiB): from the stretch kept for it at the start, if there is one
    // ([`reserve_low_window`]).
    let low_heap = constrained
        && flags & ADDRESS_32BIT != 0
        && kind & MEM_RESERVE_PLACEHOLDER != 0
        && kind & MEM_COMMIT == 0;
    let early = if low_heap {
        take_low_window(size, requirements.Alignment)
    } else {
        std::ptr::null_mut()
    };
    let at = if !early.is_null() {
        early
    } else {
        // SAFETY: the title's own arguments, cleaned of console bits; the
        // parameter points at `requirements`, which outlives the call.
        unsafe {
            VirtualAlloc2(
                GetCurrentProcess(),
                base,
                size,
                kind,
                protect,
                if constrained {
                    &mut parameter
                } else {
                    std::ptr::null_mut()
                },
                constrained.into(),
            )
        }
    };
    if at.is_null() {
        let error = std::io::Error::last_os_error();
        if kind & MEM_COMMIT != 0 {
            commit_refused(size, "virtual memory", error);
        } else {
            tracing::warn!(
                size,
                kind = format_args!("{kind:#x}"),
                flags = format_args!("{flags:#x}"),
                %error,
                "XMemVirtualAlloc refused"
            );
        }
        if flags & ADDRESS_32BIT != 0 {
            tracing::warn!(size, below_4_gib = %low_map(), "32-bit memory refused: what holds the address space below 4 GiB");
        }
    }
    if base.is_null() {
        tracing::debug!(
            size,
            kind = format_args!("{kind:#x}"),
            flags = format_args!("{flags:#x}"),
            at = format_args!("{at:p}"),
            "XMemVirtualAlloc"
        );
    }
    // Reservations that take physical pages, for the table of streamed
    // pages (`soft`; not kept with the table off, as at 11:55).
    if !at.is_null() && constrained && kind & MEM_RESERVE_PLACEHOLDER != 0 && !legacy::on() {
        soft::reserved(at as usize, size);
    }
    if !at.is_null() && !placeholder {
        victory_gpu::title_memory_allocated(at as usize, size);
    }
    // (Grand Theft Auto VI asks for its 32-bit heap with kind 0x42000,
    // without the 64 KiB page bits: not `placeholder` above, though the host
    // makes a placeholder of it all the same.)
    if !at.is_null() && constrained && kind & MEM_COMMIT == 0 && flags & ADDRESS_32BIT != 0 {
        LOW_RESERVATIONS.lock().unwrap_or_else(|e| e.into_inner()).push((at as usize, size));
    }
    // Grand Theft Auto VI's render-target aliasing pool: reserved in pieces
    // with this protection (write-combined), kind and flags, which no other
    // call of its 23 asks for together; 64 KiB physical pages are mapped into
    // it one at a time and shared between the targets and unordered-access
    // buffers placed there. Only the GPU reads and writes it
    // (`victory_gpu::title_memory_gpu_only`, `VICTORY_GPU_ONLY`).
    if !at.is_null() && asked == GPU_ONLY_PROTECTION && asked_kind == GPU_ONLY_KIND && flags == GPU_ONLY_FLAGS {
        victory_gpu::title_memory_gpu_only(at as usize, size);
    }
    // Write-combined memory (counted: how much of what is put back lies in
    // it, `victory_gpu::title_memory_write_combined`).
    if !at.is_null() && asked & WRITE_COMBINED != 0 {
        victory_gpu::title_memory_write_combined(at as usize, size);
    }
    if !at.is_null() {
        if kind & MEM_RESERVE != 0
            && let Some((page_at, page_size)) = page_aligned_range(at as usize, size)
        {
            victory_gpu::title_memory_gpu_writable(page_at, page_size);
        }
        note_gpu_protection(at as usize, size, asked);
        noncoherent_no_back(asked as u64, flags, at as usize, size);
    }
    note_protection(asked, kind, flags, at as usize, size);
    at
}

/// The stretch below 4 GiB kept from the start for the title's 32-bit
/// graphics heap: base and bytes of a placeholder (none: not kept, or
/// already handed out or let go).
static LOW_WINDOW: Mutex<Option<(usize, usize)>> = Mutex::new(None);

/// `VICTORY_LOW_WINDOW_MB`: how much address space below 4 GiB to keep at
/// the start for the title's 32-bit graphics heap (default 256; `0`: none,
/// as before).
fn low_window_bytes() -> usize {
    let mb = std::env::var("VICTORY_LOW_WINDOW_MB").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(256);
    mb.min(2048) * MIB
}

/// Keeps a stretch of address space below 4 GiB for the title's 32-bit
/// graphics heap (one placeholder reservation of 185 MB in Grand Theft Auto
/// VI, asked for once, after the title, its DLLs, the graphics driver and
/// whatever else the process loads are in place): called first thing on a
/// run. The heap must be one free stretch below 4 GiB when the title asks;
/// what lands below 4 GiB before then (DLLs with low preferred bases,
/// overlays, drivers) can leave no stretch that big, and the title's call
/// then fails (`XMemVirtualAlloc refused`, flags with bit 4) though
/// gigabytes of it are free in pieces. Kept as one placeholder, the
/// stretch is split off for the title's heap ([`take_low_window`]).
pub fn reserve_low_window() {
    let bytes = low_window_bytes();
    if bytes == 0 {
        return;
    }
    let mut requirements = MEM_ADDRESS_REQUIREMENTS {
        LowestStartingAddress: std::ptr::null_mut(),
        HighestEndingAddress: u32::MAX as usize as *mut c_void,
        Alignment: 0,
    };
    let mut parameter = MEM_EXTENDED_PARAMETER::default();
    parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
    parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
    // SAFETY: a new placeholder at an address of the host's choice; the
    // parameter points at `requirements`, which outlives the call.
    let at = unsafe {
        VirtualAlloc2(
            GetCurrentProcess(),
            std::ptr::null(),
            bytes,
            MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
            PAGE_NOACCESS,
            &mut parameter,
            1,
        )
    };
    if at.is_null() {
        let error = std::io::Error::last_os_error();
        tracing::warn!(
            mb = bytes / MIB,
            %error,
            below_4_gib = %low_map(),
            "no stretch below 4 GiB kept for the title's 32-bit graphics heap (VICTORY_LOW_WINDOW_MB)"
        );
        return;
    }
    tracing::info!(
        at = format_args!("{:#x}", at as usize),
        mb = bytes / MIB,
        below_4_gib = %low_map(),
        "a stretch below 4 GiB kept for the title's 32-bit graphics heap (VICTORY_LOW_WINDOW_MB)"
    );
    *LOW_WINDOW.lock().unwrap_or_else(|e| e.into_inner()) = Some((at as usize, bytes));
}

/// The title's first 32-bit placeholder reservation of `size` bytes: split
/// off the front of the kept stretch, the rest let go, so that the title
/// gets one placeholder of its size as from the host. Null (and the stretch
/// let go, so the host's own search finds it free) if nothing is kept or it
/// does not fit.
fn take_low_window(size: usize, align: usize) -> *mut c_void {
    const K64: usize = 64 << 10;
    let Some((at, bytes)) = LOW_WINDOW.lock().unwrap_or_else(|e| e.into_inner()).take() else {
        return std::ptr::null_mut();
    };
    let fits = size > 0 && size.is_multiple_of(K64) && size <= bytes && (align == 0 || at.is_multiple_of(align));
    // SAFETY (both calls): our own placeholder, split at a 64 KiB boundary
    // inside it, or released whole.
    let given = unsafe {
        if !fits {
            VirtualFree(at as *mut c_void, 0, MEM_RELEASE);
            false
        } else if size == bytes {
            true
        } else if VirtualFree(at as *mut c_void, size, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) != 0 {
            VirtualFree((at + size) as *mut c_void, 0, MEM_RELEASE);
            true
        } else {
            let error = std::io::Error::last_os_error();
            tracing::warn!(%error, "the kept stretch below 4 GiB could not be split: let go");
            VirtualFree(at as *mut c_void, 0, MEM_RELEASE);
            false
        }
    };
    if given {
        tracing::info!(
            at = format_args!("{at:#x}"),
            size,
            "the title's 32-bit graphics heap placed in the stretch kept for it at the start"
        );
        at as *mut c_void
    } else {
        tracing::info!(size, kept = bytes, "the title's 32-bit graphics heap does not fit the stretch kept for it: let go, the host places it");
        std::ptr::null_mut()
    }
}

/// The address space below 4 GiB in one line: free in all, the biggest free
/// stretch, and the biggest allocations there (base, MB, kind, file).
fn low_map() -> String {
    use windows_sys::Win32::System::ProcessStatus::K32GetMappedFileNameW;
    const LIMIT: usize = 1 << 32;
    const MEM_FREE: u32 = 0x1_0000;
    const MEM_IMAGE: u32 = 0x100_0000;
    const MEM_MAPPED: u32 = 0x4_0000;
    const MEM_PRIVATE: u32 = 0x2_0000;
    // SAFETY: the pseudo handle of this process.
    let process = unsafe { GetCurrentProcess() };
    let (mut free, mut biggest, mut biggest_at) = (0usize, 0usize, 0usize);
    // Allocation base -> bytes and kind.
    let mut held: BTreeMap<usize, (usize, u32)> = BTreeMap::new();
    let mut here = 0usize;
    while here < LIMIT {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        if unsafe { VirtualQueryEx(process, here as *const c_void, &mut info, size_of_val(&info)) } == 0 {
            break;
        }
        let start = info.BaseAddress as usize;
        let len = info.RegionSize.min(LIMIT.saturating_sub(start));
        if info.State == MEM_FREE {
            free += len;
            if len > biggest {
                (biggest, biggest_at) = (len, start);
            }
        } else {
            let entry = held.entry(info.AllocationBase as usize).or_insert((0, info.Type));
            entry.0 += len;
        }
        match start.checked_add(info.RegionSize) {
            Some(next) if next > here => here = next,
            _ => break,
        }
    }
    let mut big: Vec<(usize, usize, u32)> = held.into_iter().map(|(base, (len, kind))| (base, len, kind)).collect();
    big.sort_by_key(|a| std::cmp::Reverse(a.1));
    let used: usize = big.iter().map(|b| b.1).sum();
    let mut line = format!(
        "{} MB free in all, biggest free stretch {} MB at {biggest_at:#x}; {} MB in {} allocations, the biggest:",
        free / MIB,
        biggest / MIB,
        used / MIB,
        big.len()
    );
    for &(base, len, kind) in big.iter().take(10) {
        let what = match kind {
            MEM_IMAGE => "image",
            MEM_MAPPED => "mapped",
            _ => "private",
        };
        // Images and mapped files by their file (private memory has none).
        let mut name = [0u16; 260];
        let n = if kind == MEM_PRIVATE {
            0
        } else {
            // SAFETY: a buffer of the length given.
            unsafe { K32GetMappedFileNameW(process, base as *const c_void, name.as_mut_ptr(), name.len() as u32) as usize }
        };
        let file = String::from_utf16_lossy(&name[..n.min(name.len())]);
        let file = file.rsplit('\\').next().unwrap_or_default();
        line += &format!(" {base:#x} {} MB {what}{}{file};", len.div_ceil(MIB), if file.is_empty() { "" } else { " " });
    }
    line
}

/// What the title asks for its render-target aliasing pool
/// ([`XMemVirtualAlloc`]): protection, kind, flags.
const GPU_ONLY_PROTECTION: u32 = 0x2404;
const GPU_ONLY_KIND: u32 = 0x2040_2000;
const GPU_ONLY_FLAGS: u64 = 0x23;
/// The console protection's bit for memory the CPU reaches write-combined.
const WRITE_COMBINED: u32 = 0x400;

/// What the title asks its memory to be (the console's protection, with the
/// bits that say how each processor reaches it: 0x200 uncached, 0x400
/// write-combined, 0x800 and on the GPU's): said for the 1st, 2nd, 4th.. time of
/// each, with how much so far. (For placing it: memory the CPU reaches
/// uncached or write-combined is memory it does not read.)
fn note_protection(protect: u32, kind: u32, flags: u64, at: usize, size: usize) {
    type Seen = std::collections::HashMap<(u32, u32, u64), (u64, usize)>;
    static SEEN: std::sync::Mutex<Option<Seen>> = std::sync::Mutex::new(None);
    let (n, bytes) = {
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let e = seen.get_or_insert_with(Default::default).entry((protect, kind, flags)).or_default();
        *e = (e.0 + 1, e.1 + size);
        *e
    };
    if n.is_power_of_two() {
        tracing::info!(
            "title memory asked for as protection {protect:#x}, kind {kind:#x}, flags {flags:#x}: {n} times, {} MB, last {at:#x}+{size:#x}",
            bytes >> 20
        );
    }
}

/// `MEMORY_BASIC_INFORMATION` (the console's first 0x30 bytes are the
/// same), then the XMem flags and tag.
#[repr(C)]
pub struct BasicInformation {
    host: MEMORY_BASIC_INFORMATION,
    flags: u64,
    tag_code: u32,
    tag: [u8; 4],
}

// shortcut: every committed page reports graphics memory and no tag, since
// all of it is GPU-reachable here (the title's BVH builder, the
// only caller, wants graphics memory); remember the flags of
// `XMemVirtualAlloc` regions if a title tells CPU-only memory apart.
pub extern "system" fn XMemVirtualQuery(
    process: HANDLE,
    address: *const c_void,
    out: *mut BasicInformation,
) -> BOOL {
    let size = size_of::<MEMORY_BASIC_INFORMATION>();
    // SAFETY: the title passes room for the whole structure; the host
    // fails on a null one.
    unsafe {
        if VirtualQueryEx(process, address, out.cast(), size) == 0 {
            return 0;
        }
        let info = &mut *out;
        info.flags = if info.host.State == MEM_COMMIT {
            GRAPHICS
        } else {
            0
        };
        info.tag_code = 0;
        info.tag = [0; 4];
    }
    1
}

// `XMemAlloc` attributes: alignment as log2 (5 bits at 24, 4 bytes and up
// from 2), then the memory type, then bit 33: a 32-bit address.
const ALIGNMENT_SHIFT: u64 = 24;
const ALLOC_32BIT: u64 = 1 << 33;
/// Our block header: the block's size and alignment, just below the
/// pointer handed out.
const HEADER: usize = 2 * size_of::<usize>();

fn layout(size: usize, attributes: u64) -> Option<Layout> {
    // An alignment of at least 16 leaves room for the header.
    let align = 1usize << (attributes >> ALIGNMENT_SHIFT & 0x1f).max(4);
    Layout::from_size_align(size.checked_add(align)?, align).ok()
}

type AllocRoutine = extern "system" fn(usize, u64) -> *mut c_void;
type FreeRoutine = extern "system" fn(*mut c_void, u64);

/// The allocation and free routines the title's exe exports as
/// `__XMemAllocationHooks__` (the title does): `XMemAlloc` and
/// `XMemFree` call them, for the title's own calls and its middleware's;
/// the `…Default` exports do not.
fn hooks() -> [usize; 2] {
    static AT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let at = match AT.get() {
        Some(&at) => at,
        // Looked up once the title is mapped, which is before it runs.
        None => match crate::runtime::main_image() {
            Some(base) => *AT.get_or_init(|| {
                use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
                // SAFETY: a mapped image and a NUL-terminated name.
                let at = unsafe {
                    GetProcAddress(base as _, c"__XMemAllocationHooks__".as_ptr().cast())
                }
                .map_or(0, |f| f as usize);
                tracing::info!(found = at != 0, "xmem allocation hooks");
                at
            }),
            None => 0,
        },
    };
    if at == 0 {
        return [0; 2];
    }
    // SAFETY: the export is two routine pointers.
    unsafe { (at as *const [usize; 2]).read() }
}

/// The title's general allocator, for middleware too: its hook if it has
/// one, else [`XMemAllocDefault`].
pub extern "system" fn XMemAlloc(size: usize, attributes: u64) -> *mut c_void {
    match hooks()[0] {
        0 => XMemAllocDefault(size, attributes),
        hook => {
            // SAFETY: the title's own routine of this type.
            let alloc: AllocRoutine = unsafe { std::mem::transmute(hook) };
            alloc(size, attributes)
        }
    }
}

/// See [`XMemAlloc`].
pub extern "system" fn XMemFree(address: *mut c_void, attributes: u64) {
    match hooks()[1] {
        0 => XMemFreeDefault(address, attributes),
        hook => {
            // SAFETY: the title's own routine of this type.
            let free: FreeRoutine = unsafe { std::mem::transmute(hook) };
            free(address, attributes)
        }
    }
}

/// The least size of a block [`XMemAllocDefault`] takes from write-watched
/// virtual memory below 2^40 instead of the host heap, in bytes
/// (`VICTORY_ALLOC_WATCHED_KB`; unset or 0: none, every block from the host
/// heap as before).
///
/// The host heap's memory is not write-watched, so a title buffer in it is
/// compared whole wherever a refresh looks for what the CPU wrote. The
/// title's committed resources take their memory here (its allocation hook
/// calls this for the graphics allocator): one buffer of 21 MB at
/// 0x1caa1020000 was looked at 2.1 times a frame, 44 MB and 11.7 ms of the
/// refreshing threads, for 0.15 MB that had changed, and was the longest
/// refresh of the flushes the submitting thread waits for (13.5 of 16.4 ms;
/// play-20261201-212630, a Xeon E5-2680 v4).
fn watched_from() -> usize {
    static FROM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *FROM.get_or_init(|| {
        std::env::var("VICTORY_ALLOC_WATCHED_KB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(0)
            .saturating_mul(1024)
    })
}

/// The blocks [`XMemAllocDefault`] took from virtual memory ([`watched_from`]).
static WATCHED_BLOCKS: std::sync::Mutex<std::collections::BTreeSet<usize>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

/// Allocates a single write-watched block below 2^40 and tracks it in [`WATCHED_BLOCKS`].
fn alloc_watched(size: usize, align: usize) -> *mut c_void {
    let pages = if align > PAGE { PAGES_2M } else { 0 };
    let at = XMemVirtualAlloc(
        std::ptr::null_mut(),
        size,
        MEM_RESERVE | MEM_COMMIT | pages,
        GRAPHICS,
        PAGE_READWRITE,
    );
    if !at.is_null() {
        WATCHED_BLOCKS.lock().unwrap_or_else(|e| e.into_inner()).insert(at as usize);
    }
    at
}

/// Releases `address` if it was tracked in [`WATCHED_BLOCKS`].
fn free_watched(address: *mut c_void) -> bool {
    if !(address as usize).is_multiple_of(PAGE) {
        return false;
    }
    if WATCHED_BLOCKS.lock().unwrap_or_else(|e| e.into_inner()).remove(&(address as usize)) {
        title_virtual_free(address, 0, MEM_RELEASE);
        return true;
    }
    false
}

/// The system allocator behind [`XMemAlloc`].
pub extern "system" fn XMemAllocDefault(size: usize, attributes: u64) -> *mut c_void {
    if attributes & ALLOC_32BIT != 0 {
        return XMemVirtualAlloc(
            std::ptr::null_mut(),
            size,
            MEM_RESERVE | MEM_COMMIT,
            GRAPHICS | ADDRESS_32BIT,
            PAGE_READWRITE,
        );
    }
    let Some(layout) = layout(size, attributes) else {
        return std::ptr::null_mut();
    };
    // A big block from write-watched memory below 2^40 (`watched_from`).
    let from = watched_from();
    let align = layout.align();
    if from != 0 && size >= from && align <= 2 * MIB {
        let at = alloc_watched(size, align);
        if !at.is_null() {
            return at;
        }
    }
    // shortcut: the host heap's addresses lie above 2^40, unlike the
    // console's; nothing seen builds ray-tracing structures in this memory
    // (the title uses its GPU heap). Sub-allocate from a
    // reservation below 2^40 if one does.
    // SAFETY: the layout has a non-zero size.
    let block = unsafe { alloc(layout) };
    if block.is_null() {
        tracing::warn!(size, "XMemAllocDefault: the host heap is out of memory");
        return block.cast();
    }
    // SAFETY: the block holds the alignment (at least the header) and then
    // `size` bytes.
    unsafe {
        let user = block.add(layout.align());
        user.sub(HEADER)
            .cast::<[usize; 2]>()
            .write([layout.size(), layout.align()]);
        user.cast()
    }
}

/// Frees what [`XMemAllocDefault`] returned, given the same attributes.
pub extern "system" fn XMemFreeDefault(address: *mut c_void, attributes: u64) {
    if address.is_null() {
        return;
    }
    // SAFETY: the address came from `XMemAlloc` with these attributes: a
    // whole reservation, or a header-prefixed block.
    unsafe {
        if attributes & ALLOC_32BIT != 0 {
            VirtualFree(address, 0, MEM_RELEASE);
            return;
        }
        if watched_from() != 0 && free_watched(address) {
            return;
        }
        let user = address.cast::<u8>();
        let [size, align] = user.sub(HEADER).cast::<[usize; 2]>().read();
        dealloc(
            user.sub(align),
            Layout::from_size_align_unchecked(size, align),
        );
    }
}

/// A retail console has no tools memory.
pub extern "system" fn XMemIsToolsMemAvailable() -> BOOL {
    0
}

// Physical pages: on the console, 64 KiB frames a title maps into its own
// reservations, at more than one address if it likes. Here each allocation
// is a pagefile-backed section (a large one several, `section_pages_most`),
// its pages are 64 KiB slices of it, and a mapping is a view of consecutive
// slices in place of a host placeholder.

const PAGE: usize = 64 << 10;

struct Section {
    handle: HANDLE,
    pages: usize,
    /// A view of the whole section, kept ([`Section::window`]); 0 if the
    /// host gave none.
    window: std::sync::OnceLock<usize>,
    /// A bit per page: committed, as far as [`Section::window`] asked.
    committed: Box<[std::sync::atomic::AtomicU64]>,
}

impl Section {
    /// Where bytes of `n` pages from page `index` on can be written,
    /// whether or not the pages are mapped anywhere, committed.
    ///
    /// Every DirectStorage write mapped a view of its pages, committed it,
    /// faulted each of its 4 KiB pages in and unmapped it again, all of it
    /// under the process's one address-space lock, with 24 workers, the
    /// title's own mapping calls (about 100,000 views of one page) and our
    /// guards asking for the same lock. One view of the section, kept,
    /// costs that once per page.
    /// `VICTORY_SECTION_WINDOW=0`: a view for each write, as before.
    fn window(&self, index: usize, n: usize) -> Option<usize> {
        use std::sync::atomic::Ordering;
        use windows_sys::Win32::System::Memory::{FILE_MAP_WRITE, MapViewOfFile};
        static ON: LazyLock<bool> =
            LazyLock::new(|| std::env::var_os("VICTORY_SECTION_WINDOW").is_none_or(|v| v != "0"));
        if !*ON || index + n > self.pages {
            return None;
        }
        let base = *self.window.get_or_init(|| {
            // SAFETY: the whole of a section we own.
            unsafe { MapViewOfFile(self.handle, FILE_MAP_WRITE, 0, 0, self.pages * PAGE) }.Value as usize
        });
        if base == 0 {
            return None;
        }
        let missing = |page: usize| self.committed[page / 64].load(Ordering::Acquire) >> (page % 64) & 1 == 0;
        let mut page = index;
        while page < index + n {
            if !missing(page) {
                page += 1;
                continue;
            }
            let run = (page..index + n).take_while(|&p| missing(p)).count();
            if run == 0 {
                continue; // another worker committed it meanwhile
            }
            if !commit(base + page * PAGE, run * PAGE) {
                return None;
            }
            for p in page..page + run {
                self.committed[p / 64].fetch_or(1 << (p % 64), Ordering::AcqRel);
            }
            page += run;
        }
        Some(base + index * PAGE)
    }
}

impl Section {
    /// Commits the pages from `index` on that a view at `base` shows, unless
    /// all of them are ([`lean`]): committed for one view is for all.
    fn commit_shown(&self, index: usize, base: usize, len: usize) -> bool {
        use std::sync::atomic::Ordering;
        let pages = index..(index + len / PAGE).min(self.pages);
        let bit = |p: usize| (&self.committed[p / 64], 1 << (p % 64));
        let done = || {
            pages.clone().all(|p| {
                let (word, bit) = bit(p);
                word.load(Ordering::Acquire) & bit != 0
            })
        };
        if lean() && done() {
            return true;
        }
        if !counted(Call::Commit, || commit(base, len)) {
            return false;
        }
        for p in pages {
            let (word, bit) = bit(p);
            word.fetch_or(bit, Ordering::AcqRel);
        }
        true
    }
}

// SAFETY: a section handle may be used from any thread.
unsafe impl Send for Section {}
// SAFETY: as above.
unsafe impl Sync for Section {}

impl Drop for Section {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::UnmapViewOfFile;
        if let Some(&base) = self.window.get()
            && base != 0
        {
            // SAFETY: our view; whoever writes through it holds the section.
            unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: base as *mut c_void,
                })
            };
        }
        victory_gpu::title_memory_section_gone(self.handle as usize);
        // SAFETY: our handle; views keep the section alive on their own.
        unsafe { CloseHandle(self.handle) };
    }
}

/// Where a page lives, or what a view starts with: a section and a page
/// index in it.
#[derive(Clone)]
struct Slice {
    section: Arc<Section>,
    index: usize,
}

#[derive(Default)]
struct Physical {
    /// Mapped views by address: their length and what they show.
    views: BTreeMap<usize, (usize, Slice)>,
    /// Placeholders that are some view's own, left by its unmapping: address
    /// and length. The title may have joined one with others since.
    holes: HashMap<usize, usize>,
    /// Pages the copier's group is changing with the lock let go
    /// ([`copy_outside`]): what is noted of them here is not what will be.
    /// [`physical`] waits until there are none; a lookup waits only if it
    /// asks about one of them ([`physical_for_title`]).
    in_flight: std::collections::BTreeSet<usize>,
}

/// Woken when the copier's group in flight is done ([`Physical::in_flight`]).
static SETTLED: std::sync::Condvar = std::sync::Condvar::new();

impl Physical {
    /// What the page at `at` shows.
    fn slice_at(&self, at: usize) -> Option<Slice> {
        self.views
            .range(..=at)
            .next_back()
            .filter(|(base, (size, _))| at < *base + size)
            .map(|(base, (_, s))| Slice {
                index: s.index + (at - base) / PAGE,
                section: s.section.clone(),
            })
    }

    /// What the page at `at` shows: the table of streamed pages' (`soft`),
    /// else a view's.
    fn shown_at(&self, at: usize) -> Option<Slice> {
        soft::slice_at(at).or_else(|| self.slice_at(at))
    }
}

/// The title's pages by number.
struct Pages {
    next_page: usize,
    pages: HashMap<usize, Slice>,
}

/// Where the title sees its pages: [`Physical::views`] the other way.
/// Locked apart from them, and only for a moment ([`PAGES`]).
#[derive(Default)]
struct Shown {
    /// The addresses that show a page, by the page's section and index.
    /// Views of more than [`SHORT`] pages are in `long`.
    pages: HashMap<(usize, usize), Vec<usize>>,
    /// Address, bytes, section, first page.
    long: Vec<(usize, usize, usize, usize)>,
}

/// Pages of a view noted page by page in [`Shown::pages`].
const SHORT: usize = 64;

/// Taken after [`PHYSICAL`] where both are.
static SHOWN: LazyLock<RwLock<Shown>> = LazyLock::new(Default::default);

fn shown_mut() -> RwLockWriteGuard<'static, Shown> {
    SHOWN.write().unwrap_or_else(|e| e.into_inner())
}

impl Shown {
    fn note(&mut self, base: usize, len: usize, slice: &Slice) {
        let section = Arc::as_ptr(&slice.section) as usize;
        if len / PAGE > SHORT {
            self.long.push((base, len, section, slice.index));
            return;
        }
        for k in 0..len / PAGE {
            self.pages.entry((section, slice.index + k)).or_default().push(base + k * PAGE);
        }
    }

    fn forget(&mut self, base: usize, len: usize, slice: &Slice) {
        if len / PAGE > SHORT {
            self.long.retain(|view| view.0 != base);
            return;
        }
        let section = Arc::as_ptr(&slice.section) as usize;
        for k in 0..len / PAGE {
            let key = (section, slice.index + k);
            if let Some(at) = self.pages.get_mut(&key) {
                at.retain(|&at| at != base + k * PAGE);
                if at.is_empty() {
                    self.pages.remove(&key);
                }
            }
        }
    }

    /// Where the title sees the page at `slice`: addresses and bytes.
    fn at(&self, slice: &Slice) -> Vec<(usize, usize)> {
        let section = Arc::as_ptr(&slice.section) as usize;
        let mut out: Vec<(usize, usize)> =
            self.pages.get(&(section, slice.index)).into_iter().flatten().map(|&at| (at, PAGE)).collect();
        for &(base, len, of, index) in &self.long {
            if of == section && (index..index + len / PAGE).contains(&slice.index) {
                out.push((base + (slice.index - index) * PAGE, PAGE));
            }
        }
        out
    }
}

/// Whether the streaming path of 11:55 runs (`legacy`): the table of
/// streamed pages is off (`VICTORY_SOFT_PAGES` unset or 0, the default).
/// DirectStorage follows it (docs/streaming-paths.md).
pub(crate) fn streaming_1155() -> bool {
    legacy::on()
}

/// The kernel is about to write title memory `[at, at + len)` (a file read,
/// a DirectStorage read to an address): pages the table of streamed pages
/// shows there are mapped first, since the kernel's write does not fault
/// (`soft`). Nothing with the table off (11:55 had no such step).
pub(crate) fn before_kernel_write(at: usize, len: usize) {
    if legacy::on() {
        return;
    }
    soft::before_kernel_write(at, len);
}

/// See [`pages_written`].
pub(crate) fn stream_notice() -> bool {
    static ON: LazyLock<bool> =
        LazyLock::new(|| std::env::var_os("VICTORY_STREAM_NOTICE").is_none_or(|v| v != "0"));
    *ON
}

/// The views, changed by the title's mapping calls; held for as long as
/// those take (the host maps, commits and unmaps under it).
static PHYSICAL: LazyLock<Mutex<Physical>> = LazyLock::new(Default::default);

/// [`PHYSICAL`] with no page of the copier's in flight: what is noted is what
/// is mapped (every taker but the copier's own steps and the lookups of
/// [`defer_aliases`]).
fn physical() -> MutexGuard<'static, Physical> {
    let mut physical = physical_raw();
    while !physical.in_flight.is_empty() {
        physical = SETTLED.wait(physical).unwrap_or_else(|e| e.into_inner());
    }
    physical
}

/// [`PHYSICAL`] as it is, pages in flight or not.
fn physical_raw() -> MutexGuard<'static, Physical> {
    PHYSICAL.lock().unwrap_or_else(|e| e.into_inner())
}

/// The title's pages. Apart from the views: DirectStorage looks pages up at
/// every request, from 24 workers, and used to wait there for the title's
/// mapping calls (12,000 waits of 1 to 170 ms in a load of 90 s). Written
/// only where the title allocates or frees pages. Taken after [`PHYSICAL`]
/// where both are.
static PAGES: LazyLock<RwLock<Pages>> = LazyLock::new(|| {
    RwLock::new(Pages {
        // Page numbers are opaque to titles; 0 stays unused.
        next_page: 0x10_0000,
        pages: HashMap::new(),
    })
});

fn page_table() -> RwLockReadGuard<'static, Pages> {
    PAGES.read().unwrap_or_else(|e| e.into_inner())
}

fn page_table_mut() -> RwLockWriteGuard<'static, Pages> {
    PAGES.write().unwrap_or_else(|e| e.into_inner())
}

/// Allocations of at most this many pages are one section: the 32-bit graphics
/// heap (185 MB, taken in one call) has to be one stretch of one ([`arrange`]).
const ONE_SECTION: usize = 256 * MIB / PAGE;

/// Most pages of a section of a larger allocation (`VICTORY_SECTION_MB`, 64
/// unless set; 0: an allocation is one section, whatever its size).
///
/// The host keeps the views of a section in one list under one lock. When it
/// moves pages about to put large ones together again, it walks that list for
/// each shared page it takes, and whoever maps or unmaps a view of the section
/// waits: 1 to 4 ms a page with a pool's views, a hundred thousand of one page
/// each, all of one section. In one profile the title's thread that copies
/// page mappings waited for that walk 225 times in a row, 342 ms of 367
/// without a frame. A section of 64 MB has some thousand views at most.
fn section_pages_most() -> usize {
    static MOST: LazyLock<usize> = LazyLock::new(|| {
        std::env::var("VICTORY_SECTION_MB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(64)
            .saturating_mul(MIB / PAGE)
    });
    *MOST
}

/// How many pages each section of an allocation of `n` has, in order.
fn section_lengths(n: usize, whole: bool, most: usize) -> Vec<usize> {
    if whole || most == 0 || n <= most {
        return vec![n];
    }
    let mut lengths = vec![most; n / most];
    if !n.is_multiple_of(most) {
        lengths.push(n % most);
    }
    lengths
}

/// The pagefile-backed sections of an allocation of `size` bytes, in order:
/// handle and pages. Their pages are committed when first mapped or written
/// (`commit`): the title asks for 6.1 GiB at once, which a busy host often
/// cannot commit (error 1450). `None` (with the host's last error): not all of
/// them could be made, and none is left.
fn make_sections(size: usize) -> Option<Vec<(HANDLE, usize)>> {
    let n = size / PAGE;
    let mut made: Vec<(HANDLE, usize)> = Vec::new();
    for pages in section_lengths(n, on_wine() || n <= ONE_SECTION, section_pages_most()) {
        let bytes = (pages * PAGE) as u64;
        // SAFETY: plain section creation.
        let handle = unsafe {
            CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                // Under Wine a committed section is a sparse file, free until
                // touched, and committing a reserved one page by page costs a
                // wineserver request each that scans every range committed so
                // far: commit it whole there.
                PAGE_READWRITE | if on_wine() { SEC_COMMIT } else { SEC_RESERVE },
                (bytes >> 32) as u32,
                bytes as u32,
                std::ptr::null(),
            )
        };
        if handle.is_null() {
            let error = std::io::Error::last_os_error();
            for (handle, _) in made {
                // SAFETY: made above, nothing else has it.
                unsafe { CloseHandle(handle) };
            }
            // SAFETY: a plain call; closing may have changed the last error.
            unsafe { windows_sys::Win32::Foundation::SetLastError(error.raw_os_error().unwrap_or(0) as u32) };
            return None;
        }
        made.push((handle, pages));
    }
    Some(made)
}

/// `count` is in and out (pages wanted, pages given); all or nothing here.
pub extern "system" fn XMemAllocatePhysicalPages(
    flags: u64,
    count: *mut usize,
    pages: *mut usize,
) -> BOOL {
    if count.is_null() || pages.is_null() {
        return 0;
    }
    // SAFETY: checked non-null.
    let n = unsafe { *count };
    let Some(size) = n.checked_mul(PAGE).filter(|&s| s > 0) else {
        return 0;
    };
    let Some(sections) = make_sections(size) else {
        let error = std::io::Error::last_os_error();
        tracing::warn!(n, %error, "XMemAllocatePhysicalPages failed");
        // SAFETY: checked non-null.
        unsafe { count.write(0) };
        return 0;
    };
    if sections.len() > 1 {
        tracing::info!(
            mb = size / MIB,
            sections = sections.len(),
            "title pages in several sections, so that none has too many views (VICTORY_SECTION_MB)"
        );
    }
    tracing::debug!(
        n,
        flags = format_args!("{flags:#x}"),
        sections = sections.len(),
        "XMemAllocatePhysicalPages"
    );
    let sections = sections.into_iter().map(|(handle, pages)| {
        // For the GPU side's in-place census: only a committed section can be
        // opened as a host heap.
        victory_gpu::title_memory_section(handle as usize, (pages * PAGE) as u64, on_wine());
        Arc::new(Section {
            handle,
            pages,
            window: std::sync::OnceLock::new(),
            committed: (0..pages.div_ceil(64)).map(|_| std::sync::atomic::AtomicU64::new(0)).collect(),
        })
    });
    let sections: Vec<Arc<Section>> = sections.collect();
    let mut table = page_table_mut();
    let first = table.next_page;
    table.next_page += n * FRAMES;
    let slices = sections
        .iter()
        .flat_map(|section| (0..section.pages).map(|index| Slice { section: section.clone(), index }));
    for (k, slice) in slices.enumerate() {
        table.pages.insert(first + k * FRAMES, slice);
    }
    // Title memory is touched without our locks: a fault there may wait for
    // a mapping call, which takes them.
    drop(table);
    for index in 0..n {
        // SAFETY: the title passes room for `n` page numbers.
        unsafe { pages.add(index).write(first + index * FRAMES) };
    }
    1
}

/// Page numbers count 4 KiB frames, so a 64 KiB page's is a multiple of
/// 16: the title keeps them as 21-bit `number >> 4` and rebuilds
/// them with `<< 4` (128 GiB of pages at most).
const FRAMES: usize = PAGE >> 12;

/// Pages still mapped stay readable through their views until unmapped.
pub extern "system" fn XMemFreePhysicalPages(n: usize, pages: *const usize) -> BOOL {
    if pages.is_null() {
        return 0;
    }
    // Not under a page-mapping copy still to be done ([`map_aliases_later`]).
    wait_aliases();
    // SAFETY: the title passes `n` page numbers.
    let numbers = unsafe { std::slice::from_raw_parts(pages, n) }.to_vec();
    let mut table = page_table_mut();
    // Dropped without the lock: the last page of a section unmaps its window.
    let gone: Vec<Slice> = numbers.iter().filter_map(|number| table.pages.remove(number)).collect();
    drop(table);
    drop(gone);
    1
}

/// A view of our own on consecutive slices of one section, committed and
/// writable, unmapped when dropped.
struct View {
    at: MEMORY_MAPPED_VIEW_ADDRESS,
    len: usize,
}

impl View {
    /// Maps `n` slices from `slice` on.
    fn map(slice: &Slice, n: usize) -> Option<View> {
        use windows_sys::Win32::System::Memory::{FILE_MAP_WRITE, MapViewOfFile};
        let (offset, len) = ((slice.index * PAGE) as u64, n * PAGE);
        // SAFETY: slices of a section we own; the view is ours until dropped.
        let at = unsafe {
            MapViewOfFile(
                slice.section.handle,
                FILE_MAP_WRITE,
                (offset >> 32) as u32,
                offset as u32,
                len,
            )
        };
        if at.Value.is_null() {
            tracing::warn!(error = %std::io::Error::last_os_error(), n, "physical pages not mapped for a write");
            return None;
        }
        let view = View { at, len };
        if !commit(at.Value as usize, len) {
            tracing::warn!(error = %std::io::Error::last_os_error(), n, "physical pages not committed for a write");
            return None;
        }
        Some(view)
    }

    fn bytes(&mut self) -> &mut [u8] {
        // SAFETY: the view holds `len` committed read-write bytes, ours
        // alone while `self` lives (other views of the slices only alias
        // them, as the console's do).
        unsafe { std::slice::from_raw_parts_mut(self.at.Value.cast(), self.len) }
    }
}

impl Drop for View {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::UnmapViewOfFile;
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(self.at) };
    }
}

/// `slices` as runs of consecutive ones of one section: each run's first and
/// its length in pages.
fn runs_of<'a>(slices: impl Iterator<Item = &'a Slice>) -> Vec<(Slice, usize)> {
    let mut runs: Vec<(Slice, usize)> = Vec::new();
    for slice in slices {
        match runs.last_mut() {
            Some((first, n))
                if Arc::ptr_eq(&first.section, &slice.section)
                    && slice.index == first.index + *n =>
            {
                *n += 1;
            }
            _ => runs.push((slice.clone(), 1)),
        }
    }
    runs
}

/// The pages behind bytes `[offset, offset + len)` of `pages` (64 KiB
/// each), as runs of consecutive slices of one section: each run's first
/// slice and its length in pages. One look at the page table. `None`
/// if a page is unknown or `pages` ends early.
fn runs(pages: &[usize], offset: usize, len: usize) -> Option<Vec<(Slice, usize)>> {
    let end = offset.checked_add(len)?;
    let pages = pages.get(offset / PAGE..end.div_ceil(PAGE))?;
    let table = page_table();
    let mut slices: Vec<&Slice> = Vec::with_capacity(pages.len());
    for page in pages {
        let Some(slice) = table.pages.get(page) else {
            tracing::warn!(page, offset, len, "a physical page the title does not own (any more)");
            return None;
        };
        slices.push(slice);
    }
    Some(runs_of(slices.into_iter()))
}

/// Whether the title owns every page under bytes `[offset, offset + len)`.
pub(crate) fn pages_known(pages: &[usize], offset: usize, len: usize) -> bool {
    let table = page_table();
    pages
        .get(offset / PAGE..(offset + len).div_ceil(PAGE))
        .is_some_and(|pages| pages.iter().all(|page| table.pages.contains_key(page)))
}

/// Where the title sees the pages under bytes `[offset, offset + len)` now,
/// in order (for the streaming trace: whether that changed while a request
/// wrote them).
pub(crate) fn pages_shown(pages: &[usize], offset: usize, len: usize) -> Vec<(usize, usize)> {
    let numbers = pages.get(offset / PAGE..(offset + len).div_ceil(PAGE)).unwrap_or_default();
    let slices: Vec<Slice> = {
        let table = page_table();
        numbers.iter().filter_map(|n| table.pages.get(n)).cloned().collect()
    };
    let shown = SHOWN.read().unwrap_or_else(|e| e.into_inner());
    let mut at: Vec<(usize, usize)> = slices.iter().flat_map(|slice| shown.at(slice)).collect();
    at.sort_unstable();
    at
}

/// Copies `data` into physical pages, from `offset` bytes into the first,
/// whether or not they are mapped anywhere (DirectStorage destinations).
/// One view per run of consecutive pages, not one per page: each view
/// costs a map, a commit and an unmap (which flushes every core's TLB).
/// False if a page is unknown or the host fails.
pub(crate) fn write_physical(pages: &[usize], offset: usize, data: &[u8]) -> bool {
    let Some(runs) = runs(pages, offset, data.len()) else {
        return false;
    };
    write_runs(&runs, offset % PAGE, data)
}

/// Copies `data` into `runs`, from `within` bytes into the first; false if the
/// host fails.
fn write_runs(runs: &[(Slice, usize)], mut within: usize, data: &[u8]) -> bool {
    let mut done = 0;
    for (slice, n) in runs {
        let k = (n * PAGE - within).min(data.len() - done);
        if let Some(at) = slice.section.window(slice.index, *n) {
            // SAFETY: committed bytes of the section's view, which `runs`
            // holds; the title's other uses of them race as on the console.
            unsafe { std::ptr::copy_nonoverlapping(data[done..].as_ptr(), (at + within) as *mut u8, k) };
        } else {
            let Some(mut view) = View::map(slice, *n) else {
                return false;
            };
            view.bytes()[within..within + k].copy_from_slice(&data[done..done + k]);
        }
        (within, done) = (0, done + k);
    }
    true
}

/// Bytes `[offset, offset + len)` of physical pages, writable in place
/// until dropped: DirectStorage decodes into it instead of a buffer it
/// would then copy.
pub(crate) struct PageWindow {
    view: Window,
    within: usize,
    len: usize,
}

enum Window {
    /// In the section's own view, which the section holds.
    Kept(usize, #[expect(dead_code, reason = "held for the view")] Arc<Section>),
    Own(View),
}

impl PageWindow {
    pub(crate) fn bytes(&mut self) -> &mut [u8] {
        let (within, len) = (self.within, self.len);
        match &mut self.view {
            // SAFETY: committed bytes of the section's view, ours alone as
            // far as the runtime goes (other views alias them, as the
            // console's do).
            Window::Kept(at, _) => unsafe { std::slice::from_raw_parts_mut((*at + within) as *mut u8, len) },
            Window::Own(view) => &mut view.bytes()[within..within + len],
        }
    }
}

/// A window on bytes `[offset, offset + len)` of `pages` when they are
/// consecutive pages of one allocation (how titles usually hand them out);
/// `None` otherwise (pages of several allocations, out of order, or
/// unknown, or a host failure), which `write_physical` then handles or
/// reports.
pub(crate) fn page_window(pages: &[usize], offset: usize, len: usize) -> Option<PageWindow> {
    window_of(&runs(pages, offset, len)?, offset, len)
}

/// [`page_window`] of `runs`, if they are one.
fn window_of(runs: &[(Slice, usize)], offset: usize, len: usize) -> Option<PageWindow> {
    let [(slice, n)] = runs else {
        return None;
    };
    let view = match slice.section.window(slice.index, *n) {
        Some(at) => Window::Kept(at, slice.section.clone()),
        None => Window::Own(View::map(slice, *n)?),
    };
    Some(PageWindow {
        view,
        within: offset % PAGE,
        len,
    })
}

/// The title addresses that show bytes `[offset, offset + len)` of `pages`
/// now, byte for byte, as runs (address, bytes) in address order: a write
/// to the pages through a view of our own ([`page_window`],
/// [`write_physical`]) lands there too, and nothing that watches those
/// addresses sees it. Empty if no view shows them. Byte for byte, not by
/// whole pages: the title packs several small textures into one page and
/// fills each with a request of its own.
pub(crate) fn shown_at(pages: &[usize], offset: usize, len: usize) -> Vec<(usize, usize)> {
    let Some(end) = offset.checked_add(len) else {
        return Vec::new();
    };
    let first = offset / PAGE;
    let Some(touched) = pages.get(first..end.div_ceil(PAGE)) else {
        return Vec::new();
    };
    let slices: Vec<Option<Slice>> = {
        let table = page_table();
        touched.iter().map(|page| table.pages.get(page).cloned()).collect()
    };
    shown_of(&slices, offset % PAGE, len)
}

/// [`shown_at`] of bytes `[offset, offset + len)` of `slices`, `offset` in
/// the first.
fn shown_of(slices: &[Option<Slice>], offset: usize, len: usize) -> Vec<(usize, usize)> {
    let end = offset + len;
    let mut pieces: Vec<(usize, usize)> = Vec::new();
    {
        let shown = SHOWN.read().unwrap_or_else(|e| e.into_inner());
        for (i, slice) in slices.iter().enumerate() {
            let Some(slice) = slice else { continue };
            // The bytes of this page that the write covers.
            let lo = if i == 0 { offset } else { 0 };
            let hi = (end - i * PAGE).min(PAGE);
            pieces.extend(shown.at(slice).into_iter().map(|(at, _)| (at + lo, hi - lo)));
        }
    }
    pieces.sort_unstable();
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (at, bytes) in pieces {
        match runs.last_mut() {
            Some((start, n)) if *start + *n == at => *n += bytes,
            _ => runs.push((at, bytes)),
        }
    }
    runs
}

/// DirectStorage has put bytes `[offset, offset + len)` of `pages` into
/// memory, through a view of our own: the GPU side is told where the title
/// sees them, so that what it copied there before they arrived (a texture
/// uploaded when its view was written holds whatever the pages held then)
/// is copied again. Call when the bytes are there.
/// `VICTORY_STREAM_NOTICE=0`: not told; what is then done is
/// `VICTORY_PAGE_WRITES`' to say (`victory_gpu::title_memory_written`).
pub(crate) fn pages_written(pages: &[usize], offset: usize, len: usize) {
    if len == 0 {
        return;
    }
    tell_written(shown_at(pages, offset, len));
}

#[cfg(test)]
thread_local! {
    /// What this thread told as written ([`tell_written`]).
    static TOLD: std::cell::RefCell<Vec<(usize, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// [`pages_written`], of the addresses that show the bytes.
fn tell_written(shown: Vec<(usize, usize)>) {
    #[cfg(test)]
    TOLD.with_borrow_mut(|told| told.extend(&shown));
    for (at, bytes) in shown {
        #[cfg(all(windows, feature = "diagnostics"))]
        victory_gpu::title_memory_landed(at, bytes);
        if stream_notice() {
            victory_gpu::kernel_will_write(at, bytes);
        } else {
            victory_gpu::title_memory_written(at, bytes, true);
        }
    }
}

/// [`before_kernel_write`], of memory the kernel is about to read.
pub(crate) fn before_kernel_read(at: usize, len: usize) {
    if legacy::on() {
        return;
    }
    soft::before_kernel_read(at, len);
}

/// Whether `[at, at + len)` is (in part) memory the table of streamed pages
/// shows: what the kernel meets there has to be mapped for it.
pub(crate) fn streamed(at: usize, len: usize) -> bool {
    !legacy::on() && soft::streams(at, len)
}

/// [`soft::coming_into`], for DirectStorage's page lists.
pub(crate) fn coming_into(pages: &[usize], offset: usize, len: usize) -> Option<victory_gpu::Coming> {
    soft::coming_into(pages, offset, len)
}

/// [`soft::behind`], for a destination of DirectStorage's.
pub(crate) fn pages_behind(at: usize, len: usize) -> Option<soft::Behind> {
    if legacy::on() { None } else { soft::behind(at, len) }
}

/// What the title's mapping calls cost since the last asking, for the
/// streaming log, counted only while that log is on: calls, pages,
/// milliseconds in all, the longest one's and waiting for the lock; the same
/// of the GPU's page-mapping copies ([`map_alias`]; calls and milliseconds);
/// and by system call (unmap, split, map, commit) how many and their
/// milliseconds.
static MAPPING: [std::sync::atomic::AtomicU64; 15] = [const { std::sync::atomic::AtomicU64::new(0) }; 15];

pub(crate) fn map_costs() -> Option<String> {
    let n: [u64; 15] = std::array::from_fn(|i| MAPPING[i].swap(0, Ordering::Relaxed));
    let time = |i: usize| matches!(i, 2 | 3 | 4 | 6 | 8 | 10 | 12 | 14);
    (n[0] + n[5] > 0).then(|| {
        let all: Vec<String> = n
            .iter()
            .enumerate()
            .map(|(i, &n)| if time(i) { n / 1_000_000 } else { n })
            .map(|n| n.to_string())
            .collect();
        all.join("\t")
    })
}

/// The system calls that change a mapping, as [`MAPPING`] counts them.
#[derive(Clone, Copy)]
enum Call {
    Unmap = 7,
    Split = 9,
    Map = 11,
    Commit = 13,
}

/// The system calls that change a mapping since the copier's last line, by
/// [`Call`] (unmap, split or join, map, commit; every other slot), always
/// counted: the copier's line says them per page.
static CALLS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// Runs `f`, a system call, and counts it while the streaming log is on.
fn counted<T>(call: Call, f: impl FnOnce() -> T) -> T {
    CALLS[call as usize - Call::Unmap as usize].fetch_add(1, Ordering::Relaxed);
    if !super::dstorage::stream_log::on() {
        return f();
    }
    let started = std::time::Instant::now();
    let done = f();
    MAPPING[call as usize].fetch_add(1, Ordering::Relaxed);
    MAPPING[call as usize + 1].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    done
}

/// Counts a mapping call when dropped.
struct Costed {
    started: std::time::Instant,
    /// `None`: a copy of mappings.
    pages: Option<usize>,
    waited: u64,
}

impl Costed {
    fn begin(pages: Option<usize>) -> Option<Costed> {
        super::dstorage::stream_log::on().then(|| Costed { started: std::time::Instant::now(), pages, waited: 0 })
    }
}

impl Drop for Costed {
    fn drop(&mut self) {
        let ns = self.started.elapsed().as_nanos() as u64;
        let Some(pages) = self.pages else {
            MAPPING[5].fetch_add(1, Ordering::Relaxed);
            MAPPING[6].fetch_add(ns, Ordering::Relaxed);
            return;
        };
        for (i, n) in [1, pages as u64, ns].into_iter().enumerate() {
            MAPPING[i].fetch_add(n, Ordering::Relaxed);
        }
        MAPPING[3].fetch_max(ns, Ordering::Relaxed);
        MAPPING[4].fetch_add(self.waited, Ordering::Relaxed);
    }
}

/// Whether a mapping change asks the host only for what it needs: no split
/// of a placeholder that is already the view's own, no commit of section
/// pages that are committed (`VICTORY_MAP_LEAN=0`: both every time, as
/// before).
///
/// All of the title's streaming goes through one thread, which maps the
/// pages of a batch and then submits it. Each call waits for the process's
/// one address-space lock, behind the guards' and the driver's: 200 to 400
/// us a page in the world against 10 in a menu, 2 to 4 s of every 5 s of
/// that thread (runs stream-1 and -2; all six stacks taken of it in the
/// opening were in these calls), so that models came as fast as their pages
/// could be mapped. A page took up to four calls (unmap, split, map,
/// commit), twice: the title maps a page into its pool and then has the GPU
/// map it into its tiled heap.
const fn lean() -> bool {
    true
}

/// The title's streaming thread runs below normal priority, as do sixteen
/// workers of ours when pipelines are made; on the console nothing else
/// wants its core. Called where that thread maps and submits: lifts a
/// thread that is below normal to above it (`VICTORY_STREAM_PRIORITY=0`:
/// left as the title set it).
pub(crate) fn lift_thread() {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, GetThreadPriority, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
    };
    // SAFETY: plain calls on this thread.
    unsafe {
        let thread = GetCurrentThread();
        if matches!(GetThreadPriority(thread), -2..0) {
            SetThreadPriority(thread, THREAD_PRIORITY_ABOVE_NORMAL);
        }
    }
}

/// Renderer port 1 (`VICTORY_PORT_CONSTANTS=1`; the GPU side's half is
/// `victory_gpu`'s `port`): read here for xmem's part, [`arrange`].
fn port_on() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| std::env::var("VICTORY_PORT_CONSTANTS").is_ok_and(|v| v.trim() == "1"));
    *ON
}

/// The title's reservations of 64 KiB pages for 32-bit graphics memory:
/// base and bytes (one, of 185 MB, in Grand Theft Auto VI).
static LOW_RESERVATIONS: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

/// Pages given another place in their section so far by [`arrange`], and
/// the times it found a page that was not fresh.
static ARRANGED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Before `pages` are mapped at `base`: if `base` lies in a 32-bit graphics
/// reservation ([`LOW_RESERVATIONS`]) whose pages are all one section of
/// the same size, the page numbers are given the slices of that section in
/// the reservation's address order (each page at its offset in the
/// reservation), so that the reservation becomes one stretch of the section
/// and the GPU side can open it as one heap.
///
/// Grand Theft Auto VI takes all the pages of its 185 MB heap in one call
/// and maps its five pieces in another order than their addresses (run
/// port1-1: "Scattered"). Only fresh slices are exchanged: never mapped,
/// never written (no commit bit), so every page still reads as zeros and
/// which slice a number names is not observable by the title.
fn arrange(base: usize, pages: &[usize]) {
    let Some((first, bytes)) = LOW_RESERVATIONS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .copied()
        .find(|&(at, len)| at <= base && base + pages.len() * PAGE <= at + len)
    else {
        return;
    };
    let mut table = page_table_mut();
    let Some(section) = pages.first().and_then(|p| table.pages.get(p)).map(|s| s.section.clone()) else {
        return;
    };
    if section.pages * PAGE < bytes
        || !pages.iter().all(|p| table.pages.get(p).is_some_and(|s| Arc::ptr_eq(&s.section, &section)))
    {
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) < 4 {
            tracing::warn!(
                at = format_args!("{base:#x}"),
                pages = pages.len(),
                section_pages = section.pages,
                reservation = bytes / PAGE,
                "renderer port 1: pages mapped into the 32-bit heap are not of one section as big as it: left where they are"
            );
        }
        return;
    }
    let fresh = |index: usize| section.committed[index / 64].load(Ordering::Acquire) >> (index % 64) & 1 == 0;
    // Which number has which slice of the section.
    let mut owner: HashMap<usize, usize> = table
        .pages
        .iter()
        .filter(|(_, s)| Arc::ptr_eq(&s.section, &section))
        .map(|(&number, s)| (s.index, number))
        .collect();
    let mut moved = 0u64;
    for (i, number) in pages.iter().enumerate() {
        let want = (base - first) / PAGE + i;
        let Some(have) = table.pages.get(number).map(|s| s.index) else {
            continue;
        };
        if have == want {
            continue;
        }
        if !fresh(have) || !fresh(want) {
            ARRANGED[1].fetch_add(1, Ordering::Relaxed);
            continue;
        }
        if let Some(other) = owner.get(&want).copied()
            && let Some(slice) = table.pages.get_mut(&other)
        {
            slice.index = have;
            owner.insert(have, other);
        }
        if let Some(slice) = table.pages.get_mut(number) {
            slice.index = want;
        }
        owner.insert(want, *number);
        moved += 1;
    }
    if moved > 0 {
        let all = ARRANGED[0].fetch_add(moved, Ordering::Relaxed) + moved;
        tracing::info!(
            at = format_args!("{base:#x}"),
            pages = pages.len(),
            moved,
            all,
            not_fresh = ARRANGED[1].load(Ordering::Relaxed),
            "renderer port 1: the title's 32-bit graphics pages given their section's slices in address order"
        );
    }
}

/// Maps `n` pages at `address`, in place of what is mapped there; null
/// `pages` unmaps. Returns `address`, or null if a page or the host fails.
pub extern "system" fn XMemMapPhysicalPages(
    address: *mut c_void,
    n: usize,
    pages: *const usize,
) -> *mut c_void {
    // The table of streamed pages off: the maps of 11:55 (docs/streaming-paths.md).
    if legacy::on() {
        return legacy::map_physical_pages(address, n, pages);
    }
    let base = address as usize;
    // After the page-mapping copies asked before that change these pages
    // ([`map_aliases_later`], [`wait_aliases_over`]).
    wait_aliases_over(base, n * PAGE);
    // Read before any lock is taken: a fault in title memory may wait for
    // the mapping call that holds them.
    // SAFETY: the title passes `n` page numbers, or null.
    let pages = (!pages.is_null()).then(|| unsafe { std::slice::from_raw_parts(pages, n) }.to_vec());
    // Into the title's page pool, with `VICTORY_SOFT_PAGES=2`: in the table
    // of streamed pages, mapped when touched (`soft`).
    if n > 0 && soft::takes_title_maps((0..n).map(|k| base + k * PAGE)) {
        let wanted: Vec<(usize, usize)> =
            (0..n).map(|k| (base + k * PAGE, pages.as_ref().map_or(0, |pages| pages[k]))).collect();
        return if soft::title_maps(&wanted) { address } else { std::ptr::null_mut() };
    }
    if port_on()
        && let Some(pages) = &pages
    {
        arrange(base, pages);
    }
    let mut costed = Costed::begin(Some(n));
    let _called = victory_gpu::timeline::span("the title's XMemMapPhysicalPages");
    let _busy = Busy::begin();
    let mut physical = physical();
    if let Some(costed) = &mut costed {
        costed.waited = costed.started.elapsed().as_nanos() as u64;
    }
    // Until the pages are mapped again: `unmap` takes whole views away and
    // maps what stays of them again, and a mapped view is a reservation
    // until it is committed. A read of title memory in place must not fall
    // into that gap (`victory_gpu::title_memory_remapping`).
    let slices: Option<Vec<Option<Slice>>> = pages.as_ref().map(|pages| {
        let table = page_table();
        pages.iter().map(|page| table.pages.get(page).cloned()).collect()
    });
    // The same pages at the same address as one view shows them now:
    // nothing to unmap and map again (`VICTORY_MAP_SAME`, on; `0`: both, as
    // before). Each is a call waiting for the process's address-space lock.
    if let Some(slices) = &slices
        && n > 0
        && map_same()
        && physical.views.get(&base).is_some_and(|(len, shown)| {
            *len == n * PAGE
                && slices.iter().enumerate().all(|(k, s)| {
                    s.as_ref().is_some_and(|s| Arc::ptr_eq(&s.section, &shown.section) && s.index == shown.index + k)
                })
        })
    {
        SAME_MAPS.fetch_add(1, Ordering::Relaxed);
        return address;
    }
    let _changing = victory_gpu::title_memory_remapping();
    // (Pages the table of streamed pages shows there: shown by it no longer.)
    soft::take(&mut physical, base, n * PAGE);
    unmap(&mut physical, base, n * PAGE);
    let Some(slices) = slices else {
        return address;
    };
    let pages = pages.unwrap_or_default();
    let mut i = 0;
    while i < n {
        let Some(first) = slices[i].clone() else {
            tracing::warn!(page = pages[i], "XMemMapPhysicalPages: unknown page");
            return std::ptr::null_mut();
        };
        // One view per run of consecutive slices of one section.
        let run = 1 + slices[i + 1..]
            .iter()
            .zip(1..)
            .take_while(|&(slice, k)| {
                slice.as_ref().is_some_and(|s| {
                    Arc::ptr_eq(&s.section, &first.section) && s.index == first.index + k
                })
            })
            .count();
        if !map(&mut physical, base + i * PAGE, run * PAGE, first) {
            return std::ptr::null_mut();
        }
        i += run;
    }
    address
}

/// Whether a title map of the pages a view shows already, where it shows
/// them, is left as it is ([`XMemMapPhysicalPages`]).
fn map_same() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| std::env::var_os("VICTORY_MAP_SAME").is_none_or(|v| v != "0"));
    *ON
}

/// Title maps left as they were since the copier's last line ([`map_same`]).
static SAME_MAPS: AtomicU64 = AtomicU64::new(0);

/// One page at each address; null `pages`, or a page number 0, unmaps
/// (the title passes 0 for addresses to clear).
pub extern "system" fn XMemMapPhysicalPagesScatter(
    addresses: *const *mut c_void,
    n: usize,
    pages: *const usize,
) -> BOOL {
    if addresses.is_null() {
        return 0;
    }
    let _doing = crate::title_pump::doing(crate::title_pump::Doing::Scatter);
    lift_thread();
    let began = std::time::Instant::now();
    let done = map_scattered(addresses, n, pages);
    let ns = began.elapsed().as_nanos() as u64;
    for (count, n) in soft::SCATTERED.iter().zip([1, n as u64, ns]) {
        count.fetch_add(n, Ordering::Relaxed);
    }
    soft::SCATTERED[3].fetch_max(ns, Ordering::Relaxed);
    done
}

/// [`XMemMapPhysicalPagesScatter`], counted.
fn map_scattered(addresses: *const *mut c_void, n: usize, pages: *const usize) -> BOOL {
    if n > 0 && soft::aside() > 0 {
        // SAFETY: the title passes `n` addresses and, unless null, `n` pages.
        let wanted: Vec<(usize, usize)> = (0..n)
            .map(|i| unsafe { (*addresses.add(i) as usize, if pages.is_null() { 0 } else { *pages.add(i) }) })
            .collect();
        if soft::takes_scatter(wanted.iter().map(|w| w.0)) {
            return soft::scatter_aside(&wanted).into();
        }
    }
    if soft::level() >= 2 {
        // SAFETY: the title passes `n` addresses and, unless null, `n` pages.
        let wanted: Vec<(usize, usize)> = (0..n)
            .map(|i| unsafe { (*addresses.add(i) as usize, if pages.is_null() { 0 } else { *pages.add(i) }) })
            .collect();
        // Into the title's page pool: in the table of streamed pages (`soft`).
        if n > 0 && soft::takes_title_maps(wanted.iter().map(|w| w.0)) {
            return soft::title_maps(&wanted).into();
        }
    }
    if side_by_side() > 1 && n > 1 {
        // Read before any lock is taken, as in `XMemMapPhysicalPages`.
        let wanted: Vec<(usize, usize)> = (0..n)
            // SAFETY: the title passes `n` addresses and, unless null, `n` pages.
            .map(|i| unsafe { (*addresses.add(i) as usize, if pages.is_null() { 0 } else { *pages.add(i) }) })
            .collect();
        if wanted.iter().all(|w| w.0 % PAGE == 0) {
            return scatter(&wanted).into();
        }
    }
    for i in 0..n {
        // SAFETY: the title passes `n` addresses and, unless null, `n` pages.
        let (address, page) = unsafe {
            (
                *addresses.add(i),
                if pages.is_null() || *pages.add(i) == 0 {
                    std::ptr::null()
                } else {
                    pages.add(i)
                },
            )
        };
        if XMemMapPhysicalPages(address, 1, page).is_null() {
            return 0;
        }
    }
    1
}

/// Maps the physical pages shown at `[from, from + len)` at `to` as well,
/// in place of what `to` shows; `from` 0 unmaps. The GPU's page-mapping
/// copies (`victory_gpu`, queue `CopyPageMappingsBatchX`):
/// the title maps pages into a pool view, then has the GPU map them into its tiled
/// heap. Page by page; false if a source page is not mapped physical memory.
pub fn map_alias(to: u64, from: u64, len: u64) -> bool {
    if legacy::on() {
        return legacy::map_alias(to, from, len);
    }
    let (to, from, len) = (to as usize, from as usize, len as usize);
    victory_gpu::title_memory_streamed(to, len);
    let _costed = Costed::begin(None);
    let _busy = Busy::begin();
    let mut physical = physical();
    // As in `XMemMapPhysicalPages`: no read in place meets the gap.
    let _changing = victory_gpu::title_memory_remapping();
    // The sources first: the table may show them, and stops showing `to`.
    let sources: Vec<Option<Slice>> =
        (0..len).step_by(PAGE).map(|k| (from != 0).then(|| physical.shown_at(from + k)).flatten()).collect();
    soft::take(&mut physical, to, len);
    unmap(&mut physical, to, len);
    for k in (0..len).step_by(PAGE) {
        if from == 0 {
            break;
        }
        let at = from + k;
        let Some(slice) = physical.shown_at(at).or_else(|| sources[k / PAGE].clone()) else {
            return false;
        };
        if !map(&mut physical, to + k, PAGE, slice) {
            return false;
        }
    }
    true
}

/// [`map_alias`] of many ranges, in order.
pub fn map_aliases(ranges: &[(u64, u64, u64)]) -> bool {
    if legacy::on() {
        return legacy::map_aliases(ranges);
    }
    let _costed = Costed::begin(None);
    lift_thread();
    for &(to, _, len) in ranges {
        victory_gpu::title_memory_streamed(to as usize, len as usize);
    }
    if side_by_side() <= 1 {
        return ranges.iter().all(|&(to, from, len)| map_alias(to, from, len));
    }
    // By the page: the address, and the one whose page it is to show.
    let pages: Vec<(usize, Option<usize>)> = ranges
        .iter()
        .flat_map(|&(to, from, len)| {
            (0..len as usize).step_by(PAGE).map(move |k| (to as usize + k, (from != 0).then_some(from as usize + k)))
        })
        .collect();
    if pages.iter().any(|p| p.0 % PAGE != 0 || p.1.is_some_and(|from| from % PAGE != 0)) {
        return ranges.iter().all(|&(to, from, len)| map_alias(to, from, len));
    }
    let mut ok = true;
    let mut at = 0;
    while at < pages.len() {
        let _busy = Busy::begin();
        let mut physical = physical();
        let mut ops: Vec<Op> = Vec::new();
        let mut touched = std::collections::HashSet::new();
        for &(to, from) in &pages[at..] {
            // A page the group changes already, or one it would be mapped
            // from: after it.
            if ops.len() == GROUP || touched.contains(&to) || from.is_some_and(|from| touched.contains(&from)) {
                break;
            }
            let slice = from.map(|from| physical.shown_at(from));
            ok &= !matches!(slice, Some(None));
            touched.insert(to);
            ops.push(Op::new(to, slice.flatten()));
            at += 1;
        }
        let _changing = victory_gpu::title_memory_remapping();
        ok &= change(&mut physical, ops);
    }
    ok
}

/// Whether the GPU's page-mapping copies (`CopyPageMappingsBatchX`) are
/// done by a thread of ours after the call returns ([`map_aliases_later`];
/// `VICTORY_ASYNC_ALIAS=1`; off: in the call, as before).
///
/// The title's render thread pumps its texture streaming at the end of each
/// frame (image +0x11fd60 calls +0x4fd22d0) and maps the batch's pages in its
/// tiled heap this way, a queue's call that costs nothing on the console. Here
/// each call took about 2 ms (the address-space lock our guards' protection
/// changes take too): 0.7 s of every second of play on average, up to 2 s,
/// and the frame waited for it. What reads those addresses is ours: texture
/// uploads, after the title has seen the batch done; the batch's status entry
/// is written only once the mappings asked before it are done
/// (`dstorage`'s `flush`, [`aliases_done`]).
pub fn async_aliases() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| std::env::var_os("VICTORY_ASYNC_ALIAS").is_some_and(|v| v == "1"));
    *ON
}

/// A page-mapping copy to do: its number, its pages (their sources looked up
/// when the title asked, [`map_aliases_later`]) and the thread that asked.
struct Job {
    number: u64,
    ops: Vec<Op>,
}

/// Page-mapping copies to do, in the order asked.
static ALIASES: (Mutex<std::collections::VecDeque<Job>>, std::sync::Condvar) =
    (Mutex::new(std::collections::VecDeque::new()), std::sync::Condvar::new());
/// The number of the last page-mapping copy asked for, and the one up to
/// which all are done (copies may be done out of order, [`Order`]).
static ALIASES_ASKED: AtomicU64 = AtomicU64::new(0);
static ALIASES_DONE: AtomicU64 = AtomicU64::new(0);

/// Which copies DirectStorage's status entries wait for, and what is done
/// past [`ALIASES_DONE`] (`VICTORY_ALIAS_PRECISE=1`; off: an entry waits for
/// every copy asked before it, done in order, as before).
///
/// Off by default since play-20261127-194107: black textures (zeros read
/// through pages not yet showing their new physical pages) came with it.
/// An entry released before copies of other threads, or before copies that
/// map a page the title then draws from without a read of its own in the
/// batch (a move of pages already streamed in), lets our uploads read those
/// pages too early; matching each read's pages is not enough for the
/// latter. What it would need first: uploads that wait for, or pass over,
/// title memory a copy not done yet changes.
///
/// The title's streaming asks the page-mapping copies of a batch, then
/// enqueues the batch's reads and its status entry, from one thread (image
/// +0xe88f0: the mapping list at +0xf2c470, then the entry). Waiting for every
/// copy asked before, an entry waited for the whole queue (up to 9 copies of
/// up to 2,500 pages, 0.3-0.7 ms a page while driving, play-20261127-184149:
/// entries held 0.2-1.0 s, the title waiting for them). Now an entry
/// enqueued by a thread that asks copies itself waits for the copies that
/// thread asked since its last entry (`status_needs`); the copier does a copy
/// such an entry waits for first, unless an earlier one changes one of its
/// pages ([`pick`]). Entries of threads that never asked a copy wait for
/// every copy asked before them, as before.
struct Order {
    /// Copies done whose number is past [`ALIASES_DONE`].
    done_above: std::collections::BTreeSet<u64>,
    /// Copies not done yet, with the thread that asked each.
    pending: BTreeMap<u64, u32>,
    /// Copies a held status entry waits for.
    needed: std::collections::BTreeSet<u64>,
    /// Per thread that enqueues entries, the copies asked when it enqueued
    /// its last one.
    last_entry: HashMap<u32, u64>,
    /// Threads that asked a copy.
    askers: std::collections::HashSet<u32>,
    /// Pages copies not done yet change, with how many of them do; and per
    /// such copy its pages ([`wait_aliases_over`]).
    targets: HashMap<usize, u32>,
    job_targets: HashMap<u64, Vec<usize>>,
}

static ORDER: LazyLock<Mutex<Order>> = LazyLock::new(|| {
    Mutex::new(Order {
        done_above: Default::default(),
        pending: BTreeMap::new(),
        needed: Default::default(),
        last_entry: HashMap::new(),
        askers: Default::default(),
        targets: HashMap::new(),
        job_targets: HashMap::new(),
    })
});

fn order() -> MutexGuard<'static, Order> {
    ORDER.lock().unwrap_or_else(|e| e.into_inner())
}

fn precise() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| std::env::var_os("VICTORY_ALIAS_PRECISE").is_some_and(|v| v == "1"));
    *ON
}

fn this_thread() -> u32 {
    // SAFETY: a plain query.
    unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }
}

/// For a status entry being enqueued on this thread: the copies it waits
/// for, or `None` for every copy asked so far ([`Order`]).
pub(crate) fn status_needs() -> Option<Vec<u64>> {
    let asked = aliases_asked();
    needs_of(&mut order(), this_thread(), asked)
}

/// [`status_needs`] for thread `me` with copies up to `asked` asked.
fn needs_of(order: &mut Order, me: u32, asked: u64) -> Option<Vec<u64>> {
    let since = order.last_entry.insert(me, asked).unwrap_or(0);
    if !precise() || !order.askers.contains(&me) {
        return None;
    }
    // No copy asked since this thread's last status: nothing to wait for. (A
    // range `since + 1..=since` starts after it ends, which BTreeMap::range
    // panics on: on a title thread, in a function that cannot unwind, that
    // aborted the process, play-20261127-190134.)
    if asked <= since {
        return Some(Vec::new());
    }
    Some(order.pending.range(since + 1..=asked).filter(|entry| *entry.1 == me).map(|entry| *entry.0).collect())
}

/// Whether copy `number` is done.
fn copy_done(order: &Order, number: u64) -> bool {
    number <= aliases_done() || order.done_above.contains(&number)
}

/// Whether a status entry that waits for `need` (or, with `None`, for every
/// copy up to `aliases`) may be written.
pub(crate) fn status_ready(aliases: u64, need: Option<&[u64]>) -> bool {
    match need {
        Some(need) => {
            let order = order();
            need.iter().all(|&n| copy_done(&order, n))
        }
        None => aliases <= aliases_done(),
    }
}

/// A status entry is held for `need` (or every copy up to `aliases`): the
/// copier does those first ([`pick`]) and in groups of [`GROUP`].
pub(crate) fn status_held(aliases: u64, need: Option<&[u64]>) {
    match need {
        Some(need) => {
            let mut order = order();
            let open: Vec<u64> = need.iter().copied().filter(|&n| !copy_done(&order, n)).collect();
            if let Some(&most) = open.iter().max() {
                STATUS_WANTS.fetch_max(most, Ordering::AcqRel);
            }
            order.needed.extend(open);
        }
        None => {
            STATUS_WANTS.fetch_max(aliases, Ordering::AcqRel);
        }
    }
}

/// Copies `numbers` are done: the mark up to which all are moves on.
fn copies_done(numbers: &[u64]) {
    let mut order = order();
    for &n in numbers {
        order.pending.remove(&n);
        order.needed.remove(&n);
        order.done_above.insert(n);
        for page in order.job_targets.remove(&n).unwrap_or_default() {
            if let std::collections::hash_map::Entry::Occupied(mut left) = order.targets.entry(page) {
                *left.get_mut() -= 1;
                if *left.get() == 0 {
                    left.remove();
                }
            }
        }
    }
    let mut done = aliases_done();
    while order.done_above.remove(&(done + 1)) {
        done += 1;
    }
    order.done_above.retain(|&n| n > done);
    ALIASES_DONE.store(done, Ordering::Release);
}

/// Pages a fold of copies changes at most ([`pick`]).
const FOLD_MOST: usize = 4096;

/// Whether copies queued behind the one done that change the same pages are
/// done with it, each page as the last of them asks (`VICTORY_ALIAS_FOLD=1`;
/// off: each copy on its own).
///
/// Off by default since play-20261127-194107, where black textures came with
/// it and [`precise`]: our uploads read title memory when the title has seen
/// a batch done, and a fold shows a page as a later copy leaves it before
/// that batch's entry is written, where copy by copy an upload in between
/// saw what the earlier copy mapped.
fn fold_on() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| std::env::var_os("VICTORY_ALIAS_FOLD").is_some_and(|v| v == "1"));
    *ON
}

/// The copies the copier does next, taken out of `queue` (not empty):
/// - the first one a held status entry waits for, if no copy before it
///   changes one of its pages ([`Order::needed`]); else the first;
/// - with it ([`fold_on`]), the copies behind it that change one of the
///   pages taken so far, as long as none of those changes a page of a copy
///   left in the queue before it (such pages keep their order), up to
///   [`FOLD_MOST`] pages. They are done as one: each page as the last of
///   them asks, the pages the others asked for in between never mapped.
///   Nothing can see those in between: every copy folded was asked before
///   any of them is done, and no entry that waits for one is written before
///   all are.
fn pick(queue: &mut std::collections::VecDeque<Job>) -> Vec<Job> {
    use std::collections::HashSet;
    let targets = |job: &Job| job.ops.iter().map(|op| op.at).collect::<Vec<usize>>();
    let mut first = 0;
    if precise() && queue.len() > 1 {
        let needed = order().needed.clone();
        if !needed.is_empty() && !needed.contains(&queue[0].number) {
            let mut earlier: HashSet<usize> = HashSet::new();
            for (i, job) in queue.iter().enumerate() {
                let pages = targets(job);
                if needed.contains(&job.number) && pages.iter().all(|p| !earlier.contains(p)) {
                    first = i;
                    break;
                }
                earlier.extend(pages);
            }
            if first > 0 {
                FOLDS[2].fetch_add(1, Ordering::Relaxed);
            }
        }
    }
    let mut skipped: HashSet<usize> = queue.iter().take(first).flat_map(targets).collect();
    let Some(lead) = queue.remove(first) else {
        return Vec::new();
    };
    let mut taken: HashSet<usize> = targets(&lead).into_iter().collect();
    let mut picked = vec![lead];
    if fold_on() {
        let mut i = first;
        while i < queue.len() && taken.len() < FOLD_MOST {
            let pages = targets(&queue[i]);
            let overlaps = |set: &HashSet<usize>| pages.iter().any(|p| set.contains(p));
            if overlaps(&taken) {
                if overlaps(&skipped) {
                    break;
                }
                taken.extend(pages);
                if let Some(job) = queue.remove(i) {
                    picked.push(job);
                }
                continue;
            }
            skipped.extend(pages);
            i += 1;
        }
    }
    picked
}

/// Of the copier since its last line: copies folded into another, their
/// pages that no longer needed a change of their own, and copies done ahead
/// of earlier ones for a status entry ([`pick`]).
static FOLDS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The ops of `jobs` (in the order asked) as one: per page the last asked.
fn folded(jobs: Vec<Job>) -> (Vec<u64>, Vec<Op>) {
    let numbers: Vec<u64> = jobs.iter().map(|job| job.number).collect();
    let all: usize = jobs.iter().map(|job| job.ops.len()).sum();
    let mut last: BTreeMap<usize, Op> = BTreeMap::new();
    for job in jobs {
        for op in job.ops {
            last.insert(op.at, op);
        }
    }
    let ops: Vec<Op> = last.into_values().collect();
    if numbers.len() > 1 {
        FOLDS[0].fetch_add(numbers.len() as u64 - 1, Ordering::Relaxed);
    }
    FOLDS[1].fetch_add((all - ops.len()) as u64, Ordering::Relaxed);
    (numbers, ops)
}
/// Woken when one is done ([`wait_aliases`]).
static ALIASES_MOVED: (Mutex<()>, std::sync::Condvar) = (Mutex::new(()), std::sync::Condvar::new());

/// The number of the last page-mapping copy asked for: done once
/// [`aliases_done`] reaches it.
pub(crate) fn aliases_asked() -> u64 {
    ALIASES_ASKED.load(Ordering::Acquire)
}

/// The number of the last page-mapping copy done.
pub(crate) fn aliases_done() -> u64 {
    ALIASES_DONE.load(Ordering::Acquire)
}

/// Waits until the page-mapping copies asked for so far are done.
pub fn wait_aliases() {
    let asked = aliases_asked();
    let (lock, moved) = &ALIASES_MOVED;
    let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
    while aliases_done() < asked {
        held = moved.wait_timeout(held, std::time::Duration::from_millis(5)).unwrap_or_else(|e| e.into_inner()).0;
    }
}

/// Waits until no page-mapping copy asked before and not done yet changes a
/// page of `[base, base + len)` (`VICTORY_ALIAS_WAIT_OVER`, on; `0`: until
/// all copies asked before are done, [`wait_aliases`], as before).
///
/// The title's streaming maps a batch's pages one call per page
/// (`XMemMapPhysicalPagesScatter` with one mapping thread, -Fast) between
/// the page-mapping copies it asks for the same batch (image +0xf2c470), and
/// each call waited for every copy asked before it: the copy asked just
/// before became the title's own wait. In the freeze of
/// play-20261127-194107 the streaming thread stood 8.6 s of 30 there, beside
/// 10 s unmapping and 4.7 s mapping its pages, and the status entries it
/// then enqueued waited 0.6-1.4 s. A map of other pages needs nothing of
/// those copies: a copy's sources were looked up when it was asked, and the
/// pages it changes are its own.
fn wait_aliases_over(base: usize, len: usize) {
    static ON: LazyLock<bool> = LazyLock::new(|| std::env::var_os("VICTORY_ALIAS_WAIT_OVER").is_none_or(|v| v != "0"));
    if !*ON {
        return wait_aliases();
    }
    let first = base - base % PAGE;
    let end = base.saturating_add(len);
    let busy = || {
        let order = order();
        !order.targets.is_empty() && (first..end).step_by(PAGE).any(|page| order.targets.contains_key(&page))
    };
    if !busy() {
        OVER_WAITS[0].fetch_add(1, Ordering::Relaxed);
        return;
    }
    let started = std::time::Instant::now();
    let (lock, moved) = &ALIASES_MOVED;
    let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
    while busy() {
        held = moved.wait_timeout(held, std::time::Duration::from_millis(5)).unwrap_or_else(|e| e.into_inner()).0;
    }
    OVER_WAITS[1].fetch_add(1, Ordering::Relaxed);
    OVER_WAITS[2].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
}

/// Since the copier's last line ([`wait_aliases_over`]): title maps that
/// went on at once, those that waited for a copy of their pages, and the
/// microseconds they waited.
static OVER_WAITS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Title threads waiting for [`PHYSICAL`] in [`defer_aliases`].
static TITLE_WANTS_PHYSICAL: AtomicUsize = AtomicUsize::new(0);
/// Since the last report ([`physical_for_title`]): waits of the title's
/// threads there that found the lock taken, their microseconds in all and
/// the longest; and the microseconds the mapper stood aside for them.
static TITLE_WAITS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// [`physical`] for a title thread that asks for page-mapping copies
/// ([`defer_aliases`]): the thread that does them stands aside for it
/// between its groups ([`make_way_for_title`]).
///
/// It looks up the pages at `from` only (page-aligned addresses): while the
/// copier's group is in flight ([`Physical::in_flight`]) it goes on unless
/// one of those is among its pages, and then waits for the group to be done.
fn physical_for_title(from: &[usize]) -> MutexGuard<'static, Physical> {
    let started = std::time::Instant::now();
    let mut waited = false;
    let mut physical = match PHYSICAL.try_lock() {
        Ok(physical) => physical,
        Err(_) => {
            waited = true;
            TITLE_WANTS_PHYSICAL.fetch_add(1, Ordering::AcqRel);
            let physical = physical_raw();
            TITLE_WANTS_PHYSICAL.fetch_sub(1, Ordering::AcqRel);
            physical
        }
    };
    let in_flight = |physical: &Physical| {
        !physical.in_flight.is_empty() && from.iter().any(|at| physical.in_flight.contains(&(at - at % PAGE)))
    };
    if !physical.in_flight.is_empty() {
        IN_FLIGHT[0].fetch_add(1, Ordering::Relaxed);
    }
    if in_flight(&physical) {
        IN_FLIGHT[1].fetch_add(1, Ordering::Relaxed);
        waited = true;
        while in_flight(&physical) {
            physical = SETTLED.wait(physical).unwrap_or_else(|e| e.into_inner());
        }
    }
    if waited {
        let us = started.elapsed().as_micros() as u64;
        TITLE_WAITS[0].fetch_add(1, Ordering::Relaxed);
        TITLE_WAITS[1].fetch_add(us, Ordering::Relaxed);
        TITLE_WAITS[2].fetch_max(us, Ordering::Relaxed);
    }
    physical
}

/// Since the copier's last line: the title's lookups that found a group of
/// the copier in flight and went on beside it, those that had to wait for
/// it (one of their pages was in it), and the copier's groups done with the
/// lock let go and the microseconds it held the lock for them in all
/// ([`copy_outside`]).
static IN_FLIGHT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The thread that does the page-mapping copies ([`alias_mapper`]), before it
/// takes [`PHYSICAL`] for its next group: while a title thread waits for that
/// lock, it lets it have it first (`VICTORY_ALIAS_YIELD`, on; `0`: takes it
/// again at once, as before), for at most [`YIELD_MOST`].
///
/// The lock is not fair: the thread let go of it after a group of system
/// calls and took it again for the next before the title's render thread,
/// woken, got to it, so that thread's next copy of page mappings waited for
/// most of the queue. In the spike of play-20261127-152416 (21:28:49-54, 7
/// fps; the title "had not submitted" 48 ms of each 140 ms frame) the render
/// thread stood there 44 % of the wall time, a third of the copier's
/// 66 % in its system calls; it is nowhere in steady driving.
///
/// Off unless `VICTORY_ALIAS_YIELD=1` now: standing aside (and groups of 8
/// pages) halved the copier's pace, every status entry of DirectStorage
/// waits for the copies asked before it, and the title, waiting for those
/// entries, froze for seconds while driving fast (play-20261127-165235:
/// entries held 1.1-1.2 s; the A/B run play-20261127-170032 without both:
/// 195 ms at worst). The groups are now small only when nothing waits for
/// the copier ([`group_now`]).
fn make_way_for_title() {
    const YIELD_MOST: std::time::Duration = std::time::Duration::from_millis(2);
    static ON: LazyLock<bool> = LazyLock::new(|| std::env::var_os("VICTORY_ALIAS_YIELD").is_some_and(|v| v == "1"));
    if !*ON || TITLE_WANTS_PHYSICAL.load(Ordering::Acquire) == 0 {
        return;
    }
    let started = std::time::Instant::now();
    while TITLE_WANTS_PHYSICAL.load(Ordering::Acquire) > 0 && started.elapsed() < YIELD_MOST {
        std::thread::yield_now();
    }
    TITLE_WAITS[3].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
}

/// Pages the copier changes per hold of [`PHYSICAL`] while a title thread
/// waits for that lock and nothing waits for the copier ([`group_now`];
/// `VICTORY_ALIAS_GROUP`, 1 to [`GROUP`], [`ALIAS_GROUP`] unless set; 64:
/// always groups of 64, as before).
///
/// With 64 a group of system calls took 30-58 ms while the world streamed
/// in, and the render thread waited for the page lock 36-50 ms of every
/// second (play-20261127-160407). With 8 always (play-20261127-160853) 5-10
/// ms, but the copier went at half its pace or less, its small holds taking
/// turns with the title's own groups of 64, and DirectStorage's status
/// entries, each written only once the copies asked before it are done,
/// waited for it for seconds (play-20261127-165235).
fn alias_group() -> usize {
    static N: LazyLock<usize> = LazyLock::new(|| {
        std::env::var("VICTORY_ALIAS_GROUP").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(ALIAS_GROUP).clamp(1, GROUP)
    });
    *N
}

/// [`alias_group`] unless set.
const ALIAS_GROUP: usize = 8;

/// The highest copy (by its number, [`ALIASES_ASKED`]) a DirectStorage status
/// entry was held for ([`status_waits_for`]).
static STATUS_WANTS: AtomicU64 = AtomicU64::new(0);

/// Whether the copier stands with nothing to do (waiting for a copy to be
/// asked), for `dstorage`'s count of entries held while it does: there
/// should be none.
pub(crate) fn copier_idle() -> bool {
    COPIER_IDLE.load(Ordering::Acquire)
}

static COPIER_IDLE: AtomicBool = AtomicBool::new(true);

/// Pages the copier changes in its next hold of the page lock, doing copy
/// `number`: [`GROUP`] while anything waits for it (a status entry held for
/// this copy or a later one, or copies queued behind it), so that it goes
/// at its full pace; [`alias_group`] while only a title thread waits for the
/// lock, so that it does not wait long.
fn group_now(number: u64) -> usize {
    let waited_for = STATUS_WANTS.load(Ordering::Acquire) >= number || ALIASES_ASKED.load(Ordering::Acquire) > number;
    if !waited_for && TITLE_WANTS_PHYSICAL.load(Ordering::Acquire) > 0 {
        COPIER[6].fetch_add(1, Ordering::Relaxed);
        alias_group()
    } else {
        COPIER[7].fetch_add(1, Ordering::Relaxed);
        GROUP
    }
}

/// The copier since its last line, by index: 0 copies done, 1 their pages,
/// 2 microseconds they took in all, 3 the longest one's and 4 its pages,
/// 6 small groups and 7 groups of [`GROUP`], 8 microseconds changing pages
/// (`change`, the system calls and their notes), 9 waiting for the page lock
/// and 10 for the mapping lock (`title_memory_remapping`), 11 the most copies
/// queued at once, 12 status entries found held for copies while the copier
/// had nothing to do.
static COPIER: [AtomicU64; 14] = [const { AtomicU64::new(0) }; 14];

fn timed_us(started: std::time::Instant) -> u64 {
    started.elapsed().as_micros() as u64
}

/// Says what [`TITLE_WAITS`] counted, every five seconds or so (called by the
/// copier after each copy).
fn title_waits_line() {
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = std::time::Instant::now();
    let Some(since) = *last else {
        *last = Some(now);
        return;
    };
    let secs = now.duration_since(since).as_secs_f64();
    if secs < 5.0 {
        return;
    }
    *last = Some(now);
    let n: [u64; 4] = std::array::from_fn(|i| TITLE_WAITS[i].swap(0, Ordering::Relaxed));
    let c: [u64; 14] = std::array::from_fn(|i| COPIER[i].swap(0, Ordering::Relaxed));
    let [waiting, aside, superseded, tickets] = victory_gpu::texback_waiting();
    let ms = |us: u64| us as f64 / 1000.0;
    let over: [u64; 3] = std::array::from_fn(|i| OVER_WAITS[i].swap(0, Ordering::Relaxed));
    tracing::info!(
        "the title's maps per second: {:.1} went on beside copies not done yet, {:.1} waited for a copy of their pages, {:.1} ms (VICTORY_ALIAS_WAIT_OVER); \
         maps of what a page shows already left as they were {:.1} (VICTORY_MAP_SAME)",
        over[0] as f64 / secs,
        over[1] as f64 / secs,
        ms(over[2]) / secs,
        SAME_MAPS.swap(0, Ordering::Relaxed) as f64 / secs
    );
    if let Some(line) = soft::line(secs) {
        tracing::info!("{line}");
    }
    let folds: [u64; 3] = std::array::from_fn(|i| FOLDS[i].swap(0, Ordering::Relaxed));
    tracing::info!(
        "page-mapping copies beside the title per second: {:.1} folded into the one before them, {:.0} pages that needed no change of their own (VICTORY_ALIAS_FOLD); \
         {:.1} copies done ahead of earlier ones for a status entry waiting for them (VICTORY_ALIAS_PRECISE)",
        folds[0] as f64 / secs,
        folds[1] as f64 / secs,
        folds[2] as f64 / secs
    );
    let flight: [u64; 4] = std::array::from_fn(|i| IN_FLIGHT[i].swap(0, Ordering::Relaxed));
    tracing::info!(
        "page-mapping copies beside the title, the page lock let go for the system calls (VICTORY_ALIAS_OUTSIDE) per second: {:.1} groups, \
         the copier holding the lock {:.1} ms for them; the title's lookups that went on beside a group in flight {:.1}, that waited for it {:.1}",
        flight[2] as f64 / secs,
        ms(flight[3]) / secs,
        flight[0] as f64 / secs,
        flight[1] as f64 / secs
    );
    let runs: [u64; 3] = std::array::from_fn(|i| RUNS[i].swap(0, Ordering::Relaxed));
    let calls: [u64; 4] = [0, 2, 4, 6].map(|i| CALLS[i].swap(0, Ordering::Relaxed));
    let pages = c[1].max(1) as f64;
    tracing::info!(
        "page-mapping system calls of ours per second (VICTORY_MAP_RUNS): {:.0} unmappings, {:.0} cuts and joins of placeholders, {:.0} mappings, {:.0} commits, \
         {:.2} a page copied; runs of pages mapped as one view {:.1} ({:.0} pages), done page by page after all {:.1}",
        calls[0] as f64 / secs,
        calls[1] as f64 / secs,
        calls[2] as f64 / secs,
        calls[3] as f64 / secs,
        calls.iter().sum::<u64>() as f64 / pages,
        runs[0] as f64 / secs,
        runs[1] as f64 / secs,
        runs[2] as f64 / secs
    );
    tracing::info!(
        "page-mapping copies beside the title (VICTORY_ASYNC_ALIAS) per second: {:.1} copies of {:.0} pages, the copier busy {:.0} ms with them \
         ({:.0} ms changing pages, {:.1} ms waiting for the page lock, {:.1} ms for the mapping lock); the longest copy {:.0} ms ({} pages), \
         at most {} copies queued; groups of {} pages {:.1}, small ones ({} pages, a title thread waiting and nothing waiting for the copier) {:.1}; \
         status entries found held for copies while the copier had nothing to do {} (should be 0); \
         the title's threads waited for the page lock {:.1} times, {:.2} ms (the longest {:.2} ms since the last line); the copier stood aside for them {:.2} ms (VICTORY_ALIAS_YIELD); \
         textures copied back waiting for the mapping lock now {waiting} (handed aside {aside}, replaced by a newer copy {superseded} since the start), tickets kept {tickets}",
        c[0] as f64 / secs,
        c[1] as f64 / secs,
        ms(c[2]) / secs,
        ms(c[8]) / secs,
        ms(c[9]) / secs,
        ms(c[10]) / secs,
        ms(c[3]),
        c[4],
        c[11],
        GROUP,
        c[7] as f64 / secs,
        alias_group(),
        c[6] as f64 / secs,
        c[12],
        n[0] as f64 / secs,
        n[1] as f64 / 1000.0 / secs,
        n[2] as f64 / 1000.0,
        n[3] as f64 / 1000.0 / secs
    );
}

/// `dstorage` found a status entry held for copies while the copier had
/// nothing to do ([`copier_idle`]).
pub(crate) fn held_while_idle() {
    COPIER[12].fetch_add(1, Ordering::Relaxed);
}

/// [`map_aliases`], done by a thread of ours after it returns
/// ([`async_aliases`]). Each page's source (the physical page shown at it
/// now) is looked up here: the title may map other pages there before the
/// thread gets to it. Ranges mapped from one another, or not on whole pages,
/// are mapped in the call, after what was asked before.
pub fn map_aliases_later(ranges: &[(u64, u64, u64)]) -> bool {
    let _doing = crate::title_pump::doing(crate::title_pump::Doing::CopyMappings);
    if legacy::on() {
        return legacy::map_aliases_later(ranges);
    }
    // In the table of streamed pages, at once (`VICTORY_SOFT_PAGES`, `soft`).
    if soft::level() >= 1 {
        if let Some(ok) = soft::copies(ranges) {
            return ok;
        }
        wait_aliases();
        return map_aliases(ranges);
    }
    if !async_aliases() {
        return map_aliases(ranges);
    }
    defer_aliases(ranges)
}

/// [`map_aliases_later`] whatever the switch.
fn defer_aliases(ranges: &[(u64, u64, u64)]) -> bool {
    if legacy::on() {
        return legacy::defer_aliases(ranges);
    }
    for &(to, _, len) in ranges {
        victory_gpu::title_memory_streamed(to as usize, len as usize);
    }
    let pages: Vec<(usize, Option<usize>)> = ranges
        .iter()
        .flat_map(|&(to, from, len)| {
            (0..len as usize).step_by(PAGE).map(move |k| (to as usize + k, (from != 0).then_some(from as usize + k)))
        })
        .collect();
    let targets: std::collections::HashSet<usize> = pages.iter().map(|p| p.0).collect();
    let aligned = pages.iter().all(|p| p.0 % PAGE == 0 && p.1.is_none_or(|from| from % PAGE == 0));
    if !aligned || pages.iter().any(|p| p.1.is_some_and(|from| targets.contains(&from))) {
        wait_aliases();
        return map_aliases(ranges);
    }
    let mut ok = true;
    let ops: Vec<Op> = {
        let from: Vec<usize> = pages.iter().filter_map(|p| p.1).collect();
        let physical = physical_for_title(&from);
        pages
            .iter()
            .map(|&(to, from)| {
                let slice = from.map(|from| physical.shown_at(from));
                ok &= !matches!(slice, Some(None));
                Op::new(to, slice.flatten())
            })
            .collect()
    };
    if ops.is_empty() {
        return ok;
    }
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        if let Err(e) = std::thread::Builder::new().name("victory-alias-mapper".into()).spawn(alias_mapper) {
            tracing::warn!(error = %e, "no thread for page-mapping copies; they are done in the call");
        }
    });
    let (queue, work) = &ALIASES;
    {
        let mut queue = queue.lock().unwrap_or_else(|e| e.into_inner());
        let number = ALIASES_ASKED.fetch_add(1, Ordering::AcqRel) + 1;
        {
            // (Under the queue's lock, as the number: `status_needs` on this
            // thread sees every copy it asked.)
            let me = this_thread();
            let mut order = order();
            order.pending.insert(number, me);
            order.askers.insert(me);
            let pages: Vec<usize> = ops.iter().map(|op| op.at).collect();
            for &page in &pages {
                *order.targets.entry(page).or_default() += 1;
            }
            order.job_targets.insert(number, pages);
        }
        queue.push_back(Job { number, ops });
    }
    work.notify_one();
    ok
}

/// Does the page-mapping copies asked for ([`map_aliases_later`]), in order,
/// a group of pages at a time under the locks, as [`map_aliases`] does; then
/// writes the status entries that waited for them.
fn alias_mapper() {
    lift_thread();
    let (queue, work) = &ALIASES;
    loop {
        let jobs = {
            let mut queue = queue.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if !queue.is_empty() {
                    break pick(&mut queue);
                }
                COPIER_IDLE.store(true, Ordering::Release);
                queue = work.wait(queue).unwrap_or_else(|e| e.into_inner());
            }
        };
        COPIER_IDLE.store(false, Ordering::Release);
        let number = jobs[0].number;
        let (numbers, ops) = folded(jobs);
        let queued = ALIASES_ASKED.load(Ordering::Acquire).saturating_sub(number) + 1;
        COPIER[11].fetch_max(queued, Ordering::Relaxed);
        let job_started = std::time::Instant::now();
        let pages = ops.len() as u64;
        let _costed = Costed::begin(None);
        let mut ops = ops.into_iter().peekable();
        let mut ok = true;
        while ops.peek().is_some() {
            let group: Vec<Op> = ops.by_ref().take(group_now(number)).collect();
            let _busy = Busy::begin();
            make_way_for_title();
            let asked = std::time::Instant::now();
            let mut physical = physical();
            COPIER[9].fetch_add(timed_us(asked), Ordering::Relaxed);
            let asked = std::time::Instant::now();
            let _changing = victory_gpu::title_memory_remapping();
            COPIER[10].fetch_add(timed_us(asked), Ordering::Relaxed);
            let calls = std::time::Instant::now();
            ok &= if copy_outside_on() {
                copy_outside(physical, _changing, group)
            } else {
                let ok = change(&mut physical, group);
                drop(_changing);
                ok
            };
            COPIER[8].fetch_add(timed_us(calls), Ordering::Relaxed);
        }
        let us = timed_us(job_started);
        COPIER[0].fetch_add(1, Ordering::Relaxed);
        COPIER[1].fetch_add(pages, Ordering::Relaxed);
        COPIER[2].fetch_add(us, Ordering::Relaxed);
        if us > COPIER[3].load(Ordering::Relaxed) {
            COPIER[3].store(us, Ordering::Relaxed);
            COPIER[4].store(pages, Ordering::Relaxed);
        }
        if !ok {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("a page-mapping copy done beside the title failed"));
        }
        copies_done(&numbers);
        {
            let (lock, moved) = &ALIASES_MOVED;
            let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
            moved.notify_all();
        }
        super::dstorage::aliases_done_now();
        title_waits_line();
    }
}

/// Maps (page number not 0) or unmaps each address; false if a page is not
/// the title's or the host refuses one.
fn scatter(wanted: &[(usize, usize)]) -> bool {
    for &(to, _) in wanted {
        victory_gpu::title_memory_streamed(to, PAGE);
    }
    let mut ok = true;
    let mut at = 0;
    while at < wanted.len() {
        let _busy = Busy::begin();
        let mut costed = Costed::begin(None);
        let mut ops: Vec<Op> = Vec::new();
        let mut physical = physical();
        if let Some(costed) = &mut costed {
            costed.waited = costed.started.elapsed().as_nanos() as u64;
        }
        {
            let table = page_table();
            let mut touched = std::collections::HashSet::new();
            for &(to, page) in &wanted[at..] {
                if ops.len() == GROUP || !touched.insert(to) {
                    break;
                }
                let slice = table.pages.get(&page).cloned();
                if page != 0 && slice.is_none() {
                    tracing::warn!(page, "XMemMapPhysicalPagesScatter: unknown page");
                    ok = false;
                }
                ops.push(Op::new(to, slice));
                at += 1;
            }
        }
        if let Some(costed) = &mut costed {
            costed.pages = Some(ops.len());
        }
        let _changing = victory_gpu::title_memory_remapping();
        ok &= change(&mut physical, ops);
    }
    ok
}

/// Pages changed under the locks at once.
const GROUP: usize = 64;

/// How many threads map a group of pages side by side (`VICTORY_MAP_THREADS`;
/// 8 unless set; 1: the caller alone, a page after the other; `auto`: 1 while
/// mapping takes little of the time, [`WIDE`] while the title streams as fast
/// as its pages are mapped, [`Busy`]).
///
/// shortcut: `auto` is not the default. The intro's diner was there in time
/// with it (one run, textures-d3), but in the dorm, where each call takes 0.3
/// ms of something that only one at a time gets (until a step of the mission,
/// after which it takes 0.01), 16 threads map no more pages than one, and the
/// groups hold the mapping lock: 260 ms a frame against 125 (textures-d4, -d2).
///
/// Mapping and unmapping a view wait for a lock that every protection change
/// of a view takes too, and our guards make 100,000 of those a second, from
/// many threads, in the world: 0.2 to 4 ms a page. One thread stands in that
/// queue once at a time. In a bench (60,000 views, five threads changing
/// protections) one thread mapped 1,500 pages a second, eight 30,000.
fn side_by_side() -> usize {
    // Diagnostics: 1 and 8 by turns.
    #[cfg(all(windows, feature = "diagnostics"))]
    if let Some(on) = victory_gpu::switched("VICTORY_MAP_THREADS") {
        return if on { 8 } else { 1 };
    }
    match asked_threads() {
        Some(n) => n,
        None if BUSY.2.load(Ordering::Relaxed) => WIDE,
        None => 1,
    }
}

/// Threads while the title streams fast: they stand in the host's queue side
/// by side, each for a millisecond or two a page in the world's first seconds.
const WIDE: usize = 16;

/// `VICTORY_MAP_THREADS` as a number; `None`: by how much there is to map.
fn asked_threads() -> Option<usize> {
    static ASKED: LazyLock<Option<usize>> = LazyLock::new(|| {
        match std::env::var("VICTORY_MAP_THREADS") {
            Ok(v) if v.trim() == "auto" => None,
            v => Some(v.ok().and_then(|v| v.trim().parse().ok()).unwrap_or(8).clamp(1, 32)),
        }
    });
    *ASKED
}

/// Of the window under way: when it began, the nanoseconds spent mapping in
/// it; and whether the last one was busy.
static BUSY: (Mutex<Option<std::time::Instant>>, AtomicU64, std::sync::atomic::AtomicBool) =
    (Mutex::new(None), AtomicU64::new(0), std::sync::atomic::AtomicBool::new(false));

/// Counts the time a mapping call of the title's takes, as long as it lives.
/// More than a quarter of a window, and the calls are what loading waits for
/// (one thread of the title's makes them); less than a twentieth, they are
/// not any more.
struct Busy(std::time::Instant);

impl Busy {
    fn begin() -> Busy {
        Busy(std::time::Instant::now())
    }
}

/// Whether mapping is busy after a window of `window` with `spent` in it.
fn busy_after(was: bool, spent: std::time::Duration, window: std::time::Duration) -> bool {
    spent * if was { 20 } else { 4 } > window
}

impl Drop for Busy {
    fn drop(&mut self) {
        const WINDOW: std::time::Duration = std::time::Duration::from_millis(250);
        let now = std::time::Instant::now();
        let all = BUSY.1.fetch_add((now - self.0).as_nanos() as u64, Ordering::Relaxed) + (now - self.0).as_nanos() as u64;
        let mut began = BUSY.0.lock().unwrap_or_else(|e| e.into_inner());
        let window = now - *began.get_or_insert(self.0);
        if window < WINDOW {
            return;
        }
        *began = Some(now);
        BUSY.1.store(0, Ordering::Relaxed);
        let was = BUSY.2.load(Ordering::Relaxed);
        let is = busy_after(was, std::time::Duration::from_nanos(all), window);
        if was != is {
            BUSY.2.store(is, Ordering::Relaxed);
            static SAID: AtomicU64 = AtomicU64::new(0);
            if asked_threads().is_none() && SAID.fetch_add(1, Ordering::Relaxed) < 200 {
                tracing::info!(
                    "title pages are mapped by {} (VICTORY_MAP_THREADS): {:.0} ms of the last {:.0} ms went into mapping calls",
                    if is { "several threads" } else { "the caller alone" },
                    all as f64 / 1e6,
                    window.as_secs_f64() * 1e3
                );
            }
        }
    }
}

/// A page of address space to unmap and, with a slice, map anew.
struct Op {
    at: usize,
    slice: Option<Slice>,
    /// A view of this page alone is there, to be unmapped.
    had: bool,
    /// The placeholder is the page's own (or will be, after the unmapping).
    own: bool,
}

impl Op {
    fn new(at: usize, slice: Option<Slice>) -> Op {
        Op { at, slice, had: false, own: false }
    }

    /// The system calls; whether the host did as asked.
    fn run(&self) -> bool {
        if self.had {
            // SAFETY: a view we mapped; it becomes a placeholder again.
            let gone = counted(Call::Unmap, || unsafe {
                UnmapViewOfFile2(
                    GetCurrentProcess(),
                    MEMORY_MAPPED_VIEW_ADDRESS { Value: self.at as *mut c_void },
                    MEM_PRESERVE_PLACEHOLDER,
                )
            });
            if gone == 0 {
                return false;
            }
        }
        let Some(slice) = &self.slice else {
            return true;
        };
        show(self.at, PAGE, slice, self.own)
    }
}

/// Whether pages side by side that show slices side by side of one section
/// are mapped as one view (`VICTORY_MAP_RUNS=1`; off: a view per page, as
/// before): [`change_runs`]. Off by default: in game few runs formed (2.25
/// calls a page copied either way) and 1,800-4,000 runs a run failed to map
/// (os error 487, "not a placeholder") and were done page by page after a
/// split and two failed calls (runs play-20261127-182610 to -183100).
///
/// Every page was an unmapping, often a cut of its placeholder, a mapping
/// and maybe a commit, each a system call that waits for the process's
/// address-space lock behind our guards' protection changes and the write
/// watch: 0.14 ms a page in the longest copy of play-20261127-175338 (2,316
/// pages in 314 ms), and the copy's status entries and the title's
/// page-lock waits (up to 87 ms at once) waited for all of them. The title's
/// page-mapping copies move runs of consecutive pages from runs of
/// consecutive slices.
fn map_runs() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| std::env::var_os("VICTORY_MAP_RUNS").is_some_and(|v| v == "1"));
    *ON
}

/// Since the copier's last line: runs mapped as one view, their pages, and
/// runs done page by page after all (what was there was not known well
/// enough, or the host refused the joined placeholder or the view).
static RUNS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Whether `b` maps the page after `a`'s with the slice after `a`'s.
fn continues(a: &Op, b: &Op) -> bool {
    b.at == a.at + PAGE
        && match (&a.slice, &b.slice) {
            (Some(x), Some(y)) => Arc::ptr_eq(&x.section, &y.section) && y.index == x.index + 1,
            _ => false,
        }
}

/// Maps the runs of `ops` (two or more pages side by side showing slices
/// side by side, at most [`SHORT`] pages: a longer view would be noted in
/// [`Shown::long`], which lookups go through whole) each as one view, and
/// returns the ops left to do page by page: those in no run, and those of a
/// run that could not be done whole.
fn change_runs(physical: &mut Physical, ops: Vec<Op>) -> Vec<Op> {
    let mut ops: Vec<Option<Op>> = ops.into_iter().map(Some).collect();
    let mut left = Vec::with_capacity(ops.len());
    let mut i = 0;
    while i < ops.len() {
        let mut j = i + 1;
        while j < ops.len()
            && j - i < SHORT
            && ops[j - 1].as_ref().zip(ops[j].as_ref()).is_some_and(|(a, b)| continues(a, b))
        {
            j += 1;
        }
        let run: Vec<Op> = (i..j).filter_map(|k| ops[k].take()).collect();
        if run.len() >= 2 {
            let pages = run.len() as u64;
            match map_run(physical, run) {
                Ok(()) => {
                    RUNS[0].fetch_add(1, Ordering::Relaxed);
                    RUNS[1].fetch_add(pages, Ordering::Relaxed);
                }
                Err(run) => {
                    RUNS[2].fetch_add(1, Ordering::Relaxed);
                    left.extend(run);
                }
            }
        } else {
            left.extend(run);
        }
        i = j;
    }
    left
}

/// Maps `run` (see [`change_runs`]) as one view over `[base, end)`:
/// - what is there must be known: views and placeholders of ours
///   ([`Physical::holes`]) that lie inside it and fill it, or nothing of
///   ours at all (a placeholder of the title's, cut to the run as the page
///   by page way cuts each page);
/// - the views are unmapped, each leaving its placeholder; those are joined
///   into one (`MEM_COALESCE_PLACEHOLDERS`) and the view mapped over it.
///
/// `Err` gives the run back, to be done page by page; what was changed by
/// then is noted (views gone, placeholders as they are), as the page by page
/// way expects.
fn map_run(physical: &mut Physical, run: Vec<Op>) -> Result<(), Vec<Op>> {
    const MEM_COALESCE_PLACEHOLDERS: u32 = 1;
    let base = run[0].at;
    let len = run.len() * PAGE;
    let end = base + len;
    let Some(slice) = run[0].slice.clone() else {
        return Err(run);
    };
    // A view that begins before the run and reaches into it.
    if physical.views.range(..base).next_back().is_some_and(|(at, (size, _))| at + size > base) {
        return Err(run);
    }
    // The views and our placeholders that fill the run, if they do.
    let mut pieces: Vec<(usize, usize, bool)> = Vec::new();
    let mut p = base;
    while p < end {
        if let Some(size) = physical.views.get(&p).map(|v| v.0) {
            if p + size > end {
                return Err(run);
            }
            pieces.push((p, size, true));
            p += size;
        } else if let Some(&size) = physical.holes.get(&p)
            && p + size <= end
            && physical.views.range(p..p + size).next().is_none()
        {
            pieces.push((p, size, false));
            p += size;
        } else {
            break;
        }
    }
    let carve = p < end;
    if carve {
        // Not filled: only if nothing of ours is there at all.
        if !pieces.is_empty() || physical.views.range(base..end).next().is_some() || (base..end).step_by(PAGE).any(|a| physical.holes.contains_key(&a)) {
            return Err(run);
        }
    }
    for &(at, size, view) in &pieces {
        if !view {
            physical.holes.remove(&at);
            continue;
        }
        if let Some((size, shown)) = physical.views.remove(&at) {
            shown_mut().forget(at, size, &shown);
        }
        victory_gpu::title_memory_unmapping(at, size);
        // SAFETY: a view we mapped; it becomes a placeholder again.
        let gone = counted(Call::Unmap, || unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), MEMORY_MAPPED_VIEW_ADDRESS { Value: at as *mut c_void }, MEM_PRESERVE_PLACEHOLDER)
        });
        if gone == 0 {
            // As the page by page way leaves such a page: nothing noted.
            // The pieces before it are placeholders of ours again (views
            // unmapped, placeholders taken out of the notes); those after it
            // are as they were. The run is done page by page.
            for &(before, size, _) in pieces.iter().filter(|piece| piece.0 < at) {
                physical.holes.insert(before, size);
            }
            return Err(run);
        }
    }
    let joined = if carve {
        // Cut out of the placeholder it lies in (as `split` cuts a page).
        split(base, len);
        true
    } else if pieces.len() > 1 {
        // SAFETY: joins placeholders of ours side by side, exactly the run.
        counted(Call::Split, || unsafe { VirtualFree(base as *mut c_void, len, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS) }) != 0
    } else {
        true
    };
    if !joined {
        for &(at, size, _) in &pieces {
            physical.holes.insert(at, size);
        }
        return Err(run);
    }
    if !show(base, len, &slice, true) {
        if !carve {
            physical.holes.insert(base, len);
        }
        return Err(run);
    }
    // As in `map`.
    shown_mut().note(base, len, &slice);
    victory_gpu::title_memory_remapped(base, len);
    victory_gpu::title_memory_view(base, len, slice.section.handle as usize, (slice.index * PAGE) as u64);
    physical.views.insert(base, (len, slice));
    Ok(())
}

/// Does `ops`, each of another page, side by side: first what is noted of
/// the pages goes, then the system calls, then what is there now is noted.
/// With [`PHYSICAL`] and the change of mapping (`title_memory_remapping`)
/// held.
fn change(physical: &mut Physical, ops: Vec<Op>) -> bool {
    let ops = prepare(physical, ops);
    let done = pool::all(ops);
    tell(&done);
    note(physical, done)
}

/// Whether the copier makes the system calls of its groups with the page
/// lock let go (`VICTORY_ALIAS_OUTSIDE`, on; `0`: all under it, as before):
/// [`copy_outside`].
fn copy_outside_on() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| std::env::var_os("VICTORY_ALIAS_OUTSIDE").is_none_or(|v| v != "0"));
    *ON
}

/// [`change`] for the copier's group, the page lock let go for the system
/// calls of the pages one by one: the title's threads wait for the lock only
/// while what is noted changes, not behind the calls, each of which waits
/// for the process's address-space lock (in play-20261127-182610 the title's
/// lookups waited up to 425 ms at once behind a group of 64, and runs of
/// pages that could be mapped as one view were rare).
///
/// - Under both locks (`physical` and `changing`, the change of mapping): the
///   runs, and what is noted of the pages goes ([`prepare`]); the pages are
///   noted in flight ([`Physical::in_flight`]).
/// - The page lock let go, the change of mapping still held (nothing reads
///   title memory in place meanwhile): the system calls, then the GPU side
///   is told of the new views ([`tell`]).
/// - The change of mapping let go, the page lock taken again: the views are
///   noted ([`note`]), the pages are no longer in flight, and those waiting
///   for that are woken.
///
/// Meanwhile [`physical`] waits for the group; the lookups of
/// [`defer_aliases`] wait only if they ask about one of its pages. The page
/// lock is never taken while the change of mapping is held, which others
/// take in the other order.
fn copy_outside<Changing>(mut physical: MutexGuard<'static, Physical>, changing: Changing, ops: Vec<Op>) -> bool {
    let held = std::time::Instant::now();
    let ops = prepare(&mut physical, ops);
    if ops.is_empty() {
        IN_FLIGHT[3].fetch_add(timed_us(held), Ordering::Relaxed);
        return true;
    }
    physical.in_flight.extend(ops.iter().map(|op| op.at));
    drop(physical);
    IN_FLIGHT[3].fetch_add(timed_us(held), Ordering::Relaxed);
    IN_FLIGHT[2].fetch_add(1, Ordering::Relaxed);
    let done = pool::all(ops);
    tell(&done);
    drop(changing);
    let mut physical = physical_raw();
    let held = std::time::Instant::now();
    let ok = note(&mut physical, done);
    physical.in_flight.clear();
    drop(physical);
    IN_FLIGHT[3].fetch_add(timed_us(held), Ordering::Relaxed);
    SETTLED.notify_all();
    ok
}

/// [`change`]'s first part, under the page lock and the change of mapping:
/// the runs mapped as one view each ([`change_runs`]); for the other pages
/// what is noted of them goes and what must be cut is, and the ops left
/// for the system calls one by one are returned.
fn prepare(physical: &mut Physical, ops: Vec<Op>) -> Vec<Op> {
    // Pages the table of streamed pages shows: shown by it no longer (`soft`).
    for op in &ops {
        soft::take(physical, op.at, PAGE);
    }
    let mut ops = if map_runs() { change_runs(physical, ops) } else { ops };
    if map_same() {
        // A page that shows already, alone, the slice asked: left as it is.
        let before = ops.len();
        ops.retain(|op| {
            let Some(slice) = &op.slice else { return true };
            !physical
                .views
                .get(&op.at)
                .is_some_and(|(len, shown)| *len == PAGE && Arc::ptr_eq(&shown.section, &slice.section) && shown.index == slice.index)
        });
        SAME_MAPS.fetch_add((before - ops.len()) as u64, Ordering::Relaxed);
    }
    for op in &mut ops {
        let there = physical
            .views
            .range(..=op.at)
            .next_back()
            .filter(|(base, view)| op.at < **base + view.0)
            .map(|(base, view)| (*base, view.0));
        match there {
            Some((base, PAGE)) if base == op.at => {
                if let Some((size, slice)) = physical.views.remove(&op.at) {
                    shown_mut().forget(op.at, size, &slice);
                }
                victory_gpu::title_memory_unmapping(op.at, PAGE);
                physical.holes.remove(&op.at);
                (op.had, op.own) = (true, lean());
            }
            // Part of a larger view.
            Some(_) => {
                unmap(physical, op.at, PAGE);
            }
            None => {}
        }
        if op.had {
            continue;
        }
        op.own = physical.holes.remove(&op.at) == Some(PAGE) && lean();
        if op.slice.is_some() && !op.own {
            // Cut out of a larger placeholder here, not side by side: a
            // thread that maps a piece while others cut the same one can
            // fail.
            split(op.at, PAGE);
            op.own = true;
        }
    }
    ops
}

/// The pages mapped by `done` are told: where their pages are seen
/// ([`Shown`]), and the GPU side (as in `map`). Under the change of mapping.
fn tell(done: &[(Op, bool)]) {
    for (op, done) in done {
        if let (Some(slice), true) = (&op.slice, *done) {
            shown_mut().note(op.at, PAGE, slice);
            victory_gpu::title_memory_remapped(op.at, PAGE);
            victory_gpu::title_memory_view(op.at, PAGE, slice.section.handle as usize, (slice.index * PAGE) as u64);
        }
    }
}

/// What `done` left is noted: the views mapped, the placeholders left by the
/// unmappings. Whether every op was done.
fn note(physical: &mut Physical, done: Vec<(Op, bool)>) -> bool {
    let mut ok = true;
    for (op, done) in done {
        match op.slice {
            Some(slice) if done => {
                physical.views.insert(op.at, (PAGE, slice));
            }
            None if op.had && done => {
                physical.holes.insert(op.at, PAGE);
            }
            _ => ok &= done,
        }
    }
    ok
}

/// The threads that do the system calls of [`change`].
mod pool {
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Condvar, Mutex, OnceLock};

    use super::{Op, side_by_side};

    struct Batch {
        ops: Vec<(Op, AtomicBool)>,
        next: AtomicUsize,
        /// Ops not done yet.
        left: AtomicUsize,
        over: (Mutex<bool>, Condvar),
    }

    impl Batch {
        /// Does ops until none is left to begin.
        fn work(&self) {
            loop {
                let i = self.next.fetch_add(1, Ordering::Relaxed);
                let Some((op, done)) = self.ops.get(i) else {
                    return;
                };
                done.store(op.run(), Ordering::Release);
                if self.left.fetch_sub(1, Ordering::AcqRel) == 1 {
                    *self.over.0.lock().unwrap_or_else(|e| e.into_inner()) = true;
                    self.over.1.notify_all();
                }
            }
        }
    }

    struct Pool {
        batches: Mutex<VecDeque<Arc<Batch>>>,
        more: Condvar,
    }

    fn pool() -> &'static Pool {
        static POOL: OnceLock<Pool> = OnceLock::new();
        static STARTED: std::sync::Once = std::sync::Once::new();
        let pool = POOL.get_or_init(|| Pool { batches: Mutex::default(), more: Condvar::new() });
        STARTED.call_once(|| {
            let started = (1..super::asked_threads().unwrap_or(super::WIDE).max(side_by_side()))
                .filter(|i| std::thread::Builder::new().name(format!("mapping {i}")).spawn(|| serve(pool)).is_ok())
                .count();
            tracing::info!(started, "threads that map pages side by side (VICTORY_MAP_THREADS=1: none)");
        });
        pool
    }

    fn serve(pool: &Pool) {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
        };
        // SAFETY: a plain call on our own thread.
        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) };
        let mut batches = pool.batches.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            let Some(batch) = batches.front().cloned() else {
                batches = pool.more.wait(batches).unwrap_or_else(|e| e.into_inner());
                continue;
            };
            if batch.next.load(Ordering::Relaxed) >= batch.ops.len() {
                // All begun: nobody needs to see it any more.
                if batches.front().is_some_and(|b| Arc::ptr_eq(b, &batch)) {
                    batches.pop_front();
                }
                continue;
            }
            drop(batches);
            batch.work();
            batches = pool.batches.lock().unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Runs `ops`; each with whether the host did it.
    pub(super) fn all(ops: Vec<Op>) -> Vec<(Op, bool)> {
        // Waking the others takes longer than a few quick calls.
        if ops.len() < 3 {
            return ops
                .into_iter()
                .map(|op| {
                    let done = op.run();
                    (op, done)
                })
                .collect();
        }
        let n = ops.len();
        let batch = Arc::new(Batch {
            ops: ops.into_iter().map(|op| (op, AtomicBool::new(false))).collect(),
            next: AtomicUsize::new(0),
            left: AtomicUsize::new(n),
            over: Default::default(),
        });
        let pool = pool();
        pool.batches.lock().unwrap_or_else(|e| e.into_inner()).push_back(batch.clone());
        if n > side_by_side() {
            pool.more.notify_all();
        } else {
            (1..n).for_each(|_| pool.more.notify_one());
        }
        batch.work();
        let mut over = batch.over.0.lock().unwrap_or_else(|e| e.into_inner());
        while !*over {
            over = batch.over.1.wait(over).unwrap_or_else(|e| e.into_inner());
        }
        drop(over);
        // No worker changes it any more (one may still hold it for a moment).
        batch
            .ops
            .iter()
            .map(|(op, done)| {
                let op = Op { at: op.at, slice: op.slice.clone(), had: op.had, own: op.own };
                (op, done.load(Ordering::Acquire))
            })
            .collect()
    }
}

/// Maps `slice` and the slices after it over `[base, base + len)`, which
/// must lie in one placeholder.
fn map(physical: &mut Physical, base: usize, len: usize, slice: Slice) -> bool {
    let own = physical.holes.remove(&base) == Some(len) && lean();
    if !show(base, len, &slice, own) {
        return false;
    }
    // Noted before the GPU side is told: bytes DirectStorage put in earlier,
    // without notice at these addresses ([`pages_written`]), are there by
    // the time the copies of them go.
    shown_mut().note(base, len, &slice);
    // New contents, read-write: the GPU side's copies no longer guard it.
    victory_gpu::title_memory_remapped(base, len);
    // What the range shows now, for the GPU side's in-place census.
    victory_gpu::title_memory_view(base, len, slice.section.handle as usize, (slice.index * PAGE) as u64);
    physical.views.insert(base, (len, slice));
    true
}

/// Cuts `[base, base + len)` out of the placeholder it is in (which fails
/// harmlessly when the range is the whole placeholder).
fn split(base: usize, len: usize) {
    // One cut at a time: a fault on a page of the table of streamed pages
    // (`soft`) cuts its placeholder without the page lock. (No such fault
    // with the table off: cut as at 11:55.)
    static CUTS: Mutex<()> = Mutex::new(());
    let _one = (!legacy::on()).then(|| CUTS.lock().unwrap_or_else(|e| e.into_inner()));
    // SAFETY: acts only on a placeholder.
    counted(Call::Split, || unsafe {
        VirtualFree(
            base as *mut c_void,
            len,
            MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
        )
    });
}

/// The system calls of [`map`]; `own`: the placeholder at `base` is `len`
/// long already.
fn show(base: usize, len: usize, slice: &Slice, own: bool) -> bool {
    let map_view = || {
        // SAFETY: maps the section over a placeholder; acts only on one.
        counted(Call::Map, || unsafe {
            MapViewOfFile3(
                slice.section.handle,
                GetCurrentProcess(),
                base as *const c_void,
                (slice.index * PAGE) as u64,
                len,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            )
        })
    };
    let mut view = if own { map_view() } else { MEMORY_MAPPED_VIEW_ADDRESS { Value: std::ptr::null_mut() } };
    if view.Value as usize != base {
        split(base, len);
        view = map_view();
    }
    if view.Value as usize != base {
        tracing::warn!(
            address = format_args!("{base:#x}"),
            len,
            error = %std::io::Error::last_os_error(),
            "mapping physical pages failed (not a placeholder?)"
        );
        return false;
    }
    if !slice.section.commit_shown(slice.index, base, len) {
        // SAFETY: the view just mapped, back to a placeholder.
        unsafe { UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER) };
        return false;
    }
    true
}

/// Commits the section pages a view shows (once per page, whichever view).
fn commit(base: usize, len: usize) -> bool {
    if on_wine() {
        return true; // sections are committed whole there
    }
    // SAFETY: `[base, base + len)` is a view of a reserved section.
    if !unsafe { VirtualAlloc(base as *const c_void, len, MEM_COMMIT, PAGE_READWRITE) }.is_null() {
        return true;
    }
    commit_refused(len, "physical pages", std::io::Error::last_os_error());
    false
}

/// Reports memory the host would not give: at the Windows commit limit to
/// `crashes.log`, since the title usually faults soon after on the null it
/// gets; otherwise as a warning.
fn commit_refused(len: usize, what: &str, error: std::io::Error) {
    if error.raw_os_error() == Some(ERROR_COMMITMENT_LIMIT as i32) {
        let mut info = PERFORMANCE_INFORMATION {
            cb: size_of::<PERFORMANCE_INFORMATION>() as u32,
            ..Default::default()
        };
        // SAFETY: the buffer and size describe a writable PERFORMANCE_INFORMATION.
        let queried = unsafe { K32GetPerformanceInfo(&mut info, info.cb) } != 0;
        victory_loader::log_crash(&commit_limit_message(
            len,
            what,
            &error,
            queried.then_some(&info),
        ));
    } else {
        tracing::warn!(len, %error, "committing {what} failed");
    }
}

fn commit_limit_message(
    len: usize,
    what: &str,
    error: &std::io::Error,
    info: Option<&PERFORMANCE_INFORMATION>,
) -> String {
    let mut message = format!(
        "VIctory: Windows commit limit reached while committing {len} bytes of {what}: {error}.\n"
    );
    if let Some(info) = info {
        use std::fmt::Write;

        let committed = info.CommitTotal * info.PageSize / MIB;
        let limit = info.CommitLimit * info.PageSize / MIB;
        let _ = writeln!(
            message,
            "System commit: {committed} MiB of {limit} MiB in use."
        );
    }
    message.push_str(
        "Close other applications or increase the Windows paging file size, then retry.\n",
    );
    message
}

/// Returns `[base, base + len)` to placeholders; views reaching past it
/// are mapped again outside it.
fn unmap(physical: &mut Physical, base: usize, len: usize) {
    // No bytes: no view to return. The search below would still find the
    // view holding `base` and cut it in two there, and its range of views
    // starting inside would run backwards (which `BTreeMap` panics on).
    if len == 0 {
        return;
    }
    let end = base + len;
    // Views do not overlap: the one holding `base`, then those starting
    // inside (the GPU's page mappings make one view per page).
    let first = physical
        .views
        .range(..=base)
        .next_back()
        .filter(|(at, (size, _))| *at + size > base)
        .map(|(at, _)| *at);
    let hit: Vec<usize> = first
        .into_iter()
        .chain(physical.views.range(base + 1..end).map(|(at, _)| *at))
        .collect();
    for at in hit {
        let Some((size, slice)) = physical.views.remove(&at) else {
            continue;
        };
        shown_mut().forget(at, size, &slice);
        if at < base || at + size > end {
            // Parts of it stay, and are mapped again below.
            victory_gpu::title_memory_splitting(at, size);
        }
        victory_gpu::title_memory_unmapping(at, size);
        // SAFETY: a view we mapped; it becomes a placeholder again.
        let gone = counted(Call::Unmap, || unsafe {
            UnmapViewOfFile2(
                GetCurrentProcess(),
                MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: at as *mut c_void,
                },
                MEM_PRESERVE_PLACEHOLDER,
            )
        });
        if gone != 0 && at >= base && at + size <= end {
            physical.holes.insert(at, size);
        }
        if at < base {
            map(physical, at, base - at, slice.clone());
        }
        if at + size > end {
            let index = slice.index + (end - at) / PAGE;
            map(physical, end, at + size - end, Slice { index, ..slice });
        }
    }
}

/// The oldest layout we know; newer titles pass other flag values (Minecraft
/// 0x20000001) and read the same leading fields.
#[repr(C)]
#[derive(Debug, Default)]
pub struct WorkingSet {
    pub title_limit: usize,
    pub title_used: usize,
    pub tools_limit: usize,
    pub tools_used: usize,
    pub stack_used: u32,
    pub physical_pages: u32,
    pub gpu_optimal_limit: usize,
    pub gpu_optimal_used: usize,
    pub tools_gpu_optimal_limit: usize,
    pub tools_gpu_optimal_used: usize,
    pub kernel_pool_used: u32,
    pub kernel_pool_limit: u32,
}

/// The title's budget and our process's commit as what it uses. No tools
/// memory: a retail console.
// shortcut: all fields are filled whatever the flags ask for, and use is
// not split by bandwidth class (GPU-optimal use reads 0); track
// allocations per class if a title budgets from that field.
pub extern "system" fn XMemGetWorkingSetStatistics(_which: u32, out: *mut WorkingSet) -> BOOL {
    if out.is_null() {
        return 0;
    }
    let mut counters = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) };
    let (gpu_optimal, standard) = victory_gpu::console::current().title_memory();
    let stats = WorkingSet {
        title_limit: gpu_optimal + standard - TRANSFERRED.load(Ordering::Relaxed),
        title_used: counters.PagefileUsage,
        gpu_optimal_limit: gpu_optimal,
        ..Default::default()
    };
    // What the title is told, logged at the first asking and at every
    // 1,024th: "used" is all the process has committed, the layer's own
    // memory and the card's included (27 GB in run 60's gameplay against a
    // limit of 13.5 GB). A title that budgets its streaming from these two
    // figures believes it is far over its limit.
    // shortcut: the figure is not yet the title's own memory alone (its
    // heaps and the pages it mapped); count those if this line shows the
    // title asking.
    static ASKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let asked = ASKED.fetch_add(1, Ordering::Relaxed);
    if asked.is_multiple_of(1024) {
        tracing::info!(
            asked = asked + 1,
            which = _which,
            limit_mb = stats.title_limit >> 20,
            used_mb = stats.title_used >> 20,
            "the title asks how much memory it uses"
        );
    }
    // SAFETY: checked non-null; the title passes room for the structure.
    unsafe { out.write(stats) };
    1
}

/// Hands title memory (standard, in 2 MiB pages) to the system. The other
/// transfers involve tools memory, which a retail console has none of.
pub extern "system" fn XMemTransferMemory(kind: u32, size: usize) -> BOOL {
    const TITLE_TO_SYSTEM: u32 = 0;
    tracing::info!(kind, size, "XMemTransferMemory");
    if size == 0 {
        return 1;
    }
    let Some(size) = size.checked_next_multiple_of(2 * MIB) else {
        return 0;
    };
    let standard = victory_gpu::console::current().title_memory().1;
    let moved = kind == TITLE_TO_SYSTEM
        && TRANSFERRED
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |t| {
                t.checked_add(size).filter(|&t| t <= standard)
            })
            .is_ok();
    moved.into()
}

/// The title's own `VirtualFree`. What the GPU side noted of the memory goes
/// first: the address may be other memory's the moment it is free.
extern "system" fn title_virtual_free(address: *mut c_void, size: usize, kind: u32) -> BOOL {
    const MEM_COALESCE_PLACEHOLDERS: u32 = 1;
    // Not under a page-mapping copy still to be done ([`map_aliases_later`]).
    wait_aliases();
    // Splitting and joining placeholders changes nothing they show.
    if kind & (MEM_PRESERVE_PLACEHOLDER | MEM_COALESCE_PLACEHOLDERS) == 0 {
        // The table of streamed pages forgets it first (`soft`; nothing to
        // forget with the table off).
        if !legacy::on() {
            soft::freed(address as usize, size);
        }
        victory_gpu::title_memory_freed(address as usize, size);
    }
    // SAFETY: the title's own arguments.
    let ok = unsafe { VirtualFree(address, size, kind) };
    if ok != 0
        && kind & MEM_COALESCE_PLACEHOLDERS != 0
        && let Some((page_at, page_size)) = page_aligned_range(address as usize, size)
    {
        victory_gpu::title_memory_gpu_writable(page_at, page_size);
    }
    ok
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "xmem",
        dlls: &["xmem.dll", "kernel32.dll", "kernelbase.dll", "api-ms-win-core-memory-*"],
        exports: vec![
            crate::HleExport { name: "VirtualFree", address: title_virtual_free as *const () as usize },
            hle_export!(XMemAlloc),
            hle_export!(XMemFree),
            hle_export!(XMemAllocDefault),
            hle_export!(XMemFreeDefault),
            hle_export!(XMemIsToolsMemAvailable),
            hle_export!(XMemAllocatePhysicalPages),
            hle_export!(XMemFreePhysicalPages),
            hle_export!(XMemMapPhysicalPages),
            hle_export!(XMemMapPhysicalPagesScatter),
            hle_export!(XMemVirtualAlloc),
            hle_export!(XMemVirtualQuery),
            hle_export!(XMemGetWorkingSetStatistics),
            hle_export!(XMemTransferMemory),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn query(address: *const c_void) -> BasicInformation {
        // SAFETY: plain data; zero is a valid value.
        let mut info: BasicInformation = unsafe { std::mem::zeroed() };
        // SAFETY: a pseudo handle needs no closing.
        let process = unsafe { GetCurrentProcess() };
        assert_eq!(XMemVirtualQuery(process, address, &mut info), 1);
        info
    }

    #[test]
    fn alloc_honours_alignment_and_frees() {
        for (field, align) in [(0, 16), (4, 16), (0xc, 4096), (0x10, 64 * 1024)] {
            let attributes = field << ALIGNMENT_SHIFT | 1 << 29; // a graphics type
            let p = XMemAlloc(100, attributes);
            assert!(!p.is_null());
            assert_eq!(p as usize % align, 0, "field {field:#x}");
            // SAFETY: 100 bytes were allocated.
            unsafe { p.cast::<u8>().write_bytes(0xab, 100) };
            XMemFree(p, attributes);
        }
        let p = XMemAlloc(4096, ALLOC_32BIT);
        assert!(!p.is_null() && (p as usize) < 1 << 32);
        XMemFree(p, ALLOC_32BIT);
    }

    #[test]
    fn virtual_alloc_meets_console_constraints() {
        const GPU_READ_WRITE: u32 = 0x2000;
        let p = XMemVirtualAlloc(
            std::ptr::null_mut(),
            4 * MIB,
            PAGES_2M | MEM_RESERVE | MEM_COMMIT,
            GRAPHICS | 7 << 12, // 40-bit addresses
            PAGE_READWRITE | GPU_READ_WRITE,
        );
        assert!(!p.is_null());
        assert_eq!(p as usize % (2 * MIB), 0);
        assert!((p as usize) < 1 << 40);
        let info = query(p);
        assert_eq!(info.host.State, MEM_COMMIT);
        assert_eq!(info.host.Protect, PAGE_READWRITE);
        assert_eq!(info.flags & GRAPHICS, GRAPHICS);
        // Write-watched, for the GPU side's copies.
        let (mut found, mut count, mut granularity) = ([0usize; 4], 4, 0);
        // SAFETY: room for `count` addresses.
        let watched = unsafe {
            windows_sys::Win32::System::Memory::GetWriteWatch(
                0,
                p,
                4 * MIB,
                found.as_mut_ptr().cast(),
                &mut count,
                &mut granularity,
            )
        };
        assert_eq!(watched, 0);
        // SAFETY: our own reservation.
        assert_ne!(unsafe { VirtualFree(p, 0, MEM_RELEASE) }, 0);
        assert_eq!(query(p).flags, 0);
        // No address field: above the 32-bit range and below 2^40, where
        // the console keeps it.
        let p = XMemVirtualAlloc(
            std::ptr::null_mut(),
            16 << 30,
            MEM_RESERVE,
            GRAPHICS,
            PAGE_NOACCESS,
        );
        assert!(!p.is_null() && (p as usize) >= 1 << 32, "{p:p}");
        assert!((p as usize) + (16 << 30) <= 1 << 40, "{p:p}");
        // SAFETY: our own reservation.
        assert_ne!(unsafe { VirtualFree(p, 0, MEM_RELEASE) }, 0);
    }

    #[test]
    fn transfers_shrink_the_title_budget() {
        let mut before = WorkingSet::default();
        assert_eq!(XMemGetWorkingSetStatistics(0x2000_0001, &mut before), 1);
        assert!(before.title_used > 0);
        assert_eq!(XMemTransferMemory(0, 128 * MIB - 1), 1);
        assert_eq!(XMemTransferMemory(2, MIB), 0, "no tools memory");
        let standard = victory_gpu::console::current().title_memory().1;
        assert_eq!(XMemTransferMemory(0, standard), 0, "over budget");
        let mut after = WorkingSet::default();
        XMemGetWorkingSetStatistics(0x2000_0001, &mut after);
        assert_eq!(before.title_limit - after.title_limit, 128 * MIB);
    }

    #[test]
    fn statistics_have_the_console_layout() {
        assert_eq!(size_of::<WorkingSet>(), 0x50);
        assert_eq!(size_of::<BasicInformation>(), 0x40);
        assert_eq!(std::mem::offset_of!(WorkingSet, gpu_optimal_limit), 0x28);
    }

    #[test]
    fn commit_limit_report_includes_request_and_system_commit() {
        let error = std::io::Error::from_raw_os_error(ERROR_COMMITMENT_LIMIT as i32);
        let info = PERFORMANCE_INFORMATION {
            CommitTotal: 512,
            CommitLimit: 768,
            PageSize: 4096,
            ..Default::default()
        };
        let report = commit_limit_message(4 * MIB, "physical pages", &error, Some(&info));
        assert!(report.contains("4194304 bytes of physical pages"));
        assert!(report.contains("2 MiB of 3 MiB in use"));
        let fallback = commit_limit_message(4 * MIB, "virtual memory", &error, None);
        assert!(fallback.contains("4194304 bytes of virtual memory"));
        for report in [&report, &fallback] {
            assert!(report.contains("os error 1455"));
            assert!(report.contains("Windows paging file size"));
        }
        assert!(!fallback.contains("System commit:"));
    }

    #[test]
    fn the_32_bit_heap_gets_its_slices_in_address_order() {
        // As the title's heap: a 32-bit reservation of 64 KiB pages, all of
        // its pages from one call, mapped piece by piece in another order.
        // The title's own kind: reserve and 0x40000, no 64 KiB page bits.
        let base = XMemVirtualAlloc(std::ptr::null_mut(), 4 * PAGE, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, GRAPHICS | ADDRESS_32BIT, PAGE_NOACCESS);
        assert!(!base.is_null() && (base as usize) < 1 << 32);
        assert!(LOW_RESERVATIONS.lock().unwrap().iter().any(|r| r.0 == base as usize), "the reservation is known");
        let pages = allocate(4);
        let index = |number: usize| page_table().pages.get(&number).map(|s| s.index);
        let at = |page: usize| base.wrapping_byte_add(page * PAGE);
        // The last two pages' place first, from the array's start.
        arrange(at(2) as usize, &pages[..2]);
        assert_eq!(XMemMapPhysicalPages(at(2), 2, pages.as_ptr()), at(2));
        arrange(base as usize, &pages[2..]);
        assert_eq!(XMemMapPhysicalPages(base, 2, pages[2..].as_ptr()), base);
        assert_eq!([index(pages[0]), index(pages[1]), index(pages[2]), index(pages[3])], [Some(2), Some(3), Some(0), Some(1)]);
        // Mapped already: nothing moves any more.
        arrange(base as usize, &pages[..2]);
        assert_eq!(index(pages[0]), Some(2));
        // SAFETY: mapped read-write.
        unsafe { at(3).cast::<u32>().write(7) };
        assert_eq!(XMemMapPhysicalPages(base, 4, std::ptr::null()), base);
        assert_eq!(XMemFreePhysicalPages(4, pages.as_ptr()), 1);
    }

    #[test]
    fn physical_pages_map_alias_and_unmap() {
        let mut pages = [0usize; 3];
        let mut n = 3;
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        assert_eq!(n, 3);
        // Packed into 21 bits as `number >> 4`, as the title keeps them.
        for p in pages {
            assert_eq!((p >> 4 & 0x1f_ffff) << 4, p);
        }
        // Reservations of 64 KiB pages, as titles make them for mapping.
        let reserve = || {
            XMemVirtualAlloc(
                std::ptr::null_mut(),
                3 * PAGE,
                MEM_RESERVE | PAGES_64K,
                0,
                PAGE_READWRITE,
            )
        };
        let (a, b) = (reserve(), reserve());
        assert!(!a.is_null() && !b.is_null());
        let at = |p: *mut c_void, page: usize| p.wrapping_byte_add(page * PAGE);
        assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);

        // The same page at a second address shows the same bytes.
        assert_eq!(
            XMemMapPhysicalPages(at(b, 1), 1, pages[2..].as_ptr()),
            at(b, 1)
        );
        // SAFETY: both pages are mapped read-write.
        unsafe {
            at(a, 2).cast::<u8>().write(7);
            assert_eq!(at(b, 1).cast::<u8>().read(), 7);
            a.cast::<u8>().write(1);
        }
        // Writes into pages (DirectStorage's) show through their views.
        assert!(write_physical(&pages[2..], 1, &[9]));
        // SAFETY: mapped read-write.
        assert_eq!(unsafe { at(b, 1).cast::<u8>().add(1).read() }, 9);

        // Unmapping the middle page keeps its neighbours.
        assert_eq!(
            XMemMapPhysicalPages(at(a, 1), 1, std::ptr::null()),
            at(a, 1)
        );
        assert_eq!(query(at(a, 1)).host.State, MEM_RESERVE);
        assert_eq!(query(a).host.State, MEM_COMMIT);
        assert_eq!(query(at(a, 2)).host.State, MEM_COMMIT);
        // SAFETY: still mapped.
        assert_eq!(unsafe { at(a, 2).cast::<u8>().read() }, 7);

        // A scattered page lands in the hole.
        let addresses = [at(a, 1)];
        assert_eq!(
            XMemMapPhysicalPagesScatter(addresses.as_ptr(), 1, pages.as_ptr()),
            1
        );
        // SAFETY: page 0 is now mapped at both `a` and `a + PAGE`.
        assert_eq!(unsafe { at(a, 1).cast::<u8>().read() }, 1);
        // Page number 0 unmaps.
        assert_eq!(
            XMemMapPhysicalPagesScatter(addresses.as_ptr(), 1, [0usize].as_ptr()),
            1
        );
        soft::settled();
        assert_eq!(query(at(a, 1)).host.State, MEM_RESERVE);
        // The GPU's page-mapping copy: what `a + 2 pages` shows, at `b`.
        assert!(map_alias(b as u64, at(a, 2) as u64, PAGE as u64));
        // SAFETY: mapped read-write.
        assert_eq!(unsafe { b.cast::<u8>().read() }, 7);
        assert!(map_alias(b as u64, 0, PAGE as u64));
        assert_eq!(query(b).host.State, MEM_RESERVE);
        assert!(!map_alias(b as u64, at(a, 1) as u64, PAGE as u64));
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
        assert_eq!(XMemIsToolsMemAvailable(), 0);
    }

    /// A thread that reads a mapped page in place, as the GPU side reads a
    /// texture, never meets the moment in which the runtime has taken the
    /// page's view away to map it again: mapping the same pages at the same
    /// address unmaps the view and maps a new one, and without the lock the
    /// reader faults on a page "reserved, never committed" (the crashes of
    /// runs 71 and 74).
    #[test]
    fn a_read_in_place_never_meets_the_gap_of_a_remapping() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let mut pages = [0usize; 3];
        let mut n = 3;
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        let a = XMemVirtualAlloc(
            std::ptr::null_mut(),
            3 * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        assert!(!a.is_null());
        assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);
        // SAFETY: mapped read-write.
        unsafe { a.cast::<u8>().write(1) };
        let first = a as usize;
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let reader = {
            let stop = stop.clone();
            std::thread::spawn(move || {
                let mut reads = 0u64;
                // (Once at least: the mapping thread may be done before this
                // one's first turn.)
                while reads == 0 || !stop.load(Ordering::Relaxed) {
                    let _reading = victory_gpu::title_memory_reading();
                    // SAFETY: the page is mapped whenever no change of
                    // mapping is under way, and none is while `_reading`
                    // is held.
                    assert_eq!(unsafe { (first as *const u8).read_volatile() }, 1);
                    reads += 1;
                }
                reads
            })
        };
        for _ in 0..2000 {
            // The same pages at the same address: the view goes and comes
            // back, with the same bytes.
            assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);
        }
        stop.store(true, Ordering::Relaxed);
        assert!(reader.join().expect("the reader never faulted") > 0);
        assert_eq!(XMemMapPhysicalPages(a, 3, std::ptr::null()), a);
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    /// A title thread that reads and writes a page of a view while other
    /// pages of the view are unmapped and mapped again, as the console lets
    /// it: the page was never given up.
    #[test]
    fn a_title_thread_goes_on_using_the_rest_of_a_view() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let pages = allocate(4);
        for _ in 0..200 {
            // A new reservation each time: the pieces of a view cut up stay
            // cut up.
            let a = XMemVirtualAlloc(
                std::ptr::null_mut(),
                4 * PAGE,
                MEM_RESERVE | PAGES_64K,
                0,
                PAGE_READWRITE,
            );
            assert!(!a.is_null());
            assert_eq!(XMemMapPhysicalPages(a, 4, pages.as_ptr()), a);
            let (first, stop) = (a as usize, AtomicBool::new(false));
            // SAFETY: mapped read-write.
            unsafe { (first as *mut u64).write_volatile(0) };
            std::thread::scope(|s| {
                let title = s.spawn(|| {
                    let mut n = 0u64;
                    // SAFETY (the block): the first page is the title's all
                    // the time; a fault would end the process.
                    unsafe {
                        while !stop.load(Ordering::Relaxed) {
                            assert_eq!((first as *const u64).read_volatile(), n);
                            n += 1;
                            (first as *mut u64).write_volatile(n);
                        }
                    }
                    n
                });
                // SAFETY: as above.
                while !title.is_finished() && unsafe { (first as *const u64).read_volatile() } < 100 {}
                for page in [3, 2, 1] {
                    let at = a.wrapping_byte_add(page * PAGE);
                    assert_eq!(XMemMapPhysicalPages(at, 1, std::ptr::null()), at);
                    assert_eq!(XMemMapPhysicalPages(at, 1, pages[page..].as_ptr()), at);
                }
                stop.store(true, Ordering::Relaxed);
                assert!(title.join().expect("the title's thread never faulted") > 0);
            });
            assert_eq!(XMemMapPhysicalPages(a, 4, std::ptr::null()), a);
        }
        assert_eq!(XMemFreePhysicalPages(4, pages.as_ptr()), 1);
    }

    /// Page-mapping copies done beside the caller ([`defer_aliases`]) show
    /// the pages their sources showed when they were asked for, though the
    /// sources show others right after; they are done by [`wait_aliases`];
    /// a copy from an address another copy of the call maps is done in the
    /// call, as before.
    #[test]
    fn page_mapping_copies_done_later_show_what_was_asked() {
        let _alone = copier_tests();
        const N: usize = 16;
        let pages = allocate(2 * N);
        let a = XMemVirtualAlloc(std::ptr::null_mut(), 3 * N * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE) as usize;
        let at = |k: usize| (a + k * PAGE) as *mut c_void;
        let first = |k: usize| at(k).cast::<u64>();
        // The pool (0..N) shows pages 0..N, each marked.
        let to: Vec<*mut c_void> = (0..N).map(at).collect();
        assert_eq!(XMemMapPhysicalPagesScatter(to.as_ptr(), N, pages.as_ptr()), 1);
        for i in 0..N {
            // SAFETY: mapped read-write.
            unsafe { first(i).write(100 + i as u64) };
        }
        // Copied to N..2N later; the pool shows the other pages at once.
        assert!(defer_aliases(&[(at(N) as u64, a as u64, (N * PAGE) as u64)]));
        assert_eq!(XMemMapPhysicalPagesScatter(to.as_ptr(), N, pages[N..].as_ptr()), 1);
        for i in 0..N {
            // SAFETY: as above.
            unsafe { first(i).write(900 + i as u64) };
        }
        wait_aliases();
        assert!(aliases_done() >= aliases_asked());
        for i in 0..N {
            // SAFETY: mapped by the copy.
            assert_eq!(unsafe { first(N + i).read() }, 100 + i as u64, "the page its source showed when asked");
        }
        // A copy from what the same call maps: in the call.
        let half = (N / 2 * PAGE) as u64;
        let (to1, to2) = (at(2 * N) as u64, at(2 * N) as u64 + half);
        assert!(defer_aliases(&[(to1, a as u64, half), (to2, to1, half)]));
        for k in 0..N / 2 {
            // SAFETY: mapped by the copies.
            unsafe {
                assert_eq!(first(2 * N + k).read(), 900 + k as u64);
                assert_eq!(first(2 * N + N / 2 + k).read(), 900 + k as u64);
            }
        }
        // Unmapped, later too.
        assert!(defer_aliases(&[(at(N) as u64, 0, (2 * N * PAGE) as u64)]));
        wait_aliases();
        assert_eq!(XMemMapPhysicalPagesScatter(to.as_ptr(), N, std::ptr::null()), 1);
        assert_eq!(XMemFreePhysicalPages(2 * N, pages.as_ptr()), 1);
    }

    /// Page-mapping copies of runs of pages map each run as one view (cut out
    /// of the title's placeholder the first time, joined from the pieces of
    /// earlier views after), show what their sources showed, and leave pages
    /// changed one by one later right, the rest of the view included.
    #[test]
    fn copies_of_runs_of_pages_are_one_view_each() {
        let _alone = copier_tests();
        const N: usize = 12;
        let pages = allocate(2 * N);
        let a = XMemVirtualAlloc(std::ptr::null_mut(), 3 * N * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE) as usize;
        let at = |k: usize| (a + k * PAGE) as *mut c_void;
        let first = |k: usize| at(k).cast::<u64>();
        let views_in = |from: usize, to: usize| physical().views.range(a + from * PAGE..a + to * PAGE).count();
        // (With VICTORY_MAP_RUNS=0 a view per page: only what the pages show is
        // looked at.)
        let runs_on = map_runs();
        // The pool (0..2N) shows pages 0..2N, each marked.
        let to: Vec<*mut c_void> = (0..2 * N).map(at).collect();
        assert_eq!(XMemMapPhysicalPagesScatter(to.as_ptr(), 2 * N, pages.as_ptr()), 1);
        for i in 0..2 * N {
            // SAFETY: mapped read-write.
            unsafe { first(i).write(100 + i as u64) };
        }
        let runs = RUNS[0].load(Ordering::Relaxed);
        // Pool pages 0..N copied to 2N..3N: one view, cut out of the
        // reservation's placeholder.
        assert!(defer_aliases(&[(at(2 * N) as u64, a as u64, (N * PAGE) as u64)]));
        wait_aliases();
        assert!(!runs_on || views_in(2 * N, 3 * N) == 1);
        assert!(!runs_on || RUNS[0].load(Ordering::Relaxed) > runs);
        for i in 0..N {
            // SAFETY: mapped by the copy.
            assert_eq!(unsafe { first(2 * N + i).read() }, 100 + i as u64);
        }
        // Pages N..2N copied over the same addresses: the view goes, its
        // placeholder takes the new one (an unmapping and a mapping, maybe a
        // commit, where page by page took two calls a page or more).
        let calls = || CALLS.iter().map(|c| c.load(Ordering::Relaxed)).sum::<u64>();
        let before = calls();
        assert!(defer_aliases(&[(at(2 * N) as u64, at(N) as u64, (N * PAGE) as u64)]));
        wait_aliases();
        assert!(!runs_on || views_in(2 * N, 3 * N) == 1);
        // (Other tests map side by side: said, not checked.)
        println!("{} calls for {N} pages", calls() - before);
        for i in 0..N {
            // SAFETY: as above.
            assert_eq!(unsafe { first(2 * N + i).read() }, 100 + (N + i) as u64);
        }
        // One page in the middle from elsewhere: the view is cut around it.
        assert!(defer_aliases(&[(at(2 * N + 5) as u64, a as u64, PAGE as u64)]));
        wait_aliases();
        for i in 0..N {
            let want = if i == 5 { 100 } else { 100 + (N + i) as u64 };
            // SAFETY: as above.
            assert_eq!(unsafe { first(2 * N + i).read() }, want, "page {i}");
        }
        // Half the run again, over the cut pieces: joined into one view.
        assert!(defer_aliases(&[(at(2 * N) as u64, a as u64, (N / 2 * PAGE) as u64)]));
        wait_aliases();
        for i in 0..N / 2 {
            // SAFETY: as above.
            assert_eq!(unsafe { first(2 * N + i).read() }, 100 + i as u64);
        }
        assert!(!runs_on || physical().views.get(&(a + 2 * N * PAGE)).map(|v| v.0) == Some(N / 2 * PAGE));
        // A write through the copy shows at the source.
        // SAFETY: as above.
        unsafe {
            first(2 * N + 1).write(55);
            assert_eq!(first(1).read(), 55);
        }
        // All unmapped.
        assert!(defer_aliases(&[(at(2 * N) as u64, 0, (N * PAGE) as u64)]));
        wait_aliases();
        assert!((2 * N..3 * N).all(|k| query(at(k)).host.State == MEM_RESERVE));
        assert_eq!(views_in(2 * N, 3 * N), 0);
        assert_eq!(XMemMapPhysicalPagesScatter(to.as_ptr(), 2 * N, std::ptr::null()), 1);
        assert_eq!(XMemFreePhysicalPages(2 * N, pages.as_ptr()), 1);
    }

    /// While the copier makes its system calls with the page lock let go,
    /// the title's own maps and copies of other pages go on beside it, a copy
    /// from a page the copier is changing sees what the copier left, and
    /// every page ends up showing what was asked last.
    #[test]
    fn copies_and_maps_beside_a_group_in_flight_stay_in_order() {
        let _alone = copier_tests();
        const N: usize = 64;
        let pages = allocate(3 * N);
        let a = XMemVirtualAlloc(std::ptr::null_mut(), 5 * N * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE) as usize;
        let at = |k: usize| (a + k * PAGE) as *mut c_void;
        let first = |k: usize| at(k).cast::<u64>();
        // Pool 0..N shows pages 0..N; pool N..2N pages N..2N.
        let pool: Vec<*mut c_void> = (0..2 * N).map(at).collect();
        assert_eq!(XMemMapPhysicalPagesScatter(pool.as_ptr(), 2 * N, pages.as_ptr()), 1);
        for k in 0..2 * N {
            // SAFETY: mapped read-write.
            unsafe { first(k).write(1000 + k as u64) };
        }
        // 2N..3N shows pool 0..N to begin with: a copy from there finds
        // pages whichever copy into it is done by then.
        let middle: Vec<*mut c_void> = (2 * N..3 * N).map(at).collect();
        assert_eq!(XMemMapPhysicalPagesScatter(middle.as_ptr(), N, pages.as_ptr()), 1);
        let rounds = 20;
        std::thread::scope(|s| {
            // The title's own maps of the third pool, beside the copies.
            let other = s.spawn(|| {
                let to: Vec<*mut c_void> = (4 * N..5 * N).map(at).collect();
                for round in 0..rounds {
                    let from = if round % 2 == 0 { &pages[2 * N..3 * N] } else { &pages[..N] };
                    assert_eq!(XMemMapPhysicalPagesScatter(to.as_ptr(), N, from.as_ptr()), 1);
                }
            });
            for round in 0..rounds {
                // Copies into 2N..3N, alternately from both pools, and from
                // there (pages the copier may be changing) into 3N..4N.
                let from = if round % 2 == 0 { a } else { a + N * PAGE };
                assert!(defer_aliases(&[(at(2 * N) as u64, from as u64, (N * PAGE) as u64)]));
                assert!(defer_aliases(&[(at(3 * N) as u64, at(2 * N) as u64, (N * PAGE) as u64)]));
            }
            other.join().unwrap();
        });
        wait_aliases();
        assert!(physical().in_flight.is_empty());
        // The last round copied pool N..2N into 2N..3N, then 2N..3N on.
        for k in 0..N {
            // SAFETY: mapped by the copies.
            unsafe {
                assert_eq!(first(2 * N + k).read(), 1000 + (N + k) as u64, "copy {k}");
                // (Its source is looked up when it is asked for, maybe
                // before the copy before it is done: either pool's page.)
                let copied = first(3 * N + k).read();
                assert!(copied == 1000 + k as u64 || copied == 1000 + (N + k) as u64, "copy of the copy {k}: {copied}");
                // The last of the title's maps: pages 0..N.
                assert_eq!(first(4 * N + k).read(), 1000 + k as u64, "map {k}");
            }
        }
        assert!(defer_aliases(&[(at(2 * N) as u64, 0, (2 * N * PAGE) as u64)]));
        wait_aliases();
        assert_eq!(XMemMapPhysicalPagesScatter(pool.as_ptr(), 2 * N, std::ptr::null()), 1);
        let third: Vec<*mut c_void> = (4 * N..5 * N).map(at).collect();
        assert_eq!(XMemMapPhysicalPagesScatter(third.as_ptr(), N, std::ptr::null()), 1);
        assert_eq!(XMemFreePhysicalPages(3 * N, pages.as_ptr()), 1);
    }

    /// The copier folds into a copy those behind it that change its pages,
    /// never past a copy left in the queue that changes one of theirs; a
    /// copy a status entry waits for goes first unless an earlier copy
    /// changes one of its pages; a fold maps each page as the last copy asks.
    #[test]
    fn copies_are_picked_and_folded_in_page_order() {
        let _alone = copier_tests();
        let job = |number: u64, pages: &[usize]| Job { number, ops: pages.iter().map(|&p| Op::new(p * PAGE, None)).collect() };
        let numbers = |jobs: &[Job]| jobs.iter().map(|j| j.number).collect::<Vec<_>>();
        let base = 1_000_000u64;
        // A {1,2}, B {3}, C {2,4}, D {4,5}, E {3,5}: C and D fold into A; E
        // changes B's page 3 (left in the queue) and a folded page: it stops.
        let mut queue: std::collections::VecDeque<Job> =
            [job(base, &[1, 2]), job(base + 1, &[3]), job(base + 2, &[2, 4]), job(base + 3, &[4, 5]), job(base + 4, &[3, 5])].into();
        let picked = pick(&mut queue);
        if fold_on() {
            assert_eq!(numbers(&picked), [base, base + 2, base + 3]);
            assert_eq!(numbers(queue.make_contiguous()), [base + 1, base + 4]);
            let (done, ops) = folded(picked);
            assert_eq!(done, [base, base + 2, base + 3]);
            assert_eq!(ops.iter().map(|op| op.at / PAGE).collect::<Vec<_>>(), [1, 2, 4, 5]);
        }
        if precise() {
            // A status entry waits for G, whose page no earlier copy changes.
            let mut queue: std::collections::VecDeque<Job> = [job(base + 10, &[1]), job(base + 11, &[2]), job(base + 12, &[3])].into();
            order().needed.insert(base + 12);
            assert_eq!(numbers(&pick(&mut queue)), [base + 12]);
            assert_eq!(numbers(queue.make_contiguous()), [base + 10, base + 11]);
            // One whose page an earlier copy changes waits its turn.
            let mut queue: std::collections::VecDeque<Job> = [job(base + 20, &[7]), job(base + 21, &[7, 8])].into();
            order().needed.insert(base + 21);
            assert_eq!(picked_first(&mut queue), base + 20);
            order().needed.retain(|&n| n < base);
        }
    }

    /// A title map waits only for copies not done yet that change one of its
    /// pages, and goes on as soon as they are done.
    #[test]
    fn a_map_waits_only_for_copies_of_its_pages() {
        let _alone = copier_tests();
        // A copy not done yet of a page far from any real one.
        let page = 0x7ff0_0000_0000usize;
        order().targets.insert(page, 1);
        let started = std::time::Instant::now();
        wait_aliases_over(page + PAGE, 4 * PAGE);
        assert!(started.elapsed() < std::time::Duration::from_millis(500), "other pages go on at once");
        let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let waiter = {
            let done = done.clone();
            std::thread::spawn(move || {
                wait_aliases_over(page, PAGE);
                done.load(Ordering::Acquire)
            })
        };
        std::thread::sleep(std::time::Duration::from_millis(30));
        done.store(true, Ordering::Release);
        order().targets.remove(&page);
        ALIASES_MOVED.1.notify_all();
        assert!(waiter.join().unwrap(), "it waited until the copy was done");
    }

    fn picked_first(queue: &mut std::collections::VecDeque<Job>) -> u64 {
        pick(queue)[0].number
    }

    /// A status entry enqueued by a thread that asks copies waits for the
    /// copies it asked since its last entry, out of order if they are done
    /// so; one of a thread that never asked waits for every copy before it.
    #[test]
    fn a_status_entry_waits_for_the_copies_of_its_own_thread() {
        let _alone = copier_tests();
        let me = this_thread();
        // Copies far past any real one, as `defer_aliases` notes them.
        let (n1, n2) = (2_000_001u64, 2_000_002u64);
        {
            let mut order = order();
            order.pending.insert(n1, me + 1);
            order.pending.insert(n2, me);
            order.askers.insert(me);
            order.last_entry.insert(me, 2_000_000);
        }
        let need = needs_of(&mut order(), me, n2);
        // A second status with no copy asked in between waits for nothing
        // (the range would start after it ends: it panicked, and aborted the
        // process from a title thread).
        let again = needs_of(&mut order(), me, n2);
        if precise() {
            assert_eq!(again, Some(Vec::new()), "nothing new since the last status");
        }
        if precise() {
            assert_eq!(need, Some(vec![n2]), "only this thread's copy");
            assert!(!status_ready(n2, need.as_deref()));
            {
                let mut order = order();
                order.done_above.insert(n2);
                order.pending.remove(&n2);
            }
            assert!(status_ready(n2, need.as_deref()), "done out of order");
        }
        let mut order = order();
        order.pending.remove(&n1);
        order.done_above.retain(|&n| n < 2_000_000);
        order.last_entry.remove(&me);
        order.askers.remove(&me);
        drop(order);
        // A thread that never asked: every copy before it.
        let other = std::thread::spawn(status_needs).join().unwrap();
        assert_eq!(other, None);
    }

    /// Many pages in one call: mapped, moved over each other's addresses,
    /// given twice in one list, copied by the GPU's mappings and unmapped.
    #[test]
    fn a_scatter_of_many_pages_is_what_one_after_the_other_is() {
        const N: usize = 200;
        let pages = allocate(N);
        let a = XMemVirtualAlloc(std::ptr::null_mut(), 2 * N * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE) as usize;
        let at = |k: usize| (a + k * PAGE) as *mut c_void;
        let first = |k: usize| at(k).cast::<u64>();
        for round in 0..4_usize {
            // Every address shows another page each round.
            let to: Vec<*mut c_void> = (0..N).map(|i| at((i + 7 * round) % N)).collect();
            assert_eq!(XMemMapPhysicalPagesScatter(to.as_ptr(), N, pages.as_ptr()), 1);
            for i in 0..N {
                // SAFETY: mapped read-write.
                unsafe {
                    if round > 0 {
                        assert_eq!(first((i + 7 * round) % N).read(), (1000 * (round - 1) + i) as u64);
                    }
                    first((i + 7 * round) % N).write((1000 * round + i) as u64);
                }
            }
        }
        // The GPU's copies of the mappings, in ranges and one by one; a page
        // mapped from one the same call has mapped shows the same.
        let half = (N / 2 * PAGE) as u64;
        let (from, to) = (a as u64, at(N) as u64);
        assert!(map_aliases(&[(to, from, half), (to + half, to, half)]));
        for k in 0..N / 2 {
            // SAFETY: mapped read-write.
            unsafe {
                assert_eq!(first(N + k).read(), first(k).read());
                assert_eq!(first(N + N / 2 + k).read(), first(k).read());
                first(N + k).write(5);
                assert_eq!(first(k).read(), 5);
            }
        }
        // An address twice: the last one counts; page 0 unmaps.
        let to = [at(0), at(1), at(0), at(2), at(3), at(0)];
        let what = [pages[5], pages[6], 0, 0, pages[7], pages[8]];
        assert_eq!(XMemMapPhysicalPagesScatter(to.as_ptr(), 6, what.as_ptr()), 1);
        soft::settled();
        assert_eq!(query(at(2)).host.State, MEM_RESERVE);
        // SAFETY: mapped read-write; the same page at both.
        unsafe {
            first(0).write(77);
            assert_eq!(XMemMapPhysicalPagesScatter([at(2), at(4), at(6)].as_ptr(), 3, [pages[8]; 3].as_ptr()), 1);
            assert_eq!((first(2).read(), first(4).read(), first(6).read()), (77, 77, 77));
        }
        // A page the title does not own.
        assert_eq!(XMemMapPhysicalPagesScatter([at(0), at(1)].as_ptr(), 2, [pages[0], 1].as_ptr()), 0);
        // All gone, also parts of a larger view.
        assert_eq!(XMemMapPhysicalPages(at(0), 4, std::ptr::null()), at(0));
        // SAFETY: placeholders of ours, nothing mapped in them.
        unsafe { VirtualFree(at(0), 4 * PAGE, MEM_RELEASE | 1 /* MEM_COALESCE_PLACEHOLDERS */) };
        assert_eq!(XMemMapPhysicalPages(at(0), 4, pages.as_ptr()), at(0));
        assert!(map_aliases(&[(a as u64, 0, (2 * N * PAGE) as u64)]));
        assert!((0..2 * N).all(|k| query(at(k)).host.State == MEM_RESERVE));
        assert!(physical().views.range(a..a + 2 * N * PAGE).next().is_none());
        assert_eq!(XMemFreePhysicalPages(N, pages.as_ptr()), 1);
    }

    /// Pages keep what they hold however often they are mapped, moved and
    /// unmapped without a commit or a split of their own.
    #[test]
    fn pages_mapped_again_hold_what_they_held() {
        let pages = allocate(3);
        let a = XMemVirtualAlloc(std::ptr::null_mut(), 8 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        assert!(!a.is_null());
        let at = |k: usize| a.wrapping_byte_add(k * PAGE);
        for round in 0..6_usize {
            for (k, page) in pages.iter().enumerate() {
                let to = at((round + 2 * k) % 8);
                assert_eq!(XMemMapPhysicalPages(to, 1, page), to);
                let first = to.cast::<u64>();
                // SAFETY: mapped read-write; the far end of the page too.
                unsafe {
                    if round > 0 {
                        assert_eq!(first.read(), (round * 16 + k - 16) as u64);
                        assert_eq!(first.add(PAGE / 8 - 1).read(), k as u64);
                    }
                    first.write((round * 16 + k) as u64);
                    first.add(PAGE / 8 - 1).write(k as u64);
                }
            }
            for k in 0..pages.len() {
                let to = at((round + 2 * k) % 8);
                assert_eq!(XMemMapPhysicalPages(to, 1, std::ptr::null()), to);
                assert_eq!(query(to).host.State, MEM_RESERVE);
            }
            // The title joins what it unmapped: the next view splits it anew.
            if round == 3 {
                // SAFETY: placeholders of ours, nothing mapped in them.
                unsafe {
                    VirtualFree(a, 8 * PAGE, MEM_RELEASE | 1 /* MEM_COALESCE_PLACEHOLDERS */)
                };
            }
        }
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    #[test]
    fn mapping_no_pages_changes_nothing() {
        let pages = allocate(2);
        let a = XMemVirtualAlloc(
            std::ptr::null_mut(),
            2 * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        assert!(!a.is_null());
        assert_eq!(XMemMapPhysicalPages(a, 2, pages.as_ptr()), a);
        // SAFETY: both pages are mapped read-write.
        unsafe { a.cast::<u8>().write(5) };
        let second = a.wrapping_byte_add(PAGE);

        // A count of 0 at the start of a view, inside it and past it: with
        // pages, without (an unmap), and as the GPU's page-mapping copy.
        for at in [a, second, a.wrapping_byte_add(2 * PAGE)] {
            assert_eq!(XMemMapPhysicalPages(at, 0, pages.as_ptr()), at);
            assert_eq!(XMemMapPhysicalPages(at, 0, std::ptr::null()), at);
            assert!(map_alias(at as u64, a as u64, 0));
            assert!(map_alias(at as u64, 0, 0));
        }

        // The view is still the one view it was.
        let view = physical().views.get(&(a as usize)).map(|v| v.0);
        assert_eq!(view, Some(2 * PAGE));
        assert_eq!(query(a).host.State, MEM_COMMIT);
        assert_eq!(query(second).host.State, MEM_COMMIT);
        // SAFETY: still mapped.
        assert_eq!(unsafe { a.cast::<u8>().read() }, 5);

        // A count of 1 still unmaps that page alone.
        assert_eq!(XMemMapPhysicalPages(second, 1, std::ptr::null()), second);
        assert_eq!(query(second).host.State, MEM_RESERVE);
        assert_eq!(query(a).host.State, MEM_COMMIT);
        assert_eq!(XMemMapPhysicalPages(a, 1, std::ptr::null()), a);
        assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
    }

    /// What a title that maps and unmaps pages all the time costs the
    /// workers that write others: 24 threads look pages up, fill one and
    /// tell of it, as a request does, while one maps.
    /// `cargo test --release -p victory-hle --lib map_bench -- --ignored --nocapture`
    #[test]
    #[ignore = "a benchmark"]
    fn map_bench() {
        use std::sync::atomic::AtomicU64;
        use std::time::{Duration, Instant};
        let pages = allocate(1024);
        let a = XMemVirtualAlloc(std::ptr::null_mut(), 1024 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE) as usize;
        for mapping in [false, true] {
            let (done, waited, worst, maps) =
                (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0));
            let until = Instant::now() + Duration::from_secs(3);
            std::thread::scope(|s| {
                if mapping {
                    s.spawn(|| {
                        let at: Vec<*mut c_void> = (0..256).map(|i| (a + i * PAGE) as *mut c_void).collect();
                        while Instant::now() < until {
                            assert_eq!(XMemMapPhysicalPagesScatter(at.as_ptr(), 256, pages.as_ptr()), 1);
                            assert_eq!(XMemMapPhysicalPagesScatter(at.as_ptr(), 256, std::ptr::null()), 1);
                            maps.fetch_add(512, Ordering::Relaxed);
                        }
                    });
                }
                for t in 0..24 {
                    let (pages, done, waited, worst) = (&pages, &done, &waited, &worst);
                    s.spawn(move || {
                        let mut i = 256 + t * 16;
                        while Instant::now() < until {
                            let page = &pages[i..=i];
                            i = if i == 256 + t * 16 + 15 { 256 + t * 16 } else { i + 1 };
                            let began = Instant::now();
                            assert!(pages_known(page, 0, PAGE));
                            let mut window = page_window(page, 0, PAGE).unwrap();
                            let looked = began.elapsed();
                            window.bytes().fill(t as u8);
                            let began = Instant::now();
                            pages_written(page, 0, PAGE);
                            let took = (looked + began.elapsed()).as_nanos() as u64;
                            waited.fetch_add(took, Ordering::Relaxed);
                            worst.fetch_max(took, Ordering::Relaxed);
                            done.fetch_add(1, Ordering::Relaxed);
                        }
                    });
                }
            });
            let n = done.load(Ordering::Relaxed).max(1);
            println!(
                "mapping {mapping}: {:.0} requests/s, {:.1} us of each on lookups and notices (worst {:.1} ms); {:.0} maps/s",
                n as f64 / 3.0,
                waited.load(Ordering::Relaxed) as f64 / n as f64 / 1e3,
                worst.load(Ordering::Relaxed) as f64 / 1e6,
                maps.load(Ordering::Relaxed) as f64 / 3.0
            );
        }
        assert_eq!(XMemFreePhysicalPages(1024, pages.as_ptr()), 1);
    }

    /// The tests that count on the copier's queue (all it was asked done
    /// by `wait_aliases`) run one at a time.
    fn copier_tests() -> std::sync::MutexGuard<'static, ()> {
        static ALONE: Mutex<()> = Mutex::new(());
        ALONE.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// `n` pages of one new allocation.
    fn allocate(n: usize) -> Vec<usize> {
        let (mut pages, mut given) = (vec![0; n], n);
        assert_eq!(
            XMemAllocatePhysicalPages(0, &mut given, pages.as_mut_ptr()),
            1
        );
        assert_eq!(given, n);
        pages
    }

    #[test]
    fn a_large_allocation_is_cut_into_sections_and_a_small_one_is_not() {
        assert_eq!(section_lengths(5, false, 2), vec![2, 2, 1]);
        assert_eq!(section_lengths(4, false, 2), vec![2, 2]);
        assert_eq!(section_lengths(2, false, 2), vec![2]);
        assert_eq!(section_lengths(1, false, 2), vec![1]);
        // One heap, or asked to stay whole.
        assert_eq!(section_lengths(5, true, 2), vec![5]);
        assert_eq!(section_lengths(5, false, 0), vec![5]);
        // The 32-bit heap's 185 MB stay in one section.
        let pages = allocate(185 * MIB / PAGE);
        let sections: std::collections::HashSet<usize> =
            pages.iter().map(|p| Arc::as_ptr(&page_table().pages[p].section) as usize).collect();
        assert_eq!(sections.len(), 1);
        assert_eq!(XMemFreePhysicalPages(pages.len(), pages.as_ptr()), 1);
    }

    /// The host walks all views of a section under its lock, so no section of
    /// a large pool may have them all. What the title sees stays the same.
    #[test]
    fn pages_of_a_large_pool_lie_in_many_sections_and_map_across_them() {
        let _alone = copier_tests();
        let most = section_pages_most();
        let n = ONE_SECTION + most + 3;
        let pages = allocate(n);
        assert!(pages.windows(2).all(|w| w[1] == w[0] + FRAMES), "numbers follow on as before");
        let mut held: HashMap<usize, usize> = HashMap::new();
        for page in &pages {
            let slice = page_table().pages.get(page).cloned().expect("known page");
            assert!(slice.index < slice.section.pages);
            *held.entry(Arc::as_ptr(&slice.section) as usize).or_default() += 1;
        }
        assert!(held.values().all(|&pages| pages <= most), "{:?}", held.values().max());
        assert_eq!(held.values().sum::<usize>(), n);

        // Four pages, two on each side of a cut, at two places.
        let across = &pages[most - 2..most + 2];
        let reserve =
            || XMemVirtualAlloc(std::ptr::null_mut(), 4 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        let (a, b) = (reserve(), reserve());
        assert!(!a.is_null() && !b.is_null());
        assert_eq!(XMemMapPhysicalPages(a, 4, across.as_ptr()), a);
        assert!(map_aliases(&[(b as u64, a as u64, 4 * PAGE as u64)]));
        for (k, &page) in across.iter().enumerate() {
            let value = 0x100 + k as u64;
            // SAFETY: mapped read-write at both.
            unsafe {
                a.wrapping_byte_add(k * PAGE).cast::<u64>().write(value);
                assert_eq!(b.wrapping_byte_add(k * PAGE).cast::<u64>().read(), value);
            }
            assert_eq!(page_bytes(page)[..8], value.to_le_bytes());
        }
        assert_eq!(
            runs(across, 0, 4 * PAGE).map(|r| r.iter().map(|&(_, n)| n).collect::<Vec<_>>()),
            Some(vec![2, 2])
        );
        for at in [a, b] {
            assert_eq!(XMemMapPhysicalPages(at, 4, std::ptr::null()), at);
        }
        assert_eq!(XMemFreePhysicalPages(n, pages.as_ptr()), 1);
        assert!(!page_table().pages.contains_key(&pages[0]) && !page_table().pages.contains_key(&pages[n - 1]));
    }

    /// The bytes of one page, through a view of our own.
    fn page_bytes(page: usize) -> Vec<u8> {
        let slice = page_table().pages.get(&page).cloned().expect("known page");
        View::map(&slice, 1).expect("mapped").bytes().to_vec()
    }

    #[test]
    fn runs_group_consecutive_pages_of_one_allocation() {
        let (a, b) = (allocate(3), allocate(1));
        let lengths = |pages: &[usize], offset, len| {
            runs(pages, offset, len).map(|r| r.iter().map(|&(_, n)| n).collect::<Vec<_>>())
        };
        assert_eq!(lengths(&a, 0, 3 * PAGE), Some(vec![3]));
        // Only the pages the bytes reach.
        assert_eq!(lengths(&a, PAGE + 5, 10), Some(vec![1]));
        assert_eq!(lengths(&a, PAGE - 1, 2), Some(vec![2]));
        assert_eq!(lengths(&a, 0, 0), Some(vec![]));
        // Out of order, or across allocations: one run each.
        assert_eq!(
            lengths(&[a[0], a[2], a[1]], 0, 3 * PAGE),
            Some(vec![1, 1, 1])
        );
        assert_eq!(lengths(&[a[1], a[2], b[0]], 0, 3 * PAGE), Some(vec![2, 1]));
        // A slice that follows on in another section starts a run.
        assert_eq!(lengths(&[b[0], a[1]], 0, 2 * PAGE), Some(vec![1, 1]));
        // Too few pages for the bytes, or an unknown one.
        assert_eq!(lengths(&a, 0, 3 * PAGE + 1), None);
        assert_eq!(lengths(&[a[0], 0x10], 0, 2 * PAGE), None);
        assert_eq!(lengths(&a, usize::MAX, 2), None);
        assert_eq!(XMemFreePhysicalPages(3, a.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }

    #[test]
    fn writes_cross_runs_and_allocations() {
        let (a, b) = (allocate(2), allocate(1));
        let pages = [a[0], a[1], b[0]];
        let data: Vec<u8> = (0..2 * PAGE + 64).map(|i| (i * 7 % 251) as u8).collect();
        let offset = PAGE - 32;
        // Past the third page: the second run is too short.
        assert!(!write_physical(&pages, offset, &data));
        assert!(write_physical(&pages, offset, &data[..2 * PAGE]));
        let seen: Vec<u8> = pages.iter().flat_map(|&p| page_bytes(p)).collect();
        assert!(seen[..offset].iter().all(|&b| b == 0), "before the offset");
        assert_eq!(seen[offset..offset + 2 * PAGE], data[..2 * PAGE]);
        assert!(seen[offset + 2 * PAGE..].iter().all(|&b| b == 0), "after");
        assert!(
            !write_physical(&[a[0], 0x10], 0, &data[..PAGE + 1]),
            "unknown page"
        );
        assert_eq!(XMemFreePhysicalPages(2, a.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }

    /// Pages say where the title has them mapped, byte for byte (after
    /// fork PR #571's test; its runs are whole pages).
    #[test]
    fn pages_say_where_they_are_mapped() {
        let pages = allocate(3);
        let reserve = |n: usize| {
            let at = XMemVirtualAlloc(std::ptr::null_mut(), n * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
            assert!(!at.is_null());
            at
        };
        // `b` keeps a page unmapped at either end, so that no run at `b`
        // ever touches one at `a`, wherever the host puts the two.
        let (a, b) = (reserve(3), reserve(4));
        assert!(shown_at(&pages, 0, 3 * PAGE).is_empty(), "mapped nowhere");
        // All three at `a`; the last two at `b`, from its second page on.
        assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);
        let second = b.wrapping_byte_add(PAGE);
        assert_eq!(XMemMapPhysicalPages(second, 2, pages[1..].as_ptr()), second);
        let (a, second) = (a as usize, second as usize);
        let sorted = |mut runs: Vec<(usize, usize)>| {
            runs.sort_unstable();
            runs
        };
        assert_eq!(shown_at(&pages, 0, PAGE), vec![(a, PAGE)]);
        // A request for part of a page names those bytes alone.
        assert_eq!(shown_at(&pages, 0x4000, 0x3000), vec![(a + 0x4000, 0x3000)]);
        // Across two pages, shown at two addresses each: one run at each.
        assert_eq!(
            shown_at(&pages, PAGE + 1, PAGE),
            sorted(vec![(a + PAGE + 1, PAGE), (second + 1, PAGE)])
        );
        // A page unmapped in the middle of a view: the rest still shows.
        let middle = (a + PAGE) as *mut c_void;
        assert_eq!(XMemMapPhysicalPages(middle, 1, std::ptr::null()), middle);
        assert_eq!(
            shown_at(&pages, 0, 3 * PAGE),
            sorted(vec![(a, PAGE), (a + 2 * PAGE, PAGE), (second, 2 * PAGE)])
        );
        // Too few pages for the bytes: nothing (the write fails too).
        assert!(shown_at(&pages, 0, 3 * PAGE + 1).is_empty());
        for (at, n) in [(a, 3), (second, 2)] {
            let at = at as *mut c_void;
            assert_eq!(XMemMapPhysicalPages(at, n, std::ptr::null()), at);
        }
        assert!(shown_at(&pages, 0, 3 * PAGE).is_empty());
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    #[test]
    fn mapping_is_busy_from_a_quarter_of_the_time_to_a_twentieth() {
        let ms = std::time::Duration::from_millis;
        assert!(!busy_after(false, ms(60), ms(250)) && busy_after(false, ms(70), ms(250)));
        assert!(busy_after(true, ms(15), ms(250)) && !busy_after(true, ms(12), ms(250)));
        // A window without a call, then one short one.
        assert!(!busy_after(true, ms(5), ms(4000)));
    }

    #[test]
    fn page_windows_cover_one_run_in_place() {
        let (a, b) = (allocate(3), allocate(1));
        let mut window = page_window(&a, PAGE + 3, PAGE).expect("one run");
        assert_eq!(window.bytes().len(), PAGE);
        window.bytes().fill(0x5a);
        drop(window);
        let (second, third) = (page_bytes(a[1]), page_bytes(a[2]));
        assert!(second[..3].iter().all(|&b| b == 0));
        assert!(second[3..].iter().all(|&b| b == 0x5a));
        assert!(third[..3].iter().all(|&b| b == 0x5a));
        assert!(third[3..].iter().all(|&b| b == 0));
        // Several runs, or an unknown page: no window.
        assert!(page_window(&[a[0], b[0]], 0, PAGE + 1).is_none());
        assert!(page_window(&[a[1], a[0]], 0, PAGE + 1).is_none());
        assert!(page_window(&[0x10], 0, 1).is_none());
        // One page of several is still one run.
        assert!(page_window(&[a[0], b[0]], 0, PAGE).is_some());
        assert_eq!(XMemFreePhysicalPages(3, a.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }

    #[test]
    fn watched_default_blocks_alloc_below_40bit_and_free() {
        let at = alloc_watched(2 * PAGE, PAGE);
        assert!(!at.is_null());
        assert_eq!(at as usize % PAGE, 0);
        assert!((at as usize) < (1usize << 40));
        // SAFETY: `alloc_watched` committed `2 * PAGE` readable/writable bytes.
        unsafe {
            std::ptr::write_bytes(at.cast::<u8>(), 0xAB, 2 * PAGE);
            assert_eq!(*at.cast::<u8>(), 0xAB);
        }
        assert!(free_watched(at));
        assert!(!free_watched(at));
        // Unaligned addresses bypass the lock and return false.
        assert!(!free_watched((at as usize + 16) as *mut c_void));
    }
}
