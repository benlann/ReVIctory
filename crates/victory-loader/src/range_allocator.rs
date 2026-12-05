//! The title's 16-bit-indexed range allocator: the lock-gap TOCTOU at
//! `+0xbc0380` and `is_free_node`'s acceptance of the `-1` sentinel at
//! `+0xad52d0`, two load-time patches for the long-session hang and the
//! `0xc0000005` crash they end in (`game_scarlett_master.exe` 1.0.2.1, image
//! offsets; another build's bytes are left alone).
//!
//! - `+0xbc0380` checks a slot's A/B sizes **without** the allocator's
//!   recursive `sysCriticalSectionToken` (`+0x76b8e70`, entered by `+0x4b40`
//!   and left by `+0x4d9dab0`), then calls `slot_free_a`/`slot_alloc_a`
//!   (`+0xbc04d0`/`+0xbc0530`) and `slot_free_b`/`slot_alloc_b`
//!   (`+0xbc05b0`/`+0xbc0670`), each of which locks and unlocks around itself,
//!   and tail-calls `+0xbc0750` (which also reads the slot before locking).
//!   Two workers racing on the same slot can both fail the size check and
//!   overwrite a live node in place, breaking the doubly-linked lists into a
//!   cycle (the hang the title's own watchdog ends at `+0x2215c35`) or a
//!   dangling `-1` link (`0xc0000005` at `+0xad533c`/`+0x2626911`). The patch
//!   makes the function's first 15 bytes jump to code of ours that holds
//!   `+0x76b8e70` across the whole body, prologue included.
//! - `+0xad52d0` (`is_free_node`) checks `cx >= [+0x908f02e]`, `cx !=
//!   [+0x908f030]` and `cx != [+0x908f032]`, so `0xffff` (`-1`) passes as a
//!   free node. Changing the `je` (`0x74`) at `+0xad52e2` to `jbe` (`0x76`)
//!   makes any index `>= [+0x908f030]`, `0xffff` included, not free.
//!
//! Opt-in: `VICTORY_RANGE_ALLOCATOR_FIX=1` (unset or `0`: both places are left
//! alone). The source of this patch played 40 minutes and finished two
//! missions without a hang or crash, but our own long session (streaming
//! churn, missions, a map/drive for 30-60 minutes) has not been run, so it is
//! not on by default: turn it on, watch the two log lines below and the
//! title's watchdog, then decide.
//!
//! Ported from VIctory-xmem PR #466 (`a8df01c`, merged 2026-12-04) by
//! vMohammad24, which fixes xmem issues #436/#142; the offsets and the two
//! patch sites are theirs, re-expressed with this tree's loader helpers. It is
//! unrelated to the host-side title-memory mapping locks: the lock here is
//! the title's own, inside its allocator.

use crate::resolution::Site;

pub use crate::frame_rate::Patched;

/// The retail title build these offsets belong to (first 16 hex digits).
const SUPPORTED_BUILD: &str = "b99f876b74d4a77f";

/// `sub_140BC0380`: the slot ensure/resize entry point, whose 15-byte prologue
/// has no RIP-relative instruction, so it can be moved whole.
pub const SLOT_ENSURE: usize = 0xbc_0380;

/// The function's first 15 bytes: `push rsi ; push rdi ; push rbp ; push rbx
/// ; sub rsp, 0x28 ; mov ebp, dword ptr [r8+4] ; mov rdi, r8`.
pub const SLOT_ENSURE_PROLOGUE: [u8; 15] = [
    0x56, // push rsi
    0x57, // push rdi
    0x55, // push rbp
    0x53, // push rbx
    0x48, 0x83, 0xec, 0x28, // sub rsp, 0x28
    0x41, 0x8b, 0x68, 0x04, // mov ebp, dword ptr [r8+4]
    0x4c, 0x89, 0xc7, // mov rdi, r8
];

/// The recursive `sysCriticalSectionToken` object guarding the range allocator.
pub const LOCK_OBJ: usize = 0x76b_8e70;
/// Takes [`LOCK_OBJ`] (`+0x4b40`, `vic_CriticalSectionLock`).
pub const LOCK_FN: usize = 0x4b40;
/// Leaves it (`+0x4d9dab0`).
pub const UNLOCK_FN: usize = 0x4d9_dab0;

/// `cmp word ptr [rip+0x85b9d4e], cx ; je +0xa` inside `is_free_node`
/// (`+0xad52d0`).
pub const IS_FREE_NODE: Site = Site {
    at: 0xad_52db,
    what: "range allocator is_free_node sentinel check",
    bytes: &[0x66, 0x39, 0x0d, 0x4e, 0x9d, 0x5b, 0x08, 0x74, 0x0a],
};

/// The same, `jbe` (`0x76`) in place of `je` (`0x74`): any index at or above
/// the count is not free, `0xffff` (`-1`) included.
pub const IS_FREE_NODE_FIXED: [u8; 9] =
    [0x66, 0x39, 0x0d, 0x4e, 0x9d, 0x5b, 0x08, 0x76, 0x0a];

/// Whether `VICTORY_RANGE_ALLOCATOR_FIX` asks for the patches (`1`; unset or
/// `0` leaves the allocator alone). Takes the value so a test can say it.
pub(crate) fn requested(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|value| value != "0")
}

/// Whether this run asks for the patches.
pub fn asked() -> bool {
    requested(std::env::var_os("VICTORY_RANGE_ALLOCATOR_FIX").as_deref())
}

/// `jmp qword ptr [rip+0]` followed by `to`: 14 bytes, no register touched, so
/// any instruction boundary can take it.
fn jump_bytes(to: usize) -> [u8; 14] {
    let mut jump = [0xff, 0x25, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    jump[6..].copy_from_slice(&(to as u64).to_le_bytes());
    jump
}

/// The 15 bytes put over [`SLOT_ENSURE`]: the jump to `to`, then NOPs.
fn entry_code(to: usize) -> [u8; SLOT_ENSURE_PROLOGUE.len()] {
    let mut code = [0x90; SLOT_ENSURE_PROLOGUE.len()];
    code[..14].copy_from_slice(&jump_bytes(to));
    code
}

/// The trampoline: the displaced prologue, then a jump back behind it (`back`
/// is the first byte of the function's body).
fn trampoline(back: usize) -> Vec<u8> {
    let mut code = SLOT_ENSURE_PROLOGUE.to_vec();
    code.extend_from_slice(&jump_bytes(back));
    code
}

#[cfg(windows)]
type SlotEnsureFn = unsafe extern "system" fn(usize, u32, usize) -> usize;
#[cfg(windows)]
type LockFn = unsafe extern "system" fn(usize);

#[cfg(windows)]
static TRAMPOLINE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(windows)]
static LOCK_FN_AT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(windows)]
static UNLOCK_FN_AT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(windows)]
static LOCK_OBJ_AT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// What the patched entry runs: holds the allocator's recursive lock across
/// the whole body of the slot-ensure function the trampoline displaced, then
/// lets go and hands its return value back.
#[cfg(windows)]
unsafe extern "system" fn wrapped_slot_ensure(this: usize, size: u32, slot: usize) -> usize {
    use std::sync::atomic::Ordering::Relaxed;
    // SAFETY: the addresses are written by `hook_at` before the entry jumps to
    // this function, and they were checked against the title image there.
    unsafe {
        let lock: LockFn = std::mem::transmute(LOCK_FN_AT.load(Relaxed));
        let unlock: LockFn = std::mem::transmute(UNLOCK_FN_AT.load(Relaxed));
        let original: SlotEnsureFn = std::mem::transmute(TRAMPOLINE.load(Relaxed));
        let lock_obj = LOCK_OBJ_AT.load(Relaxed);
        lock(lock_obj);
        let result = original(this, size, slot);
        unlock(lock_obj);
        result
    }
}

/// Displaces the prologue of the function at `at` to a trampoline and puts a
/// jump to [`wrapped_slot_ensure`] in its place; `lock_fn`, `unlock_fn` and
/// `lock_obj` are the allocator's lock, its leave and the object, as absolute
/// addresses.
///
/// # Safety
/// `base..base + size` is the mapped image and nothing runs its code yet.
#[cfg(windows)]
unsafe fn hook_at(base: usize, size: usize, at: usize, lock_fn: usize, unlock_fn: usize, lock_obj: usize) -> Patched {
    use std::sync::atomic::Ordering::Relaxed;

    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc};

    use crate::constant_ring::{matches, write_code};

    // SAFETY: as the caller says.
    match unsafe { matches(base, size, at, &SLOT_ENSURE_PROLOGUE) } {
        Err(why) => return Patched::Failed(why),
        Ok(false) => return Patched::Differs,
        Ok(true) => {}
    }
    let function = base + at;
    // SAFETY: a fresh RWX page for the displaced prologue and the jump back.
    let at_trampoline = unsafe {
        VirtualAlloc(std::ptr::null(), 64, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE)
    }
    .cast::<u8>();
    if at_trampoline.is_null() {
        return Patched::Failed("no page for the trampoline");
    }
    let code = trampoline(function + SLOT_ENSURE_PROLOGUE.len());
    // SAFETY: `at_trampoline` is our own 64-byte page and `code` is 29 bytes.
    unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), at_trampoline, code.len()) };
    TRAMPOLINE.store(at_trampoline as usize, Relaxed);
    LOCK_FN_AT.store(lock_fn, Relaxed);
    UNLOCK_FN_AT.store(unlock_fn, Relaxed);
    LOCK_OBJ_AT.store(lock_obj, Relaxed);
    // SAFETY: the function's first 15 bytes are the ones compared above, inside
    // the mapped image, and nothing runs them yet.
    unsafe {
        if let Err(why) = write_code(function, &entry_code(wrapped_slot_ensure as *const () as usize)) {
            return Patched::Failed(why);
        }
    }
    Patched::Done
}

/// Applies both fixes to the image of `size` bytes at `base`, if it is the
/// build `hash`: the lock hook, then the sentinel check.
///
/// # Safety
/// The image stays mapped and no thread runs its code yet.
#[cfg(windows)]
pub unsafe fn apply(base: usize, size: usize, hash: &str) -> (Patched, Patched) {
    if !hash.starts_with(SUPPORTED_BUILD) {
        return (Patched::Differs, Patched::Differs);
    }
    // SAFETY: forwarded from this function's contract.
    let hook = unsafe {
        hook_at(
            base,
            size,
            SLOT_ENSURE,
            base + LOCK_FN,
            base + UNLOCK_FN,
            base + LOCK_OBJ,
        )
    };
    // SAFETY: as above.
    let site = unsafe { crate::resolution::write(base, size, &IS_FREE_NODE, &IS_FREE_NODE_FIXED) };
    (hook, site)
}

/// Reads `VICTORY_RANGE_ALLOCATOR_FIX` and applies the fixes if asked, saying
/// what was done.
///
/// # Safety
/// As [`apply`].
#[cfg(windows)]
pub unsafe fn apply_asked(base: usize, size: usize, hash: &str) {
    if !asked() {
        return;
    }
    if !hash.starts_with(SUPPORTED_BUILD) {
        tracing::warn!(
            build = %hash,
            "range allocator: not patched, not the title build these offsets belong to (VICTORY_RANGE_ALLOCATOR_FIX)"
        );
        return;
    }
    // SAFETY: as the caller says.
    let (hook, site) = unsafe { apply(base, size, hash) };
    let at = format_args!("{SLOT_ENSURE:#x}");
    match hook {
        Patched::Done => tracing::info!(
            site = %at,
            "range allocator: slot ensure wrapped with the allocator's lock (VICTORY_RANGE_ALLOCATOR_FIX)"
        ),
        Patched::Differs => tracing::warn!(
            site = %at,
            "range allocator: slot ensure not hooked, its bytes are not the ones expected (another build?)"
        ),
        Patched::Failed(why) => tracing::warn!(site = %at, why, "range allocator: slot ensure not hooked"),
    }
    let at = format_args!("{:#x}", IS_FREE_NODE.at);
    match site {
        Patched::Done => tracing::info!(
            site = %at,
            "range allocator: is_free_node sentinel check patched (VICTORY_RANGE_ALLOCATOR_FIX)"
        ),
        Patched::Differs => tracing::warn!(
            site = %at,
            "range allocator: is_free_node not patched, its bytes are not the ones expected (another build?)"
        ),
        Patched::Failed(why) => tracing::warn!(site = %at, why, "range allocator: is_free_node not patched"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_flag_is_opt_in_and_reads_zero_as_off() {
        use std::ffi::OsStr;
        assert!(!requested(None));
        assert!(!requested(Some(OsStr::new("0"))));
        assert!(requested(Some(OsStr::new("1"))));
        assert!(requested(Some(OsStr::new("yes"))));
    }

    #[test]
    fn the_entry_is_the_indirect_jump_to_our_code_and_a_nop() {
        let code = entry_code(0x0000_7ff6_1234_5678);
        assert_eq!(code.len(), SLOT_ENSURE_PROLOGUE.len());
        assert_eq!(&code[..6], &[0xff, 0x25, 0, 0, 0, 0]);
        assert_eq!(u64::from_le_bytes(code[6..14].try_into().unwrap()), 0x0000_7ff6_1234_5678);
        assert_eq!(code[14], 0x90);
    }

    #[test]
    fn the_trampoline_runs_the_displaced_prologue_then_jumps_back() {
        let back = 0x0000_7ff6_0000_1000 + SLOT_ENSURE_PROLOGUE.len();
        let code = trampoline(back);
        assert_eq!(code.len(), SLOT_ENSURE_PROLOGUE.len() + 14);
        assert_eq!(&code[..15], &SLOT_ENSURE_PROLOGUE);
        assert_eq!(&code[15..21], &[0xff, 0x25, 0, 0, 0, 0]);
        assert_eq!(u64::from_le_bytes(code[21..29].try_into().unwrap()), back as u64);
    }

    #[test]
    fn the_prologue_is_the_fifteen_bytes_displaced_whole() {
        // The whole prologue moves into the trampoline, so its exact bytes are
        // the contract: 15 bytes, no relative branch and no RIP-relative
        // operand in it (the loop's instructions are all register/stack).
        assert_eq!(SLOT_ENSURE_PROLOGUE.len(), 15);
        assert_eq!(
            SLOT_ENSURE_PROLOGUE,
            [0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x28, 0x41, 0x8b, 0x68, 0x04, 0x4c, 0x89, 0xc7]
        );
    }

    #[test]
    fn the_sentinel_patch_only_turns_je_into_jbe() {
        assert_eq!(IS_FREE_NODE.bytes.len(), IS_FREE_NODE_FIXED.len());
        assert_eq!(&IS_FREE_NODE.bytes[..7], &IS_FREE_NODE_FIXED[..7]);
        assert_eq!(IS_FREE_NODE.bytes[7], 0x74, "the title's `je`");
        assert_eq!(IS_FREE_NODE_FIXED[7], 0x76, "the replacement `jbe`");
        assert_eq!(IS_FREE_NODE.bytes[8], IS_FREE_NODE_FIXED[8], "the jump's length");
    }

    #[test]
    fn after_the_patch_every_index_at_or_above_the_count_is_not_free() {
        // `cmp word ptr [count], cx ; jbe`: reject `cx >= count`. The title's
        // `je` rejected only `cx == count`, which let 0xffff (-1) through.
        fn not_free(fixed: bool, count: u16, index: u16) -> bool {
            if fixed { index >= count } else { index == count }
        }
        let count = 4096;
        assert!(!not_free(false, count, 0xffff), "the title's check lets -1 through");
        assert!(not_free(false, count, count));
        assert!(not_free(true, count, count));
        assert!(not_free(true, count, count + 1));
        assert!(not_free(true, count, 0xffff));
        assert!(!not_free(true, count, count - 1));
        assert!(!not_free(true, count, 0));
    }

    #[cfg(windows)]
    #[test]
    fn another_build_is_left_alone() {
        // SAFETY: the hash check returns before `base` is touched.
        assert_eq!(unsafe { apply(0, 0, "another-build") }, (Patched::Differs, Patched::Differs));
    }

    /// The patch executes as a real function would: the displaced prologue
    /// runs in the trampoline, the wrapper takes the lock around the body and
    /// passes the three arguments, the body's return value comes back, and two
    /// threads calling at once cannot both be in the body.
    #[cfg(windows)]
    #[test]
    fn the_patched_entry_takes_the_lock_around_the_slot_check() {
        use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering::SeqCst};

        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };

        const THIS: usize = 0x1111;
        const LOCK_OBJECT: usize = 0x1234;
        const CALLS: u32 = 3 * 200;

        // The fake allocator's lock, and what the body saw.
        static HELD: AtomicBool = AtomicBool::new(false);
        static BODY_SAW_LOCK: AtomicBool = AtomicBool::new(false);
        static BAD_ARGS: AtomicBool = AtomicBool::new(false);
        static INSIDE: AtomicU32 = AtomicU32::new(0);
        static MOST_INSIDE: AtomicU32 = AtomicU32::new(0);
        static BODY_CALLS: AtomicU32 = AtomicU32::new(0);
        static LOCK_OBJECT_SEEN: AtomicUsize = AtomicUsize::new(0);
        static SLOT: AtomicUsize = AtomicUsize::new(0);

        extern "system" fn lock(object: usize) {
            while HELD.swap(true, SeqCst) {
                std::hint::spin_loop();
            }
            LOCK_OBJECT_SEEN.store(object, SeqCst);
        }
        extern "system" fn unlock(_object: usize) {
            HELD.store(false, SeqCst);
        }
        // The title slot-ensure function's body, once the wrapper called it.
        // `slot` is a pointer: the displaced prologue reads `[slot+4]`.
        extern "system" fn body(this: usize, size: u32, slot: usize) -> usize {
            BODY_SAW_LOCK.fetch_or(HELD.load(SeqCst), SeqCst);
            if this != THIS || slot != SLOT.load(SeqCst) || size == 0 {
                BAD_ARGS.store(true, SeqCst);
            }
            let inside = INSIDE.fetch_add(1, SeqCst) + 1;
            MOST_INSIDE.fetch_max(inside, SeqCst);
            std::hint::spin_loop();
            INSIDE.fetch_sub(1, SeqCst);
            BODY_CALLS.fetch_add(1, SeqCst);
            slot ^ (size as usize)
        }

        // A page to stand in for the image: the function at +0x1000.
        // SAFETY: ours alone, read-execute-write for the fake code.
        let image = unsafe {
            VirtualAlloc(std::ptr::null(), 0x4000, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE)
        } as usize;
        assert_ne!(image, 0, "no page for the fake image");
        let at = 0x1000;
        // The slot record the third argument points at (the displaced prologue
        // reads four bytes at `slot + 4`), in the same page.
        let slot = image + 0x3000;
        SLOT.store(slot, SeqCst);
        // Prologue, then `mov rax, body ; call rax ; add rsp, 28h ; pop rbx ;
        // pop rbp ; pop rdi ; pop rsi ; ret` (the epilogue the prologue
        // promises), which returns the body's value.
        let mut function = SLOT_ENSURE_PROLOGUE.to_vec();
        function.extend_from_slice(&[0x48, 0xb8]);
        function.extend_from_slice(&(body as *const () as usize as u64).to_le_bytes());
        function.extend_from_slice(&[0xff, 0xd0, 0x48, 0x83, 0xc4, 0x28, 0x5b, 0x5d, 0x5f, 0x5e, 0xc3]);
        // SAFETY: our page, the function's bytes fit it.
        unsafe { std::ptr::copy_nonoverlapping(function.as_ptr(), (image + at) as *mut u8, function.len()) };
        // SAFETY: the fake image is mapped, and nothing runs it yet.
        let done = unsafe {
            hook_at(
                image,
                0x4000,
                at,
                lock as *const () as usize,
                unlock as *const () as usize,
                LOCK_OBJECT,
            )
        };
        assert_eq!(done, Patched::Done);
        // The entry is the indirect jump to our wrapper now.
        // SAFETY: inside the fake image.
        let entry = unsafe { std::slice::from_raw_parts((image + at) as *const u8, 15) };
        assert_eq!(&entry[..6], &[0xff, 0x25, 0, 0, 0, 0]);

        type SlotEnsure = unsafe extern "system" fn(usize, u32, usize) -> usize;
        // SAFETY: the fake function is mapped and is the shape we wrote.
        let call: SlotEnsure = unsafe { std::mem::transmute(image + at) };
        let mut threads = Vec::new();
        for _ in 0..3usize {
            threads.push(std::thread::spawn(move || {
                for i in 0..200usize {
                    let size = 0x100 + i as u32;
                    // SAFETY: as above; the wrapper and the lock are ours.
                    let got = unsafe { call(THIS, size, slot) };
                    assert_eq!(got, slot ^ (size as usize), "the body's return value");
                }
            }));
        }
        for thread in threads {
            thread.join().expect("a caller thread");
        }
        assert!(BODY_SAW_LOCK.load(SeqCst), "the body ran without the allocator's lock");
        assert!(!BAD_ARGS.load(SeqCst), "the wrapper changed the arguments");
        assert_eq!(MOST_INSIDE.load(SeqCst), 1, "two calls were in the body at once");
        assert_eq!(BODY_CALLS.load(SeqCst), CALLS);
        assert_eq!(LOCK_OBJECT_SEEN.load(SeqCst), LOCK_OBJECT);
        assert!(!HELD.load(SeqCst), "the lock was not let go");
        // SAFETY: our page, nothing runs it any more.
        unsafe { VirtualFree(image as *mut _, 0, MEM_RELEASE) };
    }
}
