//! The pause menu's **Exit Game** ends the title instead of loading the last
//! save.
//!
//! Ported from gamingwithhomie/larp #613 (GPL-3.0-or-later).
//!
//! The title's interface has a whole quit path: the Game page's Exit item, a
//! "Quit Game" warning, then a `StateDispatchScriptEvent` that sends the
//! scripts `EXIT_GAME`. A console has nowhere to quit to, so there the scripts
//! load the last save again. Here the event ends the title the way the window's
//! close button does ([`crate::modules::lifecycle::end_title`]: suspended, the
//! pipeline cache saved, then the process ends), and the scripts never get it.
//!
//! How: that state's enter function (slot 8 of its vtable) builds the event
//! from the state and hands the state's hash (`+0x20`) to the script event
//! manager. The slot gets ours, which ends the title for `EXIT_GAME` and calls
//! the title's function for every other event (Store, Photo Mode, New Game).
//!
//! The slot and the function it holds are checked before anything is written;
//! another build of the title is left alone and logged. `VICTORY_EXIT_GAME=0`
//! leaves it to the title.

use std::sync::LazyLock;
use std::sync::atomic::{AtomicUsize, Ordering};

/// The state's enter function in its vtable (RVA)
/// and the function that slot holds.
struct Layout {
    /// Where the vtable's slot is (RVA).
    slot_at: usize,
    /// The enter function the slot must hold (RVA).
    enter_at: usize,
    /// That function's prologue.
    enter_prologue: &'static [u8],
}

/// `game_scarlett_master.exe` 1.0.2.1: `StateDispatchScriptEvent`'s vtable,
/// slot 8 (`0x1462f1010`), holds the function at `+0x27dd320`
/// (`push rsi; push rdi; sub rsp,38h; lea rdi,[rsp+20h]`).
const TITLE: Layout = Layout {
    slot_at: 0x62f_1010,
    enter_at: 0x27d_d320,
    enter_prologue: &[
        0x56, 0x57, 0x48, 0x83, 0xEC, 0x38, 0x48, 0x8D, 0x7C, 0x24, 0x20,
    ],
};

/// Where the state keeps the event's hash.
const HASH_AT: usize = 0x20;
/// `joaat("exit_game")` (RAGE hashes are lower-case).
const EXIT_GAME: u32 = 0xF352_993A;

// The sites lie inside the title's image (1.0.2.1: .text ends at 0x5f40966,
// .rdata at 0x67e1c0c), checked when this module compiles.
const _: () = {
    assert!(TITLE.slot_at + 8 < 0x67e_1c0c);
    assert!(TITLE.enter_at > 0x1000 && TITLE.enter_at < 0x5f4_0966);
    assert!(TITLE.enter_at < TITLE.slot_at);
};

/// On unless `VICTORY_EXIT_GAME=0` asks to leave the exit item to the title.
static ENABLED: LazyLock<bool> = LazyLock::new(|| {
    std::env::var("VICTORY_EXIT_GAME")
        .ok()
        .as_deref()
        .map(str::trim)
        != Some("0")
});

/// The title's enter function (0: not hooked).
static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
/// What ends the title (0: not hooked).
static END: AtomicUsize = AtomicUsize::new(0);

type Enter = unsafe extern "system" fn(*mut u8);
type End = extern "system" fn();

/// Ends the title as its window's close button does.
extern "system" fn end() {
    crate::modules::lifecycle::end_title("Exit Game in the pause menu", Box::new(|| {}));
}

/// Slot 8 of the state's vtable: ends the title for `EXIT_GAME`, and calls the
/// title's function for every other event.
unsafe extern "system" fn entered(state: *mut u8) {
    // SAFETY: the title calls slot 8 with its state object, which holds the
    // event's hash at `+0x20`.
    let hash = unsafe { (state.add(HASH_AT) as *const u32).read_unaligned() };
    if hash == EXIT_GAME {
        let end = END.load(Ordering::Acquire);
        if end != 0 {
            tracing::info!(
                "pause menu: Exit Game chosen; ending the title as its window's close button does"
            );
            // SAFETY: what `install` stored, a function of that signature.
            unsafe { std::mem::transmute::<usize, End>(end)() };
            return;
        }
    }
    let original = ORIGINAL.load(Ordering::Acquire);
    // SAFETY: the function the slot held, called as the title would have.
    unsafe { std::mem::transmute::<usize, Enter>(original)(state) }
}

/// Puts [`entered`] in the title's `StateDispatchScriptEvent` vtable when the
/// image is build 1.0.2.1 (the slot holds the expected function and its
/// prologue matches). Any other build is left untouched.
///
/// # Safety
/// `base` is the mapped, relocated title image of `size` bytes and no title
/// thread runs it yet.
#[cfg(windows)]
pub unsafe fn install(base: usize, size: usize) {
    if !*ENABLED {
        return;
    }
    let done = unsafe { patch(base, size, &TITLE) };
    match done {
        Ok(()) => tracing::info!(
            slot = format_args!("+{:#x}", TITLE.slot_at),
            "pause menu: Exit Game ends the title (VICTORY_EXIT_GAME=0 leaves it to the title)"
        ),
        Err(why) => tracing::warn!(
            slot = format_args!("+{:#x}", TITLE.slot_at),
            why,
            "pause menu: the script event state is not the one expected (another build?); Exit Game is left to the title"
        ),
    }
}

/// Puts [`entered`] in `layout`'s slot, after checking what it holds.
///
/// # Safety
/// `base` points to the mapped image of `size` bytes and no thread runs the
/// slot yet.
#[cfg(windows)]
unsafe fn patch(base: usize, size: usize, layout: &Layout) -> Result<(), &'static str> {
    if layout.slot_at.saturating_add(8) > size
        || layout
            .enter_at
            .saturating_add(layout.enter_prologue.len())
            > size
    {
        return Err("the patch sites fall outside the image");
    }
    let slot = (base + layout.slot_at) as *mut usize;
    // SAFETY: both RVAs lie inside the image, as checked above.
    let (held, prologue) = unsafe {
        (
            slot.read_unaligned(),
            std::slice::from_raw_parts(
                (base + layout.enter_at) as *const u8,
                layout.enter_prologue.len(),
            ),
        )
    };
    if held != base + layout.enter_at {
        return Err("the vtable slot holds another function");
    }
    if prologue != layout.enter_prologue {
        return Err("the enter function's prologue differs");
    }
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    let len = std::mem::size_of::<usize>();
    let mut old = 0u32;
    // SAFETY: one pointer-sized slot of the image's data.
    if unsafe { VirtualProtect(slot.cast(), len, PAGE_READWRITE, &mut old) } == 0 {
        return Err("the vtable slot could not be made writable");
    }
    ORIGINAL.store(held, Ordering::Release);
    END.store(end as End as usize, Ordering::Release);
    // SAFETY: the slot is writable now; no title thread runs it yet.
    unsafe {
        slot.write_unaligned(entered as Enter as usize);
        VirtualProtect(slot.cast(), len, old, &mut old);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU32;

    /// `joaat` (RAGE's lower-case Jenkins one-at-a-time), as the title hashes
    /// event names.
    fn joaat(s: &str) -> u32 {
        let mut h = 0u32;
        for b in s.bytes() {
            h = h.wrapping_add(u32::from(b));
            h = h.wrapping_add(h << 10);
            h ^= h >> 6;
        }
        h = h.wrapping_add(h << 3);
        h ^= h >> 11;
        h.wrapping_add(h << 15)
    }

    #[test]
    fn the_event_hash_is_joaat_of_the_lower_case_name() {
        assert_eq!(joaat("exit_game"), EXIT_GAME);
    }

    #[test]
    fn the_switch_is_on_unless_asked_off() {
        let wanted = |value: Option<&str>| value.map(str::trim) != Some("0");
        assert!(wanted(None));
        assert!(wanted(Some("1")));
        assert!(wanted(Some("no")));
        assert!(!wanted(Some("0")));
        assert!(!wanted(Some(" 0 ")));
    }

    /// A small synthetic image with the layout `TITLE` describes, at test
    /// sizes: 0x100 is the slot, 0x200 the enter function and its prologue.
    #[cfg(windows)]
    const SMALL: Layout = Layout {
        slot_at: 0x100,
        enter_at: 0x200,
        enter_prologue: TITLE.enter_prologue,
    };

    #[cfg(windows)]
    fn small_image() -> Vec<u8> {
        let mut image = vec![0u8; 0x400];
        let base = image.as_ptr() as usize;
        // The zeroed buffer is ours; the slot holds the enter function and
        // the enter function holds the prologue `TITLE` expects.
        image[SMALL.slot_at..SMALL.slot_at + 8].copy_from_slice(&(base + SMALL.enter_at).to_le_bytes());
        image[SMALL.enter_at..SMALL.enter_at + SMALL.enter_prologue.len()]
            .copy_from_slice(SMALL.enter_prologue);
        image
    }

    #[cfg(windows)]
    static END_CALLED: AtomicU32 = AtomicU32::new(0);
    #[cfg(windows)]
    static ORIGINAL_CALLED: AtomicU32 = AtomicU32::new(0);

    #[cfg(windows)]
    extern "system" fn counting_end() {
        END_CALLED.fetch_add(1, Ordering::SeqCst);
    }

    #[cfg(windows)]
    unsafe extern "system" fn counting_original(_: *mut u8) {
        ORIGINAL_CALLED.fetch_add(1, Ordering::SeqCst);
    }

    /// The slot is patched, `EXIT_GAME` ends the title, and every other event
    /// reaches the function the slot held.
    #[cfg(windows)]
    #[test]
    fn exit_game_ends_the_title_and_other_events_reach_the_title() {
        let image = small_image();
        let base = image.as_ptr() as usize;
        // SAFETY: a synthetic image: no thread runs the slot.
        let done = unsafe { patch(base, image.len(), &SMALL) };
        assert!(done.is_ok(), "{done:?}");
        assert_eq!(
            // SAFETY: inside the small image.
            unsafe { (image.as_ptr().add(SMALL.slot_at) as *const usize).read_unaligned() },
            entered as Enter as usize
        );
        assert_eq!(ORIGINAL.load(Ordering::Acquire), base + SMALL.enter_at);
        assert_eq!(END.load(Ordering::Acquire), end as End as usize);
        // The test's own end: the real one would terminate this process.
        END.store(counting_end as End as usize, Ordering::Release);

        let mut state = [0u8; HASH_AT + 4];
        state[HASH_AT..].copy_from_slice(&EXIT_GAME.to_le_bytes());
        // SAFETY: a state of ours with the hash where the title keeps it.
        unsafe { entered(state.as_mut_ptr()) };
        assert_eq!(END_CALLED.load(Ordering::SeqCst), 1);
        assert_eq!(ORIGINAL_CALLED.load(Ordering::SeqCst), 0);

        // Every other event goes to the title's own function.
        ORIGINAL.store(counting_original as Enter as usize, Ordering::Release);
        state[HASH_AT..].copy_from_slice(&0x1234_5678u32.to_le_bytes());
        // SAFETY: as above.
        unsafe { entered(state.as_mut_ptr()) };
        assert_eq!(END_CALLED.load(Ordering::SeqCst), 1);
        assert_eq!(ORIGINAL_CALLED.load(Ordering::SeqCst), 1);
    }

    /// Another build, or a different function at the slot: left alone.
    #[cfg(windows)]
    #[test]
    fn another_build_is_left_alone() {
        let layout = SMALL;
        let mut image = small_image();
        let base = image.as_ptr() as usize;
        // Slot holds something else than the expected enter function.
        image[layout.slot_at..layout.slot_at + 8].copy_from_slice(&0u64.to_le_bytes());
        // SAFETY: a synthetic image no thread runs.
        assert!(unsafe { patch(base, image.len(), &layout) }.is_err());
        assert_eq!(image[layout.slot_at..layout.slot_at + 8], [0; 8]);

        // The slot holds it, but its prologue is not the expected one.
        let mut image = small_image();
        let base = image.as_ptr() as usize;
        image[layout.enter_at] ^= 0xFF;
        // SAFETY: as above.
        assert!(unsafe { patch(base, image.len(), &layout) }.is_err());
        assert_eq!(
            unsafe { (image.as_ptr().add(layout.slot_at) as *const usize).read_unaligned() },
            base + layout.enter_at,
            "the slot is untouched"
        );

        // A smaller image than the layout needs is refused without reading.
        assert!(unsafe { patch(base, layout.slot_at, &layout) }.is_err());
    }
}
