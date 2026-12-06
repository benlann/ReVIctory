//! The retail build's per-object tint lookup gives up on a missing key
//! (ported from gamingwithhomie/larp #553, GPL-3.0-or-later).
//!
//! An object still in a view's draw list after its entry was removed from the
//! title's tint table makes the title's lookup (`+0x50eb750`) probe group
//! after group of the table for a key that is not there. The probe steps on
//! to the next group (`+0x50eb9d1`: `inc eax ; jmp +0x50eb80f`) without ever
//! stopping at a group with an empty slot (`0x80`), so its render worker spins
//! forever and no frame begins again. That is the permanent freeze when the
//! house repairs task completes (larp logged `no frame begun for 20 s`).
//!
//! The step now jumps to 34 bytes of int3 padding at `+0x55e824d`; there it
//! loads the group's 16 one-byte tags and tests them for `0x80` (an empty
//! slot) with `vpmovmskb`. A group with an empty slot means the key is
//! absent: it returns through the function's own exit (`+0x50eb910`), and the
//! object draws without its tint for that frame. Otherwise it does the stock
//! `inc eax` and steps on. Lookups of keys that are in the table are
//! unchanged.
//!
//! Both sites' stock bytes are compared before either is written, and the
//! offsets belong to the retail build (`game_scarlett_master.exe` 1.0.2.1,
//! build `b99f876b74d4a77f`); another build is left untouched and said so.
//! `VICTORY_TINT_LOOP_FIX=0` leaves the title alone.

use crate::frame_rate::Patched;

/// The retail title build these offsets belong to.
pub const RETAIL_BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

/// The opt-out switch: unset, or any value but `0`, keeps the fix on.
const SWITCH: &str = "VICTORY_TINT_LOOP_FIX";

/// +0x50eb9d1: the probe's step on to the next group (`inc eax ; jmp`).
const STEP: usize = 0x050e_b9d1;
/// +0x55e824d: int3 padding after the function, long enough for the check.
const CAVE: usize = 0x055e_824d;
/// +0x50eb910: the function's own exit (its epilogue, ending in `ret`).
const EXIT: usize = 0x050e_b910;
/// +0x50eb80f: the group probe's loop head, where the stock step lands.
const LOOP: usize = 0x050e_b80f;

/// The stock bytes at [`STEP`]: `inc eax ; jmp +0x50eb80f`.
const STOCK_STEP: [u8; 7] = [0xFF, 0xC0, 0xE9, 0x37, 0xFE, 0xFF, 0xFF];
/// How many int3 bytes of [`CAVE`] the check takes.
const CAVE_LEN: usize = 34;
/// The stock bytes at [`CAVE`]: int3 padding, never run.
const STOCK_CAVE: [u8; CAVE_LEN] = [0xCC; CAVE_LEN];

/// What the run asks of the fix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Asked {
    /// Patch the retail build.
    Fix,
    /// `VICTORY_TINT_LOOP_FIX=0`.
    Off,
    /// Another build of the title: left untouched.
    OtherBuild,
}

/// Whether `switch` keeps the fix on (unset, or any value but `0`). Takes the
/// value so a test can say it.
fn enabled(switch: Option<&std::ffi::OsStr>) -> bool {
    switch.is_none_or(|value| value != "0")
}

/// What this run does: patch the retail build unless the switch is off, and
/// leave another build alone. Pure, so a test can say the hash and the switch.
pub(crate) fn asked(hash: &str, switch: Option<&std::ffi::OsStr>) -> Asked {
    if !enabled(switch) {
        Asked::Off
    } else if hash == RETAIL_BUILD {
        Asked::Fix
    } else {
        Asked::OtherBuild
    }
}

/// A 32-bit relative displacement, from the end of an instruction at
/// `from_end` to `to`.
fn rel32(from_end: usize, to: usize) -> [u8; 4] {
    let displacement = i64::try_from(to).expect("an offset fits i64")
        - i64::try_from(from_end).expect("an offset fits i64");
    i32::try_from(displacement)
        .expect("the cave and its jumps are near each other")
        .to_le_bytes()
}

/// The 7 bytes put at [`STEP`]: `jmp` to the cave; the stock `inc eax` is done
/// there instead.
fn step_code() -> [u8; 7] {
    let mut code = [0u8; 7];
    code[0] = 0xE9; // jmp rel32
    code[1..5].copy_from_slice(&rel32(STEP + 5, CAVE));
    code[5..].copy_from_slice(&[0x90, 0x90]);
    code
}

/// The 34 bytes put at [`CAVE`]: the check, then either the function's own
/// exit or the stock step.
fn cave_code() -> [u8; CAVE_LEN] {
    let mut code = Vec::with_capacity(CAVE_LEN);
    // lea r11, [rax + rax*8] ; shl r11, 4: the group (16 tags and 16 records)
    // of group index eax.
    code.extend_from_slice(&[0x4C, 0x8D, 0x1C, 0xC0, 0x49, 0xC1, 0xE3, 0x04]);
    // vmovdqu xmm1, [rdx + r11]: the group's 16 one-byte tags.
    code.extend_from_slice(&[0xC4, 0xA1, 0x7A, 0x6F, 0x0C, 0x1A]);
    // vpmovmskb r11d, xmm1: a bit per tag with bit 7 set (0x80 = empty slot).
    code.extend_from_slice(&[0xC5, 0x79, 0xD7, 0xD9]);
    // test r11d, r11d ; jne EXIT: the group has an empty slot, so the key is
    // not in the table.
    code.extend_from_slice(&[0x45, 0x85, 0xDB, 0x0F, 0x85]);
    code.extend_from_slice(&rel32(CAVE + code.len() + 4, EXIT));
    // inc eax ; jmp LOOP: the stock step on to the next group.
    code.extend_from_slice(&[0xFF, 0xC0, 0xE9]);
    code.extend_from_slice(&rel32(CAVE + code.len() + 4, LOOP));
    code.try_into().expect("the cave is 34 bytes")
}

/// Writes the check at [`CAVE`] and the jump at [`STEP`], if both still hold
/// their stock bytes. Returns what became of them.
///
/// # Safety
/// `base..base + size` is the mapped retail image, and nothing of its code
/// runs yet.
pub unsafe fn apply(base: usize, size: usize) -> Patched {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    if STEP
        .checked_add(STOCK_STEP.len())
        .is_none_or(|end| end > size)
        || CAVE.checked_add(CAVE_LEN).is_none_or(|end| end > size)
    {
        return Patched::Failed("outside the image");
    }
    // SAFETY: both sites are inside the mapped image (checked above).
    let (step, cave) = unsafe {
        (
            std::slice::from_raw_parts((base + STEP) as *const u8, STOCK_STEP.len()),
            std::slice::from_raw_parts((base + CAVE) as *const u8, CAVE_LEN),
        )
    };
    if step != &STOCK_STEP[..] || cave != &STOCK_CAVE[..] {
        return Patched::Differs;
    }
    let step_code = step_code();
    let cave_code = cave_code();
    // The cave is written before the jump into it; until the jump is there it
    // is only int3 padding.
    for (at, code) in [(CAVE, &cave_code[..]), (STEP, &step_code[..])] {
        let at = base + at;
        let mut old = 0;
        // SAFETY: inside the mapped image (checked above); made writable for
        // this write and put back, and nothing runs it yet.
        unsafe {
            if VirtualProtect(at as *const _, code.len(), PAGE_EXECUTE_READWRITE, &mut old) == 0 {
                return Patched::Failed("Windows would not make it writable");
            }
            std::ptr::copy_nonoverlapping(code.as_ptr(), at as *mut u8, code.len());
            VirtualProtect(at as *const _, code.len(), old, &mut old);
            FlushInstructionCache(GetCurrentProcess(), at as *const _, code.len());
        }
    }
    Patched::Done
}

/// Applies the fix when the switch is on and `hash` is the retail build.
///
/// # Safety
/// `base..base + size` is the mapped image of `hash`, and nothing of the
/// title runs yet.
pub unsafe fn apply_asked(base: usize, size: usize, hash: &str) -> Option<Patched> {
    match asked(hash, std::env::var_os(SWITCH).as_deref()) {
        Asked::Off => None,
        Asked::OtherBuild => {
            tracing::warn!(
                build = hash,
                "tint lookup: not patched, this title build is not the one the offsets belong to"
            );
            None
        }
        Asked::Fix => {
            // SAFETY: forwarded from this function's contract.
            let done = unsafe { apply(base, size) };
            match done {
                Patched::Done => tracing::info!(
                    "tint lookup: returns on a missing key (the house-repairs freeze)"
                ),
                Patched::Differs => tracing::warn!(
                    "tint lookup: not patched, the title's bytes there are not the ones expected (another build?)"
                ),
                Patched::Failed(why) => tracing::warn!(why, "tint lookup: not patched"),
            }
            Some(done)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsStr;

    #[test]
    fn the_switch_is_on_unless_zero() {
        assert!(enabled(None));
        assert!(enabled(Some(OsStr::new("1"))));
        assert!(enabled(Some(OsStr::new("on"))));
        assert!(!enabled(Some(OsStr::new("0"))));
    }

    #[test]
    fn only_the_retail_build_is_patched_and_the_switch_turns_it_off() {
        assert_eq!(asked(RETAIL_BUILD, None), Asked::Fix);
        assert_eq!(asked(RETAIL_BUILD, Some(OsStr::new(""))), Asked::Fix);
        assert_eq!(asked(RETAIL_BUILD, Some(OsStr::new("0"))), Asked::Off);
        assert_eq!(asked("another-build", None), Asked::OtherBuild);
        assert_eq!(asked("another-build", Some(OsStr::new("0"))), Asked::Off);
    }

    #[test]
    fn the_step_jumps_into_the_cave() {
        let code = step_code();
        assert_eq!(code[0], 0xE9);
        let displacement = i32::from_le_bytes(code[1..5].try_into().unwrap());
        assert_eq!(STEP as i64 + 5 + i64::from(displacement), CAVE as i64);
        assert_eq!(&code[5..], &[0x90, 0x90]);
    }

    #[test]
    fn the_stock_step_is_the_group_probes_jump() {
        assert_eq!(&STOCK_STEP[..3], &[0xFF, 0xC0, 0xE9]);
        let displacement = i32::from_le_bytes(STOCK_STEP[3..].try_into().unwrap());
        assert_eq!(STEP as i64 + 7 + i64::from(displacement), LOOP as i64);
    }

    #[test]
    fn the_cave_returns_on_an_empty_slot_or_steps_on() {
        let code = cave_code();
        // lea r11, [rax + rax*8] ; shl r11, 4 ; vmovdqu xmm1, [rdx + r11]
        assert_eq!(
            &code[..14],
            &[
                0x4C, 0x8D, 0x1C, 0xC0, 0x49, 0xC1, 0xE3, 0x04, 0xC4, 0xA1, 0x7A, 0x6F, 0x0C, 0x1A,
            ]
        );
        // vpmovmskb r11d, xmm1 ; test r11d, r11d ; jne rel32
        assert_eq!(
            &code[14..23],
            &[0xC5, 0x79, 0xD7, 0xD9, 0x45, 0x85, 0xDB, 0x0F, 0x85]
        );
        let exit = i32::from_le_bytes(code[23..27].try_into().unwrap());
        assert_eq!(CAVE as i64 + 27 + i64::from(exit), EXIT as i64);
        // inc eax ; jmp rel32
        assert_eq!(&code[27..30], &[0xFF, 0xC0, 0xE9]);
        let step = i32::from_le_bytes(code[30..34].try_into().unwrap());
        assert_eq!(CAVE as i64 + 34 + i64::from(step), LOOP as i64);
    }

    /// With the retail image named by `VICTORY_TINT_LOOP_TEST_IMAGE`, the
    /// offsets and stock bytes this fix expects are the ones it has.
    #[test]
    fn the_retail_image_has_the_offsets_and_stock_bytes() {
        let Some(path) = std::env::var_os("VICTORY_TINT_LOOP_TEST_IMAGE") else {
            return;
        };
        let bytes = std::fs::read(path).expect("reading VICTORY_TINT_LOOP_TEST_IMAGE");
        let image = crate::prepare(&bytes).expect("parsing the title image");
        assert_eq!(
            image.original_hash.to_hex().as_str(),
            RETAIL_BUILD,
            "VICTORY_TINT_LOOP_TEST_IMAGE is another build of the title"
        );
        assert!(CAVE + CAVE_LEN <= image.info.size_of_image as usize);
        let offset = |rva: usize| -> usize {
            image
                .info
                .rva_to_file_offset(u32::try_from(rva).expect("the offset fits in the image"))
                .expect("the site is file-backed") as usize
        };
        let step = offset(STEP);
        assert_eq!(&bytes[step..step + STOCK_STEP.len()], &STOCK_STEP[..]);
        let cave = offset(CAVE);
        assert_eq!(&bytes[cave..cave + CAVE_LEN], &STOCK_CAVE[..]);
        // The check returns to the function's own exit: its epilogue, which
        // restores the stack and returns.
        let exit = offset(EXIT);
        assert_eq!(&bytes[exit..exit + 4], &[0x48, 0x83, 0xC4, 0x28]);
        assert_eq!(bytes[exit + 16], 0xC3);
    }

    #[cfg(windows)]
    #[test]
    fn applies_the_cave_then_the_jump_over_the_stock_bytes_only() {
        // An image of the two sites: the step and the int3 padding after it.
        let mut image = vec![0u8; CAVE + CAVE_LEN];
        image[STEP..STEP + STOCK_STEP.len()].copy_from_slice(&STOCK_STEP);
        image[CAVE..].fill(0xCC);
        let base = image.as_mut_ptr() as usize;
        // A different cave: both sites are checked before anything is written.
        image[CAVE + 10] = 0x90;
        assert_eq!(unsafe { apply(base, image.len()) }, Patched::Differs);
        assert_eq!(&image[STEP..STEP + STOCK_STEP.len()], &STOCK_STEP[..]);
        image[CAVE + 10] = 0xCC;
        // A different step: left alone too.
        image[STEP] = 0x90;
        assert_eq!(unsafe { apply(base, image.len()) }, Patched::Differs);
        assert_eq!(&image[CAVE..], &STOCK_CAVE[..]);
        image[STEP] = 0xFF;
        assert_eq!(unsafe { apply(base, image.len()) }, Patched::Done);
        assert_eq!(&image[STEP..STEP + 7], &step_code()[..]);
        assert_eq!(&image[CAVE..], &cave_code()[..]);
        // Ours now: applying again leaves it alone.
        assert_eq!(unsafe { apply(base, image.len()) }, Patched::Differs);
    }
}
