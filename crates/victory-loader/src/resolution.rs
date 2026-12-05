//! The title's output size, ultrawide aspect-ratio patch, and render scale
//! (`VICTORY_OUTPUT`, `VICTORY_ULTRAWIDE`, `VICTORY_RENDER_SCALE`,
//! `VICTORY_FFX_SCALE`, `VICTORY_UPSCALER`; each off without it): places in
//! the title's code/rodata changed at load, each compared byte for byte first
//! and left alone, said so, if it differs (another build of the title).
//!
//! What the title does (game_scarlett_master.exe 1.0.2.1, image offsets):
//!
//! - **Output size.** Its settings (`settings.xml` in its storage,
//!   `video/resolutionFullscreen`, 3840x2160 as a Series X wrote it; read
//!   into the live settings at +0x204/+0x208, the defaults' 1920x1080 at
//!   +0x5b37a20 overwritten) are applied by +0x22434a0: from +0x224352b it
//!   hands them to +0x2478130, the one writer of the screen size
//!   (+0xa9438cc/+0xa9438d0), and when the height changes calls +0xd8c3a0.
//!   The back buffers (+0x247ad10, by +0x501f4a0 and +0xcc2780) take that
//!   size through the copy +0x5eb24f0 makes (+0x75e6fe0). The display mode
//!   list it matches against is its own (+0x5a38910: 1280x720, 1664x936,
//!   1920x1080, 2560x1440, 3840x2160 at 60 Hz, table +0x615c0c0), not the
//!   DXGI output's, which is why `VICTORY_DISPLAY_MODE` changes nothing.
//!   Here that block becomes: write the size asked for into the settings
//!   (+0x204/+0x208), then the title's own else-path (screen size set,
//!   +0xd8c3a0 if the height changed). For resolutions outside the stock
//!   16:9 entries, slot 1 (`1664x936` at +0x615c0d0, referenced solely by
//!   +0x5a38a31) is replaced with `[width, height, 60, 1]` so mode matching
//!   (`+0x5c46eb0`) finds an exact match while keeping `3840x2160` (+0x615c100)
//!   intact for 4K capability checks and `fsr_4k.rs`. The back buffers' pool
//!   (64 MB on Series X, +0x247ad4a) is checked to be used up but for 2 MB
//!   (+0x247af25, an `int3`); for another size that check is jumped over, and
//!   for sizes above 4K pixels (e.g. 5120x2160) the pool is grown to 96 MB.
//! - **Ultrawide / true aspect ratio.** `+0x22434a0` already computes the true
//!   aspect ratio `width / height` into `DAT_14a943960` and `+0x1e0fb30` stores
//!   it into `deviceParams+0x1a8`, which feeds Hor+ perspective (`+0x51d15d0`:
//!   `tan(hfov/2) = aspect * tan(vfov/2)`). However, on first initialization
//!   `+0x5e131e0` calls `+0x0875aa0` (which copies true aspect into
//!   `DAT_148013340`) and then immediately overwrites `DAT_148013340` at
//!   `+0x5e13216` with a hardcoded 4:3 / 16:9 table (`+0x617c1f8`). NOP-ing
//!   that single 8-byte store preserves true Hor+ aspect ratio for 16:10, 21:9,
//!   and 32:9 displays.
//! - **UI scaling.** The title's `fwui` stylesheets and Scaleform movies are
//!   authored in 4K pixel coordinates (2160p reference height), so running at a
//!   lower output resolution (e.g. `1920x1080` or `2560x1440`) leaves HUD
//!   widgets anchored to the right corners but drawn oversized (`2x` at 1080p,
//!   `1.5x` at 1440p). `fwui` already propagates `rootElement+0x108`
//!   (`m_layoutScale`) end-to-end: `FUN_14530e230`/`FUN_14530e9a0` scale screen
//!   rects (feeding both C++ minimap NDC at `+0x23402d0` and hit-testing at
//!   `+0x2a2e130`), `FUN_140593b70` (`fwuiMovieElement::vtable[+0x1c0]`) feeds
//!   the Scaleform viewport & root `DisplayObject` scale matrix in
//!   `+0x530df70`/`+0x102d470`, and `+0x0593c00` divides child offsets by the
//!   cumulative scale to stay in local 4K units. Three coordinated patches make
//!   this work cleanly without double-scaling or layout desync:
//!   1. `+0x4f21be4` (`FUN_144f21b90`): for screen-space UIs (`rdi ==
//!      DAT_14999abb0`, leaving offscreen render-target UIs untouched), writes
//!      `scale = min(w/3840, h/2160)` to `root+0x108/+0x10c` and lays out into
//!      the virtual rect `(x/s, y/s, w/s, h/s)` at `root+0x1f8`.
//!   2. `+0x07bd072` (`FUN_1407bd050`, `fwuiRootElement::Measure`): NOPs the
//!      `call +0x07bd0a0` that otherwise resets `root+0x108/+0x10c` back to
//!      `(1.0, 1.0)` immediately after `FUN_144f21b90` on every Measure pass.
//!   3. `+0x05c6230` + `+0x05c63c5` (`FUN_1405c61a0`, `fwuiSafeZone` layout):
//!      for screen-space UIs (`r14 == DAT_14999abb0`), divides its queried
//!      `(w, h)` by `scale` and normalizes its internal scale factor to `1.0`
//!      so SafeZone containers lay out in virtual 4K space instead of
//!      double-scaling under `root+0x108`.
//! - **Render scale.** The upscaler the title picks (+0x7e93f0: 6, its own,
//!   except on Series S with a flag, 7, AMD FidelityFX) gives the render
//!   size from the output size (+0x7e92f0 → the upscaler's +0x50 method):
//!   its own (+0x7e9440) multiplies by a scale at +0x90 of it, set to 2/3 at
//!   +0x28f1e78 (so 2560x1440 for 4K, 1280x720 for 1080p);
//!   `VICTORY_RENDER_SCALE` replaces that constant (Series X; run res-4 at
//!   1.0). FidelityFX's (+0x28ef680, Series S) multiplies by 1.0 on Series X,
//!   2/3 on Series S; `VICTORY_FFX_SCALE` points its two loads at a constant
//!   in its padding (as pull request #53 did). That one is not safe: at 0.5
//!   on Series S (run res-6) FidelityFX's jitter phase count came back 0 and
//!   the title divided by it (+0x28f03e8) 49 s in.
//! - **Upscaler.** `VICTORY_UPSCALER=<kind>` makes the picker return
//!   `kind` (pull request #53): 6 the title's own, 7 FidelityFX.

use crate::frame_rate::Patched;

#[cfg(any(windows, test))]
mod ui_plane;

/// Stock modes left untouched when slot 1 (`1664x936`) is repurposed for a
/// custom or ultrawide resolution.
const KEPT_STOCK_MODES: [(u32, u32); 4] = [(1280, 720), (1920, 1080), (2560, 1440), (3840, 2160)];

/// Returns the primary desktop monitor's `(width, height)` on Windows (even-rounded).
#[cfg(windows)]
pub fn primary_monitor_size() -> Option<(u32, u32)> {
    use windows_sys::Win32::UI::WindowsAndMessaging::{GetSystemMetrics, SM_CXSCREEN, SM_CYSCREEN};
    // SAFETY: plain system metric queries.
    let (w, h) = unsafe { (GetSystemMetrics(SM_CXSCREEN), GetSystemMetrics(SM_CYSCREEN)) };
    if w >= 640 && h >= 360 {
        let w = (w as u32) & !1;
        let h = (h as u32) & !1;
        if (640..=7680).contains(&w) && (360..=4320).contains(&h) {
            return Some((w, h));
        }
    }
    None
}

#[cfg(not(windows))]
pub fn primary_monitor_size() -> Option<(u32, u32)> {
    None
}

/// True when `(w, h)` differs meaningfully from 16:9 (16:10, 21:9, 32:9, etc.).
pub fn is_non_16_9(w: u32, h: u32) -> bool {
    if w == 0 || h == 0 {
        return false;
    }
    let aspect = w as f64 / h as f64;
    (aspect - (16.0 / 9.0)).abs() > 0.02
}

/// `VICTORY_OUTPUT=<w>x<h>` or `native`/`auto`: any even resolution in
/// `640x360..=7680x4320` (16:9, 16:10, 21:9, 32:9, etc.). `None` if unset or invalid.
pub fn asked_output() -> Option<(u32, u32)> {
    let spec = std::env::var("VICTORY_OUTPUT").ok()?;
    let trimmed = spec.trim();
    if trimmed.is_empty() || trimmed == "0" {
        return None;
    }
    if trimmed.eq_ignore_ascii_case("native") || trimmed.eq_ignore_ascii_case("auto") {
        let size = primary_monitor_size();
        if size.is_none() {
            eprintln!("VIctory: VICTORY_OUTPUT={spec}: could not query primary monitor size");
        }
        return size;
    }
    let size = parse_output(trimmed);
    if size.is_none() {
        eprintln!(
            "VIctory: VICTORY_OUTPUT={spec}: expected WxH (even dimensions in 640x360..=7680x4320, e.g. 2560x1440, 3440x1440) or native"
        );
    }
    size
}

/// Parses an even `WxH` output resolution in `640x360..=7680x4320`.
pub fn parse_output(spec: &str) -> Option<(u32, u32)> {
    let (w, h) = spec.trim().split_once(['x', 'X'])?;
    let (w, h): (u32, u32) = (w.trim().parse().ok()?, h.trim().parse().ok()?);
    ((640..=7680).contains(&w) && (360..=4320).contains(&h) && w.is_multiple_of(2) && h.is_multiple_of(2))
        .then_some((w, h))
}

/// Whether `VICTORY_ULTRAWIDE=1` explicitly requests the true-aspect-ratio
/// patch (also enabled automatically whenever `VICTORY_OUTPUT` is non-16:9).
pub fn asked_ultrawide() -> bool {
    std::env::var("VICTORY_ULTRAWIDE")
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"))
}

/// `VICTORY_RENDER_SCALE=<s>`, 0.5 to 1.0 (0.5: half the output's width and
/// height): the title's own upscaler's scale (Series X; 2/3 without it).
/// Tested at 1.0 (run res-4); below 2/3 the title's largest render size
/// (+0x94, max(2/3, scale)) stays at 2/3. `None` if unset or out of range
/// (said why).
pub fn asked_render_scale() -> Option<f32> {
    let spec = std::env::var("VICTORY_RENDER_SCALE").ok()?;
    let scale = parse_render_scale(&spec);
    if scale.is_none() {
        eprintln!("VIctory: VICTORY_RENDER_SCALE={spec}: expected 0.5 to 1.0");
    }
    scale
}

pub fn parse_render_scale(spec: &str) -> Option<f32> {
    spec.trim().parse::<f32>().ok().filter(|s| (0.5..=1.0).contains(s))
}

/// `VICTORY_FFX_SCALE=<s>`, 0.5 to 1.0: FidelityFX's render scale (Series
/// S). Crashed at 0.5 (run res-6); see the module's notes.
pub fn asked_ffx_scale() -> Option<f32> {
    let spec = std::env::var("VICTORY_FFX_SCALE").ok()?;
    let scale = parse_render_scale(&spec);
    if scale.is_none() {
        eprintln!("VIctory: VICTORY_FFX_SCALE={spec}: expected 0.5 to 1.0");
    }
    scale
}

/// `VICTORY_UPSCALER=<kind>`: 6 (the title's own) or 7 (FidelityFX).
pub fn asked_upscaler() -> Option<u32> {
    let spec = std::env::var("VICTORY_UPSCALER").ok()?;
    let kind = spec.trim().parse::<u32>().ok().filter(|k| matches!(k, 6 | 7));
    if kind.is_none() {
        eprintln!("VIctory: VICTORY_UPSCALER={spec}: expected 6 (the title's own) or 7 (FidelityFX)");
    }
    kind
}

/// A place to change: its offset in the image and the bytes there
/// (compared first; the replacement is at most as long).
pub struct Site {
    pub at: usize,
    pub what: &'static str,
    pub bytes: &'static [u8],
}

/// The screen size setter, its screen height, and what +0x22434a0 calls when
/// the height changed.
pub const SET_SCREEN_SIZE: usize = 0x2478130;
pub const SCREEN_HEIGHT: usize = 0xa9438d0;
pub const HEIGHT_CHANGED: usize = 0xd8c3a0;

/// +0x22434a0 from +0x224352b to +0x2243568: the settings' size handed to
/// the screen size.
pub const OUTPUT: Site = Site {
    at: 0x224352b,
    what: "settings' output size applied",
    bytes: &[
        0x8b, 0x0d, 0x9b, 0x03, 0x70, 0x08, // mov ecx, [+0xa9438cc]
        0x8b, 0x86, 0x04, 0x02, 0x00, 0x00, // mov eax, [rsi+204h]
        0x39, 0xc1, 0x75, 0x0d, // cmp ecx, eax ; jne
        0x8b, 0x96, 0x08, 0x02, 0x00, 0x00, // mov edx, [rsi+208h]
        0xe8, 0xea, 0x4b, 0x23, 0x00, 0xeb, 0x20, // call +0x2478130 ; jmp +0x2243568
        0x8b, 0xbe, 0x08, 0x02, 0x00, 0x00, // mov edi, [rsi+208h]
        0x8b, 0x2d, 0x7c, 0x03, 0x70, 0x08, // mov ebp, [+0xa9438d0]
        0x89, 0xc1, 0x89, 0xfa, // mov ecx, eax ; mov edx, edi
        0xe8, 0xd3, 0x4b, 0x23, 0x00, // call +0x2478130
        0x39, 0xfd, 0x74, 0x07, 0xb1, 0x01, // cmp ebp, edi ; je ; mov cl, 1
        0xe8, 0x38, 0x8e, 0xb4, 0xfe, // call +0xd8c3a0
    ],
};

/// +0x247ad10, after the back buffers are made in their pool (64 MB on
/// Series X, 82 MB on Series S, from +0x247ad45): `int3` unless less than
/// 2 MB of the pool is left over. Sized for 3840x2160; at 1920x1080 49 MB
/// are left (run res-1 stopped here). With another output size the check
/// becomes a jump over the `int3`; the pool stays as large.
pub const POOL_CHECK: Site = Site {
    at: 0x247af25,
    what: "back buffer pool's left-over check",
    bytes: &[0x48, 0x3d, 0xff, 0xff, 0x1f, 0x00, 0x76, 0x01, 0xcc], // cmp rax, 1FFFFFh ; jbe +1 ; int3
};

/// What goes at [`POOL_CHECK`]: `jmp +1` in place of `jbe +1`.
pub fn pool_check_code() -> Vec<u8> {
    let mut c = POOL_CHECK.bytes[..8].to_vec();
    c[6] = 0xeb;
    c
}

/// `+0x247ad4a` inside `vic_CreateSwapChainBackBuffers`: `mov ecx, 0x04000000`
/// (Series X back-buffer pool = 64 MiB). Grown to 96 MiB for resolutions larger
/// than 4K pixels (such as `5120x2160` 5K2K ultrawide).
pub const POOL_SIZE: Site = Site {
    at: 0x247ad4a,
    what: "Series X back-buffer pool size",
    bytes: &[0xb9, 0x00, 0x00, 0x00, 0x04], // mov ecx, 0x04000000
};

/// What goes at [`POOL_SIZE`] for `bytes` (e.g. `0x0600_0000` = 96 MiB).
pub fn pool_size_code(bytes: u32) -> Vec<u8> {
    let mut c = vec![0xb9];
    c.extend(bytes.to_le_bytes());
    c
}

/// `+0x1d488b1` inside `FUN_141d488a0`: `mov esi, 0x2c60` (Series X transient
/// render-target alias pool = 11,360 × 64 KiB pages = 710 MiB, backed by the
/// compiled-in static page array `DAT_1475eaee0[16384]` spanning `0x20000`
/// bytes up to `DAT_14760aee0`). Resolutions wider/taller than 4K (such as
/// `5120x2160` 5K2K ultrawide, which needs ~803 MiB = `0x3236` pages) overflow
/// 710 MiB and trip `int3` at `+0x2473e88`. Growing to `0x4000` pages (1,024
/// MiB) uses the exact compiled capacity of `DAT_1475eaee0[16384]` with zero
/// out-of-bounds writes.
pub const RT_ALIAS_POOL: Site = Site {
    at: 0x1d488b1,
    what: "Series X render-target alias pool size",
    bytes: &[0xbe, 0x60, 0x2c, 0x00, 0x00], // mov esi, 0x2c60
};

/// What goes at [`RT_ALIAS_POOL`] for `pages` (64 KiB pages; max `0x4000` = 1024 MiB).
pub fn rt_alias_pool_code(pages: u32) -> Vec<u8> {
    let mut c = vec![0xbe];
    c.extend(pages.min(0x4000).to_le_bytes());
    c
}

/// Slot 1 (`1664x936 @ 60 Hz`) of the title's built-in 5-entry display mode
/// table (`+0x615c0c0`, read solely by `FUN_145a38910` at `+0x5a38a31`).
/// Repurposed for custom/ultrawide resolutions so `FUN_145c46eb0` finds an
/// exact mode match while leaving `3840x2160` (`+0x615c100`) untouched.
pub const CUSTOM_MODE: Site = Site {
    at: 0x615c0d0,
    what: "display mode table slot 1 (custom/ultrawide mode)",
    bytes: &[
        0x80, 0x06, 0x00, 0x00, // width = 1664
        0xa8, 0x03, 0x00, 0x00, // height = 936
        0x3c, 0x00, 0x00, 0x00, // refreshNum = 60
        0x01, 0x00, 0x00, 0x00, // refreshDen = 1
    ],
};

/// What goes at [`CUSTOM_MODE`] for `width` x `height` @ 60 Hz.
pub fn custom_mode_code(width: u32, height: u32) -> Vec<u8> {
    let mut c = Vec::with_capacity(16);
    c.extend(width.to_le_bytes());
    c.extend(height.to_le_bytes());
    c.extend(60u32.to_le_bytes());
    c.extend(1u32.to_le_bytes());
    c
}

/// `+0x5e13216` inside `FUN_145e131e0`: `vmovss [DAT_148013340], xmm0` —
/// overwrites the true `width / height` aspect ratio (just written by
/// `FUN_140875aa0`) with a hardcoded 4:3 / 16:9 float from `+0x617c1f8`.
/// NOP-ing this 8-byte store preserves true Hor+ aspect ratio for 16:10,
/// 21:9, and 32:9 ultrawide resolutions.
pub const ASPECT_SNAP: Site = Site {
    at: 0x5e13216,
    what: "ultrawide aspect-ratio snap (keep true width/height)",
    bytes: &[0xc5, 0xfa, 0x11, 0x05, 0x22, 0x01, 0x20, 0x02],
};

/// What goes at [`ASPECT_SNAP`]: 8 NOP bytes so `DAT_148013340` keeps true aspect.
pub fn aspect_snap_nop() -> Vec<u8> {
    vec![0x90; ASPECT_SNAP.bytes.len()]
}

/// Global screen-space UI viewport provider (`DAT_14999abb0`, vtable `0x14619bd70`).
/// Compared against `rdi` inside `FUN_144f21b90` so offscreen render-target UIs
/// with custom viewport providers are left unscaled.
pub const UI_SCREEN_PROVIDER: usize = 0x999abb0;

/// `+0x4f21be4..+0x4f21c45` inside `FUN_144f21b90` (`fwuiRootElement` viewport
/// rect update, called before every layout pass at `+0x0590c45` and on resize at
/// `+0x2a81bac`): converts `[left, top, right, bottom]` to floats and stores
/// `(x, y, w, h)` into `rootElement+0x1f8` via two trivial copy helpers.
pub const UI_SCALE: Site = Site {
    at: 0x4f21be4,
    what: "fwui root viewport scale",
    bytes: &[
        0x41, 0x8b, 0x04, 0x24, // mov eax, [r12] (bottom)
        0x41, 0x8b, 0x0e, // mov ecx, [r14] (top)
        0x45, 0x8b, 0x07, // mov r8d, [r15] (right)
        0x8b, 0x13, // mov edx, [rbx] (left)
        0x48, 0x8d, 0x7c, 0x24, 0x68, // lea rdi, [rsp+0x68]
        0x29, 0xc8, // sub eax, ecx
        0x41, 0x29, 0xd0, // sub r8d, edx
        0xc5, 0xfa, 0x2a, 0xc0, // vcvtsi2ss xmm0, xmm0, eax
        0xc4, 0xc1, 0x72, 0x2a, 0xc8, // vcvtsi2ss xmm1, xmm1, r8d
        0x4c, 0x8d, 0x44, 0x24, 0x48, // lea r8, [rsp+0x48]
        0xc4, 0xc1, 0x7a, 0x11, 0x08, // vmovss [r8], xmm1
        0xc4, 0xc1, 0x7a, 0x11, 0x40, 0x04, // vmovss [r8+4], xmm0
        0xc5, 0xea, 0x2a, 0xc1, // vcvtsi2ss xmm0, xmm2, ecx
        0x48, 0x89, 0xf9, // mov rcx, rdi
        0xc5, 0xea, 0x2a, 0xca, // vcvtsi2ss xmm1, xmm2, edx
        0x48, 0x8d, 0x54, 0x24, 0x50, // lea rdx, [rsp+0x50]
        0xc4, 0xe3, 0x71, 0x21, 0xc0, 0x10, // vinsertps xmm0, xmm1, xmm0, 0x10
        0xc5, 0xf8, 0x29, 0x02, // vmovaps [rdx], xmm0
        0xe8, 0x2e, 0x00, 0x00, 0x00, // call +0x4f21c60
        0x48, 0x81, 0xc6, 0xf8, 0x01, 0x00, 0x00, // add rsi, 0x1f8
        0x48, 0x89, 0xfa, // mov rdx, rdi
        0x48, 0x89, 0xf1, // mov rcx, rsi
        0xe8, 0x3c, 0x00, 0x00, 0x00, // call +0x4f21c80
        0x90, // nop
    ],
};

/// UI scale factor relative to the title's 4K (`3840x2160`) authored UI space.
///
/// Uses `min(w / 3840, h / 2160)` so 16:9 and ultrawide resolutions match 4K
/// vertical HUD proportions (`0.5` at 1080p, `2/3` at 1440p, `1.0` at 2160p /
/// 5120x2160) while narrower aspects (e.g. 16:10) never squeeze the virtual
/// canvas below 3840px wide. Returns `None` when `scale == 1.0`.
pub fn ui_scale_for_output(width: u32, height: u32) -> Option<f32> {
    let scale = (width as f32 / 3840.0).min(height as f32 / 2160.0);
    ((scale - 1.0).abs() > 1e-4).then_some(scale)
}

/// What goes at [`UI_SCALE`] for `scale` (using `provider_rel_target` as the
/// image offset of `DAT_14999abb0`, normally [`UI_SCREEN_PROVIDER`]).
pub fn ui_scale_code_with_target(scale: f32, provider_target: usize) -> Vec<u8> {
    let at = UI_SCALE.at;
    let inv_scale = 1.0f32 / scale;
    let mut c = Vec::with_capacity(UI_SCALE.bytes.len());
    // Load [left, top, w, h] from [rbx], [r14], [r15], [r12].
    c.extend([0x41, 0x8b, 0x04, 0x24]); // mov eax, [r12] (bottom)
    c.extend([0x41, 0x8b, 0x0e]); // mov ecx, [r14] (top)
    c.extend([0x45, 0x8b, 0x07]); // mov r8d, [r15] (right)
    c.extend([0x8b, 0x13]); // mov edx, [rbx] (left)
    c.extend([0x29, 0xc8]); // sub eax, ecx (h = bottom - top)
    c.extend([0x41, 0x29, 0xd0]); // sub r8d, edx (w = right - left)
    // Pack [left, top, w, h] into xmm0 and convert all 4 i32s to f32.
    c.extend([0xc5, 0xf9, 0x6e, 0xc2]); // vmovd xmm0, edx
    c.extend([0xc4, 0xe3, 0x79, 0x22, 0xc1, 0x01]); // vpinsrd xmm0, xmm0, ecx, 1
    c.extend([0xc4, 0xc3, 0x79, 0x22, 0xc0, 0x02]); // vpinsrd xmm0, xmm0, r8d, 2
    c.extend([0xc4, 0xe3, 0x79, 0x22, 0xc0, 0x03]); // vpinsrd xmm0, xmm0, eax, 3
    c.extend([0xc5, 0xf8, 0x5b, 0xc0]); // vcvtdq2ps xmm0, xmm0
    // Only scale screen-space UI (rdi == DAT_14999abb0).
    c.extend([0x48, 0x3b, 0x3d]); // cmp rdi, [rip + rel32]
    c.extend(rel(provider_target, at + c.len() + 4));
    let jne_disp_idx = c.len() + 1;
    c.extend([0x75, 0x00]); // jne skip_scale
    let scaled_start = c.len();
    // Write rootElement->m_layoutScale (+0x108, +0x10c) = (scale, scale).
    c.push(0xb8); // mov eax, scale_bits
    c.extend(scale.to_le_bytes());
    c.extend([0x89, 0x86, 0x08, 0x01, 0x00, 0x00]); // mov [rsi+0x108], eax
    c.extend([0x89, 0x86, 0x0c, 0x01, 0x00, 0x00]); // mov [rsi+0x10c], eax
    // Scale [left, top, w, h] by 1/scale into virtual 2160p-referenced units.
    c.push(0xb8); // mov eax, inv_scale_bits
    c.extend(inv_scale.to_le_bytes());
    c.extend([0xc5, 0xf9, 0x6e, 0xc8]); // vmovd xmm1, eax
    c.extend([0xc5, 0xf9, 0x70, 0xc9, 0x00]); // vpshufd xmm1, xmm1, 0
    c.extend([0xc5, 0xf8, 0x59, 0xc1]); // vmulps xmm0, xmm0, xmm1
    // skip_scale:
    c[jne_disp_idx] = (c.len() - scaled_start) as u8;
    // Store [left, top, w, h] to rootElement+0x1f8 (unaligned: +0x1f8 is 8-byte aligned).
    c.extend([0xc5, 0xf8, 0x11, 0x86, 0xf8, 0x01, 0x00, 0x00]); // vmovups [rsi+0x1f8], xmm0
    assert!(c.len() <= UI_SCALE.bytes.len());
    c.resize(UI_SCALE.bytes.len(), 0x90);
    c
}

/// What goes at [`UI_SCALE`] for `scale` against [`UI_SCREEN_PROVIDER`].
pub fn ui_scale_code(scale: f32) -> Vec<u8> {
    ui_scale_code_with_target(scale, UI_SCREEN_PROVIDER)
}

/// `+0x07bd072` inside `FUN_1407bd050` (`fwuiRootElement::Measure`, referenced
/// solely by `fwuiRootElement::vtable[+0x130]` at `+0x6310d00`): `call +0x07bd0a0`
/// resets `rootElement->m_layoutScale` (`+0x108/+0x10c`) back to `(1.0, 1.0)`
/// immediately after `FUN_144f21b90` sets it. NOP-ing this 5-byte call preserves
/// the root scale set by [`UI_SCALE`] (while offscreen roots keep their
/// constructor default `(1.0, 1.0)`).
pub const UI_ROOT_MEASURE_SCALE_RESET: Site = Site {
    at: 0x7bd072,
    what: "fwui root measure layout-scale reset",
    bytes: &[0xe8, 0x29, 0x00, 0x00, 0x00], // call +0x7bd0a0
};

/// What goes at [`UI_ROOT_MEASURE_SCALE_RESET`]: 5 NOP bytes.
pub fn ui_root_measure_scale_reset_nop() -> Vec<u8> {
    vec![0x90; UI_ROOT_MEASURE_SCALE_RESET.bytes.len()]
}

/// `.rdata` float constants read by `FUN_1405c61a0` (`fwuiSafeZone` layout).
pub const UI_INV_3840: usize = 0x615a600;
pub const UI_INV_2160: usize = 0x615a604;
pub const UI_HALF_F32: usize = 0x5fc6edc;

/// `+0x05c63c5..+0x05c63d0` (11 bytes of `int3` padding at the tail of
/// `FUN_1405c61a0`): holds the 11-byte helper called by [`UI_SAFEZONE_SCALE`]
/// (`vdivss xmm8, xmm8, xmm10 ; vdivss xmm9, xmm9, xmm10 ; ret`).
pub const UI_SAFEZONE_HELPER: Site = Site {
    at: 0x5c63c5,
    what: "fwui safezone virtual-size helper",
    bytes: &[0xcc; 11],
};

/// What goes at [`UI_SAFEZONE_HELPER`].
pub fn ui_safezone_helper_code() -> Vec<u8> {
    vec![
        0xc4, 0x41, 0x3a, 0x5e, 0xc2, // vdivss xmm8, xmm8, xmm10
        0xc4, 0x41, 0x32, 0x5e, 0xca, // vdivss xmm9, xmm9, xmm10
        0xc3, // ret
    ]
}

/// `+0x05c6230..+0x05c6291` inside `FUN_1405c61a0` (`fwuiSafeZone` layout):
/// converts `(ebx=w, eax=h)` to floats, computes `scale = min(w/3840, h/2160)`,
/// and derives safe-zone margins/dimensions. Under [`UI_SCALE`], screen-space
/// SafeZone containers (`r14 == DAT_14999abb0`) must lay out in virtual 4K space
/// `(w/scale, h/scale)` with internal scale `1.0` so `root+0x108` does not
/// double-scale them.
pub const UI_SAFEZONE_SCALE: Site = Site {
    at: 0x5c6230,
    what: "fwui safezone layout scale",
    bytes: &[
        0x89, 0xd9, // mov ecx, ebx
        0x89, 0xc0, // mov eax, eax
        0xc5, 0x7a, 0x10, 0x1d, 0xa0, 0x0c, 0xa0, 0x05, // vmovss xmm11, [+0x5fc6edc] (0.5f)
        0x31, 0xdb, // xor ebx, ebx
        0x4c, 0x8d, 0x74, 0x24, 0x20, // lea r14, [rsp+0x20]
        0xc4, 0x61, 0xfa, 0x2a, 0xc8, // vcvtsi2ss xmm9, xmm0, rax
        0xc4, 0x61, 0xfa, 0x2a, 0xc1, // vcvtsi2ss xmm8, xmm0, rcx
        0xc5, 0xba, 0x59, 0x05, 0xab, 0x43, 0xb9, 0x05, // vmulss xmm0, xmm8, [+0x615a600] (1/3840)
        0xc5, 0xb2, 0x59, 0x0d, 0xa7, 0x43, 0xb9, 0x05, // vmulss xmm1, xmm9, [+0x615a604] (1/2160)
        0xc5, 0x7a, 0x5d, 0xd1, // vminss xmm10, xmm0, xmm1
        0xc5, 0xfa, 0x10, 0x05, 0x6f, 0x0c, 0xa0, 0x05, // vmovss xmm0, [+0x5fc6ed8] (1.0f)
        0xc5, 0xfa, 0x5c, 0x8f, 0xf0, 0x01, 0x00, 0x00, // vsubss xmm1, xmm0, [rdi+0x1f0]
        0xc5, 0xfa, 0x5c, 0x87, 0xf4, 0x01, 0x00, 0x00, // vsubss xmm0, xmm0, [rdi+0x1f4]
        0xc5, 0xba, 0x59, 0xc9, // vmulss xmm1, xmm8, xmm1
        0xc5, 0xb2, 0x59, 0xc0, // vmulss xmm0, xmm9, xmm0
        0xc5, 0x22, 0x59, 0xe1, // vmulss xmm12, xmm11, xmm1
        0xc5, 0x22, 0x59, 0xe8, // vmulss xmm13, xmm11, xmm0
        0xc5, 0x3a, 0x5c, 0xf1, // vsubss xmm14, xmm8, xmm1
        0xc5, 0x32, 0x5c, 0xf8, // vsubss xmm15, xmm9, xmm0
    ],
};

/// What goes at [`UI_SAFEZONE_SCALE`] for the given RIP-relative target offsets.
pub fn ui_safezone_scale_code_with_targets(
    provider_target: usize,
    helper_target: usize,
    inv_3840_target: usize,
    inv_2160_target: usize,
    half_target: usize,
) -> Vec<u8> {
    let at = UI_SAFEZONE_SCALE.at;
    let mut c = Vec::with_capacity(UI_SAFEZONE_SCALE.bytes.len());
    // Convert (ebx=w, eax=h) -> (xmm8, xmm9) and compute xmm10 = min(w/3840, h/2160).
    c.extend([0xc5, 0x7a, 0x2a, 0xc3]); // vcvtsi2ss xmm8, xmm0, ebx
    c.extend([0xc5, 0x7a, 0x2a, 0xc8]); // vcvtsi2ss xmm9, xmm0, eax
    c.extend([0xc5, 0xba, 0x59, 0x05]); // vmulss xmm0, xmm8, [rip + rel32] (1/3840)
    c.extend(rel(inv_3840_target, at + c.len() + 4));
    c.extend([0xc5, 0xb2, 0x59, 0x0d]); // vmulss xmm1, xmm9, [rip + rel32] (1/2160)
    c.extend(rel(inv_2160_target, at + c.len() + 4));
    c.extend([0xc5, 0x7a, 0x5d, 0xd1]); // vminss xmm10, xmm0, xmm1
    // Only normalize screen-space UI (r14 == DAT_14999abb0).
    c.extend([0x4c, 0x3b, 0x35]); // cmp r14, [rip + rel32]
    c.extend(rel(provider_target, at + c.len() + 4));
    let jne_disp_idx = c.len() + 1;
    c.extend([0x75, 0x00]); // jne skip_scale
    let scaled_start = c.len();
    c.push(0xe8); // call ui_safezone_helper (xmm8 /= xmm10; xmm9 /= xmm10)
    c.extend(rel(helper_target, at + c.len() + 4));
    c.extend([0xc4, 0x41, 0x2a, 0x5e, 0xd2]); // vdivss xmm10, xmm10, xmm10 (1.0f)
    // skip_scale:
    c[jne_disp_idx] = (c.len() - scaled_start) as u8;
    // Derive safe-zone dimensions and half-margins directly from [rdi+0x1f0/+0x1f4].
    c.extend([0xc5, 0x7a, 0x10, 0x1d]); // vmovss xmm11, [rip + rel32] (0.5f)
    c.extend(rel(half_target, at + c.len() + 4));
    c.extend([0xc5, 0x3a, 0x59, 0xb7, 0xf0, 0x01, 0x00, 0x00]); // vmulss xmm14, xmm8, [rdi+0x1f0]
    c.extend([0xc5, 0x32, 0x59, 0xbf, 0xf4, 0x01, 0x00, 0x00]); // vmulss xmm15, xmm9, [rdi+0x1f4]
    c.extend([0xc4, 0xc1, 0x3a, 0x5c, 0xce]); // vsubss xmm1, xmm8, xmm14
    c.extend([0xc4, 0xc1, 0x32, 0x5c, 0xc7]); // vsubss xmm0, xmm9, xmm15
    c.extend([0xc5, 0x22, 0x59, 0xe1]); // vmulss xmm12, xmm11, xmm1
    c.extend([0xc5, 0x22, 0x59, 0xe8]); // vmulss xmm13, xmm11, xmm0
    c.extend([0x31, 0xdb]); // xor ebx, ebx
    c.extend([0x4c, 0x8d, 0x74, 0x24, 0x20]); // lea r14, [rsp+0x20]
    assert!(c.len() <= UI_SAFEZONE_SCALE.bytes.len());
    c.resize(UI_SAFEZONE_SCALE.bytes.len(), 0x90);
    c
}

/// What goes at [`UI_SAFEZONE_SCALE`] against the retail image's targets.
pub fn ui_safezone_scale_code() -> Vec<u8> {
    ui_safezone_scale_code_with_targets(
        UI_SCREEN_PROVIDER,
        UI_SAFEZONE_HELPER.at,
        UI_INV_3840,
        UI_INV_2160,
        UI_HALF_F32,
    )
}

/// Pause-map cursor setter helper (`FUN_1423247b0`), called by `FUN_1423246d0`
/// to write `m_cursorX` (`+0x140`) and `m_cursorY` (`+0x144`) and notify `fwui`
/// data bindings.
pub const MAP_CURSOR_SET_PROP: usize = 0x23247b0;

/// `+0x2324330..+0x2324380` (`FUN_142324330` + trailing `int3` padding, 80 B):
/// originally divides `*(this + 0x140)` by physical `(W, H)` to recover
/// normalized cursor coordinates, which `FUN_1423246d0` already stores at
/// `this + 0xa8`. Replaced with a 11-byte copy from `[rcx + 0xa8]`, two leaf
/// helpers (`+0x0b` for `rsi`, `+0x15` for `rdi`) that compute physical pixel
/// coordinates `[reg + 0xa8] * (W, H)` into `xmm0`, and 16-byte-aligned
/// `[W, H, 0, 0]` at `+0x40`.
pub const MAP_CURSOR_NORM: Site = Site {
    at: 0x2324330,
    what: "pause-map cursor normalized getter and physical helpers",
    bytes: &[
        0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x30, 0x48, 0x89, 0xcf, 0x48, 0x8b, 0x49, 0x30, 0x48, 0x89,
        0xd6, 0xe8, 0x7a, 0x00, 0x00, 0x00, 0x48, 0x8d, 0x5c, 0x24, 0x28, 0x48, 0x89, 0xc1, 0x48, 0x89,
        0xda, 0xe8, 0xea, 0x64, 0xfb, 0xff, 0xc5, 0xfb, 0x10, 0x87, 0x40, 0x01, 0x00, 0x00, 0xc5, 0xfb,
        0x10, 0x0b, 0xc5, 0xf8, 0x5e, 0xc1, 0xc5, 0xf8, 0x13, 0x06, 0x48, 0x83, 0xc4, 0x30, 0x5b, 0x5f,
        0x5e, 0xc3, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc,
    ],
};

pub const MAP_CURSOR_RSI_HELPER_OFF: usize = 0x0b;
pub const MAP_CURSOR_RDI_HELPER_OFF: usize = 0x15;
pub const MAP_CURSOR_RCX_XMM6_HELPER_OFF: usize = 0x26;
pub const MAP_CURSOR_DATA_WH_OFF: usize = 0x40;

/// `+0x2324770..+0x23247b0` (`FUN_142324770` + trailing `int3` padding, 64 B):
/// converts normalized cursor coordinates `*r8` to physical pixels `*rdx`.
/// Replaced with an 18-byte multiply against `[W, H]`, a 30-byte `px_to_ui`
/// helper at `+0x12` that maps physical `[rbx]` into centered `3840x2160`
/// `fwuiSafeZone`-local coordinates at `[rbx - 8]` (returning `ux` in `xmm1`),
/// and 16-byte-aligned `[inv_scale, inv_scale, off_x, off_y]` at `+0x30`.
pub const MAP_CURSOR_NORM_TO_PX: Site = Site {
    at: 0x2324770,
    what: "pause-map cursor norm-to-px and safezone UI transform",
    bytes: &[
        0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x30, 0x4c, 0x89, 0xc6, 0x48, 0x89, 0xd7, 0xe8, 0x3e, 0xfc,
        0xff, 0xff, 0x48, 0x8d, 0x5c, 0x24, 0x28, 0x48, 0x89, 0xc1, 0x48, 0x89, 0xda, 0xe8, 0xae, 0x60,
        0xfb, 0xff, 0xc5, 0xfb, 0x10, 0x06, 0xc5, 0xfb, 0x10, 0x0b, 0xc5, 0xf0, 0x59, 0xc0, 0xc5, 0xf8,
        0x13, 0x07, 0x48, 0x83, 0xc4, 0x30, 0x5b, 0x5f, 0x5e, 0xc3, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc,
    ],
};

pub const MAP_CURSOR_PX_TO_UI_OFF: usize = 0x12;

/// `+0x2324701..+0x2324725` inside `FUN_1423246d0`: writes `m_cursorX/+0x140`
/// and `m_cursorY/+0x144` via `FUN_1423247b0`. Patched to convert physical
/// `[rbx]` into `fwuiSafeZone`-local coordinates before publishing to the UI.
pub const MAP_CURSOR_SET_UI: Site = Site {
    at: 0x2324701,
    what: "pause-map cursor UI binding transform",
    bytes: &[
        0xc5, 0xfa, 0x10, 0x0b, // vmovss xmm1, [rbx]
        0x48, 0x8d, 0xb7, 0x40, 0x01, 0x00, 0x00, // lea rsi, [rdi+0x140]
        0x48, 0x89, 0xf1, // mov rcx, rsi
        0xe8, 0x9c, 0x00, 0x00, 0x00, // call +0x23247b0
        0xc5, 0xfa, 0x10, 0x4b, 0x04, // vmovss xmm1, [rbx+4]
        0x48, 0x8d, 0x8f, 0x44, 0x01, 0x00, 0x00, // lea rcx, [rdi+0x144]
        0xe8, 0x8b, 0x00, 0x00, 0x00, // call +0x23247b0
    ],
};

/// `+0x232474a` inside `FUN_1423246d0`: passes cursor position to
/// `FUN_142a7ebe0` (`map + 0x19a48`). Changed from `[rsi]` (UI coords) to
/// `[rbx]` (physical pixels already on the stack).
pub const MAP_CURSOR_PASS_PHYS: Site = Site {
    at: 0x232474a,
    what: "pause-map cursor physical handoff to map instance",
    bytes: &[0xc5, 0xfb, 0x10, 0x06], // vmovsd xmm0, [rsi]
};

/// `+0x23240fa` inside `FUN_1423240d0`: reads cursor position for blip click /
/// pan start. Patched to compute physical `[rdi + 0xa8] * (W, H)`.
pub const MAP_CURSOR_GET_PHYS: Site = Site {
    at: 0x23240fa,
    what: "pause-map cursor physical getter",
    bytes: &[0xc5, 0xfb, 0x10, 0x87, 0x40, 0x01, 0x00, 0x00], // vmovsd xmm0, [rdi+0x140]
};

/// `+0x2324f1d` inside `FUN_142324f00`: reads cursor position for screen-to-
/// world unproject (street/zone name, waypoint, marker). Patched to compute
/// physical `[rdi + 0xa8] * (W, H)`.
pub const MAP_CURSOR_UNPROJECT_PHYS: Site = Site {
    at: 0x2324f1d,
    what: "pause-map cursor physical unproject",
    bytes: &[0xc5, 0xfb, 0x10, 0x87, 0x40, 0x01, 0x00, 0x00], // vmovsd xmm0, [rdi+0x140]
};

/// `+0x2322fec` inside `FUN_142322ea0`: reads cursor position for per-frame
/// blip hover picking (`FUN_142324d50`). Patched to compute physical
/// `[rsi + 0xa8] * (W, H)`.
pub const MAP_CURSOR_HOVER_PHYS: Site = Site {
    at: 0x2322fec,
    what: "pause-map cursor physical hover",
    bytes: &[0xc5, 0xfb, 0x10, 0x86, 0x40, 0x01, 0x00, 0x00], // vmovsd xmm0, [rsi+0x140]
};

/// `+0x232415d` inside `FUN_142324150`: reads cursor position into `xmm6`
/// when clicking the map to place or toggle a waypoint/marker (`FUN_1422da890`).
/// Patched to compute physical `[rcx + 0xa8] * (W, H)` into `xmm6`.
pub const MAP_CURSOR_MARKER_PHYS: Site = Site {
    at: 0x232415d,
    what: "pause-map cursor physical marker click",
    bytes: &[0xc5, 0xfb, 0x10, 0xb1, 0x40, 0x01, 0x00, 0x00], // vmovsd xmm6, [rcx+0x140]
};

/// Affine transform `(inv_scale, off_x, off_y)` mapping physical map pixel
/// coordinates `(px, py)` into the centered `3840x2160` `fwuiSafeZone` local
/// coordinates `(ux, uy) = (px * inv_scale + off_x, py * inv_scale + off_y)`
/// bound to the pause-menu map center reticle.
///
/// Returns `None` when the transform is the identity (`3840x2160`).
pub fn map_cursor_ui_transform(width: u32, height: u32) -> Option<(f32, f32, f32)> {
    let scale = ui_scale_for_output(width, height).unwrap_or(1.0);
    let inv_scale = 1.0f32 / scale;
    let off_x = 1920.0 - (width as f32) * 0.5 * inv_scale;
    let off_y = 1080.0 - (height as f32) * 0.5 * inv_scale;
    if (inv_scale - 1.0).abs() <= 1e-4 && off_x.abs() <= 1e-2 && off_y.abs() <= 1e-2 {
        return None;
    }
    Some((inv_scale, off_x, off_y))
}

/// Code for [`MAP_CURSOR_NORM`] (`+0x2324330`, 80 bytes).
pub fn map_cursor_norm_code(width: u32, height: u32) -> Vec<u8> {
    let at = MAP_CURSOR_NORM.at;
    let data_wh = at + MAP_CURSOR_DATA_WH_OFF;
    let mut c = Vec::with_capacity(MAP_CURSOR_NORM.bytes.len());
    // +0x00: FUN_142324330(rcx=this, rdx=out_norm) -> *rdx = *(rcx + 0xa8)
    c.extend([0x48, 0x8b, 0x81, 0xa8, 0x00, 0x00, 0x00]); // mov rax, [rcx+0xa8]
    c.extend([0x48, 0x89, 0x02]); // mov [rdx], rax
    c.push(0xc3); // ret
    assert_eq!(c.len(), MAP_CURSOR_RSI_HELPER_OFF);
    // +0x0b: helper_rsi_phys: xmm0 = [rsi+0xa8] * (W, H)
    c.extend([0xc5, 0xfb, 0x10, 0x86, 0xa8, 0x00, 0x00, 0x00]); // vmovsd xmm0, [rsi+0xa8]
    c.extend([0xeb, 0x08]); // jmp +8 (skip helper_rdi_phys load)
    assert_eq!(c.len(), MAP_CURSOR_RDI_HELPER_OFF);
    // +0x15: helper_rdi_phys: xmm0 = [rdi+0xa8] * (W, H)
    c.extend([0xc5, 0xfb, 0x10, 0x87, 0xa8, 0x00, 0x00, 0x00]); // vmovsd xmm0, [rdi+0xa8]
    c.extend([0xc5, 0xf8, 0x59, 0x05]); // vmulps xmm0, xmm0, [rip+data_wh]
    c.extend(rel(data_wh, at + c.len() + 4));
    c.push(0xc3); // ret
    assert_eq!(c.len(), MAP_CURSOR_RCX_XMM6_HELPER_OFF);
    // +0x26: helper_rcx_xmm6_phys: xmm6 = [rcx+0xa8] * (W, H) (lanes 2..3 zeroed)
    c.extend([0xc5, 0xfb, 0x10, 0xb1, 0xa8, 0x00, 0x00, 0x00]); // vmovsd xmm6, [rcx+0xa8]
    c.extend([0xc5, 0xc8, 0x59, 0x35]); // vmulps xmm6, xmm6, [rip+data_wh]
    c.extend(rel(data_wh, at + c.len() + 4));
    c.push(0xc3); // ret
    assert!(c.len() <= MAP_CURSOR_DATA_WH_OFF);
    c.resize(MAP_CURSOR_DATA_WH_OFF, 0xcc);
    c.extend((width as f32).to_le_bytes());
    c.extend((height as f32).to_le_bytes());
    c.extend(0.0f32.to_le_bytes());
    c.extend(0.0f32.to_le_bytes());
    assert_eq!(c.len(), MAP_CURSOR_NORM.bytes.len());
    c
}

/// Code for [`MAP_CURSOR_NORM_TO_PX`] (`+0x2324770`, 64 bytes) against the
/// given `data_wh_target` (normally `MAP_CURSOR_NORM.at + MAP_CURSOR_DATA_WH_OFF`).
pub fn map_cursor_norm_to_px_code_with_target(
    inv_scale: f32,
    off_x: f32,
    off_y: f32,
    data_wh_target: usize,
) -> Vec<u8> {
    let at = MAP_CURSOR_NORM_TO_PX.at;
    let data_scale = at + 0x30;
    let data_off = at + 0x38;
    let mut c = Vec::with_capacity(MAP_CURSOR_NORM_TO_PX.bytes.len());
    // +0x00: FUN_142324770(rcx, rdx=out_px, r8=in_norm) -> *rdx = *r8 * (W, H)
    c.extend([0xc4, 0xc1, 0x7b, 0x10, 0x00]); // vmovsd xmm0, [r8]
    c.extend([0xc5, 0xf8, 0x59, 0x05]); // vmulps xmm0, xmm0, [rip+data_wh_target]
    c.extend(rel(data_wh_target, at + c.len() + 4));
    c.extend([0xc5, 0xfb, 0x11, 0x02]); // vmovsd [rdx], xmm0
    c.push(0xc3); // ret
    assert_eq!(c.len(), MAP_CURSOR_PX_TO_UI_OFF);
    // +0x12: helper_px_to_ui: [rbx-8] = [rbx] * inv_scale + (off_x, off_y), xmm1[0] = ux
    c.extend([0xc5, 0xfb, 0x10, 0x0b]); // vmovsd xmm1, [rbx]
    c.extend([0xc5, 0xf0, 0x59, 0x0d]); // vmulps xmm1, xmm1, [rip+data_scale]
    c.extend(rel(data_scale, at + c.len() + 4));
    c.extend([0xc5, 0xfb, 0x10, 0x15]); // vmovsd xmm2, [rip+data_off]
    c.extend(rel(data_off, at + c.len() + 4));
    c.extend([0xc5, 0xf0, 0x58, 0xca]); // vaddps xmm1, xmm1, xmm2
    c.extend([0xc5, 0xfb, 0x11, 0x4b, 0xf8]); // vmovsd [rbx-8], xmm1
    c.push(0xc3); // ret
    assert_eq!(c.len(), 0x30);
    c.extend(inv_scale.to_le_bytes());
    c.extend(inv_scale.to_le_bytes());
    c.extend(off_x.to_le_bytes());
    c.extend(off_y.to_le_bytes());
    assert_eq!(c.len(), MAP_CURSOR_NORM_TO_PX.bytes.len());
    c
}

/// Code for [`MAP_CURSOR_NORM_TO_PX`] against the retail image's targets.
pub fn map_cursor_norm_to_px_code(inv_scale: f32, off_x: f32, off_y: f32) -> Vec<u8> {
    map_cursor_norm_to_px_code_with_target(inv_scale, off_x, off_y, MAP_CURSOR_NORM.at + MAP_CURSOR_DATA_WH_OFF)
}

/// Code for [`MAP_CURSOR_SET_UI`] (`+0x2324701`, 36 bytes) with custom targets.
pub fn map_cursor_set_ui_code_with_targets(px_to_ui_target: usize, set_prop_target: usize) -> Vec<u8> {
    let at = MAP_CURSOR_SET_UI.at;
    let mut c = Vec::with_capacity(MAP_CURSOR_SET_UI.bytes.len());
    c.push(0xe8); // call helper_px_to_ui
    c.extend(rel(px_to_ui_target, at + c.len() + 4));
    c.extend([0x48, 0x8d, 0xb7, 0x40, 0x01, 0x00, 0x00]); // lea rsi, [rdi+0x140]
    c.extend([0x48, 0x89, 0xf1]); // mov rcx, rsi
    c.push(0xe8); // call FUN_1423247b0 (m_cursorX)
    c.extend(rel(set_prop_target, at + c.len() + 4));
    c.extend([0xc5, 0xfa, 0x10, 0x4b, 0xfc]); // vmovss xmm1, [rbx-4]
    c.extend([0x48, 0x8d, 0x4e, 0x04]); // lea rcx, [rsi+4]
    c.push(0xe8); // call FUN_1423247b0 (m_cursorY)
    c.extend(rel(set_prop_target, at + c.len() + 4));
    assert!(c.len() <= MAP_CURSOR_SET_UI.bytes.len());
    c.resize(MAP_CURSOR_SET_UI.bytes.len(), 0x90);
    c
}

/// Code for [`MAP_CURSOR_SET_UI`] against the retail image's targets.
pub fn map_cursor_set_ui_code() -> Vec<u8> {
    map_cursor_set_ui_code_with_targets(MAP_CURSOR_NORM_TO_PX.at + MAP_CURSOR_PX_TO_UI_OFF, MAP_CURSOR_SET_PROP)
}

/// Code for [`MAP_CURSOR_PASS_PHYS`]: `vmovsd xmm0, qword ptr [rbx]`.
pub fn map_cursor_pass_phys_code() -> Vec<u8> {
    vec![0xc5, 0xfb, 0x10, 0x03]
}

/// 8-byte `call target ; nop ; nop ; nop` patch for the physical cursor readers.
pub fn map_cursor_call_phys_code(site_at: usize, helper_target: usize) -> Vec<u8> {
    let mut c = Vec::with_capacity(8);
    c.push(0xe8);
    c.extend(rel(helper_target, site_at + 5));
    c.extend([0x90, 0x90, 0x90]);
    c
}

/// The title's own upscaler, its method +0x28f1e70: `mov dword [rcx+90h],
/// 2/3` (the scale +0x7e9440 renders at).
pub const OWN_SCALE: Site = Site {
    at: 0x28f1e78,
    what: "the title's own upscaler's render scale",
    bytes: &[0xc7, 0x81, 0x90, 0x00, 0x00, 0x00, 0xab, 0xaa, 0x2a, 0x3f],
};

/// FidelityFX's render size method, +0x28ef680, and its padding: the scale
/// is 1.0 (+0x5fc6ed8) or, on Series S, 2/3 (+0x615d95c), loaded at +0x28
/// and +0x32.
pub const FFX_SCALE: Site = Site {
    at: 0x28ef680,
    what: "FidelityFX's render scale",
    bytes: &[
        0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x28, 0x44, 0x89, 0xcb, 0x4c, 0x89, 0xc6, 0x48, 0x89, 0xd7, 0x49, 0x89,
        0xce, 0xe8, 0xa6, 0x5a, 0x78, 0xfd, 0x0f, 0xb6, 0xc0, 0x41, 0x89, 0x86, 0x90, 0x00, 0x00, 0x00, 0x84, 0xc0, 0x75, 0x0a,
        0xc5, 0xfa, 0x10, 0x05, 0x28, 0x78, 0x6d, 0x03, 0xeb, 0x08, 0xc5, 0xfa, 0x10, 0x05, 0xa2, 0xe2, 0x86, 0x03, 0xc5, 0xf2,
        0x2a, 0x54, 0x24, 0x70, 0xc5, 0xf2, 0x2a, 0xcb, 0xc5, 0xfa, 0x59, 0xc9, 0xc5, 0xfa, 0x2c, 0xc1, 0x89, 0x07, 0xc5, 0xfa,
        0x59, 0xc2, 0xc5, 0xfa, 0x2c, 0xc0, 0x89, 0x06, 0x48, 0x83, 0xc4, 0x28, 0x5b, 0x5f, 0x5e, 0x41, 0x5e, 0xc3, 0xcc, 0xcc,
        0xcc, 0xcc, 0xcc, 0xcc,
    ],
};

/// The upscaler picker, +0x7e93f0, to its first `ret`.
pub const PICKER: Site = Site {
    at: 0x7e93f0,
    what: "upscaler picker",
    bytes: &[
        0x48, 0x83, 0xec, 0x28, 0x80, 0x3d, 0x6d, 0xf0, 0x3a, 0x07, 0x00, 0x75, 0x09, 0x83, 0x3d, 0x68, 0xf0, 0x3a, 0x07, 0x00,
        0x74, 0x28, 0xe8, 0x35, 0xbd, 0x88, 0xff, 0x8a, 0x0d, 0x5b, 0xf0, 0x3a, 0x07, 0x80, 0xe1, 0x40, 0x80, 0xf9, 0x01, 0xb9,
        0x07, 0x00, 0x00, 0x00, 0x83, 0xd9, 0x00, 0x84, 0xc0, 0xb8, 0x06, 0x00, 0x00, 0x00, 0x0f, 0x45, 0xc1, 0x48, 0x83, 0xc4,
        0x28, 0xc3,
    ],
};

/// `rel32` from the end of an instruction at image offset `next` to `to`.
fn rel(to: usize, next: usize) -> [u8; 4] {
    ((to as i64 - next as i64) as i32).to_le_bytes()
}

/// What goes at [`OUTPUT`] for `width` x `height` (the same length).
pub fn output_code(width: u32, height: u32) -> Vec<u8> {
    let at = OUTPUT.at;
    let mut c = Vec::with_capacity(OUTPUT.bytes.len());
    c.push(0xb8); // mov eax, width
    c.extend(width.to_le_bytes());
    c.extend([0x89, 0x86, 0x04, 0x02, 0x00, 0x00]); // mov [rsi+204h], eax
    c.push(0xbf); // mov edi, height
    c.extend(height.to_le_bytes());
    c.extend([0x89, 0xbe, 0x08, 0x02, 0x00, 0x00]); // mov [rsi+208h], edi
    c.extend([0x8b, 0x2d]); // mov ebp, [screen height]
    c.extend(rel(SCREEN_HEIGHT, at + c.len() + 4));
    c.extend([0x89, 0xc1, 0x89, 0xfa]); // mov ecx, eax ; mov edx, edi
    c.push(0xe8); // call the setter
    c.extend(rel(SET_SCREEN_SIZE, at + c.len() + 4));
    let end = OUTPUT.bytes.len();
    c.extend([0x39, 0xfd, 0x74, (end - (c.len() + 4)) as u8]); // cmp ebp, edi ; je end
    c.extend([0xb1, 0x01, 0xe8]); // mov cl, 1 ; call
    c.extend(rel(HEIGHT_CHANGED, at + c.len() + 4));
    c.extend([0xeb, (end - (c.len() + 2)) as u8]); // jmp end
    c.resize(end, 0xcc);
    c
}

/// What goes at [`OWN_SCALE`] for `scale`.
pub fn own_scale_code(scale: f32) -> Vec<u8> {
    let mut c = OWN_SCALE.bytes[..6].to_vec();
    c.extend(scale.to_le_bytes());
    c
}

/// What goes at [`FFX_SCALE`] for `scale`: both loads read `scale`, written
/// into the padding at +0x64.
pub fn ffx_scale_code(scale: f32) -> Vec<u8> {
    const LOADS: [usize; 2] = [0x28, 0x32];
    const SLOT: usize = 0x64;
    let mut c = FFX_SCALE.bytes.to_vec();
    c[SLOT..SLOT + 4].copy_from_slice(&scale.to_le_bytes());
    for l in LOADS {
        c[l + 4..l + 8].copy_from_slice(&((SLOT - (l + 8)) as i32).to_le_bytes());
    }
    c
}

/// `mov eax, kind ; ret`.
pub fn picker_code(kind: u32) -> Vec<u8> {
    let mut c = vec![0xb8];
    c.extend(kind.to_le_bytes());
    c.push(0xc3);
    c
}

/// Compares `site`'s bytes in the image of `size` bytes at `base`.
///
/// # Safety
/// The image is mapped.
pub unsafe fn matches(base: usize, size: usize, site: &Site) -> Patched {
    if site.at.checked_add(site.bytes.len()).is_none_or(|end| end > size) {
        return Patched::Failed("outside the image");
    }
    // SAFETY: inside the mapped image (checked above).
    let there = unsafe { std::slice::from_raw_parts((base + site.at) as *const u8, site.bytes.len()) };
    if there == site.bytes { Patched::Done } else { Patched::Differs }
}

/// Writes `code` over `site` if its bytes are the expected ones.
///
/// # Safety
/// The image stays mapped and no thread runs its code yet.
#[cfg(windows)]
pub unsafe fn write(base: usize, size: usize, site: &Site, code: &[u8]) -> Patched {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    if code.len() > site.bytes.len() {
        return Patched::Failed("replacement longer than the bytes compared");
    }
    // SAFETY: the caller's promise.
    let found = unsafe { matches(base, size, site) };
    if found != Patched::Done {
        return found;
    }
    let at = base + site.at;
    let mut old = 0;
    // SAFETY: inside the image (checked); made writable for this and put
    // back; nothing runs it yet.
    unsafe {
        if VirtualProtect(at as *const _, code.len(), PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            return Patched::Failed("Windows would not make it writable");
        }
        std::ptr::copy_nonoverlapping(code.as_ptr(), at as *mut u8, code.len());
        VirtualProtect(at as *const _, code.len(), old, &mut old);
        FlushInstructionCache(GetCurrentProcess(), at as *const _, code.len());
    }
    Patched::Done
}

/// The interface laid out as at 4K by its root size, for outputs under 2160
/// lines (`2160 / height`; `None` at 2160 and above): the UI root size
/// (+0x1492d7924/28, written with the output size at +0x1de410a) becomes the
/// output times this (3840x2160 for 2560x1440), and the title draws its
/// interface into a target of that size and scales it to the output itself.
/// It takes the place of the `fwui` layout scale ([`ui_scale_for_output`]),
/// which at 2560x1440 drew the phone screen's content in the top-left two
/// thirds of the phone and the nearby-missions markers out of place, since
/// those are not laid out by the root's scale. With the root size the HUD,
/// the phone, the nearby-missions markers, the pause map and the minimap
/// were all right by eye at 2560x1440 (2026-12-04).
pub fn ui_root_scale_for(height: Option<u32>) -> Option<f32> {
    let h = height.filter(|&h| h < 2160)?;
    Some(2160.0 / h as f32)
}

/// With the root size ([`ui_root_scale_for`]) the screen map instance took its size from the UI
/// root (3840x2160) while the targets it draws into stay at the output size,
/// so its blips sat off the map, the more the further from its centre
/// (2026-12-04). These give the map the output size back, as with the title's
/// own sizes: `+0x1833fe3`/`+0x1833fed` in `+0x1833fd0` (the screen target's
/// size for the map) read the output height/width (`+0x91ac9fc`/`+0x8fdc560`)
/// instead of the root's (`+0x92d7928`/`+0x92d7924`), and `+0x2a61641` in
/// `+0x2a61610` (which rebuilds the map when the sizes differ) asks the UI
/// root provider's output-size slot (`+0x18`) instead of its root-size slot
/// (`+0x30`).
pub const MAP_SIZE_HEIGHT: Site = Site {
    at: 0x1833fe3,
    what: "screen map's height from the output, not the UI root",
    bytes: &[0xc5, 0xf2, 0x2a, 0x0d, 0x3d, 0x39, 0xaa, 0x07],
};
/// See [`MAP_SIZE_HEIGHT`].
pub const MAP_SIZE_WIDTH: Site = Site {
    at: 0x1833fed,
    what: "screen map's width from the output, not the UI root",
    bytes: &[0xc5, 0xfa, 0x2a, 0x05, 0x2f, 0x39, 0xaa, 0x07],
};
/// See [`MAP_SIZE_HEIGHT`].
pub const MAP_SIZE_CHECK: Site = Site {
    at: 0x2a61641,
    what: "screen map's size check against the output size",
    bytes: &[0xff, 0x50, 0x30],
};
/// The output size the title keeps (width; the height at `+0x91ac9fc`).
pub const OUTPUT_WIDTH_KEPT: usize = 0x8fdc560;
pub const OUTPUT_HEIGHT_KEPT: usize = 0x91ac9fc;

/// `site`'s 8-byte `vcvtsi2ss xmm, xmm, [rip + d]` pointed at `to` instead.
pub fn repoint_load(site: &Site, to: usize) -> Vec<u8> {
    let mut c = site.bytes[..4].to_vec();
    c.extend(rel(to, site.at + 8));
    c
}

/// `+0x1de410a..+0x1de4137` in `+0x1de4030`: the UI root size
/// (+0x1492d7924/28) taken from the output size (or, windowed, +0x134/+0x138).
pub const UI_ROOT_SITE: Site = Site {
    at: 0x1de410a,
    what: "UI root size (the UI's layout size)",
    bytes: &[
        0x48, 0x8d, 0x86, 0x34, 0x01, 0x00, 0x00, 0x48, 0x81, 0xc6, 0x38, 0x01, 0x00, 0x00, 0x80, 0x3d, 0xd5, 0xf7, 0xb5,
        0x08, 0x00, 0x49, 0x0f, 0x44, 0xc7, 0x49, 0x0f, 0x44, 0xf6, 0x8b, 0x00, 0x89, 0x05, 0xf5, 0x37, 0x4f, 0x07, 0x8b,
        0x06, 0x89, 0x05, 0xf1, 0x37, 0x4f, 0x07,
    ],
};
/// The UI root size the title keeps.
pub const UI_ROOT_SIZE: usize = 0x92d7924;

/// What goes at [`UI_ROOT_SITE`]: the root size stored as `width` x
/// `height`, the rest `nop` (the same length).
pub fn ui_root_code(width: u32, height: u32) -> Vec<u8> {
    let mut c = Vec::new();
    for (i, v) in [width, height].into_iter().enumerate() {
        // mov dword [rip + d], imm32 (10 bytes; d from the next instruction)
        c.extend([0xc7, 0x05]);
        c.extend(rel(UI_ROOT_SIZE + 4 * i, UI_ROOT_SITE.at + c.len() + 8));
        c.extend(v.to_le_bytes());
    }
    c.resize(UI_ROOT_SITE.bytes.len(), 0x90);
    c
}

/// Applies what the switches ask for; a line each in the log and on
/// standard output.
///
/// `allow_upscaler_override` controls whether `VICTORY_RENDER_SCALE`,
/// `VICTORY_FFX_SCALE`, and `VICTORY_UPSCALER` are applied (disabled when
/// `fsr_4k` has already patched the upscaler picker and FidelityFX scale).
/// Output resolution (`VICTORY_OUTPUT`) and the ultrawide aspect-ratio patch
/// (`VICTORY_ULTRAWIDE`) are always applied regardless of upscaler mode.
///
/// `own_interface`: the title fits its interface to the output itself, so
/// the interface scale ([`ui_scale_for_output`]) is not written, nor the
/// pause-map cursor's move into that scale's space. That is
/// Series S mode, where the interface is on a display plane of its own:
/// with the 4K-relative scale it filled a quarter of the picture at
/// 1920x1080 and less at 1664x936 and 1280x720, and was right without it
/// at each of them (runs of 4 December 2026).
///
/// # Safety
/// The image of `size` bytes at `base` stays mapped and no thread runs its
/// code yet.
#[cfg(windows)]
pub unsafe fn apply_asked(base: usize, size: usize, allow_upscaler_override: bool, own_interface: bool) {
    let mut asked: Vec<(&Site, Vec<u8>, String)> = Vec::new();
    let mut patch_aspect = asked_ultrawide();
    if let Some((w, h)) = asked_output() {
        let split_code = (!own_interface
            && ui_plane::requested(
                (w, h),
                std::env::var_os("VICTORY_UI_PLANE").as_deref(),
                std::env::var_os("VICTORY_UI_PLANE_720").as_deref(),
                std::env::var_os("VICTORY_PLANES").as_deref(),
            ))
        .then(|| ui_plane::output_code(w, h))
        .flatten()
        .filter(|_| {
            // SAFETY: caller guarantees the image of `size` bytes at `base` is mapped.
            unsafe {
                [&OUTPUT, &POOL_CHECK, &POOL_SIZE]
                    .iter()
                    .all(|site| matches(base, size, site) == Patched::Done)
            }
        });
        let split_ui = split_code.is_some();
        if let Some(code) = split_code {
            let value = format!("{w}x{h} scene, 3840x2160 interface");
            asked.push((&POOL_CHECK, pool_check_code(), value.clone()));
            asked.push((&POOL_SIZE, pool_size_code(ui_plane::SPLIT_POOL_BYTES), value.clone()));
            asked.push((&OUTPUT, code, value));
        } else {
            asked.push((&OUTPUT, output_code(w, h), format!("{w}x{h}")));
            if (w, h) != (3840, 2160) {
                asked.push((&POOL_CHECK, pool_check_code(), format!("{w}x{h}")));
            }
        }
        let pixels = u64::from(w) * u64::from(h);
        if pixels > 3840u64 * 2160u64 {
            // 5K2K / larger than 4K back-buffer pool: grow from 64 MiB so 2-3 back buffers
            // plus optional second plane fit with headroom (FUN_1456a2a60 int3s on overflow).
            let pool_bytes = if pixels > 14_000_000 { 0x0c00_0000 } else { 0x0a00_0000 };
            asked.push((&POOL_SIZE, pool_size_code(pool_bytes), format!("{} MiB for {w}x{h}", pool_bytes >> 20)));
        }
        if pixels > 3840u64 * 2160u64 || w > 3840 || h > 2160 {
            // Grow the Series X transient render-target alias pool from 710 MiB (0x2c60 pages)
            // to 1024 MiB (0x4000 pages, the exact size of DAT_1475eaee0[16384]) so >4K /
            // 5120-wide render targets do not hit the int3 overflow check at +0x2473e88.
            asked.push((&RT_ALIAS_POOL, rt_alias_pool_code(0x4000), format!("1024 MiB for {w}x{h}")));
        }
        if !KEPT_STOCK_MODES.contains(&(w, h)) && (w, h) != (1664, 936) {
            asked.push((&CUSTOM_MODE, custom_mode_code(w, h), format!("{w}x{h}")));
        }
        if is_non_16_9(w, h) {
            patch_aspect = true;
        }
        let root_scale = if own_interface || split_ui { None } else { ui_root_scale_for(Some(h)) };
        if let Some(rs) = root_scale {
            let (rw, rh) = ((w as f32 * rs).round() as u32 & !1, (h as f32 * rs).round() as u32 & !1);
            asked.push((&UI_ROOT_SITE, ui_root_code(rw, rh), format!("{rw}x{rh}")));
            asked.push((&MAP_SIZE_HEIGHT, repoint_load(&MAP_SIZE_HEIGHT, OUTPUT_HEIGHT_KEPT), "output height".into()));
            asked.push((&MAP_SIZE_WIDTH, repoint_load(&MAP_SIZE_WIDTH, OUTPUT_WIDTH_KEPT), "output width".into()));
            asked.push((&MAP_SIZE_CHECK, vec![0xff, 0x50, 0x18], "output-size slot".into()));
        }
        let map_own_interface = own_interface;
        let own_interface = own_interface || split_ui || root_scale.is_some();
        if !own_interface
            && let Some(ui_scale) = ui_scale_for_output(w, h)
        {
            let label = format!("{ui_scale:.4}x for {w}x{h}");
            // SAFETY: caller guarantees the image of `size` bytes at `base` is mapped.
            let root_ok = unsafe {
                matches(base, size, &UI_SCALE) == Patched::Done
                    && matches(base, size, &UI_ROOT_MEASURE_SCALE_RESET) == Patched::Done
            };
            if root_ok {
                asked.push((&UI_SCALE, ui_scale_code(ui_scale), label.clone()));
                asked.push((&UI_ROOT_MEASURE_SCALE_RESET, ui_root_measure_scale_reset_nop(), label.clone()));
                // SAFETY: same image mapping guarantee.
                let safezone_ok = unsafe {
                    matches(base, size, &UI_SAFEZONE_HELPER) == Patched::Done
                        && matches(base, size, &UI_SAFEZONE_SCALE) == Patched::Done
                };
                if safezone_ok {
                    asked.push((&UI_SAFEZONE_HELPER, ui_safezone_helper_code(), label.clone()));
                    asked.push((&UI_SAFEZONE_SCALE, ui_safezone_scale_code(), label));
                }
            } else {
                tracing::warn!("resolution: skipping UI scale patches (one or more fwui root sites differ)");
            }
        }
        if !map_own_interface && !split_ui
            && let Some((inv_scale, off_x, off_y)) = map_cursor_ui_transform(w, h)
        {
            // SAFETY: caller guarantees the image of `size` bytes at `base` is mapped.
            let map_ok = unsafe {
                matches(base, size, &MAP_CURSOR_NORM) == Patched::Done
                    && matches(base, size, &MAP_CURSOR_NORM_TO_PX) == Patched::Done
                    && matches(base, size, &MAP_CURSOR_SET_UI) == Patched::Done
                    && matches(base, size, &MAP_CURSOR_PASS_PHYS) == Patched::Done
                    && matches(base, size, &MAP_CURSOR_GET_PHYS) == Patched::Done
                    && matches(base, size, &MAP_CURSOR_UNPROJECT_PHYS) == Patched::Done
                    && matches(base, size, &MAP_CURSOR_HOVER_PHYS) == Patched::Done
                    && matches(base, size, &MAP_CURSOR_MARKER_PHYS) == Patched::Done
            };
            if map_ok {
                let label = format!("{w}x{h} (inv={inv_scale:.4}, off=({off_x:.1},{off_y:.1}))");
                let rdi_helper = MAP_CURSOR_NORM.at + MAP_CURSOR_RDI_HELPER_OFF;
                let rsi_helper = MAP_CURSOR_NORM.at + MAP_CURSOR_RSI_HELPER_OFF;
                let rcx_xmm6_helper = MAP_CURSOR_NORM.at + MAP_CURSOR_RCX_XMM6_HELPER_OFF;
                asked.push((&MAP_CURSOR_NORM, map_cursor_norm_code(w, h), label.clone()));
                asked.push((&MAP_CURSOR_NORM_TO_PX, map_cursor_norm_to_px_code(inv_scale, off_x, off_y), label.clone()));
                asked.push((&MAP_CURSOR_SET_UI, map_cursor_set_ui_code(), label.clone()));
                asked.push((&MAP_CURSOR_PASS_PHYS, map_cursor_pass_phys_code(), label.clone()));
                asked.push((&MAP_CURSOR_GET_PHYS, map_cursor_call_phys_code(MAP_CURSOR_GET_PHYS.at, rdi_helper), label.clone()));
                asked.push((&MAP_CURSOR_UNPROJECT_PHYS, map_cursor_call_phys_code(MAP_CURSOR_UNPROJECT_PHYS.at, rdi_helper), label.clone()));
                asked.push((&MAP_CURSOR_HOVER_PHYS, map_cursor_call_phys_code(MAP_CURSOR_HOVER_PHYS.at, rsi_helper), label.clone()));
                asked.push((&MAP_CURSOR_MARKER_PHYS, map_cursor_call_phys_code(MAP_CURSOR_MARKER_PHYS.at, rcx_xmm6_helper), label));
            } else {
                tracing::warn!("resolution: skipping pause-map cursor patches (one or more sites differ)");
            }
        }
    }
    if patch_aspect {
        asked.push((&ASPECT_SNAP, aspect_snap_nop(), "true Hor+ aspect".into()));
    }
    if allow_upscaler_override {
        if let Some(s) = asked_render_scale() {
            asked.push((&OWN_SCALE, own_scale_code(s), format!("{s}")));
        }
        if let Some(s) = asked_ffx_scale() {
            asked.push((&FFX_SCALE, ffx_scale_code(s), format!("{s}")));
        }
        if let Some(kind) = asked_upscaler() {
            asked.push((&PICKER, picker_code(kind), format!("returns {kind}")));
        }
    }
    for (site, code, value) in asked {
        // SAFETY: the caller's promise.
        let done = unsafe { write(base, size, site, &code) };
        let offset = format!("{:#x}", site.at);
        match done {
            Patched::Done => tracing::info!(site = %offset, what = site.what, value, "resolution: patched"),
            Patched::Differs => tracing::warn!(site = %offset, what = site.what, "resolution: not patched, the title's bytes there are not the ones expected (another build?)"),
            Patched::Failed(why) => tracing::warn!(site = %offset, what = site.what, why, "resolution: not patched"),
        }
        println!("resolution: {} ({value}) at title+{offset}: {done:?}", site.what);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The two stores land on the title's root size, the block keeps its
    /// length, and the bytes replaced are the title's two stores to it.
    #[test]
    fn the_map_size_loads_move_from_the_root_to_the_output() {
        let disp = |site: &Site, code: &[u8]| (site.at + 8) as i64 + i64::from(i32::from_le_bytes(code[4..8].try_into().unwrap()));
        // The title's: the root size.
        assert_eq!(disp(&MAP_SIZE_HEIGHT, MAP_SIZE_HEIGHT.bytes), (UI_ROOT_SIZE + 4) as i64);
        assert_eq!(disp(&MAP_SIZE_WIDTH, MAP_SIZE_WIDTH.bytes), UI_ROOT_SIZE as i64);
        // Ours: the output size, same instruction otherwise.
        let h = repoint_load(&MAP_SIZE_HEIGHT, OUTPUT_HEIGHT_KEPT);
        let w = repoint_load(&MAP_SIZE_WIDTH, OUTPUT_WIDTH_KEPT);
        assert_eq!(disp(&MAP_SIZE_HEIGHT, &h), OUTPUT_HEIGHT_KEPT as i64);
        assert_eq!(disp(&MAP_SIZE_WIDTH, &w), OUTPUT_WIDTH_KEPT as i64);
        assert_eq!(h, [0xc5, 0xf2, 0x2a, 0x0d, 0x11, 0x8a, 0x97, 0x07]);
        assert_eq!(w, [0xc5, 0xfa, 0x2a, 0x05, 0x6b, 0x85, 0x7a, 0x07]);
    }

    #[test]
    fn the_ui_root_stores_land_on_the_root_size() {
        let c = ui_root_code(3840, 2160);
        assert_eq!(c.len(), UI_ROOT_SITE.bytes.len());
        for (i, start) in [0usize, 10].into_iter().enumerate() {
            assert_eq!(c[start..start + 2], [0xc7, 0x05]);
            let disp = i64::from(i32::from_le_bytes(c[start + 2..start + 6].try_into().unwrap()));
            assert_eq!((UI_ROOT_SITE.at + start + 10) as i64 + disp, (UI_ROOT_SIZE + 4 * i) as i64);
        }
        assert!(c[20..].iter().all(|&b| b == 0x90));
        let b = UI_ROOT_SITE.bytes;
        let store = |op_end: usize| (UI_ROOT_SITE.at + op_end) as i64 + i64::from(i32::from_le_bytes(b[op_end - 4..op_end].try_into().unwrap()));
        assert_eq!(store(37), UI_ROOT_SIZE as i64);
        assert_eq!(store(45), (UI_ROOT_SIZE + 4) as i64);
    }

    #[test]
    fn switches_parse() {
        assert_eq!(parse_output("1920x1080"), Some((1920, 1080)));
        assert_eq!(parse_output(" 2560X1440 "), Some((2560, 1440)));
        assert_eq!(parse_output("3440x1440"), Some((3440, 1440)));
        assert_eq!(parse_output("2560x1080"), Some((2560, 1080)));
        assert_eq!(parse_output("5120x1440"), Some((5120, 1440)));
        assert_eq!(parse_output("5120x2160"), Some((5120, 2160)));
        assert_eq!(parse_output("1921x1080"), None); // odd width rejected
        assert_eq!(parse_output("320x240"), None); // below 640x360
        assert_eq!(parse_output("1080p"), None);
        assert!(!is_non_16_9(1920, 1080));
        assert!(!is_non_16_9(2560, 1440));
        assert!(!is_non_16_9(3840, 2160));
        assert!(is_non_16_9(2560, 1600));
        assert!(is_non_16_9(2560, 1080));
        assert!(is_non_16_9(3440, 1440));
        assert!(is_non_16_9(5120, 1440));
        assert_eq!(custom_mode_code(3440, 1440).len(), CUSTOM_MODE.bytes.len());
        assert_eq!(aspect_snap_nop(), vec![0x90; 8]);
        assert_eq!(pool_size_code(0x0600_0000), [0xb9, 0x00, 0x00, 0x00, 0x06]);
        assert_eq!(rt_alias_pool_code(0x4000), [0xbe, 0x00, 0x40, 0x00, 0x00]);
        assert_eq!(rt_alias_pool_code(0x9999), [0xbe, 0x00, 0x40, 0x00, 0x00]);
        assert_eq!(parse_render_scale("0.67"), Some(0.67));
        assert_eq!(parse_render_scale("0.5"), Some(0.5));
        assert_eq!(parse_render_scale("1"), Some(1.0));
        assert_eq!(parse_render_scale("0.4"), None);
        assert_eq!(parse_render_scale("1.5"), None);
        assert_eq!(ui_scale_for_output(3840, 2160), None);
        assert_eq!(ui_scale_for_output(5120, 2160), None);
        assert_eq!(ui_scale_for_output(1920, 1080), Some(0.5));
        assert_eq!(ui_scale_for_output(2560, 1080), Some(0.5));
        assert!((ui_scale_for_output(2560, 1440).unwrap() - (2.0 / 3.0)).abs() < 1e-6);
        assert!((ui_scale_for_output(3440, 1440).unwrap() - (2.0 / 3.0)).abs() < 1e-6);
        assert!((ui_scale_for_output(5120, 1440).unwrap() - (2.0 / 3.0)).abs() < 1e-6);
        assert!((ui_scale_for_output(2560, 1600).unwrap() - (2.0 / 3.0)).abs() < 1e-6);
        assert!((ui_scale_for_output(1280, 720).unwrap() - (1.0 / 3.0)).abs() < 1e-6);
    }

    #[test]
    fn the_ui_scale_code_matches_site_and_target() {
        assert_eq!(UI_SCALE.bytes.len(), 97);
        let c = ui_scale_code(0.5);
        assert_eq!(c.len(), UI_SCALE.bytes.len());
        // cmp rdi, [rip + rel32] starts at byte 43; rel32 ends at byte 50.
        assert_eq!(c[43..46], [0x48, 0x3b, 0x3d]);
        let disp = i32::from_le_bytes(c[46..50].try_into().unwrap());
        assert_eq!((UI_SCALE.at + 50) as i64 + i64::from(disp), UI_SCREEN_PROVIDER as i64);
        // jne skips the 35-byte scaled block to vmovups [rsi+0x1f8], xmm0 at byte 87.
        assert_eq!(c[50], 0x75);
        assert_eq!(52 + c[51] as usize, 87);
        assert_eq!(c[87..95], [0xc5, 0xf8, 0x11, 0x86, 0xf8, 0x01, 0x00, 0x00]);
        assert_eq!(c[95..97], [0x90, 0x90]);
    }

    #[cfg(windows)]
    #[test]
    fn ui_scale_code_executes_correctly() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree};

        #[repr(C)]
        struct HarnessArgs {
            root: *mut u8,
            provider: usize,
            left: *const i32,
            top: *const i32,
            right: *const i32,
            bottom: *const i32,
        }

        // SAFETY: allocates a single RWX test page, writes a small Win64 ABI harness around
        // `ui_scale_code_with_target`, runs it on stack-allocated mock structs, then frees it.
        unsafe {
            let page = VirtualAlloc(std::ptr::null(), 0x1000, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as *mut u8;
            assert!(!page.is_null());

            // Put the simulated global `DAT_14999abb0` slot at `page + 0x200`.
            const CODE_OFF: usize = 0x40;
            const PROVIDER_SLOT_OFF: usize = 0x200;
            let provider_val: usize = 0x1234_5678_9abc_def0;
            std::ptr::write(page.add(PROVIDER_SLOT_OFF) as *mut usize, provider_val);

            // Harness at `page + 0`: save callee-saved regs, load regs from HarnessArgs (rcx),
            // jump into `page + CODE_OFF` where `ui_scale_code_with_target` lives, then restore and ret.
            let mut h = Vec::new();
            h.extend([0x53, 0x56, 0x57, 0x41, 0x54, 0x41, 0x56, 0x41, 0x57]); // push rbx,rsi,rdi,r12,r14,r15
            h.extend([0x48, 0x8b, 0x31]); // mov rsi, [rcx+0x00] (root)
            h.extend([0x48, 0x8b, 0x79, 0x08]); // mov rdi, [rcx+0x08] (provider)
            h.extend([0x48, 0x8b, 0x59, 0x10]); // mov rbx, [rcx+0x10] (&left)
            h.extend([0x4c, 0x8b, 0x71, 0x18]); // mov r14, [rcx+0x18] (&top)
            h.extend([0x4c, 0x8b, 0x79, 0x20]); // mov r15, [rcx+0x20] (&right)
            h.extend([0x4c, 0x8b, 0x61, 0x28]); // mov r12, [rcx+0x28] (&bottom)
            assert!(h.len() <= CODE_OFF);
            h.resize(CODE_OFF, 0x90);

            let patch = ui_scale_code_with_target(0.5, UI_SCALE.at + (PROVIDER_SLOT_OFF - CODE_OFF));
            h.extend_from_slice(&patch);
            h.extend([0x41, 0x5f, 0x41, 0x5e, 0x41, 0x5c, 0x5f, 0x5e, 0x5b, 0xc3]); // pop r15,r14,r12,rdi,rsi,rbx ; ret
            std::ptr::copy_nonoverlapping(h.as_ptr(), page, h.len());

            let func: extern "C" fn(*const HarnessArgs) = std::mem::transmute(page);

            // Case 1: screen-space UI (`provider == DAT_14999abb0`) at 1920x1080 -> scale=0.5, virtual rect=(0, 0, 3840, 2160).
            let mut root = [0u8; 0x220];
            root[0x108..0x10c].copy_from_slice(&1.0f32.to_le_bytes());
            root[0x10c..0x110].copy_from_slice(&1.0f32.to_le_bytes());
            let (left, top, right, bottom) = (10i32, 20i32, 1920i32, 1080i32);
            let args = HarnessArgs {
                root: root.as_mut_ptr(),
                provider: provider_val,
                left: &left,
                top: &top,
                right: &right,
                bottom: &bottom,
            };
            func(&args);
            let read_f32 = |buf: &[u8], off: usize| f32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
            assert_eq!(read_f32(&root, 0x108), 0.5);
            assert_eq!(read_f32(&root, 0x10c), 0.5);
            assert_eq!(read_f32(&root, 0x1f8), 20.0);
            assert_eq!(read_f32(&root, 0x1fc), 40.0);
            assert_eq!(read_f32(&root, 0x200), 3820.0);
            assert_eq!(read_f32(&root, 0x204), 2120.0);

            // Case 2: offscreen render-target UI (`provider != DAT_14999abb0`) -> scale untouched (1.0), rect unscaled.
            let mut offscreen_root = [0u8; 0x220];
            offscreen_root[0x108..0x10c].copy_from_slice(&1.0f32.to_le_bytes());
            offscreen_root[0x10c..0x110].copy_from_slice(&1.0f32.to_le_bytes());
            let (ol, ot, or, ob) = (0i32, 0i32, 512i32, 256i32);
            let off_args = HarnessArgs {
                root: offscreen_root.as_mut_ptr(),
                provider: 0xdead_beef,
                left: &ol,
                top: &ot,
                right: &or,
                bottom: &ob,
            };
            func(&off_args);
            assert_eq!(read_f32(&offscreen_root, 0x108), 1.0);
            assert_eq!(read_f32(&offscreen_root, 0x10c), 1.0);
            assert_eq!(read_f32(&offscreen_root, 0x1f8), 0.0);
            assert_eq!(read_f32(&offscreen_root, 0x1fc), 0.0);
            assert_eq!(read_f32(&offscreen_root, 0x200), 512.0);
            assert_eq!(read_f32(&offscreen_root, 0x204), 256.0);

            VirtualFree(page.cast(), 0, MEM_RELEASE);
        }
    }

    #[test]
    fn the_ui_root_measure_and_safezone_codes_match_sites() {
        assert_eq!(UI_ROOT_MEASURE_SCALE_RESET.bytes.len(), 5);
        assert_eq!(ui_root_measure_scale_reset_nop(), vec![0x90; 5]);
        assert_eq!(UI_SAFEZONE_HELPER.bytes.len(), 11);
        assert_eq!(ui_safezone_helper_code().len(), 11);
        assert_eq!(UI_SAFEZONE_SCALE.bytes.len(), 97);
        let c = ui_safezone_scale_code();
        assert_eq!(c.len(), UI_SAFEZONE_SCALE.bytes.len());
        let target = |op_end: usize| {
            (UI_SAFEZONE_SCALE.at + op_end) as i64
                + i64::from(i32::from_le_bytes(c[op_end - 4..op_end].try_into().unwrap()))
        };
        assert_eq!(target(16), UI_INV_3840 as i64);
        assert_eq!(target(24), UI_INV_2160 as i64);
        assert_eq!(target(35), UI_SCREEN_PROVIDER as i64);
        assert_eq!(c[35], 0x75);
        assert_eq!(37 + c[36] as usize, 47);
        assert_eq!(c[37], 0xe8);
        assert_eq!(target(42), UI_SAFEZONE_HELPER.at as i64);
        assert_eq!(target(55), UI_HALF_F32 as i64);
        assert_eq!(c[96], 0x90);
    }

    #[cfg(windows)]
    #[test]
    fn ui_safezone_scale_code_executes_correctly() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree};

        #[repr(C)]
        struct HarnessArgs {
            safezone: *const u8,
            provider: usize,
            w: u32,
            h: u32,
            out_xmm: *mut [f32; 8], // xmm8..xmm15
            out_rbx: *mut u64,
            out_r14_delta: *mut isize, // r14 - rsp_at_entry
        }

        // SAFETY: allocates a single RWX test page, writes a Win64 ABI harness around
        // `ui_safezone_scale_code_with_targets` + `ui_safezone_helper_code`, runs it, and frees it.
        unsafe {
            let page = VirtualAlloc(std::ptr::null(), 0x1000, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as *mut u8;
            assert!(!page.is_null());

            const CODE_OFF: usize = 0x60;
            const HELPER_OFF: usize = 0x180;
            const PROVIDER_OFF: usize = 0x200;
            const INV_3840_OFF: usize = 0x208;
            const INV_2160_OFF: usize = 0x20c;
            const HALF_OFF: usize = 0x210;

            let provider_val: usize = 0x1122_3344_5566_7788;
            std::ptr::write(page.add(PROVIDER_OFF) as *mut usize, provider_val);
            std::ptr::write(page.add(INV_3840_OFF) as *mut f32, 1.0f32 / 3840.0);
            std::ptr::write(page.add(INV_2160_OFF) as *mut f32, 1.0f32 / 2160.0);
            std::ptr::write(page.add(HALF_OFF) as *mut f32, 0.5f32);

            let helper = ui_safezone_helper_code();
            std::ptr::copy_nonoverlapping(helper.as_ptr(), page.add(HELPER_OFF), helper.len());

            // Harness at `page + 0`:
            // Save rbx, rdi, rsi, r14, r15 + xmm8..xmm15 on stack, load inputs, run patched block,
            // dump xmm8..xmm15, rbx, and (r14 - rsp) into HarnessArgs outputs, restore and ret.
            let mut h = Vec::new();
            h.extend([0x53, 0x56, 0x57, 0x41, 0x56, 0x41, 0x57]); // push rbx,rsi,rdi,r14,r15 (5*8=40; +8 ret = 48 aligned)
            h.extend([0x48, 0x81, 0xec, 0xa8, 0x00, 0x00, 0x00]); // sub rsp, 0xa8 (8-byte align + 8*16 xmm save + 0x28 scratch)
            // Save xmm8..xmm15 at [rsp+0x28..+0xa8] (Wait: unaligned ok with vmovups)
            for i in 0u8..8 {
                let off = 0x28u8 + i * 16;
                // vmovups [rsp + disp8], xmm(8+i): c5 78 11 (mod=01, reg=i, rm=4) 24 disp8
                h.extend([0xc5, 0x78, 0x11, 0x44 | (i << 3), 0x24, off]);
            }
            h.extend([0x49, 0x89, 0xcf]); // mov r15, rcx (save args ptr)
            h.extend([0x48, 0x8b, 0x39]); // mov rdi, [rcx+0x00] (safezone)
            h.extend([0x4c, 0x8b, 0x71, 0x08]); // mov r14, [rcx+0x08] (provider)
            h.extend([0x8b, 0x59, 0x10]); // mov ebx, [rcx+0x10] (w)
            h.extend([0x8b, 0x41, 0x14]); // mov eax, [rcx+0x14] (h)
            assert!(h.len() <= CODE_OFF, "harness prologue too long: {}", h.len());
            h.resize(CODE_OFF, 0x90);

            let patch = ui_safezone_scale_code_with_targets(
                UI_SAFEZONE_SCALE.at + (PROVIDER_OFF - CODE_OFF),
                UI_SAFEZONE_SCALE.at + (HELPER_OFF - CODE_OFF),
                UI_SAFEZONE_SCALE.at + (INV_3840_OFF - CODE_OFF),
                UI_SAFEZONE_SCALE.at + (INV_2160_OFF - CODE_OFF),
                UI_SAFEZONE_SCALE.at + (HALF_OFF - CODE_OFF),
            );
            h.extend_from_slice(&patch);

            // Store xmm8..xmm15 scalars into [r15+0x18] (out_xmm).
            h.extend([0x49, 0x8b, 0x47, 0x18]); // mov rax, [r15+0x18]
            for i in 0u8..8 {
                // vmovss [rax + i*4], xmm(8+i): c5 7a 11 (mod=01, reg=i, rm=0) (i*4)
                h.extend([0xc5, 0x7a, 0x11, 0x40 | (i << 3), i * 4]);
            }
            h.extend([0x49, 0x8b, 0x47, 0x20]); // mov rax, [r15+0x20]
            h.extend([0x48, 0x89, 0x18]); // mov [rax], rbx
            h.extend([0x49, 0x8b, 0x47, 0x28]); // mov rax, [r15+0x28]
            h.extend([0x49, 0x29, 0xe6]); // sub r14, rsp
            h.extend([0x4c, 0x89, 0x30]); // mov [rax], r14
            // Restore xmm8..xmm15
            for i in 0u8..8 {
                let off = 0x28u8 + i * 16;
                h.extend([0xc5, 0x78, 0x10, 0x44 | (i << 3), 0x24, off]);
            }
            h.extend([0x48, 0x81, 0xc4, 0xa8, 0x00, 0x00, 0x00]); // add rsp, 0xa8
            h.extend([0x41, 0x5f, 0x41, 0x5e, 0x5f, 0x5e, 0x5b, 0xc3]); // pop r15,r14,rdi,rsi,rbx ; ret
            assert!(h.len() <= HELPER_OFF, "harness overlaps helper: {}", h.len());
            std::ptr::copy_nonoverlapping(h.as_ptr(), page, h.len());

            let func: extern "C" fn(*const HarnessArgs) = std::mem::transmute(page);

            let mut safezone = [0u8; 0x200];
            safezone[0x1f0..0x1f4].copy_from_slice(&0.9f32.to_le_bytes()); // safeX = 0.9
            safezone[0x1f4..0x1f8].copy_from_slice(&0.8f32.to_le_bytes()); // safeY = 0.8

            let approx = |a: f32, b: f32| (a - b).abs() < 1e-2;

            // Case 1: screen-space 1920x1080 -> normalized to virtual 3840x2160, internal scale=1.0.
            let mut xmm = [0.0f32; 8];
            let mut rbx_out = 99u64;
            let mut r14_delta = 0isize;
            let args = HarnessArgs {
                safezone: safezone.as_ptr(),
                provider: provider_val,
                w: 1920,
                h: 1080,
                out_xmm: &mut xmm,
                out_rbx: &mut rbx_out,
                out_r14_delta: &mut r14_delta,
            };
            func(&args);
            assert_eq!(rbx_out, 0);
            assert_eq!(r14_delta, 0x20);
            assert!(approx(xmm[0], 3840.0), "xmm8={}", xmm[0]);
            assert!(approx(xmm[1], 2160.0), "xmm9={}", xmm[1]);
            assert!(approx(xmm[2], 1.0), "xmm10={}", xmm[2]);
            assert!(approx(xmm[3], 0.5), "xmm11={}", xmm[3]);
            assert!(approx(xmm[4], 192.0), "xmm12={}", xmm[4]); // 0.5 * 3840 * 0.1
            assert!(approx(xmm[5], 216.0), "xmm13={}", xmm[5]); // 0.5 * 2160 * 0.2
            assert!(approx(xmm[6], 3456.0), "xmm14={}", xmm[6]); // 3840 * 0.9
            assert!(approx(xmm[7], 1728.0), "xmm15={}", xmm[7]); // 2160 * 0.8

            // Case 2: screen-space 3440x1440 ultrawide -> virtual 5160x2160, internal scale=1.0.
            let uw_args = HarnessArgs { w: 3440, h: 1440, ..args };
            func(&uw_args);
            assert!(approx(xmm[0], 5160.0), "xmm8={}", xmm[0]);
            assert!(approx(xmm[1], 2160.0), "xmm9={}", xmm[1]);
            assert!(approx(xmm[2], 1.0), "xmm10={}", xmm[2]);
            assert!(approx(xmm[6], 4644.0), "xmm14={}", xmm[6]);
            assert!(approx(xmm[7], 1728.0), "xmm15={}", xmm[7]);

            // Case 3: offscreen 512x256 -> untouched (no division by scale).
            let off_args = HarnessArgs { provider: 0xdead_beef, w: 512, h: 256, ..args };
            func(&off_args);
            assert!(approx(xmm[0], 512.0), "xmm8={}", xmm[0]);
            assert!(approx(xmm[1], 256.0), "xmm9={}", xmm[1]);
            assert!(approx(xmm[2], 256.0 / 2160.0), "xmm10={}", xmm[2]);
            assert!(approx(xmm[4], 25.6), "xmm12={}", xmm[4]);
            assert!(approx(xmm[5], 25.6), "xmm13={}", xmm[5]);
            assert!(approx(xmm[6], 460.8), "xmm14={}", xmm[6]);
            assert!(approx(xmm[7], 204.8), "xmm15={}", xmm[7]);

            VirtualFree(page.cast(), 0, MEM_RELEASE);
        }
    }

    /// The calls and loads in the bytes compared are the ones the
    /// replacement keeps.
    #[test]
    fn the_output_block_is_the_titles() {
        let b = OUTPUT.bytes;
        assert_eq!(b.len(), 61);
        let target = |op_end: usize| (OUTPUT.at + op_end) as i64 + i64::from(i32::from_le_bytes(b[op_end - 4..op_end].try_into().unwrap()));
        assert_eq!(target(27), SET_SCREEN_SIZE as i64);
        assert_eq!(target(50), SET_SCREEN_SIZE as i64);
        assert_eq!(target(61), HEIGHT_CHANGED as i64);
        assert_eq!(target(41), SCREEN_HEIGHT as i64);
        assert_eq!(target(6), (SCREEN_HEIGHT - 4) as i64, "the width before it");
        // jne to the else path at 29; jmp +0x20 and je +7 both land at the end.
        assert_eq!((b[14], 16 + b[15] as usize), (0x75, 29));
        assert_eq!((b[27], 29 + b[28] as usize), (0xeb, 61));
        assert_eq!((b[52], 54 + b[53] as usize), (0x74, 61));
    }

    #[test]
    fn the_output_code_keeps_the_titles_else_path() {
        let c = output_code(1920, 1080);
        assert_eq!(c.len(), OUTPUT.bytes.len());
        assert_eq!(c[0], 0xb8);
        assert_eq!(c[1..5], 1920u32.to_le_bytes());
        assert_eq!(c[5..11], [0x89, 0x86, 0x04, 0x02, 0x00, 0x00]);
        assert_eq!(c[12..16], 1080u32.to_le_bytes());
        assert_eq!(c[16..22], [0x89, 0xbe, 0x08, 0x02, 0x00, 0x00]);
        let target = |op_end: usize| (OUTPUT.at + op_end) as i64 + i64::from(i32::from_le_bytes(c[op_end - 4..op_end].try_into().unwrap()));
        assert_eq!(c[22..24], [0x8b, 0x2d]);
        assert_eq!(target(28), SCREEN_HEIGHT as i64);
        assert_eq!(c[32], 0xe8);
        assert_eq!(target(37), SET_SCREEN_SIZE as i64);
        assert_eq!(c[37..40], [0x39, 0xfd, 0x74]);
        assert_eq!(41 + c[40] as usize, 61, "je lands at the end");
        assert_eq!(c[43], 0xe8);
        assert_eq!(target(48), HEIGHT_CHANGED as i64);
        assert_eq!(c[48], 0xeb);
        assert_eq!(50 + c[49] as usize, 61, "jmp lands at the end");
        assert!(c[50..].iter().all(|&x| x == 0xcc));
    }

    #[test]
    fn the_scale_codes() {
        let own = own_scale_code(0.5);
        assert_eq!(own[..6], OWN_SCALE.bytes[..6]);
        assert_eq!(own[6..], 0.5f32.to_le_bytes());
        assert_eq!(OWN_SCALE.bytes[6..], (2.0f32 / 3.0).to_le_bytes());
        let ffx = ffx_scale_code(0.75);
        assert_eq!(ffx.len(), FFX_SCALE.bytes.len());
        assert_eq!(ffx[0x64..0x68], 0.75f32.to_le_bytes());
        for at in [0x28, 0x32] {
            assert_eq!(ffx[at..at + 4], [0xc5, 0xfa, 0x10, 0x05], "vmovss xmm0, [rip+d]");
            let disp = i32::from_le_bytes(ffx[at + 4..at + 8].try_into().unwrap());
            assert_eq!(at as i32 + 8 + disp, 0x64);
        }
        // Only the two displacements and the padding change.
        let changed: Vec<usize> = (0..ffx.len()).filter(|&i| ffx[i] != FFX_SCALE.bytes[i]).collect();
        assert!(changed.iter().all(|&i| (0x2c..0x30).contains(&i) || (0x36..0x3a).contains(&i) || (0x64..0x68).contains(&i)));
        assert_eq!(picker_code(7), [0xb8, 7, 0, 0, 0, 0xc3]);
        assert_eq!(pool_check_code(), [0x48, 0x3d, 0xff, 0xff, 0x1f, 0x00, 0xeb, 0x01]);
    }

    #[cfg(windows)]
    #[test]
    fn a_site_is_written_only_over_its_bytes() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ, VirtualAlloc, VirtualFree};
        // SAFETY: fresh memory of our own, read-only to code as the image's is.
        unsafe {
            let place = VirtualAlloc(std::ptr::null(), 0x1000, MEM_COMMIT | MEM_RESERVE, 0x40) as *mut u8;
            assert!(!place.is_null());
            let site = Site { at: 0x100, what: "test", bytes: OWN_SCALE.bytes };
            std::ptr::copy_nonoverlapping(site.bytes.as_ptr(), place.add(0x100), site.bytes.len());
            let mut old = 0;
            windows_sys::Win32::System::Memory::VirtualProtect(place.cast(), 0x1000, PAGE_EXECUTE_READ, &mut old);
            assert_eq!(write(place as usize, 0x1000, &site, &own_scale_code(0.5)), Patched::Done);
            assert_eq!(std::slice::from_raw_parts(place.add(0x106), 4), 0.5f32.to_le_bytes());
            // Already changed: its bytes differ now, nothing is written again.
            assert_eq!(write(place as usize, 0x1000, &site, &own_scale_code(0.75)), Patched::Differs);
            assert_eq!(std::slice::from_raw_parts(place.add(0x106), 4), 0.5f32.to_le_bytes());
            let far = Site { at: 0xffa, what: "test", bytes: OWN_SCALE.bytes };
            assert!(matches!(write(place as usize, 0x1000, &far, &own_scale_code(0.5)), Patched::Failed(_)));
            VirtualFree(place.cast(), 0, MEM_RELEASE);
        }
    }

    #[test]
    fn map_cursor_transform_and_site_targets_match() {
        assert_eq!(map_cursor_ui_transform(3840, 2160), None);
        let approx = |a: f32, b: f32| (a - b).abs() < 1e-3;
        // 5120x2160 (21:9 5K2K): scale=1, off=(-640, 0).
        let (inv, ox, oy) = map_cursor_ui_transform(5120, 2160).unwrap();
        assert!(approx(inv, 1.0) && approx(ox, -640.0) && approx(oy, 0.0));
        // 3440x1440 (21:9): scale=2/3, inv=1.5, off=(-660, 0).
        let (inv, ox, oy) = map_cursor_ui_transform(3440, 1440).unwrap();
        assert!(approx(inv, 1.5) && approx(ox, -660.0) && approx(oy, 0.0));
        // 1920x1080 (16:9): scale=0.5, inv=2.0, off=(0, 0).
        let (inv, ox, oy) = map_cursor_ui_transform(1920, 1080).unwrap();
        assert!(approx(inv, 2.0) && approx(ox, 0.0) && approx(oy, 0.0));
        // 2560x1600 (16:10): scale=2/3, inv=1.5, off=(0, -120).
        let (inv, ox, oy) = map_cursor_ui_transform(2560, 1600).unwrap();
        assert!(approx(inv, 1.5) && approx(ox, 0.0) && approx(oy, -120.0));
        // 5120x1440 (32:9): scale=2/3, inv=1.5, off=(-1920, 0).
        let (inv, ox, oy) = map_cursor_ui_transform(5120, 1440).unwrap();
        assert!(approx(inv, 1.5) && approx(ox, -1920.0) && approx(oy, 0.0));

        // Verify exact byte lengths and RIP-relative call targets against retail offsets.
        let norm = map_cursor_norm_code(5120, 2160);
        assert_eq!(norm.len(), MAP_CURSOR_NORM.bytes.len());
        let to_px = map_cursor_norm_to_px_code(1.0, -640.0, 0.0);
        assert_eq!(to_px.len(), MAP_CURSOR_NORM_TO_PX.bytes.len());
        let set_ui = map_cursor_set_ui_code();
        assert_eq!(set_ui.len(), MAP_CURSOR_SET_UI.bytes.len());
        let rel_target = |site_at: usize, buf: &[u8], op_end: usize| {
            (site_at + op_end) as i64 + i64::from(i32::from_le_bytes(buf[op_end - 4..op_end].try_into().unwrap()))
        };
        // First call in MAP_CURSOR_SET_UI -> helper_px_to_ui; second & third -> MAP_CURSOR_SET_PROP.
        assert_eq!(set_ui[0], 0xe8);
        assert_eq!(rel_target(MAP_CURSOR_SET_UI.at, &set_ui, 5), (MAP_CURSOR_NORM_TO_PX.at + MAP_CURSOR_PX_TO_UI_OFF) as i64);
        assert_eq!(set_ui[15], 0xe8);
        assert_eq!(rel_target(MAP_CURSOR_SET_UI.at, &set_ui, 20), MAP_CURSOR_SET_PROP as i64);
        assert_eq!(set_ui[29], 0xe8);
        assert_eq!(rel_target(MAP_CURSOR_SET_UI.at, &set_ui, 34), MAP_CURSOR_SET_PROP as i64);
        assert_eq!(map_cursor_pass_phys_code(), [0xc5, 0xfb, 0x10, 0x03]);
    }

    #[cfg(windows)]
    #[test]
    fn map_cursor_patches_execute_correctly() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree};

        // SAFETY: allocates a single RWX page reproducing the exact relative offsets
        // between MAP_CURSOR_NORM (+0x000), MAP_CURSOR_SET_UI (+0x3d1),
        // MAP_CURSOR_NORM_TO_PX (+0x440), and a mock MAP_CURSOR_SET_PROP (+0x480),
        // then executes every patched routine across ultrawide, 16:9, and 16:10 modes.
        unsafe {
            let page = VirtualAlloc(std::ptr::null(), 0x1000, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as *mut u8;
            assert!(!page.is_null());

            const BASE_IMG: usize = MAP_CURSOR_NORM.at; // 0x2324330
            const NORM_OFF: usize = 0x000;
            const SET_UI_OFF: usize = MAP_CURSOR_SET_UI.at - BASE_IMG; // 0x3d1
            const NORM_TO_PX_OFF: usize = MAP_CURSOR_NORM_TO_PX.at - BASE_IMG; // 0x440
            const SET_PROP_OFF: usize = MAP_CURSOR_SET_PROP - BASE_IMG; // 0x480
            const HARNESS_SET_UI_OFF: usize = 0x600;
            const HARNESS_RDI_OFF: usize = 0x680;
            const HARNESS_RSI_OFF: usize = 0x700;
            const HARNESS_RCX_XMM6_OFF: usize = 0x780;

            // Mock FUN_1423247b0(rcx: *mut f32, xmm1: f32): writes *rcx = xmm1; ret.
            let mock_set_prop: [u8; 5] = [0xc5, 0xfa, 0x11, 0x09, 0xc3]; // vmovss [rcx], xmm1 ; ret
            std::ptr::copy_nonoverlapping(mock_set_prop.as_ptr(), page.add(SET_PROP_OFF), mock_set_prop.len());

            // Harness for SET_UI: fn(controller: *mut u8, stack_pair: *mut [f32; 4])
            // Sets rdi = rcx, rbx = rdx + 8 (so [rbx] = phys (px, py) and [rbx-8] = scratch),
            // runs MAP_CURSOR_SET_UI inline, restores rbx/rsi/rdi and returns.
            let mut h_set = Vec::new();
            h_set.extend([0x53, 0x56, 0x57, 0x48, 0x83, 0xec, 0x20]); // push rbx,rsi,rdi ; sub rsp, 0x20
            h_set.extend([0x48, 0x89, 0xcf]); // mov rdi, rcx
            h_set.extend([0x48, 0x8d, 0x5a, 0x08]); // lea rbx, [rdx+8]
            let call_site = HARNESS_SET_UI_OFF + h_set.len();
            // Jump into SET_UI block? SET_UI doesn't `ret`, so put a tiny wrapper or copy SET_UI inline!
            // Better: run SET_UI directly at SET_UI_OFF by appending epilogue right after SET_UI_OFF + 36!
            h_set.push(0xe9); // jmp SET_UI_OFF
            h_set.extend(rel(SET_UI_OFF, call_site + 5));
            std::ptr::copy_nonoverlapping(h_set.as_ptr(), page.add(HARNESS_SET_UI_OFF), h_set.len());
            let set_ui_epilogue: [u8; 8] = [0x48, 0x83, 0xc4, 0x20, 0x5f, 0x5e, 0x5b, 0xc3];
            std::ptr::copy_nonoverlapping(
                set_ui_epilogue.as_ptr(),
                page.add(SET_UI_OFF + MAP_CURSOR_SET_UI.bytes.len()),
                set_ui_epilogue.len(),
            );

            // Harness for helper_rdi_phys: fn(controller: *const u8, out_px: *mut [f32; 2])
            let mut h_rdi = Vec::new();
            h_rdi.extend([0x57, 0x48, 0x83, 0xec, 0x20]); // push rdi ; sub rsp, 0x20
            h_rdi.extend([0x48, 0x89, 0xcf]); // mov rdi, rcx
            let c_rdi = HARNESS_RDI_OFF + h_rdi.len();
            h_rdi.push(0xe8); // call helper_rdi_phys
            h_rdi.extend(rel(NORM_OFF + MAP_CURSOR_RDI_HELPER_OFF, c_rdi + 5));
            h_rdi.extend([0xc5, 0xfb, 0x11, 0x02]); // vmovsd [rdx], xmm0
            h_rdi.extend([0x48, 0x83, 0xc4, 0x20, 0x5f, 0xc3]); // add rsp, 0x20 ; pop rdi ; ret
            std::ptr::copy_nonoverlapping(h_rdi.as_ptr(), page.add(HARNESS_RDI_OFF), h_rdi.len());

            // Harness for helper_rsi_phys: fn(controller: *const u8, out_px: *mut [f32; 2])
            let mut h_rsi = Vec::new();
            h_rsi.extend([0x56, 0x48, 0x83, 0xec, 0x20]); // push rsi ; sub rsp, 0x20
            h_rsi.extend([0x48, 0x89, 0xce]); // mov rsi, rcx
            let c_rsi = HARNESS_RSI_OFF + h_rsi.len();
            h_rsi.push(0xe8); // call helper_rsi_phys
            h_rsi.extend(rel(NORM_OFF + MAP_CURSOR_RSI_HELPER_OFF, c_rsi + 5));
            h_rsi.extend([0xc5, 0xfb, 0x11, 0x02]); // vmovsd [rdx], xmm0
            h_rsi.extend([0x48, 0x83, 0xc4, 0x20, 0x5e, 0xc3]); // add rsp, 0x20 ; pop rsi ; ret
            std::ptr::copy_nonoverlapping(h_rsi.as_ptr(), page.add(HARNESS_RSI_OFF), h_rsi.len());

            // Harness for helper_rcx_xmm6_phys: fn(controller: *const u8, out_xmm6: *mut [f32; 4])
            // Preserves callee-saved xmm6, poisons it first to verify upper lanes are zeroed,
            // invokes helper_rcx_xmm6_phys, and stores all 4 lanes to *rdx.
            let mut h_rcx6 = Vec::new();
            h_rcx6.extend([0x48, 0x83, 0xec, 0x38]); // sub rsp, 0x38
            h_rcx6.extend([0xc5, 0xf8, 0x11, 0x74, 0x24, 0x20]); // vmovups [rsp+0x20], xmm6
            h_rcx6.extend([0xc5, 0xc9, 0x76, 0xf6]); // vpcmpeqd xmm6, xmm6, xmm6 (poison all 128 bits)
            let c_rcx6 = HARNESS_RCX_XMM6_OFF + h_rcx6.len();
            h_rcx6.push(0xe8); // call helper_rcx_xmm6_phys
            h_rcx6.extend(rel(NORM_OFF + MAP_CURSOR_RCX_XMM6_HELPER_OFF, c_rcx6 + 5));
            h_rcx6.extend([0xc5, 0xf8, 0x11, 0x32]); // vmovups [rdx], xmm6
            h_rcx6.extend([0xc5, 0xf8, 0x10, 0x74, 0x24, 0x20]); // vmovups xmm6, [rsp+0x20]
            h_rcx6.extend([0x48, 0x83, 0xc4, 0x38, 0xc3]); // add rsp, 0x38 ; ret
            std::ptr::copy_nonoverlapping(h_rcx6.as_ptr(), page.add(HARNESS_RCX_XMM6_OFF), h_rcx6.len());

            let fn_norm: extern "C" fn(*const u8, *mut [f32; 2]) = std::mem::transmute(page.add(NORM_OFF));
            let fn_norm_to_px: extern "C" fn(usize, *mut [f32; 2], *const [f32; 2]) =
                std::mem::transmute(page.add(NORM_TO_PX_OFF));
            let fn_set_ui: extern "C" fn(*mut u8, *mut [f32; 4]) = std::mem::transmute(page.add(HARNESS_SET_UI_OFF));
            let fn_rdi: extern "C" fn(*const u8, *mut [f32; 2]) = std::mem::transmute(page.add(HARNESS_RDI_OFF));
            let fn_rsi: extern "C" fn(*const u8, *mut [f32; 2]) = std::mem::transmute(page.add(HARNESS_RSI_OFF));
            let fn_rcx6: extern "C" fn(*const u8, *mut [f32; 4]) = std::mem::transmute(page.add(HARNESS_RCX_XMM6_OFF));

            let approx = |a: f32, b: f32| (a - b).abs() < 1e-2;
            let cases = [
                (5120u32, 2160u32, [0.5f32, 0.5], [2560.0f32, 1080.0], [1920.0f32, 1080.0]),
                (5120, 2160, [0.25, 0.75], [1280.0, 1620.0], [640.0, 1620.0]),
                (3440, 1440, [0.5, 0.5], [1720.0, 720.0], [1920.0, 1080.0]),
                (1920, 1080, [0.5, 0.5], [960.0, 540.0], [1920.0, 1080.0]),
                (2560, 1600, [0.5, 0.5], [1280.0, 800.0], [1920.0, 1080.0]),
                (5120, 1440, [0.5, 0.5], [2560.0, 720.0], [1920.0, 1080.0]),
            ];
            for (w, h, norm_in, expected_px, expected_ui) in cases {
                let (inv_s, ox, oy) = map_cursor_ui_transform(w, h).unwrap();
                let norm_bytes = map_cursor_norm_code(w, h);
                let to_px_bytes = map_cursor_norm_to_px_code(inv_s, ox, oy);
                let set_ui_bytes = map_cursor_set_ui_code();
                std::ptr::copy_nonoverlapping(norm_bytes.as_ptr(), page.add(NORM_OFF), norm_bytes.len());
                std::ptr::copy_nonoverlapping(to_px_bytes.as_ptr(), page.add(NORM_TO_PX_OFF), to_px_bytes.len());
                std::ptr::copy_nonoverlapping(set_ui_bytes.as_ptr(), page.add(SET_UI_OFF), set_ui_bytes.len());

                let mut controller = [0u8; 0x180];
                controller[0xa8..0xac].copy_from_slice(&norm_in[0].to_le_bytes());
                controller[0xac..0xb0].copy_from_slice(&norm_in[1].to_le_bytes());

                let mut out_norm = [0.0f32; 2];
                fn_norm(controller.as_ptr(), &mut out_norm);
                assert_eq!(out_norm, norm_in);

                let mut out_px = [0.0f32; 2];
                fn_norm_to_px(0, &mut out_px, &norm_in);
                assert!(approx(out_px[0], expected_px[0]) && approx(out_px[1], expected_px[1]));

                let mut stack_buf = [0.0f32, 0.0, out_px[0], out_px[1]];
                fn_set_ui(controller.as_mut_ptr(), &mut stack_buf);
                let ui_x = f32::from_le_bytes(controller[0x140..0x144].try_into().unwrap());
                let ui_y = f32::from_le_bytes(controller[0x144..0x148].try_into().unwrap());
                assert!(approx(ui_x, expected_ui[0]) && approx(ui_y, expected_ui[1]), "{w}x{h}: ui=({ui_x},{ui_y}) expected={expected_ui:?}");
                // Physical [rbx] must remain intact for MAP_CURSOR_PASS_PHYS.
                assert!(approx(stack_buf[2], expected_px[0]) && approx(stack_buf[3], expected_px[1]));

                let mut rdi_px = [0.0f32; 2];
                fn_rdi(controller.as_ptr(), &mut rdi_px);
                assert!(approx(rdi_px[0], expected_px[0]) && approx(rdi_px[1], expected_px[1]));

                let mut rsi_px = [0.0f32; 2];
                fn_rsi(controller.as_ptr(), &mut rsi_px);
                assert!(approx(rsi_px[0], expected_px[0]) && approx(rsi_px[1], expected_px[1]));

                let mut marker_xmm6 = [-1.0f32; 4];
                fn_rcx6(controller.as_ptr(), &mut marker_xmm6);
                assert!(approx(marker_xmm6[0], expected_px[0]) && approx(marker_xmm6[1], expected_px[1]));
                assert_eq!(marker_xmm6[2], 0.0);
                assert_eq!(marker_xmm6[3], 0.0);
            }

            VirtualFree(page.cast(), 0, MEM_RELEASE);
        }
    }
}
