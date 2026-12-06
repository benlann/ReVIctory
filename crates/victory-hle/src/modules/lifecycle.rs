//! The title's life cycle. A console title is never told it is closing:
//! quitting it or launching a new game first constrains it (its
//! constrained-change routines run), then suspends it (its suspend routines
//! run, and it has a second to save) and then ends the process. Closing the
//! title's window does the same here; a new launch then starts `victory`
//! again, which waits for this process to be gone.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]
#![allow(clippy::too_many_arguments)]

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

use windows_sys::Win32::Foundation::{HINSTANCE, HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};
use windows_sys::Win32::UI::WindowsAndMessaging::{self as wm, HMENU};
use windows_sys::core::{PCSTR, PCWSTR, w};

use crate::{HleModule, hle_export};

/// A suspend routine (`quiesced`) or a constrained-change routine
/// (`constrained`): both take a flag and the title's context.
type Routine = extern "system" fn(flag: u8, context: *mut c_void);

/// Registration id, routine and context.
type Registration = (usize, Routine, usize);

/// Each suspend routine.
static ROUTINES: Mutex<Vec<Registration>> = Mutex::new(Vec::new());

/// Each constrained-change routine.
static CONSTRAINED: Mutex<Vec<Registration>> = Mutex::new(Vec::new());

fn routines() -> MutexGuard<'static, Vec<Registration>> {
    ROUTINES.lock().unwrap_or_else(|e| e.into_inner())
}

fn constrained() -> MutexGuard<'static, Vec<Registration>> {
    CONSTRAINED.lock().unwrap_or_else(|e| e.into_inner())
}

/// How long the console lets suspend routines run before it ends the title.
const SUSPEND_DEADLINE: Duration = Duration::from_secs(1);

const ERROR_INVALID_PARAMETER: u32 = 87;

/// Adds `routine` to `list` and writes its registration id.
fn register(
    mut list: MutexGuard<'static, Vec<Registration>>,
    routine: Option<Routine>,
    context: *mut c_void,
    registration: *mut usize,
) -> u32 {
    let Some(routine) = routine else {
        return ERROR_INVALID_PARAMETER;
    };
    if registration.is_null() {
        return ERROR_INVALID_PARAMETER;
    }
    static NEXT: AtomicUsize = AtomicUsize::new(1);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    list.push((id, routine, context as usize));
    // SAFETY: checked non-null; the title passes room for its registration.
    unsafe { registration.write(id) };
    0
}

pub extern "system" fn RegisterAppStateChangeNotification(
    routine: Option<Routine>,
    context: *mut c_void,
    registration: *mut usize,
) -> u32 {
    register(routines(), routine, context, registration)
}

pub extern "system" fn UnregisterAppStateChangeNotification(registration: usize) {
    routines().retain(|&(id, ..)| id != registration);
}

/// The host's own version never calls the routine (a desktop app is never
/// constrained), so a title waiting for it would never suspend.
pub extern "system" fn RegisterAppConstrainedChangeNotification(
    routine: Option<Routine>,
    context: *mut c_void,
    registration: *mut usize,
) -> u32 {
    register(constrained(), routine, context, registration)
}

pub extern "system" fn UnregisterAppConstrainedChangeNotification(registration: usize) {
    constrained().retain(|&(id, ..)| id != registration);
}

/// The window procedure a title window had before ours.
const TITLE_PROC: PCWSTR = w!("victory.wndproc");

pub extern "system" fn CreateWindowExW(
    ex_style: u32,
    class: PCWSTR,
    name: PCWSTR,
    style: u32,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    parent: HWND,
    menu: HMENU,
    instance: HINSTANCE,
    param: *const c_void,
) -> HWND {
    let (ex_style, style) = borderless_style(parent, ex_style, style, width, height);
    let title = if is_picture_window(parent, width, height) { w!("Revictory") } else { name };
    let (x, y, width, height) = fit(parent, x, y, width, height);
    // SAFETY: the title's own arguments, forwarded (the size fitted).
    let hwnd = unsafe {
        wm::CreateWindowExW(
            ex_style, class, title, style, x, y, width, height, parent, menu, instance, param,
        )
    };
    hook(hwnd);
    if parent.is_null() {
        apply_app_icon(hwnd);
    }
    hwnd
}

/// See [`CreateWindowExW`].
pub extern "system" fn CreateWindowExA(
    ex_style: u32,
    class: PCSTR,
    name: PCSTR,
    style: u32,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    parent: HWND,
    menu: HMENU,
    instance: HINSTANCE,
    param: *const c_void,
) -> HWND {
    let (ex_style, style) = borderless_style(parent, ex_style, style, width, height);
    let title = if is_picture_window(parent, width, height) {
        c"Revictory".as_ptr().cast()
    } else {
        name
    };
    let (x, y, width, height) = fit(parent, x, y, width, height);
    // SAFETY: the title's own arguments, forwarded (the size fitted).
    let hwnd = unsafe {
        wm::CreateWindowExA(
            ex_style, class, title, style, x, y, width, height, parent, menu, instance, param,
        )
    };
    hook(hwnd);
    if parent.is_null() {
        apply_app_icon(hwnd);
    }
    hwnd
}

/// Applies the embedded application icon (resource ID 1 in `victory.exe`) to
/// a top-level game window. No-op in test binaries that do not link the icon.
fn apply_app_icon(hwnd: HWND) {
    if hwnd.is_null() {
        return;
    }
    // SAFETY: loads the process's embedded icon resource (if present) and assigns it to `hwnd`.
    unsafe {
        let module = GetModuleHandleW(std::ptr::null());
        if module.is_null() {
            return;
        }
        let big = wm::LoadImageW(
            module,
            1 as PCWSTR,
            wm::IMAGE_ICON,
            wm::GetSystemMetrics(wm::SM_CXICON),
            wm::GetSystemMetrics(wm::SM_CYICON),
            wm::LR_DEFAULTCOLOR,
        );
        if !big.is_null() {
            wm::SendMessageW(hwnd, wm::WM_SETICON, wm::ICON_BIG as WPARAM, big as LPARAM);
        }
        let small = wm::LoadImageW(
            module,
            1 as PCWSTR,
            wm::IMAGE_ICON,
            wm::GetSystemMetrics(wm::SM_CXSMICON),
            wm::GetSystemMetrics(wm::SM_CYSMICON),
            wm::LR_DEFAULTCOLOR,
        );
        if !small.is_null() {
            wm::SendMessageW(hwnd, wm::WM_SETICON, wm::ICON_SMALL as WPARAM, small as LPARAM);
        }
    }
}

/// A console title sizes its window to its render target (
/// the title: 3840x2160 on a Series X), which can exceed the host's screen.
/// A top-level window larger than the work area is shrunk to fit, keeping
/// its proportions, and centred; what it shows is scaled to it (the swap
/// chain stretches). `VICTORY_WINDOW_MAX=WIDTHxHEIGHT` applies a smaller
/// limit without changing the title's render targets.
///
/// Borderless ([`borderless_window`]): the whole primary screen instead.
fn fit(parent: HWND, x: i32, y: i32, width: i32, height: i32) -> (i32, i32, i32, i32) {
    if borderless_window(parent, width, height) {
        // SAFETY: plain queries. The primary screen's top left is (0, 0).
        let screen = unsafe {
            (wm::GetSystemMetrics(wm::SM_CXSCREEN), wm::GetSystemMetrics(wm::SM_CYSCREEN))
        };
        if screen.0 > 0 && screen.1 > 0 {
            tracing::info!(width, height, screen = ?screen, "title window borderless over the primary screen (VICTORY_BORDERLESS)");
            return (0, 0, screen.0, screen.1);
        }
    }
    let mut area = RECT::default();
    // SAFETY: `area` receives the primary monitor's work area.
    let known =
        unsafe { wm::SystemParametersInfoW(wm::SPI_GETWORKAREA, 0, (&raw mut area).cast(), 0) };
    let limit = window_limit();
    let fitted = fit_with_limit(&area, width, height, limit);
    if !parent.is_null() || known == 0 || fitted == (width, height) {
        return (x, y, width, height);
    }
    tracing::info!(width, height, to = ?fitted, ?limit, "title window fitted to the screen");
    let (w, h) = fitted;
    let left = area.left + (area.right - area.left - w) / 2;
    let top = area.top + (area.bottom - area.top - h) / 2;
    (left, top, w, h)
}

/// Whether a window the title makes becomes borderless over the primary
/// screen (`VICTORY_BORDERLESS=1`, [`victory_gpu::borderless`]): a top-level
/// one of at least 1280x720, the size of its pictures (3840x2160).
fn borderless_window(parent: HWND, width: i32, height: i32) -> bool {
    victory_gpu::borderless() && is_picture_window(parent, width, height)
}

fn is_picture_window(parent: HWND, width: i32, height: i32) -> bool {
    parent.is_null() && width >= 1280 && height >= 720
}

/// The title's styles, or for a borderless window ([`borderless_window`])
/// a popup without a frame (that can still be minimized and closed from the
/// taskbar).
fn borderless_style(parent: HWND, ex_style: u32, style: u32, width: i32, height: i32) -> (u32, u32) {
    if !borderless_window(parent, width, height) {
        return (ex_style, style);
    }
    popup_styles(ex_style, style)
}

fn popup_styles(ex_style: u32, style: u32) -> (u32, u32) {
    let edges = wm::WS_EX_DLGMODALFRAME | wm::WS_EX_WINDOWEDGE | wm::WS_EX_CLIENTEDGE | wm::WS_EX_STATICEDGE;
    let kept = style & (wm::WS_VISIBLE | wm::WS_CLIPCHILDREN | wm::WS_CLIPSIBLINGS);
    (ex_style & !edges, wm::WS_POPUP | wm::WS_SYSMENU | wm::WS_MINIMIZEBOX | kept)
}

fn parse_window_limit(value: &str) -> Option<(i32, i32)> {
    let (width, height) = value.trim().split_once(['x', 'X'])?;
    let (width, height) = (width.trim().parse().ok()?, height.trim().parse().ok()?);
    (width > 0 && height > 0).then_some((width, height))
}

fn window_limit() -> Option<(i32, i32)> {
    static LIMIT: std::sync::OnceLock<Option<(i32, i32)>> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        let value = std::env::var_os("VICTORY_WINDOW_MAX")?;
        let parsed = value.to_str().and_then(parse_window_limit);
        if parsed.is_none() {
            tracing::warn!(
                ?value,
                "ignoring invalid VICTORY_WINDOW_MAX; expected positive WIDTHxHEIGHT"
            );
        }
        parsed
    })
}

fn fit_with_limit(
    area: &RECT,
    width: i32,
    height: i32,
    limit: Option<(i32, i32)>,
) -> (i32, i32) {
    let Some((max_width, max_height)) = limit else {
        return fit_into(area, width, height);
    };
    let bounded = RECT {
        left: 0,
        top: 0,
        right: (area.right - area.left).min(max_width),
        bottom: (area.bottom - area.top).min(max_height),
    };
    fit_into(&bounded, width, height)
}

/// `width` x `height` scaled down to fit `area`, or unchanged if it fits
/// (or is `CW_USEDEFAULT`).
fn fit_into(area: &RECT, width: i32, height: i32) -> (i32, i32) {
    let (aw, ah) = (area.right - area.left, area.bottom - area.top);
    if width <= 0 || height <= 0 || aw <= 0 || ah <= 0 || (width <= aw && height <= ah) {
        return (width, height);
    }
    let scale = f64::min(
        f64::from(aw) / f64::from(width),
        f64::from(ah) / f64::from(height),
    );
    (
        (f64::from(width) * scale) as i32,
        (f64::from(height) * scale) as i32,
    )
}

/// Puts our procedure in front of the title's.
fn hook(hwnd: HWND) {
    if hwnd.is_null() {
        return;
    }
    // SAFETY: a window this thread just created. The title's procedure is
    // stored before ours can run.
    unsafe {
        let title = wm::GetWindowLongPtrW(hwnd, wm::GWLP_WNDPROC);
        wm::SetPropW(hwnd, TITLE_PROC, title as *mut c_void);
        wm::SetWindowLongPtrW(hwnd, wm::GWLP_WNDPROC, window_proc as *const () as isize);
    }
    detach_ime(hwnd);
}

/// Detaches the Windows IME from `hwnd` so CJK input methods (Microsoft
/// Pinyin, Sogou, …) never pop up candidate boxes over the game or take the
/// keyboard from it. Opt out with `VICTORY_IME_DETACH=0`.
///
/// Ported from gamingwithhomie/larp #263 (GPL-3.0-or-later).
fn detach_ime(hwnd: HWND) {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let enabled = *ENABLED.get_or_init(|| {
        ime_detach_wanted(std::env::var("VICTORY_IME_DETACH").ok().as_deref())
    });
    if !enabled || hwnd.is_null() {
        return;
    }
    #[link(name = "imm32")]
    unsafe extern "system" {
        fn ImmAssociateContextEx(hwnd: HWND, himc: *mut c_void, flags: u32) -> i32;
    }
    // SAFETY: `hwnd` is a valid window handle on this thread; a null HIMC
    // with flags 0 detaches the IME from this window only.
    unsafe {
        let _ = ImmAssociateContextEx(hwnd, std::ptr::null_mut(), 0);
    }
}

/// Whether the switch asks for the IME detach: on unless `VICTORY_IME_DETACH`
/// is `0`.
fn ime_detach_wanted(value: Option<&str>) -> bool {
    value.map(str::trim) != Some("0")
}

extern "system" fn window_proc(
    hwnd: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    // The overlay's keys (F1 menu, F3 HUD) and, while its menu is open, the
    // keyboard and the mouse: the title sees none of them then.
    #[cfg(windows)]
    if let Some(answer) = victory_gpu::overlay::input::message(hwnd as isize, message, wparam, lparam) {
        return answer;
    }
    // In-world phone YouTube app: F7 quick-toggle when phone is up, and full
    // keyboard/mouse forwarding while YouTube is open.
    #[cfg(windows)]
    if let Some(answer) = phone_youtube_message(hwnd, message, wparam, lparam) {
        return answer;
    }
    // A CJK input method may re-attach itself whenever the window is focused;
    // detach it again (a no-op unless `VICTORY_IME_DETACH=0`).
    if message == wm::WM_SETFOCUS {
        detach_ime(hwnd);
    }
    // A user close (close button, Alt+F4, window or taskbar menu); a
    // console title never sees one, nor a WM_CLOSE from it.
    if message == wm::WM_SYSCOMMAND && wparam & 0xFFF0 == wm::SC_CLOSE as usize {
        end_title("window closed", Box::new(|| {}));
        return 0;
    }
    // Alt or F10 puts a window into menu mode: the system runs a modal menu
    // loop on the thread that owns the window, which is the title's. The
    // title then stops (no frames, no input) until a key ends the loop, and
    // nothing shows it, since the window has no menu bar;
    // the title aborts itself about half a minute later. A console has no window
    // menu. The mouse still opens it from the title bar.
    if message == wm::WM_SYSCOMMAND && wparam & 0xFFF0 == wm::SC_KEYMENU as usize {
        return 0;
    }
    // Moving the mouse (>= 4 px from the last position, so synthetic focus
    // WM_MOUSEMOVE messages are ignored) or clicking restores the cursor after
    // controller input auto-hid it.
    if matches!(
        message,
        wm::WM_MOUSEMOVE
            | wm::WM_LBUTTONDOWN
            | wm::WM_RBUTTONDOWN
            | wm::WM_MBUTTONDOWN
            | wm::WM_XBUTTONDOWN
            | wm::WM_MOUSEWHEEL
    ) {
        let moved = if message == wm::WM_MOUSEMOVE {
            use std::sync::atomic::AtomicI32;
            static LAST_X: AtomicI32 = AtomicI32::new(i32::MIN);
            static LAST_Y: AtomicI32 = AtomicI32::new(i32::MIN);
            let x = (lparam as i16) as i32;
            let y = ((lparam >> 16) as i16) as i32;
            let px = LAST_X.load(Ordering::Relaxed);
            let py = LAST_Y.load(Ordering::Relaxed);
            if px == i32::MIN {
                LAST_X.store(x, Ordering::Relaxed);
                LAST_Y.store(y, Ordering::Relaxed);
                false
            } else if (x - px).abs() >= 4 || (y - py).abs() >= 4 {
                LAST_X.store(x, Ordering::Relaxed);
                LAST_Y.store(y, Ordering::Relaxed);
                true
            } else {
                false
            }
        } else {
            true
        };
        if moved && super::gameinput::note_mouse_activity() {
            let set_lparam = (wm::HTCLIENT as isize) | ((wm::WM_MOUSEMOVE as isize) << 16);
            // SAFETY: asynchronous post to our own window on its UI thread.
            unsafe {
                let _ = wm::PostMessageW(hwnd, wm::WM_SETCURSOR, hwnd as usize, set_lparam);
            }
        }
    }
    // Auto-hide the Windows cursor inside the game window's client area while
    // GTA mouse-look lock (`~` / `F2`), Free-Cam mouse aim, physical
    // controller usage or the menu's "Hide cursor" is active, and restore it
    // immediately when released.
    if message == wm::WM_SETCURSOR && (lparam as u32 & 0xFFFF) == wm::HTCLIENT {
        static CURSOR_HIDDEN: AtomicBool = AtomicBool::new(false);
        if (super::gameinput::cursor_locked() || victory_gpu::overlay::hide_cursor())
            && !victory_gpu::phone_screen::is_capturing_input()
        {
            CURSOR_HIDDEN.store(true, Ordering::Relaxed);
            // SAFETY: hides the cursor only inside our client area on the UI thread.
            unsafe { wm::SetCursor(std::ptr::null_mut()) };
            return 1;
        }
        if CURSOR_HIDDEN.swap(false, Ordering::Relaxed) {
            // SAFETY: let the title's procedure restore its cursor first; if it
            // leaves none set, fall back to the standard arrow.
            let res = unsafe {
                let title = wm::GetPropW(hwnd, TITLE_PROC);
                let title = std::mem::transmute::<*mut c_void, wm::WNDPROC>(title);
                wm::CallWindowProcW(title, hwnd, message, wparam, lparam)
            };
            // SAFETY: runs on this window's UI thread; restores the standard
            // arrow cursor if the title's window procedure left none set.
            unsafe {
                if wm::GetCursor().is_null() {
                    let arrow = wm::LoadCursorW(std::ptr::null_mut(), wm::IDC_ARROW);
                    wm::SetCursor(arrow);
                }
            }
            return res;
        }
    }
    // SAFETY: the procedure `hook` stored, called the way the system would.
    unsafe {
        let title = wm::GetPropW(hwnd, TITLE_PROC);
        if message == wm::WM_NCDESTROY {
            wm::RemovePropW(hwnd, TITLE_PROC);
        }
        let title = std::mem::transmute::<*mut c_void, wm::WNDPROC>(title);
        wm::CallWindowProcW(title, hwnd, message, wparam, lparam)
    }
}

/// Handles F7 quick-toggle and forwards mouse/keyboard input to the embedded
/// WebView2 YouTube phone app while it is open.
#[cfg(windows)]
fn phone_youtube_message(
    hwnd: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> Option<LRESULT> {
    use victory_gpu::phone_screen::{self, PhoneInput};
    const VK_F7: usize = 0x76;
    const VK_ESCAPE: usize = 0x1B;

    if message == wm::WM_KEYDOWN
        && wparam == VK_F7
        && (lparam & (1 << 30)) == 0
        && phone_screen::feature_enabled()
    {
        phone_screen::toggle_youtube_via_f7("wm_keydown");
        return Some(0);
    }
    if !phone_screen::is_capturing_input() {
        return None;
    }

    let norm_xy = |lp: LPARAM| -> (f32, f32) {
        let mut rect = windows_sys::Win32::Foundation::RECT::default();
        // SAFETY: plain client-rect query of our window.
        unsafe { wm::GetClientRect(hwnd, &mut rect) };
        let w = (rect.right - rect.left).max(1) as f32;
        let h = (rect.bottom - rect.top).max(1) as f32;
        let x = (lp as u16 as i16) as f32;
        let y = ((lp >> 16) as u16 as i16) as f32;
        ((x / w).clamp(0.0, 1.0), (y / h).clamp(0.0, 1.0))
    };

    match message {
        wm::WM_KEYDOWN | wm::WM_SYSKEYDOWN => {
            if wparam == VK_ESCAPE {
                phone_screen::set_youtube_open(false);
                return Some(0);
            }
            phone_screen::push_input(PhoneInput::Key {
                vk: wparam as u16,
                down: true,
            });
            Some(0)
        }
        wm::WM_KEYUP | wm::WM_SYSKEYUP => {
            phone_screen::push_input(PhoneInput::Key {
                vk: wparam as u16,
                down: false,
            });
            Some(0)
        }
        wm::WM_CHAR => {
            if let Some(ch) = char::from_u32(wparam as u32)
                && !ch.is_control()
            {
                phone_screen::push_input(PhoneInput::Char(ch));
            }
            Some(0)
        }
        wm::WM_MOUSEMOVE => {
            use std::sync::atomic::AtomicU32;
            static LAST_MOUSE_PX: AtomicU32 = AtomicU32::new(u32::MAX);
            let px = (lparam as u16 as i16) as i32;
            let py = ((lparam >> 16) as u16 as i16) as i32;
            let packed = ((px as u16 as u32) << 16) | (py as u16 as u32);
            let prev = LAST_MOUSE_PX.swap(packed, Ordering::Relaxed);
            if prev != u32::MAX {
                let prev_x = (prev >> 16) as u16 as i16 as i32;
                let prev_y = (prev & 0xffff) as u16 as i16 as i32;
                // Ignore synthetic or sub-2px WM_MOUSEMOVE so gamepad stick
                // cursor movement never snaps back to a stationary OS cursor.
                if (px - prev_x).abs() < 2 && (py - prev_y).abs() < 2 {
                    return Some(0);
                }
            }
            let (nx, ny) = norm_xy(lparam);
            phone_screen::set_cursor_norm(nx, ny, true);
            phone_screen::push_input(PhoneInput::MouseMove { nx, ny });
            Some(0)
        }
        wm::WM_LBUTTONDOWN => {
            let (nx, ny) = norm_xy(lparam);
            phone_screen::set_cursor_norm(nx, ny, true);
            phone_screen::push_input(PhoneInput::MouseButton {
                nx,
                ny,
                down: true,
                right: false,
            });
            Some(0)
        }
        wm::WM_LBUTTONUP => {
            let (nx, ny) = norm_xy(lparam);
            phone_screen::set_cursor_norm(nx, ny, true);
            phone_screen::push_input(PhoneInput::MouseButton {
                nx,
                ny,
                down: false,
                right: false,
            });
            Some(0)
        }
        wm::WM_RBUTTONDOWN => {
            let (nx, ny) = norm_xy(lparam);
            phone_screen::push_input(PhoneInput::MouseButton {
                nx,
                ny,
                down: true,
                right: true,
            });
            Some(0)
        }
        wm::WM_RBUTTONUP => {
            let (nx, ny) = norm_xy(lparam);
            phone_screen::push_input(PhoneInput::MouseButton {
                nx,
                ny,
                down: false,
                right: true,
            });
            Some(0)
        }
        wm::WM_MOUSEWHEEL => {
            let delta = ((wparam >> 16) as u16 as i16) as i32;
            phone_screen::push_input(PhoneInput::MouseWheel { delta_y: delta });
            Some(0)
        }
        _ => None,
    }
}

/// Suspends the title as the console does when it ends it, runs `then`
/// (once), then ends the process. Returns at once; later calls do nothing.
pub(crate) fn end_title(why: &'static str, then: Box<dyn FnOnce() + Send>) {
    static ENDING: AtomicBool = AtomicBool::new(false);
    if ENDING.swap(true, Ordering::SeqCst) {
        return;
    }
    let constrain = constrained().clone();
    let suspend = routines().clone();
    tracing::info!(
        constrained = constrain.len(),
        routines = suspend.len(),
        "{why}: suspending the title"
    );
    // Whoever comes first (the routines or the deadline) runs `then`; the
    // other waits for it, so the process never ends halfway through.
    let then = std::sync::Arc::new(Mutex::new(Some(then)));
    let finish = move |how: &str| {
        let mut then = then.lock().unwrap_or_else(|e| e.into_inner());
        tracing::info!("{how}; ending the title");
        if let Some(then) = then.take() {
            then();
        }
        end();
    };
    let late = finish.clone();
    // Not on the calling thread: titles hand the suspend to their window
    // thread and wait for it inside the routine.
    std::thread::spawn(move || {
        constrain_then_suspend(&constrain, &suspend);
        finish("title suspended");
    });
    std::thread::spawn(move || {
        std::thread::sleep(SUSPEND_DEADLINE);
        late("title did not finish suspending in time");
    });
}

/// Runs the constrained-change routines (constrained), then the suspend
/// routines (quiesced), as the console does when it suspends a title.
/// Grand Theft Auto VI's suspend routine waits for a state that only its
/// constrained routine brings about; called alone it never returns.
fn constrain_then_suspend(constrain: &[Registration], suspend: &[Registration]) {
    for &(_, routine, context) in constrain.iter().chain(suspend) {
        routine(1, context as *mut c_void);
    }
}

/// Set in the environment of a relaunched `victory`: an inherited handle
/// of the process it replaces.
const RELAUNCHED_FROM: &str = "VICTORY_RELAUNCHED_FROM";

/// Starts `victory` again with `args` (after the title has suspended); the
/// new process waits until this one has ended.
pub(crate) fn relaunch(args: Vec<std::ffi::OsString>) {
    use windows_sys::Win32::Foundation::{DUPLICATE_SAME_ACCESS, DuplicateHandle, HANDLE};
    let mut me: HANDLE = std::ptr::null_mut();
    // SAFETY: an inheritable duplicate of our own process handle.
    let duplicated = unsafe {
        DuplicateHandle(
            GetCurrentProcess(),
            GetCurrentProcess(),
            GetCurrentProcess(),
            &mut me,
            0,
            1,
            DUPLICATE_SAME_ACCESS,
        )
    } != 0;
    let spawned = std::env::current_exe().and_then(|exe| {
        let mut command = std::process::Command::new(exe);
        command.args(&args);
        if duplicated {
            command.env(RELAUNCHED_FROM, (me as usize).to_string());
        }
        command.spawn()
    });
    match spawned {
        Ok(child) => tracing::info!(pid = child.id(), ?args, "relaunched"),
        Err(e) => tracing::warn!(%e, "relaunch failed; the title just ends"),
    }
}

/// In a relaunched `victory`: waits (30 s at most) for the process it
/// replaces to be gone, so the two never share the title's files.
pub fn wait_for_previous() {
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::System::Threading::WaitForSingleObject;
    let Some(handle) = std::env::var(RELAUNCHED_FROM)
        .ok()
        .and_then(|h| h.parse::<usize>().ok())
    else {
        return;
    };
    // SAFETY: removing our own variable before any other thread reads it.
    unsafe { std::env::remove_var(RELAUNCHED_FROM) };
    let handle = handle as HANDLE;
    // SAFETY: the inherited process handle the previous process gave us.
    unsafe {
        WaitForSingleObject(handle, 30_000);
        CloseHandle(handle);
    }
}

fn end() {
    // Compiled host pipelines kept for the next run.
    #[cfg(windows)]
    victory_gpu::pipeline::save_pipeline_cache();
    // SAFETY: ends this process, as the console ends a suspended title. A run
    // asked to start again from the menu leaves [`victory_core::restart::AGAIN`],
    // which the launcher starts the game again on.
    unsafe { TerminateProcess(GetCurrentProcess(), victory_core::restart::exit_code(0) as u32) };
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "lifecycle",
        dlls: &[
            "api-ms-win-core-psm-appnotify-*",
            "ext-ms-win-rtcore-ntuser-window-*",
        ],
        exports: vec![
            hle_export!(RegisterAppStateChangeNotification),
            hle_export!(UnregisterAppStateChangeNotification),
            hle_export!(RegisterAppConstrainedChangeNotification),
            hle_export!(UnregisterAppConstrainedChangeNotification),
            hle_export!(CreateWindowExW),
            hle_export!(CreateWindowExA),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    extern "system" fn noop(_: u8, _: *mut c_void) {}

    #[test]
    fn registrations_come_and_go() {
        let (mut a, mut b) = (0, 0);
        assert_eq!(
            RegisterAppStateChangeNotification(Some(noop), std::ptr::null_mut(), &mut a),
            0
        );
        assert_eq!(
            RegisterAppStateChangeNotification(Some(noop), std::ptr::null_mut(), &mut b),
            0
        );
        UnregisterAppStateChangeNotification(a);
        let left: Vec<_> = routines().iter().map(|r| r.0).collect();
        assert_eq!(left, [b]);
    }

    #[test]
    fn constrained_registrations_come_and_go() {
        let (mut a, mut b) = (0, 0);
        assert_eq!(
            RegisterAppConstrainedChangeNotification(Some(noop), std::ptr::null_mut(), &mut a),
            0
        );
        assert_eq!(
            RegisterAppConstrainedChangeNotification(Some(noop), std::ptr::null_mut(), &mut b),
            0
        );
        assert_eq!(
            RegisterAppConstrainedChangeNotification(None, std::ptr::null_mut(), &mut a),
            ERROR_INVALID_PARAMETER
        );
        UnregisterAppConstrainedChangeNotification(a);
        let left: Vec<_> = constrained().iter().map(|r| r.0).collect();
        assert_eq!(left, [b]);
    }

    /// What `recording_routine` saw: (context, flag) per call, in order.
    static CALLS: Mutex<Vec<(usize, u8)>> = Mutex::new(Vec::new());

    extern "system" fn recording_routine(flag: u8, context: *mut c_void) {
        CALLS.lock().unwrap().push((context as usize, flag));
    }

    #[test]
    fn constrained_routines_run_before_suspend_routines() {
        let r: Routine = recording_routine;
        constrain_then_suspend(&[(1, r, 10), (2, r, 11)], &[(3, r, 20), (4, r, 21)]);
        assert_eq!(*CALLS.lock().unwrap(), [(10, 1), (11, 1), (20, 1), (21, 1)]);
    }

    #[test]
    fn oversized_windows_shrink_to_the_screen() {
        let area = RECT {
            left: 0,
            top: 0,
            right: 1920,
            bottom: 1040,
        };
        assert_eq!(fit_into(&area, 3840, 2160), (1848, 1040));
        assert_eq!(fit_into(&area, 1280, 720), (1280, 720));
        assert_eq!(
            fit_into(&area, wm::CW_USEDEFAULT, 0),
            (wm::CW_USEDEFAULT, 0)
        );
    }

    /// The ultrawide case: the title's 3840x2160 on a 5120x2160 screen,
    /// work area 5120x2112 (taskbar), keeps 16:9 in a window, a little
    /// smaller than the picture.
    #[test]
    fn a_4k_window_on_an_ultrawide_screen_keeps_16_9() {
        let area = RECT {
            left: 0,
            top: 0,
            right: 5120,
            bottom: 2112,
        };
        assert_eq!(fit_into(&area, 3840, 2160), (3754, 2112));
    }

    /// Borderless: the title's own window loses its frame (but can still be
    /// minimized and closed); small or child windows keep theirs.
    #[test]
    fn borderless_windows_are_popups_without_edges() {
        let null = std::ptr::null_mut();
        assert!(is_picture_window(null, 3840, 2160));
        assert!(is_picture_window(null, 1280, 720));
        assert!(!is_picture_window(null, 640, 480));
        assert!(!is_picture_window(0x10 as HWND, 3840, 2160));
        let overlapped = wm::WS_OVERLAPPEDWINDOW | wm::WS_VISIBLE | wm::WS_CLIPCHILDREN;
        let (ex, style) = popup_styles(wm::WS_EX_WINDOWEDGE | wm::WS_EX_APPWINDOW, overlapped);
        assert_eq!(ex, wm::WS_EX_APPWINDOW);
        assert_eq!(style, wm::WS_POPUP | wm::WS_SYSMENU | wm::WS_MINIMIZEBOX | wm::WS_VISIBLE | wm::WS_CLIPCHILDREN);
        assert_eq!(style & (wm::WS_CAPTION | wm::WS_THICKFRAME | wm::WS_MAXIMIZEBOX), 0);
    }

    #[test]
    fn configured_window_limit_fits_4k_into_1080p() {
        let area = RECT {
            left: 100,
            top: 50,
            right: 2660,
            bottom: 1490,
        };
        assert_eq!(fit_with_limit(&area, 3840, 2160, Some((1920, 1080))), (1920, 1080));
        assert_eq!(fit_with_limit(&area, 640, 480, Some((1920, 1080))), (640, 480));
        assert_eq!(fit_with_limit(&area, 3840, 2160, None), (2560, 1440));
    }

    #[test]
    fn configured_window_limit_still_respects_the_work_area() {
        let area = RECT {
            left: 0,
            top: 0,
            right: 1920,
            bottom: 1040,
        };
        assert_eq!(fit_with_limit(&area, 3840, 2160, Some((2560, 1440))), (1848, 1040));
        assert_eq!(
            fit_with_limit(&area, wm::CW_USEDEFAULT, 0, Some((1920, 1080))),
            (wm::CW_USEDEFAULT, 0)
        );
    }

    #[test]
    fn configured_window_limit_preserves_non_widescreen_proportions() {
        let area = RECT {
            left: 0,
            top: 0,
            right: 2560,
            bottom: 1440,
        };
        assert_eq!(fit_with_limit(&area, 1600, 1200, Some((1920, 1080))), (1440, 1080));
    }

    #[test]
    fn window_limit_requires_two_positive_dimensions() {
        assert_eq!(parse_window_limit("1920x1080"), Some((1920, 1080)));
        assert_eq!(parse_window_limit(" 1920 X 1080 "), Some((1920, 1080)));
        for bad in [
            "",
            "1920",
            "0x1080",
            "1920x0",
            "-1x1080",
            "1920x-1",
            "1920x1080x2",
            "2147483648x1080",
        ] {
            assert_eq!(parse_window_limit(bad), None, "{bad}");
        }
    }

    #[test]
    fn hooked_windows_still_reach_the_title_procedure() {
        let null = std::ptr::null_mut();
        let hwnd = CreateWindowExW(
            0,
            w!("STATIC"),
            w!("before"),
            0,
            0,
            0,
            10,
            10,
            null,
            null,
            null,
            std::ptr::null(),
        );
        assert!(!hwnd.is_null());
        let mut text = [0u16; 16];
        // SAFETY: our window; the buffer holds 16 characters.
        unsafe {
            wm::SetWindowTextW(hwnd, w!("after"));
            let n = wm::GetWindowTextW(hwnd, text.as_mut_ptr(), 16);
            assert_eq!(String::from_utf16_lossy(&text[..n as usize]), "after");
            assert!(!wm::GetPropW(hwnd, TITLE_PROC).is_null());
            wm::DestroyWindow(hwnd);
        }
    }

    #[test]
    fn picture_windows_are_titled_revictory() {
        let null = std::ptr::null_mut();
        let hwnd = CreateWindowExW(
            0,
            w!("STATIC"),
            w!("Original Title"),
            0,
            0,
            0,
            1280,
            720,
            null,
            null,
            null,
            std::ptr::null(),
        );
        assert!(!hwnd.is_null());
        let mut text = [0u16; 32];
        // SAFETY: our window; the buffer holds 32 characters.
        unsafe {
            let n = wm::GetWindowTextW(hwnd, text.as_mut_ptr(), 32);
            assert_eq!(String::from_utf16_lossy(&text[..n as usize]), "Revictory");
            wm::DestroyWindow(hwnd);
        }
    }

    /// The IME detach is on unless the switch says `0`.
    #[test]
    fn the_ime_detach_switch_is_on_unless_asked_off() {
        assert!(ime_detach_wanted(None));
        assert!(ime_detach_wanted(Some("1")));
        assert!(ime_detach_wanted(Some("yes")));
        assert!(!ime_detach_wanted(Some("0")));
        assert!(!ime_detach_wanted(Some(" 0 ")));
    }

    /// A hooked window takes focus with the IME detached and still reaches
    /// the title's procedure (and is destroyed) as before.
    #[test]
    fn a_focused_window_still_reaches_the_title_procedure() {
        let null = std::ptr::null_mut();
        let hwnd = CreateWindowExW(
            0,
            w!("STATIC"),
            w!("focus"),
            0,
            0,
            0,
            10,
            10,
            null,
            null,
            null,
            std::ptr::null(),
        );
        assert!(!hwnd.is_null());
        // SAFETY: our window, owned by this thread, so the message is handled
        // before SendMessageW returns.
        unsafe {
            wm::SendMessageW(hwnd, wm::WM_SETFOCUS, 0, 0);
            assert!(!wm::GetPropW(hwnd, TITLE_PROC).is_null());
            wm::DestroyWindow(hwnd);
        }
    }

    thread_local! {
        /// The system commands `recording` received, low four bits cleared.
        static COMMANDS: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    /// Stands in for a title's procedure: notes system commands and acts
    /// on none of them (no menu loop, no minimising).
    extern "system" fn recording(
        hwnd: HWND,
        message: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        if message == wm::WM_SYSCOMMAND {
            COMMANDS.with(|c| c.borrow_mut().push(wparam & 0xFFF0));
            return 0;
        }
        // SAFETY: the system's default procedure, called as the system would.
        unsafe { wm::DefWindowProcW(hwnd, message, wparam, lparam) }
    }

    #[test]
    fn the_keyboard_menu_never_reaches_the_title() {
        let null = std::ptr::null_mut();
        let hwnd = CreateWindowExW(
            0,
            w!("STATIC"),
            w!("menu"),
            0,
            0,
            0,
            10,
            10,
            null,
            null,
            null,
            std::ptr::null(),
        );
        assert!(!hwnd.is_null());
        // SAFETY: our window, owned by this thread, so each message is
        // handled before SendMessageW returns. `recording` stands in for the
        // title's procedure and the original is put back before the window
        // is destroyed.
        unsafe {
            let title = wm::GetPropW(hwnd, TITLE_PROC);
            wm::SetPropW(hwnd, TITLE_PROC, recording as *const () as *mut c_void);
            let command = |c: u32, key: u8| {
                wm::SendMessageW(hwnd, wm::WM_SYSCOMMAND, c as usize, LPARAM::from(key))
            };
            command(wm::SC_KEYMENU, 0); // Alt or F10
            command(wm::SC_KEYMENU, b' '); // Alt+Space
            command(wm::SC_KEYMENU | 1, 0); // the low bits are the system's
            command(wm::SC_MINIMIZE, 0);
            wm::SetPropW(hwnd, TITLE_PROC, title);
            wm::DestroyWindow(hwnd);
        }
        let seen = COMMANDS.with(|c| c.borrow().clone());
        assert_eq!(seen, [wm::SC_MINIMIZE as usize]);
    }
}
