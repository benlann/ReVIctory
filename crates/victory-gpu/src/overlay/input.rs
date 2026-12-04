//! The overlay's input: the title's window procedure asks [`message`] first
//! (`victory_hle::modules::lifecycle`, and the window of ours when the title
//! made none). F1 and F3 are taken there; while the menu is open every
//! keyboard and mouse message is kept from the title and queued for egui,
//! and the cursor is the arrow (or what egui asks for).
//!
//! Without a window procedure of ours in front (no message seen yet) the
//! presenting thread looks at the keys and the cursor itself ([`poll`]).

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicU8, Ordering::Relaxed};

use windows_sys::Win32::Foundation::{HWND, POINT, RECT};
use windows_sys::Win32::Graphics::Gdi::ScreenToClient;
use windows_sys::Win32::UI::Input::KeyboardAndMouse::*;
use windows_sys::Win32::UI::WindowsAndMessaging::*;

/// A message of the window, kept for the next egui frame. Positions are
/// shares of the client area (0..1), as the picture may be scaled to it.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Raw {
    Moved([f32; 2]),
    Button { at: [f32; 2], button: u8, pressed: bool },
    Wheel([f32; 2]),
    Key { vk: u16, pressed: bool, repeat: bool },
    Text(String),
    Gone,
}

/// Modifier keys as a message found them: alt, ctrl, shift.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Mods {
    pub(crate) alt: bool,
    pub(crate) ctrl: bool,
    pub(crate) shift: bool,
}

/// At most this many messages wait (the presenting thread may stall).
const MOST: usize = 1024;

/// `WM_MOUSELEAVE` (in the system's headers with the tracking calls).
const MOUSE_LEAVE: u32 = 0x02A3;

static QUEUE: Mutex<Vec<(Raw, Mods)>> = Mutex::new(Vec::new());
/// The window messages come from.
static WINDOW: AtomicIsize = AtomicIsize::new(0);
/// The window the title's messages come from (`0` before one is made).
pub(crate) fn window() -> windows_sys::Win32::Foundation::HWND {
    WINDOW.load(Relaxed) as windows_sys::Win32::Foundation::HWND
}

/// A message has come through [`message`]: the keys are taken there.
static SEEN: AtomicBool = AtomicBool::new(false);
/// A high surrogate waiting for its low half.
static HIGH: std::sync::atomic::AtomicU16 = std::sync::atomic::AtomicU16::new(0);
/// The cursor egui asks for ([`Cursor`]).
static CURSOR: AtomicU8 = AtomicU8::new(0);

/// The cursors the menu shows.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(crate) enum Cursor {
    Arrow = 0,
    Text = 1,
    Hand = 2,
    SizeWe = 3,
    SizeNs = 4,
    SizeAll = 5,
}

pub(crate) fn set_cursor(cursor: Cursor) {
    CURSOR.store(cursor as u8, Relaxed);
}

fn cursor_id() -> windows_sys::core::PCWSTR {
    match CURSOR.load(Relaxed) {
        1 => IDC_IBEAM,
        2 => IDC_HAND,
        3 => IDC_SIZEWE,
        4 => IDC_SIZENS,
        5 => IDC_SIZEALL,
        _ => IDC_ARROW,
    }
}

fn push(raw: Raw, mods: Mods) {
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if queue.len() < MOST {
        queue.push((raw, mods));
    }
}

/// The messages since the last call.
pub(crate) fn take() -> Vec<(Raw, Mods)> {
    std::mem::take(&mut *QUEUE.lock().unwrap_or_else(|e| e.into_inner()))
}

fn mods() -> Mods {
    // SAFETY: plain queries of this thread's key state.
    let down = |vk: VIRTUAL_KEY| unsafe { GetKeyState(i32::from(vk)) } < 0;
    Mods { alt: down(VK_MENU), ctrl: down(VK_CONTROL), shift: down(VK_SHIFT) }
}

/// A point of the client area as shares of it.
fn share(hwnd: HWND, x: i32, y: i32) -> [f32; 2] {
    let mut rect = RECT::default();
    // SAFETY: a window of this process and room for the answer.
    unsafe { GetClientRect(hwnd, &mut rect) };
    let w = (rect.right - rect.left).max(1) as f32;
    let h = (rect.bottom - rect.top).max(1) as f32;
    [x as f32 / w, y as f32 / h]
}

fn point(lparam: isize) -> (i32, i32) {
    (i32::from(lparam as u16 as i16), i32::from((lparam >> 16) as u16 as i16))
}

/// What our window procedure does with `msg` before the title's: `Some`
/// with the answer if the title is not to see it. `hwnd` is the window's
/// handle as an integer.
pub fn message(hwnd: isize, msg: u32, wparam: usize, lparam: isize) -> Option<isize> {
    if !super::enabled() {
        return None;
    }
    let window = hwnd as HWND;
    WINDOW.store(hwnd, Relaxed);
    SEEN.store(true, Relaxed);
    let key_down = matches!(msg, WM_KEYDOWN | WM_SYSKEYDOWN);
    let key_up = matches!(msg, WM_KEYUP | WM_SYSKEYUP);
    if key_down || key_up {
        let vk = wparam as u16;
        let repeat = lparam & (1 << 30) != 0;
        if vk == VK_F1 || vk == VK_F3 {
            if key_down && !repeat {
                if vk == VK_F1 {
                    if !super::picker::is_open() {
                        super::set_menu(!super::menu_open());
                    }
                } else {
                    super::toggle_hud();
                }
            }
            return Some(0);
        }
        if !super::captured() {
            return None;
        }
        if key_down && vk == VK_ESCAPE && !super::ui::wants_keyboard() {
            if super::picker::is_open() {
                super::picker::cancel();
            } else {
                super::set_menu(false);
            }
            return Some(0);
        }
        push(Raw::Key { vk, pressed: key_down, repeat }, mods());
        return Some(0);
    }
    if !super::captured() {
        return None;
    }
    match msg {
        WM_MOUSEMOVE => {
            let (x, y) = point(lparam);
            push(Raw::Moved(share(window, x, y)), mods());
            Some(0)
        }
        WM_LBUTTONDOWN | WM_LBUTTONUP | WM_LBUTTONDBLCLK | WM_RBUTTONDOWN | WM_RBUTTONUP | WM_RBUTTONDBLCLK
        | WM_MBUTTONDOWN | WM_MBUTTONUP | WM_MBUTTONDBLCLK => {
            let (x, y) = point(lparam);
            let button = match msg {
                WM_LBUTTONDOWN | WM_LBUTTONUP | WM_LBUTTONDBLCLK => 0,
                WM_RBUTTONDOWN | WM_RBUTTONUP | WM_RBUTTONDBLCLK => 1,
                _ => 2,
            };
            let pressed = !matches!(msg, WM_LBUTTONUP | WM_RBUTTONUP | WM_MBUTTONUP);
            // SAFETY: our own window, on its thread.
            unsafe {
                if pressed {
                    SetCapture(window);
                } else {
                    ReleaseCapture();
                }
            }
            push(Raw::Button { at: share(window, x, y), button, pressed }, mods());
            Some(0)
        }
        WM_XBUTTONDOWN | WM_XBUTTONUP | WM_XBUTTONDBLCLK => Some(1),
        WM_MOUSEWHEEL | WM_MOUSEHWHEEL => {
            let notches = f32::from((wparam >> 16) as u16 as i16) / 120.0;
            let delta = if msg == WM_MOUSEWHEEL { [0.0, notches] } else { [-notches, 0.0] };
            push(Raw::Wheel(delta), mods());
            Some(0)
        }
        MOUSE_LEAVE => {
            push(Raw::Gone, Mods::default());
            Some(0)
        }
        WM_CHAR => {
            let unit = wparam as u16;
            if (0xD800..0xDC00).contains(&unit) {
                HIGH.store(unit, Relaxed);
                return Some(0);
            }
            let units = match HIGH.swap(0, Relaxed) {
                0 => vec![unit],
                high => vec![high, unit],
            };
            let text: String = char::decode_utf16(units).filter_map(Result::ok).filter(|c| !c.is_control()).collect();
            if !text.is_empty() {
                push(Raw::Text(text), mods());
            }
            Some(0)
        }
        WM_SYSCHAR | WM_DEADCHAR | WM_SYSDEADCHAR | WM_UNICHAR | WM_HOTKEY | WM_APPCOMMAND => Some(0),
        // Raw input must still be let go of by the system.
        // SAFETY: the window's own message, answered as the system would.
        WM_INPUT => Some(unsafe { DefWindowProcW(window, msg, wparam, lparam) }),
        WM_SETCURSOR if lparam as u32 & 0xFFFF == HTCLIENT => {
            // SAFETY: a system cursor, set on the window's thread.
            unsafe { SetCursor(LoadCursorW(std::ptr::null_mut(), cursor_id())) };
            Some(1)
        }
        _ => None,
    }
}

/// The menu opened or closed: what was queued goes, and the window is asked
/// to set its cursor again at once (shown with the menu; the title's or
/// none after).
pub(crate) fn menu_changed(open: bool) {
    QUEUE.lock().unwrap_or_else(|e| e.into_inner()).clear();
    HIGH.store(0, Relaxed);
    if !open {
        set_cursor(Cursor::Arrow);
    }
    let hwnd = WINDOW.load(Relaxed) as HWND;
    if !hwnd.is_null() {
        let lparam = (HTCLIENT as isize) | ((WM_MOUSEMOVE as isize) << 16);
        // SAFETY: an asynchronous post to a window of this process.
        unsafe { PostMessageW(hwnd, WM_SETCURSOR, hwnd as usize, lparam) };
        if !open {
            // SAFETY: as above; a held capture is let go.
            unsafe { ReleaseCapture() };
        }
    }
}

/// The presenting thread's look at the keys while no message came through
/// [`message`] (no window procedure of ours in front of the title's): F1,
/// F3 and Esc, and with the menu open the cursor and the left button.
pub(crate) fn poll() {
    static DOWN: [AtomicBool; 4] = [const { AtomicBool::new(false) }; 4];
    static AT: Mutex<Option<(i32, i32)>> = Mutex::new(None);
    if SEEN.load(Relaxed) || !super::enabled() {
        return;
    }
    let foreground = foreground();
    let Some(hwnd) = foreground else {
        return;
    };
    for (i, vk) in [VK_F1, VK_F3, VK_ESCAPE, VK_LBUTTON].into_iter().enumerate() {
        // SAFETY: a plain query.
        let down = unsafe { GetAsyncKeyState(i32::from(vk)) } < 0;
        if DOWN[i].swap(down, Relaxed) == down {
            continue;
        }
        match (i, down) {
            (0, true) if !super::picker::is_open() => super::set_menu(!super::menu_open()),
            (1, true) => super::toggle_hud(),
            (2, true) if super::picker::is_open() => super::picker::cancel(),
            (2, true) if super::captured() => super::set_menu(false),
            (3, _) if super::captured() => {
                let at = cursor_share(hwnd);
                push(Raw::Button { at, button: 0, pressed: down }, mods_async());
            }
            _ => {}
        }
    }
    if super::captured() {
        let mut pos = POINT::default();
        // SAFETY: room for the answer.
        if unsafe { GetCursorPos(&mut pos) } != 0 {
            let mut at = AT.lock().unwrap_or_else(|e| e.into_inner());
            if *at != Some((pos.x, pos.y)) {
                *at = Some((pos.x, pos.y));
                push(Raw::Moved(cursor_share(hwnd)), mods_async());
            }
        }
    }
}

fn mods_async() -> Mods {
    // SAFETY: plain queries.
    let down = |vk: VIRTUAL_KEY| unsafe { GetAsyncKeyState(i32::from(vk)) } < 0;
    Mods { alt: down(VK_MENU), ctrl: down(VK_CONTROL), shift: down(VK_SHIFT) }
}

/// The foreground window if it is one of this process's.
/// True once per unmodified F4 press while the game is foreground.
pub(crate) fn performance_mark() -> bool {
    static DOWN: AtomicBool = AtomicBool::new(false);
    // SAFETY: plain key-state queries.
    let down = unsafe { GetAsyncKeyState(i32::from(VK_F4)) } < 0;
    let pressed = down && unsafe { GetAsyncKeyState(i32::from(VK_MENU)) } >= 0;
    !DOWN.swap(down, Relaxed) && pressed && foreground().is_some()
}

fn foreground() -> Option<HWND> {
    let mut process = 0;
    // SAFETY: plain queries; room for the answer.
    let hwnd = unsafe { GetForegroundWindow() };
    unsafe { GetWindowThreadProcessId(hwnd, &mut process) };
    (process == std::process::id() && !hwnd.is_null()).then_some(hwnd)
}

fn cursor_share(hwnd: HWND) -> [f32; 2] {
    let mut pos = POINT::default();
    // SAFETY: room for the answers; a window of this process.
    unsafe {
        GetCursorPos(&mut pos);
        ScreenToClient(hwnd, &mut pos);
    }
    share(hwnd, pos.x, pos.y)
}

/// egui's name of a virtual key, for those the menu uses.
pub(crate) fn key(vk: u16) -> Option<egui::Key> {
    use egui::Key as K;
    const LETTERS: [K; 26] = [
        K::A, K::B, K::C, K::D, K::E, K::F, K::G, K::H, K::I, K::J, K::K, K::L, K::M, K::N, K::O, K::P, K::Q,
        K::R, K::S, K::T, K::U, K::V, K::W, K::X, K::Y, K::Z,
    ];
    const DIGITS: [K; 10] = [K::Num0, K::Num1, K::Num2, K::Num3, K::Num4, K::Num5, K::Num6, K::Num7, K::Num8, K::Num9];
    Some(match vk {
        VK_LEFT => K::ArrowLeft,
        VK_RIGHT => K::ArrowRight,
        VK_UP => K::ArrowUp,
        VK_DOWN => K::ArrowDown,
        VK_ESCAPE => K::Escape,
        VK_TAB => K::Tab,
        VK_BACK => K::Backspace,
        VK_RETURN => K::Enter,
        VK_SPACE => K::Space,
        VK_INSERT => K::Insert,
        VK_DELETE => K::Delete,
        VK_HOME => K::Home,
        VK_END => K::End,
        VK_PRIOR => K::PageUp,
        VK_NEXT => K::PageDown,
        VK_OEM_MINUS | VK_SUBTRACT => K::Minus,
        VK_OEM_PLUS | VK_ADD => K::Plus,
        VK_OEM_PERIOD | VK_DECIMAL => K::Period,
        VK_OEM_COMMA => K::Comma,
        0x30..=0x39 => DIGITS[usize::from(vk - 0x30)],
        0x60..=0x69 => DIGITS[usize::from(vk - 0x60)],
        0x41..=0x5A => LETTERS[usize::from(vk - 0x41)],
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_by_name() {
        assert_eq!(key(VK_RETURN), Some(egui::Key::Enter));
        assert_eq!(key(0x41), Some(egui::Key::A));
        assert_eq!(key(0x5A), Some(egui::Key::Z));
        assert_eq!(key(0x39), Some(egui::Key::Num9));
        assert_eq!(key(0x65), Some(egui::Key::Num5));
        assert_eq!(key(VK_F11), None);
    }

    #[test]
    fn points_are_signed() {
        assert_eq!(point(((-5i32 as u16 as isize) << 16) | 12), (12, -5));
    }
}
