//! What the overlay shows:
//! - **F3 HUD:** Tactical Slate **Frameless** micro-meters by default (crisp
//!   drop-shadow monospace telemetry with sharp left accent ticks and an amber
//!   sparkline over the game frame — zero card clutter), plus selectable
//!   Compact Bar, Telemetry Card, and Compact Badge styles, corner anchor,
//!   opacity, metric toggles, and persistent open/closed visibility saved in
//!   `overlay.txt`.
//! - **F1 Menu:** Sharp matte obsidian **Tactical Slate** side drawer so the
//!   live game world remains visible on the right while tweaking Display,
//!   Graphics, Lighting, Overlay, and opt-in Cheats and Dev tabs.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use egui::epaint::{CornerRadius, Mesh, Shadow};
use egui::{Align, Align2, Color32, FontId, Key, Layout, Margin, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, pos2, vec2};

use super::feed::TitleKnob;
use crate::live::{Entry, HudCorner, HudStyle, Kind};

/// egui has a text field's keyboard focus (Esc is then its, not the menu's).
static WANTS_KEYBOARD: AtomicBool = AtomicBool::new(false);

pub(crate) fn wants_keyboard() -> bool {
    WANTS_KEYBOARD.load(Relaxed)
}

pub(crate) fn set_wants_keyboard(wants: bool) {
    WANTS_KEYBOARD.store(wants, Relaxed);
}

/// The seconds of frames the graph shows.
pub(crate) const GRAPH_SECONDS: f32 = 10.0;

/// Const-friendly unmultiplied-to-premultiplied RGBA color constructor.
const fn rgba(r: u8, g: u8, b: u8, a: u8) -> Color32 {
    let a16 = a as u16;
    Color32::from_rgba_premultiplied(
        ((r as u16 * a16 + 127) / 255) as u8,
        ((g as u16 * a16 + 127) / 255) as u8,
        ((b as u16 * a16 + 127) / 255) as u8,
        a,
    )
}

fn rgba_f(r: u8, g: u8, b: u8, alpha: f32) -> Color32 {
    rgba(r, g, b, (alpha.clamp(0.0, 1.0) * 255.0).round() as u8)
}

const fn white_alpha(alpha: u8) -> Color32 {
    rgba(255, 255, 255, alpha)
}

// ============================================================================
// Tactical Slate Palette (matte obsidian + architectural hairlines + Vice Amber)
// ============================================================================
const DRAWER_BG: Color32 = rgba(11, 12, 15, 244);
const GLASS_PANEL: Color32 = rgba(18, 21, 29, 236);
const GLASS_PANEL_HOVER: Color32 = rgba(25, 29, 40, 245);
const GLASS_WELL: Color32 = rgba(9, 10, 13, 244);
const GLASS_POPUP: Color32 = rgba(13, 15, 20, 252);
const HUD_SCRIM_DARK: Color32 = rgba(11, 12, 15, 238);

const BORDER_GLASS: Color32 = Color32::from_rgb(38, 44, 56);
const BORDER_SUBTLE: Color32 = Color32::from_rgb(28, 32, 42);
const BORDER_HOVER: Color32 = Color32::from_rgb(56, 64, 82);

const INK_DARK: Color32 = Color32::from_rgb(11, 12, 15);
const TEXT: Color32 = Color32::from_rgb(238, 241, 246);
const SUBTEXT: Color32 = Color32::from_rgb(196, 203, 216);
const DIM: Color32 = Color32::from_rgb(138, 147, 166);
const FAINT: Color32 = Color32::from_rgb(92, 100, 117);

// Disciplined Vice Amber accent & semantic telemetry colors.
const ROSE: Color32 = Color32::from_rgb(240, 178, 58);
const ROSE_TEXT: Color32 = Color32::from_rgb(247, 195, 92);
const ROSE_SOFT: Color32 = rgba(240, 178, 58, 34);
const ROSE_BORDER: Color32 = rgba(240, 178, 58, 135);
const ORANGE: Color32 = Color32::from_rgb(235, 140, 62);
const TEAL: Color32 = Color32::from_rgb(75, 194, 123);
const TEAL_SOFT: Color32 = rgba(75, 194, 123, 32);
const AMBER: Color32 = Color32::from_rgb(240, 178, 58);
const BAD: Color32 = Color32::from_rgb(217, 76, 87);
const BLUE_ACCENT: Color32 = Color32::from_rgb(111, 168, 232);
const VIOLET_ACCENT: Color32 = Color32::from_rgb(163, 139, 230);

/// Framerate cap presets for the unified Display -> Framerate Cap dropdown.
pub(crate) const FPS_CAP_PRESETS: [(&str, f32); 9] = [
    ("30 FPS  (33.3 ms)", 33.333),
    ("40 FPS  (25.0 ms)", 25.0),
    ("45 FPS  (22.2 ms)", 22.222),
    ("60 FPS  (16.7 ms)", 16.667),
    ("72 FPS  (13.9 ms)", 13.889),
    ("90 FPS  (11.1 ms)", 11.111),
    ("120 FPS  (8.3 ms)", 8.333),
    ("144 FPS  (6.9 ms)", 6.944),
    ("Uncapped", 0.0),
];

/// Returns the short display label for the currently active frame cap.
pub(crate) fn current_fps_cap_label(capped: bool, ms: f32) -> String {
    if !capped {
        return "Game Default (30 FPS)".to_owned();
    }
    if ms <= 0.05 {
        return "Uncapped".to_owned();
    }
    for (label, target_ms) in FPS_CAP_PRESETS {
        if target_ms > 0.0 && (ms - target_ms).abs() < 0.2 {
            return label.to_owned();
        }
    }
    format!("{:.0} FPS  ({ms:.1} ms)", 1000.0 / ms)
}

/// Short badge label for the drawer footer ("60 FPS cap" / "Uncapped").
fn short_fps_cap_badge(capped: bool, ms: f32) -> String {
    if !capped {
        return "Game Default".to_owned();
    }
    if ms <= 0.05 {
        return "Uncapped".to_owned();
    }
    format!("{:.0} FPS cap", (1000.0 / ms).round())
}

/// The overlay's look, put on a context once.
pub(crate) fn apply_style(ctx: &egui::Context) {
    use egui::TextStyle;
    ctx.set_visuals(egui::Visuals::dark());
    ctx.style_mut(|s| {
        s.text_styles.insert(TextStyle::Heading, FontId::proportional(17.0));
        s.text_styles.insert(TextStyle::Body, FontId::proportional(12.5));
        s.text_styles.insert(TextStyle::Button, FontId::proportional(12.0));
        s.text_styles.insert(TextStyle::Small, FontId::proportional(10.5));
        s.text_styles.insert(TextStyle::Monospace, FontId::monospace(11.0));
        let sp = &mut s.spacing;
        sp.item_spacing = vec2(8.0, 6.0);
        sp.button_padding = vec2(10.0, 5.0);
        sp.window_margin = Margin::same(0);
        sp.interact_size = vec2(32.0, 24.0);
        sp.slider_width = 112.0;
        sp.combo_width = 166.0;
        sp.icon_width = 14.0;
        sp.scroll.bar_width = 4.0;
        sp.scroll.floating = false;
        sp.scroll.foreground_color = false;

        let v = &mut s.visuals;
        v.window_fill = GLASS_POPUP;
        v.panel_fill = Color32::TRANSPARENT;
        v.window_stroke = Stroke::new(1.0f32, BORDER_GLASS);
        v.window_corner_radius = CornerRadius::same(2);
        v.menu_corner_radius = CornerRadius::same(2);
        v.window_shadow = Shadow { offset: [0, 8], blur: 20, spread: 0, color: Color32::from_black_alpha(190) };
        v.popup_shadow = Shadow { offset: [0, 8], blur: 18, spread: 0, color: Color32::from_black_alpha(200) };
        v.extreme_bg_color = GLASS_WELL;
        v.faint_bg_color = white_alpha(8);
        v.code_bg_color = white_alpha(12);
        v.hyperlink_color = ROSE_TEXT;
        v.selection.bg_fill = ROSE;
        v.selection.stroke = Stroke::new(1.0f32, INK_DARK);
        v.slider_trailing_fill = true;
        v.handle_shape = egui::style::HandleShape::Rect { aspect_ratio: 0.45 };

        let radius = CornerRadius::same(2);
        let w = &mut v.widgets;
        w.noninteractive.bg_fill = GLASS_PANEL;
        w.noninteractive.weak_bg_fill = GLASS_PANEL;
        w.noninteractive.bg_stroke = Stroke::new(1.0f32, BORDER_SUBTLE);
        w.noninteractive.fg_stroke = Stroke::new(1.0f32, TEXT);
        w.noninteractive.corner_radius = radius;

        w.inactive.bg_fill = GLASS_WELL;
        w.inactive.weak_bg_fill = GLASS_PANEL;
        w.inactive.bg_stroke = Stroke::new(1.0f32, BORDER_GLASS);
        w.inactive.fg_stroke = Stroke::new(1.0f32, TEXT);
        w.inactive.corner_radius = radius;

        w.hovered.bg_fill = GLASS_PANEL_HOVER;
        w.hovered.weak_bg_fill = GLASS_PANEL_HOVER;
        w.hovered.bg_stroke = Stroke::new(1.0f32, BORDER_HOVER);
        w.hovered.fg_stroke = Stroke::new(1.25f32, Color32::WHITE);
        w.hovered.corner_radius = radius;
        w.hovered.expansion = 0.0;

        w.active.bg_fill = ROSE;
        w.active.weak_bg_fill = ROSE;
        w.active.bg_stroke = Stroke::new(1.0f32, ROSE);
        w.active.fg_stroke = Stroke::new(1.5f32, INK_DARK);
        w.active.corner_radius = radius;
        w.active.expansion = 0.0;

        w.open = w.hovered;
        w.open.bg_fill = GLASS_WELL;
        w.open.bg_stroke = Stroke::new(1.0f32, ROSE_BORDER);
    });
}

/// The translator threads' numbers, per frame over the last second
/// (`crate::list::thin`).
#[derive(Clone, Copy, Default, Debug)]
pub(crate) struct Translators {
    pub(crate) calls: f64,
    pub(crate) ms: f64,
    pub(crate) lists: f64,
    pub(crate) abandoned: f64,
    pub(crate) late_lists: f64,
    pub(crate) late_ms: f64,
    pub(crate) latest_ms: f64,
}

/// Frame generation's rates over the last second (`crate::framegen`).
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub(crate) struct Generation {
    /// Frames the swap chain presented, real and generated.
    pub(crate) presented_fps: f64,
    /// The game's own frames.
    pub(crate) real_fps: f64,
    /// `presented_fps` is the swap chain's count, not real frames times the
    /// share of them a frame was generated for.
    pub(crate) measured: bool,
    /// The share of real frames a frame was generated before.
    pub(crate) share: f64,
    /// The share of generated frames given the HUD-less picture (the
    /// title's UI kept out of interpolation).
    pub(crate) hudless: f64,
}

/// What the overlay shows, taken a few times a second.
#[derive(Clone, Default)]
pub(crate) struct Stats {
    pub(crate) fps: f64,
    pub(crate) frame_ms: f64,
    pub(crate) p90_ms: f64,
    pub(crate) low1_fps: f64,
    pub(crate) max_ms: f64,
    /// The card's busy share (percent) and the milliseconds that is a frame.
    pub(crate) card_busy: f64,
    pub(crate) card_ms: f64,
    /// The submitting thread's work per frame.
    pub(crate) submit_ms: f64,
    /// Copies and texture refreshes per frame (ms).
    pub(crate) copies_ms: f64,
    pub(crate) textures_ms: f64,
    /// Recording the title's lists into ours per frame, all threads
    /// (diagnostics builds: `crate::copystat`).
    pub(crate) record_ms: Option<f64>,
    pub(crate) draws: u64,
    pub(crate) dropped: u64,
    pub(crate) size: (u32, u32),
    pub(crate) gpu_name: String,
    pub(crate) cpu_name: String,
    pub(crate) cpu_pct: f32,
    pub(crate) cores_pct: Vec<f32>,
    /// Bytes. A failed query is `None`, not 0.
    pub(crate) vram_local: Option<(u64, u64)>,
    pub(crate) vram_reserved: Option<u64>,
    pub(crate) vram_dedicated: Option<u64>,
    pub(crate) vram_shared: Option<u64>,
    pub(crate) vram_parts: [u64; 4],
    pub(crate) vram_other: Option<u64>,
    /// Other processes on the same adapter: `(estimated_total_bytes, top_processes)`.
    pub(crate) vram_others: Option<(u64, Vec<(String, u64)>)>,
    pub(crate) commit: u64,
    pub(crate) ram_used: u64,
    pub(crate) ram_total: u64,
    pub(crate) commit_used: u64,
    pub(crate) commit_total: u64,
    pub(crate) translators: Option<Translators>,
    /// Slots, due, waiting for memory, partly uploaded, oldest due (frames);
    /// uploads and bytes since the start.
    pub(crate) texture_queue: [u64; 5],
    pub(crate) texture_uploads: (u64, u64),
    /// Being made; made, loaded, started early (since the start); by path
    /// (library, library recompiled, driver cache, fresh): count, us, longest
    /// us; shader cache hits and misses.
    pub(crate) pipelines_making: u64,
    pub(crate) pipelines: [u64; 3],
    pub(crate) pipeline_paths: [[u64; 3]; 4],
    pub(crate) shader_cache: (u64, u64),
    /// Our frame clock's interval and the title's (ms).
    pub(crate) interval_ms: Option<f64>,
    pub(crate) title_interval_ms: Option<f64>,
    /// Frame times (ms) and when (seconds since the overlay began).
    pub(crate) history: VecDeque<(f32, f32)>,
    pub(crate) now: f32,
    /// With FSR frame generation's swap chain: its rates (`fps` above is the
    /// game's frames).
    pub(crate) generation: Option<Generation>,
}

/// The frame rate the HUD shows big, and what it says under "FPS": the
/// presented frames while frames are generated (the game's below), else the
/// game's.
pub(crate) fn shown_rate(s: &Stats) -> (f64, Option<String>) {
    match s.generation {
        Some(g) if g.share > 0.0 => {
            let estimated = if g.measured { "" } else { " · est." };
            (g.presented_fps, Some(format!("real {:.0}{estimated}", g.real_fps)))
        }
        _ => (s.fps, None),
    }
}

/// What the menu asks the presenter to do.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Action {
    /// The counters to the log now.
    DumpCounters,
    /// The video memory's use to the log now.
    LogVideoMemory,
    /// The pipeline library saved now.
    SavePipelines,
    /// A frame recorded (`VICTORY_RECORD`'s trigger file).
    Record,
    /// Close the title's window, letting its own shutdown run.
    Quit,
    /// The same, then a new run (the exit code tells the launcher).
    Restart,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(crate) enum Tab {
    #[default]
    Display,
    Graphics,
    Lighting,
    Overlay,
    Cheats,
    Dev,
}

const TABS: [(Tab, &str); 6] = [
    (Tab::Display, "Display"),
    (Tab::Graphics, "Graphics"),
    (Tab::Lighting, "Lighting"),
    (Tab::Overlay, "Overlay"),
    (Tab::Cheats, "Cheats"),
    (Tab::Dev, "Dev"),
];

/// Tabs shown: 4 clean player tabs by default, plus opt-in Cheats and Dev tabs.
fn shown_tabs() -> impl Iterator<Item = (Tab, &'static str)> {
    let cheats = crate::live::CHEATS.get();
    let dev = crate::live::DEV_MODE.get();
    TABS.into_iter().filter(move |(t, _)| match t {
        Tab::Cheats => cheats,
        Tab::Dev => dev,
        _ => true,
    })
}

/// Bottom contextual hint content inside the side drawer.
#[derive(Clone, Default)]
struct InspectorInfo {
    title: String,
    body: String,
    reset_entry: Option<&'static str>,
}

/// The menu's own state between frames.
pub(crate) struct MenuState {
    pub(crate) tab: Tab,
    pub(crate) note: Option<(String, f32)>,
    /// The title's levels chosen and not applied yet.
    pub(crate) title_edits: Vec<(&'static str, u32)>,
    /// Kept for compatibility with existing callers.
    pub(crate) content_height: f32,
    /// The FSR upscaler chosen for the next start: profile (`off`,
    /// `quality`, `balanced`, `performance`) and version (`3`, `4`), read
    /// from the saved settings once.
    pub(crate) fsr_next: Option<(String, String)>,
    /// Optional filter on the Dev tab's launch variables list.
    pub(crate) env_filter: String,
    /// Last hovered or clicked item key on the active tab.
    pub(crate) selected_key: String,
    /// Tracks which tab `selected_key` belongs to so switching tabs resets cleanly.
    pub(crate) selected_tab: Tab,
    /// Last rendered inspector info so the bottom hint stays populated even when
    /// the pointer moves away from rows.
    last_inspector: InspectorInfo,
    // Cheats tab state
    veh_search: String,
    veh_class: String,
    veh_selected_hash: u64,
    veh_spawn_inside: bool,
    weather_lock: bool,
    clock_hour: u8,
    clock_minute: u8,
    wardrobe_mode_items: bool,
    wardrobe_category: String,
    wardrobe_search: String,
    wardrobe_selected_outfit: u32,
    wardrobe_selected_item: u32,
    cheats_catalog_requested: bool,
}

impl Default for MenuState {
    fn default() -> Self {
        Self {
            tab: Tab::default(),
            note: None,
            title_edits: Vec::new(),
            content_height: 0.0,
            fsr_next: None,
            env_filter: String::new(),
            selected_key: String::new(),
            selected_tab: Tab::default(),
            last_inspector: InspectorInfo::default(),
            veh_search: String::new(),
            veh_class: String::new(),
            veh_selected_hash: 0,
            veh_spawn_inside: true,
            weather_lock: false,
            clock_hour: 12,
            clock_minute: 0,
            wardrobe_mode_items: false,
            wardrobe_category: String::new(),
            wardrobe_search: String::new(),
            wardrobe_selected_outfit: 0,
            wardrobe_selected_item: 0,
            cheats_catalog_requested: false,
        }
    }
}

/// The FSR profiles the menu offers for the next start: saved value, label.
const FSR_PROFILES: [(&str, &str); 5] = [
    ("off", "Off (Native)"),
    ("quality", "Quality · 1440p"),
    ("balanced", "Balanced · 1270p"),
    ("performance", "Performance · 1080p"),
    ("ultra-performance", "Ultra Perf · 720p"),
];
const FSR_VERSIONS: [(&str, &str); 2] = [("3", "FSR 3.1"), ("4", "FSR 4 (auto)")];

/// What the saved settings say for the next start (`fsr_profile`,
/// `fsr_version`), with the defaults (off, 3) for anything else.
pub(crate) fn fsr_next(profile: Option<&str>, version: Option<&str>) -> (String, String) {
    let pick = |v: Option<&str>, choices: &[(&str, &str)], default: &str| {
        let v = v.map(str::trim).unwrap_or(default);
        choices.iter().find(|(k, _)| *k == v).map_or(default, |(k, _)| *k).to_owned()
    };
    (pick(profile, &FSR_PROFILES, "off"), pick(version, &FSR_VERSIONS, "3"))
}

pub(crate) fn gib(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}

fn gib_or(bytes: Option<u64>) -> String {
    bytes.map_or_else(|| "N/A".to_owned(), |b| format!("{:.1}", gib(b)))
}

/// The video memory lines: the process's use against the system's budget,
/// and the card's capacity and the shared memory used.
pub(crate) fn video_memory_lines(local: Option<(u64, u64)>, dedicated: Option<u64>, shared: Option<u64>) -> [String; 2] {
    [
        format!("{} of {} GiB budget", gib_or(local.map(|s| s.0)), gib_or(local.map(|s| s.1))),
        format!("capacity {} GiB · shared {} GiB", gib_or(dedicated), gib_or(shared)),
    ]
}

/// Good, so so, bad: for frames a second.
fn fps_color(fps: f64) -> Color32 {
    if fps >= 28.0 {
        TEAL
    } else if fps >= 18.0 {
        AMBER
    } else {
        BAD
    }
}

/// For a frame time (ms).
fn frame_color(ms: f32) -> Color32 {
    if ms <= 38.0 {
        TEAL
    } else if ms <= 72.0 {
        AMBER
    } else {
        BAD
    }
}

/// For a share that is worse as it grows (percent): warn and bad from.
fn share_color(pct: f64, warn: f64, bad: f64) -> Color32 {
    if pct >= bad {
        BAD
    } else if pct >= warn {
        AMBER
    } else {
        TEXT
    }
}

/// Horizontal gradient band from `left` to `right`.
fn gradient(painter: &egui::Painter, rect: Rect, left: Color32, right: Color32) {
    let mut mesh = Mesh::default();
    mesh.colored_vertex(rect.left_top(), left);
    mesh.colored_vertex(rect.right_top(), right);
    mesh.colored_vertex(rect.right_bottom(), right);
    mesh.colored_vertex(rect.left_bottom(), left);
    mesh.add_triangle(0, 1, 2);
    mesh.add_triangle(0, 2, 3);
    painter.add(egui::Shape::mesh(mesh));
}

fn hairline(ui: &mut egui::Ui) {
    let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 1.0), Sense::hover());
    ui.painter().rect_filled(rect, 0.0, BORDER_SUBTLE);
}

fn rose_rule(ui: &mut egui::Ui) {
    let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 1.0), Sense::hover());
    ui.painter().rect_filled(rect, 0.0, BORDER_GLASS);
}

fn section_label(ui: &mut egui::Ui, title: &str) {
    ui.add_space(7.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        let (bar_r, _) = ui.allocate_exact_size(vec2(2.0, 11.0), Sense::hover());
        ui.painter().rect_filled(bar_r, 0.0, ROSE);
        ui.label(RichText::new(title.to_ascii_uppercase()).size(10.0).strong().color(DIM));
    });
    ui.add_space(2.0);
}

fn pill_badge(ui: &mut egui::Ui, text: &str, bg: Color32, fg: Color32) {
    egui::Frame::new()
        .fill(bg)
        .stroke(Stroke::new(1.0f32, fg.gamma_multiply(0.35)))
        .corner_radius(2.0)
        .inner_margin(Margin::symmetric(5, 1))
        .show(ui, |ui| {
            ui.label(RichText::new(text).size(9.0).strong().monospace().color(fg));
        });
}

fn chip_button(ui: &mut egui::Ui, text: &str, active: bool, enabled: bool) -> egui::Response {
    let (fill, stroke, fg) = if !enabled {
        (GLASS_WELL, Stroke::new(1.0f32, BORDER_SUBTLE), FAINT)
    } else if active {
        (ROSE, Stroke::new(1.0f32, ROSE), INK_DARK)
    } else {
        (GLASS_PANEL, Stroke::new(1.0f32, BORDER_GLASS), TEXT)
    };
    ui.add_enabled(
        enabled,
        egui::Button::new(RichText::new(text).size(11.0).strong().color(fg))
            .fill(fill)
            .stroke(stroke)
            .corner_radius(2.0)
            .min_size(vec2(0.0, 24.0)),
    )
}

fn note(ui: &mut egui::Ui, text: &str, color: Color32) {
    let resp = egui::Frame::new()
        .fill(color.gamma_multiply(0.10))
        .stroke(Stroke::new(1.0f32, color.gamma_multiply(0.35)))
        .corner_radius(2.0)
        .inner_margin(Margin { left: 11, right: 10, top: 6, bottom: 6 })
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(RichText::new(text).size(11.0).color(TEXT));
        })
        .response;
    ui.painter().rect_filled(Rect::from_min_size(resp.rect.min, vec2(2.0, resp.rect.height())), 0.0, color);
}

/// Tactical Slate rectangular `OFF | ON` segmented toggle.
fn vice_toggle(ui: &mut egui::Ui, on: &mut bool) -> egui::Response {
    let size = vec2(74.0, 22.0);
    let (rect, mut response) = ui.allocate_exact_size(size, Sense::click());
    if response.clicked() {
        *on = !*on;
        response.mark_changed();
    }
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        let border = if response.hovered() { BORDER_HOVER } else { BORDER_GLASS };
        p.rect(rect, 2.0, GLASS_WELL, Stroke::new(1.0f32, border), StrokeKind::Inside);
        let mid_x = rect.center().x;
        let off_rect = Rect::from_min_max(pos2(rect.left() + 1.0, rect.top() + 1.0), pos2(mid_x, rect.bottom() - 1.0));
        let on_rect = Rect::from_min_max(pos2(mid_x, rect.top() + 1.0), pos2(rect.right() - 1.0, rect.bottom() - 1.0));
        if *on {
            p.rect_filled(on_rect, 1.0, ROSE);
        } else {
            p.rect_filled(off_rect, 1.0, Color32::from_rgb(34, 39, 51));
        }
        p.line_segment([pos2(mid_x, rect.top() + 1.0), pos2(mid_x, rect.bottom() - 1.0)], Stroke::new(1.0f32, BORDER_SUBTLE));
        let font = FontId::monospace(10.0);
        p.text(off_rect.center(), Align2::CENTER_CENTER, "OFF", font.clone(), if *on { FAINT } else { TEXT });
        p.text(on_rect.center(), Align2::CENTER_CENTER, "ON", font, if *on { INK_DARK } else { FAINT });
    }
    response
}

/// Sharp Tactical Slate slider with amber fill and rectangular thumb.
fn vice_slider(ui: &mut egui::Ui, value: &mut f32, min: f32, max: f32) -> egui::Response {
    let (rect, mut response) = ui.allocate_exact_size(vec2(114.0, 20.0), Sense::click_and_drag());
    let span = (max - min).max(f32::EPSILON);
    if (response.dragged() || response.clicked())
        && let Some(pos) = response.interact_pointer_pos()
    {
        let t = ((pos.x - (rect.left() + 5.0)) / (rect.width() - 10.0)).clamp(0.0, 1.0);
        let next = min + t * span;
        if (next - *value).abs() > f32::EPSILON {
            *value = next;
            response.mark_changed();
        }
    }
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        let t = ((*value - min) / span).clamp(0.0, 1.0);
        let rail = Rect::from_min_max(pos2(rect.left() + 5.0, rect.center().y - 1.5), pos2(rect.right() - 5.0, rect.center().y + 1.5));
        p.rect_filled(rail, 0.0, BORDER_GLASS);
        let fill_x = rail.left() + rail.width() * t;
        if fill_x > rail.left() + 1.0 {
            p.rect_filled(Rect::from_min_max(rail.min, pos2(fill_x, rail.bottom())), 0.0, ROSE);
        }
        let thumb_w = if response.hovered() || response.dragged() { 7.0 } else { 6.0 };
        let thumb_h = if response.hovered() || response.dragged() { 14.0 } else { 12.0 };
        let thumb = Rect::from_center_size(pos2(fill_x, rect.center().y), vec2(thumb_w, thumb_h));
        p.rect(thumb, 1.0, TEXT, Stroke::new(1.0f32, ROSE), StrokeKind::Outside);
    }
    response
}

/// Compact inline stepper (`‹ Value ›`), returning `-1`, `0`, or `+1`.
fn vice_stepper(ui: &mut egui::Ui, value_text: &str, accent_value: bool, enabled: bool) -> i32 {
    let mut delta = 0;
    let fg = if !enabled {
        FAINT
    } else if accent_value {
        ROSE_TEXT
    } else {
        TEXT
    };
    let arrow = |ui: &mut egui::Ui, glyph: &str| -> bool {
        let (r, resp) = ui.allocate_exact_size(vec2(22.0, 22.0), if enabled { Sense::click() } else { Sense::hover() });
        let bg = if !enabled {
            GLASS_WELL
        } else if resp.hovered() {
            GLASS_PANEL_HOVER
        } else {
            GLASS_WELL
        };
        let stroke = if enabled && resp.hovered() { BORDER_HOVER } else { BORDER_GLASS };
        ui.painter().rect(r, 2.0, bg, Stroke::new(1.0f32, stroke), StrokeKind::Inside);
        ui.painter().text(r.center(), Align2::CENTER_CENTER, glyph, FontId::proportional(13.5), if enabled { TEXT } else { FAINT });
        resp.clicked() && enabled
    };

    // Right-to-left layout: emit `›`, `Value`, `‹`.
    if arrow(ui, "›") {
        delta = 1;
    }
    ui.allocate_ui_with_layout(vec2(96.0, 22.0), Layout::centered_and_justified(egui::Direction::LeftToRight), |ui| {
        let resp = ui.add(egui::Label::new(RichText::new(value_text).size(11.5).strong().color(fg)).sense(if enabled {
            Sense::click()
        } else {
            Sense::hover()
        }));
        if resp.clicked() && enabled {
            delta = 1;
        }
    });
    if arrow(ui, "‹") {
        delta = -1;
    }
    delta
}

/// Crisp Tactical Slate setting row inside the F1 drawer.
#[allow(clippy::too_many_arguments)]
fn glass_row(
    ui: &mut egui::Ui,
    state: &mut MenuState,
    key: &str,
    label: &str,
    subtitle: Option<(&str, Color32)>,
    badge: Option<(&str, Color32, Color32)>,
    modified: bool,
    control: impl FnOnce(&mut egui::Ui),
) -> bool {
    let selected = state.selected_key == key;
    let fill = if selected { GLASS_PANEL_HOVER } else { GLASS_PANEL };
    let border = if selected { BORDER_HOVER } else { BORDER_SUBTLE };
    let resp = egui::Frame::new()
        .fill(fill)
        .stroke(Stroke::new(1.0f32, border))
        .corner_radius(2.0)
        .inner_margin(Margin { left: 10, right: 10, top: 6, bottom: 6 })
        .show(ui, |ui| {
            ui.set_width((ui.available_width() - 2.0).max(160.0));
            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 1.0;
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 5.0;
                        ui.label(RichText::new(label).size(12.0).strong().color(TEXT));
                        if modified {
                            let (dot, _) = ui.allocate_exact_size(vec2(4.0, 4.0), Sense::hover());
                            ui.painter().rect_filled(dot, 0.0, ROSE);
                        }
                        if let Some((b_text, b_bg, b_fg)) = badge {
                            pill_badge(ui, b_text, b_bg, b_fg);
                        }
                    });
                    if let Some((sub, col)) = subtitle {
                        ui.label(RichText::new(sub).size(10.5).color(col));
                    }
                });
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    control(ui);
                });
            });
        })
        .response;
    if selected {
        ui.painter().rect_filled(Rect::from_min_size(resp.rect.min, vec2(2.0, resp.rect.height())), 0.0, ROSE);
    }
    let hovered = ui.rect_contains_pointer(resp.rect);
    if hovered {
        state.selected_key = key.to_owned();
    }
    hovered || selected
}

fn kv(ui: &mut egui::Ui, key: &str, value: impl Into<String>, color: Color32) {
    ui.horizontal(|ui| {
        ui.label(RichText::new(key).size(11.0).color(DIM));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.label(RichText::new(value.into()).size(11.0).monospace().color(color));
        });
    });
}

fn bar(ui: &mut egui::Ui, share: f64, color: Color32, height: f32) {
    let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::hover());
    let p = ui.painter();
    p.rect_filled(rect, 0.0, BORDER_SUBTLE);
    let w = rect.width() * share.clamp(0.0, 1.0) as f32;
    if w >= 1.0 {
        p.rect_filled(Rect::from_min_size(rect.min, vec2(w, rect.height())), 0.0, color);
    }
}

fn stacked_vram_bar(ui: &mut egui::Ui, parts: [u64; 4], other: u64, budget: u64) {
    let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 5.0), Sense::hover());
    let p = ui.painter();
    p.rect_filled(rect, 0.0, BORDER_SUBTLE);
    let denom = budget.max(1) as f64;
    let segments = [
        (parts[0], ROSE),
        (parts[1], TEAL),
        (parts[2], BLUE_ACCENT),
        (parts[3], VIOLET_ACCENT),
        (other, white_alpha(120)),
    ];
    let mut x = rect.left();
    for (bytes, color) in segments {
        if bytes == 0 || x >= rect.right() {
            continue;
        }
        let w = (rect.width() * (bytes as f64 / denom) as f32).min(rect.right() - x);
        if w >= 1.0 {
            p.rect_filled(Rect::from_min_size(pos2(x, rect.top()), vec2(w, rect.height())), 0.0, color);
            x += w;
        }
    }
}

/// Frame-time sparkline styled in Tactical Slate Vice Amber.
fn graph(ui: &mut egui::Ui, stats: &Stats, width: f32, height: f32, framed: bool, guides: bool) {
    let (rect, _) = ui.allocate_exact_size(vec2(width.max(48.0), height), Sense::hover());
    let painter = ui.painter_at(rect);
    if framed {
        painter.rect(rect, 2.0, GLASS_WELL, Stroke::new(1.0f32, BORDER_SUBTLE), StrokeKind::Inside);
    }
    let peak = stats.history.iter().map(|h| h.1).fold(40.0f32, f32::max).min(250.0);
    let top = [50.0f32, 100.0, 133.0, 200.0, 250.0].into_iter().find(|t| peak <= *t).unwrap_or(250.0);
    let pad = if framed { 3.0 } else { 1.5 };
    let y = |ms: f32| rect.bottom() - pad - (ms / top).clamp(0.0, 1.0) * (rect.height() - 2.0 * pad);
    for (ms, text) in [(16.7f32, "60"), (33.3, "30"), (66.7, "15")] {
        if ms < top {
            let at = y(ms);
            painter.line_segment([pos2(rect.left() + pad, at), pos2(rect.right() - pad, at)], Stroke::new(1.0f32, white_alpha(24)));
            if guides && (ms / top > 0.16) {
                painter.text(pos2(rect.right() - 4.0, at - 1.5), Align2::RIGHT_BOTTOM, text, FontId::proportional(9.0), FAINT);
            }
        }
    }
    let x = |t: f32| rect.right() - pad - (stats.now - t) / GRAPH_SECONDS * (rect.width() - 2.0 * pad);
    let points: Vec<Pos2> = stats
        .history
        .iter()
        .filter(|(t, _)| stats.now - t <= GRAPH_SECONDS)
        .map(|&(t, ms)| pos2(x(t), y(ms)))
        .collect();
    if points.len() >= 2 {
        let mut fill = Mesh::default();
        let base = rect.bottom() - 1.0;
        for p in &points {
            fill.colored_vertex(*p, ROSE.gamma_multiply(0.36));
            fill.colored_vertex(pos2(p.x, base), ROSE.gamma_multiply(0.0));
        }
        for i in 0..points.len() as u32 - 1 {
            let (a, b, c, d) = (2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 3);
            fill.add_triangle(a, b, c);
            fill.add_triangle(c, b, d);
        }
        painter.add(egui::Shape::mesh(fill));
        painter.add(egui::Shape::line(points, Stroke::new(1.6f32, ROSE)));
    }
    for &(t, ms) in stats.history.iter().filter(|(t, ms)| stats.now - t <= GRAPH_SECONDS && *ms > 72.0) {
        painter.circle_filled(pos2(x(t), y(ms)), 2.2, frame_color(ms));
    }
}

// ============================================================================
// F3 Performance HUD (Default: D · Frameless Micro-Meters)
// ============================================================================

fn hud_anchor(corner: HudCorner, ticker: bool) -> (Align2, egui::Vec2) {
    if ticker {
        match corner {
            HudCorner::BottomLeft | HudCorner::BottomRight => (Align2::CENTER_BOTTOM, vec2(0.0, -14.0)),
            _ => (Align2::CENTER_TOP, vec2(0.0, 14.0)),
        }
    } else {
        match corner {
            HudCorner::TopLeft => (Align2::LEFT_TOP, vec2(16.0, 16.0)),
            HudCorner::TopRight => (Align2::RIGHT_TOP, vec2(-16.0, 16.0)),
            HudCorner::BottomLeft => (Align2::LEFT_BOTTOM, vec2(16.0, -16.0)),
            HudCorner::BottomRight => (Align2::RIGHT_BOTTOM, vec2(-16.0, -16.0)),
        }
    }
}

/// Paints crisp drop-shadow text for the Frameless HUD so numbers stay readable
/// over bright Vice City skies and dark interiors alike.
fn shadow_text(painter: &egui::Painter, pos: Pos2, text: &str, font: FontId, color: Color32, shadow_alpha: f32) -> Rect {
    let shadow = rgba_f(0, 0, 0, shadow_alpha);
    painter.text(pos + vec2(1.0, 1.2), Align2::LEFT_CENTER, text, font.clone(), shadow);
    painter.text(pos + vec2(0.0, 1.0), Align2::LEFT_CENTER, text, font.clone(), shadow);
    painter.text(pos, Align2::LEFT_CENTER, text, font, color)
}

/// Layout D (default): Frameless — zero box/border/background, sharp left
/// accent ticks, crisp shadowed monospace telemetry, and unframed amber sparkline.
fn hud_frameless(ui: &mut egui::Ui, stats: &Stats, opacity: f32, show_graph: bool, show_cpu_ram: bool, show_dev: bool) {
    let shadow_a = (0.60 + 0.36 * opacity).clamp(0.50, 0.96);
    let (fps, real) = shown_rate(stats);
    let fps_col = fps_color(fps);
    let gpu_col = share_color(stats.card_busy, 90.0, 99.0);
    let vram_pct = stats.vram_local.map_or(0.0, |(u, b)| u as f64 * 100.0 / b.max(1) as f64);
    let vram_warn = crate::vram::warn_percent() as f64;
    let vram_col = share_color(vram_pct, vram_warn, 100.0);

    ui.vertical(|ui| {
        ui.spacing_mut().item_spacing.y = 3.0;

        // Row 1: Primary FPS + frametime + 1% low / real FPS with sharp 3px accent tick.
        let (r, _) = ui.allocate_exact_size(vec2(246.0, 26.0), Sense::hover());
        let p = ui.painter();
        p.rect_filled(Rect::from_min_size(pos2(r.left(), r.top() + 2.0), vec2(3.0, r.height() - 4.0)), 0.0, ROSE);
        let cy = r.center().y;
        let mut x = r.left() + 10.0;
        let fps_str = format!("{fps:.0}");
        let r_fps = shadow_text(p, pos2(x, cy), &fps_str, FontId::monospace(23.0), fps_col, shadow_a);
        x = r_fps.right() + 5.0;
        let r_unit = shadow_text(p, pos2(x, cy + 2.0), "FPS", FontId::monospace(10.5), ROSE_TEXT, shadow_a);
        x = r_unit.right() + 9.0;
        let ms_str = format!("{:.1} ms", stats.frame_ms);
        let r_ms = shadow_text(p, pos2(x, cy + 1.0), &ms_str, FontId::monospace(12.0), TEXT, shadow_a);
        x = r_ms.right() + 7.0;
        let sub = match real {
            Some(ref r_txt) => format!("· {r_txt}"),
            None => format!("· 1% {:.0}", stats.low1_fps),
        };
        shadow_text(p, pos2(x, cy + 1.5), &sub, FontId::monospace(10.5), SUBTEXT, shadow_a);

        // Optional inline frameless sparkline.
        if show_graph {
            ui.horizontal(|ui| {
                ui.add_space(10.0);
                graph(ui, stats, 178.0, 22.0, false, false);
            });
        }

        // Helper for compact micro-meter rows with sharp 2px colored left tick.
        let meter = |ui: &mut egui::Ui, tick: Color32, tag: &str, primary: String, primary_col: Color32, secondary: String, sec_col: Color32| {
            let (r, _) = ui.allocate_exact_size(vec2(246.0, 16.0), Sense::hover());
            let p = ui.painter();
            p.rect_filled(Rect::from_min_size(pos2(r.left(), r.top() + 2.0), vec2(2.0, r.height() - 4.0)), 0.0, tick);
            let cy = r.center().y;
            let x0 = r.left() + 10.0;
            shadow_text(p, pos2(x0, cy), tag, FontId::monospace(10.5), DIM, shadow_a);
            let r_pri = shadow_text(p, pos2(x0 + 44.0, cy), &primary, FontId::monospace(11.0), primary_col, shadow_a);
            if !secondary.is_empty() {
                shadow_text(p, pos2((r_pri.right() + 8.0).max(x0 + 98.0), cy), &secondary, FontId::monospace(10.5), sec_col, shadow_a);
            }
        };

        meter(
            ui,
            if stats.card_busy >= 90.0 { gpu_col } else { TEAL },
            "GPU",
            format!("{:.0}%", stats.card_busy),
            gpu_col,
            format!("{:.1} ms", stats.card_ms),
            SUBTEXT,
        );

        if let Some((used, budget)) = stats.vram_local {
            meter(
                ui,
                if vram_pct >= vram_warn { vram_col } else { ROSE },
                "VRAM",
                format!("{:.1} / {:.1} GB", gib(used), gib(budget)),
                vram_col,
                format!("{vram_pct:.0}%"),
                DIM,
            );
        }

        if show_cpu_ram {
            let cpu_col = share_color(f64::from(stats.cpu_pct), 80.0, 95.0);
            let ram_str = if stats.ram_total > 0 {
                format!("RAM {:.1}G", gib(stats.ram_used))
            } else {
                String::new()
            };
            meter(ui, BORDER_HOVER, "CPU", format!("{:.0}%", stats.cpu_pct), cpu_col, ram_str, SUBTEXT);
        }

        if show_dev {
            if let Some(t) = stats.translators {
                let late_col = if t.late_lists >= 1.0 { AMBER } else { SUBTEXT };
                meter(
                    ui,
                    AMBER,
                    "DEV",
                    format!("Sub {:.1}ms", stats.submit_ms),
                    if stats.submit_ms > 30.0 { AMBER } else { TEXT },
                    format!("Late {:.1} · {:.0}ms", t.late_lists, t.latest_ms),
                    late_col,
                );
            } else {
                meter(ui, AMBER, "DEV", format!("Sub {:.1}ms", stats.submit_ms), TEXT, String::new(), DIM);
            }
        }

        if stats.pipelines_making > 0 {
            meter(ui, AMBER, "PSO", format!("{} compiling", stats.pipelines_making), AMBER, String::new(), DIM);
        }
    });
}

/// Layout A: Compact Bar — sharp horizontal Tactical Slate segmented strip with 3px left amber bar.
fn hud_ticker(ui: &mut egui::Ui, stats: &Stats, opacity: f32, show_graph: bool, show_cpu_ram: bool, show_dev: bool) {
    let bg = rgba_f(11, 12, 15, opacity);
    let (fps, real) = shown_rate(stats);
    let sep = |ui: &mut egui::Ui| {
        let (r, _) = ui.allocate_exact_size(vec2(1.0, 16.0), Sense::hover());
        ui.painter().rect_filled(r, 0.0, BORDER_GLASS);
    };

    let resp = egui::Frame::new()
        .fill(bg)
        .stroke(Stroke::new(1.0f32, BORDER_GLASS))
        .corner_radius(2.0)
        .inner_margin(Margin { left: 13, right: 12, top: 6, bottom: 6 })
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 9.0;
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    ui.label(RichText::new(format!("{fps:.0}")).size(18.0).strong().monospace().color(fps_color(fps)));
                    ui.label(RichText::new("FPS").size(10.0).strong().monospace().color(ROSE_TEXT));
                    if let Some(real) = real {
                        ui.label(RichText::new(format!("({real})")).size(10.0).monospace().color(DIM));
                    }
                });
                sep(ui);
                ui.label(RichText::new(format!("{:.1} ms", stats.frame_ms)).size(11.5).strong().monospace().color(TEXT));
                ui.label(RichText::new(format!("1% {:.0}", stats.low1_fps)).size(10.5).monospace().color(DIM));
                if show_graph {
                    graph(ui, stats, 82.0, 19.0, false, false);
                }
                sep(ui);
                let gpu_col = share_color(stats.card_busy, 90.0, 99.0);
                ui.label(RichText::new("GPU").size(10.0).monospace().color(DIM));
                ui.label(RichText::new(format!("{:.0}%", stats.card_busy)).size(11.5).strong().monospace().color(gpu_col));
                if show_cpu_ram {
                    ui.label(RichText::new("CPU").size(10.0).monospace().color(DIM));
                    ui.label(RichText::new(format!("{:.0}%", stats.cpu_pct)).size(11.5).strong().monospace().color(TEXT));
                }
                if let Some((used, budget)) = stats.vram_local {
                    let pct = used as f64 * 100.0 / budget.max(1) as f64;
                    let warn = crate::vram::warn_percent() as f64;
                    ui.label(RichText::new("VRAM").size(10.0).monospace().color(DIM));
                    ui.label(
                        RichText::new(format!("{:.1}/{:.1}G", gib(used), gib(budget)))
                            .size(11.5)
                            .strong()
                            .monospace()
                            .color(share_color(pct, warn, 100.0)),
                    );
                }
                if show_dev {
                    sep(ui);
                    ui.label(RichText::new(format!("Sub {:.1}ms", stats.submit_ms)).size(10.0).monospace().color(DIM));
                    if let Some(t) = stats.translators {
                        ui.label(
                            RichText::new(format!("Late {:.1}", t.late_lists))
                                .size(10.0)
                                .monospace()
                                .color(if t.late_lists >= 1.0 { AMBER } else { DIM }),
                        );
                    }
                }
                if stats.pipelines_making > 0 {
                    sep(ui);
                    ui.label(RichText::new(format!("PSO {}", stats.pipelines_making)).size(10.0).strong().monospace().color(AMBER));
                }
            });
        })
        .response;
    ui.painter().rect_filled(Rect::from_min_size(resp.rect.min, vec2(3.0, resp.rect.height())), 0.0, ROSE);
}

/// Layout B: Telemetry Card — sharp Tactical Slate vertical card with 3px left amber stripe.
fn hud_card(ui: &mut egui::Ui, stats: &Stats, opacity: f32, show_graph: bool, show_cpu_ram: bool, show_dev: bool) {
    let bg = rgba_f(11, 12, 15, opacity);
    let resp = egui::Frame::new()
        .fill(bg)
        .stroke(Stroke::new(1.0f32, BORDER_GLASS))
        .corner_radius(2.0)
        .inner_margin(Margin { left: 13, right: 11, top: 9, bottom: 9 })
        .show(ui, |ui| {
            ui.set_width(226.0);
            ui.spacing_mut().item_spacing.y = 4.0;
            ui.horizontal(|ui| {
                let (fps, real) = shown_rate(stats);
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 1.0;
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 5.0;
                        ui.label(RichText::new(format!("{fps:.0}")).size(26.0).strong().monospace().color(fps_color(fps)));
                        ui.label(RichText::new("FPS").size(10.0).strong().monospace().color(ROSE_TEXT));
                    });
                    let sub = real.unwrap_or_else(|| format!("1% {:.0} · {}p", stats.low1_fps, stats.size.1));
                    ui.label(RichText::new(sub).size(10.0).monospace().color(DIM));
                });
                ui.with_layout(Layout::right_to_left(Align::Min), |ui| {
                    ui.vertical(|ui| {
                        ui.with_layout(Layout::top_down(Align::Max), |ui| {
                            ui.label(RichText::new(format!("{:.1} ms", stats.frame_ms)).size(12.5).strong().monospace().color(TEXT));
                            ui.label(RichText::new(format!("p90 {:.0} · max {:.0}", stats.p90_ms, stats.max_ms)).size(9.5).monospace().color(DIM));
                        });
                    });
                });
            });
            if show_graph {
                graph(ui, stats, ui.available_width(), 32.0, true, false);
            }
            let gpu_col = share_color(stats.card_busy, 90.0, 99.0);
            kv(ui, "GPU", format!("{:.0}% · {:.1} ms", stats.card_busy, stats.card_ms), gpu_col);
            bar(ui, stats.card_busy / 100.0, if stats.card_busy >= 90.0 { gpu_col } else { TEAL }, 2.5);
            if let Some((used, budget)) = stats.vram_local {
                let pct = used as f64 * 100.0 / budget.max(1) as f64;
                let warn = crate::vram::warn_percent() as f64;
                let col = share_color(pct, warn, 100.0);
                kv(ui, "VRAM", format!("{:.1} / {:.1} GB · {pct:.0}%", gib(used), gib(budget)), col);
                bar(ui, pct / 100.0, if pct >= warn { col } else { ROSE }, 2.5);
            }
            if show_cpu_ram {
                hairline(ui);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("CPU").size(10.5).color(DIM));
                    ui.label(RichText::new(format!("{:.0}%", stats.cpu_pct)).size(10.5).strong().monospace().color(TEXT));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if stats.ram_total > 0 {
                            ui.label(RichText::new(format!("{:.1}G", gib(stats.ram_used))).size(10.5).strong().monospace().color(TEXT));
                            ui.label(RichText::new("RAM").size(10.5).color(DIM));
                        }
                    });
                });
            }
            if show_dev {
                hairline(ui);
                kv(ui, "Submit", format!("{:.1} ms", stats.submit_ms), if stats.submit_ms > 30.0 { AMBER } else { SUBTEXT });
                if let Some(t) = stats.translators {
                    kv(ui, "Late lists", format!("{:.1} · {:.0} ms", t.late_lists, t.latest_ms), if t.late_lists >= 1.0 { AMBER } else { SUBTEXT });
                }
            }
            if stats.pipelines_making > 0 {
                kv(ui, "Pipelines", format!("{} compiling", stats.pipelines_making), AMBER);
            }
        })
        .response;
    ui.painter().rect_filled(Rect::from_min_size(resp.rect.min, vec2(3.0, resp.rect.height())), 0.0, ROSE);
}

/// Layout C: Compact Badge — sharp single-line tactical FPS & VRAM readout.
fn hud_pill(ui: &mut egui::Ui, stats: &Stats, opacity: f32, show_graph: bool) {
    let bg = rgba_f(11, 12, 15, opacity);
    let (fps, _) = shown_rate(stats);
    let resp = egui::Frame::new()
        .fill(bg)
        .stroke(Stroke::new(1.0f32, BORDER_GLASS))
        .corner_radius(2.0)
        .inner_margin(Margin { left: 11, right: 10, top: 5, bottom: 5 })
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 3.0;
                    ui.label(RichText::new(format!("{fps:.0}")).size(15.5).strong().monospace().color(fps_color(fps)));
                    ui.label(RichText::new("FPS").size(9.5).strong().monospace().color(ROSE_TEXT));
                });
                if show_graph {
                    graph(ui, stats, 60.0, 15.0, false, false);
                }
                ui.label(RichText::new(format!("{:.1}ms", stats.frame_ms)).size(10.5).monospace().color(SUBTEXT));
                if let Some((used, budget)) = stats.vram_local {
                    let pct = used as f64 * 100.0 / budget.max(1) as f64;
                    pill_badge(ui, &format!("VRAM {pct:.0}%"), ROSE_SOFT, ROSE_TEXT);
                }
            });
        })
        .response;
    ui.painter().rect_filled(Rect::from_min_size(resp.rect.min, vec2(2.0, resp.rect.height())), 0.0, ROSE);
}

/// Renders the F3 Performance HUD using the persisted style, corner, and metrics.
pub(crate) fn hud(ctx: &egui::Context, stats: &Stats) {
    let style = crate::live::hud_style();
    let corner = crate::live::hud_corner();
    let opacity = crate::live::HUD_OPACITY.get();
    let show_graph = crate::live::HUD_SHOW_GRAPH.get();
    let show_cpu_ram = crate::live::HUD_SHOW_CPU_RAM.get();
    let show_dev = crate::live::HUD_SHOW_DEV.get();
    let (anchor, offset) = hud_anchor(corner, style == HudStyle::Ticker);

    egui::Area::new(egui::Id::new("victory hud"))
        .anchor(anchor, offset)
        .interactable(false)
        .order(egui::Order::Background)
        .show(ctx, |ui| match style {
            HudStyle::Frameless => hud_frameless(ui, stats, opacity, show_graph, show_cpu_ram, show_dev),
            HudStyle::Ticker => hud_ticker(ui, stats, opacity, show_graph, show_cpu_ram, show_dev),
            HudStyle::Card => hud_card(ui, stats, opacity, show_graph, show_cpu_ram, show_dev),
            HudStyle::Pill => hud_pill(ui, stats, opacity, show_graph),
        });
}

/// The frame recording's mark in the upper right corner (diagnostics builds).
pub(crate) fn rec_mark(ctx: &egui::Context, text: &str) {
    egui::Area::new(egui::Id::new("victory recording"))
        .anchor(Align2::RIGHT_TOP, vec2(-16.0, 16.0))
        .interactable(false)
        .show(ctx, |ui| {
            let resp = egui::Frame::new()
                .fill(HUD_SCRIM_DARK)
                .stroke(Stroke::new(1.0f32, BAD.gamma_multiply(0.55)))
                .corner_radius(2.0)
                .inner_margin(Margin { left: 13, right: 12, top: 6, bottom: 6 })
                .show(ui, |ui| {
                    ui.label(RichText::new(text).size(14.0).strong().monospace().color(BAD));
                })
                .response;
            ui.painter().rect_filled(Rect::from_min_size(resp.rect.min, vec2(3.0, resp.rect.height())), 0.0, BAD);
        });
}

// ============================================================================
// Live Entry Row Helper
// ============================================================================

fn entry_row(
    ui: &mut egui::Ui,
    state: &mut MenuState,
    e: &Entry,
    subtitle: Option<(&str, Color32)>,
    inspector: &mut InspectorInfo,
) {
    let mut changed = false;
    let key = e.name();
    let active = glass_row(ui, state, key, e.label, subtitle, None, e.changed(), |ui| match e.kind {
        Kind::Bool(b) => {
            let mut on = b.get();
            if vice_toggle(ui, &mut on).changed() {
                b.set(on);
                changed = true;
            }
        }
        Kind::Number { value, min, max, decimals, unit } => {
            let mut v = value.get();
            let formatted = if e.name() == "VICTORY_HUD_OPACITY" {
                format!("{:.0}%", v * 100.0)
            } else if unit.is_empty() {
                format!("{v:.decimals$}")
            } else {
                format!("{v:.decimals$} {unit}")
            };
            ui.allocate_ui_with_layout(vec2(54.0, 20.0), Layout::right_to_left(Align::Center), |ui| {
                ui.label(RichText::new(formatted).size(11.5).strong().color(TEXT));
            });
            let resp = vice_slider(ui, &mut v, min, max);
            if resp.changed() {
                value.store(v);
                changed = true;
            }
            if resp.drag_stopped() || (resp.changed() && !resp.dragged()) {
                tracing::info!("menu: {} = {}", value.name, value.get());
            }
        }
    });
    if changed && let Some(apply) = e.apply {
        apply();
    }
    if active {
        *inspector = InspectorInfo {
            title: e.label.to_owned(),
            body: e.description.to_owned(),
            reset_entry: Some(e.name()),
        };
    }
}

fn entry_row_by_name(ui: &mut egui::Ui, state: &mut MenuState, name: &str, subtitle: Option<(&str, Color32)>, inspector: &mut InspectorInfo) {
    if let Some(e) = crate::live::entries().iter().find(|e| e.name() == name) {
        entry_row(ui, state, e, subtitle, inspector);
    }
}

// ============================================================================
// Tab 1: Display (Framerate Cap Dropdown, Upscaler, Frame Gen, Live PostFX)
// ============================================================================

fn display_tab(ui: &mut egui::Ui, stats: &Stats, state: &mut MenuState, inspector: &mut InspectorInfo) {
    let dlss_active = crate::dlss::dlss_ready();
    let active_upscaler = super::upscaler().unwrap_or_else(|| {
        if dlss_active {
            format!("NVIDIA DLSS {}", crate::dlss::dlss_version_label())
        } else {
            "Game Native".to_owned()
        }
    });
    let (fg_line, fg_live) = crate::framegen::status_line();

    let (profile, version) = state
        .fsr_next
        .get_or_insert_with(|| fsr_next(super::saved("fsr_profile").as_deref(), super::saved("fsr_version").as_deref()))
        .clone();
    let mut picked = (profile.clone(), version.clone());

    section_label(ui, "Performance & Frame Pacing");

    // 1. Unified Framerate Cap dropdown (replaces bool + ms slider + quick chips).
    let capped = crate::live::FRAME_INTERVAL_SET.get();
    let cur_ms = crate::live::FRAME_INTERVAL_MS.get();
    let cap_text = current_fps_cap_label(capped, cur_ms);
    let cap_modified = crate::live::FRAME_INTERVAL_SET.get() != crate::live::FRAME_INTERVAL_SET.start()
        || (cur_ms - crate::live::FRAME_INTERVAL_MS.start()).abs() > 0.05;

    let cap_active = glass_row(
        ui,
        state,
        "display.fps_cap",
        "Framerate cap",
        Some(("Applies immediately & saves across runs", DIM)),
        Some(("LIVE", TEAL_SOFT, TEAL)),
        cap_modified,
        |ui| {
            egui::ComboBox::from_id_salt("victory fps cap")
                .selected_text(RichText::new(&cap_text).size(11.5).strong().color(TEXT))
                .width(154.0)
                .show_ui(ui, |ui| {
                    for &(label, target_ms) in &FPS_CAP_PRESETS {
                        let is_selected = capped && ((target_ms <= 0.05 && cur_ms <= 0.05) || (target_ms > 0.05 && (cur_ms - target_ms).abs() < 0.2));
                        if ui.selectable_label(is_selected, label).clicked() {
                            crate::live::FRAME_INTERVAL_SET.set(true);
                            crate::live::FRAME_INTERVAL_MS.set(target_ms);
                            crate::frame::interval_changed();
                        }
                    }
                });
        },
    );
    if cap_active {
        *inspector = InspectorInfo {
            title: "Framerate Cap".to_owned(),
            body: "Locks both ReVIctory's frame clock and the game's internal limiter to a single target rate — or Uncapped for maximum FPS. Remembered across launches.".to_owned(),
            reset_entry: None,
        };
    }

    // 2. Frame Generation toggle.
    if let Some(e) = crate::live::entries().iter().find(|e| e.group == "Frame generation") {
        let fg_sub = if fg_live { (fg_line.as_str(), TEAL) } else { (fg_line.as_str(), DIM) };
        entry_row(ui, state, e, Some(fg_sub), inspector);
    }

    // 3. Upscaler Quality dropdown (shows active DLSS/FSR cleanly).
    let prof_idx = FSR_PROFILES.iter().position(|(k, _)| *k == picked.0).unwrap_or(0);
    let upscaler_sub = format!("Active: {active_upscaler}");
    let prof_active = glass_row(
        ui,
        state,
        "display.upscaler",
        "Upscaler quality",
        Some((&upscaler_sub, if dlss_active { TEAL } else { DIM })),
        Some(("NEXT RUN", ROSE_SOFT, ROSE_TEXT)),
        picked.0 != "off",
        |ui| {
            egui::ComboBox::from_id_salt("victory upscaler quality")
                .selected_text(RichText::new(FSR_PROFILES[prof_idx].1).size(11.5).color(TEXT))
                .width(154.0)
                .show_ui(ui, |ui| {
                    for &(k, label) in &FSR_PROFILES {
                        if ui.selectable_label(picked.0 == k, label).clicked() {
                            picked.0 = k.to_owned();
                        }
                    }
                });
        },
    );
    if prof_active {
        *inspector = InspectorInfo {
            title: "Upscaler Quality Preset".to_owned(),
            body: "Selects the PC upscaling render preset (Quality / Balanced / Performance) used by NVIDIA DLSS or AMD FSR on the next launch.".to_owned(),
            reset_entry: None,
        };
    }

    // 4. FSR Version dropdown (AMD FSR only; hidden while NVIDIA DLSS is active).
    if !dlss_active {
        let ver_idx = FSR_VERSIONS.iter().position(|(k, _)| *k == picked.1).unwrap_or(0);
        let ver_active = glass_row(
            ui,
            state,
            "display.fsr_ver",
            "FSR version",
            Some(("Live when PC FSR is active", DIM)),
            None,
            false,
            |ui| {
                egui::ComboBox::from_id_salt("victory fsr version")
                    .selected_text(RichText::new(FSR_VERSIONS[ver_idx].1).size(11.5).color(TEXT))
                    .width(154.0)
                    .show_ui(ui, |ui| {
                        for &(k, label) in &FSR_VERSIONS {
                            if ui.selectable_label(picked.1 == k, label).clicked() {
                                picked.1 = k.to_owned();
                            }
                        }
                    });
            },
        );
        if ver_active {
            *inspector = InspectorInfo {
                title: "AMD FSR Version".to_owned(),
                body: "Switches between FSR 3.1 and FSR 4 (where supported by the GPU). Applies immediately when running with the PC FSR upscaler.".to_owned(),
                reset_entry: None,
            };
        }
    }

    if picked != (profile, version.clone()) {
        super::save("fsr_profile", &picked.0);
        super::save("fsr_version", &picked.1);
        if picked.1 != version {
            super::choose_fsr_version(&picked.1);
        }
        tracing::info!("menu: FSR for the next start = {} (version {})", picked.0, picked.1);
        state.fsr_next = Some(picked);
    }

    section_label(ui, "Post-Processing");
    for e in crate::live::entries().iter().filter(|e| e.group == "Post-processing") {
        entry_row(ui, state, e, Some(("Switches live on next frame", DIM)), inspector);
    }

    // Compact live session summary card.
    section_label(ui, "Session Summary");
    egui::Frame::new()
        .fill(GLASS_PANEL)
        .stroke(Stroke::new(1.0f32, BORDER_SUBTLE))
        .corner_radius(2.0)
        .inner_margin(Margin::symmetric(10, 8))
        .show(ui, |ui| {
            ui.set_width((ui.available_width() - 2.0).max(160.0));
            ui.spacing_mut().item_spacing.y = 3.0;
            kv(ui, "Output", format!("{}×{}  ·  {} draws", stats.size.0, stats.size.1, stats.draws), TEXT);
            kv(ui, "Upscaler", active_upscaler, if dlss_active { TEAL } else { TEXT });
            if let Some(g) = stats.generation {
                let presented = if g.measured { format!("{:.0}", g.presented_fps) } else { format!("~{:.0}", g.presented_fps) };
                kv(ui, "Frame gen", format!("{presented} fps ({:.0} real)", g.real_fps), TEAL);
            }
            if !stats.gpu_name.is_empty() {
                kv(ui, "Adapter", stats.gpu_name.clone(), DIM);
            }
        });
}

// ============================================================================
// Tab 2: Graphics (Quality Presets + Grouped Human-Readable Game Knobs)
// ============================================================================

fn knob_label(name: &str) -> &'static str {
    match name {
        "ambientLightingQuality" => "Ambient lighting",
        "directionalShadowQuality" => "Sun shadows",
        "globalIlluminationQuality" => "Global illumination",
        "hairQuality" => "Hair",
        "lightingQuality" => "Lighting",
        "localShadowQuality" => "Local light shadows",
        "mirrorQuality" => "Mirrors",
        "particleQuality" => "Particles",
        "reflectionQuality" => "Reflections",
        "taa" => "Anti-aliasing",
        "tessellation" => "Tessellation",
        "textureQuality" => "Textures",
        "volumetricsQuality" => "Volumetrics",
        "waterQuality" => "Water",
        "decalQuality" => "Decals",
        "particleLightingQuality" => "Particle lighting",
        "scatteringVolumeQuality" => "Light scattering",
        "terrainQuality" => "Terrain",
        "terrainShadowQuality" => "Terrain shadows",
        "treeQuality" => "Trees",
        "imposterQuality" => "Far trees",
        "volumetricsLightingQuality" => "Volumetric lighting",
        "waterLightingQuality" => "Water lighting",
        "waterReflectionQuality" => "Water reflections",
        "waterRefractionQuality" => "Water refraction",
        "waterSimulationQuality" => "Water simulation",
        "waterTessellationQuality" => "Water tessellation",
        _ => "",
    }
}

fn knob_category(name: &str) -> &'static str {
    match name {
        "directionalShadowQuality" | "localShadowQuality" | "terrainShadowQuality" => "Shadows",
        "globalIlluminationQuality"
        | "ambientLightingQuality"
        | "lightingQuality"
        | "reflectionQuality"
        | "mirrorQuality"
        | "volumetricsQuality"
        | "volumetricsLightingQuality"
        | "scatteringVolumeQuality" => "Lighting & Reflections",
        "textureQuality" | "taa" | "tessellation" | "terrainQuality" | "treeQuality" | "imposterQuality" | "hairQuality" | "decalQuality" => {
            "World & Detail"
        }
        "waterQuality"
        | "waterLightingQuality"
        | "waterReflectionQuality"
        | "waterRefractionQuality"
        | "waterSimulationQuality"
        | "waterTessellationQuality"
        | "particleQuality"
        | "particleLightingQuality" => "Water & Particles",
        _ => "Other",
    }
}

fn knob_description(name: &str) -> &'static str {
    match name {
        "directionalShadowQuality" => "Sunlight shadow cascade resolution (0: 1536 px, 1: 1280 px, 2: 2048 px, 3: 4096 px). Lowering saves significant GPU shadow time.",
        "localShadowQuality" => "Shadow map tile resolution for headlights, streetlamps, and indoor lights (0: 384 px, 1–2: 512 px, 3: 1024 px).",
        "globalIlluminationQuality" => "Bounce-lighting fidelity across interiors and streets. High GPU cost in dense urban scenes.",
        "ambientLightingQuality" => "Ambient sky and bounce fill quality across world geometry.",
        "reflectionQuality" => "Reflection resolution and update fidelity on glass, water, and vehicles.",
        "taa" => "Built-in Temporal Anti-Aliasing and subpixel jitter. When DLSS or FSR is active, the upscaler handles temporal anti-aliasing.",
        "textureQuality" => "Streaming mip bias and surface detail resolution. Directly impacts VRAM usage.",
        "volumetricsQuality" => "Volumetric fog, clouds, and atmospheric light shafts.",
        "treeQuality" => "Near-field foliage density, branches, and leaf geometry detail.",
        "imposterQuality" => "Distant tree and foliage billboard quality.",
        "waterQuality" => "Ocean and water surface shading detail.",
        _ => "Adjusts this in-game graphics tier. Stage changes, then click Apply in the footer to rebuild live.",
    }
}

/// The text of value `v` of a level (used by tooltips and tests).
pub(crate) fn knob_value(name: &str, v: u32) -> String {
    match (name, v) {
        ("directionalShadowQuality", 0) => "1536 px cascades".to_owned(),
        ("directionalShadowQuality", 1) => "1280 px cascades".to_owned(),
        ("directionalShadowQuality", 2) => "2048 px cascades".to_owned(),
        ("directionalShadowQuality", 3) => "4096 px cascades".to_owned(),
        ("localShadowQuality", 0) => "384 px tiles".to_owned(),
        ("localShadowQuality", 1 | 2) => format!("512 px tiles ({v})"),
        ("localShadowQuality", 3) => "1024 px tiles".to_owned(),
        ("taa", 0) => "Off (no TAA, no jitter)".to_owned(),
        ("taa", 1) => "TAA (Standard)".to_owned(),
        ("taa", 2) => "TAA High (with pre-pass)".to_owned(),
        _ => format!("Level {v}"),
    }
}

/// Human-readable short value for the inline stepper.
fn knob_short_value(name: &str, v: u32) -> String {
    match (name, v) {
        ("directionalShadowQuality", 0) => "Med · 1536".to_owned(),
        ("directionalShadowQuality", 1) => "Low · 1280".to_owned(),
        ("directionalShadowQuality", 2) => "High · 2048".to_owned(),
        ("directionalShadowQuality", 3) => "Ultra · 4096".to_owned(),
        ("localShadowQuality", 0) => "Low · 384".to_owned(),
        ("localShadowQuality", 1) => "Med · 512".to_owned(),
        ("localShadowQuality", 2) => "High · 512+".to_owned(),
        ("localShadowQuality", 3) => "Ultra · 1024".to_owned(),
        ("taa", 0) => "Off".to_owned(),
        ("taa", 1) => "TAA".to_owned(),
        ("taa", 2) => "TAA High".to_owned(),
        (_, 0) => "Low".to_owned(),
        (_, 1) => "Medium".to_owned(),
        (_, 2) => "High".to_owned(),
        (_, 3) => "Ultra".to_owned(),
        _ => format!("Tier {v}"),
    }
}

fn knob_choices(k: &TitleKnob) -> std::ops::RangeInclusive<u32> {
    0..=k.max.min(3).max(k.value).max(k.start)
}

/// Stages a one-click quality preset across available title knobs.
fn stage_quality_preset(state: &mut MenuState, knobs: &[TitleKnob], tier: u32) {
    state.title_edits.clear();
    for k in knobs {
        if k.name == "taa" {
            continue;
        }
        let max_v = *knob_choices(k).end();
        let target = if k.name == "directionalShadowQuality" {
            match tier {
                0 => 1, // 1280 px
                1 => 0, // 1536 px
                2 => 2, // 2048 px
                _ => 3, // 4096 px
            }
            .min(max_v)
        } else {
            tier.min(max_v)
        };
        if target != k.value {
            state.title_edits.push((k.name, target));
        }
    }
}

fn graphics_tab(ui: &mut egui::Ui, state: &mut MenuState, inspector: &mut InspectorInfo) {
    let settings = super::feed::title_settings();
    let Some(settings) = settings.as_ref() else {
        ui.add_space(6.0);
        note(ui, "Waiting for the game to publish its graphics quality settings...", DIM);
        return;
    };
    let editable = settings.edit.is_ok();
    if let Err(why) = &settings.edit {
        note(ui, why, AMBER);
        ui.add_space(4.0);
    }

    // Outcome toast (Applied / Waiting / Refused) if recent.
    if let Some((outcome, what, at)) = &settings.done {
        use super::feed::Outcome;
        let age = at.elapsed().as_secs_f32();
        match outcome {
            Outcome::Waiting => {
                note(ui, &format!("{what} ({age:.0}s)"), AMBER);
                ui.add_space(4.0);
            }
            Outcome::Refused => {
                note(ui, what, BAD);
                ui.add_space(4.0);
            }
            Outcome::Applied if age < 15.0 => {
                note(ui, what, TEAL);
                ui.add_space(4.0);
            }
            Outcome::Applied => {}
        }
    }

    section_label(ui, "Quick Quality Preset");
    let sync_status = match settings.update {
        (0, _) | (_, None) => format!("{} knobs · {:.0}s ago", settings.knobs.len(), settings.at.elapsed().as_secs_f32()),
        (n, Some(ago)) if ago < 2.0 => format!("{} knobs · sync active ({n})", settings.knobs.len()),
        (_, Some(ago)) => format!("{} knobs · last sync {ago:.0}s ago", settings.knobs.len()),
    };
    ui.label(RichText::new(sync_status).size(10.0).color(FAINT));
    egui::Frame::new()
        .fill(GLASS_PANEL)
        .stroke(Stroke::new(1.0f32, BORDER_SUBTLE))
        .corner_radius(2.0)
        .inner_margin(Margin::symmetric(8, 7))
        .show(ui, |ui| {
            ui.set_width((ui.available_width() - 2.0).max(160.0));
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = vec2(6.0, 4.0);
                for (label, tier) in [("Performance", 0), ("Balanced", 1), ("High", 2), ("Ultra", 3)] {
                    if chip_button(ui, label, false, editable).clicked() {
                        stage_quality_preset(state, &settings.knobs, tier);
                    }
                }
            });
        });

    let categories = ["Shadows", "Lighting & Reflections", "World & Detail", "Water & Particles", "Other"];
    for (cat_idx, cat) in categories.iter().enumerate() {
        let group: Vec<&TitleKnob> = settings.knobs.iter().filter(|k| knob_category(k.name) == *cat).collect();
        if group.is_empty() {
            continue;
        }
        ui.add_space(4.0);
        egui::CollapsingHeader::new(RichText::new(cat.to_ascii_uppercase()).size(10.5).strong().color(ROSE_TEXT))
            .id_salt(("gfx cat", *cat))
            .default_open(cat_idx < 3)
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 4.0;
                for k in group {
                    let chosen = state.title_edits.iter().find(|(n, _)| *n == k.name).map_or(k.value, |e| e.1);
                    let edited = chosen != k.value;
                    let nice = knob_label(k.name);
                    let display = if nice.is_empty() { k.name } else { nice };
                    let choices: Vec<u32> = knob_choices(k).collect();
                    let pos = choices.iter().position(|&v| v == chosen).unwrap_or(0);
                    let short = knob_short_value(k.name, chosen);
                    let mut next_pick = chosen;

                    let active = glass_row(
                        ui,
                        state,
                        k.name,
                        display,
                        None,
                        if edited { Some(("PENDING", ROSE_SOFT, ROSE_TEXT)) } else { None },
                        edited || k.value != k.start,
                        |ui| {
                            let delta = vice_stepper(ui, &short, edited, editable);
                            if delta != 0 && !choices.is_empty() {
                                let next_idx = (pos as i32 + delta).rem_euclid(choices.len() as i32) as usize;
                                next_pick = choices[next_idx];
                            }
                        },
                    );
                    if next_pick != chosen {
                        state.title_edits.retain(|(n, _)| *n != k.name);
                        if next_pick != k.value {
                            state.title_edits.push((k.name, next_pick));
                        }
                    }
                    if active {
                        let extra = if edited {
                            format!(" Pending: {} (live: {}).", knob_value(k.name, chosen), knob_value(k.name, k.value))
                        } else {
                            format!(" Current: {}.", knob_value(k.name, k.value))
                        };
                        *inspector = InspectorInfo {
                            title: display.to_owned(),
                            body: format!("{}{}", knob_description(k.name), extra),
                            reset_entry: None,
                        };
                    }
                }
            });
    }
}

// ============================================================================
// Tab 3: Lighting (Streamlined 4 Player Controls; 17 Internals in Dev Tab)
// ============================================================================

fn lighting_tab(ui: &mut egui::Ui, state: &mut MenuState, ambient_on: bool, inspector: &mut InspectorInfo) {
    if !ambient_on {
        note(
            ui,
            "Indirect light stand-in is inactive this run (ray tracing active or VICTORY_AMBIENT unset at launch).",
            AMBER,
        );
        ui.add_space(6.0);
    }

    section_label(ui, "Ambient & Crease Lighting");
    entry_row_by_name(ui, state, "VICTORY_AMBIENT", Some(("Hotkeys: F6 / F7", DIM)), inspector);
    entry_row_by_name(ui, state, "VICTORY_AMBIENT_SHADE on", Some(("Depth contact AO · Hotkey: F8", DIM)), inspector);
    if crate::live::AMBIENT_SHADED.get() {
        entry_row_by_name(ui, state, "VICTORY_AMBIENT_SHADE strength", None, inspector);
    }

    section_label(ui, "Indoor Reflections");
    entry_row_by_name(
        ui,
        state,
        "VICTORY_REFLECT_STANDIN",
        Some(("Prevents sky bleed on indoor floors when RT is off", DIM)),
        inspector,
    );

    ui.add_space(8.0);
    ui.horizontal(|ui| {
        if chip_button(ui, "Restore Launch Lighting (F9)", false, true).clicked() {
            crate::ambient::reset();
            tracing::info!("menu: lighting back to what the run started with");
        }
    });

    ui.add_space(10.0);
    egui::Frame::new()
        .fill(white_alpha(7))
        .stroke(Stroke::new(1.0f32, BORDER_SUBTLE))
        .corner_radius(2.0)
        .inner_margin(Margin::symmetric(10, 8))
        .show(ui, |ui| {
            ui.set_width((ui.available_width() - 2.0).max(160.0));
            ui.label(
                RichText::new("17 advanced lighting stand-in parameters (probe settle, ray-miss bounds, glass/water gates, depth collisions) are kept in the opt-in Dev tab.")
                    .size(10.5)
                    .color(DIM),
            );
            if !crate::live::DEV_MODE.get() {
                ui.add_space(4.0);
                if chip_button(ui, "Enable Dev Tab", false, true).clicked() {
                    crate::live::DEV_MODE.set(true);
                    crate::overlay::save("dev_mode", "1");
                    state.tab = Tab::Dev;
                }
            }
        });
}

// ============================================================================
// Tab 4: Overlay (F3 HUD Style, Position, Opacity, Scale, Metrics & Tabs)
// ============================================================================

fn overlay_tab(ui: &mut egui::Ui, state: &mut MenuState, inspector: &mut InspectorInfo) {
    section_label(ui, "F3 Performance HUD");

    let mut hud_on = super::hud_shown();
    let shown_active = glass_row(
        ui,
        state,
        "overlay.hud_shown",
        "Show F3 HUD",
        Some(("Hotkey: F3 · Remembers state across restarts", DIM)),
        Some(("LIVE", TEAL_SOFT, TEAL)),
        hud_on,
        |ui| {
            if vice_toggle(ui, &mut hud_on).changed() {
                super::set_hud(hud_on);
            }
        },
    );
    if shown_active {
        *inspector = InspectorInfo {
            title: "Show F3 Performance HUD".to_owned(),
            body: "Toggles the in-game F3 telemetry overlay. Your open or closed choice is saved in overlay.txt and restored on the next launch.".to_owned(),
            reset_entry: None,
        };
    }

    let cur_style = crate::live::hud_style();
    let style_active = glass_row(
        ui,
        state,
        "overlay.hud_style",
        "HUD layout",
        Some(("Frameless, Compact Bar, Telemetry Card, or Compact Badge", DIM)),
        Some(("LIVE", TEAL_SOFT, TEAL)),
        false,
        |ui| {
            egui::ComboBox::from_id_salt("victory hud style")
                .selected_text(RichText::new(cur_style.label()).size(11.5).strong().color(TEXT))
                .width(154.0)
                .show_ui(ui, |ui| {
                    for s in HudStyle::ALL {
                        if ui.selectable_label(cur_style == s, s.label()).clicked() {
                            crate::live::set_hud_style(s);
                        }
                    }
                });
        },
    );
    if style_active {
        *inspector = InspectorInfo {
            title: "F3 HUD Layout".to_owned(),
            body: "Choose how the F3 performance overlay is drawn: Frameless (shadowed telemetry with no box), Compact Bar, Telemetry Card, or Compact Badge.".to_owned(),
            reset_entry: None,
        };
    }

    let cur_corner = crate::live::hud_corner();
    let corner_active = glass_row(
        ui,
        state,
        "overlay.hud_corner",
        "HUD position",
        None,
        None,
        false,
        |ui| {
            egui::ComboBox::from_id_salt("victory hud corner")
                .selected_text(RichText::new(cur_corner.label()).size(11.5).color(TEXT))
                .width(154.0)
                .show_ui(ui, |ui| {
                    for c in HudCorner::ALL {
                        if ui.selectable_label(cur_corner == c, c.label()).clicked() {
                            crate::live::set_hud_corner(c);
                        }
                    }
                });
        },
    );
    if corner_active {
        *inspector = InspectorInfo {
            title: "F3 HUD Position".to_owned(),
            body: "Anchors the F3 overlay to any corner of the screen (Horizontal Ticker switches between top-center and bottom-center).".to_owned(),
            reset_entry: None,
        };
    }

    entry_row_by_name(ui, state, "VICTORY_HUD_OPACITY", None, inspector);
    entry_row_by_name(ui, state, "VICTORY_OVERLAY_SCALE", None, inspector);

    section_label(ui, "F3 HUD Metrics");
    entry_row_by_name(ui, state, "VICTORY_HUD_GRAPH", None, inspector);
    entry_row_by_name(ui, state, "VICTORY_HUD_CPU_RAM", None, inspector);
    entry_row_by_name(ui, state, "VICTORY_HUD_DEV", Some(("Submit ms & Late command lists", DIM)), inspector);

    section_label(ui, "Interface & Extra Tabs");
    entry_row_by_name(ui, state, "VICTORY_STARTUP_CARD", None, inspector);
    entry_row_by_name(ui, state, "VICTORY_CHEATS", Some(("Adds Cheats tab to F1 drawer", DIM)), inspector);
    entry_row_by_name(ui, state, "VICTORY_DEV_MODE", Some(("Adds Dev telemetry, tools & deep tuning tab", DIM)), inspector);
}

// ============================================================================
// Tab 5: Cheats (Revamped Story Mode Trainer)
// ============================================================================

fn cheat_description(cheat: super::feed::Cheat) -> &'static str {
    use super::feed::Cheat;
    match cheat {
        Cheat::Heal => "Refills the player's health to full immediately.",
        Cheat::ClearWanted => "Clears all active wanted stars immediately.",
        Cheat::WantedUp => "Raises the current wanted level by one star.",
        Cheat::WantedDown => "Lowers the current wanted level by one star.",
        Cheat::NeverWanted(_) => "Continuously clears wanted level while enabled so police never pursue you.",
        Cheat::RepairVehicle => "Restores the current vehicle's body, panels, and engine health.",
        Cheat::VehicleGodMode(_) => "Continuously repairs your current vehicle on every tick while driving.",
        Cheat::FlipVehicle => "Levels an overturned vehicle upright and clears any frozen state.",
        Cheat::DeleteVehicle => "Removes your current vehicle (or the last vehicle you spawned).",
        Cheat::WarpIntoLastVehicle => "Warps the player directly into the driver seat of the last spawned vehicle.",
        Cheat::NextWeather => "Cycles the world to the next weather type.",
        Cheat::SetWeather { .. } => "Switches the world immediately to the chosen weather type (with optional lock).",
        Cheat::SetHour(_) | Cheat::SetTime { .. } => "Sets the in-game clock to the chosen time of day.",
        Cheat::FreezeTime(_) => "Pauses or resumes the in-game time-of-day clock.",
        Cheat::SpawnVehicle { .. } => "Spawns any vehicle from the game's live catalog on the ground with active physics, optionally seating you inside.",
        Cheat::AddCash => "Grants ~$100,000 through the game's reward transaction.",
        Cheat::GodMode(_) => "Continuously refills player health while enabled.",
        Cheat::EquipClothing { .. } => "Streams (if needed) and equips an outfit or individual clothing item live on your active character.",
        Cheat::RemoveClothing { .. } => "Removes the selected outfit or clothing item from your active character.",
        Cheat::RefreshCatalogs => "Re-scans the game's live vehicle, weather, and active character wardrobe catalogs.",
    }
}

const CHEAT_HOURS: [(u8, &str); 4] = [(6, "06:00"), (12, "12:00"), (18, "18:00"), (0, "00:00")];

fn cheats_tab(ui: &mut egui::Ui, state: &mut MenuState, inspector: &mut InspectorInfo) {
    use super::feed::{Cheat, Outcome};
    let cheats = super::feed::cheats();
    let Some(each) = cheats.each.as_ref() else {
        note(ui, "Verifying game functions once loaded...", AMBER);
        return;
    };
    let allowed_of = |c: Cheat| each.iter().find(|e| e.0 == c.kind()).map_or(Err("Not checked.".to_owned()), |e| e.1.clone());

    let vehicles = super::feed::vehicles();
    let weather_cat = super::feed::weathers();
    let clothing_cat = super::feed::clothing();

    // Auto-request live catalogs the first time the tab is opened while empty.
    if !state.cheats_catalog_requested
        && (vehicles.is_empty() || weather_cat.entries.is_empty() || (clothing_cat.outfits.is_empty() && clothing_cat.items.is_empty()))
        && allowed_of(Cheat::RefreshCatalogs).is_ok()
    {
        state.cheats_catalog_requested = true;
        super::feed::request_cheat(Cheat::RefreshCatalogs);
    }

    // Recent status banner at the top of the tab for immediate feedback.
    if let Some((_, outcome, what, at)) = cheats.done.last()
        && at.elapsed().as_secs_f32() < 18.0
    {
        let col = match outcome {
            Outcome::Waiting => AMBER,
            Outcome::Refused => BAD,
            Outcome::Applied => TEAL,
        };
        note(ui, what, col);
        ui.add_space(2.0);
    }

    // ------------------------------------------------------------------------
    // 1. Player & Wanted
    // ------------------------------------------------------------------------
    section_label(ui, "Player & Wanted");

    let god_ok = allowed_of(Cheat::GodMode(false)).is_ok();
    let mut god = super::feed::god_mode();
    let god_active = glass_row(ui, state, "cheat.god", "God mode", Some(("Continuously refills player health", DIM)), None, god, |ui| {
        ui.add_enabled_ui(god_ok, |ui| {
            if vice_toggle(ui, &mut god).changed() {
                super::feed::request_cheat(Cheat::GodMode(god));
            }
        });
    });
    if god_active {
        *inspector = InspectorInfo {
            title: "God Mode".to_owned(),
            body: cheat_description(Cheat::GodMode(false)).to_owned(),
            reset_entry: None,
        };
    }

    let nw_ok = allowed_of(Cheat::NeverWanted(false)).is_ok();
    let mut never_wanted = super::feed::never_wanted();
    let nw_active = glass_row(
        ui,
        state,
        "cheat.never_wanted",
        "Never wanted",
        Some(("Keeps police wanted level at 0", DIM)),
        None,
        never_wanted,
        |ui| {
            ui.add_enabled_ui(nw_ok, |ui| {
                if vice_toggle(ui, &mut never_wanted).changed() {
                    super::feed::request_cheat(Cheat::NeverWanted(never_wanted));
                }
            });
        },
    );
    if nw_active {
        *inspector = InspectorInfo {
            title: "Never Wanted".to_owned(),
            body: cheat_description(Cheat::NeverWanted(false)).to_owned(),
            reset_entry: None,
        };
    }

    let heal_ok = allowed_of(Cheat::Heal).is_ok();
    let cash_ok = allowed_of(Cheat::AddCash).is_ok();
    let clear_ok = allowed_of(Cheat::ClearWanted).is_ok();
    let up_ok = allowed_of(Cheat::WantedUp).is_ok();
    let down_ok = allowed_of(Cheat::WantedDown).is_ok();
    let quick_active = glass_row(ui, state, "cheat.quick_player", "Quick actions", None, None, false, |ui| {
        if chip_button(ui, "+1 ★", false, up_ok).clicked() {
            super::feed::request_cheat(Cheat::WantedUp);
        }
        if chip_button(ui, "-1 ★", false, down_ok).clicked() {
            super::feed::request_cheat(Cheat::WantedDown);
        }
        if chip_button(ui, "Clear ★", false, clear_ok).clicked() {
            super::feed::request_cheat(Cheat::ClearWanted);
        }
        if chip_button(ui, "+$100K", false, cash_ok).clicked() {
            super::feed::request_cheat(Cheat::AddCash);
        }
        if chip_button(ui, "Heal", false, heal_ok).clicked() {
            super::feed::request_cheat(Cheat::Heal);
        }
    });
    if quick_active {
        *inspector = InspectorInfo {
            title: "Quick Player Actions".to_owned(),
            body: "Instantly refill health, add $100,000, or adjust your wanted level.".to_owned(),
            reset_entry: None,
        };
    }

    // ------------------------------------------------------------------------
    // 2. Vehicle Spawner (Live Catalog + Search + Class Filter + Spawn Inside)
    // ------------------------------------------------------------------------
    section_label(ui, &format!("Vehicle Spawner ({})", vehicles.len()));

    let spawn_ok = allowed_of(Cheat::SpawnVehicle { hash: 0, warp_in: false }).is_ok();
    let mut veh_classes: Vec<String> = Vec::new();
    for v in &vehicles {
        if !v.class_name.is_empty() && !veh_classes.contains(&v.class_name) {
            veh_classes.push(v.class_name.clone());
        }
    }
    veh_classes.sort();

    let needle = state.veh_search.trim().to_ascii_lowercase();
    let filtered_vehicles: Vec<&super::feed::VehicleEntry> = vehicles
        .iter()
        .filter(|v| {
            let class_ok = state.veh_class.is_empty() || v.class_name == state.veh_class;
            let text_ok = needle.is_empty()
                || v.display_label().to_ascii_lowercase().contains(&needle)
                || v.class_name.to_ascii_lowercase().contains(&needle);
            class_ok && text_ok
        })
        .collect();

    if (state.veh_selected_hash == 0 || !filtered_vehicles.iter().any(|v| v.hash == state.veh_selected_hash))
        && let Some(first) = filtered_vehicles.first()
    {
        state.veh_selected_hash = first.hash;
    }
    let selected_veh_label = filtered_vehicles
        .iter()
        .find(|v| v.hash == state.veh_selected_hash)
        .map(|v| format!("{}  [{}]", v.display_label(), v.class_name))
        .unwrap_or_else(|| {
            if vehicles.is_empty() {
                "Waiting for game catalog...".to_owned()
            } else {
                "No matching vehicles".to_owned()
            }
        });

    egui::Frame::new()
        .fill(GLASS_PANEL)
        .stroke(Stroke::new(1.0f32, BORDER_SUBTLE))
        .corner_radius(2.0)
        .inner_margin(Margin::symmetric(10, 8))
        .show(ui, |ui| {
            ui.set_width((ui.available_width() - 2.0).max(160.0));
            ui.spacing_mut().item_spacing = vec2(6.0, 6.0);

            // Row 1: Search box + Class dropdown
            ui.horizontal(|ui| {
                let search_w = (ui.available_width() - 146.0).max(110.0);
                ui.add(
                    egui::TextEdit::singleline(&mut state.veh_search)
                        .hint_text("Search vehicle...")
                        .desired_width(search_w),
                );
                let cls_text = if state.veh_class.is_empty() { "All classes" } else { state.veh_class.as_str() };
                egui::ComboBox::from_id_salt("cheat veh class")
                    .selected_text(RichText::new(cls_text).size(11.0).color(TEXT))
                    .width(134.0)
                    .show_ui(ui, |ui| {
                        if ui.selectable_label(state.veh_class.is_empty(), "All classes").clicked() {
                            state.veh_class.clear();
                        }
                        for cls in &veh_classes {
                            if ui.selectable_label(state.veh_class == *cls, cls).clicked() {
                                state.veh_class = cls.clone();
                            }
                        }
                    });
            });

            // Row 2: Vehicle dropdown (real localized vehicle names!)
            let combo_w = (ui.available_width() - 4.0).max(160.0);
            egui::ComboBox::from_id_salt("cheat veh select")
                .selected_text(RichText::new(&selected_veh_label).size(11.5).strong().color(TEXT))
                .width(combo_w)
                .height(260.0)
                .show_ui(ui, |ui| {
                    for v in &filtered_vehicles {
                        let label = format!("{}  ·  {}", v.display_label(), v.class_name);
                        if ui.selectable_label(state.veh_selected_hash == v.hash, label).clicked() {
                            state.veh_selected_hash = v.hash;
                        }
                    }
                });

            // Row 3: Spawn in Vehicle toggle + Spawn button
            ui.horizontal(|ui| {
                vice_toggle(ui, &mut state.veh_spawn_inside);
                ui.label(RichText::new("Spawn in vehicle").size(11.5).color(if state.veh_spawn_inside { TEXT } else { DIM }));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let can_spawn = spawn_ok && state.veh_selected_hash != 0;
                    if chip_button(ui, "Spawn Vehicle", can_spawn, can_spawn).clicked() {
                        super::feed::request_cheat(Cheat::SpawnVehicle {
                            hash: state.veh_selected_hash,
                            warp_in: state.veh_spawn_inside,
                        });
                    }
                    if chip_button(ui, "↻", false, allowed_of(Cheat::RefreshCatalogs).is_ok()).on_hover_text("Refresh live catalogs").clicked() {
                        super::feed::request_cheat(Cheat::RefreshCatalogs);
                    }
                });
            });
        });

    // Vehicle controls row + Vehicle God Mode
    let vgod_ok = allowed_of(Cheat::VehicleGodMode(false)).is_ok();
    let mut vgod = super::feed::vehicle_god_mode();
    let vgod_active = glass_row(
        ui,
        state,
        "cheat.veh_god",
        "Vehicle god mode",
        Some(("Continuously repairs your active vehicle", DIM)),
        None,
        vgod,
        |ui| {
            ui.add_enabled_ui(vgod_ok, |ui| {
                if vice_toggle(ui, &mut vgod).changed() {
                    super::feed::request_cheat(Cheat::VehicleGodMode(vgod));
                }
            });
        },
    );
    if vgod_active {
        *inspector = InspectorInfo {
            title: "Vehicle God Mode".to_owned(),
            body: cheat_description(Cheat::VehicleGodMode(false)).to_owned(),
            reset_entry: None,
        };
    }

    let rep_ok = allowed_of(Cheat::RepairVehicle).is_ok();
    let flip_ok = allowed_of(Cheat::FlipVehicle).is_ok();
    let warp_ok = allowed_of(Cheat::WarpIntoLastVehicle).is_ok();
    let del_ok = allowed_of(Cheat::DeleteVehicle).is_ok();
    let vutil_active = glass_row(ui, state, "cheat.veh_utils", "Vehicle actions", None, None, false, |ui| {
        if chip_button(ui, "Delete", false, del_ok).clicked() {
            super::feed::request_cheat(Cheat::DeleteVehicle);
        }
        if chip_button(ui, "Enter Last", false, warp_ok).clicked() {
            super::feed::request_cheat(Cheat::WarpIntoLastVehicle);
        }
        if chip_button(ui, "Flip", false, flip_ok).clicked() {
            super::feed::request_cheat(Cheat::FlipVehicle);
        }
        if chip_button(ui, "Repair", false, rep_ok).clicked() {
            super::feed::request_cheat(Cheat::RepairVehicle);
        }
    });
    if vutil_active {
        *inspector = InspectorInfo {
            title: "Vehicle Actions".to_owned(),
            body: "Repair damage, flip an overturned car upright, jump back into your last spawned car, or delete it.".to_owned(),
            reset_entry: None,
        };
    }

    // ------------------------------------------------------------------------
    // 3. Wardrobe — Live Clothing & Outfit Changer
    // ------------------------------------------------------------------------
    let wardrobe_title = if clothing_cat.character_label.is_empty() {
        "Wardrobe · Live Clothing".to_owned()
    } else {
        format!("Wardrobe · {} ({} outfits · {} items)", clothing_cat.character_label, clothing_cat.outfits.len(), clothing_cat.items.len())
    };
    section_label(ui, &wardrobe_title);

    let equip_ok = allowed_of(Cheat::EquipClothing { hash: 0, is_outfit: false }).is_ok();
    let remove_ok = allowed_of(Cheat::RemoveClothing { hash: 0, is_outfit: false }).is_ok();

    egui::Frame::new()
        .fill(GLASS_PANEL)
        .stroke(Stroke::new(1.0f32, BORDER_SUBTLE))
        .corner_radius(2.0)
        .inner_margin(Margin::symmetric(10, 8))
        .show(ui, |ui| {
            ui.set_width((ui.available_width() - 2.0).max(160.0));
            ui.spacing_mut().item_spacing = vec2(6.0, 6.0);

            // Mode toggle: Outfits vs Individual Clothing Items
            ui.horizontal(|ui| {
                if chip_button(ui, &format!("Outfits ({})", clothing_cat.outfits.len()), !state.wardrobe_mode_items, true).clicked() {
                    state.wardrobe_mode_items = false;
                }
                if chip_button(ui, &format!("Items ({})", clothing_cat.items.len()), state.wardrobe_mode_items, true).clicked() {
                    state.wardrobe_mode_items = true;
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if chip_button(ui, "Refresh", false, allowed_of(Cheat::RefreshCatalogs).is_ok()).clicked() {
                        super::feed::request_cheat(Cheat::RefreshCatalogs);
                    }
                });
            });

            // Filter row: Search + (Category dropdown when in Items mode)
            ui.horizontal(|ui| {
                let search_w = if state.wardrobe_mode_items {
                    (ui.available_width() - 142.0).max(100.0)
                } else {
                    (ui.available_width() - 4.0).max(140.0)
                };
                ui.add(
                    egui::TextEdit::singleline(&mut state.wardrobe_search)
                        .hint_text(if state.wardrobe_mode_items { "Search clothing..." } else { "Search outfits..." })
                        .desired_width(search_w),
                );
                if state.wardrobe_mode_items {
                    if !state.wardrobe_category.is_empty() && !clothing_cat.categories.iter().any(|c| c == &state.wardrobe_category) {
                        state.wardrobe_category.clear();
                    }
                    let cat_text = if state.wardrobe_category.is_empty() {
                        "All categories"
                    } else {
                        state.wardrobe_category.as_str()
                    };
                    egui::ComboBox::from_id_salt("cheat wardrobe cat")
                        .selected_text(RichText::new(cat_text).size(11.0).color(TEXT))
                        .width(136.0)
                        .show_ui(ui, |ui| {
                            if ui.selectable_label(state.wardrobe_category.is_empty(), "All categories").clicked() {
                                state.wardrobe_category.clear();
                            }
                            for cat in &clothing_cat.categories {
                                if ui.selectable_label(state.wardrobe_category == *cat, cat).clicked() {
                                    state.wardrobe_category = cat.clone();
                                }
                            }
                        });
                }
            });

            let w_needle = state.wardrobe_search.trim().to_ascii_lowercase();
            let list: Vec<&super::feed::ClothingEntry> = if !state.wardrobe_mode_items {
                clothing_cat
                    .outfits
                    .iter()
                    .filter(|e| w_needle.is_empty() || e.name.to_ascii_lowercase().contains(&w_needle))
                    .collect()
            } else {
                clothing_cat
                    .items
                    .iter()
                    .filter(|e| {
                        let cat_ok = state.wardrobe_category.is_empty() || e.category == state.wardrobe_category;
                        let text_ok = w_needle.is_empty()
                            || e.name.to_ascii_lowercase().contains(&w_needle)
                            || e.category.to_ascii_lowercase().contains(&w_needle);
                        cat_ok && text_ok
                    })
                    .collect()
            };

            let selected_hash = if !state.wardrobe_mode_items {
                &mut state.wardrobe_selected_outfit
            } else {
                &mut state.wardrobe_selected_item
            };
            if (*selected_hash == 0 || !list.iter().any(|e| e.hash == *selected_hash))
                && let Some(first) = list.first()
            {
                *selected_hash = first.hash;
            }
            let cur_pos = list.iter().position(|e| e.hash == *selected_hash);
            let sel_label = cur_pos
                .and_then(|i| list.get(i))
                .map(|e| {
                    if state.wardrobe_mode_items {
                        format!("{}  [{}]", e.name, e.category)
                    } else {
                        e.name.clone()
                    }
                })
                .unwrap_or_else(|| "Load into world & press Refresh".to_owned());

            // Live Dropdown (auto-equips when picked!)
            let combo_w = (ui.available_width() - 4.0).max(160.0);
            let is_outfit = !state.wardrobe_mode_items;
            egui::ComboBox::from_id_salt(("cheat wardrobe select", is_outfit))
                .selected_text(RichText::new(&sel_label).size(11.5).strong().color(TEXT))
                .width(combo_w)
                .height(240.0)
                .show_ui(ui, |ui| {
                    for e in list.iter().take(400) {
                        let label = if is_outfit {
                            e.name.clone()
                        } else {
                            format!("{}  ·  {}", e.name, e.category)
                        };
                        if ui.selectable_label(*selected_hash == e.hash, label).clicked() {
                            *selected_hash = e.hash;
                            if equip_ok {
                                super::feed::request_cheat(Cheat::EquipClothing { hash: e.hash, is_outfit });
                            }
                        }
                    }
                });

            // Live Prev / Next / Equip / Remove row
            ui.horizontal(|ui| {
                let has_items = !list.is_empty();
                if chip_button(ui, "‹ Prev", false, equip_ok && has_items).clicked()
                    && let Some(pos) = cur_pos
                {
                    let next_idx = if pos == 0 { list.len() - 1 } else { pos - 1 };
                    let h = list[next_idx].hash;
                    *selected_hash = h;
                    super::feed::request_cheat(Cheat::EquipClothing { hash: h, is_outfit });
                }
                if chip_button(ui, "Next ›", false, equip_ok && has_items).clicked()
                    && let Some(pos) = cur_pos
                {
                    let next_idx = (pos + 1) % list.len();
                    let h = list[next_idx].hash;
                    *selected_hash = h;
                    super::feed::request_cheat(Cheat::EquipClothing { hash: h, is_outfit });
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let h = *selected_hash;
                    if chip_button(ui, "Equip", h != 0 && equip_ok, h != 0 && equip_ok).clicked() {
                        super::feed::request_cheat(Cheat::EquipClothing { hash: h, is_outfit });
                    }
                    if chip_button(ui, "Remove", false, h != 0 && remove_ok).clicked() {
                        super::feed::request_cheat(Cheat::RemoveClothing { hash: h, is_outfit });
                    }
                });
            });
        });

    // ------------------------------------------------------------------------
    // 4. World, Weather Dropdown & Time
    // ------------------------------------------------------------------------
    section_label(ui, "World · Weather & Time");

    let set_weather_ok = allowed_of(Cheat::SetWeather { index: 0, lock: false }).is_ok();
    let next_weather_ok = allowed_of(Cheat::NextWeather).is_ok();
    let active_weather_name = weather_cat
        .entries
        .iter()
        .find(|w| w.index == weather_cat.current_to)
        .or_else(|| weather_cat.entries.iter().find(|w| w.index == weather_cat.current_from))
        .map(|w| w.name.clone())
        .unwrap_or_else(|| {
            if weather_cat.entries.is_empty() {
                "Waiting for weather table...".to_owned()
            } else {
                format!("Weather #{}", weather_cat.current_to)
            }
        });

    let mut weather_lock = state.weather_lock;
    let weather_active = glass_row(
        ui,
        state,
        "cheat.weather_dd",
        "Weather",
        Some((if weather_cat.locked { "Locked" } else { "Instant change" }, if weather_cat.locked { ROSE_TEXT } else { DIM })),
        None,
        weather_cat.locked,
        |ui| {
            if chip_button(ui, "Next", false, next_weather_ok).clicked() {
                super::feed::request_cheat(Cheat::NextWeather);
            }
            egui::ComboBox::from_id_salt("cheat weather select")
                .selected_text(RichText::new(&active_weather_name).size(11.5).strong().color(TEXT))
                .width(156.0)
                .height(240.0)
                .show_ui(ui, |ui| {
                    for w in &weather_cat.entries {
                        let sel = w.index == weather_cat.current_to;
                        if ui.selectable_label(sel, &w.name).clicked() && set_weather_ok {
                            super::feed::request_cheat(Cheat::SetWeather {
                                index: w.index,
                                lock: weather_lock,
                            });
                        }
                    }
                });
        },
    );
    if weather_active {
        *inspector = InspectorInfo {
            title: "Weather Control".to_owned(),
            body: cheat_description(Cheat::SetWeather { index: 0, lock: false }).to_owned(),
            reset_entry: None,
        };
    }

    let lock_active = glass_row(
        ui,
        state,
        "cheat.weather_lock",
        "Lock weather",
        Some(("Prevents dynamic weather transitions", DIM)),
        None,
        weather_lock,
        |ui| {
            ui.add_enabled_ui(set_weather_ok, |ui| {
                if vice_toggle(ui, &mut weather_lock).changed() && !weather_cat.entries.is_empty() {
                    super::feed::request_cheat(Cheat::SetWeather {
                        index: weather_cat.current_to,
                        lock: weather_lock,
                    });
                }
            });
        },
    );
    state.weather_lock = weather_lock;
    if lock_active {
        *inspector = InspectorInfo {
            title: "Lock Weather".to_owned(),
            body: "Locks the active weather so the game does not cycle away from your chosen preset.".to_owned(),
            reset_entry: None,
        };
    }

    let freeze_ok = allowed_of(Cheat::FreezeTime(false)).is_ok();
    let mut frozen = super::feed::freeze_time();
    let freeze_active = glass_row(
        ui,
        state,
        "cheat.freeze_time",
        "Freeze time",
        Some(("Pauses the in-game clock", DIM)),
        None,
        frozen,
        |ui| {
            ui.add_enabled_ui(freeze_ok, |ui| {
                if vice_toggle(ui, &mut frozen).changed() {
                    super::feed::request_cheat(Cheat::FreezeTime(frozen));
                }
            });
        },
    );
    if freeze_active {
        *inspector = InspectorInfo {
            title: "Freeze Time".to_owned(),
            body: cheat_description(Cheat::FreezeTime(false)).to_owned(),
            reset_entry: None,
        };
    }

    let time_ok = allowed_of(Cheat::SetHour(0)).is_ok();
    let mut clock_hour = state.clock_hour;
    let mut clock_minute = state.clock_minute;
    let time_active = glass_row(ui, state, "cheat.time", "Time presets", None, None, false, |ui| {
        for (hour, text) in CHEAT_HOURS.into_iter().rev() {
            if chip_button(ui, text, false, time_ok).clicked() {
                clock_hour = hour;
                clock_minute = 0;
                super::feed::request_cheat(Cheat::SetHour(hour));
            }
        }
    });
    if time_active {
        *inspector = InspectorInfo {
            title: "Time of Day".to_owned(),
            body: cheat_description(Cheat::SetHour(0)).to_owned(),
            reset_entry: None,
        };
    }

    let exact_time_label = format!("Custom clock  {:02}:{:02}", clock_hour, clock_minute);
    let exact_time_active = glass_row(
        ui,
        state,
        "cheat.exact_time",
        &exact_time_label,
        None,
        None,
        false,
        |ui| {
            if chip_button(ui, "Set", false, time_ok).clicked() {
                super::feed::request_cheat(Cheat::SetTime {
                    hour: clock_hour,
                    minute: clock_minute,
                });
            }
            let mut h_f = f32::from(clock_hour);
            if vice_slider(ui, &mut h_f, 0.0, 23.0).changed() {
                clock_hour = h_f.round() as u8;
            }
        },
    );
    state.clock_hour = clock_hour;
    state.clock_minute = clock_minute;
    if exact_time_active {
        *inspector = InspectorInfo {
            title: "Custom Clock".to_owned(),
            body: "Drag to choose any hour (00:00–23:00) and press Set to jump immediately.".to_owned(),
            reset_entry: None,
        };
    }
}

// ============================================================================
// Tab 6: Dev (Opt-in Deep Telemetry, Tools, Streaming, 17 Lighting Internals)
// ============================================================================

fn dev_tab(ui: &mut egui::Ui, stats: &Stats, actions: &mut Vec<Action>, state: &mut MenuState, inspector: &mut InspectorInfo) {
    // 1. Live Telemetry
    egui::CollapsingHeader::new(RichText::new("LIVE TELEMETRY & MEMORY").size(10.5).strong().color(ROSE_TEXT))
        .default_open(true)
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 6.0;
            // Compact 4-KPI strip
            let gap = 6.0;
            let tile_w = ((ui.available_width() - 3.0 * gap) / 4.0).max(70.0);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = gap;
                let mini = |ui: &mut egui::Ui, val: String, lbl: &str, col: Color32| {
                    egui::Frame::new()
                        .fill(GLASS_PANEL)
                        .stroke(Stroke::new(1.0f32, BORDER_SUBTLE))
                        .corner_radius(2.0)
                        .inner_margin(Margin::symmetric(8, 5))
                        .show(ui, |ui| {
                            ui.set_width((tile_w - 16.0).max(40.0));
                            ui.label(RichText::new(val).size(14.0).strong().color(col));
                            ui.label(RichText::new(lbl).size(9.5).color(DIM));
                        });
                };
                let (fps, _) = shown_rate(stats);
                mini(ui, format!("{fps:.0}"), "FPS", fps_color(fps));
                mini(ui, format!("{:.1}ms", stats.frame_ms), "FRAME", frame_color(stats.frame_ms as f32));
                mini(ui, format!("{:.0}ms", stats.p90_ms), "P90", frame_color(stats.p90_ms as f32));
                mini(ui, format!("{:.0}", stats.low1_fps), "1% LOW", fps_color(stats.low1_fps));
            });

            graph(ui, stats, ui.available_width(), 54.0, true, true);

            // VRAM & RAM breakdown
            egui::Frame::new()
                .fill(GLASS_PANEL)
                .stroke(Stroke::new(1.0f32, BORDER_SUBTLE))
                .corner_radius(2.0)
                .inner_margin(Margin::symmetric(10, 7))
                .show(ui, |ui| {
                    ui.set_width((ui.available_width() - 2.0).max(160.0));
                    let [local, capacity] = video_memory_lines(stats.vram_local, stats.vram_dedicated, stats.vram_shared);
                    let vram_pct = stats.vram_local.map_or(0.0, |(u, b)| u as f64 * 100.0 / b.max(1) as f64);
                    kv(ui, "VRAM", local, share_color(vram_pct, crate::vram::warn_percent() as f64, 100.0));
                    if let Some((_, budget)) = stats.vram_local {
                        stacked_vram_bar(ui, stats.vram_parts, stats.vram_other.unwrap_or(0), budget);
                    }
                    let [rt, tex, buf, bvh] = stats.vram_parts;
                    ui.label(
                        RichText::new(format!(
                            "RT {:.1}G · Tex {:.1}G · Buf {:.1}G · BVH {:.1}G · Other {}G",
                            gib(rt),
                            gib(tex),
                            gib(buf),
                            gib(bvh),
                            gib_or(stats.vram_other)
                        ))
                        .size(10.0)
                        .color(DIM),
                    );
                    ui.label(RichText::new(capacity).size(10.0).color(FAINT));
                    hairline(ui);
                    kv(ui, "System RAM", format!("{:.1} / {:.1} GiB", gib(stats.ram_used), gib(stats.ram_total)), TEXT);
                    kv(ui, "Commit", format!("{:.1} GiB (sys {:.1}/{:.1})", gib(stats.commit), gib(stats.commit_used), gib(stats.commit_total)), DIM);
                });

            // Pipeline, Translators & CPU cores
            egui::Frame::new()
                .fill(GLASS_PANEL)
                .stroke(Stroke::new(1.0f32, BORDER_SUBTLE))
                .corner_radius(2.0)
                .inner_margin(Margin::symmetric(10, 7))
                .show(ui, |ui| {
                    ui.set_width((ui.available_width() - 2.0).max(160.0));
                    kv(ui, "GPU / Submit", format!("{:.1} / {:.1} ms", stats.card_ms, stats.submit_ms), TEXT);
                    kv(ui, "Copies / Textures", format!("{:.1} / {:.1} ms", stats.copies_ms, stats.textures_ms), DIM);
                    if let Some(t) = stats.translators {
                        kv(ui, "Translators", format!("{:.0} calls ({:.1} ms)", t.calls, t.ms), TEXT);
                        kv(ui, "Command lists", format!("{:.1} · {:.2} abandoned", t.lists, t.abandoned), DIM);
                        kv(
                            ui,
                            "Late lists",
                            format!("{:.1} ({:.1} ms · max {:.1} ms)", t.late_lists, t.late_ms, t.latest_ms),
                            if t.late_lists >= 1.0 { AMBER } else { DIM },
                        );
                    }
                    let [made, loaded, early] = stats.pipelines;
                    kv(ui, "Pipelines", format!("{loaded} cached · {made} new · {early} early"), TEXT);
                    kv(ui, "Shader cache", format!("{} hits · {} misses", stats.shader_cache.0, stats.shader_cache.1), DIM);
                    let q = stats.texture_queue;
                    kv(ui, "Tex queue", format!("{} due · {} wait · {} partial", q[1], q[2], q[3]), if q[2] > 0 { AMBER } else { DIM });
                    if !stats.cores_pct.is_empty() {
                        ui.add_space(2.0);
                        kv(ui, "CPU load", format!("{:.0}%", stats.cpu_pct), share_color(f64::from(stats.cpu_pct), 80.0, 95.0));
                        let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 18.0), Sense::hover());
                        let painter = ui.painter_at(rect);
                        let n = stats.cores_pct.len().max(1);
                        let w = rect.width() / n as f32;
                        for (i, pct) in stats.cores_pct.iter().enumerate() {
                            let x = rect.left() + i as f32 * w;
                            let col_r = Rect::from_min_max(pos2(x + 1.0, rect.top()), pos2(x + w - 1.0, rect.bottom()));
                            painter.rect_filled(col_r, 1.0, white_alpha(16));
                            let h = col_r.height() * (*pct / 100.0).clamp(0.0, 1.0);
                            if h >= 1.0 {
                                painter.rect_filled(
                                    Rect::from_min_max(pos2(col_r.left(), col_r.bottom() - h), col_r.max),
                                    1.0,
                                    if *pct >= 85.0 { ORANGE } else { ROSE },
                                );
                            }
                        }
                    }
                });

            for (name, age, rows) in super::feed::sections() {
                egui::Frame::new()
                    .fill(GLASS_PANEL)
                    .stroke(Stroke::new(1.0f32, BORDER_SUBTLE))
                    .corner_radius(2.0)
                    .inner_margin(Margin::symmetric(10, 6))
                    .show(ui, |ui| {
                        ui.set_width((ui.available_width() - 2.0).max(160.0));
                        kv(ui, name, format!("{age:.0}s ago"), FAINT);
                        for (k, v) in &rows {
                            kv(ui, k, v.clone(), SUBTEXT);
                        }
                    });
            }
        });

    // 2. Diagnostic Tools
    ui.add_space(4.0);
    egui::CollapsingHeader::new(RichText::new("DIAGNOSTIC TOOLS").size(10.5).strong().color(ROSE_TEXT))
        .default_open(true)
        .show(ui, |ui| {
            let record_enabled = std::env::var_os("VICTORY_RECORD").is_some_and(|v| !v.is_empty());
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = vec2(6.0, 5.0);
                for (label, act, enabled) in [
                    ("Dump Counters", Action::DumpCounters, true),
                    ("Log VRAM", Action::LogVideoMemory, true),
                    ("Save Pipelines", Action::SavePipelines, true),
                ] {
                    if chip_button(ui, label, false, enabled).clicked() {
                        actions.push(act);
                        state.note = Some((format!("{label} — written to log."), stats.now));
                    }
                }
                if cfg!(feature = "diagnostics") && chip_button(ui, "Record Frame", false, record_enabled).clicked() {
                    actions.push(Action::Record);
                    state.note = Some(("Frame capture queued.".to_owned(), stats.now));
                }
            });
            if let Some((text, at)) = &state.note
                && stats.now - at < 4.5
            {
                ui.add_space(4.0);
                note(ui, text, TEAL);
            }
        });

    // 3. Runtime Plumbing (moved out of player UI)
    ui.add_space(4.0);
    egui::CollapsingHeader::new(RichText::new("STREAMING & PIPELINE PLUMBING").size(10.5).strong().color(ROSE_TEXT))
        .default_open(false)
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 4.0;
            for e in crate::live::entries().iter().filter(|e| matches!(e.group, "Textures" | "Pipelines")) {
                entry_row(ui, state, e, None, inspector);
            }
        });

    // 4. Advanced Lighting Stand-in Internals (17 controls tucked cleanly here)
    ui.add_space(4.0);
    egui::CollapsingHeader::new(RichText::new("LIGHTING STAND-IN INTERNALS (17)").size(10.5).strong().color(ROSE_TEXT))
        .default_open(false)
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 4.0;
            for name in [
                "VICTORY_AMBIENT_CAMERA",
                "VICTORY_AMBIENT_SHADE radius",
                "VICTORY_AMBIENT_LIGHTS",
                "VICTORY_AMBIENT_SECONDARY",
                "VICTORY_AMBIENT_ALPHA",
                "VICTORY_AMBIENT_AIR",
                "VICTORY_AMBIENT_SETTLE ms",
                "VICTORY_AMBIENT_SETTLE jump",
                "VICTORY_REFLECT_GLASS",
                "VICTORY_REFLECT_WATER",
                "VICTORY_REFLECT_RAYMISS",
                "VICTORY_REFLECT_STANDIN_MOST",
                "VICTORY_REFLECT_STANDIN_LEAST",
                "VICTORY_REFLECT_SKYLIT",
                "VICTORY_AMBIENT_LOCAL_GATE",
                "VICTORY_LASER_DEPTH",
                "VICTORY_PARTICLE_DEPTH",
            ] {
                entry_row_by_name(ui, state, name, None, inspector);
            }
        });

    // 5. Launch Environment
    let env = crate::live::environment();
    ui.add_space(4.0);
    egui::CollapsingHeader::new(
        RichText::new(format!("LAUNCH ENVIRONMENT ({})", env.len())).size(10.5).strong().color(ROSE_TEXT),
    )
    .default_open(false)
    .show(ui, |ui| {
        if env.is_empty() {
            ui.label(RichText::new("No VICTORY_* launch variables set.").size(11.0).color(FAINT));
            return;
        }
        ui.horizontal(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut state.env_filter)
                    .hint_text("Filter VICTORY_* ...")
                    .desired_width(220.0),
            );
            if !state.env_filter.is_empty() && chip_button(ui, "Clear", false, true).clicked() {
                state.env_filter.clear();
            }
        });
        ui.add_space(4.0);
        let needle = state.env_filter.trim().to_ascii_lowercase();
        for (name, value) in env {
            if !needle.is_empty() && !name.to_ascii_lowercase().contains(&needle) && !value.to_ascii_lowercase().contains(&needle) {
                continue;
            }
            ui.horizontal(|ui| {
                ui.label(RichText::new(name).size(10.0).monospace().color(DIM));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(RichText::new(value).size(10.0).monospace().color(TEXT));
                });
            });
        }
    });
}

// ============================================================================
// F1 Floating Left Side Drawer (Layout 1 · Vice Glass)
// ============================================================================

/// The Vice Glass floating left side-drawer F1 menu; keeps the live game scene
/// visible on the right. Returns false once closed by its Close button.
pub(crate) fn menu(ctx: &egui::Context, stats: &Stats, state: &mut MenuState, ambient_on: bool, actions: &mut Vec<Action>) -> bool {
    let mut open = true;
    let screen = ctx.content_rect();
    let margin = 14.0;
    let drawer_w = (screen.width() * 0.37).clamp(420.0, 520.0).min((screen.width() - 2.0 * margin).max(320.0));
    let drawer_h = (screen.height() - 2.0 * margin).max(300.0);
    let drawer_rect = Rect::from_min_size(pos2(screen.left() + margin, screen.top() + margin), vec2(drawer_w, drawer_h));

    let shown: Vec<_> = shown_tabs().collect();
    if !shown.iter().any(|(t, _)| *t == state.tab) {
        state.tab = Tab::Display;
    }

    // Q / E keyboard tab cycling when no text field has focus.
    if !wants_keyboard() {
        let prev = ui_key(ctx, Key::Q);
        let next = ui_key(ctx, Key::E);
        if (prev || next) && let Some(pos) = shown.iter().position(|(t, _)| *t == state.tab) {
            let delta = if next { 1i32 } else { -1 };
            let idx = (pos as i32 + delta).rem_euclid(shown.len() as i32) as usize;
            state.tab = shown[idx].0;
        }
    }
    if state.selected_tab != state.tab {
        state.selected_tab = state.tab;
        state.selected_key.clear();
        state.last_inspector = InspectorInfo::default();
    }

    let enter_pressed = !wants_keyboard() && ui_key(ctx, Key::Enter);

    egui::Area::new(egui::Id::new("victory menu"))
        .fixed_pos(drawer_rect.min)
        .order(egui::Order::Foreground)
        .show(ctx, |ui| {
            ui.set_min_size(drawer_rect.size());
            ui.set_max_size(drawer_rect.size());

            // Tactical Slate matte obsidian drawer surface + 2px top amber rule.
            let p = ui.painter();
            p.rect(drawer_rect, 2.0, DRAWER_BG, Stroke::new(1.0f32, BORDER_GLASS), StrokeKind::Inside);
            p.rect_filled(Rect::from_min_size(drawer_rect.left_top(), vec2(drawer_rect.width(), 2.0)), 0.0, ROSE);

            let inner = drawer_rect.shrink2(vec2(14.0, 12.0));
            let mut body_ui = ui.new_child(egui::UiBuilder::new().max_rect(inner).layout(Layout::top_down(Align::Min)));
            body_ui.spacing_mut().item_spacing = vec2(6.0, 8.0);

            // 1. Compact Header: 3px amber mark + ReVIctory brand + live FPS/VRAM readout.
            body_ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 0.0;
                let (mark, _) = ui.allocate_exact_size(vec2(3.0, 14.0), Sense::hover());
                ui.painter().rect_filled(mark, 0.0, ROSE);
                ui.add_space(7.0);
                ui.label(RichText::new("RE").size(14.0).strong().color(TEXT));
                ui.label(RichText::new("VI").size(14.0).strong().color(ROSE));
                ui.label(RichText::new("CTORY").size(14.0).strong().color(TEXT));
                ui.add_space(7.0);
                pill_badge(ui, "F1", GLASS_WELL, DIM);

                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 10.0;
                    if let Some((used, budget)) = stats.vram_local {
                        let pct = used as f64 * 100.0 / budget.max(1) as f64;
                        let col = share_color(pct, crate::vram::warn_percent() as f64, 100.0);
                        ui.label(RichText::new(format!("{:.1}G VRAM", gib(used))).size(10.5).monospace().color(col));
                    }
                    ui.label(RichText::new(format!("{:.1} ms", stats.frame_ms)).size(10.5).monospace().color(DIM));
                    let (fps, _) = shown_rate(stats);
                    ui.label(RichText::new(format!("{fps:.0} FPS")).size(11.5).strong().monospace().color(fps_color(fps)));
                });
            });

            // 2. Flat Architectural Tab Bar with 2px amber bottom underline.
            let pending_edits = state.title_edits.len();
            let tab_bar_resp = body_ui
                .horizontal(|ui| {
                    let n = shown.len().max(1) as f32;
                    let gap = 2.0;
                    let tab_w = ((inner.width() - gap * (n - 1.0)) / n).max(46.0);
                    ui.spacing_mut().item_spacing.x = gap;
                    for (tab, name) in &shown {
                        let selected = state.tab == *tab;
                        let label = if *tab == Tab::Graphics && pending_edits > 0 {
                            format!("{} ({pending_edits})", name.to_ascii_uppercase())
                        } else {
                            name.to_ascii_uppercase()
                        };
                        let (r, resp) = ui.allocate_exact_size(vec2(tab_w, 26.0), Sense::click());
                        if resp.clicked() {
                            state.tab = *tab;
                        }
                        let p = ui.painter();
                        if selected {
                            p.rect_filled(r, 0.0, GLASS_PANEL);
                            p.rect_filled(Rect::from_min_max(pos2(r.left(), r.bottom() - 2.0), r.max), 0.0, ROSE);
                        } else if resp.hovered() {
                            p.rect_filled(r, 0.0, GLASS_PANEL_HOVER);
                        }
                        p.text(
                            r.center(),
                            Align2::CENTER_CENTER,
                            label,
                            FontId::monospace(10.5),
                            if selected { TEXT } else if resp.hovered() { SUBTEXT } else { DIM },
                        );
                    }
                })
                .response;
            body_ui.painter().line_segment(
                [pos2(inner.left(), tab_bar_resp.rect.bottom()), pos2(inner.right(), tab_bar_resp.rect.bottom())],
                Stroke::new(1.0f32, BORDER_GLASS),
            );

            // Reserve space at bottom for the compact 2-line inspector + sticky footer.
            let inspector_h = 62.0;
            let footer_h = 34.0;
            let used_top = body_ui.cursor().top() - inner.top();
            let scroll_h = (inner.height() - used_top - inspector_h - footer_h - 16.0).max(140.0);

            // 3. Scrollable Tab Body.
            let mut inspector = InspectorInfo::default();
            let scrolled = egui::ScrollArea::vertical()
                .id_salt(("vice drawer", state.tab as u8))
                .auto_shrink([false, false])
                .min_scrolled_height(scroll_h)
                .max_height(scroll_h)
                .show(&mut body_ui, |ui| {
                    ui.set_width((inner.width() - 10.0).max(160.0));
                    ui.spacing_mut().item_spacing = vec2(6.0, 5.0);
                    match state.tab {
                        Tab::Display => display_tab(ui, stats, state, &mut inspector),
                        Tab::Graphics => graphics_tab(ui, state, &mut inspector),
                        Tab::Lighting => lighting_tab(ui, state, ambient_on, &mut inspector),
                        Tab::Overlay => overlay_tab(ui, state, &mut inspector),
                        Tab::Cheats => cheats_tab(ui, state, &mut inspector),
                        Tab::Dev => dev_tab(ui, stats, actions, state, &mut inspector),
                    }
                    ui.add_space(6.0);
                });
            state.content_height = scrolled.content_size.y;

            if !inspector.title.is_empty() {
                state.last_inspector = inspector;
            }

            // 4. Compact Contextual Inspector Card.
            let info = &state.last_inspector;
            let insp_resp = egui::Frame::new()
                .fill(GLASS_WELL)
                .stroke(Stroke::new(1.0f32, BORDER_SUBTLE))
                .corner_radius(2.0)
                .inner_margin(Margin { left: 11, right: 10, top: 6, bottom: 6 })
                .show(&mut body_ui, |ui| {
                    ui.set_width((inner.width() - 22.0).max(160.0));
                    ui.set_min_height(inspector_h - 16.0);
                    if info.title.is_empty() {
                        ui.label(RichText::new("Hover any setting for details · Q / E switch tabs").size(10.5).color(FAINT));
                    } else {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(info.title.to_ascii_uppercase()).size(10.0).strong().monospace().color(ROSE_TEXT));
                            if let Some(entry_name) = info.reset_entry
                                && let Some(e) = crate::live::entries().iter().find(|e| e.name() == entry_name)
                                && e.changed()
                            {
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if ui
                                        .add(
                                            egui::Button::new(RichText::new("Reset").size(10.0).strong().color(TEXT))
                                                .fill(GLASS_PANEL_HOVER)
                                                .stroke(Stroke::new(1.0f32, BORDER_GLASS))
                                                .corner_radius(2.0)
                                                .min_size(vec2(0.0, 18.0)),
                                        )
                                        .clicked()
                                    {
                                        e.reset();
                                    }
                                });
                            }
                        });
                        ui.label(RichText::new(&info.body).size(11.0).color(DIM));
                    }
                })
                .response;
            if !info.title.is_empty() {
                body_ui.painter().rect_filled(Rect::from_min_size(insp_resp.rect.min, vec2(2.0, insp_resp.rect.height())), 0.0, ROSE);
            }

            // 5. Minimal Footer Bar.
            rose_rule(&mut body_ui);
            body_ui.horizontal(|ui| {
                let cap_badge = short_fps_cap_badge(crate::live::FRAME_INTERVAL_SET.get(), crate::live::FRAME_INTERVAL_MS.get());
                ui.label(RichText::new(format!("{cap_badge} · F1/ESC close · Q/E tabs")).size(10.0).monospace().color(DIM));
                ui.add_space(8.0);
                // Leave the game through its own shutdown, as its own menu does.
                if chip_button(ui, "Quit game", false, true).clicked() {
                    actions.push(Action::Quit);
                }
                if chip_button(ui, "Restart game", false, true).clicked() {
                    actions.push(Action::Restart);
                }

                if state.tab == Tab::Graphics {
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        let settings = super::feed::title_settings();
                        let editable = settings.as_ref().is_some_and(|s| s.edit.is_ok());
                        let pending = state.title_edits.len();
                        let apply_lbl = if pending > 0 { format!("Apply ({pending})") } else { "Apply".to_owned() };
                        let apply_clicked = chip_button(ui, &apply_lbl, pending > 0, editable).clicked() || (editable && pending > 0 && enter_pressed);
                        if apply_clicked {
                            let changes = if !state.title_edits.is_empty() {
                                std::mem::take(&mut state.title_edits)
                            } else {
                                settings.as_ref().map(|s| s.knobs.iter().map(|k| (k.name, k.value)).collect()).unwrap_or_default()
                            };
                            super::feed::request_title_settings(changes);
                            super::feed::force_title_settings();
                        }
                        if pending > 0 && chip_button(ui, "Revert", false, true).clicked() {
                            state.title_edits.clear();
                        }
                    });
                }
            });
        });
    let _ = &mut open;
    open
}

fn ui_key(ctx: &egui::Context, key: Key) -> bool {
    ctx.input(|i| i.key_pressed(key))
}

// ============================================================================
// Startup Progress Card (matched to Vice Glass)
// ============================================================================

/// What the startup card says: from the first present until the title
/// draws its world (`host/panel.rs` decides when).
#[derive(Clone, Default, Debug)]
pub(crate) struct Startup {
    /// Seconds since the process began.
    pub(crate) elapsed: f32,
    /// Shaders found in the cache and translated, and how many a second
    /// became ready lately.
    pub(crate) shaders: (u64, u64),
    pub(crate) shaders_per_s: f64,
    /// Title pipelines started early, and how many the early list names.
    pub(crate) early: (u64, u64),
    /// Host pipelines made or loaded, those still being made, and those
    /// compiled afresh (not from a cache).
    pub(crate) pipelines_ready: u64,
    pub(crate) making: u64,
    pub(crate) compiled: u64,
    /// Bytes the title's DirectStorage reads delivered, and lately a second.
    pub(crate) data: u64,
    pub(crate) data_per_s: f64,
    /// Draws in the title's frames lately.
    pub(crate) draws: u64,
    /// 1 shown; down to 0 as it goes.
    pub(crate) opacity: f32,
}

/// The step the start is at, and its progress (0..1) where a total is known.
pub(crate) fn startup_step(s: &Startup) -> (String, Option<f32>) {
    let mb = |b: f64| b / 1e6;
    let pipelines_total = s.pipelines_ready + s.making;
    if s.making > 16 || (s.making > 0 && s.compiled > 0) {
        let progress = (pipelines_total > 0).then(|| s.pipelines_ready as f32 / pipelines_total as f32);
        return (format!("Compiling pipelines: {} left", s.making), progress);
    }
    if s.shaders_per_s > 20.0 {
        let (hits, translated) = s.shaders;
        let progress = (s.early.1 > 0).then(|| (s.pipelines_ready as f32 / s.early.1 as f32).min(1.0));
        let text = if s.early.1 > 0 {
            format!("Preparing shaders: {} ready ({translated} translated) · pipelines {} of {}", hits + translated, s.pipelines_ready.min(s.early.1), s.early.1)
        } else {
            format!("Preparing shaders: {} ready ({translated} translated)", hits + translated)
        };
        return (text, progress);
    }
    if s.data_per_s > 1e6 {
        return (format!("The game is loading its data: {:.0} MB read, {:.0} MB/s", mb(s.data as f64), mb(s.data_per_s)), None);
    }
    if s.elapsed < 1.5 && s.draws == 0 && s.shaders == (0, 0) {
        return ("Starting the GPU".to_owned(), None);
    }
    if s.shaders == (0, 0) && s.pipelines_ready == 0 {
        return ("Loading the pipeline cache".to_owned(), None);
    }
    ("The game is starting".to_owned(), None)
}

/// A line on the caches: warm, or a first start that takes long.
pub(crate) fn startup_caches(s: &Startup) -> (&'static str, Color32) {
    if s.shaders.1 > 64 || s.compiled > 32 {
        ("First start or a new translator: shaders and pipelines are being made, this can take a few minutes.", AMBER)
    } else if s.shaders.0 > 0 || s.pipelines_ready > 0 {
        ("Caches warm: shaders and pipelines from earlier runs.", TEAL)
    } else {
        ("Reading the caches.", DIM)
    }
}

/// The startup card, small, in the top right corner.
pub(crate) fn startup_card(ctx: &egui::Context, s: &Startup) {
    let time = ctx.input(|i| i.time) as f32;
    egui::Area::new(egui::Id::new("victory startup"))
        .anchor(Align2::RIGHT_TOP, vec2(-20.0, 20.0))
        .interactable(false)
        .order(egui::Order::Foreground)
        .show(ctx, |ui| {
            ui.multiply_opacity(s.opacity.clamp(0.0, 1.0));
            let resp = egui::Frame::new()
                .fill(HUD_SCRIM_DARK)
                .stroke(Stroke::new(1.0f32, BORDER_GLASS))
                .corner_radius(2.0)
                .inner_margin(Margin { left: 13, right: 12, top: 9, bottom: 9 })
                .show(ui, |ui| {
                    ui.set_width(300.0);
                    ui.spacing_mut().item_spacing.y = 4.0;
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 0.0;
                        ui.label(RichText::new("STARTING RE").size(11.5).strong().monospace().color(TEXT));
                        ui.label(RichText::new("VI").size(11.5).strong().monospace().color(ROSE));
                        ui.label(RichText::new("CTORY").size(11.5).strong().monospace().color(TEXT));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            let t = s.elapsed.max(0.0) as u32;
                            ui.label(RichText::new(format!("{}:{:02}", t / 60, t % 60)).size(11.0).monospace().color(DIM));
                        });
                    });
                    let (text, progress) = startup_step(s);
                    ui.label(RichText::new(text).size(11.5).color(TEXT));
                    let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 3.0), Sense::hover());
                    let p = ui.painter();
                    p.rect_filled(rect, 0.0, BORDER_SUBTLE);
                    match progress {
                        Some(done) => {
                            let fill = Rect::from_min_size(rect.min, vec2(rect.width() * done.clamp(0.0, 1.0), rect.height()));
                            if fill.width() >= 1.0 {
                                p.rect_filled(fill, 0.0, ROSE);
                            }
                        }
                        None => {
                            let width = rect.width() * 0.3;
                            let x = rect.left() - width + (time * 0.45).fract() * (rect.width() + width);
                            let band = Rect::from_min_max(pos2(x.max(rect.left()), rect.top()), pos2((x + width).min(rect.right()), rect.bottom()));
                            if band.width() >= 1.0 {
                                gradient(p, band, ROSE.gamma_multiply(0.25), ROSE);
                            }
                        }
                    }
                    let (hits, translated) = s.shaders;
                    ui.label(
                        RichText::new(format!(
                            "shaders {} · pipelines {} ready · data {:.1} GB read",
                            hits + translated,
                            s.pipelines_ready,
                            s.data as f64 / 1e9
                        ))
                        .size(10.0)
                        .monospace()
                        .color(FAINT),
                    );
                    let (caches, color) = startup_caches(s);
                    ui.label(RichText::new(caches).size(10.0).color(color));
                })
                .response;
            ui.painter().rect_filled(Rect::from_min_size(resp.rect.min, vec2(3.0, resp.rect.height())), 0.0, ROSE);
        });
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A plausible frame's numbers for pictures of the overlay.
    pub(crate) fn sample_stats() -> Stats {
        let mut s = Stats {
            fps: 31.4,
            frame_ms: 31.8,
            p90_ms: 38.0,
            low1_fps: 17.0,
            max_ms: 81.0,
            card_busy: 88.0,
            card_ms: 28.0,
            submit_ms: 19.6,
            copies_ms: 1.4,
            textures_ms: 3.1,
            draws: 8903,
            size: (1920, 1080),
            gpu_name: "AMD Radeon RX 9070 XT".into(),
            cpu_name: "AMD Ryzen 7 9800X3D".into(),
            cpu_pct: 41.0,
            cores_pct: (0..16).map(|i| [62.0, 35.0, 91.0, 20.0, 48.0, 12.0, 70.0, 30.0][i % 8]).collect(),
            vram_local: Some((11_800 << 20, 13_400 << 20)),
            vram_reserved: Some(7_700 << 20),
            vram_dedicated: Some(16 << 30),
            vram_shared: Some(900 << 20),
            vram_parts: [2_900 << 20, 4_100 << 20, 1_300 << 20, 800 << 20],
            vram_other: Some(2_700 << 20),
            vram_others: None,
            commit: 33 << 30,
            ram_used: 41 << 30,
            ram_total: 64 << 30,
            commit_used: 52 << 30,
            commit_total: 80 << 30,
            translators: Some(Translators { calls: 61_000.0, ms: 14.2, lists: 23.0, abandoned: 0.1, late_lists: 0.4, late_ms: 1.3, latest_ms: 2.8 }),
            texture_queue: [4096, 12, 0, 3, 2],
            texture_uploads: (182_000, 31 << 30),
            pipelines_making: 2,
            pipelines: [412, 6_900, 1_200],
            pipeline_paths: [[6_900, 6_900 * 2_000, 15_000], [0, 0, 0], [380, 380 * 9_000, 140_000], [32, 32 * 700_000, 1_900_000]],
            shader_cache: (7_350, 12),
            interval_ms: Some(33.333),
            title_interval_ms: Some(33.333),
            now: 12.0,
            ..Default::default()
        };
        s.history.extend((0..360).map(|i| {
            let t = 2.0 + i as f32 * (10.0 / 360.0);
            let wobble = ((i as f32) * 0.37).sin() * 3.0 + ((i as f32) * 0.11).cos() * 2.0;
            let spike = if i % 97 == 40 { 45.0 } else if i % 53 == 7 { 18.0 } else { 0.0 };
            (t, 31.5 + wobble + spike)
        }));
        s
    }

    #[test]
    fn video_memory_keeps_budget_capacity_and_usage_distinct() {
        let lines = video_memory_lines(Some((17 << 30, 16 << 30)), Some(24 << 30), Some(1 << 29));
        assert_eq!(lines, ["17.0 of 16.0 GiB budget", "capacity 24.0 GiB · shared 0.5 GiB"]);
        assert_eq!(video_memory_lines(None, None, Some(0))[0], "N/A of N/A GiB budget");
    }

    #[test]
    fn the_start_says_its_step() {
        let mut s = Startup { elapsed: 0.5, ..Default::default() };
        assert_eq!(startup_step(&s), ("Starting the GPU".to_owned(), None));
        s.elapsed = 3.0;
        assert_eq!(startup_step(&s).0, "Loading the pipeline cache");
        s.shaders = (900, 4);
        s.shaders_per_s = 500.0;
        s.early = (3000, 4000);
        s.pipelines_ready = 1000;
        let (text, progress) = startup_step(&s);
        assert_eq!(text, "Preparing shaders: 904 ready (4 translated) · pipelines 1000 of 4000");
        assert_eq!(progress, Some(0.25));
        s.making = 300;
        s.compiled = 5;
        assert_eq!(startup_step(&s), ("Compiling pipelines: 300 left".to_owned(), Some(1000.0 / 1300.0)));
        s.making = 0;
        s.shaders_per_s = 0.0;
        s.data = 2_000_000_000;
        s.data_per_s = 300e6;
        assert_eq!(startup_step(&s), ("The game is loading its data: 2000 MB read, 300 MB/s".to_owned(), None));
        assert_eq!(startup_caches(&s).1, TEAL);
        s.shaders.1 = 2000;
        assert_eq!(startup_caches(&s).1, AMBER);
    }

    #[test]
    fn levels_are_named() {
        assert_eq!(knob_value("directionalShadowQuality", 3), "4096 px cascades");
        assert_eq!(knob_value("taa", 0), "Off (no TAA, no jitter)");
        assert_eq!(knob_short_value("taa", 1), "TAA");
        assert_eq!(knob_short_value("taa", 2), "TAA High");
        assert_eq!(knob_label("taa"), "Anti-aliasing");
        let taa = TitleKnob { name: "taa", value: 1, start: 1, max: 2 };
        assert_eq!(knob_choices(&taa), 0..=2);
        assert_eq!(knob_value("treeQuality", 2), "Level 2");
        assert_eq!(knob_short_value("treeQuality", 2), "High");
        assert_eq!(knob_label("imposterQuality"), "Far trees");
        let k = TitleKnob { name: "treeQuality", value: 5, start: 0, max: 7 };
        assert_eq!(knob_choices(&k), 0..=5);
        let k = TitleKnob { name: "treeQuality", value: 0, start: 1, max: 7 };
        assert_eq!(knob_choices(&k), 0..=3);
    }

    #[test]
    fn fps_cap_labels_match_presets() {
        assert_eq!(current_fps_cap_label(false, 33.333), "Game Default (30 FPS)");
        assert_eq!(current_fps_cap_label(true, 0.0), "Uncapped");
        assert_eq!(current_fps_cap_label(true, 16.667), "60 FPS  (16.7 ms)");
        assert_eq!(current_fps_cap_label(true, 33.333), "30 FPS  (33.3 ms)");
        assert_eq!(current_fps_cap_label(true, 10.0), "100 FPS  (10.0 ms)");
    }

    /// Every HUD style and every drawer tab builds cleanly without panicking.
    #[test]
    fn every_tab_builds() {
        let ctx = egui::Context::default();
        apply_style(&ctx);
        let stats = sample_stats();
        let mut state = MenuState::default();
        for (tab, _) in TABS {
            state.tab = tab;
            for _ in 0..2 {
                let input = egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, vec2(1280.0, 720.0))),
                    ..Default::default()
                };
                let out = ctx.run(input, |ctx| {
                    hud(ctx, &stats);
                    let mut actions = Vec::new();
                    assert!(menu(ctx, &stats, &mut state, false, &mut actions));
                });
                assert!(!out.shapes.is_empty());
            }
        }
        // Test all 4 F3 HUD layout modes directly.
        for style in HudStyle::ALL {
            let out = ctx.run(egui::RawInput::default(), |ctx| {
                egui::Area::new(egui::Id::new(("test hud", style as u8))).show(ctx, |ui| match style {
                    HudStyle::Frameless => hud_frameless(ui, &stats, 0.85, true, true, true),
                    HudStyle::Ticker => hud_ticker(ui, &stats, 0.85, true, true, true),
                    HudStyle::Card => hud_card(ui, &stats, 0.85, true, true, true),
                    HudStyle::Pill => hud_pill(ui, &stats, 0.85, true),
                });
            });
            assert!(!out.shapes.is_empty());
        }
        // Directly exercise Cheats and Dev tabs even when opt-in flags are off.
        let out = ctx.run(egui::RawInput::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                let mut insp = InspectorInfo::default();
                let mut actions = Vec::new();
                cheats_tab(ui, &mut state, &mut insp);
                dev_tab(ui, &stats, &mut actions, &mut state, &mut insp);
            });
        });
        assert!(!out.shapes.is_empty());
    }

    #[test]
    fn the_fps_shown_follows_frame_generation() {
        let mut s = sample_stats();
        assert_eq!(shown_rate(&s), (s.fps, None));
        s.generation = Some(Generation { presented_fps: 118.0, real_fps: 60.0, measured: true, share: 1.0, hudless: 1.0 });
        assert_eq!(shown_rate(&s), (118.0, Some("real 60".to_owned())));
        s.generation = Some(Generation { presented_fps: 90.0, real_fps: 60.0, measured: false, share: 0.5, hudless: 0.0 });
        assert_eq!(shown_rate(&s), (90.0, Some("real 60 · est.".to_owned())));
        s.generation = Some(Generation { presented_fps: 60.0, real_fps: 60.0, measured: true, share: 0.0, hudless: 0.0 });
        assert_eq!(shown_rate(&s), (s.fps, None));
    }

    #[test]
    fn the_next_starts_fsr_choice_reads_back_with_defaults() {
        assert_eq!(fsr_next(None, None), ("off".to_owned(), "3".to_owned()));
        assert_eq!(fsr_next(Some("balanced"), Some("4")), ("balanced".to_owned(), "4".to_owned()));
        assert_eq!(fsr_next(Some(" performance "), Some("5")), ("performance".to_owned(), "3".to_owned()));
        assert_eq!(fsr_next(Some("ultra"), None), ("off".to_owned(), "3".to_owned()));
    }
}
