//! The presenter's overlay ([`crate::overlay`]): the run's numbers taken a
//! few times a second from the counters of the frame-rate line, memory,
//! textures, translators and pipelines ([`Panel::frame`], after a present),
//! and the HUD and menu built with egui and drawn onto the swap chain's
//! buffer before the next present ([`Panel::draw`]). With neither shown a
//! frame looks at two flags and records nothing. With only the HUD shown,
//! egui runs when the numbers change (four times a second); its meshes are
//! drawn again on the frames between.

use std::collections::VecDeque;
use std::sync::OnceLock;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use egui::epaint::ClippedPrimitive;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::{Host, HostList, transition};
use crate::overlay::paint::Painter;
use crate::overlay::ui::{self, Action, MenuState, Startup, Stats, Translators};
use crate::overlay::{self as overlay, input};

/// How often the numbers are taken.
const EVERY: Duration = Duration::from_millis(250);

/// Asks the title's window to close with `WM_CLOSE`, as its own menu does, so
/// the title's shutdown (and its save) runs. The launcher starts the game
/// again when the run leaves [`victory_core::restart::AGAIN`].
fn close_title_window() {
    use windows_sys::Win32::Foundation::HWND;
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        EnumWindows, GetWindowThreadProcessId, IsWindowVisible, PostMessageW, WM_CLOSE,
    };
    unsafe extern "system" fn visit(window: HWND, _: isize) -> i32 {
        let mut owner = 0u32;
        // SAFETY: plain queries of a window the enumeration gave us.
        unsafe { GetWindowThreadProcessId(window, &mut owner) };
        if owner == std::process::id() && unsafe { IsWindowVisible(window) } != 0 {
            // SAFETY: a visible window of this process; only a message is posted.
            unsafe { PostMessageW(window, WM_CLOSE, 0, 0) };
            return 0;
        }
        1
    }
    // SAFETY: `visit` reads and posts only to windows of this process.
    unsafe { EnumWindows(Some(visit), 0) };
}

/// Private committed bytes of the current process.
fn process_private_bytes() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS { cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32, ..Default::default() };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    c.PagefileUsage as u64
}

/// CPU brand name from CPUID (`0x80000002..=0x80000004`), trimmed.
fn cpu_name() -> &'static str {
    static NAME: OnceLock<String> = OnceLock::new();
    NAME.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            let mut raw = [0u8; 48];
            for (i, leaf) in (0x8000_0002u32..=0x8000_0004).enumerate() {
                let r = std::arch::x86_64::__cpuid(leaf);
                raw[i * 16..i * 16 + 4].copy_from_slice(&r.eax.to_le_bytes());
                raw[i * 16 + 4..i * 16 + 8].copy_from_slice(&r.ebx.to_le_bytes());
                raw[i * 16 + 8..i * 16 + 12].copy_from_slice(&r.ecx.to_le_bytes());
                raw[i * 16 + 12..i * 16 + 16].copy_from_slice(&r.edx.to_le_bytes());
            }
            let s = String::from_utf8_lossy(&raw);
            let clean = s
                .trim_matches(|c: char| c == '\0' || c.is_whitespace())
                .replace("8-Core Processor", "")
                .replace("16-Core Processor", "")
                .replace("12-Core Processor", "")
                .replace("6-Core Processor", "")
                .replace("Processor", "");
            clean.split_whitespace().collect::<Vec<_>>().join(" ")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            "CPU".to_owned()
        }
    })
}

/// Name and dedicated capacity of the adapter.
fn gpu_info(host: &Host) -> (String, Option<u64>) {
    static INFO: OnceLock<(String, Option<u64>)> = OnceLock::new();
    INFO.get_or_init(|| {
        let Some(adapter) = host.adapter.as_ref() else {
            return ("GPU".to_owned(), None);
        };
        // SAFETY: plain DXGI descriptor query.
        let Ok(desc) = (unsafe { adapter.GetDesc1() }) else {
            return ("GPU".to_owned(), None);
        };
        let end = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
        let name = String::from_utf16_lossy(&desc.Description[..end]).trim().to_owned();
        (if name.is_empty() { "GPU".to_owned() } else { name }, Some(desc.DedicatedVideoMemory as u64))
    })
    .clone()
}

/// System RAM: `(used_phys, total_phys, used_commit, total_commit)` in bytes.
fn system_memory() -> (u64, u64, u64, u64) {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain sized query.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: as above.
    if unsafe { GlobalMemoryStatusEx(&mut m) } == 0 {
        return (0, 0, 0, 0);
    }
    (
        m.ullTotalPhys.saturating_sub(m.ullAvailPhys),
        m.ullTotalPhys,
        m.ullTotalPageFile.saturating_sub(m.ullAvailPageFile),
        m.ullTotalPageFile,
    )
}

/// Per-logical-CPU utilization tracker via `NtQuerySystemInformation(8)`.
#[derive(Default)]
struct CpuMeter {
    prev: Vec<(i64, i64)>,
    total_pct: f32,
    cores_pct: Vec<f32>,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SysProcPerfInfo {
    idle: i64,
    kernel: i64,
    user: i64,
    dpc: i64,
    interrupt: i64,
    interrupt_count: u32,
    _pad: u32,
}

impl CpuMeter {
    fn sample(&mut self) {
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
        type NtQuery = unsafe extern "system" fn(u32, *mut u8, u32, *mut u32) -> i32;
        static FN: OnceLock<Option<NtQuery>> = OnceLock::new();
        // SAFETY: a function of ntdll by its name, of that signature.
        let query = *FN.get_or_init(|| unsafe {
            let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
            if ntdll.is_null() {
                return None;
            }
            let p = GetProcAddress(ntdll, c"NtQuerySystemInformation".as_ptr().cast())?;
            Some(std::mem::transmute::<unsafe extern "system" fn() -> isize, NtQuery>(p))
        });
        let Some(query) = query else { return };
        let n = std::thread::available_parallelism().map_or(8, |n| n.get()).min(64);
        let mut buf = vec![SysProcPerfInfo::default(); n];
        let mut ret = 0u32;
        // SystemProcessorPerformanceInformation = 8.
        // SAFETY: a buffer of the size given.
        let status =
            unsafe { query(8, buf.as_mut_ptr().cast(), (buf.len() * size_of::<SysProcPerfInfo>()) as u32, &mut ret) };
        if status < 0 {
            return;
        }
        let count = (ret as usize / size_of::<SysProcPerfInfo>()).min(buf.len());
        if count == 0 {
            return;
        }
        let now: Vec<(i64, i64)> = buf[..count].iter().map(|p| (p.idle, p.kernel + p.user)).collect();
        if self.prev.len() == count {
            self.cores_pct.clear();
            let mut sum = 0.0f32;
            for (&before, &after) in self.prev.iter().zip(&now) {
                let busy = busy_pct(before, after);
                self.cores_pct.push(busy);
                sum += busy;
            }
            self.total_pct = sum / count as f32;
        }
        self.prev = now;
    }
}

/// The counters read for it. They grow, or go back to 0 with the
/// frame-rate line (right behind a look of ours).
#[derive(Clone, Copy, Default)]
struct Counters([u64; COUNTERS]);

const COUNTERS: usize = 7;

impl Counters {
    fn now() -> Counters {
        use super::{CARD_CLOCK_US, PREPARING};
        let get = |a: &std::sync::atomic::AtomicU64| a.load(Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        let record_ns = crate::copystat::peek(crate::copystat::C::RecordNs);
        #[cfg(not(feature = "diagnostics"))]
        let record_ns = 0;
        Counters([
            super::worked(),
            get(&CARD_CLOCK_US[0]),
            get(&PREPARING[0]),
            get(&PREPARING[2]),
            crate::draw::dropped_now(),
            crate::draw::drawn(),
            record_ns,
        ])
    }

    /// What came since `before`, per frame.
    fn since(self, before: Counters, frames: f64) -> [f64; COUNTERS] {
        let mut out = [0.0; COUNTERS];
        for (i, out) in out.iter_mut().enumerate() {
            let (was, is) = (before.0[i], self.0[i]);
            *out = if is >= was { is - was } else { is } as f64 / frames;
        }
        out
    }
}

/// The share of frame times at or under which `q` of them are (0..1).
fn quantile(history: &VecDeque<(f32, f32)>, since: f32, q: f64) -> Option<f64> {
    let mut times: Vec<f32> = history.iter().filter(|(t, _)| *t >= since).map(|h| h.1).collect();
    if times.is_empty() {
        return None;
    }
    times.sort_by(f32::total_cmp);
    let at = ((times.len() as f64 * q) as usize).min(times.len() - 1);
    Some(f64::from(times[at]))
}

/// Seconds since this process began.
fn process_seconds() -> f32 {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::SystemInformation::GetSystemTimeAsFileTime;
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};
    let ticks = |t: FILETIME| (u64::from(t.dwHighDateTime) << 32) | u64::from(t.dwLowDateTime);
    let (mut created, mut ended, mut kernel, mut user, mut now) =
        (FILETIME::default(), FILETIME::default(), FILETIME::default(), FILETIME::default(), FILETIME::default());
    // SAFETY: our own process; room for the answers.
    unsafe {
        if GetProcessTimes(GetCurrentProcess(), &mut created, &mut ended, &mut kernel, &mut user) == 0 {
            return 0.0;
        }
        GetSystemTimeAsFileTime(&mut now);
    }
    ticks(now).saturating_sub(ticks(created)) as f32 / 1e7
}

/// How long the startup card takes to go once the title draws its world.
const STARTUP_FADE: Duration = Duration::from_millis(700);
/// Draws a frame from which a frame is the title's world, how long they
/// must last, and how long the card stays at most (longer while pipelines
/// of ours are still being made, up to the last).
const WORLD_DRAWS: u64 = 1000;
const WORLD_FOR: Duration = Duration::from_secs(2);
const STARTUP_MOST: Duration = Duration::from_secs(90);
const STARTUP_LAST: Duration = Duration::from_secs(600);
/// How long the shaders and pipelines must have stopped being prepared,
/// once they were, before the card goes ([`until_shaders`]).
const PREPARED_FOR: Duration = Duration::from_secs(2);

/// Whether the startup card goes once shaders are prepared
/// (`VICTORY_STARTUP_CARD_UNTIL_SHADERS`, on unless `0`: else it stays
/// until the title draws its world).
fn until_shaders() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_STARTUP_CARD_UNTIL_SHADERS").is_none_or(|v| v != "0"))
}

/// Whether the card's step is preparing shaders or compiling pipelines
/// (the first two steps of `overlay::ui::startup_step`).
fn preparing(s: &Startup) -> bool {
    s.making > 16 || (s.making > 0 && s.compiled > 0) || s.shaders_per_s > 20.0
}

/// What the startup card follows, from the first present on.
struct StartupState {
    began: Instant,
    world_since: Option<Instant>,
    /// Whether shaders or pipelines were seen being prepared, and since when
    /// they no longer are.
    prepared: bool,
    prepared_since: Option<Instant>,
    ended: Option<Instant>,
    /// The last look: when, shaders ready, bytes read.
    last: Option<(Instant, u64, u64)>,
    /// When egui last ran for it (it animates at 15 a second).
    last_run: Option<Instant>,
    info: Startup,
}

impl StartupState {
    fn new(now: Instant) -> StartupState {
        StartupState {
            began: now,
            world_since: None,
            prepared: false,
            prepared_since: None,
            ended: None,
            last: None,
            last_run: None,
            info: Startup { opacity: 1.0, elapsed: process_seconds(), ..Default::default() },
        }
    }

    /// Whether it still shows (fading for a moment once done).
    fn shown(&self) -> bool {
        self.ended.is_none_or(|t| t.elapsed() < STARTUP_FADE)
    }

    /// Takes the numbers it shows; ends once the title has drawn its world
    /// for a while (`draws` a frame lately).
    fn update(&mut self, now: Instant, draws: u64, counts: [u64; 4], paths: [[u64; 3]; 4], making: u64) {
        let (hits, translated) = crate::shader_cache::counts();
        let data = crate::overlay::feed::data_read();
        let ready = hits + translated;
        let info = &mut self.info;
        if let Some((at, shaders_before, data_before)) = self.last {
            let dt = (now - at).as_secs_f64().max(1e-3);
            let smooth = |old: f64, new: f64| old * 0.5 + new * 0.5;
            info.shaders_per_s = smooth(info.shaders_per_s, ready.saturating_sub(shaders_before) as f64 / dt);
            info.data_per_s = smooth(info.data_per_s, data.saturating_sub(data_before) as f64 / dt);
        }
        self.last = Some((now, ready, data));
        info.elapsed = process_seconds();
        info.shaders = (hits, translated);
        info.early = (counts[2], counts[3]);
        info.pipelines_ready = counts[0] + counts[1];
        info.making = making;
        info.compiled = paths[1][0] + paths[3][0];
        info.data = data;
        info.draws = draws;
        if self.ended.is_some() {
            return;
        }
        if draws >= WORLD_DRAWS {
            let since = *self.world_since.get_or_insert(now);
            if now - since >= WORLD_FOR {
                self.ended = Some(now);
            }
        } else {
            self.world_since = None;
        }
        // Once shaders and pipelines were prepared ("Preparing shaders",
        // "Compiling pipelines") and that has stopped for a moment, the card
        // goes: what follows is the title's own loading.
        if until_shaders() {
            if preparing(info) {
                self.prepared = true;
                self.prepared_since = None;
            } else if self.prepared {
                let since = *self.prepared_since.get_or_insert(now);
                if now - since >= PREPARED_FOR {
                    self.ended = Some(now);
                }
            }
        }
        let up = now - self.began;
        if (up >= STARTUP_MOST && making == 0) || up >= STARTUP_LAST {
            self.ended = Some(now);
        }
        if self.ended.is_some() {
            tracing::info!(
                seconds = format_args!("{:.1}", info.elapsed),
                draws,
                shaders = ready,
                translated,
                pipelines = info.pipelines_ready,
                data_mb = data / 1_000_000,
                prepared = self.prepared,
                "overlay: the startup card goes (shaders prepared, the title draws its world, or it stayed its longest)"
            );
        }
    }

    /// What to show now, faded as it goes.
    fn now(&self) -> Startup {
        let mut info = self.info.clone();
        info.opacity = self.ended.map_or(1.0, |t| 1.0 - t.elapsed().as_secs_f32() / STARTUP_FADE.as_secs_f32());
        info
    }
}

/// The panel of a presenter.
pub(super) struct Panel {
    log_hitches: bool,
    previous_present: Option<(Instant, Counters)>,
    began: Instant,
    since: Instant,
    frames: u32,
    last: Instant,
    worst: f64,
    before: Counters,
    history: VecDeque<(f32, f32)>,
    cpu: CpuMeter,
    last_size: (u32, u32),
    stats: Stats,
    /// The numbers changed since egui last ran.
    fresh: bool,
    /// Frames since the frame-rate line (its counters went back to 0 then).
    line_frames: u32,
    ctx: Option<egui::Context>,
    painter: Option<Painter>,
    failed: bool,
    /// The last frame's meshes, at that scale and for that size.
    primitives: Vec<ClippedPrimitive>,
    drawn_for: (f32, (u32, u32), bool, bool, bool),
    menu: MenuState,
    actions: Vec<Action>,
    /// The startup card's state, while it is shown (`None` once gone).
    startup: Option<StartupState>,
    /// Frame generation's rates, from the presenter (`crate::framegen`).
    generation: Option<ui::Generation>,
    /// The frame recording's mark drawn (`crate::flashrec`).
    mark: Option<String>,
}

/// What the frame recording's mark says now (diagnostics builds).
fn rec_mark() -> Option<String> {
    #[cfg(feature = "diagnostics")]
    return crate::flashrec::mark();
    #[cfg(not(feature = "diagnostics"))]
    None
}

impl Panel {
    /// Frame generation's rates now (`None` without its swap chain).
    pub(super) fn set_generation(&mut self, generation: Option<ui::Generation>) {
        if self.generation != generation {
            self.generation = generation;
            self.stats.generation = generation;
            self.fresh = true;
        }
    }

    /// Whether anything of the overlay is to be drawn this frame (the
    /// startup card that is done goes; nothing shown, the last meshes go).
    pub(super) fn showing(&mut self) -> bool {
        if self.startup.as_ref().is_some_and(|s| !s.shown()) {
            self.startup = None;
        }
        let shown = overlay::menu_open()
            || overlay::picker::is_open()
            || overlay::hud_shown()
            || self.startup.is_some()
            || rec_mark().is_some();
        if !shown {
            self.primitives.clear();
        }
        shown
    }

    pub(super) fn new() -> Panel {
        let now = Instant::now();
        Panel {
            began: now,
            since: now,
            frames: 0,
            last: now,
            log_hitches: crate::switch::on("VICTORY_PANEL_LOG"),
            previous_present: None,
            worst: 0.0,
            before: Counters::default(),
            history: VecDeque::new(),
            cpu: CpuMeter::default(),
            last_size: (0, 0),
            stats: Stats::default(),
            fresh: false,
            line_frames: 0,
            ctx: None,
            painter: None,
            failed: false,
            primitives: Vec::new(),
            drawn_for: (0.0, (0, 0), false, false, false),
            menu: MenuState::default(),
            actions: Vec::new(),
            startup: overlay::startup_card().then(|| StartupState::new(now)),
            generation: None,
            mark: None,
        }
    }

    fn seconds(&self, at: Instant) -> f32 {
        (at - self.began).as_secs_f32()
    }

    /// A frame was presented; `line`: the counters go back to 0 right behind
    /// this call.
    pub(super) fn frame(&mut self, line: bool) {
        input::poll();
        if self.log_hitches {
            self.log_present();
        }
        self.line_frames += 1;
        let line_frames = self.line_frames;
        if line {
            self.line_frames = 0;
        }
        if !overlay::hud_shown() && !overlay::menu_open() && self.startup.is_none() && rec_mark().is_none() {
            self.frames = 0;
            return;
        }
        let now = Instant::now();
        let t = self.seconds(now);
        if line && let Some((stats, late)) = crate::list::thin::peek() {
            let frames = f64::from(line_frames.max(1));
            let per = |v: u64| v as f64 / frames;
            self.stats.translators = Some(Translators {
                calls: per(stats[0]),
                ms: per(stats[1]) / 1e3,
                lists: per(stats[2]),
                abandoned: per(stats[3]),
                late_lists: per(late[0]),
                late_ms: per(late[1]) / 1e3,
                latest_ms: late[2] as f64 / 1e3,
            });
        }
        if self.frames == 0 && now - self.last > 2 * EVERY {
            (self.since, self.last, self.worst, self.before) = (now, now, 0.0, Counters::now());
            self.cpu.sample();
        } else {
            let ms = (now - self.last).as_secs_f64() * 1e3;
            self.history.push_back((t, ms as f32));
            while self.history.front().is_some_and(|h| t - h.0 > ui::GRAPH_SECONDS + 1.0) {
                self.history.pop_front();
            }
            self.worst = self.worst.max(ms);
            self.last = now;
        }
        self.frames += 1;
        let elapsed = now - self.since;
        if elapsed < EVERY && !(line && elapsed * 2 >= EVERY) {
            return;
        }
        let Some(host) = super::host() else { return };
        self.sample(host, now, elapsed);
    }

    fn log_present(&mut self) {
        let now = Instant::now();
        let frame = crate::frame::current();
        if input::performance_mark() {
            tracing::info!(target: "victory_gpu::perf", frame, "PLAYER_MARK");
        }
        let counters = Counters::now();
        if let Some((before, previous)) = self.previous_present.replace((now, counters))
            && now.duration_since(before) >= Duration::from_millis(150)
        {
            let delta = counters.since(previous, 1.0);
            tracing::info!(
                target: "victory_gpu::perf",
                frame,
                interval_ms = now.duration_since(before).as_secs_f64() * 1e3,
                submit_work_ms = delta[0] / 1e3,
                gpu_idle_ms = delta[1] / 1e3,
                dropped_draws = delta[4] as u64,
                "SLOW_PRESENT"
            );
        }
    }

    /// Takes the numbers: `elapsed` since the last time, over `self.frames`.
    fn sample(&mut self, host: &Host, now: Instant, elapsed: Duration) {
        self.cpu.sample();
        let frames = f64::from(self.frames.max(1));
        let counters = Counters::now();
        let c = counters.since(self.before, frames);
        self.before = counters;
        let ms = elapsed.as_secs_f64() * 1e3 / frames;
        let idle = (c[1] / 1e3).min(ms);
        let card_ms = (ms - idle).max(0.0);
        let t = self.seconds(now);
        let p90 = quantile(&self.history, t - ui::GRAPH_SECONDS, 0.9).unwrap_or(ms);
        let p99 = quantile(&self.history, t - ui::GRAPH_SECONDS, 0.99).unwrap_or(ms);

        let [local, shared] = host.sample_video_memory();
        let all_tex = crate::resource::HOST_TEXTURES[1].load(Ordering::Relaxed);
        let filled_tex = crate::resource::KINDS[1].load(Ordering::Relaxed);
        let rt_bytes = all_tex.saturating_sub(filled_tex);
        let pool_bytes = crate::pool::memory()[0] << 20;
        let tex_bytes = filled_tex.max(pool_bytes) + crate::tiles::given_total();
        let [buf_bytes, bvh_bytes] = crate::shadow::vram_breakdown();
        let known = rt_bytes + tex_bytes + buf_bytes + bvh_bytes;
        let (ram_used, ram_total, commit_used, commit_total) = system_memory();
        let (gpu_name, dedicated) = gpu_info(host);
        let (counts, paths) = crate::pipeline::library_counts();
        let made = [counts[0], counts[1], counts[2]];
        let (interval, title_interval) = crate::frame::intervals();
        let load = |a: &std::sync::atomic::AtomicU64| a.load(Ordering::Relaxed);

        let s = &mut self.stats;
        s.fps = 1e3 / ms.max(0.001);
        s.frame_ms = ms;
        s.p90_ms = p90;
        s.low1_fps = 1e3 / p99.max(0.001);
        s.max_ms = self.worst;
        s.card_ms = card_ms;
        s.card_busy = (card_ms / ms.max(0.001) * 100.0).clamp(0.0, 100.0);
        s.submit_ms = c[0] / 1e3;
        s.copies_ms = c[2] / 1e3;
        s.textures_ms = c[3] / 1e3;
        s.dropped = c[4].round() as u64;
        s.draws = c[5].round() as u64;
        s.record_ms = cfg!(feature = "diagnostics").then_some(c[6] / 1e6);
        s.size = self.last_size;
        s.gpu_name = gpu_name;
        s.cpu_name = cpu_name().to_owned();
        s.cpu_pct = self.cpu.total_pct;
        s.cores_pct.clone_from(&self.cpu.cores_pct);
        s.vram_local = local.map(|v| (v.CurrentUsage, v.Budget));
        s.vram_reserved = local.map(|v| v.CurrentReservation);
        s.vram_dedicated = dedicated;
        s.vram_shared = shared.map(|v| v.CurrentUsage);
        s.vram_parts = [rt_bytes, tex_bytes, buf_bytes, bvh_bytes];
        s.vram_other = local.map(|v| v.CurrentUsage.saturating_sub(known));
        s.vram_others = local.and_then(|v| {
            let sample = crate::others::last()?;
            let total = sample.all.saturating_sub(v.CurrentUsage);
            let top: Vec<(String, u64)> = sample.largest.into_iter().filter(|&(_, b)| b >= (16 << 20)).take(3).collect();
            Some((total, top))
        });
        s.commit = process_private_bytes();
        (s.ram_used, s.ram_total, s.commit_used, s.commit_total) = (ram_used, ram_total, commit_used, commit_total);
        s.texture_queue = crate::draw::HEAP_TEXTURES_QUEUE.each_ref().map(load);
        s.texture_uploads = (load(&crate::draw::HEAP_TEXTURES), load(&crate::draw::HEAP_TEXTURE_BYTES));
        s.pipelines_making = crate::pipeline::making();
        s.pipelines = made;
        s.pipeline_paths = paths;
        s.shader_cache = crate::shader_cache::counts();
        s.interval_ms = interval.map(|d| d.as_secs_f64() * 1e3);
        s.title_interval_ms = title_interval.map(|d| d.as_secs_f64() * 1e3);
        s.history.clone_from(&self.history);
        s.now = t;
        let (draws, making) = (s.draws, s.pipelines_making);
        if let Some(startup) = self.startup.as_mut() {
            startup.update(now, draws, counts, paths, making);
        }
        self.fresh = true;
        (self.since, self.frames, self.worst) = (now, 0, 0.0);
    }

    /// The window's messages since the last frame as egui's events, for a
    /// screen `points` large.
    fn events(points: egui::Vec2) -> (Vec<egui::Event>, egui::Modifiers) {
        use input::Raw;
        let mut modifiers = egui::Modifiers::default();
        let mut events = Vec::new();
        for (raw, mods) in input::take() {
            modifiers = egui::Modifiers {
                alt: mods.alt,
                ctrl: mods.ctrl,
                shift: mods.shift,
                mac_cmd: false,
                command: mods.ctrl,
            };
            let at = |[x, y]: [f32; 2]| egui::pos2(x * points.x, y * points.y);
            events.push(match raw {
                Raw::Moved(p) => egui::Event::PointerMoved(at(p)),
                Raw::Button { at: p, button, pressed } => egui::Event::PointerButton {
                    pos: at(p),
                    button: match button {
                        0 => egui::PointerButton::Primary,
                        1 => egui::PointerButton::Secondary,
                        _ => egui::PointerButton::Middle,
                    },
                    pressed,
                    modifiers,
                },
                Raw::Wheel([x, y]) => egui::Event::MouseWheel {
                    unit: egui::MouseWheelUnit::Line,
                    delta: egui::vec2(x, y),
                    modifiers,
                },
                Raw::Key { vk, pressed, repeat } => {
                    let Some(key) = input::key(vk) else { continue };
                    egui::Event::Key { key, physical_key: None, pressed, repeat, modifiers }
                }
                Raw::Text(text) => egui::Event::Text(text),
                Raw::Gone => egui::Event::PointerGone,
            });
        }
        (events, modifiers)
    }

    /// Runs egui for this frame (with the menu open, every frame; the HUD
    /// alone, when its numbers changed) and records its texture changes.
    #[allow(clippy::too_many_arguments)]
    fn run(
        &mut self,
        host: &Host,
        list: &HostList,
        size: (u32, u32),
        pixels_per_point: f32,
        menu: bool,
        picker: bool,
        hud: bool,
        startup: Option<Startup>,
    ) {
        let ctx = self.ctx.get_or_insert_with(|| {
            let ctx = egui::Context::default();
            ui::apply_style(&ctx);
            ctx
        });
        let interactive = menu || picker;
        let points = egui::vec2(size.0 as f32 / pixels_per_point, size.1 as f32 / pixels_per_point);
        let (events, modifiers) =
            if interactive { Self::events(points) } else { (Vec::new(), egui::Modifiers::default()) };
        let mut raw = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, points)),
            time: Some(self.began.elapsed().as_secs_f64()),
            modifiers,
            events,
            focused: true,
            max_texture_side: Some(8192),
            ..Default::default()
        };
        raw.viewports.entry(egui::ViewportId::ROOT).or_default().native_pixels_per_point = Some(pixels_per_point);
        let stats = &self.stats;
        let state = &mut self.menu;
        let actions = &mut self.actions;
        let mark = self.mark.as_deref();
        let ambient_on = crate::ambient::on();
        let mut closed = false;
        let output = ctx.run(raw, |ctx| {
            // (Switched off in the menu: gone at once.)
            if let Some(startup) = &startup
                && crate::live::STARTUP_CARD.get()
            {
                ui::startup_card(ctx, startup);
            }
            if hud {
                ui::hud(ctx, stats);
            }
            if let Some(text) = mark {
                ui::rec_mark(ctx, text);
            }
            if menu && !picker && !ui::menu(ctx, stats, state, ambient_on, actions) {
                closed = true;
            }
            if picker {
                overlay::picker::draw(ctx);
            }
        });
        if closed {
            overlay::set_menu(false);
        }
        ui::set_wants_keyboard(interactive && ctx.wants_keyboard_input());
        input::set_cursor(match output.platform_output.cursor_icon {
            egui::CursorIcon::Text => input::Cursor::Text,
            egui::CursorIcon::PointingHand => input::Cursor::Hand,
            egui::CursorIcon::ResizeHorizontal | egui::CursorIcon::ResizeColumn => input::Cursor::SizeWe,
            egui::CursorIcon::ResizeVertical | egui::CursorIcon::ResizeRow => input::Cursor::SizeNs,
            egui::CursorIcon::Grab | egui::CursorIcon::Grabbing | egui::CursorIcon::Move => input::Cursor::SizeAll,
            _ => input::Cursor::Arrow,
        });
        self.primitives = ctx.tessellate(output.shapes, output.pixels_per_point);
        if let Some(painter) = self.painter.as_mut() {
            painter.set_textures(host, list, &output.textures_delta);
            painter.free_textures(list, &output.textures_delta);
        }
        self.fresh = false;
    }

    /// Records the overlay onto `back`, a buffer of the swap chain of that
    /// size and format in the state to be copied into (and left in it), in
    /// `list`, presenter slot `slot`'s.
    pub(super) fn draw(
        &mut self,
        host: &Host,
        slot: usize,
        list: &HostList,
        back: &ID3D12Resource,
        size: (u32, u32),
        format: DXGI_FORMAT,
    ) {
        self.draw_onto(host, slot, list, back, size, format, D3D12_RESOURCE_STATE_COPY_DEST, false);
    }

    /// Records the overlay onto `target` (of that size and format, in state
    /// `held`, and left in it), cleared to transparent first if `clear` (a
    /// texture of its own: FSR frame generation lays it over each presented
    /// frame). Whether anything was drawn.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn draw_onto(
        &mut self,
        host: &Host,
        slot: usize,
        list: &HostList,
        target: &ID3D12Resource,
        (width, height): (u32, u32),
        format: DXGI_FORMAT,
        held: D3D12_RESOURCE_STATES,
        clear: bool,
    ) -> bool {
        let back = target;
        self.last_size = (width, height);
        let (menu, picker, hud) = (overlay::menu_open(), overlay::picker::is_open(), overlay::hud_shown());
        if !self.showing() {
            return false;
        }
        let startup = self.startup.is_some();
        if self.failed {
            return false;
        }
        // Not the title's: the frame recorder leaves it out.
        #[cfg(feature = "diagnostics")]
        let _ours = crate::replay::record::unrecorded();
        if self.painter.is_none() {
            match Painter::new(&host.device) {
                Ok(painter) => self.painter = Some(painter),
                Err(e) => {
                    tracing::warn!(error = %e, "overlay: no painter; the HUD and menu are not shown");
                    self.failed = true;
                    return false;
                }
            }
        }
        let pixels_per_point = overlay::pixels_per_point(height, crate::live::OVERLAY_SCALE.get());
        let drawn_for = (pixels_per_point, (width, height), menu, picker, startup);
        // The startup card's bar moves: egui runs for it 15 times a second.
        let animate = self
            .startup
            .as_ref()
            .is_some_and(|s| s.last_run.is_none_or(|t| t.elapsed() >= Duration::from_millis(66)));
        let mark = rec_mark();
        let marked = self.mark != mark;
        if menu || picker || animate || self.fresh || self.primitives.is_empty() || self.drawn_for != drawn_for || marked {
            self.mark = mark;
            let card = self.startup.as_mut().map(|s| {
                s.last_run = Some(Instant::now());
                s.now()
            });
            self.run(host, list, (width, height), pixels_per_point, menu, picker, hud, card);
            self.drawn_for = drawn_for;
        }
        for action in std::mem::take(&mut self.actions) {
            self.act(host, action);
        }
        let Some(painter) = self.painter.as_mut() else { return false };
        let l = &list.list;
        // SAFETY: an open list; the target is in `held` and goes back to it.
        unsafe {
            l.ResourceBarrier(&[transition(back, held, D3D12_RESOURCE_STATE_RENDER_TARGET)]);
            if clear {
                l.ClearRenderTargetView(host.rtv(Some(back), None), &[0.0; 4], None);
            }
        }
        if let Err(e) =
            painter.paint(host, slot, list, back, format, (width, height), pixels_per_point, &self.primitives)
        {
            tracing::warn!(error = %e, "overlay: not drawn; the HUD and menu are off for this run");
            self.failed = true;
        }
        // SAFETY: as above.
        unsafe {
            l.ResourceBarrier(&[transition(back, D3D12_RESOURCE_STATE_RENDER_TARGET, held)]);
        }
        !self.failed
    }

    /// Does what the menu asked for.
    fn act(&self, host: &Host, action: Action) {
        match action {
            Action::Quit => close_title_window(),
            Action::Restart => {
                victory_core::restart::request();
                close_title_window();
            }
            Action::DumpCounters => {
                let s = &self.stats;
                let t = s.translators.unwrap_or_default();
                tracing::info!(
                    "menu: counters now: {:.1} fps, {:.1} ms a frame (p90 {:.1}, worst {:.0}); card busy {:.0}% ({:.1} ms), submit thread {:.1} ms, \
                     copies {:.1} ms, textures {:.1} ms; translators {:.0} calls in {:.1} ms, {:.1} lists late by {:.1} ms (latest {:.1}); \
                     video memory {:?} (used, budget), our commit {:.1} GiB, RAM {:.1}/{:.1} GiB; texture queue {:?}; pipelines being made {}, \
                     made/loaded/early {:?}, shader cache hits/misses {:?}",
                    s.fps,
                    s.frame_ms,
                    s.p90_ms,
                    s.max_ms,
                    s.card_busy,
                    s.card_ms,
                    s.submit_ms,
                    s.copies_ms,
                    s.textures_ms,
                    t.calls,
                    t.ms,
                    t.late_lists,
                    t.late_ms,
                    t.latest_ms,
                    s.vram_local,
                    ui::gib(s.commit),
                    ui::gib(s.ram_used),
                    ui::gib(s.ram_total),
                    s.texture_queue,
                    s.pipelines_making,
                    s.pipelines,
                    s.shader_cache,
                );
            }
            Action::LogVideoMemory => host.log_video_memory("asked from the overlay's menu"),
            Action::SavePipelines => {
                tracing::info!("menu: saving the pipeline library");
                crate::pipeline::save_pipeline_cache();
            }
            Action::Record => {
                let Some(folder) = std::env::var_os("VICTORY_RECORD").filter(|v| !v.is_empty()) else {
                    return;
                };
                let go = std::path::Path::new(&folder).join("go");
                let written = std::fs::create_dir_all(&folder).and_then(|()| std::fs::write(&go, b""));
                match written {
                    Ok(()) => tracing::info!(file = %go.display(), "menu: the frame recorder's trigger written"),
                    Err(e) => tracing::warn!(error = %e, file = %go.display(), "menu: the frame recorder's trigger not written"),
                }
            }
        }
    }
}

/// How busy a core was between two reads of its (idle, kernel + user)
/// counters, in percent. A core's counters can step back between two
/// reads (seen on a Ryzen 7 7700): that reads as idle rather than making
/// `clamp(0, negative)` panic on the submitting thread.
fn busy_pct((pi, pt): (i64, i64), (ni, nt): (i64, i64)) -> f32 {
    let span = nt - pt;
    if span <= 0 {
        return 0.0;
    }
    let di = (ni - pi).clamp(0, span) as f32;
    ((1.0 - di / span as f32) * 100.0).clamp(0.0, 100.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counters_that_went_back_to_nothing_count_from_there() {
        let (mut a, mut b) = (Counters::default(), Counters::default());
        (a.0[0], b.0[0]) = (10, 30);
        (a.0[1], b.0[1]) = (50, 20);
        let c = b.since(a, 10.0);
        assert_eq!((c[0], c[1]), (2.0, 2.0));
    }

    #[test]
    fn quantiles_of_the_recent_frames() {
        let history: VecDeque<(f32, f32)> = (0..100).map(|i| (i as f32, i as f32 + 1.0)).collect();
        assert_eq!(quantile(&history, 0.0, 0.9), Some(91.0));
        assert_eq!(quantile(&history, 90.0, 0.0), Some(91.0));
        assert_eq!(quantile(&history, 200.0, 0.5), None);
    }

    #[test]
    fn busy_is_the_share_of_time_not_idle() {
        assert_eq!(busy_pct((0, 0), (25, 100)), 75.0);
        assert_eq!(busy_pct((0, 0), (100, 100)), 0.0);
    }

    #[test]
    fn counters_that_step_back_do_not_panic() {
        assert_eq!(busy_pct((10, 156_250), (10, 0)), 0.0);
        assert_eq!(busy_pct((500, 1_000), (400, 900)), 0.0);
        assert_eq!(busy_pct((500, 1_000), (400, 1_100)), 100.0);
    }
}
