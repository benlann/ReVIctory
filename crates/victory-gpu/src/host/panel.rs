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
use crate::overlay::ui::{self, Action, MenuState, Stats, Translators};
use crate::overlay::{self as overlay, input};

/// How often the numbers are taken.
const EVERY: Duration = Duration::from_millis(250);

/// Asks the title to shut down as its own window's close menu does: a
/// `WM_SYSCOMMAND` with `SC_CLOSE` on our window, which `lifecycle` turns
/// into the title's own shutdown — its saves and the pipeline cache — and
/// ends the process with the run's exit code (the launcher starts the game
/// again when that is [`victory_core::restart::AGAIN`]).
fn close_title_window() {
    use windows_sys::Win32::UI::WindowsAndMessaging::{PostMessageW, SC_CLOSE, WM_SYSCOMMAND};
    let window = crate::overlay::input::window();
    if window.is_null() {
        return;
    }
    // SAFETY: a message posted to our own window; no memory is passed.
    unsafe { PostMessageW(window, WM_SYSCOMMAND, SC_CLOSE as usize, 0) };
}

/// Private committed bytes of the current process.
/// This process's `(working_set_bytes, private_commit_bytes)`.
fn process_memory() -> (u64, u64) {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS { cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32, ..Default::default() };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    (c.WorkingSetSize as u64, c.PagefileUsage as u64)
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

/// System RAM: `(total_phys, avail_phys, used_commit, total_commit)` in bytes.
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
        m.ullTotalPhys,
        m.ullAvailPhys,
        m.ullTotalPageFile.saturating_sub(m.ullAvailPageFile),
        m.ullTotalPageFile,
    )
}

/// Per-logical-CPU utilization tracker via `NtQuerySystemInformation(8)`.
#[derive(Default)]
struct CpuMeter {
    prev: Vec<(i64, i64)>,
    /// The game process's busy time (kernel + user, 100 ns).
    prev_proc: Option<i64>,
    total_pct: f32,
    /// The game process's share of the processor (percent).
    proc_pct: f32,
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
        let mut total_span = 0i64;
        if self.prev.len() == count {
            self.cores_pct.clear();
            let mut sum = 0.0f32;
            for (&before, &after) in self.prev.iter().zip(&now) {
                let busy = busy_pct(before, after);
                self.cores_pct.push(busy);
                sum += busy;
                total_span = total_span.saturating_add((after.1 - before.1).max(0));
            }
            self.total_pct = sum / count as f32;
        }
        self.prev = now;
        // The game's own share of total processor capacity across all logical
        // CPUs (`GetProcessTimes` kernel + user 100 ns ticks over `total_span`).
        use windows_sys::Win32::Foundation::FILETIME;
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};
        // SAFETY: four plain FILETIMEs, filled by the call.
        let mut times: [FILETIME; 4] = unsafe { std::mem::zeroed() };
        // SAFETY: our own process and sized outputs.
        let got = unsafe { GetProcessTimes(GetCurrentProcess(), &mut times[0], &mut times[1], &mut times[2], &mut times[3]) };
        if got != 0 {
            let ticks = |t: FILETIME| (i64::from(t.dwHighDateTime) << 32) | i64::from(t.dwLowDateTime);
            let busy = ticks(times[2]) + ticks(times[3]);
            if let Some(before_busy) = self.prev_proc
                && total_span > 0
            {
                let delta = (busy - before_busy).clamp(0, total_span);
                self.proc_pct = (delta as f32 * 100.0 / total_span as f32).clamp(0.0, 100.0);
            }
            self.prev_proc = Some(busy);
        }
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

/// Tracks a background pipeline compilation burst for the top-center progress
/// banner so it starts cleanly at `0 / N`, glides smoothly to `100%`, and fades
/// out once compilation finishes.
struct CompileBannerState {
    active: bool,
    batch_start_done: u64,
    last_total: u64,
    display_frac: f32,
    finished_at: Option<Instant>,
    last_sample: Instant,
    snapshot: Option<ui::PipelineBanner>,
}

impl CompileBannerState {
    fn new(now: Instant) -> Self {
        Self {
            active: false,
            batch_start_done: 0,
            last_total: 0,
            display_frac: 0.0,
            finished_at: None,
            last_sample: now,
            snapshot: None,
        }
    }

    fn update(&mut self, now: Instant, began: Instant, enabled: bool) -> Option<ui::PipelineBanner> {
        let dt = now.saturating_duration_since(self.last_sample).as_secs_f32().clamp(0.0, 0.25);
        self.last_sample = now;
        if !enabled {
            self.active = false;
            self.finished_at = None;
            self.snapshot = None;
            return None;
        }
        let (waiting, _total_queued, total_done) = crate::pipeline::compile_progress();
        if waiting > 0 {
            if !self.active {
                self.active = true;
                self.batch_start_done = total_done;
                self.display_frac = 0.0;
            }
            self.finished_at = None;
            let done = total_done.saturating_sub(self.batch_start_done);
            let total = (done + waiting).max(1);
            self.last_total = total;
            let target = (done as f32 / total as f32).clamp(0.0, 1.0);
            let blend = 1.0 - (-dt * 12.0).exp();
            self.display_frac += (target - self.display_frac) * blend;
            let banner = ui::PipelineBanner {
                done,
                total,
                remaining: waiting,
                frac: self.display_frac.clamp(0.0, 1.0),
                alpha: 1.0,
                anim_t: now.saturating_duration_since(began).as_secs_f32(),
            };
            self.snapshot = Some(banner);
            return self.snapshot;
        }
        if !self.active {
            self.snapshot = None;
            return None;
        }
        let finished_at = *self.finished_at.get_or_insert(now);
        let since_done = now.saturating_duration_since(finished_at).as_secs_f32();
        // Hold at 100% ("PIPELINES READY") for 0.45s, then fade out over 0.45s.
        const HOLD_SECS: f32 = 0.45;
        const FADE_SECS: f32 = 0.45;
        if since_done >= HOLD_SECS + FADE_SECS {
            self.active = false;
            self.finished_at = None;
            self.display_frac = 0.0;
            self.snapshot = None;
            return None;
        }
        let alpha = if since_done <= HOLD_SECS {
            1.0
        } else {
            (1.0 - (since_done - HOLD_SECS) / FADE_SECS).clamp(0.0, 1.0)
        };
        let total = total_done.saturating_sub(self.batch_start_done).max(self.last_total).max(1);
        self.display_frac = 1.0;
        let banner = ui::PipelineBanner {
            done: total,
            total,
            remaining: 0,
            frac: 1.0,
            alpha,
            anim_t: now.saturating_duration_since(began).as_secs_f32(),
        };
        self.snapshot = Some(banner);
        self.snapshot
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
    drawn_for: (f32, (u32, u32), bool, bool, bool, bool, bool),
    speedo_seq: u64,
    speedo_metric: bool,
    menu: MenuState,
    actions: Vec<Action>,
    /// Frame generation's rates, from the presenter (`crate::framegen`).
    generation: Option<ui::Generation>,
    /// The frame recording's mark drawn (`crate::flashrec`).
    mark: Option<String>,
    /// Live top-center pipeline compilation progress banner state.
    compile_banner: CompileBannerState,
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

    /// Whether anything of the overlay is to be drawn this frame (nothing
    /// shown, the last meshes go).
    pub(super) fn showing(&mut self) -> bool {
        let banner_on = self
            .compile_banner
            .update(Instant::now(), self.began, overlay::pipeline_banner_enabled())
            .is_some();
        let shown = overlay::menu_open()
            || overlay::picker::is_open()
            || overlay::hud_shown()
            || overlay::speedo_shown()
            || banner_on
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
            drawn_for: (0.0, (0, 0), false, false, false, false, false),
            speedo_seq: 0,
            speedo_metric: false,
            menu: MenuState::default(),
            actions: Vec::new(),
            generation: None,
            mark: None,
            compile_banner: CompileBannerState::new(now),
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
        if !overlay::hud_shown() && !overlay::menu_open() && rec_mark().is_none() {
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
        let (ram_used, commit) = process_memory();
        let (ram_total, ram_free, commit_used, commit_total) = system_memory();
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
        s.cpu_game_pct = self.cpu.proc_pct;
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
        s.commit = commit;
        (s.ram_used, s.ram_total, s.ram_free, s.commit_used, s.commit_total) =
            (ram_used, ram_total, ram_free, commit_used, commit_total);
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
        speedo: bool,
        speedo_metric: bool,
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
        let banner = self.compile_banner.snapshot;
        let ambient_on = crate::ambient::on();
        let mut closed = false;
        let output = ctx.run(raw, |ctx| {
            if hud {
                ui::hud(ctx, stats);
            }
            if let Some(ref b) = banner {
                ui::pipeline_compile_banner(ctx, b, hud);
            }
            ui::local_radio_toast(ctx, hud);
            if speedo {
                let telemetry = overlay::feed::vehicle_telemetry();
                if telemetry.in_vehicle {
                    ui::vehicle_speedo(ctx, &telemetry, speedo_metric);
                }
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
            egui::CursorIcon::ResizeNwSe => input::Cursor::SizeNwSe,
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
        let (menu, picker, hud, speedo) = (
            overlay::menu_open(),
            overlay::picker::is_open(),
            overlay::hud_shown(),
            overlay::speedo_shown(),
        );
        if !self.showing() {
            return false;
        }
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
        let banner_visible = self.compile_banner.snapshot.is_some();
        let drawn_for = (pixels_per_point, (width, height), menu, picker, hud, speedo, banner_visible);
        let speedo_seq = if speedo { overlay::feed::vehicle_telemetry_seq() } else { 0 };
        let speedo_metric = overlay::speedo_metric();
        let speedo_dirty = speedo && (speedo_seq != self.speedo_seq || speedo_metric != self.speedo_metric);
        let mark = rec_mark();
        let marked = self.mark != mark;
        if menu
            || picker
            || self.fresh
            || speedo_dirty
            || banner_visible
            || self.primitives.is_empty()
            || self.drawn_for != drawn_for
            || marked
        {
            self.mark = mark;
            self.speedo_seq = speedo_seq;
            self.speedo_metric = speedo_metric;
            self.run(host, list, (width, height), pixels_per_point, menu, picker, hud, speedo, speedo_metric);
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
                     video memory {:?} (used, budget), our commit {:.1} GiB, game RAM {:.1}/{:.1} GiB; texture queue {:?}; pipelines being made {}, \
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
