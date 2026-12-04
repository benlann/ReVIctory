//! The launcher: what `victory.exe` shows when it is started without
//! arguments (from Explorer, next to the game). It chooses what a run gets
//! ([`choices`]), translates shaders and warms pipelines, and starts the game;
//! each of these is this same executable with the arguments
//! `scripts/play.ps1` gives it.

mod agility;
mod choices;
mod pagefile;
mod profile_dialog;
mod window;

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write as _};
use std::os::windows::io::AsRawHandle;
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::ptr::null;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use anyhow::{Context, Result};
use choices::Choices;
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, HWND};
use windows_sys::Win32::System::JobObjects::{
    AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation, SetInformationJobObject,
    TerminateJobObject,
};
#[cfg(test)]
use windows_sys::Win32::System::Threading::{
    CREATE_NEW_CONSOLE, CREATE_UNICODE_ENVIRONMENT, CreateProcessW, GetExitCodeProcess, INFINITE,
    PROCESS_INFORMATION, STARTUPINFOW, WaitForSingleObject,
};

const TITLE: &str = "game_scarlett_master.exe";
const CREATE_NO_WINDOW: u32 = 0x0800_0000;
const CANCELLED_CODE: u32 = 0xC000_013A;
static BUSY: AtomicBool = AtomicBool::new(false);
static CANCELLED: AtomicBool = AtomicBool::new(false);
static PROBE_SEQ: AtomicU64 = AtomicU64::new(0);
static ACTIVE_JOB: Mutex<Option<usize>> = Mutex::new(None);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct CacheCounts {
    shaders_fresh: bool,
    shaders_any: bool,
    shaders_count: usize,
    used_total: usize,
    used_missing: usize,
    known_total: usize,
    known_missing: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CacheHealth {
    Checking,
    Cold,
    NeedsWork(CacheCounts),
    Warm(CacheCounts),
}

impl CacheHealth {
    fn from_counts(c: CacheCounts) -> Self {
        if !c.shaders_any && c.used_total == 0 && c.known_total == 0 {
            Self::Cold
        } else if !c.shaders_fresh || c.used_missing > 0 {
            Self::NeedsWork(c)
        } else {
            Self::Warm(c)
        }
    }

    fn needs_shaders(self) -> bool {
        match self {
            Self::Cold => true,
            Self::NeedsWork(c) => !c.shaders_fresh,
            Self::Checking | Self::Warm(_) => false,
        }
    }

    fn needs_warm(self) -> bool {
        match self {
            Self::NeedsWork(c) => c.used_missing > 0,
            Self::Checking | Self::Cold | Self::Warm(_) => false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Progress {
    step: usize,
    steps: usize,
    title: String,
    done: usize,
    total: usize,
    detail: String,
}

fn fmt_num(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, ch) in s.chars().enumerate() {
        let left = s.len() - i;
        if i > 0 && left.is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

fn fmt_elapsed(secs: u64) -> String {
    if secs >= 60 {
        format!("{}m {:02}s", secs / 60, secs % 60)
    } else {
        format!("{secs}s")
    }
}

fn parse_cache_status(line: &str) -> Option<CacheHealth> {
    let rest = line.strip_prefix("CACHE_STATUS ")?;
    let mut c = CacheCounts::default();
    for pair in rest.split_whitespace() {
        let Some((k, v)) = pair.split_once('=') else { continue };
        match k {
            "shaders_fresh" => c.shaders_fresh = v == "1",
            "shaders_any" => c.shaders_any = v == "1",
            "shaders_count" => c.shaders_count = v.parse().unwrap_or(0),
            "used_total" => c.used_total = v.parse().unwrap_or(0),
            "used_missing" => c.used_missing = v.parse().unwrap_or(0),
            "known_total" => c.known_total = v.parse().unwrap_or(0),
            "known_missing" => c.known_missing = v.parse().unwrap_or(0),
            _ => {}
        }
    }
    Some(CacheHealth::from_counts(c))
}

fn parse_progress(line: &str, job: Job, step: usize, steps: usize) -> Option<Progress> {
    let parts: Vec<&str> = line.strip_prefix("PROGRESS ")?.split_whitespace().collect();
    match parts.as_slice() {
        ["shaders", files_done, files_total, shaders_done, elapsed] => {
            let files_done: usize = files_done.parse().ok()?;
            let files_total: usize = files_total.parse().ok()?;
            let shaders_done: usize = shaders_done.parse().ok()?;
            let elapsed: u64 = elapsed.parse().ok()?;
            let detail = if files_total == 0 {
                "Scanning game files...".to_owned()
            } else {
                format!(
                    "{} shaders cached  \u{00b7}  {} / {} files  \u{00b7}  {}",
                    fmt_num(shaders_done),
                    fmt_num(files_done),
                    fmt_num(files_total),
                    fmt_elapsed(elapsed)
                )
            };
            Some(Progress {
                step,
                steps,
                title: job.name().to_owned(),
                done: files_done,
                total: files_total,
                detail,
            })
        }
        ["warm", done, total, cached, compiled, elapsed] => {
            let done: usize = done.parse().ok()?;
            let total: usize = total.parse().ok()?;
            let cached: usize = cached.parse().ok()?;
            let compiled: usize = compiled.parse().ok()?;
            let elapsed: u64 = elapsed.parse().ok()?;
            let detail = if total == 0 {
                "All pipelines already up to date".to_owned()
            } else {
                format!(
                    "{} / {}  \u{00b7}  {} cached, {} compiled  \u{00b7}  {}",
                    fmt_num(done),
                    fmt_num(total),
                    fmt_num(cached),
                    fmt_num(compiled),
                    fmt_elapsed(elapsed)
                )
            };
            Some(Progress {
                step,
                steps,
                title: job.name().to_owned(),
                done,
                total,
                detail,
            })
        }
        _ => None,
    }
}

/// Terminates the active headless build/warm job tree (if any).
fn cancel() {
    CANCELLED.store(true, Ordering::Release);
    if let Ok(guard) = ACTIVE_JOB.lock()
        && let Some(raw) = *guard
    {
        // SAFETY: valid Job Object handle owned while the child runs.
        unsafe { TerminateJobObject(raw as HANDLE, CANCELLED_CODE) };
    }
}

/// Checks shader & pipeline cache freshness asynchronously for `c`'s settings.
fn probe_cache(window: HWND, c: Choices) {
    let seq = PROBE_SEQ.fetch_add(1, Ordering::AcqRel) + 1;
    let target = window as usize;
    std::thread::spawn(move || {
        let health = probe_cache_sync(&c).unwrap_or(CacheHealth::Cold);
        if PROBE_SEQ.load(Ordering::Acquire) == seq {
            window::cache_updated(target as HWND, health);
        }
    });
}

fn probe_cache_sync(c: &Choices) -> Result<CacheHealth> {
    let here = here();
    let dir = Path::new(&c.exe).parent().filter(|p| p.is_dir()).unwrap_or(&here);
    let home = home()?;
    let env = job_env(Job::Warm, c, dir, &home, &here, 0)?;
    let exe = std::env::current_exe()?;
    let mut cmd = Command::new(&exe);
    cmd.args(["warm", "--check"]);
    cmd.env_clear();
    for (k, v) in env.values() {
        cmd.env(k, v);
    }
    if !here.as_os_str().is_empty() {
        cmd.current_dir(&here);
    }
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .creation_flags(CREATE_NO_WINDOW);
    let output = cmd.output()?;
    let text = String::from_utf8_lossy(&output.stdout);
    text.lines()
        .find_map(parse_cache_status)
        .context("no CACHE_STATUS line")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Job {
    Shaders,
    Warm,
    WarmAll,
    Play,
}

impl Job {
    fn name(self) -> &'static str {
        match self {
            Job::Shaders => "Translating shaders",
            Job::Warm => "Warming the pipelines you have used",
            Job::WarmAll => "Warming every known pipeline",
            Job::Play => "The game",
        }
    }

    fn arguments(self) -> &'static [&'static str] {
        match self {
            Job::Shaders => &["shaders"],
            Job::Warm => &["warm", "--used"],
            Job::WarmAll => &["warm"],
            Job::Play => &["run"],
        }
    }
}

fn wide(text: &str) -> Vec<u16> {
    text.encode_utf16().chain([0]).collect()
}

/// The folder settings and logs are kept in.
fn home() -> Result<PathBuf> {
    let local = std::env::var_os("LOCALAPPDATA").context("no LOCALAPPDATA")?;
    Ok(PathBuf::from(local).join("revictory"))
}

/// The folder this executable is in.
fn here() -> PathBuf {
    std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf)).unwrap_or_default()
}

fn read(name: &str) -> String {
    home().ok().and_then(|h| std::fs::read_to_string(h.join(name)).ok()).unwrap_or_default()
}

// AMD's FidelityFX DLLs (MIT licence, `bin/fidelityfx-2.4.0`) and NVIDIA's
// Streamline / DLSS DLLs (`bin/streamline`), zlib-compressed at build time in
// `build.rs` so the standalone executable stays compact while working out of
// the box on both AMD and NVIDIA GPUs.
include!(concat!(env!("OUT_DIR"), "/bundled_dlls.rs"));

fn decompress_bundled(file: &BundledFile) -> Result<Vec<u8>> {
    let mut state = zlib_rs::Inflate::new(true, 15);
    let mut out = vec![0u8; file.raw_len];
    let mut in_pos = 0usize;
    let mut out_pos = 0usize;
    loop {
        let status = state
            .decompress(
                &file.compressed[in_pos..],
                &mut out[out_pos..],
                zlib_rs::InflateFlush::NoFlush,
            )
            .map_err(|rc| anyhow::anyhow!("zlib error {rc:?} decompressing {}", file.name))?;
        let next_in = state.total_in() as usize;
        let next_out = state.total_out() as usize;
        match status {
            zlib_rs::Status::StreamEnd => {
                anyhow::ensure!(
                    next_out == file.raw_len,
                    "size mismatch decompressing {}: got {next_out}, expected {}",
                    file.name,
                    file.raw_len
                );
                break;
            }
            zlib_rs::Status::Ok if next_in != in_pos || next_out != out_pos => {
                in_pos = next_in;
                out_pos = next_out;
            }
            other => {
                anyhow::bail!("unexpected zlib status {other:?} decompressing {}", file.name);
            }
        }
    }
    anyhow::ensure!(
        *blake3::hash(&out).as_bytes() == file.hash,
        "checksum mismatch after decompressing {}",
        file.name
    );
    Ok(out)
}

fn extract_bundled(own: &Path, files: &[BundledFile]) -> Result<()> {
    std::fs::create_dir_all(own)?;
    for file in files {
        let path = own.join(file.name);
        let up_to_date = std::fs::metadata(&path)
            .is_ok_and(|m| m.len() == file.raw_len as u64)
            && std::fs::read(&path).is_ok_and(|there| *blake3::hash(&there).as_bytes() == file.hash);
        if up_to_date {
            continue;
        }
        let bytes = decompress_bundled(file)?;
        let fresh = own.join(format!("{}.new", file.name));
        std::fs::write(&fresh, &bytes).with_context(|| format!("writing {}", fresh.display()))?;
        std::fs::rename(&fresh, &path).with_context(|| format!("writing {}", path.display()))?;
    }
    Ok(())
}

/// The folder of AMD's DLLs: one named in the environment, a `fidelityfx`
/// folder next to us, or our own copies, written out where they are not yet.
fn fidelityfx(home: &Path) -> Result<PathBuf> {
    if let Some(named) = std::env::var_os("VICTORY_FIDELITYFX_DIR").filter(|v| !v.is_empty()) {
        return Ok(named.into());
    }
    let beside = here().join("fidelityfx");
    if beside.join(FIDELITYFX[2].name).is_file() {
        return Ok(beside);
    }
    let own = home.join("fidelityfx-2.4.0");
    extract_bundled(&own, &FIDELITYFX)?;
    Ok(own)
}

/// The folder of NVIDIA's Streamline DLLs: one named in the environment,
/// `streamline/` next to `victory.exe`, `bin/streamline` in a repo checkout,
/// or our own copies written to `%LOCALAPPDATA%\revictory\streamline`.
fn streamline(home: &Path) -> Result<PathBuf> {
    if let Some(named) = std::env::var_os("VICTORY_STREAMLINE_DIR").filter(|v| !v.is_empty()) {
        return Ok(named.into());
    }
    let beside = here().join("streamline");
    if beside.join(STREAMLINE[0].name).is_file() {
        return Ok(beside);
    }
    let repo = PathBuf::from("bin").join("streamline");
    if repo.join(STREAMLINE[0].name).is_file() {
        return Ok(std::path::absolute(&repo).unwrap_or(repo));
    }
    let own = home.join("streamline");
    extract_bundled(&own, &STREAMLINE)?;
    Ok(own)
}

/// Whether a `victory.toml` in `dir` names the FidelityFX folder (it is left
/// to it then).
fn toml_names_fidelityfx(dir: &Path) -> bool {
    std::fs::read_to_string(dir.join("victory.toml"))
        .is_ok_and(|text| text.lines().any(|l| l.trim_start().starts_with("fidelityfx_dir")))
}

/// Whether a `victory.toml` in `dir` names the Streamline folder.
fn toml_names_streamline(dir: &Path) -> bool {
    std::fs::read_to_string(dir.join("victory.toml"))
        .is_ok_and(|text| text.lines().any(|l| l.trim_start().starts_with("streamline_dir")))
}

/// Environment for a child job: inherits non-`VICTORY_*` variables plus path
/// variables, then applies the chosen launch settings.
fn job_env(job: Job, c: &Choices, dir: &Path, home: &Path, here: &Path, stamp: u64) -> Result<BTreeMap<String, (String, String)>> {
    const PATHS: [&str; 6] = [
        "VICTORY_CONFIG",
        "VICTORY_CACHE_DIR",
        "VICTORY_DATA_DIR",
        "VICTORY_FIDELITYFX_DIR",
        "VICTORY_STREAMLINE_DIR",
        "VICTORY_D3D12_ADAPTER",
    ];
    let mut env = BTreeMap::new();
    for (k, v) in std::env::vars_os() {
        let name = k.to_string_lossy().into_owned();
        let upper = name.to_uppercase();
        if upper.starts_with("VICTORY_") && !PATHS.contains(&upper.as_str()) {
            continue;
        }
        env.insert(upper, (name, v.to_string_lossy().into_owned()));
    }
    let mut put = |k: &str, v: String| {
        env.insert(k.to_uppercase(), (k.to_owned(), v));
    };
    put("VICTORY_GAME_DIR", dir.to_string_lossy().into_owned());
    for (k, v) in c.settings(cfg!(feature = "diagnostics")) {
        put(&k, v);
    }
    if !toml_names_fidelityfx(here) {
        put("VICTORY_FIDELITYFX_DIR", fidelityfx(home)?.to_string_lossy().into_owned());
    }
    if !toml_names_streamline(here) {
        put("VICTORY_STREAMLINE_DIR", streamline(home)?.to_string_lossy().into_owned());
    }
    // Headless shader translation and pipeline warming never present frames or
    // run DLSS; disabling Streamline/NGX init avoids 3+ seconds of wasted DLL
    // loading per worker and prevents Streamline internal samplers from
    // perturbing NVIDIA's static sampler ordering.
    if job != Job::Play {
        put("VICTORY_DLSS", "0".to_owned());
        put("VICTORY_DLSS_FRAMEGEN", "0".to_owned());
    }
    if c.log && job == Job::Play {
        put("VICTORY_LOG_FILE", home.join("logs").join(format!("play-{stamp}.log")).to_string_lossy().into_owned());
    }
    if job != Job::Play {
        env.remove("VICTORY_SAVE_PROFILE");
        env.remove("VICTORY_OUTPUT");
        env.remove("VICTORY_ULTRAWIDE");
    }
    Ok(env)
}

/// Resolves the title's data folder (`<data_dir>/<TitleId:08X>`) and lists all
/// save profiles (with `"Default"` always first, backed by legacy `saves/`).
pub(super) fn load_save_profiles(exe: &str) -> (Option<PathBuf>, Vec<victory_hle::profiles::ProfileInfo>) {
    let data_dir = victory_core::Config::load()
        .map(|cfg| cfg.data_dir)
        .or_else(|_| home().map(|h| h.join("data")));
    let Ok(data_dir) = data_dir else {
        return (None, Vec::new());
    };
    let game_exe = (!exe.trim().is_empty()).then(|| Path::new(exe.trim()));
    let title_dir = victory_hle::profiles::resolve_title_data_dir(&data_dir, game_exe);
    let profiles = match &title_dir {
        Some(dir) => victory_hle::profiles::list(dir),
        None => vec![victory_hle::profiles::ProfileInfo {
            name: victory_hle::profiles::DEFAULT_NAME.to_owned(),
            gamertag: victory_hle::profiles::DEFAULT_GAMERTAG.to_owned(),
            is_default: true,
            saves_dir: data_dir.join("saves"),
            bytes: 0,
            files: 0,
            modified_secs: None,
        }],
    };
    (title_dir, profiles)
}

/// Quotes one Windows command-line argument per `CommandLineToArgvW` rules.
#[cfg(test)]
fn quote_arg(arg: &str) -> String {
    if !arg.is_empty() && !arg.chars().any(|c| matches!(c, ' ' | '\t' | '\n' | '\x0b' | '"')) {
        return arg.to_owned();
    }
    let mut out = String::with_capacity(arg.len() + 2);
    out.push('"');
    let mut slashes = 0usize;
    for ch in arg.chars() {
        match ch {
            '\\' => slashes += 1,
            '"' => {
                for _ in 0..(slashes * 2 + 1) {
                    out.push('\\');
                }
                out.push('"');
                slashes = 0;
            }
            _ => {
                for _ in 0..slashes {
                    out.push('\\');
                }
                slashes = 0;
                out.push(ch);
            }
        }
    }
    for _ in 0..(slashes * 2) {
        out.push('\\');
    }
    out.push('"');
    out
}

/// Builds a sorted UTF-16 `KEY=VALUE\0...\0\0` block for `CreateProcessW`
/// with `CREATE_UNICODE_ENVIRONMENT`.
#[cfg(test)]
fn env_block(env: &BTreeMap<String, (String, String)>) -> Vec<u16> {
    let mut out = Vec::new();
    for (k, v) in env.values() {
        out.extend(k.encode_utf16());
        out.push(b'=' as u16);
        out.extend(v.encode_utf16());
        out.push(0);
    }
    if out.is_empty() {
        out.push(0);
    }
    out.push(0);
    out
}

/// Spawns `exe` with `args` in a brand-new visible console window without
/// inheriting the parent's (possibly detached or ConPTY) standard handles,
/// which avoids `ERROR_NOT_SUPPORTED (os error 50)` from `CreateProcessW`.
#[cfg(test)]
fn run_in_new_console(
    exe: &Path,
    args: &[&str],
    env: &BTreeMap<String, (String, String)>,
    cwd: &Path,
) -> std::io::Result<u32> {
    let exe_str = exe.to_string_lossy();
    let app = wide(&exe_str);
    let mut cmdline_str = quote_arg(&exe_str);
    for arg in args {
        cmdline_str.push(' ');
        cmdline_str.push_str(&quote_arg(arg));
    }
    let mut cmdline = wide(&cmdline_str);
    let mut env_buf = env_block(env);
    let cwd_buf = (!cwd.as_os_str().is_empty()).then(|| wide(&cwd.to_string_lossy()));
    let cwd_ptr = cwd_buf.as_ref().map_or(null(), |v| v.as_ptr());

    let startup = STARTUPINFOW { cb: size_of::<STARTUPINFOW>() as u32, ..Default::default() };
    let mut info = PROCESS_INFORMATION::default();
    // SAFETY: valid NUL-terminated UTF-16 buffers, `bInheritHandles = 0`, and
    // `dwFlags = 0` so Windows gives the child fresh console stdio handles.
    let ok = unsafe {
        CreateProcessW(
            app.as_ptr(),
            cmdline.as_mut_ptr(),
            null(),
            null(),
            0,
            CREATE_NEW_CONSOLE | CREATE_UNICODE_ENVIRONMENT,
            env_buf.as_mut_ptr().cast(),
            cwd_ptr,
            &startup,
            &mut info,
        )
    };
    if ok == 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: valid process and thread handles returned by `CreateProcessW`.
    unsafe {
        WaitForSingleObject(info.hProcess, INFINITE);
        let mut code = u32::MAX;
        GetExitCodeProcess(info.hProcess, &mut code);
        CloseHandle(info.hThread);
        CloseHandle(info.hProcess);
        Ok(code)
    }
}

/// This executable, to do `Job::Play` with what is chosen.
fn play_command(c: &Choices, game: &Path, env: &BTreeMap<String, (String, String)>, here: &Path) -> Result<Command> {
    let mut cmd = Command::new(std::env::current_exe()?);
    cmd.args(Job::Play.arguments()).arg(game).arg("--execute");
    if c.series_s {
        cmd.args(["--console", "series-s"]);
    }
    cmd.env_clear();
    for (k, v) in env.values() {
        cmd.env(k, v);
    }
    if !here.as_os_str().is_empty() {
        cmd.current_dir(here);
    }
    Ok(cmd)
}

/// Guard that binds a spawned child to a kill-on-close Job Object and exposes
/// it in [`ACTIVE_JOB`] so [`cancel`] kills the entire process tree.
struct JobGuard(HANDLE);

impl JobGuard {
    fn attach(process: HANDLE) -> Option<Self> {
        // SAFETY: standard Win32 Job Object creation and assignment.
        unsafe {
            let h = CreateJobObjectW(null(), null());
            if h.is_null() {
                return None;
            }
            let mut info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let _ = SetInformationJobObject(
                h,
                JobObjectExtendedLimitInformation,
                (&raw const info).cast(),
                size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            );
            let _ = AssignProcessToJobObject(h, process);
            if let Ok(mut slot) = ACTIVE_JOB.lock() {
                *slot = Some(h as usize);
            }
            Some(Self(h))
        }
    }
}

impl Drop for JobGuard {
    fn drop(&mut self) {
        if let Ok(mut slot) = ACTIVE_JOB.lock()
            && *slot == Some(self.0 as usize)
        {
            *slot = None;
        }
        // SAFETY: owned handle returned by `CreateJobObjectW`.
        unsafe { CloseHandle(self.0) };
    }
}

/// Runs a headless shader-translation or pipeline-warming child process with
/// piped output, streaming live `PROGRESS` lines into the launcher UI while
/// mirroring normal output into `launcher-output.txt`.
#[allow(clippy::too_many_arguments)] // the job's own settings, passed as they came
fn run_with_progress(
    job: Job,
    step: usize,
    steps: usize,
    exe: &Path,
    env: &BTreeMap<String, (String, String)>,
    here: &Path,
    log_path: &Path,
    append_log: bool,
    window: HWND,
) -> Result<u32> {
    let mut cmd = Command::new(exe);
    cmd.args(job.arguments()).arg("--progress");
    cmd.env_clear();
    for (k, v) in env.values() {
        cmd.env(k, v);
    }
    if !here.as_os_str().is_empty() {
        cmd.current_dir(here);
    }
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .creation_flags(CREATE_NO_WINDOW);

    let mut child = cmd.spawn().with_context(|| format!("{} could not be started", job.name()))?;
    let _job_guard = JobGuard::attach(child.as_raw_handle() as HANDLE);
    if CANCELLED.load(Ordering::Acquire) {
        cancel();
    }

    let log_file = std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .append(append_log)
        .truncate(!append_log)
        .open(log_path)?;
    let log = std::sync::Arc::new(Mutex::new(log_file));
    if let Ok(mut f) = log.lock() {
        let _ = writeln!(f, "=== {} ===", job.name());
    }

    // Drain stderr on a helper thread so the pipe can never deadlock.
    let stderr_handle = child.stderr.take().map(|err| {
        let log = std::sync::Arc::clone(&log);
        std::thread::spawn(move || {
            for line in BufReader::new(err).lines().map_while(Result::ok) {
                if let Ok(mut f) = log.lock() {
                    let _ = writeln!(f, "{line}");
                }
            }
        })
    });

    window::progress(
        window,
        Some(Progress {
            step,
            steps,
            title: job.name().to_owned(),
            done: 0,
            total: 0,
            detail: "Starting...".to_owned(),
        }),
    );

    if let Some(out) = child.stdout.take() {
        for line in BufReader::new(out).lines().map_while(Result::ok) {
            if let Some(p) = parse_progress(&line, job, step, steps) {
                window::progress(window, Some(p));
            } else if let Ok(mut f) = log.lock() {
                let _ = writeln!(f, "{line}");
            }
        }
    }
    if let Some(h) = stderr_handle {
        let _ = h.join();
    }
    let code = child.wait()?.code().unwrap_or(-1) as u32;
    Ok(if CANCELLED.load(Ordering::Acquire) { CANCELLED_CODE } else { code })
}

/// Does `jobs` one after the other, up to the first that fails.
fn start(window: HWND, jobs: Vec<Job>, c: Choices) {
    if BUSY.swap(true, Ordering::AcqRel) {
        return;
    }
    CANCELLED.store(false, Ordering::Release);
    let target = window as usize;
    let prep_steps = jobs.iter().filter(|j| **j != Job::Play).count();
    std::thread::spawn(move || {
        let (mut code, mut last) = (0u32, Job::Play);
        let mut prep_idx = 0usize;
        for job in jobs {
            if CANCELLED.load(Ordering::Acquire) {
                code = CANCELLED_CODE;
                break;
            }
            last = job;
            if job != Job::Play {
                prep_idx += 1;
            } else {
                window::progress(target as HWND, None);
            }
            window::status(target as HWND, &format!("{} ...", job.name()));
            match one(job, prep_idx, prep_steps, &c, target as HWND) {
                Ok(0) => {}
                Ok(failed) => {
                    code = failed;
                    break;
                }
                Err(e) => {
                    code = u32::MAX;
                    window::say(target as HWND, &format!("{e:#}"));
                    break;
                }
            }
        }
        window::progress(target as HWND, None);
        BUSY.store(false, Ordering::Release);
        window::done(target as HWND, code, last);
    });
}

/// Whether a finished run asked to start again (ictory_core::restart::AGAIN).
fn starts_again(code: u32) -> bool {
    code == victory_core::restart::AGAIN as u32
}

fn one(job: Job, step: usize, steps: usize, c: &Choices, window: HWND) -> Result<u32> {
    let game = Path::new(&c.exe);
    let dir = game.parent().filter(|p| p.is_dir()).context("The game's executable was not found.")?;
    let home = home()?;
    std::fs::create_dir_all(home.join("logs"))?;
    let here = here();
    let log_path = home.join("logs").join("launcher-output.txt");
    if job == Job::Play {
        window::hide(window);
        // A run asked to start again is a new run: a new stamp (its own play
        // log) and the settings the game's menu saved meanwhile (`overlay.txt`)
        // read again, so restarting keeps neither the old log nor the old ones.
        let mut next: Option<Choices> = None;
        loop {
            let c = next.as_ref().unwrap_or(c);
            let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs();
            let env = job_env(job, c, dir, &home, &here, stamp)?;
            let mut cmd = play_command(c, game, &env, &here)?;
            let out = std::fs::File::create(&log_path)?;
            cmd.stdin(Stdio::null()).stdout(out.try_clone()?).stderr(out).creation_flags(CREATE_NO_WINDOW);
            let mut child = cmd.spawn().with_context(|| format!("{} could not be started", job.name()))?;
            let code = child.wait()?.code().unwrap_or(-1) as u32;
            // The in-game menu's "Restart game" leaves this code: start again.
            if !starts_again(code) {
                return Ok(code);
            }
            next = Some(kept());
        }
    } else {
        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs();
        let env = job_env(job, c, dir, &home, &here, stamp)?;
        let exe = std::env::current_exe()?;
        run_with_progress(job, step, steps, &exe, &env, &here, &log_path, step > 1, window)
    }
}

/// Keeps what the window shows. (What the game's menu saved meanwhile is read
/// again when a run is over, before the window can be used.)
fn keep(c: &Choices) -> Result<()> {
    let home = home()?;
    std::fs::create_dir_all(&home)?;
    std::fs::write(home.join("launcher.txt"), c.own())?;
    std::fs::write(home.join("overlay.txt"), c.menu(&read("overlay.txt")))?;
    Ok(())
}

/// Cached list of all unique hardware GPUs detected via DXGI (sorted by VRAM
/// descending, so discrete GPUs appear ahead of integrated graphics).
pub(super) fn detected_gpus() -> &'static [victory_shader::emit::host::AdapterInfo] {
    static GPUS: std::sync::OnceLock<Vec<victory_shader::emit::host::AdapterInfo>> =
        std::sync::OnceLock::new();
    GPUS.get_or_init(victory_shader::emit::host::probe_all_adapters)
}

/// Cached preferred hardware GPU adapter probed via DXGI (used for auto-enabling
/// NVIDIA compatibility mode and displaying the AMD/NVIDIA badge in the launcher).
pub(super) fn detected_gpu() -> Option<&'static victory_shader::emit::host::AdapterInfo> {
    static GPU: std::sync::OnceLock<Option<victory_shader::emit::host::AdapterInfo>> =
        std::sync::OnceLock::new();
    GPU.get_or_init(victory_shader::emit::host::probe_preferred_adapter).as_ref()
}

/// Resolves the active GPU adapter from a saved/selected adapter name (or
/// `VICTORY_D3D12_ADAPTER`), falling back to `detected_gpu()`.
pub(super) fn selected_gpu(adapter: &str) -> Option<victory_shader::emit::host::AdapterInfo> {
    let want = adapter.trim();
    if !want.is_empty() {
        let gpus = detected_gpus();
        if let Some(found) = gpus.iter().find(|g| g.name.eq_ignore_ascii_case(want)) {
            return Some(found.clone());
        }
        let lower = want.to_ascii_lowercase();
        if let Some(found) = gpus.iter().find(|g| g.name.to_ascii_lowercase().contains(&lower)) {
            return Some(found.clone());
        }
    }
    detected_gpu().cloned().or_else(|| detected_gpus().first().cloned())
}

/// What was kept; the game next to us where none was chosen or it is gone.
fn kept() -> Choices {
    let own = read("launcher.txt");
    let saved_adapter = choices::lines(&own).get("adapter").cloned().unwrap_or_default();
    let active_gpu = selected_gpu(&saved_adapter);
    let vendor = active_gpu.as_ref().map(|g| g.vendor);
    let mut c = Choices::read_for(&own, &read("overlay.txt"), vendor);
    // If the saved adapter is no longer installed (e.g. a second GPU was
    // removed), clear `c.adapter` so we never pass a stale VICTORY_D3D12_ADAPTER
    // that fails D3D12CreateDevice, and sync vendor-specific flags cleanly.
    if !c.adapter.trim().is_empty()
        && !detected_gpus().iter().any(|g| g.name.eq_ignore_ascii_case(c.adapter.trim()))
    {
        c.adapter.clear();
        if let Some(gpu) = active_gpu {
            c.apply_vendor_defaults(gpu.vendor);
        }
    }
    let beside = here().join(TITLE);
    if beside.is_file() {
        c.exe = beside.to_string_lossy().into_owned();
    } else if !Path::new(&c.exe).is_file() {
        c.exe = String::new();
    }
    c
}

/// Shows the launcher until it is closed.
pub(crate) fn run() -> Result<()> {
    window::run()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_restart_code_starts_the_game_again() {
        assert!(starts_again(victory_core::restart::AGAIN as u32));
        assert!(!starts_again(0));
        assert!(!starts_again(u32::MAX));
    }

    #[test]
    fn quotes_windows_arguments_and_builds_env_block() {
        assert_eq!(quote_arg("warm"), "warm");
        assert_eq!(quote_arg("--used"), "--used");
        assert_eq!(quote_arg(r"C:\My Games\victory.exe"), r#""C:\My Games\victory.exe""#);
        assert_eq!(quote_arg(r#"a "b" c\"#), r#""a \"b\" c\\""#);

        let mut env = BTreeMap::new();
        env.insert("B".into(), ("B".into(), "2".into()));
        env.insert("A".into(), ("a".into(), "1".into()));
        let block = env_block(&env);
        let decoded = String::from_utf16(&block).unwrap();
        assert_eq!(decoded, "a=1\0B=2\0\0");
    }

    #[test]
    fn spawns_child_in_new_console_without_os_error_50() {
        let mut env = BTreeMap::new();
        for (k, v) in std::env::vars_os() {
            let name = k.to_string_lossy().into_owned();
            env.insert(name.to_uppercase(), (name, v.to_string_lossy().into_owned()));
        }
        let comspec = std::env::var("ComSpec").unwrap_or_else(|_| r"C:\Windows\System32\cmd.exe".into());
        let code = run_in_new_console(Path::new(&comspec), &["/c", "exit", "0"], &env, Path::new(""))
            .expect("CreateProcessW with CREATE_NEW_CONSOLE should not fail with os error 50");
        assert_eq!(code, 0);
    }

    #[test]
    fn parses_cache_status_and_progress_lines() {
        assert_eq!(
            parse_cache_status("CACHE_STATUS shaders_fresh=0 shaders_any=0 shaders_count=0 used_total=0 used_missing=0 known_total=0 known_missing=0 fp=abc"),
            Some(CacheHealth::Cold)
        );
        let stale = parse_cache_status(
            "CACHE_STATUS shaders_fresh=0 shaders_any=1 shaders_count=0 used_total=2100 used_missing=1842 known_total=84000 known_missing=84000 fp=abc",
        )
        .unwrap();
        assert!(matches!(stale, CacheHealth::NeedsWork(_)));
        assert!(stale.needs_shaders() && stale.needs_warm());

        let warm = parse_cache_status(
            "CACHE_STATUS shaders_fresh=1 shaders_any=1 shaders_count=15000 used_total=2100 used_missing=0 known_total=84000 known_missing=81900 fp=abc",
        )
        .unwrap();
        assert!(matches!(warm, CacheHealth::Warm(_)));
        assert!(!warm.needs_shaders() && !warm.needs_warm());

        let p = parse_progress("PROGRESS shaders 18 42 14200 12", Job::Shaders, 1, 2).unwrap();
        assert_eq!((p.step, p.steps, p.done, p.total), (1, 2, 18, 42));
        assert!(p.detail.contains("14,200") && p.detail.contains("18 / 42") && p.detail.contains("12s"));

        let w = parse_progress("PROGRESS warm 1280 2000 420 860 75", Job::Warm, 2, 2).unwrap();
        assert_eq!((w.done, w.total), (1280, 2000));
        assert!(w.detail.contains("1,280 / 2,000") && w.detail.contains("420 cached") && w.detail.contains("1m 15s"));
    }

    #[test]
    fn bundled_dlls_decompress_and_match_checksums() {
        let mut raw_total = 0usize;
        let mut comp_total = 0usize;
        for f in FIDELITYFX.iter().chain(STREAMLINE.iter()) {
            let out = decompress_bundled(f).expect("decompress bundled DLL");
            assert_eq!(out.len(), f.raw_len, "{}", f.name);
            assert_eq!(*blake3::hash(&out).as_bytes(), f.hash, "{}", f.name);
            raw_total += f.raw_len;
            comp_total += f.compressed.len();
        }
        assert!(comp_total < raw_total, "expected zlib compression savings: {comp_total} vs {raw_total}");
        let dir = tempfile::tempdir().unwrap();
        extract_bundled(dir.path(), &FIDELITYFX[..1]).unwrap();
        // Second call hits the size+hash fast-path without re-extracting.
        extract_bundled(dir.path(), &FIDELITYFX[..1]).unwrap();
        assert_eq!(
            std::fs::metadata(dir.path().join(FIDELITYFX[0].name)).unwrap().len(),
            FIDELITYFX[0].raw_len as u64
        );
    }
}
