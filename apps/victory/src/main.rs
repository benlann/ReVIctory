//! `victory`: the command-line front end.
//!
//! Every command reads the user's own files and writes only to stdout or to
//! the user's cache directory (outside the repository).

mod census;
#[cfg(windows)]
mod discord;
mod inspect;
#[cfg(windows)]
mod launcher;
#[cfg(windows)]
mod phone_yt;
#[cfg(windows)]
mod prompts;
#[cfg(all(windows, feature = "diagnostics"))]
mod replay;
mod rpf_scan;
mod run;
mod shader;
mod translate;
#[cfg(all(windows, target_arch = "x86_64"))]
mod uma_hooks;
#[cfg(windows)]
mod warm;

use std::num::NonZeroUsize;
use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};

/// D3D12 Agility SDK opt-in. Windows 10's in-box D3D12 runtime stops at
/// shader model 6.5 and refuses the directly indexed descriptor heap root
/// signature flags (6.6) every host pipeline uses. When the executable
/// exports these two symbols, the system `d3d12.dll` loads the newer
/// `D3D12Core.dll` from `D3D12SDKPath` (relative to this executable), so
/// put the Agility SDK's x64 `D3D12Core.dll` (and `d3d12SDKLayers.dll`) of
/// this version in a `D3D12` folder next to `victory.exe`. The exports are
/// made by `build.rs`. Where the folder is missing or the file is not an
/// Agility SDK runtime, D3D12 keeps using the in-box runtime; a
/// `D3D12Core.dll` of another Agility SDK version (1.600 and up) is asked
/// for as it is (`VICTORY_AGILITY=0` forces the in-box runtime instead).
#[cfg(windows)]
mod agility {
    use std::os::windows::ffi::OsStrExt;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU32, Ordering};

    /// Must equal the minor version of the `D3D12Core.dll` shipped
    /// (Microsoft.Direct3D.D3D12 1.621.0 → 621).
    pub(crate) const SDK_VERSION: u32 = 621;

    /// Exported to `d3d12.dll`. Starts at `0` so hosts without a local
    /// `D3D12\D3D12Core.dll` keep using the OS in-box runtime instead of
    /// failing with `D3D12_ERROR_INVALID_REDIST` (`0x887E0003`); [`init`]
    /// raises it to the version of the local runtime (or [`SDK_VERSION`] for
    /// the expected one) when there is one. `build.rs` links `d3d12.dll`
    /// with `/DELAYLOAD:d3d12.dll` so `d3d12.dll` is not loaded until the
    /// first D3D12 call - after [`init`] has already written it.
    #[unsafe(no_mangle)]
    #[used]
    pub static D3D12SDKVersion: AtomicU32 = AtomicU32::new(0);

    /// A `const char*` the runtime reads: the folder holding `D3D12Core.dll`.
    #[repr(transparent)]
    pub struct SdkPath(*const u8);
    // SAFETY: points at an immutable, 'static, NUL-terminated byte string.
    unsafe impl Sync for SdkPath {}

    #[unsafe(no_mangle)]
    #[used]
    pub static D3D12SDKPath: SdkPath = SdkPath(c".\\D3D12\\".as_ptr().cast());

    /// What [`init`] found in `D3D12\` next to `victory.exe`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Local {
        /// `VICTORY_AGILITY=0`: Windows' own runtime on purpose.
        OsRequested,
        /// No `D3D12\D3D12Core.dll`: the OS in-box runtime is used.
        Missing,
        /// A `D3D12Core.dll` of [`SDK_VERSION`]: opted in.
        Enabled,
        /// A `D3D12Core.dll` of another Agility SDK version (`1.<version>`,
        /// 1.600 and up): that version is asked for, so Windows loads it.
        OtherVersion(u32),
        /// A file that is not an Agility SDK runtime (`None`: no version
        /// resource could be read; `Some((major, minor))`: the DLL's file
        /// version). Asking for it would make every device creation fail
        /// with `D3D12_ERROR_INVALID_REDIST` (`0x887E0003`), so the OS
        /// in-box runtime is used instead.
        Unusable(Option<(u16, u16)>),
    }

    impl Local {
        /// The `D3D12SDKVersion` to ask Windows for, if any.
        pub fn requested_version(self) -> Option<u32> {
            match self {
                Local::Enabled => Some(SDK_VERSION),
                Local::OtherVersion(version) => Some(version),
                Local::OsRequested | Local::Missing | Local::Unusable(_) => None,
            }
        }
    }

    /// `<exe_dir>\D3D12\D3D12Core.dll`.
    pub fn local_dll() -> Option<PathBuf> {
        std::env::current_exe().ok().and_then(|exe| {
            exe.parent()
                .map(|dir| dir.join("D3D12").join("D3D12Core.dll"))
        })
    }

    /// Classifies the local `D3D12Core.dll`, if any, against `1.<SDK_VERSION>`.
    pub fn local() -> Local {
        match local_dll() {
            Some(dll) if dll.is_file() => match dll_file_version(&dll) {
                Some((1, minor)) if u32::from(minor) == SDK_VERSION => Local::Enabled,
                // Another Agility SDK runtime: use it as it is rather than
                // falling back to the in-box runtime, which on Windows 10
                // refuses every host pipeline (SM 6.6 directly indexed
                // heaps). 600 is the first 1.6xx Agility SDK shipped.
                Some((1, minor)) if minor >= 600 => Local::OtherVersion(u32::from(minor)),
                other => Local::Unusable(other),
            },
            _ => Local::Missing,
        }
    }

    /// `VICTORY_AGILITY=0` (or `off`, `system`): run on Windows' own D3D12
    /// runtime, for bisecting device-removal problems that might be the
    /// Agility SDK runtime's.
    fn os_runtime_requested(value: Option<&str>) -> bool {
        value.is_some_and(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "0" | "off" | "system"
            )
        })
    }

    /// The `(major, minor)` part of a `D3D12Core.dll` file version
    /// (`1.621.0.0` → `(1, 621)`). Agility SDK redistributables use major `1`
    /// and a minor matching the exported [`D3D12SDKVersion`].
    pub fn dll_file_version(path: &Path) -> Option<(u16, u16)> {
        use windows_sys::Win32::Storage::FileSystem::{
            GetFileVersionInfoSizeW, GetFileVersionInfoW, VS_FIXEDFILEINFO, VerQueryValueW,
        };
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
        // SAFETY: `wide` is NUL-terminated; the buffer is sized by the
        // first call and outlives `VerQueryValueW`'s pointer into it.
        unsafe {
            let size = GetFileVersionInfoSizeW(wide.as_ptr(), std::ptr::null_mut());
            if size == 0 {
                return None;
            }
            let mut data = vec![0u8; size as usize];
            if GetFileVersionInfoW(wide.as_ptr(), 0, size, data.as_mut_ptr().cast()) == 0 {
                return None;
            }
            let root: Vec<u16> = "\\".encode_utf16().chain([0]).collect();
            let mut info: *mut core::ffi::c_void = std::ptr::null_mut();
            let mut len = 0u32;
            if VerQueryValueW(data.as_ptr().cast(), root.as_ptr(), &mut info, &mut len) == 0
                || info.is_null()
                || (len as usize) < size_of::<VS_FIXEDFILEINFO>()
            {
                return None;
            }
            let fixed = std::ptr::read_unaligned(info.cast::<VS_FIXEDFILEINFO>());
            (fixed.dwSignature == 0xFEEF_04BD).then_some((
                (fixed.dwFileVersionMS >> 16) as u16,
                (fixed.dwFileVersionMS & 0xFFFF) as u16,
            ))
        }
    }

    /// Opts into the app-local Agility SDK: a `D3D12\D3D12Core.dll` of
    /// [`SDK_VERSION`] is asked for as that version, one of another Agility
    /// SDK version as its own version, and anything else (or nothing, or
    /// `VICTORY_AGILITY=0`) keeps the OS in-box runtime. Must run before the
    /// first D3D12 call.
    pub fn init() -> Local {
        let local = if os_runtime_requested(std::env::var("VICTORY_AGILITY").ok().as_deref()) {
            Local::OsRequested
        } else {
            local()
        };
        if let Some(version) = local.requested_version() {
            D3D12SDKVersion.store(version, Ordering::Release);
        }
        local
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn another_agility_version_is_asked_for_as_its_own_version() {
            assert_eq!(Local::OtherVersion(614).requested_version(), Some(614));
            assert_eq!(Local::Enabled.requested_version(), Some(SDK_VERSION));
        }

        #[test]
        fn missing_or_unusable_keeps_the_os_runtime() {
            assert_eq!(Local::Missing.requested_version(), None);
            assert_eq!(Local::OsRequested.requested_version(), None);
            assert_eq!(Local::Unusable(Some((10, 0))).requested_version(), None);
            assert_eq!(Local::Unusable(None).requested_version(), None);
        }

        #[test]
        fn the_switch_accepts_only_off_values() {
            for off in ["0", "off", "system", " OFF "] {
                assert!(os_runtime_requested(Some(off)), "{off:?}");
            }
            for on in ["", "1", "on", "on ", "gpu"] {
                assert!(!os_runtime_requested(Some(on)), "{on:?}");
            }
            assert!(!os_runtime_requested(None));
        }
    }
}

#[derive(Parser)]
#[command(
    name = "victory",
    version,
    about = "Run an Xbox Series title natively on Windows"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
#[allow(clippy::large_enum_variant)]
enum Command {
    /// Summarise one PE image: headers, sections, imports, TLS, build id.
    Inspect {
        file: PathBuf,
        /// List every imported function.
        #[arg(long)]
        imports: bool,
        /// List every exported function.
        #[arg(long)]
        exports: bool,
    },
    /// Aggregate the imports of every PE image under the given paths and
    /// show which ones our runtime covers. Defaults to the configured
    /// game and test-title directories.
    Census {
        paths: Vec<PathBuf>,
        /// Do not count host pass-through as covered.
        #[arg(long)]
        strict: bool,
        /// List every missing `dll!function`, most used first.
        #[arg(long)]
        missing: bool,
    },
    /// List the `dll!export` pairs an import library describes.
    LibExports {
        lib: PathBuf,
        /// List every export, not just per-DLL counts.
        #[arg(long)]
        list: bool,
    },
    /// Find shader containers in files or directories (also inside engine
    /// archives, if uncompressed) and report their layout.
    ShaderInfo {
        paths: Vec<PathBuf>,
        /// Print one line per container found and show why paths were skipped.
        #[arg(short, long)]
        verbose: bool,
        /// Also list the decoded native instructions (implies --verbose).
        #[arg(long)]
        disasm: bool,
        /// Count every opcode use by signature (encoding form, operand
        /// kinds, modifiers: `victory_shader::gfx10::signature`) into this
        /// file, tab-separated: uses, programs, an example program
        /// (hash and stage), signature; most used first.
        #[arg(long)]
        ops: Option<PathBuf>,
    },
    /// Run every shader found (containers, SGD5 files) through the
    /// translator and report what it cannot handle yet.
    ///
    /// VICTORY_HOST_WAVE overrides the host wave width, including with --warm.
    /// VICTORY_HOST_MAX_WAVE is a compatibility alias. When both values are
    /// valid, VICTORY_HOST_WAVE takes precedence. Zero means unknown width.
    /// For ordinary translation, VICTORY_HOST_RDNA=1 selects RDNA float settings.
    Translate {
        paths: Vec<PathBuf>,
        /// Check emitted DXIL with dxil.dll's validator (`VICTORY_DXIL`,
        /// else the newest Windows SDK's).
        #[arg(long)]
        validate: bool,
        /// Also create a host D3D12 pipeline for each emitted shader.
        #[arg(long)]
        pipelines: bool,
        /// Print one line per program and outcome.
        #[arg(long)]
        list: bool,
        /// Worker threads (default: every logical core).
        #[arg(long, value_parser = parse_jobs)]
        jobs: Option<usize>,
        /// Warm the run's shader cache: a file of shader hashes (the 16
        /// hex digits a run's log names a shader by, anywhere in a line);
        /// the containers with those hashes are translated into the
        /// cache and nothing else is done. Set `VICTORY_HOST_WAVE` and
        /// `VICTORY_VIEW_LIMIT` to what the run's log says of the host.
        #[arg(long)]
        warm: Option<PathBuf>,
    },
    /// Translate every shader found (as `translate` finds them) into the
    /// shader cache, so that no run has to: a few minutes, once per version
    /// of the translator. Translations an earlier build of the same version
    /// cached are made again, and those that came out different counted.
    /// In diagnostics builds, VICTORY_LOG=debug shows skipped paths.
    Shaders {
        paths: Vec<PathBuf>,
        /// Worker threads (default: every logical core).
        #[arg(long, value_parser = parse_jobs)]
        jobs: Option<usize>,
        /// Also write every shader that does not translate to this file,
        /// one line each: hash, where it was found, why.
        #[arg(long)]
        list: Option<PathBuf>,
        /// Emit machine-readable `PROGRESS` lines for the launcher UI.
        #[arg(long, hide = true)]
        progress: bool,
    },
    /// Make the host pipelines of every pipeline the title ever created
    /// (runs with `VICTORY_PIPELINE_BOOK=1` write them down), so that the
    /// driver's cache on disk has them before a run needs one: once per change
    /// of the translator or the driver. Goes on where it was stopped.
    ///
    /// Pipelines that crash or hang the compiler are listed in `warm-bad.txt`
    /// with the current fingerprint and retried automatically after a driver
    /// or translator change. Set `VICTORY_WARM_BAD=0` to ignore `warm-bad.txt`
    /// for this invocation.
    #[cfg(windows)]
    Warm {
        /// Pipelines made at once (default: two thirds of the logical cores),
        /// on threads of at most 8 processes: AMD's driver keeps what only 10
        /// processes of one executable compile at a time where the runs read
        /// it (`VICTORY_WARM_PROCESSES` sets the processes).
        #[arg(long, value_parser = parse_jobs)]
        jobs: Option<usize>,
        /// At most this many pipelines.
        #[arg(long)]
        limit: Option<usize>,
        /// Retry pipelines already made or listed in `warm-bad.txt` too.
        #[arg(long)]
        again: bool,
        /// Only the pipelines earlier runs drew with.
        #[arg(long)]
        used: bool,
        /// (What the processes it starts are given.)
        #[arg(long, hide = true)]
        these: Option<String>,
        /// (Persistent batch worker reading pipeline indices from stdin.)
        #[arg(long, hide = true)]
        worker: bool,
        /// (Persist warmed PSOs into the host pipeline library on worker exit.)
        #[arg(long, hide = true)]
        save_library: bool,
        /// (Threads such a process makes them on.)
        #[arg(long, hide = true, default_value_t = 1)]
        threads: usize,
        /// Report shader & pipeline cache freshness and exit.
        #[arg(long, hide = true)]
        check: bool,
        /// Emit machine-readable `PROGRESS` lines for the launcher UI.
        #[arg(long, hide = true)]
        progress: bool,
    },
    /// Prepare, map and bind a title executable; with --execute, run it.
    Run {
        exe: PathBuf,
        /// What unimplemented imports do when called.
        #[arg(long, value_enum, default_value_t = Unimplemented::Trap)]
        unimplemented: Unimplemented,
        /// Disable host pass-through (everything must be implemented by us).
        #[arg(long)]
        strict: bool,
        /// Actually start the title. Without it, stop after binding.
        #[arg(long)]
        execute: bool,
        /// The console model the title sees (device type, memory).
        #[arg(long, value_enum, default_value_t = Console::SeriesX)]
        console: Console,
        /// Arguments for the title, after `--` (it reads the whole command
        /// line; a title that relaunches itself passes some).
        #[arg(last = true)]
        title_args: Vec<String>,
    },
    /// Run a captured frame's GPU work again (diagnostics builds; see
    /// docs/replay.md).
    #[cfg(all(windows, feature = "diagnostics"))]
    Replay(replay::Replay),
    /// Inflate every entry stream of one of the title's RPF9 archives (names
    /// are not known: streams are listed by offset) into a folder of yours.
    RpfScan {
        archive: PathBuf,
        /// Folder for index.txt, labels.tsv and the streams written.
        #[arg(long)]
        out: PathBuf,
        /// Write the streams holding this text, or this `0x`-prefixed
        /// little-endian u32 (a label or name hash); repeatable.
        #[arg(long)]
        find: Vec<String>,
        /// Write every stream.
        #[arg(long)]
        all: bool,
        /// List the labels of every text database found (hash, string).
        #[arg(long)]
        labels: bool,
    },
    /// Show the resolved configuration and check it.
    Config,
}

#[derive(Clone, Copy, ValueEnum)]
enum Unimplemented {
    Trap,
    Zero,
}

#[derive(Clone, Copy, ValueEnum)]
enum Console {
    SeriesX,
    SeriesS,
}

fn parse_jobs(value: &str) -> Result<usize, &'static str> {
    value
        .parse::<NonZeroUsize>()
        .map(NonZeroUsize::get)
        .map_err(|_| "expected a worker count of 1 or more")
}

fn main() -> Result<()> {
    #[cfg(windows)]
    let agility_local = agility::init();
    victory_core::logging::init("info");
    #[cfg(windows)]
    match agility_local {
        agility::Local::Enabled => tracing::info!(
            version = agility::SDK_VERSION,
            "D3D12: local D3D12\\D3D12Core.dll is Agility SDK 1.{}; asking Windows for it",
            agility::SDK_VERSION
        ),
        agility::Local::OtherVersion(version) => tracing::info!(
            version,
            shipped = agility::SDK_VERSION,
            "D3D12: local D3D12\\D3D12Core.dll is Agility SDK 1.{version} (this build ships 1.{}); \
             asking Windows for that version - replace the DLL with 1.{} for the runtime this \
             build is tested with (the launcher offers to do this)",
            agility::SDK_VERSION,
            agility::SDK_VERSION
        ),
        agility::Local::OsRequested => {
            tracing::info!("D3D12: Windows' own runtime (VICTORY_AGILITY=0)")
        }
        agility::Local::Missing => tracing::info!(
            "D3D12: Windows' own runtime (no local D3D12\\D3D12Core.dll; the launcher offers \
             to install Agility SDK 1.{})",
            agility::SDK_VERSION
        ),
        agility::Local::Unusable(found) => tracing::warn!(
            found = found.map_or_else(|| "unknown".to_owned(), |(maj, min)| format!("{maj}.{min}")),
            "D3D12: local D3D12\\D3D12Core.dll is not a usable Agility SDK runtime; using \
             Windows' own runtime instead (the launcher offers to replace it with 1.{}.x)",
            agility::SDK_VERSION
        ),
    }
    // The audio recorder `run` starts for `VICTORY_AUDIO_CAPTURE`.
    #[cfg(all(windows, feature = "diagnostics"))]
    if victory_hle::modules::audio::capture::child() {
        return Ok(());
    }
    // Started without arguments, as from Explorer: the launcher.
    #[cfg(windows)]
    if std::env::args_os().len() <= 1 {
        return launcher::run();
    }
    let cli = Cli::parse();
    match cli.command {
        Command::Inspect {
            file,
            imports,
            exports,
        } => inspect::run(&file, imports, exports),
        Command::Census {
            paths,
            strict,
            missing,
        } => census::run(paths, strict, missing),
        Command::LibExports { lib, list } => inspect::lib_exports(&lib, list),
        Command::ShaderInfo {
            paths,
            verbose,
            disasm,
            ops,
        } => shader::run(paths, verbose || disasm, disasm, ops),
        Command::Translate {
            paths,
            validate,
            pipelines,
            list,
            jobs,
            warm,
        } => {
            // `VICTORY_VIEW_LIMIT=<null slot>`: translate as on a host whose view heap is capped
            if let Some(n) = std::env::var("VICTORY_VIEW_LIMIT")
                .ok()
                .and_then(|v| v.parse().ok())
            {
                victory_shader::emit::set_view_heap_limit(n);
            }
            let wave = translate::host_wave::select(
                std::env::var_os("VICTORY_HOST_WAVE").as_deref(),
                std::env::var_os("VICTORY_HOST_MAX_WAVE").as_deref(),
                |message| eprintln!("{message}"),
            );
            if let Some(file) = warm {
                return translate::warm(paths, &file, jobs, wave);
            }
            translate::run(paths, validate, pipelines, list, jobs, wave)
        }
        Command::Shaders {
            paths,
            jobs,
            list,
            progress,
        } => translate::precompile(paths, jobs, list, progress),
        #[cfg(windows)]
        Command::Warm {
            jobs,
            limit,
            again,
            used,
            these,
            worker,
            save_library,
            threads,
            check,
            progress,
        } => {
            if check {
                warm::check_status()
            } else {
                warm::run(
                    jobs,
                    limit,
                    again,
                    used,
                    these,
                    worker,
                    save_library,
                    threads,
                    progress,
                )
            }
        }
        Command::Run {
            exe,
            unimplemented,
            strict,
            execute,
            console,
            title_args,
        } => {
            victory_hle::runtime::set_title_args(title_args);
            run::run(&exe, unimplemented, strict, execute, console)
        }
        #[cfg(all(windows, feature = "diagnostics"))]
        Command::Replay(options) => replay::run(options),
        Command::RpfScan {
            archive,
            out,
            find,
            all,
            labels,
        } => rpf_scan::run(&archive, &out, &find, all, labels),
        Command::Config => show_config(),
    }
}

fn show_config() -> Result<()> {
    let cfg = victory_core::Config::load()?;
    let status = |p: &Option<PathBuf>| match p {
        Some(p) if p.exists() => format!("{}", p.display()),
        Some(p) => format!("{}  (does not exist)", p.display()),
        None => "(not set)".to_owned(),
    };
    println!(
        "config file : {}",
        cfg.source
            .as_ref()
            .map_or("(none)".into(), |p| p.display().to_string())
    );
    println!("game_dir    : {}", status(&cfg.game_dir));
    println!("cache_dir   : {}", cfg.cache_dir.display());
    println!("data_dir    : {}", cfg.data_dir.display());
    for t in &cfg.test_titles {
        println!("test_title  : {}", status(&Some(t.clone())));
    }
    check_policy(
        cfg.game_dir
            .iter()
            .chain(&cfg.test_titles)
            .chain([&cfg.cache_dir, &cfg.data_dir]),
    )
}

/// Each path that breaks the repository rule, on stderr; an error (so a
/// non-zero exit) when there is one, as the commands that use them stop.
fn check_policy<'a>(paths: impl IntoIterator<Item = &'a PathBuf>) -> Result<()> {
    let mut violations = 0;
    for p in paths {
        if let Err(e) = victory_core::ensure_outside_repo(p) {
            eprintln!("POLICY VIOLATION: {e}");
            violations += 1;
        }
    }
    anyhow::ensure!(violations == 0, "{violations} policy violation(s)");
    Ok(())
}

/// Paths given on the command line, or the configured game + test titles.
pub(crate) fn default_paths(paths: Vec<PathBuf>) -> Result<Vec<PathBuf>> {
    if !paths.is_empty() {
        return Ok(paths);
    }
    let cfg = victory_core::Config::load()?;
    let all: Vec<PathBuf> = cfg.game_dir.into_iter().chain(cfg.test_titles).collect();
    anyhow::ensure!(
        !all.is_empty(),
        "no paths given and none configured (see victory.example.toml)"
    );
    Ok(all)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_check_fails_on_a_path_inside_the_repo() {
        let outside = tempfile::tempdir().unwrap();
        let outside = outside.path().to_path_buf();
        let inside = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("cache");
        assert!(check_policy([&outside]).is_ok());
        let err = check_policy([&outside, &inside, &inside]).unwrap_err();
        assert_eq!(err.to_string(), "2 policy violation(s)");
    }
}
