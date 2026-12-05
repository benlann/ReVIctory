use std::path::Path;

use anyhow::{Context, Result};

use crate::{Console, Unimplemented};

#[cfg(windows)]
#[path = "fsr_4k.rs"]
mod fsr_4k;

#[cfg(any(windows, test))]
const SKIP_CPU_CHECK_ENV: &str = "VICTORY_SKIP_CPU_CHECK";

#[cfg(any(windows, test))]
fn skip_cpu_check(value: Option<&str>) -> bool {
    value == Some("1")
}

#[cfg(any(windows, test))]
fn check_cpu_features_with(has_avx2: bool, skip_env: Option<&str>) -> Result<()> {
    if has_avx2 || skip_cpu_check(skip_env) {
        return Ok(());
    }
    anyhow::bail!(
        "this CPU does not support AVX2, which Xbox Series titles require; \
         set {SKIP_CPU_CHECK_ENV}=1 to bypass this check (for example under CPU emulation such as Intel SDE)"
    );
}

/// Pre-flight check before executing title code: Xbox Series binaries are
/// compiled for Zen 2 and require AVX2.
#[cfg(windows)]
fn check_cpu_features() -> Result<()> {
    #[cfg(target_arch = "x86_64")]
    let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let has_avx2 = true;
    let skip = std::env::var(SKIP_CPU_CHECK_ENV).ok();
    check_cpu_features_with(has_avx2, skip.as_deref())
}

/// The largest output size of a Series S run, the console's own (it draws
/// 1280x720 and upscales to this). The title's Series S memory pools hold
/// no larger pictures: runs at 3840x2160, 2560x1440 and 2560x1080 died
/// while starting; 1920x1080, 1664x936, 1600x900 and 1280x720 run.
#[cfg(any(windows, test))]
const SERIES_S_OUTPUT: (u32, u32) = (1920, 1080);

/// Why a Series S run cannot have the output size `asked`
/// (`VICTORY_OUTPUT`); `None` if it can.
#[cfg(any(windows, test))]
fn series_s_output_refused(asked: Option<(u32, u32)>) -> Option<String> {
    let (w, h) = asked?;
    (w > SERIES_S_OUTPUT.0 || h > SERIES_S_OUTPUT.1).then(|| {
        format!(
            "VICTORY_OUTPUT={w}x{h} is too large for Series S mode: the title's Series S memory pools hold pictures of \
             {}x{} at most, and it dies while starting with more. Leave VICTORY_OUTPUT out ({}x{} is used), \
             or set a smaller size such as 1280x720; a larger output needs Series X mode.",
            SERIES_S_OUTPUT.0, SERIES_S_OUTPUT.1, SERIES_S_OUTPUT.0, SERIES_S_OUTPUT.1
        )
    })
}

/// The output size a Series S run asks for in place of `asked`
/// (`VICTORY_OUTPUT`), if another: [`SERIES_S_OUTPUT`] where none is asked
/// for with the PC upscaler (`pc_upscaler`), so the settings another console
/// mode saved (3840x2160 by Series X) do not decide it, and where the
/// monitor's own size was asked for (`native`) and is larger. `Err`: why
/// the run cannot start ([`series_s_output_refused`]). However a run is
/// started (`play.ps1`, the launcher, which names the size itself), it has
/// the one size from here on: the display mode said to the title and the
/// size [`victory_loader::resolution::apply_asked`] writes.
#[cfg(any(windows, test))]
fn series_s_output(asked: Option<(u32, u32)>, native: bool, pc_upscaler: bool) -> Result<Option<(u32, u32)>, String> {
    match series_s_output_refused(asked) {
        Some(_) if native => Ok(Some(SERIES_S_OUTPUT)),
        Some(why) => Err(why),
        None => Ok((asked.is_none() && pc_upscaler).then_some(SERIES_S_OUTPUT)),
    }
}

/// Patches `prepared` for the PC FSR upscaler at 4K with `preset` and loads
/// AMD's DLL (and frame generation's, if asked for); the image cache folder
/// of the patched image. `from_menu`: the profile is the menu's choice, so
/// Applies the profile to `prepared` and selects either NVIDIA
/// DLSS (when `VICTORY_DLSS=1`) or the PC FidelityFX FSR upscaler. The
/// image's changes are the same in both console modes (the renderer and the
/// profile's scale no longer follow the console); on Series S an output
/// size is always asked for by then ([`series_s_output`]).
#[cfg(windows)]
fn use_fsr(
    prepared: &mut victory_loader::PreparedImage,
    preset: fsr_4k::FsrPreset,
    console: Console,
    cfg: &victory_core::Config,
    from_menu: bool,
) -> Result<std::path::PathBuf> {
    fsr_4k::prepare_fsr_4k(prepared, preset)?;
    let asked = victory_loader::resolution::asked_output();
    let display_mode = asked
        .map(|(w, h)| format!("{w}x{h}"))
        .unwrap_or_else(|| "3840x2160".to_owned());
    let output = asked.unwrap_or((3840, 2160));
    tracing::info!(
        console = match console {
            Console::SeriesX => "Series X",
            Console::SeriesS => "Series S",
        },
        preset = preset.name(),
        expected_render = ?preset.render_size_for([output.0, output.1]),
        output = ?[output.0, output.1],
        "PC upscaler: the sizes this profile gives (VICTORY_OUTPUT if set; else the stock 4K frontend on Series X and 1920x1080, written, on Series S)"
    );
    if victory_hle::modules::fidelityfx::dlss_requested() {
        match victory_hle::modules::fidelityfx::use_dlss(cfg.streamline_dir.as_deref(), preset.mode()) {
            Ok(()) => {
                // SAFETY: Windows supports setting the environment across threads.
                // No title code has run or queried DXGI yet.
                unsafe { std::env::set_var("VICTORY_DISPLAY_MODE", &display_mode) };
                return cfg.cache_subdir(&format!("images/fsr-{}-4k-sdr", preset.name()));
            }
            Err(e) => {
                if let Some(dir) = cfg.fidelityfx_dir.as_deref() {
                    tracing::warn!(
                        error = %e,
                        fallback = %dir.display(),
                        "NVIDIA DLSS could not initialize; falling back to PC AMD FSR 3.1"
                    );
                } else {
                    return Err(anyhow::Error::msg(e).context("initializing NVIDIA DLSS"));
                }
            }
        }
    }
    let dir = cfg.fidelityfx_dir.as_deref().context(
        "FSR 4K requires amd_fidelityfx_upscaler_dx12.dll. Set VICTORY_FIDELITYFX_DIR or [paths].fidelityfx_dir to its folder.",
    )?;
    if from_menu
        && std::env::var_os("VICTORY_FSR_VERSION").is_none()
        && let Some(version) = victory_hle::modules::fidelityfx::saved_setting("fsr_version")
    {
        // SAFETY: Windows supports setting the environment across threads.
        // No title code has run yet.
        unsafe { std::env::set_var("VICTORY_FSR_VERSION", version.trim()) };
    }
    // Select the provider before the first lookup builds the import registry.
    victory_hle::modules::fidelityfx::use_host_dir(dir)
        .map_err(anyhow::Error::msg)
        .with_context(|| format!("loading the PC FSR upscaler from {}", dir.display()))?;
    if from_menu {
        tracing::info!(
            profile = preset.name(),
            "FSR profile from the menu's choice for this start (no VICTORY_FSR_4K)"
        );
    }
    // SAFETY: Windows supports setting the environment across threads.
    // No title code has run or queried DXGI yet.
    unsafe { std::env::set_var("VICTORY_DISPLAY_MODE", &display_mode) };
    cfg.cache_subdir(&format!("images/fsr-{}-4k-sdr", preset.name()))
}

#[cfg(windows)]
pub fn run(
    exe: &Path,
    unimplemented: Unimplemented,
    strict: bool,
    execute: bool,
    console: Console,
) -> Result<()> {
    use std::sync::Arc;
    use victory_hle::{HleResolver, HostPolicy};
    use victory_loader::{BindReport, UnimplementedPolicy, WithTitleDlls};

    if execute {
        check_cpu_features()?;
        // Before anything else lands below 4 GiB: room for the title's
        // 32-bit graphics heap (`VICTORY_LOW_WINDOW_MB`).
        victory_hle::modules::xmem::reserve_low_window();
    }
    // A title that relaunched itself: the old process must be gone first.
    victory_hle::modules::lifecycle::wait_for_previous();
    let cfg = victory_core::Config::load()?;
    victory_hle::modules::fidelityfx::configure_streamline_dir(cfg.streamline_dir.as_deref());
    let mut fsr = fsr_4k::FsrPreset::requested()?;
    // Without VICTORY_FSR_4K at launch: what the overlay's menu chose for the
    // next start, if anything (Game settings, "PC FSR upscaler"). If
    // VICTORY_DLSS=1 was passed directly without a profile, default to Quality.
    let from_menu = fsr.is_none() && std::env::var_os("VICTORY_FSR_4K").is_none() && {
        fsr = fsr_4k::FsrPreset::saved();
        fsr.is_some()
    };
    if fsr.is_none() && victory_hle::modules::fidelityfx::dlss_requested() {
        fsr = Some(fsr_4k::FsrPreset::Quality);
    }
    // Series S mode: the output size it runs at, or why it cannot start
    // (said, not started).
    if matches!(console, Console::SeriesS) {
        let native = std::env::var("VICTORY_OUTPUT")
            .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "native" | "auto"));
        match series_s_output(victory_loader::resolution::asked_output(), native, fsr.is_some()) {
            Ok(Some((w, h))) => {
                tracing::info!(output = ?(w, h), native, "Series S mode: the output size asked for is the console's own");
                // SAFETY: no title code has run yet and nothing else reads
                // the environment at this point of the start.
                unsafe { std::env::set_var("VICTORY_OUTPUT", format!("{w}x{h}")) };
            }
            Ok(None) => {}
            Err(why) => {
                tracing::error!("{why}");
                anyhow::bail!(why);
            }
        }
    }
    let original = std::fs::read(exe).with_context(|| format!("reading {}", exe.display()))?;
    let mut prepared = victory_loader::prepare(&original)?;
    let hash = prepared.original_hash.to_hex();
    match victory_game::identify(&hash) {
        Some(build) => println!("build          {} ({hash})", build.label),
        None => println!("build          unknown ({hash})"),
    }

    let images = cfg.cache_subdir("images")?;
    victory_hle::modules::d3d12x::use_shader_cache(cfg.cache_subdir("shaders")?);
    if std::env::var_os("VICTORY_DISPLAY_MODE").is_none()
        && let Some((w, h)) = victory_loader::resolution::asked_output()
    {
        // SAFETY: no title code has run or queried DXGI yet.
        unsafe { std::env::set_var("VICTORY_DISPLAY_MODE", format!("{w}x{h}")) };
    }
    let mut fsr_cache = None;
    if let Some(preset) = fsr {
        match use_fsr(&mut prepared, preset, console, &cfg, from_menu) {
            Ok(cache) => fsr_cache = Some(cache),
            // The menu's choice for this start cannot be had (another console
            // mode, no DLL folder): the game's own upscaling, from an
            // unpatched image.
            Err(e) if from_menu => {
                tracing::warn!(
                    error = format!("{e:#}"),
                    profile = preset.name(),
                    "the FSR profile the menu chose for this start is not used"
                );
                fsr = None;
                prepared = victory_loader::prepare(&original)?;
            }
            Err(e) => return Err(e),
        }
    }
    if fsr.is_none() {
        victory_hle::modules::fidelityfx::without_upscaler();
    }
    let image = victory_loader::load(&prepared, fsr_cache.as_deref().unwrap_or(&images))?;
    // The program is mapped from the copy `load` wrote: the file's bytes
    // and their patched copy are not read again, and were held for the
    // whole run (two blocks of 114.7 MB each for the title, in
    // physical memory: run 65's memory map).
    let image_name = prepared.file_name();
    drop(prepared);
    drop(original);
    victory_hle::runtime::set_main_image(image.base());
    victory_hle::runtime::set_image_path(image.base(), exe);
    println!(
        "mapped at      {:#x} (preferred {:#x})",
        image.base(),
        image.info().image_base
    );
    let resolver = HleResolver::new(if strict {
        HostPolicy::none()
    } else {
        HostPolicy::default()
    });
    let wanted = |dll: &str| title_dll(&resolver.host, dll);
    let title_dir = exe.parent().unwrap_or(Path::new("."));
    // A missing manifest leaves id 0 and no storage quota.
    let manifest =
        std::fs::read_to_string(title_dir.join("MicrosoftGame.config")).unwrap_or_default();
    let title = victory_hle::runtime::Title::from_manifest(&manifest);
    let title_data_dir = cfg.data_subdir(&format!("{:08X}", title.id))?;
    let storage = cfg.data_subdir(&format!("{:08X}/storage", title.id))?;
    let raw_profile = std::env::var("VICTORY_SAVE_PROFILE").unwrap_or_default();
    let save_profile = victory_hle::profiles::display_name(&raw_profile);
    let saves_dir = victory_hle::profiles::saves_dir_for(&title_data_dir, &raw_profile);
    println!(
        "title          {:08X}, storage {} ({} MB)",
        title.id,
        storage.display(),
        title.storage_bytes >> 20
    );
    println!(
        "save profile   {} ({})",
        save_profile,
        saves_dir.display()
    );
    // Last run's saves kept before this one touches them: a launch is the
    // only moment the layer knows a session is about to start.
    if execute && std::env::var("VICTORY_SAVE_BACKUPS").ok().as_deref() != Some("0") {
        match victory_hle::profiles::backup_saves(&title_data_dir, &raw_profile) {
            Ok(Some(backup)) => println!("saves backup   {}", backup.display()),
            Ok(None) => {}
            Err(error) => tracing::warn!(%error, profile = %save_profile, "could not back up saves before launch"),
        }
    }
    // The console's fixed drives: the package as `G:`, temporary files `T:`.
    victory_hle::modules::files::mount_at('G', title_dir);
    let temp = cfg.data_subdir(&format!("{:08X}/temp", title.id))?;
    victory_hle::modules::files::mount_at('T', &temp);
    victory_hle::runtime::set_title(victory_hle::runtime::Title {
        storage,
        saves_dir,
        save_profile: save_profile.clone(),
        ..title
    });
    victory_hle::modules::xuser::configure_active(&title_data_dir, &save_profile);
    victory_hle::console::set(match console {
        Console::SeriesX => victory_hle::console::Console::SeriesX,
        Console::SeriesS => victory_hle::console::Console::SeriesS,
    });
    println!("console        {}", victory_hle::console::current().name());
    let dlls = victory_loader::load_title_dlls(image.info(), title_dir, &images, &wanted)?;
    for (name, dll) in &dlls {
        println!("title dll      {name} at {:#x}", dll.base());
        victory_hle::runtime::set_image_path(dll.base(), &title_dir.join(name));
    }
    let imported: Vec<&str> = image
        .info()
        .imports
        .iter()
        .map(|m| m.dll.as_str())
        .collect();
    let mapped: Vec<&str> = dlls.iter().map(|(name, _)| name.as_str()).collect();
    let absent = absent_title_dlls(&imported, &mapped, &wanted);
    if !absent.is_empty() {
        let message = format!(
            "{} not in {}, and neither the host nor VIctory provides {}: the package is \
             incomplete; copy every file of the package next to the executable",
            absent.join(", "),
            title_dir.display(),
            if absent.len() == 1 { "it" } else { "them" },
        );
        println!("missing dlls   {message}");
        // None of their imports can be bound, so the title stops at its first
        // call into one (e.g. build 1.0.2.1 at +0x2237178 during
        // System Init, #930) with nothing saying why. Stubs only if asked for.
        if execute && matches!(unimplemented, Unimplemented::Trap) {
            anyhow::bail!(
                "the title's own DLLs are missing: {message} (`--unimplemented zero` runs it anyway)"
            );
        }
    }

    let policy = match unimplemented {
        Unimplemented::Trap => UnimplementedPolicy::Trap,
        Unimplemented::Zero => UnimplementedPolicy::ReturnZero,
    };
    let with_dlls = WithTitleDlls {
        inner: &resolver,
        dlls: &dlls,
    };
    let with_dlls = victory_hle::bink::SkipMovies { inner: &with_dlls };
    let with_dlls = victory_hle::bvh_probe::BuilderProbe { inner: &with_dlls };
    let show = |name: &str, report: BindReport| {
        println!(
            "bound          {name}: {} hle, {} host, {} title, {} missing",
            report.hle,
            report.host,
            report.title,
            report.missing.len()
        );
        for m in &report.missing {
            println!("  missing      {}!{}", m.dll, m.symbol);
        }
    };
    for (name, dll) in &dlls {
        show(name, dll.bind_imports(&with_dlls, policy)?);
    }
    let exe_name = exe.file_name().unwrap_or_default().to_string_lossy();
    show(&exe_name, image.bind_imports(&with_dlls, policy)?);
    if execute {
        use crate::prompts::{CodeOffset, HookOffsets, PointerOffset, Style};
        let style = match std::env::var("VICTORY_PROMPTS") {
            Ok(style) if style.eq_ignore_ascii_case("playstation") => Some(Style::PlayStation),
            Ok(style) if style.eq_ignore_ascii_case("keyboard") => Some(Style::KeyCaps),
            _ => None,
        };
        // The hook reads addresses that are fixed in this title build only.
        const SUPPORTED: &str =
            "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
        if let Some(style) = style {
            if hash.as_str() == SUPPORTED {
                let offsets = HookOffsets {
                    movie_address_builder: PointerOffset(0x62f_3388),
                    string_assign: CodeOffset(0xeb_ba60),
                };
                // SAFETY: the title image matches these offsets and has not run.
                match unsafe { crate::prompts::hook::install(&image, offsets, style) } {
                    Ok(()) => tracing::info!(?style, "button prompts enabled"),
                    Err(error) => tracing::warn!(%error, ?style, "could not enable button prompts"),
                }
            } else {
                tracing::warn!(
                    build = %hash,
                    ?style,
                    "button prompts are unavailable for this title build"
                );
            }
        }
        // In-world 3D phone YouTube app (VICTORY_PHONE_YOUTUBE, default on).
        // SAFETY: the title image is mapped and has not started executing yet.
        unsafe { crate::phone_yt::install_if_enabled(image.base(), &hash) };
    }
    if execute {
        let size = image.info().size_of_image as usize;
        // SAFETY: the image stays mapped, and nothing of it has run yet.
        unsafe {
            victory_loader::write_sites::apply_asked(&image_name, image.base(), size);
            victory_loader::watchdog::apply_asked(image.base(), size, &hash);
            // Series X with Series S's streaming heap (`VICTORY_TILE_HEAP_MB`).
            victory_loader::memory_budget::apply_asked(image.base(), size);
            // The title's 16-bit range allocator: hold its lock across the
            // slot check and refuse the -1 sentinel (`VICTORY_RANGE_ALLOCATOR_FIX`).
            victory_loader::range_allocator::apply_asked(image.base(), size, &hash);
        }
    }
    // The retail build's per-object tint lookup never stops at an empty hash
    // group slot, so an object left in a view's draw list after its table
    // entry was removed spins a render worker forever: the freeze when the
    // house repairs task completes. Its step to the next group goes through
    // int3 padding that returns when the group has an empty slot (ported from
    // gamingwithhomie/larp #553, GPL-3.0-or-later); the retail build only,
    // and `VICTORY_TINT_LOOP_FIX=0` leaves the title alone.
    #[cfg(windows)]
    if execute {
        let size = image.info().size_of_image as usize;
        // SAFETY: the image stays mapped and nothing of it has run yet.
        unsafe { victory_loader::tint_lookup::apply_asked(image.base(), size, hash.as_str()) };
    }
    // Surgical recompilation (VICTORY_RECOMP=1, or VICTORY_RECOMP_TABLES /
    // VICTORY_RECOMP_RING / VICTORY_RECOMP_READBACK): replaces hot
    // descriptor-table fillers, constant-ring allocators, and Heap 0/2
    // resource alloc/free whole in compiled Rust.
    #[cfg(windows)]
    let recomp_applied = if execute {
        let size = image.info().size_of_image as usize;
        let marks = if victory_hle::port_descriptors::on() {
            victory_hle::port_descriptors::marks_address()
        } else {
            0
        };
        let cbv_min_align = victory_loader::constant_ring::asked_entry_min_align();
        let mem_cbs = victory_recomp::mem::Callbacks {
            on_alloc: victory_hle::recomp_mem::on_alloc as *const () as usize,
            on_free: victory_hle::recomp_mem::on_free as *const () as usize,
        };
        // SAFETY: the image stays mapped, nothing of it has run yet, and
        // `marks` / `mem_cbs` point to `'static` items.
        let applied = unsafe {
            victory_recomp::apply_asked(image.base(), size, marks, cbv_min_align, mem_cbs)
        };
        victory_hle::recomp_mem::set_mode(applied.readback_mode);
        if applied.tables_active || applied.ring_replaced > 0 || applied.mem_active {
            victory_hle::recomp_mem::register_periodic_log(victory_recomp::log_periodic);
        }
        applied
    } else {
        victory_recomp::Applied::default()
    };
    // Event-driven UMA final ranges (VICTORY_FINALS=1 by default, =0 to
    // disable): streamed pager chunks & WC-heap write-lock windows.
    #[cfg(all(windows, target_arch = "x86_64"))]
    if execute {
        let size = image.info().size_of_image as usize;
        // SAFETY: the image stays mapped and no title thread has started yet.
        unsafe { crate::uma_hooks::install(image.base(), size) };
    }
    // Renderer port #2 (VICTORY_PORT_DESCRIPTORS=1): the title's stores of
    // descriptor records tell the layer their slots. When surgical recomp
    // replaced the table fillers whole, skip the six per-record trampolines
    // and mark port #2 active directly.
    #[cfg(windows)]
    if execute && victory_hle::port_descriptors::on() {
        let size = image.info().size_of_image as usize;
        if recomp_applied.tables_active {
            victory_hle::port_descriptors::hooked(image.base(), size, victory_loader::descriptor_sites::SITES.len());
        } else {
            use victory_loader::descriptor_sites::{Hooked, SITES, apply};
            // SAFETY: the image stays mapped, nothing of it has run yet, and the
            // marks are a static.
            let done = unsafe { apply(image.base(), size, victory_hle::port_descriptors::marks_address(), &SITES) };
            let patched = done.iter().filter(|d| **d == Hooked::Done).count();
            println!("renderer port 2: {patched} of {} descriptor record stores of the title patched", SITES.len());
            tracing::info!(patched, of = SITES.len(), "renderer port 2: descriptor record stores of the title patched");
            // All or nothing: a store left alone (another build) writes records
            // no mark tells of, and only the slow check would find them. With
            // fewer than all the port stays off (the patched stores mark nothing
            // while no heap is adopted) and the heaps are read as without it.
            let patched = if patched == SITES.len() {
                patched
            } else {
                if patched > 0 {
                    println!("renderer port 2: off, as not every store was patched (another build of the title?)");
                    tracing::warn!(patched, of = SITES.len(), "renderer port 2: off, as not every store was patched");
                }
                0
            };
            victory_hle::port_descriptors::hooked(image.base(), size, patched);
        }
    }
    // The frame rate (VICTORY_FRAME_INTERVAL_MS, off without it): our frame
    // clock ticks at that interval (victory-gpu), and the title is given
    // the matching rate in place of its setting's 30 (VICTORY_TITLE_FPS
    // overrides it; `off` leaves the title alone).
    #[cfg(windows)]
    if execute && let Some(ms) = victory_loader::frame_rate::asked_interval_ms() {
        use victory_loader::frame_rate::{Patched, SITES, apply, title_interval_us, title_rate};
        let asked = std::env::var("VICTORY_TITLE_FPS").ok();
        match title_rate(ms, asked.as_deref()) {
            Some(rate) => {
                let size = image.info().size_of_image as usize;
                // SAFETY: the image stays mapped and nothing of it has run yet.
                let done = unsafe { apply(image.base(), size, rate, &SITES) };
                let patched = done.iter().filter(|d| **d == Patched::Done).count();
                println!(
                    "frame rate: our clock {ms} ms; the title's rate {rate} ({patched} of {} reads of its setting patched; it asks for {} us at 60 Hz)",
                    SITES.len(),
                    title_interval_us(rate, false)
                );
                // The menu's cap while playing.
                if asked.is_none() {
                    let base = image.base();
                    victory_hle::modules::fidelityfx::on_frame_interval(move |ms| {
                        let Some(rate) = title_rate(ms, None) else { return };
                        // SAFETY: the image stays mapped for the run.
                        let done = unsafe { victory_loader::frame_rate::set_rate(base, size, rate, &SITES) };
                        tracing::info!(ms, rate, done, "the title's frame rate follows the menu's cap");
                    });
                }
            }
            None => println!("frame rate: our clock {ms} ms; the title's own rate (30) left as it is"),
        }
    }
    // The title's per-frame constant ring (VICTORY_TITLE_CBV_ALIGN,
    // VICTORY_TITLE_RING_PAGES; each off without it): constant buffers on
    // 256 bytes, a bigger ring.
    #[cfg(windows)]
    if execute {
        let size = image.info().size_of_image as usize;
        // SAFETY: the image stays mapped and nothing of it has run yet.
        unsafe {
            if recomp_applied.ring_entries_owned {
                victory_loader::constant_ring::apply_asked_without_entries(image.base(), size);
            } else {
                victory_loader::constant_ring::apply_asked(image.base(), size);
            }
        }
    }
    // The title's texture level pump retires what is done before it issues
    // more (VICTORY_TITLE_PUMP_RETIRE; off without it), or calls code of ours
    // first (VICTORY_TITLE_PUMP_POLL, VICTORY_TITLE_PUMP_WAIT_US,
    // VICTORY_TITLE_POLL_MID; off without them).
    #[cfg(windows)]
    if execute {
        let size = image.info().size_of_image as usize;
        let asked = victory_hle::title_pump_asked();
        // SAFETY: the image stays mapped and nothing of it has run yet.
        unsafe { victory_loader::stream_pump::apply_asked(image.base(), size, asked) };
    }
    // The title's submission thread puts its cache-flush list in the call of
    // the lists around it (VICTORY_TITLE_SUBMIT_MERGE; off without it).
    #[cfg(windows)]
    if execute {
        let size = image.info().size_of_image as usize;
        // SAFETY: the image stays mapped and nothing of it has run yet.
        unsafe { victory_loader::submit_merge::apply_asked(image.base(), size) };
    }
    // The title's streaming limits sized for the console
    // (VICTORY_TITLE_STREAM_RING, VICTORY_TITLE_TEX_JOB_CAPS; each off
    // without it): more batches in its ring, bigger texture job lists.
    #[cfg(windows)]
    if execute {
        let size = image.info().size_of_image as usize;
        // SAFETY: the image stays mapped and nothing of it has run yet.
        unsafe { victory_loader::stream_limits::apply_asked(image.base(), size) };
    }
    // The title's quality levels settings.xml cannot hold (VICTORY_TITLE_QUALITY;
    // off without it): enum members of its settings put in place when they are
    // read or applied.
    #[cfg(windows)]
    if execute {
        let size = image.info().size_of_image as usize;
        // SAFETY: the image stays mapped and nothing of it has run yet.
        unsafe { victory_loader::title_quality::apply_asked(image.base(), size) };
    }
    // The overlay's menu may change those levels the title's own way
    // (VICTORY_TITLE_SETTINGS_EDIT, on unless 0): its settings update
    // calls ours first, on its thread.
    #[cfg(windows)]
    if execute {
        let size = image.info().size_of_image as usize;
        let hook: extern "system" fn(*mut u8) = victory_hle::title_settings_update_hook;
        // SAFETY: the image stays mapped and nothing of it has run yet; the
        // hook is a function of ours of that signature.
        unsafe { victory_loader::settings_hook::apply_asked(image.base(), size, hook as usize) };
        // Live Vignette and Depth of Field toggles (VICTORY_VIGNETTE,
        // VICTORY_DOF, and F1 Game Settings tab; on by default).
        // SAFETY: the image stays mapped and nothing of it has run yet.
        unsafe { victory_hle::install_postfx(image.base(), size) };
        // Native in-game Graphics settings tab & English text fallback
        // (VICTORY_GRAPHICS_MENU, on unless 0).
        // SAFETY: the image stays mapped and nothing of it has run yet.
        unsafe { victory_loader::graphics_menu::apply_asked(image.base(), size) };
        // The pause menu's Exit Game ends the title as its window's close
        // button does, not with the scripts' load-last-save (build 1.0.2.1;
        // VICTORY_EXIT_GAME=0 leaves it to the title).
        // SAFETY: the image stays mapped and nothing of it has run yet.
        unsafe { victory_hle::install_exit_game(image.base(), size) };
        // Force-disable RAGE/ROS telemetry submission, 2 MiB telemetrycache.dat
        // creation/encryption, and Breakpad/Backtrace minidump HTTP uploads
        // (VICTORY_DISABLE_TELEMETRY, on unless 0).
        // SAFETY: the image stays mapped and nothing of it has run yet.
        unsafe { victory_loader::telemetry::apply_asked(image.base(), size) };
    }
    // The Cheats tab needs a call-in on the threads with the game's task
    // queues (VICTORY_TITLE_QUEUE_HOOK, on unless 0): its task-queue
    // function calls ours first.
    #[cfg(windows)]
    if execute {
        let size = image.info().size_of_image as usize;
        let hook: extern "system" fn(i32, usize) = victory_hle::title_queue_hook;
        // SAFETY: the image stays mapped and nothing of it has run yet; the
        // hook is a function of ours of that signature that does not unwind.
        unsafe { victory_loader::queue_hook::apply_asked(image.base(), size, hook as usize) };
        let cam_hook: extern "system" fn(*mut u8, usize, usize) = victory_hle::title_camera_hook;
        // SAFETY: same as above; per-frame camera frame hook for live FOV & Free-Cam.
        unsafe { victory_loader::camera_hook::apply_asked(image.base(), size, cam_hook as usize) };
        victory_hle::sync_camera_hook_state();
    }
    // The output size, ultrawide aspect-ratio patch, and (when PC FSR/DLSS is
    // not already patching the upscaler) render scale / upscaler picker
    // (VICTORY_OUTPUT, VICTORY_ULTRAWIDE, VICTORY_RENDER_SCALE,
    // VICTORY_FFX_SCALE, VICTORY_UPSCALER; each off without it).
    #[cfg(windows)]
    if execute {
        let size = image.info().size_of_image as usize;
        // SAFETY: the image stays mapped and nothing of it has run yet.
        // (Series S: the title fits its interface to the output itself.)
        let own_interface = matches!(console, Console::SeriesS);
        unsafe { victory_loader::resolution::apply_asked(image.base(), size, fsr.is_none(), own_interface) };
    }
    // Experimental glass screen-space reflections (VICTORY_GLASS_SSR=1):
    // widens the reflection pre-pass SSR mask from opaque+water (0x05) to
    // opaque+glass+water (0x07).
    #[cfg(windows)]
    if execute {
        let size = image.info().size_of_image as usize;
        // SAFETY: the image stays mapped and nothing of it has run yet.
        unsafe { victory_loader::glass_ssr::apply_asked(image.base(), size) };
        // Opt-in PC ray-tracing GI preset tuning (VICTORY_RT_PRESET=balanced|performance).
        unsafe { victory_loader::rt_preset::apply_asked(image.base(), size) };
        // Opt-in persistent LOD, culling and RAGE 9 quality overrides
        // (VICTORY_LOD_SCALE, VICTORY_SMALL_CULL, VICTORY_VEHICLE_LOD_BIAS,
        // VICTORY_LOW_SHADOWS, VICTORY_SHADOW_CASCADES, VICTORY_SHADOW_DIST,
        // VICTORY_LOW_VOLUMETRIC, VICTORY_TREE_TESS, VICTORY_ITER_TIER,
        // VICTORY_WORLD_DIST_SCALE; each off without it).
        unsafe { victory_loader::detail::apply_asked(image.base(), size) };
    }
    // The title's pad effects on a DualSense or DualShock 4
    // (VICTORY_DUALSENSE, VICTORY_DUALSHOCK) and their log
    // (VICTORY_PAD_EFFECTS_LOG); off without them.
    #[cfg(windows)]
    if execute {
        let size = image.info().size_of_image as usize;
        // SAFETY: the image stays mapped and nothing of it has run yet.
        unsafe { victory_loader::pad_effects::apply_asked(image.base(), size) };
        // The PadHaptics submix on the DualSense's actuators (VICTORY_DUALSENSE).
        // SAFETY: as above.
        unsafe { victory_loader::haptics::apply_asked(image.base(), size) };
    }
    if !execute {
        println!("not executing (pass --execute to start the title)");
        return Ok(());
    }
    victory_loader::report_crashes();
    victory_loader::set_before_thread_shutdown(victory_hle::known_pipelines::flush);
    victory_loader::log_crashes_to(temp.with_file_name("crashes.log"));
    // Our own dumps beside it: on an unhandled exception, and when the
    // frames stop (VICTORY_DUMP, VICTORY_HANG_DUMP).
    victory_loader::write_dumps_to(temp.with_file_name("dumps"));
    victory_loader::watch_for_hangs(victory_hle::frames_begun);
    // What ends the process when nothing can be allocated (the commit limit
    // reached), a stack overflow, or the console closed: to both logs.
    victory_core::last_words::init(Some(&temp.with_file_name("crashes.log")));
    victory_hle::runtime::use_console_timers();
    #[cfg(feature = "diagnostics")]
    diagnostics(&image, &cfg);
    let late = LateDlls {
        host: resolver.host.clone(),
        title_dir: title_dir.to_owned(),
        cache_dir: images,
        policy,
        mapped: std::sync::Mutex::new(dlls.clone()),
        lock: LoaderLock::default(),
    };
    victory_hle::runtime::set_title_dll_loader(Box::new(move |file| {
        late.load(file, show).map_err(|e| format!("{e:#}"))
    }));
    // Optional: tell the Discord app on this PC what is being played
    // (`VICTORY_DISCORD_APP_ID`; never fails the run).
    crate::discord::start();
    // SAFETY: imports are bound; from here on we run title code.
    let main = unsafe { Arc::new(image).spawn_main(dlls)? };
    let code = main
        .join()
        .map_err(|_| anyhow::anyhow!("title main thread panicked"))??;
    victory_hle::known_pipelines::flush();
    #[cfg(windows)]
    victory_recomp::log_summary();
    println!("title exited with {code}");
    Ok(())
}

/// The debugging aids (README): scheduled stack dumps, watched values and
/// memory saved on a crash.
#[cfg(all(windows, feature = "diagnostics"))]
fn diagnostics(image: &victory_loader::LoadedImage, cfg: &victory_core::Config) {
    victory_loader::dump_stacks_on_schedule();
    victory_loader::profile_on_schedule(victory_hle::frame_phase);
    victory_hle::modules::audio::capture::start();
    watch(image.base(), image.info().size_of_image as usize);
    timers(image.base(), image.info().size_of_image as usize);
    poke(image.base(), image.info().size_of_image as usize);
    // Debugging aid: `VICTORY_CRASH_SAVE=<rva>:<len>,...` (hex) writes those
    // title ranges to `crash-<rva>.bin` in the cache dir on a crash.
    let size = image.info().size_of_image as usize;
    let ranges = std::env::var("VICTORY_CRASH_SAVE").unwrap_or_default();
    let hex = |s: &str| usize::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok();
    victory_loader::save_on_crash(
        ranges
            .split(',')
            .filter_map(|r| r.split_once(':'))
            .filter_map(|(rva, len)| Some((hex(rva)?, hex(len)?)))
            .filter(|&(rva, len)| rva.checked_add(len).is_some_and(|end| end <= size))
            .map(|(rva, len)| {
                let file = cfg.cache_dir.join(format!("crash-{rva:x}.bin"));
                (image.base() + rva, len, file)
            })
            .collect(),
    );
}

/// Debugging aid: `VICTORY_WATCH=<rva>,...` (hex) logs the u32 at each
/// title+rva whenever it changes, polled every 5 ms (an engine's state, say).
#[cfg(all(windows, feature = "diagnostics"))]
fn watch(base: usize, size: usize) {
    let Ok(list) = std::env::var("VICTORY_WATCH") else {
        return;
    };
    let rvas: Vec<usize> = list
        .split(',')
        .filter_map(|r| usize::from_str_radix(r.trim().trim_start_matches("0x"), 16).ok())
        .filter(|&rva| rva + 4 <= size)
        .collect();
    std::thread::spawn(move || {
        let mut seen = vec![None; rvas.len()];
        loop {
            for (&rva, seen) in rvas.iter().zip(&mut seen) {
                // SAFETY: four bytes inside the mapped image, checked above.
                let value = unsafe { ((base + rva) as *const u32).read_volatile() };
                if *seen != Some(value) {
                    eprintln!("VIctory: title+{rva:#x} = {value:#x}");
                    *seen = Some(value);
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    });
}

/// Debugging aid: `VICTORY_TIMER_LOG=1` logs the title's timers once a
/// second (`victory_loader::frame_rate`): its frame time and limiter flag,
/// and each timer's two times, step in seconds and in milliseconds. Whether
/// game time keeps to the wall clock at any frame rate is read from these.
#[cfg(all(windows, feature = "diagnostics"))]
fn timers(base: usize, size: usize) {
    use victory_loader::frame_rate::{FRAME_US, LIMITER_ON, TIMERS};
    if std::env::var("VICTORY_TIMER_LOG").ok().as_deref() != Some("1") {
        return;
    }
    if TIMERS.iter().chain([&FRAME_US, &LIMITER_ON]).any(|&rva| rva + 0x14 > size) {
        return;
    }
    std::thread::spawn(move || {
        let start = std::time::Instant::now();
        let u32_at = |rva: usize| {
            // SAFETY: inside the mapped image (checked above), title data.
            unsafe { ((base + rva) as *const u32).read_volatile() }
        };
        loop {
            std::thread::sleep(std::time::Duration::from_secs(1));
            let timers: Vec<String> = TIMERS
                .iter()
                .map(|&t| {
                    let step = f32::from_bits(u32_at(t + 0xc));
                    format!("{} {} {step:.4} {}", u32_at(t), u32_at(t + 4), u32_at(t + 0x10))
                })
                .collect();
            eprintln!(
                "VIctory: the title's timers at {} ms: frame_us {} limiter {} frames {}; timers (time ms, frames, step s, step ms): {}",
                start.elapsed().as_millis(),
                u32_at(FRAME_US),
                u32_at(LIMITER_ON) & 0xff,
                victory_hle::frames_begun(),
                timers.join(" | ")
            );
        }
    });
}

/// Debugging aid: `VICTORY_POKE=<rva>:<byte>,...` (hex) writes the byte at
/// each title+rva twice a second. A title that ends itself when its main
/// loop has not ticked for a while (e.g. 30 s watchdog) runs on
/// through slower frames with its tick flag poked. The address must be
/// writable title data.
#[cfg(all(windows, feature = "diagnostics"))]
fn poke(base: usize, size: usize) {
    let Ok(list) = std::env::var("VICTORY_POKE") else {
        return;
    };
    let hex = |s: &str| usize::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok();
    let pokes: Vec<(usize, u8)> = list
        .split(',')
        .filter_map(|p| p.split_once(':'))
        .filter_map(|(rva, byte)| Some((hex(rva)?, u8::try_from(hex(byte)?).ok()?)))
        .filter(|&(rva, _)| rva < size)
        .collect();
    std::thread::spawn(move || {
        loop {
            for &(rva, byte) in &pokes {
                // SAFETY: a byte inside the mapped image, checked above.
                unsafe { ((base + rva) as *mut u8).write_volatile(byte) };
            }
            std::thread::sleep(std::time::Duration::from_millis(500));
        }
    });
}

/// DLLs the host or our runtime provide are never taken from the title.
#[cfg(windows)]
fn title_dll(host: &victory_hle::HostPolicy, dll: &str) -> bool {
    !host.allows(dll) && !victory_hle::registry().iter().any(|m| m.serves(dll))
}

/// The DLLs among `imported` (the main image's static imports) that must
/// come from the title's folder (`wanted`) but were not mapped from it:
/// none of their imports can be bound. Each named once, case ignored.
#[cfg(any(windows, test))]
fn absent_title_dlls(
    imported: &[&str],
    mapped: &[&str],
    wanted: &dyn Fn(&str) -> bool,
) -> Vec<String> {
    let mut absent: Vec<String> = Vec::new();
    for &dll in imported {
        let known = |list: &[&str]| list.iter().any(|m| m.eq_ignore_ascii_case(dll));
        if wanted(dll) && !known(mapped) && !absent.iter().any(|a| a.eq_ignore_ascii_case(dll)) {
            absent.push(dll.to_owned());
        }
    }
    absent
}

/// Title DLLs the title loads itself (`LoadLibrary`) that nothing imports,
/// e.g. The title's upscaler behind its FidelityFX loader.
#[cfg(windows)]
struct LateDlls {
    host: victory_hle::HostPolicy,
    title_dir: std::path::PathBuf,
    cache_dir: std::path::PathBuf,
    policy: victory_loader::UnimplementedPolicy,
    /// Every title DLL mapped so far, to bind new ones against.
    mapped: std::sync::Mutex<Vec<(String, victory_loader::LoadedImage)>>,
    lock: LoaderLock,
}

#[cfg(windows)]
impl LateDlls {
    /// Every `LoadLibrary` of the title comes here first. Returns a title
    /// image called `file`, mapping it and the title DLLs it needs first,
    /// binding them and running their `DllMain` on the calling thread, as
    /// the Windows loader would; `None` if `file` is no title image.
    fn load(
        &self,
        file: &str,
        show: impl Fn(&str, victory_loader::BindReport),
    ) -> Result<Option<usize>> {
        use victory_hle::runtime::{forget_image, image_named, set_image_path};
        // Waits while another thread initialises a DLL; a `DllMain` that
        // loads another DLL re-enters.
        self.lock.hold(|| {
            if let Some(base) = image_named(file) {
                return Ok(Some(base));
            }
            let new = {
                let mut mapped = self.mapped.lock().unwrap_or_else(|e| e.into_inner());
                let wanted = |dll: &str| title_dll(&self.host, dll) && image_named(dll).is_none();
                let new = victory_loader::load_title_dll(
                    file,
                    &self.title_dir,
                    &self.cache_dir,
                    &wanted,
                )?;
                let hle = victory_hle::HleResolver::new(self.host.clone());
                let old = victory_loader::WithTitleDlls {
                    inner: &hle,
                    dlls: &mapped,
                };
                let resolver = victory_loader::WithTitleDlls {
                    inner: &old,
                    dlls: &new,
                };
                let resolver = victory_hle::bink::SkipMovies { inner: &resolver };
                for (name, dll) in &new {
                    println!(
                        "title dll      {name} at {:#x} (loaded by the title)",
                        dll.base()
                    );
                    show(name, dll.bind_imports(&resolver, self.policy)?);
                    set_image_path(dll.base(), &self.title_dir.join(name));
                }
                // Visible before their `DllMain`s run, which may load more.
                mapped.extend(new.iter().cloned());
                new
            };
            let failed = new.iter().enumerate().find_map(|(i, (name, dll))| {
                // SAFETY: bound above, dependencies attached first.
                let attached = unsafe { dll.attach() };
                attached
                    .err()
                    .map(|e| (i, e.context(format!("attaching {name}"))))
            });
            let Some((i, error)) = failed else {
                return Ok(new.last().map(|(_, dll)| dll.base()));
            };
            // As `LoadLibrary` does when a `DllMain` fails: detach what this
            // load attached (the failed one too) and unmap all of it.
            let bases: Vec<_> = new.iter().map(|(_, d)| d.base()).collect();
            self.mapped
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .retain(|(_, d)| !bases.contains(&d.base()));
            for (_, done) in new[..=i].iter().rev() {
                // SAFETY: attached (or failing to) on this thread just now.
                unsafe { done.detach() };
            }
            for (_, dll) in new {
                forget_image(dll.base());
                // SAFETY: detached, and no title code holds it yet.
                unsafe { dll.unload() };
            }
            Err(error)
        })
    }
}

/// The Windows loader lock's shape: one thread at a time, re-entered by
/// the thread that holds it.
#[cfg(windows)]
#[derive(Default)]
struct LoaderLock {
    owner: std::sync::Mutex<(Option<std::thread::ThreadId>, usize)>,
    free: std::sync::Condvar,
}

#[cfg(windows)]
impl LoaderLock {
    fn hold<T>(&self, f: impl FnOnce() -> T) -> T {
        let me = std::thread::current().id();
        let lock = || self.owner.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut owner = lock();
            while owner.0.is_some_and(|o| o != me) {
                owner = self.free.wait(owner).unwrap_or_else(|e| e.into_inner());
            }
            *owner = (Some(me), owner.1 + 1);
        }
        let result = f();
        let mut owner = lock();
        owner.1 -= 1;
        if owner.1 == 0 {
            owner.0 = None;
            self.free.notify_one();
        }
        result
    }
}

#[cfg(test)]
mod absent_tests {
    use super::absent_title_dlls;

    #[test]
    fn title_dlls_missing_from_the_folder_are_named_once() {
        // The host provides kernel32, our runtime d3d12_xs; the rest are the
        // title's own (#930: the four DLLs beside the executable missing).
        let wanted = |dll: &str| {
            !["KERNEL32.dll", "d3d12_xs.dll"]
                .iter()
                .any(|h| h.eq_ignore_ascii_case(dll))
        };
        let imported = [
            "KERNEL32.dll",
            "d3d12_xs.dll",
            "XboxBvhBuilder.dll",
            "MSVCP140.dll",
            "Bink2Scarlett.dll",
            "xboxbvhbuilder.dll",
        ];
        let mapped = ["msvcp140.dll"];
        assert_eq!(
            absent_title_dlls(&imported, &mapped, &wanted),
            ["XboxBvhBuilder.dll", "Bink2Scarlett.dll"]
        );
    }

    #[test]
    fn a_complete_package_has_nothing_absent() {
        let wanted = |dll: &str| dll.starts_with("Title");
        assert!(absent_title_dlls(&["Title.dll", "Host.dll"], &["TITLE.DLL"], &wanted).is_empty());
        assert!(absent_title_dlls(&[], &[], &wanted).is_empty());
    }
}

#[cfg(all(test, windows))]
mod tests {
    use std::sync::{Arc, Mutex};

    #[test]
    fn series_s_takes_no_output_above_its_own() {
        assert!(super::series_s_output_refused(None).is_none());
        for fits in [(1920, 1080), (1664, 936), (1280, 720)] {
            assert!(super::series_s_output_refused(Some(fits)).is_none());
        }
        for larger in [(2560, 1440), (2560, 1080), (3840, 2160)] {
            let why = super::series_s_output_refused(Some(larger)).unwrap();
            assert!(why.contains("Series S") && why.contains("1920x1080"), "{why}");
        }
    }

    #[test]
    fn series_s_asks_for_one_output_size_however_it_is_started() {
        use super::series_s_output;
        // None asked for: the console's own with the PC upscaler (play.ps1),
        // as the launcher names it; the title's own choice without.
        assert_eq!(series_s_output(None, false, true), Ok(Some((1920, 1080))));
        assert_eq!(series_s_output(None, false, false), Ok(None));
        // One that fits stays as asked for.
        for fits in [(1920, 1080), (1664, 936), (1280, 720)] {
            assert_eq!(series_s_output(Some(fits), false, true), Ok(None));
            assert_eq!(series_s_output(Some(fits), true, false), Ok(None));
        }
        // A larger monitor's own size becomes the console's; a larger size
        // by name is refused.
        assert_eq!(series_s_output(Some((3840, 2160)), true, true), Ok(Some((1920, 1080))));
        assert_eq!(series_s_output(Some((2560, 1440)), true, false), Ok(Some((1920, 1080))));
        assert!(series_s_output(Some((2560, 1440)), false, true).is_err());
    }

    #[test]
    fn loader_lock_is_reentrant_and_exclusive() {
        let lock = Arc::new(super::LoaderLock::default());
        assert_eq!(lock.hold(|| lock.hold(|| 7)), 7);
        let order = Arc::new(Mutex::new(Vec::new()));
        let other = lock.hold(|| {
            let (theirs, their_order) = (lock.clone(), order.clone());
            let other = std::thread::spawn(move || {
                theirs.hold(|| their_order.lock().unwrap().push(2));
            });
            std::thread::sleep(std::time::Duration::from_millis(50));
            order.lock().unwrap().push(1);
            other
        });
        other.join().unwrap();
        assert_eq!(*order.lock().unwrap(), [1, 2]);
    }

    #[test]
    fn cpu_feature_check_matches_host() {
        let skip = std::env::var(super::SKIP_CPU_CHECK_ENV).ok();
        #[cfg(target_arch = "x86_64")]
        let expected_ok =
            std::arch::is_x86_feature_detected!("avx2") || skip.as_deref() == Some("1");
        #[cfg(not(target_arch = "x86_64"))]
        let expected_ok = true;
        assert_eq!(super::check_cpu_features().is_ok(), expected_ok);
    }
}

#[cfg(test)]
mod cpu_check_tests {
    use super::{SKIP_CPU_CHECK_ENV, check_cpu_features_with};

    #[test]
    fn avx2_present_passes() {
        assert!(check_cpu_features_with(true, None).is_ok());
        assert!(check_cpu_features_with(true, Some("0")).is_ok());
        assert!(check_cpu_features_with(true, Some("1")).is_ok());
    }

    #[test]
    fn avx2_missing_fails_with_clear_error() {
        for skip in [None, Some(""), Some("0"), Some("true")] {
            let err = check_cpu_features_with(false, skip).unwrap_err();
            let msg = err.to_string();
            assert!(msg.contains("AVX2"), "unexpected error: {msg}");
            assert!(msg.contains("Xbox Series"), "unexpected error: {msg}");
            assert!(msg.contains(SKIP_CPU_CHECK_ENV), "unexpected error: {msg}");
        }
    }

    #[test]
    fn skip_env_var_bypasses_missing_avx2() {
        assert!(check_cpu_features_with(false, Some("1")).is_ok());
    }
}

#[cfg(not(windows))]
pub fn run(_: &Path, _: Unimplemented, _: bool, _: bool, _: Console) -> Result<()> {
    anyhow::bail!("running titles requires Windows")
}
