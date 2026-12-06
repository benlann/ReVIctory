//! Our implementation of the Xbox system API surface.
//!
//! A title imports from three kinds of DLLs, and each gets its own policy:
//!
//! | kind | examples | handled by |
//! |------|----------|------------|
//! | Windows API sets the console shares with PC | `api-ms-win-core-synch-*`, `ws2_32.dll` | host pass-through, overridden here where console behaviour differs (paths, memory) |
//! | console-only system APIs | `xgameruntime.dll`, `xmem.dll`, `d3d12_xs.dll` | implemented here, in [`modules`] |
//! | anything else | | an unimplemented-import stub from the loader |
//!
//! Resolution order for every import: an implementation in [`modules`],
//! then the host if [`HostPolicy`] allows that DLL, then `Missing`.

#[cfg(windows)]
mod exit_game;
#[cfg(windows)]
pub mod local_radio;
mod host;
mod image_watch;
#[cfg(windows)]
mod title_pump;
#[cfg(windows)]
mod title_stream;
/// What the title's texture level pump and its job list maker call first
/// (`victory_loader::stream_pump`), by the switches.
#[cfg(windows)]
pub use title_pump::asked as title_pump_asked;
#[cfg(windows)]
mod title_settings;
#[cfg(all(windows, target_arch = "x86_64"))]
mod title_cheats;
pub mod bench;
pub mod profiles;
/// What the title's settings update calls first when the overlay's menu may
/// change its quality levels (`victory_loader::settings_hook`).
#[cfg(windows)]
pub use title_settings::update_hook as title_settings_update_hook;

/// Installs the live Vignette and Depth of Field PostFX hooks on the title
/// image and wires them to the overlay's live switches (`VICTORY_VIGNETTE`,
/// `VICTORY_DOF`, persisted in `overlay.txt`).
///
/// # Safety
/// The image stays mapped and no thread runs its code yet.
#[cfg(windows)]
pub unsafe fn install_postfx(base: usize, size: usize) {
    let (vignette, dof) = victory_gpu::overlay::feed::set_postfx_callback(|v, d| {
        victory_loader::postfx::set_vignette(v);
        victory_loader::postfx::set_dof(d);
    });
    // SAFETY: forwarded from caller.
    unsafe { victory_loader::postfx::apply_asked(base, size, vignette, dof) };
}

/// Makes the pause menu's **Exit Game** item end the title as its window's
/// close button does, rather than the scripts loading the last save
/// (`victory_loader::graphics_menu` shows the item; build 1.0.2.1;
/// `VICTORY_EXIT_GAME=0` leaves it to the title). Ported from
/// gamingwithhomie/larp #613 (GPL-3.0-or-later).
///
/// # Safety
/// The image stays mapped and no thread runs its code yet.
#[cfg(windows)]
pub unsafe fn install_exit_game(base: usize, size: usize) {
    // SAFETY: forwarded from caller.
    unsafe { exit_game::install(base, size) };
    local_radio::start(base);
}

/// What the title's task-queue function calls first
/// (`victory_loader::queue_hook`): the Cheats tab's call-in on threads with
/// the game's queues. Must not unwind.
#[cfg(windows)]
pub extern "system" fn title_queue_hook(phase: i32, closure: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        title_cheats::queue_point(phase, closure);
        bench::queue_point();
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (phase, closure);
}

/// What the title's per-frame camera viewport builder calls first
/// (`victory_loader::camera_hook`): live FOV override and Free-Cam. Must not unwind.
#[cfg(windows)]
pub extern "system" fn title_camera_hook(cam_frame: *mut u8, cam_mgr: usize, viewport: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        title_cheats::camera_point(cam_frame, cam_mgr, viewport);
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (cam_frame, cam_mgr, viewport);
}

/// Publishes the live camera hook install status to the overlay feed after
/// `victory_loader::camera_hook::apply_asked` runs.
#[cfg(windows)]
pub fn sync_camera_hook_state() {
    #[cfg(target_arch = "x86_64")]
    title_cheats::sync_camera_hook_state();
}
#[cfg(all(windows, feature = "diagnostics"))]
pub use victory_gpu::frame_phase;
pub use victory_gpu::frames_begun;

pub mod bink;
pub mod bvh_probe;
pub mod modules;
mod registry;
pub mod runtime;

pub use host::HostPolicy;
pub use registry::{HleExport, HleModule, registry};
pub use victory_gpu::console;
#[cfg(all(windows, feature = "diagnostics"))]
pub use victory_gpu::replay;

#[cfg(windows)]
pub use victory_gpu::pipeline::known as known_pipelines;
/// Renderer port #2's switch and marks, for the launcher.
#[cfg(windows)]
pub use victory_gpu::port_descriptors;
/// Surgical recompilation memory classification & periodic telemetry bridge.
#[cfg(windows)]
pub use victory_gpu::recomp_mem;
/// Event-driven UMA final ranges (streamed chunks and WC-heap write windows).
pub use victory_gpu::finals;

use victory_loader::{ImportResolver, Provenance, Resolution};
use victory_pe::ImportSymbol;

/// Resolves a title's imports against our runtime and the host.
#[derive(Debug, Default)]
pub struct HleResolver {
    pub host: HostPolicy,
}

impl HleResolver {
    pub fn new(host: HostPolicy) -> Self {
        HleResolver { host }
    }

    /// Where an import would come from, without binding anything.
    pub fn classify(&self, dll: &str, symbol: &ImportSymbol) -> Option<Provenance> {
        match self.resolve(dll, symbol) {
            Resolution::Found { provenance, .. } => Some(provenance),
            Resolution::Missing => None,
        }
    }
}

impl ImportResolver for HleResolver {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        // Ordinal imports look up `#n`.
        if let Some(address) = registry::lookup(dll, &symbol.to_string()) {
            return Resolution::Found {
                address,
                provenance: Provenance::Hle,
            };
        }
        match self.host.resolve(dll, symbol) {
            Some(address) => Resolution::Found {
                address,
                provenance: Provenance::Host,
            },
            None => Resolution::Missing,
        }
    }
}

// The registry is code-only, so the "Missing" outcome can be checked on any
// host; host pass-through itself needs Windows.
#[cfg(test)]
mod tests {
    use super::*;

    fn name(n: &str) -> ImportSymbol {
        ImportSymbol::Name {
            hint: 0,
            name: n.into(),
        }
    }

    #[test]
    fn console_api_resolves_to_hle() {
        let r = HleResolver::new(HostPolicy::none());
        assert_eq!(
            r.classify("XGameRuntime.dll", &name("XGameRuntimeInitialize")),
            Some(Provenance::Hle)
        );
    }

    #[test]
    fn strict_policy_reports_missing() {
        let r = HleResolver::new(HostPolicy::none());
        assert_eq!(
            r.classify("api-ms-win-core-synch-l1-1-0.dll", &name("Sleep")),
            None
        );
    }

    #[cfg(windows)]
    #[test]
    fn shared_api_sets_pass_through_to_host() {
        let r = HleResolver::default();
        assert_eq!(
            r.classify("api-ms-win-core-synch-l1-2-0.dll", &name("Sleep")),
            Some(Provenance::Host)
        );
        // Console-only DLLs never pass through.
        assert_eq!(
            r.classify("xmem.dll", &name("XMemSetAllocationHooks")),
            None
        );
    }

    #[cfg(windows)]
    #[test]
    fn overrides_win_over_host() {
        let r = HleResolver::default();
        assert_eq!(
            r.classify(
                "api-ms-win-core-libraryloader-l1-2-0.dll",
                &name("GetModuleHandleW")
            ),
            Some(Provenance::Hle)
        );
    }

    // #510: the RPC runtime's GUID calls are ours, so the DLL itself stays
    // outside the host policy (its own `ws2_32` imports would be a network
    // path `modules::net` never sees).
    #[test]
    fn the_rpc_runtime_is_implemented_here() {
        let r = HleResolver::new(HostPolicy::none());
        for call in [
            "UuidCreate",
            "UuidCreateSequential",
            "UuidFromStringA",
            "UuidFromStringW",
            "UuidToStringA",
            "UuidToStringW",
            "RpcStringFreeA",
            "RpcStringFreeW",
        ] {
            assert_eq!(
                r.classify("rpcrt4.dll", &name(call)),
                Some(Provenance::Hle),
                "{call}"
            );
        }
        // A call we do not implement is not passed to the host either.
        assert_eq!(r.classify("rpcrt4.dll", &name("RpcServerRegisterIf")), None);
    }
}
