//! What other crates give the menu, and what the menu asks of them.
//!
//! - Sections of rows: the HLE probes of the title's streaming
//!   (`victory_hle::title_stream`) put their latest look here; the menu's
//!   title tab shows each as rows of a name and a value.
//! - The title's quality levels (`victory_hle::title_settings`): their live
//!   values and whether they can be changed ([`publish_title_settings`]);
//!   the menu's changes wait here ([`request_title_settings`]) until the
//!   title's own settings update takes them on its thread
//!   ([`take_title_settings_request`]), and what came of it is said back
//!   ([`title_settings_outcome`]).
//! - The Cheats tab (`VICTORY_CHEATS`, `victory_hle::title_cheats`): which
//!   cheats the game's code allows ([`publish_cheats`]); a click waits here
//!   ([`request_cheat`]) until one of the title's threads takes it
//!   ([`take_cheat_request`]) and hands it to the game's own task queue, and
//!   what the game did is said back ([`cheat_outcome`]).

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::time::Instant;

struct Section {
    name: &'static str,
    at: Instant,
    rows: Vec<(String, String)>,
}

static SECTIONS: Mutex<Vec<Section>> = Mutex::new(Vec::new());

/// Puts `rows` in place of what section `name` held.
pub fn publish(name: &'static str, rows: Vec<(String, String)>) {
    let mut sections = SECTIONS.lock().unwrap_or_else(|e| e.into_inner());
    let at = Instant::now();
    match sections.iter_mut().find(|s| s.name == name) {
        Some(s) => (s.at, s.rows) = (at, rows),
        None => sections.push(Section { name, at, rows }),
    }
}

/// Each section's name, seconds since it was given, and rows.
pub(crate) fn sections() -> Vec<(&'static str, f32, Vec<(String, String)>)> {
    let sections = SECTIONS.lock().unwrap_or_else(|e| e.into_inner());
    sections.iter().map(|s| (s.name, s.at.elapsed().as_secs_f32(), s.rows.clone())).collect()
}

/// A quality level of the title's settings.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TitleKnob {
    /// Its name in the title's settings (`directionalShadowQuality`).
    pub name: &'static str,
    /// Its value now, and when the run began.
    pub value: u32,
    pub start: u32,
    /// The highest value offered.
    pub max: u32,
}

/// The title's levels as last read, whether they can be changed (or why
/// not), and when they were read.
#[derive(Clone, Debug)]
pub(crate) struct TitleSettings {
    pub(crate) knobs: Vec<TitleKnob>,
    pub(crate) edit: Result<(), String>,
    pub(crate) at: Instant,
    /// What came of the last change asked for, and when.
    pub(crate) done: Option<(Outcome, String, Instant)>,
    /// The game's settings update as our hook saw it: calls, and seconds
    /// since the last one (`None`: not since the start).
    pub(crate) update: (u64, Option<f32>),
}

/// Where a change asked for stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// Asked, not taken by the game yet.
    Waiting,
    /// The game took it and applied it, and the levels read back hold it.
    Applied,
    /// Refused or put back, with the reason in the text.
    Refused,
}

static TITLE: Mutex<Option<TitleSettings>> = Mutex::new(None);
static REQUEST: Mutex<Option<Vec<(&'static str, u32)>>> = Mutex::new(None);
static PENDING: AtomicBool = AtomicBool::new(false);
/// When the waiting request was asked for.
static ASKED: Mutex<Option<Instant>> = Mutex::new(None);
/// What came of the last request before the levels were first published.
static OUTCOME: Mutex<Option<(Outcome, String, Instant)>> = Mutex::new(None);

/// The title's quality levels as read now; `edit`: whether the menu can
/// change them (`Err`: why not, shown in the menu); `update`: the game's
/// settings update's calls and seconds since its last.
pub fn publish_title_settings(knobs: Vec<TitleKnob>, edit: Result<(), String>, update: (u64, Option<f32>)) {
    let mut title = TITLE.lock().unwrap_or_else(|e| e.into_inner());
    let done = OUTCOME.lock().unwrap_or_else(|e| e.into_inner()).clone();
    *title = Some(TitleSettings { knobs, edit, at: Instant::now(), done, update });
}

/// What came of the change asked for, for the menu (and the log, by the
/// caller).
pub fn title_settings_outcome(outcome: Outcome, text: String) {
    let at = Instant::now();
    *OUTCOME.lock().unwrap_or_else(|e| e.into_inner()) = Some((outcome, text.clone(), at));
    if let Some(title) = TITLE.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        title.done = Some((outcome, text, at));
    }
}

/// How long the waiting request has waited.
pub fn title_settings_request_age() -> Option<std::time::Duration> {
    ASKED.lock().unwrap_or_else(|e| e.into_inner()).map(|t| t.elapsed())
}

/// A function of the HLE side's that may take a waiting request on the
/// title's thread ([`title_thread_point`]).
static TITLE_THREAD_POINT: std::sync::OnceLock<fn()> = std::sync::OnceLock::new();

/// Sets what [`title_thread_point`] runs.
pub fn set_title_thread_point(f: fn()) {
    let _ = TITLE_THREAD_POINT.set(f);
}

/// The title called into our layer (its frame wait, its input reading):
/// with a request waiting, the HLE side may take it here, on this thread.
#[inline]
pub fn title_thread_point() {
    if PENDING.load(Relaxed)
        && let Some(f) = TITLE_THREAD_POINT.get()
    {
        f();
    }
    if (CHEAT_PENDING.load(Relaxed) || CHEAT_TICKING.load(Relaxed))
        && let Some(f) = CHEAT_THREAD_POINT.get()
    {
        f();
    }
    if SPEEDO_ENABLED.load(Relaxed)
        && let Some(f) = SPEEDO_THREAD_POINT.get()
    {
        f();
    }
}

/// A cheat of the menu's Cheats tab (`VICTORY_CHEATS`). The HLE side
/// (`victory_hle::title_cheats`) makes it with the game's own functions, on
/// the game's update.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Cheat {
    /// The player's health back to full.
    Heal,
    /// No wanted level.
    ClearWanted,
    /// One star more.
    WantedUp,
    /// One star less.
    WantedDown,
    /// Keep wanted level at zero natively (`WANTED_SetMaxWantedLevel(0)`).
    NeverWanted(bool),
    /// Unlock 6-star max wanted level (`WANTED_SetMaxWantedLevel(6)` vs `5`).
    UnlockSixStar(bool),
    /// The player's vehicle repaired.
    RepairVehicle,
    /// Native vehicle invincibility (`ENTITY_EnableInvincibility`) + auto-repair.
    VehicleGodMode(bool),
    /// Strip anti-theft GPS trackers from current & nearby vehicles so WAiNK, Pay 'n' Spray,
    /// and police see no tracker and speed-threshold pings never trigger.
    NoVehicleTracker(bool),
    /// Instant forward rocket boost on the player's current vehicle.
    VehicleBoost,
    /// Instant zero-velocity super brake on the player's current vehicle.
    VehicleSuperBrake,
    /// Launch the player's current vehicle upward (`PHYS_SetEntityLinearVelocity`).
    VehicleJump,
    /// Flip the player's current vehicle upright.
    FlipVehicle,
    /// Delete the player's current (or last spawned) vehicle.
    DeleteVehicle,
    /// Warp the player into the driver seat of the last spawned vehicle.
    WarpIntoLastVehicle,
    /// The next weather.
    NextWeather,
    /// Set weather immediately by table index, optionally locking it.
    SetWeather { index: u32, lock: bool },
    /// Clear active weather override and resume dynamic weather cycle.
    ClearWeatherOverride,
    /// Trigger an immediate lightning flash (`false`) or ground bolt ahead of player (`true`).
    ForceLightning(bool),
    /// Toggle city-wide power-grid blackout across all power-grid groups.
    CityBlackout(bool),
    /// Set snow weather / fallen-snow coverage mode (`0` = Off, `1` = Ground snow,
    /// `2` = Snowfall, `3` = Blizzard).
    SetSnow(u8),
    /// Apply a built-in timecycle visual mode by JOAAT hash (`0` = clear / Off).
    SetVisualMode { hash: u32 },
    /// The clock moved on to this hour (0-23) and minute (0-59).
    SetHour(u8),
    /// Set exact clock time (hour, minute).
    SetTime { hour: u8, minute: u8 },
    /// Pause or resume the in-game clock.
    FreezeTime(bool),
    /// Spawn a vehicle by its 64-bit model hash, optionally warping the
    /// player straight into the driver seat.
    SpawnVehicle { hash: u64, warp_in: bool },
    /// Spawn an NPC ped in front of the player by its 64-bit model hash.
    SpawnPed { hash: u64 },
    /// Delete the last NPC ped spawned by the trainer.
    DeleteLastPed,
    /// Give a weapon by its 32-bit weapon hash (with full ammo when applicable),
    /// optionally equipping it straight into the player's hand.
    GiveWeapon { hash: u32, equip: bool },
    /// Cash added to the player's inventory by the game's own reward path.
    AddCash,
    /// Native player invincibility (`ENTITY_EnableInvincibility`) + health safety refill.
    GodMode(bool),
    /// Toggle fortified / golden overhealth (`PED_SetFortifiedHealthState`).
    FortifiedHealth(bool),
    /// Toggle player ped render invisibility (`ENTITY_SetRenderVisibilityFlag`).
    Invisible(bool),
    /// Super jump multiplier preset (`0` = Off, `1` = 2x, `2` = 4x, `3` = 8x).
    SuperJump(u8),
    /// Infinite ammo & bottomless clip for equipped weapons and vehicle weapons.
    InfiniteAmmo(bool),
    /// Infinite stamina: pins the player's sprint/motion stamina on the game's update.
    InfiniteStamina(bool),
    /// Teleport the player (or their current vehicle) to the active map GPS waypoint.
    TeleportWaypoint,
    /// Global game simulation time scale (`f32::to_bits`, e.g. `0.25x` slow-mo to `3.0x` fast-forward).
    SetTimeScale(u32),
    /// Global world Z-gravity (`f32::to_bits`, default `-9.8`, Moon `-1.62`, Zero-G `0.0`, Reverse `+9.8`).
    SetGravity(u32),
    /// Instant full-map Fog-of-War reveal on pause map & minimap.
    RevealMap(bool),
    /// Toggle Free-Cam mode (flies camera independently via camera frame hook).
    FreeCam(bool),
    /// Teleport the player (or active vehicle) to the current Free-Cam position.
    TeleportToFreeCam,
    /// Scan all registered Live Tunable Manager groups and `parStructure` fields.
    RefreshTunables,
    /// Drain and apply queued live tunable edits/resets on the game thread.
    ApplyTunableEdit,
    /// Stream (if needed) and equip a clothing item or full outfit live.
    EquipClothing { hash: u32, is_outfit: bool },
    /// Remove a clothing item or outfit from the player ped.
    RemoveClothing { hash: u32, is_outfit: bool },
    /// Refresh live vehicle, weather, and character clothing catalogs.
    RefreshCatalogs,
}

/// A vehicle discovered live from the game's vehicle metadata store.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VehicleEntry {
    pub hash: u64,
    pub name: String,
    pub make: String,
    pub class_name: String,
}

impl VehicleEntry {
    /// Display label used in the dropdown (`"Vapid Dominator"` or `"Dominator"`).
    pub fn display_label(&self) -> String {
        if self.make.is_empty() || self.name.to_ascii_lowercase().starts_with(&self.make.to_ascii_lowercase()) {
            self.name.clone()
        } else {
            format!("{} {}", self.make, self.name)
        }
    }
}

/// A weapon discovered live from the game's weapon metadata store (`DAT_14a922fc0`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeaponEntry {
    pub hash: u32,
    pub name: String,
    pub category: String,
    pub has_ammo: bool,
}

/// An NPC / ped model discovered live from the game's `CModelInfo` hash table (`MI_TYPE_PED == 6`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PedEntry {
    pub hash: u64,
    pub name: String,
    pub category: String,
}

/// A weather type discovered live from `g_pWeatherTypeTable`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeatherEntry {
    pub index: u32,
    pub hash: u32,
    pub name: String,
}

/// Live weather catalog + current active weather indices.
#[derive(Clone, Debug, Default)]
pub struct WeatherCatalog {
    pub entries: Vec<WeatherEntry>,
    pub current_from: u32,
    pub current_to: u32,
    pub locked: bool,
}

/// A clothing item or full outfit discovered live for the current character.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClothingEntry {
    pub hash: u32,
    pub name: String,
    pub category: String,
    pub category_hash: u32,
    pub is_outfit: bool,
}

/// Live wardrobe catalog for the active player character.
#[derive(Clone, Debug, Default)]
pub struct ClothingCatalog {
    pub bucket: u8,
    pub character_label: String,
    pub outfits: Vec<ClothingEntry>,
    pub items: Vec<ClothingEntry>,
    pub categories: Vec<String>,
}

/// A live typed value inside a RAGE `parStructure` tunable object.
#[derive(Clone, Debug, PartialEq)]
pub enum TunableValue {
    Bool(bool),
    I8(i8),
    U8(u8),
    I16(i16),
    U16(u16),
    I32(i32),
    U32(u32),
    I64(i64),
    U64(u64),
    F32(f32),
    F64(f64),
    Vec2([f32; 2]),
    Vec3([f32; 3]),
    Vec4([f32; 4]),
}

impl TunableValue {
    pub fn type_tag(&self) -> &'static str {
        match self {
            Self::Bool(_) => "BOOL",
            Self::I8(_) => "I8",
            Self::U8(_) => "U8",
            Self::I16(_) => "I16",
            Self::U16(_) => "U16",
            Self::I32(_) => "I32",
            Self::U32(_) => "U32",
            Self::I64(_) => "I64",
            Self::U64(_) => "U64",
            Self::F32(_) => "F32",
            Self::F64(_) => "F64",
            Self::Vec2(_) => "VEC2",
            Self::Vec3(_) => "VEC3",
            Self::Vec4(_) => "VEC4",
        }
    }

    pub fn format_short(&self) -> String {
        match self {
            Self::Bool(v) => if *v { "true" } else { "false" }.to_owned(),
            Self::I8(v) => v.to_string(),
            Self::U8(v) => v.to_string(),
            Self::I16(v) => v.to_string(),
            Self::U16(v) => v.to_string(),
            Self::I32(v) => v.to_string(),
            Self::U32(v) => v.to_string(),
            Self::I64(v) => v.to_string(),
            Self::U64(v) => v.to_string(),
            Self::F32(v) => format!("{v:.3}"),
            Self::F64(v) => format!("{v:.3}"),
            Self::Vec2(v) => format!("({:.2}, {:.2})", v[0], v[1]),
            Self::Vec3(v) => format!("({:.2}, {:.2}, {:.2})", v[0], v[1], v[2]),
            Self::Vec4(v) => format!("({:.2}, {:.2}, {:.2}, {:.2})", v[0], v[1], v[2], v[3]),
        }
    }
}

/// A single reflected field inside a registered Live Tunable Manager object.
#[derive(Clone, Debug)]
pub struct TunableField {
    pub obj_ptr: usize,
    pub obj_index: u16,
    pub obj_hash: u32,
    pub obj_name: String,
    pub struct_hash: u32,
    pub offset: u32,
    pub name_hash: u32,
    pub name: String,
    pub value: TunableValue,
    pub original: TunableValue,
}

impl TunableField {
    pub fn is_modified(&self) -> bool {
        self.value != self.original
    }
}

/// A tunable group registered in `DAT_14875b708` (e.g. `"Wanted Tuning"`, `"Ped Population"`).
#[derive(Clone, Debug)]
pub struct TunableGroup {
    pub name: String,
    pub flag: u32,
    pub object_count: u16,
    pub fields: Vec<TunableField>,
}

/// Queued live edit or reset sent from the Tunables tab to the game thread.
#[derive(Clone, Debug)]
pub enum TunableEdit {
    SetField { obj_ptr: usize, offset: u32, value: TunableValue },
    ResetGroup { group_name: String },
}

impl Cheat {
    /// Each kind of cheat once (parameterized variants carry default values).
    pub const ALL: [Cheat; 47] = [
        Cheat::Heal,
        Cheat::ClearWanted,
        Cheat::WantedUp,
        Cheat::WantedDown,
        Cheat::NeverWanted(false),
        Cheat::UnlockSixStar(false),
        Cheat::RepairVehicle,
        Cheat::VehicleGodMode(false),
        Cheat::NoVehicleTracker(false),
        Cheat::VehicleBoost,
        Cheat::VehicleSuperBrake,
        Cheat::VehicleJump,
        Cheat::FlipVehicle,
        Cheat::DeleteVehicle,
        Cheat::WarpIntoLastVehicle,
        Cheat::NextWeather,
        Cheat::SetWeather { index: 0, lock: false },
        Cheat::ClearWeatherOverride,
        Cheat::ForceLightning(false),
        Cheat::CityBlackout(false),
        Cheat::SetSnow(0),
        Cheat::SetVisualMode { hash: 0 },
        Cheat::SetHour(0),
        Cheat::SetTime { hour: 0, minute: 0 },
        Cheat::FreezeTime(false),
        Cheat::SpawnVehicle { hash: 0, warp_in: false },
        Cheat::SpawnPed { hash: 0 },
        Cheat::DeleteLastPed,
        Cheat::GiveWeapon { hash: 0, equip: false },
        Cheat::AddCash,
        Cheat::GodMode(false),
        Cheat::FortifiedHealth(false),
        Cheat::Invisible(false),
        Cheat::SuperJump(0),
        Cheat::InfiniteAmmo(false),
        Cheat::InfiniteStamina(false),
        Cheat::TeleportWaypoint,
        Cheat::SetTimeScale(0),
        Cheat::SetGravity(0),
        Cheat::RevealMap(false),
        Cheat::FreeCam(false),
        Cheat::TeleportToFreeCam,
        Cheat::RefreshTunables,
        Cheat::ApplyTunableEdit,
        Cheat::EquipClothing { hash: 0, is_outfit: false },
        Cheat::RemoveClothing { hash: 0, is_outfit: false },
        Cheat::RefreshCatalogs,
    ];

    /// The cheat without its value (what availability and outcomes are
    /// kept by).
    pub fn kind(self) -> Cheat {
        match self {
            Cheat::NeverWanted(_) => Cheat::NeverWanted(false),
            Cheat::UnlockSixStar(_) => Cheat::UnlockSixStar(false),
            Cheat::VehicleGodMode(_) => Cheat::VehicleGodMode(false),
            Cheat::NoVehicleTracker(_) => Cheat::NoVehicleTracker(false),
            Cheat::SetWeather { .. } => Cheat::SetWeather { index: 0, lock: false },
            Cheat::ForceLightning(_) => Cheat::ForceLightning(false),
            Cheat::CityBlackout(_) => Cheat::CityBlackout(false),
            Cheat::SetSnow(_) => Cheat::SetSnow(0),
            Cheat::SetVisualMode { .. } => Cheat::SetVisualMode { hash: 0 },
            Cheat::SetHour(_) => Cheat::SetHour(0),
            Cheat::SetTime { .. } => Cheat::SetTime { hour: 0, minute: 0 },
            Cheat::FreezeTime(_) => Cheat::FreezeTime(false),
            Cheat::SpawnVehicle { .. } => Cheat::SpawnVehicle { hash: 0, warp_in: false },
            Cheat::SpawnPed { .. } => Cheat::SpawnPed { hash: 0 },
            Cheat::GiveWeapon { .. } => Cheat::GiveWeapon { hash: 0, equip: false },
            Cheat::GodMode(_) => Cheat::GodMode(false),
            Cheat::FortifiedHealth(_) => Cheat::FortifiedHealth(false),
            Cheat::Invisible(_) => Cheat::Invisible(false),
            Cheat::SuperJump(_) => Cheat::SuperJump(0),
            Cheat::InfiniteAmmo(_) => Cheat::InfiniteAmmo(false),
            Cheat::InfiniteStamina(_) => Cheat::InfiniteStamina(false),
            Cheat::SetTimeScale(_) => Cheat::SetTimeScale(0),
            Cheat::SetGravity(_) => Cheat::SetGravity(0),
            Cheat::RevealMap(_) => Cheat::RevealMap(false),
            Cheat::FreeCam(_) => Cheat::FreeCam(false),
            Cheat::EquipClothing { .. } => Cheat::EquipClothing { hash: 0, is_outfit: false },
            Cheat::RemoveClothing { .. } => Cheat::RemoveClothing { hash: 0, is_outfit: false },
            c => c,
        }
    }

    /// Index of `self.kind()` in [`Cheat::ALL`].
    pub fn kind_index(self) -> usize {
        let k = self.kind();
        Cheat::ALL.iter().position(|&c| c == k).unwrap_or(0)
    }

    /// What the menu calls it.
    pub fn label(self) -> &'static str {
        match self {
            Cheat::Heal => "Heal",
            Cheat::ClearWanted => "Clear wanted level",
            Cheat::WantedUp => "Wanted level +1",
            Cheat::WantedDown => "Wanted level −1",
            Cheat::NeverWanted(_) => "Never wanted",
            Cheat::UnlockSixStar(_) => "6-Star max wanted",
            Cheat::RepairVehicle => "Repair vehicle",
            Cheat::VehicleGodMode(_) => "Vehicle god mode",
            Cheat::NoVehicleTracker(_) => "No vehicle tracker",
            Cheat::VehicleBoost => "Vehicle rocket boost",
            Cheat::VehicleSuperBrake => "Vehicle super brake",
            Cheat::VehicleJump => "Vehicle jump",
            Cheat::FlipVehicle => "Flip vehicle upright",
            Cheat::DeleteVehicle => "Delete vehicle",
            Cheat::WarpIntoLastVehicle => "Enter last vehicle",
            Cheat::NextWeather => "Next weather",
            Cheat::SetWeather { .. } => "Set weather",
            Cheat::ClearWeatherOverride => "Clear weather lock",
            Cheat::ForceLightning(true) => "Lightning strike",
            Cheat::ForceLightning(false) => "Lightning flash",
            Cheat::CityBlackout(_) => "City blackout",
            Cheat::SetSnow(_) => "Snow weather",
            Cheat::SetVisualMode { .. } => "Visual cheat mode",
            Cheat::SetHour(_) => "Time of day",
            Cheat::SetTime { .. } => "Set clock time",
            Cheat::FreezeTime(_) => "Freeze time",
            Cheat::SpawnVehicle { .. } => "Spawn vehicle",
            Cheat::SpawnPed { .. } => "Spawn NPC ped",
            Cheat::DeleteLastPed => "Delete last NPC",
            Cheat::GiveWeapon { .. } => "Give weapon",
            Cheat::AddCash => "Add cash",
            Cheat::GodMode(_) => "God mode",
            Cheat::FortifiedHealth(_) => "Fortified overhealth",
            Cheat::Invisible(_) => "Player invisibility",
            Cheat::SuperJump(_) => "Super jump",
            Cheat::InfiniteAmmo(_) => "Infinite ammo",
            Cheat::InfiniteStamina(_) => "Infinite stamina",
            Cheat::TeleportWaypoint => "Teleport to waypoint",
            Cheat::SetTimeScale(_) => "Time scale",
            Cheat::SetGravity(_) => "World gravity",
            Cheat::RevealMap(_) => "Reveal full map",
            Cheat::FreeCam(_) => "Free-Cam",
            Cheat::TeleportToFreeCam => "Teleport to Free-Cam",
            Cheat::RefreshTunables => "Refresh tunables",
            Cheat::ApplyTunableEdit => "Edit tunable",
            Cheat::EquipClothing { is_outfit: true, .. } => "Equip outfit",
            Cheat::EquipClothing { is_outfit: false, .. } => "Equip clothing",
            Cheat::RemoveClothing { is_outfit: true, .. } => "Remove outfit",
            Cheat::RemoveClothing { is_outfit: false, .. } => "Remove clothing",
            Cheat::RefreshCatalogs => "Refresh catalogs",
        }
    }
}

/// What the HLE side said of each cheat (whether the game's functions are
/// the ones expected), and what came of the ones asked for.
#[derive(Clone, Debug, Default)]
pub(crate) struct Cheats {
    /// `None`: not checked yet.
    pub(crate) each: Option<Vec<(Cheat, Result<(), String>)>>,
    /// The last outcome of each cheat asked for, and when.
    pub(crate) done: Vec<(Cheat, Outcome, String, Instant)>,
}

static CHEATS: Mutex<Cheats> = Mutex::new(Cheats { each: None, done: Vec::new() });
/// The cheats asked for and not taken yet, oldest first, with when.
static CHEAT_QUEUE: Mutex<std::collections::VecDeque<(Cheat, Instant)>> = Mutex::new(std::collections::VecDeque::new());
static CHEAT_PENDING: AtomicBool = AtomicBool::new(false);
/// A function of the HLE side's that may take waiting cheats on the title's
/// thread ([`title_thread_point`]).
static CHEAT_THREAD_POINT: std::sync::OnceLock<fn()> = std::sync::OnceLock::new();
/// Whether the HLE side wants [`title_thread_point`] even with no cheat
/// waiting (god mode / never wanted / vehicle god mode / catalog discovery).
static CHEAT_TICKING: AtomicBool = AtomicBool::new(false);
/// Live toggle states reported back by the HLE side.
static GOD_MODE: AtomicBool = AtomicBool::new(false);
static FORTIFIED_HEALTH: AtomicBool = AtomicBool::new(false);
static INVISIBLE: AtomicBool = AtomicBool::new(false);
static SUPER_JUMP: AtomicU8 = AtomicU8::new(0);
static NEVER_WANTED: AtomicBool = AtomicBool::new(false);
static SIX_STAR_UNLOCK: AtomicBool = AtomicBool::new(false);
static VEHICLE_GOD_MODE: AtomicBool = AtomicBool::new(false);
static NO_VEHICLE_TRACKER: AtomicBool = AtomicBool::new(false);
static FREEZE_TIME: AtomicBool = AtomicBool::new(false);
static SNOW_MODE: AtomicU8 = AtomicU8::new(0);
static CITY_BLACKOUT: AtomicBool = AtomicBool::new(false);
static VISUAL_MODE_HASH: AtomicU32 = AtomicU32::new(0);
static INFINITE_AMMO: AtomicBool = AtomicBool::new(false);
static INFINITE_STAMINA: AtomicBool = AtomicBool::new(false);
static TIME_SCALE_BITS: AtomicU32 = AtomicU32::new(1.0_f32.to_bits());
static GRAVITY_BITS: AtomicU32 = AtomicU32::new((-9.8_f32).to_bits());
static REVEAL_MAP: AtomicBool = AtomicBool::new(false);
static CAMERA_HOOKED: AtomicBool = AtomicBool::new(false);
static CAMERA_NATIVE_FOV: AtomicU32 = AtomicU32::new(0.0_f32.to_bits());
static CAMERA_FOV_OVERRIDE: AtomicU32 = AtomicU32::new(0.0_f32.to_bits());
static FREECAM_ON: AtomicBool = AtomicBool::new(false);
static FREECAM_FREEZE_PLAYER: AtomicBool = AtomicBool::new(true);
static FREECAM_SPEED: AtomicU32 = AtomicU32::new(18.0_f32.to_bits());
static FREECAM_POS: Mutex<[f32; 3]> = Mutex::new([0.0; 3]);
static MENU_OPEN: AtomicBool = AtomicBool::new(false);
/// Live Tunable Manager snapshot and queued edits.
static TUNABLE_GROUPS: Mutex<Vec<TunableGroup>> = Mutex::new(Vec::new());
static TUNABLE_EDITS: Mutex<Vec<TunableEdit>> = Mutex::new(Vec::new());
static TUNABLE_CUSTOM_NAMES: std::sync::OnceLock<Mutex<std::collections::HashMap<u32, String>>> = std::sync::OnceLock::new();
/// Live game catalogs discovered on the game thread.
static VEHICLE_CATALOG: Mutex<Vec<VehicleEntry>> = Mutex::new(Vec::new());
static PED_CATALOG: Mutex<Vec<PedEntry>> = Mutex::new(Vec::new());
static WEAPON_CATALOG: Mutex<Vec<WeaponEntry>> = Mutex::new(Vec::new());
static WEATHER_CATALOG: Mutex<WeatherCatalog> = Mutex::new(WeatherCatalog {
    entries: Vec::new(),
    current_from: 0,
    current_to: 0,
    locked: false,
});
static CLOTHING_CATALOG: Mutex<ClothingCatalog> = Mutex::new(ClothingCatalog {
    bucket: 0,
    character_label: String::new(),
    outfits: Vec::new(),
    items: Vec::new(),
    categories: Vec::new(),
});
/// At most this many cheats wait (more clicks while the game is busy are
/// refused, not stacked).
const CHEAT_QUEUE_MAX: usize = 8;

/// Sets what [`title_thread_point`] runs while a cheat waits.
pub fn set_cheat_thread_point(f: fn()) {
    let _ = CHEAT_THREAD_POINT.set(f);
}

/// Whether [`title_thread_point`] calls the HLE side's function on every
/// call of the title's, not only while a cheat waits.
pub fn set_cheat_ticking(on: bool) {
    CHEAT_TICKING.store(on, Relaxed);
}

/// God mode is on or off now (the HLE side made it so).
pub fn set_god_mode(on: bool) {
    GOD_MODE.store(on, Relaxed);
}

/// Whether god mode is on.
pub fn god_mode() -> bool {
    GOD_MODE.load(Relaxed)
}

pub fn set_fortified_health(on: bool) {
    FORTIFIED_HEALTH.store(on, Relaxed);
}

pub fn fortified_health() -> bool {
    FORTIFIED_HEALTH.load(Relaxed)
}

pub fn set_invisible(on: bool) {
    INVISIBLE.store(on, Relaxed);
}

pub fn invisible() -> bool {
    INVISIBLE.load(Relaxed)
}

pub fn set_super_jump(level: u8) {
    SUPER_JUMP.store(level.min(3), Relaxed);
}

pub fn super_jump() -> u8 {
    SUPER_JUMP.load(Relaxed)
}

pub fn set_never_wanted(on: bool) {
    NEVER_WANTED.store(on, Relaxed);
}

pub fn never_wanted() -> bool {
    NEVER_WANTED.load(Relaxed)
}

pub fn set_six_star_unlock(on: bool) {
    SIX_STAR_UNLOCK.store(on, Relaxed);
}

pub fn six_star_unlock() -> bool {
    SIX_STAR_UNLOCK.load(Relaxed)
}

pub fn set_vehicle_god_mode(on: bool) {
    VEHICLE_GOD_MODE.store(on, Relaxed);
}

pub fn vehicle_god_mode() -> bool {
    VEHICLE_GOD_MODE.load(Relaxed)
}

pub fn set_no_vehicle_tracker(on: bool) {
    NO_VEHICLE_TRACKER.store(on, Relaxed);
}

pub fn no_vehicle_tracker() -> bool {
    NO_VEHICLE_TRACKER.load(Relaxed)
}

pub fn set_freeze_time(on: bool) {
    FREEZE_TIME.store(on, Relaxed);
}

pub fn freeze_time() -> bool {
    FREEZE_TIME.load(Relaxed)
}

pub fn set_snow_mode(mode: u8) {
    SNOW_MODE.store(mode.min(3), Relaxed);
}

pub fn snow_mode() -> u8 {
    SNOW_MODE.load(Relaxed)
}

pub fn set_city_blackout(on: bool) {
    CITY_BLACKOUT.store(on, Relaxed);
}

pub fn city_blackout() -> bool {
    CITY_BLACKOUT.load(Relaxed)
}

pub fn set_visual_mode_hash(hash: u32) {
    VISUAL_MODE_HASH.store(hash, Relaxed);
}

pub fn visual_mode_hash() -> u32 {
    VISUAL_MODE_HASH.load(Relaxed)
}

pub fn set_infinite_ammo(on: bool) {
    INFINITE_AMMO.store(on, Relaxed);
}

pub fn infinite_ammo() -> bool {
    INFINITE_AMMO.load(Relaxed)
}

pub fn set_infinite_stamina(on: bool) {
    INFINITE_STAMINA.store(on, Relaxed);
}

pub fn infinite_stamina() -> bool {
    INFINITE_STAMINA.load(Relaxed)
}

pub fn set_time_scale(scale: f32) {
    TIME_SCALE_BITS.store(scale.to_bits(), Relaxed);
}

pub fn time_scale() -> f32 {
    f32::from_bits(TIME_SCALE_BITS.load(Relaxed))
}

pub fn set_gravity(gz: f32) {
    GRAVITY_BITS.store(gz.to_bits(), Relaxed);
}

pub fn gravity() -> f32 {
    f32::from_bits(GRAVITY_BITS.load(Relaxed))
}

pub fn set_reveal_map(on: bool) {
    REVEAL_MAP.store(on, Relaxed);
}

pub fn reveal_map() -> bool {
    REVEAL_MAP.load(Relaxed)
}

pub fn set_camera_hooked(on: bool) {
    CAMERA_HOOKED.store(on, Relaxed);
}

pub fn camera_hooked() -> bool {
    CAMERA_HOOKED.load(Relaxed)
}

/// Whether `VICTORY_MENU_PASSTHROUGH` ("Move: ON") is enabled.
pub fn menu_passthrough() -> bool {
    crate::live::MENU_PASSTHROUGH.get()
}

pub fn set_camera_native_fov(fov: f32) {
    CAMERA_NATIVE_FOV.store(fov.to_bits(), Relaxed);
}

pub fn camera_native_fov() -> f32 {
    f32::from_bits(CAMERA_NATIVE_FOV.load(Relaxed))
}

/// `0.0` disables the override (game's native FOV is used); otherwise degrees (`25..=120`).
pub fn set_camera_fov_override(fov: f32) {
    let clamped = if fov <= 0.0 || !fov.is_finite() { 0.0 } else { fov.clamp(25.0, 120.0) };
    CAMERA_FOV_OVERRIDE.store(clamped.to_bits(), Relaxed);
}

pub fn camera_fov_override() -> f32 {
    f32::from_bits(CAMERA_FOV_OVERRIDE.load(Relaxed))
}

pub fn set_freecam_enabled(on: bool) {
    FREECAM_ON.store(on, Relaxed);
}

pub fn freecam_enabled() -> bool {
    FREECAM_ON.load(Relaxed)
}

pub fn set_freecam_freeze_player(on: bool) {
    FREECAM_FREEZE_PLAYER.store(on, Relaxed);
}

pub fn freecam_freeze_player() -> bool {
    FREECAM_FREEZE_PLAYER.load(Relaxed)
}

pub fn set_freecam_speed(mps: f32) {
    let clamped = if mps.is_finite() { mps.clamp(1.0, 200.0) } else { 18.0 };
    FREECAM_SPEED.store(clamped.to_bits(), Relaxed);
}

pub fn freecam_speed() -> f32 {
    f32::from_bits(FREECAM_SPEED.load(Relaxed))
}

pub fn set_freecam_pos(pos: [f32; 3]) {
    *FREECAM_POS.lock().unwrap_or_else(|e| e.into_inner()) = pos;
}

pub fn freecam_pos() -> [f32; 3] {
    *FREECAM_POS.lock().unwrap_or_else(|e| e.into_inner())
}

pub fn set_menu_open(open: bool) {
    MENU_OPEN.store(open, Relaxed);
}

pub fn menu_open() -> bool {
    MENU_OPEN.load(Relaxed)
}

/// Publishes the live Tunable Manager groups discovered on the game thread.
pub fn publish_tunables(groups: Vec<TunableGroup>) {
    *TUNABLE_GROUPS.lock().unwrap_or_else(|e| e.into_inner()) = groups;
}

pub fn tunables() -> Vec<TunableGroup> {
    TUNABLE_GROUPS.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Queues a live tunable field edit (or group reset) and asks the game thread to apply it.
pub fn request_tunable_edit(edit: TunableEdit) {
    {
        let mut q = TUNABLE_EDITS.lock().unwrap_or_else(|e| e.into_inner());
        // Coalesce repeated edits to the exact same field while dragging a slider.
        if let TunableEdit::SetField { obj_ptr, offset, .. } = &edit {
            q.retain(|e| !matches!(e, TunableEdit::SetField { obj_ptr: p, offset: o, .. } if p == obj_ptr && o == offset));
        }
        q.push(edit);
    }
    request_cheat(Cheat::ApplyTunableEdit);
}

/// Drains all queued live tunable edits on the game thread.
pub fn take_tunable_edits() -> Vec<TunableEdit> {
    let mut q = TUNABLE_EDITS.lock().unwrap_or_else(|e| e.into_inner());
    std::mem::take(&mut *q)
}

/// Standard RAGE case-insensitive JOAAT-32 (`atStringHash`).
pub fn joaat_lower(s: &str) -> u32 {
    let mut h = 0u32;
    for b in s.bytes() {
        let c = match b {
            b'A'..=b'Z' => b + 32,
            b'\\' => b'/',
            _ => b,
        };
        h = h.wrapping_add(u32::from(c));
        h = h.wrapping_add(h << 10);
        h ^= h >> 6;
    }
    h = h.wrapping_add(h << 3);
    h ^= h >> 11;
    h.wrapping_add(h << 15)
}

/// RAGE case-sensitive signed-char JOAAT-32 (`atLiteralStringHash` / `parMember` names).
pub fn joaat_literal(s: &str) -> u32 {
    let mut h = 0u32;
    for b in s.bytes() {
        h = h.wrapping_add((b as i8) as i32 as u32);
        h = h.wrapping_add(h << 10);
        h ^= h >> 6;
    }
    h = h.wrapping_add(h << 3);
    h ^= h >> 11;
    h.wrapping_add(h << 15)
}

/// Path to the user's persistent tunable field name dictionary (`%LOCALAPPDATA%\revictory\tunable_names.txt`).
pub fn tunable_names_path() -> Option<std::path::PathBuf> {
    Some(std::path::PathBuf::from(std::env::var_os("LOCALAPPDATA")?).join("revictory").join("tunable_names.txt"))
}

fn parse_tunable_names_text(text: &str, out: &mut std::collections::HashMap<u32, String>) {
    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with("//") {
            continue;
        }
        if let Some((lhs, rhs)) = line.split_once('=') {
            let lhs = lhs.trim();
            let val = rhs.trim();
            if val.is_empty() {
                continue;
            }
            let parsed = lhs
                .strip_prefix("0x")
                .or_else(|| lhs.strip_prefix("0X"))
                .and_then(|hex| u32::from_str_radix(hex, 16).ok())
                .or_else(|| lhs.parse::<u32>().ok());
            if let Some(hash) = parsed {
                out.insert(hash, val.to_owned());
            } else {
                out.insert(joaat_literal(lhs), val.to_owned());
                out.entry(joaat_lower(lhs)).or_insert_with(|| val.to_owned());
            }
        } else {
            // Plain wordlist entry: hash with both literal (case-sensitive) and lower JOAAT.
            out.insert(joaat_literal(line), line.to_owned());
            out.entry(joaat_lower(line)).or_insert_with(|| line.to_owned());
        }
    }
}

fn custom_names_lock() -> &'static Mutex<std::collections::HashMap<u32, String>> {
    TUNABLE_CUSTOM_NAMES.get_or_init(|| {
        let mut map = std::collections::HashMap::new();
        if let Some(path) = tunable_names_path()
            && let Ok(text) = std::fs::read_to_string(&path)
        {
            parse_tunable_names_text(&text, &mut map);
        }
        Mutex::new(map)
    })
}

/// Reloads `tunable_names.txt` (picking up any externally added wordlist lines)
/// and returns a snapshot of all custom hash -> name mappings.
pub fn reload_custom_tunable_names() -> std::collections::HashMap<u32, String> {
    let mut map = custom_names_lock().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(path) = tunable_names_path()
        && let Ok(text) = std::fs::read_to_string(&path)
    {
        parse_tunable_names_text(&text, &mut map);
    }
    map.clone()
}

/// Saves a custom label for `hash` to `%LOCALAPPDATA%\revictory\tunable_names.txt`
/// and updates all matching fields in the live tunable list immediately.
pub fn set_custom_tunable_name(hash: u32, label: String) {
    let trimmed = label.trim().to_owned();
    {
        let mut map = custom_names_lock().lock().unwrap_or_else(|e| e.into_inner());
        if trimmed.is_empty() {
            map.remove(&hash);
        } else {
            map.insert(hash, trimmed.clone());
        }
    }
    // Immediately update live published snapshot so the UI reflects the new name at once.
    {
        let mut groups = TUNABLE_GROUPS.lock().unwrap_or_else(|e| e.into_inner());
        for g in groups.iter_mut() {
            for f in g.fields.iter_mut() {
                if f.name_hash == hash {
                    f.name = trimmed.clone();
                }
                if f.obj_hash == hash || f.struct_hash == hash {
                    f.obj_name = trimmed.clone();
                }
            }
        }
    }
    // Persist explicit `0xhash=Label` entry to `tunable_names.txt`, preserving all other lines.
    if let Some(path) = tunable_names_path() {
        let key = format!("{hash:#010x}");
        let old = std::fs::read_to_string(&path).unwrap_or_default();
        let mut lines: Vec<String> = old
            .lines()
            .filter(|l| {
                l.split_once('=')
                    .is_none_or(|(k, _)| !k.trim().eq_ignore_ascii_case(&key))
            })
            .map(str::to_owned)
            .collect();
        if !trimmed.is_empty() {
            lines.push(format!("{key}={trimmed}"));
        }
        if let Some(dir) = path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        if let Err(e) = std::fs::write(&path, lines.join("\n") + "\n") {
            tracing::warn!(error = %e, path = %path.display(), "tunables: could not save tunable_names.txt");
        }
    }
}

/// Publishes the live vehicle list discovered from the game's metadata store.
pub fn publish_vehicles(entries: Vec<VehicleEntry>) {
    *VEHICLE_CATALOG.lock().unwrap_or_else(|e| e.into_inner()) = entries;
}

pub fn vehicles() -> Vec<VehicleEntry> {
    VEHICLE_CATALOG.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Publishes the live NPC / ped model list discovered from `CModelInfo`.
pub fn publish_peds(entries: Vec<PedEntry>) {
    *PED_CATALOG.lock().unwrap_or_else(|e| e.into_inner()) = entries;
}

pub fn peds() -> Vec<PedEntry> {
    PED_CATALOG.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Publishes the live weapon list discovered from the game's weapon metadata store.
pub fn publish_weapons(entries: Vec<WeaponEntry>) {
    *WEAPON_CATALOG.lock().unwrap_or_else(|e| e.into_inner()) = entries;
}

pub fn weapons() -> Vec<WeaponEntry> {
    WEAPON_CATALOG.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Publishes the live weather list and active indices.
pub fn publish_weathers(entries: Vec<WeatherEntry>, current_from: u32, current_to: u32, locked: bool) {
    *WEATHER_CATALOG.lock().unwrap_or_else(|e| e.into_inner()) = WeatherCatalog {
        entries,
        current_from,
        current_to,
        locked,
    };
}

pub fn weathers() -> WeatherCatalog {
    WEATHER_CATALOG.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Publishes the live outfits and clothing items for the current character.
pub fn publish_clothing(catalog: ClothingCatalog) {
    *CLOTHING_CATALOG.lock().unwrap_or_else(|e| e.into_inner()) = catalog;
}

pub fn clothing() -> ClothingCatalog {
    CLOTHING_CATALOG.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Whether the Cheats tab is on (`VICTORY_CHEATS`, else the menu's saved
/// choice; off by default).
pub fn cheats_enabled() -> bool {
    crate::live::CHEATS.get()
}

/// Whether each cheat can be made (`Err`: why not, shown in the menu).
pub fn publish_cheats(each: Vec<(Cheat, Result<(), String>)>) {
    CHEATS.lock().unwrap_or_else(|e| e.into_inner()).each = Some(each);
}

pub(crate) fn cheats() -> Cheats {
    CHEATS.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// What the menu was told of `cheat` last.
pub fn last_cheat_outcome(cheat: Cheat) -> Option<(Outcome, String)> {
    cheats().done.iter().find(|d| d.0.kind() == cheat.kind()).map(|d| (d.1, d.2.clone()))
}

/// What came of a cheat asked for, for the menu (and the log, by the
/// caller).
pub fn cheat_outcome(cheat: Cheat, outcome: Outcome, text: String) {
    let mut cheats = CHEATS.lock().unwrap_or_else(|e| e.into_inner());
    cheats.done.retain(|d| d.0.kind() != cheat.kind());
    cheats.done.push((cheat, outcome, text, Instant::now()));
}

/// The menu asks for `cheat` (a click). Refused when the tab is off, when
/// the HLE side said it cannot be made, or when too many wait.
pub(crate) fn request_cheat(cheat: Cheat) {
    let refused = |why: &str| cheat_outcome(cheat, Outcome::Refused, why.to_owned());
    if !cheats_enabled() {
        return refused("Cheats are off (Switches, Overlay, Cheats tab).");
    }
    match cheats().each.as_ref().and_then(|each| each.iter().find(|e| e.0 == cheat.kind()).map(|e| e.1.clone())) {
        Some(Ok(())) => {}
        Some(Err(why)) => return refused(&why),
        None => return refused("Not checked yet: the game's code is compared once it is loaded."),
    }
    let mut queue = CHEAT_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    // A second click on the same kind replaces the value (another hour).
    if let Some(waiting) = queue.iter_mut().find(|q| q.0.kind() == cheat.kind()) {
        waiting.0 = cheat;
        return;
    }
    if queue.len() >= CHEAT_QUEUE_MAX {
        drop(queue);
        return refused("The game has not taken the last ones yet; try again in a moment.");
    }
    queue.push_back((cheat, Instant::now()));
    CHEAT_PENDING.store(true, Relaxed);
    drop(queue);
    tracing::info!(cheat = cheat.label(), "menu: cheat asked for (made by the game's own functions on its update)");
    cheat_outcome(cheat, Outcome::Waiting, "Asked; waiting for one of the game's threads.".to_owned());
}

/// Whether a cheat waits (one load: the title's threads ask often).
#[inline]
pub fn cheats_pending() -> bool {
    CHEAT_PENDING.load(Relaxed)
}

/// Whether the HLE side wants a call on one of the title's threads: a
/// cheat waits, or god mode is on (two atomic loads: the title's
/// task-queue hook asks on every call).
#[inline]
pub fn cheat_wants_thread() -> bool {
    CHEAT_PENDING.load(Relaxed) || CHEAT_TICKING.load(Relaxed)
}

/// How long the oldest waiting cheat has waited.
pub fn cheat_request_age() -> Option<std::time::Duration> {
    CHEAT_QUEUE.lock().unwrap_or_else(|e| e.into_inner()).front().map(|q| q.1.elapsed())
}

/// The oldest cheat asked for, once.
pub fn take_cheat_request() -> Option<Cheat> {
    let mut queue = CHEAT_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    let taken = queue.pop_front().map(|q| q.0);
    if queue.is_empty() {
        CHEAT_PENDING.store(false, Relaxed);
    }
    taken
}

/// The cheats that wait, each said refused with `why` (the tab was turned
/// off before the game took them).
pub fn drop_cheat_requests(why: &str) {
    while let Some(cheat) = take_cheat_request() {
        cheat_outcome(cheat, Outcome::Refused, why.to_owned());
    }
}

pub(crate) fn title_settings() -> Option<TitleSettings> {
    TITLE.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// The menu asks for these levels (name, value) and forces immediate apply on
/// the title's next frame/input callback if the game's settings update is idle.
pub(crate) fn request_title_settings(changes: Vec<(&'static str, u32)>) {
    tracing::info!(?changes, "menu: the title's quality levels asked for (force apply enabled)");
    *REQUEST.lock().unwrap_or_else(|e| e.into_inner()) = Some(changes);
    *ASKED.lock().unwrap_or_else(|e| e.into_inner()) = Some(Instant::now());
    FORCE.store(true, Relaxed);
    PENDING.store(true, Relaxed);
    title_settings_outcome(Outcome::Waiting, "Applying on the game's next frame...".to_owned());
}

/// The menu's "Force apply": the waiting change may be made at the next
/// call of the title's into our layer on any of its threads (its frame
/// wait, its input reading), not only on the thread its settings update
/// last ran on. In the game that update runs while loading only, and that
/// thread never calls into ours afterwards: a change waited for ever.
static FORCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The menu forces the waiting change ([`FORCE`]).
pub(crate) fn force_title_settings() {
    if PENDING.load(Relaxed) {
        tracing::info!("menu: the waiting change of the title's quality levels is forced (made at the title's next call into ours, on its frame or input thread)");
        FORCE.store(true, Relaxed);
        title_settings_outcome(Outcome::Waiting, "Forced; making it at the game's next frame.".to_owned());
    }
}

/// Whether the waiting change is forced ([`FORCE`]).
pub fn title_settings_forced() -> bool {
    FORCE.load(Relaxed)
}

/// Whether a change waits (one load: the title's settings update asks
/// every frame).
#[inline]
pub fn title_settings_pending() -> bool {
    PENDING.load(Relaxed)
}

/// Callback notified when the live Vignette or Depth of Field switches change
/// in the menu (`(vignette_on, dof_on)`).
static POSTFX_CB: std::sync::OnceLock<fn(bool, bool)> = std::sync::OnceLock::new();

/// Registers the PostFX live toggle callback and returns the initial
/// `(vignette, dof)` states from `VICTORY_VIGNETTE` / `VICTORY_DOF` or
/// `overlay.txt`.
pub fn set_postfx_callback(cb: fn(bool, bool)) -> (bool, bool) {
    let _ = POSTFX_CB.set(cb);
    let state = (crate::live::VIGNETTE.get(), crate::live::DOF.get());
    cb(state.0, state.1);
    state
}

/// Notifies the registered PostFX callback of updated `(vignette, dof)` states.
pub(crate) fn notify_postfx(vignette: bool, dof: bool) {
    if let Some(cb) = POSTFX_CB.get() {
        cb(vignette, dof);
    }
}

/// The change asked for, once.
pub fn take_title_settings_request() -> Option<Vec<(&'static str, u32)>> {
    if !PENDING.swap(false, Relaxed) {
        return None;
    }
    FORCE.store(false, Relaxed);
    *ASKED.lock().unwrap_or_else(|e| e.into_inner()) = None;
    REQUEST.lock().unwrap_or_else(|e| e.into_inner()).take()
}

/// Live vehicle telemetry sampled on the game's simulation thread while the
/// overlay's Vehicle Speedometer toggle is enabled.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct VehicleTelemetry {
    /// True only while the local player ped is currently seated in a vehicle.
    pub in_vehicle: bool,
    /// 3D speed magnitude in meters per second (`m/s`).
    pub speed_mps: f32,
    /// Signed velocity projected onto the vehicle's forward axis (`m/s`).
    pub forward_speed_mps: f32,
    /// True if the vehicle has an engine telemetry block with valid redline RPM.
    pub has_rpm: bool,
    /// Current engine speed in revolutions per minute (e.g. `850..8500`).
    pub rpm: f32,
    /// Engine redline / max RPM (e.g. `7200`).
    pub redline_rpm: f32,
    /// Engine idle RPM (e.g. `800`).
    pub idle_rpm: f32,
    /// Normalized RPM relative to redline (`0.0..=1.0`).
    pub rpm_frac: f32,
    /// True if the vehicle has a transmission component with gears.
    pub has_gear: bool,
    /// Current gear: `-1` = Reverse (`R`), `0` = Neutral (`N`), `1..=N` = Forward.
    pub gear: i16,
    /// Top forward gear count (e.g. `5`, `6`, `7`, `8`).
    pub max_gear: u16,
    /// Throttle input magnitude (`0.0..=1.0`).
    pub throttle: f32,
    /// Brake pedal input (`0.0..=1.0`).
    pub brake: f32,
    /// Handbrake / e-brake engaged.
    pub handbrake: bool,
    /// Steering angle (`-1.0..=1.0`, left to right).
    pub steering: f32,
    /// Normalized vehicle health (`0.0..=1.0`, `1.0` = undamaged).
    pub health_frac: f32,
    /// True when the engine is currently running.
    pub engine_on: bool,
    /// Localized vehicle display name (make + model when available).
    pub vehicle_name: String,
}

static SPEEDO_ENABLED: AtomicBool = AtomicBool::new(false);
static SPEEDO_IN_VEHICLE: AtomicBool = AtomicBool::new(false);
static VEHICLE_TELEMETRY_SEQ: AtomicU64 = AtomicU64::new(0);
static VEHICLE_TELEMETRY: Mutex<VehicleTelemetry> = Mutex::new(VehicleTelemetry {
    in_vehicle: false,
    speed_mps: 0.0,
    forward_speed_mps: 0.0,
    has_rpm: false,
    rpm: 0.0,
    redline_rpm: 0.0,
    idle_rpm: 0.0,
    rpm_frac: 0.0,
    has_gear: false,
    gear: 0,
    max_gear: 0,
    throttle: 0.0,
    brake: 0.0,
    handbrake: false,
    steering: 0.0,
    health_frac: 1.0,
    engine_on: false,
    vehicle_name: String::new(),
});
static SPEEDO_THREAD_POINT: std::sync::OnceLock<fn()> = std::sync::OnceLock::new();

/// Sets the HLE sampler invoked from [`title_thread_point`] when the
/// Vehicle Speedometer toggle is enabled.
pub fn set_speedo_thread_point(f: fn()) {
    let _ = SPEEDO_THREAD_POINT.set(f);
}

/// Whether the user has enabled the Vehicle Speedometer HUD in the F1 menu.
#[inline]
pub fn speedo_enabled() -> bool {
    SPEEDO_ENABLED.load(Relaxed)
}

/// Updates whether the Vehicle Speedometer HUD is enabled. Turning it off
/// clears any stale vehicle telemetry immediately.
pub(crate) fn set_speedo_enabled(enabled: bool) {
    let prev = SPEEDO_ENABLED.swap(enabled, Relaxed);
    if prev && !enabled {
        SPEEDO_IN_VEHICLE.store(false, Relaxed);
        *VEHICLE_TELEMETRY.lock().unwrap_or_else(|e| e.into_inner()) = VehicleTelemetry::default();
        VEHICLE_TELEMETRY_SEQ.fetch_add(1, Relaxed);
    }
}

/// Fast lock-free check for whether the speedometer is both enabled and has
/// live in-vehicle telemetry to render this frame.
#[inline]
pub(crate) fn speedo_active() -> bool {
    SPEEDO_ENABLED.load(Relaxed) && SPEEDO_IN_VEHICLE.load(Relaxed)
}

/// Monotonic sequence counter bumped every time new vehicle telemetry arrives.
#[inline]
pub(crate) fn vehicle_telemetry_seq() -> u64 {
    VEHICLE_TELEMETRY_SEQ.load(Relaxed)
}

/// Publishes a fresh vehicle telemetry sample from the HLE simulation thread.
pub fn publish_vehicle_telemetry(telemetry: VehicleTelemetry) {
    SPEEDO_IN_VEHICLE.store(telemetry.in_vehicle, Relaxed);
    *VEHICLE_TELEMETRY.lock().unwrap_or_else(|e| e.into_inner()) = telemetry;
    VEHICLE_TELEMETRY_SEQ.fetch_add(1, Relaxed);
}

/// Snapshot of the latest vehicle telemetry for the overlay renderer.
pub(crate) fn vehicle_telemetry() -> VehicleTelemetry {
    VEHICLE_TELEMETRY.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_section_is_replaced() {
        publish("test section", vec![("a".into(), "1".into())]);
        publish("test section", vec![("b".into(), "2".into())]);
        let all = sections();
        let found: Vec<_> = all.iter().filter(|s| s.0 == "test section").collect();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].2, vec![("b".to_string(), "2".to_string())]);
    }

    #[test]
    fn a_request_is_taken_once() {
        request_title_settings(vec![("localShadowQuality", 2)]);
        request_title_settings(vec![("localShadowQuality", 3)]);
        assert!(title_settings_pending());
        assert_eq!(take_title_settings_request(), Some(vec![("localShadowQuality", 3)]));
        assert_eq!(take_title_settings_request(), None);
        // (One test: the request is shared.) Forcing needs a waiting
        // change, and taking it ends the force.
        force_title_settings();
        assert!(!title_settings_forced());
        request_title_settings(vec![("hairQuality", 1)]);
        force_title_settings();
        assert!(title_settings_forced());
        assert_eq!(take_title_settings_request(), Some(vec![("hairQuality", 1)]));
        assert!(!title_settings_forced());
    }

    use super::last_cheat_outcome as last_outcome;

    /// (One test: the queue is shared.) A click is refused while the tab is
    /// off, before the HLE side checked the game's code, and for a cheat it
    /// said cannot be made; otherwise it waits once (a second click on the
    /// same is not stacked) and is taken once, oldest first; at most
    /// `CHEAT_QUEUE_MAX` wait; turning the tab off refuses what waits.
    #[test]
    fn a_cheat_is_asked_for_once_and_only_when_it_can_be() {
        for (i, c) in Cheat::ALL.iter().enumerate() {
            assert_eq!(c.kind(), *c);
            assert_eq!(c.kind_index(), i);
        }
        assert_eq!(Cheat::SetHour(7).kind(), Cheat::SetHour(0));
        assert_eq!(Cheat::SpawnVehicle { hash: 0x1234, warp_in: true }.kind(), Cheat::SpawnVehicle { hash: 0, warp_in: false });
        assert_eq!(Cheat::GiveWeapon { hash: 0x5678, equip: true }.kind(), Cheat::GiveWeapon { hash: 0, equip: false });
        assert_eq!(Cheat::GodMode(true).kind(), Cheat::GodMode(false));
        assert_eq!(Cheat::FortifiedHealth(true).kind(), Cheat::FortifiedHealth(false));
        assert_eq!(Cheat::Invisible(true).kind(), Cheat::Invisible(false));
        assert_eq!(Cheat::SuperJump(3).kind(), Cheat::SuperJump(0));
        assert_eq!(Cheat::UnlockSixStar(true).kind(), Cheat::UnlockSixStar(false));
        assert_eq!(Cheat::ForceLightning(true).kind(), Cheat::ForceLightning(false));
        assert_eq!(Cheat::CityBlackout(true).kind(), Cheat::CityBlackout(false));
        assert_eq!(Cheat::SetVisualMode { hash: 0x9b1e_41eb }.kind(), Cheat::SetVisualMode { hash: 0 });
        assert_eq!(Cheat::InfiniteAmmo(true).kind(), Cheat::InfiniteAmmo(false));
        assert_eq!(Cheat::InfiniteStamina(true).kind(), Cheat::InfiniteStamina(false));
        assert_eq!(Cheat::SetTimeScale(0.5_f32.to_bits()).kind(), Cheat::SetTimeScale(0));
        assert_eq!(Cheat::SetGravity((-1.62_f32).to_bits()).kind(), Cheat::SetGravity(0));
        assert_eq!(Cheat::RevealMap(true).kind(), Cheat::RevealMap(false));
        assert_eq!(Cheat::FreeCam(true).kind(), Cheat::FreeCam(false));
        assert_eq!(Cheat::SetWeather { index: 3, lock: true }.kind(), Cheat::SetWeather { index: 0, lock: false });
        assert_eq!(Cheat::SetSnow(3).kind(), Cheat::SetSnow(0));
        assert_eq!(Cheat::EquipClothing { hash: 42, is_outfit: true }.kind(), Cheat::EquipClothing { hash: 0, is_outfit: false });

        crate::live::CHEATS.store(false);
        request_cheat(Cheat::Heal);
        assert!(!cheats_pending());
        assert_eq!(last_outcome(Cheat::Heal).unwrap().0, Outcome::Refused);

        crate::live::CHEATS.store(true);
        request_cheat(Cheat::Heal);
        assert!(!cheats_pending());
        assert!(last_outcome(Cheat::Heal).unwrap().1.starts_with("Not checked yet"));

        let mut each: Vec<_> = Cheat::ALL.iter().map(|c| (*c, Ok(()))).collect();
        each[Cheat::NextWeather.kind_index()].1 = Err("Not available: another build.".to_owned());
        publish_cheats(each);
        request_cheat(Cheat::NextWeather);
        assert!(!cheats_pending());
        assert_eq!(last_outcome(Cheat::NextWeather), Some((Outcome::Refused, "Not available: another build.".to_owned())));

        request_cheat(Cheat::ClearWanted);
        request_cheat(Cheat::Heal);
        request_cheat(Cheat::ClearWanted);
        assert!(cheats_pending());
        assert!(cheat_request_age().is_some());
        assert_eq!(last_outcome(Cheat::Heal).unwrap().0, Outcome::Waiting);
        assert_eq!(take_cheat_request(), Some(Cheat::ClearWanted));
        assert!(cheats_pending());
        assert_eq!(take_cheat_request(), Some(Cheat::Heal));
        assert!(!cheats_pending());
        assert_eq!(take_cheat_request(), None);

        // Another hour before the game took the first: the later one.
        request_cheat(Cheat::SetHour(8));
        request_cheat(Cheat::SetHour(21));
        assert_eq!(last_outcome(Cheat::SetHour(0)).unwrap().0, Outcome::Waiting);
        assert_eq!(take_cheat_request(), Some(Cheat::SetHour(21)));
        assert_eq!(take_cheat_request(), None);

        for c in [
            Cheat::Heal,
            Cheat::ClearWanted,
            Cheat::WantedUp,
            Cheat::WantedDown,
            Cheat::NeverWanted(true),
            Cheat::RepairVehicle,
            Cheat::VehicleGodMode(true),
            Cheat::FlipVehicle,
            Cheat::DeleteVehicle,
        ] {
            request_cheat(c);
        }
        assert_eq!(last_outcome(Cheat::DeleteVehicle).unwrap().0, Outcome::Refused);
        crate::live::CHEATS.store(false);
        drop_cheat_requests("Cheats were turned off.");
        assert!(!cheats_pending());
        assert_eq!(last_outcome(Cheat::WantedDown), Some((Outcome::Refused, "Cheats were turned off.".to_owned())));
    }
}

// ---------------------------------------------------------------------------
// Local Radio bridge (`victory_hle::local_radio` <-> `F1 -> Local Radio` tab)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RadioMode {
    RadioOff,
    AnyVehicle,
    AlwaysOn,
    Manual,
}

impl RadioMode {
    pub const ALL: [Self; 4] = [Self::RadioOff, Self::AnyVehicle, Self::AlwaysOn, Self::Manual];

    pub fn label(self) -> &'static str {
        match self {
            Self::RadioOff => "Radio OFF = Local Music",
            Self::AnyVehicle => "Any Vehicle",
            Self::AlwaysOn => "Always On (Headphones)",
            Self::Manual => "Manual Only",
        }
    }

    pub fn as_str_key(self) -> &'static str {
        match self {
            Self::RadioOff => "off",
            Self::AnyVehicle => "vehicle",
            Self::AlwaysOn => "always",
            Self::Manual => "manual",
        }
    }

    pub fn from_str_key(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "vehicle" => Self::AnyVehicle,
            "always" => Self::AlwaysOn,
            "manual" => Self::Manual,
            _ => Self::RadioOff,
        }
    }
}

#[derive(Clone, Debug)]
pub struct RadioSnapshot {
    pub enabled: bool,
    pub ducked: bool,
    pub playing: bool,
    pub user_paused: bool,
    pub in_vehicle: bool,
    pub game_radio_active: bool,
    pub opus_stereo: u32,
    pub opus_mono: u32,
    pub opus_voice: u32,
    pub opus_mask: u32,
    pub engaged: bool,
    pub mode: RadioMode,
    pub shuffle: bool,
    pub volume: u8,
    pub track_index: usize,
    pub track_count: usize,
    pub track_title: String,
    pub folder_path: String,
    pub folder_revision: u64,
    pub tracks: Vec<String>,
    pub toast_text: Option<String>,
    pub toast_alpha: f32,
}

impl Default for RadioSnapshot {
    fn default() -> Self {
        Self {
            enabled: true,
            ducked: false,
            playing: false,
            user_paused: false,
            in_vehicle: false,
            game_radio_active: false,
            opus_stereo: 0,
            opus_mono: 0,
            opus_voice: 0,
            opus_mask: 0,
            engaged: false,
            mode: RadioMode::RadioOff,
            shuffle: true,
            volume: 75,
            track_index: 0,
            track_count: 0,
            track_title: "Waiting for game...".to_owned(),
            folder_path: String::new(),
            folder_revision: 0,
            tracks: Vec::new(),
            toast_text: None,
            toast_alpha: 0.0,
        }
    }
}

#[derive(Clone, Debug)]
pub enum RadioCommand {
    SetEnabled(bool),
    TogglePlayPause,
    Next,
    Prev,
    SelectTrack(usize),
    SetVolume(u8),
    SetMode(RadioMode),
    ToggleShuffle,
    Rescan,
    SetFolder(std::path::PathBuf),
    BrowseFolder,
}

static RADIO_SNAP: Mutex<Option<RadioSnapshot>> = Mutex::new(None);
static RADIO_CMDS: Mutex<Vec<RadioCommand>> = Mutex::new(Vec::new());

pub fn publish_radio(snap: RadioSnapshot) {
    *RADIO_SNAP.lock().unwrap_or_else(|e| e.into_inner()) = Some(snap);
}

pub(crate) fn radio_snapshot() -> RadioSnapshot {
    RADIO_SNAP
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
        .unwrap_or_default()
}

pub fn request_radio(cmd: RadioCommand) {
    RADIO_CMDS.lock().unwrap_or_else(|e| e.into_inner()).push(cmd);
}

pub fn take_radio_commands() -> Vec<RadioCommand> {
    std::mem::take(&mut *RADIO_CMDS.lock().unwrap_or_else(|e| e.into_inner()))
}