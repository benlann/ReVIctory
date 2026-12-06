//! The overlay menu's Cheats tab (`VICTORY_CHEATS`, off by default;
//! `victory_gpu::overlay::feed`): story-mode cheats made by the game's own
//! functions, on the game's own update, only when the user clicks.
//!
//! Every game function and global offset used here is byte-verified at load
//! against the retail build (`CHECKS`, via `victory_loader::same_code`): if a
//! function's bytes differ on another build, only the cheats that depend on it
//! are refused cleanly.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

use victory_gpu::overlay::feed::{
    self, Cheat, ClothingCatalog, ClothingEntry, Outcome, PedEntry, TunableEdit, TunableField, TunableGroup, TunableValue,
    VehicleEntry, VehicleTelemetry, WeaponEntry, WeatherEntry,
};

use crate::title_settings::peek;

/// `[+0xab56e38]`: the player's ped.
const PLAYER_PED: usize = 0xab5_6e38;
/// `[+0xab760c8]`: the player's (current) vehicle.
const PLAYER_VEHICLE: usize = 0xab7_60c8;
/// The id of an entity, in it.
const ENTITY_ID: usize = 0x9c;
/// Entity fixed/frozen flag byte (`bit 0 = frozen`, verified in `0x1407ecdc0`).
const ENTITY_FROZEN_BYTE: usize = 0xe8;
/// The task queue the game's cheats go to.
const PHASE: i32 = 4;

/// `+0x2e5b80(phase, closure)`: runs the closure on the game's task queue
/// `phase` (at once when the thread has no queues, or is in that phase).
const RUN_IN_PHASE: usize = 0x2e_5b80;
/// `+0xab56e40[phase]`: fallback phase table.
const PHASE_FALLBACK: usize = 0xab5_6e40;
/// Closure copy helper for a 4-byte capture.
const COPY_U32: usize = 0x13b_41f0;
/// Closure copy helper for a 12-byte capture (`ClothingItemId`).
const COPY_12_BYTES: usize = 0x0ac_0700;
/// `ret`.
const NOTHING: usize = 0x4380;

// Health / Wanted / Repair / Native Invincibility / Visibility / Physics / World Toys
const HEAL_GUARD: usize = 0x4e3_fa30;
const REFILL_HEALTH: usize = 0x2b8_3c90;
const HEALTH_OF: usize = 0x1a5_96c0;
const ENTITY_ENABLE_INVINCIBILITY: usize = 0x4be_c890;
const ENTITY_DISABLE_INVINCIBILITY: usize = 0x4be_d150;
/// `FUN_144bbc750(dmgCtrl, dmgComp, invincible)`: full script-native invincibility
/// (threshold 1/6, `CanBeDamaged` 0/1, core layer active, `dmgComp+0x14` bit `0x02000000`, `ApplyDamageCtrlInvincible`).
const ENTITY_SET_FULL_INVINCIBLE: usize = 0x4bb_c750;
/// `ENTITY_ApplyDamageProofMask(entity, proof_mask)`: sets bits in `*(dmgCtrl + 0x218)`.
const ENTITY_APPLY_DAMAGE_PROOF_MASK: usize = 0x151_a850;
/// `ECS_GetDamageableComponent(entity_id) -> dmgComp*`.
const ECS_GET_DAMAGEABLE_COMPONENT: usize = 0x504_9640;
/// `FUN_141a61c00(ecs_mgr, entity) -> dmgComp*`: lazily attaches ECS component `0x15`
/// (`DamageableComponent`) safely for both vehicles and peds without calling ped-only `FUN_140b44f40`.
const ENTITY_ENSURE_DAMAGEABLE_COMPONENT: usize = 0x1a6_1c00;
/// `DAT_14ab56e30`: global ECS component manager pointer passed to `ENTITY_ENSURE_DAMAGEABLE_COMPONENT`.
const ECS_COMPONENT_MANAGER: usize = 0xab5_6e30;
/// `VEH_SetDamageFlagBit1 @ 0x142b79e80`: verified vehicle damage immunity bitfield (`dmgComp + 0x2b0`).
const VEH_SET_DAMAGE_FLAG_BIT1: usize = 0x2b7_9e80;
/// `FUN_14157b710(entity) -> proofsComp*`: retrieves or attaches ECS component `0x17`
/// (`CEntityProofsComponent`) safely on any `CEntity` (vehicles, peds, objects).
const ENTITY_ENSURE_PROOFS_COMPONENT: usize = 0x157_b710;
/// `FUN_1403ddb40(entity_id) -> proofsComp*`: read-only lookup for ECS component `0x17`.
const ENTITY_GET_PROOFS_COMPONENT: usize = 0x03d_db40;
/// Entity proof bits in `*(u32*)(proofsComp + 0x10)` verified across `FUN_1405419a0`,
/// `FUN_145bf2bc0`, `FUN_140fb0180`, `FUN_143d4e1f0`, `FUN_14380e1e0`, `FUN_142b81290`,
/// `FUN_141ba2310`, and `FUN_144a9b010` (`SET_VEHICLE_CAN_BE_VISIBLY_DAMAGED(false)`):
/// bullet (`0x0001`), fire (`0x0002`), collision (`0x0004`), explosion (`0x0008`),
/// invincible (`0x0010`), melee (`0x0040`), steam (`0x0100`), drown (`0x0200`),
/// extra proof (`0x0400`), ballistic impact (`0x0800`), visual/deformation proof (`0x2000`).
const ENTITY_PROOFS_VEHICLE_GODMODE: u32 = 0x2f5f;
/// All 6 verified damage proof bits from `ENTITY_PackDamageProofBitmask @ 0x14151a7e0`:
/// bullet (`0x10`), fire (`0x800`), explosion (`0x20000`), collision/fall (`0x40000`), melee (`0x80000`), drown (`0x100000`).
const ALL_DAMAGE_PROOFS: u32 = 0x001e_0810;
const PED_SET_FORTIFIED_HEALTH: usize = 0x451_0a60;
const ENTITY_SET_RENDER_VISIBILITY: usize = 0x208_35d0;
const ENTITY_SET_WORLD_POS: usize = 0x52a_e150;
const VEH_SET_WORLD_POS: usize = 0x1a5_7430;
const VEH_SET_FORWARD_SPEED: usize = 0x01e_38c0;
const PHYS_SET_LINEAR_VELOCITY: usize = 0x01e_3b80;
/// `PED_ApplyJumpLaunchVelocity(jump_task, ped, is_standing)` (`0x142fe3310`).
const PED_APPLY_JUMP_LAUNCH_VELOCITY: usize = 0x2fe_3310;
/// `ECS_GetComponentSlot32(ped_id) -> ped_phys_motion*` (`+0x620` = Vec4 launch velocity).
const ECS_GET_COMPONENT_SLOT32: usize = 0x4e6_3d10;
const SET_WANTED: usize = 0x236_7480;
const WANTED_UP: usize = 0x236_7300;
const WANTED_DOWN: usize = 0x236_7cb0;
const WANTED_OF: usize = 0x4f6_8b80;
const WANTED_LEVEL: usize = 0x5f2c;
const WANTED_SET_MAX_LEVEL: usize = 0x582_f080;
const WANTED_MAX_LEVEL: usize = 0xa02_06cc;
const REPAIR_VEHICLE: usize = 0x1d1_b1c0;
const VEHICLE_PARTS: usize = 0x505_72a0;
const REPAIR_PART: usize = 0x3d2_e580;

// Vehicle Anti-Theft Tracker Removal (mod slot "tracker" / ECS components 0x1e, 0x63, security)
/// `FUN_144e68150(veh_entity_id) -> CVehicleCustomizationComponent*` (vehicle ECS slot `0x1e`).
const VEH_GET_MOD_COMPONENT: usize = 0x4e6_8150;
/// `FUN_141244dc0(out_hash: *mut u32, veh_entity_id: u32, slot_hash: u32)`: reads installed mod hash for a slot.
const VEH_GET_MOD_BY_SLOT: usize = 0x124_4dc0;
/// `FUN_143d1e200(mod_comp, mod_hash, suppress_notify)`: queues official engine removal of a vehicle mod.
const VEH_REMOVE_MOD_BY_HASH: usize = 0x3d1_e200;
/// `ECS_GetDynamicComponentKind63(veh_entity_id) -> comp63*` (`+0x14` bit `0x20` = has-tracker flag).
const ECS_GET_DYNAMIC_KIND_63: usize = 0x4eb_3780;
/// `FUN_144fc0920(veh_entity_id) -> secComp*` (`+0x140` = active tracker timer/alert sub-object).
const VEH_GET_SECURITY_COMPONENT: usize = 0x4fc_0920;
/// `FUN_14301d080(tracker_state)`: clears active tracker alarm/ping bits (`+0x28 &= 0x7f`, `+0x29 &= 0xfc`).
const VEH_TRACKER_RESET_STATE: usize = 0x301_d080;
/// `FUN_14179e7d0`: tracker-state initializer referencing `DAT_14abbe7d0` (`VEHICLE_POOL`).
const VEH_TRACKER_INIT_POOL_REF: usize = 0x179_e7d0;
/// `DAT_14abbe7d0`: global `CVehicle` entity pool pointer (`[0]=array, +8=stride, +0xc=cap, +0x28=flags, +0x30=active_mask`).
const VEHICLE_POOL: usize = 0xabb_e7d0;
/// `joaat("tracker")`: vehicle customization slot hash holding `basic_tracker`, `advanced_tracker`,
/// `military_tracker`, `aircraft_tracker`, etc. (verified in `FUN_141b32940` & `0x142b23422`).
const VEHICLE_MOD_SLOT_TRACKER: u32 = 0x8c57_0222;

// Weather, Lightning, Power-Grid Blackout & Timecycle Visual Modes
const NEXT_WEATHER: usize = 0x237_20a0;
const WEATHER_SET_IMMEDIATE: usize = 0x237_1e60;
const WEATHER_CLEAR_OVERRIDE: usize = 0x237_2030;
#[cfg(test)]
const WEATHER_OVERRIDE_INDEX: usize = 0xab4_6418;
const WEATHER_FIND_BY_HASH: usize = 0x1cd_5210;
const WEATHER_COUNT: usize = 0xab4_5e80;
const WEATHER_TABLE: usize = 0xab4_5eb8;
const WEATHER_FROM: usize = 0xab4_6190;
const WEATHER_TO: usize = 0xab4_6194;
const WEATHER_LOCKED: usize = 0xab4_61ac;
const FORCE_LIGHTNING_FLASH: usize = 0x237_2290;
const FORCE_LIGHTNING_STRIKE: usize = 0x338_7990;
#[cfg(test)]
const LIGHTNING_TRIGGER_FLAG: usize = 0x9aa_caa0;
#[cfg(test)]
const LIGHTNING_FORCE_TYPE: usize = 0x9aa_caa4;
const POWERGRID_GET_ZONE_POWER: usize = 0x004_bd60;
const POWERGRID_ZONE_COUNT: usize = 0x752_89ac;
const POWERGRID_ZONES: usize = 0x752_89b0;
const TIMECYCLE_SET_MODIFIER: usize = 0x3c2_3680;
const TIMECYCLE_CLEAR_MODIFIER: usize = 0x3c3_5f40;
const TIMECYCLE_ACTIVE_MOD_IDX: usize = 0xab4_bb04;

// Snow (`CFallenSnow`, `CWeather::UpdateSnow`, GPU weather particle & winter FX overrides)
const FALLEN_SNOW_INIT: usize = 0x577_8780;
const FALLEN_SNOW_ON_TYPE_CHANGED: usize = 0x3a0_7550;
const FALLEN_SNOW_BIND_COV: usize = 0x3a0_7d10;
const FALLEN_SNOW_LOAD_TEX: usize = 0x578_1113;
const FALLEN_SNOW_GET_WET: usize = 0x0ff_9869;
const FALLEN_SNOW_GET_WET2: usize = 0x0ff_98d1;
const FALLEN_SNOW_PTR: usize = 0x92e_32c8;
const FALLEN_SNOW_GLOBAL_TEX: usize = 0x916_5038;
const FALLEN_SNOW_PARAMS_PRIMARY: usize = 0x916_5190;
const FALLEN_SNOW_PARAMS_GLOBAL: usize = 0x916_51b0;
const FALLBACK_WHITE_TEX: usize = 0x9f3_61d0;
const WEATHER_UPDATE_SNOW: usize = 0x1f6_d020;
const WEATHER_SNOW_OVERRIDE: usize = 0xab4_6408;
const WEATHER_TEMP_UPDATE: usize = 0x237_1370;
const WEATHER_TEMP_OVERRIDE: usize = 0xab4_635c;
const WEATHER_WETNESS_UPDATE: usize = 0x0d7_4c15;
const WEATHER_WETNESS_OVERRIDE: usize = 0xab4_6410;
const WIND_SET_SPEED: usize = 0x237_2400;
const WIND_SPEED_BASE: usize = 0x9e7_0da0;
const WIND_SPEED_OVERRIDE_VAL: usize = WIND_SPEED_BASE + 0x60;
const WIND_SPEED_OVERRIDE_ENABLED: usize = WIND_SPEED_BASE + 0x68;
const WEATHER_PTFX_UPDATE_1: usize = 0x0e5_f923;
const WEATHER_PTFX_UPDATE_2: usize = 0x0e5_f985;
const WEATHER_PTFX_BUILD_GPU: usize = 0x15d_fa70;
const WEATHER_PTFX_STORE_GPU: usize = 0x15d_fb40;
const WEATHER_PTFX_PACK_EMITTERS: usize = 0x15e_aac0;
const WEATHER_PTFX_GPU_EMITTER_BUF: usize = 0x9e6_f0e8;
const WEATHER_PTFX_EMITTER_COUNT: usize = 0x9e6_fc5c;
const WEATHER_PTFX_EMITTERS: usize = 0x9e6_fc60;
const WEATHER_PTFX_DENSITY_OVERRIDE: usize = 0x9e6_ffd0;
const WEATHER_PTFX_HEAVINESS_OVERRIDE: usize = 0x9e6_ffd4;
const WEATHER_PTFX_HAIL_OVERRIDE: usize = 0x9e6_ffd8;
const WEATHER_PTFX_EMITTER_OVERRIDE: usize = 0x9e6_ffe8;

// Clock / Time
const ADVANCE_CLOCK: usize = 0x301_39e0;
const SET_CLOCK_EXACT: usize = 0x1ab_9b20;
const CLOCK_UPDATE: usize = 0x151_20b0;
const CLOCK_TIME: usize = 0xab5_cdd0;
const CLOCK_PAUSED: usize = 0x7f0_28ea;

// Vehicle metadata, localization, spawning & seating
const SPAWN_VEHICLE_CHEAT: usize = 0x301_1d30;
const MODEL_LOOKUP: usize = 0x0b_f810;
const NO_MODEL: u32 = 0x3f_ffff;
const SPAWN_POOL: usize = 0xabb_e8c8;
const VEHMETA_CHECK_SPAWNABLE: usize = 0x00c_6700;
const VEHMETA_STORE: usize = 0xa92_2f30;
const METADATA_POOL_BASE: usize = 0xab8_3ec0;
const TEXT_GET_LOCALIZED: usize = 0x10f_bf80;
const VEHFACTORY_QUEUE_SPAWN: usize = 0x079_20b0;
const STREAMING_REQUEST_LOAD: usize = 0x3b2_5440;
const STREAMING_IS_LOADED: usize = 0x3b2_54c0;
const STREAMING_RELEASE_REQ: usize = 0x52d_56f0;
const SPAWN_DESC_INIT: usize = 0x528_5ab0;
const SPAWN_DESC_CLEANUP1: usize = 0x528_58d0;
const SPAWN_DESC_CLEANUP2: usize = 0x522_4170;
const GET_GROUND_Z: usize = 0x0fd_ba70;
const PLAYER_WORLD_POS: usize = 0x4f9_3c60;
const WARP_PED_INTO_VEHICLE: usize = 0x4c0_3280;
const ENTITY_DELETE_DEFERRED: usize = 0x09e_a7e0;
const RESOLVE_ENTITY_ID: usize = 0x4dd_0bd0;

// NPC / Ped Spawner & Live Ped Model Catalog (`CModelInfo` hash table + script NPC creation path)
/// `FUN_1409ac2e0(desc, &model_idx, &xform)`: initializes a `0x170`-byte `CPedCreationDesc` with `isPlayer = 0`.
const PED_CREATION_DESC_INIT: usize = 0x09a_c2e0;
/// `FUN_143b6a750(desc) -> CPed*`: instantiates an NPC ped from `CPedCreationDesc` (uses NPC pool, never local player pool).
const PED_SPAWN_NPC_ENTITY: usize = 0x3b6_a750;
const PED_STREAM_OUTFIT_REQ: usize = 0x5ba_fa20;
const PED_RELEASE_OUTFIT_REQ: usize = 0x5da_07d0;
const PED_DEFAULT_OUTFIT_ID: usize = 0x5b5_6080;
const PED_FIND_OUTFIT_ENTRY: usize = 0x5b5_6120;
const PED_RESOLVE_OUTFIT_ID: usize = 0x075_e940;
const PED_ADD_TO_WORLD: usize = 0x128_ac60;
const MODEL_GET_BASE_INFO: usize = 0x4e9_29d0;
/// `DAT_1476d5cd4` & `DAT_1476d5cd0`: `CModelInfo` hash bucket table verified in `MODEL_LOOKUP`.
const MODEL_HASH_BUCKET_COUNT: usize = 0x76d_5cd4;
const MODEL_HASH_BUCKETS_BASE: usize = 0x76d_5cd0;

// Live Clothing / Wardrobe
const PED_CLOTHING_BUCKET: usize = 0x279_9490;
const PED_GENDER_COMPONENT: usize = 0x4e5_9150;
const CLOTHING_BUILD_ID: usize = 0x1a6_78a0;
const CLOTHING_IS_LOADED: usize = 0x036_9730;
const CLOTHING_STREAM_ASYNC: usize = 0x07a_0e80;
const CLOTHING_EQUIP: usize = 0x19e_4e60;
const CLOTHING_REMOVE_ITEM: usize = 0x19e_50c0;
const CLOTHING_REMOVE_OUTFIT: usize = 0x27a_b790;
const OUTFIT_STORE_GET: usize = 0x3e4_ade0;
const CLOTHING_STORE_GET: usize = 0x026_a9e0;
const CLOTHING_GET_CATEGORY: usize = 0x3e4_ada0;
const OUTFIT_STORE: usize = 0xab5_6730;
const CLOTHING_STORE: usize = 0xab5_66c0;
const ITEM_DATABASE: usize = 0xabb_75a0;
const WARDROBE_CATALOG_DB: usize = 0xabb_8e50;
const ITEMDB_UI_LOOKUP: usize = 0x369_dd00;
const ITEMDB_ITEM_LOOKUP: usize = 0x0b1_ed80;
const ITEMDB_BUNDLE_LOOKUP: usize = 0x19a_2fd0;
const CATALOG_GET_CATEGORIES: usize = 0x3e9_b500;
/// Wardrobe catalog root keys in `WARDROBE_CATALOG_DB` (verified in `FUN_142772770`:
/// `comp12 + 0x2b` bit 3 = `is_male`, non-zero selects `0x18a93c8a`, zero selects `0x78a16518`).
const CATALOG_ROOT_MALE: u32 = 0x18a9_3c8a;
const CATALOG_ROOT_FEMALE: u32 = 0x78a1_6518;
/// `CItemDatabase` UI label group types (verified in `FUN_14369dd00`).
const ITEMDB_LABEL_PREFERRED_NAME: u32 = 0x00dc_a6e6;
const ITEMDB_LABEL_NAME: u32 = 0x7318_6832;

// Cash rewards
const PLAYER_INVENTORY: usize = 0x2ed_e700;
const CASH_IN: usize = 0x2ee_6510;
const CASH_ITEM: u32 = 0x7c40_7083;
const CASH_AREAS: [u32; 2] = [0x96f2_de61, 0x545a_a73a];
const GRANT_REWARD: usize = 0x1bd_fa40;
const REWARD_REQUEST: usize = 0x670_ed20;
const REWARD_REASON: u32 = 0x43b7_248b;
const REWARD_PACKAGES: usize = 0xabb_81f8;
const NO_TRANSACTION: usize = 0xab3_cd80;
const CASH_TARGET: i64 = 100_000;
const CASH_MAX_GRANTS: i64 = 20;

// Time scale & World gravity
const TIME_SET_SCALE: usize = 0x3e9_57b0;
const TIME_SCALE_MODE: usize = 0xab7_78b0;
const TIME_SCALE_EFFECTIVE: usize = 0x6df_5b80;
const PHYSICS_SET_GRAVITY: usize = 0x59b_2640;
/// `phSimulator::sm_Gravity` Vec4 (`[gx, gy, gz, 0.0]`, written by `FUN_1459b27d0`).
const PHYSICS_SIM_GRAVITY: usize = 0x6dd_5290;
/// Positive global gravity magnitude (`DAT_146dd5d7c`, read by `FUN_142fe3310` & `FUN_142fe6ff0`).
const PHYSICS_GRAVITY_MAG: usize = 0x6dd_5d7c;
/// `FUN_1442e7440`: ped jump/climb/vault gravity getter reading `DAT_149aa3130` / `DAT_149aa3134`.
const PED_JUMP_GRAVITY_GET: usize = 0x42e_7440;
/// Ped jump trajectory gravity floats (signed, default `-9.8f`), loaded by `FUN_145bd5e90`.
const PED_JUMP_GRAVITY_0: usize = 0x9aa_3130;
const PED_JUMP_GRAVITY_1: usize = 0x9aa_3134;
/// Byte set to `1` once the ped jump tunable block at `DAT_149aa3130` is initialized.
const PED_JUMP_GRAVITY_READY: usize = 0x9aa_3405;
/// `FUN_141fede30(ped_entity_id) -> jump_cfg*` (`ECS_GetComponentSlot33 + 0xcc0`),
/// holding standing/running target jump heights (`+0x00`, `+0x04`) used by
/// `FUN_142fe3310` (`v_z = sqrt(2 * DAT_146dd5d7c * h)`).
const PED_JUMP_CONFIG: usize = 0x1fe_de30;

// Infinite ammo & bottomless clip
const PED_GET_EQUIPPED_WEAPON: usize = 0x0b1_9180;
const VEH_GET_WEAPON: usize = 0x0b1_9100;
const WEAPON_SET_AMMO_IN_CLIP: usize = 0x0df_a360;
/// `FUN_1450ab0d0(ped_entity_id) -> CPedWeaponManager*` (holds `m_bInfiniteAmmo`
/// obfuscated bool at `+0x44c/+0x44d` and `m_bInfiniteAmmoClip` bit 0 at `+0x44e`).
const PED_WEAPON_MGR: usize = 0x50a_b0d0;
/// `FUN_1412e22f0(ped) -> bool`: reads `*(CPedWeaponManager + 0x44e) & 1`.
const PED_HAS_INF_CLIP: usize = 0x12e_22f0;
/// `FUN_1414f2070(CPedInventory*) -> bool`: decodes obfuscated `m_bInfiniteAmmo` at `+0x2bc/+0x2bd`.
const INV_HAS_INF_AMMO: usize = 0x14f_2070;

// Weapon catalog & Give Weapon (`DAT_14a922fc0`, `CPedWeaponInventory::GiveWeapon`, `SET_CURRENT_PED_WEAPON`)
/// `DAT_14a922fc0`: weapon metadata store (`CWeaponInfo` wrapper entries in `g_pMetadataPoolBase`).
const WEAPONMETA_STORE: usize = 0xa92_2fc0;
/// `FUN_140081790(weapon_hash) -> CWeaponMetaEntry*` (reads `DAT_14a922fc0` & `g_pMetadataPoolBase`).
const WEAPON_META_LOOKUP: usize = 0x008_1790;
/// `FUN_1404dd470(ped_entity_id) -> CPedInventory*` (`+0x190` = `CPedWeaponInventory`).
const PED_GET_INVENTORY: usize = 0x04d_d470;
/// `FUN_142ee4c60(weapon_inv, &out_tx, &req, &cb)`: grants weapon + ammo into ped inventory.
const GIVE_WEAPON_TO_INVENTORY: usize = 0x2ee_4c60;
/// `FUN_144aa2e50(ped, weapon_hash, force_in_hand, attach_point, skip_anim, allow_unusable, mode)`: equips weapon.
const SET_CURRENT_PED_WEAPON: usize = 0x4aa_2e50;
/// `FUN_14149e500(ped_weapon_mgr, ammo_hash, 0) -> u32`: returns max ammo capacity for `ammo_hash`.
const WEAPON_MAX_AMMO: usize = 0x149_e500;
/// Transaction reason hash used by `FUN_14296c680` when adding a weapon to a ped.
const GIVE_WEAPON_REASON: u32 = 0x0665_32dd;
/// Sentinel inventory slot hash (`-0x5ededf00`) instructing `FUN_141819a70` to auto-resolve the slot.
const INVENTORY_AUTO_SLOT: u32 = 0xa121_2100;

// Infinite stamina
const ECS_SLOT46: usize = 0x4da_10f0;
const TASK_TREE_FIND: usize = 0x4f3_ea40;
const STAMINA_CHECK: usize = 0x36b_5c20;

// Map GPS waypoint teleport
const GPS_WAYPOINT_GET: usize = 0x0d8_a760;
const GPS_WAYPOINT_ACTIVE: usize = 0x0d8_a770;
const GPS_WAYPOINT_SET: usize = 0x22e_0350;

// Instant full-map Fog-of-War reveal
const FOG_REVEAL_SRC: usize = 0x745_7cb1;
const FOG_REVEAL_DRAW: usize = 0x745_7cd0;
const FOG_DRAW_CHECK: usize = 0x10d_d0f8;
const FOG_SYNC_CHECK: usize = 0x096_3960;

// Live Camera FOV, Free-Cam hook & Streaming/LOD Focus (`CFocusEntityMgr`)
const CAMERA_VIEWPORT_UPDATE: usize = 0x4a2_47e0;
/// `g_mActiveCameraTransform` (`0x14a02cf40`): global 4x4 `Right/Forward/Up/SectorPos`
/// camera matrix (`+0x00..+0x40`) and vertical FOV (`+0x50`) written by `FUN_140f51cb0`
/// (`caseD_14`/`15`) and read in PreRender (`DAT_1498f6a00`) by `FUN_1410a4a10` (water
/// submersion / `DAT_1476af25e`), `FUN_140a81780`, `FUN_140a813f0`, audio, and particles.
const ACTIVE_CAMERA_TRANSFORM: usize = 0xa02_cf40;
/// `_DAT_1498c1460`: per-frame camera world displacement `Vec4` computed by `FUN_140f51cb0`.
const ACTIVE_CAMERA_VEL_DELTA: usize = 0x98c_1460;
/// `_DAT_149e58200`: per-frame camera world velocity `Vec4` (`m/s`) computed by `FUN_140f51cb0`.
const ACTIVE_CAMERA_VELOCITY: usize = 0x9e5_8200;
/// `FUN_14275ff60(pos: *const AlignedVec4, vel: *const AlignedVec4)`:
/// sets `CFocusEntityMgr` position-override mode (`DAT_14ab56f20 = 2`, `_DAT_14ab56f30`, `_DAT_14ab56f40`).
const FOCUS_SET_POS_AND_VEL: usize = 0x275_ff60;
/// `FUN_14275ff90(pos: *const AlignedVec4, vel: *const AlignedVec4, priority: i32)`:
/// sets high-priority streaming/LOD focus override (`DAT_14ab56f70 = priority`, `_DAT_14ab56f50`, `_DAT_14ab56f60`),
/// read directly by `CAM_SyncActiveCameraViewport` (`0x140a81940`), `FUN_145118d60`, `FUN_144f8c540`, and map/LOD streamers.
const FOCUS_SET_POP_OVERRIDE: usize = 0x275_ff90;
/// `FUN_14275ffc0(priority: i32)`: clears `DAT_14ab56f70 = 0` when it matches `priority`.
const FOCUS_CLEAR_POP_OVERRIDE: usize = 0x275_ffc0;
/// `FUN_145885500()`: clears `DAT_14ab56f20 = 0` to restore default player streaming focus.
const FOCUS_CLEAR_DEFAULT: usize = 0x588_5500;
/// Priority level (`3`) used by the game's own remote-camera / scene streamers (`FUN_142650800`, `FUN_14264f0f0`).
const FREECAM_FOCUS_PRIORITY: i32 = 3;

// Live Tunable Manager (`DAT_14875b708` + `parStructure` reflection)
const TUNABLE_MGR: usize = 0x875_b708;
const TUNABLE_REGISTER: usize = 0x127_9100;
const TUNABLE_GET_PAR_STRUCT: usize = 0x106_8db0;
// RAGE runtime hash-to-name lookup tables (`parStructure` obfuscated names + `atHashString` namespaces)
const PAR_FIND_OBF_NAME: usize = 0x4da_7f20;
const AT_HASH_NS_FIND: usize = 0x4da_8040;
const AT_HASH_NS_TABLES: usize = 0x99f_ed10;
const AT_HASH_NS_INFO: usize = 0x99f_ed18;

// Live Vehicle Speedometer / Telemetry (`ECS_GetComponent47PayloadIfBit20`, velocity, drivetrain, controls)
/// `ECS_GetComponent47PayloadIfBit20(ped_id) -> CVehicle*` (non-null only while seated in vehicle).
const PED_VEHICLE_IF_SEATED: usize = 0x4dd_7510;
/// `ECS_GetDynamicComponentKind52(veh_id) -> physics_comp*` (used for live 3D velocity).
const ECS_DYN_KIND52: usize = 0x50b_b780;
/// `FUN_144e409c0(dyn52, &out_vec4)`: writes vehicle linear velocity (`m/s`).
const ENTITY_GET_VELOCITY: usize = 0x4e4_09c0;
/// `FUN_145056860(veh_id) -> trans*` (ECS vehicle slot `0x10`: gears `+0xd4/+0xe4/+0xe8/+0xf4/+0xf8`).
const VEH_TRANSMISSION: usize = 0x505_6860;
/// `VEH_GetVehiclePhysicsComponent12(veh_id) -> ctrl*` (ECS vehicle slot `0x0c`: pedal/steer inputs).
const VEH_CONTROLS: usize = 0x4ec_2d10;
/// `FUN_144ec2d60(ctrl) -> f32` (control hash `0xea0151dc` = `"throttle"`).
const VEH_GET_THROTTLE: usize = 0x4ec_2d60;
/// `FUN_144ec2f00(ctrl) -> f32` (control hash `0x0e83633c` = `"brake"`).
const VEH_GET_BRAKE: usize = 0x4ec_2f00;
/// `FUN_144fcf9d0(ctrl) -> bool` (control hash `0x281e61a5` = `"handbrake"` > 0).
const VEH_IS_HANDBRAKE: usize = 0x4fc_f9d0;
/// `FUN_144fe3410(ctrl) -> f32` (control hash `0x74d5e091` = `"steering"`).
const VEH_GET_STEERING: usize = 0x4fe_3410;
/// `FUN_14524fbf0(veh_id) -> f32`: normalized vehicle health (`1.0` = full, `0.0` = wrecked).
const VEH_GET_HEALTH_FRAC: usize = 0x524_fbf0;
/// `VEH_GetDisplayNameHashByModel(model_hash) -> u32`.
const VEH_GET_DISPLAY_NAME_HASH: usize = 0x4aa_b050;
/// `VEH_GetMakeNameHashByModel(model_hash) -> u32`.
const VEH_GET_MAKE_NAME_HASH: usize = 0x4aa_af60;

/// Periodic tick interval for active toggle cheats (God mode, Never wanted,
/// Vehicle god mode, Infinite ammo, Infinite stamina).
const TICK_EVERY: Duration = Duration::from_millis(120);
/// Sentinel closure ticket for the periodic tick.
const TICK_SENTINEL: u32 = 0xffff_fffe;
/// Target sampling interval for the Vehicle Speedometer (~60 Hz when enabled).
const SPEEDO_EVERY_MS: u64 = 16;
/// Sentinel closure ticket for the Vehicle Speedometer sampler.
const SPEEDO_SENTINEL: u32 = 0xffff_fffd;

/// Fallback cheat vehicle hashes (the 8 dormant game cheat vehicles).
const FALLBACK_VEHICLES: [(u64, &str); 8] = [
    (0x1d27_91ce_e56c_976b, "Cheat Vehicle #7"),
    (0x3b9b_283a_5603_d341, "Cheat Vehicle #8"),
    (0x4e86_41a5_68ee_2d15, "Cheat Vehicle #9"),
    (0x71c4_65a1_4056_5342, "Cheat Vehicle #10"),
    (0xc39f_87f8_ecbd_a3fb, "Cheat Vehicle #11"),
    (0x76e8_a9ba_e0c0_7d92, "Cheat Vehicle #13"),
    (0x53b4_cee6_bf57_a0ac, "Cheat Vehicle #14"),
    (0x10d3_23d5_55ac_74db, "Cheat Vehicle #15"),
];

/// Code of the game's, compared at load: what, where, the bytes (hex).
struct Check {
    what: &'static str,
    at: usize,
    hex: &'static str,
}

const CHECKS: [Check; 164] = [
    // Task queue & closure helpers
    Check {
        what: "task queue",
        at: RUN_IN_PHASE,
        hex: "41565657534883ec484889d78b059a2fb20665488b14255800000089ce488b04c280b808000000007505e8e55d2f0565488b042558000000488b08488b810014",
    },
    Check { what: "closure copy", at: COPY_U32, hex: "4885c974048b028901c3" },
    Check { what: "copy 12 bytes", at: COPY_12_BYTES, hex: "4885c9740c8b4208894108488b02488901c3" },
    Check { what: "empty function", at: NOTHING, hex: "c3" },
    // Player ped global
    Check {
        what: "player ped",
        at: 0x301_19a0,
        hex: "4883ec28488b058d54b4074885c074264883782000741f8b05cf1d93073b05150fef047411e8060b32008b05bc1d93078905020fef044883c428c3",
    },
    // Health
    Check {
        what: "heal cheat",
        at: 0x301_19e0,
        hex: "5657534883ec20488b354a54b4074885f6740f8b8e9c000000e832e0e20184c074084883c4205b5f5ec3",
    },
    Check { what: "heal guard", at: HEAL_GUARD, hex: "564883ec20e84681f7ff4885c0750e4885c00f95c020c84883c4205ec3488b48204889c6e80700000089c14889f0ebdf" },
    Check { what: "health refill", at: REFILL_HEALTH, hex: "4883ec2831d2e8255aedfe4885c0740c4889c14883c428e9046bcefe904883c428c3" },
    Check {
        what: "health component",
        at: HEALTH_OF,
        hex: "56534883ec284889ce8b899c00000089d380f301e867ff5e034885c00f95c108d974184885c0740f488b4020488b40684883c4285b5ec331c0ebf5488b0d2ed70f094889f2e8f6840000ebd7",
    },
    Check { what: "health values", at: 0x186_a7b0, hex: "41565657534883ec48c5f8297c2430c5f829742420c5fa107138c5fa1079404889cee8a91c07ff48" },
    // Wanted
    Check { what: "set wanted level", at: SET_WANTED, hex: "4157415641554154565755534881ecd80100004889ce85d20f84f90000004885f60f84700200008b9e9c000000408aac" },
    Check {
        what: "raise wanted level",
        at: WANTED_UP,
        hex: "4157415641554154565755534883ec584885c90f84540100004889cf8b899c000000e85918c0024885c00f843d0100008b982c5f00004889f931d2e83040f8fd",
    },
    Check { what: "lower wanted level", at: WANTED_DOWN, hex: "4157415641554154565755534883ec584885c90f843e0100004889cf8b899c000000e8a90ec0024885c00f8427010000" },
    Check {
        what: "wanted component",
        at: WANTED_OF,
        hex: "89c82500003e003d00000600753a81e1ffff01000faf0d3163c505488b053663c50583c14a0fb70448483dffff00007417488b0d3063c505480faf81a8040000480381a0040000c331c0c3",
    },
    // Vehicle repair
    Check {
        what: "vehicle repair cheat",
        at: 0x301_1a91,
        hex: "488b3d3046b6074885ff74444889f9e81b97d0fe8b8f9c000000e8f05704024885c0742c8b88c40000004885c97421488bb8c800000048c1e102488d1c894889f9e8a9cad1004883c7144883c3ec75ee",
    },
    Check { what: "vehicle repair", at: REPAIR_VEHICLE, hex: "564883ec204889ce8b899c000000e86de432034885c074084889c1e8e0911d044889f14883c4205ee973a7e403" },
    Check {
        what: "vehicle parts",
        at: VEHICLE_PARTS,
        hex: "89c82500003e003d00000400753a81e1ffff01000faf0d296db605488b052e6db60583c1120fb70448483dffff00007417488b0d286db605480faf812801000048038120010000c331c0c3",
    },
    Check { what: "part repair", at: REPAIR_PART, hex: "c5fa1009e9f7c331fc" },
    // Weather
    Check {
        what: "next weather",
        at: NEXT_WEATHER,
        hex: "565753c5fa1005ed407d08c5fa100d294ec50331c04c8d1dc43d7d08c5f82ec80f96c031d231ff418b848310030000ffc0f735a93d7d08448b151e417d088b353c3e7d084189d18d4eff4589d0428d040131d2f7f64863c2420fb69418a40000004139d175114963d8420fb6941ba40000004139d1746041ffc031d2ffc74489c0f7f64189d039f776c331c0c5f82ec80f97c031d231ff4129c24101f24489d0f7f64189d031c04963d8420fb6941ba40000004139d1741341ffc0ffc04139f0440f44c739f076df4963d84401c131d289c8f7f64863c24489057e407d08420fb68418a4000000890503407d08420fb6841ba40000008905f83f7d085b5f5ec3",
    },
    Check {
        what: "set weather immediate",
        at: WEATHER_SET_IMMEDIATE,
        hex: "56574883ec28390d14407d08764f89d689cfe8c9eaffff89f289f9c70543437d080000000083e202d1eae851e8a1ffc5f057c9b9ffffffff41b001893def427d08893ded427d08893d1f437d08e8feefffff4080e601408835ef427d084883c4285f5ec3",
    },
    Check {
        what: "weather table",
        at: WEATHER_FIND_BY_HASH,
        hex: "8b05be0ce7084885c0741d488b15b60ce7084531c042390cc27505428b4cc20449ffc04c39c075ed8b15420ce708b8ffffffff4885d2741b4c8b0d690ce7084531c0413909740d49ffc04983c1384c39c275efc34489c0c3",
    },
    // Snow
    Check {
        what: "fallen snow init",
        at: FALLEN_SNOW_INIT,
        hex: "564883ec2083f90274064883c4205ec3b950080000e896e981ff4889c14889c6e85b2100004889351cabb6034889f14883c4205e",
    },
    Check {
        what: "fallen snow coverage",
        at: FALLEN_SNOW_ON_TYPE_CHANGED,
        hex: "5657534883ec40c5f857c04889cec5f82981f00300008b81200200004883f803",
    },
    Check {
        what: "fallen snow bind cov",
        at: FALLEN_SNOW_BIND_COV,
        hex: "488b0521d375054885c07507488b054d09f5060fb796c802",
    },
    Check {
        what: "fallen snow load tex",
        at: FALLEN_SNOW_LOAD_TEX,
        hex: "488b0d56751d0548898ed00200004885ff750e488b0da3507b0448898ed8020000",
    },
    Check {
        what: "fallen snow get wet",
        at: FALLEN_SNOW_GET_WET,
        hex: "48833d1fb91608007416c5fa10b9e8030000",
    },
    Check {
        what: "fallen snow get wet2",
        at: FALLEN_SNOW_GET_WET2,
        hex: "488b05d8b81608c5e857d2c5fa58c0c5f25dc8",
    },
    Check {
        what: "weather snow update",
        at: WEATHER_UPDATE_SNOW,
        hex: "4883ec28c5fa1005dc93bd08c5f057c9c5f82ec1735e",
    },
    Check {
        what: "weather temp update",
        at: WEATHER_TEMP_UPDATE,
        hex: "564883ec30803dc14d7d08007531c5fa1005d64f7d08c5f82e05729bde037317",
    },
    Check {
        what: "weather wetness update",
        at: WEATHER_WETNESS_UPDATE,
        hex: "c5f829742420c5fa103ded17dd09c5f857c0c5f82ef80f83",
    },
    Check {
        what: "wind set speed",
        at: WIND_SET_SPEED,
        hex: "89d0488d0d97e9af07c5fa11448160c644086801c3",
    },
    Check {
        what: "weather ptfx density",
        at: WEATHER_PTFX_UPDATE_1,
        hex: "c578280da506010984db0f85b8010000",
    },
    Check {
        what: "weather ptfx hail",
        at: WEATHER_PTFX_UPDATE_2,
        hex: "c5fa10054b060109c5fa1015bfa6ce09c5c057ffbbffffffffc5c2c2c806c4e3794af210c5f82ef70f874f010000c57829cfbfffffffff8b052606010985c00f49fb0f49f0",
    },
    Check {
        what: "weather ptfx build gpu",
        at: WEATHER_PTFX_BUILD_GPU,
        hex: "5657534883ec708b3ddf0189084869df10010000",
    },
    Check {
        what: "weather ptfx store gpu",
        at: WEATHER_PTFX_STORE_GPU,
        hex: "e88b0f4fff4889059cf588084885f674",
    },
    Check {
        what: "weather ptfx pack emitters",
        at: WEATHER_PTFX_PACK_EMITTERS,
        hex: "4531edc4413857c0c4413057c94c895c24204c8b3d8751880848897c2428",
    },
    // Clock
    Check {
        what: "advance clock",
        at: ADVANCE_CLOCK,
        hex: "4156565755534883ec304489c689d789cb4c8d7424204c89f189da4189f84189f1e8ba7dea01488d0dc393b407e87e7eea014c89f189c5e8747eea0139e87d11488d0d9993b407ba01000000e87f96190289d989fa4189f0e8e3feffff904883c4305b5d5f5e415ec3",
    },
    Check { what: "set clock thunk", at: 0x301_3920, hex: "e9fb61aafe" },
    Check {
        what: "set clock",
        at: SET_CLOCK_EXACT,
        hex: "5657534883ec50c5fc100591320a094589c14189d089ca488d742430488d0d8d320a09488d3d76320a09c5fc1106c744242000000000c5f877e8c21b4003c605",
    },
    Check {
        what: "clock update",
        at: CLOCK_UPDATE,
        hex: "565755534883ec58c5f8297c2440c5f829742430c60565dfdc0700e8200e0eff488d0de9ac6409bab207000089c6e8ddfce30389c32b0509089f06c5fa2ac0c5fa593d197dc404890593888607e89e23b2ff89c789c0803dd3c16a0900891de1079f06c4e1f22af0c5c259c6c5fa1105940505077539e87595a60384c07530803dabc16a09007527e85317b00184c07512833d94079f06017409803d99079f06017521",
    },
    // Vehicle spawning, metadata, ground Z, warp into vehicle, entity delete
    Check {
        what: "vehicle spawner",
        at: SPAWN_VEHICLE_CHEAT,
        hex: "564881ece0070000c5f829b424d0070000488d74242c4531c04889f2c706ffff3f00e8b9da0afd8b06f7d0a9ffff3f000f8420020000e835fcffff8b0dbf14a803e85aeedb014885c074144889c131d2e85b8a9dfd810da114a803ffff0100488b0532cbba078b480c2b481083f9050f82e10100008b54242c488d7424284889f1e88a36b1004889f1e80237b10084c00f84b6010000488b056b50b407",
    },
    Check {
        what: "model lookup",
        at: MODEL_LOOKUP,
        hex: "565755534885c9744b448b15b46461074d85d2743f4989d14889c831d249f7f24c8d1599646107486bd258428b44120c4885c0741f4a8d54120848c1e0034c8b",
    },
    Check {
        what: "vehicle metadata store",
        at: VEHMETA_CHECK_SPAWNABLE,
        hex: "56488b1528c8850a4885d20f94c04885c9410f94c04108c00f85ab000000807a20017506807a2101753e8b42144885c00f8493000000488b52184c8b057fd7ab0a",
    },
    Check {
        what: "localized text",
        at: TEXT_GET_LOCALIZED,
        hex: "4883ec284189d089ca488d4c242048b800000000ffffffff488901e8509da8ff",
    },
    Check {
        what: "vehicle factory spawn",
        at: VEHFACTORY_QUEUE_SPAWN,
        hex: "4881ec88000000c4c17c10014c8d4c2460c4c17c1101c5fc1002488d542440c5fc1102c5fc1001488d4c2420c5fc1101",
    },
    Check {
        what: "streaming request load",
        at: STREAMING_REQUEST_LOAD,
        hex: "564883ec60895424484889cef7d266c7010000f7c2ffff3f00744d488d442450c5f857c04c8d4c244c4c8d057c62fc06",
    },
    Check { what: "streaming is loaded", at: STREAMING_IS_LOADED, hex: "e92b2b6c01" },
    Check {
        what: "streaming release",
        at: STREAMING_RELEASE_REQ,
        hex: "564883ec200fb701a9ff3f000075064883c4205ec34889cee8c3a320fb66c706",
    },
    Check {
        what: "spawn desc init",
        at: SPAWN_DESC_INIT,
        hex: "5657534883ec30c5f82974242031c0c5f857c04889ce880148894108806110fec7411816cf8fe3c7411cffffffffc5f8",
    },
    Check {
        what: "spawn desc cleanup1",
        at: SPAWN_DESC_CLEANUP1,
        hex: "564883ec20488b41404885c0750e48c74140000000004883c4205ec34c8b0048",
    },
    Check { what: "spawn desc cleanup2", at: SPAWN_DESC_CLEANUP2, hex: "4885c90f8507000000c3" },
    Check {
        what: "get ground z",
        at: GET_GROUND_Z,
        hex: "41565657534881ec080e0000c578298424f00d0000c5f829bc24e00d0000c5f829b424d00d0000c4637921c110c4e339",
    },
    Check {
        what: "player world pos",
        at: PLAYER_WORLD_POS,
        hex: "4883ec38488b05cd31bc054889ca4885c0741bc5f8284070488d4c2420c5f829442420e808fbe2ff904883c438c3",
    },
    Check {
        what: "warp ped into vehicle",
        at: WARP_PED_INTO_VEHICLE,
        hex: "41574156565755534883ec384489cd4589c64889d64989cfe8a3dff5fc4885c00f84d3000000418b9f9c0000004889c7",
    },
    Check {
        what: "delete entity",
        at: ENTITY_DELETE_DEFERRED,
        hex: "564883ec204889ce8b899c000000e84dbb3c044885c07412f00fbaa8a4060000",
    },
    Check {
        what: "resolve entity id",
        at: RESOLVE_ENTITY_ID,
        hex: "89c825ffff01003dffff0100744fba110500004c8d05d6dbde05c4e268f7d149",
    },
    // NPC / Ped Spawner & CModelInfo lookup
    Check {
        what: "ped creation desc init",
        at: PED_CREATION_DESC_INIT,
        hex: "56574883ec38c5f82974242031ff4889ce668939897904c6410800806109fc8b",
    },
    Check {
        what: "ped spawn npc entity",
        at: PED_SPAWN_NPC_ENTITY,
        hex: "5657534883ec30807908224889ce754a837e5400488d7e54751f8b560c488d5c",
    },
    Check {
        what: "ped stream outfit req",
        at: PED_STREAM_OUTFIT_REQ,
        hex: "4156565755534883ec708954244866c70100008951044889ce498b0048894108",
    },
    Check {
        what: "ped release outfit req",
        at: PED_RELEASE_OUTFIT_REQ,
        hex: "564883ec204889cee8134f53ff4889f14883c4205ee9064f53ffcccccccccccc",
    },
    Check {
        what: "ped default outfit id",
        at: PED_DEFAULT_OUTFIT_ID,
        hex: "565755534883ec284889cec74108000003ff48c70100000000c641080489d144",
    },
    Check {
        what: "ped find outfit entry",
        at: PED_FIND_OUTFIT_ENTRY,
        hex: "564883ec2089d6e8a4c833ff4885c0741e8a889900000080e10780f906751048",
    },
    Check {
        what: "ped resolve outfit id",
        at: PED_RESOLVE_OUTFIT_ID,
        hex: "564883ec2048b800000000000003ff4489014889ce4889410489d0f7d0a9ffff",
    },
    Check {
        what: "ped add to world",
        at: PED_ADD_TO_WORLD,
        hex: "56534883ec584489c34189d08b157eb18b0931c04531c94889ce66c7442430ff",
    },
    Check {
        what: "model get base info",
        at: MODEL_GET_BASE_INFO,
        hex: "81e1ffff3f0081f9ffff3f00743b488b05db32840289ca4189c9c1ea034183e1",
    },
    // Live Clothing / Wardrobe
    Check {
        what: "ped clothing bucket",
        at: PED_CLOTHING_BUCKET,
        hex: "564883ec2031d24531c031f6e86f6392fd4885c0740e81b8640200007606a7f6400f95c689f04883c4205ec3",
    },
    Check {
        what: "clothing build id",
        at: CLOTHING_BUILD_ID,
        hex: "565755534883ec284489c58911c741040000000066c7410900034889cec6410bff4489c389d740c0e504408869084489",
    },
    Check {
        what: "clothing is loaded",
        at: CLOTHING_IS_LOADED,
        hex: "56574883ec288339000f84b0000000488d7424204889ca4889f1e821da7d008b",
    },
    Check {
        what: "clothing stream async",
        at: CLOTHING_STREAM_ASYNC,
        hex: "56574883ec784c89c84c8b8c24b80000004889cf488b8c24b00000004889d6488d542450c4c17c10014c8d4c2430c5fc",
    },
    Check {
        what: "clothing equip",
        at: CLOTHING_EQUIP,
        hex: "5657534881ec90000000488bb424d8000000488b8424d00000004c8d5424704c8d5c2450c5fc1006c4c17c1102c5fc10",
    },
    Check {
        what: "clothing remove item",
        at: CLOTHING_REMOVE_ITEM,
        hex: "565755534883ec284489c389d689cde8dc3260ff4885c0742389e94889c7e86d",
    },
    Check {
        what: "clothing remove outfit",
        at: CLOTHING_REMOVE_OUTFIT,
        hex: "5657534883ec2089d689cbe810cc83fe4885c0741f89d94889c7e8a1d96a0244",
    },
    Check { what: "outfit store", at: OUTFIT_STORE_GET, hex: "0fb6c1488d0440c1e0044803053fb9d006c3" },
    Check {
        what: "clothing store",
        at: CLOTHING_STORE_GET,
        hex: "56534883ec2889cb488d0d299c66094889d6e849a1d9ff488b05c2bc8e0a0fb6",
    },
    Check {
        what: "clothing category walk",
        at: CLOTHING_GET_CATEGORY,
        hex: "56534883ec284889ce89d389d14489c2e8fbb121fc4885c074128b481885c9750d8b500485d2740489d9ebe431c9890e",
    },
    Check {
        what: "ped gender component",
        at: PED_GENDER_COMPONENT,
        hex: "89c82500003e003d00000600753a81e1ffff01000faf0d615dd605488b05665dd60583c1120fb70448483dffff000074",
    },
    Check {
        what: "itemdb ui lookup",
        at: ITEMDB_UI_LOOKUP,
        hex: "5657534883ec204889ce4889d14889d7e86b01000089c3e8f40b2afd84c0740b89d9e8a9bac9ff84c07563488b056e9851074885c074570fb790180100004885",
    },
    Check {
        what: "itemdb item lookup",
        at: ITEMDB_ITEM_LOOKUP,
        hex: "56574883ec2889d64889cfe880fbe1ff84c0741389f1e835aa81024885ff0f94c108c17407eb514885ff744c0fb74f60",
    },
    Check {
        what: "itemdb bundle lookup",
        at: ITEMDB_BUNDLE_LOOKUP,
        hex: "564885c97459440fb741784d85c0744f488b49704d89c14889c84d89ca49d1ea4d89d34c89d649c1e30548f7d64e8d5c",
    },
    Check {
        what: "wardrobe catalog db",
        at: CATALOG_GET_CATEGORIES,
        hex: "4157415641554154565755534883ec58488b0539d9d1064885c0751631ff4889f84883c4585b5d5f5e415c415d415e41",
    },
    // Cash reward path
    Check { what: "player inventory", at: PLAYER_INVENTORY, hex: "488b053187c7074885c0740b8b889c000000e959ed5ffd31c0c3" },
    Check { what: "cash count", at: CASH_IN, hex: "564883ec2089d689ca488b0db8c6a307e8aba6fdff4889c189f24883c4205ee90c000000" },
    Check { what: "cash item", at: 0x2ee_6540, hex: "4189d0ba8370407ce9b389c3fd" },
    Check {
        what: "reward grant",
        at: GRANT_REWARD,
        hex: "41565657534883ec284d89ce4c89c74889d64889cbe886643f0384c074154889d9e8fa9754fe4883380074254883780800741e458a0e4889d94889f24989f84180c9024883c4285b5f5e415ee91f0000008b05e9d2f50889064883c4285b5f5e415ec3",
    },
    Check {
        what: "reward transaction",
        at: 0x1bd_fab0,
        hex: "41574156415541545657534881ec80000000c5f82974247044884c242f4889cfc5c857f64889d6498b4008498b480d488944243848894c243d488d0d30f2b204",
    },
    Check {
        what: "reward lookup",
        at: 0x31_2600,
        hex: "4885c9744c440fb741204d85c07442488b49184d89c24d89c14889c849d1e94d6bd97042391418730b49f7d14a8d4418704d01d14d89ca4d85c97fe04d6bc0704c01c14839c87409391075054883c008c331c0c3",
    },
    Check {
        what: "reward request",
        at: 0x332_fe45,
        hex: "488b0dac8388074889c389ea488d05c8ee3d03c5f857c048c744243000000000c74424388b24b743c644243c004889442428896c2440c5fc11442444c744246400000000c5f877e86f27fefc4885c0",
    },
    Check {
        what: "reward package",
        at: 0x1ce_8d10,
        hex: "4157415641554154565755534881ec98010000c5f829b42480010000488d05eddbec084889cf4d89ce4c89c689d548898424880000008b591889d9e870641e018b1085d274244889f1c5f828b424800100004881c4980100005b5d5f5e415c415d415e415fe986ce1c01488b0d77f4ec0889dae8789862fe4885c00f84f80600",
    },
    // Time scale & World gravity
    Check {
        what: "time set scale",
        at: TIME_SET_SCALE,
        hex: "4883ec18c5f8293424803db82aa60500757bc5fa11052a31f402833ddf20ce0600c5fa10351731f402c5fa102d1731f4",
    },
    Check {
        what: "physics set gravity",
        at: PHYSICS_SET_GRAVITY,
        hex: "c5f82801c5e857d2c4e2791825b7486100c5f859c8c4e3710cca08c5f37cc9c5f37cc9c5f852d1c5e859dac5e059d9c4",
    },
    Check {
        what: "ped jump gravity",
        at: PED_JUMP_GRAVITY_GET,
        hex: "4883ec28b9f906c6b0e82252b400488d0ddfbc7b05488d15d4bc7b0584c0480f",
    },
    Check {
        what: "ped jump config",
        at: PED_JUMP_CONFIG,
        hex: "4883ec28e80787db02488d88c00c00004885c0480f45c148",
    },
    // Infinite ammo & bottomless clip
    Check {
        what: "equipped weapon",
        at: PED_GET_EQUIPPED_WEAPON,
        hex: "56574883ec288bb19c0000004889cf89f1e88a835c044885c07422488b8088000000488d1557d7090a4885c0480f45d0",
    },
    Check {
        what: "vehicle weapon",
        at: VEH_GET_WEAPON,
        hex: "56574883ec2831c04885d2740a48833db3cf050a0075074883c4285f5ec34c89ce4c89c7e8a71042044885c07417488b",
    },
    Check {
        what: "set ammo in clip",
        at: WEAPON_SET_AMMO_IN_CLIP,
        hex: "41574156565755534883ec28f681cb110000020f84a50000000fb78130030000448b8938030000448bb1a01100004889",
    },
    Check {
        what: "ped weapon manager",
        at: PED_WEAPON_MGR,
        hex: "4883ec28e8170000004885c07409488b40184883c428c331",
    },
    Check {
        what: "ped infinite clip flag",
        at: PED_HAS_INF_CLIP,
        hex: "4883ec284885c9742580793003751f8b899c000000e8c68ddc034885c0740f8a884e0400",
    },
    Check {
        what: "inventory infinite ammo flag",
        at: INV_HAS_INF_AMMO,
        hex: "534883ec204889c88a89bd0200008a98bc020000d0c130cb80e103c0c30480c1",
    },
    // Infinite stamina
    Check {
        what: "ecs slot 46",
        at: ECS_SLOT46,
        hex: "89c82500003e003d00000600753a81e1ffff01000faf0dc1dde105488b05c6dde10583c1460fb70448483dffff000074",
    },
    Check {
        what: "task tree find",
        at: TASK_TREE_FIND,
        hex: "448b41104183f8ff0f851200000031c0c3cccccccccccccccccccccccccccccc8b05f257cf024c8d0da365a10548c1e0",
    },
    Check {
        what: "stamina check",
        at: STAMINA_CHECK,
        hex: "56574883ec284889ce488b89f00100004885c974664889d7ba43010000e87e3a4ffe488b8ef0010000ba44010000e86d",
    },
    // Map GPS waypoint teleport
    Check {
        what: "gps waypoint get",
        at: GPS_WAYPOINT_GET,
        hex: "488b05011b7706c3cccccccccccccccc",
    },
    Check {
        what: "gps waypoint active",
        at: GPS_WAYPOINT_ACTIVE,
        hex: "48837908000f95c00a412ec3cccccccc",
    },
    Check {
        what: "gps waypoint set",
        at: GPS_WAYPOINT_SET,
        hex: "41574156565755534883ec78c5f8297c2460c5f829742450488b41084c89c34889ce488d79084885c0743d80b84a0100",
    },
    // Fog-of-War reveal
    Check {
        what: "fog draw",
        at: FOG_DRAW_CHECK,
        hex: "c5f82e35d89dee04448a2dc9ab37060f92c04180f5014120c5eb034531edc5f8",
    },
    Check {
        what: "fog sync",
        at: FOG_SYNC_CHECK,
        hex: "5c43af068a054743af0688056043af064863057143af064885c07e1b488b0d5d",
    },
    // Live Camera FOV, Free-Cam hook & Streaming/LOD Focus
    Check {
        what: "camera viewport update",
        at: CAMERA_VIEWPORT_UPDATE,
        hex: "41565657534883ec48c5f8297424304c89c64889d34889cf4885d2740b488b034889d9ff5020eb0231c04889f1488986",
    },
    Check {
        what: "focus set pos and vel",
        at: FOCUS_SET_POS_AND_VEL,
        hex: "c705b66f3f0802000000c5f82801c5f82905ba6f3f08c5f82802c5f82905be6f",
    },
    Check {
        what: "focus set pop override",
        at: FOCUS_SET_POP_OVERRIDE,
        hex: "443905d96f3f087f1f448905d06f3f08c5f82801c5f82905a46f3f08c5f82802",
    },
    Check {
        what: "focus clear pop override",
        at: FOCUS_CLEAR_POP_OVERRIDE,
        hex: "390daa6f3f08750ac7059e6f3f0800000000c3cccccccccc",
    },
    Check {
        what: "focus clear default",
        at: FOCUS_CLEAR_DEFAULT,
        hex: "c705161a2d0500000000c3cccccccccc",
    },
    // Live Tunable Manager
    Check {
        what: "tunable register",
        at: TUNABLE_REGISTER,
        hex: "41565657534883ec284889cb488b0df5254e074489c64889d74885c97519b918000000e808e0d1034889c14885c0751e",
    },
    Check {
        what: "tunable par struct",
        at: TUNABLE_GET_PAR_STRUCT,
        hex: "4885c97407488b0148ff6010488b058dd0d805c3cccccccc",
    },
    Check {
        what: "par obf name lookup",
        at: PAR_FIND_OBF_NAME,
        hex: "448b05b1ebbf0431c04585c0747385c9746f41ffc8488b05a4ebbf044489c221ca4989d149c1e104468b0c084585c941",
    },
    Check {
        what: "at hash namespace find",
        at: AT_HASH_NS_FIND,
        hex: "4157415641554154565755534883ec588954242c85d20f848c00000065488b04255800000089ce4c8b20498b8424b810",
    },
    // Give Weapons & Live Weapon Catalog
    Check {
        what: "weapon meta lookup",
        at: WEAPON_META_LOOKUP,
        hex: "4157415641545657534883ec2885c90f84f5000000488b1514188a0a4885d20f84e5000000807a200189ce7506807a210175418b42144885c00f84cb00000048",
    },
    Check {
        what: "ped get inventory",
        at: PED_GET_INVENTORY,
        hex: "4883ec28e8170000004885c07409488b40184883c428c331c0ebf7",
    },
    Check {
        what: "give weapon to inventory",
        at: GIVE_WEAPON_TO_INVENTORY,
        hex: "4157415641554154565755534881ecd80000004c89c74989d64c8d4424484c89ce4989cf4889fa49c70000000000e88dfcffff84c00f84a9010000408aaf8100",
    },
    Check {
        what: "set current ped weapon",
        at: SET_CURRENT_PED_WEAPON,
        hex: "41574156565755534883ec284885c90f84990000004889cf8b899c0000004489ce4489c389d5e8558260004885c0747e4889f989eae8e6bb04fd4885c0746f49",
    },
    Check {
        what: "weapon max ammo",
        at: WEAPON_MAX_AMMO,
        hex: "56574881ec98000000488d051084710989d648c74424200000000048894424284d85c075174889cf89f131d2e89fb9e9014889f94989c04885c0745b488d7c24",
    },
    // Vehicle Speedometer / Telemetry
    Check {
        what: "ped vehicle if seated",
        at: PED_VEHICLE_IF_SEATED,
        hex: "4883ec28e8270000004885c0740ff640",
    },
    Check {
        what: "ecs dynamic kind 52",
        at: ECS_DYN_KIND52,
        hex: "b811050000488d15243cb005c4e278f7",
    },
    Check {
        what: "entity velocity",
        at: ENTITY_GET_VELOCITY,
        hex: "56574883ec484889d6488d5424304889",
    },
    Check {
        what: "vehicle transmission",
        at: VEH_TRANSMISSION,
        hex: "89c82500003e003d00000400753a81e1",
    },
    Check {
        what: "vehicle controls",
        at: VEH_CONTROLS,
        hex: "89c82500003e003d00000400753a81e1",
    },
    Check {
        what: "vehicle throttle",
        at: VEH_GET_THROTTLE,
        hex: "4883ec28488d54242049b800000000dc",
    },
    Check {
        what: "vehicle brake",
        at: VEH_GET_BRAKE,
        hex: "4883ec28488d54242049b8000000003c",
    },
    Check {
        what: "vehicle handbrake",
        at: VEH_IS_HANDBRAKE,
        hex: "564883ec30488d74242849b800000000",
    },
    Check {
        what: "vehicle steering",
        at: VEH_GET_STEERING,
        hex: "564883ec40c5f829742430488d542428",
    },
    Check {
        what: "vehicle health frac",
        at: VEH_GET_HEALTH_FRAC,
        hex: "4883ec28e8877fb6ff4885c0740ac5fa",
    },
    Check {
        what: "vehicle display name hash",
        at: VEH_GET_DISPLAY_NAME_HASH,
        hex: "56574883ec284c8b05d37ee7054d85c0",
    },
    Check {
        what: "vehicle make name hash",
        at: VEH_GET_MAKE_NAME_HASH,
        hex: "56574883ec284c8b05c37fe7054d85c0",
    },
    // Native invincibility, fortified health, visibility, clean teleport, vehicle physics, wanted max, lightning, blackout & timecycle visual modes
    Check {
        what: "entity enable invincibility",
        at: ENTITY_ENABLE_INVINCIBILITY,
        hex: "564883ec504885c9746d4889ce8b899c000000e898cd45004885c07413804817",
    },
    Check {
        what: "entity disable invincibility",
        at: ENTITY_DISABLE_INVINCIBILITY,
        hex: "564883ec504885c9746d4889ce8b899c000000e8d8c445004885c07413806017",
    },
    Check {
        what: "entity set full invincible",
        at: ENTITY_SET_FULL_INVINCIBLE,
        hex: "5657534883ec204489c34889d74889ce4584c0742cba01000000e80109000048",
    },
    Check {
        what: "entity apply damage proof mask",
        at: ENTITY_APPLY_DAMAGE_PROOF_MASK,
        hex: "5657534883ec504889cf8b899c00000089d6e8d9edb2034885c0752c4889f9e8",
    },
    Check {
        what: "ecs damageable component",
        at: ECS_GET_DAMAGEABLE_COMPONENT,
        hex: "b811050000488d15645db705c4e278f7c14c69c038020000418b44101485c074",
    },
    Check {
        what: "entity ensure damageable component",
        at: ENTITY_ENSURE_DAMAGEABLE_COMPONENT,
        hex: "56574883ec484889cf8b8a9c0000004889d6e8297a5e034885c074074883c448",
    },
    Check {
        what: "vehicle damage flags",
        at: VEH_SET_DAMAGE_FLAG_BIT1 + 0x5c,
        hex: "8a88b002000080f30100db80e1fd08d98888b00200004883",
    },
    Check {
        what: "vehicle ecs component manager",
        at: VEH_SET_DAMAGE_FLAG_BIT1 + 0x82,
        hex: "488b0d27cffd07b0014889f2",
    },
    Check {
        what: "entity ensure proofs component",
        at: ENTITY_ENSURE_PROOFS_COMPONENT,
        hex: "56448b819c000000b8110500004889ca",
    },
    Check {
        what: "entity get proofs component",
        at: ENTITY_GET_PROOFS_COMPONENT,
        hex: "b811050000488d1564187e0ac4e278f7",
    },
    Check {
        what: "ped apply jump launch velocity",
        at: PED_APPLY_JUMP_LAUNCH_VELOCITY,
        hex: "4156565755534883ec60c5f829742450448bb29c0000004889ce4489c54889d7",
    },
    Check {
        what: "ecs component slot 32",
        at: ECS_GET_COMPONENT_SLOT32,
        hex: "89c82500003e003d00000600753a81e1ffff01000faf0da1b1d505488b05a6b1",
    },
    Check {
        what: "ped fortified health",
        at: PED_SET_FORTIFIED_HEALTH,
        hex: "41565657534883ec284885c974564489c389d64889cf84d275108b8f9c000000",
    },
    Check {
        what: "entity set world pos",
        at: ENTITY_SET_WORLD_POS,
        hex: "4157415641554154565755534883ec58408aac24c00000004889ce4489cb4889",
    },
    Check {
        what: "vehicle set world pos",
        at: VEH_SET_WORLD_POS,
        hex: "5657534881ec900000008a9c24d0000000448844243044884c24314889ce885c",
    },
    Check {
        what: "vehicle set forward speed",
        at: VEH_SET_FORWARD_SPEED,
        hex: "415741564154565755534881ecb0000000c5f829b424a0000000488b71084889",
    },
    Check {
        what: "physics set linear velocity",
        at: PHYS_SET_LINEAR_VELOCITY,
        hex: "56574883ec48488b41084889ce4889d74883e0f0488b48384885c97418837910",
    },
    Check {
        what: "entity render visibility",
        at: ENTITY_SET_RENDER_VISIBILITY,
        hex: "534883ec204885c974218b899c00000089d3e849eb0d034885c0740f4889c189",
    },
    Check {
        what: "wanted set max level",
        at: WANTED_SET_MAX_LEVEL,
        hex: "56574883ec28890d40167f0483f9067c138b0d255c6104890d2b167f044883c4285f5ec3",
    },
    Check {
        what: "weather clear override",
        at: WEATHER_CLEAR_OVERRIDE,
        hex: "833de1437d0800785ec705d5437d08ffffffff8b0d83417d0885c9780aba0100",
    },
    Check {
        what: "force lightning flash",
        at: FORCE_LIGHTNING_FLASH,
        hex: "c60509a8730701c3",
    },
    Check {
        what: "force lightning strike",
        at: FORCE_LIGHTNING_STRIKE,
        hex: "b001c7050851720603000000c5fa100de40c3d058805f7507206c5f82801c5f829055a517206",
    },
    Check {
        what: "powergrid get zone power",
        at: POWERGRID_GET_ZONE_POWER,
        hex: "564883ec20c5fa100d6bb1f705390d39cc4d07765a488b1534cc4d0789c8c5f857c0488d0c408a44",
    },
    Check {
        what: "timecycle set modifier",
        at: TIMECYCLE_SET_MODIFIER,
        hex: "4883ec2889ca488d0d3332f206e8aee9a5fc89056c84f206c7056a84f206ffff",
    },
    Check {
        what: "timecycle clear modifier",
        at: TIMECYCLE_CLEAR_MODIFIER,
        hex: "48b8ffffffff0000803fb903000000488905ae5bf106c705ac5bf106ffffffffc605b15bf10600e98479f401",
    },
    // Vehicle anti-theft tracker removal
    Check {
        what: "vehicle mod component",
        at: VEH_GET_MOD_COMPONENT,
        hex: "89c82500003e003d00000400753a81e1ffff01000faf0d795ed505488b057e5ed50583c11e0fb70448483dffff000074",
    },
    Check {
        what: "vehicle get mod by slot",
        at: VEH_GET_MOD_BY_SLOT,
        hex: "41574156415541545657534883ec304889ce89d14489c7e8f433c20331c94885c07449448bb0040300004d85f6743d4c",
    },
    Check {
        what: "vehicle remove mod by hash",
        at: VEH_REMOVE_MOD_BY_HASH,
        hex: "41574156565755534883ec684889ce488b49084489c389d5e863031b014885c00f84490200008b8e04030000488b9608",
    },
    Check {
        what: "ecs dynamic kind 63",
        at: ECS_GET_DYNAMIC_KIND_63,
        hex: "b811050000488d1524bcd005c4e278f7c14c69c038020000418b44101485c074414c01c2440fb642774181f8ff000000",
    },
    Check {
        what: "vehicle security component",
        at: VEH_GET_SECURITY_COMPONENT,
        hex: "b811050000488d1584eabf05c4e278f7c14c69c038020000418b44101485c0742e4c01c2440fb642564181f8ff000000",
    },
    Check {
        what: "vehicle tracker reset state",
        at: VEH_TRACKER_RESET_STATE,
        hex: "8061287f806129fcc3",
    },
    Check {
        what: "vehicle tracker init pool ref",
        at: VEH_TRACKER_INIT_POOL_REF,
        hex: "5657534883ec604885d27406807a300274084883c4605b5f5ec34c8b05dfff41094889d04889d331d2488d7424284889cf492b00458b480849f7f1498b502825",
    },
];

/// Checks required for live Vehicle Speedometer telemetry.
const SPEEDO_CHECKS: [&str; 18] = [
    "task queue",
    "closure copy",
    "empty function",
    "player ped",
    "vehicle parts",
    "localized text",
    "ped vehicle if seated",
    "ecs dynamic kind 52",
    "entity velocity",
    "vehicle transmission",
    "vehicle controls",
    "vehicle throttle",
    "vehicle brake",
    "vehicle handbrake",
    "vehicle steering",
    "vehicle health frac",
    "vehicle display name hash",
    "vehicle make name hash",
];

/// The checks every cheat needs (the queue and the player).
const ALWAYS: [&str; 4] = ["task queue", "closure copy", "empty function", "player ped"];

/// The checks of each cheat besides [`ALWAYS`].
fn needs(cheat: Cheat) -> &'static [&'static str] {
    match cheat {
        Cheat::Heal => &["heal cheat", "heal guard", "health refill", "health component", "health values"],
        Cheat::GodMode(_) => &[
            "heal cheat",
            "heal guard",
            "health refill",
            "health component",
            "health values",
            "entity enable invincibility",
            "entity disable invincibility",
            "entity set full invincible",
            "entity apply damage proof mask",
            "ecs damageable component",
        ],
        Cheat::FortifiedHealth(_) => &["ped fortified health"],
        Cheat::Invisible(_) => &["entity render visibility"],
        Cheat::SuperJump(_) => &[
            "ped jump config",
            "ecs slot 46",
            "task tree find",
            "ped apply jump launch velocity",
            "ecs component slot 32",
            "ecs dynamic kind 52",
            "entity velocity",
            "physics set linear velocity",
        ],
        Cheat::ClearWanted => &["set wanted level", "wanted component", "raise wanted level"],
        Cheat::NeverWanted(_) => &["set wanted level", "wanted component", "raise wanted level", "wanted set max level"],
        Cheat::UnlockSixStar(_) => &["wanted set max level"],
        Cheat::WantedUp => &["raise wanted level", "wanted component"],
        Cheat::WantedDown => &["lower wanted level", "wanted component", "raise wanted level"],
        Cheat::RepairVehicle => &["vehicle repair cheat", "vehicle repair", "vehicle parts", "part repair"],
        Cheat::VehicleGodMode(_) => &[
            "vehicle repair cheat",
            "vehicle repair",
            "vehicle parts",
            "part repair",
            "ecs damageable component",
            "entity ensure damageable component",
            "vehicle damage flags",
            "vehicle ecs component manager",
            "entity ensure proofs component",
            "entity get proofs component",
        ],
        Cheat::NoVehicleTracker(_) => &[
            "vehicle repair cheat",
            "vehicle mod component",
            "vehicle get mod by slot",
            "vehicle remove mod by hash",
            "ecs dynamic kind 63",
            "vehicle security component",
            "vehicle tracker reset state",
            "vehicle tracker init pool ref",
        ],
        Cheat::VehicleBoost => &["vehicle repair cheat", "ecs dynamic kind 52", "entity velocity", "vehicle set forward speed"],
        Cheat::VehicleSuperBrake => &["vehicle repair cheat", "ecs dynamic kind 52", "vehicle set forward speed", "physics set linear velocity"],
        Cheat::VehicleJump => &["vehicle repair cheat", "ecs dynamic kind 52", "entity velocity", "physics set linear velocity"],
        Cheat::FlipVehicle => &["vehicle repair cheat"],
        Cheat::DeleteVehicle => &["vehicle repair cheat", "delete entity", "resolve entity id"],
        Cheat::WarpIntoLastVehicle => &["warp ped into vehicle", "resolve entity id"],
        Cheat::NextWeather => &["next weather"],
        Cheat::SetWeather { .. } => &["set weather immediate", "weather table"],
        Cheat::ClearWeatherOverride => &["weather clear override", "weather table"],
        Cheat::ForceLightning(_) => &["force lightning flash", "force lightning strike", "player world pos", "get ground z"],
        Cheat::CityBlackout(_) => &["powergrid get zone power"],
        Cheat::SetVisualMode { .. } => &["timecycle set modifier", "timecycle clear modifier"],
        Cheat::SetSnow(_) => &[
            "fallen snow init",
            "fallen snow coverage",
            "fallen snow bind cov",
            "fallen snow load tex",
            "fallen snow get wet",
            "fallen snow get wet2",
            "weather snow update",
            "weather temp update",
            "weather wetness update",
            "wind set speed",
            "weather ptfx density",
            "weather ptfx hail",
            "weather ptfx build gpu",
            "weather ptfx store gpu",
            "weather ptfx pack emitters",
        ],
        Cheat::SetHour(_) | Cheat::SetTime { .. } => &["advance clock", "set clock thunk", "set clock"],
        Cheat::FreezeTime(_) => &["clock update"],
        Cheat::SetTimeScale(_) => &["time set scale"],
        Cheat::SetGravity(_) => &["physics set gravity", "ped jump gravity", "ped jump config"],
        Cheat::InfiniteAmmo(_) => &[
            "equipped weapon",
            "vehicle weapon",
            "set ammo in clip",
            "ped weapon manager",
            "ped infinite clip flag",
            "inventory infinite ammo flag",
        ],
        Cheat::InfiniteStamina(_) => &["ecs slot 46", "task tree find", "stamina check"],
        Cheat::TeleportWaypoint => &[
            "gps waypoint get",
            "gps waypoint active",
            "gps waypoint set",
            "get ground z",
            "entity set world pos",
            "vehicle set world pos",
        ],
        Cheat::RevealMap(_) => &["fog draw", "fog sync"],
        Cheat::FreeCam(_) => &[
            "camera viewport update",
            "focus set pos and vel",
            "focus set pop override",
            "focus clear pop override",
            "focus clear default",
        ],
        Cheat::TeleportToFreeCam => &["camera viewport update", "entity set world pos", "vehicle set world pos"],
        Cheat::RefreshTunables => &["tunable register", "tunable par struct", "par obf name lookup", "at hash namespace find"],
        Cheat::ApplyTunableEdit => &["tunable register", "tunable par struct"],
        Cheat::SpawnVehicle { .. } => &[
            "vehicle spawner",
            "model lookup",
            "vehicle factory spawn",
            "streaming request load",
            "streaming is loaded",
            "streaming release",
            "spawn desc init",
            "spawn desc cleanup1",
            "spawn desc cleanup2",
            "get ground z",
            "player world pos",
            "warp ped into vehicle",
        ],
        Cheat::SpawnPed { .. } => &[
            "model lookup",
            "streaming request load",
            "streaming is loaded",
            "streaming release",
            "get ground z",
            "player world pos",
            "ped creation desc init",
            "ped spawn npc entity",
            "ped stream outfit req",
            "ped release outfit req",
            "ped default outfit id",
            "ped find outfit entry",
            "ped resolve outfit id",
            "ped add to world",
        ],
        Cheat::DeleteLastPed => &["delete entity", "resolve entity id"],
        Cheat::GiveWeapon { .. } => &[
            "weapon meta lookup",
            "ped get inventory",
            "give weapon to inventory",
            "set current ped weapon",
            "weapon max ammo",
            "ped weapon manager",
            "itemdb item lookup",
            "reward grant",
        ],
        Cheat::AddCash => &[
            "player inventory",
            "cash count",
            "cash item",
            "reward grant",
            "reward transaction",
            "reward lookup",
            "reward request",
            "reward package",
        ],
        Cheat::EquipClothing { .. } => &[
            "ped clothing bucket",
            "clothing build id",
            "clothing is loaded",
            "clothing stream async",
            "clothing equip",
            "copy 12 bytes",
        ],
        Cheat::RemoveClothing { .. } => &["clothing remove item", "clothing remove outfit"],
        Cheat::RefreshCatalogs => &[
            "vehicle metadata store",
            "weapon meta lookup",
            "localized text",
            "weather table",
            "ped clothing bucket",
            "ped gender component",
            "outfit store",
            "clothing store",
            "clothing category walk",
            "itemdb ui lookup",
            "itemdb item lookup",
            "itemdb bundle lookup",
            "wardrobe catalog db",
            "model lookup",
            "model get base info",
            "ped find outfit entry",
        ],
    }
}

/// `hex` as bytes.
fn bytes(hex: &str) -> Vec<u8> {
    (0..hex.len() / 2).filter_map(|i| u8::from_str_radix(hex.get(2 * i..2 * i + 2)?, 16).ok()).collect()
}

/// `n` bytes of our own process at `at`, if they can be read.
fn read(at: usize, n: usize) -> Option<Vec<u8>> {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut out = vec![0u8; n];
    let mut done = 0usize;
    // SAFETY: the kernel copies at most `n` bytes into `out`, and fails
    // where there is nothing to read.
    let ok = unsafe { ReadProcessMemory(GetCurrentProcess(), at as *const _, out.as_mut_ptr().cast(), n, &mut done) };
    (ok != 0 && done == n).then_some(out)
}

/// Read a null-terminated UTF-8/ASCII C string safely via `ReadProcessMemory`.
fn read_cstr(ptr: usize, max_len: usize) -> Option<String> {
    if ptr == 0 {
        return None;
    }
    // Read in small chunks so we never fail across a page boundary.
    let mut buf = Vec::with_capacity(max_len.min(128));
    let mut off = 0usize;
    while off < max_len {
        let chunk = (max_len - off).min(32);
        let Some(bytes) = read(ptr + off, chunk) else {
            if off == 0 {
                return None;
            }
            break;
        };
        if let Some(nul) = bytes.iter().position(|&b| b == 0) {
            buf.extend_from_slice(&bytes[..nul]);
            break;
        }
        buf.extend_from_slice(&bytes);
        off += chunk;
    }
    if buf.is_empty() {
        return None;
    }
    let s = String::from_utf8_lossy(&buf).trim().to_owned();
    if s.is_empty() || s.eq_ignore_ascii_case("NULL") {
        None
    } else {
        Some(s)
    }
}

/// Whether the game's code at `at` is `expected` as the loader left it.
fn same_code(at: usize, expected: &[u8]) -> Result<(), Option<usize>> {
    let live = read(at, expected.len()).ok_or(None)?;
    if victory_loader::same_code(&live, expected) {
        return Ok(());
    }
    Err(live.iter().zip(expected).position(|(a, b)| a != b))
}

/// Whether each cheat can be made in the image at `base`.
fn verify(base: usize) -> Vec<(Cheat, Result<(), String>)> {
    let mut differ: Vec<&str> = Vec::new();
    for c in &CHECKS {
        let skip = if c.at == RUN_IN_PHASE && victory_loader::queue_hook::hooked() == Some(Ok(())) {
            victory_loader::queue_hook::PROLOGUE.len()
        } else if c.at == CAMERA_VIEWPORT_UPDATE && victory_loader::camera_hook::hooked() == Some(Ok(())) {
            victory_loader::camera_hook::PROLOGUE.len()
        } else {
            0
        };
        if let Err(at) = same_code(base + c.at + skip, &bytes(c.hex)[skip..]).map_err(|at| at.map(|o| o + skip)) {
            let first = at.map_or("not readable".to_owned(), |o| format!("first difference at +{o:#x}"));
            tracing::info!(what = c.what, at = format_args!("{:#x}", c.at), first = %first, "title cheats: the game's code differs from the expected");
            differ.push(c.what);
        }
    }
    let speedo_ok = SPEEDO_CHECKS.iter().all(|n| !differ.contains(n));
    SPEEDO_VERIFIED.store(speedo_ok, Relaxed);
    Cheat::ALL
        .iter()
        .map(|&cheat| {
            let bad: Vec<&str> = ALWAYS.iter().chain(needs(cheat)).copied().filter(|n| differ.contains(n)).collect();
            let allowed = if bad.is_empty() {
                Ok(())
            } else {
                Err(format!("Not offered: the game's code is not the one expected ({}; another build of the game?).", bad.join(", ")))
            };
            (cheat, allowed)
        })
        .collect()
}

/// Standard RAGE case-insensitive Jenkins One-At-A-Time 32-bit hash.
fn joaat(s: &str) -> u32 {
    let mut h = 0u32;
    for b in s.bytes() {
        let c = b.to_ascii_lowercase();
        h = h.wrapping_add(u32::from(c));
        h = h.wrapping_add(h << 10);
        h ^= h >> 6;
    }
    h = h.wrapping_add(h << 3);
    h ^= h >> 11;
    h.wrapping_add(h << 15)
}

/// Known RAGE / GTA weather type names matched against `g_pWeatherTypeTable` hashes.
const KNOWN_WEATHER_NAMES: &[&str] = &[
    "EXTRASUNNY",
    "CLEAR",
    "CLOUDS",
    "SMOG",
    "FOGGY",
    "OVERCAST",
    "RAIN",
    "THUNDER",
    "CLEARING",
    "NEUTRAL",
    "SNOW",
    "BLIZZARD",
    "SNOWLIGHT",
    "XMAS",
    "HALLOWEEN",
    "SUNNY",
    "HIGHPRESSURE",
    "MISTY",
    "DRIZZLE",
    "SHOWER",
    "HURRICANE",
    "TROPICALSTORM",
    "TROPICAL_STORM",
    "SQUALL",
    "GALE",
    "WINDY",
    "SANDSTORM",
    "SLEET",
    "HAIL",
    "STORMY",
    "STORM",
    "HUMID",
    "HAZY",
    "HAZE",
    "FOG",
    "MIST",
    "RAIN_LIGHT",
    "RAIN_HEAVY",
    "LIGHT_RAIN",
    "HEAVY_RAIN",
    "THUNDERSTORM",
    "PARTLY_CLOUDY",
    "MOSTLY_CLOUDY",
    "MOSTLY_CLEAR",
    "OVERCASTDARK",
    "CLOUDS_HIGH",
    "CLEAR_NIGHT",
    "SUNNY_WINDY",
    "RAIN_STORM",
    "THUNDER_STORM",
    "DOWNPOUR",
    "MONSOON",
    "HEATWAVE",
    "SCORCHING",
    "BREEZY",
    "BREEZE",
    "CALM",
    "FAIR",
    "FINE",
    "DRY",
    "WET",
    "LIGHTNING",
    "CYCLONE",
    "TYPHOON",
    "SUPERCELL",
    "SPRINKLE",
    "SHOWERS",
    "SCATTERED_SHOWERS",
    "ISOLATED_THUNDERSTORMS",
    "SWAMP_FOG",
    "COASTAL_FOG",
    "MORNING_FOG",
    "DENSE_FOG",
    "MORNING_MIST",
    "INTERIOR",
    "UNDERWATER",
    "SPACE",
    "TEST",
    "DEFAULT",
    "CALIBRATION",
    "AM_OVERCAST_LIGHT",
    "AM_HighPressure",
    "AM_HighPressure_cool",
    "AM_Clear",
    "AM_Clear_cool",
    "AM_Sunny",
    "AM_Misty",
    "AM_PatchyMist",
    "AM_Fog",
    "AM_VeryFoggy",
    "AM_Scattered_Clouds",
    "AM_Clouds",
    "AM_Mixed",
    "AM_Mixed_Heavy",
    "AM_Overcast_Bright",
    "AM_Overcast",
    "AM_Haze",
    "AM_Haze_Cool",
    "AM_VeryHaze",
    "AM_HeavyRain",
    "AM_Rain",
    "AM_Shower",
    "AM_HeavyShowerA",
    "AM_HeavyShowerB",
    "AM_Drizzle",
    "AM_Thunder",
    "AM_Thunder_Lightning",
    "AM_Thunder_Storm",
    "AM_Tropical_Storm",
    "AM_Hurricane",
    "AM_Convection",
    "AM_Seafog",
    "AM_HighPressure_W",
    "AM_HighPressure_coolN_W",
    "AM_Clear_W",
    "AM_Clear_coolN_W",
    "AM_Sunny_W",
    "AM_Mixed_W",
    "AM_Misty_W",
    "AM_PatchyMist_W",
    "AM_Fog_W",
    "AM_VeryFoggy_W",
    "AM_Overcast_Bright_W",
    "AM_Scattered_Clouds_W",
    "AM_Drizzle_W",
    "AM_Shower_W",
    "AM_Convection_W",
    "AM_Seafog_W",
    "AM_HighPressure_Sp",
    "AM_HighPressure_CoolN_Sp",
    "AM_Clear_Sp",
    "AM_Sunny_Sp",
    "AM_Scattered_Clouds_Sp",
    "AM_Mixed_Sp",
    "AM_Overcast_Bright_Sp",
    "AM_Clouds_Sp",
    "AM_Drizzle_Sp",
    "AM_Rain_Sp",
    "AM_HeavyRain_Sp",
    "AM_Shower_Sp",
    "AM_Shower_Clear_Sp",
    "AM_Shower_Mixed_Sp",
    "AM_Shower_MixedH_Sp",
    "AM_Shower_Thin_Sp",
    "AM_Shower_Thick_Sp",
    "AM_Convection_Sp",
    "AM_Misty_Sp",
    "AM_PatchyMist_Sp",
    "AM_Fog_Sp",
    "AM_VeryFoggy_Sp",
    "AM_Seafog_Sp",
    "AM_HighPressure_Su",
    "AM_Clear_Su",
    "AM_Sunny_Su",
    "AM_Clear_Cool_Su",
    "AM_Scattered_Clouds_Su",
    "AM_Scattered_Cool_Clouds_Su",
    "AM_Clouds_Su",
    "AM_Haze_Su",
    "AM_Haze_Cool_Su",
    "AM_VeryHaze_Su",
    "AM_Mixed_Su",
    "AM_Mixed_Cool_Su",
    "AM_Mixed_Heavy_Su",
    "AM_Overcast_Bright_Su",
    "AM_Overcast_Bright_Cool_Su",
    "AM_Overcast_Su",
    "AM_Rain_Su",
    "AM_HeavyRain_Su",
    "AM_Shower_Su",
    "AM_Shower_Clear_Su",
    "AM_Shower_Mixed_Su",
    "AM_Shower_MixedH_Su",
    "AM_Shower_Thin_Su",
    "AM_Shower_Thick_Su",
    "AM_HeavyShowerA_Su",
    "AM_HeavyShowerB_Su",
    "AM_Drizzle_Su",
    "AM_Thunder_Su",
    "AM_Thunder_Thick_Su",
    "AM_Thunder_Lightning_Su",
    "AM_Thunder_Storm_Su",
    "AM_Tropical_Storm_Su",
    "AM_Convection_Su",
    "AM_HighPressure_Au",
    "AM_Clear_Au",
    "AM_Clear_Cool_Au",
    "AM_Sunny_Au",
    "AM_Scattered_Clouds_Au",
    "AM_Scattered_Clouds_Cool_Au",
    "AM_Clouds_Au",
    "AM_Mixed_Au",
    "AM_Mixed_Heavy_Au",
    "AM_Haze_Au",
    "AM_Overcast_Bright_Au",
    "AM_Overcast_Au",
    "AM_Rain_Au",
    "AM_HeavyRain_Au",
    "AM_Shower_Au",
    "AM_Shower_Clear_Au",
    "AM_Shower_Mixed_Au",
    "AM_Shower_MixedH_Au",
    "AM_Shower_Thin_Au",
    "AM_Shower_Thick_Au",
    "AM_HeavyShowerA_Au",
    "AM_HeavyShowerB_Au",
    "AM_Drizzle_Au",
    "AM_Thunder_Au",
    "AM_Thunder_Thick_Au",
    "AM_Thunder_Lightning_Au",
    "AM_Thunder_Storm_Au",
    "AM_Tropical_Storm_Au",
    "AM_Hurricane_Au",
    "AM_Misty_Au",
    "AM_PatchyMist_Au",
    "AM_Fog_Au",
    "AM_VeryFoggy_Au",
    "AM_Convection_Au",
    "AM_Seafog_Au",
];

/// Known clothing category names matched against `item + 0x18` hashes.
const KNOWN_CLOTHING_CATEGORIES: &[(&str, &str)] = &[
    ("HEAD", "Head"),
    ("HAIR", "Hair"),
    ("BEARD", "Facial Hair"),
    ("FACIAL_HAIR", "Facial Hair"),
    ("HAT", "Hats"),
    ("HATS", "Hats"),
    ("HEADWEAR", "Headwear"),
    ("GLASSES", "Eyewear"),
    ("EYEWEAR", "Eyewear"),
    ("MASK", "Masks"),
    ("MASKS", "Masks"),
    ("NECK", "Neckwear"),
    ("NECKWEAR", "Neckwear"),
    ("NECKLACE", "Necklaces"),
    ("SCARF", "Scarves"),
    ("EARRINGS", "Earrings"),
    ("TORSO", "Tops"),
    ("TOP", "Tops"),
    ("TOPS", "Tops"),
    ("UPPER", "Tops"),
    ("SHIRT", "Shirts"),
    ("SHIRTS", "Shirts"),
    ("TSHIRT", "T-Shirts"),
    ("JACKET", "Jackets"),
    ("JACKETS", "Jackets"),
    ("COAT", "Coats"),
    ("COATS", "Coats"),
    ("OUTERWEAR", "Outerwear"),
    ("VEST", "Vests"),
    ("VESTS", "Vests"),
    ("HOODIE", "Hoodies"),
    ("SWEATER", "Sweaters"),
    ("DRESS", "Dresses"),
    ("DRESSES", "Dresses"),
    ("SUIT", "Suits"),
    ("SUITS", "Suits"),
    ("FULLBODY", "Full Body"),
    ("OUTFIT", "Outfits"),
    ("PANTS", "Pants"),
    ("BOTTOM", "Bottoms"),
    ("BOTTOMS", "Bottoms"),
    ("LOWER", "Bottoms"),
    ("SHORTS", "Shorts"),
    ("SKIRT", "Skirts"),
    ("SKIRTS", "Skirts"),
    ("JEANS", "Jeans"),
    ("FEET", "Footwear"),
    ("FOOTWEAR", "Footwear"),
    ("SHOE", "Shoes"),
    ("SHOES", "Shoes"),
    ("BOOTS", "Boots"),
    ("SOCKS", "Socks"),
    ("GLOVES", "Gloves"),
    ("HANDS", "Hands"),
    ("WATCH", "Watches"),
    ("WATCHES", "Watches"),
    ("WRIST", "Wristwear"),
    ("BRACELET", "Bracelets"),
    ("RING", "Rings"),
    ("RINGS", "Rings"),
    ("BAG", "Bags"),
    ("BAGS", "Bags"),
    ("BACKPACK", "Backpacks"),
    ("BELT", "Belts"),
    ("BELTS", "Belts"),
    ("ACCESSORY", "Accessories"),
    ("ACCESSORIES", "Accessories"),
    ("ACCS", "Accessories"),
    ("UNDERWEAR", "Underwear"),
    ("SWIMWEAR", "Swimwear"),
    ("MAKEUP", "Makeup"),
    ("COSMETICS", "Cosmetics"),
    ("TATTOO", "Tattoos"),
    ("TATTOOS", "Tattoos"),
    ("ARMOR", "Armor"),
    ("PARACHUTE", "Parachute"),
    ("PLCLTHHEAD", "Head"),
    ("PLCLTHFEET", "Footwear"),
    ("PLCLTHACCS", "Accessories"),
    ("PLCLTHTOPS", "Tops"),
    ("PLCLTHBOTTOMS", "Bottoms"),
    ("PLCLTHCOSMETICS", "Cosmetics"),
    ("PLCLTHHAIR", "Hair"),
    ("PLCLTHOUTFIT", "Outfits"),
    ("CLOTHING_TOP", "Tops"),
    ("CLOTHING_BOTTOM", "Bottoms"),
    ("CLOTHING_SHOES", "Shoes"),
    ("CLOTHING_HAT", "Hats"),
    ("CLOTHING_GLASSES", "Eyewear"),
    ("CLOTHING_ACCESSORY", "Accessories"),
    ("CLOTHING_JACKET", "Jackets"),
    ("CLOTHING_SHIRT", "Shirts"),
    ("CLOTHING_PANTS", "Pants"),
    ("CLOTHING_BAG", "Bags"),
    ("CLOTHING_GLOVES", "Gloves"),
    ("CLOTHING_MASK", "Masks"),
    ("CLOTHING_WATCH", "Watches"),
    ("CLOTHING_JEWELRY", "Jewelry"),
    ("JEWELRY", "Jewelry"),
];

/// Generic RAGE weapon group / category identifiers matched against `CWeaponInfo`
/// group hashes and `CItemDatabase` category/group hashes.
const KNOWN_WEAPON_CATEGORIES: &[(&str, &str)] = &[
    ("GROUP_PISTOL", "Pistols"),
    ("GROUP_REVOLVER", "Pistols"),
    ("GROUP_SMG", "SMGs"),
    ("GROUP_RIFLE", "Rifles"),
    ("GROUP_ASSAULT_RIFLE", "Rifles"),
    ("GROUP_CARBINE", "Rifles"),
    ("GROUP_REPEATER", "Rifles"),
    ("GROUP_SHOTGUN", "Shotguns"),
    ("GROUP_SNIPER", "Sniper Rifles"),
    ("GROUP_MG", "Machine Guns"),
    ("GROUP_HEAVY", "Heavy"),
    ("GROUP_LAUNCHER", "Heavy"),
    ("GROUP_THROWN", "Throwables"),
    ("GROUP_THROWABLE", "Throwables"),
    ("GROUP_MELEE", "Melee"),
    ("GROUP_UNARMED", "Unarmed"),
    ("GROUP_BOW", "Bows"),
    ("GROUP_STUNGUN", "Special"),
    ("GROUP_FIREEXTINGUISHER", "Tools"),
    ("GROUP_PETROLCAN", "Tools"),
    ("GROUP_DIGISCANNER", "Tools"),
    ("GROUP_NIGHTVISION", "Gear"),
    ("GROUP_PARACHUTE", "Gear"),
    ("WEAPON_GROUP_PISTOL", "Pistols"),
    ("WEAPON_GROUP_REVOLVER", "Pistols"),
    ("WEAPON_GROUP_SMG", "SMGs"),
    ("WEAPON_GROUP_RIFLE", "Rifles"),
    ("WEAPON_GROUP_SHOTGUN", "Shotguns"),
    ("WEAPON_GROUP_SNIPER", "Sniper Rifles"),
    ("WEAPON_GROUP_MG", "Machine Guns"),
    ("WEAPON_GROUP_HEAVY", "Heavy"),
    ("WEAPON_GROUP_THROWN", "Throwables"),
    ("WEAPON_GROUP_MELEE", "Melee"),
    ("WEAPON_GROUP_UNARMED", "Unarmed"),
    ("WEAPON_CATEGORY_PISTOL", "Pistols"),
    ("WEAPON_CATEGORY_REVOLVER", "Pistols"),
    ("WEAPON_CATEGORY_SMG", "SMGs"),
    ("WEAPON_CATEGORY_RIFLE", "Rifles"),
    ("WEAPON_CATEGORY_ASSAULT_RIFLE", "Rifles"),
    ("WEAPON_CATEGORY_SHOTGUN", "Shotguns"),
    ("WEAPON_CATEGORY_SNIPER", "Sniper Rifles"),
    ("WEAPON_CATEGORY_MG", "Machine Guns"),
    ("WEAPON_CATEGORY_HEAVY", "Heavy"),
    ("WEAPON_CATEGORY_LAUNCHER", "Heavy"),
    ("WEAPON_CATEGORY_THROWN", "Throwables"),
    ("WEAPON_CATEGORY_THROWABLE", "Throwables"),
    ("WEAPON_CATEGORY_MELEE", "Melee"),
    ("WEAPON_CATEGORY_UNARMED", "Unarmed"),
    ("WEAPON_CATEGORY_BOW", "Bows"),
    ("WEAPON_CATEGORY_TOOL", "Tools"),
    ("WEAPON_CATEGORY_KIT", "Tools"),
    ("WEAPON_CATEGORY_SPECIAL", "Special"),
    ("PISTOL", "Pistols"),
    ("PISTOLS", "Pistols"),
    ("HANDGUN", "Pistols"),
    ("HANDGUNS", "Pistols"),
    ("SIDEARM", "Sidearms"),
    ("SIDEARMS", "Sidearms"),
    ("SMG", "SMGs"),
    ("SMGS", "SMGs"),
    ("RIFLE", "Rifles"),
    ("RIFLES", "Rifles"),
    ("SHOTGUN", "Shotguns"),
    ("SHOTGUNS", "Shotguns"),
    ("SNIPER", "Sniper Rifles"),
    ("SNIPERS", "Sniper Rifles"),
    ("MG", "Machine Guns"),
    ("HEAVY", "Heavy"),
    ("LAUNCHER", "Heavy"),
    ("THROWN", "Throwables"),
    ("THROWABLE", "Throwables"),
    ("THROWABLES", "Throwables"),
    ("MELEE", "Melee"),
    ("UNARMED", "Unarmed"),
    ("TOOL", "Tools"),
    ("TOOLS", "Tools"),
    ("SPECIAL", "Special"),
];

fn known_weapon_category_label(hash: u32) -> Option<&'static str> {
    if hash == 0 {
        return None;
    }
    KNOWN_WEAPON_CATEGORIES.iter().find(|&&(k, _)| joaat(k) == hash).map(|&(_, v)| v)
}

fn title_case_identifier(raw: &str) -> String {
    raw.split('_')
        .filter(|p| !p.is_empty())
        .map(|part| {
            let mut chars = part.chars();
            match chars.next() {
                Some(first) => format!("{}{}", first.to_ascii_uppercase(), chars.as_str().to_ascii_lowercase()),
                None => String::new(),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn format_weather_name(raw: &str) -> String {
    let body = raw.strip_prefix("AM_").or_else(|| raw.strip_prefix("am_")).unwrap_or(raw);
    let (core, season) = if let Some(s) = body.strip_suffix("_W") {
        (s, Some("Winter"))
    } else if let Some(s) = body.strip_suffix("_Sp") {
        (s, Some("Spring"))
    } else if let Some(s) = body.strip_suffix("_Su") {
        (s, Some("Summer"))
    } else if let Some(s) = body.strip_suffix("_Au") {
        (s, Some("Autumn"))
    } else {
        (body, None)
    };
    let label = title_case_identifier(core);
    match season {
        Some(tag) => format!("{label} ({tag})"),
        None => label,
    }
}

fn weather_name_from_hash(base: usize, hash: u32, index: u32) -> String {
    for &name in KNOWN_WEATHER_NAMES {
        if joaat(name) == hash {
            return format_weather_name(name);
        }
    }
    if let Some(loc) = localized_string(base, hash) {
        return loc;
    }
    format!("Weather #{} ({hash:#010x})", index + 1)
}

/// Strips RAGE inline formatting tags like `~s~`, `~w~`, `~h~`, `~n~` and collapses whitespace.
fn clean_gxt_text(raw: &str) -> Option<String> {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '~' {
            // Skip until the matching `~` (max 16 chars so literal `~` isn't eaten).
            let look = chars.clone();
            let mut tag_len = 0usize;
            let mut closed = false;
            for tc in look {
                if tc == '~' {
                    closed = true;
                    break;
                }
                tag_len += 1;
                if tag_len > 16 {
                    break;
                }
            }
            if closed && tag_len > 0 {
                // `~n~` is a newline -> turn into space.
                let is_nl = tag_len == 1 && matches!(chars.peek(), Some('n' | 'N'));
                for _ in 0..=tag_len {
                    let _ = chars.next();
                }
                if is_nl {
                    out.push(' ');
                }
                continue;
            }
        }
        if c == '\r' || c == '\n' || c == '\t' {
            out.push(' ');
        } else {
            out.push(c);
        }
    }
    let collapsed: String = out.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.is_empty() || collapsed.eq_ignore_ascii_case("NULL") {
        None
    } else {
        Some(collapsed)
    }
}

fn known_clothing_category_label(cat_hash: u32) -> Option<&'static str> {
    if cat_hash == 0 {
        return None;
    }
    KNOWN_CLOTHING_CATEGORIES
        .iter()
        .find_map(|&(key, label)| (joaat(key) == cat_hash).then_some(label))
}

/// Calls `TEXT_GetLocalizedStringByHash(hash, 0)` safely.
fn localized_string(base: usize, hash: u32) -> Option<String> {
    if hash == 0 {
        return None;
    }
    type GetText = unsafe extern "system" fn(u32, u32) -> usize;
    // SAFETY: verified at load; returns a C string pointer or null when second arg is 0.
    let ptr = unsafe { game::<GetText>(base, TEXT_GET_LOCALIZED)(hash, 0) };
    let raw = read_cstr(ptr, 160)?;
    clean_gxt_text(&raw)
}

/// The image the cheats act on (set at start; a test's fake one).
static BASE: AtomicUsize = AtomicUsize::new(0);
/// What [`verify`] found, once the image is there.
static ALLOWED: OnceLock<Vec<(Cheat, Result<(), String>)>> = OnceLock::new();

/// Rich cheat dispatch table keyed by u32 ticket (so `COPY_U32` closures work
/// for arbitrary 64-bit vehicle hashes, clothing hashes, etc.).
static NEXT_TICKET: AtomicU32 = AtomicU32::new(1);
static DISPATCH_SLOTS: Mutex<VecDeque<(u32, Cheat)>> = Mutex::new(VecDeque::new());

fn stash_cheat(cheat: Cheat) -> u32 {
    let mut ticket = NEXT_TICKET.fetch_add(1, Relaxed);
    if ticket == 0 || ticket == TICK_SENTINEL {
        ticket = NEXT_TICKET.fetch_add(2, Relaxed);
    }
    let mut slots = DISPATCH_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
    if slots.len() >= 64 {
        slots.pop_front();
    }
    slots.push_back((ticket, cheat));
    ticket
}

fn take_stashed(ticket: u32) -> Option<Cheat> {
    let mut slots = DISPATCH_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
    let pos = slots.iter().position(|(id, _)| *id == ticket)?;
    slots.remove(pos).map(|(_, c)| c)
}

/// Persistent toggle & spawner state.
static GOD: AtomicBool = AtomicBool::new(false);
static LAST_GOD_PED: AtomicUsize = AtomicUsize::new(0);
static FORTIFIED: AtomicBool = AtomicBool::new(false);
static INVISIBLE: AtomicBool = AtomicBool::new(false);
static LAST_INVIS_PED: AtomicUsize = AtomicUsize::new(0);
static SUPER_JUMP_LEVEL: AtomicU8 = AtomicU8::new(0);
static NEVER_WANTED: AtomicBool = AtomicBool::new(false);
static SIX_STAR: AtomicBool = AtomicBool::new(false);
static VEH_GOD: AtomicBool = AtomicBool::new(false);
static LAST_GOD_VEH: AtomicUsize = AtomicUsize::new(0);
static NO_VEH_TRACKER: AtomicBool = AtomicBool::new(false);
static LAST_TRACKER_SCAN_MS: AtomicU64 = AtomicU64::new(0);
static TRACKER_SCAN_CURSOR: AtomicUsize = AtomicUsize::new(0);
static CITY_BLACKOUT: AtomicBool = AtomicBool::new(false);
static LAST_BLACKOUT_RESCAN_MS: AtomicU64 = AtomicU64::new(0);
static VISUAL_MODE_ACTIVE: AtomicU32 = AtomicU32::new(0);
static INF_AMMO: AtomicBool = AtomicBool::new(false);
static INF_STAMINA: AtomicBool = AtomicBool::new(false);
static STAMINA_PEAK: AtomicU32 = AtomicU32::new(0);
static TICK_LAST: AtomicU64 = AtomicU64::new(0);
static GOD_REFILLS: AtomicU64 = AtomicU64::new(0);
static GOD_LOGGED: AtomicU64 = AtomicU64::new(0);
/// Super-jump takeoff velocity detector state (60 Hz while `SUPER_JUMP_LEVEL > 0`).
static PREV_PED_VZ_BITS: AtomicU32 = AtomicU32::new(0);
static LAST_SJ_BOOST_MS: AtomicU64 = AtomicU64::new(0);
/// Entity ID of the last vehicle we spawned (for Warp / Delete).
static LAST_SPAWNED_VEH_ID: AtomicU32 = AtomicU32::new(0);
/// Entity IDs of NPC peds spawned by the trainer (LIFO stack for Delete Last NPC).
static SPAWNED_PED_IDS: Mutex<Vec<u32>> = Mutex::new(Vec::new());
/// Catalog refresh state: tracks last discovered ped model hash & count.
static CATALOGS_LOADED: AtomicBool = AtomicBool::new(false);
static LAST_CATALOG_CHECK_MS: AtomicU64 = AtomicU64::new(0);
static LAST_PED_MODEL_HASH: AtomicU64 = AtomicU64::new(0);
/// Live Vehicle Speedometer verification & sampling state.
static SPEEDO_VERIFIED: AtomicBool = AtomicBool::new(false);
static SPEEDO_LAST_MS: AtomicU64 = AtomicU64::new(0);
static LAST_SPEEDO_VEH_NAME: Mutex<(u64, String)> = Mutex::new((0, String::new()));

/// State for a waypoint teleport waiting for distant terrain collision to
/// stream in before unfreezing and snapping the entity onto the ground.
struct PendingTeleport {
    wx: f32,
    wy: f32,
    in_vehicle: bool,
    started_ms: u64,
    last_probe_ms: u64,
    probe_step: usize,
}

static TELEPORT_PENDING: AtomicBool = AtomicBool::new(false);
static PENDING_TELEPORT: Mutex<Option<PendingTeleport>> = Mutex::new(None);

fn any_ticking() -> bool {
    GOD.load(Relaxed)
        || INVISIBLE.load(Relaxed)
        || SUPER_JUMP_LEVEL.load(Relaxed) > 0
        || NEVER_WANTED.load(Relaxed)
        || VEH_GOD.load(Relaxed)
        || NO_VEH_TRACKER.load(Relaxed)
        || CITY_BLACKOUT.load(Relaxed)
        || INF_AMMO.load(Relaxed)
        || INF_STAMINA.load(Relaxed)
        || CUSTOM_GRAVITY_ACTIVE.load(Relaxed)
        || TELEPORT_PENDING.load(Relaxed)
        || !CATALOGS_LOADED.load(Relaxed)
}

fn sync_ticking() {
    feed::set_cheat_ticking(any_ticking());
}

/// Publishes the live camera hook install status to the overlay feed.
pub(crate) fn sync_camera_hook_state() {
    feed::set_camera_hooked(victory_loader::camera_hook::hooked() == Some(Ok(())));
}

/// Starts the check of the image at `base`.
pub(crate) fn start(base: usize) {
    if base == 0 {
        return;
    }
    BASE.store(base, Relaxed);
    feed::set_cheat_thread_point(thread_point);
    feed::set_speedo_thread_point(speedo_thread_point);
    sync_camera_hook_state();
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new().name("victory-title-cheats".into()).spawn(move || {
            std::thread::sleep(Duration::from_secs(1));
            sync_camera_hook_state();
            let allowed = verify(base);
            let bad: Vec<String> = allowed.iter().filter_map(|(c, a)| a.as_ref().err().map(|why| format!("{}: {why}", c.label()))).collect();
            if bad.is_empty() {
                tracing::info!("title cheats: all game functions verified (revamped Cheats tab ready)");
            } else {
                tracing::info!(not_offered = %bad.join(" | "), "title cheats: some are not offered");
            }
            feed::publish_cheats(allowed.clone());
            let _ = ALLOWED.set(allowed);
            // Enable ticking briefly so catalogs auto-populate once in world.
            sync_ticking();
        });
    });
}

fn thread_has_queues() -> bool {
    let tls: usize;
    // SAFETY: reads the TEB's TLS array pointer (gs:[0x58] on x64 Windows).
    unsafe { std::arch::asm!("mov {}, qword ptr gs:[0x58]", out(reg) tls, options(nostack, readonly, preserves_flags)) };
    let base = BASE.load(Relaxed);
    let fallback = peek(base + PHASE_FALLBACK + PHASE as usize * 4, 4).map(|v| v as u32 as i32);
    block_has_queues(tls, victory_loader::image_tls_index(), fallback)
}

fn block_has_queues(tls: usize, index: u32, fallback: Option<i32>) -> bool {
    let ready = || -> Option<bool> {
        let block = peek(tls + index as usize * 8, 8)? as usize;
        let initialised = peek(block + 8, 1)? != 0;
        let queues = peek(block + 0x1400, 8)? as usize;
        let mut queue = peek(queues + PHASE as usize * 8, 8)?;
        if queue == 0
            && let Some(other) = fallback.filter(|&f| (0..32).contains(&f))
        {
            queue = peek(queues + other as usize * 8, 8)?;
        }
        Some(initialised && queues != 0 && queue != 0)
    };
    tls != 0 && ready().unwrap_or(false)
}

fn thread_point() {
    point(false);
}

fn speedo_thread_point() {
    sample_vehicle_telemetry_point(false);
}

pub(crate) fn update_point() {
    if feed::speedo_enabled() {
        sample_vehicle_telemetry_point(true);
    }
    static ON: OnceLock<bool> = OnceLock::new();
    if *ON.get_or_init(|| std::env::var_os("VICTORY_CHEATS_ON_UPDATE").is_none_or(|v| v != "0"))
        && (feed::cheats_pending() || any_ticking() || !feed::cheats_enabled())
    {
        point(true);
    }
}

pub(crate) fn queue_point(_phase: i32, _closure: usize) {
    let want_speedo = feed::speedo_enabled();
    if !feed::cheat_wants_thread() && !want_speedo {
        return;
    }
    thread_local! {
        static INSIDE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
    if INSIDE.with(|i| i.replace(true)) {
        return;
    }
    let _ = std::panic::catch_unwind(|| {
        if want_speedo {
            sample_vehicle_telemetry_point(false);
        }
        if feed::cheat_wants_thread() {
            point(false);
        }
    });
    INSIDE.with(|i| i.set(false));
}

fn sample_vehicle_telemetry_point(on_update: bool) {
    if !feed::speedo_enabled() || !SPEEDO_VERIFIED.load(Relaxed) {
        return;
    }
    let base = BASE.load(Relaxed);
    if base == 0 {
        return;
    }
    let has_queues = thread_has_queues();
    if !has_queues && !on_update {
        return;
    }
    let now = millis_since_start();
    let prev = SPEEDO_LAST_MS.load(Relaxed);
    if now.saturating_sub(prev) < SPEEDO_EVERY_MS {
        return;
    }
    if SPEEDO_LAST_MS.compare_exchange(prev, now, Relaxed, Relaxed).is_err() {
        return;
    }
    if has_queues {
        hand_to_game(base, SPEEDO_SENTINEL);
    } else {
        let _ = std::panic::catch_unwind(|| sample_vehicle_telemetry(base));
    }
}

fn say_queues(on_update: bool, has: bool) {
    static SEEN: Mutex<Vec<u32>> = Mutex::new(Vec::new());
    let thread = crate::title_settings::thread_id();
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.len() >= 8 || seen.contains(&thread) {
        return;
    }
    seen.push(thread);
    tracing::info!(thread, on_update, has_queues = has, "title cheats: a thread of the game's called in with a cheat waiting");
}

fn millis_since_start() -> u64 {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64 + 1
}

fn tick_due() -> bool {
    let interval_ms = if SUPER_JUMP_LEVEL.load(Relaxed) > 0 {
        16
    } else {
        TICK_EVERY.as_millis() as u64
    };
    millis_since_start().saturating_sub(TICK_LAST.load(Relaxed)) >= interval_ms
}

fn is_allowed(allowed: &[(Cheat, Result<(), String>)], cheat: Cheat) -> Result<(), String> {
    allowed
        .iter()
        .find(|a| a.0 == cheat.kind())
        .map(|a| a.1.clone())
        .unwrap_or_else(|| Err("Unknown cheat.".to_owned()))
}

fn point(on_update: bool) {
    if !feed::cheats_enabled() {
        feed::drop_cheat_requests("Not made: the Cheats tab was turned off.");
        let mut turned_off = false;
        let base = BASE.load(Relaxed);
        let cur_ped = if base != 0 { peek(base + PLAYER_PED, 8).unwrap_or(0) as usize } else { 0 };
        let cur_veh = if base != 0 { peek(base + PLAYER_VEHICLE, 8).unwrap_or(0) as usize } else { 0 };
        if GOD.swap(false, Relaxed) {
            LAST_GOD_PED.store(0, Relaxed);
            if base != 0 && cur_ped != 0 {
                set_entity_full_godmode(base, cur_ped, false);
            }
            feed::set_god_mode(false);
            feed::cheat_outcome(Cheat::GodMode(false), Outcome::Applied, "Off: the Cheats tab was turned off.".to_owned());
            turned_off = true;
        }
        if FORTIFIED.swap(false, Relaxed) {
            if base != 0 && cur_ped != 0 {
                type SetFortified = unsafe extern "system" fn(usize, u8, u8);
                unsafe { game::<SetFortified>(base, PED_SET_FORTIFIED_HEALTH)(cur_ped, 0, 1) };
            }
            feed::set_fortified_health(false);
            turned_off = true;
        }
        if INVISIBLE.swap(false, Relaxed) {
            LAST_INVIS_PED.store(0, Relaxed);
            if base != 0 && cur_ped != 0 {
                type SetVis = unsafe extern "system" fn(usize, u32);
                unsafe { game::<SetVis>(base, ENTITY_SET_RENDER_VISIBILITY)(cur_ped, 1) };
            }
            feed::set_invisible(false);
            turned_off = true;
        }
        if SUPER_JUMP_LEVEL.swap(0, Relaxed) != 0 {
            feed::set_super_jump(0);
            if base != 0 && cur_ped != 0 {
                let gz = f32::from_bits(CUSTOM_GRAVITY_GZ.load(Relaxed));
                let _ = apply_ped_jump_height_scale(base, cur_ped, gz);
            }
            turned_off = true;
        }
        if NEVER_WANTED.swap(false, Relaxed) | SIX_STAR.swap(false, Relaxed) {
            feed::set_never_wanted(false);
            feed::set_six_star_unlock(false);
            if base != 0 {
                sync_max_wanted_level(base);
            }
            turned_off = true;
        }
        if VEH_GOD.swap(false, Relaxed) {
            LAST_GOD_VEH.store(0, Relaxed);
            if base != 0 && cur_veh != 0 {
                set_vehicle_godmode(base, cur_veh, false);
            }
            feed::set_vehicle_god_mode(false);
            turned_off = true;
        }
        if NO_VEH_TRACKER.swap(false, Relaxed) {
            TRACKER_SCAN_CURSOR.store(0, Relaxed);
            feed::set_no_vehicle_tracker(false);
            turned_off = true;
        }
        if CITY_BLACKOUT.swap(false, Relaxed) {
            if base != 0 {
                let _ = set_city_blackout(base, false);
            }
            feed::set_city_blackout(false);
            turned_off = true;
        }
        if VISUAL_MODE_ACTIVE.swap(0, Relaxed) != 0 {
            if base != 0 {
                type ClearTc = unsafe extern "system" fn();
                unsafe { game::<ClearTc>(base, TIMECYCLE_CLEAR_MODIFIER)() };
            }
            feed::set_visual_mode_hash(0);
            turned_off = true;
        }
        if INF_AMMO.swap(false, Relaxed) {
            feed::set_infinite_ammo(false);
            if base != 0 && cur_ped != 0 {
                let _ = set_ped_infinite_ammo(base, cur_ped, false);
            }
            turned_off = true;
        }
        if INF_STAMINA.swap(false, Relaxed) {
            feed::set_infinite_stamina(false);
            turned_off = true;
        }
        if CUSTOM_GRAVITY_ACTIVE.swap(false, Relaxed) {
            if base != 0 {
                let _ = set_gravity(base, cur_ped, (-9.8f32).to_bits());
            }
            turned_off = true;
        }
        if feed::freecam_enabled() {
            feed::set_freecam_enabled(false);
            if base != 0 {
                unfreeze_player_if_needed(base);
                clear_freecam_streaming_focus(base);
            }
        }
        if feed::camera_fov_override() > 0.0 {
            feed::set_camera_fov_override(0.0);
        }
        if turned_off {
            sync_ticking();
        }
        return;
    }
    let base = BASE.load(Relaxed);
    let Some(allowed) = ALLOWED.get() else { return };
    if base == 0 {
        return;
    }
    let want_tick = any_ticking() && tick_due();
    if !feed::cheats_pending() && !want_tick {
        return;
    }
    let has_queues = thread_has_queues();
    if feed::cheats_pending() {
        say_queues(on_update, has_queues);
    }
    if !has_queues && !on_update {
        static SAID: AtomicBool = AtomicBool::new(false);
        if feed::cheat_request_age().is_some_and(|age| age > Duration::from_secs(5)) && !SAID.swap(true, Relaxed) {
            tracing::info!("title cheats: a cheat waits; the game's calls into ours so far came from threads without its task queues");
        }
        return;
    }
    let hand = |ticket: u32| {
        if has_queues {
            hand_to_game(base, ticket);
        } else {
            run(&ticket);
        }
    };
    while let Some(cheat) = feed::take_cheat_request() {
        match is_allowed(allowed, cheat) {
            Ok(()) if has_queues => queue(base, cheat),
            Ok(()) => {
                tracing::info!(
                    cheat = cheat.label(),
                    thread = crate::title_settings::thread_id(),
                    "title cheats: made at once on the game's update thread (it has no task queues)"
                );
                let ticket = stash_cheat(cheat);
                run(&ticket);
            }
            Err(why) => feed::cheat_outcome(cheat, Outcome::Refused, why),
        }
    }
    if want_tick {
        TICK_LAST.store(millis_since_start(), Relaxed);
        hand(TICK_SENTINEL);
    }
}

/// A closure as the game's task queue / async callbacks take it.
#[repr(C)]
struct Closure {
    data: *const u8,
    invoke: usize,
    manage: usize,
    finish: usize,
}

fn queue(base: usize, cheat: Cheat) {
    tracing::info!(cheat = cheat.label(), thread = crate::title_settings::thread_id(), "title cheats: handed to the game's task queue");
    feed::cheat_outcome(cheat, Outcome::Waiting, "Handed to the game's update; waiting for it to run.".to_owned());
    let ticket = stash_cheat(cheat);
    hand_to_game(base, ticket);
}

fn hand_to_game(base: usize, ticket: u32) {
    let closure = Closure {
        data: (&ticket as *const u32).cast(),
        invoke: run as *const () as usize,
        manage: base + COPY_U32,
        finish: base + NOTHING,
    };
    type RunInPhase = unsafe extern "system" fn(i32, *const Closure);
    // SAFETY: verified at load; copies the 4-byte capture before returning.
    unsafe {
        game::<RunInPhase>(base, RUN_IN_PHASE)(PHASE, &closure);
    }
}

extern "system" fn run(ticket: *const u32) {
    // SAFETY: the capture the queue copied from ours.
    let ticket = unsafe { ticket.read() };
    let base = BASE.load(Relaxed);
    if ticket == TICK_SENTINEL {
        let _ = std::panic::catch_unwind(|| periodic_tick(base));
        return;
    }
    if ticket == SPEEDO_SENTINEL {
        let _ = std::panic::catch_unwind(|| sample_vehicle_telemetry(base));
        return;
    }
    let Some(cheat) = take_stashed(ticket) else { return };
    let done = std::panic::catch_unwind(|| apply(base, cheat)).unwrap_or_else(|_| Err("a panic in our code".to_owned()));
    match done {
        Ok(text) => {
            tracing::info!(cheat = cheat.label(), what = %text, "title cheats: made by the game");
            feed::cheat_outcome(cheat, Outcome::Applied, text);
        }
        Err(why) => {
            tracing::info!(cheat = cheat.label(), why = %why, "title cheats: not made");
            feed::cheat_outcome(cheat, Outcome::Refused, why);
        }
    }
}

type Entity = unsafe extern "system" fn(usize);
type EntityToComponent = unsafe extern "system" fn(u32) -> usize;

unsafe fn game<T: Copy>(base: usize, at: usize) -> T {
    // SAFETY: by the caller; `T` is a function pointer type.
    unsafe { std::mem::transmute_copy::<usize, T>(&(base + at)) }
}

fn wanted_level(base: usize, ped: usize) -> Option<i32> {
    let id = peek(ped + ENTITY_ID, 4)? as u32;
    let component = unsafe { game::<EntityToComponent>(base, WANTED_OF)(id) };
    (component != 0).then(|| peek(component + WANTED_LEVEL, 4).map(|v| v as i32)).flatten()
}

fn health(base: usize, ped: usize) -> Option<(f32, f32)> {
    type HealthOf = unsafe extern "system" fn(usize, u8) -> usize;
    let component = unsafe { game::<HealthOf>(base, HEALTH_OF)(ped, 0) };
    if component == 0 {
        return None;
    }
    let f = |at: usize| peek(component + at, 4).map(|v| f32::from_bits(v as u32));
    Some((f(0x40)?, f(0x38)?))
}

/// Encodes an entity health-layer invincibility byte matching
/// `ENTITY_UpdateLayerInvincibilityFlags @ 0x1408dd320` and
/// `ENTITY_ClearAllLayerInvincibility @ 0x14597ffa0` (`layer + 0x3c`, key at `layer + 0x3d`).
fn encode_layer_invincible(key: u8, invincible: bool) -> u8 {
    let b: u8 = if invincible { 0xef } else { 0xff };
    let c = key.rotate_left(1);
    let lo = u32::from(c & 3);
    let rot = ((u32::from(b) << (lo ^ 3)) | (u32::from(b) >> (lo + 5))) as u8;
    rot ^ c
}

/// Marks every health layer in `HEALTH_OF(entity, 0)` invincible (or mortal) directly
/// using the engine's exact obfuscation formula (`stride = 0x44`, `+0x3c` val, `+0x3d` key).
fn set_all_health_layers_invincible(base: usize, entity: usize, invincible: bool) {
    type HealthOf = unsafe extern "system" fn(usize, u8) -> usize;
    let health_comp = unsafe { game::<HealthOf>(base, HEALTH_OF)(entity, 0) };
    if health_comp == 0 {
        return;
    }
    let count = peek(health_comp + 4, 4).map(|v| v as u32 as i32).unwrap_or(0);
    let layers = peek(health_comp + 8, 8).unwrap_or(0) as usize;
    if count <= 0 || count > 32 || layers == 0 {
        return;
    }
    for i in 0..(count as usize) {
        let layer = layers + i * 0x44;
        if let Some(key) = peek(layer + 0x3d, 1).map(|v| v as u8) {
            let enc = encode_layer_invincible(key, invincible);
            // SAFETY: verified in `ENTITY_UpdateLayerInvincibilityFlags @ 0x1408dd320`.
            unsafe { std::ptr::write_volatile((layer + 0x3c) as *mut u8, enc) };
        }
    }
}

/// Applies (or cleanly removes) full engine-native godmode on a ped:
/// 1. `ENTITY_EnableInvincibility` (lazily attaches `DamageableComponent`, sets `+0x17 |= 2`)
/// 2. `ENTITY_ApplyDamageProofMask(ALL_DAMAGE_PROOFS)` (bullet/fire/explosion/collision+fall/melee/drown)
/// 3. `ENTITY_SET_FULL_INVINCIBLE` (`FUN_144bbc750`: threshold=1, `CanBeDamaged=0`, core layer off,
///    `dmgComp+0x14 |= 0x0200_0000`, `ENTITY_ApplyDamageCtrlInvincible`) — only when `dmg_ctrl + 0x68 != 0`
///    because `ENTITY_UpdateLayerInvincibilityFlags @ 0x1408dd320` dereferences `*(dmg_ctrl + 0x68)` unchecked.
/// 4. Direct all-layer `+0x3c` invincibility so no health layer can ever be drained.
fn set_entity_full_godmode(base: usize, entity: usize, on: bool) {
    if entity == 0 {
        return;
    }
    if peek(entity + 0x30, 1) == Some(2) {
        set_vehicle_godmode(base, entity, on);
        return;
    }
    type ApplyProofs = unsafe extern "system" fn(usize, u32);
    type SetFullInv = unsafe extern "system" fn(usize, usize, u8);
    let has_health_layers = |dmg_ctrl: usize| dmg_ctrl != 0 && peek(dmg_ctrl + 0x68, 8).unwrap_or(0) != 0;
    if on {
        // SAFETY: verified `ENTITY_APPLY_DAMAGE_PROOF_MASK` (`0x14151a850`); safely attaches
        // `DamageableComponent` without touching `*(dmg_ctrl + 0x68)`.
        unsafe { game::<ApplyProofs>(base, ENTITY_APPLY_DAMAGE_PROOF_MASK)(entity, ALL_DAMAGE_PROOFS) };
        if let Some(id) = peek(entity + ENTITY_ID, 4) {
            let dmg_comp = unsafe { game::<EntityToComponent>(base, ECS_GET_DAMAGEABLE_COMPONENT)(id as u32) };
            let dmg_ctrl = if dmg_comp != 0 { peek(dmg_comp + 0x20, 8).unwrap_or(0) as usize } else { 0 };
            if dmg_comp != 0 && has_health_layers(dmg_ctrl) {
                // SAFETY: verified `ENTITY_ENABLE_INVINCIBILITY` (`0x144bec890`) & `FUN_144bbc750`.
                unsafe { game::<Entity>(base, ENTITY_ENABLE_INVINCIBILITY)(entity) };
                unsafe { game::<SetFullInv>(base, ENTITY_SET_FULL_INVINCIBLE)(dmg_ctrl, dmg_comp, 1) };
                set_all_health_layers_invincible(base, entity, true);
            } else {
                set_vehicle_godmode(base, entity, true);
            }
        }
    } else {
        if let Some(id) = peek(entity + ENTITY_ID, 4) {
            let dmg_comp = unsafe { game::<EntityToComponent>(base, ECS_GET_DAMAGEABLE_COMPONENT)(id as u32) };
            let dmg_ctrl = if dmg_comp != 0 { peek(dmg_comp + 0x20, 8).unwrap_or(0) as usize } else { 0 };
            if dmg_comp != 0 && dmg_ctrl != 0 {
                if let Some(mask) = peek(dmg_ctrl + 0x218, 4) {
                    unsafe {
                        std::ptr::write_volatile((dmg_ctrl + 0x218) as *mut u32, (mask as u32) & !ALL_DAMAGE_PROOFS);
                    }
                }
                if has_health_layers(dmg_ctrl) {
                    unsafe { game::<SetFullInv>(base, ENTITY_SET_FULL_INVINCIBLE)(dmg_ctrl, dmg_comp, 0) };
                    set_all_health_layers_invincible(base, entity, false);
                    // SAFETY: verified `ENTITY_DISABLE_INVINCIBILITY` (`0x144bed150`).
                    unsafe { game::<Entity>(base, ENTITY_DISABLE_INVINCIBILITY)(entity) };
                } else {
                    set_vehicle_godmode(base, entity, false);
                }
            }
        }
    }
}

/// Applies (or removes) crash-free godmode on a vehicle (`CVehicle`, entity type `2`) using
/// ECS component `0x17` (`CEntityProofsComponent`) and `CVehicleDamageableComponent` exclusively —
/// NEVER calling ped-only `ENTITY_ApplyDamageProofMask` (`FUN_140b44f40` dereferences
/// `ECS_GetComponentSlot12` = NULL on vehicles -> crash at `+0x2b`) and NEVER writing ped
/// `CPedDamageController` offsets into `*(dmg_comp + 0x20)` (`CVehicleDamageController*`).
///
/// Verified in Ghidra:
/// - `ENTITY_ENSURE_PROOFS_COMPONENT` (`FUN_14157b710(vehicle)`) attaches ECS component `0x17`.
///   `*(u32*)(proofs + 0x10)` bitmask `0x2f5f` sets Invincible (`0x10`), Collision (`0x04`),
///   Bullet/Fire/Explosion/Melee/Steam/Drown/Ballistic, and Visual/Deformation proof (`0x2000`,
///   `FUN_144a9b010` / `FUN_143d4e1f0`) — checked in `FUN_1405419a0`, `FUN_140fb0180`,
///   `FUN_143d4e1f0`, `FUN_14380e1e0`, `FUN_142b81290`, `FUN_143d57e70`, and `FUN_1438289a0`.
/// - `ENTITY_ENSURE_DAMAGEABLE_COMPONENT` (`FUN_141a61c00(DAT_14ab56e30, vehicle)`) attaches ECS component `0x15`.
/// - `*(u8*)(dmg_comp + 0x2b0)` bits `0x07` (`FUN_142b79d00`, `VEH_SetDamageFlagBit1`, `VEH_SetDamageFlagBit2`):
///   zeroes damage in `FUN_1402529b0` and makes `FUN_140540620` immediately return `0`.
/// - `*(u32*)(dmg_comp + 0x10)` bit `1` (`0x0002`, `FUN_144a9eb50`, default `1`): clearing to `0`
///   blocks chassis/body fragment deformation (`FUN_140fb0180`) and tyre bursts (`FUN_14380e1e0`).
/// - Per-part enable byte `*(u8*)(part + 0x18)` (`dmg_comp + 0x14c` count, `+0x150` ptr, stride `0x20`):
///   `0` = disabled/immune (`FUN_142b7bab0`), `1` = damageable (`FUN_142b7b9e0`), checked in BOTH
///   `FUN_145104d50` (mechanical/part damage) and `FUN_140fb0180` (visual part breaking).
fn set_vehicle_godmode(base: usize, vehicle: usize, on: bool) {
    if vehicle == 0 {
        return;
    }
    // Guard: only touch vehicle damage/proof components on actual vehicles (`CEntity + 0x30 == 2`).
    if peek(vehicle + 0x30, 1) != Some(2) {
        return;
    }
    let Some(id) = peek(vehicle + ENTITY_ID, 4) else {
        return;
    };

    // 1. ECS component 0x17 (`CEntityProofsComponent`): Invincible + Collision/Weapon/Fire/Explosion + Visual Deformation proof.
    let proofs_comp = if on {
        type EnsureProofs = unsafe extern "system" fn(usize) -> usize;
        // SAFETY: verified `FUN_14157b710(entity)` — works on any `CEntity` (vehicles, peds, objects).
        unsafe { game::<EnsureProofs>(base, ENTITY_ENSURE_PROOFS_COMPONENT)(vehicle) }
    } else {
        // SAFETY: verified `FUN_1403ddb40(entity_id)` — read-only ECS component `0x17` lookup.
        unsafe { game::<EntityToComponent>(base, ENTITY_GET_PROOFS_COMPONENT)(id as u32) }
    };
    if proofs_comp != 0
        && let Some(mask) = peek(proofs_comp + 0x10, 4)
    {
            let next = if on {
                (mask as u32) | ENTITY_PROOFS_VEHICLE_GODMODE
            } else {
                (mask as u32) & !ENTITY_PROOFS_VEHICLE_GODMODE
            };
            // SAFETY: verified in `FUN_1403dd960`, `FUN_1405419a0`, `FUN_140fb0180`, and `FUN_143d4e1f0`.
            unsafe { std::ptr::write_volatile((proofs_comp + 0x10) as *mut u32, next) };
    }

    // 2. ECS component 0x15 (`CVehicleDamageableComponent`): part immunity, chassis/tyre flags, per-part enable flags.
    let mut dmg_comp = unsafe { game::<EntityToComponent>(base, ECS_GET_DAMAGEABLE_COMPONENT)(id as u32) };
    if dmg_comp == 0 && on {
        let ecs_mgr = peek(base + ECS_COMPONENT_MANAGER, 8).unwrap_or(0) as usize;
        if ecs_mgr != 0 {
            type EnsureDmgComp = unsafe extern "system" fn(usize, usize) -> usize;
            // SAFETY: verified `FUN_141a61c00(DAT_14ab56e30, vehicle)` — same helper called by `FUN_140dd7330` on vehicles.
            dmg_comp = unsafe { game::<EnsureDmgComp>(base, ENTITY_ENSURE_DAMAGEABLE_COMPONENT)(ecs_mgr, vehicle) };
        }
    }
    if dmg_comp == 0 {
        return;
    }
    if let Some(flags) = peek(dmg_comp + 0x2b0, 1) {
        let next = if on { (flags as u8) | 0x07 } else { (flags as u8) & !0x07 };
        // SAFETY: verified in `FUN_142b79d00`, `VEH_SetDamageFlagBit1`, `VEH_SetDamageFlagBit2`, and `FUN_140540620`.
        unsafe { std::ptr::write_volatile((dmg_comp + 0x2b0) as *mut u8, next) };
    }
    if let Some(bitset) = peek(dmg_comp + 0x10, 4) {
        // Bit 1 (`0x0002`, default `1`): `0` blocks chassis fragment breaking (`FUN_140fb0180`) & tyre bursts (`FUN_14380e1e0`).
        let next = if on { (bitset as u32) & !0x0002 } else { (bitset as u32) | 0x0002 };
        // SAFETY: verified in `FUN_141b2c4a0`, `FUN_144a9eb50`, `FUN_140fb0180`, and `FUN_14380e1e0`.
        unsafe { std::ptr::write_volatile((dmg_comp + 0x10) as *mut u32, next) };
    }
    let part_count = peek(dmg_comp + 0x14c, 4).unwrap_or(0) as usize;
    let part_list = peek(dmg_comp + 0x150, 8).unwrap_or(0) as usize;
    if part_list != 0 && part_count > 0 && part_count <= 256 {
        // Polarity verified in `FUN_145104d50`, `FUN_140fb0180`, `FUN_142b7b9e0`, and `FUN_142b7bab0`:
        // `0` = disabled/immune, `1` = enabled/damageable.
        let part_enabled = u8::from(!on);
        for i in 0..part_count {
            let slot = part_list + i * 0x20 + 0x18;
            if peek(slot, 1).is_some() {
                // SAFETY: verified in `FUN_145104d50`, `FUN_140fb0180`, `FUN_142b7b9e0`, and `FUN_142b7bab0`.
                unsafe { std::ptr::write_volatile(slot as *mut u8, part_enabled) };
            }
        }
    }
}

/// Returns true if a vehicle needs `CEntityProofsComponent` or `CVehicleDamageableComponent` immunity flags re-applied.
fn vehicle_godmode_needs_refresh(base: usize, vehicle: usize) -> bool {
    if vehicle == 0 || peek(vehicle + 0x30, 1) != Some(2) {
        return false;
    }
    let Some(id) = peek(vehicle + ENTITY_ID, 4) else {
        return false;
    };
    let proofs_comp = unsafe { game::<EntityToComponent>(base, ENTITY_GET_PROOFS_COMPONENT)(id as u32) };
    if proofs_comp == 0 {
        return true;
    }
    if (peek(proofs_comp + 0x10, 4).unwrap_or(0) as u32 & ENTITY_PROOFS_VEHICLE_GODMODE) != ENTITY_PROOFS_VEHICLE_GODMODE {
        return true;
    }
    let dmg_comp = unsafe { game::<EntityToComponent>(base, ECS_GET_DAMAGEABLE_COMPONENT)(id as u32) };
    if dmg_comp == 0 {
        return true;
    }
    if (peek(dmg_comp + 0x2b0, 1).unwrap_or(0) as u8 & 0x07) != 0x07 {
        return true;
    }
    if (peek(dmg_comp + 0x10, 4).unwrap_or(0) as u32 & 0x0002) != 0 {
        return true;
    }
    let part_count = peek(dmg_comp + 0x14c, 4).unwrap_or(0) as usize;
    let part_list = peek(dmg_comp + 0x150, 8).unwrap_or(0) as usize;
    if part_list != 0 && part_count > 0 && part_count <= 256 && peek(part_list + 0x18, 1).unwrap_or(1) != 0 {
        return true;
    }
    false
}

/// Strips any installed anti-theft GPS tracker (`basic_tracker`, `advanced_tracker`,
/// `military_tracker`, `aircraft_tracker`, etc.) from a single `CVehicle` via the engine's
/// native vehicle-mod removal pipeline (`FUN_143d1e200`), immediately clearing the ECS
/// dynamic kind `0x63` has-tracker bit (`+0x14 & 0x20`) and active security-tracker alert
/// state (`FUN_14301d080`). Returns `true` if a tracker was found and queued for removal.
fn strip_vehicle_tracker(base: usize, vehicle: usize) -> bool {
    if vehicle == 0 || peek(vehicle + 0x30, 1) != Some(2) {
        return false;
    }
    let Some(id_raw) = peek(vehicle + ENTITY_ID, 4) else {
        return false;
    };
    let veh_id = id_raw as u32;

    type GetModBySlot = unsafe extern "system" fn(*mut u32, u32, u32);
    type RemoveModByHash = unsafe extern "system" fn(usize, u32, u8);
    type ResetTrackerState = unsafe extern "system" fn(usize);

    let mut tracker_hash: u32 = 0;
    // SAFETY: `VEH_GET_MOD_BY_SLOT` (`FUN_141244dc0`) verified in `CHECKS`; writes installed
    // mod hash for slot `0x8c570222` ("tracker") into `tracker_hash` (or 0 if none).
    unsafe { game::<GetModBySlot>(base, VEH_GET_MOD_BY_SLOT)(&mut tracker_hash, veh_id, VEHICLE_MOD_SLOT_TRACKER) };

    let mut stripped = false;
    if tracker_hash != 0 {
        // SAFETY: `VEH_GET_MOD_COMPONENT` (`FUN_144e68150`) verified in `CHECKS`.
        let mod_comp = unsafe { game::<EntityToComponent>(base, VEH_GET_MOD_COMPONENT)(veh_id) };
        if mod_comp != 0 {
            // Skip if a pending removal batch is already queued on this vehicle (`mod_comp + 0x290` / `param_1[0x52]`)
            // so we never double-queue or pressure `DAT_1492e1398` while the async rebuild runs.
            let pending_remove = peek(mod_comp + 0x290, 8).unwrap_or(0) as usize;
            if pending_remove == 0 {
                // SAFETY: `VEH_REMOVE_MOD_BY_HASH` (`FUN_143d1e200`) verified in `CHECKS`;
                // official engine mod removal invoked by `FUN_144aa5360` & `FUN_144abba30`.
                unsafe { game::<RemoveModByHash>(base, VEH_REMOVE_MOD_BY_HASH)(mod_comp, tracker_hash, 0) };
                stripped = true;
            }
        }
    }

    // Immediately clear ECS dynamic component `0x63` bit `0x20` (`has_tracker` checked by
    // `FUN_145925330` & `FUN_140f4e290`) and silence any active security tracker alert state
    // (`FUN_14301d080` on `sec_comp + 0x140`) without waiting for the async mod rebuild frame.
    let comp63 = unsafe { game::<EntityToComponent>(base, ECS_GET_DYNAMIC_KIND_63)(veh_id) };
    if comp63 != 0
        && let Some(flags) = peek(comp63 + 0x14, 4)
        && (flags as u32 & 0x20) != 0
    {
        unsafe { std::ptr::write_volatile((comp63 + 0x14) as *mut u32, (flags as u32) & !0x20) };
    }

    if stripped {
        let sec_comp = unsafe { game::<EntityToComponent>(base, VEH_GET_SECURITY_COMPONENT)(veh_id) };
        if sec_comp != 0 {
            // SAFETY: `VEH_TRACKER_RESET_STATE` (`FUN_14301d080`) verified in `CHECKS`; clears
            // active alarm/ping flags at `sec_comp + 0x168` (`& 0x7f`) and `+0x169` (`& 0xfc`).
            unsafe { game::<ResetTrackerState>(base, VEH_TRACKER_RESET_STATE)(sec_comp + 0x140) };
        }
    }

    stripped
}

/// Scans the live `CVehicle` entity pool (`DAT_14abbe7d0`) in bounded batches and strips
/// anti-theft trackers from spawned world vehicles so WAiNK scans, stealing, and Pay 'n' Spray
/// see no tracker. Caps removals per tick to `max_batch` so the mod-removal pool is never stressed.
fn strip_world_vehicle_trackers(base: usize, max_batch: usize) -> usize {
    let Some(pool) = peek(base + VEHICLE_POOL, 8).map(|v| v as usize).filter(|&p| p != 0) else {
        return 0;
    };
    let Some(array_base) = peek(pool, 8).map(|v| v as usize).filter(|&p| p != 0) else {
        return 0;
    };
    let stride = peek(pool + 8, 4).unwrap_or(0) as usize;
    let cap = peek(pool + 0xc, 4).unwrap_or(0) as usize;
    let flags_ptr = peek(pool + 0x28, 8).unwrap_or(0) as usize;
    let active_mask = peek(pool + 0x30, 4).unwrap_or(0) as u32;

    if flags_ptr == 0 || active_mask == 0 || !(0x100..=0x20_000).contains(&stride) || cap == 0 || cap > 0x20_000 {
        return 0;
    }

    let mut stripped = 0usize;
    let start = TRACKER_SCAN_CURSOR.load(Relaxed) % cap;
    let mut visited = 0usize;
    let mut idx = start;

    while visited < cap && stripped < max_batch {
        if let Some(slot_flags) = peek(flags_ptr + idx * 4, 4)
            && (slot_flags as u32 & active_mask) == active_mask
        {
            let veh = array_base.wrapping_add(idx * stride);
            if strip_vehicle_tracker(base, veh) {
                stripped += 1;
            }
        }
        idx += 1;
        if idx >= cap {
            idx = 0;
        }
        visited += 1;
    }

    TRACKER_SCAN_CURSOR.store(idx, Relaxed);
    stripped
}

/// Returns true if a script or mission cleared our invincibility / proof flags on `entity`.
fn entity_godmode_needs_refresh(base: usize, entity: usize) -> bool {
    let Some(id) = peek(entity + ENTITY_ID, 4) else {
        return false;
    };
    let dmg_comp = unsafe { game::<EntityToComponent>(base, ECS_GET_DAMAGEABLE_COMPONENT)(id as u32) };
    if dmg_comp == 0 {
        return true;
    }
    let dmg_ctrl = peek(dmg_comp + 0x20, 8).unwrap_or(0) as usize;
    if dmg_ctrl == 0 {
        return true;
    }
    let inv_flag = peek(dmg_ctrl + 0x89, 1).unwrap_or(0);
    let can_dmg = peek(dmg_ctrl + 0x124, 1).unwrap_or(1);
    let proofs = peek(dmg_ctrl + 0x218, 4).unwrap_or(0) as u32;
    inv_flag != 1 || can_dmg != 0 || (proofs & ALL_DAMAGE_PROOFS) != ALL_DAMAGE_PROOFS
}

fn repair_vehicle_ptr(base: usize, vehicle: usize) -> Result<usize, String> {
    unsafe { game::<Entity>(base, REPAIR_VEHICLE)(vehicle) };
    let id = peek(vehicle + ENTITY_ID, 4).ok_or("the vehicle cannot be read")? as u32;
    let parts = unsafe { game::<EntityToComponent>(base, VEHICLE_PARTS)(id) };
    let count = if parts == 0 { 0 } else { peek(parts + 0xc4, 4).unwrap_or(0) as usize };
    let list = if count == 0 { 0 } else { peek(parts + 0xc8, 8).unwrap_or(0) as usize };
    if list != 0 {
        for i in 0..count {
            unsafe { game::<Entity>(base, REPAIR_PART)(list + i * 0x14) };
        }
    }
    Ok(if list != 0 { count } else { 0 })
}

fn apply(base: usize, cheat: Cheat) -> Result<String, String> {
    let ped = peek(base + PLAYER_PED, 8).unwrap_or(0) as usize;
    let needs_ped = !matches!(
        cheat,
        Cheat::NextWeather
            | Cheat::SetWeather { .. }
            | Cheat::ClearWeatherOverride
            | Cheat::ForceLightning(false)
            | Cheat::CityBlackout(_)
            | Cheat::SetSnow(_)
            | Cheat::SetVisualMode { .. }
            | Cheat::SetHour(_)
            | Cheat::SetTime { .. }
            | Cheat::FreezeTime(_)
            | Cheat::SetTimeScale(_)
            | Cheat::SetGravity(_)
            | Cheat::RevealMap(_)
            | Cheat::FreeCam(_)
            | Cheat::RefreshTunables
            | Cheat::ApplyTunableEdit
            | Cheat::GodMode(false)
            | Cheat::FortifiedHealth(false)
            | Cheat::Invisible(false)
            | Cheat::SuperJump(0)
            | Cheat::NeverWanted(false)
            | Cheat::UnlockSixStar(_)
            | Cheat::VehicleGodMode(false)
            | Cheat::InfiniteAmmo(false)
            | Cheat::InfiniteStamina(false)
            | Cheat::DeleteLastPed
            | Cheat::RefreshCatalogs
    );
    if ped == 0 && needs_ped {
        return Err("No player in the world yet (the game's player pointer is empty).".to_owned());
    }
    match cheat {
        Cheat::Heal => {
            let id = peek(ped + ENTITY_ID, 4).ok_or("the player cannot be read")? as u32;
            type Guard = unsafe extern "system" fn(u32) -> u8;
            if unsafe { game::<Guard>(base, HEAL_GUARD)(id) } & 1 != 0 {
                return Err("The game does not heal the player now (dead, or a state it keeps).".to_owned());
            }
            let before = health(base, ped);
            unsafe { game::<Entity>(base, REFILL_HEALTH)(ped) };
            Ok(match (before, health(base, ped)) {
                (Some((was, _)), Some((now, most))) => format!("Health {was:.0} -> {now:.0} (max {most:.0})."),
                _ => "Refilled health.".to_owned(),
            })
        }
        Cheat::ClearWanted => {
            let before = wanted_level(base, ped);
            type SetWanted = unsafe extern "system" fn(usize, i32, u8, u8, u8);
            unsafe { game::<SetWanted>(base, SET_WANTED)(ped, 0, 1, 1, 1) };
            match (before, wanted_level(base, ped)) {
                (Some(was), Some(0)) => Ok(format!("Wanted level {was} -> 0.")),
                (_, Some(now)) => Err(format!("Wanted level {now} (clearing).")),
                _ => Ok("Cleared wanted level.".to_owned()),
            }
        }
        Cheat::WantedUp | Cheat::WantedDown => {
            let before = wanted_level(base, ped);
            let at = if cheat == Cheat::WantedUp { WANTED_UP } else { WANTED_DOWN };
            unsafe { game::<Entity>(base, at)(ped) };
            match (before, wanted_level(base, ped)) {
                (Some(was), Some(now)) if was != now => Ok(format!("Wanted level {was} -> {now}.")),
                (Some(was), Some(_)) => Err(format!("Wanted level stays {was}.")),
                _ => Ok("Updated wanted level.".to_owned()),
            }
        }
        Cheat::NeverWanted(on) => {
            NEVER_WANTED.store(on, Relaxed);
            feed::set_never_wanted(on);
            sync_max_wanted_level(base);
            sync_ticking();
            if on && ped != 0 {
                type SetWanted = unsafe extern "system" fn(usize, i32, u8, u8, u8);
                unsafe { game::<SetWanted>(base, SET_WANTED)(ped, 0, 1, 1, 1) };
            }
            Ok(if on {
                "Never wanted enabled (max wanted locked to 0 natively).".to_owned()
            } else {
                let max = if SIX_STAR.load(Relaxed) { 6 } else { 5 };
                format!("Never wanted disabled (max wanted restored to {max} stars).")
            })
        }
        Cheat::UnlockSixStar(on) => {
            SIX_STAR.store(on, Relaxed);
            feed::set_six_star_unlock(on);
            sync_max_wanted_level(base);
            if NEVER_WANTED.load(Relaxed) {
                Ok(if on {
                    "6-Star max wanted queued (turn off Never Wanted to engage).".to_owned()
                } else {
                    "5-Star vanilla max wanted restored (Never Wanted still active).".to_owned()
                })
            } else {
                Ok(if on {
                    "6-Star max wanted level unlocked!".to_owned()
                } else {
                    "Max wanted level restored to 5 stars.".to_owned()
                })
            }
        }
        Cheat::RepairVehicle => {
            let vehicle = peek(base + PLAYER_VEHICLE, 8).unwrap_or(0) as usize;
            if vehicle == 0 {
                return Err("No current vehicle.".to_owned());
            }
            let parts = repair_vehicle_ptr(base, vehicle)?;
            Ok(format!("Repaired vehicle ({parts} parts)."))
        }
        Cheat::VehicleGodMode(on) => {
            VEH_GOD.store(on, Relaxed);
            feed::set_vehicle_god_mode(on);
            sync_ticking();
            let vehicle = peek(base + PLAYER_VEHICLE, 8).unwrap_or(0) as usize;
            if on {
                if vehicle != 0 {
                    set_vehicle_godmode(base, vehicle, true);
                    let _ = repair_vehicle_ptr(base, vehicle);
                    LAST_GOD_VEH.store(vehicle, Relaxed);
                } else {
                    LAST_GOD_VEH.store(0, Relaxed);
                }
                Ok("Vehicle god mode enabled (full invincibility + all damage proofs).".to_owned())
            } else {
                if vehicle != 0 {
                    set_vehicle_godmode(base, vehicle, false);
                }
                LAST_GOD_VEH.store(0, Relaxed);
                Ok("Vehicle god mode disabled.".to_owned())
            }
        }
        Cheat::NoVehicleTracker(on) => {
            NO_VEH_TRACKER.store(on, Relaxed);
            feed::set_no_vehicle_tracker(on);
            sync_ticking();
            if on {
                LAST_TRACKER_SCAN_MS.store(0, Relaxed);
                TRACKER_SCAN_CURSOR.store(0, Relaxed);
                let mut removed = 0usize;
                let vehicle = peek(base + PLAYER_VEHICLE, 8).unwrap_or(0) as usize;
                if vehicle != 0 && strip_vehicle_tracker(base, vehicle) {
                    removed += 1;
                }
                removed += strip_world_vehicle_trackers(base, 4);
                if removed > 0 {
                    Ok(format!("No vehicle tracker enabled (stripped {removed} vehicle tracker{}).", if removed == 1 { "" } else { "s" }))
                } else {
                    Ok("No vehicle tracker enabled (trackers will be stripped automatically).".to_owned())
                }
            } else {
                TRACKER_SCAN_CURSOR.store(0, Relaxed);
                Ok("No vehicle tracker disabled (newly spawned vehicles keep default trackers).".to_owned())
            }
        }
        Cheat::VehicleBoost => vehicle_rocket_boost(base),
        Cheat::VehicleSuperBrake => vehicle_super_brake(base),
        Cheat::VehicleJump => vehicle_jump(base),
        Cheat::FlipVehicle => flip_vehicle(base),
        Cheat::DeleteVehicle => delete_vehicle(base),
        Cheat::WarpIntoLastVehicle => warp_into_last_vehicle(base, ped),
        Cheat::NextWeather => {
            let types = || Some((peek(base + WEATHER_FROM, 4)? as u32, peek(base + WEATHER_TO, 4)? as u32));
            let before = types();
            type Step = unsafe extern "system" fn();
            unsafe { game::<Step>(base, NEXT_WEATHER)() };
            refresh_weather_catalog(base);
            Ok(match (before, types()) {
                (Some(was), Some(now)) => format!("Weather {}/{} -> {}/{}.", was.0, was.1, now.0, now.1),
                _ => "Cycled to next weather.".to_owned(),
            })
        }
        Cheat::SetWeather { index, lock } => set_weather_immediate(base, index, lock),
        Cheat::ClearWeatherOverride => clear_weather_override(base),
        Cheat::ForceLightning(targeted) => trigger_lightning(base, ped, targeted),
        Cheat::CityBlackout(on) => set_city_blackout(base, on),
        Cheat::SetSnow(mode) => set_snow_mode(base, mode),
        Cheat::SetVisualMode { hash } => set_visual_mode(base, hash),
        Cheat::SetHour(hour) => set_clock_time(base, hour, 0, true),
        Cheat::SetTime { hour, minute } => set_clock_time(base, hour, minute, false),
        Cheat::FreezeTime(on) => freeze_time(base, on),
        Cheat::SpawnVehicle { hash, warp_in } => spawn_vehicle_by_hash(base, ped, hash, warp_in),
        Cheat::SpawnPed { hash } => spawn_ped_by_hash(base, ped, hash),
        Cheat::DeleteLastPed => delete_last_ped(base),
        Cheat::GiveWeapon { hash, equip } => give_weapon(base, ped, hash, equip),
        Cheat::AddCash => add_cash(base),
        Cheat::GodMode(on) => {
            GOD.store(on, Relaxed);
            feed::set_god_mode(on);
            sync_ticking();
            if !on {
                LAST_GOD_PED.store(0, Relaxed);
                if ped != 0 {
                    set_entity_full_godmode(base, ped, false);
                }
                return Ok(format!("God mode off ({} safety refills while on).", GOD_REFILLS.load(Relaxed)));
            }
            GOD_REFILLS.store(0, Relaxed);
            set_entity_full_godmode(base, ped, true);
            LAST_GOD_PED.store(ped, Relaxed);
            if let Some((now, most)) = health(base, ped)
                && now < most
            {
                unsafe { game::<Entity>(base, REFILL_HEALTH)(ped) };
            }
            Ok(match health(base, ped) {
                Some((now, most)) => format!("God mode on — full invincibility + all damage proofs ({now:.0}/{most:.0} HP)."),
                None => "God mode on — full invincibility + all damage proofs.".to_owned(),
            })
        }
        Cheat::FortifiedHealth(on) => {
            FORTIFIED.store(on, Relaxed);
            feed::set_fortified_health(on);
            if ped != 0 {
                type SetFortified = unsafe extern "system" fn(usize, u8, u8);
                // SAFETY: verified `PED_SET_FORTIFIED_HEALTH` (`0x144510a60`): toggles layer 10 + refills + HUD vital sync.
                unsafe { game::<SetFortified>(base, PED_SET_FORTIFIED_HEALTH)(ped, u8::from(on), 1) };
            }
            Ok(if on {
                "Fortified golden overhealth enabled.".to_owned()
            } else {
                "Fortified overhealth disabled.".to_owned()
            })
        }
        Cheat::Invisible(on) => {
            INVISIBLE.store(on, Relaxed);
            feed::set_invisible(on);
            sync_ticking();
            if ped != 0 {
                type SetVis = unsafe extern "system" fn(usize, u32);
                // SAFETY: verified `ENTITY_SET_RENDER_VISIBILITY` (`0x1420835d0`): `0` = hidden, `1` = visible.
                unsafe { game::<SetVis>(base, ENTITY_SET_RENDER_VISIBILITY)(ped, u32::from(!on)) };
                LAST_INVIS_PED.store(if on { ped } else { 0 }, Relaxed);
            } else {
                LAST_INVIS_PED.store(0, Relaxed);
            }
            Ok(if on {
                "Player invisibility enabled.".to_owned()
            } else {
                "Player visibility restored.".to_owned()
            })
        }
        Cheat::SuperJump(level) => set_super_jump(base, ped, level),
        Cheat::InfiniteAmmo(on) => {
            INF_AMMO.store(on, Relaxed);
            feed::set_infinite_ammo(on);
            sync_ticking();
            let native_set = if ped != 0 { set_ped_infinite_ammo(base, ped, on) } else { false };
            if !on {
                tracing::info!(native_cleared = native_set, "title cheats: infinite ammo disabled");
                return Ok("Infinite ammo disabled.".to_owned());
            }
            let filled = refill_ammo_once(base, ped);
            tracing::info!(native_set, filled, "title cheats: infinite ammo enabled");
            Ok(if native_set && filled {
                "Infinite ammo & bottomless clip enabled (active weapon topped off).".to_owned()
            } else if native_set {
                "Infinite ammo & bottomless clip enabled.".to_owned()
            } else if filled {
                "Infinite ammo enabled (active weapon topped off).".to_owned()
            } else {
                "Infinite ammo enabled (waiting for player weapon manager).".to_owned()
            })
        }
        Cheat::InfiniteStamina(on) => {
            INF_STAMINA.store(on, Relaxed);
            feed::set_infinite_stamina(on);
            sync_ticking();
            if !on {
                return Ok("Infinite stamina disabled.".to_owned());
            }
            match refill_stamina_once(base, ped) {
                Some((_, target)) => Ok(format!("Infinite stamina enabled (pinned at {target:.0}).")),
                None => Ok("Infinite stamina enabled (waiting for ped motion task).".to_owned()),
            }
        }
        Cheat::TeleportWaypoint => teleport_to_waypoint(base, ped),
        Cheat::SetTimeScale(bits) => set_time_scale(base, bits),
        Cheat::SetGravity(bits) => set_gravity(base, ped, bits),
        Cheat::RevealMap(on) => reveal_map(base, on),
        Cheat::FreeCam(on) => toggle_freecam(base, on),
        Cheat::TeleportToFreeCam => teleport_to_freecam(base, ped),
        Cheat::RefreshTunables => scan_tunables(base),
        Cheat::ApplyTunableEdit => apply_tunable_edits(base),
        Cheat::EquipClothing { hash, is_outfit } => equip_clothing(base, ped, hash, is_outfit),
        Cheat::RemoveClothing { hash, is_outfit } => remove_clothing(base, ped, hash, is_outfit),
        Cheat::RefreshCatalogs => Ok(refresh_all_catalogs(base, true)),
    }
}

fn periodic_tick(base: usize) {
    let ped = peek(base + PLAYER_PED, 8).unwrap_or(0) as usize;
    // Auto-populate live catalogs once the world / player is loaded (and refresh
    // wardrobe automatically if the player switches between Jason & Lucia!).
    let now_ms = millis_since_start();
    let ped_model = if ped != 0 {
        peek(ped + 0x20, 8)
            .filter(|&mi| mi != 0)
            .and_then(|mi| peek(mi as usize + 0x60, 8))
            .unwrap_or(0)
    } else {
        0
    };
    let switched_char = ped_model != 0 && ped_model != LAST_PED_MODEL_HASH.load(Relaxed);
    if (!CATALOGS_LOADED.load(Relaxed) || switched_char)
        && now_ms.saturating_sub(LAST_CATALOG_CHECK_MS.load(Relaxed)) >= 1500
    {
        LAST_CATALOG_CHECK_MS.store(now_ms, Relaxed);
        if let Some(allowed) = ALLOWED.get()
            && is_allowed(allowed, Cheat::RefreshCatalogs).is_ok()
        {
            let _ = refresh_all_catalogs(base, false);
        }
    }

    if GOD.load(Relaxed) && ped != 0 {
        if LAST_GOD_PED.swap(ped, Relaxed) != ped || entity_godmode_needs_refresh(base, ped) {
            // Re-apply full native invincibility + damage proofs after swap, respawn, or script clear.
            set_entity_full_godmode(base, ped, true);
        }
        if let Some(id) = peek(ped + ENTITY_ID, 4) {
            type Guard = unsafe extern "system" fn(u32) -> u8;
            if unsafe { game::<Guard>(base, HEAL_GUARD)(id as u32) } & 1 == 0
                && let Some((was, most)) = health(base, ped)
                && was < most
            {
                unsafe { game::<Entity>(base, REFILL_HEALTH)(ped) };
                let n = GOD_REFILLS.fetch_add(1, Relaxed) + 1;
                let now = health(base, ped).map_or(f32::NAN, |h| h.0);
                if now_ms.saturating_sub(GOD_LOGGED.load(Relaxed)) >= 10_000 {
                    GOD_LOGGED.store(now_ms, Relaxed);
                    tracing::info!(refills = n, was, now, most, "title cheats: god mode refilled health");
                }
                feed::cheat_outcome(Cheat::GodMode(true), Outcome::Applied, format!("God mode on ({n} safety refills, {now:.0}/{most:.0} HP)."));
            }
        }
    }

    if INVISIBLE.load(Relaxed) && ped != 0 && LAST_INVIS_PED.swap(ped, Relaxed) != ped {
        type SetVis = unsafe extern "system" fn(usize, u32);
        unsafe { game::<SetVis>(base, ENTITY_SET_RENDER_VISIBILITY)(ped, 0) };
    }

    if NEVER_WANTED.load(Relaxed) {
        if peek(base + WANTED_MAX_LEVEL, 4).is_some_and(|v| v != 0) {
            sync_max_wanted_level(base);
        }
        if ped != 0 && wanted_level(base, ped).is_some_and(|w| w > 0) {
            type SetWanted = unsafe extern "system" fn(usize, i32, u8, u8, u8);
            unsafe { game::<SetWanted>(base, SET_WANTED)(ped, 0, 1, 1, 1) };
        }
    }

    if VEH_GOD.load(Relaxed) {
        let vehicle = peek(base + PLAYER_VEHICLE, 8).unwrap_or(0) as usize;
        if vehicle != 0 && (LAST_GOD_VEH.swap(vehicle, Relaxed) != vehicle || vehicle_godmode_needs_refresh(base, vehicle)) {
            set_vehicle_godmode(base, vehicle, true);
            let _ = repair_vehicle_ptr(base, vehicle);
        }
    }

    if NO_VEH_TRACKER.load(Relaxed) {
        let vehicle = peek(base + PLAYER_VEHICLE, 8).unwrap_or(0) as usize;
        if vehicle != 0 {
            let _ = strip_vehicle_tracker(base, vehicle);
        }
        if now_ms.saturating_sub(LAST_TRACKER_SCAN_MS.load(Relaxed)) >= 250 {
            LAST_TRACKER_SCAN_MS.store(now_ms, Relaxed);
            let _ = strip_world_vehicle_trackers(base, 4);
        }
    }

    if CITY_BLACKOUT.load(Relaxed) && now_ms.saturating_sub(LAST_BLACKOUT_RESCAN_MS.load(Relaxed)) >= 2000 {
        LAST_BLACKOUT_RESCAN_MS.store(now_ms, Relaxed);
        let _ = cut_powergrid_zones(base);
    }

    if INF_AMMO.load(Relaxed) && ped != 0 {
        let _ = set_ped_infinite_ammo(base, ped, true);
        let _ = refill_ammo_once(base, ped);
    }

    if INF_STAMINA.load(Relaxed) && ped != 0 {
        let _ = refill_stamina_once(base, ped);
    }

    if (CUSTOM_GRAVITY_ACTIVE.load(Relaxed) || SUPER_JUMP_LEVEL.load(Relaxed) > 0) && ped != 0 {
        let gz = f32::from_bits(CUSTOM_GRAVITY_GZ.load(Relaxed));
        let _ = apply_ped_jump_height_scale(base, ped, gz);
        if SUPER_JUMP_LEVEL.load(Relaxed) > 0 {
            boost_active_jump_task(base, ped);
        }
    }

    if TELEPORT_PENDING.load(Relaxed) && ped != 0 {
        tick_pending_teleport(base, ped, now_ms);
    }
}

// ---------------------------------------------------------------------------
// Weather & Clock
// ---------------------------------------------------------------------------

fn sync_max_wanted_level(base: usize) {
    let max = if NEVER_WANTED.load(Relaxed) {
        0
    } else if SIX_STAR.load(Relaxed) {
        6
    } else {
        5
    };
    type SetMaxWanted = unsafe extern "system" fn(i32);
    // SAFETY: verified `WANTED_SET_MAX_LEVEL` (`0x14582f080`), clamps `0..=6` and updates
    // `g_nMaxWantedLevel` (`0x14a0206cc`) + `g_nMaxWantedCrimeScore` (`0x14a0206c8`).
    unsafe { game::<SetMaxWanted>(base, WANTED_SET_MAX_LEVEL)(max) };
}

fn vehicle_dyn_comp52(base: usize) -> Result<(usize, usize), String> {
    let vehicle = peek(base + PLAYER_VEHICLE, 8).unwrap_or(0) as usize;
    if vehicle == 0 {
        return Err("No current vehicle.".to_owned());
    }
    let id = peek(vehicle + ENTITY_ID, 4).ok_or("Vehicle entity ID unreadable.")? as u32;
    // SAFETY: verified `ECS_DYN_KIND52` (`0x1450bb780`).
    let dyn52 = unsafe { game::<EntityToComponent>(base, ECS_DYN_KIND52)(id) };
    if dyn52 == 0 {
        return Err("Vehicle physics component is not active.".to_owned());
    }
    Ok((vehicle, dyn52))
}

fn vehicle_rocket_boost(base: usize) -> Result<String, String> {
    let (vehicle, dyn52) = vehicle_dyn_comp52(base)?;
    #[repr(C, align(16))]
    struct Vec4([f32; 4]);
    let mut cur_vel = Vec4([0.0; 4]);
    type GetVel = unsafe extern "system" fn(usize, *mut Vec4);
    unsafe { game::<GetVel>(base, ENTITY_GET_VELOCITY)(dyn52, &mut cur_vel) };

    let fwd_x = peek(vehicle + 0x50, 4).map_or(0.0, |v| f32::from_bits(v as u32));
    let fwd_y = peek(vehicle + 0x54, 4).map_or(1.0, |v| f32::from_bits(v as u32));
    let cur_fwd = (cur_vel.0[0] * fwd_x + cur_vel.0[1] * fwd_y).max(0.0);
    let target_mps = (cur_fwd + 45.0).clamp(55.0, 130.0);

    let mut out_vel = Vec4([0.0; 4]);
    type SetForwardSpeed = unsafe extern "system" fn(usize, *mut Vec4, f32, u8, u8);
    // SAFETY: verified `VEH_SET_FORWARD_SPEED` (`0x1401e38c0`), 3rd arg `f32` in `xmm2`.
    unsafe { game::<SetForwardSpeed>(base, VEH_SET_FORWARD_SPEED)(dyn52, &mut out_vel, target_mps, 1, 1) };
    Ok(format!("Vehicle rocket boost -> {:.0} km/h ({:.0} mph).", target_mps * 3.6, target_mps * 2.236_94))
}

fn vehicle_super_brake(base: usize) -> Result<String, String> {
    let (_vehicle, dyn52) = vehicle_dyn_comp52(base)?;
    #[repr(C, align(16))]
    struct Vec4([f32; 4]);
    let mut out_vel = Vec4([0.0; 4]);
    type SetForwardSpeed = unsafe extern "system" fn(usize, *mut Vec4, f32, u8, u8);
    unsafe { game::<SetForwardSpeed>(base, VEH_SET_FORWARD_SPEED)(dyn52, &mut out_vel, 0.0, 1, 1) };
    let zero = Vec4([0.0; 4]);
    type SetLinVel = unsafe extern "system" fn(usize, *const Vec4);
    unsafe { game::<SetLinVel>(base, PHYS_SET_LINEAR_VELOCITY)(dyn52, &zero) };
    Ok("Vehicle halted (super brake).".to_owned())
}

fn vehicle_jump(base: usize) -> Result<String, String> {
    let (_vehicle, dyn52) = vehicle_dyn_comp52(base)?;
    #[repr(C, align(16))]
    struct Vec4([f32; 4]);
    let mut vel = Vec4([0.0; 4]);
    type GetVel = unsafe extern "system" fn(usize, *mut Vec4);
    unsafe { game::<GetVel>(base, ENTITY_GET_VELOCITY)(dyn52, &mut vel) };
    vel.0[2] = (vel.0[2].max(0.0) + 14.0).min(28.0);
    type SetLinVel = unsafe extern "system" fn(usize, *const Vec4);
    // SAFETY: verified `PHYS_SET_LINEAR_VELOCITY` (`0x1401e3b80`), 16-byte aligned `*const Vec4`.
    unsafe { game::<SetLinVel>(base, PHYS_SET_LINEAR_VELOCITY)(dyn52, &vel) };
    Ok(format!("Vehicle launched upward (vz = +{:.1} m/s).", vel.0[2]))
}

fn clear_weather_override(base: usize) -> Result<String, String> {
    type ClearWeather = unsafe extern "system" fn();
    // SAFETY: verified `WEATHER_CLEAR_OVERRIDE` (`0x142372030`).
    unsafe { game::<ClearWeather>(base, WEATHER_CLEAR_OVERRIDE)() };
    refresh_weather_catalog(base);
    Ok("Weather override cleared (dynamic weather cycle resumed).".to_owned())
}

fn trigger_lightning(base: usize, ped: usize, targeted: bool) -> Result<String, String> {
    if !targeted {
        type Flash = unsafe extern "system" fn();
        // SAFETY: verified `FORCE_LIGHTNING_FLASH` (`0x142372290`).
        unsafe { game::<Flash>(base, FORCE_LIGHTNING_FLASH)() };
        return Ok("Forced sky lightning flash!".to_owned());
    }
    #[repr(C, align(16))]
    struct Vec4([f32; 4]);
    let mut pos = Vec4([0.0; 4]);
    // SAFETY: `PED_GetPlayerWorldPosition` (`0x144f93c60`) takes ONE argument: `(*mut Vec4)`!
    type GetPos = unsafe extern "system" fn(*mut Vec4);
    unsafe { game::<GetPos>(base, PLAYER_WORLD_POS)(&mut pos) };
    let mut fx = peek(ped + 0x50, 4).map_or(0.0, |v| f32::from_bits(v as u32));
    let mut fy = peek(ped + 0x54, 4).map_or(1.0, |v| f32::from_bits(v as u32));
    let len = (fx * fx + fy * fy).sqrt();
    if len > 1e-4 {
        fx /= len;
        fy /= len;
    } else {
        fx = 0.0;
        fy = 1.0;
    }
    let tx = pos.0[0] + fx * 25.0;
    let ty = pos.0[1] + fy * 25.0;
    type GroundZ = unsafe extern "system" fn(f32, f32) -> f32;
    let gz = unsafe { game::<GroundZ>(base, GET_GROUND_Z)(tx, ty) };
    let tz = if gz.is_finite() && gz > -190.0 { gz } else { pos.0[2] };
    let target = Vec4([tx, ty, tz, 0.0]);
    type StrikeAt = unsafe extern "system" fn(*const Vec4);
    // SAFETY: verified `FORCE_LIGHTNING_STRIKE` (`0x143387990`), 16-byte aligned `*const Vec4`.
    unsafe { game::<StrikeAt>(base, FORCE_LIGHTNING_STRIKE)(&target) };
    Ok(format!("Triggered lightning bolt at ({tx:.0}, {ty:.0}, z={tz:.1})!"))
}

/// Power-grid zone indices whose `isPowered` bit (bit 0 at `zone + 0x14`) was cleared by City Blackout.
static BLACKOUT_DISABLED_ZONES: Mutex<Option<HashSet<usize>>> = Mutex::new(None);

/// Cuts all currently powered zones across the entire power-grid zone table
/// (`DAT_1475289ac` / `DAT_1475289b0`), returning `(newly_cut, total_zones)`.
fn cut_powergrid_zones(base: usize) -> Result<(usize, usize), String> {
    let count = peek(base + POWERGRID_ZONE_COUNT, 4).ok_or("Power-grid zone count unreadable.")? as usize;
    let zones = peek(base + POWERGRID_ZONES, 8).unwrap_or(0) as usize;
    if count == 0 || zones == 0 {
        return Err("Power-grid zone table is not initialized yet.".to_owned());
    }
    let n = count.min(524_288);
    let mut guard = BLACKOUT_DISABLED_ZONES.lock().unwrap_or_else(|e| e.into_inner());
    let saved = guard.get_or_insert_with(HashSet::new);
    let mut cut = 0usize;
    for i in 0..n {
        let flag_addr = zones + i * 0x18 + 0x14;
        if let Some(raw) = peek(flag_addr, 1) {
            let b = raw as u8;
            if (b & 1) != 0 {
                // SAFETY: verified in `FUN_14004bd60`, `FUN_14004be40`, `FUN_144da33f0`, and `FUN_144dd7720`:
                // clearing bit 0 at `zone + 0x14` makes `FUN_14004bd60` return `0.0f` power
                // cleanly so `FUN_140225b60` aborts light submission and `FUN_144e699c0` darkens emissives.
                unsafe { std::ptr::write_volatile(flag_addr as *mut u8, b & !1) };
                saved.insert(i);
                cut += 1;
            }
        }
    }
    Ok((cut, count))
}

fn set_city_blackout(base: usize, on: bool) -> Result<String, String> {
    if on {
        let (cut, total) = cut_powergrid_zones(base)?;
        LAST_BLACKOUT_RESCAN_MS.store(millis_since_start(), Relaxed);
        CITY_BLACKOUT.store(true, Relaxed);
        feed::set_city_blackout(true);
        sync_ticking();
        let total_cut = BLACKOUT_DISABLED_ZONES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or(0, HashSet::len);
        tracing::info!(newly_cut = cut, total_cut, total_zones = total, "title cheats: city blackout enabled");
        Ok(format!("City blackout enabled ({total_cut}/{total} power-grid zones cut)."))
    } else {
        let count = peek(base + POWERGRID_ZONE_COUNT, 4).unwrap_or(0) as usize;
        let zones = peek(base + POWERGRID_ZONES, 8).unwrap_or(0) as usize;
        let n = count.min(524_288);
        let mut guard = BLACKOUT_DISABLED_ZONES.lock().unwrap_or_else(|e| e.into_inner());
        let mut restored = 0usize;
        if let Some(saved) = guard.as_mut() {
            if zones != 0 {
                for &i in saved.iter() {
                    if i < n {
                        let flag_addr = zones + i * 0x18 + 0x14;
                        if let Some(raw) = peek(flag_addr, 1) {
                            unsafe { std::ptr::write_volatile(flag_addr as *mut u8, (raw as u8) | 1) };
                            restored += 1;
                        }
                    }
                }
            }
            saved.clear();
        }
        CITY_BLACKOUT.store(false, Relaxed);
        feed::set_city_blackout(false);
        sync_ticking();
        Ok(format!("City power restored ({restored} power-grid zones back online)."))
    }
}

fn set_visual_mode(base: usize, hash: u32) -> Result<String, String> {
    type ClearTc = unsafe extern "system" fn();
    type SetTc = unsafe extern "system" fn(u32);
    // Always clear first so strength resets cleanly to 1.0 and fade-out flags are cleared.
    // SAFETY: verified `TIMECYCLE_CLEAR_MODIFIER` (`0x143c35f40`).
    unsafe { game::<ClearTc>(base, TIMECYCLE_CLEAR_MODIFIER)() };
    if hash == 0 {
        VISUAL_MODE_ACTIVE.store(0, Relaxed);
        feed::set_visual_mode_hash(0);
        return Ok("Visual mode cleared (vanilla rendering restored).".to_owned());
    }
    // SAFETY: verified `TIMECYCLE_SET_MODIFIER` (`0x143c23680`).
    unsafe { game::<SetTc>(base, TIMECYCLE_SET_MODIFIER)(hash) };
    let idx = peek(base + TIMECYCLE_ACTIVE_MOD_IDX, 4).map(|v| v as u32 as i32).unwrap_or(-1);
    if idx < 0 {
        VISUAL_MODE_ACTIVE.store(0, Relaxed);
        feed::set_visual_mode_hash(0);
        return Err(format!("Timecycle modifier {hash:#010x} was not found in this build's archive."));
    }
    VISUAL_MODE_ACTIVE.store(hash, Relaxed);
    feed::set_visual_mode_hash(hash);
    Ok(format!("Visual mode applied (modifier #{idx}, hash {hash:#010x})."))
}

fn set_weather_immediate(base: usize, index: u32, lock: bool) -> Result<String, String> {
    let count = peek(base + WEATHER_COUNT, 4).unwrap_or(0) as u32;
    if count == 0 || index >= count {
        return Err(format!("Weather index {index} out of range (table has {count} entries)."));
    }
    type SetImmediate = unsafe extern "system" fn(u32, u32);
    // SAFETY: verified at load; flags bit 0 = lock weather.
    unsafe { game::<SetImmediate>(base, WEATHER_SET_IMMEDIATE)(index, u32::from(lock)) };
    refresh_weather_catalog(base);
    let label = feed::weathers()
        .entries
        .iter()
        .find(|e| e.index == index)
        .map(|e| e.name.clone())
        .unwrap_or_else(|| format!("Weather #{index}"));
    Ok(format!("Weather set to {label}{}.", if lock { " (locked)" } else { "" }))
}

/// Default `0x40`-byte `FallenSnow` layer entry matching `FUN_144055b80`, used when
/// `common:/data/effects/FallenSnow.xml` is absent from the build's archives so
/// `FUN_140ff9850` and the `CFallenSnow` GPU parameter buffers have valid non-zero values.
#[repr(C, align(16))]
struct FallenSnowDefaultEntry([u32; 16]);

static FALLEN_SNOW_DEFAULT_ENTRY: FallenSnowDefaultEntry = FallenSnowDefaultEntry([
    1.0_f32.to_bits(),   // +0x00: [0] scale / strength
    0.25_f32.to_bits(),  // +0x04: [1]
    1.0_f32.to_bits(),   // +0x08: [2]
    1.0_f32.to_bits(),   // +0x0c: [3]
    1.25_f32.to_bits(),  // +0x10: [4]
    2.0_f32.to_bits(),   // +0x14: [5]
    0.5_f32.to_bits(),   // +0x18: [6]
    180.8_f32.to_bits(), // +0x1c: [7] fade start distance
    210.0_f32.to_bits(), // +0x20: [8] fade end distance
    50.0_f32.to_bits(),  // +0x24: [9]
    150.0_f32.to_bits(), // +0x28: [10]
    0.0_f32.to_bits(),   // +0x2c: [11]
    1,                   // +0x30: [12] enabled
    0,                   // +0x34: [13] type
    0,                   // +0x38: [14] layer
    1.0_f32.to_bits(),   // +0x3c: [15] global coverage scale read by `FUN_140ff9850`
]);

/// Packs two `0x34`-byte layers into the `0x68`-byte GPU structured buffer layout built by
/// `FUN_145782540` (`_DAT_149165040` / `_DAT_1491650b0` / `_DAT_149165120`).
fn pack_fallen_snow_gpu_params(no_distance_fade: bool) -> [f32; 26] {
    let (inv_span, fade_bias) = if no_distance_fade {
        (1.0_f32, -9999.0_f32)
    } else {
        let inv = 1.0_f32 / (210.0_f32 - 180.8_f32);
        (inv, -180.8_f32 * inv)
    };
    let layer = [
        1.0,       // +0x00: [0]
        inv_span,  // +0x04: 1 / (end - start)
        fade_bias, // +0x08: -start / (end - start)
        50.0,      // +0x0c: [9]
        150.0,     // +0x10: [10]
        1.0,       // +0x14: [12] enabled
        0.25,      // +0x18: [1]
        1.0,       // +0x1c: [2]
        1.0,       // +0x20: [3]
        1.25,      // +0x24: [4]
        2.0,       // +0x28: [5]
        0.5,       // +0x2c: [6]
        0.0,       // +0x30: [11]
    ];
    let mut out = [0.0_f32; 26];
    out[..13].copy_from_slice(&layer);
    out[13..].copy_from_slice(&layer);
    out
}

/// Ensures `CFallenSnow`'s placed GPU buffers (`+0x2a0`, `+0x2a8`, `+0x2b0`) and global
/// parameter pointers (`DAT_149165190` / `DAT_1491651b0`) hold valid non-zero defaults when
/// `common:/data/effects/FallenSnow.xml` is missing from the archives.
fn ensure_fallen_snow_defaults(base: usize, fallen_snow: usize) {
    let default_entry_ptr = (&FALLEN_SNOW_DEFAULT_ENTRY as *const FallenSnowDefaultEntry) as usize;
    for rva in [FALLEN_SNOW_PARAMS_PRIMARY, FALLEN_SNOW_PARAMS_GLOBAL] {
        if peek(base + rva, 8) == Some(0) {
            unsafe { std::ptr::write_volatile((base + rva) as *mut usize, default_entry_ptr) };
        }
    }
    let primary_params = pack_fallen_snow_gpu_params(false);
    let no_fade_params = pack_fallen_snow_gpu_params(true);
    for (field_off, params) in [
        (0x2a0usize, &primary_params),
        (0x2a8usize, &no_fade_params),
        (0x2b0usize, &no_fade_params),
    ] {
        let buf_obj = peek(fallen_snow + field_off, 8).unwrap_or(0) as usize;
        if buf_obj == 0 {
            continue;
        }
        // `GFX_CreateBufferPlacedMemory` stores the CPU-writable placed buffer pointer at `+0x18`.
        let backing = peek(buf_obj + 0x18, 8).unwrap_or(0) as usize;
        if backing == 0 || peek(backing, 4) != Some(0) {
            continue;
        }
        if peek(backing + 0x64, 4).is_some() {
            unsafe {
                std::ptr::copy_nonoverlapping(params.as_ptr(), backing as *mut f32, params.len());
            }
        }
    }
}

/// Saved vanilla GPU emitter entry (`0x110` bytes in `*(DAT_149e6f0e8 + 0x18)`) for
/// `hail_drop` (`0x62f8_544c`) before snow-flake shading overrides are applied, so turning
/// snow off restores vanilla hail rendering cleanly.
static HAIL_EMITTER_BACKUP: Mutex<Option<(usize, [u8; 0x110])>> = Mutex::new(None);
/// Whether we enabled the wind-speed override for snow/blizzard (so `Off`/`Ground` only
/// clears our own wind override).
static SNOW_WIND_OVERRIDE_ACTIVE: AtomicBool = AtomicBool::new(false);
/// One-time diagnostic dump of the weather particle emitter table on first snow activation.
static WEATHER_EMITTERS_LOGGED: AtomicBool = AtomicBool::new(false);

/// Patches (or restores) the `hail_drop` (`0x62f8_544c`) entry inside the placed GPU
/// weather-particle structured buffer (`*(DAT_149e6f0e8 + 0x18)`, stride `0x110`) so falling
/// precipitation renders as bright white snowflakes under ambient sky light instead of dark
/// pellets.
///
/// In `PS_Weather_Particle`:
/// - `+0x78` (`[f32; 4]`): `scattering` (`scatter = rgb * lerp(1.0, albedo.rgb, w)`)
/// - `+0x88` (`[f32; 4]`): `scattering_scale`
/// - `+0x98` (`[f32; 4]`): `absorption` (`extinction = absorption.rgb * (1 - w * albedo.rgb) + scatter`)
/// - `+0xa8` (`[f32; 4]`): `absorption_scale`
/// - `+0xd0` (`f32`): `opaque_alpha_threshold` (`1.0` cleanly disables `opaque_frac * albedo.rgb`
///   diffuse occlusion so missing/dark albedo textures never turn flakes black, while preserving
///   the particle's alpha silhouette via volumetric `vol_density`)
///
/// With `scattering = [35, 35, 35, 0]` and `absorption = [-25, -25, -25, 0]`, `extinction = +10`
/// (strictly positive, `exp(-10*d) in (0, 1)`) and `scatter / extinction = 3.5`, which maps
/// isotropic ambient sky radiance `L_ambient / (4*pi)` to `0.278 * L_ambient` — matching the
/// white ground snow (`0.85 * L_ambient / pi = 0.270 * L_ambient`) instead of appearing black.
fn patch_hail_emitter_for_snow(base: usize, enable: bool) {
    const HAIL_DROP_HASH: u32 = 0x62f8_544c;
    const RAIN_DROP_HASH: u32 = 0xe947_723d;
    const CPU_STRIDE: usize = 0x240;
    const GPU_STRIDE: usize = 0x110;

    let count = peek(base + WEATHER_PTFX_EMITTER_COUNT, 4).unwrap_or(0) as usize;
    let emitters = peek(base + WEATHER_PTFX_EMITTERS, 8).unwrap_or(0) as usize;
    let gpu_buf_obj = peek(base + WEATHER_PTFX_GPU_EMITTER_BUF, 8).unwrap_or(0) as usize;
    if count == 0 || count > 256 || emitters == 0 || gpu_buf_obj == 0 {
        return;
    }
    let backing = peek(gpu_buf_obj + 0x18, 8).unwrap_or(0) as usize;
    if backing == 0 {
        return;
    }

    let mut hail_idx: Option<usize> = None;
    let log_emitters = !WEATHER_EMITTERS_LOGGED.swap(true, Relaxed);
    for i in 0..count {
        let Some(hash) = peek(emitters + i * CPU_STRIDE, 4).map(|v| v as u32) else {
            break;
        };
        if hash == HAIL_DROP_HASH {
            hail_idx = Some(i);
        }
        if log_emitters && (hash == HAIL_DROP_HASH || hash == RAIN_DROP_HASH || count <= 16) {
            let em = emitters + i * CPU_STRIDE;
            let gpu = backing + i * GPU_STRIDE;
            let read_f32 = |addr: usize| peek(addr, 4).map(|v| f32::from_bits(v as u32)).unwrap_or(0.0);
            tracing::info!(
                idx = i,
                hash = format_args!("{hash:#010x}"),
                tex_albedo = format_args!("{:#018x}", peek(em + 0x08, 8).unwrap_or(0)),
                tex_normal = format_args!("{:#018x}", peek(em + 0x10, 8).unwrap_or(0)),
                tex_opacity = format_args!("{:#018x}", peek(em + 0x18, 8).unwrap_or(0)),
                tex_emissive = format_args!("{:#018x}", peek(em + 0x20, 8).unwrap_or(0)),
                scatter = ?[read_f32(gpu + 0x78), read_f32(gpu + 0x7c), read_f32(gpu + 0x80), read_f32(gpu + 0x84)],
                absorb = ?[read_f32(gpu + 0x98), read_f32(gpu + 0x9c), read_f32(gpu + 0xa0), read_f32(gpu + 0xa4)],
                vol_alpha_scale = read_f32(gpu + 0xcc),
                opaque_thresh = read_f32(gpu + 0xd0),
                "title cheats: weather particle emitter"
            );
        }
    }

    let Some(idx) = hail_idx else {
        return;
    };
    let entry_addr = backing + idx * GPU_STRIDE;
    if peek(entry_addr, 4).is_none() || peek(entry_addr + GPU_STRIDE - 4, 4).is_none() {
        return;
    }

    let mut guard = HAIL_EMITTER_BACKUP.lock().unwrap_or_else(|e| e.into_inner());
    if enable {
        if guard.is_none()
            && let Some(orig) = read(entry_addr, GPU_STRIDE)
            && let Ok(arr) = <[u8; GPU_STRIDE]>::try_from(orig)
        {
            *guard = Some((idx, arr));
        }
        let scatter: [f32; 4] = [35.0, 35.0, 35.0, 0.0];
        let ones: [f32; 4] = [1.0, 1.0, 1.0, 1.0];
        let absorb: [f32; 4] = [-25.0, -25.0, -25.0, 0.0];
        unsafe {
            std::ptr::copy_nonoverlapping(scatter.as_ptr(), (entry_addr + 0x78) as *mut f32, 4);
            std::ptr::copy_nonoverlapping(ones.as_ptr(), (entry_addr + 0x88) as *mut f32, 4);
            std::ptr::copy_nonoverlapping(absorb.as_ptr(), (entry_addr + 0x98) as *mut f32, 4);
            std::ptr::copy_nonoverlapping(ones.as_ptr(), (entry_addr + 0xa8) as *mut f32, 4);
            std::ptr::write_volatile((entry_addr + 0xd0) as *mut f32, 1.0);
        }
    } else if let Some((_, orig)) = guard.take().filter(|(saved_idx, _)| *saved_idx == idx) {
        unsafe {
            std::ptr::copy_nonoverlapping(orig.as_ptr(), entry_addr as *mut u8, GPU_STRIDE);
        }
    }
}

/// Switches ground fallen-snow coverage (`CFallenSnow` at `FALLEN_SNOW_PTR`),
/// weather snow level (`WEATHER_SNOW_OVERRIDE`), freezing temperature
/// (`WEATHER_TEMP_OVERRIDE`, triggering ped cold breath & exhaust steam below 3°C),
/// frozen/dry road wetness (`WEATHER_WETNESS_OVERRIDE`), blizzard wind speed
/// (`WIND_SPEED_OVERRIDE_*`, triggering blowing snow off trees >= 5 m/s), and GPU
/// precipitation flakes (`WEATHER_PTFX_*`, with white snowflake shading) together:
/// - `0`: Off (restores normal weather behavior)
/// - `1`: Ground snow (global fallen-snow coverage + freezing temp + dry roads)
/// - `2`: Snowfall (ground snow + white falling flakes + gentle breeze & blowing tree snow)
/// - `3`: Blizzard (deep ground snow + heavy white snowfall + strong blizzard wind & tree snow)
fn set_snow_mode(base: usize, mode: u8) -> Result<String, String> {
    let mode = mode.min(3);
    let fallen_snow = peek(base + FALLEN_SNOW_PTR, 8).unwrap_or(0) as usize;
    if fallen_snow == 0 {
        return Err("FallenSnow system is not initialized yet.".to_owned());
    }
    if peek(fallen_snow + 0x220, 4).is_none()
        || peek(fallen_snow + 0x228, 1).is_none()
        || peek(fallen_snow + 0x840, 8).is_none()
        || peek(base + FALLEN_SNOW_GLOBAL_TEX, 8).is_none()
        || peek(base + FALLBACK_WHITE_TEX, 8).is_none()
        || peek(base + WEATHER_SNOW_OVERRIDE, 4).is_none()
        || peek(base + WEATHER_TEMP_OVERRIDE, 4).is_none()
        || peek(base + WEATHER_WETNESS_OVERRIDE, 4).is_none()
        || peek(base + WIND_SPEED_OVERRIDE_VAL, 4).is_none()
        || peek(base + WIND_SPEED_OVERRIDE_ENABLED, 1).is_none()
        || peek(base + WEATHER_PTFX_DENSITY_OVERRIDE, 4).is_none()
        || peek(base + WEATHER_PTFX_HEAVINESS_OVERRIDE, 4).is_none()
        || peek(base + WEATHER_PTFX_HAIL_OVERRIDE, 4).is_none()
        || peek(base + WEATHER_PTFX_EMITTER_OVERRIDE, 4).is_none()
    {
        return Err("Snow weather globals are not readable.".to_owned());
    }

    let (coverage_type, snow_override, temp_c, wetness, wind_mps, ptfx): (
        u32,
        f32,
        f32,
        f32,
        Option<f32>,
        Option<(f32, f32, f32)>,
    ) = match mode {
        0 => (0, -1.0, -101.0, -1.0, None, None),
        1 => (2, 0.5, -2.0, 0.0, None, None),
        2 => (2, 1.0, -5.0, 0.0, Some(8.0), Some((0.75, 0.60, 1.0))),
        _ => (3, 1.0, -12.0, 0.0, Some(18.0), Some((1.0, 1.0, 1.0))),
    };

    type OnCoverageChanged = unsafe extern "system" fn(usize);
    let cur_cov = peek(fallen_snow + 0x220, 4).unwrap_or(0) as u32;
    let white_tex = peek(base + FALLBACK_WHITE_TEX, 8).unwrap_or(0) as usize;
    if cur_cov != coverage_type {
        // When switching between two global coverage presets (2 <-> 3), pass through
        // 0 first so `FUN_143a07550` cleanly releases the previous global texture ref
        // and clears the cached texture pointer before streaming the new preset.
        if cur_cov >= 2 && coverage_type != 0 {
            unsafe {
                std::ptr::write_volatile((fallen_snow + 0x220) as *mut u32, 0);
                game::<OnCoverageChanged>(base, FALLEN_SNOW_ON_TYPE_CHANGED)(fallen_snow);
            }
        }
        unsafe {
            if coverage_type > 0 {
                std::ptr::write_volatile((fallen_snow + 0x228) as *mut u8, 1);
            }
            std::ptr::write_volatile((fallen_snow + 0x220) as *mut u32, coverage_type);
            game::<OnCoverageChanged>(base, FALLEN_SNOW_ON_TYPE_CHANGED)(fallen_snow);
        }
    }

    if coverage_type > 0 {
        // Populate default snow layer parameters if `FallenSnow.xml` is absent.
        ensure_fallen_snow_defaults(base, fallen_snow);
        // `FUN_143a07f30` gates the entire `fallen_snow.fx` pass on `*(g_FallenSnow + 0x840) != 0`
        // (and never dereferences it when already non-null; `FUN_1457810a0` already bound valid
        // fallback textures at boot). Set a sentinel when the RPF lacks the legacy txd asset.
        if peek(fallen_snow + 0x840, 8) == Some(0) {
            unsafe { std::ptr::write_volatile((fallen_snow + 0x840) as *mut usize, 1) };
        }
        // `FUN_143a07860` binds `DAT_149165038` as the global snow coverage mask, falling back to
        // black (0% coverage) when null. Bind the engine's 1x1 white texture when the legacy map
        // asset isn't present so ground snow covers the scene.
        if peek(base + FALLEN_SNOW_GLOBAL_TEX, 8) == Some(0) && white_tex != 0 {
            unsafe { std::ptr::write_volatile((base + FALLEN_SNOW_GLOBAL_TEX) as *mut usize, white_tex) };
        }
    } else {
        // Clean up our fallback sentinels when disabling snow.
        if peek(fallen_snow + 0x840, 8) == Some(1) {
            unsafe { std::ptr::write_volatile((fallen_snow + 0x840) as *mut usize, 0) };
        }
        if white_tex != 0 && peek(base + FALLEN_SNOW_GLOBAL_TEX, 8) == Some(white_tex as u64) {
            unsafe { std::ptr::write_volatile((base + FALLEN_SNOW_GLOBAL_TEX) as *mut usize, 0) };
        }
    }

    patch_hail_emitter_for_snow(base, ptfx.is_some());

    let (density, heaviness, hail) = ptfx.unwrap_or((-1.0, -1.0, -1.0));
    unsafe {
        std::ptr::write_volatile((base + WEATHER_SNOW_OVERRIDE) as *mut f32, snow_override);
        std::ptr::write_volatile((base + WEATHER_TEMP_OVERRIDE) as *mut f32, temp_c);
        std::ptr::write_volatile((base + WEATHER_WETNESS_OVERRIDE) as *mut f32, wetness);
        if let Some(speed) = wind_mps {
            std::ptr::write_volatile((base + WIND_SPEED_OVERRIDE_VAL) as *mut f32, speed);
            std::ptr::write_volatile((base + WIND_SPEED_OVERRIDE_ENABLED) as *mut u8, 1);
            SNOW_WIND_OVERRIDE_ACTIVE.store(true, Relaxed);
        } else if SNOW_WIND_OVERRIDE_ACTIVE.swap(false, Relaxed) {
            std::ptr::write_volatile((base + WIND_SPEED_OVERRIDE_ENABLED) as *mut u8, 0);
        }
        std::ptr::write_volatile((base + WEATHER_PTFX_DENSITY_OVERRIDE) as *mut f32, density);
        std::ptr::write_volatile((base + WEATHER_PTFX_HEAVINESS_OVERRIDE) as *mut f32, heaviness);
        std::ptr::write_volatile((base + WEATHER_PTFX_HAIL_OVERRIDE) as *mut f32, hail);
        std::ptr::write_volatile((base + WEATHER_PTFX_EMITTER_OVERRIDE) as *mut i32, -1);
    }

    tracing::info!(
        mode,
        coverage_type,
        temp_c,
        wetness,
        wind_mps = wind_mps.unwrap_or(-1.0),
        txd_840 = peek(fallen_snow + 0x840, 8).unwrap_or(0),
        global_tex = peek(base + FALLEN_SNOW_GLOBAL_TEX, 8).unwrap_or(0),
        params_global = peek(base + FALLEN_SNOW_PARAMS_GLOBAL, 8).unwrap_or(0),
        "title cheats: snow mode updated"
    );

    feed::set_snow_mode(mode);
    Ok(match mode {
        0 => "Snow weather disabled (restored normal weather).".to_owned(),
        1 => "Ground snow enabled (fallen snow + freezing air/breath).".to_owned(),
        2 => "Snowfall enabled (ground snow + white flakes + cold breath & tree snow).".to_owned(),
        _ => "Blizzard enabled (deep snow + heavy white snowfall + blizzard wind & cold breath).".to_owned(),
    })
}

fn set_clock_time(base: usize, hour: u8, minute: u8, advance_day: bool) -> Result<String, String> {
    let h = u32::from(hour % 24);
    let m = u32::from(minute % 60);
    let clock = || Some((peek(base + CLOCK_TIME, 4)? as u32, peek(base + CLOCK_TIME + 4, 4)? as u32));
    let before = clock();
    type SetClock = unsafe extern "system" fn(u32, u32, u32);
    let target = if advance_day { ADVANCE_CLOCK } else { SET_CLOCK_EXACT };
    unsafe { game::<SetClock>(base, target)(h, m, 0) };
    match (before, clock()) {
        (Some(was), Some(now)) => Ok(format!("Clock {:02}:{:02} -> {:02}:{:02}.", was.0, was.1, now.0, now.1)),
        _ => Ok(format!("Clock set to {:02}:{:02}.", h, m)),
    }
}

fn freeze_time(base: usize, on: bool) -> Result<String, String> {
    // SAFETY: verified `CLOCK_UPDATE` checks `g_bClockPaused` at `base + CLOCK_PAUSED` (1 byte).
    let ptr = (base + CLOCK_PAUSED) as *mut u8;
    if peek(base + CLOCK_PAUSED, 1).is_none() {
        return Err("Clock pause byte is not readable.".to_owned());
    }
    unsafe { std::ptr::write_volatile(ptr, u8::from(on)) };
    feed::set_freeze_time(on);
    Ok(if on { "Time frozen.".to_owned() } else { "Time resumed.".to_owned() })
}

// ---------------------------------------------------------------------------
// Time Scale, World Gravity, Infinite Ammo, Infinite Stamina & Waypoint TP
// ---------------------------------------------------------------------------

fn set_time_scale(base: usize, scale_bits: u32) -> Result<String, String> {
    let raw = f32::from_bits(scale_bits);
    if !raw.is_finite() {
        return Err("Time scale must be a finite number.".to_owned());
    }
    let scale = raw.clamp(0.1, 3.0);
    if peek(base + TIME_SCALE_MODE, 4).is_none() {
        return Err("Time scale mode global is not readable.".to_owned());
    }
    // `FUN_143e957b0` reduces 7 slots using MIN when mode == 0 (clamping >1.0 back
    // to 1.0) and MAX when mode == 1. Switch mode automatically for fast-forward.
    let mode: u32 = if scale > 1.0 { 1 } else { 0 };
    unsafe { std::ptr::write_volatile((base + TIME_SCALE_MODE) as *mut u32, mode) };

    type SetScale = unsafe extern "system" fn(f32);
    // SAFETY: verified at load (`TIME_SET_SCALE` = `FUN_143e957b0`, f32 in xmm0).
    unsafe { game::<SetScale>(base, TIME_SET_SCALE)(scale) };

    let effective = peek(base + TIME_SCALE_EFFECTIVE, 4)
        .map(|v| f32::from_bits(v as u32))
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(scale);
    feed::set_time_scale(effective);
    Ok(format!("Time scale set to {effective:.2}x."))
}

/// Saved original ped jump trajectory gravity floats (`DAT_149aa3130` & `DAT_149aa3134`)
/// so restoring Normal (`-9.8`) restores the exact game-loaded values.
static ORIG_PED_JUMP_GRAVITY: OnceLock<(f32, f32)> = OnceLock::new();
/// Saved original player ped jump target heights (`*(jump_cfg + 0x00 / +0x04)`).
static ORIG_PED_JUMP_HEIGHTS: OnceLock<(f32, f32)> = OnceLock::new();
/// Saved original player ped jump distances (`*(jump_cfg + 0x08 / +0x0c)`).
static ORIG_PED_JUMP_DISTS: OnceLock<(f32, f32)> = OnceLock::new();
/// Saved original player ped jump gravity scale (`*(jump_cfg + 0x10)`).
static ORIG_PED_JUMP_GSCALE: OnceLock<f32> = OnceLock::new();
/// Whether a non-default world gravity preset is active (keeps ped jump height scaling synced).
static CUSTOM_GRAVITY_ACTIVE: AtomicBool = AtomicBool::new(false);
/// Active world Z-gravity (`f32::to_bits`, default `-9.8`).
static CUSTOM_GRAVITY_GZ: AtomicU32 = AtomicU32::new(0xc11c_cccd); // -9.8f32

fn super_jump_mult(level: u8) -> f32 {
    match level {
        0 => 1.0,
        1 => 3.0,
        2 => 7.5,
        _ => 16.0,
    }
}

/// Computes the target-height multiplier for `FUN_142fe3310` (`v_z = sqrt(2 * mag * h)`)
/// so low / Moon / Zero-G gravity preserves full normal jump launch speed instead of
/// shrinking `v_z` down to a tiny hop.
fn gravity_jump_height_scale(gz: f32) -> f32 {
    if (gz - (-9.8)).abs() < 0.05 || gz < -9.8 {
        1.0
    } else if gz.abs() < 0.05 {
        // Zero-G (`DAT_146dd5d7c` nudged to 0.05): `sqrt(2 * 0.05 * 120 * h)` preserves ~normal launch speed.
        120.0
    } else if gz < 0.0 {
        // Low / Moon gravity: scale height inversely with |gz| so launch speed stays normal and apex rises 9.8/|gz|x.
        (9.8 / gz.abs()).clamp(1.0, 20.0)
    } else {
        // Inverted (+Z) gravity: strong upward jump launch to break ground-snap into upward flight.
        8.0
    }
}

/// Scales the player ped's jump target heights, distances & gravity scale
/// (`FUN_141fede30(ped_id) + 0x00..+0x10`) for both custom gravity compensation
/// and Super Jump presets. Handles the engine's `-1.0f` default height sentinel
/// (which `PED_ApplyJumpLaunchVelocity` blends to `1.0m`).
fn apply_ped_jump_height_scale(base: usize, ped: usize, gz: f32) -> Option<(f32, f32)> {
    if ped == 0 {
        return None;
    }
    let id = peek(ped + ENTITY_ID, 4)? as u32;
    // SAFETY: verified at load (`PED_JUMP_CONFIG` = `FUN_141fede30`).
    let cfg = unsafe { game::<EntityToComponent>(base, PED_JUMP_CONFIG)(id) };
    if cfg == 0 {
        return None;
    }
    let cur_h0 = peek(cfg, 4).map(|v| f32::from_bits(v as u32))?;
    let cur_h1 = peek(cfg + 4, 4).map(|v| f32::from_bits(v as u32))?;
    if !cur_h0.is_finite() || !cur_h1.is_finite() {
        return None;
    }
    let &(orig_h0, orig_h1) = ORIG_PED_JUMP_HEIGHTS.get_or_init(|| (cur_h0, cur_h1));

    let sj_level = SUPER_JUMP_LEVEL.load(Relaxed);
    let sj_mult = super_jump_mult(sj_level);
    let grav_scale = gravity_jump_height_scale(gz);
    let restore_exact = sj_level == 0 && (grav_scale - 1.0).abs() < 1e-3;

    let (next_h0, next_h1) = if restore_exact {
        (orig_h0, orig_h1)
    } else {
        // `PED_ApplyJumpLaunchVelocity` treats `h < 0.0` (default `-1.0`) as `1.0m`.
        let base_h0 = if orig_h0 > 0.05 { orig_h0 } else { 1.0 };
        let base_h1 = if orig_h1 > 0.05 { orig_h1 } else { 1.25 };
        let scale = grav_scale * sj_mult;
        (base_h0 * scale, base_h1 * scale)
    };
    if (cur_h0 - next_h0).abs() > 1e-3 || (cur_h1 - next_h1).abs() > 1e-3 {
        // SAFETY: `cfg` is the live ped jump config at `ECS_GetComponentSlot33 + 0xcc0` verified in `FUN_142fe3310`.
        unsafe {
            std::ptr::write_volatile(cfg as *mut f32, next_h0);
            std::ptr::write_volatile((cfg + 4) as *mut f32, next_h1);
        }
    }
    if let (Some(cur_d0), Some(cur_d1)) = (
        peek(cfg + 8, 4).map(|v| f32::from_bits(v as u32)),
        peek(cfg + 12, 4).map(|v| f32::from_bits(v as u32)),
    ) && cur_d0.is_finite()
        && cur_d1.is_finite()
    {
        let &(orig_d0, orig_d1) = ORIG_PED_JUMP_DISTS.get_or_init(|| (cur_d0, cur_d1));
        let (next_d0, next_d1) = if restore_exact {
            (orig_d0, orig_d1)
        } else if orig_d0 > 0.05 && orig_d1 > 0.05 {
            let d_scale = sj_mult.sqrt();
            (orig_d0 * d_scale, orig_d1 * d_scale)
        } else {
            (orig_d0, orig_d1)
        };
        if (cur_d0 - next_d0).abs() > 1e-3 || (cur_d1 - next_d1).abs() > 1e-3 {
            unsafe {
                std::ptr::write_volatile((cfg + 8) as *mut f32, next_d0);
                std::ptr::write_volatile((cfg + 12) as *mut f32, next_d1);
            }
        }
    }
    if let Some(cur_gs) = peek(cfg + 0x10, 4).map(|v| f32::from_bits(v as u32))
        && cur_gs.is_finite()
    {
        let &orig_gs = ORIG_PED_JUMP_GSCALE.get_or_init(|| cur_gs);
        let next_gs = if restore_exact || orig_gs > 0.05 {
            orig_gs
        } else {
            // `PED_ApplyJumpLaunchVelocity` requires `fVar9 = -g_fWorldGravity * *(cfg + 0x10) < 0.0`.
            1.0
        };
        if (cur_gs - next_gs).abs() > 1e-3 {
            unsafe { std::ptr::write_volatile((cfg + 0x10) as *mut f32, next_gs) };
        }
    }
    Some((next_h0, next_h1))
}

/// Two-layer Super Jump enforcement running at ~60 Hz while `SUPER_JUMP_LEVEL > 0`:
/// 1. Native `CTaskJump` (`0x1b5`) override: enables physics-jump flag (`+0x820 |= 0x10`),
///    clears animation velocity overwrite bit (`+0x862 &= !2` in `FUN_142fdb080`), and triggers
///    `PED_ApplyJumpLaunchVelocity` (`0x142fe3310`) directly if not yet launched (`+0x861 & 0x40`).
/// 2. Direct 60 Hz on-foot takeoff velocity boost: detects upward jump takeoff (`prev_vz < 1.2`
///    -> `cur_vz >= 1.8`, 550 ms cooldown) and applies scaled upward + forward velocity directly to
///    both `PHYS_SetEntityLinearVelocity` (`dyn52`) and `*(vec4*)(comp32 + 0x620)`.
fn boost_active_jump_task(base: usize, ped: usize) {
    let level = SUPER_JUMP_LEVEL.load(Relaxed);
    if level == 0 {
        return;
    }
    let Some(id_raw) = peek(ped + ENTITY_ID, 4) else {
        return;
    };
    let id = id_raw as u32;

    // Layer 1: Native `CTaskJump` (task type `0x1b5`) override when active.
    let mut found_jump_task = false;
    let comp46 = unsafe { game::<EntityToComponent>(base, ECS_SLOT46)(id) };
    if comp46 != 0 {
        type TaskTreeFind = unsafe extern "system" fn(usize, u64) -> usize;
        type ApplyJumpVel = unsafe extern "system" fn(usize, usize, u8);
        let find = unsafe { game::<TaskTreeFind>(base, TASK_TREE_FIND) };
        for tree_off in [0x660usize, 0x650usize] {
            let tree = peek(comp46 + tree_off, 8).unwrap_or(0) as usize;
            if tree == 0 {
                continue;
            }
            let jump_task = unsafe { find(tree, 0x1b5) };
            if jump_task != 0 {
                found_jump_task = true;
                if let Some(flags) = peek(jump_task + 0x820, 4)
                    && (flags & 0x10) == 0
                {
                    unsafe { std::ptr::write_volatile((jump_task + 0x820) as *mut u32, (flags as u32) | 0x10) };
                }
                if let Some(anim_flags) = peek(jump_task + 0x862, 1)
                    && (anim_flags & 2) != 0
                {
                    // Stop `FUN_142fdb080` from overwriting jump velocity with animation root motion.
                    unsafe { std::ptr::write_volatile((jump_task + 0x862) as *mut u8, (anim_flags as u8) & !2) };
                }
                if let Some(launch_flags) = peek(jump_task + 0x861, 1)
                    && (launch_flags & 0x40) == 0
                {
                    // SAFETY: verified `PED_APPLY_JUMP_LAUNCH_VELOCITY` (`0x142fe3310`).
                    unsafe {
                        game::<ApplyJumpVel>(base, PED_APPLY_JUMP_LAUNCH_VELOCITY)(jump_task, ped, 1);
                        std::ptr::write_volatile((jump_task + 0x861) as *mut u8, (launch_flags as u8) | 0x40);
                    }
                    tracing::info!(level, tree_off, "title cheats: native CTaskJump super-jump launch fired");
                }
            }
        }
    }

    // Layer 2: 60 Hz on-foot takeoff velocity boost (guarantees super jump even when
    // the jump animation/task runs outside the active priority slot or finishes state 0 between ticks).
    if peek(base + PLAYER_VEHICLE, 8).unwrap_or(0) != 0 {
        PREV_PED_VZ_BITS.store(0.0f32.to_bits(), Relaxed);
        return;
    }
    let dyn52 = unsafe { game::<EntityToComponent>(base, ECS_DYN_KIND52)(id) };
    if dyn52 == 0 {
        return;
    }
    #[repr(C, align(16))]
    struct Vec4([f32; 4]);
    let mut vel = Vec4([0.0; 4]);
    type GetVel = unsafe extern "system" fn(usize, *mut Vec4);
    unsafe { game::<GetVel>(base, ENTITY_GET_VELOCITY)(dyn52, &mut vel) };
    let cur_vz = vel.0[2];
    if !cur_vz.is_finite() {
        return;
    }
    let prev_vz = f32::from_bits(PREV_PED_VZ_BITS.swap(cur_vz.to_bits(), Relaxed));
    let now_ms = millis_since_start();
    let target_vz = match level {
        1 => 10.5_f32,
        2 => 16.0_f32,
        _ => 23.5_f32,
    };
    if prev_vz < 1.2
        && cur_vz >= 1.8
        && cur_vz < target_vz * 0.85
        && now_ms.saturating_sub(LAST_SJ_BOOST_MS.load(Relaxed)) >= 550
    {
        LAST_SJ_BOOST_MS.store(now_ms, Relaxed);
        vel.0[2] = target_vz;
        let horiz = (vel.0[0] * vel.0[0] + vel.0[1] * vel.0[1]).sqrt();
        if horiz > 0.5 && horiz < 14.0 {
            let scale = (1.25_f32).min(14.0 / horiz);
            vel.0[0] *= scale;
            vel.0[1] *= scale;
        }
        type SetLinVel = unsafe extern "system" fn(usize, *const Vec4);
        // SAFETY: verified `PHYS_SET_LINEAR_VELOCITY` (`0x1401e3b80`).
        unsafe { game::<SetLinVel>(base, PHYS_SET_LINEAR_VELOCITY)(dyn52, &vel) };
        let comp32 = unsafe { game::<EntityToComponent>(base, ECS_GET_COMPONENT_SLOT32)(id) };
        if comp32 != 0 && peek(comp32 + 0x620, 16).is_some() {
            // SAFETY: `comp32 + 0x620` is the ped launch velocity Vec4 written by `PED_ApplyJumpLaunchVelocity`.
            unsafe { std::ptr::write_volatile((comp32 + 0x620) as *mut [f32; 4], vel.0) };
        }
        PREV_PED_VZ_BITS.store(target_vz.to_bits(), Relaxed);
        tracing::info!(level, prev_vz, cur_vz, target_vz, found_jump_task, "title cheats: super jump velocity boost fired");
    }
}

fn set_super_jump(base: usize, ped: usize, level: u8) -> Result<String, String> {
    let level = level.min(3);
    SUPER_JUMP_LEVEL.store(level, Relaxed);
    feed::set_super_jump(level);
    sync_ticking();
    let gz = f32::from_bits(CUSTOM_GRAVITY_GZ.load(Relaxed));
    let applied = apply_ped_jump_height_scale(base, ped, gz);
    Ok(match (level, applied) {
        (0, _) => "Super jump disabled (normal jump height restored).".to_owned(),
        (l, Some((h0, h1))) => {
            let tag = match l {
                1 => "2×",
                2 => "4×",
                _ => "8×",
            };
            format!("Super jump {tag} enabled (stand {h0:.1}m, run {h1:.1}m).")
        }
        (l, None) => format!("Super jump level {l} enabled."),
    })
}

fn set_gravity(base: usize, ped: usize, gz_bits: u32) -> Result<String, String> {
    let raw = f32::from_bits(gz_bits);
    if !raw.is_finite() {
        return Err("Gravity must be a finite number.".to_owned());
    }
    let gz = raw.clamp(-50.0, 50.0);

    #[repr(C, align(16))]
    struct Vec4([f32; 4]);
    let gravity_vec = Vec4([0.0, 0.0, gz, 0.0]);

    type SetGravity = unsafe extern "system" fn(*const Vec4);
    // SAFETY: verified at load (`PHYSICS_SET_GRAVITY` = `FUN_1459b2640`); updates
    // magnitude, unit vector, phSimulator::sm_Gravity, active entities, and cloth/jump thresholds.
    unsafe { game::<SetGravity>(base, PHYSICS_SET_GRAVITY)(&gravity_vec) };

    // In Zero-G (`0.0`), `FUN_142fe3310` skips the jump launch impulse when
    // `-DAT_146dd5d7c * scale >= 0.0`. Keep `phSimulator::sm_Gravity` at true `0.0`
    // for all rigid bodies/vehicles/ragdolls while nudging the positive magnitude
    // global to `0.05` (with compensated jump height in `apply_ped_jump_height_scale`)
    // so on-foot jumps launch at full normal speed into weightless Zero-G float.
    if gz.abs() < 0.05 {
        // SAFETY: `DAT_146dd5d7c` is verified by `PHYSICS_SET_GRAVITY` (`FUN_1459b2640`).
        unsafe { std::ptr::write_volatile((base + PHYSICS_GRAVITY_MAG) as *mut f32, 0.05) };
    }

    // Also update the ped jump/climb/vault trajectory gravity globals read by
    // `FUN_1442e7440` & `FUN_141a3bd90` (`CTaskJump::ProcessPhysics` -> `FUN_142fe7a70`),
    // which otherwise stay at `-9.8 m/s²` and override on-foot jump arcs.
    let mut ped_jump_applied: Option<f32> = None;
    let ready = peek(base + PED_JUMP_GRAVITY_READY, 1).unwrap_or(0) == 1;
    let cur_g0 = peek(base + PED_JUMP_GRAVITY_0, 4).map(|v| f32::from_bits(v as u32));
    let cur_g1 = peek(base + PED_JUMP_GRAVITY_1, 4).map(|v| f32::from_bits(v as u32));
    if let (Some(g0), Some(g1)) = (cur_g0, cur_g1)
        && (ORIG_PED_JUMP_GRAVITY.get().is_some()
            || ready
            || (g0.is_finite() && g0 != 0.0 && (-50.0..=50.0).contains(&g0)))
    {
        let &(orig_g0, orig_g1) = ORIG_PED_JUMP_GRAVITY.get_or_init(|| {
            (
                if g0.is_finite() && g0 != 0.0 { g0 } else { -9.8 },
                if g1.is_finite() && g1 != 0.0 { g1 } else { -9.8 },
            )
        });
        let (next_g0, next_g1) = if (gz - (-9.8)).abs() < 0.05 {
            (orig_g0, orig_g1)
        } else if gz.abs() < 0.05 {
            // Near-zero without triggering `ABS(g) < 1e-6` guard in `FUN_1442e7310`.
            (-0.05, -0.05)
        } else {
            (gz, gz)
        };
        // SAFETY: `DAT_149aa3130` & `DAT_149aa3134` are verified by `PED_JUMP_GRAVITY_GET` (`FUN_1442e7440`).
        unsafe {
            std::ptr::write_volatile((base + PED_JUMP_GRAVITY_0) as *mut f32, next_g0);
            std::ptr::write_volatile((base + PED_JUMP_GRAVITY_1) as *mut f32, next_g1);
        }
        ped_jump_applied = Some(next_g0);
    }

    let jump_heights = apply_ped_jump_height_scale(base, ped, gz);
    let non_default = (gz - (-9.8)).abs() >= 0.05;
    CUSTOM_GRAVITY_GZ.store(gz.to_bits(), Relaxed);
    CUSTOM_GRAVITY_ACTIVE.store(non_default, Relaxed);
    sync_ticking();

    let sim_gz = peek(base + PHYSICS_SIM_GRAVITY + 8, 4).map(|v| f32::from_bits(v as u32));
    let mag = peek(base + PHYSICS_GRAVITY_MAG, 4).map(|v| f32::from_bits(v as u32));
    tracing::info!(gz, ?sim_gz, ?mag, ?ped_jump_applied, ?jump_heights, "title cheats: world + ped jump gravity applied");

    feed::set_gravity(gz);
    Ok(format!("World gravity set to {gz:+.2} m/s² (Z)."))
}

/// Decodes `CPedInventory`'s obfuscated `m_bInfiniteAmmo` boolean (`FUN_1414f2070`),
/// stored as `(val @ +0x2bc, key @ +0x2bd)` (`CPedWeaponManager + 0x44c/+0x44d`).
fn decode_obfuscated_inf_ammo(key: u8, val: u8) -> bool {
    let c = key.rotate_left(1);
    let shift = u32::from((c & 3) + 5);
    let b = (val ^ c).rotate_left(4).rotate_left(shift);
    ((!b) & 1) != 0
}

/// Encodes `on` into the exact byte format expected by `FUN_1414f2070` (using
/// `target_b = 0x00` for `true` so `test bl, 1` is zero, and `0xff` for `false`
/// matching `FUN_141aac780`).
fn encode_obfuscated_inf_ammo(key: u8, on: bool) -> u8 {
    let c = key.rotate_left(1);
    let shift = u32::from((c & 3) + 5);
    let target_b = if on { 0x00u8 } else { 0xffu8 };
    target_b.rotate_right(shift).rotate_right(4) ^ c
}

/// Sets or clears the title's native `CPedWeaponManager` infinite-clip flag
/// (`+0x44e` bit 0, read by `FUN_1412e22f0` inside `FUN_140dfa9c0`) and
/// `CPedInventory` infinite-ammo flag (`+0x44c/+0x44d`, read by `FUN_1414f2070`).
fn set_ped_infinite_ammo(base: usize, ped: usize, on: bool) -> bool {
    let Some(id) = peek(ped + ENTITY_ID, 4) else {
        return false;
    };
    // SAFETY: verified at load (`PED_WEAPON_MGR` = `FUN_1450ab0d0`).
    let mgr = unsafe { game::<EntityToComponent>(base, PED_WEAPON_MGR)(id as u32) };
    if mgr == 0 {
        return false;
    }
    let Some(clip_byte) = peek(mgr + 0x44e, 1).map(|v| v as u8) else {
        return false;
    };
    let Some(ammo_val) = peek(mgr + 0x44c, 1).map(|v| v as u8) else {
        return false;
    };
    let Some(ammo_key) = peek(mgr + 0x44d, 1).map(|v| v as u8) else {
        return false;
    };

    let want_clip = if on { clip_byte | 1 } else { clip_byte & !1 };
    if want_clip != clip_byte {
        // SAFETY: `mgr` is the live `CPedWeaponManager` returned by `FUN_1450ab0d0`;
        // bit 0 at `+0x44e` is `m_bInfiniteAmmoClip` (verified in `FUN_1412e22f0` and `FUN_141aac780`).
        unsafe { std::ptr::write_volatile((mgr + 0x44e) as *mut u8, want_clip) };
    }

    if decode_obfuscated_inf_ammo(ammo_key, ammo_val) != on {
        let encoded = encode_obfuscated_inf_ammo(ammo_key, on);
        // SAFETY: `mgr + 0x44c` is `CPedInventory + 0x2bc` (`m_bInfiniteAmmo`, verified in `FUN_1414f2070`).
        unsafe { std::ptr::write_volatile((mgr + 0x44c) as *mut u8, encoded) };
    }
    true
}

fn refill_weapon_ptr(base: usize, weapon: usize) -> bool {
    if weapon == 0 {
        return false;
    }
    let Some(flags) = peek(weapon + 0x11cb, 1) else { return false };
    if flags & 2 != 0 {
        // Magazine-fed firearm (`CWeapon` clip + reserve slot array at +0x328, stride 0x14).
        let Some(clip_size_raw) = peek(weapon + 0x11a0, 4) else { return false };
        let clip_size = clip_size_raw as u32 as i32;
        if clip_size <= 0 || clip_size > 10_000 {
            return false;
        }
        let Some(slot_count) = peek(weapon + 0x330, 2) else { return false };
        let Some(slot_idx) = peek(weapon + 0x338, 4) else { return false };
        let Some(slots_ptr) = peek(weapon + 0x328, 8) else { return false };
        let slots_ptr = slots_ptr as usize;
        if slots_ptr == 0 || (slot_idx as u32) >= (slot_count as u32) {
            return false;
        }
        let slot = slots_ptr + (slot_idx as u32 as usize) * 0x14;
        let Some(cur_clip) = peek(slot + 0x0c, 4).map(|v| v as u32 as i32) else { return false };
        let Some(cur_total) = peek(slot + 0x10, 4).map(|v| v as u32 as i32) else { return false };

        let mut changed = false;
        let min_reserve = clip_size.saturating_mul(4).max(clip_size);
        if cur_total < min_reserve {
            unsafe { std::ptr::write_volatile((slot + 0x10) as *mut i32, min_reserve) };
            changed = true;
        }
        if cur_clip < clip_size {
            type SetClip = unsafe extern "system" fn(usize, i32, u32);
            // SAFETY: verified at load (`WEAPON_SET_AMMO_IN_CLIP` = `FUN_140dfa360`);
            // clamps to clip size, syncs inventory delta, and clears empty-clip state.
            unsafe { game::<SetClip>(base, WEAPON_SET_AMMO_IN_CLIP)(weapon, clip_size, u32::MAX) };
            changed = true;
        }
        changed
    } else {
        // Non-clip weapon (throwables, rockets, single-count items at +0x31a).
        let Some(cur) = peek(weapon + 0x31a, 2).map(|v| v as u16 as i16) else { return false };
        if (0..10).contains(&cur) {
            unsafe { std::ptr::write_volatile((weapon + 0x31a) as *mut i16, 25) };
            true
        } else {
            false
        }
    }
}

fn refill_ammo_once(base: usize, ped: usize) -> bool {
    type GetEquipped = unsafe extern "system" fn(usize) -> usize;
    // SAFETY: verified at load (`PED_GET_EQUIPPED_WEAPON` = `FUN_140b19180`).
    let weapon_obj = unsafe { game::<GetEquipped>(base, PED_GET_EQUIPPED_WEAPON)(ped) };
    if weapon_obj == 0 {
        return false;
    }
    let primary = peek(weapon_obj + 0x78, 8).unwrap_or(0) as usize;
    let mut filled = refill_weapon_ptr(base, primary);

    if let Some(ped_id) = peek(ped + ENTITY_ID, 4) {
        type GetVehWeapon = unsafe extern "system" fn(u32, usize, *mut usize, *mut usize) -> u8;
        let mut winfo: usize = 0;
        let mut veh_weapon: usize = 0;
        // SAFETY: verified at load (`VEH_GET_WEAPON` = `FUN_140b19100`).
        let has_veh = unsafe { game::<GetVehWeapon>(base, VEH_GET_WEAPON)(ped_id as u32, weapon_obj, &mut winfo, &mut veh_weapon) };
        if has_veh != 0 && veh_weapon != 0 && veh_weapon != primary {
            filled |= refill_weapon_ptr(base, veh_weapon);
        }
    }
    filled
}

fn refill_stamina_once(base: usize, ped: usize) -> Option<(f32, f32)> {
    let id = peek(ped + ENTITY_ID, 4)? as u32;
    // SAFETY: verified at load (`ECS_SLOT46` = `ECS_GetComponentSlot46`).
    let comp46 = unsafe { game::<EntityToComponent>(base, ECS_SLOT46)(id) };
    if comp46 == 0 {
        return None;
    }
    let task_tree = peek(comp46 + 0x650, 8)? as usize;
    if task_tree == 0 {
        return None;
    }
    type TaskTreeFind = unsafe extern "system" fn(usize, u64) -> usize;
    // SAFETY: verified at load (`TASK_TREE_FIND` = `FUN_144f3ea40`; task type `0x84` = ped motion task).
    let motion_task = unsafe { game::<TaskTreeFind>(base, TASK_TREE_FIND)(task_tree, 0x84) };
    if motion_task == 0 {
        return None;
    }
    let cur = f32::from_bits(peek(motion_task + 0x378, 4)? as u32);
    if !cur.is_finite() {
        return None;
    }
    let mut peak = f32::from_bits(STAMINA_PEAK.load(Relaxed));
    if cur > 0.0 && cur <= 10_000.0 && cur > peak {
        STAMINA_PEAK.store(cur.to_bits(), Relaxed);
        peak = cur;
    }
    // Adapt seamlessly whether the build scales stamina in 0..1 or 0..100.
    let target = if peak > 1.5 {
        peak.max(100.0)
    } else if peak > 0.0 {
        peak.max(1.0)
    } else {
        100.0
    };
    if cur < target {
        unsafe { std::ptr::write_volatile((motion_task + 0x378) as *mut f32, target) };
    }
    Some((cur, target))
}

fn set_entity_frozen(target: usize, frozen: bool) {
    if let Some(flags) = peek(target + ENTITY_FROZEN_BYTE, 1) {
        let cur = flags as u8;
        let next = if frozen { cur | 1 } else { cur & !1 };
        if next != cur {
            unsafe { std::ptr::write_volatile((target + ENTITY_FROZEN_BYTE) as *mut u8, next) };
        }
    }
}

/// Teleports a ped or vehicle cleanly via the engine's native world-position
/// setters (`ENTITY_SetWorldPosition` / `VEH_SetVehicleWorldPosition`), which
/// pack 32 m sector coordinates, update physics & attachments, and reset
/// vehicle suspension/wheels cleanly.
fn warp_entity_clean(base: usize, target: usize, in_vehicle: bool, wx: f32, wy: f32, wz: f32) {
    #[repr(C, align(16))]
    struct Vec4([f32; 4]);
    let pos = Vec4([wx, wy, wz, 0.0]);
    type SetWorldPos = unsafe extern "system" fn(usize, *const Vec4, u8, u8, u8);
    let func = if in_vehicle { VEH_SET_WORLD_POS } else { ENTITY_SET_WORLD_POS };
    // SAFETY: verified `ENTITY_SET_WORLD_POS` (`0x1452ae150`) & `VEH_SET_WORLD_POS` (`0x141a57430`).
    unsafe { game::<SetWorldPos>(base, func)(target, &pos, 1, 1, 1) };
}

/// Safe Z clearance above the detected ground surface.
fn teleport_clearance(in_vehicle: bool) -> f32 {
    if in_vehicle { 1.2 } else { 1.5 }
}

/// Returns `true` when `GET_GROUND_Z` reported a valid loaded surface height.
/// Unloaded chunks often return `-200.0` or `0.0`; `allow_zero` is only enabled
/// after waiting briefly for collision to stream in (for genuine sea-level ground).
fn valid_ground_z(gz: f32, allow_zero: bool) -> bool {
    gz.is_finite() && gz > -190.0 && (allow_zero || gz.abs() > 0.05)
}

fn teleport_to_waypoint(base: usize, ped: usize) -> Result<String, String> {
    type GpsGet = unsafe extern "system" fn() -> usize;
    type GpsActive = unsafe extern "system" fn(usize) -> u8;
    // SAFETY: verified at load (`GPS_WAYPOINT_GET` / `GPS_WAYPOINT_ACTIVE`).
    let gps = unsafe { game::<GpsGet>(base, GPS_WAYPOINT_GET)() };
    if gps == 0 || unsafe { game::<GpsActive>(base, GPS_WAYPOINT_ACTIVE)(gps) } == 0 {
        return Err("No map waypoint is set. Place a waypoint on the map first.".to_owned());
    }
    let wx = peek(gps + 0x14, 4).map(|v| f32::from_bits(v as u32)).ok_or("Waypoint X coordinate unreadable.")?;
    let wy = peek(gps + 0x18, 4).map(|v| f32::from_bits(v as u32)).ok_or("Waypoint Y coordinate unreadable.")?;
    if !wx.is_finite() || !wy.is_finite() {
        return Err("Waypoint coordinates are not finite.".to_owned());
    }

    let vehicle = peek(base + PLAYER_VEHICLE, 8).unwrap_or(0) as usize;
    let (target, in_vehicle) = if vehicle != 0 { (vehicle, true) } else { (ped, false) };

    type GroundZ = unsafe extern "system" fn(f32, f32) -> f32;
    let gz = unsafe { game::<GroundZ>(base, GET_GROUND_Z)(wx, wy) };
    if valid_ground_z(gz, false) {
        if let Ok(mut pending) = PENDING_TELEPORT.lock() {
            *pending = None;
        }
        TELEPORT_PENDING.store(false, Relaxed);
        sync_ticking();
        let target_z = gz + teleport_clearance(in_vehicle);
        warp_entity_clean(base, target, in_vehicle, wx, wy, target_z);
        set_entity_frozen(target, false);
        return Ok(format!(
            "Teleported {} to waypoint ({wx:.0}, {wy:.0}, z={target_z:.1}).",
            if in_vehicle { "vehicle" } else { "player" }
        ));
    }

    // Distant area collision is not streamed in yet: hover frozen at z=60 m so
    // the world streams around (wx, wy) without dropping the player to their
    // death, then let `tick_pending_teleport` snap cleanly onto the ground.
    const INITIAL_HOVER_Z: f32 = 60.0;
    warp_entity_clean(base, target, in_vehicle, wx, wy, INITIAL_HOVER_Z);
    set_entity_frozen(target, true);
    let now_ms = millis_since_start();
    if let Ok(mut pending) = PENDING_TELEPORT.lock() {
        *pending = Some(PendingTeleport {
            wx,
            wy,
            in_vehicle,
            started_ms: now_ms,
            last_probe_ms: now_ms,
            probe_step: 0,
        });
    }
    TELEPORT_PENDING.store(true, Relaxed);
    sync_ticking();
    Ok(format!(
        "Teleporting {} to ({wx:.0}, {wy:.0}): waiting for ground collision...",
        if in_vehicle { "vehicle" } else { "player" }
    ))
}

fn tick_pending_teleport(base: usize, ped: usize, now_ms: u64) {
    const PROBE_INTERVAL_MS: u64 = 100;
    const ALLOW_ZERO_AFTER_MS: u64 = 900;
    const TIMEOUT_MS: u64 = 4000;
    const HOVER_HEIGHTS: [f32; 4] = [60.0, 25.0, 120.0, 15.0];

    let Some(mut state) = PENDING_TELEPORT.lock().ok().and_then(|mut g| g.take()) else {
        TELEPORT_PENDING.store(false, Relaxed);
        sync_ticking();
        return;
    };

    let vehicle = peek(base + PLAYER_VEHICLE, 8).unwrap_or(0) as usize;
    let (target, in_vehicle) = if state.in_vehicle && vehicle != 0 { (vehicle, true) } else { (ped, false) };
    set_entity_frozen(target, true);

    let elapsed = now_ms.saturating_sub(state.started_ms);
    if now_ms.saturating_sub(state.last_probe_ms) < PROBE_INTERVAL_MS && elapsed < TIMEOUT_MS {
        if let Ok(mut g) = PENDING_TELEPORT.lock() {
            *g = Some(state);
        }
        return;
    }
    state.last_probe_ms = now_ms;

    type GroundZ = unsafe extern "system" fn(f32, f32) -> f32;
    let gz = unsafe { game::<GroundZ>(base, GET_GROUND_Z)(state.wx, state.wy) };
    if valid_ground_z(gz, elapsed >= ALLOW_ZERO_AFTER_MS) {
        let target_z = gz + teleport_clearance(in_vehicle);
        warp_entity_clean(base, target, in_vehicle, state.wx, state.wy, target_z);
        set_entity_frozen(target, false);
        TELEPORT_PENDING.store(false, Relaxed);
        sync_ticking();
        feed::cheat_outcome(
            Cheat::TeleportWaypoint,
            Outcome::Applied,
            format!(
                "Landed {} at waypoint ({:.0}, {:.0}, z={target_z:.1}).",
                if in_vehicle { "vehicle" } else { "player" },
                state.wx,
                state.wy
            ),
        );
        return;
    }

    if elapsed >= TIMEOUT_MS {
        // Fallback for deep water / areas with no ground collision: release
        // safely near sea level instead of dropping from 80 m.
        let fallback_z = 3.0;
        warp_entity_clean(base, target, in_vehicle, state.wx, state.wy, fallback_z);
        set_entity_frozen(target, false);
        TELEPORT_PENDING.store(false, Relaxed);
        sync_ticking();
        feed::cheat_outcome(
            Cheat::TeleportWaypoint,
            Outcome::Applied,
            format!(
                "Teleported {} to ({:.0}, {:.0}, z={fallback_z:.1}, no ground found).",
                if in_vehicle { "vehicle" } else { "player" },
                state.wx,
                state.wy
            ),
        );
        return;
    }

    // Cycle hover altitude every ~500 ms so collision streams cleanly for both
    // low terrain and elevated highways/rooftops.
    state.probe_step += 1;
    if state.probe_step.is_multiple_of(5) {
        let hover_z = HOVER_HEIGHTS[(state.probe_step / 5) % HOVER_HEIGHTS.len()];
        warp_entity_clean(base, target, in_vehicle, state.wx, state.wy, hover_z);
        set_entity_frozen(target, true);
    }
    if let Ok(mut g) = PENDING_TELEPORT.lock() {
        *g = Some(state);
    }
}

// ---------------------------------------------------------------------------
// Instant Full-Map Fog-of-War Reveal
// ---------------------------------------------------------------------------

fn reveal_map(base: usize, on: bool) -> Result<String, String> {
    if peek(base + FOG_REVEAL_SRC, 1).is_none() || peek(base + FOG_REVEAL_DRAW, 1).is_none() {
        return Err("Map fog-of-war flags are not readable.".to_owned());
    }
    let val = u8::from(on);
    // SAFETY: verified `FOG_DRAW_CHECK` (`0x10dd0f8`) and `FOG_SYNC_CHECK` (`0x0963960`);
    // `DAT_147457cb1` is synced each frame to `DAT_147457cd0` to gate pause-map & minimap fog.
    unsafe {
        std::ptr::write_volatile((base + FOG_REVEAL_SRC) as *mut u8, val);
        std::ptr::write_volatile((base + FOG_REVEAL_DRAW) as *mut u8, val);
    }
    feed::set_reveal_map(on);
    Ok(if on {
        "Full map revealed (pause map & minimap fog disabled).".to_owned()
    } else {
        "Map fog-of-war restored.".to_owned()
    })
}

// ---------------------------------------------------------------------------
// Live Camera FOV Override & Free-Cam Hook (`victory_loader::camera_hook`)
// ---------------------------------------------------------------------------

struct FreeCamState {
    active: bool,
    pos: [f32; 3],
    yaw: f32,
    pitch: f32,
    last_frame: Option<Instant>,
    /// Screen-space recenter anchor while Free-Cam owns mouse aim (menu closed).
    mouse_anchor: Option<(i32, i32)>,
    /// Tracks whether we posted `WM_SETCURSOR` to hide the cursor on Free-Cam entry.
    cursor_hidden: bool,
}

static FREECAM_STATE: Mutex<FreeCamState> = Mutex::new(FreeCamState {
    active: false,
    pos: [0.0; 3],
    yaw: 0.0,
    pitch: 0.0,
    last_frame: None,
    mouse_anchor: None,
    cursor_hidden: false,
});

/// 16-byte aligned Vec4 required by AVX `vmovaps` loads in `FOCUS_SET_POS_AND_VEL` / `FOCUS_SET_POP_OVERRIDE`.
#[repr(C, align(16))]
struct AlignedVec4([f32; 4]);

/// Tracks whether Free-Cam set `ENTITY_FROZEN_BYTE` bit 0 on the player ped so we
/// cleanly unfreeze when Free-Cam turns off.
static FREECAM_FROZE_PLAYER: AtomicBool = AtomicBool::new(false);
/// Tracks whether Free-Cam overrode `CFocusEntityMgr` so we cleanly restore default player streaming focus on exit.
static FREECAM_SET_FOCUS: AtomicBool = AtomicBool::new(false);

fn set_freecam_streaming_focus(base: usize, pos: [f32; 3], vel: [f32; 3]) {
    if base == 0 || !pos.iter().all(|v| v.is_finite()) {
        return;
    }
    let pos4 = AlignedVec4([pos[0], pos[1], pos[2], 0.0]);
    let vel4 = AlignedVec4([
        vel[0].clamp(-250.0, 250.0),
        vel[1].clamp(-250.0, 250.0),
        vel[2].clamp(-250.0, 250.0),
        0.0,
    ]);
    type SetFocusPosVel = unsafe extern "system" fn(*const AlignedVec4, *const AlignedVec4);
    type SetPopOverride = unsafe extern "system" fn(*const AlignedVec4, *const AlignedVec4, i32);
    // SAFETY: byte-verified `FUN_14275ff60` & `FUN_14275ff90` with 16-byte aligned `AlignedVec4` args.
    unsafe {
        game::<SetFocusPosVel>(base, FOCUS_SET_POS_AND_VEL)(&pos4, &vel4);
        game::<SetPopOverride>(base, FOCUS_SET_POP_OVERRIDE)(&pos4, &vel4, FREECAM_FOCUS_PRIORITY);
    }
    FREECAM_SET_FOCUS.store(true, Relaxed);
}

fn clear_freecam_streaming_focus(base: usize) {
    if !FREECAM_SET_FOCUS.swap(false, Relaxed) || base == 0 {
        return;
    }
    type ClearDefault = unsafe extern "system" fn();
    type ClearPopOverride = unsafe extern "system" fn(i32);
    // SAFETY: byte-verified `FUN_145885500` & `FUN_14275ffc0`.
    unsafe {
        game::<ClearDefault>(base, FOCUS_CLEAR_DEFAULT)();
        game::<ClearPopOverride>(base, FOCUS_CLEAR_POP_OVERRIDE)(FREECAM_FOCUS_PRIORITY);
    }
}

/// Synchronizes global `g_mActiveCameraTransform` (`0x14a02cf40`) and its per-frame
/// displacement/velocity vectors with the active Free-Cam transform.
///
/// `CAM_SyncActiveCameraViewport` (`caseD_16`) copies `g_mActiveCameraTransform` into a
/// stack `camFrame` before calling `CAM_UpdateCameraViewportState` (`camera_point`), while
/// PreRender (`DAT_1498f6a00`) systems such as `FUN_1410a4a10` (ocean submersion check ->
/// `DAT_1476af25e`) read `g_mActiveCameraTransform + 0x30` directly. Keeping the global
/// matrix in sync prevents underwater fog (`PS_WaterClipOcean`) and the ocean underside
/// from being skipped while `CS_WaterTransmittanceOpticalDepthProcessing` still culls
/// distant seabed tiles (which otherwise leaves exposed black 16x16 tiles).
fn sync_freecam_active_camera(base: usize, basis: [[f32; 4]; 4], delta: [f32; 3], vel: [f32; 3], fov_override: f32) {
    if base == 0 {
        return;
    }
    let mat_addr = base + ACTIVE_CAMERA_TRANSFORM;
    if peek(mat_addr, 8).is_some() && peek(mat_addr + 0x38, 8).is_some() {
        // SAFETY: `g_mActiveCameraTransform[0x00..0x40]` is the verified 16-byte aligned 4x4
        // `Right/Forward/Up/SectorPos` camera matrix in the mapped title image.
        unsafe {
            let dst = mat_addr as *mut [f32; 4];
            std::ptr::write_volatile(dst.add(0), basis[0]);
            std::ptr::write_volatile(dst.add(1), basis[1]);
            std::ptr::write_volatile(dst.add(2), basis[2]);
            std::ptr::write_volatile(dst.add(3), basis[3]);
        }
        if fov_override > 0.0 && peek(mat_addr + 0x50, 4).is_some() {
            // SAFETY: `g_mActiveCameraTransform + 0x50` is the verified vertical FOV float.
            unsafe { std::ptr::write_volatile((mat_addr + 0x50) as *mut f32, fov_override) };
        }
    }
    let delta4 = [
        if delta[0].is_finite() { delta[0] } else { 0.0 },
        if delta[1].is_finite() { delta[1] } else { 0.0 },
        if delta[2].is_finite() { delta[2] } else { 0.0 },
        0.0,
    ];
    let vel4 = [
        if vel[0].is_finite() { vel[0].clamp(-250.0, 250.0) } else { 0.0 },
        if vel[1].is_finite() { vel[1].clamp(-250.0, 250.0) } else { 0.0 },
        if vel[2].is_finite() { vel[2].clamp(-250.0, 250.0) } else { 0.0 },
        0.0,
    ];
    let delta_addr = base + ACTIVE_CAMERA_VEL_DELTA;
    if peek(delta_addr, 8).is_some() && peek(delta_addr + 8, 8).is_some() {
        // SAFETY: `_DAT_1498c1460` is the verified 16-byte camera displacement Vec4.
        unsafe { std::ptr::write_volatile(delta_addr as *mut [f32; 4], delta4) };
    }
    let vel_addr = base + ACTIVE_CAMERA_VELOCITY;
    if peek(vel_addr, 8).is_some() && peek(vel_addr + 8, 8).is_some() {
        // SAFETY: `_DAT_149e58200` is the verified 16-byte camera velocity Vec4.
        unsafe { std::ptr::write_volatile(vel_addr as *mut [f32; 4], vel4) };
    }
}

/// Zeroes the 1-frame `(player_pos - last_freecam_pos)` displacement/velocity spike
/// computed by `FUN_140f51cb0` on the frame Free-Cam hands control back to the game.
fn clear_freecam_active_camera_velocity(base: usize) {
    if base == 0 {
        return;
    }
    let delta_addr = base + ACTIVE_CAMERA_VEL_DELTA;
    if peek(delta_addr, 8).is_some() && peek(delta_addr + 8, 8).is_some() {
        // SAFETY: `_DAT_1498c1460` is the verified 16-byte camera displacement Vec4.
        unsafe { std::ptr::write_volatile(delta_addr as *mut [f32; 4], [0.0; 4]) };
    }
    let vel_addr = base + ACTIVE_CAMERA_VELOCITY;
    if peek(vel_addr, 8).is_some() && peek(vel_addr + 8, 8).is_some() {
        // SAFETY: `_DAT_149e58200` is the verified 16-byte camera velocity Vec4.
        unsafe { std::ptr::write_volatile(vel_addr as *mut [f32; 4], [0.0; 4]) };
    }
}

fn unfreeze_player_if_needed(base: usize) {
    if !FREECAM_FROZE_PLAYER.swap(false, Relaxed) {
        return;
    }
    let ped = peek(base + PLAYER_PED, 8).unwrap_or(0) as usize;
    if ped != 0
        && let Some(flags) = peek(ped + ENTITY_FROZEN_BYTE, 1)
    {
        unsafe { std::ptr::write_volatile((ped + ENTITY_FROZEN_BYTE) as *mut u8, (flags as u8) & !1) };
    }
}

fn toggle_freecam(base: usize, on: bool) -> Result<String, String> {
    if !feed::camera_hooked() {
        return Err("Camera hook is not installed on this build.".to_owned());
    }
    feed::set_freecam_enabled(on);
    if on {
        if feed::freecam_freeze_player() {
            let ped = peek(base + PLAYER_PED, 8).unwrap_or(0) as usize;
            if ped != 0
                && let Some(flags) = peek(ped + ENTITY_FROZEN_BYTE, 1)
                && flags & 1 == 0
            {
                unsafe { std::ptr::write_volatile((ped + ENTITY_FROZEN_BYTE) as *mut u8, (flags as u8) | 1) };
                FREECAM_FROZE_PLAYER.store(true, Relaxed);
            }
        }
        Ok("Free-Cam enabled with live LOD streaming (Mouse aim, WASD move, E/Space up, Q/Ctrl down, Shift fast, Alt slow).".to_owned())
    } else {
        unfreeze_player_if_needed(base);
        clear_freecam_streaming_focus(base);
        Ok("Free-Cam disabled; camera and streaming focus returned to game.".to_owned())
    }
}

fn teleport_to_freecam(base: usize, ped: usize) -> Result<String, String> {
    if !feed::freecam_enabled() {
        return Err("Enable Free-Cam first to teleport to the camera position.".to_owned());
    }
    let [wx, wy, wz] = feed::freecam_pos();
    if !wx.is_finite() || !wy.is_finite() || !wz.is_finite() {
        return Err("Free-Cam position is not ready yet.".to_owned());
    }
    let vehicle = peek(base + PLAYER_VEHICLE, 8).unwrap_or(0) as usize;
    let (target, in_vehicle) = if vehicle != 0 { (vehicle, true) } else { (ped, false) };
    warp_entity_clean(base, target, in_vehicle, wx, wy, wz);
    Ok(format!(
        "Teleported {} to Free-Cam ({wx:.0}, {wy:.0}, z={wz:.1}).",
        if in_vehicle { "vehicle" } else { "player" }
    ))
}

#[inline]
fn key_down(vk: i32) -> bool {
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::GetAsyncKeyState;
    // SAFETY: Win32 query; high bit indicates key is currently held.
    (unsafe { GetAsyncKeyState(vk) } as u16 & 0x8000) != 0
}

/// Returns the foreground window if it belongs to this process.
fn freecam_foreground_window() -> Option<windows_sys::Win32::Foundation::HWND> {
    use windows_sys::Win32::System::Threading::GetCurrentProcessId;
    use windows_sys::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowThreadProcessId};
    let mut pid = 0u32;
    // SAFETY: Win32 window queries; null hwnd produces pid 0.
    unsafe {
        let hwnd = GetForegroundWindow();
        if hwnd.is_null() {
            return None;
        }
        GetWindowThreadProcessId(hwnd, &mut pid);
        (pid == GetCurrentProcessId()).then_some(hwnd)
    }
}

/// Center of `hwnd`'s client area in screen coordinates.
fn freecam_client_center(hwnd: windows_sys::Win32::Foundation::HWND) -> Option<(i32, i32)> {
    use windows_sys::Win32::UI::WindowsAndMessaging::{GetWindowInfo, WINDOWINFO};
    let mut info = WINDOWINFO {
        cbSize: std::mem::size_of::<WINDOWINFO>() as u32,
        ..Default::default()
    };
    // SAFETY: valid initialized WINDOWINFO with cbSize set.
    if unsafe { GetWindowInfo(hwnd, &mut info) } == 0 {
        return None;
    }
    let rc = info.rcClient;
    if rc.right - rc.left < 64 || rc.bottom - rc.top < 64 {
        return None;
    }
    Some((rc.left + (rc.right - rc.left) / 2, rc.top + (rc.bottom - rc.top) / 2))
}

/// Recenters the cursor at `(cx, cy)` and reads back its settled screen
/// coordinates so fractional DPI scaling never introduces drift.
fn freecam_recenter_cursor(cx: i32, cy: i32) -> Option<(i32, i32)> {
    use windows_sys::Win32::Foundation::POINT;
    use windows_sys::Win32::UI::WindowsAndMessaging::{GetCursorPos, SetCursorPos};
    // SAFETY: recenters cursor inside our own foreground window.
    if unsafe { SetCursorPos(cx, cy) } == 0 {
        return None;
    }
    let mut settled = POINT::default();
    if unsafe { GetCursorPos(&mut settled) } == 0 {
        return None;
    }
    Some((settled.x, settled.y))
}

/// Prompts the window's UI thread to re-evaluate `WM_SETCURSOR` right away so
/// the cursor hides/reappears immediately when entering or leaving Free-Cam aim.
fn freecam_refresh_cursor(hwnd: windows_sys::Win32::Foundation::HWND) {
    use windows_sys::Win32::UI::WindowsAndMessaging::{HTCLIENT, PostMessageW, WM_MOUSEMOVE, WM_SETCURSOR};
    let lparam = (HTCLIENT as isize) | ((WM_MOUSEMOVE as isize) << 16);
    // SAFETY: asynchronous post to our own process's window.
    unsafe {
        let _ = PostMessageW(hwnd, WM_SETCURSOR, hwnd as usize, lparam);
    }
}

/// Per-frame hook called right before `FUN_144a247e0(cam_frame, cam_mgr, viewport)`.
/// Applies live vertical FOV override and Free-Cam transform cleanly with near-zero
/// overhead when both features are off.
pub(crate) fn camera_point(cam_frame: *mut u8, _cam_mgr: usize, viewport: usize) {
    if cam_frame.is_null() {
        return;
    }
    let _ = std::panic::catch_unwind(|| {
        let base_ptr = cam_frame as usize;
        // Record native FOV from `cam_frame + 0x50` before any override.
        let mut observed_fov = 0.0_f32;
        if let Some(raw_fov) = peek(base_ptr + 0x50, 4) {
            let native_fov = f32::from_bits(raw_fov as u32);
            if native_fov.is_finite() && (5.0..=160.0).contains(&native_fov) {
                observed_fov = native_fov;
                feed::set_camera_native_fov(native_fov);
            }
        }
        static FIRST_HIT: AtomicBool = AtomicBool::new(false);
        if !FIRST_HIT.swap(true, Relaxed) {
            feed::set_camera_hooked(true);
            tracing::info!(native_fov = observed_fov, viewport = format_args!("{viewport:#x}"), "title camera: first camera frame hook hit");
        }

        // 1. Live FOV override (`0.0` = Auto/Native).
        let fov_override = feed::camera_fov_override();
        if fov_override > 0.0 {
            // SAFETY: `cam_frame + 0x50` is the verified vertical FOV float in `camFrame`.
            unsafe { std::ptr::write_volatile((base_ptr + 0x50) as *mut f32, fov_override) };
        }

        // 2. Live Free-Cam transform override.
        if !feed::freecam_enabled() {
            let mut exited_freecam = false;
            if let Ok(mut st) = FREECAM_STATE.try_lock()
                && st.active
            {
                st.active = false;
                exited_freecam = true;
                st.last_frame = None;
                st.mouse_anchor = None;
                if st.cursor_hidden {
                    st.cursor_hidden = false;
                    if let Some(hwnd) = freecam_foreground_window() {
                        freecam_refresh_cursor(hwnd);
                    }
                }
                // Clear prev-frame motion-blur/slerp valid bit (bit 3 at `viewport + 0x8a0`)
                // on exit so the camera returns cleanly without a 1-frame smear.
                if viewport != 0
                    && let Some(flags) = peek(viewport + 0x8a0, 1)
                {
                    unsafe { std::ptr::write_volatile((viewport + 0x8a0) as *mut u8, (flags as u8) & !0x08) };
                }
            }
            let game_base = BASE.load(Relaxed);
            if game_base != 0 {
                if exited_freecam {
                    clear_freecam_active_camera_velocity(game_base);
                }
                clear_freecam_streaming_focus(game_base);
            }
            return;
        }

        let Ok(mut st) = FREECAM_STATE.try_lock() else { return };
        if !st.active {
            // Seed Free-Cam position & orientation from the live game `camFrame`.
            let loc_x = peek(base_ptr + 0x30, 4).map_or(0.0, |v| f32::from_bits(v as u32));
            let loc_y = peek(base_ptr + 0x34, 4).map_or(0.0, |v| f32::from_bits(v as u32));
            let z = peek(base_ptr + 0x38, 4).map_or(20.0, |v| f32::from_bits(v as u32));
            let w_bits = peek(base_ptr + 0x3c, 4).unwrap_or(0) as u32;
            let sec_x = w_bits as i16;
            let sec_y = (w_bits >> 16) as i16;
            st.pos = [loc_x + f32::from(sec_x) * 32.0, loc_y + f32::from(sec_y) * 32.0, z];

            let fx = peek(base_ptr + 0x10, 4).map_or(0.0, |v| f32::from_bits(v as u32));
            let fy = peek(base_ptr + 0x14, 4).map_or(1.0, |v| f32::from_bits(v as u32));
            let fz = peek(base_ptr + 0x18, 4).map_or(0.0, |v| f32::from_bits(v as u32));
            st.yaw = fx.atan2(fy);
            st.pitch = fz.clamp(-0.995, 0.995).asin();
            st.active = true;
            st.last_frame = Some(Instant::now());
            st.mouse_anchor = None;
            if viewport != 0
                && let Some(flags) = peek(viewport + 0x8a0, 1)
            {
                unsafe { std::ptr::write_volatile((viewport + 0x8a0) as *mut u8, (flags as u8) & !0x08) };
            }
        }

        let now = Instant::now();
        let dt = st
            .last_frame
            .replace(now)
            .map_or(1.0 / 60.0, |prev| prev.elapsed().as_secs_f32().clamp(0.0005, 0.1));

        let menu_open = feed::menu_open();
        let fg_hwnd = freecam_foreground_window();

        // Mouse aim:
        // - When the overlay menu is closed and game window is focused: lock &
        //   recenter the cursor automatically for direct 1:1 mouse aim.
        // - Whenever the overlay menu is open (even with Move: ON), release the
        //   cursor completely and disable Free-Cam mouse aim so UI toggles
        //   (including disabling Free-Cam) remain freely clickable.
        const VK_SHIFT: i32 = 0x10;
        const VK_CONTROL: i32 = 0x11;
        const VK_MENU: i32 = 0x12; // Alt
        const VK_SPACE: i32 = 0x20;
        const VK_LEFT: i32 = 0x25;
        const VK_UP: i32 = 0x26;
        const VK_RIGHT: i32 = 0x27;
        const VK_DOWN: i32 = 0x28;

        let slow_look = key_down(VK_MENU);
        let mouse_sens = 0.0028_f32 * if slow_look { 0.35 } else { 1.0 };

        if !menu_open
            && let Some(hwnd) = fg_hwnd
            && let Some((cx, cy)) = freecam_client_center(hwnd)
        {
            if !st.cursor_hidden {
                st.cursor_hidden = true;
                freecam_refresh_cursor(hwnd);
            }
            let mut pos = windows_sys::Win32::Foundation::POINT::default();
            // SAFETY: valid pointer to initialized POINT.
            if unsafe { windows_sys::Win32::UI::WindowsAndMessaging::GetCursorPos(&mut pos) } != 0 {
                if let Some((ax, ay)) = st.mouse_anchor {
                    let dx = pos.x - ax;
                    let dy = pos.y - ay;
                    if dx != 0 || dy != 0 {
                        st.yaw += (dx as f32) * mouse_sens;
                        st.pitch -= (dy as f32) * mouse_sens;
                        st.mouse_anchor = freecam_recenter_cursor(cx, cy);
                    }
                } else {
                    st.mouse_anchor = freecam_recenter_cursor(cx, cy);
                }
            }
        } else {
            st.mouse_anchor = None;
            if st.cursor_hidden {
                st.cursor_hidden = false;
                if let Some(hwnd) = fg_hwnd {
                    freecam_refresh_cursor(hwnd);
                }
            }
        }

        let prev_pos = st.pos;

        // Process flight keys when the F1 drawer is closed or Move passthrough is ON,
        // so menu navigation and search boxes never fight with Free-Cam movement.
        if (!menu_open || feed::menu_passthrough()) && fg_hwnd.is_some() {
            let rot_speed = 1.65_f32 * if slow_look { 0.35 } else { 1.0 };
            if key_down(VK_LEFT) || key_down(0x4A) {
                st.yaw -= rot_speed * dt;
            }
            if key_down(VK_RIGHT) || key_down(0x4C) {
                st.yaw += rot_speed * dt;
            }
            if key_down(VK_UP) || key_down(0x49) {
                st.pitch += rot_speed * dt;
            }
            if key_down(VK_DOWN) || key_down(0x4B) {
                st.pitch -= rot_speed * dt;
            }
            st.pitch = st.pitch.clamp(-1.48, 1.48);

            let (sy, cy) = st.yaw.sin_cos();
            let (sp, cp) = st.pitch.sin_cos();
            let fwd = [cp * sy, cp * cy, sp];
            let right = [cy, -sy, 0.0];

            let mut speed = feed::freecam_speed();
            if key_down(VK_SHIFT) {
                speed *= 4.0;
            } else if slow_look {
                speed *= 0.2;
            }
            let step = speed * dt;

            if key_down(0x57) {
                // W
                st.pos[0] += fwd[0] * step;
                st.pos[1] += fwd[1] * step;
                st.pos[2] += fwd[2] * step;
            }
            if key_down(0x53) {
                // S
                st.pos[0] -= fwd[0] * step;
                st.pos[1] -= fwd[1] * step;
                st.pos[2] -= fwd[2] * step;
            }
            if key_down(0x44) {
                // D
                st.pos[0] += right[0] * step;
                st.pos[1] += right[1] * step;
            }
            if key_down(0x41) {
                // A
                st.pos[0] -= right[0] * step;
                st.pos[1] -= right[1] * step;
            }
            if key_down(0x45) || key_down(VK_SPACE) {
                // E / Space
                st.pos[2] += step;
            }
            if key_down(0x51) || key_down(VK_CONTROL) {
                // Q / Ctrl
                st.pos[2] -= step;
            }
        }

        let (sy, cy) = st.yaw.sin_cos();
        let (sp, cp) = st.pitch.sin_cos();
        let right = [cy, -sy, 0.0, 0.0];
        let fwd = [cp * sy, cp * cy, sp, 0.0];
        let up = [-sp * sy, -sp * cy, cp, 0.0];

        let [wx, wy, wz] = st.pos;
        let sec_x = (wx / 32.0).trunc().clamp(i16::MIN as f32, i16::MAX as f32) as i16;
        let sec_y = (wy / 32.0).trunc().clamp(i16::MIN as f32, i16::MAX as f32) as i16;
        let loc_x = wx - f32::from(sec_x) * 32.0;
        let loc_y = wy - f32::from(sec_y) * 32.0;
        let w_bits = u32::from(sec_x as u16) | (u32::from(sec_y as u16) << 16);
        let pos = [loc_x, loc_y, wz, f32::from_bits(w_bits)];

        // SAFETY: `cam_frame[0x00..0x40]` is the verified 4x4 camera basis & sector position.
        unsafe {
            let dst = cam_frame as *mut [f32; 4];
            std::ptr::write_volatile(dst.add(0), right);
            std::ptr::write_volatile(dst.add(1), fwd);
            std::ptr::write_volatile(dst.add(2), up);
            std::ptr::write_volatile(dst.add(3), pos);
        }
        let delta = [st.pos[0] - prev_pos[0], st.pos[1] - prev_pos[1], st.pos[2] - prev_pos[2]];
        let vel = [delta[0] / dt, delta[1] / dt, delta[2] / dt];
        let game_base = BASE.load(Relaxed);
        if game_base != 0 {
            sync_freecam_active_camera(game_base, [right, fwd, up, pos], delta, vel, fov_override);
            set_freecam_streaming_focus(game_base, st.pos, vel);
        }
        feed::set_freecam_pos(st.pos);
    });
}

// ---------------------------------------------------------------------------
// Live Tunable Manager (`DAT_14875b708` + RAGE `parStructure` Reflection)
// ---------------------------------------------------------------------------

/// Remembers each discovered `(obj_ptr, offset)` original value so Reset Field
/// and Reset Group always restore the exact initial value from the game's data.
static TUNABLE_ORIGINALS: OnceLock<Mutex<HashMap<(usize, u32), TunableValue>>> = OnceLock::new();

fn tunable_originals() -> &'static Mutex<HashMap<(usize, u32), TunableValue>> {
    TUNABLE_ORIGINALS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn tunable_value_size(val: &TunableValue) -> u32 {
    match val {
        TunableValue::Bool(_) | TunableValue::I8(_) | TunableValue::U8(_) => 1,
        TunableValue::I16(_) | TunableValue::U16(_) => 2,
        TunableValue::I32(_) | TunableValue::U32(_) | TunableValue::F32(_) => 4,
        TunableValue::I64(_) | TunableValue::U64(_) | TunableValue::F64(_) | TunableValue::Vec2(_) => 8,
        TunableValue::Vec3(_) => 12,
        TunableValue::Vec4(_) => 16,
    }
}

fn read_tunable_value(obj: usize, offset: u32, struct_size: u32, mtype: u8) -> Option<TunableValue> {
    let addr = obj.checked_add(offset as usize)?;
    let fits = |n: u32| offset.checked_add(n).is_some_and(|end| end <= struct_size);
    match mtype {
        0 if fits(1) => Some(TunableValue::Bool(peek(addr, 1)? != 0)),
        1 if fits(1) => Some(TunableValue::I8(peek(addr, 1)? as u8 as i8)),
        2 if fits(1) => Some(TunableValue::U8(peek(addr, 1)? as u8)),
        3 if fits(2) => Some(TunableValue::I16(peek(addr, 2)? as u16 as i16)),
        4 if fits(2) => Some(TunableValue::U16(peek(addr, 2)? as u16)),
        5 if fits(4) => Some(TunableValue::I32(peek(addr, 4)? as u32 as i32)),
        6 if fits(4) => Some(TunableValue::U32(peek(addr, 4)? as u32)),
        7 if fits(4) => {
            let v = f32::from_bits(peek(addr, 4)? as u32);
            v.is_finite().then_some(TunableValue::F32(v))
        }
        28 if fits(8) => Some(TunableValue::I64(peek(addr, 8)? as i64)),
        29 if fits(8) => Some(TunableValue::U64(peek(addr, 8)?)),
        31 if fits(8) => {
            let v = f64::from_bits(peek(addr, 8)?);
            v.is_finite().then_some(TunableValue::F64(v))
        }
        8 | 19 | 35 if fits(8) => {
            let x = f32::from_bits(peek(addr, 4)? as u32);
            let y = f32::from_bits(peek(addr + 4, 4)? as u32);
            (x.is_finite() && y.is_finite()).then_some(TunableValue::Vec2([x, y]))
        }
        9 | 20 | 36 | 40 if fits(12) => {
            let x = f32::from_bits(peek(addr, 4)? as u32);
            let y = f32::from_bits(peek(addr + 4, 4)? as u32);
            let z = f32::from_bits(peek(addr + 8, 4)? as u32);
            (x.is_finite() && y.is_finite() && z.is_finite()).then_some(TunableValue::Vec3([x, y, z]))
        }
        10 | 21 | 37 if fits(16) => {
            let x = f32::from_bits(peek(addr, 4)? as u32);
            let y = f32::from_bits(peek(addr + 4, 4)? as u32);
            let z = f32::from_bits(peek(addr + 8, 4)? as u32);
            let w = f32::from_bits(peek(addr + 12, 4)? as u32);
            (x.is_finite() && y.is_finite() && z.is_finite() && w.is_finite()).then_some(TunableValue::Vec4([x, y, z, w]))
        }
        _ => None,
    }
}

unsafe fn write_tunable_value(addr: usize, value: &TunableValue) {
    // SAFETY: caller verified `obj` is registered in `DAT_14875b708` and `offset + size <= struct_size`.
    unsafe {
        match *value {
            TunableValue::Bool(v) => std::ptr::write_volatile(addr as *mut u8, u8::from(v)),
            TunableValue::I8(v) => std::ptr::write_volatile(addr as *mut i8, v),
            TunableValue::U8(v) => std::ptr::write_volatile(addr as *mut u8, v),
            TunableValue::I16(v) => std::ptr::write_volatile(addr as *mut i16, v),
            TunableValue::U16(v) => std::ptr::write_volatile(addr as *mut u16, v),
            TunableValue::I32(v) => std::ptr::write_volatile(addr as *mut i32, v),
            TunableValue::U32(v) => std::ptr::write_volatile(addr as *mut u32, v),
            TunableValue::I64(v) => std::ptr::write_volatile(addr as *mut i64, v),
            TunableValue::U64(v) => std::ptr::write_volatile(addr as *mut u64, v),
            TunableValue::F32(v) => std::ptr::write_volatile(addr as *mut f32, v),
            TunableValue::F64(v) => std::ptr::write_volatile(addr as *mut f64, v),
            TunableValue::Vec2(v) => {
                std::ptr::write_volatile(addr as *mut f32, v[0]);
                std::ptr::write_volatile((addr + 4) as *mut f32, v[1]);
            }
            TunableValue::Vec3(v) => {
                std::ptr::write_volatile(addr as *mut f32, v[0]);
                std::ptr::write_volatile((addr + 4) as *mut f32, v[1]);
                std::ptr::write_volatile((addr + 8) as *mut f32, v[2]);
            }
            TunableValue::Vec4(v) => {
                std::ptr::write_volatile(addr as *mut f32, v[0]);
                std::ptr::write_volatile((addr + 4) as *mut f32, v[1]);
                std::ptr::write_volatile((addr + 8) as *mut f32, v[2]);
                std::ptr::write_volatile((addr + 12) as *mut f32, v[3]);
            }
        }
    }
}

/// Cached identifier matches harvested once at runtime from the loaded title image's `.rdata`.
static HARVESTED_TUNABLE_NAMES: OnceLock<HashMap<u32, String>> = OnceLock::new();

/// Decodes a RAGE XOR-obfuscated `parStructure` / `parMember` string returned by
/// `FUN_144da7f20` (matching `FUN_141a41050`: `len = ptr[0]`, `plain[i] = enc[i] ^ (-0x62 * (i + 1))`).
fn decode_par_obf_name(ptr: usize) -> Option<String> {
    if ptr == 0 {
        return None;
    }
    let len = peek(ptr, 1)? as usize;
    if len == 0 || len > 128 {
        return None;
    }
    let enc = read(ptr + 1, len)?;
    let mut out = Vec::with_capacity(len);
    let mut key: u8 = 0;
    for b in enc {
        key = key.wrapping_sub(0x62);
        let ch = b ^ key;
        if !(0x20..=0x7e).contains(&ch) {
            return None;
        }
        out.push(ch);
    }
    String::from_utf8(out).ok()
}

/// Scans read-only non-executable PE sections of the loaded title image once at runtime
/// for identifier tokens `[A-Za-z_][A-Za-z0-9_]{2,63}` whose literal or lowercase JOAAT-32
/// hash matches any tunable field/object hash in `needed`.
fn harvest_image_identifiers(base: usize, needed: &HashSet<u32>) -> HashMap<u32, String> {
    let mut found = HashMap::new();
    if needed.is_empty() {
        return found;
    }
    // Parse DOS + PE64 section headers via safe `peek`.
    if peek(base, 2) != Some(0x5a4d) {
        return found;
    }
    let e_lfanew = peek(base + 0x3c, 4).unwrap_or(0) as usize;
    if e_lfanew == 0 || e_lfanew > 0x4000 || peek(base + e_lfanew, 4) != Some(0x0000_4550) {
        return found;
    }
    let num_sections = (peek(base + e_lfanew + 6, 2).unwrap_or(0) as usize).min(32);
    let opt_hdr_size = peek(base + e_lfanew + 20, 2).unwrap_or(0) as usize;
    let sec_table = base + e_lfanew + 24 + opt_hdr_size;

    const IMAGE_SCN_MEM_EXECUTE: u32 = 0x2000_0000;
    const IMAGE_SCN_MEM_READ: u32 = 0x4000_0000;
    const IMAGE_SCN_MEM_WRITE: u32 = 0x8000_0000;
    const CHUNK: usize = 64 * 1024;

    let mut consider = |tok: &str| {
        if tok.len() < 3 || tok.len() > 64 {
            return;
        }
        let h_lit = feed::joaat_literal(tok);
        if needed.contains(&h_lit) {
            found.entry(h_lit).or_insert_with(|| tok.to_owned());
        }
        let h_low = feed::joaat_lower(tok);
        if needed.contains(&h_low) {
            found.entry(h_low).or_insert_with(|| tok.to_owned());
        }
        // RAGE `parMember` names often omit a leading `m_` / `ms_` / `sm_` prefix.
        if let Some(stripped) = tok.strip_prefix("m_").or_else(|| tok.strip_prefix("ms_")).or_else(|| tok.strip_prefix("sm_"))
            && stripped.len() >= 3
        {
            let hs_lit = feed::joaat_literal(stripped);
            if needed.contains(&hs_lit) {
                found.entry(hs_lit).or_insert_with(|| stripped.to_owned());
            }
            let hs_low = feed::joaat_lower(stripped);
            if needed.contains(&hs_low) {
                found.entry(hs_low).or_insert_with(|| stripped.to_owned());
            }
        }
    };

    for si in 0..num_sections {
        let sh = sec_table + si * 40;
        let chars = peek(sh + 36, 4).unwrap_or(0) as u32;
        if (chars & IMAGE_SCN_MEM_READ) == 0 || (chars & (IMAGE_SCN_MEM_WRITE | IMAGE_SCN_MEM_EXECUTE)) != 0 {
            continue;
        }
        let va = peek(sh + 12, 4).unwrap_or(0) as usize;
        let vsize = (peek(sh + 8, 4).unwrap_or(0) as usize).min(64 * 1024 * 1024);
        if va == 0 || vsize == 0 {
            continue;
        }

        let mut off = 0usize;
        while off < vsize {
            let len = (vsize - off).min(CHUNK);
            if let Some(buf) = read(base + va + off, len) {
                let mut i = 0usize;
                while i < buf.len() {
                    let b = buf[i];
                    if b.is_ascii_alphabetic() || b == b'_' {
                        let start = i;
                        i += 1;
                        while i < buf.len() && (buf[i].is_ascii_alphanumeric() || buf[i] == b'_') {
                            i += 1;
                        }
                        if i - start >= 3
                            && i - start <= 64
                            && let Ok(tok) = std::str::from_utf8(&buf[start..i])
                        {
                            consider(tok);
                        }
                    } else {
                        i += 1;
                    }
                }
            }
            off += len;
        }
    }
    found
}

fn resolve_tunable_hash(
    base: usize,
    hash: u32,
    ns_ready: bool,
    custom: &HashMap<u32, String>,
    harvested: &HashMap<u32, String>,
    cache: &mut HashMap<u32, String>,
) -> String {
    if hash == 0 {
        return String::new();
    }
    if let Some(hit) = cache.get(&hash) {
        return hit.clone();
    }
    // 1. User inline renames & `tunable_names.txt` (highest priority).
    if let Some(name) = custom.get(&hash) {
        cache.insert(hash, name.clone());
        return name.clone();
    }
    // 2. RAGE obfuscated `parStructure` / `parMember` table (`FUN_144da7f20`).
    type FindObf = unsafe extern "system" fn(u32) -> usize;
    let obf_ptr = unsafe { game::<FindObf>(base, PAR_FIND_OBF_NAME)(hash) };
    if let Some(name) = decode_par_obf_name(obf_ptr) {
        cache.insert(hash, name.clone());
        return name;
    }
    // 3. RAGE live `atHashString` namespaces (`0x1e` parser, `0x00` default, `0x01` literal).
    if ns_ready {
        type FindNs = unsafe extern "system" fn(u32, u32) -> usize;
        for ns in [0x1eu32, 0x00, 0x01] {
            let ptr = unsafe { game::<FindNs>(base, AT_HASH_NS_FIND)(ns, hash) };
            if let Some(name) = read_cstr(ptr, 128) {
                cache.insert(hash, name.clone());
                return name;
            }
        }
    }
    // 4. Auto-harvested identifiers from the loaded title image's `.rdata`.
    if let Some(name) = harvested.get(&hash) {
        cache.insert(hash, name.clone());
        return name.clone();
    }
    cache.insert(hash, String::new());
    String::new()
}

fn scan_tunables(base: usize) -> Result<String, String> {
    let mgr = peek(base + TUNABLE_MGR, 8).unwrap_or(0) as usize;
    if mgr == 0 {
        return Err("Live Tunable Manager is not initialized yet.".to_owned());
    }
    let groups_ptr = peek(mgr, 8).unwrap_or(0) as usize;
    let groups_count = (peek(mgr + 8, 2).unwrap_or(0) as u16).min(2048);
    if groups_ptr == 0 || groups_count == 0 {
        return Err("No tunable groups registered yet.".to_owned());
    }

    type GetParStruct = unsafe extern "system" fn(usize) -> usize;
    let mut originals = tunable_originals().lock().unwrap_or_else(|e| e.into_inner());
    let mut groups: Vec<TunableGroup> = Vec::with_capacity(groups_count as usize);
    let mut needed_hashes: HashSet<u32> = HashSet::new();
    let mut total_fields = 0usize;

    for gi in 0..groups_count {
        let group_ptr = peek(groups_ptr + gi as usize * 8, 8).unwrap_or(0) as usize;
        if group_ptr == 0 {
            continue;
        }
        let flag = peek(group_ptr, 4).unwrap_or(0) as u32;
        let name_ptr = peek(group_ptr + 8, 8).unwrap_or(0) as usize;
        let name = read_cstr(name_ptr, 128).unwrap_or_else(|| format!("Group #{gi}"));
        let items_ptr = peek(group_ptr + 0x10, 8).unwrap_or(0) as usize;
        let items_count = (peek(group_ptr + 0x18, 2).unwrap_or(0) as u16).min(512);

        let mut fields = Vec::new();
        if items_ptr != 0 {
            for oi in 0..items_count {
                let obj = peek(items_ptr + oi as usize * 8, 8).unwrap_or(0) as usize;
                if obj == 0 {
                    continue;
                }
                let obj_hash = peek(obj + 8, 4).unwrap_or(0) as u32;
                if obj_hash != 0 {
                    needed_hashes.insert(obj_hash);
                }
                // SAFETY: verified at load (`TUNABLE_GET_PAR_STRUCT` = `FUN_141068db0`).
                let root_struct = unsafe { game::<GetParStruct>(base, TUNABLE_GET_PAR_STRUCT)(obj) };
                if root_struct == 0 {
                    continue;
                }
                let root_size = peek(root_struct + 0x70, 4).unwrap_or(0) as u32;
                if root_size == 0 || root_size > 0x10_0000 {
                    continue;
                }

                let mut seen_offsets: HashSet<u32> = HashSet::new();
                let mut cur_struct = root_struct;
                for _depth in 0..8 {
                    if cur_struct == 0 {
                        break;
                    }
                    let struct_hash = peek(cur_struct + 0x68, 4).unwrap_or(0) as u32;
                    if struct_hash != 0 {
                        needed_hashes.insert(struct_hash);
                    }
                    let members_ptr = peek(cur_struct + 0x20, 8).unwrap_or(0) as usize;
                    let members_count = (peek(cur_struct + 0x28, 2).unwrap_or(0) as u16).min(512);
                    if members_ptr != 0 {
                        for mi in 0..members_count {
                            let member = peek(members_ptr + mi as usize * 8, 8).unwrap_or(0) as usize;
                            if member == 0 {
                                continue;
                            }
                            let data = peek(member + 8, 8).unwrap_or(0) as usize;
                            if data == 0 {
                                continue;
                            }
                            let offset_u64 = peek(data + 0x10, 8).unwrap_or(u64::MAX);
                            if offset_u64 >= u64::from(root_size) {
                                continue;
                            }
                            let offset = offset_u64 as u32;
                            if !seen_offsets.insert(offset) {
                                continue;
                            }
                            let name_hash = peek(data + 0x18, 4).unwrap_or(0) as u32;
                            if name_hash != 0 {
                                needed_hashes.insert(name_hash);
                            }
                            let mtype = peek(data + 0x1c, 1).unwrap_or(0xff) as u8;
                            let Some(value) = read_tunable_value(obj, offset, root_size, mtype) else {
                                continue;
                            };
                            let original = originals.entry((obj, offset)).or_insert_with(|| value.clone()).clone();
                            fields.push(TunableField {
                                obj_ptr: obj,
                                obj_index: oi,
                                obj_hash,
                                obj_name: String::new(),
                                struct_hash,
                                offset,
                                name_hash,
                                name: String::new(),
                                value,
                                original,
                            });
                        }
                    }
                    cur_struct = peek(cur_struct + 8, 8).unwrap_or(0) as usize;
                }
            }
        }
        fields.sort_by_key(|f| (f.obj_index, f.offset));
        total_fields += fields.len();
        groups.push(TunableGroup {
            name,
            flag,
            object_count: items_count,
            fields,
        });
    }
    drop(originals);

    // Resolve names via 4-layer resolver: custom/tunable_names.txt -> RAGE obfuscated
    // parser names -> RAGE atHashString namespaces -> one-time `.rdata` identifier harvest.
    let custom = feed::reload_custom_tunable_names();
    let harvested = HARVESTED_TUNABLE_NAMES.get_or_init(|| harvest_image_identifiers(base, &needed_hashes));
    let ns_ready = peek(base + AT_HASH_NS_TABLES, 8).unwrap_or(0) != 0
        && peek(base + AT_HASH_NS_INFO, 8).unwrap_or(0) != 0;
    let mut resolve_cache: HashMap<u32, String> = HashMap::with_capacity(needed_hashes.len());
    let mut named_fields = 0usize;

    for g in &mut groups {
        for f in &mut g.fields {
            f.name = resolve_tunable_hash(base, f.name_hash, ns_ready, &custom, harvested, &mut resolve_cache);
            if !f.name.is_empty() {
                named_fields += 1;
            }
            let mut oname = resolve_tunable_hash(base, f.obj_hash, ns_ready, &custom, harvested, &mut resolve_cache);
            if oname.is_empty() {
                oname = resolve_tunable_hash(base, f.struct_hash, ns_ready, &custom, harvested, &mut resolve_cache);
            }
            f.obj_name = oname;
        }
    }

    groups.sort_by_key(|g| g.name.to_ascii_lowercase());
    let n_groups = groups.len();
    feed::publish_tunables(groups);
    Ok(format!("Loaded {n_groups} tunable groups ({total_fields} fields, {named_fields} named)."))
}

fn apply_tunable_edits(base: usize) -> Result<String, String> {
    let edits = feed::take_tunable_edits();
    if edits.is_empty() {
        return Ok("No pending tunable edits.".to_owned());
    }
    let mgr = peek(base + TUNABLE_MGR, 8).unwrap_or(0) as usize;
    if mgr == 0 {
        return Err("Live Tunable Manager is not initialized yet.".to_owned());
    }
    let groups_ptr = peek(mgr, 8).unwrap_or(0) as usize;
    let groups_count = (peek(mgr + 8, 2).unwrap_or(0) as u16).min(2048);
    if groups_ptr == 0 || groups_count == 0 {
        return Err("No tunable groups registered.".to_owned());
    }

    // Build a verified map of every currently live object pointer -> (group_name, struct_size).
    type GetParStruct = unsafe extern "system" fn(usize) -> usize;
    let mut live_objs: HashMap<usize, (String, u32)> = HashMap::new();
    for gi in 0..groups_count {
        let group_ptr = peek(groups_ptr + gi as usize * 8, 8).unwrap_or(0) as usize;
        if group_ptr == 0 {
            continue;
        }
        let name_ptr = peek(group_ptr + 8, 8).unwrap_or(0) as usize;
        let name = read_cstr(name_ptr, 128).unwrap_or_else(|| format!("Group #{gi}"));
        let items_ptr = peek(group_ptr + 0x10, 8).unwrap_or(0) as usize;
        let items_count = (peek(group_ptr + 0x18, 2).unwrap_or(0) as u16).min(512);
        if items_ptr == 0 {
            continue;
        }
        for oi in 0..items_count {
            let obj = peek(items_ptr + oi as usize * 8, 8).unwrap_or(0) as usize;
            if obj == 0 {
                continue;
            }
            let par_struct = unsafe { game::<GetParStruct>(base, TUNABLE_GET_PAR_STRUCT)(obj) };
            let size = if par_struct != 0 { peek(par_struct + 0x70, 4).unwrap_or(0) as u32 } else { 0 };
            if size > 0 && size <= 0x10_0000 {
                live_objs.insert(obj, (name.clone(), size));
            }
        }
    }

    let mut touched_objs: HashSet<usize> = HashSet::new();
    let mut applied = 0usize;
    let originals = tunable_originals().lock().unwrap_or_else(|e| e.into_inner());

    for edit in edits {
        match edit {
            TunableEdit::SetField { obj_ptr, offset, value } => {
                if let Some((_, size)) = live_objs.get(&obj_ptr)
                    && offset.checked_add(tunable_value_size(&value)).is_some_and(|end| end <= *size)
                {
                    unsafe { write_tunable_value(obj_ptr + offset as usize, &value) };
                    touched_objs.insert(obj_ptr);
                    applied += 1;
                }
            }
            TunableEdit::ResetGroup { group_name } => {
                for (&(obj_ptr, offset), orig_val) in originals.iter() {
                    if let Some((gname, size)) = live_objs.get(&obj_ptr)
                        && *gname == group_name
                        && offset.checked_add(tunable_value_size(orig_val)).is_some_and(|end| end <= *size)
                    {
                        unsafe { write_tunable_value(obj_ptr + offset as usize, orig_val) };
                        touched_objs.insert(obj_ptr);
                        applied += 1;
                    }
                }
            }
        }
    }
    drop(originals);

    // Notify each modified tunable object via `vtable[1]` (`PostLoad` / `OnTunablesChanged`,
    // matching `FUN_141b56690` — no-op `ret` on objects that don't override it).
    type NotifyFn = unsafe extern "system" fn(usize);
    for obj in touched_objs {
        if let Some(vt) = peek(obj, 8).filter(|&v| v != 0)
            && let Some(notify) = peek(vt as usize + 8, 8).filter(|&f| f != 0)
        {
            unsafe { std::mem::transmute::<usize, NotifyFn>(notify as usize)(obj) };
        }
    }

    let _ = scan_tunables(base);
    if applied == 0 {
        Err("Tunable object is no longer live; click Refresh.".to_owned())
    } else {
        Ok(format!("Applied {applied} live tunable change{}.", if applied == 1 { "" } else { "s" }))
    }
}

// ---------------------------------------------------------------------------
// Fixed Grounded Non-Frozen Vehicle Spawner + Spawn in Vehicle + Utilities
// ---------------------------------------------------------------------------

fn spawn_pool_free(base: usize) -> Option<i64> {
    let pool = peek(base + SPAWN_POOL, 8)? as usize;
    Some(peek(pool + 0xc, 4)? as u32 as i64 - peek(pool + 0x10, 4)? as u32 as i64)
}

#[repr(C, align(16))]
struct VehicleSpawnDesc {
    bytes: [u8; 0x740],
}

impl VehicleSpawnDesc {
    fn write_u8(&mut self, off: usize, v: u8) {
        self.bytes[off] = v;
    }
    fn write_u16(&mut self, off: usize, v: u16) {
        self.bytes[off..off + 2].copy_from_slice(&v.to_le_bytes());
    }
    fn write_u32(&mut self, off: usize, v: u32) {
        self.bytes[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }
    fn write_u64(&mut self, off: usize, v: u64) {
        self.bytes[off..off + 8].copy_from_slice(&v.to_le_bytes());
    }
    fn write_f32(&mut self, off: usize, v: f32) {
        self.bytes[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }
}

/// Callback fired by `VEHFACTORY_QueueAsyncVehicleSpawn` once the vehicle is
/// instantiated on the game thread. Unlike `CHEAT_PlaceSpawnedVehicleCallback`,
/// this does NOT freeze the vehicle 2 m in the air via `FUN_141cc8570` / `comp+0xe0 |= 2`.
extern "system" fn on_vehicle_spawned(capture: *const u32, _req_id: i32, vehicle: usize) {
    let _ = std::panic::catch_unwind(|| {
        if vehicle == 0 {
            return;
        }
        let base = BASE.load(Relaxed);
        let warp_in = !capture.is_null() && unsafe { *capture } != 0;
        if let Some(id) = peek(vehicle + ENTITY_ID, 4) {
            LAST_SPAWNED_VEH_ID.store(id as u32, Relaxed);
        }
        // Guarantee the vehicle is NOT frozen (`entity + 0xe8` bit 0).
        if let Some(flags) = peek(vehicle + ENTITY_FROZEN_BYTE, 1)
            && flags & 1 != 0
        {
            unsafe {
                let p = (vehicle + ENTITY_FROZEN_BYTE) as *mut u8;
                std::ptr::write_volatile(p, (flags as u8) & !1);
            }
        }
        if warp_in && base != 0 {
            let ped = peek(base + PLAYER_PED, 8).unwrap_or(0) as usize;
            if ped != 0 {
                type WarpSeat = unsafe extern "system" fn(usize, usize, u8, i32);
                // Seat 0 = driver seat (verified in `FUN_144c03030` -> `FUN_144c03280`).
                unsafe { game::<WarpSeat>(base, WARP_PED_INTO_VEHICLE)(ped, vehicle, 0, 0) };
                feed::cheat_outcome(
                    Cheat::SpawnVehicle { hash: 0, warp_in: true },
                    Outcome::Applied,
                    "Spawned on ground and seated in driver seat.".to_owned(),
                );
                return;
            }
        }
        feed::cheat_outcome(
            Cheat::SpawnVehicle { hash: 0, warp_in: false },
            Outcome::Applied,
            "Spawned on ground in front of you (drivable).".to_owned(),
        );
    });
}

extern "system" fn on_vehicle_spawn_failed(_capture: *const u32) {
    let _ = std::panic::catch_unwind(|| {
        feed::cheat_outcome(
            Cheat::SpawnVehicle { hash: 0, warp_in: false },
            Outcome::Refused,
            "Vehicle factory cancelled the spawn (model busy or space blocked; try again).".to_owned(),
        );
    });
}

fn spawn_vehicle_by_hash(base: usize, ped: usize, hash: u64, warp_in: bool) -> Result<String, String> {
    if hash == 0 {
        return Err("Select a vehicle first.".to_owned());
    }
    type Lookup = unsafe extern "system" fn(u64, *mut u32, u8) -> usize;
    let mut index = NO_MODEL;
    let info = unsafe { game::<Lookup>(base, MODEL_LOOKUP)(hash, &mut index, 0) };
    let model_idx = index & NO_MODEL;
    if model_idx == NO_MODEL || info == 0 {
        return Err(format!("Model {hash:#018x} is not registered in the game right now."));
    }
    let before = spawn_pool_free(base);
    if before.is_some_and(|free| free <= 4) {
        return Err(format!("Vehicle pool is full ({} free slots).", before.unwrap_or(0)));
    }

    // Load model synchronously using the game's own streaming helper.
    let mut stream_req = [0u8; 16];
    type ReqLoad = unsafe extern "system" fn(*mut u8, u32);
    type IsLoaded = unsafe extern "system" fn(*const u8) -> u8;
    type ReleaseReq = unsafe extern "system" fn(*mut u8);
    unsafe { game::<ReqLoad>(base, STREAMING_REQUEST_LOAD)(stream_req.as_mut_ptr(), model_idx) };
    let loaded = unsafe { game::<IsLoaded>(base, STREAMING_IS_LOADED)(stream_req.as_ptr()) } != 0;
    if !loaded {
        unsafe { game::<ReleaseReq>(base, STREAMING_RELEASE_REQ)(stream_req.as_mut_ptr()) };
        return Err("Model is still streaming in — click Spawn again in a moment.".to_owned());
    }

    // Read player world position and horizontal forward direction.
    let mut player_pos = [0.0f32; 4];
    type GetPos = unsafe extern "system" fn(*mut [f32; 4]);
    unsafe { game::<GetPos>(base, PLAYER_WORLD_POS)(&mut player_pos) };

    let mut fwd_x = peek(ped + 0x50, 4).map_or(0.0, |v| f32::from_bits(v as u32));
    let mut fwd_y = peek(ped + 0x54, 4).map_or(1.0, |v| f32::from_bits(v as u32));
    let len = (fwd_x * fwd_x + fwd_y * fwd_y).sqrt();
    if len > 1e-4 {
        fwd_x /= len;
        fwd_y /= len;
    } else {
        fwd_x = 0.0;
        fwd_y = 1.0;
    }
    // Right vector orthogonal to horizontal forward (RAGE: right = fwd x up = (fwd_y, -fwd_x, 0)).
    let right_x = fwd_y;
    let right_y = -fwd_x;

    let dist = if warp_in { 4.0 } else { 6.5 };
    let spawn_x = player_pos[0] + fwd_x * dist;
    let spawn_y = player_pos[1] + fwd_y * dist;

    // Ground Z query (`FUN_140fdba70(x, y)`) + vehicle bbox bottom offset (`model_info + 0x38`),
    // matching script `CREATE_VEHICLE` (`FUN_144ab8920`).
    type GroundZ = unsafe extern "system" fn(f32, f32) -> f32;
    let ground_z = unsafe { game::<GroundZ>(base, GET_GROUND_Z)(spawn_x, spawn_y) };
    let bbox_min_z = peek(info + 0x38, 4)
        .map(|v| f32::from_bits(v as u32))
        .filter(|z| z.is_finite() && (-5.0..=0.5).contains(z))
        .unwrap_or(-0.75);
    let spawn_z = if ground_z.is_finite() && (ground_z - player_pos[2]).abs() < 25.0 {
        ground_z - bbox_min_z + 0.12
    } else {
        player_pos[2] - bbox_min_z + 0.25
    };

    // Build script-style vehicle spawn descriptor (NOT frozen, NOT 2m in air!).
    let mut desc = VehicleSpawnDesc { bytes: [0u8; 0x740] };
    type DescInit = unsafe extern "system" fn(*mut u8);
    type DescClean1 = unsafe extern "system" fn(*mut u8);
    type DescClean2 = unsafe extern "system" fn(u64);
    type QueueSpawn = unsafe extern "system" fn(*const Closure, *const Closure, *mut u8, *const [u64; 4]) -> i32;

    unsafe { game::<DescInit>(base, SPAWN_DESC_INIT)(desc.bytes.as_mut_ptr()) };
    desc.write_u16(0x730, 0x10);
    desc.write_u32(0x630, model_idx);
    // Normal script vehicle pop/ownership flags (from `FUN_144ab8920`), NOT cheat freeze flags.
    desc.write_u64(0x634, 0x0000_0007_0000_0005);
    // 4x4 transform matrix at +0x650 (Right, Forward, Up, Position).
    desc.write_f32(0x650, right_x);
    desc.write_f32(0x654, right_y);
    desc.write_f32(0x658, 0.0);
    desc.write_f32(0x65c, 0.0);
    desc.write_f32(0x660, fwd_x);
    desc.write_f32(0x664, fwd_y);
    desc.write_f32(0x668, 0.0);
    desc.write_f32(0x66c, 0.0);
    desc.write_f32(0x670, 0.0);
    desc.write_f32(0x674, 0.0);
    desc.write_f32(0x678, 1.0);
    desc.write_f32(0x67c, 0.0);
    desc.write_f32(0x680, spawn_x);
    desc.write_f32(0x684, spawn_y);
    desc.write_f32(0x688, spawn_z);
    desc.write_f32(0x68c, 0.0);
    desc.write_u8(0x691, 1);
    desc.write_u8(0x695, 1);
    desc.write_u8(0x696, 1);
    desc.write_u8(0x6c6, 1);
    desc.write_u8(0x6e0, 6);

    let warp_capture: u32 = u32::from(warp_in);
    let fail_capture: u32 = 0;
    let on_spawn = Closure {
        data: (&warp_capture as *const u32).cast(),
        invoke: on_vehicle_spawned as *const () as usize,
        manage: base + COPY_U32,
        finish: base + NOTHING,
    };
    let on_fail = Closure {
        data: (&fail_capture as *const u32).cast(),
        invoke: on_vehicle_spawn_failed as *const () as usize,
        manage: base + COPY_U32,
        finish: base + NOTHING,
    };
    let zero_extra = [0u64; 4];

    let req_id = unsafe { game::<QueueSpawn>(base, VEHFACTORY_QUEUE_SPAWN)(&on_spawn, &on_fail, desc.bytes.as_mut_ptr(), &zero_extra) };

    // Clean up descriptor & streaming request just like `CHEAT_SpawnVehicleByModelHash`.
    desc.write_u64(0x350, 0x16);
    unsafe { game::<DescClean1>(base, SPAWN_DESC_CLEANUP1)(desc.bytes.as_mut_ptr().add(0x280)) };
    desc.write_u64(0x158, 0x10);
    let sub_obj = u64::from_le_bytes(desc.bytes[0x130..0x138].try_into().unwrap_or_default());
    unsafe { game::<DescClean2>(base, SPAWN_DESC_CLEANUP2)(sub_obj) };
    unsafe { game::<ReleaseReq>(base, STREAMING_RELEASE_REQ)(stream_req.as_mut_ptr()) };

    if req_id == -1 {
        return Err("Vehicle factory refused the spawn request (try again in open space).".to_owned());
    }
    Ok(if warp_in {
        format!("Spawning vehicle on ground (z={spawn_z:.1}) and seating you inside...")
    } else {
        format!("Spawning vehicle on ground (z={spawn_z:.1}) in front of you...")
    })
}

fn flip_vehicle(base: usize) -> Result<String, String> {
    let vehicle = peek(base + PLAYER_VEHICLE, 8).unwrap_or(0) as usize;
    if vehicle == 0 {
        return Err("You are not in a vehicle.".to_owned());
    }
    let vtable = peek(vehicle, 8).filter(|&v| v != 0).ok_or("Vehicle vtable unreadable.")? as usize;
    let set_matrix_fn = peek(vtable + 0x170, 8).filter(|&f| f != 0).ok_or("SetMatrix vtable slot missing.")? as usize;
    let raw_pos = read(vehicle + 0x70, 16).ok_or("Vehicle position unreadable.")?;

    let mut fwd_x = peek(vehicle + 0x50, 4).map_or(0.0, |v| f32::from_bits(v as u32));
    let mut fwd_y = peek(vehicle + 0x54, 4).map_or(1.0, |v| f32::from_bits(v as u32));
    let len = (fwd_x * fwd_x + fwd_y * fwd_y).sqrt();
    if len > 1e-4 {
        fwd_x /= len;
        fwd_y /= len;
    } else {
        fwd_x = 0.0;
        fwd_y = 1.0;
    }

    #[repr(C, align(16))]
    struct Mat4([u8; 64]);
    let mut m = Mat4([0u8; 64]);
    let put_f32 = |buf: &mut [u8], off: usize, v: f32| buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    // Col 0: Right
    put_f32(&mut m.0, 0x00, fwd_y);
    put_f32(&mut m.0, 0x04, -fwd_x);
    // Col 1: Forward
    put_f32(&mut m.0, 0x10, fwd_x);
    put_f32(&mut m.0, 0x14, fwd_y);
    // Col 2: Up
    put_f32(&mut m.0, 0x28, 1.0);
    // Col 3: Sector-packed position copied verbatim, with Z bumped +0.6 m
    m.0[0x30..0x40].copy_from_slice(&raw_pos);
    let cur_z = f32::from_le_bytes(raw_pos[8..12].try_into().unwrap_or_default());
    put_f32(&mut m.0, 0x38, cur_z + 0.6);

    type SetMatrix = unsafe extern "system" fn(usize, *const Mat4, u8, u8, u8);
    // SAFETY: same virtual call (`vtable[+0x170]`) as `CHEAT_PlaceSpawnedVehicleCallback`.
    unsafe { std::mem::transmute::<usize, SetMatrix>(set_matrix_fn)(vehicle, &m, 1, 1, 0) };
    // Ensure unfrozen.
    if let Some(flags) = peek(vehicle + ENTITY_FROZEN_BYTE, 1)
        && flags & 1 != 0
    {
        unsafe { std::ptr::write_volatile((vehicle + ENTITY_FROZEN_BYTE) as *mut u8, (flags as u8) & !1) };
    }
    Ok("Flipped vehicle upright.".to_owned())
}

fn delete_vehicle(base: usize) -> Result<String, String> {
    let mut vehicle = peek(base + PLAYER_VEHICLE, 8).unwrap_or(0) as usize;
    let mut label = "current vehicle";
    if vehicle == 0 {
        let last_id = LAST_SPAWNED_VEH_ID.load(Relaxed);
        if last_id != 0 {
            vehicle = unsafe { game::<EntityToComponent>(base, RESOLVE_ENTITY_ID)(last_id) };
            label = "last spawned vehicle";
        }
    }
    if vehicle == 0 {
        return Err("No current or last spawned vehicle to delete.".to_owned());
    }
    type DelEntity = unsafe extern "system" fn(usize, u8);
    unsafe { game::<DelEntity>(base, ENTITY_DELETE_DEFERRED)(vehicle, 0) };
    if label == "last spawned vehicle" {
        LAST_SPAWNED_VEH_ID.store(0, Relaxed);
    }
    Ok(format!("Deleted {label}."))
}

fn warp_into_last_vehicle(base: usize, ped: usize) -> Result<String, String> {
    let last_id = LAST_SPAWNED_VEH_ID.load(Relaxed);
    if last_id == 0 {
        return Err("No spawned vehicle recorded yet.".to_owned());
    }
    let vehicle = unsafe { game::<EntityToComponent>(base, RESOLVE_ENTITY_ID)(last_id) };
    if vehicle == 0 {
        LAST_SPAWNED_VEH_ID.store(0, Relaxed);
        return Err("Last spawned vehicle no longer exists.".to_owned());
    }
    type WarpSeat = unsafe extern "system" fn(usize, usize, u8, i32);
    unsafe { game::<WarpSeat>(base, WARP_PED_INTO_VEHICLE)(ped, vehicle, 0, 0) };
    Ok("Seated in last spawned vehicle.".to_owned())
}

// ---------------------------------------------------------------------------
// Give Weapons (`CPedWeaponInventory::GiveWeapon` + `SET_CURRENT_PED_WEAPON`)
// ---------------------------------------------------------------------------

/// `CWeaponGiveRequest` passed to `FUN_142ee4c60` (layout verified from `FUN_142d2f810`,
/// `FUN_14296c680`, `FUN_14192da80`, `FUN_142ee4920`, and `FUN_141819a70`).
#[repr(C, align(16))]
struct WeaponGiveRequest {
    bytes: [u8; 0x90],
}

impl WeaponGiveRequest {
    fn new(weapon_hash: u32, ammo_count: i32, equip: bool, to_storage: bool) -> Self {
        let mut req = Self { bytes: [0u8; 0x90] };
        // +0x28: equip_override_flag (`1` uses +0x2c), +0x2c: `1` = equip in hand, `2` = holster/equip on body.
        if to_storage {
            req.bytes[0x81] = 1;
        } else {
            req.bytes[0x28] = 1;
            let equip_mode: u32 = if equip { 1 } else { 2 };
            req.bytes[0x2c..0x30].copy_from_slice(&equip_mode.to_le_bytes());
        }
        // +0x64: base weapon hash (resolved in `DAT_14a922fc0` when preset hash at +0x60 == 0).
        req.bytes[0x64..0x68].copy_from_slice(&weapon_hash.to_le_bytes());
        // +0x70: grant reason hash (`FUN_14296c680`).
        req.bytes[0x70..0x74].copy_from_slice(&GIVE_WEAPON_REASON.to_le_bytes());
        // +0x74: ammo count (`0` for weapons without an inventory ammo item).
        req.bytes[0x74..0x78].copy_from_slice(&ammo_count.to_le_bytes());
        // +0x78: `INVENTORY_AUTO_SLOT` (`0xa1212100`) tells `FUN_141819a70` to resolve the slot via `FUN_142ebdc40`.
        req.bytes[0x78..0x7c].copy_from_slice(&INVENTORY_AUTO_SLOT.to_le_bytes());
        // +0x7c: carry-limit overflow policy (`2` = stow/replace existing slot weapon via `FUN_145d192e0`).
        req.bytes[0x7c..0x80].copy_from_slice(&2u32.to_le_bytes());
        req
    }
}

/// Reads `(ammo_hash, default_clip)` from a `CWeaponMetaEntry*` in `DAT_14a922fc0`.
fn weapon_entry_ammo_info(entry: usize) -> (u32, i32) {
    let weapon_info = peek(entry + 0x28, 8).unwrap_or(0) as usize;
    if weapon_info == 0 {
        return (0, 0);
    }
    let inner = peek(weapon_info + 0x10, 8).unwrap_or(0) as usize;
    let default_clip = if inner != 0 {
        (peek(inner + 0x2f0, 4).unwrap_or(0) as u32 as i32).clamp(0, 500)
    } else {
        0
    };
    let ammo_count = peek(weapon_info + 0x118, 2).unwrap_or(0) as u16;
    let ammo_arr = peek(weapon_info + 0x110, 8).unwrap_or(0) as usize;
    let ammo_hash = if ammo_count > 0 && ammo_arr != 0 {
        let first = peek(ammo_arr, 8).unwrap_or(0) as usize;
        let meta = if first != 0 { peek(first + 0x28, 8).unwrap_or(0) as usize } else { 0 };
        if meta != 0 { peek(meta + 0x20, 4).unwrap_or(0) as u32 } else { 0 }
    } else {
        0
    };
    (ammo_hash, default_clip)
}

/// Checks whether `ammo_hash` is a grantable inventory ammo item (mirrors `FUN_142ebdc10`).
fn is_grantable_ammo_item(base: usize, ammo_hash: u32) -> bool {
    if ammo_hash == 0 {
        return false;
    }
    let item_db = peek(base + ITEM_DATABASE, 8).unwrap_or(0) as usize;
    if item_db == 0 {
        return false;
    }
    type ItemLookup = unsafe extern "system" fn(usize, u32) -> usize;
    // SAFETY: verified at load (`ITEMDB_ITEM_LOOKUP` = `FUN_140b1ed80`).
    let item = unsafe { game::<ItemLookup>(base, ITEMDB_ITEM_LOOKUP)(item_db, ammo_hash) };
    item != 0 && peek(item + 0x18, 1).is_some_and(|flags| (flags & 1) == 0)
}

fn weapon_label_by_hash(hash: u32) -> String {
    feed::weapons()
        .iter()
        .find(|w| w.hash == hash)
        .map(|w| w.name.clone())
        .unwrap_or_else(|| format!("{hash:#010x}"))
}

fn give_weapon(base: usize, ped: usize, hash: u32, equip: bool) -> Result<String, String> {
    if hash == 0 {
        return Err("Select a weapon first.".to_owned());
    }
    let label = weapon_label_by_hash(hash);
    let ped_id = peek(ped + ENTITY_ID, 4).ok_or("Player ped id unreadable.")? as u32;

    // SAFETY: verified at load (`PED_GET_INVENTORY` = `FUN_1404dd470`).
    let ped_inv = unsafe { game::<EntityToComponent>(base, PED_GET_INVENTORY)(ped_id) };
    if ped_inv == 0 {
        return Err("Player inventory is not ready yet.".to_owned());
    }
    let weapon_inv = ped_inv + 0x190;

    type MetaLookup = unsafe extern "system" fn(u32) -> usize;
    // SAFETY: verified at load (`WEAPON_META_LOOKUP` = `FUN_140081790`).
    let meta_entry = unsafe { game::<MetaLookup>(base, WEAPON_META_LOOKUP)(hash) };
    if meta_entry == 0 {
        return Err(format!("{label} ({hash:#010x}) is not registered in the weapon metadata store."));
    }

    // Compute exact ammo count to grant; pass 0 for melee / non-ammo weapons so `FUN_141819a70` accepts them.
    let (ammo_hash, default_clip) = weapon_entry_ammo_info(meta_entry);
    let ammo_count: i32 = if is_grantable_ammo_item(base, ammo_hash) {
        // SAFETY: verified at load (`PED_WEAPON_MGR` = `FUN_1450ab0d0`, `WEAPON_MAX_AMMO` = `FUN_14149e500`).
        let weapon_mgr = unsafe { game::<EntityToComponent>(base, PED_WEAPON_MGR)(ped_id) };
        let max_ammo = if weapon_mgr != 0 {
            type MaxAmmo = unsafe extern "system" fn(usize, u32, usize) -> u32;
            unsafe { game::<MaxAmmo>(base, WEAPON_MAX_AMMO)(weapon_mgr, ammo_hash, 0) }
        } else {
            0
        };
        if max_ammo > 0 && max_ammo <= 9999 {
            max_ammo as i32
        } else if default_clip > 0 {
            default_clip.saturating_mul(4).clamp(1, 250)
        } else {
            25
        }
    } else {
        0
    };

    let refused_id = peek(base + NO_TRANSACTION, 4).map(|v| v as u32).unwrap_or(0);
    type GiveWeaponFn = unsafe extern "system" fn(usize, *mut u32, *mut WeaponGiveRequest, *const [u8; 0x68]);
    let zero_cb = [0u8; 0x68];

    let mut req = WeaponGiveRequest::new(hash, ammo_count, equip, false);
    let mut tx_id = refused_id;
    // SAFETY: verified at load (`GIVE_WEAPON_TO_INVENTORY` = `FUN_142ee4c60`), matching `FUN_142d2f810`.
    unsafe { game::<GiveWeaponFn>(base, GIVE_WEAPON_TO_INVENTORY)(weapon_inv, &mut tx_id, &mut req, &zero_cb) };

    let mut stored_fallback = false;
    if tx_id == refused_id {
        // Carry slots may be locked/full — retry directly into inventory/storage (`req[0x81] = 1`).
        let mut req_store = WeaponGiveRequest::new(hash, ammo_count, false, true);
        unsafe { game::<GiveWeaponFn>(base, GIVE_WEAPON_TO_INVENTORY)(weapon_inv, &mut tx_id, &mut req_store, &zero_cb) };
        stored_fallback = tx_id != refused_id;
    }

    // If requested, also force-equip in right hand (handles already-owned weapons cleanly).
    if equip {
        type SetCurrentWeapon = unsafe extern "system" fn(usize, u32, u8, u32, u8, u8, i32);
        // SAFETY: verified at load (`SET_CURRENT_PED_WEAPON` = `FUN_144aa2e50`, attach_point 0 = right hand).
        unsafe { game::<SetCurrentWeapon>(base, SET_CURRENT_PED_WEAPON)(ped, hash, 1, 0, 0, 1, 0) };
    }

    tracing::info!(
        weapon = %label,
        hash = format_args!("{hash:#010x}"),
        ammo_hash = format_args!("{ammo_hash:#010x}"),
        ammo_count,
        equip,
        stored_fallback,
        tx_id = format_args!("{tx_id:#x}"),
        refused_id = format_args!("{refused_id:#x}"),
        "title cheats: give weapon"
    );

    if tx_id == refused_id {
        return Err(format!("Game refused {label} (inventory full or weapon restricted right now)."));
    }

    let detail = match (ammo_count > 0, equip, stored_fallback) {
        (true, true, false) => format!("{ammo_count} ammo, equipped"),
        (true, false, false) => format!("{ammo_count} ammo"),
        (true, _, true) => format!("{ammo_count} ammo, added to inventory"),
        (false, true, false) => "equipped".to_owned(),
        (false, false, false) => "added".to_owned(),
        (false, _, true) => "added to inventory".to_owned(),
    };
    Ok(format!("Gave {label} ({detail})."))
}

// ---------------------------------------------------------------------------
// Live Clothing / Outfit Changer
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy)]
struct ClothingItemId([u32; 3]);

fn current_ped_bucket(base: usize, ped: usize) -> Option<u8> {
    let model_info = peek(ped + 0x20, 8).filter(|&p| p != 0)? as usize;
    let model_hash = peek(model_info + 0x60, 8)?;
    type GetBucket = unsafe extern "system" fn(u64) -> u8;
    Some(unsafe { game::<GetBucket>(base, PED_CLOTHING_BUCKET)(model_hash) } & 1)
}

fn apply_clothing_id_now(base: usize, ped: usize, item_id: &ClothingItemId) -> bool {
    let zero_ok = [0u64; 4];
    let zero_fail = [0u64; 4];
    type EquipFn = unsafe extern "system" fn(usize, *const ClothingItemId, u8, usize, *const [u64; 4], *const [u64; 4]) -> u8;
    // SAFETY: verified `FUN_1419e4e60` (`param_3 = 1` equips immediately on ped).
    unsafe { game::<EquipFn>(base, CLOTHING_EQUIP)(ped, item_id, 1, 0, &zero_ok, &zero_fail) != 0 }
}

fn clothing_label_by_hash(hash: u32, is_outfit: bool) -> String {
    let cat = feed::clothing();
    let list = if is_outfit { &cat.outfits } else { &cat.items };
    list.iter()
        .find(|e| e.hash == hash)
        .or_else(|| cat.outfits.iter().chain(cat.items.iter()).find(|e| e.hash == hash))
        .map(|e| e.name.clone())
        .unwrap_or_else(|| format!("{hash:#010x}"))
}

extern "system" fn on_clothing_streamed(item_id_ptr: *const ClothingItemId) {
    let _ = std::panic::catch_unwind(|| {
        if item_id_ptr.is_null() {
            return;
        }
        let base = BASE.load(Relaxed);
        if base == 0 {
            return;
        }
        let ped = peek(base + PLAYER_PED, 8).unwrap_or(0) as usize;
        if ped == 0 {
            return;
        }
        let item_id = unsafe { *item_id_ptr };
        let label = clothing_label_by_hash(item_id.0[0], false);
        let ok = apply_clothing_id_now(base, ped, &item_id);
        let outcome = if ok { Outcome::Applied } else { Outcome::Refused };
        let msg = if ok {
            format!("Equipped {label} live on player.")
        } else {
            format!("Streamed {label}, but ped rejected equip (incompatible slot/character).")
        };
        feed::cheat_outcome(Cheat::EquipClothing { hash: item_id.0[0], is_outfit: false }, outcome, msg);
    });
}

extern "system" fn on_clothing_stream_failed(item_id_ptr: *const ClothingItemId) {
    let _ = std::panic::catch_unwind(|| {
        let hash = if item_id_ptr.is_null() { 0 } else { unsafe { (*item_id_ptr).0[0] } };
        let label = clothing_label_by_hash(hash, false);
        feed::cheat_outcome(
            Cheat::EquipClothing { hash, is_outfit: false },
            Outcome::Refused,
            format!("Could not stream clothing asset {label}."),
        );
    });
}

fn equip_clothing(base: usize, ped: usize, hash: u32, is_outfit: bool) -> Result<String, String> {
    if hash == 0 {
        return Err("Select an outfit or clothing item first.".to_owned());
    }
    let label = clothing_label_by_hash(hash, is_outfit);
    let bucket = current_ped_bucket(base, ped).ok_or("Could not determine current character clothing bucket.")?;
    let mut item_id = ClothingItemId([0; 3]);
    type BuildId = unsafe extern "system" fn(*mut ClothingItemId, u32, u32) -> *mut ClothingItemId;
    // SAFETY: `FUN_141a678a0` builds the 12-byte ClothingItemId for either an outfit or an item.
    unsafe { game::<BuildId>(base, CLOTHING_BUILD_ID)(&mut item_id, hash, u32::from(bucket)) };
    if item_id.0[0] == 0 {
        return Err(format!("{label} is not valid for this character."));
    }

    type IsLoaded = unsafe extern "system" fn(*const ClothingItemId) -> u8;
    let loaded = unsafe { game::<IsLoaded>(base, CLOTHING_IS_LOADED)(&item_id) } != 0;
    if loaded {
        if apply_clothing_id_now(base, ped, &item_id) {
            return Ok(format!("Equipped {label} live."));
        }
        return Err(format!("Game rejected {label} on this ped."));
    }

    // Stream asynchronously and apply immediately on completion.
    let on_ok = Closure {
        data: (&item_id as *const ClothingItemId).cast(),
        invoke: on_clothing_streamed as *const () as usize,
        manage: base + COPY_12_BYTES,
        finish: base + NOTHING,
    };
    let on_fail = Closure {
        data: (&item_id as *const ClothingItemId).cast(),
        invoke: on_clothing_stream_failed as *const () as usize,
        manage: base + COPY_12_BYTES,
        finish: base + NOTHING,
    };
    let mut out_id = ClothingItemId([0; 3]);
    let zero_ctx = [0u64; 2];
    type StreamAsync = unsafe extern "system" fn(*mut ClothingItemId, *const ClothingItemId, u32, *const [u64; 2], *const Closure, *const Closure);
    unsafe { game::<StreamAsync>(base, CLOTHING_STREAM_ASYNC)(&mut out_id, &item_id, 6, &zero_ctx, &on_ok, &on_fail) };
    if out_id.0[0] == 0 {
        return Err(format!("Game could not queue streaming for {label}."));
    }
    Ok(format!("Streaming & equipping {label}..."))
}

fn remove_clothing(base: usize, ped: usize, hash: u32, is_outfit: bool) -> Result<String, String> {
    if hash == 0 {
        return Err("Select an outfit or clothing item to remove.".to_owned());
    }
    let label = clothing_label_by_hash(hash, is_outfit);
    let ped_id = peek(ped + ENTITY_ID, 4).ok_or("Player ped id unreadable.")? as u32;
    if is_outfit {
        type RemoveOutfit = unsafe extern "system" fn(u32, u32);
        unsafe { game::<RemoveOutfit>(base, CLOTHING_REMOVE_OUTFIT)(ped_id, hash) };
        Ok(format!("Removed outfit {label}."))
    } else {
        type RemoveItem = unsafe extern "system" fn(u32, u32, u32);
        unsafe { game::<RemoveItem>(base, CLOTHING_REMOVE_ITEM)(ped_id, hash, 0) };
        Ok(format!("Removed {label}."))
    }
}

// ---------------------------------------------------------------------------
// Live Dynamic Catalog Discovery (Vehicles, Weathers, Wardrobe)
// ---------------------------------------------------------------------------

fn refresh_all_catalogs(base: usize, manual: bool) -> String {
    let veh_count = refresh_vehicle_catalog(base);
    let ped_count = refresh_ped_catalog(base);
    let weap_count = refresh_weapon_catalog(base);
    let weather_count = refresh_weather_catalog(base);
    let (outfit_count, item_count) = refresh_clothing_catalog(base);
    if veh_count > FALLBACK_VEHICLES.len() && weap_count > 0 && weather_count > 0 && (outfit_count > 0 || item_count > 0 || manual) {
        CATALOGS_LOADED.store(true, Relaxed);
        sync_ticking();
    }
    tracing::info!(veh_count, ped_count, weap_count, weather_count, outfit_count, item_count, "title cheats: refreshed live catalogs");
    format!("Loaded {veh_count} vehicles, {ped_count} NPCs, {weap_count} weapons, {weather_count} weathers, {outfit_count} outfits, {item_count} clothing items.")
}

/// Verified `CPedModelInfo + 0x264` species hash for human peds (`JOAAT("SPECIES_human")`,
/// `-0x958f98a`, verified in `FUN_144ead9f0` and `FUN_145b56080`). Any other non-zero species
/// hash marks an animal / non-human ped (`JOAAT("SPECIES_<animal>")`, e.g. `0x43f8c23f` = `SPECIES_deer`).
const PED_SPECIES_HUMAN: u32 = 0xf6a7_0676;

/// Known RAGE / GTA / wildlife animal species tokens hashed as `SPECIES_<key>` (and `<key>` / `a_c_<key>`)
/// to resolve `CPedModelInfo + 0x264` species hashes into human-readable animal names.
const KNOWN_PED_SPECIES: &[(&str, &str)] = &[
    // Reptiles & Amphibians
    ("alligator", "Alligator"),
    ("american_alligator", "American Alligator"),
    ("alligator_small", "Small Alligator"),
    ("alligator_baby", "Baby Alligator"),
    ("gator", "Alligator"),
    ("crocodile", "Crocodile"),
    ("american_crocodile", "American Crocodile"),
    ("caiman", "Caiman"),
    ("iguana", "Iguana"),
    ("green_iguana", "Green Iguana"),
    ("lizard", "Lizard"),
    ("gecko", "Gecko"),
    ("anole", "Anole"),
    ("chameleon", "Chameleon"),
    ("tegu", "Tegu"),
    ("monitor", "Monitor Lizard"),
    ("skink", "Skink"),
    ("snake", "Snake"),
    ("python", "Python"),
    ("burmese_python", "Burmese Python"),
    ("rattlesnake", "Rattlesnake"),
    ("cottonmouth", "Cottonmouth"),
    ("water_moccasin", "Water Moccasin"),
    ("coral_snake", "Coral Snake"),
    ("viper", "Viper"),
    ("boa", "Boa"),
    ("turtle", "Turtle"),
    ("sea_turtle", "Sea Turtle"),
    ("snapping_turtle", "Snapping Turtle"),
    ("softshell_turtle", "Softshell Turtle"),
    ("box_turtle", "Box Turtle"),
    ("terrapin", "Terrapin"),
    ("tortoise", "Tortoise"),
    ("gopher_tortoise", "Gopher Tortoise"),
    ("frog", "Frog"),
    ("tree_frog", "Tree Frog"),
    ("bullfrog", "Bullfrog"),
    ("toad", "Toad"),
    ("cane_toad", "Cane Toad"),
    ("salamander", "Salamander"),
    ("newt", "Newt"),
    // Land Mammals & Wildlife
    ("deer", "Deer"),
    ("whitetail_deer", "Whitetail Deer"),
    ("key_deer", "Key Deer"),
    ("buck", "Buck"),
    ("doe", "Doe"),
    ("fawn", "Fawn"),
    ("stag", "Stag"),
    ("elk", "Elk"),
    ("moose", "Moose"),
    ("boar", "Boar"),
    ("wild_boar", "Wild Boar"),
    ("hog", "Wild Hog"),
    ("feral_hog", "Feral Hog"),
    ("panther", "Panther"),
    ("florida_panther", "Florida Panther"),
    ("cougar", "Cougar"),
    ("puma", "Puma"),
    ("mountain_lion", "Mountain Lion"),
    ("mtlion", "Mountain Lion"),
    ("bobcat", "Bobcat"),
    ("lynx", "Lynx"),
    ("bear", "Bear"),
    ("black_bear", "Black Bear"),
    ("florida_black_bear", "Florida Black Bear"),
    ("grizzly", "Grizzly Bear"),
    ("grizzly_bear", "Grizzly Bear"),
    ("coyote", "Coyote"),
    ("fox", "Fox"),
    ("gray_fox", "Gray Fox"),
    ("grey_fox", "Grey Fox"),
    ("red_fox", "Red Fox"),
    ("wolf", "Wolf"),
    ("raccoon", "Raccoon"),
    ("opossum", "Opossum"),
    ("possum", "Opossum"),
    ("skunk", "Skunk"),
    ("armadillo", "Armadillo"),
    ("otter", "Otter"),
    ("river_otter", "River Otter"),
    ("beaver", "Beaver"),
    ("badger", "Badger"),
    ("mink", "Mink"),
    ("weasel", "Weasel"),
    ("ferret", "Ferret"),
    ("muskrat", "Muskrat"),
    ("nutria", "Nutria"),
    ("porcupine", "Porcupine"),
    ("squirrel", "Squirrel"),
    ("gray_squirrel", "Gray Squirrel"),
    ("fox_squirrel", "Fox Squirrel"),
    ("chipmunk", "Chipmunk"),
    ("rabbit", "Rabbit"),
    ("marsh_rabbit", "Marsh Rabbit"),
    ("cottontail", "Cottontail Rabbit"),
    ("hare", "Hare"),
    ("rat", "Rat"),
    ("mouse", "Mouse"),
    ("bat", "Bat"),
    ("fruit_bat", "Fruit Bat"),
    ("monkey", "Monkey"),
    ("rhesus", "Rhesus Monkey"),
    ("chimp", "Chimpanzee"),
    ("chimpanzee", "Chimpanzee"),
    ("gorilla", "Gorilla"),
    ("baboon", "Baboon"),
    ("capybara", "Capybara"),
    ("bison", "Bison"),
    ("buffalo", "Buffalo"),
    ("pronghorn", "Pronghorn"),
    ("antelope", "Antelope"),
    ("lion", "Lion"),
    ("tiger", "Tiger"),
    ("leopard", "Leopard"),
    ("jaguar", "Jaguar"),
    ("elephant", "Elephant"),
    ("hippo", "Hippo"),
    ("rhino", "Rhino"),
    ("zebra", "Zebra"),
    ("giraffe", "Giraffe"),
    // Domestic & Farm Animals
    ("dog", "Dog"),
    ("dog_small", "Small Dog"),
    ("dog_medium", "Medium Dog"),
    ("dog_large", "Large Dog"),
    ("canine", "Dog"),
    ("chop", "Chop"),
    ("shepherd", "Shepherd"),
    ("german_shepherd", "German Shepherd"),
    ("retriever", "Retriever"),
    ("golden_retriever", "Golden Retriever"),
    ("labrador", "Labrador"),
    ("rottweiler", "Rottweiler"),
    ("husky", "Husky"),
    ("pug", "Pug"),
    ("poodle", "Poodle"),
    ("chihuahua", "Chihuahua"),
    ("bulldog", "Bulldog"),
    ("french_bulldog", "French Bulldog"),
    ("pitbull", "Pitbull"),
    ("terrier", "Terrier"),
    ("westy", "Westie"),
    ("beagle", "Beagle"),
    ("dalmatian", "Dalmatian"),
    ("doberman", "Doberman"),
    ("boxer", "Boxer"),
    ("corgi", "Corgi"),
    ("dachshund", "Dachshund"),
    ("hound", "Hound"),
    ("bloodhound", "Bloodhound"),
    ("pomeranian", "Pomeranian"),
    ("shiba", "Shiba Inu"),
    ("cat", "Cat"),
    ("feline", "Cat"),
    ("kitten", "Kitten"),
    ("horse", "Horse"),
    ("equine", "Horse"),
    ("pony", "Pony"),
    ("mule", "Mule"),
    ("donkey", "Donkey"),
    ("cow", "Cow"),
    ("cattle", "Cow"),
    ("bull", "Bull"),
    ("ox", "Ox"),
    ("calf", "Calf"),
    ("pig", "Pig"),
    ("goat", "Goat"),
    ("sheep", "Sheep"),
    ("ram", "Ram"),
    ("lamb", "Lamb"),
    ("llama", "Llama"),
    ("alpaca", "Alpaca"),
    ("chicken", "Chicken"),
    ("hen", "Hen"),
    ("rooster", "Rooster"),
    ("turkey", "Turkey"),
    ("wild_turkey", "Wild Turkey"),
    ("peacock", "Peacock"),
    ("peafowl", "Peafowl"),
    // Marine & Aquatic Life
    ("shark", "Shark"),
    ("shark_hammerhead", "Hammerhead Shark"),
    ("sharkhammer", "Hammerhead Shark"),
    ("hammerhead", "Hammerhead Shark"),
    ("hammerhead_shark", "Hammerhead Shark"),
    ("shark_tiger", "Tiger Shark"),
    ("sharktiger", "Tiger Shark"),
    ("tiger_shark", "Tiger Shark"),
    ("bull_shark", "Bull Shark"),
    ("great_white", "Great White Shark"),
    ("white_shark", "Great White Shark"),
    ("reef_shark", "Reef Shark"),
    ("nurse_shark", "Nurse Shark"),
    ("lemon_shark", "Lemon Shark"),
    ("whale_shark", "Whale Shark"),
    ("dolphin", "Dolphin"),
    ("bottlenose_dolphin", "Bottlenose Dolphin"),
    ("porpoise", "Porpoise"),
    ("whale", "Whale"),
    ("humpback", "Humpback Whale"),
    ("humpback_whale", "Humpback Whale"),
    ("killerwhale", "Orca"),
    ("killer_whale", "Orca"),
    ("orca", "Orca"),
    ("manatee", "Manatee"),
    ("seal", "Seal"),
    ("sea_lion", "Sea Lion"),
    ("stingray", "Stingray"),
    ("manta_ray", "Manta Ray"),
    ("eagle_ray", "Eagle Ray"),
    ("ray", "Ray"),
    ("fish", "Fish"),
    ("tropical_fish", "Tropical Fish"),
    ("reef_fish", "Reef Fish"),
    ("bass", "Bass"),
    ("tarpon", "Tarpon"),
    ("marlin", "Marlin"),
    ("sailfish", "Sailfish"),
    ("swordfish", "Swordfish"),
    ("tuna", "Tuna"),
    ("snapper", "Snapper"),
    ("grouper", "Grouper"),
    ("barracuda", "Barracuda"),
    ("mahi_mahi", "Mahi Mahi"),
    ("snook", "Snook"),
    ("redfish", "Redfish"),
    ("catfish", "Catfish"),
    ("gar", "Gar"),
    ("trout", "Trout"),
    ("salmon", "Salmon"),
    ("carp", "Carp"),
    ("koi", "Koi"),
    ("eel", "Eel"),
    ("moray_eel", "Moray Eel"),
    ("octopus", "Octopus"),
    ("squid", "Squid"),
    ("jellyfish", "Jellyfish"),
    ("starfish", "Starfish"),
    ("seahorse", "Seahorse"),
    ("crab", "Crab"),
    ("blue_crab", "Blue Crab"),
    ("hermit_crab", "Hermit Crab"),
    ("horseshoe_crab", "Horseshoe Crab"),
    ("lobster", "Lobster"),
    ("shrimp", "Shrimp"),
    ("crayfish", "Crayfish"),
    ("crawfish", "Crawfish"),
    // Birds (Florida / Coastal / Raptors / Urban)
    ("bird", "Bird"),
    ("flamingo", "Flamingo"),
    ("pelican", "Pelican"),
    ("brown_pelican", "Brown Pelican"),
    ("white_pelican", "White Pelican"),
    ("seagull", "Seagull"),
    ("gull", "Seagull"),
    ("laughing_gull", "Laughing Gull"),
    ("heron", "Heron"),
    ("great_blue_heron", "Great Blue Heron"),
    ("blue_heron", "Blue Heron"),
    ("green_heron", "Green Heron"),
    ("night_heron", "Night Heron"),
    ("egret", "Egret"),
    ("great_egret", "Great Egret"),
    ("snowy_egret", "Snowy Egret"),
    ("cattle_egret", "Cattle Egret"),
    ("ibis", "Ibis"),
    ("white_ibis", "White Ibis"),
    ("spoonbill", "Spoonbill"),
    ("roseate_spoonbill", "Roseate Spoonbill"),
    ("stork", "Stork"),
    ("wood_stork", "Wood Stork"),
    ("crane", "Crane"),
    ("sandhill_crane", "Sandhill Crane"),
    ("cormorant", "Cormorant"),
    ("anhinga", "Anhinga"),
    ("osprey", "Osprey"),
    ("hawk", "Hawk"),
    ("chickenhawk", "Chicken Hawk"),
    ("red_tailed_hawk", "Red-Tailed Hawk"),
    ("eagle", "Eagle"),
    ("bald_eagle", "Bald Eagle"),
    ("falcon", "Falcon"),
    ("peregrine_falcon", "Peregrine Falcon"),
    ("kestrel", "Kestrel"),
    ("owl", "Owl"),
    ("barn_owl", "Barn Owl"),
    ("horned_owl", "Great Horned Owl"),
    ("burrowing_owl", "Burrowing Owl"),
    ("vulture", "Vulture"),
    ("turkey_vulture", "Turkey Vulture"),
    ("black_vulture", "Black Vulture"),
    ("buzzard", "Buzzard"),
    ("condor", "Condor"),
    ("crow", "Crow"),
    ("raven", "Raven"),
    ("magpie", "Magpie"),
    ("jay", "Jay"),
    ("blue_jay", "Blue Jay"),
    ("scrub_jay", "Scrub Jay"),
    ("cardinal", "Cardinal"),
    ("mockingbird", "Mockingbird"),
    ("robin", "Robin"),
    ("sparrow", "Sparrow"),
    ("finch", "Finch"),
    ("wren", "Wren"),
    ("swallow", "Swallow"),
    ("starling", "Starling"),
    ("grackle", "Grackle"),
    ("blackbird", "Blackbird"),
    ("oriole", "Oriole"),
    ("woodpecker", "Woodpecker"),
    ("hummingbird", "Hummingbird"),
    ("kingfisher", "Kingfisher"),
    ("pigeon", "Pigeon"),
    ("dove", "Dove"),
    ("mourning_dove", "Mourning Dove"),
    ("parrot", "Parrot"),
    ("macaw", "Macaw"),
    ("parakeet", "Parakeet"),
    ("cockatoo", "Cockatoo"),
    ("toucan", "Toucan"),
    ("duck", "Duck"),
    ("mallard", "Mallard Duck"),
    ("muscovy_duck", "Muscovy Duck"),
    ("goose", "Goose"),
    ("canada_goose", "Canada Goose"),
    ("swan", "Swan"),
    ("loon", "Loon"),
    ("coot", "Coot"),
    ("moorhen", "Moorhen"),
    ("plover", "Plover"),
    ("sandpiper", "Sandpiper"),
    ("skimmer", "Black Skimmer"),
    ("tern", "Tern"),
    ("frigatebird", "Frigatebird"),
    ("albatross", "Albatross"),
    ("pheasant", "Pheasant"),
    ("quail", "Quail"),
    ("grouse", "Grouse"),
    ("ostrich", "Ostrich"),
    ("emu", "Emu"),
    // Insects & Small Critters
    ("butterfly", "Butterfly"),
    ("moth", "Moth"),
    ("dragonfly", "Dragonfly"),
    ("bee", "Bee"),
    ("wasp", "Wasp"),
    ("beetle", "Beetle"),
    ("spider", "Spider"),
    ("scorpion", "Scorpion"),
    ("cockroach", "Cockroach"),
    ("roach", "Cockroach"),
    ("crab_spider", "Crab Spider"),
];

fn known_ped_species_label(hash: u32) -> Option<&'static str> {
    static MAP: OnceLock<HashMap<u32, &'static str>> = OnceLock::new();
    let map = MAP.get_or_init(|| {
        let mut m = HashMap::with_capacity(KNOWN_PED_SPECIES.len() * 3);
        for &(key, label) in KNOWN_PED_SPECIES {
            m.insert(joaat(&format!("SPECIES_{key}")), label);
            m.entry(joaat(key)).or_insert(label);
            m.entry(joaat(&format!("a_c_{key}"))).or_insert(label);
        }
        m
    });
    map.get(&hash).copied()
}

/// Classifies a ped model using its resolved name/role text plus verified
/// `CPedModelInfo` species (`+0x264`) and gender (`+0x294` bit 2) fields.
fn classify_ped_category(raw_name: &str, species_hash: u32, is_female: bool) -> &'static str {
    let lower = raw_name.to_ascii_lowercase();
    let is_animal = species_hash != 0 && species_hash != PED_SPECIES_HUMAN;
    if is_animal
        || lower.starts_with("a_c_")
        || lower.contains("dog")
        || lower.contains("cat_")
        || lower.contains("gator")
        || lower.contains("alligator")
        || lower.contains("shark")
        || lower.contains("deer")
        || lower.contains("bird")
        || lower.contains("fish")
        || lower.contains("boar")
        || lower.contains("coyote")
        || lower.contains("dolphin")
        || lower.contains("iguana")
        || lower.contains("flamingo")
        || lower.contains("pelican")
        || lower.contains("horse")
        || lower.contains("animal")
        || lower.contains("wildlife")
    {
        return "Animals";
    }
    if lower.starts_with("ig_")
        || lower.starts_with("cs_")
        || lower.starts_with("csb_")
        || lower.starts_with("player_")
        || lower.contains("jason")
        || lower.contains("lucia")
    {
        return "Story";
    }
    if lower.contains("cop")
        || lower.contains("police")
        || lower.contains("swat")
        || lower.contains("sheriff")
        || lower.contains("ranger")
        || lower.contains("fib")
        || lower.contains("army")
        || lower.contains("marine")
        || lower.contains("security")
        || lower.contains("paramedic")
        || lower.contains("medic")
        || lower.contains("fireman")
        || lower.contains("fire_")
        || lower.contains("coastguard")
        || lower.contains("lifeguard")
        || lower.contains("law")
    {
        return "Law & Emergency";
    }
    if lower.starts_with("g_m_")
        || lower.starts_with("g_f_")
        || lower.contains("gang")
        || lower.contains("cartel")
        || lower.contains("biker")
        || lower.contains("mafia")
        || lower.contains("thug")
    {
        return "Gangs";
    }
    if lower.starts_with("s_m_")
        || lower.starts_with("s_f_")
        || lower.contains("worker")
        || lower.contains("dock")
        || lower.contains("mech")
        || lower.contains("pilot")
        || lower.contains("bar")
        || lower.contains("waiter")
        || lower.contains("doctor")
        || lower.contains("nurse")
        || lower.contains("chef")
        || lower.contains("guard")
    {
        return "Service";
    }
    if is_female || lower.starts_with("a_f_") || lower.starts_with("u_f_") || lower.contains("_f_") {
        return "Female";
    }
    if species_hash == PED_SPECIES_HUMAN || lower.starts_with("a_m_") || lower.starts_with("u_m_") || lower.contains("_m_") {
        return "Male";
    }
    "NPCs"
}

fn format_ped_display_name(raw: &str) -> String {
    let trimmed = raw.trim();
    let stripped = trimmed
        .strip_prefix("a_m_y_")
        .or_else(|| trimmed.strip_prefix("a_m_m_"))
        .or_else(|| trimmed.strip_prefix("a_m_o_"))
        .or_else(|| trimmed.strip_prefix("a_f_y_"))
        .or_else(|| trimmed.strip_prefix("a_f_m_"))
        .or_else(|| trimmed.strip_prefix("a_f_o_"))
        .or_else(|| trimmed.strip_prefix("s_m_y_"))
        .or_else(|| trimmed.strip_prefix("s_m_m_"))
        .or_else(|| trimmed.strip_prefix("s_f_y_"))
        .or_else(|| trimmed.strip_prefix("s_f_m_"))
        .or_else(|| trimmed.strip_prefix("g_m_y_"))
        .or_else(|| trimmed.strip_prefix("g_m_m_"))
        .or_else(|| trimmed.strip_prefix("g_f_y_"))
        .or_else(|| trimmed.strip_prefix("u_m_y_"))
        .or_else(|| trimmed.strip_prefix("u_m_m_"))
        .or_else(|| trimmed.strip_prefix("u_f_y_"))
        .or_else(|| trimmed.strip_prefix("u_f_m_"))
        .or_else(|| trimmed.strip_prefix("a_c_"))
        .or_else(|| trimmed.strip_prefix("ig_"))
        .or_else(|| trimmed.strip_prefix("csb_"))
        .or_else(|| trimmed.strip_prefix("cs_"))
        .or_else(|| trimmed.strip_prefix("PED_TYPE_"))
        .or_else(|| trimmed.strip_prefix("PED_"))
        .or_else(|| trimmed.strip_prefix("SPECIES_"))
        .or_else(|| trimmed.strip_prefix("species_"))
        .or_else(|| trimmed.strip_prefix("REL_"))
        .unwrap_or(trimmed);
    let nice = title_case_identifier(stripped);
    if nice.is_empty() {
        trimmed.to_owned()
    } else {
        nice
    }
}

/// Scans the live `CModelInfo` hash bucket table (`DAT_1476d5cd4` / `DAT_1476d5cd0`)
/// for every registered ped model (`(*(u8*)(info + 0x99) & 7) == 6`).
fn refresh_ped_catalog(base: usize) -> usize {
    let bucket_count = (peek(base + MODEL_HASH_BUCKET_COUNT, 4).unwrap_or(0) as usize).min(65536);
    if bucket_count == 0 {
        return 0;
    }
    type GetBaseInfo = unsafe extern "system" fn(u32) -> usize;
    type FindOutfitEntry = unsafe extern "system" fn(u32, u32) -> usize;
    type FindObf = unsafe extern "system" fn(u32) -> usize;
    type FindNs = unsafe extern "system" fn(u32, u32) -> usize;
    let ns_ready = peek(base + AT_HASH_NS_TABLES, 8).is_some_and(|v| v != 0)
        && peek(base + AT_HASH_NS_INFO, 8).is_some_and(|v| v != 0);
    let item_db = ItemDbIndex::load(base);

    struct RawPedInfo {
        hash: u64,
        idx: u32,
        personality: u32,
        archetype: u32,
        voice_group: u32,
        species: u32,
        first_outfit: u32,
        is_female: bool,
    }

    let mut seen = HashSet::new();
    let mut raw_peds: Vec<RawPedInfo> = Vec::new();
    let mut needed_hashes: HashSet<u32> = HashSet::new();

    for b in 0..bucket_count {
        let bucket = base + MODEL_HASH_BUCKETS_BASE + b * 0x58;
        let count = (peek(bucket + 0x0c, 4).unwrap_or(0) as usize).min(4096);
        if count == 0 {
            continue;
        }
        let hashes_ptr = peek(bucket + 0x10, 8).unwrap_or(0) as usize;
        let indices_ptr = peek(bucket + 0x20, 8).unwrap_or(0) as usize;
        if hashes_ptr == 0 || indices_ptr == 0 {
            continue;
        }
        let Some(raw_hashes) = read(hashes_ptr, count * 8) else { continue };
        let Some(raw_indices) = read(indices_ptr, count * 4) else { continue };
        for i in 0..count {
            let hash = u64::from_le_bytes(raw_hashes[i * 8..i * 8 + 8].try_into().unwrap_or_default());
            if hash == 0 || !seen.insert(hash) {
                continue;
            }
            let idx = u32::from_le_bytes(raw_indices[i * 4..i * 4 + 4].try_into().unwrap_or_default()) & NO_MODEL;
            if idx == NO_MODEL {
                continue;
            }
            // SAFETY: verified `MODEL_GET_BASE_INFO` (`0x144e929d0`).
            let info = unsafe { game::<GetBaseInfo>(base, MODEL_GET_BASE_INFO)(idx) };
            if info == 0 {
                continue;
            }
            let model_type = peek(info + 0x99, 1).map_or(0, |v| (v as u8) & 7);
            if model_type != 6 {
                continue;
            }
            // Verified `CPedModelInfo` fields from `FUN_140b4aad0`, `FUN_140b4aee0`, `FUN_141d6fce0`, `FUN_145b56080`:
            // - `+0x218`: personality / relationship hash
            // - `+0x21c`: archetype / outfit-pool key hash
            // - `+0x234`: ped type / voice-group hash
            // - `+0x264`: species hash (`0xf6a7_0676` = Human, else Animal/Creature)
            // - `+0x294` bit 2: `is_male` (copied to `comp12 + 0x2b` bit 3 in `FUN_140b4aad0`/`FUN_140b4aee0`;
            //   `0` = female, `1` = male — verified via `FUN_142772770` & `FUN_142777b70`)
            let personality = peek(info + 0x218, 4).unwrap_or(0) as u32;
            let archetype = peek(info + 0x21c, 4).unwrap_or(0) as u32;
            let voice_group = peek(info + 0x234, 4).unwrap_or(0) as u32;
            let species = peek(info + 0x264, 4).unwrap_or(0) as u32;
            let is_female = peek(info + 0x294, 1).is_some_and(|v| (v & 4) == 0);
            let outfit_entry = unsafe { game::<FindOutfitEntry>(base, PED_FIND_OUTFIT_ENTRY)(idx, 0) };
            let first_outfit = if outfit_entry != 0 {
                peek(outfit_entry, 4).unwrap_or(0) as u32
            } else {
                0
            };

            for h in [archetype, personality, voice_group, species, first_outfit, hash as u32, (hash >> 32) as u32] {
                if h != 0 {
                    needed_hashes.insert(h);
                }
            }
            raw_peds.push(RawPedInfo {
                hash,
                idx,
                personality,
                archetype,
                voice_group,
                species,
                first_outfit,
                is_female,
            });
        }
    }

    // Harvest matching 32-bit identifier names from `.rdata` once for any unresolved ped hashes.
    let harvested = harvest_image_identifiers(base, &needed_hashes);
    let mut name_cache: HashMap<u32, Option<String>> = HashMap::with_capacity(needed_hashes.len());
    let mut resolve_h32 = |h: u32| -> Option<String> {
        if h == 0 {
            return None;
        }
        if let Some(hit) = name_cache.get(&h) {
            return hit.clone();
        }
        let resolved = item_db
            .display_name(base, h)
            .or_else(|| localized_string(base, h))
            .or_else(|| {
                let obf = unsafe { game::<FindObf>(base, PAR_FIND_OBF_NAME)(h) };
                decode_par_obf_name(obf)
            })
            .or_else(|| {
                if !ns_ready {
                    return None;
                }
                for ns in [0x00u32, 0x1e, 0x01] {
                    let ptr = unsafe { game::<FindNs>(base, AT_HASH_NS_FIND)(ns, h) };
                    if let Some(s) = read_cstr(ptr, 96) {
                        return Some(s);
                    }
                }
                None
            })
            .or_else(|| harvested.get(&h).cloned());
        name_cache.insert(h, resolved.clone());
        resolved
    };

    let mut out: Vec<PedEntry> = Vec::with_capacity(raw_peds.len());
    let mut named_count = 0usize;
    let mut samples: Vec<String> = Vec::new();
    let mut unknown_species: HashSet<u32> = HashSet::new();
    for rp in raw_peds {
        let arch_s = resolve_h32(rp.archetype);
        let hlo_s = resolve_h32(rp.hash as u32);
        let hhi_s = resolve_h32((rp.hash >> 32) as u32);
        let outfit_s = resolve_h32(rp.first_outfit);
        let voice_s = resolve_h32(rp.voice_group);
        let pers_s = resolve_h32(rp.personality);
        let spec_s = (rp.species != 0 && rp.species != PED_SPECIES_HUMAN)
            .then(|| known_ped_species_label(rp.species).map(str::to_owned).or_else(|| resolve_h32(rp.species)))
            .flatten();
        if rp.species != 0 && rp.species != PED_SPECIES_HUMAN && spec_s.is_none() {
            unknown_species.insert(rp.species);
        }

        // Combine all resolved tokens so classification sees personality/voice/species hints too.
        let mut class_hint = String::new();
        for s in [&arch_s, &hlo_s, &hhi_s, &spec_s, &outfit_s, &voice_s, &pers_s].into_iter().flatten() {
            if !class_hint.is_empty() {
                class_hint.push(' ');
            }
            class_hint.push_str(s);
        }
        let category = classify_ped_category(&class_hint, rp.species, rp.is_female).to_owned();

        let primary = arch_s
            .or(hlo_s)
            .or(hhi_s)
            .or(spec_s)
            .or(outfit_s)
            .or(voice_s)
            .or(pers_s);
        let name = match primary {
            Some(ref raw) if !raw.is_empty() => {
                named_count += 1;
                format_ped_display_name(raw)
            }
            _ => {
                let kind = if rp.species != 0 && rp.species != PED_SPECIES_HUMAN {
                    "Animal"
                } else if rp.is_female {
                    "Female"
                } else {
                    "Male"
                };
                format!("{kind} Ped #{} ({:#010x})", rp.idx, rp.hash as u32)
            }
        };

        if samples.len() < 8 {
            samples.push(format!(
                "{:#x}={name:?}[{category}] (f={} arch={:#x} pers={:#x} voice={:#x} spec={:#x} out={:#x})",
                rp.hash, rp.is_female, rp.archetype, rp.personality, rp.voice_group, rp.species, rp.first_outfit
            ));
        }
        out.push(PedEntry {
            hash: rp.hash,
            name,
            category,
        });
    }

    // Disambiguate duplicate display names cleanly and sort named entries first.
    let mut totals: HashMap<(String, String), usize> = HashMap::new();
    for e in &out {
        *totals.entry((e.category.to_ascii_lowercase(), e.name.to_ascii_lowercase())).or_insert(0) += 1;
    }
    let mut dup_seen: HashMap<(String, String), usize> = HashMap::new();
    for e in out.iter_mut() {
        let key = (e.category.to_ascii_lowercase(), e.name.to_ascii_lowercase());
        if totals.get(&key).copied().unwrap_or(0) > 1 {
            let n = dup_seen.entry(key).or_insert(0);
            *n += 1;
            if *n > 1 {
                e.name = format!("{} ({n})", e.name);
            }
        }
    }
    out.sort_by(|a, b| {
        let a_fb = a.name.contains("Ped #");
        let b_fb = b.name.contains("Ped #");
        a_fb.cmp(&b_fb)
            .then_with(|| a.category.cmp(&b.category))
            .then_with(|| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase()))
    });

    let unknown_spec_log: Vec<String> = unknown_species.iter().take(16).map(|h| format!("{h:#010x}")).collect();
    tracing::info!(
        bucket_count,
        ped_count = out.len(),
        named_count,
        harvested = harvested.len(),
        unknown_species_count = unknown_species.len(),
        unknown_species = %unknown_spec_log.join(", "),
        samples = %samples.join(" | "),
        "title cheats: ped model catalog scan"
    );
    let len = out.len();
    feed::publish_peds(out);
    len
}

/// Spawns an NPC ped 3.5 m ahead of the player on the ground facing the player,
/// using the game's verified script NPC creation path (`PED_CREATION_DESC_INIT`
/// -> `PED_SPAWN_NPC_ENTITY` with `isPlayer = 0` -> `PED_ADD_TO_WORLD`), which
/// allocates from the NPC ped pool instead of the 1-slot local `CPlayerInfo` pool.
fn spawn_ped_by_hash(base: usize, ped: usize, hash: u64) -> Result<String, String> {
    if hash == 0 {
        return Err("Select an NPC ped model first.".to_owned());
    }
    type Lookup = unsafe extern "system" fn(u64, *mut u32, u8) -> usize;
    let mut index = NO_MODEL;
    let info = unsafe { game::<Lookup>(base, MODEL_LOOKUP)(hash, &mut index, 0) };
    let model_idx = index & NO_MODEL;
    if model_idx == NO_MODEL || info == 0 {
        return Err(format!("Ped model {hash:#018x} is not registered right now."));
    }
    if peek(info + 0x99, 1).map_or(0, |v| (v as u8) & 7) != 6 {
        return Err("Selected model is not a ped model.".to_owned());
    }

    // Stream the base ped model synchronously (just like vehicles).
    let mut stream_req = [0u8; 16];
    type ReqLoad = unsafe extern "system" fn(*mut u8, u32);
    type IsLoaded = unsafe extern "system" fn(*const u8) -> u8;
    type ReleaseReq = unsafe extern "system" fn(*mut u8);
    unsafe { game::<ReqLoad>(base, STREAMING_REQUEST_LOAD)(stream_req.as_mut_ptr(), model_idx) };
    let loaded = unsafe { game::<IsLoaded>(base, STREAMING_IS_LOADED)(stream_req.as_ptr()) } != 0;
    if !loaded {
        unsafe { game::<ReleaseReq>(base, STREAMING_RELEASE_REQ)(stream_req.as_mut_ptr()) };
        return Err("Ped model is still streaming in — click Spawn again in a moment.".to_owned());
    }

    // Resolve default outfit variation & stream it.
    #[repr(C, align(8))]
    struct OutfitId([u32; 3]);
    let mut outfit_id = OutfitId([0; 3]);
    type DefaultOutfit = unsafe extern "system" fn(*mut OutfitId, u32, u32) -> *mut OutfitId;
    type FindOutfitEntry = unsafe extern "system" fn(u32, u32) -> usize;
    type ResolveOutfit = unsafe extern "system" fn(*mut OutfitId, u32, u32) -> *mut OutfitId;
    type StreamOutfitReq = unsafe extern "system" fn(*mut u8, u32, *mut OutfitId, u8) -> *mut u8;
    type ReleaseOutfitReq = unsafe extern "system" fn(*mut u8);

    unsafe { game::<DefaultOutfit>(base, PED_DEFAULT_OUTFIT_ID)(&mut outfit_id, model_idx, 0) };
    let outfit_entry = unsafe { game::<FindOutfitEntry>(base, PED_FIND_OUTFIT_ENTRY)(model_idx, 0) };
    if outfit_entry != 0
        && let Some(first_hash) = peek(outfit_entry, 4).filter(|&v| v != 0)
    {
        let mut resolved = OutfitId([0; 3]);
        unsafe { game::<ResolveOutfit>(base, PED_RESOLVE_OUTFIT_ID)(&mut resolved, model_idx, first_hash as u32) };
        outfit_id = resolved;
    }
    let mut outfit_req = [0u8; 32];
    unsafe { game::<StreamOutfitReq>(base, PED_STREAM_OUTFIT_REQ)(outfit_req.as_mut_ptr(), model_idx, &mut outfit_id, 1) };

    // Compute grounded spawn transform 3.5 m in front of player, facing the player.
    let mut player_pos = [0.0f32; 4];
    type GetPos = unsafe extern "system" fn(*mut [f32; 4]);
    unsafe { game::<GetPos>(base, PLAYER_WORLD_POS)(&mut player_pos) };

    let mut fx = peek(ped + 0x50, 4).map_or(0.0, |v| f32::from_bits(v as u32));
    let mut fy = peek(ped + 0x54, 4).map_or(1.0, |v| f32::from_bits(v as u32));
    let len = (fx * fx + fy * fy).sqrt();
    if len > 1e-4 {
        fx /= len;
        fy /= len;
    } else {
        fx = 0.0;
        fy = 1.0;
    }
    let spawn_x = player_pos[0] + fx * 3.5;
    let spawn_y = player_pos[1] + fy * 3.5;
    type GroundZ = unsafe extern "system" fn(f32, f32) -> f32;
    let ground_z = unsafe { game::<GroundZ>(base, GET_GROUND_Z)(spawn_x, spawn_y) };
    let bbox_min_z = peek(info + 0x38, 4)
        .map(|v| f32::from_bits(v as u32))
        .filter(|z| z.is_finite() && (-3.0..=0.5).contains(z))
        .unwrap_or(-1.0);
    let spawn_z = if ground_z.is_finite() && (ground_z - player_pos[2]).abs() < 25.0 {
        ground_z - bbox_min_z + 0.05
    } else {
        player_pos[2] - bbox_min_z + 0.15
    };

    // Facing back toward the player (`npc_fwd = (-fx, -fy, 0)`, `npc_right = (-fy, fx, 0)`).
    #[repr(C, align(16))]
    struct Mat44([f32; 16]);
    let xform = Mat44([
        -fy, fx, 0.0, 0.0, // Right
        -fx, -fy, 0.0, 0.0, // Forward
        0.0, 0.0, 1.0, 0.0, // Up
        spawn_x, spawn_y, spawn_z, 0.0, // Position
    ]);

    // Build `CPedCreationDesc` (`0x170` bytes) via `PED_CREATION_DESC_INIT` (`FUN_1409ac2e0`),
    // matching `CREATE_PED_INSIDE_VEHICLE` (`FUN_144c0cc00`) with `isPlayer = 0` (`desc + 0x09 & 3 == 0`)
    // and `desc + 0xf0 == 0` so `FUN_140dc3fb0` allocates an autonomous NPC cleanly.
    #[repr(C, align(16))]
    struct PedCreationDesc([u8; 0x180]);
    let mut desc = PedCreationDesc([0u8; 0x180]);
    type InitDesc = unsafe extern "system" fn(*mut u8, *const u32, *const Mat44) -> *mut u8;
    type SpawnNpc = unsafe extern "system" fn(*mut u8) -> usize;
    type AddToWorld = unsafe extern "system" fn(usize, u32, u32);
    // SAFETY: verified `PED_CREATION_DESC_INIT` (`0x1409ac2e0`), `PED_SPAWN_NPC_ENTITY` (`0x143b6a750`),
    // and `PED_ADD_TO_WORLD` (`0x14128ac60`).
    unsafe {
        game::<InitDesc>(base, PED_CREATION_DESC_INIT)(desc.0.as_mut_ptr(), &model_idx, &xform);
        desc.0[0x00..0x02].copy_from_slice(&1u16.to_le_bytes());
        desc.0[0x04..0x08].copy_from_slice(&7u32.to_le_bytes());
        desc.0[0x08] = 6; // autonomous script NPC ped type
        desc.0[0x54..0x58].copy_from_slice(&outfit_id.0[0].to_le_bytes());
        desc.0[0x58..0x5c].copy_from_slice(&outfit_id.0[1].to_le_bytes());
        desc.0[0x5c..0x60].copy_from_slice(&outfit_id.0[2].to_le_bytes());
        desc.0[0x60] = 1;
        desc.0[0x64] = 1;
        desc.0[0x69] = 1;
    }
    let spawned = unsafe { game::<SpawnNpc>(base, PED_SPAWN_NPC_ENTITY)(desc.0.as_mut_ptr()) };
    unsafe {
        game::<ReleaseOutfitReq>(base, PED_RELEASE_OUTFIT_REQ)(outfit_req.as_mut_ptr());
        game::<ReleaseReq>(base, STREAMING_RELEASE_REQ)(stream_req.as_mut_ptr());
    }
    if spawned == 0 {
        return Err("Game could not instantiate this NPC ped right now (ped pool full or assets not resident).".to_owned());
    }
    unsafe { game::<AddToWorld>(base, PED_ADD_TO_WORLD)(spawned, 0, 0) };
    if let Some(id) = peek(spawned + ENTITY_ID, 4).filter(|&v| v != 0) {
        let mut stack = SPAWNED_PED_IDS.lock().unwrap_or_else(|e| e.into_inner());
        if stack.len() >= 64 {
            stack.remove(0);
        }
        stack.push(id as u32);
    }
    let label = feed::peds()
        .into_iter()
        .find(|p| p.hash == hash)
        .map(|p| p.name)
        .unwrap_or_else(|| format!("NPC {hash:#010x}"));
    Ok(format!("Spawned {label} in front of you."))
}

fn delete_last_ped(base: usize) -> Result<String, String> {
    let mut stack = SPAWNED_PED_IDS.lock().unwrap_or_else(|e| e.into_inner());
    while let Some(id) = stack.pop() {
        let entity = unsafe { game::<EntityToComponent>(base, RESOLVE_ENTITY_ID)(id) };
        if entity != 0 {
            unsafe { game::<Entity>(base, ENTITY_DELETE_DEFERRED)(entity) };
            let remaining = stack.len();
            return Ok(if remaining > 0 {
                format!("Deleted last spawned NPC ({remaining} remaining).")
            } else {
                "Deleted last spawned NPC.".to_owned()
            });
        }
    }
    Err("No spawned NPCs left to delete.".to_owned())
}

/// Resolves the RAGE `eVehicleClass` byte (`*(u8*)(CVehicleModelInfo + 0x3da) & 0x1f`,
/// verified in `FUN_144aac230` = `GET_VEHICLE_CLASS_FROM_NAME`) to a clean category name.
fn vehicle_class_by_id(base: usize, class_id: u8) -> String {
    // First ask the game's own GXT2 table (`VEH_CLASS_0`..`VEH_CLASS_22`).
    let key = format!("VEH_CLASS_{class_id}");
    if let Some(loc) = localized_string(base, joaat(&key)) {
        return loc;
    }
    const CLASS_NAMES: [&str; 23] = [
        "Compacts",
        "Sedans",
        "SUVs",
        "Coupes",
        "Muscle",
        "Sports Classics",
        "Sports",
        "Super",
        "Motorcycles",
        "Off-Road",
        "Industrial",
        "Utility",
        "Vans",
        "Cycles",
        "Boats",
        "Helicopters",
        "Planes",
        "Service",
        "Emergency",
        "Military",
        "Commercial",
        "Trains",
        "Open Wheel",
    ];
    CLASS_NAMES
        .get(usize::from(class_id))
        .map_or_else(|| "Other".to_owned(), |s| (*s).to_owned())
}

const HIDDEN_VEHICLE_CLASS: &str = "Hidden";

fn refresh_vehicle_catalog(base: usize) -> usize {
    struct HiddenVehicleRaw {
        hash: u64,
        info_name_hash: u32,
        meta_disp_hash: u32,
        meta_b4_hash: u32,
        make: String,
        orig_class: String,
        localized_name: Option<String>,
    }

    let mut localized_out: Vec<VehicleEntry> = Vec::new();
    let mut hidden_raw: Vec<HiddenVehicleRaw> = Vec::new();
    let mut seen_normal: HashSet<u64> = HashSet::new();
    let mut seen_hidden: HashSet<u64> = HashSet::new();
    let mut needed_hashes: HashSet<u32> = HashSet::new();
    let store = peek(base + VEHMETA_STORE, 8).unwrap_or(0) as usize;
    let pool_base = peek(base + METADATA_POOL_BASE, 8).unwrap_or(0) as usize;
    let mut store_count = 0usize;
    let mut valid_entries = 0usize;
    let mut registered_entries = 0usize;
    let mut modelinfo_hidden = 0usize;
    let mut samples: Vec<String> = Vec::new();

    if store != 0 && pool_base != 0 {
        store_count = (peek(store + 0x14, 4).unwrap_or(0) as usize).min(8192);
        let offsets_ptr = peek(store + 0x18, 8).unwrap_or(0) as usize;
        if store_count > 0 && offsets_ptr != 0
            && let Some(raw_offsets) = read(offsets_ptr, store_count * 4)
        {
            type Lookup = unsafe extern "system" fn(u64, *mut u32, u8) -> usize;
            let mut seen_store = HashSet::with_capacity(store_count);
            for chunk in raw_offsets.chunks_exact(4) {
                let off = u32::from_le_bytes(chunk.try_into().unwrap_or_default()) as usize;
                if off == 0 {
                    continue;
                }
                let entry = pool_base.wrapping_add(off);
                let Some(header) = read(entry, 0x48) else { continue };
                let is_active = header[0x19] == 1;
                if is_active {
                    valid_entries += 1;
                }
                let model_hash = u64::from_le_bytes(header[0x20..0x28].try_into().unwrap_or_default());
                if model_hash == 0 || !seen_store.insert(model_hash) {
                    continue;
                }
                // Look up `CVehicleModelInfo*` in the live model hash table.
                let mut idx = NO_MODEL;
                let info = unsafe { game::<Lookup>(base, MODEL_LOOKUP)(model_hash, &mut idx, 0) };
                if (idx & NO_MODEL) == NO_MODEL || info == 0 {
                    continue;
                }
                if peek(info + 0x99, 1).map_or(0, |v| (v as u8) & 7) != 5 {
                    continue;
                }
                registered_entries += 1;

                // Category/class directly from `CVehicleModelInfo + 0x3da` (`& 0x1f`,
                // verified in `FUN_144aac230`).
                let class_id = peek(info + 0x3da, 1).map_or(0xff, |b| (b as u8) & 0x1f);
                let class_name = vehicle_class_by_id(base, class_id);

                // Display name hash from `CVehicleModelInfo + 0x118` (verified in
                // `FUN_144ab2a70` / `FUN_144ab1440` / HUD `FUN_1456b6940`).
                let info_name_hash = peek(info + 0x118, 4).unwrap_or(0) as u32;
                let info_name = localized_string(base, info_name_hash);

                let meta = u64::from_le_bytes(header[0x10..0x18].try_into().unwrap_or_default()) as usize;
                let (h18, hb4, meta_disp, meta_make, meta_b4) = if meta != 0 {
                    let h18 = peek(meta + 0x18, 4).unwrap_or(0) as u32;
                    let h1c = peek(meta + 0x1c, 4).unwrap_or(0) as u32;
                    let hb4 = peek(meta + 0xb4, 4).unwrap_or(0) as u32;
                    (
                        h18,
                        hb4,
                        localized_string(base, h18),
                        localized_string(base, h1c),
                        localized_string(base, hb4),
                    )
                } else {
                    (0, 0, None, None, None)
                };

                let name = info_name
                    .clone()
                    .or_else(|| meta_b4.clone())
                    .or(meta_disp)
                    .or_else(|| localized_string(base, model_hash as u32))
                    .unwrap_or_default();

                // Make / manufacturer: use `meta + 0x1c` if localized, else if `meta + 0xb4`
                // localized to something distinct from the display name (e.g. brand on HUD).
                let make = meta_make
                    .or_else(|| {
                        match (&info_name, &meta_b4) {
                            (Some(n), Some(b)) if !n.eq_ignore_ascii_case(b) && !b.eq_ignore_ascii_case(&class_name) => {
                                Some(b.clone())
                            }
                            _ => None,
                        }
                    })
                    .unwrap_or_default();

                if samples.len() < 5 {
                    samples.push(format!(
                        "{model_hash:#x}: name={name:?} make={make:?} cls_id={class_id}({class_name}) info118={info_name_hash:#x} b4={meta_b4:?} active={is_active}"
                    ));
                }

                if is_active && !name.is_empty() {
                    seen_normal.insert(model_hash);
                    localized_out.push(VehicleEntry {
                        hash: model_hash,
                        name,
                        make,
                        class_name,
                    });
                } else if seen_hidden.insert(model_hash) {
                    for h in [info_name_hash, h18, hb4, model_hash as u32, (model_hash >> 32) as u32] {
                        if h != 0 {
                            needed_hashes.insert(h);
                        }
                    }
                    hidden_raw.push(HiddenVehicleRaw {
                        hash: model_hash,
                        info_name_hash,
                        meta_disp_hash: h18,
                        meta_b4_hash: hb4,
                        make,
                        orig_class: class_name,
                        localized_name: (!name.is_empty()).then_some(name),
                    });
                }
            }
        }
    }

    // Pass 2: Scan the live `CModelInfo` hash buckets (`MODEL_HASH_BUCKETS_BASE`) for any
    // registered `CVehicleModelInfo` (`(*(u8*)(info + 0x99) & 7) == 5`, verified in `FUN_144ab2a70`)
    // that was not listed in `VEHMETA_STORE` (e.g., trains, trailers, mission/cutscene/prototype vehicles).
    let bucket_count = (peek(base + MODEL_HASH_BUCKET_COUNT, 4).unwrap_or(0) as usize).min(65536);
    if bucket_count > 0 {
        type GetBaseInfo = unsafe extern "system" fn(u32) -> usize;
        for b in 0..bucket_count {
            let bucket = base + MODEL_HASH_BUCKETS_BASE + b * 0x58;
            let count = (peek(bucket + 0x0c, 4).unwrap_or(0) as usize).min(4096);
            if count == 0 {
                continue;
            }
            let hashes_ptr = peek(bucket + 0x10, 8).unwrap_or(0) as usize;
            let indices_ptr = peek(bucket + 0x20, 8).unwrap_or(0) as usize;
            if hashes_ptr == 0 || indices_ptr == 0 {
                continue;
            }
            let Some(raw_hashes) = read(hashes_ptr, count * 8) else { continue };
            let Some(raw_indices) = read(indices_ptr, count * 4) else { continue };
            for i in 0..count {
                let model_hash = u64::from_le_bytes(raw_hashes[i * 8..i * 8 + 8].try_into().unwrap_or_default());
                if model_hash == 0 || seen_normal.contains(&model_hash) || !seen_hidden.insert(model_hash) {
                    continue;
                }
                let idx = u32::from_le_bytes(raw_indices[i * 4..i * 4 + 4].try_into().unwrap_or_default()) & NO_MODEL;
                if idx == NO_MODEL {
                    continue;
                }
                // SAFETY: verified `MODEL_GET_BASE_INFO` (`0x144e929d0`).
                let info = unsafe { game::<GetBaseInfo>(base, MODEL_GET_BASE_INFO)(idx) };
                if info == 0 || peek(info + 0x99, 1).map_or(0, |v| (v as u8) & 7) != 5 {
                    continue;
                }
                modelinfo_hidden += 1;
                let class_id = peek(info + 0x3da, 1).map_or(0xff, |b| (b as u8) & 0x1f);
                let orig_class = vehicle_class_by_id(base, class_id);
                let info_name_hash = peek(info + 0x118, 4).unwrap_or(0) as u32;
                let loc = localized_string(base, info_name_hash)
                    .or_else(|| localized_string(base, model_hash as u32));
                for h in [info_name_hash, model_hash as u32, (model_hash >> 32) as u32] {
                    if h != 0 {
                        needed_hashes.insert(h);
                    }
                }
                hidden_raw.push(HiddenVehicleRaw {
                    hash: model_hash,
                    info_name_hash,
                    meta_disp_hash: 0,
                    meta_b4_hash: 0,
                    make: String::new(),
                    orig_class,
                    localized_name: loc,
                });
            }
        }
    }

    // Resolve internal identifier names for hidden vehicles via game hash tables + `.rdata` scan.
    let mut hidden_out: Vec<VehicleEntry> = Vec::with_capacity(hidden_raw.len());
    if !hidden_raw.is_empty() {
        type FindObf = unsafe extern "system" fn(u32) -> usize;
        type FindNs = unsafe extern "system" fn(u32, u32) -> usize;
        let ns_ready = peek(base + AT_HASH_NS_TABLES, 8).is_some_and(|v| v != 0)
            && peek(base + AT_HASH_NS_INFO, 8).is_some_and(|v| v != 0);
        let harvested = harvest_image_identifiers(base, &needed_hashes);
        let mut name_cache: HashMap<u32, Option<String>> = HashMap::with_capacity(needed_hashes.len());
        let mut resolve_h32 = |h: u32| -> Option<String> {
            if h == 0 {
                return None;
            }
            if let Some(hit) = name_cache.get(&h) {
                return hit.clone();
            }
            let resolved = localized_string(base, h)
                .or_else(|| {
                    let obf = unsafe { game::<FindObf>(base, PAR_FIND_OBF_NAME)(h) };
                    decode_par_obf_name(obf)
                })
                .or_else(|| {
                    if !ns_ready {
                        return None;
                    }
                    for ns in [0x00u32, 0x1e, 0x01] {
                        let ptr = unsafe { game::<FindNs>(base, AT_HASH_NS_FIND)(ns, h) };
                        if let Some(s) = read_cstr(ptr, 96) {
                            return Some(s);
                        }
                    }
                    None
                })
                .or_else(|| harvested.get(&h).cloned());
            name_cache.insert(h, resolved.clone());
            resolved
        };

        for hv in hidden_raw {
            let resolved = hv
                .localized_name
                .or_else(|| resolve_h32(hv.info_name_hash))
                .or_else(|| resolve_h32(hv.hash as u32))
                .or_else(|| resolve_h32((hv.hash >> 32) as u32))
                .or_else(|| resolve_h32(hv.meta_disp_hash))
                .or_else(|| resolve_h32(hv.meta_b4_hash));
            let name = match resolved {
                Some(raw) if !raw.trim().is_empty() => {
                    let nice = title_case_identifier(raw.trim());
                    if nice.is_empty() { raw.trim().to_owned() } else { nice }
                }
                _ => {
                    let hint = if !hv.make.is_empty() {
                        hv.make.as_str()
                    } else if !hv.orig_class.is_empty() && hv.orig_class != "Other" {
                        hv.orig_class.as_str()
                    } else {
                        "Hidden Vehicle"
                    };
                    format!("{hint} ({:#010x})", hv.hash as u32)
                }
            };
            let make = if !hv.make.is_empty() {
                hv.make
            } else if !hv.orig_class.is_empty() && hv.orig_class != "Other" {
                hv.orig_class
            } else {
                String::new()
            };
            hidden_out.push(VehicleEntry {
                hash: hv.hash,
                name,
                make,
                class_name: HIDDEN_VEHICLE_CLASS.to_owned(),
            });
        }
    }

    tracing::info!(
        store = format_args!("{store:#x}"),
        pool_base = format_args!("{pool_base:#x}"),
        store_count,
        valid_entries,
        registered_entries,
        localized = localized_out.len(),
        hidden = hidden_out.len(),
        modelinfo_hidden,
        samples = %samples.join(" | "),
        "title cheats: vehicle metadata scan"
    );

    let mut out = if !localized_out.is_empty() || !hidden_out.is_empty() {
        localized_out.extend(hidden_out);
        localized_out
    } else {
        FALLBACK_VEHICLES
            .iter()
            .map(|&(hash, label)| VehicleEntry {
                hash,
                name: label.to_owned(),
                make: String::new(),
                class_name: "Cheat".to_owned(),
            })
            .collect()
    };

    if out.len() > FALLBACK_VEHICLES.len() {
        out.sort_by_key(|a| a.display_label().to_ascii_lowercase());
    }
    let n = out.len();
    feed::publish_vehicles(out);
    n
}

fn resolve_weapon_category_hash(base: usize, item_db: &ItemDbIndex, hash: u32) -> Option<String> {
    if hash == 0 {
        return None;
    }
    item_db
        .display_name(base, hash)
        .or_else(|| localized_string(base, hash))
        .or_else(|| known_weapon_category_label(hash).map(str::to_owned))
}

fn disambiguate_weapon_names(entries: &mut [WeaponEntry]) {
    let mut totals: HashMap<(String, String), usize> = HashMap::new();
    for e in entries.iter() {
        *totals.entry((e.category.to_ascii_lowercase(), e.name.to_ascii_lowercase())).or_insert(0) += 1;
    }
    let mut seen: HashMap<(String, String), usize> = HashMap::new();
    for e in entries.iter_mut() {
        let key = (e.category.to_ascii_lowercase(), e.name.to_ascii_lowercase());
        if totals.get(&key).copied().unwrap_or(0) > 1 {
            let n = seen.entry(key).or_insert(0);
            *n += 1;
            if *n > 1 {
                e.name = format!("{} ({n})", e.name);
            }
        }
    }
}

fn refresh_weapon_catalog(base: usize) -> usize {
    let mut localized_out: Vec<WeaponEntry> = Vec::new();
    let mut fallback_out: Vec<WeaponEntry> = Vec::new();
    let store = peek(base + WEAPONMETA_STORE, 8).unwrap_or(0) as usize;
    let pool_base = peek(base + METADATA_POOL_BASE, 8).unwrap_or(0) as usize;
    let item_db = ItemDbIndex::load(base);
    let catalog = WardrobeCatalogMap::load(base, &item_db, None);

    let mut store_count = 0usize;
    let mut valid_entries = 0usize;
    let mut in_itemdb = 0usize;
    let mut samples: Vec<String> = Vec::new();

    if store != 0 && pool_base != 0 {
        store_count = (peek(store + 0x14, 4).unwrap_or(0) as usize).min(4096);
        let offsets_ptr = peek(store + 0x18, 8).unwrap_or(0) as usize;
        if store_count > 0 && offsets_ptr != 0
            && let Some(raw_offsets) = read(offsets_ptr, store_count * 4)
        {
            let mut seen = HashSet::with_capacity(store_count);
            for chunk in raw_offsets.chunks_exact(4) {
                let off = u32::from_le_bytes(chunk.try_into().unwrap_or_default()) as usize;
                if off == 0 {
                    continue;
                }
                let entry = pool_base.wrapping_add(off);
                let Some(header) = read(entry, 0x30) else { continue };
                if header[0x19] != 1 {
                    continue;
                }
                valid_entries += 1;
                let hash = u32::from_le_bytes(header[0x20..0x24].try_into().unwrap_or_default());
                let weapon_info = u64::from_le_bytes(header[0x28..0x30].try_into().unwrap_or_default()) as usize;
                if hash == 0 || weapon_info == 0 || !seen.insert(hash) {
                    continue;
                }
                // `FUN_141819a70` requires `FUN_140b1ed80(DAT_14abb75a0, hash) != 0`; filtering by
                // `CItemDatabase` cleanly drops non-player vehicle/animal/internal weapon entries.
                let Some(&(item_cat, item_group)) = item_db.item_cats.get(&hash) else {
                    continue;
                };
                in_itemdb += 1;

                let (ammo_hash, _) = weapon_entry_ammo_info(entry);
                let has_ammo = ammo_hash != 0;
                let inner = peek(weapon_info + 0x10, 8).unwrap_or(0) as usize;
                let (winfo_group, equip_slot) = if inner != 0 {
                    (
                        peek(inner + 0x20, 4).unwrap_or(0) as u32,
                        peek(inner + 0x30, 4).unwrap_or(0) as u32 as i32,
                    )
                } else {
                    (0, 0)
                };

                let category = catalog
                    .item_categories
                    .get(&hash)
                    .cloned()
                    .or_else(|| resolve_weapon_category_hash(base, &item_db, item_group))
                    .or_else(|| resolve_weapon_category_hash(base, &item_db, item_cat))
                    .or_else(|| resolve_weapon_category_hash(base, &item_db, winfo_group))
                    .unwrap_or_else(|| match equip_slot {
                        1 => "Sidearms".to_owned(),
                        2 => "Longarms".to_owned(),
                        3 => if has_ammo { "Throwables".to_owned() } else { "Melee".to_owned() },
                        _ => if has_ammo { "Firearms".to_owned() } else { "Other".to_owned() },
                    });

                let loc_name = item_db.display_name(base, hash).or_else(|| localized_string(base, hash));
                if let Some(name) = loc_name {
                    if samples.len() < 6 {
                        samples.push(format!(
                            "{hash:#010x}={name:?}[{category}] (slot={equip_slot} grp={winfo_group:#x} icat={item_cat:#x} igrp={item_group:#x} ammo={ammo_hash:#x})"
                        ));
                    }
                    localized_out.push(WeaponEntry {
                        hash,
                        name,
                        category,
                        has_ammo,
                    });
                } else if fallback_out.len() < 512 {
                    fallback_out.push(WeaponEntry {
                        hash,
                        name: format!("{category} #{:03} ({hash:#010x})", fallback_out.len() + 1),
                        category,
                        has_ammo,
                    });
                }
            }
        }
    }

    let mut out = if !localized_out.is_empty() { localized_out } else { fallback_out };
    out.sort_by(|a, b| {
        a.category
            .to_ascii_lowercase()
            .cmp(&b.category.to_ascii_lowercase())
            .then_with(|| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase()))
            .then_with(|| a.hash.cmp(&b.hash))
    });
    disambiguate_weapon_names(&mut out);

    let cats: std::collections::BTreeSet<&str> = out.iter().map(|w| w.category.as_str()).collect();
    tracing::info!(
        store = format_args!("{store:#x}"),
        store_count,
        valid_entries,
        in_itemdb,
        published = out.len(),
        categories = ?cats,
        samples = %samples.join(" | "),
        "title cheats: weapon metadata scan"
    );

    let n = out.len();
    feed::publish_weapons(out);
    n
}

fn refresh_weather_catalog(base: usize) -> usize {
    let count = (peek(base + WEATHER_COUNT, 4).unwrap_or(0) as usize).min(256);
    let table = peek(base + WEATHER_TABLE, 8).unwrap_or(0) as usize;
    let from = peek(base + WEATHER_FROM, 4).unwrap_or(0) as u32;
    let to = peek(base + WEATHER_TO, 4).unwrap_or(0) as u32;
    let locked = peek(base + WEATHER_LOCKED, 1).unwrap_or(0) != 0;
    let mut entries = Vec::with_capacity(count);
    if count > 0 && table != 0 {
        for i in 0..count {
            let hash = peek(table + i * 0x38, 4).unwrap_or(0) as u32;
            let name = weather_name_from_hash(base, hash, i as u32);
            entries.push(WeatherEntry {
                index: i as u32,
                hash,
                name,
            });
        }
    }
    let n = entries.len();
    feed::publish_weathers(entries, from, to, locked);
    n
}

/// Cached bulk snapshot of `CItemDatabase` (`DAT_14abb75a0`) tables used to resolve
/// localized clothing/outfit display names and item categories in O(1) memory reads.
struct ItemDbIndex {
    /// `item_hash -> (category_hash, group_hash)` from `item_db + 0x58` (stride `0x68`).
    item_cats: std::collections::HashMap<u32, (u32, u32)>,
    /// `bundle_hash -> ui_key` from `item_db + 0x70` (stride `0x20`).
    bundle_ui_keys: std::collections::HashMap<u32, u32>,
    /// `key -> (title_hash, groups_ptr, groups_count)` from `item_db + 0x110` (stride `0x30`).
    item_ui: std::collections::HashMap<u32, (u32, usize, u16)>,
    /// `ui_key -> (title_hash, groups_ptr, groups_count)` from `item_db + 0x128` (stride `0x30`).
    bundle_ui: std::collections::HashMap<u32, (u32, usize, u16)>,
}

impl ItemDbIndex {
    fn load(base: usize) -> Self {
        let mut idx = Self {
            item_cats: std::collections::HashMap::new(),
            bundle_ui_keys: std::collections::HashMap::new(),
            item_ui: std::collections::HashMap::new(),
            bundle_ui: std::collections::HashMap::new(),
        };
        let item_db = peek(base + ITEM_DATABASE, 8).unwrap_or(0) as usize;
        if item_db == 0 {
            return idx;
        }

        let u32_at = |b: &[u8], off: usize| u32::from_le_bytes(b[off..off + 4].try_into().unwrap_or_default());
        let u16_at = |b: &[u8], off: usize| u16::from_le_bytes(b[off..off + 2].try_into().unwrap_or_default());
        let u64_at = |b: &[u8], off: usize| u64::from_le_bytes(b[off..off + 8].try_into().unwrap_or_default());

        // 1. CItemInfo table (`+0x58` ptr, `+0x60` u16 count, stride `0x68`).
        let item_ptr = peek(item_db + 0x58, 8).unwrap_or(0) as usize;
        let item_count = (peek(item_db + 0x60, 2).unwrap_or(0) as usize).min(65535);
        if item_ptr != 0 && item_count > 0
            && let Some(raw) = read(item_ptr, item_count * 0x68)
        {
            idx.item_cats.reserve(item_count);
            for e in raw.chunks_exact(0x68) {
                let key = u32_at(e, 0x00);
                if key != 0 {
                    idx.item_cats.insert(key, (u32_at(e, 0x14), u32_at(e, 0x18)));
                }
            }
        }

        // 2. Bundle -> UI key mapping (`+0x70` ptr, `+0x78` u16 count, stride `0x20`).
        let bundle_ptr = peek(item_db + 0x70, 8).unwrap_or(0) as usize;
        let bundle_count = (peek(item_db + 0x78, 2).unwrap_or(0) as usize).min(65535);
        if bundle_ptr != 0 && bundle_count > 0
            && let Some(raw) = read(bundle_ptr, bundle_count * 0x20)
        {
            idx.bundle_ui_keys.reserve(bundle_count);
            for e in raw.chunks_exact(0x20) {
                let key = u32_at(e, 0x00);
                let ui_key = u32_at(e, 0x08);
                if key != 0 && ui_key != 0 {
                    idx.bundle_ui_keys.insert(key, ui_key);
                }
            }
        }

        // 3. Item UI Data (`+0x110` ptr, `+0x118` u16 count, stride `0x30`).
        let ui_ptr = peek(item_db + 0x110, 8).unwrap_or(0) as usize;
        let ui_count = (peek(item_db + 0x118, 2).unwrap_or(0) as usize).min(65535);
        if ui_ptr != 0 && ui_count > 0
            && let Some(raw) = read(ui_ptr, ui_count * 0x30)
        {
            idx.item_ui.reserve(ui_count);
            for e in raw.chunks_exact(0x30) {
                let key = u32_at(e, 0x00);
                if key != 0 {
                    idx.item_ui.insert(key, (u32_at(e, 0x08), u64_at(e, 0x10) as usize, u16_at(e, 0x18)));
                }
            }
        }

        // 4. Bundle/Group UI Data (`+0x128` ptr, `+0x130` u16 count, stride `0x30`).
        let bui_ptr = peek(item_db + 0x128, 8).unwrap_or(0) as usize;
        let bui_count = (peek(item_db + 0x130, 2).unwrap_or(0) as usize).min(65535);
        if bui_ptr != 0 && bui_count > 0
            && let Some(raw) = read(bui_ptr, bui_count * 0x30)
        {
            idx.bundle_ui.reserve(bui_count);
            for e in raw.chunks_exact(0x30) {
                let key = u32_at(e, 0x00);
                if key != 0 {
                    idx.bundle_ui.insert(key, (u32_at(e, 0x08), u64_at(e, 0x10) as usize, u16_at(e, 0x18)));
                }
            }
        }

        idx
    }

    fn resolve_ui_entry(&self, base: usize, entry: (u32, usize, u16)) -> Option<String> {
        let (title_hash, groups_ptr, groups_count) = entry;
        let mut preferred_hash = 0u32;
        let mut standard_hash = 0u32;
        let mut other_hashes: Vec<u32> = Vec::new();

        let count = usize::from(groups_count).min(32);
        if groups_ptr != 0 && count > 0
            && let Some(raw) = read(groups_ptr, count * 0x18)
        {
            for g in raw.chunks_exact(0x18) {
                let label_type = u32::from_le_bytes(g[0x00..0x04].try_into().unwrap_or_default());
                let hashes_ptr = u64::from_le_bytes(g[0x08..0x10].try_into().unwrap_or_default()) as usize;
                let hash_count = u16::from_le_bytes(g[0x10..0x12].try_into().unwrap_or_default());
                if hashes_ptr == 0 || hash_count == 0 {
                    continue;
                }
                let Some(first_hash) = peek(hashes_ptr, 4).map(|v| v as u32).filter(|&h| h != 0) else {
                    continue;
                };
                if label_type == ITEMDB_LABEL_PREFERRED_NAME {
                    preferred_hash = first_hash;
                    break;
                } else if label_type == ITEMDB_LABEL_NAME && standard_hash == 0 {
                    standard_hash = first_hash;
                } else {
                    other_hashes.push(first_hash);
                }
            }
        }

        // Exact priority verified in `FUN_14369dd00` & `FUN_141a87d70`:
        // 1. Preferred UI name (`0x00dca6e6`)
        // 2. Standard item name (`0x73186832`)
        // 3. Entry's primary title hash (`entry + 0x08`)
        // 4. Any short localized label in remaining groups (avoiding long descriptions).
        for h in [preferred_hash, standard_hash, title_hash] {
            if let Some(s) = localized_string(base, h) {
                return Some(s);
            }
        }
        other_hashes
            .into_iter()
            .filter_map(|h| localized_string(base, h))
            .min_by_key(|s| s.len())
            .filter(|s| s.len() <= 72)
    }

    fn display_name(&self, base: usize, key: u32) -> Option<String> {
        if key == 0 {
            return None;
        }
        if let Some(&entry) = self.item_ui.get(&key)
            && let Some(name) = self.resolve_ui_entry(base, entry)
        {
            return Some(name);
        }
        if let Some(&ui_key) = self.bundle_ui_keys.get(&key)
            && let Some(&entry) = self.bundle_ui.get(&ui_key)
            && let Some(name) = self.resolve_ui_entry(base, entry)
        {
            return Some(name);
        }
        if let Some(&entry) = self.bundle_ui.get(&key)
            && let Some(name) = self.resolve_ui_entry(base, entry)
        {
            return Some(name);
        }
        None
    }
}

/// Walks the game's live `WARDROBE_CATALOG_DB` (`DAT_14abb8e50`, verified in `FUN_142772770` &
/// `FUN_143e9b500`) to map item hashes to their real localized shop/wardrobe categories and
/// identify male-only vs female-only wardrobe entries.
struct WardrobeCatalogMap {
    root_count: usize,
    item_categories: std::collections::HashMap<u32, String>,
    male_items: std::collections::HashSet<u32>,
    female_items: std::collections::HashSet<u32>,
}

impl WardrobeCatalogMap {
    fn load(base: usize, item_db: &ItemDbIndex, is_female: Option<bool>) -> Self {
        let mut map = Self {
            root_count: 0,
            item_categories: std::collections::HashMap::new(),
            male_items: std::collections::HashSet::new(),
            female_items: std::collections::HashSet::new(),
        };
        let cat_db = peek(base + WARDROBE_CATALOG_DB, 8).unwrap_or(0) as usize;
        if cat_db == 0 {
            return map;
        }
        let roots_ptr = peek(cat_db + 0x10, 8).unwrap_or(0) as usize;
        let roots_count = (peek(cat_db + 0x18, 2).unwrap_or(0) as usize).min(2048);
        if roots_ptr == 0 || roots_count == 0 {
            return map;
        }
        let Some(raw_roots) = read(roots_ptr, roots_count * 0x28) else { return map };
        map.root_count = roots_count;

        let u32_at = |b: &[u8], off: usize| u32::from_le_bytes(b[off..off + 4].try_into().unwrap_or_default());
        let u16_at = |b: &[u8], off: usize| u16::from_le_bytes(b[off..off + 2].try_into().unwrap_or_default());
        let u64_at = |b: &[u8], off: usize| u64::from_le_bytes(b[off..off + 8].try_into().unwrap_or_default());

        // Order roots so the active character's wardrobe root is visited first.
        let primary_root = match is_female {
            Some(true) => CATALOG_ROOT_FEMALE,
            Some(false) => CATALOG_ROOT_MALE,
            None => 0,
        };
        let mut order: Vec<usize> = (0..roots_count).collect();
        order.sort_by_key(|&i| {
            let k = u32_at(&raw_roots[i * 0x28..], 0x00);
            if k == primary_root {
                0u8
            } else if k == CATALOG_ROOT_MALE || k == CATALOG_ROOT_FEMALE {
                1u8
            } else {
                2u8
            }
        });

        let mut visited_nodes = std::collections::HashSet::new();
        for i in order {
            let r = &raw_roots[i * 0x28..(i + 1) * 0x28];
            let root_key = u32_at(r, 0x00);
            let children_ptr = u64_at(r, 0x08) as usize;
            let children_count = usize::from(u16_at(r, 0x10)).min(512);
            let items_ptr = u64_at(r, 0x18) as usize;
            let items_count = usize::from(u16_at(r, 0x20)).min(4096);
            let root_label = resolve_category_hash(base, item_db, root_key);

            Self::record_items(
                items_ptr,
                items_count,
                root_key,
                root_label.as_deref(),
                &mut map.item_categories,
                &mut map.male_items,
                &mut map.female_items,
            );
            if children_ptr != 0 && children_count > 0
                && let Some(raw_children) = read(children_ptr, children_count * 8)
            {
                for chunk in raw_children.chunks_exact(8) {
                    let node_ptr = u64::from_le_bytes(chunk.try_into().unwrap_or_default()) as usize;
                    Self::walk_node(
                        base,
                        item_db,
                        node_ptr,
                        root_key,
                        root_label.as_deref(),
                        0,
                        &mut visited_nodes,
                        &mut map.item_categories,
                        &mut map.male_items,
                        &mut map.female_items,
                    );
                }
            }
        }
        map
    }

    fn record_items(
        items_ptr: usize,
        items_count: usize,
        root_key: u32,
        category: Option<&str>,
        item_categories: &mut std::collections::HashMap<u32, String>,
        male_items: &mut std::collections::HashSet<u32>,
        female_items: &mut std::collections::HashSet<u32>,
    ) {
        if items_ptr == 0 || items_count == 0 {
            return;
        }
        let Some(raw) = read(items_ptr, items_count * 0x18) else { return };
        for chunk in raw.chunks_exact(0x18) {
            let item_hash = u32::from_le_bytes(chunk[0..4].try_into().unwrap_or_default());
            if item_hash == 0 {
                continue;
            }
            if root_key == CATALOG_ROOT_MALE {
                male_items.insert(item_hash);
            } else if root_key == CATALOG_ROOT_FEMALE {
                female_items.insert(item_hash);
            }
            if let Some(cat) = category {
                item_categories.entry(item_hash).or_insert_with(|| cat.to_owned());
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_node(
        base: usize,
        item_db: &ItemDbIndex,
        node_ptr: usize,
        root_key: u32,
        parent_label: Option<&str>,
        depth: usize,
        visited: &mut std::collections::HashSet<usize>,
        item_categories: &mut std::collections::HashMap<u32, String>,
        male_items: &mut std::collections::HashSet<u32>,
        female_items: &mut std::collections::HashSet<u32>,
    ) {
        if node_ptr == 0 || depth > 8 || !visited.insert(node_ptr) {
            return;
        }
        let Some(hdr) = read(node_ptr, 0x34) else { return };
        let u32_at = |off: usize| u32::from_le_bytes(hdr[off..off + 4].try_into().unwrap_or_default());
        let u16_at = |off: usize| u16::from_le_bytes(hdr[off..off + 2].try_into().unwrap_or_default());
        let u64_at = |off: usize| u64::from_le_bytes(hdr[off..off + 8].try_into().unwrap_or_default());

        let node_key = u32_at(0x00);
        let label_a = u32_at(0x04);
        let label_b = u32_at(0x08);
        let label_c = u32_at(0x0c);

        // Prefer localized category title for this node; fall back to parent category label.
        let own_label = resolve_category_hash(base, item_db, node_key)
            .or_else(|| localized_string(base, label_a))
            .or_else(|| localized_string(base, label_b))
            .or_else(|| localized_string(base, label_c));
        let eff_label = own_label.as_deref().or(parent_label);

        let items_ptr = u64_at(0x28) as usize;
        let items_count = usize::from(u16_at(0x30)).min(4096);
        Self::record_items(items_ptr, items_count, root_key, eff_label, item_categories, male_items, female_items);

        let sub_ptr = u64_at(0x18) as usize;
        let sub_count = usize::from(u16_at(0x20)).min(512);
        if sub_ptr != 0 && sub_count > 0
            && let Some(raw_sub) = read(sub_ptr, sub_count * 8)
        {
            for chunk in raw_sub.chunks_exact(8) {
                let child = u64::from_le_bytes(chunk.try_into().unwrap_or_default()) as usize;
                Self::walk_node(
                    base,
                    item_db,
                    child,
                    root_key,
                    eff_label,
                    depth + 1,
                    visited,
                    item_categories,
                    male_items,
                    female_items,
                );
            }
        }
    }
}

fn resolve_category_hash(base: usize, item_db: &ItemDbIndex, hash: u32) -> Option<String> {
    if hash == 0 {
        return None;
    }
    item_db
        .display_name(base, hash)
        .or_else(|| localized_string(base, hash))
        .or_else(|| known_clothing_category_label(hash).map(str::to_owned))
}

fn current_ped_is_female(base: usize, ped: usize) -> Option<bool> {
    let ped_id = peek(ped + ENTITY_ID, 4)? as u32;
    type GetComp12 = unsafe extern "system" fn(u32) -> usize;
    // SAFETY: verified `ECS_GetComponentSlot12` (`0x144e59150`); bit 3 of `+0x2b` is `is_male`
    // (copied from `CPedModelInfo + 0x294` bit 2 in `FUN_140b4aad0`; `0` = female, `1` = male,
    // verified in `FUN_142772770` & `FUN_142777b70`).
    let comp = unsafe { game::<GetComp12>(base, PED_GENDER_COMPONENT)(ped_id) };
    if comp == 0 {
        return None;
    }
    peek(comp + 0x2b, 1).map(|b| (b & 8) == 0)
}

/// Appends `(2)`, `(3)`, ... only when multiple entries share the exact same `(category, name)`.
fn disambiguate_clothing_names(entries: &mut [ClothingEntry]) {
    let mut totals: std::collections::HashMap<(String, String), usize> = std::collections::HashMap::new();
    for e in entries.iter() {
        *totals.entry((e.category.to_ascii_lowercase(), e.name.to_ascii_lowercase())).or_insert(0) += 1;
    }
    let mut seen: std::collections::HashMap<(String, String), usize> = std::collections::HashMap::new();
    for e in entries.iter_mut() {
        let key = (e.category.to_ascii_lowercase(), e.name.to_ascii_lowercase());
        if totals.get(&key).copied().unwrap_or(0) > 1 {
            let n = seen.entry(key).or_insert(0);
            *n += 1;
            if *n > 1 {
                e.name = format!("{} ({n})", e.name);
            }
        }
    }
}

fn refresh_clothing_catalog(base: usize) -> (usize, usize) {
    let ped = peek(base + PLAYER_PED, 8).unwrap_or(0) as usize;
    if ped == 0 {
        return (0, 0);
    }
    let model_hash = peek(ped + 0x20, 8)
        .filter(|&mi| mi != 0)
        .and_then(|mi| peek(mi as usize + 0x60, 8))
        .unwrap_or(0);
    let Some(bucket) = current_ped_bucket(base, ped) else { return (0, 0) };
    let is_female = current_ped_is_female(base, ped);
    LAST_PED_MODEL_HASH.store(model_hash, Relaxed);

    let item_db = ItemDbIndex::load(base);
    let catalog = WardrobeCatalogMap::load(base, &item_db, is_female);

    let filter_opposite_gender = |hash: u32| -> bool {
        match is_female {
            Some(false) => !catalog.male_items.is_empty() && catalog.female_items.contains(&hash) && !catalog.male_items.contains(&hash),
            Some(true) => !catalog.female_items.is_empty() && catalog.male_items.contains(&hash) && !catalog.female_items.contains(&hash),
            None => false,
        }
    };

    // 1. Outfits (`OUTFIT_STORE[bucket]`, stride `0x50`).
    let mut localized_outfits = Vec::new();
    let mut fallback_outfits = Vec::new();
    let mut outfit_samples: Vec<String> = Vec::new();
    let mut total_outfits = 0usize;
    let outfit_root = peek(base + OUTFIT_STORE, 8).unwrap_or(0) as usize;
    if outfit_root != 0 {
        let store = outfit_root + usize::from(bucket) * 0x30;
        let count = (peek(store + 0x0c, 4).unwrap_or(0) as usize).min(32768);
        let arr = peek(store + 0x10, 8).unwrap_or(0) as usize;
        if count > 0 && arr != 0
            && let Some(raw) = read(arr, count * 0x50)
        {
            total_outfits = count;
            let mut seen = std::collections::HashSet::with_capacity(count);
            for chunk in raw.chunks_exact(0x50) {
                let hash = u32::from_le_bytes(chunk[0..4].try_into().unwrap_or_default());
                if hash == 0 || !seen.insert(hash) || filter_opposite_gender(hash) {
                    continue;
                }
                let loc_name = item_db.display_name(base, hash).or_else(|| localized_string(base, hash));
                let category = catalog
                    .item_categories
                    .get(&hash)
                    .cloned()
                    .unwrap_or_else(|| "Outfits".to_owned());
                if let Some(name) = loc_name {
                    if outfit_samples.len() < 5 {
                        outfit_samples.push(format!("{hash:#010x}={name:?}[{category}]"));
                    }
                    localized_outfits.push(ClothingEntry {
                        hash,
                        name,
                        category,
                        category_hash: 0,
                        is_outfit: true,
                    });
                } else if fallback_outfits.len() < 2048 {
                    fallback_outfits.push(ClothingEntry {
                        hash,
                        name: format!("Outfit #{:03} ({hash:#010x})", fallback_outfits.len() + 1),
                        category,
                        category_hash: 0,
                        is_outfit: true,
                    });
                }
            }
        }
    }

    // 2. Individual Clothing Items (`CLOTHING_STORE[bucket]`, stride `0x58`).
    let mut localized_items = Vec::new();
    let mut fallback_items = Vec::new();
    let mut item_samples: Vec<String> = Vec::new();
    let mut total_items = 0usize;
    let item_root = peek(base + CLOTHING_STORE, 8).unwrap_or(0) as usize;
    if item_root != 0 {
        let store = item_root + usize::from(bucket) * 0x30;
        let count = (peek(store + 0x0c, 4).unwrap_or(0) as usize).min(65536);
        let arr = peek(store + 0x10, 8).unwrap_or(0) as usize;
        if count > 0 && arr != 0
            && let Some(raw) = read(arr, count * 0x58)
        {
            total_items = count;
            // First pass: index `hash -> (parent_hash, raw_cat_hash)` so we can walk up
            // `parent_hash` whenever `entry + 0x18 == 0` (matching `FUN_143e4ada0`).
            let mut hierarchy: std::collections::HashMap<u32, (u32, u32)> = std::collections::HashMap::with_capacity(count);
            let mut ordered_hashes: Vec<u32> = Vec::with_capacity(count);
            for chunk in raw.chunks_exact(0x58) {
                let hash = u32::from_le_bytes(chunk[0x00..0x04].try_into().unwrap_or_default());
                if hash == 0 {
                    continue;
                }
                let parent = u32::from_le_bytes(chunk[0x04..0x08].try_into().unwrap_or_default());
                let raw_cat = u32::from_le_bytes(chunk[0x18..0x1c].try_into().unwrap_or_default());
                if hierarchy.insert(hash, (parent, raw_cat)).is_none() {
                    ordered_hashes.push(hash);
                }
            }

            let resolve_inherited_cat = |start: u32| -> u32 {
                let mut cur = start;
                for _ in 0..16 {
                    let Some(&(parent, cat)) = hierarchy.get(&cur) else { break };
                    if cat != 0 {
                        return cat;
                    }
                    if parent == 0 || parent == cur {
                        break;
                    }
                    cur = parent;
                }
                0
            };

            for hash in ordered_hashes {
                if filter_opposite_gender(hash) {
                    continue;
                }
                let inherited_cat = resolve_inherited_cat(hash);
                let (item_info_cat, item_info_group) = item_db.item_cats.get(&hash).copied().unwrap_or((0, 0));

                // Category priority:
                // 1. Live Wardrobe / Shop Catalog tree (`WARDROBE_CATALOG_DB`)
                // 2. Inherited `CLOTHING_STORE` category hash (`FUN_143e4ada0`) via UI Data / GXT2 / table
                // 3. `CItemInfo` category & group hashes (`item_db + 0x58`) via UI Data / GXT2 / table
                let category = catalog
                    .item_categories
                    .get(&hash)
                    .cloned()
                    .or_else(|| resolve_category_hash(base, &item_db, inherited_cat))
                    .or_else(|| resolve_category_hash(base, &item_db, item_info_cat))
                    .or_else(|| resolve_category_hash(base, &item_db, item_info_group))
                    .unwrap_or_else(|| {
                        if inherited_cat != 0 {
                            format!("Slot {inherited_cat:#010x}")
                        } else {
                            "Other".to_owned()
                        }
                    });

                let loc_name = item_db.display_name(base, hash).or_else(|| localized_string(base, hash));
                if let Some(name) = loc_name {
                    if item_samples.len() < 5 {
                        item_samples.push(format!(
                            "{hash:#010x}={name:?}[{category}] (cat={inherited_cat:#x} icat={item_info_cat:#x})"
                        ));
                    }
                    localized_items.push(ClothingEntry {
                        hash,
                        name,
                        category,
                        category_hash: inherited_cat,
                        is_outfit: false,
                    });
                } else if fallback_items.len() < 4000 {
                    fallback_items.push(ClothingEntry {
                        hash,
                        name: format!("{category} #{:03} ({hash:#010x})", fallback_items.len() + 1),
                        category,
                        category_hash: inherited_cat,
                        is_outfit: false,
                    });
                }
            }
        }
    }

    tracing::info!(
        bucket,
        ?is_female,
        item_db_items = item_db.item_cats.len(),
        item_db_ui = item_db.item_ui.len(),
        item_db_bundle_ui = item_db.bundle_ui.len(),
        catalog_roots = catalog.root_count,
        catalog_mapped = catalog.item_categories.len(),
        catalog_male = catalog.male_items.len(),
        catalog_female = catalog.female_items.len(),
        total_outfits,
        localized_outfits = localized_outfits.len(),
        total_items,
        localized_items = localized_items.len(),
        outfit_samples = %outfit_samples.join(" | "),
        item_samples = %item_samples.join(" | "),
        "title cheats: clothing metadata scan"
    );

    let mut outfits = if !localized_outfits.is_empty() { localized_outfits } else { fallback_outfits };
    let mut items = if !localized_items.is_empty() { localized_items } else { fallback_items };

    outfits.sort_by(|a, b| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase()).then_with(|| a.hash.cmp(&b.hash)));
    items.sort_by(|a, b| {
        a.category
            .to_ascii_lowercase()
            .cmp(&b.category.to_ascii_lowercase())
            .then_with(|| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase()))
            .then_with(|| a.hash.cmp(&b.hash))
    });
    disambiguate_clothing_names(&mut outfits);
    disambiguate_clothing_names(&mut items);

    let cat_set: std::collections::BTreeSet<String> = items.iter().map(|e| e.category.clone()).collect();
    let categories: Vec<String> = cat_set.into_iter().collect();
    let o_len = outfits.len();
    let i_len = items.len();
    let character_label = match (bucket, is_female) {
        (0, Some(false)) => "Jason".to_owned(),
        (0, Some(true)) => "Lucia".to_owned(),
        _ => format!("Character Slot {}", bucket + 1),
    };
    feed::publish_clothing(ClothingCatalog {
        bucket,
        character_label,
        outfits,
        items,
        categories,
    });
    (o_len, i_len)
}

// ---------------------------------------------------------------------------
// Cash Reward Path
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CashPackage {
    id: u32,
    amount: i64,
    area: u32,
}

fn cash_packages(base: usize) -> Vec<CashPackage> {
    let Some(table) = peek(base + REWARD_PACKAGES, 8).filter(|t| *t != 0) else { return Vec::new() };
    let table = table as usize;
    let (Some(entries), Some(count)) = (peek(table + 0x18, 8), peek(table + 0x20, 2)) else { return Vec::new() };
    let Some(all) = read(entries as usize, count as usize * 0x70) else { return Vec::new() };
    let u16_at = |b: &[u8], at: usize| u16::from_le_bytes([b[at], b[at + 1]]);
    let mut out = Vec::new();
    for entry in all.chunks_exact(0x70) {
        let id = u32::from_le_bytes(entry[..4].try_into().unwrap_or_default());
        let package = &entry[8..];
        if u16_at(package, 0x20) != 1 || u16_at(package, 0x30) != 0 || u16_at(package, 0x40) != 0 || u16_at(package, 0x50) != 0 {
            continue;
        }
        let outputs = u64::from_le_bytes(package[0x18..0x20].try_into().unwrap_or_default()) as usize;
        let Some(output) = (outputs != 0).then(|| read(outputs, 0x30)).flatten() else { continue };
        let word = |at: usize| u32::from_le_bytes(output[at..at + 4].try_into().unwrap_or_default());
        let amount = word(8) as i32;
        if word(0) == CASH_ITEM && amount > 0 && word(0xc) == 0 && word(0x14) == 0 {
            out.push(CashPackage { id, amount: i64::from(amount), area: word(4) });
        }
    }
    out
}

fn pick_cash_package(packages: &[CashPackage]) -> Option<(CashPackage, i64)> {
    let best = packages
        .iter()
        .filter(|p| p.amount <= CASH_TARGET)
        .max_by_key(|p| (p.amount, std::cmp::Reverse(p.id)))
        .or_else(|| packages.iter().min_by_key(|p| (p.amount, p.id)))?;
    let times = ((CASH_TARGET + best.amount - 1) / best.amount).clamp(1, CASH_MAX_GRANTS);
    Some((*best, times))
}

fn dollars(n: i64) -> String {
    let digits = n.unsigned_abs().to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    format!("{}${out}", if n < 0 { "-" } else { "" })
}

#[repr(C)]
struct RewardRequest {
    vtable: usize,
    zero: u64,
    reason: u32,
    flag: u8,
    pad: [u8; 3],
    package: u32,
    rest: [u32; 9],
}

fn add_cash(base: usize) -> Result<String, String> {
    type Inventory = unsafe extern "system" fn() -> usize;
    type InventoryId = unsafe extern "system" fn(usize) -> u32;
    type CashIn = unsafe extern "system" fn(u32, u32) -> i64;
    type Grant = unsafe extern "system" fn(usize, *mut u32, *const RewardRequest, *mut u8);
    let inventory = unsafe { game::<Inventory>(base, PLAYER_INVENTORY)() };
    if inventory == 0 {
        return Err("The player has no inventory yet.".to_owned());
    }
    let id_fn = peek(inventory, 8).and_then(|vtable| peek(vtable as usize + 8, 8)).filter(|f| *f != 0).ok_or("Inventory unreadable.")?;
    let inventory_id = unsafe { std::mem::transmute::<usize, InventoryId>(id_fn as usize)(inventory) };
    let Some((package, times)) = pick_cash_package(&cash_packages(base)) else {
        return Err("No cash-only reward package available right now.".to_owned());
    };
    let mut areas = CASH_AREAS.to_vec();
    if package.area != 0 && !areas.contains(&package.area) {
        areas.push(package.area);
    }
    let cash = || areas.iter().map(|area| unsafe { game::<CashIn>(base, CASH_IN)(inventory_id, *area) }).sum::<i64>();
    let before = cash();
    let refused_id = peek(base + NO_TRANSACTION, 4).map(|v| v as u32);
    let request = RewardRequest {
        vtable: base + REWARD_REQUEST,
        zero: 0,
        reason: REWARD_REASON,
        flag: 0,
        pad: [0; 3],
        package: package.id,
        rest: [0; 9],
    };
    let mut taken = 0;
    for _ in 0..times {
        let mut transaction = 0u32;
        let mut flags = 0u8;
        unsafe { game::<Grant>(base, GRANT_REWARD)(inventory, &mut transaction, &request, &mut flags) };
        if Some(transaction) != refused_id {
            taken += 1;
        }
    }
    let after = cash();
    match (taken, after - before) {
        (0, _) => Err(format!("The game refused the cash grant (cash stays {}).", dollars(before))),
        (_, 0) => Ok(format!("Granted {taken}x {} (updates next tick).", dollars(package.amount))),
        (_, gained) => Ok(format!("Cash {} -> {} (+{}).", dollars(before), dollars(after), dollars(gained))),
    }
}

/// Decodes the transmission component's internal gear indices (`+0xd4`, `+0xf4`,
/// `+0xf8`, `+0xe8`, `+0xe4`) into human-readable `(gear, max_gear)` where
/// `-1` = Reverse (`R`), `0` = Neutral (`N`), and `1..=N` = Forward gears.
fn decode_gear(cur_idx: i32, rev_idx: i32, first_fwd: i32, top_fwd: i32, num_fwd: i32) -> (i16, u16) {
    let max_gear = if first_fwd >= 0 && top_fwd >= first_fwd {
        (top_fwd - first_fwd + 1).clamp(1, 20) as u16
    } else {
        num_fwd.clamp(0, 20) as u16
    };
    let gear = if rev_idx >= 0 && cur_idx == rev_idx {
        -1
    } else if first_fwd >= 0 && cur_idx >= first_fwd {
        (cur_idx - first_fwd + 1).clamp(1, 20) as i16
    } else {
        0
    };
    (gear, max_gear)
}

/// Resolves and caches the localized `"Make Model"` display name for `model_hash`.
fn resolve_vehicle_display_name(base: usize, model_hash: u64) -> String {
    if model_hash == 0 {
        return String::new();
    }
    let mut cache = LAST_SPEEDO_VEH_NAME.lock().unwrap_or_else(|e| e.into_inner());
    if cache.0 == model_hash {
        return cache.1.clone();
    }
    type NameHashFn = unsafe extern "system" fn(u64) -> u32;
    // SAFETY: verified at load against retail binary bytes (`SPEEDO_CHECKS`).
    let disp_hash = unsafe { game::<NameHashFn>(base, VEH_GET_DISPLAY_NAME_HASH)(model_hash) };
    let make_hash = unsafe { game::<NameHashFn>(base, VEH_GET_MAKE_NAME_HASH)(model_hash) };
    let name = localized_string(base, disp_hash).unwrap_or_default();
    let make = localized_string(base, make_hash).unwrap_or_default();
    let label = if name.is_empty() {
        make
    } else if make.is_empty() || name.to_ascii_lowercase().starts_with(&make.to_ascii_lowercase()) {
        name
    } else {
        format!("{make} {name}")
    };
    *cache = (model_hash, label.clone());
    label
}

/// Samples live local-player vehicle telemetry on the game's simulation thread
/// (`PHASE = 4`) and publishes it to `victory_gpu::overlay::feed`.
fn sample_vehicle_telemetry(base: usize) {
    if !feed::speedo_enabled() {
        return;
    }
    let ped = peek(base + PLAYER_PED, 8).unwrap_or(0) as usize;
    if ped == 0 {
        feed::publish_vehicle_telemetry(VehicleTelemetry::default());
        return;
    }
    let ped_id = peek(ped + ENTITY_ID, 4).unwrap_or(0) as u32;
    if ped_id == 0 {
        feed::publish_vehicle_telemetry(VehicleTelemetry::default());
        return;
    }
    // SAFETY: `ECS_GetComponent47PayloadIfBit20` verified at load; returns
    // non-null `CVehicle*` only while the ped is currently seated in a vehicle.
    let veh = unsafe { game::<EntityToComponent>(base, PED_VEHICLE_IF_SEATED)(ped_id) };
    if veh == 0 {
        feed::publish_vehicle_telemetry(VehicleTelemetry::default());
        return;
    }
    let veh_id = peek(veh + ENTITY_ID, 4).unwrap_or(0) as u32;
    if veh_id == 0 {
        feed::publish_vehicle_telemetry(VehicleTelemetry::default());
        return;
    }

    let peek_f32 = |addr: usize| -> Option<f32> {
        let v = f32::from_bits(peek(addr, 4)? as u32);
        v.is_finite().then_some(v)
    };

    // 1. Live 3D linear velocity & signed forward velocity (`m/s`).
    #[repr(C, align(16))]
    struct Vec4([f32; 4]);
    let mut vel = Vec4([0.0; 4]);
    // SAFETY: verified at load; runs on game update thread with game TLS.
    let dyn52 = unsafe { game::<EntityToComponent>(base, ECS_DYN_KIND52)(veh_id) };
    if dyn52 != 0 {
        type GetVel = unsafe extern "system" fn(usize, *mut Vec4);
        unsafe { game::<GetVel>(base, ENTITY_GET_VELOCITY)(dyn52, &mut vel) };
    }
    let vx = if vel.0[0].is_finite() { vel.0[0] } else { 0.0 };
    let vy = if vel.0[1].is_finite() { vel.0[1] } else { 0.0 };
    let vz = if vel.0[2].is_finite() { vel.0[2] } else { 0.0 };
    let speed_mps = (vx * vx + vy * vy + vz * vz).sqrt();
    let fwd_x = peek_f32(veh + 0x50).unwrap_or(0.0);
    let fwd_y = peek_f32(veh + 0x54).unwrap_or(1.0);
    let fwd_z = peek_f32(veh + 0x58).unwrap_or(0.0);
    let forward_speed_mps = vx * fwd_x + vy * fwd_y + vz * fwd_z;

    // 2. Engine RPM (`rad/s * 60/(2*pi)` = actual RPM), redline, idle, ignition.
    const RAD_TO_RPM: f32 = 9.549_296;
    let mut has_rpm = false;
    let mut rpm = 0.0f32;
    let mut redline_rpm = 0.0f32;
    let mut idle_rpm = 0.0f32;
    let mut rpm_frac = 0.0f32;
    let mut engine_on = false;
    let parts = unsafe { game::<EntityToComponent>(base, VEHICLE_PARTS)(veh_id) };
    if parts != 0 {
        let eng_count = peek(parts + 0xec, 4).unwrap_or(0) as usize;
        let eng_ptr = peek(parts + 0xf0, 8).unwrap_or(0) as usize;
        if eng_count > 0 && eng_ptr != 0 {
            let mut best_eng = eng_ptr;
            let mut best_rad = -1.0f32;
            for i in 0..eng_count.min(4) {
                let eng = eng_ptr + i * 0x120;
                let cur = peek_f32(eng + 0x34).unwrap_or(0.0);
                if cur > best_rad {
                    best_rad = cur;
                    best_eng = eng;
                }
            }
            let cur_rad = peek_f32(best_eng + 0x34).unwrap_or(0.0).max(0.0);
            let max_rad = peek_f32(best_eng + 0x70).unwrap_or(0.0).max(0.0);
            let min_rad = peek_f32(best_eng + 0x74).unwrap_or(0.0).max(0.0);
            engine_on = peek(best_eng + 0xec, 1).unwrap_or(0) != 0;
            if max_rad > 10.0 {
                has_rpm = true;
                redline_rpm = (max_rad * RAD_TO_RPM).clamp(1_000.0, 25_000.0);
                idle_rpm = (min_rad * RAD_TO_RPM).clamp(0.0, redline_rpm);
                rpm = (cur_rad * RAD_TO_RPM).clamp(0.0, redline_rpm * 1.05);
                rpm_frac = (cur_rad / max_rad).clamp(0.0, 1.0);
            }
        }
    }

    // 3. Transmission gear (`R` / `N` / `1..N`) & max forward gear.
    let mut has_gear = false;
    let mut gear = 0i16;
    let mut max_gear = 0u16;
    let trans = unsafe { game::<EntityToComponent>(base, VEH_TRANSMISSION)(veh_id) };
    if trans != 0 {
        let cur_idx = peek(trans + 0xd4, 4).map(|v| v as u32 as i32).unwrap_or(0);
        let num_fwd = peek(trans + 0xe4, 4).map(|v| v as u32 as i32).unwrap_or(0);
        let top_fwd = peek(trans + 0xe8, 4).map(|v| v as u32 as i32).unwrap_or(0);
        let rev_idx = peek(trans + 0xf4, 4).map(|v| v as u32 as i32).unwrap_or(-1);
        let first_fwd = peek(trans + 0xf8, 4).map(|v| v as u32 as i32).unwrap_or(1);
        let (g, mg) = decode_gear(cur_idx, rev_idx, first_fwd, top_fwd, num_fwd);
        if mg > 0 || rev_idx >= 0 {
            has_gear = true;
            gear = g;
            max_gear = mg;
        }
    }

    // 4. Controls: throttle, brake, handbrake, steering.
    let mut throttle = 0.0f32;
    let mut brake = 0.0f32;
    let mut handbrake = false;
    let mut steering = 0.0f32;
    let ctrl = unsafe { game::<EntityToComponent>(base, VEH_CONTROLS)(veh_id) };
    if ctrl != 0 {
        type CtrlF32 = unsafe extern "system" fn(usize) -> f32;
        type CtrlBool = unsafe extern "system" fn(usize) -> u8;
        let raw_t = unsafe { game::<CtrlF32>(base, VEH_GET_THROTTLE)(ctrl) };
        let raw_b = unsafe { game::<CtrlF32>(base, VEH_GET_BRAKE)(ctrl) };
        let raw_s = unsafe { game::<CtrlF32>(base, VEH_GET_STEERING)(ctrl) };
        if raw_t.is_finite() {
            throttle = raw_t.abs().clamp(0.0, 1.0);
        }
        if raw_b.is_finite() {
            brake = raw_b.abs().clamp(0.0, 1.0);
        }
        if raw_s.is_finite() {
            steering = raw_s.clamp(-1.0, 1.0);
        }
        handbrake = unsafe { game::<CtrlBool>(base, VEH_IS_HANDBRAKE)(ctrl) } != 0;
    }

    // 5. Normalized vehicle health (`FUN_14524fbf0` returns damage fraction: `0.0` = undamaged, `1.0` = wrecked).
    type DamageFrac = unsafe extern "system" fn(u32) -> f32;
    let raw_damage = unsafe { game::<DamageFrac>(base, VEH_GET_HEALTH_FRAC)(veh_id) };
    let health_frac = if raw_damage.is_finite() { (1.0 - raw_damage).clamp(0.0, 1.0) } else { 1.0 };

    // 6. Localized vehicle make & model name (cached per model hash).
    let model_info = peek(veh + 0x20, 8).unwrap_or(0) as usize;
    let model_hash = if model_info != 0 { peek(model_info + 0x60, 8).unwrap_or(0) } else { 0 };
    let vehicle_name = resolve_vehicle_display_name(base, model_hash);

    feed::publish_vehicle_telemetry(VehicleTelemetry {
        in_vehicle: true,
        speed_mps,
        forward_speed_mps,
        has_rpm,
        rpm,
        redline_rpm,
        idle_rpm,
        rpm_frac,
        has_gear,
        gear,
        max_gear,
        throttle,
        brake,
        handbrake,
        steering,
        health_frac,
        engine_on,
        vehicle_name,
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, PAGE_READWRITE, VirtualAlloc, VirtualFree};

    #[test]
    fn the_checks_are_bytes() {
        for c in &CHECKS {
            assert!(!c.hex.is_empty() && c.hex.len() % 2 == 0, "{}", c.what);
            assert_eq!(bytes(c.hex).len() * 2, c.hex.len(), "{}", c.what);
        }
        for cheat in Cheat::ALL {
            for n in ALWAYS.iter().chain(needs(cheat)) {
                assert!(CHECKS.iter().any(|c| c.what == *n), "{n}");
            }
        }
        for n in SPEEDO_CHECKS {
            assert!(CHECKS.iter().any(|c| c.what == n), "missing speedo check: {n}");
        }
        let target = |at: usize, disp_at: usize, next: usize| {
            let b = bytes(CHECKS.iter().find(|c| c.at == at).unwrap().hex);
            let disp = i32::from_le_bytes(b[disp_at..disp_at + 4].try_into().unwrap());
            (at + next).wrapping_add_signed(disp as isize)
        };
        assert_eq!(target(0x301_19a0, 7, 11), PLAYER_PED);
        assert_eq!(target(0x301_19e0, 10, 14), PLAYER_PED);
        assert_eq!(target(0x301_1a91, 3, 7), PLAYER_VEHICLE);
        assert_eq!(target(RUN_IN_PHASE, 0xe, 0x12), 0x6e0_8b2c);
        assert_eq!(target(NEXT_WEATHER, 0xe9, 0xed), WEATHER_FROM);
        assert_eq!(target(NEXT_WEATHER, 0xf8, 0xfc), WEATHER_TO);
        // Immediate weather setter globals
        assert_eq!(target(WEATHER_SET_IMMEDIATE, 8, 12), WEATHER_COUNT);
        assert_eq!(target(WEATHER_SET_IMMEDIATE, 61, 65), WEATHER_FROM);
        assert_eq!(target(WEATHER_SET_IMMEDIATE, 67, 71), WEATHER_TO);
        assert_eq!(target(WEATHER_SET_IMMEDIATE, 89, 93), WEATHER_LOCKED);
        // Weather table lookup globals
        assert_eq!(target(WEATHER_FIND_BY_HASH, 42, 46), WEATHER_COUNT);
        assert_eq!(target(WEATHER_FIND_BY_HASH, 59, 63), WEATHER_TABLE);
        // Snow weather & fallen-snow coverage globals
        assert_eq!(target(FALLEN_SNOW_INIT, 40, 44), FALLEN_SNOW_PTR);
        assert_eq!(target(FALLEN_SNOW_BIND_COV, 3, 7), FALLEN_SNOW_GLOBAL_TEX);
        assert_eq!(target(FALLEN_SNOW_LOAD_TEX, 22, 26), FALLBACK_WHITE_TEX);
        assert_eq!(target(FALLEN_SNOW_GET_WET, 3, 8), FALLEN_SNOW_PARAMS_PRIMARY);
        assert_eq!(target(FALLEN_SNOW_GET_WET2, 3, 7), FALLEN_SNOW_PARAMS_GLOBAL);
        assert_eq!(target(WEATHER_UPDATE_SNOW, 8, 12), WEATHER_SNOW_OVERRIDE);
        assert_eq!(target(WEATHER_TEMP_UPDATE, 18, 22), WEATHER_TEMP_OVERRIDE);
        assert_eq!(target(WEATHER_WETNESS_UPDATE, 10, 14), WEATHER_WETNESS_OVERRIDE);
        assert_eq!(target(WIND_SET_SPEED, 5, 9), WIND_SPEED_BASE);
        assert_eq!(target(WEATHER_PTFX_UPDATE_1, 4, 8), WEATHER_PTFX_DENSITY_OVERRIDE);
        assert_eq!(target(WEATHER_PTFX_UPDATE_2, 4, 8), WEATHER_PTFX_HAIL_OVERRIDE);
        assert_eq!(target(WEATHER_PTFX_UPDATE_2, 57, 61), WEATHER_PTFX_EMITTER_OVERRIDE);
        assert_eq!(target(WEATHER_PTFX_BUILD_GPU, 9, 13), WEATHER_PTFX_EMITTER_COUNT);
        assert_eq!(target(WEATHER_PTFX_STORE_GPU, 8, 12), WEATHER_PTFX_GPU_EMITTER_BUF);
        assert_eq!(target(WEATHER_PTFX_PACK_EMITTERS, 21, 25), WEATHER_PTFX_EMITTERS);
        // Clock & pause global
        assert_eq!(target(ADVANCE_CLOCK, 0x29, 0x2d), CLOCK_TIME);
        assert_eq!(target(CLOCK_UPDATE, 0x9c, 0xa1), CLOCK_PAUSED);
        // Vehicle metadata store & pool base
        assert_eq!(target(VEHMETA_CHECK_SPAWNABLE, 4, 8), VEHMETA_STORE);
        assert_eq!(target(VEHMETA_CHECK_SPAWNABLE, 61, 65), METADATA_POOL_BASE);
        // Outfit, clothing, ItemDatabase & Wardrobe Catalog stores
        assert_eq!(target(OUTFIT_STORE_GET, 13, 17), OUTFIT_STORE);
        assert_eq!(target(CLOTHING_STORE_GET, 26, 30), CLOTHING_STORE);
        assert_eq!(target(ITEMDB_UI_LOOKUP, 0x2e, 0x32), ITEM_DATABASE);
        assert_eq!(target(CATALOG_GET_CATEGORIES, 0x13, 0x17), WARDROBE_CATALOG_DB);
        // Spawner pool, model hash buckets & player
        assert_eq!(target(SPAWN_VEHICLE_CHEAT, 0x62, 0x66), SPAWN_POOL);
        assert_eq!(target(SPAWN_VEHICLE_CHEAT, 0x99, 0x9d), PLAYER_PED);
        assert_eq!(target(MODEL_LOOKUP, 12, 16), MODEL_HASH_BUCKET_COUNT);
        assert_eq!(target(MODEL_LOOKUP, 35, 39), MODEL_HASH_BUCKETS_BASE);
        // Inventory & rewards
        assert_eq!(target(PLAYER_INVENTORY, 3, 7), PLAYER_PED);
        assert_eq!(target(GRANT_REWARD, 0x53, 0x57), NO_TRANSACTION);
        assert_eq!(target(0x1bd_fab0, 0x3c, 0x40), REWARD_REQUEST);
        assert_eq!(target(0x332_fe45, 0xf, 0x13), REWARD_REQUEST);
        assert_eq!(target(0x332_fe45, 3, 7), REWARD_PACKAGES);
        assert_eq!(target(0x1ce_8d10, 0x6d, 0x71), REWARD_PACKAGES);
        assert_eq!(std::mem::size_of::<RewardRequest>(), 0x40);
        assert_eq!(std::mem::offset_of!(RewardRequest, package), 0x18);
        assert_eq!(std::mem::size_of::<ClothingItemId>(), 12);
        assert_eq!(std::mem::size_of::<VehicleSpawnDesc>(), 0x740);
        // Weapon metadata store (`FUN_140081790` reads `DAT_14a922fc0` at +0x15..+0x1c)
        assert_eq!(target(WEAPON_META_LOOKUP, 0x18, 0x1c), WEAPONMETA_STORE);
        assert_eq!(std::mem::size_of::<WeaponGiveRequest>(), 0x90);
        // Native wanted max, weather override, lightning, power-grid blackout & timecycle visual modes
        assert_eq!(target(WANTED_SET_MAX_LEVEL, 8, 12), WANTED_MAX_LEVEL);
        assert_eq!(target(WEATHER_CLEAR_OVERRIDE, 2, 7), WEATHER_OVERRIDE_INDEX);
        assert_eq!(target(FORCE_LIGHTNING_FLASH, 2, 7), LIGHTNING_TRIGGER_FLAG);
        assert_eq!(target(FORCE_LIGHTNING_STRIKE, 4, 12), LIGHTNING_FORCE_TYPE);
        assert_eq!(target(POWERGRID_GET_ZONE_POWER, 15, 19), POWERGRID_ZONE_COUNT);
        assert_eq!(target(POWERGRID_GET_ZONE_POWER, 24, 28), POWERGRID_ZONES);
        assert_eq!(target(TIMECYCLE_SET_MODIFIER, 20, 24), TIMECYCLE_ACTIVE_MOD_IDX);
        assert_eq!(target(TIMECYCLE_CLEAR_MODIFIER, 18, 22), TIMECYCLE_ACTIVE_MOD_IDX);
        // Vehicle tracker pool global (`FUN_14179e7d0` loads `DAT_14abbe7d0` at +26..+33)
        assert_eq!(target(VEH_TRACKER_INIT_POOL_REF, 29, 33), VEHICLE_POOL);
        assert_eq!(joaat("tracker"), VEHICLE_MOD_SLOT_TRACKER);
    }

    #[test]
    fn joaat_matches_known_rage_hashes() {
        // Known RAGE case-insensitive JOAAT32 vectors.
        assert_eq!(joaat("EXTRASUNNY"), joaat("extrasunny"));
        assert_eq!(joaat("CLEAR"), 0x36a83d84);
        assert_eq!(joaat("RAIN"), 0x54a69840);
        assert_eq!(joaat("THUNDER"), 0xb677829f);
        assert_eq!(joaat("OVERCAST"), 0xbb898d2d);
    }

    #[test]
    fn gxt_cleaning_and_disambiguation() {
        assert_eq!(clean_gxt_text("~w~Vice ~h~Shirt~s~"), Some("Vice Shirt".to_owned()));
        assert_eq!(clean_gxt_text("Line1~n~Line2"), Some("Line1 Line2".to_owned()));
        assert_eq!(clean_gxt_text("NULL"), None);
        assert_eq!(clean_gxt_text("   "), None);

        let mut list = vec![
            ClothingEntry { hash: 1, name: "White Tee".into(), category: "Tops".into(), category_hash: 0, is_outfit: false },
            ClothingEntry { hash: 2, name: "White Tee".into(), category: "Tops".into(), category_hash: 0, is_outfit: false },
            ClothingEntry { hash: 3, name: "Blue Jeans".into(), category: "Pants".into(), category_hash: 0, is_outfit: false },
        ];
        disambiguate_clothing_names(&mut list);
        assert_eq!(list[0].name, "White Tee");
        assert_eq!(list[1].name, "White Tee (2)");
        assert_eq!(list[2].name, "Blue Jeans");

        let mut weapons = vec![
            WeaponEntry { hash: 1, name: "Pistol".into(), category: "Pistols".into(), has_ammo: true },
            WeaponEntry { hash: 2, name: "Pistol".into(), category: "Pistols".into(), has_ammo: true },
            WeaponEntry { hash: 3, name: "Knife".into(), category: "Melee".into(), has_ammo: false },
        ];
        disambiguate_weapon_names(&mut weapons);
        assert_eq!(weapons[0].name, "Pistol");
        assert_eq!(weapons[1].name, "Pistol (2)");
        assert_eq!(weapons[2].name, "Knife");
        assert_eq!(known_weapon_category_label(joaat("GROUP_PISTOL")), Some("Pistols"));
        assert_eq!(known_weapon_category_label(joaat("GROUP_SHOTGUN")), Some("Shotguns"));
        assert_eq!(known_weapon_category_label(joaat("GROUP_MELEE")), Some("Melee"));
    }

    #[test]
    fn dollars_have_separators() {
        assert_eq!(dollars(0), "$0");
        assert_eq!(dollars(999), "$999");
        assert_eq!(dollars(100_000), "$100,000");
        assert_eq!(dollars(-1_234_567), "-$1,234,567");
    }

    #[test]
    fn the_cash_package_is_the_largest_up_to_the_target() {
        let p = |id, amount| CashPackage { id, amount, area: 0 };
        assert_eq!(pick_cash_package(&[]), None);
        assert_eq!(pick_cash_package(&[p(1, 500), p(2, 5000), p(3, 250_000)]), Some((p(2, 5000), 20)));
        assert_eq!(pick_cash_package(&[p(1, 100)]), Some((p(1, 100), 20)));
        assert_eq!(pick_cash_package(&[p(1, 30_000)]), Some((p(1, 30_000), 4)));
        assert_eq!(pick_cash_package(&[p(3, 250_000), p(4, 150_000)]), Some((p(4, 150_000), 1)));
    }

    struct Fake {
        base: usize,
    }

    impl Fake {
        fn new() -> Fake {
            let base = unsafe { VirtualAlloc(std::ptr::null(), SPAWN_POOL + 0x1000, MEM_RESERVE, PAGE_READWRITE) } as usize;
            assert_ne!(base, 0);
            Fake { base }
        }

        fn write(&self, at: usize, bytes: &[u8]) {
            let start = (self.base + at) & !0xfff;
            let end = (self.base + at + bytes.len() + 0xfff) & !0xfff;
            unsafe {
                assert!(!VirtualAlloc(start as *const _, end - start, MEM_COMMIT, PAGE_EXECUTE_READWRITE).is_null());
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), (self.base + at) as *mut u8, bytes.len());
            }
        }
    }

    impl Drop for Fake {
        fn drop(&mut self) {
            unsafe { VirtualFree(self.base as *mut _, 0, MEM_RELEASE) };
        }
    }

    #[test]
    fn a_cheat_is_offered_only_on_the_expected_code() {
        let fake = Fake::new();
        assert!(verify(fake.base).iter().all(|(_, a)| a.is_err()));
        for c in &CHECKS {
            fake.write(c.at, &bytes(c.hex));
        }
        assert!(verify(fake.base).iter().all(|(_, a)| a.is_ok()));
        fake.write(NEXT_WEATHER + 3, &[0x90]);
        let allowed = verify(fake.base);
        for (cheat, a) in &allowed {
            if *cheat == Cheat::NextWeather {
                assert!(a.as_ref().unwrap_err().contains("next weather"));
            } else {
                assert!(a.is_ok(), "{cheat:?}");
            }
        }
        let n = bytes(CHECKS[0].hex).len();
        let code = unsafe { std::slice::from_raw_parts_mut((fake.base + RUN_IN_PHASE) as *mut u8, n) };
        assert_eq!(victory_loader::redirect_code(code, fake.base + RUN_IN_PHASE, 12).unwrap(), 2);
        assert_ne!(code, &bytes(CHECKS[0].hex)[..]);
        let next_w = CHECKS.iter().find(|c| c.at == NEXT_WEATHER).unwrap();
        fake.write(NEXT_WEATHER + 3, &bytes(&next_w.hex[6..8]));
        assert!(verify(fake.base).iter().all(|(_, a)| a.is_ok()));
        fake.write(RUN_IN_PHASE + 0xc, &[0x90]);
        assert!(verify(fake.base).iter().all(|(_, a)| a.as_ref().is_err_and(|w| w.contains("task queue"))));
    }

    #[test]
    fn a_thread_has_the_games_queues_by_the_redirected_block() {
        let mut queues = [0usize; 8];
        let mut block = vec![0u8; 0x1408];
        let mut tls = [0usize; 16];
        block[8] = 1;
        block[0x1400..0x1408].copy_from_slice(&(queues.as_ptr() as usize).to_le_bytes());
        tls[12] = block.as_ptr() as usize;
        assert!(!block_has_queues(tls.as_ptr() as usize, 12, None));
        queues[PHASE as usize] = 0x1234;
        assert!(block_has_queues(std::hint::black_box(tls.as_ptr() as usize), 12, None));
        assert!(!block_has_queues(tls.as_ptr() as usize, 0, None));
        block[8] = 0;
        assert!(!block_has_queues(std::hint::black_box(tls.as_ptr() as usize), 12, None));
        std::hint::black_box((&mut queues, &mut tls));
    }

    #[test]
    fn a_queued_cheat_runs_the_games_function_and_reads_back() {
        let fake = Fake::new();
        let b = fake.base;
        fake.write(RUN_IN_PHASE, &[0x48, 0x8b, 0x0a, 0xff, 0x62, 0x08]);
        // Fake weather step + empty weather table for refresh
        let mut step = vec![0x48, 0xb8];
        step.extend(((b + WEATHER_FROM) as u64).to_le_bytes());
        step.extend([0xc7, 0x00, 7, 0, 0, 0, 0xc7, 0x40, 0x04, 8, 0, 0, 0, 0xc3]);
        fake.write(NEXT_WEATHER, &step);
        fake.write(WEATHER_FROM, &[3, 0, 0, 0, 3, 0, 0, 0]);
        fake.write(WEATHER_COUNT, &[0, 0, 0, 0]);
        fake.write(WEATHER_TABLE, &[0; 8]);
        fake.write(WEATHER_LOCKED, &[0]);
        BASE.store(b, Relaxed);
        queue(b, Cheat::NextWeather);
        assert_eq!(feed::last_cheat_outcome(Cheat::NextWeather), Some((Outcome::Applied, "Weather 3/3 -> 7/8.".to_owned())));

        // Clock
        let mut advance = vec![0x48, 0xb8];
        advance.extend(((b + CLOCK_TIME) as u64).to_le_bytes());
        advance.extend([0x89, 0x08, 0xc7, 0x40, 0x04, 0, 0, 0, 0, 0xc3]);
        fake.write(ADVANCE_CLOCK, &advance);
        fake.write(CLOCK_TIME, &[14, 0, 0, 0, 37, 0, 0, 0]);
        queue(b, Cheat::SetHour(21));
        assert_eq!(feed::last_cheat_outcome(Cheat::SetHour(0)), Some((Outcome::Applied, "Clock 14:37 -> 21:00.".to_owned())));

        // Freeze time
        fake.write(CLOCK_PAUSED, &[0]);
        queue(b, Cheat::FreezeTime(true));
        assert_eq!(peek(b + CLOCK_PAUSED, 1), Some(1));
        queue(b, Cheat::FreezeTime(false));
        assert_eq!(peek(b + CLOCK_PAUSED, 1), Some(0));

        // No player yet
        fake.write(PLAYER_PED, &[0; 8]);
        queue(b, Cheat::ClearWanted);
        assert_eq!(feed::last_cheat_outcome(Cheat::ClearWanted).map(|d| d.0), Some(Outcome::Refused));
    }

    #[test]
    fn obfuscated_infinite_ammo_round_trips_for_all_keys() {
        for key in 0u8..=255 {
            let enc_on = encode_obfuscated_inf_ammo(key, true);
            assert!(decode_obfuscated_inf_ammo(key, enc_on), "key={key:#x} on");
            let enc_off = encode_obfuscated_inf_ammo(key, false);
            assert!(!decode_obfuscated_inf_ammo(key, enc_off), "key={key:#x} off");
            // Verify `b & 1 == 0` when ON so `FUN_1414f2070` skips the vtable+0xa8 call.
            let c = key.rotate_left(1);
            let b_on = (enc_on ^ c).rotate_left(4).rotate_left(u32::from((c & 3) + 5));
            assert_eq!(b_on & 1, 0, "key={key:#x} b_on={b_on:#x}");
        }
    }

    #[test]
    fn obfuscated_health_layer_invincibility_matches_engine_formula() {
        for key in 0u8..=255 {
            let c = key.rotate_left(1);
            let lo = u32::from(c & 3);
            let inv = encode_layer_invincible(key, true);
            let dec_inv = ((u32::from(inv ^ c) >> (lo ^ 3)) | (u32::from(inv ^ c) << (lo + 5))) as u8;
            assert_eq!(dec_inv, 0xef, "key={key:#x} inv");
            let mort = encode_layer_invincible(key, false);
            let dec_mort = ((u32::from(mort ^ c) >> (lo ^ 3)) | (u32::from(mort ^ c) << (lo + 5))) as u8;
            assert_eq!(dec_mort, 0xff, "key={key:#x} mort");
        }
    }

    #[test]
    fn gravity_jump_height_scaling_preserves_launch_speed_in_low_and_zero_g() {
        assert_eq!(gravity_jump_height_scale(-9.8), 1.0);
        assert_eq!(gravity_jump_height_scale(-19.6), 1.0);
        assert!((gravity_jump_height_scale(-1.62) - (9.8 / 1.62)).abs() < 1e-3);
        assert_eq!(gravity_jump_height_scale(0.0), 120.0);
        assert_eq!(gravity_jump_height_scale(9.8), 8.0);
    }

    #[test]
    fn decode_gear_maps_reverse_neutral_and_forward_indices() {
        // Layout A: 0=R, 1=1st..6=6th
        assert_eq!(decode_gear(0, 0, 1, 6, 6), (-1, 6));
        assert_eq!(decode_gear(1, 0, 1, 6, 6), (1, 6));
        assert_eq!(decode_gear(6, 0, 1, 6, 6), (6, 6));
        // Layout B: 0=R, 1=N, 2=1st..7=6th
        assert_eq!(decode_gear(0, 0, 2, 7, 6), (-1, 6));
        assert_eq!(decode_gear(1, 0, 2, 7, 6), (0, 6));
        assert_eq!(decode_gear(2, 0, 2, 7, 6), (1, 6));
        assert_eq!(decode_gear(5, 0, 2, 7, 6), (4, 6));
        // Layout C: 0=P, 1=R, 2=N, 3=1st..10=8th
        assert_eq!(decode_gear(1, 1, 3, 10, 8), (-1, 8));
        assert_eq!(decode_gear(2, 1, 3, 10, 8), (0, 8));
        assert_eq!(decode_gear(3, 1, 3, 10, 8), (1, 8));
        assert_eq!(decode_gear(10, 1, 3, 10, 8), (8, 8));
    }

    #[test]
    fn known_ped_species_matches_engine_hashes() {
        assert_eq!(joaat("SPECIES_human"), PED_SPECIES_HUMAN);
        assert_eq!(known_ped_species_label(0x43f8_c23f), Some("Deer"));
        assert_eq!(known_ped_species_label(joaat("SPECIES_alligator")), Some("Alligator"));
        assert_eq!(known_ped_species_label(joaat("SPECIES_panther")), Some("Panther"));
        assert_eq!(known_ped_species_label(joaat("SPECIES_flamingo")), Some("Flamingo"));
        assert_eq!(known_ped_species_label(joaat("SPECIES_shark")), Some("Shark"));
    }

    #[test]
    fn freecam_syncs_active_camera_transform_and_clears_velocity_on_exit() {
        let fake = Fake::new();
        fake.write(ACTIVE_CAMERA_TRANSFORM, &[0u8; 0x60]);
        fake.write(ACTIVE_CAMERA_VEL_DELTA, &[0u8; 16]);
        fake.write(ACTIVE_CAMERA_VELOCITY, &[0u8; 16]);

        let basis = [
            [1.0_f32, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [12.5, -7.25, -18.0, f32::from_bits(0x0002_0001)],
        ];
        sync_freecam_active_camera(fake.base, basis, [0.5, -0.25, -1.0], [500.0, -300.0, -15.0], 78.0);

        let read_vec4 = |rva: usize| -> [f32; 4] {
            // SAFETY: committed inside `fake`.
            unsafe { std::ptr::read_volatile((fake.base + rva) as *const [f32; 4]) }
        };
        assert_eq!(read_vec4(ACTIVE_CAMERA_TRANSFORM), basis[0]);
        assert_eq!(read_vec4(ACTIVE_CAMERA_TRANSFORM + 0x10), basis[1]);
        assert_eq!(read_vec4(ACTIVE_CAMERA_TRANSFORM + 0x20), basis[2]);
        assert_eq!(read_vec4(ACTIVE_CAMERA_TRANSFORM + 0x30).map(f32::to_bits), basis[3].map(f32::to_bits));
        let fov = unsafe { std::ptr::read_volatile((fake.base + ACTIVE_CAMERA_TRANSFORM + 0x50) as *const f32) };
        assert_eq!(fov, 78.0);
        assert_eq!(read_vec4(ACTIVE_CAMERA_VEL_DELTA), [0.5, -0.25, -1.0, 0.0]);
        assert_eq!(read_vec4(ACTIVE_CAMERA_VELOCITY), [250.0, -250.0, -15.0, 0.0]);

        clear_freecam_active_camera_velocity(fake.base);
        assert_eq!(read_vec4(ACTIVE_CAMERA_VEL_DELTA), [0.0; 4]);
        assert_eq!(read_vec4(ACTIVE_CAMERA_VELOCITY), [0.0; 4]);
    }
}
