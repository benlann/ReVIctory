//! Native in-game Local Radio for ReVIctory:
//! - Streams MP3/FLAC/WAV/OGG/M4A/AAC/WMA from any user music folder via Windows Media Foundation.
//! - Auto-detects `%USERPROFILE%\Documents\Rockstar Games\GTAV Enhanced\User Music`,
//!   `%USERPROFILE%\Documents\Rockstar Games\GTA V\User Music`, or `%USERPROFILE%\Music`,
//!   and lets the user pick any directory live in `F1 -> Local Radio` or via `VICTORY_RADIO_DIR`.
//! - Syncs with vehicle occupancy (`PLAYER_VEHICLE`) and active XMA radio streams (`Radio OFF = Local Music`).

use std::collections::VecDeque;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use victory_gpu::overlay::feed::{self, RadioCommand, RadioMode, RadioSnapshot};
use windows::Win32::Media::Audio::{
    CALLBACK_NULL, HWAVEOUT, WAVE_FORMAT_PCM, WAVE_MAPPER, WAVEFORMATEX, WAVEHDR, waveOutClose,
    waveOutOpen, waveOutPrepareHeader, waveOutReset, waveOutUnprepareHeader,
    waveOutWrite,
};
use windows::Win32::Foundation::HWND;
use windows::Win32::Media::MediaFoundation::{
    IMFAttributes,
    IMFMediaBuffer, IMFMediaType, IMFSample, IMFSourceReader, MF_MT_AUDIO_BITS_PER_SAMPLE,
    MF_MT_AUDIO_NUM_CHANNELS, MF_MT_AUDIO_SAMPLES_PER_SECOND, MF_MT_MAJOR_TYPE, MF_MT_SUBTYPE,
    MF_PD_DURATION, MF_SOURCE_READER_FIRST_AUDIO_STREAM, MF_SOURCE_READER_MEDIASOURCE,
    MF_SOURCE_READERF_ENDOFSTREAM, MF_VERSION,
    MFAudioFormat_PCM, MFCreateMediaType, MFCreateSourceReaderFromURL, MFMediaType_Audio,
    MFShutdown, MFStartup, MFSTARTUP_NOSOCKET,
};
use windows::Win32::System::Com::StructuredStorage::PROPVARIANT;
use windows::Win32::System::Com::{
    CLSCTX_ALL, COINIT_APARTMENTTHREADED, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx,
    CoTaskMemFree, CoUninitialize,
};
use windows::Win32::UI::Shell::{
    FOS_FORCEFILESYSTEM, FOS_PATHMUSTEXIST, FOS_PICKFOLDERS, FileOpenDialog, IFileOpenDialog,
    SIGDN_FILESYSPATH,
};
use windows::core::{GUID, HSTRING, IUnknown};
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, VK_CONTROL, VK_DOWN, VK_F10, VK_F12, VK_SHIFT, VK_UP,
};

use crate::modules::{apu, audio};
use crate::title_settings::peek;

/// `[+0xab760c8]`: `g_pLocalPlayerVehicle`.
const PLAYER_VEHICLE: usize = 0xab7_60c8;

static BASE: AtomicUsize = AtomicUsize::new(0);
static STARTED: AtomicBool = AtomicBool::new(false);
static ENABLED: AtomicBool = AtomicBool::new(true);
static DUCKED: AtomicBool = AtomicBool::new(false);
static VOLUME_PCT: AtomicU8 = AtomicU8::new(75);
static EFFECTIVE_VOLUME_PCT: AtomicU8 = AtomicU8::new(75);
static USER_PAUSED: AtomicBool = AtomicBool::new(false);
static SHUFFLE: AtomicBool = AtomicBool::new(true);
static FOLDER_REV: AtomicU64 = AtomicU64::new(1);
static BROWSING: AtomicBool = AtomicBool::new(false);

#[derive(Clone, Debug)]
struct Track {
    title: String,
    path: PathBuf,
    duration_ms: u64,
}

struct RadioState {
    folder: Option<PathBuf>,
    tracks: Vec<Track>,
    order: Vec<usize>,
    cursor: usize,
    mode: RadioMode,
    in_vehicle: bool,
    game_radio_active: bool,
    opus_stereo: u32,
    opus_mono: u32,
    opus_voice: u32,
    opus_mask: u32,
    engaged: bool,
    playing: bool,
    rng_state: u64,
    toast_text: String,
    toast_until: Option<Instant>,
    last_announced_idx: Option<usize>,
    broadcast_origin: Instant,
    broadcast_base_ms: u64,
}

impl RadioState {
    fn new() -> Self {
        let folder = resolve_music_dir();
        let (enabled, mode, volume, shuffle) = load_config();
        ENABLED.store(enabled, Relaxed);
        VOLUME_PCT.store(volume, Relaxed);
        EFFECTIVE_VOLUME_PCT.store(volume, Relaxed);
        SHUFFLE.store(shuffle, Relaxed);
        let seed = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0x9E37_79B9_7F4A_7C15, |d| d.as_nanos() as u64 | 1);
        let mut st = Self {
            folder,
            tracks: Vec::new(),
            order: Vec::new(),
            cursor: 0,
            mode,
            in_vehicle: false,
            game_radio_active: false,
            opus_stereo: 0,
            opus_mono: 0,
            opus_voice: 0,
            opus_mask: 0,
            engaged: false,
            playing: false,
            rng_state: seed,
            toast_text: String::new(),
            toast_until: None,
            last_announced_idx: None,
            broadcast_origin: Instant::now(),
            broadcast_base_ms: 0,
        };
        st.scan_tracks();
        st.randomize_broadcast_phase();
        st
    }

    fn next_rand(&mut self) -> u64 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x.max(1);
        self.rng_state
    }

    fn scan_tracks(&mut self) {
        let mut found = Vec::new();
        if let Some(dir) = self.folder.as_ref() {
            collect_audio_files(dir, &mut found, 0);
            found.sort_by(|a, b| a.title.to_lowercase().cmp(&b.title.to_lowercase()));
            tracing::info!(
                dir = %dir.display(),
                tracks = found.len(),
                "local radio: scanned music library"
            );
        }
        self.tracks = found;
        self.rebuild_order(None);
        self.randomize_broadcast_phase();
    }

    fn total_playlist_ms(&self) -> u64 {
        self.order
            .iter()
            .filter_map(|&idx| self.tracks.get(idx))
            .map(|t| t.duration_ms.max(1_000))
            .sum()
    }

    fn randomize_broadcast_phase(&mut self) {
        let total = self.total_playlist_ms();
        self.broadcast_origin = Instant::now();
        self.broadcast_base_ms = if total > 0 {
            self.next_rand() % total
        } else {
            0
        };
    }

    fn sync_broadcast_to_cursor(&mut self, offset_ms: u64) {
        let mut prefix_ms = 0u64;
        for (pos, &idx) in self.order.iter().enumerate() {
            if pos == self.cursor {
                break;
            }
            if let Some(t) = self.tracks.get(idx) {
                prefix_ms = prefix_ms.saturating_add(t.duration_ms.max(1_000));
            }
        }
        self.broadcast_origin = Instant::now();
        self.broadcast_base_ms = prefix_ms.saturating_add(offset_ms);
    }

    fn live_broadcast_position(&self) -> Option<(usize, PathBuf, String, u64)> {
        let total = self.total_playlist_ms();
        if total == 0 || self.order.is_empty() {
            return None;
        }
        let elapsed = self.broadcast_origin.elapsed().as_millis() as u64;
        let mut pos_ms = self.broadcast_base_ms.wrapping_add(elapsed) % total;
        for (order_pos, &track_idx) in self.order.iter().enumerate() {
            let Some(track) = self.tracks.get(track_idx) else { continue };
            let dur = track.duration_ms.max(1_000);
            if pos_ms < dur {
                return Some((order_pos, track.path.clone(), track.title.clone(), pos_ms));
            }
            pos_ms -= dur;
        }
        let first_idx = self.order[0];
        let track = self.tracks.get(first_idx)?;
        Some((0, track.path.clone(), track.title.clone(), 0))
    }

    fn rebuild_order(&mut self, keep_track_idx: Option<usize>) {
        let n = self.tracks.len();
        self.order = (0..n).collect();
        if SHUFFLE.load(Relaxed) && n > 1 {
            for i in (1..n).rev() {
                let j = (self.next_rand() as usize) % (i + 1);
                self.order.swap(i, j);
            }
        }
        if let Some(target) = keep_track_idx
            && let Some(pos) = self.order.iter().position(|&idx| idx == target)
        {
            self.cursor = pos;
        } else {
            self.cursor = 0;
        }
    }

    fn current_track_index(&self) -> Option<usize> {
        self.order.get(self.cursor).copied()
    }

    fn current_track(&self) -> Option<&Track> {
        self.current_track_index().and_then(|idx| self.tracks.get(idx))
    }

    fn show_toast(&mut self, msg: impl Into<String>) {
        self.toast_text = msg.into();
        self.toast_until = Some(Instant::now() + Duration::from_secs(4));
    }

    fn compute_engaged(&self) -> bool {
        match self.mode {
            RadioMode::RadioOff => self.in_vehicle && !self.game_radio_active,
            RadioMode::AnyVehicle => self.in_vehicle,
            RadioMode::AlwaysOn => true,
            RadioMode::Manual => self.playing,
        }
    }

    fn advance(&mut self, delta: isize) {
        let n = self.order.len();
        if n == 0 {
            return;
        }
        let next = (self.cursor as isize + delta).rem_euclid(n as isize) as usize;
        self.cursor = next;
        self.last_announced_idx = None;
    }

    fn snapshot(&self) -> RadioSnapshot {
        let now = Instant::now();
        let (toast_text, toast_alpha) = match self.toast_until {
            Some(until) if until > now => {
                let rem = (until - now).as_secs_f32();
                let alpha = (rem / 0.6).min(1.0);
                (Some(self.toast_text.clone()), alpha)
            }
            _ => (None, 0.0),
        };
        let cur_idx = self.current_track_index().unwrap_or(0);
        let cur_title = self
            .current_track()
            .map(|t| t.title.clone())
            .unwrap_or_else(|| {
                if self.folder.is_none() {
                    "No music folder selected — click Browse... to choose a folder".to_owned()
                } else {
                    "No audio files found in selected folder".to_owned()
                }
            });
        RadioSnapshot {
            enabled: ENABLED.load(Relaxed),
            ducked: DUCKED.load(Relaxed),
            playing: self.playing,
            user_paused: USER_PAUSED.load(Relaxed),
            in_vehicle: self.in_vehicle,
            game_radio_active: self.game_radio_active,
            opus_stereo: self.opus_stereo,
            opus_mono: self.opus_mono,
            opus_voice: self.opus_voice,
            opus_mask: self.opus_mask,
            engaged: self.engaged,
            mode: self.mode,
            shuffle: SHUFFLE.load(Relaxed),
            volume: VOLUME_PCT.load(Relaxed),
            track_index: cur_idx,
            track_count: self.tracks.len(),
            track_title: cur_title,
            folder_path: self.folder.as_ref().map(|p| p.display().to_string()).unwrap_or_default(),
            folder_revision: FOLDER_REV.load(Relaxed),
            tracks: self.tracks.iter().map(|t| t.title.clone()).collect(),
            toast_text,
            toast_alpha,
        }
    }
}

static STATE: OnceLock<Mutex<RadioState>> = OnceLock::new();

fn state() -> &'static Mutex<RadioState> {
    STATE.get_or_init(|| Mutex::new(RadioState::new()))
}

enum PlayerMsg {
    LoadTrack { path: PathBuf, seek_ms: u64 },
    StopAndClear,
    SetPlaying(bool),
}

static PLAYER_TX: OnceLock<Mutex<VecDeque<PlayerMsg>>> = OnceLock::new();

fn send_player(msg: PlayerMsg) {
    let q = PLAYER_TX.get_or_init(|| Mutex::new(VecDeque::new()));
    q.lock().unwrap_or_else(|e| e.into_inner()).push_back(msg);
}

fn take_player_msgs() -> Vec<PlayerMsg> {
    let q = PLAYER_TX.get_or_init(|| Mutex::new(VecDeque::new()));
    q.lock().unwrap_or_else(|e| e.into_inner()).drain(..).collect()
}

fn resolve_music_dir() -> Option<PathBuf> {
    if let Ok(env_dir) = std::env::var("VICTORY_RADIO_DIR") {
        let trimmed = env_dir.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed));
        }
    }
    read_config_dir()
}

fn config_path() -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.join("local_radio.txt")))
        .unwrap_or_else(|| PathBuf::from("local_radio.txt"))
}

fn read_config_dir() -> Option<PathBuf> {
    let raw = fs::read_to_string(config_path()).ok()?;
    for line in raw.lines() {
        if let Some((k, v)) = line.split_once('=')
            && k.trim() == "dir"
            && !v.trim().is_empty()
        {
            return Some(PathBuf::from(v.trim()));
        }
    }
    None
}

fn load_config() -> (bool, RadioMode, u8, bool) {
    let mut enabled = true;
    let mut mode = RadioMode::RadioOff;
    let mut vol = 75u8;
    let mut shuffle = true;
    if let Ok(raw) = fs::read_to_string(config_path()) {
        for line in raw.lines() {
            let Some((k, v)) = line.split_once('=') else { continue };
            match k.trim() {
                "enabled" => enabled = v.trim() != "0",
                "mode" => mode = RadioMode::from_str_key(v.trim()),
                "volume" => vol = v.trim().parse::<u8>().unwrap_or(75).min(100),
                "shuffle" => shuffle = v.trim() != "0",
                _ => {}
            }
        }
    }
    (enabled, mode, vol, shuffle)
}

fn save_config(st: &RadioState) {
    let dir_str = st.folder.as_ref().map(|p| p.display().to_string()).unwrap_or_default();
    let body = format!(
        "enabled={}\ndir={}\nmode={}\nvolume={}\nshuffle={}\n",
        u8::from(ENABLED.load(Relaxed)),
        dir_str,
        st.mode.as_str_key(),
        VOLUME_PCT.load(Relaxed),
        u8::from(SHUFFLE.load(Relaxed))
    );
    let _ = fs::write(config_path(), body);
}

fn collect_audio_files(dir: &Path, out: &mut Vec<Track>, depth: usize) {
    if depth > 4 {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_audio_files(&path, out, depth + 1);
            continue;
        }
        let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
            continue;
        };
        if matches!(
            ext.to_ascii_lowercase().as_str(),
            "mp3" | "flac" | "wav" | "ogg" | "m4a" | "aac" | "wma"
        ) {
            let title = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("Unknown Track")
                .to_owned();
            let duration_ms = probe_track_duration_ms(&path);
            out.push(Track { title, path, duration_ms });
        }
    }
}

fn pick_folder_dialog() -> Option<PathBuf> {
    // SAFETY: Runs on a dedicated STA thread to show the standard Windows folder picker.
    unsafe {
        let _ = CoInitializeEx(None, COINIT_APARTMENTTHREADED);
        let result = (|| -> Option<PathBuf> {
            let dialog: IFileOpenDialog =
                CoCreateInstance(&FileOpenDialog, None::<&IUnknown>, CLSCTX_ALL).ok()?;
            let opts = dialog.GetOptions().ok()?;
            dialog
                .SetOptions(opts | FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM | FOS_PATHMUSTEXIST)
                .ok()?;
            dialog.SetTitle(&HSTRING::from("Select Local Radio Music Folder")).ok()?;
            dialog.Show(Some(HWND::default())).ok()?;
            let item = dialog.GetResult().ok()?;
            let pwstr = item.GetDisplayName(SIGDN_FILESYSPATH).ok()?;
            let selected = pwstr.to_string().ok().map(PathBuf::from);
            CoTaskMemFree(Some(pwstr.0 as *const _));
            selected
        })();
        CoUninitialize();
        result
    }
}

/// Starts the background Local Radio controller and Windows Media Foundation playback thread.
pub fn start(image_base: usize) {
    if image_base != 0 {
        BASE.store(image_base, Relaxed);
    }
    if STARTED.swap(true, Relaxed) {
        return;
    }
    let _ = state();
    let _ = std::thread::Builder::new()
        .name("victory-local-radio-ctrl".into())
        .spawn(|| {
            let mut keys = KeyEdges::default();
            loop {
                tick_controller(&mut keys);
                std::thread::sleep(Duration::from_millis(45));
            }
        });
    let _ = std::thread::Builder::new()
        .name("victory-local-radio-audio".into())
        .spawn(audio_worker_main);
}

#[derive(Default)]
struct KeyEdges {
    f10: bool,
    f12: bool,
    vol_up: bool,
    vol_down: bool,
}

fn key_pressed(vk: i32) -> bool {
    // SAFETY: Win32 query; high bit indicates key is down.
    unsafe { (GetAsyncKeyState(vk) as u16 & 0x8000) != 0 }
}

fn tick_controller(keys: &mut KeyEdges) {
    let f10 = key_pressed(i32::from(VK_F10));
    let f12 = key_pressed(i32::from(VK_F12));
    let shift = key_pressed(i32::from(VK_SHIFT));
    let ctrl = key_pressed(i32::from(VK_CONTROL));
    let up = ctrl && key_pressed(i32::from(VK_UP));
    let down = ctrl && key_pressed(i32::from(VK_DOWN));

    let f10_edge = f10 && !keys.f10;
    let f12_edge = f12 && !keys.f12;
    let up_edge = up && !keys.vol_up;
    let down_edge = down && !keys.vol_down;
    keys.f10 = f10;
    keys.f12 = f12;
    keys.vol_up = up;
    keys.vol_down = down;

    let base = BASE.load(Relaxed);
    let in_vehicle = if base != 0 {
        peek(base + PLAYER_VEHICLE, 8).unwrap_or(0) != 0
    } else {
        false
    };
    let (live_radio_stereo, live_conv_stereo, live_voice, radio_mask) = apu::opus_telemetry();
    let game_radio_active = audio::radio_stream_active() || live_conv_stereo > 0;
    let dialogue_active = live_voice > 0;

    let mut st = state().lock().unwrap_or_else(|e| e.into_inner());
    st.in_vehicle = in_vehicle;
    st.game_radio_active = game_radio_active;
    st.opus_stereo = live_radio_stereo;
    st.opus_mono = live_conv_stereo;
    st.opus_voice = live_voice;
    st.opus_mask = radio_mask;

    for cmd in feed::take_radio_commands() {
        apply_command(&mut st, cmd);
    }

    if !ENABLED.load(Relaxed) {
        if st.playing {
            st.playing = false;
            send_player(PlayerMsg::StopAndClear);
        }
        st.engaged = false;
        DUCKED.store(false, Relaxed);
        feed::publish_radio(st.snapshot());
        return;
    }

    let was_ducked = DUCKED.swap(dialogue_active, Relaxed);
    if dialogue_active != was_ducked {
        let base_vol = VOLUME_PCT.load(Relaxed);
        let eff_vol = if dialogue_active { (base_vol / 5).max(3) } else { base_vol };
        EFFECTIVE_VOLUME_PCT.store(eff_vol, Relaxed);
    }

    if f10_edge {
        apply_command(&mut st, RadioCommand::TogglePlayPause);
    }
    if f12_edge {
        if shift {
            apply_command(&mut st, RadioCommand::Prev);
        } else {
            apply_command(&mut st, RadioCommand::Next);
        }
    }
    if up_edge {
        let next_v = VOLUME_PCT.load(Relaxed).saturating_add(10).min(100);
        apply_command(&mut st, RadioCommand::SetVolume(next_v));
    }
    if down_edge {
        let next_v = VOLUME_PCT.load(Relaxed).saturating_sub(10);
        apply_command(&mut st, RadioCommand::SetVolume(next_v));
    }

    let prev_engaged = st.engaged;
    let next_engaged = st.compute_engaged();
    st.engaged = next_engaged;

    if next_engaged && !prev_engaged {
        USER_PAUSED.store(false, Relaxed);
    }

    let should_play = match st.mode {
        RadioMode::Manual => !USER_PAUSED.load(Relaxed) && !st.tracks.is_empty(),
        _ => next_engaged && !USER_PAUSED.load(Relaxed) && !st.tracks.is_empty(),
    };

    if should_play != st.playing {
        st.playing = should_play;
        send_player(PlayerMsg::SetPlaying(should_play));
        if should_play {
            if st.mode == RadioMode::Manual {
                if let Some(idx) = st.current_track_index()
                    && st.last_announced_idx != Some(idx)
                    && let Some(track) = st.tracks.get(idx).cloned()
                {
                    st.last_announced_idx = Some(idx);
                    send_player(PlayerMsg::LoadTrack {
                        path: track.path,
                        seek_ms: 0,
                    });
                    st.show_toast(format!("Now Playing: {}", track.title));
                }
            } else if let Some((order_pos, path, title, seek_ms)) = st.live_broadcast_position() {
                st.cursor = order_pos;
                st.last_announced_idx = st.current_track_index();
                send_player(PlayerMsg::LoadTrack { path, seek_ms });
                if seek_ms >= 3_000 {
                    let secs = seek_ms / 1_000;
                    st.show_toast(format!("Now Playing: {} ({}:{:02})", title, secs / 60, secs % 60));
                } else {
                    st.show_toast(format!("Now Playing: {}", title));
                }
            }
        }
    }

    feed::publish_radio(st.snapshot());
}

fn apply_folder_change(st: &mut RadioState, new_dir: PathBuf) {
    let trimmed = new_dir.to_string_lossy().trim().trim_matches('"').to_owned();
    if trimmed.is_empty() {
        return;
    }
    let path = PathBuf::from(trimmed);
    st.folder = Some(path);
    FOLDER_REV.fetch_add(1, Relaxed);
    st.last_announced_idx = None;
    st.scan_tracks();
    save_config(st);
    if st.tracks.is_empty() {
        st.playing = false;
        send_player(PlayerMsg::StopAndClear);
        st.show_toast("No audio files found in selected folder");
    } else if st.playing
        && let Some(idx) = st.current_track_index()
        && let Some(track) = st.tracks.get(idx).cloned()
    {
        st.last_announced_idx = Some(idx);
        st.sync_broadcast_to_cursor(0);
        send_player(PlayerMsg::LoadTrack { path: track.path, seek_ms: 0 });
        st.show_toast(format!("Loaded {} tracks — {}", st.tracks.len(), track.title));
    } else {
        st.show_toast(format!("Loaded {} tracks", st.tracks.len()));
    }
}

fn apply_command(st: &mut RadioState, cmd: RadioCommand) {
    match cmd {
        RadioCommand::SetEnabled(on) => {
            ENABLED.store(on, Relaxed);
            save_config(st);
            if !on {
                st.playing = false;
                st.engaged = false;
                send_player(PlayerMsg::StopAndClear);
                st.show_toast("Local Radio: Disabled");
            } else {
                USER_PAUSED.store(false, Relaxed);
                st.last_announced_idx = None;
                st.show_toast("Local Radio: Enabled");
            }
        }
        RadioCommand::TogglePlayPause => {
            let new_paused = !USER_PAUSED.load(Relaxed);
            USER_PAUSED.store(new_paused, Relaxed);
            if st.mode == RadioMode::Manual {
                st.playing = !new_paused && !st.tracks.is_empty();
                send_player(PlayerMsg::SetPlaying(st.playing));
                if st.playing
                    && st.last_announced_idx.is_none()
                    && let Some(track) = st.current_track().cloned()
                {
                    st.last_announced_idx = st.current_track_index();
                    st.sync_broadcast_to_cursor(0);
                    send_player(PlayerMsg::LoadTrack { path: track.path, seek_ms: 0 });
                }
            }
            if new_paused {
                st.show_toast("Local Radio: Paused");
            } else if st.mode != RadioMode::Manual && !st.compute_engaged() {
                st.show_toast("Local Radio: Ready (Paused while GTA Radio active or on foot)");
            } else if let Some(t) = st.current_track() {
                let title = t.title.clone();
                st.show_toast(format!("Now Playing: {title}"));
            }
        }
        RadioCommand::Next => {
            USER_PAUSED.store(false, Relaxed);
            st.advance(1);
            if let Some(idx) = st.current_track_index()
                && let Some(track) = st.tracks.get(idx).cloned()
            {
                st.last_announced_idx = Some(idx);
                st.sync_broadcast_to_cursor(0);
                send_player(PlayerMsg::LoadTrack { path: track.path, seek_ms: 0 });
                st.show_toast(format!("Now Playing: {}", track.title));
            }
        }
        RadioCommand::Prev => {
            USER_PAUSED.store(false, Relaxed);
            st.advance(-1);
            if let Some(idx) = st.current_track_index()
                && let Some(track) = st.tracks.get(idx).cloned()
            {
                st.last_announced_idx = Some(idx);
                st.sync_broadcast_to_cursor(0);
                send_player(PlayerMsg::LoadTrack { path: track.path, seek_ms: 0 });
                st.show_toast(format!("Now Playing: {}", track.title));
            }
        }
        RadioCommand::SelectTrack(track_idx) => {
            if track_idx < st.tracks.len() {
                USER_PAUSED.store(false, Relaxed);
                if let Some(pos) = st.order.iter().position(|&idx| idx == track_idx) {
                    st.cursor = pos;
                }
                let track = st.tracks[track_idx].clone();
                st.last_announced_idx = Some(track_idx);
                st.sync_broadcast_to_cursor(0);
                send_player(PlayerMsg::LoadTrack { path: track.path, seek_ms: 0 });
                st.show_toast(format!("Now Playing: {}", track.title));
            }
        }
        RadioCommand::SetVolume(vol) => {
            let clamped = vol.min(100);
            VOLUME_PCT.store(clamped, Relaxed);
            let eff = if DUCKED.load(Relaxed) { (clamped / 5).max(3) } else { clamped };
            EFFECTIVE_VOLUME_PCT.store(eff, Relaxed);
            save_config(st);
            st.show_toast(format!("Local Radio Volume: {clamped}%"));
        }
        RadioCommand::SetMode(mode) => {
            st.mode = mode;
            if mode == RadioMode::Manual {
                USER_PAUSED.store(false, Relaxed);
            }
            save_config(st);
            st.show_toast(format!("Radio Mode: {}", mode.label()));
        }
        RadioCommand::ToggleShuffle => {
            let next = !SHUFFLE.load(Relaxed);
            SHUFFLE.store(next, Relaxed);
            let cur = st.current_track_index();
            st.rebuild_order(cur);
            save_config(st);
            st.show_toast(if next {
                "Local Radio: Shuffle On"
            } else {
                "Local Radio: Shuffle Off"
            });
        }
        RadioCommand::Rescan => {
            st.scan_tracks();
            st.last_announced_idx = None;
            st.show_toast(format!("Scanned {} tracks", st.tracks.len()));
        }
        RadioCommand::SetFolder(path) => {
            apply_folder_change(st, path);
        }
        RadioCommand::BrowseFolder => {
            if !BROWSING.swap(true, Relaxed) {
                let _ = std::thread::Builder::new()
                    .name("victory-radio-folder-picker".into())
                    .spawn(|| {
                        if let Some(picked) = pick_folder_dialog() {
                            feed::request_radio(RadioCommand::SetFolder(picked));
                        }
                        BROWSING.store(false, Relaxed);
                    });
            }
        }
    }
}

fn on_track_finished() {
    let mut st = state().lock().unwrap_or_else(|e| e.into_inner());
    if st.tracks.is_empty() {
        return;
    }
    st.advance(1);
    if let Some(idx) = st.current_track_index()
        && let Some(track) = st.tracks.get(idx).cloned()
    {
        st.last_announced_idx = Some(idx);
        st.sync_broadcast_to_cursor(0);
        send_player(PlayerMsg::LoadTrack { path: track.path, seek_ms: 0 });
        if st.playing {
            st.show_toast(format!("Now Playing: {}", track.title));
        }
    }
}

fn pcm_gain(pct: u8) -> f32 {
    (f32::from(pct.min(100)) / 100.0).powi(2) * 0.55
}

struct WaveOutDevice {
    handle: HWAVEOUT,
    ring: Vec<Box<[u8; 16384]>>,
    headers: Vec<Box<WAVEHDR>>,
    slot: usize,
}

impl WaveOutDevice {
    fn open() -> Option<Self> {
        let wfx = WAVEFORMATEX {
            wFormatTag: WAVE_FORMAT_PCM as u16,
            nChannels: 2,
            nSamplesPerSec: 48_000,
            nAvgBytesPerSec: 48_000 * 4,
            nBlockAlign: 4,
            wBitsPerSample: 16,
            cbSize: 0,
        };
        let mut handle = HWAVEOUT::default();
        // SAFETY: valid WAVEFORMATEX pointer for 48 kHz 16-bit stereo PCM.
        let res = unsafe {
            waveOutOpen(
                Some(&mut handle),
                WAVE_MAPPER,
                &wfx,
                None,
                None,
                CALLBACK_NULL,
            )
        };
        if res != 0 {
            tracing::warn!(res, "local radio: waveOutOpen failed");
            return None;
        }
        const SLOTS: usize = 8;
        let mut ring = Vec::with_capacity(SLOTS);
        let mut headers = Vec::with_capacity(SLOTS);
        for _ in 0..SLOTS {
            let mut buf = Box::new([0u8; 16384]);
            let mut hdr = Box::new(WAVEHDR {
                lpData: windows::core::PSTR(buf.as_mut_ptr()),
                dwBufferLength: 16384,
                ..Default::default()
            });
            // SAFETY: `hdr` and `buf` are heap-pinned for the device's lifetime.
            unsafe {
                let _ = waveOutPrepareHeader(
                    handle,
                    &mut *hdr,
                    std::mem::size_of::<WAVEHDR>() as u32,
                );
            }
            ring.push(buf);
            headers.push(hdr);
        }
        Some(Self {
            handle,
            ring,
            headers,
            slot: 0,
        })
    }

    fn reset(&mut self) {
        // SAFETY: valid open HWAVEOUT handle.
        unsafe {
            let _ = waveOutReset(self.handle);
        }
    }


    fn write_chunk(&mut self, pcm: &[u8]) -> bool {
        let hdr = &mut self.headers[self.slot];
        // WHDR_INQUEUE = 0x10
        if (hdr.dwFlags & 0x10) != 0 {
            return false;
        }
        let len = (pcm.len().min(16384)) & !1;
        let dst = &mut self.ring[self.slot][..len];
        dst.copy_from_slice(&pcm[..len]);
        let gain = pcm_gain(EFFECTIVE_VOLUME_PCT.load(Relaxed));
        for pair in dst.chunks_exact_mut(2) {
            let sample = i16::from_le_bytes([pair[0], pair[1]]) as f32;
            let scaled = (sample * gain).round().clamp(i16::MIN as f32, i16::MAX as f32) as i16;
            pair.copy_from_slice(&scaled.to_le_bytes());
        }
        hdr.dwBufferLength = len as u32;
        // SAFETY: `hdr` was prepared with `waveOutPrepareHeader` and is not currently queued.
        let rc = unsafe {
            waveOutWrite(
                self.handle,
                &mut **hdr,
                std::mem::size_of::<WAVEHDR>() as u32,
            )
        };
        if rc == 0 {
            self.slot = (self.slot + 1) % self.ring.len();
            true
        } else {
            false
        }
    }
}

impl Drop for WaveOutDevice {
    fn drop(&mut self) {
        self.reset();
        for hdr in &mut self.headers {
            // SAFETY: matching `waveOutPrepareHeader`.
            unsafe {
                let _ = waveOutUnprepareHeader(
                    self.handle,
                    &mut **hdr,
                    std::mem::size_of::<WAVEHDR>() as u32,
                );
            }
        }
        // SAFETY: valid open HWAVEOUT handle.
        unsafe {
            let _ = waveOutClose(self.handle);
        }
    }
}

fn probe_track_duration_ms(path: &Path) -> u64 {
    // SAFETY: initializes COM/MF briefly if needed on caller thread to read `MF_PD_DURATION`.
    unsafe {
        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
        let _ = MFStartup(MF_VERSION, MFSTARTUP_NOSOCKET);
        let hpath = HSTRING::from(path.as_os_str());
        let ms = MFCreateSourceReaderFromURL(&hpath, None::<&IMFAttributes>)
            .ok()
            .and_then(|reader| {
                reader
                    .GetPresentationAttribute(
                        MF_SOURCE_READER_MEDIASOURCE.0 as u32,
                        &MF_PD_DURATION,
                    )
                    .ok()
            })
            .map(|pv| {
                let hns = pv.Anonymous.Anonymous.Anonymous.uhVal;
                (hns / 10_000).max(1_000)
            })
            .unwrap_or(210_000);
        let _ = MFShutdown();
        ms
    }
}

fn open_mf_reader(path: &Path, seek_ms: u64) -> Option<IMFSourceReader> {
    let hpath = HSTRING::from(path.as_os_str());
    // SAFETY: Media Foundation is initialized on this worker thread.
    let reader: IMFSourceReader = unsafe { MFCreateSourceReaderFromURL(&hpath, None::<&IMFAttributes>).ok()? };
    // SAFETY: creates a standard audio media type requesting 48 kHz 16-bit stereo PCM.
    let out_type: IMFMediaType = unsafe { MFCreateMediaType().ok()? };
    unsafe {
        out_type.SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Audio).ok()?;
        out_type.SetGUID(&MF_MT_SUBTYPE, &MFAudioFormat_PCM).ok()?;
        out_type.SetUINT32(&MF_MT_AUDIO_NUM_CHANNELS, 2).ok()?;
        out_type.SetUINT32(&MF_MT_AUDIO_SAMPLES_PER_SECOND, 48_000).ok()?;
        out_type.SetUINT32(&MF_MT_AUDIO_BITS_PER_SAMPLE, 16).ok()?;
        reader
            .SetCurrentMediaType(
                MF_SOURCE_READER_FIRST_AUDIO_STREAM.0 as u32,
                None,
                &out_type,
            )
            .ok()?;
        if seek_ms > 0 {
            let pos_hns = (seek_ms as i64).saturating_mul(10_000);
            let pos_var = PROPVARIANT::from(pos_hns);
            let _ = reader.SetCurrentPosition(&GUID::zeroed(), &pos_var);
        }
    }
    Some(reader)
}

fn read_next_pcm(reader: &IMFSourceReader, out: &mut Vec<u8>) -> Result<bool, ()> {
    let mut stream_idx = 0u32;
    let mut flags = 0u32;
    let mut ts = 0i64;
    let mut sample: Option<IMFSample> = None;
    // SAFETY: valid IMFSourceReader on the owning worker thread.
    unsafe {
        reader
            .ReadSample(
                MF_SOURCE_READER_FIRST_AUDIO_STREAM.0 as u32,
                0,
                Some(&mut stream_idx),
                Some(&mut flags),
                Some(&mut ts),
                Some(&mut sample),
            )
            .map_err(|_| ())?;
    }
    if (flags & (MF_SOURCE_READERF_ENDOFSTREAM.0 as u32)) != 0 {
        return Ok(false);
    }
    let Some(sample) = sample else {
        return Ok(true);
    };
    // SAFETY: converts sample buffers into a single contiguous byte buffer and copies PCM out.
    unsafe {
        let buf: IMFMediaBuffer = sample.ConvertToContiguousBuffer().map_err(|_| ())?;
        let mut ptr: *mut u8 = std::ptr::null_mut();
        let mut cur_len = 0u32;
        buf.Lock(&mut ptr, None, Some(&mut cur_len)).map_err(|_| ())?;
        if !ptr.is_null() && cur_len > 0 {
            let slice = std::slice::from_raw_parts(ptr, cur_len as usize);
            out.extend_from_slice(slice);
        }
        let _ = buf.Unlock();
    }
    Ok(true)
}

fn audio_worker_main() {
    // SAFETY: initializes COM and Media Foundation for this dedicated audio worker thread.
    unsafe {
        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
        if MFStartup(MF_VERSION, MFSTARTUP_NOSOCKET).is_err() {
            tracing::warn!("local radio: MFStartup failed");
            return;
        }
    }
    let mut device = WaveOutDevice::open();
    let mut reader: Option<IMFSourceReader> = None;
    let mut playing = false;
    let mut pending_pcm: Vec<u8> = Vec::with_capacity(65536);

    loop {
        for msg in take_player_msgs() {
            match msg {
                PlayerMsg::LoadTrack { path, seek_ms } => {
                    pending_pcm.clear();
                    if let Some(dev) = device.as_mut() {
                        dev.reset();
                    }
                    reader = open_mf_reader(&path, seek_ms);
                    if reader.is_none() {
                        tracing::warn!(path = %path.display(), "local radio: failed to open track");
                        on_track_finished();
                    }
                }
                PlayerMsg::StopAndClear => {
                    playing = false;
                    reader = None;
                    pending_pcm.clear();
                    if let Some(dev) = device.as_mut() {
                        dev.reset();
                    }
                }
                PlayerMsg::SetPlaying(want) => {
                    playing = want;
                    if !playing
                        && let Some(dev) = device.as_mut()
                    {
                        dev.reset();
                    }
                }
            }
        }

        if !playing {
            std::thread::sleep(Duration::from_millis(25));
            continue;
        }

        if device.is_none() {
            device = WaveOutDevice::open();
            if device.is_none() {
                std::thread::sleep(Duration::from_millis(250));
                continue;
            }
        }

        while pending_pcm.len() < 16384 {
            let Some(rdr) = reader.as_ref() else {
                break;
            };
            match read_next_pcm(rdr, &mut pending_pcm) {
                Ok(true) => {}
                Ok(false) | Err(()) => {
                    reader = None;
                    on_track_finished();
                    break;
                }
            }
        }

        if pending_pcm.is_empty() {
            std::thread::sleep(Duration::from_millis(15));
            continue;
        }

        if let Some(dev) = device.as_mut() {
            let chunk_len = pending_pcm.len().min(16384);
            if dev.write_chunk(&pending_pcm[..chunk_len]) {
                pending_pcm.drain(..chunk_len);
            } else {
                std::thread::sleep(Duration::from_millis(8));
            }
        }
    }

    #[allow(unreachable_code)]
    unsafe {
        let _ = MFShutdown();
        CoUninitialize();
    }
}