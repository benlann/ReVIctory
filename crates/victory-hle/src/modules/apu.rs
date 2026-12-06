//! The console's audio decoder (`xapu.dll`): Opus packets (or the title's
//! float PCM) in, float PCM out, at the pitch the title asks for.
//!
//! A title connects once for one kind of processing - plain decoding, Opus
//! decoded and sample-rate converted, or float PCM converted (`DECODE_OPUS`,
//! `DECODE_CONVERT_OPUS`, `CONVERT_PCM`) - gets a block of memory for its
//! packets and output, and then queues per-stream commands (activate,
//! process, reset, deactivate) and dequeues one result per command; the
//! order of results is the order of commands. Converting kinds keep a
//! converter per stream: a whole output of the connection's size comes out
//! once it has converted that many frames (all there is, with `Flush`); the
//! voice/phone-call path of the title connects for `DECODE_CONVERT_OPUS`.
//!
//! Like the console's decoder, which works beside the title's CPU, commands
//! run on our own decoder threads (`VICTORY_APU_ASYNC`, on unless `0`;
//! `VICTORY_APU_THREADS`, 4): a title's mixer thread queues a packet and
//! comes back for its result, which is "pending" until it is decoded. A
//! stream's commands always go to the same thread, in order. Measured
//! 12/03 on GTA6 (xperf, a cutscene): decoding on the title's audio thread
//! was a third of that thread, the one core that stayed full. `0` decodes
//! each command when it is queued, as before.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::Layout;
use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Mutex, OnceLock};

use opus_pure::OpusDecoder;
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
use windows_sys::Win32::System::Threading::{CreateEventW, SetEvent};

use super::xasync::E_INVALIDARG;
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export};

const E_NOTIMPL: HRESULT = 0x8000_4001_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;
const QUEUE_FULL: HRESULT = 0x8AC8_1000_u32 as i32;
/// No result yet, which titles poll for.
pub(crate) const PENDING_RESULTS: HRESULT = 0x8AC8_1001_u32 as i32;
const INVALID_COMMAND: HRESULT = 0x8AC8_1002_u32 as i32;
const INVALID_STREAM: HRESULT = 0x8AC8_1003_u32 as i32;
const ALREADY_ACTIVE: HRESULT = 0x8AC8_1005_u32 as i32;
const BAD_PACKET: HRESULT = 0x8AC8_1008_u32 as i32;

/// Processing kinds (`XApuProcessType`): plain Opus decode, Opus decoded then
/// converted, and the title's float PCM converted.
const DECODE_OPUS: u32 = 1;
const DECODE_CONVERT_OPUS: u32 = 2;
const CONVERT_PCM: u32 = 3;

const ACTIVATE: u32 = 1;
const DEACTIVATE: u32 = 2;
const PROCESS: u32 = 3;
const NOTIFY: u32 = 4;
const RESET: u32 = 5;

/// Command option: signal the connection's event when the result is ready.
const SIGNAL: u32 = 1;
/// Command option: give out what a converting stream has converted so far.
const FLUSH: u32 = 2;
/// Command option of a reset: the decoder state only, not the converter.
const RESET_DECODER: u32 = 4;
/// Connect options.
const DEINTERLEAVED_INPUT: u32 = 2;
const DEINTERLEAVED_OUTPUT: u32 = 4;
const RESULT_EVENT: u32 = 8;

/// `XApuState` bits of a converting stream's result.
const OUTPUT_READY: u32 = 1;
const NEED_MORE_INPUT: u32 = 2;
const MORE_OUTPUT_AVAILABLE: u32 = 4;

/// The longest Opus packet duration at 48 kHz (120 ms).
const MAX_FRAMES: usize = 5760;

const MAX_TRACKED_STREAMS: usize = 64;
static STREAM_PACKETS: [std::sync::atomic::AtomicU64; MAX_TRACKED_STREAMS] =
    [const { std::sync::atomic::AtomicU64::new(0) }; MAX_TRACKED_STREAMS];

fn apu_now_ms() -> u64 {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

fn alloc_stream_slot() -> Option<usize> {
    for (i, slot) in STREAM_PACKETS.iter().enumerate() {
        if slot.compare_exchange(0, 1, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
            return Some(i);
        }
    }
    None
}

fn record_stream_packet(slot: Option<usize>, stream_idx: usize, kind: u32, channels: u32, rms: f32) {
    if rms < 0.0015 {
        return;
    }
    let Some(idx) = slot else { return };
    let now = apu_now_ms().max(2) & 0x0000_00FF_FFFF_FFFF;
    let s_id = (stream_idx.min(255)) as u64;
    let packed = ((kind as u64) << 56) | ((channels as u64) << 48) | (s_id << 40) | now;
    STREAM_PACKETS[idx].store(packed, Ordering::Relaxed);
}

/// Returns `(live_decode_opus_stereo, live_convert_opus_stereo, live_voice_mono, radio_stream_mask)`.
pub(crate) fn opus_telemetry() -> (u32, u32, u32, u32) {
    let now = apu_now_ms() & 0x0000_00FF_FFFF_FFFF;
    let mut radio_stereo = 0u32;
    let mut conv_stereo = 0u32;
    let mut voice_mono = 0u32;
    let mut radio_mask = 0u32;
    for slot in &STREAM_PACKETS {
        let v = slot.load(Ordering::Relaxed);
        if v <= 1 {
            continue;
        }
        let kind = (v >> 56) as u32;
        let channels = ((v >> 48) & 0xff) as u32;
        let s_id = ((v >> 40) & 0xff) as u32;
        let last_ms = v & 0x0000_00FF_FFFF_FFFF;
        let age = now.saturating_sub(last_ms);
        if kind == DECODE_OPUS && channels == 2 && age < 350 {
            radio_stereo += 1;
            if s_id < 32 {
                radio_mask |= 1u32 << s_id;
            }
        } else if kind == DECODE_CONVERT_OPUS && channels == 2 && age < 350 {
            conv_stereo += 1;
        } else if kind == DECODE_CONVERT_OPUS && channels == 1 && age < 600 {
            voice_mono += 1;
        }
    }
    (radio_stereo, conv_stereo, voice_mono, radio_mask)
}

#[repr(C)]
pub struct ConnectInput {
    process: u32,
    streams: u32,
    commands_per_stream: u32,
    memory: u32,
    frames_per_output: u32,
    options: u32,
}

#[repr(C)]
pub struct ConnectOutput {
    memory: *mut c_void,
    result_event: HANDLE,
}

/// What every command starts with, and what its result echoes.
#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct CommandId {
    kind: u32,
    stream: u32,
    sequence: u32,
    options: u32,
    context: u64,
}

#[repr(C, packed)]
struct Activate {
    id: CommandId,
    channels: u32,
    init_length: u32,
    init: *const c_void,
    start_pitch: f32,
    processing_length: u32,
    processing: *mut c_void,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct Process {
    id: CommandId,
    pitch_ramp: f32,
    target_pitch: f32,
    first_frame: u32,
    frame_count: u32,
    input_length: u32,
    input: *const u8,
    output_length: u32,
    output: *mut u8,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct ApuResult {
    id: CommandId,
    state: u32,
    state_data: u64,
    usec: u64,
    error: HRESULT,
    frames: u32,
    output_length: u32,
    output: *mut u8,
    pitch: f32,
    input_length: u32,
    input: *const u8,
}

// SAFETY: the raw pointers are title addresses carried through, never
// dereferenced after the result is made.
unsafe impl Send for ApuResult {}

pub struct Connection {
    memory: *mut u8,
    layout: Layout,
    options: u32,
    per_stream: u32,
    /// The processing kind (`DECODE_OPUS`, `DECODE_CONVERT_OPUS`, `CONVERT_PCM`).
    process: u32,
    /// Frames of each converted output (converting kinds).
    chunk: u32,
    /// Decode on our threads ([`asynchronous`]), else when queued.
    asynchronous: bool,
    shared: Arc<Shared>,
    state: Mutex<State>,
}

/// What a connection's commands share with the decoder threads.
struct Shared {
    /// The result event (a `HANDLE`), 0 for none.
    event: usize,
    /// One stream per connection slot; a stream's commands run on one thread
    /// in order, so its lock is never waited for.
    streams: Vec<Mutex<Option<Stream>>>,
    /// Commands queued and not yet run.
    in_flight: AtomicU32,
}

struct State {
    /// Results not yet dequeued, per stream.
    queued: Vec<u32>,
    results: VecDeque<Arc<Slot>>,
    commands: u32,
    dequeued: u32,
}

/// One command's result, filled in when it has run.
struct Slot {
    done: AtomicBool,
    result: Mutex<ApuResult>,
}

impl Slot {
    fn is_done(&self) -> bool {
        self.done.load(Ordering::Acquire)
    }
}

fn lock(c: &Connection) -> std::sync::MutexGuard<'_, State> {
    c.state.lock().unwrap_or_else(|e| e.into_inner())
}

/// A command as a decoder thread runs it.
enum Command {
    Activate { channels: u32, start_pitch: f32 },
    Deactivate,
    Reset { decoder_only: bool },
    Notify,
    Process(Process),
}

struct Job {
    shared: Arc<Shared>,
    options: u32,
    kind: u32,
    chunk: u32,
    stream: usize,
    signal: bool,
    command: Command,
    slot: Arc<Slot>,
}

// SAFETY: a process command's pointers are into the connection's memory,
// which `XApuDisconnect` frees only once no command is in flight.
unsafe impl Send for Job {}

/// `VICTORY_APU_ASYNC` (on unless `0`); never in unit tests, which drive
/// the synchronous way unless they ask.
fn asynchronous() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on =
            !cfg!(test) && std::env::var("VICTORY_APU_ASYNC").map_or(true, |v| v.trim() != "0");
        tracing::info!(
            on,
            threads = threads(),
            "audio decoder: Opus decoded on our own threads (VICTORY_APU_ASYNC)"
        );
        on
    })
}

/// `VICTORY_APU_THREADS` (4, 1..=16).
fn threads() -> usize {
    std::env::var("VICTORY_APU_THREADS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map_or(4, |n| n.clamp(1, 16))
}

/// The decoder threads, made at the first asynchronous connection; a
/// stream's commands go to thread `stream % threads`.
fn workers() -> &'static [Mutex<Sender<Job>>] {
    static WORKERS: OnceLock<Vec<Mutex<Sender<Job>>>> = OnceLock::new();
    WORKERS.get_or_init(|| {
        (0..threads())
            .map(|i| {
                let (tx, rx) = channel::<Job>();
                std::thread::Builder::new()
                    .name(format!("victory-apu-{i}"))
                    .spawn(move || {
                        raise_priority();
                        while let Ok(job) = rx.recv() {
                            run(job);
                        }
                    })
                    .expect("audio decoder thread");
                Mutex::new(tx)
            })
            .collect()
    })
}

/// Audio: above the title's ordinary threads, like the hardware beside it.
fn raise_priority() {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_HIGHEST,
    };
    // SAFETY: our own thread's pseudo handle.
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST) };
}

/// Runs one command and publishes its result.
fn run(job: Job) {
    let Job {
        shared,
        options,
        kind,
        chunk,
        stream,
        signal,
        command,
        slot,
    } = job;
    let mut result = *slot.result.lock().unwrap_or_else(|e| e.into_inner());
    {
        let mut state = shared.streams[stream]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        match command {
            Command::Activate {
                channels,
                start_pitch,
            } => {
                result.error = if state.is_some() {
                    ALREADY_ACTIVE
                } else {
                    match Stream::new(kind, channels, start_pitch) {
                        Some(s) => {
                            tracing::debug!(stream, channels, kind, "audio stream activated");
                            *state = Some(s);
                            S_OK
                        }
                        None => E_INVALIDARG,
                    }
                };
            }
            Command::Deactivate => *state = None,
            Command::Reset { decoder_only } => {
                if let Some(s) = state.as_mut() {
                    s.reset(decoder_only);
                }
            }
            Command::Notify => {}
            Command::Process(command) => {
                let slot = state.as_ref().and_then(|s| s.slot);
                let channels = state.as_ref().map(|s| s.channels()).unwrap_or(1);
                let rms = match state.as_mut() {
                    Some(s) if kind == DECODE_OPUS => match s.decoder.as_mut() {
                        Some(d) => process(d, options, &command, &mut result),
                        None => {
                            result.error = INVALID_STREAM;
                            0.0
                        }
                    },
                    Some(s) => s.convert(options, chunk, &command, &mut result),
                    None => {
                        result.error = INVALID_STREAM;
                        0.0
                    }
                };
                record_stream_packet(slot, stream, kind, channels, rms);
            }
        }
    }
    *slot.result.lock().unwrap_or_else(|e| e.into_inner()) = result;
    slot.done.store(true, Ordering::Release);
    if signal && shared.event != 0 {
        // SAFETY: the connection's event, closed only once nothing is in flight.
        unsafe { SetEvent(shared.event as HANDLE) };
    }
    shared.in_flight.fetch_sub(1, Ordering::AcqRel);
}

pub extern "system" fn XApuConnect(
    input: *const ConnectInput,
    output: *mut ConnectOutput,
    handle: *mut *mut Connection,
) -> HRESULT {
    if input.is_null() || output.is_null() || handle.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null.
    let input = unsafe { &*input };
    if !(1..=500).contains(&input.streams)
        || !(1..=16).contains(&input.commands_per_stream)
        || input.memory == 0
    {
        return E_INVALIDARG;
    }
    // `XApuProcessType` and the frames of each converted output (none for
    // plain decoding, one of the hardware's output sizes for converting).
    match (input.process, input.frames_per_output) {
        (DECODE_OPUS, 0) => {}
        (DECODE_CONVERT_OPUS | CONVERT_PCM, 256 | 480 | 512 | 960 | 1024) => {}
        (DECODE_OPUS | DECODE_CONVERT_OPUS | CONVERT_PCM, _) => return E_INVALIDARG,
        (process, _) => {
            tracing::warn!(process, "audio decoder: processing kind not implemented");
            return E_NOTIMPL;
        }
    }
    let Ok(layout) = Layout::from_size_align(input.memory as usize, 16) else {
        return E_INVALIDARG;
    };
    // SAFETY: non-zero size.
    let memory = unsafe { std::alloc::alloc_zeroed(layout) };
    if memory.is_null() {
        return E_OUTOFMEMORY;
    }
    let event = if input.options & RESULT_EVENT != 0 {
        // SAFETY: plain auto-reset event, no name.
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        if event.is_null() {
            // SAFETY: allocated above with `layout`.
            unsafe { std::alloc::dealloc(memory, layout) };
            return E_OUTOFMEMORY;
        }
        event
    } else {
        std::ptr::null_mut()
    };
    let streams = input.streams as usize;
    tracing::info!(
        streams,
        process = input.process,
        chunk = input.frames_per_output,
        memory = input.memory,
        options = input.options,
        "audio decoder connected"
    );
    let connection = Box::new(Connection {
        memory,
        layout,
        options: input.options,
        per_stream: input.commands_per_stream,
        process: input.process,
        chunk: input.frames_per_output,
        asynchronous: asynchronous(),
        shared: Arc::new(Shared {
            event: event as usize,
            streams: (0..streams).map(|_| Mutex::new(None)).collect(),
            in_flight: AtomicU32::new(0),
        }),
        state: Mutex::new(State {
            queued: vec![0; streams],
            results: VecDeque::new(),
            commands: 0,
            dequeued: 0,
        }),
    });
    // SAFETY: checked non-null.
    unsafe {
        output.write(ConnectOutput {
            memory: memory.cast(),
            result_event: event,
        });
        handle.write(Box::into_raw(connection));
    }
    S_OK
}

pub extern "system" fn XApuDisconnect(handle: *mut Connection) -> HRESULT {
    if handle.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XApuConnect`; disconnected once.
    let connection = unsafe { Box::from_raw(handle) };
    // Commands still being decoded write into the memory and signal the
    // event: both go only after them.
    let started = std::time::Instant::now();
    while connection.shared.in_flight.load(Ordering::Acquire) != 0 {
        if started.elapsed() > std::time::Duration::from_secs(5) {
            tracing::warn!(
                "audio decoder: commands still running at disconnect; its memory is kept"
            );
            std::mem::forget(connection);
            return S_OK;
        }
        std::thread::yield_now();
    }
    if connection.shared.event != 0 {
        // SAFETY: our event.
        unsafe { CloseHandle(connection.shared.event as HANDLE) };
    }
    // SAFETY: allocated in `XApuConnect` with this layout.
    unsafe { std::alloc::dealloc(connection.memory, connection.layout) };
    S_OK
}

pub extern "system" fn XApuEnqueueCommand(
    handle: *mut Connection,
    command: *const CommandId,
    total: *mut u32,
) -> HRESULT {
    if handle.is_null() || command.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a connection from `XApuConnect`; every command starts with an id.
    let (connection, id) = unsafe { (&*handle, command.read_unaligned()) };
    let mut state = lock(connection);
    let stream = id.stream as usize;
    if stream >= state.queued.len() {
        return INVALID_STREAM;
    }
    if state.queued[stream] >= connection.per_stream {
        return QUEUE_FULL;
    }
    let result = ApuResult {
        id,
        state: 0,
        state_data: 0,
        usec: 0,
        error: S_OK,
        frames: 0,
        output_length: 0,
        output: std::ptr::null_mut(),
        pitch: 1.0,
        input_length: 0,
        input: std::ptr::null(),
    };
    let command = match id.kind {
        ACTIVATE => {
            // SAFETY: an activate command is this struct.
            let activate = unsafe { command.cast::<Activate>().read_unaligned() };
            Command::Activate {
                channels: activate.channels,
                start_pitch: activate.start_pitch,
            }
        }
        DEACTIVATE => Command::Deactivate,
        RESET => Command::Reset {
            decoder_only: id.options & RESET_DECODER != 0,
        },
        NOTIFY => Command::Notify,
        // SAFETY: a process command is this struct.
        PROCESS => Command::Process(unsafe { command.cast::<Process>().read_unaligned() }),
        _ => return INVALID_COMMAND,
    };
    let slot = Arc::new(Slot {
        done: AtomicBool::new(false),
        result: Mutex::new(result),
    });
    let job = Job {
        shared: connection.shared.clone(),
        options: connection.options,
        kind: connection.process,
        chunk: connection.chunk,
        stream,
        signal: id.options & SIGNAL != 0,
        command,
        slot: slot.clone(),
    };
    state.queued[stream] += 1;
    state.commands = state.commands.wrapping_add(1);
    state.results.push_back(slot);
    if !total.is_null() {
        // SAFETY: optional out parameter.
        unsafe { total.write(state.commands) };
    }
    connection.shared.in_flight.fetch_add(1, Ordering::AcqRel);
    // The queue lock is let go first: a decoder thread never takes it.
    drop(state);
    if connection.asynchronous {
        let workers = workers();
        let sent = workers[stream % workers.len()]
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .send(job);
        if let Err(std::sync::mpsc::SendError(job)) = sent {
            run(job);
        }
    } else {
        run(job);
    }
    S_OK
}

/// Decodes one packet into the command's output buffer, keeping the frames
/// from `first_frame` on, at most `frame_count` of them.
fn process(decoder: &mut OpusDecoder, options: u32, command: &Process, result: &mut ApuResult) -> f32 {
    let channels = decoder.channels();
    let (input, input_length) = (command.input, command.input_length);
    let (output, output_length) = (command.output, command.output_length);
    result.input = input;
    result.input_length = input_length;
    result.output = output;
    if input.is_null() || output.is_null() || input_length == 0 {
        result.error = E_INVALIDARG;
        return 0.0;
    }
    // SAFETY: the title's packet in its connection memory.
    let packet = unsafe { std::slice::from_raw_parts(input, input_length as usize) };
    let mut pcm = vec![0f32; MAX_FRAMES * channels];
    let decoded = match decoder.decode(packet, MAX_FRAMES, &mut pcm) {
        Ok(n) => n,
        Err(_) => {
            result.error = BAD_PACKET;
            return 0.0;
        }
    };
    let first = (command.first_frame as usize).min(decoded);
    let frames = (decoded - first)
        .min(command.frame_count as usize)
        .min(output_length as usize / (4 * channels));
    let kept = &pcm[first * channels..(first + frames) * channels];
    let bytes = frames * channels * 4;
    if bytes > 0 {
        // SAFETY: `output` is non-null and holds at least `bytes <= output_length` bytes;
        // writing raw bytes avoids requiring 4-byte alignment on the title's `*mut u8`.
        let out = unsafe { std::slice::from_raw_parts_mut(output, bytes) };
        if options & DEINTERLEAVED_OUTPUT != 0 && channels == 2 {
            let (left, right) = out.split_at_mut(frames * 4);
            let (left, _) = left.as_chunks_mut::<4>();
            let (right, _) = right.as_chunks_mut::<4>();
            for (i, frame) in kept.as_chunks::<2>().0.iter().enumerate() {
                left[i] = frame[0].to_le_bytes();
                right[i] = frame[1].to_le_bytes();
            }
        } else {
            for (dst, &sample) in out.as_chunks_mut::<4>().0.iter_mut().zip(kept) {
                *dst = sample.to_le_bytes();
            }
        }
    }
    result.frames = frames as u32;
    result.output_length = bytes as u32;
    if kept.is_empty() {
        0.0
    } else {
        let sum_sq: f32 = kept.iter().map(|&s| s * s).sum();
        (sum_sq / kept.len() as f32).sqrt()
    }
}

/// An active stream: its Opus decoder (decoding kinds) and its converter
/// (converting kinds).
struct Stream {
    decoder: Option<OpusDecoder>,
    converter: Option<Converter>,
    slot: Option<usize>,
}

impl Drop for Stream {
    fn drop(&mut self) {
        if let Some(idx) = self.slot {
            STREAM_PACKETS[idx].store(0, Ordering::Relaxed);
        }
    }
}

impl Stream {
    fn channels(&self) -> u32 {
        if let Some(d) = &self.decoder {
            d.channels() as u32
        } else if let Some(c) = &self.converter {
            c.channels as u32
        } else {
            1
        }
    }

    fn new(process: u32, channels: u32, start_pitch: f32) -> Option<Stream> {
        if !(1..=2).contains(&channels) {
            return None;
        }
        let channels = channels as usize;
        let decoder = match process {
            CONVERT_PCM => None,
            _ => Some(OpusDecoder::new(48_000, channels).ok()?),
        };
        let converter = (process != DECODE_OPUS).then(|| Converter::new(channels, start_pitch));
        Some(Stream {
            decoder,
            converter,
            slot: alloc_stream_slot(),
        })
    }

    /// Back to as activated: the decoder and the converter, or with
    /// `XApuCommandOptions::Decoder` the decoder only.
    fn reset(&mut self, decoder_only: bool) {
        if let Some(d) = &mut self.decoder {
            let _ = d.reset_state();
        }
        if let Some(c) = &mut self.converter
            && !decoder_only
        {
            c.reset();
        }
    }

    /// One command of a converting kind: its frames (an Opus packet decoded,
    /// from `first_frame` on and at most `frame_count`, or the title's float
    /// PCM) go into the converter, and a whole output of converted frames
    /// comes out once there is one (all there is, with `Flush`).
    fn convert(&mut self, options: u32, chunk: u32, command: &Process, result: &mut ApuResult) -> f32 {
        let Some(converter) = &mut self.converter else {
            result.error = INVALID_STREAM;
            return 0.0;
        };
        let channels = converter.channels;
        let chunk = chunk as usize;
        let (input, input_length) = (command.input, command.input_length);
        let (output, output_length) = (command.output, command.output_length);
        result.input = input;
        result.input_length = input_length;
        result.output = output;
        if input.is_null() || output.is_null() {
            result.error = E_INVALIDARG;
            return 0.0;
        }
        // SAFETY: the title's input in its connection memory.
        let bytes = unsafe { std::slice::from_raw_parts(input, input_length as usize) };
        let frames: Vec<f32> = match &mut self.decoder {
            Some(decoder) => {
                let mut pcm = vec![0f32; MAX_FRAMES * channels];
                let Ok(decoded) = decoder.decode(bytes, MAX_FRAMES, &mut pcm) else {
                    result.error = BAD_PACKET;
                    return 0.0;
                };
                let first = (command.first_frame as usize).min(decoded);
                let count = (decoded - first).min(command.frame_count as usize);
                pcm[first * channels..(first + count) * channels].to_vec()
            }
            None => {
                let samples: Vec<f32> = bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect();
                let count = samples.len() / channels;
                if options & DEINTERLEAVED_INPUT != 0 && channels == 2 {
                    (0..count)
                        .flat_map(|i| [samples[i], samples[count + i]])
                        .collect()
                } else {
                    samples[..count * channels].to_vec()
                }
            }
        };
        let unconverted_before = converter.input.len() / channels;
        converter.input.extend_from_slice(&frames);
        let used = converter.run(command.target_pitch, command.pitch_ramp);
        let used_here = used.min(unconverted_before + frames.len() / channels);

        let deinterleaved = options & DEINTERLEAVED_OUTPUT != 0 && channels == 2;
        let ready = converter.output.len() / channels;
        let flush = command.id.options & FLUSH != 0;
        let mut give = if ready >= chunk {
            chunk
        } else if flush {
            ready
        } else {
            0
        };
        // Room: a deinterleaved output has its second channel at `chunk`.
        let room = output_length as usize / 4;
        give = give.min(if deinterleaved {
            room.saturating_sub(chunk).min(chunk)
        } else {
            room / channels
        });
        let out: Vec<f32> = converter.output.drain(..give * channels).collect();
        let rms = if out.is_empty() { 0.0 } else { (out.iter().map(|&s| s * s).sum::<f32>() / out.len() as f32).sqrt() };
        // SAFETY: inside the title's output buffer of `output_length` bytes
        // (checked against `room` above), written as bytes: it need not be
        // aligned.
        let write = |at: usize, v: f32| unsafe {
            output
                .add(at * 4)
                .cast::<[u8; 4]>()
                .write_unaligned(v.to_le_bytes())
        };
        for i in 0..give {
            if deinterleaved {
                write(i, out[2 * i]);
                write(chunk + i, out[2 * i + 1]);
            } else {
                for c in 0..channels {
                    write(i * channels + c, out[i * channels + c]);
                }
            }
        }
        let left = converter.output.len() / channels;
        result.frames = give as u32;
        result.output_length = match (give, deinterleaved) {
            (0, _) => 0,
            (_, true) => ((chunk + give) * 4) as u32,
            _ => (give * channels * 4) as u32,
        };
        result.pitch = converter.pitch;
        result.state = (u32::from(give > 0) * OUTPUT_READY)
            | if left >= chunk {
                MORE_OUTPUT_AVAILABLE
            } else {
                NEED_MORE_INPUT
            };
        // As u16s: converted frames kept, input frames converted by this
        // command, an internal value, input frames kept unconverted.
        let kept = (converter.input.len() / channels) as u64;
        result.state_data = (left as u64).min(0xffff)
            | ((used_here as u64).min(0xffff) << 16)
            | (kept.min(0xffff) << 48);
        rms
    }
}

/// The pitches the converter takes (1/8 to 8/1).
const PITCHES: std::ops::RangeInclusive<f32> = 0.125..=8.0;

/// A stream's sample-rate converter: `pitch` input frames per output frame,
/// read between neighbouring input frames (linear), the pitch moving toward
/// each command's target by its ramp rate per output frame.
struct Converter {
    channels: usize,
    start_pitch: f32,
    pitch: f32,
    /// Input frames not used up yet (interleaved), and where in them the
    /// next output frame is read.
    input: Vec<f32>,
    pos: f64,
    /// Converted frames not given out yet (interleaved).
    output: VecDeque<f32>,
}

impl Converter {
    fn new(channels: usize, start_pitch: f32) -> Converter {
        let start_pitch = if start_pitch.is_finite() {
            start_pitch.clamp(*PITCHES.start(), *PITCHES.end())
        } else {
            1.0
        };
        Converter {
            channels,
            start_pitch,
            pitch: start_pitch,
            input: Vec::new(),
            pos: 0.0,
            output: VecDeque::new(),
        }
    }

    fn reset(&mut self) {
        *self = Converter::new(self.channels, self.start_pitch);
    }

    /// Converts as far as the input reaches (an output frame needs the
    /// input frame after its position); the input frames used up.
    // shortcut: linear interpolation, not the hardware's filter.
    fn run(&mut self, target: f32, ramp: f32) -> usize {
        let channels = self.channels;
        let frames = self.input.len() / channels;
        let target = if target.is_finite() {
            target.clamp(*PITCHES.start(), *PITCHES.end())
        } else {
            self.pitch
        };
        let ramp = ramp.abs();
        while (self.pos as usize) + 1 < frames {
            let i = self.pos as usize;
            let t = (self.pos - i as f64) as f32;
            for c in 0..channels {
                let (a, b) = (
                    self.input[i * channels + c],
                    self.input[(i + 1) * channels + c],
                );
                self.output.push_back(a + (b - a) * t);
            }
            self.pos += f64::from(self.pitch);
            // No ramp: straight to the target.
            self.pitch = if ramp == 0.0 {
                target
            } else if self.pitch < target {
                (self.pitch + ramp).min(target)
            } else {
                (self.pitch - ramp).max(target)
            };
        }
        let used = (self.pos as usize).min(frames);
        self.input.drain(..used * channels);
        self.pos -= used as f64;
        used
    }
}

pub extern "system" fn XApuDequeueResult(handle: *mut Connection, out: *mut ApuResult) -> HRESULT {
    if handle.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a connection from `XApuConnect`.
    let mut state = lock(unsafe { &*handle });
    // Results go in command order: the oldest one, once it has run.
    if !state.results.front().is_some_and(|s| s.is_done()) {
        return PENDING_RESULTS;
    }
    let Some(slot) = state.results.pop_front() else {
        return PENDING_RESULTS;
    };
    let result = *slot.result.lock().unwrap_or_else(|e| e.into_inner());
    let stream = result.id.stream as usize;
    state.queued[stream] -= 1;
    state.dequeued = state.dequeued.wrapping_add(1);
    // SAFETY: the title passes room for one result.
    unsafe { out.write_unaligned(result) };
    S_OK
}

pub extern "system" fn XApuGetResultCount(handle: *mut Connection, total: *mut u32) -> u32 {
    if handle.is_null() {
        return 0;
    }
    // SAFETY: a connection from `XApuConnect`.
    let state = lock(unsafe { &*handle });
    if !total.is_null() {
        // SAFETY: optional out parameter.
        unsafe { total.write(state.dequeued) };
    }
    // The results that can be dequeued now (in order, the run ones first).
    state.results.iter().take_while(|s| s.is_done()).count() as u32
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "apu",
        dlls: &["xapu.dll"],
        exports: vec![
            hle_export!(XApuConnect),
            hle_export!(XApuDisconnect),
            hle_export!(XApuEnqueueCommand),
            hle_export!(XApuDequeueResult),
            hle_export!(XApuGetResultCount),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use opus_pure::{Application, OpusEncoder};

    fn id(kind: u32, stream: u32) -> CommandId {
        CommandId {
            kind,
            stream,
            sequence: 7,
            options: 0,
            context: 0x1234,
        }
    }

    #[test]
    fn decodes_opus_as_the_title_drives_it() {
        assert_eq!(size_of::<ApuResult>(), 0x50);
        // 256 mono/stereo streams, two commands each, as the title connects.
        let input = ConnectInput {
            process: DECODE_OPUS,
            streams: 256,
            commands_per_stream: 2,
            memory: 0x10_4000,
            frames_per_output: 0,
            options: 1,
        };
        let mut output = ConnectOutput {
            memory: std::ptr::null_mut(),
            result_event: std::ptr::null_mut(),
        };
        let mut handle = std::ptr::null_mut();
        assert_eq!(XApuConnect(&input, &mut output, &mut handle), S_OK);
        let base = output.memory.cast::<u8>();

        let activate = Activate {
            id: id(ACTIVATE, 3),
            channels: 2,
            init_length: 0,
            init: std::ptr::null(),
            start_pitch: 1.0,
            processing_length: 0,
            processing: std::ptr::null_mut(),
        };
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const activate).cast(), std::ptr::null_mut()),
            S_OK
        );

        // A 20 ms stereo packet of a 440 Hz tone.
        let tone: Vec<f32> = (0..960 * 2)
            .map(|i| ((i / 2) as f32 * 440.0 * std::f32::consts::TAU / 48_000.0).sin() * 0.5)
            .collect();
        let mut encoder = OpusEncoder::new(48_000, 2, Application::Audio).unwrap();
        let mut packet = [0u8; 1500];
        let n = encoder.encode(&tone, 960, &mut packet).unwrap();
        // SAFETY: inside the connection memory.
        unsafe { std::ptr::copy_nonoverlapping(packet.as_ptr(), base, n) };
        let process = Process {
            id: id(PROCESS, 3),
            pitch_ramp: 0.0,
            target_pitch: 1.0,
            first_frame: 0,
            frame_count: 960,
            input_length: n as u32,
            input: base,
            output_length: 0xf00 * 2,
            output: base.wrapping_add(0x14000),
        };
        let mut total = 0;
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const process).cast(), &mut total),
            S_OK
        );
        assert_eq!(total, 2);
        // Two results queued for stream 3: its queue is full.
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const process).cast(), &mut total),
            QUEUE_FULL
        );
        assert_eq!(XApuGetResultCount(handle, std::ptr::null_mut()), 2);

        let mut result = std::mem::MaybeUninit::<ApuResult>::zeroed();
        assert_eq!(XApuDequeueResult(handle, result.as_mut_ptr()), S_OK);
        // SAFETY: written above.
        let first = unsafe { result.assume_init() };
        let (kind, error, context) = (first.id.kind, first.error, first.id.context);
        assert_eq!((kind, error, context), (ACTIVATE, S_OK, 0x1234));
        assert_eq!(XApuDequeueResult(handle, result.as_mut_ptr()), S_OK);
        // SAFETY: written above.
        let decoded = unsafe { result.assume_init() };
        let (kind, error, frames, length) = (
            decoded.id.kind,
            decoded.error,
            decoded.frames,
            decoded.output_length,
        );
        assert_eq!((kind, error, frames, length), (PROCESS, S_OK, 960, 960 * 8));
        // SAFETY: the decoder wrote 960 stereo frames there.
        let pcm =
            unsafe { std::slice::from_raw_parts(base.wrapping_add(0x14000).cast::<f32>(), 1920) };
        let energy: f32 = pcm.iter().map(|s| s * s).sum::<f32>() / 1920.0;
        assert!(energy > 0.01, "decoded a tone, energy {energy}");
        assert_eq!(
            XApuDequeueResult(handle, result.as_mut_ptr()),
            PENDING_RESULTS
        );
        let mut dequeued = 0;
        assert_eq!(XApuGetResultCount(handle, &mut dequeued), 0);
        assert_eq!(dequeued, 2);

        // A process on a stream that was never activated fails in its result.
        let mut stray = process;
        stray.id.stream = 4;
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const stray).cast(), &mut total),
            S_OK
        );
        assert_eq!(XApuDequeueResult(handle, result.as_mut_ptr()), S_OK);
        // SAFETY: written above.
        let error = unsafe { result.assume_init() }.error;
        assert_eq!(error, INVALID_STREAM);
        assert_eq!(XApuDisconnect(handle), S_OK);
    }

    /// Decoder threads: results come back pending until decoded, in command
    /// order, the same as decoding at once, and disconnect waits for them.
    #[test]
    fn decodes_on_our_threads_in_command_order() {
        let tone: Vec<f32> = (0..960 * 2)
            .map(|i| ((i / 2) as f32 * 440.0 * std::f32::consts::TAU / 48_000.0).sin() * 0.5)
            .collect();
        let mut encoder = OpusEncoder::new(48_000, 2, Application::Audio).unwrap();
        let mut packet = [0u8; 1500];
        let n = encoder.encode(&tone, 960, &mut packet).unwrap();

        let decode = |asynchronous: bool| -> (Vec<(u32, u32, i32, u32)>, Vec<u8>) {
            let input = ConnectInput {
                process: DECODE_OPUS,
                streams: 8,
                commands_per_stream: 4,
                memory: 0x8_0000,
                frames_per_output: 0,
                options: 0,
            };
            let mut output = ConnectOutput {
                memory: std::ptr::null_mut(),
                result_event: std::ptr::null_mut(),
            };
            let mut handle = std::ptr::null_mut();
            assert_eq!(XApuConnect(&input, &mut output, &mut handle), S_OK);
            // SAFETY: just made; nothing else holds it.
            unsafe { (*handle).asynchronous = asynchronous };
            let base = output.memory.cast::<u8>();
            // SAFETY: inside the connection memory.
            unsafe { std::ptr::copy_nonoverlapping(packet.as_ptr(), base, n) };
            for stream in 0..8u32 {
                let activate = Activate {
                    id: id(ACTIVATE, stream),
                    channels: 2,
                    init_length: 0,
                    init: std::ptr::null(),
                    start_pitch: 1.0,
                    processing_length: 0,
                    processing: std::ptr::null_mut(),
                };
                assert_eq!(
                    XApuEnqueueCommand(handle, (&raw const activate).cast(), std::ptr::null_mut()),
                    S_OK
                );
                let process = Process {
                    id: id(PROCESS, stream),
                    pitch_ramp: 0.0,
                    target_pitch: 1.0,
                    first_frame: 0,
                    frame_count: 960,
                    input_length: n as u32,
                    input: base,
                    output_length: 960 * 8,
                    output: base.wrapping_add(0x1000 + stream as usize * 0x2000),
                };
                assert_eq!(
                    XApuEnqueueCommand(handle, (&raw const process).cast(), std::ptr::null_mut()),
                    S_OK
                );
            }
            let mut got = Vec::new();
            let started = std::time::Instant::now();
            while got.len() < 16 {
                let mut res = std::mem::MaybeUninit::<ApuResult>::zeroed();
                match XApuDequeueResult(handle, res.as_mut_ptr()) {
                    S_OK => {
                        // SAFETY: written by `XApuDequeueResult`.
                        let r = unsafe { res.assume_init() };
                        let (kind, stream, error, frames) =
                            (r.id.kind, r.id.stream, r.error, r.frames);
                        got.push((kind, stream, error, frames));
                    }
                    PENDING_RESULTS => {
                        assert!(
                            started.elapsed().as_secs() < 10,
                            "decoder threads never finished"
                        );
                        std::thread::yield_now();
                    }
                    other => panic!("dequeue {other:#x}"),
                }
            }
            // SAFETY: the outputs are in the connection memory.
            let pcm = unsafe { std::slice::from_raw_parts(base.wrapping_add(0x1000), 8 * 0x2000) }
                .to_vec();
            assert_eq!(XApuDisconnect(handle), S_OK);
            (got, pcm)
        };
        let (sync_results, sync_pcm) = decode(false);
        let (async_results, async_pcm) = decode(true);
        let expected: Vec<(u32, u32, i32, u32)> = (0..8)
            .flat_map(|s| [(ACTIVATE, s, S_OK, 0), (PROCESS, s, S_OK, 960)])
            .collect();
        assert_eq!(sync_results, expected);
        assert_eq!(async_results, expected, "same results, same order");
        assert_eq!(async_pcm, sync_pcm, "same samples");
    }

    #[test]
    fn decodes_into_unaligned_output_interleaved_and_deinterleaved() {
        let tone: Vec<f32> = (0..960 * 2)
            .map(|i| {
                let phase = (i / 2) as f32 * std::f32::consts::TAU / 48_000.0;
                if i % 2 == 0 {
                    (phase * 440.0).sin() * 0.5
                } else {
                    (phase * 880.0).sin() * 0.25
                }
            })
            .collect();
        let mut encoder = OpusEncoder::new(48_000, 2, Application::Audio).unwrap();
        let mut packet = [0u8; 1500];
        let n = encoder.encode(&tone, 960, &mut packet).unwrap();

        for (options, deinterleaved) in [(0u32, false), (DEINTERLEAVED_OUTPUT, true)] {
            let input = ConnectInput {
                process: DECODE_OPUS,
                streams: 4,
                commands_per_stream: 4,
                memory: 0x4_0000,
                frames_per_output: 0,
                options,
            };
            let mut output = ConnectOutput {
                memory: std::ptr::null_mut(),
                result_event: std::ptr::null_mut(),
            };
            let mut handle = std::ptr::null_mut();
            assert_eq!(XApuConnect(&input, &mut output, &mut handle), S_OK);
            let base = output.memory.cast::<u8>();

            // Invalid channel counts fail cleanly without activating the stream.
            for bad_channels in [0u32, 3, u32::MAX] {
                let bad = Activate {
                    id: id(ACTIVATE, 0),
                    channels: bad_channels,
                    init_length: 0,
                    init: std::ptr::null(),
                    start_pitch: 1.0,
                    processing_length: 0,
                    processing: std::ptr::null_mut(),
                };
                assert_eq!(
                    XApuEnqueueCommand(handle, (&raw const bad).cast(), std::ptr::null_mut()),
                    S_OK
                );
                let mut res = std::mem::MaybeUninit::<ApuResult>::zeroed();
                assert_eq!(XApuDequeueResult(handle, res.as_mut_ptr()), S_OK);
                // SAFETY: written by `XApuDequeueResult`.
                let err = unsafe { res.assume_init() }.error;
                assert_eq!(err, E_INVALIDARG, "channels={bad_channels}");
            }

            // Activate two identical stereo decoders so aligned and unaligned outputs match bit-for-bit.
            for stream in [0u32, 1] {
                let activate = Activate {
                    id: id(ACTIVATE, stream),
                    channels: 2,
                    init_length: 0,
                    init: std::ptr::null(),
                    start_pitch: 1.0,
                    processing_length: 0,
                    processing: std::ptr::null_mut(),
                };
                assert_eq!(
                    XApuEnqueueCommand(handle, (&raw const activate).cast(), std::ptr::null_mut()),
                    S_OK
                );
                let mut res = std::mem::MaybeUninit::<ApuResult>::zeroed();
                assert_eq!(XApuDequeueResult(handle, res.as_mut_ptr()), S_OK);
                // SAFETY: written by `XApuDequeueResult`.
                let err = unsafe { res.assume_init() }.error;
                assert_eq!(err, S_OK);
            }

            // SAFETY: inside the connection memory.
            unsafe { std::ptr::copy_nonoverlapping(packet.as_ptr(), base, n) };
            let aligned_out = base.wrapping_add(0x10000);
            let unaligned_out = base.wrapping_add(0x20001); // 1 mod 4: misaligned for f32

            for (stream, out_ptr, frame_count) in [
                (0u32, aligned_out, 960u32),
                (1u32, unaligned_out, 960u32),
                (1u32, base.wrapping_add(0x30003), 0u32), // zero frames at misaligned ptr
            ] {
                let proc_cmd = Process {
                    id: id(PROCESS, stream),
                    pitch_ramp: 0.0,
                    target_pitch: 1.0,
                    first_frame: 0,
                    frame_count,
                    input_length: n as u32,
                    input: base,
                    output_length: 960 * 8,
                    output: out_ptr,
                };
                assert_eq!(
                    XApuEnqueueCommand(handle, (&raw const proc_cmd).cast(), std::ptr::null_mut()),
                    S_OK
                );
                let mut res = std::mem::MaybeUninit::<ApuResult>::zeroed();
                assert_eq!(XApuDequeueResult(handle, res.as_mut_ptr()), S_OK);
                // SAFETY: written by `XApuDequeueResult`.
                let decoded = unsafe { res.assume_init() };
                let (err, frames, len) = (decoded.error, decoded.frames, decoded.output_length);
                assert_eq!((err, frames, len), (S_OK, frame_count, frame_count * 8));
            }

            // SAFETY: both output regions are inside connection memory and hold 960 * 8 bytes.
            let (aligned_bytes, unaligned_bytes) = unsafe {
                (
                    std::slice::from_raw_parts(aligned_out, 960 * 8),
                    std::slice::from_raw_parts(unaligned_out, 960 * 8),
                )
            };
            assert_eq!(
                unaligned_bytes, aligned_bytes,
                "unaligned output must match aligned output (deinterleaved={deinterleaved})"
            );
            let samples: Vec<f32> = unaligned_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            let energy: f32 = samples.iter().map(|s| s * s).sum::<f32>() / samples.len() as f32;
            assert!(
                energy > 0.01,
                "expected decoded tone (deinterleaved={deinterleaved}), energy={energy}"
            );
            assert_eq!(XApuDisconnect(handle), S_OK);
        }
    }

    #[test]
    fn the_converter_follows_its_pitch() {
        // Pitch 1: the input as it is (behind by the one frame it needs).
        let mut c = Converter::new(1, 1.0);
        c.input.extend((0..100).map(|i| i as f32));
        assert_eq!(c.run(1.0, 0.0), 99);
        assert_eq!(
            c.output.iter().copied().collect::<Vec<_>>(),
            (0..99).map(|i| i as f32).collect::<Vec<_>>()
        );
        // Pitch 2: every other frame; half as many.
        let mut c = Converter::new(2, 2.0);
        c.input
            .extend((0..200).flat_map(|i| [i as f32, -(i as f32)]));
        c.run(2.0, 0.0);
        assert_eq!(c.output.len() / 2, 100);
        assert_eq!((c.output[2], c.output[3]), (2.0, -2.0));
        // Pitch 0.5: between frames, twice as many.
        let mut c = Converter::new(1, 0.5);
        c.input.extend([0.0, 1.0, 2.0]);
        c.run(0.5, 0.0);
        assert_eq!(
            c.output.iter().copied().collect::<Vec<_>>(),
            [0.0, 0.5, 1.0, 1.5]
        );
        // A ramp moves the pitch by its rate per output frame, up to the target.
        let mut c = Converter::new(1, 1.0);
        c.input.extend(std::iter::repeat_n(0.0, 50));
        c.run(1.5, 0.01);
        assert!(
            (c.pitch - 1.4).abs() < 0.03 || c.pitch == 1.5,
            "{}",
            c.pitch
        );
        // Pitches outside 1/8 to 8 are taken to the nearest.
        assert_eq!(Converter::new(1, 20.0).pitch, 8.0);
    }

    /// Float PCM converted at pitch 1 comes out in whole outputs of the
    /// connection's size, and a chunk size that is not one of the hardware's
    /// is refused.
    #[test]
    fn pcm_converts_in_whole_outputs() {
        let input = ConnectInput {
            process: CONVERT_PCM,
            streams: 1,
            commands_per_stream: 2,
            memory: 0x2_0000,
            frames_per_output: 256,
            options: 0,
        };
        let mut output = ConnectOutput {
            memory: std::ptr::null_mut(),
            result_event: std::ptr::null_mut(),
        };
        let mut handle = std::ptr::null_mut();
        assert_eq!(XApuConnect(&input, &mut output, &mut handle), S_OK);
        let bad = ConnectInput {
            frames_per_output: 300,
            ..input
        };
        let mut bad_output = ConnectOutput {
            memory: std::ptr::null_mut(),
            result_event: std::ptr::null_mut(),
        };
        let mut bad_handle = std::ptr::null_mut();
        assert_eq!(
            XApuConnect(&bad, &mut bad_output, &mut bad_handle),
            E_INVALIDARG
        );

        let base = output.memory.cast::<u8>();
        let activate = Activate {
            id: id(ACTIVATE, 0),
            channels: 1,
            init_length: 0,
            init: std::ptr::null(),
            start_pitch: 1.0,
            processing_length: 0,
            processing: std::ptr::null_mut(),
        };
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const activate).cast(), std::ptr::null_mut()),
            S_OK
        );
        // The activate's own result comes out first.
        let mut activated = std::mem::MaybeUninit::<ApuResult>::zeroed();
        assert_eq!(XApuDequeueResult(handle, activated.as_mut_ptr()), S_OK);
        // 1024 mono float frames in, a 256-frame output buffer.
        let samples: Vec<f32> = (0..1024).map(|i| i as f32).collect();
        // SAFETY: both regions are inside the connection memory.
        let out_at = unsafe { base.add(0x1_0000) };
        // SAFETY: `samples` holds 4096 bytes, inside the connection memory.
        unsafe {
            std::ptr::copy_nonoverlapping(samples.as_ptr().cast::<u8>(), base, samples.len() * 4)
        };
        let process = Process {
            id: id(PROCESS, 0),
            pitch_ramp: 0.0,
            target_pitch: 1.0,
            first_frame: 0,
            frame_count: 1024,
            input_length: (samples.len() * 4) as u32,
            input: base,
            output_length: 256 * 4,
            output: out_at,
        };
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const process).cast(), std::ptr::null_mut()),
            S_OK
        );
        let mut result = std::mem::MaybeUninit::<ApuResult>::zeroed();
        assert_eq!(XApuDequeueResult(handle, result.as_mut_ptr()), S_OK);
        // SAFETY: written by `XApuDequeueResult`.
        let result = unsafe { result.assume_init() };
        // (copied out of the packed result before comparing: no references to it)
        let (error, frames, output_length, state) = (
            result.error,
            result.frames,
            result.output_length,
            result.state,
        );
        assert_eq!(error, S_OK);
        assert_eq!(frames, 256);
        assert_eq!(output_length, 256 * 4);
        assert_eq!(state & OUTPUT_READY, OUTPUT_READY);
        // SAFETY: the converter wrote 256 frames of 4 bytes into the buffer.
        let written: Vec<f32> = unsafe {
            std::slice::from_raw_parts(out_at, 256 * 4)
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect()
        };
        assert_eq!(&written[..4], &[0.0, 1.0, 2.0, 3.0]);
        assert_eq!(XApuDisconnect(handle), S_OK);
    }
}
