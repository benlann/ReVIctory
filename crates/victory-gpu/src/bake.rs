//! Which textures a draw of the title's decoration bake samples
//! (`VICTORY_BAKE_PICKS`).
//!
//! The bake's pixel shaders (`crate::draw::DECORATION_BAKE_PIXEL_SHADERS`) pick
//! their textures by index, and what is not on the card when one runs is baked
//! as nothing, for good. So before each such draw the whole pass over the
//! textures picked by index ran, in the draw's list: every slot that was due, or
//! would be within twelve frames, of the 20,000 in the queue. While driving the
//! title bakes all the time (a person or a vehicle that comes into view): some
//! 1,000 such draws in six minutes of play-20261128-170540, 396 stretches of 10
//! to 150 ms each, the list they stood in and every list behind it waiting. 86 %
//! of the submitting thread's stalls over 25 ms were these.
//!
//! What the four programs sample is told by their draw's own constants (read
//! from their code; they are known by the hash of it, so no other program is
//! taken for one): the constant buffer (one, in a table) names the base
//! textures at +0x20, +0x40 and +0x60 and, at +0x78 and +0x7c, the first
//! decoration and the end of them in a structured buffer of 0x130 bytes a
//! decoration (the number of all at +0); a decoration names its textures in
//! words of its own, and the one after the last may be looked at too (a mask
//! of the next layer). Every index is a whole word of these. So the words of
//! the constant buffer's first 256 bytes and of those decorations are a
//! superset of what the draw samples; the slots they name are looked at and
//! uploaded as the whole pass would have done, and no others. The others are
//! the pass beside the lists', a frame like any other.
//!
//! The words are read when the draw is recorded. They are only trusted where
//! the CPU alone writes ([`the_cpus`]: the title's ring of constants, or a
//! buffer no shader ever wrote and nothing was ever copied into), and only once
//! as many draws as [`WATCHED`] were seen to have the same words when their
//! list was submitted: until then, and wherever the words are not to be had, the
//! whole pass runs as before. Every later draw's are compared too; the first
//! that differ end this for the run.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::*};

/// Bytes of a decoration in the title's structured buffer.
pub(crate) const RECORD: u32 = 0x130;
/// Bytes of the constant buffer that are read.
pub(crate) const CONSTANTS: usize = 0x100;
/// The most decorations of one draw; more: the whole pass.
const MOST: u32 = 256;
/// Draws seen to have the words they were read with, before the words are
/// trusted.
const WATCHED: u64 = 8;

/// Since the start: draws whose picks were served alone; draws left to the
/// whole pass, as their words were still watched, as they are not the CPU's
/// alone, as they could not be read or made no sense; draws compared at their
/// submission, and those of them whose words differed.
static STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

fn on() -> bool {
    crate::toggled!("VICTORY_BAKE_PICKS")
}

fn word(bytes: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?))
}

/// The decorations a draw with these constants may look at: the first and how
/// many. `None`: not to be told.
pub(crate) fn decorations(constants: &[u8]) -> Option<(u32, u32)> {
    let (all, first, end) = (word(constants, 0)?, word(constants, 0x78)?, word(constants, 0x7c)?);
    if first >= end {
        return Some((0, 0));
    }
    // (The last one's next, if there is one.)
    let end = if end < all { end + 1 } else { end };
    (end - first <= MOST).then_some((first, end - first))
}

/// The slots of a heap of `count` that words of `bytes` name.
fn named(bytes: &[u8], count: u32, into: &mut Vec<u32>) {
    into.extend(bytes.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).filter(|&w| w < count));
}

/// Title memory read for a draw: where, and what was there.
pub(crate) type Read = Vec<(u64, Vec<u8>)>;

/// The slots a draw may sample of a heap of `count`, its constants and
/// decorations at these ranges of title memory (start, bytes), and what was
/// read of them. `None`: not to be told.
fn slots(constants: (u64, u64), records: (u64, u64), count: u32, read: impl Fn(u64, &mut [u8]) -> bool) -> Option<(Vec<u32>, Read)> {
    let take = |(start, len): (u64, u64), at: u64, n: usize| {
        let mut bytes = vec![0u8; n];
        (at + n as u64 <= len && read(start + at, &mut bytes)).then_some((start + at, bytes))
    };
    let constant = take(constants, 0, (constants.1 as usize).min(CONSTANTS))?;
    let (first, n) = decorations(&constant.1)?;
    let mut out = Vec::new();
    named(&constant.1, count, &mut out);
    let mut all = vec![constant];
    if n > 0 {
        let record = take(records, u64::from(first) * u64::from(RECORD), n as usize * RECORD as usize)?;
        named(&record.1, count, &mut out);
        all.push(record);
    }
    out.sort_unstable();
    out.dedup();
    Some((out, all))
}

/// What came of looking at a draw's words.
pub(crate) enum Picks {
    /// The slots it may sample: only these need serving.
    These(Vec<u32>, Read),
    /// Not trusted yet: the whole pass, the words compared at its submission.
    Watch(Read),
    /// The whole pass.
    All,
}

/// 64 KiB pieces of title memory that a list of the title's ever copied into.
static COPIED: Mutex<std::collections::BTreeSet<u64>> = Mutex::new(std::collections::BTreeSet::new());
const PIECE: u64 = 64 << 10;

/// A list of the title's copies into `[at, at + len)`.
pub(crate) fn copied_into(at: usize, len: usize) {
    if len == 0 || !on() {
        return;
    }
    let (from, to) = (at as u64 / PIECE, (at as u64 + len as u64 - 1) / PIECE);
    COPIED.lock().unwrap_or_else(|e| e.into_inner()).extend(from..=to);
}

/// Whether only the CPU writes `[at, at + len)`: what stands there is what the
/// card will read. In the title's ring of constants nothing is copied and
/// shaders write elsewhere (`crate::port`, whose frame line counts copies that
/// touch it: none); elsewhere, a buffer with a copy of ours that no shader was
/// ever declared to write, in pieces nothing was ever copied into.
fn the_cpus(at: u64, len: u64) -> bool {
    if len == 0 {
        return false;
    }
    let into = |at: u64, len: u64| {
        let pieces = at / PIECE..=(at + len - 1) / PIECE;
        COPIED.lock().unwrap_or_else(|e| e.into_inner()).range(pieces).next().is_some()
    };
    if into(at, len) {
        return false;
    }
    crate::port::holds(at, len) || crate::shadow::peek(at, len).is_some_and(|s| !s.written() && !s.gpu_only())
}

/// The slots a bake draw samples, of a heap of `count`, its constants and
/// decorations at these ranges.
pub(crate) fn picks(constants: Option<(u64, u64)>, records: Option<(u64, u64)>, count: u32) -> Picks {
    if !on() {
        return Picks::All;
    }
    let all = |why: usize| {
        STATS[why].fetch_add(1, Relaxed);
        Picks::All
    };
    let (Some(constants), Some(records)) = (constants, records) else {
        return all(3);
    };
    if !the_cpus(constants.0, constants.1) || !the_cpus(records.0, records.1) {
        static TOLD: std::sync::Once = std::sync::Once::new();
        TOLD.call_once(|| {
            tracing::info!(
                constants = format_args!("{:#x}+{:#x}", constants.0, constants.1),
                decorations = format_args!("{:#x}+{:#x}", records.0, records.1),
                "a decoration bake's words are not the CPU's alone to write: all that is due is uploaded before it (VICTORY_BAKE_PICKS)"
            );
        });
        return all(2);
    }
    let Some((slots, read)) = slots(constants, records, count, |at, bytes| crate::host::read_into(at as *const u8, bytes)) else {
        return all(3);
    };
    if STATS[5].load(Relaxed) > 0 || STATS[4].load(Relaxed) < WATCHED {
        STATS[1].fetch_add(1, Relaxed);
        return Picks::Watch(read);
    }
    STATS[0].fetch_add(1, Relaxed);
    Picks::These(slots, read)
}

/// The list of a draw whose words were `read` is submitted: whether they are
/// still the same.
pub(crate) fn submitted(read: &Read) {
    let same = read.iter().all(|(at, was)| {
        let mut now = vec![0u8; was.len()];
        crate::host::read_into(*at as *const u8, &mut now) && now == *was
    });
    if !same && STATS[5].fetch_add(1, Relaxed) == 0 {
        tracing::warn!(
            "the words of a draw of the decoration bake were others when its list was submitted than when it was recorded: from now on all that is due is uploaded before each (VICTORY_BAKE_PICKS)"
        );
    }
    STATS[4].fetch_add(1, Relaxed);
}

/// Milliseconds of the passes before bakes since the last line, and how
/// many: served alone, whole.
static TOOK: Mutex<[(u32, f64, f64); 2]> = Mutex::new([(0, 0.0, 0.0); 2]);

/// A pass before a bake took so long.
pub(crate) fn took(alone: bool, time: std::time::Duration) {
    let ms = time.as_secs_f64() * 1e3;
    let t = &mut TOOK.lock().unwrap_or_else(|e| e.into_inner())[usize::from(!alone)];
    (t.0, t.1, t.2) = (t.0 + 1, t.1 + ms, t.2.max(ms));
}

/// For the frame line, when there were any bakes since the last one.
pub(crate) fn log() {
    let t = std::mem::take(&mut *TOOK.lock().unwrap_or_else(|e| e.into_inner()));
    if t[0].0 + t[1].0 == 0 {
        return;
    }
    let s = STATS.each_ref().map(|s| s.load(Relaxed));
    tracing::info!(
        "textures uploaded ahead of the title's decoration bakes: {} draws with what they sample alone, {:.1} ms (longest {:.1}); {} with all that \
         was due, {:.1} ms (longest {:.1}); since the start (VICTORY_BAKE_PICKS): {} alone; all for {} as their words were still watched, {} as they are \
         not the CPU's alone, {} as they could not be told; {} compared when submitted, {} of them others by then",
        t[0].0, t[0].1, t[0].2, t[1].0, t[1].1, t[1].2, s[0], s[1], s[2], s[3], s[4], s[5]
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn constants(all: u32, bases: [u32; 3], first: u32, end: u32) -> Vec<u8> {
        let mut words = vec![0xffff_ffffu32; CONSTANTS / 4];
        (words[0], words[0x20 / 4], words[0x40 / 4], words[0x60 / 4]) = (all, bases[0], bases[1], bases[2]);
        (words[0x78 / 4], words[0x7c / 4]) = (first, end);
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    #[test]
    fn the_decorations_of_a_draw_are_those_its_program_looks_at() {
        let of = |all, first, end| decorations(&constants(all, [0; 3], first, end));
        assert_eq!(of(10, 2, 5), Some((2, 4)), "and the next one");
        assert_eq!(of(5, 2, 5), Some((2, 3)), "there is none");
        assert_eq!(of(10, 5, 5), Some((0, 0)));
        assert_eq!(of(10, 7, 5), Some((0, 0)), "the program compares them as unsigned");
        assert_eq!(of(1 << 20, 0, MOST), None, "too many (with the next one)");
        assert_eq!(of(MOST, 0, MOST), Some((0, MOST)));
        assert_eq!(of(u32::MAX, 0, u32::MAX), None);
        assert_eq!(decorations(&[0; 0x70]), None, "not all of it there");
    }

    /// What the program does with the words, written down from its code, over
    /// made-up buffers: every texture it samples is among the slots told.
    #[test]
    fn the_slots_told_hold_all_the_program_samples() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move |n: u32| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as u32 % n
        };
        const COUNT: u32 = 100_000;
        let mut few = 0;
        for _ in 0..300 {
            let all = 1 + next(40);
            let first = next(all);
            let end = (first + next(6)).min(all);
            let bases = [next(COUNT), next(COUNT), next(COUNT)];
            let constants = constants(all, bases, first, end);
            let records: Vec<u8> = (0..all * RECORD / 4)
                .flat_map(|_| {
                    let most = if next(3) == 0 { COUNT } else { u32::MAX };
                    next(most).to_le_bytes()
                })
                .collect();
            let at = |i: u32, byte: u32| word(&records, (i * RECORD + byte) as usize).unwrap();
            // (Memory: the constants at 0x1000, the records at 0x10000.)
            let memory = |from: u64, into: &mut [u8]| {
                let (bytes, start) = if from < 0x10000 { (&constants, 0x1000) } else { (&records, 0x10000) };
                let from = (from - start) as usize;
                let there = bytes.get(from..from + into.len());
                there.map(|b| into.copy_from_slice(b)).is_some()
            };
            let (told, read) = slots((0x1000, constants.len() as u64), (0x10000, records.len() as u64), COUNT, memory).unwrap();
            let mut sampled = bases.to_vec();
            let mut i = first;
            while i < end {
                // Its textures: any word of it, as far as this need know.
                sampled.extend((0..RECORD / 4).map(|w| at(i, w * 4)));
                // The next one's mask.
                if i + 1 < all {
                    sampled.extend((0..RECORD / 4).map(|w| at(i + 1, w * 4)));
                }
                i += 1;
            }
            for s in sampled.into_iter().filter(|&s| s < COUNT) {
                assert!(told.binary_search(&s).is_ok(), "slot {s}");
            }
            // And what was read is what is compared later.
            assert_eq!(read[0].1, constants[..CONSTANTS]);
            assert!(told.windows(2).all(|w| w[0] < w[1]));
            few += usize::from(told.len() < 400);
        }
        assert!(few > 200);
        // A draw whose decorations do not lie in the buffer: not told.
        let c = constants(40, [1, 2, 3], 10, 12);
        let memory = |_: u64, into: &mut [u8]| {
            into.copy_from_slice(&c[..into.len().min(c.len())]);
            true
        };
        assert!(slots((0x1000, 0x100), (0x10000, u64::from(RECORD) * 12), COUNT, memory).is_none());
        assert!(slots((0x1000, 0x70), (0x10000, 1 << 20), COUNT, |_, into| {
            into.fill(0);
            true
        }).is_none());
        assert!(slots((0x1000, 0x100), (0x10000, 1 << 20), COUNT, |_, _| false).is_none());
    }

    #[test]
    fn where_others_write_the_whole_pass_runs() {
        assert!(!the_cpus(0x7_0000_0000, 0x100), "no copy of it, not the ring");
        copied_into(0x7_0001_fff0, 0x20);
        let into = |at: u64| COPIED.lock().unwrap().contains(&(at / PIECE));
        assert!(into(0x7_0001_0000) && into(0x7_0002_0000) && !into(0x7_0000_0000) && !into(0x7_0003_0000));
        assert!(!the_cpus(0x7_0001_0000, 8));
        assert!(matches!(picks(Some((1 << 33, 0x100)), Some((1 << 33, 0x1000)), 100), Picks::All));
        assert!(matches!(picks(None, Some((1 << 33, 0x1000)), 100), Picks::All));
        let of: Vec<u8> = vec![7; 64];
        let before = STATS[5].load(SeqCst);
        submitted(&vec![(of.as_ptr() as u64, of.clone())]);
        assert_eq!(STATS[5].load(SeqCst), before, "as they were read");
        submitted(&vec![(of.as_ptr() as u64, vec![8; 64])]);
        assert_eq!(STATS[5].load(SeqCst), before + 1);
    }
}
