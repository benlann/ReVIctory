//! What the title's pipeline syncs (`SyncTopOfPipeX`, `SyncBottomOfPipeX`)
//! ask of the host, read from their flags.
//!
//! On the console a sync is a set of separate operations, each with its own
//! bit (`D3D12XBOX_SYNC_FLAGS` in the gen9 header):
//!
//! - **waits for work**: the partial flushes (compute, vertex, pixel waves
//!   done; the command processor's engine stalls behind them, so all later
//!   work waits), an idle of the whole pipe, the command processor's copy
//!   engine, the coherency waits (a surface no longer referenced by work in
//!   flight), and the targets' blocks and stream output flushed;
//! - **cache operations** (the GCR bits): invalidations and write-backs of
//!   the instruction, constant, vector (GL0), GL1, GL2 and metadata caches.
//!   They wait for nothing: work in flight keeps running. The GDK's
//!   synchronization overview pairs them with a partial flush, or an end of
//!   pipe event, put before them.
//!
//! The title's syncs, as logged: `0x100000` (compute partial flush),
//! `0x700000` (compute, vertex and pixel partial flushes), and cache-only ones
//! that follow them: `0xc280`, `0xc380` (GL2 write-back and invalidation, GL1,
//! constant and vector caches) and `0xc3c0` (the same with the prefetch parser
//! made to wait for the micro-engine, for indirect arguments).
//!
//! Every sync used to be a full unordered access wait on the host. A host
//! barrier already makes earlier writes visible to later reads (cache
//! maintenance is part of it), so a cache-only sync orders nothing the wait
//! before it has not: it becomes nothing (`VICTORY_SYNC_CACHE_ONLY`, on; `0`:
//! a full wait as before). One that makes the prefetch parser wait still
//! closes the open batch of argument clamps (`State::synced`), as a barrier
//! does. Anything that waits for work stays a full wait.
//!
//! Not done: a partial flush as a wait for its own stages alone (an enhanced
//! global barrier, compute before, everything after), which would leave the
//! title's draws running past its compute partial flushes as on the console.
//! On the RX 9070 XT (`groups::gpu::a_planned_global_barrier_orders_compute_passes`
//! with such variants, 200 dependent compute passes) it cost the same as the
//! full wait (4.7 us) with only shader accesses after, and 1.1 us more each
//! with the copy or indirect argument accesses after it needs (the host's
//! copies of the title's copies read what compute wrote).

//!
//! **Indirect arguments** (`VICTORY_BATCH_PFP=1`, off). On the console the
//! prefetch parser reads an indirect command's arguments, and it runs ahead
//! of the micro-engine: a partial flush or a barrier holds the micro-engine
//! alone, unless it holds the parser too (the GDK: `WaitX` blocks the parser
//! only for arguments, the barriers' sync table drains the micro-engine and
//! blocks the parser only for `EXECUTE_INDIRECT`, syncs say so with
//! `PFP_SYNC_ME` and the parser engine controls). So arguments a shader wrote
//! are the title's to read only after a wait that holds the parser. With
//! `VICTORY_INDIRECT_BATCH=2` the host ends its batch of argument clamps at
//! every wait of the title after a writer (`State::synced`); with this switch
//! only at those that hold the parser, so the indirect commands after a wait
//! between compute passes keep reading the batch's clamped records instead of
//! a new clamp pass behind a full wait.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// `D3D12XBOX_SYNC_CONTROL_FLAGS`: the parser takes part in the top of pipe
/// operations, the idle, or the copy engine's wait.
const CONTROL_PARSER: u32 = 0x8000_0000 | 0x2000_0000 | 0x0100_0000;
/// `D3D12XBOX_SYNC_FLAG_IDLE`.
const IDLE: u32 = 0x8000_0000;

/// Whether a sync with `flags` and `control` holds the prefetch parser, so
/// that indirect arguments read after it are those written before it
/// (conservative: an idle counts).
pub(crate) fn holds_parser(flags: u32, control: u32) -> bool {
    flags & (flag::PFP_SYNC_ME | IDLE) != 0 || control & CONTROL_PARSER != 0
}

/// Whether the title's barriers `items` (its barrier groups, read; `None`:
/// not read) make what was written before readable as indirect arguments:
/// one waits for the parser's work (`EXECUTE_INDIRECT`, index input, draws,
/// everything, or a stage not known here) or names the arguments' access (or
/// every access).
pub(crate) fn groups_hold_parser(items: Option<&[super::groups::Item]>) -> bool {
    use super::groups::{Item, access, sync};
    let Some(items) = items else { return true };
    items.iter().any(|item| {
        let s = match item {
            Item::Global(s) => s,
            Item::Texture(t) => &t.scopes,
            Item::Buffer(b) => &b.scopes,
        };
        if s.sync_after == sync::NONE || s.access_after == access::NO_ACCESS {
            return false;
        }
        let parser = sync::ALL | sync::EXECUTE_INDIRECT | sync::DRAW | sync::INDEX_INPUT;
        s.sync_after & (parser | !sync::KNOWN) != 0
            || s.access_after & !access::NO_ACCESS == access::COMMON
            || s.access_after & access::INDIRECT_ARGUMENT != 0
    })
}

/// Whether the argument clamps' batch stays open across waits that do not
/// hold the parser (`VICTORY_BATCH_PFP`, on by default; `0`: off; A/B-able).
#[cfg(windows)]
pub(crate) fn batch_pfp() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_BATCH_PFP") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BATCH_PFP").is_none_or(|v| v != "0"))
}

/// Since the last line: waits of the title (syncs and barrier groups) that
/// did not end the argument clamps' batch ([`batch_pfp`]).
static KEPT: AtomicU64 = AtomicU64::new(0);

/// A wait that left the batch open.
pub(crate) fn kept_open() {
    KEPT.fetch_add(1, Relaxed);
}

/// `D3D12XBOX_SYNC_FLAGS` bits (gen9 `d3d12_xs.h`).
pub(crate) mod flag {
    /// The prefetch parser waits for the micro-engine (indirect arguments,
    /// index fetches read after it).
    pub(crate) const PFP_SYNC_ME: u32 = 0x40;
    /// The cache operations: instruction cache (and its range and margin
    /// modes, 0x1-0x3), GL1 range and margin (0x8, 0xc), metadata write-back
    /// and invalidation (0x10, 0x20), constant (0x80), vector/GL0 (0x100),
    /// GL1 (0x200), GL2 unshared, volatile, range and margin (0x400, 0x800,
    /// 0x1000, 0x1800), GL2 invalidation (0x4000) and write-back (0x8000).
    pub(crate) const CACHES: u32 = 0xdfbf;
}

/// What a sync becomes on the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Plan {
    /// Nothing: no wait, nothing for indirect arguments either.
    Nothing,
    /// No wait; indirect arguments read after it may be ones written before
    /// (the prefetch parser waited for the micro-engine).
    Arguments,
    /// A full unordered access wait, as before.
    Full,
}

/// What `flags` ask for; with `cache_only` off (`VICTORY_SYNC_CACHE_ONLY=0`)
/// every sync is a full wait, as before.
pub(crate) fn plan(flags: u32, cache_only: bool) -> Plan {
    if !cache_only || flags & !(flag::CACHES | flag::PFP_SYNC_ME) != 0 {
        return Plan::Full;
    }
    if flags & flag::PFP_SYNC_ME != 0 { Plan::Arguments } else { Plan::Nothing }
}

/// Since the last line: syncs, and of them left out, kept only for indirect
/// arguments, full waits.
static STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Counts a sync and what it became.
pub(crate) fn count(plan: Plan) {
    STATS[0].fetch_add(1, Relaxed);
    let at = match plan {
        Plan::Nothing => 1,
        Plan::Arguments => 2,
        Plan::Full => 3,
    };
    STATS[at].fetch_add(1, Relaxed);
}

/// For the frame-rate line.
pub(crate) fn line(frames: f64) {
    let s = STATS.each_ref().map(|s| s.swap(0, Relaxed) as f64 / frames);
    let kept = KEPT.swap(0, Relaxed) as f64 / frames;
    if s[0] > 0.0 || kept > 0.0 {
        tracing::info!(
            "pipeline syncs per frame: {:.0}, of them {:.0} cache operations only, left out (VICTORY_SYNC_CACHE_ONLY), \
             {:.0} cache operations and the prefetch parser's wait (no host wait; argument clamps begin anew), \
             {:.0} full waits; waits of the title that did not hold the prefetch parser, the argument clamps' batch \
             kept open across them (VICTORY_BATCH_PFP): {kept:.1}",
            s[0],
            s[1],
            s[2],
            s[3]
        );
    }
}

/// Whether cache-only syncs are left out (`VICTORY_SYNC_CACHE_ONLY`, on;
/// A/B-able).
#[cfg(windows)]
pub(crate) fn cache_only() -> bool {
    crate::toggled!("VICTORY_SYNC_CACHE_ONLY")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The shapes the title's syncs have (logged).
    #[test]
    fn the_titles_syncs() {
        assert_eq!(plan(0x10_0000, true), Plan::Full);
        assert_eq!(plan(0x70_0000, true), Plan::Full);
        for caches in [0xc280, 0xc380] {
            assert_eq!(plan(caches, true), Plan::Nothing, "{caches:#x}");
            assert_eq!(plan(caches, false), Plan::Full, "{caches:#x}");
        }
        assert_eq!(plan(0xc3c0, true), Plan::Arguments);
        assert_eq!(plan(0xc3c0, false), Plan::Full);
        assert_eq!(plan(0, true), Plan::Nothing);
    }

    /// Of the title's syncs, only the one for indirect arguments holds the
    /// parser; so do idles and the parser engine's controls.
    #[test]
    fn which_syncs_hold_the_parser() {
        assert!(!holds_parser(0x10_0000, 0));
        assert!(!holds_parser(0x70_0000, 0));
        assert!(!holds_parser(0xc380, 0x2_0000));
        assert!(holds_parser(0xc3c0, 0x8002_0000));
        assert!(holds_parser(0x40, 0));
        assert!(holds_parser(0x8000_0000, 0));
        assert!(holds_parser(0x2_0000, 0x0100_0000));
        assert!(holds_parser(0x80, 0x8000_0000));
    }

    /// Barriers between compute passes do not make arguments readable;
    /// those to the arguments' access, to indirect execution or draws, to
    /// everything, or not read, do.
    #[test]
    fn which_barriers_hold_the_parser() {
        use super::super::groups::{BufferBarrier, Item, Scopes, access, sync};
        let global = |sync_after, access_after| {
            Item::Global(Scopes {
                sync_before: sync::COMPUTE_SHADING,
                sync_after,
                access_before: access::UNORDERED_ACCESS,
                access_after,
            })
        };
        let compute = global(sync::COMPUTE_SHADING, access::UNORDERED_ACCESS | access::SHADER_RESOURCE);
        assert!(!groups_hold_parser(Some(&[compute])));
        assert!(!groups_hold_parser(Some(&[global(sync::ALL_SHADING, access::SHADER_RESOURCE)])));
        assert!(!groups_hold_parser(Some(&[global(sync::NONE, access::NO_ACCESS)])));
        assert!(!groups_hold_parser(Some(&[])));
        for (s, a) in [
            (sync::EXECUTE_INDIRECT, access::INDIRECT_ARGUMENT),
            (sync::COMPUTE_SHADING | sync::EXECUTE_INDIRECT, access::UNORDERED_ACCESS | access::INDIRECT_ARGUMENT),
            (sync::DRAW, access::VERTEX_BUFFER),
            (sync::INDEX_INPUT, access::INDEX_BUFFER),
            (sync::ALL, access::UNORDERED_ACCESS),
            (sync::COMPUTE_SHADING, access::COMMON),
            (sync::COMPUTE_SHADING, access::INDIRECT_ARGUMENT),
            (0x100, access::SHADER_RESOURCE),
        ] {
            assert!(groups_hold_parser(Some(&[compute, global(s, a)])), "{s:#x} {a:#x}");
        }
        let buffer = Item::Buffer(BufferBarrier {
            scopes: Scopes {
                sync_before: sync::COMPUTE_SHADING,
                sync_after: sync::EXECUTE_INDIRECT,
                access_before: access::UNORDERED_ACCESS,
                access_after: access::INDIRECT_ARGUMENT,
            },
            resource: std::ptr::null(),
            offset: 0,
            size: u64::MAX,
        });
        assert!(groups_hold_parser(Some(&[buffer])));
        assert!(groups_hold_parser(None));
    }

    /// Waits for work stay full waits, with cache operations beside them or
    /// not: partial flushes, an idle, the copy engine, coherency, the
    /// targets' blocks, stream output; and bits the header does not name.
    #[test]
    fn waits_for_work_stay_full() {
        for f in [
            0x10_0000u32,
            0x20_0000,
            0x40_0000,
            0x8000_0000,
            0x2_0000,
            0x100_0000,
            0x4000_0000,
            0x2000_0000,
            0x4_0000,
            0x8_0000,
            0x800_0000,
            0x1000_0000,
            0x80_0000,
            0x200_0000,
            0x400_0000,
            0x2000,
        ] {
            assert_eq!(plan(f, true), Plan::Full, "{f:#x}");
            assert_eq!(plan(f | 0xc3c0, true), Plan::Full, "{f:#x}");
        }
    }
}
