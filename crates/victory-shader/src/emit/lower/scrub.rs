//! `VICTORY_NAN_SCRUB`: NaN does not reach the host's render targets or image
//! stores from the translated program.
//!
//! Off by default (`0`). `1` scrubs pixel colour outputs and 32-bit
//! `image_store` values: a value known to be a float (or a known float
//! pattern) becomes `0.0` where it is a NaN, and for stores an infinity is
//! kept as written (volumetric and distance sentinels) while a NaN is not.
//! `2` scrubs every 32-bit `image_store` value as a float, for diagnosing
//! non-float bit patterns. `VICTORY_NAN_SCRUB_INF=0` zeroes infinities on
//! pixel outputs instead of holding them at 65504, `VICTORY_NAN_SCRUB_STORE_INF=0`
//! clamps infinities in stores, and `VICTORY_NAN_EXACT=0` classifies with
//! `fcmp` instead of integer bit tests.
//!
//! Ported from the foxhound family's translator patches (MiniVI
//! `crates/victory-shader/src/emit/hdr.rs`, itself from the GPL-3.0 patches
//! by voidopcode/vilocity, felicienradio/cold-project-vi and aki-runtime).

use super::*;

/// The largest finite 16-bit float, held in a 32-bit float.
const HALF_MAX_BITS: u32 = 65504.0f32.to_bits();

/// `VICTORY_NAN_SCRUB`'s mode: `0` off, `1` pixel outputs and float image
/// stores, `2` every 32-bit image store. Takes the value so a test can say it.
fn parse_mode(value: Option<&str>) -> u8 {
    match value.map(str::trim) {
        Some("1") => 1,
        Some("2") => 2,
        _ => 0,
    }
}

fn mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| parse_mode(std::env::var("VICTORY_NAN_SCRUB").ok().as_deref()))
}

fn scrub() -> bool {
    mode() != 0
}

/// Whether an infinity on a pixel output is held at the largest finite half
/// instead of zeroed (default on; `VICTORY_NAN_SCRUB_INF=0` zeroes it).
fn holds_infinity() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_NAN_SCRUB_INF").is_none_or(|v| v != "0"))
}

/// Whether an image store keeps its infinities as written (default on;
/// `VICTORY_NAN_SCRUB_STORE_INF=0` clamps them too).
fn stores_keep_infinity() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_NAN_SCRUB_STORE_INF").is_none_or(|v| v != "0"))
}

/// Whether NaN/Inf classification uses integer bit tests (default on, so a
/// host fast-math optimiser cannot fold `fcmp uno` away; `VICTORY_NAN_EXACT=0`
/// falls back to `fcmp`).
fn exact() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_NAN_EXACT").is_none_or(|v| v != "0"))
}

impl Lower<'_> {
    /// Scrubs a pixel float colour output: a NaN becomes `0.0`; an infinity
    /// is held at `+/-65504` unless [`holds_infinity`] says otherwise.
    pub(super) fn scrub_nan(&mut self, f: V) -> V {
        if !scrub() {
            return f;
        }
        let c = self.cur;
        let zero = self.s.m.f32(0.0f32.to_bits());
        let bits = self.as_int(f);
        let mag_mask = self.s.m.i32(0x7FFF_FFFF);
        let abs_bits = self.s.m.bin(c, Bin::And, bits, mag_mask);
        let inf_bits = self.s.m.i32(0x7F80_0000);
        if !holds_infinity() {
            let bad = if exact() {
                self.s.m.cmp(c, pred::IUGE, abs_bits, inf_bits)
            } else {
                let a = self.unary(6, f);
                let inf = self.s.m.f32(0x7F80_0000);
                let is_nan = self.s.m.cmp(c, pred::UNO, f, f);
                let is_inf = self.s.m.cmp(c, pred::OEQ, a, inf);
                self.s.m.bin(c, Bin::Or, is_nan, is_inf)
            };
            return self.s.m.select(c, bad, zero, f);
        }
        let nan = if exact() {
            self.is_nan_f32(f)
        } else {
            self.s.m.cmp(c, pred::UNO, f, f)
        };
        let infinite = if exact() {
            self.s.m.cmp(c, pred::EQ, abs_bits, inf_bits)
        } else {
            let a = self.unary(6, f);
            let inf = self.s.m.f32(0x7F80_0000);
            self.s.m.cmp(c, pred::OEQ, a, inf)
        };
        let held = self.signed_half_max(bits);
        let x = self.s.m.select(c, infinite, held, f);
        self.s.m.select(c, nan, zero, x)
    }

    /// [`Self::scrub_nan`] for a float written by `image_store`: a NaN
    /// becomes `0.0`, while an infinity stays as written by default.
    pub(super) fn scrub_nan_stored(&mut self, f: V) -> V {
        if !scrub() {
            return f;
        }
        if !stores_keep_infinity() {
            return self.scrub_nan(f);
        }
        let c = self.cur;
        let nan = if exact() {
            self.is_nan_f32(f)
        } else {
            self.s.m.cmp(c, pred::UNO, f, f)
        };
        let zero = self.s.m.f32(0.0f32.to_bits());
        self.s.m.select(c, nan, zero, f)
    }

    /// Scrubs only canonical float NaN/Inf bit patterns (`0x7FC0_0000`,
    /// `0xFFC0_0000`, `0x7FFF_FFFF`, and optionally `+/-Inf`) on a 32-bit
    /// value stored through `image_store` when not known to be a float; an
    /// all-ones `0xFFFF_FFFF` integer bitmask stays as written.
    pub(super) fn scrub_nan_bits(&mut self, f: V) -> V {
        match mode() {
            0 => return f,
            2 => return self.scrub_nan_stored(f),
            _ => {}
        }
        let c = self.cur;
        let bits = self.as_int(f);
        let mag_mask = self.s.m.i32(0x7FFF_FFFF);
        let abs_bits = self.s.m.bin(c, Bin::And, bits, mag_mask);
        let quiet = self.s.m.i32(0x7FC0_0000);
        let ones = self.s.m.i32(0x7FFF_FFFF);
        let is_quiet = self.s.m.cmp(c, pred::EQ, abs_bits, quiet);
        let is_ones = self.s.m.cmp(c, pred::EQ, bits, ones);
        let zero = self.s.m.f32(0.0f32.to_bits());
        let nan = self.s.m.bin(c, Bin::Or, is_quiet, is_ones);
        if stores_keep_infinity() {
            return self.s.m.select(c, nan, zero, f);
        }
        let inf = self.s.m.i32(0x7F80_0000);
        let is_inf = self.s.m.cmp(c, pred::EQ, abs_bits, inf);
        if !holds_infinity() {
            let bad = self.s.m.bin(c, Bin::Or, is_inf, nan);
            return self.s.m.select(c, bad, zero, f);
        }
        let held = self.signed_half_max(bits);
        let x = self.s.m.select(c, is_inf, held, f);
        self.s.m.select(c, nan, zero, x)
    }

    /// `+/-65504.0`, from the sign of `bits`.
    fn signed_half_max(&mut self, bits: V) -> V {
        let c = self.cur;
        let sign_mask = self.s.m.i32(0x8000_0000);
        let half = self.s.m.i32(HALF_MAX_BITS);
        let sign = self.s.m.bin(c, Bin::And, bits, sign_mask);
        let held = self.s.m.bin(c, Bin::Or, sign, half);
        self.as_float(held)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_mode_is_off_unless_one_or_two() {
        assert_eq!(parse_mode(None), 0);
        assert_eq!(parse_mode(Some("0")), 0);
        assert_eq!(parse_mode(Some("1")), 1);
        assert_eq!(parse_mode(Some(" 2 ")), 2);
        assert_eq!(parse_mode(Some("yes")), 0);
    }
}
