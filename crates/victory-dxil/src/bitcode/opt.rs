//! Clean-up of a finished module before it is written: the lowering emits
//! one instruction after another as the console code names them, and
//! nothing stands between it and the driver's compiler. Every pass here is
//! exact: the module computes the same values and has the same effects for
//! every input.
//!
//! - [`DEAD`]: instructions without an effect whose result nothing reads
//!   are left out (the lowering computes every dword of every register a
//!   console instruction writes; a guarded write reads the register's old
//!   value whether anything reads the new one or not).
//! - [`FOLD`]: integer arithmetic on constants is done here, and identities
//!   (`x + 0`, `x & -1`, a select between a value and itself, a cast there
//!   and back, a join of one value) give their operand. Float arithmetic is
//!   left alone: `x + 0.0` and `x * 1.0` are not `x` for every `x`.
//! - [`REUSE`]: an instruction without an effect whose operands are those
//!   of an earlier one that every path to it has run gives that one's
//!   result (a descriptor handle made again in each block, an index clamped
//!   again, a register read as a float again).
//! - [`FACTS`]: in the blocks only one side of a branch leads to, the
//!   branch's condition is that side's constant, and so is what the
//!   condition was made of (both terms of an `and` that held, the opposite
//!   comparison). The lowering branches on a lane's condition and then
//!   guards each instruction behind the branch with the same condition.
//! - [`LOADS`]: within a block, a read of the same place as an earlier read
//!   gives that one's result while no store, atomic, barrier or other call
//!   with an effect stands between them (another thread's unsynchronised
//!   store may fall between any two reads or before both: the title's code
//!   cannot tell which).
//! - [`DOM_LOADS`]: extends this to raw SRV loads across dominated blocks
//!   when every path from the first load is free of writes and barriers.
//! - [`INST_COMBINE`]: exact instruction combining, depth-4 known-bits
//!   simplification, `dx.op.binary.i32`/`dx.op.unaryBits.i32` constant and
//!   idempotence folding, and float `Select` + `PHI` web promotion.
//!
//! Which passes run is `emit::shader_opt()` (`VICTORY_SHADER_OPT`), part of
//! the translation and so of the shader cache's key.

use std::collections::HashMap;

use super::{
    Attr, Bin, Cast, Const, Func, MdDef, Module, Op, Term, Ty, TypeDef, V, for_each_operand, pred,
    successors,
};

/// Dead-code elimination.
pub const DEAD: u32 = 1;
/// Constants folded, identities removed.
pub const FOLD: u32 = 2;
/// One instruction for one value.
pub const REUSE: u32 = 4;
/// What a branch taken says about its condition.
pub const FACTS: u32 = 8;
/// One read for one place within a block, while nothing is stored.
pub const LOADS: u32 = 16;
/// Not a pass over the module: the lowering of a first-lane read in a
/// wave64 program run as two host waves skips the exchange that asks which
/// half has a lane where every lane is in EXEC (`valu.rs`,
/// `v_readfirstlane_b32`).
pub const FIRST: u32 = 32;
/// Not a pass over the module either: the lowering reads the dwords of one
/// console load (`s_buffer_load_dwordx2` to `x16` from an SRV, a
/// `global_load_dwordx2` to `x4`) by one call for every four of them, not
/// by a call each (`lower.rs`, `raw_dwords`). The same bytes are read.
/// From fxceless/victory-fork c36971b2. On an RX 7900 XTX it is worth nothing:
/// the yard's frame replayed turn by turn, dispatches and draws 18.47 -> 18.45
/// ms (12 loops) and 18.23 -> 18.16 (5 loops): the driver joins the loads.
pub const WIDE: u32 = 64;
/// Reuse raw SRV loads across blocks dominated by the original load, while
/// every path preserves its memory. Opt in (`VICTORY_SHADER_OPT=191`) until
/// replay timings are verified.
pub const DOM_LOADS: u32 = 128;
/// Exact instruction combining, depth-4 known-bits simplification, integer
/// `dx.op.binary.i32`/`dx.op.unaryBits.i32` folds, and float `Select` + `PHI`
/// web promotion.
pub const INST_COMBINE: u32 = 1024;
/// The passes over the module.
pub const MODULE: u32 = DEAD | FOLD | REUSE | FACTS | LOADS | DOM_LOADS | INST_COMBINE;
/// Every pass.
pub const ALL: u32 = MODULE | FIRST | WIDE;
/// The established passes (`63`). [`WIDE`] (`127`), [`DOM_LOADS`] (`191`)
/// and [`INST_COMBINE`] (`1087`) can be opted into separately via
/// `VICTORY_SHADER_OPT`.
pub const DEFAULT: u32 = ALL & !(WIDE | DOM_LOADS | INST_COMBINE);

/// What the instructions a module writes use, of the features a shader
/// declares by flag (the validator's "flags must match usage").
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Usage {
    /// A wave or quad operation.
    pub wave_ops: bool,
    /// A rasterizer ordered view.
    pub rovs: bool,
    /// A 64-bit integer, as a result or an operand.
    pub int64: bool,
    /// A typed load of several components from a UAV.
    pub typed_uav_loads: bool,
    /// A handle from the view heap.
    pub heap_views: bool,
    /// A handle from the sampler heap.
    pub heap_samplers: bool,
    /// A 64-bit atomic.
    pub atomic64: bool,
    /// A 16-bit floating-point (`half`) or integer (`i16`) value.
    pub low_precision: bool,
}

/// What makes two instructions without an effect the same value.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Key {
    BufferRead(usize, u32, Vec<V>),
    Bin(u8, u8, V, V),
    Cast(u8, Ty, V),
    Cmp(u8, V, V),
    Select(V, V, V),
    Extract(V, u32),
    Call(u32, Vec<V>),
    Gep(Ty, V, Vec<V>),
    Load(V),
}

/// The blocks reached from the entry, each after the blocks that dominate
/// it, and each block's children in the dominator tree.
struct Tree {
    order: Vec<usize>,
    children: Vec<Vec<usize>>,
    /// Per block: the reached blocks that branch to it, once per edge.
    preds: Vec<Vec<usize>>,
    /// Immediate dominator per block (`usize::MAX` if unreachable; `0` for entry).
    idom: Vec<usize>,
}

/// Whether block `a` dominates block `b`, given each block's immediate
/// dominator (`usize::MAX` for a block nothing reaches).
fn dominates(idom: &[usize], a: usize, b: usize) -> bool {
    if idom[a] == usize::MAX || idom[b] == usize::MAX {
        return false;
    }
    let mut x = b;
    while x != a {
        if x == 0 || idom[x] == usize::MAX {
            return false;
        }
        x = idom[x];
    }
    true
}

/// The comparison that holds exactly when `p` does not (floats 0-15,
/// integers 32-41).
fn opposite(p: u8) -> u8 {
    match p {
        0..=15 => 15 - p,
        pred::EQ => pred::NE,
        pred::NE => pred::EQ,
        pred::IUGT => pred::IULE,
        pred::IULE => pred::IUGT,
        pred::IUGE => pred::IULT,
        pred::IULT => pred::IUGE,
        pred::SGT => pred::SLE,
        pred::SLE => pred::SGT,
        pred::SGE => pred::SLT,
        _ => pred::SGE,
    }
}

/// The comparison predicate equivalent to `a <p> b` with swapped operands
/// (`b <swap> a`). Never produces `pred::ONE` for any valid non-`ONE` input.
fn swap_pred(p: u8) -> u8 {
    match p {
        0..=15 => {
            let gt = (p & 2) << 1;
            let lt = (p & 4) >> 1;
            (p & 0b1001) | gt | lt
        }
        pred::EQ => pred::EQ,
        pred::NE => pred::NE,
        pred::IUGT => pred::IULT,
        pred::IUGE => pred::IULE,
        pred::IULT => pred::IUGT,
        pred::IULE => pred::IUGE,
        pred::SGT => pred::SLT,
        pred::SGE => pred::SLE,
        pred::SLT => pred::SGT,
        pred::SLE => pred::SGE,
        _ => p,
    }
}

/// Canonical operand order for a comparison (swapping `b < a` along with its
/// predicate direction). Never produces `pred::ONE` for any valid non-`ONE`
/// predicate.
fn canonical_cmp(p: u8, a: V, b: V) -> (u8, V, V) {
    if b < a {
        (swap_pred(p), b, a)
    } else {
        (p, a, b)
    }
}

/// What holds in the block being walked: values that are a known bit there,
/// comparisons (by canonical operands when [`INST_COMBINE`] runs) with a known
/// outcome, and integer values known equal to a constant.
#[derive(Default)]
struct Facts {
    bits: HashMap<V, bool>,
    compares: HashMap<(u8, V, V), bool>,
    values: HashMap<V, V>,
}

/// The facts a block added, to forget when its part of the tree is done.
#[derive(Default)]
struct Learned {
    bits: Vec<V>,
    compares: Vec<(u8, V, V)>,
    values: Vec<V>,
}

fn mask(bits: u32) -> u64 {
    if bits >= 64 { !0 } else { (1 << bits) - 1 }
}

/// `x` of `bits` bits as a signed number.
fn signed(bits: u32, x: u64) -> i64 {
    if bits < 64 && x >> (bits - 1) & 1 != 0 {
        (x | !mask(bits)) as i64
    } else {
        x as i64
    }
}

/// What `v` stands for after the replacements so far.
fn resolve(repl: &[Option<V>], mut v: V) -> V {
    while let V::Inst(i) = v {
        match repl[i as usize] {
            Some(r) => v = r,
            None => break,
        }
    }
    v
}

/// Replaces every value `op` reads by `f` of it.
fn map_operands(op: &mut Op, mut f: impl FnMut(V) -> V) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            *a = f(*a);
            *b = f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => *v = f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            *a = f(*a);
            *b = f(*b);
            *c = f(*c);
        }
        Op::Call(_, args) => args.iter_mut().for_each(|a| *a = f(*a)),
        Op::Phi(inc) => inc.iter_mut().for_each(|x| x.0 = f(x.0)),
        Op::Gep(_, p, idx) => {
            *p = f(*p);
            idx.iter_mut().for_each(|i| *i = f(*i));
        }
    }
}

/// What a call does besides returning its result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Effect {
    /// Nothing, and the result depends on the arguments alone for the whole
    /// run of the shader (arithmetic, handles, inputs, constant buffers,
    /// resource sizes).
    Pure,
    /// Nothing, but the result depends on memory a store may change
    /// (buffer and texture reads).
    Reads,
    /// Nothing, but the result depends on which lanes run the instruction
    /// (wave and quad operations).
    Lanes,
    /// Stores, atomics, barriers, outputs, discards: always kept.
    Writes,
}

pub(super) fn effect(f: &Func) -> Effect {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    match f.attr {
        Some(Attr::ReadNone) => Effect::Pure,
        // A shader cannot write a constant buffer or resize a resource.
        Some(Attr::ReadOnly)
            if name.starts_with("cbufferLoadLegacy") || name.starts_with("getDimensions") =>
        {
            Effect::Pure
        }
        Some(Attr::ReadOnly) if name.starts_with("wave") => Effect::Lanes,
        Some(Attr::ReadOnly) => Effect::Reads,
        // Declared with the attribute of calls that have effects, and have
        // none: they read the other lanes' values.
        _ if name.starts_with("wave") || name.starts_with("quad") => Effect::Lanes,
        _ => Effect::Writes,
    }
}

impl Module {
    /// Runs the clean-up passes named in `passes` ([`ALL`]: every one).
    pub fn optimise(&mut self, passes: u32) {
        let ic = passes & INST_COMBINE != 0;
        if passes & (FOLD | REUSE | FACTS | LOADS | DOM_LOADS | INST_COMBINE) != 0 {
            // Drop dead instructions up front so dead non-bitcast users do not
            // block float-web promotion on iteration 0.
            if ic && passes & DEAD != 0 {
                self.dce_insts();
            }
            // Values merged in one round can make two joins the same in
            // the next (a loop's registers that only go round), and a
            // branch that goes one way leaves blocks with one way in.
            let rounds = if ic { 8 } else { 4 };
            for _ in 0..rounds {
                // (What is finite is looked at again once a round has joined
                // the values it made the same.)
                self.nonfinite_cache = None;
                let mut changed = false;
                if ic {
                    changed |= self.promote_float_webs(true);
                }
                changed |= self.merge(passes);
                if passes & FOLD != 0 {
                    changed |= self.prune();
                    changed |= self.simplify_cfg();
                }
                if ic && passes & DEAD != 0 {
                    changed |= self.dce_insts();
                }
                if !changed {
                    break;
                }
            }
        }
        if passes & DEAD != 0 {
            self.drop_dead();
            if passes & FOLD != 0 && self.simplify_cfg() {
                self.drop_dead();
            }
        }
    }

    /// Per function: what a call of it does.
    pub(super) fn effects(&self) -> Vec<Effect> {
        self.funcs.iter().map(effect).collect()
    }

    /// The blocks reached from the entry.
    pub(super) fn reached(&self) -> Vec<bool> {
        let mut seen = vec![false; self.blocks.len()];
        if self.blocks.is_empty() {
            return seen;
        }
        let mut stack = vec![0usize];
        seen[0] = true;
        while let Some(b) = stack.pop() {
            for &s in successors(self.blocks[b].term).iter() {
                if !seen[s] {
                    seen[s] = true;
                    stack.push(s);
                }
            }
        }
        seen
    }

    fn dominator_tree(&self) -> Tree {
        let n = self.blocks.len();
        let succs = |b: usize| successors(self.blocks[b].term);
        // Reverse postorder, as `write` lays the blocks out.
        let mut seen = vec![false; n];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let order = post;
        let mut number = vec![usize::MAX; n];
        for (k, &b) in order.iter().enumerate() {
            number[b] = k;
        }
        let mut preds = vec![Vec::new(); n];
        for &b in &order {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        // Immediate dominators (Cooper, Harvey and Kennedy's iteration).
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &order[1..] {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    if new == usize::MAX {
                        new = p;
                        continue;
                    }
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while number[x] > number[y] {
                            x = idom[x];
                        }
                        while number[y] > number[x] {
                            y = idom[y];
                        }
                    }
                    new = x;
                }
                if idom[b] != new {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        let mut children = vec![Vec::new(); n];
        for &b in &order[1..] {
            children[idom[b]].push(b);
        }
        Tree {
            idom,
            order,
            children,
            preds,
        }
    }

    /// Notes that `v` (an i1) is `holds` in the block being walked, and what
    /// follows from it for the values `v` was made of. With `canonical`, the
    /// comparisons are keyed in canonical operand order and an integer
    /// equality with a constant teaches that constant ([`INST_COMBINE`]).
    fn learn(
        &self,
        v: V,
        holds: bool,
        facts: &mut Facts,
        learned: &mut Learned,
        depth: u32,
        canonical: bool,
    ) {
        let V::Inst(i) = v else { return };
        if facts.bits.contains_key(&v) {
            return;
        }
        facts.bits.insert(v, holds);
        learned.bits.push(v);
        if depth == 0 {
            return;
        }
        match self.insts[i as usize].op {
            // Both terms of an `and` that holds hold; neither of an `or`
            // that does not.
            Op::Bin(Bin::And, a, b) if holds => {
                self.learn(a, true, facts, learned, depth - 1, canonical);
                self.learn(b, true, facts, learned, depth - 1, canonical);
            }
            Op::Bin(Bin::Or, a, b) if !holds => {
                self.learn(a, false, facts, learned, depth - 1, canonical);
                self.learn(b, false, facts, learned, depth - 1, canonical);
            }
            Op::Bin(Bin::Xor, a, b) => {
                let (x, k) = match (self.int_k(a), self.int_k(b)) {
                    (None, Some((1, k))) => (a, k),
                    (Some((1, k)), None) => (b, k),
                    _ => return,
                };
                self.learn(x, holds != (k != 0), facts, learned, depth - 1, canonical);
            }
            Op::Cmp(p, a, b) if canonical => {
                // The comparison itself (in canonical order), its opposite, and
                // any integer equality with a constant (`x == k` / `!(x != k)`).
                for (key, val) in [
                    (canonical_cmp(p, a, b), holds),
                    (canonical_cmp(opposite(p), a, b), !holds),
                ] {
                    if let std::collections::hash_map::Entry::Vacant(e) = facts.compares.entry(key)
                    {
                        e.insert(val);
                        learned.compares.push(key);
                    }
                }
                if (p == pred::EQ && holds) || (p == pred::NE && !holds) {
                    let pair = match (a, b) {
                        (V::Inst(_), k) if self.int_k(k).is_some() => Some((a, k)),
                        (k, V::Inst(_)) if self.int_k(k).is_some() => Some((b, k)),
                        _ => None,
                    };
                    if let Some((x, k)) = pair
                        && self.type_of(x) == self.type_of(k)
                    {
                        if let Some((1, kv)) = self.int_k(k) {
                            self.learn(x, kv != 0, facts, learned, depth - 1, canonical);
                        } else if let std::collections::hash_map::Entry::Vacant(e) =
                            facts.values.entry(x)
                        {
                            e.insert(k);
                            learned.values.push(x);
                        }
                    }
                }
            }
            // The opposite comparison of the same operands.
            Op::Cmp(p, a, b) => {
                let key = (opposite(p), a, b);
                if let std::collections::hash_map::Entry::Vacant(e) = facts.compares.entry(key) {
                    e.insert(!holds);
                    learned.compares.push(key);
                }
            }
            _ => {}
        }
    }

    fn int_bits(&self, ty: Ty) -> Option<u32> {
        match self.types[ty.0 as usize] {
            TypeDef::Int(bits) => Some(bits),
            _ => None,
        }
    }

    /// An integer constant's width and value (the bits of that width).
    pub fn int_k(&self, v: V) -> Option<(u32, u64)> {
        let V::Const(i) = v else { return None };
        let (ty, Const::Int(x)) = &self.consts[i as usize] else {
            return None;
        };
        let bits = self.int_bits(*ty)?;
        Some((bits, *x as u64 & mask(bits)))
    }

    /// The bits of a 32-bit float that is a constant, given as one or as a
    /// cast of an integer constant.
    pub fn float_k(&self, v: V) -> Option<f32> {
        let (v, cast) = match v {
            V::Inst(i) => match self.insts[i as usize].op {
                Op::Cast(Cast::Bitcast, x) => (x, true),
                _ => return None,
            },
            _ => (v, false),
        };
        let V::Const(i) = v else { return None };
        match &self.consts[i as usize].1 {
            Const::Float(bits) if !cast => Some(f32::from_bits(*bits)),
            Const::Int(_) if cast => {
                let (bits, x) = self.int_k(v)?;
                (bits == 32).then_some(f32::from_bits(x as u32))
            }
            _ => None,
        }
    }

    /// For a float that is a number and not an infinity whatever the program
    /// reads: a power of two its magnitude does not pass.
    pub fn bounded(&self, v: V, depth: u32) -> Option<f32> {
        self.bounded_in(v, depth, false)
    }

    /// [`Module::bounded`]; `joins`: through joins (a register's join is of
    /// integers, read as a float by a cast).
    fn bounded_in(&self, v: V, depth: u32, joins: bool) -> Option<f32> {
        if let Some(k) = self.float_k(v) {
            return k.is_finite().then(|| k.abs().max(1e-30).log2().ceil());
        }
        let V::Inst(i) = v else { return None };
        let depth = depth.checked_sub(1)?;
        let of = |v: V| self.bounded_in(v, depth, joins);
        if joins && !matches!(self.types[self.type_of(v).0 as usize], TypeDef::Float) {
            // An integer register: only as the bits of a float it holds.
            return match &self.insts[i as usize].op {
                Op::Phi(incoming) if !incoming.is_empty() => {
                    let mut most = f32::MIN;
                    for &(x, _) in incoming {
                        most = most.max(of(x)?);
                    }
                    Some(most)
                }
                Op::Cast(Cast::Bitcast, x) if matches!(self.types[self.type_of(*x).0 as usize], TypeDef::Float) => of(*x),
                Op::Select(_, a, b) => Some(of(*a)?.max(of(*b)?)),
                _ => None,
            };
        }
        if joins {
            match &self.insts[i as usize].op {
                Op::Phi(incoming) if !incoming.is_empty() => {
                    let mut most = f32::MIN;
                    for &(x, _) in incoming {
                        most = most.max(of(x)?);
                    }
                    return Some(most);
                }
                Op::Cast(Cast::Bitcast, x) => {
                    // A float kept in an integer register, or such a register read.
                    if let Some(b) = of(*x) {
                        return Some(b);
                    }
                }
                _ => {}
            }
        }
        // (A power that overflows, or might with rounding, is no bound.)
        let held = |b: f32| (b < 126.0).then_some(b);
        match &self.insts[i as usize].op {
            Op::Cast(Cast::UiToFp | Cast::SiToFp, _) => Some(32.0),
            Op::Cast(Cast::Bitcast, x) => match *x {
                V::Inst(j) => match self.insts[j as usize].op {
                    Op::Cast(Cast::Bitcast, y) if self.type_of(y) == self.type_of(v) => of(y),
                    _ => None,
                },
                _ => None,
            },
            Op::Bin(Bin::Mul, a, b) => held(of(*a)? + of(*b)?),
            Op::Bin(Bin::Add | Bin::Sub, a, b) => held(of(*a)?.max(of(*b)?) + 1.0),
            Op::Bin(Bin::SDiv | Bin::UDiv, a, b) => {
                let k = self.float_k(*b).filter(|k| k.is_finite() && *k != 0.0)?;
                held(of(*a)? - k.abs().log2().floor() + 1.0)
            }
            Op::Select(_, a, b) => Some(of(*a)?.max(of(*b)?)),
            Op::Call(_, args) => {
                let (_, code) = self.int_k(*args.first()?)?;
                match (code, &args[1..]) {
                    // Saturated, a fraction, a cosine or sine (of a number).
                    (7, [_]) => Some(0.0),
                    (6, [x]) => of(*x),
                    (22 | 12 | 13, [x]) => of(*x).map(|_| 0.0),
                    (21, [x]) => of(*x).and_then(|e| (e <= 6.0).then(|| 2.0f32.powf(e).ceil().max(0.0))),
                    (24, [x]) => {
                        let e = of(*x)?;
                        self.exact_nonneg(*x, depth, joins).then(|| (e * 0.5).ceil())
                    }
                    (26..=29, [x]) => held(of(*x)? + 1.0),
                    // Of two numbers; or one of them the other way round: the
                    // minimum (36) of a constant and a maximum of another.
                    (35 | 36, [a, b]) => match (of(*a), of(*b)) {
                        (Some(x), Some(y)) => Some(x.max(y)),
                        _ => {
                            let other = if code == 35 { 36 } else { 35 };
                            let (inner, k) = if self.float_k(*b).is_some() { (*a, *b) } else { (*b, *a) };
                            let k = self.float_k(k).and_then(|_| of(k))?;
                            let V::Inst(j) = self.strip(inner) else { return None };
                            let Op::Call(_, inner) = &self.insts[j as usize].op else { return None };
                            let (_, code) = self.int_k(*inner.first()?)?;
                            let low = inner[1..].iter().find(|x| self.float_k(**x).is_some())?;
                            (code == other).then_some(())?;
                            Some(k.max(of(*low)?))
                        }
                    },
                    (46, [a, b, c]) => held((of(*a)? + of(*b)?).max(of(*c)?) + 1.0),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Whether `v` (already known finite by [`Module::bounded_in`]) is
    /// guaranteed `>= 0.0` (exact, no approximations).
    fn exact_nonneg(&self, v: V, depth: u32, joins: bool) -> bool {
        if let Some(k) = self.float_k(v) {
            return k.is_finite() && k >= 0.0;
        }
        let Some(depth) = depth.checked_sub(1) else { return false };
        let V::Inst(i) = self.strip(v) else { return false };
        let inst = &self.insts[i as usize];
        let float = matches!(self.types[inst.ty.0 as usize], TypeDef::Float);
        match &inst.op {
            Op::Cast(Cast::UiToFp, _) => true,
            Op::Bin(Bin::Add, a, b) if float => {
                self.exact_nonneg(*a, depth, joins) && self.exact_nonneg(*b, depth, joins)
            }
            Op::Bin(Bin::Mul, a, b) if float => {
                (self.strip(*a) == self.strip(*b) && self.bounded_in(*a, depth, joins).is_some())
                    || (self.exact_nonneg(*a, depth, joins) && self.exact_nonneg(*b, depth, joins))
            }
            Op::Select(_, a, b) if float => {
                self.exact_nonneg(*a, depth, joins) && self.exact_nonneg(*b, depth, joins)
            }
            Op::Call(_, args) => {
                let Some((_, code)) = args.first().and_then(|a| self.int_k(*a)) else { return false };
                match (code, &args[1..]) {
                    (7, [_]) => true,
                    (6 | 22, [x]) => self.bounded_in(*x, depth, joins).is_some(),
                    (21, [x]) => self.bounded_in(*x, depth, joins).is_some_and(|e| e <= 6.0),
                    (24, [x]) => self.bounded_in(*x, depth, joins).is_some() && self.exact_nonneg(*x, depth, joins),
                    (35, [a, b]) => {
                        (self.exact_nonneg(*a, depth, joins) && self.bounded_in(*b, depth, joins).is_some())
                            || (self.exact_nonneg(*b, depth, joins) && self.bounded_in(*a, depth, joins).is_some())
                    }
                    (36, [a, b]) => self.exact_nonneg(*a, depth, joins) && self.exact_nonneg(*b, depth, joins),
                    (46, [a, b, c]) => {
                        self.exact_nonneg(*c, depth, joins)
                            && ((self.strip(*a) == self.strip(*b) && self.bounded_in(*a, depth, joins).is_some())
                                || (self.exact_nonneg(*a, depth, joins) && self.exact_nonneg(*b, depth, joins)))
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// A legacy product's select ([`Module::legacy`]),
    /// `select(a == 0 || b == 0, 0, a * b)`, now that every join is known:
    /// the product where both factors are finite, a test of `a` alone where
    /// `a` is (if `a` is 0 the product is 0 whatever `b` is; if not, `a * b`
    /// is the legacy product, an infinity or no number of `b` included), and
    /// likewise of `b`. Finite is [`Module::bounded_late`], and with
    /// [`Module::finite_reads`] also [`Module::finite_data`].
    fn legacy_product(&mut self, i: u32, changed: &mut bool) -> Option<V> {
        let Op::Select(cond, zero, m) = self.insts[i as usize].op else { return None };
        if self.float_k(zero) != Some(0.0) {
            return None;
        }
        let V::Inst(mi) = m else { return None };
        let Op::Bin(Bin::Mul, a, b) = self.insts[mi as usize].op else { return None };
        let test_of = |s: &Self, c: V, x: V| match c {
            V::Inst(ci) => matches!(s.insts[ci as usize].op,
                Op::Cmp(p, y, k) if p == pred::OEQ && y == x && s.float_k(k) == Some(0.0)),
            _ => false,
        };
        // (Only the form the lowering makes, or one test left of it.)
        let (ta, tb) = match cond {
            V::Inst(ci) => match self.insts[ci as usize].op {
                Op::Bin(Bin::Or, x, y) if test_of(self, x, a) && test_of(self, y, b) => (Some(x), Some(y)),
                _ if test_of(self, cond, a) => (Some(cond), None),
                _ if test_of(self, cond, b) => (None, Some(cond)),
                _ => return None,
            },
            _ => return None,
        };
        if self.strip(a) == self.strip(b) {
            LEGACY_DROPPED.set(LEGACY_DROPPED.get() + 1);
            let fm = self.fast_math;
            if fm != 0 {
                self.set_flags(m, fm);
            }
            return Some(m);
        }
        if self.finite_reads && self.nonfinite_cache.is_none() {
            self.nonfinite_cache = Some(self.nonfinite());
        }
        let nf = self.nonfinite_cache.as_deref().unwrap_or(&[]);
        let finite = |x: V| self.bounded_late(x) || self.finite_reads && self.finite_data(x, nf);
        let nonzero = |x: V| {
            self.float_k(x).is_some_and(|k| k != 0.0 && k.is_finite())
                || (self.finite_reads
                    && (self.floor(x, nf).is_some_and(|f| f > 0.0)
                        || self.ceiling(x, nf).is_some_and(|c| c < 0.0)))
        };
        let (fa, fb) = (finite(a), finite(b));
        let need_a = !fb && !nonzero(a);
        let need_b = !fa && !nonzero(b);
        if !need_a && !need_b {
            LEGACY_DROPPED.set(LEGACY_DROPPED.get() + 1);
            let fm = self.fast_math;
            if fm != 0 {
                self.set_flags(m, fm);
            }
            return Some(m);
        }
        let keep = match (need_a, need_b, ta, tb) {
            (true, false, Some(t), Some(_)) => t,
            (false, true, Some(_), Some(t)) => t,
            _ => return None,
        };
        self.insts[i as usize].op = Op::Select(keep, zero, m);
        *changed = true;
        None
    }

    /// [`Module::bounded`], through joins whose values are all bounded (none
    /// of a loop: a join met again on the way is no bound).
    pub fn bounded_late(&self, v: V) -> bool {
        self.bounded_in(v, 12, true).is_some()
    }

    /// Whether the 32-bit value `v` (a float, or an integer whose bits are
    /// read as one) is a number and not an infinity when everything the
    /// program reads is: what memory, constants and inputs hold, and what
    /// other lanes send, is taken to be finite, and so are sums and products
    /// of finite values (no overflow). Only what the program makes itself can
    /// be an infinity or no number: a quotient, a reciprocal square root, a
    /// logarithm or a square root of what may be 0 or below, a power, the
    /// registers it keeps in arrays. A saturation and a clamp between two
    /// constants are numbers whatever they are given; a component times the
    /// reciprocal length of its vector is taken to be one (no underflow: the
    /// length is 0 only where the component is, and the legacy product is 0).
    /// 16-bit arithmetic is as finite as what it is given (no overflow).
    /// (`VICTORY_LEGACY_MUL=data`, an approximation; [`Module::bounded`] is
    /// the exact test.) `nonfinite`: [`Module::nonfinite`].
    pub fn finite_data(&self, v: V, nonfinite: &[bool]) -> bool {
        match v {
            V::Inst(i) => !nonfinite.get(i as usize).copied().unwrap_or(true),
            V::Const(_) => self.const_finite(v),
            _ => false,
        }
    }

    /// A constant's value, or its bits read as a float, is finite.
    fn const_finite(&self, v: V) -> bool {
        if let Some(k) = self.float_k(v) {
            return k.is_finite();
        }
        if let V::Const(i) = v
            && let Const::Half(bits) = self.consts[i as usize].1
        {
            return (bits & 0x7C00) != 0x7C00;
        }
        self.int_k(v).is_some_and(|(bits, x)| bits != 32 || f32::from_bits(x as u32).is_finite())
    }

    /// Per instruction: whether its value may be an infinity or no number in
    /// [`Module::finite_data`]'s sense. Taken to be finite at first, then
    /// marked where an operand or the operation itself may not be, until
    /// nothing changes (so a loop's join stays finite only if each step is).
    /// Joins must be complete.
    pub fn nonfinite(&self) -> Vec<bool> {
        let mut nf = vec![false; self.insts.len()];
        loop {
            let mut changed = false;
            for i in 0..self.insts.len() {
                if !nf[i] && self.may_be_nonfinite(i, &nf) {
                    nf[i] = true;
                    changed = true;
                }
            }
            if !changed {
                return nf;
            }
        }
    }

    fn may_be_nonfinite(&self, i: usize, nf: &[bool]) -> bool {
        let inst = &self.insts[i];
        let float = matches!(self.types[inst.ty.0 as usize], TypeDef::Float);
        let half = matches!(self.types[inst.ty.0 as usize], TypeDef::Half);
        let bad = |x: V| !self.finite_data(x, nf);
        match &inst.op {
            Op::Cast(Cast::Bitcast | Cast::FpExt, x) => bad(*x),
            // Narrowing `f32 -> half` can overflow finite inputs `|x| >= 65520`
            // to `+-Inf`, so stay conservative.
            Op::Cast(Cast::FpTrunc, _) => true,
            // Integers made from floats or other integers, and floats from
            // integers.
            Op::Cast(_, _) => false,
            Op::Bin(Bin::Add | Bin::Sub | Bin::Mul, a, b) if half => bad(*a) || bad(*b),
            Op::Bin(_, _, _) if half => true,
            Op::Bin(Bin::SDiv | Bin::UDiv, a, b) if float => {
                // (A quotient by a constant that is not zero, or by a value
                // kept strictly above or below 0, of a finite number.)
                let by = self.float_k(*b).is_some_and(|k| k != 0.0 && k.is_finite())
                    || self.floor(*b, nf).is_some_and(|f| f > 0.0)
                    || self.ceiling(*b, nf).is_some_and(|c| c < 0.0);
                !by || bad(*a)
            }
            Op::Bin(Bin::Add | Bin::Sub | Bin::Mul, a, b) if float => bad(*a) || bad(*b),
            Op::Bin(_, _, _) if float => true,
            // A sign or magnitude taken with a mask keeps an infinity.
            Op::Bin(Bin::And | Bin::Or | Bin::Xor, a, b) => match (self.int_k(*a), self.int_k(*b)) {
                (_, Some(_)) => bad(*a),
                (Some(_), _) => bad(*b),
                _ => bad(*a) || bad(*b),
            },
            // Other integer arithmetic: the bits of a number it computes.
            Op::Bin(_, _, _) => false,
            // A legacy product of a component and the reciprocal length of
            // its vector (a normalisation): the length is 0 only where every
            // component is (no underflow), and then the product is 0.
            Op::Select(_, _, m) if self.legacy.contains(&(i as u32)) && self.normalised(*m, nf) => false,
            Op::Select(cond, a, b) => {
                let (ba, bb) = (bad(*a), bad(*b));
                !((!ba && !bb)
                    || (ba && !bb && self.select_branch_guarded(*cond, true, *a, nf))
                    || (!ba && bb && self.select_branch_guarded(*cond, false, *b, nf)))
            }
            Op::Phi(incoming) => incoming.is_empty() || incoming.iter().any(|&(x, _)| bad(x)),
            Op::Extract(x, _) => {
                let read = match *x {
                    V::Inst(j) => matches!(&self.insts[j as usize].op, Op::Call(_, args)
                        if args.first().and_then(|a| self.int_k(*a)).is_some_and(|(_, code)| reads_data(code))),
                    _ => false,
                };
                float && !read
            }
            Op::Call(_, args) => {
                let Some((_, code)) = args.first().and_then(|a| self.int_k(*a)) else { return true };
                match (code, &args[1..]) {
                    // Inputs and values of other lanes.
                    (4 | 81 | 137 | 89 | 90 | 91, _) => false,
                    (114 | 115 | 116 | 117 | 118 | 119 | 121 | 122 | 123 | 125 | 126, [x, ..]) => bad(*x),
                    // A saturation is a number whatever it is given (no number
                    // gives 0), and so is a clamp between two constants.
                    (7, [_]) => false,
                    (35 | 36, [_, _]) if self.bounded(V::Inst(i as u32), 2).is_some() => false,
                    // Absolute value, fraction, roundings, cosine and sine.
                    (6 | 22 | 26..=29 | 12 | 13, [x]) => bad(*x),
                    (35 | 36, [a, b]) => bad(*a) || bad(*b),
                    (46, [a, b, c]) => bad(*a) || bad(*b) || bad(*c),
                    // A square root of a value not below 0; a reciprocal
                    // square root and a logarithm of one kept above 0
                    // (`rsqrt(max(x, 1e-6))`, the normalisations); `exp2` of a
                    // bounded exponent (`<= 64`, never overflows `f32`) or
                    // `pow(sat, pos_exp)` (`exp2(log2([0, 1]) * pos_exp)`).
                    (21, [x]) => {
                        let ok = self.bounded_in(*x, 6, true).is_some_and(|e| e <= 6.0)
                            || (self.finite_data(*x, nf) && self.ceiling(*x, nf).is_some_and(|hi| hi <= 64.0))
                            || self.pow_exp_finite(*x, nf);
                        !ok
                    }
                    (24, [x]) => !self.floor(*x, nf).is_some_and(|f| f >= 0.0),
                    (23 | 25, [x]) => !self.floor(*x, nf).is_some_and(|f| f > 0.0),
                    // A 16-bit float made and widened again (the 16-bit
                    // arithmetic): as finite as what it was made of, the bits
                    // of halves read from memory being data.
                    (130 | 131, [x]) => bad(*x),
                    // Integer results (thread ids, bit counts ...) are data;
                    // other floats (powers ...) are not.
                    _ => float,
                }
            }
            // Constant tables (immutable LUTs) and LDS (`space == 3`) are finite
            // in `finite_data` mode, just like buffer/texture reads; writable
            // private arrays stay conservative.
            Op::Load(p) => {
                let mut cur = *p;
                for _ in 0..4 {
                    match cur {
                        V::Inst(j) => match &self.insts[j as usize].op {
                            Op::Gep(_, base, _) | Op::Cast(Cast::Bitcast, base) => cur = *base,
                            _ => break,
                        },
                        _ => break,
                    }
                }
                match cur {
                    V::Global(g) => {
                        let gl = &self.globals[g as usize];
                        !(gl.space == 3 || (gl.init.is_some() && !gl.writable))
                    }
                    _ => true,
                }
            }
            // Atomics' old values and other effects.
            _ => true,
        }
    }

    /// Whether `x` is a non-NaN `<= 64.0` exponent for `exp2(x)` — in
    /// particular `log2(base) * exp` (or `legacy_mul(log2(base), exp)`) where
    /// `base` is in `[0, 1]` (so `log2(base)` is in `[-inf, 0]`, never NaN)
    /// and `exp` is finite `>= 0` (either strictly `> 0`, or via legacy mul so
    /// `-inf * 0 = 0`). `exp2(-inf) = 0.0` is finite!
    fn pow_exp_finite(&self, x: V, nf: &[bool]) -> bool {
        let log2_of = |v: V| match self.strip(v) {
            V::Inst(j) => match &self.insts[j as usize].op {
                Op::Call(_, args) if args.len() == 2 && self.int_k(args[0]).is_some_and(|k| k.1 == 23) => Some(args[1]),
                _ => None,
            },
            _ => None,
        };
        let check_base = |base: V| {
            self.floor(base, nf).is_some_and(|lo| lo >= 0.0)
                && self.ceiling(base, nf).is_some_and(|hi| hi <= 1.0)
        };
        // Direct `log2(base)` with `base` in `[0, 1]` has `log2(base) in [-inf, 0]`.
        if let Some(base) = log2_of(x)
            && check_base(base)
        {
            return true;
        }
        let V::Inst(xi) = self.strip(x) else { return false };
        let (is_legacy, mul_v) = match self.insts[xi as usize].op {
            Op::Select(_, zero, m) if self.legacy.contains(&xi) && self.float_k(zero) == Some(0.0) => (true, m),
            _ => (false, V::Inst(xi)),
        };
        let V::Inst(mi) = self.strip(mul_v) else { return false };
        let Op::Bin(Bin::Mul, p, q) = self.insts[mi as usize].op else { return false };
        let (base, exp) = match (log2_of(p), log2_of(q)) {
            (Some(base), _) => (base, q),
            (_, Some(base)) => (base, p),
            _ => return false,
        };
        if !check_base(base) || !self.finite_data(exp, nf) {
            return false;
        }
        let Some(exp_lo) = self.floor(exp, nf) else { return false };
        if is_legacy { exp_lo >= 0.0 } else { exp_lo > 0.0 }
    }

    /// `m` is `c × rsqrt(s)` with `c` finite and `s` a sum of squares of
    /// finite values, `c²` among them, OR `c × (1.0 / s)` with `s` a sum of
    /// non-negative finite terms including `c` or `c²`.
    fn normalised(&self, m: V, nf: &[bool]) -> bool {
        let V::Inst(mi) = m else { return false };
        let Op::Bin(Bin::Mul, p, q) = self.insts[mi as usize].op else { return false };
        let rsqrt_of = |x: V| match x {
            V::Inst(j) => match &self.insts[j as usize].op {
                Op::Call(_, args) if args.len() == 2 && self.int_k(args[0]).is_some_and(|k| k.1 == 25) => Some(args[1]),
                _ => None,
            },
            _ => None,
        };
        let rcp_of = |x: V| match x {
            V::Inst(j) => match &self.insts[j as usize].op {
                Op::Bin(Bin::SDiv | Bin::UDiv, num, den) if self.float_k(*num).is_some_and(|k| k.is_finite()) => {
                    Some(*den)
                }
                _ => None,
            },
            _ => None,
        };
        if let Some((c, s)) = match (rsqrt_of(p), rsqrt_of(q)) {
            (_, Some(s)) => Some((p, s)),
            (Some(s), _) => Some((q, s)),
            _ => None,
        } {
            if !self.finite_data(c, nf) {
                return false;
            }
            let mut squares = Vec::new();
            let base = self.strip_sign(c);
            return self.sum_of_squares(s, nf, &mut squares, 8)
                && (squares.contains(&self.strip(c)) || squares.contains(&base));
        }
        let (c, s) = match (rcp_of(p), rcp_of(q)) {
            (_, Some(s)) => (p, s),
            (Some(s), _) => (q, s),
            _ => return false,
        };
        if !self.finite_data(c, nf) {
            return false;
        }
        let mut terms = Vec::new();
        let base = self.strip_sign(c);
        self.sum_of_nonneg(s, nf, &mut terms, 8) && (terms.contains(&self.strip(c)) || terms.contains(&base))
    }

    /// Strips bitcasts plus float negation/abs (`0 - x`, `FAbs(x)`,
    /// sign-bit flip/clear) so `-c * rsqrt(...)` and `|c| * rsqrt(...)` match `c`.
    fn strip_sign(&self, v: V) -> V {
        let mut cur = self.strip(v);
        for _ in 0..4 {
            let V::Inst(i) = cur else { break };
            match &self.insts[i as usize].op {
                Op::Bin(Bin::Sub, z, x) if self.float_k(*z) == Some(0.0) => cur = self.strip(*x),
                Op::Bin(Bin::Xor, x, m) if self.int_k(*m) == Some((32, 0x8000_0000)) => cur = self.strip(*x),
                Op::Bin(Bin::And, x, m) if self.int_k(*m) == Some((32, 0x7FFF_FFFF)) => cur = self.strip(*x),
                Op::Call(_, args) if args.len() == 2 && self.int_k(args[0]).is_some_and(|k| k.1 == 6) => {
                    cur = self.strip(args[1]);
                }
                _ => break,
            }
        }
        cur
    }

    /// Checks whether `cond` being `taken` guarantees that `branch_val`
    /// (typically a guarded division `a / d`, `rsqrt(d)`, `sqrt(d)`, or
    /// `log2(d)`) is finite.
    fn select_branch_guarded(&self, cond: V, taken: bool, branch_val: V, nf: &[bool]) -> bool {
        let V::Inst(ci) = cond else { return false };
        let Op::Cmp(p, lhs, rhs) = self.insts[ci as usize].op else { return false };
        if p > pred::TRUE {
            return false;
        }
        // Extract `(var, kind)` guaranteed on `var` when `cond == taken`:
        // kind: 0 = strictly positive (`> 0`), 1 = non-negative (`>= 0`), 2 = non-zero (`!= 0`).
        let eff_p = if taken { p } else { p ^ 0x0F };
        // Normalize `k cmp x` -> `x swapped_cmp k`.
        let (var, k, p_norm) = if let Some(k) = self.float_k(rhs) {
            (lhs, k, eff_p)
        } else if let Some(k) = self.float_k(lhs) {
            // Swap GT (2) <-> LT (4).
            let sw = (eff_p & 9) | ((eff_p & 2) << 1) | ((eff_p & 4) >> 1);
            (rhs, k, sw)
        } else {
            return false;
        };
        if !k.is_finite() {
            return false;
        }
        // Check ordered predicates (bit 3 clear => NaN does not satisfy `p_norm`).
        let ordered = (p_norm & 8) == 0;
        let gt = (p_norm & 2) != 0;
        let lt = (p_norm & 4) != 0;
        let eq = (p_norm & 1) != 0;
        let pos = ordered && gt && !lt && ((!eq && k >= 0.0) || (eq && k > 0.0));
        let nonneg = pos || (ordered && gt && !lt && eq && k == 0.0);
        let neg = ordered && lt && !gt && ((!eq && k <= 0.0) || (eq && k < 0.0));
        let nonzero = pos || neg || (ordered && gt && lt && !eq && k == 0.0);
        if !nonzero && !nonneg {
            return false;
        }
        let guarded_var = self.strip(var);
        let V::Inst(bi) = self.strip(branch_val) else { return false };
        match &self.insts[bi as usize].op {
            Op::Bin(Bin::SDiv | Bin::UDiv, a, b)
                if matches!(self.types[self.insts[bi as usize].ty.0 as usize], TypeDef::Float) =>
            {
                nonzero && self.strip(*b) == guarded_var && self.finite_data(*a, nf)
            }
            Op::Call(_, args) => {
                let Some((_, code)) = args.first().and_then(|a| self.int_k(*a)) else {
                    return false;
                };
                match (code, &args[1..]) {
                    (23 | 25, [x]) => pos && self.strip(*x) == guarded_var && self.finite_data(*x, nf),
                    (24, [x]) => nonneg && self.strip(*x) == guarded_var && self.finite_data(*x, nf),
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// Whether `s` is a sum of finite non-negative values; collects each summand
    /// (and squared base) into `out`.
    fn sum_of_nonneg(&self, s: V, nf: &[bool], out: &mut Vec<V>, depth: u32) -> bool {
        if let Some(k) = self.float_k(s) {
            return k.is_finite() && k >= 0.0;
        }
        let Some(depth) = depth.checked_sub(1) else { return false };
        let stripped = self.strip(s);
        let V::Inst(i) = stripped else { return false };
        match &self.insts[i as usize].op {
            Op::Bin(Bin::Add, a, b) => {
                self.sum_of_nonneg(*a, nf, out, depth) && self.sum_of_nonneg(*b, nf, out, depth)
            }
            Op::Bin(Bin::Mul, a, b) if self.strip(*a) == self.strip(*b) => {
                // Only `a*a / (a*a + ...)` is bounded in `[0, 1]`; unsquared
                // `a / (a*a + ...)` overflows to `inf` when tiny `a` underflows
                // `a*a` to `0.0`.
                out.push(stripped);
                self.finite_data(*a, nf)
            }
            Op::Call(_, args)
                if args.len() == 4
                    && self.int_k(args[0]).is_some_and(|k| k.1 == 46)
                    && self.strip(args[1]) == self.strip(args[2]) =>
            {
                self.finite_data(args[1], nf) && self.sum_of_nonneg(args[3], nf, out, depth)
            }
            _ if self.finite_data(stripped, nf) && self.floor(stripped, nf).is_some_and(|lo| lo >= 0.0) => {
                out.push(stripped);
                true
            }
            _ => false,
        }
    }

    /// A float through casts there and back.
    fn strip(&self, mut v: V) -> V {
        while let V::Inst(i) = v {
            match self.insts[i as usize].op {
                Op::Cast(Cast::Bitcast, x) => v = x,
                _ => break,
            }
        }
        v
    }

    /// Whether `s` is a sum of squares of finite values (and finite constants
    /// not below 0); the values squared go to `out`.
    fn sum_of_squares(&self, s: V, nf: &[bool], out: &mut Vec<V>, depth: u32) -> bool {
        if let Some(k) = self.float_k(s) {
            return k.is_finite() && k >= 0.0;
        }
        let Some(depth) = depth.checked_sub(1) else { return false };
        let V::Inst(i) = self.strip(s) else { return false };
        let square = |u: V, out: &mut Vec<V>| {
            out.push(self.strip(u));
            self.finite_data(u, nf)
        };
        match &self.insts[i as usize].op {
            Op::Bin(Bin::Mul, a, b) if self.strip(*a) == self.strip(*b) => square(*a, out),
            Op::Bin(Bin::Add, a, b) => {
                self.sum_of_squares(*a, nf, out, depth) && self.sum_of_squares(*b, nf, out, depth)
            }
            Op::Call(_, args)
                if args.len() == 4 && self.int_k(args[0]).is_some_and(|k| k.1 == 46) && self.strip(args[1]) == self.strip(args[2]) =>
            {
                square(args[1], out) && self.sum_of_squares(args[3], nf, out, depth)
            }
            _ => false,
        }
    }

    /// For a finite float ([`Module::finite_data`]'s sense): a value it is
    /// never below. Tracks lower bounds through sums, non-negative products,
    /// squares, `fma`, `fmax`/`fmin` (including `clamp`), `saturate`, `abs`,
    /// `frc`, `sqrt`/`rsqrt`/`exp2`, `select`, unsigned casts, and quotients.
    fn floor(&self, v: V, nf: &[bool]) -> Option<f32> {
        self.floor_in(v, nf, 8)
    }

    fn ceiling(&self, v: V, nf: &[bool]) -> Option<f32> {
        self.ceiling_in(v, nf, 8)
    }

    fn ceiling_in(&self, v: V, nf: &[bool], depth: u32) -> Option<f32> {
        if let Some(k) = self.float_k(v) {
            return k.is_finite().then_some(k);
        }
        let V::Inst(i) = self.strip(v) else {
            return self.float_k(self.strip(v)).filter(|k| k.is_finite());
        };
        let depth = depth.checked_sub(1)?;
        let inst = &self.insts[i as usize];
        let float = matches!(self.types[inst.ty.0 as usize], TypeDef::Float);
        let finite = |x: V| self.finite_data(x, nf);
        let hi = |x: V| self.ceiling_in(x, nf, depth);
        let lo = |x: V| self.floor_in(x, nf, depth);
        match &inst.op {
            Op::Cast(Cast::Bitcast, x) => hi(*x),
            Op::Bin(Bin::Add, a, b) if float => {
                let s = hi(*a)? + hi(*b)?;
                s.is_finite().then_some(s)
            }
            Op::Bin(Bin::Sub, a, b) if float => {
                let d = hi(*a)? - lo(*b)?;
                d.is_finite().then_some(d)
            }
            Op::Bin(Bin::Mul, a, b) if float => {
                let (la, ha, lb, hb) = (lo(*a), hi(*a), lo(*b), hi(*b));
                if let (Some(la), Some(ha), Some(lb), Some(hb)) = (la, ha, lb, hb) {
                    let p = (la * lb).max(la * hb).max(ha * lb).max(ha * hb);
                    return p.is_finite().then_some(p);
                }
                if let (Some(ha), Some(lb)) = (ha, lb)
                    && ha <= 0.0
                    && lb >= 0.0
                    && finite(*b)
                {
                    return Some(0.0);
                }
                if let (Some(la), Some(hb)) = (la, hb)
                    && la >= 0.0
                    && hb <= 0.0
                    && finite(*a)
                {
                    return Some(0.0);
                }
                None
            }
            Op::Select(_, a, b) => Some(hi(*a)?.max(hi(*b)?)),
            Op::Phi(incoming) if !incoming.is_empty() && !incoming.iter().any(|&(x, _)| x == V::Inst(i)) => {
                let mut best = f32::NEG_INFINITY;
                for &(x, _) in incoming {
                    best = best.max(hi(x)?);
                }
                best.is_finite().then_some(best)
            }
            Op::Call(_, args) => {
                let (_, code) = self.int_k(*args.first()?)?;
                match (code, &args[1..]) {
                    (36, [a, b]) => match (hi(*a), hi(*b)) {
                        (Some(ha), Some(hb)) => Some(ha.min(hb)),
                        (Some(ha), None) if finite(*b) => Some(ha),
                        (None, Some(hb)) if finite(*a) => Some(hb),
                        _ => None,
                    },
                    (35, [a, b]) => Some(hi(*a)?.max(hi(*b)?)),
                    (7, [_]) => Some(1.0),
                    (12 | 13, [x]) => finite(*x).then_some(1.0),
                    (21, [x]) => {
                        let hx = hi(*x)?;
                        (hx <= 127.0 && finite(v)).then(|| 2.0f32.powf(hx)).filter(|r| r.is_finite())
                    }
                    (22, [x]) => finite(*x).then_some(1.0),
                    (23, [x]) => {
                        let hx = hi(*x)?;
                        (hx > 0.0 && lo(*x).is_some_and(|l| l >= 0.0)).then(|| hx.log2())
                    }
                    (24, [x]) => {
                        let hx = hi(*x)?;
                        (hx >= 0.0 && lo(*x).is_some_and(|l| l >= 0.0)).then(|| hx.sqrt())
                    }
                    (25, [x]) => {
                        let lx = lo(*x)?;
                        (lx > 0.0 && finite(v)).then(|| 1.0 / lx.sqrt()).filter(|r| r.is_finite())
                    }
                    (130 | 131, [x]) => hi(*x).map(|h| h.clamp(-65504.0, 65504.0)).or_else(|| finite(*x).then_some(65504.0)),
                    (46, [a, b, c]) => {
                        let hc = hi(*c)?;
                        let (la, ha, lb, hb) = (lo(*a)?, hi(*a)?, lo(*b)?, hi(*b)?);
                        let p = (la * lb).max(la * hb).max(ha * lb).max(ha * hb) + hc;
                        p.is_finite().then_some(p)
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn floor_in(&self, v: V, nf: &[bool], depth: u32) -> Option<f32> {
        if let Some(k) = self.float_k(v) {
            return k.is_finite().then_some(k);
        }
        let V::Inst(i) = self.strip(v) else {
            return self.float_k(self.strip(v)).filter(|k| k.is_finite());
        };
        let depth = depth.checked_sub(1)?;
        let inst = &self.insts[i as usize];
        let float = matches!(self.types[inst.ty.0 as usize], TypeDef::Float);
        let finite = |x: V| self.finite_data(x, nf);
        let of = |x: V| self.floor_in(x, nf, depth);
        let hi = |x: V| self.ceiling_in(x, nf, depth);
        match &inst.op {
            Op::Cast(Cast::Bitcast, x) => of(*x),
            Op::Cast(Cast::UiToFp, _) => Some(0.0),
            Op::Bin(Bin::Add, a, b) if float => {
                let s = of(*a)? + of(*b)?;
                s.is_finite().then_some(s)
            }
            Op::Bin(Bin::Sub, a, b) if float => {
                let hi_b = self.ceiling_in(*b, nf, depth)?;
                let d = of(*a)? - hi_b;
                d.is_finite().then_some(d)
            }
            Op::Bin(Bin::And, a, b) => match (self.int_k(*a), self.int_k(*b)) {
                (_, Some((32, 0x7FFF_FFFF))) if finite(*a) => Some(0.0),
                (Some((32, 0x7FFF_FFFF)), _) if finite(*b) => Some(0.0),
                _ => None,
            },
            Op::Bin(Bin::Mul, a, b) if float => {
                if self.strip(*a) == self.strip(*b) {
                    if !finite(*a) {
                        return None;
                    }
                    if let Some(fa) = of(*a)
                        && fa > 0.0
                    {
                        let sq = fa * fa;
                        if sq.is_finite() {
                            return Some(sq);
                        }
                    }
                    return Some(0.0);
                }
                let (la, lb) = (of(*a), of(*b));
                if let (Some(fa), Some(fb)) = (la, lb)
                    && fa >= 0.0
                    && fb >= 0.0
                {
                    let p = fa * fb;
                    return p.is_finite().then_some(p);
                }
                if let (Some(la), Some(ha), Some(lb), Some(hb)) = (la, hi(*a), lb, hi(*b)) {
                    let p = (la * lb).min(la * hb).min(ha * lb).min(ha * hb);
                    return p.is_finite().then_some(p);
                }
                None
            }
            Op::Bin(Bin::SDiv | Bin::UDiv, a, b) if float => {
                let fa = of(*a)?;
                if fa < 0.0 {
                    return None;
                }
                if let Some(k) = self.float_k(*b)
                    && k.is_finite()
                    && k > 0.0
                {
                    let q = fa / k;
                    return q.is_finite().then_some(q);
                }
                if of(*b).is_some_and(|fb| fb > 0.0) {
                    // Float division `a / b` can underflow to `0.0` even when
                    // `a > 0` and `b` is finite, so only `>= 0.0` is sound.
                    Some(0.0)
                } else {
                    None
                }
            }
            Op::Select(_, a, b) => Some(of(*a)?.min(of(*b)?)),
            Op::Phi(incoming) if !incoming.is_empty() && !incoming.iter().any(|&(x, _)| x == V::Inst(i)) => {
                let mut best = f32::INFINITY;
                for &(x, _) in incoming {
                    best = best.min(of(x)?);
                }
                best.is_finite().then_some(best)
            }
            Op::Call(_, args) => {
                let (_, code) = self.int_k(*args.first()?)?;
                match (code, &args[1..]) {
                    (35, [a, b]) => match (of(*a), of(*b)) {
                        (Some(fa), Some(fb)) => Some(fa.max(fb)),
                        (Some(fa), None) if finite(*b) => Some(fa),
                        (None, Some(fb)) if finite(*a) => Some(fb),
                        _ => None,
                    },
                    (36, [a, b]) => Some(of(*a)?.min(of(*b)?)),
                    (7, [_]) => Some(0.0),
                    (12 | 13, [x]) => finite(*x).then_some(-1.0),
                    (6 | 22, [x]) => finite(*x).then_some(0.0),
                    (21, [x]) => {
                        if let Some(lo) = of(*x)
                            && lo >= -126.0
                            && finite(v)
                        {
                            Some(2.0f32.powf(lo).max(f32::MIN_POSITIVE))
                        } else {
                            finite(v).then_some(0.0)
                        }
                    }
                    (25, [_]) => finite(v).then_some(f32::MIN_POSITIVE),
                    (24, [x]) => finite(v).then(|| of(*x).filter(|&f| f >= 0.0).map_or(0.0, f32::sqrt)),
                    (26..=29, [x]) => of(*x).and_then(|f| (f >= 0.0).then_some(0.0)),
                    (130 | 131, [x]) => of(*x).map(|f| f.clamp(-65504.0, 65504.0)),
                    (46, [a, b, c]) => {
                        let fc = of(*c)?;
                        if self.strip(*a) == self.strip(*b) {
                            if !finite(*a) {
                                return None;
                            }
                            if let Some(fa) = of(*a)
                                && fa > 0.0
                            {
                                let lo = fa * fa + fc;
                                if lo.is_finite() {
                                    return Some(lo);
                                }
                            }
                            return Some(fc);
                        }
                        let (la, lb) = (of(*a), of(*b));
                        if let (Some(fa), Some(fb)) = (la, lb)
                            && fa >= 0.0
                            && fb >= 0.0
                        {
                            let lo = fa * fb + fc;
                            return lo.is_finite().then_some(lo);
                        }
                        if let (Some(la), Some(ha), Some(lb), Some(hb)) = (la, hi(*a), lb, hi(*b)) {
                            let lo = (la * lb).min(la * hb).min(ha * lb).min(ha * hb) + fc;
                            return lo.is_finite().then_some(lo);
                        }
                        None
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// The constant `x` of the integer type `ty`, kept sign-extended as
    /// [`Module::i32`] and [`Module::bool`] keep theirs.
    fn k(&mut self, ty: Ty, bits: u32, x: u64) -> V {
        self.int_const(ty, signed(bits, x & mask(bits)))
    }

    /// Whether `ty` is DXIL's opaque `"dx.types.Handle"` struct (selects on
    /// handles must not be rewritten by `InstCombine`).
    fn is_handle_ty(&self, ty: Ty) -> bool {
        matches!(
            &self.types[ty.0 as usize],
            TypeDef::Struct(Some(name), _) if name == "dx.types.Handle"
        )
    }

    /// Whether integer values `x` and `y` of width `bits` are bitwise
    /// complements (`y == ~x`).
    fn is_complement(&self, x: V, y: V, bits: u32) -> bool {
        let all = mask(bits);
        if let (Some((_, kx)), Some((_, ky))) = (self.int_k(x), self.int_k(y)) {
            return ((kx ^ ky) & all) == all;
        }
        let is_xor_all = |cand: V, base: V| -> bool {
            let V::Inst(ci) = cand else { return false };
            let Op::Bin(Bin::Xor, u, v) = self.insts[ci as usize].op else {
                return false;
            };
            (u == base && self.int_k(v).is_some_and(|(_, k)| k == all))
                || (v == base && self.int_k(u).is_some_and(|(_, k)| k == all))
        };
        is_xor_all(y, x) || is_xor_all(x, y)
    }

    /// Rewrites instruction `i` (type `i1`) to `!c` without creating new
    /// instructions, preserving the hard guard that `pred::ONE` is never
    /// emitted (so `pred::UEQ` is never inverted to `pred::ONE`).
    fn negate_bool(&mut self, i: u32, c: V, changed: &mut bool) -> Option<V> {
        if let Some((_, k)) = self.int_k(c) {
            return Some(self.bool(k == 0));
        }
        if let V::Inst(ci) = c {
            match self.insts[ci as usize].op {
                Op::Bin(Bin::Xor, a, b) => {
                    if self.int_k(b).is_some_and(|(bits, k)| bits == 1 && k == 1) {
                        return Some(a);
                    }
                    if self.int_k(a).is_some_and(|(bits, k)| bits == 1 && k == 1) {
                        return Some(b);
                    }
                }
                Op::Cmp(p, a, b)
                    if (0..=15).contains(&p) || (pred::EQ..=pred::SLE).contains(&p) =>
                {
                    let opp = opposite(p);
                    // Hard AMD driver guard: never emit `pred::ONE (6)`.
                    if p != pred::UEQ && opp != pred::ONE {
                        self.insts[i as usize].op = Op::Cmp(opp, a, b);
                        *changed = true;
                        return None;
                    }
                }
                _ => {}
            }
        }
        let one = self.bool(true);
        self.insts[i as usize].op = Op::Bin(Bin::Xor, c, one);
        *changed = true;
        None
    }

    /// Depth-bounded `(known_zero, known_one)` bit analysis for an integer
    /// value `v` of width `bits`. Returned bitmasks are masked to `mask(bits)`
    /// and satisfy `known_zero & known_one == 0`.
    fn known_bits(&self, v: V, bits: u32, depth: u32) -> (u64, u64) {
        let all = mask(bits);
        if let Some((_, k)) = self.int_k(v) {
            return ((!k) & all, k & all);
        }
        let V::Inst(i) = v else { return (0, 0) };
        let Some(next) = depth.checked_sub(1) else {
            return (0, 0);
        };
        let inst = &self.insts[i as usize];
        if self.int_bits(inst.ty) != Some(bits) {
            return (0, 0);
        }
        match &inst.op {
            Op::Bin(op, a, b) => match op {
                Bin::And => {
                    let (za, oa) = self.known_bits(*a, bits, next);
                    let (zb, ob) = self.known_bits(*b, bits, next);
                    ((za | zb) & all, (oa & ob) & all)
                }
                Bin::Or => {
                    let (za, oa) = self.known_bits(*a, bits, next);
                    let (zb, ob) = self.known_bits(*b, bits, next);
                    ((za & zb) & all, (oa | ob) & all)
                }
                Bin::Xor => {
                    let (za, oa) = self.known_bits(*a, bits, next);
                    let (zb, ob) = self.known_bits(*b, bits, next);
                    (((za & zb) | (oa & ob)) & all, ((za & ob) | (oa & zb)) & all)
                }
                Bin::Add => {
                    let (za, oa) = self.known_bits(*a, bits, next);
                    let (zb, ob) = self.known_bits(*b, bits, next);
                    let pa = (!za) & all;
                    let pb = (!zb) & all;
                    let c_min = oa.wrapping_add(ob) ^ oa ^ ob;
                    let c_max = pa.wrapping_add(pb) ^ pa ^ pb;
                    let known = (za | oa) & (zb | ob) & !(c_max ^ c_min) & all;
                    let sum = oa.wrapping_add(ob);
                    (known & !sum, known & sum)
                }
                Bin::Sub => {
                    let (za, oa) = self.known_bits(*a, bits, next);
                    let (zb, ob) = self.known_bits(*b, bits, next);
                    let pa = (!za) & all;
                    let p_nb = (!ob) & all;
                    let c_min = oa.wrapping_add(zb).wrapping_add(1) ^ oa ^ zb;
                    let c_max = pa.wrapping_add(p_nb).wrapping_add(1) ^ pa ^ p_nb;
                    let known = (za | oa) & (zb | ob) & !(c_max ^ c_min) & all;
                    let sum = oa.wrapping_add(zb).wrapping_add(1);
                    (known & !sum, known & sum)
                }
                Bin::Mul => {
                    let (za, _) = self.known_bits(*a, bits, next);
                    let (zb, _) = self.known_bits(*b, bits, next);
                    let tz =
                        (za.trailing_ones().min(bits) + zb.trailing_ones().min(bits)).min(bits);
                    (if tz == 0 { 0 } else { mask(tz) }, 0)
                }
                Bin::Shl => {
                    let Some((_, s)) = self.int_k(*b) else {
                        return (0, 0);
                    };
                    if s >= u64::from(bits) {
                        return (0, 0);
                    }
                    let (za, oa) = self.known_bits(*a, bits, next);
                    let low = if s == 0 { 0 } else { mask(s as u32) };
                    (((za << s) | low) & all, (oa << s) & all)
                }
                Bin::LShr => {
                    let Some((_, s)) = self.int_k(*b) else {
                        return (0, 0);
                    };
                    if s >= u64::from(bits) {
                        return (0, 0);
                    }
                    let (za, oa) = self.known_bits(*a, bits, next);
                    let high = if s == 0 {
                        0
                    } else {
                        all & !mask(bits - s as u32)
                    };
                    (((za >> s) | high) & all, (oa >> s) & all)
                }
                Bin::AShr => {
                    let Some((_, s)) = self.int_k(*b) else {
                        return (0, 0);
                    };
                    if s >= u64::from(bits) {
                        return (0, 0);
                    }
                    let (za, oa) = self.known_bits(*a, bits, next);
                    let sign = 1u64 << (bits - 1);
                    let high = if s == 0 {
                        0
                    } else {
                        all & !mask(bits - s as u32)
                    };
                    let kz = (za >> s) | if za & sign != 0 { high } else { 0 };
                    let ko = (oa >> s) | if oa & sign != 0 { high } else { 0 };
                    (kz & all, ko & all)
                }
                Bin::URem => {
                    let Some((_, k)) = self.int_k(*b) else {
                        return (0, 0);
                    };
                    if k == 0 {
                        (0, 0)
                    } else if k == 1 {
                        (all, 0)
                    } else {
                        let used_bits = 64 - (k - 1).leading_zeros();
                        (all & !mask(used_bits), 0)
                    }
                }
                _ => (0, 0),
            },
            Op::Cast(op, x) => {
                let Some(from_bits) = self.int_bits(self.type_of(*x)) else {
                    return (0, 0);
                };
                match op {
                    Cast::ZExt => {
                        let (zx, ox) = self.known_bits(*x, from_bits, next);
                        let high = all & !mask(from_bits);
                        ((zx | high) & all, ox & all)
                    }
                    Cast::SExt => {
                        let (zx, ox) = self.known_bits(*x, from_bits, next);
                        let sign = 1u64 << (from_bits - 1);
                        let high = all & !mask(from_bits);
                        let kz = zx | if zx & sign != 0 { high } else { 0 };
                        let ko = ox | if ox & sign != 0 { high } else { 0 };
                        (kz & all, ko & all)
                    }
                    Cast::Trunc => {
                        let (zx, ox) = self.known_bits(*x, from_bits, next);
                        (zx & all, ox & all)
                    }
                    _ => (0, 0),
                }
            }
            Op::Select(_, t, f) => {
                let (zt, ot) = self.known_bits(*t, bits, next);
                let (zf, of) = self.known_bits(*f, bits, next);
                ((zt & zf) & all, (ot & of) & all)
            }
            Op::Call(f, args) if bits == 32 => {
                let name = self.funcs[*f as usize].name.as_str();
                if name == "dx.op.unaryBits.i32"
                    && args.len() == 2
                    && self.int_k(args[0]) == Some((32, 31))
                {
                    // `Countbits` is always in `0..=32`.
                    ((!0x3Fu64) & all, 0)
                } else if name == "dx.op.binary.i32"
                    && args.len() == 3
                    && self.int_k(args[0]) == Some((32, 40))
                {
                    // `UMin(a, b)` is bounded above by any constant operand.
                    let k = self
                        .int_k(args[1])
                        .or_else(|| self.int_k(args[2]))
                        .map(|(_, k)| k);
                    match k {
                        Some(0) => (all, 0),
                        Some(k) => {
                            let used_bits = 64 - k.leading_zeros();
                            (all & !mask(used_bits), 0)
                        }
                        None => (0, 0),
                    }
                } else {
                    (0, 0)
                }
            }
            _ => (0, 0),
        }
    }

    /// Maps an `i32` arm that passed the float-arm predicate (a float bitcast,
    /// an `i32` constant, or `undef`) to its bit-identical `f32` value.
    fn map_i32_to_f32_arm(&mut self, f32_ty: Ty, v: V) -> V {
        if let Some(x) = self.float_bitcast_src(f32_ty, v) {
            x
        } else if let V::Const(c) = v {
            match self.consts[c as usize].1 {
                Const::Int(bits) => self.f32(bits as u32),
                Const::Undef => self.undef(f32_ty),
                _ => unreachable!(),
            }
        } else {
            unreachable!()
        }
    }

    /// [`INST_COMBINE`]: constant folding, idempotence, nested-clamp collapse,
    /// and known-bits bounds for `dx.op.binary.i32` (`IMax`/`IMin`/`UMax`/`UMin`)
    /// and `dx.op.unaryBits.i32` (`Countbits`/`FirstbitLo`/`FirstbitHi`/`FirstbitSHi`).
    fn simplify_call(&mut self, i: u32, ty: Ty, changed: &mut bool) -> Option<V> {
        let (f, argc, a0, a1, a2) = match &self.insts[i as usize].op {
            Op::Call(f, args) => match *args.as_slice() {
                [x0, x1] => (*f, 2usize, x0, x1, V::Global(0)),
                [x0, x1, x2] => (*f, 3usize, x0, x1, x2),
                _ => return None,
            },
            _ => return None,
        };
        if self.int_bits(ty) != Some(32) {
            return None;
        }
        let name = self.funcs[f as usize].name.as_str();
        if name == "dx.op.binary.i32"
            && argc == 3
            && let Some((32, code)) = self.int_k(a0)
            && matches!(code, 37..=40)
        {
            let (a, b) = (a1, a2);
            let eval = |x: u32, y: u32| -> u32 {
                match code {
                    37 => (x as i32).max(y as i32) as u32, // IMax
                    38 => (x as i32).min(y as i32) as u32, // IMin
                    39 => x.max(y),                        // UMax
                    _ => x.min(y),                         // UMin (40)
                }
            };
            if a == b {
                return Some(a);
            }
            let ka = self.int_k(a).map(|(_, v)| v as u32);
            let kb = self.int_k(b).map(|(_, v)| v as u32);
            if let (Some(x), Some(y)) = (ka, kb) {
                return Some(self.k(ty, 32, u64::from(eval(x, y))));
            }
            let (ident, absorb) = match code {
                37 => (i32::MIN as u32, i32::MAX as u32),
                38 => (i32::MAX as u32, i32::MIN as u32),
                39 => (0u32, u32::MAX),
                _ => (u32::MAX, 0u32),
            };
            if let Some(x) = ka {
                if x == ident {
                    return Some(b);
                }
                if x == absorb {
                    return Some(a);
                }
            }
            if let Some(y) = kb {
                if y == ident {
                    return Some(a);
                }
                if y == absorb {
                    return Some(b);
                }
            }
            if let Some((var, kv, k)) = match (ka, kb) {
                (Some(k), None) => Some((b, a, k)),
                (None, Some(k)) => Some((a, b, k)),
                _ => None,
            } {
                if matches!(code, 39 | 40) {
                    let (zv, ov) = self.known_bits(var, 32, 4);
                    let vmin = ov as u32;
                    let vmax = (!zv) as u32;
                    if code == 40 {
                        if vmax <= k {
                            return Some(var);
                        }
                        if vmin >= k {
                            return Some(kv);
                        }
                    } else {
                        if vmin >= k {
                            return Some(var);
                        }
                        if vmax <= k {
                            return Some(kv);
                        }
                    }
                }
                // Collapse nested same-op clamps: `op(op(x, k1), k2) -> op(x, eval(k1, k2))`.
                let inner_const = if let V::Inst(inner) = var
                    && let Op::Call(f2, ref args2) = self.insts[inner as usize].op
                    && f2 == f
                    && args2.len() == 3
                    && self.int_k(args2[0]) == Some((32, code))
                {
                    let (x2, y2) = (args2[1], args2[2]);
                    match (self.int_k(x2), self.int_k(y2)) {
                        (Some((32, k1)), None) => Some((y2, k1 as u32)),
                        (None, Some((32, k1))) => Some((x2, k1 as u32)),
                        _ => None,
                    }
                } else {
                    None
                };
                if let Some((orig, k1)) = inner_const {
                    let combined = eval(k1, k);
                    if combined == k1 {
                        return Some(var);
                    }
                    let kc = self.k(ty, 32, u64::from(combined));
                    self.insts[i as usize].op = Op::Call(f, vec![a0, orig, kc]);
                    *changed = true;
                    return None;
                }
            }
            // Idempotent absorption: `op(op(x, y), x) -> op(x, y)`.
            for (inner_v, other) in [(a, b), (b, a)] {
                if let V::Inst(inner) = inner_v
                    && let Op::Call(f2, ref args2) = self.insts[inner as usize].op
                    && f2 == f
                    && args2.len() == 3
                    && self.int_k(args2[0]) == Some((32, code))
                    && (args2[1] == other || args2[2] == other)
                {
                    return Some(inner_v);
                }
            }
            return None;
        }
        if name == "dx.op.unaryBits.i32"
            && argc == 2
            && let Some((32, code)) = self.int_k(a0)
            && let Some((32, x)) = self.int_k(a1)
        {
            let u = x as u32;
            let r = match code {
                31 => u.count_ones(),
                32 => {
                    if u == 0 {
                        u32::MAX
                    } else {
                        u.trailing_zeros()
                    }
                }
                33 => {
                    if u == 0 {
                        u32::MAX
                    } else {
                        u.leading_zeros()
                    }
                }
                34 => {
                    if u == 0 || u == u32::MAX {
                        u32::MAX
                    } else if (u as i32) < 0 {
                        (!u).leading_zeros()
                    } else {
                        u.leading_zeros()
                    }
                }
                _ => return None,
            };
            return Some(self.k(ty, 32, u64::from(r)));
        }
        None
    }

    /// The value instruction `i` is known to have without it, if any: a
    /// constant or an earlier value. May instead give `i` simpler operands
    /// (`changed` says so).
    fn simplify(&mut self, i: u32, passes: u32, changed: &mut bool) -> Option<V> {
        let ic = passes & INST_COMBINE != 0;
        let ty = self.insts[i as usize].ty;
        if self.legacy.contains(&i)
            && let Some(v) = self.legacy_product(i, changed)
        {
            return Some(v);
        }
        match self.insts[i as usize].op {
            Op::Bin(op, a, b) => {
                // Floats: `x + 0.0`, `x * 1.0` and the like are not `x` for
                // every `x` (a negative zero, a signalling NaN).
                let bits = self.int_bits(ty)?;
                let (ka, kb) = (self.int_k(a).map(|k| k.1), self.int_k(b).map(|k| k.1));
                let all = mask(bits);
                if let (Some(x), Some(y)) = (ka, kb) {
                    // A shift by the width or more and a division by zero
                    // have no defined result: left as they are.
                    let amount = u32::try_from(y).ok().filter(|&y| y < bits);
                    let r = match op {
                        Bin::Add => x.wrapping_add(y),
                        Bin::Sub => x.wrapping_sub(y),
                        Bin::Mul => x.wrapping_mul(y),
                        Bin::And => x & y,
                        Bin::Or => x | y,
                        Bin::Xor => x ^ y,
                        Bin::Shl => x << amount?,
                        Bin::LShr => x >> amount?,
                        Bin::AShr => (signed(bits, x) >> amount?) as u64,
                        Bin::UDiv if y != 0 => x / y,
                        Bin::URem if y != 0 => x % y,
                        _ => return None,
                    };
                    return Some(self.k(ty, bits, r));
                }
                if let Some(v) = match (op, ka, kb) {
                    (
                        Bin::Add | Bin::Sub | Bin::Or | Bin::Xor | Bin::Shl | Bin::LShr | Bin::AShr,
                        _,
                        Some(0),
                    ) => Some(a),
                    (Bin::Add | Bin::Or | Bin::Xor, Some(0), _) => Some(b),
                    (Bin::Mul | Bin::UDiv, _, Some(1)) => Some(a),
                    (Bin::Mul, Some(1), _) => Some(b),
                    (Bin::Mul | Bin::And, _, Some(0)) => Some(b),
                    (Bin::Mul | Bin::And, Some(0), _) => Some(a),
                    (Bin::And, _, Some(m)) if m == all => Some(a),
                    (Bin::And, Some(m), _) if m == all => Some(b),
                    (Bin::Or, _, Some(m)) if m == all => Some(b),
                    (Bin::Or, Some(m), _) if m == all => Some(a),
                    (Bin::And | Bin::Or, _, _) if a == b => Some(a),
                    // `And(ZExt(x: i16), 0xFFFF)` -> `ZExt(x: i16)`.
                    (Bin::And, None, Some(m)) | (Bin::And, Some(m), None) => {
                        let non_k = if ka.is_none() { a } else { b };
                        if let V::Inst(zi) = non_k
                            && let Op::Cast(Cast::ZExt, inner) = self.insts[zi as usize].op
                            && let Some(src_bits) = self.int_bits(self.type_of(inner))
                            && src_bits < bits
                            && (m & mask(src_bits)) == mask(src_bits)
                        {
                            return Some(non_k);
                        }
                        // Reassociate `And(And(x, k1), k2) -> And(x, k1 & k2)`.
                        if let V::Inst(ai) = non_k
                            && let Op::Bin(Bin::And, x, y) = self.insts[ai as usize].op
                        {
                            let inner_k = match (self.int_k(x), self.int_k(y)) {
                                (None, Some((_, k1))) => Some((x, k1)),
                                (Some((_, k1)), None) => Some((y, k1)),
                                _ => None,
                            };
                            if let Some((base, k1)) = inner_k {
                                let combined = self.k(ty, bits, k1 & m);
                                self.insts[i as usize].op = Op::Bin(Bin::And, base, combined);
                                *changed = true;
                            }
                        }
                        None
                    }
                    // Reassociate `Add(Add(x, k1), k2) -> Add(x, k1 + k2)` and
                    // `Or(Or(x, k1), k2) -> Or(x, k1 | k2)`.
                    (Bin::Add | Bin::Or, None, Some(k2)) | (Bin::Add | Bin::Or, Some(k2), None) => {
                        let non_k = if ka.is_none() { a } else { b };
                        if let V::Inst(ai) = non_k
                            && let Op::Bin(op2, x, y) = self.insts[ai as usize].op
                            && op2 == op
                        {
                            let inner_k = match (self.int_k(x), self.int_k(y)) {
                                (None, Some((_, k1))) => Some((x, k1)),
                                (Some((_, k1)), None) => Some((y, k1)),
                                _ => None,
                            };
                            if let Some((base, k1)) = inner_k {
                                let r = if op == Bin::Add { k1.wrapping_add(k2) } else { k1 | k2 };
                                let combined = self.k(ty, bits, r);
                                self.insts[i as usize].op = Op::Bin(op, base, combined);
                                *changed = true;
                            }
                        }
                        None
                    }
                    _ => None,
                } {
                    return Some(v);
                }
                if !ic {
                    return None;
                }
                // Core integer identities.
                if matches!(op, Bin::Sub | Bin::Xor) && a == b {
                    return Some(self.k(ty, bits, 0));
                }
                if op == Bin::URem && kb == Some(1) {
                    return Some(self.k(ty, bits, 0));
                }
                // Power-of-2 strength reductions: Mul -> Shl, UDiv -> LShr, URem -> And.
                match (op, ka, kb) {
                    (Bin::Mul, None, Some(k)) if k > 1 && k.is_power_of_two() => {
                        let s = self.k(ty, bits, u64::from(k.trailing_zeros()));
                        self.insts[i as usize].op = Op::Bin(Bin::Shl, a, s);
                        *changed = true;
                        return None;
                    }
                    (Bin::Mul, Some(k), None) if k > 1 && k.is_power_of_two() => {
                        let s = self.k(ty, bits, u64::from(k.trailing_zeros()));
                        self.insts[i as usize].op = Op::Bin(Bin::Shl, b, s);
                        *changed = true;
                        return None;
                    }
                    (Bin::UDiv, _, Some(k)) if k > 1 && k.is_power_of_two() => {
                        let s = self.k(ty, bits, u64::from(k.trailing_zeros()));
                        self.insts[i as usize].op = Op::Bin(Bin::LShr, a, s);
                        *changed = true;
                        return None;
                    }
                    (Bin::URem, _, Some(k)) if k > 1 && k.is_power_of_two() => {
                        let m = self.k(ty, bits, k - 1);
                        self.insts[i as usize].op = Op::Bin(Bin::And, a, m);
                        *changed = true;
                        return None;
                    }
                    _ => {}
                }
                // `Xor(Cmp(p, ca, cb), 1) -> Cmp(opposite(p), ca, cb)`
                // Hard guard: FORBIDDEN when `p == pred::UEQ (9)` because
                // `opposite(9) == pred::ONE (6)` breaks AMD drivers.
                if op == Bin::Xor
                    && bits == 1
                    && let Some(x) = match (ka, kb) {
                        (None, Some(1)) => Some(a),
                        (Some(1), None) => Some(b),
                        _ => None,
                    }
                    && let V::Inst(ci) = x
                    && let Op::Cmp(p, ca, cb) = self.insts[ci as usize].op
                    && ((0..=15).contains(&p) || (pred::EQ..=pred::SLE).contains(&p))
                {
                    let opp = opposite(p);
                    if p != pred::UEQ && opp != pred::ONE {
                        self.insts[i as usize].op = Op::Cmp(opp, ca, cb);
                        *changed = true;
                        return None;
                    }
                }
                // Constant reassociation for Add, And, Or, Xor (and Add(Sub(y, k1), k2)).
                if matches!(op, Bin::Add | Bin::And | Bin::Or | Bin::Xor)
                    && let Some((V::Inst(xi), k2)) = match (ka, kb) {
                        (None, Some(k)) => Some((a, k)),
                        (Some(k), None) => Some((b, k)),
                        _ => None,
                    }
                {
                    match self.insts[xi as usize].op {
                        Op::Bin(op2, a2, b2) if op2 == op => {
                            let inner = match (self.int_k(a2), self.int_k(b2)) {
                                (None, Some((_, k1))) => Some((a2, k1)),
                                (Some((_, k1)), None) => Some((b2, k1)),
                                _ => None,
                            };
                            if let Some((y, k1)) = inner {
                                let k = match op {
                                    Bin::Add => k1.wrapping_add(k2) & all,
                                    Bin::And => (k1 & k2) & all,
                                    Bin::Or => (k1 | k2) & all,
                                    _ => (k1 ^ k2) & all,
                                };
                                match (op, k) {
                                    (Bin::Add | Bin::Or | Bin::Xor, 0) => return Some(y),
                                    (Bin::And, 0) => return Some(self.k(ty, bits, 0)),
                                    (Bin::And, m) if m == all => return Some(y),
                                    (Bin::Or, m) if m == all => return Some(self.k(ty, bits, all)),
                                    _ => {
                                        let kc = self.k(ty, bits, k);
                                        self.insts[i as usize].op = Op::Bin(op, y, kc);
                                        *changed = true;
                                        return None;
                                    }
                                }
                            }
                        }
                        Op::Bin(Bin::Sub, y, b2) if op == Bin::Add => {
                            if let Some((_, k1)) = self.int_k(b2) {
                                let k = k2.wrapping_sub(k1) & all;
                                if k == 0 {
                                    return Some(y);
                                }
                                let kc = self.k(ty, bits, k);
                                self.insts[i as usize].op = Op::Bin(Bin::Add, y, kc);
                                *changed = true;
                                return None;
                            }
                        }
                        _ => {}
                    }
                }
                if op == Bin::Sub
                    && let Some(k2) = kb
                    && let V::Inst(xi) = a
                {
                    match self.insts[xi as usize].op {
                        Op::Bin(Bin::Add, a2, b2) => {
                            let inner = match (self.int_k(a2), self.int_k(b2)) {
                                (None, Some((_, k1))) => Some((a2, k1)),
                                (Some((_, k1)), None) => Some((b2, k1)),
                                _ => None,
                            };
                            if let Some((y, k1)) = inner {
                                let k = k1.wrapping_sub(k2) & all;
                                if k == 0 {
                                    return Some(y);
                                }
                                let kc = self.k(ty, bits, k);
                                self.insts[i as usize].op = Op::Bin(Bin::Add, y, kc);
                                *changed = true;
                                return None;
                            }
                        }
                        Op::Bin(Bin::Sub, y, b2) => {
                            if let Some((_, k1)) = self.int_k(b2) {
                                let k = k1.wrapping_add(k2) & all;
                                if k == 0 {
                                    return Some(y);
                                }
                                let kc = self.k(ty, bits, k);
                                self.insts[i as usize].op = Op::Bin(Bin::Sub, y, kc);
                                *changed = true;
                                return None;
                            }
                        }
                        _ => {}
                    }
                }
                // Shift reassociation (with strict `< bits` overflow guard) and
                // `Shl(And(x, m), s) -> Shl(x, s)` when `(m << s) == (all << s)`.
                if matches!(op, Bin::Shl | Bin::LShr | Bin::AShr)
                    && let Some(s2) = kb
                    && s2 < u64::from(bits)
                    && let V::Inst(ai) = a
                {
                    match self.insts[ai as usize].op {
                        Op::Bin(op2, y, b2) if op2 == op => {
                            if let Some((_, s1)) = self.int_k(b2)
                                && s1 < u64::from(bits)
                            {
                                let sum = s1 + s2;
                                if op == Bin::AShr {
                                    let clamped = sum.min(u64::from(bits - 1));
                                    let kc = self.k(ty, bits, clamped);
                                    self.insts[i as usize].op = Op::Bin(Bin::AShr, y, kc);
                                    *changed = true;
                                    return None;
                                } else if sum >= u64::from(bits) {
                                    // Both shifts were in-bounds; total shift >= width zeroes all bits.
                                    // Never emit a shift amount >= width (UB/poison in DXIL).
                                    return Some(self.k(ty, bits, 0));
                                } else {
                                    let kc = self.k(ty, bits, sum);
                                    self.insts[i as usize].op = Op::Bin(op, y, kc);
                                    *changed = true;
                                    return None;
                                }
                            }
                        }
                        Op::Bin(Bin::And, a2, b2) if op == Bin::Shl => {
                            let inner = match (self.int_k(a2), self.int_k(b2)) {
                                (None, Some((_, m))) => Some((a2, m)),
                                (Some((_, m)), None) => Some((b2, m)),
                                _ => None,
                            };
                            if let Some((x, m)) = inner
                                && ((m << s2) & all) == ((all << s2) & all)
                            {
                                self.insts[i as usize].op = Op::Bin(Bin::Shl, x, b);
                                *changed = true;
                                return None;
                            }
                        }
                        _ => {}
                    }
                }
                // `v_bfi_b32` equal-arm `Or(And(m, a), And(~m, a)) -> a`,
                // `Or(m, And(~m, b)) -> Or(m, b)`, and boolean absorption.
                if op == Bin::Or {
                    if let (V::Inst(la), V::Inst(rb)) = (a, b)
                        && let (&Op::Bin(Bin::And, p1, q1), &Op::Bin(Bin::And, p2, q2)) =
                            (&self.insts[la as usize].op, &self.insts[rb as usize].op)
                    {
                        for (m1, v1) in [(p1, q1), (q1, p1)] {
                            for (m2, v2) in [(p2, q2), (q2, p2)] {
                                if v1 == v2 && self.is_complement(m1, m2, bits) {
                                    return Some(v1);
                                }
                            }
                        }
                    }
                    for (other, cand_and) in [(a, b), (b, a)] {
                        if let V::Inst(ai) = cand_and
                            && let Op::Bin(Bin::And, p, q) = self.insts[ai as usize].op
                        {
                            if p == other || q == other {
                                return Some(other);
                            }
                            if self.is_complement(other, p, bits) {
                                self.insts[i as usize].op = Op::Bin(Bin::Or, other, q);
                                *changed = true;
                                return None;
                            }
                            if self.is_complement(other, q, bits) {
                                self.insts[i as usize].op = Op::Bin(Bin::Or, other, p);
                                *changed = true;
                                return None;
                            }
                        }
                    }
                }
                if op == Bin::And {
                    for (other, cand_or) in [(a, b), (b, a)] {
                        if let V::Inst(oi) = cand_or
                            && let Op::Bin(Bin::Or, p, q) = self.insts[oi as usize].op
                            && (p == other || q == other)
                        {
                            return Some(other);
                        }
                    }
                }
                // Depth-4 known-bits simplifications.
                if op == Bin::And
                    && let Some((x, m)) = match (ka, kb) {
                        (None, Some(m)) => Some((a, m)),
                        (Some(m), None) => Some((b, m)),
                        _ => None,
                    }
                {
                    let (zx, ox) = self.known_bits(x, bits, 4);
                    if (m & !zx) & all == 0 {
                        return Some(self.k(ty, bits, 0));
                    }
                    if (m | zx) & all == all {
                        return Some(x);
                    }
                    if ((zx | !m) | (ox & m)) & all == all {
                        return Some(self.k(ty, bits, ox & m));
                    }
                }
                if op == Bin::Or
                    && let Some((x, m)) = match (ka, kb) {
                        (None, Some(m)) => Some((a, m)),
                        (Some(m), None) => Some((b, m)),
                        _ => None,
                    }
                {
                    let (zx, ox) = self.known_bits(x, bits, 4);
                    if (m & !ox) & all == 0 {
                        return Some(x);
                    }
                    if (m | ox) & all == all {
                        return Some(self.k(ty, bits, all));
                    }
                    if ((zx & !m) | (ox | m)) & all == all {
                        return Some(self.k(ty, bits, ox | m));
                    }
                }
                let (kz, ko) = self.known_bits(V::Inst(i), bits, 4);
                if (kz | ko) & all == all {
                    return Some(self.k(ty, bits, ko));
                }
                None
            }
            Op::Cmp(p, a, b) if p <= pred::TRUE => {
                // Two float constants compare one way (`v_mul_legacy` asks
                // whether its constant factor is zero).
                let (V::Const(x), V::Const(y)) = (a, b) else {
                    return None;
                };
                let (Const::Float(x), Const::Float(y)) =
                    (&self.consts[x as usize].1, &self.consts[y as usize].1)
                else {
                    return None;
                };
                let (x, y) = (f32::from_bits(*x), f32::from_bits(*y));
                let unordered = x.is_nan() || y.is_nan();
                // Bits 0-2 of a predicate: equal, greater, less; bit 3:
                // or unordered.
                let holds = if unordered {
                    p & 8 != 0
                } else {
                    (p & 1 != 0 && x == y) || (p & 2 != 0 && x > y) || (p & 4 != 0 && x < y)
                };
                Some(self.bool(holds))
            }
            Op::Cmp(p, a, b) => {
                if !(pred::EQ..=pred::SLE).contains(&p) {
                    return None;
                }
                let holds = |x: u64, y: u64, bits: u32| {
                    let (sx, sy) = (signed(bits, x), signed(bits, y));
                    match p {
                        pred::EQ => x == y,
                        pred::NE => x != y,
                        pred::IUGT => x > y,
                        pred::IUGE => x >= y,
                        pred::IULT => x < y,
                        pred::IULE => x <= y,
                        pred::SGT => sx > sy,
                        pred::SGE => sx >= sy,
                        pred::SLT => sx < sy,
                        _ => sx <= sy,
                    }
                };
                if let (Some((bits, x)), Some((_, y))) = (self.int_k(a), self.int_k(b)) {
                    return Some(self.bool(holds(x, y, bits)));
                }
                if a == b {
                    return Some(self.bool(holds(0, 0, 32)));
                }
                // A bit widened and tested again is the bit.
                if p == pred::NE
                    && self.int_k(b).is_some_and(|k| k.1 == 0)
                    && let V::Inst(z) = a
                    && let Op::Cast(Cast::ZExt, x) = self.insts[z as usize].op
                    && self.type_of(x) == ty
                {
                    return Some(x);
                }
                if !ic {
                    return None;
                }
                let op_bits = self.int_bits(self.type_of(a))?;
                let op_all = mask(op_bits);
                // `Cmp(p, Select(c, k1, k2), k)` -> `c` / `!c` / constant (and swapped).
                if let Some((c, ht, hf)) = match (a, self.int_k(a), b, self.int_k(b)) {
                    (V::Inst(s), None, _, Some((bits, k))) => {
                        if let Op::Select(c, t, f) = self.insts[s as usize].op
                            && let (Some((_, k1)), Some((_, k2))) = (self.int_k(t), self.int_k(f))
                        {
                            Some((c, holds(k1, k, bits), holds(k2, k, bits)))
                        } else {
                            None
                        }
                    }
                    (_, Some((bits, k)), V::Inst(s), None) => {
                        if let Op::Select(c, t, f) = self.insts[s as usize].op
                            && let (Some((_, k1)), Some((_, k2))) = (self.int_k(t), self.int_k(f))
                        {
                            Some((c, holds(k, k1, bits), holds(k, k2, bits)))
                        } else {
                            None
                        }
                    }
                    _ => None,
                } {
                    return match (ht, hf) {
                        (true, true) => Some(self.bool(true)),
                        (false, false) => Some(self.bool(false)),
                        (true, false) => Some(c),
                        (false, true) => self.negate_bool(i, c, changed),
                    };
                }
                // `Cmp(EQ/NE, ZExt/SExt(i1), k)` -> `x` / `!x` / constant.
                if matches!(p, pred::EQ | pred::NE)
                    && let Some((V::Inst(z), k)) = match (self.int_k(a), self.int_k(b)) {
                        (None, Some((_, k))) => Some((a, k)),
                        (Some((_, k)), None) => Some((b, k)),
                        _ => None,
                    }
                    && let Op::Cast(cast_op @ (Cast::ZExt | Cast::SExt), x) =
                        self.insts[z as usize].op
                    && self.type_of(x) == ty
                {
                    let true_val = if cast_op == Cast::ZExt { 1 } else { op_all };
                    let (ht, hf) = if p == pred::EQ {
                        (true_val == k, 0 == k)
                    } else {
                        (true_val != k, 0 != k)
                    };
                    return match (ht, hf) {
                        (true, true) => Some(self.bool(true)),
                        (false, false) => Some(self.bool(false)),
                        (true, false) => Some(x),
                        (false, true) => self.negate_bool(i, x, changed),
                    };
                }
                // Depth-4 known-bits comparison folding (never touches NaN bitmasks,
                // since `(bitcast(f) & 0x7FFF_FFFF)` has `min=0, max=0x7FFF_FFFF`).
                let (za, oa) = self.known_bits(a, op_bits, 4);
                let (zb, ob) = self.known_bits(b, op_bits, 4);
                let disjoint = ((oa & zb) | (za & ob)) & op_all != 0;
                let a_min = oa;
                let a_max = (!za) & op_all;
                let b_min = ob;
                let b_max = (!zb) & op_all;
                let decided = match p {
                    pred::EQ if disjoint => Some(false),
                    pred::NE if disjoint => Some(true),
                    pred::IULT if a_max < b_min => Some(true),
                    pred::IULT if a_min >= b_max => Some(false),
                    pred::IULE if a_max <= b_min => Some(true),
                    pred::IULE if a_min > b_max => Some(false),
                    pred::IUGT if a_min > b_max => Some(true),
                    pred::IUGT if a_max <= b_min => Some(false),
                    pred::IUGE if a_min >= b_max => Some(true),
                    pred::IUGE if a_max < b_min => Some(false),
                    _ => None,
                };
                decided.map(|h| self.bool(h))
            }
            Op::Select(mut c, mut t, mut f) => {
                if let Some((_, c)) = self.int_k(c) {
                    return Some(if c != 0 { t } else { f });
                }
                // Hard invariant: never rewrite `Select` on `"dx.types.Handle"`.
                let is_handle = self.is_handle_ty(ty);
                let mut inner = false;
                // `Select(xor(c, 1), t, f) -> Select(c, f, t)`.
                if ic
                    && !is_handle
                    && let V::Inst(ci) = c
                    && let Op::Bin(Bin::Xor, xa, xb) = self.insts[ci as usize].op
                {
                    if self.int_k(xb).is_some_and(|(bits, k)| bits == 1 && k == 1) {
                        (c, t, f, inner) = (xa, f, t, true);
                    } else if self.int_k(xa).is_some_and(|(bits, k)| bits == 1 && k == 1) {
                        (c, t, f, inner) = (xb, f, t, true);
                    }
                }
                // Under the same condition an inner select is one of its
                // operands (two guarded writes of one register in a row).
                while let V::Inst(x) = t
                    && let Op::Select(c2, t2, _) = self.insts[x as usize].op
                    && c2 == c
                {
                    (t, inner) = (t2, true);
                }
                while let V::Inst(x) = f
                    && let Op::Select(c2, _, f2) = self.insts[x as usize].op
                    && c2 == c
                {
                    (f, inner) = (f2, true);
                }
                if t == f {
                    return Some(t);
                }
                if self.int_bits(ty) == Some(1) {
                    let kt = self.int_k(t).map(|k| k.1);
                    let kf = self.int_k(f).map(|k| k.1);
                    if kt == Some(1) && kf == Some(0) {
                        return Some(c);
                    }
                    if ic {
                        if kt == Some(0) && kf == Some(1) {
                            return self.negate_bool(i, c, changed);
                        }
                        // `Select(c, true, b) -> Or(c, b)` and `Select(c, c, b) -> Or(c, b)`.
                        if kt == Some(1) || t == c {
                            self.insts[i as usize].op = Op::Bin(Bin::Or, c, f);
                            *changed = true;
                            return None;
                        }
                        // `Select(c, a, false) -> And(c, a)` and `Select(c, a, c) -> And(c, a)`.
                        if kf == Some(0) || f == c {
                            self.insts[i as usize].op = Op::Bin(Bin::And, c, t);
                            *changed = true;
                            return None;
                        }
                    }
                }
                if inner {
                    self.insts[i as usize].op = Op::Select(c, t, f);
                    *changed = true;
                }
                None
            }
            Op::Cast(op, x) => {
                let from = self.type_of(x);
                let through = match x {
                    V::Inst(y) => match self.insts[y as usize].op {
                        Op::Cast(op2, z) => Some((op2, z)),
                        _ => None,
                    },
                    _ => None,
                };
                match op {
                    Cast::Bitcast => {
                        if from == ty {
                            return Some(x);
                        }
                        // There and back: the bits are the same.
                        if let Some((Cast::Bitcast, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        // `Bitcast(Select(c, Bitcast(a), Bitcast(b)))` -> `Select(c, a, b)`.
                        if let V::Inst(si) = x
                            && let Op::Select(c, ta, fb) = self.insts[si as usize].op
                            && let (V::Inst(ai), V::Inst(bi)) = (ta, fb)
                            && let (Op::Cast(Cast::Bitcast, a0), Op::Cast(Cast::Bitcast, b0)) =
                                (self.insts[ai as usize].op.clone(), self.insts[bi as usize].op.clone())
                            && self.type_of(a0) == ty
                            && self.type_of(b0) == ty
                        {
                            self.insts[i as usize].op = Op::Select(c, a0, b0);
                            *changed = true;
                            return None;
                        }
                        // Peephole: `bitcast(select(c, bitcast(f1)|k1, bitcast(f2)|k2))`
                        // -> `select(c, f1|f32(k1), f2|f32(k2))`.
                        if ic
                            && matches!(self.types[ty.0 as usize], TypeDef::Float)
                            && self.int_bits(from) == Some(32)
                            && let V::Inst(s) = x
                            && let Op::Select(c, t, f) = self.insts[s as usize].op
                        {
                            let is_f32_arm = |v: V| -> bool {
                                self.float_bitcast_src(ty, v).is_some()
                                    || matches!(
                                        v,
                                        V::Const(ci)
                                            if matches!(
                                                self.consts[ci as usize].1,
                                                Const::Int(_) | Const::Undef
                                            )
                                    )
                            };
                            if is_f32_arm(t) && is_f32_arm(f) {
                                let ft = self.map_i32_to_f32_arm(ty, t);
                                let ff = self.map_i32_to_f32_arm(ty, f);
                                if ft == ff {
                                    return Some(ft);
                                }
                                self.insts[i as usize].op = Op::Select(c, ft, ff);
                                *changed = true;
                                return None;
                            }
                        }
                        let V::Const(c) = x else { return None };
                        let to_float = matches!(self.types[ty.0 as usize], TypeDef::Float);
                        let to_half = matches!(self.types[ty.0 as usize], TypeDef::Half);
                        match self.consts[c as usize].1 {
                            Const::Int(bits) if to_float && self.int_bits(from) == Some(32) => {
                                Some(self.f32(bits as u32))
                            }
                            Const::Float(bits) if self.int_bits(ty) == Some(32) => {
                                Some(self.int_const(ty, i64::from(bits as i32)))
                            }
                            Const::Int(bits) if to_half && self.int_bits(from) == Some(16) => {
                                Some(self.f16(bits as u16))
                            }
                            Const::Half(bits) if self.int_bits(ty) == Some(16) => {
                                Some(self.int_const(ty, i64::from(bits as i16)))
                            }
                            _ => None,
                        }
                    }
                    Cast::ZExt | Cast::SExt | Cast::Trunc => {
                        let to = self.int_bits(ty)?;
                        if let Some((bits, k)) = self.int_k(x) {
                            let k = if op == Cast::SExt {
                                signed(bits, k) as u64
                            } else {
                                k
                            };
                            return Some(self.k(ty, to, k));
                        }
                        // Widened and narrowed again.
                        if op == Cast::Trunc
                            && let Some((Cast::ZExt | Cast::SExt, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        // Pack/unpack peepholes for 16-bit half-word pairs packed in i32:
                        // 1) `Trunc(Or(lo, Shl(hi, 16)), i16)` -> `Trunc(lo, i16)`
                        // 2) `Trunc(LShr(Or(lo16, Shl(ZExt(hi: i16), 16)), 16), i16)` -> `hi`
                        if op == Cast::Trunc && to == 16 && let V::Inst(xi) = x {
                            match self.insts[xi as usize].op {
                                Op::Bin(Bin::Or, a, b) => {
                                    let is_hi_shift = |v: V| {
                                        matches!(v, V::Inst(s) if matches!(self.insts[s as usize].op, Op::Bin(Bin::Shl, _, sh) if self.int_k(sh).is_some_and(|k| k.1 >= 16)))
                                    };
                                    if is_hi_shift(b) {
                                        self.insts[i as usize].op = Op::Cast(Cast::Trunc, a);
                                        *changed = true;
                                        return None;
                                    }
                                    if is_hi_shift(a) {
                                        self.insts[i as usize].op = Op::Cast(Cast::Trunc, b);
                                        *changed = true;
                                        return None;
                                    }
                                }
                                Op::Bin(Bin::LShr, src, sh) if self.int_k(sh).is_some_and(|k| k.1 == 16) => {
                                    if let V::Inst(oi) = src
                                        && let Op::Bin(Bin::Or, a, b) = self.insts[oi as usize].op
                                    {
                                        let is_lo16 = |v: V| {
                                            if let Some((_, k)) = self.int_k(v) {
                                                return (k >> 16) == 0;
                                            }
                                            let V::Inst(vi) = v else { return false };
                                            match self.insts[vi as usize].op {
                                                Op::Cast(Cast::ZExt, inner) => {
                                                    self.int_bits(self.type_of(inner)).is_some_and(|b| b <= 16)
                                                }
                                                Op::Bin(Bin::And, x, y) => {
                                                    self.int_k(x)
                                                        .or_else(|| self.int_k(y))
                                                        .is_some_and(|k| (k.1 >> 16) == 0)
                                                }
                                                _ => false,
                                            }
                                        };
                                        let shl16_of_i16 = |v: V| -> Option<V> {
                                            let V::Inst(si) = v else { return None };
                                            let Op::Bin(Bin::Shl, val, s) = self.insts[si as usize].op else {
                                                return None;
                                            };
                                            if !self.int_k(s).is_some_and(|k| k.1 == 16) {
                                                return None;
                                            }
                                            let V::Inst(zi) = val else { return None };
                                            if let Op::Cast(Cast::ZExt | Cast::SExt, inner) = self.insts[zi as usize].op
                                                && self.type_of(inner) == ty
                                            {
                                                return Some(inner);
                                            }
                                            None
                                        };
                                        if is_lo16(a) && let Some(hi) = shl16_of_i16(b) {
                                            return Some(hi);
                                        }
                                        if is_lo16(b) && let Some(hi) = shl16_of_i16(a) {
                                            return Some(hi);
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                        None
                    }
                    _ => None,
                }
            }
            Op::Call(_, ref args) if !args.is_empty() => {
                let code = self.int_k(args[0])?.1;
                let args = args.clone();
                if ic && let Some(v) = self.simplify_call(i, ty, changed) {
                    return Some(v);
                }
                match (code, &args[1..]) {
                    // `Saturate(Saturate(x)) -> Saturate(x)` (op 7).
                    (7, &[x]) => {
                        if let V::Inst(xi) = x
                            && let Op::Call(_, ref inner) = self.insts[xi as usize].op
                            && inner.first().and_then(|v| self.int_k(*v)).is_some_and(|k| k.1 == 7)
                        {
                            return Some(x);
                        }
                        None
                    }
                    // `FAbs(FAbs(x)) -> FAbs(x)`, `FAbs(Saturate(x)) -> Saturate(x)` (op 6).
                    (6, &[x]) => {
                        if let V::Inst(xi) = x
                            && let Op::Call(_, ref inner) = self.insts[xi as usize].op
                            && inner.first().and_then(|v| self.int_k(*v)).is_some_and(|k| matches!(k.1, 6 | 7))
                        {
                            return Some(x);
                        }
                        None
                    }
                    // `UMin(k1, k2) -> min(k1, k2)` & `UMin(UMin(x, k1), k2) -> UMin(x, min(k1, k2))` (op 40).
                    (40, &[a, b]) => {
                        if let (Some((bits, x)), Some((_, y))) = (self.int_k(a), self.int_k(b)) {
                            return Some(self.k(ty, bits, x.min(y)));
                        }
                        if a == b {
                            return Some(a);
                        }
                        let (non_k, bits, k2) = match (self.int_k(a), self.int_k(b)) {
                            (None, Some((bits, k))) => (a, bits, k),
                            (Some((bits, k)), None) => (b, bits, k),
                            _ => return None,
                        };
                        if let V::Inst(ui) = non_k
                            && let Op::Call(_, ref inner) = self.insts[ui as usize].op
                            && inner.len() == 3
                            && inner.first().and_then(|v| self.int_k(*v)).is_some_and(|k| k.1 == 40)
                        {
                            let (ia, ib) = (inner[1], inner[2]);
                            let inner_k = match (self.int_k(ia), self.int_k(ib)) {
                                (None, Some((_, k1))) => Some((ia, k1)),
                                (Some((_, k1)), None) => Some((ib, k1)),
                                _ => None,
                            };
                            if let Some((base, k1)) = inner_k {
                                let kmin = self.k(ty, bits, k1.min(k2));
                                if let Op::Call(_, ref mut cur_args) = self.insts[i as usize].op {
                                    cur_args[1] = base;
                                    cur_args[2] = kmin;
                                    *changed = true;
                                }
                            }
                        }
                        None
                    }
                    // `legacyF16ToF32(ZExt(Bitcast(h: half, i16), i32)) -> FpExt(h, f32)` (op 131).
                    (131, &[x]) => {
                        if let V::Inst(zi) = x
                            && let Op::Cast(Cast::ZExt, b) = self.insts[zi as usize].op
                            && let V::Inst(bi) = b
                            && let Op::Cast(Cast::Bitcast, h) = self.insts[bi as usize].op
                            && matches!(self.types[self.type_of(h).0 as usize], TypeDef::Half)
                        {
                            self.insts[i as usize].op = Op::Cast(Cast::FpExt, h);
                            *changed = true;
                        }
                        None
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Promotes `i32` PHI (and, when `include_selects` is set, `i32` `Select`)
    /// webs whose data inputs are `f32 -> i32` bitcasts, `i32` constants/undefs,
    /// or other promoted web nodes — and whose users are solely `i32 -> f32`
    /// bitcasts or other promoted web nodes — directly to `f32`.
    fn promote_float_webs(&mut self, include_selects: bool) -> bool {
        let f32_ty = self
            .types
            .iter()
            .position(|t| matches!(t, TypeDef::Float))
            .map(|i| Ty(i as u32));
        let Some(f32_ty) = f32_ty else {
            return false;
        };
        let reached = self.reached();
        let n = self.insts.len();
        let mut cand = vec![false; n];
        let mut any_cand = false;
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &p in &blk.phis {
                let idx = p as usize;
                if self.int_bits(self.insts[idx].ty) == Some(32)
                    && matches!(self.insts[idx].op, Op::Phi(ref edges) if !edges.is_empty())
                {
                    cand[idx] = true;
                    any_cand = true;
                }
            }
            if include_selects {
                for &s in &blk.body {
                    let idx = s as usize;
                    if self.int_bits(self.insts[idx].ty) == Some(32)
                        && matches!(self.insts[idx].op, Op::Select(..))
                    {
                        cand[idx] = true;
                        any_cand = true;
                    }
                }
            }
        }
        if !any_cand {
            return false;
        }

        let mut users: Vec<Vec<u32>> = vec![Vec::new(); n];
        let mut term_used = vec![false; n];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &u in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[u as usize].op, |v| {
                    if let V::Inst(def) = v {
                        users[def as usize].push(u);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), _, _)) = blk.term {
                term_used[c as usize] = true;
            }
        }

        let is_i32_to_float_bitcast = |u: u32| -> bool {
            self.insts[u as usize].ty == f32_ty
                && matches!(self.insts[u as usize].op, Op::Cast(Cast::Bitcast, _))
        };

        // Greatest fixpoint: eliminate any candidate PHI/Select whose users or
        // data inputs are not float bitcasts, 32-bit int/undef constants, or
        // surviving candidates.
        loop {
            let mut eliminated = false;
            for i in 0..n {
                if !cand[i] {
                    continue;
                }
                if term_used[i] {
                    cand[i] = false;
                    eliminated = true;
                    continue;
                }
                let users_ok = users[i]
                    .iter()
                    .all(|&u| is_i32_to_float_bitcast(u) || cand[u as usize]);
                if !users_ok {
                    cand[i] = false;
                    eliminated = true;
                    continue;
                }
                let arm_ok = |v: V| -> bool {
                    self.float_bitcast_src(f32_ty, v).is_some()
                        || matches!(v, V::Inst(src) if cand[src as usize])
                        || matches!(
                            v,
                            V::Const(c) if matches!(self.consts[c as usize].1, Const::Int(_) | Const::Undef)
                        )
                };
                let inputs_ok = match self.insts[i].op {
                    Op::Phi(ref edges) => edges.iter().all(|&(v, _)| arm_ok(v)),
                    Op::Select(_, t, f) => arm_ok(t) && arm_ok(f),
                    _ => false,
                };
                if !inputs_ok {
                    cand[i] = false;
                    eliminated = true;
                }
            }
            if !eliminated {
                break;
            }
        }

        // Only promote webs connected to at least one actual float bitcast
        // (avoids touching pure-int constant/unused PHI/Select cycles).
        let mut witnessed = vec![false; n];
        for i in 0..n {
            if !cand[i] {
                continue;
            }
            let has_float_user = users[i].iter().any(|&u| is_i32_to_float_bitcast(u));
            let has_float_in = match self.insts[i].op {
                Op::Phi(ref edges) => edges
                    .iter()
                    .any(|&(v, _)| self.float_bitcast_src(f32_ty, v).is_some()),
                Op::Select(_, t, f) => {
                    self.float_bitcast_src(f32_ty, t).is_some()
                        || self.float_bitcast_src(f32_ty, f).is_some()
                }
                _ => false,
            };
            if has_float_user || has_float_in {
                witnessed[i] = true;
            }
        }
        loop {
            let mut grew = false;
            for i in 0..n {
                if !cand[i] {
                    continue;
                }
                let mut propagate = |v: V| {
                    if let V::Inst(src) = v {
                        let s = src as usize;
                        if cand[s] && (witnessed[i] ^ witnessed[s]) {
                            witnessed[i] = true;
                            witnessed[s] = true;
                            grew = true;
                        }
                    }
                };
                match self.insts[i].op {
                    Op::Phi(ref edges) => {
                        for &(v, _) in edges {
                            propagate(v);
                        }
                    }
                    Op::Select(_, t, f) => {
                        propagate(t);
                        propagate(f);
                    }
                    _ => {}
                }
            }
            if !grew {
                break;
            }
        }

        let mut promoted = false;
        for i in 0..n {
            if cand[i] && witnessed[i] {
                promoted = true;
            } else {
                cand[i] = false;
            }
        }
        if !promoted {
            return false;
        }

        for i in 0..n {
            if !cand[i] {
                continue;
            }
            self.insts[i].ty = f32_ty;
            match self.insts[i].op {
                Op::Phi(_) => {
                    let Op::Phi(old_edges) =
                        std::mem::replace(&mut self.insts[i].op, Op::Phi(Vec::new()))
                    else {
                        unreachable!();
                    };
                    let mut new_edges = Vec::with_capacity(old_edges.len());
                    for (v, b) in old_edges {
                        let mapped = if matches!(v, V::Inst(src) if cand[src as usize]) {
                            v
                        } else {
                            self.map_i32_to_f32_arm(f32_ty, v)
                        };
                        new_edges.push((mapped, b));
                    }
                    self.insts[i].op = Op::Phi(new_edges);
                }
                Op::Select(c, t, f) => {
                    let ft = if matches!(t, V::Inst(src) if cand[src as usize]) {
                        t
                    } else {
                        self.map_i32_to_f32_arm(f32_ty, t)
                    };
                    let ff = if matches!(f, V::Inst(src) if cand[src as usize]) {
                        f
                    } else {
                        self.map_i32_to_f32_arm(f32_ty, f)
                    };
                    self.insts[i].op = Op::Select(c, ft, ff);
                }
                _ => unreachable!(),
            }
        }
        true
    }

    fn float_bitcast_src(&self, f32_ty: Ty, v: V) -> Option<V> {
        let V::Inst(src) = v else { return None };
        if let Op::Cast(Cast::Bitcast, x) = self.insts[src as usize].op
            && self.type_of(x) == f32_ty
        {
            Some(x)
        } else {
            None
        }
    }

    /// What kind of instruction `i` is for merging.
    fn class(&self, effects: &[Effect], i: u32) -> Effect {
        match &self.insts[i as usize].op {
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => Effect::Pure,
            Op::Load(p) => {
                // A constant table reads the same whatever is stored.
                let base = match *p {
                    V::Inst(g) => match &self.insts[g as usize].op {
                        Op::Gep(_, base, _) => *base,
                        _ => *p,
                    },
                    _ => *p,
                };
                match base {
                    V::Global(g)
                        if self.globals[g as usize].init.is_some() && !self.globals[g as usize].writable =>
                    {
                        Effect::Pure
                    }
                    _ => Effect::Reads,
                }
            }
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => Effect::Writes,
            Op::Phi(_) => Effect::Lanes,
            Op::Call(f, _) => {
                if self.pure_reads.contains(&i) {
                    Effect::Pure
                } else {
                    effects[*f as usize]
                }
            }
        }
    }

    fn key(&self, i: u32, canonical: bool) -> Option<Key> {
        let inst = &self.insts[i as usize];
        Some(match &inst.op {
            Op::Bin(op, a, b) => {
                // Integer sums, products and bit operations whichever way
                // round; float ones as written (which NaN an operation of
                // two NaNs gives is the hardware's choice by operand).
                let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                    && self.int_bits(inst.ty).is_some();
                let (a, b) = if commutes && b < a {
                    (*b, *a)
                } else {
                    (*a, *b)
                };
                Key::Bin(*op as u8, inst.flags, a, b)
            }
            Op::Cast(op, v) => Key::Cast(*op as u8, inst.ty, *v),
            Op::Cmp(p, a, b) => {
                if canonical {
                    let (p, a, b) = canonical_cmp(*p, *a, *b);
                    Key::Cmp(p, a, b)
                } else {
                    Key::Cmp(*p, *a, *b)
                }
            }
            Op::Select(c, t, f) => Key::Select(*c, *t, *f),
            Op::Extract(a, n) => Key::Extract(*a, *n),
            // A size query stays where the lowering put it: AMD's D3D12
            // compiler (amdxc64 32.0.32029.2010, RDNA4) crashes making the
            // pipeline of some compute programs when one `getDimensions`
            // serves the uses of another below it (29 of the title's
            // `CS_RaytracingResolve` programs; RDNA2 makes them either way).
            Op::Call(f, _) if self.funcs[*f as usize].name == "dx.op.getDimensions" => return None,
            Op::Call(f, args) => {
                let mut args = args.clone();
                if canonical
                    && self.funcs[*f as usize].name == "dx.op.binary.i32"
                    && args.len() == 3
                    && let Some((32, code)) = self.int_k(args[0])
                    && matches!(code, 37..=40)
                    && args[2] < args[1]
                {
                    args.swap(1, 2);
                }
                Key::Call(*f, args)
            }
            Op::Gep(ty, p, idx) => Key::Gep(*ty, *p, idx.clone()),
            Op::Load(p) => Key::Load(*p),
            _ => return None,
        })
    }

    /// Whether instruction `i` can modify or synchronize global buffer memory
    /// (potentially aliasing a `RawBuffer` SRV): only buffer UAV stores,
    /// buffer atomics, and global UAV barriers (`dx.op.barrier` with bit 2).
    /// LDS / private `Op::Store`, `Op::AtomicRmw`, `storeOutput`,
    /// `textureStore`, and group/LDS-only barriers cannot modify a `RawBuffer` SRV.
    fn is_global_buffer_write(&self, effects: &[Effect], i: u32) -> bool {
        if self.class(effects, i) != Effect::Writes {
            return false;
        }
        match &self.insts[i as usize].op {
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => false,
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                let short = name.strip_prefix("dx.op.").unwrap_or(name);
                if short.starts_with("storeOutput")
                    || short.starts_with("storePatchConstant")
                    || short.starts_with("storeVertexOutput")
                    || short.starts_with("storePrimitiveOutput")
                    || short.starts_with("setMeshOutputCounts")
                    || short.starts_with("emitStream")
                    || short.starts_with("cutStream")
                    || short.starts_with("discard")
                    || short.starts_with("textureStore")
                {
                    return false;
                }
                if short == "barrier" {
                    // DXIL barrier mode bit 2 = UAV_FENCE_GLOBAL, bit 4 = UAV_FENCE_THREAD_GROUP;
                    // bit 1 = SYNC_THREAD_GROUP, bit 8 = TGSM_FENCE.
                    return args.get(1).and_then(|v| self.int_k(*v)).is_none_or(|(_, m)| m & 6 != 0);
                }
                true
            }
            _ => true,
        }
    }

    /// Global-buffer-only memory regions for read-only `RawBuffer` SRVs (`kind 11`,
    /// including `-Cbv` raw constant buffer twins). If the shader performs no
    /// global buffer writes at all, returns all zeros (full cross-block &
    /// cross-loop CSE!).
    fn srv_memory_regions(&self, tree: &Tree, effects: &[Effect]) -> Vec<usize> {
        let n = self.blocks.len();
        let any_global = tree
            .order
            .iter()
            .any(|&b| self.blocks[b].body.iter().any(|&i| self.is_global_buffer_write(effects, i)));
        if !any_global {
            return vec![0; n];
        }
        let mut entry: Vec<_> = (0..n).collect();
        let mut exit = vec![None; n];
        for &b in &tree.order {
            if let Some((&p, rest)) = tree.preds[b].split_first()
                && let Some(region) = exit[p]
                && rest.iter().all(|&p| exit[p] == Some(region))
            {
                entry[b] = region;
            }
            exit[b] = Some(
                self.blocks[b]
                    .body
                    .iter()
                    .rev()
                    .find(|&&i| self.is_global_buffer_write(effects, i))
                    .map_or(entry[b], |&i| n + i as usize),
            );
        }
        entry
    }

    fn raw_srv_key(&self, i: u32, region: usize) -> Option<Key> {
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return None;
        };
        let fname = self.funcs[*f as usize].name.as_str();
        let is_raw = fname.starts_with("dx.op.rawBufferLoad.");
        let is_typed = !is_raw && fname.starts_with("dx.op.bufferLoad.");
        if !is_raw && !is_typed {
            return None;
        }
        let V::Inst(handle) = *args.get(1)? else {
            return None;
        };
        let Op::Call(annotate, a) = &self.insts[handle as usize].op else {
            return None;
        };
        if self.funcs[*annotate as usize].name != "dx.op.annotateHandle" {
            return None;
        }
        let V::Const(props) = *a.get(2)? else {
            return None;
        };
        let Const::Aggregate(words) = &self.consts[props as usize].1 else {
            return None;
        };
        // Read-only SRVs with no UAV/coherent/ROV flags:
        // RawBuffer SRV (kind 11), StructuredBuffer SRV (kind 12), TypedBuffer SRV (kind 10).
        let kind = self.int_k(V::Const(*words.first()?));
        let ok = if is_raw {
            matches!(kind, Some((32, 11 | 12)))
        } else {
            kind == Some((32, 10))
        };
        ok.then(|| Key::BufferRead(region, *f, args.clone()))
    }

    /// [`FOLD`], [`REUSE`], [`FACTS`], [`LOADS`] and [`DOM_LOADS`]: one walk
    /// over the dominator tree. Returns whether anything changed.
    fn merge(&mut self, passes: u32) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let effects = self.effects();
        let tree = self.dominator_tree();
        let regions = (passes & DOM_LOADS != 0).then(|| self.srv_memory_regions(&tree, &effects));
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut changed = false;
        let ic = passes & INST_COMBINE != 0;
        // Joins of one value: until none is left (one gone can leave
        // another with one value).
        if passes & FOLD != 0 {
            let mut again = true;
            while again {
                again = false;
                for &b in &tree.order {
                    for &p in &self.blocks[b].phis {
                        if repl[p as usize].is_some() {
                            continue;
                        }
                        let Op::Phi(incoming) = &self.insts[p as usize].op else {
                            continue;
                        };
                        let mut one = None;
                        let mut same = true;
                        for &(v, _) in incoming {
                            let v = resolve(&repl, v);
                            if v == V::Inst(p) {
                                continue;
                            }
                            match one {
                                None => one = Some(v),
                                Some(o) if o == v => {}
                                Some(_) => same = false,
                            }
                        }
                        if let (true, Some(v)) = (same, one) {
                            repl[p as usize] = Some(v);
                            again = true;
                            changed = true;
                        }
                    }
                }
            }
        }
        // The values every path to the block being walked has computed
        // (those of the blocks above it in the tree, and its own so far).
        let mut known: HashMap<Key, V> = HashMap::new();
        // The reads of the block being walked since its last store.
        let mut read: HashMap<Key, V> = HashMap::new();
        let mut facts = Facts::default();
        let (yes, no) = (self.bool(true), self.bool(false));
        enum Step {
            Enter(usize),
            Leave(Vec<Key>, Learned),
        }
        let mut steps = vec![Step::Enter(0)];
        while let Some(step) = steps.pop() {
            let b = match step {
                Step::Enter(b) => b,
                Step::Leave(keys, learned) => {
                    for k in keys {
                        known.remove(&k);
                    }
                    for v in learned.bits {
                        facts.bits.remove(&v);
                    }
                    for k in learned.compares {
                        facts.compares.remove(&k);
                    }
                    for v in learned.values {
                        facts.values.remove(&v);
                    }
                    continue;
                }
            };
            let mut added = Vec::new();
            // Reached from one non-back-edge predecessor alone (including loop
            // headers whose other predecessors are back-edges dominated by `b`),
            // by one side of its branch: the condition is that side's, here and
            // in every block below.
            let mut learned = Learned::default();
            if passes & FACTS != 0 && b != 0 {
                let mut forward = None;
                let mut single_forward = true;
                for &p in &tree.preds[b] {
                    if ic && dominates(&tree.idom, b, p) {
                        continue;
                    }
                    if forward.is_some() {
                        single_forward = false;
                        break;
                    }
                    forward = Some(p);
                }
                if single_forward
                    && let Some(p) = forward
                    && let Some(Term::CondBr(c, t, f)) = self.blocks[p].term
                    && t != f
                {
                    self.learn(resolve(&repl, c), b == t, &mut facts, &mut learned, 8, ic);
                }
            }
            let known_val = |facts: &Facts, v: V| match facts.bits.get(&v) {
                Some(true) => yes,
                Some(false) => no,
                None => facts.values.get(&v).copied().unwrap_or(v),
            };
            // [`INST_COMBINE`] compares in canonical order (so `a < b` and
            // `b > a` are one); the established passes key comparisons as
            // written.
            let cmp_key = |p: u8, x: V, y: V| {
                if ic {
                    canonical_cmp(p, x, y)
                } else {
                    (p, x, y)
                }
            };
            let mut region = regions.as_ref().map_or(0, |r| r[b]);
            read.clear();
            // Two joins of the same values from the same blocks are one.
            if passes & REUSE != 0 && self.blocks[b].phis.len() > 1 {
                let mut joins: HashMap<Vec<(usize, V)>, V> = HashMap::new();
                for &p in &self.blocks[b].phis {
                    if repl[p as usize].is_some() {
                        continue;
                    }
                    let ty = self.insts[p as usize].ty;
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        continue;
                    };
                    let mut key: Vec<(usize, V)> = incoming
                        .iter()
                        .map(|&(v, from)| (from, resolve(&repl, v)))
                        .collect();
                    key.sort();
                    // The type too: an undefined value of one type is not
                    // that of another.
                    key.push((ty.0 as usize, V::Global(u32::MAX)));
                    match joins.get(&key) {
                        Some(&first) => {
                            repl[p as usize] = Some(first);
                            changed = true;
                        }
                        None => {
                            joins.insert(key, V::Inst(p));
                        }
                    }
                }
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut kept = Vec::with_capacity(body.len());
            for i in body {
                if ic {
                    // The combining pass substitutes values before it looks a
                    // comparison up, so an operand it knows is a constant is
                    // tested as that constant.
                    map_operands(&mut self.insts[i as usize].op, |v| resolve(&repl, v));
                    if let Op::Cmp(p, x, y) = self.insts[i as usize].op
                        && let Some(&holds) = facts.compares.get(&cmp_key(p, x, y))
                    {
                        repl[i as usize] = Some(if holds { yes } else { no });
                        changed = true;
                        continue;
                    }
                    map_operands(&mut self.insts[i as usize].op, |v| {
                        let val = known_val(&facts, v);
                        changed |= val != v;
                        val
                    });
                } else {
                    map_operands(&mut self.insts[i as usize].op, |v| {
                        let v = resolve(&repl, v);
                        let bit = known_val(&facts, v);
                        changed |= bit != v;
                        bit
                    });
                }
                if let Op::Cmp(p, x, y) = self.insts[i as usize].op
                    && let Some(&holds) = facts.compares.get(&cmp_key(p, x, y))
                {
                    repl[i as usize] = Some(if holds { yes } else { no });
                    changed = true;
                    continue;
                }
                if passes & (FOLD | INST_COMBINE) != 0
                    && let Some(v) = self.simplify(i, passes, &mut changed)
                {
                    repl[i as usize] = Some(v);
                    changed = true;
                    continue;
                }
                let class = self.class(&effects, i);
                let across = if passes & REUSE != 0 && class == Effect::Pure {
                    self.key(i, ic)
                } else if regions.is_some() && class == Effect::Reads {
                    self.raw_srv_key(i, region)
                } else {
                    None
                };
                if let Some(key) = across {
                    if let Some(&first) = known.get(&key) {
                        repl[i as usize] = Some(first);
                        changed = true;
                        continue;
                    }
                    known.insert(key.clone(), V::Inst(i));
                    added.push(key);
                }
                // Reads of memory, and wave operations (the same lanes run
                // the whole block): the block's own earlier one.
                if passes & LOADS != 0
                    && matches!(class, Effect::Reads | Effect::Lanes)
                    && let Some(key) = self.key(i, ic)
                {
                    if let Some(&first) = read.get(&key) {
                        repl[i as usize] = Some(first);
                        changed = true;
                        continue;
                    }
                    read.insert(key, V::Inst(i));
                }
                if class == Effect::Writes {
                    if self.is_global_buffer_write(&effects, i) {
                        region = self.blocks.len() + i as usize;
                    }
                    read.clear();
                }
                kept.push(i);
            }
            self.blocks[b].body = kept;
            if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                let c2 = known_val(&facts, resolve(&repl, c));
                if ic {
                    changed |= c2 != c;
                }
                self.blocks[b].term = Some(Term::CondBr(c2, t, f));
            }
            steps.push(Step::Leave(added, learned));
            for &c in tree.children[b].iter().rev() {
                steps.push(Step::Enter(c));
            }
        }
        if !changed {
            return false;
        }
        // Everything that read a replaced value reads its replacement
        // (joins read values from blocks walked after them).
        for blk in &mut self.blocks {
            blk.phis.retain(|&p| repl[p as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    /// [`FOLD`]: a branch on a constant goes one way. The side not taken
    /// loses the branching block's values at its joins, and so do the joins
    /// of blocks that nothing reaches any more. Returns whether a branch
    /// changed.
    fn prune(&mut self) -> bool {
        let mut changed = false;
        for b in 0..self.blocks.len() {
            let Some(Term::CondBr(c, t, f)) = self.blocks[b].term else {
                continue;
            };
            // Both sides one block: two edges into it, left as they are.
            if t == f {
                continue;
            }
            let Some((_, k)) = self.int_k(c) else {
                continue;
            };
            let (taken, not) = if k != 0 { (t, f) } else { (f, t) };
            self.blocks[b].term = Some(Term::Br(taken));
            changed = true;
            for n in 0..self.blocks[not].phis.len() {
                let p = self.blocks[not].phis[n];
                if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                    incoming.retain(|&(_, from)| from != b);
                }
            }
        }
        if !changed {
            return false;
        }
        let reached = self.reached();
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for (_, blk) in blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &p in &blk.phis {
                if let Op::Phi(incoming) = &mut insts[p as usize].op {
                    incoming.retain(|&(_, from)| reached[from]);
                }
            }
        }
        true
    }

    /// [`FOLD`]: contracts empty unconditional forward trampoline blocks,
    /// folds degenerate `CondBr(c, s, s)`, and merges linear single-predecessor
    /// chains (`P -> B`) while preserving loop headers and critical-edge phi
    /// trampolines.
    fn simplify_cfg(&mut self) -> bool {
        if self.blocks.len() <= 1 {
            return false;
        }
        let mut any_changed = false;
        for _ in 0..8 {
            let n = self.blocks.len();
            let tree = self.dominator_tree();
            let mut rpo = vec![usize::MAX; n];
            for (idx, &b) in tree.order.iter().enumerate() {
                rpo[b] = idx;
            }
            let mut is_loop_header = vec![false; n];
            for &b in &tree.order {
                for &p in &tree.preds[b] {
                    if rpo[p] != usize::MAX && rpo[p] >= rpo[b] {
                        is_loop_header[b] = true;
                        break;
                    }
                }
            }

            let mut round_changed = false;

            // Pass A: fold identical CondBr(c, s, s) -> Br(s) when phi values match.
            for &b in &tree.order {
                let Some(Term::CondBr(_, t, f)) = self.blocks[b].term else {
                    continue;
                };
                if t != f {
                    continue;
                }
                let s = t;
                let phis_ok = self.blocks[s].phis.iter().all(|&p| {
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        return true;
                    };
                    let mut first: Option<V> = None;
                    for &(v, from) in incoming {
                        if from == b {
                            match first {
                                None => first = Some(v),
                                Some(prev) if prev != v => return false,
                                _ => {}
                            }
                        }
                    }
                    true
                });
                if !phis_ok {
                    continue;
                }
                self.blocks[b].term = Some(Term::Br(s));
                for &p in &self.blocks[s].phis {
                    if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                        let mut kept_one = false;
                        incoming.retain(|&(_, from)| {
                            if from != b {
                                true
                            } else if !kept_one {
                                kept_one = true;
                                true
                            } else {
                                false
                            }
                        });
                    }
                }
                round_changed = true;
            }

            // Pass B: bypass empty unconditional non-header trampolines `P -> B -> S`.
            for &b in &tree.order {
                if b == 0 || is_loop_header[b] {
                    continue;
                }
                let Some(Term::Br(s)) = self.blocks[b].term else {
                    continue;
                };
                if s == b || !self.blocks[b].phis.is_empty() || !self.blocks[b].body.is_empty() {
                    continue;
                }
                let preds = tree.preds[b].clone();
                let s_has_phis = !self.blocks[s].phis.is_empty();
                for p in preds {
                    if p == b || rpo[p] == usize::MAX {
                        continue;
                    }
                    let Some(p_term) = self.blocks[p].term else {
                        continue;
                    };
                    if matches!(p_term, Term::CondBr(_, t, f) if t == b && f == b) {
                        continue;
                    }
                    let already_pred = successors(Some(p_term)).contains(&s);
                    // Do not undo critical-edge splitting into multi-predecessor joins or
                    // loop headers when `p` stays a `CondBr` (collapsing `CondBr -> Br(s)`
                    // when `already_pred` is true is still safe).
                    if matches!(p_term, Term::CondBr(_, t, f) if t != s && f != s)
                        && (tree.preds[s].len() >= 2 || is_loop_header[s])
                    {
                        continue;
                    }
                    if s_has_phis && already_pred {
                        let compatible = self.blocks[s].phis.iter().all(|&phi| {
                            let Op::Phi(incoming) = &self.insts[phi as usize].op else {
                                return true;
                            };
                            let vb = incoming.iter().find(|&&(_, from)| from == b).map(|&(v, _)| v);
                            let vp = incoming.iter().find(|&&(_, from)| from == p).map(|&(v, _)| v);
                            vb.is_some() && vb == vp
                        });
                        if !compatible {
                            continue;
                        }
                    }
                    let new_term = match p_term {
                        Term::Br(x) if x == b => Term::Br(s),
                        Term::CondBr(c, t, f) if t == b => {
                            if f == s {
                                Term::Br(s)
                            } else {
                                Term::CondBr(c, s, f)
                            }
                        }
                        Term::CondBr(c, t, f) if f == b => {
                            if t == s {
                                Term::Br(s)
                            } else {
                                Term::CondBr(c, t, s)
                            }
                        }
                        _ => continue,
                    };
                    self.blocks[p].term = Some(new_term);
                    if s_has_phis && !already_pred {
                        for &phi in &self.blocks[s].phis {
                            if let Op::Phi(incoming) = &mut self.insts[phi as usize].op
                                && let Some(&(v, _)) = incoming.iter().find(|&&(_, from)| from == b)
                            {
                                incoming.push((v, p));
                            }
                        }
                    }
                    round_changed = true;
                }
            }

            if round_changed {
                let reached = self.reached();
                let (blocks, insts) = (&mut self.blocks, &mut self.insts);
                for (b, blk) in blocks.iter_mut().enumerate() {
                    if reached[b] {
                        for &p in &blk.phis {
                            if let Op::Phi(incoming) = &mut insts[p as usize].op {
                                incoming.retain(|&(_, from)| reached[from]);
                            }
                        }
                    } else {
                        blk.body.clear();
                        blk.phis.clear();
                        blk.term = None;
                    }
                }
                any_changed = true;
                continue;
            }

            // Pass C: merge linear single-predecessor chain `P -> B` (`P.term == Br(B)`).
            let mut touched = vec![false; n];
            for &b in &tree.order {
                if b == 0 || is_loop_header[b] || touched[b] || !self.blocks[b].phis.is_empty() {
                    continue;
                }
                if tree.preds[b].len() != 1 {
                    continue;
                }
                let p = tree.preds[b][0];
                if p == b
                    || touched[p]
                    || !matches!(self.blocks[p].term, Some(Term::Br(t)) if t == b)
                {
                    continue;
                }
                let Some(b_term) = self.blocks[b].term else {
                    continue;
                };
                let mut b_body = std::mem::take(&mut self.blocks[b].body);
                self.blocks[p].body.append(&mut b_body);
                self.blocks[p].term = Some(b_term);
                self.blocks[b].term = None;
                let succs = successors(Some(b_term));
                for (idx, &s) in succs.iter().enumerate() {
                    if succs[..idx].contains(&s) {
                        continue;
                    }
                    for &phi in &self.blocks[s].phis {
                        if let Op::Phi(incoming) = &mut self.insts[phi as usize].op {
                            for (_, from) in incoming.iter_mut() {
                                if *from == b {
                                    *from = p;
                                }
                            }
                        }
                    }
                }
                touched[p] = true;
                touched[b] = true;
                round_changed = true;
            }
            if !round_changed {
                break;
            }
            any_changed = true;
        }
        any_changed
    }

    /// Whether instruction `i` must stay whatever reads it.
    fn has_effect(&self, effects: &[Effect], i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
            Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
            _ => false,
        }
    }

    /// [`DEAD`]: lightweight intra-loop instruction DCE. Keeps instructions
    /// with an effect, branch conditions, and what they read transitively;
    /// removes the rest from their blocks and empties unreachable blocks.
    /// Returns whether any instruction was removed.
    fn dce_insts(&mut self) -> bool {
        let effects = self.effects();
        let reached = self.reached();
        let mut live = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |live: &mut [bool], work: &mut Vec<u32>, v: V| {
            if let V::Inst(i) = v
                && !live[i as usize]
            {
                live[i as usize] = true;
                work.push(i);
            }
        };
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if self.has_effect(&effects, i) {
                    mark(&mut live, &mut work, V::Inst(i));
                }
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                mark(&mut live, &mut work, c);
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(&mut live, &mut work, v)
            });
        }
        let mut removed = false;
        for (b, blk) in self.blocks.iter_mut().enumerate() {
            if reached[b] {
                let before = blk.body.len() + blk.phis.len();
                blk.body.retain(|&i| live[i as usize]);
                blk.phis.retain(|&i| live[i as usize]);
                if blk.body.len() + blk.phis.len() != before {
                    removed = true;
                }
            } else if !blk.body.is_empty() || !blk.phis.is_empty() {
                blk.body.clear();
                blk.phis.clear();
                removed = true;
            }
        }
        removed
    }

    /// [`DEAD`]: drops dead instructions plus unused function declarations and
    /// constant tables.
    fn drop_dead(&mut self) {
        self.dce_insts();
        self.drop_unused_functions();
        self.drop_unused_tables();
    }

    /// See [`Usage`]: over the blocks reached from the entry.
    pub fn usage(&self) -> Usage {
        let mut u = Usage::default();
        let reached = self.reached();
        let wide = |ty: Ty| self.types[ty.0 as usize] == TypeDef::Int(64);
        let low16 = |ty: Ty| matches!(self.types[ty.0 as usize], TypeDef::Half | TypeDef::Int(16));
        // The first field of a handle's annotation: its kind, with the UAV
        // bit; the second: the component type and count.
        let annotation = |h: V| -> Option<(i64, i64)> {
            let V::Inst(a) = h else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            if self.funcs[*f as usize].name != "dx.op.annotateHandle" {
                return None;
            }
            let V::Const(props) = *args.get(2)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
                return None;
            };
            match (
                &self.consts[fields[0] as usize].1,
                &self.consts[fields[1] as usize].1,
            ) {
                (Const::Int(kind), Const::Int(components)) => Some((*kind, *components)),
                _ => None,
            }
        };
        for (_, blk) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &i in blk.phis.iter().chain(&blk.body) {
                let inst = &self.insts[i as usize];
                u.int64 |= wide(inst.ty);
                u.low_precision |= low16(inst.ty);
                for_each_operand(&inst.op, |v| {
                    let t = self.type_of(v);
                    u.int64 |= wide(t);
                    u.low_precision |= low16(t);
                });
                let Op::Call(f, args) = &inst.op else {
                    continue;
                };
                let name = self.funcs[*f as usize].name.as_str();
                let name = name.strip_prefix("dx.op.").unwrap_or(name);
                if name.starts_with("wave") || name.starts_with("quad") {
                    u.wave_ops = true;
                } else if name == "createHandleFromHeap" {
                    match args.get(2).and_then(|&s| self.int_k(s)) {
                        Some((_, 0)) => u.heap_views = true,
                        _ => u.heap_samplers = true,
                    }
                } else if name == "annotateHandle" {
                    u.rovs |= annotation(V::Inst(i)).is_some_and(|(kind, _)| kind & 0x2000 != 0);
                } else if name.starts_with("atomic") && name.ends_with(".i64") {
                    u.atomic64 = true;
                } else if name.starts_with("textureLoad") || name.starts_with("bufferLoad") {
                    u.typed_uav_loads |= args.get(1).and_then(|&h| annotation(h)).is_none_or(
                        |(kind, components)| kind & 0x1000 != 0 && components >> 8 & 0xff > 1,
                    );
                }
            }
        }
        u
    }

    /// A constant table no remaining load reads leaves the module (the
    /// validator refuses an internal declaration nothing uses). Shared
    /// memory stays declared whether it is read or not.
    fn drop_unused_tables(&mut self) {
        let mut used: Vec<bool> = self.globals.iter().map(|g| g.init.is_none()).collect();
        if used.iter().all(|&u| u) {
            return;
        }
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Global(g) = v {
                        used[g as usize] = true;
                    }
                });
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Global(g)) = md {
                used[*g as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.globals.retain(|_| {
            old += 1;
            used[old - 1]
        });
        let renumber = |v: V| match v {
            V::Global(g) if used[g as usize] => V::Global(new[g as usize]),
            v => v,
        };
        for inst in &mut self.insts {
            map_operands(&mut inst.op, renumber);
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, v) = md {
                *v = renumber(*v);
            }
        }
    }

    /// Declarations no remaining call names leave the module (the validator
    /// refuses an external function nothing uses); the others keep their
    /// order, so `main` stays function 0.
    fn drop_unused_functions(&mut self) {
        let mut used: Vec<bool> = self.funcs.iter().map(|f| f.body).collect();
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                if let Op::Call(f, _) = self.insts[i as usize].op {
                    used[f as usize] = true;
                }
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                used[*f as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.funcs.retain(|_| {
            old += 1;
            used[old - 1]
        });
        self.func_ids = self
            .funcs
            .iter()
            .enumerate()
            .map(|(i, f)| (f.name.clone(), i as u32))
            .collect();
        // Instructions that left their block keep a stale number: nothing
        // reads them again.
        for inst in &mut self.insts {
            if let Op::Call(f, _) = &mut inst.op
                && used[*f as usize]
            {
                *f = new[*f as usize];
            }
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                *f = new[*f as usize];
            }
        }
    }
}

thread_local! {
    /// Legacy products whose tests the clean-up dropped, on this thread (tests).
    pub static LEGACY_DROPPED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Whether `dx.op` `code` reads memory or constants (its result's fields are
/// data, [`Module::finite_data`]).
fn reads_data(code: u64) -> bool {
    matches!(code, 59 | 60..=66 | 68 | 73 | 74 | 116 | 139)
}

#[cfg(test)]
#[path = "opt_tests.rs"]
mod tests;
