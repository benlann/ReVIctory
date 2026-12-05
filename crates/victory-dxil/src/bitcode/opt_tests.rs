use super::*;

/// `main` with one block and a function of each kind of effect.
struct Kit {
    m: Module,
    b: usize,
    pure: V,
    reads: V,
    writes: V,
}

fn kit() -> Kit {
    let mut m = Module::default();
    let i32t = m.int(32);
    let void = m.void();
    let fty = m.func_ty(i32t, vec![i32t, i32t]);
    m.ptr(fty);
    let pure = m.function("dx.op.binary.i32", fty, Some(Attr::ReadNone), false);
    let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
    let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
    let main_ty = m.func_ty(void, vec![]);
    m.ptr(main_ty);
    m.function("main", main_ty, None, true);
    let b = m.new_block();
    Kit {
        m,
        b,
        pure,
        reads,
        writes,
    }
}

fn body(m: &Module, b: usize) -> usize {
    m.blocks[b].body.len()
}

#[test]
fn unread_results_without_effect_are_dropped() {
    let Kit {
        mut m,
        b,
        pure,
        reads,
        writes,
    } = kit();
    let (one, two) = (m.i32(1), m.i32(2));
    let used = m.call(b, reads, vec![one, two]);
    let dead = m.call(b, reads, vec![two, one]);
    let chain = m.bin(b, Bin::Add, dead, one);
    let _unread = m.call(b, pure, vec![chain, two]);
    // A store's result is unread and stays, with what it reads.
    let kept = m.bin(b, Bin::Add, used, two);
    m.call(b, writes, vec![kept, one]);
    m.terminate(b, Term::Ret);
    m.optimise(DEAD);
    assert_eq!(body(&m, b), 3, "the load, the add and the store");
    m.write();
}

#[test]
fn branch_conditions_and_phi_cycles() {
    let Kit {
        mut m,
        b,
        reads,
        writes,
        ..
    } = kit();
    let i32t = m.int(32);
    let (zero, one) = (m.i32(0), m.i32(1));
    let (head, exit) = (m.new_block(), m.new_block());
    m.terminate(b, Term::Br(head));
    // A counter that decides the branch, and a register that only
    // feeds itself round the loop.
    let count = m.phi(head, i32t);
    let idle = m.phi(head, i32t);
    let next = m.bin(head, Bin::Add, count, one);
    let idle_next = m.call(head, reads, vec![idle, one]);
    let more = m.cmp(head, pred::IULT, next, one);
    m.terminate(head, Term::CondBr(more, head, exit));
    m.set_phi(count, vec![(zero, b), (next, head)]);
    m.set_phi(idle, vec![(zero, b), (idle_next, head)]);
    m.call(exit, writes, vec![zero, one]);
    m.terminate(exit, Term::Ret);
    m.optimise(DEAD);
    assert_eq!(m.blocks[head].phis.len(), 1, "the counter");
    assert_eq!(body(&m, head), 2, "the step and the test");
    assert_eq!(body(&m, exit), 1);
    m.write();
}

#[test]
fn wave_operations_have_no_effect_of_their_own() {
    let mut k = kit();
    let i32t = k.m.int(32);
    let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
    let first = k.m.function(
        "dx.op.waveReadLaneFirst.i32",
        fty,
        Some(Attr::NoUnwind),
        false,
    );
    let barrier =
        k.m.function("dx.op.barrier", fty, Some(Attr::NoDuplicate), false);
    let one = k.m.i32(1);
    k.m.call(k.b, first, vec![one, one]);
    k.m.call(k.b, barrier, vec![one, one]);
    k.m.terminate(k.b, Term::Ret);
    k.m.optimise(DEAD);
    assert_eq!(body(&k.m, k.b), 1, "the barrier");
    // The declarations nothing calls any more are gone, and the call
    // that stayed names its function by the new number.
    let names: Vec<&str> = k.m.funcs.iter().map(|f| f.name.as_str()).collect();
    assert_eq!(names, ["main", "dx.op.barrier"]);
    let Op::Call(f, _) = k.m.insts[k.m.blocks[k.b].body[0] as usize].op else {
        panic!("a call");
    };
    assert_eq!(k.m.funcs[f as usize].name, "dx.op.barrier");
    k.m.write();
}

/// The operands of each store left in block `b`.
fn stores(m: &Module, b: usize) -> Vec<Vec<V>> {
    m.blocks[b]
        .body
        .iter()
        .filter_map(|&i| match &m.insts[i as usize].op {
            Op::Call(g, args) if m.funcs[*g as usize].name.contains("Store") => {
                Some(args.clone())
            }
            _ => None,
        })
        .collect()
}

#[test]
fn constants_and_identities_fold() {
    let Kit {
        mut m,
        b,
        reads,
        writes,
        ..
    } = kit();
    let (i32t, f32t) = (m.int(32), m.float());
    let (zero, one, all) = (m.i32(0), m.i32(1), m.i32(u32::MAX));
    let x = m.call(b, reads, vec![one, one]);
    // x + 0, -1 & x, x >> 0, x * 1, x | x: all x.
    let a = m.bin(b, Bin::Add, x, zero);
    let a = m.bin(b, Bin::And, all, a);
    let a = m.bin(b, Bin::LShr, a, zero);
    let a = m.bin(b, Bin::Mul, a, one);
    let a = m.bin(b, Bin::Or, a, a);
    // There and back.
    let f = m.cast(b, Cast::Bitcast, a, f32t);
    let a = m.cast(b, Cast::Bitcast, f, i32t);
    // Constants: (262168 >> 16) & 127 = 4, 7 & 31 = 7, -8 >>s 1 = -4.
    let k = m.i32(262168);
    let sixteen = m.i32(16);
    let k = m.bin(b, Bin::LShr, k, sixteen);
    let k127 = m.i32(127);
    let k = m.bin(b, Bin::And, k, k127);
    let minus8 = m.i32(-8i32 as u32);
    let s = m.bin(b, Bin::AShr, minus8, one);
    // A shift by the width is left alone.
    let k32 = m.i32(32);
    let wide = m.bin(b, Bin::Shl, one, k32);
    // A select between a value and itself, and on a constant.
    let c = m.cmp(b, pred::IULT, zero, one);
    let sel = m.select(b, c, a, wide);
    let same = m.select(b, c, sel, sel);
    m.call(b, writes, vec![same, k]);
    m.call(b, writes, vec![s, wide]);
    m.terminate(b, Term::Ret);
    m.optimise(FOLD | DEAD);
    assert_eq!(body(&m, b), 4, "the read, the wide shift and two stores");
    let four = m.i32(4);
    let minus4 = m.i32(-4i32 as u32);
    let stores = stores(&m, b);
    assert_eq!(stores, [vec![x, four], vec![minus4, wide]]);
    m.write();
}

#[test]
fn float_arithmetic_is_not_folded() {
    let Kit {
        mut m, b, writes, ..
    } = kit();
    let f32t = m.float();
    let fty = m.func_ty(f32t, vec![f32t, f32t]);
    let input = m.function("dx.op.loadInput.f32", fty, Some(Attr::ReadNone), false);
    let (zero, one, two) = (m.f32(0), m.f32(1.0f32.to_bits()), m.f32(2.0f32.to_bits()));
    let x = m.call(b, input, vec![zero, zero]);
    let y = m.call(b, input, vec![one, one]);
    let a = m.bin(b, Bin::Add, x, zero);
    let p = m.bin(b, Bin::Mul, a, one);
    // The same sum the other way round is another instruction.
    let xy = m.bin(b, Bin::Add, x, y);
    let yx = m.bin(b, Bin::Add, y, x);
    // Constants compare here: 1 < 2, and nothing equals a NaN.
    let nan = m.f32(f32::NAN.to_bits());
    let lt = m.cmp(b, pred::OLT, one, two);
    let eq = m.cmp(b, pred::OEQ, nan, nan);
    let une = m.cmp(b, pred::UNE, nan, one);
    let sel = m.select(b, lt, xy, yx);
    let sel = m.select(b, eq, p, sel);
    let sel = m.select(b, une, sel, p);
    m.call(b, writes, vec![sel, p]);
    m.terminate(b, Term::Ret);
    m.optimise(ALL);
    // Two inputs, x + 0.0, * 1.0, x + y and the store: y + x and the
    // selects are gone.
    assert_eq!(body(&m, b), 6);
    assert_eq!(stores(&m, b), [[xy, p]]);
    m.write();
}

/// entry: `c = x < y`, branch to `then` or `other`, which join.
struct Diamond {
    k: Kit,
    x: V,
    y: V,
    c: V,
    then: usize,
    other: usize,
    join: usize,
}

fn diamond() -> Diamond {
    let mut k = kit();
    let (one, two) = (k.m.i32(1), k.m.i32(2));
    let x = k.m.call(k.b, k.reads, vec![one, one]);
    let y = k.m.call(k.b, k.reads, vec![two, two]);
    let c = k.m.cmp(k.b, pred::IULT, x, y);
    let (then, other, join) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
    k.m.terminate(k.b, Term::CondBr(c, then, other));
    k.m.terminate(then, Term::Br(join));
    k.m.terminate(other, Term::Br(join));
    k.m.terminate(join, Term::Ret);
    Diamond {
        k,
        x,
        y,
        c,
        then,
        other,
        join,
    }
}

#[test]
fn a_value_is_reused_below_its_block_and_not_beside_it() {
    let Diamond {
        k:
            Kit {
                mut m,
                b,
                pure,
                writes,
                ..
            },
        x,
        y,
        then,
        other,
        join,
        ..
    } = diamond();
    // The entry's value again in a branch; a branch's value again in
    // the other branch and in the join (neither is on every path).
    let top = m.call(b, pure, vec![x, y]);
    m.call(b, writes, vec![top, top]);
    let again = m.call(then, pure, vec![x, y]);
    let side = m.bin(then, Bin::Add, y, x);
    m.call(then, writes, vec![again, side]);
    let beside = m.bin(other, Bin::Add, x, y);
    m.call(other, writes, vec![beside, beside]);
    let after = m.bin(join, Bin::Add, x, y);
    m.call(join, writes, vec![after, after]);
    m.optimise(REUSE);
    assert_eq!(stores(&m, then), [[top, side]]);
    assert_eq!(body(&m, then), 2);
    assert_eq!(body(&m, other), 2);
    assert_eq!(body(&m, join), 2);
    m.write();
}

#[test]
fn a_size_query_is_not_reused() {
    let Diamond {
        k: Kit { mut m, b, writes, .. },
        x,
        y,
        then,
        ..
    } = diamond();
    let i32t = m.int(32);
    let fty = m.func_ty(i32t, vec![i32t, i32t]);
    m.ptr(fty);
    let dims = m.function("dx.op.getDimensions", fty, Some(Attr::ReadOnly), false);
    let top = m.call(b, dims, vec![x, y]);
    m.call(b, writes, vec![top, top]);
    let again = m.call(then, dims, vec![x, y]);
    m.call(then, writes, vec![again, again]);
    m.optimise(REUSE);
    assert_eq!(stores(&m, then), [[again, again]]);
    assert_eq!(body(&m, then), 2);
    m.write();
}

#[test]
fn a_branch_taken_says_what_its_condition_is() {
    let Diamond {
        k:
            Kit {
                mut m,
                b,
                reads,
                writes,
                ..
            },
        x,
        y,
        c,
        then,
        other,
        join,
    } = diamond();
    let three = m.i32(3);
    let d = m.call(b, reads, vec![three, three]);
    let d = m.cmp(b, pred::NE, d, three);
    let both = m.bin(b, Bin::And, c, d);
    // Behind the branch: the condition again (a guard), its opposite
    // comparison, and a guarded write.
    let guard = m.bin(then, Bin::And, c, d);
    let old = m.select(then, guard, x, y);
    let not = m.cmp(then, pred::IUGE, x, y);
    let new = m.select(then, not, y, old);
    m.call(then, writes, vec![new, new]);
    let kept = m.select(other, c, x, y);
    m.call(other, writes, vec![kept, kept]);
    // After the join nothing is known.
    let open = m.select(join, c, x, y);
    m.call(join, writes, vec![open, open]);
    m.optimise(FOLD | FACTS);
    // then: select(d, x, y) and the store; other: y is stored.
    assert_eq!(body(&m, then), 2);
    let V::Inst(sel) = stores(&m, then)[0][0] else {
        panic!()
    };
    assert!(matches!(m.insts[sel as usize].op, Op::Select(g, a, z) if (g, a, z) == (d, x, y)));
    assert_eq!(stores(&m, other), [[y, y]]);
    assert_eq!(body(&m, join), 2);
    let _ = both;
    m.write();

    // Both terms of an `and` that held hold behind it.
    let Diamond {
        k:
            Kit {
                mut m,
                b,
                reads,
                writes,
                ..
            },
        x,
        y,
        c,
        ..
    } = diamond();
    let three = m.i32(3);
    let d = m.call(b, reads, vec![three, three]);
    let d = m.cmp(b, pred::NE, d, three);
    let both = m.bin(b, Bin::And, c, d);
    let (inner, out) = (m.new_block(), m.new_block());
    m.terminate(b, Term::CondBr(both, inner, out));
    let a = m.select(inner, c, x, y);
    let z = m.select(inner, d, a, y);
    m.call(inner, writes, vec![z, z]);
    m.terminate(inner, Term::Br(out));
    // Where the `and` did not hold either term may.
    let w = m.select(out, d, x, y);
    m.call(out, writes, vec![w, w]);
    m.terminate(out, Term::Ret);
    m.optimise(FOLD | FACTS);
    assert_eq!(stores(&m, inner), [[x, x]]);
    assert_eq!(body(&m, out), 2);
    m.write();
}

#[test]
fn a_branch_on_a_constant_goes_one_way() {
    let Diamond {
        k: Kit {
            mut m, b, writes, ..
        },
        x,
        y,
        c,
        then,
        other,
        join,
    } = diamond();
    let i32t = m.int(32);
    // Behind the branch the same test again: its other side is never
    // run, and the join behind it has one value.
    let (deep, never, meet) = (m.new_block(), m.new_block(), m.new_block());
    m.terminate(then, Term::CondBr(c, deep, never));
    m.terminate(deep, Term::Br(meet));
    m.call(never, writes, vec![y, y]);
    m.terminate(never, Term::Br(meet));
    let p = m.phi(meet, i32t);
    m.set_phi(p, vec![(x, deep), (y, never)]);
    m.call(meet, writes, vec![p, p]);
    m.terminate(meet, Term::Br(join));
    let q = m.phi(join, i32t);
    m.set_phi(q, vec![(p, meet), (y, other)]);
    m.call(join, writes, vec![q, q]);
    m.optimise(ALL);
    // `simplify_cfg` bypasses empty `then` and `deep` trampolines into
    // single-predecessor `meet` so `entry` branches straight to `meet`, while
    // `other` (critical edge into 2-pred `join`) is preserved.
    assert!(matches!(m.blocks[b].term, Some(Term::CondBr(_, t, f)) if t == meet && f == other));
    assert_eq!(stores(&m, meet), [[x, x]]);
    assert!(m.blocks[meet].phis.is_empty());
    assert_eq!(body(&m, never), 0, "emptied: nothing reaches it");
    let Op::Phi(incoming) = &m.insts[m.blocks[join].phis[0] as usize].op else {
        panic!()
    };
    assert_eq!(incoming, &vec![(x, meet), (y, other)]);
    m.write();
}

#[test]
fn a_read_is_reused_within_its_block_until_a_store() {
    let Diamond {
        k:
            Kit {
                mut m,
                b,
                reads,
                writes,
                ..
            },
        x,
        y,
        then,
        ..
    } = diamond();
    let i32t = m.int(32);
    // The entry reads (1, 1) for x: again in the entry it is x; in the
    // next block it is read again.
    let one = m.i32(1);
    let again = m.call(b, reads, vec![one, one]);
    m.call(b, writes, vec![again, y]);
    let after = m.call(b, reads, vec![one, one]);
    let twice = m.call(b, reads, vec![one, one]);
    let sum = m.bin(b, Bin::Add, after, twice);
    m.call(b, writes, vec![sum, sum]);
    let below = m.call(then, reads, vec![one, one]);
    m.call(then, writes, vec![below, below]);
    // A constant buffer cannot change: one load for the function.
    let cfty = m.func_ty(i32t, vec![i32t, i32t]);
    let cb = m.function(
        "dx.op.cbufferLoadLegacy.i32",
        cfty,
        Some(Attr::ReadOnly),
        false,
    );
    let top = m.call(b, cb, vec![one, one]);
    m.call(b, writes, vec![top, top]);
    let under = m.call(then, cb, vec![one, one]);
    m.call(then, writes, vec![under, under]);
    m.optimise(REUSE | LOADS);
    let stores = stores(&m, b);
    assert_eq!(stores[0], [x, y], "the second read is the first");
    let V::Inst(sum) = stores[1][0] else { panic!() };
    assert!(
        matches!(m.insts[sum as usize].op, Op::Bin(Bin::Add, a, z) if a == after && z == after),
        "read again after the store, once"
    );
    assert_eq!(stores[2], [top, top]);
    assert_eq!(
        super::tests::stores(&m, then),
        [vec![below, below], vec![top, top]]
    );
    m.write();
}

#[test]
fn raw_srv_reuse_requires_dominance_and_an_unbroken_memory_region() {
    for (uav, write, back_edge, different_offset, same) in [
        (false, false, false, false, true),
        (false, true, false, false, false),
        (false, false, true, false, false),
        (true, false, false, false, false),
        (false, false, false, true, false),
    ] {
        let Diamond {
            k: Kit { mut m, b, writes, .. },
            then,
            other,
            join,
            x,
            y,
            c,
        } = diamond();
        let i32t = m.int(32);
        let props = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let ty = m.func_ty(i32t, vec![i32t, i32t, props]);
        let annotate = m.function("dx.op.annotateHandle", ty, Some(Attr::ReadNone), false);
        let ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let load = m.function("dx.op.rawBufferLoad.i32", ty, Some(Attr::ReadOnly), false);
        let (op, zero) = (m.i32(216), m.i32(0));
        let kind = m.i32(if uav { 0x100b } else { 11 });
        let desc = m.aggregate(props, &[kind, zero]);
        let h = m.call(b, annotate, vec![op, x, desc]);
        let op = m.i32(139);
        let first = m.call(b, load, vec![op, h, x]);
        if write {
            m.call(other, writes, vec![x, y]);
        }
        if back_edge {
            let tail = m.new_block();
            m.terminate(join, Term::CondBr(c, then, tail));
            m.terminate(tail, Term::Ret);
            // The next iteration observes this store before reaching join.
            m.call(then, writes, vec![y, x]);
        }
        let second = m.call(join, load, vec![op, h, if different_offset { y } else { x }]);
        m.call(join, writes, vec![first, second]);
        m.optimise(DOM_LOADS);
        assert_eq!(stores(&m, join), [vec![first, if same { first } else { second }]]);
    }
}

#[test]
fn a_join_of_one_value_and_two_equal_joins() {
    let Diamond {
        k: Kit { mut m, writes, .. },
        x,
        y,
        then,
        other,
        join,
        ..
    } = diamond();
    let i32t = m.int(32);
    let one = m.phi(join, i32t);
    m.set_phi(one, vec![(x, then), (x, other)]);
    let p = m.phi(join, i32t);
    m.set_phi(p, vec![(x, then), (y, other)]);
    let q = m.phi(join, i32t);
    m.set_phi(q, vec![(y, other), (x, then)]);
    m.call(join, writes, vec![one, p]);
    let sum = m.bin(join, Bin::Add, p, q);
    m.call(join, writes, vec![sum, q]);
    m.optimise(FOLD | REUSE);
    assert_eq!(
        m.blocks[join].phis,
        [match p {
            V::Inst(i) => i,
            _ => unreachable!(),
        }]
    );
    let stores = stores(&m, join);
    assert_eq!(stores[0], [x, p]);
    assert_eq!(stores[1][1], p);
    m.write();
}

// ---- the passes against an interpreter, on random programs ----

/// Runs `m` on `inputs`: the stores it makes, in order (and how it
/// ended). Reads a value before its definition ran: a panic.
fn run(m: &Module, inputs: &[u32]) -> Vec<(String, Vec<u64>)> {
    let mut vals: Vec<Option<u64>> = vec![None; m.insts.len()];
    let mut memory = [0u64; 16];
    let mut trace = Vec::new();
    let eval = |vals: &[Option<u64>], v: V| -> u64 {
        match v {
            V::Inst(i) => vals[i as usize].expect("a value defined before its use"),
            V::Const(c) => {
                match (&m.consts[c as usize].1, m.int_bits(m.consts[c as usize].0)) {
                    (Const::Int(x), Some(bits)) => *x as u64 & mask(bits),
                    (Const::Float(bits), _) => u64::from(*bits),
                    _ => 0,
                }
            }
            _ => panic!("a global or function as a value"),
        }
    };
    let (mut b, mut from) = (0usize, usize::MAX);
    for _ in 0..4000 {
        let blk = &m.blocks[b];
        // Joins take their values together, before any is assigned.
        let joined: Vec<(u32, u64)> = blk
            .phis
            .iter()
            .map(|&p| {
                let Op::Phi(incoming) = &m.insts[p as usize].op else {
                    panic!("a join")
                };
                let v = incoming
                    .iter()
                    .find(|x| x.1 == from)
                    .expect("a value for the edge taken");
                (p, eval(&vals, v.0))
            })
            .collect();
        for (p, x) in joined {
            vals[p as usize] = Some(x);
        }
        for &i in &blk.body {
            let inst = &m.insts[i as usize];
            let bits = m.int_bits(inst.ty);
            let float = |x: u64| f32::from_bits(x as u32);
            let r = match &inst.op {
                Op::Bin(op, x, y) => {
                    let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                    match bits {
                        Some(bits) => {
                            let r = match op {
                                Bin::Add => x.wrapping_add(y),
                                Bin::Sub => x.wrapping_sub(y),
                                Bin::Mul => x.wrapping_mul(y),
                                Bin::And => x & y,
                                Bin::Or => x | y,
                                Bin::Xor => x ^ y,
                                Bin::Shl => x << y,
                                Bin::LShr => x >> y,
                                Bin::AShr => (signed(bits, x) >> y) as u64,
                                _ => panic!("no divisions here"),
                            };
                            r & mask(bits)
                        }
                        None => {
                            let (x, y) = (float(x), float(y));
                            let r = match op {
                                Bin::Add => x + y,
                                Bin::Sub => x - y,
                                _ => x * y,
                            };
                            u64::from(r.to_bits())
                        }
                    }
                }
                Op::Cmp(p, x, y) => {
                    let wide = m.int_bits(m.type_of(*x));
                    let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                    let holds = match wide {
                        Some(bits) => {
                            let (sx, sy) = (signed(bits, x), signed(bits, y));
                            match *p {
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
                        }
                        None => {
                            let (x, y) = (float(x), float(y));
                            if x.is_nan() || y.is_nan() {
                                p & 8 != 0
                            } else {
                                (p & 1 != 0 && x == y)
                                    || (p & 2 != 0 && x > y)
                                    || (p & 4 != 0 && x < y)
                            }
                        }
                    };
                    u64::from(holds)
                }
                Op::Select(c, t, f) => {
                    if eval(&vals, *c) != 0 {
                        eval(&vals, *t)
                    } else {
                        eval(&vals, *f)
                    }
                }
                Op::Cast(op, x) => {
                    let from_bits = m.int_bits(m.type_of(*x));
                    let x = eval(&vals, *x);
                    match (op, from_bits, bits) {
                        (Cast::Bitcast, _, _) => x,
                        (Cast::ZExt, _, _) => x,
                        (Cast::SExt, Some(f), Some(t)) => signed(f, x) as u64 & mask(t),
                        (Cast::Trunc, _, Some(t)) => x & mask(t),
                        _ => panic!("a cast the generator does not make"),
                    }
                }
                Op::Call(f, args) => {
                    let a: Vec<u64> = args.iter().map(|&v| eval(&vals, v)).collect();
                    let name = m.funcs[*f as usize].name.as_str();
                    match name {
                        "dx.op.loadInput.i32" => {
                            u64::from(inputs[(a[0] ^ a[1]) as usize % inputs.len()])
                        }
                        "dx.op.binary.i32" => a[0].min(a[1]),
                        "dx.op.cbufferLoadLegacy.i32" => u64::from(
                            inputs[a[0] as usize % inputs.len()].rotate_left(a[1] as u32 & 31),
                        ),
                        "dx.op.bufferLoad.i32" => memory[(a[0] ^ a[1]) as usize % 16],
                        "dx.op.waveReadLaneFirst.i32" => a[0] ^ a[1],
                        _ => {
                            memory[a[0] as usize % 16] = a[1];
                            trace.push((name.to_owned(), a));
                            0
                        }
                    }
                }
                _ => panic!("an instruction the generator does not make"),
            };
            vals[i as usize] = Some(r);
        }
        from = b;
        b = match blk.term.expect("a terminator") {
            Term::Ret => {
                trace.push(("ret".into(), Vec::new()));
                return trace;
            }
            Term::Br(t) => t,
            Term::CondBr(c, t, f) => {
                if eval(&vals, c) != 0 {
                    t
                } else {
                    f
                }
            }
        };
    }
    trace.push(("still running".into(), Vec::new()));
    trace
}

/// A random structured program over a few registers, as the lowering
/// makes them: every register joined at every join, conditions tested
/// again behind their branch, values computed again.
struct Gen {
    k: Kit,
    rng: u64,
    regs: Vec<V>,
    conds: Vec<V>,
    cur: usize,
    input: V,
    table: V,
    wave: V,
    /// The operands of the block's last read (to read the place again,
    /// and to store to it).
    last: Option<(V, V)>,
}

impl Gen {
    fn next(&mut self, n: u64) -> u64 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        (self.rng >> 11) % n
    }

    fn reg(&mut self) -> V {
        let n = self.next(self.regs.len() as u64) as usize;
        self.regs[n]
    }

    /// A register or a small constant.
    fn value(&mut self) -> V {
        match self.next(4) {
            0 => {
                let k = [0u32, 1, 2, 31, u32::MAX, 0x8000_0000, 7][self.next(7) as usize];
                self.k.m.i32(k)
            }
            _ => self.reg(),
        }
    }

    fn cond(&mut self) -> V {
        let c = self.cur;
        let made = match self.next(6) {
            0 if !self.conds.is_empty() => {
                let n = self.next(self.conds.len() as u64) as usize;
                return self.conds[n];
            }
            1 if self.conds.len() > 1 => {
                let (a, b) = (
                    self.next(self.conds.len() as u64),
                    self.next(self.conds.len() as u64),
                );
                let op = [Bin::And, Bin::Or, Bin::Xor][self.next(3) as usize];
                self.k
                    .m
                    .bin(c, op, self.conds[a as usize], self.conds[b as usize])
            }
            2 if !self.conds.is_empty() => {
                let n = self.next(self.conds.len() as u64) as usize;
                let t = self.k.m.bool(true);
                self.k.m.bin(c, Bin::Xor, self.conds[n], t)
            }
            _ => {
                let p = pred::EQ + self.next(10) as u8;
                let (x, y) = (self.reg(), self.value());
                self.k.m.cmp(c, p, x, y)
            }
        };
        self.conds.push(made);
        made
    }

    fn statement(&mut self) {
        let c = self.cur;
        let d = self.next(self.regs.len() as u64) as usize;
        let i32t = self.k.m.int(32);
        let f32t = self.k.m.float();
        let r = match self.next(14) {
            0..=3 => {
                let op = [Bin::Add, Bin::Sub, Bin::Mul, Bin::And, Bin::Or, Bin::Xor]
                    [self.next(6) as usize];
                let (x, y) = (self.value(), self.value());
                self.k.m.bin(c, op, x, y)
            }
            4 => {
                let op = [Bin::Shl, Bin::LShr, Bin::AShr][self.next(3) as usize];
                let x = self.value();
                let by = self.next(32) as u32;
                let by = self.k.m.i32(by);
                self.k.m.bin(c, op, x, by)
            }
            5 | 6 => {
                // A guarded write: the old value where the guard fails.
                let g = self.cond();
                let x = self.value();
                self.k.m.select(self.cur, g, x, self.regs[d])
            }
            7 => {
                let (x, y) = (self.value(), self.value());
                let f = [self.k.pure, self.input, self.table, self.wave][self.next(4) as usize];
                self.k.m.call(c, f, vec![x, y])
            }
            8 | 9 => {
                let again = self.next(2) == 0;
                let (x, y) = match self.last {
                    Some(last) if again => last,
                    _ => (self.value(), self.value()),
                };
                self.last = Some((x, y));
                self.k.m.call(c, self.k.reads, vec![x, y])
            }
            10 => {
                // A store, half the time to the place read last.
                let (mut x, y) = (self.value(), self.value());
                let there = self.next(2) == 0;
                if let Some((a, b)) = self.last
                    && there
                {
                    x = self.k.m.bin(c, Bin::Xor, a, b);
                }
                self.k.m.call(c, self.k.writes, vec![x, y]);
                return;
            }
            11 => {
                // Float arithmetic, read back as bits.
                let (x, y) = (self.value(), self.value());
                let (x, y) = (
                    self.k.m.cast(c, Cast::Bitcast, x, f32t),
                    self.k.m.cast(c, Cast::Bitcast, y, f32t),
                );
                let op = [Bin::Add, Bin::Sub, Bin::Mul][self.next(3) as usize];
                let f = self.k.m.bin(c, op, x, y);
                if self.next(2) == 0 {
                    let p = self.next(16) as u8;
                    let t = self.k.m.cmp(c, p, f, y);
                    self.conds.push(t);
                }
                self.k.m.cast(c, Cast::Bitcast, f, i32t)
            }
            12 => {
                let g = self.cond();
                self.k.m.cast(self.cur, Cast::ZExt, g, i32t)
            }
            _ => {
                let x = self.value();
                let f = self.k.m.cast(c, Cast::Bitcast, x, f32t);
                self.k.m.cast(c, Cast::Bitcast, f, i32t)
            }
        };
        self.regs[d] = r;
    }

    fn code(&mut self, depth: u32) {
        for _ in 0..1 + self.next(6) {
            match self.next(8) {
                0 | 1 if depth > 0 => self.branch(depth - 1),
                2 if depth > 0 => self.repeat(depth - 1),
                _ => self.statement(),
            }
        }
    }

    /// if / else, every register joined.
    fn branch(&mut self, depth: u32) {
        let c = self.cond();
        let i32t = self.k.m.int(32);
        let (then, other, join) = (
            self.k.m.new_block(),
            self.k.m.new_block(),
            self.k.m.new_block(),
        );
        self.k.m.terminate(self.cur, Term::CondBr(c, then, other));
        let (before, known) = (self.regs.clone(), self.conds.len());
        self.cur = then;
        self.last = None;
        self.code(depth);
        let (then_regs, then_end) = (std::mem::replace(&mut self.regs, before), self.cur);
        self.k.m.terminate(then_end, Term::Br(join));
        self.conds.truncate(known);
        self.cur = other;
        self.last = None;
        if self.next(3) != 0 {
            self.code(depth);
        }
        let other_end = self.cur;
        self.k.m.terminate(other_end, Term::Br(join));
        self.conds.truncate(known);
        for (r, &t) in then_regs.iter().enumerate() {
            let p = self.k.m.phi(join, i32t);
            self.k
                .m
                .set_phi(p, vec![(t, then_end), (self.regs[r], other_end)]);
            self.regs[r] = p;
        }
        self.cur = join;
        self.last = None;
    }

    /// A loop that runs at most a few times, every register joined at
    /// its head.
    fn repeat(&mut self, depth: u32) {
        let i32t = self.k.m.int(32);
        let (head, exit) = (self.k.m.new_block(), self.k.m.new_block());
        let before = self.cur;
        self.k.m.terminate(before, Term::Br(head));
        let entering = self.regs.clone();
        let joins: Vec<V> = (0..self.regs.len())
            .map(|_| self.k.m.phi(head, i32t))
            .collect();
        let count = self.k.m.phi(head, i32t);
        self.regs = joins.clone();
        let known = self.conds.len();
        self.cur = head;
        self.last = None;
        self.code(depth);
        let one = self.k.m.i32(1);
        let next = self.k.m.bin(self.cur, Bin::Add, count, one);
        let limit = 1 + self.next(3) as u32;
        let limit = self.k.m.i32(limit);
        let mut more = self.k.m.cmp(self.cur, pred::IULT, next, limit);
        if self.next(2) == 0 {
            let c = self.cond();
            more = self.k.m.bin(self.cur, Bin::And, more, c);
        }
        let latch = self.cur;
        self.k.m.terminate(latch, Term::CondBr(more, head, exit));
        for (r, &p) in joins.iter().enumerate() {
            self.k
                .m
                .set_phi(p, vec![(entering[r], before), (self.regs[r], latch)]);
        }
        let zero = self.k.m.i32(0);
        self.k.m.set_phi(count, vec![(zero, before), (next, latch)]);
        self.conds.truncate(known);
        self.cur = exit;
        self.last = None;
    }
}

fn random_program(seed: u64) -> Module {
    let mut k = kit();
    let i32t = k.m.int(32);
    let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
    let input =
        k.m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
    let table = k.m.function(
        "dx.op.cbufferLoadLegacy.i32",
        fty,
        Some(Attr::ReadOnly),
        false,
    );
    let wave = k.m.function(
        "dx.op.waveReadLaneFirst.i32",
        fty,
        Some(Attr::NoUnwind),
        false,
    );
    let b = k.b;
    let mut g = Gen {
        k,
        rng: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
        regs: Vec::new(),
        conds: Vec::new(),
        cur: b,
        input,
        table,
        wave,
        last: None,
    };
    for r in 0..5 {
        let (x, y) = (g.k.m.i32(r), g.k.m.i32(r * 3));
        let v = g.k.m.call(b, input, vec![x, y]);
        g.regs.push(v);
    }
    g.code(3);
    g.code(2);
    // Every register is read at the end.
    for r in 0..g.regs.len() {
        let at = g.k.m.i32(r as u32);
        g.k.m.call(g.cur, g.k.writes, vec![at, g.regs[r]]);
    }
    g.k.m.terminate(g.cur, Term::Ret);
    g.k.m
}

#[test]
fn every_pass_leaves_what_random_programs_store() {
    let mut removed = 0;
    for seed in 1..=400u64 {
        let plain = random_program(seed);
        let inputs: Vec<Vec<u32>> = (0..6u32)
            .map(|n| {
                (0..7u32)
                    .map(|i| match n {
                        0 => 0,
                        1 => i,
                        2 => u32::MAX - i,
                        _ => {
                            (seed as u32 ^ n)
                                .wrapping_mul(0x9E37_79B9)
                                .rotate_left(i * 5)
                                ^ (i << 28)
                        }
                    })
                    .collect()
            })
            .collect();
        let expected: Vec<_> = inputs.iter().map(|i| run(&plain, i)).collect();
        let written: usize = plain
            .blocks
            .iter()
            .map(|b| b.body.len() + b.phis.len())
            .sum();
        for passes in [
            DEAD,
            FOLD,
            REUSE,
            FACTS,
            LOADS,
            INST_COMBINE,
            INST_COMBINE | DEAD,
            FOLD | FACTS,
            FOLD | REUSE | DEAD,
            ALL,
        ] {
            let mut m = random_program(seed);
            m.optimise(passes);
            for (i, want) in inputs.iter().zip(&expected) {
                assert_eq!(&run(&m, i), want, "seed {seed}, passes {passes}");
            }
            if passes == ALL {
                let left: usize = m.blocks.iter().map(|b| b.body.len() + b.phis.len()).sum();
                removed += written - left;
            }
            m.write();
        }
    }
    // The programs are of the wasteful kind: the passes find work.
    assert!(removed > 4000, "{removed} instructions removed");
}

#[test]
fn floor_and_bounded_prove_positive_divisors_and_keep_unsafe_ones_guarded() {
    let mut k = kit();
    let b = k.b;
    let i32t = k.m.int(32);
    let f32t = k.m.float();
    let in_ty = k.m.func_ty(f32t, vec![i32t, i32t]);
    let input = k.m.function("dx.op.loadInput.f32", in_ty, Some(Attr::ReadNone), false);
    let u_ty = k.m.func_ty(f32t, vec![i32t, f32t]);
    let unary = k.m.function("dx.op.unary.f32", u_ty, Some(Attr::ReadNone), false);
    let b_ty = k.m.func_ty(f32t, vec![i32t, f32t, f32t]);
    let binary = k.m.function("dx.op.binary.f32", b_ty, Some(Attr::ReadNone), false);
    let t_ty = k.m.func_ty(f32t, vec![i32t, f32t, f32t, f32t]);
    let tertiary = k.m.function("dx.op.tertiary.f32", t_ty, Some(Attr::ReadNone), false);

    let load_op = k.m.i32(4);
    let zero = k.m.i32(0);
    let one_i = k.m.i32(1);
    let x = k.m.call(b, input, vec![load_op, zero]);
    let y = k.m.call(b, input, vec![load_op, one_i]);

    let op_abs = k.m.i32(6);
    let op_sat = k.m.i32(7);
    let op_exp2 = k.m.i32(21);
    let op_sqrt = k.m.i32(24);
    let op_rsqrt = k.m.i32(25);
    let op_fmax = k.m.i32(35);
    let op_fmin = k.m.i32(36);
    let op_fma = k.m.i32(46);

    let one = k.m.f32(1.0f32.to_bits());
    let two = k.m.f32(2.0f32.to_bits());
    let eps = k.m.f32(1e-6f32.to_bits());

    // 1. rsqrt(fma(x, x, 1e-6)) — previously failed because floor returned 0.0.
    let fma_sq = k.m.call(b, tertiary, vec![op_fma, x, x, eps]);
    let rsqrt_fma = k.m.call(b, unary, vec![op_rsqrt, fma_sq]);

    // 2. 1.0 / clamp(x, 1e-6, 1.0) = 1.0 / fmin(fmax(x, 1e-6), 1.0).
    let clamped_lo = k.m.call(b, binary, vec![op_fmax, x, eps]);
    let clamped = k.m.call(b, binary, vec![op_fmin, clamped_lo, one]);
    let div_clamped = k.m.bin(b, Bin::SDiv, one, clamped);

    // 3. rsqrt(x*x + y*y + 1e-6).
    let x2 = k.m.bin(b, Bin::Mul, x, x);
    let y2 = k.m.bin(b, Bin::Mul, y, y);
    let x2_y2 = k.m.bin(b, Bin::Add, x2, y2);
    let x2_y2_eps = k.m.bin(b, Bin::Add, x2_y2, eps);
    let rsqrt_sum = k.m.call(b, unary, vec![op_rsqrt, x2_y2_eps]);

    // 4. 1.0 / (abs(x) + 1e-6) and 1.0 / (exp2(saturate(x)) + 1e-6).
    let abs_x = k.m.call(b, unary, vec![op_abs, x]);
    let abs_eps = k.m.bin(b, Bin::Add, abs_x, eps);
    let div_abs = k.m.bin(b, Bin::SDiv, one, abs_eps);

    let sat_x = k.m.call(b, unary, vec![op_sat, x]);
    let exp_sat = k.m.call(b, unary, vec![op_exp2, sat_x]);
    let exp_eps = k.m.bin(b, Bin::Add, exp_sat, eps);
    let div_exp = k.m.bin(b, Bin::SDiv, one, exp_eps);

    // 5. Exact bounded_late: exp2(saturate(x)), sqrt(saturate(x)), saturate(x) / 2.0.
    let sqrt_sat = k.m.call(b, unary, vec![op_sqrt, sat_x]);
    let sat_half = k.m.bin(b, Bin::SDiv, sat_x, two);

    // 6. Unsafe cases that MUST remain non-finite.
    let div_x = k.m.bin(b, Bin::SDiv, one, x);
    let rsqrt_x2 = k.m.call(b, unary, vec![op_rsqrt, x2]);
    let exp_x = k.m.call(b, unary, vec![op_exp2, x]);
    let sqrt_x = k.m.call(b, unary, vec![op_sqrt, x]);
    let x_minus_1 = k.m.bin(b, Bin::Sub, x, one);
    let div_sub = k.m.bin(b, Bin::SDiv, one, x_minus_1);

    k.m.terminate(b, Term::Ret);
    let nf = k.m.nonfinite();

    assert!(k.m.finite_data(rsqrt_fma, &nf), "rsqrt(fma(x, x, 1e-6)) should be finite");
    assert!(k.m.finite_data(div_clamped, &nf), "1 / clamp(x, 1e-6, 1) should be finite");
    assert!(k.m.finite_data(rsqrt_sum, &nf), "rsqrt(x*x + y*y + 1e-6) should be finite");
    assert!(k.m.finite_data(div_abs, &nf), "1 / (abs(x) + 1e-6) should be finite");
    assert!(k.m.finite_data(exp_sat, &nf), "exp2(saturate(x)) should be finite");
    assert!(k.m.finite_data(div_exp, &nf), "1 / (exp2(saturate(x)) + 1e-6) should be finite");

    assert!(k.m.bounded_late(exp_sat), "exp2(saturate(x)) should be bounded");
    assert!(k.m.bounded_late(sqrt_sat), "sqrt(saturate(x)) should be bounded");
    assert!(k.m.bounded_late(sat_half), "saturate(x) / 2.0 should be bounded");

    assert!(!k.m.finite_data(div_x, &nf), "1 / x may divide by zero");
    assert!(!k.m.finite_data(rsqrt_x2, &nf), "rsqrt(x*x) may divide by zero");
    assert!(!k.m.finite_data(exp_x, &nf), "exp2(x) may overflow");
    assert!(!k.m.finite_data(sqrt_x, &nf), "sqrt(x) may take negative input");
    assert!(!k.m.finite_data(div_sub, &nf), "1 / (x - 1) may divide by zero");
    assert!(!k.m.bounded_late(exp_x), "exp2(x) is unbounded");
    assert!(!k.m.bounded_late(sqrt_x), "sqrt(x) is unbounded");
}

#[test]
fn simplify_cfg_contracts_empty_trampolines_and_merges_linear_chains() {
    let mut k = kit();
    let i32t = k.m.int(32);
    let (k0, k1, k2) = (k.m.i32(0), k.m.i32(1), k.m.i32(2));
    let raw = k.m.call(k.b, k.reads, vec![k0, k1]);
    let cond = k.m.cmp(k.b, pred::NE, raw, k0);

    let t1 = k.m.new_block();
    let t2 = k.m.new_block();
    let f1 = k.m.new_block();
    let join = k.m.new_block();
    let tail = k.m.new_block();

    // entry -> CondBr(t1, f1); t1 -> t2 -> join (empty chain); f1 -> join (empty); join -> tail
    k.m.terminate(k.b, Term::CondBr(cond, t1, f1));
    k.m.terminate(t1, Term::Br(t2));
    k.m.terminate(t2, Term::Br(join));
    k.m.terminate(f1, Term::Br(join));

    // Phi at join distinguishes t2 vs f1: one critical-edge trampoline must stay,
    // while t1->t2 collapses to a single hop and join->tail merges cleanly.
    let p = k.m.phi(join, i32t);
    k.m.set_phi(p, vec![(k1, t2), (k2, f1)]);
    k.m.terminate(join, Term::Br(tail));
    k.m.call(tail, k.writes, vec![p, raw]);
    k.m.terminate(tail, Term::Ret);

    k.m.optimise(FOLD | DEAD);
    let reached = k.m.reached();
    let live_blocks = reached.iter().filter(|&&r| r).count();
    // t1->t2 collapsed to a single critical-edge hop, critical edges into 2-pred `join`
    // are preserved, and `tail` merged cleanly into `join` (6 -> 4 live blocks).
    assert_eq!(
        live_blocks, 4,
        "expected 4 live blocks after trampoline contraction & linear merge, got {live_blocks}"
    );
    k.m.write();
}

#[test]
fn float_phis_promote_across_diamond_and_loop() {
    let Kit {
        mut m,
        b: b0,
        writes,
        ..
    } = kit();
    let i32t = m.int(32);
    let f32t = m.float();
    let fty = m.func_ty(i32t, vec![i32t, i32t]);
    let load_input = m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
    let zero_i = m.int_const(i32t, 0);
    let one_i = m.int_const(i32t, 1);
    let three_i = m.int_const(i32t, 3);
    let f1_5 = m.f32(1.5f32.to_bits());
    let f2_0 = m.f32(2.0f32.to_bits());
    let f3_5 = m.f32(3.5f32.to_bits());
    let f4_0 = m.f32(4.0f32.to_bits());
    let thresh = m.f32(12.0f32.to_bits());

    let arm_t = m.new_block();
    let arm_f = m.new_block();
    let join = m.new_block();
    let loop_hdr = m.new_block();
    let exit = m.new_block();

    let raw = m.call(b0, load_input, vec![zero_i, zero_i]);
    let cond = m.cmp(b0, pred::NE, raw, zero_i);
    m.terminate(b0, Term::CondBr(cond, arm_t, arm_f));

    let ft = m.bin(arm_t, Bin::Add, f1_5, f2_0);
    let bt = m.cast(arm_t, Cast::Bitcast, ft, i32t);
    m.terminate(arm_t, Term::Br(join));

    let ff = m.bin(arm_f, Bin::Add, f3_5, f4_0);
    let bf = m.cast(arm_f, Cast::Bitcast, ff, i32t);
    m.terminate(arm_f, Term::Br(join));

    let d_phi = m.phi(join, i32t);
    m.set_phi(d_phi, vec![(bt, arm_t), (bf, arm_f)]);
    let d_f = m.cast(join, Cast::Bitcast, d_phi, f32t);
    m.terminate(join, Term::Br(loop_hdr));

    let l_phi = m.phi(loop_hdr, i32t);
    let cnt = m.phi(loop_hdr, i32t);
    let l_f = m.cast(loop_hdr, Cast::Bitcast, l_phi, f32t);
    let l_next_f = m.bin(loop_hdr, Bin::Add, l_f, d_f);
    let l_next_i = m.cast(loop_hdr, Cast::Bitcast, l_next_f, i32t);
    let cnt_next = m.bin(loop_hdr, Bin::Add, cnt, one_i);
    m.set_phi(l_phi, vec![(zero_i, join), (l_next_i, loop_hdr)]);
    m.set_phi(cnt, vec![(zero_i, join), (cnt_next, loop_hdr)]);
    let loop_cond = m.cmp(loop_hdr, pred::IULT, cnt_next, three_i);
    m.terminate(loop_hdr, Term::CondBr(loop_cond, loop_hdr, exit));

    let res_f = m.cast(exit, Cast::Bitcast, l_phi, f32t);
    let gt = m.cmp(exit, 2, res_f, thresh); // OGT
    let gt_i = m.cast(exit, Cast::ZExt, gt, i32t);
    m.call(exit, writes, vec![zero_i, gt_i]);
    m.terminate(exit, Term::Ret);

    let before0 = run(&m, &[0]);
    let before1 = run(&m, &[1]);
    assert_ne!(before0, before1);

    m.optimise(ALL);

    assert_eq!(m.type_of(d_phi), f32t);
    assert_eq!(m.type_of(l_phi), f32t);
    let bitcasts: usize = m
        .blocks
        .iter()
        .flat_map(|b| b.body.iter())
        .filter(|&&i| matches!(m.insts[i as usize].op, Op::Cast(Cast::Bitcast, _)))
        .count();
    assert_eq!(bitcasts, 0, "all surrounding bitcasts should be eliminated");
    assert_eq!(run(&m, &[0]), before0);
    assert_eq!(run(&m, &[1]), before1);
    m.write();
}

#[test]
fn mixed_int_and_float_phi_stays_i32() {
    let Kit {
        mut m,
        b: b0,
        writes,
        ..
    } = kit();
    let i32t = m.int(32);
    let f32t = m.float();
    let fty = m.func_ty(i32t, vec![i32t, i32t]);
    let load_input = m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
    let zero_i = m.int_const(i32t, 0);
    let one_i = m.int_const(i32t, 1);
    let k42 = m.int_const(i32t, 42);
    let f1_5 = m.f32(1.5f32.to_bits());
    let f2_0 = m.f32(2.0f32.to_bits());
    let f1_0 = m.f32(1.0f32.to_bits());

    let arm_t = m.new_block();
    let arm_f = m.new_block();
    let join = m.new_block();

    let raw = m.call(b0, load_input, vec![zero_i, zero_i]);
    let raw2 = m.call(b0, load_input, vec![one_i, zero_i]);
    let cond = m.cmp(b0, pred::NE, raw, zero_i);
    m.terminate(b0, Term::CondBr(cond, arm_t, arm_f));

    let ft = m.bin(arm_t, Bin::Add, f1_5, f2_0);
    let bt = m.cast(arm_t, Cast::Bitcast, ft, i32t);
    m.terminate(arm_t, Term::Br(join));

    let iv = m.bin(arm_f, Bin::Add, raw2, k42);
    m.terminate(arm_f, Term::Br(join));

    let m_phi = m.phi(join, i32t);
    m.set_phi(m_phi, vec![(bt, arm_t), (iv, arm_f)]);
    let m_f = m.cast(join, Cast::Bitcast, m_phi, f32t);
    let gt = m.cmp(join, 2, m_f, f1_0); // OGT
    let gt_i = m.cast(join, Cast::ZExt, gt, i32t);
    m.call(join, writes, vec![zero_i, gt_i]);
    m.terminate(join, Term::Ret);

    let before0 = run(&m, &[0, 7]);
    let before1 = run(&m, &[1, 7]);
    m.optimise(ALL);

    assert_eq!(m.type_of(m_phi), i32t);
    assert_eq!(run(&m, &[0, 7]), before0);
    assert_eq!(run(&m, &[1, 7]), before1);
}

#[test]
fn intra_loop_dce_unblocks_float_web_promotion() {
    let Kit {
        mut m,
        b: b0,
        writes,
        ..
    } = kit();
    let i32t = m.int(32);
    let f32t = m.float();
    let fty = m.func_ty(i32t, vec![i32t, i32t]);
    let load_input = m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
    let zero_i = m.i32(0);
    let one_i = m.i32(1);
    let f1 = m.f32(1.25f32.to_bits());
    let f2 = m.f32(2.5f32.to_bits());

    let arm_t = m.new_block();
    let arm_f = m.new_block();
    let join = m.new_block();

    let raw = m.call(b0, load_input, vec![zero_i, zero_i]);
    let cond = m.cmp(b0, pred::NE, raw, zero_i);
    m.terminate(b0, Term::CondBr(cond, arm_t, arm_f));

    let bt = m.cast(arm_t, Cast::Bitcast, f1, i32t);
    m.terminate(arm_t, Term::Br(join));

    let bf = m.cast(arm_f, Cast::Bitcast, f2, i32t);
    m.terminate(arm_f, Term::Br(join));

    let phi = m.phi(join, i32t);
    m.set_phi(phi, vec![(bt, arm_t), (bf, arm_f)]);
    // Dead non-bitcast user that previously blocked `promote_float_phis`.
    let _dead_int_user = m.bin(join, Bin::Add, phi, one_i);
    let out_f = m.cast(join, Cast::Bitcast, phi, f32t);
    let gt = m.cmp(join, pred::OGT, out_f, f1);
    let gt_i = m.cast(join, Cast::ZExt, gt, i32t);
    m.call(join, writes, vec![zero_i, gt_i]);
    m.terminate(join, Term::Ret);

    let before0 = run(&m, &[0]);
    let before1 = run(&m, &[1]);
    m.optimise(ALL);

    assert_eq!(
        m.type_of(phi),
        f32t,
        "intra-loop DCE must unblock float PHI"
    );
    let bitcasts = m
        .blocks
        .iter()
        .flat_map(|b| b.body.iter())
        .filter(|&&i| matches!(m.insts[i as usize].op, Op::Cast(Cast::Bitcast, _)))
        .count();
    assert_eq!(bitcasts, 0);
    assert_eq!(run(&m, &[0]), before0);
    assert_eq!(run(&m, &[1]), before1);
    m.write();
}

#[test]
fn float_select_web_promotes_and_preserves_signed_zero_and_nan_bits() {
    let Kit {
        mut m, b, writes, ..
    } = kit();
    let i32t = m.int(32);
    let f32t = m.float();
    let fty = m.func_ty(i32t, vec![i32t, i32t]);
    let load_input = m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
    let zero_i = m.i32(0);
    let one_i = m.i32(1);
    let neg_zero_i = m.i32(0x8000_0000);
    let nan_payload_i = m.i32(0x7FC0_1234);

    let x = m.call(b, load_input, vec![zero_i, zero_i]);
    let y = m.call(b, load_input, vec![one_i, zero_i]);
    let c1 = m.cmp(b, pred::NE, x, zero_i);
    let c2 = m.cmp(b, pred::IUGT, y, one_i);
    let xf = m.cast(b, Cast::Bitcast, x, f32t);
    let sum_f = m.bin(b, Bin::Add, xf, xf);
    let sum_i = m.cast(b, Cast::Bitcast, sum_f, i32t);
    // Chained i32 selects carrying float bits, -0.0, and a NaN payload.
    let s1 = m.select(b, c1, sum_i, neg_zero_i);
    let s2 = m.select(b, c2, s1, nan_payload_i);
    let out_f = m.cast(b, Cast::Bitcast, s2, f32t);
    // Compare and store via a single bitcast only at the store boundary, or
    // test pure float consumer.
    let half = m.f32(0.5f32.to_bits());
    let final_f = m.bin(b, Bin::Add, out_f, half);
    let final_i = m.cast(b, Cast::Bitcast, final_f, i32t);
    m.call(b, writes, vec![zero_i, final_i]);
    m.terminate(b, Term::Ret);

    let before = [
        run(&m, &[0, 0]),
        run(&m, &[0, 5]),
        run(&m, &[0x3F80_0000, 5]),
        run(&m, &[0x8000_0000, 5]),
    ];
    m.optimise(ALL);

    assert_eq!(m.type_of(s1), f32t, "s1 promoted to f32");
    assert_eq!(m.type_of(s2), f32t, "s2 promoted to f32");
    assert_eq!(run(&m, &[0, 0]), before[0]);
    assert_eq!(run(&m, &[0, 5]), before[1]);
    assert_eq!(run(&m, &[0x3F80_0000, 5]), before[2]);
    assert_eq!(run(&m, &[0x8000_0000, 5]), before[3]);
    m.write();
}

#[test]
fn bitcast_select_peephole_fires_even_when_i32_select_has_int_user() {
    let Kit {
        mut m, b, writes, ..
    } = kit();
    let i32t = m.int(32);
    let f32t = m.float();
    let fty = m.func_ty(i32t, vec![i32t, i32t]);
    let load_input = m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
    let zero_i = m.i32(0);
    let one_i = m.i32(1);
    let neg_zero_i = m.i32(0x8000_0000);

    let x = m.call(b, load_input, vec![zero_i, zero_i]);
    let c = m.cmp(b, pred::NE, x, zero_i);
    let f1 = m.cast(b, Cast::Bitcast, x, f32t);
    let f2 = m.bin(b, Bin::Add, f1, f1);
    let b2 = m.cast(b, Cast::Bitcast, f2, i32t);
    // `s` has both a float bitcast user AND a live integer user, so web
    // promotion cannot rewrite `s` itself — the peephole must rewrite `bc`
    // directly to `select(c, f2, -0.0f)`.
    let s = m.select(b, c, b2, neg_zero_i);
    let bc = m.cast(b, Cast::Bitcast, s, f32t);
    let gt = m.cmp(b, pred::OGT, bc, f1);
    let gt_i = m.cast(b, Cast::ZExt, gt, i32t);
    m.call(b, writes, vec![zero_i, s]);
    m.call(b, writes, vec![one_i, gt_i]);
    m.terminate(b, Term::Ret);

    let before0 = run(&m, &[0]);
    let before1 = run(&m, &[0x3F80_0000]);
    m.optimise(ALL);

    let V::Inst(bc_idx) = bc else { unreachable!() };
    assert!(
        matches!(m.insts[bc_idx as usize].op, Op::Select(..)),
        "peephole should turn bitcast(select(...)) into float select"
    );
    assert_eq!(m.type_of(s), i32t, "i32 select kept for integer user");
    assert_eq!(run(&m, &[0]), before0);
    assert_eq!(run(&m, &[0x3F80_0000]), before1);
    m.write();
}

#[test]
fn canonical_cmp_cse_and_never_produces_pred_one() {
    // Exhaustively verify `swap_pred` never produces `pred::ONE (6)` from any
    // valid non-ONE predicate.
    for p in (0..=15u8).chain(pred::EQ..=pred::SLE) {
        if p == pred::ONE {
            continue;
        }
        assert_ne!(swap_pred(p), pred::ONE, "swap_pred({p}) produced pred::ONE");
    }
    let Kit {
        mut m, b, writes, ..
    } = kit();
    let i32t = m.int(32);
    let fty = m.func_ty(i32t, vec![i32t, i32t]);
    let load_input = m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
    let zero_i = m.i32(0);
    let one_i = m.i32(1);
    let a = m.call(b, load_input, vec![zero_i, zero_i]);
    let bb = m.call(b, load_input, vec![one_i, zero_i]);
    // `a < bb` and `bb > a` must CSE into a single compare.
    let c1 = m.cmp(b, pred::IULT, a, bb);
    let c2 = m.cmp(b, pred::IUGT, bb, a);
    let z1 = m.cast(b, Cast::ZExt, c1, i32t);
    let z2 = m.cast(b, Cast::ZExt, c2, i32t);
    m.call(b, writes, vec![zero_i, z1]);
    m.call(b, writes, vec![one_i, z2]);
    m.terminate(b, Term::Ret);

    let before = [run(&m, &[1, 2]), run(&m, &[5, 2]), run(&m, &[3, 3])];
    m.optimise(REUSE | DEAD | INST_COMBINE);

    let cmps = m.blocks[b]
        .body
        .iter()
        .filter(|&&i| matches!(m.insts[i as usize].op, Op::Cmp(..)))
        .count();
    assert_eq!(cmps, 1, "swapped comparisons should CSE");
    assert_eq!(run(&m, &[1, 2]), before[0]);
    assert_eq!(run(&m, &[5, 2]), before[1]);
    assert_eq!(run(&m, &[3, 3]), before[2]);
    m.write();
}

#[test]
fn facts_records_int_equality_and_propagates_into_single_entry_loop_header() {
    let Kit {
        mut m,
        b: b0,
        writes,
        ..
    } = kit();
    let i32t = m.int(32);
    let fty = m.func_ty(i32t, vec![i32t, i32t]);
    let load_input = m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
    let zero = m.i32(0);
    let one = m.i32(1);
    let three = m.i32(3);
    let seven = m.i32(7);

    let hdr = m.new_block();
    let exit = m.new_block();

    let x = m.call(b0, load_input, vec![zero, zero]);
    let eq7 = m.cmp(b0, pred::EQ, x, seven);
    m.terminate(b0, Term::CondBr(eq7, hdr, exit));

    // Loop header has one forward pred (`b0`) and one back-edge (`hdr -> hdr`).
    let cnt = m.phi(hdr, i32t);
    let sum = m.bin(hdr, Bin::Add, x, three); // x == 7 => 10
    let picked = m.select(hdr, eq7, sum, zero); // eq7 == true => 10
    m.call(hdr, writes, vec![cnt, picked]);
    let next = m.bin(hdr, Bin::Add, cnt, one);
    m.set_phi(cnt, vec![(zero, b0), (next, hdr)]);
    let more = m.cmp(hdr, pred::IULT, next, three);
    m.terminate(hdr, Term::CondBr(more, hdr, exit));

    m.terminate(exit, Term::Ret);

    let before7 = run(&m, &[7]);
    let before2 = run(&m, &[2]);
    m.optimise(ALL);

    let selects = m.blocks[hdr]
        .body
        .iter()
        .filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..)))
        .count();
    assert_eq!(
        selects, 0,
        "loop-entry fact should fold select in loop header"
    );
    // The store's second arg must be constant 10.
    let store_arg = m.blocks[hdr]
        .body
        .iter()
        .find_map(|&i| match &m.insts[i as usize].op {
            Op::Call(_, args) => Some(args[1]),
            _ => None,
        })
        .unwrap();
    assert_eq!(m.int_k(store_arg), Some((32, 10)));
    assert_eq!(run(&m, &[7]), before7);
    assert_eq!(run(&m, &[2]), before2);
    m.write();
}

#[test]
fn inst_combine_core_integer_and_dxop_folds() {
    let Kit {
        mut m, b, writes, ..
    } = kit();
    let i32t = m.int(32);
    let fty2 = m.func_ty(i32t, vec![i32t, i32t]);
    let fty3 = m.func_ty(i32t, vec![i32t, i32t, i32t]);
    let load_input = m.function("dx.op.loadInput.i32", fty2, Some(Attr::ReadNone), false);
    let bin32 = m.function("dx.op.binary.i32", fty3, Some(Attr::ReadNone), false);
    let ubits = m.function("dx.op.unaryBits.i32", fty2, Some(Attr::ReadNone), false);

    let (k0, k1, k4, k7, k8, k100, k2047) = (
        m.i32(0),
        m.i32(1),
        m.i32(4),
        m.i32(7),
        m.i32(8),
        m.i32(100),
        m.i32(2047),
    );
    let x = m.call(b, load_input, vec![k0, k0]);

    // Sub(x, x) -> 0, Xor(x, x) -> 0
    let sub_self = m.bin(b, Bin::Sub, x, x);
    let xor_self = m.bin(b, Bin::Xor, x, x);
    // Power-of-2 Mul -> Shl, UDiv -> LShr, URem -> And, URem(x, 1) -> 0
    let mul8 = m.bin(b, Bin::Mul, x, k8);
    let div4 = m.bin(b, Bin::UDiv, x, k4);
    let rem8 = m.bin(b, Bin::URem, x, k8);
    let rem1 = m.bin(b, Bin::URem, x, k1);
    // Double clamp UMin(UMin(x, 2047), 100) -> UMin(x, 100)
    let umin_op = m.i32(40);
    let imin_op = m.i32(38);
    let c1 = m.call(b, bin32, vec![umin_op, x, k2047]);
    let c2 = m.call(b, bin32, vec![umin_op, c1, k100]);
    // Idempotent UMin(x, x) -> x, const-fold IMin(-5, 3) -> -5
    let idemp = m.call(b, bin32, vec![umin_op, x, x]);
    let neg5 = m.i32((-5i32) as u32);
    let k3 = m.i32(3);
    let imin_const = m.call(b, bin32, vec![imin_op, neg5, k3]);
    // Known-bits UMin(And(x, 7), 2047) -> And(x, 7)
    let masked = m.bin(b, Bin::And, x, k7);
    let redundant_clamp = m.call(b, bin32, vec![umin_op, masked, k2047]);
    // dx.op.unaryBits.i32 constant folding (31..=34)
    let (op31, op32, op33, op34) = (m.i32(31), m.i32(32), m.i32(33), m.i32(34));
    let (v_cnt, v_lo, v_hi, v_neg2, v_all1) = (
        m.i32(0x00F0_0005),
        m.i32(0x0000_0040),
        m.i32(0x0000_0001),
        m.i32(0xFFFF_FFFE),
        m.i32(u32::MAX),
    );
    let cntbits = m.call(b, ubits, vec![op31, v_cnt]); // 6
    let fblo = m.call(b, ubits, vec![op32, v_lo]); // 6
    let fblo0 = m.call(b, ubits, vec![op32, k0]); // -1
    let fbhi = m.call(b, ubits, vec![op33, v_hi]); // 31
    let fbshi_neg = m.call(b, ubits, vec![op34, v_neg2]); // 31
    let fbshi_all1 = m.call(b, ubits, vec![op34, v_all1]); // -1

    for (slot, v) in [
        sub_self,
        xor_self,
        mul8,
        div4,
        rem8,
        rem1,
        c2,
        idemp,
        imin_const,
        redundant_clamp,
        cntbits,
        fblo,
        fblo0,
        fbhi,
        fbshi_neg,
        fbshi_all1,
    ]
    .into_iter()
    .enumerate()
    {
        let at = m.i32(slot as u32);
        m.call(b, writes, vec![at, v]);
    }
    m.terminate(b, Term::Ret);
    m.optimise(ALL);

    let stored: Vec<V> = m.blocks[b]
        .body
        .iter()
        .filter_map(|&i| match &m.insts[i as usize].op {
            Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.bufferStore.i32" => {
                Some(args[1])
            }
            _ => None,
        })
        .collect();
    assert_eq!(m.int_k(stored[0]), Some((32, 0)), "Sub(x, x) -> 0");
    assert_eq!(m.int_k(stored[1]), Some((32, 0)), "Xor(x, x) -> 0");
    assert!(
        matches!(stored[2], V::Inst(i) if matches!(m.insts[i as usize].op, Op::Bin(Bin::Shl, _, _))),
        "Mul(x, 8) -> Shl(x, 3)"
    );
    assert!(
        matches!(stored[3], V::Inst(i) if matches!(m.insts[i as usize].op, Op::Bin(Bin::LShr, _, _))),
        "UDiv(x, 4) -> LShr(x, 2)"
    );
    assert!(
        matches!(stored[4], V::Inst(i) if matches!(m.insts[i as usize].op, Op::Bin(Bin::And, _, _))),
        "URem(x, 8) -> And(x, 7)"
    );
    assert_eq!(m.int_k(stored[5]), Some((32, 0)), "URem(x, 1) -> 0");
    // Only ONE UMin call should remain (c2 collapsed to UMin(x, 100), redundant_clamp gone).
    let umin_calls = m.blocks[b]
        .body
        .iter()
        .filter(|&&i| matches!(&m.insts[i as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.binary.i32"))
        .count();
    assert_eq!(umin_calls, 1, "double clamp and redundant clamp collapsed");
    assert_eq!(stored[7], x, "UMin(x, x) -> x");
    assert_eq!(m.int_k(stored[8]), Some((32, u64::from((-5i32) as u32))));
    assert_eq!(stored[9], stored[4], "UMin(x & 7, 2047) -> x & 7");
    assert_eq!(m.int_k(stored[10]), Some((32, 6)));
    assert_eq!(m.int_k(stored[11]), Some((32, 6)));
    assert_eq!(m.int_k(stored[12]), Some((32, u64::from(u32::MAX))));
    assert_eq!(m.int_k(stored[13]), Some((32, 31)));
    assert_eq!(m.int_k(stored[14]), Some((32, 31)));
    assert_eq!(m.int_k(stored[15]), Some((32, u64::from(u32::MAX))));
    m.write();
}

#[test]
fn inst_combine_bool_select_cmp_and_ueq_never_becomes_pred_one() {
    let Kit {
        mut m, b, writes, ..
    } = kit();
    let i32t = m.int(32);
    let f32t = m.float();
    let fty = m.func_ty(i32t, vec![i32t, i32t]);
    let load_input = m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
    let (k0, k1, k5, k9) = (m.i32(0), m.i32(1), m.i32(5), m.i32(9));
    let (tr, fa) = (m.bool(true), m.bool(false));

    let x = m.call(b, load_input, vec![k0, k0]);
    let y = m.call(b, load_input, vec![k1, k0]);
    let fx = m.cast(b, Cast::Bitcast, x, f32t);
    let fy = m.cast(b, Cast::Bitcast, y, f32t);

    // 1. Xor(Cmp(IULT, x, y), 1) -> Cmp(IUGE, x, y)
    let lt = m.cmp(b, pred::IULT, x, y);
    let not_lt = m.bin(b, Bin::Xor, lt, tr);
    // 2. HARD GUARD: Xor(Cmp(UEQ, fx, fy), 1) MUST NEVER produce pred::ONE (6)!
    let ueq = m.cmp(b, pred::UEQ, fx, fy);
    let not_ueq = m.bin(b, Bin::Xor, ueq, tr);
    // Also via Select/Cmp negation path!
    let sel_ueq = m.select(b, ueq, k1, k0);
    let eq0_sel_ueq = m.cmp(b, pred::EQ, sel_ueq, k0);
    // 3. Select(xor(c, 1), k5, k9) -> Select(c, k9, k5)
    let c = m.cmp(b, pred::EQ, x, k5);
    let nc = m.bin(b, Bin::Xor, c, tr);
    let sel_inv = m.select(b, nc, k5, k9);
    // 4. i1 Select(c, true, b) -> Or, Select(c, a, false) -> And
    let d = m.cmp(b, pred::NE, y, k0);
    let sel_or = m.select(b, c, tr, d);
    let sel_and = m.select(b, c, d, fa);
    // 5. Cmp(EQ, Select(c, k5, k9), k5) -> c, Cmp(NE, Select(c, k5, k9), k5) -> !c
    let sel_k = m.select(b, c, k5, k9);
    let cmp_sel_eq = m.cmp(b, pred::EQ, sel_k, k5);
    let cmp_sel_ne = m.cmp(b, pred::NE, sel_k, k5);
    // 6. Cmp(EQ, ZExt(d), 0) -> !d
    let zd = m.cast(b, Cast::ZExt, d, i32t);
    let zeq0 = m.cmp(b, pred::EQ, zd, k0);
    // 7. Xor(Xor(x, 0xFF), 0x0F) -> Xor(x, 0xF0)
    let (kff, k0f) = (m.i32(0xFF), m.i32(0x0F));
    let x1 = m.bin(b, Bin::Xor, x, kff);
    let x2 = m.bin(b, Bin::Xor, x1, k0f);

    let vals = [
        m.cast(b, Cast::ZExt, not_lt, i32t),
        m.cast(b, Cast::ZExt, not_ueq, i32t),
        m.cast(b, Cast::ZExt, eq0_sel_ueq, i32t),
        sel_inv,
        m.cast(b, Cast::ZExt, sel_or, i32t),
        m.cast(b, Cast::ZExt, sel_and, i32t),
        m.cast(b, Cast::ZExt, cmp_sel_eq, i32t),
        m.cast(b, Cast::ZExt, cmp_sel_ne, i32t),
        m.cast(b, Cast::ZExt, zeq0, i32t),
        x2,
    ];
    for (slot, v) in vals.into_iter().enumerate() {
        let at = m.i32(slot as u32);
        m.call(b, writes, vec![at, v]);
    }
    m.terminate(b, Term::Ret);

    let before = [
        run(&m, &[5, 0]),
        run(&m, &[3, 7]),
        run(&m, &[0x7FC0_0000, 0x3F80_0000]),
    ];
    m.optimise(ALL);

    // HARD GUARD ASSERTION: ZERO instructions may have `pred::ONE (6)`.
    for &i in &m.blocks[b].body {
        if let Op::Cmp(p, _, _) = m.insts[i as usize].op {
            assert_ne!(p, pred::ONE, "InstCombine must NEVER emit pred::ONE (6)");
        }
    }
    // `not_lt` inverted to `Cmp(IUGE, x, y)`.
    let V::Inst(not_lt_i) = not_lt else {
        unreachable!()
    };
    assert!(matches!(
        m.insts[not_lt_i as usize].op,
        Op::Cmp(pred::IUGE, _, _)
    ));
    // `sel_or` -> Or, `sel_and` -> And.
    let V::Inst(sel_or_i) = sel_or else {
        unreachable!()
    };
    let V::Inst(sel_and_i) = sel_and else {
        unreachable!()
    };
    assert!(matches!(
        m.insts[sel_or_i as usize].op,
        Op::Bin(Bin::Or, _, _)
    ));
    assert!(matches!(
        m.insts[sel_and_i as usize].op,
        Op::Bin(Bin::And, _, _)
    ));
    // `x2` -> Xor(x, 0xF0).
    let V::Inst(x2_i) = x2 else { unreachable!() };
    assert!(matches!(
        m.insts[x2_i as usize].op,
        Op::Bin(Bin::Xor, a, k) if a == x && m.int_k(k) == Some((32, 0xF0))
    ));
    assert_eq!(run(&m, &[5, 0]), before[0]);
    assert_eq!(run(&m, &[3, 7]), before[1]);
    assert_eq!(run(&m, &[0x7FC0_0000, 0x3F80_0000]), before[2]);
    m.write();
}

#[test]
fn inst_combine_shift_overflow_guard_bfe_bfi_and_cbuffer_known_bits() {
    let Kit {
        mut m, b, writes, ..
    } = kit();
    let i32t = m.int(32);
    let fty = m.func_ty(i32t, vec![i32t, i32t]);
    let load_input = m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
    let cbuf_ty = m.named_struct("dx.types.CBufRet.i32", vec![i32t, i32t, i32t, i32t]);
    let cbuf_fn_ty = m.func_ty(cbuf_ty, vec![i32t, i32t]);
    let cbuf_load = m.function(
        "dx.op.cbufferLoadLegacy.i32",
        cbuf_fn_ty,
        Some(Attr::ReadOnly),
        false,
    );

    let (k0, k1, k2, k3, k4, k8, k16, k20, k24) = (
        m.i32(0),
        m.i32(1),
        m.i32(2),
        m.i32(3),
        m.i32(4),
        m.i32(8),
        m.i32(16),
        m.i32(20),
        m.i32(24),
    );
    let (kff, k7f, kall) = (m.i32(0xFF), m.i32(0x7F), m.i32(u32::MAX));
    let x = m.call(b, load_input, vec![k0, k0]);
    let y = m.call(b, load_input, vec![k1, k0]);

    // 1. Shift reassociation in-bounds: (x << 2) << 3 -> x << 5
    let shl2 = m.bin(b, Bin::Shl, x, k2);
    let shl_ok = m.bin(b, Bin::Shl, shl2, k3);
    // 2. Shift overflow guard: (x << 20) << 20 -> 0 (NEVER x << 40!)
    let shl20 = m.bin(b, Bin::Shl, x, k20);
    let shl_ovf = m.bin(b, Bin::Shl, shl20, k20);
    let lshr20 = m.bin(b, Bin::LShr, x, k20);
    let lshr_ovf = m.bin(b, Bin::LShr, lshr20, k16);
    // 3. Signed bfe: Shl(And(x, 0xFF), 24) -> Shl(x, 24), but 0x7F keeps And.
    let and_ff = m.bin(b, Bin::And, x, kff);
    let bfe_drop = m.bin(b, Bin::Shl, and_ff, k24);
    let and_7f = m.bin(b, Bin::And, x, k7f);
    let bfe_keep = m.bin(b, Bin::Shl, and_7f, k24);
    // 4. v_bfi_b32 equal-arm: Or(And(m, a), And(~m, a)) -> a
    let not_y = m.bin(b, Bin::Xor, y, kall);
    let bfi_l = m.bin(b, Bin::And, y, x);
    let bfi_r = m.bin(b, Bin::And, not_y, x);
    let bfi_eq = m.bin(b, Bin::Or, bfi_l, bfi_r);
    // 5. cbuffer_dword 3-Cmp + 3-Select tree with a = (x << 4) + 8 -> Extract(r, 2)
    let x_shl4 = m.bin(b, Bin::Shl, x, k4);
    let addr = m.bin(b, Bin::Add, x_shl4, k8);
    let ri = m.bin(b, Bin::LShr, addr, k4);
    let r = m.call(b, cbuf_load, vec![k0, ri]);
    let comp_shr = m.bin(b, Bin::LShr, addr, k2);
    let comp = m.bin(b, Bin::And, comp_shr, k3);
    let mut cbuf_val = m.extract(b, r, 0);
    let mut ex2 = cbuf_val;
    for j in 1..4u32 {
        let e = m.extract(b, r, j);
        if j == 2 {
            ex2 = e;
        }
        let jc = m.i32(j);
        let is = m.cmp(b, pred::EQ, comp, jc);
        cbuf_val = m.select(b, is, e, cbuf_val);
    }

    for (slot, v) in [
        shl_ok, shl_ovf, lshr_ovf, bfe_drop, bfe_keep, bfi_eq, cbuf_val,
    ]
    .into_iter()
    .enumerate()
    {
        let at = m.i32(slot as u32);
        m.call(b, writes, vec![at, v]);
    }
    m.terminate(b, Term::Ret);
    m.optimise(ALL);

    let stored: Vec<V> = m.blocks[b]
        .body
        .iter()
        .filter_map(|&i| match &m.insts[i as usize].op {
            Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.bufferStore.i32" => {
                Some(args[1])
            }
            _ => None,
        })
        .collect();
    // No shift may ever have shift amount >= 32.
    for &i in &m.blocks[b].body {
        if let Op::Bin(Bin::Shl | Bin::LShr | Bin::AShr, _, s) = m.insts[i as usize].op
            && let Some((_, k)) = m.int_k(s)
        {
            assert!(k < 32, "shift amount {k} >= width 32 emitted");
        }
    }
    assert!(matches!(
        stored[0],
        V::Inst(i) if matches!(m.insts[i as usize].op, Op::Bin(Bin::Shl, v, s) if v == x && m.int_k(s) == Some((32, 5)))
    ));
    assert_eq!(m.int_k(stored[1]), Some((32, 0)), "(x << 20) << 20 -> 0");
    assert_eq!(m.int_k(stored[2]), Some((32, 0)), "(x >> 20) >> 16 -> 0");
    assert!(matches!(
        stored[3],
        V::Inst(i) if matches!(m.insts[i as usize].op, Op::Bin(Bin::Shl, v, s) if v == x && m.int_k(s) == Some((32, 24)))
    ));
    // bfe_keep must still shift the masked value, not `x`.
    assert!(matches!(
        stored[4],
        V::Inst(i) if matches!(m.insts[i as usize].op, Op::Bin(Bin::Shl, v, _) if v != x)
    ));
    assert_eq!(stored[5], x, "Or(And(m, x), And(~m, x)) -> x");
    assert_eq!(
        stored[6], ex2,
        "cbuffer_dword tree must collapse to Extract(r, 2)"
    );
    let selects = m.blocks[b]
        .body
        .iter()
        .filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..)))
        .count();
    assert_eq!(selects, 0, "all 3 cbuffer_dword selects eliminated");
    m.write();
}

#[test]
fn hard_do_not_touch_invariants_preserved() {
    let Kit {
        mut m, b, writes, ..
    } = kit();
    let i32t = m.int(32);
    let f32t = m.float();
    let i8t = m.int(8);
    let i8p = m.ptr(i8t);
    let handle_ty = m.named_struct("dx.types.Handle", vec![i8p]);
    let fty = m.func_ty(i32t, vec![i32t, i32t]);
    let h_fn_ty = m.func_ty(handle_ty, vec![i32t]);
    let h_use_ty = m.func_ty(i32t, vec![handle_ty]);
    let load_input = m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
    let make_h = m.function(
        "dx.op.createHandleFromHeap",
        h_fn_ty,
        Some(Attr::ReadNone),
        false,
    );
    let use_h = m.function(
        "dx.op.rawBufferLoad.i32",
        h_use_ty,
        Some(Attr::ReadOnly),
        false,
    );

    let (k0, k1, k2) = (m.i32(0), m.i32(1), m.i32(2));
    let (abs_mask, inf_bits) = (m.i32(0x7FFF_FFFF), m.i32(0x7F80_0000));
    let (f_one, f_below_one) = (m.f32(1.0f32.to_bits()), m.f32(0x3F7F_FFFF));
    let tr = m.bool(true);
    let raw = m.call(b, load_input, vec![k0, k0]);
    let f = m.cast(b, Cast::Bitcast, raw, f32t);

    // 1. Integer NaN bitmask: `(bitcast(f) & 0x7FFF_FFFF) > 0x7F80_0000`
    //    must stay integer IUGT (never folded to `fcmp uno`).
    let bits = m.cast(b, Cast::Bitcast, f, i32t);
    let abs = m.bin(b, Bin::And, bits, abs_mask);
    let is_nan = m.cmp(b, pred::IUGT, abs, inf_bits);

    // 2. `fract` select: `over = fcmp oge f, 1.0; select(over, 0x3F7F_FFFF, f)`
    //    must stay `fcmp oge` + `select` (never folded to FMin).
    let over = m.cmp(b, pred::OGE, f, f_one);
    let fract_sel = m.select(b, over, f_below_one, f);

    // 3. `Select` on `"dx.types.Handle"` with inverted condition must not be rewritten.
    let h1 = m.call(b, make_h, vec![k0]);
    let h2 = m.call(b, make_h, vec![k1]);
    let c = m.cmp(b, pred::NE, raw, k0);
    let nc = m.bin(b, Bin::Xor, c, tr);
    let hsel = m.select(b, nc, h1, h2);
    let hval = m.call(b, use_h, vec![hsel]);

    let nan_i = m.cast(b, Cast::ZExt, is_nan, i32t);
    let fr_i = m.cast(b, Cast::Bitcast, fract_sel, i32t);
    m.call(b, writes, vec![k0, nan_i]);
    m.call(b, writes, vec![k1, fr_i]);
    m.call(b, writes, vec![k2, hval]);
    m.terminate(b, Term::Ret);
    m.optimise(ALL);

    let V::Inst(is_nan_i) = is_nan else {
        unreachable!()
    };
    assert!(
        matches!(m.insts[is_nan_i as usize].op, Op::Cmp(pred::IUGT, _, _)),
        "NaN bitmask must remain integer IUGT"
    );
    let V::Inst(fract_i) = fract_sel else {
        unreachable!()
    };
    assert!(
        matches!(m.insts[fract_i as usize].op, Op::Select(..)),
        "fract select must remain Select, never FMin"
    );
    let V::Inst(hsel_i) = hsel else {
        unreachable!()
    };
    assert!(
        matches!(m.insts[hsel_i as usize].op, Op::Select(cond, a, b_) if cond == nc && a == h1 && b_ == h2),
        "Select on dx.types.Handle must not be modified"
    );
    m.write();
}

#[test]
fn facts_does_not_substitute_float_equality_or_irreducible_loop() {
    // 1. Float `OEQ(fx, +0.0)` must NOT replace `fx` with `+0.0` (would lose `-0.0` sign bit).
    let Kit {
        mut m,
        b: b0,
        writes,
        ..
    } = kit();
    let i32t = m.int(32);
    let f32t = m.float();
    let fty = m.func_ty(i32t, vec![i32t, i32t]);
    let load_input = m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
    let k0 = m.i32(0);
    let pos_zero = m.f32(0);
    let then_b = m.new_block();
    let exit_b = m.new_block();

    let raw = m.call(b0, load_input, vec![k0, k0]);
    let fx = m.cast(b0, Cast::Bitcast, raw, f32t);
    let is_zero = m.cmp(b0, pred::OEQ, fx, pos_zero);
    m.terminate(b0, Term::CondBr(is_zero, then_b, exit_b));

    let bits = m.cast(then_b, Cast::Bitcast, fx, i32t);
    m.call(then_b, writes, vec![k0, bits]);
    m.terminate(then_b, Term::Br(exit_b));
    m.terminate(exit_b, Term::Ret);

    let before_neg0 = run(&m, &[0x8000_0000]);
    m.optimise(ALL);
    assert_eq!(
        run(&m, &[0x8000_0000]),
        before_neg0,
        "float OEQ(x, +0.0) must preserve -0.0 sign bit"
    );
    m.write();

    // 2. Irreducible 2-entry loop: neither header has a unique non-dominated pred,
    //    so FACTS must not assume `c == true` inside `h1`.
    let Kit {
        mut m,
        b: b0,
        writes,
        ..
    } = kit();
    let i32t = m.int(32);
    let fty = m.func_ty(i32t, vec![i32t, i32t]);
    let load_input = m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
    let (k0, k1, k2) = (m.i32(0), m.i32(1), m.i32(2));
    let h1 = m.new_block();
    let h2 = m.new_block();
    let exit = m.new_block();

    let x = m.call(b0, load_input, vec![k0, k0]);
    let c = m.cmp(b0, pred::NE, x, k0);
    m.terminate(b0, Term::CondBr(c, h1, h2));

    // h1 is entered from b0 (c=true) AND from h2 (c=false!).
    let cnt1 = m.phi(h1, i32t);
    let sel1 = m.select(h1, c, k1, k2);
    m.call(h1, writes, vec![cnt1, sel1]);
    let next1 = m.bin(h1, Bin::Add, cnt1, k1);
    let go2 = m.cmp(h1, pred::IULT, next1, k2);
    m.terminate(h1, Term::CondBr(go2, h2, exit));

    let cnt2 = m.phi(h2, i32t);
    let next2 = m.bin(h2, Bin::Add, cnt2, k1);
    let go1 = m.cmp(h2, pred::IULT, next2, k2);
    m.terminate(h2, Term::CondBr(go1, h1, exit));

    m.set_phi(cnt1, vec![(k0, b0), (next2, h2)]);
    m.set_phi(cnt2, vec![(k0, b0), (next1, h1)]);
    m.terminate(exit, Term::Ret);

    let before0 = run(&m, &[0]);
    let before1 = run(&m, &[1]);
    m.optimise(ALL);
    assert_eq!(run(&m, &[0]), before0, "irreducible loop entry 0 preserved");
    assert_eq!(run(&m, &[1]), before1, "irreducible loop entry 1 preserved");
    m.write();
}

/// `INST_COMBINE` (`VICTORY_SHADER_OPT` bit 1024) is off by default: the
/// established passes leave a value the combining pass rewrites, and the
/// same module folded with the bit set.
#[test]
fn inst_combine_is_off_by_default() {
    assert_eq!(DEFAULT, 63);
    assert_eq!(DEFAULT & INST_COMBINE, 0);
    assert_eq!(ALL & INST_COMBINE, INST_COMBINE);
    let Kit {
        mut m, b, writes, ..
    } = kit();
    let i32t = m.int(32);
    let fty = m.func_ty(i32t, vec![i32t, i32t]);
    let load_input = m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
    let (zero, one) = (m.i32(0), m.i32(1));
    let x = m.call(b, load_input, vec![zero, zero]);
    // `x - x` is 0: the combining pass says so; the established passes do not.
    let sub = m.bin(b, Bin::Sub, x, x);
    let z = m.cast(b, Cast::ZExt, sub, i32t);
    m.call(b, writes, vec![zero, z]);
    m.terminate(b, Term::Ret);
    let sub_idx = match sub {
        V::Inst(i) => i as usize,
        _ => unreachable!(),
    };
    let before = run(&m, &[7]);
    m.optimise(DEFAULT);
    assert!(
        m.blocks[b].body.contains(&(sub_idx as u32)),
        "the established passes must leave `x - x` alone"
    );
    assert_eq!(run(&m, &[7]), before);
    m.optimise(DEFAULT | INST_COMBINE);
    assert!(
        !m.blocks[b].body.contains(&(sub_idx as u32)),
        "`INST_COMBINE` folds `x - x` away"
    );
    assert!(
        !m.blocks[b]
            .body
            .iter()
            .any(|&i| matches!(m.insts[i as usize].op, Op::Bin(Bin::Sub, ..))),
        "no `Sub` left"
    );
    let _ = one;
    assert_eq!(run(&m, &[7]), before);
    m.write();
}
