//! LDS (`ds_*`) and geometry-shader (`gs_*`) instruction lowering.

use super::*;

/// Whether accesses outside a program's own shared memory are done as the
/// console does them (reads give 0, writes are dropped) — `VICTORY_LDS_BOUNDS=0`
/// takes every address as inside, as before. On by default.
fn lds_bounds_value(value: Option<&str>) -> bool {
    value.is_none_or(|v| v.trim() != "0")
}

pub fn lds_bounds_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| lds_bounds_value(std::env::var("VICTORY_LDS_BOUNDS").ok().as_deref()))
}

/// `VICTORY_LDS_INIT=0` turns the thread-0 constant-LDS setup fix off (for bisecting a
/// water-rendering difference); on by default as the console's tile programs need it.
fn first_thread_init_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_LDS_INIT").ok().is_none_or(|v| v.trim() != "0"))
}


impl<'a> Lower<'a> {
    /// The values of VGPRs `reg..reg + n` as `inst` reads them.
    pub(super) fn vgprs(&mut self, inst: &Inst, op: &Operand, n: u8) -> Result<Vec<V>, Why> {
        let Operand::Vector { reg, .. } = *op else {
            return Err("a vector operand");
        };
        (0..n)
            .map(|k| {
                let v = inst.read(Reg::V(reg + k)).ok_or("an unread operand")?;
                self.i32_of(v)
            })
            .collect()
    }

    /// A geometry program's LDS access ([`GsLower`]): a read of an input
    /// vertex, row `d / 4` and channel `d % 4` at dword `d` of the vertex
    /// (a channel the signature lacks reads 0); or a write of an output
    /// vertex's dword.
    pub(super) fn gs_ds(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Ds { dst, data, offset0, offset1, .. } = &inst.fields else {
            unreachable!()
        };
        let name = inst.name();
        let width = match name.rsplit('_').next() {
            Some("b32") => 1,
            Some("b64") => 2,
            Some("b96") => 3,
            Some("b128") => 4,
            _ => return Err("an LDS access of bytes or halves in a geometry program"),
        };
        let rest = name
            .strip_prefix("ds_read")
            .or_else(|| name.strip_prefix("ds_write"))
            .ok_or("an LDS operation in a geometry program")?;
        // (byte offset, dwords) per element; read2/write2 scale their two
        // offsets by the element size (×64 for st64).
        let elements: Vec<(u32, u32)> = if rest.starts_with('2') {
            let scale = 4 * width * if rest.contains("st64") { 64 } else { 1 };
            vec![(u32::from(*offset0) * scale, width), (u32::from(*offset1) * scale, width)]
        } else {
            vec![(u32::from(*offset0) | u32::from(*offset1) << 8, width)]
        };
        let guard = self.memory_guard(b, i)?;
        let gs = self.gs.as_ref().expect("a geometry program");
        if name.starts_with("ds_read") {
            let &(vertex, add) = gs.reads.get(&(b, i)).ok_or("an LDS read I/O raising did not place")?;
            let Some(Operand::Vector { reg, .. }) = *dst else {
                return Err("an LDS read result");
            };
            let mut n = 0;
            for (off, w) in elements {
                for k in 0..w {
                    let byte = add + off + 4 * k;
                    if !byte.is_multiple_of(4) {
                        return Err("an unaligned geometry input read");
                    }
                    let d = byte / 4;
                    let x = match self.find_input((d / 4) as u8, (d % 4) as u8) {
                        Some((id, col)) if d < 4 * 32 => self.gs_input(id, col, vertex)?,
                        _ => self.s.m.i32(0),
                    };
                    self.write(inst, Reg::V(reg + n), x, guard);
                    n += 1;
                }
            }
            return Ok(());
        }
        let &add = gs.writes.get(&(b, i)).ok_or("an LDS write I/O raising did not place")?;
        let (out, limit) = (gs.out, gs.max_vertices * gs.vertex_dwords);
        let mut stores = Vec::new();
        for (e, (off, w)) in elements.into_iter().enumerate() {
            let vals = self.vgprs(inst, data.get(e).ok_or("an LDS write")?, w as u8)?;
            for (k, x) in vals.into_iter().enumerate() {
                let byte = add + off + 4 * k as u32;
                if !byte.is_multiple_of(4) || byte / 4 >= limit {
                    return Err("a geometry output write past the vertices it may emit");
                }
                stores.push((byte / 4, x));
            }
        }
        let at = self.begin_guarded(guard);
        for (d, x) in stores {
            let index = self.s.m.i32(d);
            let p = self.s.m.element(self.cur, out, index);
            self.s.m.store(self.cur, p, x);
        }
        self.end_guarded(at, &[]);
        Ok(())
    }

    /// Channel `col` of geometry input element `id` at input vertex `vertex`,
    /// as an `i32`.
    pub(super) fn gs_input(&mut self, id: usize, col: u8, vertex: u8) -> Result<V, Why> {
        let e = &mut self.s.inputs[id];
        if e.half {
            return Err("a 16-bit geometry input");
        }
        e.usage |= 1 << col;
        let float = e.comp == 9;
        if !float && !matches!(e.comp, 4 | 5) {
            return Err("a geometry input of another component type");
        }
        let (suffix, ty) = if float { (".f32", self.s.t.f32) } else { (".i32", self.s.t.i32) };
        let entry = self.s.entry;
        let args = [
            self.s.m.i32(id as u32),
            self.s.m.i32(0),
            self.s.m.i8(col),
            self.s.m.i32(u32::from(vertex)),
        ];
        let v = self.s.op(entry, &format!("loadInput{suffix}"), Attr::ReadNone, ty, 4, &args);
        Ok(if float {
            self.s.m.cast(entry, Cast::Bitcast, v, self.s.t.i32)
        } else {
            v
        })
    }

    /// A geometry program's `s_sendmsg`: GS emit stores the next vertex of
    /// the output array as the outputs and emits it, GS cut ends the strip
    /// (both, for emit-cut); GS done and the rest change nothing here.
    pub(super) fn gs_message(&mut self, imm: u16, b: usize, i: usize) -> Result<(), Why> {
        let (msg, op, stream) = (imm & 0xF, imm >> 4 & 3, imm >> 8 & 3);
        if msg == MSG_GS_DONE || msg != MSG_GS || op == 0 {
            return Ok(());
        }
        if stream != 0 {
            return Err("a geometry program's emit to another stream");
        }
        let guard = self.memory_guard(b, i)?;
        let at = self.begin_guarded(guard);
        let stream = self.s.m.i8(0);
        let void = self.s.t.void;
        if op & GS_OP_EMIT != 0 {
            let gs = self.gs.as_ref().expect("a geometry program");
            let (out, count, vd, max) = (gs.out, gs.count, gs.vertex_dwords, gs.max_vertices);
            let c = self.cur;
            let k = self.s.m.load(c, count);
            // Past the vertices the program may emit (the console's ring has
            // no room for them, the host's stage drops them) the reads stay
            // inside the array.
            let n = self.s.m.i32(vd);
            let first = self.s.m.bin(c, Bin::Mul, k, n);
            let clamp_to = self.s.m.i32((max - 1) * vd);
            let in_range = self.s.m.cmp(c, pred::IULT, first, clamp_to);
            let first = self.s.m.select(c, in_range, first, clamp_to);
            for id in 0..self.s.outputs.len() {
                let (row, col0, cols, comp, half) = {
                    let e = &self.s.outputs[id];
                    (e.row, e.col, e.cols, e.comp, e.half)
                };
                let Some(row) = row else {
                    return Err("a geometry output without a register");
                };
                if half {
                    return Err("a 16-bit geometry output");
                }
                for col in 0..cols {
                    let d = row * 4 + u32::from(col0 + col);
                    if d >= vd {
                        return Err("a geometry output past the vertex the stage data sizes");
                    }
                    let c = self.cur;
                    let d = self.s.m.i32(d);
                    let index = self.s.m.bin(c, Bin::Add, first, d);
                    let p = self.s.m.element(c, out, index);
                    let x = self.s.m.load(c, p);
                    let (suffix, x) = match comp {
                        9 => (".f32", self.as_float(x)),
                        4 | 5 => (".i32", x),
                        _ => return Err("a geometry output of another component type"),
                    };
                    self.s.outputs[id].usage |= 1 << col;
                    let args = [self.s.m.i32(id as u32), self.s.m.i32(0), self.s.m.i8(col), x];
                    self.s.op(c, &format!("storeOutput{suffix}"), Attr::NoUnwind, void, 5, &args);
                }
            }
            let c = self.cur;
            self.s.op(c, "emitStream", Attr::NoUnwind, void, 97, &[stream]);
            let one = self.s.m.i32(1);
            let next = self.s.m.bin(c, Bin::Add, k, one);
            self.s.m.store(c, count, next);
        }
        if op & GS_OP_CUT != 0 {
            let c = self.cur;
            self.s.op(c, "cutStream", Attr::NoUnwind, void, 98, &[stream]);
        }
        self.end_guarded(at, &[]);
        Ok(())
    }

    /// LDS (thread-group shared memory) and `ds_swizzle`.
    ///
    /// Before that, [`Lower::first_thread_init`]: thread (0,0) must do a tile's constant LDS
    /// setup, or the water draws dark mosaic slabs (Darner's fix, via LARP 9a42871).
    fn first_thread_init(
        &mut self,
        b: usize,
        i: usize,
        addr: Option<&Operand>,
        data: &[Operand],
        elements: &[(u32, u32)],
    ) -> Option<(V, Vec<(u32, u32)>)> {
        let StageIo::Cs(cs) = &self.x.native.io else {
            return None;
        };
        let p = self.x.p;
        let insts = &p.blocks[b].insts;
        let j = (0..i).rev().find(|&j| insts[j].write(Reg::S(EXEC)).is_some())?;
        let Fields::Valu(cmp) = &insts[j].fields else {
            return None;
        };
        if insts[j].name() != "v_cmpx_eq_u32" {
            return None;
        }
        let place = match cmp.src.as_slice() {
            [Operand::Const(128), Operand::Vector { reg, .. }]
            | [Operand::Vector { reg, .. }, Operand::Const(128)] => insts[j].read(Reg::V(*reg))?,
            _ => return None,
        };
        let input = |v: Value| {
            p.inputs.iter().find(|i| i.1 == v).and_then(|i| match i.0 {
                Reg::V(c @ 0..=2) => Some(c as u8),
                _ => None,
            })
        };
        let mut parts: Vec<u8> = Vec::new();
        let mut open = vec![place];
        while let Some(v) = open.pop() {
            if let Some(c) = input(v) {
                parts.push(c);
                continue;
            }
            let made = p
                .blocks
                .iter()
                .flat_map(|blk| &blk.insts)
                .find(|k| k.writes.iter().any(|w| w.1 == v))?;
            let Fields::Valu(or) = &made.fields else {
                return None;
            };
            if made.name() != "v_or_b32" || or.sdwa.is_some() || or.dpp.is_some() {
                return None;
            }
            for op in &or.src {
                let Operand::Vector { reg, .. } = op else {
                    return None;
                };
                open.push(made.read(Reg::V(*reg))?);
            }
            if parts.len() + open.len() > 3 {
                return None;
            }
        }
        if (0..3u8).any(|c| cs.threads[usize::from(c)] > 1 && !parts.contains(&c)) {
            return None;
        }
        let constant = |op: &Operand| -> Option<u32> {
            let Operand::Vector { reg, .. } = *op else {
                return None;
            };
            let k = (j + 1..i)
                .rev()
                .find(|&k| insts[k].write(Reg::V(reg)).is_some())?;
            let Fields::Valu(mov) = &insts[k].fields else {
                return None;
            };
            if insts[k].name() != "v_mov_b32" || mov.sdwa.is_some() || mov.dpp.is_some() {
                return None;
            }
            match mov.src.as_slice() {
                [Operand::Const(c)] => crate::resource::inline(*c),
                [Operand::Literal(x)] => Some(*x),
                _ => None,
            }
        };
        let at = constant(addr?)?;
        let mut out = Vec::new();
        for (e, &(off, w)) in elements.iter().enumerate() {
            if w != 1 {
                return None;
            }
            let bytes = at.checked_add(off)?;
            if bytes % 4 != 0 || bytes / 4 >= cs.lds_bytes() / 4 {
                return None;
            }
            out.push((bytes, constant(data.get(e)?)?));
        }
        let flat = if self.console_lanes {
            self.s.flags |= flags::WAVE_OPS;
            self.console_thread()
        } else {
            let (e, i32t) = (self.s.entry, self.s.t.i32);
            self.s
                .op(e, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[])
        };
        let (c, zero) = (self.cur, self.s.m.i32(0));
        Some((self.s.m.cmp(c, pred::EQ, flat, zero), out))
    }

    pub(super) fn ds(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Ds {
            dst,
            addr,
            data,
            offset0,
            offset1,
            gds,
        } = &inst.fields
        else {
            unreachable!()
        };
        if *gds {
            return Err("GDS");
        }
        if self.gs.is_some() {
            return self.gs_ds(inst, b, i);
        }
        let name = inst.name();
        // (a shuffle reads other lanes: it is not memory)
        let guard = if name == "ds_swizzle_b32" || name.contains("permute") {
            self.guard(b, i)?
        } else {
            self.memory_guard(b, i)?
        };
        let c = self.cur;
        let offset = u32::from(*offset0) | u32::from(*offset1) << 8;
        let dst_reg = match dst {
            Some(Operand::Vector { reg, .. }) => Some(*reg),
            _ => None,
        };
        if name == "ds_swizzle_b32" {
            // Bit 15 set: each lane of a quad picks a lane of it; else lanes
            // of each group of 32 combine their index with and/or/xor masks.
            let quad = offset & 0x8000 != 0
                || offset & 0x1C == 0x1C && offset & 0x380 == 0 && offset >> 10 & 0x1F < 4;
            // Mesh: host quads are threads 4n..4n+3 of a 1D group, as the
            // console's, so quad-local swizzles read through quad operations.
            let mesh_quad = self.s.mesh.is_some() && quad;
            if !mesh_quad {
                self.cross_lane(quad)?;
            }
            // The source sits in the address field.
            let x = self.vgprs(inst, addr.as_ref().ok_or("a swizzle source")?, 1)?[0];
            let lane = self.lane_index();
            let k = |l: &mut Self, v: u32| l.s.m.i32(v);
            let src = if offset & 0x8000 != 0 {
                let (three, one) = (k(self, 3), k(self, 1));
                let sel = self.s.m.bin(c, Bin::And, lane, three);
                let sh = self.s.m.bin(c, Bin::Shl, sel, one);
                let pattern = k(self, offset & 0xFF);
                let pick = self.s.m.bin(c, Bin::LShr, pattern, sh);
                let pick = self.s.m.bin(c, Bin::And, pick, three);
                let not3 = k(self, !3);
                let base = self.s.m.bin(c, Bin::And, lane, not3);
                self.s.m.bin(c, Bin::Or, base, pick)
            } else {
                let and = k(self, offset & 0x1F | !0x1F);
                let or = k(self, offset >> 5 & 0x1F);
                let xor = k(self, offset >> 10 & 0x1F);
                let t = self.s.m.bin(c, Bin::And, lane, and);
                let t = self.s.m.bin(c, Bin::Or, t, or);
                self.s.m.bin(c, Bin::Xor, t, xor)
            };
            let r = if mesh_quad {
                self.quad_pick(x, src)
            } else if self.helpers_read(quad) {
                let lanes = if offset & 0x8000 != 0 {
                    [0, 1, 2, 3].map(|i| (offset >> (2 * i) & 3) as u8)
                } else {
                    [0, 1, 2, 3].map(|i| ((i & offset | offset >> 5 & 3) ^ offset >> 10 & 3) as u8 & 3)
                };
                if quad_guard_swizzle_on() {
                    self.quad_read_guarded(x, lanes)
                } else {
                    self.quad_read(x, lanes)
                }
            } else {
                self.read_lane(x, src)
            };
            let reg = dst_reg.ok_or("a swizzle result")?;
            self.write(inst, Reg::V(reg), r, guard);
            return Ok(());
        }
        if name == "ds_bpermute_b32" {
            // Backward permute: no LDS is touched. Each lane takes the data
            // register of the lane its address names, (address + offset) / 4
            // within the wave; a source lane outside EXEC gives 0. (
            // the title's checkerboard shadow-mask generators read their
            // neighbours' samples with it; without them every shadowed light
            // was multiplied by an empty mask.)
            // shortcut: a source lane that is not at this instruction on the
            // host (it left through a branch, not a guard) is read as the
            // host gives it; the console reads 0.
            self.cross_lane(false)?;
            if self.exchange.as_ref().is_some_and(|e| !e.1) {
                // a console wave of 64 run as two host waves: the lane named
                // may be in the other one
                return Err("a lane permute across two host waves");
            }
            let at = self.vgprs(inst, addr.as_ref().ok_or("a permute address")?, 1)?[0];
            let x = self.vgprs(inst, data.first().ok_or("a permute source")?, 1)?[0];
            let o = self.s.m.i32(offset);
            let at = self.s.m.bin(c, Bin::Add, at, o);
            let two = self.s.m.i32(2);
            let src = self.s.m.bin(c, Bin::LShr, at, two);
            let last = self.s.m.i32(self.wave() - 1);
            let src = self.s.m.bin(c, Bin::And, src, last);
            let x = match guard {
                Some(g) => {
                    let z = self.s.m.i32(0);
                    self.s.m.select(c, g, x, z)
                }
                None => x,
            };
            let r = self.read_lane(x, src);
            let reg = dst_reg.ok_or("a permute result")?;
            self.write(inst, Reg::V(reg), r, guard);
            return Ok(());
        }
        if self.s.lds_dwords == 0 {
            return Err("LDS the program does not allocate");
        }
        let a = self.vgprs(inst, addr.as_ref().ok_or("an LDS address")?, 1)?[0];
        // shortcut: LDS addresses are taken as dword-aligned.
        // Outside the program's shared memory the console reads 0 and drops
        // writes; group-shared memory of the host is undefined there (and
        // behind the program's dwords lie ours). So: the dword's place, and
        // whether it is inside (`None`: not asked; taken as inside, as before
        // `VICTORY_LDS_BOUNDS`). A place outside is given as the last dword
        // inside: reads of it are replaced by 0, writes left out.
        let limit = if lds_bounds_on() { self.s.title_lds_dwords } else { 0 };
        let dword = |l: &mut Self, bytes: u32| -> (V, Option<V>) {
            let c = l.cur;
            let o = l.s.m.i32(bytes);
            let at = l.s.m.bin(c, Bin::Add, a, o);
            let two = l.s.m.i32(2);
            let index = l.s.m.bin(c, Bin::LShr, at, two);
            let lds = l.s.lds();
            if limit == 0 {
                return (l.s.m.element(c, lds, index), None);
            }
            let end = l.s.m.i32(limit);
            let inside = l.s.m.cmp(c, pred::IULT, index, end);
            let last = l.s.m.i32(limit - 1);
            let index = l.s.m.select(c, inside, index, last);
            (l.s.m.element(c, lds, index), Some(inside))
        };
        // (a guard and "inside" together; what a read gives outside)
        let both = |l: &mut Self, guard: Option<V>, inside: Option<V>| -> Option<V> {
            match (guard, inside) {
                (Some(g), Some(i)) => Some(l.s.m.bin(l.cur, Bin::And, g, i)),
                (g, None) => g,
                (None, i) => i,
            }
        };
        let read = |l: &mut Self, x: V, inside: Option<V>| -> V {
            match inside {
                Some(i) => {
                    let zero = l.s.m.i32(0);
                    l.s.m.select(l.cur, i, x, zero)
                }
                None => x,
            }
        };
        let width = |n: &str| match n.rsplit('_').next() {
            Some("b64") => 2,
            Some("b96") => 3,
            Some("b128") => 4,
            _ => 1,
        };
        // (byte offset, dwords) per element; read2/write2 scale their two
        // offsets by the element size (×64 for st64).
        let pair = |n: &str| -> Vec<(u32, u32)> {
            let w = width(n);
            let scale = 4 * w * if n.contains("st64") { 64 } else { 1 };
            vec![
                (u32::from(*offset0) * scale, w),
                (u32::from(*offset1) * scale, w),
            ]
        };
        // Bytes and halves: the dword holding them, and their bit position
        // in it (naturally aligned, so they never straddle dwords).
        // `_d16` reads fill a register's low half (`_d16_hi` its high half)
        // and keep the other; `_d16_hi` writes take the data's high half.
        let base = name.trim_end_matches("_hi").trim_end_matches("_d16");
        let sub = match base {
            "ds_read_u8" | "ds_read_i8" | "ds_write_b8" => Some(8u32),
            "ds_read_u16" | "ds_read_i16" | "ds_write_b16" => Some(16),
            _ => None,
        };
        let sub = sub.filter(|_| {
            base == name
                || name.ends_with("_d16") && base.starts_with("ds_read")
                || name.ends_with("_d16_hi")
        });
        if let Some(bits) = sub {
            let (p, inside) = dword(self, offset);
            let o = self.s.m.i32(offset);
            let at = self.s.m.bin(c, Bin::Add, a, o);
            let three = self.s.m.i32(3);
            let byte = self.s.m.bin(c, Bin::And, at, three);
            let sh = self.s.m.bin(c, Bin::Shl, byte, three);
            let mask = self.s.m.i32((1u32 << bits) - 1);
            if name.starts_with("ds_read") {
                let reg = dst_reg.ok_or("an LDS read result")?;
                let w = self.s.m.load(c, p);
                let w = read(self, w, inside);
                let x = self.s.m.bin(c, Bin::LShr, w, sh);
                let x = if base.contains("_i") {
                    let k = self.s.m.i32(32 - bits);
                    let x = self.s.m.bin(c, Bin::Shl, x, k);
                    self.s.m.bin(c, Bin::AShr, x, k)
                } else {
                    self.s.m.bin(c, Bin::And, x, mask)
                };
                let x = if base == name {
                    x
                } else {
                    let old = match inst.read(Reg::V(reg)) {
                        Some(v) => self.i32_of(v)?,
                        None => self.s.m.i32(0),
                    };
                    let half = self.s.m.i32(0xFFFF);
                    let x = self.s.m.bin(c, Bin::And, x, half);
                    let (x, keep) = if name.ends_with("_hi") {
                        let k16 = self.s.m.i32(16);
                        (self.s.m.bin(c, Bin::Shl, x, k16), half)
                    } else {
                        (x, self.s.m.i32(0xFFFF_0000))
                    };
                    let old = self.s.m.bin(c, Bin::And, old, keep);
                    self.s.m.bin(c, Bin::Or, old, x)
                };
                self.write(inst, Reg::V(reg), x, guard);
            } else {
                // Clear, then set: two atomics, so lanes writing other
                // bytes of the dword keep theirs.
                let mut x = self.vgprs(inst, data.first().ok_or("an LDS write")?, 1)?[0];
                if name != base {
                    // The data's high half.
                    let k16 = self.s.m.i32(16);
                    x = self.s.m.bin(c, Bin::LShr, x, k16);
                }
                let x = self.s.m.bin(c, Bin::And, x, mask);
                let x = self.s.m.bin(c, Bin::Shl, x, sh);
                let m = self.s.m.bin(c, Bin::Shl, mask, sh);
                let ones = self.s.m.i32(u32::MAX);
                let keep = self.s.m.bin(c, Bin::Xor, m, ones);
                use super::super::bitcode::Rmw;
                let guard = both(self, guard, inside);
                let at = self.begin_guarded(guard);
                self.s.m.atomic(self.cur, Rmw::And, p, keep);
                self.s.m.atomic(self.cur, Rmw::Or, p, x);
                self.end_guarded(at, &[]);
            }
            return Ok(());
        }
        if let Some(rest) = name.strip_prefix("ds_read") {
            let elements = if rest.starts_with('2') {
                pair(name)
            } else if matches!(rest, "_b32" | "_b64" | "_b96" | "_b128") {
                vec![(offset, width(name))]
            } else {
                return Err("an LDS read of bytes or halves");
            };
            let reg = dst_reg.ok_or("an LDS read result")?;
            let mut n = 0;
            for (off, w) in elements {
                for k in 0..w {
                    let (p, inside) = dword(self, off + 4 * k);
                    let x = self.s.m.load(self.cur, p);
                    let x = read(self, x, inside);
                    self.write(inst, Reg::V(reg + n), x, guard);
                    n += 1;
                }
            }
            return Ok(());
        }
        if let Some(rest) = name.strip_prefix("ds_write") {
            let elements = if rest.starts_with('2') {
                pair(name)
            } else if matches!(rest, "_b32" | "_b64" | "_b96" | "_b128") {
                vec![(offset, width(name))]
            } else {
                return Err("an LDS write of bytes or halves");
            };
            if first_thread_init_on()
                && let Some((first, constants)) =
                    self.first_thread_init(b, i, addr.as_ref(), data, &elements)
            {
                let at = self.begin_guarded(Some(first));
                for (bytes, value) in constants {
                    let index = self.s.m.i32(bytes / 4);
                    let value = self.s.m.i32(value);
                    let lds = self.s.lds();
                    let ptr = self.s.m.element(self.cur, lds, index);
                    self.s.m.store(self.cur, ptr, value);
                }
                self.end_guarded(at, &[]);
                return Ok(());
            }
            let mut stores = Vec::new();
            for (e, (off, w)) in elements.into_iter().enumerate() {
                let vals = self.vgprs(inst, data.get(e).ok_or("an LDS write")?, w as u8)?;
                for (k, x) in vals.into_iter().enumerate() {
                    stores.push((off + 4 * k as u32, x));
                }
            }
            let at = self.begin_guarded(guard);
            for (off, x) in stores {
                let (p, inside) = dword(self, off);
                let here = both(self, None, inside);
                let at = self.begin_guarded(here);
                self.s.m.store(self.cur, p, x);
                self.end_guarded(at, &[]);
            }
            self.end_guarded(at, &[]);
            return Ok(());
        }
        // Atomics: the old value returns with `_rtn`.
        let op = name
            .strip_prefix("ds_")
            .map(|n| n.replace("_rtn", ""))
            .ok_or("an LDS operation")?;
        use super::super::bitcode::Rmw;
        let rmw = match op.as_str() {
            "add_u32" => Some(Rmw::Add),
            "sub_u32" => Some(Rmw::Sub),
            "and_b32" => Some(Rmw::And),
            "or_b32" => Some(Rmw::Or),
            "xor_b32" => Some(Rmw::Xor),
            "min_i32" => Some(Rmw::Min),
            "max_i32" => Some(Rmw::Max),
            "min_u32" => Some(Rmw::UMin),
            "max_u32" => Some(Rmw::UMax),
            "wrxchg_b32" => Some(Rmw::Xchg),
            "cmpst_b32" | "max_f32" | "min_f32" => None,
            _ => return Err("an LDS operation"),
        };
        let v0 = self.vgprs(inst, data.first().ok_or("an LDS atomic")?, 1)?[0];
        let v1 = match data.get(1) {
            Some(d) => Some(self.vgprs(inst, d, 1)?[0]),
            None => None,
        };
        let old_reg = dst_reg.and_then(|r| inst.read(Reg::V(r)).map(|v| (r, v)));
        let outside = match old_reg {
            Some((_, v)) => self.i32_of(v).unwrap_or(self.s.m.i32(0)),
            None => self.s.m.i32(0),
        };
        let (p, inside) = dword(self, offset);
        // (outside the memory nothing is done; a lane that runs gets 0 back,
        // as a read does)
        let outside = match inside {
            Some(i) => {
                let zero = self.s.m.i32(0);
                let missed = match guard {
                    Some(g) => self.s.m.select(self.cur, g, zero, outside),
                    None => zero,
                };
                self.s.m.select(self.cur, i, outside, missed)
            }
            None => outside,
        };
        let guard = both(self, guard, inside);
        if let Some(max) = match op.as_str() {
            "max_f32" => Some(true),
            "min_f32" => Some(false),
            _ => None,
        } {
            let at = self.begin_guarded(guard);
            let r = self.lds_float_min_max(p, v0, max);
            let r = self.end_guarded(at, &[(r, outside)])[0];
            if let Some(reg) = dst_reg {
                self.write(inst, Reg::V(reg), r, None);
            }
            return Ok(());
        }
        let at = self.begin_guarded(guard);
        let r = match rmw {
            Some(op) => self.s.m.atomic(self.cur, op, p, v0),
            // Compare with data0, store data1.
            None => self
                .s
                .m
                .cmpxchg(self.cur, p, v0, v1.ok_or("an LDS compare")?),
        };
        let r = self.end_guarded(at, &[(r, outside)])[0];
        if let Some(reg) = dst_reg {
            self.write(inst, Reg::V(reg), r, None);
        }
        Ok(())
    }

    /// `ds_max_f32` (`max`) or `ds_min_f32` on the LDS dword at `p` with
    /// the float bits `data`; the old bits return.
    ///
    /// DXIL has no float atomics on group-shared memory, so this is a
    /// compare-exchange loop around [`Lower::lds_float_pick`], which gives
    /// what RDNA2 writes (measured on gfx1036, reported on the pull
    /// request): an sNaN, data first, then memory, is written quieted;
    /// otherwise a NaN loses to a number (two quiet NaNs give the data);
    /// numbers compare as floats with -0 below +0.
    // shortcut: f32 denormals compare as kept; with the console's MODE
    // flushing them they would order as ±0 first (MODE is not modelled).
    pub(super) fn lds_float_min_max(&mut self, p: V, data: V, max: bool) -> V {
        let pre = self.cur;
        let init = self.s.m.load(pre, p);
        let (lp, exit) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(pre, Term::Br(lp));
        let i32t = self.s.t.i32;
        let old = self.s.m.phi(lp, i32t);
        self.cur = lp;
        let new = self.lds_float_pick(old, data, max);
        let prev = self.s.m.cmpxchg(lp, p, old, new);
        let done = self.s.m.cmp(lp, pred::EQ, prev, old);
        self.s.m.set_phi(old, vec![(init, pre), (prev, lp)]);
        self.s.m.terminate(lp, Term::CondBr(done, exit, lp));
        self.cur = exit;
        old
    }

    /// What `ds_max_f32` (`max`) or `ds_min_f32` writes over the dword
    /// `mem` with `data` (float bits; see [`Lower::lds_float_min_max`]).
    pub(super) fn lds_float_pick(&mut self, mem: V, data: V, max: bool) -> V {
        let c = self.cur;
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        let (abs_mask, inf, quiet, zero) = (
            k(self, 0x7FFF_FFFF),
            k(self, 0x7F80_0000),
            k(self, 0x40_0000),
            k(self, 0),
        );
        let nan = |l: &mut Self, x: V| {
            let m = l.s.m.bin(c, Bin::And, x, abs_mask);
            l.s.m.cmp(c, pred::IUGT, m, inf)
        };
        let snan = |l: &mut Self, x: V| {
            let n = nan(l, x);
            let q = l.s.m.bin(c, Bin::And, x, quiet);
            let sig = l.s.m.cmp(c, pred::EQ, q, zero);
            l.s.m.bin(c, Bin::And, n, sig)
        };
        // A total order of the numbers as signed integers, -0 below +0:
        // negative floats' magnitude bits reversed.
        let key = |l: &mut Self, x: V| {
            let k31 = l.s.m.i32(31);
            let sign = l.s.m.bin(c, Bin::AShr, x, k31);
            let flip = l.s.m.bin(c, Bin::And, sign, abs_mask);
            l.s.m.bin(c, Bin::Xor, x, flip)
        };
        let (dk, mk) = (key(self, data), key(self, mem));
        let take = self
            .s
            .m
            .cmp(c, if max { pred::SGT } else { pred::SLT }, dk, mk);
        let r = self.s.m.select(c, take, data, mem);
        let (dn, mn) = (nan(self, data), nan(self, mem));
        // One NaN: the number; two quiet NaNs: the data.
        let r = self.s.m.select(c, mn, data, r);
        let both = self.s.m.bin(c, Bin::And, dn, mn);
        let only_data = {
            let t = self.s.m.bool(true);
            let not_both = self.s.m.bin(c, Bin::Xor, both, t);
            self.s.m.bin(c, Bin::And, dn, not_both)
        };
        let r = self.s.m.select(c, only_data, mem, r);
        // Signalling NaNs win, quieted: the data's first.
        let qm = self.s.m.bin(c, Bin::Or, mem, quiet);
        let sm = snan(self, mem);
        let r = self.s.m.select(c, sm, qm, r);
        let qd = self.s.m.bin(c, Bin::Or, data, quiet);
        let sd = snan(self, data);
        self.s.m.select(c, sd, qd, r)
    }

    // ---- instructions ----
    // ---- instructions ----

}

#[cfg(test)]
mod bounds_tests {
    use super::lds_bounds_value;

    #[test]
    fn bounds_are_on_unless_told_otherwise() {
        assert!(lds_bounds_value(None));
        assert!(lds_bounds_value(Some("1")));
        assert!(lds_bounds_value(Some(" yes ")));
        assert!(!lds_bounds_value(Some("0")));
        assert!(!lds_bounds_value(Some(" 0 ")));
    }
}

