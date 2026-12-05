//! The console's ray-tracing node test, `image_bvh_intersect_ray` and
//! `image_bvh64_intersect_ray`, as inline DXIL: the host has no instruction
//! that tests one ray against one node of the title's own structures.
//!
//! [`crate::bvh`] says what the instruction computes and is the reference:
//! the code made here does the same float operations in the same order
//! (DXIL float operations carry no fast-math flags, so the host may not
//! reorder or fuse them), and the tests in `intersect_tests.rs` run it on
//! the card against the reference.
//!
//! The title's nodes are in title memory, named by address: they are read
//! through the host's copies of title memory ([`Lower::memory`]), one look
//! in its directory per node (two for a 128-byte box node).
//!
//! Shape of the code, under the instruction's lane guard:
//!
//! ```text
//! kind = pointer & 7
//! box (4, 5):  4 child pointers; 24 box floats (kind 5) or 24 halves widened (kind 4);
//!              four slab tests; the sorting network
//! triangle (0-3): the id dword, three vertices at the bytes it names; the watertight test
//! other (6, 7): a triangle miss
//! ```
//!
//! Each lane reads only the dwords its node's kind needs: 28 for a 32-bit
//! box node, 16 for a 16-bit one, 10 for a triangle.

use super::{Attr, Bin, Fields, Inst, Lower, Operand, Reg, Term, V, Why, flags, pred};
use victory_dxil::bitcode::{Cast, Tag};
use crate::bvh;
use crate::resource::BvhNodes;

#[cfg(test)]
thread_local! {
    /// The tests' stand-in for title memory ([`Lower::bvh_memory`]): a
    /// heap slot holding a raw buffer, and the title address of its first
    /// byte. (The card tests have no host to keep copies of title memory
    /// and their directory.)
    pub(in crate::emit) static TEST_MEMORY: std::cell::Cell<Option<(u32, u64)>> =
        const { std::cell::Cell::new(None) };
}

/// Where the instruction's node is.
#[derive(Clone, Copy)]
enum NodeAt {
    /// At this byte of a raw buffer of the host.
    Buffer { handle: V, byte: V },
    /// In title memory: the copy's raw view, the byte in it, the node's title
    /// address, and whether its page had a copy.
    Memory { handle: V, byte: V, low: V, high: V, mapped: V },
}

/// The ray operands, as floats.
struct Ray {
    extent: V,
    origin: [V; 3],
    direction: [V; 3],
    inverse: [V; 3],
}

impl<'a> Lower<'a> {
    /// `image_bvh_intersect_ray` and `image_bvh64_intersect_ray`.
    pub(super) fn bvh(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Image {
            data,
            addr,
            rsrc,
            dmask,
            a16,
            d16,
            tfe,
            lwe,
            ..
        } = &inst.fields
        else {
            unreachable!()
        };
        if *a16 || *d16 || *tfe || *lwe || *dmask != 0xf {
            return Err("a ray-tracing node test with 16-bit operands or a partial result");
        }
        let wide = inst.name() == "image_bvh64_intersect_ray";
        // Operand VGPRs in order: the node pointer (two dwords in the
        // 64-bit form), the ray's extent, origin, direction and inverse
        // direction.
        let mut regs = Vec::new();
        for a in addr {
            if let Operand::Vector { reg, dwords } = *a {
                regs.extend((0..dwords).map(|k| reg + k));
            }
        }
        if regs.len() != if wide { 12 } else { 11 } {
            return Err("a ray-tracing node test's operands");
        }
        let Operand::Vector { reg: dst, .. } = *data else {
            return Err("a ray-tracing node test's result");
        };
        let site = (b, i);
        let nodes = self
            .x
            .res
            .bvh
            .iter()
            .find(|n| n.0 == site)
            .map(|n| n.1)
            .ok_or("an untracked ray-tracing structure")?;
        let (sort, barycentrics) = match nodes {
            BvhNodes::Resource => (true, true),
            BvhNodes::Memory { word1, word3 } => (
                word1 & bvh::BOX_SORT != 0,
                word3 & bvh::RETURN_BARYCENTRICS != 0,
            ),
        };
        if !barycentrics {
            // Mode 0 returns a triangle id and a hit status in the last two
            // dwords; no program of the title asks for it.
            return Err("a ray-tracing structure that returns triangle ids");
        }
        let guard = self.guard(b, i)?;
        let mut x = Vec::with_capacity(regs.len());
        for &r in &regs {
            let v = inst.read(Reg::V(r)).ok_or("an unread operand")?;
            x.push(self.i32_of(v)?);
        }
        let pointer = x[0];
        let pointer_high = wide.then(|| x[1]);
        let f: Vec<V> = x[1 + usize::from(wide)..]
            .iter()
            .map(|&v| self.as_float(v))
            .collect();
        let ray = Ray {
            extent: f[0],
            origin: [f[1], f[2], f[3]],
            direction: [f[4], f[5], f[6]],
            inverse: [f[7], f[8], f[9]],
        };
        let c = self.cur;
        let resource_node = match nodes {
            BvhNodes::Resource => {
                let src = self
                    .descriptors
                    .get(&(site, false))
                    .copied()
                    .ok_or("an untracked ray-tracing structure")?;
                let handle = self.handle(site, src, false, (11, 0))?;
                // (pointer >> 3) << 6 from the buffer's start.
                let (kind_bits, k3) = (self.s.m.i32(!7), self.s.m.i32(3));
                let byte = self.s.m.bin(c, Bin::And, pointer, kind_bits);
                let byte = self.s.m.bin(c, Bin::Shl, byte, k3);
                Some(NodeAt::Buffer { handle, byte })
            }
            BvhNodes::Memory { .. } => None,
        };
        let memory_words = match nodes {
            BvhNodes::Memory { .. } => {
                let Operand::Scalar { code, .. } = *rsrc else {
                    return Err("a ray-tracing structure descriptor not in SGPRs");
                };
                let mut words = [pointer; 2];
                for (k, w) in words.iter_mut().enumerate() {
                    let v = inst
                        .read(Reg::S(code + k as u8))
                        .ok_or("an unread operand")?;
                    *w = self.i32_of(v)?;
                }
                let hw_op = super::host_hw_bvh();
                if hw_op != 0 {
                    let (low, high) = self.bvh_address(words[0], words[1], pointer, pointer_high);
                    let ray_bits = &x[1 + usize::from(wide)..];
                    let results = self.bvh_hw(
                        low, high, pointer, ray_bits, &ray, sort, guard, hw_op,
                    );
                    for (k, &r) in results.iter().enumerate() {
                        self.write(inst, Reg::V(dst + k as u8), r, guard);
                    }
                    return Ok(());
                }
                Some(words)
            }
            BvhNodes::Resource => None,
        };
        let zero = self.s.m.i32(0);
        let gate = self.begin_guarded(guard);
        let head = self.cur;
        let (k4, k6, k7) = (self.s.m.i32(4), self.s.m.i32(6), self.s.m.i32(7));
        let kind = self.s.m.bin(head, Bin::And, pointer, k7);
        let valid = self.s.m.cmp(head, pred::IULT, kind, k6);
        let (valid_block, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s
            .m
            .terminate(head, Term::CondBr(valid, valid_block, join));
        self.cur = valid_block;
        // Directory lookup runs inside both the lane guard and `kind < 6`, so
        // finished/inactive lanes and kind 6/7 misses never touch the directory
        // or widen the non-uniform descriptor waterfall.
        let at = match (resource_node, memory_words) {
            (Some(node), None) => node,
            (None, Some(words)) => {
                let (low, high) = self.bvh_address(words[0], words[1], pointer, pointer_high);
                // One look for the node's copy, before the box/triangle branch:
                // a node is 64 bytes on 64, so its first half lies in one
                // 64 KiB page whatever its kind.
                self.bvh_memory(low, high, None)
            }
            _ => unreachable!(),
        };
        // Both box nodes (kinds 4, 5) and triangle nodes (kinds 0..=3) consume
        // bytes 0..63 (one 64-byte cache line): load all 16 dwords once before
        // diverging on `is_box` so mixed box+triangle waves coalesce their node
        // fetch and triangle leaves never stall on a dependent `id -> vertex`
        // load or re-enter the non-uniform descriptor waterfall.
        let first_all = self.bvh_node_words(at, None, 0, 16);
        let branch_block = self.cur;
        let is_box = self.s.m.cmp(branch_block, pred::IUGE, kind, k4);
        let (box_block, triangle_block) = (self.s.m.new_block(), self.s.m.new_block());
        self.s
            .m
            .terminate(branch_block, Term::CondBr(is_box, box_block, triangle_block));
        self.cur = box_block;
        let boxes = self.bvh_boxes(at, &first_all, kind, &ray, sort);
        let box_end = self.cur;
        self.s.m.terminate(box_end, Term::Br(join));
        self.cur = triangle_block;
        let triangle = self.bvh_triangle(&first_all, kind, &ray);
        let triangle_end = self.cur;
        self.s.m.terminate(triangle_end, Term::Br(join));
        self.cur = join;
        // Kinds 6 and 7 (an instance, a procedural primitive): not known
        // what the console returns; the title's programs do not read it.
        let other = bvh::MISS.map(|f| self.s.m.i32(f.to_bits()));
        let i32t = self.s.t.i32;
        let mut results = Vec::with_capacity(4);
        for k in 0..4 {
            let phi = self.s.m.phi(join, i32t);
            self.s.m.set_phi(
                phi,
                vec![
                    (boxes[k], box_end),
                    (triangle[k], triangle_end),
                    (other[k], head),
                ],
            );
            results.push((phi, zero));
        }
        let results = self.end_guarded(gate, &results);
        for (k, &r) in results.iter().enumerate() {
            self.write(inst, Reg::V(dst + k as u8), r, guard);
        }
        Ok(())
    }

    /// Hardware BVH ray-node intersection via AMD D3D12 shader intrinsics
    /// (`AmdExtD3DShaderIntrinsics_IntersectBvhNode`, opcode `0x22`).
    ///
    /// Translates the guest 64-bit node address to a 64-bit host GPU VA via a
    /// per-lane 1-entry 64 KiB page-VA cache backed by `SLOT_MEMORY_VAS`. Bit 0
    /// of `va_lo` (`NEXT_PAGE_CONTIGUOUS`) lets contiguous straddling 128-byte
    /// `BOX32` nodes stay on the hardware path; unmapped nodes record a fault
    /// in `SLOT_FAULTS` and return `NONE`/`MISS` directly; only non-contiguous
    /// straddling `BOX32` nodes fall back to software [`Self::bvh_boxes`].
    #[allow(clippy::too_many_arguments)]
    fn bvh_hw(
        &mut self,
        low: V,
        high: V,
        pointer: V,
        ray_bits: &[V],
        ray: &Ray,
        sort: bool,
        guard: Option<V>,
        opcode: u8,
    ) -> Vec<V> {
        use super::super::shader::{MEMORY_PAGES, SLOT_MEMORY_VAS};

        let zero = self.s.m.i32(0);
        let one = self.s.m.i32(1);
        let two = self.s.m.i32(2);
        let i32t = self.s.t.i32;
        let gate = self.begin_guarded(guard);
        let head = self.cur;
        let (k3, k4, k5, k6, k7) = (
            self.s.m.i32(3),
            self.s.m.i32(4),
            self.s.m.i32(5),
            self.s.m.i32(6),
            self.s.m.i32(7),
        );
        let kind = self.s.m.bin(head, Bin::And, pointer, k7);
        let is_valid = self.s.m.cmp(head, pred::IULT, kind, k6);
        let lookup_block = self.s.m.new_block();
        let hw_block = self.s.m.new_block();
        let slow_block = self.s.m.new_block();
        let fault_block = self.s.m.new_block();
        let straddle_box32_block = self.s.m.new_block();
        let join = self.s.m.new_block();
        self.s
            .m
            .terminate(head, Term::CondBr(is_valid, lookup_block, join));

        // Look up the 64-bit host GPU VA for this 64 KiB guest page, checking
        // the per-lane 1-entry cache first when `bvh_va_cache_on()` is enabled.
        self.cur = lookup_block;
        let lc = lookup_block;
        let (k16, k8) = (self.s.m.i32(16), self.s.m.i32(0xFF));
        let page_lo = self.s.m.bin(lc, Bin::LShr, low, k16);
        let page_hi = self.s.m.bin(lc, Bin::And, high, k8);
        let page_hi = self.s.m.bin(lc, Bin::Shl, page_hi, k16);
        let page = self.s.m.bin(lc, Bin::Or, page_lo, page_hi);
        let last = self.s.m.i32(MEMORY_PAGES - 1);
        let page = self
            .s
            .op(lc, "binary.i32", Attr::ReadNone, i32t, 40, &[page, last]);
        self.s.m.tag(page, Tag::Clamp);
        let (iu, both, align) = (
            self.s.m.undef(i32t),
            self.s.m.i8(3),
            self.s.m.i32(4),
        );

        let (cc, va_lo, va_hi) = if super::bvh_va_cache_on() {
            let cache_hit_block = self.s.m.new_block();
            let cache_miss_block = self.s.m.new_block();
            let check_block = self.s.m.new_block();
            let cache = self.s.bvh_va_cache();
            let p_page = self.s.m.element(lc, cache, zero);
            let cached_page = self.s.m.load(lc, p_page);
            let cache_hit = self.s.m.cmp(lc, pred::EQ, page, cached_page);
            self.s
                .m
                .terminate(lc, Term::CondBr(cache_hit, cache_hit_block, cache_miss_block));

            self.cur = cache_hit_block;
            let hit_p_lo = self.s.m.element(cache_hit_block, cache, one);
            let hit_p_hi = self.s.m.element(cache_hit_block, cache, two);
            let hit_va_lo = self.s.m.load(cache_hit_block, hit_p_lo);
            let hit_va_hi = self.s.m.load(cache_hit_block, hit_p_hi);
            self.s.m.terminate(cache_hit_block, Term::Br(check_block));

            self.cur = cache_miss_block;
            let vas = self.s.root_srv_handle(SLOT_MEMORY_VAS);
            let va_off = self.s.m.bin(cache_miss_block, Bin::Shl, page, k3);
            let loaded = self.s.op(
                cache_miss_block,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                self.s.t.res_ret,
                139,
                &[vas, va_off, iu, both, align],
            );
            if let V::Inst(id) = loaded {
                self.s.m.pure_reads.insert(id);
            }
            let f_lo = self.s.m.extract(cache_miss_block, loaded, 0);
            let miss_va_lo = self.as_int(f_lo);
            let f_hi = self.s.m.extract(cache_miss_block, loaded, 1);
            let miss_va_hi = self.as_int(f_hi);
            let miss_p_page = self.s.m.element(cache_miss_block, cache, zero);
            self.s.m.store(cache_miss_block, miss_p_page, page);
            let miss_p_lo = self.s.m.element(cache_miss_block, cache, one);
            self.s.m.store(cache_miss_block, miss_p_lo, miss_va_lo);
            let miss_p_hi = self.s.m.element(cache_miss_block, cache, two);
            self.s.m.store(cache_miss_block, miss_p_hi, miss_va_hi);
            self.s.m.terminate(cache_miss_block, Term::Br(check_block));

            self.cur = check_block;
            let va_lo = self.s.m.phi(check_block, i32t);
            self.s.m.set_phi(
                va_lo,
                vec![(hit_va_lo, cache_hit_block), (miss_va_lo, cache_miss_block)],
            );
            let va_hi = self.s.m.phi(check_block, i32t);
            self.s.m.set_phi(
                va_hi,
                vec![(hit_va_hi, cache_hit_block), (miss_va_hi, cache_miss_block)],
            );
            (check_block, va_lo, va_hi)
        } else {
            let vas = self.s.root_srv_handle(SLOT_MEMORY_VAS);
            let va_off = self.s.m.bin(lc, Bin::Shl, page, k3);
            let loaded = self.s.op(
                lc,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                self.s.t.res_ret,
                139,
                &[vas, va_off, iu, both, align],
            );
            if let V::Inst(id) = loaded {
                self.s.m.pure_reads.insert(id);
            }
            let f_lo = self.s.m.extract(lc, loaded, 0);
            let va_lo = self.as_int(f_lo);
            let f_hi = self.s.m.extract(lc, loaded, 1);
            let va_hi = self.as_int(f_hi);
            (lc, va_lo, va_hi)
        };

        let mask16 = self.s.m.i32(0xFFFF);
        let within = self.s.m.bin(cc, Bin::And, low, mask16);
        let max_hi = self.s.m.i32(MEMORY_PAGES >> 16);
        let in_dir = self.s.m.cmp(cc, pred::IULT, high, max_hi);
        let not1 = self.s.m.i32(!1u32);
        let va_lo_addr = self.s.m.bin(cc, Bin::And, va_lo, not1);
        let next_bit = self.s.m.bin(cc, Bin::And, va_lo, one);
        let next_contig = self.s.m.cmp(cc, pred::NE, next_bit, zero);
        let va_or = self.s.m.bin(cc, Bin::Or, va_lo_addr, va_hi);
        let mapped = self.s.m.cmp(cc, pred::NE, va_or, zero);
        let is_box32 = self.s.m.cmp(cc, pred::EQ, kind, k5);
        let btrue = self.s.m.bool(true);
        let not_contig = self.s.m.bin(cc, Bin::Xor, next_contig, btrue);
        let need_box32_fit = self.s.m.bin(cc, Bin::And, is_box32, not_contig);
        let last_slot = self.s.m.i32(0xFFC0);
        let at_end = self.s.m.cmp(cc, pred::EQ, within, last_slot);
        let straddles = self.s.m.bin(cc, Bin::And, need_box32_fit, at_end);
        let fits_in_page = self.s.m.bin(cc, Bin::Xor, straddles, btrue);
        let ok0 = self.s.m.bin(cc, Bin::And, mapped, in_dir);
        let use_hw = self.s.m.bin(cc, Bin::And, ok0, fits_in_page);
        self.s
            .m
            .terminate(cc, Term::CondBr(use_hw, hw_block, slow_block));

        // Hardware BVH4 intersection via AMD's shader-intrinsics magic UAV.
        self.cur = hw_block;
        let node_lo = self.s.m.bin(hw_block, Bin::Add, va_lo_addr, within);
        let carry_bit = self.s.m.cmp(hw_block, pred::IULT, node_lo, va_lo_addr);
        let carry = self.s.m.cast(hw_block, Cast::ZExt, carry_bit, i32t);
        let node_hi = self.s.m.bin(hw_block, Bin::Add, va_hi, carry);
        let k29 = self.s.m.i32(29);
        let sh_lo = self.s.m.bin(hw_block, Bin::LShr, node_lo, k3);
        let hi_bits = self.s.m.bin(hw_block, Bin::Shl, node_hi, k29);
        let ptr_lo_raw = self.s.m.bin(hw_block, Bin::Or, sh_lo, hi_bits);
        let ptr_lo = self.s.m.bin(hw_block, Bin::Or, ptr_lo_raw, kind);
        let ptr_hi = self.s.m.bin(hw_block, Bin::LShr, node_hi, k3);

        let amd_uav = self.s.amd_ext_handle();
        let phase0 = self.s.m.i32(0x5000_0000 | u32::from(opcode));
        let phase1 = self.s.m.i32(0x5100_0000 | u32::from(opcode));
        // AmdExtIntersectBvhNodeFlag: BoxSortEnable (1) | ReturnBarycentrics (2).
        let flags_val = self.s.m.i32(u32::from(sort) | 2);
        let args: [V; 14] = [
            ptr_lo,
            ptr_hi,
            ray_bits[0],
            ray_bits[1],
            ray_bits[2],
            ray_bits[3],
            ray_bits[4],
            ray_bits[5],
            ray_bits[6],
            ray_bits[7],
            ray_bits[8],
            ray_bits[9],
            flags_val,
            zero,
        ];
        for (idx, &val) in args.iter().enumerate() {
            let idx_c = self.s.m.i32(idx as u32);
            self.s.op(
                hw_block,
                "atomicCompareExchange.i32",
                Attr::NoUnwind,
                i32t,
                79,
                &[amd_uav, phase0, iu, iu, idx_c, val],
            );
        }
        let mut hw_res = [zero; 4];
        for (idx, dst_val) in hw_res.iter_mut().enumerate() {
            let idx_c = self.s.m.i32(idx as u32);
            *dst_val = self.s.op(
                hw_block,
                "atomicCompareExchange.i32",
                Attr::NoUnwind,
                i32t,
                79,
                &[amd_uav, phase1, iu, iu, idx_c, zero],
            );
        }
        self.s.m.terminate(hw_block, Term::Br(join));

        // Split `!use_hw` into `fault_block` (unmapped/out-of-directory) and
        // `straddle_box32_block` (only non-contiguous straddling `BOX32`).
        self.s.m.terminate(
            slow_block,
            Term::CondBr(ok0, straddle_box32_block, fault_block),
        );

        // Unmapped or out-of-directory node: record deferred fault (if `in_dir`)
        // and return `NONE` (box) or `MISS` (triangle) directly.
        self.cur = fault_block;
        self.record_memory_fault(in_dir, page);
        let fault_end = self.cur;
        let pair = self.s.m.bin(fault_end, Bin::And, pointer, k6);
        let is_box = self.s.m.cmp(fault_end, pred::EQ, pair, k4);
        let none_v = self.s.m.i32(bvh::NONE);
        let fault_res: [V; 4] = std::array::from_fn(|k| {
            let miss = self.s.m.i32(bvh::MISS[k].to_bits());
            self.s.m.select(fault_end, is_box, none_v, miss)
        });
        self.s.m.terminate(fault_end, Term::Br(join));

        // Non-contiguous straddling `BOX32`: software box fallback.
        self.cur = straddle_box32_block;
        let at = self.bvh_memory(low, high, None);
        let first_all = self.bvh_node_words(at, None, 0, 16);
        let straddle_res = self.bvh_boxes(at, &first_all, kind, ray, sort);
        let straddle_end = self.cur;
        self.s.m.terminate(straddle_end, Term::Br(join));

        self.cur = join;
        let other = bvh::MISS.map(|f| self.s.m.i32(f.to_bits()));
        let mut results = Vec::with_capacity(4);
        for k in 0..4 {
            let phi = self.s.m.phi(join, i32t);
            self.s.m.set_phi(
                phi,
                vec![
                    (other[k], head),
                    (hw_res[k], hw_block),
                    (fault_res[k], fault_end),
                    (straddle_res[k], straddle_end),
                ],
            );
            results.push((phi, zero));
        }
        self.end_guarded(gate, &results)
    }

    /// Title memory at `low`/`high` for a node's bytes: one non-uniform heap
    /// handle per node lookup (`ArenaPool 0` puts all BVH arenas in one slot,
    /// so AMD's waterfall finishes in 1 iteration without duplicating loads).
    fn bvh_memory(&mut self, low: V, high: V, guard: Option<V>) -> NodeAt {
        #[cfg(test)]
        if let Some((slot, base)) = TEST_MEMORY.get() {
            // The buffer at heap slot `slot` holds the bytes from title
            // address `base` on; any other address reads past its end,
            // which is zeros.
            let c = self.cur;
            let slot = self.s.m.i32(slot);
            let handle = self.s.heap_handle(c, slot, false, false, (11, 0));
            let (base_low, base_high) =
                (self.s.m.i32(base as u32), self.s.m.i32((base >> 32) as u32));
            let at = self.s.m.bin(c, Bin::Sub, low, base_low);
            let in_low = self.s.m.cmp(c, pred::IUGE, low, base_low);
            let in_high = self.s.m.cmp(c, pred::EQ, high, base_high);
            let inside = self.s.m.bin(c, Bin::And, in_low, in_high);
            let outside = self.s.m.i32(0xffff_ff00);
            let at = self.s.m.select(c, inside, at, outside);
            return NodeAt::Memory {
                handle,
                byte: at,
                low,
                high,
                mapped: inside,
            };
        }
        let (copy, base, byte, mapped) = self.memory_lookup(low, high, guard, false);
        let handle = self.memory_handle_dynamic(base, copy);
        NodeAt::Memory {
            handle,
            byte,
            low,
            high,
            mapped,
        }
    }

    /// The 24 box words of a 128-byte node past its first 64 bytes (its
    /// bytes 64-111), and whether their page has a copy (None for a node in
    /// a host buffer). Goes on in another block.
    ///
    /// In title memory the second half is in the first half's page, and so
    /// at 64 bytes on in the same copy, unless the node starts in the last
    /// 64 bytes of a 64 KiB page: only then is the directory looked at
    /// again and another copy's view taken (in a branch the lanes of a node
    /// in one page skip). [`super::super::bvh_page_reuse`] off: always, as
    /// before.
    fn bvh_second_words(&mut self, at: NodeAt) -> (Vec<V>, Option<V>) {
        let (low, mapped) = match at {
            NodeAt::Memory { low, mapped, .. } => (low, mapped),
            NodeAt::Buffer { .. } => {
                let second = self.bvh_second_half(at);
                return (self.bvh_node_words(second, None, 0, 12), None);
            }
        };
        if !super::super::bvh_page_reuse() {
            let second = self.bvh_second_half(at);
            let mapped = match second {
                NodeAt::Memory { mapped, .. } => mapped,
                NodeAt::Buffer { .. } => unreachable!(),
            };
            return (self.bvh_node_words(second, None, 0, 12), Some(mapped));
        }
        // Read as if in the same page: right unless the node crosses into
        // the next one, where these reads are replaced below (they stay in
        // the view, or read zeros past its end).
        let near = self.bvh_node_words(at, None, 64, 12);
        let from = self.cur;
        let (page, last) = (self.s.m.i32(0xFFFF), self.s.m.i32(0x1_0000 - 64));
        let within = self.s.m.bin(from, Bin::And, low, page);
        let crosses = self.s.m.cmp(from, pred::IUGE, within, last);
        let (look, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(from, Term::CondBr(crosses, look, join));
        self.cur = look;
        let second = self.bvh_second_half(at);
        let far = self.bvh_node_words(second, None, 0, 12);
        let far_mapped = match second {
            NodeAt::Memory { mapped, .. } => mapped,
            NodeAt::Buffer { .. } => unreachable!(),
        };
        let look_end = self.cur;
        self.s.m.terminate(look_end, Term::Br(join));
        self.cur = join;
        let i32t = self.s.t.i32;
        let words = near
            .iter()
            .zip(&far)
            .map(|(&n, &f)| {
                let phi = self.s.m.phi(join, i32t);
                self.s.m.set_phi(phi, vec![(n, from), (f, look_end)]);
                phi
            })
            .collect();
        let i1t = self.s.m.type_of(mapped);
        let there = self.s.m.phi(join, i1t);
        self.s.m.set_phi(there, vec![(mapped, from), (far_mapped, look_end)]);
        (words, Some(there))
    }

    /// The second 64 bytes of a 128-byte node: in a page, and in a copy, of
    /// their own maybe. Goes on in another block.
    fn bvh_second_half(&mut self, at: NodeAt) -> NodeAt {
        match at {
            NodeAt::Buffer { handle, byte } => {
                let size = self.s.m.i32(64);
                let byte = self.s.m.bin(self.cur, Bin::Add, byte, size);
                NodeAt::Buffer { handle, byte }
            }
            NodeAt::Memory { low, high, .. } => {
                let (low, high) = self.address_plus(low, high, 64);
                // Every lane in this block runs the instruction.
                self.bvh_memory(low, high, None)
            }
        }
    }

    /// `count` dwords of 64 bytes of a node from their byte `base` + `offset`
    /// (`base` computed, `offset` fixed), read four at a time.
    fn bvh_node_words(&mut self, at: NodeAt, base: Option<V>, offset: u32, count: u32) -> Vec<V> {
        let align_bytes = if base.is_none() && offset.is_multiple_of(16) { 16 } else { 4 };
        let (handle, byte) = match at {
            NodeAt::Buffer { handle, byte } | NodeAt::Memory { handle, byte, .. } => (handle, byte),
        };
        self.raw_load_words(handle, byte, base, offset, count, align_bytes)
    }

    /// The node's title address, [`bvh::node_address`]: the descriptor's
    /// base (dword 0 and the low byte of dword 1, in 256-byte units) plus
    /// `(pointer >> 3) << 6`.
    fn bvh_address(&mut self, word0: V, word1: V, pointer: V, pointer_high: Option<V>) -> (V, V) {
        let c = self.cur;
        let i64t = self.s.m.int(64);
        let (zero, byte) = (self.s.m.i32(0), self.s.m.i32(0xff));
        let base_high = self.s.m.bin(c, Bin::And, word1, byte);
        let base = self.join64(word0, base_high);
        let k8 = self.s.m.int_const(i64t, 8);
        let base = self.s.m.bin(c, Bin::Shl, base, k8);
        let p = self.join64(pointer, pointer_high.unwrap_or(zero));
        let (k3, k6) = (self.s.m.int_const(i64t, 3), self.s.m.int_const(i64t, 6));
        let p = self.s.m.bin(c, Bin::LShr, p, k3);
        let p = self.s.m.bin(c, Bin::Shl, p, k6);
        let a = self.s.m.bin(c, Bin::Add, base, p);
        self.s.flags |= flags::INT64;
        self.split64(a)
    }

    /// Tests a single AABB (`[min_x, min_y, min_z, max_x, max_y, max_z]`)
    /// against `ray` in `self.cur`, returning `(hit_child_or_none, enter_or_inf)`.
    #[allow(clippy::too_many_arguments)]
    fn bvh_test_box(
        &mut self,
        bx: [V; 6],
        child: V,
        mapped: Option<V>,
        ray: &Ray,
        inverse: [V; 3],
        none: V,
        infinity: V,
        fzero: V,
        sort: bool,
    ) -> (V, V) {
        let c = self.cur;
        let (mut near, mut far) = ([fzero; 3], [fzero; 3]);
        for a in 0..3 {
            // Keep `(b - origin) * inverse` exact: when `dir[a] == 0`,
            // `inverse[a]` is `±f32::MAX` and `origin * inverse` overflows
            // to `±inf` for `|origin| > 1`, making `fma(b, inv, -inf)` NaN.
            let low = self.s.m.bin(c, Bin::Sub, bx[a], ray.origin[a]);
            let low = self.s.m.bin(c, Bin::Mul, low, inverse[a]);
            let high = self.s.m.bin(c, Bin::Sub, bx[3 + a], ray.origin[a]);
            let high = self.s.m.bin(c, Bin::Mul, high, inverse[a]);
            near[a] = self.binary(36, low, high);
            far[a] = self.binary(35, low, high);
        }
        let enter = self.binary(35, near[0], near[1]);
        let enter = self.binary(35, enter, near[2]);
        let leave = self.binary(36, far[0], far[1]);
        let leave = self.binary(36, leave, far[2]);
        let from = self.binary(35, enter, fzero);
        // Ordered compares: a NaN anywhere is a miss.
        let through = self.s.m.cmp(c, pred::OGE, leave, from);
        let before = self.s.m.cmp(c, pred::OLT, enter, ray.extent);
        let off = self.is_nan_f32(bx[0]);
        let on = self.s.m.bool(true);
        let on = self.s.m.bin(c, Bin::Xor, off, on);
        let hit = self.s.m.bin(c, Bin::And, through, before);
        let hit = self.s.m.bin(c, Bin::And, hit, on);
        let has_child = self.s.m.cmp(c, pred::NE, child, none);
        let hit = self.s.m.bin(c, Bin::And, hit, has_child);
        let hit = match mapped {
            Some(there) => self.s.m.bin(c, Bin::And, hit, there),
            None => hit,
        };
        let id = self.s.m.select(c, hit, child, none);
        let dist = if sort {
            self.s.m.select(c, hit, enter, infinity)
        } else {
            infinity
        };
        (id, dist)
    }

    /// The box test ([`bvh::boxes`]): four result dwords. Starts in the
    /// current block and leaves `self.cur` at the block it ends in.
    ///
    /// Tests boxes one at a time inside each branch (consuming boxes 0-1
    /// before loading the second 64 bytes of a 32-bit node, and unpacking
    /// only 6 `f16` coordinates at a time for a 16-bit node) so only the 4
    /// child IDs (+ 4 distances when sorting) cross the join block instead of
    /// 24 float PHIs.
    fn bvh_boxes(&mut self, at: NodeAt, first_all: &[V], kind: V, ray: &Ray, sort: bool) -> [V; 4] {
        let head = self.cur;
        let children = &first_all[0..4];
        let first_words = &first_all[4..16];
        // The inverse direction held finite ([`bvh::boxes`]).
        let (most, least) = (
            self.s.m.f32(f32::MAX.to_bits()),
            self.s.m.f32((-f32::MAX).to_bits()),
        );
        let inverse = ray.inverse.map(|x| {
            let x = self.binary(35, x, least);
            self.binary(36, x, most)
        });
        let (none, infinity, fzero) = (
            self.s.m.i32(bvh::NONE),
            self.s.m.f32(f32::INFINITY.to_bits()),
            self.s.m.f32(0),
        );
        // A page that is not there reads zeros, which are a child and a box:
        // no child of it is hit. (The last two boxes of a 128-byte node are in
        // its second half.)
        let first_mapped = match at {
            NodeAt::Memory { mapped, .. } => Some(mapped),
            NodeAt::Buffer { .. } => None,
        };
        let k5 = self.s.m.i32(5);
        let wide = self.s.m.cmp(head, pred::EQ, kind, k5);
        let (wide_block, half_block) = (self.s.m.new_block(), self.s.m.new_block());
        let join = self.s.m.new_block();
        self.s
            .m
            .terminate(head, Term::CondBr(wide, wide_block, half_block));

        // 32-bit floats: test boxes 0 and 1 from `first_words` BEFORE fetching
        // the second 64 bytes so those 12 VGPRs are free across `bvh_second_words`.
        self.cur = wide_block;
        let mut wide_ids = [none; 4];
        let mut wide_dists = [infinity; 4];
        for n in 0..2 {
            let bx = std::array::from_fn(|k| self.as_float(first_words[6 * n + k]));
            (wide_ids[n], wide_dists[n]) = self.bvh_test_box(
                bx,
                children[n],
                first_mapped,
                ray,
                inverse,
                none,
                infinity,
                fzero,
                sort,
            );
        }
        let (rest, second_mapped) = self.bvh_second_words(at);
        let both_mapped = match (first_mapped, second_mapped) {
            (Some(first), Some(last)) => Some(self.s.m.bin(self.cur, Bin::And, first, last)),
            _ => None,
        };
        for n in 0..2 {
            let bx = std::array::from_fn(|k| self.as_float(rest[6 * n + k]));
            (wide_ids[2 + n], wide_dists[2 + n]) = self.bvh_test_box(
                bx,
                children[2 + n],
                both_mapped,
                ray,
                inverse,
                none,
                infinity,
                fzero,
                sort,
            );
        }
        let wide_end = self.cur;
        self.s.m.terminate(wide_end, Term::Br(join));

        // 16-bit floats: unpack only one box (6 halves from 3 dwords) at a time
        // and run its slab test immediately so peak live floats stay at 6.
        self.cur = half_block;
        let f32t = self.s.t.f32;
        let k16 = self.s.m.i32(16);
        let mut half_ids = [none; 4];
        let mut half_dists = [infinity; 4];
        for n in 0..4 {
            let bx = std::array::from_fn(|k| {
                let mut h = first_words[3 * n + k / 2];
                if k % 2 == 1 {
                    h = self.s.m.bin(half_block, Bin::LShr, h, k16);
                }
                // The conversion reads the low 16 bits.
                self.s.op(
                    half_block,
                    "legacyF16ToF32",
                    Attr::ReadNone,
                    f32t,
                    131,
                    &[h],
                )
            });
            (half_ids[n], half_dists[n]) = self.bvh_test_box(
                bx,
                children[n],
                first_mapped,
                ray,
                inverse,
                none,
                infinity,
                fzero,
                sort,
            );
        }
        let half_end = self.cur;
        self.s.m.terminate(half_end, Term::Br(join));

        self.cur = join;
        let c = join;
        let i32t = self.s.t.i32;
        let mut ids = [none; 4];
        for n in 0..4 {
            let phi = self.s.m.phi(c, i32t);
            self.s
                .m
                .set_phi(phi, vec![(wide_ids[n], wide_end), (half_ids[n], half_end)]);
            ids[n] = phi;
        }
        if sort {
            let mut distances = [infinity; 4];
            for n in 0..4 {
                let phi = self.s.m.phi(c, f32t);
                self.s
                    .m
                    .set_phi(phi, vec![(wide_dists[n], wide_end), (half_dists[n], half_end)]);
                distances[n] = phi;
            }
            for (a, b) in [(0, 1), (2, 3), (0, 2), (1, 3), (1, 2)] {
                let swap = self.s.m.cmp(c, pred::OLT, distances[b], distances[a]);
                let (da, db) = (distances[a], distances[b]);
                distances[a] = self.s.m.select(c, swap, db, da);
                distances[b] = self.s.m.select(c, swap, da, db);
                let (ia, ib) = (ids[a], ids[b]);
                ids[a] = self.s.m.select(c, swap, ib, ia);
                ids[b] = self.s.m.select(c, swap, ia, ib);
            }
        }
        ids
    }

    /// Extracts the 9 vertex dwords (`3 x 3` floats) of triangle `kind` (`0..=3`)
    /// directly from the already-fetched 64-byte node (`first_all[0..16]`),
    /// avoiding a dependent `id -> vertex` load stall and extra waterfalls.
    fn bvh_triangle_words(&mut self, first_all: &[V], kind: V) -> Vec<V> {
        let c = self.cur;
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        // The triangle's byte of the dword at byte 60 (`first_all[15]`): which
        // of its vertices barycentric I and J weigh.
        let id = first_all[15];
        let (k0, k1, k2, k3, k4, k15) = (
            k(self, 0),
            k(self, 1),
            k(self, 2),
            k(self, 3),
            k(self, 4),
            k(self, 15),
        );
        let shift = self.s.m.bin(c, Bin::Shl, kind, k3);
        let id = self.s.m.bin(c, Bin::LShr, id, shift);
        let i = self.s.m.bin(c, Bin::And, id, k3);
        let j = self.s.m.bin(c, Bin::LShr, id, k2);
        let j = self.s.m.bin(c, Bin::And, j, k3);
        let first = self.s.m.bin(c, Bin::Sub, k3, i);
        let first = self.s.m.bin(c, Bin::Sub, first, j);
        let first = self.s.m.bin(c, Bin::And, first, k3);
        // The node's vertices the triangle is made of, four bits each (`0..=4`).
        let maps: [V; 4] = std::array::from_fn(|n| k(self, bvh::vertex_map(n as u32)));
        let (is0, is1, is2) = (
            self.s.m.cmp(c, pred::EQ, kind, k0),
            self.s.m.cmp(c, pred::EQ, kind, k1),
            self.s.m.cmp(c, pred::EQ, kind, k2),
        );
        let map = self.s.m.select(c, is2, maps[2], maps[3]);
        let map = self.s.m.select(c, is1, maps[1], map);
        let map = self.s.m.select(c, is0, maps[0], map);
        let mut out = Vec::with_capacity(9);
        for n in [first, i, j] {
            let nibble = self.s.m.bin(c, Bin::Shl, n, k2);
            let vertex = self.s.m.bin(c, Bin::LShr, map, nibble);
            let vertex = self.s.m.bin(c, Bin::And, vertex, k15);
            let v1 = self.s.m.cmp(c, pred::EQ, vertex, k1);
            let v2 = self.s.m.cmp(c, pred::EQ, vertex, k2);
            let v3 = self.s.m.cmp(c, pred::EQ, vertex, k3);
            let v4 = self.s.m.cmp(c, pred::EQ, vertex, k4);
            for a in 0..3 {
                let w = self.s.m.select(c, v1, first_all[3 + a], first_all[a]);
                let w = self.s.m.select(c, v2, first_all[6 + a], w);
                let w = self.s.m.select(c, v3, first_all[9 + a], w);
                let w = self.s.m.select(c, v4, first_all[12 + a], w);
                out.push(w);
            }
        }
        out
    }

    /// The triangle test ([`bvh::triangle`] of [`bvh::triangle_vertices`]):
    /// four result dwords, made in the current block.
    fn bvh_triangle(&mut self, first_all: &[V], kind: V, ray: &Ray) -> [V; 4] {
        let verts = self.bvh_triangle_words(first_all, kind);
        let c = self.cur;
        let mut p = Vec::with_capacity(3);
        for v in verts.chunks_exact(3) {
            // Relative to the ray's origin.
            let r: Vec<V> = (0..3)
                .map(|a| {
                    let f = self.as_float(v[a]);
                    self.s.m.bin(c, Bin::Sub, f, ray.origin[a])
                })
                .collect();
            p.push([r[0], r[1], r[2]]);
        }
        // The ray's largest axis z, and x and y after it in an order that
        // keeps the winding.
        let fzero = self.s.m.f32(0);
        let size = ray.direction.map(|d| self.unary(6, d));
        let xy = self.s.m.cmp(c, pred::OGE, size[0], size[1]);
        let xz = self.s.m.cmp(c, pred::OGE, size[0], size[2]);
        let yz = self.s.m.cmp(c, pred::OGE, size[1], size[2]);
        let z0 = self.s.m.bin(c, Bin::And, xy, xz);
        let on = self.s.m.bool(true);
        let not_xy = self.s.m.bin(c, Bin::Xor, xy, on);
        let z1 = self.s.m.bin(c, Bin::And, not_xy, yz);
        // Component (kz + n) % 3 of `q`.
        let pick = |l: &mut Self, q: [V; 3], n: usize| {
            let rest = l.s.m.select(c, z1, q[(1 + n) % 3], q[(2 + n) % 3]);
            l.s.m.select(c, z0, q[n % 3], rest)
        };
        let dz = pick(self, ray.direction, 0);
        let backwards = self.s.m.cmp(c, pred::OLT, dz, fzero);
        // (x, y, z) of `q`: the two after the largest axis, swapped for a
        // ray that runs backwards along it.
        let axes = |l: &mut Self, q: [V; 3]| {
            let (x, y) = (pick(l, q, 1), pick(l, q, 2));
            [
                l.s.m.select(c, backwards, y, x),
                l.s.m.select(c, backwards, x, y),
                pick(l, q, 0),
            ]
        };
        let d = axes(self, ray.direction);
        let sz = pick(self, ray.inverse, 0);
        let sx = self.s.m.bin(c, Bin::Mul, d[0], sz);
        let sy = self.s.m.bin(c, Bin::Mul, d[1], sz);
        let mut sheared = Vec::with_capacity(3);
        for r in p {
            let r = axes(self, r);
            let x = self.s.m.bin(c, Bin::Mul, sx, r[2]);
            let x = self.s.m.bin(c, Bin::Sub, r[0], x);
            let y = self.s.m.bin(c, Bin::Mul, sy, r[2]);
            let y = self.s.m.bin(c, Bin::Sub, r[1], y);
            let z = self.s.m.bin(c, Bin::Mul, sz, r[2]);
            sheared.push((x, y, z));
        }
        let [(ax, ay, az), (bx, by, bz), (cx, cy, cz)] = sheared[..] else {
            unreachable!()
        };
        // p * q - r * s.
        let cross = |l: &mut Self, p: V, q: V, r: V, s: V| {
            let a = l.s.m.bin(c, Bin::Mul, p, q);
            let b = l.s.m.bin(c, Bin::Mul, r, s);
            l.s.m.bin(c, Bin::Sub, a, b)
        };
        let u = cross(self, cx, by, cy, bx);
        let v = cross(self, ax, cy, ay, cx);
        let w = cross(self, bx, ay, by, ax);
        let any = |l: &mut Self, p: u8| {
            let a = l.s.m.cmp(c, p, u, fzero);
            let b = l.s.m.cmp(c, p, v, fzero);
            let d = l.s.m.cmp(c, p, w, fzero);
            let a = l.s.m.bin(c, Bin::Or, a, b);
            l.s.m.bin(c, Bin::Or, a, d)
        };
        let behind = any(self, pred::OLT);
        let before = any(self, pred::OGT);
        let outside = self.s.m.bin(c, Bin::And, behind, before);
        let inside = self.s.m.bin(c, Bin::Xor, outside, on);
        let det = self.s.m.bin(c, Bin::Add, v, w);
        let det = self.s.m.bin(c, Bin::Add, u, det);
        let t = self.s.m.bin(c, Bin::Mul, u, az);
        let t2 = self.s.m.bin(c, Bin::Mul, v, bz);
        let t = self.s.m.bin(c, Bin::Add, t, t2);
        let t2 = self.s.m.bin(c, Bin::Mul, w, cz);
        let t = self.s.m.bin(c, Bin::Add, t, t2);
        // The distance is not negative: the numerator has the
        // denominator's sign (or is 0). Ordered compares: a denominator
        // of 0 or a NaN is a miss.
        let front = self.s.m.cmp(c, pred::OGT, det, fzero);
        let front_ahead = self.s.m.cmp(c, pred::OGE, t, fzero);
        let front = self.s.m.bin(c, Bin::And, front, front_ahead);
        let back = self.s.m.cmp(c, pred::OLT, det, fzero);
        let back_ahead = self.s.m.cmp(c, pred::OLE, t, fzero);
        let back = self.s.m.bin(c, Bin::And, back, back_ahead);
        let ahead = self.s.m.bin(c, Bin::Or, front, back);
        let hit = self.s.m.bin(c, Bin::And, inside, ahead);
        let miss = bvh::MISS.map(|f| self.s.m.f32(f.to_bits()));
        let out = [t, det, v, w];
        std::array::from_fn(|n| {
            let f = self.s.m.select(c, hit, out[n], miss[n]);
            self.as_int(f)
        })
    }
}
