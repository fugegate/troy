//! Lanes of a VGPR that hold scalars, read back per thread (`MACBOX_LANE_SLOTS`,
//! on unless `=0`).
//!
//! `v_writelane_b32 v, s, K` writes lane `K` of `v` whatever EXEC is, and
//! `v_readlane_b32 d, v, L` reads lane `L` whatever EXEC is. The console's
//! compiler uses a VGPR so as a small array of scalars: spilled SGPRs, and
//! in the title's BVH walks a stack of node indices in lanes 0-8 and 12-14
//! read back at a constant or a computed (scalar) lane.
//!
//! The plain lowering writes lane `K` as `select(lane == K, s, old)` in each
//! thread and reads lane `L` with `WaveReadLaneAt`. That is not the
//! console's where thread `K` is outside EXEC: it goes round the region
//! (a per-thread branch), so its register never takes the value, and a read
//! of lane `L` from a thread whose lane is not active at the read is
//! undefined in DXIL (whatever the GPU left there).
//!
//! Here, where every value lane `K` can hold at a read was put there by a
//! lane write of a scalar or a constant (along every path back through
//! joins and other lanes' writes), each thread carries lane `K`'s value
//! itself, as an SSA value next to the register's: the written scalar at
//! the write, the old one's at a write of another lane, a phi at a join.
//! The read is then that value (a constant lane), or a select over the
//! lanes the chain writes with the plain read for any other lane (a
//! computed lane). The values are the scalars the console wrote, so the
//! answer is the console's in every thread that ran the write, with no
//! cross-lane read; threads that went round the write keep what their own
//! path brought, as their SGPRs do.
//!
//! A read whose lane may hold a value from elsewhere (a vector write, an
//! input) at some path is lowered as before. Only for programs lowered in
//! the console's own lanes without halves; the halves keep their hand-overs.

use super::Lower;
use crate::emit::bitcode::{V, pred};
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{Program, Reg, Value};
use crate::resource::lane_of;
use crate::structure::Map;

/// At most this many (value, lane) pairs a program: past it, as before.
const MAX_PAIRS: usize = 8192;

/// Whether the switch is on (`MACBOX_LANE_SLOTS`, unset or anything but `0`).
pub fn enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("MACBOX_LANE_SLOTS").map_or(true, |v| v.trim() != "0"))
}

/// What the translation depends on beyond the program: for the shader
/// cache's key (`None` with the switch in its default state).
pub fn cache_salt() -> Option<&'static [u8]> {
    (!enabled()).then_some(b"lane slots off".as_slice())
}

#[derive(Default)]
pub(super) struct Slots {
    /// Lanes carried, by register value (a lane write's result or a join),
    /// each with whether it carries a bit for "written here" too.
    need: Map<Value, Vec<(u32, bool)>>,
    /// Lane reads answered here, by result: the lanes carried at the read,
    /// and whether the lane is computed.
    reads: Map<Value, (Vec<u32>, bool)>,
    /// Each carried lane's lowered value, and whether a lane write put it
    /// there along this thread's path (`None`: along every path).
    vals: Map<(Value, u32), (V, Option<V>)>,
    /// Phis to fill: DXIL phi and its bit's, IR block, phi index, lane.
    phis: Vec<(V, Option<V>, usize, usize, u32)>,
}

#[derive(Clone, Copy)]
enum Def {
    Phi(usize, usize),
    Inst(usize, usize),
}

/// A lane write of a scalar or a constant at a constant lane: (old value,
/// lane, whether the written value is one every lane holds).
fn lane_write(p: &Program, d: Def) -> Option<(Option<Value>, u32, bool)> {
    let Def::Inst(b, i) = d else { return None };
    let inst = &p.blocks[b].insts[i];
    if inst.name() != "v_writelane_b32" {
        return None;
    }
    let Fields::Valu(w) = &inst.fields else {
        return None;
    };
    let (Some(Operand::Vector { reg, .. }), [value, at]) = (w.dst, &w.src[..]) else {
        return None;
    };
    let lane = lane_of(*at)?;
    let scalar = match *value {
        Operand::Scalar { code, .. } => code != NULL && inst.read(Reg::S(code)).is_some(),
        Operand::Const(_) | Operand::Literal(_) => true,
        _ => false,
    };
    Some((inst.read(Reg::V(reg)), lane, scalar))
}

struct Chains<'p> {
    p: &'p Program,
    defs: Map<Value, Def>,
}

impl Chains<'_> {
    /// The register values lane `lane` of `v` comes through back to the
    /// writes of that lane, and whether some path ends elsewhere (an input,
    /// a vector write, a lane write of a vector value): there the lane holds
    /// what the plain read answers. `None` where no path ends at a lane
    /// write of a scalar, or past the size limit.
    fn nodes(&self, v: Value, lane: u32) -> Option<(Vec<Value>, bool)> {
        let mut seen = vec![v];
        let mut stack = vec![v];
        let mut nodes = Vec::new();
        let (mut rooted, mut written) = (false, false);
        while let Some(x) = stack.pop() {
            let mut follow = Vec::new();
            match self.defs.get(&x).copied() {
                Some(Def::Phi(b, i)) => {
                    let phi = &self.p.blocks[b].phis[i];
                    if !matches!(phi.reg, Reg::V(_)) {
                        return None;
                    }
                    nodes.push(x);
                    follow.extend(&phi.args);
                }
                Some(d) => match lane_write(self.p, d) {
                    Some((_, k, true)) if k == lane => {
                        nodes.push(x);
                        written = true;
                    }
                    Some((Some(old), k, _)) if k != lane => {
                        nodes.push(x);
                        follow.push(old);
                    }
                    _ => rooted = true,
                },
                None => rooted = true,
            }
            for y in follow {
                if !seen.contains(&y) {
                    seen.push(y);
                    stack.push(y);
                }
            }
            if seen.len() > 4096 {
                return None;
            }
        }
        written.then_some((nodes, rooted))
    }

    /// Every lane a lane write along the chain back from `v` writes; `None`
    /// at a write of a lane that is not a constant.
    fn lanes(&self, v: Value) -> Option<Vec<u32>> {
        let mut seen = vec![v];
        let mut stack = vec![v];
        let mut lanes = Vec::new();
        while let Some(x) = stack.pop() {
            let mut follow = Vec::new();
            match self.defs.get(&x) {
                Some(&Def::Phi(b, i)) => follow.extend(&self.p.blocks[b].phis[i].args),
                Some(&d @ Def::Inst(b, i)) if self.p.blocks[b].insts[i].name() == "v_writelane_b32" => {
                    let (old, k, _) = lane_write(self.p, d)?;
                    if !lanes.contains(&k) {
                        lanes.push(k);
                    }
                    follow.extend(old);
                }
                _ => {}
            }
            for y in follow {
                if !seen.contains(&y) {
                    seen.push(y);
                    stack.push(y);
                }
            }
            if seen.len() > 4096 {
                return None;
            }
        }
        lanes.sort_unstable();
        Some(lanes)
    }
}

/// The lanes to carry for `p`'s lane reads (other than SGPRs restored from
/// a spill, `restored`).
pub(super) fn plan(p: &Program, restored: &Map<Value, Value>) -> Slots {
    let mut slots = Slots::default();
    let mut reads = Vec::new();
    let mut defs = Map::default();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, phi) in block.phis.iter().enumerate() {
            defs.insert(phi.value, Def::Phi(b, i));
        }
        for (i, inst) in block.insts.iter().enumerate() {
            for &(_, w) in &inst.writes {
                defs.insert(w, Def::Inst(b, i));
            }
            if inst.name() == "v_readlane_b32"
                && let Fields::Valu(v) = &inst.fields
                && let [Operand::Vector { reg, .. }, lane] = v.src[..]
                && let Some(&(_, r)) = inst.writes.first()
                && !restored.contains_key(&r)
                && let Some(src) = inst.read(Reg::V(reg))
            {
                let constant = lane_of(lane);
                let computed = matches!(lane, Operand::Scalar { code, .. } if code != NULL);
                if constant.is_some() || computed {
                    reads.push((r, src, constant));
                }
            }
        }
    }
    if reads.is_empty() {
        return slots;
    }
    let chains = Chains { p, defs };
    let mut pairs = 0;
    for (r, src, constant) in reads {
        let lanes = match constant {
            Some(k) => vec![k],
            None => match chains.lanes(src) {
                Some(l) => l,
                None => continue,
            },
        };
        let mut carried = Vec::new();
        for k in lanes {
            let Some((nodes, rooted)) = chains.nodes(src, k) else {
                continue;
            };
            pairs += nodes.len();
            if pairs > MAX_PAIRS {
                return Slots::default();
            }
            for n in nodes {
                let at = slots.need.entry(n).or_default();
                match at.iter_mut().find(|e| e.0 == k) {
                    Some(e) => e.1 |= rooted,
                    None => at.push((k, rooted)),
                }
            }
            carried.push(k);
        }
        if !carried.is_empty() {
            slots.reads.insert(r, (carried, constant.is_none()));
        }
    }
    slots
}

impl Lower<'_> {
    /// Whether lane reads are answered from carried lanes in this program.
    pub(super) fn lane_slots_wanted(&self) -> bool {
        enabled() && self.console_lanes && !self.halves && self.s.threads.is_some() && self.s.mesh.is_none()
    }

    /// The carried lanes of phi `i` of IR block `b`, at the start of its
    /// DXIL block.
    pub(super) fn lane_slot_phis(&mut self, b: usize, i: usize, value: Value) {
        let Some(lanes) = self.lane_slots.need.get(&value).cloned() else {
            return;
        };
        for (k, rooted) in lanes {
            let phi = self.s.m.phi(self.cur, self.s.t.i32);
            let bit = rooted.then(|| self.s.m.phi(self.cur, self.s.t.i1));
            self.lane_slots.vals.insert((value, k), (phi, bit));
            self.lane_slots.phis.push((phi, bit, b, i, k));
        }
    }

    /// The carried lanes of lane write result `w`: `a` in lane `lane` (a
    /// value every lane holds; `None` for a vector one), the old value's
    /// elsewhere.
    pub(super) fn lane_slot_write(&mut self, w: Option<Value>, old: Option<Value>, lane: u32, a: Option<V>) {
        let Some(w) = w else { return };
        let Some(lanes) = self.lane_slots.need.get(&w).cloned() else {
            return;
        };
        for (k, rooted) in lanes {
            let from = if k == lane {
                a.map(|a| (a, None))
            } else {
                old.and_then(|o| self.lane_slots.vals.get(&(o, k)).copied())
            };
            let x = match from {
                Some(x) => x,
                // Written elsewhere: the plain read's.
                None if rooted => (self.s.m.i32(0), Some(self.s.m.bool(false))),
                None => continue,
            };
            self.lane_slots.vals.insert((w, k), x);
        }
    }

    /// The answer of lane read `r` of register value `src` at lane `lane`
    /// from the carried lanes: `Ok(None)` where it reads as before. A lane
    /// that is none of the carried ones (a computed lane), or one no lane
    /// write put there along this thread's path, takes `plain`'s.
    pub(super) fn lane_slot_read(
        &mut self,
        r: Value,
        src: Option<Value>,
        lane: V,
        plain: &mut dyn FnMut(&mut Self) -> Result<V, super::Why>,
    ) -> Result<Option<V>, super::Why> {
        let Some((lanes, computed)) = self.lane_slots.reads.get(&r).cloned() else {
            return Ok(None);
        };
        let Some(src) = src else { return Ok(None) };
        let mut got = Vec::new();
        for k in lanes {
            match self.lane_slots.vals.get(&(src, k)) {
                Some(&x) => got.push((k, x)),
                None => return Ok(None),
            }
        }
        if !computed && let [(_, (x, None))] = got[..] {
            return Ok(Some(x));
        }
        let mut out = plain(self)?;
        let c = self.cur;
        for (k, (x, bit)) in got {
            let mut take = if computed {
                let kk = self.s.m.i32(k);
                Some(self.s.m.cmp(c, pred::EQ, lane, kk))
            } else {
                None
            };
            if let Some(bit) = bit {
                take = Some(match take {
                    Some(t) => self.s.m.bin(c, crate::emit::bitcode::Bin::And, t, bit),
                    None => bit,
                });
            }
            out = match take {
                Some(t) => self.s.m.select(c, t, x, out),
                None => x,
            };
        }
        Ok(Some(out))
    }

    /// Fills the carried lanes' phis (with [`Lower::fill_phis`]): an edge
    /// that brings no carried value brings the plain read's (its bit
    /// clear), or, where every path writes the lane, any (no lane comes
    /// along it).
    pub(super) fn fill_lane_slot_phis(&mut self) {
        let p = self.x.p;
        for (v, bit, b, i, k) in std::mem::take(&mut self.lane_slots.phis) {
            let phi = &p.blocks[b].phis[i];
            let mut incoming = Vec::new();
            let mut bits = Vec::new();
            for (n, &q) in p.blocks[b].preds.iter().enumerate() {
                let Some(qb) = self.tail[q] else { continue };
                let qb = self.edges.get(&(q, b)).copied().unwrap_or(qb);
                let (x, y) = match self.lane_slots.vals.get(&(phi.args[n], k)) {
                    Some(&(x, y)) => (x, y.unwrap_or_else(|| self.s.m.bool(true))),
                    None => (self.s.m.i32(0), self.s.m.bool(false)),
                };
                incoming.push((x, qb));
                bits.push((y, qb));
            }
            self.s.m.set_phi(v, incoming);
            if let Some(bit) = bit {
                self.s.m.set_phi(bit, bits);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir;

    fn program(words: &[u32]) -> Program {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        ir::build(&code, false, 16).expect("ir::build")
    }

    const fn vop3(vdst: u8, op: u16, src0: u16, src1: u16) -> [u32; 2] {
        [0xD400_0000 | (op as u32) << 16 | vdst as u32, (src0 as u32 & 0x1FF) | (src1 as u32 & 0x1FF) << 9]
    }
    const W: u16 = 0x361;
    const R: u16 = 0x360;
    const S_ENDPGM: u32 = 0xBF81_0000;

    /// A constant-lane read of a constant written to that lane is carried,
    /// a read of a lane nothing wrote is not, and a computed-lane read
    /// carries every lane written.
    #[test]
    fn reads_of_written_lanes_are_carried() {
        let mut w = Vec::new();
        w.push(0xBE95_0389); // s_mov_b32 s21, 9
        w.push(0xBE96_0387); // s_mov_b32 s22, 7
        w.extend(vop3(3, W, 128 + 9, 128 + 7)); // v_writelane_b32 v3, 9, 7
        w.extend(vop3(3, W, 21, 128 + 2)); // v_writelane_b32 v3, s21, 2
        w.extend(vop3(20, R, 256 + 3, 128 + 7)); // v_readlane_b32 s20, v3, 7
        w.extend(vop3(23, R, 256 + 3, 128 + 5)); // v_readlane_b32 s23, v3, 5
        w.extend(vop3(24, R, 256 + 3, 22)); // v_readlane_b32 s24, v3, s22
        w.push(S_ENDPGM);
        let p = program(&w);
        let s = plan(&p, &Map::default());
        let insts = &p.blocks[0].insts;
        let r = |n: usize| insts[n].writes[0].1;
        assert_eq!(s.reads.get(&r(4)), Some(&(vec![7], false)));
        assert_eq!(s.reads.get(&r(5)), None);
        assert_eq!(s.reads.get(&r(6)), Some(&(vec![2, 7], true)));
    }

    /// Lowered for a host of 32-lane waves, a program that writes a lane in
    /// a branch some lanes go round and reads it back (at a constant lane
    /// or an SGPR's) translates. (The GPU test in `crosslane_tests` checks
    /// the values.)
    #[test]
    fn a_carried_lane_read_translates() {
        use crate::emit::halves_local_tests::{PROLOGUE, S_ENDPGM, V16_IS_32_TIMES_V0, native, store};
        use crate::emit::mask_join_tests::lowered;
        let body = |read: [u32; 2]| {
            let mut w = PROLOGUE.to_vec();
            w.push(V16_IS_32_TIMES_V0);
            w.push(0xBE96_0387); // s_mov_b32 s22, 7
            w.push(0x7D8A_0083); // v_cmp_ne_u32 vcc, 3, v0
            w.push(0xBE8C_3C6A); // s_and_saveexec_b32 s12, vcc_lo
            w.push(0xBF88_0005); // s_cbranch_execz +5
            w.extend(vop3(3, W, 128 + 9, 128 + 7)); // v_writelane_b32 v3, 9, 7
            w.extend(read); // v_readlane_b32 s20, v3, ...
            w.push(0x7E02_0214); // v_mov_b32 v1, s20
            w.push(0x887E_0C7E); // s_or_b32 exec_lo, exec_lo, s12
            w.extend(store(1, 0));
            w.push(S_ENDPGM);
            w
        };
        for read in [vop3(20, R, 256 + 3, 128 + 7), vop3(20, R, 256 + 3, 22)] {
            let mut n = native(&body(read), 32, 0);
            n.wave64 = false;
            let p = ir::build(&n.code, false, n.vgprs).expect("ir::build");
            let s = plan(&p, &Map::default());
            assert_eq!(s.reads.len(), 1, "the read is carried");
            lowered(&n, true, false).expect("lowers");
        }
    }
}
