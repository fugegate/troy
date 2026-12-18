//! Tests only: a GFX10 interpreter that runs one thread group of a compute
//! program, as the console's wave64 and as its dual-lane rewrite
//! ([`super::dual`]), on the same made-up inputs, and compares what the two
//! do: every store and atomic in order (with its address, data and the
//! resource it names) and the LDS they leave.
//!
//! Lane-local arithmetic is not modelled: its result is a hash of the
//! opcode, its modifiers and its operands' values. The rewrite never
//! changes lane-local work (each copy runs the console lane's instruction
//! on the console lane's values), so any deterministic semantics serve.
//! What the rewrite does change is modelled as the ISA has it: control
//! flow, SCC, EXEC and every lane mask, the scalar operations on them (64-
//! and 32-bit), the cross-lane operations (`v_readlane`, `v_readfirstlane`,
//! `v_writelane`, `v_mbcnt`, DPP, `v_permlane(x)16`, `ds_swizzle`,
//! `ds_bpermute`), LDS, and memory (a store is seen by a later load of the
//! same address; other loads give a hash of their address).

use std::collections::HashMap;

use super::fields::{Dpp, Fields, Operand, Valu};
use super::{Encoding, Instruction, decode};
use crate::native::{NativeProgram, StageIo};

const STEPS: usize = 4_000_000;

fn lane_want() -> usize {
    std::env::var("MACBOX_DUAL_LANE").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1)
}

/// Tests: the lane `MACBOX_DUAL_LANE` traces, as a lane of this wave.
fn lane_pick(w: &Wave) -> usize {
    let pick = std::env::var("MACBOX_DUAL_LANE").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1);
    if w.lanes == 64 { pick } else { pick % 32 }
}

fn mix(h: u64, x: u64) -> u64 {
    let mut z = h ^ x.wrapping_add(0x9E37_79B9_7F4A_7C15).wrapping_add(h << 6).wrapping_add(h >> 2);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// A loaded value: small, so that counts and loop bounds read from memory
/// end soon.
fn small(h: u64) -> u32 {
    (h % 61) as u32
}

fn hash(name: &str, xs: &[u32]) -> u64 {
    let mut h = name.bytes().fold(0xCBF2_9CE4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01B3));
    for &x in xs {
        h = mix(h, u64::from(x));
    }
    h
}

/// What a run did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Run {
    pub events: Vec<(String, Vec<u32>)>,
    pub lds: Vec<u32>,
    pub cut: bool,
}

struct Wave {
    lanes: usize,
    s: [u32; 128],
    scc: bool,
    v: Vec<Vec<u32>>,
    pc: usize,
    done: bool,
    at_barrier: bool,
    trace: bool,
    /// Wave32 of dual lanes: copy 1's first VGPR.
    bank: usize,
    id: usize,
}

impl Wave {
    fn exec(&self) -> u64 {
        if self.lanes == 64 {
            u64::from(self.s[126]) | u64::from(self.s[127]) << 32
        } else {
            u64::from(self.s[126])
        }
    }

    fn mask(&self, code: u8) -> u64 {
        let c = usize::from(code);
        if self.lanes == 64 {
            u64::from(self.s[c]) | u64::from(self.s[(c + 1).min(127)]) << 32
        } else {
            u64::from(self.s[c])
        }
    }

    fn set_mask(&mut self, code: u8, m: u64) {
        let c = usize::from(code);
        if c == 125 {
            return;
        }
        self.s[c] = m as u32;
        if self.lanes == 64 && c < 127 {
            self.s[c + 1] = (m >> 32) as u32;
        }
    }

    fn sval(&self, op: &Operand) -> Vec<u32> {
        match *op {
            Operand::Scalar { code: 125, dwords } => vec![0; usize::from(dwords)],
            Operand::Scalar { code, dwords } => (0..dwords)
                .map(|i| {
                    let c = usize::from(code) + usize::from(i);
                    if c == 125 { 0 } else { self.s[c.min(127)] }
                })
                .collect(),
            Operand::Const(251) => vec![u32::from(self.mask(106) == 0)],
            Operand::Const(252) => vec![u32::from(self.exec() == 0)],
            Operand::Const(253) => vec![u32::from(self.scc)],
            Operand::Const(c) => vec![crate::resource::inline(c).unwrap_or(0xC0DE_0000 | u32::from(c))],
            Operand::Literal(x) => vec![x],
            Operand::Vector { .. } | Operand::Attr { .. } => vec![0],
        }
    }

    fn s1(&self, op: &Operand) -> u32 {
        self.sval(op)[0]
    }

    fn s2(&self, op: &Operand) -> u64 {
        let v = self.sval(op);
        match *op {
            Operand::Scalar { dwords: 2, .. } => u64::from(v[0]) | u64::from(v[1]) << 32,
            // Inline constants sign-extend; literals zero-extend.
            Operand::Const(c) if (193..=208).contains(&c) => i64::from(v[0] as i32) as u64,
            _ => u64::from(v[0]),
        }
    }

    fn set_s(&mut self, op: &Operand, vals: &[u32]) {
        if let Operand::Scalar { code, dwords } = *op {
            for i in 0..usize::from(dwords) {
                let c = usize::from(code) + i;
                if c != 125 && c < 128 {
                    self.s[c] = vals.get(i).copied().unwrap_or(0);
                }
            }
        }
    }

    /// Lane `l`'s dwords of a vector source.
    fn lval(&self, op: &Operand, l: usize) -> Vec<u32> {
        match *op {
            Operand::Vector { reg, dwords } => (0..dwords)
                .map(|i| self.v.get(usize::from(reg) + usize::from(i)).map_or(0, |r| r[l]))
                .collect(),
            _ => self.sval(op),
        }
    }
}

struct Group<'a> {
    pc_base: u64,
    list: &'a [Instruction],
    at: HashMap<usize, usize>,
    wave64: bool,
    lds: Vec<u32>,
    mem: HashMap<Vec<u32>, u32>,
    events: Vec<(String, Vec<u32>)>,
}

fn wave_of(lanes: usize, vgprs: usize) -> Wave {
    Wave {
        lanes,
        s: [0; 128],
        scc: false,
        v: vec![vec![0; lanes]; vgprs.max(1) + 8],
        pc: 0,
        done: false,
        at_barrier: false,
        trace: false,
        bank: usize::MAX,
        id: 0,
    }
}

/// Runs one group of `native` (a compute program) with made-up inputs from
/// `seed`. The console thread ids of a wave32 program of dual lanes come
/// from its prologue; a wave64 program gets them in v0-v2.
pub fn run(native: &NativeProgram, seed: u64) -> Result<Run, String> {
    run_at(native, seed, 0)
}

/// [`run`], the program's code at address `pc_base` (the rewritten program
/// carries the console code at its end: the console run's code is put
/// there too, so that the addresses both read are the same).
pub fn run_at(native: &NativeProgram, seed: u64, pc_base: u64) -> Result<Run, String> {
    let StageIo::Cs(io) = &native.io else {
        return Err("not compute".into());
    };
    let code = native.patched_code();
    let list = decode(&code).map_err(|e| e.to_string())?;
    let at = list.iter().enumerate().map(|(i, x)| (x.offset, i)).collect();
    let lanes = if native.wave64 { 64 } else { 32 };
    let [x, y, z] = io.threads;
    let threads = (x * y * z) as usize;
    let waves = threads.div_ceil(lanes);
    let mut g = Group {
        pc_base,
        list: &list,
        at,
        wave64: native.wave64,
        lds: vec![0; 16384],
        mem: HashMap::new(),
        events: Vec::new(),
    };
    let init = usize::from(io.initialized_sgprs());
    let (_, info) = io.system_sgprs();
    let mut ws: Vec<Wave> = (0..waves)
        .map(|w| {
            let mut wave = wave_of(lanes, usize::from(native.vgprs));
            wave.id = w;
            let want: Option<usize> = std::env::var("MACBOX_DUAL_WAVE").ok().and_then(|v| v.parse().ok());
            wave.trace = w == want.unwrap_or(0);
            if lanes == 32 {
                wave.bank = (usize::from(native.vgprs) - 2) / 2;
            }
            for i in 0..init {
                wave.s[i] = mix(seed, i as u64) as u32;
            }
            if let Some(t) = info {
                wave.s[usize::from(t)] = (w as u32) | (waves as u32) << 6;
            }
            let full = if lanes == 64 { u64::MAX } else { u64::from(u32::MAX) };
            let n = (threads - w * lanes).min(lanes);
            let m = if n == lanes { full } else { (1u64 << n) - 1 };
            wave.s[126] = m as u32;
            wave.s[127] = if lanes == 64 { (m >> 32) as u32 } else { 0 };
            let ids = io.thread_id_vgprs();
            for l in 0..lanes {
                let flat = (w * lanes + l) as u32;
                if lanes == 64 {
                    wave.v[0][l] = flat % x;
                    if ids >= 2 {
                        wave.v[1][l] = flat / x % y;
                    }
                    if ids >= 3 {
                        wave.v[2][l] = flat / (x * y);
                    }
                } else {
                    wave.v[0][l] = flat;
                }
            }
            wave
        })
        .collect();
    let mut steps = 0;
    let mut cut = false;
    loop {
        let mut moved = false;
        for w in &mut ws {
            while !w.done && !w.at_barrier {
                step(&mut g, w)?;
                moved = true;
                steps += 1;
                if steps > STEPS {
                    cut = true;
                    w.done = true;
                }
            }
        }
        if ws.iter().all(|w| w.done) {
            break;
        }
        if ws.iter().all(|w| w.done || w.at_barrier) {
            for w in &mut ws {
                w.at_barrier = false;
            }
        } else if !moved {
            return Err("stuck".into());
        }
    }
    Ok(Run {
        events: g.events,
        lds: g.lds,
        cut,
    })
}

fn branch(g: &Group, w: &mut Wave, inst: &Instruction) -> Result<(), String> {
    let imm = inst.words[0] as u16 as i16;
    let t = (inst.offset as i64 + 4 + 4 * i64::from(imm)) as usize;
    w.pc = *g.at.get(&t).ok_or("branch target")?;
    Ok(())
}

fn step(g: &mut Group, w: &mut Wave) -> Result<(), String> {
    let inst = g.list.get(w.pc).ok_or("ran off the code")?;
    w.pc += 1;
    let name = inst.name().unwrap_or("?");
    let f = inst.fields(g.wave64);
    let r = step_with(g, w, inst, name, &f);
    if std::env::var_os("MACBOX_DUAL_TRACE").is_some() && w.trace {
        eprintln!("T{} {:#06x} {:<50} exec={:016x} scc={} s9={} s10={} s11={} s20={} s28={}", w.lanes, inst.offset, inst.text(g.wave64), w.exec(), u8::from(w.scc), w.s[9], w.s[10], w.s[11], w.s[20], w.s[28]);
    }
    r
}

fn step_with(g: &mut Group, w: &mut Wave, inst: &Instruction, name: &str, f: &Fields) -> Result<(), String> {
    let f = f.clone();
    match inst.encoding {
        Encoding::Sopp => sopp(g, w, inst, name),
        Encoding::Sop1 | Encoding::Sop2 | Encoding::Sopc | Encoding::Sopk => salu(g, w, inst, name, &f),
        Encoding::Smem => {
            let Fields::Smem {
                data,
                base,
                offset,
                soffset,
                ..
            } = &f
            else {
                return Err("smem".into());
            };
            let mut key = w.sval(base);
            key.push(*offset as u32);
            key.push(w.s1(soffset));
            if let Some(d @ Operand::Scalar { dwords, .. }) = data {
                let vals: Vec<u32> = (0..u32::from(*dwords))
                    .map(|i| {
                        let mut k = key.clone();
                        k.push(i);
                        k.push(0x5111);
                        small(hash(name, &k))
                    })
                    .collect();
                w.set_s(d, &vals);
            }
            Ok(())
        }
        Encoding::Vop1 | Encoding::Vop2 | Encoding::Vopc | Encoding::Vop3 | Encoding::Vop3p => {
            let Fields::Valu(v) = f else { return Err("valu".into()) };
            valu(w, inst, name, &v)
        }
        Encoding::Ds => {
            let watch = std::env::var("MACBOX_DUAL_LDS").ok().and_then(|v| v.parse::<usize>().ok());
            let before = watch.map(|i| g.lds[i]);
            let r = ds(g, w, name, &f);
            if let (Some(i), Some(b)) = (watch, before)
                && g.lds[i] != b
            {
                eprintln!("D{} wave {} {} {:#x}: {} -> {} exec={:x}", w.lanes, w.id, name, inst.offset, b, g.lds[i], w.exec());
            }
            r
        }
        Encoding::Mubuf | Encoding::Mtbuf | Encoding::Mimg | Encoding::Flat | Encoding::Global => vmem(g, w, name, &f),
        _ => Err(format!("unmodelled {name}")),
    }
}

fn sopp(g: &mut Group, w: &mut Wave, inst: &Instruction, name: &str) -> Result<(), String> {
    let take = match name {
        "s_branch" => true,
        "s_cbranch_scc0" => !w.scc,
        "s_cbranch_scc1" => w.scc,
        "s_cbranch_vccz" => w.mask(106) == 0,
        "s_cbranch_vccnz" => w.mask(106) != 0,
        "s_cbranch_execz" => w.exec() == 0,
        "s_cbranch_execnz" => w.exec() != 0,
        n if n.starts_with("s_endpgm") => {
            w.done = true;
            return Ok(());
        }
        "s_barrier" => {
            w.at_barrier = true;
            return Ok(());
        }
        n if n.starts_with("s_cbranch") => return Err(format!("unmodelled {n}")),
        _ => return Ok(()),
    };
    if take {
        branch(g, w, inst)?;
    }
    Ok(())
}

fn salu(g: &mut Group, w: &mut Wave, inst: &Instruction, name: &str, f: &Fields) -> Result<(), String> {
    let Fields::Sop { dst, src, imm } = f else {
        return Err("sop".into());
    };
    let a = src.first();
    let b = src.get(1);
    let a1 = a.map_or(0, |o| w.s1(o));
    let b1 = b.map_or(0, |o| w.s1(o));
    let a2 = a.map_or(0, |o| w.s2(o));
    let b2 = b.map_or(0, |o| w.s2(o));
    let k = imm.map_or(0, |i| i as i16 as i32 as u32);
    let set1 = |w: &mut Wave, x: u32| {
        if let Some(d) = dst {
            w.set_s(d, &[x]);
        }
    };
    let set2 = |w: &mut Wave, x: u64| {
        if let Some(d) = dst {
            w.set_s(d, &[x as u32, (x >> 32) as u32]);
        }
    };
    let wqm = |m: u64| (0..16).fold(0u64, |r, q| if m >> (4 * q) & 15 != 0 { r | 15 << (4 * q) } else { r });
    let logic32 = |op: &str, x: u32, y: u32| -> Option<u32> {
        Some(match op {
            "and" => x & y,
            "or" => x | y,
            "xor" => x ^ y,
            "andn2" => x & !y,
            "orn2" => x | !y,
            "nand" => !(x & y),
            "nor" => !(x | y),
            "xnor" => !(x ^ y),
            _ => return None,
        })
    };
    let logic64 = |op: &str, x: u64, y: u64| -> Option<u64> {
        Some(match op {
            "and" => x & y,
            "or" => x | y,
            "xor" => x ^ y,
            "andn2" => x & !y,
            "orn2" => x | !y,
            "nand" => !(x & y),
            "nor" => !(x | y),
            "xnor" => !(x ^ y),
            _ => return None,
        })
    };
    let base = name.trim_start_matches("s_");
    let (op, width) = base.rsplit_once('_').unwrap_or((base, ""));
    // EXEC operations.
    if let Some(op2) = name.strip_suffix("_saveexec_b64").or(name.strip_suffix("_wrexec_b64")) {
        let op2 = op2.trim_start_matches("s_");
        let e = w.exec();
        let new = match op2 {
            "andn1" => !a2 & e,
            "orn1" => !a2 | e,
            o => logic64(o, a2, e).ok_or(format!("unmodelled {name}"))?,
        };
        w.s[126] = new as u32;
        w.s[127] = (new >> 32) as u32;
        w.scc = new != 0;
        set2(w, if name.ends_with("_wrexec_b64") { new } else { e });
        return Ok(());
    }
    if let Some(op2) = name.strip_suffix("_saveexec_b32") {
        let e = u64::from(w.s[126]);
        let new = logic32(op2.trim_start_matches("s_"), a1, e as u32).ok_or(format!("unmodelled {name}"))?;
        w.s[126] = new;
        w.scc = new != 0;
        set1(w, e as u32);
        return Ok(());
    }
    match (op, width) {
        ("mov", "b32") | ("movk", "i32") => set1(w, if op == "movk" { k } else { a1 }),
        ("mov", "b64") => set2(w, a2),
        ("cmov", "b32") | ("cmovk", "i32") => {
            if w.scc {
                set1(w, if op == "cmovk" { k } else { a1 })
            }
        }
        ("cmov", "b64") => {
            if w.scc {
                set2(w, a2)
            }
        }
        ("cselect", "b32") => set1(w, if w.scc { a1 } else { b1 }),
        ("cselect", "b64") => set2(w, if w.scc { a2 } else { b2 }),
        ("not", "b32") => {
            let r = !a1;
            w.scc = r != 0;
            set1(w, r)
        }
        ("not", "b64") => {
            let r = !a2;
            w.scc = r != 0;
            set2(w, r)
        }
        ("wqm", "b32") => {
            let r = wqm(u64::from(a1)) as u32;
            w.scc = r != 0;
            set1(w, r)
        }
        ("wqm", "b64") => {
            let r = wqm(a2);
            w.scc = r != 0;
            set2(w, r)
        }
        (o, "b32") if logic32(o, 0, 0).is_some() => {
            let r = logic32(o, a1, b1).unwrap();
            w.scc = r != 0;
            set1(w, r)
        }
        (o, "b64") if logic64(o, 0, 0).is_some() => {
            let r = logic64(o, a2, b2).unwrap();
            w.scc = r != 0;
            set2(w, r)
        }
        ("bcnt1_i32", "b32") => {
            let r = a1.count_ones();
            w.scc = r != 0;
            set1(w, r)
        }
        ("bcnt1_i32", "b64") => {
            let r = a2.count_ones();
            w.scc = r != 0;
            set1(w, r)
        }
        ("ff1_i32", "b32") => set1(w, if a1 == 0 { u32::MAX } else { a1.trailing_zeros() }),
        ("ff1_i32", "b64") => set1(w, if a2 == 0 { u32::MAX } else { a2.trailing_zeros() }),
        ("add", "u32") => {
            let (r, c) = a1.overflowing_add(b1);
            w.scc = c;
            set1(w, r)
        }
        ("addc", "u32") => {
            let r = u64::from(a1) + u64::from(b1) + u64::from(w.scc);
            w.scc = r >> 32 != 0;
            set1(w, r as u32)
        }
        ("sub", "u32") => {
            let (r, c) = a1.overflowing_sub(b1);
            w.scc = c;
            set1(w, r)
        }
        ("subb", "u32") => {
            let r = u64::from(a1).wrapping_sub(u64::from(b1)).wrapping_sub(u64::from(w.scc));
            w.scc = r >> 32 != 0;
            set1(w, r as u32)
        }
        ("add", "i32") | ("addk", "i32") => {
            let y = if op == "addk" { k } else { b1 };
            let (r, o) = (a1 as i32).overflowing_add(y as i32);
            w.scc = o;
            if op == "addk" {
                let d = dst.as_ref().map_or(0, |d| w.s1(d));
                let (r, o) = (d as i32).overflowing_add(k as i32);
                w.scc = o;
                set1(w, r as u32)
            } else {
                set1(w, r as u32)
            }
        }
        ("sub", "i32") => {
            let (r, o) = (a1 as i32).overflowing_sub(b1 as i32);
            w.scc = o;
            set1(w, r as u32)
        }
        ("mul", "i32") => set1(w, a1.wrapping_mul(b1)),
        ("lshl", "b32") => {
            let r = a1.wrapping_shl(b1 & 31);
            w.scc = r != 0;
            set1(w, r)
        }
        ("lshr", "b32") => {
            let r = a1.wrapping_shr(b1 & 31);
            w.scc = r != 0;
            set1(w, r)
        }
        ("ashr", "i32") => {
            let r = ((a1 as i32) >> (b1 & 31)) as u32;
            w.scc = r != 0;
            set1(w, r)
        }
        ("lshl", "b64") => {
            let r = a2.wrapping_shl(b1 & 63);
            w.scc = r != 0;
            set2(w, r)
        }
        ("lshr", "b64") => {
            let r = a2.wrapping_shr(b1 & 63);
            w.scc = r != 0;
            set2(w, r)
        }
        ("getpc", "b64") => {
            let pc = g.list.get(w.pc).map_or(0, |i| i.offset) as u64;
            set2(w, g.pc_base + pc)
        }
        ("setpc", "b64") => {
            let t = a2.wrapping_sub(g.pc_base) as usize;
            w.pc = *g.at.get(&t).ok_or("setpc target")?;
        }
        _ => {
            // Compares.
            if let Some(c) = name.strip_prefix("s_cmp_").or(name.strip_prefix("s_cmpk_")) {
                let y = if name.starts_with("s_cmpk_") { k } else { b1 };
                let x = if name.starts_with("s_cmpk_") {
                    dst.as_ref().or(a).map_or(0, |o| w.s1(o))
                } else {
                    a1
                };
                let (cmp, ty) = c.split_once('_').unwrap_or((c, ""));
                let (x, y): (i128, i128) = match ty {
                    "i32" => (i128::from(x as i32), i128::from(y as i32)),
                    "u64" => (i128::from(a2), i128::from(b2)),
                    _ => (i128::from(x), i128::from(y)),
                };
                w.scc = match cmp {
                    "eq" => x == y,
                    "lg" => x != y,
                    "gt" => x > y,
                    "ge" => x >= y,
                    "lt" => x < y,
                    "le" => x <= y,
                    _ => hash(name, &[a1, b1]) & 1 != 0,
                };
                return Ok(());
            }
            if name.starts_with("s_waitcnt") || name.starts_with("s_setreg") || name == "s_version" {
                return Ok(());
            }
            // Anything else: a hash of its operands.
            let mut xs = Vec::new();
            for o in src {
                xs.extend(w.sval(o));
            }
            xs.push(k);
            if let Some(d @ Operand::Scalar { dwords, .. }) = dst {
                let vals: Vec<u32> = (0..u32::from(*dwords)).map(|i| hash(name, &[&xs[..], &[i]].concat()) as u32).collect();
                w.set_s(d, &vals);
            }
            if crate::ir::scc_effects(inst, 0).is_some_and(|e| e.1) {
                w.scc = hash(name, &[&xs[..], &[99]].concat()) & 1 != 0;
            }
        }
    }
    Ok(())
}

/// The lane a DPP16 control reads for lane `l` (`None`: out of its row).
fn dpp_lane(ctrl: u16, l: usize) -> Option<usize> {
    let row = l & !15;
    let r = l & 15;
    let c = usize::from(ctrl);
    Some(match c {
        0x000..=0x0FF => (l & !3) | (c >> (2 * (l & 3)) & 3),
        0x101..=0x10F => {
            let n = c & 15;
            if r + n < 16 { l + n } else { return None }
        }
        0x111..=0x11F => {
            let n = c & 15;
            if r >= n { l - n } else { return None }
        }
        0x121..=0x12F => row + ((r + 16 - (c & 15)) & 15),
        0x140 => row + (15 - r),
        0x141 => (l & !7) | (7 - (l & 7)),
        0x150..=0x15F => row + (c & 15),
        0x160..=0x16F => row + (r ^ (c & 15)),
        _ => return None,
    })
}

fn valu(w: &mut Wave, inst: &Instruction, name: &str, v: &Valu) -> Result<(), String> {
    let lanes = w.lanes;
    let exec = w.exec();
    match name {
        "v_readfirstlane_b32" => {
            let first = (0..lanes).find(|&l| exec >> l & 1 != 0).unwrap_or(0);
            let x = w.lval(&v.src[0], first)[0];
            w.set_s(v.dst.as_ref().ok_or("dst")?, &[x]);
            return Ok(());
        }
        "v_readlane_b32" => {
            let l = (w.s1(&v.src[1]) as usize) % lanes;
            let x = w.lval(&v.src[0], l)[0];
            w.set_s(v.dst.as_ref().ok_or("dst")?, &[x]);
            return Ok(());
        }
        "v_writelane_b32" => {
            let l = (w.s1(&v.src[1]) as usize) % lanes;
            let x = w.s1(&v.src[0]);
            if let Some(Operand::Vector { reg, .. }) = v.dst {
                w.v[usize::from(reg)][l] = x;
            }
            return Ok(());
        }
        _ => {}
    }
    // Lane-mask sources (their width is the wave's): a lane reads its bit.
    let mask_pos: Vec<bool> = match (inst.fields(true), inst.fields(false)) {
        (Fields::Valu(a), Fields::Valu(b)) => a
            .src
            .iter()
            .zip(&b.src)
            .map(|(x, y)| matches!((x, y), (Operand::Scalar { dwords: 2, .. }, Operand::Scalar { dwords: 1, .. })))
            .collect(),
        _ => vec![],
    };
    // Sources per lane, DPP applied to the first.
    let srcs = |w: &Wave, l: usize| -> Vec<Vec<u32>> {
        v.src
            .iter()
            .enumerate()
            .map(|(i, s)| {
                if mask_pos.get(i).copied().unwrap_or(false)
                    && let Operand::Scalar { code, .. } = s
                {
                    return vec![(w.mask(*code) >> l & 1) as u32];
                }
                if i == 0
                    && let Some(d) = v.dpp
                {
                    let from = match d {
                        Dpp::Row { ctrl, .. } => dpp_lane(ctrl, l),
                        Dpp::Lanes { sel, .. } => Some((l & !7) | (sel >> (3 * (l & 7)) & 7) as usize),
                    };
                    let fi = match d {
                        Dpp::Row { fi, .. } | Dpp::Lanes { fi, .. } => fi,
                    };
                    match from {
                        Some(m) if m < lanes && (fi || exec >> m & 1 != 0) => w.lval(s, m),
                        _ => vec![0],
                    }
                } else {
                    w.lval(s, l)
                }
            })
            .collect()
    };
    // DPP16 lanes the row and bank masks leave out keep their value.
    let dpp_on = |l: usize| match v.dpp {
        Some(Dpp::Row {
            row_mask, bank_mask, ..
        }) => row_mask >> (l / 16) & 1 != 0 && bank_mask >> ((l & 15) / 4) & 1 != 0,
        _ => true,
    };
    let dpp_off_to_zero = |l: usize| match v.dpp {
        Some(Dpp::Row { ctrl, bound_ctrl, .. }) => bound_ctrl && dpp_lane(ctrl, l).is_none_or(|m| exec >> m & 1 == 0),
        _ => false,
    };
    let mods = [
        u32::from(v.neg),
        u32::from(v.abs),
        u32::from(v.opsel),
        u32::from(v.clamp),
        u32::from(v.omod),
        u32::from(v.neg_hi),
        u32::from(v.opsel_hi),
        v.sdwa.map_or(0, |s| u32::from(s.dst_sel) | u32::from(s.dst_unused) << 4 | u32::from(s.src_sel[0]) << 8 | u32::from(s.src_sel[1]) << 12 | u32::from(s.sext) << 16),
    ];
    let compare = matches!(inst.encoding, Encoding::Vopc) || (inst.encoding == Encoding::Vop3 && inst.opcode < 0x100);
    let mut mask_out = 0u64;
    let mut carry_out = 0u64;
    let dst = v.dst;
    let mut writes: Vec<(usize, Vec<u32>)> = Vec::new();
    let mbcnt = name.starts_with("v_mbcnt");
    for l in 0..lanes {
        if exec >> l & 1 == 0 && !(name == "v_permlane16_b32" || name == "v_permlanex16_b32") {
            continue;
        }
        let ss = srcs(w, l);
        let flat: Vec<u32> = ss.iter().flatten().copied().collect();
        let old = match dst {
            Some(d @ Operand::Vector { .. }) => w.lval(&d, l),
            _ => vec![],
        };
        if compare {
            if hash(name, &[&flat[..], &mods[..]].concat()) & 1 != 0 {
                mask_out |= 1 << l;
            }
            continue;
        }
        let modded = mods.iter().any(|&m| m != 0) || v.dpp.is_some();
        let x = |i: usize| ss.get(i).map_or(0, |s| s[0]);
        let f64_of = |i: usize| {
            let s = ss.get(i).cloned().unwrap_or_default();
            f64::from_bits(u64::from(s.first().copied().unwrap_or(0)) | u64::from(s.get(1).copied().unwrap_or(0)) << 32)
        };
        // A 64-bit add: exact.
        if name == "v_add_f64" && !modded {
            let r = (f64_of(0) + f64_of(1)).to_bits();
            writes.push((l, vec![r as u32, (r >> 32) as u32]));
            continue;
        }
        // A move: exact also with DPP (the source lane is picked above).
        let exact: Option<u32> = if name == "v_mov_b32" && mods.iter().all(|&m| m == 0) {
            Some(x(0))
        } else if modded {
            None
        } else {
            match name {
                "v_cvt_f32_u32" => Some((x(0) as f32).to_bits()),
                "v_min_u32" => Some(x(0).min(x(1))),
                "v_mov_b32" => Some(x(0)),
                "v_add_nc_u32" => Some(x(0).wrapping_add(x(1))),
                "v_sub_nc_u32" => Some(x(0).wrapping_sub(x(1))),
                "v_and_b32" => Some(x(0) & x(1)),
                "v_or_b32" => Some(x(0) | x(1)),
                "v_xor_b32" => Some(x(0) ^ x(1)),
                "v_lshlrev_b32" => Some(x(1).wrapping_shl(x(0) & 31)),
                "v_lshrrev_b32" => Some(x(1).wrapping_shr(x(0) & 31)),
                "v_cndmask_b32" => {
                    let m = match v.src.get(2) {
                        Some(Operand::Scalar { code, .. }) => w.mask(*code),
                        Some(o) => {
                            let c = w.s1(o);
                            if lanes == 64 { i64::from(c as i32) as u64 } else { u64::from(c) }
                        }
                        None => w.mask(106),
                    };
                    Some(if m >> l & 1 != 0 { x(1) } else { x(0) })
                }
                "v_mbcnt_lo_u32_b32" => {
                    let below = if l >= 32 { u64::from(u32::MAX) } else { (1u64 << l) - 1 };
                    Some((u64::from(x(0)) & below).count_ones() + x(1))
                }
                "v_mbcnt_hi_u32_b32" => {
                    let below = if l >= 32 { (1u64 << (l - 32)) - 1 } else { 0 };
                    Some((u64::from(x(0)) & below).count_ones() + x(1))
                }
                "v_permlane16_b32" | "v_permlanex16_b32" => {
                    let sel = u64::from(x(1)) | u64::from(x(2)) << 32;
                    let r = l & 15;
                    let pick = (sel >> (4 * r) & 15) as usize;
                    let half = l & !31;
                    let row = if name == "v_permlanex16_b32" { (l & 16) ^ 16 } else { l & 16 };
                    let m = half | row | pick;
                    Some(w.lval(&v.src[0], m)[0])
                }
                _ => None,
            }
        };
        let _ = mbcnt;
        if (name == "v_permlane16_b32" || name == "v_permlanex16_b32") && exec >> l & 1 == 0 {
            continue;
        }
        let n = match dst {
            Some(Operand::Vector { dwords, .. }) => usize::from(dwords),
            _ => 1,
        };
        let vals: Vec<u32> = match exact {
            Some(r) => vec![r],
            None => {
                let mut cin = Vec::new();
                if let Some(Operand::Scalar { code, .. }) = v.src.get(2).filter(|_| name.ends_with("_co_ci_u32")) {
                    cin.push((w.mask(*code) >> l & 1) as u32);
                }
                if name.starts_with("v_div_fmas") {
                    cin.push((w.mask(106) >> l & 1) as u32);
                }
                (0..n).map(|i| hash(name, &[&flat[..], &mods[..], &old[..], &cin[..], &[i as u32]].concat()) as u32).collect()
            }
        };
        if v.carry.is_some() && hash(name, &[&flat[..], &[0xCA]].concat()) & 1 != 0 {
            carry_out |= 1 << l;
        }
        if !dpp_on(l) {
            continue;
        }
        let vals = if dpp_off_to_zero(l) { vec![0; vals.len()] } else { vals };
        writes.push((l, vals));
    }
    if compare {
        if let Some(Operand::Scalar { code, .. }) = dst {
            w.set_mask(code, mask_out);
        }
        return Ok(());
    }
    if std::env::var_os("MACBOX_DUAL_LANE").is_some() && w.trace {
        if let Some(Operand::Vector { reg, .. }) = dst {
            let bank = w.bank;
            for (l, vals) in &writes {
                let pick = std::env::var("MACBOX_DUAL_LANE").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1);
                let (cl, ok) = if w.lanes == 64 { (*l, *l == pick) } else if pick >= 32 { (*l, *l == pick - 32 && usize::from(reg) >= bank) } else { (*l, *l == pick && usize::from(reg) < bank) };
                if ok {
                    eprintln!("L{} {:<24} {:?}  | {}", w.lanes, name, vals, inst.text(w.lanes == 64));
                }
                let _ = cl;
            }
        }
    }
    match dst {
        Some(Operand::Vector { reg, .. }) => {
            for (l, vals) in writes {
                for (i, x) in vals.into_iter().enumerate() {
                    if let Some(r) = w.v.get_mut(usize::from(reg) + i) {
                        r[l] = x;
                    }
                }
            }
        }
        Some(d @ Operand::Scalar { .. }) => {
            // A scalar result of a vector instruction (not a compare): the
            // first active lane's.
            if let Some((_, vals)) = writes.first() {
                w.set_s(&d, vals);
            }
        }
        _ => {}
    }
    if let Some(Operand::Scalar { code, .. }) = v.carry {
        w.set_mask(code, carry_out);
    }
    Ok(())
}

fn ds(g: &mut Group, w: &mut Wave, name: &str, f: &Fields) -> Result<(), String> {
    let Fields::Ds {
        dst,
        addr,
        data,
        offset0,
        offset1,
        ..
    } = f
    else {
        return Err("ds".into());
    };
    let lanes = w.lanes;
    let exec = w.exec();
    let off = u32::from(*offset0) | u32::from(*offset1) << 8;
    let addr_of = |w: &Wave, l: usize| addr.as_ref().map_or(0, |a| w.lval(a, l)[0]);
    let lds_at = |a: u32| (a as usize / 4) & 16383;
    let mut out: Vec<(usize, Vec<u32>)> = Vec::new();
    if name == "ds_swizzle_b32" {
        for l in 0..lanes {
            if exec >> l & 1 == 0 {
                continue;
            }
            let o = off as usize;
            let m = if o & 0x8000 != 0 {
                (l & !3) | (o >> (2 * (l & 3)) & 3)
            } else {
                let (and, or, xor) = (o & 31, o >> 5 & 31, o >> 10 & 31);
                (l & !31) | ((((l & 31) & and) | or) ^ xor)
            };
            let srcop = data.first().or(addr.as_ref()).ok_or("swizzle source")?;
            let x = if exec >> m & 1 != 0 { w.lval(srcop, m)[0] } else { 0 };
            out.push((l, vec![x]));
        }
    } else if name == "ds_bpermute_b32" {
        for l in 0..lanes {
            if exec >> l & 1 == 0 {
                continue;
            }
            let m = (l & !31) | ((addr_of(w, l).wrapping_add(off) / 4) as usize & 31);
            let x = if exec >> m & 1 != 0 { w.lval(&data[0], m)[0] } else { 0 };
            out.push((l, vec![x]));
        }
    } else if name.starts_with("ds_read") || name.starts_with("ds_load") {
        let n = match dst {
            Some(Operand::Vector { dwords, .. }) => usize::from(*dwords),
            _ => 1,
        };
        let two = name.contains("read2") || name.contains("load_2");
        let scale = if name.contains("st64") { 64 } else { 1 } * if name.ends_with("b64") { 8 } else { 4 };
        for l in 0..lanes {
            if exec >> l & 1 == 0 {
                continue;
            }
            let a = addr_of(w, l);
            let vals = if two {
                let half = n / 2;
                let mut v = Vec::new();
                for (k, o) in [u32::from(*offset0), u32::from(*offset1)].into_iter().enumerate() {
                    let _ = k;
                    for i in 0..half {
                        v.push(g.lds[lds_at(a + o * scale + 4 * i as u32)]);
                    }
                }
                v
            } else {
                (0..n).map(|i| g.lds[lds_at(a + off + 4 * i as u32)]).collect()
            };
            out.push((l, vals));
        }
    } else if name.starts_with("ds_write") || name.starts_with("ds_store") {
        let two = name.contains("write2") || name.contains("store_2");
        let scale = if name.contains("st64") { 64 } else { 1 } * if name.ends_with("b64") { 8 } else { 4 };
        for l in 0..lanes {
            if exec >> l & 1 == 0 {
                continue;
            }
            let a = addr_of(w, l);
            if two {
                for (k, o) in [u32::from(*offset0), u32::from(*offset1)].into_iter().enumerate() {
                    let d = w.lval(&data[k], l);
                    for (i, x) in d.into_iter().enumerate() {
                        let at = lds_at(a + o * scale + 4 * i as u32);
                        g.lds[at] = x;
                        if std::env::var("MACBOX_DUAL_LDS").ok().and_then(|v| v.parse::<usize>().ok()) == Some(at) {
                            eprintln!("W{} lane {l} addr {a} k {k} data reg {:?} = {x}", w.lanes, data[k]);
                        }
                    }
                }
            } else {
                let d = w.lval(&data[0], l);
                let width = if name.ends_with("b8") || name.ends_with("byte") { 1 } else if name.ends_with("b16") || name.ends_with("short") { 2 } else { 4 };
                let copy = match data.first() {
                    Some(Operand::Vector { reg, .. }) if usize::from(*reg) >= w.bank => 1,
                    _ => 0,
                };
                for (i, x) in d.into_iter().enumerate() {
                    let at = lds_at(a + off + 4 * i as u32);
                    g.lds[at] = if width == 4 { x } else { hash("lds_part", &[g.lds[at], x, (a + off) & 3, width]) as u32 };
                    if std::env::var("MACBOX_DUAL_LDS").ok().and_then(|v| v.parse::<usize>().ok()) == Some(at) {
                        eprintln!("D{} wave {} lane {} {} = {}", w.lanes, w.id, if w.lanes == 64 { l } else { l + 32 * copy }, name, g.lds[at]);
                    }
                }
            }
        }
    } else if name.starts_with("ds_") && !name.starts_with("ds_nop") {
        // LDS atomics, lanes in order.
        for l in 0..lanes {
            if exec >> l & 1 == 0 {
                continue;
            }
            let at = lds_at(addr_of(w, l) + off);
            let old = g.lds[at];
            let d: Vec<u32> = data.iter().flat_map(|x| w.lval(x, l)).collect();
            let x = d.first().copied().unwrap_or(0);
            let base = name.trim_end_matches("_rtn_u32").trim_end_matches("_u32").trim_end_matches("_rtn_b32").trim_end_matches("_b32");
            g.lds[at] = match base {
                "ds_add" => old.wrapping_add(x),
                "ds_sub" => old.wrapping_sub(x),
                "ds_and" => old & x,
                "ds_or" => old | x,
                "ds_xor" => old ^ x,
                "ds_min" => old.min(x),
                "ds_max" => old.max(x),
                "ds_wrxchg" => x,
                _ => hash(name, &[old, x, d.get(1).copied().unwrap_or(0)]) as u32,
            };
            if dst.is_some() {
                out.push((l, vec![old]));
            }
        }
    }
    if let Some(Operand::Vector { reg, .. }) = dst {
        for (l, vals) in out {
            if std::env::var_os("MACBOX_DUAL_LANE").is_some() && w.trace && l == lane_pick(w) && (w.lanes == 64 || usize::from(*reg) < w.bank) {
                eprintln!("L{} {:<24} {:?}", w.lanes, name, vals);
            }
            for (i, x) in vals.into_iter().enumerate() {
                if let Some(r) = w.v.get_mut(usize::from(*reg) + i) {
                    r[l] = x;
                }
            }
        }
    }
    Ok(())
}

fn vmem(g: &mut Group, w: &mut Wave, name: &str, f: &Fields) -> Result<(), String> {
    let lanes = w.lanes;
    let exec = w.exec();
    let (key_of, data, dst): (Box<dyn Fn(&Wave, usize) -> Vec<u32>>, Option<Operand>, Option<Operand>) = match f {
        Fields::Buffer {
            data,
            addr,
            rsrc,
            soffset,
            offset,
            offen,
            idxen,
            format,
            ..
        } => {
            let (addr, rsrc, soffset, offset, uses, fmt) = (*addr, *rsrc, *soffset, *offset, *offen || *idxen, *format);
            (
                Box::new(move |w: &Wave, l: usize| {
                    let mut k = w.sval(&rsrc);
                    if uses {
                        k.extend(w.lval(&addr, l));
                    }
                    k.extend([w.s1(&soffset), u32::from(offset), u32::from(fmt.unwrap_or(0))]);
                    k
                }),
                *data,
                *data,
            )
        }
        Fields::Image {
            data,
            addr,
            rsrc,
            sampler,
            dmask,
            dim,
            ..
        } => {
            let (addr, rsrc, sampler, dmask, dim) = (addr.clone(), *rsrc, *sampler, *dmask, *dim);
            (
                Box::new(move |w: &Wave, l: usize| {
                    let mut k = w.sval(&rsrc);
                    if let Some(s) = &sampler {
                        k.extend(w.sval(s));
                    }
                    for a in &addr {
                        k.extend(w.lval(a, l));
                    }
                    k.extend([u32::from(dmask), u32::from(dim)]);
                    k
                }),
                Some(*data),
                Some(*data),
            )
        }
        Fields::Flat {
            dst,
            addr,
            data,
            saddr,
            offset,
            ..
        } => {
            let (addr, saddr, offset) = (*addr, *saddr, *offset);
            (
                Box::new(move |w: &Wave, l: usize| {
                    let mut k = Vec::new();
                    if let Some(a) = &addr {
                        k.extend(w.lval(a, l));
                    }
                    if let Some(s) = &saddr {
                        k.extend(w.sval(s));
                    }
                    k.push(offset as u32);
                    k
                }),
                *data,
                *dst,
            )
        }
        _ => return Err("vmem".into()),
    };
    let store = name.contains("store") || name.contains("_st_");
    let atomic = name.contains("atomic");
    let load = !store && !atomic;
    let mut out: Vec<(usize, Vec<u32>)> = Vec::new();
    for l in 0..lanes {
        if exec >> l & 1 == 0 {
            continue;
        }
        let key = key_of(w, l);
        let n = match if load { dst } else { data } {
            Some(Operand::Vector { dwords, .. }) => usize::from(dwords),
            _ => 1,
        };
        if load {
            let vals = (0..n)
                .map(|i| {
                    let mut k = key.clone();
                    k.push(i as u32);
                    *g.mem.get(&k).unwrap_or(&small(hash(name, &k)))
                })
                .collect();
            out.push((l, vals));
        } else {
            let d = data.map_or(vec![], |x| w.lval(&x, l));
            if std::env::var_os("MACBOX_DUAL_EVENTS").is_some() {
                let copy = match data {
                    Some(Operand::Vector { reg, .. }) if usize::from(reg) >= w.bank => 1,
                    _ => 0,
                };
                eprintln!("E{} event {} wave {} lane {} data {:?} {}", w.lanes, g.events.len(), w.id, if w.lanes == 64 { l } else { l + 32 * copy }, data, name);
            }
            g.events.push((name.to_owned(), [&key[..], &d[..]].concat()));
            if store {
                for (i, x) in d.iter().enumerate() {
                    let mut k = key.clone();
                    k.push(i as u32);
                    g.mem.insert(k, *x);
                }
            } else {
                let mut k = key.clone();
                k.push(0);
                let old = *g.mem.get(&k).unwrap_or(&(hash("mem", &k) as u32));
                let new = if name.contains("_add") { old.wrapping_add(d[0]) } else { hash(name, &[old, d[0]]) as u32 };
                g.mem.insert(k, new);
                out.push((l, vec![old]));
            }
        }
    }
    let returns = load || (atomic && match f {
        Fields::Buffer { cache, .. } | Fields::Image { cache, .. } | Fields::Flat { cache, .. } => cache.glc,
        _ => false,
    });
    if returns && let Some(Operand::Vector { reg, .. }) = (if load { dst } else { data }) {
        for (l, vals) in out {
            if std::env::var_os("MACBOX_DUAL_LANE").is_some() && w.trace && l == lane_pick(w) && (w.lanes == 64 || (usize::from(reg) < w.bank) == (lane_want() < 32)) {
                eprintln!("L{} {:<24} {:?}  | key {:?}", w.lanes, name, vals, key_of(w, l));
            }
            for (i, x) in vals.into_iter().enumerate() {
                if let Some(r) = w.v.get_mut(usize::from(reg) + i) {
                    r[l] = x;
                }
            }
        }
    }
    Ok(())
}

/// Runs `native` and its dual-lane rewrite on `seeds`; `Ok(None)` where they
/// do the same, else the first difference.
pub fn compare(native: &NativeProgram, seeds: &[u64]) -> Result<Option<String>, String> {
    let dual = super::dual::rewrite(native).map_err(|e| format!("not rewritten: {e}"))?;
    let base = (dual.code.len() - native.patched_code().len()) as u64;
    for &seed in seeds {
        let a = run_at(native, seed, base)?;
        let b = run(&dual, seed)?;
        if a.cut || b.cut {
            // Both stopped by the step limit (at different points: the two
            // run different instruction counts): the effects both made.
            let n = a.events.len().min(b.events.len());
            if let Some((i, (x, y))) = a.events[..n].iter().zip(&b.events[..n]).enumerate().find(|(_, (x, y))| x != y) {
                return Ok(Some(format!("seed {seed:#x}: effect {i} differs (cut): {x:?} / {y:?}")));
            }
            continue;
        }
        if a.events.len() != b.events.len() {
            return Ok(Some(format!("seed {seed:#x}: {} effects, dual {}", a.events.len(), b.events.len())));
        }
        if let Some((i, (x, y))) = a.events.iter().zip(&b.events).enumerate().find(|(_, (x, y))| x != y) {
            return Ok(Some(format!("seed {seed:#x}: effect {i} differs: {x:?} / {y:?}")));
        }
        if a.lds != b.lds {
            let i = a.lds.iter().zip(&b.lds).position(|(x, y)| x != y).unwrap_or(0);
            return Ok(Some(format!("seed {seed:#x}: LDS dword {i} differs")));
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dxbc::{Container, FourCC};

    /// `MACBOX_DUAL_CHECK_DIR=<folder of containers>` (and optionally
    /// `MACBOX_DUAL_CHECK_ONLY=<file of names>`): every wave64 compute
    /// program the rewrite takes, run both ways ([`compare`]); a line per
    /// program, and the test fails on any difference.
    #[test]
    fn dual_lanes_do_what_the_console_wave_does() {
        let Some(dir) = std::env::var_os("MACBOX_DUAL_CHECK_DIR") else {
            return;
        };
        let only: Option<std::collections::HashSet<String>> = std::env::var_os("MACBOX_DUAL_CHECK_ONLY")
            .map(|f| std::fs::read_to_string(f).unwrap().lines().map(|l| l.trim().to_owned()).collect());
        let mut files = Vec::new();
        let mut stack = vec![std::path::PathBuf::from(dir)];
        while let Some(d) = stack.pop() {
            for e in std::fs::read_dir(&d).unwrap().flatten() {
                let p = e.path();
                if p.is_dir() {
                    stack.push(p);
                } else if only.as_ref().is_none_or(|o| o.contains(p.file_stem().unwrap().to_str().unwrap())) {
                    files.push(p);
                }
            }
        }
        files.sort();
        let jobs: usize = std::env::var("MACBOX_DUAL_CHECK_JOBS").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
        let next = std::sync::atomic::AtomicUsize::new(0);
        let results = std::sync::Mutex::new(Vec::new());
        std::thread::scope(|sc| {
            for _ in 0..jobs.max(1) {
                sc.spawn(|| loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(p) = files.get(i) else { break };
                    let Ok(bytes) = std::fs::read(p) else { continue };
                    let Ok(c) = Container::parse(&bytes) else { continue };
                    let Some(dxil) = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)) else { continue };
                    let Ok(progs) = crate::native_programs(dxil.data) else { continue };
                    let Some(n) = progs.into_iter().find(|p| p.stage == crate::native::HwStage::Cs && p.wave64) else {
                        continue;
                    };
                    let name = p.file_stem().unwrap().to_string_lossy().into_owned();
                    if std::env::var_os("MACBOX_DUAL_LIST").is_some()
                        && let Ok(d) = super::super::dual::rewrite(&n)
                    {
                        for (tag, code, w64) in [("O", &n.code, true), ("R", &d.code, false)] {
                            let mut o = 0usize;
                            while o < code.len() {
                                let Ok(i) = super::super::instruction(code, o) else { break };
                                eprintln!("{tag} {o:#x}: {}", i.text(w64));
                                o += 4 * i.words.len();
                            }
                        }
                    }
                    let r = compare(&n, &[1, 0x9E37_79B9_7F4A_7C15, 0xDEAD_BEEF]);
                    let line = match &r {
                        Ok(None) => format!("{name}\tsame"),
                        Ok(Some(d)) => format!("{name}\tDIFFERS\t{d}"),
                        Err(e) => format!("{name}\tskipped\t{e}"),
                    };
                    eprintln!("{line}");
                    results.lock().unwrap().push(r.map(|x| x.is_none()));
                });
            }
        });
        let results = results.into_inner().unwrap();
        let same = results.iter().filter(|r| matches!(r, Ok(true))).count();
        let differ = results.iter().filter(|r| matches!(r, Ok(false))).count();
        let skipped = results.iter().filter(|r| r.is_err()).count();
        eprintln!("dual check: {same} same, {differ} differ, {skipped} skipped");
        assert_eq!(differ, 0);
    }
}
