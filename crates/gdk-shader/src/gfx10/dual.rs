//! Mac: a console wave64 compute program as a wave32 program whose lanes
//! each hold two console lanes ("dual lanes", `emit::Options::halves_dual`).
//!
//! A host of 32-lane waves runs a console wave64 as two host waves (the
//! halves, `emit::lower::halves`), and whatever one half reads of the other
//! needs group-shared memory and group barriers, which only some places of
//! a program allow. Here one host wave runs the whole console wave instead:
//! host lane `n` holds console lane `n` (copy 0) and console lane `32 + n`
//! (copy 1). The program is rewritten, machine code to machine code, into a
//! wave32 program that does what the console's wave did:
//!
//! * every vector instruction runs twice, copy 0's under the console EXEC's
//!   low dword, copy 1's under its high dword, copy 1 on VGPRs `v[n + K]`
//!   (`K` the program's VGPR count);
//! * the console's EXEC is kept in two SGPRs (`E`, `E + 1`); EXEC itself
//!   holds `E`, `E + 1` or, between vector instructions and at every block
//!   boundary and branch, their union `U` (so "no lane left" tests both);
//! * a lane mask (compare and carry results, VCC, saved EXEC) holds copy 0's
//!   lanes in its low dword and copy 1's in its high dword, as the console's
//!   64-bit mask does; copy 1's instruction gets its mask's high dword moved
//!   into the low one's place around it (scalar moves: renames in SSA);
//! * 64-bit scalar bitwise operations become two 32-bit ones, their SCC the
//!   union's; counts and searches of a mask keep their form (in wave32 each
//!   dword is a mask read as data: a ballot, over the whole console wave);
//! * cross-lane reads name the copy that holds the console lane:
//!   `v_readfirstlane` the low copy's first lane if any, `v_readlane` and
//!   `v_writelane` the copy of lane `l` (as `l & 31`), `v_mbcnt_lo/hi` the
//!   bits below the console lane. DPP rows, DPP8, `ds_swizzle`,
//!   `ds_bpermute` and `v_permlane(x)16` act within 32 lanes in wave64
//!   already: each copy alone, unchanged (a DPP row mask's rows 2 and 3 are
//!   copy 1's rows 0 and 1).
//!
//! The host group has half the console's threads, flat (`numthreads(N/2,
//! 1, 1)`): a prologue computes each copy's console thread ids from the host
//! lane's flat id (console flat id `64 (h / 32) + 32 copy + h % 32`).
//!
//! Anything this does not know (scratch, GDS and wave-ordered LDS
//! operations, a group not a multiple of 64 threads, more than 127 VGPRs,
//! literals in 64-bit scalar mask operations, indirect jumps, hardware
//! registers) leaves the program to the halves: [`rewrite`] answers why.

use super::fields::{Dpp, Fields, Operand};
use super::{Encoding, Instruction, decode, opcodes};
use crate::native::{ComputeIo, HwStage, NativeProgram, StageIo};

/// Why a program stays in halves.
pub type Why = &'static str;

const VCC: u32 = 106;
const NULL: u32 = 125;
const EXEC: u32 = 126;
const EXEC_HI: u32 = 127;
/// Operand codes: inline 0 and 1, -1.
const ZERO: u32 = 128;
const ONE: u32 = 129;
const MINUS_ONE: u32 = 193;
const LITERAL: u32 = 255;

fn opcode(table: &[(u16, &str)], name: &str) -> u32 {
    let at = table.iter().position(|&(_, n)| n == name);
    u32::from(table[at.unwrap_or_else(|| panic!("no opcode {name}"))].0)
}

fn sop1(name: &str, dst: u32, src: u32) -> u32 {
    0xBE80_0000 | dst << 16 | opcode(opcodes::SOP1, name) << 8 | src
}

fn sop2(name: &str, dst: u32, a: u32, b: u32) -> u32 {
    0x8000_0000 | opcode(opcodes::SOP2, name) << 23 | dst << 16 | b << 8 | a
}

fn sopc(name: &str, a: u32, b: u32) -> u32 {
    0xBF00_0000 | opcode(opcodes::SOPC, name) << 16 | b << 8 | a
}

fn vop2(name: &str, dst: u32, src0: u32, vsrc1: u32) -> u32 {
    opcode(opcodes::VOP2, name) << 25 | dst << 17 | vsrc1 << 9 | src0
}

/// A VOP3-only opcode, or a VOP2/VOP1 opcode in its VOP3 form.
fn vop3(op: u32, dst: u32, s: [u32; 3]) -> [u32; 2] {
    [0xD400_0000 | op << 16 | dst, s[0] | s[1] << 9 | s[2] << 18]
}

fn vgpr(n: u32) -> u32 {
    256 + n
}

/// What EXEC holds.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Holds {
    Union,
    Low,
    High,
    /// At a block start or after an EXEC write: whatever the way in left
    /// (nothing reads EXEC before a vector instruction or an EXEC test sets
    /// it).
    Unknown,
}

/// One output item: words, or a branch to a console offset.
enum Item {
    Word(u32),
    Branch { op: u32, target: usize },
    /// The program's own `s_getpc_b64` of the pair at `reg`, at console
    /// offset `orig`: the address the console's would read, in the copy of
    /// the console code appended after the rewritten code (constant tables
    /// the compiler put after its code are read through it).
    Pc { reg: u32, orig: usize },
}

/// Words of a relocated `s_getpc_b64` (it, `s_add_u32`, its literal,
/// `s_addc_u32`).
const PC: usize = 4;

/// Words of a far jump (`s_getpc_b64`, `s_add_u32`, `s_addc_u32`,
/// `s_setpc_b64`: the form `gfx10::far_jump` reads), and of a conditional
/// branch made far (the inverse condition over a far jump).
const FAR: usize = 5;

struct Out {
    items: Vec<Item>,
    k: u32,
    /// Programs of more than 127 VGPRs: copy 1's VGPRs are named through a
    /// bank marker before each of its instructions (`gfx10::BANK_MARKER`),
    /// not in the encoding (which holds 256).
    banked: bool,
    /// Console EXEC (pair), its union, SCC's save, temporaries.
    e: u32,
    u: u32,
    ts: u32,
    t: [u32; 3],
    tm: [u32; 2],
    /// Copies of scalar sources that a swapped mask register would hide.
    tc: [u32; 2],
    /// A pair for the console EXEC rebuilt in the block that reads it as
    /// data (`fresh_exec`), if one is free.
    fp: Option<u32>,
    /// While a scalar instruction is rewritten: the pair its EXEC sources
    /// read instead of `E`.
    src_exec: Option<u32>,
    holds: Holds,
    union_stale: bool,
    /// Whether SCC is read before written after the instruction at hand.
    scc_live: bool,
    /// Vector instructions with no lane mask and no scalar result, both
    /// copies' words: run as every copy-0 instruction, then every copy-1
    /// one (the copies' VGPRs are apart, and nothing else is written).
    batch: Vec<(Vec<u32>, Vec<u32>)>,
}

impl Out {
    fn w(&mut self, word: u32) {
        if !self.batch.is_empty() {
            self.flush();
        }
        self.items.push(Item::Word(word));
    }

    fn ws(&mut self, words: &[u32]) {
        for &w in words {
            self.w(w);
        }
    }

    fn flush(&mut self) {
        if self.batch.is_empty() {
            return;
        }
        let batch = std::mem::take(&mut self.batch);
        self.hold_now(Holds::Low);
        for (low, _) in &batch {
            self.ws(low);
        }
        self.hold_now(Holds::High);
        for (_, high) in &batch {
            self.high(high);
        }
    }

    /// How far copy 1's VGPRs are moved in its encoding (0 when banked).
    fn kshift(&self) -> u32 {
        if self.banked { 0 } else { self.k }
    }

    /// A copy-1 instruction's words, after its bank marker when banked.
    fn high(&mut self, words: &[u32]) {
        if self.banked {
            self.ws(&[0xBF80_0000 | 0x8000 | self.k]);
        }
        self.ws(words);
    }

    fn mov(&mut self, dst: u32, src: u32) {
        self.w(sop1("s_mov_b32", dst, src));
    }

    fn save_scc(&mut self) {
        if self.scc_live {
            self.w(sop2("s_cselect_b32", self.ts, ONE, ZERO));
        }
    }

    fn restore_scc(&mut self) {
        if self.scc_live {
            self.w(sopc("s_cmp_lg_u32", self.ts, ZERO));
        }
    }

    /// EXEC as `want`; the union worked out again if the console EXEC
    /// changed (SCC kept).
    fn hold(&mut self, want: Holds) {
        self.flush();
        self.hold_now(want);
    }

    fn hold_now(&mut self, want: Holds) {
        if want == Holds::Union && self.union_stale {
            self.save_scc();
            self.w(sop2("s_or_b32", self.u, self.e, self.e + 1));
            self.restore_scc();
            self.union_stale = false;
            self.holds = Holds::Low; // force the move below
        }
        if self.holds != want {
            let src = match want {
                Holds::Union | Holds::Unknown => self.u,
                Holds::Low => self.e,
                Holds::High => self.e + 1,
            };
            self.mov(EXEC, src);
            self.holds = want;
        }
    }

    /// After an instruction wrote the console EXEC's pair through `E`.
    fn exec_written(&mut self) {
        // The union only where an EXEC test needs it; EXEC itself no longer
        // holds anything of the new value.
        self.flush();
        self.union_stale = true;
        self.holds = Holds::Unknown;
    }
}

/// `native` (a wave64 compute program) as a wave32 program of dual lanes,
/// or why not.
pub fn rewrite(native: &NativeProgram) -> Result<NativeProgram, Why> {
    if native.stage != HwStage::Cs || !native.wave64 {
        return Err("not a wave64 compute program");
    }
    let StageIo::Cs(io) = &native.io else {
        return Err("not a wave64 compute program");
    };
    let [x, y, z] = io.threads;
    let threads = x * y * z;
    if threads == 0 || !threads.is_multiple_of(64) {
        return Err("a group that is not whole console waves");
    }
    if !x.is_power_of_two() || !y.is_power_of_two() {
        return Err("a group shape that is not a power of two");
    }
    if io.rsrc2 & 1 != 0 {
        return Err("scratch memory");
    }
    let k = u32::from(native.vgprs.max(1));
    if 2 * k > 510 {
        return Err("more than 255 VGPRs");
    }
    let banked = 2 * k + 2 > 256;
    let code = native.patched_code();
    let list = decode(&code).map_err(|_| "code that does not decode")?;

    // SGPRs the program touches, and the ones the hardware sets.
    let mut used = [false; 128];
    for s in used.iter_mut().take(usize::from(io.initialized_sgprs())) {
        *s = true;
    }
    for inst in &list {
        let mut note = |op: &Operand| {
            if let Operand::Scalar { code, dwords } = *op {
                for c in code..code.saturating_add(dwords) {
                    if let Some(s) = used.get_mut(usize::from(c)) {
                        *s = true;
                    }
                }
            }
        };
        for wave64 in [true, false] {
            match inst.fields(wave64) {
                Fields::Sop { dst, src, .. } => {
                    dst.iter().chain(&src).for_each(&mut note);
                }
                Fields::Smem {
                    data,
                    base,
                    soffset,
                    ..
                } => {
                    data.iter().chain([&base, &soffset]).for_each(&mut note);
                }
                Fields::Valu(v) => {
                    v.dst.iter().chain(&v.carry).chain(&v.src).for_each(&mut note);
                }
                Fields::Buffer { rsrc, soffset, .. } => {
                    note(&rsrc);
                    note(&soffset);
                }
                Fields::Image { rsrc, sampler, .. } => {
                    note(&rsrc);
                    sampler.iter().for_each(&mut note);
                }
                Fields::Flat { saddr, .. } => saddr.iter().for_each(&mut note),
                _ => {}
            }
        }
    }
    // The trap temporaries first (a compute program does not use them),
    // then SGPRs the program leaves alone.
    let free: Vec<u32> = (108..124u32)
        .chain((0..106u32).rev())
        .filter(|&s| !used[s as usize])
        .collect();
    let e = free
        .iter()
        .copied()
        .find(|&s| s % 2 == 0 && free.contains(&(s + 1)))
        .ok_or("no free SGPRs")?;
    let mut singles = free.iter().copied().filter(|&s| s != e && s != e + 1);
    let mut take = || singles.next().ok_or("no free SGPRs");
    let (u, ts) = (take()?, take()?);
    let t = [take()?, take()?, take()?];
    let tm = [take()?, take()?];
    let tc = [take()?, take()?];
    // A pair for far jumps, if the code needs one.
    let far_pair = free
        .iter()
        .copied()
        .filter(|&s| s != e && s != e + 1 && ![u, ts].contains(&s) && !t.contains(&s) && !tm.contains(&s) && !tc.contains(&s))
        .find(|&s| s % 2 == 0 && free.contains(&(s + 1)) && ![u, ts].contains(&(s + 1)) && !t.contains(&(s + 1)) && !tm.contains(&(s + 1)) && !tc.contains(&(s + 1)));
    let taken = |s: u32| s == e || s == e + 1 || [u, ts].contains(&s) || t.contains(&s) || tm.contains(&s) || tc.contains(&s) || far_pair.is_some_and(|f| s == f || s == f + 1);
    let fp = free.iter().copied().find(|&s| s % 2 == 0 && free.contains(&(s + 1)) && !taken(s) && !taken(s + 1));

    // Block starts: branch targets and what follows a branch or an end.
    let mut leaders = std::collections::BTreeSet::new();
    leaders.insert(0usize);
    // The compiler's own far jumps (`s_setpc_b64` after `s_getpc_b64` and
    // an add): their targets, to be branched to as the code moves.
    let mut far_to = std::collections::HashMap::new();
    for (i, inst) in list.iter().enumerate() {
        if inst.name() == Some("s_setpc_b64") {
            let flow = super::control(inst, code.len(), |at| list[..list.partition_point(|x| x.offset < at)].last())
                .map_err(|_| "an indirect jump")?;
            let super::Flow::Jump(t) = flow else {
                return Err("an indirect jump");
            };
            far_to.insert(inst.offset, t);
            leaders.insert(t);
            if let Some(next) = list.get(i + 1) {
                leaders.insert(next.offset);
            }
        }
    }
    for (i, inst) in list.iter().enumerate() {
        let name = inst.name().ok_or("an unknown opcode")?;
        if inst.encoding == Encoding::Sopp {
            if let Some(target) = branch_target(inst, name) {
                leaders.insert(target);
            }
            if (name.starts_with("s_branch") || name.starts_with("s_cbranch") || name.starts_with("s_endpgm"))
                && let Some(next) = list.get(i + 1)
            {
                leaders.insert(next.offset);
            }
        }
    }

    let mut o = Out {
        items: Vec::new(),
        k,
        banked,
        e,
        u,
        ts,
        t,
        tm,
        tc,
        fp,
        src_exec: None,
        holds: Holds::Union,
        union_stale: false,
        scc_live: true,
        batch: Vec::new(),
    };
    let live = scc_live(&list, &far_to, native.vgprs)?;
    let counts = f64_counts(&list);
    let scc_into: std::collections::HashMap<usize, bool> =
        list.iter().zip(&live).map(|(x, l)| (x.offset, l.0)).collect();
    if banked {
        prologue_banked(&mut o, io, k);
    } else {
        prologue(&mut o, io, k);
    }
    let mut at = std::collections::HashMap::new();
    for (i, inst) in list.iter().enumerate() {
        let name = inst.name().ok_or("an unknown opcode")?;
        // Inserted code before the instruction keeps SCC if it is live into
        // it; inserted code after it, if live out of it.
        o.scc_live = live[i].0;
        if leaders.contains(&inst.offset) {
            o.flush();
            o.holds = Holds::Unknown;
        }
        at.insert(inst.offset, o.items.len());
        // Within and after the instruction's own code: live in or out.
        o.scc_live = live[i].0 || live[i].1;
        if let Some(words) = counts.get(&inst.offset) {
            for w in words {
                let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
                let mut x = super::instruction(&bytes, 0).map_err(|_| "a replacement that does not decode")?;
                x.offset = inst.offset;
                let xn = x.name().ok_or("an unknown opcode")?;
                valu(&mut o, &x, xn)?;
            }
            continue;
        }
        match inst.encoding {
            Encoding::Sopp => sopp(&mut o, inst, name)?,
            Encoding::Sop1 if name == "s_setpc_b64" => {
                let target = *far_to.get(&inst.offset).ok_or("an indirect jump")?;
                o.flush();
                o.items.push(Item::Branch { op: SOPP_BRANCH, target });
            }
            Encoding::Sop1 | Encoding::Sop2 | Encoding::Sopc | Encoding::Sopk => {
                salu(&mut o, inst, name)?
            }
            Encoding::Smem => {
                if touches_exec(&inst.fields(true)) {
                    return Err("a scalar load addressed by EXEC");
                }
                o.ws(&inst.words);
            }
            Encoding::Vop1 | Encoding::Vop2 | Encoding::Vopc | Encoding::Vop3 | Encoding::Vop3p => {
                valu(&mut o, inst, name)?
            }
            Encoding::Ds | Encoding::Mubuf | Encoding::Mtbuf | Encoding::Mimg | Encoding::Flat | Encoding::Global => {
                memory(&mut o, inst, name)?
            }
            Encoding::Scratch => return Err("scratch memory"),
            Encoding::Vintrp | Encoding::Exp => return Err("not a compute instruction"),
        }
    }

    o.flush();
    // Lay out the words; branches point at their target's new place. A
    // branch out of reach of its 16-bit offset becomes a far jump (which
    // writes SCC: only where SCC is dead at the target), until the layout
    // holds.
    let fj = far_pair.ok_or("no free SGPRs");
    let mut far = vec![false; o.items.len()];
    let words = loop {
        let mut words_at = Vec::with_capacity(o.items.len() + 1);
        let mut n = 0usize;
        for (i, item) in o.items.iter().enumerate() {
            words_at.push(n);
            n += match item {
                Item::Word(_) => 1,
                Item::Pc { .. } => PC,
                Item::Branch { op, .. } if far[i] => FAR + usize::from(*op != SOPP_BRANCH),
                Item::Branch { .. } => 1,
            };
        }
        words_at.push(n);
        // Where the console code goes: after the rewritten code.
        let base = (4 * n).next_multiple_of(256) as i64;
        let mut words = Vec::with_capacity(n);
        let mut grew = false;
        for (i, item) in o.items.iter().enumerate() {
            match *item {
                Item::Word(w) => words.push(w),
                Item::Pc { reg, orig } => {
                    // s_getpc_b64 gives the address after itself.
                    let delta = base + orig as i64 + 4 - 4 * (words_at[i] as i64 + 1);
                    words.push(sop1("s_getpc_b64", reg, 0));
                    words.push(sop2("s_add_u32", reg, reg, LITERAL));
                    words.push(delta as i32 as u32);
                    words.push(sop2("s_addc_u32", reg + 1, reg + 1, if delta < 0 { MINUS_ONE } else { ZERO }));
                }
                Item::Branch { op, target } => {
                    let to = *at.get(&target).ok_or("a branch into an instruction")?;
                    if far[i] {
                        if *scc_into.get(&target).unwrap_or(&true) {
                            return Err("a far branch to code that reads SCC");
                        }
                        let fj = fj.clone()?;
                        let mut start = words_at[i];
                        if op != SOPP_BRANCH {
                            words.push(0xBF80_0000 | inverse(op) << 16 | FAR as u32);
                            start += 1;
                        }
                        // s_getpc_b64 gives the address after itself.
                        let delta = 4 * (words_at[to] as i64 - (start as i64 + 1));
                        words.push(sop1("s_getpc_b64", fj, 0));
                        words.push(sop2("s_add_u32", fj, fj, LITERAL));
                        words.push(delta as i32 as u32);
                        words.push(sop2("s_addc_u32", fj + 1, fj + 1, if delta < 0 { MINUS_ONE } else { ZERO }));
                        words.push(sop1("s_setpc_b64", 0, fj));
                    } else {
                        let delta = words_at[to] as i64 - (words_at[i] as i64 + 1);
                        match i16::try_from(delta) {
                            Ok(imm) => words.push(0xBF80_0000 | op << 16 | u32::from(imm as u16)),
                            Err(_) => {
                                far[i] = true;
                                grew = true;
                                words.push(0);
                            }
                        }
                    }
                }
            }
        }
        if !grew {
            break words;
        }
    };
    let rewritten = words.len();
    let mut code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    // Every branch target must be an instruction boundary of the words as
    // they decode one after another.
    let mut bounds = std::collections::HashSet::new();
    let mut off = 0;
    while off < 4 * rewritten {
        bounds.insert(off);
        let i = super::instruction(&code, off).map_err(|_| "rewritten code that does not decode")?;
        off += 4 * i.words.len();
    }
    let mut starts = Vec::with_capacity(o.items.len());
    let mut n = 0usize;
    for (j, it) in o.items.iter().enumerate() {
        starts.push(n);
        n += match it {
            Item::Word(_) => 1,
            Item::Pc { .. } => PC,
            Item::Branch { op, .. } if far[j] => FAR + usize::from(*op != SOPP_BRANCH),
            Item::Branch { .. } => 1,
        };
    }
    for item in &o.items {
        if let Item::Branch { target, .. } = item {
            let to = *at.get(target).ok_or("a branch into an instruction")?;
            if !bounds.contains(&(4 * starts[to])) {
                return Err("a rewritten instruction of another length than its words");
            }
        }
    }
    // The console code (and the tables after it) at the base the relocated
    // program counters name.
    code.resize(code.len().next_multiple_of(256), 0);
    code.extend_from_slice(&native.patched_code());
    Ok(NativeProgram {
        wave64: false,
        vgprs: if banked { 2 * k } else { 2 * k + 2 } as u16,
        io: StageIo::Cs(ComputeIo {
            rsrc2: io.rsrc2 & !(3 << 11),
            threads: [threads / 2, 1, 1],
        }),
        code,
        ..native.clone()
    })
}

/// For each instruction, whether SCC is live into it and out of it.
fn scc_live(
    list: &[Instruction],
    far_to: &std::collections::HashMap<usize, usize>,
    vgprs: u16,
) -> Result<Vec<(bool, bool)>, Why> {
    let n = list.len();
    let index: std::collections::HashMap<usize, usize> = list.iter().enumerate().map(|(i, x)| (x.offset, i)).collect();
    let mut effects = Vec::with_capacity(n);
    let mut succ = Vec::with_capacity(n);
    for (i, inst) in list.iter().enumerate() {
        let name = inst.name().unwrap_or("");
        effects.push(crate::ir::scc_effects(inst, vgprs).ok_or("an instruction the IR does not know")?);
        let mut s = Vec::new();
        let ends = name == "s_branch" || name.starts_with("s_endpgm") || name == "s_setpc_b64";
        if !ends && i + 1 < n {
            s.push(i + 1);
        }
        if let Some(&t) = far_to.get(&inst.offset) {
            s.push(*index.get(&t).ok_or("a branch into an instruction")?);
        }
        if let Some(t) = branch_target(inst, name) {
            s.push(*index.get(&t).ok_or("a branch into an instruction")?);
        }
        succ.push(s);
    }
    let mut live_in = vec![false; n];
    let mut changed = true;
    while changed {
        changed = false;
        for i in (0..n).rev() {
            let out = succ[i].iter().any(|&j| live_in[j]);
            let (r, w) = effects[i];
            let inn = r || (out && !w);
            if inn != live_in[i] {
                live_in[i] = inn;
                changed = true;
            }
        }
    }
    Ok((0..n).map(|i| (live_in[i], succ[i].iter().any(|&j| live_in[j]))).collect())
}

const SOPP_BRANCH: u32 = 0x02;

/// The SOPP opcode of the branch on the opposite condition.
fn inverse(op: u32) -> u32 {
    let name = opcodes::SOPP.iter().find(|x| u32::from(x.0) == op).map_or("", |x| x.1);
    let other = match name {
        "s_cbranch_scc0" => "s_cbranch_scc1",
        "s_cbranch_scc1" => "s_cbranch_scc0",
        "s_cbranch_execz" => "s_cbranch_execnz",
        "s_cbranch_execnz" => "s_cbranch_execz",
        "s_cbranch_vccz" => "s_cbranch_vccnz",
        _ => "s_cbranch_vccz",
    };
    opcode(opcodes::SOPP, other)
}

fn vop1(name: &str, dst: u32, src0: u32) -> u32 {
    0x7E00_0000 | dst << 17 | opcode(opcodes::VOP1, name) << 9 | src0
}

/// The console compiler's count of a mask's lanes as a 64-bit float, a
/// whole-wave section (`s_or_saveexec_b64 save, -1` .. `s_mov_b64 exec,
/// save`) that selects 1.0 or 0.0 per lane by the mask and adds the lanes
/// up with `v_add_f64` (DPP, `v_permlanex16_b32`, `v_readlane_b32` steps).
/// The host has no 64-bit floats, and the lowering knows the sum only in
/// its wave64 form (`lower::f64_sum`). Every partial sum is a whole number
/// of at most 64, so the same section run on 32-bit integers (1 for 1.0,
/// adds for `v_add_f64`, high dwords 0) and each register pair written
/// back as the 64-bit float of its integer before the result is read gives
/// every register the console's bits. Replacement words by console offset
/// (the instruction there is replaced by them); sections of any other
/// form are left as they are.
fn f64_counts(list: &[Instruction]) -> std::collections::HashMap<usize, Vec<Vec<u32>>> {
    let mut out = std::collections::HashMap::new();
    let targets: std::collections::HashSet<usize> = list.iter().filter_map(|x| branch_target(x, x.name().unwrap_or(""))).collect();
    let mut i = 0;
    while i < list.len() {
        let inst = &list[i];
        let starts = inst.name() == Some("s_or_saveexec_b64") && inst.words.len() == 1 && inst.words[0] & 0xFF == MINUS_ONE;
        if !starts {
            i += 1;
            continue;
        }
        let save = inst.words[0] >> 16 & 0x7F;
        let end = (i + 1..list.len()).find(|&j| {
            list[j].name() == Some("s_mov_b64") && list[j].words.len() == 1 && list[j].words[0] >> 16 & 0x7F == EXEC && list[j].words[0] & 0xFF == save
        });
        let Some(end) = end else {
            i += 1;
            continue;
        };
        if let Some(subst) = f64_count_section(list, i, end, &targets) {
            out.extend(subst);
        }
        i = end + 1;
    }
    out
}

fn f64_count_section(
    list: &[Instruction],
    start: usize,
    end: usize,
    targets: &std::collections::HashSet<usize>,
) -> Option<Vec<(usize, Vec<Vec<u32>>)>> {
    let body = &list[start + 1..end];
    // No way into the section but from its start.
    if list[start + 1..=end].iter().any(|x| targets.contains(&x.offset)) {
        return None;
    }
    let allowed = |n: &str| {
        matches!(
            n,
            "v_mov_b32" | "v_cndmask_b32" | "s_and_b64" | "v_add_f64" | "v_permlanex16_b32" | "v_readlane_b32" | "s_mov_b32" | "s_setreg_imm32_b32" | "s_nop" | "s_waitcnt"
        )
    };
    if !body.iter().all(|x| x.name().is_some_and(allowed)) || !body.iter().any(|x| x.name() == Some("v_add_f64")) {
        return None;
    }
    let valu = |x: &Instruction| match x.fields(true) {
        Fields::Valu(v) => Some(v),
        _ => None,
    };
    let vreg = |op: &Operand| match *op {
        Operand::Vector { reg, .. } => Some(u32::from(reg)),
        _ => None,
    };
    // The selects: vA = M ? vLO : vA, vB = M ? vHI : vB (vA, vB zero before).
    let selects: Vec<usize> = (0..body.len()).filter(|&j| body[j].name() == Some("v_cndmask_b32")).collect();
    if selects.len() != 2 {
        return None;
    }
    let (lo_sel, hi_sel) = (&body[selects[0]], &body[selects[1]]);
    let (vl, vh) = (valu(lo_sel)?, valu(hi_sel)?);
    let (a, b) = (vreg(vl.dst.as_ref()?)?, vreg(vh.dst.as_ref()?)?);
    if b != a + 1 || lo_sel.encoding != Encoding::Vop3 || hi_sel.encoding != Encoding::Vop3 {
        return None;
    }
    let (src_lo, src_hi) = (vreg(vl.src.get(1)?)?, vreg(vh.src.get(1)?)?);
    // Before the section, in straight-line code: vLO = 0, vHI = 1.0's high dword.
    let last_write = |r: u32| {
        list[..start].iter().rev().take_while(|x| x.encoding != Encoding::Sopp || x.name() == Some("s_nop") || x.name().is_some_and(|n| n.starts_with("s_waitcnt"))).find(|x| {
            valu(x).is_some_and(|v| v.dst.as_ref().and_then(vreg) == Some(r))
        })
    };
    let lo_def = last_write(src_lo)?;
    let hi_def = last_write(src_hi)?;
    // No way in between those and the section.
    let from = lo_def.offset.min(hi_def.offset);
    if list.iter().any(|x| x.offset > from && x.offset <= list[start].offset && targets.contains(&x.offset)) {
        return None;
    }
    let is_mov = |x: &Instruction, val: u32| {
        x.name() == Some("v_mov_b32")
            && x.encoding == Encoding::Vop1
            && match x.words.as_slice() {
                [w] => w & 0x1FF == 128 + val.min(64) && val <= 64,
                [w, lit] => w & 0x1FF == LITERAL && *lit == val,
                _ => false,
            }
    };
    if !is_mov(lo_def, 0) || !is_mov(hi_def, 0x3FF0_0000) {
        return None;
    }
    // vA and vB zero in the section before the selects (or selected from 0).
    for (sel, r) in [(selects[0], a), (selects[1], b)] {
        let v = valu(&body[sel])?;
        let from_zero = matches!(v.src.first(), Some(Operand::Const(128)));
        let zeroed = body[..sel].iter().any(|x| is_mov(x, 0) && valu(x).and_then(|v| v.dst.as_ref().and_then(vreg)) == Some(r));
        if !from_zero && !zeroed {
            return None;
        }
    }
    // The adds: no modifiers; VGPR pairs added.
    let mut pairs = std::collections::BTreeSet::new();
    for x in body.iter().filter(|x| x.name() == Some("v_add_f64")) {
        let w = &x.words;
        if w.len() != 2 || w[0] >> 8 & 0xFF != 0 || w[1] >> 27 != 0 {
            return None;
        }
        let v = valu(x)?;
        pairs.insert(vreg(v.dst.as_ref()?)?);
        for s in &v.src {
            if let Some(r) = vreg(s) {
                pairs.insert(r);
            }
        }
    }
    // The result: the last two vector instructions read vA, vB at lane 0;
    // every other lane read goes to the same SGPRs, earlier.
    let reads: Vec<usize> = (0..body.len()).filter(|&j| body[j].name() == Some("v_readlane_b32")).collect();
    let n = reads.len();
    if n < 2 {
        return None;
    }
    let (r0, r1) = (reads[n - 2], reads[n - 1]);
    let lane0 = |x: &Instruction, src: u32| {
        valu(x).is_some_and(|v| v.src.first().and_then(vreg) == Some(src) && matches!(v.src.get(1), Some(Operand::Const(128))))
    };
    if !lane0(&body[r0], a) || !lane0(&body[r1], b) {
        return None;
    }
    if body[r1 + 1..].iter().any(|x| x.name() != Some("s_mov_b32")) || body[r0..r1].iter().skip(1).any(|x| x.name() != Some("v_readlane_b32")) {
        return None;
    }
    let sreg = |x: &Instruction| valu(x).and_then(|v| match v.dst {
        Some(Operand::Scalar { code, .. }) => Some(u32::from(code)),
        _ => None,
    });
    let results = [sreg(&body[r0])?, sreg(&body[r1])?];
    if reads[..n - 2].iter().any(|&j| sreg(&body[j]).is_none_or(|r| !results.contains(&r))) {
        return None;
    }
    if body[..r0].iter().any(|x| valu(x).is_some_and(|v| v.dst.as_ref().is_some_and(|d| matches!(d, Operand::Vector { reg, .. } if !pairs.contains(&u32::from(*reg)) && !pairs.contains(&(u32::from(*reg) - 1)) && u32::from(*reg) != a && u32::from(*reg) != b)))) {
        return None;
    }
    // The replacements.
    let mut subst = Vec::new();
    let off = |j: usize| body[j].offset;
    let mut sel_lo = lo_sel.words.clone();
    sel_lo[1] = sel_lo[1] & !(0x1FF << 9) | ONE << 9;
    let mut sel_hi = hi_sel.words.clone();
    sel_hi[1] = sel_hi[1] & !(0x1FF << 9) | ZERO << 9;
    subst.push((off(selects[0]), vec![sel_lo]));
    subst.push((off(selects[1]), vec![sel_hi]));
    let add = 0x100 + opcode(opcodes::VOP2, "v_add_nc_u32");
    for (j, x) in body.iter().enumerate() {
        if x.name() == Some("v_add_f64") {
            let w = &x.words;
            subst.push((off(j), vec![vec![0xD400_0000 | add << 16 | (w[0] & 0xFF), w[1] & 0x3FFFF]]));
        }
    }
    // Back to 64-bit floats, every pair, before the result is read.
    let mut conv = Vec::new();
    for &lo in &pairs {
        let hi = lo + 1;
        conv.push(vec![vop1("v_cvt_f32_u32", hi, vgpr(lo))]);
        conv.push(vec![vop2("v_lshrrev_b32", hi, 128 + 3, hi)]);
        conv.push(vec![vop2("v_add_nc_u32", hi, LITERAL, hi), 896 << 20]);
        conv.push(vec![vop2("v_min_u32", lo, ONE, lo)]);
        conv.push(vec![vop2("v_sub_nc_u32", lo, ZERO, lo)]);
        conv.push(vec![vop2("v_and_b32", hi, vgpr(lo), hi)]);
        conv.push(vec![vop1("v_mov_b32", lo, ZERO)]);
    }
    conv.push(body[r0].words.clone());
    subst.push((off(r0), conv));
    Some(subst)
}

fn branch_target(inst: &Instruction, name: &str) -> Option<usize> {
    (name == "s_branch" || name.starts_with("s_cbranch_")).then(|| {
        let imm = inst.words[0] as u16 as i16;
        (inst.offset as i64 + 4 + 4 * i64::from(imm)) as usize
    })
}

/// The console thread ids of both copies, from the host lane's flat id in
/// `v0`; the console EXEC, its union and SCC set up.
fn prologue(o: &mut Out, io: &ComputeIo, k: u32) {
    let [x, y, _] = io.threads;
    o.w(sopc("s_cmp_eq_u32", ZERO, ZERO));
    o.mov(o.e, EXEC);
    o.mov(o.e + 1, EXEC);
    o.mov(o.u, EXEC);
    let (ta, tb) = (2 * k, 2 * k + 1);
    let c = |n: u32| 128 + n;
    o.w(vop2("v_lshrrev_b32", ta, c(5), 0));
    o.w(vop2("v_lshlrev_b32", ta, c(6), ta));
    o.w(vop2("v_and_b32", tb, c(31), 0));
    o.w(vop2("v_or_b32", ta, vgpr(ta), tb));
    o.w(vop2("v_add_nc_u32", tb, c(32), ta));
    let and = |o: &mut Out, dst: u32, mask: u32, src: u32| {
        if mask <= 64 {
            o.w(vop2("v_and_b32", dst, c(mask), src));
        } else {
            o.w(vop2("v_and_b32", dst, LITERAL, src));
            o.w(mask);
        }
    };
    let ids = io.thread_id_vgprs();
    for (flat, base) in [(tb, k), (ta, 0)] {
        if ids >= 3 {
            o.w(vop2("v_lshrrev_b32", base + 2, c((x * y).trailing_zeros()), flat));
        }
        if ids >= 2 {
            o.w(vop2("v_lshrrev_b32", base + 1, c(x.trailing_zeros()), flat));
            and(o, base + 1, y - 1, base + 1);
        }
        and(o, base, x - 1, flat);
    }
}

/// [`prologue`] for a banked program: copy 0's v1 and v2 hold the flat ids
/// meanwhile (nothing reads them before), copy 1's ids are written through
/// destination-only bank markers.
fn prologue_banked(o: &mut Out, io: &ComputeIo, k: u32) {
    let [x, y, _] = io.threads;
    o.w(sopc("s_cmp_eq_u32", ZERO, ZERO));
    o.mov(o.e, EXEC);
    o.mov(o.e + 1, EXEC);
    o.mov(o.u, EXEC);
    let c = |n: u32| 128 + n;
    let dst_bank = |o: &mut Out| o.w(0xBF80_0000 | 0x4000 | k);
    let all_bank = |o: &mut Out| o.w(0xBF80_0000 | 0x8000 | k);
    o.w(vop2("v_lshrrev_b32", 1, c(5), 0));
    o.w(vop2("v_lshlrev_b32", 1, c(6), 1));
    o.w(vop2("v_and_b32", 2, c(31), 0));
    o.w(vop2("v_or_b32", 1, vgpr(1), 2));
    o.w(vop2("v_add_nc_u32", 2, c(32), 1));
    let and = |o: &mut Out, dst: u32, mask: u32, src: u32| {
        if mask <= 64 {
            o.w(vop2("v_and_b32", dst, c(mask), src));
        } else {
            o.w(vop2("v_and_b32", dst, LITERAL, src));
            o.w(mask);
        }
    };
    let ids = io.thread_id_vgprs();
    // Copy 1 from the flat id in v2.
    if ids >= 3 {
        dst_bank(o);
        o.w(vop2("v_lshrrev_b32", 2, c((x * y).trailing_zeros()), 2));
    }
    if ids >= 2 {
        dst_bank(o);
        o.w(vop2("v_lshrrev_b32", 1, c(x.trailing_zeros()), 2));
        all_bank(o);
        and(o, 1, y - 1, 1);
    }
    dst_bank(o);
    and(o, 0, x - 1, 2);
    // Copy 0 from the flat id in v1: x first (v0), then z (v2), then y (v1).
    and(o, 0, x - 1, 1);
    if ids >= 3 {
        o.w(vop2("v_lshrrev_b32", 2, c((x * y).trailing_zeros()), 1));
    }
    if ids >= 2 {
        o.w(vop2("v_lshrrev_b32", 1, c(x.trailing_zeros()), 1));
        and(o, 1, y - 1, 1);
    }
    // v1 and v2 as the console leaves them where they are not thread ids:
    // never written (0 here).
    if ids < 3 {
        o.w(0x7E00_0000 | 2 << 17 | opcode(opcodes::VOP1, "v_mov_b32") << 9 | ZERO);
    }
    if ids < 2 {
        o.w(0x7E00_0000 | 1 << 17 | opcode(opcodes::VOP1, "v_mov_b32") << 9 | ZERO);
    }
}

fn touches_exec(f: &Fields) -> bool {
    let hit = |op: &Operand| {
        matches!(*op, Operand::Scalar { code, dwords } if code <= 127 && u32::from(code) + u32::from(dwords) > EXEC)
    };
    match f {
        Fields::Sop { dst, src, .. } => dst.iter().chain(src).any(hit),
        Fields::Smem {
            data,
            base,
            soffset,
            ..
        } => data.iter().chain([base, soffset]).any(hit),
        _ => false,
    }
}

fn sopp(o: &mut Out, inst: &Instruction, name: &str) -> Result<(), Why> {
    let op = u32::from(inst.opcode);
    match name {
        "s_cbranch_execz" | "s_cbranch_execnz" => {
            o.hold(Holds::Union);
            let target = branch_target(inst, name).ok_or("a branch")?;
            o.items.push(Item::Branch { op, target });
        }
        "s_branch" | "s_cbranch_scc0" | "s_cbranch_scc1" => {
            o.flush();
            let target = branch_target(inst, name).ok_or("a branch")?;
            o.items.push(Item::Branch { op, target });
        }
        "s_cbranch_vccz" | "s_cbranch_vccnz" => {
            o.flush();
            let target = branch_target(inst, name).ok_or("a branch")?;
            if o.scc_live {
                return Err("SCC live across a branch on VCC");
            }
            o.w(sop2("s_or_b32", o.t[0], VCC, VCC + 1));
            let scc = if name == "s_cbranch_vccz" {
                "s_cbranch_scc0"
            } else {
                "s_cbranch_scc1"
            };
            o.items.push(Item::Branch {
                op: opcode(opcodes::SOPP, scc),
                target,
            });
        }
        n if n.starts_with("s_cbranch") => return Err("a branch on debug state"),
        "s_setpc_b64" | "s_swappc_b64" | "s_getpc_b64" | "s_call_b64" => return Err("an indirect jump"),
        _ => o.ws(&inst.words),
    }
    Ok(())
}

/// The two dwords of a 64-bit scalar operand code, the console EXEC
/// named by its pair.
fn halves_of(o: &Out, code: u32) -> Result<[u32; 2], Why> {
    halves_in(code, o.e)
}

/// A source's dwords: the console EXEC as the block's own copy when one was
/// made for the instruction (`fresh_exec`).
fn src_halves(o: &Out, code: u32) -> Result<[u32; 2], Why> {
    halves_in(code, o.src_exec.unwrap_or(o.e))
}

fn src_named(o: &Out, code: u32) -> u32 {
    exec_in(o.src_exec.unwrap_or(o.e), code)
}

fn halves_in(code: u32, e: u32) -> Result<[u32; 2], Why> {
    Ok(match code {
        EXEC => [e, e + 1],
        EXEC_HI => return Err("a 64-bit operand from exec_hi"),
        NULL => [NULL, NULL],
        c if c < 124 => [c, c + 1],
        128..=192 => [code, ZERO],
        193..=208 => [code, MINUS_ONE],
        _ => return Err("a 64-bit scalar mask operation on a literal or float"),
    })
}

/// A scalar operand code with the console EXEC's dwords in place of EXEC's.
fn exec_named(o: &Out, code: u32) -> u32 {
    exec_in(o.e, code)
}

fn exec_in(e: u32, code: u32) -> u32 {
    match code {
        EXEC => e,
        EXEC_HI => e + 1,
        c => c,
    }
}

const SPLIT: &[(&str, &str, bool)] = &[
    ("s_mov_b64", "s_mov_b32", false),
    ("s_cmov_b64", "s_cmov_b32", false),
    ("s_cselect_b64", "s_cselect_b32", false),
    ("s_not_b64", "s_not_b32", true),
    ("s_and_b64", "s_and_b32", true),
    ("s_or_b64", "s_or_b32", true),
    ("s_xor_b64", "s_xor_b32", true),
    ("s_andn2_b64", "s_andn2_b32", true),
    ("s_orn2_b64", "s_orn2_b32", true),
    ("s_nand_b64", "s_nand_b32", true),
    ("s_nor_b64", "s_nor_b32", true),
    ("s_xnor_b64", "s_xnor_b32", true),
    // Quads lie within 32 lanes.
    ("s_wqm_b64", "s_wqm_b32", true),
];

fn salu(o: &mut Out, inst: &Instruction, name: &str) -> Result<(), Why> {
    let w0 = inst.words[0];
    // Float modes and the flat scratch base: the same for every lane.
    if name == "s_setreg_imm32_b32" {
        let id = inst.words[0] & 0x3F;
        if matches!(id, 1 | 20 | 21) {
            o.ws(&inst.words);
            return Ok(());
        }
        return Err("a hardware register");
    }
    if name.starts_with("s_getreg") || name.starts_with("s_setreg") {
        return Err("a hardware register");
    }
    if name == "s_getpc_b64" {
        if o.scc_live {
            return Err("SCC live across a read of the program counter");
        }
        o.flush();
        o.items.push(Item::Pc {
            reg: inst.words[0] >> 16 & 0x7F,
            orig: inst.offset,
        });
        return Ok(());
    }
    if name == "s_call_b64" || name.starts_with("s_movrel") || name == "s_bitreplicate_b64_b32" {
        return Err("an unsupported scalar operation");
    }
    if name.ends_with("_saveexec_b64") || name.ends_with("_wrexec_b64") {
        return saveexec(o, inst, name);
    }
    // The console EXEC read as data: rebuilt in this block (an always-true
    // compare under each copy's EXEC), where every lane of it is, so that
    // the lowering can count it (`E` was made elsewhere).
    let srcs: Vec<u32> = match inst.encoding {
        Encoding::Sop2 | Encoding::Sopc => vec![w0 & 0xFF, w0 >> 8 & 0xFF],
        Encoding::Sop1 => vec![w0 & 0xFF],
        _ => vec![],
    };
    o.src_exec = None;
    // (Off: a pair rebuilt in many blocks joins as a mask the structure
    // pass cannot follow; kept for later.)
    if false
        && srcs.iter().any(|&c| c == EXEC || c == EXEC_HI)
        && let Some(fp) = o.fp
    {
        let cmp = opcode(opcodes::VOPC, "v_cmp_eq_u32");
        o.hold(Holds::Low);
        o.ws(&vop3(cmp, fp, [ZERO, ZERO, 0]));
        o.hold(Holds::High);
        o.ws(&vop3(cmp, fp + 1, [ZERO, ZERO, 0]));
        o.src_exec = Some(fp);
    }
    let r = salu_rest(o, inst, name);
    o.src_exec = None;
    r
}

fn salu_rest(o: &mut Out, inst: &Instruction, name: &str) -> Result<(), Why> {
    let w0 = inst.words[0];
    if let Some(&(_, b32, scc)) = SPLIT.iter().find(|s| s.0 == name) {
        if inst.words.len() > 1 {
            return Err("a 64-bit scalar mask operation on a literal or float");
        }
        let dst = w0 >> 16 & 0x7F;
        let d = if dst == NULL {
            [o.t[0], o.t[1]]
        } else {
            halves_of(o, dst)?
        };
        let one = inst.encoding == Encoding::Sop1;
        let a = src_halves(o, w0 & 0xFF)?;
        let b = if one { [0, 0] } else { src_halves(o, w0 >> 8 & 0xFF)? };
        for h in 0..2 {
            if one {
                o.w(sop1(b32, d[h], a[h]));
            } else {
                o.w(sop2(b32, d[h], a[h], b[h]));
            }
        }
        let to_exec = dst == EXEC;
        if scc {
            o.w(sop2("s_or_b32", o.t[2], d[0], d[1]));
        }
        if to_exec {
            o.exec_written();
        }
        return Ok(());
    }
    // Anything else: EXEC's dwords named by the console EXEC's.
    let mut w = inst.words.clone();
    let writes_exec = match inst.encoding {
        Encoding::Sop2 => {
            let (d, a, b) = (w0 >> 16 & 0x7F, w0 & 0xFF, w0 >> 8 & 0xFF);
            w[0] = w0 & 0xFF80_0000 | exec_named(o, d) << 16 | src_named(o, b) << 8 | src_named(o, a);
            d == EXEC || d == EXEC_HI
        }
        Encoding::Sop1 => {
            let (d, a) = (w0 >> 16 & 0x7F, w0 & 0xFF);
            w[0] = w0 & 0xFF80_FF00 | exec_named(o, d) << 16 | src_named(o, a);
            d == EXEC || d == EXEC_HI
        }
        Encoding::Sopc => {
            let (a, b) = (w0 & 0xFF, w0 >> 8 & 0xFF);
            w[0] = w0 & 0xFFFF_0000 | src_named(o, b) << 8 | src_named(o, a);
            false
        }
        _ => {
            let d = w0 >> 16 & 0x7F;
            w[0] = w0 & 0xFF80_FFFF | exec_named(o, d) << 16;
            d == EXEC || d == EXEC_HI
        }
    };
    o.ws(&w);
    if writes_exec {
        o.exec_written();
    }
    Ok(())
}

/// `s_<op>_saveexec_b64 d, s` and `s_<op>_wrexec_b64 d, s` on the console
/// EXEC's pair.
fn saveexec(o: &mut Out, inst: &Instruction, name: &str) -> Result<(), Why> {
    if inst.words.len() > 1 {
        return Err("a 64-bit scalar mask operation on a literal or float");
    }
    let w0 = inst.words[0];
    let d = w0 >> 16 & 0x7F;
    let s = halves_of(o, w0 & 0xFF)?;
    let e = [o.e, o.e + 1];
    let op = name.trim_start_matches("s_");
    let op = &op[..op.find('_').unwrap_or(op.len())];
    // (b32 operation, its first operand is EXEC).
    let (b32, exec_first) = match op {
        "and" => ("s_and_b32", false),
        "or" => ("s_or_b32", false),
        "xor" => ("s_xor_b32", false),
        "andn2" => ("s_andn2_b32", false),
        "orn2" => ("s_orn2_b32", false),
        "nand" => ("s_nand_b32", false),
        "nor" => ("s_nor_b32", false),
        "xnor" => ("s_xnor_b32", false),
        "andn1" => ("s_andn2_b32", true),
        "orn1" => ("s_orn2_b32", true),
        _ => return Err("an unknown EXEC operation"),
    };
    let wrexec = name.ends_with("_wrexec_b64");
    if !wrexec {
        o.mov(o.t[0], e[0]);
        o.mov(o.t[1], e[1]);
    }
    for h in 0..2 {
        let (a, b) = if exec_first { (e[h], s[h]) } else { (s[h], e[h]) };
        o.w(sop2(b32, e[h], a, b));
    }
    if d != NULL {
        let dd = halves_of(o, d)?;
        let from = if wrexec { e } else { [o.t[0], o.t[1]] };
        o.mov(dd[0], from[0]);
        o.mov(dd[1], from[1]);
    }
    // SCC: the new EXEC is not empty; the union, made here. As a number
    // (the union's lane count, a ballot) compared: a plain flag, which a
    // join with another compare's SCC may read (a mask operation's flag
    // may only be branched on).
    o.w(sop2("s_or_b32", o.u, e[0], e[1]));
    o.w(sop1("s_bcnt1_i32_b32", o.t[2], o.u));
    o.w(sopc("s_cmp_lg_u32", o.t[2], ZERO));
    o.union_stale = false;
    o.holds = Holds::Low;
    o.hold(Holds::Union);
    Ok(())
}

/// The lane-mask operands of a VALU instruction: registers whose width is
/// the wave's (two dwords as wave64, one as wave32).
fn masks(inst: &Instruction, name: &str) -> Result<(Vec<u32>, bool), Why> {
    let (Fields::Valu(a), Fields::Valu(b)) = (inst.fields(true), inst.fields(false)) else {
        return Err("not a VALU instruction");
    };
    let mut regs = Vec::new();
    let mut writes_exec = false;
    {
    let mut pair = |x: &Option<Operand>, y: &Option<Operand>, dst: bool| -> Result<(), Why> {
        if let (Some(Operand::Scalar { code, dwords: 2 }), Some(Operand::Scalar { dwords: 1, .. })) = (*x, *y) {
            let code = u32::from(code);
            match code {
                EXEC if dst => writes_exec = true,
                EXEC | NULL => {}
                c if c < 106 || c == VCC => {
                    if !regs.contains(&c) {
                        regs.push(c);
                    }
                }
                _ => return Err("a lane mask in a special register"),
            }
        }
        Ok(())
    };
    pair(&a.dst, &b.dst, true)?;
    pair(&a.carry, &b.carry, true)?;
    for (x, y) in a.src.iter().zip(&b.src) {
        pair(&Some(*x), &Some(*y), false)?;
    }
    }
    if name.starts_with("v_div_fmas") && !regs.contains(&VCC) {
        regs.push(VCC);
    }
    if regs.len() > 2 {
        return Err("more than two lane masks in one instruction");
    }
    Ok((regs, writes_exec))
}

/// The instruction's words with VGPRs `+ k` (copy 1) and EXEC's dwords read
/// as data named by the console EXEC's. `keep` lists the VOP3 sources that
/// are lane masks (left as they are).
fn shifted(o: &Out, inst: &Instruction, k: u32, keep: &[usize]) -> Result<Vec<u32>, Why> {
    let mut w = inst.words.clone();
    let f = inst.fields(true);
    let Fields::Valu(v) = &f else {
        return Err("not a VALU instruction");
    };
    let vector_dst = matches!(v.dst, Some(Operand::Vector { .. }));
    let src9 = |code: u32| -> u32 {
        if code >= 256 {
            code + k
        } else {
            exec_named(o, code)
        }
    };
    let add8 = |word: u32, shift: u32| -> u32 {
        let r = (word >> shift & 0xFF) + k;
        word & !(0xFF << shift) | (r & 0xFF) << shift
    };
    match inst.encoding {
        Encoding::Vop1 | Encoding::Vop2 | Encoding::Vopc => {
            let src0 = w[0] & 0x1FF;
            if vector_dst && inst.encoding != Encoding::Vopc {
                w[0] = add8(w[0], 17);
            }
            match src0 {
                0xF9 => {
                    let ext = w[1];
                    if ext >> 23 & 1 == 0 {
                        w[1] = add8(ext, 0);
                    } else if matches!(ext & 0xFF, EXEC | EXEC_HI) {
                        return Err("an SDWA source from EXEC");
                    }
                    if inst.encoding != Encoding::Vop1 && w[1] >> 31 == 0 {
                        w[0] = add8(w[0], 9);
                    }
                }
                0xFA | 0xE9 | 0xEA => {
                    w[1] = add8(w[1], 0);
                    if inst.encoding != Encoding::Vop1 {
                        w[0] = add8(w[0], 9);
                    }
                }
                _ => {
                    w[0] = w[0] & !0x1FF | src9(src0);
                    if inst.encoding != Encoding::Vop1 {
                        w[0] = add8(w[0], 9);
                    }
                }
            }
        }
        Encoding::Vop3 | Encoding::Vop3p => {
            if vector_dst {
                w[0] = add8(w[0], 0);
            }
            let mut w1 = w[1];
            for i in 0..3 {
                if keep.contains(&i) {
                    continue;
                }
                let code = w1 >> (9 * i) & 0x1FF;
                w1 = w1 & !(0x1FF << (9 * i)) | src9(code) << (9 * i);
            }
            w[1] = w1;
        }
        _ => return Err("not a VALU instruction"),
    }
    Ok(w)
}

/// A DPP row mask for copy 1: rows 2 and 3 of the console wave.
fn high_rows(w: &mut [u32]) {
    let ext = w[1];
    let rows = ext >> 28;
    w[1] = ext & 0x0FFF_FFFF | ((rows >> 2 & 3) | (rows & 0xC)) << 28;
}

fn valu(o: &mut Out, inst: &Instruction, name: &str) -> Result<(), Why> {
    let Fields::Valu(v) = inst.fields(true) else {
        return Err("not a VALU instruction");
    };
    if name.starts_with("v_interp") {
        return Err("not a compute instruction");
    }
    if let Some(Dpp::Row { ctrl, .. }) = v.dpp
        && ((0x130..0x140).contains(&ctrl) || matches!(ctrl, 0x142 | 0x143))
    {
        return Err("a wave-wide DPP control");
    }
    let k = o.kshift();
    match name {
        "v_readfirstlane_b32" => return readfirstlane(o, inst, &v),
        "v_readlane_b32" => return readlane(o, inst, &v),
        "v_writelane_b32" => return writelane(o, inst, &v),
        "v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32" => return mbcnt(o, inst, name),
        _ => {}
    }
    let (regs, writes_exec) = masks(inst, name)?;
    // A constant lane mask holds its high dword for copy 1: only "none"
    // and "every lane" are the same in both dwords.
    let mask_src = (name == "v_cndmask_b32" || name.ends_with("_co_ci_u32")) && inst.encoding == Encoding::Vop3;
    if mask_src && !matches!(v.src.get(2), Some(Operand::Scalar { .. }) | Some(Operand::Const(128 | 193))) {
        return Err("a constant lane mask other than none or every lane");
    }
    // VOP3 sources that are lane masks.
    let keep: Vec<usize> = if matches!(inst.encoding, Encoding::Vop3 | Encoding::Vop3p) {
        let Fields::Valu(b) = inst.fields(false) else { unreachable!() };
        v.src
            .iter()
            .zip(&b.src)
            .enumerate()
            .filter(|(_, (x, y))| {
                matches!((x, y), (Operand::Scalar { dwords: 2, .. }, Operand::Scalar { dwords: 1, .. }))
            })
            .map(|(i, _)| i)
            .collect()
    } else {
        Vec::new()
    };
    if regs.is_empty() && !writes_exec {
        let low = shifted(o, inst, 0, &keep)?;
        let mut high = shifted(o, inst, k, &keep)?;
        if matches!(v.dpp, Some(Dpp::Row { .. })) {
            high_rows(&mut high);
        }
        o.batch.push((low, high));
        return Ok(());
    }
    // Copy 1's words, made now: a scalar source in a register this
    // instruction writes (a lane mask whose dwords copy 0 writes first, or
    // the swap below moves) is read from a copy made before copy 0.
    let mut high = shifted(o, inst, k, &keep)?;
    if matches!(v.dpp, Some(Dpp::Row { .. })) {
        high_rows(&mut high);
    }
    let mut hidden: Vec<u32> = regs.iter().flat_map(|&r| [r, r + 1]).collect();
    if writes_exec {
        hidden.extend([o.e, o.e + 1]);
    }
    let mut copies: Vec<(u32, u32)> = Vec::new();
    {
        // (source index, code, where the code is: 0 VOP3 field i, 1 src0, 2
        // SDWA src0, 3 SDWA src1).
        let srcs: Vec<(usize, u32, u8)> = match inst.encoding {
            Encoding::Vop3 | Encoding::Vop3p => (0..3).filter(|i| !keep.contains(i)).map(|i| (i, high[1] >> (9 * i) & 0x1FF, 0)).collect(),
            _ if high[0] & 0x1FF == 0xF9 => {
                let ext = high[1];
                let mut v = Vec::new();
                if ext >> 23 & 1 == 1 {
                    v.push((0, ext & 0xFF, 2));
                }
                if ext >> 31 == 1 && inst.encoding != Encoding::Vop1 {
                    v.push((1, high[0] >> 9 & 0xFF, 3));
                }
                v
            }
            _ => vec![(0, high[0] & 0x1FF, 1)],
        };
        for (i, code, at) in srcs {
            if !hidden.contains(&code) {
                continue;
            }
            if matches!(code, 0xF9 | 0xFA | 0xE9 | 0xEA) {
                continue;
            }
            let wide = v.src.get(i).is_some_and(|op| matches!(op, Operand::Scalar { dwords: 2, .. }));
            if wide {
                return Err("a 64-bit scalar source overlapping a lane mask");
            }
            let tc = match copies.iter().find(|c| c.0 == code) {
                Some(c) => c.1,
                None => {
                    let tc = *o.tc.get(copies.len()).ok_or("too many scalar sources under lane masks")?;
                    copies.push((code, tc));
                    tc
                }
            };
            match at {
                0 => high[1] = high[1] & !(0x1FF << (9 * i)) | tc << (9 * i),
                2 => high[1] = high[1] & !0xFF | tc,
                3 => high[0] = high[0] & !(0xFF << 9) | tc << 9,
                _ => high[0] = high[0] & !0x1FF | tc,
            }
        }
    }
    for &(code, tc) in &copies {
        o.mov(tc, code);
    }
    // Copy 0.
    o.hold(Holds::Low);
    let low = shifted(o, inst, 0, &keep)?;
    o.ws(&low);
    if writes_exec {
        o.mov(o.e, EXEC);
        o.union_stale = true;
    }
    // Copy 1.
    o.hold(Holds::High);
    for (i, &r) in regs.iter().enumerate() {
        o.mov(o.tm[i], r);
        o.mov(r, r + 1);
    }
    o.high(&high);
    for (i, &r) in regs.iter().enumerate().rev() {
        o.mov(r + 1, r);
        o.mov(r, o.tm[i]);
    }
    if writes_exec {
        o.mov(o.e + 1, EXEC);
        // The union now, while SCC is most likely dead (later, a branch on
        // a mask operation's SCC would need it kept, and reading that SCC
        // as data is refused).
        o.union_stale = true;
        o.holds = Holds::High;
        o.hold(Holds::Union);
    }
    Ok(())
}

fn source_code(op: &Operand) -> Option<u32> {
    match *op {
        Operand::Scalar { code, .. } => Some(u32::from(code)),
        Operand::Vector { reg, .. } => Some(256 + u32::from(reg)),
        Operand::Const(c) => Some(u32::from(c)),
        _ => None,
    }
}

/// `v_readfirstlane_b32 d, v`: the console's first lane in EXEC, copy 0's
/// if it has one.
fn readfirstlane(o: &mut Out, inst: &Instruction, v: &super::fields::Valu) -> Result<(), Why> {
    let Some(Operand::Scalar { code: d, .. }) = v.dst else {
        return Err("a first-lane read into a VGPR");
    };
    let d = u32::from(d);
    if d >= 106 {
        return Err("a first-lane read into a special register");
    }
    let src = v.src.first().and_then(source_code).ok_or("an unknown source")?;
    if src < 256 {
        // The same in every lane.
        o.hold(Holds::Low);
        let w = shifted(o, inst, 0, &[])?;
        o.ws(&w);
        return Ok(());
    }
    if inst.encoding != Encoding::Vop1 || inst.words.len() != 1 {
        return Err("a first-lane read in another form");
    }
    let op = u32::from(inst.opcode);
    let t = o.t;
    o.hold(Holds::Low);
    o.w(0x7E00_0000 | t[0] << 17 | op << 9 | src);
    o.hold(Holds::High);
    let w1 = 0x7E00_0000 | t[1] << 17 | op << 9 | (src + o.kshift());
    o.high(&[w1]);
    // Whether copy 0 has a lane here: a mask made in this block (a compare
    // that holds in every lane, under copy 0's EXEC), counted.
    o.hold(Holds::Low);
    o.ws(&vop3(opcode(opcodes::VOPC, "v_cmp_eq_u32"), t[2], [ZERO, ZERO, 0]));
    o.save_scc();
    o.w(sopc("s_cmp_lg_u32", t[2], ZERO));
    o.w(sop2("s_cselect_b32", d, t[0], t[1]));
    o.restore_scc();
    Ok(())
}

/// `v_readlane_b32 d, v, l`: lane `l` of the copy that holds it.
fn readlane(o: &mut Out, inst: &Instruction, v: &super::fields::Valu) -> Result<(), Why> {
    let Some(Operand::Scalar { code: d, .. }) = v.dst else {
        return Err("a lane read into a VGPR");
    };
    let d = u32::from(d);
    let (Some(vs), Some(ls)) = (v.src.first().and_then(source_code), v.src.get(1).and_then(source_code)) else {
        return Err("an unknown source");
    };
    if d >= 106 || inst.words.len() != 2 {
        return Err("a lane read in another form");
    }
    let op = u32::from(inst.opcode);
    let (e, k) = (o.e, o.kshift());
    let vs_of = |copy: u32| if vs >= 256 { vs + copy * k } else { exec_in(e, vs) };
    match ls {
        128..=192 => {
            let lane = ls - 128;
            let copy = u32::from(lane >= 32);
            let words = vop3(op, d, [vs_of(copy), 128 + (lane & 31), 0]);
            if copy == 1 { o.high(&words) } else { o.ws(&words) }
        }
        l if l < 106 => {
            let t = o.t;
            o.save_scc();
            o.w(sop2("s_and_b32", t[2], l, 128 + 31));
            o.ws(&vop3(op, t[0], [vs_of(0), t[2], 0]));
            o.high(&vop3(op, t[1], [vs_of(1), t[2], 0]));
            o.w(sopc("s_cmp_lt_u32", l, 128 + 32));
            o.w(sop2("s_cselect_b32", d, t[0], t[1]));
            o.restore_scc();
        }
        _ => return Err("a lane read of a lane in a special register"),
    }
    Ok(())
}

/// `v_writelane_b32 v, s, l`, `l` a constant: the copy that holds lane `l`.
fn writelane(o: &mut Out, inst: &Instruction, v: &super::fields::Valu) -> Result<(), Why> {
    let Some(Operand::Vector { reg, .. }) = v.dst else {
        return Err("a lane write into an SGPR");
    };
    let (Some(s), Some(ls)) = (v.src.first().and_then(source_code), v.src.get(1).and_then(source_code)) else {
        return Err("an unknown source");
    };
    if inst.words.len() != 2 || !(128..=192).contains(&ls) {
        return Err("a lane write to a lane not named by a constant");
    }
    let lane = ls - 128;
    let copy = u32::from(lane >= 32);
    let op = u32::from(inst.opcode);
    let words = vop3(op, u32::from(reg) + copy * o.kshift(), [exec_named(o, s), 128 + (lane & 31), 0]);
    if copy == 1 { o.high(&words) } else { o.ws(&words) }
    Ok(())
}

/// `v_mbcnt_lo/hi_u32_b32 d, m, a`: the bits of `m` below the console lane.
fn mbcnt(o: &mut Out, inst: &Instruction, name: &str) -> Result<(), Why> {
    let w = &inst.words;
    if w.len() != 2 || w[0] >> 8 & 0xFF != 0 || w[1] >> 27 != 0 {
        return Err("a lane count with modifiers");
    }
    let d = w[0] & 0xFF;
    if w[1] & 0x1FF >= 256 {
        return Err("a lane count of a mask in a VGPR");
    }
    let m = exec_named(o, w[1] & 0x1FF);
    let a = w[1] >> 9 & 0x1FF;
    let (e, k) = (o.e, o.kshift());
    let a_of = |copy: u32| if a >= 256 { a + copy * k } else { exec_in(e, a) };
    let lo = opcode(opcodes::VOP3, "v_mbcnt_lo_u32_b32");
    let add = 0x100 + opcode(opcodes::VOP2, "v_add_nc_u32");
    if name == "v_mbcnt_lo_u32_b32" {
        o.hold(Holds::Low);
        o.ws(&vop3(lo, d, [m, a_of(0), 0]));
        // Copy 1: every bit of the low dword is below it.
        o.save_scc();
        o.w(sop1("s_bcnt1_i32_b32", o.t[0], m));
        o.restore_scc();
        o.hold(Holds::High);
        o.high(&vop3(add, d + k, [o.t[0], a_of(1), 0]));
    } else {
        // Copy 0: no bit of the high dword is below it.
        o.hold(Holds::Low);
        o.ws(&vop3(add, d, [ZERO, a_of(0), 0]));
        o.hold(Holds::High);
        o.high(&vop3(lo, d + k, [m, a_of(1), 0]));
    }
    Ok(())
}

fn memory(o: &mut Out, inst: &Instruction, name: &str) -> Result<(), Why> {
    let k = o.kshift();
    let f = inst.fields(true);
    let mut w = inst.words.clone();
    let add8 = |word: u32, shift: u32| -> u32 {
        let r = (word >> shift & 0xFF) + k;
        word & !(0xFF << shift) | (r & 0xFF) << shift
    };
    match &f {
        Fields::Ds {
            dst, addr, data, gds, ..
        } => {
            if *gds
                || name.starts_with("ds_append")
                || name.starts_with("ds_consume")
                || name.starts_with("ds_gws")
                || name.starts_with("ds_ordered")
            {
                return Err("a wave-ordered or GDS operation");
            }
            if addr.is_some() {
                w[1] = add8(w[1], 0);
            }
            if !data.is_empty() {
                w[1] = add8(w[1], 8);
            }
            if data.len() > 1 {
                w[1] = add8(w[1], 16);
            }
            if dst.is_some() {
                w[1] = add8(w[1], 24);
            }
        }
        Fields::Buffer {
            data,
            offen,
            idxen,
            lds,
            ..
        } => {
            if *lds {
                return Err("a buffer load into LDS");
            }
            if *offen || *idxen {
                w[1] = add8(w[1], 0);
            }
            if data.is_some() {
                w[1] = add8(w[1], 8);
            }
        }
        Fields::Image { addr, .. } => {
            w[1] = add8(w[1], 0);
            w[1] = add8(w[1], 8);
            // Non-sequential addresses: one VGPR a byte after the first two words.
            let extra = addr.len().saturating_sub(1);
            for i in 0..extra {
                let (word, byte) = (2 + i / 4, (i % 4) as u32 * 8);
                if let Some(x) = w.get_mut(word) {
                    *x = add8(*x, byte);
                }
            }
        }
        Fields::Flat {
            dst, addr, data, ..
        } => {
            if addr.is_some() {
                w[1] = add8(w[1], 0);
            }
            if data.is_some() {
                w[1] = add8(w[1], 8);
            }
            if dst.is_some() {
                w[1] = add8(w[1], 24);
            }
        }
        _ => return Err("an unknown memory instruction"),
    }
    o.hold(Holds::Low);
    o.ws(&inst.words);
    o.hold(Holds::High);
    o.high(&w);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_what_the_decoder_reads() {
        let code: Vec<u8> = [
            sop1("s_mov_b32", 4, EXEC),
            sop2("s_or_b32", 5, 4, 6),
            sopc("s_cmp_lg_u32", 5, ZERO),
            vop2("v_and_b32", 3, 128 + 31, 0),
            0xBF81_0000, // s_endpgm
        ]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
        let list = decode(&code).unwrap();
        let text: Vec<String> = list.iter().map(|i| i.text(false)).collect();
        assert_eq!(
            text,
            ["s_mov_b32 s4, exec_lo", "s_or_b32 s5, s4, s6", "s_cmp_lg_u32 s5, 0", "v_and_b32 v3, 31, v0", "s_endpgm"]
        );
    }
}
