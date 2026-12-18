//! mac (`MACBOX_METAL_RT_NATIVE=1`, off unless asked for; title-specific):
//! ray queries against Metal's acceleration structures in place of the
//! title's own BVH walks, at the sites `rt_table.rs` lists. After the
//! community fork's ray-query substitution (its site table, taken as it is).
//!
//! A site is one walk loop of one program (found by the container's hash and
//! the loop's byte offsets): the registers that hold its ray, the load of
//! the structure's view, the D3D12 ray flags and instance mask the walk's
//! own code amounts to, t min, and what each register the code after the
//! walk reads means (hit, distance, face, barycentrics, the hit instance's
//! and triangle's fields). The loop's blocks are replaced by synthetic
//! instructions ([`Synthetic`]) that `lower` (`rt_lower.rs`) turns into
//! DXIL's inline `RayQuery`, which Metal Shader Converter turns into Metal's
//! intersection queries. A program not in the table, a site whose blocks are
//! not found, and every program without the switch translate as before.
//!
//! Sites with a body (25 of the 31: the walk runs title code on every
//! candidate triangle, an alpha test or the like, and commits by its
//! result) by `MACBOX_METAL_RT_NATIVE_BODIES`:
//!
//! * `query` (the default): the query hands every candidate to the title's
//!   own body code, which commits it or not, as the walk does.
//! * `geometry` (lossy where a body rejects such a triangle): as `query`,
//!   but a triangle of geometry the title built as opaque is committed
//!   without the body (the fork's form: the walk's "every triangle is a
//!   candidate" ray flag is dropped).
//! * `walk`: such sites keep the software walk.
//! * `opaque` (lossy): one query that takes every triangle as opaque; the
//!   body's code never runs, so alpha-tested geometry blocks rays.
//!
//! `MACBOX_METAL_RT_NATIVE_ONLY=<hash>[,<hash>...]` substitutes only the
//! programs whose table hash (16 hex digits, as in `rt_table.rs`) is
//! listed, optionally `<hash>:<site>` for one site of it;
//! `MACBOX_METAL_RT_NATIVE_SKIP=` the same list, left out. For A/B runs.
//!
//! What a query does not reproduce bit for bit (the report's list): the
//! distance and barycentrics are Metal's own arithmetic (the walk's node
//! tests are emulated in `lower::bvh` from public sources, not the
//! console's either), and of several triangles at the same distance
//! another may be the one reported.

#![allow(dead_code)]

use std::sync::OnceLock;

use crate::gfx10::{Encoding, Fields, Instruction};
use crate::ir::rt_ir;
use crate::ir::{Block, EXEC, Exit, Inst, Program, Reg};

/// `1` or `true` (any case).
fn on(value: Option<&str>) -> bool {
    value.is_some_and(|v| {
        let v = v.trim();
        v == "1" || v.eq_ignore_ascii_case("true")
    })
}

/// Whether sites are substituted (`MACBOX_METAL_RT_NATIVE=1`).
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| on(std::env::var("MACBOX_METAL_RT_NATIVE").ok().as_deref()))
}

/// What a site with a body becomes (`MACBOX_METAL_RT_NATIVE_BODIES`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bodies {
    /// Candidates go to the title's body code (the default).
    Query,
    /// Candidates of geometry not built opaque go to the body (lossy).
    Geometry,
    /// The software walk stays.
    Walk,
    /// One opaque query (lossy).
    Opaque,
}

/// [`Bodies`] of the variable's value; unset or unknown, [`Bodies::Query`].
pub fn bodies_of(value: Option<&str>) -> Bodies {
    match value.map(str::trim) {
        Some(v) if v.eq_ignore_ascii_case("walk") || v == "0" => Bodies::Walk,
        Some(v) if v.eq_ignore_ascii_case("opaque") => Bodies::Opaque,
        Some(v) if v.eq_ignore_ascii_case("geometry") => Bodies::Geometry,
        _ => Bodies::Query,
    }
}

pub fn bodies() -> Bodies {
    static MODE: OnceLock<Bodies> = OnceLock::new();
    *MODE.get_or_init(|| bodies_of(std::env::var("MACBOX_METAL_RT_NATIVE_BODIES").ok().as_deref()))
}

/// A list of `<hash>` and `<hash>:<site>` (16 hex digits, `_` allowed).
fn parse_list(value: &str) -> Vec<(u64, Option<usize>)> {
    value
        .split(',')
        .filter_map(|item| {
            let item = item.trim();
            let (hash, site) = match item.split_once(':') {
                Some((h, s)) => (h, Some(s.trim().parse::<usize>().ok()?)),
                None => (item, None),
            };
            let hash = hash.trim().trim_start_matches("0x").replace('_', "");
            Some((u64::from_str_radix(&hash, 16).ok()?, site))
        })
        .collect()
}

fn listed(list: &[(u64, Option<usize>)], hash: u64, site: usize) -> bool {
    list.iter().any(|&(h, s)| h == hash && s.is_none_or(|s| s == site))
}

/// Whether site `site` of the program `hash` is asked for
/// (`MACBOX_METAL_RT_NATIVE_ONLY`, `MACBOX_METAL_RT_NATIVE_SKIP`).
fn wanted(hash: u64, site: usize) -> bool {
    static LISTS: OnceLock<[Option<Vec<(u64, Option<usize>)>>; 2]> = OnceLock::new();
    let [only, skip] = LISTS.get_or_init(|| {
        ["MACBOX_METAL_RT_NATIVE_ONLY", "MACBOX_METAL_RT_NATIVE_SKIP"]
            .map(|name| std::env::var(name).ok().filter(|v| !v.trim().is_empty()).map(|v| parse_list(&v)))
    });
    wanted_by(only.as_deref(), skip.as_deref(), hash, site)
}

fn wanted_by(only: Option<&[(u64, Option<usize>)]>, skip: Option<&[(u64, Option<usize>)]>, hash: u64, site: usize) -> bool {
    only.is_none_or(|l| listed(l, hash, site)) && !skip.is_some_and(|l| listed(l, hash, site))
}

/// What the translation of a program depends on beyond the program: for
/// the shader cache's key (`None` without the switch).
pub fn cache_salt() -> Option<Vec<u8>> {
    if !enabled() {
        return None;
    }
    let mut salt = b"metal rt native 1 ".to_vec();
    salt.push(bodies() as u8);
    for name in ["MACBOX_METAL_RT_NATIVE_ONLY", "MACBOX_METAL_RT_NATIVE_SKIP"] {
        salt.push(0);
        salt.extend(std::env::var(name).unwrap_or_default().trim().bytes());
    }
    Some(salt)
}

/// The table's programs, by hash, with how many sites each has.
pub fn programs() -> impl Iterator<Item = (u64, usize)> {
    TABLE.iter().map(|e| (e.hash, e.sites.len()))
}

/// The hash the table knows the program of `container` by.
pub fn table_hash(container: &[u8]) -> u64 {
    hash_container(container)
}

/// D3D12 ray flags.
const FORCE_OPAQUE: u32 = 0x1;
const FORCE_NON_OPAQUE: u32 = 0x2;
const ACCEPT_FIRST_HIT_AND_END_SEARCH: u32 = 0x4;
const CULL_BACK_FACING_TRIANGLES: u32 = 0x10;
const CULL_FRONT_FACING_TRIANGLES: u32 = 0x20;
const SKIP_PROCEDURAL_PRIMITIVES: u32 = 0x200;

/// Spare VGPR layout per candidate-body site:
/// - `0`: `PROCEED` flag
/// - `1..=5`: `CANDIDATE_FIELDS` (5 dwords)
/// - `6..=10`: `COMMITTED_FIELDS` (5 dwords)
pub(crate) const PROCEED: u8 = 0;
pub(crate) const CANDIDATE_FIELDS: u8 = 1;
pub(crate) const COMMITTED_FIELDS: u8 = 6;
pub(crate) const FIELD_SLOTS: u8 = 5;
pub(crate) const SPARES: u8 = 11;

/// What a register holds after X (committed hit) or at C (candidate).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Meaning {
    Hit,
    Instance,
    Zero,
    CommittedTOrEntry,
    T,
    HitKind,
    BaryI,
    BaryJ,
}

impl Meaning {
    fn reads_entry(self) -> bool {
        matches!(
            self,
            Meaning::CommittedTOrEntry | Meaning::HitKind | Meaning::BaryI | Meaning::BaryJ
        )
    }
}

/// A field loaded from a hit's instance or triangle node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum Field {
    InstanceId,
    Contribution,
    Base,
    InstanceIndex,
    Geometry,
    Primitive,
}

impl Field {
    /// Slot index `0..5` in `CANDIDATE_FIELDS` / `COMMITTED_FIELDS`, or `None` for constant 0 (`Base`).
    pub(crate) fn slot(self) -> Option<u8> {
        match self {
            Field::InstanceId => Some(0),
            Field::Contribution => Some(1),
            Field::Base => None,
            Field::InstanceIndex => Some(2),
            Field::Geometry => Some(3),
            Field::Primitive => Some(4),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Tmin {
    Const(f32),
    Reg { reg: u8, test: usize },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Commit {
    Eq(u32),
    Ne(u32),
}

pub(crate) struct Body {
    pub(crate) c: usize,
    pub(crate) j: usize,
    pub(crate) decision: u8,
    pub(crate) commit: Commit,
    pub(crate) candidates: &'static [(u8, Meaning)],
    pub(crate) loads: &'static [(usize, Field)],
}

pub(crate) struct Site {
    pub(crate) entry: usize,
    pub(crate) exit: usize,
    pub(crate) test: usize,
    pub(crate) bottom: Option<usize>,
    pub(crate) ray: [u8; 7],
    pub(crate) view: usize,
    pub(crate) roots: &'static [usize],
    pub(crate) flags: u32,
    pub(crate) mask: u32,
    pub(crate) tmin: Tmin,
    pub(crate) outputs: &'static [(u8, Meaning)],
    pub(crate) loads: &'static [(usize, Field)],
    pub(crate) body: Option<Body>,
    pub(crate) pair: Option<usize>,
}

impl Site {
    pub(crate) fn needs_t(&self) -> bool {
        self.outputs
            .iter()
            .any(|&(_, m)| m == Meaning::CommittedTOrEntry)
    }
}

struct Entry {
    hash: u64,
    sites: &'static [Site],
}

const TABLE: &[Entry] = include!("rt_table.rs");

pub(crate) fn site(ordinal: u32) -> Option<&'static Site> {
    let mut n = ordinal as usize;
    for e in TABLE {
        if n < e.sites.len() {
            return Some(&e.sites[n]);
        }
        n -= e.sites.len();
    }
    None
}

/// Synthetic marker magic stored in `Instruction::words[0]`.
const SYNTH_MAGIC: u32 = 0x5251_0000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    Query = 0,
    Init = 1,
    Trace = 2,
    Proceed = 3,
    Candidate = 4,
    Commit = 5,
    Committed = 6,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Synthetic {
    pub(crate) kind: Kind,
    pub(crate) site: u32,
    pub(crate) spare: u8,
    /// The query's D3D12 ray flags.
    pub(crate) flags: u32,
}

impl Synthetic {
    pub(crate) fn of(inst: &Instruction) -> Option<Self> {
        if inst.encoding == Encoding::Sopp
            && inst.words.len() == 3
            && (inst.words[0] & 0xFFFF_0000) == SYNTH_MAGIC
        {
            let kind = match inst.words[0] & 0xFF {
                0 => Kind::Query,
                1 => Kind::Init,
                2 => Kind::Trace,
                3 => Kind::Proceed,
                4 => Kind::Candidate,
                5 => Kind::Commit,
                6 => Kind::Committed,
                _ => return None,
            };
            let spare = ((inst.words[0] >> 8) & 0xFF) as u8;
            Some(Self {
                kind,
                site: inst.words[1],
                spare,
                flags: inst.words[2],
            })
        } else {
            None
        }
    }

    pub(crate) fn proceed(self) -> Reg {
        Reg::V((self.spare + PROCEED).into())
    }

    pub(crate) fn candidate_fields(self) -> [Reg; 5] {
        std::array::from_fn(|k| Reg::V((self.spare + CANDIDATE_FIELDS + k as u8).into()))
    }

    pub(crate) fn committed_fields(self) -> [Reg; 5] {
        std::array::from_fn(|k| Reg::V((self.spare + COMMITTED_FIELDS + k as u8).into()))
    }

    pub(crate) fn operand_reads(self, lanes: u8) -> Vec<Reg> {
        let mut regs: Vec<Reg> = (0..lanes).map(|k| Reg::S(EXEC + k)).collect();
        let Some(s) = site(self.site) else {
            return regs;
        };
        let mut add = |r: Reg| {
            if !regs.contains(&r) {
                regs.push(r);
            }
        };
        match self.kind {
            Kind::Query => {
                for &r in &s.ray {
                    add(Reg::V(r.into()));
                }
                if let Tmin::Reg { reg, .. } = s.tmin {
                    add(Reg::V(reg.into()));
                }
                for &(r, m) in s.outputs {
                    if m.reads_entry() {
                        add(Reg::V(r.into()));
                    }
                }
            }
            Kind::Init | Kind::Proceed | Kind::Candidate => {}
            Kind::Trace => {
                for &r in &s.ray {
                    add(Reg::V(r.into()));
                }
                if let Tmin::Reg { reg, .. } = s.tmin {
                    add(Reg::V(reg.into()));
                }
            }
            Kind::Commit => {
                if let Some(body) = &s.body {
                    add(Reg::V(body.decision.into()));
                }
            }
            Kind::Committed => {
                for &(r, m) in s.outputs {
                    if m.reads_entry() {
                        add(Reg::V(r.into()));
                    }
                }
            }
        }
        regs
    }

    fn make_inst(self, offset: usize, wave64: bool) -> Inst {
        let lanes = 1 + u8::from(wave64);
        let mut reads = self.operand_reads(lanes);
        if matches!(self.kind, Kind::Candidate | Kind::Commit) && !reads.contains(&self.proceed()) {
            reads.push(self.proceed());
        }
        let mut writes = Vec::new();
        let mut add_w = |r: Reg| {
            if !writes.contains(&r) {
                writes.push(r);
            }
            if !reads.contains(&r) {
                reads.push(r);
            }
        };
        match self.kind {
            Kind::Init => {
                for k in 0..SPARES {
                    add_w(Reg::V((self.spare + k).into()));
                }
            }
            Kind::Query => {
                if let Some(s) = site(self.site) {
                    for &(r, _) in s.outputs {
                        add_w(Reg::V(r.into()));
                    }
                    if !s.loads.is_empty() {
                        for r in self.committed_fields() {
                            add_w(r);
                        }
                    }
                }
            }
            Kind::Trace => {
                add_w(self.proceed());
            }
            Kind::Commit => {}
            Kind::Proceed => {
                add_w(self.proceed());
            }
            Kind::Candidate => {
                if let Some(s) = site(self.site)
                    && let Some(body) = &s.body
                {
                    for &(r, _) in body.candidates {
                        add_w(Reg::V(r.into()));
                    }
                }
                for r in self.candidate_fields() {
                    add_w(r);
                }
            }
            Kind::Committed => {
                if let Some(s) = site(self.site) {
                    for &(r, _) in s.outputs {
                        add_w(Reg::V(r.into()));
                    }
                }
                for r in self.committed_fields() {
                    add_w(r);
                }
            }
        }
        let tag = SYNTH_MAGIC | (u32::from(self.spare) << 8) | (self.kind as u32);
        Inst {
            machine: marker(offset, vec![tag, self.site, self.flags]),
            fields: Fields::Sopp { imm: 0 },
            reads: reads.into_iter().map(|r| (r, rt_ir::NONE)).collect(),
            writes: writes.into_iter().map(|r| (r, rt_ir::NONE)).collect(),
        }
    }
}

/// A machine instruction that stands for a synthetic one: an `s_nop` (so
/// every pass that asks for its name sees an instruction without effects of
/// its own) with `words` in place of its dword.
fn marker(offset: usize, words: Vec<u32>) -> Instruction {
    // s_nop, then s_endpgm for the decoder's end.
    let bytes: Vec<u8> = [0xBF80_0000u32, 0xBF81_0000].iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut m = crate::gfx10::decode(&bytes).ok().and_then(|d| d.into_iter().next()).expect("s_nop decodes");
    debug_assert_eq!(m.encoding, Encoding::Sopp);
    m.offset = offset;
    m.words = words;
    m
}

fn hash_container(raw: &[u8]) -> u64 {
    let h = blake3::hash(raw);
    u64::from_be_bytes(h.as_bytes()[..8].try_into().expect("8 bytes"))
}

fn first_ordinal(hash: u64) -> u32 {
    TABLE
        .iter()
        .take_while(|e| e.hash != hash)
        .map(|e| e.sites.len() as u32)
        .sum()
}

fn highest_vgpr(p: &Program) -> u16 {
    let mut hi = 0u16;
    for b in &p.blocks {
        for inst in &b.insts {
            for &(r, _) in inst.reads.iter().chain(&inst.writes) {
                if let Reg::V(v) = r {
                    hi = hi.max(u16::from(v) + 1);
                }
            }
        }
    }
    hi
}

#[derive(Clone, Copy)]
enum LoadSrc {
    Const(u8),
    Reg(u8),
}

fn replace_load(blocks: &mut [Block], offset: usize, from: LoadSrc, wave64: bool) -> bool {
    let mut found = false;
    let src = match from {
        LoadSrc::Const(k) if k <= 64 => 128 + u32::from(k),
        LoadSrc::Reg(v) => 256 + u32::from(v),
        LoadSrc::Const(_) => return false,
    };
    for block in blocks.iter_mut() {
        for inst in block.insts.iter_mut().filter(|i| i.machine.offset == offset) {
            let word = match (inst.writes.first().map(|w| w.0), from) {
                (Some(Reg::V(dst)), _) => 0x7E00_0000 | (u32::from(dst) << 17) | (1 << 9) | src,
                (Some(Reg::S(dst)), LoadSrc::Const(_)) if dst < 106 => {
                    0xBE80_0000 | (u32::from(dst) << 16) | (3 << 8) | src
                }
                _ => continue,
            };
            let mut bytes = [0u8; 8];
            bytes[..4].copy_from_slice(&word.to_le_bytes());
            bytes[4..].copy_from_slice(&0xBF81_0000u32.to_le_bytes());
            if let Ok(decoded) = crate::gfx10::decode(&bytes)
                && let Some(mut m) = decoded.into_iter().next()
            {
                m.offset = offset;
                if let Ok(Some(new_inst)) = rt_ir::inst_of(m, wave64, 256) {
                    *inst = new_inst;
                    found = true;
                }
            }
        }
    }
    found
}

fn decode_word(word: u32, offset: usize, wave64: bool) -> Result<Inst, &'static str> {
    let mut bytes = [0u8; 8];
    bytes[..4].copy_from_slice(&word.to_le_bytes());
    bytes[4..].copy_from_slice(&0xBF81_0000u32.to_le_bytes());
    let decoded = crate::gfx10::decode(&bytes).map_err(|_| "decode synthetic")?;
    let mut m = decoded.into_iter().next().ok_or("decode empty")?;
    m.offset = offset;
    rt_ir::inst_of(m, wave64, 256)
        .map_err(|_| "inst_of synthetic")?
        .ok_or("dropped synthetic")
}

/// With `MACBOX_METAL_RT_NATIVE=1`: `p`, the program of the container
/// `container_raw`, with its listed walks replaced by synthetic ray-query
/// instructions; `None` when the table does not list the program, none of
/// its sites is found or asked for, or the switch is off.
pub fn substituted(container_raw: &[u8], p: &Program) -> Option<Program> {
    if !enabled() {
        return None;
    }
    substituted_as(container_raw, p, bodies(), &wanted)
}

/// [`substituted`] whatever the switch says, with sites that have a body
/// made as `bodies` says and only the sites `wanted(hash, site)` keeps.
pub fn substituted_as(container_raw: &[u8], p: &Program, bodies: Bodies, wanted: &dyn Fn(u64, usize) -> bool) -> Option<Program> {
    let hash = hash_container(container_raw);
    let entry = TABLE.iter().find(|e| e.hash == hash)?;
    let base_ord = first_ordinal(hash);
    let shared_spare = highest_vgpr(p);

    struct MatchedSite {
        ord: u32,
        site: &'static Site,
        eb: usize,
        xb: usize,
        spare: u8,
        flags: u32,
        cj: Option<((usize, usize), (usize, usize))>,
    }

    let mut matched: Vec<MatchedSite> = Vec::new();
    for (idx, s) in entry.sites.iter().enumerate() {
        if !wanted(hash, idx) {
            continue;
        }
        let Some(eb) = p.blocks.iter().position(|b| b.offset == s.entry) else {
            continue;
        };
        let Some(xb) = p.blocks.iter().position(|b| b.offset == s.exit) else {
            continue;
        };
        let has_bvh = p.blocks.iter().any(|b| {
            b.insts.iter().any(|i| {
                i.machine.offset == s.test
                    && matches!(
                        i.name(),
                        "image_bvh64_intersect_ray" | "image_bvh_intersect_ray"
                    )
            })
        });
        let has_view = p
            .blocks
            .iter()
            .any(|b| b.insts.iter().any(|i| i.machine.offset == s.view));
        if !has_bvh || !has_view {
            continue;
        }
        let (spare, cj) = if let Some(body) = &s.body {
            if bodies == Bodies::Walk {
                continue;
            }
            if shared_spare + u16::from(SPARES) > 256 {
                continue;
            }
            if bodies == Bodies::Opaque {
                // One opaque query (lossy): the body's code never runs; the
                // committed hit's outputs and field loads are kept.
                (shared_spare as u8, None)
            } else {
                let find_inst = |off: usize| -> Option<(usize, usize)> {
                    let bi = p
                        .blocks
                        .iter()
                        .enumerate()
                        .filter(|(_, blk)| blk.offset <= off)
                        .max_by_key(|(_, blk)| blk.offset)
                        .map(|(bi, _)| bi)?;
                    let ii = p.blocks[bi]
                        .insts
                        .iter()
                        .position(|ins| ins.machine.offset >= off)
                        .unwrap_or(p.blocks[bi].insts.len());
                    Some((bi, ii))
                };
                let (Some(c_pos), Some(j_pos)) = (find_inst(body.c), find_inst(body.j)) else {
                    continue;
                };
                (shared_spare as u8, Some((c_pos, j_pos)))
            }
        } else {
            if !s.loads.is_empty() {
                if shared_spare + u16::from(SPARES) > 256 {
                    continue;
                }
                (shared_spare as u8, None)
            } else {
                (0, None)
            }
        };
        // The walk's own flags (triangles only: the title builds no
        // procedural geometry), or what the lossy forms make of them.
        let flags = SKIP_PROCEDURAL_PRIMITIVES
            | match (&s.body, bodies) {
                (None, _) | (Some(_), Bodies::Query | Bodies::Walk) => s.flags,
                (Some(_), Bodies::Geometry) => s.flags & !FORCE_NON_OPAQUE,
                (Some(_), Bodies::Opaque) => s.flags & !FORCE_NON_OPAQUE | FORCE_OPAQUE,
            };
        matched.push(MatchedSite {
            ord: base_ord + idx as u32,
            site: s,
            eb,
            xb,
            spare,
            flags,
            cj,
        });
    }
    if matched.is_empty() {
        return None;
    }

    let rebuilt = rt_ir::rebuilt(p, |blocks| {
        for ms in &matched {
            let s = ms.site;
            // Replace root-pointer header loads with constant 1.
            for &root_off in s.roots {
                let _ = replace_load(blocks, root_off, LoadSrc::Const(1), p.wave64);
            }
            if let (Some(body), Some((c_pos, j_pos))) = (&s.body, ms.cj) {
                // Insert Init at start of block 0.
                let init_s = Synthetic {
                    kind: Kind::Init,
                    site: ms.ord,
                    spare: ms.spare,
                    flags: ms.flags,
                };
                let b0_off = blocks[0].offset;
                blocks[0].insts.insert(0, init_s.make_inst(b0_off, p.wave64));

                // Rewrite committed and candidate field loads to read spare VGPRs.
                for &(o, field) in s.loads {
                    let from = field
                        .slot()
                        .map_or(LoadSrc::Const(0), |k| LoadSrc::Reg(ms.spare + COMMITTED_FIELDS + k));
                    let _ = replace_load(blocks, o, from, p.wave64);
                }
                for &(o, field) in body.loads {
                    let from = field
                        .slot()
                        .map_or(LoadSrc::Const(0), |k| LoadSrc::Reg(ms.spare + CANDIDATE_FIELDS + k));
                    let _ = replace_load(blocks, o, from, p.wave64);
                }

                let n = blocks.len();
                let (head, cand, commit, out) = (n, n + 1, n + 2, n + 3);
                let mk_blk = |offset: usize, insts: Vec<Inst>, exit: Exit| Block {
                    offset,
                    preds: Vec::new(),
                    phis: Vec::new(),
                    insts,
                    exit,
                };

                let into = if c_pos.1 == 0 {
                    c_pos.0
                } else {
                    let end = if c_pos.0 == j_pos.0 {
                        j_pos.1
                    } else {
                        blocks[c_pos.0].insts.len()
                    };
                    let tail = blocks[c_pos.0].insts[c_pos.1..end].to_vec();
                    let exit = if c_pos.0 == j_pos.0 {
                        Exit::Jump(commit)
                    } else {
                        blocks[c_pos.0].exit
                    };
                    blocks.push(mk_blk(body.c, tail, exit));
                    n + 4
                };
                if c_pos.1 == 0 || c_pos.0 != j_pos.0 {
                    blocks[j_pos.0].insts.truncate(j_pos.1);
                    blocks[j_pos.0].exit = Exit::Jump(commit);
                }

                let trace_s = Synthetic {
                    kind: Kind::Trace,
                    site: ms.ord,
                    spare: ms.spare,
                    flags: ms.flags,
                };
                blocks[ms.eb].insts = vec![trace_s.make_inst(s.entry, p.wave64)];
                blocks[ms.eb].exit = Exit::Jump(head);

                let proceed_s = Synthetic {
                    kind: Kind::Proceed,
                    site: ms.ord,
                    spare: ms.spare,
                    flags: ms.flags,
                };
                let flag = u32::from(ms.spare + PROCEED);
                // v_cmp_ne_u32_e32 vcc, 0, v<flag>; s_cbranch_vccz -1 (target 0 fits in 4-byte slice)
                let test = decode_word(0x7C00_0000 | (0xC5 << 17) | (flag << 9) | 128, s.entry, p.wave64)?;
                let branch = decode_word(0xBF80_0000 | (6 << 16) | 0xFFFF, s.entry, p.wave64)?;
                let cand_s = Synthetic {
                    kind: Kind::Candidate,
                    site: ms.ord,
                    spare: ms.spare,
                    flags: ms.flags,
                };
                let commit_s = Synthetic {
                    kind: Kind::Commit,
                    site: ms.ord,
                    spare: ms.spare,
                    flags: ms.flags,
                };
                let committed_s = Synthetic {
                    kind: Kind::Committed,
                    site: ms.ord,
                    spare: ms.spare,
                    flags: ms.flags,
                };
                let mut added = vec![
                    mk_blk(
                        s.entry,
                        vec![proceed_s.make_inst(s.entry, p.wave64), test, branch],
                        Exit::Branch {
                            taken: out,
                            not_taken: cand,
                        },
                    ),
                    mk_blk(body.c, vec![cand_s.make_inst(body.c, p.wave64)], Exit::Jump(into)),
                    mk_blk(body.j, vec![commit_s.make_inst(body.j, p.wave64)], Exit::Jump(head)),
                    mk_blk(
                        s.exit,
                        vec![committed_s.make_inst(s.exit, p.wave64)],
                        Exit::Jump(ms.xb),
                    ),
                ];
                let tail: Vec<Block> = blocks.drain(n..).collect();
                blocks.append(&mut added);
                blocks.extend(tail);
            } else {
                // One opaque query: a site without a body, or a site with
                // one under `MACBOX_METAL_RT_NATIVE_BODIES=opaque`.
                if !s.loads.is_empty() {
                    let init_s = Synthetic {
                        kind: Kind::Init,
                        site: ms.ord,
                        spare: ms.spare,
                        flags: ms.flags,
                    };
                    let b0_off = blocks[0].offset;
                    blocks[0].insts.insert(0, init_s.make_inst(b0_off, p.wave64));
                    for &(o, field) in s.loads {
                        let from = field
                            .slot()
                            .map_or(LoadSrc::Const(0), |k| LoadSrc::Reg(ms.spare + COMMITTED_FIELDS + k));
                        let _ = replace_load(blocks, o, from, p.wave64);
                    }
                }
                let synth = Synthetic {
                    kind: Kind::Query,
                    site: ms.ord,
                    spare: ms.spare,
                    flags: ms.flags,
                };
                blocks[ms.eb].insts = vec![synth.make_inst(s.entry, p.wave64)];
                blocks[ms.eb].exit = Exit::Jump(ms.xb);
            }
        }
        // Clear blocks made unreachable so `resource::track` never sees dead BVH ops.
        let nb = blocks.len();
        let mut seen = vec![false; nb];
        let mut stack = vec![0usize];
        while let Some(u) = stack.pop() {
            if u < nb && !seen[u] {
                seen[u] = true;
                match blocks[u].exit {
                    Exit::Jump(t) => stack.push(t),
                    Exit::Branch { taken, not_taken, .. } => {
                        stack.push(taken);
                        stack.push(not_taken);
                    }
                    Exit::End | Exit::Indirect => {}
                }
            }
        }
        for (u, block) in blocks.iter_mut().enumerate() {
            if !seen[u] {
                block.insts.clear();
                block.exit = Exit::End;
            }
        }
        Ok(())
    });

    rebuilt.ok()
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_synthetic_vcc_branch_words() {
        let test = decode_word(0x7C00_0000 | (0xC5 << 17) | (16 << 9) | 128, 0x100, false)
            .expect("v_cmp_ne_u32_e32 must decode");
        assert_eq!(test.name(), "v_cmp_ne_u32");
        let branch = decode_word(0xBF80_0000 | (6 << 16) | 0xFFFF, 0x100, false)
            .expect("s_cbranch_vccz must decode");
        assert_eq!(branch.name(), "s_cbranch_vccz");
    }

    /// A synthetic instruction reads back as what it was made from, and is
    /// an `s_nop` to every pass that asks for its name.
    #[test]
    fn a_synthetic_instruction_reads_back() {
        for kind in [Kind::Query, Kind::Init, Kind::Trace, Kind::Proceed, Kind::Candidate, Kind::Commit, Kind::Committed] {
            let s = Synthetic { kind, site: 3, spare: 200, flags: 0x211 };
            let inst = s.make_inst(0x438, false);
            assert_eq!(inst.name(), "s_nop");
            assert_eq!(inst.machine.offset, 0x438);
            assert_eq!(Synthetic::of(&inst.machine), Some(s), "{kind:?}");
        }
        // A real `s_nop` (one dword) is not one.
        let real = crate::gfx10::decode(&[0x00, 0x00, 0x80, 0xBF, 0x00, 0x00, 0x81, 0xBF]).unwrap();
        assert_eq!(Synthetic::of(&real[0]), None);
    }

    #[test]
    fn the_body_modes_are_read_by_name() {
        assert_eq!(bodies_of(None), Bodies::Query);
        assert_eq!(bodies_of(Some("query")), Bodies::Query);
        assert_eq!(bodies_of(Some(" Walk ")), Bodies::Walk);
        assert_eq!(bodies_of(Some("0")), Bodies::Walk);
        assert_eq!(bodies_of(Some("opaque")), Bodies::Opaque);
        assert_eq!(bodies_of(Some("GEOMETRY")), Bodies::Geometry);
        assert_eq!(bodies_of(Some("anything else")), Bodies::Query);
        assert!(on(Some("1")) && on(Some("True")) && !on(Some("0")) && !on(None));
    }

    #[test]
    fn the_only_and_skip_lists_choose_programs_and_sites() {
        let list = parse_list("0123456789abcdef, 0xfedc_ba98_7654_3210:2 ,nonsense,36f04a4ed0ad1d9b:x");
        assert_eq!(list, vec![(0x0123_4567_89ab_cdef, None), (0xfedc_ba98_7654_3210, Some(2))]);
        assert!(wanted_by(None, None, 1, 0));
        assert!(wanted_by(Some(&list), None, 0x0123_4567_89ab_cdef, 1));
        assert!(wanted_by(Some(&list), None, 0xfedc_ba98_7654_3210, 2));
        assert!(!wanted_by(Some(&list), None, 0xfedc_ba98_7654_3210, 3));
        assert!(!wanted_by(Some(&list), None, 0x0011_2233_4455_6677, 0));
        assert!(!wanted_by(None, Some(&list), 0x0123_4567_89ab_cdef, 0));
        assert!(wanted_by(None, Some(&list), 0xfedc_ba98_7654_3210, 1));
        assert!(!wanted_by(Some(&list), Some(&list), 0x0123_4567_89ab_cdef, 0));
    }

    /// The table as data: programs listed once, every site's ordinal finds
    /// it, and each site's fields are ones the lowering can give.
    #[test]
    fn the_table_is_consistent() {
        let mut hashes: Vec<u64> = TABLE.iter().map(|e| e.hash).collect();
        hashes.sort_unstable();
        hashes.dedup();
        assert_eq!(hashes.len(), TABLE.len());
        let (mut ordinal, mut bodies) = (0u32, 0);
        for e in TABLE {
            assert_eq!(first_ordinal(e.hash), ordinal);
            for s in e.sites {
                let found = site(ordinal).expect("a site by its ordinal");
                assert_eq!((found.entry, found.exit, found.test, found.view), (s.entry, s.exit, s.test, s.view));
                ordinal += 1;
                assert!(s.entry < s.exit && s.mask != 0 && s.mask <= 0xFF, "{:#x}", s.entry);
                // Opaque and not opaque at once is no ray flag set.
                assert_ne!(s.flags & (FORCE_OPAQUE | FORCE_NON_OPAQUE), FORCE_OPAQUE | FORCE_NON_OPAQUE);
                assert_ne!(
                    s.flags & (CULL_BACK_FACING_TRIANGLES | CULL_FRONT_FACING_TRIANGLES),
                    CULL_BACK_FACING_TRIANGLES | CULL_FRONT_FACING_TRIANGLES
                );
                // A committed hit has no candidate distance to give.
                assert!(s.outputs.iter().all(|o| o.1 != Meaning::T), "{:#x}", s.entry);
                match &s.body {
                    Some(body) => {
                        bodies += 1;
                        assert!(s.entry < body.c && body.c <= body.j && body.j < s.exit, "{:#x}", s.entry);
                        assert!(body.candidates.iter().all(|o| o.1 != Meaning::CommittedTOrEntry), "{:#x}", s.entry);
                    }
                    // Without a body nothing can commit a candidate: the walk takes every triangle.
                    None => assert_ne!(s.flags & FORCE_OPAQUE, 0, "{:#x}", s.entry),
                }
            }
        }
        assert_eq!(site(ordinal).map(|s| s.entry), None);
        assert!(bodies <= ordinal);
        assert_eq!(programs().map(|(_, n)| n).sum::<usize>(), ordinal as usize);
    }

    /// A program the table does not list is left alone.
    #[test]
    fn an_unlisted_program_is_not_substituted() {
        let p = Program { blocks: Vec::new(), wave64: false, inputs: Vec::new(), thread_counts: false };
        assert!(substituted_as(b"not a listed container", &p, Bodies::Query, &|_, _| true).is_none());
    }
}
