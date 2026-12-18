//! mac: `MACBOX_METAL_DUMP_PROGRAM=<hash>[,<hash>...]` (default off): the
//! resources a named compute program binds, copied on the GPU right before
//! and right after each of its dispatches (`crate::list::metal`) in the
//! frames `MACBOX_CAPTURE_FRAMES` / `MACBOX_CAPTURE_WORLD` list, into the
//! folder `MACBOX_CAPTURE` names. A diagnostic: with the switch unset
//! nothing here runs and nothing is recorded.
//!
//! What is copied, per matching dispatch: every root view (CBV/SRV/UAV and
//! the views user data names), every descriptor-table view the program
//! reads (`UsedResource`), every title buffer a pair of root-constant dwords
//! points into, and, for `ExecuteIndirect`, its argument records and count.
//! Buffers are copied from title memory into shared Metal buffers; textures
//! are downloaded level by level, slice by slice, tightly packed. The bytes
//! are written once the GPU has run the frame (a later present), as raw
//! `.bin` files with one line each in `dump-index.txt` (see
//! [`IndexLine`]). No conversion: what the GPU held, exactly.
//!
//! `MACBOX_METAL_DUMP_ADDRESS=<va>[+<len>][,...]` (default off): also every
//! dispatch, direct or indirect, of any program, that binds a buffer
//! overlapping those title ranges (its views, the buffers its root
//! constants point into, its indirect records and count). `va` is hex
//! (`0x` optional), `len` decimal or `0x` hex (1 when left out).
//!
//! Every index line also says where the dispatch ran ([`place_text`]): the
//! queue (`gfx`, `compute`, `copy`) and list it was executed on, its segment,
//! the submission it went to the one Metal queue in and its place there,
//! and `order`, its rank among the frame's dumped dispatches as the GPU
//! runs them. `dump-order-f<frame>.txt` lists those dispatches in that order
//! together with the queues' Signals and Waits of the frame ([`Event`]).
//!
//! `MACBOX_METAL_DUMP_MAX` (8): dispatches of one program dumped per frame.
//! `MACBOX_METAL_DUMP_MB` (6144): the run's byte budget, after which
//! nothing more is copied. `MACBOX_METAL_DUMP_BUFFER_MB` (64): the most one
//! buffer copy takes.

use std::fmt;
use std::path::PathBuf;

/// The hashes a value of `MACBOX_METAL_DUMP_PROGRAM` names (lowercase).
pub(crate) fn programs_for(value: Option<&str>) -> Vec<String> {
    value
        .unwrap_or("")
        .split([',', ' ', ';'])
        .map(|h| h.trim().trim_start_matches("0x").to_ascii_lowercase())
        .filter(|h| !h.is_empty())
        .collect()
}

/// The title ranges `(start, len)` a value of `MACBOX_METAL_DUMP_ADDRESS`
/// names: `<va>[+<len>]`, comma-separated; `va` hex, `len` decimal or
/// `0x` hex, 1 when left out.
pub(crate) fn ranges_for(value: Option<&str>) -> Vec<(u64, u64)> {
    let hex = |t: &str| u64::from_str_radix(t.trim().trim_start_matches("0x").trim_start_matches("0X"), 16).ok();
    value
        .unwrap_or("")
        .split([',', ' ', ';'])
        .filter(|r| !r.trim().is_empty())
        .filter_map(|r| {
            let (va, len) = r.split_once('+').unwrap_or((r, ""));
            let len = len.trim();
            let len = if len.is_empty() {
                Some(1)
            } else if len.starts_with("0x") || len.starts_with("0X") {
                hex(len)
            } else {
                len.parse().ok()
            };
            Some((hex(va)?, len?.max(1)))
        })
        .collect()
}

/// Whether `[va, va + len)` overlaps one of `ranges`.
pub(crate) fn overlaps(ranges: &[(u64, u64)], va: u64, len: u64) -> bool {
    let end = va.saturating_add(len.max(1));
    ranges.iter().any(|&(start, n)| va < start.saturating_add(n) && start < end)
}

/// A queue type's name (D3D12's: 0 graphics, 2 compute, 3 copy).
pub(crate) fn queue_name(kind: u32) -> String {
    match kind {
        0 => "gfx".into(),
        2 => "compute".into(),
        3 => "copy".into(),
        n => format!("type{n}"),
    }
}

/// Where a recorded segment went: the queue (its address and type) and list
/// it was executed on, the execute call's number, the submission (the one
/// Metal queue's FIFO token, 0 until it is submitted) and the segment's
/// place among that submission's segments, and the memory waits at its start.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SegPlace {
    pub(crate) queue: usize,
    pub(crate) kind: u32,
    pub(crate) list: usize,
    pub(crate) exec: u64,
    pub(crate) submit: u64,
    pub(crate) pos: usize,
    pub(crate) waits: usize,
}

/// The GPU order key of a dispatch: submission, place in it, word in its
/// segment (`usize::MAX` places an event after the whole submission).
pub(crate) type OrderKey = (u64, usize, usize, u64);

/// A dispatch's key; none until its segment was submitted.
pub(crate) fn order_key(place: Option<&SegPlace>, at: usize, tick: u64) -> Option<OrderKey> {
    place.filter(|p| p.submit != 0).map(|p| (p.submit, p.pos, at, tick))
}

/// The rank of each key in GPU order (keys of none last, in their order).
pub(crate) fn ranks(keys: &[Option<OrderKey>]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..keys.len()).collect();
    idx.sort_by_key(|&i| (keys[i].is_none(), keys[i], i));
    let mut out = vec![0; keys.len()];
    for (rank, i) in idx.into_iter().enumerate() {
        out[i] = rank;
    }
    out
}

/// The index's placement fields of a dispatch in segment `segment`, at word
/// `at` of it, `order` its rank.
pub(crate) fn place_text(segment: u64, place: Option<&SegPlace>, at: usize, order: Option<usize>) -> String {
    let order = order.map_or("-".to_string(), |o| o.to_string());
    match place {
        Some(p) => format!(
            "queue={}@{:#x} list={:#x} segment={segment} exec={} submit={} pos={} at={at} waits={} order={order}",
            queue_name(p.kind),
            p.queue,
            p.list,
            p.exec,
            if p.submit == 0 { "-".to_string() } else { p.submit.to_string() },
            p.pos,
            p.waits,
        ),
        None => format!("queue=- list=- segment={segment} exec=- submit=- pos=- at={at} waits=- order={order}"),
    }
}

/// An indirect dispatch's argument source as the index shows it: the title
/// address of its first record (buffer base and offset), the record stride
/// and count, and the count word's address.
pub(crate) fn args_text(base: u64, offset: u64, stride: u32, max: u32, count: Option<u64>) -> String {
    let count = count.map_or("-".to_string(), |c| format!("{c:#x}"));
    format!("{:#x}(base={base:#x}+{offset:#x},stride={stride},max={max},count={count})", base + offset)
}

/// Frame numbers in a comma-separated list.
pub(crate) fn numbers_in(value: Option<&str>) -> Vec<u64> {
    value.unwrap_or("").split(',').filter_map(|f| f.trim().parse().ok()).collect()
}

/// The folder a value of `MACBOX_CAPTURE` names, for a Windows process
/// under Wine: a `Z:\...` or `Z:/...` path as given; a Unix path (`/...`)
/// is on drive `Z:` (Wine's root), not on the current drive.
pub(crate) fn folder_for(value: &str) -> Option<PathBuf> {
    let v = value.trim();
    if v.is_empty() {
        return None;
    }
    if v.starts_with('/') && !v.starts_with("//") {
        return Some(PathBuf::from(format!("Z:{}", v.replace('/', "\\"))));
    }
    Some(PathBuf::from(v))
}

/// Bytes per texel (or block) and the block's width of Metal pixel format
/// `f`; none for depth, stencil and what is not known.
pub(crate) fn texel(f: u64) -> Option<(u64, u32)> {
    Some(match f {
        1..=14 => (1, 1),
        20..=43 => (2, 1),
        50..=94 => (4, 1),
        103..=115 => (8, 1),
        123..=125 => (16, 1),
        130 | 131 | 140 | 141 => (8, 4),
        132..=135 | 142 | 143 | 150..=153 => (16, 4),
        _ => return None,
    })
}

/// A level's rows: the bytes a row of blocks takes, and an image of them.
pub(crate) fn level_pitch(f: u64, width: u32, height: u32) -> Option<(u64, u64)> {
    let (bytes, block) = texel(f)?;
    let row = u64::from(width.div_ceil(block)) * bytes;
    Some((row, row * u64::from(height.div_ceil(block))))
}

/// Before or after the dispatch.
#[cfg_attr(not(windows), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum When {
    Before,
    After,
}

impl When {
    pub(crate) fn name(self) -> &'static str {
        match self {
            When::Before => "before",
            When::After => "after",
        }
    }
}

/// One line of `dump-index.txt`: a file's frame, dispatch (the frame's
/// sequence number), program, slot, side of the dispatch and what it holds.
/// `kind` is `buf`, `tex`, `args` (indirect records), `count` (indirect
/// count) or `missing` (named but not copied: `note` says why). Textures:
/// `format` is the Metal pixel format number, then `/` and the console's;
/// levels follow each other, each slice by slice (each 3D level whole),
/// rows tightly packed (`row_pitch` is level 0's). Buffers: `address` is
/// the title address copied from, `len` the bytes copied.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct IndexLine {
    pub(crate) frame: u64,
    pub(crate) seq: u64,
    pub(crate) hash: String,
    pub(crate) slot: String,
    pub(crate) when: &'static str,
    pub(crate) kind: &'static str,
    pub(crate) file: String,
    pub(crate) format: String,
    pub(crate) size: [u32; 3],
    pub(crate) layers: u32,
    pub(crate) mips: u32,
    pub(crate) row_pitch: u64,
    pub(crate) address: u64,
    pub(crate) len: u64,
    pub(crate) groups: [u32; 3],
    pub(crate) threads: [u64; 3],
    pub(crate) indirect: bool,
    /// An indirect dispatch's argument source ([`args_text`]); `-` direct.
    pub(crate) args: String,
    pub(crate) consts: String,
    /// [`place_text`]'s fields, filled when the line is written.
    pub(crate) place: String,
    /// What made it dumped: `program` or `address`.
    pub(crate) matched: &'static str,
    pub(crate) note: String,
}

impl fmt::Display for IndexLine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "f={} seq={} hash={} slot={} when={} kind={} file={} format={} w={} h={} depth={} layers={} mips={} row_pitch={} address={:#x} len={} groups=[{},{},{}] threads=[{},{},{}] indirect={} args={} consts=[{}]",
            self.frame,
            self.seq,
            self.hash,
            self.slot,
            self.when,
            self.kind,
            if self.file.is_empty() { "-" } else { &self.file },
            if self.format.is_empty() { "-" } else { &self.format },
            self.size[0],
            self.size[1],
            self.size[2],
            self.layers,
            self.mips,
            self.row_pitch,
            self.address,
            self.len,
            self.groups[0],
            self.groups[1],
            self.groups[2],
            self.threads[0],
            self.threads[1],
            self.threads[2],
            u8::from(self.indirect),
            if self.args.is_empty() { "-" } else { &self.args },
            self.consts,
        )?;
        if !self.matched.is_empty() {
            write!(f, " matched={}", self.matched)?;
        }
        if !self.place.is_empty() {
            write!(f, " {}", self.place)?;
        }
        if !self.note.is_empty() {
            write!(f, " note={}", self.note.replace(' ', "_"))?;
        }
        Ok(())
    }
}

/// A file's name: `dump-f<frame>-<seq>-<hash>-<slot>-<when>.bin`.
pub(crate) fn file_name(frame: u64, seq: u64, hash: &str, slot: &str, when: When) -> String {
    let slot: String = slot.chars().map(|c| if c.is_ascii_alphanumeric() || c == '+' { c } else { '_' }).collect();
    format!("dump-f{frame}-{seq:03}-{hash}-{slot}-{}.bin", when.name())
}

/// Root constants as the index shows them: `slot:dword,dword;...` in hex.
pub(crate) fn consts_text(sets: &[(u32, Vec<u32>)]) -> String {
    let mut s = String::new();
    for (i, (slot, values)) in sets.iter().enumerate() {
        if i != 0 {
            s.push(';');
        }
        s.push_str(&format!("r{slot}:"));
        for (j, v) in values.iter().enumerate() {
            if j != 0 {
                s.push(',');
            }
            s.push_str(&format!("{v:08x}"));
        }
    }
    s
}

/// 64-bit values made of consecutive dwords (low first) of root constants:
/// the candidates for title addresses a program reads at.
pub(crate) fn address_pairs(values: &[u32]) -> Vec<(usize, u64)> {
    values
        .windows(2)
        .enumerate()
        .map(|(i, w)| (i, u64::from(w[0]) | u64::from(w[1]) << 32))
        .filter(|&(_, a)| a >= 1 << 16 && a < 1 << 47 && a & 3 == 0)
        .collect()
}

#[cfg(windows)]
pub(crate) use run::*;

#[cfg(windows)]
mod run {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{Arc, Mutex, OnceLock};

    use std::collections::HashMap;

    use super::{IndexLine, OrderKey, SegPlace, When};
    use crate::metal::Stream;
    use crate::metal::texture::MetalTexture;

    struct Config {
        programs: Vec<String>,
        ranges: Vec<(u64, u64)>,
        frames: Vec<u64>,
        world: Vec<u64>,
        folder: Option<std::path::PathBuf>,
        max: u64,
        budget: u64,
        buffer_cap: u64,
    }

    fn mb(var: &str, default: u64) -> u64 {
        std::env::var(var).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default) << 20
    }

    fn config() -> &'static Config {
        static CONFIG: OnceLock<Config> = OnceLock::new();
        CONFIG.get_or_init(|| {
            let programs = super::programs_for(std::env::var("MACBOX_METAL_DUMP_PROGRAM").ok().as_deref());
            let c = Config {
                ranges: super::ranges_for(std::env::var("MACBOX_METAL_DUMP_ADDRESS").ok().as_deref()),
                frames: super::numbers_in(std::env::var("MACBOX_CAPTURE_FRAMES").ok().as_deref()),
                world: super::numbers_in(std::env::var("MACBOX_CAPTURE_WORLD").ok().as_deref()),
                folder: std::env::var("MACBOX_CAPTURE").ok().as_deref().and_then(super::folder_for),
                max: std::env::var("MACBOX_METAL_DUMP_MAX").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(8),
                budget: mb("MACBOX_METAL_DUMP_MB", 6144),
                buffer_cap: mb("MACBOX_METAL_DUMP_BUFFER_MB", 64),
                programs,
            };
            if !c.programs.is_empty() || !c.ranges.is_empty() {
                match &c.folder {
                    Some(folder) => {
                        if let Err(e) = std::fs::create_dir_all(folder) {
                            tracing::warn!(folder = %folder.display(), %e, "MACBOX_METAL_DUMP_PROGRAM: cannot make the folder");
                        }
                    }
                    None => tracing::warn!("MACBOX_METAL_DUMP_PROGRAM: no MACBOX_CAPTURE folder, nothing is dumped"),
                }
                if c.frames.is_empty() && c.world.is_empty() {
                    tracing::warn!("MACBOX_METAL_DUMP_PROGRAM: no MACBOX_CAPTURE_FRAMES or MACBOX_CAPTURE_WORLD, nothing is dumped");
                }
                tracing::info!(
                    programs = ?c.programs,
                    ranges = ?c.ranges.iter().map(|(a, n)| format!("{a:#x}+{n}")).collect::<Vec<_>>(),
                    frames = ?c.frames,
                    world = ?c.world,
                    folder = ?c.folder,
                    max = c.max,
                    budget_mb = c.budget >> 20,
                    "MACBOX_METAL_DUMP_PROGRAM: dumping these programs' bindings around their dispatches"
                );
            }
            c
        })
    }

    /// Whether the switch is on at all (one load after the first call).
    pub(crate) fn on() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            let c = config();
            (!c.programs.is_empty() || !c.ranges.is_empty()) && c.folder.is_some() && (!c.frames.is_empty() || !c.world.is_empty())
        })
    }

    /// The world's first frame (500 title draws), for `MACBOX_CAPTURE_WORLD`.
    static WORLD: OnceLock<u64> = OnceLock::new();

    fn listed(n: u64) -> bool {
        let c = config();
        c.frames.contains(&n) || WORLD.get().is_some_and(|&w| c.world.iter().any(|&k| w + k == n))
    }

    /// Per (frame, hash): dispatches dumped; per frame: the next sequence number.
    static SEEN: Mutex<Vec<(u64, String, u64)>> = Mutex::new(Vec::new());
    static SEQ: AtomicU64 = AtomicU64::new(0);
    static SEQ_FRAME: AtomicU64 = AtomicU64::new(0);
    static SPENT: AtomicU64 = AtomicU64::new(0);
    static OVER: AtomicBool = AtomicBool::new(false);

    /// A dispatch being dumped.
    #[derive(Default)]
    pub(crate) struct Dispatch {
        pub(crate) frame: u64,
        pub(crate) seq: u64,
        pub(crate) hash: String,
        pub(crate) groups: [u32; 3],
        pub(crate) threads: [u64; 3],
        pub(crate) indirect: bool,
        /// [`super::args_text`] of an indirect dispatch.
        pub(crate) args: String,
        pub(crate) consts: String,
        /// Named in `MACBOX_METAL_DUMP_PROGRAM` (else only an address match dumps it).
        pub(crate) by_program: bool,
        pub(crate) matched: &'static str,
        /// The segment it was recorded in ([`segment_id`]) and its word there.
        pub(crate) segment: u64,
        pub(crate) at: usize,
        /// When it was recorded, among everything here (ties in GPU order).
        pub(crate) tick: u64,
    }

    /// If dispatches of program `hash` may be dumped in the frame being
    /// recorded (named, or any while `MACBOX_METAL_DUMP_ADDRESS` is set):
    /// its dispatch, to fill and pass to [`accept`] with what it binds.
    pub(crate) fn begin(hash: &str) -> Option<Dispatch> {
        if !on() || OVER.load(Ordering::Relaxed) {
            return None;
        }
        let c = config();
        let by_program = c.programs.iter().any(|p| p == hash);
        if !by_program && c.ranges.is_empty() {
            return None;
        }
        let frame = crate::queue::presented() + 1;
        if !listed(frame) {
            return None;
        }
        Some(Dispatch { frame, hash: hash.to_owned(), by_program, ..Default::default() })
    }

    /// Whether dispatch `d` is dumped, binding `targets`: its program is
    /// named or a buffer it binds overlaps `MACBOX_METAL_DUMP_ADDRESS`, and
    /// fewer than `MACBOX_METAL_DUMP_MAX` of its program were this frame.
    /// Gives it its sequence number.
    pub(crate) fn accept(d: &mut Dispatch, targets: &[Target]) -> bool {
        let c = config();
        d.matched = if d.by_program {
            "program"
        } else if targets.iter().any(|t| matches!(t.res, Res::Buffer { va, len } if super::overlaps(&c.ranges, va, len))) {
            "address"
        } else {
            return false;
        };
        let frame = d.frame;
        {
            let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
            seen.retain(|(f, _, _)| *f + 4 > frame);
            match seen.iter_mut().find(|(f, h, _)| *f == frame && *h == d.hash) {
                Some((_, _, n)) if *n >= c.max => return false,
                Some((_, _, n)) => *n += 1,
                None => seen.push((frame, d.hash.clone(), 1)),
            }
        }
        if SEQ_FRAME.swap(frame, Ordering::Relaxed) != frame {
            SEQ.store(0, Ordering::Relaxed);
        }
        d.seq = SEQ.fetch_add(1, Ordering::Relaxed);
        d.tick = TICK.fetch_add(1, Ordering::Relaxed);
        true
    }

    static TICK: AtomicU64 = AtomicU64::new(1);
    static NEXT_SEGMENT: AtomicU64 = AtomicU64::new(1);

    /// A new id for a segment holding dumped dispatches.
    pub(crate) fn segment_id() -> u64 {
        NEXT_SEGMENT.fetch_add(1, Ordering::Relaxed)
    }

    /// Where segments holding dumped dispatches went, by id.
    static SEGMENTS: Mutex<Option<HashMap<u64, SegPlace>>> = Mutex::new(None);
    static EXECS: AtomicU64 = AtomicU64::new(0);

    /// An event in a frame's order file: its key and its line.
    struct Event {
        frame: u64,
        key: OrderKey,
        line: String,
    }

    static EVENTS: Mutex<Vec<Event>> = Mutex::new(Vec::new());

    fn event_frame() -> Option<u64> {
        if !on() {
            return None;
        }
        let frame = crate::queue::presented() + 1;
        listed(frame).then_some(frame)
    }

    fn note_event(frame: u64, after: u64, line: String) {
        let tick = TICK.fetch_add(1, Ordering::Relaxed);
        EVENTS.lock().unwrap_or_else(|e| e.into_inner()).push(Event { frame, key: (after, usize::MAX, usize::MAX, tick), line });
    }

    /// `ExecuteCommandLists` of `list` on `queue` (of type `kind`): its
    /// segments' ids (0: holds no dumped dispatch) and memory waits.
    pub(crate) fn executed(queue: usize, kind: u32, list: usize, segments: &[(u64, usize)], enqueued: u64) {
        if !on() || segments.iter().all(|&(id, _)| id == 0) {
            return;
        }
        let exec = EXECS.fetch_add(1, Ordering::Relaxed) + 1;
        {
            let mut map = SEGMENTS.lock().unwrap_or_else(|e| e.into_inner());
            let map = map.get_or_insert_with(HashMap::new);
            for &(id, waits) in segments.iter().filter(|(id, _)| *id != 0) {
                map.entry(id).or_insert(SegPlace { queue, kind, list, exec, submit: 0, pos: 0, waits });
            }
        }
        if let Some(frame) = event_frame() {
            note_event(
                frame,
                enqueued,
                format!(
                    "call-execute queue={}@{queue:#x} list={list:#x} exec={exec} segments={} (after submission {enqueued})",
                    super::queue_name(kind),
                    segments.len()
                ),
            );
        }
    }

    /// A submission (FIFO token `seq`) of segments, in order, to the one
    /// Metal queue: the ids of those holding dumped dispatches (0 others).
    pub(crate) fn submitted(seq: u64, ids: &[u64]) {
        if !on() || ids.iter().all(|&id| id == 0) {
            return;
        }
        let mut map = SEGMENTS.lock().unwrap_or_else(|e| e.into_inner());
        let map = map.get_or_insert_with(HashMap::new);
        for (pos, id) in ids.iter().enumerate().filter(|(_, id)| **id != 0) {
            let place = map.entry(*id).or_default();
            if place.submit == 0 {
                place.submit = seq;
                place.pos = pos;
            }
        }
    }

    /// A queue's `Signal` or `Wait` as the title calls it (`call-signal`,
    /// `call-wait`: on `queue`, after submission `enqueued`), or a Signal
    /// going to the Metal queue behind submission `enqueued` (`gpu-signal`;
    /// its fence advances once that has run).
    pub(crate) fn fence_event(what: &str, queue: Option<(usize, u32)>, fence: usize, value: u64, enqueued: u64, note: &str) {
        let Some(frame) = event_frame() else { return };
        let queue = queue.map_or("-".to_string(), |(q, k)| format!("{}@{q:#x}", super::queue_name(k)));
        note_event(frame, enqueued, format!("{what} queue={queue} fence={fence:#x} value={value} (after submission {enqueued}){note}"));
    }

    /// What a dispatch binds.
    pub(crate) enum Res {
        Buffer { va: u64, len: u64 },
        Texture(Arc<MetalTexture>),
        Missing(String),
    }

    pub(crate) struct Target {
        pub(crate) slot: String,
        pub(crate) kind: &'static str,
        pub(crate) res: Res,
    }

    /// A copy waiting for the GPU.
    struct Copy {
        line: IndexLine,
        buffer: Option<(crate::metal::Handle, usize, usize)>,
        /// The dispatch's segment, word and tick.
        at: (u64, usize, u64),
    }

    /// Copies by frame; `token` is set at a present after the frame (0: not yet).
    struct Pending {
        frame: u64,
        token: u64,
        copies: Vec<Copy>,
    }

    // SAFETY: the pointers are into shared Metal buffers owned here.
    unsafe impl Send for Copy {}

    static PENDING: Mutex<Vec<Pending>> = Mutex::new(Vec::new());

    fn take_budget(bytes: u64) -> bool {
        let c = config();
        let before = SPENT.fetch_add(bytes, Ordering::Relaxed);
        if before + bytes > c.budget {
            if !OVER.swap(true, Ordering::Relaxed) {
                tracing::warn!(budget_mb = c.budget >> 20, "MACBOX_METAL_DUMP_PROGRAM: byte budget spent (MACBOX_METAL_DUMP_MB), nothing more is dumped");
            }
            return false;
        }
        true
    }

    fn base_line(d: &Dispatch, t: &Target, when: When) -> IndexLine {
        IndexLine {
            frame: d.frame,
            seq: d.seq,
            hash: d.hash.clone(),
            slot: t.slot.clone(),
            when: when.name(),
            kind: t.kind,
            groups: d.groups,
            threads: d.threads,
            indirect: d.indirect,
            args: d.args.clone(),
            consts: d.consts.clone(),
            matched: d.matched,
            ..Default::default()
        }
    }

    /// Records the copies of `targets` into `stream` (between barriers),
    /// returning the textures the segment must keep.
    pub(crate) fn record(stream: &mut Stream, d: &Dispatch, targets: &[Target], when: When) -> Vec<Arc<MetalTexture>> {
        let Some(m) = crate::metal::metal() else { return Vec::new() };
        let cap = config().buffer_cap;
        let mut keep = Vec::new();
        let mut copies = Vec::new();
        let at = (d.segment, d.at, d.tick);
        stream.barrier();
        for t in targets {
            let mut line = base_line(d, t, when);
            match &t.res {
                Res::Missing(why) => {
                    line.kind = "missing";
                    line.note = why.clone();
                    copies.push(Copy { line, buffer: None, at });
                }
                Res::Buffer { va, len } => {
                    line.address = *va;
                    let Some(place) = crate::metal::memory::translate(*va, (*len).max(1)) else {
                        line.kind = "missing";
                        line.note = format!("{} not in a wrap (len {len})", t.kind);
                        copies.push(Copy { line, buffer: None, at });
                        continue;
                    };
                    let bytes = (*len).min(place.left as u64).min(cap);
                    if bytes == 0 || !take_budget(bytes) {
                        line.kind = "missing";
                        line.note = "empty or over budget".into();
                        copies.push(Copy { line, buffer: None, at });
                        continue;
                    }
                    let Some(buf) = m.new_buffer_unzeroed((bytes as usize).next_multiple_of(1 << 16)) else {
                        line.kind = "missing";
                        line.note = "no staging buffer".into();
                        copies.push(Copy { line, buffer: None, at });
                        continue;
                    };
                    stream.copy((place.handle, place.offset), (buf.handle, 0), bytes);
                    stream.fix_place(0, 1, *va, bytes);
                    line.len = bytes;
                    if bytes < *len {
                        line.note = format!("cut from {len}");
                    }
                    line.file = super::file_name(d.frame, d.seq, &d.hash, &t.slot, when);
                    copies.push(Copy { line, buffer: Some((buf.handle, buf.cpu, bytes as usize)), at });
                }
                Res::Texture(tex) => {
                    let layers = if tex.kind == 7 { 1 } else { tex.depth_or_layers.max(1) };
                    let mips = tex.mips.max(1);
                    line.format = format!("{}/{}", tex.format, tex.console_format);
                    line.size = [tex.width, tex.height, if tex.kind == 7 { tex.depth_or_layers.max(1) } else { 1 }];
                    line.layers = layers;
                    line.mips = mips;
                    let why = if tex.samples > 1 {
                        Some("multisampled")
                    } else if crate::metal::format::has_depth(tex.format) || crate::metal::format::has_stencil(tex.format) {
                        Some("depth or stencil")
                    } else if super::texel(tex.format).is_none() {
                        Some("unknown texel size")
                    } else {
                        None
                    };
                    if let Some(why) = why {
                        line.kind = "missing";
                        line.note = why.into();
                        copies.push(Copy { line, buffer: None, at });
                        continue;
                    }
                    // Levels in order, each slice by slice (a 3D level whole).
                    let mut parts = Vec::new();
                    let mut total = 0u64;
                    for level in 0..mips {
                        let w = (tex.width >> level).max(1);
                        let h = (tex.height >> level).max(1);
                        let depth = if tex.kind == 7 { (tex.depth_or_layers >> level).max(1) } else { 1 };
                        let Some((row, image)) = super::level_pitch(tex.format, w, h) else { break };
                        if level == 0 {
                            line.row_pitch = row;
                        }
                        for slice in 0..layers {
                            parts.push((level, slice, [w, h, depth], total, row, image));
                            total += image * u64::from(depth);
                        }
                    }
                    if total == 0 || !take_budget(total) {
                        line.kind = "missing";
                        line.note = "empty or over budget".into();
                        copies.push(Copy { line, buffer: None, at });
                        continue;
                    }
                    let Some(buf) = m.new_buffer_unzeroed((total as usize).next_multiple_of(1 << 16)) else {
                        line.kind = "missing";
                        line.note = "no staging buffer".into();
                        copies.push(Copy { line, buffer: None, at });
                        continue;
                    };
                    for (level, slice, size, at, row, image) in parts {
                        stream.download(tex.handle, level, slice, [0; 3], size, buf.handle, at, row, image);
                    }
                    line.len = total;
                    line.file = super::file_name(d.frame, d.seq, &d.hash, &t.slot, when);
                    keep.push(tex.clone());
                    copies.push(Copy { line, buffer: Some((buf.handle, buf.cpu, total as usize)), at });
                }
            }
        }
        stream.barrier();
        let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        match pending.iter_mut().find(|p| p.frame == d.frame && p.token == 0) {
            Some(p) => p.copies.extend(copies),
            None => pending.push(Pending { frame: d.frame, token: 0, copies }),
        }
        keep
    }

    /// Frame `frame` was presented: notes the world's first frame, gives
    /// the frames before it their submission token, and writes those the
    /// GPU has finished (on a thread of their own).
    pub(crate) fn presented(frame: u64) {
        if !on() {
            return;
        }
        static LAST: AtomicU64 = AtomicU64::new(0);
        let drawn = crate::list::title_draws();
        let draws = drawn - LAST.swap(drawn, Ordering::Relaxed).min(drawn);
        if draws >= 500 && WORLD.get().is_none() && !config().world.is_empty() {
            let _ = WORLD.set(frame);
            tracing::info!(frame, draws, "MACBOX_METAL_DUMP_PROGRAM: the world's first frame (MACBOX_CAPTURE_WORLD counts from it)");
        }
        let mut done = Vec::new();
        {
            let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
            for p in pending.iter_mut() {
                // A frame later than its own, so lists recorded in it and
                // run at the next present are covered too.
                if p.token == 0 && p.frame < frame {
                    p.token = crate::metal::queue::pending_token().max(1);
                }
            }
            let mut i = 0;
            while i < pending.len() {
                if pending[i].token != 0 && crate::metal::queue::token_finished(pending[i].token) {
                    done.push(pending.remove(i));
                } else {
                    i += 1;
                }
            }
        }
        if done.is_empty() {
            return;
        }
        let Some(folder) = config().folder.clone() else { return };
        // Where each dumped dispatch ran, and the frames' events.
        let places: HashMap<u64, SegPlace> = {
            let mut map = SEGMENTS.lock().unwrap_or_else(|e| e.into_inner());
            let map = map.get_or_insert_with(HashMap::new);
            let mut out = HashMap::new();
            for p in &done {
                for c in &p.copies {
                    if let Some(place) = map.remove(&c.at.0) {
                        out.insert(c.at.0, place);
                    } else if let Some(&place) = out.get(&c.at.0) {
                        out.insert(c.at.0, place);
                    }
                }
            }
            out
        };
        let frames: Vec<u64> = done.iter().map(|p| p.frame).collect();
        let events: Vec<Event> = {
            let mut events = EVENTS.lock().unwrap_or_else(|e| e.into_inner());
            let (mine, rest): (Vec<Event>, Vec<Event>) = std::mem::take(&mut *events).into_iter().partition(|e| frames.contains(&e.frame));
            // Events of frames long gone (no dump of theirs) are dropped.
            *events = rest.into_iter().filter(|e| e.frame + 8 > frame).collect();
            mine
        };
        std::thread::spawn(move || {
            use std::io::Write as _;
            let index = folder.join("dump-index.txt");
            let mut lines = String::new();
            for p in done {
                let n = p.copies.len();
                // The frame's dispatches in GPU order.
                let mut dispatches: Vec<(u64, usize, u64)> = Vec::new();
                for c in &p.copies {
                    if !dispatches.contains(&c.at) {
                        dispatches.push(c.at);
                    }
                }
                let keys: Vec<Option<OrderKey>> =
                    dispatches.iter().map(|&(seg, at, tick)| super::order_key(places.get(&seg), at, tick)).collect();
                let ranks = super::ranks(&keys);
                let rank_of = |at: &(u64, usize, u64)| dispatches.iter().position(|d| d == at).map(|i| ranks[i]);
                let mut order: Vec<(Option<OrderKey>, usize, String)> = Vec::new();
                for (i, &(seg, at, _)) in dispatches.iter().enumerate() {
                    let c = p.copies.iter().find(|c| c.at == dispatches[i]).expect("a copy of the dispatch");
                    order.push((
                        keys[i],
                        0,
                        format!(
                            "gpu-dispatch seq={} hash={} indirect={} args={} groups=[{},{},{}] matched={} {}",
                            c.line.seq,
                            c.line.hash,
                            u8::from(c.line.indirect),
                            if c.line.args.is_empty() { "-" } else { &c.line.args },
                            c.line.groups[0],
                            c.line.groups[1],
                            c.line.groups[2],
                            c.line.matched,
                            super::place_text(seg, places.get(&seg), at, Some(ranks[i]))
                        ),
                    ));
                }
                for e in events.iter().filter(|e| e.frame == p.frame) {
                    order.push((Some(e.key), 1, e.line.clone()));
                }
                order.sort_by_key(|(k, kind, _)| (k.is_none(), *k, *kind));
                let mut text = format!("# frame {}: dumped dispatches (gpu-*) in the order the one Metal queue runs them, with the queues' calls (call-*) where they were made\n", p.frame);
                for (_, _, line) in &order {
                    text.push_str(line);
                    text.push('\n');
                }
                let order_file = folder.join(format!("dump-order-f{}.txt", p.frame));
                if let Err(e) = std::fs::write(&order_file, text) {
                    tracing::warn!(file = %order_file.display(), %e, "MACBOX_METAL_DUMP_PROGRAM: write failed");
                }
                for mut c in p.copies {
                    if let Some((handle, cpu, len)) = c.buffer {
                        // SAFETY: a shared buffer of ours, at least `len` bytes, the GPU done with it.
                        let bytes = unsafe { std::slice::from_raw_parts(cpu as *const u8, len) };
                        if let Err(e) = std::fs::write(folder.join(&c.line.file), bytes) {
                            tracing::warn!(file = %c.line.file, %e, "MACBOX_METAL_DUMP_PROGRAM: write failed");
                        }
                        if let Some(m) = crate::metal::metal() {
                            m.release(handle);
                        }
                    }
                    c.line.place = super::place_text(c.at.0, places.get(&c.at.0), c.at.1, rank_of(&c.at));
                    lines.push_str(&c.line.to_string());
                    lines.push('\n');
                }
                tracing::info!(frame = p.frame, files = n, folder = %folder.display(), "MACBOX_METAL_DUMP_PROGRAM: frame written");
            }
            match std::fs::OpenOptions::new().create(true).append(true).open(&index) {
                Ok(mut f) => {
                    let _ = f.write_all(lines.as_bytes());
                }
                Err(e) => tracing::warn!(index = %index.display(), %e, "MACBOX_METAL_DUMP_PROGRAM: cannot write the index"),
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switches_parse_hashes_frames_and_wine_folders() {
        assert_eq!(programs_for(Some("ABCDEF01, 2345abcd;;0x6789cdef")), [
            "abcdef01",
            "2345abcd",
            "6789cdef"
        ]);
        assert!(programs_for(None).is_empty());
        assert_eq!(numbers_in(Some("1200, 1201,x")), [1200, 1201]);
        assert_eq!(folder_for("Z:\\Users\\me\\dump"), Some(PathBuf::from("Z:\\Users\\me\\dump")));
        assert_eq!(folder_for("Z:/Users/me/dump"), Some(PathBuf::from("Z:/Users/me/dump")));
        assert_eq!(folder_for("/Users/me/dump"), Some(PathBuf::from("Z:\\Users\\me\\dump")));
        assert_eq!(folder_for("  "), None);
    }

    #[test]
    fn texture_levels_are_packed_by_texel_or_block() {
        // RGBA16_FLOAT, 1920x1080.
        assert_eq!(level_pitch(115, 1920, 1080), Some((15360, 15360 * 1080)));
        // R32_UINT, 3x1.
        assert_eq!(level_pitch(53, 3, 1), Some((12, 12)));
        // BC1, 10x6: 3x2 blocks of 8 bytes.
        assert_eq!(level_pitch(130, 10, 6), Some((24, 48)));
        // BC7: 16-byte blocks.
        assert_eq!(texel(152), Some((16, 4)));
        // Depth is not downloaded.
        assert_eq!(texel(252), None);
    }

    #[test]
    fn index_lines_name_everything_on_one_line() {
        let line = IndexLine {
            frame: 1200,
            seq: 3,
            hash: "abcdef01".into(),
            slot: "t2+4-Uav-u0".into(),
            when: "after",
            kind: "tex",
            file: file_name(1200, 3, "abcdef01", "t2+4-Uav-u0", When::After),
            format: "55/0".into(),
            size: [1920, 1080, 1],
            layers: 1,
            mips: 1,
            row_pitch: 7680,
            address: 0,
            len: 7680 * 1080,
            groups: [120, 68, 1],
            threads: [16, 16, 1],
            indirect: false,
            args: String::new(),
            consts: consts_text(&[(0, vec![1, 0xdead_beef])]),
            place: String::new(),
            matched: "",
            note: String::new(),
        };
        assert_eq!(
            line.to_string(),
            "f=1200 seq=3 hash=abcdef01 slot=t2+4-Uav-u0 when=after kind=tex \
             file=dump-f1200-003-abcdef01-t2+4_Uav_u0-after.bin format=55/0 w=1920 h=1080 depth=1 \
             layers=1 mips=1 row_pitch=7680 address=0x0 len=8294400 groups=[120,68,1] threads=[16,16,1] \
             indirect=0 args=- consts=[r0:00000001,deadbeef]"
        );
        let placed = IndexLine {
            matched: "address",
            place: place_text(4, Some(&SegPlace { queue: 0x40, kind: 2, list: 0x80, exec: 9, submit: 31, pos: 1, waits: 0 }), 12, Some(5)),
            ..line.clone()
        };
        assert!(placed.to_string().ends_with(
            " matched=address queue=compute@0x40 list=0x80 segment=4 exec=9 submit=31 pos=1 at=12 waits=0 order=5"
        ));
        let missing = IndexLine { kind: "missing", note: "depth or stencil".into(), ..line };
        assert!(missing.to_string().ends_with(" note=depth_or_stencil"));
        assert!(missing.to_string().contains(" kind=missing "));
    }

    #[test]
    fn address_pairs_skip_small_and_odd_values() {
        let v = [0x1000_0000, 0x0000_0001, 7, 0];
        let pairs = address_pairs(&v);
        assert_eq!(pairs, [(0, 0x1_1000_0000)]);
    }

    #[test]
    fn address_ranges_parse_and_overlap() {
        let r = ranges_for(Some("0x1000+256, 2000+0x10;3000"));
        assert_eq!(r, [(0x1000, 256), (0x2000, 16), (0x3000, 1)]);
        assert!(ranges_for(Some("zz+1")).is_empty());
        assert!(overlaps(&r, 0x10f0, 0x20));
        assert!(!overlaps(&r, 0x1100, 0x100));
        assert!(overlaps(&r, 0x2fff, 2));
        assert!(!overlaps(&r, 0x0, 0x1000));
    }

    #[test]
    fn dispatches_rank_by_submission_then_place_then_word() {
        let p = |submit, pos| SegPlace { submit, pos, ..Default::default() };
        let keys = [
            order_key(Some(&p(12, 0)), 40, 1),
            order_key(Some(&p(10, 2)), 5, 2),
            order_key(None, 0, 3),
            order_key(Some(&p(10, 2)), 3, 4),
            order_key(Some(&p(0, 0)), 0, 5),
        ];
        assert_eq!(keys[4], None);
        assert_eq!(ranks(&keys), [2, 1, 3, 0, 4]);
        assert_eq!(queue_name(3), "copy");
        assert_eq!(args_text(0x1000, 0x40, 32, 25, None), "0x1040(base=0x1000+0x40,stride=32,max=25,count=-)");
        assert_eq!(place_text(7, None, 3, None), "queue=- list=- segment=7 exec=- submit=- pos=- at=3 waits=- order=-");
    }
}
