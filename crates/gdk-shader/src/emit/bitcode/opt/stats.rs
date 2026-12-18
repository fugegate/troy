//! Mac, tests only: what a module costs as it is written, counted for the
//! scan of a folder of containers (`emit::scan_tests`), with or without
//! the clean-up passes: its shape, its calls by name, the reads of the
//! host's tables among them, and how many values are alive at once.
//!
//! The last is a stand-in for the registers the host's compiler needs
//! (an Apple GPU runs fewer threads at once the more registers a kernel's
//! threads hold): the values written in layout order, each alive from where
//! it is made to its last read, and to the end of every loop that reads it
//! and does not make it. The most alive at one place, and the mean over
//! the instructions.

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;

use super::super::{Module, Op, Term, V, for_each_operand, successors};

#[derive(Debug, Clone, Default)]
pub(crate) struct Stats {
    pub blocks: usize,
    pub instructions: usize,
    pub branches: usize,
    pub phis: usize,
    /// Written calls by function name (`dx.op.` left out).
    pub calls: BTreeMap<String, usize>,
    /// Reads of the host's own tables (the page table, view addresses,
    /// strides, marks).
    pub table_reads: usize,
    /// Back edges in layout order.
    pub loops: usize,
    /// Values alive at once: the most, and the mean over instructions.
    pub alive_max: usize,
    pub alive_mean: f32,
    pub bitcode_bytes: usize,
    /// Written barriers by mode.
    pub barrier_modes: BTreeMap<u64, usize>,
    /// What the values alive at the first place where [`Self::alive_max`]
    /// are alive are: their instruction's kind and type, and `+loop` for
    /// one kept alive to a loop's end it is read in but not made in.
    pub peak: BTreeMap<String, usize>,
}

impl Stats {
    pub(crate) fn calls_of(&self, name: &str) -> usize {
        self.calls.get(name).copied().unwrap_or(0)
    }

    /// Calls whose name starts with `prefix`.
    pub(crate) fn calls_like(&self, prefix: &str) -> usize {
        self.calls.iter().filter(|c| c.0.starts_with(prefix)).map(|c| c.1).sum()
    }
}

thread_local! {
    static ARMED: Cell<bool> = const { Cell::new(false) };
    static DONE: RefCell<Vec<(usize, u64, Stats)>> = const { RefCell::new(Vec::new()) };
}

pub(crate) fn arm(on: bool) {
    ARMED.set(on);
    DONE.with(|d| d.borrow_mut().clear());
}

pub(crate) fn armed() -> bool {
    ARMED.get()
}

/// Counts `m`, written as `bitcode`.
pub(crate) fn note(m: &Module, bitcode: &[u8]) {
    let mut s = of(m);
    s.bitcode_bytes = bitcode.len();
    DONE.with(|d| d.borrow_mut().push((bitcode.len(), super::check::fnv(bitcode), s)));
}

/// The counts of the module the container `dxil` holds, if this thread
/// wrote it since [`arm`] or the last call (which forgets the others).
pub(crate) fn take(dxil: &[u8]) -> Option<Stats> {
    let done = DONE.with(|d| std::mem::take(&mut *d.borrow_mut()));
    let at = dxil.windows(4).position(|w| w == b"BC\xC0\xDE")?;
    done.into_iter()
        .rev()
        .find(|r| dxil.get(at..at + r.0).is_some_and(|b| super::check::fnv(b) == r.1))
        .map(|r| r.2)
}

pub(crate) fn of(m: &Module) -> Stats {
    let mut s = Stats::default();
    if m.blocks.is_empty() {
        return s;
    }
    let live = m.live();
    // Reached blocks in reverse postorder, branches on constants taken.
    let n = m.blocks.len();
    let terms: Vec<Option<Term>> = (0..n).map(|b| m.term(b)).collect();
    let mut seen = vec![false; n];
    let mut post = Vec::new();
    let mut stack = vec![(0usize, 0usize)];
    seen[0] = true;
    while let Some(top) = stack.last_mut() {
        let (b, k) = *top;
        top.1 += 1;
        match successors(terms[b]).get(k) {
            Some(&t) if !seen[t] => {
                seen[t] = true;
                stack.push((t, 0));
            }
            Some(_) => {}
            None => {
                post.push(b);
                stack.pop();
            }
        }
    }
    post.reverse();
    let layout = post;
    s.blocks = layout.len();
    // Each written instruction's place, and each block's first and last.
    let mut place = vec![usize::MAX; m.insts.len()];
    let mut span = vec![(0usize, 0usize); n];
    let mut at = 0usize;
    for &b in &layout {
        let blk = &m.blocks[b];
        let first = at;
        for &i in blk.phis.iter().chain(&blk.body).filter(|i| live[**i as usize]) {
            place[i as usize] = at;
            at += 1;
        }
        // The terminator's place.
        span[b] = (first, at);
        at += 1;
        s.branches += usize::from(matches!(terms[b], Some(Term::CondBr(..))));
        s.phis += blk.phis.iter().filter(|i| live[**i as usize]).count();
    }
    let total = at;
    s.instructions = total - layout.len();
    // Where each value is read last.
    let mut last = place.clone();
    let read = |v: V, at: usize, last: &mut [usize]| {
        if let V::Inst(i) = v
            && place[i as usize] != usize::MAX
            && last[i as usize] < at
        {
            last[i as usize] = at;
        }
    };
    for &b in &layout {
        let blk = &m.blocks[b];
        for &i in blk.phis.iter().chain(&blk.body).filter(|i| live[**i as usize]) {
            let inst = &m.insts[i as usize];
            match &inst.op {
                // A join reads each value at the end of the block it comes from.
                Op::Phi(inc) => {
                    for &(v, from) in inc {
                        if seen[from] {
                            read(v, span[from].1, &mut last);
                        }
                    }
                }
                Op::Call(f, args) => {
                    let name = &m.funcs[*f as usize].name;
                    let name = name.strip_prefix("dx.op.").unwrap_or(name);
                    *s.calls.entry(name.to_owned()).or_default() += 1;
                    if name == "barrier" {
                        // By mode: 1 group sync, 2 and 4 UAV fences, 8 the
                        // shared-memory fence.
                        let mode = args.get(1).and_then(|&a| m.int_k(a)).map_or(u64::MAX, |k| k.1);
                        *s.barrier_modes.entry(mode).or_default() += 1;
                    }
                    if name.starts_with("rawBufferLoad") && args.get(1).is_some_and(|&h| m.host_table(h)) {
                        s.table_reads += 1;
                    }
                    for_each_operand(&inst.op, |v| read(v, place[i as usize], &mut last));
                }
                op => for_each_operand(op, |v| read(v, place[i as usize], &mut last)),
            }
        }
        if let Some(Term::CondBr(c, ..)) = terms[b] {
            read(c, span[b].1, &mut last);
        }
    }
    let read_last = last.clone();
    // Loops: a branch back in layout order. A value made before a loop and
    // read in it is alive to the loop's end.
    let mut pos = vec![usize::MAX; n];
    for (k, &b) in layout.iter().enumerate() {
        pos[b] = k;
    }
    let mut loops: Vec<(usize, usize)> = Vec::new();
    for &b in &layout {
        for &t in successors(terms[b]).iter() {
            if pos[t] <= pos[b] {
                loops.push((span[t].0, span[b].1));
            }
        }
    }
    s.loops = loops.len();
    loops.sort_unstable();
    let mut changed = !loops.is_empty();
    let mut rounds = 0;
    while changed && rounds < 8 {
        changed = false;
        rounds += 1;
        for i in 0..place.len() {
            let (from, to) = (place[i], last[i]);
            if from == usize::MAX {
                continue;
            }
            for &(head, end) in &loops {
                if from < head && to >= head && to < end {
                    last[i] = end;
                    changed = true;
                }
            }
        }
    }
    // The values alive at each place.
    let mut delta = vec![0i64; total + 2];
    for i in 0..place.len() {
        if place[i] != usize::MAX && last[i] > place[i] {
            delta[place[i] + 1] += 1;
            delta[last[i] + 1] -= 1;
        }
    }
    let (mut alive, mut most, mut sum) = (0i64, 0i64, 0i64);
    for d in &delta[..total + 1] {
        alive += d;
        most = most.max(alive);
        sum += alive;
    }
    s.alive_max = most as usize;
    s.alive_mean = sum as f32 / total.max(1) as f32;
    // The first place where the most are alive, and what they are.
    let mut alive = 0i64;
    let peak = delta[..total + 1].iter().position(|d| {
        alive += d;
        alive == most
    });
    if let Some(p) = peak {
        for i in 0..place.len() {
            if place[i] == usize::MAX || !(place[i] < p && p <= last[i]) {
                continue;
            }
            let inst = &m.insts[i];
            let kind = match &inst.op {
                Op::Phi(_) => "phi".to_owned(),
                Op::Call(f, _) => {
                    let n = &m.funcs[*f as usize].name;
                    n.strip_prefix("dx.op.").unwrap_or(n).to_owned()
                }
                Op::Bin(b, ..) => format!("{b:?}"),
                Op::Cast(..) => "cast".to_owned(),
                Op::Cmp(..) => "cmp".to_owned(),
                Op::Select(..) => "select".to_owned(),
                Op::Extract(v, _) => match v {
                    V::Inst(j) => match &m.insts[*j as usize].op {
                        Op::Call(f, _) => {
                            let n = &m.funcs[*f as usize].name;
                            format!("extract {}", n.strip_prefix("dx.op.").unwrap_or(n))
                        }
                        _ => "extract".to_owned(),
                    },
                    _ => "extract".to_owned(),
                },
                Op::Gep(..) => "gep".to_owned(),
                Op::Load(..) => "load".to_owned(),
                _ => "other".to_owned(),
            };
            let ty = match &m.types[inst.ty.0 as usize] {
                super::super::TypeDef::Int(w) => format!("i{w}"),
                super::super::TypeDef::Float => "f32".to_owned(),
                super::super::TypeDef::Struct(..) => "struct".to_owned(),
                super::super::TypeDef::Ptr(..) => "ptr".to_owned(),
                _ => "?".to_owned(),
            };
            let held = if last[i] > read_last[i] { " +loop" } else { "" };
            *s.peak.entry(format!("{kind} {ty}{held}")).or_default() += 1;
        }
    }
    s
}
