//! Mac ([`SYNCS`](super::SYNCS)): a group barrier that orders nothing is
//! left out.
//!
//! The halves' hand-overs (`lower::exchange`) store a value in
//! group-shared slots, meet at a barrier and load; in a loop, and at every
//! lockstep branch, a second barrier follows the loads, so that no thread
//! stores the next round's value while another still loads this round's.
//! Where the next store to those slots lies behind another barrier anyway
//! (another hand-over's, in slots of its own), the second barrier orders
//! nothing: a thread that runs on from the loads writes none of what the
//! others still read before it waits again.
//!
//! The rule, for a barrier `b` that syncs the group and fences only shared
//! memory (mode `1 | 8`: no UAV fence is taken out): let *before* be what
//! runs between the barriers that can come last before `b` and `b`, and
//! *after* what runs between `b` and the barriers that can come next, a
//! barrier being any call of `dx.op.barrier` that syncs the group. `b` is
//! left out when no access *before* and access *after* are of the same
//! memory with one of them a write. Memory is each group-shared global by
//! itself, and all the memory a `dx.op` call reads or writes (buffers,
//! textures, outputs) as one place; the host's own tables, which no shader
//! writes, are no place.
//!
//! Why that is exact: every thread of a group runs the same barriers in the
//! same order (what a group barrier asks of a program, and what the
//! lowering places them by). A barrier orders what any thread does before
//! its `n`th run of it before what any thread does after. Without `b`, what
//! lay before the barrier before it and after the barrier after it is
//! ordered by those as it was; only an access between the last barrier and
//! `b` and one between `b` and the next lose their order, and by the rule
//! no two of those are of the same memory with a write among them. So
//! every read sees the writes it saw, in every schedule the host may pick.
//! Barriers go one at a time, each judged in the module as the earlier
//! ones left it.

use std::collections::BTreeSet;

use super::super::{Module, Op, V, successors};
use super::Effect;

/// Group sync with the shared-memory fence, and no UAV fence.
const SHARED_SYNC: i64 = 1 | 8;

/// All that `dx.op` calls read and write, as one place.
const DEVICE: u32 = u32::MAX;
/// A pointer that names no global.
const UNKNOWN: u32 = u32::MAX - 1;

/// What a window reads and writes: places ([`DEVICE`], [`UNKNOWN`], or a
/// global's index).
#[derive(Default)]
struct Window {
    reads: BTreeSet<u32>,
    writes: BTreeSet<u32>,
}

impl Window {
    /// Whether an access here and one in `other` are of one place, one of
    /// them a write.
    fn meets(&self, other: &Window) -> bool {
        let same = |a: &BTreeSet<u32>, b: &BTreeSet<u32>| {
            a.iter().any(|&x| b.contains(&x) || (x == UNKNOWN && b.iter().any(|&y| y != DEVICE)))
                || b.contains(&UNKNOWN) && a.iter().any(|&x| x != DEVICE)
        };
        same(&self.writes, &other.writes) || same(&self.writes, &other.reads) || same(&self.reads, &other.writes)
    }
}

impl Module {
    /// The mode of instruction `i` if it is a barrier that syncs the group.
    fn group_sync(&self, i: u32) -> Option<i64> {
        let Op::Call(f, args) = &self.insts[i as usize].op else { return None };
        if self.funcs[*f as usize].name != "dx.op.barrier" {
            return None;
        }
        // A mode that is no constant: taken to sync, and never left out.
        let mode = args.get(1).and_then(|&a| self.int_value(a)).unwrap_or(-1);
        (mode & 1 != 0).then_some(mode)
    }

    /// The group-shared global `p` points into.
    fn shared_place(&self, mut p: V) -> Option<u32> {
        loop {
            match p {
                V::Global(g) => {
                    // A constant table is no shared memory, nor is a
                    // thread's own variable.
                    let own = self.globals[g as usize].private.is_some();
                    return (self.globals[g as usize].init.is_none() && !own).then_some(g);
                }
                V::Inst(i) => match &self.insts[i as usize].op {
                    Op::Gep(_, base, _) | Op::Cast(_, base) => p = *base,
                    _ => return Some(UNKNOWN),
                },
                _ => return Some(UNKNOWN),
            }
        }
    }

    /// Adds what instruction `i` reads and writes to `w`.
    fn accesses(&self, effects: &[Effect], i: u32, w: &mut Window) {
        match &self.insts[i as usize].op {
            Op::Load(p) => {
                if let Some(g) = self.shared_place(*p) {
                    w.reads.insert(g);
                }
            }
            Op::Store(p, _) | Op::AtomicRmw(_, p, _) | Op::CmpXchg(p, ..) => {
                if let Some(g) = self.shared_place(*p) {
                    w.writes.insert(g);
                }
            }
            Op::Call(f, args) => match effects[*f as usize] {
                Effect::Pure | Effect::Lanes => {}
                Effect::Reads => {
                    if !args.get(1).is_some_and(|&h| self.host_table(h)) {
                        w.reads.insert(DEVICE);
                    }
                }
                Effect::Writes => {
                    w.writes.insert(DEVICE);
                }
            },
            _ => {}
        }
    }

    /// [`SYNCS`](super::SYNCS) (the module notes). Returns whether a
    /// barrier was left out.
    pub(super) fn syncs(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let effects = self.effects();
        let reached = self.reached();
        let n = self.blocks.len();
        let mut preds = vec![Vec::new(); n];
        for b in (0..n).filter(|&b| reached[b]) {
            for &t in successors(self.blocks[b].term).iter() {
                preds[t].push(b);
            }
        }
        let candidates: Vec<(usize, u32)> = (0..n)
            .filter(|&b| reached[b])
            .flat_map(|b| self.blocks[b].body.iter().map(move |&i| (b, i)))
            .filter(|&(_, i)| self.group_sync(i) == Some(SHARED_SYNC))
            .collect();
        let mut changed = false;
        for (b, i) in candidates {
            let at = self.blocks[b].body.iter().position(|&x| x == i).expect("in its block");
            // After: from the barrier to the next ones.
            let mut after = Window::default();
            let mut seen = vec![false; n];
            let mut work = vec![(b, at + 1)];
            while let Some((blk, from)) = work.pop() {
                let body = &self.blocks[blk].body;
                let mut stopped = false;
                for &x in &body[from..] {
                    if self.group_sync(x).is_some() {
                        stopped = true;
                        break;
                    }
                    self.accesses(&effects, x, &mut after);
                }
                if !stopped {
                    for &t in successors(self.blocks[blk].term).iter() {
                        if !seen[t] {
                            seen[t] = true;
                            work.push((t, 0));
                        }
                    }
                }
            }
            // Before: from the last ones to the barrier.
            let mut before = Window::default();
            let mut seen = vec![false; n];
            let mut work = vec![(b, at)];
            while let Some((blk, to)) = work.pop() {
                let body = &self.blocks[blk].body;
                let mut stopped = false;
                for &x in body[..to].iter().rev() {
                    if self.group_sync(x).is_some() {
                        stopped = true;
                        break;
                    }
                    self.accesses(&effects, x, &mut before);
                }
                if !stopped {
                    for &p in &preds[blk] {
                        if !seen[p] {
                            seen[p] = true;
                            work.push((p, self.blocks[p].body.len()));
                        }
                    }
                }
            }
            if !before.meets(&after) {
                self.blocks[b].body.remove(at);
                changed = true;
            }
        }
        changed
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet};

    use super::super::super::{Attr, Bin, Module, Op, Term, V, pred};
    use super::super::SYNCS;

    /// One step of a made-up program a group's threads run.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    enum Step {
        /// The thread stores its own slot of a shared global.
        Store(u32),
        /// It loads every thread's slot of one.
        Load(u32),
        /// A group barrier that fences shared memory.
        Sync,
        /// One that fences UAVs too.
        Fence,
        /// A buffer store, a buffer load.
        Write,
        Read,
    }
    use Step::*;

    /// `before` once, then `body` round a loop, as a module: the globals
    /// (two slots each) and the module.
    fn module(before: &[Step], body: &[Step]) -> (Module, Vec<V>) {
        let mut m = Module::default();
        let (i32t, void) = (m.int(32), m.void());
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let barrier = m.function("dx.op.barrier", fty, Some(Attr::NoDuplicate), false);
        let read = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let write = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let most = before.iter().chain(body).filter_map(|s| match s {
            Store(g) | Load(g) => Some(*g + 1),
            _ => None,
        });
        let arr = m.array(2, i32t);
        let globals: Vec<V> = (0..most.max().unwrap_or(0)).map(|g| m.global(&format!("slots{g}"), arr, 3)).collect();
        let (entry, round, end) = (m.new_block(), m.new_block(), m.new_block());
        let put = |m: &mut Module, b: usize, steps: &[Step]| {
            for s in steps {
                let (zero, k80) = (m.i32(0), m.i32(80));
                match *s {
                    Store(g) => {
                        let at = m.element(b, globals[g as usize], zero);
                        m.store(b, at, k80);
                    }
                    Load(g) => {
                        let at = m.element(b, globals[g as usize], zero);
                        m.load(b, at);
                    }
                    Sync | Fence => {
                        let mode = m.i32(if *s == Sync { 1 | 8 } else { 1 | 2 | 8 });
                        m.call(b, barrier, vec![k80, mode]);
                    }
                    Write => {
                        m.call(b, write, vec![zero, zero]);
                    }
                    Read => {
                        m.call(b, read, vec![zero, zero]);
                    }
                }
            }
        };
        put(&mut m, entry, before);
        m.terminate(entry, Term::Br(round));
        let count = m.phi(round, i32t);
        put(&mut m, round, body);
        let (one, three, zero) = (m.i32(1), m.i32(3), m.i32(0));
        let next = m.bin(round, Bin::Add, count, one);
        m.set_phi(count, vec![(zero, entry), (next, round)]);
        let again = m.cmp(round, pred::IULT, next, three);
        m.terminate(round, Term::CondBr(again, round, end));
        m.terminate(end, Term::Ret);
        (m, globals)
    }

    /// The steps block `b` of `m` still holds.
    fn steps(m: &Module, globals: &[V], b: usize) -> Vec<Step> {
        let mut out = Vec::new();
        for &i in &m.blocks[b].body {
            match &m.insts[i as usize].op {
                Op::Store(p, _) => out.push(Store(m.shared_place(*p).unwrap())),
                Op::Load(p) => out.push(Load(m.shared_place(*p).unwrap())),
                Op::Call(f, args) => match m.funcs[*f as usize].name.as_str() {
                    "dx.op.barrier" => out.push(if m.int_value(args[1]) == Some(9) { Sync } else { Fence }),
                    "dx.op.bufferStore.i32" => out.push(Write),
                    _ => out.push(Read),
                },
                _ => {}
            }
        }
        let _ = globals;
        out
    }

    /// The module's steps after the pass: before the loop, and in it.
    fn passed(before: &[Step], body: &[Step]) -> (Vec<Step>, Vec<Step>) {
        let (mut m, globals) = module(before, body);
        m.assume(SYNCS);
        m.optimise(SYNCS);
        assert!(super::super::check::ssa(&m).is_ok());
        (steps(&m, &globals, 0), steps(&m, &globals, 1))
    }

    /// Two threads of a group run `before` and then `body` three times,
    /// in every order a host may run them: a barrier lets neither on
    /// before both are at it. What each load reads (the two slots; a
    /// buffer is one global more), by thread and load, as a set over the
    /// orders: one reading each where the barriers order the program.
    fn readings(before: &[Step], body: &[Step]) -> HashMap<(usize, usize), HashSet<[u64; 2]>> {
        const DEVICE: u32 = 1000;
        let program: Vec<Step> = before.iter().chain(body.iter().cycle().take(3 * body.len())).copied().collect();
        type Memory = Vec<(u32, [u64; 2])>;
        let mut seen: HashSet<([usize; 2], Memory)> = HashSet::new();
        let mut read: HashMap<(usize, usize), HashSet<[u64; 2]>> = HashMap::new();
        let mut work: Vec<([usize; 2], Memory)> = vec![([0, 0], Vec::new())];
        let slot = |mem: &Memory, g: u32| mem.iter().find(|x| x.0 == g).map_or([0, 0], |x| x.1);
        while let Some((pc, mem)) = work.pop() {
            if !seen.insert((pc, mem.clone())) {
                continue;
            }
            let at = |t: usize| program.get(pc[t]).copied();
            // Both at a barrier: the same one, since they run the same
            // program, and both go on.
            if let (Some(Sync | Fence), Some(Sync | Fence)) = (at(0), at(1)) {
                assert_eq!(pc[0], pc[1], "the threads meet at one barrier");
                work.push(([pc[0] + 1, pc[1] + 1], mem));
                continue;
            }
            for t in 0..2 {
                let mut mem = mem.clone();
                let mut next = pc;
                next[t] += 1;
                let place = |s: Step| match s {
                    Store(g) | Load(g) => g,
                    _ => DEVICE,
                };
                match at(t) {
                    None | Some(Sync | Fence) => continue,
                    Some(s @ (Store(_) | Write)) => {
                        let mut v = slot(&mem, place(s));
                        v[t] = pc[t] as u64 + 1;
                        mem.retain(|x| x.0 != place(s));
                        mem.push((place(s), v));
                        mem.sort_unstable();
                    }
                    Some(s @ (Load(_) | Read)) => {
                        read.entry((t, pc[t])).or_default().insert(slot(&mem, place(s)));
                    }
                }
                work.push((next, mem));
            }
        }
        read
    }

    /// The readings of a program with the barriers the pass left, by the
    /// loads' order (the places shift where a barrier went).
    fn in_order(r: HashMap<(usize, usize), HashSet<[u64; 2]>>, program: &[Step]) -> Vec<(usize, Vec<[u64; 2]>)> {
        // A store is named by its place among the stores, so that programs
        // with and without a barrier compare.
        let rank = |pc: u64| -> u64 {
            if pc == 0 {
                return 0;
            }
            1 + program[..pc as usize - 1].iter().filter(|s| matches!(s, Store(_) | Write)).count() as u64
        };
        let mut out: Vec<_> = r
            .into_iter()
            .map(|((t, pc), set)| {
                let nth = program[..pc].iter().filter(|s| matches!(s, Load(_) | Read)).count();
                let mut vals: Vec<[u64; 2]> = set.into_iter().map(|v| v.map(rank)).collect();
                vals.sort_unstable();
                (t * 10_000 + nth, vals)
            })
            .collect();
        out.sort();
        out
    }

    fn unrolled(before: &[Step], body: &[Step]) -> Vec<Step> {
        before.iter().chain(body.iter().cycle().take(3 * body.len())).copied().collect()
    }

    /// What the pass leaves reads, in every order of the threads, what the
    /// program read before it.
    fn same_readings(before: &[Step], body: &[Step]) -> (Vec<Step>, Vec<Step>) {
        let (b2, l2) = passed(before, body);
        let was = in_order(readings(before, body), &unrolled(before, body));
        let is = in_order(readings(&b2, &l2), &unrolled(&b2, &l2));
        assert_eq!(was, is, "{before:?} {body:?} became {b2:?} {l2:?}");
        (b2, l2)
    }

    /// Two hand-overs a round, each with slots of its own: the barrier
    /// after each one's loads goes (the other's comes before its slots are
    /// stored again), and every load reads what it read.
    #[test]
    fn the_second_barrier_of_a_hand_over_goes_where_another_follows() {
        let body = [Store(0), Sync, Load(0), Sync, Store(1), Sync, Load(1), Sync];
        let (_, left) = same_readings(&[], &body);
        assert_eq!(left, [Store(0), Sync, Load(0), Store(1), Sync, Load(1)]);
        // Each of these readings is one value: the barriers left order it.
        let r = readings(&[], &left);
        assert!(r.values().all(|set| set.len() == 1), "{r:?}");
    }

    /// One hand-over a round: its second barrier is all that keeps the next
    /// round's store from this round's loads, and stays. Without it a load
    /// reads either round's value.
    #[test]
    fn the_only_barrier_between_a_load_and_the_next_store_stays() {
        let body = [Store(0), Sync, Load(0), Sync];
        let (_, left) = same_readings(&[], &body);
        assert_eq!(left, body);
        let raced = readings(&[], &[Store(0), Sync, Load(0)]);
        assert!(raced.values().any(|set| set.len() > 1), "the model shows the race");
    }

    /// Hand-overs that share their slots keep both barriers.
    #[test]
    fn shared_slots_keep_their_barriers() {
        let body = [Store(0), Sync, Load(0), Sync, Store(0), Sync, Load(0), Sync];
        let (_, left) = same_readings(&[], &body);
        assert_eq!(left, body);
    }

    /// A barrier between a buffer store and a buffer load orders them and
    /// stays, whatever shared memory does; one with a UAV fence is never
    /// taken, and ends the windows of those around it.
    #[test]
    fn barriers_that_order_buffers_stay() {
        let body = [Write, Sync, Read, Sync, Store(0), Sync, Load(0), Sync];
        let (_, left) = same_readings(&[], &body);
        // The barrier between the write and the read stays. The one after
        // the read goes (a shared store follows it, and then a barrier),
        // and so does the round's last: the next round's write comes
        // after the hand-over's barrier of this round, which every thread
        // reaches after its read.
        assert_eq!(left, [Write, Sync, Read, Store(0), Sync, Load(0)]);
        let body = [Store(0), Fence, Load(0), Fence, Store(1), Fence, Load(1), Fence];
        let (_, left) = same_readings(&[], &body);
        assert_eq!(left, body);
        let body = [Store(0), Sync, Load(0), Sync, Read, Fence, Store(1), Sync, Load(1), Sync];
        let (_, left) = same_readings(&[], &body);
        assert_eq!(left, [Store(0), Sync, Load(0), Read, Fence, Store(1), Sync, Load(1)]);
    }

    /// A barrier nothing lies before, or nothing after, orders nothing.
    #[test]
    fn a_barrier_with_an_empty_side_goes() {
        let (before, left) = same_readings(&[Sync, Store(0), Sync, Load(0), Sync], &[Read]);
        assert_eq!((before, left), (vec![Store(0), Sync, Load(0)], vec![Read]));
    }

    /// Every program of six steps over two globals: what the pass leaves
    /// reads what the program read, in every order of the threads.
    #[test]
    fn every_small_program_reads_what_it_read() {
        let kinds = [Store(0), Load(0), Store(1), Load(1), Sync, Write, Read, Fence];
        let mut left_out = 0;
        for n in 0..kinds.len().pow(6) {
            let body: Vec<Step> = (0..6).map(|k| kinds[n / kinds.len().pow(k) % kinds.len()]).collect();
            // Programs with their barriers in: the ones the pass looks at.
            if body.iter().filter(|s| **s == Sync).count() < 2 {
                continue;
            }
            let (_, left) = same_readings(&[], &body);
            left_out += body.len() - left.len();
        }
        assert!(left_out > 0);
    }

    /// Off, nothing is taken; the module is the lowering's.
    #[test]
    fn without_the_bit_every_barrier_stays() {
        let body = [Store(0), Sync, Load(0), Sync, Store(1), Sync, Load(1), Sync];
        let (mut m, globals) = module(&[], &body);
        m.assume(super::super::EXACT);
        m.optimise(super::super::EXACT);
        // (The loads, which nothing reads here, are the dead-code pass's.)
        let syncs = |s: &[Step]| s.iter().filter(|s| **s == Sync).count();
        assert_eq!(syncs(&steps(&m, &globals, 1)), syncs(&body));
    }
}
