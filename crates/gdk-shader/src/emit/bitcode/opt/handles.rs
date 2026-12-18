//! [`super::HANDLES`]: a resource handle is made again near where it is
//! used, instead of being kept from where it was made.
//!
//! The lowering makes a view's handle once (`createHandleFromHeap` or
//! `createHandleFromBinding`, then `annotateHandle`) and hands it to every
//! later access, as the console's own code keeps a descriptor in scalar
//! registers from the top of the program on. Kept that way, every handle
//! the program will still use is alive at once: in the costliest compute
//! programs of a title tens of them at the place where the most values are
//! alive (`stats`, the scan's `peak`), each held by the host's compiler in
//! registers across every loop that uses it. A handle is a pure function
//! of its operands (both calls are `readnone`; the heap cannot change
//! during a dispatch), so a block far from where a handle was made (in
//! another loop, or more than [`super::more::REACH`] blocks on in the walk,
//! as for the reuse of reads without [`super::FAR`]) makes its own copy
//! before its first use, from the same operands. What stays alive across
//! the stretch between is the operands: a heap index (one value) or
//! nothing (a binding's constants). Exact: the same handle, the same
//! accesses.
//!
//! Runs after the passes that merge equal values (which would join the
//! copies again) and before dead code goes, which takes the handles left
//! unused.

use super::super::{Inst, Module, Op, V, for_each_operand};
use super::HashMap;

/// `dx.op` handle makers whose result a block far away makes again.
const MAKERS: [&str; 2] = ["dx.op.createHandleFromHeap", "dx.op.createHandleFromBinding"];

impl Module {
    /// [`super::HANDLES`] (the module notes). Returns the copies made.
    pub(super) fn handles(&mut self, deep: bool, reloads: bool) -> usize {
        let n = self.blocks.len();
        if n < 2 {
            return 0;
        }
        let maker = |m: &Module, i: u32| match &m.insts[i as usize].op {
            Op::Call(f, _) => MAKERS.contains(&m.funcs[*f as usize].name.as_str()),
            _ => false,
        };
        let annotate = |m: &Module, i: u32| match &m.insts[i as usize].op {
            Op::Call(f, args) => {
                m.funcs[*f as usize].name == "dx.op.annotateHandle"
                    && matches!(args.get(1), Some(&V::Inst(h)) if maker(m, h))
            }
            _ => false,
        };
        // Each instruction's block, for those in a body.
        let mut home = vec![usize::MAX; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &i in blk.phis.iter().chain(&blk.body) {
                home[i as usize] = b;
            }
        }
        // A handle read by a join stays as it is (DXIL joins no handles;
        // the lowering makes none).
        let mut joined = vec![false; self.insts.len()];
        for blk in &self.blocks {
            for &p in &blk.phis {
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(i) = v {
                        joined[i as usize] = true;
                    }
                });
            }
        }
        let tree = self.dominator_tree();
        let (place, loop_of) = self.places(&tree);
        let far = |d: usize, u: usize| {
            place[d] != usize::MAX
                && place[u] != usize::MAX
                && (loop_of[d] != loop_of[u] || place[u].saturating_sub(place[d]) > super::more::REACH)
        };
        let effects = self.effects();
        let mut made = 0;
        for b in 0..n {
            if place[b] == usize::MAX {
                continue;
            }
            // This block's copies, by the handle they stand for.
            let mut copies: HashMap<u32, V> = HashMap::default();
            // With [`super::INDICES`]: this block's copies of what a heap
            // index is made of.
            let mut remade: HashMap<u32, V> = HashMap::default();
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut kept = Vec::with_capacity(body.len());
            for i in body {
                let mut wanted = Vec::new();
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(a) = v
                        && !joined[a as usize]
                        && home[a as usize] != usize::MAX
                        && home[a as usize] != b
                        && annotate(self, a)
                        && far(home[a as usize], b)
                        && !copies.contains_key(&a)
                        && !wanted.contains(&a)
                    {
                        wanted.push(a);
                    }
                });
                // With [`super::RELOADS`]: a read of the host's tables
                // made far away is read again here.
                if reloads {
                    let mut again = Vec::new();
                    for_each_operand(&self.insts[i as usize].op, |v| {
                        if let V::Inst(a) = v
                            && !joined[a as usize]
                            && home[a as usize] != usize::MAX
                            && home[a as usize] != b
                            && !copies.contains_key(&a)
                            && !again.contains(&a)
                            && !wanted.contains(&a)
                            && far(home[a as usize], b)
                            && self.table_read(a)
                            && self.remakeable(&effects, v, &mut 24, true)
                        {
                            again.push(a);
                        }
                    });
                    for a in again {
                        let c = self.remake(V::Inst(a), b, &mut remade, &mut kept, &mut home, &mut joined);
                        copies.insert(a, c);
                        made += 1;
                    }
                }
                for a in wanted {
                    let Op::Call(af, aargs) = self.insts[a as usize].op.clone() else {
                        unreachable!("an annotation")
                    };
                    let V::Inst(h) = aargs[1] else { unreachable!("a made handle") };
                    let mut make = self.insts[h as usize].clone();
                    // The index of a heap handle, made again here too where
                    // it is made of constants, inputs and reads of tables
                    // no dispatch writes.
                    if deep
                        && let Op::Call(_, margs) = &mut make.op
                        && let Some(&index) = margs.get(1)
                        && self.remakeable(&effects, index, &mut 24, false)
                    {
                        margs[1] = self.remake(index, b, &mut remade, &mut kept, &mut home, &mut joined);
                    }
                    let hc = self.insts.len() as u32;
                    self.insts.push(make);
                    home.push(b);
                    joined.push(false);
                    let mut args = aargs;
                    args[1] = V::Inst(hc);
                    let ac = self.insts.len() as u32;
                    self.insts.push(Inst {
                        ty: self.insts[a as usize].ty,
                        op: Op::Call(af, args),
                    });
                    home.push(b);
                    joined.push(false);
                    kept.push(hc);
                    kept.push(ac);
                    copies.insert(a, V::Inst(ac));
                    made += 1;
                }
                if !copies.is_empty() {
                    super::map_operands(&mut self.insts[i as usize].op, |v| match v {
                        V::Inst(a) => copies.get(&a).copied().unwrap_or(v),
                        _ => v,
                    });
                }
                kept.push(i);
            }
            self.blocks[b].body = kept;
        }
        made
    }

    /// Whether `v` can be made again anywhere it is dominated by its own
    /// making, from the same operands, to the same value: constants, and
    /// instructions without an effect whose result depends on their
    /// operands alone ([`super::Effect::Pure`]: arithmetic, handles,
    /// inputs, constant buffers) or reads of the host's own tables (which
    /// no dispatch writes, as [`super::TABLES`] takes them), of operands
    /// that can be. With `reads`, also any read of a buffer that gives the
    /// same value wherever the program makes it ([`Self::reads_the_same`]:
    /// the program writes no buffer). At most `budget` instructions.
    fn remakeable(&self, effects: &[super::Effect], v: V, budget: &mut usize, reads: bool) -> bool {
        let V::Inst(i) = v else {
            return matches!(v, V::Const(_));
        };
        if *budget == 0 {
            return false;
        }
        *budget -= 1;
        let ok = match &self.insts[i as usize].op {
            Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) => true,
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                effects[*f as usize] == super::Effect::Pure
                    || name.starts_with("dx.op.rawBufferLoad")
                        && args.get(1).is_some_and(|&h| self.host_table(h))
                    || reads && self.buffer_read_same(*f, args)
            }
            _ => false,
        };
        if !ok {
            return false;
        }
        let mut all = true;
        let op = self.insts[i as usize].op.clone();
        for_each_operand(&op, |o| {
            if all && !self.remakeable(effects, o, budget, reads) {
                all = false;
            }
        });
        all
    }

    /// Whether `a` is a read of a buffer that gives the same value wherever
    /// the program makes it (the host's tables, or any buffer when the
    /// program writes none), or a part taken out of one ([`super::RELOADS`]).
    fn table_read(&self, a: u32) -> bool {
        let read = |i: u32| match &self.insts[i as usize].op {
            Op::Call(f, args) => self.buffer_read_same(*f, args),
            _ => false,
        };
        match &self.insts[a as usize].op {
            Op::Extract(V::Inst(l), _) => read(*l),
            _ => read(a),
        }
    }

    /// Whether a call of `f` with `args` is a buffer read that gives the
    /// same value wherever the program makes it.
    fn buffer_read_same(&self, f: u32, args: &[V]) -> bool {
        let name = self.funcs[f as usize].name.as_str();
        (name.starts_with("dx.op.rawBufferLoad") || name.starts_with("dx.op.bufferLoad"))
            && (args.get(1).is_some_and(|&h| self.host_table(h)) || self.reads_the_same(f, args))
    }

    /// `v` made again in block `b`, its operands first ([`Self::remakeable`]),
    /// appended to `kept`; once a block.
    fn remake(
        &mut self,
        v: V,
        b: usize,
        remade: &mut HashMap<u32, V>,
        kept: &mut Vec<u32>,
        home: &mut Vec<usize>,
        joined: &mut Vec<bool>,
    ) -> V {
        let V::Inst(i) = v else { return v };
        if let Some(&c) = remade.get(&i) {
            return c;
        }
        let mut inst = self.insts[i as usize].clone();
        let mut ops = Vec::new();
        for_each_operand(&inst.op, |o| ops.push(o));
        let mut new = HashMap::default();
        for o in ops {
            let c = self.remake(o, b, remade, kept, home, joined);
            new.insert(o, c);
        }
        super::map_operands(&mut inst.op, |o| new.get(&o).copied().unwrap_or(o));
        let c = self.insts.len() as u32;
        self.insts.push(inst);
        home.push(b);
        joined.push(false);
        kept.push(c);
        remade.insert(i, V::Inst(c));
        V::Inst(c)
    }
}

#[cfg(test)]
mod tests {
    use super::super::more::tests::{calls, kit, same};
    use super::super::{DEAD, FOLD, HANDLES, INDICES, NEAR, RELOADS, REUSE};
    use crate::emit::bitcode::{Attr, Bin};
    use crate::emit::bitcode::{Term, pred};
    use crate::emit::{MEMORY_SPACE, ROOT_CBV_SPACE};

    /// A handle made at the top and read in a loop and far down a chain
    /// is made again there; a read near where it was made keeps it. Each
    /// way the module does what it did.
    #[test]
    fn a_handle_is_made_again_far_from_where_it_was_made() {
        // Without: the table's and the output's handles, made once. With:
        // the table's again in the loop and at the end, and the output's
        // at the end only (its first is then unused).
        for (passes, want) in [(FOLD | REUSE | DEAD, 2), (FOLD | REUSE | DEAD | NEAR | HANDLES, 4)] {
            let mut kit = kit();
            let (x, b) = (kit.x(), kit.b);
            let (table, out) = (kit.root(0, MEMORY_SPACE, 0), kit.root(3, ROOT_CBV_SPACE, 1));
            let i32t = kit.m.int(32);
            let (zero, one, k5) = (kit.m.i32(0), kit.m.i32(1), kit.m.i32(5));
            // Near: the next block.
            let near = kit.m.new_block();
            kit.m.terminate(b, Term::Br(near));
            let r = kit.read(near, kit.load, table, x);
            // A loop that reads it each round.
            let head = kit.m.new_block();
            kit.m.terminate(near, Term::Br(head));
            let round = kit.m.phi(head, i32t);
            let acc = kit.m.phi(head, i32t);
            let v = kit.read(head, kit.load, table, round);
            let sum = kit.m.bin(head, crate::emit::bitcode::Bin::Add, acc, v);
            let step = kit.m.bin(head, crate::emit::bitcode::Bin::Add, round, one);
            kit.m.set_phi(round, vec![(zero, near), (step, head)]);
            kit.m.set_phi(acc, vec![(r, near), (sum, head)]);
            let more = kit.m.cmp(head, pred::IULT, step, k5);
            let mut cur = kit.m.new_block();
            kit.m.terminate(head, Term::CondBr(more, head, cur));
            // A chain past the reach, then one more read.
            for _ in 0..2 * super::super::more::REACH {
                let next = kit.m.new_block();
                kit.m.terminate(cur, Term::Br(next));
                cur = next;
            }
            let last = kit.read(cur, kit.load, table, sum);
            kit.write(cur, kit.store, out, zero, last);
            kit.m.terminate(cur, Term::Ret);
            same(&mut kit.m, passes);
            assert_eq!(calls(&kit.m, "dx.op.annotateHandle"), want, "passes {passes:#x}");
        }
    }

    /// With `INDICES` a heap handle made again far away makes its index
    /// again too (an input plus one, clamped): neither is kept alive in
    /// between, and the module does what it did.
    #[test]
    fn a_heap_index_made_of_inputs_is_made_again_with_its_handle() {
        for (passes, at_top) in [(FOLD | REUSE | DEAD | HANDLES, true), (FOLD | REUSE | DEAD | HANDLES | INDICES, false)] {
            let mut kit = kit();
            let (x, b) = (kit.x(), kit.b);
            let out = kit.root(3, ROOT_CBV_SPACE, 1);
            let (i32t, i8t, i1t) = (kit.m.int(32), kit.m.int(8), kit.m.int(1));
            let handle = kit.m.named_struct("dx.types.Handle", vec![i8t]);
            let props_ty = kit.m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
            let fty = kit.m.func_ty(handle, vec![i32t, i32t, i1t, i1t]);
            kit.m.ptr(fty);
            let heap = kit.m.function("dx.op.createHandleFromHeap", fty, Some(Attr::ReadNone), false);
            let aty = kit.m.func_ty(handle, vec![i32t, handle, props_ty]);
            kit.m.ptr(aty);
            let annotate = kit.m.function("dx.op.annotateHandle", aty, Some(Attr::ReadNone), false);
            let one = kit.m.i32(1);
            let index = kit.m.bin(b, Bin::Add, x, one);
            let (op, no) = (kit.m.i32(218), kit.m.bool(false));
            let h = kit.m.call(b, heap, vec![op, index, no, no]);
            let fields = [kit.m.i32(11), kit.m.i32(0)];
            let (op, props) = (kit.m.i32(216), kit.m.aggregate(props_ty, &fields));
            let view = kit.m.call(b, annotate, vec![op, h, props]);
            let mut cur = b;
            for _ in 0..2 * super::super::more::REACH {
                let next = kit.m.new_block();
                kit.m.terminate(cur, Term::Br(next));
                cur = next;
            }
            let zero = kit.m.i32(0);
            let r = kit.read(cur, kit.load, view, x);
            kit.write(cur, kit.store, out, zero, r);
            kit.m.terminate(cur, Term::Ret);
            same(&mut kit.m, passes);
            // The index's one add: kept at the top, or made where it is used.
            let m = &kit.m;
            let add = |i: &u32| matches!(m.insts[*i as usize].op, crate::emit::bitcode::Op::Bin(Bin::Add, ..));
            assert_eq!(m.blocks[b].body.iter().any(add), at_top, "passes {passes:#x}");
            assert_eq!(m.blocks[cur].body.iter().any(add), !at_top, "passes {passes:#x}");
        }
    }
    /// With `RELOADS` a read of the host's table made before a loop and
    /// used in it is read again in the loop (the first, then unused, goes),
    /// and the module does what it did.
    #[test]
    fn a_table_read_used_in_a_loop_is_read_again_there() {
        for (passes, in_loop) in [(FOLD | REUSE | DEAD | HANDLES, false), (FOLD | REUSE | DEAD | HANDLES | RELOADS, true)] {
            let mut kit = kit();
            let (x, b) = (kit.x(), kit.b);
            let (table, out) = (kit.root(0, MEMORY_SPACE, 0), kit.root(3, ROOT_CBV_SPACE, 1));
            let i32t = kit.m.int(32);
            let (zero, one, k5) = (kit.m.i32(0), kit.m.i32(1), kit.m.i32(5));
            let r = kit.read(b, kit.load, table, x);
            let head = kit.m.new_block();
            kit.m.terminate(b, Term::Br(head));
            let round = kit.m.phi(head, i32t);
            let acc = kit.m.phi(head, i32t);
            let sum = kit.m.bin(head, Bin::Add, acc, r);
            let step = kit.m.bin(head, Bin::Add, round, one);
            kit.m.set_phi(round, vec![(zero, b), (step, head)]);
            kit.m.set_phi(acc, vec![(zero, b), (sum, head)]);
            let more = kit.m.cmp(head, pred::IULT, step, k5);
            let end = kit.m.new_block();
            kit.m.terminate(head, Term::CondBr(more, head, end));
            kit.write(end, kit.store, out, zero, sum);
            kit.m.terminate(end, Term::Ret);
            same(&mut kit.m, passes);
            let m = &kit.m;
            let read = |i: &u32| matches!(&m.insts[*i as usize].op,
                crate::emit::bitcode::Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.rawBufferLoad.i32");
            assert_eq!(m.blocks[b].body.iter().any(read), !in_loop, "passes {passes:#x}");
            assert_eq!(m.blocks[head].body.iter().any(read), in_loop, "passes {passes:#x}");
        }
    }
}
