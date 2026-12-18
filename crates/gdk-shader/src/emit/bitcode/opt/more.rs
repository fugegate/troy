//! Mac: more clean-up passes ([`super`]), after the community fork's work
//! on the optimiser, written for this line. Each has a bit of its own
//! (`MACBOX_SHADER_CLEAN_PASSES`) and is exact; none is on unasked
//! ([`super::DEFAULT`]).
//!
//! # What a read gives ([`TABLES`], [`READONLY`])
//!
//! [`super::REUSE`] merges only what gives the same value for the whole run
//! of the shader. Two kinds of reads do that too:
//!
//! * a read of one of the host's own tables: the title-memory page table,
//!   the view addresses and the view marks (the root SRVs of
//!   [`MEMORY_SPACE`]) and the view strides (`t`[`VIEW_STRIDES`] in
//!   [`ROOT_CBV_SPACE`]). No program can write them: they are bound as
//!   shader resource views and no title address or heap slot shows them.
//!   The host may fill them while a program runs; a program that reads one
//!   place twice then cannot tell the first read's value given twice from
//!   a host that wrote a moment later.
//! * a buffer read in a program that writes no buffer, and a texture read
//!   at a stated level in a program that writes no texture. D3D12 runs a
//!   program's lanes with its resources in fixed states: nothing else
//!   writes what it reads while it runs. Writes of the host's own bitmaps
//!   (the root UAVs of [`MEMORY_SPACE`]: missed and written pages, read
//!   marks, lock words) are not writes of anything a title read can show,
//!   and reads of those bitmaps stay reads.
//!
//! So a title-memory access whose page some earlier access of every path
//! has looked up reuses the lookup: both loads of the page table, the heap
//! handle made of what they gave. That is what the fork's `MemCache` does
//! in its lowering; here it follows from the passes that were there.
//!
//! # Marks ([`MARKS`])
//!
//! A miss of a title-memory read sets a bit in the host's bitmap, under a
//! branch on the miss. Once the lookups are one, so are the conditions, and
//! the second branch would set the bit the first set. An atomic OR into one
//! of the host's own bitmaps is left out where the same OR (the same
//! bitmap, word and bit) has run whenever this one would: in a block above
//! it in the dominator tree, or behind a branch above it on the condition
//! this one is behind. Nothing clears those bits but the host reading them
//! out, which the first OR is in time for as the second would be.
//!
//! # Loops ([`HOIST`])
//!
//! A value made of values from before a loop, in a block every way through
//! the loop from its header runs (the header, and the blocks every path
//! from it to the program's end passes), is the same in every round and is
//! computed whenever the loop is entered: it moves to the end of the one
//! block that enters the loop, where that block only goes on to the header.
//! Nothing is computed that was not, so a read stays behind its bounds
//! check and a division behind its test.
//!
//! # Aligned sums ([`ALIGN`])
//!
//! `x + k` where the low bits of `x` that `k` has set are known clear is
//! `x | k`: nothing carries. With `k` partly above those bits it is
//! `(x + high) | low`, so that the fields of one aligned record share the
//! sum, and with it the page ([`ALGEBRA`]'s `(x | k) >> s`).

use super::super::{Bin, Cast, Op, Term, TypeDef, V, for_each_operand, pred, successors};
use super::{ALGEBRA, ALIGN, Effect, HashMap, Module, READONLY, REUSE, TABLES, mask};
use crate::emit::{MEMORY_SPACE, ROOT_CBV_SPACE, VIEW_STRIDES};

/// Without [`super::FAR`]: how many blocks after the block of a read its
/// value is still reused (a title-memory access is three blocks: the
/// lookup, the miss mark, what follows).
pub(super) const REACH: usize = 8;

/// The texture reads that give the same value for the same operands while
/// no texture is written: those at a stated level or gradient (the others
/// take their level from the neighbouring lanes).
const TEXTURE_READS: [&str; 5] = ["textureLoad", "sampleLevel", "sampleGrad", "sampleCmpLevelZero", "textureGather"];

impl Module {
    /// Says which `passes` run, and works out once (before any of them
    /// changes the module) what the program writes; [`Self::reads_the_same`]
    /// answers from both. Tests' interpreter (`check::run`) reads the same
    /// answer, so it has to be asked for before the first run too.
    pub(crate) fn assume(&mut self, passes: u32) {
        self.passes = passes;
        if self.written.is_none() {
            self.written = Some(self.writes());
        }
        let (buffers, textures) = self.written.unwrap_or((true, true));
        let reuse = passes & REUSE != 0;
        self.same = [
            reuse && passes & TABLES != 0,
            reuse && passes & READONLY != 0 && !buffers,
            reuse && passes & READONLY != 0 && !textures,
        ];
    }

    /// Whether the program writes a buffer, and a texture, a title read
    /// can show (an atomic counts as both; the host's own bitmaps as
    /// neither). Every instruction made counts, reached or not.
    fn writes(&self) -> (bool, bool) {
        let (mut buffers, mut textures) = (false, false);
        for inst in &self.insts {
            let Op::Call(f, args) = &inst.op else { continue };
            let name = &self.funcs[*f as usize].name;
            let name = name.strip_prefix("dx.op.").unwrap_or(name);
            let private = || args.get(1).is_some_and(|&h| self.host_private(h));
            if name.starts_with("rawBufferStore") || name.starts_with("bufferStore") {
                buffers |= !private();
            } else if name.starts_with("textureStore") {
                textures = true;
            } else if name.starts_with("atomic") && !private() {
                (buffers, textures) = (true, true);
            }
        }
        (buffers, textures)
    }

    /// The binding a root view's handle was made of: lower and upper
    /// register, space and class.
    fn root_binding(&self, h: V) -> Option<[u64; 4]> {
        let V::Inst(i) = h else { return None };
        let Op::Call(f, args) = &self.insts[i as usize].op else { return None };
        let name = self.funcs[*f as usize].name.as_str();
        if name.starts_with("dx.op.annotateHandle") {
            return self.root_binding(*args.get(1)?);
        }
        name.starts_with("dx.op.createHandleFromBinding").then(|| self.binding(*args.get(1)?)).flatten()
    }

    /// Whether `h` is the handle of one of the host's own tables (the
    /// module notes).
    pub(super) fn host_table(&self, h: V) -> bool {
        matches!(self.root_binding(h), Some([low, _, space, 0])
            if space == u64::from(MEMORY_SPACE) || space == u64::from(ROOT_CBV_SPACE) && low == u64::from(VIEW_STRIDES))
    }

    /// Whether `h` is the handle of one of the host's own bitmaps.
    fn host_private(&self, h: V) -> bool {
        matches!(self.root_binding(h), Some([_, _, space, 1]) if space == u64::from(MEMORY_SPACE))
    }

    /// Whether a call of `f` (one that reads memory) with `args` gives the
    /// same value wherever the program makes it ([`TABLES`], [`READONLY`]).
    pub(super) fn reads_the_same(&self, f: u32, args: &[V]) -> bool {
        let [tables, buffers, textures] = self.same;
        if !(tables || buffers || textures) {
            return false;
        }
        let name = &self.funcs[f as usize].name;
        let name = name.strip_prefix("dx.op.").unwrap_or(name);
        if name.starts_with("rawBufferLoad") || name.starts_with("bufferLoad") {
            let Some(&h) = args.get(1) else { return false };
            return tables && self.host_table(h) || buffers && !self.host_private(h);
        }
        textures && TEXTURE_READS.iter().any(|t| name.starts_with(t))
    }

    /// How many low bits of the integer `v` are known clear (at most 64).
    /// A join's are those of every value it joins; one still without
    /// values has none.
    pub(crate) fn low_zeros(&self, v: V) -> u32 {
        fn walk(m: &Module, v: V, depth: u32) -> u32 {
            let bits = match m.types[m.type_of(v).0 as usize] {
                TypeDef::Int(b) => b.min(64),
                _ => return 0,
            };
            if let Some((_, k)) = m.int_k(v) {
                return if k == 0 { bits } else { k.trailing_zeros().min(bits) };
            }
            let V::Inst(i) = v else { return 0 };
            if depth == 0 {
                return 0;
            }
            let go = |x: V| walk(m, x, depth - 1);
            let amount = |x: V| m.int_k(x).map(|k| k.1).filter(|&s| s < u64::from(bits)).map(|s| s as u32);
            match &m.insts[i as usize].op {
                &Op::Bin(Bin::And, a, b) => go(a).max(go(b)).min(bits),
                &Op::Bin(Bin::Or | Bin::Xor | Bin::Add | Bin::Sub, a, b) => go(a).min(go(b)),
                &Op::Bin(Bin::Mul, a, b) => go(a).saturating_add(go(b)).min(bits),
                &Op::Bin(Bin::Shl, a, b) => amount(b).map_or(0, |s| go(a).saturating_add(s).min(bits)),
                &Op::Bin(Bin::LShr | Bin::AShr, a, b) => amount(b).map_or(0, |s| go(a).saturating_sub(s)),
                // The bits kept are the low ones; widened, a zero is a zero.
                &Op::Cast(Cast::Trunc | Cast::ZExt | Cast::SExt, a) => {
                    let from = match m.types[m.type_of(a).0 as usize] {
                        TypeDef::Int(b) => b.min(64),
                        _ => return 0,
                    };
                    let z = go(a);
                    if z >= from { bits } else { z.min(bits) }
                }
                &Op::Select(_, t, f) => go(t).min(go(f)),
                // (Of a few values: the walk branches at each.)
                Op::Phi(incoming) if !incoming.is_empty() && incoming.len() <= 4 => {
                    incoming.iter().filter(|x| x.0 != v).map(|x| go(x.0)).min().unwrap_or(0).min(bits)
                }
                _ => 0,
            }
        }
        walk(self, v, 8)
    }

    /// [`ALGEBRA`] and [`ALIGN`], for [`Module::simplify`]: integer
    /// instruction `i` (a binary operation its first rules left) as a
    /// constant or an earlier value, or with simpler operands.
    pub(super) fn algebra(&mut self, i: u32, changed: &mut bool) -> Option<V> {
        let ty = self.insts[i as usize].ty;
        let Op::Bin(op, a, b) = self.insts[i as usize].op else { return None };
        let bits = self.int_bits(ty)?;
        let all = mask(bits);
        let k = |m: &Self, v: V| m.int_k(v).map(|k| k.1);
        let (ka, kb) = (k(self, a), k(self, b));
        // An operation of `x` and a constant: which is which.
        let with_k = |m: &Self, x: V, y: V| match (k(m, x), k(m, y)) {
            (None, Some(c)) => Some((x, c)),
            (Some(c), None) => Some((y, c)),
            _ => None,
        };
        let inner = |m: &Self, v: V| match v {
            V::Inst(j) => match m.insts[j as usize].op {
                Op::Bin(op2, x, y) if m.insts[j as usize].ty == ty => Some((op2, x, y)),
                _ => None,
            },
            _ => None,
        };
        if self.passes & ALGEBRA == 0 {
            return None;
        }
        match (op, ka) {
            (Bin::Shl | Bin::LShr | Bin::AShr, Some(0)) => return Some(a),
            (Bin::Sub | Bin::Xor, _) if a == b => return Some(self.k(ty, bits, 0)),
            _ => {}
        }
        // `(x op k1) op k2` is `x op (k1 op k2)`.
        if matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
            && let Some((v, k2)) = with_k(self, a, b)
            && let Some((op2, x, y)) = inner(self, v)
            && op2 == op
            && let Some((x, k1)) = with_k(self, x, y)
        {
            let joined = match op {
                Bin::Add => k1.wrapping_add(k2),
                Bin::Mul => k1.wrapping_mul(k2),
                Bin::And => k1 & k2,
                Bin::Or => k1 | k2,
                _ => k1 ^ k2,
            };
            let joined = self.k(ty, bits, joined);
            self.insts[i as usize].op = Op::Bin(op, x, joined);
            *changed = true;
            return self.simplify(i, changed);
        }
        // `(x shift k1) shift k2` is `x shift (k1 + k2)`.
        if matches!(op, Bin::Shl | Bin::LShr | Bin::AShr)
            && let Some(k2) = kb.filter(|&s| s < u64::from(bits))
            && let Some((op2, x, y)) = inner(self, a)
            && op2 == op
            && let Some(k1) = k(self, y).filter(|&s| s < u64::from(bits))
        {
            let total = k1 + k2;
            if total >= u64::from(bits) && op != Bin::AShr {
                return Some(self.k(ty, bits, 0));
            }
            let total = self.k(ty, bits, total.min(u64::from(bits) - 1));
            self.insts[i as usize].op = Op::Bin(op, x, total);
            *changed = true;
            return None;
        }
        // Bits a right shift drops need not be set, flipped or kept first:
        // `(x | k) >> s` is `x >> s` where `k >> s` is 0, and so on.
        if op == Bin::LShr
            && let Some(s) = kb.filter(|&s| s < u64::from(bits))
            && let Some((op2 @ (Bin::Or | Bin::Xor | Bin::And), x, y)) = inner(self, a)
            && let Some((x, k1)) = with_k(self, x, y)
        {
            let left = k1 >> s;
            let same = match op2 {
                Bin::And if left == 0 => return Some(self.k(ty, bits, 0)),
                Bin::And => left == all >> s,
                _ => left == 0,
            };
            if same {
                self.insts[i as usize].op = Op::Bin(Bin::LShr, x, b);
                *changed = true;
                return self.simplify(i, changed);
            }
        }
        // Nor bits a mask drops: `(x | k) & m` is `x & m` where `k & m` is 0.
        if op == Bin::And
            && let Some((v, m)) = with_k(self, a, b)
            && let Some((Bin::Or | Bin::Xor, x, y)) = inner(self, v)
            && let Some((x, k1)) = with_k(self, x, y)
            && k1 & m == 0
        {
            let m = self.k(ty, bits, m);
            self.insts[i as usize].op = Op::Bin(Bin::And, x, m);
            *changed = true;
            return self.simplify(i, changed);
        }
        None
    }

    /// [`ALGEBRA`] and [`ALIGN`], for [`Module::simplify`]: the integer
    /// comparison `p` of `a` and `b` where their making decides it.
    pub(super) fn compare(&mut self, i: u32, p: u8, a: V, b: V, changed: &mut bool) -> Option<V> {
        let unsigned = matches!(p, pred::IULT | pred::IULE | pred::IUGT | pred::IUGE);
        if !unsigned {
            return None;
        }
        let bin = |m: &Self, v: V| match v {
            V::Inst(j) => match m.insts[j as usize].op {
                Op::Bin(op, x, y) => Some((op, x, y)),
                _ => None,
            },
            _ => None,
        };
        // A masked value is at most its mask: `(x & m) < k` holds where
        // `m < k` (the page table's `(hi & 255) < 256`).
        if self.passes & ALGEBRA != 0
            && let Some((_, k)) = self.int_k(b)
            && let Some((Bin::And, x, y)) = bin(self, a)
            && let Some((_, m)) = self.int_k(x).or(self.int_k(y))
        {
            let holds = match p {
                pred::IULT if m < k => Some(true),
                pred::IULE if m <= k => Some(true),
                pred::IUGT if m <= k => Some(false),
                pred::IUGE if m < k => Some(false),
                _ => None,
            };
            if let Some(holds) = holds {
                return Some(self.bool(holds));
            }
        }
        // `x | y` is never below `x` (the carry of a sum made an `or`).
        if self.passes & ALIGN != 0 {
            let over = |m: &Self, whole: V, part: V| matches!(bin(m, whole), Some((Bin::Or, x, y)) if x == part || y == part);
            let holds = match p {
                pred::IULT if over(self, a, b) => Some(false),
                pred::IUGE if over(self, a, b) => Some(true),
                pred::IUGT if over(self, b, a) => Some(false),
                pred::IULE if over(self, b, a) => Some(true),
                _ => None,
            };
            if let Some(holds) = holds {
                return Some(self.bool(holds));
            }
            // Whether `(x + high) | low` wrapped past `x` is whether
            // `x + high` did, with `low` within the bits clear in both
            // `x` and `high` (the fields of one record carry as one).
            if matches!(p, pred::IULT | pred::IUGE)
                && let Some((Bin::Or, v, low)) = bin(self, a)
                && let Some((_, low)) = self.int_k(low)
                && let Some((Bin::Add, x, high)) = bin(self, v)
                && x == b
                && self.int_k(high).is_some()
                && low <= mask(self.low_zeros(x).min(self.low_zeros(high)).min(63))
            {
                self.insts[i as usize].op = Op::Cmp(p, v, b);
                *changed = true;
            }
        }
        None
    }

    /// [`ALIGN`]: sums of an aligned value and a constant as `or`s (the
    /// module notes). Returns whether anything changed.
    pub(super) fn align(&mut self) -> bool {
        let mut changed = false;
        for b in 0..self.blocks.len() {
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut out = Vec::with_capacity(body.len());
            for i in body {
                let ty = self.insts[i as usize].ty;
                if let Op::Bin(Bin::Add, x, y) = self.insts[i as usize].op
                    && let Some(bits) = self.int_bits(ty).filter(|&b| b > 1 && b <= 64)
                    && let Some((x, k)) = match (self.int_k(x), self.int_k(y)) {
                        (None, Some((_, k))) => Some((x, k)),
                        (Some((_, k)), None) => Some((y, k)),
                        _ => None,
                    }
                {
                    let clear = mask(self.low_zeros(x).min(bits - 1));
                    let (low, high) = (k & clear, k & !clear);
                    if low != 0 {
                        let low = self.k(ty, bits, low);
                        let base = if high == 0 {
                            x
                        } else {
                            let high = self.k(ty, bits, high);
                            let j = self.insts.len() as u32;
                            self.insts.push(super::super::Inst { ty, op: Op::Bin(Bin::Add, x, high) });
                            out.push(j);
                            V::Inst(j)
                        };
                        self.insts[i as usize].op = Op::Bin(Bin::Or, base, low);
                        changed = true;
                    }
                }
                out.push(i);
            }
            self.blocks[b].body = out;
        }
        changed
    }

    /// Each reached block's place in the walk of the tree (the others'
    /// `usize::MAX`) and its innermost loop's header (`usize::MAX`: none).
    pub(super) fn places(&self, tree: &super::Tree) -> (Vec<usize>, Vec<usize>) {
        let n = self.blocks.len();
        let (mut pre, mut post) = (vec![usize::MAX; n], vec![usize::MAX; n]);
        let mut clock = 0;
        let mut stack = vec![(0usize, false)];
        while let Some((b, done)) = stack.pop() {
            if done {
                post[b] = clock;
            } else {
                pre[b] = clock;
                stack.push((b, true));
                stack.extend(tree.children[b].iter().rev().map(|&c| (c, false)));
            }
            clock += 1;
        }
        let mut place = vec![usize::MAX; n];
        let mut loop_of = vec![usize::MAX; n];
        for (k, &h) in tree.order.iter().enumerate() {
            place[h] = k;
            // A loop's header comes before the headers of the loops in it.
            let mut work: Vec<usize> =
                tree.preds[h].iter().copied().filter(|&u| pre[h] <= pre[u] && post[u] <= post[h]).collect();
            if work.is_empty() {
                continue;
            }
            let mut inside = vec![false; n];
            inside[h] = true;
            loop_of[h] = h;
            while let Some(u) = work.pop() {
                if !inside[u] {
                    inside[u] = true;
                    loop_of[u] = h;
                    work.extend(tree.preds[u].iter().copied().filter(|&p| !inside[p]));
                }
            }
        }
        (place, loop_of)
    }

    /// [`HOIST`] (the module notes). Returns whether anything moved.
    pub(super) fn hoist(&mut self) -> bool {
        let n = self.blocks.len();
        if n < 2 {
            return false;
        }
        let effects = self.effects();
        let tree = self.dominator_tree();
        // Dominance by the tree's preorder and postorder numbers.
        let (mut pre, mut post) = (vec![usize::MAX; n], vec![usize::MAX; n]);
        let mut clock = 0;
        let mut stack = vec![(0usize, false)];
        while let Some((b, done)) = stack.pop() {
            if done {
                post[b] = clock;
            } else {
                pre[b] = clock;
                stack.push((b, true));
                stack.extend(tree.children[b].iter().rev().map(|&c| (c, false)));
            }
            clock += 1;
        }
        let dominates = |a: usize, b: usize| pre[a] <= pre[b] && post[b] <= post[a];
        // The block before each block on every path from it to the
        // program's end, walking back from the end (`n`: the end itself).
        let after = self.post_dominators(&tree.order, &tree.preds);
        let mut at = vec![usize::MAX; self.insts.len()];
        for &b in &tree.order {
            let blk = &self.blocks[b];
            for &i in blk.phis.iter().chain(&blk.body) {
                at[i as usize] = b;
            }
        }
        let mut moved = false;
        for &h in tree.order.iter().filter(|&&h| h != 0) {
            let back: Vec<usize> = tree.preds[h].iter().copied().filter(|&u| dominates(h, u)).collect();
            if back.is_empty() {
                continue;
            }
            // The loop: what reaches a branch back without passing the header.
            let mut inside = vec![false; n];
            inside[h] = true;
            let mut work = back;
            while let Some(u) = work.pop() {
                if !inside[u] {
                    inside[u] = true;
                    work.extend(tree.preds[u].iter().copied().filter(|&p| !inside[p]));
                }
            }
            // One block enters it, and only goes on to the header.
            let mut outside = tree.preds[h].iter().copied().filter(|&p| !inside[p]);
            let Some(before) = outside.next() else { continue };
            if outside.any(|p| p != before) || !matches!(self.blocks[before].term, Some(Term::Br(t)) if t == h) {
                continue;
            }
            // The blocks every path from the header to the end passes.
            let mut always = vec![false; n];
            always[h] = true;
            let mut x = after[h];
            while x < n {
                always[x] = inside[x] && dominates(h, x);
                x = after[x];
            }
            let blocks: Vec<usize> = tree.order.iter().copied().filter(|&b| always[b]).collect();
            let mut again = true;
            while again {
                again = false;
                for &b in &blocks {
                    let body = std::mem::take(&mut self.blocks[b].body);
                    let mut keep = Vec::with_capacity(body.len());
                    for i in body {
                        let mut fixed = self.class(&effects, i) == Effect::Pure;
                        for_each_operand(&self.insts[i as usize].op, |v| {
                            if let V::Inst(x) = v {
                                let from = at[x as usize];
                                fixed &= from != usize::MAX && !inside[from];
                            }
                        });
                        if fixed {
                            self.blocks[before].body.push(i);
                            at[i as usize] = before;
                            (moved, again) = (true, true);
                        } else {
                            keep.push(i);
                        }
                    }
                    self.blocks[b].body = keep;
                }
            }
        }
        moved
    }

    /// Per reached block, the next block every path from it to a return
    /// passes (`blocks.len()`: the return itself; `usize::MAX`: no path
    /// returns). Cooper, Harvey and Kennedy's iteration on the edges
    /// turned round.
    fn post_dominators(&self, order: &[usize], preds: &[Vec<usize>]) -> Vec<usize> {
        let n = self.blocks.len();
        // Postorder of the turned graph from the end.
        let mut seen = vec![false; n + 1];
        let mut out = Vec::with_capacity(order.len() + 1);
        let ends: Vec<usize> = order.iter().copied().filter(|&b| matches!(self.blocks[b].term, Some(Term::Ret))).collect();
        let next = |b: usize| -> &[usize] { if b == n { &ends } else { &preds[b] } };
        let mut stack = vec![(n, 0usize)];
        seen[n] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match next(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    out.push(b);
                    stack.pop();
                }
            }
        }
        out.reverse();
        let mut number = vec![usize::MAX; n + 1];
        for (k, &b) in out.iter().enumerate() {
            number[b] = k;
        }
        let mut idom = vec![usize::MAX; n + 1];
        idom[n] = n;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &out[1..] {
                // The turned graph's edges into `b`: its successors.
                let mut new = usize::MAX;
                let ret = matches!(self.blocks[b].term, Some(Term::Ret));
                let into = successors(self.blocks[b].term);
                for &p in into.iter().chain(ret.then_some(&n)) {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    if new == usize::MAX {
                        new = p;
                        continue;
                    }
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while number[x] > number[y] {
                            x = idom[x];
                        }
                        while number[y] > number[x] {
                            y = idom[y];
                        }
                    }
                    new = x;
                }
                if idom[b] != new {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        idom.truncate(n);
        idom
    }

    /// What `v` is made of, written out: integer arithmetic down to the
    /// values it starts from, so that the same arithmetic of the same
    /// values made again in another block is the same text.
    fn shape(&self, v: V, depth: u32, out: &mut Vec<u64>) {
        if depth > 0
            && let V::Inst(i) = v
        {
            let ty = self.insts[i as usize].ty;
            match self.insts[i as usize].op {
                Op::Bin(op, a, b) if self.int_bits(ty).is_some() => {
                    out.push(1 << 40 | u64::from(ty.0) << 8 | op as u64);
                    self.shape(a, depth - 1, out);
                    self.shape(b, depth - 1, out);
                    return;
                }
                Op::Cast(op @ (Cast::Trunc | Cast::ZExt | Cast::SExt), a) => {
                    out.push(2 << 40 | u64::from(ty.0) << 8 | op as u64);
                    self.shape(a, depth - 1, out);
                    return;
                }
                _ => {}
            }
        }
        let (kind, n) = match v {
            V::Global(n) => (0u64, n),
            V::Func(n) => (1, n),
            V::Const(n) => (2, n),
            V::Inst(n) => (3, n),
        };
        out.push(3 << 40 | kind << 32 | u64::from(n));
    }

    /// [`MARKS`] (the module notes). Returns whether a mark was left out.
    pub(super) fn marks(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let tree = self.dominator_tree();
        let mut read = vec![false; self.insts.len()];
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(x) = v {
                        read[x as usize] = true;
                    }
                });
            }
        }
        // Whether instruction `i` is an atomic OR into one of the host's
        // bitmaps whose result nothing reads: the bitmap, and the word and
        // the bit as they are made ([`Self::shape`]).
        let mark = |m: &Self, i: u32| -> Option<Vec<u64>> {
            let Op::Call(f, args) = &m.insts[i as usize].op else { return None };
            let or = m.funcs[*f as usize].name.starts_with("dx.op.atomicBinOp")
                && args.len() == 7
                && m.int_k(args[2]).is_some_and(|k| k.1 == 2)
                && m.host_private(args[1]);
            if !or || read[i as usize] {
                return None;
            }
            let mut key = Vec::new();
            for &a in &args[1..] {
                m.shape(a, 6, &mut key);
            }
            Some(key)
        };
        // What an `and` holds of: itself and its terms, a level down.
        let terms = |m: &Self, c: V| -> Vec<V> {
            let mut out = vec![c];
            if let V::Inst(x) = c
                && let Op::Bin(Bin::And, a, b) = m.insts[x as usize].op
            {
                out.extend([a, b]);
            }
            out
        };
        // The marks set on every path to the block being walked: under no
        // condition, or whenever a condition (a value) held.
        type Set = (Option<V>, Vec<u64>);
        let mut set: HashMap<Set, u32> = HashMap::default();
        let mut changed = false;
        enum Step {
            Enter(usize),
            Leave(Vec<Set>),
        }
        let mut steps = vec![Step::Enter(0)];
        while let Some(step) = steps.pop() {
            let b = match step {
                Step::Enter(b) => b,
                Step::Leave(keys) => {
                    for k in keys {
                        match set.get_mut(&k) {
                            Some(n) if *n > 1 => *n -= 1,
                            _ => {
                                set.remove(&k);
                            }
                        }
                    }
                    continue;
                }
            };
            let mut added = Vec::new();
            // The block's own marks: set from there on, here and below.
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut kept = Vec::with_capacity(body.len());
            for i in body {
                if let Some(key) = mark(self, i) {
                    let k = (None, key);
                    if set.contains_key(&k) {
                        changed = true;
                        continue;
                    }
                    *set.entry(k.clone()).or_insert(0) += 1;
                    added.push(k);
                }
                kept.push(i);
            }
            self.blocks[b].body = kept;
            // The side a branch here alone leads to runs exactly when the
            // condition holds: a mark it sets is set whenever the condition
            // held, for every block below this one, and one of its marks
            // that was set whenever a term of the condition held is set.
            if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term
                && t != f
                && t != b
                && tree.preds[t][..] == [b]
            {
                let under = terms(self, c);
                let body = std::mem::take(&mut self.blocks[t].body);
                let mut kept = Vec::with_capacity(body.len());
                for i in body {
                    if let Some(key) = mark(self, i) {
                        let done = set.contains_key(&(None, key.clone()))
                            || under.iter().any(|&x| set.contains_key(&(Some(x), key.clone())));
                        if done {
                            changed = true;
                            continue;
                        }
                        let k = (Some(c), key);
                        *set.entry(k.clone()).or_insert(0) += 1;
                        added.push(k);
                    }
                    kept.push(i);
                }
                self.blocks[t].body = kept;
            }
            steps.push(Step::Leave(added));
            steps.extend(tree.children[b].iter().rev().map(|&c| Step::Enter(c)));
        }
        changed
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::super::{Attr, Bin, Module, Op, Term, V, pred};
    use super::super::check::{run, ssa};
    use super::super::{ALGEBRA, ALIGN, ALL, DEAD, FAR, FOLD, HOIST, MARKS, READONLY, REUSE, TABLES};
    use crate::emit::{MEMORY_SPACE, ROOT_CBV_SPACE, VIEW_STRIDES};

    /// `main` with an entry block, inputs (`dx.op.loadInput.i32`, a hash of
    /// its two numbers), a buffer read, store and atomic through handles,
    /// and handles of root views.
    pub(crate) struct Kit {
        pub(crate) m: Module,
        pub(crate) b: usize,
        input: V,
        pub(crate) load: V,
        pub(crate) store: V,
        atomic: V,
        texture: V,
        texture_store: V,
        made: u32,
    }

    pub(crate) fn kit() -> Kit {
        let mut m = Module::default();
        let (i32t, i8t, void) = (m.int(32), m.int(8), m.void());
        let handle = m.named_struct("dx.types.Handle", vec![i8t]);
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let input = m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
        let read = m.func_ty(i32t, vec![i32t, handle, i32t]);
        m.ptr(read);
        let load = m.function("dx.op.rawBufferLoad.i32", read, Some(Attr::ReadOnly), false);
        let texture = m.function("dx.op.textureLoad.i32", read, Some(Attr::ReadOnly), false);
        let write = m.func_ty(void, vec![i32t, handle, i32t, i32t]);
        m.ptr(write);
        let store = m.function("dx.op.rawBufferStore.i32", write, Some(Attr::NoUnwind), false);
        let texture_store = m.function("dx.op.textureStore.i32", write, Some(Attr::NoUnwind), false);
        let rmw = m.func_ty(i32t, vec![i32t, handle, i32t, i32t, i32t, i32t, i32t]);
        m.ptr(rmw);
        let atomic = m.function("dx.op.atomicBinOp.i32", rmw, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        Kit { m, b, input, load, store, atomic, texture, texture_store, made: 0 }
    }

    impl Kit {
        /// An input: a number the interpreter makes up.
        pub(crate) fn x(&mut self) -> V {
            self.made += 1;
            let (a, b) = (self.m.i32(self.made), self.m.i32(7));
            self.m.call(self.b, self.input, vec![a, b])
        }

        /// The handle of the root view `register` of `class` in `space`,
        /// made as `Shader` makes them.
        pub(crate) fn root(&mut self, register: u32, space: u32, class: u8) -> V {
            let (i32t, i8t, i1t) = (self.m.int(32), self.m.int(8), self.m.int(1));
            let handle = self.m.named_struct("dx.types.Handle", vec![i8t]);
            let bind_ty = self.m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
            let props_ty = self.m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
            let r = self.m.i32(register);
            let fields = [r, r, self.m.i32(space), self.m.i8(class)];
            let bind = self.m.aggregate(bind_ty, &fields);
            let fty = self.m.func_ty(handle, vec![i32t, bind_ty, i32t, i1t]);
            self.m.ptr(fty);
            let create = self.m.function("dx.op.createHandleFromBinding", fty, Some(Attr::ReadNone), false);
            let (op, no) = (self.m.i32(217), self.m.bool(false));
            let h = self.m.call(self.b, create, vec![op, bind, r, no]);
            let fty = self.m.func_ty(handle, vec![i32t, handle, props_ty]);
            self.m.ptr(fty);
            let annotate = self.m.function("dx.op.annotateHandle", fty, Some(Attr::ReadNone), false);
            let fields = [self.m.i32(11), self.m.i32(0)];
            let (op, props) = (self.m.i32(216), self.m.aggregate(props_ty, &fields));
            self.m.call(self.b, annotate, vec![op, h, props])
        }

        pub(crate) fn read(&mut self, block: usize, f: V, h: V, at: V) -> V {
            let op = self.m.i32(139);
            self.m.call(block, f, vec![op, h, at])
        }

        pub(crate) fn write(&mut self, block: usize, f: V, h: V, at: V, x: V) {
            let op = self.m.i32(140);
            self.m.call(block, f, vec![op, h, at, x]);
        }

        /// An atomic OR of `bit` into word `word` of `h`.
        fn mark(&mut self, block: usize, h: V, word: V, bit: V) -> V {
            let i32t = self.m.int(32);
            let (op, or, u) = (self.m.i32(78), self.m.i32(2), self.m.undef(i32t));
            self.m.call(block, self.atomic, vec![op, h, or, word, u, u, bit])
        }

        /// A buffer of the title's: root UAV `u3` of the root views' space.
        fn out(&mut self) -> V {
            self.root(3, ROOT_CBV_SPACE, 1)
        }
    }

    const SEEDS: std::ops::Range<u64> = 1..40;

    /// Runs `passes` over `m` and checks that it does what it did on
    /// made-up inputs and is in SSA form.
    pub(crate) fn same(m: &mut Module, passes: u32) {
        m.assume(passes);
        let want: Vec<_> = SEEDS.map(|s| run(m, s)).collect();
        assert!(want.iter().all(|w| w.0.last().is_some_and(|e| e.0 == "ret")), "{:?}", want[0]);
        m.optimise(passes);
        assert_eq!(ssa(m), Ok(()));
        let got: Vec<_> = SEEDS.map(|s| run(m, s)).collect();
        assert_eq!(got, want);
        let _ = m.write();
    }

    fn count(m: &Module, f: impl Fn(&Op) -> bool) -> usize {
        m.blocks.iter().flat_map(|b| &b.body).filter(|&&i| f(&m.insts[i as usize].op)).count()
    }

    pub(crate) fn calls(m: &Module, name: &str) -> usize {
        count(m, |op| matches!(op, Op::Call(f, _) if m.funcs[*f as usize].name == name))
    }

    /// Every identity of `ALGEBRA`, over constants at the edges of each,
    /// gives the numbers the instructions gave.
    #[test]
    fn the_identities_give_the_same_numbers() {
        let ks = [0u32, 1, 2, 5, 12, 16, 31, 52, 255, 256, 0xFFFF, 0x1_0000, 0xFFFF_0000, 0x8000_0000, !255, !0];
        let mut left = (0, 0);
        for (n, &k1) in ks.iter().enumerate() {
            let mut kit = kit();
            let (x, y, b) = (kit.x(), kit.x(), kit.b);
            let out = kit.out();
            let mut results = Vec::new();
            for &k2 in &ks[n % 3..] {
                let (c1, c2) = (kit.m.i32(k1), kit.m.i32(k2));
                let m = &mut kit.m;
                for op in [Bin::Add, Bin::Mul, Bin::And, Bin::Or, Bin::Xor] {
                    // Constants on either side, joined.
                    let inner = m.bin(b, op, x, c1);
                    results.push(m.bin(b, op, inner, c2));
                    let inner = m.bin(b, op, c1, x);
                    results.push(m.bin(b, op, c2, inner));
                }
                for op in [Bin::Shl, Bin::LShr, Bin::AShr] {
                    let (s1, s2) = (m.i32(k1 % 32), m.i32(k2 % 32));
                    let inner = m.bin(b, op, x, s1);
                    results.push(m.bin(b, op, inner, s2));
                    let zero = m.i32(0);
                    results.push(m.bin(b, op, zero, y));
                }
                // What a shift or a mask drops.
                for op in [Bin::Or, Bin::Xor, Bin::And] {
                    let s = m.i32(k2 % 32);
                    let inner = m.bin(b, op, x, c1);
                    results.push(m.bin(b, Bin::LShr, inner, s));
                    let inner = m.bin(b, op, c1, y);
                    results.push(m.bin(b, Bin::And, inner, c2));
                }
                // A masked value against a number.
                let masked = m.bin(b, Bin::And, x, c1);
                for p in [pred::IULT, pred::IULE, pred::IUGT, pred::IUGE] {
                    let c = m.cmp(b, p, masked, c2);
                    let turned = m.bool(true);
                    let not = m.bin(b, Bin::Xor, c, turned);
                    results.push(m.select(b, not, x, y));
                }
                // Equal whichever way round, and a value less itself.
                let (e1, e2) = (m.cmp(b, pred::EQ, x, y), m.cmp(b, pred::EQ, y, x));
                results.push(m.select(b, e1, c1, c2));
                results.push(m.select(b, e2, c1, c2));
                results.push(m.bin(b, Bin::Sub, x, x));
                results.push(m.bin(b, Bin::Xor, y, y));
            }
            for (at, r) in results.into_iter().enumerate() {
                let at = kit.m.i32(at as u32);
                kit.write(b, kit.store, out, at, r);
            }
            kit.m.terminate(b, Term::Ret);
            let before = kit.m.blocks[b].body.len();
            same(&mut kit.m, FOLD | REUSE | DEAD | ALGEBRA);
            left = (left.0 + before, left.1 + kit.m.blocks[b].body.len());
        }
        assert!(left.1 * 10 < left.0 * 7, "{} instructions of {} left", left.1, left.0);
    }

    /// The page table's arithmetic (after the community fork's test): the
    /// pages of `x | 52`, `x | 60` and `x & -256` are the page of `x`, and
    /// a masked byte is below 256.
    #[test]
    fn the_page_of_a_value_with_low_bits_set_is_the_values_page() {
        let mut kit = kit();
        let (x, b) = (kit.x(), kit.b);
        let out = kit.out();
        let m = &mut kit.m;
        let k = |m: &mut Module, v: u32| m.i32(v);
        let (k52, k60, k16, low, k255, k256, high, one) =
            (k(m, 52), k(m, 60), k(m, 16), k(m, !255), k(m, 255), k(m, 256), k(m, 0xFFFF_0000), k(m, 1));
        let (or52, or60, and) = (m.bin(b, Bin::Or, x, k52), m.bin(b, Bin::Or, x, k60), m.bin(b, Bin::And, x, low));
        let s1 = m.bin(b, Bin::LShr, or52, k16);
        let s2 = m.bin(b, Bin::LShr, or60, k16);
        let s3 = m.bin(b, Bin::LShr, and, k16);
        let m1 = m.bin(b, Bin::And, or52, high);
        let byte = m.bin(b, Bin::And, x, k255);
        let inside = m.cmp(b, pred::IULT, byte, k256);
        let sel = m.select(b, inside, s1, one);
        let sum = m.bin(b, Bin::Add, s2, s3);
        let sum = m.bin(b, Bin::Add, sum, m1);
        let sum = m.bin(b, Bin::Add, sum, sel);
        let zero = kit.m.i32(0);
        kit.write(b, kit.store, out, zero, sum);
        kit.m.terminate(b, Term::Ret);
        same(&mut kit.m, ALL);
        assert_eq!(count(&kit.m, |op| matches!(op, Op::Bin(Bin::LShr, ..))), 1);
        assert_eq!(count(&kit.m, |op| matches!(op, Op::Cmp(..))), 0);
    }

    /// What is known of a value's low bits, and what is not.
    #[test]
    fn low_bits_known_clear() {
        let mut kit = kit();
        let (x, y, b) = (kit.x(), kit.x(), kit.b);
        let m = &mut kit.m;
        let k = |m: &mut Module, v: u32| m.i32(v);
        let (k0, k48) = (k(m, 0), k(m, 48));
        assert_eq!((m.low_zeros(x), m.low_zeros(k0), m.low_zeros(k48)), (0, 32, 4));
        let (k6, k2, k64, k12, low) = (k(m, 6), k(m, 2), k(m, 64), k(m, 12), k(m, !255));
        let shifted = m.bin(b, Bin::Shl, x, k6);
        assert_eq!(m.low_zeros(shifted), 6);
        let masked = m.bin(b, Bin::And, y, low);
        assert_eq!(m.low_zeros(masked), 8);
        let sum = m.bin(b, Bin::Add, shifted, masked);
        assert_eq!(m.low_zeros(sum), 6);
        let with = m.bin(b, Bin::Or, sum, k12);
        assert_eq!(m.low_zeros(with), 2);
        let back = m.bin(b, Bin::LShr, shifted, k2);
        assert_eq!(m.low_zeros(back), 4);
        let times = m.bin(b, Bin::Mul, shifted, k64);
        assert_eq!(m.low_zeros(times), 12);
        let by_a_value = m.bin(b, Bin::Shl, x, y);
        assert_eq!(m.low_zeros(by_a_value), 0);
        let i64t = m.int(64);
        let wide = m.cast(b, super::Cast::ZExt, shifted, i64t);
        assert_eq!(m.low_zeros(wide), 6);
        let i32t = m.int(32);
        let narrow = m.cast(b, super::Cast::Trunc, wide, i32t);
        assert_eq!(m.low_zeros(narrow), 6);
        let yes = m.bool(true);
        let chosen = m.select(b, yes, shifted, masked);
        assert_eq!(m.low_zeros(chosen), 6);
        // A join: of what it joins, once it has its values; one that goes
        // round a loop adding 4 keeps no more than the 4's.
        let (head, end) = (m.new_block(), m.new_block());
        m.terminate(b, Term::Br(head));
        let join = m.phi(head, i32t);
        assert_eq!(m.low_zeros(join), 0);
        let k4 = m.i32(4);
        let next = m.bin(head, Bin::Add, join, k4);
        m.set_phi(join, vec![(shifted, b), (next, head)]);
        assert!(m.low_zeros(join) <= 2);
        let c = m.cmp(head, pred::EQ, next, k64);
        m.terminate(head, Term::CondBr(c, end, head));
        let twice = m.phi(end, i32t);
        m.set_phi(twice, vec![(shifted, head), (masked, head)]);
        assert_eq!(m.low_zeros(twice), 6);
        m.terminate(end, Term::Ret);
    }

    /// `ALIGN`: fields of an aligned record are `or`s of its address, no
    /// carry is worked out for them, and they share the record's page; a
    /// sum that is not known to stay below a carry stays a sum.
    #[test]
    fn sums_within_an_aligned_values_clear_bits_are_ors() {
        let mut kit = kit();
        let (x, y, hi, b) = (kit.x(), kit.x(), kit.x(), kit.b);
        let out = kit.out();
        let m = &mut kit.m;
        let i32t = m.int(32);
        let (k6, k16) = (m.i32(6), m.i32(16));
        let record = m.bin(b, Bin::Shl, x, k6);
        let mut results = Vec::new();
        // `add64`'s shape: the sum, its carry into the high dword, the page.
        let mut field = |m: &mut Module, base: V, k: u32| {
            let k = m.i32(k);
            let lo = m.bin(b, Bin::Add, base, k);
            let carry = m.cmp(b, pred::IULT, lo, base);
            let carry = m.cast(b, super::Cast::ZExt, carry, i32t);
            let hi = m.bin(b, Bin::Add, hi, carry);
            let page = m.bin(b, Bin::LShr, lo, k16);
            results.extend([lo, hi, page]);
        };
        for k in [12, 48, 63, 64, 76, 108, 0x1_0040] {
            field(m, record, k);
        }
        for k in [12, 64] {
            field(m, y, k);
        }
        for (at, r) in results.into_iter().enumerate() {
            let at = kit.m.i32(at as u32);
            kit.write(b, kit.store, out, at, r);
        }
        kit.m.terminate(b, Term::Ret);
        same(&mut kit.m, FOLD | REUSE | DEAD | ALGEBRA | ALIGN);
        // Of the record: 12, 48 and 63 carry nothing and are on its page;
        // 64 is a sum; 76 and 108 are on that sum's page; the last its own.
        // Of the unaligned value: two sums, two carries, two pages.
        let m = &kit.m;
        assert_eq!(count(m, |op| matches!(op, Op::Cmp(..))), 2 + 2);
        assert_eq!(count(m, |op| matches!(op, Op::Bin(Bin::LShr, ..))), 3 + 2);
        assert_eq!(count(m, |op| matches!(op, Op::Bin(Bin::Or, ..))), 5);
    }

    /// `TABLES`: a place of a host table read again gives the first read,
    /// across blocks and across marks in the host's bitmaps; a title buffer
    /// does not while the program stores to one, nor does a host bitmap.
    #[test]
    fn a_host_table_reads_the_same_across_blocks() {
        for (stores, passes, left) in [
            (true, FOLD | REUSE | DEAD, [2, 2, 2, 2]),
            (true, FOLD | REUSE | DEAD | TABLES, [1, 1, 2, 2]),
            (true, FOLD | REUSE | DEAD | TABLES | READONLY, [1, 1, 2, 2]),
            (false, FOLD | REUSE | DEAD | READONLY, [1, 1, 1, 2]),
            (false, ALL, [1, 1, 1, 2]),
            (false, ALL & !REUSE, [2, 2, 2, 2]),
        ] {
            let mut kit = kit();
            let (x, b) = (kit.x(), kit.b);
            let handles = [
                kit.root(0, MEMORY_SPACE, 0),
                kit.root(u32::from(VIEW_STRIDES), ROOT_CBV_SPACE, 0),
                kit.root(4, ROOT_CBV_SPACE, 0),
                kit.root(0, MEMORY_SPACE, 1),
            ];
            let (bitmap, out) = (handles[3], kit.out());
            let first: Vec<V> = handles.iter().map(|&h| kit.read(b, kit.load, h, x)).collect();
            let (zero, one) = (kit.m.i32(0), kit.m.i32(1));
            kit.mark(b, bitmap, zero, one);
            let next = kit.m.new_block();
            kit.m.terminate(b, Term::Br(next));
            let mut sum = zero;
            for (&h, &f) in handles.iter().zip(&first) {
                let again = kit.read(next, kit.load, h, x);
                let both = kit.m.bin(next, Bin::Mul, f, again);
                sum = kit.m.bin(next, Bin::Add, sum, both);
            }
            // The result leaves through a texture, or a title buffer.
            let f = if stores { kit.store } else { kit.texture_store };
            kit.write(next, f, out, zero, sum);
            kit.m.terminate(next, Term::Ret);
            same(&mut kit.m, passes);
            let m = &kit.m;
            let reads: Vec<usize> = handles
                .iter()
                .map(|&h| count(m, |op| matches!(op, Op::Call(_, a) if a.get(1) == Some(&h) && a.len() == 3)))
                .collect();
            assert_eq!(reads, left, "stores {stores}, passes {passes}");
        }
    }

    /// Without `FAR` a table read is reused only within `REACH` blocks of
    /// the read and in its loop; past that the place is read again, and
    /// that read serves the ones near it.
    #[test]
    fn a_read_is_reused_only_near_where_it_was_made() {
        for (passes, loops, left) in [
            (FOLD | REUSE | DEAD | TABLES | FAR, false, 1),
            (FOLD | REUSE | DEAD | TABLES, false, 2),
            // In the loop, and after it again: neither is in the loop of the other.
            (FOLD | REUSE | DEAD | TABLES, true, 4),
        ] {
            let mut kit = kit();
            let (x, b) = (kit.x(), kit.b);
            let (table, out) = (kit.root(0, MEMORY_SPACE, 0), kit.out());
            let i32t = kit.m.int(32);
            let mut cur = b;
            let mut sum = kit.m.i32(0);
            let (zero, one, k5) = (kit.m.i32(0), kit.m.i32(1), kit.m.i32(5));
            // A read of one place in every block of a chain twice as long
            // as the reach; with `loops`, the last of them in a loop.
            let n = 2 * super::REACH;
            for k in 0..n {
                let r = kit.read(cur, kit.load, table, x);
                sum = kit.m.bin(cur, Bin::Add, sum, r);
                let next = kit.m.new_block();
                if loops && k + 2 == n {
                    // cur -> head (reads, counts) -> head | next
                    let head = next;
                    let after = kit.m.new_block();
                    kit.m.terminate(cur, Term::Br(head));
                    let round = kit.m.phi(head, i32t);
                    let r = kit.read(head, kit.load, table, x);
                    let step = kit.m.bin(head, Bin::Add, round, one);
                    kit.m.set_phi(round, vec![(zero, cur), (step, head)]);
                    kit.write(head, kit.store, out, step, r);
                    let more = kit.m.cmp(head, pred::IULT, step, k5);
                    kit.m.terminate(head, Term::CondBr(more, head, after));
                    cur = after;
                    continue;
                }
                kit.m.terminate(cur, Term::Br(next));
                cur = next;
            }
            kit.write(cur, kit.store, out, zero, sum);
            kit.m.terminate(cur, Term::Ret);
            same(&mut kit.m, passes);
            assert_eq!(calls(&kit.m, "dx.op.rawBufferLoad.i32"), left, "passes {passes}, loops {loops}");
        }
    }

    /// `READONLY`: texture reads at a stated level are one while the
    /// program writes no texture, whatever it stores to buffers.
    #[test]
    fn a_texture_reads_the_same_while_none_is_written() {
        for (texture_stores, left) in [(false, 1), (true, 2)] {
            let mut kit = kit();
            let (x, b) = (kit.x(), kit.b);
            let (t, out) = (kit.root(5, ROOT_CBV_SPACE, 0), kit.out());
            let first = kit.read(b, kit.texture, t, x);
            let next = kit.m.new_block();
            kit.m.terminate(b, Term::Br(next));
            let zero = kit.m.i32(0);
            kit.write(next, kit.store, out, zero, first);
            let again = kit.read(next, kit.texture, t, x);
            let f = if texture_stores { kit.texture_store } else { kit.store };
            kit.write(next, f, out, zero, again);
            kit.m.terminate(next, Term::Ret);
            same(&mut kit.m, ALL);
            assert_eq!(calls(&kit.m, "dx.op.textureLoad.i32"), left);
        }
    }

    /// `HOIST`: what a loop makes of values from before it, in a block
    /// every round runs, is made before the loop; nothing else moves.
    #[test]
    fn values_a_loop_makes_of_values_from_before_it_leave_it() {
        for early_exit in [false, true] {
            let mut kit = kit();
            let (x, y, b) = (kit.x(), kit.x(), kit.b);
            let (table, out) = (kit.root(0, MEMORY_SPACE, 0), kit.out());
            let m = &mut kit.m;
            let i32t = m.int(32);
            let (head, guarded, rest, latch, exit) = (m.new_block(), m.new_block(), m.new_block(), m.new_block(), m.new_block());
            m.terminate(b, Term::Br(head));
            let round = m.phi(head, i32t);
            let (zero, one, k3, k5) = (m.i32(0), m.i32(1), m.i32(3), m.i32(5));
            // In the header: fixed arithmetic, and a table read of it.
            let fixed = m.bin(head, Bin::Mul, x, k3);
            let in_head = kit.read(head, kit.load, table, fixed);
            let m = &mut kit.m;
            // What changes each round stays.
            let moving = m.bin(head, Bin::Add, round, in_head);
            let odd = m.bin(head, Bin::And, round, one);
            let odd = m.cmp(head, pred::NE, odd, zero);
            // The side of a branch: a fixed read stays behind its branch.
            m.terminate(head, Term::CondBr(odd, guarded, if early_exit { exit } else { rest }));
            let behind = kit.read(guarded, kit.load, table, y);
            kit.write(guarded, kit.store, out, one, behind);
            kit.m.terminate(guarded, Term::Br(rest));
            // After the branch's two sides meet: run every round, unless
            // the loop can end before it.
            let after = kit.m.bin(rest, Bin::Xor, y, k5);
            let after = kit.read(rest, kit.load, table, after);
            let title = kit.read(rest, kit.load, out, fixed);
            let m = &mut kit.m;
            let sum = m.bin(rest, Bin::Add, moving, after);
            let sum = m.bin(rest, Bin::Add, sum, title);
            kit.write(rest, kit.store, out, zero, sum);
            let m = &mut kit.m;
            m.terminate(rest, Term::Br(latch));
            let next = m.bin(latch, Bin::Add, round, one);
            m.set_phi(round, vec![(zero, b), (next, latch)]);
            let more = m.cmp(latch, pred::IULT, next, k5);
            m.terminate(latch, Term::CondBr(more, head, exit));
            m.terminate(exit, Term::Ret);
            same(&mut kit.m, FOLD | REUSE | DEAD | TABLES | HOIST);
            let m = &kit.m;
            let at = |v: V| {
                let V::Inst(i) = v else { unreachable!() };
                m.blocks.iter().position(|blk| blk.body.contains(&i)).expect("kept")
            };
            assert_eq!((at(fixed), at(in_head)), (b, b), "the header's leave");
            assert_eq!((at(moving), at(behind)), (head, guarded), "a round's own and a branch's stay");
            assert_eq!(at(after), if early_exit { rest } else { b }, "early exit {early_exit}");
            assert_eq!(at(title), rest, "a title buffer the program stores to is read each round");
        }
    }

    /// `MARKS`: the same bit of a host bitmap set again under the same
    /// condition (or a narrower one, or under none after one set under
    /// none) is not set again; anything else is.
    #[test]
    fn a_mark_set_is_not_set_again() {
        // (the second mark's condition, word, bit; in a title buffer; its
        // result read) -> marks left.
        for (case, left) in [("same", 1), ("narrower", 1), ("other condition", 2), ("other bit", 2), ("title buffer", 2), ("read", 2), ("first under none", 1), ("second under none", 2)] {
            let mut kit = kit();
            let (n, c1, c2, b) = (kit.x(), kit.x(), kit.x(), kit.b);
            let (bitmap, out) = (kit.root(0, MEMORY_SPACE, 1), kit.out());
            let m = &mut kit.m;
            let (zero, one, k5, k31) = (m.i32(0), m.i32(1), m.i32(5), m.i32(31));
            let (c1, c2) = (m.cmp(b, pred::NE, c1, zero), m.cmp(b, pred::NE, c2, zero));
            let both = m.bin(b, Bin::And, c2, c1);
            let (t1, j1, t2, j2) = (m.new_block(), m.new_block(), m.new_block(), m.new_block());
            // The word and the bit, made again in each guarded block.
            let place = |m: &mut Module, block: usize, n: V| {
                let word = m.bin(block, Bin::LShr, n, k5);
                let bit = m.bin(block, Bin::And, n, k31);
                (word, m.bin(block, Bin::Shl, one, bit))
            };
            let h = if case == "title buffer" { out } else { bitmap };
            let first_block = if case == "first under none" { b } else { t1 };
            let (word, bit) = place(m, first_block, n);
            kit.mark(first_block, h, word, bit);
            let m = &mut kit.m;
            m.terminate(b, Term::CondBr(c1, t1, j1));
            m.terminate(t1, Term::Br(j1));
            let other = m.bin(j1, Bin::Add, n, one);
            let second_block = if case == "second under none" { j1 } else { t2 };
            let (word, bit) = place(m, second_block, if case == "other bit" { other } else { n });
            let again = kit.mark(second_block, h, word, bit);
            if case == "read" {
                kit.write(t2, kit.store, out, zero, again);
            }
            let m = &mut kit.m;
            let c = match case {
                "narrower" => both,
                "other condition" => c2,
                _ => c1,
            };
            m.terminate(j1, Term::CondBr(c, t2, j2));
            m.terminate(t2, Term::Br(j2));
            m.terminate(j2, Term::Ret);
            // The interpreter lists every effect: a mark left out is one
            // less, so the runs are compared without the passes' marks.
            kit.m.assume(ALL);
            let effects = |m: &Module| -> Vec<_> {
                SEEDS.map(|s| run(m, s).0.into_iter().filter(|e| e.0 != "dx.op.atomicBinOp.i32").collect::<Vec<_>>()).collect()
            };
            let want = effects(&kit.m);
            kit.m.optimise(ALL & !MARKS);
            assert_eq!(calls(&kit.m, "dx.op.atomicBinOp.i32"), 2, "{case}: without the pass");
            kit.m.optimise(ALL);
            assert_eq!(ssa(&kit.m), Ok(()));
            assert_eq!(effects(&kit.m), want, "{case}");
            assert_eq!(calls(&kit.m, "dx.op.atomicBinOp.i32"), left, "{case}");
        }
    }
}
