//! Mac (MSL backend): the module's control flow as structured statements.
//!
//! The blocks reached from the entry (through [`Module::term`]) in reverse
//! postorder, their dominators, loop headers (targets of back edges, which
//! must dominate their sources: a reducible graph) and merge nodes (two or
//! more forward edges in). Statements are laid out as in Ramsey's "Beyond
//! Relooper" (ICFP 2022): each block's code is followed by the code of the
//! blocks it immediately dominates that are merge nodes, each in a block
//! statement that edges to it leave; a loop header's code is a loop that
//! edges back to it continue. MSL has no labelled `break` or `continue`, so
//! a jump past the innermost breakable statement sets a jump code and
//! breaks; each breakable statement it passes hands it on at its end.

use super::super::{Module, Term, successors};

pub(super) struct Cfg {
    /// Blocks reached from the entry, in reverse postorder.
    pub order: Vec<usize>,
    /// Per block: its place in `order` (`usize::MAX`: not reached).
    pub rpo: Vec<usize>,
    /// Per block: whether some edge goes back to it.
    pub header: Vec<bool>,
    /// Per block: two or more forward edges come in.
    pub merge: Vec<bool>,
    /// Per block: the blocks it immediately dominates, in reverse postorder.
    pub children: Vec<Vec<usize>>,
}

impl Cfg {
    pub fn new(m: &Module) -> Result<Cfg, String> {
        let n = m.blocks.len();
        let succ = |b: usize| successors(m.term(b));
        // Reverse postorder from the entry.
        let mut seen = vec![false; n];
        let mut post = Vec::with_capacity(n);
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succ(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let order = post;
        let mut rpo = vec![usize::MAX; n];
        for (i, &b) in order.iter().enumerate() {
            rpo[b] = i;
        }
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
        for &b in &order {
            for &s in succ(b).iter() {
                preds[s].push(b);
            }
        }
        // Dominators (Cooper, Harvey and Kennedy).
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let intersect = |idom: &[usize], mut a: usize, mut b: usize| {
            while a != b {
                while rpo[a] > rpo[b] {
                    a = idom[a];
                }
                while rpo[b] > rpo[a] {
                    b = idom[b];
                }
            }
            a
        };
        let mut changed = true;
        while changed {
            changed = false;
            for &b in order.iter().skip(1) {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    new = if new == usize::MAX { p } else { intersect(&idom, p, new) };
                }
                if new != idom[b] {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        let dominates = |a: usize, mut b: usize| loop {
            if a == b {
                return true;
            }
            if b == 0 {
                return false;
            }
            b = idom[b];
        };
        let mut header = vec![false; n];
        let mut forward_in = vec![0u32; n];
        for &b in &order {
            for &s in succ(b).iter() {
                if rpo[s] <= rpo[b] {
                    if !dominates(s, b) {
                        return Err("irreducible control flow".into());
                    }
                    header[s] = true;
                } else {
                    forward_in[s] += 1;
                }
            }
        }
        let merge = forward_in.iter().map(|&k| k >= 2).collect();
        let mut children = vec![Vec::new(); n];
        for &b in order.iter().skip(1) {
            children[idom[b]].push(b);
        }
        Ok(Cfg { order, rpo, header, merge, children })
    }

    pub fn back(&self, from: usize, to: usize) -> bool {
        self.rpo[to] <= self.rpo[from]
    }
}

/// What control does at the end of a statement list when it runs off it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Fall {
    /// Goes on with this block (the end of a block statement it follows).
    To(usize),
    /// Goes round the loop headed by this block.
    Round(usize),
    /// Leaves the program.
    Out,
}

/// An enclosing statement.
#[derive(Clone, Copy, Debug)]
pub(super) enum Frame {
    /// `while (true)` round the loop headed by the block; its id.
    Loop(usize, u32),
    /// A block statement the block follows; its id.
    Block(usize, u32),
    /// An `if`.
    If,
}

pub(super) fn term(m: &Module, b: usize) -> Term {
    m.term(b).unwrap_or(Term::Ret)
}
