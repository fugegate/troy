//! Where group barriers can go when the host splits a compute group into
//! waves the console's lockstep did not have: the blocks every lane of the
//! group runs together ([`in_step`]), and the barriers a group that is one
//! console wave needs between its lanes' LDS accesses
//! ([`split_wave_barriers`]).

use super::*;

/// Where a compute group that is one console wave needs group barriers
/// when the host splits it into narrower waves: (block, instruction) to
/// sync before, instruction index = the block's length for its end.
///
/// The console runs such a group in lockstep, so its compiler leaves out
/// the barriers between one lane's LDS access and another's. Here a read
/// (or atomic) of LDS that a write or atomic may have changed since the last
/// barrier gets one before it, and so does a write (or atomic) after a read
/// or atomic since then, so that it cannot overwrite what another lane has
/// yet to read. (A write after a write, which the console orders too, gets
/// none.) Barriers need every lane of the group, so they go only in blocks
/// every lane runs together, the same number of times ([`in_step`]): once,
/// or in a loop on a count every host wave computes alike. Such a block that
/// leads into code only some lanes run syncs at its end where that code
/// could otherwise read a write, or overwrite a read, made before it.
///
/// `None`: a read in divergent code may see a write made in divergent code
/// since the last barrier. A write in divergent code after a read there gets
/// no barrier, as before.
pub(crate) fn split_wave_barriers(p: &Program, st: &Structured) -> Option<Set<(usize, usize)>> {
    split_wave_barriers_in(p, &in_step(p, st), false)
}

/// [`split_wave_barriers`] with the blocks barriers may go in given
/// (`step`: every thread of the group that runs on runs them as often as
/// every other, [`super::lds_rounds`]); `strict`: also `None` where a write
/// in divergent code may overwrite what a read there has yet to see.
pub(crate) fn split_wave_barriers_in(
    p: &Program,
    step: &[bool],
    strict: bool,
) -> Option<Set<(usize, usize)>> {
    /// LDS accesses since the last barrier.
    #[derive(Clone, Copy, Default, PartialEq)]
    struct Since {
        read: bool,
        written: bool,
    }
    impl Since {
        fn or(self, o: Since) -> Since {
            Since {
                read: self.read || o.read,
                written: self.written || o.written,
            }
        }
    }
    // (reads, writes) of an LDS access; an atomic does both.
    let access = |inst: &Inst| {
        let name = inst.name();
        if !matches!(inst.fields, Fields::Ds { .. })
            || name.starts_with("ds_swizzle")
            || name.contains("permute")
        {
            return None;
        }
        Some((
            !name.starts_with("ds_write"),
            !name.starts_with("ds_read"),
        ))
    };
    let n = p.blocks.len();
    let succ = |b: usize| p.blocks[b].exit.successors();
    let divergent_writes = (0..n).any(|b| {
        !step[b]
            && p.blocks[b]
                .insts
                .iter()
                .any(|i| access(i).is_some_and(|(_, w)| w))
    });
    let order = crate::ir::reverse_postorder(&p.blocks);
    let mut out = vec![Since::default(); n];
    loop {
        let mut at = Set::default();
        let mut changed = false;
        for &b in &order {
            let mut since = p.blocks[b]
                .preds
                .iter()
                .fold(Since::default(), |a, &q| a.or(out[q]));
            for (i, inst) in p.blocks[b].insts.iter().enumerate() {
                if inst.name() == "s_barrier" {
                    since = Since::default();
                }
                let Some((reads, writes)) = access(inst) else {
                    continue;
                };
                // A read of what another lane may have written; a write over
                // what another lane may have yet to read.
                let stale = reads && since.written;
                let early = writes && since.read;
                if stale || early {
                    if step[b] {
                        at.insert((b, i));
                        since = Since::default();
                    } else if stale || strict {
                        return None;
                    }
                }
                since = since.or(Since {
                    read: reads,
                    written: writes,
                });
            }
            if step[b]
                && succ(b).iter().any(|&s| !step[s])
                && (since.written || since.read && divergent_writes)
            {
                at.insert((b, p.blocks[b].insts.len()));
                since = Since::default();
            }
            // What reaches a block only grows, so this ends; barriers placed
            // for more than reaches it are still right.
            let since = out[b].or(since);
            changed |= std::mem::replace(&mut out[b], since) != since;
        }
        if !changed {
            return Some(at);
        }
    }
}

/// Per block, whether every lane of the group runs it together, the same
/// number of times, however the host splits the group into waves, so that a
/// group barrier can go there: outside the region of every branch whose
/// condition may differ between waves ([`halves::branch_regions`]). That is
/// a per-lane branch, or one on a scalar not computed alike in every wave.
/// Every block each lane runs once ([`once_per_lane`]) is one; so is a loop
/// whose count every wave computes alike, from the group's inputs,
/// constants and scalar loads through scalar code (not from lane masks,
/// other lanes' values or hardware state). Such a scalar is the same in
/// every console wave of the group too.
///
/// Scalars are assumed alike until shown otherwise (a loop counter needs
/// itself), and the regions and the scalars are narrowed together to a
/// fixed point. With an indirect branch, the blocks each lane runs once.
pub(crate) fn in_step(p: &Program, st: &Structured) -> Vec<bool> {
    let Some(regions) = halves::branch_regions(st) else {
        return once_per_lane(p);
    };
    let n = p.blocks.len();
    let scalar = |r: Reg| matches!(r, Reg::S(_) | Reg::Scc);
    // Not EXEC or VCC: lane masks.
    let mask = |r: Reg| matches!(r, Reg::S(k) if [EXEC, EXEC + 1, VCC, VCC + 1].contains(&k));
    // Scalar writes no host wave can compute alike: other lanes' values,
    // hardware state, atomics, coherent loads (the group may write them).
    let own = |inst: &Inst| {
        let name = inst.name();
        match &inst.fields {
            Fields::Sop { .. } => {
                name.starts_with("s_getreg")
                    || name.starts_with("s_sendmsg")
                    || name.contains("waveid")
            }
            Fields::Smem { cache, .. } => {
                !(name.starts_with("s_load") || name.starts_with("s_buffer_load")) || cache.glc
            }
            _ => true,
        }
    };
    let mut alike: Set<Value> = p
        .inputs
        .iter()
        .filter(|(r, _)| scalar(*r))
        .map(|(_, v)| *v)
        .chain(p.blocks.iter().flat_map(|b| {
            b.phis
                .iter()
                .filter(|f| scalar(f.reg))
                .map(|f| f.value)
                .chain(
                    b.insts
                        .iter()
                        .flat_map(|i| i.writes.iter().filter(|w| scalar(w.0)).map(|w| w.1)),
                )
        }))
        .collect();
    loop {
        let mut step = vec![true; n];
        for (d, region) in &regions {
            let LaneExit::Branch { when, .. } = st.exits[*d] else {
                continue;
            };
            let together = st
                .bools
                .support(when)
                .iter()
                .all(|a| matches!(a, Atom::Uniform(v) if alike.contains(v)));
            if !together {
                for (b, &r) in region.iter().enumerate() {
                    step[b] &= !r;
                }
            }
        }
        let mut next: Set<Value> = p
            .inputs
            .iter()
            .filter(|(r, _)| scalar(*r))
            .map(|(_, v)| *v)
            .collect();
        for (b, block) in p.blocks.iter().enumerate() {
            // Every host wave enters by the same edge.
            let entered = step[b] && block.preds.iter().all(|&q| step[q]);
            for phi in &block.phis {
                if scalar(phi.reg) && entered && phi.args.iter().all(|a| alike.contains(a)) {
                    next.insert(phi.value);
                }
            }
            for inst in &block.insts {
                let from = inst
                    .reads
                    .iter()
                    .all(|&(r, v)| scalar(r) && !mask(r) && alike.contains(&v));
                if from && !own(inst) {
                    next.extend(inst.writes.iter().filter(|w| scalar(w.0)).map(|w| w.1));
                }
            }
        }
        if next.len() == alike.len() {
            return step;
        }
        alike = next;
    }
}

/// Per block, whether each lane of the group runs it exactly once: no cycle
/// passes through it, and every path from the entry to an end does. A group
/// barrier needs every lane of the group, so it can go only in these.
pub(crate) fn once_per_lane(p: &Program) -> Vec<bool> {
    let n = p.blocks.len();
    let succ = |b: usize| p.blocks[b].exit.successors();
    // Blocks reachable from `from`'s successors (or from `from` itself when
    // `start`), never entering `avoid`.
    let reach = |from: usize, start: bool, avoid: Option<usize>| {
        let mut seen = vec![false; n];
        let mut stack = if start { vec![from] } else { succ(from) };
        while let Some(b) = stack.pop() {
            if Some(b) == avoid || std::mem::replace(&mut seen[b], true) {
                continue;
            }
            stack.extend(succ(b));
        }
        seen
    };
    (0..n)
        .map(|b| {
            let ends_around = b != 0
                && reach(0, true, Some(b))
                    .iter()
                    .enumerate()
                    .any(|(q, &r)| r && succ(q).is_empty());
            !reach(b, false, None)[b] && !ends_around
        })
        .collect()
}

/// Mac (`clean::FENCES`; after the community fork's 76fe144): the
/// `s_barrier` and `s_waitcnt_vscnt` instructions (block, instruction) that
/// need the UAV fence of `dx.op.barrier` (bit 2) in a program that writes
/// UAVs. The fence makes the UAV writes made before it seen by the memory
/// accesses after it. Every lane of a group runs this one program, so a
/// barrier that no UAV write (a store or an atomic through an image, a
/// buffer or an address) comes before on any path, or that no memory
/// access follows on any path, has nothing to make seen: a group barrier
/// there still syncs the group and fences its shared memory, and a wait
/// there is nothing. `device_sync`: the program synchronizes with other
/// groups through device memory, and every one of them fences.
pub(super) fn uav_fence_sites(p: &Program, device_sync: bool) -> Set<(usize, usize)> {
    let is_sync = |inst: &Inst| {
        matches!(inst.fields, Fields::Sopp { .. }) && inst.name() == "s_barrier"
            || matches!(inst.fields, Fields::Sop { .. }) && inst.name() == "s_waitcnt_vscnt"
    };
    let is_write = |inst: &Inst| {
        matches!(inst.fields, Fields::Image { .. } | Fields::Buffer { .. } | Fields::Flat { .. })
            && (inst.name().contains("store") || inst.name().contains("atomic"))
    };
    let is_access = |inst: &Inst| {
        matches!(inst.fields, Fields::Image { .. } | Fields::Buffer { .. } | Fields::Flat { .. } | Fields::Smem { .. })
    };
    let n = p.blocks.len();
    // Whether a write may have run before each block, and an access may
    // run after it: to a fixed point over the edges, loops included.
    let wrote: Vec<bool> = p.blocks.iter().map(|b| b.insts.iter().any(is_write)).collect();
    let accesses: Vec<bool> = p.blocks.iter().map(|b| b.insts.iter().any(is_access)).collect();
    let (mut written_in, mut access_out) = (vec![false; n], vec![false; n]);
    let mut changed = true;
    while changed {
        changed = false;
        for b in 0..n {
            let before = p.blocks[b].preds.iter().any(|&q| written_in[q] || wrote[q]);
            let after = p.blocks[b].exit.successors().into_iter().any(|s| access_out[s] || accesses[s]);
            changed |= before && !written_in[b] || after && !access_out[b];
            written_in[b] |= before;
            access_out[b] |= after;
        }
    }
    let mut sites = Set::default();
    for (b, block) in p.blocks.iter().enumerate() {
        let mut written = written_in[b];
        for (i, inst) in block.insts.iter().enumerate() {
            let follows = || access_out[b] || block.insts[i + 1..].iter().any(is_access);
            if is_sync(inst) && (device_sync || written && follows()) {
                sites.insert((b, i));
            }
            written |= is_write(inst);
        }
    }
    sites
}
