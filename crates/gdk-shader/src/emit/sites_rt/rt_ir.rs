//! mac (`MACBOX_METAL_RT_NATIVE`, `crate::emit::sites_rt`): an IR
//! instruction made from one machine instruction, and a program put back
//! into SSA form after its blocks were edited. A child of [`crate::ir`]
//! for its private parts (the effects table, liveness, phi clean-up);
//! after the community fork's additions to `ir.rs`.

use super::{
    Block, Exit, Inst, Phi, Program, REGS, Reg, Value, effects, index, liveness, lookup, members, remove_trivial_phis_steps,
    split_irreducible,
};
use crate::ShaderError;
use crate::gfx10::Instruction;

/// The value of a read or write not yet renamed.
pub(crate) const NONE: Value = super::NONE;

/// The IR instruction of `machine`, as [`super::build`] makes it (values
/// unset); `None` if the IR drops it.
pub(crate) fn inst_of(
    machine: Instruction,
    wave64: bool,
    vgprs: u16,
) -> Result<Option<Inst>, ShaderError> {
    let lanes = 1 + u8::from(wave64);
    let name = machine.name().ok_or(ShaderError::Unsupported {
        offset: machine.offset,
        what: "unknown opcode",
    })?;
    let fields = machine.fields(wave64);
    let Some((mut reads, writes)) = effects(&machine, &fields, name, lanes, vgprs, None)? else {
        return Ok(None);
    };
    for (w, _) in writes.iter().filter(|(w, _)| matches!(w, Reg::V(_))) {
        if !reads.iter().any(|(r, _)| r == w) {
            reads.push((*w, NONE));
        }
    }
    Ok(Some(Inst {
        machine,
        fields,
        reads,
        writes,
    }))
}


/// `p` with its blocks changed by `edit` (`crate::emit::sites_rt`), in SSA form anew.
pub(crate) fn rebuilt(
    p: &Program,
    edit: impl FnOnce(&mut Vec<Block>) -> Result<(), &'static str>,
) -> Result<Program, ShaderError> {
    let mut blocks = p.blocks.clone();
    for block in &mut blocks {
        block.phis.clear();
    }
    edit(&mut blocks).map_err(|what| ShaderError::Unsupported { offset: 0, what })?;
    let n = blocks.len();
    for b in &mut blocks {
        b.preds.clear();
    }
    for i in 0..n {
        let targets: [Option<usize>; 2] = match blocks[i].exit {
            Exit::Jump(t) => [Some(t), None],
            Exit::Branch { taken, not_taken, .. } => [Some(taken), Some(not_taken)],
            Exit::End | Exit::Indirect => [None, None],
        };
        for t in targets.into_iter().flatten() {
            if t < n && !blocks[t].preds.contains(&i) {
                blocks[t].preds.push(i);
            }
        }
    }
    split_irreducible(&mut blocks)?;
    let order: Vec<usize> = (0..blocks.len()).collect();
    let (live_in, live_out) = liveness(&blocks, &order);
    let mut values = 0u32;
    let mut new_value = || {
        let v = Value(values);
        values += 1;
        v
    };
    let mut inputs = Vec::new();
    let mut outs: Vec<Vec<(Reg, Value)>> = vec![Vec::new(); blocks.len()];
    for (b, block) in blocks.iter_mut().enumerate() {
        let mut current = [NONE; REGS];
        for reg in members(&live_in[b]) {
            let v = new_value();
            current[index(reg)] = v;
            if b == 0 {
                inputs.push((reg, v));
            } else {
                block.phis.push(Phi {
                    reg,
                    value: v,
                    args: Vec::new(),
                });
            }
        }
        for inst in &mut block.insts {
            for (reg, v) in &mut inst.reads {
                *v = current[index(*reg)];
            }
            for (reg, v) in &mut inst.writes {
                *v = new_value();
                current[index(*reg)] = *v;
            }
        }
        outs[b] = members(&live_out[b])
            .map(|reg| (reg, current[index(reg)]))
            .collect();
    }
    for block in &mut blocks {
        for phi in &mut block.phis {
            phi.args = block
                .preds
                .iter()
                .map(|&pred| lookup(&outs[pred], phi.reg))
                .collect();
        }
    }
    remove_trivial_phis_steps(&mut blocks, values);
    Ok(Program {
        wave64: p.wave64,
        blocks,
        inputs,
        thread_counts: p.thread_counts,
    })
}
