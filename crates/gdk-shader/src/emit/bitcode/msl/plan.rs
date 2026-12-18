//! Mac, tests only: the heap views a compute module reads and writes, for
//! the exactness rig (`emit::msl_tests`): each view's heap index worked out
//! with every user-data dword 0, and its annotation.

use super::super::{Bin, Cast, Const, Module, Op, V};

/// One heap handle: its index (`None` if it depends on more than user
/// data), whether it is a sampler, and its annotation.
pub(crate) type HeapUse = (Option<u32>, bool, (u32, u32));

pub(crate) fn heap_uses(m: &Module) -> Vec<HeapUse> {
    let live = m.live();
    let mut out = Vec::new();
    for (i, inst) in m.insts.iter().enumerate() {
        if !live[i] {
            continue;
        }
        let Op::Call(f, args) = &inst.op else { continue };
        if !m.funcs[*f as usize].name.starts_with("dx.op.annotateHandle") {
            continue;
        }
        let V::Inst(h) = args[1] else { continue };
        let Op::Call(g, hargs) = &m.insts[h as usize].op else { continue };
        if !m.funcs[*g as usize].name.starts_with("dx.op.createHandleFromHeap") {
            continue;
        }
        let props = match args[2] {
            V::Const(c) => match &m.consts[c as usize].1 {
                Const::Aggregate(f) => (
                    m.int_value(V::Const(f[0])).unwrap_or(0) as u32,
                    m.int_value(V::Const(f[1])).unwrap_or(0) as u32,
                ),
                _ => (0, 0),
            },
            _ => (0, 0),
        };
        let sampler = m.int_value(hargs[2]).unwrap_or(0) != 0;
        out.push((ev(m, hargs[1], 0).map(|x| x as u32), sampler, props));
    }
    out
}

fn ev(m: &Module, v: V, depth: u32) -> Option<u64> {
    if depth > 200 {
        return None;
    }
    let bits = |v: V| match &m.types[m.type_of(v).0 as usize] {
        super::super::TypeDef::Int(b) => *b,
        _ => 32,
    };
    let mask = |x: u64, b: u32| if b >= 64 { x } else { x & ((1u64 << b) - 1) };
    match v {
        V::Const(_) => m.int_value(v).map(|x| mask(x as u64, bits(v))),
        V::Inst(i) => {
            let b = bits(v);
            match &m.insts[i as usize].op {
                Op::Bin(op, x, y) => {
                    let (x, y) = (ev(m, *x, depth + 1)?, ev(m, *y, depth + 1)?);
                    let sx = |x: u64| ((x << (64 - b)) as i64) >> (64 - b);
                    Some(mask(
                        match op {
                            Bin::Add => x.wrapping_add(y),
                            Bin::Sub => x.wrapping_sub(y),
                            Bin::Mul => x.wrapping_mul(y),
                            Bin::UDiv => x.checked_div(y)?,
                            Bin::SDiv => sx(x).checked_div(sx(y))? as u64,
                            Bin::URem => x.checked_rem(y)?,
                            Bin::Shl => x << (y & 63),
                            Bin::LShr => x >> (y & 63),
                            Bin::AShr => (sx(x) >> (y & 63)) as u64,
                            Bin::And => x & y,
                            Bin::Or => x | y,
                            Bin::Xor => x ^ y,
                        },
                        b,
                    ))
                }
                Op::Cmp(p, x, y) => {
                    let w = bits(*x);
                    let (x, y) = (ev(m, *x, depth + 1)?, ev(m, *y, depth + 1)?);
                    let s = |x: u64| ((x << (64 - w)) as i64) >> (64 - w);
                    use super::super::pred::*;
                    Some(u64::from(match *p {
                        EQ => x == y,
                        NE => x != y,
                        IUGT => x > y,
                        IUGE => x >= y,
                        IULT => x < y,
                        IULE => x <= y,
                        SGT => s(x) > s(y),
                        SGE => s(x) >= s(y),
                        SLT => s(x) < s(y),
                        SLE => s(x) <= s(y),
                        _ => return None,
                    }))
                }
                Op::Select(c, x, y) => {
                    if ev(m, *c, depth + 1)? != 0 { ev(m, *x, depth + 1) } else { ev(m, *y, depth + 1) }
                }
                Op::Cast(Cast::ZExt | Cast::Trunc, x) => Some(mask(ev(m, *x, depth + 1)?, b)),
                Op::Cast(Cast::SExt, x) => {
                    let w = bits(*x);
                    let x = ev(m, *x, depth + 1)?;
                    Some(mask((((x << (64 - w)) as i64) >> (64 - w)) as u64, b))
                }
                Op::Extract(a, _) => match &m.insts[match a {
                    V::Inst(j) => *j as usize,
                    _ => return None,
                }]
                .op
                {
                    // User data (and root constant buffers): all 0.
                    Op::Call(f, _) if m.funcs[*f as usize].name.starts_with("dx.op.cbufferLoadLegacy") => Some(0),
                    _ => None,
                },
                Op::Call(f, args) if m.funcs[*f as usize].name.starts_with("dx.op.waveReadLaneFirst") => {
                    ev(m, args[1], depth + 1)
                }
                _ => None,
            }
        }
        _ => None,
    }
}
