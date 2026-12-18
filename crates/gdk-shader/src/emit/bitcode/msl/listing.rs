//! Mac, tests only: a module as text, one instruction a line, to read what
//! the MSL emitter is given.

use std::fmt::Write;

use super::super::{Const, Module, Op, Term, TypeDef, V};

pub(crate) fn listing(m: &Module) -> String {
    let live = m.live();
    let mut out = String::new();
    fn val(m: &Module, v: V) -> String {
        match v {
            V::Inst(i) => format!("%{i}"),
            V::Const(c) => match &m.consts[c as usize].1 {
                Const::Int(x) => format!("{x}"),
                Const::Float(b) => format!("f{:?}", f32::from_bits(*b)),
                Const::Undef => "undef".into(),
                Const::Aggregate(f) => format!("{{{}}}", f.iter().map(|&x| val(m, V::Const(x))).collect::<Vec<_>>().join(",")),
            },
            V::Global(g) => format!("@{}", m.globals[g as usize].name),
            V::Func(f) => format!("@{}", m.funcs[f as usize].name),
        }
    }
    let val = |v: V| val(m, v);
    let ty = |t: super::super::Ty| -> String {
        match &m.types[t.0 as usize] {
            TypeDef::Void => "void".into(),
            TypeDef::Int(b) => format!("i{b}"),
            TypeDef::Float => "f32".into(),
            TypeDef::Ptr(_, s) => format!("ptr{s}"),
            TypeDef::Struct(n, f) => n.clone().unwrap_or_else(|| format!("s{}", f.len())),
            TypeDef::Array(n, _) => format!("[{n}]"),
            TypeDef::Func(..) => "fn".into(),
        }
    };
    for (b, blk) in m.blocks.iter().enumerate() {
        let _ = writeln!(out, "b{b}:");
        for &i in blk.phis.iter().chain(&blk.body) {
            if !live[i as usize] {
                continue;
            }
            let inst = &m.insts[i as usize];
            let rhs = match &inst.op {
                Op::Bin(o, a, c) => format!("{o:?} {} {}", val(*a), val(*c)),
                Op::Cast(o, a) => format!("{o:?} {}", val(*a)),
                Op::Cmp(p, a, c) => format!("cmp{p} {} {}", val(*a), val(*c)),
                Op::Select(c, a, d) => format!("select {} {} {}", val(*c), val(*a), val(*d)),
                Op::Extract(a, k) => format!("extract {} {k}", val(*a)),
                Op::Call(f, args) => format!(
                    "call {}({})",
                    m.funcs[*f as usize].name,
                    args.iter().map(|&a| val(a)).collect::<Vec<_>>().join(", ")
                ),
                Op::Phi(inc) => format!(
                    "phi {}",
                    inc.iter().map(|&(v, b)| format!("[{} b{b}]", val(v))).collect::<Vec<_>>().join(" ")
                ),
                Op::Gep(_, p, idx) => {
                    format!("gep {} {}", val(*p), idx.iter().map(|&a| val(a)).collect::<Vec<_>>().join(" "))
                }
                Op::Load(p) => format!("load {}", val(*p)),
                Op::Store(p, v) => format!("store {} {}", val(*p), val(*v)),
                Op::AtomicRmw(o, p, v) => format!("atomic {o:?} {} {}", val(*p), val(*v)),
                Op::CmpXchg(p, a, c) => format!("cmpxchg {} {} {}", val(*p), val(*a), val(*c)),
            };
            let _ = writeln!(out, "  %{i}: {} = {rhs}", ty(inst.ty));
        }
        match m.term(b) {
            Some(Term::Br(t)) => {
                let _ = writeln!(out, "  br b{t}");
            }
            Some(Term::CondBr(c, t, f)) => {
                let _ = writeln!(out, "  br {} b{t} b{f}", val(c));
            }
            Some(Term::Ret) => {
                let _ = writeln!(out, "  ret");
            }
            None => {
                let _ = writeln!(out, "  (none)");
            }
        }
    }
    out
}
