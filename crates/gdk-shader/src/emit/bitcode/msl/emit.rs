//! Mac (MSL backend): one compute module as Metal Shading Language source.
//!
//! Every written value is a variable declared at the top of the kernel and
//! assigned where the module computes it (dominance makes every read come
//! after its write); a join's value is assigned on each edge into its block,
//! through temporaries where one join reads another of the same block.
//! Integers are unsigned of their width (signed operations cast), `i1` is
//! `bool`, floats are bit patterns for constants. Resources are read the
//! way Apple's converter lays them out (`gdk-gpu` binds them so): the view
//! heap at buffer 0 (24-byte entries: address, resource id, metadata), the
//! sampler heap at buffer 1, the root arguments at buffer 2 (user data,
//! then each root view's address, then the static samplers' table). The
//! host prepends the offsets of the root arguments as macros
//! (`MB_ROOT_<class>_<space>_<register>`, `MB_SAMPLERS`), from the root
//! signature it gives the pipeline ([`super::prelude`]).

use std::collections::{BTreeSet, HashMap};
use std::fmt::Write;

use super::super::{Bin, Cast, Const, Module, Op, Term, Ty, TypeDef, V, for_each_operand, pred};
use super::cfg::{Cfg, Fall, Frame, term};

/// A handle's resource, worked out from its making.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Res {
    /// From the view heap (or the sampler heap), at the index the handle's
    /// variable holds.
    Heap { sampler: bool },
    /// A root binding: class (0 SRV, 1 UAV, 2 CBV, 3 sampler), space,
    /// register.
    Bind { class: u8, space: u32, register: u32 },
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Handle {
    pub res: Res,
    /// The annotation: resource kind and flags; component type and count
    /// (or stride).
    pub props: (u32, u32),
}

pub(super) struct Emitter<'a> {
    m: &'a Module,
    cfg: Cfg,
    live: Vec<bool>,
    body: String,
    indent: usize,
    next_frame: u32,
    /// Frames a jump passed through (they hand jump codes on at their end),
    /// and block frames something breaks out of (a `do { } while (false)`).
    passed: BTreeSet<u32>,
    broken: BTreeSet<u32>,
    /// MSL declarations of the structure types used, by type.
    structs: HashMap<Ty, String>,
    struct_decls: String,
    handles: HashMap<u32, Handle>,
    /// Program-scope declarations (constant tables), and the kernel's own
    /// (thread-group and thread variables).
    globals_decl: String,
    locals_decl: String,
    /// Heap buffer views whose address and size were loaded where the handle
    /// was made (`hb<i>`, `hs<i>`).
    pub(super) hoisted: BTreeSet<u32>,
}

const LANE_ID: &str = "mb_lane";

impl<'a> Emitter<'a> {
    pub fn new(m: &'a Module) -> Result<Self, String> {
        let cfg = Cfg::new(m)?;
        Ok(Emitter {
            m,
            cfg,
            live: m.live(),
            body: String::new(),
            indent: 1,
            next_frame: 1,
            passed: BTreeSet::new(),
            broken: BTreeSet::new(),
            structs: HashMap::new(),
            struct_decls: String::new(),
            handles: HashMap::new(),
            globals_decl: String::new(),
            locals_decl: String::new(),
            hoisted: BTreeSet::new(),
        })
    }

    fn line(&mut self, s: &str) {
        for _ in 0..self.indent {
            self.body.push_str("  ");
        }
        self.body.push_str(s);
        self.body.push('\n');
    }

    // ---- types and values ----

    fn tydef(&self, t: Ty) -> &'a TypeDef {
        &self.m.types[t.0 as usize]
    }

    fn is_handle(&self, t: Ty) -> bool {
        matches!(self.tydef(t), TypeDef::Struct(Some(n), _) if n == "dx.types.Handle")
    }

    /// The MSL type of values of `t`.
    fn ty(&mut self, t: Ty) -> Result<String, String> {
        Ok(match self.tydef(t) {
            TypeDef::Int(1) => "bool".into(),
            TypeDef::Int(8) => "uchar".into(),
            TypeDef::Int(16) => "ushort".into(),
            TypeDef::Int(32) => "uint".into(),
            TypeDef::Int(64) => "ulong".into(),
            TypeDef::Float => "float".into(),
            _ if self.is_handle(t) => "uint".into(),
            TypeDef::Struct(_, fields) => {
                if let Some(s) = self.structs.get(&t) {
                    return Ok(s.clone());
                }
                let fields = fields.clone();
                let name = format!("S{}", t.0);
                let mut decl = format!("struct {name} {{");
                for (k, f) in fields.iter().enumerate() {
                    let ft = self.ty(*f)?;
                    let _ = write!(decl, " {ft} f{k};");
                }
                decl.push_str(" };\n");
                self.struct_decls.push_str(&decl);
                self.structs.insert(t, name.clone());
                name
            }
            TypeDef::Ptr(to, space) => {
                let (to, space) = (*to, *space);
                let q = match space {
                    3 => "threadgroup",
                    _ => return Err("a pointer outside thread-group memory as a value".into()),
                };
                format!("{q} {}*", self.ty(to)?)
            }
            other => return Err(format!("type {other:?}")),
        })
    }

    fn int_bits(&self, t: Ty) -> Option<u32> {
        match self.tydef(t) {
            TypeDef::Int(b) => Some(*b),
            _ => None,
        }
    }

    fn is_float(&self, t: Ty) -> bool {
        matches!(self.tydef(t), TypeDef::Float)
    }

    fn konst(&mut self, c: u32) -> Result<String, String> {
        let (t, k) = &self.m.consts[c as usize];
        let t = *t;
        Ok(match k {
            Const::Int(x) => match self.int_bits(t) {
                Some(1) => (if *x & 1 != 0 { "true" } else { "false" }).into(),
                Some(64) => format!("{:#x}ul", *x as u64),
                Some(32) => format!("{:#x}u", *x as u32),
                Some(16) => format!("ushort({:#x})", *x as u16),
                Some(8) => format!("uchar({:#x})", *x as u8),
                _ => return Err("an integer constant of an odd width".into()),
            },
            Const::Float(b) => {
                let f = f32::from_bits(*b);
                if f.is_finite() && f == (f as i32) as f32 && f.abs() < 1e6 && !(f == 0.0 && f.is_sign_negative()) {
                    format!("{}.0f", f as i32)
                } else {
                    format!("as_type<float>({b:#x}u)")
                }
            }
            Const::Undef => {
                let ty = self.ty(t)?;
                format!("{ty}{{}}")
            }
            Const::Aggregate(_) => return Err("an aggregate constant as a value".into()),
        })
    }

    /// `v` as an MSL expression.
    fn val(&mut self, v: V) -> Result<String, String> {
        match v {
            V::Inst(i) => Ok(format!("v{i}")),
            V::Const(c) => self.konst(c),
            V::Global(g) => Ok(format!("g{g}")),
            V::Func(_) => Err("a function as a value".into()),
        }
    }

    /// `v` as a signed integer expression of its width.
    fn sval(&mut self, v: V) -> Result<String, String> {
        let t = self.m.type_of(v);
        let s = self.val(v)?;
        Ok(match self.int_bits(t) {
            Some(64) => format!("long({s})"),
            Some(32) => format!("int({s})"),
            Some(16) => format!("short({s})"),
            Some(8) => format!("char({s})"),
            _ => s,
        })
    }

    fn int_const(&self, v: V) -> Option<i64> {
        self.m.int_value(v)
    }

    fn agg_ints(&self, v: V) -> Option<Vec<i64>> {
        let V::Const(c) = v else { return None };
        let Const::Aggregate(f) = &self.m.consts[c as usize].1 else { return None };
        f.iter().map(|&x| self.m.int_value(V::Const(x))).collect()
    }

    fn is_undef(&self, v: V) -> bool {
        matches!(v, V::Const(c) if matches!(self.m.consts[c as usize].1, Const::Undef))
    }

    // ---- the program ----

    pub fn run(&mut self) -> Result<(String, String), String> {
        self.globals()?;
        // Declarations of every written value.
        let mut decls = String::new();
        let order = self.cfg.order.clone();
        for &b in &order {
            let blk = &self.m.blocks[b];
            for &i in blk.phis.iter().chain(&blk.body) {
                if !self.live[i as usize] {
                    continue;
                }
                let t = self.m.insts[i as usize].ty;
                if matches!(self.tydef(t), TypeDef::Void) || self.place_only(i) {
                    continue;
                }
                let ty = self.ty(t)?;
                let _ = writeln!(decls, "  {ty} v{i};");
            }
        }
        self.do_tree(0, &mut Vec::new(), Fall::Out)?;
        Ok((decls, std::mem::take(&mut self.body)))
    }

    pub fn struct_decls(&self) -> &str {
        &self.struct_decls
    }

    pub fn globals_decl(&self) -> &str {
        &self.globals_decl
    }

    pub fn locals_decl(&self) -> &str {
        &self.locals_decl
    }

    /// Declares the module's globals: thread-group memory, thread variables
    /// and constant tables.
    fn globals(&mut self) -> Result<(), String> {
        for (g, glob) in self.m.globals.iter().enumerate() {
            let (dims, elem) = self.array_shape(glob.ty)?;
            let dims: String = dims.iter().map(|d| format!("[{d}]")).collect();
            if let Some(init) = glob.init {
                let mut items = Vec::new();
                self.flatten(init, &mut items)?;
                let _ = writeln!(self.globals_decl, "constant {elem} g{g}{dims} = {{{}}};", items.join(","));
            } else if glob.space == 3 {
                let _ = writeln!(self.locals_decl, "  threadgroup {elem} g{g}{dims};");
            } else if glob.private.is_some() || glob.space == 0 {
                let _ = writeln!(self.locals_decl, "  thread {elem} g{g}{dims};");
            } else {
                return Err(format!("a global in address space {}", glob.space));
            }
        }
        Ok(())
    }

    fn array_shape(&mut self, mut t: Ty) -> Result<(Vec<u32>, String), String> {
        let mut dims = Vec::new();
        while let TypeDef::Array(n, e) = self.tydef(t) {
            dims.push(*n);
            t = *e;
        }
        Ok((dims, self.ty(t)?))
    }

    fn flatten(&mut self, c: u32, out: &mut Vec<String>) -> Result<(), String> {
        match &self.m.consts[c as usize].1 {
            Const::Aggregate(f) => {
                for &x in f.clone().iter() {
                    self.flatten(x, out)?;
                }
                Ok(())
            }
            _ => {
                out.push(self.konst(c)?);
                Ok(())
            }
        }
    }

    // ---- statements ----

    fn do_tree(&mut self, x: usize, ctx: &mut Vec<Frame>, fall: Fall) -> Result<(), String> {
        let merges: Vec<usize> = self.cfg.children[x].iter().copied().filter(|&c| self.cfg.merge[c]).collect();
        if self.cfg.header[x] {
            let id = self.frame_id();
            let at = self.body.len();
            self.line("while (true) {");
            self.indent += 1;
            ctx.push(Frame::Loop(x, id));
            self.node_within(x, merges, ctx, Fall::Round(x))?;
            ctx.pop();
            self.indent -= 1;
            self.line("}");
            let _ = at;
            self.hand_on(id, ctx)?;
        } else {
            self.node_within(x, merges, ctx, fall)?;
        }
        Ok(())
    }

    fn frame_id(&mut self) -> u32 {
        let id = self.next_frame;
        self.next_frame += 1;
        id
    }

    fn node_within(&mut self, x: usize, mut merges: Vec<usize>, ctx: &mut Vec<Frame>, fall: Fall) -> Result<(), String> {
        if let Some(y) = merges.pop() {
            // The latest merge node closes the outermost block statement.
            let id = self.frame_id();
            let open_at = self.body.len();
            self.line("{");
            self.indent += 1;
            ctx.push(Frame::Block(y, id));
            self.node_within(x, merges, ctx, Fall::To(y))?;
            ctx.pop();
            self.indent -= 1;
            if self.broken.contains(&id) {
                // Something breaks out of it: a loop that runs once.
                let mut head = String::new();
                for _ in 0..self.indent {
                    head.push_str("  ");
                }
                head.push_str("do {\n");
                let old_len = head.len();
                let _ = old_len;
                self.body.replace_range(open_at..open_at + self.indent * 2 + 2, &head);
                self.line("} while (false);");
            } else {
                self.line("}");
            }
            self.hand_on(id, ctx)?;
            return self.do_tree(y, ctx, fall);
        }
        self.code(x)?;
        match term(self.m, x) {
            Term::Br(t) => self.branch(x, t, ctx, fall),
            Term::CondBr(c, t, f) => {
                let c = self.val(c)?;
                self.line(&format!("if ({c}) {{"));
                self.indent += 1;
                ctx.push(Frame::If);
                self.branch(x, t, ctx, fall)?;
                self.indent -= 1;
                self.line("} else {");
                self.indent += 1;
                self.branch(x, f, ctx, fall)?;
                ctx.pop();
                self.indent -= 1;
                self.line("}");
                Ok(())
            }
            Term::Ret => {
                if fall != Fall::Out || !ctx.is_empty() {
                    self.line("return;");
                }
                Ok(())
            }
        }
    }

    /// After breakable frame `id` closes: a jump code passing through is
    /// taken by the frame enclosing it, or handed on.
    fn hand_on(&mut self, id: u32, ctx: &[Frame]) -> Result<(), String> {
        if !self.passed.contains(&id) {
            return Ok(());
        }
        let Some(outer) = ctx.iter().rev().find_map(|f| match *f {
            Frame::Loop(_, i) | Frame::Block(_, i) => Some((*f, i)),
            Frame::If => None,
        }) else {
            return Err("a jump past the outermost statement".into());
        };
        let (frame, oid) = outer;
        self.line("if (mb_jump != 0u) {");
        self.indent += 1;
        match frame {
            Frame::Block(..) => {
                self.line(&format!("if (mb_jump == {}u) {{ mb_jump = 0u; }}", oid * 2));
                self.line("break;");
                self.broken.insert(oid);
            }
            Frame::Loop(..) => {
                self.line(&format!("if (mb_jump == {}u) {{ mb_jump = 0u; continue; }}", oid * 2 + 1));
                self.line("break;");
            }
            Frame::If => unreachable!(),
        }
        self.indent -= 1;
        self.line("}");
        // A code for a frame further out passes through `outer` too.
        Ok(())
    }

    /// A jump to frame `target` of `ctx`: break out of a block statement,
    /// or continue a loop.
    fn jump(&mut self, ctx: &[Frame], target: usize) -> Result<(), String> {
        let innermost = ctx.iter().rposition(|f| !matches!(f, Frame::If)).ok_or("a jump with no statement")?;
        let (cont, id) = match ctx[target] {
            Frame::Loop(_, id) => (true, id),
            Frame::Block(_, id) => (false, id),
            Frame::If => unreachable!(),
        };
        if innermost == target {
            if cont {
                self.line("continue;");
            } else {
                self.broken.insert(id);
                self.line("break;");
            }
            return Ok(());
        }
        // Past the innermost: a jump code, handed on by every breakable
        // frame between.
        for f in &ctx[target + 1..] {
            match *f {
                Frame::Loop(_, i) => {
                    self.passed.insert(i);
                }
                Frame::Block(_, i) => {
                    self.passed.insert(i);
                    self.broken.insert(i);
                }
                Frame::If => {}
            }
        }
        if !cont {
            self.broken.insert(id);
        }
        let code = id * 2 + u32::from(cont);
        self.line(&format!("mb_jump = {code}u; break;"));
        Ok(())
    }

    fn branch(&mut self, from: usize, to: usize, ctx: &mut Vec<Frame>, fall: Fall) -> Result<(), String> {
        self.phi_copies(from, to)?;
        if self.cfg.back(from, to) {
            if fall == Fall::Round(to) {
                return Ok(());
            }
            let k = ctx
                .iter()
                .rposition(|f| matches!(f, Frame::Loop(h, _) if *h == to))
                .ok_or("a back edge outside its loop")?;
            return self.jump(ctx, k);
        }
        if self.cfg.merge[to] {
            if fall == Fall::To(to) {
                return Ok(());
            }
            let k = ctx
                .iter()
                .rposition(|f| matches!(f, Frame::Block(y, _) if *y == to))
                .ok_or("an edge to a merge node outside its block")?;
            return self.jump(ctx, k);
        }
        self.do_tree(to, ctx, fall)
    }

    /// The joins of `to` take their values for the edge from `from`.
    fn phi_copies(&mut self, from: usize, to: usize) -> Result<(), String> {
        let phis: Vec<u32> = self.m.blocks[to].phis.iter().copied().filter(|&p| self.live[p as usize]).collect();
        if phis.is_empty() {
            return Ok(());
        }
        let mut moves = Vec::new();
        for &p in &phis {
            let Op::Phi(inc) = &self.m.insts[p as usize].op else { continue };
            let Some(&(v, _)) = inc.iter().find(|&&(_, b)| b == from) else {
                return Err(format!("join v{p} has no value from block {from}"));
            };
            if self.is_undef(v) || v == V::Inst(p) {
                continue;
            }
            moves.push((p, v));
        }
        let reads_join = moves.iter().any(|&(_, v)| matches!(v, V::Inst(i) if phis.contains(&i)));
        if reads_join {
            self.line("{");
            let mut temps = Vec::new();
            for (k, &(p, v)) in moves.iter().enumerate() {
                let t = self.m.insts[p as usize].ty;
                let ty = self.ty(t)?;
                let e = self.val(v)?;
                self.line(&format!("{ty} mb_t{k} = {e};"));
                temps.push(p);
            }
            let lines: Vec<String> = temps.iter().enumerate().map(|(k, p)| format!("v{p} = mb_t{k};")).collect();
            self.line(&lines.join(" "));
            self.line("}");
        } else {
            for (p, v) in moves {
                let e = self.val(v)?;
                self.line(&format!("v{p} = {e};"));
            }
        }
        Ok(())
    }

    // ---- instructions ----

    fn code(&mut self, b: usize) -> Result<(), String> {
        let body = self.m.blocks[b].body.clone();
        for i in body {
            if !self.live[i as usize] {
                continue;
            }
            self.inst(i)?;
        }
        Ok(())
    }

    fn set(&mut self, i: u32, e: &str) {
        self.line(&format!("v{i} = {e};"));
    }

    fn inst(&mut self, i: u32) -> Result<(), String> {
        let inst = &self.m.insts[i as usize];
        let ty = inst.ty;
        match inst.op.clone() {
            Op::Bin(op, a, b) => {
                let e = self.bin(op, a, b, ty)?;
                self.set(i, &e);
            }
            Op::Cast(op, a) => {
                let e = self.cast(op, a, ty)?;
                self.set(i, &e);
            }
            Op::Cmp(p, a, b) => {
                let e = self.cmp(p, a, b)?;
                self.set(i, &e);
            }
            Op::Select(c, a, b) => {
                if self.is_handle(ty) {
                    let h = self.handle(V::Inst(i))?;
                    self.handles.insert(i, h);
                }
                let (c, a, b) = (self.val(c)?, self.val(a)?, self.val(b)?);
                self.set(i, &format!("{c} ? {a} : {b}"));
            }
            Op::Extract(a, k) => {
                let e = self.val(a)?;
                self.set(i, &format!("{e}.f{k}"));
            }
            Op::Phi(_) => return Err("a join in a block's body".into()),
            Op::Call(f, args) => self.call(i, f, &args)?,
            Op::Gep(_, p, idx) => {
                if !self.place_only(i) {
                    let e = self.gep(p, &idx)?;
                    self.set(i, &e);
                }
            }
            Op::Load(p) => {
                let e = self.place(p)?;
                self.set(i, &e);
            }
            Op::Store(p, v) => {
                let (pe, ve) = (self.place(p)?, self.val(v)?);
                self.line(&format!("{pe} = {ve};"));
            }
            Op::AtomicRmw(op, p, v) => {
                let e = self.rmw(op, p, v)?;
                self.set(i, &e);
            }
            Op::CmpXchg(p, cmp, new) => {
                let ptr = self.atomic_ptr(p, false)?;
                let (c, n) = (self.val(cmp)?, self.val(new)?);
                let s = self.ty(ty)?;
                self.line("{");
                self.line(&format!("  uint mb_e = {c};"));
                self.line(&format!(
                    "  bool mb_ok = atomic_compare_exchange_weak_explicit({ptr}, &mb_e, {n}, memory_order_relaxed, memory_order_relaxed);"
                ));
                self.line(&format!("  v{i} = {s}{{mb_e, mb_ok}};"));
                self.line("}");
            }
        }
        Ok(())
    }

    /// An element of a global other than thread-group memory: only read
    /// or written through, as the place it names ([`Self::place`]).
    fn place_only(&self, i: u32) -> bool {
        match &self.m.insts[i as usize].op {
            Op::Gep(_, V::Global(g), _) => {
                let glob = &self.m.globals[*g as usize];
                glob.space != 3 || glob.init.is_some()
            }
            _ => false,
        }
    }

    /// A pointer to global memory, as the place it names.
    fn place(&mut self, p: V) -> Result<String, String> {
        match p {
            V::Inst(i) => match &self.m.insts[i as usize].op {
                Op::Gep(_, base, idx) => {
                    let (base, idx) = (*base, idx.clone());
                    self.gep_place(base, &idx)
                }
                _ => Ok(format!("(*v{i})")),
            },
            V::Global(g) => Ok(format!("g{g}")),
            _ => Err("a load or store through an odd pointer".into()),
        }
    }

    fn gep_place(&mut self, base: V, idx: &[V]) -> Result<String, String> {
        let V::Global(g) = base else {
            return Err("an element of a pointer not to a global".into());
        };
        // The first index steps over the global itself: 0.
        if self.int_const(idx[0]) != Some(0) {
            return Err("an element past a global".into());
        }
        let mut s = format!("g{g}");
        for &k in &idx[1..] {
            let k = self.val(k)?;
            let _ = write!(s, "[{k}]");
        }
        Ok(s)
    }

    fn gep(&mut self, base: V, idx: &[V]) -> Result<String, String> {
        let place = self.gep_place(base, idx)?;
        let V::Global(g) = base else { unreachable!() };
        let glob = &self.m.globals[g as usize];
        if glob.space != 3 || glob.init.is_some() {
            // Only read through `place`, never kept as a pointer value.
            return Ok("nullptr".into());
        }
        Ok(format!("&{place}"))
    }

    fn atomic_ptr(&mut self, p: V, signed: bool) -> Result<String, String> {
        let place = self.place(p)?;
        Ok(format!("(threadgroup {}*)&{place}", if signed { "atomic_int" } else { "atomic_uint" }))
    }

    fn rmw(&mut self, op: super::super::Rmw, p: V, v: V) -> Result<String, String> {
        use super::super::Rmw::*;
        let signed = matches!(op, Max | Min);
        let ptr = self.atomic_ptr(p, signed)?;
        let v = if signed { self.sval(v)? } else { self.val(v)? };
        let f = match op {
            Xchg => "atomic_exchange_explicit",
            Add => "atomic_fetch_add_explicit",
            Sub => "atomic_fetch_sub_explicit",
            And => "atomic_fetch_and_explicit",
            Or => "atomic_fetch_or_explicit",
            Xor => "atomic_fetch_xor_explicit",
            Max | UMax => "atomic_fetch_max_explicit",
            Min | UMin => "atomic_fetch_min_explicit",
        };
        let e = format!("{f}({ptr}, {v}, memory_order_relaxed)");
        Ok(if signed { format!("uint({e})") } else { e })
    }

    fn bin(&mut self, op: Bin, a: V, b: V, ty: Ty) -> Result<String, String> {
        if self.is_float(ty) {
            let (a, b) = (self.val(a)?, self.val(b)?);
            let o = match op as u8 {
                0 => "+",
                1 => "-",
                2 => "*",
                4 => {
                    // Correctly rounded, as the converter's plain `fdiv` is
                    // (MSL's `/` may be 2.5 ULP; `MACBOX_MSL_DIV=plain`).
                    if std::env::var("MACBOX_MSL_DIV").is_ok_and(|v| v == "plain") {
                        "/"
                    } else {
                        return Ok(format!("precise::divide({a}, {b})"));
                    }
                }
                _ => return Err(format!("float {op:?}")),
            };
            return Ok(format!("{a} {o} {b}"));
        }
        let bits = self.int_bits(ty).ok_or("a binary operation on a non-integer")?;
        let tyn = self.ty(ty)?;
        if bits == 1 {
            let (a, b) = (self.val(a)?, self.val(b)?);
            return Ok(match op {
                Bin::And => format!("{a} && {b}"),
                Bin::Or => format!("{a} || {b}"),
                Bin::Xor => format!("{a} != {b}"),
                _ => return Err(format!("i1 {op:?}")),
            });
        }
        Ok(match op {
            Bin::Add | Bin::Sub | Bin::Mul | Bin::And | Bin::Or | Bin::Xor | Bin::UDiv | Bin::URem | Bin::Shl | Bin::LShr => {
                let (a, b) = (self.val(a)?, self.val(b)?);
                let o = match op {
                    Bin::Add => "+",
                    Bin::Sub => "-",
                    Bin::Mul => "*",
                    Bin::And => "&",
                    Bin::Or => "|",
                    Bin::Xor => "^",
                    Bin::UDiv => "/",
                    Bin::URem => "%",
                    Bin::Shl => "<<",
                    _ => ">>",
                };
                if matches!(op, Bin::Shl | Bin::LShr) && std::env::var("MACBOX_MSL_SHIFT").is_ok_and(|v| v == "mask") {
                    return Ok(format!("{tyn}({a} {o} ({b} & {}u))", bits - 1));
                }
                format!("{tyn}({a} {o} {b})")
            }
            Bin::SDiv => {
                let (a, b) = (self.sval(a)?, self.sval(b)?);
                format!("{tyn}({a} / {b})")
            }
            Bin::AShr => {
                let a = self.sval(a)?;
                let b = self.val(b)?;
                format!("{tyn}({a} >> {b})")
            }
        })
    }

    fn cast(&mut self, op: Cast, a: V, to: Ty) -> Result<String, String> {
        let from = self.m.type_of(a);
        let toty = self.ty(to)?;
        let e = self.val(a)?;
        let fb = self.int_bits(from);
        let tb = self.int_bits(to);
        Ok(match op {
            Cast::Trunc if tb == Some(1) => format!("({e} & 1) != 0"),
            Cast::Trunc => format!("{toty}({e})"),
            Cast::ZExt if fb == Some(1) => format!("{toty}({e} ? 1 : 0)"),
            Cast::ZExt => format!("{toty}({e})"),
            Cast::SExt if fb == Some(1) => format!("{e} ? {toty}(~{toty}(0)) : {toty}(0)"),
            Cast::SExt => {
                let s = self.sval(a)?;
                let st = match tb {
                    Some(64) => "long",
                    Some(32) => "int",
                    Some(16) => "short",
                    _ => return Err("an odd sign extension".into()),
                };
                format!("{toty}({st}({s}))")
            }
            Cast::FpToUi => format!("{toty}({e})"),
            Cast::FpToSi => {
                let st = match tb {
                    Some(64) => "long",
                    Some(32) => "int",
                    Some(16) => "short",
                    _ => return Err("an odd float to signed".into()),
                };
                if std::env::var("MACBOX_MSL_F2I").is_ok_and(|v| v == "sat") && st == "int" {
                    format!("{toty}(isnan({e}) ? 0 : int(clamp({e}, -2147483648.0f, 2147483520.0f)))")
                } else {
                    format!("{toty}({st}({e}))")
                }
            }
            Cast::UiToFp => format!("float({e})"),
            Cast::SiToFp => {
                let s = self.sval(a)?;
                format!("float({s})")
            }
            Cast::Bitcast => format!("as_type<{toty}>({e})"),
        })
    }

    fn cmp(&mut self, p: u8, a: V, b: V) -> Result<String, String> {
        if p >= 32 {
            let signed = matches!(p, pred::SGT | pred::SGE | pred::SLT | pred::SLE);
            let (a, b) = if signed { (self.sval(a)?, self.sval(b)?) } else { (self.val(a)?, self.val(b)?) };
            let o = match p {
                pred::EQ => "==",
                pred::NE => "!=",
                pred::IUGT | pred::SGT => ">",
                pred::IUGE | pred::SGE => ">=",
                pred::IULT | pred::SLT => "<",
                pred::IULE | pred::SLE => "<=",
                _ => return Err(format!("integer predicate {p}")),
            };
            return Ok(format!("{a} {o} {b}"));
        }
        let (a, b) = (self.val(a)?, self.val(b)?);
        Ok(match p {
            pred::FALSE => "false".into(),
            pred::TRUE => "true".into(),
            pred::OEQ => format!("{a} == {b}"),
            pred::OGT => format!("{a} > {b}"),
            pred::OGE => format!("{a} >= {b}"),
            pred::OLT => format!("{a} < {b}"),
            pred::OLE => format!("{a} <= {b}"),
            6 => format!("({a} < {b}) || ({a} > {b})"),
            pred::ORD => format!("!isunordered({a}, {b})"),
            pred::UNO => format!("isunordered({a}, {b})"),
            pred::UEQ => format!("!(({a} < {b}) || ({a} > {b}))"),
            pred::UGT => format!("!({a} <= {b})"),
            pred::UGE => format!("!({a} < {b})"),
            pred::ULT => format!("!({a} >= {b})"),
            pred::ULE => format!("!({a} > {b})"),
            pred::UNE => format!("{a} != {b}"),
            _ => return Err(format!("float predicate {p}")),
        })
    }

    // ---- handles ----

    /// What handle `v` is, and the index its variable holds for the heap.
    pub(super) fn handle(&self, v: V) -> Result<Handle, String> {
        self.handle_in(v, 0)
    }

    fn handle_in(&self, v: V, depth: u32) -> Result<Handle, String> {
        if depth > 64 {
            return Err("a handle made too deep".into());
        }
        let V::Inst(i) = v else { return Err("a handle not made by an instruction".into()) };
        if let Some(h) = self.handles.get(&i) {
            return Ok(*h);
        }
        match &self.m.insts[i as usize].op {
            Op::Call(f, args) => {
                let name = self.m.funcs[*f as usize].name.as_str();
                if name.starts_with("dx.op.annotateHandle") {
                    let props = self.agg_ints(args[2]).ok_or("an annotation not constant")?;
                    let mut h = self.handle_in(args[1], depth + 1)?;
                    h.props = (props[0] as u32, props[1] as u32);
                    Ok(h)
                } else if name.starts_with("dx.op.createHandleFromHeap") {
                    let sampler = self.int_const(args[2]).ok_or("a heap choice not constant")? != 0;
                    Ok(Handle { res: Res::Heap { sampler }, props: (0, 0) })
                } else if name.starts_with("dx.op.createHandleFromBinding") {
                    let b = self.agg_ints(args[1]).ok_or("a binding not constant")?;
                    let index = self.int_const(args[2]).ok_or("a binding index not constant")?;
                    if index != b[0] {
                        return Err("a binding range index".into());
                    }
                    Ok(Handle { res: Res::Bind { class: b[3] as u8, space: b[2] as u32, register: b[0] as u32 }, props: (0, 0) })
                } else {
                    Err(format!("a handle from {name}"))
                }
            }
            Op::Phi(inc) => {
                let mut found: Option<Handle> = None;
                for &(x, _) in inc {
                    if x == v || self.is_undef(x) {
                        continue;
                    }
                    let h = self.handle_in(x, depth + 1)?;
                    if found.is_some_and(|f| f != h) || !matches!(h.res, Res::Heap { .. }) {
                        return Err("a join of different handles".into());
                    }
                    found = Some(h);
                }
                found.ok_or_else(|| "a join of no handle".into())
            }
            Op::Select(_, a, b) => {
                let (a, b) = (self.handle_in(*a, depth + 1)?, self.handle_in(*b, depth + 1)?);
                if a != b || !matches!(a.res, Res::Heap { .. }) {
                    return Err("a choice of different handles".into());
                }
                Ok(a)
            }
            _ => Err("a handle from an odd instruction".into()),
        }
    }

    fn call(&mut self, i: u32, f: u32, args: &[V]) -> Result<(), String> {
        let name = self.m.funcs[f as usize].name.clone();
        let Some(op) = name.strip_prefix("dx.op.") else {
            return Err(format!("a call of {name}"));
        };
        let opcode = args.first().and_then(|&a| self.int_const(a)).ok_or("a dx.op without its opcode")? as u32;
        let ty = self.m.insts[i as usize].ty;
        super::ops::call(self, i, op, opcode, args, ty)
    }

    // ---- for ops ----

    pub(super) fn e_line(&mut self, s: &str) {
        self.line(s);
    }
    pub(super) fn e_set(&mut self, i: u32, e: &str) {
        self.set(i, e);
    }
    pub(super) fn e_val(&mut self, v: V) -> Result<String, String> {
        self.val(v)
    }
    pub(super) fn e_sval(&mut self, v: V) -> Result<String, String> {
        self.sval(v)
    }
    pub(super) fn e_ty(&mut self, t: Ty) -> Result<String, String> {
        self.ty(t)
    }
    pub(super) fn e_int(&self, v: V) -> Option<i64> {
        self.int_const(v)
    }
    pub(super) fn e_undef(&self, v: V) -> bool {
        self.is_undef(v)
    }
    pub(super) fn e_module(&self) -> &'a Module {
        self.m
    }
    pub(super) fn e_decl(&mut self, s: &str) {
        self.locals_decl.push_str(s);
    }
    pub(super) fn e_note_handle(&mut self, i: u32) -> Result<(), String> {
        let h = self.handle(V::Inst(i))?;
        self.handles.insert(i, h);
        Ok(())
    }
    pub(super) fn e_struct_fields(&self, t: Ty) -> Vec<Ty> {
        match self.tydef(t) {
            TypeDef::Struct(_, f) => f.clone(),
            _ => Vec::new(),
        }
    }
    pub(super) fn e_is_float(&self, t: Ty) -> bool {
        self.is_float(t)
    }
    pub(super) fn e_bits(&self, t: Ty) -> Option<u32> {
        self.int_bits(t)
    }
}

/// Whether the block's instructions read a value: tests only.
#[allow(dead_code)]
fn reads(m: &Module, i: u32, v: V) -> bool {
    let mut r = false;
    for_each_operand(&m.insts[i as usize].op, |x| r |= x == v);
    r
}

pub(super) const LANE: &str = LANE_ID;
