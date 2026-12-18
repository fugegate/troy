//! mac (`MACBOX_METAL_RT_NATIVE=1`; a child of `lower` for its private
//! parts, kept with `sites_rt`): the synthetic instructions of
//! [`sites::Synthetic`] as DXIL's inline `RayQuery`, the structure read
//! from the view heap at the slot the walk's own view load names
//! (`createHandleFromHeap`, annotated as an acceleration structure). After
//! the community fork's ray-query lowering.

use super::super::sites_rt::{self as sites, Commit, Kind, Meaning, SPARES, Synthetic, Tmin};
use super::{Lower, Why};
use crate::emit::bitcode::{Attr, Bin, Cast, Term, V, pred};
use crate::ir::{Inst, Reg};

/// Live state of an open candidate-body `RayQuery` between `Trace` and `Committed`.
#[derive(Clone, Copy)]
pub(super) struct OpenQuery {
    rq: V,
    traced: V,
}

struct Ray {
    handle: V,
    tmax: V,
    origin: [V; 3],
    direction: [V; 3],
    tmin: V,
}

impl Lower<'_> {
    /// Lowers a synthetic ray-query instruction ([`sites::Synthetic`]).
    pub(super) fn synthetic(
        &mut self,
        inst: &Inst,
        b: usize,
        i: usize,
        s: Synthetic,
    ) -> Result<(), Why> {
        let site = sites::site(s.site).ok_or("a ray-query site not in the table")?;
        match s.kind {
            Kind::Init => {
                let zero = self.s.m.i32(0);
                for k in 0..SPARES {
                    self.write(inst, Reg::V((s.spare + k).into()), zero, None);
                }
                let raw_flags = s.flags;
                if !self.ray_query_pool.contains_key(&raw_flags) {
                    self.s.flags |= super::flags::RAY_QUERY;
                    let i32t = self.s.t.i32;
                    let flags = self.s.m.i32(raw_flags);
                    let rq = self.s.op(self.cur, "allocateRayQuery", Attr::NoUnwind, i32t, 178, &[flags]);
                    self.ray_query_pool.insert(raw_flags, rq);
                }
                Ok(())
            }
            Kind::Query => self.ray_query_opaque(inst, b, i, s, site),
            Kind::Trace => self.ray_trace(inst, b, i, s, site),
            Kind::Proceed => self.ray_proceed(inst, s),
            Kind::Candidate => self.ray_candidate(inst, b, i, s, site),
            Kind::Commit => self.ray_commit(inst, b, i, s, site),
            Kind::Committed => self.ray_committed(inst, b, i, s, site),
        }
    }

    fn ray_query_opaque(
        &mut self,
        inst: &Inst,
        b: usize,
        i: usize,
        s: Synthetic,
        site: &sites::Site,
    ) -> Result<(), Why> {
        let guard = self.guard(b, i)?;
        let Ray {
            handle,
            tmax,
            origin,
            direction,
            tmin,
        } = self.site_ray(inst, site)?;
        self.s.flags |= super::flags::RAY_QUERY;
        let (i1, i32t, f32t, void) = (self.s.t.i1, self.s.t.i32, self.s.t.f32, self.s.t.void);
        let (fls, zero, one, no_t) = (
            self.s.m.bool(false),
            self.s.m.i32(0),
            self.s.m.i32(1),
            self.s.m.f32(0),
        );
        let c0 = self.cur;
        let valid = self.ray_valid(tmin, tmax, origin, direction);
        let run = match guard {
            Some(g) => self.s.m.bin(c0, Bin::And, g, valid),
            None => valid,
        };
        let gate = self.begin_guarded(Some(run));
        let d = self.cur;
        // Every triangle is opaque to this query (the walk's own flags, or
        // the lossy form's): one `Proceed` runs the whole traversal.
        let raw_flags = s.flags;
        let flags = self.s.m.i32(raw_flags);
        let rq = match self.ray_query_pool.get(&raw_flags).copied() {
            Some(rq) => rq,
            None => self.s.op(d, "allocateRayQuery", Attr::NoUnwind, i32t, 178, &[flags]),
        };
        let mask = self.s.m.i32(site.mask);
        let mut args = vec![rq, handle, flags, mask];
        args.extend(origin);
        args.push(tmin);
        args.extend(direction);
        args.push(tmax);
        self.s.op(d, "rayQuery_TraceRayInline", Attr::NoUnwind, void, 179, &args);
        let _ = self.s.op(d, "rayQuery_Proceed.i1", Attr::NoUnwind, i1, 180, &[rq]);
        let status = self.s.op(d, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 184, &[rq]);
        let hit = self.s.m.cmp(d, pred::EQ, status, one);
        let needs_t = site.needs_t();
        let needs_kind = site.outputs.iter().any(|o| o.1 == Meaning::HitKind);
        let needs_bary = site
            .outputs
            .iter()
            .any(|o| matches!(o.1, Meaning::BaryI | Meaning::BaryJ));
        let needs_fields = !site.loads.is_empty();
        let t = needs_t
            .then(|| self.s.op(d, "rayQuery_StateScalar.f32", Attr::ReadOnly, f32t, 200, &[rq]));
        let front = needs_kind
            .then(|| self.s.op(d, "rayQuery_StateScalar.i1", Attr::ReadOnly, i1, 192, &[rq]));
        let bary = needs_bary.then(|| self.query_barycentrics(d, rq, true));
        let fields = if needs_fields {
            self.query_fields(d, rq, true)
        } else {
            Vec::new()
        };
        let mut values = vec![(hit, fls)];
        if let Some(t) = t {
            values.push((t, no_t));
        }
        if let Some(front) = front {
            values.push((front, fls));
        }
        values.extend(bary.iter().flatten().map(|&v| (v, no_t)));
        values.extend(fields.iter().map(|&v| (v, zero)));
        let out = self.end_guarded(gate, &values);
        let j = self.cur;
        let mut cursor = 0usize;
        let hit = out[cursor];
        cursor += 1;
        let t_int = if needs_t {
            let v = self.as_int(out[cursor]);
            cursor += 1;
            Some(v)
        } else {
            None
        };
        let kind = if needs_kind {
            let f = out[cursor];
            cursor += 1;
            Some(self.hit_kind(j, f))
        } else {
            None
        };
        let bary_int: Vec<V> = if needs_bary {
            let b0 = self.as_int(out[cursor]);
            let b1 = self.as_int(out[cursor + 1]);
            cursor += 2;
            vec![b0, b1]
        } else {
            Vec::new()
        };
        let field_vals: Vec<V> = if needs_fields {
            out[cursor..]
                .iter()
                .map(|&v| self.s.m.select(j, hit, v, zero))
                .collect()
        } else {
            Vec::new()
        };
        let (mut regs, mut vals) = (Vec::new(), Vec::new());
        for &(reg, meaning) in site.outputs {
            let at_e = |l: &mut Self| -> Result<V, Why> {
                let v = inst.read(Reg::V(reg.into())).ok_or("an unread output register")?;
                l.i32_of(v)
            };
            let v = match meaning {
                Meaning::Hit | Meaning::Instance => self.s.m.select(j, hit, one, zero),
                Meaning::Zero => zero,
                Meaning::CommittedTOrEntry => {
                    let e = at_e(self)?;
                    let t = t_int.ok_or("a committed-t output without t")?;
                    self.s.m.select(j, hit, t, e)
                }
                Meaning::HitKind => {
                    let e = at_e(self)?;
                    let k = kind.ok_or("a hit-kind output without front")?;
                    self.s.m.select(j, hit, k, e)
                }
                Meaning::BaryI | Meaning::BaryJ => {
                    let e = at_e(self)?;
                    let v = bary_int[usize::from(meaning == Meaning::BaryJ)];
                    self.s.m.select(j, hit, v, e)
                }
                Meaning::T => return Err("an output an opaque query cannot give"),
            };
            regs.push(Reg::V(reg.into()));
            vals.push(v);
        }
        if needs_fields {
            for (reg, v) in s.committed_fields().into_iter().zip(field_vals) {
                regs.push(reg);
                vals.push(v);
            }
        }
        for (reg, v) in regs.into_iter().zip(vals) {
            self.write(inst, reg, v, guard);
        }
        Ok(())
    }

    fn site_ray(&mut self, inst: &Inst, site: &sites::Site) -> Result<Ray, Why> {
        let at = self
            .x
            .p
            .blocks
            .iter()
            .enumerate()
            .find_map(|(b, block)| {
                block
                    .insts
                    .iter()
                    .position(|i| i.machine.offset == site.view)
                    .map(|i| (b, i))
            })
            .ok_or("a ray-query site's structure view load is gone")?;
        let index = self.heap_index(at, 0, false)?;
        let c = self.cur;
        let false_v = self.s.m.bool(false);
        let raw = self.s.op(
            c,
            "createHandleFromHeap",
            Attr::ReadNone,
            self.s.t.handle,
            218,
            &[index, false_v, false_v],
        );
        // DXIL resource kind 16 = RTAccelerationStructure.
        let handle = self.s.annotate(c, raw, 16, 0);
        self.heap[0] = true;

        let mut bits = Vec::with_capacity(8);
        for &r in &site.ray {
            let v = inst.read(Reg::V(r.into())).ok_or("an unread ray register")?;
            bits.push(self.i32_of(v)?);
        }
        let tmin_bits = match site.tmin {
            Tmin::Const(f) => self.s.m.i32(f.to_bits()),
            Tmin::Reg { reg, .. } => {
                let v = inst.read(Reg::V(reg.into())).ok_or("an unread t min register")?;
                self.i32_of(v)?
            }
        };
        bits.push(tmin_bits);
        let x: Vec<V> = bits.iter().map(|&b| self.as_float(b)).collect();
        Ok(Ray {
            handle,
            tmax: x[0],
            origin: [x[1], x[2], x[3]],
            direction: [x[4], x[5], x[6]],
            tmin: x[7],
        })
    }

    fn ray_valid(&mut self, tmin: V, tmax: V, origin: [V; 3], direction: [V; 3]) -> V {
        let c = self.cur;
        let mut valid = self.s.m.cmp(c, pred::OLE, tmin, tmax);
        for &v in origin.iter().chain(&direction) {
            let ordered = self.s.m.cmp(c, pred::ORD, v, v);
            valid = self.s.m.bin(c, Bin::And, valid, ordered);
        }
        valid
    }

    fn ray_trace(
        &mut self,
        inst: &Inst,
        b: usize,
        i: usize,
        s: Synthetic,
        site: &sites::Site,
    ) -> Result<(), Why> {
        let guard = self.guard(b, i)?;
        let Ray {
            handle,
            tmax,
            origin,
            direction,
            tmin,
        } = self.site_ray(inst, site)?;
        self.s.flags |= super::flags::RAY_QUERY;
        let (i32t, void) = (self.s.t.i32, self.s.t.void);
        let c = self.cur;
        let raw_flags = s.flags;
        let flags = self.s.m.i32(raw_flags);
        let rq = match self.ray_query_pool.get(&raw_flags).copied() {
            Some(rq) => rq,
            None => self.s.op(c, "allocateRayQuery", Attr::NoUnwind, i32t, 178, &[flags]),
        };
        let valid = self.ray_valid(tmin, tmax, origin, direction);
        let traced = match guard {
            Some(g) => self.s.m.bin(c, Bin::And, g, valid),
            None => valid,
        };
        let (trace, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(traced, trace, join));
        let mask = self.s.m.i32(site.mask);
        let mut args = vec![rq, handle, flags, mask];
        args.extend(origin);
        args.push(tmin);
        args.extend(direction);
        args.push(tmax);
        self.s.op(trace, "rayQuery_TraceRayInline", Attr::NoUnwind, void, 179, &args);
        self.s.m.terminate(trace, Term::Br(join));
        self.cur = join;
        let alive = self.s.m.cast(join, Cast::ZExt, traced, i32t);
        self.write(inst, s.proceed(), alive, None);
        self.ray_queries.insert(s.site, OpenQuery { rq, traced });
        Ok(())
    }

    fn open_query(&self, s: Synthetic) -> Result<(V, V), Why> {
        let q = self
            .ray_queries
            .get(&s.site)
            .ok_or("a ray query used before its trace")?;
        Ok((q.rq, q.traced))
    }

    fn ray_proceed(&mut self, inst: &Inst, s: Synthetic) -> Result<(), Why> {
        let (rq, _) = self.open_query(s)?;
        let (i1, i32t) = (self.s.t.i1, self.s.t.i32);
        let prev = inst
            .read(s.proceed())
            .ok_or("an unread proceed flag")?;
        let prev = self.i32_of(prev)?;
        let c = self.cur;
        let zero = self.s.m.i32(0);
        let alive = self.s.m.cmp(c, pred::NE, prev, zero);
        let (step, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(alive, step, join));
        let more = self.s.op(step, "rayQuery_Proceed.i1", Attr::NoUnwind, i1, 180, &[rq]);
        self.s.m.terminate(step, Term::Br(join));
        self.cur = join;
        let fls = self.s.m.bool(false);
        let phi = self.s.m.phi(join, i1);
        self.s.m.set_phi(phi, vec![(fls, c), (more, step)]);
        let flag = self.s.m.cast(join, Cast::ZExt, phi, i32t);
        self.write(inst, s.proceed(), flag, None);
        Ok(())
    }

    fn query_fields(&mut self, c: usize, rq: V, committed: bool) -> Vec<V> {
        let i32t = self.s.t.i32;
        let ops: [(u32, u32); 5] = [(202, 208), (214, 215), (201, 207), (203, 209), (204, 210)];
        let mut out = Vec::with_capacity(ops.len());
        for (slot, &(candidate, commit)) in ops.iter().enumerate() {
            let op = if committed { commit } else { candidate };
            let mut v = self.s.op(c, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, op, &[rq]);
            if slot == 3 {
                let eight = self.s.m.i32(8);
                v = self.s.m.bin(c, Bin::Shl, v, eight);
            }
            out.push(v);
        }
        out
    }

    fn query_barycentrics(&mut self, c: usize, rq: V, committed: bool) -> [V; 2] {
        let f32t = self.s.t.f32;
        let op = if committed { 194 } else { 193 };
        let (i, j) = (self.s.m.i8(0), self.s.m.i8(1));
        let bi = self.s.op(c, "rayQuery_StateVector.f32", Attr::ReadOnly, f32t, op, &[rq, i]);
        let bj = self.s.op(c, "rayQuery_StateVector.f32", Attr::ReadOnly, f32t, op, &[rq, j]);
        [bi, bj]
    }

    fn hit_kind(&mut self, c: usize, front: V) -> V {
        let (f, k) = (self.s.m.i32(0xFE), self.s.m.i32(0xFF));
        self.s.m.select(c, front, f, k)
    }

    fn ray_candidate(
        &mut self,
        inst: &Inst,
        b: usize,
        i: usize,
        s: Synthetic,
        site: &sites::Site,
    ) -> Result<(), Why> {
        let body = site.body.as_ref().ok_or("a candidate at a site without a body")?;
        let (rq, _) = self.open_query(s)?;
        let (i1, f32t) = (self.s.t.i1, self.s.t.f32);
        let guard = self.guard(b, i)?;
        let pflag = inst
            .read(s.proceed())
            .ok_or("an unread proceed flag at candidate")?;
        let pflag = self.i32_of(pflag)?;
        let zero = self.s.m.i32(0);
        let active = self.s.m.cmp(self.cur, pred::NE, pflag, zero);
        let cand_guard = match guard {
            Some(g) => Some(self.s.m.bin(self.cur, Bin::And, g, active)),
            None => Some(active),
        };
        let gate = self.begin_guarded(cand_guard);
        let c = self.cur;
        let t = self.s.op(c, "rayQuery_StateScalar.f32", Attr::ReadOnly, f32t, 199, &[rq]);
        let front = self.s.op(c, "rayQuery_StateScalar.i1", Attr::ReadOnly, i1, 191, &[rq]);
        let bary = body
            .candidates
            .iter()
            .any(|o| matches!(o.1, Meaning::BaryI | Meaning::BaryJ))
            .then(|| self.query_barycentrics(c, rq, false));
        let mut regs = Vec::new();
        let mut values = Vec::new();
        for &(reg, meaning) in body.candidates {
            let v = match meaning {
                Meaning::T => self.as_int(t),
                Meaning::HitKind => self.hit_kind(c, front),
                Meaning::Hit | Meaning::Instance => self.s.m.i32(1),
                Meaning::BaryI | Meaning::BaryJ => {
                    let [bi, bj] = bary.ok_or("barycentrics not read")?;
                    self.as_int(if meaning == Meaning::BaryI { bi } else { bj })
                }
                Meaning::Zero => zero,
                Meaning::CommittedTOrEntry => return Err("a candidate register the query cannot give"),
            };
            regs.push(Reg::V(reg.into()));
            values.push((v, zero));
        }
        for (reg, v) in s.candidate_fields().into_iter().zip(self.query_fields(c, rq, false)) {
            regs.push(reg);
            values.push((v, zero));
        }
        let out = self.end_guarded(gate, &values);
        for (reg, v) in regs.into_iter().zip(out) {
            self.write(inst, reg, v, guard);
        }
        Ok(())
    }

    fn ray_commit(
        &mut self,
        inst: &Inst,
        b: usize,
        i: usize,
        s: Synthetic,
        site: &sites::Site,
    ) -> Result<(), Why> {
        let body = site.body.as_ref().ok_or("a commit at a site without a body")?;
        let (rq, _) = self.open_query(s)?;
        let void = self.s.t.void;
        let guard = self.guard(b, i)?;
        let d = inst.read(Reg::V(body.decision.into())).ok_or("an unread decision register")?;
        let d = self.i32_of(d)?;
        let pflag = inst
            .read(s.proceed())
            .ok_or("an unread proceed flag at commit")?;
        let pflag = self.i32_of(pflag)?;
        let c = self.cur;
        let zero = self.s.m.i32(0);
        let active = self.s.m.cmp(c, pred::NE, pflag, zero);
        let (p, value) = match body.commit {
            Commit::Eq(k) => (pred::EQ, k),
            Commit::Ne(k) => (pred::NE, k),
        };
        let want = self.s.m.i32(value);
        let yes = self.s.m.cmp(c, p, d, want);
        let yes = self.s.m.bin(c, Bin::And, active, yes);
        let yes = match guard {
            Some(g) => self.s.m.bin(c, Bin::And, g, yes),
            None => yes,
        };
        let (commit, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(yes, commit, join));
        self.s.op(commit, "rayQuery_CommitNonOpaqueTriangleHit", Attr::NoUnwind, void, 182, &[rq]);
        self.s.m.terminate(commit, Term::Br(join));
        self.cur = join;
        Ok(())
    }

    fn ray_committed(
        &mut self,
        inst: &Inst,
        b: usize,
        i: usize,
        s: Synthetic,
        site: &sites::Site,
    ) -> Result<(), Why> {
        let (rq, traced) = self.open_query(s)?;
        let (i1, i32t, f32t) = (self.s.t.i1, self.s.t.i32, self.s.t.f32);
        let guard = self.guard(b, i)?;
        let c = self.cur;
        let run = match guard {
            Some(g) => self.s.m.bin(c, Bin::And, g, traced),
            None => traced,
        };
        let gate = self.begin_guarded(Some(run));
        let d = self.cur;
        let status = self.s.op(d, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 184, &[rq]);
        let one = self.s.m.i32(1);
        let hit = self.s.m.cmp(d, pred::EQ, status, one);
        let t = self.s.op(d, "rayQuery_StateScalar.f32", Attr::ReadOnly, f32t, 200, &[rq]);
        let front = self.s.op(d, "rayQuery_StateScalar.i1", Attr::ReadOnly, i1, 192, &[rq]);
        let needs_bary = site
            .outputs
            .iter()
            .any(|o| matches!(o.1, Meaning::BaryI | Meaning::BaryJ));
        let bary = needs_bary.then(|| self.query_barycentrics(d, rq, true));
        let fields = self.query_fields(d, rq, true);
        let (fls, zero, no_t) = (self.s.m.bool(false), self.s.m.i32(0), self.s.m.f32(0));
        let mut values = vec![(hit, fls), (t, no_t), (front, fls)];
        values.extend(bary.iter().flatten().map(|&v| (v, no_t)));
        values.extend(fields.iter().map(|&v| (v, zero)));
        let out = self.end_guarded(gate, &values);
        let j = self.cur;
        let (hit, t, front) = (out[0], self.as_int(out[1]), out[2]);
        let bary: Vec<V> = out[3..3 + 2 * usize::from(needs_bary)]
            .iter()
            .map(|&v| self.as_int(v))
            .collect();
        let fields: Vec<V> = out[3 + 2 * usize::from(needs_bary)..]
            .iter()
            .map(|&v| self.s.m.select(j, hit, v, zero))
            .collect();
        let kind = self.hit_kind(j, front);
        let (mut regs, mut vals) = (Vec::new(), Vec::new());
        for &(reg, meaning) in site.outputs {
            let at_e = |l: &mut Self| -> Result<V, Why> {
                let v = inst.read(Reg::V(reg.into())).ok_or("an unread output register")?;
                l.i32_of(v)
            };
            let v = match meaning {
                Meaning::Hit | Meaning::Instance => self.s.m.select(j, hit, one, zero),
                Meaning::Zero => zero,
                Meaning::CommittedTOrEntry => {
                    let e = at_e(self)?;
                    self.s.m.select(j, hit, t, e)
                }
                Meaning::HitKind => {
                    let e = at_e(self)?;
                    self.s.m.select(j, hit, kind, e)
                }
                Meaning::BaryI | Meaning::BaryJ => {
                    let e = at_e(self)?;
                    let v = bary[usize::from(meaning == Meaning::BaryJ)];
                    self.s.m.select(j, hit, v, e)
                }
                Meaning::T => return Err("an output the committed hit cannot give"),
            };
            regs.push(Reg::V(reg.into()));
            vals.push(v);
        }
        regs.extend(s.committed_fields());
        vals.extend(fields.iter().copied());
        for (reg, v) in regs.into_iter().zip(vals) {
            self.write(inst, reg, v, guard);
        }
        Ok(())
    }
}
