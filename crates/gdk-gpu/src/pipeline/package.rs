//! The whole-package pass (`macbox precompile-package`): every shader the
//! title ships (`crate::package` carves them from its shader package),
//! made ready before a run meets it, by the code a run uses, into the
//! caches a run reads:
//!
//! - every vertex, pixel, mesh and compute shader is translated into the
//!   shader cache (`crate::shader_cache`), as `Shader::translated` does
//!   when a pipeline needs it;
//! - compute shaders, which need no render state, are made into whole
//!   pipelines: converted to Metal IR and compiled into the Metal binary
//!   archives (`make::Pending`, as the run does);
//! - vertex, pixel and mesh shaders are converted to Metal IR into the
//!   bridge's IR cache, each with the root signature its stage gets in any
//!   pipeline (`super::layout`: a stage's part is its own bindings, plus
//!   the view-marks pair when any stage of the pipeline marks views, so a
//!   stage that marks none is converted both ways). Their pipelines still
//!   need render state, which only the pipeline book has
//!   (`super::precompile`).
//!
//! Not converted ahead: mesh shaders whose outputs a run translates again
//! together with their pixel shader (over Metal's limit, `translate_linked`),
//! vertex programs of rectangle lists (converted for geometry emulation),
//! and pixel programs of dual-source blending: those few are made when a
//! pipeline needs them, as before.
//!
//! Every cache is keyed by content, so a pass stopped part way loses
//! nothing: the next one finds what it made and goes on.

use std::collections::{BTreeMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use gdk_shader::emit::root::{Visibility, with_root_signature};

use super::Shader;
use super::layout::layout;
use super::make::{self, Pending};
use crate::package::{self, Entry, reason_class};

/// What one stage's shaders came to.
#[derive(Clone, Copy, Debug, Default)]
pub struct StageCount {
    /// Distinct containers of this stage.
    pub found: usize,
    /// Translated (now or by an earlier pass or run: `cached`).
    pub translated: usize,
    pub cached: usize,
    pub refused: usize,
}

/// What a pass did.
#[derive(Clone, Debug, Default)]
pub struct Report {
    /// Entries carved from the package, headers that did not check out,
    /// entries whose stream did not inflate, and the copies of a container
    /// another entry already holds.
    pub entries: usize,
    pub rejected_headers: usize,
    pub damaged: usize,
    pub duplicates: usize,
    /// Distinct containers, and each stage's.
    pub unique: usize,
    pub stages: BTreeMap<&'static str, StageCount>,
    /// Why shaders were refused, with how many (offsets left out).
    pub reasons: BTreeMap<String, usize>,
    /// Compute pipelines made (or found in the archives) and refused.
    pub compute_made: usize,
    pub compute_refused: usize,
    /// Vertex, pixel and mesh programs converted to Metal IR (root
    /// signature forms), forms the converter refused, and shaders left to
    /// their pipelines (see the module's notes).
    pub ir_converted: usize,
    pub ir_refused: usize,
    pub ir_later: usize,
    /// Why the converter refused, with how many.
    pub ir_reasons: BTreeMap<String, usize>,
    /// Not reached before the time ran out.
    pub unfinished: usize,
}

impl Report {
    pub fn translated(&self) -> usize {
        self.stages.values().map(|s| s.translated).sum()
    }

    pub fn refused(&self) -> usize {
        self.stages.values().map(|s| s.refused).sum()
    }
}

/// Where a pass is: containers done of `total`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Progress {
    pub done: usize,
    pub total: usize,
}

/// What became of one container.
struct Outcome {
    stage: &'static str,
    translated: bool,
    cached: bool,
    reason: Option<String>,
    compute: Option<bool>,
    ir_ok: usize,
    ir_refused: Vec<String>,
    ir_later: bool,
}

impl Outcome {
    fn new(stage: &'static str) -> Outcome {
        Outcome {
            stage,
            translated: false,
            cached: false,
            reason: None,
            compute: None,
            ir_ok: 0,
            ir_refused: Vec::new(),
            ir_later: false,
        }
    }
}

/// The Metal IR of a vertex, pixel or mesh shader, each root-signature form
/// its stage can have in a pipeline.
fn convert(s: &Shader, host: &gdk_shader::emit::HostShader, out: &mut Outcome) {
    let Some(m) = crate::metal::metal() else { return };
    let visibility = match s.stage {
        "vertex" => Visibility::Vertex,
        "pixel" => Visibility::Pixel,
        "mesh" => Visibility::Mesh,
        _ => return,
    };
    if s.stage == "mesh"
        && super::link_mesh_outputs()
        && gdk_shader::emit::mesh_outputs(&host.dxil)
            .is_some_and(|o| o.bytes().max(o.metal_bytes()) > super::link_mesh_over())
    {
        out.ir_later = true;
        return;
    }
    // The stage's own part, then (when it marks no views itself) with the
    // pair another stage's marks add: a stage of another visibility whose
    // own bindings `for_stage` leaves out.
    let mut forms = vec![layout(&[(host, visibility)], false, true)];
    if !host.view_marks {
        let mut marking = host.clone();
        marking.view_marks = true;
        let other = if visibility == Visibility::Pixel { Visibility::Vertex } else { Visibility::Pixel };
        forms.push(layout(&[(host, visibility), (&marking, other)], false, true));
    }
    let replaced = crate::shader_replace::code(&s.hash, s.stage, &host.dxil);
    let code = replaced.as_ref().map_or(&host.dxil, |c| &**c);
    for l in forms {
        let converted = with_root_signature(code, &l.root.for_stage(visibility).serialize())
            .and_then(|c| m.convert_only(&c).map(|_| ()));
        match converted {
            Ok(()) => out.ir_ok += 1,
            Err(e) => out.ir_refused.push(reason_class(&e)),
        }
    }
}

/// Makes one container ready.
fn prepare(bytes: Vec<u8>, metal: bool) -> Outcome {
    let Some(stage) = package::stage(&bytes) else {
        let mut o = Outcome::new("unknown");
        o.reason = Some("no DXIL program header".into());
        return o;
    };
    let mut out = Outcome::new(stage);
    if !matches!(stage, "vertex" | "pixel" | "mesh" | "compute") {
        out.reason = Some(format!("{stage} shaders are not translated"));
        return out;
    }
    let s = Arc::new(Shader::new(stage, &bytes));
    // As `Shader::translated` does, without keeping the container for the
    // pipeline book (no book is open in this pass); whether the cache had
    // it, for the counts.
    let (_, cached) = crate::shader_cache::host_shader(&bytes);
    let Some(t) = s.translated() else {
        // The cache keeps the refusal and its reason: a quick second look.
        out.reason = Some(super::translate(&bytes, None).0.err().map_or_else(|| "refused".into(), |e| reason_class(&e)));
        return out;
    };
    out.translated = true;
    out.cached = cached;
    if !metal {
        return out;
    }
    if stage == "compute" {
        let p = Pending::new(vec![s.clone()], None, super::skip_hashes());
        p.make_now();
        out.compute = Some(make::state(&p) == Some(true));
    } else {
        convert(&s, &t.host, &mut out);
    }
    out
}

/// Runs the pass over the shader package `data` on `jobs` threads, calling
/// `progress` about four times a second and starting no new shader after
/// `limit`; with `metal` (the Metal backend is on), compute pipelines and
/// Metal IR too.
pub fn run(data: &[u8], jobs: usize, limit: Duration, progress: &(dyn Fn(Progress) + Sync)) -> Report {
    let started = Instant::now();
    let scan = package::scan(data);
    let mut report = Report { entries: scan.entries.len(), rejected_headers: scan.rejected, ..Report::default() };
    let metal = crate::metal::on() && crate::metal::metal().is_some();
    tracing::info!(entries = report.entries, rejected = report.rejected_headers, metal, "precompile-package: shaders carved");
    let total = scan.entries.len();
    let seen: Mutex<HashSet<[u8; 32]>> = Mutex::new(HashSet::new());
    let results: Mutex<Vec<Outcome>> = Mutex::new(Vec::new());
    let (damaged, duplicates, done) = (AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0));
    let stop = AtomicBool::new(false);
    let finished = AtomicBool::new(false);
    // Without a log line per shader: thousands would bury the pass's own.
    let quiet = tracing::Dispatch::none();
    let work = |_: usize, bytes: Result<Vec<u8>, &'static str>| {
        tracing::dispatcher::with_default(&quiet, || {
            match bytes {
                Err(_) => {
                    damaged.fetch_add(1, Ordering::Relaxed);
                }
                Ok(bytes) => {
                    let fresh = seen.lock().unwrap_or_else(|e| e.into_inner()).insert(*blake3::hash(&bytes).as_bytes());
                    if fresh {
                        let o = prepare(bytes, metal);
                        results.lock().unwrap_or_else(|e| e.into_inner()).push(o);
                    } else {
                        duplicates.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
            done.fetch_add(1, Ordering::Relaxed);
        });
    };
    std::thread::scope(|s| {
        let entries: &[Entry] = &scan.entries;
        let (work, stop, finished) = (&work, &stop, &finished);
        s.spawn(move || {
            package::each(data, entries, jobs, stop, work);
            finished.store(true, Ordering::Relaxed);
        });
        let mut flushed = Instant::now();
        while !finished.load(Ordering::Relaxed) {
            progress(Progress { done: done.load(Ordering::Relaxed), total });
            if started.elapsed() >= limit && !stop.swap(true, Ordering::Relaxed) {
                tracing::warn!(limit_s = limit.as_secs(), "precompile-package: out of time; the next pass goes on");
            }
            if metal && flushed.elapsed() >= Duration::from_secs(30) {
                flush();
                flushed = Instant::now();
            }
            std::thread::sleep(Duration::from_millis(250));
        }
    });
    if metal {
        flush();
    }
    let d = done.load(Ordering::Relaxed);
    progress(Progress { done: d, total });
    report.unfinished = total - d;
    report.damaged = damaged.into_inner();
    report.duplicates = duplicates.into_inner();
    for o in results.into_inner().unwrap_or_else(|e| e.into_inner()) {
        report.unique += 1;
        let c = report.stages.entry(o.stage).or_default();
        c.found += 1;
        if o.translated {
            c.translated += 1;
            c.cached += usize::from(o.cached);
        } else {
            c.refused += 1;
        }
        if let Some(r) = o.reason {
            *report.reasons.entry(r).or_default() += 1;
        }
        match o.compute {
            Some(true) => report.compute_made += 1,
            Some(false) => report.compute_refused += 1,
            None => {}
        }
        report.ir_converted += o.ir_ok;
        report.ir_refused += o.ir_refused.len();
        report.ir_later += usize::from(o.ir_later);
        for r in o.ir_refused {
            *report.ir_reasons.entry(r).or_default() += 1;
        }
    }
    report
}

/// Writes the Metal archives' queued shards to disk.
fn flush() {
    if let Some(m) = crate::metal::metal() {
        let _ = m.archive_stats(true);
    }
}
