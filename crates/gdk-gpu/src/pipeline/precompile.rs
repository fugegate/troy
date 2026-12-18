//! The ahead-of-time pass (`macbox precompile`): the pipelines in the book
//! (`super::book`) made once, without the title, by the code a run makes
//! them with: translated into the shader cache, converted into the Metal IR
//! cache and compiled into the Metal binary archives (or the D3D12 pipeline
//! library), so the run that follows finds them there.
//!
//! Order: the pipelines runs drew or dispatched with first, in the order
//! they were first used (boot and menus first), then those the title only
//! created, in the order it created them (`MACBOX_PRECOMPILE_CREATED=0`
//! leaves those to the run's idle workers, `super::make`). On every core:
//! the title is not running yet.
//!
//! Work is shared as far as the caches allow:
//! - a pipeline is built when a worker takes it, from containers shared by
//!   content with the pipelines being made at the same time, so a shader is
//!   translated once (later pipelines find it in the shader cache) and the
//!   pass holds only what its workers are making;
//! - pipelines whose Metal pipeline is the same (they differ only in depth,
//!   stencil or rasterizer state, `super::metal::metal_key`) are compiled
//!   once: the run finds the others in the archives;
//! - with `MACBOX_PRECOMPILE_IDENTITY` (set by `tools/macos/run.sh` to what
//!   the caches depend on), the keys made are listed in `precompiled.txt`
//!   beside the book, and a later pass for the same caches (one cut short by
//!   its time limit) starts where that one stopped.
//!
//! A pipeline whose containers are missing, or whose key does not come out
//! the same from what the book holds (a book of another build), is skipped
//! and counted. The Metal archives are written every 30 s, so a pass that is
//! stopped keeps what it made.

use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use super::Shader;
use super::book::{self, BOOK_FILE, Entry, created_too, done_keys, plan};
use super::host::GraphicsState;
use super::make::{self, Pending};

/// The list of keys made, beside the book.
const DONE_FILE: &str = "precompiled.txt";

/// What a pass did.
#[derive(Clone, Copy, Debug, Default)]
pub struct Report {
    /// Pipelines in the book, and of those the ones some run used.
    pub recorded: usize,
    pub used: usize,
    /// Left out as made by an earlier pass for the same caches, and those
    /// this pass was to make (used ones first: `planned_used` of them).
    pub already: usize,
    pub planned: usize,
    pub planned_used: usize,
    /// Made (or found in the caches), refused, skipped (containers missing
    /// or another build's key), and the same Metal pipeline as one made.
    pub made: usize,
    pub refused: usize,
    pub skipped: usize,
    pub same_metal: usize,
    /// Not reached before the time ran out: used, and only created.
    pub unfinished_used: usize,
    pub unfinished_created: usize,
    /// Book lines dropped as damaged or redundant (the book is rewritten
    /// without them).
    pub dropped_lines: usize,
}

impl Report {
    pub fn unfinished(&self) -> usize {
        self.unfinished_used + self.unfinished_created
    }
}

/// Where a pass is: pipelines done of `total`, the first `used` of which
/// are those runs used.
#[derive(Clone, Copy, Debug, Default)]
pub struct Progress {
    pub done: usize,
    pub total: usize,
    pub used: usize,
}

/// Rewrites the book compacted when a fair part of it is dropped or
/// redundant lines (repeated uses, one line per run). Before the title
/// starts: the run appends to it.
fn compact_book(dir: &Path, b: &book::Book) {
    if b.dropped == 0 && b.redundant < 1000.max(b.entries.len() / 4) {
        return;
    }
    let tmp = dir.join(format!("{BOOK_FILE}.{}.tmp", std::process::id()));
    if std::fs::write(&tmp, book::compact(b)).is_err() || std::fs::rename(&tmp, dir.join(BOOK_FILE)).is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
}

/// What the workers share.
struct Shared<'a> {
    dir: &'a Path,
    entries: &'a [Entry],
    /// Containers of the pipelines being made, by content.
    shaders: Mutex<HashMap<[u8; 32], Weak<Shader>>>,
    /// Metal pipelines made or being made.
    metal: Mutex<HashSet<[u8; 32]>>,
    done_file: Mutex<Option<std::fs::File>>,
}

/// What became of one pipeline.
enum Outcome {
    Made,
    Refused,
    Skipped,
    SameMetal,
}

impl Shared<'_> {
    fn shader(&self, stage: &'static str, full: &[u8; 32]) -> Option<Arc<Shader>> {
        if let Some(s) = self.shaders.lock().unwrap_or_else(|e| e.into_inner()).get(full).and_then(Weak::upgrade) {
            return (s.stage == stage).then_some(s);
        }
        let bytes = crate::read_file(&book::container_path(self.dir, full)).ok()?;
        if blake3::hash(&bytes).as_bytes() != full {
            return None;
        }
        let s = Arc::new(Shader::new(stage, &bytes));
        let mut map = self.shaders.lock().unwrap_or_else(|e| e.into_inner());
        map.retain(|_, w| w.strong_count() > 0);
        map.insert(*full, Arc::downgrade(&s));
        Some(s)
    }

    /// Makes entry `e` (built here, let go after).
    fn make(&self, e: &Entry) -> Outcome {
        let list: Option<Vec<Arc<Shader>>> = e.shaders.iter().map(|(stage, full)| self.shader(stage, full)).collect();
        let graphics = match &e.state {
            Some(words) => GraphicsState::decode(words).map(|g| Some(Box::new(g))),
            None => Some(None),
        };
        let (Some(list), Some(graphics)) = (list, graphics) else {
            return Outcome::Skipped;
        };
        if crate::metal::on()
            && let Some(k) = super::metal::metal_key(&list, graphics.as_deref())
            && !self.metal.lock().unwrap_or_else(|e| e.into_inner()).insert(k)
        {
            self.note_done(&e.key);
            return Outcome::SameMetal;
        }
        let p = Pending::new(list, graphics, super::skip_hashes());
        if p.key != e.key {
            return Outcome::Skipped;
        }
        p.make_now();
        self.note_done(&e.key);
        if make::state(&p) == Some(true) { Outcome::Made } else { Outcome::Refused }
    }

    fn note_done(&self, key: &str) {
        let mut f = self.done_file.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(file) = f.as_mut()
            && file.write_all(format!("{key}\n").as_bytes()).is_err()
        {
            *f = None;
        }
    }
}

/// Runs the pass over the book in `dir` (the `pipelines` folder that
/// `super::use_pipeline_cache` was given) on `jobs` threads, calling
/// `progress` about four times a second, and stopping new work after
/// `limit`.
pub fn run(dir: &Path, jobs: usize, limit: Duration, progress: &(dyn Fn(Progress) + Sync)) -> Report {
    let text = crate::read_file(&dir.join(BOOK_FILE)).unwrap_or_default();
    let b = book::read(&String::from_utf8_lossy(&text));
    drop(text);
    compact_book(dir, &b);
    let (used, _) = b.counts();
    let mut report = Report { recorded: b.entries.len(), used, dropped_lines: b.dropped + b.redundant, ..Report::default() };
    let identity = std::env::var("MACBOX_PRECOMPILE_IDENTITY").ok().filter(|v| !v.trim().is_empty());
    let done_path = dir.join(DONE_FILE);
    let done = identity
        .as_deref()
        .map(|id| done_keys(&String::from_utf8_lossy(&crate::read_file(&done_path).unwrap_or_default()), id.trim()))
        .unwrap_or_default();
    let created = created_too(std::env::var("MACBOX_PRECOMPILE_CREATED").ok().as_deref());
    let (todo, planned_used) = plan(&b.entries, &done, created);
    report.already = b.entries.iter().filter(|e| done.contains(&e.key)).count();
    report.planned = todo.len();
    report.planned_used = planned_used;
    // The done list: kept on for the same caches, started again for others.
    let done_file = identity.as_deref().and_then(|id| {
        if done.is_empty() {
            std::fs::write(&done_path, format!("identity {}\n", id.trim())).ok()?;
        }
        std::fs::OpenOptions::new().append(true).open(&done_path).ok()
    });
    tracing::info!(
        recorded = report.recorded,
        used = report.used,
        already = report.already,
        planned = report.planned,
        planned_used,
        created_too = created,
        "precompile: pipelines to make (used ones first)"
    );
    let shared = Shared {
        dir,
        entries: &b.entries,
        shaders: Mutex::new(HashMap::new()),
        metal: Mutex::new(HashSet::new()),
        done_file: Mutex::new(done_file),
    };
    let total = todo.len();
    let next = AtomicUsize::new(0);
    let done_n = AtomicUsize::new(0);
    let stop = AtomicBool::new(false);
    let counts: [AtomicUsize; 4] = Default::default();
    let started = Instant::now();
    // Without a log line per shader and pipeline: thousands would bury the
    // pass's own lines.
    let quiet = tracing::Dispatch::none();
    let finish = |report: &mut Report| {
        let d = done_n.load(Ordering::Relaxed);
        report.made = counts[0].load(Ordering::Relaxed);
        report.refused = counts[1].load(Ordering::Relaxed);
        report.skipped = counts[2].load(Ordering::Relaxed);
        report.same_metal = counts[3].load(Ordering::Relaxed);
        // Workers take pipelines in order, so about the first `d` are done.
        report.unfinished_used = planned_used.saturating_sub(d);
        report.unfinished_created = (total - planned_used).saturating_sub(d.saturating_sub(planned_used));
    };
    std::thread::scope(|s| {
        let workers: Vec<_> = (0..jobs.clamp(1, 64).min(total.max(1)))
            .map(|i| {
                let (todo, shared, next, done_n, stop, counts, quiet) = (&todo, &shared, &next, &done_n, &stop, &counts, &quiet);
                std::thread::Builder::new()
                    .name(format!("gdk-precompile-{i}"))
                    .spawn_scoped(s, move || {
                        tracing::dispatcher::with_default(quiet, || {
                            while !stop.load(Ordering::Relaxed) {
                                let Some(&at) = todo.get(next.fetch_add(1, Ordering::Relaxed)) else { break };
                                let which = match shared.make(&shared.entries[at]) {
                                    Outcome::Made => 0,
                                    Outcome::Refused => 1,
                                    Outcome::Skipped => 2,
                                    Outcome::SameMetal => 3,
                                };
                                counts[which].fetch_add(1, Ordering::Relaxed);
                                done_n.fetch_add(1, Ordering::Relaxed);
                            }
                        })
                    })
            })
            .filter_map(Result::ok)
            .collect();
        let mut flushed = Instant::now();
        loop {
            progress(Progress { done: done_n.load(Ordering::Relaxed), total, used: planned_used });
            if workers.iter().all(|w| w.is_finished()) {
                break;
            }
            if started.elapsed() >= limit && !stop.swap(true, Ordering::Relaxed) {
                tracing::warn!(
                    limit_s = limit.as_secs(),
                    done = done_n.load(Ordering::Relaxed),
                    total,
                    "precompile: out of time; the rest is made by the run"
                );
            }
            // Pipelines already being made when the time ran out get a little
            // longer; one stuck in Metal's compiler is left behind.
            if stop.load(Ordering::Relaxed) && started.elapsed() >= limit + Duration::from_secs(30) {
                break;
            }
            if flushed.elapsed() >= Duration::from_secs(30) {
                flush(false);
                flushed = Instant::now();
            }
            std::thread::sleep(Duration::from_millis(250));
        }
        if workers.iter().all(|w| w.is_finished()) {
            for w in workers {
                let _ = w.join();
            }
        } else {
            // Scoped threads would be joined here: end the process instead,
            // with what was made written to disk.
            finish(&mut report);
            flush(true);
            eprintln!("precompile: stopped with pipelines stuck in the compiler: {report:?}");
            std::process::exit(4);
        }
    });
    finish(&mut report);
    flush(true);
    report
}

/// Writes what is pending to disk: the Metal archives' queued shards, or
/// the D3D12 pipeline library; `last` logs the archives' counters.
fn flush(last: bool) {
    if crate::metal::on() {
        if let Some(m) = crate::metal::metal() {
            let a = m.archive_stats(true);
            if last {
                tracing::info!(
                    hits = a.hits,
                    misses = a.misses,
                    shards_written = a.shards_written,
                    save_failures = a.save_failures,
                    rename_failures = a.rename_failures,
                    add_failures = a.add_failures,
                    rebuilds = a.rebuilds,
                    offenders = a.offenders,
                    "precompile: Metal pipeline archives written"
                );
            }
        }
    } else {
        super::library::save(true);
    }
}
