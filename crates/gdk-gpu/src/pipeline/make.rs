//! Workers translate and compile pipelines outside the recording thread.
//!
//! A first use queues the pipeline and waits for it within a budget per
//! frame, so the cheap ones (menus, one-off passes such as a colour-grading
//! bake) are there at once as before; past the budget a draw or dispatch
//! whose pipeline is not ready is dropped, as an untranslated one is.
//! Pipelines a draw waits for go ahead of those started early (at the
//! title's creation, because an earlier run drew them).
//!
//! Full-screen passes can opt into separate workers and a longer wait (see
//! [`screen`], from upstream 18e57db).
//!
//! The pipelines the title creates and no draw has asked for yet go into a
//! third queue (`MACBOX_PIPELINE_IDLE`, [`super::gate::Idle`]): workers of
//! their own at the lowest priority make them while no draw waits and
//! nothing else is queued, so a new scene's pipelines are made (or in the
//! caches) before its first frame. A draw that needs one an idle worker is
//! making raises that worker's priority until it is done.
//!
//! shortcut: the budget (half a second of waiting per title frame) is a
//! guess; a pass the title runs only once and whose pipeline takes longer
//! is lost.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::Shader;
use super::host::{GraphicsState, HostPipeline};
use super::screen;

/// What a host pipeline is made from, and the host pipeline once made.
pub(crate) struct Pending {
    shaders: Vec<Arc<Shader>>,
    pub(crate) graphics: Option<Box<GraphicsState>>,
    queued: AtomicBool,
    /// Whether it went into the queue of pipelines a draw waits for, and
    /// whether a worker took it (it may be in both queues).
    now: AtomicBool,
    taken: AtomicBool,
    made: OnceLock<Option<HostPipeline>>,
    /// The Metal pipeline (`MACBOX_GPU=metal`), made where `made` is.
    metal: OnceLock<Option<super::metal::MetalPipeline>>,
    /// A pass over the screen (see [`screen`]).
    screen: bool,
    /// Its shader named by `MACBOX_SKIP_PIPELINES`, if one is: it has no
    /// host pipeline and is never queued.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) skipped_shader: Option<String>,
    /// What identifies it across runs (shader containers and state), and
    /// whether a draw has used it yet.
    pub(crate) key: String,
    used: AtomicBool,
    /// First title frame on which a draw waited for this pipeline (`u64::MAX`
    /// before any wait), so quiet-queue first-use waits do not repeat across
    /// frames for multi-second outlier shaders.
    first_wait_frame: AtomicU64,
    /// Whether it went into the idle queue, whether it was counted out of
    /// [`WAITING`] again ([`counted_done`]), and the idle worker making it
    /// (its index plus one; 0: none).
    idle: AtomicBool,
    uncounted: AtomicBool,
    maker: AtomicUsize,
}

// SAFETY: D3D12 objects are free-threaded; the graphics state (whose input
// elements point into its own names) is only read after creation.
unsafe impl Send for Pending {}
// SAFETY: as above.
unsafe impl Sync for Pending {}

impl Pending {
    pub(crate) fn new(
        shaders: Vec<Arc<Shader>>,
        graphics: Option<Box<GraphicsState>>,
        skip_hashes: &[String],
    ) -> Pending {
        let key = key(&shaders, graphics.as_deref());
        #[cfg(feature = "diagnostics")]
        log("created", &key, || {
            let state = graphics.as_ref().map(|g| g.describe()).unwrap_or_default();
            format!("{shaders:?}\t{state}")
        });
        let skipped_shader = super::skipped_shader(&shaders, skip_hashes).map(str::to_owned);
        let made = OnceLock::new();
        // Publish the completed result before the pipeline can be queued.
        if skipped_shader.is_some() {
            let _ = made.set(None);
        }
        Pending {
            screen: screen::budget().is_some() && screen_pass(&shaders, graphics.as_deref()),
            key,
            shaders,
            graphics,
            queued: AtomicBool::new(false),
            now: AtomicBool::new(false),
            taken: AtomicBool::new(false),
            made,
            metal: OnceLock::new(),
            skipped_shader,
            used: AtomicBool::new(false),
            first_wait_frame: AtomicU64::new(u64::MAX),
            idle: AtomicBool::new(false),
            uncounted: AtomicBool::new(false),
            maker: AtomicUsize::new(0),
        }
    }

    /// Makes it on this thread now (the ahead-of-time pass,
    /// `super::precompile`), unless it is made already.
    pub(super) fn make_now(&self) {
        if self.made.get().is_none() && !self.taken.swap(true, Ordering::Relaxed) {
            self.make();
        }
    }

    fn make(&self) {
        let make_started = Instant::now();
        self.make_timed();
        MAKE_US.fetch_add(make_started.elapsed().as_micros() as u64, Ordering::Relaxed);
    }

    fn make_timed(&self) {
        self.made.get_or_init(|| {
            let (started, cpu) = (Instant::now(), super::thread_cpu());
            if crate::metal::on() {
                let made = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    super::metal::MetalPipeline::new(&self.shaders, self.graphics.as_deref())
                })) {
                    Ok(m) => m,
                    Err(e) => {
                        let msg = e
                            .downcast_ref::<&str>()
                            .copied()
                            .or_else(|| e.downcast_ref::<String>().map(String::as_str))
                            .unwrap_or("?");
                        tracing::error!(shaders = ?self.shaders, panic = msg, "metal pipeline panicked");
                        None
                    }
                };
                tracing::debug!(
                    shaders = ?self.shaders,
                    ms = started.elapsed().as_millis() as u64,
                    made = made.is_some(),
                    "metal pipeline made"
                );
                let _ = self.metal.set(made);
                return None;
            }
            let made = HostPipeline::new(&self.shaders, self.graphics.as_deref());
            #[cfg(feature = "diagnostics")]
            log_built(&self.key);
            let (user, kernel) = super::thread_cpu_since(cpu);
            tracing::debug!(
                shaders = ?self.shaders,
                ms = started.elapsed().as_millis() as u64,
                user_ms = user,
                kernel_ms = kernel,
                "pipeline made"
            );
            made
        });
        let (lock, done) = &DONE;
        let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
        done.notify_all();
    }
}

/// Whether a pipeline is a pass over the screen (see [`screen`]): a vertex
/// shader without vertex input or depth. Mesh pipelines have no vertex input
/// either and are not meant.
fn screen_pass(shaders: &[Arc<Shader>], graphics: Option<&GraphicsState>) -> bool {
    shaders.iter().any(|s| s.stage == "vertex") && graphics.is_some_and(GraphicsState::screen_pass)
}

/// What identifies a title pipeline across runs: its shader containers
/// and graphics state.
pub(crate) fn key(shaders: &[Arc<Shader>], graphics: Option<&GraphicsState>) -> String {
    let mut key = blake3::Hasher::new();
    for s in shaders {
        key.update(s.stage.as_bytes());
        key.update(s.hash.as_bytes());
    }
    key.update(graphics.map(|g| g.describe()).unwrap_or_default().as_bytes());
    key.finalize().to_hex()[..32].to_owned()
}

/// Why a pipeline has no host pipeline (diagnostics): its shaders that do
/// not translate, else "refused" or "being made"; `None` if it has one.
#[cfg(feature = "diagnostics")]
pub(crate) fn missing(p: &Pending) -> Option<String> {
    match p.made.get() {
        Some(Some(_)) => None,
        None => Some("being made".into()),
        Some(None) => {
            let failed: Vec<String> = p
                .shaders
                .iter()
                .filter(|s| matches!(s.translated.get(), Some(None)))
                .map(|s| format!("{} {}", s.stage, s.hash))
                .collect();
            Some(if failed.is_empty() {
                format!("refused {:?}", p.shaders)
            } else {
                failed.join(" + ")
            })
        }
    }
}

/// Logs the library name of the host pipeline this thread just made or
/// loaded for `key` (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn log_built(key: &str) {
    if let Some((name, loaded)) = super::library::LAST.take() {
        log("built", key, || format!("{name}\t{}", if loaded { "loaded" } else { "made" }));
    }
}

/// `MACBOX_PIPELINE_LOG=<file>` (diagnostics): a line per title pipeline
/// key created (`created`, its shaders, its state as described) and first
/// drawn or dispatched with (`used`), and its host pipeline's library name
/// once made or loaded (`built`, also from the pre-build), to compare what
/// a run creates with what the pre-build makes.
#[cfg(feature = "diagnostics")]
fn log(what: &str, key: &str, rest: impl FnOnce() -> String) {
    use std::collections::HashSet;
    use std::io::Write;
    static LOG: Mutex<Option<(std::fs::File, HashSet<String>)>> = Mutex::new(None);
    static PATH: OnceLock<Option<std::ffi::OsString>> = OnceLock::new();
    let Some(path) = PATH.get_or_init(|| std::env::var_os("MACBOX_PIPELINE_LOG")) else {
        return;
    };
    let mut log = LOG.lock().unwrap_or_else(|e| e.into_inner());
    if log.is_none() {
        if let Err(error) = gdk_core::ensure_outside_repo(std::path::Path::new(path)) {
            tracing::warn!(%error, "pipeline log refused");
            return;
        }
        *log = std::fs::File::create(path).ok().map(|f| (f, HashSet::new()));
    }
    let Some((file, seen)) = log.as_mut() else { return };
    if seen.insert(format!("{what} {key}")) {
        let _ = writeln!(file, "{what}\t{key}\t{}", rest());
    }
}

/// Signalled whenever a worker has made a pipeline.
static DONE: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());

/// Waiting allowed per title frame, over all threads.
const BUDGET: Duration = Duration::from_millis(500);

/// Default live-gameplay (`frame >= 300`) wait budgets in ms when no explicit
/// override is set:
/// - Quiet/streaming first frame (`waiting <= BURST_QUEUE`): wait longer so
///   single or small parallel batches of new pipelines finish in-frame instead
///   of dropping geometry for one frame.
/// - Compile burst (`waiting > BURST_QUEUE`) or subsequent frames of a slow
///   outlier shader: fall back to the tight floor so gameplay stays responsive
///   while background workers drain the queue.
const GRAPHICS_QUIET_MS: u64 = 80;
const COMPUTE_QUIET_MS: u64 = 100;
const GRAPHICS_BURST_MS: u64 = 12;
const COMPUTE_BURST_MS: u64 = 20;
const BURST_QUEUE: u64 = 8;

/// Optional user override for non-screen graphics pipelines during live
/// gameplay (`MACBOX_GRAPHICS_BUDGET_MS`).
fn graphics_budget_override() -> Option<u64> {
    static MS: OnceLock<Option<u64>> = OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("MACBOX_GRAPHICS_BUDGET_MS")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
    })
}

/// Optional user override for compute pipelines during live gameplay
/// (`MACBOX_COMPUTE_BUDGET_MS`).
fn compute_budget_override() -> Option<u64> {
    static MS: OnceLock<Option<u64>> = OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("MACBOX_COMPUTE_BUDGET_MS")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
    })
}

/// Per-frame wait budget for a non-screen pipeline.
fn live_budget(
    graphics: bool,
    frame: u64,
    first_frame: bool,
    waiting: u64,
    override_ms: Option<u64>,
) -> Duration {
    if frame < 300 {
        return BUDGET;
    }
    if let Some(ms) = override_ms {
        return Duration::from_millis(ms);
    }
    let ms = if first_frame && waiting <= BURST_QUEUE {
        if graphics { GRAPHICS_QUIET_MS } else { COMPUTE_QUIET_MS }
    } else if graphics {
        GRAPHICS_BURST_MS
    } else {
        COMPUTE_BURST_MS
    };
    Duration::from_millis(ms)
}

/// How long a graphics pipeline's first use may wait for it now, as
/// [`wait`] allows one on its first waited frame: for work made outside
/// the make queues (the rectangle-list form, `super::metal`).
pub(crate) fn first_use_budget() -> Duration {
    live_budget(true, crate::frame::current(), true, WAITING.load(Ordering::Relaxed), graphics_budget_override())
}

/// Pipelines queued and not made yet.
static WAITING: AtomicU64 = AtomicU64::new(0);

/// Uses skipped because the pipeline was still compiling when the frame's wait
/// budget ran out (not refused or explicitly skipped via `MACBOX_SKIP_PIPELINES`).
static PENDING_SKIPS: AtomicU64 = AtomicU64::new(0);

/// Draws and dispatches that waited for a pipeline, their total and their
/// longest wait in microseconds (for the `metal pipeline archive` line).
static DRAW_WAITS: AtomicU64 = AtomicU64::new(0);
static DRAW_WAIT_US: AtomicU64 = AtomicU64::new(0);
static DRAW_WAIT_MAX_US: AtomicU64 = AtomicU64::new(0);

fn note_wait(us: u64) {
    if us > 0 {
        DRAW_WAITS.fetch_add(1, Ordering::Relaxed);
        DRAW_WAIT_US.fetch_add(us, Ordering::Relaxed);
        DRAW_WAIT_MAX_US.fetch_max(us, Ordering::Relaxed);
        LAST_WAIT_MS.store(since_start_ms(), Ordering::Relaxed);
    }
}

/// When a draw last waited for a pipeline ([`since_start_ms`]).
static LAST_WAIT_MS: AtomicU64 = AtomicU64::new(0);

/// Milliseconds since this module first looked at the clock (never 0).
fn since_start_ms() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64 + 1
}

pub(crate) fn draw_wait_stats() -> (u64, u64, u64) {
    (
        DRAW_WAITS.load(Ordering::Relaxed),
        DRAW_WAIT_US.load(Ordering::Relaxed),
        DRAW_WAIT_MAX_US.load(Ordering::Relaxed),
    )
}

/// Non-screen pipeline workers started, and of those the ones that only take
/// pipelines a draw waits for.
static WORKERS_STARTED: AtomicU64 = AtomicU64::new(0);
static DEMAND_WORKERS_STARTED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn workers() -> (u64, u64) {
    (WORKERS_STARTED.load(Ordering::Relaxed), DEMAND_WORKERS_STARTED.load(Ordering::Relaxed))
}

/// Time workers (and threads with no worker) spent in [`Pending::make`],
/// microseconds.
static MAKE_US: AtomicU64 = AtomicU64::new(0);

/// [`MAKE_US`] and the non-screen queues' lengths: pipelines draws wait
/// for, and early starts.
pub(crate) fn make_stats() -> (u64, u64, u64) {
    let queues = QUEUES[0].0.lock().unwrap_or_else(|e| e.into_inner());
    (MAKE_US.load(Ordering::Relaxed), queues[0].len() as u64, queues[1].len() as u64)
}

/// Pipelines queued and not made yet (for the frame line).
pub(crate) fn waiting() -> u64 {
    WAITING.load(Ordering::Relaxed)
}

/// Pending-compile skips since the last call (for the frame summary).
pub(crate) fn take_pending_skips() -> u64 {
    PENDING_SKIPS.swap(0, Ordering::Relaxed)
}

/// The host pipeline if it is made (or is made within the frame's budget);
/// queues it on first use.
pub(crate) fn ready(p: &Arc<Pending>) -> Option<&HostPipeline> {
    // Listed for an early start in later runs from its first use, made or
    // not: one a run never got made is the one it should start early.
    let first = !p.used.swap(true, Ordering::Relaxed);
    if first {
        super::library::note_used(&p.key);
        super::book::note(&p.key, &p.shaders, p.graphics.as_deref());
        #[cfg(feature = "diagnostics")]
        log("used", &p.key, String::new);
    }
    let frame = crate::frame::current();
    if p.made.get().is_none() {
        // Ahead of every early start and idle pipeline, on the workers that
        // take only what a draw waits for.
        start(p, true);
        let started = Instant::now();
        wait(p, frame);
        let made = p.made.get().is_some();
        if !made {
            PENDING_SKIPS.fetch_add(1, Ordering::Relaxed);
        }
        if first && in_gameplay(frame) {
            note_first_use(Some((started.elapsed().as_micros() as u64, made, super::book::known(&p.key))));
        }
    } else if first && p.skipped_shader.is_none() && in_gameplay(frame) {
        note_first_use(None);
    }
    p.made.get()?.as_ref()
}

/// Whether title frame `frame` is gameplay: past the boot frames, and not
/// loading as the compile gate counts it.
fn in_gameplay(frame: u64) -> bool {
    let waiting = WAITING.load(Ordering::Relaxed);
    match super::gate::gate() {
        Some(g) => !g.loading(frame, waiting),
        None => frame >= 300,
    }
}

/// First uses in gameplay since the last summary, and when it was.
static HOLDS: Mutex<(super::gate::Holds, Option<Instant>)> =
    Mutex::new((super::gate::Holds { ready: 0, held: 0, unknown: 0, late: 0, held_us: 0, max_us: 0 }, None));

/// A first use in gameplay: its pipeline made (`None`), or the wait for it
/// (microseconds, whether made by then, whether the book held it).
fn note_first_use(hold: Option<(u64, bool, bool)>) {
    {
        let mut h = HOLDS.lock().unwrap_or_else(|e| e.into_inner());
        match hold {
            None => h.0.ready(),
            Some((us, made, known)) => h.0.held(us, made, known),
        }
    }
    summary();
}

/// Once a minute at most, when anything happened: a line with the first
/// uses in gameplay and the idle workers' progress.
fn summary() {
    static IDLE_MADE_SAID: AtomicU64 = AtomicU64::new(0);
    let (holds, secs) = {
        let mut h = HOLDS.lock().unwrap_or_else(|e| e.into_inner());
        let last = *h.1.get_or_insert_with(Instant::now);
        if last.elapsed() < super::gate::SUMMARY_EVERY {
            return;
        }
        h.1 = Some(Instant::now());
        (std::mem::take(&mut h.0), last.elapsed().as_secs())
    };
    let idle = idle_stats();
    if holds.any() || IDLE_MADE_SAID.swap(idle.0, Ordering::Relaxed) != idle.0 {
        let (created, new_to_book) = super::book::created_counts();
        tracing::info!(
            created,
            new_to_book,
            ready = holds.ready,
            held = holds.held,
            never_seen = holds.unknown,
            not_made = holds.late,
            held_ms = holds.held_us / 1000,
            longest_ms = holds.max_us / 1000,
            idle_made = idle.0,
            idle_left = idle.2,
            "pipeline summary: {}",
            holds.line(secs, idle)
        );
    }
}

/// The Metal pipeline (`MACBOX_GPU=metal`), queued on first use and waited for
/// within the per-frame budget just like [`ready`].
pub(crate) fn ready_metal(p: &Arc<Pending>) -> Option<&super::metal::MetalPipeline> {
    let _ = ready(p);
    p.metal.get()?.as_ref()
}

/// Starts making `p` now, without waiting for it.
pub(crate) fn begin(p: &Arc<Pending>) {
    if !p.shaders.is_empty() {
        start(p, false);
    }
}

/// Whether `p`'s host pipeline is made (`Some(true)`), refused or not
/// translated (`Some(false)`), or not yet (`None`); never waits.
pub(crate) fn state(p: &Pending) -> Option<bool> {
    if crate::metal::on() {
        return p.made.get().map(|_| p.metal.get().is_some_and(Option::is_some));
    }
    p.made.get().map(Option::is_some)
}

/// Queues `p` for the workers: once, and once more ahead of the early
/// starts if a draw waits for it (`now`) while it is still queued.
fn start(p: &Arc<Pending>, now: bool) {
    if let Some(now) = enqueue(p, now) {
        queue(p.clone(), now);
    }
}

/// Which queue `p` goes into now (true: the one draws wait for), if any.
fn enqueue(p: &Pending, now: bool) -> Option<bool> {
    let first = !p.queued.swap(true, Ordering::SeqCst);
    if first {
        PEAK.fetch_max(WAITING.fetch_add(1, Ordering::Relaxed) + 1, Ordering::Relaxed);
        if p.screen {
            screen::queued();
        }
        // Made meanwhile by an idle worker: counted out again at once.
        if p.made.get().is_some() {
            counted_done(p);
            return None;
        }
    }
    let ahead = now && !p.now.swap(true, Ordering::Relaxed);
    (first || ahead && !p.taken.load(Ordering::Relaxed)).then_some(ahead)
}

/// At the title's creation of a pipeline: starts it at once if an earlier
/// run drew with it (during loading, so the world's first frames find it).
pub(crate) fn early(p: &Arc<Pending>) {
    super::library::note_created(&p.key);
    super::book::note_created(&p.key, &p.shaders, p.graphics.as_deref());
    if p.made.get().is_some() || p.shaders.is_empty() {
        return;
    }
    if super::library::wanted_early(&p.key) {
        super::library::EARLY.fetch_add(1, Ordering::Relaxed);
        start(p, false);
    } else {
        idle(p);
    }
}

/// Waits for `p` while frame `frame` has budget left.
fn wait(p: &Pending, frame: u64) {
    boost(p);
    if p.screen && wait_long(p) {
        return;
    }
    let graphics = p.graphics.is_some();
    let override_ms = if graphics { graphics_budget_override() } else { compute_budget_override() };
    if override_ms.is_none()
        && let Some(g) = super::gate::gate()
    {
        gated(p, &g, frame);
        return;
    }
    static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
    static WAITED_US: AtomicU64 = AtomicU64::new(0);
    if FRAME.swap(frame, Ordering::Relaxed) != frame {
        WAITED_US.store(0, Ordering::Relaxed);
    }
    let first_frame = match p.first_wait_frame.compare_exchange(
        u64::MAX,
        frame,
        Ordering::Relaxed,
        Ordering::Relaxed,
    ) {
        Ok(_) => true,
        Err(prev) => prev == frame,
    };
    let budget = live_budget(graphics, frame, first_frame, WAITING.load(Ordering::Relaxed), override_ms);
    let left = budget.saturating_sub(Duration::from_micros(WAITED_US.load(Ordering::Relaxed)));
    if left.is_zero() {
        return;
    }
    let started = Instant::now();
    let (lock, done) = &DONE;
    let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
    while p.made.get().is_none() {
        let rest = left.saturating_sub(started.elapsed());
        if rest.is_zero() {
            break;
        }
        held = done
            .wait_timeout(held, rest)
            .unwrap_or_else(|e| e.into_inner())
            .0;
    }
    let us = started.elapsed().as_micros() as u64;
    WAITED_US.fetch_add(us, Ordering::Relaxed);
    note_wait(us);
}

/// The compile gate's wait (see [`super::gate`]): for `p` within what is
/// left of the present's allowance, and on a loading present's first wait
/// also for the queue to drain.
fn gated(p: &Pending, g: &super::gate::Gate, frame: u64) {
    static PRESENT: AtomicU64 = AtomicU64::new(u64::MAX);
    static WAITED_US: AtomicU64 = AtomicU64::new(0);
    static DRAINED: AtomicBool = AtomicBool::new(false);
    let present = crate::queue::presented();
    if PRESENT.swap(present, Ordering::Relaxed) != present {
        WAITED_US.store(0, Ordering::Relaxed);
        DRAINED.store(false, Ordering::Relaxed);
    }
    let queued = WAITING.load(Ordering::Relaxed);
    let loading = g.loading(frame, queued);
    let left = g.left(loading, Duration::from_micros(WAITED_US.load(Ordering::Relaxed)));
    if left.is_zero() {
        return;
    }
    let started = Instant::now();
    let (lock, done) = &DONE;
    let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
    while p.made.get().is_none() {
        let rest = left.saturating_sub(started.elapsed());
        if rest.is_zero() {
            break;
        }
        held = done.wait_timeout(held, rest).unwrap_or_else(|e| e.into_inner()).0;
    }
    // Then the rest of what the title has queued, once per present: the
    // loading screen stays up until it is made, not the world's first frames.
    let drain = g.drain_for(loading, left.saturating_sub(started.elapsed()));
    let mut drained = false;
    if p.made.get().is_some() && !drain.is_zero() && !DRAINED.swap(true, Ordering::Relaxed) {
        let from = Instant::now();
        while WAITING.load(Ordering::Relaxed) > 0 {
            let rest = drain.saturating_sub(from.elapsed());
            if rest.is_zero() {
                break;
            }
            // Short slices: a worker counts a pipeline out of `WAITING`
            // just after it signals.
            held = done.wait_timeout(held, rest.min(Duration::from_millis(50))).unwrap_or_else(|e| e.into_inner()).0;
        }
        drained = true;
    }
    drop(held);
    let us = started.elapsed().as_micros() as u64;
    WAITED_US.fetch_add(us, Ordering::Relaxed);
    note_wait(us);
    if us >= 500_000 {
        tracing::info!(
            ms = us / 1000,
            loading,
            queued,
            left = WAITING.load(Ordering::Relaxed),
            drained,
            made = p.made.get().is_some(),
            "compile gate: held the title for its pipelines"
        );
    }
}

/// A screen pass's own wait (see [`screen`]): for `p`, to the end of the
/// time screen passes have before the next present. False if none is left,
/// and `p` waits as the others do.
fn wait_long(p: &Pending) -> bool {
    let Some(left) = screen::left(crate::queue::presented()) else {
        return false;
    };
    let started = Instant::now();
    let (lock, done) = &DONE;
    let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
    while p.made.get().is_none() {
        let rest = left.saturating_sub(started.elapsed());
        if rest.is_zero() {
            break;
        }
        held = done
            .wait_timeout(held, rest)
            .unwrap_or_else(|e| e.into_inner())
            .0;
    }
    drop(held);
    note_wait(started.elapsed().as_micros() as u64);
    let made = p.made.get().is_some();
    if !made {
        screen::ran_out();
    }
    let ms = started.elapsed().as_millis() as u64;
    if ms >= 100 {
        tracing::info!(shaders = ?p.shaders, ms, made, "waited for a screen-pass pipeline");
    }
    true
}

/// Pipelines for the workers: those draws wait for, then those started
/// early. The second pair is the screen passes' (see [`screen`]).
/// The first pair's third queue holds the pipelines the title created and
/// no draw asked for yet, for the idle workers ([`idle`]).
type Queues = (Mutex<[VecDeque<Arc<Pending>>; 3]>, Condvar);
static QUEUES: [Queues; 2] = [
    (Mutex::new([VecDeque::new(), VecDeque::new(), VecDeque::new()]), Condvar::new()),
    (Mutex::new([VecDeque::new(), VecDeque::new(), VecDeque::new()]), Condvar::new()),
];

/// Hands `p` to the workers (half the logical processors, 2 to 8, and
/// [`screen::WORKERS`] for screen passes), started on first use.
fn queue(p: Arc<Pending>, now: bool) {
    static WORKERS: [OnceLock<usize>; 2] = [const { OnceLock::new() }; 2];
    let kind = usize::from(p.screen);
    let workers = *WORKERS[kind].get_or_init(|| {
        let n = if p.screen {
            tracing::info!(
                workers = screen::WORKERS,
                wait_s = screen::budget().map_or(0, |b| b.as_secs()),
                "screen-pass pipelines have workers and a wait of their own"
            );
            screen::WORKERS
        } else {
            pipeline_workers(std::thread::available_parallelism().map_or(2, |n| n.get()), crate::metal::on())
        };
        let name = if p.screen { "gdk-pipelines-screen" } else { "gdk-pipelines" };
        // Besides these, a few that take only pipelines a draw waits for, so
        // those never queue behind early starts that fill every worker.
        let demand = if p.screen { 0 } else { demand_workers() };
        let started = (0..n + demand)
            .filter(|&i| {
                let demand_only = i >= n;
                let thread = if demand_only { format!("{name}-demand-{}", i - n) } else { format!("{name}-{i}") };
                let spawned = std::thread::Builder::new()
                    .name(thread)
                    .spawn(move || work(kind, demand_only));
                if spawned.is_ok() && demand_only {
                    DEMAND_WORKERS_STARTED.fetch_add(1, Ordering::Relaxed);
                }
                if let Err(e) = &spawned {
                    tracing::warn!(error = %e, "no pipeline worker");
                }
                spawned.is_ok()
            })
            .count();
        if !p.screen {
            WORKERS_STARTED.store(started as u64, Ordering::Relaxed);
        }
        started
    });
    if workers == 0 {
        // No worker: made here instead.
        if !p.taken.swap(true, Ordering::Relaxed) {
            p.make();
            counted_done(&p);
        }
        return;
    }
    let (lock, work) = &QUEUES[kind];
    lock.lock().unwrap_or_else(|e| e.into_inner())[usize::from(!now)].push_back(p);
    // All: a worker for draws only must not take the only wake-up for an
    // early start.
    work.notify_all();
}

/// Non-screen pipeline workers for `cpus` logical processors. On Metal, all
/// but two of them (2 to 12): a cold Metal build mostly waits on
/// MTLCompilerService, and with two thirds (6 of 10 on an M1 Max) cold
/// loads left cores idle. D3D12 keeps two thirds (2 to 8).
/// `MACBOX_PIPELINE_WORKERS=<n>` sets the count (1 to 16).
fn pipeline_workers(cpus: usize, metal: bool) -> usize {
    if let Some(n) = std::env::var("MACBOX_PIPELINE_WORKERS").ok().and_then(|v| v.trim().parse::<usize>().ok()) {
        return n.clamp(1, 16);
    }
    if metal { cpus.saturating_sub(2).clamp(2, 12) } else { (cpus * 2 / 3).clamp(2, 8) }
}

/// Workers that take only pipelines a draw waits for
/// (`MACBOX_PIPELINE_DEMAND_WORKERS=<n>`, 0 to 8; default 2). Lossless: they
/// only change which pipelines are made first.
fn demand_workers() -> usize {
    std::env::var("MACBOX_PIPELINE_DEMAND_WORKERS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map_or(2, |n| n.min(8))
}

/// A worker: makes queued pipelines (the screen passes if `kind` is 1, else
/// the others), those draws wait for first, and saves the cache when idle
/// (first uses of pipelines made before).
fn work(kind: usize, demand_only: bool) {
    // Keep non-screen background workers below the title's threads, but leave
    // screen-pass workers (kind == 1) at normal priority on Metal to prevent
    // priority inversion while the render thread waits for a pipeline.
    // The workers for draws only keep normal priority too: a draw is waiting.
    if (kind == 0 && !demand_only) || !crate::metal::on() {
        // SAFETY: a plain call on our own thread.
        unsafe {
            use windows::Win32::System::Threading::*;
            let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
        }
    }
    let (lock, work) = &QUEUES[kind];
    loop {
        let p = {
            let mut queues = lock.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                let take = if demand_only { &mut queues[..1] } else { &mut queues[..2] };
                if let Some(p) = take.iter_mut().find_map(VecDeque::pop_front) {
                    break p;
                }
                let (held, waited) = work
                    .wait_timeout(queues, Duration::from_secs(20))
                    .unwrap_or_else(|e| e.into_inner());
                queues = held;
                if waited.timed_out() {
                    drop(queues);
                    super::library::save(false);
                    summary();
                    queues = lock.lock().unwrap_or_else(|e| e.into_inner());
                }
            }
        };
        if p.taken.swap(true, Ordering::Relaxed) {
            continue; // its other queue entry, or an idle worker's
        }
        p.make();
        counted_done(&p);
    }
}

/// After `p` is made: counted out of [`WAITING`] (and the screen passes'
/// count) once, if it was ever queued. Whoever makes it calls this, and
/// so does [`enqueue`] for one queued after an idle worker made it: one of
/// the two sees the other's mark.
fn counted_done(p: &Pending) {
    std::sync::atomic::fence(Ordering::SeqCst);
    if p.queued.load(Ordering::SeqCst) && !p.uncounted.swap(true, Ordering::SeqCst) {
        if p.screen {
            screen::made();
        }
        if WAITING.fetch_sub(1, Ordering::Relaxed) == 1 {
            drained();
        } else {
            super::library::save(false);
        }
    }
}

/// What the idle workers do, and how many there are; `None` when off.
fn idle_config() -> Option<(super::gate::Idle, usize)> {
    static CONFIG: OnceLock<Option<(super::gate::Idle, usize)>> = OnceLock::new();
    *CONFIG.get_or_init(|| {
        let var = |k| std::env::var(k).ok();
        let mode = super::gate::idle_mode(var("MACBOX_PIPELINE_IDLE").as_deref(), crate::metal::on(), ram_gib());
        let cpus = std::thread::available_parallelism().map_or(2, |n| n.get());
        let workers = super::gate::idle_workers(var("MACBOX_PIPELINE_IDLE_WORKERS").as_deref(), cpus);
        if mode == super::gate::Idle::Off || workers == 0 {
            return None;
        }
        tracing::info!(
            mode = ?mode,
            workers,
            "pipelines the title creates are made ahead at the lowest priority while no draw waits"
        );
        Some((mode, workers))
    })
}

/// The computer's memory in GiB (0 if unknown).
fn ram_gib() -> u64 {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data, its length set as the call asks.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a valid out pointer.
    if unsafe { GlobalMemoryStatusEx(&mut m) } == 0 {
        return 0;
    }
    m.ullTotalPhys >> 30
}

/// Pipelines handed to the idle workers, and made (or warmed) by them.
static IDLE_QUEUED: AtomicU64 = AtomicU64::new(0);
static IDLE_MADE: AtomicU64 = AtomicU64::new(0);

/// Idle workers' progress: made, handed to them, still queued.
pub(crate) fn idle_stats() -> (u64, u64, u64) {
    let left = QUEUES[0].0.lock().unwrap_or_else(|e| e.into_inner())[2].len() as u64;
    (IDLE_MADE.load(Ordering::Relaxed), IDLE_QUEUED.load(Ordering::Relaxed), left)
}

/// Wakes idle workers (with [`QUEUES`]`[0]`'s lock).
static IDLE_WAKE: Condvar = Condvar::new();
/// Each idle worker's thread (a handle that may set its priority), and
/// whether a draw raised it.
static IDLE_THREADS: [AtomicUsize; 8] = [const { AtomicUsize::new(0) }; 8];
static BOOSTED: [AtomicBool; 8] = [const { AtomicBool::new(false) }; 8];

/// Hands a pipeline the title created, and no earlier run drew with, to
/// the idle workers (started with the first).
fn idle(p: &Arc<Pending>) {
    let Some((mode, workers)) = idle_config() else { return };
    if p.skipped_shader.is_some() || p.shaders.iter().any(|s| s.options.is_some()) || p.idle.swap(true, Ordering::Relaxed) {
        return;
    }
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        for i in 0..workers.min(IDLE_THREADS.len()) {
            if let Err(e) = std::thread::Builder::new().name(format!("gdk-pipelines-idle-{i}")).spawn(move || idle_work(i, mode)) {
                tracing::warn!(error = %e, "no idle pipeline worker");
            }
        }
    });
    IDLE_QUEUED.fetch_add(1, Ordering::Relaxed);
    QUEUES[0].0.lock().unwrap_or_else(|e| e.into_inner())[2].push_back(p.clone());
    IDLE_WAKE.notify_one();
}

/// Whether the idle workers may take a pipeline: nothing queued or being
/// made for the title, and no draw waited in the last half second.
fn quiet() -> bool {
    WAITING.load(Ordering::Relaxed) == 0 && since_start_ms().saturating_sub(LAST_WAIT_MS.load(Ordering::Relaxed)) >= 500
}

/// Sets this thread's priority (`windows_sys` value).
fn set_priority(thread: windows_sys::Win32::Foundation::HANDLE, priority: i32) {
    // SAFETY: a thread handle of ours with the right to set its priority.
    unsafe { windows_sys::Win32::System::Threading::SetThreadPriority(thread, priority) };
}

/// A draw waits for `p`: if an idle worker is making it, that worker runs
/// at normal priority until it is done.
fn boost(p: &Pending) {
    let Some(i) = p.maker.load(Ordering::Relaxed).checked_sub(1) else { return };
    let thread = IDLE_THREADS[i].load(Ordering::Relaxed);
    if thread != 0 && !BOOSTED[i].swap(true, Ordering::Relaxed) {
        set_priority(thread as windows_sys::Win32::Foundation::HANDLE, windows_sys::Win32::System::Threading::THREAD_PRIORITY_NORMAL);
    }
}

/// An idle worker: takes the idle queue's pipelines while [`quiet`], in the
/// order the title created them, at the lowest priority.
fn idle_work(index: usize, mode: super::gate::Idle) {
    use windows_sys::Win32::System::Threading::*;
    // SAFETY: plain calls on our own thread.
    let own = unsafe { OpenThread(THREAD_SET_INFORMATION | THREAD_QUERY_INFORMATION, 0, GetCurrentThreadId()) };
    IDLE_THREADS[index].store(own as usize, Ordering::Relaxed);
    // SAFETY: our own thread's pseudo handle.
    let me = unsafe { GetCurrentThread() };
    set_priority(me, THREAD_PRIORITY_IDLE);
    let (lock, _) = &QUEUES[0];
    loop {
        let p = {
            let mut queues = lock.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if queues[0].is_empty()
                    && queues[1].is_empty()
                    && quiet()
                    && let Some(p) = queues[2].pop_front()
                {
                    break p;
                }
                queues = IDLE_WAKE.wait_timeout(queues, Duration::from_millis(250)).unwrap_or_else(|e| e.into_inner()).0;
            }
        };
        if p.made.get().is_none() {
            match mode {
                super::gate::Idle::Keep => {
                    if !p.taken.swap(true, Ordering::Relaxed) {
                        p.maker.store(index + 1, Ordering::Relaxed);
                        p.make();
                        p.maker.store(0, Ordering::Relaxed);
                        if BOOSTED[index].swap(false, Ordering::Relaxed) {
                            set_priority(me, THREAD_PRIORITY_IDLE);
                        }
                        counted_done(&p);
                        IDLE_MADE.fetch_add(1, Ordering::Relaxed);
                    }
                }
                super::gate::Idle::Warm => {
                    if warm(&p) {
                        IDLE_MADE.fetch_add(1, Ordering::Relaxed);
                    }
                }
                super::gate::Idle::Off => {}
            }
        }
        drop(p);
        if lock.lock().unwrap_or_else(|e| e.into_inner())[2].is_empty() {
            // The last of them in the archives soon, not 15 s later.
            flush_archives_soon();
        }
        summary();
    }
}

/// Metal pipelines warmed (`super::metal::metal_key`): one per key.
static WARMED: Mutex<Option<std::collections::HashSet<[u8; 32]>>> = Mutex::new(None);

/// Makes a copy of `p` into the caches and lets it go ([`super::gate::Idle::Warm`]):
/// shaders already translated are shared, the others translated on copies
/// that go with it. False if there was nothing to do.
fn warm(p: &Pending) -> bool {
    if let Some(k) = super::metal::metal_key(&p.shaders, p.graphics.as_deref())
        && !WARMED.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).insert(k)
    {
        return false;
    }
    let shaders: Option<Vec<Arc<Shader>>> = p
        .shaders
        .iter()
        .map(|s| {
            if s.translated.get().is_some() {
                return Some(s.clone());
            }
            let bytes = {
                let container = s.container.lock().unwrap_or_else(|e| e.into_inner());
                if container.is_empty() {
                    let mut copy = Vec::new();
                    s.reload_container(&mut copy);
                    copy
                } else {
                    container.clone()
                }
            };
            (!bytes.is_empty()).then(|| Arc::new(Shader::new(s.stage, &bytes)))
        })
        .collect();
    let Some(shaders) = shaders else { return false };
    let graphics = match p.graphics.as_deref() {
        Some(g) => match GraphicsState::decode(&g.encode()) {
            Some(g) => Some(Box::new(g)),
            None => return false,
        },
        None => None,
    };
    let w = Pending::new(shaders, graphics, super::skip_hashes());
    let quiet = tracing::Dispatch::none();
    tracing::dispatcher::with_default(&quiet, || w.make_now());
    true
}

/// Asks for the Metal archives' queued pipelines to be written within a few
/// seconds (at most every 10 s): a run that ends without its end (killed,
/// crashed) loses only what came after.
fn flush_archives_soon() {
    static ASKED: AtomicBool = AtomicBool::new(false);
    static THREAD: OnceLock<()> = OnceLock::new();
    if !crate::metal::on() {
        return;
    }
    ASKED.store(true, Ordering::Relaxed);
    THREAD.get_or_init(|| {
        let _ = std::thread::Builder::new().name("gdk-pipeline-archives".into()).spawn(|| {
            loop {
                std::thread::sleep(Duration::from_secs(2));
                if ASKED.swap(false, Ordering::Relaxed)
                    && let Some(m) = crate::metal::metal()
                {
                    let _ = m.archive_stats(true);
                    std::thread::sleep(Duration::from_secs(8));
                }
            }
        });
    });
}

/// Writes the Metal archives' queued pipelines now, waiting at most
/// `limit` (at the end of a run).
pub(crate) fn flush_archives(limit: Duration) {
    if !crate::metal::on() {
        return;
    }
    let (tx, rx) = std::sync::mpsc::channel();
    let spawned = std::thread::Builder::new().name("gdk-pipeline-archives-end".into()).spawn(move || {
        if let Some(m) = crate::metal::metal() {
            let _ = m.archive_stats(true);
        }
        let _ = tx.send(());
    });
    if spawned.is_ok() && rx.recv_timeout(limit).is_err() {
        tracing::warn!(limit_ms = limit.as_millis() as u64, "metal pipeline archives still being written at the end");
    }
}

/// The most pipelines waiting at once since the workers last ran out.
static PEAK: AtomicU64 = AtomicU64::new(0);

/// The workers ran out of work: logged after a batch of 10 or more, and
/// the cache saved (at most every 20 s).
fn drained() {
    use super::library::{EARLY, LOADED, MADE};
    flush_archives_soon();
    if PEAK.swap(0, Ordering::Relaxed) >= 10 {
        tracing::info!(
            made = MADE.load(Ordering::Relaxed),
            loaded = LOADED.load(Ordering::Relaxed),
            started_early = EARLY.load(Ordering::Relaxed),
            screen_passes = screen::total(),
            "host pipelines all made"
        );
    }
    super::library::save(false);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An early start is queued once; a draw waiting for it puts it ahead,
    /// once, unless a worker has taken it.
    #[test]
    fn draws_go_ahead_of_early_starts() {
        let p = Pending::new(
            Vec::new(),
            None,
            &[],
        );
        assert_eq!(enqueue(&p, false), Some(false));
        assert_eq!(enqueue(&p, false), None);
        assert_eq!(enqueue(&p, true), Some(true));
        assert_eq!(enqueue(&p, true), None);
        let q = Pending::new(
            Vec::new(),
            None,
            &[],
        );
        assert_eq!(enqueue(&q, false), Some(false));
        q.taken.store(true, Ordering::Relaxed);
        assert_eq!(enqueue(&q, true), None);
        let r = Pending::new(
            Vec::new(),
            None,
            &[],
        );
        assert_eq!(enqueue(&r, true), Some(true));
        assert_eq!(enqueue(&r, false), None);
        // Counted as waiting by `enqueue`, never handed to a worker.
        WAITING.fetch_sub(3, Ordering::Relaxed);
    }

    /// A pipeline an idle worker made is counted out of the queue once,
    /// whether a draw queued it before the idle worker finished or after.
    #[test]
    fn idle_made_pipelines_are_counted_out_once() {
        // Made first, queued after: queued no more, counted out at once.
        let p = Pending::new(Vec::new(), None, &[]);
        assert!(!p.taken.swap(true, Ordering::Relaxed));
        p.make();
        counted_done(&p);
        assert!(!p.uncounted.load(Ordering::Relaxed), "never queued: nothing to count out");
        assert_eq!(enqueue(&p, true), None);
        assert!(p.uncounted.load(Ordering::Relaxed));
        // Queued while being made: counted out by the maker, once.
        let q = Pending::new(Vec::new(), None, &[]);
        assert!(!q.taken.swap(true, Ordering::Relaxed));
        assert_eq!(enqueue(&q, true), Some(true));
        q.make();
        counted_done(&q);
        assert!(q.uncounted.load(Ordering::Relaxed));
        // A second look changes nothing.
        counted_done(&q);
        assert!(q.made.get().is_some());
    }

    /// A first use queues the pipeline and, within the budget, gets the
    /// worker's answer (here: no host pipeline for no shaders).
    #[test]
    fn first_use_is_made_by_a_worker() {
        let p = Arc::new(Pending::new(
            Vec::new(),
            None,
            &[],
        ));
        assert!(ready(&p).is_none());
        assert!(p.queued.load(Ordering::Relaxed));
        let started = Instant::now();
        while p.made.get().is_none() && started.elapsed() < Duration::from_secs(10) {
            std::thread::yield_now();
        }
        assert!(matches!(p.made.get(), Some(None)));
    }

    /// A vertex shader with no vertex input and no depth is a pass over the
    /// screen; a mesh pipeline with the same state is not, nor is a
    /// pipeline without graphics state.
    #[test]
    fn screen_passes_are_told_apart() {
        use windows::Win32::Graphics::Direct3D12::D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        let shader = |stage| {
            Arc::new(Shader {
                stage,
                hash: "0123456789abcdef".into(),
                full_hash: [0; 32],
                size: 0,
                container: Mutex::new(Vec::new()),
                translated: OnceLock::new(),
                spilled: OnceLock::new(),
                options: None,
                counted: OnceLock::new(),
            })
        };
        let mut state = GraphicsState::default();
        assert!(!state.screen_pass());
        state.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        assert!(state.screen_pass());
        assert!(screen_pass(&[shader("vertex"), shader("pixel")], Some(&state)));
        assert!(!screen_pass(&[shader("mesh"), shader("pixel")], Some(&state)));
        assert!(!screen_pass(&[shader("vertex"), shader("pixel")], None));
        assert!(!screen_pass(&[shader("compute")], None));
    }

    /// In every build, not only with diagnostics.
    #[test]
    fn skipped_pipeline_stays_off_the_queue() {
        let hashes = crate::pipeline::parse_skip_hashes(" 0123456789ABCDEF ");
        let shader = Arc::new(Shader {
            stage: "compute",
            hash: "0123456789abcdef".into(),
            #[cfg(windows)]
            full_hash: [0; 32],
            size: 0,
            container: Mutex::new(Vec::new()),
            translated: OnceLock::new(),
            spilled: OnceLock::new(),
            options: None,
            counted: OnceLock::new(),
        });
        let cold = Arc::new(Pending::new(vec![shader.clone()], None, &hashes));
        let warm = Arc::new(Pending::new(vec![shader.clone()], None, &hashes));
        assert!(ready(&cold).is_none());
        crate::pipeline::library::note_used(&warm.key);
        early(&warm);
        assert_eq!(
            (
                cold.queued.load(Ordering::Relaxed),
                warm.queued.load(Ordering::Relaxed)
            ),
            (false, false)
        );
        assert!(matches!(cold.made.get(), Some(None)));
        assert!(matches!(warm.made.get(), Some(None)));
        assert!(shader.translated.get().is_none());
    }

    #[test]
    fn adaptive_live_budget_waits_longer_on_quiet_first_use_and_drops_on_bursts_or_repeats() {
        // Boot frames (< 300) always keep the 500 ms startup budget.
        assert_eq!(live_budget(true, 100, true, 1, None), BUDGET);
        assert_eq!(live_budget(false, 299, false, 50, Some(0)), BUDGET);
        // Explicit user overrides always win during live gameplay.
        assert_eq!(live_budget(true, 500, true, 1, Some(250)), Duration::from_millis(250));
        assert_eq!(live_budget(true, 500, false, 50, Some(250)), Duration::from_millis(250));
        assert_eq!(live_budget(false, 500, true, 1, Some(0)), Duration::ZERO);
        // Quiet queue on a pipeline's first waited frame gets the higher budget.
        assert_eq!(live_budget(true, 500, true, 1, None), Duration::from_millis(GRAPHICS_QUIET_MS));
        assert_eq!(live_budget(true, 500, true, BURST_QUEUE, None), Duration::from_millis(GRAPHICS_QUIET_MS));
        assert_eq!(live_budget(false, 500, true, BURST_QUEUE, None), Duration::from_millis(COMPUTE_QUIET_MS));
        // Compile burst (> BURST_QUEUE) drops to the tight floor.
        assert_eq!(live_budget(true, 500, true, BURST_QUEUE + 1, None), Duration::from_millis(GRAPHICS_BURST_MS));
        assert_eq!(live_budget(false, 500, true, BURST_QUEUE + 1, None), Duration::from_millis(COMPUTE_BURST_MS));
        // Subsequent frames of a still-compiling slow outlier drop to the tight floor.
        assert_eq!(live_budget(true, 501, false, 1, None), Duration::from_millis(GRAPHICS_BURST_MS));
        assert_eq!(live_budget(false, 501, false, 1, None), Duration::from_millis(COMPUTE_BURST_MS));
    }

    #[test]
    fn skipped_shader_does_not_increment_pending_skips() {
        let _ = take_pending_skips();
        let hashes = crate::pipeline::parse_skip_hashes("fedcba9876543210");
        let shader = Arc::new(Shader {
            stage: "compute",
            hash: "fedcba9876543210".into(),
            #[cfg(windows)]
            full_hash: [0; 32],
            size: 0,
            container: Mutex::new(Vec::new()),
            translated: OnceLock::new(),
            spilled: OnceLock::new(),
            options: None,
            counted: OnceLock::new(),
        });
        let p = Arc::new(Pending::new(vec![shader], None, &hashes));
        assert!(ready(&p).is_none());
        assert_eq!(take_pending_skips(), 0);
    }
}
