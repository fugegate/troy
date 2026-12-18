//! mac: the title's queues on Metal (`MACBOX_GPU=metal`).
//!
//! What the title submits is held per queue in order, behind the memory
//! values its segments wait for (`crate::hold`, as on the D3D12 path).
//! What may run is submitted to the one Metal queue at once, a command
//! buffer per segment, with no CPU wait: the title's work runs while it
//! records the next. Each submission owes, once the GPU has run it, its
//! segments' bottom-of-pipe writes and query values, and the fence Signals
//! queued behind it; a thread of ours waits for each serial in turn and pays
//! what it owes, then runs what that let run ([`completion`]). Every
//! submission goes to the same Metal queue, so a serial is run after every
//! smaller one: a Signal behind anything submitted is owed at the last
//! serial submitted.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::Duration;

use crate::hold::{Held, Item, World};
use crate::list::metal::Segment;
use crate::object::This;
use crate::queue::Written;

/// What a serial owes once the GPU has run it.
#[derive(Default)]
struct Owed {
    serial: u64,
    writes: Vec<(u64, Written, usize)>,
    signals: Vec<(usize, u64)>,
    /// IDs in [`PENDING`] cleared once `pay` has written `writes` and `signals`.
    pending_ids: Vec<u64>,
    /// The segments, kept until then (their streams' argument bytes and
    /// textures).
    segments: Vec<Arc<Segment>>,
    /// Wraps resolved anew at submission time, pinned until the GPU finishes.
    pins: super::memory::Pins,
    /// Staging memory of texture uploads.
    staging: Vec<super::texture::Staging>,
    /// When its command buffer was committed (none: it owes at a serial
    /// committed earlier): to its payment is the GPU's latency.
    committed: Option<std::time::Instant>,
}

/// Committed command buffers paid, and their summed time from commit to
/// payment (ns): running sums. Well above the GPU's run time (`gpu_ms`),
/// command buffers wait before they run (scheduling, memory to wire).
static PAID_LATENCY: (AtomicU64, AtomicU64) = (AtomicU64::new(0), AtomicU64::new(0));

/// Bottom-of-pipe writes and fence signals already submitted to Metal's single
/// FIFO command queue but not yet paid to CPU memory / `crate::fence`.
/// Visible only to `pump`'s GPU-to-GPU dependency checks so dependent work
/// streams onto the GPU without waiting for a CPU completion round-trip.
struct PendingEntry {
    id: u64,
    writes: Vec<(u64, Written, usize)>,
    signals: Vec<(usize, u64)>,
}

static NEXT_PENDING_ID: AtomicU64 = AtomicU64::new(1);
static PENDING: Mutex<VecDeque<PendingEntry>> = Mutex::new(VecDeque::new());

fn record_pending(writes: Vec<(u64, Written, usize)>, signals: Vec<(usize, u64)>) -> u64 {
    let id = NEXT_PENDING_ID.fetch_add(1, Ordering::Relaxed);
    PENDING.lock().unwrap_or_else(|e| e.into_inner()).push_back(PendingEntry { id, writes, signals });
    id
}

fn finish_pending(ids: &[u64]) {
    if ids.is_empty() {
        return;
    }
    let mut p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    p.retain(|e| !ids.contains(&e.id));
}

fn pending_leaves_check(wait: &crate::hold::ValueWait) -> Option<Option<bool>> {
    let p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    for e in p.iter().rev() {
        if let Some(&(at, what, bytes)) = e.writes.iter().rev().find(|&&(at, _, n)| wait.reads(at, n as u64)) {
            return Some(match what {
                Written::Value(v) if at == wait.address && bytes >= usize::from(wait.bytes) => wait.holds_for(v),
                _ => None,
            });
        }
    }
    None
}

fn pending_fence_value(f: usize) -> u64 {
    let mut v = crate::fence::value(f as This);
    let p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    for e in p.iter() {
        for &(pf, pv) in &e.signals {
            if pf == f && pv > v {
                v = pv;
            }
        }
    }
    v
}

struct State {
    /// The frame whose viewed textures were brought up to date.
    refreshed: u64,
    held: Held<Arc<Segment>>,
}

/// Jobs handed from `execute` / `pump` / `upload_viewed` / `signal` to the
/// dedicated Metal submit worker in strict FIFO submission order.
enum SubmitJob {
    Batch {
        seq: u64,
        words: Vec<u64>,
        keep_bytes: Vec<Vec<u128>>,
        owed: Owed,
    },
    Uploads {
        seq: u64,
        stream: super::Stream,
        staging: Vec<super::texture::Staging>,
    },
    Signal {
        fence: usize,
        value: u64,
        pending_id: u64,
    },
    Present {
        frame: u64,
        size: Option<(u32, u32)>,
        texture: Option<Arc<super::texture::MetalTexture>>,
        overlay: Option<Arc<super::texture::MetalTexture>>,
    },
    Sync(Arc<(Mutex<bool>, Condvar)>),
}

/// Lock-free submission token tracking so deferred unmaps (`memory::unwrap_deferred`)
/// capture an exact FIFO ordering token without stalling on `flush_submits`.
static ENQUEUED_SEQ: AtomicU64 = AtomicU64::new(0);
static COMMITTED_SEQ: AtomicU64 = AtomicU64::new(0);
static FINISHED_SEQ: AtomicU64 = AtomicU64::new(0);
static COMMITTED_MAP: Mutex<VecDeque<(u64, u64)>> = Mutex::new(VecDeque::new());

fn record_committed_token(seq: u64, serial: u64) {
    super::lifetime::committed(serial);
    if seq == 0 {
        return;
    }
    COMMITTED_MAP.lock().unwrap_or_else(|e| e.into_inner()).push_back((seq, serial));
    COMMITTED_SEQ.fetch_max(seq, Ordering::Release);
}

/// Advances [`FINISHED_SEQ`] for all committed submission tokens whose Metal
/// command buffer serial has completed on the GPU.
pub(crate) fn advance_finished_tokens() {
    let Some(m) = super::metal() else { return };
    let done = m.completed();
    let mut advanced = 0u64;
    {
        let mut map = COMMITTED_MAP.lock().unwrap_or_else(|e| e.into_inner());
        while map.front().is_some_and(|&(_, serial)| serial <= done) {
            if let Some((seq, _)) = map.pop_front() {
                advanced = advanced.max(seq);
            }
        }
    }
    if advanced != 0 {
        FINISHED_SEQ.fetch_max(advanced, Ordering::Release);
    }
}

/// Monotonic token covering every GPU submission enqueued so far (zero locks/stalls).
pub(crate) fn pending_token() -> u64 {
    ENQUEUED_SEQ.load(Ordering::Acquire)
}

/// Whether all GPU work covered by `token` has completed on the GPU.
pub(crate) fn token_finished(token: u64) -> bool {
    if token == 0 || FINISHED_SEQ.load(Ordering::Acquire) >= token {
        return true;
    }
    advance_finished_tokens();
    FINISHED_SEQ.load(Ordering::Acquire) >= token
}

/// Resolves `token` to the Metal command-buffer serial that must complete before
/// all work up to `token` is done, flushing the submit queue only if `token` has
/// not yet been committed. Returns `None` if already finished.
pub(crate) fn serial_for_token(token: u64) -> Option<u64> {
    if token_finished(token) {
        return None;
    }
    if COMMITTED_SEQ.load(Ordering::Acquire) < token {
        flush_submits();
    }
    if token_finished(token) {
        return None;
    }
    let map = COMMITTED_MAP.lock().unwrap_or_else(|e| e.into_inner());
    map.iter().find(|&&(seq, _)| seq >= token).map(|&(_, serial)| serial)
}

struct CompletionState {
    /// By serial, in order.
    owed: VecDeque<(u64, Owed)>,
    last: u64,
}

static STATE: Mutex<State> = Mutex::new(State { refreshed: u64::MAX, held: Held::new() });
static SUBMIT: Mutex<VecDeque<SubmitJob>> = Mutex::new(VecDeque::new());
static SUBMIT_CV: Condvar = Condvar::new();
static PENDING_PRESENTS: Mutex<u64> = Mutex::new(0);
static PRESENT_CV: Condvar = Condvar::new();
static COMPLETION: Mutex<CompletionState> = Mutex::new(CompletionState { owed: VecDeque::new(), last: 0 });
/// Wakes the completion thread when something is owed, or work stays held.
static OWING: Condvar = Condvar::new();
static STREAM_ERRORS: AtomicU64 = AtomicU64::new(0);

/// While work stays held, the completion thread tests it again this often: a
/// title's CPU store may let it go with no call of ours (titles wait for the GPU
/// by reading a fence's memory), as the D3D12 path's 2 ms timer does.
const HELD_POLL: Duration = Duration::from_millis(1);
const IDLE_POLL: Duration = Duration::from_millis(50);
static HOLDING: AtomicBool = AtomicBool::new(false);
static POLL_RUNS: AtomicU64 = AtomicU64::new(0);

fn state() -> std::sync::MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

fn try_state() -> Option<std::sync::MutexGuard<'static, State>> {
    match STATE.try_lock() {
        Ok(s) => Some(s),
        Err(std::sync::TryLockError::Poisoned(e)) => Some(e.into_inner()),
        Err(std::sync::TryLockError::WouldBlock) => None,
    }
}

/// At a present of frame `frame` (called on `macbox metal submit` or after
/// `flush_submits`, so all prior submissions are already committed): reaps
/// finished deferred frees.
fn note_present_on_submit(frame: u64) {
    if super::metal().is_none() {
        return;
    }
    let t0 = stats_timing_on().then(std::time::Instant::now);
    if t0.is_some() {
        note_title_costs(frame);
    }
    let last = COMPLETION.lock().unwrap_or_else(|e| e.into_inner()).last;
    super::memory::reap(frame, last);
    if let Some(t0) = t0 {
        REAP_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

/// A present of frame `frame` ([`present_now`]), then the cap on frames in
/// flight ([`limit_frames_in_flight`]): as a swapchain's present blocks
/// once its buffers are all queued, the title goes on only once at most
/// `MACBOX_MAX_FRAMES_IN_FLIGHT` presented frames are unfinished on the GPU.
pub(crate) fn present(
    frame: u64,
    size: Option<(u32, u32)>,
    texture: Option<Arc<super::texture::MetalTexture>>,
    overlay: Option<Arc<super::texture::MetalTexture>>,
) {
    let Some(m) = super::metal() else {
        return;
    };
    // Every submission of the frame's work is enqueued by now.
    let token = pending_token();
    present_now(m, frame, size, texture, overlay);
    limit_frames_in_flight(m, token);
}

/// `MACBOX_MAX_FRAMES_IN_FLIGHT` (3 unless set; `0` or `off`: no cap).
fn max_frames_in_flight() -> usize {
    static MAX: OnceLock<usize> = OnceLock::new();
    *MAX.get_or_init(|| {
        let max = crate::gpu_lifetime::max_frames_in_flight_for(std::env::var("MACBOX_MAX_FRAMES_IN_FLIGHT").ok().as_deref());
        tracing::info!(max, "metal: a present returns once at most max presented frames are unfinished on the GPU (MACBOX_MAX_FRAMES_IN_FLIGHT, 0: no cap)");
        max
    })
}

/// Presents' submission tokens, for the cap on frames in flight.
static LIMITER: Mutex<crate::gpu_lifetime::FrameLimiter> = Mutex::new(crate::gpu_lifetime::FrameLimiter::new());

/// The longest one present blocks for the cap: the title's thread comes
/// back at least this often (its watchdog heartbeat, the compile gate's
/// next present), however far behind the GPU is.
const FRAMES_IN_FLIGHT_MAX_BLOCK: Duration = Duration::from_secs(2);

/// Presents the cap held, and for how long (ns): running sums.
static FIF_WAITS: (AtomicU64, AtomicU64) = (AtomicU64::new(0), AtomicU64::new(0));

/// Presented frames whose work the GPU has not finished.
pub(crate) fn frames_in_flight() -> u64 {
    LIMITER.lock().unwrap_or_else(|e| e.into_inner()).in_flight(token_finished) as u64
}

/// After the present of a frame whose work `token` covers: waits until the
/// frame [`max_frames_in_flight`] presents back has run on the GPU, for
/// [`FRAMES_IN_FLIGHT_MAX_BLOCK`] at most. Waits only for work committed to
/// the Metal queue (never for work held behind the title's own fences, which
/// may need the title's thread to go on), and not once the GPU has failed
/// a command buffer (its queue may never move again).
fn limit_frames_in_flight(m: &super::Metal, token: u64) {
    let max = max_frames_in_flight();
    let gate = LIMITER.lock().unwrap_or_else(|e| e.into_inner()).presented(token, max);
    let Some(gate) = gate else { return };
    if token_finished(gate) || m.errors() > 0 {
        return;
    }
    let started = std::time::Instant::now();
    while !token_finished(gate) {
        if m.errors() > 0 {
            break;
        }
        let elapsed = started.elapsed();
        if elapsed >= FRAMES_IN_FLIGHT_MAX_BLOCK {
            static SAID: AtomicU64 = AtomicU64::new(0);
            let n = SAID.fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 10 || n.is_power_of_two() {
                tracing::warn!(
                    n,
                    max,
                    ms = elapsed.as_millis() as u64,
                    "metal: the GPU is still running a frame max presents back; the title goes on (MACBOX_MAX_FRAMES_IN_FLIGHT)"
                );
            }
            break;
        }
        // Committed by now (an earlier frame's); flushes the submit worker if not.
        let Some(serial) = serial_for_token(gate) else { break };
        m.wait(serial, (FRAMES_IN_FLIGHT_MAX_BLOCK - elapsed).min(Duration::from_millis(50)));
    }
    let ns = started.elapsed().as_nanos() as u64;
    FIF_WAITS.0.fetch_add(1, Ordering::Relaxed);
    FIF_WAITS.1.fetch_add(ns, Ordering::Relaxed);
    if stats_timing_on() {
        static SAID: AtomicU64 = AtomicU64::new(0);
        let n = SAID.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 20 || n.is_power_of_two() {
            tracing::info!(
                n,
                max,
                ms = format_args!("{:.1}", ns as f64 / 1e6),
                total_ms = FIF_WAITS.1.load(Ordering::Relaxed) / 1_000_000,
                "metal: a present waited for the GPU (frames in flight capped, MACBOX_MAX_FRAMES_IN_FLIGHT)"
            );
        }
    }
}

/// Enqueues a present onto the async Metal submit worker so `PresentX` never
/// stalls the title's render thread waiting for command-buffer encoding or
/// drawable acquisition; runs synchronously only when attaching or refitting
/// the window layer (`macdrv->on_main_thread`) and caps async presents at 1.
fn present_now(
    m: &super::Metal,
    frame: u64,
    size: Option<(u32, u32)>,
    texture: Option<Arc<super::texture::MetalTexture>>,
    overlay: Option<Arc<super::texture::MetalTexture>>,
) {
    let needs_refit = !m.has_layer() || (frame.is_multiple_of(super::REFIT) && m.window_changed());
    if needs_refit {
        flush_submits();
        note_present_on_submit(frame);
        let tex_h = texture.as_ref().map_or(0, |t| t.handle);
        let ov_h = overlay.as_ref().map_or(0, |t| t.handle);
        m.present(frame, size, tex_h, ov_h, true);
        return;
    }
    {
        let mut pending = PENDING_PRESENTS.lock().unwrap_or_else(|e| e.into_inner());
        let (since, mut next) = (std::time::Instant::now(), 0);
        while *pending >= 2 {
            pending = wait_rechecking(&PRESENT_CV, pending);
            if *pending >= 2 && since.elapsed() >= Duration::from_secs(4) {
                // Said without the lock: `note_long_wait` looks at it.
                drop(pending);
                note_long_wait("a present (two presents are still with the submit worker)", since, &mut next);
                pending = PENDING_PRESENTS.lock().unwrap_or_else(|e| e.into_inner());
            }
        }
        *pending += 1;
    }
    enqueue_submit(SubmitJob::Present { frame, size, texture, overlay });
}

/// Diagnostic (`MACBOX_METAL_SYNC=1`, off by default): each submission
/// waits until the GPU ran it, so the GPU never lags the title.
fn sync() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("MACBOX_METAL_SYNC"))
}

/// A memory value the title's waits read.
fn read(address: u64, bytes: u8) -> Option<u64> {
    let mut b = [0u8; 8];
    crate::host::read_into(address as *const u8, &mut b[..usize::from(bytes)]).then(|| u64::from_le_bytes(b))
}

fn enqueue_submit(mut job: SubmitJob) {
    workers();
    let mut q = SUBMIT.lock().unwrap_or_else(|e| e.into_inner());
    match &mut job {
        SubmitJob::Batch { seq, .. } | SubmitJob::Uploads { seq, .. } => {
            *seq = ENQUEUED_SEQ.fetch_add(1, Ordering::AcqRel) + 1;
        }
        _ => {}
    }
    // mac: `MACBOX_METAL_DUMP_PROGRAM` (`crate::metal_dump`): where dumped
    // dispatches' segments and the frame's Signals go in the FIFO (nothing
    // when the switch is off).
    if crate::metal_dump::on() {
        match &job {
            SubmitJob::Batch { seq, owed, .. } => {
                let ids: Vec<u64> = owed.segments.iter().map(|s| s.dump_id).collect();
                crate::metal_dump::submitted(*seq, &ids);
            }
            SubmitJob::Signal { fence, value, .. } => {
                let after = ENQUEUED_SEQ.load(Ordering::Acquire);
                crate::metal_dump::fence_event("gpu-signal", None, *fence, *value, after, "");
            }
            _ => {}
        }
    }
    q.push_back(job);
    SUBMIT_CV.notify_one();
}

/// Waits until all queued submissions have been committed to the Metal command queue.
pub(crate) fn flush_submits() {
    if super::metal().is_none() {
        return;
    }
    workers();
    let pair = Arc::new((Mutex::new(false), Condvar::new()));
    {
        let mut q = SUBMIT.lock().unwrap_or_else(|e| e.into_inner());
        q.push_back(SubmitJob::Sync(pair.clone()));
        SUBMIT_CV.notify_one();
    }
    let (lock, cv) = &*pair;
    let (since, mut next) = (std::time::Instant::now(), 0);
    let mut done = lock.lock().unwrap_or_else(|e| e.into_inner());
    while !*done {
        done = wait_rechecking(cv, done);
        note_long_wait("a flush of the submit queue (the submit worker has not reached it)", since, &mut next);
    }
}

/// The longest a wait on one of this module's condition variables sleeps
/// before its loop looks again by itself: a wake that never arrives then
/// costs this long, not the rest of the run. (Under Wine a thread has been
/// seen to stay in `WaitOnAddress` after the value it waits on changed,
/// until something else interrupted it.)
const RECHECK: Duration = Duration::from_millis(20);

/// mac: a wait of this module's (or of [`super::memory`]'s) that has lasted
/// `since` and is still not over: said at 4, 8, 16, 32... s (`next` keeps
/// the next mark), with where submissions stand, so that a wait that never
/// ends says so while it lasts (a frame that never comes is otherwise
/// silent until the title's own watchdog ends the process).
/// mac: what the submit worker is doing now (`DOING`: 0 idle, else a
/// [`DOING_NAMES`] index) and since when (`DOING_SINCE`, ms since
/// [`doing_clock`]), for [`note_long_wait`]: a worker held in one job (a
/// commit or a present inside Metal) shows there.
static DOING: AtomicU64 = AtomicU64::new(0);
static DOING_SINCE: AtomicU64 = AtomicU64::new(0);
const DOING_NAMES: [&str; 6] = ["idle", "a batch", "a payment of an empty batch", "uploads", "a signal", "a present"];

fn doing_clock() -> std::time::Instant {
    static CLOCK: OnceLock<std::time::Instant> = OnceLock::new();
    *CLOCK.get_or_init(std::time::Instant::now)
}

/// Marks the submit worker busy with job `kind` until dropped.
struct Doing;

impl Doing {
    fn start(kind: u64) -> Doing {
        DOING_SINCE.store(doing_clock().elapsed().as_millis() as u64, Ordering::Relaxed);
        DOING.store(kind, Ordering::Release);
        Doing
    }
}

impl Drop for Doing {
    fn drop(&mut self) {
        DOING.store(0, Ordering::Release);
    }
}

/// The submit worker's job now, and for how long, as [`note_long_wait`] says it.
fn doing_text() -> String {
    let kind = DOING.load(Ordering::Acquire) as usize;
    if kind == 0 {
        return "idle".into();
    }
    let since = DOING_SINCE.load(Ordering::Relaxed);
    let now = doing_clock().elapsed().as_millis() as u64;
    format!("{} for {:.1} s", DOING_NAMES[kind.min(DOING_NAMES.len() - 1)], now.saturating_sub(since) as f64 / 1e3)
}

pub(crate) fn note_long_wait(what: &str, since: std::time::Instant, next: &mut u64) {
    let secs = since.elapsed().as_secs();
    if *next == 0 {
        *next = 4;
    }
    if secs < *next {
        return;
    }
    *next = (*next * 2).max(secs + 1);
    let (submit_jobs, presents) = (
        SUBMIT.try_lock().map(|q| q.len().to_string()).unwrap_or_else(|_| "locked".into()),
        PENDING_PRESENTS.try_lock().map(|p| p.to_string()).unwrap_or_else(|_| "locked".into()),
    );
    let (completed, errors) = super::metal().map_or((0, 0), |m| (m.completed(), m.errors()));
    tracing::warn!(
        waited_s = secs,
        enqueued = ENQUEUED_SEQ.load(Ordering::Acquire),
        committed = COMMITTED_SEQ.load(Ordering::Acquire),
        finished = FINISHED_SEQ.load(Ordering::Acquire),
        gpu_completed = completed,
        gpu_errors = errors,
        submit_jobs = submit_jobs.as_str(),
        pending_presents = presents.as_str(),
        submit_worker = doing_text().as_str(),
        frames = crate::queue::presented(),
        "metal: {what} is still waiting"
    );
}

/// One wait on `condvar`, [`RECHECK`] at most; callers loop on what they
/// wait for.
fn wait_rechecking<'a, T>(condvar: &Condvar, guard: std::sync::MutexGuard<'a, T>) -> std::sync::MutexGuard<'a, T> {
    condvar.wait_timeout(guard, RECHECK).unwrap_or_else(|e| e.into_inner()).0
}

/// Held from taking finished serials off [`COMPLETION`] until what they owe
/// is paid, and by the submit worker while it pays an empty batch or a
/// Signal at once. Payments come from the title's threads (`execute`,
/// `signal`, `wait`, `run_ready`), the submit worker and the completion
/// worker; they write the title's memory and move its fences, so they must
/// land in submission order. With the entries taken under [`COMPLETION`]
/// alone and paid after it was let go, a second payer could take the next
/// serial (or find nothing owed and pay a Signal at once) and publish its
/// fence value first; the first payer then stored its older value over it,
/// and a title polling the fence saw finished work become unfinished.
///
/// Taken before [`COMPLETION`], never under it or under [`STATE`]; nothing
/// paying waits for the submit worker.
static PAYING: Mutex<()> = Mutex::new(());

fn paying() -> std::sync::MutexGuard<'static, ()> {
    PAYING.lock().unwrap_or_else(|e| e.into_inner())
}

/// Takes what the serials up to `done` owe off `completion` and pays it in
/// serial order, with `paying` held from the first to the last so no other
/// payer gets in between; returns whether anything was finished.
fn pay_finished(
    paying: &Mutex<()>,
    completion: &Mutex<CompletionState>,
    done: impl FnOnce() -> u64,
    mut pay: impl FnMut(Owed),
) -> bool {
    let _paying = paying.lock().unwrap_or_else(|e| e.into_inner());
    let finished: Vec<Owed> = {
        let done = done();
        let mut c = completion.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::new();
        while c.owed.front().is_some_and(|(serial, _)| *serial <= done) {
            out.push(c.owed.pop_front().unwrap().1);
        }
        out
    };
    if finished.is_empty() {
        return false;
    }
    for owed in finished {
        pay(owed);
    }
    true
}

/// Pays what every finished serial owes outside any queue lock but
/// [`PAYING`]; returns whether anything was finished.
fn complete() -> bool {
    let Some(m) = super::metal() else { return false };
    advance_finished_tokens();
    pay_finished(&PAYING, &COMPLETION, || m.completed(), pay)
}

/// Pays one serial's dues. Callers hold [`PAYING`].
fn pay(owed: Owed) {
    if let Some(committed) = owed.committed {
        PAID_LATENCY.0.fetch_add(1, Ordering::Relaxed);
        PAID_LATENCY.1.fetch_add(committed.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    let mut texbacks = Vec::new();
    for seg in &owed.segments {
        seg.finish_downloads();
        texbacks.extend_from_slice(&seg.texbacks);
    }
    if !texbacks.is_empty() {
        crate::texback::land_all_metal(&texbacks);
    }
    for (address, what, bytes) in owed.writes {
        what.write(address as *mut u8, bytes);
    }
    for (fence, value) in owed.signals {
        crate::fence::advance(fence as This, value);
    }
    finish_pending(&owed.pending_ids);
}

/// Runs what may run, queueing ready batches to the async Metal submit worker:
/// the pieces it ran.
fn pump(s: &mut State) -> u32 {
    if super::metal().is_none() {
        return 0;
    }
    let State { held, .. } = s;
    let fence = |f: usize| pending_fence_value(f);
    let submit_chunk = |items: Vec<(Arc<Segment>, bool)>| {
        let mut batch_words: Vec<u64> = Vec::new();
        let mut keep_bytes: Vec<Vec<u128>> = Vec::new();
        let mut o = Owed::default();
        let mut any_commands = false;
        let mut pending_barrier = false;
        // Hold `BUILDING.read` across `move_epoch` / address resolution AND
        // `enqueue_submit` so any concurrent `unwrap_deferred` (which takes
        // `BUILDING.write` before sampling `pending_token`) is guaranteed to
        // capture a token >= this batch's `seq`.
        let _building = super::memory::BUILDING.read().unwrap_or_else(|e| e.into_inner());
        let _wrap_cache = super::memory::WrapCacheGuard::enter();
        for (segment, need_barrier) in items {
            o.writes.extend_from_slice(&segment.after);
            let has_commands = !segment.stream.is_empty();
            if step_barrier(any_commands, &mut pending_barrier, need_barrier, has_commands) {
                batch_words.push(super::Stream::BARRIER_WORD);
            }
            if has_commands {
                // Depth/stencil textures with compute-writable twins: bring the side
                // this segment's first use needs up to date in submission order.
                let mut prelude = super::Stream::default();
                for u in &segment.twin_uses {
                    let Some(newer) = u.depth.twin_newer() else { continue };
                    let (to_depth, after) =
                        crate::list::metal::twin_submitted(u.first, u.late, u.last, newer.load(Ordering::Relaxed));
                    newer.store(after, Ordering::Relaxed);
                    if let Some(to_depth) = to_depth {
                        u.depth.record_twin_sync(to_depth, &mut prelude);
                    }
                }
                if !prelude.is_empty() {
                    batch_words.extend_from_slice(prelude.sealed());
                }
                // The title addresses it names, where they are mapped now;
                // skip re-resolution when none of this segment's pinned wraps
                // were unmapped since recording (and no clipped root view saw
                // an adjacent wrap arrive).
                let resolved = if super::memory::segment_valid(
                    &segment.pins,
                    segment.unmap_epoch,
                    segment.grow_epoch,
                ) {
                    None
                } else {
                    let t0 = stats_timing_on().then(std::time::Instant::now);
                    let (res, resolved_pins) = super::memory::collecting(|| {
                        segment.stream.resolved(|va, len, root_view| {
                            if root_view { super::memory::resolve_root_view(va) } else { super::memory::resolve(va, len) }
                        })
                    });
                    if let Some(t0) = t0 {
                        RESOLVE_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        RESOLVE_SEGS.fetch_add(1, Ordering::Relaxed);
                    }
                    o.pins.extend_from(resolved_pins);
                    res
                };
                segment.expand_rects();
                if let Some((w, b)) = resolved {
                    batch_words.extend_from_slice(&w);
                    keep_bytes.push(b);
                } else {
                    batch_words.extend_from_slice(segment.stream.words());
                }
                any_commands = true;
            }
            o.segments.push(segment);
        }
        if !o.writes.is_empty() {
            let pid = record_pending(o.writes.clone(), Vec::new());
            o.pending_ids.push(pid);
        }
        enqueue_submit(SubmitJob::Batch { seq: 0, words: batch_words, keep_bytes, owed: o });
    };
    // Stream large batches as reasonably-sized command buffers: first chunk
    // smaller so the GPU wakes up in < 0.7 ms while `macbox metal submit`
    // encodes the rest in parallel, without over-splitting into tiny CBs.
    let submit_batch = |items: Vec<(Arc<Segment>, bool)>| {
        const FIRST_MAX_SEGS: usize = 16;
        const FIRST_MAX_WORDS: usize = 20_000;
        const NEXT_MAX_SEGS: usize = 48;
        const NEXT_MAX_WORDS: usize = 56_000;
        let mut chunk: Vec<(Arc<Segment>, bool)> = Vec::new();
        let mut non_empty = 0usize;
        let mut words = 0usize;
        let mut first = true;
        for (seg, barrier) in items {
            let w = seg.stream.words().len();
            let (max_segs, max_words) = if first { (FIRST_MAX_SEGS, FIRST_MAX_WORDS) } else { (NEXT_MAX_SEGS, NEXT_MAX_WORDS) };
            if w > 0 && non_empty > 0 && (non_empty >= max_segs || words + w > max_words) {
                submit_chunk(std::mem::take(&mut chunk));
                non_empty = 0;
                words = 0;
                first = false;
            }
            if w > 0 {
                non_empty += 1;
                words += w;
            }
            chunk.push((seg, barrier));
        }
        if !chunk.is_empty() {
            submit_chunk(chunk);
        }
    };
    let mut run = |_queue: usize, segments: Vec<Arc<Segment>>| {
        // Order separate command-list segments when concatenated into one
        // Metal command buffer (a no-op unless the previous segment ended in
        // dirty compute work, needed under concurrent compute encoders).
        submit_batch(segments.into_iter().map(|s| (s, true)).collect());
    };
    let mut run_joined = |_queue: Option<usize>, segments: Vec<(Arc<Segment>, bool)>| {
        submit_batch(segments.into_iter().map(|(s, _)| (s, true)).collect());
    };
    let leaves = |s: &Arc<Segment>, wait: &crate::hold::ValueWait| -> Option<Option<bool>> {
        let &(at, what, bytes) = s.after.iter().rev().find(|&&(at, _, n)| wait.reads(at, n as u64))?;
        Some(match what {
            Written::Value(v) if at == wait.address && bytes >= usize::from(wait.bytes) => wait.holds_for(v),
            _ => None,
        })
    };
    let cap = crate::hold::joined::cap();
    let can_join = |piece: &[(Arc<Segment>, bool)], _next: &Arc<Segment>| piece.len() < cap;
    let mut signal = |f: usize, value: u64| {
        let pending_id = record_pending(Vec::new(), vec![(f, value)]);
        enqueue_submit(SubmitJob::Signal { fence: f, value, pending_id });
    };
    // Bottom-of-pipe writes come only from finished serials: test again
    // after paying them.
    let mut finished = |_: &[crate::hold::ValueWait], _: &[&Arc<Segment>]| false;
    let pumped = held.pump(&mut World {
        read: &read,
        fence: &fence,
        run: &mut run,
        signal: &mut signal,
        owed: &mut finished,
        ahead: false,
        met_ahead: &|_| false,
        joining: Some(crate::hold::Joining {
            leaves: &leaves,
            pending_leaves: Some(&pending_leaves_check),
            can_join: &can_join,
            run: &mut run_joined,
        }),
    });
    let holding = !held.is_empty();
    if holding != HOLDING.swap(holding, Ordering::Relaxed) && holding {
        OWING.notify_one();
    }
    pumped.pieces
}

/// Adds `o` to what `serial` owes (after what it owes already).
fn owe(owed: &mut VecDeque<(u64, Owed)>, serial: u64, o: Owed) {
    match owed.back_mut() {
        Some((s, last)) if *s == serial => {
            last.committed = last.committed.or(o.committed);
            last.writes.extend(o.writes);
            last.signals.extend(o.signals);
            last.pending_ids.extend(o.pending_ids);
            last.segments.extend(o.segments);
            last.pins.extend_from(o.pins);
            last.staging.extend(o.staging);
        }
        _ => owed.push_back((serial, o)),
    }
}

/// `ExecuteCommandLists` on queue `queue`: the lists' segments, held in
/// order behind their waits, then what may run.
pub(crate) fn execute(queue: This, lists: &[This]) {
    workers();
    let timed = stats_timing_on();
    if timed {
        EXEC_CALLS.fetch_add(1, Ordering::Relaxed);
    }
    EXECUTES.with(|e| e.set(true));
    let entered = timed.then(std::time::Instant::now);
    // Pay completed GPU work first so `finish_downloads` / `texback` writes
    // are visible to `sync_heaps` and `upload_viewed` on this same frame.
    let t0 = timed.then(std::time::Instant::now);
    complete();
    // Notify `watch` of any title-memory pages shaders wrote via the page table
    // so tracked descriptor heaps and textures refresh before this submission.
    super::pages::drain_bitmap();
    if let Some(t0) = t0 {
        COMPLETE_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    // What the title wrote into its heaps as bytes, before the lists that
    // index them run (as the D3D12 path syncs before each submission).
    let t1 = timed.then(std::time::Instant::now);
    crate::descriptor::sync_heaps();
    if let Some(t1) = t1 {
        SYNC_HEAPS_NS.fetch_add(t1.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    upload_viewed();
    let t2 = timed.then(std::time::Instant::now);
    let mut s = state();
    if let Some(t2) = t2 {
        STATE_WAIT_NS.fetch_add(t2.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    for &list in lists {
        let segments = crate::list::metal::segments(list);
        // mac: `MACBOX_METAL_DUMP_PROGRAM` (`crate::metal_dump`, default off).
        if crate::metal_dump::on() {
            let ids: Vec<(u64, usize)> = segments.iter().map(|s| (s.dump_id, s.waits.len())).collect();
            let enqueued = ENQUEUED_SEQ.load(Ordering::Acquire);
            crate::metal_dump::executed(queue as usize, crate::queue::kind(queue as usize), list as usize, &ids, enqueued);
        }
        for segment in segments {
            let waits = segment.waits.clone();
            s.held.push(queue as usize, Item::Segment(segment, waits));
        }
    }
    pump(&mut s);
    drop(s);
    if let Some(entered) = entered {
        EXEC_NS.fetch_add(entered.elapsed().as_nanos() as u64, Ordering::Relaxed);
        EXEC_TOTAL.fetch_add(1, Ordering::Relaxed);
    }
}

thread_local! {
    /// Whether this thread has submitted command lists (the title's render
    /// threads; a wait of theirs is a frame that does not come).
    static EXECUTES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the calling thread has called `ExecuteCommandLists`.
pub(crate) fn thread_executes() -> bool {
    EXECUTES.with(std::cell::Cell::get)
}

/// Whole `execute` calls on the title's threads, and their waits for the
/// queues' lock (ns), and the calls: running sums, never reset.
static EXEC_NS: AtomicU64 = AtomicU64::new(0);
static STATE_WAIT_NS: AtomicU64 = AtomicU64::new(0);
static EXEC_TOTAL: AtomicU64 = AtomicU64::new(0);

/// What the title's threads spent inside the layer's GPU side, as running
/// sums in nanoseconds with their names: `execute` whole, its wait for the
/// queues' lock, then [`super::memory::Cost`]'s waits and calls.
fn title_cost_sums() -> [(&'static str, u64, u64); 8] {
    let m = super::memory::cost_sums();
    let fences = crate::fence::waited_sums();
    [
        // Not the title's threads: committed command buffers, commit to payment.
        ("gpu_latency", PAID_LATENCY.0.load(Ordering::Relaxed), PAID_LATENCY.1.load(Ordering::Relaxed)),
        // The title's waits on fence events (summed over its threads).
        ("fence_event_wait", fences.0, fences.1),
        ("execute", EXEC_TOTAL.load(Ordering::Relaxed), EXEC_NS.load(Ordering::Relaxed)),
        ("queue_lock", 0, STATE_WAIT_NS.load(Ordering::Relaxed)),
        ("unmap_gpu_wait", m[0].0, m[0].1),
        ("reuse_gpu_wait", m[1].0, m[1].1),
        ("wrap", m[2].0, m[2].1),
        ("unwrap", m[3].0, m[3].1),
    ]
}

/// The title-cost part of a frame line: each sum's growth since `before`
/// as `name=ms(calls)`.
fn title_costs_text(before: &TitleCosts, now: &[(&'static str, u64, u64); 8], frames: f64) -> String {
    let f = frames.max(1.0);
    now.iter()
        .zip(before)
        .map(|(&(name, calls, ns), &(calls0, ns0))| {
            format!(
                "{name}={:.1}ms({:.1})",
                ns.saturating_sub(ns0) as f64 / 1e6 / f,
                calls.saturating_sub(calls0) as f64 / f
            )
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// A presented frame took longer than this: its title costs are logged.
/// Above a GPU-bound frame at ten frames a second, so that those do not
/// log every frame.
const LONG_FRAME: Duration = Duration::from_millis(200);

/// Calls and ns of each title cost, as [`title_cost_sums`] orders them.
type TitleCosts = [(u64, u64); 8];

/// At a present, with `MACBOX_METAL_STATS`: what the title's threads spent
/// inside the layer's GPU side during a long frame (`metal title costs`). A
/// long frame whose costs here are small was spent outside it: in the
/// title's own code, or waiting for its files.
fn note_title_costs(frame: u64) {
    static LAST: Mutex<Option<(std::time::Instant, TitleCosts)>> = Mutex::new(None);
    let now = std::time::Instant::now();
    let sums = title_cost_sums();
    let kept = sums.map(|(_, calls, ns)| (calls, ns));
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((at, before)) = last.replace((now, kept))
        && now - at > LONG_FRAME
    {
        tracing::info!(
            frame,
            frame_ms = format_args!("{:.0}", (now - at).as_secs_f64() * 1e3),
            "metal title costs: {}",
            title_costs_text(&before, &sums, 1.0)
        );
    }
}

/// CPU time in [`upload_viewed`] (ns).
static UPLOAD_NS: AtomicU64 = AtomicU64::new(0);
static COMPLETE_NS: AtomicU64 = AtomicU64::new(0);
static SYNC_HEAPS_NS: AtomicU64 = AtomicU64::new(0);
static UPLOAD_FULL_NS: AtomicU64 = AtomicU64::new(0);
static UPLOAD_UNTRIED_NS: AtomicU64 = AtomicU64::new(0);
static UPLOAD_UNTRIED_CALLS: AtomicU64 = AtomicU64::new(0);
static RESOLVE_NS: AtomicU64 = AtomicU64::new(0);
static RESOLVE_SEGS: AtomicU64 = AtomicU64::new(0);
static REAP_NS: AtomicU64 = AtomicU64::new(0);
static EXEC_CALLS: AtomicU64 = AtomicU64::new(0);
static SUBMIT_WAIT_NS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn stats_timing_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("MACBOX_METAL_STATS").is_some_and(|v| v != "0"))
}

/// Takes per-frame CPU phase timings (only meaningful when `MACBOX_METAL_STATS` is set).
pub(crate) fn take_phase_stats(frames: f64) -> String {
    let f = frames.max(1.0);
    let comp = COMPLETE_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / f;
    let sync = SYNC_HEAPS_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / f;
    let up_full = UPLOAD_FULL_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / f;
    let up_un = UPLOAD_UNTRIED_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / f;
    let up_un_n = UPLOAD_UNTRIED_CALLS.swap(0, Ordering::Relaxed) as f64 / f;
    let res = RESOLVE_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / f;
    let res_n = RESOLVE_SEGS.swap(0, Ordering::Relaxed) as f64 / f;
    let reap = REAP_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / f;
    let exec_n = EXEC_CALLS.swap(0, Ordering::Relaxed) as f64 / f;
    let sub_wait = SUBMIT_WAIT_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / f;
    let held_poll = POLL_RUNS.swap(0, Ordering::Relaxed) as f64 / f;
    // The title's threads inside the layer's GPU side, a frame: whole
    // `execute` calls, and the memory side's waits for the GPU with the
    // longest one of the window.
    let (exec_ms, lock_ms) = {
        static BEFORE: Mutex<(u64, u64)> = Mutex::new((0, 0));
        let now = (EXEC_NS.load(Ordering::Relaxed), STATE_WAIT_NS.load(Ordering::Relaxed));
        let before = std::mem::replace(&mut *BEFORE.lock().unwrap_or_else(|e| e.into_inner()), now);
        (
            now.0.saturating_sub(before.0) as f64 / 1e6 / f,
            now.1.saturating_sub(before.1) as f64 / 1e6 / f,
        )
    };
    let costs = {
        static BEFORE: Mutex<[(u64, u64); 5]> = Mutex::new([(0, 0); 5]);
        let now = super::memory::cost_sums();
        let before = std::mem::replace(&mut *BEFORE.lock().unwrap_or_else(|e| e.into_inner()), now);
        let max = super::memory::take_cost_max();
        let part = |i: usize| {
            format!(
                "{:.1}ms({:.1} max={:.0}ms)",
                now[i].1.saturating_sub(before[i].1) as f64 / 1e6 / f,
                now[i].0.saturating_sub(before[i].0) as f64 / f,
                max[i] as f64 / 1e6
            )
        };
        // Running totals: physical-view unmappings, those that waited for
        // the GPU as a span over the title's pages went with them
        // (`MACBOX_METAL_SPAN_UNMAP_WAIT`), presents the frames-in-flight cap
        // held and for how long (`MACBOX_MAX_FRAMES_IN_FLIGHT`); those that
        // went without a wait as nothing pinned the span
        // (`MACBOX_METAL_SPAN_UNMAP_WAIT=pinned`).
        let (deferred, span_waits, span_skips) = super::memory::deferred_unmap_counts();
        format!(
            "unmap_gpu_wait={} reuse_gpu_wait={} wrap={} unwrap={} unmap_no_wait={:.1} deferred_unmaps={deferred} span_unmap_waits={span_waits} span_unmap_skips={span_skips} fif_waits={}({}ms) fif={}",
            part(0),
            part(1),
            part(2),
            part(3),
            now[4].0.saturating_sub(before[4].0) as f64 / f,
            FIF_WAITS.0.load(Ordering::Relaxed),
            FIF_WAITS.1.load(Ordering::Relaxed) / 1_000_000,
            frames_in_flight()
        )
    };
    format!(
        "exec={exec_n:.1} comp={comp:.2}ms sync={sync:.2}ms up_full={up_full:.2}ms up_un={up_un:.2}ms({up_un_n:.1}) resolve={res:.2}ms({res_n:.1}segs) reap={reap:.2}ms sub_wait={sub_wait:.2}ms held_poll={held_poll:.1} title(exec={exec_ms:.1}ms queue_lock={lock_ms:.1}ms {costs})"
    )
}

/// The phase counters as they stand (ns): the submit worker's idle time,
/// full uploads, heap syncs, reaps, resolves and completions.
pub(crate) fn phase_sums() -> [u64; 6] {
    [&SUBMIT_WAIT_NS, &UPLOAD_FULL_NS, &SYNC_HEAPS_NS, &REAP_NS, &RESOLVE_NS, &COMPLETE_NS]
        .map(|c| c.load(Ordering::Relaxed))
}

/// The CPU time spent bringing viewed textures up to date since the last call.
pub(crate) fn take_upload_ns() -> u64 {
    UPLOAD_NS.swap(0, Ordering::Relaxed)
}

/// Once a frame, before the frame's first submission and outside the
/// queues' lock: the uploads the textures heaps view need, submitted first.
/// On later submissions in the same frame, also uploads any newly bound
/// untried CPU-fed textures so mid-frame `sync_heaps` does not leave them
/// blank for a frame.
/// Serializes `upload_viewed` so a concurrent `execute` thread waits until
/// the frame's `SubmitJob::Uploads` is enqueued before submitting its batch.
static UPLOAD_LOCK: Mutex<()> = Mutex::new(());

fn upload_viewed() {
    let _guard = UPLOAD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let frame = crate::frame::current();
    let full = {
        let mut s = state();
        if s.refreshed == frame {
            false
        } else {
            s.refreshed = frame;
            true
        }
    };
    if !full && !super::texture::has_untried() && !crate::descriptor::metal::has_late() {
        return;
    }
    if super::metal().is_none() {
        return;
    }
    let started = std::time::Instant::now();
    let mut uploads = super::Stream::default();
    let mut staging = if full {
        super::texture::refresh_viewed(frame, &mut uploads)
    } else {
        super::texture::refresh_untried(frame, &mut uploads)
    };
    staging.extend(crate::descriptor::metal::take_late(&mut uploads));
    let elapsed = started.elapsed().as_nanos() as u64;
    UPLOAD_NS.fetch_add(elapsed, Ordering::Relaxed);
    if stats_timing_on() {
        if full {
            UPLOAD_FULL_NS.fetch_add(elapsed, Ordering::Relaxed);
        } else {
            UPLOAD_UNTRIED_NS.fetch_add(elapsed, Ordering::Relaxed);
            UPLOAD_UNTRIED_CALLS.fetch_add(1, Ordering::Relaxed);
        }
    }
    if uploads.is_empty() {
        return;
    }
    enqueue_submit(SubmitJob::Uploads { seq: 0, stream: uploads, staging });
}

/// A queue's `Signal`: behind what the queue holds, else once what was
/// submitted has run.
pub(crate) fn signal(queue: This, fence: This, value: u64) {
    workers();
    complete();
    let mut s = state();
    // mac: `MACBOX_METAL_DUMP_PROGRAM` (`crate::metal_dump`, default off).
    if crate::metal_dump::on() {
        let held = if s.held.holds_work(queue as usize) { " held behind the queue's work" } else { "" };
        let after = ENQUEUED_SEQ.load(Ordering::Acquire);
        crate::metal_dump::fence_event("call-signal", Some((queue as usize, crate::queue::kind(queue as usize))), fence as usize, value, after, held);
    }
    if s.held.holds_work(queue as usize) {
        crate::fence::keep(fence);
        s.held.push(queue as usize, Item::Signal(fence as usize, value));
        pump(&mut s);
    } else {
        let pending_id = record_pending(Vec::new(), vec![(fence as usize, value)]);
        enqueue_submit(SubmitJob::Signal { fence: fence as usize, value, pending_id });
    }
}

/// A queue's fence `Wait`: the queue's later work waits for the value.
pub(crate) fn wait(queue: This, fence: This, value: u64) {
    // mac: `MACBOX_METAL_DUMP_PROGRAM` (`crate::metal_dump`, default off).
    if crate::metal_dump::on() {
        let met = if crate::fence::value(fence) >= value { " already met" } else { " holds the queue's later work" };
        let after = ENQUEUED_SEQ.load(Ordering::Acquire);
        crate::metal_dump::fence_event("call-wait", Some((queue as usize, crate::queue::kind(queue as usize))), fence as usize, value, after, met);
    }
    if crate::fence::value(fence) >= value {
        return;
    }
    complete();
    let mut s = state();
    s.held.push(queue as usize, Item::FenceWait(fence as usize, value));
    pump(&mut s);
}

/// Runs what may run now (PresentX, a fence's CPU Signal).
pub(crate) fn run_ready() {
    complete();
    let mut s = state();
    pump(&mut s);
}

/// [`run_ready`]'s pump unless another thread is at it (a title polling a fence).
pub(crate) fn run_ready_if_free() {
    if let Some(mut s) = try_state() {
        pump(&mut s);
    }
}

/// Tests: `segment` held on `queue` behind its waits, then a pump.
#[cfg(test)]
pub(crate) fn hold(queue: usize, segment: Arc<Segment>) {
    workers();
    let mut s = state();
    let waits = segment.waits.clone();
    s.held.push(queue, Item::Segment(segment, waits));
    pump(&mut s);
}

/// Tests: whether `queue` holds work.
#[cfg(test)]
pub(crate) fn holds(queue: usize) -> bool {
    state().held.holds_work(queue)
}

/// Starts, once, the dedicated Metal submit worker and completion worker.
fn workers() {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        let _ = std::thread::Builder::new().name("macbox metal submit".into()).spawn(|| {
            let Some(m) = super::metal() else { return };
            m.request_thread_qos("metal submit");
            loop {
                let job = {
                    let mut q = SUBMIT.lock().unwrap_or_else(|e| e.into_inner());
                    if q.is_empty() {
                        let tw = stats_timing_on().then(std::time::Instant::now);
                        while q.is_empty() {
                            q = wait_rechecking(&SUBMIT_CV, q);
                        }
                        if let Some(tw) = tw {
                            SUBMIT_WAIT_NS.fetch_add(tw.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        }
                    }
                    let first = q.pop_front().unwrap();
                    // `execute` enqueues its batch right after its uploads: wait
                    // for it rather than commit the uploads alone.
                    if matches!(first, SubmitJob::Uploads { .. }) && q.is_empty() {
                        q = SUBMIT_CV.wait_timeout(q, Duration::from_millis(1)).unwrap_or_else(|e| e.into_inner()).0;
                    }
                    // Coalesce an Uploads job with an immediately-following non-empty Batch,
                    // and coalesce back-to-back queued non-empty Batches up to 56k words so
                    // steady-state CB count stays low while an idle queue still commits immediately.
                    let mut job = match first {
                        SubmitJob::Uploads { seq: up_seq, mut stream, staging }
                            if matches!(q.front(), Some(SubmitJob::Batch { words, .. }) if !words.is_empty()) =>
                        {
                            let Some(SubmitJob::Batch { seq: b_seq, words, keep_bytes, mut owed }) = q.pop_front() else {
                                unreachable!()
                            };
                            let up = stream.sealed();
                            let mut combined = Vec::with_capacity(up.len() + 1 + words.len());
                            combined.extend_from_slice(up);
                            combined.push(super::Stream::BARRIER_WORD);
                            combined.extend_from_slice(&words);
                            owed.staging.extend(staging);
                            SubmitJob::Batch { seq: up_seq.max(b_seq), words: combined, keep_bytes, owed }
                        }
                        other => other,
                    };
                    if let SubmitJob::Batch { ref mut seq, ref mut words, ref mut keep_bytes, ref mut owed } = job
                        && !words.is_empty()
                    {
                        const MAX_MERGED_WORDS: usize = 56_000;
                        while matches!(
                            q.front(),
                            Some(SubmitJob::Batch { words: next, .. })
                                if !next.is_empty() && words.len() + next.len() <= MAX_MERGED_WORDS
                        ) {
                            let Some(SubmitJob::Batch { seq: next_seq, words: next_words, keep_bytes: next_keep, owed: next_owed }) =
                                q.pop_front()
                            else {
                                unreachable!()
                            };
                            *seq = (*seq).max(next_seq);
                            words.push(super::Stream::BARRIER_WORD);
                            words.extend_from_slice(&next_words);
                            keep_bytes.extend(next_keep);
                            owed.writes.extend(next_owed.writes);
                            owed.signals.extend(next_owed.signals);
                            owed.pending_ids.extend(next_owed.pending_ids);
                            owed.segments.extend(next_owed.segments);
                            owed.pins.extend_from(next_owed.pins);
                            owed.staging.extend(next_owed.staging);
                        }
                    }
                    job
                };
                let _doing = Doing::start(match &job {
                    SubmitJob::Batch { words, .. } if words.is_empty() => 2,
                    SubmitJob::Batch { .. } => 1,
                    SubmitJob::Uploads { .. } => 3,
                    SubmitJob::Signal { .. } => 4,
                    SubmitJob::Present { .. } => 5,
                    SubmitJob::Sync(_) => 0,
                });
                match job {
                    SubmitJob::Batch { seq, words, keep_bytes, owed } => {
                        if words.is_empty() {
                            // Before the look at what is owed: a payer that
                            // took the last entry may still be paying it.
                            let paying = paying();
                            let (pay_now, last) = {
                                let mut c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
                                let last = c.last;
                                let p = if can_pay_immediately(&c.owed, m.completed(), last) {
                                    Some(owed)
                                } else {
                                    owe(&mut c.owed, last, owed);
                                    OWING.notify_one();
                                    None
                                };
                                (p, last)
                            };
                            record_committed_token(seq, last);
                            if let Some(owed) = pay_now {
                                pay(owed);
                                drop(paying);
                                let mut s = state();
                                pump(&mut s);
                            }
                            continue;
                        }
                        let res = m.submit_words(&words);
                        drop(keep_bytes);
                        let serial = match res {
                            Ok(serial) => {
                                if sync() {
                                    m.wait(serial, Duration::from_secs(2));
                                }
                                Some(serial)
                            }
                            Err(bad) => {
                                if STREAM_ERRORS.fetch_add(1, Ordering::Relaxed) == 0 {
                                    tracing::error!(word = bad, "metal: a recorded stream did not decode");
                                }
                                None
                            }
                        };
                        let mut owed = owed;
                        let s = {
                            let mut c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
                            let s = match serial {
                                Some(s) => {
                                    c.last = c.last.max(s);
                                    owed.committed = Some(std::time::Instant::now());
                                    s
                                }
                                None => c.last,
                            };
                            owed.serial = s;
                            owe(&mut c.owed, s, owed);
                            OWING.notify_one();
                            s
                        };
                        record_committed_token(seq, s);
                    }
                    SubmitJob::Uploads { seq, mut stream, staging } => {
                        let res = m.submit(&mut stream);
                        let s = {
                            let mut c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
                            match res {
                                Ok(serial) => {
                                    c.last = c.last.max(serial);
                                    owe(&mut c.owed, serial, Owed { staging, committed: Some(std::time::Instant::now()), ..Default::default() });
                                    OWING.notify_one();
                                    serial
                                }
                                Err(_) => c.last,
                            }
                        };
                        record_committed_token(seq, s);
                    }
                    SubmitJob::Signal { fence, value, pending_id } => {
                        // As for an empty batch: behind whoever pays now.
                        let _paying = paying();
                        let immediate = {
                            let mut c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
                            if can_pay_immediately(&c.owed, m.completed(), c.last) {
                                true
                            } else {
                                let last = c.last;
                                owe(
                                    &mut c.owed,
                                    last,
                                    Owed {
                                        signals: vec![(fence, value)],
                                        pending_ids: vec![pending_id],
                                        ..Default::default()
                                    },
                                );
                                OWING.notify_one();
                                false
                            }
                        };
                        if immediate {
                            crate::fence::advance(fence as This, value);
                            finish_pending(&[pending_id]);
                        }
                    }
                    SubmitJob::Present { frame, size, texture, overlay } => {
                        note_present_on_submit(frame);
                        let tex_h = texture.as_ref().map_or(0, |t| t.handle);
                        let ov_h = overlay.as_ref().map_or(0, |t| t.handle);
                        m.present(frame, size, tex_h, ov_h, false);
                        drop(texture);
                        drop(overlay);
                        let mut pending = PENDING_PRESENTS.lock().unwrap_or_else(|e| e.into_inner());
                        *pending = pending.saturating_sub(1);
                        PRESENT_CV.notify_all();
                    }
                    SubmitJob::Sync(pair) => {
                        let (lock, cv) = &*pair;
                        let mut done = lock.lock().unwrap_or_else(|e| e.into_inner());
                        *done = true;
                        cv.notify_all();
                    }
                }
            }
        });
        let _ = std::thread::Builder::new().name("macbox metal completion".into()).spawn(|| {
            let Some(m) = super::metal() else { return };
            m.request_thread_qos("metal completion");
            loop {
                let next = {
                    let mut c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
                    while c.owed.is_empty() {
                        let poll = if HOLDING.load(Ordering::Relaxed) { HELD_POLL } else { IDLE_POLL };
                        c = OWING.wait_timeout(c, poll).unwrap_or_else(|e| e.into_inner()).0;
                        if c.owed.is_empty() && HOLDING.load(Ordering::Relaxed) {
                            drop(c);
                            // Held work whose waits a title store may meet.
                            if let Some(mut s) = try_state() {
                                POLL_RUNS.fetch_add(u64::from(pump(&mut s)), Ordering::Relaxed);
                            }
                            c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
                        }
                    }
                    c.owed.front().map_or(0, |(serial, _)| *serial)
                };
                m.wait(next, Duration::from_millis(100));
                note_gpu_errors(m);
                if complete() {
                    let mut s = state();
                    pump(&mut s);
                }
            }
        });
    });
}

/// On GPU errors new since the last call: the lifetime log's dump
/// (`super::lifetime`), with the oldest serial still owed and the frames
/// in flight.
fn note_gpu_errors(m: &super::Metal) {
    static SEEN: AtomicU64 = AtomicU64::new(0);
    let errors = m.errors();
    if errors == 0 || SEEN.swap(errors, Ordering::Relaxed) == errors {
        return;
    }
    let oldest_owed = COMPLETION.lock().unwrap_or_else(|e| e.into_inner()).owed.front().map(|(s, _)| *s);
    super::lifetime::check_errors(errors, oldest_owed, frames_in_flight());
}

/// Carries a segment boundary's `need_barrier` across empty segments so a
/// barrier requested on an empty segment still fires before the next non-empty
/// segment in the same batch.
fn step_barrier(any_commands: bool, pending_barrier: &mut bool, need_barrier: bool, has_commands: bool) -> bool {
    if need_barrier {
        *pending_barrier = true;
    }
    if !has_commands {
        return false;
    }
    let emit = any_commands && *pending_barrier;
    *pending_barrier = false;
    emit
}

/// Empty batches and fence signals may pay immediately only once both the GPU
/// has reached `last` and no earlier serial's writes/signals are still queued
/// in `owed` waiting for the completion thread to pay them.
fn can_pay_immediately(owed: &VecDeque<(u64, Owed)>, completed: u64, last: u64) -> bool {
    owed.is_empty() && completed >= last
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_segment_carries_barrier_to_next_non_empty_segment() {
        let mut any_commands = false;
        let mut pending = false;

        // First non-empty segment: no prior commands -> no barrier emitted.
        assert!(!step_barrier(any_commands, &mut pending, true, true));
        any_commands = true;
        assert!(!pending);

        // Empty segment requests a barrier: nothing emitted yet, carried forward.
        assert!(!step_barrier(any_commands, &mut pending, true, false));
        assert!(pending);

        // Second empty segment without its own barrier keeps pending set.
        assert!(!step_barrier(any_commands, &mut pending, false, false));
        assert!(pending);

        // Next non-empty segment (even with need_barrier=false) emits the carried barrier.
        assert!(step_barrier(any_commands, &mut pending, false, true));
        assert!(!pending);

        // Following non-empty segment without a barrier emits none.
        assert!(!step_barrier(any_commands, &mut pending, false, true));
    }

    #[test]
    fn fifo_completion_waits_while_earlier_owed_entries_remain_unpaid() {
        let mut owed = VecDeque::new();
        assert!(can_pay_immediately(&owed, 5, 5));
        assert!(!can_pay_immediately(&owed, 4, 5));

        // Even once GPU completed >= last, queued unpaid writes/signals must go first.
        owe(&mut owed, 5, Owed { signals: vec![(1, 10)], ..Default::default() });
        assert!(!can_pay_immediately(&owed, 5, 5));
        assert!(!can_pay_immediately(&owed, 99, 5));

        owed.pop_front();
        assert!(can_pay_immediately(&owed, 5, 5));
    }

    /// Two payers never interleave: the second waits until the first has
    /// paid what it took, so a later serial's fence value is never published
    /// before an earlier one's (and then overwritten by it).
    #[test]
    fn a_second_payer_waits_until_the_first_has_paid_what_it_took() {
        use std::sync::mpsc;

        let paying = Arc::new(Mutex::new(()));
        let completion = Arc::new(Mutex::new(CompletionState { owed: VecDeque::new(), last: 2 }));
        let paid = Arc::new(Mutex::new(Vec::<u64>::new()));
        let signal = |value: u64| Owed { signals: vec![(1, value)], ..Default::default() };
        owe(&mut completion.lock().unwrap().owed, 1, signal(10));

        // The first payer takes serial 1 and stops in the middle of paying it.
        let (taken, wait_taken) = mpsc::channel::<()>();
        let (go, wait_go) = mpsc::channel::<()>();
        let first = {
            let (paying, completion, paid) = (paying.clone(), completion.clone(), paid.clone());
            std::thread::spawn(move || {
                pay_finished(&paying, &completion, || 1, |owed| {
                    taken.send(()).unwrap();
                    wait_go.recv().unwrap();
                    paid.lock().unwrap().extend(owed.signals.iter().map(|&(_, v)| v));
                })
            })
        };
        wait_taken.recv().unwrap();
        // Serial 2 finishes meanwhile; nothing but it is owed now.
        owe(&mut completion.lock().unwrap().owed, 2, signal(20));
        let (started, wait_started) = mpsc::channel::<()>();
        let second = {
            let (paying, completion, paid) = (paying.clone(), completion.clone(), paid.clone());
            std::thread::spawn(move || {
                started.send(()).unwrap();
                pay_finished(&paying, &completion, || 2, |owed| {
                    paid.lock().unwrap().extend(owed.signals.iter().map(|&(_, v)| v));
                })
            })
        };
        wait_started.recv().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(paid.lock().unwrap().is_empty(), "serial 2 was paid while serial 1 was being paid");
        // What the submit worker asks before it pays a Signal at once: it
        // holds `paying` for the question, so it cannot ask in this state.
        assert!(paying.try_lock().is_err());
        go.send(()).unwrap();
        assert!(first.join().unwrap());
        assert!(second.join().unwrap());
        assert_eq!(*paid.lock().unwrap(), [10, 20]);
        assert!(completion.lock().unwrap().owed.is_empty());
        // Nothing finished: nothing paid.
        assert!(!pay_finished(&paying, &completion, || 99, |_| unreachable!()));
    }

    /// The title-cost part of a frame line: each sum's growth, a frame.
    #[test]
    fn title_costs_are_the_growth_of_their_sums_a_frame() {
        let before = [(0, 0), (1, 0), (10, 1_000_000), (0, 0), (2, 5_000_000), (0, 0), (0, 0), (7, 0)];
        let now = [
            ("gpu_latency", 4, 800_000_000),
            ("fence_event_wait", 3, 600_000_000),
            ("execute", 46, 73_000_000),
            ("queue_lock", 0, 4_000_000),
            ("unmap_gpu_wait", 5, 905_000_000),
            ("reuse_gpu_wait", 0, 0),
            ("wrap", 3, 1_500_000),
            ("unwrap", 7, 0),
        ];
        assert_eq!(
            title_costs_text(&before, &now, 2.0),
            "gpu_latency=400.0ms(2.0) fence_event_wait=300.0ms(1.0) execute=36.0ms(18.0) queue_lock=2.0ms(0.0) unmap_gpu_wait=450.0ms(1.5) reuse_gpu_wait=0.0ms(0.0) wrap=0.8ms(1.5) unwrap=0.0ms(0.0)"
        );
    }

    /// Many payers over many serials: every Signal is paid once, in serial
    /// order.
    /// A waiter whose wake never arrives still sees what it waits for.
    /// The submit worker's job shows in a long wait's line until it ends.
    #[test]
    fn the_submit_workers_job_is_named_until_it_ends() {
        {
            let _doing = Doing::start(5);
            assert!(doing_text().starts_with("a present for "), "{}", doing_text());
        }
        assert_eq!(doing_text(), "idle");
    }

    /// A long wait is said at 4 s, then 8, 16...; never before 4 s.
    #[test]
    fn a_long_wait_is_said_at_4_8_16_s() {
        let now = std::time::Instant::now();
        let mut next = 0;
        note_long_wait("test", now, &mut next);
        assert_eq!(next, 4, "not said before 4 s");
        let since = now - Duration::from_secs(5);
        note_long_wait("test", since, &mut next);
        assert_eq!(next, 8);
        note_long_wait("test", since, &mut next);
        assert_eq!(next, 8, "said once a mark");
        let since = now - Duration::from_secs(17);
        note_long_wait("test", since, &mut next);
        assert_eq!(next, 18);
    }

    #[test]
    fn a_wait_looks_again_without_a_wake() {
        let pair = Arc::new((Mutex::new(false), Condvar::new()));
        let waiter = pair.clone();
        let waited = std::thread::spawn(move || {
            let (lock, cv) = &*waiter;
            let mut done = lock.lock().unwrap();
            while !*done {
                done = wait_rechecking(cv, done);
            }
        });
        std::thread::sleep(Duration::from_millis(60));
        // Set with no notify at all: the lost wake.
        *pair.0.lock().unwrap() = true;
        let since = std::time::Instant::now();
        while !waited.is_finished() {
            assert!(since.elapsed() < Duration::from_secs(2), "a waiter nobody woke never returned");
            std::thread::sleep(Duration::from_millis(1));
        }
        waited.join().unwrap();
    }

    #[test]
    fn payers_racing_over_many_serials_pay_them_in_order() {
        let paying = Arc::new(Mutex::new(()));
        let completion = Arc::new(Mutex::new(CompletionState { owed: VecDeque::new(), last: 0 }));
        let done = Arc::new(AtomicU64::new(0));
        let paid = Arc::new(Mutex::new(Vec::<u64>::new()));
        const SERIALS: u64 = 2000;
        let payers: Vec<_> = (0..6)
            .map(|_| {
                let (paying, completion, done, paid) = (paying.clone(), completion.clone(), done.clone(), paid.clone());
                std::thread::spawn(move || {
                    while paid.lock().unwrap().len() < SERIALS as usize {
                        pay_finished(&paying, &completion, || done.load(Ordering::Acquire), |owed| {
                            std::thread::yield_now();
                            paid.lock().unwrap().extend(owed.signals.iter().map(|&(_, v)| v));
                        });
                    }
                })
            })
            .collect();
        for serial in 1..=SERIALS {
            owe(
                &mut completion.lock().unwrap().owed,
                serial,
                Owed { signals: vec![(1, serial)], ..Default::default() },
            );
            done.store(serial, Ordering::Release);
        }
        for p in payers {
            p.join().unwrap();
        }
        let paid = paid.lock().unwrap();
        assert_eq!(paid.len(), SERIALS as usize);
        assert!(paid.windows(2).all(|w| w[0] < w[1]), "a later serial was paid before an earlier one");
    }
}
