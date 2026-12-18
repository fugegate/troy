//! The console's DirectStorage (`XCRDAPI.dll`): a factory that opens files
//! and creates request queues and status arrays the title polls. Its
//! interfaces have grown since 2020 (new interface ids, new slots); the
//! slots here are the ones a console title calls, read from its call
//! sites. Slots nobody has needed yet log their offset.
//!
//! Submitted requests of every queue run on one pool of workers, as the
//! console's hardware runs them: in parallel, started in queue order,
//! queues served by weighted round robin over their priorities (about 10x
//! per level, counted in bytes), with at most the staging buffer's worth of
//! compressed source in flight. Each request reads its source (a file or
//! memory), inflates zlib data and/or unpacks BCPack data, and writes the
//! destination (an address, or physical pages). Completion is what stays
//! in order: a status entry is written once every request enqueued before
//! it on its queue has finished, with the first failure (in queue order)
//! since the previous status entry, or success.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ffi::{c_char, c_void};
use std::os::windows::fs::FileExt;
use std::os::windows::io::FromRawHandle;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};

use gdk_formats::bcpack::{self, Tables};

use super::xasync::{E_INVALIDARG, E_NOINTERFACE, E_NOTIMPL, E_OUTOFMEMORY, E_PENDING};
use super::xgameruntime::{Guid, HRESULT, Methods, Object, S_OK, add_ref, missing, put, text};
use crate::{HleModule, hle_export};

/// The factory interface a console title asks for.
const FACTORY: Guid = Guid::new(
    0x6295_9d11,
    0xd45f,
    0x4884,
    [0xa0, 0xa3, 0xf7, 0x86, 0x2e, 0xa2, 0x43, 0xae],
);
/// `HRESULT_FROM_WIN32(ERROR_HANDLE_EOF)`: the source ends early.
const END_OF_FILE: HRESULT = 0x8007_0026_u32 as i32;
/// `HRESULT_FROM_WIN32(ERROR_INVALID_DATA)`: a bad compressed stream.
const INVALID_DATA: HRESULT = 0x8007_000D_u32 as i32;

type Out = *mut *mut c_void;

static FACTORY_OBJECT: Object = Object::new("dstorage factory", &FACTORY_VTABLE);

pub extern "system" fn DStorageGetFactory(iid: *const Guid, out: Out) -> HRESULT {
    // SAFETY: the title passes a GUID (null tolerated).
    match unsafe { iid.as_ref() } {
        Some(&iid) if iid == FACTORY => {
            put(out, std::ptr::from_ref(&FACTORY_OBJECT).cast_mut().cast())
        }
        iid => {
            tracing::warn!(iid = ?iid.map(Guid::to_string), "DStorageGetFactory: unknown interface");
            E_NOINTERFACE
        }
    }
}

/// One of our objects with state: the runtime's object header (method
/// table first), a reference count, then `T`.
#[repr(C)]
struct Instance<T> {
    base: Object,
    refs: AtomicU32,
    state: T,
}

impl<T> Instance<T> {
    fn create(base: Object, state: T) -> *mut c_void {
        Box::into_raw(Box::new(Instance {
            base,
            refs: AtomicU32::new(1),
            state,
        }))
        .cast()
    }
}

extern "system" fn add_ref_instance<T>(this: *const Instance<T>) -> u32 {
    // SAFETY: an instance we created and the title still holds.
    unsafe { &*this }.refs.fetch_add(1, Ordering::Relaxed) + 1
}

extern "system" fn release<T>(this: *mut Instance<T>) -> u32 {
    // SAFETY: as above.
    let left = unsafe { &*this }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if left == 0 {
        // SAFETY: the last reference; created by `Instance::create`.
        drop(unsafe { Box::from_raw(this) });
    }
    left
}

fn iid_text(iid: *const Guid) -> String {
    // SAFETY: the title passes a GUID (null tolerated).
    unsafe { iid.as_ref() }.map_or_else(|| "null".into(), Guid::to_string)
}

/// `HRESULT_FROM_WIN32` of a host error.
fn from_win32(error: &std::io::Error) -> HRESULT {
    error
        .raw_os_error()
        .map_or(E_INVALIDARG, |e| (0x8007_0000 | (e as u32 & 0xffff)) as i32)
}

// The factory.

type Factory = *const Object;

/// Opens `path` for reading; the file object owns the handle.
extern "system" fn open_file(_: Factory, path: *const u16, iid: *const Guid, out: Out) -> HRESULT {
    const GENERIC_READ: u32 = 0x8000_0000;
    const FILE_SHARE_READ: u32 = 1;
    const OPEN_EXISTING: u32 = 3;
    if path.is_null() {
        return E_INVALIDARG;
    }
    // Goes through `files`, so paths on our virtual drives work too.
    let handle = super::files::CreateFileW(
        path,
        GENERIC_READ,
        FILE_SHARE_READ,
        std::ptr::null(),
        OPEN_EXISTING,
        0,
        std::ptr::null_mut(),
    );
    // SAFETY: the title passes a NUL-terminated path.
    let name = unsafe {
        let len = (0..).take_while(|&i| *path.add(i) != 0).count();
        String::from_utf16_lossy(std::slice::from_raw_parts(path, len))
    };
    if handle as isize == -1 {
        let error = std::io::Error::last_os_error();
        tracing::warn!(path = name, %error, "dstorage: opening a file failed");
        return from_win32(&error);
    }
    tracing::info!(path = name, iid = iid_text(iid), "dstorage: file opened");
    // SAFETY: a handle we just opened and nobody else owns.
    let file = unsafe { std::fs::File::from_raw_handle(handle) };
    let file = Instance::create(Object::new("dstorage file", &FILE_VTABLE), File { file, path: name });
    put(out, file)
}

/// `(capacity, name, iid, out)`.
extern "system" fn create_status_array(
    _: Factory,
    capacity: u32,
    name: *const c_char,
    iid: *const Guid,
    out: Out,
) -> HRESULT {
    tracing::info!(
        capacity,
        name = text(name).unwrap_or_default(),
        iid = iid_text(iid),
        "dstorage: status array"
    );
    let entries = (0..capacity).map(|_| AtomicI32::new(S_OK)).collect();
    let array = Instance::create(
        Object::new("dstorage status array", &STATUS_VTABLE),
        StatusArray { entries },
    );
    put(out, array)
}

/// The queue's description: as in 2020 (source type, capacity, priority,
/// name), plus the queue's options, which a console title sets to 1.
/// The console SDK's header: bit 0 is "auto-submit disabled", so the queue
/// waits for the title's Submit instead of submitting itself half full
/// (honoured with [`options_on`]).
#[repr(C)]
struct QueueDesc {
    source_type: u64,
    capacity: u16,
    priority: i8,
    name: *const c_char,
    options: u64,
}

/// [`QueueDesc::options`]: the queue submits only at the title's Submit.
const AUTO_SUBMIT_DISABLED: u64 = 1;

/// mac: `MACBOX_DSTORAGE_OPTIONS=1` (off by default): a queue created
/// with auto-submit disabled is not submitted half full, only at the
/// title's Submit (and when it is full while the title waits to enqueue,
/// which it could not get out of otherwise). Without it every queue
/// submits itself half full, holding back its reads into physical pages,
/// whose page lists the title may not have written yet.
fn options_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("MACBOX_DSTORAGE_OPTIONS").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                "MACBOX_DSTORAGE_OPTIONS=1: DirectStorage queues created with auto-submit disabled wait for the title's Submit"
            );
        }
        on
    })
}

extern "system" fn create_queue(
    _: Factory,
    desc: *const QueueDesc,
    iid: *const Guid,
    out: Out,
) -> HRESULT {
    // SAFETY: the title passes its description (null tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let name = text(desc.name).unwrap_or_default();
    tracing::info!(
        source = desc.source_type,
        capacity = desc.capacity,
        priority = desc.priority,
        name,
        options = desc.options,
        iid = iid_text(iid),
        "dstorage: queue"
    );
    let Some(scheduler) = scheduler() else {
        return E_OUTOFMEMORY;
    };
    let mut lanes = scheduler.lock();
    let id = lanes.next_id;
    lanes.next_id += 1;
    let mut lane = Lane::new(desc.priority, desc.capacity);
    lane.auto_submit = auto_submits(options_on(), desc.options);
    lanes.lanes.insert(id, lane);
    drop(lanes);
    put(
        out,
        Instance::create(Object::new("dstorage queue", &QUEUE_VTABLE), Queue { id }),
    )
}

/// a console title asks for 32 MiB and stops if this fails.
extern "system" fn set_staging_buffer_size(_: Factory, size: u32) -> HRESULT {
    tracing::info!(size, "dstorage: staging buffer size");
    if let Some(scheduler) = scheduler() {
        scheduler.lock().staging = staging_limit(u64::from(size), staging_floor());
    }
    S_OK
}

/// mac: `MACBOX_DSTORAGE_STAGING_MB=<n>` (1 to 4096; unset: off): the
/// compressed source bytes workers may hold in flight are at least `n` MiB,
/// whatever staging buffer the title asks for. The console's buffer is a
/// piece of its hardware path; here a request's staging is a buffer of ours
/// from the host's memory, and the limit only decides how many compressed
/// requests run at once: with the console's 32 MiB, a few multi-megabyte
/// requests leave the other workers idle (`staging_waits` in the summary
/// line). Requests still start in queue order and status entries still land
/// in order; more of them decode at once, so more host memory and cores are
/// in use while a burst lasts.
fn staging_floor() -> u64 {
    static FLOOR: OnceLock<u64> = OnceLock::new();
    *FLOOR.get_or_init(|| {
        let floor = staging_floor_rule(std::env::var("MACBOX_DSTORAGE_STAGING_MB").ok().as_deref());
        if floor != 0 {
            tracing::info!(
                mib = floor >> 20,
                "MACBOX_DSTORAGE_STAGING_MB: compressed DirectStorage requests in flight are bounded by this, not by the title's staging buffer size"
            );
        }
        floor
    })
}

/// [`staging_floor`]'s rule: 1 to 4096 MiB in bytes, else 0 (off).
fn staging_floor_rule(value: Option<&str>) -> u64 {
    value
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|n| (1..=4096).contains(n))
        .map_or(0, |n| n << 20)
}

/// The staging limit the scheduler holds to: what the title asked for, or
/// `floor` ([`staging_floor`]) where that is more.
fn staging_limit(asked: u64, floor: u64) -> u64 {
    asked.max(floor)
}

static FACTORY_VTABLE: Methods<16> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    missing::<3> as *const (),            // 0x18 (2020: queue creation)
    open_file as *const (),               // 0x20
    create_status_array as *const (),     // 0x28
    missing::<6> as *const (),            // 0x30 (2020: CPU affinity)
    missing::<7> as *const (),            // 0x38 (2020: debug flags)
    set_staging_buffer_size as *const (), // 0x40
    missing::<9> as *const (),
    create_queue as *const (), // 0x50
    missing::<11> as *const (),
    missing::<12> as *const (),
    missing::<13> as *const (),
    missing::<14> as *const (),
    missing::<15> as *const (),
]);

// Files.

struct File {
    file: std::fs::File,
    /// As the title named it (diagnostics).
    path: String,
}

static FILE_VTABLE: Methods<8> = Methods([
    missing::<0> as *const (),
    add_ref_instance::<File> as *const (),
    release::<File> as *const (),
    missing::<3> as *const (),
    missing::<4> as *const (),
    missing::<5> as *const (),
    missing::<6> as *const (),
    missing::<7> as *const (),
]);

// Status arrays.

struct StatusArray {
    entries: Box<[AtomicI32]>,
}

type Array = *mut Instance<StatusArray>;

/// The result of the requests before entry `index`: pending, the first
/// failure, or success.
extern "system" fn status_result(this: Array, index: u32) -> HRESULT {
    // SAFETY: an array we created and the title still holds.
    let entries = &unsafe { &*this }.state.entries;
    entries
        .get(index as usize)
        .map_or(E_INVALIDARG, |e| e.load(Ordering::Acquire))
}

/// a console title polls this (entry 0, a `Sleep(1)` loop) and never
/// reads the result itself.
extern "system" fn is_complete(this: Array, index: u32) -> bool {
    status_result(this, index) != E_PENDING
}

static STATUS_VTABLE: Methods<5> = Methods([
    missing::<0> as *const (),
    add_ref_instance::<StatusArray> as *const (),
    release::<StatusArray> as *const (),
    is_complete as *const (),   // 0x18
    status_result as *const (), // 0x20
]);

// Queues.

/// A queue object: its lane in the scheduler.
struct Queue {
    id: u64,
}

impl Drop for Queue {
    fn drop(&mut self) {
        close_lane(self.id);
    }
}

type QueueRef = *const Instance<Queue>;

/// Every queue's requests, run by a pool of workers.
struct Scheduler {
    lanes: Mutex<Lanes>,
    /// Requests to start, or staging space freed.
    work: Condvar,
    /// A request finished (for full queues and `close`).
    finished: Condvar,
}

/// Priority weights per class (low, normal, high and real-time), as the
/// console's: about 10x per level, counted against request sizes.
const COST: [u64; 3] = [100, 10, 1];
/// The console's default staging buffer.
const STAGING: u64 = 32 << 20;

struct Lanes {
    lanes: HashMap<u64, Lane>,
    next_id: u64,
    /// Submission order over all queues.
    next_seq: u64,
    /// Bytes of staging held by running requests, and the limit.
    staged: u64,
    staging: u64,
    /// Workers waiting for work, and threads waiting for a read to finish
    /// (a full queue, a closing one): who a wake has to reach.
    idle: usize,
    finish_waiters: usize,
    /// Weighted round robin: each class's virtual time (bytes × cost), and
    /// the time of the last start; within a class, the lane clock of the
    /// last start.
    clock: [u64; 3],
    now: u64,
    lane_now: [u64; 3],
    /// Since the last debug summary: requests, bytes written, time spent
    /// running them.
    done: (u64, u64, std::time::Duration),
    refused: u64,
    /// BCPack bytes written and time spent on them.
    bcpack: (u64, std::time::Duration),
    /// Requests into physical pages.
    pages: u64,
    since: Option<std::time::Instant>,
    /// When a read last started or finished, and when the watchdog last
    /// said that none did ([`Lanes::stalled`]).
    progress: std::time::Instant,
    stall_logged: Option<std::time::Instant>,
    /// mac: commands keep the sequence numbers of their enqueue order while
    /// held ([`order_on`], `MACBOX_DSTORAGE_ORDER=1`; macOS Metal port
    /// f28024f6).
    ordered: bool,
    /// mac: Submits that released held commands after reads queued behind
    /// them were numbered, and the reads and status entries they released
    /// (with [`Lanes::ordered`] these keep their place, else they go
    /// behind the later reads).
    overtaken: [u64; 3],
}

/// mac: whether DirectStorage commands keep the sequence numbers of their
/// enqueue order while a queue that submitted itself holds them (from
/// macOS Metal port f28024f6, their issue): only with
/// `MACBOX_DSTORAGE_ORDER=1`. Without it a held read into physical pages,
/// and a status entry behind it, are numbered only at the title's Submit:
/// after plain reads queued later, so held reads start after those, and a
/// status entry waits for later reads and can report their failure.
fn order_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("MACBOX_DSTORAGE_ORDER").is_some_and(|v| v != "0");
        if on {
            tracing::info!(
                "MACBOX_DSTORAGE_ORDER=1: held DirectStorage reads and status entries keep their enqueue order"
            );
        }
        on
    })
}

/// Whether a queue created with `options` submits itself half full;
/// `honoured`: [`options_on`].
fn auto_submits(honoured: bool, options: u64) -> bool {
    !(honoured && options & AUTO_SUBMIT_DISABLED != 0)
}

/// A queue's requests in the scheduler.
struct Lane {
    class: usize,
    capacity: usize,
    /// Bytes started, for round robin among the lanes of a class.
    clock: u64,
    /// Enqueued, not yet submitted.
    unsubmitted: Vec<Command>,
    /// Left out when the queue submitted itself, until the title's Submit:
    /// reads into physical pages and the status entries behind them, with
    /// the sequence numbers of their enqueue order when
    /// [`Lanes::ordered`] (else `None`: numbered at the Submit).
    held: Vec<(Option<u64>, Command)>,
    /// mac: a read was numbered while this lane held a read (queued later
    /// than it), since the last Submit that released the held ones.
    overtaken: bool,
    /// Submitted, by sequence number: reads not started, status entries
    /// not written, reads running, and failures not yet reported.
    reads: BTreeMap<u64, Request>,
    statuses: BTreeMap<u64, Status>,
    running: BTreeSet<u64>,
    failures: BTreeMap<u64, HRESULT>,
    closed: bool,
    /// Whether the queue submits itself half full (unless the title
    /// disabled that, [`options_on`]).
    auto_submit: bool,
    /// When each unsubmitted command was enqueued, and by sequence number
    /// when each numbered one was (for the summary's waits; a command
    /// numbered only at a late Submit counts from then).
    unsubmitted_at: Vec<std::time::Instant>,
    since: BTreeMap<u64, std::time::Instant>,
    /// Since the last summary.
    waits: Waits,
}

/// What a lane's commands waited, since the last summary line.
#[derive(Default, Clone, Copy)]
struct Waits {
    /// Reads started: their longest and summed time from enqueue to start
    /// (waiting for the title's Submit, for a worker, for staging).
    started: u64,
    start_max: std::time::Duration,
    start_sum: std::time::Duration,
    /// Status entries written: their longest and summed time from enqueue
    /// to written (what a polling title sees), and the longest time one
    /// stood between its last earlier read starting to run and being
    /// written (one slow read holding it back).
    statuses: u64,
    status_max: std::time::Duration,
    status_sum: std::time::Duration,
    /// Longest time commands stood enqueued before a Submit moved them.
    submit_lag_max: std::time::Duration,
}

impl Waits {
    fn add(&mut self, other: Waits) {
        self.started += other.started;
        self.start_max = self.start_max.max(other.start_max);
        self.start_sum += other.start_sum;
        self.statuses += other.statuses;
        self.status_max = self.status_max.max(other.status_max);
        self.status_sum += other.status_sum;
        self.submit_lag_max = self.submit_lag_max.max(other.submit_lag_max);
    }
}

/// Time workers spent inflating and unpacking (ns) and the bytes they
/// produced, and the title's threads' waits on full queues (count, ns):
/// since the last summary.
static INFLATE: (AtomicU64, AtomicU64) = (AtomicU64::new(0), AtomicU64::new(0));
static UNPACK: (AtomicU64, AtomicU64) = (AtomicU64::new(0), AtomicU64::new(0));
static FULL_WAITS: (AtomicU64, AtomicU64) = (AtomicU64::new(0), AtomicU64::new(0));
/// The longest single request since the last summary (ns), and its size.
static SLOWEST: (AtomicU64, AtomicU64) = (AtomicU64::new(0), AtomicU64::new(0));

/// `megabytes a second` of `bytes` made in `ns` of worker time (0: none).
fn rate(bytes: u64, ns: u64) -> f64 {
    if ns == 0 { 0.0 } else { bytes as f64 / 1e6 / (ns as f64 / 1e9) }
}

// SAFETY: requests point into title memory and our own objects, which stay
// valid until the title has seen them complete; status arrays count their
// references atomically.
unsafe impl Send for Lane {}

/// A read a worker runs.
struct Job {
    lane: u64,
    seq: u64,
    request: Request,
    staging: u64,
}

// SAFETY: as for `Lane`.
unsafe impl Send for Job {}

/// The scheduler, with its workers started on first use; `None` if not
/// even one worker could start.
fn scheduler() -> Option<&'static Scheduler> {
    static SCHEDULER: OnceLock<Option<Scheduler>> = OnceLock::new();
    static STARTED: std::sync::Once = std::sync::Once::new();
    let scheduler = SCHEDULER
        .get_or_init(|| {
            Some(Scheduler {
                lanes: Mutex::new(Lanes {
                    lanes: HashMap::new(),
                    next_id: 0,
                    next_seq: 0,
                    staged: 0,
                    staging: staging_limit(STAGING, staging_floor()),
                    idle: 0,
                    finish_waiters: 0,
                    clock: [0; 3],
                    now: 0,
                    lane_now: [0; 3],
                    done: Default::default(),
                    refused: 0,
                    bcpack: Default::default(),
                    pages: 0,
                    since: None,
                    progress: std::time::Instant::now(),
                    stall_logged: None,
                    ordered: order_on(),
                    overtaken: [0; 3],
                }),
                work: Condvar::new(),
                finished: Condvar::new(),
            })
        })
        .as_ref()?;
    STARTED.call_once(|| {
        // `MACBOX_DSTORAGE_WORKERS`: more reads in flight for storage
        // with a long wait per read (a network share), else one per core.
        let workers = std::env::var("MACBOX_DSTORAGE_WORKERS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&n| (1..=256).contains(&n))
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()));
        let started = (0..workers)
            .filter(|i| {
                std::thread::Builder::new()
                    .name(format!("dstorage {i}"))
                    .spawn(|| work(scheduler))
                    .is_ok()
            })
            .count();
        tracing::info!(workers = started, "dstorage: workers");
        // Not counted as a worker; without it only the stall line is lost.
        let _ = std::thread::Builder::new()
            .name("dstorage watch".into())
            .spawn(|| watch(scheduler));
    });
    Some(scheduler)
}

impl Scheduler {
    fn lock(&self) -> MutexGuard<'_, Lanes> {
        self.lanes.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Wakes up to `reads` idle workers, one per read that can start.
    fn wake(&self, lanes: &Lanes, reads: usize) {
        for _ in 0..reads.min(lanes.idle) {
            self.work.notify_one();
        }
    }

    /// Waits for a read to finish (or a queue to close), or [`RECHECK`]:
    /// every caller looks again at what it waits for.
    fn wait_finished<'a>(&self, mut lanes: MutexGuard<'a, Lanes>) -> MutexGuard<'a, Lanes> {
        lanes.finish_waiters += 1;
        let (mut lanes, _) = self
            .finished
            .wait_timeout(lanes, RECHECK)
            .unwrap_or_else(|e| e.into_inner());
        lanes.finish_waiters -= 1;
        lanes
    }
}

/// The longest a worker without work, or a thread waiting for a read to
/// finish, sleeps before it looks again by itself: a wake that never
/// arrives then costs this long, not the rest of the run. (Under Wine a
/// thread has been seen to stay in `WaitOnAddress` after the value it waits
/// on changed, until something else interrupted it.)
const RECHECK: std::time::Duration = std::time::Duration::from_millis(20);

/// How long no read may start or finish, with reads waiting or running,
/// before the watchdog says so, and how often it repeats that.
const STALL: std::time::Duration = std::time::Duration::from_secs(2);
const STALL_REPEAT: std::time::Duration = std::time::Duration::from_secs(5);

/// What the watchdog reports: reads waiting to start and running, commands
/// not yet submitted, workers idle, and how long the oldest command has
/// stood and no read has started or finished.
#[derive(Debug, PartialEq, Eq)]
struct Stall {
    waiting: usize,
    running: usize,
    unsubmitted: usize,
    idle: usize,
    oldest: std::time::Duration,
    quiet: std::time::Duration,
}

/// The watchdog: once a second, says when reads wait or run and none has
/// started or finished for [`STALL`]. On time, not on a completion as the
/// summary is: a scheduler that stopped completing reads still reports.
fn watch(scheduler: &'static Scheduler) {
    loop {
        std::thread::sleep(std::time::Duration::from_secs(1));
        let now = std::time::Instant::now();
        let stall = scheduler.lock().stalled(now);
        if let Some(s) = stall {
            tracing::warn!(
                "dstorage: stalled: no read started or finished for {:.1} s: waiting={} running={} idle={} \
                 unsubmitted={} oldest_ms={:.0}",
                s.quiet.as_secs_f64(),
                s.waiting,
                s.running,
                s.idle,
                s.unsubmitted,
                s.oldest.as_secs_f64() * 1e3,
            );
        }
    }
}

/// A worker: runs the next read of the most deserving queue.
fn work(scheduler: &'static Scheduler) {
    let mut lanes = scheduler.lock();
    loop {
        let Some(job) = lanes.start() else {
            // Timed: the worker looks for a read again by itself, so a
            // wake that does not arrive delays a read by `RECHECK` at most.
            lanes.idle += 1;
            lanes = scheduler
                .work
                .wait_timeout(lanes, RECHECK)
                .unwrap_or_else(|e| e.into_inner())
                .0;
            lanes.idle -= 1;
            continue;
        };
        // More reads wait: wake one idle worker more, which does the same in
        // turn rather than waking every worker on every submit and finish.
        if lanes.idle > 0 && lanes.lanes.values().any(|l| !l.reads.is_empty()) {
            scheduler.work.notify_one();
        }
        drop(lanes);
        let started = std::time::Instant::now();
        let result = execute(&job.request);
        lanes = scheduler.lock();
        lanes.finish(&job, result);
        lanes.count(&job, started);
        // Any staging freed by this read is picked up immediately by this
        // worker on the next loop iteration (which then wakes another idle
        // worker if more reads wait).
        if lanes.finish_waiters > 0 {
            scheduler.finished.notify_all();
        }
    }
}

impl Lanes {
    /// What the watchdog should say at `now`, if anything: reads wait or
    /// run, none has started or finished for [`STALL`], and it has not said
    /// so within [`STALL_REPEAT`]. Commands the title has not submitted are
    /// its own to move: they are counted, but alone are no stall.
    fn stalled(&mut self, now: std::time::Instant) -> Option<Stall> {
        let waiting: usize = self.lanes.values().map(|l| l.reads.len()).sum();
        let running: usize = self.lanes.values().map(|l| l.running.len()).sum();
        let quiet = now.saturating_duration_since(self.progress);
        if waiting + running == 0 || quiet < STALL {
            self.stall_logged = None;
            return None;
        }
        if self.stall_logged.is_some_and(|at| now.saturating_duration_since(at) < STALL_REPEAT) {
            return None;
        }
        self.stall_logged = Some(now);
        let first = self
            .lanes
            .values()
            .filter_map(|l| l.since.values().chain(&l.unsubmitted_at).min())
            .min();
        Some(Stall {
            waiting,
            running,
            unsubmitted: self.lanes.values().map(|l| l.unsubmitted.len() + l.held.len()).sum(),
            idle: self.idle,
            oldest: first.map_or(std::time::Duration::ZERO, |&at| now.saturating_duration_since(at)),
            quiet,
        })
    }

    /// Counts a finished request; every 5 s a debug line sums them up.
    fn count(&mut self, job: &Job, started: std::time::Instant) {
        if super::read_stats::on() {
            super::read_stats::add(source_name(&job.request), u64::from(job.request.source_size));
        }
        let (requests, bytes, busy) = &mut self.done;
        *requests += 1;
        *bytes += u64::from(job.request.destination_size);
        *busy += started.elapsed();
        let ran = started.elapsed().as_nanos() as u64;
        if SLOWEST.0.fetch_max(ran, Ordering::Relaxed) < ran {
            SLOWEST.1.store(u64::from(job.request.destination_size), Ordering::Relaxed);
        }
        if job.request.options & BCPACK != 0 {
            self.bcpack.0 += u64::from(job.request.destination_size);
            self.bcpack.1 += started.elapsed();
        }
        if job.request.options & PAGE_DESTINATION != 0 {
            self.pages += 1;
        }
        let since = *self.since.get_or_insert(started);
        let elapsed = since.elapsed();
        if elapsed.as_secs() >= 5 {
            let waiting: usize = self.lanes.values().map(|l| l.reads.len()).sum();
            let reading = READING.swap(0, Ordering::Relaxed) as f64 / 1e9;
            let secs = elapsed.as_secs_f64();
            let mut waits = Waits::default();
            let mut unsubmitted = 0;
            // The command that has stood longest without its read started
            // or its status entry written: seconds here mean one is stuck,
            // not that the title asks slowly.
            let mut oldest = std::time::Duration::ZERO;
            for lane in self.lanes.values_mut() {
                waits.add(std::mem::take(&mut lane.waits));
                unsubmitted += lane.unsubmitted.len() + lane.held.len();
                oldest = oldest.max(lane.oldest());
            }
            let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
            let mean = |sum: std::time::Duration, n: u64| ms(sum) / n.max(1) as f64;
            let inflate = (INFLATE.0.swap(0, Ordering::Relaxed), INFLATE.1.swap(0, Ordering::Relaxed));
            let unpack = (UNPACK.0.swap(0, Ordering::Relaxed), UNPACK.1.swap(0, Ordering::Relaxed));
            let full = (FULL_WAITS.0.swap(0, Ordering::Relaxed), FULL_WAITS.1.swap(0, Ordering::Relaxed));
            let slowest = (SLOWEST.0.swap(0, Ordering::Relaxed), SLOWEST.1.swap(0, Ordering::Relaxed));
            // mac: requests unpacked in native helpers, of all asked there (since the start).
            let native = gdk_gpu::bcpack_native_counts();
            let line = format!(
                "dstorage: last {secs:.1} s: requests={} mb_per_s={:.1} busy_workers={:.2} reading_workers={:.2} \
                 staging_waits={} staged_mb={} staging_mb={} bcpack_mb={} bcpack_workers={:.2} page_destinations={} waiting={waiting} \
                 unsubmitted={unsubmitted} oldest_ms={:.0} start_wait_ms(mean={:.1} max={:.0}) status_ms(n={} mean={:.1} max={:.0}) \
                 submit_lag_max_ms={:.0} slowest_request_ms={:.0}({}KB) inflate(mb_per_s={:.0} workers={:.2}) \
                 unpack(mb_per_s={:.0} workers={:.2}) full_queue_waits={}({:.0}ms) bcpack_native={}/{}",
                *requests,
                *bytes as f64 / secs / 1e6,
                busy.as_secs_f64() / secs,
                reading / secs,
                std::mem::take(&mut self.refused),
                self.staged >> 20,
                self.staging >> 20,
                self.bcpack.0 / 1_000_000,
                self.bcpack.1.as_secs_f64() / secs,
                std::mem::take(&mut self.pages),
                ms(oldest),
                mean(waits.start_sum, waits.started),
                ms(waits.start_max),
                waits.statuses,
                mean(waits.status_sum, waits.statuses),
                ms(waits.status_max),
                ms(waits.submit_lag_max),
                slowest.0 as f64 / 1e6,
                slowest.1 >> 10,
                rate(inflate.1, inflate.0),
                inflate.0 as f64 / 1e9 / secs,
                rate(unpack.1, unpack.0),
                unpack.0 as f64 / 1e9 / secs,
                full.0,
                full.1 as f64 / 1e6,
                native.0,
                native.0 + native.1,
            );
            // With the read statistics asked for (`MACBOX_READ_STATS=1`) the
            // summary is part of them: what bounds the reads (workers busy
            // decoding, workers in file reads, waits for staging, the
            // title's own pace when `waiting` stays 0).
            if super::read_stats::on() {
                tracing::info!("{line}");
            } else {
                tracing::debug!("{line}");
            }
            self.done = Default::default();
            self.bcpack = Default::default();
            self.since = None;
        }
    }

    /// Starts the next read of the class with the least virtual time, from
    /// its lane that has started the fewest bytes, if the staging buffer
    /// has room for it (or nothing else holds any). When it has not, the
    /// most deserving read that needs no staging (raw, or from memory) goes
    /// ahead of it rather than the worker sleeping: those never take room
    /// the waiting read needs, so it still starts as soon as it fits.
    fn start(&mut self) -> Option<Job> {
        let busy = || self.lanes.iter().filter(|(_, l)| !l.reads.is_empty());
        let (_, class) = busy().map(|(_, l)| (self.clock[l.class], l.class)).min()?;
        let (_, _, id) = busy()
            .filter(|(_, l)| l.class == class)
            .filter_map(|(&id, l)| Some((l.clock, *l.reads.keys().next()?, id)))
            .min()?;
        let (&seq, &request) = self.lanes.get(&id)?.reads.first_key_value()?;
        let staging = staging_bytes(&request);
        if self.staged > 0 && self.staged + staging > self.staging {
            self.refused += 1;
            let (id, seq) = self.unstaged()?;
            return self.begin(id, seq, 0);
        }
        self.begin(id, seq, staging)
    }

    /// The most deserving read that needs no staging: by class time, lane
    /// clock and sequence number, among the first [`UNSTAGED_SCAN`] reads
    /// of each lane.
    fn unstaged(&self) -> Option<(u64, u64)> {
        self.lanes
            .iter()
            .filter_map(|(&id, l)| {
                let (&seq, _) = l
                    .reads
                    .iter()
                    .take(UNSTAGED_SCAN)
                    .find(|(_, r)| staging_bytes(r) == 0)?;
                Some(((self.clock[l.class], l.clock, seq), id, seq))
            })
            .min()
            .map(|(_, id, seq)| (id, seq))
    }

    /// Starts read `seq` of lane `id`, holding `staging` bytes of staging.
    fn begin(&mut self, id: u64, seq: u64, staging: u64) -> Option<Job> {
        let lane = self.lanes.get_mut(&id)?;
        let request = lane.reads.remove(&seq)?;
        let class = lane.class;
        lane.running.insert(seq);
        if let Some(at) = lane.since.remove(&seq) {
            let waited = at.elapsed();
            lane.waits.started += 1;
            lane.waits.start_max = lane.waits.start_max.max(waited);
            lane.waits.start_sum += waited;
        }
        self.staged += staging;
        self.progress = std::time::Instant::now();
        let size = u64::from(request.destination_size.max(request.source_size)).max(1);
        self.now = self.clock[class];
        self.clock[class] += size * COST[class];
        self.lane_now[class] = lane.clock;
        lane.clock += size;
        Some(Job {
            lane: id,
            seq,
            request,
            staging,
        })
    }

    fn finish(&mut self, job: &Job, result: Result<(), HRESULT>) {
        self.staged -= job.staging;
        self.progress = std::time::Instant::now();
        if let Some(lane) = self.lanes.get_mut(&job.lane) {
            lane.running.remove(&job.seq);
            if let Err(hr) = result {
                lane.failures.insert(job.seq, hr);
            }
            lane.flush();
        }
    }

    /// Moves a queue's enqueued commands to the workers (the title's
    /// Submit). Returns the reads moved.
    fn submit(&mut self, id: u64) -> usize {
        self.submit_as(id, true)
    }

    /// As [`Lanes::submit`]; `explicit` false when a half-full queue submits
    /// itself, which leaves reads into physical pages for the title's
    /// Submit: their page lists point into the title's page table, which
    /// a console title fills for the batch in its own submit path, right
    /// before Submit, so until then they name no page or a
    /// page that now holds something else. A status entry behind a held
    /// read waits with it. Returns the reads moved.
    fn submit_as(&mut self, id: u64, explicit: bool) -> usize {
        let Some(class) = self.lanes.get(&id).map(|l| l.class) else {
            return 0;
        };
        // A class that had nothing waiting starts from now, not from the
        // credit it left behind.
        if !self
            .lanes
            .values()
            .any(|l| l.class == class && !l.reads.is_empty())
        {
            self.clock[class] = self.clock[class].max(self.now);
        }
        let Some(lane) = self.lanes.get_mut(&id) else {
            return 0;
        };
        if lane.reads.is_empty() {
            lane.clock = lane.clock.max(self.lane_now[class]);
        }
        let before = lane.reads.len();
        // mac: with `ordered` (macOS Metal port f28024f6), commands are
        // numbered in enqueue order as they leave `unsubmitted`, held ones
        // too; without it, held ones get theirs at the Submit, after reads
        // queued later.
        let ordered = self.ordered;
        let mut commands: Vec<(Option<u64>, Command)> = Vec::new();
        if explicit {
            if std::mem::take(&mut lane.overtaken) && !lane.held.is_empty() {
                let reads = lane.held.iter().filter(|(_, c)| matches!(c, Command::Read(_))).count();
                let [submits, overtaken, statuses] = &mut self.overtaken;
                *submits += 1;
                *overtaken += reads as u64;
                *statuses += (lane.held.len() - reads) as u64;
            }
            commands = std::mem::take(&mut lane.held);
        }
        let now = std::time::Instant::now();
        let mut enqueued = std::mem::take(&mut lane.unsubmitted_at).into_iter();
        for command in std::mem::take(&mut lane.unsubmitted) {
            let seq = ordered.then(|| {
                self.next_seq += 1;
                self.next_seq - 1
            });
            let at = enqueued.next().unwrap_or(now);
            lane.waits.submit_lag_max = lane.waits.submit_lag_max.max(now.duration_since(at));
            if let Some(seq) = seq {
                lane.since.insert(seq, at);
            }
            commands.push((seq, command));
        }
        for (seq, command) in commands {
            let hold = !explicit
                && match &command {
                    Command::Read(r) => r.options & PAGE_DESTINATION != 0,
                    Command::Status(_) if ordered => lane
                        .held
                        .iter()
                        .any(|(s, c)| *s < seq && matches!(c, Command::Read(_))),
                    Command::Status(_) => !lane.held.is_empty(),
                };
            if hold {
                lane.held.push((seq, command));
                continue;
            }
            let seq = seq.unwrap_or_else(|| {
                self.next_seq += 1;
                self.next_seq - 1
            });
            lane.since.entry(seq).or_insert(now);
            match command {
                Command::Read(request) => {
                    if lane.held.iter().any(|(_, c)| matches!(c, Command::Read(_))) {
                        lane.overtaken = true;
                    }
                    lane.reads.insert(seq, request);
                }
                Command::Status(status) => {
                    lane.statuses.insert(seq, status);
                }
            }
        }
        lane.flush();
        lane.reads.len() - before
    }
}

impl Lane {
    fn new(priority: i8, capacity: u16) -> Lane {
        Lane {
            class: priority.clamp(-1, 1).wrapping_add(1) as usize,
            capacity: usize::from(capacity),
            clock: 0,
            unsubmitted: Vec::new(),
            held: Vec::new(),
            overtaken: false,
            reads: BTreeMap::new(),
            statuses: BTreeMap::new(),
            running: BTreeSet::new(),
            failures: BTreeMap::new(),
            closed: false,
            auto_submit: true,
            unsubmitted_at: Vec::new(),
            since: BTreeMap::new(),
            waits: Waits::default(),
        }
    }

    /// Requests and status entries held, submitted or not.
    fn entries(&self) -> usize {
        self.unsubmitted.len()
            + self.held.len()
            + self.reads.len()
            + self.statuses.len()
            + self.running.len()
    }

    /// How long the oldest command has stood enqueued without its read
    /// started or its status entry written (zero: none stands).
    fn oldest(&self) -> std::time::Duration {
        let first = self.since.values().chain(&self.unsubmitted_at).min();
        first.map_or(std::time::Duration::ZERO, |at| at.elapsed())
    }

    /// Writes the status entries whose earlier reads have all finished.
    fn flush(&mut self) {
        while let Some((&seq, _)) = self.statuses.first_key_value() {
            // mac: held reads numbered before the entry (only with
            // `Lanes::ordered`; else held reads have no number yet, and the
            // entries behind them are held too).
            let held_read = self
                .held
                .iter()
                .find_map(|(s, c)| s.filter(|_| matches!(c, Command::Read(_))));
            let waiting = self.reads.keys().next().copied();
            if held_read
                .into_iter()
                .chain(waiting)
                .chain(self.running.first().copied())
                .any(|s| s < seq)
            {
                return;
            }
            let Some((_, status)) = self.statuses.pop_first() else {
                return;
            };
            if let Some(at) = self.since.remove(&seq) {
                let waited = at.elapsed();
                self.waits.statuses += 1;
                self.waits.status_max = self.waits.status_max.max(waited);
                self.waits.status_sum += waited;
            }
            let later = self.failures.split_off(&seq);
            let first = std::mem::replace(&mut self.failures, later)
                .into_values()
                .next();
            status
                .entry()
                .store(first.unwrap_or(S_OK), Ordering::Release);
        }
    }
}

/// Reads of a lane looked through for one that needs no staging.
const UNSTAGED_SCAN: usize = 256;

/// Staging bytes a request holds while it runs: what it buffers between
/// the file and the destination. Raw reads go straight to their
/// destination, memory sources need none (as on the console).
fn staging_bytes(request: &Request) -> u64 {
    let buffered = request.options & (ZLIB | BCPACK | PAGE_DESTINATION) != 0;
    if buffered && request.options & MEMORY_SOURCE == 0 {
        u64::from(request.source_size)
    } else {
        0
    }
}

/// Ends a queue: what was not started is dropped, and this waits for the
/// reads already running (they write title memory).
fn close_lane(id: u64) {
    let Some(scheduler) = scheduler() else {
        return;
    };
    let mut lanes = scheduler.lock();
    let Some(lane) = lanes.lanes.get_mut(&id) else {
        return;
    };
    lane.closed = true;
    lane.unsubmitted_at.clear();
    lane.since.clear();
    lane.unsubmitted.clear();
    lane.held.clear();
    lane.reads.clear();
    lane.statuses.clear(); // releases their arrays
    while lanes.lanes.get(&id).is_some_and(|l| !l.running.is_empty()) {
        lanes = scheduler.wait_finished(lanes);
    }
    lanes.lanes.remove(&id);
    scheduler.finished.notify_all();
}

/// A read request as the title builds it, 0x48 bytes.
#[repr(C)]
#[derive(Clone, Copy)]
struct Request {
    options: u64,
    /// An address, or with `PAGE_DESTINATION` an array of 64 KiB page
    /// numbers.
    destination: *mut c_void,
    /// With `PAGE_DESTINATION`, the low 16 bits are where in the first page
    /// the destination starts.
    page_offset: u64,
    destination_size: u32,
    /// Our file object, or with `MEMORY_SOURCE` an address.
    source: *const c_void,
    offset: u64,
    source_size: u32,
    /// Compressed size between two decompression stages; unused here.
    intermediate_size: u32,
    /// Matched by cancellation; a console title leaves it 0.
    tag: u64,
    name: *const c_char,
}

// Request options.
/// Inflate zlib (RFC 1950) data.
const ZLIB: u64 = 1;
/// Bits 1-4: decode BCPack data of this BC format number (0: none).
const BCPACK: u64 = 0xf << 1;
const PAGE_DESTINATION: u64 = 1 << 21;
const MEMORY_SOURCE: u64 = 1 << 22;
// Bits 5-20 select a further transform, bit 23 a source in physical pages;
// a console title's packages need neither, so requests with them fail.

const PAGE: usize = 64 * 1024;

enum Command {
    Read(Request),
    Status(Status),
}

/// A status entry to write, holding a reference on its array.
struct Status {
    array: Array,
    index: u32,
}

impl Drop for Status {
    fn drop(&mut self) {
        release(self.array);
    }
}

impl Status {
    fn entry(&self) -> &AtomicI32 {
        // SAFETY: we hold a reference; the index was checked when enqueued.
        &unsafe { &*self.array }.state.entries[self.index as usize]
    }
}

extern "system" fn enqueue_request(this: QueueRef, request: *const Request) {
    // SAFETY: the title passes its request (null tolerated).
    let Some(&request) = (unsafe { request.as_ref() }) else {
        return;
    };
    queue(this, Command::Read(request));
}

extern "system" fn enqueue_status(this: QueueRef, array: Array, index: u32) {
    // SAFETY: the title passes an array we created (null tolerated).
    let Some(entries) = (unsafe { array.as_ref() }).map(|a| &a.state.entries) else {
        return;
    };
    let Some(entry) = entries.get(index as usize) else {
        tracing::warn!(index, "dstorage: status entry out of range");
        return;
    };
    entry.store(E_PENDING, Ordering::Release);
    add_ref_instance(array);
    queue(this, Command::Status(Status { array, index }));
}

/// Adds a command to the queue; blocks while the queue is full, and
/// submits on its own once half of it is enqueued, as the console does.
fn queue(this: QueueRef, command: Command) {
    // SAFETY: a queue we created and the title still holds.
    let id = unsafe { &*this }.state.id;
    let Some(scheduler) = scheduler() else {
        return;
    };
    let mut lanes = scheduler.lock();
    let mut waited = false;
    loop {
        let Some(lane) = lanes.lanes.get(&id).filter(|l| !l.closed) else {
            return; // closed: dropped (a status releases its array)
        };
        // One slot stays free, as the console's count of empty slots says.
        if lane.entries() + 1 < lane.capacity.max(2) {
            break;
        }
        // Full with reads held for a Submit the title cannot make while it
        // waits here: they go now, page lists as they are.
        if !lane.held.is_empty() {
            static WARNED: AtomicBool = AtomicBool::new(false);
            if !WARNED.swap(true, Ordering::Relaxed) {
                tracing::warn!("dstorage: a full queue's reads into physical pages start before the title's Submit");
            }
            let reads = lanes.submit(id);
            scheduler.wake(&lanes, reads);
        } else if !lane.auto_submit && !lane.unsubmitted.is_empty() {
            // mac: full of requests that wait for a Submit the title cannot
            // make while it waits here (`MACBOX_DSTORAGE_OPTIONS`).
            static WARNED: AtomicBool = AtomicBool::new(false);
            if !WARNED.swap(true, Ordering::Relaxed) {
                tracing::warn!("dstorage: a full queue with auto-submit disabled submitted before the title's Submit");
            }
            let reads = lanes.submit(id);
            scheduler.wake(&lanes, reads);
        }
        let waiting = std::time::Instant::now();
        lanes = scheduler.wait_finished(lanes);
        // One wait per call, however many times it looked again.
        FULL_WAITS.0.fetch_add(u64::from(!std::mem::replace(&mut waited, true)), Ordering::Relaxed);
        FULL_WAITS.1.fetch_add(waiting.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    let Some(lane) = lanes.lanes.get_mut(&id) else {
        return;
    };
    lane.unsubmitted.push(command);
    lane.unsubmitted_at.push(std::time::Instant::now());
    if lane.auto_submit && lane.unsubmitted.len() >= (lane.capacity / 2).max(1) {
        let capacity = lane.capacity;
        let reads = lanes.submit_as(id, false);
        scheduler.wake(&lanes, reads);
        let held = lanes.lanes.get(&id).map_or(0, |l| l.held.len());
        let n = AUTO_SUBMITS.fetch_add(1, Ordering::Relaxed) + 1;
        if n.is_power_of_two() {
            tracing::info!(
                n,
                capacity,
                held,
                "dstorage: a queue half full submitted itself; reads into physical pages wait for the title's Submit"
            );
        }
    }
}

extern "system" fn submit(this: QueueRef) {
    // SAFETY: as above.
    let id = unsafe { &*this }.state.id;
    let Some(scheduler) = scheduler() else {
        return;
    };
    let mut lanes = scheduler.lock();
    let pending = lanes.lanes.get(&id).map_or(0, |l| l.unsubmitted.len() + l.held.len());
    tracing::debug!(commands = pending, "dstorage: submit");
    let before = lanes.overtaken[0];
    let reads = lanes.submit(id);
    scheduler.wake(&lanes, reads);
    let [submits, reads, statuses] = lanes.overtaken;
    if submits != before && submits.is_power_of_two() {
        let order = if lanes.ordered { "1" } else { "off" };
        let place = if lanes.ordered { "they keep their enqueue order" } else { "they go behind the later reads" };
        tracing::info!(
            "dstorage: {submits} Submits released held commands after later reads: reads reordered {reads}, \
             statuses matched {statuses} (MACBOX_DSTORAGE_ORDER={order}: {place})"
        );
    }
}

/// Ends the queue whatever its reference count: what was not started never
/// completes, and this returns once the reads already running have
/// finished. a console title calls this, not `Release`.
extern "system" fn close(this: QueueRef) {
    // SAFETY: as above.
    close_lane(unsafe { &*this }.state.id);
}

/// Reads, inflates and/or unpacks, and writes one request.
fn execute(request: &Request) -> Result<(), HRESULT> {
    let options = request.options;
    let fail = |hr: HRESULT, why: &str| {
        tracing::warn!(
            options = format_args!("{options:#x}"),
            offset = request.offset,
            source_size = request.source_size,
            destination_size = request.destination_size,
            intermediate_size = request.intermediate_size,
            tag = request.tag,
            name = text(request.name).unwrap_or_default(),
            hr = format_args!("{:#010x}", hr as u32),
            "dstorage: request failed: {why}"
        );
        hr
    };
    if options & !(ZLIB | BCPACK | PAGE_DESTINATION | MEMORY_SOURCE) != 0 {
        return Err(fail(E_NOTIMPL, "unsupported options"));
    }
    if request.source.is_null() || request.destination.is_null() {
        return Err(fail(E_INVALIDARG, "no source or destination"));
    }
    let bc = ((options & BCPACK) >> 1) as u8;
    let size = request.destination_size as usize;
    if options & (ZLIB | BCPACK) == 0 {
        if request.source_size > request.destination_size {
            return Err(fail(E_INVALIDARG, "source larger than destination"));
        }
        let size = request.source_size as usize;
        return into_destination(request, size, |out| read_into(request, out).map(|()| size))
            .map_err(|hr| fail(hr, "copying"));
    }
    let tables = if bc != 0 {
        Some(bcpack_tables()?)
    } else {
        None
    };
    let mut source_buf = None;
    let source: &[u8] = if options & MEMORY_SOURCE != 0 {
        // SAFETY: the title's source holds `source_size` bytes until completion.
        unsafe { std::slice::from_raw_parts(request.source.cast(), request.source_size as usize) }
    } else {
        let buf = source_buf.insert(Scratch::new(request.source_size as usize));
        read_into(request, buf).map_err(|hr| fail(hr, "reading the source"))?;
        buf
    };
    // The console's order: zlib first, then BCPack.
    let mut packed = None;
    let timed = |sums: &(AtomicU64, AtomicU64), started: std::time::Instant, bytes: usize| {
        sums.0.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
        sums.1.fetch_add(bytes as u64, Ordering::Relaxed);
    };
    let source: &[u8] = if bc != 0 && options & ZLIB != 0 {
        let packed = packed.insert(Scratch::new(request.intermediate_size as usize));
        let started = std::time::Instant::now();
        let n = inflate(source, packed).map_err(|hr| fail(hr, "zlib"))?;
        timed(&INFLATE, started, n);
        &packed[..n]
    } else {
        source
    };
    into_destination(request, size, |out| {
        let started = std::time::Instant::now();
        match tables {
            Some(tables) => {
                // mac: in a native helper (`MACBOX_BCPACK_HELPER=1`), else here.
                let done = if gdk_gpu::bcpack_native(bc, source, out) {
                    check_native(bc, source, out, tables);
                    Ok(out.len())
                } else {
                    bcpack::decode(bc, source, out, tables)
                        .map(|()| out.len())
                        .map_err(|e| fail(INVALID_DATA, &e.to_string()))
                };
                if done.is_ok() {
                    dump_bcpack(bc, source, out);
                }
                timed(&UNPACK, started, out.len());
                done
            }
            None => {
                let done = inflate(source, out).map_err(|hr| fail(hr, "zlib"));
                timed(&INFLATE, started, *done.as_ref().unwrap_or(&0));
                done
            }
        }
    })?;
    tracing::trace!(
        options = format_args!("{options:#x}"),
        offset = request.offset,
        size,
        "dstorage: request done"
    );
    Ok(())
}

/// mac (`MACBOX_BCPACK_HELPER_CHECK=1`, with `MACBOX_BCPACK_HELPER=1`; a
/// diagnostic, it decodes everything twice): decodes what a native helper
/// gave (`out`) here as well and says when the bytes differ, with a count of
/// the requests checked now and then.
fn check_native(bc: u8, source: &[u8], out: &[u8], tables: &Tables) {
    static ON: OnceLock<bool> = OnceLock::new();
    static CHECKED: AtomicU64 = AtomicU64::new(0);
    static DIFFERED: AtomicU64 = AtomicU64::new(0);
    if !*ON.get_or_init(|| std::env::var("MACBOX_BCPACK_HELPER_CHECK").is_ok_and(|v| v.trim() == "1")) {
        return;
    }
    let mut mine = Scratch::new(out.len());
    let same = bcpack::decode(bc, source, &mut mine, tables).is_ok() && mine[..] == *out;
    let checked = CHECKED.fetch_add(1, Ordering::Relaxed) + 1;
    let differed = DIFFERED.load(Ordering::Relaxed) + u64::from(!same);
    if !same {
        DIFFERED.fetch_add(1, Ordering::Relaxed);
        tracing::warn!(bc, packed = source.len(), size = out.len(), checked, differed, "MACBOX_BCPACK_HELPER_CHECK: the helper's blocks differ from this process's");
    } else if checked.is_power_of_two() {
        tracing::info!(checked, differed, "MACBOX_BCPACK_HELPER_CHECK: helper and process give the same blocks");
    }
}

/// `MACBOX_BCPACK_DUMP=<folder>`: keeps the first `MACBOX_BCPACK_DUMP_MB`
/// (default 256) MiB of unpacked BCPack requests there as `<n>.bc<bc>` (the
/// packed bytes) and `<n>.out` (the blocks), the reference chunks the
/// decoders' tests compare with (`MACBOX_BCPACK_CASES`). Title data: keep the
/// folder outside the repository.
fn dump_bcpack(bc: u8, source: &[u8], out: &[u8]) {
    static DUMP: OnceLock<Option<(std::path::PathBuf, u64)>> = OnceLock::new();
    static USED: AtomicU64 = AtomicU64::new(0);
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let Some((dir, limit)) = DUMP.get_or_init(|| {
        let dir = std::path::PathBuf::from(std::env::var_os("MACBOX_BCPACK_DUMP").filter(|v| !v.is_empty())?);
        let mb = std::env::var("MACBOX_BCPACK_DUMP_MB").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(256u64);
        let made = std::fs::create_dir_all(&dir);
        tracing::info!(dir = %dir.display(), mb, ok = made.is_ok(), "MACBOX_BCPACK_DUMP: keeping unpacked BCPack requests");
        made.ok().map(|()| (dir, mb << 20))
    }) else {
        return;
    };
    let size = (source.len() + out.len()) as u64;
    if USED.fetch_add(size, Ordering::Relaxed) + size > *limit {
        return;
    }
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let wrote = std::fs::write(dir.join(format!("{n:06}.out")), out)
        .and_then(|()| std::fs::write(dir.join(format!("{n:06}.bc{bc}")), source));
    if let Err(e) = wrote {
        tracing::debug!("MACBOX_BCPACK_DUMP: {e}");
    }
}

/// Inflates a zlib stream into `out`, returning the bytes written. A stream
/// that ends short of `out` passes: the title's chunks fill it exactly, and
/// nothing says that is required.
fn inflate(source: &[u8], out: &mut [u8]) -> Result<usize, HRESULT> {
    super::inflate::zlib(source, out).map_err(|status| {
        tracing::debug!(?status, "dstorage: zlib stream");
        INVALID_DATA
    })
}

/// The BCPack format's constant tables, parsed once for the process. If
/// they do not parse every BCPack request fails: one warning, then debug.
fn bcpack_tables() -> Result<&'static Tables, HRESULT> {
    static TABLES: OnceLock<Result<Tables, String>> = OnceLock::new();
    static WARNED: AtomicBool = AtomicBool::new(false);
    match TABLES.get_or_init(load_bcpack_tables) {
        Ok(tables) => Ok(tables),
        Err(why) if !WARNED.swap(true, Ordering::Relaxed) => {
            tracing::warn!("dstorage: BCPack requests fail: {why} (more at debug)");
            Err(E_NOTIMPL)
        }
        Err(_) => {
            tracing::debug!("dstorage: BCPack request failed: no tables");
            Err(E_NOTIMPL)
        }
    }
}

/// Load BCPack constant tables from `MACBOX_BCPACK_TABLES` if set, otherwise
/// use the built-in format constant tables bundled in `gdk-formats`.
#[cfg(not(test))]
fn load_bcpack_tables() -> Result<Tables, String> {
    if let Some(path) = std::env::var_os("MACBOX_BCPACK_TABLES").filter(|v| !v.is_empty()) {
        let bytes = std::fs::read(&path)
            .map_err(|e| format!("reading {}: {e}", std::path::Path::new(&path).display()))?;
        return Tables::parse(&bytes).map_err(|e| format!("parsing BCPack tables: {e}"));
    }
    Tables::builtin().map_err(|e| format!("parsing built-in BCPack tables: {e}"))
}

/// Tests decode streams made against tables of their own, from this folder.
#[cfg(test)]
static BCPACK_DIR: OnceLock<std::path::PathBuf> = OnceLock::new();

#[cfg(test)]
fn use_bcpack_tables(dir: std::path::PathBuf) {
    let _ = BCPACK_DIR.set(dir);
}

#[cfg(test)]
fn load_bcpack_tables() -> Result<Tables, String> {
    let dir = BCPACK_DIR
        .get()
        .ok_or("no folder set for the test tables")?;
    let bytes = std::fs::read(dir.join("tables.bin")).map_err(|e| e.to_string())?;
    Tables::parse(&bytes).map_err(|e| e.to_string())
}

/// A buffer for one request (a source read from a file, zlib's output on
/// its way to BCPack, a destination's bytes on their way to scattered
/// pages), drawn from a pool left by earlier requests so multi-megabyte
/// requests avoid fresh zeroed allocations. The pool keeps up to
/// [`SCRATCH_KEPT`] bytes.
struct Scratch {
    buffer: Vec<u8>,
    len: usize,
}

/// Bytes the pool of [`Scratch`] buffers keeps between requests: a few
/// requests' worth (the largest are a few MiB) for the workers in flight.
/// More stays resident for nothing while the title is not streaming.
const SCRATCH_KEPT: usize = 32 << 20;

static SCRATCH: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());

impl Scratch {
    /// `len` bytes, of whatever an earlier request left in them: the
    /// smallest kept buffer that is large enough, or a new one.
    fn new(len: usize) -> Scratch {
        let mut pool = SCRATCH.lock().unwrap_or_else(|e| e.into_inner());
        let fit = (0..pool.len())
            .filter(|&i| pool[i].len() >= len)
            .min_by_key(|&i| pool[i].len());
        let buffer = match fit {
            Some(i) => pool.swap_remove(i),
            None => {
                drop(pool);
                vec![0; len]
            }
        };
        Scratch { buffer, len }
    }
}

impl std::ops::Deref for Scratch {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.buffer[..self.len]
    }
}

impl std::ops::DerefMut for Scratch {
    fn deref_mut(&mut self) -> &mut [u8] {
        &mut self.buffer[..self.len]
    }
}

impl Drop for Scratch {
    /// Returns the buffer to the pool, dropping the smallest kept buffers
    /// while the pool holds more than [`SCRATCH_KEPT`] bytes.
    fn drop(&mut self) {
        let buffer = std::mem::take(&mut self.buffer);
        if buffer.len() > SCRATCH_KEPT {
            return;
        }
        let mut pool = SCRATCH.lock().unwrap_or_else(|e| e.into_inner());
        pool.push(buffer);
        let mut kept: usize = pool.iter().map(Vec::len).sum();
        while kept > SCRATCH_KEPT {
            let Some(smallest) = (0..pool.len()).min_by_key(|&i| pool[i].len()) else {
                break;
            };
            kept -= pool.swap_remove(smallest).len();
        }
    }
}

/// Nanoseconds workers spent reading files, for the debug summary.
static READING: AtomicU64 = AtomicU64::new(0);

/// Fills `out` (the source size) from the request's file or memory.
fn read_into(request: &Request, out: &mut [u8]) -> Result<(), HRESULT> {
    if request.options & MEMORY_SOURCE != 0 {
        // SAFETY: the title's source holds `out.len` bytes until completion.
        out.copy_from_slice(unsafe {
            std::slice::from_raw_parts(request.source.cast(), out.len())
        });
        return Ok(());
    }
    // SAFETY: a file object we created; the title keeps it open.
    let file = &unsafe { &*request.source.cast::<Instance<File>>() }
        .state
        .file;
    let started = std::time::Instant::now();
    let mut done = 0;
    let result = loop {
        if done == out.len() {
            break Ok(());
        }
        match file.seek_read(&mut out[done..], request.offset + done as u64) {
            Ok(0) => break Err(END_OF_FILE),
            Ok(n) => done += n,
            Err(error) => break Err(from_win32(&error)),
        }
    };
    READING.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    result
}

/// Runs `fill` on the destination's first `len` bytes; `fill` returns how
/// many it produced. GPU-visible destinations are host memory like the
/// rest (GPU address = CPU address), so an address is written in place;
/// physical pages are too when they are consecutive pages of one
/// allocation, and otherwise go through a buffer.
fn into_destination(
    request: &Request,
    len: usize,
    fill: impl FnOnce(&mut [u8]) -> Result<usize, HRESULT>,
) -> Result<(), HRESULT> {
    if request.options & PAGE_DESTINATION == 0 {
        // Raw reads land through the kernel, which does not fault into the
        // GPU side's guard on title buffers; open them first.
        let _writing = gdk_gpu::kernel_will_write(request.destination as usize, len);
        // SAFETY: the title's destination holds `destination_size` bytes, at
        // least `len`, and nothing else writes it until completion.
        let out = unsafe { std::slice::from_raw_parts_mut(request.destination.cast::<u8>(), len) };
        return fill(out).map(drop);
    }
    let offset = (request.page_offset & 0xffff) as usize;
    let count = (offset + len).div_ceil(PAGE);
    // The title's page list, copied: the title may still be filling it
    // (below), so each attempt is judged by the list it wrote through, not
    // by a later read of it.
    let list = || {
        // SAFETY: the title passes a page number per 64 KiB of destination,
        // which holds at least `len` bytes from `offset`.
        unsafe { std::slice::from_raw_parts(request.destination.cast::<usize>(), count) }.to_vec()
    };
    // Consecutive pages of one allocation (the usual case): written in
    // place through one view.
    if let Some(mut window) = super::xmem::page_window(&list(), offset, len) {
        return fill(window.bytes()).map(drop);
    }
    let mut data = Scratch::new(len);
    let n = fill(&mut data)?;
    let mut pages = list();
    if super::xmem::write_physical(&pages, offset, &data[..n]) {
        return Ok(());
    }
    // Page number 0 is no page (numbers start at 0x10_0000): a list naming
    // it is one the title has not filled yet. The title writes a request's
    // page list after enqueueing it, and a queue half full is submitted on
    // its own, so a read can start first. Read the list again for a few
    // milliseconds before failing: the title never looks at a request's
    // result, so a failed one is a model or texture left unwritten.
    let mut rereads = 0;
    while pages.contains(&0) && rereads < LATE_LIST_TRIES {
        rereads += 1;
        std::thread::sleep(std::time::Duration::from_millis(1));
        pages = list();
        if !pages.contains(&0) && super::xmem::write_physical(&pages, offset, &data[..n]) {
            let late = LATE_LISTS.fetch_add(1, Ordering::Relaxed) + 1;
            if late.is_power_of_two() {
                tracing::info!(
                    late,
                    rereads,
                    "dstorage: a page list filled after its request started: written late"
                );
            }
            return Ok(());
        }
    }
    // `still_empty`: the list still named page 0 after the last read;
    // else the pages it names could not be written.
    tracing::warn!(
        offset,
        len,
        pages = pages.len(),
        still_empty = pages.contains(&0),
        rereads,
        unknown = super::xmem::unknown_pages(&pages),
        list = format_args!("{:x?}", &pages[..pages.len().min(8)]),
        options = format_args!("{:#x}", request.options),
        file = source_name(request),
        file_offset = request.offset,
        "dstorage: a destination's physical pages could not be written; its request fails"
    );
    Err(E_INVALIDARG)
}

/// The file a request reads, as the title named it, or "memory".
fn source_name(request: &Request) -> &str {
    if request.options & MEMORY_SOURCE != 0 {
        return "memory";
    }
    // SAFETY: a file object we created; the title keeps it open.
    &unsafe { &*request.source.cast::<Instance<File>>() }.state.path
}

/// Queues that submitted themselves, half full (diagnostics).
static AUTO_SUBMITS: AtomicU32 = AtomicU32::new(0);

/// Milliseconds a page list naming page 0 is read again for.
const LATE_LIST_TRIES: u32 = 8;
/// Page lists filled after their request started (written late).
static LATE_LISTS: AtomicU32 = AtomicU32::new(0);

/// Slots by the 2020 order, which the argument shapes at a console
/// title\'s call sites match (0x18, 0x20, 0x30 and 0x40 are called).
static QUEUE_VTABLE: Methods<12> = Methods([
    missing::<0> as *const (),
    add_ref_instance::<Queue> as *const (),
    release::<Queue> as *const (),
    enqueue_request as *const (), // 0x18
    enqueue_status as *const (),  // 0x20
    missing::<5> as *const (),    // 0x28 (2020: fence signal)
    submit as *const (),          // 0x30
    missing::<7> as *const (),    // 0x38 (2020: cancel by tag)
    close as *const (),           // 0x40
    missing::<9> as *const (),    // 0x48 (2020: error event)
    missing::<10> as *const (),   // 0x50 (2020: error record)
    missing::<11> as *const (),   // 0x58 (2020: queue info)
]);

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "dstorage",
        dlls: &["xcrdapi.dll"],
        exports: vec![hle_export!(DStorageGetFactory)],
    }
}

#[cfg(test)]
mod tests {
    use std::os::windows::ffi::OsStrExt;
    use std::time::{Duration, Instant};

    use super::*;
    use crate::modules::xgameruntime::method;

    fn call<F: Copy>(object: *mut c_void, slot: usize) -> F {
        // SAFETY: every object here starts with the runtime header.
        method(unsafe { &*object.cast::<Object>() }, slot)
    }

    fn factory() -> *mut c_void {
        let mut factory = std::ptr::null_mut();
        assert_eq!(DStorageGetFactory(&FACTORY, &mut factory), S_OK);
        factory
    }

    fn open(path: &std::path::Path) -> *mut c_void {
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
        let open: extern "system" fn(*mut c_void, *const u16, *const Guid, Out) -> HRESULT =
            call(factory(), 0x20);
        let mut file = std::ptr::null_mut();
        assert_eq!(
            open(factory(), wide.as_ptr(), std::ptr::null(), &mut file),
            S_OK
        );
        file
    }

    fn status_array(capacity: u32) -> *mut c_void {
        let create: extern "system" fn(
            *mut c_void,
            u32,
            *const c_char,
            *const Guid,
            Out,
        ) -> HRESULT = call(factory(), 0x28);
        let mut array = std::ptr::null_mut();
        let name = c"test".as_ptr();
        assert_eq!(
            create(factory(), capacity, name, std::ptr::null(), &mut array),
            S_OK
        );
        array
    }

    fn new_queue(source_type: u64) -> *mut c_void {
        let create: extern "system" fn(*mut c_void, *const QueueDesc, *const Guid, Out) -> HRESULT =
            call(factory(), 0x50);
        let desc = QueueDesc {
            source_type,
            capacity: 0x80,
            priority: 0,
            name: c"test".as_ptr(),
            options: 1,
        };
        let mut queue = std::ptr::null_mut();
        assert_eq!(create(factory(), &desc, std::ptr::null(), &mut queue), S_OK);
        queue
    }

    fn request(
        options: u64,
        destination: *mut c_void,
        destination_size: usize,
        source: *const c_void,
        offset: u64,
        source_size: usize,
    ) -> Request {
        Request {
            options,
            destination,
            page_offset: 0,
            destination_size: destination_size as u32,
            source,
            offset,
            source_size: source_size as u32,
            intermediate_size: 0,
            tag: 0,
            name: std::ptr::null(),
        }
    }

    fn enqueue(queue: *mut c_void, request: &Request) {
        let f: extern "system" fn(*mut c_void, *const Request) = call(queue, 0x18);
        f(queue, request);
    }

    fn enqueue_status(queue: *mut c_void, array: *mut c_void, index: u32) {
        let f: extern "system" fn(*mut c_void, *mut c_void, u32) = call(queue, 0x20);
        f(queue, array, index);
    }

    fn void(object: *mut c_void, slot: usize) {
        let f: extern "system" fn(*mut c_void) = call(object, slot);
        f(object);
    }

    fn result(array: *mut c_void, index: u32) -> HRESULT {
        let f: extern "system" fn(*mut c_void, u32) -> HRESULT = call(array, 0x20);
        f(array, index)
    }

    /// Polls as the title does, then returns the entry's result.
    fn wait(array: *mut c_void, index: u32) -> HRESULT {
        let done: extern "system" fn(*mut c_void, u32) -> bool = call(array, 0x18);
        let start = Instant::now();
        while !done(array, index) {
            assert!(start.elapsed() < Duration::from_secs(10), "never completed");
            std::thread::sleep(Duration::from_millis(1));
        }
        result(array, index)
    }

    fn file_with(bytes: &[u8]) -> (tempfile::TempDir, *mut c_void) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("data.bin");
        std::fs::write(&path, bytes).unwrap();
        let file = open(&path);
        (dir, file)
    }

    fn pattern(n: usize) -> Vec<u8> {
        (0..n).map(|i| (i * 7 + i / 251) as u8).collect()
    }

    #[test]
    fn request_layout_is_the_titles() {
        assert_eq!(size_of::<Request>(), 0x48);
        assert_eq!(std::mem::offset_of!(Request, destination_size), 0x18);
        assert_eq!(std::mem::offset_of!(Request, source), 0x20);
        assert_eq!(std::mem::offset_of!(Request, source_size), 0x30);
        assert_eq!(std::mem::offset_of!(Request, name), 0x40);
        assert_eq!(std::mem::offset_of!(QueueDesc, options), 0x18);
    }

    #[test]
    fn raw_and_zlib_reads_from_a_file() {
        let plain = pattern(300_000);
        let packed = miniz_oxide::deflate::compress_to_vec_zlib(&plain, 6);
        let mut contents = plain.clone();
        contents.extend_from_slice(&packed);
        let (_dir, file) = file_with(&contents);
        let (queue, array) = (new_queue(0), status_array(1));

        let mut raw = vec![0u8; 1000];
        let mut inflated = vec![0u8; plain.len()];
        let at = |b: &mut Vec<u8>| b.as_mut_ptr().cast();
        enqueue(queue, &request(0, at(&mut raw), 1000, file, 5000, 1000));
        let offset = plain.len() as u64;
        let zlib = request(
            ZLIB,
            at(&mut inflated),
            plain.len(),
            file,
            offset,
            packed.len(),
        );
        enqueue(queue, &zlib);
        enqueue_status(queue, array, 0);
        assert_eq!(result(array, 0), E_PENDING, "pending until done");
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(raw, plain[5000..6000]);
        assert_eq!(inflated, plain);
        void(queue, 0x40);
    }

    #[test]
    fn memory_sources_inflate_too() {
        let plain = pattern(70_000);
        let packed = miniz_oxide::deflate::compress_to_vec_zlib(&plain, 6);
        let (queue, array) = (new_queue(1), status_array(1));
        let mut out = vec![0u8; plain.len()];
        let options = ZLIB | MEMORY_SOURCE;
        let r = request(
            options,
            out.as_mut_ptr().cast(),
            out.len(),
            packed.as_ptr().cast(),
            0,
            packed.len(),
        );
        enqueue(queue, &r);
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(out, plain);
    }

    #[test]
    fn statuses_complete_in_order_with_the_first_failure() {
        let contents = pattern(4096);
        let (_dir, file) = file_with(&contents);
        let (queue, array) = (new_queue(0), status_array(3));
        // Requests in flight together run in any order, so none of them
        // shares a destination (failed ones leave theirs undefined).
        let mut buffers = [[0u8; 16]; 5];
        let [failed, failed_too, out, other, bcpack] =
            buffers.each_mut().map(|b| b.as_mut_ptr().cast());

        // Segment 0: a read past the end, then a bad stream; the first wins.
        enqueue(queue, &request(0, failed, 16, file, 4090, 16));
        enqueue(queue, &request(ZLIB, failed_too, 16, file, 0, 16));
        enqueue_status(queue, array, 0);
        // Segment 1: two reads.
        enqueue(queue, &request(0, other, 16, file, 0, 16));
        enqueue(queue, &request(0, out, 16, file, 100, 16));
        enqueue_status(queue, array, 1);
        void(queue, 0x30);
        // Segment 2: a BCPack request (BC7) whose stream is empty fails.
        with_test_tables();
        enqueue(queue, &request(7 << 1, bcpack, 16, file, 0, 0));
        enqueue_status(queue, array, 2);
        void(queue, 0x30);

        assert_eq!(wait(array, 2), INVALID_DATA);
        assert_eq!(result(array, 0), END_OF_FILE);
        assert_eq!(result(array, 1), S_OK);
        assert_eq!(buffers[2], contents[100..116]);
        assert_eq!(buffers[3], contents[..16]);
    }

    #[test]
    fn only_an_honoured_option_stops_a_queue_submitting_itself() {
        assert!(auto_submits(false, AUTO_SUBMIT_DISABLED));
        assert!(auto_submits(true, 0));
        assert!(auto_submits(true, 2));
        assert!(!auto_submits(true, AUTO_SUBMIT_DISABLED));
    }

    #[test]
    fn half_a_queue_submits_itself() {
        let (_dir, file) = file_with(&pattern(64));
        let create: extern "system" fn(*mut c_void, *const QueueDesc, *const Guid, Out) -> HRESULT =
            call(factory(), 0x50);
        let desc = QueueDesc {
            source_type: 0,
            capacity: 4,
            priority: 1,
            name: c"small".as_ptr(),
            options: 1,
        };
        let mut queue = std::ptr::null_mut();
        assert_eq!(create(factory(), &desc, std::ptr::null(), &mut queue), S_OK);
        let array = status_array(1);
        let mut out = [0u8; 16];
        enqueue(queue, &request(0, out.as_mut_ptr().cast(), 16, file, 8, 16));
        enqueue_status(queue, array, 0); // the second of four: no submit needed
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(out, pattern(64)[8..24]);
    }

    /// Lanes without workers: what `start` picks, and when statuses land.
    fn lanes(staging: u64) -> Lanes {
        Lanes {
            lanes: HashMap::new(),
            next_id: 0,
            next_seq: 0,
            staged: 0,
            staging,
            idle: 0,
            finish_waiters: 0,
            clock: [0; 3],
            now: 0,
            lane_now: [0; 3],
            done: Default::default(),
            refused: 0,
            bcpack: Default::default(),
            pages: 0,
            since: None,
            progress: Instant::now(),
            stall_logged: None,
            ordered: false,
            overtaken: [0; 3],
        }
    }

    /// A scheduler of its own, with `workers` workers and no watchdog.
    fn private_scheduler(workers: usize) -> &'static Scheduler {
        let scheduler: &'static Scheduler = Box::leak(Box::new(Scheduler {
            lanes: Mutex::new(lanes(STAGING)),
            work: Condvar::new(),
            finished: Condvar::new(),
        }));
        for _ in 0..workers {
            std::thread::spawn(move || work(scheduler));
        }
        scheduler
    }

    #[test]
    fn workers_drain_reads_nobody_woke_them_for() {
        let scheduler = private_scheduler(2);
        // Both workers asleep, with nothing to do.
        let asleep = Instant::now();
        while scheduler.lock().idle < 2 {
            assert!(asleep.elapsed() < Duration::from_secs(5), "the workers never went idle");
            std::thread::sleep(Duration::from_millis(1));
        }
        let source = pattern(64);
        let mut out = vec![[0u8; 16]; 32];
        {
            let mut l = scheduler.lock();
            l.lanes.insert(0, Lane::new(0, 4096));
            for (i, out) in out.iter_mut().enumerate() {
                let r = request(MEMORY_SOURCE, out.as_mut_ptr().cast(), 16, source[i..].as_ptr().cast(), 0, 16);
                l.lanes.get_mut(&0).unwrap().unsubmitted.push(Command::Read(r));
                l.lanes.get_mut(&0).unwrap().unsubmitted_at.push(Instant::now());
            }
            // The Submit's wake is lost: no `Scheduler::wake`, no notify.
            assert_eq!(l.submit(0), 32);
        }
        let submitted = Instant::now();
        loop {
            let l = scheduler.lock();
            let lane = &l.lanes[&0];
            if lane.reads.is_empty() && lane.running.is_empty() {
                break;
            }
            drop(l);
            assert!(submitted.elapsed() < Duration::from_secs(2), "reads nobody woke a worker for never ran");
            std::thread::sleep(Duration::from_millis(1));
        }
        for (i, out) in out.iter().enumerate() {
            assert_eq!(out[..], source[i..i + 16]);
        }
        // And a thread waiting for a read to finish looks again by itself.
        let waited = Instant::now();
        drop(scheduler.wait_finished(scheduler.lock()));
        assert!(waited.elapsed() < Duration::from_secs(2));
        assert_eq!(scheduler.lock().finish_waiters, 0);
    }

    #[test]
    fn the_watchdog_reports_on_time_not_on_completion() {
        let mut l = lanes(STAGING);
        let start = Instant::now();
        l.progress = start;
        l.lanes.insert(0, Lane::new(0, 4096));
        // Nothing waits: never a stall, however long nothing happened.
        assert_eq!(l.stalled(start + Duration::from_secs(60)), None);
        // Unsubmitted commands are the title's to move: no stall either.
        read(&mut l, 0, MEMORY_SOURCE, 16);
        l.lanes.get_mut(&0).unwrap().unsubmitted_at.push(start);
        assert_eq!(l.stalled(start + Duration::from_secs(60)), None);
        // Submitted reads that no worker starts: quiet for under 2 s, then a
        // stall with what stands where.
        l.idle = 3;
        assert_eq!(l.submit(0), 1);
        read(&mut l, 0, MEMORY_SOURCE, 16);
        l.lanes.get_mut(&0).unwrap().unsubmitted_at.push(start);
        assert_eq!(l.stalled(start + Duration::from_millis(1900)), None);
        let s = l.stalled(start + Duration::from_millis(2500)).expect("a stall after 2 s");
        assert_eq!((s.waiting, s.running, s.unsubmitted, s.idle), (1, 0, 1, 3));
        assert_eq!(s.quiet, Duration::from_millis(2500));
        assert!(s.oldest >= Duration::from_millis(2400), "{:?}", s.oldest);
        // Said once, then again only every 5 s while it lasts.
        assert_eq!(l.stalled(start + Duration::from_secs(4)), None);
        assert!(l.stalled(start + Duration::from_millis(7600)).is_some());
        // A read starting is progress; a running read that never finishes
        // is a stall again 2 s later.
        let job = l.start().expect("the read starts");
        let began = l.progress;
        assert_eq!(l.stalled(began + Duration::from_secs(1)), None);
        let s = l.stalled(began + Duration::from_secs(3)).expect("a stuck running read");
        assert_eq!((s.waiting, s.running), (0, 1));
        // Finished: nothing waits or runs.
        l.finish(&job, Ok(()));
        assert_eq!(l.stalled(l.progress + Duration::from_secs(60)), None);
    }

    fn read(lanes: &mut Lanes, id: u64, options: u64, size: u32) {
        let mut r = request(options, std::ptr::null_mut(), 0, std::ptr::null(), 0, 0);
        (r.destination_size, r.source_size) = (size, size);
        let lane = lanes.lanes.get_mut(&id).unwrap();
        lane.unsubmitted.push(Command::Read(r));
    }

    #[test]
    fn priorities_share_by_bytes_about_tenfold() {
        let mut l = lanes(STAGING);
        l.lanes.insert(0, Lane::new(0, 4096));
        l.lanes.insert(1, Lane::new(1, 4096));
        l.lanes.insert(2, Lane::new(2, 4096)); // real-time: as high
        for _ in 0..400 {
            for id in 0..3 {
                read(&mut l, id, 0, 4096);
            }
        }
        for id in 0..3 {
            l.submit(id);
        }
        let mut started = [0u32; 3];
        for _ in 0..330 {
            let job = l.start().unwrap();
            started[job.lane as usize] += 1;
            l.finish(&job, Ok(()));
        }
        // Normal gets about a tenth of what high and real-time get together.
        assert_eq!(started[1] + started[2], 300, "{started:?}");
        assert_eq!(started[0], 30, "{started:?}");
        assert!(started[1].abs_diff(started[2]) <= 1, "{started:?}");
    }

    #[test]
    fn staging_bounds_compressed_bytes_in_flight() {
        let mut l = lanes(100);
        l.lanes.insert(0, Lane::new(0, 64));
        read(&mut l, 0, ZLIB, 60);
        read(&mut l, 0, ZLIB, 60);
        read(&mut l, 0, 0, 1000); // raw: straight to its destination
        l.submit(0);
        let first = l.start().unwrap();
        // Second compressed read waits for staging (60 + 60 > 100), so the
        // staging-free raw read goes ahead of it rather than stalling.
        let raw = l.start().unwrap();
        assert_eq!((first.staging, raw.staging), (60, 0));
        assert!(l.start().is_none(), "60 + 60 > 100");
        l.finish(&first, Ok(()));
        let second = l.start().unwrap();
        assert_eq!(second.staging, 60);
        // Alone, a request larger than the buffer still runs.
        read(&mut l, 0, ZLIB, 500);
        l.submit(0);
        assert!(l.start().is_none());
        l.finish(&second, Ok(()));
        assert!(l.start().is_some());
    }

    /// `MACBOX_DSTORAGE_STAGING_MB`: the limit is the larger of what the
    /// title asked for and the floor, and more compressed requests then run
    /// at once, still in queue order.
    #[test]
    fn a_staging_floor_lets_more_compressed_requests_run_at_once() {
        assert_eq!(staging_floor_rule(None), 0);
        assert_eq!(staging_floor_rule(Some("0")), 0);
        assert_eq!(staging_floor_rule(Some("many")), 0);
        assert_eq!(staging_floor_rule(Some("5000")), 0);
        assert_eq!(staging_floor_rule(Some(" 256 ")), 256 << 20);
        assert_eq!(staging_limit(STAGING, 0), STAGING, "off: the title's size");
        assert_eq!(staging_limit(STAGING, 256 << 20), 256 << 20);
        assert_eq!(staging_limit(512 << 20, 256 << 20), 512 << 20, "a larger request of the title's stands");

        let run = |limit: u64| {
            let mut l = lanes(limit);
            l.lanes.insert(0, Lane::new(0, 64));
            for _ in 0..4 {
                read(&mut l, 0, ZLIB, 60);
            }
            l.submit(0);
            let mut seqs = Vec::new();
            while let Some(job) = l.start() {
                seqs.push(job.seq);
            }
            seqs
        };
        // The title's size alone: one in flight (60 + 60 > 100).
        assert_eq!(run(staging_limit(100, 0)), [0]);
        // With the floor: all four, in queue order.
        assert_eq!(run(staging_limit(100, 240)), [0, 1, 2, 3]);
    }

    /// The summary's waits: a read's from enqueue to start, a status
    /// entry's from enqueue to written, and how long commands stood before
    /// the Submit.
    #[test]
    fn waits_are_counted_from_enqueue_to_start_and_to_the_written_status() {
        let mut l = lanes(STAGING);
        l.ordered = true;
        l.lanes.insert(0, Lane::new(0, 64));
        let enqueued = std::time::Instant::now() - std::time::Duration::from_millis(40);
        read(&mut l, 0, 0, 16);
        read(&mut l, 0, 0, 16);
        let lane = l.lanes.get_mut(&0).unwrap();
        lane.unsubmitted_at = vec![enqueued; 2];
        let array = status_array(1).cast::<Instance<StatusArray>>();
        add_ref_instance(array);
        lane.unsubmitted.push(Command::Status(Status { array, index: 0 }));
        lane.unsubmitted_at.push(enqueued);
        l.submit(0);
        let w = l.lanes[&0].waits;
        assert!(w.submit_lag_max >= std::time::Duration::from_millis(40));
        assert!(l.lanes[&0].oldest() >= std::time::Duration::from_millis(40));
        let (first, second) = (l.start().unwrap(), l.start().unwrap());
        let w = l.lanes[&0].waits;
        assert_eq!(w.started, 2);
        assert!(w.start_max >= std::time::Duration::from_millis(40));
        // The status is written with the last of the reads before it.
        l.finish(&second, Ok(()));
        assert_eq!(l.lanes[&0].waits.statuses, 0, "the first read still runs");
        l.finish(&first, Ok(()));
        let w = l.lanes[&0].waits;
        assert_eq!(w.statuses, 1);
        assert!(w.status_max >= std::time::Duration::from_millis(40));
        assert!(l.lanes[&0].since.is_empty());
        assert_eq!(l.lanes[&0].oldest(), std::time::Duration::ZERO);
        release(array);
        assert_eq!(rate(0, 0), 0.0);
        assert_eq!(rate(250_000_000, 1_000_000_000), 250.0);
    }

    #[test]
    fn reads_without_staging_go_ahead_of_one_waiting_for_it() {
        let mut l = lanes(100);
        l.lanes.insert(0, Lane::new(0, 64));
        l.lanes.insert(1, Lane::new(0, 64));
        let array = status_array(1).cast::<Instance<StatusArray>>();
        add_ref_instance(array);
        // SAFETY: an array we created.
        unsafe { (*array).state.entries[0].store(E_PENDING, Ordering::Release) };
        read(&mut l, 0, ZLIB, 60);
        read(&mut l, 0, ZLIB, 60); // blocks on staging
        read(&mut l, 0, MEMORY_SOURCE | ZLIB, 60); // memory source: 0 staging
        l.lanes
            .get_mut(&0)
            .unwrap()
            .unsubmitted
            .push(Command::Status(Status { array, index: 0 }));
        read(&mut l, 1, 0, 16); // raw read on another lane: 0 staging
        l.submit(0);
        l.submit(1);
        let first = l.start().unwrap();
        assert_eq!((first.lane, first.staging), (0, 60));
        // Lane 1 has lower lane clock (0 < 60), so its raw read goes next,
        // then lane 0's memory-source read, while lane 0's second compressed
        // read still waits for staging.
        let lane1_raw = l.start().unwrap();
        let lane0_mem = l.start().unwrap();
        assert_eq!((lane1_raw.lane, lane1_raw.staging), (1, 0));
        assert_eq!((lane0_mem.lane, lane0_mem.staging), (0, 0));
        assert!(l.start().is_none());
        // Finishing the bypassed read must not release the status entry ahead
        // of the waiting compressed read.
        l.finish(&lane0_mem, Ok(()));
        assert_eq!(result(array.cast(), 0), E_PENDING);
        l.finish(&first, Ok(()));
        let second = l.start().unwrap();
        assert_eq!((second.lane, second.staging), (0, 60));
        l.finish(&second, Ok(()));
        assert_eq!(result(array.cast(), 0), S_OK);
    }

    #[test]
    fn request_buffers_are_reused() {
        // Use a size well above any test read so parallel tests do not share it.
        const LEN: usize = 3 << 20;
        let ptr = {
            let mut s = Scratch::new(LEN);
            s[0] = 0x5a;
            s.as_ptr() as usize
        };
        let reused = Scratch::new(LEN - 1024);
        assert_eq!(reused.len(), LEN - 1024);
        assert_eq!(reused.as_ptr() as usize, ptr);
    }

    #[test]
    fn a_status_waits_for_every_earlier_read() {
        let mut l = lanes(STAGING);
        l.lanes.insert(0, Lane::new(0, 64));
        let array = status_array(2).cast::<Instance<StatusArray>>();
        let status = |index| {
            add_ref_instance(array);
            Command::Status(Status { array, index })
        };
        read(&mut l, 0, 0, 16);
        read(&mut l, 0, 0, 16);
        l.lanes.get_mut(&0).unwrap().unsubmitted.push(status(0));
        read(&mut l, 0, 0, 16);
        l.lanes.get_mut(&0).unwrap().unsubmitted.push(status(1));
        // SAFETY: an array we created.
        for entry in unsafe { &(*array).state.entries }.iter() {
            entry.store(E_PENDING, Ordering::Release);
        }
        l.submit(0);
        let jobs: Vec<Job> = (0..3).map(|_| l.start().unwrap()).collect();
        // The last read and the first finish; the second then fails.
        l.finish(&jobs[2], Ok(()));
        l.finish(&jobs[0], Ok(()));
        let results = || (result(array.cast(), 0), result(array.cast(), 1));
        assert_eq!(results(), (E_PENDING, E_PENDING));
        l.finish(&jobs[1], Err(INVALID_DATA));
        assert_eq!(results(), (INVALID_DATA, S_OK));
    }

    #[test]
    fn zlib_then_bcpack() {
        with_test_tables();
        let packed = miniz_oxide::deflate::compress_to_vec_zlib(&BC4_STREAM, 6);
        let (_dir, file) = file_with(&packed);
        let (queue, array) = (new_queue(0), status_array(1));
        let mut out = [0u8; 16];
        let options = ZLIB | 4 << 1;
        let mut r = request(options, out.as_mut_ptr().cast(), 16, file, 0, packed.len());
        r.intermediate_size = BC4_STREAM.len() as u32;
        enqueue(queue, &r);
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(out, bc4_blocks());
    }

    /// BCPack tables we made (uniform models; BC4 index pairs: low 3 bits,
    /// next 3 bits), in a folder kept for the test process.
    fn with_test_tables() {
        static DIR: OnceLock<()> = OnceLock::new();
        DIR.get_or_init(|| {
            let mut t = Vec::new();
            for m in 0..128 {
                let g = m / 16;
                for b in 0..9 {
                    let f: u16 = if b < g + 2 { 1 << (15 - g) } else { 0 };
                    t.extend_from_slice(&f.to_le_bytes());
                }
            }
            t.extend([0; 256 + 64 + 256]);
            t.extend((0..64u8).map(|v| (v & 7) | (v >> 3) << 4));
            t.resize(bcpack::TABLES_SIZE, 0);
            let dir = tempfile::tempdir().unwrap().keep();
            std::fs::write(dir.join("tables.bin"), t).unwrap();
            use_bcpack_tables(dir);
        });
    }

    /// Two BC4 blocks from the format's test encoder: endpoints 10, -3 with
    /// indices p -> p & 7, then the same block plus 1 everywhere.
    const BC4_STREAM: [u8; 88] = [
        0, 0, 0, 0, 0, 0, 0, 0, 5, 5, 5, 5, 4, 4, 4, 4, 1, 1, 1, 1, 0x10, 0x10, 0x10, 0x10, 2, 1,
        0, 0, 0, 0, 0, 0, 0, 0, 0x14, 5, 0x20, 0x68, 0xb0, 0xf8, 3, 3, 2, 2, 0x24, 0x24, 0x24,
        0x24, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4, 0x10, 0x10, 0x10, 0x10, 0, 0, 0, 0,
        0x20, 0x68, 0xb0, 0xf8, 0x24, 0x24, 0x24, 0x24, 0, 0, 0, 0, 0, 0, 0, 0,
    ];

    /// What `BC4_STREAM` unpacks to.
    fn bc4_blocks() -> [u8; 16] {
        let code = [0u64, 2, 3, 4, 5, 6, 7, 1];
        let block = |e0: u64, e1: u64, add: usize| {
            let bits = (0..16).fold(0, |a, p| a | code[(p + add) & 7] << (16 + 3 * p));
            (e0 | e1 << 8 | bits).to_le_bytes()
        };
        let mut out = [0; 16];
        out[..8].copy_from_slice(&block(138, 125, 0));
        out[8..].copy_from_slice(&block(139, 126, 1));
        out
    }

    #[test]
    fn bcpack_requests_unpack_into_the_destination() {
        with_test_tables();
        let mut contents = pattern(100);
        contents.extend_from_slice(&BC4_STREAM);
        let (_dir, file) = file_with(&contents);
        let (queue, array) = (new_queue(0), status_array(1));
        let mut out = [0u8; 16];
        enqueue(
            queue,
            &request(4 << 1, out.as_mut_ptr().cast(), 16, file, 100, 88),
        );
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(out, bc4_blocks());
    }

    #[test]
    fn a_closed_queue_completes_nothing() {
        let (_dir, file) = file_with(&pattern(64));
        let (queue, array) = (new_queue(0), status_array(1));
        let mut out = [0u8; 16];
        enqueue(queue, &request(0, out.as_mut_ptr().cast(), 16, file, 0, 16));
        enqueue_status(queue, array, 0);
        void(queue, 0x40);
        void(queue, 0x30);
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(result(array, 0), E_PENDING);
        assert_eq!(out, [0; 16]);
    }

    #[test]
    fn physical_page_destinations() {
        use crate::modules::xmem;
        let mut pages = [0usize; 2];
        let mut n = 2;
        assert_eq!(
            xmem::XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()),
            1
        );
        // Where the title would see them: a reservation of 64 KiB pages.
        let mapped = xmem::XMemVirtualAlloc(
            std::ptr::null_mut(),
            2 * PAGE,
            0x2000 | 0x2040_0000, // reserve, 64 KiB pages
            0,
            0x04,
        );
        assert!(!mapped.is_null());
        assert_eq!(
            xmem::XMemMapPhysicalPages(mapped, 2, pages.as_ptr()),
            mapped
        );

        let plain = pattern(100);
        let (queue, array) = (new_queue(1), status_array(1));
        let mut r = request(
            PAGE_DESTINATION | MEMORY_SOURCE,
            pages.as_mut_ptr().cast(),
            plain.len(),
            plain.as_ptr().cast(),
            0,
            plain.len(),
        );
        r.page_offset = (PAGE - 40) as u64; // across the page boundary
        enqueue(queue, &r);
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        // SAFETY: both pages are mapped read-write.
        let seen = unsafe { std::slice::from_raw_parts(mapped.cast::<u8>().add(PAGE - 40), 100) };
        assert_eq!(seen, plain);
    }
    #[test]
    fn a_page_list_filled_after_its_request_starts() {
        use crate::modules::xmem;
        let (mut given, mut page) = (1usize, [0usize; 1]);
        assert_eq!(
            xmem::XMemAllocatePhysicalPages(0, &mut given, page.as_mut_ptr()),
            1
        );
        let mapped = xmem::XMemVirtualAlloc(
            std::ptr::null_mut(),
            PAGE,
            0x2000 | 0x2040_0000, // reserve, 64 KiB pages
            0,
            0x04,
        );
        assert!(!mapped.is_null());
        assert_eq!(xmem::XMemMapPhysicalPages(mapped, 1, page.as_ptr()), mapped);

        // The title's list, still empty when the request is submitted.
        let list = Box::leak(Box::new([0usize; 1]));
        let at = std::ptr::from_mut(list) as usize;
        let plain = pattern(4096);
        let (queue, array) = (new_queue(1), status_array(1));
        let r = request(
            PAGE_DESTINATION | MEMORY_SOURCE,
            list.as_mut_ptr().cast(),
            plain.len(),
            plain.as_ptr().cast(),
            0,
            plain.len(),
        );
        let number = page[0];
        let filler = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(2));
            // SAFETY: the leaked list, alive for the whole test.
            unsafe { std::ptr::write_volatile(at as *mut usize, number) };
        });
        enqueue(queue, &r);
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        filler.join().unwrap();
        // SAFETY: the page is mapped read-write.
        let seen = unsafe { std::slice::from_raw_parts(mapped.cast::<u8>(), plain.len()) };
        assert_eq!(seen, plain);
    }

    #[test]
    fn a_page_list_never_filled_fails_its_request() {
        let list = [0usize; 1];
        let plain = pattern(4096);
        let (queue, array) = (new_queue(1), status_array(1));
        let r = request(
            PAGE_DESTINATION | MEMORY_SOURCE,
            list.as_ptr().cast_mut().cast(),
            plain.len(),
            plain.as_ptr().cast(),
            0,
            plain.len(),
        );
        enqueue(queue, &r);
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), E_INVALIDARG);
    }
    #[test]
    fn a_queue_that_submits_itself_holds_reads_into_pages() {
        let mut l = lanes(STAGING);
        l.lanes.insert(0, Lane::new(0, 64));
        let array = status_array(1).cast::<Instance<StatusArray>>();
        read(&mut l, 0, PAGE_DESTINATION, 16);
        read(&mut l, 0, 0, 16);
        add_ref_instance(array);
        l.lanes.get_mut(&0).unwrap().unsubmitted.push(Command::Status(Status { array, index: 0 }));
        l.submit_as(0, false);
        // Only the plain read starts; the status waits behind the held one.
        let plain = l.start().unwrap();
        assert_eq!(plain.request.options, 0);
        assert!(l.start().is_none());
        l.finish(&plain, Ok(()));
        assert_eq!(l.lanes[&0].held.len(), 2);
        l.submit(0);
        let paged = l.start().unwrap();
        assert_eq!(paged.request.options, PAGE_DESTINATION);
        assert!(l.lanes[&0].held.is_empty());
        assert!(!l.lanes[&0].statuses.is_empty());
        l.finish(&paged, Ok(()));
        assert!(l.lanes[&0].statuses.is_empty());
    }

    /// The sequence of macOS Metal port f28024f6's test (their issue
    ///): two auto-submits hold a page read and two status entries
    /// while plain reads queued later run, one of them failing.
    /// Reads by (sequence number, size) in start order, the two status
    /// results, and [`Lanes::overtaken`].
    type Outcome = (Vec<(u64, u32)>, (HRESULT, HRESULT), [u64; 3]);

    fn held_auto_submits(ordered: bool) -> Outcome {
        let mut l = lanes(STAGING);
        l.ordered = ordered;
        l.lanes.insert(0, Lane::new(0, 64));
        let array = status_array(2).cast::<Instance<StatusArray>>();
        let status = |index| {
            add_ref_instance(array);
            // SAFETY: an array we created.
            unsafe { (*array).state.entries[index as usize].store(E_PENDING, Ordering::Release) };
            Command::Status(Status { array, index })
        };
        let results = || (result(array.cast(), 0), result(array.cast(), 1));
        let mut started = Vec::new();
        // Batch 1 submits itself: a page read and status 0 are held, plain
        // read A runs.
        read(&mut l, 0, PAGE_DESTINATION, 16);
        read(&mut l, 0, 0, 16);
        l.lanes.get_mut(&0).unwrap().unsubmitted.push(status(0));
        l.submit_as(0, false);
        let a = l.start().unwrap();
        started.push((a.seq, a.request.destination_size));
        l.finish(&a, Ok(()));
        assert_eq!(result(array.cast(), 0), E_PENDING);
        // Batch 2 submits itself before the title's Submit: plain read B
        // runs and fails, status 1 is held, plain read C waits.
        read(&mut l, 0, 0, 32);
        l.lanes.get_mut(&0).unwrap().unsubmitted.push(status(1));
        read(&mut l, 0, 0, 64);
        l.submit_as(0, false);
        let b = l.start().unwrap();
        started.push((b.seq, b.request.destination_size));
        l.finish(&b, Err(INVALID_DATA));
        assert_eq!(results(), (E_PENDING, E_PENDING));
        // The title's Submit; then every read runs.
        l.submit(0);
        while let Some(job) = l.start() {
            started.push((job.seq, job.request.destination_size));
            l.finish(&job, Ok(()));
        }
        (started, results(), l.overtaken)
    }

    /// mac: with `MACBOX_DSTORAGE_ORDER=1` (macOS Metal port
    /// f28024f6), the held page read starts ahead of plain read C, queued
    /// after it, and each status entry reports its own segment: status 0
    /// `S_OK`, status 1 plain read B's failure.
    #[test]
    fn held_auto_submits_keep_sequence_order_status_boundaries_and_errors() {
        let (started, results, overtaken) = held_auto_submits(true);
        // Sequence numbers in enqueue order: page 0, A 1, status 0 2, B 3,
        // status 1 4, C 5.
        assert_eq!(started, [(1, 16), (3, 32), (0, 16), (5, 64)]);
        assert_eq!(results, (S_OK, INVALID_DATA), "status 0 must not take segment 1's failure");
        // One Submit released one read and two status entries held behind
        // later reads.
        assert_eq!(overtaken, [1, 1, 2]);
    }

    /// mac: without the switch (as before), the held page read and status
    /// entries are numbered at the Submit: the page read starts after
    /// plain read C, and status 0 reports read B's failure while status 1,
    /// whose segment it is, reports `S_OK`. The counters see the same.
    #[test]
    fn held_auto_submits_go_behind_later_reads_without_the_switch() {
        let (started, results, overtaken) = held_auto_submits(false);
        assert_eq!(started, [(0, 16), (1, 32), (2, 64), (3, 16)]);
        assert_eq!(results, (INVALID_DATA, S_OK));
        assert_eq!(overtaken, [1, 1, 2]);
    }

    #[test]
    fn a_page_list_the_title_changes_before_its_submit() {
        use crate::modules::xmem;
        let (mut given, mut pages) = (2usize, [0usize; 2]);
        assert_eq!(
            xmem::XMemAllocatePhysicalPages(0, &mut given, pages.as_mut_ptr()),
            1
        );
        let mapped = xmem::XMemVirtualAlloc(
            std::ptr::null_mut(),
            2 * PAGE,
            0x2000 | 0x2040_0000, // reserve, 64 KiB pages
            0,
            0x04,
        );
        assert!(!mapped.is_null());
        assert_eq!(xmem::XMemMapPhysicalPages(mapped, 2, pages.as_ptr()), mapped);
        // The title's page table: still the page's previous owner when the
        // request is enqueued, the right page by its Submit.
        let mut list = [pages[0]];
        let plain = pattern(4096);
        let create: extern "system" fn(*mut c_void, *const QueueDesc, *const Guid, Out) -> HRESULT =
            call(factory(), 0x50);
        let desc = QueueDesc {
            source_type: 0,
            capacity: 4,
            priority: 1,
            name: c"pages".as_ptr(),
            options: 1,
        };
        let mut queue = std::ptr::null_mut();
        assert_eq!(create(factory(), &desc, std::ptr::null(), &mut queue), S_OK);
        let array = status_array(1);
        let r = request(
            PAGE_DESTINATION | MEMORY_SOURCE,
            list.as_mut_ptr().cast(),
            plain.len(),
            plain.as_ptr().cast(),
            0,
            plain.len(),
        );
        enqueue(queue, &r);
        let mut out = [0u8; 16];
        enqueue(queue, &request(MEMORY_SOURCE, out.as_mut_ptr().cast(), 16, plain.as_ptr().cast(), 0, 16));
        // Half of four: the queue submitted itself. Time for a read started
        // then to land in the old page.
        std::thread::sleep(std::time::Duration::from_millis(50));
        // SAFETY: the list outlives the request, which reads it when it runs.
        unsafe { std::ptr::write_volatile(list.as_mut_ptr(), pages[1]) };
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(out, plain[..16]);
        // SAFETY: both pages are mapped read-write.
        let (first, second) = unsafe {
            (
                std::slice::from_raw_parts(mapped.cast::<u8>(), plain.len()),
                std::slice::from_raw_parts(mapped.cast::<u8>().add(PAGE), plain.len()),
            )
        };
        assert_eq!(second, plain);
        assert!(first.iter().all(|&b| b == 0), "the old page was written");
    }

    #[test]
    fn zlib_into_pages_in_place_and_across_allocations() {
        use crate::modules::xmem;
        let allocate = |n: usize| {
            let (mut pages, mut given) = (vec![0usize; n], n);
            assert_eq!(
                xmem::XMemAllocatePhysicalPages(0, &mut given, pages.as_mut_ptr()),
                1
            );
            pages
        };
        let (a, b) = (allocate(3), allocate(1));
        let plain = pattern(2 * PAGE + 100);
        let packed = miniz_oxide::deflate::compress_to_vec_zlib(&plain, 6);
        // One allocation's pages in order (one window), then pages of two
        // (through a buffer), both from 50 bytes into the first.
        let mut destinations = [a.clone(), vec![a[0], a[1], b[0]]];
        let (queue, array) = (new_queue(1), status_array(1));
        for pages in &mut destinations {
            let mut r = request(
                ZLIB | PAGE_DESTINATION | MEMORY_SOURCE,
                pages.as_mut_ptr().cast(),
                plain.len(),
                packed.as_ptr().cast(),
                0,
                packed.len(),
            );
            r.page_offset = 50;
            enqueue(queue, &r);
        }
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        for pages in &destinations {
            let mapped = xmem::XMemVirtualAlloc(
                std::ptr::null_mut(),
                3 * PAGE,
                0x2000 | 0x2040_0000, // reserve, 64 KiB pages
                0,
                0x04,
            );
            assert!(!mapped.is_null());
            assert_eq!(
                xmem::XMemMapPhysicalPages(mapped, 3, pages.as_ptr()),
                mapped
            );
            // SAFETY: all three pages are mapped read-write.
            let seen = unsafe { std::slice::from_raw_parts(mapped.cast::<u8>(), 3 * PAGE) };
            assert!(seen[..50].iter().all(|&b| b == 0));
            assert_eq!(seen[50..50 + plain.len()], plain);
            assert_eq!(
                xmem::XMemMapPhysicalPages(mapped, 3, std::ptr::null()),
                mapped
            );
        }
        assert_eq!(xmem::XMemFreePhysicalPages(3, a.as_ptr()), 1);
        assert_eq!(xmem::XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }
}
