//! mac: the `metal pipeline archive` line. While pipelines are being made,
//! about every 30 s, and once more when making goes quiet (after a load):
//! the binary archive's hits and misses and its shards, how long pipeline
//! builds took (`build_us` from the bridge), how long draws waited for
//! pipelines, and what is being made now (queued pipelines, workers, live
//! Metal compiles running and waiting for the compiler cap). A few atomics
//! per build; the line itself is one bridge call.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use super::Metal;

/// A build slower than this misses a 60 Hz frame.
const SLOW_US: u64 = 16_000;
const EVERY_MS: u64 = 30_000;
/// No build for this long: making has gone quiet.
const QUIET_MS: u64 = 5_000;

static BUILDS: AtomicU64 = AtomicU64::new(0);
static CONVERT_US: AtomicU64 = AtomicU64::new(0);
static BUILD_US: AtomicU64 = AtomicU64::new(0);
static BUILD_MAX_US: AtomicU64 = AtomicU64::new(0);
static SLOW: AtomicU64 = AtomicU64::new(0);
static LAST_BUILD_MS: AtomicU64 = AtomicU64::new(0);
/// When the last line went out (0: no build yet), and the builds it counted.
static LAST_LINE_MS: AtomicU64 = AtomicU64::new(0);
static BUILDS_AT_LINE: AtomicU64 = AtomicU64::new(0);

/// Milliseconds since the first call, from 1.
fn now_ms() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64 + 1
}

/// A pipeline was built (from the archive or compiled) in `build_us`, after
/// its programs were converted to Metal IR in `convert_us`.
pub(super) fn note(m: &Metal, convert_us: u64, build_us: u64) {
    BUILDS.fetch_add(1, Ordering::Relaxed);
    CONVERT_US.fetch_add(convert_us, Ordering::Relaxed);
    BUILD_US.fetch_add(build_us, Ordering::Relaxed);
    BUILD_MAX_US.fetch_max(build_us, Ordering::Relaxed);
    if build_us > SLOW_US {
        SLOW.fetch_add(1, Ordering::Relaxed);
    }
    let now = now_ms();
    LAST_BUILD_MS.store(now, Ordering::Relaxed);
    let last = LAST_LINE_MS.load(Ordering::Relaxed);
    if last == 0 {
        // The first build starts the 30 s clock.
        let _ = LAST_LINE_MS.compare_exchange(0, now, Ordering::Relaxed, Ordering::Relaxed);
    } else if now - last >= EVERY_MS
        && LAST_LINE_MS.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_ok()
    {
        log(m, "making");
    }
}

/// From the frame summary: once builds have stopped for a while, a line for
/// those since the last one.
pub(super) fn tick(m: &Metal) {
    if BUILDS.load(Ordering::Relaxed) == BUILDS_AT_LINE.load(Ordering::Relaxed) {
        return;
    }
    let now = now_ms();
    if now.saturating_sub(LAST_BUILD_MS.load(Ordering::Relaxed)) < QUIET_MS {
        // Still making: the 30 s line covers it; a stall shows as queued
        // pipelines with no new builds, so report that too.
        let last = LAST_LINE_MS.load(Ordering::Relaxed);
        if now.saturating_sub(last) >= EVERY_MS
            && LAST_LINE_MS.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_ok()
        {
            log(m, "making");
        }
        return;
    }
    let last = LAST_LINE_MS.load(Ordering::Relaxed);
    if LAST_LINE_MS.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
        log(m, "quiet");
    }
}

fn log(m: &Metal, phase: &'static str) {
    let builds = BUILDS.load(Ordering::Relaxed);
    BUILDS_AT_LINE.store(builds, Ordering::Relaxed);
    let a = m.archive_stats(false);
    let (waits, wait_us, wait_max_us) = crate::pipeline::draw_wait_stats();
    let (make_us, queued_draw, queued_early) = crate::pipeline::make_stats();
    let (workers, demand_workers) = crate::pipeline::pipeline_workers();
    let (translate_ms, convert_ms, build_ms) = (
        crate::pipeline::translate_us() / 1000,
        CONVERT_US.load(Ordering::Relaxed) / 1000,
        BUILD_US.load(Ordering::Relaxed) / 1000,
    );
    tracing::info!(
        phase,
        hits = a.hits,
        misses = a.misses,
        shards_loaded = a.shards_loaded,
        shards_written = a.shards_written,
        shards_failed = a.save_failures + a.rename_failures,
        add_failures = a.add_failures,
        offenders = a.offenders,
        rebuilds = a.rebuilds,
        skip_listed = a.skipped,
        builds,
        build_ms_total = build_ms,
        build_ms_max = BUILD_MAX_US.load(Ordering::Relaxed) / 1000,
        builds_over_16ms = SLOW.load(Ordering::Relaxed),
        draw_waits = waits,
        draw_wait_ms_total = wait_us / 1000,
        draw_wait_ms_max = wait_max_us / 1000,
        // Where worker time went: making pipelines in all, of which shader
        // translation, conversion to Metal IR and the Metal build; the rest
        // is waiting (on a shader another worker translates, locks) and
        // glue.
        worker_ms_total = make_us / 1000,
        translate_ms_total = translate_ms,
        convert_ms_total = convert_ms,
        other_ms_total = (make_us / 1000).saturating_sub(translate_ms + convert_ms + build_ms),
        queued = crate::pipeline::making(),
        queued_draw,
        queued_early,
        workers,
        demand_workers,
        compiles_running = a.compiles_running,
        compiles_waiting = a.compiles_waiting,
        compiler_jobs = a.compiler_jobs,
        "metal pipeline archive"
    );
}
