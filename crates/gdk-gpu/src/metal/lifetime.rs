//! mac: a bounded log of the Metal backend's frees, unmaps and releases
//! with the command-buffer serials around each (`MACBOX_GPU=metal`), dumped
//! at the first GPU errors so that a page fault
//! (`kIOGPUCommandBufferCallbackErrorPageFault`) can be put down to what
//! went while the faulting command buffer was still in flight.
//!
//! Each entry keeps the newest serial committed and the newest serial the
//! GPU had finished when it happened, and the serial it waited for (0: it
//! did not wait). An entry whose memory went with serials still in flight
//! and no wait for them is marked: if the faulting serial is among those
//! in flight, that entry is the first suspect. Like the crash reports' page
//! table (`gdk_hle`'s `xmem::page_times`), it keeps only the newest events,
//! in fixed memory.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

pub(crate) use crate::gpu_lifetime::Kind;
use crate::gpu_lifetime::{Event, Ring, describe};

static LOG: Mutex<Ring> = Mutex::new(Ring::new());

/// The newest serial committed to the Metal queue (kept by `queue`).
static COMMITTED: AtomicU64 = AtomicU64::new(0);

/// `queue`: serial `s` was committed.
pub(crate) fn committed(s: u64) {
    COMMITTED.fetch_max(s, Ordering::Relaxed);
}

/// The newest serial committed.
pub(crate) fn last_committed() -> u64 {
    COMMITTED.load(Ordering::Relaxed)
}

/// Notes an event: memory that went when `committed` was the newest
/// serial committed ([`last_committed`] then), after waiting for
/// `waited_for` (0: none); the GPU's progress is read now.
pub(crate) fn note(kind: Kind, va: u64, len: u64, committed: u64, waited_for: u64) {
    let completed = super::metal().map_or(0, |m| m.completed());
    let e = Event { kind, va, len, committed, completed, waited_for };
    LOG.lock().unwrap_or_else(|e| e.into_inner()).push(e);
}

/// GPU errors seen by [`check_errors`].
static SEEN_ERRORS: AtomicU64 = AtomicU64::new(0);
static DUMPS: AtomicU64 = AtomicU64::new(0);

/// From the completion thread: on new GPU errors (the first three times),
/// logs the serials (newest committed, finished, oldest owed: `oldest_owed`)
/// and the newest frees, unmaps and releases.
pub(crate) fn check_errors(errors: u64, oldest_owed: Option<u64>, frames_in_flight: u64) {
    if errors == 0 || SEEN_ERRORS.swap(errors, Ordering::Relaxed) == errors {
        return;
    }
    if DUMPS.fetch_add(1, Ordering::Relaxed) >= 3 {
        return;
    }
    let completed = super::metal().map_or(0, |m| m.completed());
    let events = LOG.lock().unwrap_or_else(|e| e.into_inner()).ordered();
    let suspects = events.iter().filter(|e| e.unsafe_window().is_some()).count();
    tracing::error!(
        errors,
        newest_committed = last_committed(),
        completed,
        oldest_owed = oldest_owed.unwrap_or(0),
        frames_in_flight,
        suspects,
        "metal: GPU error: frees, unmaps and releases before it (oldest first; compare the failed command buffer's serial with \
         each IN-FLIGHT range):{}",
        describe(&events)
    );
}

