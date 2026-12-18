//! mac: the rules of GPU lifetimes on the Metal path, in plain std so that
//! their tests run everywhere (`crate::metal::lifetime` and
//! `crate::metal::queue` use them):
//!
//! - a bounded log of frees, unmaps and releases with the command-buffer
//!   serials around each ([`Ring`]), dumped at the first GPU errors;
//! - the cap on frames the CPU runs ahead of the GPU ([`FrameLimiter`],
//!   `MACBOX_MAX_FRAMES_IN_FLIGHT`);
//! - when unmapping a physical-page view waits for the GPU
//!   ([`deferred_unmap_waits`], `MACBOX_METAL_SPAN_UNMAP_WAIT`).

#![cfg_attr(not(windows), allow(dead_code))]

use std::collections::VecDeque;

/// What went.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    /// Title memory unwrapped (`memory::unwrap`), after its wait if any.
    Unwrap,
    /// Physical-page views unwrapped without a wait (`unwrap_deferred`):
    /// only slices of sections' own buffers went, which stay valid after
    /// the caller unmaps the views (never marked as a suspect).
    UnwrapDeferred,
    /// As [`Kind::UnwrapDeferred`], but a Metal buffer over the title's own
    /// pages (a span) went with it, so it waited for the GPU first.
    UnwrapDeferredWaited,
    /// Objects the grave released (`memory::reap`); `len` is how many.
    GraveRelease,
    /// Spans evicted as cold (`memory::evict_cold_spans`); `len` is how many.
    SpanEvict,
}

impl Kind {
    fn as_str(self) -> &'static str {
        match self {
            Kind::Unwrap => "unwrap",
            Kind::UnwrapDeferred => "unwrap-deferred(no wait, section slices)",
            Kind::UnwrapDeferredWaited => "unwrap-deferred(waited, span over title pages)",
            Kind::GraveRelease => "grave-release",
            Kind::SpanEvict => "span-evict",
        }
    }
}

/// One event.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Event {
    pub(crate) kind: Kind,
    pub(crate) va: u64,
    pub(crate) len: u64,
    /// The newest serial committed when it happened.
    pub(crate) committed: u64,
    /// The newest serial the GPU had finished then.
    pub(crate) completed: u64,
    /// The serial it waited for (0: none).
    pub(crate) waited_for: u64,
}

impl Event {
    /// Went while serials `completed + 1 ..= committed` were in flight,
    /// without waiting for them all.
    pub(crate) fn unsafe_window(&self) -> Option<(u64, u64)> {
        // Slices of a section's buffer stay valid: listed, not suspects.
        (self.kind != Kind::UnwrapDeferred && self.committed > self.completed && self.waited_for < self.committed)
            .then_some((self.completed.max(self.waited_for) + 1, self.committed))
    }
}

/// Entries kept.
pub(crate) const RING: usize = 256;

/// The newest [`RING`] events, oldest first once full.
pub(crate) struct Ring {
    events: Vec<Event>,
    next: usize,
}

impl Ring {
    pub(crate) const fn new() -> Self {
        Ring { events: Vec::new(), next: 0 }
    }

    pub(crate) fn push(&mut self, e: Event) {
        if self.events.len() < RING {
            self.events.push(e);
        } else {
            self.events[self.next] = e;
        }
        self.next = (self.next + 1) % RING;
    }

    /// Oldest first.
    pub(crate) fn ordered(&self) -> Vec<Event> {
        if self.events.len() < RING {
            return self.events.clone();
        }
        let mut v = Vec::with_capacity(RING);
        v.extend_from_slice(&self.events[self.next..]);
        v.extend_from_slice(&self.events[..self.next]);
        v
    }
}

/// The dump's text for `events`: one line each, newest last, those that
/// went with serials in flight and no wait marked `IN-FLIGHT`.
pub(crate) fn describe(events: &[Event]) -> String {
    let mut out = String::new();
    for e in events {
        let mark = match e.unsafe_window() {
            Some((lo, hi)) => format!(" IN-FLIGHT serials {lo}..={hi}"),
            None => String::new(),
        };
        out.push_str(&format!(
            "\n  {} va={:#x} len={:#x} committed={} completed={} waited_for={}{}",
            e.kind.as_str(),
            e.va,
            e.len,
            e.committed,
            e.completed,
            e.waited_for,
            mark
        ));
    }
    out
}

/// `MACBOX_MAX_FRAMES_IN_FLIGHT`'s value: unset, empty or not a number 3;
/// `0` or `off` no cap; else 1 to 16.
pub(crate) fn max_frames_in_flight_for(value: Option<&str>) -> usize {
    let Some(v) = value.map(str::trim).filter(|v| !v.is_empty()) else { return DEFAULT_FRAMES_IN_FLIGHT };
    if v.eq_ignore_ascii_case("off") {
        return 0;
    }
    match v.parse::<usize>() {
        Ok(0) => 0,
        Ok(n) => n.min(16),
        Err(_) => DEFAULT_FRAMES_IN_FLIGHT,
    }
}

/// Frames a present lets the GPU still be running by default: as a
/// swapchain of three buffers does.
pub(crate) const DEFAULT_FRAMES_IN_FLIGHT: usize = 3;

/// Per present, the submission token covering the frame's work, for the
/// cap on frames in flight: a present returns once at most `max` presented
/// frames (its own included) are unfinished on the GPU.
#[derive(Default)]
pub(crate) struct FrameLimiter {
    tokens: VecDeque<u64>,
}

impl FrameLimiter {
    pub(crate) const fn new() -> Self {
        FrameLimiter { tokens: VecDeque::new() }
    }

    /// Present of a frame whose work submission token `token` covers: the
    /// token that must be finished before the title goes on (that of the
    /// frame `max` presents back), if any. `max` 0: no cap.
    pub(crate) fn presented(&mut self, token: u64, max: usize) -> Option<u64> {
        if max == 0 {
            self.tokens.clear();
            return None;
        }
        self.tokens.push_back(token);
        let mut gate = None;
        while self.tokens.len() > max {
            gate = self.tokens.pop_front();
        }
        gate.filter(|&t| t != 0)
    }

    /// Presented frames whose work is not finished (`finished` says).
    pub(crate) fn in_flight(&self, finished: impl Fn(u64) -> bool) -> usize {
        self.tokens.iter().filter(|&&t| !finished(t)).count()
    }
}

/// Whether unmapping physical-page views (`metal::memory::unwrap_deferred`)
/// waits for the GPU before it returns: when work that may still run named
/// what went (`needs_wait`), that work is not all finished
/// (`token_finished`), and a Metal buffer over the title's own pages went
/// with it (`owned`: a span across views of several sections). The caller
/// unmaps the view, or leaves zero pages there, as soon as this returns: a
/// slice of a section's own buffer stays valid after that, a buffer over the
/// title's pages does not, and the GPU faults on it
/// (`kIOGPUCommandBufferCallbackErrorPageFault`). `on`:
/// `MACBOX_METAL_SPAN_UNMAP_WAIT` (on unless `0`).
pub(crate) fn deferred_unmap_waits(needs_wait: bool, owned: bool, token_finished: bool, on: bool) -> bool {
    on && needs_wait && owned && !token_finished
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ev(kind: Kind, committed: u64, completed: u64, waited_for: u64) -> Event {
        Event { kind, va: 0x1000, len: 0x10000, committed, completed, waited_for }
    }

    #[test]
    fn the_ring_keeps_the_newest_events_oldest_first() {
        let mut r = Ring::new();
        for i in 0..(RING as u64 + 10) {
            r.push(ev(Kind::Unwrap, i, i, 0));
        }
        let v = r.ordered();
        assert_eq!(v.len(), RING);
        assert_eq!(v[0].committed, 10);
        assert_eq!(v[RING - 1].committed, RING as u64 + 9);
        assert!(v.windows(2).all(|w| w[0].committed + 1 == w[1].committed));
    }

    #[test]
    fn only_frees_with_unwaited_serials_in_flight_are_suspects() {
        // Everything committed had finished: safe.
        assert_eq!(ev(Kind::UnwrapDeferred, 10, 10, 0).unsafe_window(), None);
        // Waited for everything committed: safe.
        assert_eq!(ev(Kind::UnwrapDeferredWaited, 12, 9, 12).unsafe_window(), None);
        // Serials 10..=12 in flight and no wait.
        assert_eq!(ev(Kind::SpanEvict, 12, 9, 0).unsafe_window(), Some((10, 12)));
        // Section slices stay valid: not a suspect.
        assert_eq!(ev(Kind::UnwrapDeferred, 12, 9, 0).unsafe_window(), None);
        // Waited for 10 only: 11..=12 still in flight.
        assert_eq!(ev(Kind::Unwrap, 12, 9, 10).unsafe_window(), Some((11, 12)));
        let text = describe(&[ev(Kind::GraveRelease, 12, 9, 0), ev(Kind::GraveRelease, 5, 5, 0)]);
        assert!(text.contains("IN-FLIGHT serials 10..=12"), "{text}");
        assert_eq!(text.matches("IN-FLIGHT").count(), 1, "{text}");
    }

    #[test]
    fn frames_in_flight_reads_its_switch() {
        assert_eq!(max_frames_in_flight_for(None), 3);
        assert_eq!(max_frames_in_flight_for(Some("")), 3);
        assert_eq!(max_frames_in_flight_for(Some("0")), 0);
        assert_eq!(max_frames_in_flight_for(Some("off")), 0);
        assert_eq!(max_frames_in_flight_for(Some(" 2 ")), 2);
        assert_eq!(max_frames_in_flight_for(Some("99")), 16);
        assert_eq!(max_frames_in_flight_for(Some("x")), 3);
    }

    #[test]
    fn a_present_waits_for_the_frame_max_presents_back() {
        let mut l = FrameLimiter::default();
        // Tokens 10, 20, 30: three frames may be in flight.
        assert_eq!(l.presented(10, 3), None);
        assert_eq!(l.presented(20, 3), None);
        assert_eq!(l.presented(30, 3), None);
        // The fourth waits for the first frame's work.
        assert_eq!(l.presented(40, 3), Some(10));
        assert_eq!(l.presented(50, 3), Some(20));
        // Finished through token 30: frames 40 and 50 are in flight.
        assert_eq!(l.in_flight(|t| t <= 30), 2);
        // Lowering the cap waits for the newest frame it leaves out.
        assert_eq!(l.presented(60, 1), Some(50));
        assert_eq!(l.in_flight(|_| false), 1);
        // No cap: nothing waits and nothing is kept.
        assert_eq!(l.presented(70, 0), None);
        assert_eq!(l.in_flight(|_| false), 0);
        // A present with nothing submitted before it (token 0) waits for nothing.
        let mut l = FrameLimiter::default();
        assert_eq!(l.presented(0, 1), None);
        assert_eq!(l.presented(5, 1), None);
        assert_eq!(l.presented(6, 1), Some(5));
    }

    #[test]
    fn deferred_unmaps_wait_only_for_unfinished_work_over_title_pages() {
        // A span over the title's pages, named by unfinished work: waits.
        assert!(deferred_unmap_waits(true, true, false, true));
        // Its work all finished: no wait.
        assert!(!deferred_unmap_waits(true, true, true, true));
        // Only slices of sections' own buffers went: they stay valid.
        assert!(!deferred_unmap_waits(true, false, false, true));
        // Never shown to the GPU.
        assert!(!deferred_unmap_waits(false, true, false, true));
        // `MACBOX_METAL_SPAN_UNMAP_WAIT=0`: as before, no wait.
        assert!(!deferred_unmap_waits(true, true, false, false));
    }
}
