//! The compile gate (`MACBOX_COMPILE_GATE`, on by default on Metal): how
//! long a draw or dispatch may wait for its pipeline before it is dropped.
//!
//! Without it a draw waits half a second per title frame while the title
//! boots, then tens of milliseconds; past that the draw is dropped, and the
//! picture is missing geometry or whole passes until the workers catch up.
//! With the gate the wait is counted per present instead of per draw:
//!
//! - Loading (the first 300 title frames, or while at least
//!   [`Gate::load_queue`] pipelines are queued, as when a level's pipelines
//!   are started early): up to [`Gate::load`] per present
//!   (`MACBOX_COMPILE_GATE_LOAD_MS`, default 6000, at most 10000). The
//!   first wait of such a present also waits for the whole queue to drain,
//!   keeping [`Gate::reserve`] of the allowance for later draws of the same
//!   present, so gameplay starts with what the title prepared already made.
//! - Gameplay: up to [`Gate::play`] per present
//!   (`MACBOX_COMPILE_GATE_PLAY_MS`, default 1000, at most 5000): a short
//!   hitch for a pipeline never seen before rather than a frame with a
//!   pass missing.
//!
//! Each present gets its allowance anew, so the title's loop keeps turning
//! (its hang watchdog fires after about 30 s without a frame). With the
//! screen passes' own wait (`super::screen`, 15 s by default) a present
//! waits at most 25 s in all.
//!
//! Lossless: it changes only how long a draw waits, never what it draws.
//! `MACBOX_COMPILE_GATE=0` restores the old per-frame budgets, and the
//! explicit `MACBOX_GRAPHICS_BUDGET_MS` / `MACBOX_COMPUTE_BUDGET_MS`
//! overrides still win.

use std::time::Duration;

/// The gate's limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Gate {
    /// Waiting allowed per present while loading.
    pub(super) load: Duration,
    /// Waiting allowed per present in gameplay.
    pub(super) play: Duration,
    /// Part of the loading allowance a drain leaves for later draws.
    pub(super) reserve: Duration,
    /// Queued pipelines from which the title counts as loading.
    pub(super) load_queue: u64,
    /// Whether a loading present waits for the whole queue.
    pub(super) drain: bool,
}

const LOAD_MS: u64 = 6000;
const LOAD_MAX_MS: u64 = 10_000;
const PLAY_MS: u64 = 1000;
const PLAY_MAX_MS: u64 = 5000;
const RESERVE_MS: u64 = 1500;
const LOAD_QUEUE: u64 = 16;
/// Title frames that always count as loading.
const BOOT_FRAMES: u64 = 300;

/// Whether `MACBOX_COMPILE_GATE` (`value`) turns the gate on: by default on
/// the Metal backend only.
pub(super) fn wanted(value: Option<&str>, metal: bool) -> bool {
    match value.map(str::trim) {
        Some("0" | "off" | "false" | "no") => false,
        Some("1" | "on" | "true" | "yes") => true,
        _ => metal,
    }
}

/// Milliseconds from a variable's `value`: `default` when unset or not a
/// number, at most `max`.
fn millis(value: Option<&str>, default: u64, max: u64) -> Duration {
    Duration::from_millis(value.and_then(|v| v.trim().parse().ok()).unwrap_or(default).min(max))
}

impl Gate {
    /// The gate from its variables' values.
    pub(super) fn from_values(
        load: Option<&str>,
        play: Option<&str>,
        drain: Option<&str>,
    ) -> Gate {
        let load = millis(load, LOAD_MS, LOAD_MAX_MS);
        Gate {
            load,
            play: millis(play, PLAY_MS, PLAY_MAX_MS),
            reserve: Duration::from_millis(RESERVE_MS).min(load / 2),
            load_queue: LOAD_QUEUE,
            drain: !matches!(drain.map(str::trim), Some("0" | "off" | "false" | "no")),
        }
    }

    /// Whether the title counts as loading at title frame `frame` with
    /// `waiting` pipelines queued.
    pub(super) fn loading(&self, frame: u64, waiting: u64) -> bool {
        frame < BOOT_FRAMES || waiting >= self.load_queue
    }

    /// What a draw may still wait in a present that has already waited
    /// `waited`.
    pub(super) fn left(&self, loading: bool, waited: Duration) -> Duration {
        let cap = if loading { self.load } else { self.play };
        cap.saturating_sub(waited)
    }

    /// How long the first wait of a loading present may wait for the queue
    /// to drain, once its own pipeline is made, with `left` remaining.
    pub(super) fn drain_for(&self, loading: bool, left: Duration) -> Duration {
        if loading && self.drain { left.saturating_sub(self.reserve) } else { Duration::ZERO }
    }
}

/// What the run does with the pipelines the title creates and no draw has
/// asked for yet (`MACBOX_PIPELINE_IDLE`): workers of their own, at the
/// lowest priority and only while no draw waits and no other pipeline is
/// queued, make them in the order the title created them, so a scene's
/// first frames find them made instead of holding the title for them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Idle {
    Off,
    /// Made into the caches (shader, IR, Metal archives) and let go: the
    /// first draw then makes the pipeline from the caches in milliseconds.
    /// Memory stays as without.
    Warm,
    /// Made and kept, as a draw would: the first draw finds it made. Every
    /// created pipeline and its translations stay in memory (some GB for a
    /// title that creates 60,000).
    Keep,
}

/// RAM from which the run keeps what its idle workers make ([`Idle::Keep`]).
const KEEP_FROM_GIB: u64 = 24;

/// The idle mode from `MACBOX_PIPELINE_IDLE` (`value`): `0`/`off`, `warm`
/// or `keep`/`1`; by default warming on the Metal backend only. Keeping is
/// opt-in: holding every created pipeline costs GBs of RAM, and warmed
/// pipelines come back from the binary archives in milliseconds.
/// (`ram_gib` is kept for callers; [`KEEP_FROM_GIB`] documents the old rule.)
pub(super) fn idle_mode(value: Option<&str>, metal: bool, ram_gib: u64) -> Idle {
    let _ = (ram_gib, KEEP_FROM_GIB);
    match value.map(str::trim) {
        Some("0" | "off" | "false" | "no") => Idle::Off,
        Some("warm") => Idle::Warm,
        Some("keep" | "1" | "on" | "true" | "yes") => Idle::Keep,
        _ if !metal => Idle::Off,
        _ => Idle::Warm,
    }
}

/// Idle workers for `cpus` logical processors (`MACBOX_PIPELINE_IDLE_WORKERS`,
/// `value`, 0 to 8): a quarter of them, 1 to 4 (2 on a 10-core M1 Max),
/// so the title keeps the rest.
pub(super) fn idle_workers(value: Option<&str>, cpus: usize) -> usize {
    match value.and_then(|v| v.trim().parse::<usize>().ok()) {
        Some(n) => n.min(8),
        None => (cpus / 4).clamp(1, 4),
    }
}

/// First uses of pipelines in gameplay (after the boot frames, outside
/// loading) since the last summary: how many found their pipeline made,
/// how many held the title for it and for how long, and of those how many
/// the book did not hold when the run started (never seen before) and how
/// many were still not made when the hold ran out.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Holds {
    pub(super) ready: u64,
    pub(super) held: u64,
    pub(super) unknown: u64,
    pub(super) late: u64,
    pub(super) held_us: u64,
    pub(super) max_us: u64,
}

impl Holds {
    /// A first use that found its pipeline made.
    pub(super) fn ready(&mut self) {
        self.ready += 1;
    }

    /// A first use that waited `us` for its pipeline; `made` whether it was
    /// made by then, `known` whether the book held it at the start.
    pub(super) fn held(&mut self, us: u64, made: bool, known: bool) {
        self.held += 1;
        self.unknown += u64::from(!known);
        self.late += u64::from(!made);
        self.held_us += us;
        self.max_us = self.max_us.max(us);
    }

    pub(super) fn any(&self) -> bool {
        self.ready + self.held > 0
    }

    /// The summary line's text, with the idle workers' progress (`made` of
    /// `total` created, `left` queued).
    pub(super) fn line(&self, secs: u64, idle: (u64, u64, u64)) -> String {
        format!(
            "pipelines first used in gameplay in the last {secs} s: {} ready, {} held the title ({} never seen before, {} not made in time) for {} ms in all, longest {} ms; made ahead in the background: {} of {} created, {} queued",
            self.ready,
            self.held,
            self.unknown,
            self.late,
            self.held_us / 1000,
            self.max_us / 1000,
            idle.0,
            idle.1,
            idle.2
        )
    }
}

/// The title's time between summaries.
pub(super) const SUMMARY_EVERY: Duration = Duration::from_secs(60);

/// The gate this run uses, `None` when it is off.
#[cfg(windows)]
pub(super) fn gate() -> Option<Gate> {
    use std::sync::OnceLock;
    static GATE: OnceLock<Option<Gate>> = OnceLock::new();
    *GATE.get_or_init(|| {
        let var = |k| std::env::var(k).ok();
        if !wanted(var("MACBOX_COMPILE_GATE").as_deref(), crate::metal::on()) {
            return None;
        }
        let g = Gate::from_values(
            var("MACBOX_COMPILE_GATE_LOAD_MS").as_deref(),
            var("MACBOX_COMPILE_GATE_PLAY_MS").as_deref(),
            var("MACBOX_COMPILE_GATE_DRAIN").as_deref(),
        );
        tracing::info!(
            load_ms = g.load.as_millis() as u64,
            play_ms = g.play.as_millis() as u64,
            drain = g.drain,
            "compile gate: draws wait for their pipelines per present instead of being dropped"
        );
        Some(g)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_gate_is_on_for_metal_unless_turned_off() {
        assert!(wanted(None, true));
        assert!(!wanted(None, false));
        assert!(!wanted(Some("0"), true));
        assert!(!wanted(Some(" off "), true));
        assert!(wanted(Some("1"), false));
        assert!(wanted(Some("garbage"), true));
    }

    #[test]
    fn limits_have_defaults_and_ceilings() {
        let g = Gate::from_values(None, None, None);
        assert_eq!(g.load, Duration::from_millis(LOAD_MS));
        assert_eq!(g.play, Duration::from_millis(PLAY_MS));
        assert_eq!(g.reserve, Duration::from_millis(RESERVE_MS));
        assert!(g.drain);
        // Never past the ceilings that keep a present under the title's
        // hang watchdog, with the screen passes' wait.
        let g = Gate::from_values(Some("999999"), Some("999999"), Some("0"));
        assert_eq!(g.load, Duration::from_millis(LOAD_MAX_MS));
        assert_eq!(g.play, Duration::from_millis(PLAY_MAX_MS));
        assert!(!g.drain);
        assert!(g.load + Duration::from_secs(15) <= Duration::from_secs(25));
        // A short load allowance keeps half of it for later draws.
        let g = Gate::from_values(Some("1000"), None, None);
        assert_eq!(g.reserve, Duration::from_millis(500));
    }

    #[test]
    fn loading_is_the_boot_frames_or_a_full_queue() {
        let g = Gate::from_values(None, None, None);
        assert!(g.loading(0, 0));
        assert!(g.loading(299, 0));
        assert!(!g.loading(300, 0));
        assert!(!g.loading(5000, LOAD_QUEUE - 1));
        assert!(g.loading(5000, LOAD_QUEUE));
    }

    #[test]
    fn a_present_waits_at_most_its_allowance() {
        let g = Gate::from_values(None, None, None);
        assert_eq!(g.left(true, Duration::ZERO), g.load);
        assert_eq!(g.left(false, Duration::ZERO), g.play);
        assert_eq!(g.left(false, Duration::from_millis(400)), Duration::from_millis(600));
        assert_eq!(g.left(false, Duration::from_secs(9)), Duration::ZERO);
        assert_eq!(g.left(true, Duration::from_secs(60)), Duration::ZERO);
    }

    #[test]
    fn only_loading_presents_drain_and_keep_a_reserve() {
        let g = Gate::from_values(None, None, None);
        assert_eq!(g.drain_for(false, g.play), Duration::ZERO);
        assert_eq!(g.drain_for(true, g.load), g.load - g.reserve);
        assert_eq!(g.drain_for(true, Duration::from_millis(1000)), Duration::ZERO);
        let off = Gate::from_values(None, None, Some("off"));
        assert_eq!(off.drain_for(true, off.load), Duration::ZERO);
    }

    #[test]
    fn idle_workers_make_created_pipelines_on_metal_by_default() {
        assert_eq!(idle_mode(None, false, 64), Idle::Off);
        assert_eq!(idle_mode(None, true, 64), Idle::Warm);
        assert_eq!(idle_mode(None, true, 16), Idle::Warm);
        assert_eq!(idle_mode(Some(" warm "), true, 64), Idle::Warm);
        assert_eq!(idle_mode(Some("keep"), false, 8), Idle::Keep);
        assert_eq!(idle_mode(Some("0"), true, 64), Idle::Off);
        assert_eq!(idle_workers(None, 10), 2);
        assert_eq!(idle_workers(None, 2), 1);
        assert_eq!(idle_workers(None, 64), 4);
        assert_eq!(idle_workers(Some("0"), 10), 0);
        assert_eq!(idle_workers(Some("99"), 10), 8);
    }

    #[test]
    fn holds_add_up_into_one_line() {
        let mut h = Holds::default();
        assert!(!h.any());
        h.ready();
        h.held(250_000, true, true);
        h.held(1_000_000, false, false);
        assert!(h.any());
        assert_eq!((h.held, h.unknown, h.late, h.held_us, h.max_us), (2, 1, 1, 1_250_000, 1_000_000));
        let line = h.line(60, (10, 100, 5));
        assert!(line.contains("1 ready, 2 held the title (1 never seen before, 1 not made in time) for 1250 ms"), "{line}");
        assert!(line.ends_with("10 of 100 created, 5 queued"), "{line}");
    }
}
