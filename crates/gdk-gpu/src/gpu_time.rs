//! mac: the GPU timestamps the title reads (`MACBOX_GPU_TIMESTAMPS`).
//!
//! Console titles time their GPU work with timestamp queries (`EndQuery`
//! of type TIMESTAMP, then `ResolveQueryData`) or bottom-of-pipe writes of
//! the GPU clock, at the frequency the queue reports (100 MHz here), and
//! size their dynamic resolution from the spans. Without this switch every
//! query of a resolve gets the same value, the time its list's work
//! completed on the CPU (`EndQuery` records nothing), so a span inside one
//! resolve is 0 and a title's resolution scaler sees an idle GPU.
//!
//! - `cpu` (default): as before.
//! - `gpu`: each timestamp `EndQuery` and each bottom-of-pipe GPU-clock
//!   write puts a `K_TIMESTAMP` into the Metal stream (held to the end of an
//!   open render pass): a one-fill blit pass that waits for all work before
//!   it and samples the GPU clock when it ends. The library writes that time,
//!   on the host clock, into a word per query once the command buffer has
//!   run; the resolve copies it out, on the same 100 MHz clock as the other
//!   timestamps. Costs an encoder break per timestamp.
//!
//! `MACBOX_MACHINE_PROFILE=auto` turns `gpu` on unless the switch says
//! `cpu`. Off by default: correct times can make a title render at a lower
//! resolution (what its console build does when the GPU is too slow), a
//! change to the picture, so it waits for a confirmed run.
//!
//! With it on, a line every 10 s counts the title's timestamp use and the
//! widest span two consecutive resolved timestamps showed.

#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

const NAME: &str = "MACBOX_GPU_TIMESTAMPS";

/// Ticks per second of the GPU clock the title is told
/// (`ID3D12CommandQueue::GetTimestampFrequency`).
pub(crate) const FREQUENCY: u64 = 100_000_000;
const NS_PER_TICK: u64 = 1_000_000_000 / FREQUENCY;

/// The switch's value: `Some(true)` gpu, `Some(false)` cpu, `None` unset.
fn setting(value: Option<&str>) -> Option<bool> {
    match value.map(str::trim) {
        Some("gpu" | "1") => Some(true),
        Some("cpu" | "0") => Some(false),
        _ => None,
    }
}

/// Whether timestamps are taken on the GPU (read once).
pub(crate) fn real() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let explicit = setting(std::env::var(NAME).ok().as_deref());
        let on = explicit.unwrap_or_else(crate::machine::auto) && cfg!(windows);
        if on {
            tracing::info!(
                "{NAME}=gpu: timestamp queries and GPU-clock writes are sampled on the GPU (the title's own GPU timing, e.g. its dynamic resolution, sees real spans)"
            );
        }
        on
    })
}

fn start() -> Instant {
    static START: OnceLock<Instant> = OnceLock::new();
    *START.get_or_init(Instant::now)
}

/// The GPU clock now: [`FREQUENCY`] ticks a second since the first reading.
pub(crate) fn now_ticks() -> u64 {
    (start().elapsed().as_nanos() / u128::from(NS_PER_TICK)) as u64
}

/// `host_ns - our_ns` at the last calibration, and when it was taken.
#[cfg(windows)]
static OFFSET: std::sync::Mutex<Option<(i128, Instant)>> = std::sync::Mutex::new(None);

/// A host-clock time from the Metal library (ns of `mach_absolute_time`) on
/// the GPU clock; `None` without the library.
#[cfg(windows)]
fn host_to_ticks(host_ns: u64) -> Option<u64> {
    let metal = crate::metal::metal()?;
    let mut offset = OFFSET.lock().unwrap_or_else(|e| e.into_inner());
    let stale = offset.is_none_or(|(_, at)| at.elapsed() > Duration::from_secs(2));
    if stale {
        // Our clock either side of one reading of the host's: the host's is
        // taken at the midpoint (a call costs about a microsecond).
        let before = start().elapsed().as_nanos() as i128;
        let host = i128::from(metal.host_ns());
        let after = start().elapsed().as_nanos() as i128;
        *offset = Some((host - (before + after) / 2, Instant::now()));
    }
    let (off, _) = (*offset)?;
    let ours = i128::from(host_ns) - off;
    Some((ours.max(0) as u128 / u128::from(NS_PER_TICK)) as u64)
}

#[cfg(not(windows))]
fn host_to_ticks(_: u64) -> Option<u64> {
    None
}

/// The value a resolve or GPU-clock write stores from `slot`: the time the
/// library sampled there, else (nothing sampled yet) the clock now.
pub(crate) fn slot_ticks(slot: &AtomicU64) -> u64 {
    let host = slot.load(Ordering::Acquire);
    let ticks = if host == 0 { None } else { host_to_ticks(host) };
    let ticks = ticks.unwrap_or_else(now_ticks);
    census().span(ticks);
    ticks
}

/// Words for bottom-of-pipe GPU-clock writes, used in turn: a word is used
/// again 4096 writes later, long after the write it served has landed.
static RING: [AtomicU64; 4096] = [const { AtomicU64::new(0) }; 4096];
static RING_NEXT: AtomicU64 = AtomicU64::new(0);

pub(crate) fn ring_slot() -> &'static AtomicU64 {
    let i = RING_NEXT.fetch_add(1, Ordering::Relaxed) as usize % RING.len();
    &RING[i]
}

/// What the title asked for, counted for the 10 s line.
#[derive(Clone, Copy)]
pub(crate) enum Use {
    EndQuery,
    Resolve(u32),
    BottomOfPipe,
    Frequency,
}

pub(crate) struct Census {
    end_queries: AtomicU64,
    resolves: AtomicU64,
    resolved: AtomicU64,
    bottom: AtomicU64,
    frequency: AtomicU64,
    last: AtomicU64,
    widest: AtomicU64,
    since: std::sync::Mutex<Option<Instant>>,
}

pub(crate) fn census() -> &'static Census {
    static C: Census = Census {
        end_queries: AtomicU64::new(0),
        resolves: AtomicU64::new(0),
        resolved: AtomicU64::new(0),
        bottom: AtomicU64::new(0),
        frequency: AtomicU64::new(0),
        last: AtomicU64::new(0),
        widest: AtomicU64::new(0),
        since: std::sync::Mutex::new(None),
    };
    &C
}

/// Counts one use; the first of each kind is logged whatever the switch.
pub(crate) fn note(what: Use) {
    let c = census();
    let (counter, first) = match what {
        Use::EndQuery => (&c.end_queries, "the title takes timestamp queries (EndQuery)"),
        Use::Resolve(n) => {
            c.resolved.fetch_add(u64::from(n), Ordering::Relaxed);
            (&c.resolves, "the title resolves timestamp queries (ResolveQueryData)")
        }
        Use::BottomOfPipe => (&c.bottom, "the title writes the GPU clock at the bottom of the pipe"),
        Use::Frequency => (&c.frequency, "the title asks the GPU timestamp frequency"),
    };
    if counter.fetch_add(1, Ordering::Relaxed) == 0 {
        tracing::info!(gpu = real(), "{NAME}: {first}");
    }
    if real() {
        c.maybe_log();
    }
}

impl Census {
    fn span(&self, ticks: u64) {
        let last = self.last.swap(ticks, Ordering::Relaxed);
        if last != 0 {
            let span = ticks.abs_diff(last);
            // Spans past a second are frames apart, not one frame's work.
            if span < FREQUENCY {
                self.widest.fetch_max(span, Ordering::Relaxed);
            }
        }
    }

    fn maybe_log(&self) {
        let mut since = self.since.lock().unwrap_or_else(|e| e.into_inner());
        let Some(at) = *since else {
            *since = Some(Instant::now());
            return;
        };
        let elapsed = at.elapsed();
        if elapsed < Duration::from_secs(10) {
            return;
        }
        *since = Some(Instant::now());
        drop(since);
        let s = elapsed.as_secs_f64();
        let take = |a: &AtomicU64| a.swap(0, Ordering::Relaxed) as f64 / s;
        tracing::info!(
            end_queries_per_s = format_args!("{:.1}", take(&self.end_queries)),
            resolves_per_s = format_args!("{:.1}", take(&self.resolves)),
            resolved_per_s = format_args!("{:.1}", take(&self.resolved)),
            gpu_clock_writes_per_s = format_args!("{:.1}", take(&self.bottom)),
            widest_span_ms = format_args!("{:.2}", self.widest.swap(0, Ordering::Relaxed) as f64 * 1e3 / FREQUENCY as f64),
            "{NAME}: timestamp use (the widest span is between two timestamps resolved one after the other)"
        );
        // Keep the first-use logs from repeating: counters stay non-zero.
        for a in [&self.end_queries, &self.resolves, &self.bottom, &self.frequency] {
            a.fetch_max(1, Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_reads_gpu_and_cpu() {
        assert_eq!(setting(Some("gpu")), Some(true));
        assert_eq!(setting(Some(" cpu ")), Some(false));
        assert_eq!(setting(Some("1")), Some(true));
        assert_eq!(setting(None), None);
        assert_eq!(setting(Some("other")), None);
    }

    #[test]
    fn an_unsampled_slot_reads_the_clock_and_spans_are_kept() {
        let slot = AtomicU64::new(0);
        let a = slot_ticks(&slot);
        let b = now_ticks();
        assert!(b >= a);
        let c = Census {
            end_queries: AtomicU64::new(0),
            resolves: AtomicU64::new(0),
            resolved: AtomicU64::new(0),
            bottom: AtomicU64::new(0),
            frequency: AtomicU64::new(0),
            last: AtomicU64::new(0),
            widest: AtomicU64::new(0),
            since: std::sync::Mutex::new(None),
        };
        c.span(1_000);
        c.span(3_001_000);
        c.span(3_002_000);
        c.span(10 * FREQUENCY);
        assert_eq!(c.widest.load(Ordering::Relaxed), 3_000_000);
    }

    #[test]
    fn ring_slots_cycle() {
        let a = ring_slot() as *const AtomicU64;
        for _ in 0..RING.len() - 1 {
            ring_slot();
        }
        // Other tests may take slots in between; the ring stays in bounds.
        let b = ring_slot() as *const AtomicU64;
        assert!(RING.as_ptr_range().contains(&a) && RING.as_ptr_range().contains(&b));
    }
}
