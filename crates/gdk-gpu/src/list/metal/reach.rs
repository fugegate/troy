//! `MACBOX_METAL_DISPATCH_CENSUS=1` (measurement only, default off): what the
//! title's compute dispatches and compute barriers look like, logged every
//! 10 s as `metal: dispatch census (per frame)`.
//!
//! - Dispatch sizes: direct dispatches by total threads (`< 1K`, `1K–8K`,
//!   `8K–64K`, `≥ 64K`) and by thread groups (`1`, `2–7`, `8–31`,
//!   `32–127`, `≥ 128`), and indirect dispatches (sizes known only on the GPU).
//! - Barriers that drain compute (a dispatch ran since the last one) split
//!   by what they order:
//!   - `global`: aliasing, a UAV barrier or transition with no resource, or
//!     every resource;
//!   - `needed`: a resource it names is one a dispatch since the last drain
//!     binds;
//!   - `unknown`: a dispatch since the last drain reaches resources its
//!     bindings do not list (a descriptor array, the whole heap, an unread
//!     descriptor);
//!   - `droppable`: no dispatch since the last drain binds any resource it
//!     names. Counted against the bindings each program's translation lists,
//!     so it is an upper bound for a rule that drops such barriers.
//!
//! Nothing it counts changes what is recorded.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::metal::stream::Handle;

pub(super) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("MACBOX_METAL_DISPATCH_CENSUS").is_ok_and(|v| v.trim() == "1");
        if on {
            tracing::info!("MACBOX_METAL_DISPATCH_CENSUS=1: dispatch sizes and droppable compute barriers are counted");
        }
        on
    })
}

#[derive(Clone, Copy)]
enum C {
    Direct,
    Indirect,
    T1k,
    T8k,
    T64k,
    TBig,
    G1,
    G7,
    G31,
    G127,
    GBig,
    Drains,
    Global,
    Needed,
    Unknown,
    Droppable,
    N,
}

static COUNTS: [AtomicU64; C::N as usize] = [const { AtomicU64::new(0) }; C::N as usize];

fn add(c: C) {
    COUNTS[c as usize].fetch_add(1, Ordering::Relaxed);
}

/// What one dispatch can reach, as its bindings list it.
#[derive(Default)]
pub(super) struct Reach {
    /// Reaches resources its bindings do not list.
    pub(super) open: bool,
    pub(super) buffers: Vec<(u64, u64)>,
    pub(super) textures: Vec<Handle>,
}

/// The dispatches since the last compute drain.
#[derive(Default)]
pub(super) struct Tracker {
    since: Vec<Reach>,
}

impl Tracker {
    pub(super) fn dispatch(&mut self, groups: [u32; 3], threads: [u64; 3], reach: Reach) {
        add(C::Direct);
        let g: u64 = groups.iter().map(|&g| u64::from(g.max(1))).product();
        let t = g * threads.iter().map(|&t| t.max(1)).product::<u64>();
        add(match t {
            0..1024 => C::T1k,
            1024..8192 => C::T8k,
            8192..65536 => C::T64k,
            _ => C::TBig,
        });
        add(match g {
            0..=1 => C::G1,
            2..=7 => C::G7,
            8..=31 => C::G31,
            32..=127 => C::G127,
            _ => C::GBig,
        });
        self.since.push(reach);
        report();
    }

    pub(super) fn indirect(&mut self, reach: Reach) {
        add(C::Indirect);
        self.since.push(reach);
        report();
    }

    /// A barrier with a compute party: `global`, or naming `buffers`
    /// (address ranges) and `textures`.
    pub(super) fn barrier(&mut self, global: bool, buffers: &[(u64, u64)], textures: &[Handle]) {
        if self.since.is_empty() {
            return;
        }
        add(C::Drains);
        let since = std::mem::take(&mut self.since);
        if global {
            add(C::Global);
            return;
        }
        let hit = since.iter().any(|r| {
            r.buffers.iter().any(|&(a, al)| buffers.iter().any(|&(b, bl)| a < b + bl && b < a + al))
                || r.textures.iter().any(|t| textures.contains(t))
        });
        if hit {
            add(C::Needed);
        } else if since.iter().any(|r| r.open) {
            add(C::Unknown);
        } else {
            add(C::Droppable);
        }
    }

    /// The compute encoder ends (a render pass, a copy, the list's end).
    pub(super) fn ended(&mut self) {
        self.since.clear();
    }
}

fn report() {
    static LAST: AtomicU64 = AtomicU64::new(0);
    static FRAME: AtomicU64 = AtomicU64::new(0);
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    let now = START.get_or_init(std::time::Instant::now).elapsed().as_secs();
    let last = LAST.load(Ordering::Relaxed);
    if now < last + 10 || LAST.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let frame = crate::frame::current();
    let frames = frame.saturating_sub(FRAME.swap(frame, Ordering::Relaxed)).max(1) as f64;
    let c: Vec<f64> = COUNTS.iter().map(|a| a.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    let n = |i: C| format!("{:.1}", c[i as usize]);
    tracing::info!(
        frames,
        direct = n(C::Direct),
        indirect = n(C::Indirect),
        threads = format_args!("<1K={} 1K-8K={} 8K-64K={} >=64K={}", n(C::T1k), n(C::T8k), n(C::T64k), n(C::TBig)),
        groups = format_args!("1={} 2-7={} 8-31={} 32-127={} >=128={}", n(C::G1), n(C::G7), n(C::G31), n(C::G127), n(C::GBig)),
        drains = n(C::Drains),
        global = n(C::Global),
        needed = n(C::Needed),
        unknown = n(C::Unknown),
        droppable = n(C::Droppable),
        "metal: dispatch census (per frame)"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn barrier_classes() {
        let mut t = Tracker::default();
        // No dispatch since the last drain: nothing drains.
        t.barrier(false, &[(0x1000, 0x100)], &[]);
        t.dispatch([1, 1, 1], [64, 1, 1], Reach { open: false, buffers: vec![(0x1000, 0x100)], textures: vec![] });
        let before = COUNTS[C::Needed as usize].load(Ordering::Relaxed);
        t.barrier(false, &[(0x10f0, 0x20)], &[]);
        assert!(COUNTS[C::Needed as usize].load(Ordering::Relaxed) > before);
        assert!(t.since.is_empty());
        t.dispatch([1, 1, 1], [64, 1, 1], Reach { open: false, buffers: vec![(0x1000, 0x100)], textures: vec![7] });
        let before = COUNTS[C::Droppable as usize].load(Ordering::Relaxed);
        t.barrier(false, &[(0x2000, 0x100)], &[8]);
        assert!(COUNTS[C::Droppable as usize].load(Ordering::Relaxed) > before);
        t.dispatch([1, 1, 1], [64, 1, 1], Reach { open: true, ..Default::default() });
        let before = COUNTS[C::Unknown as usize].load(Ordering::Relaxed);
        t.barrier(false, &[(0x2000, 0x100)], &[]);
        assert!(COUNTS[C::Unknown as usize].load(Ordering::Relaxed) > before);
    }
}
