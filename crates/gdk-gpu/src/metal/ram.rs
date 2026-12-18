//! mac: what the Metal backend's memory comes to.
//!
//! A `memory:` line every 30 s, always on: the process's physical footprint
//! (what Activity Monitor and the launcher's overlay show), the private GPU
//! memory behind it (the heaps of the textures copied from title memory and
//! of the title's render targets: allocated, and in use), the shared memory
//! (title memory wrapped without a copy, and the buffers behind its
//! physical pages), and the textures by what holds them.
//!
//! And the byte budget of the private texture copies,
//! `MACBOX_METAL_TEXTURE_BUDGET_MB`: the marks [`super::texture::evict_unused`]
//! trims to. Only copies no descriptor heap slot names are ever evicted, and
//! one named again is made and uploaded again before the submission that
//! reads it, so a budget changes memory and upload work, never the picture.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::bridge::MemoryStatsArgs;

/// Between two `memory:` lines.
const EVERY: Duration = Duration::from_secs(30);

/// The marks the cache of private texture copies is trimmed to, in bytes of
/// copies that are not render targets: unused copies (no heap slot names
/// them) are evicted from `unused_high` down to `unused_low` while all
/// copies are within `total_high`, sooner and further above it, and all of
/// them above `hard_high`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Marks {
    pub(crate) unused_high: u64,
    pub(crate) unused_low: u64,
    pub(crate) total_high: u64,
    pub(crate) hard_high: u64,
}

const GIB: u64 = 1 << 30;
const MIB: u64 = 1 << 20;

/// The marks for a console with `console_ram` bytes on a GPU whose
/// recommended working set is `ws` bytes (0: unknown), or for a `budget`.
///
/// Without a budget: sized from both the console's memory and the working
/// set, large enough to keep initial-load and active-area textures warm,
/// yet bounded so long sessions never push wired Metal residency into
/// memory pressure on top of the wrapped title memory.
///
/// With a budget: all copies within the budget, unused ones within an
/// eighth of it (trimmed to a sixteenth), everything unused evicted an
/// eighth above it.
pub(crate) fn marks(console_ram: u64, ws: u64, budget: Option<u64>) -> Marks {
    if let Some(budget) = budget {
        return Marks {
            unused_high: budget / 8,
            unused_low: budget / 16,
            total_high: budget,
            hard_high: budget + budget / 8,
        };
    }
    if ws > 0 {
        let unused_high = (console_ram / 4).min(ws / 8).clamp(GIB, 3 * GIB);
        let total_high = (console_ram * 3 / 4).min(ws / 4).clamp(4 * GIB, 10 * GIB);
        let hard_high = total_high.saturating_add(2 * GIB).min(ws * 3 / 8).max(total_high);
        Marks { unused_high, unused_low: unused_high / 2, total_high, hard_high }
    } else {
        let unused_high = (console_ram / 4).clamp(GIB, 3 * GIB);
        let total_high = (console_ram * 3 / 4).clamp(4 * GIB, 10 * GIB);
        Marks { unused_high, unused_low: unused_high / 2, total_high, hard_high: total_high.saturating_add(2 * GIB) }
    }
}

/// `MACBOX_METAL_TEXTURE_BUDGET_MB`'s value as bytes: 256 to 65536 MiB;
/// anything else is no budget.
pub(crate) fn budget_rule(value: Option<&str>) -> Option<u64> {
    let mib: u64 = value?.trim().parse().ok()?;
    (256..=65536).contains(&mib).then_some(mib * MIB)
}

/// `MACBOX_METAL_TEXTURE_BUDGET_MB=<n>` (unset: the marks sized from the
/// console and the GPU): the private copies of title textures are kept
/// within `n` MiB where eviction can (copies a heap slot names stay), by
/// the clock as well as by presented frames.
pub(crate) fn texture_budget() -> Option<u64> {
    static BUDGET: OnceLock<Option<u64>> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let budget = budget_rule(std::env::var("MACBOX_METAL_TEXTURE_BUDGET_MB").ok().as_deref());
        if let Some(bytes) = budget {
            tracing::info!(
                budget_mb = bytes / MIB,
                "MACBOX_METAL_TEXTURE_BUDGET_MB: private texture copies are trimmed to the budget (unused ones first, by the clock too)"
            );
        }
        budget
    })
}

/// Copies evicted and copies made again within [`RETURN_WINDOW`] of their
/// eviction (count, estimated bytes), since the start.
static EVICTED: (AtomicU64, AtomicU64) = (AtomicU64::new(0), AtomicU64::new(0));
static RETURNED: (AtomicU64, AtomicU64) = (AtomicU64::new(0), AtomicU64::new(0));

/// A copy made again this soon after its eviction was evicted too early:
/// the upload was done twice.
const RETURN_WINDOW: Duration = Duration::from_secs(120);
/// Evictions remembered for [`note_made`], at most.
const REMEMBERED: usize = 65536;

/// When each remembered key (memory and a hash of the rest) was evicted.
static GONE: Mutex<Option<std::collections::HashMap<(usize, u64), Instant>>> = Mutex::new(None);

/// An eviction of the copy `key` of `bytes`.
pub(crate) fn note_evicted(key: (usize, u64), bytes: u64) {
    EVICTED.0.fetch_add(1, Ordering::Relaxed);
    EVICTED.1.fetch_add(bytes, Ordering::Relaxed);
    let now = Instant::now();
    let mut gone = GONE.lock().unwrap_or_else(|e| e.into_inner());
    let gone = gone.get_or_insert_with(Default::default);
    if gone.len() >= REMEMBERED {
        gone.retain(|_, at| now.duration_since(*at) < RETURN_WINDOW);
        if gone.len() >= REMEMBERED {
            gone.clear();
        }
    }
    gone.insert(key, now);
}

/// A copy `key` of `bytes` was made: counts it as returned if it was
/// evicted within [`RETURN_WINDOW`].
pub(crate) fn note_made(key: (usize, u64), bytes: u64) {
    let mut gone = GONE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(at) = gone.as_mut().and_then(|g| g.remove(&key)) else {
        return;
    };
    if at.elapsed() < RETURN_WINDOW {
        RETURNED.0.fetch_add(1, Ordering::Relaxed);
        RETURNED.1.fetch_add(bytes, Ordering::Relaxed);
    }
}

/// Textures by what holds them, as (count, estimated bytes): render
/// targets, copies a heap slot names, and copies none names. A target's
/// estimate is four bytes a texel, whatever its format.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Textures {
    pub(crate) targets: (u64, u64),
    /// Of the targets: those never rendered to, cleared or copied into
    /// (ones only compute shaders write count here too).
    pub(crate) targets_never_rendered: (u64, u64),
    pub(crate) live: (u64, u64),
    pub(crate) unused: (u64, u64),
}

/// A render target, for the `metal targets` line.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TargetRow {
    /// Its `MTLPixelFormat`.
    pub(crate) format: u64,
    /// Width, height, and depth or slices.
    pub(crate) size: (u32, u32, u32),
    pub(crate) mips: u32,
    pub(crate) samples: u32,
    /// Made to render into (else only shaders write it).
    pub(crate) render: bool,
    /// Estimated bytes (four a texel).
    pub(crate) bytes: u64,
    /// Frames since it was last rendered to, cleared or copied into
    /// (`None`: never).
    pub(crate) idle_frames: Option<u64>,
}

/// A target not rendered for this many frames counts as idle.
const IDLE_FRAMES: u64 = 600;
/// Shapes listed in the `metal targets` line.
const SHAPES: usize = 14;

/// The `metal targets` line: the targets grouped by shape, the largest
/// groups first, as `count x width x height x slices format mips = MiB
/// (never rendered, idle)`, then what the rest come to.
pub(crate) fn targets_text(rows: &[TargetRow]) -> String {
    type Shape = (u64, (u32, u32, u32), u32, u32, bool);
    let mut groups: std::collections::HashMap<Shape, [u64; 4]> = Default::default();
    for r in rows {
        let g = groups.entry((r.format, r.size, r.mips, r.samples, r.render)).or_default();
        g[0] += 1;
        g[1] += r.bytes;
        g[2] += u64::from(r.idle_frames.is_none());
        g[3] += u64::from(r.idle_frames.is_some_and(|f| f >= IDLE_FRAMES));
    }
    let mut groups: Vec<_> = groups.into_iter().collect();
    groups.sort_unstable_by_key(|&(shape, g)| (std::cmp::Reverse(g[1]), shape));
    let mut text: Vec<String> = groups
        .iter()
        .take(SHAPES)
        .map(|&((format, (w, h, d), mips, samples, render), g)| {
            format!(
                "{}x{w}x{h}x{d} f{format} m{mips}{}{}={}M(never={} idle={})",
                g[0],
                if samples > 1 { format!(" s{samples}") } else { String::new() },
                if render { "" } else { " uav" },
                g[1] / MIB,
                g[2],
                g[3]
            )
        })
        .collect();
    let rest = groups.iter().skip(SHAPES).fold([0u64; 2], |a, (_, g)| [a[0] + g[0], a[1] + g[1]]);
    if rest[0] > 0 {
        text.push(format!("others {}={}M", rest[0], rest[1] / MIB));
    }
    text.join(" ")
}

/// The `memory:` line's text.
fn line(m: &MemoryStatsArgs, t: &Textures, evicted: (u64, u64), returned: (u64, u64), budget: Option<u64>) -> String {
    let mb = |bytes: u64| bytes / MIB;
    let private = m.th_bytes + m.rh_bytes + m.stex_bytes;
    let shared = m.wrap_bytes + m.bh_bytes + m.sbuf_bytes;
    format!(
        "memory: footprint_mb={} gpu_private_mb={} (texture_heaps={}/{} used={} target_heaps={}/{} used={} loose_textures={}/{}) \
         gpu_shared_mb={} (wrapped={}/{} buffer_heaps={}/{} used={} buffers={}/{}) device_mb={} \
         textures={} (targets={}/{} never_rendered={}/{} live={}/{} unused={}/{}) evicted={}/{} returned={}/{} budget_mb={}",
        mb(m.footprint),
        mb(private),
        m.th_cnt,
        mb(m.th_bytes),
        mb(m.th_used),
        m.rh_cnt,
        mb(m.rh_bytes),
        mb(m.rh_used),
        m.stex_cnt,
        mb(m.stex_bytes),
        mb(shared),
        m.wrap_cnt,
        mb(m.wrap_bytes),
        m.bh_cnt,
        mb(m.bh_bytes),
        mb(m.bh_used),
        m.sbuf_cnt,
        mb(m.sbuf_bytes),
        mb(m.device),
        t.targets.0 + t.live.0 + t.unused.0,
        t.targets.0,
        mb(t.targets.1),
        t.targets_never_rendered.0,
        mb(t.targets_never_rendered.1),
        t.live.0,
        mb(t.live.1),
        t.unused.0,
        mb(t.unused.1),
        evicted.0,
        mb(evicted.1),
        returned.0,
        mb(returned.1),
        budget.map_or(0, mb),
    )
}

/// At a present: logs the `memory:` line if [`EVERY`] has passed since the
/// last (the first comes [`EVERY`] after the first present).
pub(crate) fn report(m: &super::Metal) {
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    let now = Instant::now();
    {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        match *last {
            Some(at) if now.duration_since(at) < EVERY => return,
            Some(_) => *last = Some(now),
            None => {
                *last = Some(now);
                return;
            }
        }
    }
    let load = |sums: &(AtomicU64, AtomicU64)| (sums.0.load(Ordering::Relaxed), sums.1.load(Ordering::Relaxed));
    tracing::info!(
        "{}",
        line(&m.memory_stats(), &super::texture::counts(), load(&EVICTED), load(&RETURNED), texture_budget())
    );
    // `MACBOX_TEX_SPARSE=1`: their placement heaps are in the footprint but
    // in none of the line's pools above.
    let sparse = super::texture::sparse_stats_text();
    if sparse != "sparse=none" {
        tracing::info!("metal: sparse textures (heaps counted in footprint_mb only): {sparse}");
    }
    if super::texture::targets_in_title() {
        let [placed, not_placed] = super::texture::placed_counts();
        let live = super::texture::placed_live();
        tracing::info!(
            "metal: render targets over title memory: live={}/{}M made: placed={}/{}M not_placed={}/{}M",
            live.0,
            live.1 / MIB,
            placed.0,
            placed.1 / MIB,
            not_placed.0,
            not_placed.1 / MIB
        );
    }
    if super::queue::stats_timing_on() {
        tracing::info!("metal targets: {}", targets_text(&super::texture::target_rows()));
        let [unused, live] = super::texture::unmapped_copies();
        tracing::info!(
            "metal copies: source unmapped: unused={}/{}M live={}/{}M",
            unused.0,
            unused.1 / MIB,
            live.0,
            live.1 / MIB
        );
    }
}

/// Whether the bridge makes private textures on their own rather than in
/// shared heaps, for a value of `MACBOX_TIGHT_HEAPS`: the same reading as
/// `tight_heaps_for` in tools/macos/metal-bridge.sh (the default, and any
/// value but `0`). The bridge decides; this says what the report's
/// `texture_heaps` and `loose_textures` columns will show.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn tight_heaps_for(value: Option<&str>) -> bool {
    value != Some("0")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Without a budget the marks are the ones the cache always had: the
    /// two consoles on a 48 GiB working set, and with none known.
    #[test]
    fn marks_without_a_budget_are_sized_from_the_console_and_the_gpu() {
        let ws = 48 * GIB;
        assert_eq!(
            marks(14 * GIB, ws, None),
            Marks { unused_high: 3 * GIB, unused_low: 3 * GIB / 2, total_high: 10 * GIB, hard_high: 12 * GIB }
        );
        assert_eq!(
            marks(8 * GIB, ws, None),
            Marks { unused_high: 2 * GIB, unused_low: GIB, total_high: 6 * GIB, hard_high: 8 * GIB }
        );
        // A small GPU bounds them; none known leaves the console's.
        assert_eq!(
            marks(14 * GIB, 8 * GIB, None),
            Marks { unused_high: GIB, unused_low: GIB / 2, total_high: 4 * GIB, hard_high: 4 * GIB }
        );
        assert_eq!(
            marks(8 * GIB, 0, None),
            Marks { unused_high: 2 * GIB, unused_low: GIB, total_high: 6 * GIB, hard_high: 8 * GIB }
        );
    }

    #[test]
    fn a_budget_sets_every_mark() {
        assert_eq!(
            marks(14 * GIB, 48 * GIB, Some(4 * GIB)),
            Marks { unused_high: GIB / 2, unused_low: GIB / 4, total_high: 4 * GIB, hard_high: 4 * GIB + GIB / 2 }
        );
        assert_eq!(budget_rule(Some("4096")), Some(4 * GIB));
        assert_eq!(budget_rule(Some(" 256 ")), Some(256 * MIB));
        for none in [None, Some(""), Some("0"), Some("255"), Some("65537"), Some("4g"), Some("-1")] {
            assert_eq!(budget_rule(none), None, "{none:?}");
        }
    }

    /// A copy made again soon after its eviction counts as returned, once.
    #[test]
    fn a_copy_made_again_after_its_eviction_counts_as_returned() {
        let key = (0x7654_0000_usize, 0xfeed_u64);
        let (evicted, returned) = (EVICTED.0.load(Ordering::Relaxed), RETURNED.1.load(Ordering::Relaxed));
        note_made(key, 100);
        assert_eq!(RETURNED.1.load(Ordering::Relaxed), returned, "never evicted");
        note_evicted(key, 100);
        assert!(EVICTED.0.load(Ordering::Relaxed) > evicted);
        note_made(key, 100);
        assert_eq!(RETURNED.1.load(Ordering::Relaxed), returned + 100);
        note_made(key, 100);
        assert_eq!(RETURNED.1.load(Ordering::Relaxed), returned + 100);
    }

    /// With the bridge on the paths (tools/macos/test-metal.sh): the
    /// library answers its counters, and a private texture shows in them.
    #[test]
    fn the_library_counts_what_it_allocates() {
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED the_library_counts_what_it_allocates: no Metal bridge (MACBOX_METAL_DLL, WINEDLLPATH)");
            return;
        };
        let before = m.memory_stats();
        assert!(before.footprint > 0 && before.device > 0, "{before:?}");
        let made = m
            .texture(crate::metal::TextureArgs {
                kind: crate::metal::texture::kind::TWO,
                format: 70, // RGBA8Unorm
                width: 1024,
                height: 1024,
                depth: 1,
                layers: 1,
                levels: 1,
                samples: 1,
                usage: 1,
                storage: 2,
                ..Default::default()
            })
            .expect("a private texture");
        let after = m.memory_stats();
        if tight_heaps_for(std::env::var("MACBOX_TIGHT_HEAPS").ok().as_deref()) {
            // The default: on its own, at its size (4 MiB and Metal's
            // rounding), in no heap.
            assert_eq!((after.th_cnt, after.th_bytes), (0, 0), "{after:?}");
            assert!(after.stex_cnt > before.stex_cnt, "{before:?} {after:?}");
            assert!(after.stex_bytes >= before.stex_bytes + 4 * MIB, "{before:?} {after:?}");
            assert!(after.stex_bytes < before.stex_bytes + 8 * MIB, "{before:?} {after:?}");
        } else {
            // `MACBOX_TIGHT_HEAPS=0`: in a shared 32 MiB heap.
            assert!(after.th_cnt >= 1 && after.th_bytes >= 32 * MIB, "{after:?}");
            assert!(after.th_used >= before.th_used + 4 * MIB, "{before:?} {after:?}");
            assert!(after.th_used <= after.th_bytes, "{after:?}");
        }
        m.release(made.handle);
    }

    /// The bridge's reading of `MACBOX_TIGHT_HEAPS` (`tight_heaps_for` in
    /// tools/macos/metal-bridge.sh): on unless the value is exactly `0`.
    #[test]
    fn tight_heaps_are_the_default_and_zero_alone_restores_shared_heaps() {
        assert!(tight_heaps_for(None));
        assert!(tight_heaps_for(Some("1")));
        assert!(tight_heaps_for(Some("")));
        assert!(tight_heaps_for(Some("00")));
        assert!(tight_heaps_for(Some("off")));
        assert!(!tight_heaps_for(Some("0")));
    }

    #[test]
    fn targets_are_grouped_by_shape_largest_first() {
        let row = |size: (u32, u32, u32), render: bool, idle_frames: Option<u64>| TargetRow {
            format: 115,
            size,
            mips: 1,
            samples: 1,
            render,
            bytes: u64::from(size.0) * u64::from(size.1) * u64::from(size.2) * 4,
            idle_frames,
        };
        let rows = [
            row((1024, 1024, 1), true, Some(0)),
            row((4096, 4096, 1), true, None),
            row((4096, 4096, 1), true, Some(IDLE_FRAMES)),
            row((4096, 4096, 1), true, Some(3)),
            row((512, 512, 6), false, None),
        ];
        assert_eq!(
            targets_text(&rows),
            "3x4096x4096x1 f115 m1=192M(never=1 idle=1) 1x512x512x6 f115 m1 uav=6M(never=1 idle=0) \
             1x1024x1024x1 f115 m1=4M(never=0 idle=0)"
        );
        assert_eq!(targets_text(&[]), "");
    }

    #[test]
    fn the_memory_line_gives_megabytes_by_pool() {
        let m = MemoryStatsArgs {
            footprint: 21000 * MIB,
            device: 17000 * MIB,
            wrap_cnt: 37,
            wrap_bytes: 5000 * MIB,
            th_cnt: 280,
            th_bytes: 8960 * MIB,
            th_used: 7000 * MIB,
            rh_cnt: 40,
            rh_bytes: 2560 * MIB,
            rh_used: 2300 * MIB,
            bh_cnt: 2,
            bh_bytes: 512 * MIB,
            bh_used: 300 * MIB,
            stex_cnt: 8,
            stex_bytes: 3 * MIB,
            sbuf_cnt: 3,
            sbuf_bytes: 7000 * MIB,
        };
        let t = Textures {
            targets: (1000, 2000 * MIB),
            targets_never_rendered: (300, 700 * MIB),
            live: (20000, 5000 * MIB),
            unused: (9000, 1500 * MIB),
        };
        assert_eq!(
            line(&m, &t, (12, 40 * MIB), (1, 2 * MIB), Some(4096 * MIB)),
            "memory: footprint_mb=21000 gpu_private_mb=11523 (texture_heaps=280/8960 used=7000 target_heaps=40/2560 used=2300 loose_textures=8/3) \
             gpu_shared_mb=12512 (wrapped=37/5000 buffer_heaps=2/512 used=300 buffers=3/7000) device_mb=17000 \
             textures=30000 (targets=1000/2000 never_rendered=300/700 live=20000/5000 unused=9000/1500) evicted=12/40 returned=1/2 budget_mb=4096"
        );
    }

    /// With the bridge (tools/macos/test-metal.sh) and
    /// `MACBOX_METAL_LAZY_CPU_WRAPS=1`: CPU-only memory is not wrapped (nor
    /// wired) when committed, and a lookup in it wraps the whole commit and
    /// gives its GPU address. Without the switch it is wrapped at once.
    #[test]
    fn cpu_only_memory_is_wrapped_at_its_first_lookup() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        let Some(_m) = crate::metal::metal() else {
            println!("SKIPPED cpu_only_memory_is_wrapped_at_its_first_lookup: no Metal bridge (MACBOX_METAL_DLL, WINEDLLPATH)");
            return;
        };
        let len = 4 * MIB as usize;
        // SAFETY: a fresh allocation of ours, freed below.
        let at = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(at, 0);
        crate::metal::memory::defer_wrap(at, len);
        let lazy = crate::metal::memory::lazy_cpu_wraps();
        assert_eq!(crate::metal::memory::range_unwrapped(at, at + len), lazy, "deferred only with the switch");
        let promoted = crate::metal::memory::deferred_counts().2;
        let place = crate::metal::memory::translate((at + 4000) as u64, 16).expect("a lookup wraps the commit");
        assert!(place.gpu != 0 && place.left >= 16, "{place:?}");
        assert!(!crate::metal::memory::range_unwrapped(at, at + len), "wrapped whole");
        if lazy {
            assert!(crate::metal::memory::deferred_counts().2 > promoted);
        }
        crate::metal::memory::unwrap(at, len);
        // SAFETY: ours, unwrapped.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }
}
