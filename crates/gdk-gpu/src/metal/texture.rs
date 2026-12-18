//! mac: title textures as Metal textures (`MACBOX_GPU=metal`).
//!
//! One Metal texture per texture memory (`crate::resource::memory_key`), as
//! the D3D12 path has one host texture per memory: title textures at the
//! same memory with the same shape share it, each viewing it in its own
//! format. Render targets, depth targets and textures shaders write live
//! on the GPU only. What the title writes into a texture's memory itself
//! (streamed pages, glyph atlases) is detiled from its console layout into
//! staging memory of ours, wrapped for the GPU, and copied in by a blit:
//! at first use, and again when the memory changed ([`MetalTexture::refresh`],
//! looked at once a frame): as the write watch says (`crate::watch`, as the
//! D3D12 path's staging asks it), which costs nothing while nobody writes,
//! else, for memory it does not track, as a sampled checksum says.
//!
//! shortcut: textures are kept for the run; a change the sampled checksum
//! misses (untracked memory) is not uploaded.

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use rayon::prelude::*;

use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};

use super::format::{self, mtl};
use super::{Handle, Object, Stream, TextureArgs, ViewArgs};
use crate::object::This;
use crate::resource::{MemoryKey, ResourceDesc};

/// `D3D12_RESOURCE_FLAGS` the texture's uses come from.
const RENDER_TARGET: u32 = 1;
const DEPTH_FLAG: u32 = 2;
const UNORDERED: u32 = 4;

/// D3D12 resource dimensions.
const TEXTURE_1D: u32 = 2;
const TEXTURE_2D: u32 = 3;
const TEXTURE_3D: u32 = 4;

/// `MTLTextureType` values.
#[allow(dead_code)]
pub(crate) mod kind {
    pub(crate) const ONE: u64 = 0;
    pub(crate) const ONE_ARRAY: u64 = 1;
    pub(crate) const TWO: u64 = 2;
    pub(crate) const TWO_ARRAY: u64 = 3;
    pub(crate) const TWO_MULTISAMPLE: u64 = 4;
    pub(crate) const CUBE: u64 = 5;
    pub(crate) const CUBE_ARRAY: u64 = 6;
    pub(crate) const THREE: u64 = 7;
    pub(crate) const TWO_MULTISAMPLE_ARRAY: u64 = 8;
}

/// A view's place in its texture: format, `MTLTextureType`, first level,
/// levels, first slice, slices, and packed `ViewArgs.swizzle` (0: identity).
pub(crate) type ViewKey = (u64, u64, u32, u32, u32, u32, u64);

/// Which side of a depth/stencil texture and its compute twin is newer.
pub(crate) const BOTH: u8 = 0;
pub(crate) const DEPTH: u8 = 1;
pub(crate) const TWIN: u8 = 2;

/// Compute-writable colour planes for a depth/stencil texture that shaders
/// write via UAV (matching `crate::twin` on D3D12): plane 0 holds 16-bit or
/// 32-bit raw depth bits (`R16_UINT` / `R32_UINT`), and plane 1 (when stencil
/// is present) holds 8-bit stencil (`R8_UINT`).
pub(crate) struct DepthTwin {
    pub(crate) planes: Vec<Arc<MetalTexture>>,
    pub(crate) is_u16: bool,
    pub(crate) newer: AtomicU8,
}

/// A title texture memory on Metal.
pub(crate) struct MetalTexture {
    pub(crate) handle: Handle,
    pub(crate) resource_id: u64,
    pub(crate) format: u64,
    pub(crate) console_format: u32,
    pub(crate) kind: u64,
    pub(crate) width: u32,
    pub(crate) height: u32,
    /// Depth of a 3D texture, else array slices.
    pub(crate) depth_or_layers: u32,
    pub(crate) mips: u32,
    /// mac: made over the title's own memory (`MACBOX_TARGETS_IN_TITLE`):
    /// Metal's bytes are in that memory, so nothing copies into it.
    pub(crate) placed: bool,
    /// mac: a no-copy buffer over the title memory a placed texture is made
    /// over, when that memory is pages of more than one run (0: none).
    place_buf: Handle,
    pub(crate) samples: u32,
    /// Made sparse (`MACBOX_TEX_SPARSE`): a subresource has memory only
    /// once something was written into it, and reads zero until then.
    pub(crate) sparse: bool,
    /// The GPU writes it (render target, depth, unordered access): never
    /// uploaded from title memory.
    pub(crate) target: bool,
    /// Set if an aliased resource later uses this texture as a GPU target/UAV.
    gpu_written: AtomicBool,
    /// Its `MTLTextureUsage`: render targets and shader writes need theirs.
    pub(crate) usage: u64,
    pub(crate) memory: usize,
    layout: Option<gdk_formats::texture::Layout>,
    /// Per-subresource byte spans `(start, end)` in tiled memory (`slice * mips + mip`).
    spans: Vec<(usize, usize)>,
    /// Per-subresource content hash last uploaded (0: never, 1: all zeros) and
    /// 64 KiB page numbers known unmapped from `take_split`.
    state: Mutex<RefreshState>,
    /// Frame of the last change check, and the checksum of the memory last
    /// uploaded (0: not yet).
    checked: AtomicU64,
    sum: AtomicU64,
    uploading: AtomicBool,
    /// In [`VIEWED`], and how many live descriptor-heap slots currently name it.
    listed: AtomicBool,
    live_slots: AtomicUsize,
    /// Last frame this texture was looked up or bound (`evict_unused` LRU).
    last_used: AtomicU64,
    /// Estimated GPU memory footprint in bytes (for cache budgeting).
    est_bytes: u64,
    /// The write watch on its memory, attached lazily while viewed (detached
    /// when `live_slots == 0` or `gpu_written` so dead textures leave `GUARDS`).
    tracked: Mutex<Option<crate::watch::Tracked>>,
    /// `0` = unattached, `1` = attached to write watch, `2` = untracked memory.
    tracked_state: AtomicU8,
    /// Dense dirty bit in `crate::watch` (`u32::MAX` if none).
    tracked_bit: AtomicU32,
    /// An upload was tried (made, or failed: not tried again until the
    /// memory changes).
    tried: AtomicBool,
    /// Lowest mip level viewed by any SRV (or 0 once copied/default-viewed;
    /// `u8::MAX` before any view). Mips finer than this are skipped until viewed.
    min_viewed_mip: AtomicU8,
    /// Set when a new SRV lowers `min_viewed_mip` after initial upload so the
    /// newly exposed finer mips upload without waiting for a memory write.
    needs_mip_upload: AtomicBool,
    views: RwLock<HashMap<ViewKey, Object>>,
    /// Compute-writable twin for depth/stencil textures written through UAVs.
    twin: OnceLock<Option<DepthTwin>>,
    /// The frame the GPU last wrote it in, as a target or a copy's
    /// destination (`u64::MAX`: never).
    pub(crate) written: AtomicU64,
    /// Set once removed from `TEXTURES` (evicted, forgotten, or replaced by a
    /// remade texture) so cached descriptor entries never hand out stale handles.
    evicted: AtomicBool,
}

#[derive(Default)]
struct RefreshState {
    hashes: Vec<u64>,
    /// Per-64 KiB page content hash within `[memory, memory + len)` (0: unknown,
    /// 1: all zeros / unmapped, >= 4: non-zero `hash_bytes`).
    page_hashes: Vec<u64>,
    unmapped: BTreeSet<usize>,
    /// Local (sparse textures): per subresource, whether non-zero texels were
    /// uploaded since it last went back to zeros (so it has memory).
    live: Vec<bool>,
}

// SAFETY: the texture's memory address is only read; the handles are
// retained Metal objects.
unsafe impl Send for MetalTexture {}
// SAFETY: as above.
unsafe impl Sync for MetalTexture {}

impl Drop for MetalTexture {
    fn drop(&mut self) {
        if let Ok(mut views) = self.views.write() {
            for (_, v) in views.drain() {
                if v.handle != 0 {
                    super::memory::bury(v.handle);
                }
            }
        }
        if self.handle != 0 {
            super::memory::bury(self.handle);
        }
        if self.place_buf != 0 {
            super::memory::bury(self.place_buf);
        }
    }
}

/// Textures by memory key and, for compressed ones, the format class: the
/// title reads one memory in block formats Metal makes no views between.
/// Sharded by 64 KiB base address so parallel heap-sync workers avoid
/// bouncing a single `RwLock` cache line.
const TEXTURE_SHARDS: usize = 64;
type TextureShardMap = HashMap<(MemoryKey, u64), Arc<MetalTexture>>;
static TEXTURES: [RwLock<Option<TextureShardMap>>; TEXTURE_SHARDS] = [const { RwLock::new(None) }; TEXTURE_SHARDS];
/// Secondary index from base memory address to `TEXTURES` keys for O(1) eviction.
static BY_MEMORY: Mutex<Option<HashMap<usize, Vec<(MemoryKey, u64)>>>> = Mutex::new(None);

#[inline]
fn texture_shard(memory: usize) -> &'static RwLock<Option<TextureShardMap>> {
    &TEXTURES[(memory >> 16) & (TEXTURE_SHARDS - 1)]
}

/// Evicts non-target `MetalTexture`s at `memory` from `TEXTURES` when no live
/// title `Resource` or placed texture remains at that address. Any live
/// descriptor heap slot or in-flight command buffer keeps its `Arc<MetalTexture>`
/// alive until overwritten or finished, and `Drop` defers Metal handle release
/// via `memory::bury`.
pub(crate) fn forget_at(memory: u64) {
    let keys = {
        let mut by = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
        by.as_mut().and_then(|m| m.remove(&(memory as usize)))
    };
    let Some(keys) = keys else {
        return;
    };
    let mut kept = Vec::new();
    let mut evicted = Vec::new();
    {
        let mut map = texture_shard(memory as usize).write().unwrap_or_else(|e| e.into_inner());
        if let Some(m) = map.as_mut() {
            for k in keys {
                if m.get(&k).is_some_and(|t| t.target) {
                    kept.push(k);
                } else if let Some(t) = m.remove(&k) {
                    t.evicted.store(true, Ordering::Release);
                    evicted.push(t);
                }
            }
        }
    }
    if !kept.is_empty() {
        let mut by = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
        by.get_or_insert_with(HashMap::new).entry(memory as usize).or_default().extend(kept);
    }
    drop(evicted);
}

/// mac: `MACBOX_METAL_EVICT_CLOCK=1` (off by default): [`evict_unused`]
/// also runs by the clock. Its pass comes every 30 presented frames and a
/// texture is cold 60 or 300 presented frames after its last use: a second,
/// and 2 or 10 seconds, at the 30 frames a second those were chosen for.
/// When the title presents a frame a second (streaming a new area in), the
/// pass comes every half minute and nothing is cold for one to five
/// minutes, so unused textures pile up past the cache's marks just when
/// memory is shortest. With the switch a pass also comes once a second, and
/// a texture's age is the 30 Hz ticks since the frame of its last use was
/// presented where that is more than the frames since. What is evicted is
/// unchanged (textures no heap slot names); evicted sooner, one named again
/// soon after is made and uploaded again.
pub(crate) fn evict_clock() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("MACBOX_METAL_EVICT_CLOCK");
        if on {
            tracing::info!(
                "MACBOX_METAL_EVICT_CLOCK=1: unused textures are evicted by the clock too (a pass a second, ages in 30 Hz ticks), not by presented frames alone"
            );
        }
        on
    })
}

/// Whether eviction goes by the clock too: asked for by [`evict_clock`], or
/// by a budget (`MACBOX_METAL_TEXTURE_BUDGET_MB`), which would not hold
/// while frames come slowly otherwise.
fn evict_by_clock() -> bool {
    evict_clock() || super::ram::texture_budget().is_some()
}

/// A 30 Hz frame in milliseconds: the tick [`evict_clock`] ages by.
const CLOCK_TICK_MS: u64 = 33;
/// Milliseconds between [`evict_clock`]'s passes.
const CLOCK_PASS_MS: u64 = 1000;
/// Presents whose times are kept. A frame further back is older in frames
/// alone than any age asked for.
const CLOCK_FRAMES: usize = 1024;
/// By frame number modulo [`CLOCK_FRAMES`]: the frame's low 32 bits and the
/// milliseconds (low 32 bits) at its present; all ones: none.
static CLOCK_PRESENTS: [AtomicU64; CLOCK_FRAMES] = [const { AtomicU64::new(u64::MAX) }; CLOCK_FRAMES];
static CLOCK_LAST_PASS_MS: AtomicU64 = AtomicU64::new(0);

fn clock_ms() -> u64 {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

fn clock_note(presents: &[AtomicU64], frame: u64, now_ms: u64) {
    presents[frame as usize % presents.len()].store((frame & 0xffff_ffff) << 32 | (now_ms & 0xffff_ffff), Ordering::Relaxed);
}

/// The milliseconds since `frame` was presented, if its present is kept.
fn clock_since(presents: &[AtomicU64], frame: u64, now_ms: u64) -> Option<u64> {
    let kept = presents[frame as usize % presents.len()].load(Ordering::Relaxed);
    (kept != u64::MAX && kept >> 32 == frame & 0xffff_ffff)
        .then(|| u64::from((now_ms as u32).wrapping_sub(kept as u32)))
}

/// A texture's age in frames at frame `frame`: the presented frames since
/// its last use, or with the clock (`since_ms`: the time since that frame's
/// present) the 30 Hz ticks since, where that is more. Never less than the
/// frames: the clock only makes a texture older.
fn evict_age(frame: u64, last_used: u64, since_ms: Option<u64>) -> u64 {
    let frames = frame.saturating_sub(last_used);
    since_ms.map_or(frames, |ms| frames.max(ms / CLOCK_TICK_MS))
}

/// At the present of frame `frame`, with [`evict_clock`]: notes its time,
/// and says whether a pass of [`evict_unused`] is due by the clock.
pub(crate) fn evict_clock_due(frame: u64) -> bool {
    if !evict_by_clock() {
        return false;
    }
    let now = clock_ms();
    clock_note(&CLOCK_PRESENTS, frame, now);
    let last = CLOCK_LAST_PASS_MS.load(Ordering::Relaxed);
    now.saturating_sub(last) >= CLOCK_PASS_MS
        && CLOCK_LAST_PASS_MS.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_ok()
}

/// Evicts cold, unreferenced non-target `MetalTexture`s (`live_slots == 0`) from
/// `TEXTURES`, releasing their backing slots in `tex_heaps` back to Metal.
pub(crate) fn evict_unused(frame: u64) {
    // mac: ages by the clock too (`MACBOX_METAL_EVICT_CLOCK`).
    let clock_now = evict_by_clock().then(clock_ms);
    let age = |last_used: u64| {
        evict_age(frame, last_used, clock_now.and_then(|now| clock_since(&CLOCK_PRESENTS, last_used, now)))
    };
    // The cache's marks: sized from the emulated console's memory and the
    // host GPU's recommended working set, or from a budget
    // (`super::ram::marks`).
    let console_ram: u64 = match crate::console::current() {
        crate::console::Console::SeriesX => 14 << 30,
        crate::console::Console::SeriesS => 8 << 30,
    };
    let super::ram::Marks { unused_high, unused_low, total_high, hard_high } =
        super::ram::marks(console_ram, super::working_set(), super::ram::texture_budget());
    let (live_b, unused_b, mut cands) = {
        let (mut lb, mut ub) = (0u64, 0u64);
        for shard in &TEXTURES {
            let map = shard.read().unwrap_or_else(|e| e.into_inner());
            let Some(m) = map.as_ref() else { continue };
            for t in m.values() {
                if t.target {
                    continue;
                }
                if t.live_slots.load(Ordering::Acquire) > 0 {
                    lb += t.est_bytes;
                } else {
                    ub += t.est_bytes;
                }
            }
        }
        note_budget_short(lb, total_high);
        let unused_floor = if lb + ub > hard_high { 0 } else { (unused_low / 2).min(256 << 20) };
        if ub <= unused_floor || (ub <= unused_high && lb + ub <= total_high) {
            return;
        }
        let min_age: u64 = if lb + ub > total_high { 60 } else { 300 };
        let mut cands: Vec<(u64, (MemoryKey, u64), usize, u64)> = Vec::new();
        for shard in &TEXTURES {
            let map = shard.read().unwrap_or_else(|e| e.into_inner());
            let Some(m) = map.as_ref() else { continue };
            for (&k, t) in m {
                if t.target || t.live_slots.load(Ordering::Acquire) > 0 {
                    continue;
                }
                let lu = t.last_used.load(Ordering::Relaxed);
                if age(lu) >= min_age {
                    cands.push((lu, k, t.memory, t.est_bytes));
                }
            }
        }
        (lb, ub, cands)
    };
    let over_hard = live_b + unused_b > hard_high;
    let unused_floor = if over_hard { 0 } else { (unused_low / 2).min(256 << 20) };
    let min_age: u64 = if live_b + unused_b > total_high { 60 } else { 300 };
    // Spread normal LRU trimming across calls so releasing thousands of cold
    // Metal textures never stalls a gameplay frame; allow full drain above hard_high.
    let max_evict = if over_hard { usize::MAX } else { 256 };
    if !cands.is_empty() {
        cands.sort_unstable_by_key(|&(lu, _, _, _)| lu);
        let mut rem_unused = unused_b;
        let mut evicted = Vec::new();
        let mut by_remove: Vec<(usize, (MemoryKey, u64))> = Vec::new();
        let mut to_evict: Vec<(usize, (MemoryKey, u64), usize)> = Vec::new();
        for (_, k, mem, sz) in cands {
            if to_evict.len() >= max_evict
                || rem_unused <= unused_floor
                || (rem_unused <= unused_low && live_b + rem_unused <= total_high)
            {
                break;
            }
            rem_unused = rem_unused.saturating_sub(sz);
            to_evict.push(((mem >> 16) & (TEXTURE_SHARDS - 1), k, mem));
        }
        to_evict.sort_unstable_by_key(|&(s, _, _)| s);
        let mut i = 0;
        while i < to_evict.len() {
            let s = to_evict[i].0;
            let mut j = i + 1;
            while j < to_evict.len() && to_evict[j].0 == s {
                j += 1;
            }
            let mut map = TEXTURES[s].write().unwrap_or_else(|e| e.into_inner());
            if let Some(m) = map.as_mut() {
                for &(_, k, mem) in &to_evict[i..j] {
                    let ok = m.get(&k).is_some_and(|t| {
                        !t.target
                            && t.live_slots.load(Ordering::Acquire) == 0
                            && age(t.last_used.load(Ordering::Relaxed)) >= min_age
                    });
                    if ok && let Some(t) = m.remove(&k) {
                        t.evicted.store(true, Ordering::Release);
                        super::ram::note_evicted(ram_key(mem, &k), t.est_bytes);
                        by_remove.push((mem, k));
                        evicted.push(t);
                    }
                }
            }
            i = j;
        }
        if !by_remove.is_empty() {
            let mut by = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(bm) = by.as_mut() {
                for (mem, k) in by_remove {
                    if let Some(v) = bm.get_mut(&mem) {
                        v.retain(|x| *x != k);
                        if v.is_empty() {
                            bm.remove(&mem);
                        }
                    }
                }
            }
        }
        drop(evicted);
    }
}

/// Says once, with a budget (`MACBOX_METAL_TEXTURE_BUDGET_MB`), when the
/// copies a descriptor heap slot names (`live`, `live_b` bytes) alone are
/// past it (`total_high`): those are never evicted, so the budget cannot hold
/// and every pass evicts all the unused copies it may instead.
fn note_budget_short(live_b: u64, total_high: u64) {
    static SAID: AtomicBool = AtomicBool::new(false);
    if live_b > total_high && super::ram::texture_budget().is_some() && !SAID.swap(true, Ordering::Relaxed) {
        tracing::warn!(
            live_mb = live_b >> 20,
            budget_mb = total_high >> 20,
            "MACBOX_METAL_TEXTURE_BUDGET_MB cannot hold: copies a descriptor heap slot names are never evicted and alone exceed it; unused copies are evicted early instead (uploaded again when named, see the memory line's returned=)"
        );
    }
}

/// A texture's key as `super::ram` remembers evictions: its memory and a
/// hash of the whole key.
fn ram_key(memory: usize, key: &(MemoryKey, u64)) -> (usize, u64) {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    key.hash(&mut hasher);
    (memory, hasher.finish())
}

/// The textures by what holds them, for the `memory:` line.
pub(crate) fn counts() -> super::ram::Textures {
    let mut all = super::ram::Textures::default();
    for shard in &TEXTURES {
        let map = shard.read().unwrap_or_else(|e| e.into_inner());
        let Some(m) = map.as_ref() else { continue };
        for t in m.values() {
            if t.target && t.written.load(Ordering::Relaxed) == u64::MAX {
                all.targets_never_rendered.0 += 1;
                all.targets_never_rendered.1 += t.est_bytes;
            }
            let sum = if t.target {
                &mut all.targets
            } else if t.live_slots.load(Ordering::Relaxed) > 0 {
                &mut all.live
            } else {
                &mut all.unused
            };
            sum.0 += 1;
            sum.1 += t.est_bytes;
        }
    }
    all
}

/// For `super::ram`'s `metal copies` line (with `MACBOX_METAL_STATS`): the
/// copies none of whose source memory is wrapped any longer (the title
/// unmapped it, so the copy can only come back with new bytes), as (count,
/// estimated bytes): those no heap slot names, and those one still does.
pub(crate) fn unmapped_copies() -> [(u64, u64); 2] {
    let mut copies: Vec<(usize, u64, bool)> = Vec::new();
    for shard in &TEXTURES {
        let map = shard.read().unwrap_or_else(|e| e.into_inner());
        let Some(m) = map.as_ref() else { continue };
        copies.extend(
            m.values()
                .filter(|t| !t.target)
                .map(|t| (t.memory, t.est_bytes, t.live_slots.load(Ordering::Relaxed) > 0)),
        );
    }
    // Outside the shards' locks: the wraps have their own.
    let mut sums = [(0, 0); 2];
    for (memory, bytes, live) in copies {
        if super::memory::range_unwrapped(memory, memory.saturating_add(bytes as usize)) {
            sums[usize::from(live)].0 += 1;
            sums[usize::from(live)].1 += bytes;
        }
    }
    sums
}

/// The render targets for `super::ram`'s `metal targets` line (with
/// `MACBOX_METAL_STATS`): each one's shape and when it was last rendered.
pub(crate) fn target_rows() -> Vec<super::ram::TargetRow> {
    let frame = crate::frame::current();
    let mut rows = Vec::new();
    for shard in &TEXTURES {
        let map = shard.read().unwrap_or_else(|e| e.into_inner());
        let Some(m) = map.as_ref() else { continue };
        for t in m.values().filter(|t| t.target) {
            let written = t.written.load(Ordering::Relaxed);
            rows.push(super::ram::TargetRow {
                format: t.format,
                size: (t.width, t.height, t.depth_or_layers),
                mips: t.mips,
                samples: t.samples,
                render: t.usage & 4 != 0,
                bytes: t.est_bytes,
                idle_frames: (written != u64::MAX).then(|| frame.saturating_sub(written)),
            });
        }
    }
    rows
}

/// The sparse textures' part of [`debug_stats`]: how many, their
/// size as ordinary textures, tiles mapped, placement heaps, and the bytes
/// saved (ordinary size minus heaps).
pub(super) fn sparse_stats_text() -> String {
    let Some(m) = super::metal() else { return String::from("sparse=none") };
    let s = m.sparse_stats();
    if s.available == 0 || s.textures + s.heaps == 0 {
        return String::from("sparse=none");
    }
    format!(
        "sparse={}(dense={}M mapped={}M heaps={}/{}M saved={}M maps={} unmaps={} fills={} released={} fallback={})",
        s.textures,
        s.dense_bytes >> 20,
        s.mapped_bytes >> 20,
        s.heaps,
        s.heap_bytes >> 20,
        (s.dense_bytes as i64 - s.heap_bytes as i64) >> 20,
        s.maps,
        s.unmaps,
        s.zero_fills,
        s.released,
        s.fallbacks
    )
}

/// Live copies that start at the same memory as another: `tex_dup=<starts
/// with more than one copy>(<bytes beyond the largest copy of each>M
/// same=<of those, copies of the very shape of another, so in another
/// pixel format alone>M)`. Sorts `live`.
fn dup_text(live: &mut [(usize, u64, (u64, u32, u32, u32, u32))]) -> String {
    live.sort_unstable_by_key(|&(memory, bytes, shape)| (memory, shape, std::cmp::Reverse(bytes)));
    let (mut starts, mut extra, mut same) = (0u64, 0u64, 0u64);
    for group in live.chunk_by(|a, b| a.0 == b.0) {
        if group.len() < 2 {
            continue;
        }
        starts += 1;
        let largest = group.iter().map(|g| g.1).max().unwrap_or(0);
        extra += group.iter().map(|g| g.1).sum::<u64>() - largest;
        same += group.chunk_by(|a, b| a.2 == b.2).map(|s| s.iter().skip(1).map(|g| g.1).sum::<u64>()).sum::<u64>();
    }
    format!("tex_dup={starts}({}M same={}M)", extra >> 20, same >> 20)
}

/// Diagnostic breakdown of `TEXTURES` (called only when `MACBOX_METAL_STATS` is set).
pub(crate) fn debug_stats() -> String {
    let (mut t_cnt, mut t_b) = (0u64, 0u64);
    let (mut l_cnt, mut l_b) = (0u64, 0u64);
    let (mut u_cnt, mut u_b) = (0u64, 0u64);
    let (mut z_cnt, mut z_b) = (0u64, 0u64);
    let (mut mm_cnt, mut mm_full, mut mm_need) = (0u64, 0u64, 0u64);
    let (mut un_cnt, mut un_b) = (0u64, 0u64);
    let (mut uploaded_b, mut h0_b, mut unmap_b, mut zero_sub_b, mut unwrapped_z_b, mut trim_save_b) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    let mut live_ranges: Vec<(usize, usize)> = Vec::new();
    // Live copies by start: (memory, bytes, shape) to tell copies of the
    // same memory apart (`tex_dup`).
    let mut live_shapes: Vec<(usize, u64, (u64, u32, u32, u32, u32))> = Vec::new();
    for shard in &TEXTURES {
        let map = shard.read().unwrap_or_else(|e| e.into_inner());
        let Some(m) = map.as_ref() else { continue };
        for t in m.values() {
            if t.target {
                t_cnt += 1;
                t_b += t.est_bytes;
                continue;
            }
            let is_live = t.live_slots.load(Ordering::Relaxed) > 0;
            if is_live {
                l_cnt += 1;
                l_b += t.est_bytes;
                live_ranges.push((t.memory, t.memory.saturating_add(t.est_bytes as usize)));
                live_shapes.push((t.memory, t.est_bytes, (t.kind, t.width, t.height, t.depth_or_layers, t.mips)));
            } else {
                u_cnt += 1;
                u_b += t.est_bytes;
            }
            let tried = t.tried.load(Ordering::Relaxed);
            if !tried {
                un_cnt += 1;
                un_b += t.est_bytes;
            } else if let Ok(st) = t.state.try_lock() {
                if st.hashes.iter().all(|&h| h <= 1) {
                    z_cnt += 1;
                    z_b += t.est_bytes;
                }
                if is_live {
                    let mut first_active = u32::MAX;
                    let mips = t.mips.max(1);
                    for (sub, &(a, b)) in t.spans.iter().enumerate() {
                        let sz = b.saturating_sub(a) as u64;
                        let h = st.hashes.get(sub).copied().unwrap_or(0);
                        if h > 1 {
                            uploaded_b += sz;
                            first_active = first_active.min(sub as u32 % mips);
                        } else if h == 0 {
                            h0_b += sz;
                        } else if all_pages_unmapped(&st.unmapped, t.memory + a, t.memory + b) {
                            unmap_b += sz;
                        } else {
                            zero_sub_b += sz;
                            if super::memory::range_unwrapped(t.memory + a, t.memory + b) {
                                unwrapped_z_b += sz;
                            }
                        }
                    }
                    if first_active > 0 && first_active < mips {
                        let shift = (first_active * 2).min(30);
                        let need = (t.est_bytes >> shift).max(4096);
                        trim_save_b += t.est_bytes.saturating_sub(need);
                    }
                }
            }
            let mv = t.min_viewed_mip.load(Ordering::Relaxed);
            if mv > 0 && mv < u8::MAX && u32::from(mv) < t.mips {
                mm_cnt += 1;
                mm_full += t.est_bytes;
                let shift = (u32::from(mv) * 2).min(30);
                mm_need += (t.est_bytes >> shift).max(4096);
            }
        }
    }
    live_ranges.sort_unstable_by_key(|&(s, _)| s);
    let (mut uniq_b, mut cur_s, mut cur_e) = (0u64, 0usize, 0usize);
    for (s, e) in live_ranges {
        if s > cur_e {
            uniq_b += (cur_e - cur_s) as u64;
            cur_s = s;
            cur_e = e;
        } else {
            cur_e = cur_e.max(e);
        }
    }
    uniq_b += (cur_e - cur_s) as u64;
    let dup = dup_text(&mut live_shapes);
    let remade = REMADE.lock().unwrap_or_else(|e| e.into_inner()).len();
    format!(
        "tex_target={t_cnt}({}M) tex_live={l_cnt}({}M uniq={}M up={}M h0={}M unmap={}M zsub={}M(unwrapped={}M) trim_save={}M) tex_unused={u_cnt}({}M) tex_untried={un_cnt}({}M) tex_zero={z_cnt}({}M) tex_minmip={mm_cnt}({}M->{}M) {dup} remade={remade} {}",
        t_b >> 20, l_b >> 20, uniq_b >> 20, uploaded_b >> 20, h0_b >> 20, unmap_b >> 20, zero_sub_b >> 20, unwrapped_z_b >> 20, trim_save_b >> 20, u_b >> 20, un_b >> 20, z_b >> 20, mm_full >> 20, mm_need >> 20, sparse_stats_text()
    )
}
/// Compact entry in [`VIEWED`] carrying a cached copy of `tracked_bit` so
/// `refresh_viewed` checks `crate::watch::clean_bit` on clean textures without
/// chasing 30,000+ heap `Arc<MetalTexture>` pointers every frame.
struct ViewedEntry {
    tex: Arc<MetalTexture>,
    bit: AtomicU32,
}

/// Textures a heap views: brought up to date before the frame's first
/// submission ([`refresh_viewed`]).
static VIEWED: RwLock<Vec<ViewedEntry>> = RwLock::new(Vec::new());
/// Newly bound CPU-fed textures that have not been uploaded yet, so a mid-frame
/// `sync_heaps` uploads them before the submission that first references them.
static HAS_UNTRIED: AtomicBool = AtomicBool::new(false);
static UNTRIED: Mutex<Vec<Arc<MetalTexture>>> = Mutex::new(Vec::new());

/// Whether newly bound CPU-fed textures are waiting for their first upload.
pub(crate) fn has_untried() -> bool {
    HAS_UNTRIED.load(Ordering::Acquire)
}

/// Records that an SRV (or copy/default view, `level = 0`) views mip `level`
/// and coarser on `t`. If a previously uploaded texture gains a finer viewed
/// mip, queues it for immediate upload before the next submission.
pub(crate) fn note_viewed_mip(t: &Arc<MetalTexture>, level: u32) {
    if t.target || t.gpu_written.load(Ordering::Relaxed) {
        return;
    }
    let lvl = level.min(255) as u8;
    if t.min_viewed_mip.load(Ordering::Relaxed) <= lvl {
        return;
    }
    let prev = t.min_viewed_mip.fetch_min(lvl, Ordering::AcqRel);
    if prev != u8::MAX && lvl < prev && t.tried.load(Ordering::Acquire) {
        t.needs_mip_upload.store(true, Ordering::Release);
        t.checked.store(u64::MAX, Ordering::Relaxed);
        UNTRIED.lock().unwrap_or_else(|e| e.into_inner()).push(t.clone());
        HAS_UNTRIED.store(true, Ordering::Release);
    }
}

/// Records that a live descriptor-heap slot now views `t` (and lists `t` in
/// [`VIEWED`] once if it is CPU-fed). A copy never uploaded, or whose memory
/// was written or went unwatched since its upload (while no slot viewed it,
/// the frame's first pass passed it over), is uploaded before the next
/// submission. Whether the slot waits for an upload ([`queue_upload`]).
pub(crate) fn add_slot(t: &Arc<MetalTexture>) -> bool {
    if t.target {
        return false;
    }
    let f = crate::frame::current();
    if t.last_used.load(Ordering::Relaxed) != f {
        t.last_used.store(f, Ordering::Relaxed);
    }
    t.live_slots.fetch_add(1, Ordering::Relaxed);
    if !t.listed.load(Ordering::Relaxed) && !t.listed.swap(true, Ordering::Relaxed) {
        VIEWED
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .push(ViewedEntry { tex: t.clone(), bit: AtomicU32::new(u32::MAX) });
    }
    queue_upload(t)
}

/// Queues the upload of a CPU-fed copy never uploaded, or whose memory was
/// written or went unwatched since, for before the next submission. Whether
/// a slot viewing it now waits for an upload: that one, or that of mips a
/// view newly takes ([`note_viewed_mip`]).
pub(crate) fn queue_upload(t: &Arc<MetalTexture>) -> bool {
    if t.target || t.gpu_written.load(Ordering::Relaxed) {
        return false;
    }
    let tried = t.tried.load(Ordering::Relaxed);
    let stale = tried
        && match t.tracked_state.load(Ordering::Acquire) {
            0 => true,
            1 => {
                let bit = t.tracked_bit.load(Ordering::Relaxed);
                bit == u32::MAX || !crate::watch::clean_bit(Some(bit))
            }
            _ => false,
        };
    if stale {
        t.checked.store(u64::MAX, Ordering::Relaxed);
    }
    if stale || !tried {
        UNTRIED.lock().unwrap_or_else(|e| e.into_inner()).push(t.clone());
        HAS_UNTRIED.store(true, Ordering::Release);
    }
    stale || !tried || t.needs_mip_upload.load(Ordering::Acquire)
}

/// Records that a live descriptor-heap slot stopped viewing `t`.
pub(crate) fn remove_slot(t: &MetalTexture) {
    if !t.target {
        let f = crate::frame::current();
        if t.last_used.load(Ordering::Relaxed) != f {
            t.last_used.store(f, Ordering::Relaxed);
        }
        t.live_slots.fetch_sub(1, Ordering::Relaxed);
    }
}

struct UploadCmd {
    buf: Handle,
    offset: u64,
    row: u64,
    image: u64,
    tex: Handle,
    mip: u32,
    slice: u32,
    origin: [u32; 3],
    size: [u32; 3],
    /// The upload is all zeros over the whole subresource of a sparse
    /// texture, which then gives its memory back ([`Stream::sparse_unmap`]).
    unmap: bool,
}

/// Dirty pages/checksum taken for one texture in Phase 1 before parallel detiling.
struct DirtyWork {
    tex: Arc<MetalTexture>,
    tracked: bool,
    tried: bool,
    copy: Vec<(usize, usize)>,
    zero: Vec<(usize, usize)>,
    sum: u64,
}

/// Viewed textures of untracked memory whose checksum is taken in one
/// frame, in turn.
const CHECKS_PER_FRAME: usize = 64;
static NEXT_CHECK: AtomicU64 = AtomicU64::new(0);

static UP_SCAN_NS: AtomicU64 = AtomicU64::new(0);
static UP_DETACH_NS: AtomicU64 = AtomicU64::new(0);
static UP_DETACH_N: AtomicU64 = AtomicU64::new(0);
static UP_TRACK_NS: AtomicU64 = AtomicU64::new(0);
static UP_TRACK_N: AtomicU64 = AtomicU64::new(0);
static UP_TAKE_NS: AtomicU64 = AtomicU64::new(0);
static UP_DETILE_NS: AtomicU64 = AtomicU64::new(0);
static UP_WORK_N: AtomicU64 = AtomicU64::new(0);
static UP_FALSE_DIRTY_N: AtomicU64 = AtomicU64::new(0);
static UP_UNTRACKED_N: AtomicU64 = AtomicU64::new(0);
static UP_CMDS_N: AtomicU64 = AtomicU64::new(0);
static UP_BYTES_N: AtomicU64 = AtomicU64::new(0);

pub(crate) fn take_upload_stats(frames: f64) -> String {
    let f = frames.max(1.0);
    let scan = UP_SCAN_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / f;
    let detach = UP_DETACH_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / f;
    let detach_n = UP_DETACH_N.swap(0, Ordering::Relaxed) as f64 / f;
    let track = UP_TRACK_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / f;
    let track_n = UP_TRACK_N.swap(0, Ordering::Relaxed) as f64 / f;
    let take = UP_TAKE_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / f;
    let detile = UP_DETILE_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / f;
    let work_n = UP_WORK_N.swap(0, Ordering::Relaxed) as f64 / f;
    let false_n = UP_FALSE_DIRTY_N.swap(0, Ordering::Relaxed) as f64 / f;
    let untrk_n = UP_UNTRACKED_N.swap(0, Ordering::Relaxed) as f64 / f;
    let cmds = UP_CMDS_N.swap(0, Ordering::Relaxed) as f64 / f;
    let kib = UP_BYTES_N.swap(0, Ordering::Relaxed) as f64 / 1024.0 / f;
    format!(
        "scan={scan:.2}ms detach={detach:.2}ms({detach_n:.1}) track={track:.2}ms({track_n:.1}) take={take:.2}ms detile={detile:.2}ms work={work_n:.1}(false={false_n:.1} untrk={untrk_n:.1}) cmds={cmds:.1}({kib:.0}KiB)"
    )
}

/// Records into `stream` the uploads viewed textures need in frame `frame`:
/// every currently-bound texture never tried, every one the write watch saw
/// written, and of the rest (untracked memory) the next [`CHECKS_PER_FRAME`]
/// in turn whose checksum changed; the staging memory to keep until the GPU
/// has run it.
/// Phase 1 (single-threaded): attach trackers and take dirty pages in one
/// batched `Tracked::take_many` hold so hundreds of dirty
/// textures sharing pages do not contend on `GUARDS` one by one.
fn take_dirty_batch(frame: u64, todo: Vec<Arc<MetalTexture>>, timed: bool, record_stats: bool) -> Vec<DirtyWork> {
    let mut work: Vec<DirtyWork> = Vec::with_capacity(todo.len());
    if todo.len() >= 2 {
        struct PendingTracked {
            tex: Arc<MetalTexture>,
            memory: usize,
            len: usize,
            tried: bool,
            mip_needed: bool,
        }
        let mut pending: Vec<PendingTracked> = Vec::with_capacity(todo.len());
        let t_trk = (timed && record_stats).then(std::time::Instant::now);
        // Filter eligible textures and batch-attach write-watch trackers for all
        // newly-seen ones (`tracked_state == 0`) in one `GUARDS.write()` hold.
        let mut eligible: Vec<(Arc<MetalTexture>, usize, usize, bool, bool)> = Vec::with_capacity(todo.len());
        let mut need_track_idx: Vec<usize> = Vec::new();
        for t in todo {
            if t.target || t.gpu_written.load(Ordering::Relaxed) {
                continue;
            }
            let prev_frame = t.checked.swap(frame, Ordering::Relaxed);
            if prev_frame == frame {
                continue;
            }
            let Some(layout) = t.layout.as_ref() else { continue };
            let (memory, len) = (t.memory, layout.size as usize);
            if len == 0 {
                continue;
            }
            let slices = if layout.desc.dimension == gdk_formats::texture::Dimension::Tex3d { 1 } else { t.depth_or_layers };
            let mips = t.mips.min(layout.mips.len() as u32);
            if slices.saturating_mul(mips) == 0 {
                continue;
            }
            let tried = t.tried.load(Ordering::Relaxed);
            let mip_needed = t.needs_mip_upload.swap(false, Ordering::AcqRel);
            if t.tracked_state.load(Ordering::Acquire) == 0 {
                need_track_idx.push(eligible.len());
            }
            eligible.push((t, memory, len, tried, mip_needed));
        }
        if need_track_idx.len() >= 2 {
            let reqs: Vec<(usize, usize, bool)> = need_track_idx
                .iter()
                .map(|&idx| (eligible[idx].1, eligible[idx].2, true))
                .collect();
            let made_list = crate::watch::track_many(&reqs);
            let mut surplus: Vec<crate::watch::Tracked> = Vec::new();
            let mut attached = 0u64;
            for (idx, made) in need_track_idx.into_iter().zip(made_list) {
                let (ref t, memory, len, _, _) = eligible[idx];
                let end = memory + len;
                let made = match made {
                    Some(tr) if tr.untracked(memory, end).is_empty() => Some(tr),
                    Some(tr) => {
                        surplus.push(tr);
                        None
                    }
                    None => None,
                };
                let mut g = t.tracked.lock().unwrap_or_else(|e| e.into_inner());
                if t.tracked_state.load(Ordering::Relaxed) != 0 {
                    drop(g);
                    if let Some(tr) = made {
                        surplus.push(tr);
                    }
                    continue;
                }
                match made {
                    Some(tr) => {
                        t.tracked_bit.store(tr.bit().unwrap_or(u32::MAX), Ordering::Relaxed);
                        *g = Some(tr);
                        t.tracked_state.store(1, Ordering::Release);
                        attached += 1;
                    }
                    None => {
                        t.tracked_bit.store(u32::MAX, Ordering::Relaxed);
                        t.tracked_state.store(2, Ordering::Release);
                    }
                }
            }
            if !surplus.is_empty() {
                crate::watch::Tracked::drop_many(surplus);
            }
            if timed && record_stats && attached > 0 {
                UP_TRACK_N.fetch_add(attached, Ordering::Relaxed);
            }
        }
        for (t, memory, len, tried, mip_needed) in eligible {
            let was_unattached = t.tracked_state.load(Ordering::Relaxed) == 0;
            if t.ensure_tracked() {
                if timed && record_stats && was_unattached {
                    UP_TRACK_N.fetch_add(1, Ordering::Relaxed);
                }
                if t.uploading.swap(true, Ordering::Acquire) {
                    if mip_needed {
                        t.needs_mip_upload.store(true, Ordering::Release);
                    }
                    continue;
                }
                pending.push(PendingTracked { tex: t, memory, len, tried, mip_needed });
            } else {
                let sum = sampled_sum(memory, len);
                if tried && !mip_needed && t.sum.load(Ordering::Relaxed) == sum {
                    continue;
                }
                if t.uploading.swap(true, Ordering::Acquire) {
                    if mip_needed {
                        t.needs_mip_upload.store(true, Ordering::Release);
                    }
                    continue;
                }
                work.push(DirtyWork { tex: t, tracked: false, tried, copy: Vec::new(), zero: Vec::new(), sum });
            }
        }
        if let Some(t0) = t_trk {
            UP_TRACK_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        let t_take = (timed && record_stats).then(std::time::Instant::now);
        if !pending.is_empty() {
            let mut active: Vec<(usize, std::sync::MutexGuard<'_, Option<crate::watch::Tracked>>)> =
                Vec::with_capacity(pending.len());
            for (idx, item) in pending.iter().enumerate() {
                let g = item.tex.tracked.lock().unwrap_or_else(|e| e.into_inner());
                let keep = match g.as_ref() {
                    Some(tr) => !(item.tried && !item.mip_needed && tr.clean()),
                    None => false,
                };
                if keep {
                    active.push((idx, g));
                } else {
                    drop(g);
                    item.tex.uploading.store(false, Ordering::Release);
                }
            }
            let taken = if !active.is_empty() {
                let reqs: Vec<(&crate::watch::Tracked, usize, usize)> = active
                    .iter()
                    .map(|(idx, g)| {
                        let item = &pending[*idx];
                        (g.as_ref().unwrap(), item.memory, item.memory + item.len)
                    })
                    .collect();
                crate::watch::Tracked::take_many(&reqs)
            } else {
                Vec::new()
            };
            let active_indices: Vec<usize> = active.into_iter().map(|(idx, _)| idx).collect();
            let mut slots: Vec<Option<PendingTracked>> = pending.into_iter().map(Some).collect();
            for (idx, (copy, zero)) in active_indices.into_iter().zip(taken) {
                let item = slots[idx].take().unwrap();
                if item.tried && !item.mip_needed && copy.is_empty() && zero.is_empty() {
                    item.tex.uploading.store(false, Ordering::Release);
                    continue;
                }
                work.push(DirtyWork { tex: item.tex, tracked: true, tried: item.tried, copy, zero, sum: 0 });
            }
        }
        if let Some(t0) = t_take {
            UP_TAKE_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    } else {
        let t_take = (timed && record_stats).then(std::time::Instant::now);
        for t in todo {
            if let Some(dw) = t.take_dirty(frame) {
                work.push(dw);
            }
        }
        if let Some(t0) = t_take {
            UP_TAKE_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }
    work
}

/// Copies bound again mid-frame while their memory may have changed since
/// their upload, since the last [`take_stale_binds`].
static STALE_BINDS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn take_stale_binds() -> u64 {
    STALE_BINDS.swap(0, Ordering::Relaxed)
}

/// Uploads what changed of the CPU-fed textures mid-frame `sync_heaps` bound
/// and queued ([`add_slot`]).
pub(crate) fn refresh_untried(frame: u64, stream: &mut Stream) -> Vec<Staging> {
    if !HAS_UNTRIED.swap(false, Ordering::AcqRel) {
        return Vec::new();
    }
    let todo: Vec<Arc<MetalTexture>> = {
        let mut q = UNTRIED.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *q)
    };
    let filtered: Vec<Arc<MetalTexture>> = todo.into_iter().filter(|t| !t.gpu_written.load(Ordering::Relaxed)).collect();
    let stale = filtered
        .iter()
        .filter(|t| t.tried.load(Ordering::Relaxed) && !t.needs_mip_upload.load(Ordering::Acquire))
        .count();
    STALE_BINDS.fetch_add(stale as u64, Ordering::Relaxed);
    if filtered.is_empty() {
        return Vec::new();
    }
    let work = take_dirty_batch(frame, filtered, false, false);
    if work.is_empty() {
        return Vec::new();
    }
    if work.len() >= 2 {
        let workers = work.len().min(rayon::current_num_threads().clamp(2, 8));
        let mut buckets: Vec<Vec<&DirtyWork>> = (0..workers).map(|_| Vec::new()).collect();
        for (i, dw) in work.iter().enumerate() {
            buckets[i % workers].push(dw);
        }
        let results: Vec<(Vec<UploadCmd>, Option<Staging>)> = buckets
            .into_par_iter()
            .map(|slice| {
                let mut cmds = Vec::new();
                let mut batch = StagingBatch::default();
                crate::watch::with_metal_physical_guard(|phys_map| {
                    for dw in slice {
                        dw.tex.detile_dirty_with_map(dw, &mut cmds, &mut batch, Some(phys_map));
                    }
                });
                (cmds, batch.finish())
            })
            .collect();
        let mut stagings = Vec::new();
        for (cmds, staging) in results {
            for c in cmds {
                {
                stream.upload(c.buf, c.offset, c.row, c.image, c.tex, c.mip, c.slice, c.origin, c.size);
                if c.unmap {
                    stream.sparse_unmap(c.tex, c.mip, c.slice);
                }
            }
            }
            if let Some(s) = staging {
                stagings.push(s);
            }
        }
        stagings
    } else {
        let mut cmds = Vec::new();
        let mut batch = StagingBatch::default();
        for dw in &work {
            dw.tex.detile_dirty(dw, &mut cmds, &mut batch);
        }
        for c in cmds {
            {
                stream.upload(c.buf, c.offset, c.row, c.image, c.tex, c.mip, c.slice, c.origin, c.size);
                if c.unmap {
                    stream.sparse_unmap(c.tex, c.mip, c.slice);
                }
            }
        }
        batch.finish().into_iter().collect()
    }
}

pub(crate) fn refresh_viewed(frame: u64, stream: &mut Stream) -> Vec<Staging> {
    let timed = super::queue::stats_timing_on();
    // Drain newly-bound / mip-upgraded textures directly into `out` so fast
    // read-only `VIEWED` scans never miss an `UNTRIED` / `needs_mip_upload` update.
    let mut initial_untried: Vec<Arc<MetalTexture>> = if HAS_UNTRIED.swap(false, Ordering::AcqRel) {
        let mut q = UNTRIED.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *q)
    } else {
        Vec::new()
    };
    let t_scan = timed.then(std::time::Instant::now);
    let sweep_dead = frame.is_multiple_of(8);
    let (todo, to_detach): (Vec<Arc<MetalTexture>>, Vec<Arc<MetalTexture>>) = if sweep_dead {
        let mut viewed = VIEWED.write().unwrap_or_else(|e| e.into_inner());
        if viewed.is_empty() && initial_untried.is_empty() {
            return Vec::new();
        }
        let mut out = std::mem::take(&mut initial_untried);
        let mut detach = Vec::new();
        let mut untracked_indices = Vec::new();
        // Keep trackers attached briefly after `live_slots` hits 0 so textures
        // cycling in and out of the descriptor heap across adjacent frames do
        // not thrash `VirtualProtect` syscalls and `VIEWED.write` locks.
        const DETACH_AGE: u64 = 30;
        let mut i = 0usize;
        while i < viewed.len() {
            let gpu_w = viewed[i].tex.gpu_written.load(Ordering::Relaxed);
            let live = viewed[i].tex.live_slots.load(Ordering::Relaxed);
            let dead = gpu_w
                || (live == 0 && frame.saturating_sub(viewed[i].tex.last_used.load(Ordering::Relaxed)) >= DETACH_AGE);
            if dead {
                let entry = viewed.swap_remove(i);
                let t = entry.tex;
                t.listed.store(false, Ordering::Release);
                // Re-check in case `add_slot` raced before `listed` cleared.
                if t.live_slots.load(Ordering::Acquire) > 0 && !t.gpu_written.load(Ordering::Relaxed) {
                    if !t.listed.swap(true, Ordering::AcqRel) {
                        viewed.push(ViewedEntry { tex: t, bit: AtomicU32::new(u32::MAX) });
                    }
                } else if t.tracked_state.load(Ordering::Relaxed) == 1 {
                    detach.push(t);
                }
                continue;
            }
            if live == 0 {
                i += 1;
                continue;
            }
            let e = &viewed[i];
            let t = &e.tex;
            let tried = t.tried.load(Ordering::Relaxed) && !t.needs_mip_upload.load(Ordering::Acquire);
            match t.tracked_state.load(Ordering::Relaxed) {
                0 => out.push(t.clone()),
                1 => {
                    let bit = t.tracked_bit.load(Ordering::Relaxed);
                    if tried && bit != u32::MAX && e.bit.load(Ordering::Relaxed) != bit {
                        e.bit.store(bit, Ordering::Relaxed);
                    }
                    let clean = bit != u32::MAX && crate::watch::clean_bit(Some(bit));
                    if !tried || !clean {
                        out.push(t.clone());
                    }
                }
                _ => {
                    if !tried {
                        out.push(t.clone());
                    } else {
                        untracked_indices.push(i);
                    }
                }
            }
            i += 1;
        }
        if !untracked_indices.is_empty() {
            let start = NEXT_CHECK.fetch_add(CHECKS_PER_FRAME as u64, Ordering::Relaxed) as usize;
            let n = CHECKS_PER_FRAME.min(untracked_indices.len());
            if timed {
                UP_UNTRACKED_N.fetch_add(n as u64, Ordering::Relaxed);
            }
            for k in 0..n {
                out.push(viewed[untracked_indices[(start + k) % untracked_indices.len()]].tex.clone());
            }
        }
        (out, detach)
    } else {
        let viewed = VIEWED.read().unwrap_or_else(|e| e.into_inner());
        if viewed.is_empty() && initial_untried.is_empty() {
            return Vec::new();
        }
        let mut out = std::mem::take(&mut initial_untried);
        let mut untracked_indices = Vec::new();
        for (i, e) in viewed.iter().enumerate() {
            let b = e.bit.load(Ordering::Relaxed);
            if b != u32::MAX {
                if crate::watch::clean_bit(Some(b)) {
                    continue;
                }
                let t = &e.tex;
                if t.live_slots.load(Ordering::Relaxed) > 0 && !t.gpu_written.load(Ordering::Relaxed) {
                    out.push(t.clone());
                }
                continue;
            }
            let t = &e.tex;
            if t.live_slots.load(Ordering::Relaxed) == 0 || t.gpu_written.load(Ordering::Relaxed) {
                continue;
            }
            let tried = t.tried.load(Ordering::Relaxed) && !t.needs_mip_upload.load(Ordering::Acquire);
            match t.tracked_state.load(Ordering::Relaxed) {
                0 => out.push(t.clone()),
                1 => {
                    let bit = t.tracked_bit.load(Ordering::Relaxed);
                    if tried && bit != u32::MAX {
                        e.bit.store(bit, Ordering::Relaxed);
                    }
                    let clean = bit != u32::MAX && crate::watch::clean_bit(Some(bit));
                    if !tried || !clean {
                        out.push(t.clone());
                    }
                }
                _ => {
                    if !tried {
                        out.push(t.clone());
                    } else {
                        untracked_indices.push(i);
                    }
                }
            }
        }
        if !untracked_indices.is_empty() {
            let start = NEXT_CHECK.fetch_add(CHECKS_PER_FRAME as u64, Ordering::Relaxed) as usize;
            let n = CHECKS_PER_FRAME.min(untracked_indices.len());
            if timed {
                UP_UNTRACKED_N.fetch_add(n as u64, Ordering::Relaxed);
            }
            for k in 0..n {
                out.push(viewed[untracked_indices[(start + k) % untracked_indices.len()]].tex.clone());
            }
        }
        (out, Vec::new())
    };
    if let Some(t0) = t_scan {
        UP_SCAN_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    // Drop write-watch trackers for textures no longer viewed or now GPU-written
    // in one batched `GUARDS` hold outside all descriptor/VIEWED locks.
    if !to_detach.is_empty() {
        if timed {
            UP_DETACH_N.fetch_add(to_detach.len() as u64, Ordering::Relaxed);
        }
        let t_det = timed.then(std::time::Instant::now);
        let trackers: Vec<crate::watch::Tracked> = to_detach.iter().filter_map(|t| t.take_tracked()).collect();
        crate::watch::Tracked::drop_many(trackers);
        if let Some(t0) = t_det {
            UP_DETACH_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }
    for t in &todo {
        t.checked.store(u64::MAX, Ordering::Relaxed);
    }
    let work = take_dirty_batch(frame, todo, timed, true);
    if timed && !work.is_empty() {
        UP_WORK_N.fetch_add(work.len() as u64, Ordering::Relaxed);
    }
    // Phase 2 (parallel): read memory, hash/detile dirty subresources/rows with
    // zero `watch` locks held.
    let t_detile = timed.then(std::time::Instant::now);
    let out = if work.is_empty() {
        Vec::new()
    } else if work.len() >= 2 {
        let workers = work.len().min(rayon::current_num_threads().clamp(2, 8));
        // LPT greedy bin-packing by estimated dirty bytes so large new streams
        // and multi-page updates balance evenly across workers (instead of
        // letting large false-dirty textures skew bucket loads).
        let mut order: Vec<(usize, u64)> = work
            .iter()
            .enumerate()
            .map(|(i, dw)| {
                let w = if dw.tried && dw.tracked {
                    dw.copy
                        .iter()
                        .map(|&(a, b)| b.saturating_sub(a) as u64)
                        .sum::<u64>()
                        .max(4096)
                } else {
                    dw.tex.est_bytes.max(4096)
                };
                (i, w)
            })
            .collect();
        order.sort_unstable_by(|a, b| b.1.cmp(&a.1));
        let mut buckets: Vec<Vec<&DirtyWork>> = (0..workers).map(|_| Vec::new()).collect();
        let mut loads = vec![0u64; workers];
        for (idx, weight) in order {
            let best = loads
                .iter()
                .enumerate()
                .min_by_key(|&(_, &l)| l)
                .map_or(0, |(b, _)| b);
            buckets[best].push(&work[idx]);
            loads[best] = loads[best].saturating_add(weight);
        }
        let results: Vec<(Vec<UploadCmd>, Option<Staging>, u64)> = buckets
            .into_par_iter()
            .map(|slice| {
                let mut cmds = Vec::new();
                let mut batch = StagingBatch::default();
                let mut false_dirty = 0u64;
                crate::watch::with_metal_physical_guard(|phys_map| {
                    for dw in slice {
                        let before = cmds.len();
                        dw.tex.detile_dirty_with_map(dw, &mut cmds, &mut batch, Some(phys_map));
                        if cmds.len() == before {
                            false_dirty += 1;
                        }
                    }
                });
                (cmds, batch.finish(), false_dirty)
            })
            .collect();
        let mut stagings = Vec::new();
        for (cmds, staging, false_dirty) in results {
            if timed {
                UP_FALSE_DIRTY_N.fetch_add(false_dirty, Ordering::Relaxed);
                UP_CMDS_N.fetch_add(cmds.len() as u64, Ordering::Relaxed);
                let b: u64 = cmds.iter().map(|c| c.image * u64::from(c.size[2].max(1))).sum();
                UP_BYTES_N.fetch_add(b, Ordering::Relaxed);
            }
            for c in cmds {
                {
                stream.upload(c.buf, c.offset, c.row, c.image, c.tex, c.mip, c.slice, c.origin, c.size);
                if c.unmap {
                    stream.sparse_unmap(c.tex, c.mip, c.slice);
                }
            }
            }
            if let Some(s) = staging {
                stagings.push(s);
            }
        }
        stagings
    } else {
        let mut cmds = Vec::new();
        let mut batch = StagingBatch::default();
        let mut false_dirty = 0u64;
        for dw in &work {
            let before = cmds.len();
            dw.tex.detile_dirty(dw, &mut cmds, &mut batch);
            if cmds.len() == before {
                false_dirty += 1;
            }
        }
        if timed {
            UP_FALSE_DIRTY_N.fetch_add(false_dirty, Ordering::Relaxed);
            UP_CMDS_N.fetch_add(cmds.len() as u64, Ordering::Relaxed);
            let b: u64 = cmds.iter().map(|c| c.image * u64::from(c.size[2].max(1))).sum();
            UP_BYTES_N.fetch_add(b, Ordering::Relaxed);
        }
        for c in cmds {
            {
                stream.upload(c.buf, c.offset, c.row, c.image, c.tex, c.mip, c.slice, c.origin, c.size);
                if c.unmap {
                    stream.sparse_unmap(c.tex, c.mip, c.slice);
                }
            }
        }
        batch.finish().into_iter().collect()
    };
    if let Some(t0) = t_detile {
        UP_DETILE_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    out
}

#[cfg(test)]
static TEST_UPLOADS: AtomicU64 = AtomicU64::new(0);
#[cfg(test)]
static TEST_DETILE_FAILS: AtomicU64 = AtomicU64::new(0);

/// The Metal pixel format a texture of `desc` is made in: its host format's,
/// with a depth target's typeless family as Metal's depth format.
fn pixel(desc: &ResourceDesc) -> u64 {
    let host = crate::resource::pc_format(desc.format);
    if desc.flags & DEPTH_FLAG != 0 {
        return match host {
            39 | 40 | 41 => mtl::DEPTH32_FLOAT,
            53 | 55 | 56 => mtl::DEPTH16_UNORM,
            19..=22 | 44..=47 => mtl::DEPTH32_FLOAT_STENCIL8,
            f => format::pixel(f),
        };
    }
    format::pixel(host)
}

/// The Metal texture for title texture `resource`, made on first use.
pub(crate) fn texture(resource: This) -> Option<Arc<MetalTexture>> {
    let (memory, desc) = crate::resource::texture_memory(resource)?;
    texture_of(memory as usize, &desc)
}

/// The Metal texture of title texture `resource` read in DXGI format
/// `dxgi`: its own where Metal views it so, else one of its memory in that
/// format (block formats of another class), made on first use.
pub(crate) fn texture_as(resource: This, dxgi: u32) -> Option<Arc<MetalTexture>> {
    let (memory, mut desc) = crate::resource::texture_memory(resource)?;
    let own = texture_of(memory as usize, &desc)?;
    let wanted = format::pixel(crate::resource::pc_format(dxgi));
    if dxgi == 0 || wanted == mtl::INVALID || format::view_compatible(own.format, wanted) {
        return Some(own);
    }
    desc.format = dxgi;
    texture_of(memory as usize, &desc)
}

fn texture_of(memory: usize, desc: &ResourceDesc) -> Option<Arc<MetalTexture>> {
    let class = match pixel(desc) {
        f if format::compressed(f) => format::view_class(f),
        _ => 0,
    };
    let key = (crate::resource::memory_key(memory as u64, desc)?, class);
    let needed = usage_for(desc);
    let shard = texture_shard(memory);
    // Read-only fast path: parallel heap-sync threads avoid serializing on TEXTURES.
    {
        let map = shard.read().unwrap_or_else(|e| e.into_inner());
        if let Some(t) = map.as_ref().and_then(|m| m.get(&key))
            && needed & !t.usage == 0
        {
            if desc.flags & (RENDER_TARGET | DEPTH_FLAG | UNORDERED) != 0 {
                t.gpu_written.store(true, Ordering::Relaxed);
            }
            let f = crate::frame::current();
            if t.last_used.load(Ordering::Relaxed) != f {
                t.last_used.store(f, Ordering::Relaxed);
            }
            return Some(t.clone());
        }
    }
    let mut map = shard.write().unwrap_or_else(|e| e.into_inner());
    let map = map.get_or_insert_with(HashMap::new);
    let mut more = 0;
    if let Some(t) = map.get(&key) {
        // Resources at the same memory share its texture, but Metal fixes
        // a texture's usage when it is made: a resource rendering into it
        // or writing it in shaders where an earlier one did not needs one
        // made with that usage too (rendering into one without faulted the
        // GPU). Its contents are the title's to set first, as for any
        // resource placed over others' memory.
        if needed & !t.usage == 0 {
            if desc.flags & (RENDER_TARGET | DEPTH_FLAG | UNORDERED) != 0 {
                t.gpu_written.store(true, Ordering::Relaxed);
            }
            let f = crate::frame::current();
            if t.last_used.load(Ordering::Relaxed) != f {
                t.last_used.store(f, Ordering::Relaxed);
            }
            return Some(t.clone());
        }
        more = t.usage;
    }
    let t = Arc::new(make(memory, desc, more)?);
    if !t.target {
        super::ram::note_made(ram_key(memory, &key), t.est_bytes);
    }
    let inserted_new = map.insert(key, t.clone());
    if let Some(old) = inserted_new {
        old.evicted.store(true, Ordering::Release);
        static LOG_REMAKE: AtomicU64 = AtomicU64::new(0);
        if LOG_REMAKE.fetch_add(1, Ordering::Relaxed) < 5 {
            tracing::warn!(
                memory = format_args!("{memory:#x}"),
                old_format = old.format,
                new_format = t.format,
                w = t.width,
                h = t.height,
                d = t.depth_or_layers,
                old_samples = old.samples,
                new_samples = t.samples,
                old_usage = old.usage,
                new_usage = t.usage,
                flags = desc.flags,
                "metal: texture remade"
            );
        }
        // Target heap slots do not hold `Arc<MetalTexture>`, so keep remade
        // targets alive; non-target textures are already pinned per slot in
        // `MetalHeap::slot_locks` and can be dropped safely.
        if old.target {
            REMADE.lock().unwrap_or_else(|e| e.into_inner()).push(old);
        }
    } else if !t.target {
        let mut by = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
        by.get_or_insert_with(HashMap::new).entry(memory).or_default().push(key);
    }
    Some(t)
}

/// Textures replaced by one with more usage (heap slots may still name them).
static REMADE: Mutex<Vec<Arc<MetalTexture>>> = Mutex::new(Vec::new());

/// `MTLTextureUsage` for a resource: shader read and pixel-format views,
/// render target for render targets and depth, shader write for unordered
/// access.
fn usage_for(desc: &ResourceDesc) -> u64 {
    let raw = pixel(desc);
    let writable = format::shader_writable(raw) || (raw == mtl::RGB9E5_FLOAT && desc.sample_count.max(1) == 1);
    1 | 0x10
        | if desc.flags & (RENDER_TARGET | DEPTH_FLAG) != 0 { 4 } else { 0 }
        | if desc.flags & UNORDERED != 0 && writable { 2 } else { 0 }
}

/// mac: whether render targets go over the title's own memory
/// (`MACBOX_TARGETS_IN_TITLE=1`, off by default), as on the console,
/// instead of in memory of their own: the title's pages under a target are
/// resident whether anything is in them or not, so a target in memory of
/// its own is held twice. Needs the physical sections in placement heaps
/// (`crate::alias::MetalPhysicalHeap`): a target is placed in the heap of
/// the section its memory is in, and stays in memory of its own when its
/// memory is in no section, when Metal's size or alignment for it does not
/// fit there, or when anything else fails. The picture is the same; the
/// title's memory under such a target then holds Metal's bytes, not the
/// console's layout, so a title reading a target back on the CPU reads
/// other bytes (the kinds `crate::texback` copies back are left in memory
/// of their own), and a target nothing has drawn into yet holds what the
/// title's memory held, not zeros.
pub(crate) fn targets_in_title() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("MACBOX_TARGETS_IN_TITLE").is_ok_and(|v| v.trim() == "1");
        if on {
            tracing::info!("MACBOX_TARGETS_IN_TITLE=1: render targets are made over the title's own memory where they fit");
        }
        on
    })
}

/// mac: `MACBOX_TARGETS_SCATTERED=1` (with `MACBOX_TARGETS_IN_TITLE=1`; off
/// by default): targets whose memory is in no physical section, or is
/// pages of more than one run of one, are made as linear textures over a
/// no-copy buffer of the title's memory where their format allows. Such a
/// buffer keeps the title's pages after the title frees them (the texture
/// stays for heap slots that may still name it), and Metal counts a new
/// one against its working set.
fn targets_scattered() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("MACBOX_TARGETS_SCATTERED").is_ok_and(|v| v.trim() == "1");
        if on && targets_in_title() {
            tracing::info!("MACBOX_TARGETS_SCATTERED=1: targets outside the physical sections are made as linear textures over title memory");
        }
        on
    })
}

/// mac: the buffers of the physical sections that fill a placement heap
/// (`crate::alias::MetalPhysicalHeap`), which targets are placed in.
static SECTIONS: Mutex<Vec<Handle>> = Mutex::new(Vec::new());

/// A physical section's buffer `handle` fills a placement heap.
pub(crate) fn section_made(handle: Handle) {
    SECTIONS.lock().unwrap_or_else(|e| e.into_inner()).push(handle);
}

/// The section of buffer `handle` is released.
pub(crate) fn section_gone(handle: Handle) {
    SECTIONS.lock().unwrap_or_else(|e| e.into_inner()).retain(|&h| h != handle);
}

fn in_section(handle: Handle) -> bool {
    SECTIONS.lock().unwrap_or_else(|e| e.into_inner()).contains(&handle)
}

/// What became of placing a target ([`PLACE_STATS`]' slots).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Placing {
    /// In the heap of the physical section its memory is in.
    Placed = 0,
    /// Its memory is not wrapped.
    NoWrap = 1,
    /// Metal refused it there (size, alignment, a run of pages too short)
    /// and its format has no linear texture.
    NotLinear = 2,
    /// Metal refused it there and its format has a linear texture.
    Refused = 3,
    /// A linear texture over scattered pages (`MACBOX_TARGETS_SCATTERED`).
    Scattered = 4,
    /// Of a kind copied back to the title: left in memory of its own.
    CopiedBack = 5,
    /// Its memory is in no physical section.
    NoSection = 6,
}

/// Whether a target at a place whose buffer is a section's (`section`) is
/// tried there, and what it counts as when it is not: only sections'
/// placement heaps take targets unless `scattered` asks for linear
/// textures over any wrapped memory.
fn placing_allowed(section: bool, scattered: bool) -> Result<(), Placing> {
    if section || scattered { Ok(()) } else { Err(Placing::NoSection) }
}

/// mac: targets by what became of placing them ([`Placing`]), as count and
/// bytes of the title's size.
static PLACE_STATS: [AtomicU64; 14] = [const { AtomicU64::new(0) }; 14];

/// For `super::ram`'s `memory:` report: the targets made over title memory
/// so far and those that could not be (count, bytes of the title's size).
pub(crate) fn placed_counts() -> [(u64, u64); 2] {
    let v = |i: usize| (PLACE_STATS[i * 2].load(Ordering::Relaxed), PLACE_STATS[i * 2 + 1].load(Ordering::Relaxed));
    let (placed, scattered) = (v(0), v(4));
    let missed = [v(1), v(2), v(3), v(5), v(6)].iter().fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    [(placed.0 + scattered.0, placed.1 + scattered.1), missed]
}

/// For `super::ram`'s `memory:` report: the textures over title memory
/// that are held now (count, bytes they would take in memory of their own).
pub(crate) fn placed_live() -> (u64, u64) {
    let mut live = (0, 0);
    for shard in &TEXTURES {
        let map = shard.read().unwrap_or_else(|e| e.into_inner());
        for t in map.iter().flat_map(|m| m.values()).filter(|t| t.placed) {
            live.0 += 1;
            live.1 += t.est_bytes;
        }
    }
    live
}

/// What a texture over title memory may take there: Metal's size must fit
/// both the title's own size for the texture and what is left of the run
/// of pages it starts in.
fn place_limit(title: u64, left: usize) -> u64 {
    title.min(left as u64)
}

/// mac: `args` made over title memory `memory` (a placement heap's
/// physical section, or a linear texture over a no-copy wrap), if Metal's
/// size fits both the wrap and the title's own size for the texture.
fn place_in_title(m: &super::Metal, memory: usize, desc: &ResourceDesc, mut args: TextureArgs) -> Option<(Object, Handle)> {
    if !targets_in_title() || memory == 0 {
        return None;
    }
    let title = crate::resource::texture_layout(desc).map(|t| t.size).unwrap_or(0);
    let count = |slot: usize| {
        PLACE_STATS[slot * 2].fetch_add(1, Ordering::Relaxed);
        PLACE_STATS[slot * 2 + 1].fetch_add(title, Ordering::Relaxed);
    };
    // The title's code reads these on the CPU from a host copy tiled back
    // into its memory: Metal's bytes there would not be the layout it reads.
    if desc.dimension == TEXTURE_2D && crate::texback::kind_copied_back(desc.width, desc.height, desc.format) {
        count(Placing::CopiedBack as usize);
        return None;
    }
    let linear = args.kind == kind::TWO
        && args.levels == 1
        && args.layers <= 1
        && !format::has_depth(args.format)
        && !format::has_stencil(args.format);
    args.place_row = match crate::resource::element(desc.format) {
        Some((bytes, 1)) if linear => bytes * args.width,
        _ => 0,
    };
    let scattered = targets_scattered();
    let mut reason = Placing::NoWrap;
    let made = (|| {
        if title == 0 {
            return None;
        }
        // The buffer its memory is in, and how far that goes on under it
        // (views of a section mapped side by side continue one another).
        let (handle, offset, left) = super::memory::run_in_buffer(memory, title as usize)?;
        if let Err(why) = placing_allowed(in_section(handle), scattered) {
            reason = why;
            return None;
        }
        reason = if args.place_row == 0 { Placing::NotLinear } else { Placing::Refused };
        args.place = handle;
        args.place_offset = offset;
        args.place_limit = place_limit(title, left);
        if let Some(t) = m.texture(args) {
            reason = Placing::Placed;
            return Some((t, 0));
        }
        // Pages of more than one run under it: a no-copy buffer over the
        // title's contiguous addresses of them, and a linear texture over
        // that (`MACBOX_TARGETS_SCATTERED=1`).
        if args.place_row == 0 || !scattered {
            return None;
        }
        let row = args.place_row.next_multiple_of(256);
        let need = row.saturating_mul(args.height);
        if need > title {
            return None;
        }
        let len = (need as usize).next_multiple_of(16 << 10);
        let w = super::memory::wrap_writable(m, memory, len)?;
        args.place = w.handle;
        args.place_offset = 0;
        args.place_limit = need;
        args.place_row = row;
        match m.texture(args) {
            Some(t) => {
                reason = Placing::Scattered;
                Some((t, w.handle))
            }
            None => {
                super::memory::bury(w.handle);
                None
            }
        }
    })();
    count(reason as usize);
    let total = PLACE_STATS.iter().step_by(2).map(|c| c.load(Ordering::Relaxed)).sum::<u64>();
    if total.is_power_of_two() || total.is_multiple_of(256) {
        let v = |i: usize| (PLACE_STATS[i * 2].load(Ordering::Relaxed), PLACE_STATS[i * 2 + 1].load(Ordering::Relaxed) >> 20);
        tracing::info!(
            placed = ?v(0),
            scattered = ?v(4),
            no_wrap = ?v(1),
            no_section = ?v(6),
            not_linear = ?v(2),
            refused = ?v(3),
            copied_back = ?v(5),
            "metal: render targets over title memory (count, MiB)"
        );
    }
    if made.is_some() {
        note_placed(&mut PLACED_AT.lock().unwrap_or_else(|e| e.into_inner()), memory, memory + title as usize);
    }
    made
}

/// Notes title memory `start..end` as under a placed texture. A second
/// texture at the same start (the first remade with more uses) keeps the
/// longer end, so that an unmapping under either finds them.
fn note_placed(placed: &mut std::collections::BTreeMap<usize, usize>, start: usize, end: usize) {
    let e = placed.entry(start).or_insert(end);
    *e = (*e).max(end);
}

/// mac: title memory under placed textures (start to end).
static PLACED_AT: Mutex<std::collections::BTreeMap<usize, usize>> = Mutex::new(std::collections::BTreeMap::new());

/// The starts in `placed` (start to end) of the ranges that overlap one of
/// `ranges` (address and length; a length of 0 is one byte), sorted, and
/// taken out of `placed`. No placed range is longer than `longest`.
fn placed_hits(placed: &mut std::collections::BTreeMap<usize, usize>, ranges: &[(usize, usize)], longest: usize) -> Vec<usize> {
    let mut hits = Vec::new();
    for &(at, len) in ranges {
        let end = at.saturating_add(len.max(1));
        // Starts before `end` whose end is after `at`.
        for (&s, &e) in placed.range(..end).rev() {
            if e > at {
                hits.push(s);
            }
            if s.saturating_add(longest) < at {
                break;
            }
        }
    }
    hits.sort_unstable();
    hits.dedup();
    for s in &hits {
        placed.remove(s);
    }
    hits
}

/// A placed texture's memory is no longer than this: Metal's size for one
/// fits a heap texture's limit, and the walk back in [`placed_hits`] stops
/// this far below the range.
const PLACED_LONGEST: usize = 1 << 30;

/// mac: the title unmaps or remaps pages in `ranges` (`len` 0: one page):
/// placed textures over them go, to be made again over the new pages.
pub(crate) fn placed_unmapped(ranges: &[(usize, usize)]) {
    if !targets_in_title() {
        return;
    }
    let hits = {
        let mut placed = PLACED_AT.lock().unwrap_or_else(|e| e.into_inner());
        if placed.is_empty() {
            return;
        }
        placed_hits(&mut placed, ranges, PLACED_LONGEST)
    };
    for memory in hits {
        // Placed textures are targets, which `BY_MEMORY` does not index:
        // found by a walk of their shard.
        let gone: Vec<Arc<MetalTexture>> = {
            let mut map = texture_shard(memory).write().unwrap_or_else(|e| e.into_inner());
            map.as_mut().map_or_else(Vec::new, |m| take_placed(m, memory))
        };
        if gone.is_empty() {
            continue;
        }
        static N: AtomicU64 = AtomicU64::new(0);
        let n = N.fetch_add(gone.len() as u64, Ordering::Relaxed) + gone.len() as u64;
        if n.is_power_of_two() {
            tracing::info!(n, "metal: placed render targets dropped as their pages were unmapped");
        }
        // Heap slots may still name them (they hold no reference).
        REMADE.lock().unwrap_or_else(|e| e.into_inner()).extend(gone);
    }
}

/// Takes the placed textures at `memory` out of `map`, marked evicted so
/// that whoever still holds one makes it again.
fn take_placed(map: &mut TextureShardMap, memory: usize) -> Vec<Arc<MetalTexture>> {
    let gone = take_where(map, |t| t.placed && t.memory == memory);
    for t in &gone {
        t.evicted.store(true, Ordering::Release);
    }
    gone
}

/// Takes the values `which` picks out of `map`.
fn take_where<K: Clone + Eq + std::hash::Hash, V>(map: &mut HashMap<K, V>, which: impl Fn(&V) -> bool) -> Vec<V> {
    let keys: Vec<K> = map.iter().filter(|(_, v)| which(v)).map(|(k, _)| k.clone()).collect();
    keys.iter().filter_map(|k| map.remove(k)).collect()
}

/// Whether a CPU-fed texture of `bytes` should be sparse:
/// `MACBOX_TEX_SPARSE=1` (off by default), at least
/// `MACBOX_TEX_SPARSE_MIN_KB` KiB (256 by default; smaller ones are mostly
/// their mip tail and a 16 KiB tile).
fn sparse_wanted(bytes: u64) -> bool {
    static SWITCH: OnceLock<(bool, u64)> = OnceLock::new();
    let (on, min) = *SWITCH.get_or_init(|| {
        let on = std::env::var("MACBOX_TEX_SPARSE").ok().as_deref() == Some("1");
        let min = std::env::var("MACBOX_TEX_SPARSE_MIN_KB").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(256) << 10;
        if on {
            tracing::info!(min_kib = min >> 10, "metal: CPU-fed textures with mips are made sparse (MACBOX_TEX_SPARSE)");
        }
        (on, min)
    });
    #[cfg(test)]
    if let Some(forced) = SPARSE_FOR_TESTS.with(|f| f.get()) {
        return forced && bytes >= min;
    }
    on && bytes >= min
}

#[cfg(test)]
thread_local! {
    /// Tests turn sparse textures on or off for their own thread.
    pub(crate) static SPARSE_FOR_TESTS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// A texture for `desc` at `memory`, with `more` usage than it needs.
fn make(memory: usize, desc: &ResourceDesc, more: u64) -> Option<MetalTexture> {
    let m = super::metal()?;
    let raw_format = pixel(desc);
    if raw_format == mtl::INVALID {
        return None;
    }
    let samples = desc.sample_count.max(1);
    // Apple GPUs do not allow `MTLTextureUsageShaderWrite` on RGB9E5Float,
    // so titles alias RGB9E5 textures as R32_UINT UAVs. Allocate single-sample
    // RGB9E5 textures as R32_UINT upfront so UAVs work without remaking the
    // backing texture; SRVs view them as RGB9E5Float.
    let format = if raw_format == mtl::RGB9E5_FLOAT && samples == 1 { mtl::R32_UINT } else { raw_format };
    let layers = if desc.dimension == TEXTURE_3D { 1 } else { u32::from(desc.depth_or_array_size).max(1) };
    // Apple's Metal Shader Converter lowers DXIL Texture1D / Texture1DArray to
    // texture2d / texture2d_array (matching D3DMetal), and Apple GPUs silently
    // return zeros when reading MTLTextureType1D / 1DArray through a 2D view.
    // Back 1D textures with 2D / 2DArray of height 1 (which also supports mips
    // > 1 and shader writes).
    let kind = match desc.dimension {
        TEXTURE_1D if layers > 1 => kind::TWO_ARRAY,
        TEXTURE_1D => kind::TWO,
        TEXTURE_2D if samples > 1 && layers > 1 => kind::TWO_MULTISAMPLE_ARRAY,
        TEXTURE_2D if samples > 1 => kind::TWO_MULTISAMPLE,
        TEXTURE_2D if layers > 1 => kind::TWO_ARRAY,
        TEXTURE_2D => kind::TWO,
        TEXTURE_3D => kind::THREE,
        _ => return None,
    };
    // Shader read, pixel-format views; render target; shader write.
    // Give single-sample render/UAV/RGB9E5 textures `MTLTextureUsageShaderWrite`
    // upfront so aliased UAVs never force a remake, while leaving depth/stencil
    // and read-only sampled textures without ShaderWrite so Apple Silicon keeps
    // lossless compression (and never requests invalid depth ShaderWrite).
    // With `MACBOX_METAL_RT_COMPRESS=1`, omit speculative ShaderWrite on pure
    // render targets (keeping it for UNORDERED and RGB9E5) so Apple7-9 GPUs
    // retain lossless TBDR render-target compression.
    let rt_compress = {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var("MACBOX_METAL_RT_COMPRESS").ok().as_deref() == Some("1"))
    };
    let target = desc.flags & (RENDER_TARGET | DEPTH_FLAG | UNORDERED) != 0 || more & 4 != 0;
    let upfront_write = if samples == 1
        && ((!rt_compress && target) || desc.flags & UNORDERED != 0 || raw_format == mtl::RGB9E5_FLOAT)
        && format::shader_writable(format)
    {
        2
    } else {
        0
    };
    let mut usage = usage_for(desc) | more | upfront_write;
    if !format::shader_writable(format) {
        usage &= !2;
    }
    let layout = if target { None } else { crate::resource::texture_layout(desc).map(|t| t.planes[0].layout.clone()) };
    let mips = crate::resource::mip_count(desc);
    let depth = if desc.dimension == TEXTURE_3D { u32::from(desc.depth_or_array_size) } else { 1 };
    let slices = if desc.dimension == TEXTURE_3D { 1 } else { layers };
    let spans = layout.as_ref().map(|l| subresource_spans(l, slices, mips)).unwrap_or_default();
    let est_bytes = spans
        .iter()
        .map(|&(_, e)| e as u64)
        .max()
        .unwrap_or_else(|| {
            desc.width
                .saturating_mul(u64::from(desc.height.max(1)))
                .saturating_mul(u64::from(depth))
                .saturating_mul(u64::from(layers))
                .saturating_mul(u64::from(samples))
                .saturating_mul(4)
        })
        .max(4096);
    // CPU-fed textures with a chain of mips may be made sparse.
    let want_sparse = !target
        && samples == 1
        && mips > 1
        && (kind == kind::TWO || kind == kind::TWO_ARRAY)
        && usage & (2 | 4) == 0
        && sparse_wanted(est_bytes);
    let args = TextureArgs {
        kind,
        format,
        width: desc.width,
        height: u64::from(desc.height.max(1)),
        depth: u64::from(depth),
        layers: u64::from(layers),
        levels: u64::from(mips),
        samples: u64::from(samples),
        usage,
        // Private: the GPU's memory only; uploads come by blit.
        storage: 2,
        sparse: u64::from(want_sparse),
        ..Default::default()
    };
    // mac: a target over the title's own memory where it fits
    // (`MACBOX_TARGETS_IN_TITLE`), else in memory of its own.
    let placed_made = if target && samples == 1 { place_in_title(m, memory, desc, args) } else { None };
    let placed = placed_made.is_some();
    let (made, place_buf, sparse) = match placed_made {
        Some((made, buf)) => (made, buf, false),
        None => {
            let (made, sparse) = m.texture_made(args)?;
            (made, 0, sparse)
        }
    };
    Some(MetalTexture {
        handle: made.handle,
        resource_id: made.resource_id,
        format,
        console_format: desc.format,
        kind,
        width: desc.width as u32,
        height: desc.height.max(1),
        depth_or_layers: if desc.dimension == TEXTURE_3D { depth } else { layers },
        mips,
        placed,
        place_buf,
        samples,
        sparse,
        target,
        gpu_written: AtomicBool::new(target),
        usage,
        memory,
        layout,
        spans,
        state: Mutex::new(RefreshState::default()),
        tracked: Mutex::new(None),
        tracked_state: AtomicU8::new(0),
        tracked_bit: AtomicU32::new(u32::MAX),
        tried: AtomicBool::new(false),
        min_viewed_mip: AtomicU8::new(u8::MAX),
        needs_mip_upload: AtomicBool::new(false),
        checked: AtomicU64::new(u64::MAX),
        sum: AtomicU64::new(0),
        uploading: AtomicBool::new(false),
        listed: AtomicBool::new(false),
        live_slots: AtomicUsize::new(0),
        last_used: AtomicU64::new(crate::frame::current()),
        est_bytes,
        views: RwLock::new(HashMap::new()),
        twin: OnceLock::new(),
        written: AtomicU64::new(u64::MAX),
        evicted: AtomicBool::new(false),
    })
}

impl MetalTexture {
    /// Local (tests): the byte span of subresource `sub` (`slice * mips +
    /// mip`) in the title's memory, from the start of the texture.
    #[cfg(test)]
    pub(crate) fn span_of(&self, sub: usize) -> (usize, usize) {
        self.spans[sub]
    }

    #[inline]
    pub(crate) fn is_evicted(&self) -> bool {
        self.evicted.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn touch(&self, frame: u64) {
        if self.last_used.load(Ordering::Relaxed) != frame {
            self.last_used.store(frame, Ordering::Relaxed);
        }
    }
}

/// Marks `t` as GPU-written when an unordered-access view is created for it.
pub(crate) fn note_unordered(t: &MetalTexture) {
    t.gpu_written.store(true, Ordering::Relaxed);
}

/// Marks `t` as GPU-written when a render pass targets it.
pub(crate) fn note_target(t: &MetalTexture) {
    t.gpu_written.store(true, Ordering::Relaxed);
}

/// Standard pooled staging chunk size (8 MiB) and maximum chunks retained
/// in the free pool (128 MiB across parallel detile workers). Chunks are
/// suballocated from Metal's shared `buf_heaps` (`make_buffer`), avoiding
/// per-upload `VirtualAlloc` / `newBufferWithBytesNoCopy` / residency-set churn.
const CHUNK_BYTES: usize = 8 << 20;
const MAX_POOLED_CHUNKS: usize = 32;
/// [`stage`]'s chunks: late entries take a few KiB a submission, and an
/// 8 MiB chunk each emptied the pool into new shared heaps.
const SMALL_CHUNK_BYTES: usize = 64 << 10;
const MAX_POOLED_SMALL: usize = 256;

struct RawChunk {
    at: *mut u8,
    len: usize,
    handle: Handle,
    /// True if `at` came from `VirtualAlloc` (must be freed on drop); false
    /// when backed by `m.make_buffer` (owned by the Metal buffer).
    virtual_alloc: bool,
}

// SAFETY: plain memory of ours and a retained Metal buffer.
unsafe impl Send for RawChunk {}
// SAFETY: as above.
unsafe impl Sync for RawChunk {}

static FREE_CHUNKS: Mutex<Vec<RawChunk>> = Mutex::new(Vec::new());
static FREE_SMALL: Mutex<Vec<RawChunk>> = Mutex::new(Vec::new());

/// The free pool chunks of `len` bytes return to, and its size limit.
fn pool(len: usize) -> Option<(&'static Mutex<Vec<RawChunk>>, usize)> {
    match len {
        CHUNK_BYTES => Some((&FREE_CHUNKS, MAX_POOLED_CHUNKS)),
        SMALL_CHUNK_BYTES => Some((&FREE_SMALL, MAX_POOLED_SMALL)),
        _ => None,
    }
}

struct StagingChunk {
    raw: Option<RawChunk>,
}

impl StagingChunk {
    fn acquire(min_bytes: usize) -> Option<Self> {
        Self::sized(if min_bytes <= CHUNK_BYTES { CHUNK_BYTES } else { min_bytes.next_multiple_of(1 << 16) })
    }

    fn sized(size: usize) -> Option<Self> {
        if let Some((free, _)) = pool(size)
            && let Some(raw) = free.lock().unwrap_or_else(|e| e.into_inner()).pop()
        {
            return Some(Self { raw: Some(raw) });
        }
        let m = super::metal()?;
        if let Some(b) = m.new_buffer_unzeroed(size) {
            return Some(Self {
                raw: Some(RawChunk { at: b.cpu as *mut u8, len: size, handle: b.handle, virtual_alloc: false }),
            });
        }
        // SAFETY: fallback allocation of ours.
        let at = unsafe { VirtualAlloc(std::ptr::null(), size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        if at.is_null() {
            return None;
        }
        let Some(w) = m.wrap(at, size) else {
            // SAFETY: ours, unused.
            unsafe { VirtualFree(at.cast(), 0, MEM_RELEASE) };
            return None;
        };
        Some(Self { raw: Some(RawChunk { at, len: size, handle: w.handle, virtual_alloc: true }) })
    }

    fn raw(&self) -> &RawChunk {
        self.raw.as_ref().expect("live staging chunk")
    }
}

impl Drop for StagingChunk {
    fn drop(&mut self) {
        let Some(raw) = self.raw.take() else { return };
        if let Some((free, max)) = pool(raw.len) {
            let mut pool = free.lock().unwrap_or_else(|e| e.into_inner());
            if pool.len() < max {
                pool.push(raw);
                return;
            }
        }
        if let Some(m) = super::metal() {
            m.release(raw.handle);
        }
        if raw.virtual_alloc {
            // SAFETY: ours, no longer read by the GPU.
            unsafe { VirtualFree(raw.at.cast(), 0, MEM_RELEASE) };
        }
    }
}

#[derive(Default)]
struct StagingBatch {
    done: Vec<StagingChunk>,
    current: Option<(StagingChunk, usize)>,
}

impl StagingBatch {
    fn alloc(&mut self, bytes: usize) -> Option<(Handle, u64, *mut u8, usize)> {
        let aligned = bytes.next_multiple_of(256).max(256);
        let need_new = match &self.current {
            Some((chunk, used)) => used.checked_add(aligned).is_none_or(|end| end > chunk.raw().len),
            None => true,
        };
        if need_new {
            if let Some((old, _)) = self.current.take() {
                self.done.push(old);
            }
            let chunk = StagingChunk::acquire(aligned)?;
            self.current = Some((chunk, 0));
        }
        let (chunk, used) = self.current.as_mut()?;
        let offset = *used;
        *used += aligned;
        let raw = chunk.raw();
        // SAFETY: `offset + bytes <= offset + aligned <= raw.len`.
        let ptr = unsafe { raw.at.add(offset) };
        Some((raw.handle, offset as u64, ptr, offset))
    }

    fn rewind(&mut self, prev_used: usize) {
        if let Some((_, used)) = self.current.as_mut() {
            *used = prev_used;
        }
    }

    fn finish(mut self) -> Option<Staging> {
        if let Some((chunk, used)) = self.current.take() {
            if used > 0 {
                self.done.push(chunk);
            }
        }
        (!self.done.is_empty()).then_some(Staging { _chunks: self.done, _late: None })
    }
}

/// Staging memory of ours holding detiled texels, wrapped for the GPU;
/// returned to the pool (or freed) when dropped, which must come after the
/// GPU copied from it.
pub(crate) struct Staging {
    _chunks: Vec<StagingChunk>,
    _late: Option<crate::descriptor::metal::Published>,
}

// SAFETY: plain memory of ours and retained Metal buffers.
unsafe impl Send for Staging {}
// SAFETY: as above.
unsafe impl Sync for Staging {}

/// `bytes` of staging memory for the GPU to read from.
pub(crate) fn stage(bytes: usize) -> Option<(Handle, *mut u8, Staging)> {
    let chunk = StagingChunk::sized(bytes.max(1).next_multiple_of(SMALL_CHUNK_BYTES))?;
    let raw = chunk.raw();
    Some((raw.handle, raw.at, Staging { _chunks: vec![chunk], _late: None }))
}

impl Staging {
    /// Keeps `late` until the GPU ran what reads this memory.
    pub(crate) fn keep(&mut self, late: crate::descriptor::metal::Published) {
        self._late = Some(late);
    }
}

thread_local! {
    /// Reusable tiled-read scratch buffer to avoid allocating/zeroing per texture.
    static TILED: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    /// L1-hot single-page scratch for re-upload dirty page hashing so false-dirty
    /// textures never allocate or grow `TILED`.
    static PAGE_SCRATCH: RefCell<Vec<u8>> = RefCell::new(vec![0u8; crate::watch::PAGE]);
}

/// Per subresource of `layout` (`mips` per array slice; 3D textures have 1
/// slice), the byte span `[from, to)` in tiled memory rounded out to tile
/// alignment.
fn subresource_spans(layout: &gdk_formats::texture::Layout, slices: u32, mips: u32) -> Vec<(usize, usize)> {
    use gdk_formats::texture::Dimension;
    let d = &layout.desc;
    let block = layout.alignment.max(256);
    let count = slices.saturating_mul(mips);
    (0..count)
        .map(|i| {
            let (slice, mip) = (i / mips, i % mips);
            let m = layout.mips.get(mip as usize)?;
            let (z0, z1) = if d.dimension == Dimension::Tex3d { (0, m.depth.max(1) - 1) } else { (slice, slice) };
            let first = layout.offset(mip, 0, 0, z0).ok()?;
            let last = layout.offset(mip, m.width.max(1) - 1, m.height.max(1) - 1, z1).ok()? + u64::from(d.element_bytes);
            let (from, to) = (first / block * block, last.div_ceil(block) * block);
            Some((from as usize, (to.min(layout.size)) as usize))
        })
        .collect::<Option<Vec<_>>>()
        .unwrap_or_default()
}

/// Fast content hash of a subresource's tiled bytes: `1` if every byte is 0,
/// else `(hash | 2)` (never 0 or 1).
fn hash_bytes(bytes: &[u8]) -> u64 {
    const PRIME: u64 = 0x0100_0000_01b3;
    let mut h0 = 0xcbf2_9ce4_8422_2325u64;
    let mut h1 = 0xaf63_dc4c_8601_ec8cu64;
    let mut h2 = 0x9e37_79b9_7f4a_7c15u64;
    let mut h3 = 0x517c_c1b7_2722_0a95u64;
    let mut nz = 0u64;
    let mut blocks = bytes.chunks_exact(32);
    for b in &mut blocks {
        let w0 = u64::from_le_bytes(b[0..8].try_into().unwrap());
        let w1 = u64::from_le_bytes(b[8..16].try_into().unwrap());
        let w2 = u64::from_le_bytes(b[16..24].try_into().unwrap());
        let w3 = u64::from_le_bytes(b[24..32].try_into().unwrap());
        nz |= w0 | w1 | w2 | w3;
        h0 = (h0 ^ w0).wrapping_mul(PRIME);
        h1 = (h1 ^ w1).wrapping_mul(PRIME);
        h2 = (h2 ^ w2).wrapping_mul(PRIME);
        h3 = (h3 ^ w3).wrapping_mul(PRIME);
    }
    let mut h = ((h0 ^ h1.rotate_left(17)).wrapping_mul(PRIME) ^ h2.rotate_left(31)).wrapping_mul(PRIME) ^ h3.rotate_left(47);
    let mut tail = blocks.remainder().chunks_exact(8);
    for c in &mut tail {
        let w = u64::from_le_bytes(c.try_into().unwrap());
        nz |= w;
        h = (h ^ w).wrapping_mul(PRIME);
    }
    for &b in tail.remainder() {
        nz |= u64::from(b);
        h = (h ^ u64::from(b)).wrapping_mul(PRIME);
    }
    if nz == 0 { 1 } else { h | 4 }
}

fn all_pages_unmapped(unmapped: &BTreeSet<usize>, a0: usize, b0: usize) -> bool {
    if a0 >= b0 {
        return true;
    }
    if unmapped.is_empty() {
        return false;
    }
    let page = crate::watch::PAGE;
    (a0 / page..b0.div_ceil(page)).all(|p| unmapped.contains(&p))
}

/// Copies `len` bytes from title memory `src` into `dst`. When `direct_res` is
/// true, the caller holds `watch::with_metal_physical_read` confirming
/// `[src, src + len)` lies wholly inside a live committed Metal physical
/// reservation (readable without `ReadProcessMemory` syscalls).
#[inline]
fn copy_title_bytes(dst: *mut u8, src: *const u8, len: usize, direct_res: bool) {
    if len == 0 {
        return;
    }
    if direct_res {
        // SAFETY: caller holds `METAL_PHYSICAL_RESERVATIONS.read()` over a
        // committed direct-mapped Metal physical reservation covering `[src, src + len)`.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
    } else {
        crate::host::copy_mapped(dst, src, len, false);
    }
}

fn read_span(dst: &mut [u8], start: usize, a: usize, b: usize, unmapped: &BTreeSet<usize>, direct_res: bool) {
    if a >= b {
        return;
    }
    let page = crate::watch::PAGE;
    let (a0, b0) = (start + a, start + b);
    if unmapped.is_empty() || unmapped.range(a0 / page..b0.div_ceil(page)).next().is_none() {
        copy_title_bytes(dst[a..b].as_mut_ptr(), a0 as *const u8, b - a, direct_res);
        return;
    }
    let mut cursor = a0;
    while cursor < b0 {
        if unmapped.contains(&(cursor / page)) {
            let end = ((cursor / page) + 1).saturating_mul(page).min(b0);
            dst[cursor - start..end - start].fill(0);
            cursor = end;
        } else {
            let mut end = ((cursor / page) + 1).saturating_mul(page).min(b0);
            while end < b0 && !unmapped.contains(&(end / page)) {
                end = ((end / page) + 1).saturating_mul(page).min(b0);
            }
            copy_title_bytes(dst[cursor - start..end - start].as_mut_ptr(), cursor as *const u8, end - cursor, direct_res);
            cursor = end;
        }
    }
}

/// A checksum of `len` bytes at `at`: a word every 256 bytes of a kernel
/// copy of them (the title may unmap the memory meanwhile; the copy fails
/// instead of faulting; reading word by word through the kernel cost tens
/// of ms per texture); 1 for memory not all there. Only for memory the
/// write watch does not track.
fn sampled_sum(at: usize, len: usize) -> u64 {
    TILED.with(|buf| {
        let mut bytes = buf.borrow_mut();
        if bytes.len() < len {
            bytes.resize(len, 0);
        }
        let slice = &mut bytes[..len];
        if !crate::host::read_into(at as *const u8, slice) {
            return 1;
        }
        let mut sum = 0x9e37_79b9_7f4a_7c15u64;
        for offset in (0..len.saturating_sub(8)).step_by(256) {
            let word = u64::from_le_bytes(slice[offset..offset + 8].try_into().unwrap());
            sum = (sum ^ word).wrapping_mul(0x100_0000_01b3).rotate_left(5);
        }
        sum | 1
    })
}

impl MetalTexture {
    /// A view of it in `format` (a Metal pixel format) as `kind`, over
    /// levels `[level, level + levels)` and slices `[slice, slice + slices)`,
    /// with optional channel `swizzle` (0: identity); the texture itself when
    /// that is all of it in its own format with identity swizzle.
    pub(crate) fn view(&self, key: ViewKey) -> Option<Object> {
        let (format, kind, level, levels, slice, slices, swizzle) = key;
        // Metal stops the process on a view it does not make.
        if !format::view_compatible(self.format, format) {
            return None;
        }
        let full_slices = if self.kind == kind::THREE { 1 } else { self.depth_or_layers };
        if format == self.format
            && kind == self.kind
            && level == 0
            && levels == self.mips
            && slice == 0
            && slices == full_slices
            && swizzle == 0
        {
            return Some(Object { handle: self.handle, resource_id: self.resource_id });
        }
        if let Some(v) = self.views.read().unwrap_or_else(|e| e.into_inner()).get(&key) {
            return Some(*v);
        }
        let mut views = self.views.write().unwrap_or_else(|e| e.into_inner());
        if let Some(v) = views.get(&key) {
            return Some(*v);
        }
        let v = super::metal()?.texture_view(ViewArgs {
            texture: self.handle,
            format,
            kind,
            level: u64::from(level),
            levels: u64::from(levels),
            slice: u64::from(slice),
            slices: u64::from(slices),
            swizzle,
            ..Default::default()
        })?;
        views.insert(key, v);
        Some(v)
    }

    /// Lazily creates a compute-writable twin (colour textures for the depth
    /// and optional stencil planes) so compute UAV writes of 16-bit/32-bit
    /// depth and 8-bit stencil can be converted cleanly into this depth texture.
    pub(crate) fn depth_twin(&self) -> Option<&DepthTwin> {
        self.twin
            .get_or_init(|| {
                if self.samples != 1 || !format::has_depth(self.format) || self.kind == kind::THREE {
                    return None;
                }
                let (formats, is_u16): (&[u64], bool) = match self.console_format {
                    53 | 55 => (&[mtl::R16_UINT], true),
                    39..=41 => (&[mtl::R32_UINT], false),
                    118..=120 => (&[mtl::R16_UINT, mtl::R8_UINT], true),
                    19..=22 | 44..=47 => (&[mtl::R32_UINT, mtl::R8_UINT], false),
                    _ if self.format == mtl::DEPTH16_UNORM => (&[mtl::R16_UINT], true),
                    _ if self.format == mtl::DEPTH32_FLOAT => (&[mtl::R32_UINT], false),
                    _ if self.format == mtl::DEPTH32_FLOAT_STENCIL8 => (&[mtl::R32_UINT, mtl::R8_UINT], false),
                    _ => return None,
                };
                let m = super::metal()?;
                let mut planes = Vec::with_capacity(formats.len());
                for &fmt in formats {
                    let made = m.texture(TextureArgs {
                        kind: self.kind,
                        format: fmt,
                        width: u64::from(self.width),
                        height: u64::from(self.height),
                        depth: 1,
                        layers: u64::from(self.depth_or_layers.max(1)),
                        levels: u64::from(self.mips.max(1)),
                        samples: 1,
                        usage: 1 | 2 | 0x10,
                        storage: 2,
                        ..Default::default()
                    })?;
                    planes.push(Arc::new(MetalTexture {
                        handle: made.handle,
                        resource_id: made.resource_id,
                        format: fmt,
                        console_format: 0,
                        kind: self.kind,
                        width: self.width,
                        height: self.height,
                        depth_or_layers: self.depth_or_layers,
                        mips: self.mips,
                        placed: false,
                        place_buf: 0,
                        samples: 1,
                        sparse: false,
                        target: true,
                        gpu_written: AtomicBool::new(true),
                        usage: 1 | 2 | 0x10,
                        memory: 0,
                        layout: None,
                        spans: Vec::new(),
                        state: Mutex::new(RefreshState::default()),
                        tracked: Mutex::new(None),
                        tracked_state: AtomicU8::new(2),
                        tracked_bit: AtomicU32::new(u32::MAX),
                        tried: AtomicBool::new(true),
                        min_viewed_mip: AtomicU8::new(0),
                        needs_mip_upload: AtomicBool::new(false),
                        checked: AtomicU64::new(u64::MAX),
                        sum: AtomicU64::new(0),
                        uploading: AtomicBool::new(false),
                        listed: AtomicBool::new(false),
                        live_slots: AtomicUsize::new(0),
                        last_used: AtomicU64::new(0),
                        est_bytes: 0,
                        views: RwLock::new(HashMap::new()),
                        twin: OnceLock::new(),
                        written: AtomicU64::new(u64::MAX),
                        evicted: AtomicBool::new(false),
                    }));
                }
                tracing::info!(
                    console = self.console_format,
                    format = self.format,
                    w = self.width,
                    h = self.height,
                    layers = self.depth_or_layers,
                    mips = self.mips,
                    is_u16,
                    planes = planes.len(),
                    "metal: created writable depth twin"
                );
                Some(DepthTwin { planes, is_u16, newer: AtomicU8::new(DEPTH) })
            })
            .as_ref()
    }

    pub(crate) fn twin_newer(&self) -> Option<&AtomicU8> {
        self.twin.get().and_then(Option::as_ref).map(|t| &t.newer)
    }

    /// Records compute conversions between this depth/stencil texture and its
    /// writable twin (`to_depth`: twin -> depth/stencil, else depth/stencil -> twin).
    pub(crate) fn record_twin_sync(&self, to_depth: bool, stream: &mut Stream) -> bool {
        let Some(twin) = self.twin.get().and_then(Option::as_ref) else {
            return false;
        };
        let layers = self.depth_or_layers.max(1);
        let mips = self.mips.max(1);
        let depth_mode = match (twin.is_u16, to_depth) {
            (true, true) => 0,
            (true, false) => 1,
            (false, true) => 2,
            (false, false) => 3,
        };
        let twin_fmt = if twin.is_u16 { mtl::R16_UINT } else { mtl::R32_UINT };
        let mut any = false;
        for slice in 0..layers {
            for level in 0..mips {
                let w = (self.width >> level).max(1);
                let h = (self.height >> level).max(1);
                if let (Some(tv), Some(dv)) = (
                    twin.planes[0].view((twin_fmt, kind::TWO, level, 1, slice, 1, 0)),
                    self.view((self.format, kind::TWO, level, 1, slice, 1, 0)),
                ) {
                    let (src, dst) = if to_depth { (tv.handle, dv.handle) } else { (dv.handle, tv.handle) };
                    stream.sync_depth(depth_mode, src, dst, w, h);
                    any = true;
                }
                if let Some(st_plane) = twin.planes.get(1)
                    && format::has_stencil(self.format)
                    && let (Some(tv), Some(sv)) = (
                        st_plane.view((mtl::R8_UINT, kind::TWO, level, 1, slice, 1, 0)),
                        self.view((mtl::X32_STENCIL8, kind::TWO, level, 1, slice, 1, 0)),
                    )
                {
                    let (src, dst) = if to_depth { (tv.handle, sv.handle) } else { (sv.handle, tv.handle) };
                    stream.sync_depth(if to_depth { 4 } else { 5 }, src, dst, w, h);
                    any = true;
                }
            }
        }
        any
    }

    /// Attaches a write-watch tracker for this texture if eligible (`tracked_state == 0`).
    fn ensure_tracked(&self) -> bool {
        match self.tracked_state.load(Ordering::Acquire) {
            1 => return true,
            2 => return false,
            _ => {}
        }
        let Some(layout) = self.layout.as_ref() else {
            self.tracked_state.store(2, Ordering::Release);
            return false;
        };
        let end = self.memory + layout.size as usize;
        let made = crate::watch::track(self.memory, layout.size as usize, true)
            .filter(|t| t.untracked(self.memory, end).is_empty());
        let mut g = self.tracked.lock().unwrap_or_else(|e| e.into_inner());
        if self.tracked_state.load(Ordering::Relaxed) != 0 {
            let st = self.tracked_state.load(Ordering::Relaxed);
            drop(g);
            drop(made);
            return st == 1;
        }
        match made {
            Some(t) => {
                self.tracked_bit.store(t.bit().unwrap_or(u32::MAX), Ordering::Relaxed);
                *g = Some(t);
                self.tracked_state.store(1, Ordering::Release);
                true
            }
            None => {
                self.tracked_bit.store(u32::MAX, Ordering::Relaxed);
                self.tracked_state.store(2, Ordering::Release);
                false
            }
        }
    }

    /// Detaches and returns this texture's write-watch tracker (called outside
    /// `VIEWED` / descriptor locks so callers can batch drops via `Tracked::drop_many`).
    fn take_tracked(&self) -> Option<crate::watch::Tracked> {
        let mut g = self.tracked.lock().unwrap_or_else(|e| e.into_inner());
        self.tracked_bit.store(u32::MAX, Ordering::Relaxed);
        if self.tracked_state.load(Ordering::Relaxed) == 1 {
            self.tracked_state.store(0, Ordering::Release);
        }
        g.take()
    }

    /// The GPU wrote the texture (a copy into it): mark it GPU-written so
    /// stale CPU memory is never uploaded over it (matching D3D12's `host_written`).
    pub(crate) fn gpu_wrote(&self) {
        self.written.store(crate::frame::current(), Ordering::Relaxed);
        self.gpu_written.store(true, Ordering::Relaxed);
        self.tried.store(true, Ordering::Relaxed);
    }

    /// Records into `stream` the upload of what the title wrote into the
    /// memory, if it was never uploaded or changed since (looked at once in
    /// frame `frame`); the staging memory to keep until the GPU has run the
    /// stream.
    #[cfg(test)]
    pub(crate) fn refresh(&self, frame: u64, stream: &mut Stream) -> Option<Staging> {
        let (tracked, tried, copy, zero, sum) = self.take_dirty_inner(frame, false)?;
        let mut cmds = Vec::new();
        let mut batch = StagingBatch::default();
        self.detile_dirty_inner(tracked, tried, &copy, &zero, sum, &mut cmds, &mut batch, None);
        for c in cmds {
            {
                stream.upload(c.buf, c.offset, c.row, c.image, c.tex, c.mip, c.slice, c.origin, c.size);
                if c.unmap {
                    stream.sparse_unmap(c.tex, c.mip, c.slice);
                }
            }
        }
        batch.finish()
    }

    /// Like [`refresh`], without the once-per-frame `checked` short-circuit,
    /// for copy sources (`CopyTextureRegion`) whose memory may have been
    /// written again later in the same frame.
    pub(crate) fn refresh_now(&self, frame: u64, stream: &mut Stream) -> Option<Staging> {
        let prev = self.min_viewed_mip.swap(0, Ordering::AcqRel);
        if prev != 0 {
            self.needs_mip_upload.store(true, Ordering::Release);
        }
        let (tracked, tried, copy, zero, sum) = self.take_dirty_inner(frame, true)?;
        let mut cmds = Vec::new();
        let mut batch = StagingBatch::default();
        self.detile_dirty_inner(tracked, tried, &copy, &zero, sum, &mut cmds, &mut batch, None);
        for c in cmds {
            {
                stream.upload(c.buf, c.offset, c.row, c.image, c.tex, c.mip, c.slice, c.origin, c.size);
                if c.unmap {
                    stream.sparse_unmap(c.tex, c.mip, c.slice);
                }
            }
        }
        batch.finish()
    }

    fn take_dirty(self: &Arc<Self>, frame: u64) -> Option<DirtyWork> {
        let (tracked, tried, copy, zero, sum) = self.take_dirty_inner(frame, false)?;
        Some(DirtyWork { tex: self.clone(), tracked, tried, copy, zero, sum })
    }

    fn take_dirty_inner(&self, frame: u64, force_check: bool) -> Option<(bool, bool, Vec<(usize, usize)>, Vec<(usize, usize)>, u64)> {
        if self.target || self.gpu_written.load(Ordering::Relaxed) {
            return None;
        }
        let prev_frame = self.checked.swap(frame, Ordering::Relaxed);
        if !force_check && prev_frame == frame {
            return None;
        }
        let layout = self.layout.as_ref()?;
        let (memory, len) = (self.memory, layout.size as usize);
        if len == 0 {
            return None;
        }
        let tried = self.tried.load(Ordering::Relaxed);
        let mip_needed = self.needs_mip_upload.swap(false, Ordering::AcqRel);
        let slices = if layout.desc.dimension == gdk_formats::texture::Dimension::Tex3d { 1 } else { self.depth_or_layers };
        let mips = self.mips.min(layout.mips.len() as u32);
        if slices.saturating_mul(mips) == 0 {
            return None;
        }
        let is_tracked = self.ensure_tracked();
        let (copy, zero, sum) = if is_tracked {
            let g = self.tracked.lock().unwrap_or_else(|e| e.into_inner());
            let Some(t) = g.as_ref() else { return None };
            if tried && !mip_needed && t.clean() {
                return None;
            }
            let (copy, zero) = t.take_split(memory, memory + len);
            if tried && !mip_needed && copy.is_empty() && zero.is_empty() {
                return None;
            }
            (copy, zero, 0)
        } else {
            let sum = sampled_sum(memory, len);
            if tried && !mip_needed && self.sum.load(Ordering::Relaxed) == sum {
                return None;
            }
            (Vec::new(), Vec::new(), sum)
        };
        if self.uploading.swap(true, Ordering::Acquire) {
            if mip_needed {
                self.needs_mip_upload.store(true, Ordering::Release);
            }
            if is_tracked {
                let g = self.tracked.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(t) = g.as_ref() {
                    t.retry(&copy);
                    t.retry(&zero);
                }
            }
            return None;
        }
        Some((is_tracked, tried, copy, zero, sum))
    }

    fn detile_dirty(&self, dw: &DirtyWork, cmds: &mut Vec<UploadCmd>, batch: &mut StagingBatch) {
        self.detile_dirty_inner(dw.tracked, dw.tried, &dw.copy, &dw.zero, dw.sum, cmds, batch, None);
    }

    fn detile_dirty_with_map(
        &self,
        dw: &DirtyWork,
        cmds: &mut Vec<UploadCmd>,
        batch: &mut StagingBatch,
        phys_map: Option<&std::collections::BTreeMap<usize, usize>>,
    ) {
        self.detile_dirty_inner(dw.tracked, dw.tried, &dw.copy, &dw.zero, dw.sum, cmds, batch, phys_map);
    }

    #[allow(clippy::too_many_arguments)]
    fn detile_dirty_inner(
        &self,
        is_tracked: bool,
        tried: bool,
        copy: &[(usize, usize)],
        zero: &[(usize, usize)],
        sum: u64,
        cmds: &mut Vec<UploadCmd>,
        batch: &mut StagingBatch,
        phys_map: Option<&std::collections::BTreeMap<usize, usize>>,
    ) {
        let Some(layout) = self.layout.as_ref() else {
            self.uploading.store(false, Ordering::Release);
            return;
        };
        let (memory, len) = (self.memory, layout.size as usize);
        let slices = if layout.desc.dimension == gdk_formats::texture::Dimension::Tex3d { 1 } else { self.depth_or_layers };
        let mips = self.mips.min(layout.mips.len() as u32);
        let sub_count = slices.saturating_mul(mips) as usize;
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.hashes.len() != sub_count {
            st.hashes.resize(sub_count, 0);
        }
        if self.sparse && st.live.len() != sub_count {
            st.live.resize(sub_count, false);
        }
        let span = |sub: usize| self.spans.get(sub).copied().unwrap_or((0, len));
        let page = crate::watch::PAGE;
        let first_page = memory / page;
        let num_pages = (memory + len).div_ceil(page).saturating_sub(first_page);
        if is_tracked && st.page_hashes.len() != num_pages {
            st.page_hashes.resize(num_pages, 0);
        }
        let page_range = |pi: usize| -> (usize, usize) {
            let p = first_page + pi;
            ((p * page).max(memory) - memory, ((p + 1) * page).min(memory + len) - memory)
        };
        let min_mip = {
            let v = self.min_viewed_mip.load(Ordering::Acquire);
            if v == u8::MAX || u32::from(v) >= mips { 0 } else { u32::from(v) }
        };
        let mut pre_dirty_pis: Vec<usize> = Vec::new();
        if is_tracked {
            for &(f, e) in copy {
                for p in f / page..e.div_ceil(page) {
                    st.unmapped.remove(&p);
                }
            }
            for &(f, e) in zero {
                for p in f / page..e.div_ceil(page) {
                    st.unmapped.insert(p);
                }
            }
            if !tried && copy.is_empty() {
                st.hashes.fill(1);
                st.page_hashes.fill(1);
                self.tried.store(true, Ordering::Relaxed);
                self.uploading.store(false, Ordering::Release);
                return;
            }
            if tried {
                // Clamp dirty-page hashing to the byte range of viewed mips (`min_mip..mips`)
                // before acquiring `with_metal_physical_read` / `WRAPS.read()` so writes
                // touching only unviewed fine mips return immediately with zero locks.
                let (mut viewed_lo, mut viewed_hi) = (usize::MAX, 0usize);
                let mut need_unhashed = false;
                for sub in 0..sub_count {
                    if (sub as u32 % mips) >= min_mip {
                        if st.hashes[sub] == 0 {
                            need_unhashed = true;
                        }
                        let (a, b) = span(sub);
                        if a < b {
                            viewed_lo = viewed_lo.min(a);
                            viewed_hi = viewed_hi.max(b);
                        }
                    }
                }
                if viewed_lo < viewed_hi {
                    let clamp_lo = memory + viewed_lo;
                    let clamp_hi = memory + viewed_hi;
                    for &(f, e) in copy.iter().chain(zero) {
                        let a = f.max(clamp_lo);
                        let b = e.min(clamp_hi);
                        if a >= b {
                            continue;
                        }
                        let lo = a / page;
                        let hi = b.div_ceil(page);
                        for p in lo..hi {
                            if p >= first_page && p - first_page < num_pages {
                                pre_dirty_pis.push(p - first_page);
                            }
                        }
                    }
                    pre_dirty_pis.sort_unstable();
                    pre_dirty_pis.dedup();
                }
                if pre_dirty_pis.is_empty() && !need_unhashed {
                    self.uploading.store(false, Ordering::Release);
                    return;
                }
            }
        }
        let mut tiled_vec = TILED.with(|buf| buf.take());
        let ensure_tiled = |v: &mut Vec<u8>| {
            if v.len() < len {
                v.resize(len, 0);
            }
        };
        let mut run_with_phys = |in_direct_res: bool| {
        // Snapshot live wrapped spans under one `WRAPS.read()` hold instead of
        // taking `WRAPS.read()` per dirty page and per subresource.
        let wrapped_spans: Vec<(usize, usize)> = if in_direct_res {
            super::memory::wrapped_spans_in(memory, memory + len)
        } else {
            Vec::new()
        };
        let span_unwrapped = |lo: usize, hi: usize| -> bool {
            if !in_direct_res || lo >= hi {
                return false;
            }
            let idx = wrapped_spans.partition_point(|&(_, end)| end <= lo);
            !wrapped_spans.get(idx).is_some_and(|&(s, _)| s < hi)
        };
        type Band = Option<(std::ops::Range<u32>, std::ops::Range<usize>)>;
        let mut changed_pages: Vec<(usize, usize, usize, u64)> = Vec::new();
        let mut plan: Vec<(usize, Band)> = Vec::new();
        let mut first_upload_subs: Vec<usize> = Vec::new();
        if is_tracked {
            // On re-uploads, hash each touched 64 KiB page slice directly (for
            // direct reservations) or via L1-hot `PAGE_SCRATCH` first so
            // false-dirty and unchanged re-faults skip `TILED`, detiling and blits.
            let real_changed: Vec<(usize, usize)> = if tried && !pre_dirty_pis.is_empty() {
                if in_direct_res {
                    for &pi in &pre_dirty_pis {
                        let p = first_page + pi;
                        let (off_lo, off_hi) = page_range(pi);
                        if off_lo >= off_hi {
                            continue;
                        }
                        let new_hash = if st.unmapped.contains(&p) || span_unwrapped(memory + off_lo, memory + off_hi) {
                            1
                        } else {
                            // SAFETY: `with_metal_physical_read` holds a shared lock over
                            // a live committed direct Metal physical reservation.
                            let slice = unsafe {
                                std::slice::from_raw_parts((memory + off_lo) as *const u8, off_hi - off_lo)
                            };
                            hash_bytes(slice)
                        };
                        if st.page_hashes[pi] == new_hash {
                            continue;
                        }
                        changed_pages.push((pi, off_lo, off_hi, new_hash));
                    }
                } else {
                    PAGE_SCRATCH.with(|pbuf| {
                        let mut scratch = pbuf.borrow_mut();
                        if scratch.len() < page {
                            scratch.resize(page, 0);
                        }
                        for &pi in &pre_dirty_pis {
                            let p = first_page + pi;
                            let (off_lo, off_hi) = page_range(pi);
                            if off_lo >= off_hi {
                                continue;
                            }
                            let new_hash = if st.unmapped.contains(&p) {
                                1
                            } else {
                                let n = off_hi - off_lo;
                                copy_title_bytes(
                                    scratch.as_mut_ptr(),
                                    (memory + off_lo) as *const u8,
                                    n,
                                    false,
                                );
                                hash_bytes(&scratch[..n])
                            };
                            if st.page_hashes[pi] == new_hash {
                                continue;
                            }
                            changed_pages.push((pi, off_lo, off_hi, new_hash));
                        }
                    });
                }
                let mut merged: Vec<(usize, usize)> = Vec::with_capacity(changed_pages.len());
                for &(_, a, b, _) in &changed_pages {
                    match merged.last_mut() {
                        Some((_, end)) if *end >= a => *end = (*end).max(b),
                        _ => merged.push((a, b)),
                    }
                }
                merged
            } else {
                Vec::new()
            };
            let overlaps = |runs: &[(usize, usize)], a: usize, b: usize| {
                runs.iter().any(|&(f, e)| f < b && a < e)
            };
            for sub in 0..sub_count {
                let (slice, mip) = (sub as u32 / mips, sub as u32 % mips);
                if mip < min_mip {
                    continue;
                }
                let (a, b) = span(sub);
                let unmapped_all = all_pages_unmapped(&st.unmapped, memory + a, memory + b)
                    || span_unwrapped(memory + a, memory + b);
                if !tried || st.hashes[sub] == 0 {
                    if unmapped_all {
                        st.hashes[sub] = 1;
                        let p0 = (memory + a) / page;
                        let p1 = (memory + b).div_ceil(page);
                        for p in p0..p1 {
                            if p >= first_page && p - first_page < num_pages {
                                let (olo, ohi) = page_range(p - first_page);
                                if olo >= a && ohi <= b {
                                    st.page_hashes[p - first_page] = 1;
                                }
                            }
                        }
                        continue;
                    }
                    first_upload_subs.push(sub);
                    plan.push((sub, None));
                    continue;
                }
                if real_changed.is_empty() || !overlaps(&real_changed, a, b) {
                    continue;
                }
                if st.hashes[sub] == 1 && unmapped_all {
                    continue;
                }
                let depth = layout.subresource_depth(mip);
                let info = &layout.mips[mip as usize];
                if depth == 1
                    && let Some(bands) = layout.touched_row_bands(mip, slice, &real_changed, 16)
                {
                    if bands.is_empty() {
                        continue;
                    }
                    let band_rows_total: usize = bands.iter().map(|(r, _)| r.len()).sum();
                    if band_rows_total < info.height as usize {
                        for (rows, tiled_range) in bands {
                            plan.push((sub, Some((rows, tiled_range))));
                        }
                        continue;
                    }
                }
                plan.push((sub, None));
            }
        } else {
            if sum == 1 && !crate::texture::committed(memory as *const u8, len) {
                self.sum.store(1, Ordering::Relaxed);
                self.tried.store(true, Ordering::Relaxed);
                self.uploading.store(false, Ordering::Release);
                return;
            }
            for sub in 0..sub_count {
                plan.push((sub, None));
            }
        }
        if plan.is_empty() {
            if is_tracked && tried {
                for &(pi, _, _, h) in &changed_pages {
                    st.page_hashes[pi] = h;
                }
            }
            self.tried.store(true, Ordering::Relaxed);
            self.sum.store(sum, Ordering::Relaxed);
            self.uploading.store(false, Ordering::Release);
            return;
        }
        // Coalesce needed tiled spans; when inside a direct Metal physical
        // reservation with no unmapped pages in those spans, read/detile
        // directly from title memory with zero `TILED` scratch copy.
        let mut raw_spans: Vec<(usize, usize)> = Vec::with_capacity(plan.len());
        for &(sub, ref band) in &plan {
            let (a, b) = match band {
                Some((_, tr)) => (tr.start.min(len), tr.end.min(len)),
                None => span(sub),
            };
            if a < b {
                raw_spans.push((a, b));
            }
        }
        raw_spans.sort_unstable();
        let mut merged_spans: Vec<(usize, usize)> = Vec::with_capacity(raw_spans.len());
        for (a, b) in raw_spans {
            match merged_spans.last_mut() {
                Some((_, end)) if a <= *end => *end = (*end).max(b),
                _ => merged_spans.push((a, b)),
            }
        }
        let use_direct = in_direct_res
            && (st.unmapped.is_empty()
                || merged_spans.iter().all(|&(a, b)| {
                    st.unmapped
                        .range((memory + a) / page..(memory + b).div_ceil(page))
                        .next()
                        .is_none()
                }));
        let tiled: &[u8] = if use_direct {
            // SAFETY: `with_metal_physical_read` holds a shared lock over a live
            // committed direct-mapped Metal physical reservation covering `[memory, memory + len)`.
            unsafe { std::slice::from_raw_parts(memory as *const u8, len) }
        } else {
            ensure_tiled(&mut tiled_vec);
            let dst = &mut tiled_vec[..len];
            for (a, b) in merged_spans {
                read_span(dst, memory, a, b, &st.unmapped, in_direct_res);
            }
            &tiled_vec[..len]
        };
        {
            let element = layout.desc.element_bytes;
            let block_h = if format::compressed(self.format) { 4u32 } else { 1u32 };
            let level = |n: u32, mip: u32| (n >> mip).max(1);
            let mut uploaded_any = false;
            let mut failed_subs: Vec<usize> = Vec::new();
            for (sub, band) in plan {
                let (slice, mip) = (sub as u32 / mips, sub as u32 % mips);
                let info = &layout.mips[mip as usize];
                let row = u64::from(info.width) * u64::from(element);
                let rows_total = u64::from(info.height);
                let depth = layout.subresource_depth(mip);
                let image = row * rows_total;
                let sub_bytes = (image * u64::from(depth)) as usize;
                let mip_w = level(self.width, mip);
                let mip_h = level(self.height, mip);
                if let Some((rows, _)) = band {
                    let y_px = rows.start.saturating_mul(block_h);
                    let h_px = rows.end.saturating_mul(block_h).min(mip_h).saturating_sub(y_px);
                    let band_rows = rows.len();
                    let band_bytes = band_rows * row as usize;
                    if h_px > 0 && band_bytes > 0 {
                        let Some((handle, offset, ptr, saved)) = batch.alloc(band_bytes) else {
                            #[cfg(test)]
                            TEST_DETILE_FAILS.fetch_add(1, Ordering::Relaxed);
                            failed_subs.push(sub);
                            continue;
                        };
                        // SAFETY: `batch.alloc(band_bytes)` returned a unique slice of at least `band_bytes`.
                        let band_lin = unsafe { std::slice::from_raw_parts_mut(ptr, band_bytes) };
                        if let Err(e) = layout.detile_rows_band(tiled, mip, slice, band_lin, row as usize, rows.clone()) {
                            batch.rewind(saved);
                            tracing::debug!(?e, mip, slice, "metal: texture rows not detiled");
                            #[cfg(test)]
                            TEST_DETILE_FAILS.fetch_add(1, Ordering::Relaxed);
                            failed_subs.push(sub);
                            continue;
                        }
                        cmds.push(UploadCmd {
                            buf: handle,
                            offset,
                            row,
                            image: band_bytes as u64,
                            tex: self.handle,
                            mip,
                            slice,
                            origin: [0, y_px, 0],
                            size: [mip_w, h_px, 1],
                            unmap: false,
                        });
                        if self.sparse {
                            st.live[sub] = true;
                        }
                        // Sentinel 2: uploaded via partial rows, so `st.hashes[sub] == 0`
                        // ("never uploaded") does not re-upload clean subresources, while
                        // a later full-subresource touch still re-uploads rather than hash-skipping.
                        st.hashes[sub] = 2;
                        uploaded_any = true;
                        continue;
                    }
                }
                let (a, b) = span(sub);
                // When page hashing already confirmed a wholly-contained page inside
                // `[a, b)` changed on a tracked re-upload, skip re-hashing the whole subresource.
                let confirmed_by_page = tried
                    && is_tracked
                    && st.hashes[sub] != 0
                    && changed_pages.iter().any(|&(_, olo, ohi, _)| olo >= a && ohi <= b);
                let hash = if confirmed_by_page {
                    2
                } else {
                    let h = hash_bytes(&tiled[a..b]);
                    if tried && st.hashes[sub] != 2 && st.hashes[sub] == h {
                        continue;
                    }
                    if !tried && h == 1 {
                        // Fresh Metal private textures already contain zeros.
                        st.hashes[sub] = 1;
                        continue;
                    }
                    h
                };
                // A sparse texture's subresource that held no data since it
                // was last zero has no memory and reads zero already.
                if self.sparse && hash == 1 && !st.live[sub] {
                    st.hashes[sub] = 1;
                    continue;
                }
                let Some((handle, offset, ptr, saved)) = batch.alloc(sub_bytes) else {
                    #[cfg(test)]
                    TEST_DETILE_FAILS.fetch_add(1, Ordering::Relaxed);
                    failed_subs.push(sub);
                    break;
                };
                // SAFETY: `batch.alloc(sub_bytes)` returned a unique slice of at least `sub_bytes`.
                let linear = unsafe { std::slice::from_raw_parts_mut(ptr, sub_bytes) };
                let detile_res = if depth == 1 && sub_bytes >= (512 << 10) && info.height >= 128 && row > 0 {
                    // Align parallel bands to 16 rows so every band hits microtile detiling.
                    let band_rows = (info.height.div_ceil(4) + 15) & !15;
                    let chunk_bytes = band_rows as usize * row as usize;
                    linear
                        .par_chunks_mut(chunk_bytes)
                        .enumerate()
                        .try_for_each(|(bi, dst)| {
                            let r0 = bi as u32 * band_rows;
                            let r1 = (r0 + band_rows).min(info.height);
                            layout.detile_rows_band(tiled, mip, slice, dst, row as usize, r0..r1)
                        })
                } else {
                    layout.detile(tiled, mip, slice, linear, row as usize, image as usize)
                };
                if let Err(e) = detile_res {
                    batch.rewind(saved);
                    tracing::debug!(?e, mip, slice, "metal: texture not detiled");
                    #[cfg(test)]
                    TEST_DETILE_FAILS.fetch_add(1, Ordering::Relaxed);
                    failed_subs.push(sub);
                    continue;
                }
                cmds.push(UploadCmd {
                    buf: handle,
                    offset,
                    row,
                    image,
                    tex: self.handle,
                    mip,
                    slice,
                    origin: [0; 3],
                    size: [mip_w, mip_h, depth],
                    unmap: self.sparse && hash == 1,
                });
                if self.sparse {
                    st.live[sub] = hash != 1;
                }
                st.hashes[sub] = hash;
                uploaded_any = true;
            }
            if is_tracked {
                // Record page hashes for newly uploaded full subresources (only pages
                // wholly contained inside that subresource's span).
                for sub in first_upload_subs {
                    if failed_subs.contains(&sub) {
                        continue;
                    }
                    let (a, b) = span(sub);
                    let p0 = (memory + a) / page;
                    let p1 = (memory + b).div_ceil(page);
                    for p in p0..p1 {
                        if p >= first_page && p - first_page < num_pages {
                            let pi = p - first_page;
                            let (olo, ohi) = page_range(pi);
                            if olo >= a && ohi <= b {
                                st.page_hashes[pi] = if st.unmapped.contains(&p) {
                                    1
                                } else {
                                    hash_bytes(&tiled[olo..ohi])
                                };
                            }
                        }
                    }
                }
                // Commit changed page hashes unless an overlapping subresource failed.
                for &(pi, olo, ohi, h) in &changed_pages {
                    let failed = failed_subs.iter().any(|&sub| {
                        let (a, b) = span(sub);
                        olo < b && a < ohi
                    });
                    st.page_hashes[pi] = if failed { 0 } else { h };
                }
            }
            #[cfg(test)]
            if uploaded_any {
                TEST_UPLOADS.fetch_add(1, Ordering::Relaxed);
            }
            let _ = uploaded_any;
        }
        self.tried.store(true, Ordering::Relaxed);
        self.sum.store(sum, Ordering::Relaxed);
        self.uploading.store(false, Ordering::Release);
        };
        if let Some(map) = phys_map {
            run_with_phys(crate::watch::in_metal_physical_map(map, memory, len));
        } else {
            crate::watch::with_metal_physical_read(memory, len, run_with_phys);
        }
        TILED.with(|buf| {
            let mut slot = buf.borrow_mut();
            if tiled_vec.capacity() > slot.capacity() {
                *slot = tiled_vec;
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `MACBOX_TARGETS_IN_TITLE`: which placed textures an unmapping of
    /// title pages hits, and what a texture may take of the title's memory.
    #[test]
    fn unmapped_pages_take_the_placed_textures_over_them() {
        let mut placed = std::collections::BTreeMap::from([(0x1000, 0x3000), (0x4000, 0x5000), (0x9000, 0xa000)]);
        // A page inside the first, and a range that only touches the start
        // of the second (its end is exclusive) and none of the third.
        assert_eq!(placed_hits(&mut placed, &[(0x2000, 0), (0x3000, 0x1000)], 1 << 20), [0x1000]);
        assert_eq!(placed.keys().copied().collect::<Vec<_>>(), [0x4000, 0x9000], "hits leave the map");
        // One range over two of them, named twice: each once, sorted.
        assert_eq!(placed_hits(&mut placed, &[(0x4fff, 0x4002), (0x4000, 0x1000)], 1 << 20), [0x4000, 0x9000]);
        assert!(placed.is_empty());
        // Nothing placed, or nothing over the pages: no hits, map kept.
        assert!(placed_hits(&mut placed, &[(0, usize::MAX)], 1 << 20).is_empty());
        let mut placed = std::collections::BTreeMap::from([(0x1000, 0x2000)]);
        assert!(placed_hits(&mut placed, &[(0x2000, 0x1000), (0, 0x1000)], 1 << 20).is_empty());
        assert_eq!(placed.len(), 1);
        // The walk back stops `longest` below the range, and still finds a
        // placed range that long.
        let mut placed = std::collections::BTreeMap::from([(0x1000, 0x1100), (0x10_0000, 0x20_0000)]);
        assert_eq!(placed_hits(&mut placed, &[(0x1f_ffff, 0)], 0x10_0000), [0x10_0000]);

        // Two textures at one start: the longer end stays.
        let mut placed = std::collections::BTreeMap::new();
        note_placed(&mut placed, 0x1000, 0x9000);
        note_placed(&mut placed, 0x1000, 0x3000);
        note_placed(&mut placed, 0x2_0000, 0x2_1000);
        assert_eq!(placed_hits(&mut placed, &[(0x8000, 0)], 1 << 20), [0x1000]);
        assert_eq!(placed.keys().copied().collect::<Vec<_>>(), [0x2_0000]);

        // Only a section's placement heap takes a target, unless linear
        // textures over any wrapped memory were asked for.
        assert_eq!(placing_allowed(true, false), Ok(()));
        assert_eq!(placing_allowed(false, false), Err(Placing::NoSection));
        assert_eq!(placing_allowed(false, true), Ok(()));
        assert_eq!(placing_allowed(true, true), Ok(()));
        section_made(0x51);
        section_made(0x52);
        assert!(in_section(0x51) && in_section(0x52) && !in_section(0x53));
        section_gone(0x51);
        assert!(!in_section(0x51) && in_section(0x52));
        section_gone(0x52);

        // Metal's size must fit the title's own and the run of pages left.
        assert_eq!(place_limit(0x8000, 0x10000), 0x8000);
        assert_eq!(place_limit(0x8000, 0x3000), 0x3000);
        assert_eq!(place_limit(0, 0x3000), 0);

        // Taking by what a value is, not by its key: the rest stays.
        let mut map = HashMap::from([(1, (true, 7usize)), (2, (false, 7)), (3, (true, 8)), (4, (true, 7))]);
        let mut gone = take_where(&mut map, |&(placed, memory)| placed && memory == 7);
        gone.sort_unstable();
        assert_eq!(gone, [(true, 7), (true, 7)]);
        let mut left: Vec<_> = map.keys().copied().collect();
        left.sort_unstable();
        assert_eq!(left, [2, 3]);
    }

    /// With `MACBOX_TARGETS_IN_TITLE=1` in the environment (nothing to check
    /// without): a target whose memory is views of a physical section is
    /// made in the section's heap, draws and reads like any other and leaves
    /// its bytes in the title's memory; one the section has no room for, and
    /// one in memory of no section, are made in memory of their own.
    #[test]
    fn a_target_in_a_sections_memory_is_placed_there_and_any_other_is_made_apart() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        let name = "a_target_in_a_sections_memory_is_placed_there_and_any_other_is_made_apart";
        let Some(m) = super::super::metal() else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        if !targets_in_title() || !crate::watch::rosetta() {
            eprintln!("{name}: needs MACBOX_TARGETS_IN_TITLE=1 and Rosetta; nothing to check");
            return;
        }
        const PAGE: usize = 64 << 10;
        const PAGES: usize = 16;
        const RGBA8_UNORM: u32 = 28;
        let section = crate::alias::MetalPhysicalHeap::new(PAGES * PAGE).expect("a physical section");
        assert!(in_section(section.slice(0).0), "with the switch on a section fills a placement heap");
        // SAFETY: fresh pages of ours, mapped onto the section below and
        // read only when the GPU is done.
        let alloc = |len: usize| unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        let (base, plain, out) = (alloc(PAGES * PAGE), alloc(PAGES * PAGE), alloc(PAGES * PAGE));
        assert!(base != 0 && plain != 0 && out != 0);
        // The title maps the section a page at a time, side by side.
        for k in 0..PAGES {
            // SAFETY: our committed view; the section outlives it.
            assert!(unsafe { section.alias_view(base + k * PAGE, k * PAGE, PAGE) }, "alias_view page {k}");
            let (handle, offset, gpu) = section.slice(k * PAGE);
            super::super::memory::wrap_slice(base + k * PAGE, PAGE, handle, offset, gpu);
        }
        super::super::memory::wrap(plain, PAGES * PAGE);
        // SAFETY: the views and pages made above.
        let bytes = |at: usize| unsafe { std::slice::from_raw_parts_mut(at as *mut u8, PAGES * PAGE) };
        bytes(base).fill(0xa5);
        bytes(plain).fill(0xa5);

        let desc = crate::resource::test_target_desc(256, 256, RGBA8_UNORM, RENDER_TARGET);
        let title = crate::resource::texture_layout(&desc).expect("layout").size as usize;
        let [placed_before, missed_before] = placed_counts();
        // Two pages into the section: placed, over views that continue one another.
        let at = base + 2 * PAGE;
        let placed = make(at, &desc, 0).expect("a target in the section");
        assert!(placed.target && placed.placed, "a target at a section's memory is made over it (title size {title:#x})");
        // At the section's last page: no room for it there.
        let short = make(base + (PAGES - 1) * PAGE, &desc, 0).expect("a target made apart");
        assert!(!short.placed, "a target the section has no room for is made in memory of its own");
        // In memory of no section.
        let apart = make(plain, &desc, 0).expect("a target made apart");
        assert_eq!(apart.placed, targets_scattered(), "outside the sections only MACBOX_TARGETS_SCATTERED places");
        let [placed_after, missed_after] = placed_counts();
        let made_over = 1 + u64::from(apart.placed);
        assert_eq!((placed_after.0 - placed_before.0, missed_after.0 - missed_before.0), (made_over, 3 - made_over));

        // All three draw and read alike.
        let w = m.wrap(out as *const u8, PAGES * PAGE).expect("wrap");
        let errors_before = m.errors();
        let mut s = super::super::Stream::default();
        for (k, t) in [&placed, &short, &apart].iter().enumerate() {
            let clear = super::super::stream::Attachment { texture: t.handle, load: 1, store: 0, ..Default::default() };
            s.pass(&[(clear, [1.0, 0.0, 1.0, 1.0])], None, None, (256, 256), 1, 1);
            s.end_pass();
            s.barrier();
            s.download(t.handle, 0, 0, [0; 3], [256, 256, 1], w.handle, (k * 4 * PAGE) as u64, 1024, 4 * PAGE as u64);
        }
        let serial = m.submit(&mut s).expect("submit");
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial, "the GPU did not finish");
        assert_eq!(m.errors(), errors_before, "drawing into the targets made GPU errors");
        assert!(bytes(out)[..12 * PAGE].as_chunks::<4>().0.iter().all(|p| *p == [0xff, 0, 0xff, 0xff]), "every target reads what was drawn");
        // The placed one's texels are in the title's memory under it, and
        // nowhere else in the section; the one made apart left its memory alone.
        let changed = |range: std::ops::Range<usize>| bytes(base)[range].iter().filter(|&&x| x != 0xa5).count();
        let under = at - base..at - base + title;
        assert!(changed(under.clone()) >= 256 * 256 * 4, "the title's memory holds the target: {}", changed(under.clone()));
        assert_eq!(changed(0..under.start) + changed(under.end..PAGES * PAGE), 0, "nothing outside what the title gave it changed");
        if !apart.placed {
            assert!(bytes(plain).iter().all(|&x| x == 0xa5), "a target made apart leaves the title's memory alone");
        }

        m.release(w.handle);
        drop((placed, short, apart));
        super::super::memory::unwrap(base, PAGES * PAGE);
        super::super::memory::unwrap(plain, PAGES * PAGE);
        let handle = section.slice(0).0;
        drop(section);
        assert!(!in_section(handle), "a released section takes no more targets");
        // SAFETY: ours, no longer used.
        unsafe {
            VirtualFree(base as *mut _, 0, MEM_RELEASE);
            VirtualFree(plain as *mut _, 0, MEM_RELEASE);
            VirtualFree(out as *mut _, 0, MEM_RELEASE);
        }
    }

    /// `MACBOX_METAL_EVICT_CLOCK`: a texture ages by the time since the frame
    /// of its last use was presented, never by less than the frames since.
    #[test]
    fn eviction_ages_by_the_clock_when_frames_come_slowly() {
        // Without the clock: presented frames alone.
        assert_eq!(evict_age(100, 40, None), 60);
        assert_eq!(evict_age(40, 100, None), 0, "used in a later frame");
        // A frame a second: 5 frames since, 5 s since: 151 ticks of 33 ms.
        assert_eq!(evict_age(105, 100, Some(5_000)), 151);
        // 60 frames a second: the frames count, not the fewer ticks.
        assert_eq!(evict_age(160, 100, Some(1_000)), 60);

        let presents: Vec<AtomicU64> = (0..8).map(|_| AtomicU64::new(u64::MAX)).collect();
        assert_eq!(clock_since(&presents, 3, 500), None, "no present noted");
        clock_note(&presents, 3, 500);
        clock_note(&presents, 4, 1_700);
        assert_eq!(clock_since(&presents, 3, 2_700), Some(2_200));
        assert_eq!(clock_since(&presents, 4, 2_700), Some(1_000));
        // Frame 11 takes frame 3's place: frame 3's time is no longer known,
        // and its age falls back to the frames since.
        clock_note(&presents, 11, 9_000);
        assert_eq!(clock_since(&presents, 3, 9_500), None);
        assert_eq!(clock_since(&presents, 11, 9_500), Some(500));
        assert_eq!(evict_age(11, 3, clock_since(&presents, 3, 9_500)), 8);
        // The millisecond count wraps at 32 bits; the difference does not.
        clock_note(&presents, 5, u64::from(u32::MAX) - 10);
        assert_eq!(clock_since(&presents, 5, u64::from(u32::MAX) + 90), Some(100));
        // Two seconds at a frame a second make the 60 frames of the cache's
        // short age, where the frames alone would take a minute.
        clock_note(&presents, 6, 10_000);
        assert!(evict_age(8, 6, clock_since(&presents, 6, 12_000)) >= 60);
        assert!(evict_age(8, 6, None) < 60);
    }

    #[test]
    fn the_sampled_checksum_sees_a_changed_sample_and_is_never_zero() {
        let mut bytes = vec![0u8; 8192];
        let a = sampled_sum(bytes.as_ptr() as usize, bytes.len());
        bytes[256] = 1;
        let b = sampled_sum(bytes.as_ptr() as usize, bytes.len());
        assert_ne!(a, b);
        assert_ne!(a, 0);
        assert_ne!(b, 0);
    }

    #[test]
    fn bc_compressed_textures_detile_and_upload_all_mips_including_sub_block_tails() {
        let name = "bc_compressed_textures_detile_and_upload_all_mips_including_sub_block_tails";
        let Some(m) = super::super::metal() else {
            println!("SKIPPED {name}: no Metal bridge (MACBOX_METAL_DLL, WINEDLLPATH)");
            return;
        };
        // BC7_UNORM (98), BC1_UNORM (71), BC3_UNORM (77) including non-power-of-two and 1x1/2x2 mips.
        for &(dxgi, width, height, mips) in &[(98u32, 32u64, 32u32, 6u16), (71, 20, 12, 5), (77, 16, 16, 5)] {
            let res = crate::resource::test_texture(width, height, dxgi, 0);
            let (_, mut desc) = crate::resource::texture_memory(res).expect("test texture desc");
            desc.mip_levels = mips;
            let layout = crate::resource::texture_layout(&desc).expect("BC layout").planes[0].layout.clone();
            let len = (layout.size as usize).next_multiple_of(1 << 16);
            // SAFETY: a fresh allocation of ours.
            let mem = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
            assert!(!mem.is_null());
            // Fill with non-zero pattern so every mip uploads.
            // SAFETY: inside `mem`.
            unsafe {
                let s = std::slice::from_raw_parts_mut(mem, layout.size as usize);
                for (i, b) in s.iter_mut().enumerate() {
                    *b = ((i.wrapping_mul(37) ^ (i >> 5)) | 1) as u8;
                }
            }
            let tex = make(mem as usize, &desc, 0).expect("Metal BC texture");
            let mut stream = Stream::default();
            let before_fail = TEST_DETILE_FAILS.load(Ordering::Relaxed);
            let before_ok = TEST_UPLOADS.load(Ordering::Relaxed);
            let staging = tex.refresh(1, &mut stream);
            assert!(staging.is_some(), "dxgi={dxgi} {width}x{height} mips={mips} should produce staging");
            assert_eq!(TEST_DETILE_FAILS.load(Ordering::Relaxed), before_fail, "dxgi={dxgi} had detile failures");
            assert!(TEST_UPLOADS.load(Ordering::Relaxed) > before_ok, "dxgi={dxgi} should record upload");
            let errors_before = m.errors();
            let serial = m.submit(&mut stream).expect("submit BC upload");
            assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial, "BC upload timed out");
            assert_eq!(m.errors(), errors_before, "Metal rejected BC upload for dxgi={dxgi}");
            drop(staging);
            drop(tex);
            // SAFETY: ours, no longer used.
            unsafe { VirtualFree(mem.cast(), 0, MEM_RELEASE) };
        }
    }

    #[test]
    fn a_copy_bound_again_after_its_memory_changed_is_uploaded_before_the_next_submission() {
        let name = "a_copy_bound_again_after_its_memory_changed_is_uploaded_before_the_next_submission";
        let Some(m) = super::super::metal() else {
            println!("SKIPPED {name}: no Metal bridge (MACBOX_METAL_DLL, WINEDLLPATH)");
            return;
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const RGBA8_UNORM: u32 = 28;
        const LEN: usize = 64 * 64 * 4;
        let (_, desc) = crate::resource::texture_memory(crate::resource::test_texture(64, 64, RGBA8_UNORM, 1)).expect("desc");
        // SAFETY: a fresh write-watched allocation of ours, as the runtime's pools are.
        let mem = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) }
            .cast::<u8>();
        assert!(!mem.is_null());
        // SAFETY: inside `mem`; written below only while nothing guards it.
        let texels = unsafe { std::slice::from_raw_parts_mut(mem, LEN) };
        texels.fill(0x11);
        let tex = Arc::new(make(mem as usize, &desc, 0).expect("Metal texture"));
        assert!(add_slot(&tex), "a slot viewing a copy never uploaded waits for its upload");
        let read_back = |stream: &mut Stream| -> Vec<u8> {
            // SAFETY: a fresh allocation of ours.
            let out = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
            assert!(!out.is_null());
            let w = m.wrap(out, 1 << 16).expect("wrap");
            stream.download(tex.handle, 0, 0, [0; 3], [64, 64, 1], w.handle, 0, 256, 256 * 64);
            let serial = m.submit(stream).expect("submit");
            assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
            // SAFETY: the GPU is done with it.
            let bytes = unsafe { std::slice::from_raw_parts(out, LEN) }.to_vec();
            m.release(w.handle);
            // SAFETY: ours, no longer used.
            unsafe { VirtualFree(out.cast(), 0, MEM_RELEASE) };
            bytes
        };
        let frame = 1 << 40;
        let mut stream = Stream::default();
        let staging = refresh_viewed(frame, &mut stream);
        assert_eq!(read_back(&mut stream), vec![0x11; LEN], "the frame's first pass uploads");
        drop(staging);
        assert_eq!(tex.tracked_state.load(Ordering::Relaxed), 1, "write-watched memory is tracked");
        remove_slot(&tex);
        assert!(!add_slot(&tex), "nor one viewing an unchanged copy");
        for (value, unwatched) in [(0x22, false), (0x33, true)] {
            remove_slot(&tex);
            if unwatched {
                drop(tex.take_tracked());
            }
            {
                let _writing = crate::watch::writing(mem as usize, LEN);
                texels.fill(value);
            }
            assert!(add_slot(&tex), "one viewing a copy whose memory changed does (unwatched: {unwatched})");
            let mut stream = Stream::default();
            let staging = refresh_untried(frame, &mut stream);
            assert_eq!(read_back(&mut stream), vec![value; LEN], "bound again in the same frame (unwatched: {unwatched})");
            drop(staging);
        }
        assert_eq!(m.errors(), 0);
        remove_slot(&tex);
        VIEWED.write().unwrap_or_else(|e| e.into_inner()).retain(|e| !Arc::ptr_eq(&e.tex, &tex));
        drop(tex.take_tracked());
        drop(tex);
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(mem.cast(), 0, MEM_RELEASE) };
    }

    /// Copies of the same memory: what they hold beyond the largest of each
    /// start, and the part that is the same shape in another format.
    #[test]
    fn copies_of_the_same_memory_are_counted_beyond_the_largest() {
        const M: u64 = 1 << 20;
        let a = (2, 256, 256, 1, 9);
        let b = (2, 128, 128, 1, 8);
        let mut live = vec![(0x1000, 4 * M, a), (0x1000, 4 * M, a), (0x1000, M, b), (0x9000, 8 * M, a), (0x20000, 2 * M, b)];
        assert_eq!(dup_text(&mut live), "tex_dup=1(5M same=4M)");
        assert_eq!(dup_text(&mut []), "tex_dup=0(0M same=0M)");
    }
}
