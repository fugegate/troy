//! Mac: a native Metal Shading Language backend (`MACBOX_SHADER_BACKEND=msl`,
//! `emit::Options::msl`).
//!
//! A finished compute module (after the clean-up passes, the very module the
//! DXIL path writes and the tests' interpreter runs) is written as MSL
//! source ([`emit::Emitter`]), which goes in the container as an `MSL0`
//! part next to the DXIL. The Metal bridge compiles that source with
//! `newLibraryWithSource` instead of handing the DXIL to Apple's converter;
//! a program the emitter cannot write (an operation it does not know yet)
//! carries no part and goes the DXIL way, unchanged. Resources are bound as
//! the converter binds them, so the host binds both alike; the host adds the
//! root arguments' offsets to the source ([`prelude`], [`with_prelude`])
//! when it makes the pipeline, from the root signature it gives it.
//!
//! The `MSL0` part: four little-endian words (magic `MSL0`, flags: bit 0
//! the prelude is in, then the thread-group size's x, y and z), then the
//! source in UTF-8.

mod cfg;
mod emit;
#[cfg(test)]
pub(crate) mod listing;
mod ops;
#[cfg(test)]
pub(crate) mod plan;

use std::cell::{Cell, RefCell};

use super::Module;

thread_local! {
    static WANTED: Cell<bool> = const { Cell::new(false) };
    /// What [`finished`] made for the last module on this thread.
    static MADE: RefCell<Option<Result<String, String>>> = const { RefCell::new(None) };
    #[cfg(test)]
    static LISTINGS: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    #[cfg(test)]
    static LISTING: Cell<bool> = const { Cell::new(false) };
}

/// The modules made on this thread are written as MSL too, while it lives.
pub(crate) struct Scope(bool);

impl Scope {
    pub(crate) fn new(on: bool) -> Self {
        Scope(WANTED.replace(on))
    }
}

impl Drop for Scope {
    fn drop(&mut self) {
        WANTED.set(self.0);
    }
}

/// Tests: keeps the listing of every module finished on this thread.
#[cfg(test)]
pub(crate) fn arm_listing(on: bool) {
    LISTING.set(on);
    LISTINGS.with(|l| l.borrow_mut().clear());
}

#[cfg(test)]
pub(crate) fn take_listings() -> Vec<String> {
    LISTINGS.with(|l| std::mem::take(&mut *l.borrow_mut()))
}

/// What the last module finished on this thread became: its source, or why
/// it has none (kept for [`take_outcomes`] in tests).
pub(crate) fn take_made() -> Option<Result<String, String>> {
    let made = MADE.with(|m| m.borrow_mut().take());
    #[cfg(test)]
    if let Some(m) = &made {
        OUTCOMES.with(|o| o.borrow_mut().push(m.clone()));
    }
    made
}

#[cfg(test)]
thread_local! {
    static PLAN: RefCell<Vec<plan::HeapUse>> = const { RefCell::new(Vec::new()) };
}

/// Tests: the heap views of the last module finished on this thread.
#[cfg(test)]
pub(crate) fn take_plan() -> Vec<plan::HeapUse> {
    PLAN.with(|p| std::mem::take(&mut *p.borrow_mut()))
}

#[cfg(test)]
thread_local! {
    static OUTCOMES: RefCell<Vec<Result<String, String>>> = const { RefCell::new(Vec::new()) };
}

/// Tests: what every module finished on this thread since the last call
/// became.
#[cfg(test)]
pub(crate) fn take_outcomes() -> Vec<Result<String, String>> {
    OUTCOMES.with(|o| std::mem::take(&mut *o.borrow_mut()))
}

/// Called for a finished module: compute modules (`threads`) are written.
pub(crate) fn finished(m: &Module, threads: Option<[u32; 3]>, compute: bool) {
    #[cfg(test)]
    if LISTING.get() {
        LISTINGS.with(|l| l.borrow_mut().push(listing::listing(m)));
    }
    if !WANTED.get() {
        return;
    }
    let made = match threads {
        Some(t) if compute => write(m, t),
        _ => Err("not a compute program".into()),
    };
    #[cfg(test)]
    PLAN.with(|p| *p.borrow_mut() = plan::heap_uses(m));
    MADE.with(|x| *x.borrow_mut() = Some(made));
}

const HEADER: &str = r#"#include <metal_stdlib>
using namespace metal;
struct MBBuf { device uchar* va; ulong tex; ulong meta; };
template <typename T> struct MBTex { device uchar* va; T t; ulong meta; };
struct MBSamp { sampler s; ulong v; ulong meta; };
struct MBPtr { device uchar* p; };
struct MBSamplers { constant MBSamp* p; };
static inline float mb_saturate(float x) { return fast::saturate(x); }
static inline float mb_frc(float x) { return fast::fract(x); }
static inline float mb_mad_split(float a, float b, float c) { float p = a * b; return p + c; }
// Bounds-checked buffer access, as Apple's converter does it (its flag 1):
// one compare an access, the first dword's last byte against the view's
// size; past it the access goes through a null base (reads give 0). The
// size (the same in every lane) goes through `simd_broadcast_first`: the
// compiler does not move such operations out of loops, so each check stays
// by its load (hoisted, each held a pointer of its own across the loop:
// +33% on the costliest programs; so +9%).
static inline device uint* mb_in(device uchar* p, uint n, uint b) { return (device uint*)(simd_broadcast_first(n) > b + 3u ? p : (device uchar*)nullptr); }
static inline float mb_nz(float x) { return isnan(x) ? 0.0f : x; }
static inline uint mb_ubfe(uint w, uint o, uint v) {
  w &= 31u; o &= 31u;
  if (w == 0u) return 0u;
  if (w + o < 32u) return (v << (32u - w - o)) >> (32u - w);
  return v >> o;
}
static inline uint mb_ibfe(uint w, uint o, uint v) {
  w &= 31u; o &= 31u;
  if (w == 0u) return 0u;
  if (w + o < 32u) return uint(int(v << (32u - w - o)) >> (32u - w));
  return uint(int(v) >> o);
}
static inline uint mb_bfi(uint w, uint o, uint v, uint r) {
  w &= 31u; o &= 31u;
  uint mask = ((1u << w) - 1u) << o;
  return ((v << o) & mask) | (r & ~mask);
}
"#;

/// The entry point's name in the source.
pub const ENTRY: &str = "macbox_main";

fn write(m: &Module, threads: [u32; 3]) -> Result<String, String> {
    let mut e = emit::Emitter::new(m)?;
    let (decls, body) = e.run()?;
    let total = threads.iter().product::<u32>().clamp(1, 1024);
    let mut s = String::with_capacity(body.len() + decls.len() + 4096);
    s.push_str(HEADER);
    s.push_str(e.struct_decls());
    s.push_str(e.globals_decl());
    s.push_str(&format!(
        "[[max_total_threads_per_threadgroup({total})]]\nkernel void {ENTRY}(\n  constant MBTex<texture2d<float>>* mb_heap_t [[buffer(0)]],\n  constant MBSamp* mb_sheap [[buffer(1)]],\n  constant uchar* mb_root [[buffer(2)]],\n  uint3 mb_tid [[thread_position_in_grid]],\n  uint3 mb_gid [[threadgroup_position_in_grid]],\n  uint3 mb_ltid [[thread_position_in_threadgroup]],\n  uint mb_lidx [[thread_index_in_threadgroup]],\n  uint mb_lane [[thread_index_in_simdgroup]])\n{{\n  constant MBBuf* mb_heap = (constant MBBuf*)mb_heap_t;\n  uint mb_jump = 0u;\n"
    ));
    s.push_str(e.locals_decl());
    s.push_str(&decls);
    s.push_str(&body);
    s.push_str("}\n");
    Ok(s)
}

/// The `MSL0` part for `source` of a program of `threads` threads a group.
pub(crate) fn part(source: &str, threads: [u32; 3]) -> Vec<u8> {
    let mut p = Vec::with_capacity(20 + source.len());
    p.extend(b"MSL0");
    p.extend(0u32.to_le_bytes());
    for t in threads {
        p.extend(t.to_le_bytes());
    }
    p.extend(source.as_bytes());
    p
}

/// The macros the source reads its root arguments' offsets from, for the
/// root signature `root` (one stage's, as the pipeline gets it): as Apple's
/// converter lays out its top-level argument buffer, 4 bytes a constant,
/// then 8 for each root view at an 8-byte boundary; then the static
/// samplers' table.
pub fn prelude(root: &crate::emit::root::RootLayout) -> String {
    use crate::emit::root::ParamKind;
    let mut s = String::new();
    let mut off = 0u32;
    for p in &root.params {
        match p.kind {
            ParamKind::Constants { dwords } => {
                s.push_str(&format!("#define MB_ROOT_2_{}_{} {off}\n", p.space, p.register));
                off += dwords * 4;
            }
            kind => {
                off = off.next_multiple_of(8);
                let class = match kind {
                    ParamKind::Srv => 0,
                    ParamKind::Uav => 1,
                    _ => 2,
                };
                s.push_str(&format!("#define MB_ROOT_{class}_{}_{} {off}\n", p.space, p.register));
                off += 8;
            }
        }
    }
    if !root.samplers.is_empty() {
        off = off.next_multiple_of(8);
        s.push_str(&format!("#define MB_SAMPLERS {off}\n"));
    }
    s
}

/// The `MSL0` part of a translated container: its thread-group size and
/// source, whether the prelude is in, if it has one.
pub fn source_of(container: &[u8]) -> Option<([u32; 3], bool, &str)> {
    let c = crate::dxbc::Container::parse(container).ok()?;
    let p = c.part(crate::dxbc::FourCC(*b"MSL0"))?.data;
    if p.len() < 20 || &p[..4] != b"MSL0" {
        return None;
    }
    let w = |k: usize| u32::from_le_bytes(p[k..k + 4].try_into().unwrap());
    let src = std::str::from_utf8(&p[20..]).ok()?;
    Some(([w(8), w(12), w(16)], w(4) & 1 != 0, src))
}

/// `container` with the prelude for `root` put in its `MSL0` part's source
/// (once), or `None` if it has no such part.
pub fn with_prelude(container: &[u8], root: &crate::emit::root::RootLayout) -> Option<Vec<u8>> {
    let (threads, done, src) = source_of(container)?;
    if done {
        return Some(container.to_vec());
    }
    let mut p = part(&format!("{}{src}", prelude(root)), threads);
    p[4] |= 1;
    set_part(container, *b"MSL0", Some(&p))
}

/// `container` without its `MSL0` part (for the DXIL way).
pub fn without_source(container: &[u8]) -> Vec<u8> {
    set_part(container, *b"MSL0", None).unwrap_or_else(|| container.to_vec())
}

/// `container` with its part `fourcc` replaced by `data` (or left out), the
/// container's hash made again; `None` if it is no container or has no such
/// part.
fn set_part(container: &[u8], fourcc: [u8; 4], data: Option<&[u8]>) -> Option<Vec<u8>> {
    let word = |at: usize| -> Option<usize> { Some(u32::from_le_bytes(container.get(at..at + 4)?.try_into().ok()?) as usize) };
    if container.get(..4) != Some(b"DXBC") || word(24) != Some(container.len()) {
        return None;
    }
    let count = word(28)?;
    let mut parts: Vec<([u8; 4], &[u8])> = Vec::with_capacity(count);
    let mut found = false;
    for i in 0..count {
        let at = word(32 + 4 * i)?;
        let size = word(at + 4)?;
        let part = container.get(at + 8..at + 8 + size)?;
        let f: [u8; 4] = container[at..at + 4].try_into().ok()?;
        if f == fourcc {
            found = true;
            if let Some(d) = data {
                parts.push((f, d));
            }
        } else {
            parts.push((f, part));
        }
    }
    if !found {
        return None;
    }
    let refs: Vec<(&[u8; 4], &[u8])> = parts.iter().map(|(f, d)| (f, *d)).collect();
    Some(crate::emit::container::build(&refs))
}
