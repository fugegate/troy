//! Render-pass attachment traffic: a census, dead stores and clears kept
//! pending across unrelated passes, each behind its own switch (all off by
//! default).
//!
//! - `MACBOX_METAL_PASS_CENSUS=1` logs every 10 s, per frame, what the
//!   passes load and store and what each rule below would remove.
//! - `MACBOX_METAL_DEAD_STORES=1`: a pass's attachment store becomes
//!   `MTLStoreActionDontCare` (the pass's words are rewritten in place)
//!   once the same plane is fully overwritten (a clear folded into a later
//!   pass, a clear-only pass, or a discarded load), with nothing in between
//!   able to read it. In D3D12 a render target or depth plane is read only
//!   by a pass that loads it, or after a barrier, copy or resolve that names
//!   it; any of those, any global barrier or sync, a raw memory copy, a
//!   depth-twin sync, a partial overlap, and the end of the list keep the
//!   store. Textures made over title memory are left alone: other resources
//!   can alias their bytes.
//! - `MACBOX_METAL_KEEP_CLEARS=1`: a deferred clear the next pass does not
//!   use stays pending, in place of becoming a clear-only pass of its own
//!   (a store, plus a load in the texture's own pass later). It is still
//!   emitted, in order, before anything that could see the texture: a pass
//!   using it any other way, a barrier, copy or resolve naming it, any
//!   global barrier or sync, a raw memory copy, and the end of the list.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::metal::stream::{Kind, Stream};
use crate::metal::Handle;

fn flag(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| v.trim() == "1")
}

pub(super) fn census() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| flag("MACBOX_METAL_PASS_CENSUS"))
}

pub(super) fn dead_stores() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = flag("MACBOX_METAL_DEAD_STORES");
        if on {
            tracing::info!("MACBOX_METAL_DEAD_STORES=1: attachment stores fully overwritten before any read are not made");
        }
        on
    })
}

pub(super) fn keep_clears() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = flag("MACBOX_METAL_KEEP_CLEARS");
        if on {
            tracing::info!("MACBOX_METAL_KEEP_CLEARS=1: deferred clears stay pending across passes that do not use their textures and across compute dispatches");
        }
        on
    })
}

/// Whether the tracker does anything.
pub(super) fn on() -> bool {
    census() || dead_stores() || keep_clears()
}

/// One attachment plane of a pass: colour slot 0..=7, depth 8, stencil 9.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Plane {
    pub(super) handle: Handle,
    pub(super) level: u16,
    pub(super) slice: u16,
    pub(super) layers: u32,
    pub(super) plane: u8,
    pub(super) size: (u32, u32),
    pub(super) load: u8,
    pub(super) store: u8,
    /// Index of the plane's actions word in the stream.
    pub(super) word: usize,
    /// Made over title memory: other resources may alias it.
    pub(super) placed: bool,
}

impl Plane {
    fn same_place(&self, o: &Plane) -> bool {
        self.handle == o.handle
            && self.level == o.level
            && self.slice == o.slice
            && self.layers == o.layers
            && self.plane == o.plane
            && self.size == o.size
    }

    fn px(&self) -> u64 {
        u64::from(self.size.0) * u64::from(self.size.1) * u64::from(self.layers.max(1))
    }
}

/// Word index of the actions word of `plane` in a pass whose header is at `at`.
pub(super) fn actions_word(at: usize, plane: u8) -> usize {
    at + 1
        + match plane {
            0..=7 => 5 * plane as usize + 2,
            8 => 42,
            _ => 46,
        }
}

// Census counters, summed over the 10 s window.
#[derive(Clone, Copy)]
#[repr(usize)]
enum C {
    Passes,
    Loads,
    LoadPx,
    Stores,
    StorePx,
    ClearPasses,
    ClearPassPx,
    EmptyNoClear,
    EmptyNoClearPx,
    Dead,
    DeadPx,
    StartFlushed,
    StartFlushedPx,
    Foldable,
    FoldablePx,
    KeptPending,
    KeptAtDispatch,
    RoDepthLoadPx,
    Discards,
    N,
}

static COUNTS: [AtomicU64; C::N as usize] = [const { AtomicU64::new(0) }; C::N as usize];

fn add(c: C, v: u64) {
    COUNTS[c as usize].fetch_add(v, Ordering::Relaxed);
}

/// A whole-texture `DiscardResource` (census only).
pub(super) fn note_discard() {
    if census() {
        add(C::Discards, 1);
        report();
    }
}

/// A depth plane its view declares read-only, loaded (what
/// `MACBOX_METAL_RO_DEPTH_STORE` would not store; census only).
pub(super) fn note_read_only_depth(px: u64) {
    if census() {
        add(C::RoDepthLoadPx, px);
    }
}

/// A clear `MACBOX_METAL_KEEP_CLEARS` kept pending past a pass.
pub(super) fn note_kept_at_dispatch(n: usize) {
    if census() {
        add(C::KeptAtDispatch, n as u64);
    }
}

pub(super) fn note_kept(n: u64) {
    if census() {
        add(C::KeptPending, n);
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
    let n = |i: C| c[i as usize];
    let mpx = |i: C| c[i as usize] / 1e6;
    tracing::info!(
        frames,
        passes = format_args!("{:.1}", n(C::Passes)),
        loads = format_args!("{:.1}/{:.2}Mpx", n(C::Loads), mpx(C::LoadPx)),
        stores = format_args!("{:.1}/{:.2}Mpx", n(C::Stores), mpx(C::StorePx)),
        clear_only_passes = format_args!("{:.1}/{:.2}Mpx", n(C::ClearPasses), mpx(C::ClearPassPx)),
        empty_no_clear = format_args!("{:.1}/{:.2}Mpx", n(C::EmptyNoClear), mpx(C::EmptyNoClearPx)),
        dead_stores = format_args!("{:.1}/{:.2}Mpx", n(C::Dead), mpx(C::DeadPx)),
        clears_flushed_at_pass_start = format_args!("{:.1}/{:.2}Mpx", n(C::StartFlushed), mpx(C::StartFlushedPx)),
        foldable = format_args!("{:.1}/{:.2}Mpx", n(C::Foldable), mpx(C::FoldablePx)),
        kept_pending = format_args!("{:.1}", n(C::KeptPending)),
        kept_at_dispatch = format_args!("{:.1}", n(C::KeptAtDispatch)),
        ro_depth_load = format_args!("{:.2}Mpx", mpx(C::RoDepthLoadPx)),
        discards = format_args!("{:.1}", n(C::Discards)),
        "metal: pass census (per frame)"
    );
}

/// Per recording: the open pass's planes, stored planes that may yet turn
/// out dead, and clears flushed only because some other pass began.
#[derive(Default)]
pub(super) struct Tracker {
    open_at: Option<usize>,
    open: Vec<Plane>,
    stored: Vec<Plane>,
    folds: Vec<Plane>,
}

impl Tracker {
    /// A pass opened at word `at` with `planes`.
    pub(super) fn begin(&mut self, stream: &mut Stream, at: usize, planes: Vec<Plane>) {
        let count = census();
        if count {
            add(C::Passes, 1);
        }
        for p in &planes {
            if count && p.load == 0 {
                add(C::Loads, 1);
                add(C::LoadPx, p.px());
            }
            // A full overwrite of a stored plane: its store was dead.
            let mut i = 0;
            while i < self.stored.len() {
                let s = self.stored[i];
                if s.handle != p.handle {
                    i += 1;
                    continue;
                }
                if p.load != 0 && s.same_place(p) && !s.placed {
                    if count {
                        add(C::Dead, 1);
                        add(C::DeadPx, s.px());
                    }
                    if dead_stores() {
                        stream.set_store_none(s.word);
                    }
                }
                self.stored.swap_remove(i);
            }
            let mut i = 0;
            while i < self.folds.len() {
                let f = self.folds[i];
                if f.handle != p.handle {
                    i += 1;
                    continue;
                }
                if count && p.load == 0 && f.same_place(p) {
                    add(C::Foldable, 1);
                    add(C::FoldablePx, f.px() + p.px());
                }
                self.folds.swap_remove(i);
            }
        }
        self.open_at = Some(at);
        self.open = planes;
    }

    /// The open pass ended (its `EndPass` is the stream's last command).
    /// `clear_only`: a pass the recorder made for clears alone.
    pub(super) fn end(&mut self, words: &[u64], clear_only: bool) {
        let Some(at) = self.open_at.take() else { return };
        let planes = std::mem::take(&mut self.open);
        if census() {
            let px: u64 = planes.iter().map(Plane::px).sum();
            if clear_only {
                add(C::ClearPasses, 1);
                add(C::ClearPassPx, px);
            } else if planes.iter().all(|p| p.load != 1) && drew_nothing(words, at) {
                add(C::EmptyNoClear, 1);
                add(C::EmptyNoClearPx, px);
            }
            for p in planes.iter().filter(|p| p.store == 0) {
                add(C::Stores, 1);
                add(C::StorePx, p.px());
            }
            report();
        }
        for p in planes.iter().filter(|p| p.store == 0 && !p.placed) {
            self.stored.push(*p);
        }
    }

    /// Clears flushed when a pass began that does not use their textures.
    pub(super) fn flushed_at_pass_start(&mut self, planes: &[Plane]) {
        if !census() {
            return;
        }
        for p in planes {
            add(C::StartFlushed, 1);
            add(C::StartFlushedPx, p.px());
            self.folds.push(*p);
        }
    }

    /// Something may read or write `handle` outside a pass.
    pub(super) fn touch(&mut self, handle: Handle) {
        self.stored.retain(|s| s.handle != handle);
        self.folds.retain(|s| s.handle != handle);
    }

    /// Something may read or write anything.
    pub(super) fn touch_all(&mut self) {
        self.stored.clear();
        self.folds.clear();
    }
}

/// Whether the pass from header word `at` to the end of `words` holds only
/// state commands (no draw, query, barrier or anything else with effects).
fn drew_nothing(words: &[u64], at: usize) -> bool {
    let mut i = at;
    while i < words.len() {
        let h = words[i];
        let kind = h & 0xffff;
        let len = ((h >> 16) & 0xffff) as usize;
        if len == 0 {
            return false;
        }
        let state = kind == Kind::Pass as u64
            || kind == Kind::EndPass as u64
            || kind == Kind::RenderPipeline as u64
            || kind == Kind::Raster as u64
            || kind == Kind::Viewports as u64
            || kind == Kind::Scissors as u64
            || kind == Kind::BlendColor as u64
            || kind == Kind::StencilRef as u64
            || kind == Kind::Args as u64
            || kind == Kind::VertexBuffers as u64;
        if !state {
            return false;
        }
        i += len;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plane(handle: Handle, load: u8, store: u8, word: usize) -> Plane {
        Plane { handle, level: 0, slice: 0, layers: 1, plane: 0, size: (64, 32), load, store, word, placed: false }
    }

    #[test]
    fn actions_words_sit_where_the_pass_puts_them() {
        assert_eq!(actions_word(10, 0), 13);
        assert_eq!(actions_word(10, 7), 48);
        assert_eq!(actions_word(10, 8), 53);
        assert_eq!(actions_word(10, 9), 57);
    }

    #[test]
    fn a_store_overwritten_before_any_read_is_found_and_touches_keep_it() {
        let mut t = Tracker::default();
        let mut s = Stream::default();
        t.begin(&mut s, 0, vec![plane(7, 0, 0, 3)]);
        t.end(&[], false);
        assert_eq!(t.stored.len(), 1);
        // A clear of the same plane: dead, and no longer tracked.
        t.begin(&mut s, 0, vec![plane(7, 1, 0, 3)]);
        assert!(t.stored.is_empty());
        t.end(&[], false);
        // A barrier naming it keeps the next store.
        t.touch(7);
        assert!(t.stored.is_empty());
        // A load reads it.
        t.begin(&mut s, 0, vec![plane(7, 0, 0, 3)]);
        t.end(&[], false);
        t.begin(&mut s, 0, vec![plane(7, 0, 0, 3)]);
        assert!(t.stored.is_empty());
    }

    #[test]
    fn a_partial_overwrite_or_placed_texture_keeps_its_store() {
        let mut t = Tracker::default();
        let mut s = Stream::default();
        let mut p = plane(9, 0, 0, 3);
        t.begin(&mut s, 0, vec![p]);
        t.end(&[], false);
        let mut smaller = plane(9, 1, 0, 3);
        smaller.size = (32, 32);
        t.begin(&mut s, 0, vec![smaller]);
        assert!(t.stored.is_empty());
        t.end(&[], false);
        p.placed = true;
        t.begin(&mut s, 0, vec![p]);
        t.end(&[], false);
        assert!(t.stored.iter().all(|s| s.handle != 9 || !s.placed));
    }

    #[test]
    fn only_state_commands_make_an_empty_pass() {
        let w = |kind: Kind, len: u64| kind as u64 | len << 16;
        let words = vec![w(Kind::Pass, 1), w(Kind::Viewports, 1), w(Kind::EndPass, 1)];
        assert!(drew_nothing(&words, 0));
        let words = vec![w(Kind::Pass, 1), w(Kind::Draw, 1), w(Kind::EndPass, 1)];
        assert!(!drew_nothing(&words, 0));
    }
}
