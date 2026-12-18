//! Page memo (`clean::PAGE_MEMO`, or `MACBOX_PAGE_MEMO=1`): each thread
//! keeps its last page-table walk of title memory.
//!
//! Every access to title memory walks the page table (`Lower::memory`):
//! the 256 MiB region's block (a load), then the 64 KiB page's entry (a
//! second, dependent load: the copy's view index and base address). A
//! thread that walks the same page again, as a BVH walk or a loop over an
//! array does, loads the same three numbers again.
//!
//! Here each thread keeps, in a variable of its own (an internal global in
//! address space 0, which the converter keeps in registers), the address
//! bits that name the page (`hi` and `lo >> 16`) and the block, view index
//! and base its last walk found. A walk whose page is the memo's takes them
//! from there and loads nothing; any other walks and replaces the memo.
//! Accesses of four dwords or more (BVH node fetches) keep a memo of their
//! own, so that a walk's node fetches and its other reads do not evict each
//! other: two memos, six dwords each, whatever the program.
//!
//! Exact: the page table does not change while a dispatch runs (the host
//! writes it between submissions), so the memo's numbers are what the loads
//! would give. The marks of written and missed pages are made as before
//! from those numbers (a missed page marks the same bit again). A memo is a
//! thread's own, so divergence and loops need nothing: a thread reads only
//! what it stored, along whatever path it took; until its first walk the
//! memo says so (its first dword is 0, stored at the program's start).

use super::Lower;
use crate::emit::bitcode::{Bin, V, pred};

/// Dwords of a memo: valid, `hi`, `lo >> 16`, block, view index, base.
const MEMO_DWORDS: u32 = 6;

/// Whether `MACBOX_PAGE_MEMO=1` asks for the memo in every program.
pub fn env_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("MACBOX_PAGE_MEMO").is_ok_and(|v| v.trim() == "1"))
}

/// What `MACBOX_PAGE_MEMO` adds to the shader cache's key (`None` unset).
pub fn cache_salt() -> Option<&'static [u8]> {
    env_on().then_some(b"page memo".as_slice())
}

impl Lower<'_> {
    pub(super) fn page_memo_on(&self) -> bool {
        self.s.clean & crate::emit::clean::PAGE_MEMO != 0 || env_on()
    }

    /// The memo's element pointers for group `quads`, made (and its valid
    /// dword cleared) in the entry block at the first walk.
    fn page_memo(&mut self, quads: bool) -> [V; MEMO_DWORDS as usize] {
        let n = quads as usize;
        if let Some(p) = self.page_memos[n] {
            return p;
        }
        let arr = self.s.m.array(MEMO_DWORDS, self.s.t.i32);
        let g = self.s.m.private_global(&format!("page_memo{n}"), arr);
        let e = self.s.entry;
        let p: [V; MEMO_DWORDS as usize] = std::array::from_fn(|k| {
            let kk = self.s.m.i32(k as u32);
            self.s.m.element(e, g, kk)
        });
        let zero = self.s.m.i32(0);
        self.s.m.store(e, p[0], zero);
        self.page_memos[n] = Some(p);
        p
    }

    /// [`Lower::memory_page`] and [`Lower::memory_view`] through the memo:
    /// (entry, block, level-1 index, view index, base).
    pub(super) fn memory_walk_memo(&mut self, lo: V, hi: V, quads: bool) -> (V, V, V, V, V) {
        let p = self.page_memo(quads);
        let c = self.cur;
        let k = |l: &mut Self, x: u32| l.s.m.i32(x);
        let [ok_m, hi_m, klo_m, block_m, view_m, start_m] = p.map(|ptr| self.s.m.load(c, ptr));
        let (k16, zero) = (k(self, 16), k(self, 0));
        let klo = self.s.m.bin(c, Bin::LShr, lo, k16);
        let valid = self.s.m.cmp(c, pred::NE, ok_m, zero);
        let same_hi = self.s.m.cmp(c, pred::EQ, hi_m, hi);
        let same_lo = self.s.m.cmp(c, pred::EQ, klo_m, klo);
        let same = self.s.m.bin(c, Bin::And, same_hi, same_lo);
        let hit = self.s.m.bin(c, Bin::And, valid, same);
        let t = self.s.m.bool(true);
        let walk = self.s.m.bin(c, Bin::Xor, hit, t);
        let at = self.begin_guarded(Some(walk));
        let (entry_w, block_w, _) = self.memory_page(lo, hi);
        let (view_w, start_w) = self.memory_view(entry_w);
        let w = self.cur;
        let one = k(self, 1);
        for (ptr, v) in p.into_iter().zip([one, hi, klo, block_w, view_w, start_w]) {
            self.s.m.store(w, ptr, v);
        }
        let [block, view, start] =
            self.end_guarded(at, &[(block_w, block_m), (view_w, view_m), (start_w, start_m)])[..]
        else {
            unreachable!("three values in, three out")
        };
        // The entry and level-1 index from the block, as `memory_page`.
        let c = self.cur;
        let (k4, k28, k256, k12, mask) = (k(self, 4), k(self, 28), k(self, 256), k(self, 12), k(self, 0xFFF));
        let top = self.s.m.bin(c, Bin::Shl, hi, k4);
        let low = self.s.m.bin(c, Bin::LShr, lo, k28);
        let l1 = self.s.m.bin(c, Bin::Or, top, low);
        let inside = self.s.m.cmp(c, pred::IULT, hi, k256);
        let l1 = self.s.m.select(c, inside, l1, zero);
        let page = self.s.m.bin(c, Bin::LShr, lo, k16);
        let page = self.s.m.bin(c, Bin::And, page, mask);
        let entry = self.s.m.bin(c, Bin::Shl, block, k12);
        let entry = self.s.m.bin(c, Bin::Or, entry, page);
        (entry, block, l1, view, start)
    }
}
