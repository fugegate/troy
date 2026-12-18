//! When each 64 KiB page of the title's address space last had physical
//! pages mapped to it or taken from it, for crash reports
//! (`gdk_loader::note_addresses_with`): a title that faults on a null it
//! read out of its own data still holds the pointer to that data in a
//! register, and whether that memory was mapped, unmapped or made zero
//! pages a moment before says whether a mapping change gave it the null.
//!
//! One word a page, in a table indexed by the low 16 bits of the page's
//! number (a page 4 GiB away takes the same word; the word says whose it
//! is). A change is one store a page, and a crash report reads the table
//! without a lock.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use super::PAGE;

const SLOTS: usize = 1 << 16;
/// Per page: its number (32 bits), the change (2 bits), and when, in
/// milliseconds since the first change (30 bits: twelve days, then it stays).
static TABLE: [AtomicU64; SLOTS] = [const { AtomicU64::new(0) }; SLOTS];
/// When the first change was noted.
static START: OnceLock<Instant> = OnceLock::new();

const MS_MAX: u64 = (1 << 30) - 1;

/// What last happened to a page's mapping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Change {
    /// Physical pages were mapped there.
    Mapped = 1,
    /// Its physical pages were unmapped: nothing is there, or the next
    /// mapping is about to go over it.
    Unmapped = 2,
    /// Its physical pages were taken away and zero pages of the title's
    /// own left in their place: reads give zeros, not a fault.
    Detached = 3,
}

impl Change {
    pub(super) fn as_str(self) -> &'static str {
        match self {
            Change::Mapped => "mapped",
            Change::Unmapped => "unmapped",
            Change::Detached => "unmapped and left as zero pages",
        }
    }
}

/// Notes `change` for the pages of `[base, base + len)`, now.
pub(super) fn note(base: usize, len: usize, change: Change) {
    let ms = START.get_or_init(Instant::now).elapsed().as_millis() as u64;
    note_at(&TABLE, base, len, change, ms);
}

fn note_at(table: &[AtomicU64], base: usize, len: usize, change: Change, ms: u64) {
    let first = base / PAGE;
    for page in first..first + len.div_ceil(PAGE) {
        // A page number past 32 bits is no address of the title's.
        if let Ok(tag) = u32::try_from(page) {
            let word = u64::from(tag) << 32 | (change as u64) << 30 | ms.min(MS_MAX);
            table[page & (table.len() - 1)].store(word, Ordering::Relaxed);
        }
    }
}

/// The last change to the page holding `address` and how many milliseconds
/// ago, if one was noted. For a thread stopped in an exception: takes no
/// lock, starts nothing, and takes nothing from the heap.
pub(super) fn last(address: usize) -> Option<(Change, u64)> {
    let now = START.get()?.elapsed().as_millis() as u64;
    last_at(&TABLE, address, now)
}

fn last_at(table: &[AtomicU64], address: usize, now_ms: u64) -> Option<(Change, u64)> {
    let page = address / PAGE;
    let word = table[page & (table.len() - 1)].load(Ordering::Relaxed);
    if word >> 32 != page as u64 {
        return None;
    }
    let change = match (word >> 30) & 3 {
        1 => Change::Mapped,
        2 => Change::Unmapped,
        3 => Change::Detached,
        _ => return None,
    };
    Some((change, now_ms.min(MS_MAX).saturating_sub(word & MS_MAX)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table() -> Vec<AtomicU64> {
        (0..16).map(|_| AtomicU64::new(0)).collect()
    }

    #[test]
    fn a_page_reports_its_last_change_and_how_long_ago() {
        let t = table();
        assert_eq!(last_at(&t, 0x1_4000_0000, 50), None, "nothing noted yet");
        // Three pages mapped at 100 ms; the middle one unmapped at 250 ms.
        note_at(&t, 0x1_4000_0000, 3 * PAGE, Change::Mapped, 100);
        note_at(&t, 0x1_4001_0000, PAGE, Change::Detached, 250);
        assert_eq!(last_at(&t, 0x1_4000_0000, 1000), Some((Change::Mapped, 900)));
        assert_eq!(last_at(&t, 0x1_4000_ffff, 1000), Some((Change::Mapped, 900)), "any address in the page");
        assert_eq!(last_at(&t, 0x1_4001_0008, 1000), Some((Change::Detached, 750)));
        assert_eq!(last_at(&t, 0x1_4002_0000, 100), Some((Change::Mapped, 0)));
        assert_eq!(last_at(&t, 0x1_4003_0000, 1000), None, "the page after them");
        // Mapped again: the newest change is the one reported.
        note_at(&t, 0x1_4001_0000, PAGE, Change::Mapped, 400);
        assert_eq!(last_at(&t, 0x1_4001_0000, 1000), Some((Change::Mapped, 600)));
        note_at(&t, 0x1_4001_0000, PAGE, Change::Unmapped, 500);
        assert_eq!(last_at(&t, 0x1_4001_0000, 1000), Some((Change::Unmapped, 500)));
    }

    #[test]
    fn a_word_taken_by_another_page_says_nothing_about_this_one() {
        let t = table();
        note_at(&t, 0x1_4000_0000, PAGE, Change::Mapped, 10);
        // 16 pages on (this table's size) is the same word.
        note_at(&t, 0x1_4000_0000 + 16 * PAGE, PAGE, Change::Unmapped, 20);
        assert_eq!(last_at(&t, 0x1_4000_0000, 30), None);
        assert_eq!(last_at(&t, 0x1_4000_0000 + 16 * PAGE, 30), Some((Change::Unmapped, 10)));
    }

    #[test]
    fn a_length_that_is_no_whole_page_notes_the_page_it_ends_in_and_times_stop_at_their_limit() {
        let t = table();
        note_at(&t, 0x2_0000, PAGE + 1, Change::Mapped, u64::MAX);
        assert_eq!(last_at(&t, 0x3_0000, u64::MAX), Some((Change::Mapped, 0)));
        note_at(&t, 0x2_0000, 0, Change::Unmapped, 5);
        assert_eq!(last_at(&t, 0x2_0000, MS_MAX), Some((Change::Mapped, 0)), "no bytes: no page");
        // An address no title has: not noted, and the table is not touched.
        note_at(&t, usize::MAX - 2 * PAGE, PAGE, Change::Mapped, 5);
        assert!(t.iter().filter(|w| w.load(Ordering::Relaxed) != 0).count() == 2);
    }

    #[test]
    fn changes_noted_now_are_read_back_through_the_shared_table() {
        // High in the address space, where no other test maps.
        let at = 0x7ff0_1234_0000usize;
        note(at, 2 * PAGE, Change::Detached);
        let (change, ago) = last(at + PAGE + 8).expect("noted");
        assert_eq!(change, Change::Detached);
        assert!(ago < 60_000, "{ago}");
        assert_eq!(Change::Detached.as_str(), "unmapped and left as zero pages");
    }
}
