//! `MACBOX_PHYSICAL_MAP_STATS=1`: how much of each physical-page section the
//! title maps, logged every few seconds while it maps pages: the bytes
//! mapped now, the peak, the bytes ever mapped, and how many 64 MiB and
//! 256 MiB chunks of the section hold a mapped page (what a section split
//! into separately resident chunks would keep resident). Default `0`.

use std::collections::HashMap;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use super::PAGE;

/// Chunk sizes reported, in pages: 64 MiB and 256 MiB.
const CHUNKS: [usize; 2] = [(64 << 20) / PAGE, (256 << 20) / PAGE];
const EVERY: Duration = Duration::from_secs(5);

pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = setting(std::env::var("MACBOX_PHYSICAL_MAP_STATS").ok().as_deref());
        if on {
            tracing::info!("MACBOX_PHYSICAL_MAP_STATS=1: physical section mapping is logged every 5 s");
        }
        on
    })
}

fn setting(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("1"))
}

/// One section's counts, by page index.
#[derive(Debug, Default)]
struct Section {
    pages: usize,
    /// Pages mapped at least once, one bit each.
    ever: Vec<u64>,
    peak: usize,
    peak_chunks: [usize; 2],
}

/// A section's line: sizes in pages, chunks as counts.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Line {
    pub(super) section: usize,
    pub(super) pages: usize,
    pub(super) mapped: usize,
    pub(super) peak: usize,
    pub(super) ever: usize,
    pub(super) chunks: [usize; 2],
    pub(super) peak_chunks: [usize; 2],
}

#[derive(Debug, Default)]
pub(super) struct MapStats {
    sections: HashMap<usize, Section>,
    last: Option<Instant>,
}

impl MapStats {
    /// Page `page` of section `section` (`pages` long) was mapped.
    pub(super) fn mapped(&mut self, section: usize, pages: usize, page: usize) {
        let s = self.sections.entry(section).or_default();
        if s.pages != pages {
            // A new section at a freed one's address.
            *s = Section { pages, ever: vec![0; pages.div_ceil(64)], ..Default::default() };
        }
        if let Some(word) = s.ever.get_mut(page / 64) {
            *word |= 1 << (page % 64);
        }
    }

    /// Whether a report is due at `now` (the first call starts the clock).
    pub(super) fn due(&mut self, now: Instant) -> bool {
        match self.last {
            Some(last) if now.duration_since(last) < EVERY => false,
            _ if self.last.is_none() => {
                self.last = Some(now);
                false
            }
            _ => {
                self.last = Some(now);
                true
            }
        }
    }

    /// Lines for every section from the `(section, page)` keys mapped now,
    /// largest section first; updates the peaks.
    pub(super) fn report(&mut self, mapped: impl Iterator<Item = (usize, usize)>) -> Vec<Line> {
        let mut now: HashMap<usize, (usize, [Vec<bool>; 2])> = HashMap::new();
        for (section, page) in mapped {
            let Some(s) = self.sections.get(&section) else { continue };
            let entry = now.entry(section).or_insert_with(|| {
                (0, CHUNKS.map(|c| vec![false; s.pages.div_ceil(c)]))
            });
            entry.0 += 1;
            for (k, &c) in CHUNKS.iter().enumerate() {
                if let Some(hit) = entry.1[k].get_mut(page / c) {
                    *hit = true;
                }
            }
        }
        let mut lines: Vec<Line> = self
            .sections
            .iter_mut()
            .map(|(&section, s)| {
                let (mapped, chunks) = now
                    .get(&section)
                    .map_or((0, [0; 2]), |(n, hits)| (*n, [0, 1].map(|k| hits[k].iter().filter(|&&h| h).count())));
                s.peak = s.peak.max(mapped);
                for (peak, now) in s.peak_chunks.iter_mut().zip(chunks) {
                    *peak = (*peak).max(now);
                }
                Line {
                    section,
                    pages: s.pages,
                    mapped,
                    peak: s.peak,
                    ever: s.ever.iter().map(|w| w.count_ones() as usize).sum(),
                    chunks,
                    peak_chunks: s.peak_chunks,
                }
            })
            .collect();
        lines.sort_by_key(|l| (std::cmp::Reverse(l.pages), l.section));
        lines
    }
}

/// Logs `lines`, sizes in MiB.
pub(super) fn log(lines: &[Line]) {
    let mib = |pages: usize| (pages * PAGE) >> 20;
    for l in lines {
        tracing::info!(
            section_mib = mib(l.pages),
            mapped_mib = mib(l.mapped),
            peak_mib = mib(l.peak),
            ever_mib = mib(l.ever),
            chunks64 = format_args!("{}/{} peak {}", l.chunks[0], l.pages.div_ceil(CHUNKS[0]), l.peak_chunks[0]),
            chunks256 = format_args!("{}/{} peak {}", l.chunks[1], l.pages.div_ceil(CHUNKS[1]), l.peak_chunks[1]),
            "physical section mapping"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_an_explicit_one_turns_it_on() {
        assert!(!setting(None));
        assert!(!setting(Some("0")));
        assert!(!setting(Some("true")));
        assert!(setting(Some("1")));
    }

    #[test]
    fn reports_mapped_peak_ever_and_touched_chunks() {
        let big = CHUNKS[1] * 3; // 768 MiB: 12 chunks of 64, 3 of 256
        let mut stats = MapStats::default();
        // Ever mapped: pages 0, 1 and one in the third 256 MiB chunk.
        for page in [0, 1, 2 * CHUNKS[1] + 5] {
            stats.mapped(7, big, page);
        }
        let lines = stats.report([(7, 0), (7, 1), (7, 2 * CHUNKS[1] + 5)].into_iter());
        assert_eq!(
            lines,
            vec![Line { section: 7, pages: big, mapped: 3, peak: 3, ever: 3, chunks: [2, 2], peak_chunks: [2, 2] }]
        );
        // Unmapped down to one page: the peaks and the ever count stay.
        let lines = stats.report([(7, 1)].into_iter());
        assert_eq!(
            lines,
            vec![Line { section: 7, pages: big, mapped: 1, peak: 3, ever: 3, chunks: [1, 1], peak_chunks: [2, 2] }]
        );
        // Keys of an unknown section are ignored; a new size resets a section.
        assert_eq!(stats.report([(9, 0)].into_iter()).len(), 1);
        stats.mapped(7, CHUNKS[0], 0);
        let lines = stats.report(std::iter::empty());
        assert_eq!((lines[0].pages, lines[0].ever, lines[0].peak), (CHUNKS[0], 1, 0));
    }

    #[test]
    fn reports_start_after_the_first_interval() {
        let mut stats = MapStats::default();
        let t = Instant::now();
        assert!(!stats.due(t));
        assert!(!stats.due(t + EVERY / 2));
        assert!(stats.due(t + EVERY));
        assert!(!stats.due(t + EVERY + EVERY / 2));
        assert!(stats.due(t + EVERY * 2));
    }
}
