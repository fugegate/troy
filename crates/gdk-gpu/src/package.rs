//! The title's shader package: an archive whose shader entries can be
//! found without its table of contents (which may be encrypted), for the
//! whole-package pass (`crate::pipeline::package`) that translates every
//! shader the title ships before a run meets it.
//!
//! Each shader entry is stored as
//!
//! ```text
//! name (printable ASCII, 3..=200 bytes), 0
//! u8  kind
//! u32 stored size        raw deflate bytes that follow the header
//! u32 identifier
//! u32 stored size again
//! u32 unpacked size      a DXBC container of exactly this size
//! raw deflate stream (`stored` bytes)
//! ```
//!
//! [`scan`] walks the archive for such headers. A candidate counts only if
//! its two stored sizes agree, the sizes are in range, and the first bytes
//! it inflates to are a DXBC header whose own size field is the unpacked
//! size; the whole stream is inflated and checked later ([`Entry::inflate`]).
//! A header that does not check out is passed over (a real entry can start
//! inside a false one's name); a found entry resumes the walk after its
//! stored bytes, so compressed data is never taken for a header.

use gdk_shader::{Container, FourCC};

/// Bytes between the name's terminator and the deflate stream.
const HEADER: usize = 1 + 4 + 4 + 4 + 4;
const NAME_MIN: usize = 3;
const NAME_MAX: usize = 200;
const STORED_MAX: u32 = 64 << 20;
const SIZE_MAX: u32 = 256 << 20;

/// One shader entry found in the archive.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub name: String,
    /// The entry's kind byte (not read further).
    pub kind: u8,
    /// Where the deflate stream starts, its length and what it inflates to.
    pub offset: usize,
    pub stored: u32,
    pub size: u32,
}

/// What [`scan`] found.
#[derive(Debug, Default)]
pub struct Scan {
    pub entries: Vec<Entry>,
    /// Headers whose sizes agreed but whose stream was not a DXBC container.
    pub rejected: usize,
}

fn u32_at(d: &[u8], at: usize) -> Option<u32> {
    d.get(at..at + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn printable(b: u8) -> bool {
    (0x21..=0x7e).contains(&b)
}

/// The first `want` bytes `stream` inflates to (raw deflate), fewer if it
/// ends sooner; `None` if it is not deflate.
fn inflate_start(stream: &[u8], want: usize) -> Option<Vec<u8>> {
    use miniz_oxide::inflate::TINFLStatus;
    use miniz_oxide::inflate::core::{DecompressorOxide, decompress, inflate_flags};
    let mut r = DecompressorOxide::new();
    let mut out = vec![0u8; want];
    let flags = inflate_flags::TINFL_FLAG_USING_NON_WRAPPING_OUTPUT_BUF;
    let (status, _, written) = decompress(&mut r, stream, &mut out, 0, flags);
    match status {
        TINFLStatus::Done | TINFLStatus::HasMoreOutput => {
            out.truncate(written);
            Some(out)
        }
        _ => None,
    }
}

/// The entry whose name ends with the terminator at `nul`, if its header
/// and stream start check out.
fn entry_at(data: &[u8], nul: usize) -> Option<Entry> {
    let mut start = nul;
    while start > 0 && nul - start < NAME_MAX && printable(data[start - 1]) {
        start -= 1;
    }
    if nul - start < NAME_MIN {
        return None;
    }
    let kind = *data.get(nul + 1)?;
    let stored = u32_at(data, nul + 2)?;
    let stored_again = u32_at(data, nul + 10)?;
    let size = u32_at(data, nul + 14)?;
    if stored != stored_again || !(16 < stored && stored < STORED_MAX) || !(32 < size && size < SIZE_MAX) {
        return None;
    }
    let offset = nul + 1 + HEADER;
    let stream = data.get(offset..offset.checked_add(stored as usize)?)?;
    let head = inflate_start(stream, 32)?;
    if head.len() < 28 || &head[..4] != b"DXBC" || u32_at(&head, 24) != Some(size) {
        return None;
    }
    Some(Entry { name: String::from_utf8_lossy(&data[start..nul]).into_owned(), kind, offset, stored, size })
}

/// Every shader entry in `data`, the whole archive, in archive order.
pub fn scan(data: &[u8]) -> Scan {
    scan_with(data, &mut |_| {})
}

/// [`scan`], calling `progress` with the bytes walked now and then.
pub fn scan_with(data: &[u8], progress: &mut dyn FnMut(usize)) -> Scan {
    let mut s = Scan::default();
    let mut at = 0;
    let mut reported = 0;
    while let Some(found) = data[at..].iter().position(|&b| b == 0) {
        let nul = at + found;
        at = nul + 1;
        // Cheap tests first: a printable byte before, and the two stored
        // sizes agreeing.
        if nul == 0
            || !printable(data[nul - 1])
            || nul + 1 + HEADER > data.len()
            || data[nul + 2..nul + 6] != data[nul + 10..nul + 14]
        {
            continue;
        }
        match entry_at(data, nul) {
            Some(e) => {
                at = e.offset + e.stored as usize;
                s.entries.push(e);
            }
            None => s.rejected += 1,
        }
        if at - reported >= 16 << 20 {
            reported = at;
            progress(at);
        }
    }
    progress(data.len());
    s
}

impl Entry {
    /// The entry's container, inflated whole from `data` (the archive);
    /// why not, if the stream is damaged or not the size its header gives.
    pub fn inflate(&self, data: &[u8]) -> Result<Vec<u8>, &'static str> {
        let stream = data.get(self.offset..self.offset + self.stored as usize).ok_or("past the end of the archive")?;
        let bytes = miniz_oxide::inflate::decompress_to_vec_with_limit(stream, self.size as usize)
            .map_err(|_| "damaged or longer than its header says")?;
        if bytes.len() != self.size as usize {
            return Err("shorter than its header says");
        }
        Ok(bytes)
    }
}

/// Calls `f` with each entry's index and container (inflated from `data`,
/// the archive) on `jobs` threads, entries taken in order, until all are
/// done or `stop` is set.
pub fn each(
    data: &[u8],
    entries: &[Entry],
    jobs: usize,
    stop: &std::sync::atomic::AtomicBool,
    f: &(dyn Fn(usize, Result<Vec<u8>, &'static str>) + Sync),
) {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for i in 0..jobs.clamp(1, 64).min(entries.len().max(1)) {
            let next = &next;
            let _ = std::thread::Builder::new().name(format!("gdk-package-{i}")).spawn_scoped(s, move || {
                while !stop.load(Ordering::Relaxed) {
                    let at = next.fetch_add(1, Ordering::Relaxed);
                    let Some(e) = entries.get(at) else { break };
                    f(at, e.inflate(data));
                }
            });
        }
    });
}

/// The pipeline stage a container is compiled for, as the pipeline code
/// names stages (`"vertex"`, `"pixel"`, `"compute"`, `"mesh"`, ...), from
/// the program kind in its `DXIL` part's first word (the console's
/// containers ship no bitcode, so only that word is read); `None` if it
/// has no such part.
pub fn stage(container: &[u8]) -> Option<&'static str> {
    let c = Container::parse(container).ok()?;
    let version = u32_at(c.part(FourCC::DXIL)?.data, 0)?;
    Some(match version >> 16 {
        0 => "pixel",
        1 => "vertex",
        2 => "geometry",
        3 => "hull",
        4 => "domain",
        5 => "compute",
        6 => "library",
        13 => "mesh",
        14 => "amplification",
        _ => "other",
    })
}

/// A refusal's text with what differs between shaders (code offsets and
/// other standalone numbers, not the digits of a name such as an opcode's)
/// left out, so equal causes count together.
pub fn reason_class(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let b = text.as_bytes();
    let mut i = 0;
    while i < b.len() {
        let word_before = i > 0 && (b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_');
        if b[i].is_ascii_digit() && !word_before {
            let hex = b[i] == b'0' && b.get(i + 1) == Some(&b'x');
            i += if hex { 2 } else { 1 };
            while i < b.len() && (if hex { b[i].is_ascii_hexdigit() } else { b[i].is_ascii_digit() }) {
                i += 1;
            }
            out.push('#');
        } else {
            let c = text[i..].chars().next().unwrap_or(' ');
            out.push(c);
            i += c.len_utf8();
        }
    }
    let mut end = out.len().min(160);
    while !out.is_char_boundary(end) {
        end -= 1;
    }
    out.truncate(end);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reasons_count_together_without_their_numbers() {
        assert_eq!(
            reason_class("GFX10 code at 0x1a2c: v_add_f32 is not supported"),
            "GFX10 code at #: v_add_f32 is not supported"
        );
        assert_eq!(reason_class("needs 70000 bytes of LDS"), "needs # bytes of LDS");
        assert_ne!(reason_class("v_foo is not supported"), reason_class("v_bar is not supported"));
    }

    /// A DXBC-shaped blob of `size` bytes (magic and size field only).
    fn container(size: u32, fill: u8) -> Vec<u8> {
        let mut c = vec![fill; size as usize];
        c[..4].copy_from_slice(b"DXBC");
        c[24..28].copy_from_slice(&size.to_le_bytes());
        c
    }

    fn entry(name: &str, kind: u8, body: &[u8]) -> Vec<u8> {
        let packed = miniz_oxide::deflate::compress_to_vec(body, 6);
        let stored = packed.len() as u32;
        let mut e = name.as_bytes().to_vec();
        e.push(0);
        e.push(kind);
        e.extend(stored.to_le_bytes());
        e.extend(7u32.to_le_bytes());
        e.extend(stored.to_le_bytes());
        e.extend((body.len() as u32).to_le_bytes());
        e.extend(packed);
        e
    }

    #[test]
    fn finds_entries_between_other_data_and_inflates_them() {
        let a = container(300, 0x11);
        let b = container(5000, 0x22);
        let mut archive = vec![0u8; 64];
        archive.extend(b"junk\0\x01\x02");
        archive.extend(entry("first_vs.dxbc", 1, &a));
        archive.extend([0u8, 0, 9, 9]);
        archive.extend(entry("second", 5, &b));
        archive.extend(vec![0u8; 40]);
        let s = scan(&archive);
        assert_eq!(s.entries.len(), 2);
        assert_eq!((s.entries[0].name.as_str(), s.entries[0].kind, s.entries[0].size), ("first_vs.dxbc", 1, 300));
        assert_eq!((s.entries[1].name.as_str(), s.entries[1].kind, s.entries[1].size), ("second", 5, 5000));
        assert_eq!(s.entries[0].inflate(&archive).unwrap(), a);
        assert_eq!(s.entries[1].inflate(&archive).unwrap(), b);
    }

    #[test]
    fn a_name_runs_back_over_printable_bytes_only() {
        let a = container(100, 0x33);
        let mut archive = vec![0xffu8, b'x'];
        archive.extend(entry("ab_cd", 0, &a));
        let s = scan(&archive);
        assert_eq!(s.entries.len(), 1);
        assert_eq!(s.entries[0].name, "xab_cd");
    }

    #[test]
    fn headers_that_do_not_check_out_are_passed_over() {
        // Sizes agree but the stream is not a container: rejected.
        let mut archive = entry("notdxbc", 0, &[0x55u8; 200]);
        // A short name: never an entry.
        archive.extend(entry("ab", 0, &container(64, 1)));
        // A stream whose container size field disagrees with the header.
        let mut wrong = container(80, 2);
        wrong[24..28].copy_from_slice(&81u32.to_le_bytes());
        archive.extend(entry("wrong_size", 0, &wrong));
        let s = scan(&archive);
        assert!(s.entries.is_empty(), "{:?}", s.entries);
        assert!(s.rejected >= 2);
    }

    #[test]
    fn a_truncated_stream_does_not_inflate() {
        let a = container(4000, 0x44);
        let mut archive = entry("cut", 0, &a);
        let s = scan(&archive);
        assert_eq!(s.entries.len(), 1);
        let e = s.entries[0].clone();
        archive.truncate(e.offset + e.stored as usize / 2);
        assert!(e.inflate(&archive).is_err());
    }

    #[test]
    fn stage_reads_the_program_header() {
        // A DXIL part whose program header says compute (kind 5), SM 6.6.
        let mut part = vec![0u8; 24];
        part[0..4].copy_from_slice(&((5u32 << 16) | 0x66).to_le_bytes());
        // One part: header, its offset, then the part's FourCC and size.
        let mut c = b"DXBC".to_vec();
        c.extend([0u8; 16]);
        c.extend(1u32.to_le_bytes());
        c.extend(((32 + 4 + 8 + part.len()) as u32).to_le_bytes());
        c.extend(1u32.to_le_bytes());
        c.extend(36u32.to_le_bytes());
        c.extend(FourCC::DXIL.0);
        c.extend((part.len() as u32).to_le_bytes());
        c.extend(&part);
        assert_eq!(stage(&c), Some("compute"));
        assert_eq!(stage(b"not a container"), None);
    }
}
