//! Zlib inflation for the streaming reads.
//!
//! libdeflate decodes a whole stream in one call, at a little over twice
//! miniz_oxide's speed: 450 against 205 MB/s as x86-64 code under Rosetta and
//! 565 against 266 MB/s as native code on an M1 Max, measured on a title's own
//! 64 to 512 KiB streams. `speed` below measures made-up data, where the gap
//! is smaller.
//! Whatever libdeflate refuses is decoded again by miniz_oxide, so a stream
//! passes or fails exactly as it did before, with miniz_oxide's status.
//! `MACBOX_INFLATE=miniz` leaves the work to miniz_oxide alone.
//!
//! One difference is left: libdeflate copies matches a word at a time, so
//! when a stream ends short of `out`, up to 40 bytes of `out` after the
//! returned length can hold copies of earlier output. miniz_oxide leaves
//! them alone. The bytes up to the returned length are the same.

use std::cell::RefCell;
use std::sync::OnceLock;

use miniz_oxide::inflate::TINFLStatus;

/// Whether `MACBOX_INFLATE` asks for miniz_oxide alone.
fn plain(value: Option<&str>) -> bool {
    value.is_some_and(|value| value.trim().eq_ignore_ascii_case("miniz"))
}

fn miniz(source: &[u8], out: &mut [u8]) -> Result<usize, TINFLStatus> {
    miniz_oxide::inflate::decompress_slice_iter_to_slice(out, std::iter::once(source), true, false)
}

/// libdeflate's answer, `None` for anything it refuses: a damaged stream,
/// or one longer than `out`.
fn fast(source: &[u8], out: &mut [u8]) -> Option<usize> {
    thread_local! {
        // Its tables are a few kilobytes, set up once a thread.
        static DECODER: RefCell<libdeflater::Decompressor> =
            RefCell::new(libdeflater::Decompressor::new());
    }
    DECODER.with(|decoder| decoder.borrow_mut().zlib_decompress(source, out).ok())
}

/// Inflates the zlib stream at the start of `source` into `out` and returns
/// the bytes written. Bytes of `source` after the stream are ignored, and a
/// stream that ends short of `out` passes.
pub(crate) fn zlib(source: &[u8], out: &mut [u8]) -> Result<usize, TINFLStatus> {
    static PLAIN: OnceLock<bool> = OnceLock::new();
    if *PLAIN.get_or_init(|| plain(std::env::var("MACBOX_INFLATE").ok().as_deref())) {
        return miniz(source, out);
    }
    if let Some(written) = fast(source, out) {
        return Ok(written);
    }
    let again = miniz(source, out);
    if again.is_ok() {
        tracing::debug!(
            source = source.len(),
            out = out.len(),
            "inflate: miniz_oxide took a stream libdeflate refused"
        );
    }
    again
}

#[cfg(test)]
mod tests {
    use super::*;
    use miniz_oxide::deflate::compress_to_vec_zlib;

    /// Bytes with runs, repeats at several distances and noise, as packed
    /// data has them.
    fn sample(len: usize, seed: u64) -> Vec<u8> {
        sample_with(len, seed, 24)
    }

    /// `noise` is the longest stretch of bytes that repeat nothing: 24 packs
    /// about nine to one, 160 about 2.5 to one, nearer to a title's streams.
    fn sample_with(len: usize, seed: u64, noise: u64) -> Vec<u8> {
        let mut state = seed | 1;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut out = Vec::with_capacity(len + 512);
        while out.len() < len {
            match next() % 4 {
                0 => out.extend(std::iter::repeat_n(next() as u8, (next() % 300) as usize)),
                1 if out.len() > 8 => {
                    let back = 1 + (next() as usize % out.len().min(40_000));
                    for _ in 0..next() % 260 {
                        out.push(out[out.len() - back]);
                    }
                }
                _ => out.extend((0..next() % noise).map(|_| next() as u8)),
            }
        }
        out.truncate(len);
        out
    }

    #[test]
    fn both_decoders_write_the_same_bytes() {
        for level in [0, 1, 6, 9] {
            for (index, len) in [0, 1, 7, 258, 4096, 65_536, 300_000, 524_288]
                .into_iter()
                .enumerate()
            {
                let plain = sample(len, 0x9e37_79b9 + index as u64);
                let packed = compress_to_vec_zlib(&plain, level);
                let (mut a, mut b, mut c) = (vec![0xa5; len], vec![0x5a; len], vec![0x33; len]);
                assert_eq!(
                    fast(&packed, &mut a),
                    Some(len),
                    "level {level}, {len} bytes"
                );
                assert_eq!(miniz(&packed, &mut b), Ok(len));
                assert_eq!(zlib(&packed, &mut c), Ok(len));
                assert!(
                    a == plain && b == plain && c == plain,
                    "level {level}, {len} bytes"
                );
            }
        }
    }

    #[test]
    fn a_stream_short_of_the_buffer_passes_with_its_length() {
        let plain = sample(70_000, 7);
        let packed = compress_to_vec_zlib(&plain, 6);
        let mut out = vec![0; plain.len() + 4096];
        assert_eq!(zlib(&packed, &mut out), Ok(plain.len()));
        assert_eq!(out[..plain.len()], plain[..]);
        // What libdeflate may leave after the end stays within 40 bytes.
        assert!(out[plain.len() + 40..].iter().all(|&byte| byte == 0));
        let mut out = vec![0; plain.len() + 4096];
        assert_eq!(miniz(&packed, &mut out), Ok(plain.len()));
        assert_eq!(out[..plain.len()], plain[..]);
    }

    #[test]
    fn bytes_after_the_stream_are_ignored() {
        let plain = sample(40_000, 11);
        let mut packed = compress_to_vec_zlib(&plain, 9);
        packed.extend_from_slice(&[0x78, 0xda, 0xff, 0x00, 0x13, 0x37, 0x00, 0x00, 0x01]);
        let mut out = vec![0; plain.len()];
        assert_eq!(fast(&packed, &mut out), Some(plain.len()));
        assert_eq!(out, plain);
        let mut out = vec![0; plain.len()];
        assert_eq!(miniz(&packed, &mut out), Ok(plain.len()));
        assert_eq!(out, plain);
    }

    #[test]
    fn a_refused_stream_fails_as_miniz_oxide_fails_it() {
        let plain = sample(50_000, 13);
        let packed = compress_to_vec_zlib(&plain, 6);
        let last = packed.len() - 1;
        let mut wrong_sum = packed.clone();
        wrong_sum[last] ^= 0x40;
        let mut wrong_header = packed.clone();
        wrong_header[0] = 0x79;
        let mut damaged = packed.clone();
        damaged[packed.len() / 2] ^= 0xff;
        damaged[packed.len() / 2 + 1] ^= 0xff;
        let cases: [(&str, &[u8], usize); 6] = [
            ("a buffer too small", &packed, plain.len() - 1),
            ("a wrong checksum", &wrong_sum, plain.len()),
            ("a wrong header", &wrong_header, plain.len()),
            (
                "a stream cut short",
                &packed[..packed.len() / 2],
                plain.len(),
            ),
            (
                "a stream without its checksum",
                &packed[..packed.len() - 4],
                plain.len(),
            ),
            ("no bytes", &[], plain.len()),
        ];
        for (name, source, room) in cases {
            let (mut a, mut b) = (vec![0; room], vec![0; room]);
            let expected = miniz(source, &mut a);
            assert!(expected.is_err(), "{name}: miniz_oxide passes it");
            assert_eq!(fast(source, &mut b), None, "{name}: libdeflate passes it");
            assert_eq!(zlib(source, &mut b), expected, "{name}");
        }
        // Damage inside the stream: whichever way miniz_oxide answers, the
        // answer is the same one.
        let (mut a, mut b) = (vec![0; plain.len()], vec![0; plain.len()]);
        let expected = miniz(&damaged, &mut a);
        assert_eq!(zlib(&damaged, &mut b), expected);
        if expected.is_ok() {
            assert_eq!(a, b);
        }
    }

    #[test]
    fn the_switch_names_miniz_oxide() {
        assert!(!plain(None));
        assert!(!plain(Some("")));
        assert!(!plain(Some("1")));
        assert!(!plain(Some("libdeflate")));
        assert!(plain(Some("miniz")));
        assert!(plain(Some(" MINIZ ")));
    }

    /// `cargo test --release -p gdk-hle --lib inflate::tests::speed -- --ignored --nocapture`
    /// (under Wine through `tools/macos/test-wine.sh`): both decoders over
    /// the same 256 KiB chunks.
    #[test]
    #[ignore = "a measurement"]
    fn speed() {
        use std::time::{Duration, Instant};
        const CHUNK: usize = 256 * 1024;
        let chunks: Vec<(Vec<u8>, Vec<u8>)> = (0..32)
            .map(|index| {
                let plain = sample_with(CHUNK, 0x51ed_270b + index, 160);
                (compress_to_vec_zlib(&plain, 6), plain)
            })
            .collect();
        let packed: usize = chunks.iter().map(|chunk| chunk.0.len()).sum();
        let mut out = vec![0; CHUNK];
        let mut rate = |decode: &dyn Fn(&[u8], &mut [u8]) -> usize| {
            let mut best = 0f64;
            for _ in 0..3 {
                let (began, mut bytes) = (Instant::now(), 0);
                while began.elapsed() < Duration::from_millis(500) {
                    for (source, plain) in &chunks {
                        bytes += decode(source, &mut out);
                        assert_eq!(out[..64], plain[..64]);
                    }
                }
                best = best.max(bytes as f64 / began.elapsed().as_secs_f64() / 1e6);
            }
            best
        };
        let slow = rate(&|source, out| miniz(source, out).unwrap());
        let quick = rate(&|source, out| fast(source, out).unwrap());
        println!(
            "inflate, {} chunks of 256 KiB packed {:.2} to 1: miniz_oxide {slow:.0} MB/s, libdeflate {quick:.0} MB/s ({:.1} times)",
            chunks.len(),
            (chunks.len() * CHUNK) as f64 / packed as f64,
            quick / slow
        );
    }
}
