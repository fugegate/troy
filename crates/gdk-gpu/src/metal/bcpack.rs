//! mac: BCPack decoding in a native arm64 helper process
//! (`MACBOX_BCPACK_HELPER=1`, off by default; the bridge's `bcpack` entry,
//! crates/gdk-formats/src/bin/bcpack-helper.rs).
//!
//! The game process runs under Rosetta, where the decoder runs at about a
//! third of its native speed, so DirectStorage's texture bursts queue up
//! behind it. Each worker thread that unpacks gets a helper of its own and
//! memory shared with it: the packed bytes are copied in, the helper decodes
//! with the same decoder (the same bytes out), and the blocks are copied out
//! here, so writes into title memory go the usual way. Whenever the helper
//! cannot (none named in `MACBOX_BCPACK_HELPER_PATH`, it failed, a request larger
//! than the memory, a stream it refuses) [`decode`] says so and the caller
//! decodes in-process, which also gives the error of a corrupt stream.

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use super::bridge::{BcpackArgs, Call};

/// `MACBOX_BCPACK_HELPER=1`.
fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("MACBOX_BCPACK_HELPER").is_ok_and(|v| v.trim() == "1");
        if on {
            tracing::info!("MACBOX_BCPACK_HELPER=1: BCPack is decoded in native helper processes");
        }
        on
    })
}

/// Requests decoded by a helper, and ones left to the caller (too large,
/// refused, no helper), for [`counts`].
static NATIVE: AtomicU64 = AtomicU64::new(0);
static LEFT: AtomicU64 = AtomicU64::new(0);

/// (decoded by helpers, left to the caller) since the start.
pub(crate) fn counts() -> (u64, u64) {
    (NATIVE.load(Ordering::Relaxed), LEFT.load(Ordering::Relaxed))
}

/// What the calling thread knows of its helper.
#[derive(Clone, Copy)]
enum Slot {
    Unopened,
    /// The shared memory: address and size.
    Open(usize, usize),
    /// None to be had: decode in-process from now on.
    Gone,
}

thread_local! {
    static SLOT: Cell<Slot> = const { Cell::new(Slot::Unopened) };
}

/// Unpacks `src` (BC number `bc`) into `dst` in the calling thread's helper;
/// false when it did not (with the switch off, too), and the caller decodes.
pub(crate) fn decode(bc: u8, src: &[u8], dst: &mut [u8]) -> bool {
    if !on() {
        return false;
    }
    let done = decode_in_helper(bc, src, dst);
    let sum = if done { &NATIVE } else { &LEFT };
    sum.fetch_add(1, Ordering::Relaxed);
    done
}

fn decode_in_helper(bc: u8, src: &[u8], dst: &mut [u8]) -> bool {
    let Some(metal) = super::metal() else { return false };
    let (base, size) = match SLOT.get() {
        Slot::Open(base, size) => (base, size),
        Slot::Gone => return false,
        Slot::Unopened => {
            let mut a = BcpackArgs::default();
            // SAFETY: the entry's struct; open reads nothing else.
            unsafe { metal.bridge.call(Call::Bcpack, &mut a) };
            if a.status != 0 || a.base == 0 {
                SLOT.set(Slot::Gone);
                return false;
            }
            let slot = (a.base as usize, a.size as usize);
            SLOT.set(Slot::Open(slot.0, slot.1));
            slot
        }
    };
    let dst_at = src.len().next_multiple_of(64);
    if dst_at.saturating_add(dst.len()) > size {
        return false;
    }
    // SAFETY: the shared memory is `size` bytes mapped for this thread's
    // helper alone, which touches it only inside the call below.
    let memory = unsafe { std::slice::from_raw_parts_mut(base as *mut u8, size) };
    memory[..src.len()].copy_from_slice(src);
    let mut a = BcpackArgs {
        op: 1,
        bc: bc.into(),
        src_len: src.len() as u64,
        dst_at: dst_at as u64,
        dst_len: dst.len() as u64,
        ..Default::default()
    };
    // SAFETY: the entry's struct; the helper reads and writes only the
    // shared memory, inside the lengths given.
    unsafe { metal.bridge.call(Call::Bcpack, &mut a) };
    match a.status {
        0 => {
            dst.copy_from_slice(&memory[dst_at..dst_at + dst.len()]);
            true
        }
        // Refused: the caller's decoder gives the error.
        1 => false,
        _ => {
            // The helper failed and was given up (said by the library).
            SLOT.set(Slot::Gone);
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use gdk_formats::bcpack::{Tables, decode};

    /// The helper gives the in-process decoder's bytes on every reference
    /// chunk (`MACBOX_BCPACK_CASES`: `<name>.bc<n>` packed, `<name>.out`
    /// beside it), refuses what the decoder refuses (the chunks cut short and
    /// garbled), and leaves a request too large for its memory to the caller;
    /// with the time of both. Needs the bridge, `MACBOX_BCPACK_HELPER_PATH`
    /// (the helper, for the library) and the chunks; says so and passes without.
    #[test]
    fn the_native_helper_decodes_as_the_process_does() {
        let (Ok(_), Some(cases)) = (std::env::var("MACBOX_BCPACK_HELPER_PATH"), std::env::var_os("MACBOX_BCPACK_CASES"))
        else {
            eprintln!("bcpack helper: MACBOX_BCPACK_HELPER_PATH or MACBOX_BCPACK_CASES unset, nothing to check");
            return;
        };
        if super::super::metal().is_none() {
            eprintln!("bcpack helper: no Metal bridge, nothing to check");
            return;
        }
        let t = Tables::builtin().unwrap();
        let (mut n, mut bytes, mut here, mut there) = (0, 0usize, 0f64, 0f64);
        for entry in std::fs::read_dir(cases).unwrap() {
            let path = entry.unwrap().path();
            let Some(bc) = path.extension().and_then(|e| e.to_str()?.strip_prefix("bc")?.parse::<u8>().ok()) else {
                continue;
            };
            let src = std::fs::read(&path).unwrap();
            let want = std::fs::read(path.with_extension("out")).unwrap();
            let mut got = vec![0u8; want.len()];
            let started = std::time::Instant::now();
            decode(bc, &src, &mut got, &t).unwrap();
            here += started.elapsed().as_secs_f64();
            assert!(got == want, "{}: the in-process decoder differs", path.display());
            got.fill(0);
            let started = std::time::Instant::now();
            assert!(super::decode_in_helper(bc, &src, &mut got), "{}: the helper did not decode", path.display());
            there += started.elapsed().as_secs_f64();
            assert!(got == want, "{}: the helper differs", path.display());
            // Broken streams: refused alike (the caller's decoder then fails).
            let mut garbled = src.clone();
            for k in (100..garbled.len()).step_by(997) {
                garbled[k] ^= 0x5a;
            }
            for broken in [&src[..src.len() * 3 / 4], &garbled[..]] {
                let mut mine = vec![0u8; want.len()];
                let here_ok = decode(bc, broken, &mut mine, &t).is_ok();
                let mut theirs = vec![0u8; want.len()];
                let there_ok = super::decode_in_helper(bc, broken, &mut theirs);
                assert_eq!(here_ok, there_ok, "{}: broken stream judged differently", path.display());
                assert!(!here_ok || mine == theirs, "{}: broken stream decoded differently", path.display());
            }
            n += 1;
            bytes += want.len();
        }
        assert!(n > 0, "no reference chunks");
        let mut huge = vec![0u8; 80 << 20];
        assert!(!super::decode_in_helper(7, &[0; 64], &mut huge), "a request past the memory went to the helper");
        let mbs = |secs: f64| bytes as f64 / secs / 1e6;
        eprintln!(
            "bcpack helper: {n} chunks, {} MB: in-process {:.1} MB/s, helper {:.1} MB/s ({:.2}x)",
            bytes >> 20,
            mbs(here),
            mbs(there),
            here / there
        );
    }
}
