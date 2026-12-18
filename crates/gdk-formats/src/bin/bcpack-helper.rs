//! mac: BCPack decoding in a native arm64 process, for the x86_64 game
//! process (`MACBOX_BCPACK_HELPER=1`). Under Rosetta the decoder runs at
//! about a third of its native speed; the Metal bridge's `bcpack` entry
//! (tools/macos/metal-bridge.sh) starts one of these per DirectStorage
//! worker thread that asks, and the worker copies the packed bytes in and
//! the blocks out of the memory they share.
//!
//! Started with the shared memory's size as its argument, the memory on
//! fd 3 and the bridge's socket on fd 4. A request is four little-endian
//! u64: the BC number, the packed length (at offset 0 of the memory), the
//! blocks' offset and their length. The answer is one u64: 0 decoded, 1 the
//! stream is corrupt or the request does not fit (the worker then decodes
//! in its own process, which gives the error). It ends when the socket
//! does (the game process ended or gave it up).

#[cfg(unix)]
fn main() {
    std::process::exit(unix::run());
}

#[cfg(not(unix))]
fn main() {
    eprintln!("bcpack-helper: only for macOS, beside the game process");
    std::process::exit(2);
}

#[cfg(unix)]
mod unix {
    use std::ffi::c_void;
    use std::io::{Read, Write};
    use std::os::fd::FromRawFd;

    use gdk_formats::bcpack::{Tables, decode_overlapped};

    unsafe extern "C" {
        fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut c_void;
    }

    const PROT_READ_WRITE: i32 = 1 | 2;
    const MAP_SHARED: i32 = 1;
    const MEMORY_FD: i32 = 3;
    const SOCKET_FD: i32 = 4;

    pub(super) fn run() -> i32 {
        let size: usize = std::env::args().nth(1).and_then(|a| a.parse().ok()).unwrap_or(0);
        let Ok(tables) = Tables::builtin() else {
            eprintln!("bcpack-helper: the built-in tables do not parse");
            return 2;
        };
        // SAFETY: maps fd 3, which the bridge passes as `size` bytes of
        // shared memory; checked for failure below.
        let base = unsafe { mmap(std::ptr::null_mut(), size, PROT_READ_WRITE, MAP_SHARED, MEMORY_FD, 0) };
        if size == 0 || base as isize == -1 {
            eprintln!("bcpack-helper: no shared memory ({size} bytes)");
            return 2;
        }
        // SAFETY: fd 4 is the bridge's socket, ours alone.
        let mut socket = unsafe { std::fs::File::from_raw_fd(SOCKET_FD) };
        loop {
            let mut head = [0u8; 32];
            if socket.read_exact(&mut head).is_err() {
                return 0;
            }
            let word = |i: usize| {
                let w = u64::from_le_bytes(head[i * 8..i * 8 + 8].try_into().unwrap_or_default());
                usize::try_from(w).unwrap_or(usize::MAX)
            };
            let (bc, src_len, dst_at, dst_len) = (word(0), word(1), word(2), word(3));
            let fits = bc < 256 && src_len <= dst_at && dst_at.checked_add(dst_len).is_some_and(|end| end <= size);
            let status: u64 = if fits {
                // SAFETY: the mapping holds `size` bytes, and the worker does
                // not touch it between its request and our answer.
                let memory = unsafe { std::slice::from_raw_parts_mut(base.cast::<u8>(), size) };
                let (src, rest) = memory.split_at_mut(dst_at);
                match decode_overlapped(bc as u8, &src[..src_len], &mut rest[..dst_len], &tables) {
                    Ok(()) => 0,
                    Err(_) => 1,
                }
            } else {
                1
            };
            if socket.write_all(&status.to_le_bytes()).is_err() {
                return 0;
            }
        }
    }
}
