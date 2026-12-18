//! Fences: a 64-bit value and the events waiting for it, moved by the
//! title's Signals and its queues' (once the work before them has run).
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::object::{self, E_NOTIMPL, FENCE, HRESULT, Iid, Object, S_OK, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

pub(crate) const FENCE_IIDS: [Iid; 5] = [
    guid(
        0x0a753dcf,
        0xc4d8,
        0x4b91,
        [0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76],
    ),
    // ID3D12Fence1.
    guid(
        0x433685fe,
        0xe22b,
        0x4ca0,
        [0xa8, 0xdb, 0xb5, 0xb4, 0xf4, 0xdd, 0x0e, 0x4a],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
struct Fence {
    object: Object,
    /// Titles also read it straight from memory, at the fence's GPU
    /// address.
    value: AtomicU64,
    flags: u32,
    /// Events to set once the value reaches theirs (handles as integers),
    /// and since when.
    waiters: Mutex<Vec<(u64, usize, std::time::Instant)>>,
}

fn fence<'a>(this: This) -> &'a Fence {
    // SAFETY: called from fence methods only.
    unsafe { &*this.cast::<Fence>() }
}

pub(crate) extern "system" fn create(
    _: This,
    initial: u64,
    flags: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::debug!(initial, flags, "fence");
    let fence = Box::new(Fence {
        object: Object::new(&FUNCTIONS),
        value: AtomicU64::new(initial),
        flags,
        waiters: Mutex::new(Vec::new()),
    });
    object::hand_out(FENCE, fence, iid, &FENCE_IIDS, out)
}

fn set_event(event: usize) {
    #[cfg(windows)]
    // SAFETY: the title passed an event handle.
    unsafe {
        windows_sys::Win32::System::Threading::SetEvent(event as *mut c_void)
    };
    #[cfg(not(windows))]
    let _ = event;
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        FENCE,
        iid,
        object::is(iid, &FENCE_IIDS).then_some(this),
        out,
    )
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Fence>(this)
}
extern "system" fn completed(this: This) -> u64 {
    // A title polling for a value: held work that may run now does first.
    crate::queue::pump_held_if_free(crate::queue::Why::Fence);
    fence(this).value.load(Ordering::Acquire)
}
extern "system" fn set_event_on_completion(this: This, value: u64, event: *mut c_void) -> HRESULT {
    crate::queue::pump_held_if_free(crate::queue::Why::Fence);
    let fence = fence(this);
    // A wait with no event blocks until the value is reached: a Signal that
    // stands behind a submission left to the host GPU
    // (`crate::host::unwaited::signal_behind`) moves the fence once that
    // submission is finished, here if nothing has yet.
    #[cfg(windows)]
    if event.is_null() && fence.value.load(Ordering::Acquire) < value {
        crate::host::unwaited::settle(crate::host::unwaited::By::Signal);
    }
    let mut waiters = fence.waiters.lock().unwrap_or_else(|e| e.into_inner());
    if fence.value.load(Ordering::Acquire) >= value {
        if !event.is_null() {
            set_event(event as usize);
        }
        return S_OK;
    }
    if event.is_null() {
        // shortcut: a null event means "block until reached"; nothing can
        // reach it while no GPU work runs, so fail instead of hanging.
        tracing::warn!(value, "blocking fence wait not implemented");
        return E_NOTIMPL;
    }
    waiters.push((value, event as usize, std::time::Instant::now()));
    S_OK
}
/// The title's Signal from the CPU: what queues hold behind a Wait for it
/// may run now (`crate::hold`).
extern "system" fn signal(this: This, value: u64) -> HRESULT {
    let hr = set(this, value);
    crate::queue::pump_held(crate::queue::Why::Fence);
    hr
}

/// Moves a fence to `value` and wakes the events waiting for it (the
/// title's Signal from the CPU, which may also move it back, and a queue's
/// Signal on the D3D12 path, when the work before it has run).
pub(crate) fn set(this: This, value: u64) -> HRESULT {
    let fence = fence(this);
    let waiters = fence.waiters.lock().unwrap_or_else(|e| e.into_inner());
    fence.value.store(value, Ordering::Release);
    wake(waiters, value);
    S_OK
}

/// A queue's Signal paid once the GPU has run the work before it (the
/// Metal path): moves the fence up to `value` and wakes the events waiting
/// for it, and never moves it back. Payments come from several threads
/// (the title's, the submit worker, the completion worker); they are paid
/// in submission order, and should one still arrive behind a later one, a
/// title reading the value from memory never sees work it saw finished
/// become unfinished. Returns the fence's value after the call.
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
pub(crate) fn advance(this: This, value: u64) -> u64 {
    advance_as(this, value, queue_signals_store())
}

/// `MACBOX_METAL_FENCE_SET=1` (off by default, for comparing): a queue's
/// Signal on the Metal path stores its value as [`set`] does, so a value
/// behind the fence's moves it back, instead of only ever moving it up.
/// Payments are made in submission order either way.
fn queue_signals_store() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("MACBOX_METAL_FENCE_SET");
        if on {
            tracing::info!("MACBOX_METAL_FENCE_SET=1: queue Signals store their value, also one behind the fence's");
        }
        on
    })
}

/// Queue Signals that arrived with a value behind their fence's and left
/// it where it was: the only payments [`advance`] and [`set`] differ on.
static BEHIND: AtomicU64 = AtomicU64::new(0);

/// [`advance`]; with `store`, as [`set`] (the fence's value after the call
/// is then `value`).
fn advance_as(this: This, value: u64, store: bool) -> u64 {
    let fence = fence(this);
    let waiters = fence.waiters.lock().unwrap_or_else(|e| e.into_inner());
    if store {
        fence.value.store(value, Ordering::Release);
        wake(waiters, value);
        return value;
    }
    let before = fence.value.fetch_max(value, Ordering::AcqRel);
    if value < before {
        let n = BEHIND.fetch_add(1, Ordering::Relaxed) + 1;
        if n.is_power_of_two() {
            tracing::warn!(
                n,
                signal = value,
                fence = before,
                "metal: a queue Signal behind its fence's value left the fence there \
                 (MACBOX_METAL_FENCE_SET=1 stores it instead)"
            );
        }
    }
    let now = before.max(value);
    wake(waiters, now);
    now
}

/// Sets and drops the events waiting for `value` or less.
fn wake(mut waiters: std::sync::MutexGuard<'_, Vec<(u64, usize, std::time::Instant)>>, value: u64) {
    waiters.retain(|&(wanted, event, since)| {
        let reached = wanted <= value;
        if reached {
            set_event(event);
            let waited = since.elapsed().as_micros() as u64;
            WAITED.0.fetch_add(1, Ordering::Relaxed);
            WAITED.1.fetch_add(waited, Ordering::Relaxed);
            WAITED_EVER.0.fetch_add(1, Ordering::Relaxed);
            WAITED_EVER.1.fetch_add(waited, Ordering::Relaxed);
        }
        !reached
    });
}

/// Events the title waited on for a fence value, and their summed waits in
/// microseconds (the held-work frame line: work held back shows here as the
/// title's own waits).
static WAITED: (AtomicU64, AtomicU64) = (AtomicU64::new(0), AtomicU64::new(0));

/// As [`WAITED`], never reset: the Metal path's frame lines take the growth
/// (a title waiting on a fence event is a title waiting for the GPU).
static WAITED_EVER: (AtomicU64, AtomicU64) = (AtomicU64::new(0), AtomicU64::new(0));

/// Events set so far and their summed waits in nanoseconds (running sums).
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn waited_sums() -> (u64, u64) {
    (WAITED_EVER.0.load(Ordering::Relaxed), WAITED_EVER.1.load(Ordering::Relaxed) * 1000)
}

/// Events set since the last call and how long they waited, summed.
#[cfg(windows)]
pub(crate) fn take_waited() -> (u64, std::time::Duration) {
    let n = WAITED.0.swap(0, Ordering::Relaxed);
    (n, std::time::Duration::from_micros(WAITED.1.swap(0, Ordering::Relaxed)))
}

/// mac: whether an event of the title's waits for the fence to reach
/// `value` or less (E5's counter, `crate::host::unwaited::flights::two`).
#[cfg(windows)]
pub(crate) fn awaited(this: This, value: u64) -> bool {
    fence(this)
        .waiters
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .any(|&(wanted, _, _)| wanted <= value)
}

/// A fence's value.
#[cfg(windows)]
pub(crate) fn value(this: This) -> u64 {
    fence(this).value.load(Ordering::Acquire)
}

/// Where a fence's value lives in memory (titles read it there too).
#[cfg(windows)]
pub(crate) fn address(this: This) -> u64 {
    gpu_address(this)
}

/// Keeps a fence alive while a queue holds a Signal of it, until
/// [`let_go`].
#[cfg(windows)]
pub(crate) fn keep(this: This) {
    object::add_ref(this);
}
#[cfg(windows)]
pub(crate) fn let_go(this: This) {
    release(this);
}

extern "system" fn creation_flags(this: This) -> u32 {
    fence(this).flags
}
/// Where the value lives (GPU addresses are CPU addresses).
extern "system" fn gpu_address(this: This) -> u64 {
    (&raw const fence(this).value) as u64
}

/// IUnknown 3, object 4, device child 1, fence 3, fence 1 (2, a console
/// one among them).
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<FENCE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = completed as *const (); // 0x40
    f[9] = set_event_on_completion as *const (); // 0x48
    f[10] = signal as *const (); // 0x50
    f[11] = creation_flags as *const (); // 0x58
    f[12] = gpu_address as *const (); // 0x60
    Table(f)
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;

    #[cfg(windows)]
    #[test]
    fn signals_set_waiting_events() {
        use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0, WAIT_TIMEOUT};
        use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

        let mut f = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 1, 0, &FENCE_IIDS[0], &mut f), S_OK);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(f, 0x40)(f), 1);
        // SAFETY: plain auto-reset event.
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        assert!(!event.is_null());
        let wait = slot::<extern "system" fn(This, u64, *mut c_void) -> HRESULT>(f, 0x48);
        let signal = slot::<extern "system" fn(This, u64) -> HRESULT>(f, 0x50);
        assert_eq!(wait(f, 5, event), S_OK);
        // SAFETY: a valid event.
        assert_ne!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        assert_eq!(signal(f, 5), S_OK);
        // SAFETY: as above.
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        assert_eq!(wait(f, 5, event), S_OK, "already reached");
        // SAFETY: as above.
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        assert_eq!(wait(f, 9, std::ptr::null_mut()), E_NOTIMPL);
        // a console title reads the value at the fence's address.
        let at = slot::<extern "system" fn(This) -> u64>(f, 0x60)(f);
        // SAFETY: the fence's value.
        assert_eq!(unsafe { *(at as *const u64) }, 5);
        // A new wait after a rewind uses the current fence value.
        assert_eq!(signal(f, 2), S_OK);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(f, 0x40)(f), 2);
        assert_eq!(wait(f, 4, event), S_OK);
        // SAFETY: the event is still live.
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_TIMEOUT);
        assert_eq!(signal(f, 4), S_OK);
        // SAFETY: as above.
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        // SAFETY: ours.
        unsafe { CloseHandle(event) };
        assert_eq!(slot::<extern "system" fn(This) -> u32>(f, 0x10)(f), 0);
    }

    /// A queue's payments never move a fence back, whatever order they
    /// arrive in, while the title's own Signal still may.
    #[test]
    fn queue_payments_never_move_a_fence_back() {
        type Completed = extern "system" fn(This) -> u64;
        type Signal = extern "system" fn(This, u64) -> HRESULT;
        let mut f = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 3, 0, &FENCE_IIDS[0], &mut f), S_OK);
        assert_eq!(advance_as(f, 7, false), 7);
        // A payment that arrives late: the value stays, also in the memory
        // the title reads it from.
        assert_eq!(advance_as(f, 5, false), 7);
        assert_eq!(slot::<Completed>(f, 0x40)(f), 7);
        let at = slot::<Completed>(f, 0x60)(f);
        // SAFETY: the fence's value.
        assert_eq!(unsafe { *(at as *const u64) }, 7);
        // The title's Signal rewinds it; payments move it up from there.
        assert_eq!(slot::<Signal>(f, 0x50)(f, 2), S_OK);
        assert_eq!(slot::<Completed>(f, 0x40)(f), 2);
        assert_eq!(advance_as(f, 4, false), 4);
        // Payments racing from several threads leave the highest value.
        let at_fence = f as usize;
        let threads: Vec<_> = (0..8u64)
            .map(|t| {
                std::thread::spawn(move || {
                    for v in 0..1000u64 {
                        advance_as(at_fence as This, 10 + v * 8 + t, false);
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        assert_eq!(slot::<Completed>(f, 0x40)(f), 10 + 999 * 8 + 7);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(f, 0x10)(f), 0);
    }

    /// `MACBOX_METAL_FENCE_SET=1`: a queue's Signal stores its value as the
    /// title's own does; without it one behind the fence is counted.
    #[cfg(windows)]
    #[test]
    fn queue_payments_store_their_value_when_asked_to() {
        use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0, WAIT_TIMEOUT};
        use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

        type Completed = extern "system" fn(This) -> u64;
        let mut f = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 0, 0, &FENCE_IIDS[0], &mut f), S_OK);
        assert_eq!(advance_as(f, 9, true), 9);
        assert_eq!(advance_as(f, 3, true), 3);
        assert_eq!(slot::<Completed>(f, 0x40)(f), 3);
        // The default leaves the fence at 3 and counts the Signal behind it.
        let behind = BEHIND.load(Ordering::Relaxed);
        assert_eq!(advance_as(f, 1, false), 3);
        assert!(BEHIND.load(Ordering::Relaxed) > behind);
        assert_eq!(slot::<Completed>(f, 0x40)(f), 3);
        // An event waiting for a value is set by either once it is reached.
        // SAFETY: a plain manual-reset event of ours.
        let event = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
        type OnCompletion = extern "system" fn(This, u64, *mut c_void) -> HRESULT;
        assert_eq!(slot::<OnCompletion>(f, 0x48)(f, 6, event), S_OK);
        assert_eq!(advance_as(f, 5, true), 5);
        // SAFETY: as above.
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_TIMEOUT);
        assert_eq!(advance_as(f, 6, true), 6);
        // SAFETY: as above.
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        // SAFETY: ours.
        unsafe { CloseHandle(event) };
        assert_eq!(slot::<extern "system" fn(This) -> u32>(f, 0x10)(f), 0);
    }

    #[test]
    fn fence1_interface_is_created_and_queried() {
        const FENCE1_IID: Iid = guid(
            0x433685fe,
            0xe22b,
            0x4ca0,
            [0xa8, 0xdb, 0xb5, 0xb4, 0xf4, 0xdd, 0x0e, 0x4a],
        );
        type Query = extern "system" fn(This, *const Iid, *mut This) -> HRESULT;
        type Flags = extern "system" fn(This) -> u32;
        type Release = extern "system" fn(This) -> u32;

        // Direct creation as ID3D12Fence1, and GetCreationFlags at slot 0x58.
        let mut f1 = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 3, 0x5, &FENCE1_IID, &mut f1), S_OK);
        assert!(!f1.is_null());
        assert_eq!(slot::<Flags>(f1, 0x58)(f1), 0x5);
        assert_eq!(slot::<Release>(f1, 0x10)(f1), 0);

        // QueryInterface from ID3D12Fence to ID3D12Fence1 returns the same object.
        let mut f = std::ptr::null();
        assert_eq!(
            create(std::ptr::null(), 0, 0x2, &FENCE_IIDS[0], &mut f),
            S_OK
        );
        let mut queried = std::ptr::null();
        assert_eq!(slot::<Query>(f, 0x00)(f, &FENCE1_IID, &mut queried), S_OK);
        assert_eq!(queried, f);
        assert_eq!(slot::<Flags>(queried, 0x58)(queried), 0x2);
        assert_eq!(slot::<Release>(queried, 0x10)(queried), 1);
        assert_eq!(slot::<Release>(f, 0x10)(f), 0);
    }
}
