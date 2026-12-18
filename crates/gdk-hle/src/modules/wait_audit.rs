//! `MACBOX_WAIT_AUDIT=<seconds>`: the title's long waits, what each sleeps
//! on and what that object says.
//!
//! With the switch, the title's `WaitForSingleObject(Ex)`,
//! `WaitForMultipleObjects(Ex)` and `SleepConditionVariableCS`/`SRW` imports
//! come here instead of the host. A call notes on its thread's slot what it
//! waits for and since when (a dozen stores and one clock read), calls the
//! host, and clears the note. A thread of ours reads the slots once a second
//! and logs:
//!
//! * each wait that has lasted `<seconds>`, once, grouped by the title code
//!   that called it, with the state of its objects;
//! * a wait that sleeps on although its object says it should have returned
//!   (a set event, a semaphore with a count, a free mutex, an ended thread),
//!   seen so on three looks a second apart: a wakeup that never reached the
//!   thread. For a manual-reset event or an ended thread nothing else can
//!   have taken the signal, so that is certain; for the kinds a second
//!   waiter can take first it is only a suspicion in a busy pool;
//!
//! and the waiting thread logs when a wait that long returns, and with what,
//! which gives the order in which a stall came undone.
//!
//! Nothing is suspended and no signal is sent, so the audit does not disturb
//! the waits it looks at (a debugger does: stopping a thread makes Wine's
//! wait look at its object again). `MACBOX_WAIT_AUDIT=<seconds>,nudge` does
//! that on purpose, once, to a wait found asleep on a signalled object, and
//! logs whether it then returned.
//!
//! `MACBOX_WAIT_AUDIT=<seconds>,threads` also logs where every thread is
//! when the process faults (see [`threads`]): a hang that a title's own
//! watchdog ends with a fault is reported there as the watchdog's, and this
//! names the thread that hung.
//!
//! Without the switch the module serves nothing and the imports bind to the
//! host as before.
#![allow(non_snake_case)]
// The hooks are Windows code; elsewhere only the rules and their tests build.
#![cfg_attr(not(windows), allow(dead_code))]

use std::time::Duration;

use crate::HleModule;

#[cfg(windows)]
mod threads;

/// What `MACBOX_WAIT_AUDIT` asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Config {
    /// A wait this long is logged.
    after: Duration,
    /// Suspend and resume once a thread found asleep on a signalled object.
    nudge: bool,
    /// Log where every thread is when the process faults.
    threads: bool,
}

/// [`Config`] from the variable's value: seconds from 2 to 3600 (`1`: 10 s),
/// then `,nudge` for the nudge and `,threads` for the threads at a fault, in
/// either order; none for anything else.
fn rule(value: Option<&str>) -> Option<Config> {
    let mut words = value?.split(',').map(str::trim);
    let seconds = match words.next()?.parse::<u64>().ok()? {
        1 => 10,
        s @ 2..=3600 => s,
        _ => return None,
    };
    let mut config = Config {
        after: Duration::from_secs(seconds),
        nudge: false,
        threads: false,
    };
    for word in words {
        match word {
            "nudge" => config.nudge = true,
            "threads" => config.threads = true,
            _ => return None,
        }
    }
    Some(config)
}

/// The audit's settings; none when it is off.
pub(crate) fn config() -> Option<Config> {
    static CONFIG: std::sync::OnceLock<Option<Config>> = std::sync::OnceLock::new();
    *CONFIG.get_or_init(|| {
        let config = rule(std::env::var("MACBOX_WAIT_AUDIT").ok().as_deref());
        if let Some(c) = config {
            tracing::info!(
                after_s = c.after.as_secs(),
                nudge = c.nudge,
                threads = c.threads,
                "MACBOX_WAIT_AUDIT: the title's waits are noted; long ones and ones asleep on a signalled object are logged"
            );
        }
        config
    })
}

/// Whether the title's wait imports come here.
pub(crate) fn serving() -> bool {
    cfg!(windows) && config().is_some()
}

/// The call a thread waits in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum Call {
    Single,
    Multiple,
    ConditionCs,
    ConditionSrw,
}

impl Call {
    fn from(n: u8) -> Call {
        match n {
            0 => Call::Single,
            1 => Call::Multiple,
            2 => Call::ConditionCs,
            _ => Call::ConditionSrw,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Call::Single => "WaitForSingleObject",
            Call::Multiple => "WaitForMultipleObjects",
            Call::ConditionCs => "SleepConditionVariableCS",
            Call::ConditionSrw => "SleepConditionVariableSRW",
        }
    }

    /// Whether the objects are handles (whose state can be asked).
    fn handles(self) -> bool {
        matches!(self, Call::Single | Call::Multiple)
    }
}

/// What a waited object is, and its state when looked at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Object {
    Event {
        manual: bool,
        set: bool,
    },
    Semaphore {
        count: i32,
        max: i32,
    },
    Mutex {
        free: bool,
    },
    Thread {
        ended: bool,
    },
    Process {
        ended: bool,
    },
    /// Another kind of handle, or one that could not be asked.
    Other,
}

impl Object {
    /// Whether a wait on the object alone would return now; none if that
    /// cannot be told.
    fn ready(self) -> Option<bool> {
        match self {
            Object::Event { set, .. } => Some(set),
            Object::Semaphore { count, .. } => Some(count > 0),
            Object::Mutex { free } => Some(free),
            Object::Thread { ended } | Object::Process { ended } => Some(ended),
            Object::Other => None,
        }
    }

    /// Whether no other waiter can take the object's signal, so that a
    /// thread asleep on it while it is ready has certainly missed it.
    fn stays(self) -> bool {
        matches!(
            self,
            Object::Event { manual: true, .. } | Object::Thread { .. } | Object::Process { .. }
        )
    }
}

impl std::fmt::Display for Object {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Object::Event { manual, set } => write!(
                f,
                "{} event, {}",
                if manual { "manual-reset" } else { "auto-reset" },
                if set { "set" } else { "not set" }
            ),
            Object::Semaphore { count, max } => write!(f, "semaphore, count {count} of {max}"),
            Object::Mutex { free } => write!(f, "mutex, {}", if free { "free" } else { "owned" }),
            Object::Thread { ended } => {
                write!(f, "thread, {}", if ended { "ended" } else { "running" })
            }
            Object::Process { ended } => {
                write!(f, "process, {}", if ended { "ended" } else { "running" })
            }
            Object::Other => f.write_str("another kind of object"),
        }
    }
}

/// What the objects of a wait say about a thread still asleep in it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Verdict {
    /// The wait has reason to sleep, or it cannot be told.
    Asleep,
    /// The objects are ready, but a second waiter may take them first.
    Suspect,
    /// The objects are ready and stay so: the wait should have returned.
    Missed,
}

/// The verdict on a wait for `objects` (`all` of them, or any one), of
/// which `tracked` were noted.
fn verdict(all: bool, objects: &[Object], tracked: bool) -> Verdict {
    if objects.is_empty() {
        return Verdict::Asleep;
    }
    let ready = |o: &Object| o.ready() == Some(true);
    let (due, stays) = if all {
        // Every object must be ready, the ones not noted too.
        (
            tracked && objects.iter().all(ready),
            objects.iter().all(|o| o.stays()),
        )
    } else {
        (
            objects.iter().any(ready),
            objects.iter().any(|o| ready(o) && o.stays()),
        )
    };
    match (due, stays) {
        (false, _) => Verdict::Asleep,
        (true, false) => Verdict::Suspect,
        (true, true) => Verdict::Missed,
    }
}

/// Whether the bytes before a code address end in a call instruction, as
/// they do before a return address: `before` is the seven bytes up to it.
fn after_call(before: &[u8; 7]) -> bool {
    let b = |back: usize| before[7 - back];
    let register = |opcode: u8| opcode & 0xf8 == 0xd0;
    b(5) == 0xe8                                   // call rel32
        || (b(6) == 0xff && b(5) == 0x15)          // call [rip+disp32]
        || (b(2) == 0xff && register(b(1)))        // call reg
        || (b(3) == 0xff && b(2) & 0xf8 == 0x50)   // call [reg+disp8]
        || (b(6) == 0xff && b(5) & 0xf8 == 0x90)   // call [reg+disp32]
        || (b(7) == 0xff && b(6) == 0x94)          // call [base+index+disp32]
        || (b(4) == 0xff && b(3) == 0x54) // call [base+index+disp8]
}

/// Which faults get a thread dump (`threads`): the first access violation,
/// and the first write to the null page if that was not it (a watchdog's
/// deliberate fault after another crash). `seen` is 1 once a fault has been
/// dumped, plus 2 once a write to the null page has; the new `seen` if this
/// one is due.
#[cfg_attr(not(windows), allow(dead_code))]
fn due(seen: u8, null_write: bool) -> Option<u8> {
    match (seen, null_write) {
        (0, false) => Some(1),
        (0 | 1, true) => Some(3),
        _ => None,
    }
}

/// How a wait's timeout reads.
fn timeout_text(ms: u32) -> String {
    if ms == u32::MAX {
        "no timeout".into()
    } else {
        format!("{ms} ms")
    }
}

/// How a wait's result reads.
fn result_text(call: Call, result: u32) -> String {
    if !call.handles() {
        return if result != 0 {
            "woken"
        } else {
            "timed out or failed"
        }
        .into();
    }
    match result {
        0..0x40 => format!("object {result}"),
        0x80..0xc0 => format!("abandoned mutex {}", result - 0x80),
        0xc0 => "a queued call (alertable)".into(),
        0x102 => "timeout".into(),
        u32::MAX => "failed".into(),
        other => format!("{other:#x}"),
    }
}

/// Long waits that read the same, as one line each: the text, the threads
/// in it and the longest of their waits.
fn grouped(mut waits: Vec<(String, u32, Duration)>) -> Vec<(String, Vec<u32>, Duration)> {
    waits.sort();
    let mut groups: Vec<(String, Vec<u32>, Duration)> = Vec::new();
    for (text, thread, age) in waits {
        match groups.last_mut() {
            Some((last, threads, longest)) if *last == text => {
                threads.push(thread);
                *longest = (*longest).max(age);
            }
            _ => groups.push((text, vec![thread], age)),
        }
    }
    groups
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "wait audit",
        dlls: &["kernel32.dll", "kernelbase.dll", "api-ms-win-core-synch-*"],
        exports: imp::exports(),
    }
}

#[cfg(not(windows))]
mod imp {
    pub(super) fn exports() -> Vec<crate::HleExport> {
        Vec::new()
    }
}

#[cfg(windows)]
mod imp {
    use std::cell::Cell;
    use std::ffi::c_void;
    use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
    use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, AtomicUsize};
    use std::sync::{Once, OnceLock};
    use std::time::{Duration, Instant};

    use windows_sys::Win32::Foundation::{CloseHandle, GetLastError, SetLastError};
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, GetCurrentThreadId, GetExitCodeProcess, GetExitCodeThread, OpenThread,
        ResumeThread, SuspendThread,
    };

    use super::{Call, Config, Object, Verdict};
    use crate::modules::files::host;
    use crate::{HleExport, hle_export};

    /// Threads noted at once; a thread past these is not audited.
    const SLOTS: usize = 512;
    /// Objects noted of one wait.
    const OBJECTS: usize = 8;
    /// A wait is asked about its objects from this age on.
    const LOOK_AFTER: Duration = Duration::from_secs(2);
    /// Looks in a row that must find a wait asleep on ready objects.
    const LOOKS: u32 = 3;
    const STILL_ACTIVE: u32 = 259;

    /// What one thread waits for. Written by that thread only; `since` is
    /// written last on the way in and first on the way out, so a reader that
    /// finds it unchanged around its reads has one wait's note.
    #[repr(align(64))]
    struct Slot {
        /// The thread's id; 0: free.
        thread: AtomicU32,
        /// When the wait began ([`now`]); 0: not waiting.
        since: AtomicU64,
        call: AtomicU8,
        all: AtomicU8,
        count: AtomicU32,
        timeout: AtomicU32,
        objects: [AtomicUsize; OBJECTS],
        /// An address in the waiting call's frame, below its return address.
        stack: AtomicUsize,
    }

    static SLOT_TABLE: [Slot; SLOTS] = [const {
        Slot {
            thread: AtomicU32::new(0),
            since: AtomicU64::new(0),
            call: AtomicU8::new(0),
            all: AtomicU8::new(0),
            count: AtomicU32::new(0),
            timeout: AtomicU32::new(0),
            objects: [const { AtomicUsize::new(0) }; OBJECTS],
            stack: AtomicUsize::new(0),
        }
    }; SLOTS];

    /// The thread's slot, given back when the thread ends.
    struct Mine(Cell<Option<Option<&'static Slot>>>);

    impl Drop for Mine {
        fn drop(&mut self) {
            if let Some(Some(slot)) = self.0.get() {
                slot.since.store(0, Release);
                slot.thread.store(0, Release);
            }
        }
    }

    thread_local! {
        static MINE: Mine = const { Mine(Cell::new(None)) };
    }

    fn slot() -> Option<&'static Slot> {
        MINE.try_with(|mine| {
            if let Some(known) = mine.0.get() {
                return known;
            }
            // SAFETY: no arguments.
            let thread = unsafe { GetCurrentThreadId() };
            let start = (thread as usize / 4) % SLOTS;
            let claimed = (0..SLOTS)
                .map(|i| &SLOT_TABLE[(start + i) % SLOTS])
                .find(|s| {
                    s.thread
                        .compare_exchange(0, thread, Release, Relaxed)
                        .is_ok()
                });
            mine.0.set(Some(claimed));
            claimed
        })
        .ok()
        .flatten()
    }

    /// Microseconds since the first call, from 1.
    fn now() -> u64 {
        static START: OnceLock<Instant> = OnceLock::new();
        START.get_or_init(Instant::now).elapsed().as_micros() as u64 + 1
    }

    /// Runs the title's `wait` on `objects`, noted on the thread's slot while
    /// it lasts.
    #[inline(always)]
    fn audited(
        call: Call,
        objects: &[usize],
        all: bool,
        timeout: u32,
        wait: impl FnOnce() -> u32,
    ) -> u32 {
        audited_of(call, objects, objects.len(), all, timeout, wait)
    }

    /// As [`audited`] for a wait on `count` objects of which `objects` are
    /// the first.
    #[inline(always)]
    fn audited_of(
        call: Call,
        objects: &[usize],
        count: usize,
        all: bool,
        timeout: u32,
        wait: impl FnOnce() -> u32,
    ) -> u32 {
        let Some(config) = super::config() else {
            return wait();
        };
        static WATCH: Once = Once::new();
        WATCH.call_once(|| {
            let spawned = std::thread::Builder::new()
                .name("wait audit".into())
                .spawn(move || watch(config));
            if let Err(e) = spawned {
                tracing::warn!(error = %e, "wait audit: no thread to look at the waits; only returns are logged");
            }
            if config.threads {
                super::threads::arm();
            }
        });
        noting(config, call, objects, count, all, timeout, wait)
    }

    /// Runs `wait` with its note on the thread's slot (without one if every
    /// slot is taken), and logs its return if it lasted `config.after`.
    #[inline(always)]
    fn noting(
        config: Config,
        call: Call,
        objects: &[usize],
        count: usize,
        all: bool,
        timeout: u32,
        wait: impl FnOnce() -> u32,
    ) -> u32 {
        let Some(slot) = slot() else {
            return wait();
        };
        let marker = 0usize;
        let stack = std::hint::black_box(&raw const marker) as usize;
        slot.call.store(call as u8, Relaxed);
        slot.all.store(u8::from(all), Relaxed);
        slot.count.store(count as u32, Relaxed);
        slot.timeout.store(timeout, Relaxed);
        for (noted, &object) in slot.objects.iter().zip(objects) {
            noted.store(object, Relaxed);
        }
        slot.stack.store(stack, Relaxed);
        let began = now();
        slot.since.store(began, Release);
        let result = wait();
        slot.since.store(0, Release);
        let waited = Duration::from_micros(now() - began);
        if waited >= config.after {
            // SAFETY: no arguments; the title's last error is put back.
            let error = unsafe { GetLastError() };
            tracing::info!(
                thread = format_args!("{:#x}", slot.thread.load(Relaxed)),
                waited_s = format_args!("{:.1}", waited.as_secs_f64()),
                call = call.name(),
                timeout = %super::timeout_text(timeout),
                from = %callers(stack),
                result = %super::result_text(call, result),
                "wait audit: a long wait returned"
            );
            // SAFETY: as above.
            unsafe { SetLastError(error) };
        }
        result
    }

    /// Reads `out.len()` bytes of this process at `address` if they can all
    /// be read (a stack or code page may have gone since it was noted).
    pub(super) fn read(address: usize, out: &mut [u8]) -> bool {
        let mut done = 0usize;
        // SAFETY: our own process and a buffer of ours with its length; an
        // unreadable address fails the call instead of faulting.
        let ok = unsafe {
            ReadProcessMemory(
                GetCurrentProcess(),
                address as *const c_void,
                out.as_mut_ptr().cast(),
                out.len(),
                &mut done,
            )
        };
        ok != 0 && done == out.len()
    }

    /// Whether `address` lies in executable memory.
    fn executable(address: usize) -> bool {
        // SAFETY: plain data, filled by the call below.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: asks about an address; writes `info` only.
        let n = unsafe {
            VirtualQuery(
                address as *const c_void,
                &mut info,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        n != 0 && info.Protect & 0xf0 != 0
    }

    /// The title code a wait was called from: the first return addresses
    /// into a title image above `stack`, innermost first. Read from the
    /// stack as it stands, without stopping its thread.
    fn callers(stack: usize) -> String {
        const WORD: usize = size_of::<usize>();
        let mut bytes = [0u8; 160 * WORD];
        // Near a stack's base the whole window is not there: take less.
        let mut len = bytes.len();
        while len >= 8 * WORD && !read(stack, &mut bytes[..len]) {
            len /= 2;
        }
        if len < 8 * WORD {
            return "an unreadable stack".into();
        }
        let found: Vec<String> = bytes[..len]
            .as_chunks::<WORD>()
            .0
            .iter()
            .map(|&w| usize::from_le_bytes(w))
            .filter(|&a| a > 7 && gdk_loader::in_title_image(a) && executable(a))
            .filter(|&a| {
                let mut before = [0u8; 7];
                read(a - 7, &mut before) && super::after_call(&before)
            })
            .take(3)
            .map(gdk_loader::locate)
            .collect();
        if found.is_empty() {
            "no title code in sight".into()
        } else {
            found.join(" < ")
        }
    }

    /// What `handle` is and its state now. Asking takes nothing from the
    /// object (a zero wait would).
    fn object(handle: usize) -> Object {
        const TYPE_MISMATCH: i32 = 0xC000_0024_u32 as i32;
        type Query = extern "system" fn(*mut c_void, u32, *mut c_void, u32, *mut u32) -> i32;
        let handle = handle as *mut c_void;
        // The basic information of all three kinds is two 32-bit values.
        let ask = |query: Query| {
            let mut info = [0i32; 2];
            (
                query(handle, 0, info.as_mut_ptr().cast(), 8, std::ptr::null_mut()),
                info,
            )
        };
        match ask(host!("ntdll.dll", "NtQueryEvent": Query)) {
            // EVENT_BASIC_INFORMATION: type (0 manual-reset), state.
            (0, info) => {
                return Object::Event {
                    manual: info[0] == 0,
                    set: info[1] != 0,
                };
            }
            (TYPE_MISMATCH, _) => {}
            _ => return Object::Other,
        }
        if let (0, info) = ask(host!("ntdll.dll", "NtQuerySemaphore": Query)) {
            return Object::Semaphore {
                count: info[0],
                max: info[1],
            };
        }
        if let (0, info) = ask(host!("ntdll.dll", "NtQueryMutant": Query)) {
            // MUTANT_BASIC_INFORMATION: count (1 when free), owned by the
            // caller, abandoned (the byte after it).
            let abandoned = info[1].to_le_bytes()[1] != 0;
            return Object::Mutex {
                free: info[0] > 0 || abandoned,
            };
        }
        let mut code = 0u32;
        // SAFETY: a handle and an out value; a handle of another kind fails
        // the call.
        if unsafe { GetExitCodeThread(handle, &mut code) } != 0 {
            return Object::Thread {
                ended: code != STILL_ACTIVE,
            };
        }
        // SAFETY: as above.
        if unsafe { GetExitCodeProcess(handle, &mut code) } != 0 {
            return Object::Process {
                ended: code != STILL_ACTIVE,
            };
        }
        Object::Other
    }

    /// What the watcher remembers of a slot's wait, by its `since`.
    #[derive(Default, Clone, Copy)]
    struct Note {
        /// The wait already logged as long.
        long: u64,
        /// The wait found asleep on ready objects, and on how many looks.
        ready: (u64, u32),
        /// The wait nudged, and looks since.
        nudged: (u64, u32),
    }

    /// Suspends and resumes `thread` once, which makes Wine's wait look at
    /// its object again.
    fn nudge(thread: u32) -> bool {
        const THREAD_SUSPEND_RESUME: u32 = 2;
        // SAFETY: a thread id; the handle is closed below.
        let handle = unsafe { OpenThread(THREAD_SUSPEND_RESUME, 0, thread) };
        if handle.is_null() {
            return false;
        }
        // SAFETY: the handle just opened; every suspension is resumed.
        unsafe {
            let suspended = SuspendThread(handle) != u32::MAX;
            if suspended {
                ResumeThread(handle);
            }
            CloseHandle(handle);
            suspended
        }
    }

    /// Looks at the waits once a second.
    fn watch(config: Config) {
        let mut notes = vec![Note::default(); SLOTS];
        loop {
            std::thread::sleep(Duration::from_secs(1));
            let mut long = Vec::new();
            for (slot, note) in SLOT_TABLE.iter().zip(&mut notes) {
                look(config, slot, note, now(), &mut long);
            }
            for (text, threads, longest) in super::grouped(long) {
                let ids: Vec<String> = threads.iter().take(8).map(|t| format!("{t:#x}")).collect();
                tracing::info!(
                    threads = threads.len(),
                    asleep_s = format_args!("{:.0}", longest.as_secs_f64()),
                    ids = %ids.join(" "),
                    "wait audit: long wait: {text}"
                );
            }
        }
    }

    /// One look at one slot at `now`.
    fn look(
        config: Config,
        slot: &Slot,
        note: &mut Note,
        now: u64,
        long: &mut Vec<(String, u32, Duration)>,
    ) {
        let since = slot.since.load(Acquire);
        if note.nudged.0 != 0 && note.nudged.0 != since {
            tracing::warn!(
                thread = format_args!("{:#x}", slot.thread.load(Relaxed)),
                looks = note.nudged.1,
                "wait audit: the nudged wait has returned"
            );
            note.nudged = (0, 0);
        }
        if since == 0 {
            return;
        }
        let age = Duration::from_micros(now.saturating_sub(since));
        if age < LOOK_AFTER {
            return;
        }
        let call = Call::from(slot.call.load(Relaxed));
        let all = slot.all.load(Relaxed) != 0;
        let count = slot.count.load(Relaxed) as usize;
        let timeout = slot.timeout.load(Relaxed);
        let stack = slot.stack.load(Relaxed);
        let thread = slot.thread.load(Relaxed);
        let mut handles = [0usize; OBJECTS];
        for (to, from) in handles.iter_mut().zip(&slot.objects) {
            *to = from.load(Relaxed);
        }
        if slot.since.load(Acquire) != since {
            return;
        }
        let handles = &handles[..count.min(OBJECTS)];
        let objects: Vec<Object> = if call.handles() {
            handles.iter().map(|&h| object(h)).collect()
        } else {
            Vec::new()
        };
        let states = || match objects.as_slice() {
            [] => format!(
                "condition variable {:#x}",
                handles.first().copied().unwrap_or(0)
            ),
            [one] => one.to_string(),
            many => {
                let each: Vec<String> = many.iter().map(Object::to_string).collect();
                format!(
                    "{} of {count}: {}",
                    if all { "all" } else { "any" },
                    each.join("; ")
                )
            }
        };
        let verdict = super::verdict(all, &objects, count <= OBJECTS);
        if note.nudged.0 == since {
            note.nudged.1 += 1;
            if note.nudged.1 == LOOKS {
                tracing::warn!(
                    thread = format_args!("{thread:#x}"),
                    "wait audit: the nudged wait still sleeps: {}",
                    states()
                );
            }
        }
        if verdict == Verdict::Asleep {
            note.ready = (0, 0);
        } else {
            note.ready = if note.ready.0 == since {
                (since, note.ready.1 + 1)
            } else {
                (since, 1)
            };
            if note.ready.1 == LOOKS && slot.since.load(Acquire) == since {
                let handle = handles.first().copied().unwrap_or(0);
                tracing::warn!(
                    thread = format_args!("{thread:#x}"),
                    asleep_s = format_args!("{:.1}", age.as_secs_f64()),
                    call = call.name(),
                    handle = format_args!("{handle:#x}"),
                    timeout = %super::timeout_text(timeout),
                    from = %callers(stack),
                    certain = verdict == Verdict::Missed,
                    "wait audit: asleep on a signalled object ({LOOKS} looks a second apart): {}",
                    states()
                );
                if config.nudge && verdict == Verdict::Missed && nudge(thread) {
                    note.nudged = (since, 0);
                    tracing::warn!(
                        thread = format_args!("{thread:#x}"),
                        "wait audit: nudged (suspended and resumed once)"
                    );
                }
            }
        }
        if age >= config.after && note.long != since {
            note.long = since;
            long.push((
                format!(
                    "{}({}) from {}: {}",
                    call.name(),
                    super::timeout_text(timeout),
                    callers(stack),
                    states()
                ),
                thread,
                age,
            ));
        }
    }

    /// The handle `h` as a noted object.
    fn noted(h: *mut c_void) -> usize {
        h as usize
    }

    pub extern "system" fn WaitForSingleObject(handle: *mut c_void, ms: u32) -> u32 {
        audited(Call::Single, &[noted(handle)], false, ms, || {
            host!("kernel32.dll", "WaitForSingleObject": extern "system" fn(*mut c_void, u32) -> u32)(
                handle, ms,
            )
        })
    }

    pub extern "system" fn WaitForSingleObjectEx(
        handle: *mut c_void,
        ms: u32,
        alertable: i32,
    ) -> u32 {
        audited(Call::Single, &[noted(handle)], false, ms, || {
            host!("kernel32.dll", "WaitForSingleObjectEx": extern "system" fn(*mut c_void, u32, i32) -> u32)(
                handle, ms, alertable,
            )
        })
    }

    /// The first [`OBJECTS`] of the title's `count` handles.
    fn first(count: u32, handles: *const *mut c_void) -> ([usize; OBJECTS], usize) {
        let mut out = [0usize; OBJECTS];
        if handles.is_null() {
            return (out, 0);
        }
        // More than the API takes is the host's to refuse.
        let count = (count as usize).min(64);
        for (i, to) in out.iter_mut().enumerate().take(count) {
            // SAFETY: the title passes `count` handles.
            *to = unsafe { *handles.add(i) } as usize;
        }
        (out, count)
    }

    /// As [`audited`] for a wait on `count` handles, of which `first` holds
    /// the first: the count is noted in full, the handles as far as they fit.
    #[inline(always)]
    fn audited_many(
        first: ([usize; OBJECTS], usize),
        all: bool,
        ms: u32,
        wait: impl FnOnce() -> u32,
    ) -> u32 {
        let (handles, count) = first;
        audited_of(
            Call::Multiple,
            &handles[..count.min(OBJECTS)],
            count,
            all,
            ms,
            wait,
        )
    }

    pub extern "system" fn WaitForMultipleObjects(
        count: u32,
        handles: *const *mut c_void,
        all: i32,
        ms: u32,
    ) -> u32 {
        audited_many(first(count, handles), all != 0, ms, || {
            host!("kernel32.dll", "WaitForMultipleObjects": extern "system" fn(u32, *const *mut c_void, i32, u32) -> u32)(
                count, handles, all, ms,
            )
        })
    }

    pub extern "system" fn WaitForMultipleObjectsEx(
        count: u32,
        handles: *const *mut c_void,
        all: i32,
        ms: u32,
        alertable: i32,
    ) -> u32 {
        audited_many(first(count, handles), all != 0, ms, || {
            host!("kernel32.dll", "WaitForMultipleObjectsEx": extern "system" fn(u32, *const *mut c_void, i32, u32, i32) -> u32)(
                count, handles, all, ms, alertable,
            )
        })
    }

    pub extern "system" fn SleepConditionVariableCS(
        variable: *mut c_void,
        section: *mut c_void,
        ms: u32,
    ) -> i32 {
        audited(
            Call::ConditionCs,
            &[noted(variable), noted(section)],
            false,
            ms,
            || {
                host!("kernel32.dll", "SleepConditionVariableCS": extern "system" fn(*mut c_void, *mut c_void, u32) -> i32)(
                    variable, section, ms,
                ) as u32
            },
        ) as i32
    }

    pub extern "system" fn SleepConditionVariableSRW(
        variable: *mut c_void,
        lock: *mut c_void,
        ms: u32,
        flags: u32,
    ) -> i32 {
        audited(
            Call::ConditionSrw,
            &[noted(variable), noted(lock)],
            false,
            ms,
            || {
                host!("kernel32.dll", "SleepConditionVariableSRW": extern "system" fn(*mut c_void, *mut c_void, u32, u32) -> i32)(
                    variable, lock, ms, flags,
                ) as u32
            },
        ) as i32
    }

    pub(super) fn exports() -> Vec<HleExport> {
        vec![
            hle_export!(WaitForSingleObject),
            hle_export!(WaitForSingleObjectEx),
            hle_export!(WaitForMultipleObjects),
            hle_export!(WaitForMultipleObjectsEx),
            hle_export!(SleepConditionVariableCS),
            hle_export!(SleepConditionVariableSRW),
        ]
    }

    #[cfg(test)]
    mod tests {
        use std::sync::atomic::{AtomicBool, Ordering};

        use windows_sys::Win32::System::Threading::{
            CreateEventW, CreateSemaphoreW, GetCurrentThread, SetEvent,
        };

        use super::*;

        fn event(manual: bool, set: bool) -> *mut c_void {
            // SAFETY: an unnamed event with default security.
            unsafe {
                CreateEventW(
                    std::ptr::null(),
                    i32::from(manual),
                    i32::from(set),
                    std::ptr::null(),
                )
            }
        }

        #[test]
        fn objects_are_asked_without_taking_their_signal() {
            let auto = event(false, true);
            for _ in 0..2 {
                assert_eq!(
                    object(auto as usize),
                    Object::Event {
                        manual: false,
                        set: true
                    }
                );
            }
            let manual = event(true, false);
            assert_eq!(
                object(manual as usize),
                Object::Event {
                    manual: true,
                    set: false
                }
            );
            // SAFETY: an unnamed semaphore with default security.
            let semaphore = unsafe { CreateSemaphoreW(std::ptr::null(), 2, 5, std::ptr::null()) };
            for _ in 0..2 {
                assert_eq!(
                    object(semaphore as usize),
                    Object::Semaphore { count: 2, max: 5 }
                );
            }
            let thread = std::thread::spawn(|| ());
            use std::os::windows::io::AsRawHandle;
            let handle = thread.as_raw_handle();
            // Our own wait, not an audited one: the thread has ended after it.
            // SAFETY: a live handle of ours.
            unsafe { windows_sys::Win32::System::Threading::WaitForSingleObject(handle, 5000) };
            assert_eq!(object(handle as usize), Object::Thread { ended: true });
            // SAFETY: no arguments; the pseudo handle of this thread.
            let this = unsafe { GetCurrentThread() };
            assert_eq!(object(this as usize), Object::Thread { ended: false });
            assert_eq!(object(0x7ff0_1234), Object::Other);
            // SAFETY: handles made above.
            unsafe {
                CloseHandle(auto);
                CloseHandle(manual);
                CloseHandle(semaphore);
            }
        }

        /// A thread in an audited wait on `handle`, and its slot once the
        /// wait is noted.
        fn waiter(
            handle: usize,
            done: &'static AtomicBool,
        ) -> (std::thread::JoinHandle<u32>, &'static Slot) {
            let thread = std::thread::spawn(move || {
                let config = Config {
                    after: Duration::from_secs(3600),
                    nudge: false,
                    threads: false,
                };
                let result = noting(config, Call::Single, &[handle], 1, false, u32::MAX, || {
                    host!("kernel32.dll", "WaitForSingleObject": extern "system" fn(*mut c_void, u32) -> u32)(
                        handle as *mut c_void,
                        u32::MAX,
                    )
                });
                done.store(true, Ordering::SeqCst);
                result
            });
            let began = Instant::now();
            loop {
                let found = SLOT_TABLE.iter().find(|s| {
                    s.since.load(Acquire) != 0
                        && s.objects[0].load(Relaxed) == handle
                        && s.count.load(Relaxed) == 1
                });
                if let Some(slot) = found {
                    return (thread, slot);
                }
                assert!(
                    began.elapsed() < Duration::from_secs(10),
                    "the wait was never noted"
                );
                std::thread::sleep(Duration::from_millis(1));
            }
        }

        #[test]
        fn a_wait_is_noted_while_it_lasts_and_its_caller_is_left_alone() {
            static DONE: AtomicBool = AtomicBool::new(false);
            let handle = event(false, false);
            let (thread, slot) = waiter(handle as usize, &DONE);
            assert_eq!(Call::from(slot.call.load(Relaxed)), Call::Single);
            assert_eq!(slot.timeout.load(Relaxed), u32::MAX);
            assert_ne!(slot.thread.load(Relaxed), 0);
            // The stack of a sleeping thread is read without stopping it;
            // a test has no title image, so no caller is named.
            assert_eq!(callers(slot.stack.load(Relaxed)), "no title code in sight");
            assert_eq!(
                object(handle as usize),
                Object::Event {
                    manual: false,
                    set: false
                }
            );
            assert!(!DONE.load(Ordering::SeqCst));
            // SAFETY: the event made above.
            unsafe { SetEvent(handle) };
            assert_eq!(thread.join().ok(), Some(0));
            assert_eq!(
                slot.since.load(Acquire),
                0,
                "the note is cleared when the wait returns"
            );
            // SAFETY: as above.
            unsafe { CloseHandle(handle) };
        }

        #[test]
        fn the_slot_is_given_back_when_its_thread_ends() {
            let id = std::thread::spawn(|| {
                let slot = slot();
                assert!(slot.is_some());
                slot.map(|s| s.thread.load(Relaxed))
            })
            .join()
            .ok()
            .flatten()
            .unwrap_or(0);
            assert_ne!(id, 0);
            assert!(SLOT_TABLE.iter().all(|s| s.thread.load(Relaxed) != id));
        }

        #[test]
        fn a_look_finds_a_wait_asleep_on_a_set_event_and_logs_a_long_one_once() {
            // A wait that cannot be: noted by hand on a free slot, on a
            // manual-reset event that is set.
            let handle = event(true, true);
            let marker = 0usize;
            let slot = SLOT_TABLE.iter().rev().find(|s| {
                s.thread
                    .compare_exchange(0, u32::MAX - 3, Release, Relaxed)
                    .is_ok()
            });
            let Some(slot) = slot else {
                panic!("no free slot");
            };
            slot.call.store(Call::Single as u8, Relaxed);
            slot.all.store(0, Relaxed);
            slot.count.store(1, Relaxed);
            slot.timeout.store(u32::MAX, Relaxed);
            slot.objects[0].store(handle as usize, Relaxed);
            slot.stack.store(&raw const marker as usize, Relaxed);
            slot.since.store(7, Release);
            let config = Config {
                after: Duration::from_secs(10),
                nudge: false,
                threads: false,
            };
            let mut note = Note::default();
            let mut long = Vec::new();
            let second = 1_000_000;
            // Too young to be asked.
            look(config, slot, &mut note, 7 + second, &mut long);
            assert_eq!(note.ready, (0, 0));
            for looks in 1..=4 {
                look(config, slot, &mut note, 7 + (2 + looks) * second, &mut long);
                assert_eq!(note.ready, (7, looks as u32));
            }
            assert!(long.is_empty(), "not long yet: {long:?}");
            // Long: logged once.
            look(config, slot, &mut note, 7 + 11 * second, &mut long);
            look(config, slot, &mut note, 7 + 12 * second, &mut long);
            assert_eq!(long.len(), 1, "{long:?}");
            let (text, thread, age) = &long[0];
            assert_eq!(
                text,
                "WaitForSingleObject(no timeout) from no title code in sight: manual-reset event, set"
            );
            assert_eq!((*thread, *age), (u32::MAX - 3, Duration::from_secs(11)));
            // The next wait of the thread starts afresh.
            // SAFETY: the event made above.
            unsafe { windows_sys::Win32::System::Threading::ResetEvent(handle) };
            slot.since.store(9, Release);
            look(config, slot, &mut note, 9 + 3 * second, &mut long);
            assert_eq!(note.ready, (0, 0));
            slot.since.store(0, Release);
            slot.thread.store(0, Release);
            // SAFETY: as above.
            unsafe { CloseHandle(handle) };
        }

        /// What the note costs a wait that returns at once; run with
        /// `--ignored --nocapture`.
        #[test]
        #[ignore = "a measurement"]
        fn cost_of_a_noted_wait() {
            let handle = event(true, true);
            let wait = host!("kernel32.dll", "WaitForSingleObject": extern "system" fn(*mut c_void, u32) -> u32);
            let config = Config {
                after: Duration::from_secs(3600),
                nudge: false,
                threads: false,
            };
            const N: u32 = 2_000_000;
            let mut best = [f64::MAX; 2];
            for _ in 0..5 {
                let began = Instant::now();
                for _ in 0..N {
                    std::hint::black_box(wait(handle, 0));
                }
                best[0] = best[0].min(began.elapsed().as_nanos() as f64 / f64::from(N));
                let began = Instant::now();
                for _ in 0..N {
                    let noted = [handle as usize];
                    std::hint::black_box(noting(config, Call::Single, &noted, 1, false, 0, || {
                        wait(handle, 0)
                    }));
                }
                best[1] = best[1].min(began.elapsed().as_nanos() as f64 / f64::from(N));
            }
            println!(
                "a wait that returns at once: {:.0} ns from the host, {:.0} ns noted",
                best[0], best[1]
            );
            // SAFETY: the event made above.
            unsafe { CloseHandle(handle) };
        }

        #[test]
        fn an_unreadable_stack_is_said_so() {
            assert_eq!(callers(16), "an unreadable stack");
        }

        #[test]
        fn a_nudge_leaves_a_sleeping_wait_asleep() {
            static DONE: AtomicBool = AtomicBool::new(false);
            let handle = event(true, false);
            let (thread, slot) = waiter(handle as usize, &DONE);
            for _ in 0..20 {
                assert!(nudge(slot.thread.load(Relaxed)));
            }
            std::thread::sleep(Duration::from_millis(50));
            assert!(
                !DONE.load(Ordering::SeqCst),
                "a nudge alone ended a wait on an event that is not set"
            );
            // SAFETY: the event made above.
            unsafe { SetEvent(handle) };
            assert_eq!(thread.join().ok(), Some(0));
            // SAFETY: as above.
            unsafe { CloseHandle(handle) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_reads_seconds_and_the_nudge() {
        let secs = |s| Duration::from_secs(s);
        assert_eq!(rule(None), None);
        assert_eq!(rule(Some("")), None);
        assert_eq!(rule(Some("0")), None);
        assert_eq!(rule(Some("on")), None);
        assert_eq!(rule(Some("3601")), None);
        assert_eq!(
            rule(Some("1")),
            Some(Config {
                after: secs(10),
                nudge: false,
                threads: false
            })
        );
        assert_eq!(
            rule(Some("5")),
            Some(Config {
                after: secs(5),
                nudge: false,
                threads: false
            })
        );
        assert_eq!(
            rule(Some(" 30,nudge ")),
            Some(Config {
                after: secs(30),
                nudge: true,
                threads: false
            })
        );
        assert_eq!(
            rule(Some("10,threads")),
            Some(Config {
                after: secs(10),
                nudge: false,
                threads: true
            })
        );
        assert_eq!(
            rule(Some("10, threads ,nudge")),
            Some(Config {
                after: secs(10),
                nudge: true,
                threads: true
            })
        );
        assert_eq!(rule(Some("nudge")), None);
        assert_eq!(rule(Some("10,thread")), None);
        assert_eq!(rule(Some("10,")), None);
    }

    #[test]
    fn the_first_fault_and_the_first_null_write_are_due_a_dump() {
        // The watchdog's null write first: one dump.
        assert_eq!(due(0, true), Some(3));
        assert_eq!(due(3, true), None);
        assert_eq!(due(3, false), None);
        // Another crash first, the null write after it: two.
        assert_eq!(due(0, false), Some(1));
        assert_eq!(due(1, false), None);
        assert_eq!(due(1, true), Some(3));
    }

    #[test]
    fn a_wait_asleep_on_a_ready_object_is_missed_or_suspect() {
        let set = |manual| Object::Event { manual, set: true };
        let unset = Object::Event {
            manual: true,
            set: false,
        };
        let semaphore = |count| Object::Semaphore { count, max: 8 };
        // Any: one ready object is enough; certain only if it stays ready.
        assert_eq!(verdict(false, &[unset], true), Verdict::Asleep);
        assert_eq!(verdict(false, &[set(true)], true), Verdict::Missed);
        assert_eq!(verdict(false, &[set(false)], true), Verdict::Suspect);
        assert_eq!(
            verdict(false, &[semaphore(0), semaphore(2)], true),
            Verdict::Suspect
        );
        assert_eq!(
            verdict(false, &[semaphore(1), Object::Thread { ended: true }], true),
            Verdict::Missed
        );
        assert_eq!(
            verdict(false, &[Object::Mutex { free: true }], true),
            Verdict::Suspect
        );
        assert_eq!(
            verdict(false, &[Object::Other, unset], true),
            Verdict::Asleep
        );
        // A ready object among the noted ones is enough, others unseen.
        assert_eq!(verdict(false, &[set(true)], false), Verdict::Missed);
        // All: every object, and none unseen.
        assert_eq!(verdict(true, &[set(true), unset], true), Verdict::Asleep);
        assert_eq!(
            verdict(true, &[set(true), set(true)], true),
            Verdict::Missed
        );
        assert_eq!(
            verdict(true, &[set(true), semaphore(1)], true),
            Verdict::Suspect
        );
        assert_eq!(
            verdict(true, &[set(true), set(true)], false),
            Verdict::Asleep
        );
        assert_eq!(
            verdict(true, &[set(true), Object::Other], true),
            Verdict::Asleep
        );
        // A condition variable has no object to ask.
        assert_eq!(verdict(false, &[], true), Verdict::Asleep);
    }

    #[test]
    fn return_addresses_follow_a_call() {
        // call rel32; call [rip+disp32]; call rax; call r9; call [rax+8];
        // call [rbx+0x100]; call [rax+rcx*8+0x10].
        assert!(after_call(&[0x90, 0x90, 0xe8, 1, 2, 3, 4]));
        assert!(after_call(&[0x90, 0xff, 0x15, 1, 2, 3, 4]));
        assert!(after_call(&[0x90, 0x90, 0x90, 0x90, 0x90, 0xff, 0xd0]));
        assert!(after_call(&[0x90, 0x90, 0x90, 0x90, 0x41, 0xff, 0xd1]));
        assert!(after_call(&[0x90, 0x90, 0x90, 0x90, 0xff, 0x50, 0x08]));
        assert!(after_call(&[0x90, 0xff, 0x93, 0, 1, 0, 0]));
        assert!(after_call(&[0x90, 0x90, 0x90, 0xff, 0x54, 0xc8, 0x10]));
        // A pointer into data, or into the middle of other code.
        assert!(!after_call(&[0; 7]));
        assert!(!after_call(&[0x48, 0x89, 0x5c, 0x24, 0x08, 0x48, 0x83]));
    }

    #[test]
    fn results_and_timeouts_read_plainly() {
        assert_eq!(timeout_text(u32::MAX), "no timeout");
        assert_eq!(timeout_text(250), "250 ms");
        assert_eq!(result_text(Call::Single, 0), "object 0");
        assert_eq!(result_text(Call::Multiple, 3), "object 3");
        assert_eq!(result_text(Call::Multiple, 0x81), "abandoned mutex 1");
        assert_eq!(result_text(Call::Single, 0x102), "timeout");
        assert_eq!(result_text(Call::Single, u32::MAX), "failed");
        assert_eq!(result_text(Call::ConditionCs, 1), "woken");
        assert_eq!(result_text(Call::ConditionSrw, 0), "timed out or failed");
    }

    #[test]
    fn long_waits_that_read_the_same_share_a_line() {
        let ms = Duration::from_millis;
        let groups = grouped(vec![
            ("b".into(), 0x30, ms(10)),
            ("a".into(), 0x20, ms(30)),
            ("b".into(), 0x10, ms(50)),
            ("a".into(), 0x40, ms(20)),
        ]);
        assert_eq!(
            groups,
            vec![
                ("a".to_owned(), vec![0x20, 0x40], ms(30)),
                ("b".to_owned(), vec![0x10, 0x30], ms(50)),
            ]
        );
    }

    #[test]
    fn objects_read_plainly() {
        assert_eq!(
            Object::Event {
                manual: true,
                set: true
            }
            .to_string(),
            "manual-reset event, set"
        );
        assert_eq!(
            Object::Event {
                manual: false,
                set: false
            }
            .to_string(),
            "auto-reset event, not set"
        );
        assert_eq!(
            Object::Semaphore { count: 0, max: 64 }.to_string(),
            "semaphore, count 0 of 64"
        );
        assert_eq!(Object::Mutex { free: false }.to_string(), "mutex, owned");
        assert_eq!(Object::Thread { ended: true }.to_string(), "thread, ended");
    }

    #[test]
    fn the_module_serves_nothing_when_off() {
        // The registry lists the module only when the switch is given.
        if !serving() {
            assert!(crate::registry().iter().all(|m| m.name != "wait audit"));
        }
    }
}
