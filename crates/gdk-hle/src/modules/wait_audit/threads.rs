//! `MACBOX_WAIT_AUDIT=<seconds>,threads`: where every thread is when the
//! process faults.
//!
//! A hang can end as a fault: a title's watchdog thread writes to address 0
//! once its main loop has stopped for too long, and the crash report then
//! shows the watchdog, not the thread that hung. With `threads`, the first
//! access violation that no handler ahead of this one claims, and the first
//! write to the null page if that was not it, log every thread: where it
//! runs or waits, and the return addresses on its stack, innermost first
//! (read from the stack by what precedes them, as the long waits' callers
//! are: an address there may be a stale one).
//!
//! At such a fault a stuck thread may hold the heap, the loader lock or the
//! log. So the faulting thread only hands over to a thread made beforehand
//! and waits for it, 15 s at most, and that thread
//!
//! 1. writes raw lines to stderr with no allocation and no lock of ours,
//!    each address as `<allocation base>+<offset>`, and each thread stopped
//!    only for the two system calls that read its registers and stack;
//! 2. then says the same through the log with module and thread names,
//!    which can block: the raw lines are out by then.

use std::ffi::c_void;
use std::fmt::Write as _;
use std::os::windows::io::AsRawHandle;
use std::sync::Once;
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicUsize};

use windows_sys::Win32::Foundation::{CloseHandle, EXCEPTION_ACCESS_VIOLATION, HANDLE, LocalFree};
use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, CONTEXT, CONTEXT_FULL_AMD64, EXCEPTION_POINTERS, GetThreadContext,
};
use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
use windows_sys::Win32::System::Threading::{
    CreateEventW, GetCurrentProcess, GetCurrentThreadId, GetThreadDescription, GetThreadId,
    INFINITE, OpenThread, ResumeThread, SetEvent, SuspendThread, WaitForSingleObject,
};

use super::imp::read;
use crate::modules::files::host;

/// Threads looked at in one dump.
const THREADS: usize = 1024;
/// Stack words read of each thread, and return addresses kept of them.
const WORDS: usize = 192;
const CALLERS: usize = 14;
/// How long the faulting thread waits for the dump.
const WAIT_MS: u32 = 15_000;
/// Addresses below this are the null page.
const NULL_PAGE: usize = 0x1_0000;
const THREAD_SUSPEND_RESUME: u32 = 0x2;
const THREAD_GET_CONTEXT: u32 = 0x8;
const THREAD_QUERY_INFORMATION: u32 = 0x40;
const THREAD_QUERY_LIMITED_INFORMATION: u32 = 0x800;

/// The faults dumped so far ([`super::due`]).
static SEEN: AtomicU8 = AtomicU8::new(0);
/// A dump is being made.
static BUSY: AtomicBool = AtomicBool::new(false);
/// Dumps finished.
static DUMPS: AtomicU32 = AtomicU32::new(0);
/// The events that start a dump and say it is done, and stderr's handle.
static GO: AtomicUsize = AtomicUsize::new(0);
static DONE: AtomicUsize = AtomicUsize::new(0);
static ERR: AtomicUsize = AtomicUsize::new(0);
/// The fault being dumped: its thread, where it ran, its stack pointer, the
/// address it touched and how (1: a write, 8: an execute, else a read).
static FAULT: [AtomicUsize; 5] = [const { AtomicUsize::new(0) }; 5];

/// The fault a dump is for.
#[derive(Clone, Copy, Default)]
struct Fault {
    thread: u32,
    rip: usize,
    rsp: usize,
    address: usize,
    kind: usize,
}

impl Fault {
    fn noted() -> Fault {
        let at = |i: usize| FAULT[i].load(Relaxed);
        Fault {
            thread: at(0) as u32,
            rip: at(1),
            rsp: at(2),
            address: at(3),
            kind: at(4),
        }
    }

    fn access(&self) -> &'static str {
        match self.kind {
            1 => "write",
            8 => "execute",
            _ => "read",
        }
    }
}

/// How a thread was looked at.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum How {
    /// Stopped for its registers and stack, then let go.
    Stopped,
    /// The faulting thread: as the fault left it.
    Faulted,
    /// It could not be stopped, or its registers not read.
    Unseen,
}

/// One thread in a dump.
#[derive(Clone, Copy)]
struct Entry {
    id: u32,
    how: How,
    rip: usize,
    rsp: usize,
    /// Return addresses on its stack, innermost first.
    callers: [usize; CALLERS],
    count: usize,
}

impl Entry {
    fn callers(&self) -> &[usize] {
        &self.callers[..self.count]
    }
}

/// `NtGetNextThread`: the process's threads one after another, as handles,
/// without the heap (a snapshot allocates).
type Next = extern "system" fn(HANDLE, HANDLE, u32, u32, u32, *mut HANDLE) -> i32;

fn next_thread() -> Next {
    host!("ntdll.dll", "NtGetNextThread": Next)
}

/// `WriteFile`, through the host: the binding needs a feature this crate
/// does not otherwise use.
type Write = extern "system" fn(HANDLE, *const u8, u32, *mut u32, *mut c_void) -> i32;

fn write_file() -> Write {
    host!("kernel32.dll", "WriteFile": Write)
}

/// Starts the thread that makes the dumps and has faults reported to it.
/// Once; allocates and looks up all a dump needs now, while all is well.
pub(super) fn arm() {
    static ARMED: Once = Once::new();
    ARMED.call_once(|| {
        if crate::host::function("ntdll.dll", "NtGetNextThread").is_none() {
            tracing::warn!("wait audit threads: the host lacks NtGetNextThread; no thread dump at a fault");
            return;
        }
        // Both looked up now: the lookup may lock, a dump must not.
        let _ = (next_thread(), write_file());
        // SAFETY: two unnamed auto-reset events, unset; kept for good.
        let (go, done) = unsafe {
            (
                CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()),
                CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()),
            )
        };
        if go.is_null() || done.is_null() {
            tracing::warn!("wait audit threads: no events; no thread dump at a fault");
            return;
        }
        GO.store(go as usize, Relaxed);
        DONE.store(done as usize, Relaxed);
        ERR.store(std::io::stderr().as_raw_handle() as usize, Relaxed);
        let spawned = std::thread::Builder::new()
            .name("wait audit threads".into())
            .spawn(serve);
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "wait audit threads: no thread to make the dump");
            return;
        }
        // SAFETY: registers a handler that stays for the process's life.
        // Last in the chain: handlers that claim their own faults (guarded
        // pages) run first, so this one sees only what they pass on.
        unsafe { AddVectoredExceptionHandler(0, Some(on_fault)) };
        tracing::info!(
            "wait audit threads: at the first access violation (and the first write to the null page) every \
             thread's place is logged, raw on stderr first"
        );
    });
}

/// Dumps finished so far.
#[cfg(test)]
fn dumps() -> u32 {
    DUMPS.load(Relaxed)
}

/// Hands a fault that is due a dump to the dump thread and waits for it.
/// Nothing here allocates or takes a lock; the fault always goes on to the
/// next handler.
unsafe extern "system" fn on_fault(info: *mut EXCEPTION_POINTERS) -> i32 {
    const CONTINUE_SEARCH: i32 = 0;
    // SAFETY: the system passes valid exception pointers.
    let (record, context) = unsafe { (&*(*info).ExceptionRecord, &*(*info).ContextRecord) };
    if record.ExceptionCode != EXCEPTION_ACCESS_VIOLATION || record.NumberParameters < 2 {
        return CONTINUE_SEARCH;
    }
    let kind = record.ExceptionInformation[0];
    let address = record.ExceptionInformation[1];
    let null_write = kind == 1 && address < NULL_PAGE;
    if super::due(SEEN.load(Relaxed), null_write).is_none() || BUSY.swap(true, Acquire) {
        return CONTINUE_SEARCH;
    }
    let Some(seen) = super::due(SEEN.load(Relaxed), null_write) else {
        BUSY.store(false, Release);
        return CONTINUE_SEARCH;
    };
    SEEN.store(seen, Relaxed);
    // SAFETY: no arguments.
    let thread = unsafe { GetCurrentThreadId() };
    let fault = [
        thread as usize,
        context.Rip as usize,
        context.Rsp as usize,
        address,
        kind,
    ];
    for (noted, value) in FAULT.iter().zip(fault) {
        noted.store(value, Relaxed);
    }
    // SAFETY: the two events made in `arm`, which registered this handler
    // after them. The dump thread clears `BUSY`; if it never finishes, later
    // faults pass by.
    unsafe {
        SetEvent(GO.load(Relaxed) as HANDLE);
        WaitForSingleObject(DONE.load(Relaxed) as HANDLE, WAIT_MS);
    }
    CONTINUE_SEARCH
}

/// The dump thread: one dump for each fault handed over.
fn serve() {
    let mut entries: Vec<Entry> = Vec::with_capacity(THREADS);
    loop {
        // SAFETY: the event made in `arm`.
        unsafe { WaitForSingleObject(GO.load(Relaxed) as HANDLE, INFINITE) };
        let fault = Fault::noted();
        collect(&fault, &mut entries);
        raw(&fault, &entries);
        named(&fault, &entries);
        DUMPS.fetch_add(1, Relaxed);
        BUSY.store(false, Release);
        // SAFETY: as above.
        unsafe { SetEvent(DONE.load(Relaxed) as HANDLE) };
    }
}

/// Every other thread of the process into `entries` (as many as it has room
/// for without growing), each stopped only while its registers and stack
/// are read.
fn collect(fault: &Fault, entries: &mut Vec<Entry>) {
    entries.clear();
    let next = next_thread();
    let access = THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION;
    // SAFETY: no arguments.
    let me = unsafe { GetCurrentThreadId() };
    let mut regions = Regions::default();
    let mut last: HANDLE = std::ptr::null_mut();
    while entries.len() < entries.capacity() {
        let mut thread: HANDLE = std::ptr::null_mut();
        // SAFETY: our own process, the handle the call before gave (or
        // none) and an out handle, which a failed call leaves null.
        let status = unsafe { next(GetCurrentProcess(), last, access, 0, 0, &mut thread) };
        if !last.is_null() {
            // SAFETY: a handle this loop was given.
            unsafe { CloseHandle(last) };
        }
        last = thread;
        if status != 0 || thread.is_null() {
            break;
        }
        // SAFETY: the handle just given.
        let id = unsafe { GetThreadId(thread) };
        if id != me {
            entries.push(look(thread, id, fault, &mut regions));
        }
    }
    if !last.is_null() {
        // SAFETY: as above.
        unsafe { CloseHandle(last) };
    }
}

/// One thread: where it is and the return addresses on its stack.
fn look(thread: HANDLE, id: u32, fault: &Fault, regions: &mut Regions) -> Entry {
    let mut entry = Entry {
        id,
        how: How::Unseen,
        rip: 0,
        rsp: 0,
        callers: [0; CALLERS],
        count: 0,
    };
    let mut stack = [0u8; WORDS * size_of::<usize>()];
    let mut len = 0;
    if id == fault.thread {
        // It waits in `on_fault`: its place is the fault's.
        (entry.how, entry.rip, entry.rsp) = (How::Faulted, fault.rip, fault.rsp);
        len = read_stack(fault.rsp, &mut stack);
    } else {
        // SAFETY: a handle with the rights asked for in `collect`. While the
        // thread is stopped only system calls are made: no allocation and
        // no lock it could hold. Every stop is undone.
        unsafe {
            if SuspendThread(thread) == u32::MAX {
                return entry;
            }
            let mut context: CONTEXT = std::mem::zeroed();
            context.ContextFlags = CONTEXT_FULL_AMD64;
            if GetThreadContext(thread, &mut context) != 0 {
                (entry.how, entry.rip, entry.rsp) =
                    (How::Stopped, context.Rip as usize, context.Rsp as usize);
                len = read_stack(entry.rsp, &mut stack);
            }
            ResumeThread(thread);
        }
    }
    for word in stack[..len].as_chunks::<{ size_of::<usize>() }>().0 {
        if entry.count == CALLERS {
            break;
        }
        let address = usize::from_le_bytes(*word);
        if regions.code(address) && returns_to(address) {
            entry.callers[entry.count] = address;
            entry.count += 1;
        }
    }
    entry
}

/// Reads the stack from `rsp` up: as much of `out` as is there (near a
/// stack's base the whole window is not). The bytes read.
fn read_stack(rsp: usize, out: &mut [u8]) -> usize {
    let mut len = out.len();
    while len >= 8 * size_of::<usize>() {
        if read(rsp, &mut out[..len]) {
            return len;
        }
        len /= 2;
    }
    0
}

/// Whether the code before `address` is a call, as before a return address.
fn returns_to(address: usize) -> bool {
    let mut before = [0u8; 7];
    read(address - 7, &mut before) && super::after_call(&before)
}

/// What the system says of the memory at `address`.
fn query(address: usize) -> Option<MEMORY_BASIC_INFORMATION> {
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
    (n != 0).then_some(info)
}

/// The start of the allocation `address` lies in (an image's base, for
/// code); 0 if it lies in none.
fn base_of(address: usize) -> usize {
    query(address).map_or(0, |info| info.AllocationBase as usize)
}

/// The last memory regions asked about, and whether each is committed code:
/// most words of a stack fall into a few.
#[derive(Default)]
struct Regions {
    known: [(usize, usize, bool); 8],
    next: usize,
}

impl Regions {
    /// Whether `address` lies in committed executable memory.
    fn code(&mut self, address: usize) -> bool {
        if !(NULL_PAGE..0x7fff_ffff_0000).contains(&address) {
            return false;
        }
        if let Some(&(_, _, code)) = self
            .known
            .iter()
            .find(|(start, end, _)| (*start..*end).contains(&address))
        {
            return code;
        }
        let Some(info) = query(address) else {
            return false;
        };
        let start = info.BaseAddress as usize;
        let code = info.State == MEM_COMMIT && info.Protect & 0xf0 != 0;
        self.known[self.next] = (start, start.saturating_add(info.RegionSize), code);
        self.next = (self.next + 1) % self.known.len();
        code
    }
}

/// A line built in place and written to stderr with one `WriteFile`: no
/// allocation, no stderr lock.
struct Line([u8; 1024], usize);

impl std::fmt::Write for Line {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        let n = s.len().min(self.0.len() - 1 - self.1);
        self.0[self.1..self.1 + n].copy_from_slice(&s.as_bytes()[..n]);
        self.1 += n;
        Ok(())
    }
}

impl Line {
    fn new() -> Line {
        Line([0; 1024], 0)
    }

    fn send(mut self) {
        self.0[self.1] = b'\n';
        let mut written = 0u32;
        // Stderr's handle as it was in `arm` and a buffer of ours with its
        // length; a closed handle fails the call.
        write_file()(
            ERR.load(Relaxed) as HANDLE,
            self.0.as_ptr(),
            self.1 as u32 + 1,
            &mut written,
            std::ptr::null_mut(),
        );
    }
}

/// Writes `address` as `<allocation base>+<offset>`.
fn place(line: &mut Line, address: usize) {
    let base = base_of(address);
    let _ = match base {
        0 => write!(line, "{address:#x}"),
        _ => write!(line, "{base:#x}+{:#x}", address - base),
    };
}

/// The dump on stderr, raw: nothing here allocates or takes a lock of ours.
fn raw(fault: &Fault, entries: &[Entry]) {
    let mut line = Line::new();
    let _ = write!(
        line,
        "MacBox: wait audit threads: {} threads at the access violation ({} {:#x}) of thread {:#x} at ",
        entries.len(),
        fault.access(),
        fault.address,
        fault.thread,
    );
    place(&mut line, fault.rip);
    line.send();
    for entry in entries {
        let mut line = Line::new();
        let _ = write!(line, "  thread {:#x}", entry.id);
        match entry.how {
            How::Unseen => {
                let _ = write!(line, " could not be stopped and read");
                line.send();
                continue;
            }
            How::Faulted => {
                let _ = write!(line, " (the fault)");
            }
            How::Stopped => {}
        }
        let _ = write!(line, " at ");
        place(&mut line, entry.rip);
        let _ = write!(line, ":");
        for (i, &caller) in entry.callers().iter().enumerate() {
            let _ = write!(line, "{}", if i == 0 { " " } else { " < " });
            place(&mut line, caller);
        }
        line.send();
    }
    let mut line = Line::new();
    let _ = write!(
        line,
        "MacBox: wait audit threads: end of the raw list; names follow in the log"
    );
    line.send();
}

/// The name a thread was given, if any.
fn name_of(id: u32) -> String {
    // SAFETY: a thread id; the handle is closed below.
    let thread = unsafe { OpenThread(THREAD_QUERY_LIMITED_INFORMATION, 0, id) };
    if thread.is_null() {
        return String::new();
    }
    let mut wide: *mut u16 = std::ptr::null_mut();
    // SAFETY: the handle just opened and an out pointer; the string the
    // call allocates is freed below.
    let name = unsafe {
        let name = if GetThreadDescription(thread, &mut wide) >= 0 && !wide.is_null() {
            let len = (0..).take_while(|&i| *wide.add(i) != 0).count();
            let name = String::from_utf16_lossy(std::slice::from_raw_parts(wide, len));
            LocalFree(wide.cast());
            name
        } else {
            String::new()
        };
        CloseHandle(thread);
        name
    };
    name
}

/// The dump through the log, with module and thread names.
fn named(fault: &Fault, entries: &[Entry]) {
    tracing::warn!(
        threads = entries.len(),
        thread = format_args!("{:#x}", fault.thread),
        at = %gdk_loader::locate(fault.rip),
        access = fault.access(),
        address = format_args!("{:#x}", fault.address),
        "wait audit threads: every thread at the access violation"
    );
    for entry in entries {
        let callers: Vec<String> = entry
            .callers()
            .iter()
            .map(|&a| gdk_loader::locate(a))
            .collect();
        tracing::info!(
            thread = format_args!("{:#x}", entry.id),
            name = %name_of(entry.id),
            at = %match entry.how {
                How::Unseen => "not stopped and read".into(),
                _ => gdk_loader::locate(entry.rip),
            },
            fault = entry.how == How::Faulted,
            callers = %callers.join(" < "),
            "wait audit threads: thread"
        );
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;

    use super::*;

    /// A thread asleep on an event is in the list, stopped and let go again,
    /// with where it waits and what called that; the thread that looks is
    /// not.
    #[test]
    fn a_parked_thread_is_listed_with_its_place_and_callers() {
        // SAFETY: an unnamed manual-reset event, unset; closed below.
        let event = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) } as usize;
        assert_ne!(event, 0);
        let (tell, told) = mpsc::channel();
        let parked = std::thread::spawn(move || {
            // SAFETY: no arguments; then a wait on the event above.
            unsafe {
                tell.send(GetCurrentThreadId()).unwrap();
                WaitForSingleObject(event as HANDLE, INFINITE)
            }
        });
        let id = told.recv().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(200));
        let mut entries = Vec::with_capacity(THREADS);
        collect(&Fault::default(), &mut entries);
        // SAFETY: no arguments.
        let me = unsafe { GetCurrentThreadId() };
        assert!(entries.iter().all(|e| e.id != me));
        let entry = entries
            .iter()
            .find(|e| e.id == id)
            .expect("the parked thread");
        assert_eq!(entry.how, How::Stopped);
        assert_ne!(entry.rip, 0);
        assert_ne!(base_of(entry.rip), 0, "it waits in mapped code");
        assert!(entry.count > 0, "what called its wait");
        // The raw and the named lists take what was collected as it is.
        ERR.store(std::io::stderr().as_raw_handle() as usize, Relaxed);
        raw(&Fault::default(), &entries);
        named(&Fault::default(), &entries);
        // Let go: it wakes and ends.
        // SAFETY: the event above.
        unsafe { SetEvent(event as HANDLE) };
        assert_eq!(parked.join().unwrap(), 0);
        // SAFETY: as above.
        unsafe { CloseHandle(event as HANDLE) };
    }

    /// Steps over the test's own write to address 0 (`c7 00 imm32`).
    unsafe extern "system" fn step_over(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes valid exception pointers.
        unsafe {
            let record = &*(*info).ExceptionRecord;
            let context = &mut *(*info).ContextRecord;
            let code = context.Rip as *const [u8; 2];
            if record.ExceptionCode == EXCEPTION_ACCESS_VIOLATION
                && record.ExceptionInformation[1] == 0
                && code.read_unaligned() == [0xc7, 0x00]
            {
                context.Rip += 6;
                return -1;
            }
        }
        0
    }

    fn write_to_null() {
        // SAFETY: faults; `step_over` continues after the instruction.
        unsafe { core::arch::asm!("mov dword ptr [rax], 0", in("rax") 0usize, options(nostack)) };
    }

    /// A write to the null page makes one dump and then reaches the next
    /// handler; a second one makes none.
    #[test]
    fn a_write_to_the_null_page_is_dumped_once_and_passed_on() {
        arm();
        // SAFETY: registers the handler above, after the one `arm` added.
        let handler = unsafe { AddVectoredExceptionHandler(0, Some(step_over)) };
        assert!(!handler.is_null());
        let before = dumps();
        write_to_null();
        assert_eq!(dumps(), before + 1);
        assert_eq!(SEEN.load(Relaxed), 3);
        assert!(!BUSY.load(Relaxed));
        write_to_null();
        assert_eq!(dumps(), before + 1);
        // SAFETY: the handler registered above.
        unsafe {
            windows_sys::Win32::System::Diagnostics::Debug::RemoveVectoredExceptionHandler(handler)
        };
    }
}
