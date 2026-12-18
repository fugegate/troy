//! Diagnostics: the title's memory-size queries that otherwise bind to the
//! host, passed through unchanged and logged (the first call, then at most
//! once a minute), so a run shows whether the title asks and what it is told.

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
use windows_sys::core::BOOL;

use crate::HleModule;

/// Whether to log now: the first call, then at most once a minute.
fn due(last: &Mutex<Option<Instant>>) -> bool {
    let mut last = last.lock().unwrap_or_else(|e| e.into_inner());
    if last.is_some_and(|t| t.elapsed().as_secs() < 60) {
        return false;
    }
    *last = Some(Instant::now());
    true
}

extern "system" fn global_memory_status_ex(out: *mut MEMORYSTATUSEX) -> BOOL {
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    // SAFETY: the title's own argument, passed on as given.
    let ok = unsafe { GlobalMemoryStatusEx(out) };
    let calls = CALLS.fetch_add(1, Ordering::Relaxed) + 1;
    if due(&LAST) {
        // SAFETY: filled by the call when it succeeded; null is not read.
        match (ok != 0).then(|| unsafe { out.as_ref() }).flatten() {
            Some(m) => tracing::info!(
                calls,
                load = m.dwMemoryLoad,
                total_phys_mb = m.ullTotalPhys >> 20,
                avail_phys_mb = m.ullAvailPhys >> 20,
                total_page_mb = m.ullTotalPageFile >> 20,
                avail_page_mb = m.ullAvailPageFile >> 20,
                "GlobalMemoryStatusEx (host answer, passed through)"
            ),
            None => tracing::info!(calls, ok, "GlobalMemoryStatusEx failed"),
        }
    }
    ok
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "memory queries",
        dlls: &["kernel32.dll", "kernelbase.dll", "api-ms-win-core-sysinfo-*"],
        exports: vec![crate::HleExport {
            name: "GlobalMemoryStatusEx",
            address: global_memory_status_ex as *const () as usize,
        }],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn passes_the_host_answer_through() {
        let mut m = MEMORYSTATUSEX { dwLength: size_of::<MEMORYSTATUSEX>() as u32, ..unsafe { std::mem::zeroed() } };
        assert_ne!(global_memory_status_ex(&mut m), 0);
        assert!(m.ullTotalPhys > 0 && m.ullAvailPhys <= m.ullTotalPhys);
    }
}
