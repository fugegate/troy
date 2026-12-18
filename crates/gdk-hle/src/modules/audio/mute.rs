//! `MACBOX_AUDIO_MUTE=1` (off by default): the title plays silently, for
//! test runs next to other audio.
//!
//! The output device stays (a title that finds no audio device may stop
//! with a fatal error). Muting the default audio session is not enough:
//! a title's streams may join another session. Instead every buffer any
//! stream of this process hands back is marked silent: the audio service's
//! render clients share one method table, whose `ReleaseBuffer` is wrapped
//! to add `AUDCLNT_BUFFERFLAGS_SILENT`, so the service writes silence in
//! place of what the title wrote, on whatever session or device. The
//! wrapper counts the buffers it silenced, and the log reports them, so a
//! run shows that the title's audio went through it.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use windows::Win32::Media::Audio::{
    AUDCLNT_BUFFERFLAGS_SILENT, AUDCLNT_SHAREMODE_SHARED, IAudioClient, IAudioRenderClient,
    IMMDeviceEnumerator, MMDeviceEnumerator, eConsole, eRender,
};
use windows::Win32::System::Com::{
    CLSCTX_ALL, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx, CoTaskMemFree,
};
use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
use windows::core::{HRESULT, Interface};

const NAME: &str = "MACBOX_AUDIO_MUTE";

/// `IAudioRenderClient::ReleaseBuffer`: after `IUnknown`'s three methods and
/// `GetBuffer`.
const RELEASE_BUFFER: usize = 4;

type ReleaseBuffer = unsafe extern "system" fn(*mut c_void, u32, u32) -> HRESULT;

/// The service's own `ReleaseBuffer` (0 until wrapped).
static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
/// Buffers silenced so far.
static SILENCED: AtomicU64 = AtomicU64::new(0);

/// Whether the switch is on: `1`, `true`, `yes` or `on`.
fn wanted(value: Option<&str>) -> bool {
    value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
}

/// The flags a wrapped `ReleaseBuffer` passes on: the title's, plus silent.
fn silenced(flags: u32) -> u32 {
    flags | AUDCLNT_BUFFERFLAGS_SILENT.0 as u32
}

/// Whether the `n`-th silenced buffer is logged: the first, then at each
/// power of ten.
fn reported(n: u64) -> bool {
    n == 1 || (n >= 10 && 10u64.pow(n.ilog10()) == n)
}

unsafe extern "system" fn release_buffer(this: *mut c_void, frames: u32, flags: u32) -> HRESULT {
    let n = SILENCED.fetch_add(1, Ordering::Relaxed) + 1;
    if reported(n) {
        tracing::info!(buffers = n, "audio: the title's sound is being silenced ({NAME})");
    }
    // SAFETY: ORIGINAL was set to the service's ReleaseBuffer before this
    // wrapper was put in the table, and has the same signature.
    let original: ReleaseBuffer = unsafe { std::mem::transmute(ORIGINAL.load(Ordering::Acquire)) };
    unsafe { original(this, frames, silenced(flags)) }
}

/// Silences the title when `MACBOX_AUDIO_MUTE` is on. Before the title
/// starts.
pub fn apply() {
    if !wanted(std::env::var(NAME).ok().as_deref()) {
        return;
    }
    match wrap() {
        Ok(()) => tracing::info!("audio: every buffer the title plays is made silent ({NAME})"),
        Err(e) => tracing::warn!(error = %e, "audio: could not silence the title ({NAME}); it plays with sound"),
    }
}

fn wrap() -> windows::core::Result<()> {
    // SAFETY: COM calls with interfaces COM returned. The method table is
    // the service's static table for every render client; its entry is
    // replaced once, under write access, with a wrapper of the same
    // signature that calls the original.
    unsafe {
        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
        let devices: IMMDeviceEnumerator = CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)?;
        let device = devices.GetDefaultAudioEndpoint(eRender, eConsole)?;
        let client: IAudioClient = device.Activate(CLSCTX_ALL, None)?;
        let format = client.GetMixFormat()?;
        let started = client.Initialize(AUDCLNT_SHAREMODE_SHARED, 0, 1_000_000, 0, format, None);
        CoTaskMemFree(Some(format as *const c_void));
        started?;
        let render: IAudioRenderClient = client.GetService()?;
        let table = *(render.as_raw() as *const *mut usize);
        let slot = table.add(RELEASE_BUFFER);
        if *slot == release_buffer as *const () as usize {
            return Ok(());
        }
        let mut old = 0;
        if VirtualProtect(slot as *const c_void, size_of::<usize>(), PAGE_READWRITE, &mut old) == 0 {
            return Err(windows::core::Error::from_thread());
        }
        ORIGINAL.store(*slot, Ordering::Release);
        *slot = release_buffer as *const () as usize;
        let mut ignored = 0;
        let _ = VirtualProtect(slot as *const c_void, size_of::<usize>(), old, &mut ignored);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{reported, silenced, wanted};

    #[test]
    fn the_switch_takes_the_usual_spellings_and_is_off_otherwise() {
        for on in ["1", "true", "YES", " on "] {
            assert!(wanted(Some(on)), "{on}");
        }
        for off in [None, Some(""), Some("0"), Some("no"), Some("muted")] {
            assert!(!wanted(off), "{off:?}");
        }
    }

    #[test]
    fn a_wrapped_release_keeps_the_titles_flags_and_adds_silent() {
        assert_eq!(silenced(0), 2);
        assert_eq!(silenced(2), 2);
        assert_eq!(silenced(1), 3);
    }

    #[test]
    fn the_count_is_logged_at_the_first_buffer_and_each_power_of_ten() {
        let logged: Vec<u64> = (1..=100_000).filter(|&n| reported(n)).collect();
        assert_eq!(logged, [1, 10, 100, 1000, 10_000, 100_000]);
    }
}
