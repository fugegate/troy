//! macOS port: mouse look (`MACBOX_MOUSE_LOOK=1`, off by default). A child
//! of `gameinput`, so that file keeps its upstream shape.
//!
//! The title reads no mouse (it never asks GameInput for one), so the mouse
//! drives the keyboard's stand-in pad: its motion is the right stick, the
//! left button the right trigger and the right button the left trigger.
//! Uncaptured, the mouse does nothing to the title. With mouse look on the
//! title sees one pad (`MACBOX_ONE_PAD`, gameinput_mac.rs), so a host pad
//! left switched on no longer takes the mouse away.
//!
//! Capture. With the Metal bridge (`MACBOX_MOUSE_NATIVE`, on unless `0`) the
//! cursor is held natively by AppKit (`mac_input` in
//! tools/macos/metal-bridge.sh): hidden, tied off from the mouse at the
//! centre of the game window, so it can never leave it, and the motion read
//! from macOS's own events. It is held whenever the game window has the
//! focus (`MACBOX_MOUSE_AUTO_CAPTURE`, on unless `0`; `0`: a click in the
//! window takes it); F10 lets it go or takes it again, a click in the window
//! takes it again, leaving the app (Cmd-Tab) lets it go and coming back takes
//! it again. Without the bridge (or `MACBOX_MOUSE_NATIVE=0`) the Win32 path
//! does it: Raw Input and a 1x1 ClipCursor, taken by a click (or, with auto
//! capture, when the window gets the focus).
//!
//! Camera. Motion becomes a stick speed. The default `direct` filter
//! (`MACBOX_MOUSE_FILTER`) averages the motion over a short window
//! (`MACBOX_MOUSE_SMOOTH`, ms: 16 for a mouse, 24 for a trackpad) and has no
//! other lag or hold: the stick follows the hand within a frame and is back
//! at centre one window after it stops. `smooth` is the earlier filter (20 ms
//! smoothing, 40 ms hold). Either is pushed radially past the title's dead
//! zone of about 0.24 so a slow sweep still turns the camera.
//! `MACBOX_MOUSE_SENS=<0.05..10>` scales it (1: about 800 points a second
//! for a full stick); `MACBOX_MOUSE_ACCEL=<0..4>` adds speed-dependent gain
//! (per 1000 points a second); `MACBOX_MOUSE_CURVE=<0.25..4>` undoes a
//! title's response curve (2: the square root of the deflection is sent, for
//! a title that squares the stick); `MACBOX_MOUSE_INVERT_Y=1` inverts
//! vertical look.
//!
//! Trackpad. `MACBOX_MOUSE_PROFILE=auto|mouse|trackpad` (auto by default:
//! the trackpad profile when no external mouse is connected, as the bridge
//! sees it). The trackpad profile uses `MACBOX_TRACKPAD_SENS` (default 1.6),
//! `MACBOX_TRACKPAD_ACCEL` (default 0.5) and a 24 ms window, since a finger
//! has little travel and a trackpad reports a little less often; explicit
//! `MACBOX_MOUSE_SENS` / `MACBOX_MOUSE_ACCEL` win in either profile. A click
//! (or a tap, with tap to click) is the right trigger, a two-finger click
//! the left trigger.
//!
//! `MACBOX_SCROLL_LOOK` (with mouse look; on unless `0`): while the mouse is
//! captured, two-finger scrolling on a trackpad (or a Magic Mouse surface)
//! turns the camera too, in the direction the fingers move: a trackpad
//! player looks around without holding a click. A point of finger travel
//! counts as a point of pointer motion times the value (`1` by default, `-1`
//! the other way, up to 10 either way). The inertia macOS adds after the
//! fingers lift is ignored (`MACBOX_SCROLL_MOMENTUM=1` keeps it). With the
//! bridge the direction is the fingers' whatever the natural scrolling
//! setting; on the Win32 path Wine's wheel deltas follow that setting.
//!
//! `MACBOX_GAME_FEEL=0` turns every new behaviour of this file off at once
//! (Win32 capture by a click, the `smooth` filter, the mouse profile), as
//! it does the one-pad default, the window title and the full screen.
//!
//! Ported from larp (gamingwithhomie/larp,
//! crates/larp-hle/src/modules/gameinput/mouse.rs, GPL-3.0-or-later; the
//! stick curve is Darner's, tyr0nsur/Darner): the Raw Input capture and the
//! motion filter, without its bindings, wheel or direct camera hook.

use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use super::PadState;

/// Mouse buttons held while captured.
const LEFT_BUTTON: u32 = 1;
const RIGHT_BUTTON: u32 = 2;

/// Below the title's right-stick dead zone; a moving mouse starts past it.
const DEAD_ZONE_FLOOR: f32 = 0.24;
/// The `smooth` filter: smoothing of the speed (s), and how long after the
/// last motion the stick goes back to centre (s).
const SMOOTHING: f32 = 0.020;
const STILL: f32 = 0.040;
/// Stick per point a second at sensitivity 1 (800 a second: full).
const SCALE: f32 = 0.00125;

/// Win32 path: Raw Input motion and buttons, and whether it holds the mouse.
static RAW_DX: AtomicI32 = AtomicI32::new(0);
static RAW_DY: AtomicI32 = AtomicI32::new(0);
static BUTTONS: AtomicU32 = AtomicU32::new(0);
static CAPTURED: AtomicBool = AtomicBool::new(false);
/// The bridge answers: the Win32 path stands aside.
#[cfg(windows)]
static NATIVE: AtomicBool = AtomicBool::new(false);
/// The stand-in window the Win32 path captured for (to let it go).
#[cfg(windows)]
static WINDOW: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[derive(Clone, Copy, Debug, PartialEq)]
enum Profile {
    Auto,
    Mouse,
    Trackpad,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum FilterKind {
    Direct,
    Smooth,
}

/// The switch and its settings, read once.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Settings {
    profile: Profile,
    filter: FilterKind,
    /// Explicit `MACBOX_MOUSE_SENS` / `MACBOX_MOUSE_ACCEL` / `MACBOX_MOUSE_SMOOTH`.
    sensitivity: Option<f32>,
    accel: Option<f32>,
    smooth_ms: Option<f32>,
    trackpad_sensitivity: f32,
    trackpad_accel: f32,
    curve: f32,
    invert_y: bool,
    native: bool,
    auto_capture: bool,
    momentum: bool,
}

/// What the filter uses for the pointer in hand.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Tuning {
    sensitivity: f32,
    accel: f32,
    window: f32,
    curve: f32,
    invert_y: bool,
    filter: FilterKind,
}

impl Settings {
    fn tuning(&self, trackpad: bool) -> Tuning {
        let trackpad = match self.profile {
            Profile::Auto => trackpad,
            Profile::Mouse => false,
            Profile::Trackpad => true,
        };
        let (sens, accel, window) = if trackpad {
            (self.trackpad_sensitivity, self.trackpad_accel, 24.0)
        } else {
            (1.0, 0.0, 16.0)
        };
        Tuning {
            sensitivity: self.sensitivity.unwrap_or(sens),
            accel: self.accel.unwrap_or(accel),
            window: self.smooth_ms.unwrap_or(window) / 1000.0,
            curve: self.curve,
            invert_y: self.invert_y,
            filter: self.filter,
        }
    }
}

fn parse_on(value: Option<&str>) -> bool {
    value.is_some_and(|v| !matches!(v.trim(), "" | "0" | "off"))
}

/// On unless `0` / `off` / `false`.
fn parse_default_on(value: Option<&str>) -> bool {
    !value.is_some_and(|v| matches!(v.trim(), "0" | "off" | "false"))
}

fn parse_range(value: Option<&str>, range: std::ops::RangeInclusive<f32>) -> Option<f32> {
    value
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && range.contains(v))
}

fn parse_sensitivity(value: Option<&str>) -> f32 {
    parse_range(value, 0.05..=10.0).unwrap_or(1.0)
}

fn parse_profile(value: Option<&str>) -> Profile {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("mouse") => Profile::Mouse,
        Some("trackpad") => Profile::Trackpad,
        _ => Profile::Auto,
    }
}

fn parse_filter(value: Option<&str>) -> FilterKind {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("smooth") => FilterKind::Smooth,
        _ => FilterKind::Direct,
    }
}

fn settings_from(var: impl Fn(&str) -> Option<String>) -> Option<Settings> {
    if !parse_on(var("MACBOX_MOUSE_LOOK").as_deref()) {
        return None;
    }
    // `MACBOX_GAME_FEEL=0`: every new behaviour off (the Win32 path, a click
    // to capture, the old filter), whatever the switches below say.
    let feel = parse_default_on(var("MACBOX_GAME_FEEL").as_deref());
    let sensitivity = var("MACBOX_MOUSE_SENS")
        .is_some()
        .then(|| parse_sensitivity(var("MACBOX_MOUSE_SENS").as_deref()));
    Some(Settings {
        profile: if feel {
            parse_profile(var("MACBOX_MOUSE_PROFILE").as_deref())
        } else {
            Profile::Mouse
        },
        filter: if feel {
            parse_filter(var("MACBOX_MOUSE_FILTER").as_deref())
        } else {
            FilterKind::Smooth
        },
        sensitivity,
        accel: parse_range(var("MACBOX_MOUSE_ACCEL").as_deref(), 0.0..=4.0),
        smooth_ms: parse_range(var("MACBOX_MOUSE_SMOOTH").as_deref(), 1.0..=100.0),
        trackpad_sensitivity: parse_range(var("MACBOX_TRACKPAD_SENS").as_deref(), 0.05..=10.0)
            .unwrap_or(1.6),
        trackpad_accel: parse_range(var("MACBOX_TRACKPAD_ACCEL").as_deref(), 0.0..=4.0)
            .unwrap_or(0.5),
        curve: parse_range(var("MACBOX_MOUSE_CURVE").as_deref(), 0.25..=4.0).unwrap_or(1.0),
        invert_y: parse_on(var("MACBOX_MOUSE_INVERT_Y").as_deref()),
        native: feel && parse_default_on(var("MACBOX_MOUSE_NATIVE").as_deref()),
        auto_capture: feel && parse_default_on(var("MACBOX_MOUSE_AUTO_CAPTURE").as_deref()),
        momentum: parse_on(var("MACBOX_SCROLL_MOMENTUM").as_deref()),
    })
}

fn settings() -> Option<Settings> {
    static SETTINGS: OnceLock<Option<Settings>> = OnceLock::new();
    *SETTINGS.get_or_init(|| {
        let settings = settings_from(|name| std::env::var(name).ok())?;
        tracing::info!(
            profile = ?settings.profile,
            filter = ?settings.filter,
            sensitivity = ?settings.sensitivity,
            trackpad_sensitivity = settings.trackpad_sensitivity,
            curve = settings.curve,
            invert_y = settings.invert_y,
            native = settings.native,
            auto_capture = settings.auto_capture,
            "mouse look: {} F10 lets it go or takes it again, Cmd-Tab lets it go (MACBOX_MOUSE_LOOK)",
            if settings.auto_capture {
                "the mouse is held while the game window has the focus;"
            } else {
                "click in the window to capture the mouse;"
            }
        );
        Some(settings)
    })
}

/// The speed filter's state.
#[derive(Debug, Default)]
struct Filter {
    vx: f32,
    vy: f32,
    /// Seconds since the last motion (`smooth`).
    still: f32,
    /// `direct`: recent motion, (age s, dx, dy), newest last.
    recent: Vec<(f32, f32, f32)>,
}

impl Filter {
    /// The right stick for `(dx, dy)` points over the last `dt` seconds.
    fn stick(&mut self, (dx, dy): (f32, f32), dt: f32, tuning: Tuning) -> (f32, f32) {
        let dt = dt.clamp(0.001, 0.05);
        let (vx, vy) = match tuning.filter {
            FilterKind::Direct => {
                // Average speed over the window (or the last poll, if longer).
                for sample in &mut self.recent {
                    sample.0 += dt;
                }
                self.recent.push((0.0, dx, dy));
                let window = tuning.window.max(dt);
                self.recent.retain(|&(age, ..)| age < window);
                let (sx, sy) = self
                    .recent
                    .iter()
                    .fold((0.0, 0.0), |(x, y), &(_, dx, dy)| (x + dx, y + dy));
                (sx / window, sy / window)
            }
            FilterKind::Smooth => {
                if dx != 0.0 || dy != 0.0 {
                    self.still = 0.0;
                } else {
                    self.still += dt;
                }
                if self.still >= STILL {
                    self.vx = 0.0;
                    self.vy = 0.0;
                    return (0.0, 0.0);
                }
                let weight = 1.0 - (-dt / SMOOTHING).exp();
                self.vx += weight * (dx / dt - self.vx);
                self.vy += weight * (dy / dt - self.vy);
                (self.vx, self.vy)
            }
        };
        // Motion counts down as positive; the stick reads up as positive.
        let y_sign = if tuning.invert_y { 1.0 } else { -1.0 };
        let speed = vx.hypot(vy);
        let gain = tuning.sensitivity * SCALE * (1.0 + tuning.accel * speed / 1000.0);
        let (x, y) = (vx * gain, vy * y_sign * gain);
        let length = x.hypot(y);
        if length <= 0.001 {
            return (0.0, 0.0);
        }
        let shaped = length.min(1.0).powf(1.0 / tuning.curve);
        let out = (DEAD_ZONE_FLOOR + (1.0 - DEAD_ZONE_FLOOR) * shaped) / length;
        ((x * out).clamp(-1.0, 1.0), (y * out).clamp(-1.0, 1.0))
    }
}

/// What one poll of the pointer gave.
#[derive(Debug, Default, PartialEq)]
struct Reading {
    captured: bool,
    motion: (f32, f32),
    buttons: u32,
    trackpad: bool,
}

/// The bridge's reading, or `None` (Win32 path).
#[cfg(windows)]
fn native_reading(settings: Settings) -> Option<Reading> {
    if !settings.native {
        return None;
    }
    let m = gdk_gpu::mac_mouse_poll(true, settings.auto_capture)?;
    if !NATIVE.swap(true, Ordering::Relaxed) {
        tracing::info!("mouse look: the cursor is held natively by the Metal bridge (MACBOX_MOUSE_NATIVE)");
        // Our own capture, if any, gives way (on its window's thread).
        let window = WINDOW.load(Ordering::Relaxed);
        if CAPTURED.load(Ordering::Relaxed) && window != 0 {
            // SAFETY: posting to a window of ours; a stale handle fails.
            unsafe {
                windows_sys::Win32::UI::WindowsAndMessaging::PostMessageW(
                    window as _,
                    windows_sys::Win32::UI::WindowsAndMessaging::WM_NULL,
                    0,
                    0,
                )
            };
        }
    }
    let scroll = scroll_factor();
    let mut sx = m.scroll_x;
    let mut sy = m.scroll_y;
    if settings.momentum {
        sx += m.momentum_x;
        sy += m.momentum_y;
    }
    Some(Reading {
        captured: m.captured,
        motion: (
            (m.dx + sx * f64::from(scroll)) as f32,
            (m.dy + sy * f64::from(scroll)) as f32,
        ),
        buttons: m.buttons,
        trackpad: m.trackpad,
    })
}

#[cfg(not(windows))]
fn native_reading(_: Settings) -> Option<Reading> {
    None
}

/// What the mouse gives the stand-in pad now (at rest when the switch is
/// off or the mouse is not captured); takes the motion since the last call.
/// Called once a poll.
pub(super) fn take(dt: f32) -> PadState {
    static FILTER: Mutex<Filter> = Mutex::new(Filter {
        vx: 0.0,
        vy: 0.0,
        still: 1.0,
        recent: Vec::new(),
    });
    static TRACKPAD: AtomicU32 = AtomicU32::new(u32::MAX);
    let Some(settings) = settings() else {
        return PadState::default();
    };
    let reading = native_reading(settings).unwrap_or_else(|| {
        let motion = (
            RAW_DX.swap(0, Ordering::Relaxed) as f32,
            RAW_DY.swap(0, Ordering::Relaxed) as f32,
        );
        Reading {
            captured: CAPTURED.load(Ordering::Relaxed),
            motion,
            buttons: BUTTONS.load(Ordering::Relaxed),
            trackpad: false,
        }
    });
    let (motion, buttons) = if reading.captured {
        (reading.motion, reading.buttons)
    } else {
        ((0.0, 0.0), 0)
    };
    let tuning = settings.tuning(reading.trackpad);
    if TRACKPAD.swap(u32::from(reading.trackpad), Ordering::Relaxed) != u32::from(reading.trackpad)
        && reading.captured
    {
        tracing::info!(
            ?tuning,
            "mouse look: {} profile (MACBOX_MOUSE_PROFILE)",
            if tuning.window > 0.02 { "trackpad" } else { "mouse" }
        );
    }
    let mut filter = FILTER
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (right_x, right_y) = filter.stick(motion, dt, tuning);
    PadState {
        right_x,
        right_y,
        left_trigger: if buttons & RIGHT_BUTTON != 0 {
            1.0
        } else {
            0.0
        },
        right_trigger: if buttons & LEFT_BUTTON != 0 { 1.0 } else { 0.0 },
        ..PadState::default()
    }
}

/// A message of the window the player sees (`lifecycle`'s stand-in), on its
/// own thread: `Some(result)` when it is the mouse's and handled here.
#[cfg(windows)]
pub(crate) fn message(
    hwnd: windows_sys::Win32::Foundation::HWND,
    message: u32,
    wparam: usize,
    lparam: isize,
) -> Option<isize> {
    use windows_sys::Win32::UI::WindowsAndMessaging as wm;
    let settings = settings()?;
    let captured = CAPTURED.load(Ordering::Relaxed);
    if NATIVE.load(Ordering::Relaxed) {
        // The bridge holds the mouse; ours, if any, gives way.
        if captured {
            capture(hwnd, false);
        }
        return None;
    }
    let button = |bit: u32, down: bool| {
        if down {
            BUTTONS.fetch_or(bit, Ordering::Relaxed);
        } else {
            BUTTONS.fetch_and(!bit, Ordering::Relaxed);
        }
    };
    match message {
        wm::WM_SETFOCUS if !captured && settings.auto_capture => {
            capture(hwnd, true);
            None
        }
        wm::WM_LBUTTONDOWN if !captured => {
            capture(hwnd, true);
            Some(0)
        }
        wm::WM_LBUTTONDOWN | wm::WM_LBUTTONUP if captured => {
            button(LEFT_BUTTON, message == wm::WM_LBUTTONDOWN);
            Some(0)
        }
        wm::WM_RBUTTONDOWN | wm::WM_RBUTTONUP if captured => {
            button(RIGHT_BUTTON, message == wm::WM_RBUTTONDOWN);
            Some(0)
        }
        wm::WM_KEYDOWN | wm::WM_SYSKEYDOWN if captured && wparam == 0x79 => {
            // F10.
            capture(hwnd, false);
            Some(0)
        }
        wm::WM_KILLFOCUS | wm::WM_CANCELMODE if captured => {
            capture(hwnd, false);
            None
        }
        wm::WM_ACTIVATE if captured && wparam & 0xFFFF == 0 => {
            capture(hwnd, false);
            None
        }
        wm::WM_MOUSEWHEEL | wm::WM_MOUSEHWHEEL if captured => {
            scroll_look(message == wm::WM_MOUSEHWHEEL, (wparam >> 16) as u16 as i16);
            Some(0)
        }
        wm::WM_INPUT => {
            if captured {
                read_raw(lparam);
            }
            // Raw Input wants the default handling too.
            None
        }
        _ => None,
    }
}

/// `MACBOX_SCROLL_LOOK`'s factor: 1 unset, 0 off, else -10..10.
#[cfg(any(windows, test))]
fn parse_scroll(value: Option<&str>) -> f32 {
    match value.map(str::trim) {
        None | Some("") => 1.0,
        Some("off") => 0.0,
        Some(v) => v
            .parse::<f32>()
            .ok()
            .filter(|v| v.is_finite() && (-10.0..=10.0).contains(v))
            .unwrap_or(1.0),
    }
}

/// `MACBOX_SCROLL_LOOK`, read once.
#[cfg(windows)]
fn scroll_factor() -> f32 {
    static SCALE: OnceLock<f32> = OnceLock::new();
    *SCALE.get_or_init(|| {
        let scale = parse_scroll(std::env::var("MACBOX_SCROLL_LOOK").ok().as_deref());
        tracing::info!(scale, "mouse look: two-finger scrolling turns the camera (MACBOX_SCROLL_LOOK)");
        scale
    })
}

/// Motion counts for a wheel delta (`horizontal`: WM_MOUSEHWHEEL) at
/// factor `scale`, with the fraction carried in `rest` (wheel units).
#[cfg(any(windows, test))]
fn scroll_counts(horizontal: bool, delta: i16, scale: f32, rest: &mut f32) -> i32 {
    // Natural scrolling: fingers down give a positive vertical delta (motion
    // down, as Raw Input counts it); fingers right a negative horizontal one.
    let sign = if horizontal { -1.0 } else { 1.0 };
    *rest += sign * f32::from(delta) * scale;
    let whole = (*rest / 6.0).trunc();
    *rest -= whole * 6.0;
    whole as i32
}

/// A wheel message while captured (Win32 path): motion for the right stick.
#[cfg(windows)]
fn scroll_look(horizontal: bool, delta: i16) {
    static REST: Mutex<(f32, f32)> = Mutex::new((0.0, 0.0));
    let scale = scroll_factor();
    if scale == 0.0 {
        return;
    }
    let mut rest = REST.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if horizontal {
        RAW_DX.fetch_add(scroll_counts(true, delta, scale, &mut rest.0), Ordering::Relaxed);
    } else {
        RAW_DY.fetch_add(scroll_counts(false, delta, scale, &mut rest.1), Ordering::Relaxed);
    }
}

/// Adds a Raw Input packet's relative motion.
#[cfg(windows)]
fn read_raw(lparam: isize) {
    use windows_sys::Win32::UI::Input::{
        GetRawInputData, HRAWINPUT, RAWINPUT, RAWINPUTHEADER, RID_INPUT, RIM_TYPEMOUSE,
    };
    let mut raw = std::mem::MaybeUninit::<RAWINPUT>::zeroed();
    let mut size = size_of::<RAWINPUT>() as u32;
    // SAFETY: the packet the message names, into a buffer of the size given.
    let got = unsafe {
        GetRawInputData(
            lparam as HRAWINPUT,
            RID_INPUT,
            raw.as_mut_ptr().cast(),
            &mut size,
            size_of::<RAWINPUTHEADER>() as u32,
        )
    };
    if got == u32::MAX {
        return;
    }
    // SAFETY: zeroed, then filled by the call.
    let raw = unsafe { raw.assume_init() };
    if raw.header.dwType == RIM_TYPEMOUSE {
        // SAFETY: a mouse packet, by its header.
        let mouse = unsafe { raw.data.mouse };
        // Relative motion only (bit 0 clear).
        if mouse.usFlags & 1 == 0 {
            RAW_DX.fetch_add(mouse.lLastX, Ordering::Relaxed);
            RAW_DY.fetch_add(mouse.lLastY, Ordering::Relaxed);
        }
    }
}

/// Captures the mouse for `hwnd` (Raw Input on, cursor hidden and held at
/// the centre of its client area) or lets it go. On the window's thread:
/// the cursor's show count is the thread's.
#[cfg(windows)]
fn capture(hwnd: windows_sys::Win32::Foundation::HWND, on: bool) {
    use windows_sys::Win32::Foundation::{POINT, RECT};
    use windows_sys::Win32::Graphics::Gdi::ClientToScreen;
    use windows_sys::Win32::UI::Input::{RAWINPUTDEVICE, RegisterRawInputDevices};
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        ClipCursor, GetClientRect, SetCursorPos, ShowCursor,
    };
    static REGISTERED: AtomicBool = AtomicBool::new(false);
    if CAPTURED.swap(on, Ordering::Relaxed) == on {
        return;
    }
    WINDOW.store(hwnd as usize, Ordering::Relaxed);
    BUTTONS.store(0, Ordering::Relaxed);
    RAW_DX.store(0, Ordering::Relaxed);
    RAW_DY.store(0, Ordering::Relaxed);
    // SAFETY: plain calls on our own window, from its thread.
    unsafe {
        if on {
            if !REGISTERED.swap(true, Ordering::Relaxed) {
                let device = RAWINPUTDEVICE {
                    usUsagePage: 0x01, // generic desktop
                    usUsage: 0x02,     // mouse
                    dwFlags: 0,
                    hwndTarget: hwnd,
                };
                if RegisterRawInputDevices(&device, 1, size_of::<RAWINPUTDEVICE>() as u32) == 0 {
                    tracing::warn!(error = %std::io::Error::last_os_error(), "mouse look: no Raw Input");
                }
            }
            // A 1x1 clip at the centre: a clip of the whole window lets the
            // cursor stop at its edges, and the motion with it.
            let mut rect = RECT::default();
            if GetClientRect(hwnd, &mut rect) != 0 {
                let mut centre = POINT {
                    x: (rect.left + rect.right) / 2,
                    y: (rect.top + rect.bottom) / 2,
                };
                ClientToScreen(hwnd, &mut centre);
                SetCursorPos(centre.x, centre.y);
                let clip = RECT {
                    left: centre.x,
                    top: centre.y,
                    right: centre.x + 1,
                    bottom: centre.y + 1,
                };
                ClipCursor(&clip);
            }
            while ShowCursor(0) >= 0 {}
            tracing::info!("mouse look: mouse captured");
        } else {
            ClipCursor(std::ptr::null());
            while ShowCursor(1) < 0 {}
            tracing::info!("mouse look: mouse let go");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tuning(filter: FilterKind) -> Tuning {
        Tuning {
            sensitivity: 1.0,
            accel: 0.0,
            window: 0.016,
            curve: 1.0,
            invert_y: false,
            filter,
        }
    }

    fn env<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |name| pairs.iter().find(|(n, _)| *n == name).map(|(_, v)| v.to_string())
    }

    #[test]
    fn the_switch_and_its_settings_parse() {
        assert!(!parse_on(None) && !parse_on(Some("0")) && !parse_on(Some(" off ")));
        assert!(parse_on(Some("1")) && parse_on(Some("yes")));
        assert!(parse_default_on(None) && !parse_default_on(Some("0")));
        assert_eq!(parse_sensitivity(None), 1.0);
        assert_eq!(parse_sensitivity(Some("2.5")), 2.5);
        assert_eq!(parse_sensitivity(Some("0")), 1.0);
        assert_eq!(parse_sensitivity(Some("nan")), 1.0);
        assert_eq!(settings_from(env(&[])), None);
        let s = settings_from(env(&[("MACBOX_MOUSE_LOOK", "1")])).unwrap();
        assert!(s.native && s.auto_capture && !s.momentum);
        assert_eq!((s.profile, s.filter), (Profile::Auto, FilterKind::Direct));
        let s = settings_from(env(&[
            ("MACBOX_MOUSE_LOOK", "1"),
            ("MACBOX_MOUSE_AUTO_CAPTURE", "0"),
            ("MACBOX_MOUSE_NATIVE", "0"),
            ("MACBOX_MOUSE_PROFILE", "Trackpad"),
            ("MACBOX_MOUSE_FILTER", "smooth"),
        ]))
        .unwrap();
        assert!(!s.native && !s.auto_capture);
        assert_eq!((s.profile, s.filter), (Profile::Trackpad, FilterKind::Smooth));
        let s = settings_from(env(&[("MACBOX_MOUSE_LOOK", "1"), ("MACBOX_GAME_FEEL", "0")])).unwrap();
        assert!(!s.native && !s.auto_capture);
        assert_eq!((s.profile, s.filter), (Profile::Mouse, FilterKind::Smooth));
    }

    #[test]
    fn the_profile_picks_the_tuning_and_explicit_values_win() {
        let s = settings_from(env(&[("MACBOX_MOUSE_LOOK", "1")])).unwrap();
        assert_eq!(s.tuning(false).sensitivity, 1.0);
        assert_eq!(s.tuning(true).sensitivity, 1.6);
        assert!(s.tuning(true).window > s.tuning(false).window);
        let s = settings_from(env(&[
            ("MACBOX_MOUSE_LOOK", "1"),
            ("MACBOX_MOUSE_SENS", "2"),
            ("MACBOX_MOUSE_PROFILE", "mouse"),
        ]))
        .unwrap();
        assert_eq!(s.tuning(true).sensitivity, 2.0);
        assert_eq!(s.tuning(true).accel, 0.0);
    }

    #[test]
    fn motion_turns_the_stick_past_the_dead_zone_and_back_to_centre() {
        for kind in [FilterKind::Direct, FilterKind::Smooth] {
            let t = tuning(kind);
            let mut filter = Filter::default();
            let dt = 0.008;
            // A slow sweep right: past the dead zone floor, never full.
            let mut x = 0.0;
            for _ in 0..10 {
                (x, _) = filter.stick((1.0, 0.0), dt, t);
            }
            assert!(x > DEAD_ZONE_FLOOR && x < 0.5, "{kind:?} {x}");
            // A fast one: full.
            for _ in 0..10 {
                (x, _) = filter.stick((40.0, 0.0), dt, t);
            }
            assert_eq!(x, 1.0, "{kind:?}");
            // Mouse down is stick down, unless inverted.
            let (_, y) = Filter::default().stick((0.0, 40.0), dt, t);
            assert!(y < 0.0);
            let inverted = Tuning {
                invert_y: true,
                ..t
            };
            let (_, y) = Filter::default().stick((0.0, 40.0), dt, inverted);
            assert!(y > 0.0);
            // Still for 40 ms: centred.
            let mut last = (1.0, 1.0);
            for _ in 0..6 {
                last = filter.stick((0.0, 0.0), dt, t);
            }
            assert_eq!(last, (0.0, 0.0), "{kind:?}");
        }
    }

    #[test]
    fn the_direct_filter_follows_at_once_and_holds_between_events() {
        let t = tuning(FilterKind::Direct);
        let mut filter = Filter::default();
        // Polls at 4 ms, events every 8 ms: the stick does not flicker.
        let a = filter.stick((8.0, 0.0), 0.004, t).0;
        let b = filter.stick((0.0, 0.0), 0.004, t).0;
        let c = filter.stick((8.0, 0.0), 0.004, t).0;
        let d = filter.stick((0.0, 0.0), 0.004, t).0;
        assert!(a > DEAD_ZONE_FLOOR && b > DEAD_ZONE_FLOOR);
        assert!((c - d).abs() < 0.2, "{c} {d}");
        // Gone 16 ms after the motion stops.
        for _ in 0..4 {
            filter.stick((0.0, 0.0), 0.004, t);
        }
        assert_eq!(filter.stick((0.0, 0.0), 0.004, t), (0.0, 0.0));
    }

    #[test]
    fn the_curve_and_acceleration_raise_slow_and_fast_motion() {
        let plain = tuning(FilterKind::Direct);
        let curved = Tuning { curve: 2.0, ..plain };
        let accel = Tuning { accel: 1.0, ..plain };
        let x = |t| Filter::default().stick((2.0, 0.0), 0.008, t).0;
        assert!(x(curved) > x(plain));
        assert!(x(accel) > x(plain));
    }

    #[test]
    fn the_direction_survives_the_curve() {
        let (x, y) = Filter::default().stick((3.0, -3.0), 0.008, tuning(FilterKind::Direct));
        assert!((x - y).abs() < 1e-6 && x > 0.0, "{x} {y}");
    }

    #[test]
    fn two_finger_scrolls_become_motion_in_the_fingers_direction() {
        assert_eq!(parse_scroll(None), 1.0);
        assert_eq!(parse_scroll(Some("0")), 0.0);
        assert_eq!(parse_scroll(Some("off")), 0.0);
        assert_eq!(parse_scroll(Some("-1")), -1.0);
        assert_eq!(parse_scroll(Some("50")), 1.0);
        let mut rest = 0.0;
        // Fingers down 10 points: 10 counts down.
        assert_eq!(scroll_counts(false, 60, 1.0, &mut rest), 10);
        // Fingers right 5 points (Wine: negative horizontal): 5 counts right.
        assert_eq!(scroll_counts(true, -30, 1.0, &mut rest), 5);
        // Fractions carry over.
        let mut rest = 0.0;
        let total: i32 = (0..6).map(|_| scroll_counts(false, 1, 1.0, &mut rest)).sum();
        assert_eq!(total, 1);
    }

    #[test]
    fn off_the_mouse_gives_nothing() {
        // The switch is not set in tests.
        RAW_DX.store(500, Ordering::Relaxed);
        assert_eq!(take(0.008), PadState::default());
    }
}
