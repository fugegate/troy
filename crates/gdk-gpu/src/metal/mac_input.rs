//! macOS port: mouse look's native capture (gdk-hle's gameinput_mouse.rs,
//! `MACBOX_MOUSE_LOOK`). The bridge holds the cursor in the game window with
//! AppKit and reads the mouse and trackpad itself (`mac_input` in
//! tools/macos/metal-bridge.sh); this is the call into it.

use super::bridge::{Call, MacInputArgs};

/// What the mouse did since the last call, and whether it is held.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MacMouse {
    /// The cursor is held in the game window.
    pub captured: bool,
    /// Pointer motion (points, down positive).
    pub dx: f64,
    pub dy: f64,
    /// Two-finger scrolling in the fingers' direction (points).
    pub scroll_x: f64,
    pub scroll_y: f64,
    /// Its momentum (inertia after the fingers lift).
    pub momentum_x: f64,
    pub momentum_y: f64,
    /// Bit 0 left, bit 1 right: held or pressed since the last call.
    pub buttons: u32,
    /// No external mouse is connected: the trackpad is the pointer.
    pub trackpad: bool,
    /// The app is active and the game window key.
    pub active: bool,
}

/// Polls the bridge; `enable` turns the capture on (`auto_capture`: held
/// whenever the game window has the focus, else after a click). `None`
/// before the Metal backend is up or without it (the caller falls back to Win32 Raw Input).
pub fn poll(enable: bool, auto_capture: bool) -> Option<MacMouse> {
    // Only once the backend is up: polling must not be what starts it.
    let metal = super::metal_if_made()?;
    let mut args = MacInputArgs {
        mode: match (enable, auto_capture) {
            (false, _) => 0,
            (true, true) => 1,
            (true, false) => 2,
        },
        ..MacInputArgs::default()
    };
    // SAFETY: the entry's own struct.
    unsafe { metal.bridge.call(Call::MacInput, &mut args) };
    Some(MacMouse {
        captured: args.captured != 0,
        dx: args.dx,
        dy: args.dy,
        scroll_x: args.sx,
        scroll_y: args.sy,
        momentum_x: args.mx,
        momentum_y: args.my,
        buttons: args.buttons as u32,
        trackpad: args.trackpad != 0,
        active: args.active != 0,
    })
}
