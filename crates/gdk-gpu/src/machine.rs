//! mac (single-title fork): `MACBOX_MACHINE_PROFILE=auto` (off by default)
//! fits the title's GPU load to this Mac.
//!
//! The Metal device is read when the backend starts (its name, GPU cores
//! from the IORegistry's `gpu-core-count`, Apple GPU family, working set)
//! and one `machine profile` line says what was chosen:
//!
//! - **Console**: Series S. Series X renders about four times the pixels
//!   (about 5 fps on a 32-core M1 Max against 10-11 for Series S), so no
//!   Apple GPU holds 30 fps with it; an explicit `--console series-x` is
//!   kept only without the profile.
//! - **GPU timestamps** (`MACBOX_GPU_TIMESTAMPS=gpu`): real spans, so the
//!   title's own resolution scaler (if it has one) sees the GPU's load.
//! - **Render ratio**: the upscaler's output over its input the title is
//!   told for its quality mode (`MACBOX_FFX_RENDER_RATIO` sets it alone),
//!   from a cost model fitted to measured frames: the largest render size
//!   whose predicted GPU time fits 33 ms, never above the title's own; when
//!   none fits, 2.0 (3.0 on GPUs under 16 M1-core equivalents).
//! - Ray tracing and the MetalFX mode are left as configured (their cost is
//!   not measured yet).
//!
//! Each choice yields to its own switch when that is set.

#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::OnceLock;

use crate::console::Console;

const NAME: &str = "MACBOX_MACHINE_PROFILE";

/// Whether `MACBOX_MACHINE_PROFILE=auto` (read once).
pub fn auto() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var(NAME).is_ok_and(|v| v.trim().eq_ignore_ascii_case("auto")))
}

/// The Metal device as the backend found it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Device {
    pub name: String,
    /// 0: not found.
    pub cores: u64,
    /// Apple GPU family 7, 8 or 9; 0 unknown.
    pub family: u64,
    pub working_set: u64,
}

static DEVICE: OnceLock<Device> = OnceLock::new();

/// What the profile chose.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Profile {
    /// GPU strength in 32-core-M1-Max units (1.0 = the measured machine).
    pub strength: f64,
    /// Upscaler output over input; `None`: the title's own.
    pub render_ratio: Option<f32>,
    /// Predicted GPU ms a frame at that ratio.
    pub predicted_ms: f64,
}

/// Measured (32-core M1 Max, Series S, 1920x1080 output): about 72 ms of
/// GPU time a frame at a 1280x720 render size, 200 ms for Series X at
/// 2560x1440. Fitted as a fixed part plus a part per million rendered
/// pixels; the fixed part is a lower bound (Series X also raises effects).
const FIXED_MS: f64 = 30.0;
const PER_MPIX_MS: f64 = 46.0;
const OUTPUT: (f64, f64) = (1920.0, 1080.0);
/// The title's own ratio (quality mode: 1280x720 for 1080p).
const TITLE_RATIO: f32 = 1.5;
const RATIOS: [f32; 5] = [1.5, 1.7, 2.0, 2.3, 3.0];
const BUDGET_MS: f64 = 33.3;

/// Cores of a GPU from its name when the IORegistry gave none (the smallest
/// of each chip's bins).
fn cores_from_name(name: &str) -> u64 {
    let tier = if name.contains("Ultra") {
        4
    } else if name.contains("Max") {
        3
    } else if name.contains("Pro") {
        2
    } else {
        1
    };
    let m = ["M4", "M3", "M2", "M1"].iter().position(|m| name.contains(m)).unwrap_or(3);
    // [M4, M3, M2, M1] by tier.
    let table: [[u64; 4]; 4] = [[8, 16, 32, 64], [8, 14, 30, 60], [8, 16, 30, 60], [7, 14, 24, 48]];
    table[m][tier - 1].max(match m {
        0 => 8,
        _ => 7,
    })
}

/// Per-core speed against an M1 core, by Apple GPU family.
fn family_factor(family: u64) -> f64 {
    match family {
        9 => 1.4,
        8 => 1.15,
        _ => 1.0,
    }
}

pub fn predicted_ms(strength: f64, ratio: f32) -> f64 {
    let mpix = OUTPUT.0 * OUTPUT.1 / f64::from(ratio * ratio) / 1e6;
    (FIXED_MS + PER_MPIX_MS * mpix) / strength.max(0.05)
}

/// The profile for `device` (pure: tested).
pub fn choose(device: &Device) -> Profile {
    let cores = if device.cores > 0 { device.cores } else { cores_from_name(&device.name) };
    let strength = cores as f64 * family_factor(device.family) / 32.0;
    let fits = RATIOS.iter().copied().find(|&r| predicted_ms(strength, r) <= BUDGET_MS);
    let ratio = fits.unwrap_or(if strength * 32.0 < 16.0 { 3.0 } else { 2.0 });
    Profile {
        strength,
        render_ratio: (ratio > TITLE_RATIO).then_some(ratio),
        predicted_ms: predicted_ms(strength, ratio),
    }
}

/// Notes the device (the Metal backend, at start) and logs the profile.
pub(crate) fn note_device(name: String, cores: u64, family: u64, working_set: u64) {
    let device = Device { name, cores, family, working_set };
    if DEVICE.set(device.clone()).is_err() || !auto() {
        return;
    }
    let p = choose(&device);
    tracing::info!(
        device = %device.name,
        gpu_cores = device.cores,
        family = device.family,
        working_set_gib = format_args!("{:.1}", device.working_set as f64 / f64::from(1u32 << 30)),
        strength = format_args!("{:.2}", p.strength),
        console = "Xbox Series S",
        gpu_timestamps = crate::gpu_time::real(),
        render_ratio = p.render_ratio.unwrap_or(TITLE_RATIO),
        predicted_gpu_ms = format_args!("{:.0}", p.predicted_ms),
        "{NAME}=auto: machine profile (ray tracing and the MetalFX mode unchanged)"
    );
}

/// The device, starting the Metal backend if it has not started.
pub fn device() -> Option<&'static Device> {
    #[cfg(windows)]
    if DEVICE.get().is_none() && crate::metal::on() {
        let _ = crate::metal::metal();
    }
    DEVICE.get()
}

/// The console the title is told: Series S under the profile.
pub fn console(requested: Console) -> Console {
    if auto() && requested != Console::SeriesS {
        tracing::info!("{NAME}=auto: Series S instead of the requested Series X (no Apple GPU holds 30 fps with Series X)");
        return Console::SeriesS;
    }
    requested
}

/// The upscaler ratio to answer the title's quality-mode queries with:
/// `MACBOX_FFX_RENDER_RATIO` (1.0 to 4.0), else the profile's, else `None`
/// (the title's own). Read once.
pub fn render_ratio() -> Option<f32> {
    static RATIO: OnceLock<Option<f32>> = OnceLock::new();
    *RATIO.get_or_init(|| {
        let explicit = std::env::var("MACBOX_FFX_RENDER_RATIO")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|r| (1.0..=4.0).contains(r));
        explicit.or_else(|| if auto() { device().and_then(|d| choose(d).render_ratio) } else { None })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dev(name: &str, cores: u64, family: u64) -> Device {
        Device { name: name.into(), cores, family, working_set: 0 }
    }

    #[test]
    fn the_measured_machine_matches_the_model() {
        let p = choose(&dev("Apple M1 Max", 32, 7));
        assert!((p.strength - 1.0).abs() < 1e-9);
        assert!((predicted_ms(1.0, 1.5) - 72.4).abs() < 1.0);
        // Nothing fits 33 ms on it: the floor of 2.0 (960x540).
        assert_eq!(p.render_ratio, Some(2.0));
    }

    #[test]
    fn stronger_gpus_keep_more_resolution_and_weak_ones_drop_more() {
        // M3 Ultra, 80 cores: the title's own ratio fits.
        assert_eq!(choose(&dev("Apple M3 Ultra", 80, 9)).render_ratio, None);
        // M1, 8 cores.
        assert_eq!(choose(&dev("Apple M1", 8, 7)).render_ratio, Some(3.0));
        // M2 Ultra, 76 cores: the title's own fits.
        assert_eq!(choose(&dev("Apple M2 Ultra", 76, 8)).render_ratio, None);
        // M2 Max, 38 cores: a smaller render size that fits.
        let p = choose(&dev("Apple M2 Max", 38, 8));
        assert!(p.render_ratio.is_some_and(|r| r > 1.5) && p.predicted_ms <= BUDGET_MS, "{p:?}");
    }

    #[test]
    fn cores_come_from_the_name_when_the_registry_has_none() {
        assert_eq!(cores_from_name("Apple M1 Max"), 24);
        assert_eq!(cores_from_name("Apple M2 Ultra"), 60);
        assert_eq!(cores_from_name("Apple M4"), 8);
        assert_eq!(choose(&dev("Apple M1 Max", 0, 7)).strength, 24.0 / 32.0);
    }
}
