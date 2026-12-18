//! Native Metal upscaling for applications using the MIT FidelityFX upscaler
//! C ABI: drives Apple MetalFX temporal (`MTLFXTemporalScaler`, default) or
//! spatial (`MTLFXSpatialScaler`) scaling, with a bilinear fallback.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UpscaleMode {
    Temporal = 0,
    Spatial = 1,
    Bilinear = 2,
}

fn mode_for(value: Option<&str>) -> UpscaleMode {
    match value.map(str::trim) {
        Some("spatial") => UpscaleMode::Spatial,
        Some("bilinear") => UpscaleMode::Bilinear,
        _ => UpscaleMode::Temporal,
    }
}

fn mode() -> UpscaleMode {
    static MODE: OnceLock<UpscaleMode> = OnceLock::new();
    *MODE.get_or_init(|| mode_for(std::env::var("MACBOX_FIDELITYFX_METALFX").ok().as_deref()))
}

fn selected_for(gpu: Option<&str>, spatial: Option<&str>) -> bool {
    gpu == Some("metal") && spatial.map(str::trim) != Some("0")
}

pub(super) fn selected() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        selected_for(
            std::env::var("MACBOX_GPU").ok().as_deref(),
            std::env::var("MACBOX_FIDELITYFX_SPATIAL").ok().as_deref(),
        )
    })
}

struct Spatial {
    flags: u32,
    max_render: [u32; 2],
    max_output: [u32; 2],
}

#[repr(C)]
struct Ratio { header: Header, quality: u32, out: *mut f32 }
#[repr(C)]
struct Resolution { header: Header, width: u32, height: u32, quality: u32, w: *mut u32, h: *mut u32 }
#[repr(C)]
struct Phase { header: Header, render: u32, display: u32, out: *mut i32 }
#[repr(C)]
struct Jitter { header: Header, index: i32, phases: i32, x: *mut f32, y: *mut f32 }

const NAME: &CStr = c"MacBox MetalFX";
const PROVIDER: u64 = u64::from_le_bytes(*b"MBoxScal");

fn ratio(quality: u32) -> Option<f32> {
    let own = [1.0, 1.5, 1.7, 2.0, 3.0].get(quality as usize).copied()?;
    Some(ratio_with(own, gdk_gpu::machine::render_ratio()))
}

/// The ratio a quality mode is answered with: its own, or a larger one
/// (`MACBOX_FFX_RENDER_RATIO` / `MACBOX_MACHINE_PROFILE=auto`): a smaller
/// render size only, never a larger one.
fn ratio_with(own: f32, wanted: Option<f32>) -> f32 {
    match wanted {
        Some(w) if w > own => w,
        _ => own,
    }
}

/// Logs a change of the upscaler's input size from one dispatch to the next
/// (the title's dynamic resolution at work); the first 64 changes, then
/// every 1000th.
fn note_input(input: [u32; 2], output: [u32; 2]) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static LAST: AtomicU64 = AtomicU64::new(0);
    static CHANGES: AtomicU64 = AtomicU64::new(0);
    let word = u64::from(input[0]) << 32 | u64::from(input[1]);
    let last = LAST.swap(word, Ordering::Relaxed);
    if last != 0 && last != word {
        let n = CHANGES.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 64 || n % 1000 == 0 {
            tracing::info!(
                changes = n,
                from = ?[(last >> 32) as u32, last as u32],
                to = ?input,
                ?output,
                "upscaler input size changed (the title's dynamic resolution)"
            );
        }
    }
}

/// Logs what the title hands the temporal upscaler, so a soft picture can be
/// traced to its inputs: the first 24 dispatches' jitter, each change of the
/// sharpening request (first 16), each history reset (first 64, then every
/// 100th), and every 4096 dispatches a summary of the jitter seen since (how
/// many were zero, their range) and the resets so far.
fn note_dispatch(jitter: [f32; 2], mv_scale: [f32; 2], sharpen: bool, sharpness: f32, reset: bool) {
    use std::sync::Mutex;
    struct Seen {
        n: u64,
        zero: u64,
        lo: [f32; 2],
        hi: [f32; 2],
        sharp: Option<(bool, u32)>,
        sharp_changes: u32,
        resets: u64,
    }
    static SEEN: Mutex<Seen> = Mutex::new(Seen { n: 0, zero: 0, lo: [f32::MAX; 2], hi: [f32::MIN; 2], sharp: None, sharp_changes: 0, resets: 0 });
    let mut s = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    s.n += 1;
    let n = s.n;
    if n <= 24 {
        tracing::info!(n, ?jitter, ?mv_scale, sharpen, sharpness, reset, "MetalFX dispatch inputs from the title");
    }
    // A history reset (a camera cut): the first 64, then every 100th, so a
    // run shows whether the title asks for one at each cut.
    if reset {
        s.resets += 1;
        let r = s.resets;
        if r <= 64 || r % 100 == 0 {
            tracing::info!(n, resets = r, "the title reset the upscaler's history (a camera cut)");
        }
    }
    if jitter == [0.0; 2] {
        s.zero += 1;
    }
    for i in 0..2 {
        s.lo[i] = s.lo[i].min(jitter[i]);
        s.hi[i] = s.hi[i].max(jitter[i]);
    }
    let sharp = Some((sharpen, sharpness.to_bits()));
    if s.sharp != sharp {
        s.sharp = sharp;
        s.sharp_changes += 1;
        if s.sharp_changes <= 16 {
            tracing::info!(n, sharpen, sharpness, "the title's upscaler sharpening request");
        }
    }
    if n % 4096 == 0 {
        tracing::info!(
            dispatches = n,
            resets = s.resets,
            zero_jitter = s.zero,
            jitter_x = ?[s.lo[0], s.hi[0]],
            jitter_y = ?[s.lo[1], s.hi[1]],
            ?mv_scale,
            "MetalFX jitter over the last 4096 dispatches (all zero: no sub-pixel detail to gather)"
        );
        s.zero = 0;
        s.lo = [f32::MAX; 2];
        s.hi = [f32::MIN; 2];
    }
}

fn halton(mut index: i32, base: i32) -> f32 {
    let mut f = 1.0f32;
    let mut r = 0.0f32;
    let inv = 1.0f32 / base as f32;
    while index > 0 {
        f *= inv;
        r += f * (index % base) as f32;
        index /= base;
    }
    r
}

fn jitter_phases(render: u32, display: u32, m: UpscaleMode) -> i32 {
    if m != UpscaleMode::Temporal {
        return 1;
    }
    let scale = display as f32 / render.max(1) as f32;
    (8.0 * scale * scale).ceil().max(1.0) as i32
}

fn jitter_offset(index: i32, phases: i32, m: UpscaleMode) -> (f32, f32) {
    if m != UpscaleMode::Temporal {
        return (0.0, 0.0);
    }
    let count = phases.max(1);
    let sample = index.rem_euclid(count) + 1;
    (halton(sample, 2) - 0.5, halton(sample, 3) - 0.5)
}

extern "C" fn ffxCreateContext(context: *mut *mut c_void, desc: *mut Header, memory: *const c_void) -> u32 {
    if context.is_null() || desc.is_null() || !memory.is_null() { return PARAMETER; }
    // SAFETY: The caller supplies a writable context slot and a typed descriptor.
    unsafe {
        if (*desc).kind != CREATE_UPSCALE { return NO_PROVIDER; }
        let config = &*desc.cast::<CreateUpscale>();
        if config.max_render.contains(&0) || config.max_output.contains(&0) { return PARAMETER; }
        once!(
            info,
            mode = ?mode(),
            flags = format_args!("{:#x}", config.flags),
            max_render = ?config.max_render,
            max_output = ?config.max_output,
            "MetalFX upscaler context created"
        );
        *context = Box::into_raw(Box::new(Spatial {
            flags: config.flags,
            max_render: config.max_render,
            max_output: config.max_output,
        }))
        .cast();
    }
    OK
}

extern "C" fn ffxDestroyContext(context: *mut *mut c_void, memory: *const c_void) -> u32 {
    if context.is_null() || !memory.is_null() { return PARAMETER; }
    // SAFETY: The caller owns this context, created by ffxCreateContext.
    unsafe {
        let ptr = context.replace(null_mut());
        if ptr.is_null() { return PARAMETER; }
        drop(Box::from_raw(ptr.cast::<Spatial>()));
    }
    OK
}

extern "C" fn ffxConfigure(_: *mut *mut c_void, _: *mut Header) -> u32 { UNKNOWN_TYPE }

extern "C" fn ffxQuery(_: *mut *mut c_void, desc: *mut Header) -> u32 {
    if desc.is_null() { return PARAMETER; }
    // SAFETY: Each descriptor type defines its layout and writable output slots.
    unsafe {
        match (*desc).kind {
            GET_VERSIONS => {
                let q = &mut *desc.cast::<GetVersions>();
                if q.count.is_null() || q.create_kind != CREATE_UPSCALE { return NO_PROVIDER; }
                let capacity = *q.count;
                *q.count = 1;
                if capacity > 0 {
                    if !q.ids.is_null() { *q.ids = PROVIDER; }
                    if !q.names.is_null() { *q.names = NAME.as_ptr(); }
                }
            }
            GET_PROVIDER_VERSION => {
                let v = &mut *desc.cast::<ProviderVersion>();
                v.id = PROVIDER;
                v.name = NAME.as_ptr();
            }
            0x1_0002 => {
                let q = &*desc.cast::<Ratio>();
                let Some(r) = ratio(q.quality) else { return PARAMETER };
                if q.out.is_null() { return PARAMETER; }
                once!(info, quality = q.quality, ratio = r, "the title asked the upscaler ratio of a quality mode");
                *q.out = r;
            }
            0x1_0003 => {
                let q = &*desc.cast::<Resolution>();
                let Some(r) = ratio(q.quality) else { return PARAMETER };
                if q.w.is_null() || q.h.is_null() || q.width == 0 || q.height == 0 { return PARAMETER; }
                *q.w = (q.width as f32 / r).max(1.0) as u32;
                *q.h = (q.height as f32 / r).max(1.0) as u32;
                once!(info, quality = q.quality, display = ?[q.width, q.height], render = ?[*q.w, *q.h], "the title asked the render size of a quality mode");
            }
            0x1_0004 => {
                let q = &*desc.cast::<Phase>();
                if q.out.is_null() || q.render == 0 || q.display == 0 { return PARAMETER; }
                let phases = jitter_phases(q.render, q.display, mode());
                *q.out = phases;
                once!(info, render = q.render, display = q.display, phases, "the title asked the upscaler's jitter phase count");
            }
            0x1_0005 => {
                let q = &*desc.cast::<Jitter>();
                if q.x.is_null() || q.y.is_null() { return PARAMETER; }
                let (jx, jy) = jitter_offset(q.index, q.phases, mode());
                *q.x = jx;
                *q.y = jy;
                once!(info, index = q.index, phases = q.phases, x = jx, y = jy, "the title asked the upscaler's jitter offset");
            }
            _ => return UNKNOWN_TYPE,
        }
    }
    OK
}

extern "C" fn ffxDispatch(context: *mut *mut c_void, desc: *mut Header) -> u32 {
    if context.is_null() || desc.is_null() { return PARAMETER; }
    // SAFETY: The application passes an active context and a dispatch descriptor.
    unsafe {
        if (*desc).kind != DISPATCH_UPSCALE { return UNKNOWN_TYPE; }
        let Some(ctx) = (*context).cast::<Spatial>().as_ref() else { return PARAMETER };
        let d = &*desc.cast::<DispatchUpscale>();
        let input = [d.rest[4], d.rest[5]];
        let mut output = [d.rest[6], d.rest[7]];
        if output == [0; 2] { output = ctx.max_output; }
        if (0..2).any(|i| input[i] > ctx.max_render[i] || output[i] > ctx.max_output[i]) { return PARAMETER; }
        note_input(input, output);
        let m = mode();
        if m == UpscaleMode::Bilinear {
            if !gdk_gpu::external::spatial_upscale(d.list.cast(), d.resources[0].resource.cast(), d.resources[6].resource.cast(), input, output) {
                once!(warn, ?input, ?output, "Metal spatial upscaling rejected the resources");
                return PARAMETER;
            }
            once!(info, ?input, ?output, "Metal bilinear upscaling recorded");
            return OK;
        }
        let reset = (d.rest[12] & 0xff) != 0;
        let sharpen = (d.rest[8] & 0xff) != 0;
        note_dispatch(
            [f32::from_bits(d.rest[0]), f32::from_bits(d.rest[1])],
            [f32::from_bits(d.rest[2]), f32::from_bits(d.rest[3])],
            sharpen,
            f32::from_bits(d.rest[9]),
            reset,
        );
        let flags = u64::from(ctx.flags & 0xffff)
            | (u64::from(reset) << 16)
            | (u64::from(sharpen) << 17)
            | ((m as u64) << 18);
        let udesc = gdk_gpu::external::TemporalUpscale {
            color: d.resources[0].resource.cast(),
            depth: d.resources[1].resource.cast(),
            motion: d.resources[2].resource.cast(),
            exposure: d.resources[3].resource.cast(),
            reactive: d.resources[4].resource.cast(),
            output: d.resources[6].resource.cast(),
            input_size: input,
            output_size: output,
            max_render: ctx.max_render,
            jitter: [f32::from_bits(d.rest[0]), f32::from_bits(d.rest[1])],
            mv_scale: [f32::from_bits(d.rest[2]), f32::from_bits(d.rest[3])],
            pre_exposure: f32::from_bits(d.rest[11]),
            sharpness: f32::from_bits(d.rest[9]),
            flags,
        };
        if !gdk_gpu::external::temporal_upscale(d.list.cast(), &udesc) {
            once!(warn, ?input, ?output, "MetalFX upscaling rejected the resources");
            return PARAMETER;
        }
        once!(info, ?m, ?input, ?output, "MetalFX upscaling recorded");
    }
    OK
}

pub(super) fn module() -> HleModule {
    HleModule {
        name: "fidelityfx",
        dlls: &["amd_fidelityfx_loader_xbox.dll"],
        exports: vec![hle_export!(ffxConfigure), hle_export!(ffxCreateContext), hle_export!(ffxDestroyContext), hle_export!(ffxDispatch), hle_export!(ffxQuery)],
    }
}

#[cfg(test)]
mod tests {
    use super::{UpscaleMode, jitter_offset, jitter_phases, mode_for, ratio_with, selected_for};

    #[test]
    fn a_wanted_ratio_only_lowers_the_render_size() {
        assert_eq!(ratio_with(1.5, None), 1.5);
        assert_eq!(ratio_with(1.5, Some(2.0)), 2.0);
        assert_eq!(ratio_with(3.0, Some(2.0)), 3.0);
        assert_eq!(ratio_with(1.0, Some(1.5)), 1.5);
    }

    #[test]
    fn metal_spatial_upscaler_defaults_on_for_metal() {
        assert!(selected_for(Some("metal"), None));
        assert!(selected_for(Some("metal"), Some("")));
        assert!(selected_for(Some("metal"), Some("1")));
        assert!(!selected_for(Some("metal"), Some("0")));
        assert!(!selected_for(None, Some("1")));
    }

    #[test]
    fn metalfx_mode_and_halton_jitter_sequence() {
        assert_eq!(mode_for(None), UpscaleMode::Temporal);
        assert_eq!(mode_for(Some("temporal")), UpscaleMode::Temporal);
        assert_eq!(mode_for(Some("spatial")), UpscaleMode::Spatial);
        assert_eq!(mode_for(Some("bilinear")), UpscaleMode::Bilinear);
        assert_eq!(jitter_phases(1280, 1920, UpscaleMode::Temporal), 18);
        assert_eq!(jitter_phases(1280, 1920, UpscaleMode::Spatial), 1);
        assert_eq!(jitter_offset(0, 18, UpscaleMode::Spatial), (0.0, 0.0));
        for i in 0..18 {
            let (jx, jy) = jitter_offset(i, 18, UpscaleMode::Temporal);
            assert!((-0.5..=0.5).contains(&jx), "jx out of bounds: {jx}");
            assert!((-0.5..=0.5).contains(&jy), "jy out of bounds: {jy}");
        }
        // Index 0 -> sample 1: Halton(1,2)-0.5 = 0.0, Halton(1,3)-0.5 = -1/6.
        let (jx0, jy0) = jitter_offset(0, 18, UpscaleMode::Temporal);
        assert!((jx0 - 0.0).abs() < 1e-6);
        assert!((jy0 - (1.0 / 3.0 - 0.5)).abs() < 1e-6);
    }
}
