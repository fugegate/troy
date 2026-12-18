//! mac: ray tracing on Metal's own acceleration structures
//! (`MACBOX_METAL_RT_NATIVE=1`, off unless asked for), after the community
//! fork's hardware ray-tracing bridge.
//!
//! The title traces rays in software: its builder library writes AMD-format
//! BVHs into title memory and its compute programs walk them node by node
//! with `image_bvh*_intersect_ray` (`gdk_shader::emit::lower::bvh`). With the
//! switch, the structures the title asks its builder for are also built as
//! Metal acceleration structures ([`super::rt_builder`]), a structure view's
//! heap entry names a header that follows the Metal structures built for
//! its address ([`structure_entry`]), and the walks the translator knows
//! (`gdk_shader::emit::sites_rt`) become ray queries against it. The
//! title's own structures are still built and still addressed by every
//! program that is not substituted, so the two forms run side by side.
//!
//! Apple GPUs before the M3 have no ray-tracing hardware; Metal traces in
//! compute code of its own there (`MTLDevice.supportsRaytracing` is true on
//! every Apple silicon GPU). Measured on an M1 Max with a synthetic scene of
//! 3,001 instances and 13.7 million instanced triangles, 1280x720 rays: 130
//! (diffuse bounces) to 1,000 (shadow rays) million rays a second, about
//! what a plain per-thread software walk of a 4-wide BVH reaches on that
//! GPU; rebuilding the top-level structure takes 0.6 ms of GPU time, and a
//! bottom-level structure holds about 170 bytes a triangle.
//!
//! This file: the switch, the bridge's two entries (`rt_sizes`, `rt_build`
//! in tools/macos/metal-bridge.sh), the headers that follow the top-level
//! structures of a title address, and the GPU tests.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{OnceLock, RwLock};

use super::bridge::Call;
use super::{Handle, Metal};

/// Whether `MACBOX_METAL_RT_NATIVE=1` is set: Metal acceleration structures
/// are built beside the title's and the listed walks query them.
pub(crate) fn native() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = setting(std::env::var("MACBOX_METAL_RT_NATIVE").ok().as_deref());
        if on {
            tracing::info!(
                "MACBOX_METAL_RT_NATIVE=1: the title's ray-tracing structures are also built as Metal acceleration structures, and the listed walks query them"
            );
        }
        on
    })
}

/// `1` or `true` (any case) is on; anything else, and unset, off.
pub(crate) fn setting(value: Option<&str>) -> bool {
    value.is_some_and(|v| {
        let v = v.trim();
        v == "1" || v.eq_ignore_ascii_case("true")
    })
}

/// A bottom-level structure's triangle geometry (`struct rt_geom`).
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub(crate) struct Geom {
    pub(crate) vertex_buf: Handle,
    pub(crate) vertex_offset: u64,
    /// Bytes from one vertex (three f32 first) to the next.
    pub(crate) vertex_stride: u64,
    pub(crate) vertex_count: u64,
    pub(crate) index_buf: Handle,
    pub(crate) index_offset: u64,
    pub(crate) index_count: u64,
    /// 0: none (three vertices a triangle), 1: 16-bit, 2: 32-bit.
    pub(crate) index_type: u64,
    /// Twelve f32, rows of a 3x4 transform, or no buffer.
    pub(crate) transform_buf: Handle,
    pub(crate) transform_offset: u64,
    pub(crate) opaque: u64,
}

/// `struct rt_sizes_args`.
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
struct SizesArgs {
    kind: u64,
    count: u64,
    geoms: u64,
    flags: u64,
    supported: u64,
    size: u64,
    build_scratch: u64,
    refit_scratch: u64,
    ok: u64,
}

/// `struct rt_build_args`.
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
struct BuildArgs {
    kind: u64,
    count: u64,
    geoms: u64,
    instances: u64,
    instances_offset: u64,
    blas: u64,
    blas_count: u64,
    contributions: u64,
    follow: u64,
    flags: u64,
    handle: u64,
    header: u64,
    header_gpu: u64,
    resource_id: u64,
    size: u64,
    ok: u64,
}

/// `rt_build`'s flags.
pub(crate) mod build {
    /// Wait for the build (tests).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) const WAIT: u64 = 1;
    /// The structure can be refitted.
    pub(crate) const REFITTABLE: u64 = 2;
    /// Refit the structure given, in place.
    pub(crate) const REFIT: u64 = 4;
    /// A faster build, slower traces.
    pub(crate) const FAST_BUILD: u64 = 8;
}

/// `MTLAccelerationStructureUserIDInstanceDescriptor` (68 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct InstanceDesc {
    /// Four columns of three rows.
    pub(crate) transform: [[f32; 3]; 4],
    pub(crate) options: u32,
    pub(crate) mask: u32,
    pub(crate) intersection_function_table_offset: u32,
    pub(crate) acceleration_structure_index: u32,
    pub(crate) user_id: u32,
}

impl InstanceDesc {
    /// A D3D12 instance (`transform`: three rows of four, as
    /// `D3D12_RAYTRACING_INSTANCE_DESC` has them) of the bottom-level
    /// structure `blas_index`. D3D12's instance flags are Metal's instance
    /// options bit for bit: 1 no triangle culling, 2 counter-clockwise front
    /// faces, 4 opaque, 8 not opaque. `id`: the 24-bit instance id a hit
    /// reports.
    pub(crate) fn from_d3d12(transform: [[f32; 4]; 3], mask: u8, blas_index: u32, flags: u32, id: u32) -> Self {
        let m = transform;
        Self {
            transform: [
                [m[0][0], m[1][0], m[2][0]],
                [m[0][1], m[1][1], m[2][1]],
                [m[0][2], m[1][2], m[2][2]],
                [m[0][3], m[1][3], m[2][3]],
            ],
            options: flags & 0xF,
            mask: u32::from(mask),
            intersection_function_table_offset: 0,
            acceleration_structure_index: blas_index,
            user_id: id & 0x00FF_FFFF,
        }
    }
}

/// A structure's sizes (`accelerationStructureSizesWithDescriptor:`).
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Sizes {
    pub(crate) size: u64,
    pub(crate) build_scratch: u64,
    pub(crate) refit_scratch: u64,
}

/// A bottom-level structure.
#[derive(Debug)]
pub(crate) struct Blas {
    pub(crate) handle: Handle,
    pub(crate) size: u64,
}

/// A top-level structure and its header
/// (`IRRaytracingAccelerationStructureGPUHeader`: the structure's resource
/// id, then the address of one dword an instance, its hit-group
/// contribution, which lie behind the header in the same buffer).
#[derive(Debug)]
pub(crate) struct Tlas {
    pub(crate) handle: Handle,
    pub(crate) header: Handle,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) header_gpu: u64,
    /// The structure's resource id, the header's first word.
    pub(crate) resource_id: u64,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) size: u64,
}

/// The header a structure view's slot names: a buffer of ours whose first
/// two words follow the header of the newest top-level structure built for
/// the view's title address. The build's command buffer copies them right
/// after the build, so in the queue's order every dispatch before the build
/// traces the structure before it and every dispatch after it the new one,
/// whenever the title wrote the slot (once, or anew every frame).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Follow {
    pub(crate) handle: Handle,
    pub(crate) gpu: u64,
    cpu: usize,
}

/// The following headers by title address (`DestAccelerationStructureData`,
/// which a structure view's `Location` names); never released.
static FOLLOWS: OnceLock<RwLock<HashMap<u64, Follow>>> = OnceLock::new();

fn follows() -> &'static RwLock<HashMap<u64, Follow>> {
    FOLLOWS.get_or_init(|| RwLock::new(HashMap::new()))
}

/// The following header of the structures at `title_va`, made at its first
/// use: until a structure is built there it is the empty structure's
/// (queries miss). `None` on a device that does not trace rays.
pub(crate) fn follow(title_va: u64) -> Option<Follow> {
    if title_va == 0 {
        return None;
    }
    if let Some(f) = follows().read().unwrap_or_else(|e| e.into_inner()).get(&title_va) {
        return Some(*f);
    }
    let m = super::metal()?;
    let empty = empty()?;
    let mut all = follows().write().unwrap_or_else(|e| e.into_inner());
    if let Some(f) = all.get(&title_va) {
        return Some(*f);
    }
    // 64 KiB: from the shared heaps (no residency change).
    let b = m.new_buffer(1 << 16)?;
    // SAFETY: the buffer's own memory, which nothing on the GPU names yet.
    unsafe { (b.cpu as *mut [u64; 2]).write([empty, 0]) };
    let f = Follow { handle: b.handle, gpu: b.gpu, cpu: b.cpu };
    all.insert(title_va, f);
    Some(f)
}

/// A copy of a top-level structure (the builder's copy call): the copy's
/// following header takes what the source's holds now.
pub(crate) fn follow_copy(dest: u64, source: u64) {
    let known = follows().read().unwrap_or_else(|e| e.into_inner()).get(&source).copied();
    if let Some(from) = known
        && let Some(to) = follow(dest)
        && to.cpu != from.cpu
    {
        // SAFETY: both are 64 KiB buffers of ours. Written on the CPU, not
        // in the queue's order: a copy is a structure's move, not a frame's
        // rebuild, and both name structures kept alive.
        unsafe { (to.cpu as *mut [u64; 2]).write((from.cpu as *const [u64; 2]).read()) };
    }
}

/// Structure views bound since the start.
static BOUND: AtomicU64 = AtomicU64::new(0);

pub(crate) fn bound() -> u64 {
    BOUND.load(Ordering::Relaxed)
}

/// With the switch: what the heap entry of a structure view at `location`
/// (`descriptor::host::structure_location`) holds in its first word: the
/// GPU address of the header that follows the Metal structures built for
/// that address ([`Follow`]). `None` without the switch, or on a device
/// that does not trace rays: the entry stays the null view it was (walks
/// read the structure's address from the view's data words, not from the
/// entry).
pub(crate) fn structure_entry(location: u64) -> Option<u64> {
    if !native() {
        return None;
    }
    let f = follow(location)?;
    BOUND.fetch_add(1, Ordering::Relaxed);
    Some(f.gpu)
}

/// The resource id of a top-level structure without instances, made once
/// and kept: a query against it misses, where a null entry would fault the
/// command buffer.
pub(crate) fn empty() -> Option<u64> {
    static EMPTY: OnceLock<Option<u64>> = OnceLock::new();
    *EMPTY.get_or_init(|| {
        let m = super::metal()?;
        if !m.supports_raytracing() {
            tracing::warn!("MACBOX_METAL_RT_NATIVE: this device does not trace rays");
            return None;
        }
        let instances = m.new_buffer(1 << 16)?;
        let tlas = m.rt_build_tlas(instances.handle, 0, 0, &[], &[], 0, 0)?;
        // Kept for the process's life (the instance buffer too: the queued
        // build names it).
        Some(tlas.resource_id)
    })
}

impl Metal {
    /// Whether the device traces rays (`MTLDevice.supportsRaytracing`).
    pub(crate) fn supports_raytracing(&self) -> bool {
        static YES: OnceLock<bool> = OnceLock::new();
        *YES.get_or_init(|| {
            let mut a = SizesArgs { kind: 1, count: 1, ..Default::default() };
            // SAFETY: the entry's struct.
            unsafe { self.bridge.call(Call::RtSizes, &mut a) };
            a.supported != 0
        })
    }

    /// A bottom-level structure's sizes.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn rt_blas_sizes(&self, geoms: &[Geom], flags: u64) -> Option<Sizes> {
        let mut a = SizesArgs { kind: 0, count: geoms.len() as u64, geoms: geoms.as_ptr() as u64, flags, ..Default::default() };
        // SAFETY: the entry's struct; `geoms` outlives the call.
        unsafe { self.bridge.call(Call::RtSizes, &mut a) };
        (a.ok != 0).then_some(Sizes { size: a.size, build_scratch: a.build_scratch, refit_scratch: a.refit_scratch })
    }

    /// A top-level structure's sizes for `instances` instances.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn rt_tlas_sizes(&self, instances: u64, flags: u64) -> Option<Sizes> {
        let mut a = SizesArgs { kind: 1, count: instances, flags, ..Default::default() };
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::RtSizes, &mut a) };
        (a.ok != 0).then_some(Sizes { size: a.size, build_scratch: a.build_scratch, refit_scratch: a.refit_scratch })
    }

    /// Builds a bottom-level structure of `geoms` ([`build`] flags). The
    /// build is queued before every submission made after this call; the
    /// queue keeps the geometry's buffers until it has run.
    pub(crate) fn rt_build_blas(&self, geoms: &[Geom], flags: u64) -> Option<Blas> {
        let mut a = BuildArgs {
            kind: 0,
            count: geoms.len() as u64,
            geoms: geoms.as_ptr() as u64,
            flags: flags & !build::REFIT,
            ..Default::default()
        };
        // SAFETY: the entry's struct; `geoms` outlives the call.
        unsafe { self.bridge.call(Call::RtBuild, &mut a) };
        (a.ok != 0 && a.handle != 0).then_some(Blas { handle: a.handle, size: a.size })
    }

    /// Refits the refittable structure `blas` to `geoms` (the same
    /// geometries, moved vertices), in place.
    pub(crate) fn rt_refit_blas(&self, blas: Handle, geoms: &[Geom], flags: u64) -> bool {
        let mut a = BuildArgs {
            kind: 0,
            count: geoms.len() as u64,
            geoms: geoms.as_ptr() as u64,
            flags: flags | build::REFITTABLE | build::REFIT,
            handle: blas,
            ..Default::default()
        };
        // SAFETY: the entry's struct; `geoms` outlives the call.
        unsafe { self.bridge.call(Call::RtBuild, &mut a) };
        a.ok != 0
    }

    /// Builds a top-level structure of `count` [`InstanceDesc`]s at
    /// `offset` in `instances`, whose `acceleration_structure_index` names
    /// one of `blas`; `contributions`: one dword an instance (its hit-group
    /// contribution, what a query's `InstanceContributionToHitGroupIndex`
    /// gives), or none. `follow`: the buffer whose first two words become
    /// the new header's at the build's place in the queue ([`Follow`]), or 0.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rt_build_tlas(
        &self,
        instances: Handle,
        offset: u64,
        count: u64,
        blas: &[Handle],
        contributions: &[u32],
        follow: Handle,
        flags: u64,
    ) -> Option<Tlas> {
        let contributions = if count > 0 && contributions.len() as u64 == count { contributions.as_ptr() as u64 } else { 0 };
        let mut a = BuildArgs {
            kind: 1,
            count,
            instances,
            instances_offset: offset,
            blas: blas.as_ptr() as u64,
            blas_count: blas.len() as u64,
            contributions,
            follow,
            flags: flags & !build::REFIT,
            ..Default::default()
        };
        // SAFETY: the entry's struct; the slices outlive the call.
        unsafe { self.bridge.call(Call::RtBuild, &mut a) };
        (a.ok != 0 && a.handle != 0 && a.header != 0 && a.header_gpu != 0).then_some(Tlas {
            handle: a.handle,
            header: a.header,
            header_gpu: a.header_gpu,
            resource_id: a.resource_id,
            size: a.size,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bridge(test: &str) -> Option<&'static Metal> {
        let m = crate::metal::metal();
        if m.is_none() {
            println!("SKIPPED {test}: no Metal bridge (MACBOX_METAL_DLL, WINEDLLPATH)");
        }
        m
    }

    #[test]
    fn the_switch_reads_one_and_true() {
        assert!(setting(Some("1")) && setting(Some(" true ")) && setting(Some("TRUE")));
        assert!(!setting(None) && !setting(Some("0")) && !setting(Some("")) && !setting(Some("yes")));
    }

    #[test]
    fn a_d3d12_instance_becomes_metals() {
        let rows = [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0]];
        let d = InstanceDesc::from_d3d12(rows, 0x58, 7, 0x1F, 0x0123_4567);
        assert_eq!(std::mem::size_of::<InstanceDesc>(), 68);
        assert_eq!(d.transform, [[1.0, 5.0, 9.0], [2.0, 6.0, 10.0], [3.0, 7.0, 11.0], [4.0, 8.0, 12.0]]);
        assert_eq!((d.options, d.mask, d.acceleration_structure_index, d.user_id), (0xF, 0x58, 7, 0x23_4567));
    }

    /// Two triangles in planes z = 2 and z = 5 over the origin (the second
    /// larger), as vertices of three f32.
    const VERTS: [[f32; 3]; 6] = [
        [-1.0, -1.0, 2.0],
        [3.0, -1.0, 2.0],
        [-1.0, 3.0, 2.0],
        [-10.0, -10.0, 5.0],
        [30.0, -10.0, 5.0],
        [-10.0, 30.0, 5.0],
    ];

    fn fill<T: Copy>(m: &Metal, data: &[T]) -> crate::metal::SharedBuffer {
        let b = m.new_buffer(1 << 16).expect("a buffer");
        assert!(std::mem::size_of_val(data) <= 1 << 16);
        // SAFETY: the buffer's own memory, large enough.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), b.cpu as *mut u8, std::mem::size_of_val(data)) };
        b
    }

    #[test]
    fn metal_builds_bottom_and_top_level_structures() {
        let Some(m) = bridge("metal_builds_bottom_and_top_level_structures") else { return };
        assert!(m.supports_raytracing(), "every Apple silicon GPU reports supportsRaytracing");
        let vertices = fill(m, &VERTS);
        let geom = Geom { vertex_buf: vertices.handle, vertex_stride: 12, vertex_count: 6, opaque: 1, ..Default::default() };
        let sizes = m.rt_blas_sizes(&[geom], 0).expect("sizes");
        assert!(sizes.size > 0 && sizes.build_scratch > 0, "{sizes:?}");
        let blas = m.rt_build_blas(&[geom], build::WAIT).expect("a bottom-level structure");
        assert!(blas.size >= sizes.size, "{blas:?} {sizes:?}");
        let refittable = m.rt_build_blas(&[geom], build::WAIT | build::REFITTABLE).expect("a refittable structure");
        assert!(m.rt_refit_blas(refittable.handle, &[geom], build::WAIT));
        let identity = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
        let instances = fill(m, &[InstanceDesc::from_d3d12(identity, 0xFF, 0, 4, 9)]);
        assert!(m.rt_tlas_sizes(1, 0).is_some_and(|s| s.size > 0));
        let tlas = m.rt_build_tlas(instances.handle, 0, 1, &[blas.handle], &[0x12345], 0, build::WAIT).expect("a top-level structure");
        assert!(tlas.header_gpu != 0 && tlas.resource_id != 0 && tlas.size > 0, "{tlas:?}");
        let before = m.errors();
        assert!(empty().is_some_and(|id| id != 0 && id != tlas.resource_id));
        assert_eq!(m.errors(), before);
        for h in [tlas.header, tlas.handle, refittable.handle, blas.handle, instances.handle, vertices.handle] {
            m.release(h);
        }
    }

    /// The ray-query program of `rt-query-test.hlsl`: slot 0 the structure,
    /// slot 1 the rays (48 bytes each), slot 2 the results (48 bytes each).
    #[cfg(macbox_dxc_metal)]
    const QUERY: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-rt-query.dxil"));

    #[cfg(macbox_dxc_metal)]
    #[repr(C)]
    #[derive(Clone, Copy, Default, Debug)]
    struct RayIn {
        origin: [f32; 3],
        tmin: f32,
        direction: [f32; 3],
        tmax: f32,
        flags: u32,
        mask: u32,
        /// 1: candidates come back to the program, which commits them.
        candidates: u32,
        pad: u32,
    }

    #[cfg(macbox_dxc_metal)]
    #[repr(C)]
    #[derive(Clone, Copy, Default, Debug, PartialEq)]
    struct HitOut {
        hit: u32,
        t: f32,
        instance_id: u32,
        contribution: u32,
        instance_index: u32,
        geometry: u32,
        primitive: u32,
        front: u32,
        bary: [f32; 2],
        candidates: u32,
        pad: u32,
    }

    /// The query program run for `rays` against the structure a view slot
    /// holding `header_gpu` names.
    #[cfg(macbox_dxc_metal)]
    fn trace(m: &Metal, header_gpu: u64, rays: &[RayIn]) -> Vec<HitOut> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Entry {
            gpu: u64,
            view: u64,
            metadata: u64,
        }
        let input = fill(m, rays);
        let output = m.new_buffer(1 << 16).expect("the results");
        let heap = fill(
            m,
            &[
                Entry { gpu: header_gpu, view: 0, metadata: 0 },
                Entry { gpu: input.gpu, view: 0, metadata: 1 << 16 },
                Entry { gpu: output.gpu, view: 0, metadata: 1 << 16 },
            ],
        );
        let pipeline = m.compute_pipeline(QUERY).expect("Metal Shader Converter compiles the ray query");
        let before = m.errors();
        let mut s = crate::metal::Stream::default();
        s.dispatch(pipeline.handle, [1, 1, 1], (heap.handle, 0), &[], [rays.len() as u32, 1, 1]);
        let serial = m.submit(&mut s).expect("submit");
        m.wait(serial, std::time::Duration::from_secs(10));
        assert_eq!(m.errors(), before, "the query's command buffer failed");
        // SAFETY: the output buffer's memory, written by the finished dispatch.
        let out = unsafe { std::slice::from_raw_parts(output.cpu as *const HitOut, rays.len()) }.to_vec();
        for h in [pipeline.handle, heap.handle, output.handle, input.handle] {
            m.release(h);
        }
        out
    }

    /// The scene of the query tests: instance 0 (id 9, mask 0x40, opaque)
    /// holds [`VERTS`] as two geometries of one triangle each, the second
    /// not opaque; instance 1 (id 77, mask 0x80, contribution 0x54321) is
    /// the same structure moved 100 along x, mirrored in z (its triangles
    /// at z = -2 and -5) and scaled by 2 in y. The slot names the
    /// structure's own header.
    #[cfg(macbox_dxc_metal)]
    fn query(m: &Metal, rays: &[RayIn]) -> Vec<HitOut> {
        let vertices = fill(m, &VERTS);
        let geoms = [
            Geom { vertex_buf: vertices.handle, vertex_stride: 12, vertex_count: 3, opaque: 1, ..Default::default() },
            Geom { vertex_buf: vertices.handle, vertex_offset: 36, vertex_stride: 12, vertex_count: 3, opaque: 0, ..Default::default() },
        ];
        let blas = m.rt_build_blas(&geoms, build::WAIT).expect("a bottom-level structure");
        let identity = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
        let moved = [[1.0, 0.0, 0.0, 100.0], [0.0, 2.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0]];
        let instances =
            fill(m, &[InstanceDesc::from_d3d12(identity, 0x40, 0, 0, 9), InstanceDesc::from_d3d12(moved, 0x80, 0, 0, 77)]);
        let tlas = m
            .rt_build_tlas(instances.handle, 0, 2, &[blas.handle], &[0x12345, 0x54321], 0, build::WAIT)
            .expect("a top-level structure");
        let out = trace(m, tlas.header_gpu, rays);
        for h in [tlas.header, tlas.handle, blas.handle, instances.handle, vertices.handle] {
            m.release(h);
        }
        out
    }

    /// A view slot names the following header of its address: before a
    /// structure is built there a query misses; after each build the same
    /// slot traces the newest structure (the copy is in the queue's order,
    /// so the test does not wait for the builds).
    #[cfg(macbox_dxc_metal)]
    #[test]
    fn a_views_header_follows_the_newest_structure() {
        let Some(m) = bridge("a_views_header_follows_the_newest_structure") else { return };
        const AT: u64 = 0x7654_3210_0000;
        let f = follow(AT).expect("a following header");
        assert_eq!(follow(AT).map(|g| g.gpu), Some(f.gpu), "one header an address");
        let up = ray([0.0; 3], [0.0, 0.0, 1.0], flag::OPAQUE, 0xFF);
        assert_eq!(trace(m, f.gpu, &[up])[0].hit, 0, "nothing built there yet");
        let vertices = fill(m, &VERTS);
        let geom = Geom { vertex_buf: vertices.handle, vertex_stride: 12, vertex_count: 3, opaque: 1, ..Default::default() };
        let blas = m.rt_build_blas(&[geom], 0).expect("a bottom-level structure");
        let mut kept = vec![vertices.handle, blas.handle];
        // The triangle at z = 2, then moved along z by 1, 2 and 3.
        for step in 0..4u32 {
            let rows = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, step as f32]];
            let instances = fill(m, &[InstanceDesc::from_d3d12(rows, 0xFF, 0, 0, 100 + step)]);
            let tlas = m.rt_build_tlas(instances.handle, 0, 1, &[blas.handle], &[step], f.handle, 0).expect("a top-level structure");
            let out = trace(m, f.gpu, &[up])[0];
            assert_eq!((out.hit, out.instance_id, out.contribution), (1, 100 + step, step), "after build {step}: {out:?}");
            assert!((out.t - (2.0 + step as f32)).abs() < 1e-5, "after build {step}: {out:?}");
            kept.extend([tlas.header, tlas.handle, instances.handle]);
        }
        // A copy's header takes the source's.
        const COPY: u64 = 0x7654_3220_0000;
        follow_copy(COPY, AT);
        let copy = follow(COPY).expect("the copy's header");
        assert_ne!(copy.gpu, f.gpu);
        let out = trace(m, copy.gpu, &[up])[0];
        assert_eq!((out.hit, out.instance_id), (1, 103), "{out:?}");
        assert_eq!(structure_entry(AT), native().then_some(f.gpu));
        for h in kept.into_iter().rev() {
            m.release(h);
        }
    }

    #[cfg(macbox_dxc_metal)]
    fn ray(origin: [f32; 3], direction: [f32; 3], flags: u32, mask: u32) -> RayIn {
        RayIn { origin, tmin: 0.0, direction, tmax: 1000.0, flags, mask, candidates: 0, pad: 0 }
    }

    /// D3D12's ray flags.
    #[cfg(macbox_dxc_metal)]
    mod flag {
        pub(super) const OPAQUE: u32 = 1;
        pub(super) const NON_OPAQUE: u32 = 2;
        pub(super) const FIRST_HIT: u32 = 4;
        pub(super) const CULL_BACK: u32 = 0x10;
        pub(super) const CULL_FRONT: u32 = 0x20;
        pub(super) const CULL_OPAQUE: u32 = 0x40;
        pub(super) const CULL_NON_OPAQUE: u32 = 0x80;
    }

    /// What a query gives through Metal Shader Converter, value by value:
    /// the closest hit's distance, its instance's id, contribution and
    /// index, its geometry and triangle, and that the instance mask, the
    /// ray's extent and the opaque flags select what D3D12 says they do.
    #[cfg(macbox_dxc_metal)]
    #[test]
    fn a_query_gives_the_closest_hit_and_its_fields() {
        let Some(m) = bridge("a_query_gives_the_closest_hit_and_its_fields") else { return };
        let up = [0.0, 0.0, 1.0];
        let down = [0.0, 0.0, -1.0];
        let far = RayIn { tmin: 2.5, ..ray([0.0; 3], up, flag::OPAQUE, 0xFF) };
        let short = RayIn { tmax: 1.5, ..ray([0.0; 3], up, flag::OPAQUE, 0xFF) };
        let rays = [
            ray([0.0; 3], up, flag::OPAQUE, 0xFF),                    // 0: the near triangle
            ray([10.0, 10.0, 0.0], up, flag::OPAQUE, 0xFF),           // 1: beside the near one: the far triangle
            ray([200.0, 200.0, 0.0], up, flag::OPAQUE, 0xFF),         // 2: beside both
            ray([0.0; 3], up, flag::OPAQUE, 0x80),                    // 3: the instance's mask has no such bit
            ray([0.0; 3], up, flag::OPAQUE, 0x40),                    // 4: and has this one
            far,                                                      // 5: t min past the near triangle
            short,                                                    // 6: t max before it
            ray([100.0, 0.0, 0.0], down, flag::OPAQUE, 0xFF),         // 7: the second instance, mirrored
            ray([100.0, 4.0, 0.0], down, flag::OPAQUE, 0xFF),         // 8: y scaled by 2: still the near triangle
            ray([0.0; 3], up, flag::CULL_OPAQUE, 0xFF),               // 9: only the far (not opaque) one is left,
            RayIn { candidates: 1, ..ray([0.0; 3], up, flag::CULL_OPAQUE, 0xFF) }, // 10: and the program commits it
            ray([0.0; 3], up, flag::CULL_NON_OPAQUE, 0xFF),           // 11: only the near one
            ray([0.5, 0.25, 0.0], up, flag::OPAQUE, 0xFF),            // 12: barycentrics
        ];
        let out = query(m, &rays);
        for (i, o) in out.iter().enumerate() {
            println!("ray {i}: {o:?}");
        }
        let hit = |i: usize, t: f32, id: u32, contribution: u32, index: u32, geometry: u32| {
            let o = out[i];
            assert_eq!((o.hit, o.instance_id, o.contribution, o.instance_index, o.geometry, o.primitive), (1, id, contribution, index, geometry, 0), "ray {i}: {o:?}");
            assert!((o.t - t).abs() <= 1e-5 * t, "ray {i}: t {} for {t}", o.t);
        };
        hit(0, 2.0, 9, 0x12345, 0, 0);
        hit(1, 5.0, 9, 0x12345, 0, 1);
        assert_eq!(out[2].hit, 0, "{:?}", out[2]);
        assert_eq!(out[3].hit, 0, "{:?}", out[3]);
        hit(4, 2.0, 9, 0x12345, 0, 0);
        hit(5, 5.0, 9, 0x12345, 0, 1);
        assert_eq!(out[6].hit, 0, "{:?}", out[6]);
        hit(7, 2.0, 77, 0x54321, 1, 0);
        hit(8, 2.0, 77, 0x54321, 1, 0);
        // A candidate nobody commits is no hit (the program still saw it);
        // committed, it is.
        assert_eq!((out[9].hit, out[9].candidates), (0, 1), "{:?}", out[9]);
        hit(10, 5.0, 9, 0x12345, 0, 1);
        assert_eq!(out[10].candidates, 1, "{:?}", out[10]);
        hit(11, 2.0, 9, 0x12345, 0, 0);
        // Barycentrics: the second and third vertices' weights, as D3D12's.
        hit(12, 2.0, 9, 0x12345, 0, 0);
        let (u, v) = (out[12].bary[0], out[12].bary[1]);
        assert!((u - 1.5 / 4.0).abs() < 1e-5 && (v - 1.25 / 4.0).abs() < 1e-5, "barycentrics {u} {v}");
    }

    /// Front and back faces, and the two cull flags, as D3D12 (and the
    /// title's own walks) have them, a mirrored instance included.
    #[cfg(macbox_dxc_metal)]
    #[test]
    fn a_query_culls_faces_as_d3d12_does() {
        let Some(m) = bridge("a_query_culls_faces_as_d3d12_does") else { return };
        let up = [0.0, 0.0, 1.0];
        let down = [0.0, 0.0, -1.0];
        let rays = [
            ray([0.0; 3], up, flag::OPAQUE, 0xFF),                           // 0: from below
            ray([0.0, 0.0, 10.0], down, flag::OPAQUE, 0xFF),                 // 1: from above, the far triangle first
            ray([0.0; 3], up, flag::OPAQUE | flag::CULL_BACK, 0xFF),         // 2
            ray([0.0; 3], up, flag::OPAQUE | flag::CULL_FRONT, 0xFF),        // 3
            ray([0.0, 0.0, 10.0], down, flag::OPAQUE | flag::CULL_BACK, 0xFF),  // 4
            ray([0.0, 0.0, 10.0], down, flag::OPAQUE | flag::CULL_FRONT, 0xFF), // 5
            ray([100.0, 0.0, 0.0], down, flag::OPAQUE, 0xFF),                // 6: the mirrored instance, from its "below"
            ray([100.0, 0.0, 0.0], down, flag::OPAQUE | flag::CULL_BACK, 0xFF),  // 7
            ray([100.0, 0.0, 0.0], down, flag::OPAQUE | flag::CULL_FRONT, 0xFF), // 8
            ray([0.0; 3], up, flag::NON_OPAQUE | flag::FIRST_HIT, 0xFF),     // 9: nothing committed
        ];
        let out = query(m, &rays);
        for (i, o) in out.iter().enumerate() {
            println!("ray {i}: {o:?}");
        }
        // D3D12's rule: a triangle is front-facing where its vertices run
        // clockwise seen from the ray's origin in a left-handed frame; that
        // is where the ray runs against (V1 - V0) x (V2 - V0), the face the
        // title's own node test calls front (`gdk_shader::emit::lower::bvh`:
        // a positive denominator). The triangles' normal is +z: back from
        // below, front from above.
        let faces: Vec<(u32, u32)> = out.iter().map(|o| (o.hit, o.front)).collect();
        println!("faces (hit, front): {faces:?}");
        assert_eq!((out[0].hit, out[0].front), (1, 0), "from below: a back face");
        assert_eq!((out[1].hit, out[1].front), (1, 1), "from above: a front face");
        assert!((out[1].t - 5.0).abs() < 1e-4, "from above the far triangle is the closest: {:?}", out[1]);
        // Culling removes the side its flag names: from below (back faces)
        // back-face culling leaves nothing, front-face culling everything.
        assert_eq!(out[2].hit, 0, "cull back, from below: {:?}", out[2]);
        assert_eq!(out[3].hit, 1, "cull front, from below: {:?}", out[3]);
        assert_eq!(out[4].hit, 1, "cull back, from above: {:?}", out[4]);
        assert_eq!(out[5].hit, 0, "cull front, from above: {:?}", out[5]);
        // The mirrored instance. D3D12 takes a triangle's winding in the
        // instance's own space, so a mirroring transform does not turn its
        // faces round: in that space this ray is ray 0 (from below, a back
        // face). The title's walks test in that space too.
        assert_eq!((out[6].hit, out[6].front), (1, 0), "a mirrored instance keeps its faces: {:?}", out[6]);
        assert_eq!(out[7].hit, 0, "cull back, mirrored: {:?}", out[7]);
        assert_eq!(out[8].hit, 1, "cull front, mirrored: {:?}", out[8]);
        assert_eq!(out[9].hit, 0, "{:?}", out[9]);
    }
}
