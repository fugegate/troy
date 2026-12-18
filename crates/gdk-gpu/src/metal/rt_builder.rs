//! mac (`MACBOX_METAL_RT_NATIVE=1`, [`super::rt`]): the title's calls to
//! its BVH builder library, watched, so that every structure it builds is
//! also built as a Metal acceleration structure. After the community fork's
//! `XboxBvhBuilder.dll` hooks.
//!
//! The builder's four C++ exports take D3D12's own descriptions
//! (`D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC`): triangle
//! geometry for a bottom-level structure, an array of
//! `D3D12_RAYTRACING_INSTANCE_DESC` for a top-level one, and the title
//! address the structure goes to. Each hook does its work and then calls the
//! library's own function, always: the title's structures are built exactly
//! as without the switch, and every program that is not substituted walks
//! them as before. Nothing of the title's is changed.
//!
//! * A bottom-level structure is kept by its destination address. Its
//!   geometry is read when the call is made: plain `float3` vertices and
//!   16- or 32-bit indices from the Metal buffer that holds that title
//!   memory (or copied, where none does); the console's packed forms
//!   (vertex format 16: a header of offset, axis order and scale 32 bytes
//!   before 8-byte vertices of three 24-bit numbers; index format 53:
//!   blocks of 7-bit corner numbers over 16-bit index tables) decoded on
//!   the CPU. A geometry that cannot be read keeps its place as one
//!   triangle of no area, so the geometry indices a hit reports stay the
//!   title's.
//! * A top-level structure is built anew at every call: its instances in
//!   the title's order (an instance the title masks out, or whose
//!   bottom-level structure is unknown, keeps its place with mask 0, so
//!   instance indices stay the title's), with the title's 24-bit ids, masks,
//!   flags and hit-group contributions. The header the address's view
//!   slots name ([`rt::Follow`]) takes the new structure's at the build's
//!   place in the queue. Earlier structures of the same address live on
//!   until nothing queued can still trace them ([`KEEP`] builds, then
//!   `memory::bury`), and each keeps the bottom-level structures it names
//!   alive.
//!
//! Where this differs from the title's own structures (the report's list):
//! a build is queued when the title records the call, not where the call
//! stands in its command list, so a structure can be up to the title's
//! record-ahead distance early; geometry the title's GPU writes after the
//! call (not seen in this title) is read as it is at the queue's turn only
//! through the buffer path; a refit happens in place
//! (`MACBOX_METAL_RT_NATIVE_REFIT=0` builds anew instead).

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use super::rt::{self, Geom, InstanceDesc, Tlas, build};
use super::{Handle, Metal};

/// The library's own functions, as the loader resolved them.
static ORIG_PREBUILD: AtomicUsize = AtomicUsize::new(0);
static ORIG_BUILD: AtomicUsize = AtomicUsize::new(0);
static ORIG_REHYDRATE: AtomicUsize = AtomicUsize::new(0);
static ORIG_COPY: AtomicUsize = AtomicUsize::new(0);

/// Top-level structures kept for an address after a newer one was built
/// there: lists recorded before the newer build may still name them.
const KEEP: usize = 3;

/// Counters for the log line ([`report`]).
static BLAS_BUILT: AtomicU64 = AtomicU64::new(0);
static BLAS_REFIT: AtomicU64 = AtomicU64::new(0);
static BLAS_FAILED: AtomicU64 = AtomicU64::new(0);
static BLAS_EVICTED: AtomicU64 = AtomicU64::new(0);
static BLAS_BYTES: AtomicU64 = AtomicU64::new(0);
static GEOMS_PLACEHELD: AtomicU64 = AtomicU64::new(0);
static TLAS_BUILT: AtomicU64 = AtomicU64::new(0);
static TLAS_FAILED: AtomicU64 = AtomicU64::new(0);
static INSTANCES: AtomicU64 = AtomicU64::new(0);
static INSTANCES_UNKNOWN: AtomicU64 = AtomicU64::new(0);
static CPU_US: AtomicU64 = AtomicU64::new(0);

/// A Metal object released ([`super::memory::bury`]) when the last holder
/// lets go of it.
struct Kept(Handle);

impl Drop for Kept {
    fn drop(&mut self) {
        super::memory::bury(self.0);
    }
}

struct BlasEntry {
    blas: Arc<Kept>,
    bytes: u64,
    refittable: bool,
    /// The count of top-level builds at its last use.
    used: AtomicU64,
}

/// A top-level structure and what it names.
struct Built {
    tlas: Tlas,
    _blas: Vec<Arc<Kept>>,
}

impl Drop for Built {
    fn drop(&mut self) {
        super::memory::bury(self.tlas.header);
        super::memory::bury(self.tlas.handle);
    }
}

static BLAS: OnceLock<RwLock<HashMap<u64, BlasEntry>>> = OnceLock::new();
/// A copied structure's address to the address it was built at.
static ALIAS: OnceLock<RwLock<HashMap<u64, u64>>> = OnceLock::new();
static TLAS: OnceLock<Mutex<HashMap<u64, VecDeque<Built>>>> = OnceLock::new();

fn blas_map() -> &'static RwLock<HashMap<u64, BlasEntry>> {
    BLAS.get_or_init(|| RwLock::new(HashMap::new()))
}

fn alias_map() -> &'static RwLock<HashMap<u64, u64>> {
    ALIAS.get_or_init(|| RwLock::new(HashMap::new()))
}

fn tlas_map() -> &'static Mutex<HashMap<u64, VecDeque<Built>>> {
    TLAS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Bottom-level structures' bytes above which the least recently used ones
/// no top-level structure named for [`IDLE_BUILDS`] builds are let go
/// (`MACBOX_METAL_RT_NATIVE_BLAS_MB`, default 1536). An instance of a
/// structure let go is counted as unknown and traced as absent.
fn blas_budget() -> u64 {
    static BYTES: OnceLock<u64> = OnceLock::new();
    *BYTES.get_or_init(|| {
        let mb = std::env::var("MACBOX_METAL_RT_NATIVE_BLAS_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(1536);
        mb.max(64) << 20
    })
}

const IDLE_BUILDS: u64 = 600;

/// Whether an update of a bottom-level structure refits it in place
/// (`MACBOX_METAL_RT_NATIVE_REFIT`, default on; `0` builds anew).
fn refits() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("MACBOX_METAL_RT_NATIVE_REFIT").map_or(true, |v| v.trim() != "0"))
}

/// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS` (24 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
struct Inputs {
    /// 0: top level, 1: bottom level.
    ty: u32,
    /// 1: allow update, 2: allow compaction, 4: prefer fast trace,
    /// 8: prefer fast build, 16: minimize memory, 32: perform update.
    flags: u32,
    count: u32,
    /// 0: an array, 1: an array of pointers.
    layout: u32,
    /// The instances (top level) or geometries (bottom level).
    data: u64,
}

/// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC` (48 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
struct BuildDesc {
    dest: u64,
    inputs: Inputs,
    source: u64,
    scratch: u64,
}

/// `D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC` (48 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
struct Triangles {
    transform: u64,
    index_format: u32,
    vertex_format: u32,
    index_count: u32,
    vertex_count: u32,
    indices: u64,
    vertices: u64,
    vertex_stride: u64,
}

/// `D3D12_RAYTRACING_GEOMETRY_DESC` (56 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
struct GeometryDesc {
    /// 0: triangles, 1: procedural boxes.
    ty: u32,
    /// 1: opaque, 2: no duplicate any-hit invocation.
    flags: u32,
    triangles: Triangles,
}

/// `D3D12_RAYTRACING_INSTANCE_DESC` (64 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
struct Instance {
    transform: [[f32; 4]; 3],
    /// Id in bits 0-23, mask in 24-31.
    id_mask: u32,
    /// Hit-group contribution in bits 0-23, flags in 24-31.
    contribution_flags: u32,
    blas: u64,
}

const _: () = assert!(std::mem::size_of::<BuildDesc>() == 48);
const _: () = assert!(std::mem::size_of::<GeometryDesc>() == 56);
const _: () = assert!(std::mem::size_of::<Instance>() == 64);

/// DXGI formats in the descriptions.
const R32G32B32_FLOAT: u32 = 6;
const R32_UINT: u32 = 42;
const R16_UINT: u32 = 57;
/// The console builder's packed vertices and indices.
const PACKED_VERTICES: u32 = 16;
const PACKED_INDICES: u32 = 53;

/// With the switch: our function for the builder library's export `symbol`
/// (resolved to `original`), if it is one of the four that build, restore
/// or copy structures; `None` otherwise (and without the switch), and the
/// import is bound as it was.
pub(crate) fn hook_symbol(symbol: &str, original: usize) -> Option<usize> {
    if !rt::native() || original == 0 {
        return None;
    }
    let hooked = |slot: &AtomicUsize, ours: usize| {
        slot.store(original, Ordering::Release);
        tracing::info!(symbol, "MACBOX_METAL_RT_NATIVE: watching the builder library's export");
        Some(ours)
    };
    if symbol.starts_with("?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@") {
        return hooked(&ORIG_PREBUILD, prebuild as *const () as usize);
    }
    if symbol.starts_with("?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@") {
        return hooked(&ORIG_BUILD, build_hook as *const () as usize);
    }
    if symbol.starts_with("?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@") {
        return hooked(&ORIG_REHYDRATE, rehydrate as *const () as usize);
    }
    if symbol.starts_with("?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@") {
        return hooked(&ORIG_COPY, copy as *const () as usize);
    }
    None
}

extern "system" fn prebuild(this: usize, inputs: *const u8, stream: *const u8, info: *mut u8) {
    let original = ORIG_PREBUILD.load(Ordering::Acquire);
    if original != 0 {
        // SAFETY: the library's own function, with its own arguments.
        let f: extern "system" fn(usize, *const u8, *const u8, *mut u8) = unsafe { std::mem::transmute(original) };
        f(this, inputs, stream, info);
    }
}

extern "system" fn build_hook(this: usize, list: usize, count: u32, descs: *const u8) {
    shadow_batch(count, descs);
    let original = ORIG_BUILD.load(Ordering::Acquire);
    if original != 0 {
        // SAFETY: the library's own function, with its own arguments.
        let f: extern "system" fn(usize, usize, u32, *const u8) = unsafe { std::mem::transmute(original) };
        f(this, list, count, descs);
    }
}

extern "system" fn rehydrate(this: usize, list: usize, count: u32, descs: *const u8, cpu: *const u64) -> i32 {
    shadow_batch(count, descs);
    let original = ORIG_REHYDRATE.load(Ordering::Acquire);
    if original != 0 {
        // SAFETY: the library's own function, with its own arguments.
        let f: extern "system" fn(usize, usize, u32, *const u8, *const u64) -> i32 = unsafe { std::mem::transmute(original) };
        return f(this, list, count, descs, cpu);
    }
    0
}

extern "system" fn copy(this: usize, list: usize, dest: u64, source: u64, mode: u32) {
    if dest != 0 && source != 0 && dest != source {
        // A copied top-level structure's views name the copy.
        rt::follow_copy(dest, source);
        let mut aliases = alias_map().write().unwrap_or_else(|e| e.into_inner());
        let root = aliases.get(&source).copied().unwrap_or(source);
        if root != dest {
            aliases.insert(dest, root);
        }
    }
    let original = ORIG_COPY.load(Ordering::Acquire);
    if original != 0 {
        // SAFETY: the library's own function, with its own arguments.
        let f: extern "system" fn(usize, usize, u64, u64, u32) = unsafe { std::mem::transmute(original) };
        f(this, list, dest, source, mode);
    }
}

/// Whether `len` bytes at `va` are committed memory this process may read.
fn readable(va: u64, len: usize) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery};
    if va == 0 || len == 0 {
        return false;
    }
    let (mut at, end) = (va as usize, (va as usize).saturating_add(len));
    while at < end {
        // SAFETY: a query of our own address space.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let got = unsafe { VirtualQuery(at as *const _, &mut info, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) };
        if got == 0 || info.State != MEM_COMMIT || info.Protect & (PAGE_NOACCESS | PAGE_GUARD) != 0 || info.Protect == 0 {
            return false;
        }
        at = (info.BaseAddress as usize).saturating_add(info.RegionSize);
    }
    true
}

/// A buffer of ours of `bytes` bytes for a build's input, released once the
/// build that reads it has run: (handle, CPU address). A multiple of
/// 64 KiB, so it comes from the shared heaps (no residency change).
fn staging(m: &Metal, bytes: usize) -> Option<(Handle, *mut u8)> {
    let len = bytes.max(1).next_multiple_of(1 << 16);
    let b = m.new_buffer_unzeroed(len)?;
    Some((b.handle, b.cpu as *mut u8))
}

fn shadow_batch(count: u32, descs: *const u8) {
    let Some(m) = super::metal() else { return };
    if descs.is_null() || count == 0 || !m.supports_raytracing() {
        return;
    }
    let started = std::time::Instant::now();
    let bytes = (count as usize).saturating_mul(std::mem::size_of::<BuildDesc>());
    if !readable(descs as u64, bytes) {
        return;
    }
    for i in 0..count as usize {
        // SAFETY: readable, checked above; the descriptions are not aligned by contract.
        let d = unsafe { descs.cast::<BuildDesc>().add(i).read_unaligned() };
        if d.dest == 0 || d.inputs.count == 0 {
            continue;
        }
        match d.inputs.ty {
            1 => shadow_blas(m, &d),
            0 => shadow_tlas(m, &d),
            _ => {}
        }
    }
    CPU_US.fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
}

/// The console's packed index format 53 as triangle corners (three 16-bit
/// indices each) for `triangles` triangles. `src`: a dword of the block
/// count (its low 17 bits), a dword of the triangle count, a dword unused,
/// 16 bytes a block, a dword a triangle (corner numbers in bits 0-6, 7-13
/// and 14-20, its block in 21-31), then the 16-bit index table the blocks'
/// bases point into. `swap` exchanges the first and third corner. A
/// triangle past the stream's own count, or a corner past `src`, is three
/// zeros.
pub(crate) fn decode_format53_indices(src: &[u8], triangles: usize, swap: bool) -> Option<Vec<u16>> {
    let u32_at = |at: usize| -> Option<u32> { Some(u32::from_le_bytes(src.get(at..at.checked_add(4)?)?.try_into().ok()?)) };
    let u16_at = |at: usize| -> Option<u16> { Some(u16::from_le_bytes(src.get(at..at.checked_add(2)?)?.try_into().ok()?)) };
    let blocks = (u32_at(0)? & 0x1_FFFF) as usize;
    let words = u32_at(4)? as usize;
    let first = 12usize.checked_add(blocks.checked_mul(16)?)?;
    let table = first.checked_add(words.checked_mul(4)?)?;
    let mut out = Vec::with_capacity(triangles * 3);
    for t in 0..triangles {
        let corners = (t < words).then(|| u32_at(first + 4 * t)).flatten().and_then(|tri| {
            let block = (tri >> 21) as usize;
            let (r0, r1) = (u32_at(12 + 16 * block)?, u32_at(16 + 16 * block)?);
            let base = ((((r0 >> 14) & 1) << 16) | (r1 & 0xFFFF)) as usize;
            let (mut c0, c1, mut c2) = ((tri & 0x7F) as usize, ((tri >> 7) & 0x7F) as usize, ((tri >> 14) & 0x7F) as usize);
            if swap {
                std::mem::swap(&mut c0, &mut c2);
            }
            Some([c0, c1, c2].map(|c| u16_at(table + 2 * (base + c)).unwrap_or(0)))
        });
        out.extend_from_slice(&corners.unwrap_or([0; 3]));
    }
    Some(out)
}

/// The bytes of a format 53 stream for `triangles` triangles, from its
/// first 12 bytes: the header, blocks and triangle dwords, and an index
/// table as long as the corners could reach.
fn format53_len(head: &[u8; 12], triangles: usize) -> usize {
    let blocks = (u32::from_le_bytes([head[0], head[1], head[2], head[3]]) & 0x1_FFFF) as usize;
    let words = u32::from_le_bytes([head[4], head[5], head[6], head[7]]) as usize;
    12usize.saturating_add(blocks.saturating_mul(16)).saturating_add(words.saturating_mul(4)).saturating_add(triangles.saturating_mul(6).max(1024))
}

/// The console's packed vertex format 16 as `float3`: `header` (the 32
/// bytes before the vertices: offset xyz, the axis order, scale xyz) and
/// `count` vertices of 8 bytes at `stride`, each three 24-bit numbers.
/// Axis order 0 gives (z, y, x), 1 (y, z, x), anything else (x, y, z).
pub(crate) fn decode_format16_vertices(header: &[u32; 8], verts: &[u8], count: usize, stride: usize) -> Vec<[f32; 3]> {
    let offset = [f32::from_bits(header[0]), f32::from_bits(header[1]), f32::from_bits(header[2])];
    let order = header[3];
    let scale = [f32::from_bits(header[4]), f32::from_bits(header[5]), f32::from_bits(header[6])];
    let step = stride.max(8);
    let mut out = Vec::with_capacity(count);
    for v in 0..count {
        let Some(chunk) = verts.get(v * step..v * step + 8) else {
            out.push([0.0; 3]);
            continue;
        };
        let d0 = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let d1 = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        let q = [d0 >> 8, ((d1 & 0xFFFF) << 8) | (d0 & 0xFF), d1 >> 16];
        let p = [
            q[0] as f32 * scale[0] + offset[0],
            q[1] as f32 * scale[1] + offset[1],
            q[2] as f32 * scale[2] + offset[2],
        ];
        out.push(match order {
            0 => [p[2], p[1], p[0]],
            1 => [p[1], p[2], p[0]],
            _ => p,
        });
    }
    out
}

/// `len` bytes at the title address `va` as a buffer for a build: the Metal
/// buffer that holds that memory, or a copy.
fn title_bytes(m: &Metal, va: u64, len: usize, held: &mut Vec<Handle>) -> Option<(Handle, u64)> {
    if let Some(place) = super::memory::translate(va, len as u64) {
        if place.left >= len {
            return Some((place.handle, place.offset));
        }
    }
    if !readable(va, len) {
        return None;
    }
    let (handle, at) = staging(m, len)?;
    // SAFETY: readable title memory into a buffer of at least `len` bytes.
    unsafe { std::ptr::copy_nonoverlapping(va as *const u8, at, len) };
    held.push(handle);
    Some((handle, 0))
}

/// The Metal geometry of one of the title's, its inputs read now; `None`
/// where they cannot be. `held`: the buffers of ours it reads.
fn geometry(m: &Metal, g: &GeometryDesc, held: &mut Vec<Handle>) -> Option<Geom> {
    let t = &g.triangles;
    if g.ty != 0 || t.vertices == 0 || t.vertex_count == 0 {
        return None;
    }
    // The stride's bit 15: the packed indices' first and third corners swapped.
    let swap = t.vertex_stride & 0x8000 != 0;
    let stride = t.vertex_stride & 0x7FFF;
    let count = t.vertex_count as usize;
    let (vertex_buf, vertex_offset, vertex_stride) = match t.vertex_format {
        R32G32B32_FLOAT => {
            let stride = stride.max(12);
            let (h, at) = title_bytes(m, t.vertices, (count - 1) * stride as usize + 12, held)?;
            (h, at, stride)
        }
        PACKED_VERTICES if t.vertices >= 32 => {
            let stride = stride.max(8) as usize;
            let len = (count - 1) * stride + 8;
            if !readable(t.vertices - 32, 32 + len) {
                return None;
            }
            // SAFETY: readable, checked above.
            let header = unsafe { ((t.vertices - 32) as *const [u32; 8]).read_unaligned() };
            let src = unsafe { std::slice::from_raw_parts(t.vertices as *const u8, len) };
            let mut decoded = decode_format16_vertices(&header, src, count, stride);
            for v in &mut decoded {
                if !v.iter().all(|x| x.is_finite()) {
                    *v = [0.0; 3];
                }
            }
            let (handle, at) = staging(m, decoded.len() * 12)?;
            // SAFETY: the staging buffer holds at least that many bytes.
            unsafe { std::ptr::copy_nonoverlapping(decoded.as_ptr().cast::<u8>(), at, decoded.len() * 12) };
            held.push(handle);
            (handle, 0, 12)
        }
        _ => return None,
    };
    let (index_buf, index_offset, index_type, index_count) = if t.indices != 0 && t.index_count > 0 {
        match t.index_format {
            PACKED_INDICES => {
                let triangles = t.index_count as usize / 3;
                if !readable(t.indices, 12) {
                    return None;
                }
                // SAFETY: readable, checked above and below.
                let head = unsafe { (t.indices as *const [u8; 12]).read_unaligned() };
                let mut len = format53_len(&head, triangles);
                // The index table's end is not written down: what of the
                // estimate is readable.
                while len > 12 && !readable(t.indices, len) {
                    len = 12 + (len - 12) / 2;
                }
                let src = unsafe { std::slice::from_raw_parts(t.indices as *const u8, len) };
                let decoded = decode_format53_indices(src, triangles, swap)?;
                let (handle, at) = staging(m, decoded.len() * 2)?;
                // SAFETY: the staging buffer holds at least that many bytes.
                unsafe { std::ptr::copy_nonoverlapping(decoded.as_ptr().cast::<u8>(), at, decoded.len() * 2) };
                held.push(handle);
                (handle, 0, 1, decoded.len() as u64)
            }
            R16_UINT | R32_UINT => {
                let (ty, size) = if t.index_format == R16_UINT { (1, 2) } else { (2, 4) };
                let (h, at) = title_bytes(m, t.indices, t.index_count as usize * size, held)?;
                (h, at, ty, u64::from(t.index_count))
            }
            _ => return None,
        }
    } else {
        (0, 0, 0, 0)
    };
    // D3D12's transform is three rows of four; Metal's four columns of three.
    let (transform_buf, transform_offset) = match t.transform {
        0 => (0, 0),
        va => {
            if !readable(va, 48) {
                return None;
            }
            // SAFETY: readable, checked above.
            let rows = unsafe { (va as *const [[f32; 4]; 3]).read_unaligned() };
            let columns = columns_of(rows);
            let (handle, at) = staging(m, 48)?;
            // SAFETY: the staging buffer holds at least 48 bytes.
            unsafe { std::ptr::copy_nonoverlapping(columns.as_ptr().cast::<u8>(), at, 48) };
            held.push(handle);
            (handle, 0)
        }
    };
    Some(Geom {
        vertex_buf,
        vertex_offset,
        vertex_stride,
        vertex_count: u64::from(t.vertex_count),
        index_buf,
        index_offset,
        index_count,
        index_type,
        transform_buf,
        transform_offset,
        opaque: u64::from(g.flags & 1 != 0),
    })
}

/// A 3x4 transform's rows (D3D12) as `MTLPackedFloat4x3`'s four columns.
fn columns_of(m: [[f32; 4]; 3]) -> [[f32; 3]; 4] {
    std::array::from_fn(|c| [m[0][c], m[1][c], m[2][c]])
}

/// One triangle of no area (nothing hits it): a geometry's place.
fn placeholder(m: &Metal) -> Option<Geom> {
    static ZEROS: OnceLock<Option<Handle>> = OnceLock::new();
    let handle = (*ZEROS.get_or_init(|| m.new_buffer(1 << 16).map(|b| b.handle)))?;
    Some(Geom { vertex_buf: handle, vertex_stride: 12, vertex_count: 3, opaque: 1, ..Default::default() })
}

fn shadow_blas(m: &Metal, d: &BuildDesc) {
    if d.inputs.data == 0 {
        return;
    }
    let n = d.inputs.count as usize;
    let pointers = d.inputs.layout == 1;
    let table = n.saturating_mul(if pointers { 8 } else { std::mem::size_of::<GeometryDesc>() });
    if !readable(d.inputs.data, table) {
        BLAS_FAILED.fetch_add(1, Ordering::Relaxed);
        return;
    }
    let mut held = Vec::new();
    let mut geoms = Vec::with_capacity(n);
    let mut real = 0;
    for i in 0..n {
        // SAFETY: readable, checked above (the table) or here (a pointed-to description).
        let g = unsafe {
            if pointers {
                let p = (d.inputs.data as *const u64).add(i).read_unaligned();
                readable(p, std::mem::size_of::<GeometryDesc>()).then(|| (p as *const GeometryDesc).read_unaligned())
            } else {
                Some((d.inputs.data as *const GeometryDesc).add(i).read_unaligned())
            }
        };
        match g.and_then(|g| geometry(m, &g, &mut held)) {
            Some(geom) => {
                real += 1;
                geoms.push(geom);
            }
            None => {
                GEOMS_PLACEHELD.fetch_add(1, Ordering::Relaxed);
                let Some(p) = placeholder(m) else { return };
                geoms.push(p);
            }
        }
    }
    let release = |held: Vec<Handle>| {
        for h in held {
            super::memory::bury(h);
        }
    };
    if real == 0 {
        BLAS_FAILED.fetch_add(1, Ordering::Relaxed);
        release(held);
        return;
    }
    let allow_update = d.inputs.flags & 1 != 0;
    let update = d.inputs.flags & 32 != 0;
    let fast = if d.inputs.flags & 8 != 0 { build::FAST_BUILD } else { 0 };
    let now = TLAS_BUILT.load(Ordering::Relaxed);
    if update && refits() {
        let existing = blas_map().read().unwrap_or_else(|e| e.into_inner()).get(&d.dest).and_then(|e| {
            e.used.store(now, Ordering::Relaxed);
            e.refittable.then(|| e.blas.clone())
        });
        if let Some(blas) = existing
            && m.rt_refit_blas(blas.0, &geoms, fast)
        {
            BLAS_REFIT.fetch_add(1, Ordering::Relaxed);
            release(held);
            return;
        }
    }
    let refittable = allow_update || update;
    let flags = fast | if refittable { build::REFITTABLE } else { 0 };
    match m.rt_build_blas(&geoms, flags) {
        Some(blas) => {
            BLAS_BUILT.fetch_add(1, Ordering::Relaxed);
            BLAS_BYTES.fetch_add(blas.size, Ordering::Relaxed);
            alias_map().write().unwrap_or_else(|e| e.into_inner()).remove(&d.dest);
            let entry = BlasEntry { blas: Arc::new(Kept(blas.handle)), bytes: blas.size, refittable, used: AtomicU64::new(now) };
            if let Some(old) = blas_map().write().unwrap_or_else(|e| e.into_inner()).insert(d.dest, entry) {
                BLAS_BYTES.fetch_sub(old.bytes, Ordering::Relaxed);
            }
        }
        None => {
            BLAS_FAILED.fetch_add(1, Ordering::Relaxed);
        }
    }
    release(held);
}

/// Lets go of the least recently used bottom-level structures idle for
/// [`IDLE_BUILDS`] top-level builds while their bytes are over the budget.
fn evict(now: u64) {
    if BLAS_BYTES.load(Ordering::Relaxed) <= blas_budget() || now < IDLE_BUILDS {
        return;
    }
    let mut map = blas_map().write().unwrap_or_else(|e| e.into_inner());
    let mut idle: Vec<(u64, u64, u64)> = map
        .iter()
        .map(|(&va, e)| (e.used.load(Ordering::Relaxed), va, e.bytes))
        .filter(|&(used, ..)| used + IDLE_BUILDS < now)
        .collect();
    idle.sort_unstable();
    let mut over = BLAS_BYTES.load(Ordering::Relaxed).saturating_sub(blas_budget());
    for (_, va, bytes) in idle {
        if over == 0 {
            break;
        }
        map.remove(&va);
        BLAS_BYTES.fetch_sub(bytes, Ordering::Relaxed);
        BLAS_EVICTED.fetch_add(1, Ordering::Relaxed);
        over = over.saturating_sub(bytes);
    }
}

fn shadow_tlas(m: &Metal, d: &BuildDesc) {
    let n = d.inputs.count as usize;
    if d.inputs.data == 0 || d.inputs.layout != 0 || !readable(d.inputs.data, n.saturating_mul(std::mem::size_of::<Instance>())) {
        TLAS_FAILED.fetch_add(1, Ordering::Relaxed);
        return;
    }
    let now = TLAS_BUILT.load(Ordering::Relaxed);
    let mut handles: Vec<Handle> = Vec::new();
    let mut kept: Vec<Arc<Kept>> = Vec::new();
    let mut index: HashMap<Handle, u32> = HashMap::new();
    let mut descs: Vec<InstanceDesc> = Vec::with_capacity(n);
    let mut contributions: Vec<u32> = Vec::with_capacity(n);
    let mut unknown = 0u64;
    {
        let map = blas_map().read().unwrap_or_else(|e| e.into_inner());
        let aliases = alias_map().read().unwrap_or_else(|e| e.into_inner());
        for i in 0..n {
            // SAFETY: readable, checked above.
            let inst = unsafe { (d.inputs.data as *const Instance).add(i).read_unaligned() };
            let mask = (inst.id_mask >> 24) as u8;
            let entry = (mask != 0 && inst.blas != 0)
                .then(|| map.get(aliases.get(&inst.blas).unwrap_or(&inst.blas)))
                .flatten();
            let Some(entry) = entry else {
                // Its place, masked out: instance indices stay the title's.
                if mask != 0 && inst.blas != 0 {
                    unknown += 1;
                }
                descs.push(InstanceDesc::default());
                contributions.push(0);
                continue;
            };
            entry.used.store(now, Ordering::Relaxed);
            let slot = *index.entry(entry.blas.0).or_insert_with(|| {
                handles.push(entry.blas.0);
                kept.push(entry.blas.clone());
                handles.len() as u32 - 1
            });
            descs.push(InstanceDesc::from_d3d12(inst.transform, mask, slot, inst.contribution_flags >> 24, inst.id_mask));
            contributions.push(inst.contribution_flags & 0x00FF_FFFF);
        }
    }
    INSTANCES.fetch_add(n as u64, Ordering::Relaxed);
    INSTANCES_UNKNOWN.fetch_add(unknown, Ordering::Relaxed);
    let bytes = descs.len() * std::mem::size_of::<InstanceDesc>();
    let Some((instances, at)) = staging(m, bytes) else {
        TLAS_FAILED.fetch_add(1, Ordering::Relaxed);
        return;
    };
    // SAFETY: the staging buffer holds at least `bytes` bytes.
    unsafe { std::ptr::copy_nonoverlapping(descs.as_ptr().cast::<u8>(), at, bytes) };
    let fast = if d.inputs.flags & 8 != 0 { build::FAST_BUILD } else { 0 };
    // Without a structure to name, an instance descriptor's index is out
    // of range: an empty structure then.
    let count = if handles.is_empty() { 0 } else { descs.len() as u64 };
    // The view slots of this address see the new structure from the
    // build's place in the queue on (`rt::Follow`).
    let Some(follow) = rt::follow(d.dest) else {
        super::memory::bury(instances);
        TLAS_FAILED.fetch_add(1, Ordering::Relaxed);
        return;
    };
    let built = m.rt_build_tlas(instances, 0, count, &handles, &contributions, follow.handle, fast);
    super::memory::bury(instances);
    let Some(tlas) = built else {
        TLAS_FAILED.fetch_add(1, Ordering::Relaxed);
        return;
    };
    let built = TLAS_BUILT.fetch_add(1, Ordering::Relaxed) + 1;
    {
        let mut all = tlas_map().lock().unwrap_or_else(|e| e.into_inner());
        let line = all.entry(d.dest).or_default();
        line.push_back(Built { tlas, _blas: kept });
        while line.len() > KEEP {
            line.pop_front();
        }
    }
    evict(built);
    if built.is_multiple_of(600) || built == 1 {
        report();
    }
}

/// One log line of what was built so far.
fn report() {
    let bound = rt::bound();
    tracing::info!(
        tlas = TLAS_BUILT.load(Ordering::Relaxed),
        tlas_failed = TLAS_FAILED.load(Ordering::Relaxed),
        instances = INSTANCES.load(Ordering::Relaxed),
        instances_unknown = INSTANCES_UNKNOWN.load(Ordering::Relaxed),
        blas = BLAS_BUILT.load(Ordering::Relaxed),
        blas_refit = BLAS_REFIT.load(Ordering::Relaxed),
        blas_failed = BLAS_FAILED.load(Ordering::Relaxed),
        blas_evicted = BLAS_EVICTED.load(Ordering::Relaxed),
        blas_live = blas_map().read().unwrap_or_else(|e| e.into_inner()).len(),
        blas_mib = BLAS_BYTES.load(Ordering::Relaxed) >> 20,
        geometries_unread = GEOMS_PLACEHELD.load(Ordering::Relaxed),
        views_bound = bound,
        cpu_ms = CPU_US.load(Ordering::Relaxed) / 1000,
        "MACBOX_METAL_RT_NATIVE: Metal acceleration structures built so far"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_vertices_decode_by_the_headers_offset_scale_and_order() {
        let header = |order: u32| -> [u32; 8] {
            [1.0f32.to_bits(), 2.0f32.to_bits(), 3.0f32.to_bits(), order, 0.5f32.to_bits(), 0.25f32.to_bits(), 1.0f32.to_bits(), 0]
        };
        // q = (10, 20, 30): d0 = 10 << 8 | 20 & 0xFF, d1 = 30 << 16 | 20 >> 8.
        let (d0, d1): (u32, u32) = ((10 << 8) | 20, 30 << 16);
        let mut verts = Vec::new();
        verts.extend_from_slice(&d0.to_le_bytes());
        verts.extend_from_slice(&d1.to_le_bytes());
        assert_eq!(decode_format16_vertices(&header(2), &verts, 1, 8), vec![[6.0, 7.0, 33.0]]);
        assert_eq!(decode_format16_vertices(&header(0), &verts, 1, 8), vec![[33.0, 7.0, 6.0]]);
        assert_eq!(decode_format16_vertices(&header(1), &verts, 1, 8), vec![[7.0, 33.0, 6.0]]);
        // A 24-bit middle number spans both dwords.
        let (d0, d1): (u32, u32) = (0x0000_01FF, 0x0002_ABCD);
        let mut wide = Vec::new();
        wide.extend_from_slice(&d0.to_le_bytes());
        wide.extend_from_slice(&d1.to_le_bytes());
        let one = [0, 0, 0, 2, 1.0f32.to_bits(), 1.0f32.to_bits(), 1.0f32.to_bits(), 0];
        assert_eq!(decode_format16_vertices(&one, &wide, 1, 8), vec![[1.0, 0x00AB_CDFF as f32, 2.0]]);
        // A vertex past the bytes given is the origin, not a read past them.
        assert_eq!(decode_format16_vertices(&header(2), &verts, 2, 8)[1], [0.0; 3]);
    }

    #[test]
    fn packed_indices_decode_through_their_blocks() {
        let mut src = Vec::new();
        src.extend_from_slice(&2u32.to_le_bytes()); // two blocks
        src.extend_from_slice(&2u32.to_le_bytes()); // two triangles
        src.extend_from_slice(&0u32.to_le_bytes());
        src.extend_from_slice(&[0u8; 16]); // block 0: base 0
        let mut block1 = [0u8; 16];
        block1[4..8].copy_from_slice(&3u32.to_le_bytes()); // block 1: base 3
        src.extend_from_slice(&block1);
        src.extend_from_slice(&(1u32 << 7 | 2 << 14).to_le_bytes()); // corners 0, 1, 2 of block 0
        src.extend_from_slice(&(2u32 | 1 << 7 | 1 << 21).to_le_bytes()); // corners 2, 1, 0 of block 1
        for index in [10u16, 20, 30, 40, 50, 60] {
            src.extend_from_slice(&index.to_le_bytes());
        }
        assert_eq!(decode_format53_indices(&src, 2, false), Some(vec![10, 20, 30, 60, 50, 40]));
        assert_eq!(decode_format53_indices(&src, 2, true), Some(vec![30, 20, 10, 40, 50, 60]));
        // A triangle past the stream's count, and a stream cut short.
        assert_eq!(decode_format53_indices(&src, 3, false).map(|v| v[6..].to_vec()), Some(vec![0, 0, 0]));
        assert_eq!(decode_format53_indices(&src[..8], 1, false), Some(vec![0, 0, 0]));
        assert_eq!(decode_format53_indices(&src[..7], 1, false), None);
        assert_eq!(decode_format53_indices(&src[..src.len() - 12], 2, false), Some(vec![0, 0, 0, 0, 0, 0]));
    }

    #[test]
    fn a_geometrys_transform_rows_become_columns() {
        let rows = [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0]];
        assert_eq!(columns_of(rows), [[1.0, 5.0, 9.0], [2.0, 6.0, 10.0], [3.0, 7.0, 11.0], [4.0, 8.0, 12.0]]);
    }

    #[test]
    fn nothing_is_watched_without_the_switch() {
        // The tests run without MACBOX_METAL_RT_NATIVE.
        if !rt::native() {
            assert_eq!(hook_symbol("?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAXXZ", 0x1000), None);
        }
        assert_eq!(hook_symbol("?Other@XboxBvhBuilder@@QEAAXXZ", 0x1000), None);
    }
}
