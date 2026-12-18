//! Tests of the Metal bridge, run under Wine with the bridge on the paths
//! (MACBOX_METAL_DLL, WINEDLLPATH, MACBOX_MSC_LIB; the Wine test runner sets
//! them via tools/macos/test-metal.sh). Without it each test prints SKIPPED and
//! passes.

use std::time::{Duration, Instant};

use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};

use super::*;

#[cfg(macbox_dxc_metal)]
mod gpu_produced_indirect;

fn bridge(test: &str) -> Option<&'static Metal> {
    let m = metal();
    if m.is_none() {
        println!("SKIPPED {test}: no Metal bridge (MACBOX_METAL_DLL, WINEDLLPATH)");
    }
    m
}

/// Committed memory of our own, 64 KiB aligned as title memory is.
struct Memory {
    at: *mut u8,
    len: usize,
}

impl Memory {
    fn new(len: usize) -> Memory {
        // SAFETY: a plain allocation of fresh pages.
        let at = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!at.is_null());
        Memory { at: at.cast(), len }
    }

    #[allow(clippy::mut_from_ref)]
    fn bytes(&self) -> &mut [u8] {
        // SAFETY: our committed pages; tests read them only when the GPU is done.
        unsafe { std::slice::from_raw_parts_mut(self.at, self.len) }
    }

    #[allow(clippy::mut_from_ref)]
    fn words(&self) -> &mut [u32] {
        // SAFETY: as `bytes`; the allocation is page-aligned.
        unsafe { std::slice::from_raw_parts_mut(self.at.cast(), self.len / 4) }
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        // SAFETY: our allocation, no longer used.
        unsafe { VirtualFree(self.at.cast(), 0, MEM_RELEASE) };
    }
}

#[test]
fn wrapped_memory_is_filled_then_copied_by_the_gpu_in_order() {
    let Some(m) = bridge("wrapped_memory_is_filled_then_copied_by_the_gpu_in_order") else { return };
    let memory = Memory::new(1 << 20);
    let w = m.wrap(memory.at, memory.len).expect("wrap");
    let mut s = Stream::default();
    s.fill(w.handle, 0x1_0000, 0x1_0000, 0xab);
    s.barrier();
    s.copy((w.handle, 0x1_0000), (w.handle, 0x4_0000), 0x100);
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    let b = memory.bytes();
    assert!(b[0x1_0000..0x2_0000].iter().all(|&x| x == 0xab));
    assert!(b[0x4_0000..0x4_0100].iter().all(|&x| x == 0xab), "the copy ran before the fill");
    assert_eq!((b[0xffff], b[0x2_0000], b[0x4_0100]), (0, 0, 0));
    assert_eq!(m.errors(), 0);
    m.release(w.handle);
}

/// Copies and fills right after compute work (a buffer UAV clear opens the
/// compute encoder), aligned and not, land byte for byte and in order;
/// with `MACBOX_METAL_COPY_IN_COMPUTE=1` they run as kernels in that encoder.
#[test]
fn copies_and_fills_after_compute_land_in_order_byte_for_byte() {
    let Some(m) = bridge("copies_and_fills_after_compute_land_in_order_byte_for_byte") else { return };
    let memory = Memory::new(1 << 20);
    let b = memory.bytes();
    for (i, x) in b.iter_mut().enumerate() {
        *x = (i * 7 + 3) as u8;
    }
    let mut want = b.to_vec();
    let w = m.wrap(memory.at, memory.len).expect("wrap");
    let mut s = Stream::default();
    // Clear 64 words at 0x100 to 0x11223344 (compute).
    s.clear_uav(0, w.handle, 0x100, 64, 0, [0x1122_3344; 4]);
    for i in 0..64 {
        want[0x100 + 4 * i..0x104 + 4 * i].copy_from_slice(&0x1122_3344u32.to_le_bytes());
    }
    s.barrier();
    // Aligned copy of the cleared words, then unaligned copies of odd sizes.
    s.copy((w.handle, 0x100), (w.handle, 0x8000), 256);
    let (src, dst) = (0x100usize, 0x8000usize);
    want.copy_within(src..src + 256, dst);
    s.barrier();
    s.clear_uav(0, w.handle, 0x400, 4, 0, [7; 4]);
    for i in 0..4 {
        want[0x400 + 4 * i..0x404 + 4 * i].copy_from_slice(&7u32.to_le_bytes());
    }
    s.barrier();
    s.copy((w.handle, 0x8003), (w.handle, 0x9005), 1001);
    want.copy_within(0x8003..0x8003 + 1001, 0x9005);
    s.barrier();
    s.clear_uav(0, w.handle, 0x500, 4, 0, [9; 4]);
    for i in 0..4 {
        want[0x500 + 4 * i..0x504 + 4 * i].copy_from_slice(&9u32.to_le_bytes());
    }
    s.barrier();
    s.fill(w.handle, 0xa001, 333, 0xc5);
    want[0xa001..0xa001 + 333].fill(0xc5);
    s.barrier();
    s.clear_uav(0, w.handle, 0x600, 4, 0, [5; 4]);
    for i in 0..4 {
        want[0x600 + 4 * i..0x604 + 4 * i].copy_from_slice(&5u32.to_le_bytes());
    }
    s.barrier();
    s.fill(w.handle, 0xb000, 4096, 0x3c);
    want[0xb000..0xb000 + 4096].fill(0x3c);
    s.barrier();
    // A copy of what the fill wrote: ordered after it by the barrier.
    s.copy((w.handle, 0xb000), (w.handle, 0xc010), 64);
    want.copy_within(0xb000..0xb040, 0xc010);
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), 0);
    let got = memory.bytes();
    if let Some(i) = (0..got.len()).find(|&i| got[i] != want[i]) {
        panic!("byte {i:#x} is {:#x}, not {:#x}", got[i], want[i]);
    }
    m.release(w.handle);
}

/// `K_TIMESTAMP` (`MACBOX_GPU_TIMESTAMPS=gpu`): the library writes each
/// word, before the serial counts as finished, with a host-clock time that
/// follows the work before it and lies within the submission.
#[test]
fn stream_timestamps_are_written_in_order_on_the_host_clock() {
    use std::sync::atomic::{AtomicU64, Ordering};
    let Some(m) = bridge("stream_timestamps_are_written_in_order_on_the_host_clock") else { return };
    let memory = Memory::new(64 << 20);
    let w = m.wrap(memory.at, memory.len).expect("wrap");
    let slots = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
    let before = m.host_ns();
    let mut s = Stream::default();
    s.timestamp(slots[0].as_ptr() as u64);
    for _ in 0..8 {
        s.fill(w.handle, 0, 32 << 20, 0x5a);
        s.barrier();
        s.copy((w.handle, 0), (w.handle, 32 << 20), 32 << 20);
        s.barrier();
    }
    s.timestamp(slots[1].as_ptr() as u64);
    s.timestamp(slots[2].as_ptr() as u64);
    let serial = m.submit(&mut s).expect("submit");
    let until = std::time::Instant::now() + Duration::from_secs(5);
    while m.completed() < serial {
        assert!(std::time::Instant::now() < until, "the GPU did not finish");
        std::thread::yield_now();
    }
    let after = m.host_ns();
    let t: Vec<u64> = slots.iter().map(|a| a.load(Ordering::Acquire)).collect();
    assert!(t.iter().all(|&v| v >= before && v <= after), "{t:?} outside {before}..{after}");
    assert!(t[0] < t[1] && t[1] <= t[2], "{t:?}");
    assert_eq!(m.errors(), 0);
    m.release(w.handle);
}

/// Title memory the write watch guards is read-only when it is wrapped;
/// Metal then maps it read-only for the GPU and drops its stores without
/// an error. The backend's wraps open such pages meanwhile
/// (`memory::wrap_writable`): the GPU's fill lands.
#[test]
fn gpu_writes_land_in_memory_read_only_when_wrapped() {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, VirtualProtect};
    let Some(m) = bridge("gpu_writes_land_in_memory_read_only_when_wrapped") else { return };
    let memory = Memory::new(1 << 16);
    let mut old = 0;
    // SAFETY: ours.
    assert_ne!(unsafe { VirtualProtect(memory.at.cast(), memory.len, PAGE_READONLY, &mut old) }, 0);
    memory::wrap(memory.at as usize, memory.len);
    let place = memory::translate(memory.at as u64, 4096).expect("wrapped");
    let mut s = Stream::default();
    s.fill(place.handle, 0, 4096, 0xab);
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), 0);
    let b = memory.bytes();
    assert!(b[..4096].iter().all(|&x| x == 0xab), "the GPU's fill was dropped: {:x?}", &b[..8]);
    memory::unwrap(memory.at as usize, 0);
    // SAFETY: ours; writable again for its drop.
    unsafe { VirtualProtect(memory.at.cast(), memory.len, old, &mut old) };
}

#[test]
fn the_completion_word_moves_with_no_wait() {
    let Some(m) = bridge("the_completion_word_moves_with_no_wait") else { return };
    let memory = Memory::new(1 << 16);
    let w = m.wrap(memory.at, memory.len).expect("wrap");
    let mut s = Stream::default();
    s.fill(w.handle, 0, 4096, 1);
    let serial = m.submit(&mut s).expect("submit");
    let start = Instant::now();
    while m.completed() < serial {
        assert!(start.elapsed() < Duration::from_secs(5), "the completion word stayed at {}", m.completed());
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(memory.bytes()[4095], 1);
    m.release(w.handle);
}

/// binding-test.hlsl: MacBox's host binding contract (user data at b0,
/// root views in space 1, the space-2 tables, a static sampler, both heaps
/// directly indexed), compiled by the build script's DXC.
#[cfg(macbox_dxc_metal)]
const BINDING: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-binding.dxil"));

/// The pipeline archive across processes: an empty cache gets a shard; a
/// fresh process on that cache finds the pipeline in it; a cache where the
/// shard cannot be put in place reports that and still runs the pipeline.
/// Each phase is this test again in a child process, as the bridge reads its
/// cache once per process.
#[cfg(macbox_dxc_metal)]
#[test]
fn pipeline_archive_shards_are_written_then_hit_and_their_failures_reported() {
    const NAME: &str = "pipeline_archive_shards_are_written_then_hit_and_their_failures_reported";
    if let Ok(phase) = std::env::var(ARCHIVE_PHASE) {
        archive_phase(&phase);
        return;
    }
    let Some(m) = bridge(NAME) else { return };
    match m.compute_pipeline(BINDING) {
        Ok(p) => m.release(p.handle),
        Err(e) if e.contains("MACBOX_MSC_LIB") => {
            println!("SKIPPED {NAME}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    }
    // Outside the source tree (and the Wine prefix inside it), unique per run.
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let root = format!(r"Z:\tmp\macbox-archive-test-{}-{nanos}", std::process::id());
    let (good, blocked) = (format!(r"{root}\good"), format!(r"{root}\blocked"));
    let poisoned = format!(r"{root}\poisoned");
    let grown = format!(r"{root}\grown");
    for dir in [&good, &blocked, &poisoned, &grown] {
        std::fs::create_dir_all(dir).unwrap();
    }
    let exe = std::env::current_exe().unwrap();
    let mut outcome = Ok(());
    for (phase, cache) in [
        ("write", &good),
        ("hit", &good),
        ("blocked", &blocked),
        ("poison", &poisoned),
        ("poison-hit", &poisoned),
        ("grown", &grown),
    ] {
        let mut child = std::process::Command::new(&exe);
        child
            .args(["--exact", &format!("metal::tests::{NAME}"), "--nocapture", "--test-threads=1"])
            .env(ARCHIVE_PHASE, phase)
            .env("MACBOX_METAL_CACHE", cache);
        // In "poison", the first pipeline registered breaks every shard it
        // is in (the bridge reads this file at start).
        let poison = std::path::Path::new(cache).join("macbox-test-archive-poison");
        if phase == "poison" {
            std::fs::write(&poison, "1").unwrap();
        } else if phase == "grown" {
            // Every archive grown one registration at a time fails.
            std::fs::write(&poison, "grown").unwrap();
        } else {
            let _ = std::fs::remove_file(&poison);
        }
        let out = child.output().unwrap();
        let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        if !out.status.success() || !text.contains("1 passed") {
            outcome = Err(format!("phase {phase} failed:\n{text}"));
            break;
        }
    }
    let _ = std::fs::remove_dir_all(&root);
    outcome.unwrap_or_else(|e| panic!("{e}"));
}

#[cfg(macbox_dxc_metal)]
const ARCHIVE_PHASE: &str = "MACBOX_TEST_ARCHIVE_PHASE";

/// One phase of the archive test, in a child process with its own cache.
#[cfg(macbox_dxc_metal)]
fn archive_phase(phase: &str) {
    let draw = || draw_triangle("archive phase", false);
    let m = metal().expect("the child has the bridge");
    let cache = std::env::var("MACBOX_METAL_CACHE").unwrap();
    // The bridge's own folder in the cache (named for the GPU family).
    let folder = std::fs::read_dir(&cache)
        .unwrap()
        .filter_map(Result::ok)
        .map(|e| e.path())
        .find(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("metal-cache-")))
        .expect("the bridge made its cache folder");
    let shard = folder.join("pipelines.metallib");
    let depth_shard = folder.join("pipelines-d-00.metallib");
    let is_shard = |p: &std::path::Path| std::fs::metadata(p).is_ok_and(|md| md.is_file() && md.len() > 0);
    let before = m.archive_stats(false);
    assert_eq!(before.enabled, 1, "{before:?}");
    match phase {
        "write" => {
            assert_eq!(before.shards_loaded, 0, "{before:?}");
            draw();
            // A pipeline without a fragment stage goes into a shard of its own.
            m.release(archive_pipeline(m, None));
            let after = m.archive_stats(true);
            assert!(after.shards_written >= 2, "the shards were not written: {after:?}");
            assert_eq!((after.add_failures, after.save_failures, after.rename_failures), (0, 0, 0), "{after:?}");
            assert!(is_shard(&shard), "no shard at {shard:?}");
            assert!(is_shard(&depth_shard), "no depth-only shard at {depth_shard:?}");
        }
        "hit" => {
            assert_eq!(before.shards_loaded, 2, "{before:?}");
            draw();
            m.release(archive_pipeline(m, None));
            let after = m.archive_stats(true);
            assert!(after.hits >= before.hits + 2, "the pipelines were not found in the shards: {after:?}");
            assert_eq!(after.misses, before.misses, "{after:?}");
            assert_eq!(after.shards_written, 0, "a shard on disk was written again: {after:?}");
        }
        "poison" => {
            assert_eq!(before.shards_loaded, 0, "{before:?}");
            // Two pipelines of one shard: the first breaks it.
            m.release(archive_pipeline(m, Some(15)));
            m.release(archive_pipeline(m, Some(7)));
            let after = m.archive_stats(true);
            assert!(after.save_failures >= 1, "the poisoned shard did not fail: {after:?}");
            assert_eq!((after.offenders, after.rebuilds), (1, 1), "{after:?}");
            assert!(after.shards_written >= 1, "the shard was not rebuilt: {after:?}");
            assert!(is_shard(&shard), "no rebuilt shard at {shard:?}");
            let skip = std::fs::read_to_string(folder.join("pipelines-skip.txt")).unwrap_or_default();
            assert_eq!(skip.lines().count(), 1, "skip list: {skip:?}");
        }
        "grown" => {
            m.release(archive_pipeline(m, Some(15)));
            m.release(archive_pipeline(m, Some(7)));
            let after = m.archive_stats(true);
            // Rewritten from a fresh archive, no pipeline blamed.
            assert!(after.save_failures >= 1, "the grown archive did not fail: {after:?}");
            assert_eq!((after.offenders, after.rebuilds), (0, 1), "{after:?}");
            assert!(after.shards_written >= 1 && is_shard(&shard), "the shard was not rewritten: {after:?}");
        }
        "poison-hit" => {
            assert_eq!(before.shards_loaded, 1, "{before:?}");
            m.release(archive_pipeline(m, Some(15)));
            m.release(archive_pipeline(m, Some(7)));
            let after = m.archive_stats(true);
            // The good pipeline comes from the rebuilt shard; the one that
            // broke it is compiled and stays out of the archive.
            assert_eq!(after.hits, before.hits + 1, "{after:?}");
            assert_eq!(after.misses, before.misses + 1, "{after:?}");
            assert_eq!(after.skipped, 1, "the skip list was not kept: {after:?}");
            assert_eq!((after.shards_written, after.save_failures), (0, 0), "{after:?}");
        }
        "blocked" => {
            // A folder where the shard goes: writing it fails at the rename.
            std::fs::create_dir(&shard).unwrap();
            draw();
            let after = m.archive_stats(true);
            assert_eq!(after.shards_written, 0, "{after:?}");
            assert!(after.rename_failures + after.save_failures > 0, "the failed write went unreported: {after:?}");
            // Rendering goes on after the failure.
            draw();
        }
        _ => panic!("unknown phase {phase}"),
    }
}

/// A render pipeline from draw-test.hlsl's vertex program for the archive
/// test: with `mask`, its pixel program over an RGBA8 target written with
/// that colour mask; without, no fragment stage over a depth target.
#[cfg(macbox_dxc_metal)]
fn archive_pipeline(m: &Metal, mask: Option<u64>) -> Handle {
    use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let layout = RootLayout {
        params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::Pixel }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    };
    let vertex = with_root_signature(DRAW_VS, &layout.for_stage(Visibility::Vertex).serialize()).unwrap();
    let pixel = with_root_signature(DRAW_PS, &layout.for_stage(Visibility::Pixel).serialize()).unwrap();
    const RGBA8_UNORM: u64 = 70;
    const DEPTH32_FLOAT: u64 = 252;
    let mut targets = RenderTargets { samples: 1, topology: 3, ..Default::default() };
    match mask {
        Some(mask) => {
            targets.colors[0] = RGBA8_UNORM;
            targets.blend[0] = blend_word(false, [1, 0, 0], [1, 0, 0], mask);
        }
        None => targets.depth = DEPTH32_FLOAT,
    }
    let fragment = mask.map(|_| pixel.as_slice());
    m.render_pipeline(crate::metal::Program::Vertex(&vertex), fragment, &targets, &[])
        .unwrap_or_else(|e| panic!("archive pipeline ({mask:?}): {e}"))
        .handle
}

/// The converter runtime's heap entry: GPU address, texture view id, metadata.
#[cfg(macbox_dxc_metal)]
#[repr(C)]
#[derive(Clone, Copy)]
struct Entry {
    gpu: u64,
    view: u64,
    metadata: u64,
}

#[cfg(macbox_dxc_metal)]
#[test]
fn the_binding_contract_runs_on_metal_through_the_converter() {
    let name = "the_binding_contract_runs_on_metal_through_the_converter";
    let Some(m) = bridge(name) else { return };
    run_binding(m, BINDING, name);
}

/// The same shader built with no root signature, given one by
/// `gdk_shader::emit::root` (the Metal backend's way): the converter
/// must read it as DXC's.
#[cfg(macbox_dxc_metal)]
#[test]
fn a_root_signature_of_ours_binds_as_dxcs_does() {
    use gdk_shader::emit::root::{Param, ParamKind, RootLayout, RootSampler, Visibility, with_root_signature};
    let name = "a_root_signature_of_ours_binds_as_dxcs_does";
    let Some(m) = bridge(name) else { return };
    let view = |kind, register, space| Param { kind, register, space, visibility: Visibility::All };
    let linear = gdk_shader::emit::StaticSampler {
        filter: 0x15,
        address: [1, 1, 1],
        mip_lod_bias: 0.0,
        max_anisotropy: 16,
        comparison: 4,
        border: 2,
        min_lod: 0.0,
        max_lod: f32::MAX,
    };
    let layout = RootLayout {
        params: vec![
            view(ParamKind::Constants { dwords: 16 }, 0, 0),
            view(ParamKind::Cbv, 3, 1),
            view(ParamKind::Srv, 5, 1),
            view(ParamKind::Uav, 2, 1),
            view(ParamKind::Srv, 0, 2),
            view(ParamKind::Uav, 0, 2),
            view(ParamKind::Srv, 1, 2),
        ],
        samplers: vec![RootSampler { sampler: linear, filter: 0x15, register: 0, space: 0, visibility: Visibility::All }],
        flags: RootLayout::flags_for(true),
    };
    let container = with_root_signature(BARE, &layout.serialize()).expect("container");
    run_binding(m, &container, name);
}

#[cfg(macbox_dxc_metal)]
const BARE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-binding-bare.dxil"));

/// Converts `container` (binding-test.hlsl with a root signature), runs it
/// with every binding filled, and checks every output.
#[cfg(macbox_dxc_metal)]
fn run_binding(m: &Metal, container: &[u8], name: &str) {
    let pipeline = match m.compute_pipeline(container) {
        Ok(p) => p,
        Err(e) if e.contains("MACBOX_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    assert_eq!(pipeline.threads, [64, 1, 1]);
    // A 4x4 texture of 1.5 everywhere: any filter gives 1.5.
    const RGBA32_FLOAT: u64 = 125;
    let texture = m
        .texture(TextureArgs { kind: 2, format: RGBA32_FLOAT, width: 4, height: 4, usage: 1, storage: 0, ..Default::default() })
        .expect("texture");
    let mut texels = [1.5f32; 64];
    m.texture_region(texture.handle, true, (4, 4), texels.as_mut_ptr().cast(), 64);
    let sampler = m
        .sampler(SamplerArgs { min: 1, mag: 1, lod_max: u64::from(f32::MAX.to_bits()), normalized: 1, ..Default::default() })
        .expect("sampler");
    // Heaps and data, each its own wrap (a heap is bound from its start).
    let (heap, samplers, data) = (Memory::new(1 << 16), Memory::new(1 << 16), Memory::new(1 << 20));
    let (wh, ws, wd) = (
        m.wrap(heap.at, heap.len).unwrap(),
        m.wrap(samplers.at, samplers.len).unwrap(),
        m.wrap(data.at, data.len).unwrap(),
    );
    let at = |offset: u64| wd.gpu + offset;
    // SAFETY: both heaps hold well over 8 entries of 24 bytes.
    unsafe {
        let views = heap.at.cast::<Entry>();
        views.add(5).write(Entry { gpu: 0, view: texture.resource_id, metadata: 0 });
        views.add(7).write(Entry { gpu: at(0x2000), view: 0, metadata: 256 });
        samplers.at.cast::<Entry>().add(3).write(Entry { gpu: sampler.resource_id, view: 0, metadata: 0 });
        // The static sampler's table (`descriptor::metal::static_sampler_table`).
        data.at.add(0x9000).cast::<Entry>().write(Entry { gpu: sampler.resource_id, view: 0, metadata: 0 });
    }
    let words = data.words();
    words[0x5000 / 4] = 10;
    words[0x6000 / 4] = 100;
    words[0x7000 / 4] = 1000;
    for i in 0..64 {
        words[0x8000 / 4 + i] = 7 * i as u32;
    }
    // The top-level argument buffer, as the converter's reflection lays it
    // out: 16 user-data dwords, then each root view's GPU address.
    let mut arguments = [0u8; 128];
    for (i, v) in [5u32, 3, 7].iter().enumerate() {
        arguments[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    for (i, offset) in [0x5000u64, 0x6000, 0x3000, 0x8000, 0x4000, 0x7000].iter().enumerate() {
        arguments[64 + i * 8..72 + i * 8].copy_from_slice(&at(*offset).to_le_bytes());
    }
    // Then the static samplers' table: the converter reads the sampler from
    // it wherever it does not make the sampler constant (as on an M1 Max).
    arguments[112..120].copy_from_slice(&at(0x9000).to_le_bytes());
    let mut s = Stream::default();
    s.dispatch(pipeline.handle, pipeline.threads, (wh.handle, ws.handle), &arguments, [1, 1, 1]);
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), 0);
    let base = 3.0f32.to_bits();
    for i in 0..64u32 {
        assert_eq!(words[0x2000 / 4 + i as usize], base + 7 * i + 10 + 100 + 1000, "output {i}");
    }
    assert_eq!(words[0x4000 / 4], 1, "the written-pages bitmap");
    for h in [wh.handle, ws.handle, wd.handle, texture.handle, sampler.handle, pipeline.handle] {
        m.release(h);
    }
}

#[cfg(macbox_dxc_metal)]
const DRAW_VS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-draw-vs.dxil"));
#[cfg(macbox_dxc_metal)]
const DRAW_PS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-draw-ps.dxil"));
#[cfg(macbox_dxc_metal)]
const DRAW_MS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-draw-ms.dxil"));

/// Draws draw-test.hlsl's triangle over a 64x64 RGBA8 target, from its
/// vertex program or (with `mesh`) its mesh program, with each stage given
/// its root signature as the backend gives it, and checks every pixel took
/// the pixel program's colour from its user data.
#[cfg(macbox_dxc_metal)]
fn draw_triangle(name: &str, mesh: bool) {
    use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let Some(m) = bridge(name) else { return };
    // The pipeline's root signature: 4 dwords of user data for the pixel
    // stage; nothing for the first stage.
    let layout = RootLayout {
        params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::Pixel }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    };
    let first_stage = if mesh { Visibility::Mesh } else { Visibility::Vertex };
    let first = with_root_signature(if mesh { DRAW_MS } else { DRAW_VS }, &layout.for_stage(first_stage).serialize()).unwrap();
    let pixel = with_root_signature(DRAW_PS, &layout.for_stage(Visibility::Pixel).serialize()).unwrap();
    const RGBA8_UNORM: u64 = 70;
    let mut targets = RenderTargets { samples: 1, topology: 3, ..Default::default() };
    targets.colors[0] = RGBA8_UNORM;
    targets.blend[0] = blend_word(false, [1, 0, 0], [1, 0, 0], 15);
    let program = if mesh { crate::metal::Program::Mesh(&first) } else { crate::metal::Program::Vertex(&first) };
    let pipeline = match m.render_pipeline(program, Some(&pixel), &targets, &[]) {
        Ok(p) => p,
        Err(e) if e.contains("MACBOX_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    if mesh {
        assert_eq!(pipeline.threads, [1, 1, 1]);
    }
    // Shader read, render target; shared, so the CPU reads it back.
    let target = m
        .texture(TextureArgs { kind: 2, format: RGBA8_UNORM, width: 64, height: 64, usage: 1 | 4, storage: 0, ..Default::default() })
        .expect("target");
    let colour = [0.25f32, 0.5, 0.75, 1.0];
    let arguments: Vec<u8> = colour.iter().flat_map(|c| c.to_le_bytes()).collect();
    let mut s = Stream::default();
    let attachment = stream::Attachment { texture: target.handle, load: 1, ..Default::default() };
    s.pass(&[(attachment, [0.0; 4])], None, None, (64, 64), 1, 1);
    s.render_pipeline(pipeline.handle, 0);
    s.raster(0, 0, 0, [0.0; 3], 0);
    s.viewports(&[[0.0, 0.0, 64.0, 64.0, 0.0, 1.0]]);
    s.scissors(&[[0, 0, 64, 64]]);
    s.args(stream::RenderStage::Fragment, (0, 0), &arguments);
    const TRIANGLE: u64 = 3;
    if mesh {
        s.draw_mesh([1, 1, 1], pipeline.threads);
    } else {
        s.draw(TRIANGLE, 0, 3, 1, 0);
    }
    s.end_pass();
    let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), 0, "a command buffer ended in an error");
    let mut pixels = vec![0u8; 64 * 64 * 4];
    m.texture_region(target.handle, false, (64, 64), pixels.as_mut_ptr(), 256);
    let want = [64u8, 128, 191, 255];
    let wrong = pixels.chunks(4).filter(|p| p.iter().zip(want).any(|(&a, b)| a.abs_diff(b) > 1)).count();
    assert_eq!(wrong, 0, "{wrong} of 4096 pixels are not {want:?}; the first is {:?}", &pixels[..4]);
    for h in [target.handle, pipeline.handle] {
        m.release(h);
    }
}

#[cfg(macbox_dxc_metal)]
#[test]
fn a_vertex_and_pixel_pipeline_draws_with_its_own_root_signatures() {
    draw_triangle("a_vertex_and_pixel_pipeline_draws_with_its_own_root_signatures", false);
}

#[cfg(macbox_dxc_metal)]
#[test]
fn a_mesh_and_pixel_pipeline_draws_with_its_own_root_signatures() {
    draw_triangle("a_mesh_and_pixel_pipeline_draws_with_its_own_root_signatures", true);
}

#[cfg(macbox_dxc_metal)]
const DRAW_DUAL: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-draw-dual.dxil"));

/// Dual-source blending (D3D12's SRC1 factors): the target takes the first
/// source times the second, (0.25, 0.5, 0.75, 1) x 0.5. Metal refuses such
/// a pipeline unless the pixel program writes the second source as target
/// 0's index 1, which the converter does when told to.
#[cfg(macbox_dxc_metal)]
#[test]
fn a_dual_source_blend_reads_the_pixel_programs_second_target() {
    use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let name = "a_dual_source_blend_reads_the_pixel_programs_second_target";
    let Some(m) = bridge(name) else { return };
    let layout = RootLayout {
        params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::Pixel }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    };
    let vertex = with_root_signature(DRAW_VS, &layout.for_stage(Visibility::Vertex).serialize()).unwrap();
    let pixel = with_root_signature(DRAW_DUAL, &layout.for_stage(Visibility::Pixel).serialize()).unwrap();
    const RGBA8_UNORM: u64 = 70;
    // MTLBlendFactorSource1Color and Source1Alpha, zero, add.
    let mut targets = RenderTargets { samples: 1, topology: 3, ..Default::default() };
    targets.colors[0] = RGBA8_UNORM;
    targets.blend[0] = blend_word(true, [15, 0, 0], [17, 0, 0], 15);
    let pipeline = match m.render_pipeline(crate::metal::Program::Vertex(&vertex), Some(&pixel), &targets, &[]) {
        Ok(p) => p,
        Err(e) if e.contains("MACBOX_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    let target = m
        .texture(TextureArgs { kind: 2, format: RGBA8_UNORM, width: 64, height: 64, usage: 1 | 4, storage: 0, ..Default::default() })
        .expect("target");
    let colour = [0.25f32, 0.5, 0.75, 1.0];
    let arguments: Vec<u8> = colour.iter().flat_map(|c| c.to_le_bytes()).collect();
    let mut s = Stream::default();
    let attachment = stream::Attachment { texture: target.handle, load: 1, ..Default::default() };
    s.pass(&[(attachment, [0.0; 4])], None, None, (64, 64), 1, 1);
    s.render_pipeline(pipeline.handle, 0);
    s.raster(0, 0, 0, [0.0; 3], 0);
    s.viewports(&[[0.0, 0.0, 64.0, 64.0, 0.0, 1.0]]);
    s.scissors(&[[0, 0, 64, 64]]);
    s.args(stream::RenderStage::Fragment, (0, 0), &arguments);
    s.draw(3, 0, 3, 1, 0);
    s.end_pass();
    let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), 0, "a command buffer ended in an error");
    let mut pixels = vec![0u8; 64 * 64 * 4];
    m.texture_region(target.handle, false, (64, 64), pixels.as_mut_ptr(), 256);
    let want = [32u8, 64, 96, 128];
    let wrong = pixels.chunks(4).filter(|p| p.iter().zip(want).any(|(&a, b)| a.abs_diff(b) > 1)).count();
    assert_eq!(wrong, 0, "{wrong} of 4096 pixels are not {want:?}; the first is {:?}", &pixels[..4]);
    for h in [target.handle, pipeline.handle] {
        m.release(h);
    }
}

#[cfg(macbox_dxc_metal)]
const DRAW_INPUT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-draw-input.dxil"));

/// An input layout through Metal's vertex fetch: vs_input reads POSITION
/// (two floats) from the title's slot 0, a vertex buffer in title memory
/// with a stride of 12 (the stride comes with the draw's buffers); two
/// triangles cover the target's left half, every pixel checked.
#[cfg(macbox_dxc_metal)]
#[test]
fn an_input_layout_reads_vertex_buffers_through_metals_vertex_fetch() {
    use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let name = "an_input_layout_reads_vertex_buffers_through_metals_vertex_fetch";
    let Some(m) = bridge(name) else { return };
    let layout = RootLayout {
        params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::Pixel }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    };
    let vertex = with_root_signature(DRAW_INPUT, &layout.for_stage(Visibility::Vertex).serialize()).unwrap();
    let pixel = with_root_signature(DRAW_PS, &layout.for_stage(Visibility::Pixel).serialize()).unwrap();
    const RGBA8_UNORM: u64 = 70;
    let mut targets = RenderTargets { samples: 1, topology: 3, ..Default::default() };
    targets.colors[0] = RGBA8_UNORM;
    targets.blend[0] = blend_word(false, [1, 0, 0], [1, 0, 0], 15);
    let mut position = VertexInput { format: 29, ..Default::default() };
    position.name[..9].copy_from_slice(b"position0");
    let pipeline = match m.render_pipeline(crate::metal::Program::Vertex(&vertex), Some(&pixel), &targets, &[position]) {
        Ok(p) => p,
        Err(e) if e.contains("MACBOX_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    let memory = Memory::new(1 << 16);
    let w = m.wrap(memory.at, memory.len).expect("wrap");
    // The left half, x in [-1, 0]: two triangles, 12 bytes a vertex.
    let corners = [[-1.0f32, 1.0], [0.0, 1.0], [-1.0, -1.0], [0.0, 1.0], [0.0, -1.0], [-1.0, -1.0]];
    for (i, c) in corners.iter().enumerate() {
        memory.bytes()[i * 12..i * 12 + 4].copy_from_slice(&c[0].to_le_bytes());
        memory.bytes()[i * 12 + 4..i * 12 + 8].copy_from_slice(&c[1].to_le_bytes());
    }
    let target = m
        .texture(TextureArgs { kind: 2, format: RGBA8_UNORM, width: 64, height: 64, usage: 1 | 4, storage: 0, ..Default::default() })
        .expect("target");
    let colour = [0.25f32, 0.5, 0.75, 1.0];
    let arguments: Vec<u8> = colour.iter().flat_map(|c| c.to_le_bytes()).collect();
    let mut s = Stream::default();
    let attachment = stream::Attachment { texture: target.handle, load: 1, ..Default::default() };
    s.pass(&[(attachment, [0.0; 4])], None, None, (64, 64), 1, 1);
    s.render_pipeline(pipeline.handle, 0);
    s.raster(0, 0, 0, [0.0; 3], 0);
    s.viewports(&[[0.0, 0.0, 64.0, 64.0, 0.0, 1.0]]);
    s.scissors(&[[0, 0, 64, 64]]);
    s.args(stream::RenderStage::Fragment, (0, 0), &arguments);
    s.vertex_buffers(&[(0, w.handle, 0, 12)]);
    s.draw(3, 0, 6, 1, 0);
    s.end_pass();
    let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), 0, "a command buffer ended in an error");
    let mut pixels = vec![0u8; 64 * 64 * 4];
    m.texture_region(target.handle, false, (64, 64), pixels.as_mut_ptr(), 256);
    let want = [64u8, 128, 191, 255];
    let wrong = pixels
        .chunks(4)
        .enumerate()
        .filter(|(i, p)| {
            let expected = if i % 64 < 32 { want } else { [0; 4] };
            p.iter().zip(expected).any(|(&a, b)| a.abs_diff(b) > 1)
        })
        .count();
    assert_eq!(wrong, 0, "{wrong} of 4096 pixels wrong");
    m.release(target.handle);
    m.release(w.handle);
    m.release(pipeline.handle);
}

#[cfg(macbox_dxc_metal)]
const DRAW_RECT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-draw-rect.dxil"));

/// Rectangle lists as the backend draws them: draw-test.hlsl's vs_rect with
/// the geometry shader the D3D12 path makes for it (`rectangle_gs`), through
/// the converter's geometry emulation. 16 rectangles with their right angle
/// at each corner in turn, drawn as 2 instances of 8; then 8 of them picked
/// by 16-bit indices from the second half of a 16-rectangle draw. Every
/// pixel is checked: the rectangles' in the pixel program's colour, the
/// rest clear.
#[cfg(macbox_dxc_metal)]
#[test]
fn rectangle_lists_draw_through_the_geometry_emulation() {
    use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let name = "rectangle_lists_draw_through_the_geometry_emulation";
    let Some(m) = bridge(name) else { return };
    let layout = RootLayout {
        params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::Pixel }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    };
    let vertex = with_root_signature(DRAW_RECT, &layout.for_stage(Visibility::Vertex).serialize()).unwrap();
    let geometry = gdk_shader::emit::rectangle_gs(&vertex).expect("the rectangle geometry shader");
    let pixel = with_root_signature(DRAW_PS, &layout.for_stage(Visibility::Pixel).serialize()).unwrap();
    const RGBA8_UNORM: u64 = 70;
    let mut targets = RenderTargets { samples: 1, topology: 3, ..Default::default() };
    targets.colors[0] = RGBA8_UNORM;
    targets.blend[0] = blend_word(false, [1, 0, 0], [1, 0, 0], 15);
    let program = crate::metal::Program::Geometry { vertex: &vertex, geometry: &geometry };
    let pipeline = match m.render_pipeline(program, Some(&pixel), &targets, &[]) {
        Ok(p) => p,
        Err(e) if e.contains("MACBOX_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    let [vertices, prims, instances] = pipeline.threads;
    assert!(vertices >= 3 && vertices % 3 == 0 && prims > 0 && instances == 1, "sizes {:?}", pipeline.threads);
    // The indices: rectangles 8 to 15, as a 16-bit index buffer in title
    // memory (wrapped, as the recorder finds it).
    let memory = Memory::new(64 << 10);
    for (i, v) in memory.bytes().chunks_mut(2).take(24).enumerate() {
        v.copy_from_slice(&(24 + i as u16).to_le_bytes());
    }
    let wrapped = m.wrap(memory.at, memory.len).expect("wrap the indices");
    let colour = [0.25f32, 0.5, 0.75, 1.0];
    let arguments: Vec<u8> = colour.iter().flat_map(|c| c.to_le_bytes()).collect();
    for indexed in [false, true] {
        let target = m
            .texture(TextureArgs { kind: 2, format: RGBA8_UNORM, width: 64, height: 64, usage: 1 | 4, storage: 0, ..Default::default() })
            .expect("target");
        let mut s = Stream::default();
        let attachment = stream::Attachment { texture: target.handle, load: 1, ..Default::default() };
        s.pass(&[(attachment, [0.0; 4])], None, None, (64, 64), 1, 1);
        s.render_pipeline(pipeline.handle, 0);
        s.raster(0, 0, 0, [0.0; 3], 0);
        s.viewports(&[[0.0, 0.0, 64.0, 64.0, 0.0, 1.0]]);
        s.scissors(&[[0, 0, 64, 64]]);
        s.args(stream::RenderStage::Object, (0, 0), &[]);
        s.args(stream::RenderStage::Fragment, (0, 0), &arguments);
        if indexed {
            let at = stream::GeometryIndices { wide: false, address: wrapped.gpu };
            s.draw_geometry(pipeline.threads, Some(at), 24, 1, 0, 0, 0);
        } else {
            s.draw_geometry(pipeline.threads, None, 24, 2, 0, 0, 0);
        }
        s.end_pass();
        let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");
        let mut pixels = vec![0u8; 64 * 64 * 4];
        m.texture_region(target.handle, false, (64, 64), pixels.as_mut_ptr(), 256);
        let want = [64u8, 128, 191, 255];
        let first = if indexed { 8 } else { 0 };
        let mut wrong = Vec::new();
        for (i, p) in pixels.chunks(4).enumerate() {
            // Row 0 is clip space's top (y = 1).
            let (x, y) = (i % 64, 63 - i / 64);
            let r = y / 16 * 4 + x / 16;
            let inside = (first..16).contains(&r) && (4..12).contains(&(x % 16)) && (4..12).contains(&(y % 16));
            let expected = if inside { want } else { [0; 4] };
            if p.iter().zip(expected).any(|(&a, b)| a.abs_diff(b) > 1) {
                wrong.push((x, y));
            }
        }
        assert!(wrong.is_empty(), "indexed {indexed}: {} pixels wrong, the first at {:?}", wrong.len(), wrong.first());
        m.release(target.handle);
    }
    for h in [wrapped.handle, pipeline.handle] {
        m.release(h);
    }
}

#[cfg(macbox_dxc_metal)]
const PAGES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-pages.dxil"));

/// Title memory at computed addresses, through the page table and pairs a
/// view heap's twin keeps (`super::pages`) for wraps made as the backend
/// makes them (`super::memory`), named where title buffers cover them:
/// pages-test.hlsl reads 64 dwords across a page boundary of a wrap the
/// table named when it was made, and writes each plus one into a wrap made
/// after it; reads of memory never wrapped, of a wrap no buffer covers, and
/// of a wrap gone, miss (and read the null view, which must not fault),
/// and writes there are dropped.
#[cfg(macbox_dxc_metal)]
#[test]
fn title_memory_is_read_and_written_through_the_page_table() {
    use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let name = "title_memory_is_read_and_written_through_the_page_table";
    let Some(m) = bridge(name) else { return };
    let layout = RootLayout {
        params: vec![
            Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::All },
            Param { kind: ParamKind::Srv, register: 0, space: 2, visibility: Visibility::All },
        ],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(true),
    };
    let container = with_root_signature(PAGES, &layout.serialize()).expect("container");
    let pipeline = match m.compute_pipeline(&container) {
        Ok(p) => p,
        Err(e) if e.contains("MACBOX_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    let (read, written, never) = (Memory::new(1 << 20), Memory::new(1 << 16), Memory::new(1 << 16));
    let uncovered = Memory::new(1 << 16);
    for (k, w) in read.words().iter_mut().enumerate() {
        *w = 1000 + k as u32;
    }
    uncovered.words().fill(77);
    // Title buffers over `read` and `written`; none over `uncovered`.
    for m in [&read, &written] {
        pages::name_buffer(m.at as u64, m.len as u64);
    }
    memory::wrap(read.at as usize, read.len);
    memory::wrap(uncovered.at as usize, uncovered.len);
    let heap = crate::descriptor::metal::MetalHeap::new(false, 8).expect("a view heap twin");
    let (table, _) = heap.memory().expect("the twin's page table");
    memory::wrap(written.at as usize, written.len);
    let run = |from: u64, to: u64| {
        let mut arguments = Vec::new();
        for v in [from as u32, (from >> 32) as u32, to as u32, (to >> 32) as u32] {
            arguments.extend(v.to_le_bytes());
        }
        arguments.extend(table.to_le_bytes());
        let mut s = Stream::default();
        s.dispatch(pipeline.handle, pipeline.threads, (heap.handle(), 0), &arguments, [1, 1, 1]);
        let serial = m.submit(&mut s).expect("submit");
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");
    };
    // Across the first page boundary of `read`.
    let from = read.at as u64 + 0x1_0000 - 0x80;
    run(from, written.at as u64);
    for (i, &w) in written.words()[..64].iter().enumerate() {
        assert_eq!(w, 1000 + (0x1_0000 - 0x80) / 4 + i as u32 + 1, "dword {i} read through the table");
    }
    run(never.at as u64, written.at as u64 + 0x100);
    let out = &written.words()[0x40..0x80];
    assert!(out.iter().all(|&w| w == 0xdead), "memory never wrapped misses: {:x?}", &out[..8]);
    // Wrapped, but no buffer covers it: reads miss, writes are dropped.
    run(uncovered.at as u64, written.at as u64 + 0x300);
    let out = &written.words()[0xc0..0x100];
    assert!(out.iter().all(|&w| w == 0xdead), "memory no buffer covers misses: {:x?}", &out[..8]);
    run(from, uncovered.at as u64);
    assert!(uncovered.words()[..64].iter().all(|&w| w == 77), "no write lands where no buffer covers");
    memory::unwrap(read.at as usize, 0);
    run(from, written.at as u64 + 0x200);
    let out = &written.words()[0x80..0xc0];
    assert!(out.iter().all(|&w| w == 0xdead), "a wrap gone misses: {:x?}", &out[..8]);
    memory::unwrap(written.at as usize, 0);
    memory::unwrap(uncovered.at as usize, 0);
    for m in [&read, &written] {
        pages::buffer_released(m.at as u64, m.len as u64);
    }
    drop(heap);
    m.release(pipeline.handle);
}

#[cfg(macbox_dxc_metal)]
const COUNT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-count.dxil"));

/// Indirect dispatches clamped on the GPU as the D3D12 path clamps them:
/// records 16 bytes apart in title memory, {3, 1, 1}, {70000, 70000, 1}
/// (past 2^20 groups: runs empty), {2, 2, 1}, {5, 1, 1}; with a count of 3
/// the last never runs. A separate pass checks the wide-dispatch limit.
/// count-test.hlsl counts the groups that ran.
#[cfg(macbox_dxc_metal)]
#[test]
fn indirect_dispatches_run_their_clamped_records_up_to_the_count() {
    use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let name = "indirect_dispatches_run_their_clamped_records_up_to_the_count";
    let Some(m) = bridge(name) else { return };
    let layout = RootLayout {
        params: vec![Param { kind: ParamKind::Uav, register: 0, space: 0, visibility: Visibility::All }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    };
    let container = with_root_signature(COUNT, &layout.serialize()).expect("container");
    let pipeline = match m.compute_pipeline(&container) {
        Ok(p) => p,
        Err(e) if e.contains("MACBOX_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    let memory = Memory::new(1 << 16);
    let w = m.wrap(memory.at, memory.len).expect("wrap");
    let words = memory.words();
    for (i, r) in [[3u32, 1, 1], [70000, 70000, 1], [2, 2, 1], [5, 1, 1]].iter().enumerate() {
        words[i * 4..i * 4 + 3].copy_from_slice(r);
    }
    let run = |count: Option<u32>, widest: u32| -> u32 {
        let words = memory.words();
        words[0x100 / 4] = count.unwrap_or(0);
        words[0x200 / 4] = 0;
        let counter = (w.gpu + 0x200).to_le_bytes();
        let mut s = Stream::default();
        let what = stream::Indirect::Dispatch { pipeline: pipeline.handle, threads: pipeline.threads, heaps: (0, 0), arguments: &counter };
        s.indirect(what, (w.handle, 0), 16, 4, count.map(|_| (w.handle, 0x100)), widest);
        let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");
        memory.words()[0x200 / 4]
    };
    const WIDE: u32 = 1 << 20;
    const NARROW: u32 = 65_535;
    assert_eq!(run(Some(3), WIDE), 3 + 4, "the first three records, the second run empty");
    assert_eq!(run(None, WIDE), 3 + 4 + 5, "all four");
    assert_eq!(run(Some(0), WIDE), 0, "a count of 0 runs none");

    memory.words()[0] = NARROW + 1;
    assert_eq!(run(Some(1), WIDE), NARROW + 1, "wide mode runs every group");
    assert_eq!(run(Some(1), NARROW), NARROW, "narrow mode clamps the same record");
    memory.words()[0] = WIDE + 1;
    assert_eq!(run(Some(1), WIDE), NARROW, "a record past the wide limit falls back to the narrow cap");
    m.release(w.handle);
    m.release(pipeline.handle);
}

/// Indirect draws, clamped before their render pass: records of
/// draw-test.hlsl's triangle blended additively, so the target shows how
/// many ran: 2 of 4 by their count, then 3 indexed ones of 4.
#[cfg(macbox_dxc_metal)]
#[test]
fn indirect_draws_run_their_records_up_to_the_count() {
    use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let name = "indirect_draws_run_their_records_up_to_the_count";
    let Some(m) = bridge(name) else { return };
    let layout = RootLayout {
        params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::Pixel }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    };
    let vertex = with_root_signature(DRAW_VS, &layout.for_stage(Visibility::Vertex).serialize()).unwrap();
    let pixel = with_root_signature(DRAW_PS, &layout.for_stage(Visibility::Pixel).serialize()).unwrap();
    const RGBA8_UNORM: u64 = 70;
    let mut targets = RenderTargets { samples: 1, topology: 3, ..Default::default() };
    targets.colors[0] = RGBA8_UNORM;
    // One, one, add: each draw adds the colour.
    targets.blend[0] = blend_word(true, [1, 1, 0], [1, 1, 0], 15);
    let pipeline = match m.render_pipeline(crate::metal::Program::Vertex(&vertex), Some(&pixel), &targets, &[]) {
        Ok(p) => p,
        Err(e) if e.contains("MACBOX_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    let memory = Memory::new(1 << 16);
    let w = m.wrap(memory.at, memory.len).expect("wrap");
    let words = memory.words();
    for i in 0..4 {
        // Draws 16 bytes apart; indexed draws 20 bytes apart from 0x100.
        words[i * 4..i * 4 + 4].copy_from_slice(&[3, 1, 0, 0]);
        words[0x100 / 4 + i * 5..0x100 / 4 + i * 5 + 5].copy_from_slice(&[3, 1, 0, 0, 0]);
    }
    words[0x300 / 4] = 2;
    words[0x304 / 4] = 3;
    // The indices, 16-bit, at 0x400.
    memory.bytes()[0x400..0x406].copy_from_slice(&[0, 0, 1, 0, 2, 0]);
    let colour = [0.125f32, 0.25, 0.0625, 0.25];
    let arguments: Vec<u8> = colour.iter().flat_map(|c| c.to_le_bytes()).collect();
    for (indexed, want) in [(false, [64u8, 128, 32, 128]), (true, [96, 191, 48, 191])] {
        let target = m
            .texture(TextureArgs { kind: 2, format: RGBA8_UNORM, width: 64, height: 64, usage: 1 | 4, storage: 0, ..Default::default() })
            .expect("target");
        let mut s = Stream::default();
        let attachment = stream::Attachment { texture: target.handle, load: 1, ..Default::default() };
        s.pass(&[(attachment, [0.0; 4])], None, None, (64, 64), 1, 1);
        s.render_pipeline(pipeline.handle, 0);
        s.raster(0, 0, 0, [0.0; 3], 0);
        s.viewports(&[[0.0, 0.0, 64.0, 64.0, 0.0, 1.0]]);
        s.scissors(&[[0, 0, 64, 64]]);
        s.args(stream::RenderStage::Fragment, (0, 0), &arguments);
        const TRIANGLE: u64 = 3;
        if indexed {
            let what = stream::Indirect::Indexed { primitive: TRIANGLE, wide: false, index: (w.handle, 0x400) };
            s.indirect(what, (w.handle, 0x100), 20, 4, Some((w.handle, 0x304)), 1 << 20);
        } else {
            s.indirect(stream::Indirect::Draw { primitive: TRIANGLE }, (w.handle, 0), 16, 4, Some((w.handle, 0x300)), 1 << 20);
        }
        s.end_pass();
        let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");
        let mut pixels = vec![0u8; 64 * 64 * 4];
        m.texture_region(target.handle, false, (64, 64), pixels.as_mut_ptr(), 256);
        let wrong = pixels.chunks(4).filter(|p| p.iter().zip(want).any(|(&a, b)| a.abs_diff(b) > 1)).count();
        assert_eq!(wrong, 0, "indexed {indexed}: {wrong} of 4096 pixels are not {want:?}; the first is {:?}", &pixels[..4]);
        m.release(target.handle);
    }
    m.release(w.handle);
    m.release(pipeline.handle);
}

/// The title's GPU heaps are physical pages the runtime maps one 64 KiB
/// view of a section at a time into a placeholder (`xmem::map`). Whether
/// Metal takes one wrap over two such views side by side, and the GPU reads
/// both through it: if so, a run of mapped pages can be one GPU range.
#[test]
fn two_adjacent_mapped_views_are_one_wrap() {
    use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE_PLACEHOLDER, MEMORY_MAPPED_VIEW_ADDRESS,
        MapViewOfFile3, PAGE_NOACCESS, SEC_COMMIT, UnmapViewOfFile2, VirtualAlloc2,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let Some(m) = bridge("two_adjacent_mapped_views_are_one_wrap") else { return };
    const PAGE: usize = 64 << 10;
    // SAFETY: a section, a placeholder split in two, a view in each half;
    // all ours.
    let (section, base) = unsafe {
        let section = CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE | SEC_COMMIT, 0, (2 * PAGE) as u32, std::ptr::null());
        assert!(!section.is_null());
        let base = VirtualAlloc2(GetCurrentProcess(), std::ptr::null(), 2 * PAGE, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, std::ptr::null_mut(), 0);
        assert!(!base.is_null());
        VirtualFree(base, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
        for k in 0..2 {
            let view = MapViewOfFile3(section, GetCurrentProcess(), base.cast::<u8>().add(k * PAGE).cast(), (k * PAGE) as u64, PAGE, MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, std::ptr::null_mut(), 0);
            assert_eq!(view.Value, base.cast::<u8>().add(k * PAGE).cast(), "view {k}");
        }
        (section, base.cast::<u8>())
    };
    // SAFETY: both views, mapped read-write.
    let words = unsafe { std::slice::from_raw_parts_mut(base.cast::<u32>(), 2 * PAGE / 4) };
    for (i, w) in words.iter_mut().enumerate() {
        *w = i as u32 ^ 0x5a5a_0000;
    }
    let one = m.wrap(base, 2 * PAGE);
    println!("one wrap over two mapped views: {}", if one.is_some() { "taken" } else { "refused" });
    if let Some(w) = one {
        // The GPU copies the last 4 KiB of each view into memory of ours.
        let out = Memory::new(PAGE);
        let o = m.wrap(out.at, out.len).expect("wrap the output");
        let mut s = Stream::default();
        s.copy((w.handle, (PAGE - 4096) as u64), (o.handle, 0), 4096);
        s.copy((w.handle, (2 * PAGE - 4096) as u64), (o.handle, 4096), 4096);
        let serial = m.submit(&mut s).expect("submit");
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial);
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");
        let got = out.words();
        let first = (PAGE - 4096) / 4;
        let second = (2 * PAGE - 4096) / 4;
        assert!((0..1024).all(|i| got[i] == words[first + i]), "the first view through the wrap");
        assert!((0..1024).all(|i| got[1024 + i] == words[second + i]), "the second view through the wrap");
        m.release(o.handle);
        m.release(w.handle);
    }
    // As the backend wraps them, a wrap per view; a range across both
    // takes a span over the two.
    for k in 0..2 {
        // SAFETY: inside our two views.
        memory::wrap(unsafe { base.add(k * PAGE) } as usize, PAGE);
    }
    let across = memory::translate(base as u64 + PAGE as u64 - 64, 128).expect("a span");
    assert!(across.left >= PAGE + 64, "the span holds both views: {} bytes left", across.left);
    memory::unwrap(base as usize, 2 * PAGE);
    // SAFETY: our views and placeholder, no longer used.
    unsafe {
        for k in 0..2 {
            UnmapViewOfFile2(GetCurrentProcess(), MEMORY_MAPPED_VIEW_ADDRESS { Value: base.add(k * PAGE).cast() }, MEM_PRESERVE_PLACEHOLDER);
        }
        VirtualFree(base.cast(), 0, MEM_RELEASE);
        windows_sys::Win32::Foundation::CloseHandle(section);
    }
    assert!(one.is_some(), "Metal refused one wrap over two adjacent mapped views");
}

/// As [`two_adjacent_mapped_views_are_one_wrap`], with the views mapping
/// the section's pages out of order (page 1, then page 0), as the title
/// maps physical pages: one wrap over both must read each view's own page.
#[test]
fn a_wrap_over_views_of_pages_out_of_order_reads_each_page() {
    use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE_PLACEHOLDER, MEMORY_MAPPED_VIEW_ADDRESS,
        MapViewOfFile3, PAGE_NOACCESS, SEC_COMMIT, UnmapViewOfFile2, VirtualAlloc2,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let Some(m) = bridge("a_wrap_over_views_of_pages_out_of_order_reads_each_page") else { return };
    const PAGE: usize = 64 << 10;
    // SAFETY: a section of two pages; a placeholder split in two; view k
    // shows section page 1 - k.
    let (section, base) = unsafe {
        let section = CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE | SEC_COMMIT, 0, (2 * PAGE) as u32, std::ptr::null());
        assert!(!section.is_null());
        let base = VirtualAlloc2(GetCurrentProcess(), std::ptr::null(), 2 * PAGE, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, std::ptr::null_mut(), 0);
        assert!(!base.is_null());
        VirtualFree(base, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
        for k in 0..2 {
            let view = MapViewOfFile3(section, GetCurrentProcess(), base.cast::<u8>().add(k * PAGE).cast(), ((1 - k) * PAGE) as u64, PAGE, MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, std::ptr::null_mut(), 0);
            assert_eq!(view.Value, base.cast::<u8>().add(k * PAGE).cast(), "view {k}");
        }
        (section, base.cast::<u8>())
    };
    // SAFETY: both views, mapped read-write: view 0 holds 0xa..., view 1 0xb....
    let words = unsafe { std::slice::from_raw_parts_mut(base.cast::<u32>(), 2 * PAGE / 4) };
    for (i, w) in words.iter_mut().enumerate() {
        *w = if i < PAGE / 4 { 0xa000_0000 } else { 0xb000_0000 } | i as u32;
    }
    let w = m.wrap(base, 2 * PAGE).expect("one wrap over both views");
    let out = Memory::new(PAGE);
    let o = m.wrap(out.at, out.len).expect("wrap the output");
    let mut s = Stream::default();
    s.copy((w.handle, 0), (o.handle, 0), 4096);
    s.copy((w.handle, PAGE as u64), (o.handle, 4096), 4096);
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial);
    assert_eq!(m.errors(), 0);
    let got = out.words();
    let (first, second) = (got[0], got[1024]);
    m.release(o.handle);
    m.release(w.handle);
    // SAFETY: our views and placeholder, no longer used.
    unsafe {
        for k in 0..2 {
            UnmapViewOfFile2(GetCurrentProcess(), MEMORY_MAPPED_VIEW_ADDRESS { Value: base.add(k * PAGE).cast() }, MEM_PRESERVE_PLACEHOLDER);
        }
        VirtualFree(base.cast(), 0, MEM_RELEASE);
        windows_sys::Win32::Foundation::CloseHandle(section);
    }
    println!("first view read {first:#x}, second view read {second:#x}");
    assert_eq!(first, 0xa000_0000, "the first view's page through the wrap");
    assert_eq!(second, 0xb000_0000 | (PAGE / 4) as u32, "the second view's page through the wrap");
}

/// Title memory is reserved in large blocks and committed in parts. Metal
/// refuses a no-copy wrap over a reservation only partly committed (Wine
/// maps the rest with no access), which is why `memory` wraps each commit
/// on its own. If this starts to pass a wrap, whole reservations could be
/// wrapped instead.
#[test]
fn a_partly_committed_reservation_cannot_be_wrapped() {
    let Some(m) = bridge("a_partly_committed_reservation_cannot_be_wrapped") else { return };
    const LEN: usize = 4 << 20;
    // SAFETY: a fresh reservation of our own; its first MiB committed.
    let base = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE, PAGE_READWRITE) }.cast::<u8>();
    assert!(!base.is_null());
    // SAFETY: inside our reservation.
    assert!(!unsafe { VirtualAlloc(base.cast(), 1 << 20, MEM_COMMIT, PAGE_READWRITE) }.is_null());
    let wrapped = m.wrap(base, LEN);
    if let Some(w) = wrapped {
        m.release(w.handle);
    }
    // The committed part alone can be wrapped.
    let part = m.wrap(base, 1 << 20).expect("the committed MiB");
    m.release(part.handle);
    // SAFETY: our reservation, no longer used.
    unsafe { VirtualFree(base.cast(), 0, MEM_RELEASE) };
    assert!(wrapped.is_none(), "Metal now wraps a partly committed reservation: whole reservations can be wrapped");
}

/// A title texture the title wrote itself is detiled into staging memory
/// and copied into its Metal texture; it is uploaded again only after its
/// memory changes, and at most once a frame.
#[test]
fn a_title_written_texture_is_uploaded_once_and_again_when_it_changes() {
    let Some(m) = bridge("a_title_written_texture_is_uploaded_once_and_again_when_it_changes") else { return };
    const RGBA8_UNORM: u32 = 28;
    let resource = crate::resource::test_texture(64, 64, RGBA8_UNORM, 1);
    let (memory, _) = crate::resource::texture_memory(resource).expect("title memory");
    // SAFETY: the texture's 64 x 64 x 4 bytes, linear.
    let texels = unsafe { std::slice::from_raw_parts_mut(memory.cast_mut(), 64 * 64 * 4) };
    for (i, b) in texels.iter_mut().enumerate() {
        *b = (i * 7 % 251) as u8;
    }
    let t = texture::texture(resource).expect("Metal texture");
    assert!(!t.target);
    let read_back = |t: &texture::MetalTexture, frame: u64| -> (bool, Vec<u8>) {
        let out = Memory::new(1 << 16);
        let w = m.wrap(out.at, out.len).unwrap();
        let mut s = Stream::default();
        let staging = t.refresh(frame, &mut s);
        s.download(t.handle, 0, 0, [0; 3], [64, 64, 1], w.handle, 0, 256, 256 * 64);
        let serial = m.submit(&mut s).expect("submit");
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial);
        drop(staging);
        let bytes = out.bytes()[..64 * 64 * 4].to_vec();
        m.release(w.handle);
        (s.commands() > 1, bytes)
    };
    let (uploaded, bytes) = read_back(&t, 1);
    assert!(uploaded, "the first use uploads");
    assert_eq!(bytes, texels.to_vec(), "the Metal texture holds the title's texels");
    assert_eq!(m.errors(), 0);
    let (again, _) = read_back(&t, 1);
    assert!(!again, "once a frame");
    let (unchanged, _) = read_back(&t, 2);
    assert!(!unchanged, "not again while the memory is the same");
    texels[256] ^= 0xff;
    let (changed, bytes) = read_back(&t, 3);
    assert!(changed, "again once the memory changed");
    assert_eq!(bytes, texels.to_vec());
}

/// Wine implements `MEM_WRITE_WATCH` by mapping untouched pages Mach
/// `VM_PROT_READ` even though `VirtualQuery` reports `PAGE_READWRITE`.
/// Wrapping them without lifting Mach `VM_PROT_WRITE` faults on GPU stores;
/// `m.wrap` must open them so untouched write-watch pages accept GPU writes.
#[test]
fn wrap_opens_write_watch_pages_for_gpu_writes() {
    let Some(m) = bridge("wrap_opens_write_watch_pages_for_gpu_writes") else { return };
    const MEM_WRITE_WATCH: u32 = 0x0020_0000;
    const LEN: usize = 4 << 16;
    // SAFETY: fresh untouched write-watch allocation we own and release below.
    let base = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) }.cast::<u8>();
    assert!(!base.is_null());
    // Do NOT touch `base` from the CPU before wrapping!
    let w = m.wrap(base, LEN).expect("wrap write-watch allocation");
    let errors_before = m.errors();
    let mut s = Stream::default();
    s.fill(w.handle, 2 << 16, 1 << 16, 0x5a);
    let serial = m.submit(&mut s).expect("submit fill");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), errors_before, "GPU write to untouched write-watch page must not error");
    // SAFETY: GPU finished writing page 2.
    let written = unsafe { std::slice::from_raw_parts(base.add(2 << 16), 1 << 16) };
    assert!(written.iter().all(|&b| b == 0x5a), "expected 0x5a across filled page, got {:?}", &written[..8]);
    m.release(w.handle);
    // SAFETY: ours, no longer used.
    unsafe { VirtualFree(base.cast(), 0, MEM_RELEASE) };
}

#[test]
fn spatial_upscale_interpolates_the_active_input_region() {
    let Some(m) = bridge("spatial_upscale_interpolates_the_active_input_region") else { return };
    // The third source pixel is padding. It must never reach the output.
    let texture = |width, usage| m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::RGBA8_UNORM, width, height: 1, usage, storage: 0,
        ..Default::default()
    }).expect("RGBA8 texture");
    let src = texture(3, 1);
    let dst = texture(4, 2);
    let mut pixels = [0, 0, 0, 255, 255, 0, 0, 255, 0, 255, 0, 255];
    m.texture_region(src.handle, true, (3, 1), pixels.as_mut_ptr(), 12);
    let mut commands = Stream::default();
    commands.spatial_upscale(src.handle, dst.handle, [2, 1], [4, 1]);
    let serial = m.submit(&mut commands).expect("submit spatial upscale");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial);
    let mut output = [0; 16];
    m.texture_region(dst.handle, false, (4, 1), output.as_mut_ptr(), 16);
    for (p, red) in output.chunks_exact(4).zip([0u8, 64, 191, 255]) {
        assert!(p[0].abs_diff(red) <= 1 && p[1..] == [0, 0, 255], "{p:?}");
    }
}

#[test]
fn spatial_upscale_packs_rgb9e5_destinations_backed_by_r32_uint() {
    let Some(m) = bridge("spatial_upscale_packs_rgb9e5_destinations_backed_by_r32_uint") else { return };
    let src = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::RGBA16_FLOAT, width: 2, height: 1, usage: 1, storage: 0,
        ..Default::default()
    }).expect("RGBA16F texture");
    let dst = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::R32_UINT, width: 4, height: 1, usage: 2 | 16, storage: 0,
        ..Default::default()
    }).expect("R32_UINT texture");
    // Half-precision (0.0, 0.0, 0.0, 1.0) and (2.0, 1.0, 0.5, 1.0).
    let mut pixels: [u16; 8] = [0x0000, 0x0000, 0x0000, 0x3c00, 0x4000, 0x3c00, 0x3800, 0x3c00];
    m.texture_region(src.handle, true, (2, 1), pixels.as_mut_ptr().cast(), 16);
    let mut commands = Stream::default();
    commands.spatial_upscale(src.handle, dst.handle, [2, 1], [4, 1]);
    let serial = m.submit(&mut commands).expect("submit rgb9e5 spatial upscale");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial);
    let mut packed = [0u32; 4];
    m.texture_region(dst.handle, false, (4, 1), packed.as_mut_ptr().cast(), 16);
    let unpack = |w: u32| -> [f32; 3] {
        let scale = f32::exp2(((w >> 27) as i32 - 24) as f32);
        [(w & 0x1ff) as f32 * scale, ((w >> 9) & 0x1ff) as f32 * scale, ((w >> 18) & 0x1ff) as f32 * scale]
    };
    let expected = [[0.0, 0.0, 0.0], [0.5, 0.25, 0.125], [1.5, 0.75, 0.375], [2.0, 1.0, 0.5]];
    for (w, want) in packed.into_iter().zip(expected) {
        let got = unpack(w);
        for c in 0..3 {
            assert!((got[c] - want[c]).abs() < 0.02, "got {got:?} want {want:?} raw={w:#x}");
        }
    }
}

#[test]
fn temporal_upscale_runs_metalfx_and_packs_rgb9e5() {
    let Some(m) = bridge("temporal_upscale_runs_metalfx_and_packs_rgb9e5") else { return };
    let (in_w, in_h) = (64u32, 64u32);
    let (out_w, out_h) = (128u32, 128u32);
    let color = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::RGBA16_FLOAT, width: u64::from(in_w), height: u64::from(in_h), usage: 1, storage: 0,
        ..Default::default()
    }).expect("RGBA16F color");
    let depth = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::R32_FLOAT, width: u64::from(in_w), height: u64::from(in_h), usage: 1, storage: 0,
        ..Default::default()
    }).expect("R32F depth");
    let motion = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::RG16_FLOAT, width: u64::from(in_w), height: u64::from(in_h), usage: 1, storage: 0,
        ..Default::default()
    }).expect("RG16F motion");
    let dst = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::R32_UINT, width: u64::from(out_w), height: u64::from(out_h), usage: 1 | 2 | 16, storage: 0,
        ..Default::default()
    }).expect("R32_UINT rgb9e5 dst");

    // Constant HDR color (1.0, 0.5, 0.25, 1.0), constant depth 0.5, zero motion.
    let mut color_px = vec![0u16; (in_w * in_h * 4) as usize];
    for px in color_px.chunks_exact_mut(4) {
        px.copy_from_slice(&[0x3c00, 0x3800, 0x3400, 0x3c00]);
    }
    let mut depth_px = vec![0.5f32; (in_w * in_h) as usize];
    let mut motion_px = vec![0u16; (in_w * in_h * 2) as usize];
    m.texture_region(color.handle, true, (in_w, in_h), color_px.as_mut_ptr().cast(), (in_w * 8) as usize);
    m.texture_region(depth.handle, true, (in_w, in_h), depth_px.as_mut_ptr().cast(), (in_w * 4) as usize);
    m.texture_region(motion.handle, true, (in_w, in_h), motion_px.as_mut_ptr().cast(), (in_w * 4) as usize);

    let errors_before = m.errors();
    let mut commands = Stream::default();
    for (frame, jitter) in [(0usize, [0.0f32, 0.0]), (1, [0.25, -0.1667])] {
        let flags = (0x01u64 | 0x08 | 0x20) | (u64::from(frame == 0) << 16);
        commands.temporal_upscale(
            color.handle,
            depth.handle,
            motion.handle,
            0,
            0,
            dst.handle,
            [in_w, in_h],
            [out_w, out_h],
            [in_w, in_h],
            jitter,
            [1.0, 1.0],
            1.0,
            0.0,
            flags,
        );
    }
    let serial = m.submit(&mut commands).expect("submit temporal upscale");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "temporal upscale timed out");
    assert_eq!(m.errors(), errors_before, "MetalFX temporal upscale produced GPU errors");

    let mut packed = vec![0u32; (out_w * out_h) as usize];
    m.texture_region(dst.handle, false, (out_w, out_h), packed.as_mut_ptr().cast(), (out_w * 4) as usize);
    let unpack = |w: u32| -> [f32; 3] {
        let scale = f32::exp2(((w >> 27) as i32 - 24) as f32);
        [(w & 0x1ff) as f32 * scale, ((w >> 9) & 0x1ff) as f32 * scale, ((w >> 18) & 0x1ff) as f32 * scale]
    };
    let center = unpack(packed[(64 * out_w + 64) as usize]);
    let want = [1.0f32, 0.5, 0.25];
    for c in 0..3 {
        assert!((center[c] - want[c]).abs() < 0.08, "center={center:?} want={want:?}");
    }
    for h in [color.handle, depth.handle, motion.handle, dst.handle] {
        m.release(h);
    }
}

#[test]
fn temporal_upscale_after_render_pass_with_depth32_stencil8() {
    let Some(m) = bridge("temporal_upscale_after_render_pass_with_depth32_stencil8") else { return };
    let (in_w, in_h) = (64u32, 64u32);
    let (out_w, out_h) = (128u32, 128u32);
    let color = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::RGBA16_FLOAT, width: u64::from(in_w), height: u64::from(in_h),
        usage: 1 | 4, storage: 2, ..Default::default()
    }).expect("private RGBA16F color");
    let depth = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::DEPTH32_FLOAT_STENCIL8, width: u64::from(in_w), height: u64::from(in_h),
        usage: 1 | 4, storage: 2, ..Default::default()
    }).expect("private Depth32Float_Stencil8 depth");
    let motion = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::RG16_FLOAT, width: u64::from(in_w), height: u64::from(in_h),
        usage: 1 | 4, storage: 2, ..Default::default()
    }).expect("private RG16F motion");
    let dst = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::R32_UINT, width: u64::from(out_w), height: u64::from(out_h),
        usage: 1 | 2 | 16, storage: 0, ..Default::default()
    }).expect("R32_UINT rgb9e5 dst");

    let errors_before = m.errors();
    let mut commands = Stream::default();
    // Clear color + motion + depth/stencil in a render pass so `rfence_armed` is
    // active right before `K_TEMPORAL_UPSCALE` splits into a dedicated retained CB.
    let clear = |tex| stream::Attachment { texture: tex, load: 1, store: 0, ..Default::default() };
    commands.pass(
        &[
            (clear(color.handle), [1.0, 0.5, 0.25, 1.0]),
            (clear(motion.handle), [0.0, 0.0, 0.0, 0.0]),
        ],
        Some((clear(depth.handle), 0.5)),
        Some((clear(depth.handle), 0)),
        (in_w, in_h),
        1,
        1,
    );
    commands.end_pass();
    // First temporal pass (mode 0, flags HDR | depthReversed | autoExposure | reset),
    // then a second temporal pass (reset=0), then a spatial pass (mode 1).
    for (i, mode) in [(0usize, 0u64), (1, 0), (2, 1)] {
        let flags = (0x01u64 | 0x08 | 0x20) | (u64::from(i == 0) << 16) | (mode << 18);
        commands.temporal_upscale(
            color.handle,
            depth.handle,
            motion.handle,
            0,
            0,
            dst.handle,
            [in_w, in_h],
            [out_w, out_h],
            [in_w, in_h],
            if i == 1 { [0.25, -0.1667] } else { [0.0, 0.0] },
            [1.0, 1.0],
            1.0,
            0.0,
            flags,
        );
    }
    let serial = m.submit(&mut commands).expect("submit render + temporal/spatial upscale");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "render + temporal upscale timed out");
    assert_eq!(m.errors(), errors_before, "render + temporal/spatial upscale produced GPU errors");

    let mut packed = vec![0u32; (out_w * out_h) as usize];
    m.texture_region(dst.handle, false, (out_w, out_h), packed.as_mut_ptr().cast(), (out_w * 4) as usize);
    let unpack = |w: u32| -> [f32; 3] {
        let scale = f32::exp2(((w >> 27) as i32 - 24) as f32);
        [(w & 0x1ff) as f32 * scale, ((w >> 9) & 0x1ff) as f32 * scale, ((w >> 18) & 0x1ff) as f32 * scale]
    };
    let center = unpack(packed[(64 * out_w + 64) as usize]);
    let want = [1.0f32, 0.5, 0.25];
    for c in 0..3 {
        assert!((center[c] - want[c]).abs() < 0.08, "center={center:?} want={want:?}");
    }
    for h in [color.handle, depth.handle, motion.handle, dst.handle] {
        m.release(h);
    }
}

#[cfg(macbox_dxc_metal)]
#[test]
fn f16_host_packed_fma_matches_software_within_ulp_bound() {
    use gdk_shader::emit::{self, Options};
    use gdk_shader::emit::root::{Visibility, with_root_signature};
    use gdk_shader::native::{ComputeIo, StageIo};
    use gdk_shader::{Container, HwStage, NativeProgram, ResourceType, RootParam, RootType, UsedResource};

    let name = "f16_host_packed_fma_matches_software_within_ulp_bound";
    let Some(m) = bridge(name) else { return };

    fn f32_to_f16_bits(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32;
        let frac = bits & 0x7f_ffff;
        if exp == 0xff {
            return sign | 0x7c00 | u16::from(frac != 0);
        }
        let unbiased = exp - 127 + 15;
        if unbiased >= 31 {
            return sign | 0x7c00;
        }
        if unbiased <= 0 {
            if unbiased < -10 {
                return sign;
            }
            let mant = (frac | 0x80_0000) >> (1 - unbiased);
            return sign | ((mant + 0x1000) >> 13) as u16;
        }
        sign | ((unbiased as u16) << 10) | ((frac + 0x1000) >> 13) as u16
    }

    let s_mov_b32 = |sdst: u8, src0: u32| 0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0;
    let s_lshl_b32 = |sdst: u8, src0: u32, src1: u32| 0x8F00_0000 | (sdst as u32) << 16 | src1 << 8 | src0;
    let vop1 = |op: u32, vdst: u8, src0: u32| 0x7E00_0000 | (vdst as u32) << 17 | op << 9 | src0;
    let vop2 = |op: u32, vdst: u8, vsrc1: u8, src0: u32| {
        (op << 25) | ((vdst as u32) << 17) | ((vsrc1 as u32) << 9) | src0
    };
    let vop3p = |op: u16, vdst: u8, src: [u16; 3]| -> [u32; 2] {
        [
            0xCC00_0000 | (op as u32) << 16 | (1 << 14) | u32::from(vdst),
            (3 << 27)
                | ((u32::from(src[2]) & 0x1FF) << 18)
                | ((u32::from(src[1]) & 0x1FF) << 9)
                | (u32::from(src[0]) & 0x1FF),
        ]
    };
    let s_load_x4 = |sdst: u8, sbase: u8, byte_off: u32| -> [u32; 2] {
        [
            0x3D << 26 | 0x02 << 18 | (u32::from(sdst) << 6) | (u32::from(sbase) >> 1),
            (125 << 25) | (byte_off & 0x001f_ffff),
        ]
    };
    let mubuf = |op: u32, vaddr: u8, vdata: u8, srsrc: u8| -> [u32; 2] {
        [
            0xE000_0000 | (op << 18) | (1 << 12),
            u32::from(vaddr) | (u32::from(vdata) << 8) | ((u32::from(srsrc) >> 2) << 16) | (128 << 24),
        ]
    };

    let mut empty_dxbc = Vec::with_capacity(32);
    empty_dxbc.extend_from_slice(b"DXBC");
    empty_dxbc.extend_from_slice(&[0u8; 16]);
    empty_dxbc.extend_from_slice(&1u32.to_le_bytes());
    empty_dxbc.extend_from_slice(&32u32.to_le_bytes());
    empty_dxbc.extend_from_slice(&0u32.to_le_bytes());
    let container_in = Container::parse(&empty_dxbc).expect("empty dxbc");

    // 32x chained v_pk_fma_f16(acc, 0.5, orig_x) -> converges to distinct 2*x per input
    // (avoiding collapse to a single constant while bounding per-step ULP error).
    let mut fp16_words = vec![
        s_mov_b32(5, 0x80),
        s_load_x4(8, 4, 0)[0],
        s_load_x4(8, 4, 0)[1],
        s_load_x4(12, 4, 32)[0],
        s_load_x4(12, 4, 32)[1],
        s_lshl_b32(20, 7, 128 + 5),
        vop2(0x25, 1, 0, 20),
        vop2(0x1A, 2, 1, 130),
        mubuf(0x0c, 2, 3, 8)[0],
        mubuf(0x0c, 2, 3, 8)[1],
        vop1(0x001, 4, 255),
        0x3800_3800u32,         // v4 = (0.5, 0.5)
        vop1(0x001, 5, 256 + 3), // v5 = orig_x (packed f16 pair)
    ];
    for _ in 0..32 {
        fp16_words.extend(vop3p(0x0E, 3, [256 + 3, 256 + 4, 256 + 5]));
    }
    fp16_words.extend(mubuf(0x1c, 2, 3, 12));
    fp16_words.push(0xBF81_0000);

    let fp16_native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: vec![
            RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 0, slot: 0 },
            RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
        ],
        used: vec![
            UsedResource { kind: ResourceType::Srv, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride: 0, dwords: 4, user_data: 4, slot: 1 },
            UsedResource { kind: ResourceType::Uav, root: RootType::Table, table_offset_dwords: 8, lower_bound: 0, stride: 0, dwords: 4, user_data: 4, slot: 1 },
        ],
        io: StageIo::Cs(ComputeIo { rsrc2: (7 << 1) | (1 << 7), threads: [32, 1, 1] }),
        code: fp16_words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let f_ir = gdk_shader::ir::build(&fp16_native.code, false, 16).expect("fp16 ir");
    let f_st = gdk_shader::structure::structure(&f_ir).expect("fp16 st");
    let f_res = gdk_shader::resource::track(&f_ir, &fp16_native.layout, HwStage::Cs, Some(&f_st)).expect("fp16 res");
    let f_io = gdk_shader::io::raise(&f_ir, &fp16_native).expect("fp16 io");

    let build_dxil_fp16 = |f16_host: bool| -> Option<(ComputePipeline, usize)> {
        let opts = Options {
            host_wave32: true,
            narrow_waves: true,
            f16_host,
            ..Default::default()
        };
        let sh = emit::emit_with(&container_in, &fp16_native, &f_ir, &f_st, &f_io, &f_res, opts).expect("emit fp16");
        let built = crate::pipeline::layout::layout(&[(&sh, Visibility::All)], true, true);
        let cont = with_root_signature(&sh.dxil, &built.root.serialize()).expect("sig");
        let pipe = match m.compute_pipeline(&cont) {
            Ok(p) => p,
            Err(e) if e.contains("MACBOX_MSC_LIB") => {
                println!("SKIPPED {name}: {e}");
                return None;
            }
            Err(e) => panic!("fp16 DXIL pipeline failed (f16_host={f16_host}): {e}"),
        };
        Some((pipe, sh.dxil.len()))
    };
    let Some((p_soft, soft_bytes)) = build_dxil_fp16(false) else { return };
    let Some((p_host, host_bytes)) = build_dxil_fp16(true) else { return };

    const PAIRS: usize = 65_536;
    const PBYTES: usize = PAIRS * 4;
    let heap = Memory::new(0x1_0000);
    let wh = m.wrap(heap.at, heap.len).expect("wrap heap");
    let fp_in = m.new_buffer(PBYTES).expect("fp_in");
    let fp_soft = m.new_buffer(PBYTES).expect("fp_soft");
    let fp_host = m.new_buffer(PBYTES).expect("fp_host");
    // SAFETY: newly allocated shared buffer.
    let in_u16 = unsafe { std::slice::from_raw_parts_mut(fp_in.cpu as *mut u16, PAIRS * 2) };
    for (i, slot) in in_u16.iter_mut().enumerate() {
        *slot = f32_to_f16_bits(((i % 1024) as f32) * 0.005 - 2.0);
    }

    let ud_zeros = [0u8; 64];
    let run_fp16 = |pipe: ComputePipeline, out_gpu: u64| {
        // SAFETY: `heap` holds well over 2 Entries.
        unsafe {
            let e = heap.at.cast::<Entry>();
            e.add(0).write(Entry { gpu: fp_in.gpu, view: 0, metadata: PBYTES as u64 });
            e.add(1).write(Entry { gpu: out_gpu, view: 0, metadata: PBYTES as u64 });
        }
        let mut bs = Stream::default();
        bs.dispatch(pipe.handle, pipe.threads, (wh.handle, 0), &ud_zeros, [(PAIRS / 32) as u32, 1, 1]);
        bs.barrier();
        let ser = m.submit(&mut bs).expect("submit fp16");
        assert!(m.wait(ser, Duration::from_secs(10)) >= ser);
    };
    run_fp16(p_soft, fp_soft.gpu);
    run_fp16(p_host, fp_host.gpu);

    // SAFETY: GPU finished both runs.
    let s_u16 = unsafe { std::slice::from_raw_parts(fp_soft.cpu as *const u16, PAIRS * 2) };
    let h_u16 = unsafe { std::slice::from_raw_parts(fp_host.cpu as *const u16, PAIRS * 2) };
    let distinct: std::collections::HashSet<u16> = h_u16[..1024].iter().copied().collect();
    assert!(distinct.len() > 256, "expected varied FP16 outputs, got only {} distinct values", distinct.len());
    let max_ulp_host = s_u16.iter().zip(h_u16.iter()).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0);
    println!("packed FP16 (32x v_pk_fma_f16): soft={soft_bytes}B host={host_bytes}B distinct={} max_ulp={max_ulp_host}", distinct.len());
    assert!(max_ulp_host <= 2, "f16_host ULP delta too high: {max_ulp_host}");
    assert!(host_bytes < soft_bytes, "host FP16 DXIL ({host_bytes}B) should be smaller than soft ({soft_bytes}B)");

    for h in [p_soft.handle, p_host.handle, fp_in.handle, fp_soft.handle, fp_host.handle, wh.handle] {
        m.release(h);
    }
}

#[cfg(macbox_dxc_metal)]
#[test]
fn msaa_resolve_resolves_4x_color_target_direct_and_non_rt_fallback() {
    use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let name = "msaa_resolve_resolves_4x_color_target_direct_and_non_rt_fallback";
    let Some(m) = bridge(name) else { return };
    let layout = RootLayout {
        params: vec![Param {
            kind: ParamKind::Constants { dwords: 4 },
            register: 0,
            space: 0,
            visibility: Visibility::Pixel,
        }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    };
    let vertex = with_root_signature(DRAW_VS, &layout.for_stage(Visibility::Vertex).serialize()).unwrap();
    let pixel = with_root_signature(DRAW_PS, &layout.for_stage(Visibility::Pixel).serialize()).unwrap();
    const RGBA8_UNORM: u64 = 70;
    let mut targets = RenderTargets { samples: 4, topology: 3, ..Default::default() };
    targets.colors[0] = RGBA8_UNORM;
    targets.blend[0] = blend_word(false, [1, 0, 0], [1, 0, 0], 15);
    let pipeline = match m.render_pipeline(crate::metal::Program::Vertex(&vertex), Some(&pixel), &targets, &[]) {
        Ok(p) => p,
        Err(e) if e.contains("MACBOX_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("msaa pipeline: {e}"),
    };
    // 4x MSAA private render target (MTLTextureType2DMultisample = 4).
    let msaa = m
        .texture(TextureArgs {
            kind: 4,
            format: RGBA8_UNORM,
            width: 32,
            height: 32,
            layers: 1,
            levels: 1,
            samples: 4,
            usage: 1 | 4,
            storage: 2,
            ..Default::default()
        })
        .expect("4x MSAA texture");
    // Case A: direct RenderTarget resolve destination.
    let dst_rt = m
        .texture(TextureArgs {
            kind: 2,
            format: RGBA8_UNORM,
            width: 32,
            height: 32,
            layers: 1,
            levels: 1,
            samples: 1,
            usage: 1 | 4,
            storage: 2,
            ..Default::default()
        })
        .expect("direct resolve dst");
    // Case B: non-RenderTarget resolve destination (tests temp RT + blit fallback,
    // and also confirms the first resolve preserved the MSAA source).
    let dst_srv = m
        .texture(TextureArgs {
            kind: 2,
            format: RGBA8_UNORM,
            width: 32,
            height: 32,
            layers: 1,
            levels: 1,
            samples: 1,
            usage: 1,
            storage: 2,
            ..Default::default()
        })
        .expect("non-RT resolve dst");
    let out_a = Memory::new(1 << 16);
    let out_b = Memory::new(1 << 16);
    let wa = m.wrap(out_a.at, out_a.len).unwrap();
    let wb = m.wrap(out_b.at, out_b.len).unwrap();
    let colour = [0.25f32, 0.5, 0.75, 1.0];
    let arguments: Vec<u8> = colour.iter().flat_map(|c| c.to_le_bytes()).collect();
    let mut s = Stream::default();
    let att = stream::Attachment { texture: msaa.handle, load: 1, ..Default::default() };
    s.pass(&[(att, [0.0; 4])], None, None, (32, 32), 4, 1);
    s.render_pipeline(pipeline.handle, 0);
    s.raster(0, 0, 0, [0.0; 3], 0);
    s.viewports(&[[0.0, 0.0, 32.0, 32.0, 0.0, 1.0]]);
    s.scissors(&[[0, 0, 32, 32]]);
    s.args(stream::RenderStage::Fragment, (0, 0), &arguments);
    s.draw(3, 0, 3, 1, 0);
    s.end_pass();
    s.barrier();
    s.resolve(msaa.handle, 0, 0, dst_rt.handle, 0, 0, RGBA8_UNORM, false);
    s.resolve(msaa.handle, 0, 0, dst_srv.handle, 0, 0, RGBA8_UNORM, false);
    s.barrier();
    s.download(dst_rt.handle, 0, 0, [0; 3], [32, 32, 1], wa.handle, 0, 256, 256 * 32);
    s.download(dst_srv.handle, 0, 0, [0; 3], [32, 32, 1], wb.handle, 0, 256, 256 * 32);
    let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("stream stopped at word {bad}"));
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "GPU did not finish");
    assert_eq!(m.errors(), 0, "MSAA resolve caused a Metal error");
    for (label, mem) in [("direct RT", &out_a), ("non-RT fallback", &out_b)] {
        let px = &mem.bytes()[0..4];
        assert!(
            px[0].abs_diff(64) <= 1 && px[1].abs_diff(128) <= 1 && px[2].abs_diff(191) <= 1 && px[3] == 255,
            "{label} resolved pixel mismatch: {px:?}"
        );
    }
    for h in [wa.handle, wb.handle, msaa.handle, dst_rt.handle, dst_srv.handle, pipeline.handle] {
        m.release(h);
    }
}

fn fg_f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = (bits & 0x007f_ffff) >> 13;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7c00
    } else {
        sign | ((exp as u16) << 10) | (mant as u16)
    }
}

fn fg_f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = (h >> 10) & 0x1f;
    let mant = u32::from(h & 0x03ff);
    if exp == 0 {
        f32::from_bits(sign)
    } else if exp == 31 {
        f32::from_bits(sign | 0x7f80_0000 | (mant << 13))
    } else {
        f32::from_bits(sign | ((u32::from(exp) + 112) << 23) | (mant << 13))
    }
}

#[test]
fn metalfx_frame_interpolator_works() {
    use super::stream::MetalfxInterpolate;
    let Some(m) = bridge("metalfx_frame_interpolator_works") else { return };
    const W: u32 = 640;
    const H: u32 = 360;

    let make_tex = |format: u64, usage: u64| {
        m.texture(TextureArgs {
            kind: texture::kind::TWO,
            format,
            width: u64::from(W),
            height: u64::from(H),
            layers: 1,
            levels: 1,
            samples: 1,
            usage,
            storage: 2,
            ..Default::default()
        })
        .expect("FG test texture")
    };

    let prev_t = make_tex(format::mtl::RGBA16_FLOAT, 1 | 4);
    let curr_t = make_tex(format::mtl::RGBA16_FLOAT, 1 | 4);
    let out_t = make_tex(format::mtl::RGBA16_FLOAT, 1 | 2 | 4);
    let depth_t = make_tex(format::mtl::R32_FLOAT, 1);
    let motion_t = make_tex(format::mtl::RG16_FLOAT, 1);
    let ui_t = make_tex(format::mtl::RGBA8_UNORM, 1);

    let c_row = u64::from(W) * 8;
    let c_img = c_row * u64::from(H);
    let d_row = u64::from(W) * 4;
    let d_img = d_row * u64::from(H);
    let m_row = u64::from(W) * 4;
    let m_img = m_row * u64::from(H);
    let u_row = u64::from(W) * 4;
    let u_img = u_row * u64::from(H);

    let up_prev = m.new_buffer(c_img as usize).expect("up_prev");
    let up_curr = m.new_buffer(c_img as usize).expect("up_curr");
    let up_d = m.new_buffer(d_img as usize).expect("up_d");
    let up_m = m.new_buffer(m_img as usize).expect("up_m");
    let up_u = m.new_buffer(u_img as usize).expect("up_u");
    let rb_o = m.new_buffer(c_img as usize).expect("rb_o");

    // Static crisp UI marker at [512..528) x [52..68) (magenta).
    // SAFETY: `up_u` is a fresh shared Metal buffer of `u_img` bytes.
    let u_s = unsafe { std::slice::from_raw_parts_mut(up_u.cpu as *mut u8, u_img as usize) };
    for y in 0..H {
        for x in 0..W {
            let i = ((y * W + x) * 4) as usize;
            if (512..528).contains(&x) && (52..68).contains(&y) {
                u_s[i..i + 4].copy_from_slice(&[255, 0, 255, 255]);
            } else {
                u_s[i..i + 4].copy_from_slice(&[0, 0, 0, 0]);
            }
        }
    }
    let mut init_s = Stream::default();
    init_s.upload(up_u.handle, 0, u_row, u_img, ui_t.handle, 0, 0, [0; 3], [W, H, 1]);
    let s0 = m.submit(&mut init_s).expect("upload ui");
    assert!(m.wait(s0, Duration::from_secs(5)) >= s0);

    let errors_before = m.errors();
    let bg_h = fg_f32_to_f16(0.05);
    let fg_h = fg_f32_to_f16(0.95);
    let one_h = fg_f32_to_f16(1.0);
    let zero_h = fg_f32_to_f16(0.0);
    let mv_dx = fg_f32_to_f16(-24.0);

    // 4 continuous frames: x0 = 120, 144, 168, 192 (step +24 px/frame).
    // On frame 3: prev=[168..248) center 207.5, curr=[192..272) center 231.5, midpoint=219.5.
    for frame in 0u32..4 {
        let prev_x0 = if frame == 0 { 120 } else { 120 + (frame - 1) * 24 };
        let curr_x0 = 120 + frame * 24;
        // SAFETY: previous submit completed via `m.wait`.
        let prev_s = unsafe { std::slice::from_raw_parts_mut(up_prev.cpu as *mut u16, (c_img / 2) as usize) };
        let curr_s = unsafe { std::slice::from_raw_parts_mut(up_curr.cpu as *mut u16, (c_img / 2) as usize) };
        let d_s = unsafe { std::slice::from_raw_parts_mut(up_d.cpu as *mut f32, (d_img / 4) as usize) };
        let m_s = unsafe { std::slice::from_raw_parts_mut(up_m.cpu as *mut u16, (m_img / 2) as usize) };
        for y in 0..H {
            for x in 0..W {
                let i = (y * W + x) as usize;
                let in_prev = x >= prev_x0 && x < prev_x0 + 80 && (120..240).contains(&y);
                let in_curr = x >= curr_x0 && x < curr_x0 + 80 && (120..240).contains(&y);
                if in_prev {
                    prev_s[i * 4..i * 4 + 4].copy_from_slice(&[fg_h, fg_h, bg_h, one_h]);
                } else {
                    prev_s[i * 4..i * 4 + 4].copy_from_slice(&[bg_h, bg_h, bg_h, one_h]);
                }
                if in_curr {
                    curr_s[i * 4..i * 4 + 4].copy_from_slice(&[fg_h, fg_h, bg_h, one_h]);
                    d_s[i] = 0.8;
                    m_s[i * 2] = if frame == 0 { zero_h } else { mv_dx };
                    m_s[i * 2 + 1] = zero_h;
                } else {
                    curr_s[i * 4..i * 4 + 4].copy_from_slice(&[bg_h, bg_h, bg_h, one_h]);
                    d_s[i] = 0.1;
                    m_s[i * 2] = zero_h;
                    m_s[i * 2 + 1] = zero_h;
                }
            }
        }
        let mut s = Stream::default();
        s.upload(up_prev.handle, 0, c_row, c_img, prev_t.handle, 0, 0, [0; 3], [W, H, 1]);
        s.upload(up_curr.handle, 0, c_row, c_img, curr_t.handle, 0, 0, [0; 3], [W, H, 1]);
        s.upload(up_d.handle, 0, d_row, d_img, depth_t.handle, 0, 0, [0; 3], [W, H, 1]);
        s.upload(up_m.handle, 0, m_row, m_img, motion_t.handle, 0, 0, [0; 3], [W, H, 1]);
        s.barrier();
        s.metalfx_interpolate(&MetalfxInterpolate {
            color: curr_t.handle,
            prev_color: prev_t.handle,
            depth: depth_t.handle,
            motion: motion_t.handle,
            ui: ui_t.handle,
            output: out_t.handle,
            motion_scale: [1.0, 1.0],
            jitter: [0.0, 0.0],
            delta_time: 1.0 / 30.0,
            near_plane: 0.1,
            far_plane: 1000.0,
            fov_deg: 60.0,
            aspect_ratio: W as f32 / H as f32,
            reset_history: frame == 0,
            depth_reversed: true,
            ui_composited: false,
        });
        if frame == 3 {
            s.download(out_t.handle, 0, 0, [0; 3], [W, H, 1], rb_o.handle, 0, c_row, c_img);
        }
        let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("fg frame {frame} failed at {bad}"));
        assert!(m.wait(serial, Duration::from_secs(10)) >= serial, "fg frame {frame} timed out");
    }
    assert_eq!(m.errors(), errors_before, "Metal error during MTLFXFrameInterpolator");

    // SAFETY: frame 3 download completed.
    let out = unsafe { std::slice::from_raw_parts(rb_o.cpu as *const u16, (c_img / 2) as usize) };
    let sample = |x: u32, y: u32| -> [f32; 3] {
        let i = (y * W + x) as usize * 4;
        [fg_f16_to_f32(out[i]), fg_f16_to_f32(out[i + 1]), fg_f16_to_f32(out[i + 2])]
    };
    let mut sum_wx = 0.0f64;
    let mut sum_w = 0.0f64;
    for x in 150..290 {
        let c = sample(x, 180);
        assert!(c.iter().all(|v| v.is_finite()), "NaN/Inf in interpolated row at x={x}: {c:?}");
        let w = (f64::from(c[0]) + f64::from(c[1])) * 0.5 - 0.1;
        if w > 0.0 {
            sum_wx += w * f64::from(x);
            sum_w += w;
        }
    }
    assert!(sum_w > 10.0, "interpolated bright block missing (sum_w={sum_w})");
    let centroid = sum_wx / sum_w;
    // On macOS 26+ (MTLFXFrameInterpolator active), centroid sits at ~219.5;
    // on older macOS (blit copy fallback), curr_t sits at ~231.5.
    assert!(
        (213.0..=233.0).contains(&centroid),
        "unexpected interpolated/fallback centroid: {centroid:.2}"
    );
    let bg_px = sample(40, 40);
    assert!(bg_px[0] < 0.2 && bg_px[1] < 0.2 && bg_px[2] < 0.2, "bg_px={bg_px:?}");
    // When MetalFX FG ran (centroid near 219.5), the static UI marker is composited crisp.
    if centroid < 226.0 {
        let ui_px = sample(520, 60);
        assert!(
            ui_px[0] > 0.8 && ui_px[1] < 0.2 && ui_px[2] > 0.8,
            "UI overlay pixel expected crisp magenta, got {ui_px:?}"
        );
    }

    for h in [
        prev_t.handle, curr_t.handle, out_t.handle, depth_t.handle, motion_t.handle, ui_t.handle,
        up_prev.handle, up_curr.handle, up_d.handle, up_m.handle, up_u.handle, rb_o.handle,
    ] {
        m.release(h);
    }
}

#[test]
fn metalfx_temporal_to_interpolator_chain_works() {
    use super::stream::MetalfxInterpolate;
    let Some(m) = bridge("metalfx_temporal_to_interpolator_chain_works") else { return };
    const IW: u32 = 320;
    const IH: u32 = 180;
    const OW: u32 = 640;
    const OH: u32 = 360;

    let make_tex = |w: u32, h: u32, format: u64, usage: u64| {
        m.texture(TextureArgs {
            kind: texture::kind::TWO,
            format,
            width: u64::from(w),
            height: u64::from(h),
            layers: 1,
            levels: 1,
            samples: 1,
            usage,
            storage: 2,
            ..Default::default()
        })
        .expect("chain test texture")
    };

    let color_in = make_tex(IW, IH, format::mtl::RGBA8_UNORM, 1 | 4);
    let depth_t = make_tex(IW, IH, format::mtl::R32_FLOAT, 1);
    let motion_t = make_tex(IW, IH, format::mtl::RG16_FLOAT, 1);
    let up_prev = make_tex(OW, OH, format::mtl::RGBA8_UNORM, 1 | 2 | 4);
    let up_curr = make_tex(OW, OH, format::mtl::RGBA8_UNORM, 1 | 2 | 4);
    let fg_out = make_tex(OW, OH, format::mtl::RGBA8_UNORM, 1 | 2 | 4);

    let c_row = u64::from(IW) * 4;
    let c_img = c_row * u64::from(IH);
    let d_row = u64::from(IW) * 4;
    let d_img = d_row * u64::from(IH);
    let m_row = u64::from(IW) * 4;
    let m_img = m_row * u64::from(IH);
    let o_row = u64::from(OW) * 4;
    let o_img = o_row * u64::from(OH);

    let stg_c = m.new_buffer(c_img as usize).expect("stg_c");
    let stg_d = m.new_buffer(d_img as usize).expect("stg_d");
    let stg_m = m.new_buffer(m_img as usize).expect("stg_m");
    let rb_o = m.new_buffer(o_img as usize).expect("rb_o");

    let errors_before = m.errors();
    let zero_h = fg_f32_to_f16(0.0);
    // Box moves +12 px/frame at 320x180 (+24 px at 640x360).
    let mv_dx = fg_f32_to_f16(-12.0);
    let mut prev_h = up_prev.handle;
    let mut curr_h = up_curr.handle;

    for frame in 0..4u32 {
        let bx0 = 60 + frame * 12;
        let bx1 = bx0 + 40;
        // SAFETY: previous submit completed via `m.wait`.
        let c_s = unsafe { std::slice::from_raw_parts_mut(stg_c.cpu as *mut u8, c_img as usize) };
        let d_s = unsafe { std::slice::from_raw_parts_mut(stg_d.cpu as *mut f32, (d_img / 4) as usize) };
        let m_s = unsafe { std::slice::from_raw_parts_mut(stg_m.cpu as *mut u16, (m_img / 2) as usize) };
        for y in 0..IH {
            for x in 0..IW {
                let i = (y * IW + x) as usize;
                let inside = x >= bx0 && x < bx1 && (60..120).contains(&y);
                if inside {
                    c_s[i * 4..i * 4 + 4].copy_from_slice(&[240, 240, 20, 255]);
                    d_s[i] = 0.85;
                    m_s[i * 2] = if frame == 0 { zero_h } else { mv_dx };
                    m_s[i * 2 + 1] = zero_h;
                } else {
                    c_s[i * 4..i * 4 + 4].copy_from_slice(&[12, 12, 12, 255]);
                    d_s[i] = 0.10;
                    m_s[i * 2] = zero_h;
                    m_s[i * 2 + 1] = zero_h;
                }
            }
        }
        let mut s = Stream::default();
        s.upload(stg_c.handle, 0, c_row, c_img, color_in.handle, 0, 0, [0; 3], [IW, IH, 1]);
        s.upload(stg_d.handle, 0, d_row, d_img, depth_t.handle, 0, 0, [0; 3], [IW, IH, 1]);
        s.upload(stg_m.handle, 0, m_row, m_img, motion_t.handle, 0, 0, [0; 3], [IW, IH, 1]);
        s.barrier();
        // Stage 1: MTLFXTemporalScaler upscales 320x180 -> 640x360 into `curr_h` (scale=1.0 in input px).
        let tflags = 0x08u64 | 0x20 | (u64::from(frame == 0) << 16);
        s.temporal_upscale(
            color_in.handle,
            depth_t.handle,
            motion_t.handle,
            0,
            0,
            curr_h,
            [IW, IH],
            [OW, OH],
            [IW, IH],
            [0.0, 0.0],
            [1.0, 1.0],
            1.0,
            0.0,
            tflags,
        );
        // Stage 2: MTLFXFrameInterpolator interpolates prev_h -> curr_h at 640x360 using 320x180 depth+MV
        // with input-pixel motion_scale = [1.0, 1.0] (NOT [2.0, 2.0]).
        if frame >= 1 {
            s.metalfx_interpolate(&MetalfxInterpolate {
                color: curr_h,
                prev_color: prev_h,
                depth: depth_t.handle,
                motion: motion_t.handle,
                ui: 0,
                output: fg_out.handle,
                motion_scale: [1.0, 1.0],
                jitter: [0.0, 0.0],
                delta_time: 1.0 / 60.0,
                near_plane: 0.1,
                far_plane: 1000.0,
                fov_deg: 60.0,
                aspect_ratio: OW as f32 / OH as f32,
                reset_history: frame == 1,
                depth_reversed: true,
                ui_composited: false,
            });
        }
        if frame == 3 {
            s.download(fg_out.handle, 0, 0, [0; 3], [OW, OH, 1], rb_o.handle, 0, o_row, o_img);
        }
        let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("chain frame {frame} failed at {bad}"));
        assert!(m.wait(serial, Duration::from_secs(10)) >= serial, "chain frame {frame} timed out");
        std::mem::swap(&mut prev_h, &mut curr_h);
    }
    assert_eq!(m.errors(), errors_before, "Metal error during temporal->interpolator chain");

    // Frame 2 box at 640x360: [168..248) center 207.5; frame 3: [192..272) center 231.5 -> midpoint 219.5.
    // SAFETY: frame 3 download completed.
    let out = unsafe { std::slice::from_raw_parts(rb_o.cpu as *const u8, o_img as usize) };
    let mut sum_wx = 0.0f64;
    let mut sum_w = 0.0f64;
    for x in 140..300u32 {
        let i = (180 * OW + x) as usize * 4;
        let r = f64::from(out[i]) / 255.0;
        let g = f64::from(out[i + 1]) / 255.0;
        let w = (r + g) * 0.5 - 0.15;
        if w > 0.0 {
            sum_wx += w * f64::from(x);
            sum_w += w;
        }
    }
    assert!(sum_w > 10.0, "chained temporal->FG bright block missing (sum_w={sum_w})");
    let centroid = sum_wx / sum_w;
    println!("MTLFXTemporalScaler->MTLFXFrameInterpolator chain centroid={centroid:.2} (expected ~219.5)");
    assert!(
        (218.0..=233.0).contains(&centroid),
        "chained temporal->FG midpoint expected near 219.5 (or ~231.5 on pre-macOS 26 fallback), got {centroid:.2}"
    );

    for h in [
        color_in.handle, depth_t.handle, motion_t.handle, up_prev.handle, up_curr.handle, fg_out.handle,
        stg_c.handle, stg_d.handle, stg_m.handle, rb_o.handle,
    ] {
        m.release(h);
    }
}

fn held_segment(waits: Vec<crate::hold::ValueWait>, done: u64, value: u64) -> std::sync::Arc<crate::list::metal::Segment> {
    let mut segment = crate::list::metal::Segment::default();
    segment.waits = waits;
    segment.after = vec![(done, crate::queue::Written::Value(value), 8)];
    std::sync::Arc::new(segment)
}

fn wait_for_word(at: u64, value: u64) {
    let start = Instant::now();
    // SAFETY: a word of the test's own memory, written by the completion thread.
    while unsafe { (at as *const u64).read_volatile() } != value {
        assert!(start.elapsed() < Duration::from_secs(5), "the held work's write never landed");
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn a_cpu_signal_runs_work_held_behind_its_fence_at_once() {
    use crate::object::{HRESULT, S_OK, This, slot};
    let Some(_m) = bridge("a_cpu_signal_runs_work_held_behind_its_fence_at_once") else { return };
    let memory = Memory::new(1 << 16);
    let done = memory.at as u64;
    let mut fence = std::ptr::null();
    assert_eq!(crate::fence::create(std::ptr::null(), 0, 0, &crate::fence::FENCE_IIDS[0], &mut fence), S_OK);
    let queue = memory.at as usize + 0x100;
    queue::wait(queue as This, fence, 1);
    queue::hold(queue, held_segment(Vec::new(), done, 7));
    assert!(queue::holds(queue), "nothing held behind the fence wait");
    assert_eq!(slot::<extern "system" fn(This, u64) -> HRESULT>(fence, 0x50)(fence, 1), S_OK);
    assert!(!queue::holds(queue), "the CPU Signal left the work held");
    wait_for_word(done, 7);
    assert_eq!(slot::<extern "system" fn(This) -> u32>(fence, 0x10)(fence), 0);
}

#[test]
fn work_held_behind_a_title_store_runs_soon_with_no_call() {
    let Some(_m) = bridge("work_held_behind_a_title_store_runs_soon_with_no_call") else { return };
    let memory = Memory::new(1 << 16);
    let flag = memory.at as u64;
    let done = flag + 64;
    let queue = memory.at as usize + 0x200;
    for round in 1..=3u64 {
        // D3D12_COMPARISON_FUNC_GREATER_EQUAL.
        let wait = crate::hold::ValueWait { address: flag, bytes: 8, comparison: 7, reference: round, mask: u64::MAX };
        queue::hold(queue, held_segment(vec![wait], done, round));
        assert!(queue::holds(queue), "round {round}: nothing held behind the memory wait");
        // SAFETY: a word of the test's own memory, as a title's CPU store.
        unsafe { (flag as *mut u64).write_volatile(round) };
        let start = Instant::now();
        while queue::holds(queue) {
            assert!(start.elapsed() < Duration::from_millis(20), "round {round}: held {:?} after the store", start.elapsed());
            std::thread::sleep(Duration::from_micros(200));
        }
        wait_for_word(done, round);
    }
}

/// The depth plane of a combined depth-stencil texture moves to and from a
/// buffer, as a copy between D32_FLOAT_S8X24 and D32_FLOAT bounces it
/// (`list::metal`, `copy_region_inner`): a cleared depth comes back out of a
/// depth texture it was copied into.
#[test]
fn a_depth_stencil_textures_depth_plane_copies_into_a_depth_texture_through_a_buffer() {
    let Some(m) = bridge("a_depth_stencil_textures_depth_plane_copies_into_a_depth_texture_through_a_buffer") else {
        return;
    };
    let (w, h) = (64u32, 32u32);
    let depth_texture = |format| {
        m.texture(TextureArgs {
            kind: texture::kind::TWO,
            format,
            width: u64::from(w),
            height: u64::from(h),
            usage: 1 | 4,
            storage: 2,
            ..Default::default()
        })
    };
    let ds = depth_texture(format::mtl::DEPTH32_FLOAT_STENCIL8).expect("Depth32Float_Stencil8");
    let d = depth_texture(format::mtl::DEPTH32_FLOAT).expect("Depth32Float");
    let memory = Memory::new(1 << 20);
    let wrapped = m.wrap(memory.at, memory.len).expect("wrap");
    let (row, image) = (u64::from(w) * 4, u64::from(w) * 4 * u64::from(h));
    const BACK: u64 = 0x8_0000;

    let errors_before = m.errors();
    let mut s = Stream::default();
    let clear = |texture| stream::Attachment { texture, load: 1, store: 0, ..Default::default() };
    s.pass(&[], Some((clear(ds.handle), 0.75)), Some((clear(ds.handle), 0x5a)), (w, h), 1, 1);
    s.end_pass();
    s.barrier();
    s.download(ds.handle, 0, 0, [0; 3], [w, h, 1], wrapped.handle, 0, row, image);
    s.barrier();
    s.upload(wrapped.handle, 0, row, image, d.handle, 0, 0, [0; 3], [w, h, 1]);
    s.barrier();
    s.download(d.handle, 0, 0, [0; 3], [w, h, 1], wrapped.handle, BACK, row, image);
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), errors_before, "the depth-plane copies made GPU errors");

    let words = memory.words();
    let texels = (w * h) as usize;
    let want = 0.75f32.to_bits();
    assert!(words[..texels].iter().all(|&x| x == want), "the depth plane read out of the depth-stencil texture");
    let back = (BACK / 4) as usize;
    assert!(words[back..back + texels].iter().all(|&x| x == want), "the depth texture it was copied into");
    for handle in [ds.handle, d.handle, wrapped.handle] {
        m.release(handle);
    }
}

/// The sparse tests check deltas of the bridge's process-wide counters
/// (tiles mapped, heaps, maps): run side by side, one test's frees showed up
/// in another's deltas (240 of 256 tiles "mapped" was another test's 16-tile
/// mip given back meanwhile). They hold this for their whole run.
fn sparse_tests_alone() -> std::sync::MutexGuard<'static, ()> {
    static ALONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    ALONE.lock().unwrap_or_else(|e| e.into_inner())
}

/// A sparse texture made through the bridge (`TextureArgs::sparse`),
/// as `MACBOX_TEX_SPARSE=1` makes CPU-fed textures with mips.
fn sparse_texture(m: &Metal, format: u64, size: u32, layers: u32, levels: u32) -> Option<Object> {
    let kind = if layers > 1 { texture::kind::TWO_ARRAY } else { texture::kind::TWO };
    let (t, sparse) = m
        .texture_made(TextureArgs {
            kind,
            format,
            width: u64::from(size),
            height: u64::from(size),
            layers: u64::from(layers),
            levels: u64::from(levels),
            usage: 1 | 0x10,
            storage: 2,
            sparse: 1,
            ..Default::default()
        })
        .expect("texture");
    if !sparse {
        // Placement sparse textures need macOS 26; older systems get a
        // dense texture, which the rest of the suite already covers.
        eprintln!("placement sparse textures are not available here; nothing to check");
        m.release(t.handle);
        return None;
    }
    Some(t)
}

fn submit_and_wait(m: &Metal, s: &mut Stream) {
    let serial = m.submit(s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
}

/// A released sparse texture's tiles go back once its Metal object is gone
/// (after the residency set's next commit) and a later submission frees
/// them: submits barriers until `done` holds for the counters, at most 8.
fn settle_sparse(m: &Metal, done: impl Fn(&bridge::SparseStatsArgs) -> bool) -> bridge::SparseStatsArgs {
    for _ in 0..8 {
        let st = m.sparse_stats();
        if done(&st) {
            return st;
        }
        let mut s = Stream::default();
        s.barrier();
        submit_and_wait(m, &mut s);
    }
    m.sparse_stats()
}

/// Lets the frees an earlier test left pending land before a test takes its
/// baseline (a released texture's tiles go back over the next submissions,
/// and landing inside the next test they underflowed its deltas): submits
/// barriers until two in a row change no counter, at most 8.
fn drain_sparse(m: &Metal) {
    let key = |st: &bridge::SparseStatsArgs| (st.textures, st.mapped_bytes, st.heap_bytes, st.heaps);
    let mut last = key(&m.sparse_stats());
    let mut quiet = 0;
    for _ in 0..8 {
        let mut s = Stream::default();
        s.barrier();
        submit_and_wait(m, &mut s);
        let now = key(&m.sparse_stats());
        quiet = if now == last { quiet + 1 } else { 0 };
        if quiet == 2 {
            return;
        }
        last = now;
    }
}

/// Mips of a sparse texture that nothing wrote read zero, by blit as by a
/// shader, and the mips that were written keep their texels; only the
/// written ones take memory.
#[test]
fn a_sparse_texture_reads_zero_where_nothing_was_written_and_keeps_what_was() {
    let _one_at_a_time = sparse_tests_alone();
    let Some(m) = bridge("a_sparse_texture_reads_zero_where_nothing_was_written_and_keeps_what_was") else { return };
    drain_sparse(m);
    let before = m.sparse_stats();
    let Some(t) = sparse_texture(m, format::mtl::RGBA8_UNORM, 512, 1, 10) else { return };
    let memory = Memory::new(4 << 20);
    let w = m.wrap(memory.at, memory.len).expect("wrap");
    const BACK: u64 = 2 << 20;
    let level_size = |l: u32| (512u32 >> l).max(1);
    let mut s = Stream::default();
    let mut at = 0u64;
    for l in 3..10u32 {
        let n = level_size(l);
        let bytes = u64::from(n * n * 4);
        memory.bytes()[at as usize..(at + bytes) as usize].fill(l as u8 * 20 + 1);
        s.upload(w.handle, at, u64::from(n * 4), bytes, t.handle, l, 0, [0; 3], [n, n, 1]);
        at += bytes;
    }
    s.barrier();
    let mut back = BACK;
    let mut spans = Vec::new();
    for l in 0..10u32 {
        let n = level_size(l);
        let bytes = u64::from(n * n * 4);
        s.download(t.handle, l, 0, [0; 3], [n, n, 1], w.handle, back, u64::from(n * 4), bytes);
        spans.push((back as usize, (back + bytes) as usize));
        back += bytes;
    }
    memory.bytes()[BACK as usize..].fill(0xee);
    submit_and_wait(m, &mut s);
    assert_eq!(m.errors(), 0);
    for (l, &(a, b)) in spans.iter().enumerate() {
        let want = if l < 3 { 0 } else { l as u8 * 20 + 1 };
        assert!(memory.bytes()[a..b].iter().all(|&x| x == want), "mip {l} reads {:#x}, not {want:#x}", memory.bytes()[a]);
    }
    let after = m.sparse_stats();
    // 512 x 512 RGBA8 in 64 x 64 tiles has its tail from mip 4: mip 3 and the tail.
    assert_eq!(after.maps - before.maps, 2, "only the written subresources are mapped");
    assert_eq!(after.mapped_bytes - before.mapped_bytes, 2 * 16384, "one tile for mip 3, one for the tail");
    assert!(after.dense_bytes - before.dense_bytes >= 512 * 512 * 4, "its size as an ordinary texture is counted");
    m.release(t.handle);
    m.release(w.handle);
}

/// The placement heaps cost what is mapped: a subresource of a shared
/// heap's size (1 MiB) or more has a heap of exactly its size, which is
/// released when the texture goes; a smaller one shares a 1 MiB heap.
#[test]
fn sparse_heaps_are_sized_to_what_is_mapped() {
    let _one_at_a_time = sparse_tests_alone();
    let Some(m) = bridge("sparse_heaps_are_sized_to_what_is_mapped") else { return };
    drain_sparse(m);
    if std::env::var_os("MACBOX_TEX_SPARSE_HEAP_KB").is_some() {
        eprintln!("MACBOX_TEX_SPARSE_HEAP_KB is set: the default heap sizes are not what runs");
        return;
    }
    const TILE: u64 = 16384;
    const MIB: u64 = 1 << 20;
    let Some(t) = sparse_texture(m, format::mtl::RGBA8_UNORM, 1024, 1, 11) else { return };
    let memory = Memory::new(8 << 20);
    let w = m.wrap(memory.at, memory.len).expect("wrap");
    memory.bytes()[..(4 << 20) as usize].fill(0x5a);
    let before = m.sparse_stats();
    // Mip 0: 1024 x 1024 RGBA8 is 256 tiles of 64 x 64 texels, 4 MiB.
    let mut s = Stream::default();
    s.upload(w.handle, 0, 4096, 4 << 20, t.handle, 0, 0, [0; 3], [1024, 1024, 1]);
    submit_and_wait(m, &mut s);
    assert_eq!(m.errors(), 0);
    let big = m.sparse_stats();
    assert_eq!(big.mapped_bytes - before.mapped_bytes, 256 * TILE);
    assert_eq!(big.heap_bytes - before.heap_bytes, 256 * TILE, "a heap of exactly the subresource's size");
    assert_eq!(big.heaps - before.heaps, 1);
    // Mip 2: 256 x 256 is 16 tiles, from a shared 1 MiB heap (a new one, or
    // one an earlier test left with room).
    let mut s = Stream::default();
    s.upload(w.handle, 0, 1024, 256 * 1024, t.handle, 2, 0, [0; 3], [256, 256, 1]);
    s.barrier();
    s.download(t.handle, 0, 0, [0; 3], [1024, 1, 1], w.handle, 5 << 20, 4096, 4096);
    s.download(t.handle, 2, 0, [0; 3], [256, 1, 1], w.handle, 6 << 20, 1024, 1024);
    submit_and_wait(m, &mut s);
    assert_eq!(m.errors(), 0);
    assert!(memory.bytes()[5 << 20..(5 << 20) + 4096].iter().all(|&x| x == 0x5a), "mip 0 keeps its texels");
    assert!(memory.bytes()[6 << 20..(6 << 20) + 1024].iter().all(|&x| x == 0x5a), "mip 2 holds its upload");
    let small = m.sparse_stats();
    assert_eq!(small.mapped_bytes - big.mapped_bytes, 16 * TILE);
    let grew = small.heap_bytes - big.heap_bytes;
    assert!(grew == 0 || grew == MIB, "a small subresource takes a shared 1 MiB heap at most, not {grew}");
    // The texture goes: its tiles are free once its Metal object is gone and
    // a submission has run; its own heap is then kept as a spare (up to
    // MACBOX_TEX_SPARSE_SPARE_MB) or released.
    m.release(t.handle);
    let freed = settle_sparse(m, |st| st.mapped_bytes + (256 + 16) * TILE <= small.mapped_bytes);
    assert_eq!(small.mapped_bytes - freed.mapped_bytes, (256 + 16) * TILE);
    let Some(u) = sparse_texture(m, format::mtl::RGBA8_UNORM, 256, 1, 3) else { return };
    let mut s = Stream::default();
    s.upload(w.handle, 0, 1024, 256 * 1024, u.handle, 0, 0, [0; 3], [256, 256, 1]);
    submit_and_wait(m, &mut s);
    assert_eq!(m.errors(), 0);
    let after = m.sparse_stats();
    assert!(after.heap_bytes <= small.heap_bytes + MIB, "no heap beyond a shared one was made: {small:?} {after:?}");
    // A texture of the first one's size takes the spare 4 MiB heap again,
    // or a new one if it was released: never both.
    let Some(v) = sparse_texture(m, format::mtl::RGBA8_UNORM, 1024, 1, 11) else { return };
    let mut s = Stream::default();
    s.upload(w.handle, 0, 4096, 4 << 20, v.handle, 0, 0, [0; 3], [1024, 1024, 1]);
    s.barrier();
    s.download(v.handle, 0, 0, [0; 3], [1024, 1, 1], w.handle, 5 << 20, 4096, 4096);
    memory.bytes()[5 << 20..(5 << 20) + 4096].fill(0);
    submit_and_wait(m, &mut s);
    assert_eq!(m.errors(), 0);
    assert!(memory.bytes()[5 << 20..(5 << 20) + 4096].iter().all(|&x| x == 0x5a), "a reused heap holds the new upload");
    let again = m.sparse_stats();
    if again.released == small.released {
        assert_eq!(again.heap_bytes, after.heap_bytes, "the spare heap of that size was reused: {after:?} {again:?}");
    } else {
        assert!(again.heap_bytes <= after.heap_bytes + 256 * TILE, "one heap at most is made again: {after:?} {again:?}");
    }
    m.release(v.handle);
    m.release(u.handle);
    m.release(w.handle);
}

/// Tiles of a placement heap keep what the texture they were mapped to
/// last held: a sparse subresource mapped for a write that covers part of
/// it must read zero elsewhere, as an ordinary texture never written does.
/// Then a whole-subresource zero upload with `sparse_unmap` gives its tiles
/// back, it still reads zero, and writing it again maps it again.
#[test]
fn a_partly_written_sparse_subresource_reads_zero_elsewhere_and_unmaps_when_zeroed() {
    let _one_at_a_time = sparse_tests_alone();
    let Some(m) = bridge("a_partly_written_sparse_subresource_reads_zero_elsewhere_and_unmaps_when_zeroed") else { return };
    drain_sparse(m);
    let memory = Memory::new(1 << 20);
    let w = m.wrap(memory.at, memory.len).expect("wrap");
    const IMAGE: u64 = 256 * 256 * 4;
    const BACK: u64 = 512 << 10;
    // Leave stale texels in heap tiles: write a whole mip, then let it go.
    let Some(a) = sparse_texture(m, format::mtl::RGBA8_UNORM, 256, 1, 3) else { return };
    memory.bytes()[..IMAGE as usize].fill(0xab);
    let mut s = Stream::default();
    s.upload(w.handle, 0, 1024, IMAGE, a.handle, 0, 0, [0; 3], [256, 256, 1]);
    submit_and_wait(m, &mut s);
    let mapped = m.sparse_stats().mapped_bytes;
    m.release(a.handle);
    let freed = settle_sparse(m, |st| st.mapped_bytes + 16 * 16384 <= mapped);
    assert_eq!(mapped - freed.mapped_bytes, 16 * 16384, "a released sparse texture's tiles are free again");

    let Some(b) = sparse_texture(m, format::mtl::RGBA8_UNORM, 256, 1, 3) else { return };
    memory.bytes()[..IMAGE as usize].fill(0x11);
    let mut s = Stream::default();
    s.upload(w.handle, 0, 1024, 64 * 1024, b.handle, 0, 0, [0; 3], [256, 64, 1]);
    s.barrier();
    s.download(b.handle, 0, 0, [0; 3], [256, 256, 1], w.handle, BACK, 1024, IMAGE);
    submit_and_wait(m, &mut s);
    assert_eq!(m.errors(), 0);
    let back = &memory.bytes()[BACK as usize..(BACK + IMAGE) as usize];
    assert!(back[..64 * 1024].iter().all(|&x| x == 0x11), "the rows written");
    assert!(back[64 * 1024..].iter().all(|&x| x == 0), "the rest of a newly mapped subresource reads zero, not stale tiles");

    let before = m.sparse_stats();
    memory.bytes()[..IMAGE as usize].fill(0);
    let mut s = Stream::default();
    s.upload(w.handle, 0, 1024, IMAGE, b.handle, 0, 0, [0; 3], [256, 256, 1]);
    s.sparse_unmap(b.handle, 0, 0);
    submit_and_wait(m, &mut s);
    let mut s = Stream::default();
    memory.bytes()[BACK as usize..(BACK + IMAGE) as usize].fill(0xee);
    s.download(b.handle, 0, 0, [0; 3], [256, 256, 1], w.handle, BACK, 1024, IMAGE);
    submit_and_wait(m, &mut s);
    let after = m.sparse_stats();
    assert_eq!(after.unmaps - before.unmaps, 1);
    assert_eq!(before.mapped_bytes - after.mapped_bytes, 16 * 16384, "the 16 tiles of mip 0 went back");
    assert!(memory.bytes()[BACK as usize..(BACK + IMAGE) as usize].iter().all(|&x| x == 0), "unmapped, it reads zero");

    memory.bytes()[..IMAGE as usize].fill(0x22);
    let mut s = Stream::default();
    s.upload(w.handle, 0, 1024, IMAGE, b.handle, 0, 0, [0; 3], [256, 256, 1]);
    s.barrier();
    s.download(b.handle, 0, 0, [0; 3], [256, 256, 1], w.handle, BACK, 1024, IMAGE);
    submit_and_wait(m, &mut s);
    assert_eq!(m.sparse_stats().maps - after.maps, 1, "written again, it is mapped again");
    assert!(memory.bytes()[BACK as usize..(BACK + IMAGE) as usize].iter().all(|&x| x == 0x22));
    assert_eq!(m.errors(), 0);
    m.release(b.handle);
    m.release(w.handle);
}

/// A block-compressed sparse 2D array: slices map on their own, a slice's
/// mip tail (several levels in one tile) reads zero in the levels nothing
/// wrote, and a texture copy into a sparse texture (a GPU write) maps its
/// destination and leaves the rest of it zero.
#[test]
fn a_compressed_sparse_array_maps_slices_tails_and_copy_destinations_alone() {
    let _one_at_a_time = sparse_tests_alone();
    let Some(m) = bridge("a_compressed_sparse_array_maps_slices_tails_and_copy_destinations_alone") else { return };
    drain_sparse(m);
    let Some(t) = sparse_texture(m, format::mtl::BC1_RGBA, 256, 4, 9) else { return };
    let memory = Memory::new(1 << 20);
    let w = m.wrap(memory.at, memory.len).expect("wrap");
    // BC1: 8 bytes a 4 x 4 block. Level 0: 64 x 64 blocks; level 3 (32 x 32): 8 x 8.
    let (row0, image0) = (64u64 * 8, 64u64 * 64 * 8);
    let (row3, image3) = (8u64 * 8, 8u64 * 8 * 8);
    memory.bytes()[..image0 as usize].fill(0x5a);
    memory.bytes()[0x1_0000..0x1_0000 + image3 as usize].fill(0x3c);
    let mut s = Stream::default();
    s.upload(w.handle, 0, row0, image0, t.handle, 0, 2, [0; 3], [256, 256, 1]);
    s.upload(w.handle, 0x1_0000, row3, image3, t.handle, 3, 1, [0; 3], [32, 32, 1]);
    s.barrier();
    // A 64 x 64 texel copy from slice 2 into slice 0 at (64, 64).
    s.copy_texture((t.handle, 0, 2), [0; 3], [64, 64, 1], (t.handle, 0, 0), [64, 64, 0]);
    s.barrier();
    const BACK: u64 = 0x4_0000;
    let reads: [(u32, u32, u32, u64, u64); 6] =
        [(2, 0, 256, row0, image0), (0, 0, 256, row0, image0), (1, 3, 32, row3, image3), (1, 2, 64, 16 * 8, 16 * 16 * 8), (3, 3, 32, row3, image3), (1, 0, 256, row0, image0)];
    let mut at = BACK;
    let mut spans = Vec::new();
    for &(slice, level, n, row, image) in &reads {
        s.download(t.handle, level, slice, [0; 3], [n, n, 1], w.handle, at, row, image);
        spans.push((at as usize, (at + image) as usize));
        at += image;
    }
    memory.bytes()[BACK as usize..at as usize].fill(0xee);
    submit_and_wait(m, &mut s);
    assert_eq!(m.errors(), 0);
    let b = memory.bytes();
    let read = |k: usize| &b[spans[k].0..spans[k].1];
    assert!(read(0).iter().all(|&x| x == 0x5a), "slice 2, level 0: written");
    assert!(read(2).iter().all(|&x| x == 0x3c), "slice 1, level 3 (in the tail): written");
    assert!(read(3).iter().all(|&x| x == 0), "slice 1, level 2: shares nothing written");
    assert!(read(4).iter().all(|&x| x == 0), "slice 3: nothing written");
    assert!(read(5).iter().all(|&x| x == 0), "slice 1, level 0: nothing written");
    // Slice 0, level 0: blocks 16..32 of rows 16..32 hold the copy, the rest zero.
    let copied = read(1);
    for by in 0..64usize {
        for bx in 0..64usize {
            let inside = (16..32).contains(&bx) && (16..32).contains(&by);
            let block = &copied[(by * 64 + bx) * 8..(by * 64 + bx) * 8 + 8];
            assert!(block.iter().all(|&x| x == if inside { 0x5a } else { 0 }), "slice 0 block ({bx}, {by}) after the copy");
        }
    }
    m.release(t.handle);
    m.release(w.handle);
}

/// Through MacBox's own upload path (`MACBOX_TEX_SPARSE=1`): a title
/// texture whose fine mips hold zeros gets memory only for the mips with
/// data, reads as before, and a mip the title clears again gives its
/// memory back.
#[test]
fn a_title_texture_with_empty_fine_mips_maps_only_the_mips_it_fills() {
    let _one_at_a_time = sparse_tests_alone();
    let Some(m) = bridge("a_title_texture_with_empty_fine_mips_maps_only_the_mips_it_fills") else { return };
    drain_sparse(m);
    const RGBA8_UNORM: u32 = 28;
    texture::SPARSE_FOR_TESTS.with(|f| f.set(Some(true)));
    let resource = crate::resource::test_texture_mips(256, 256, RGBA8_UNORM, 0, 9);
    let t = texture::texture(resource).expect("Metal texture");
    texture::SPARSE_FOR_TESTS.with(|f| f.set(None));
    if !t.sparse {
        eprintln!("placement sparse textures are not available here; nothing to check");
        return;
    }
    let (memory, desc) = crate::resource::texture_memory(resource).expect("title memory");
    let len = (0..t.mips as usize).map(|sub| t.span_of(sub).1).max().unwrap();
    // SAFETY: the texture's memory, `len` bytes from its start.
    let bytes = unsafe { std::slice::from_raw_parts_mut(memory.cast_mut(), len) };
    bytes.fill(0);
    for mip in 2..t.mips as usize {
        let (a, b) = t.span_of(mip);
        for (i, x) in bytes[a..b].iter_mut().enumerate() {
            *x = (i % 251) as u8 + 1;
        }
    }
    assert_eq!(desc.mip_levels, 9);
    let out = Memory::new(1 << 20);
    let w = m.wrap(out.at, out.len).unwrap();
    let read = |frame: u64| -> (Vec<u8>, Vec<u8>) {
        let mut s = Stream::default();
        let staging = t.refresh(frame, &mut s);
        s.barrier();
        s.download(t.handle, 0, 0, [0; 3], [256, 256, 1], w.handle, 0, 1024, 256 * 1024);
        s.download(t.handle, 2, 0, [0; 3], [64, 64, 1], w.handle, 0x8_0000, 256, 64 * 256);
        out.bytes().fill(0xee);
        submit_and_wait(m, &mut s);
        drop(staging);
        (out.bytes()[..256 * 1024].to_vec(), out.bytes()[0x8_0000..0x8_0000 + 64 * 256].to_vec())
    };
    let before = m.sparse_stats();
    let (mip0, mip2) = read(1);
    let after = m.sparse_stats();
    assert!(mip0.iter().all(|&x| x == 0), "mip 0 is zero in the title's memory and reads zero");
    assert!(mip2.iter().any(|&x| x != 0), "mip 2 holds the title's texels");
    // 256 x 256 RGBA8 has its tail from mip 3: mip 2 and the tail are mapped, mips 0 and 1 not.
    assert_eq!(after.maps - before.maps, 2, "only the mips with data take memory");
    assert_eq!(m.errors(), 0);
    let (a, b) = t.span_of(2);
    bytes[a..b].fill(0);
    let (_, mip2) = read(2);
    let later = m.sparse_stats();
    assert!(mip2.iter().all(|&x| x == 0), "cleared by the title, mip 2 reads zero");
    assert_eq!(later.unmaps - after.unmaps, 1, "and gives its tile back");
    assert_eq!(m.errors(), 0);
    m.release(w.handle);
}

/// A target over a physical section's memory, as `MACBOX_TARGETS_IN_TITLE=1`
/// makes them: a texture placed in the section's placement heap at the
/// title's bytes.
fn placed(m: &Metal, place: Handle, format: u64, size: u32, offset: u64, limit: u64) -> Option<Object> {
    m.texture(TextureArgs {
        kind: texture::kind::TWO,
        format,
        width: u64::from(size),
        height: u64::from(size),
        usage: 1 | 4 | 0x10,
        storage: 2,
        place,
        place_offset: offset,
        place_limit: limit,
        ..Default::default()
    })
}

/// `MACBOX_TARGETS_IN_TITLE=1`: a colour and a depth target placed in a
/// physical section's heap are drawn into and read like any other, their
/// bytes are in the section's memory within what the title gave them and
/// nowhere else, and a place Metal cannot use (too small, misaligned, past
/// the end, not a section) makes nothing, so the caller makes the target in
/// memory of its own.
#[test]
fn a_target_placed_in_a_section_draws_into_the_sections_memory_and_nowhere_else() {
    let Some(m) = bridge("a_target_placed_in_a_section_draws_into_the_sections_memory_and_nowhere_else") else { return };
    const MIB: usize = 1 << 20;
    let section = m.new_placement_buffer(4 * MIB).expect("a section in a placement heap");
    // SAFETY: the buffer's CPU view, ours until it is released; read only
    // when the GPU is done.
    let title = unsafe { std::slice::from_raw_parts_mut(section.cpu as *mut u8, 4 * MIB) };
    title.fill(0xa5);
    let (size, texels) = (256u32, 256 * 256usize);
    let color = placed(m, section.handle, format::mtl::RGBA8_UNORM, size, MIB as u64, MIB as u64).expect("a colour target in the section");
    let depth =
        placed(m, section.handle, format::mtl::DEPTH32_FLOAT, size, 2 * MIB as u64, MIB as u64).expect("a depth target in the section");

    let memory = Memory::new(MIB);
    let wrapped = m.wrap(memory.at, memory.len).expect("wrap");
    memory.bytes().fill(0xee);
    let errors_before = m.errors();
    let mut s = Stream::default();
    let clear = |texture| stream::Attachment { texture, load: 1, store: 0, ..Default::default() };
    s.pass(&[(clear(color.handle), [1.0, 0.0, 1.0, 1.0])], Some((clear(depth.handle), 0.75)), None, (size, size), 1, 1);
    s.end_pass();
    s.barrier();
    let (row, image) = (u64::from(size) * 4, (texels * 4) as u64);
    s.download(color.handle, 0, 0, [0; 3], [size, size, 1], wrapped.handle, 0, row, image);
    s.download(depth.handle, 0, 0, [0; 3], [size, size, 1], wrapped.handle, image, row, image);
    submit_and_wait(m, &mut s);
    assert_eq!(m.errors(), errors_before, "drawing into placed targets made GPU errors");
    let words = memory.words();
    assert!(words[..texels].iter().all(|&x| x == 0xffff_00ff), "the colour target reads what was drawn: {:#x}", words[0]);
    assert!(words[texels..2 * texels].iter().all(|&x| x == 0.75f32.to_bits()), "the depth target reads what was drawn");

    // The section's memory: untouched outside the two megabytes given.
    assert!(title[..MIB].iter().all(|&x| x == 0xa5), "bytes before the colour target changed");
    assert!(title[3 * MIB..].iter().all(|&x| x == 0xa5), "bytes after the depth target changed");
    // Inside, Metal's bytes: every colour texel is there once (a5 is not in
    // the clear value); a cleared depth target is held packed, so only
    // some of its megabyte changes.
    let changed = |range: std::ops::Range<usize>| title[range].iter().filter(|&&x| x != 0xa5).count();
    assert!(changed(MIB..2 * MIB) >= texels * 4, "the colour target's texels are in the section: {}", changed(MIB..2 * MIB));
    assert!(changed(2 * MIB..3 * MIB) > 0, "the depth target's bytes are in the section");

    // Places Metal cannot use make nothing.
    let rgba = format::mtl::RGBA8_UNORM;
    assert!(placed(m, section.handle, rgba, size, MIB as u64, 4096).is_none(), "less room than Metal's size");
    assert!(placed(m, section.handle, rgba, size, MIB as u64 + 1, MIB as u64).is_none(), "a misaligned offset");
    assert!(placed(m, section.handle, rgba, size, (4 * MIB - 65536) as u64, MIB as u64).is_none(), "past the section's end");
    let plain = m.new_buffer(MIB).expect("a buffer in no placement heap");
    assert!(placed(m, plain.handle, rgba, size, 0, MIB as u64).is_none(), "no section and no linear row");
    // And the same texture is then made in memory of its own.
    let own = m
        .texture(TextureArgs {
            kind: texture::kind::TWO,
            format: rgba,
            width: u64::from(size),
            height: u64::from(size),
            usage: 1 | 4 | 0x10,
            storage: 2,
            ..Default::default()
        })
        .expect("the target in memory of its own");
    assert_eq!(m.errors(), errors_before);
    for handle in [own.handle, color.handle, depth.handle, plain.handle, wrapped.handle, section.handle] {
        m.release(handle);
    }
}

/// `MACBOX_TARGETS_SCATTERED=1`: a linear texture over title memory wrapped
/// with no copy is drawn into, and the title's memory then holds its rows.
#[test]
fn a_linear_target_over_wrapped_title_memory_draws_into_that_memory() {
    let Some(m) = bridge("a_linear_target_over_wrapped_title_memory_draws_into_that_memory") else { return };
    const MIB: usize = 1 << 20;
    let title = Memory::new(2 * MIB);
    title.bytes().fill(0xa5);
    let over = m.wrap(title.at, title.len).expect("wrap");
    let size = 256u32;
    let linear = |row: u64, limit: u64| {
        m.texture(TextureArgs {
            kind: texture::kind::TWO,
            format: format::mtl::RGBA8_UNORM,
            width: u64::from(size),
            height: u64::from(size),
            usage: 1 | 4 | 0x10,
            storage: 2,
            place: over.handle,
            place_offset: 65536,
            place_limit: limit,
            place_row: row,
            ..Default::default()
        })
    };
    assert!(linear(0, MIB as u64).is_none(), "no row: not a linear texture");
    assert!(linear(u64::from(size) * 4, 4096).is_none(), "less room than its rows");
    let t = linear(u64::from(size) * 4, MIB as u64).expect("a linear target over the wrap");
    let errors_before = m.errors();
    let mut s = Stream::default();
    let clear = stream::Attachment { texture: t.handle, load: 1, store: 0, ..Default::default() };
    s.pass(&[(clear, [1.0, 0.0, 1.0, 1.0])], None, None, (size, size), 1, 1);
    s.end_pass();
    submit_and_wait(m, &mut s);
    assert_eq!(m.errors(), errors_before, "drawing into the linear target made GPU errors");
    let bytes = title.bytes();
    assert!(bytes[..65536].iter().all(|&x| x == 0xa5), "bytes before the target changed");
    let texels = (size * size * 4) as usize;
    // Rows of 1024 bytes need no padding: the image is contiguous.
    assert!(bytes[65536..65536 + texels].as_chunks::<4>().0.iter().all(|p| *p == [0xff, 0, 0xff, 0xff]), "the title's memory holds the rows drawn");
    assert!(bytes[65536 + MIB..].iter().all(|&x| x == 0xa5), "bytes after what the title gave changed");
    m.release(t.handle);
    m.release(over.handle);
}
