//! Mac, tests only: the MSL backend over containers kept outside the
//! repository.
//!
//! - `MACBOX_MSL_LIST_DIR=<folder>` with `MACBOX_MSL_OUT=<folder>`: each
//!   container's modules as text (`<stem>.<n>.ll.txt`), and the MSL of its
//!   compute program (`<stem>.metal`) or why there is none
//!   (`<stem>.refused`).
//! - `MACBOX_MSL_SCAN_DIR=<folder>` (the pipeline book) with
//!   `MACBOX_MSL_SCAN_OUT=<file>`: one line a compute program, whether the
//!   emitter wrote it and why not; `MACBOX_MSL_SCAN_METAL=<folder>` also
//!   keeps the sources.
//!
//! `MACBOX_MSL_MASK` is the clean-up mask (hex, 49fbf unasked).

use std::io::Write;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::bitcode::msl;
use super::scan_tests::run_options;
use super::{Options, translate_with};

fn mask() -> u32 {
    std::env::var("MACBOX_MSL_MASK")
        .ok()
        .and_then(|v| u32::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok())
        .unwrap_or(0x49fbf)
}

fn options() -> Options {
    Options { msl: true, ..run_options(mask()) }
}

/// Translates `container` with the MSL backend: the source of its compute
/// program, or why there is none.
fn msl_of(container: &[u8]) -> Result<String, String> {
    let _ = msl::take_outcomes();
    let shader = translate_with(container, options()).map_err(|e| format!("translation: {e}"))?;
    let outcomes = msl::take_outcomes();
    // The container keeps the last module finished (the form chosen).
    let has_part = shader.dxil.windows(4).any(|w| w == b"MSL0");
    match outcomes.last() {
        Some(Ok(s)) if has_part => Ok(s.clone()),
        Some(Err(e)) => Err(e.clone()),
        _ => Err("no module".into()),
    }
}

#[test]
fn lists_the_modules_of_a_folder() {
    let (Some(dir), Some(out)) = (std::env::var_os("MACBOX_MSL_LIST_DIR"), std::env::var_os("MACBOX_MSL_OUT")) else {
        return;
    };
    let out = PathBuf::from(out);
    std::fs::create_dir_all(&out).unwrap();
    for e in std::fs::read_dir(dir).unwrap().flatten() {
        let container = std::fs::read(e.path()).unwrap();
        let stem = e.path().file_stem().unwrap().to_string_lossy().into_owned();
        msl::arm_listing(true);
        let made = msl_of(&container);
        let l = msl::take_listings();
        msl::arm_listing(false);
        for (n, l) in l.iter().enumerate() {
            std::fs::write(out.join(format!("{stem}.{n}.ll.txt")), l).unwrap();
        }
        match made {
            Ok(s) => std::fs::write(out.join(format!("{stem}.metal")), s).unwrap(),
            Err(e) => std::fs::write(out.join(format!("{stem}.refused")), e).unwrap(),
        }
    }
}

#[test]
fn scans_a_folder_with_the_msl_backend() {
    let (Some(dir), Some(out)) = (std::env::var_os("MACBOX_MSL_SCAN_DIR"), std::env::var_os("MACBOX_MSL_SCAN_OUT")) else {
        return;
    };
    let keep = std::env::var_os("MACBOX_MSL_SCAN_METAL").map(PathBuf::from);
    if let Some(k) = &keep {
        std::fs::create_dir_all(k).unwrap();
    }
    let mut files = Vec::new();
    let mut folders = vec![PathBuf::from(dir)];
    while let Some(folder) = folders.pop() {
        for e in std::fs::read_dir(&folder).unwrap().flatten() {
            let path = e.path();
            if path.is_dir() {
                folders.push(path);
            } else {
                files.push(path);
            }
        }
    }
    files.sort();
    let file = Mutex::new(std::io::BufWriter::new(std::fs::File::create(out).unwrap()));
    let next = AtomicUsize::new(0);
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let jobs = std::env::var("MACBOX_SCAN_JOBS").ok().and_then(|v| v.parse().ok()).unwrap_or(8usize);
    std::thread::scope(|s| {
        for _ in 0..jobs {
            std::thread::Builder::new()
                .stack_size(256 << 20)
                .spawn_scoped(s, || loop {
                    let n = next.fetch_add(1, Ordering::Relaxed);
                    let Some(path) = files.get(n) else { break };
                    let Ok(container) = std::fs::read(path) else { continue };
                    if !super::scan_tests::is_compute(&container) {
                        continue;
                    }
                    let name = path.file_stem().and_then(|s| s.to_str()).unwrap_or("?").to_owned();
                    let made = std::panic::catch_unwind(|| msl_of(&container)).unwrap_or_else(|_| Err("panic".into()));
                    let line = match &made {
                        Ok(src) => {
                            if let Some(k) = &keep {
                                let _ = std::fs::write(k.join(format!("{name}.metal")), src);
                            }
                            format!("{name}\tok\t{}", src.len())
                        }
                        Err(e) => format!("{name}\trefused\t{}", e.replace(['\t', '\n'], " ")),
                    };
                    writeln!(file.lock().unwrap(), "{line}").unwrap();
                })
                .unwrap();
        }
    });
    std::panic::set_hook(hook);
    file.lock().unwrap().flush().unwrap();
}

/// A compute program's root signature as `gdk-gpu`'s `pipeline::layout`
/// makes it (its order: user data, root CBVs, SRVs, UAVs, the title-memory
/// tables, static samplers, the view-marks pair).
fn compute_layout(t: &super::HostShader) -> super::root::RootLayout {
    use super::root::{Param, ParamKind, RootLayout, RootSampler, Visibility};
    use super::{MEMORY_SPACE, ROOT_CBV_SPACE, SAMPLER_SPACE, USER_DATA_SPACE};
    let mut params = Vec::new();
    let v = Visibility::All;
    let dwords = t.user_data_dwords();
    if dwords > 0 {
        params.push(Param { kind: ParamKind::Constants { dwords }, register: 0, space: USER_DATA_SPACE, visibility: v });
    }
    for (slots, kind) in [(&t.root_cbvs, ParamKind::Cbv), (&t.root_srvs, ParamKind::Srv), (&t.root_uavs, ParamKind::Uav)] {
        for &s in slots {
            params.push(Param { kind, register: u32::from(s), space: ROOT_CBV_SPACE, visibility: v });
        }
    }
    for (used, kind, register) in [
        (t.memory, ParamKind::Srv, 0),
        (t.memory_writes, ParamKind::Uav, 0),
        (t.view_addresses, ParamKind::Srv, 1),
    ] {
        if used {
            params.push(Param { kind, register, space: MEMORY_SPACE, visibility: v });
        }
    }
    let samplers = t
        .static_samplers
        .iter()
        .enumerate()
        .map(|(n, s)| RootSampler { sampler: *s, filter: s.filter_for_host(true), register: n as u32, space: SAMPLER_SPACE, visibility: v })
        .collect();
    if t.view_marks {
        params.push(Param { kind: ParamKind::Srv, register: super::VIEW_MARKS, space: MEMORY_SPACE, visibility: v });
        params.push(Param { kind: ParamKind::Uav, register: super::VIEW_WRITES, space: MEMORY_SPACE, visibility: v });
    }
    RootLayout { params, samplers, flags: RootLayout::flags_for(true) }
}

/// `MACBOX_MSL_RIG_DIR=<containers>`, `MACBOX_MSL_RIG_OUT=<folder>`: for each
/// compute program the emitter writes, `<stem>.dxil` (the DXIL way's
/// container with its root signature), `<stem>.metal` (the source with its
/// prelude) and `<stem>.plan` (what the native rig binds: see
/// tools/macos/msl-rig.m).
#[test]
fn writes_the_exactness_rig_inputs() {
    use super::root::ParamKind;
    let (Some(dir), Some(out)) = (std::env::var_os("MACBOX_MSL_RIG_DIR"), std::env::var_os("MACBOX_MSL_RIG_OUT")) else {
        return;
    };
    let out = PathBuf::from(out);
    std::fs::create_dir_all(&out).unwrap();
    let mut paths: Vec<PathBuf> = std::fs::read_dir(dir).unwrap().flatten().map(|e| e.path()).collect();
    paths.sort();
    for path in paths {
        let Ok(container) = std::fs::read(&path) else { continue };
        if !super::scan_tests::is_compute(&container) {
            continue;
        }
        let stem = path.file_stem().unwrap().to_string_lossy().into_owned();
        let made = msl_of(&container);
        let plan = msl::take_plan();
        let Ok(src) = made else {
            println!("{stem}: refused");
            continue;
        };
        let host = translate_with(&container, run_options(mask())).unwrap();
        let layout = compute_layout(&host);
        let dxil = super::root::with_root_signature(&host.dxil, &layout.serialize()).unwrap();
        let shader = translate_with(&container, options()).unwrap();
        let (threads, _, _) = super::msl::source_of(&shader.dxil).unwrap();
        std::fs::write(out.join(format!("{stem}.dxil")), dxil).unwrap();
        std::fs::write(out.join(format!("{stem}.metal")), format!("{}{src}", msl::prelude(&layout))).unwrap();
        let mut p = format!("threads {} {} {}\n", threads[0], threads[1], threads[2]);
        let mut off = 0u32;
        for prm in &layout.params {
            match prm.kind {
                ParamKind::Constants { dwords } => {
                    p.push_str(&format!("ud {off} {dwords}\n"));
                    off += dwords * 4;
                }
                k => {
                    off = off.next_multiple_of(8);
                    let class = match k {
                        ParamKind::Srv => 0,
                        ParamKind::Uav => 1,
                        _ => 2,
                    };
                    p.push_str(&format!("view {off} {class} {} {}\n", prm.space, prm.register));
                    off += 8;
                }
            }
        }
        if !layout.samplers.is_empty() {
            off = off.next_multiple_of(8);
            p.push_str(&format!("samplers {off} {}\n", layout.samplers.len()));
            for s in &layout.samplers {
                p.push_str(&format!("ssamp {} {}\n", s.register, u8::from(s.filter & 0x80 != 0)));
            }
            off += 8;
        }
        p.push_str(&format!("root {}\n", off.next_multiple_of(16).max(16)));
        let mut seen = std::collections::BTreeSet::new();
        for (idx, sampler, props) in plan {
            let Some(idx) = idx else {
                p.push_str("unknown\n");
                continue;
            };
            if !seen.insert((idx, sampler)) {
                continue;
            }
            if sampler {
                p.push_str(&format!("sheap {idx} {}\n", u8::from(props.0 & 0x8000 != 0)));
            } else {
                p.push_str(&format!("heap {idx} {} {} {}\n", props.0 & 0xff, u8::from(props.0 & 0x1000 != 0), props.1 & 0xff));
            }
        }
        std::fs::write(out.join(format!("{stem}.plan")), p).unwrap();
        println!("{stem}: written");
    }
}
