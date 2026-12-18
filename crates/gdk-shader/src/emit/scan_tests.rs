//! Mac, tests only: a scan of a folder of console shader containers kept
//! outside the repository (`MACBOX_SCAN_DIR=<folder>`: the pipeline book's
//! `pipeline-book` folder, a recording's `containers`). Each compute
//! program (`MACBOX_SCAN_STAGES=all`: every stage) is translated as the
//! Metal backend's runs translate it, once for each clean-up mask of
//! `MACBOX_SCAN_MASKS` (decimal or `0x` hex, separated by commas; `0,31`
//! unasked), and one line a translation goes to `MACBOX_SCAN_OUT` (tab
//! separated; a header names the columns): what the lowering decided about
//! the console's wave and why (`lower::census`), what the module costs as
//! it is written (`bitcode::opt::stats`), and with `MACBOX_SCAN_CHECK=1`
//! whether the passes left the module in SSA form doing what it did
//! (`bitcode::opt::check`). `MACBOX_SCAN_ONLY=<file>` names the containers
//! to look at, one file stem a line; `MACBOX_SCAN_JOBS` the threads (4).
//! `MACBOX_SCAN_FORMS` is a mask of the forms' bits (`clean::FORMS`) added
//! to every mask. `MACBOX_SCAN_DXIL=<folder>` also writes each translation
//! there (`<stem>.<mask>.dxil`). `MACBOX_SCAN_OFF` leaves run options out by
//! name (`exchange`, `walk`, `whole_wave`, `order`, `lds_rounds`, `fast_first`,
//! `local`, `shared_lds`, `wide_loads`, `locks`), to see what each adds.
//!
//! Without `MACBOX_SCAN_DIR` the test passes without looking at anything:
//! the containers are a title's data and no part of this repository.

use std::io::Write;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::bitcode::opt::{check, stats};
use super::lower::census;
use super::{Options, clean, translate_with};
use crate::dxbc::{Container, FourCC};
use crate::native::HwStage;

/// What a run on the Metal backend translates with (`tools/macos/run.sh`'s
/// defaults, `gdk_gpu::shader_cache::runtime_options`), with the clean-up
/// mask `shader_clean`.
pub(super) fn run_options(shader_clean: u32) -> Options {
    Options {
        view_marks: false,
        atomic_locks: true,
        atomic_lock_rounds: true,
        atomic_lock_helpers: true,
        atomic_lock_keys: true,
        early_depth: true,
        host_wave32: true,
        narrow_waves: true,
        halves_local: true,
        halves_shared_lds: true,
        halves_exchange: true,
        uav_size_level0: true,
        halves_walk: true,
        wide_loads: true,
        f16_host: true,
        quad_swap: true,
        lds_rounds: true,
        descriptor_as_data: true,
        halves_whole_wave: true,
        code_table_loads: true,
        halves_order: true,
        shader_clean,
        fast_math: true,
        halves_fast_first: true,
        fast_flush: true,
        ..Default::default()
    }
}

/// The name the Metal bridge's profiler gives a compute pipeline made from
/// `container` (`gdk_gpu::pipeline::metal::stats_key`).
fn stats_key(container: &[u8]) -> u32 {
    const PRIME: u64 = 1_099_511_628_211;
    let mut h: u64 = 14_695_981_039_346_656_037;
    for &b in container.iter().take(4096) {
        h = (h ^ u64::from(b)).wrapping_mul(PRIME);
    }
    (h ^ (container.len() as u64).wrapping_mul(PRIME)) as u32
}

fn number(v: &str) -> Option<u32> {
    let v = v.trim();
    match v.strip_prefix("0x") {
        Some(hex) => u32::from_str_radix(hex, 16).ok(),
        None => v.parse().ok(),
    }
}

/// Mac: whether `container` holds a compute program (`msl_tests`).
pub(super) fn is_compute(container: &[u8]) -> bool {
    stage_of(container) == Some(HwStage::Cs)
}

fn stage_of(container: &[u8]) -> Option<HwStage> {
    let c = Container::parse(container).ok()?;
    let dxil = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC))?;
    crate::native_programs(dxil.data)
        .ok()?
        .into_iter()
        .map(|p| p.stage)
        .find(|s| matches!(s, HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms))
}

const HEADER: &str = "file\tkey\tbytes\tstage\tmask\tresult\tthreads\twave64\tlds_dwords\tlanes_why\tneeds_wave\thalves\t\
refused\tone_wave\tsynced\tlockstep\tsplit_barriers\tuav_order\texchanges\tlane_exchanges\tmemory\tblocks\tinstructions\tbranches\t\
phis\tloops\talive_max\talive_mean\tbitcode\ttable_reads\tbarriers\twave_calls\traw_loads\traw_stores\tbuffer_loads\t\
texture_calls\tatomics\thandles\tbarrier_modes\tcheck\tpeak";

fn line(name: &str, container: &[u8], stage: HwStage, mask: u32, checked: bool, dump: Option<&PathBuf>) -> String {
    check::arm(checked && mask & clean::ALL != 0);
    stats::arm(true);
    census::arm(true);
    let mut options = run_options(mask);
    // `MACBOX_SCAN_OFF`: run options left out, by name.
    for off in std::env::var("MACBOX_SCAN_OFF").unwrap_or_default().split(',') {
        match off.trim() {
            "exchange" => options.halves_exchange = false,
            "walk" => options.halves_walk = false,
            "whole_wave" => options.halves_whole_wave = false,
            "order" => options.halves_order = false,
            "lds_rounds" => options.lds_rounds = false,
            "fast_first" => options.halves_fast_first = false,
            "local" => options.halves_local = false,
            "shared_lds" => options.halves_shared_lds = false,
            "wide_loads" => options.wide_loads = false,
            "locks" => options.atomic_locks = false,
            _ => {}
        }
    }
    // `MACBOX_SCAN_ON`: options off in a run, turned on by name.
    for on in std::env::var("MACBOX_SCAN_ON").unwrap_or_default().split(',') {
        match on.trim() {
            "across" => options.halves_across = true,
            "lds_order" => options.lds_order = true,
            "dual" => options.halves_dual = true,
            _ => {}
        }
    }
    // `MACBOX_SCAN_DECLARE=N`: compute programs declare N x 1 x 1 threads
    // (for the converter's thread limit as a register measure).
    let declare = std::env::var("MACBOX_SCAN_DECLARE").ok().and_then(|v| v.trim().parse::<u32>().ok());
    super::shader::DECLARE.with(|d| d.set(declare.map(|n| [n, 1, 1])));
    let made = std::panic::catch_unwind(|| translate_with(container, options));
    let head = format!("{name}\t{:08x}\t{}\t{stage:?}\t{mask:#x}", stats_key(container), container.len());
    let out = match made {
        Err(_) => format!("{head}\tpanic"),
        Ok(Err(e)) => format!("{head}\trefused: {}", e.to_string().replace(['\t', '\n'], " ")),
        Ok(Ok(shader)) => {
            if let Some(dir) = dump {
                let _ = std::fs::write(dir.join(format!("{name}.{mask:x}.dxil")), &shader.dxil);
            }
            let w = census::take(&shader.dxil).unwrap_or_default();
            let s = stats::take(&shader.dxil).unwrap_or_default();
            let report = check::take(&shader.dxil);
            let verdict = match &report {
                None => "-".to_owned(),
                Some(r) => match (&r.differs, &r.ssa_after, &r.ssa_before) {
                    (Some(d), ..) => format!("DIFFERS {d}").replace(['\t', '\n'], " "),
                    (None, Some(a), None) => format!("SSA {a}").replace(['\t', '\n'], " "),
                    _ if r.cut => "same (cut)".to_owned(),
                    _ => "same".to_owned(),
                },
            };
            let wave_calls = s.calls_like("wave") + s.calls_like("quad");
            let texture = s.calls_like("sample") + s.calls_like("textureLoad") + s.calls_like("textureGather");
            format!(
                "{head}\tok\t{}x{}x{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.1}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{verdict}\t{}",
                w.threads[0],
                w.threads[1],
                w.threads[2],
                u8::from(w.wave64),
                w.lds_dwords,
                w.lanes.unwrap_or("-"),
                u8::from(w.needs_wave),
                u8::from(w.halves),
                w.refused.unwrap_or("-"),
                u8::from(w.one_wave),
                u8::from(w.synced),
                u8::from(w.lockstep),
                w.split_barriers,
                w.uav_order.map_or("-".to_owned(), |o| format!("{}/{}", o[0], o[1])),
                w.exchanges,
                w.lane_exchanges,
                u8::from(w.memory),
                s.blocks,
                s.instructions,
                s.branches,
                s.phis,
                s.loops,
                s.alive_max,
                s.alive_mean,
                s.bitcode_bytes,
                s.table_reads,
                s.calls_of("barrier"),
                wave_calls,
                s.calls_like("rawBufferLoad"),
                s.calls_like("rawBufferStore"),
                s.calls_like("bufferLoad"),
                texture,
                s.calls_like("atomic"),
                s.calls_like("createHandle") + s.calls_like("annotateHandle"),
                if s.barrier_modes.is_empty() {
                    "-".to_owned()
                } else {
                    s.barrier_modes.iter().map(|(m, n)| format!("{m}:{n}")).collect::<Vec<_>>().join(",")
                },
                // What is alive where the most are, the most common first.
                {
                    let mut p: Vec<_> = s.peak.iter().collect();
                    p.sort_by(|a, b| b.1.cmp(a.1));
                    p.iter().map(|(k, n)| format!("{k}={n}")).collect::<Vec<_>>().join(",")
                },
            )
        }
    };
    check::arm(false);
    stats::arm(false);
    census::arm(false);
    out
}

/// The console code of each program in `container`, one instruction a
/// line, to `<dir>/<stem>.s`.
fn list(dir: &std::path::Path, path: &std::path::Path, container: &[u8]) {
    let Ok(c) = Container::parse(container) else { return };
    let Some(part) = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)) else { return };
    let Ok(programs) = crate::native_programs(part.data) else { return };
    let mut text = String::new();
    for p in programs {
        text += &format!("; {:?} wave64={} vgprs={}\n", p.stage, p.wave64, p.vgprs);
        if let Ok(insts) = crate::gfx10::decode(&p.code) {
            for i in insts {
                text += &format!("{:#x}: {}\n", i.offset, i.text(p.wave64));
            }
        }
    }
    let _ = std::fs::create_dir_all(dir);
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("x");
    let _ = std::fs::write(dir.join(format!("{stem}.s")), text);
}

#[test]
fn scans_a_folder_of_containers() {
    let Some(dir) = std::env::var_os("MACBOX_SCAN_DIR") else {
        return;
    };
    let out = std::env::var_os("MACBOX_SCAN_OUT").expect("MACBOX_SCAN_OUT: where the lines go");
    let forms = std::env::var("MACBOX_SCAN_FORMS").ok().and_then(|v| number(&v)).unwrap_or(0);
    let masks: Vec<u32> = std::env::var("MACBOX_SCAN_MASKS")
        .unwrap_or_else(|_| "0,31".to_owned())
        .split(',')
        .filter_map(number)
        .map(|m| m | forms)
        .collect();
    let every_stage = std::env::var("MACBOX_SCAN_STAGES").is_ok_and(|v| v.trim() == "all");
    let checked = std::env::var("MACBOX_SCAN_CHECK").is_ok_and(|v| v.trim() == "1");
    let jobs = std::env::var("MACBOX_SCAN_JOBS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(4usize);
    let dump = std::env::var_os("MACBOX_SCAN_DXIL").map(PathBuf::from);
    if let Some(d) = &dump {
        std::fs::create_dir_all(d).unwrap();
    }
    let only: Option<std::collections::HashSet<String>> = std::env::var_os("MACBOX_SCAN_ONLY")
        .map(|f| std::fs::read_to_string(f).expect("MACBOX_SCAN_ONLY").lines().map(|l| l.trim().to_owned()).collect());
    let mut files = Vec::new();
    let mut folders = vec![PathBuf::from(dir)];
    while let Some(folder) = folders.pop() {
        for e in std::fs::read_dir(&folder).unwrap().flatten() {
            let path = e.path();
            if path.is_dir() {
                folders.push(path);
            } else if only.as_ref().is_none_or(|o| {
                path.file_stem().and_then(|s| s.to_str()).is_some_and(|s| o.contains(s))
            }) {
                files.push(path);
            }
        }
    }
    files.sort();
    let file = Mutex::new(std::io::BufWriter::new(std::fs::File::create(out).unwrap()));
    writeln!(file.lock().unwrap(), "{HEADER}").unwrap();
    let next = AtomicUsize::new(0);
    // A panic in a translation is a line, not noise on the terminal.
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    std::thread::scope(|s| {
        for _ in 0..jobs.max(1) {
            // Deep programs: the lowering recurses over them.
            std::thread::Builder::new()
                .stack_size(256 << 20)
                .spawn_scoped(s, || {
                    loop {
                        let n = next.fetch_add(1, Ordering::Relaxed);
                        let Some(path) = files.get(n) else { break };
                        let Ok(container) = std::fs::read(path) else { continue };
                        let Some(stage) = stage_of(&container) else { continue };
                        // `MACBOX_SCAN_LIST=<folder>`: each program's console
                        // code, one instruction a line (`<stem>.s`).
                        if let Some(d) = std::env::var_os("MACBOX_SCAN_LIST") {
                            list(&PathBuf::from(d), path, &container);
                        }
                        if !every_stage && stage != HwStage::Cs {
                            continue;
                        }
                        let name = path.file_stem().and_then(|s| s.to_str()).unwrap_or("?");
                        let lines: Vec<String> = masks
                            .iter()
                            .map(|&m| line(name, &container, stage, m, checked, dump.as_ref()))
                            .collect();
                        let mut f = file.lock().unwrap();
                        for l in lines {
                            writeln!(f, "{l}").unwrap();
                        }
                    }
                })
                .unwrap();
        }
    });
    std::panic::set_hook(hook);
    file.lock().unwrap().flush().unwrap();
}
