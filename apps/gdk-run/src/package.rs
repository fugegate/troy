//! `macbox precompile-package`: every shader in the title's shader package
//! made ready before a run (`gdk_gpu::pipeline::package`), once per
//! translator build. `tools/macos/run.sh` runs it before the title when
//! `MACBOX_PRECOMPILE_PACKAGE=1`.
//!
//! With `--stamp`, a pass that finishes writes what it was made for (the
//! translator's `gdk_shader::SOURCE_HASH`, the shader cache's folder, the
//! package's size and `MACBOX_PACKAGE_IDENTITY`, which `run.sh` sets to
//! what the Metal caches depend on); a later pass for the same returns at
//! once. `--check` only carves the package and counts what is in it (on
//! any host), and with `--hashes` lists each distinct container's BLAKE3.

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;

use anyhow::{Context, Result};

/// The package, read whole.
fn read(package: &Path) -> Result<Vec<u8>> {
    std::fs::read(package).with_context(|| format!("reading the shader package {}", package.display()))
}

/// What the pass is made for, as the stamp holds it.
fn identity(cache_dir: &Path, package_len: u64) -> String {
    format!(
        "translator {}\nshader-cache {}\npackage-bytes {package_len}\nidentity {}\nshader-backend {}\n",
        gdk_shader::SOURCE_HASH,
        cache_dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
        std::env::var("MACBOX_PACKAGE_IDENTITY").unwrap_or_default().trim(),
        // mac: the native MSL backend makes other translations and pipelines
        // (`MACBOX_SHADER_BACKEND=msl`; its lists pick programs).
        [
            std::env::var("MACBOX_SHADER_BACKEND").unwrap_or_default(),
            std::env::var("MACBOX_MSL_ONLY").unwrap_or_default(),
            std::env::var("MACBOX_MSL_DENY").unwrap_or_default()
        ]
        .map(|v| v.trim().to_ascii_lowercase())
        .join(";")
    )
}

/// Carves the package and counts it: entries, distinct containers, stages.
pub fn check(package: &Path, hashes: Option<&Path>, jobs: usize) -> Result<i32> {
    let started = std::time::Instant::now();
    let data = read(package)?;
    let scan = gdk_gpu::package::scan(&data);
    let carved = started.elapsed().as_secs_f64();
    let seen = Mutex::new(HashSet::new());
    let stages: Mutex<BTreeMap<&'static str, usize>> = Mutex::new(BTreeMap::new());
    let damaged = std::sync::atomic::AtomicUsize::new(0);
    let unpacked = std::sync::atomic::AtomicU64::new(0);
    gdk_gpu::package::each(&data, &scan.entries, jobs, &AtomicBool::new(false), &|_, bytes| match bytes {
        Err(_) => {
            damaged.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        Ok(b) => {
            if seen.lock().unwrap().insert(*blake3::hash(&b).as_bytes()) {
                unpacked.fetch_add(b.len() as u64, std::sync::atomic::Ordering::Relaxed);
                let stage = gdk_gpu::package::stage(&b).unwrap_or("unknown");
                *stages.lock().unwrap().entry(stage).or_default() += 1;
            }
        }
    });
    let seen = seen.into_inner().unwrap();
    if let Some(path) = hashes {
        gdk_core::ensure_outside_repo(path)?;
        let mut list: Vec<String> = seen.iter().map(|h| blake3::Hash::from(*h).to_hex().to_string()).collect();
        list.sort();
        std::fs::write(path, list.join("\n") + "\n")?;
    }
    println!(
        "package        {} entries carved ({} headers rejected, {} damaged) in {carved:.1} s; {} distinct containers, {:.0} MiB unpacked, in {:.1} s",
        scan.entries.len(),
        scan.rejected,
        damaged.into_inner(),
        seen.len(),
        unpacked.into_inner() as f64 / (1 << 20) as f64,
        started.elapsed().as_secs_f64()
    );
    println!("stages         {:?}", stages.into_inner().unwrap());
    Ok(if scan.entries.is_empty() { 3 } else { 0 })
}

/// Runs the pass; the process's exit status: 0 done (or already done for
/// this translator), 3 no shaders found, 4 cut short.
#[cfg(windows)]
pub fn run(package: &Path, jobs: Option<usize>, progress: Option<PathBuf>, limit: u64, stamp: Option<PathBuf>, force: bool) -> Result<i32> {
    use std::io::Write;
    let cfg = gdk_core::Config::load()?;
    let shaders = cfg.cache_subdir("shaders")?;
    // The shader cache only: no pipeline book (its containers are for the
    // pipelines runs record, and this pass records none).
    let cache_dir = gdk_gpu::shader_cache::use_shader_cache(shaders).context("the shader cache would not open")?;
    for p in [&progress, &stamp].into_iter().flatten() {
        gdk_core::ensure_outside_repo(p)?;
    }
    let package_len = std::fs::metadata(package).map(|m| m.len()).unwrap_or(0);
    let id = identity(&cache_dir, package_len);
    if !force
        && let Some(s) = &stamp
        && std::fs::read_to_string(s).is_ok_and(|t| t == id)
    {
        println!("precompile-package: already done for translator {}", gdk_shader::SOURCE_HASH);
        return Ok(0);
    }
    let jobs = jobs.unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()));
    let started = std::time::Instant::now();
    let data = read(package)?;
    let write = |text: &str| {
        if let Some(p) = &progress {
            let _ = std::fs::write(p, text);
        }
    };
    let last = Mutex::new(std::time::Instant::now());
    let report = gdk_gpu::pipeline::package::run(&data, jobs, std::time::Duration::from_secs(limit), &|p| {
        // `done total used phase`: the window names this pass.
        write(&format!("{} {} 0 package\n", p.done, p.total));
        let mut last = last.lock().unwrap_or_else(|e| e.into_inner());
        if last.elapsed().as_secs() >= 10 && p.total > 0 {
            *last = std::time::Instant::now();
            eprintln!(
                "precompile-package: {} of {} shaders ({}%), {:.0} s",
                p.done,
                p.total,
                p.done * 100 / p.total,
                started.elapsed().as_secs_f64()
            );
        }
    });
    drop(data);
    let secs = started.elapsed().as_secs_f64();
    println!(
        "precompile-package {} entries ({} headers rejected, {} damaged, {} copies): {} distinct shaders, {} translated ({} already cached), {} refused, {} unfinished in {secs:.1} s on {jobs} threads",
        report.entries,
        report.rejected_headers,
        report.damaged,
        report.duplicates,
        report.unique,
        report.translated(),
        report.stages.values().map(|s| s.cached).sum::<usize>(),
        report.refused(),
        report.unfinished
    );
    for (stage, c) in &report.stages {
        println!(
            "  {stage:<14} {:>6} found, {:>6} translated ({} cached), {:>5} refused",
            c.found, c.translated, c.cached, c.refused
        );
    }
    println!(
        "  metal          {} compute pipelines made, {} refused; {} vertex/pixel/mesh IR forms converted, {} refused, {} mesh shaders left to their linked pipelines",
        report.compute_made, report.compute_refused, report.ir_converted, report.ir_refused, report.ir_later
    );
    let mut reasons: Vec<_> = report.reasons.iter().collect();
    reasons.sort_by(|a, b| b.1.cmp(a.1));
    for (why, n) in reasons.iter().take(25) {
        println!("  refused {n:>6}  {why}");
    }
    let mut ir: Vec<_> = report.ir_reasons.iter().collect();
    ir.sort_by(|a, b| b.1.cmp(a.1));
    for (why, n) in ir.iter().take(10) {
        println!("  IR refused {n:>6}  {why}");
    }
    let _ = std::io::stdout().flush();
    write("done\n");
    if report.entries == 0 {
        return Ok(3);
    }
    if report.unfinished > 0 {
        return Ok(4);
    }
    if let Some(s) = &stamp {
        let tmp = s.with_extension("tmp");
        if std::fs::write(&tmp, &id).is_ok() {
            let _ = std::fs::rename(&tmp, s);
        }
    }
    Ok(0)
}

#[cfg(not(windows))]
pub fn run(package: &Path, jobs: Option<usize>, progress: Option<PathBuf>, limit: u64, stamp: Option<PathBuf>, force: bool) -> Result<i32> {
    let _ = (package, jobs, progress, limit, stamp, force, identity);
    anyhow::bail!(
        "precompile-package needs the Windows build of MacBox (on macOS: tools/macos/run.sh precompile-package); --check runs anywhere"
    )
}
