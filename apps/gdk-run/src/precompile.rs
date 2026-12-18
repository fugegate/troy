//! `macbox precompile`: the pipelines earlier runs used, then the others the
//! title created, made into the caches before a run
//! (`gdk_gpu::pipeline::precompile`). `tools/macos/run.sh` runs it before the
//! title when the caches may be cold.

use std::path::PathBuf;

use anyhow::Result;

/// Runs the pass; the process's exit status: 0 done (pipelines only created
/// may be left to the run), 3 nothing recorded, 4 cut short before every
/// pipeline a run used was made.
#[cfg(windows)]
pub fn run(jobs: Option<usize>, progress: Option<PathBuf>, limit: u64) -> Result<i32> {
    use std::io::Write;
    let cfg = gdk_core::Config::load()?;
    let shaders = cfg.cache_subdir("shaders")?;
    let dir = shaders.with_file_name("pipelines");
    gdk_hle::modules::d3d12x::use_shader_cache(shaders);
    if let Some(p) = &progress {
        gdk_core::ensure_outside_repo(p)?;
    }
    let jobs = jobs.unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()));
    let started = std::time::Instant::now();
    let write = |text: &str| {
        if let Some(p) = &progress {
            let _ = std::fs::write(p, text);
        }
    };
    let last = std::sync::Mutex::new(std::time::Instant::now());
    let report = gdk_gpu::pipeline::precompile::run(&dir, jobs, std::time::Duration::from_secs(limit), &|p| {
        // `done total used`: the window tells the scenes already seen (the
        // first `used`) from the rest of the title's pipelines.
        write(&format!("{} {} {}\n", p.done, p.total, p.used));
        let mut last = last.lock().unwrap_or_else(|e| e.into_inner());
        if last.elapsed().as_secs() >= 5 && p.total > 0 {
            *last = std::time::Instant::now();
            let phase = if p.done < p.used { "pipelines runs used" } else { "pipelines the title only created" };
            eprintln!(
                "precompile: {} of {} pipelines ({}%; {phase}), {:.0} s",
                p.done,
                p.total,
                p.done * 100 / p.total,
                started.elapsed().as_secs_f64()
            );
        }
    });
    write("done\n");
    let secs = started.elapsed().as_secs_f64();
    println!(
        "precompile     {} pipelines recorded ({} used): {} to make ({} used), {} made by an earlier pass; {} made, {} refused, {} skipped, {} the same Metal pipeline as another, {} unfinished ({} used) in {secs:.1} s on {jobs} threads",
        report.recorded,
        report.used,
        report.planned,
        report.planned_used,
        report.already,
        report.made,
        report.refused,
        report.skipped,
        report.same_metal,
        report.unfinished(),
        report.unfinished_used
    );
    let _ = std::io::stdout().flush();
    // Pipelines only created that the time left over are made by the run's
    // idle workers: not a reason to run the pass again.
    Ok(if report.recorded == 0 {
        3
    } else if report.unfinished_used > 0 {
        4
    } else {
        0
    })
}

#[cfg(not(windows))]
pub fn run(jobs: Option<usize>, progress: Option<PathBuf>, limit: u64) -> Result<i32> {
    let _ = (jobs, progress, limit);
    anyhow::bail!("precompile needs the Windows build of MacBox: on macOS run tools/macos/run.sh precompile")
}
