//! `macbox`: the command-line front end.
//!
//! Every command reads the user's own files and writes only to stdout or to
//! the user's cache directory (outside the repository).

mod census;
mod inspect;
mod package;
mod precompile;
mod replay;
mod run;
mod shader;
#[cfg(windows)]
mod translate;

use std::num::NonZeroUsize;
use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};

#[derive(Parser)]
#[command(
    name = "gdk-run",
    version,
    about = "General-purpose Xbox Series X|S (GDK) compatibility runtime"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Summarise one PE image: headers, sections, imports, TLS, build id.
    Inspect {
        file: PathBuf,
        /// List every imported function.
        #[arg(long)]
        imports: bool,
        /// List every exported function.
        #[arg(long)]
        exports: bool,
    },
    /// Aggregate the imports of every PE image under the given paths and
    /// show which ones our runtime covers. Defaults to the configured
    /// game and test-title directories.
    Census {
        paths: Vec<PathBuf>,
        /// Do not count host pass-through as covered.
        #[arg(long)]
        strict: bool,
        /// List every missing `dll!function`, most used first.
        #[arg(long)]
        missing: bool,
    },
    /// List the `dll!export` pairs an import library describes.
    LibExports {
        lib: PathBuf,
        /// List every export, not just per-DLL counts.
        #[arg(long)]
        list: bool,
    },
    /// Find standalone DXBC/DXIL shader containers in files or directories
    /// and report their layout.
    ShaderInfo {
        paths: Vec<PathBuf>,
        /// Print one line per container found.
        #[arg(long)]
        verbose: bool,
        /// Also list the decoded native instructions (implies --verbose).
        #[arg(long)]
        disasm: bool,
    },
    /// Run every standalone DXBC/DXIL shader container found through the
    /// translator and report what it cannot handle yet.
    Translate {
        paths: Vec<PathBuf>,
        /// Check emitted DXIL with dxil.dll's validator (`MACBOX_DXIL`,
        /// else the newest Windows SDK's).
        #[arg(long)]
        validate: bool,
        /// Also create a host D3D12 pipeline for each emitted shader.
        #[arg(long)]
        pipelines: bool,
        /// Print one line per program and outcome.
        #[arg(long)]
        list: bool,
        /// Translate for a host whose waves have at most 32 lanes (NVIDIA,
        /// Intel, Apple Silicon): wave64 compute programs in halves.
        /// With `--pipelines`, set by the GPU that makes them.
        #[arg(long, conflicts_with = "cache")]
        wave32: bool,
        /// Positive worker thread count (default: every logical core).
        #[arg(long)]
        jobs: Option<NonZeroUsize>,
        /// Only translate into the shader cache `run` reads (the warm-up):
        /// every container found, once, nothing else checked or listed.
        #[arg(long, conflicts_with_all = ["validate", "list"])]
        cache: bool,
    },
    /// Prepare, map and bind a title executable; with --execute, run it.
    Run {
        exe: PathBuf,
        /// What unimplemented imports do when called.
        #[arg(long, value_enum, default_value_t = Unimplemented::Trap)]
        unimplemented: Unimplemented,
        /// Disable host pass-through (everything must be implemented by us).
        #[arg(long)]
        strict: bool,
        /// Actually start the title. Without it, stop after binding.
        #[arg(long)]
        execute: bool,
        /// The console model the title sees (device type, memory).
        #[arg(long, value_enum, default_value_t = Console::SeriesS)]
        console: Console,
        /// Arguments for the title, after `--` (it reads the whole command
        /// line; a title that relaunches itself passes some).
        #[arg(last = true)]
        title_args: Vec<String>,
    },
    /// Make every pipeline earlier runs drew with (the pipeline book) into
    /// the shader, IR and pipeline caches before a run, on every core.
    /// Exit status: 0 done, 3 nothing recorded yet, 4 cut short.
    Precompile {
        /// Worker threads (default: every logical core).
        #[arg(long)]
        jobs: Option<NonZeroUsize>,
        /// A file to keep `<done> <total>` in while it runs (`done` at the end).
        #[arg(long)]
        progress: Option<PathBuf>,
        /// Seconds after which no new pipeline is started.
        #[arg(long, default_value_t = 900)]
        limit: u64,
    },
    /// Make every shader in the title's shader package ready before a run:
    /// translated into the shader cache, compute shaders made into Metal
    /// pipelines, vertex, pixel and mesh shaders converted to Metal IR.
    /// Exit status: 0 done, 3 no shaders found, 4 cut short.
    PrecompilePackage {
        /// The shader package (an archive of the title's).
        #[arg(long)]
        package: PathBuf,
        /// Worker threads (default: every logical core).
        #[arg(long)]
        jobs: Option<NonZeroUsize>,
        /// A file to keep `<done> <total> 0 package` in while it runs (`done` at the end).
        #[arg(long)]
        progress: Option<PathBuf>,
        /// Seconds after which no new shader is started.
        #[arg(long, default_value_t = 3600)]
        limit: u64,
        /// A file noting what a finished pass was made for; a pass for the
        /// same translator and caches then returns at once.
        #[arg(long)]
        stamp: Option<PathBuf>,
        /// Run even if the stamp says it is done.
        #[arg(long)]
        force: bool,
        /// Only carve the package and count it (any host).
        #[arg(long)]
        check: bool,
        /// With `--check`: a file to list each distinct container's BLAKE3 in.
        #[arg(long, requires = "check")]
        hashes: Option<PathBuf>,
    },
    /// Run a captured frame's GPU work again without the title, with what
    /// it costs and experiments on it (docs/replay.md).
    Replay(Box<replay::Replay>),
    /// Show the resolved configuration and check it.
    Config,
    /// Check the host D3D12 device for mesh shaders and shader model 6.6.
    GpuCheck,
}

#[derive(Clone, Copy, ValueEnum)]
enum Unimplemented {
    Trap,
    Zero,
}

#[derive(Clone, Copy, ValueEnum)]
enum Console {
    SeriesX,
    SeriesS,
}

/// Diagnostics: the heap bytes Rust code holds, for the statistics.
#[cfg(all(windows, feature = "diagnostics"))]
#[global_allocator]
static ALLOC: gdk_gpu::CountingAlloc = gdk_gpu::CountingAlloc;

/// mac: the heap Rust code allocates from in a plain build: mimalloc's
/// per-thread heaps, which take no lock of Wine's one process heap and give
/// freed pages back to the system (the `MIMALLOC_*` defaults in
/// `tools/macos/run.sh` purge them at once), so bursts of shader
/// translation, descriptor sync and streaming do not leave gigabytes of
/// freed heap resident. `MACBOX_MIMALLOC=0` keeps the system heap.
#[cfg(all(windows, not(feature = "diagnostics")))]
#[global_allocator]
static ALLOC: heap::Heap = heap::Heap;

/// Whether `MACBOX_MIMALLOC` (its bytes, if set) asks for mimalloc: unless it
/// is `0`.
#[cfg_attr(not(all(windows, not(feature = "diagnostics"))), allow(dead_code))]
fn mimalloc_wanted(value: Option<&[u8]>) -> bool {
    value != Some(b"0")
}

#[cfg(all(windows, not(feature = "diagnostics")))]
mod heap {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::sync::atomic::{AtomicU8, Ordering};

    /// mimalloc or the system heap, chosen once at the first allocation,
    /// before any block exists, so a block always goes back to the
    /// allocator that made it.
    pub(crate) struct Heap;

    /// 0: not chosen yet; 1: mimalloc; 2: the system heap.
    static KIND: AtomicU8 = AtomicU8::new(0);

    unsafe extern "C" {
        /// The C runtime's environment (no Rust allocation).
        fn getenv(name: *const std::ffi::c_char) -> *const std::ffi::c_char;
    }

    #[inline]
    fn mi() -> bool {
        match KIND.load(Ordering::Acquire) {
            1 => true,
            2 => false,
            _ => choose(),
        }
    }

    #[cold]
    fn choose() -> bool {
        // SAFETY: a NUL-terminated name; the C runtime is up before Rust code runs.
        let v = unsafe { getenv(c"MACBOX_MIMALLOC".as_ptr()) };
        // SAFETY: a NUL-terminated string of the environment, read at once.
        let bytes = (!v.is_null()).then(|| unsafe { std::ffi::CStr::from_ptr(v) }.to_bytes());
        let want = if super::mimalloc_wanted(bytes) { 1 } else { 2 };
        match KIND.compare_exchange(0, want, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => want == 1,
            Err(chosen) => chosen == 1,
        }
    }

    // SAFETY: every call goes unchanged to one allocator, the same for the
    // whole process (`KIND` never changes once set).
    unsafe impl GlobalAlloc for Heap {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            // SAFETY: the caller's layout, passed on.
            unsafe { if mi() { mimalloc::MiMalloc.alloc(layout) } else { System.alloc(layout) } }
        }

        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            // SAFETY: as above.
            unsafe { if mi() { mimalloc::MiMalloc.alloc_zeroed(layout) } else { System.alloc_zeroed(layout) } }
        }

        unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
            // SAFETY: a block of this allocator, with its layout.
            unsafe { if mi() { mimalloc::MiMalloc.dealloc(p, layout) } else { System.dealloc(p, layout) } }
        }

        unsafe fn realloc(&self, p: *mut u8, layout: Layout, size: usize) -> *mut u8 {
            // SAFETY: as above.
            unsafe { if mi() { mimalloc::MiMalloc.realloc(p, layout, size) } else { System.realloc(p, layout, size) } }
        }
    }
}

fn main() -> Result<()> {
    gdk_core::logging::init("info");
    // The audio recorder `run` starts for `MACBOX_AUDIO_CAPTURE`.
    #[cfg(all(windows, feature = "diagnostics"))]
    if gdk_hle::modules::audio::capture::child() {
        return Ok(());
    }
    let cli = Cli::parse();
    match cli.command {
        Command::Inspect {
            file,
            imports,
            exports,
        } => inspect::run(&file, imports, exports),
        Command::Census {
            paths,
            strict,
            missing,
        } => census::run(paths, strict, missing),
        Command::LibExports { lib, list } => inspect::lib_exports(&lib, list),
        Command::ShaderInfo {
            paths,
            verbose,
            disasm,
        } => shader::run(paths, verbose || disasm, disasm),
        Command::Translate {
            paths,
            jobs,
            cache: true,
            ..
        } => {
            #[cfg(windows)]
            {
                translate::warm(paths, jobs.map(NonZeroUsize::get))
            }
            #[cfg(not(windows))]
            {
                let _ = (paths, jobs);
                anyhow::bail!("translate needs a Windows host for now")
            }
        }
        Command::Translate {
            paths,
            validate,
            pipelines,
            list,
            jobs,
            cache: false,
            wave32,
        } => {
            #[cfg(windows)]
            {
                translate::run(
                    paths,
                    validate,
                    pipelines,
                    list,
                    jobs.map(NonZeroUsize::get),
                    wave32,
                )
            }
            // Translation checks shaders with the Windows DXC host, which
            // other hosts do not have yet.
            #[cfg(not(windows))]
            {
                let _ = (paths, validate, pipelines, list, jobs, wave32);
                anyhow::bail!("translate needs a Windows host for now")
            }
        }
        Command::Run {
            exe,
            unimplemented,
            strict,
            execute,
            console,
            title_args: _,
        } => {
            let code = run::run(&exe, unimplemented, strict, execute, console)?;
            if code != 0 {
                // Preserve all 32 bits of the Windows process status.
                std::process::exit(code as i32);
            }
            Ok(())
        }
        Command::Precompile { jobs, progress, limit } => {
            let code = precompile::run(jobs.map(NonZeroUsize::get), progress, limit)?;
            if code != 0 {
                std::process::exit(code);
            }
            Ok(())
        }
        Command::PrecompilePackage { package, jobs, progress, limit, stamp, force, check, hashes } => {
            let jobs = jobs.map(NonZeroUsize::get);
            let code = if check {
                let all = std::thread::available_parallelism().map_or(4, NonZeroUsize::get);
                package::check(&package, hashes.as_deref(), jobs.unwrap_or(all))?
            } else {
                package::run(&package, jobs, progress, limit, stamp, force)?
            };
            if code != 0 {
                std::process::exit(code);
            }
            Ok(())
        }
        Command::Replay(options) => replay::run(*options),
        Command::Config => show_config(),
        Command::GpuCheck => gpu_check(),
    }
}

#[cfg(windows)]
fn gpu_check() -> Result<()> {
    let support = gdk_gpu::host_mesh_support()
        .ok_or_else(|| anyhow::anyhow!("could not initialise MacBox's D3D12 host"))?;
    let status = |feature| match feature {
        Some(true) => "supported",
        Some(false) => "unsupported",
        None => "query failed",
    };
    println!("Mesh shaders: {}", status(support.mesh_shaders));
    println!("Shader model 6.6: {}", status(support.shader_model_6_6));
    anyhow::ensure!(
        support.supported(),
        "could not confirm both mesh pipeline requirements"
    );
    Ok(())
}

#[cfg(not(windows))]
fn gpu_check() -> Result<()> {
    anyhow::bail!(
        "gpu-check requires the Windows build of MacBox. On macOS run tools/macos/run.sh gpu-check"
    )
}

fn show_config() -> Result<()> {
    let cfg = gdk_core::Config::load()?;
    let status = |p: &Option<PathBuf>| match p {
        Some(p) if p.exists() => format!("{}", p.display()),
        Some(p) => format!("{}  (does not exist)", p.display()),
        None => "(not set)".to_owned(),
    };
    println!(
        "config file : {}",
        cfg.source
            .as_ref()
            .map_or("(none)".into(), |p| p.display().to_string())
    );
    println!("game_dir    : {}", status(&cfg.game_dir));
    println!("cache_dir   : {}", cfg.cache_dir.display());
    println!("data_dir    : {}", cfg.data_dir.display());
    println!("fidelityfx  : {}", status(&cfg.fidelityfx_dir));
    for t in &cfg.test_titles {
        println!("test_title  : {}", status(&Some(t.clone())));
    }
    check_policy(&cfg)
}

/// Reports each configured path the asset policy refuses, and fails if
/// there is one, so that `macbox config` exits nonzero.
fn check_policy(cfg: &gdk_core::Config) -> Result<()> {
    let mut violations = 0;
    for p in cfg
        .game_dir
        .iter()
        .chain(&cfg.test_titles)
        .chain([&cfg.cache_dir, &cfg.data_dir])
    {
        if let Err(e) = gdk_core::ensure_outside_repo(p) {
            println!("POLICY VIOLATION: {e}");
            violations += 1;
        }
    }
    anyhow::ensure!(
        violations == 0,
        "{violations} configured path(s) violate the asset policy"
    );
    Ok(())
}

/// Paths given on the command line, or the configured game + test titles.
pub(crate) fn default_paths(paths: Vec<PathBuf>) -> Result<Vec<PathBuf>> {
    if !paths.is_empty() {
        return Ok(paths);
    }
    let cfg = gdk_core::Config::load()?;
    let all: Vec<PathBuf> = cfg.game_dir.into_iter().chain(cfg.test_titles).collect();
    anyhow::ensure!(
        !all.is_empty(),
        "no paths given and none configured (see macbox.example.toml)"
    );
    Ok(all)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::check_policy;

    #[test]
    fn run_defaults_to_series_s_and_accepts_series_x() {
        use clap::Parser;
        use super::{Cli, Command, Console};

        let default = Cli::try_parse_from(["gdk-run", "run", "probe.exe"]).unwrap();
        assert!(matches!(default.command, Command::Run { console: Console::SeriesS, .. }));
        let explicit = Cli::try_parse_from(["gdk-run", "run", "probe.exe", "--console", "series-x"]).unwrap();
        assert!(matches!(explicit.command, Command::Run { console: Console::SeriesX, .. }));
    }

    #[test]
    fn precompile_package_takes_a_package_and_check_takes_hashes() {
        use super::{Cli, Command};
        use clap::Parser;
        use std::path::PathBuf;
        let p = Cli::try_parse_from(["gdk-run", "precompile-package", "--package", "a.rpf", "--stamp", "s"]).unwrap();
        let Command::PrecompilePackage { package, limit, stamp, force, check, .. } = p.command else {
            panic!("not precompile-package")
        };
        assert_eq!((package, limit, stamp, force, check), (PathBuf::from("a.rpf"), 3600, Some(PathBuf::from("s")), false, false));
        assert!(Cli::try_parse_from(["gdk-run", "precompile-package"]).is_err());
        assert!(Cli::try_parse_from(["gdk-run", "precompile-package", "--package", "a", "--hashes", "h"]).is_err());
        assert!(Cli::try_parse_from(["gdk-run", "precompile-package", "--package", "a", "--check", "--hashes", "h"]).is_ok());
    }

    #[test]
    fn precompile_takes_jobs_progress_and_a_limit() {
        use clap::Parser;
        use super::{Cli, Command};

        let default = Cli::try_parse_from(["gdk-run", "precompile"]).unwrap();
        assert!(matches!(default.command, Command::Precompile { jobs: None, progress: None, limit: 900 }));
        let set = Cli::try_parse_from(["gdk-run", "precompile", "--jobs", "6", "--progress", "p.txt", "--limit", "60"]).unwrap();
        let Command::Precompile { jobs, progress, limit } = set.command else { panic!("not precompile") };
        assert_eq!((jobs.map(|j| j.get()), limit), (Some(6), 60));
        assert_eq!(progress, Some(PathBuf::from("p.txt")));
        assert!(Cli::try_parse_from(["gdk-run", "precompile", "--jobs", "0"]).is_err());
    }

    fn outside() -> PathBuf {
        std::env::temp_dir().join("macbox-config-test")
    }

    #[test]
    fn mimalloc_is_the_heap_unless_the_switch_is_zero() {
        assert!(super::mimalloc_wanted(None));
        assert!(super::mimalloc_wanted(Some(b"1")));
        assert!(super::mimalloc_wanted(Some(b"")));
        assert!(!super::mimalloc_wanted(Some(b"0")));
    }

    #[test]
    fn config_check_passes_paths_outside_the_repository() {
        let cfg = gdk_core::Config {
            cache_dir: outside().join("cache"),
            data_dir: outside().join("data"),
            ..Default::default()
        };
        assert!(check_policy(&cfg).is_ok());
    }

    #[test]
    fn config_check_fails_a_path_inside_the_repository() {
        let cfg = gdk_core::Config {
            game_dir: Some(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("game")),
            cache_dir: outside().join("cache"),
            data_dir: outside().join("data"),
            ..Default::default()
        };
        let err = check_policy(&cfg).unwrap_err();
        assert!(err.to_string().contains("1 configured path"), "{err}");
    }
}
