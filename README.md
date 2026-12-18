# Troy

An experiment in running demanding Xbox Series X|S (GDK) software on Apple Silicon Macs, M1 in particular.

Troy is a fork of [MacBox GDK](https://github.com/0xjohnnydev/macbox-gdk), a compatibility layer that combines a PE loader, console runtime libraries, an RDNA2-to-DXIL shader recompiler and a native Apple Metal backend. Internal names (`MACBOX_*` switches, `gdk-*` crates, `gdk-run.exe`) keep the MacBox spelling so existing setups still work.

**Status: no longer developed.** It is published so others can use the findings. It boots and renders a large, modern title on an M1 Max, but not at a speed worth playing at.

This repository contains no game files, keys, screenshots or title-specific patches. You supply your own unencrypted executable.

## Where it ended up

Measured on one machine, an M1 Max with 64 GB, with the Series S profile (1280x720 render, upscaled) and ray tracing on:

| | Result |
|---|---|
| Heavy scenes | about 12 to 14 FPS |
| GPU time in heavy scenes | about 75 ms a frame (30 FPS needs 33 ms) |
| Memory | about 19 GB on average, 21 GB at peak |

The GPU is the limit: it was busy about 89% of the time in a Metal System Trace, while the CPU had room to spare.

### Known problems

- **Saves are unproven.** Save files are read and written, but a new story save was never seen being written and loaded back.
- **Striped shading at some silhouettes.** The cause is known (see below); no fix is included.
- **`MACBOX_HALVES_DUAL=2` can hang the GPU.** One run with it ended in a GPU timeout and then a kernel panic. It is off by default. Do not use it.
- **`MACBOX_METAL_RC_OVERLAP=1` and `MACBOX_METAL_PREFRAG_OVERLAP=1` can lose decals.** Both are off by default.

## What this fork adds

- **Stability:** Wine server sync (`WINEMSYNC=0`) is the default. `msync` lost wakeups, which showed up as a hang at boot, a 20 to 30 second freeze while loading a save, and a crash when that freeze ran long.
- **Shader preparation:** pipelines recorded in earlier runs are compiled before the title starts, and the caches carry over between launches.
- **Exact wave64 on 32-wide SIMD:** a dual-lane rewrite (`MACBOX_HALVES_DUAL=1`, off by default) for compute programs that could only be approximated before.
- **Direct shader backend:** an experimental MSL emitter for compute programs that skips Apple's shader converter (`MACBOX_SHADER_BACKEND=msl`, off by default).
- **Mac input and windowing:** mouse capture, trackpad, full screen and the usual shortcuts.
- **Diagnostics:** a dispatch dump, barrier and render-pass censuses, a stall profiler and a benchmark report script.

Most switches are described in [docs/macos.md](docs/macos.md).

## What we learned

These may save you time if you work on something similar.

- **Lower resolution barely helps.** Going from 1280x720 to 960x540 took GPU time from 75 to 69 ms. About 61 ms did not depend on render size.
- **A compute barrier on an M1 costs about 8 µs, whatever it names.** Barriers for a single resource, full barriers and a serial encoder all measured the same. With about 560 a frame that is 4.5 ms, and only about 5% of them could be dropped safely.
- **The heaviest shaders hit the register limit.** They sit at the 124-register cap, most of them spilling to memory. Broadcasting scalar values to relieve it made them 50 to 90% slower.
- **Skipping Apple's shader converter gave the same speed.** On the ten costliest programs, emitting AIR directly came out within about 1% of the converter's total time. That emitter was a separate test and is not in this repository.
- **Wave64 approximations show up at edges.** If a shader asks "is this value the same across the whole wave?" and each 32-lane half answers alone, one half can skip work the other does. That leaves bands 2 or 4 pixels tall along silhouettes.
- **Compare runs from the first gameplay frame, not from launch.** Loading time drifts by minutes between runs, and that difference can look like a performance change.
- **Profiling with one encoder per shader misleads.** It makes tiny dispatches look expensive.

## Quick start

You need an Apple Silicon Mac on macOS 15 or later, Rosetta 2 (`softwareupdate --install-rosetta`), the Xcode Command Line Tools, Homebrew, and Apple's [Game Porting Toolkit](https://developer.apple.com/download/all/?q=game%20porting%20toolkit).

Build the runtime and toolchain:

```bash
GPTK_DMG=/path/to/Game_Porting_Toolkit.dmg ./setup.sh
```

Run a title:

```bash
tools/macos/run.sh run --execute /path/to/your/title/executable.exe
```

Always start through `run.sh`. It sets the configuration this was tested with, and running `gdk-run.exe` directly skips it. Keep title files, caches and saves outside this repository. The first launch is slow because it compiles shaders.

Some useful switches, set before the command:

```bash
MACBOX_CACHE_DIR=/path/to/cache          # where caches go
MACBOX_DATA_DIR=/path/to/saves           # where saves go
MACBOX_FIDELITYFX_METALFX=spatial        # temporal (default), spatial or bilinear
MACBOX_LOG=info MACBOX_METAL_STATS=1     # log per-frame GPU, CPU and memory figures
```

## Testing

```bash
cargo test --workspace        # host unit tests
cargo xtask policy            # asset and compliance checks
tools/macos/test-metal.sh     # synthetic Metal GPU tests under Wine
```

## Documentation

- [docs/macos.md](docs/macos.md): Metal backend, switches and controls
- [docs/architecture.md](docs/architecture.md): crate layout and data flow
- [docs/replay.md](docs/replay.md): single-frame capture and offline replay
- [docs/asset-policy.md](docs/asset-policy.md): what may and may not be in this repository
- [DEVELOPING.md](DEVELOPING.md) and [CONTRIBUTING.md](CONTRIBUTING.md): working on the code

## Credits

Built on [MacBox GDK](https://github.com/0xjohnnydev/macbox-gdk) by 0xjohnnydev and its contributors. Parts are ported from [larp](https://github.com/gamingwithhomie/larp) and [Darner](https://github.com/tyr0nsur/Darner); the files concerned say so. For the origins of other components, see [docs/provenance.md](docs/provenance.md).

## License

Anyone may use, change and share this, including commercially, under GPL-3.0-or-later: if you distribute a modified version, share its source under the same terms. See [LICENSE](LICENSE) and [docs/provenance.md](docs/provenance.md).
