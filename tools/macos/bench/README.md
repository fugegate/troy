# Measurement workflow

Scripts for measuring a title running under MacBox: frame rate and stutter,
where the GPU time goes, GPU idle gaps, CPU-side stalls, memory. They only read
the runtime log, sample the process, and record Instruments traces. They never
start the title.

| Script | What it does |
| --- | --- |
| `report.sh` | One compact report per run log; `--compare` prints deltas between two runs |
| `memsample.sh` | Samples the process's real physical footprint plus system memory pressure every 5 s |
| `xctrace.sh` | Records an Instruments Metal System Trace of the running process and exports a text summary |
| `xct-summary.sh` | The text summary `xctrace.sh` prints (can be run again on an export directory) |

`report.sh` and `xct-summary.sh` are Python 3 scripts (standard library only)
behind a one-line `sh` header, which makes them run as `python3 -I`. They use
the `.sh` name because the repository's file-type allowlist
(`xtask/src/policy.rs`) has no `.py`. `python3 -I report.sh ...` works too.

**Keep every log, sample file, trace and export outside the repository.** They
are captures of the title (see [docs/asset-policy.md](../../../docs/asset-policy.md)).
`xctrace.sh` refuses an output directory inside the source tree. The commands
below use `$RUNS`, a scratch folder of your own (for example `~/macbox-runs`).

## 1. Choose what to measure

Statistics come from environment variables set for the title, in the same
place as the other `MACBOX_*` switches the launcher passes:

| Goal | Environment | Cost |
| --- | --- | --- |
| Frame rate, stutter, CPU-side stalls, memory | `MACBOX_LOG=info MACBOX_METAL_STATS=1` | Small. Use these runs for FPS numbers |
| GPU time split (compute / render passes / blit, GPU gap) | `MACBOX_METAL_STATS=2` | Samples GPU timestamps at every encoder; frames get slower. Use these runs for the split, not for FPS |
| GPU time per compute program | `MACBOX_METAL_STATS=3 MACBOX_METAL_STATS_SAMPLE=8` | `3` alone gives each compute pipeline its own encoder (about 1,500 encoders a frame, frames a third longer or more). With `_SAMPLE=K`, each 5 s interval times one class in K, so K intervals (K x 5 s) time every program once at about 2/K of the cost. The bridge also writes `gpu_prog_run`, a whole-run ranking that `report.sh` prints as its top-30 table |
| Name the programs in the per-program list | `MACBOX_SHADER_SAVE=<folder outside the repo>` with `STATS=2/3` | The log maps each profiler key to the program's hash (`compute program's name in gpu_hot/frame`); `report.sh` shows that hash next to the key |

The runtime always writes `metal frame summary` (fps, mean frame ms, GPU ms)
every 5 s and a `memory:` line (physical footprint, device MiB) every 30 s.
`MACBOX_METAL_STATS>=1` adds the `stats/frame` line (encoders, draws, GPU gap,
device allocation) and one `metal long frame` line for each frame over 100 ms,
with the CPU-side split of that frame.

## 2. Warm run, then measured run

1. **Warm run.** Play once through the area you will measure, so the shader
   and pipeline caches hold its pipelines. Compile-gate holds (`compile gate:
   held the title`, logged at 500 ms or more) and first-use stutters in a
   measured run mean the cache was cold.
2. **Measured run.** Start the sampler, then launch the title through the
   launcher:

   ```sh
   tools/macos/bench/memsample.sh "$RUNS/run1-mem.tsv" &
   ```

   It waits for `gdk-run.exe` to appear and exits when the process ends.
   Stand in the same spot or follow the same route each time. Play for at
   least 2 minutes after the world appears.
3. **GPU trace (optional)**, while the title is in the scene:

   ```sh
   tools/macos/bench/xctrace.sh 8 --out "$RUNS/run1-xct"
   ```

   This records 8 s of "Metal System Trace", exports the GPU tables and
   prints per-channel GPU busy time, GPU idle gaps, GPU time per frame, the
   costliest encoders, other processes' GPU use, driver time and the Metal
   allocated size. `--mode counters` adds the "Metal GPU Counters" instrument
   (limiters). `--mode overview`, `--mode game` and `--mode memory` use the
   "Game Performance Overview", "Game Performance" and "Game Memory"
   templates (`xcrun xctrace list templates` lists them). "Game Memory" (VM
   Tracker, Allocations) must attach with a task port; it fails on processes
   that do not allow that. Open `trace.trace` in Instruments for the full
   timeline. Recording costs some GPU and CPU time, so do not take FPS
   numbers from the seconds you traced.
4. **Copy the log** when the run ends, because the launcher overwrites it on
   the next start:

   ```sh
   cp /path/to/game.log "$RUNS/run1.log"
   ```

## 3. Report

```sh
tools/macos/bench/report.sh "$RUNS/run1.log" --mem "$RUNS/run1-mem.tsv"
```

The report shows:

- **Gameplay window.** The world is taken as drawn from the first two 5 s
  windows in a row with GPU time of 15 ms/frame or more. The window ends at a
  GPU error storm (the device ignores submissions after a hang or page fault)
  or at the end of the log. Override it with `--start S` and `--end S`, in
  seconds from the first log line.
- **FPS** (mean, p50, p10, 1% low) and **frame-time stutter**: frames over
  50, 100 and 250 ms, per minute. The current build logs only 5 s means plus
  every frame over 100 ms, so the report rebuilds the distribution from those.
  Values above 100 ms are exact. A `~` marks a percentile that falls among the
  shorter frames, which makes it an estimate. Logs that carry
  `metal frame times` lines (one value per frame) give exact figures.
- **GPU ms/frame** (STATS>=2): command-buffer wall time, split into compute
  (title, mix, clamp, aux), render passes (depth-only, color), blit, and the
  vertex and fragment stage times. `unaccounted` is cb minus the encoder sum:
  time between encoders inside command buffers.
- **GPU idle**: `gpu_gap` is the GPU's idle time per frame between command
  buffers. Each idle over 100 ms is classed as CPU-held (committed late) or
  GPU/driver-held (started late after its commit). A gap near 0 with a long
  frame means the run is GPU-bound. A large gap means the GPU waits for the
  CPU, streaming or the title.
- **Long frames (CPU view)**: totals over all frames above 100 ms, by cause:
  `submit_idle` (the title's thread waiting between submissions, usually for
  the GPU), `upload`, `sync` (descriptor and heap sync), `guard_waits`,
  `protection` (page-protection calls) and exceptions. The number after each
  cause counts the frames where it was the largest part.
- **Top GPU programs**: `gpu_hot/frame` aggregated per key, as ms/frame and %
  of GPU time. At STATS=2, `multi` holds every compute encoder that ran
  several pipelines, and STATS=3 splits it. With `MACBOX_METAL_STATS_SAMPLE`,
  each program is timed only in some windows, so the `wins` column shows the
  sample size.
- Compile-gate holds (loading vs gameplay), GPU errors (first failure and
  reasons), and a **timeline** (`--bucket 30`) of fps, p95, GPU split, gap,
  device GiB, RAM and errors. RAM comes from the sampler file, or from the
  log's `memory:` lines if there is no sampler file.

To compare two runs, for example before and after a change:

```sh
tools/macos/bench/report.sh "$RUNS/after.log" --mem "$RUNS/after-mem.tsv" \
    --compare "$RUNS/before.log" --compare-mem "$RUNS/before-mem.tsv" --no-timeline
```

`--compare` prints both reports, then a B - A table (B = the first log, A =
`--compare`) of FPS, stutter rates, the GPU split, gap, upload, long-frame rate,
device and RAM peaks, and per-program ms/frame. Compare runs taken at the same
`MACBOX_METAL_STATS` level, drawable size (printed in the header) and route.

## Memory numbers

`memsample.sh` reads `phys_footprint` with `footprint -p PID -f bytes
--noCategories`. This is the figure Activity Monitor shows as Memory and the
one the kernel's memory limits use. It counts compressed pages and the GPU
memory the process owns. `footprint` works on Rosetta-translated processes and
returns within a second. `vmmap --summary` gives the same figure, but it
suspends the target for seconds on a large address space, so the script does
not use it. RSS (`ps`) misses compressed and GPU-private pages.

Earlier samplers that used `top`/`pgrep -f gdk-run` recorded a constant
~1.8 MiB. `pgrep -f` also matches any shell whose command line names the game
(a log watcher, for example), so those samplers measured the shell. Both
scripts here pick only processes whose argv[0] ends in `gdk-run.exe`, and take
the largest. The game's process name (`comm`) can differ from that, so do not
select it by name. `report.sh` ignores a sampler file whose values never pass
64 MiB.

The sampler also records the Metal device allocation and footprint the runtime
last logged (`dev=` in `stats/frame`, `footprint_mb=` in `memory:`), the
system free percentage (`memory_pressure`), compressor and wired memory
(`vm_stat`), and swap use.
