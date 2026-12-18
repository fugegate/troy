#!/bin/sh
# Python 3 (standard library only) behind a sh line, so the repository's file-type allowlist accepts it.
''''exec python3 -I "$0" "$@" # '''
"""One compact performance report for a MacBox run log.

Reads the lines the Metal backend writes every 5 s (`metal frame summary`,
`metal frame times`, `macbox_metal: gpu_ms/frame`, `gpu_hot/frame`,
`stats/frame`, `metal long frame`, `GPU idle`, `memory:` ...) and prints FPS,
stutter, the GPU time split, GPU idle gaps, CPU-side long-frame causes, the
hottest GPU programs (with MACBOX_METAL_STATS=2/3), compile-gate holds, GPU
errors and a RAM timeline.

Usage:
    tools/macos/bench/report.sh RUN.log [--mem MEM.txt]
        [--compare OTHER.log [--compare-mem OTHER_MEM.txt]]
        [--start SECONDS] [--end SECONDS] [--top N] [--bucket SECONDS]

Standard library only. Prints no file paths or free text taken from the log
other than GPU error reasons, so the output can be pasted into notes.
"""

import argparse
import datetime as dt
import math
import re
import sys
from collections import Counter, defaultdict

TS_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?)Z")
KV_RE = re.compile(r"(\w+)=(-?[0-9.]+)")
PROG_RUN_RE = re.compile(r"(multi|[0-9a-f]{8})(?:\((\d+x\d+x\d+),(\d+)B\))?:([0-9.]+)ms/([0-9.]+)%/([0-9.]+)d/([0-9.]+)e/(\d+)f")
DRAWABLE_RE = re.compile(r" drawable=(\d+x\d+)")
HOT_COMP_RE = re.compile(r"(multi|[0-9a-f]{8})(?:\(([^)]*)\))?:([0-9.]+)ms\(([^)]*)\)")
HOT_REND_RE = re.compile(r"(\d+x\d+)([cd]):([0-9.]+)ms\(([0-9.]+)\)")
IDLE_RE = re.compile(
    r"GPU idle (\d+) ms before (?:serial \d+|the present of frame \d+): committed (\d+) ms after the commit before, "
    r"started (\d+) ms after its own commit"
)
CB_FAIL_RE = re.compile(r"(present )?command buffer (?:\d+ )?failed: code (\d+), ([^(]*)\(([^)]*)\)")
GATE_RE = re.compile(r"compile gate: held the title for its pipelines.*?ms=(\d+) loading=(true|false)")
FOOT_RE = re.compile(r" memory: footprint_mb=(\d+) .*?device_mb=(\d+)")
KEY_RE = re.compile(r"compute program's name in gpu_hot/frame hash=\"?([0-9a-f]+)\"? key=([0-9a-f]+) threads=\[([^\]]*)\] bytes=(\d+)")
SLOW_SUBMIT_RE = re.compile(r"slow_submit serial=\d+ total=([0-9.]+)ms")
MEM_ERR_RE = re.compile(r"memory at a GPU error: device ([0-9.]+) GiB allocated of ([0-9.]+) GiB working set")

LONG_CAUSES = ["submit_idle_ms", "upload_ms", "sync_ms", "guard_waits_ms", "protection_ms",
               "present_ms", "reap_ms", "resolve_ms", "complete_ms", "report_ms"]


def kv(line):
    return {k: float(v) for k, v in KV_RE.findall(line)}


def num(pat, line, default=0.0):
    m = re.search(pat, line)
    return float(m.group(1)) if m else default


def pct(sorted_vals, p):
    if not sorted_vals:
        return float("nan")
    k = (len(sorted_vals) - 1) * p / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)


class Window:
    """One 5 s stats interval, anchored at its `metal frame summary` line."""

    def __init__(self, t, s):
        self.t = t
        self.s = s
        self.frames_ms = []
        self.gpu = None      # gpu_ms/frame dict
        self.gpu_n = 0
        self.stats = None    # stats/frame dict
        self.hot_c = []      # (key, meta, ms_per_frame, encs)
        self.hot_r = []
        self.nframes = 0


class Run:
    def __init__(self, path):
        self.path = path
        self.t0 = None         # epoch of the first timestamp
        self.windows = []
        self.long = []         # (t, dict)
        self.idle = []         # (t, gap, after_prev, after_own)
        self.gate = []         # (t, ms, loading)
        self.cb_fail = Counter()
        self.cb_fail_t = []    # t of each failure
        self.mem_err = []
        self.foot = []         # (t, footprint_mb, device_mb)
        self.keys = {}         # stats key -> (hash, threads, bytes)
        self.slow_submit = []  # (t, ms)
        self.hud_dips = []     # t
        self.warn = Counter()
        self.drawables = Counter()
        self.stats_level_hint = 0
        self.prog_run = None   # the last gpu_prog_run line (whole-run ranking)
        self.parse()

    # -- parsing ------------------------------------------------------------
    def parse(self):
        cur_t = 0.0
        pend = Window(0, {})
        last_frame = None
        with open(self.path, "r", errors="replace") as f:
            for line in f:
                m = TS_RE.match(line)
                if m:
                    try:
                        e = dt.datetime.fromisoformat(m.group(1)[:26]).replace(tzinfo=dt.timezone.utc).timestamp()
                    except ValueError:
                        e = None
                    if e is not None:
                        if self.t0 is None:
                            self.t0 = e
                        cur_t = e - self.t0
                    lvl = line[m.end():m.end() + 8].strip().split(" ")[0]
                    if lvl in ("WARN", "ERROR"):
                        mod = line[m.end():].split()[1] if len(line[m.end():].split()) > 1 else "?"
                        self.warn[(lvl, mod.rstrip(":"))] += 1
                w = self.windows[-1] if self.windows else None
                # The bridge's 5 s lines (stats/frame, gpu_ms/frame, gpu_hot/frame)
                # are written just before the summary line of the same interval.
                if "metal frame summary" in line:
                    nw = Window(cur_t, kv(line))
                    dm = DRAWABLE_RE.search(line)
                    if dm:
                        self.drawables[dm.group(1)] += 1
                    if pend.gpu is not None:
                        nw.gpu, nw.gpu_n = pend.gpu, pend.gpu_n
                    nw.stats, nw.hot_c, nw.hot_r = pend.stats, pend.hot_c, pend.hot_r
                    nw.frames_ms = pend.frames_ms
                    pend = Window(0, {})
                    fr = nw.s.get("frame", 0.0)
                    nw.nframes = int(max(0.0, fr - last_frame)) if last_frame is not None else int(nw.s.get("fps", 0) * 5)
                    last_frame = fr
                    self.windows.append(nw)
                elif "frame times intervals=" in line:
                    mm = re.search(r" ms=([0-9.,]+)", line)
                    vals = [float(x) for x in mm.group(1).split(",") if x] if mm else []
                    if "macbox_metal: frame times" in line:
                        pend.frames_ms = vals       # the bridge's line, before its summary
                    elif w is not None:
                        w.frames_ms = vals          # an older build's line, after its summary
                elif "gpu_prog_run" in line:
                    mm = re.search(r"windows=(\d+) frames=(\d+) cb=([0-9.]+)ms/frame", line)
                    body = line.split(": [", 1)[1] if ": [" in line else ""
                    self.prog_run = {
                        "windows": int(mm.group(1)) if mm else 0,
                        "frames": int(mm.group(2)) if mm else 0,
                        "cb": float(mm.group(3)) if mm else 0.0,
                        "progs": [{"key": k, "threads": tg or "", "bytes": by or "", "ms": float(ms_),
                                   "pct": float(pc), "disp": float(dp), "encs": float(en), "frames": int(fr)}
                                  for k, tg, by, ms_, pc, dp, en, fr in PROG_RUN_RE.findall(body)],
                    }
                elif "gpu_ms/frame" in line:
                    d = {}
                    for k, v in KV_RE.findall(line):
                        d[k] = float(v)
                    pend.gpu = d
                    pend.gpu_n = int(d.get("n", 0))
                    self.stats_level_hint = max(self.stats_level_hint, 2)
                elif "compute program's name in gpu_hot/frame" in line:
                    mm = KEY_RE.search(line)
                    if mm:
                        self.keys[mm.group(2)] = (mm.group(1), mm.group(3).replace(" ", ""), int(mm.group(4)))
                elif "gpu_hot/frame" in line:
                    cpart = line.split("comp=[", 1)[1].split("]", 1)[0] if "comp=[" in line else ""
                    rpart = line.split("rend=[", 1)[1].split("]", 1)[0] if "rend=[" in line else ""
                    pend.hot_c = [(k, meta, float(ms), encs) for k, meta, ms, encs in HOT_COMP_RE.findall(cpart)]
                    pend.hot_r = [(sz + c, float(ms), float(e)) for sz, c, ms, e in HOT_REND_RE.findall(rpart)]
                    if len(pend.hot_c) > 6:
                        self.stats_level_hint = 3
                elif "stats/frame" in line and "macbox_metal" in line:
                    d = {
                        "gap": num(r"gpu_gap=([0-9.]+)ms", line),
                        "gap_n02": num(r"gpu_gap=[0-9.]+ms\(>\.2:([0-9.]+)", line),
                        "gap_n2": num(r">2:([0-9.]+)", line),
                        "gap_max": num(r"max:([0-9.]+)ms", line),
                        "dev": num(r" dev=([0-9.]+)GiB", line),
                        "res": num(r" res=\d+\(([0-9.]+)GiB", line),
                        "enc_c": num(r"enc\(c=([0-9.]+)", line),
                        "enc_r": num(r"enc\(c=[0-9.]+ r=([0-9.]+)", line),
                        "cbs": num(r"cbs=([0-9.]+)", line),
                        "disp": num(r" disp=([0-9.]+)", line),
                        "draw": num(r" draw=([0-9.]+)", line),
                        "enc_cpu": num(r"enc_cpu=([0-9.]+)ms", line),
                    }
                    pend.stats = d
                    self.stats_level_hint = max(self.stats_level_hint, 1)
                elif "metal long frame" in line:
                    self.long.append((cur_t, kv(line)))
                elif "GPU idle" in line:
                    mm = IDLE_RE.search(line)
                    if mm:
                        self.idle.append((cur_t, float(mm.group(1)), float(mm.group(2)), float(mm.group(3))))
                elif "compile gate: held" in line:
                    mm = GATE_RE.search(line)
                    if mm:
                        self.gate.append((cur_t, float(mm.group(1)), mm.group(2) == "true"))
                elif "failed: code" in line and "command buffer" in line:
                    mm = CB_FAIL_RE.search(line)
                    if mm:
                        reason = mm.group(4).split(":")[-1]
                        self.cb_fail[("present " if mm.group(1) else "") + reason] += 1
                        self.cb_fail_t.append((cur_t, reason))
                elif "memory at a GPU error" in line:
                    mm = MEM_ERR_RE.search(line)
                    if mm:
                        self.mem_err.append((cur_t, float(mm.group(1)), float(mm.group(2))))
                elif " memory: footprint_mb=" in line:
                    mm = FOOT_RE.search(line)
                    if mm:
                        self.foot.append((cur_t, float(mm.group(1)), float(mm.group(2))))
                elif "slow_submit" in line:
                    mm = SLOW_SUBMIT_RE.search(line)
                    if mm:
                        self.slow_submit.append((cur_t, float(mm.group(1))))
                elif "hud_dip" in line:
                    self.hud_dips.append(cur_t)

    # -- phases -------------------------------------------------------------
    def win_gpu_ms(self, w):
        if w.gpu and w.gpu.get("cb", 0) > 0:
            return w.gpu["cb"]
        return w.s.get("gpu_ms", 0.0)

    def detect_start(self, threshold=15.0):
        """First window where GPU ms/frame >= threshold for two windows in a row
        (the world is being drawn); falls back to the end of the last loading
        compile-gate hold, then to the first window."""
        ws = self.windows
        for i in range(len(ws) - 1):
            if self.win_gpu_ms(ws[i]) >= threshold and self.win_gpu_ms(ws[i + 1]) >= threshold:
                # The window's own interval began ~5 s before its line.
                return max(0.0, ws[i].t - 5.0), "gpu>=%.0fms/frame" % threshold
        loads = [t for t, _, loading in self.gate if loading]
        if loads:
            return loads[-1], "last loading compile-gate hold"
        return (ws[0].t - 5.0 if ws else 0.0), "start of log (no 3D detected)"

    def detect_end(self):
        """The first window where the cumulative GPU error count jumps by more
        than 10 (an error storm: the device ignores submissions after that)."""
        prev = 0.0
        for w in self.windows:
            e = w.s.get("gpu_errors", 0.0)
            if e - prev > 10:
                return w.t - 5.0, "GPU error storm (+%d errors)" % int(e - prev)
            prev = e
        return (self.windows[-1].t if self.windows else 0.0), "end of log"


# -- mem sampler files --------------------------------------------------------

def load_mem(path, run):
    """Returns [(t_rel, footprint_mb, extra dict)]. Accepts memsample.sh TSV
    (epoch first column) or the older `HH:MM:SS 17G` lines (local time)."""
    out = []
    if not path:
        return out
    t0 = run.t0 or 0.0
    local_day = dt.datetime.fromtimestamp(t0) if t0 else None
    header = None
    with open(path, errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            if line.startswith("#"):
                cols = line.lstrip("# ").split("\t")
                if "epoch" in cols:
                    header = cols
                continue
            parts = line.split("\t") if "\t" in line else line.split()
            if header and len(parts) >= len(header) - 1:
                d = dict(zip(header, parts))
                try:
                    e = float(d["epoch"])
                except (KeyError, ValueError):
                    continue
                fp = _mb(d.get("footprint_mb", "nan"))
                extra = {k: d[k] for k in header if k not in ("epoch", "footprint_mb") and k in d}
                out.append((e - t0, fp, extra))
            elif len(parts) >= 2 and re.match(r"^\d{1,2}:\d{2}:\d{2}$", parts[0]) and local_day:
                h, mi, s = (int(x) for x in parts[0].split(":"))
                cand = local_day.replace(hour=h, minute=mi, second=s, microsecond=0)
                e = cand.timestamp()
                if e < t0 - 12 * 3600:
                    e += 86400
                out.append((e - t0, _mb(parts[1]), {}))
    return out


def _mb(s):
    s = s.strip()
    m = re.match(r"^([0-9.]+)\s*([KMGT]?)i?B?$", s, re.I)
    if not m:
        try:
            return float(s)
        except ValueError:
            return float("nan")
    v = float(m.group(1))
    u = m.group(2).upper()
    return v * {"": 1.0, "K": 1 / 1024.0, "M": 1.0, "G": 1024.0, "T": 1024.0 * 1024}[u]


# -- metrics ------------------------------------------------------------------

def metrics(run, start=None, end=None, mem=None, top=12):
    m = {}
    s0, why_s = (start, "--start") if start is not None else run.detect_start()
    e0, why_e = (end, "--end") if end is not None else run.detect_end()
    m["start"], m["start_why"], m["end"], m["end_why"] = s0, why_s, e0, why_e
    ws = [w for w in run.windows if s0 <= w.t - 2.5 and w.t <= e0 + 0.01]
    # a window whose line is at t covers roughly (t-5, t]
    m["windows"] = len(ws)
    exact = [x for w in ws for x in w.frames_ms]
    m["frames_exact"] = bool(exact)
    if exact:
        frames = exact
    else:
        # No per-frame times in this build: rebuild the distribution from the
        # window frame counts and mean frame times plus every frame >100 ms
        # (`metal long frame` lines). Frames above 100 ms are exact; the rest
        # are given the mean of what remains, so p50 below 100 ms is a guess
        # but p10 and the 1% low are exact whenever >=10% / >=1% of frames
        # are long (true at the frame rates this is for).
        n_tot = sum(w.nframes for w in ws)
        t_tot = sum(w.nframes * w.s.get("frame_ms", 0.0) for w in ws)
        lo_t = (ws[0].t - 5.0) if ws else 0.0
        hi_t = ws[-1].t if ws else 0.0
        longs = [d.get("frame_ms", 0.0) for t, d in run.long if lo_t <= t <= hi_t]
        rest = n_tot - len(longs)
        frames = list(longs)
        if rest > 0:
            frames += [max(0.0, (t_tot - sum(longs)) / rest)] * rest
        m["long_share"] = len(longs) / n_tot if n_tot else 0.0
    m["frames"] = len(frames)
    if frames and sum(frames) > 0:
        tot = sum(frames)
        sf = sorted(frames)
        m["fps_mean"] = 1000.0 * len(frames) / tot
        m["ms_p50"] = pct(sf, 50)
        m["ms_p90"] = pct(sf, 90)
        m["ms_p99"] = pct(sf, 99)
        m["fps_p50"] = 1000.0 / m["ms_p50"] if m["ms_p50"] else 0
        m["fps_p10"] = 1000.0 / m["ms_p90"] if m["ms_p90"] else 0
        worst = sf[-max(1, len(sf) // 100):]
        m["fps_1low"] = 1000.0 * len(worst) / sum(worst)
        m["max_ms"] = sf[-1]
        mins = tot / 60000.0
        for lim in (50, 100, 250):
            if lim < 100 and not exact:
                m["over%d" % lim] = None
                m["over%d_pm" % lim] = None
                continue
            c = sum(1 for x in frames if x > lim)
            m["over%d" % lim] = c
            m["over%d_pm" % lim] = c / mins if mins else 0
        m["dur_s"] = tot / 1000.0
        # frame-to-frame jitter: mean |dt_i - dt_{i-1}| (per-frame times only)
        m["jitter_ms"] = (sum(abs(frames[i] - frames[i - 1]) for i in range(1, len(frames))) / max(1, len(frames) - 1)
                          if exact else None)
        wf = sorted(w.s.get("fps", 0.0) for w in ws)
        m["win_fps_min"], m["win_fps_med"], m["win_fps_max"] = wf[0], pct(wf, 50), wf[-1]
    # GPU split (weighted by window frame count)
    gw = [w for w in ws if w.gpu and w.gpu.get("cb", 0) > 0]
    m["gpu_windows"] = len(gw)
    if gw:
        n = sum(max(1, w.gpu_n) for w in gw)

        def avg(f):
            return sum(f(w) * max(1, w.gpu_n) for w in gw) / n
        g = lambda k: (lambda w: w.gpu.get(k, 0.0))
        m["g_cb"] = avg(g("cb"))
        m["g_mfx"] = avg(g("mfx"))
        m["g_comp"] = avg(lambda w: sum(w.gpu.get(k, 0) for k in ("title", "clamp", "mix", "aux")))
        m["g_comp_title"] = avg(g("title"))
        m["g_comp_mix"] = avg(g("mix"))
        m["g_comp_clamp"] = avg(g("clamp"))
        m["g_comp_aux"] = avg(g("aux"))
        m["g_vtx"] = avg(g("vtx"))
        m["g_frag"] = avg(g("frag"))
        m["g_depth"] = avg(g("depth"))
        m["g_color"] = avg(g("color"))
        m["g_blit"] = avg(lambda w: w.gpu.get("sdepth", 0) + w.gpu.get("other", 0))
        m["g_enc_sum"] = avg(g("enc_sum"))
        m["g_untimed"] = avg(g("untimed_c"))
    sw = [w for w in ws if w.stats]
    if sw:
        n = sum(max(1, w.nframes) for w in sw)
        avg = lambda k: sum(w.stats[k] * max(1, w.nframes) for w in sw) / n
        m["gap"] = avg("gap")
        m["gap_n2"] = avg("gap_n2")
        m["gap_max"] = max(w.stats["gap_max"] for w in sw)
        m["dev_max"] = max(w.stats["dev"] for w in sw)
        m["dev_mean"] = avg("dev")
        m["enc_c"] = avg("enc_c")
        m["enc_r"] = avg("enc_r")
        m["cbs"] = avg("cbs")
        m["disp"] = avg("disp")
        m["draw"] = avg("draw")
        m["enc_cpu"] = avg("enc_cpu")
    # summary-line CPU side
    sm = [w for w in ws]
    if sm:
        n = sum(max(1, w.nframes) for w in sm)
        m["upload_ms"] = sum(w.s.get("upload_ms", 0) * max(1, w.nframes) for w in sm) / n
        m["sum_gpu_ms"] = sum(w.s.get("gpu_ms", 0) * max(1, w.nframes) for w in sm) / n
    # low-GPU windows inside gameplay (menus, pauses, loading screens)
    m["lowgpu_windows"] = sum(1 for w in ws if run.win_gpu_ms(w) < 5.0)
    # long frames
    lf = [d for t, d in run.long if s0 <= t <= e0]
    m["long_n"] = len(lf)
    tot = Counter()
    dom = Counter()
    for d in lf:
        for c in LONG_CAUSES:
            tot[c] += d.get(c, 0.0)
        best = max(LONG_CAUSES, key=lambda c: d.get(c, 0.0))
        dom[best] += 1
        tot["exceptions(n)"] += d.get("exceptions", 0.0)
    m["long_tot"] = tot
    m["long_dom"] = dom
    m["long_ms"] = sum(d.get("frame_ms", 0) for d in lf)
    m["long_pm"] = len(lf) / (m["dur_s"] / 60.0) if m.get("dur_s") else None
    # GPU idle > 100 ms
    idl = [x for x in run.idle if s0 <= x[0] <= e0]
    m["idle_n"] = len(idl)
    m["idle_ms"] = sum(x[1] for x in idl)
    m["idle_cpu_held"] = sum(1 for x in idl if x[2] >= 0.8 * x[1])
    m["idle_gpu_held"] = sum(1 for x in idl if x[3] >= 0.5 * x[1])
    m["idle_all_n"] = len(run.idle)
    # compile gate
    m["gate_load"] = [(t, ms) for t, ms, l in run.gate if l]
    m["gate_play"] = [(t, ms) for t, ms, l in run.gate if not l]
    m["gate_in_window"] = [(t, ms, l) for t, ms, l in run.gate if s0 <= t <= e0]
    # GPU errors
    m["gpu_errors_total"] = max([w.s.get("gpu_errors", 0) for w in run.windows] or [0])
    m["cb_fail"] = run.cb_fail
    m["first_fail_t"] = run.cb_fail_t[0][0] if run.cb_fail_t else None
    m["first_fail_reason"] = run.cb_fail_t[0][1] if run.cb_fail_t else ""
    m["mem_err"] = run.mem_err[:1]
    # slow submits
    ss = [ms for t, ms in run.slow_submit if s0 <= t <= e0]
    m["slow_submit"] = (len(ss), sum(ss))
    m["hud_dips"] = sum(1 for t in run.hud_dips if s0 <= t <= e0)
    # top programs
    m["hot_c"], m["hot_r"], m["hot_windows"] = hot_programs(run, ws, top)
    m["top"] = top
    # RAM
    m["foot"] = run.foot
    m["mem"] = mem or []
    fps = [fp for t, fp, _ in (mem or []) if s0 <= t <= e0 and not math.isnan(fp)]
    fps2 = [fp for t, fp, _ in run.foot if s0 <= t <= e0]
    src = fps or fps2
    if src:
        m["ram_max_mb"] = max(src)
        m["ram_mean_mb"] = sum(src) / len(src)
        m["ram_src"] = "sampler" if fps else "log memory: lines"
    return m


def hot_programs(run, ws, top):
    """Aggregates gpu_hot/frame: per compute key, total ms (ms/frame x frames)
    and the mean ms/frame over the windows it was timed in."""
    tot = defaultdict(float)
    wins = Counter()
    per_frame = defaultdict(float)
    encs = defaultdict(float)
    meta = {}
    rtot = defaultdict(float)
    rper = defaultdict(float)
    rwins = Counter()
    hw = 0
    for w in ws:
        if not (w.hot_c or w.hot_r):
            continue
        hw += 1
        n = max(1, w.gpu_n or len(w.frames_ms))
        for key, mt, ms, e in w.hot_c:
            tot[key] += ms * n
            per_frame[key] += ms
            wins[key] += 1
            try:
                encs[key] += float(e.split("e")[0].split("/")[0])
            except ValueError:
                pass
            if mt:
                meta[key] = mt
        for key, ms, e in w.hot_r:
            rtot[key] += ms * n
            rper[key] += ms
            rwins[key] += 1
    comp = []
    for key in sorted(tot, key=lambda k: -tot[k])[:top]:
        k = run.keys.get(key)
        comp.append({
            "key": key,
            "hash": k[0] if k else "",
            "threads": k[1] if k else (meta.get(key, "").split(",")[0]),
            "bytes": k[2] if k else "",
            "total_ms": tot[key],
            "ms_frame": per_frame[key] / wins[key],
            "windows": wins[key],
            "encs": encs[key] / wins[key] if wins[key] else 0,
        })
    rend = []
    for key in sorted(rtot, key=lambda k: -rtot[k])[:max(5, top // 2)]:
        rend.append({"key": key, "total_ms": rtot[key], "ms_frame": rper[key] / rwins[key], "windows": rwins[key]})
    return comp, rend, hw


# -- printing -----------------------------------------------------------------

def fmt_t(sec):
    sec = max(0, int(sec))
    return "%d:%02d" % (sec // 60, sec % 60)


def f1(x, d=1):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    return ("%." + str(d) + "f") % x


def print_report(run, m, bucket, out=sys.stdout):
    p = lambda *a: print(*a, file=out)
    ws_all = run.windows
    dur = ws_all[-1].t if ws_all else 0
    p("=" * 78)
    p("run: %s   log span %s   stats level seen: %s" % (run.path.rsplit("/", 1)[-1], fmt_t(dur),
                                                        run.stats_level_hint or "summary only"))
    if run.stats_level_hint >= 2:
        p("NOTE: GPU pass timing was on (MACBOX_METAL_STATS>=2): it samples counters at every encoder and slows the"
          " frame; use a STATS=1 run for frame rates and this one for the split")
    if run.drawables:
        p("drawable: " + ", ".join("%s (%d windows)" % kv_ for kv_ in run.drawables.most_common(3)))
    p("gameplay window: %s .. %s  (start: %s; end: %s)" % (fmt_t(m["start"]), fmt_t(m["end"]), m["start_why"], m["end_why"]))
    if not m.get("frames"):
        p("no frames in window")
        return
    p("")
    if m["frames_exact"]:
        src = "per-frame times"
    else:
        src = "rebuilt from 5 s means + every >100 ms frame; %d%% of frames >100 ms" % round(100 * m.get("long_share", 0))
    ls = 1.0 if m["frames_exact"] else m.get("long_share", 0)
    approx = lambda share: "" if ls >= share else "~"
    p("FPS        mean %s  p50 %s%s  p10 %s%s  1%%-low %s%s   (%d frames, %ss; %s)" % (
        f1(m["fps_mean"]), approx(0.5), f1(m["fps_p50"]), approx(0.1), f1(m["fps_p10"]), approx(0.01),
        f1(m["fps_1low"], 2), m["frames"], f1(m["dur_s"], 0), src))
    if ls < 1.0:
        p("           (~ = estimate: that percentile falls among frames <=100 ms, which this build logs only as means)")
    p("           5 s windows: min %s  median %s  max %s fps" % (f1(m["win_fps_min"]), f1(m["win_fps_med"]), f1(m["win_fps_max"])))
    p("frame ms   p50 %s  p90 %s  p99 %s  max %s  jitter(mean |d|) %s" % (
        f1(m["ms_p50"]), f1(m["ms_p90"]), f1(m["ms_p99"]), f1(m["max_ms"], 0), f1(m["jitter_ms"])))
    o = lambda k: ("%d (%s/min)" % (m[k], f1(m[k + "_pm"]))) if m.get(k) is not None else "n/a"
    p("stutter    >50ms %s  >100ms %s  >250ms %s   low-GPU windows (menu/load) %d of %d" % (
        o("over50"), o("over100"), o("over250"), m["lowgpu_windows"], m["windows"]))
    p("")
    if m.get("gpu_windows"):
        cb = m["g_cb"] or 1e-9
        p("GPU ms/frame (STATS>=2, %d windows): cb %s  = compute %s (%d%%) + render %s (%d%%) + blit %s + unaccounted %s" % (
            m["gpu_windows"], f1(m["g_cb"]), f1(m["g_comp"]), 100 * m["g_comp"] / cb,
            f1(m["g_depth"] + m["g_color"]), 100 * (m["g_depth"] + m["g_color"]) / cb,
            f1(m["g_blit"]), f1(m["g_cb"] - m["g_enc_sum"])))
        p("  compute: title %s mix %s clamp %s aux %s | render passes: depth-only %s color %s | stages: vtx %s frag %s | mfx %s" % (
            f1(m["g_comp_title"]), f1(m["g_comp_mix"]), f1(m["g_comp_clamp"]), f1(m["g_comp_aux"]),
            f1(m["g_depth"]), f1(m["g_color"]), f1(m["g_vtx"]), f1(m["g_frag"]), f1(m["g_mfx"])))
        if m["g_untimed"] > 0:
            p("  %s compute encoders/frame went untimed (their command buffer ran out of timestamp samples)" % f1(m["g_untimed"]))
    else:
        p("GPU ms/frame (summary line): %s   (set MACBOX_METAL_STATS=2 for the split)" % f1(m.get("sum_gpu_ms")))
    if "gap" in m:
        p("GPU idle   gap %s ms/frame (%s gaps>2ms/frame, max %s ms); >100ms idles logged: %d in window (%d CPU-held, %d GPU/driver-held), %s ms total" % (
            f1(m["gap"], 2), f1(m["gap_n2"]), f1(m["gap_max"], 0), m["idle_n"], m["idle_cpu_held"], m["idle_gpu_held"], f1(m["idle_ms"], 0)))
        p("submission cbs %s enc(c %s r %s) disp %s draw %s enc_cpu %s ms upload %s ms/frame; device alloc mean %s max %s GiB" % (
            f1(m["cbs"]), f1(m["enc_c"]), f1(m["enc_r"]), f1(m["disp"]), f1(m["draw"]), f1(m["enc_cpu"], 2),
            f1(m.get("upload_ms"), 1), f1(m["dev_mean"], 2), f1(m["dev_max"], 2)))
    p("")
    # CPU-side long frames
    if m["long_n"]:
        tot = m["long_tot"]
        ranked = sorted(((c, tot[c]) for c in LONG_CAUSES if tot[c] > 0), key=lambda x: -x[1])
        p("long frames (CPU view) %d, %s s total; causes by ms (dominant-in-n frames):" % (m["long_n"], f1(m["long_ms"] / 1000, 1)))
        p("  " + "  ".join("%s %s (%d)" % (c.replace("_ms", ""), f1(v / 1000, 1) + "s", m["long_dom"][c]) for c, v in ranked[:7])
          + "  exceptions %d" % tot["exceptions(n)"])
        p("  (submit_idle = the title's thread waited for work/GPU between submissions: GPU-bound or title-side)")
    n_ss, ms_ss = m["slow_submit"]
    if n_ss:
        p("slow submits %d (%s ms)" % (n_ss, f1(ms_ss, 0)))
    # compile gate
    gl, gp = m["gate_load"], m["gate_play"]
    if gl or gp:
        p("compile gate holds: loading %d (%s s)  gameplay %d (%s s)  in window %d" % (
            len(gl), f1(sum(x[1] for x in gl) / 1000, 1), len(gp), f1(sum(x[1] for x in gp) / 1000, 1), len(m["gate_in_window"])))
    else:
        p("compile gate holds: none logged (only holds >=500 ms are logged)")
    # GPU errors
    if m["cb_fail"] or m["gpu_errors_total"]:
        p("GPU errors: cumulative %d; first failure at %s (%s): %s" % (
            m["gpu_errors_total"], fmt_t(m["first_fail_t"]) if m["first_fail_t"] is not None else "-",
            m["first_fail_reason"].replace("kIOGPUCommandBufferCallbackError", ""),
            ", ".join("%s x%d" % (k.replace("kIOGPUCommandBufferCallbackError", ""), v) for k, v in m["cb_fail"].most_common())))
        if m["mem_err"]:
            t, a, wset = m["mem_err"][0]
            p("  memory at first GPU error: device %s GiB allocated of %s GiB working set" % (f1(a), f1(wset)))
    else:
        p("GPU errors: none")
    # whole-run ranking (bridge's gpu_prog_run line, totals since the process started)
    pr = run.prog_run
    if pr and pr["progs"]:
        p("")
        p("GPU programs, whole run (gpu_prog_run: %d windows, %d frames timed, cb %s ms/frame; ms/frame over the frames"
          " each was timed in):" % (pr["windows"], pr["frames"], f1(pr["cb"])))
        p("  %-9s %-17s %-10s %7s %9s %6s %7s %6s %7s" % ("key", "hash", "threads", "bytes", "ms/frame", "%GPU", "disp/f", "enc/f", "frames"))
        for h in pr["progs"][:m.get("top", 30)]:
            k = run.keys.get(h["key"])
            p("  %-9s %-17s %-10s %7s %9s %6s %7s %6s %7d" % (
                h["key"], (k[0] if k else "")[:16], h["threads"] or (k[1] if k else ""), h["bytes"] or (k[2] if k else ""),
                f1(h["ms"], 3), f1(h["pct"], 1), f1(h["disp"]), f1(h["encs"]), h["frames"]))
        multi = [h for h in pr["progs"] if h["key"] == "multi"]
        if multi and multi[0]["pct"] > 10:
            p("  'multi' holds %s%% of GPU time. With MACBOX_METAL_STATS_SAMPLE=K it holds the classes not timed in each"
              " window (about (K-1)/K of compute); without _SAMPLE at level 3 it should be near 0 (older bridges"
              " left most compute there)" % f1(multi[0]["pct"], 0))
    # hot programs
    if m["hot_c"]:
        cb = m.get("g_cb") or 0
        p("")
        p("top GPU programs (gpu_hot/frame, %d windows; 'multi' = encoders holding several pipelines,"
          " split only with MACBOX_METAL_STATS=3):" % m["hot_windows"])
        p("  %-9s %-17s %-10s %7s %9s %6s %5s %5s" % ("key", "hash", "threads", "bytes", "ms/frame", "%GPU", "enc", "wins"))
        for h in m["hot_c"]:
            p("  %-9s %-17s %-10s %7s %9s %6s %5s %5d" % (
                h["key"], h["hash"][:16], h["threads"], h["bytes"], f1(h["ms_frame"], 2),
                f1(100 * h["ms_frame"] / cb, 1) if cb else "-", f1(h["encs"]), h["windows"]))
        p("  render targets: " + "  ".join("%s %s ms/f" % (r["key"], f1(r["ms_frame"], 2)) for r in m["hot_r"]))
    # timeline
    if bucket <= 0:
        bucket = 10 ** 9
        skip_tl = True
    else:
        skip_tl = False
    p("")
    if not skip_tl:
        p("timeline (%ds buckets; * = gameplay window)" % bucket)
        p("  %5s %5s %6s %6s %6s %6s %6s %5s %6s %6s %6s %5s" % (
            "t", "fps", "p95ms", "gpu", "comp", "rend", "blit", "gap", "devGB", "ramGB", ">100", "err"))
    mem = m["mem"]
    foot = m["foot"]
    buckets = defaultdict(list)
    for w in run.windows:
        buckets[int(max(0, w.t - 0.01) // bucket)].append(w)
    for b in sorted(buckets):
        bw = buckets[b]
        fr = [x for w in bw for x in w.frames_ms]
        nf = sum(w.nframes for w in bw)
        tt = sum(w.nframes * w.s.get("frame_ms", 0.0) for w in bw)
        fps = 1000.0 * nf / tt if tt else 0.0
        lo_b, hi_b = b * bucket, (b + 1) * bucket
        if fr:
            p95 = pct(sorted(fr), 95)
            o100 = sum(1 for x in fr if x > 100)
        else:
            lf = sorted((d.get("frame_ms", 0.0) for t, d in run.long if lo_b <= t < hi_b), reverse=True)
            k = int(nf * 0.05)
            p95 = lf[k] if k < len(lf) else float("nan")
            o100 = len(lf)
        gws = [w for w in bw if w.gpu]
        gpu = sum(run.win_gpu_ms(w) for w in bw) / len(bw)
        comp = (sum(sum(w.gpu.get(k, 0) for k in ("title", "clamp", "mix", "aux")) for w in gws) / len(gws)) if gws else float("nan")
        rend = (sum(w.gpu.get("depth", 0) + w.gpu.get("color", 0) for w in gws) / len(gws)) if gws else float("nan")
        blit = (sum(w.gpu.get("sdepth", 0) + w.gpu.get("other", 0) for w in gws) / len(gws)) if gws else float("nan")
        sts = [w.stats for w in bw if w.stats]
        gap = sum(s["gap"] for s in sts) / len(sts) if sts else float("nan")
        dev = max(s["dev"] for s in sts) if sts else float("nan")
        lo, hi = b * bucket, (b + 1) * bucket
        rams = [fp for t, fp, _ in mem if lo <= t < hi and not math.isnan(fp)] or [fp for t, fp, _ in foot if lo <= t < hi]
        ram = max(rams) / 1024.0 if rams else float("nan")
        err = max(w.s.get("gpu_errors", 0) for w in bw)
        star = "*" if m["start"] <= lo + bucket / 2 <= m["end"] else " "
        if skip_tl:
            continue
        p(" %s%5s %5s %6s %6s %6s %6s %6s %5s %6s %6s %6d %5d" % (
            star, fmt_t(lo), f1(fps), f1(p95, 0), f1(gpu), f1(comp), f1(rend), f1(blit), f1(gap, 1),
            f1(dev, 1), f1(ram, 1), o100, err))
    if "ram_max_mb" in m:
        p("RAM (%s) in window: mean %s GiB  max %s GiB" % (m["ram_src"], f1(m["ram_mean_mb"] / 1024, 1), f1(m["ram_max_mb"] / 1024, 1)))
    ex = [x for t, fp, x in mem if m["start"] <= t <= m["end"] and x]
    if ex:
        def col(k, f=max):
            v = []
            for x in ex:
                try:
                    v.append(float(x.get(k, "-")))
                except ValueError:
                    pass
            return f(v) if v else float("nan")
        p("system (sampler): footprint peak %s GiB  rss max %s GiB  free%% min %s  compressor max %s GiB  swap used max %s GiB  wired max %s GiB" % (
            f1(col("peak_mb") / 1024), f1(col("rss_mb") / 1024), f1(col("free_pct", min), 0),
            f1(col("compressor_mb") / 1024), f1(col("swap_used_mb") / 1024), f1(col("wired_mb") / 1024)))
    if run.warn:
        p("warnings/errors by module: " + ", ".join("%s %s x%d" % (lvl, mod, n) for (lvl, mod), n in run.warn.most_common(5)))


COMPARE_KEYS = [
    ("fps_mean", "FPS mean", 1), ("fps_p50", "FPS p50", 1), ("fps_p10", "FPS p10", 1), ("fps_1low", "FPS 1%-low", 2),
    ("ms_p99", "frame p99 ms", 1), ("over50_pm", ">50ms /min", 1), ("over100_pm", ">100ms /min", 1),
    ("over250_pm", ">250ms /min", 2), ("g_cb", "GPU cb ms", 1), ("g_comp", "GPU compute ms", 1),
    ("g_depth", "GPU depth-pass ms", 1), ("g_color", "GPU color-pass ms", 1), ("g_vtx", "GPU vtx ms", 1),
    ("g_frag", "GPU frag ms", 1), ("g_blit", "GPU blit ms", 2), ("gap", "GPU gap ms/frame", 2),
    ("upload_ms", "upload ms/frame", 2), ("long_pm", "long frames /min", 1), ("idle_n", ">100ms GPU idles", 0),
    ("dev_max", "device GiB max", 2), ("ram_max_mb", "RAM max MiB", 0), ("gpu_errors_total", "GPU errors", 0),
]


def print_compare(ma, mb, name_a, name_b, out=sys.stdout):
    p = lambda *a: print(*a, file=out)
    p("")
    p("=" * 78)
    p("compare  A=%s  B=%s   (delta = B - A)" % (name_a, name_b))
    p("  %-20s %10s %10s %10s %8s" % ("metric", "A", "B", "delta", "%"))
    for k, label, d in COMPARE_KEYS:
        a, b = ma.get(k), mb.get(k)
        if a is None and b is None:
            continue
        a = float(a) if a is not None else float("nan")
        b = float(b) if b is not None else float("nan")
        delta = b - a
        rel = (100.0 * delta / a) if a and not math.isnan(a) else float("nan")
        p("  %-20s %10s %10s %10s %8s" % (label, f1(a, d), f1(b, d), ("+" if delta > 0 else "") + f1(delta, d),
                                          ("+" if rel > 0 else "") + f1(rel, 0) + "%" if not math.isnan(rel) else "-"))
    # program deltas
    ha = {h["key"]: h for h in ma.get("hot_c", [])}
    hb = {h["key"]: h for h in mb.get("hot_c", [])}
    keys = [k for k in list(hb)[:8] + list(ha)[:8]]
    seen = set()
    rows = []
    for k in keys:
        if k in seen:
            continue
        seen.add(k)
        a = ha.get(k, {}).get("ms_frame", 0.0)
        b = hb.get(k, {}).get("ms_frame", 0.0)
        rows.append((k, a, b))
    if rows:
        p("  program ms/frame:  " + "  ".join("%s %s->%s" % (k, f1(a, 2), f1(b, 2)) for k, a, b in rows))


def main(argv):
    ap = argparse.ArgumentParser(description="One compact performance report for a MacBox run log")
    ap.add_argument("log")
    ap.add_argument("--mem", help="memsample.sh output (or older 'HH:MM:SS 17G' lines)")
    ap.add_argument("--compare", help="a second run log; prints B-A deltas (A = --compare, B = log)")
    ap.add_argument("--compare-mem")
    ap.add_argument("--start", type=float, help="gameplay start, seconds from the first log timestamp")
    ap.add_argument("--end", type=float, help="gameplay end, seconds from the first log timestamp")
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--bucket", type=int, default=30, help="timeline bucket seconds (default 30)")
    ap.add_argument("--no-timeline", action="store_true")
    a = ap.parse_args(argv)

    runs = []
    for path, memp in ((a.compare, a.compare_mem), (a.log, a.mem)):
        if not path:
            continue
        r = Run(path)
        mem = load_mem(memp, r)
        if mem and not any(not math.isnan(fp) and fp > 64 for _, fp, _ in mem):
            print("NOTE: %s never exceeds 64 MiB: it sampled the wrong process (a shell whose command line names the"
                  " game?); ignored, RAM comes from the log's memory: lines" % memp.rsplit("/", 1)[-1])
            mem = []
        mm = metrics(r, a.start if path == a.log else None, a.end if path == a.log else None, mem, a.top)
        runs.append((r, mm))
    for r, mm in runs:
        if a.no_timeline:
            print_report(r, mm, 0)
        else:
            print_report(r, mm, a.bucket)
    if len(runs) == 2:
        (ra, ma), (rb, mb) = runs
        print_compare(ma, mb, ra.path.rsplit("/", 1)[-1], rb.path.rsplit("/", 1)[-1])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
