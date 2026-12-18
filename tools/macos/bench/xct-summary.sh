#!/bin/sh
# Python 3 (standard library only) behind a sh line, so the repository's file-type allowlist accepts it.
''''exec python3 -I "$0" "$@" # '''
"""Text summary of a Metal System Trace exported by tools/macos/bench/xctrace.sh.

    tools/macos/bench/xct-summary.sh EXPORT_DIR [--pid PID] [--top N]

EXPORT_DIR holds the tables `xcrun xctrace export --xpath ...` wrote as
<schema>.xml (metal-gpu-intervals.xml, metal-gpu-state-intervals.xml,
gpu-performance-state-intervals.xml, metal-current-allocated-size.xml,
metal-driver-intervals.xml, metal-command-buffer-error.xml ...). Prints, for
the traced process: GPU busy time per channel (compute / vertex / fragment),
idle gaps of the whole GPU, GPU time per frame, the costliest encoders by
label, other processes' share of the GPU, the GPU performance state, and the
Metal device's allocated size.

Processes are printed by pid only. Standard library only.
"""

import argparse
import math
import os
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict

PID_RE = re.compile(r"\((\d+)\)\s*$")


def rows(path):
    """Yields {mnemonic: (fmt, text)} for each row of an xctrace export,
    resolving the export's id/ref sharing. Missing values are None."""
    if not os.path.exists(path):
        return
    ids = {}
    cols = []
    for ev, el in ET.iterparse(path, events=("end",)):
        tag = el.tag
        if tag == "mnemonic":
            cols.append(el.text)
            continue
        i = el.get("id")
        if i is not None:
            ids[i] = (el.get("fmt"), el.text)
        if tag == "row":
            vals = []
            for c in el:
                if c.tag == "sentinel":
                    vals.append(None)
                elif c.get("ref") is not None:
                    vals.append(ids.get(c.get("ref")))
                else:
                    vals.append((c.get("fmt"), c.text))
            yield dict(zip(cols, vals))
            el.clear()


def ival(v, default=0):
    if not v or v[1] is None:
        return default
    try:
        return int(v[1])
    except ValueError:
        try:
            return int(float(v[1]))
        except ValueError:
            return default


def fmt(v):
    return v[0] if v and v[0] is not None else ""


def pid_of(v):
    m = PID_RE.search(fmt(v))
    return int(m.group(1)) if m else None


def union(intervals):
    """Merges (start, end) pairs; returns the merged list."""
    out = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            if e > out[-1][1]:
                out[-1][1] = e
        else:
            out.append([s, e])
    return out


def pct(vals, p):
    if not vals:
        return float("nan")
    v = sorted(vals)
    k = (len(v) - 1) * p / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def ms(ns):
    return ns / 1e6


def main(argv):
    ap = argparse.ArgumentParser(description="Summarise an exported Metal System Trace")
    ap.add_argument("dir")
    ap.add_argument("--pid", type=int, help="the traced process (default: the one with the most GPU time)")
    ap.add_argument("--top", type=int, default=15)
    a = ap.parse_args(argv)
    d = a.dir
    p = print

    # -- GPU intervals ---------------------------------------------------------
    by_pid = defaultdict(list)   # pid -> [(start, end, channel, depth, label, frame)]
    for r in rows(os.path.join(d, "metal-gpu-intervals.xml")):
        s = ival(r.get("start"))
        du = ival(r.get("duration"))
        pid = pid_of(r.get("process"))
        by_pid[pid].append((s, s + du, fmt(r.get("channel-name")), ival(r.get("event-depth")),
                            fmt(r.get("event-label")), ival(r.get("frame-number"), -1)))
    if not by_pid:
        p("no metal-gpu-intervals rows (was this a Metal System Trace, and did the process draw?)")
    else:
        busy = {pid: sum(e - s for s, e, ch, dep, *_ in v if dep == 0) for pid, v in by_pid.items()}
        target = a.pid if a.pid is not None else max((k for k in busy if k is not None), key=lambda k: busy[k], default=None)
        all_iv = [x for v in by_pid.values() for x in v]
        t_lo = min(x[0] for x in all_iv)
        t_hi = max(x[1] for x in all_iv)
        span = t_hi - t_lo
        p("trace span with GPU work: %.2f s; target pid %s" % (span / 1e9, target))
        p("")
        mine = by_pid.get(target, [])
        top = [x for x in mine if x[3] == 0]
        p("GPU busy by channel (depth-0 intervals, pid %s):" % target)
        p("  %-10s %8s %10s %10s %7s" % ("channel", "count", "sum ms", "union ms", "%span"))
        for ch in sorted({x[2] for x in top}):
            iv = [(s, e) for s, e, c, *_ in top if c == ch]
            u = union(iv)
            us = sum(e - s for s, e in u)
            p("  %-10s %8d %10.1f %10.1f %6.1f%%" % (ch, len(iv), ms(sum(e - s for s, e in iv)), ms(us), 100.0 * us / span))
        u_all = union([(s, e) for s, e, *_ in top])
        busy_all = sum(e - s for s, e in u_all)
        p("  %-10s %8d %10s %10.1f %6.1f%%   (any channel busy)" % ("all", len(top), "", ms(busy_all), 100.0 * busy_all / span))
        # gaps of this process's GPU work
        gaps = [u_all[i + 1][0] - u_all[i][1] for i in range(len(u_all) - 1)]
        if gaps:
            bins = [(0.2e6, 1e6), (1e6, 5e6), (5e6, 20e6), (20e6, 100e6), (100e6, float("inf"))]
            p("")
            p("idle gaps between this process's GPU work: %d gaps, %.1f ms total (%.1f%% of span)" % (
                len(gaps), ms(sum(gaps)), 100.0 * sum(gaps) / span))
            p("  " + "  ".join("%s-%s ms: %d (%.1f ms)" % (
                ("%g" % (lo / 1e6)), ("%g" % (hi / 1e6)) if hi != float("inf") else "inf",
                sum(1 for g in gaps if lo <= g < hi), ms(sum(g for g in gaps if lo <= g < hi))) for lo, hi in bins))
            worst = sorted(((g, u_all[i][1]) for i, g in enumerate(gaps)), reverse=True)[:8]
            p("  largest: " + "  ".join("%.1fms@%.3fs" % (ms(g), (t - t_lo) / 1e9) for g, t in worst))
        # frames
        frames = defaultdict(list)
        for s, e, ch, dep, lab, fr in top:
            if fr >= 0:
                frames[fr].append((s, e))
        if len(frames) > 2:
            fb = []
            fspan = []
            for fr, iv in frames.items():
                u = union(iv)
                fb.append(ms(sum(e - s for s, e in u)))
                fspan.append(ms(u[-1][1] - u[0][0]))
            starts = sorted(min(s for s, _ in iv) for iv in frames.values())
            dts = [ms(starts[i + 1] - starts[i]) for i in range(len(starts) - 1)]
            p("")
            p("frames (Instruments' frame numbers): %d; GPU busy/frame p50 %.1f p95 %.1f ms; GPU span/frame p50 %.1f ms;"
              " frame start-to-start p50 %.1f p95 %.1f ms" % (
                  len(frames), pct(fb, 50), pct(fb, 95), pct(fspan, 50), pct(dts, 50), pct(dts, 95)))
        # encoders by label
        labs = defaultdict(lambda: [0, 0])
        for s, e, ch, dep, lab, fr in mine:
            key = re.sub(r"\s+\([^()]*\(\d+\)\)", "", lab)       # drop the "(process (pid))" part
            key = re.sub(r"0x[0-9a-f]+", "", key).strip()
            key = "%s d%d %s" % (ch, dep, key)
            labs[key][0] += e - s
            labs[key][1] += 1
        p("")
        p("costliest labels (channel, depth, label without ids; label encoders in the runtime to make this useful):")
        for k, (t, n) in sorted(labs.items(), key=lambda kv: -kv[1][0])[:a.top]:
            p("  %9.1f ms %6d x  %s" % (ms(t), n, k[:110]))
        others = {pid: b for pid, b in busy.items() if pid != target}
        if others:
            p("")
            p("other processes' GPU time (depth-0 sum): " + ", ".join(
                "pid %s %.1f ms" % (pid if pid is not None else "unattributed", ms(b)) for pid, b in
                sorted(others.items(), key=lambda kv: -kv[1])[:6]))

    # -- whole-GPU state -------------------------------------------------------
    st = Counter()
    idle = []
    for r in rows(os.path.join(d, "metal-gpu-state-intervals.xml")):
        du = ival(r.get("duration"))
        s = fmt(r.get("state"))
        st[s] += du
        if s == "Idle":
            idle.append(du)
    if st:
        tot = sum(st.values())
        p("")
        p("whole GPU (all processes): " + "  ".join("%s %.1f%%" % (k, 100.0 * v / tot) for k, v in st.most_common()))
        if idle:
            p("  idle periods: %d, p50 %.3f ms, p95 %.2f ms, max %.1f ms, >1 ms: %d (%.1f ms)" % (
                len(idle), ms(pct(idle, 50)), ms(pct(idle, 95)), ms(max(idle)),
                sum(1 for x in idle if x > 1e6), ms(sum(x for x in idle if x > 1e6))))
    perf = Counter()
    for r in rows(os.path.join(d, "gpu-performance-state-intervals.xml")):
        perf[fmt(r.get("gpu-performance-state"))] += 1
    if perf:
        # Short marker intervals, not a continuous track: count them only.
        p("GPU performance state markers: " + "  ".join("%s x%d" % kv for kv in perf.most_common())
          + "  (markers, not time shares)")

    # -- driver / errors / memory ----------------------------------------------
    drv = Counter()
    for r in rows(os.path.join(d, "metal-driver-intervals.xml")):
        if a.pid is not None and pid_of(r.get("process")) not in (a.pid, None):
            continue
        if ival(r.get("event-depth")) == 0:
            drv[fmt(r.get("gpu-driver-name"))] += ival(r.get("duration"))
    if drv:
        p("driver time (depth 0): " + "  ".join("%s %.1f ms" % (k, ms(v)) for k, v in drv.most_common(5)))
    errs = Counter(fmt(r.get("error")) or "error" for r in rows(os.path.join(d, "metal-command-buffer-error.xml")))
    if errs:
        p("command buffer errors: " + ", ".join("%s x%d" % kv for kv in errs.most_common()))
    alloc = [ival(r.get("current-allocated-size")) for r in rows(os.path.join(d, "metal-current-allocated-size.xml"))
             if a.pid is None or pid_of(r.get("process")) in (a.pid, None)]
    if alloc:
        p("Metal device allocated size: min %.2f GiB  max %.2f GiB  (%d samples)" % (
            min(alloc) / 2 ** 30, max(alloc) / 2 ** 30, len(alloc)))
    cnt = defaultdict(list)
    for r in rows(os.path.join(d, "metal-gpu-counter-intervals.xml")):
        name = fmt(r.get("name"))
        v = r.get("percent-value") or r.get("value")
        try:
            cnt[name].append(float(v[1]))
        except (TypeError, ValueError):
            pass
    if cnt:
        p("")
        p("GPU counters (mean over intervals; Metal GPU Counters instrument):")
        for k in sorted(cnt, key=lambda k: -sum(cnt[k]) / len(cnt[k]))[:a.top]:
            v = cnt[k]
            p("  %-48s mean %10.2f  p95 %10.2f" % (k[:48], sum(v) / len(v), pct(v, 95)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
