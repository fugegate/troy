#!/bin/bash
# Records an Instruments trace of the running gdk-run.exe and exports the GPU
# timeline to text, so per-encoder GPU time and GPU idle gaps can be read
# without the Instruments GUI.
#
#   tools/macos/bench/xctrace.sh SECONDS [--mode gpu|counters|overview|game|memory]
#                                [--pid PID] [--out DIR] [--keep-xml]
#
#   gpu       (default) "Metal System Trace": GPU intervals per channel, encoders,
#             command buffers, driver time, Metal allocated size, GPU idle.
#   counters  "Metal System Trace" plus the "Metal GPU Counters" instrument
#             (limiters/occupancy; adds overhead).
#   overview  "Game Performance Overview" (per-frame metrics).
#   game      "Game Performance" (Metal System Trace + Time Profiler + hangs).
#   memory    "Game Memory" (Allocations + VM Tracker). Needs to attach with a
#             task port; fails on processes without get-task-allow.
#
# Output goes to DIR (default: $TMPDIR/macbox-bench/xctrace-<time>), which must be
# outside the source tree: a trace is a capture of the title and must never be
# committed. Writes trace.trace, toc.xml, <schema>.xml per exported table and
# summary.txt (from xct-summary.sh), and prints the summary.
#
# Keep SECONDS short (5-15): a Metal System Trace of a busy title is ~4 MB/s of
# XML once exported, and recording itself costs some GPU/CPU time.
set -eu

here=$(cd "$(dirname "$0")" && pwd)
usage() { sed -n '2,25p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }

secs=""
mode=gpu
pid=""
out=""
keep_xml=0
while [ $# -gt 0 ]; do
    case "$1" in
        --mode) mode="$2"; shift 2 ;;
        --pid) pid="$2"; shift 2 ;;
        --out) out="$2"; shift 2 ;;
        --keep-xml) keep_xml=1; shift ;;
        -h|--help) usage 0 ;;
        -*) echo "unknown option $1" >&2; usage 2 ;;
        *) secs="$1"; shift ;;
    esac
done
case "$secs" in ''|*[!0-9]*) usage 2 ;; esac

case "$mode" in
    gpu)      rec=(--template "Metal System Trace") ;;
    counters) rec=(--template "Metal System Trace" --instrument "Metal GPU Counters") ;;
    overview) rec=(--template "Game Performance Overview") ;;
    game)     rec=(--template "Game Performance") ;;
    memory)   rec=(--template "Game Memory") ;;
    *) echo "unknown mode $mode" >&2; usage 2 ;;
esac

if [ -z "$pid" ]; then
    # Largest-RSS process whose argv[0] ends in gdk-run.exe (not a shell that
    # merely names it on its command line).
    pid=$(ps -axo pid=,rss=,args= | awk '
        { n = split($3, parts, /[\\\/]/); base = parts[n] }
        base == "gdk-run.exe" && $2 > best { best = $2; pid = $1 }
        END { if (pid) print pid }')
fi
[ -n "$pid" ] || { echo "xctrace: no running gdk-run.exe (start the game first, or pass --pid)" >&2; exit 1; }
kill -0 "$pid" 2>/dev/null || { echo "xctrace: pid $pid is not running" >&2; exit 1; }

if [ -z "$out" ]; then
    out="${TMPDIR:-/tmp}/macbox-bench/xctrace-$(date +%Y%m%d-%H%M%S)-$mode"
fi
mkdir -p "$out"
out=$(cd "$out" && pwd -P)
repo=$(cd "$here/../../.." && pwd -P)
case "$out/" in
    "$repo"/*) rmdir "$out" 2>/dev/null; echo "xctrace: $out is inside the source tree; captures must stay outside it" >&2; exit 1 ;;
esac

trace="$out/trace.trace"
echo "xctrace: recording $mode for ${secs}s of pid $pid into $out" >&2
# --no-prompt: no privacy dialog; xctrace exits non-zero when an instrument
# reports an issue but still saves the trace, so do not stop on that.
xcrun xctrace record "${rec[@]}" --attach "$pid" --time-limit "${secs}s" --no-prompt \
    --output "$trace" >"$out/record.log" 2>&1 || true
tail -n 5 "$out/record.log" >&2
[ -d "$trace" ] || { echo "xctrace: no trace written (see $out/record.log)" >&2; exit 1; }

echo "xctrace: exporting tables" >&2
xcrun xctrace export --quiet --input "$trace" --toc --output "$out/toc.xml"
schemas="metal-gpu-intervals metal-gpu-state-intervals gpu-performance-state-intervals
metal-current-allocated-size metal-driver-intervals metal-command-buffer-error
metal-gpu-counter-intervals metal-application-encoders-list
metal-application-command-buffer-submissions displayed-surfaces-interval"
for s in $schemas; do
    grep -q "schema=\"$s\"" "$out/toc.xml" || continue
    xcrun xctrace export --quiet --input "$trace" \
        --xpath "/trace-toc/run[@number=\"1\"]/data/table[@schema=\"$s\"]" \
        --output "$out/$s.xml" 2>>"$out/export.log" || echo "xctrace: export of $s failed" >&2
done

"$here/xct-summary.sh" "$out" --pid "$pid" | tee "$out/summary.txt"
if [ "$keep_xml" -eq 0 ]; then
    # The trace keeps everything; the large interval XML can be exported again.
    rm -f "$out/metal-gpu-intervals.xml" "$out/metal-driver-intervals.xml" "$out/metal-gpu-state-intervals.xml"
fi
echo "xctrace: summary in $out/summary.txt; open $trace in Instruments for the full timeline" >&2
