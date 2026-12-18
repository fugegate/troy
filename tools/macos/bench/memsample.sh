#!/bin/bash
# Samples the memory of the running gdk-run.exe every few seconds into a TSV
# file that bench/report.sh reads with --mem.
#
#   tools/macos/bench/memsample.sh OUT.tsv [--interval S] [--pid PID] [--log GAME_LOG]
#
# Waits for the process to appear (start this before or after the launcher
# starts the game) and exits when the process ends.
#
# Columns: epoch, local time, pid, phys_footprint MiB (what Activity Monitor
# calls Memory and what jetsam counts; from `footprint`), its peak, RSS MiB
# (from ps; misses compressed and GPU-private pages), the Metal device's
# allocated size and footprint the runtime last logged (from the stats/frame
# and memory: lines of the log, if present), system free % (memory_pressure),
# compressor MiB, wired MiB, swap used MiB, and how long footprint took.
#
# Why not top: `top`/`pgrep -f gdk-run` also match any shell whose command line
# names the game (for example a log watcher), which gives ~2 MiB readings.
# This script takes only processes whose argv[0] ends in gdk-run.exe and picks
# the largest. `vmmap --summary` also reports phys_footprint but suspends the
# target for seconds on a 90 GiB address space; `footprint` does not.
set -u

usage() { sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }

out=""
interval=5
pid=""
log="${GAME_LOG:-}"
while [ $# -gt 0 ]; do
    case "$1" in
        --interval) interval="$2"; shift 2 ;;
        --pid) pid="$2"; shift 2 ;;
        --log) log="$2"; shift 2 ;;
        -h|--help) usage 0 ;;
        -*) echo "unknown option $1" >&2; usage 2 ;;
        *) out="$1"; shift ;;
    esac
done
[ -n "$out" ] || usage 2

find_pid() {
    # Largest-RSS process whose argv[0] ends in gdk-run.exe (not a shell or
    # grep that merely mentions it).
    ps -axo pid=,rss=,args= | awk '
        { a0 = $3; n = split(a0, parts, /[\\\/]/); base = parts[n] }
        base == "gdk-run.exe" && $2 > best { best = $2; pid = $1 }
        END { if (pid) print pid }'
}

with_timeout() {
    # with_timeout SECONDS cmd...  (macOS has no coreutils timeout)
    local secs="$1"; shift
    perl -e 'alarm shift; exec @ARGV' "$secs" "$@"
}

page_size=$(sysctl -n hw.pagesize 2>/dev/null || echo 16384)

vm_mib() {
    # vm_mib "<vm_stat label>"  -> MiB
    vm_stat | awk -v key="$1" -v ps="$page_size" -F: '
        $1 == key { gsub(/[ .]/, "", $2); printf "%.0f", $2 * ps / 1048576 }'
}

log_dev() {
    # The last Metal device allocation and footprint the runtime logged.
    [ -f "$log" ] || { printf -- "-\t-"; return; }
    tail -c 400000 "$log" 2>/dev/null | awk '
        /macbox_metal: stats\/frame/ { if (match($0, / dev=[0-9.]+GiB/)) dev = substr($0, RSTART + 5, RLENGTH - 8) }
        / memory: footprint_mb=/ { if (match($0, /footprint_mb=[0-9]+/)) lf = substr($0, RSTART + 13, RLENGTH - 13) }
        END { printf "%s\t%s", (dev == "" ? "-" : dev), (lf == "" ? "-" : lf) }'
}

if [ -z "$pid" ]; then
    echo "memsample: waiting for gdk-run.exe ..." >&2
    while :; do
        pid=$(find_pid)
        [ -n "$pid" ] && break
        sleep 2
    done
fi
echo "memsample: sampling pid $pid every ${interval}s into $out" >&2

printf '# memsample pid=%s interval=%ss host_mem_gib=%s\n' "$pid" "$interval" \
    "$(( $(sysctl -n hw.memsize) / 1073741824 ))" > "$out"
printf '# epoch\ttime\tpid\tfootprint_mb\tpeak_mb\trss_mb\tdev_gib\tlog_footprint_mb\tfree_pct\tcompressor_mb\twired_mb\tswap_used_mb\tfp_secs\n' >> "$out"

while kill -0 "$pid" 2>/dev/null; do
    t0=$(date +%s)
    fp=$(with_timeout 30 footprint -p "$pid" -f bytes --noCategories 2>/dev/null)
    t1=$(date +%s)
    cur=$(printf '%s\n' "$fp" | awk '/phys_footprint:/ { printf "%.0f", $2 / 1048576 }')
    peak=$(printf '%s\n' "$fp" | awk '/phys_footprint_peak:/ { printf "%.0f", $2 / 1048576 }')
    rss=$(ps -o rss= -p "$pid" 2>/dev/null | awk '{ printf "%.0f", $1 / 1024 }')
    [ -n "$rss" ] || break
    free=$(memory_pressure 2>/dev/null | awk -F': ' '/free percentage/ { gsub(/%/, "", $2); print $2 }')
    comp=$(vm_mib "Pages occupied by compressor")
    wired=$(vm_mib "Pages wired down")
    swap=$(sysctl -n vm.swapusage 2>/dev/null | awk '{ for (i = 1; i <= NF; i++) if ($i == "used") { v = $(i + 2); sub(/M$/, "", v); printf "%.0f", v } }')
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$t0" "$(date -r "$t0" +%H:%M:%S)" "$pid" "${cur:--}" "${peak:--}" "${rss:--}" \
        "$(log_dev)" "${free:--}" "${comp:--}" "${wired:--}" "${swap:--}" "$((t1 - t0))" >> "$out"
    left=$(( interval - (t1 - t0) ))
    [ "$left" -gt 0 ] && sleep "$left"
done
echo "memsample: pid $pid ended; $(($(wc -l < "$out") - 2)) samples in $out" >&2
