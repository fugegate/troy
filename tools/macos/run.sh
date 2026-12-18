#!/bin/sh
# Builds MacBox for Windows and runs it on macOS under CrossOver Wine.
# Defaults to the native Metal backend (MACBOX_GPU=metal) with Apple Silicon
# compatibility switches enabled; any environment variable you set wins.
#
# Usage:
#   tools/macos/run.sh config
#   tools/macos/run.sh inspect /path/to/your/title.exe
#   tools/macos/run.sh run --execute /path/to/your/title.exe
#   MACBOX_GPU=d3d12 tools/macos/run.sh run --execute /path/to/your/title.exe
#
# POSIX paths (/...) in arguments (before `--`) and MACBOX_* path variables
# are converted to Wine Z:\... paths automatically.
# MACBOX_DIAGNOSTICS=1 builds with the diagnostics Cargo feature.
set -e
cd "$(dirname "$0")/../.."
ROOT="$PWD"
# MACBOX_ALT_ROOT=/path/to/other/checkout runs that checkout's run.sh instead
# (A/B testing another build through a launcher that only knows this folder).
if [ -n "${MACBOX_ALT_ROOT:-}" ] && [ "$MACBOX_ALT_ROOT" != "$ROOT" ]; then
    alt="$MACBOX_ALT_ROOT"; unset MACBOX_ALT_ROOT
    exec "$alt/tools/macos/run.sh" "$@"
fi
TARGET=x86_64-pc-windows-gnullvm
export PATH="/opt/homebrew/opt/rustup/bin:$PATH"

d() { eval "[ -n \"\${$1+x}\" ]" || export "$1=$2"; }
winpath() {
    case "$1" in
        /*) printf 'Z:%s' "$1" | tr '/' '\\' ;;
        *)  printf '%s' "$1" ;;
    esac
}

if [ -z "${WINE:-}" ]; then
    WINE="$ROOT/target/wine-cx/bin/wine"
    [ -x "$WINE" ] || WINE="$HOME/Library/Caches/macbox-gdk/target/wine-cx/bin/wine"
fi
[ -x "$WINE" ] || { echo "no Wine at $WINE: run ./setup.sh first" >&2; exit 1; }
WINE_LIB="$(dirname "$WINE")/../lib"
[ -d "$WINE_LIB/external/D3DMetal.framework" ] || [ -f "${MACBOX_MSC_LIB:-}" ] || {
    echo "D3DMetal is missing: run ./setup.sh (or set MACBOX_MSC_LIB to libmetalirconverter.dylib)" >&2
    exit 1
}

# MACBOX_WINE_ARCH=arm64 (opt-in, experimental) runs gdk-run.exe under an
# ARM64 Wine with its own x86-64 emulator instead of the x86_64 Wine under
# Rosetta, so the Metal bridge and the shader converter load as arm64 code.
# It needs that Wine (MACBOX_WINE_ARM64, else target/wine-arm64/bin/wine) and
# a libmetalirconverter.dylib with an arm64 slice (MACBOX_MSC_LIB, else
# /usr/local/lib, where Apple's Metal Shader Converter installs it). With a
# piece missing it says which and runs the default x86_64 Wine. D3DMetal's
# DXC helper still comes from the x86_64 Wine's folder (WINE_LIB above).
has_arm64() { [ -f "$1" ] && /usr/bin/lipo -archs "$1" 2>/dev/null | grep -qw arm64; }
BRIDGE_ARCH=x86_64
UNIX_DIR=x86_64-unix
d MACBOX_WINE_ARCH x86_64
case "$MACBOX_WINE_ARCH" in
    x86_64) ;;
    arm64)
        arm_wine="${MACBOX_WINE_ARM64:-$ROOT/target/wine-arm64/bin/wine}"
        arm_msc="${MACBOX_MSC_LIB:-/usr/local/lib/libmetalirconverter.dylib}"
        if ! has_arm64 "$arm_wine"; then
            echo "MACBOX_WINE_ARCH=arm64: no arm64 Wine at $arm_wine (set MACBOX_WINE_ARM64); running the x86_64 Wine" >&2
            export MACBOX_WINE_ARCH=x86_64
        elif ! has_arm64 "$arm_msc"; then
            echo "MACBOX_WINE_ARCH=arm64: $arm_msc has no arm64 slice (set MACBOX_MSC_LIB); running the x86_64 Wine" >&2
            export MACBOX_WINE_ARCH=x86_64
        else
            WINE="$arm_wine"
            BRIDGE_ARCH=arm64
            UNIX_DIR=aarch64-unix
            export MACBOX_MSC_LIB="$arm_msc"
        fi
        ;;
    *) echo "MACBOX_WINE_ARCH must be x86_64 or arm64" >&2; exit 2 ;;
esac

# Build the D3DMetal DXC helper if available so build-time shader probes work.
DXC_LIB="${DXC_LIB:-$WINE_LIB/external/D3DMetal.framework/Versions/A/Resources/libdxcompiler.dylib}"
if [ -z "${MACBOX_HELPER_DXC:-}" ] && [ -f "$DXC_LIB" ]; then
    helper="$ROOT/target/dxc-d3dmetal"
    mkdir -p "$ROOT/target"
    if [ ! -x "$helper" ] || [ tools/macos/dxc-d3dmetal.sh -nt "$helper" ]; then
        sh tools/macos/dxc-d3dmetal.sh "$helper" || helper=
    fi
    if [ -n "$helper" ]; then
        export DXC_LIB MACBOX_HELPER_DXC="$helper"
    fi
fi

# Default to the native Metal backend and auto-wire its Unix/PE bridge + MSC.
d MACBOX_GPU metal
if [ "$MACBOX_GPU" = metal ]; then
    BRIDGE="$ROOT/target/metal"
    STUB="$BRIDGE/x86_64-windows/macbox_metal.dll"
    UNIX_SO="$BRIDGE/$UNIX_DIR/macbox_metal.so"
    if [ ! -f "$STUB" ] || [ ! -f "$UNIX_SO" ] || [ tools/macos/metal-bridge.sh -nt "$UNIX_SO" ]; then
        CC_WIN="${CARGO_TARGET_X86_64_PC_WINDOWS_GNULLVM_LINKER:-$ROOT/tools/macos/gnullvm-cc.sh}"
        MACBOX_BRIDGE_ARCH="$BRIDGE_ARCH" sh tools/macos/metal-bridge.sh "$BRIDGE" "$CC_WIN"
    fi
    d MACBOX_METAL_DLL "$(winpath "$STUB")"
    d MACBOX_MSC_LIB "$WINE_LIB/external/D3DMetal.framework/Versions/A/Resources/libmetalirconverter.dylib"
    d MACBOX_METAL_CACHE "$HOME/Library/Caches/macbox-gdk/metal-cache"
    export WINEDLLPATH="$BRIDGE${WINEDLLPATH:+:$WINEDLLPATH}"
fi

# Generic Apple Silicon / RDNA2 wave64-to-SIMD32 / DirectStorage compatibility
# defaults (override any switch in your environment).
# macOS 26.x Rosetta cannot resume 32-byte AVX stores across write-guarded
# pages; default fault tracking off below macOS 27 unless explicitly set.
MACOS_MAJOR="$(sw_vers -productVersion 2>/dev/null | cut -d. -f1)"
if [ "${MACOS_MAJOR:-0}" -ge 27 ] 2>/dev/null; then
    d MACBOX_FAULT_TRACKING 1
else
    d MACBOX_FAULT_TRACKING 0
fi
# With fault tracking on (macOS 27+) and the Metal backend, default to the
# picture-safe staged-copy rules (`MACBOX_NMT_PAGES=1`: count, copies and
# views): full write-fault guarding of streaming memory stutters. Set
# MACBOX_NMT_PAGES=0 to guard everything as before.
if [ "$MACBOX_GPU" = metal ] && [ "$MACBOX_FAULT_TRACKING" = 1 ]; then
    d MACBOX_NMT_PAGES 1
fi
d MACBOX_VETTED_PAGES 1
d MACBOX_OPENED_FAULTS 1
d MACBOX_WATCH_RUNS 1
d MACBOX_NMT_COPIES locks
d MACBOX_ALIAS_BUFFERS 1
d MACBOX_COPY_ORDER split
d MACBOX_DSTORAGE_ORDER 1
d MACBOX_DSTORAGE_WORKERS 6
d MACBOX_DSTORAGE_OPTIONS 1
d MACBOX_SCREEN_PASS_WAIT 15
d MACBOX_PRESENT_COMPOSITE 1
d MACBOX_HALVES_LOCAL 1
d MACBOX_HALVES_SHARED_LDS 1
d MACBOX_HALVES_EXCHANGE 1
d MACBOX_HALVES_WALK 1
d MACBOX_HALVES_LDS_ROUNDS 1
d MACBOX_HALVES_WHOLE_WAVE 1
d MACBOX_HALVES_FAST_FIRST 1
d MACBOX_HALVES_ORDER 1
d MACBOX_UAV_SIZE_LEVEL0 1
d MACBOX_CODE_TABLE_LOADS 1
d MACBOX_SHADER_CLEAN 1
d MACBOX_FAST_MATH 1
d MACBOX_FAST_FLUSH 1
d MACBOX_F16_HOST 1
d MACBOX_DESCRIPTOR_AS_DATA 1
d MACBOX_SHADER_OPT 64
d MACBOX_QUAD_SWAP 1
d MACBOX_BVH_BUILDER 1
d MACBOX_DISPATCH_CLAMPS 1
d MACBOX_BATCH_CLAMPS 1
d MACBOX_METAL_BC_CASTS 1
d MACBOX_METAL_FAST_IR 1
d MACBOX_METAL_DIRECT_INDIRECT_COMPUTE 1
d MACBOX_NULL_PAGE 1
d MACBOX_PLACED_TWIN 1
d MACBOX_VIEW_INLINE all
d MACBOX_INPUT_LATCH 1
# Off: sparse textures still hit a GPU page fault minutes into play (under investigation).
d MACBOX_TEX_SPARSE 0
# Compute ordering as D3D12 defines it (barriers only where the title puts them;
# the backend's own kernels add theirs): measured 98 -> 80 ms GPU a frame on an
# M1 Max with no GPU errors. `pipeline` restores a barrier at every pipeline change.
d MACBOX_METAL_SERIAL_COMPUTE 0
# Buffer copies/fills between compute work run as a compute kernel instead of
# a blit encoder (bytes moved unchanged; saves two encoder switches each).
d MACBOX_METAL_COPY_IN_COMPUTE 1
# gdk-run's heap (mimalloc, `MACBOX_MIMALLOC=0` for the system heap): give
# freed pages back to macOS at once instead of keeping freed arenas resident.
d MIMALLOC_PURGE_DELAY 0
d MIMALLOC_PURGE_DECOMMITS 1
d MIMALLOC_ARENA_EAGER_COMMIT 0
# Copy shader-written water textures back into title memory (the CPU reads them).
d MACBOX_TEXTURE_BACK 1

# Convert POSIX /... path env vars to Wine Z:\... paths for gdk-run.exe.
for var in MACBOX_GAME_DIR MACBOX_CACHE_DIR MACBOX_DATA_DIR MACBOX_FIDELITYFX_DIR MACBOX_BCPACK_TABLES MACBOX_BCPACK_DUMP MACBOX_CONFIG; do
    eval "val=\${$var:-}"
    if [ -n "$val" ]; then
        export "$var=$(winpath "$val")"
    fi
done

if [ "${MACBOX_DIAGNOSTICS:-0}" = 1 ]; then
    cargo build --quiet --release -p gdk-run --features diagnostics --target "$TARGET"
else
    cargo build --quiet --release -p gdk-run --target "$TARGET"
fi
metadata=$(cargo metadata --format-version 1 --no-deps)
target_dir=$(printf '%s\n' "$metadata" | /usr/bin/plutil -extract target_directory raw -o - -)
# BCPack decoding in native arm64 helper processes (MACBOX_BCPACK_HELPER=1, off
# by default): the bridge starts the helper named in MACBOX_BCPACK_HELPER_PATH,
# built here for the host when unset. Without it the game decodes in-process.
if [ "${MACBOX_BCPACK_HELPER:-0}" = 1 ] && [ -z "${MACBOX_BCPACK_HELPER_PATH:-}" ]; then
    if cargo build --quiet --release -p gdk-formats --bin bcpack-helper --target aarch64-apple-darwin; then
        export MACBOX_BCPACK_HELPER_PATH="$target_dir/aarch64-apple-darwin/release/bcpack-helper"
    else
        echo "run.sh: the BCPack helper did not build; decoding in-process" >&2
    fi
fi

# Keep the default Wine prefix outside the repository so default %LOCALAPPDATA%
# cache/data directories always satisfy MacBox's external-data policy.
export WINEPREFIX="${WINEPREFIX:-$HOME/Library/Caches/macbox-gdk/wineprefix}"
mkdir -p "$WINEPREFIX"
export WINEDEBUG="${WINEDEBUG:--all}"
# Wine server sync by default: with msync (CrossOver's Mach-semaphore sync,
# WINEMSYNC=1) a title thread was seen asleep in an INFINITE wait on an
# object already signalled until something interrupted it (2026-12-15: every
# boot stuck on the black screen before sign-in, 95 s to forever; a debugger
# attach woke it "signalled" at once). WINEMSYNC=1 opts back in.
d WINEMSYNC 0
export WINEDLLOVERRIDES="mscoree,mshtml=;winedbg.exe=d;d3d12,d3d12core,dxgi=b${WINEDLLOVERRIDES:+;$WINEDLLOVERRIDES}"
export ROSETTA_ADVERTISE_AVX=1

# Convert leading POSIX path arguments (before `--`) to Wine Z:\... paths.
pass_raw=0
count=$#
i=0
while [ "$i" -lt "$count" ]; do
    arg="$1"
    shift
    i=$((i + 1))
    if [ "$pass_raw" -eq 0 ] && [ "$arg" = "--" ]; then
        pass_raw=1
        set -- "$@" "$arg"
    elif [ "$pass_raw" -eq 0 ]; then
        set -- "$@" "$(winpath "$arg")"
    else
        set -- "$@" "$arg"
    fi
done

# Dock name: CrossOver's loader names the Dock tile after the file name it was
# started as (argv[0]), so start Wine through a symlink carrying the app name.
# MACBOX_APP_NAME, else the first line of ~/Library/Application Support/Troy/AppName.txt,
# else "Troy"; MACBOX_APP_NAME=0 keeps "wine". Wine resolves the symlink to find its files.
app_name="${MACBOX_APP_NAME:-}"
if [ -z "$app_name" ] && [ -f "$HOME/Library/Application Support/Troy/AppName.txt" ]; then
    app_name="$(head -n 1 "$HOME/Library/Application Support/Troy/AppName.txt" | tr -d '\r/' | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')"
fi
# The window's title bar shows the same name (lifecycle.rs reads it; the
# title's own window text otherwise; MACBOX_WINDOW_TITLE overrides it).
[ -n "$app_name" ] && [ "${MACBOX_GAME_FEEL:-1}" != 0 ] && export MACBOX_APP_NAME="$app_name"
[ -n "$app_name" ] || app_name="Troy"
if [ "$app_name" != "0" ]; then
    app_name="$(printf '%s' "$app_name" | tr -d '/')"
    app_dir="$HOME/Library/Caches/macbox-gdk/app-name"
    if mkdir -p "$app_dir" && ln -sfn "$WINE" "$app_dir/$app_name" 2>/dev/null; then
        WINE="$app_dir/$app_name"
    fi
fi

# ---- BEGIN native Mac app (MACBOX_GAME_MODE, MACBOX_INPUT_REFOCUS) ----
# Play like a Mac game (metal-bridge.sh, gameinput_mouse.rs): native full
# screen once the first frame shows (MACBOX_FULLSCREEN=0: a window), the app
# brought to the front with the game window key (MACBOX_ACTIVATE=0: not),
# and with MACBOX_MOUSE_LOOK=1 the mouse held in the game window whenever it
# has the focus (MACBOX_MOUSE_AUTO_CAPTURE=0: after a click; F10 lets it go).
# MACBOX_GAME_FEEL=0 turns all of it (and the one-pad default) off at once.
# Keys held while switching apps (Cmd after Cmd-Tab) are not stuck down
# when the game gets the focus back (gameinput_mac.rs).
d MACBOX_INPUT_REFOCUS 1
# Game Mode: macOS gives a full-screen game CPU and GPU priority and lower
# Bluetooth latency (controllers, AirPods) when the Info.plist of the bundle
# around the process's executable says it is a game (gamepolicyd logs
# `Found game ... labelReason=LSSupportsGameMode (Info.plist)`); a plain
# executable's embedded Info.plist, which Wine's loader has, does not count.
# CrossOver Wine starts the title from a hard link of its loader in
# $DARWIN_USER_TEMP_DIR/winetemp-<inode>-<size>-<mtime s>-<mtime ns>/ named
# after the app (CW hack 22144). With MACBOX_GAME_MODE (default 1) that
# folder is a link to the Contents/MacOS folder of
# ~/Library/Caches/macbox-gdk/app/<app name>.app, whose Info.plist names the
# game category and Game Mode, the Dock name and the icon (made from
# MACBOX_APP_ICON or ~/Library/Application Support/Troy/AppIcon.png), so the
# title's process is that bundle's executable. 0 puts a plain folder back.
if [ "${1:-}" = run ] && [ "${app_name:-0}" != 0 ]; then
    (
        loader="$WINE_LIB/wine/x86_64-unix/wine"
        tmp="$(getconf DARWIN_USER_TEMP_DIR 2>/dev/null)"
        [ -f "$loader" ] && [ -n "$tmp" ] || exit 0
        ns="$(stat -f %Fm "$loader" | sed 's/^[0-9]*\.//;s/^0*//')"
        id="$(stat -f '%i-%z-%m' "$loader")-${ns:-0}"
        link="${tmp%/}/winetemp-$id"
        bundle="$HOME/Library/Caches/macbox-gdk/app/$app_name.app"
        if [ "${MACBOX_GAME_MODE:-1}" = 0 ]; then
            [ -L "$link" ] && rm -f "$link"
            exit 0
        fi
        exe="$app_name"
        case "$exe" in ?*.*) exe="${exe%.*}" ;; esac
        mkdir -p "$bundle/Contents/MacOS" "$bundle/Contents/Resources" || exit 0
        # Hard links of an older loader would be run again: start empty.
        if [ "$(cat "$bundle/Contents/Resources/loader-id" 2>/dev/null)" != "$id" ]; then
            find "$bundle/Contents/MacOS" -mindepth 1 -maxdepth 1 -exec rm -f {} + 2>/dev/null
            printf '%s\n' "$id" > "$bundle/Contents/Resources/loader-id"
        fi
        icon="${MACBOX_APP_ICON:-$HOME/Library/Application Support/Troy/AppIcon.png}"
        icns="$bundle/Contents/Resources/AppIcon.icns"
        if [ "$icon" != 0 ] && [ -f "$icon" ] && [ ! "$icns" -nt "$icon" ]; then
            set_dir="$bundle/Contents/Resources/AppIcon.iconset"
            rm -rf "$set_dir"; mkdir -p "$set_dir"
            for s in 16 32 128 256 512; do
                sips -z "$s" "$s" "$icon" --out "$set_dir/icon_${s}x${s}.png" >/dev/null 2>&1
                sips -z $((s * 2)) $((s * 2)) "$icon" --out "$set_dir/icon_${s}x${s}@2x.png" >/dev/null 2>&1
            done
            iconutil -c icns "$set_dir" -o "$icns" 2>/dev/null || rm -f "$icns"
            rm -rf "$set_dir"
        fi
        xml() { printf '%s' "$1" | sed 's/&/\&amp;/g;s/</\&lt;/g;s/>/\&gt;/g'; }
        icon_key=
        [ -f "$icns" ] && icon_key="    <key>CFBundleIconFile</key><string>AppIcon</string>"
        plist="$bundle/Contents/Info.plist"
        cat > "$plist.new" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleExecutable</key><string>$(xml "$exe")</string>
    <key>CFBundleIdentifier</key><string>com.macbox.gdk.game</string>
    <key>CFBundleName</key><string>$(xml "$app_name")</string>
    <key>CFBundleDisplayName</key><string>$(xml "$app_name")</string>
    <key>CFBundlePackageType</key><string>APPL</string>
    <key>CFBundleInfoDictionaryVersion</key><string>6.0</string>
    <key>CFBundleShortVersionString</key><string>1.0</string>
    <key>CFBundleVersion</key><string>1</string>
$icon_key
    <key>LSApplicationCategoryType</key><string>public.app-category.games</string>
    <key>LSSupportsGameMode</key><true/>
    <key>NSHighResolutionCapable</key><true/>
    <key>NSPrincipalClass</key><string>WineApplication</string>
    <key>LSUIElement</key><string>1</string>
</dict>
</plist>
PLIST
        if cmp -s "$plist.new" "$plist"; then rm -f "$plist.new"; else mv -f "$plist.new" "$plist"; fi
        # Links of other loader builds to this bundle are stale.
        for old in "${tmp%/}"/winetemp-*; do
            [ -L "$old" ] && [ "$old" != "$link" ] && [ "$(readlink "$old")" = "$bundle/Contents/MacOS" ] && rm -f "$old"
        done
        if [ ! -L "$link" ] || [ "$(readlink "$link")" != "$bundle/Contents/MacOS" ]; then
            if [ -d "$link" ] && [ ! -L "$link" ]; then
                # Wine's own folder: hard links and one symlink, made again on demand.
                mv "$link" "$link.plain.$$" && rm -rf "$link.plain.$$"
            fi
            rm -f "$link" 2>/dev/null
            ln -s "$bundle/Contents/MacOS" "$link" &&
                echo "macbox: Game Mode app bundle: $bundle (MACBOX_GAME_MODE=0 turns it off)" >&2
        fi
    ) || true
fi
# ---- END native Mac app ----

# ---- BEGIN shader cache pruning (MACBOX_SHADER_CACHE_KEEP) ----
# The shader cache keeps one folder per translator build (keyed by
# gdk_shader::SOURCE_HASH) and never removes old ones, so every translator
# change used to leave ~1 GB behind. Before a run, folders beyond the newest
# MACBOX_SHADER_CACHE_KEEP (default 3) are removed, except any used in the
# last 6 hours (another checkout's build may be using it). 0 keeps them all.
prune_shader_cache() {
    keep="${MACBOX_SHADER_CACHE_KEEP:-3}"
    [ "$keep" -gt 0 ] 2>/dev/null || return 0
    if [ -n "${MACBOX_CACHE_DIR:-}" ]; then
        sc="$(printf '%s' "$MACBOX_CACHE_DIR" | sed 's|^[Zz]:||' | tr '\\' '/')/shaders"
    else
        sc=$(ls -d "$WINEPREFIX"/drive_c/users/*/AppData/Local/macbox/cache/shaders 2>/dev/null | head -1)
    fi
    [ -d "$sc" ] || return 0
    n=0
    for d in $(ls -t "$sc" 2>/dev/null); do
        [ -d "$sc/$d" ] || continue
        n=$((n + 1))
        [ "$n" -le "$keep" ] && continue
        [ -n "$(find "$sc/$d" -maxdepth 0 -mmin -360 2>/dev/null)" ] && continue
        rm -rf "$sc/$d" && echo "macbox: removed old shader cache $d" >&2
    done
    return 0
}
if [ "${1:-}" = run ]; then prune_shader_cache; fi
# ---- END shader cache pruning ----
# ---- BEGIN ahead-of-time pipeline precompile (MACBOX_PRECOMPILE) ----
# Before `run --execute` on Metal: when what the caches depend on changed
# since the last pass (gdk-run.exe, the Metal bridge, MACBOX_* variables a
# translation or compile reads, the cache folder) or the Metal cache folder
# is missing, `gdk-run precompile` first makes the pipelines earlier runs
# recorded (the pipeline book) into the shader, IR and Metal archive caches
# on every core, with a progress window, then the title starts warm: every
# pipeline a run drew with first, then every other pipeline the title
# created, until the time limit (the run's idle workers make the rest).
# A pass cut short resumes where it stopped (the keys it made are listed
# for this identity). Exit 0 once the used pipelines are all made.
# MACBOX_PRECOMPILE=0 skips it, =force runs it every time;
# MACBOX_PRECOMPILE_LIMIT (seconds, default 900) bounds it;
# MACBOX_PRECOMPILE_CREATED=0 leaves the pipelines only created to the run;
# MACBOX_PRECOMPILE_WINDOW=0 keeps the progress window away.
precompile_first() {
    pc_exe="$target_dir/$TARGET/release/gdk-run.exe"
    pc_dir="$HOME/Library/Caches/macbox-gdk/precompile"
    mkdir -p "$pc_dir" || return 0
    # Runtime knobs (window, HUD, budgets, logging, presentation, input,
    # statistics) leave the caches as they are, so they are left out of the
    # identity: changing one must not cost a full pass.
    pc_env=$(env | grep '^MACBOX_' | grep -Ev '^MACBOX_(PRECOMPILE|WINDOW|FULLSCREEN|FPS_HUD|METALFX|METAL_RETINA|COMPILE_GATE|GRAPHICS_BUDGET_MS|COMPUTE_BUDGET_MS|SCREEN_PASS_WAIT|PIPELINE_WORKERS|PIPELINE_DEMAND_WORKERS|PIPELINE_IDLE|PIPELINE_BOOK|METAL_COMPILER_JOBS|LOG|KEYS|APP_NAME|STATS|ALT_ROOT|PRESENT_|METAL_STATS|READ_STATS|KBM_PROMPTS|MOUSE_|TRACKPAD_|SCROLL_|ACTIVATE|ONE_PAD|GAME_FEEL|AUDIO_MUTE|DATA_DIR|SHADER_CACHE_KEEP|PROFILE|ASYNC_AUDIT)' | LC_ALL=C sort | cksum | cut -d' ' -f1)
    printf 'gdk-run %s\nbridge %s\nenv %s\ncache %s\n' \
        "$(stat -f '%m %z' "$pc_exe" 2>/dev/null)" "$(stat -f '%m %z' "$UNIX_SO" 2>/dev/null)" \
        "$pc_env" "$MACBOX_METAL_CACHE" > "$pc_dir/identity.new"
    if [ "${MACBOX_PRECOMPILE:-1}" != force ] && [ -d "$MACBOX_METAL_CACHE" ] \
        && cmp -s "$pc_dir/identity.new" "$pc_dir/identity"; then
        return 0
    fi
    if [ -f "$pc_dir/identity" ]; then
        pc_changed=$(diff "$pc_dir/identity" "$pc_dir/identity.new" | sed -n 's/^> \([a-z-]*\) .*/\1/p' | tr '\n' ' ')
        echo "macbox: precompiling pipelines (changed: ${pc_changed:-metal cache folder})" >&2
    else
        echo "macbox: precompiling pipelines (first pass)" >&2
    fi
    pc_progress="$pc_dir/progress"
    printf '0 0\n' > "$pc_progress"
    pc_window_start "$pc_dir" "$pc_progress"
    pc_code=0
    MACBOX_PRECOMPILE_IDENTITY="$(cksum < "$pc_dir/identity.new" | cut -d' ' -f1)" \
    MACBOX_METAL_COMPILER_JOBS="${MACBOX_METAL_COMPILER_JOBS:-$(sysctl -n hw.logicalcpu 2>/dev/null || echo 8)}" \
        "$WINE" "$pc_exe" precompile --progress "$(winpath "$pc_progress")" \
        --limit "${MACBOX_PRECOMPILE_LIMIT:-900}" || pc_code=$?
    pc_window_stop "$pc_progress"
    case "$pc_code" in
        0) mv -f "$pc_dir/identity.new" "$pc_dir/identity" ;;
        3) echo "macbox: no pipelines recorded yet; this run records them" >&2 ;;
        *) echo "macbox: precompile ended early (status $pc_code); the run makes the rest, the next start resumes" >&2 ;;
    esac
    return 0
}
# The "Preparing shaders" window, showing the progress file $2 (`done total
# used [package]`, `done` closes it); its script is written to folder $1.
pc_window_start() {
    pc_window=
    if [ "${MACBOX_PRECOMPILE_WINDOW:-1}" != 0 ] && [ -x /usr/bin/osascript ]; then
        cat > "$1/window.js" <<'JXA'
ObjC.import('Cocoa');
function run(argv) {
    var file = argv[0], app = $.NSApplication.sharedApplication;
    app.setActivationPolicy($.NSApplicationActivationPolicyAccessory);
    var win = $.NSWindow.alloc.initWithContentRectStyleMaskBackingDefer(
        $.NSMakeRect(0, 0, 580, 96), $.NSWindowStyleMaskTitled, $.NSBackingStoreBuffered, false);
    win.title = 'Preparing shaders';
    var label = $.NSTextField.labelWithString('Preparing shaders before the game starts...');
    label.frame = $.NSMakeRect(20, 56, 540, 20);
    win.contentView.addSubview(label);
    var bar = $.NSProgressIndicator.alloc.initWithFrame($.NSMakeRect(20, 22, 540, 20));
    bar.indeterminate = false; bar.minValue = 0; bar.maxValue = 1; bar.doubleValue = 0;
    win.contentView.addSubview(bar);
    win.center; win.level = $.NSFloatingWindowLevel; win.makeKeyAndOrderFront(null);
    app.activateIgnoringOtherApps(true);
    var mask = $.NSEventMaskAny || $.NSAnyEventMask || 0xffffffff;
    for (;;) {
        var s = $.NSString.stringWithContentsOfFileEncodingError(file, $.NSUTF8StringEncoding, null);
        var t = (s && !s.isNil()) ? ObjC.unwrap(s).trim().split(/\s+/) : [];
        if (t[0] === 'done') break;
        var done = parseInt(t[0], 10), total = parseInt(t[1], 10), used = parseInt(t[2] || '0', 10);
        if (total > 0) {
            bar.doubleValue = done / total;
            var pct = ' (' + Math.floor(done * 100 / total) + '%)';
            if (t[3] === 'package') {
                label.stringValue = 'Preparing every shader in the game (once per update): ' + done + ' of ' + total + pct;
            } else {
                var what = done < used ? 'scenes already played' : 'the rest of the game (one time)';
                label.stringValue = 'Preparing shaders for ' + what + ': ' + done + ' of ' + total + pct;
            }
        }
        var ev = app.nextEventMatchingMaskUntilDateInModeDequeue(mask,
            $.NSDate.dateWithTimeIntervalSinceNow(0.25), $.NSDefaultRunLoopMode, true);
        if (ev && !ev.isNil()) app.sendEvent(ev);
        win.displayIfNeeded;
    }
    win.close;
}
JXA
        /usr/bin/osascript -l JavaScript "$1/window.js" "$2" >/dev/null 2>&1 &
        pc_window=$!
    fi
}
pc_window_stop() {
    printf 'done\n' > "$1"
    [ -n "$pc_window" ] && { sleep 0.5; kill "$pc_window" 2>/dev/null || true; }
    pc_window=
}
# ---- BEGIN whole-package shader pass (MACBOX_PRECOMPILE_PACKAGE) ----
# Before the pass above, with MACBOX_PRECOMPILE_PACKAGE=1 (off by default
# until measured): `gdk-run precompile-package` carves every shader out of
# the title's shader package (MACBOX_PRECOMPILE_PACKAGE_FILE, default
# shaders.rpf beside the title's executable) and makes each ready the way a
# run would: translated into the shader cache, compute shaders compiled into
# the Metal archives, vertex, pixel and mesh shaders converted to Metal IR
# (their pipelines still need the render state the pass above has). So a
# shader first met in a new area or effect is not translated mid-frame.
# Once per translator build: the pass stamps what it finished for
# (gdk_shader::SOURCE_HASH, the shader cache, MACBOX_PACKAGE_IDENTITY) and
# returns at once for the same; Wine is not even started when nothing here
# changed since. Every cache is keyed by content, so a pass cut short
# (MACBOX_PRECOMPILE_PACKAGE_LIMIT seconds, default 3600) goes on next time.
# MACBOX_PRECOMPILE_PACKAGE=force runs it every time.
package_first() {
    pc_exe="$target_dir/$TARGET/release/gdk-run.exe"
    pc_dir="$HOME/Library/Caches/macbox-gdk/precompile"
    pk_file="$1"
    mkdir -p "$pc_dir" || return 0
    [ -f "$pk_file" ] || { echo "macbox: no shader package at $pk_file; whole-package pass skipped" >&2; return 0; }
    pk_env=$(env | grep '^MACBOX_' | grep -Ev '^MACBOX_(PRECOMPILE|WINDOW|FULLSCREEN|FPS_HUD|METALFX|METAL_RETINA|COMPILE_GATE|GRAPHICS_BUDGET_MS|COMPUTE_BUDGET_MS|SCREEN_PASS_WAIT|PIPELINE_WORKERS|PIPELINE_DEMAND_WORKERS|PIPELINE_IDLE|PIPELINE_BOOK|METAL_COMPILER_JOBS|LOG|KEYS|APP_NAME|STATS|ALT_ROOT|PRESENT_|METAL_STATS|READ_STATS|KBM_PROMPTS|MOUSE_|TRACKPAD_|SCROLL_|ACTIVATE|ONE_PAD|GAME_FEEL|AUDIO_MUTE|DATA_DIR|SHADER_CACHE_KEEP|PACKAGE_IDENTITY)' | LC_ALL=C sort | cksum | cut -d' ' -f1)
    pk_identity=$(printf 'bridge %s env %s cache %s' "$(stat -f '%m %z' "$UNIX_SO" 2>/dev/null)" "$pk_env" "$MACBOX_METAL_CACHE")
    printf '%s\ngdk-run %s\npackage %s\n' "$pk_identity" "$(stat -f '%m %z' "$pc_exe" 2>/dev/null)" \
        "$(stat -f '%m %z' "$pk_file" 2>/dev/null)" > "$pc_dir/package-run.new"
    pk_force=
    if [ "${MACBOX_PRECOMPILE_PACKAGE:-0}" = force ]; then
        pk_force=--force
    elif cmp -s "$pc_dir/package-run.new" "$pc_dir/package-run"; then
        return 0
    fi
    # The shader cache (MACBOX_CACHE_DIR is a Wine path by now) and the
    # Metal caches, measured before and after.
    if [ -n "${MACBOX_CACHE_DIR:-}" ]; then
        pk_cache="$(printf '%s' "$MACBOX_CACHE_DIR" | sed 's|^[Zz]:||' | tr '\\' '/')/shaders"
    else
        pk_cache=$(ls -d "$WINEPREFIX"/drive_c/users/*/AppData/Local/macbox/cache/shaders 2>/dev/null | head -1)
    fi
    pk_before=$(du -sk "$pk_cache" "$MACBOX_METAL_CACHE" 2>/dev/null | awk '{s += $1} END {print s + 0}')
    echo "macbox: preparing every shader in the shader package (once per translator build)" >&2
    pc_progress="$pc_dir/progress"
    printf '0 0 0 package\n' > "$pc_progress"
    pc_window_start "$pc_dir" "$pc_progress"
    pk_code=0
    MACBOX_PACKAGE_IDENTITY="$pk_identity" \
    MACBOX_METAL_COMPILER_JOBS="${MACBOX_METAL_COMPILER_JOBS:-$(sysctl -n hw.logicalcpu 2>/dev/null || echo 8)}" \
        "$WINE" "$pc_exe" precompile-package --package "$(winpath "$pk_file")" \
        --progress "$(winpath "$pc_progress")" --stamp "$(winpath "$pc_dir/package.stamp")" \
        --limit "${MACBOX_PRECOMPILE_PACKAGE_LIMIT:-3600}" $pk_force || pk_code=$?
    pc_window_stop "$pc_progress"
    pk_after=$(du -sk "$pk_cache" "$MACBOX_METAL_CACHE" 2>/dev/null | awk '{s += $1} END {print s + 0}')
    echo "macbox: shader and Metal caches grew by $(( (pk_after - pk_before) / 1024 )) MiB (now $(( pk_after / 1024 )) MiB)" >&2
    case "$pk_code" in
        0) mv -f "$pc_dir/package-run.new" "$pc_dir/package-run" ;;
        *) echo "macbox: whole-package pass ended early (status $pk_code); the next start goes on" >&2 ;;
    esac
    return 0
}
# The title's shader package: beside its executable (the argument ending in
# .exe, a Wine path by now) unless MACBOX_PRECOMPILE_PACKAGE_FILE names it.
package_file() {
    if [ -n "${MACBOX_PRECOMPILE_PACKAGE_FILE:-}" ]; then
        printf '%s' "$MACBOX_PRECOMPILE_PACKAGE_FILE"
        return
    fi
    for a in "$@"; do
        case "$a" in
            *.exe|*.EXE)
                printf '%s/shaders.rpf' "$(dirname "$(printf '%s' "$a" | sed 's|^[Zz]:||' | tr '\\' '/')")"
                return ;;
        esac
    done
}
# ---- END whole-package shader pass ----

if [ "${1:-}" = run ] && [ "$MACBOX_GPU" = metal ]; then
    case " $* " in
        *" --execute "*)
            [ "${MACBOX_PRECOMPILE_PACKAGE:-0}" != 0 ] && package_first "$(package_file "$@")"
            [ "${MACBOX_PRECOMPILE:-1}" != 0 ] && precompile_first ;;
    esac
fi
# ---- END ahead-of-time pipeline precompile ----

# ---- BEGIN save backups (MACBOX_SAVE_BACKUPS) ----
# Before each title start, copy the titles' save folders (progress, profile and
# settings saves) to ~/Library/Application Support/MacBox/save-backups/<time>,
# keeping the newest MACBOX_SAVE_BACKUPS copies (default 10; 0 = off). A copy
# is only made when something changed since the newest backup.
if [ "${1:-}" = run ] && [ "${MACBOX_SAVE_BACKUPS:-10}" != 0 ]; then
    (
        data="$WINEPREFIX/drive_c/users/crossover/AppData/Local/macbox/data"
        dest="$HOME/Library/Application Support/MacBox/save-backups"
        [ -d "$data" ] || exit 0
        mkdir -p "$dest"
        newest=$(ls -1 "$dest" 2>/dev/null | sort | tail -1)
        if [ -n "$newest" ] && diff -rq "$data" "$dest/$newest" -x temp -x 'crashes.log' >/dev/null 2>&1; then
            exit 0
        fi
        stamp=$(date +%Y%m%d-%H%M%S)
        mkdir -p "$dest/$stamp"
        for t in "$data"/*/; do
            name=$(basename "$t")
            mkdir -p "$dest/$stamp/$name"
            for part in saves storage; do
                [ -d "$t$part" ] && cp -Rp "$t$part" "$dest/$stamp/$name/"
            done
        done
        keep="${MACBOX_SAVE_BACKUPS:-10}"
        ls -1 "$dest" | sort | awk -v k="$keep" '{a[NR]=$0} END {for (i = 1; i <= NR - k; i++) print a[i]}' |
            while read -r old; do [ -n "$old" ] && rm -rf "$dest/$old"; done
        echo "save backup: $dest/$stamp" >&2
    ) || true
fi
# ---- END save backups ----

exec "$WINE" "$target_dir/$TARGET/release/gdk-run.exe" "$@"
