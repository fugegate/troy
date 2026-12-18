#!/bin/sh
# Builds the bridge to Metal for MACBOX_GPU=metal (crates/gdk-gpu/src/metal):
#   tools/macos/metal-bridge.sh OUTPUT_DIR WINDOWS_CC
# It writes OUTPUT_DIR/x86_64-unix/macbox_metal.so, an x86_64 macOS library
# that calls Metal, and OUTPUT_DIR/x86_64-windows/macbox_metal.dll, a PE stub
# marked as a Wine builtin DLL. Wine loads the stub with the library as its
# unix side when OUTPUT_DIR is on WINEDLLPATH. MacBox loads the stub by its
# full path (MACBOX_METAL_DLL) or from beside gdk-run.exe; Wine then loads
# the WINEDLLPATH copy and binds the library to it.
#
# WINDOWS_CC is the llvm-mingw clang for x86_64-w64-mingw32. The sources are
# kept here because the repository's asset policy allows shell scripts but
# not C or Objective-C files. The library is x86_64 because gdk-run.exe runs
# under Rosetta: one process, one architecture. macOS 15 is the floor: the
# backend keeps all its memory resident through one MTLResidencySet.
set -e
out="$1"
cc="$2"
[ -n "$out" ] && [ -n "$cc" ] || { echo "usage: $0 OUTPUT_DIR WINDOWS_CC" >&2; exit 2; }
# MACBOX_BRIDGE_ARCH=arm64 builds the library for an ARM64 Wine host instead
# (OUTPUT_DIR/aarch64-unix); the PE stub stays x86_64 either way.
arch="${MACBOX_BRIDGE_ARCH:-x86_64}"
case "$arch" in
    x86_64) unix=x86_64-unix ;;
    arm64) unix=aarch64-unix ;;
    *) echo "MACBOX_BRIDGE_ARCH must be x86_64 or arm64" >&2; exit 2 ;;
esac
mkdir -p "$out/$unix" "$out/x86_64-windows"
so="$out/$unix/macbox_metal.so"
dll="$out/x86_64-windows/macbox_metal.dll"
so_tmp="$so.tmp.$$"
dll_tmp="$dll.tmp.$$"
trap 'rm -f "$so_tmp" "$dll_tmp"' EXIT

/usr/bin/clang -arch "$arch" -mmacosx-version-min=15.0 -O2 -g -fobjc-arc -fvisibility=hidden \
    -Wall -Wno-unused-function -dynamiclib -install_name @rpath/macbox_metal.so -o "$so_tmp" \
    -x objective-c - -framework Metal -framework MetalFX -framework QuartzCore -framework Foundation -framework AppKit -framework IOKit <<'OBJC'
// The unix side of MacBox's Metal backend. Wine calls these entries from
// gdk-run.exe through ntdll's __wine_unix_call with one argument pointer, on
// the calling thread's unix stack (1 MiB). Every argument struct holds only
// 64-bit words and byte arrays, so Win64 and SysV lay it out alike; the Rust
// side (crates/gdk-gpu/src/metal/bridge.rs) declares the same structs.
//
// Objects are handed to the PE side as handles: a retained pointer as a
// 64-bit word, released by the release entry. Both halves share one address
// space, so the PE side's memory (command streams, argument bytes, uploads)
// is read here in place.
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#if __has_include(<MetalFX/MTLFXFrameInterpolator.h>)
#define MACBOX_HAVE_MFX_FG 1
#else
#define MACBOX_HAVE_MFX_FG 0
#endif
#import <QuartzCore/QuartzCore.h>
#import <QuartzCore/CAMetalLayer.h>
#import <AppKit/AppKit.h>
#include <IOKit/IOKitLib.h>
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <errno.h>
#include <math.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <stdlib.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <mach/mach_vm.h>
#include <os/lock.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <mach/thread_policy.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>
#include <fcntl.h>
#include <mach/machine.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <pthread/spawn.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/wait.h>

typedef uint32_t NTSTATUS;
typedef uint64_t u64;

// Raised whenever an entry, an argument struct or a stream command changes.
#define ABI 26

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLSharedEvent> event;
// Every resource is untracked, so Metal orders nothing by itself: `fence`
// orders compute/blit/present transitions, while `rfence` tracks render-pass
// fragment completion so consecutive barrier-free render passes can overlap
// vertex/mesh tiling with the prior pass's fragment stage on Apple Silicon TBDR.
static id<MTLFence> fence;
static id<MTLFence> rfence;
static int rfence_armed;
static int render_barrier_pending;
static id<MTLResidencySet> residency;
static os_unfair_lock residency_lock = OS_UNFAIR_LOCK_INIT;
static int residency_added;
static u64 residency_removed;
// Wraps of title memory and standalone textures come and go every frame. A
// commit makes the driver wire a set's memory again, which takes hundreds of
// ms for the big set (heaps, the title's physical memory): they live in a
// set of their own, marked with `churn_key`.
static id<MTLResidencySet> residency_churn;
static int churn_added;
static u64 churn_removed;
static const char churn_key;
// Commits each set with additions, or with at least `removed_min` (> 0) removals.
static int commit_residency_locked(u64 removed_min)
{
    int n = 0;
    if (residency_added || (removed_min && residency_removed >= removed_min)) {
        [residency commit];
        residency_added = 0;
        residency_removed = 0;
        n++;
    }
    if (churn_added || (removed_min && churn_removed >= removed_min)) {
        [residency_churn commit];
        churn_added = 0;
        churn_removed = 0;
        n++;
    }
    return n;
}
static void leave_residency(id<MTLAllocation> allocation)
{
    os_unfair_lock_lock(&residency_lock);
    if (objc_getAssociatedObject(allocation, &churn_key)) {
        [residency_churn removeAllocation:allocation];
        churn_removed++;
    } else {
        [residency removeAllocation:allocation];
        residency_removed++;
    }
    os_unfair_lock_unlock(&residency_lock);
}
static NSString *const WRAP_LABEL = @"wrap";
static _Atomic u64 res_wrap_cnt, res_wrap_bytes;
static _Atomic u64 res_th_cnt, res_th_bytes;
static _Atomic u64 res_rh_cnt, res_rh_bytes;
static _Atomic u64 res_bh_cnt, res_bh_bytes;
static _Atomic u64 res_stex_cnt, res_stex_bytes;
static _Atomic u64 res_sbuf_cnt, res_sbuf_bytes;
// Metal IR (converted MTLLibrary + reflection) and sharded MTLBinaryArchive cache.
// `read_archives` is loaded once at init and never mutated, so all pipeline worker
// threads look up cached binaries lock-free in parallel. Cache misses compile and
// return immediately, then record asynchronously into a small <=32 MiB delta shard
// on a background serial queue (never blocking lookups or stalling on huge saves).
static NSString *ir_cache_dir;
static NSString *archive_root;
static NSMutableDictionary<NSString *, NSArray *> *ir_cache;
static os_unfair_lock ir_cache_lock = OS_UNFAIR_LOCK_INIT;
static NSArray<id<MTLBinaryArchive>> *read_archives;
// Separate binary archive write streams for vertex render (0), compute (1),
// mesh+fragment (2), object+mesh+fragment geometry emulation (3) and vertex
// render pipelines without a fragment function (4, depth only) so Apple's
// gpuarchiver never mixes mismatched pipeline stage layouts in one shard.
enum { ARCHIVE_KIND_RENDER = 0, ARCHIVE_KIND_COMPUTE = 1, ARCHIVE_KIND_MESH = 2, ARCHIVE_KIND_GEOM = 3, ARCHIVE_KIND_DEPTH = 4, ARCHIVE_KINDS = 5 };
// The same archives by the kind they were written as (render and depth-only
// together: both are vertex render pipelines), so a lookup searches only the
// shards a pipeline of that kind can be in; `archive_lookup` falls back to
// all of them.
static NSArray<id<MTLBinaryArchive>> *kind_archives[ARCHIVE_KINDS];
static NSArray<id<MTLBinaryArchive>> *vertex_archives;
static NSString *write_archive_path[ARCHIVE_KINDS];
static id<MTLBinaryArchive> write_archive[ARCHIVE_KINDS];
static int write_archive_loaded[ARCHIVE_KINDS];
static int write_shard_idx[ARCHIVE_KINDS];
// Registers one pipeline's functions in an archive; nil, or why it could not.
typedef NSError *(^archive_add_fn)(id<MTLBinaryArchive>);
// What the shard being written holds: one entry per pipeline registered in
// it, @[key, archive_add_fn, poisoned], so a shard that will not serialize
// can be rebuilt without the pipeline that breaks it. Shards on disk are
// never reopened for writing, so these are all of the shard's pipelines.
static NSMutableArray<NSArray *> *write_entries[ARCHIVE_KINDS];
// Keys of pipelines that broke a shard: never registered again (they are
// compiled live each run). Kept in pipelines-skip.txt beside the shards.
static NSMutableSet<NSNumber *> *archive_skip;
static dispatch_queue_t archive_save_queue;
static _Atomic u64 archive_dirty_count[ARCHIVE_KINDS], archive_save_scheduled, archive_pending;
static _Atomic u64 archive_hits, archive_misses;
// Shards read at init, shards written to disk, and failures registering a
// pipeline, serializing a shard or moving it into place (`archive_stats`).
static _Atomic u64 archive_shards_loaded, archive_shards_written;
static _Atomic u64 archive_add_failures, archive_save_failures, archive_rename_failures;
// Pipelines found breaking a shard, shards rebuilt without them, and
// registrations left out because their key is in the skip list.
static _Atomic u64 archive_offenders, archive_rebuilds, archive_skipped;
// Tests only: see archive_poison_nth.
static u64 archive_poison;
// Tests only (the poison file holds `grown`): archives grown one
// registration at a time fail to serialize; fresh ones from the same
// pipelines do not.
static int archive_poison_grown;
static NSHashTable *grown_archives;
static int gpu_family;

static const u64 ARCHIVE_SHARD_MAX_BYTES = 32ull << 20;
// Shard indices 0..ARCHIVE_MAX_SHARDS per kind (file names keep two digits
// below 100, so caches written with the old cap of 99 load unchanged). At 96
// pipelines a shard, the old cap filled up (render and mesh) and every
// pipeline past it was compiled again on each start and never archived.
static const int ARCHIVE_MAX_SHARDS = 999;
// A shard is closed after this many pipelines: an MTLBinaryArchive grown one
// registration at a time past ~100 pipelines would at times no longer
// serialize, while a fresh one with the same pipelines did.
static const NSUInteger ARCHIVE_SHARD_MAX_ENTRIES = 96;

static NSString *archive_shard_path(int kind, int idx)
{
    if (!archive_root) return nil;
    if (kind == ARCHIVE_KIND_COMPUTE) {
        return [archive_root stringByAppendingPathComponent:[NSString stringWithFormat:@"pipelines-c-%02d.metallib", idx]];
    }
    if (kind == ARCHIVE_KIND_MESH) {
        return [archive_root stringByAppendingPathComponent:[NSString stringWithFormat:@"pipelines-m-%02d.metallib", idx]];
    }
    if (kind == ARCHIVE_KIND_GEOM) {
        return [archive_root stringByAppendingPathComponent:[NSString stringWithFormat:@"pipelines-g-%02d.metallib", idx]];
    }
    if (kind == ARCHIVE_KIND_DEPTH) {
        return [archive_root stringByAppendingPathComponent:[NSString stringWithFormat:@"pipelines-d-%02d.metallib", idx]];
    }
    if (idx <= 0) return [archive_root stringByAppendingPathComponent:@"pipelines.metallib"];
    return [archive_root stringByAppendingPathComponent:[NSString stringWithFormat:@"pipelines-%02d.metallib", idx]];
}

// Rate-limited: the first few archive write failures of each kind.
static void archive_warn(_Atomic u64 *count, const char *what, NSString *path, const char *why)
{
    if (atomic_fetch_add(count, 1) < 8)
        fprintf(stderr, "macbox_metal: binary archive %s failed for %s (%s)\n",
                what, path.lastPathComponent.UTF8String ?: "?", why ?: "?");
}

static u64 file_size_bytes(NSString *path)
{
    if (!path) return 0;
    struct stat st;
    return (stat(path.UTF8String, &st) == 0 && st.st_size > 0) ? (u64)st.st_size : 0;
}

// Find the existing prefix before creating a cache path. Inspect its real
// ancestors so a symlink cannot redirect a cache write into a source tree.
static BOOL external_cache_path(NSString *path)
{
    if (!path.isAbsolutePath || [path.pathComponents containsObject:@".."]) return NO;
    NSString *existing = path;
    struct stat st;
    while (lstat(existing.fileSystemRepresentation, &st) != 0) {
        if (errno != ENOENT) return NO;
        existing = existing.stringByDeletingLastPathComponent;
        if (!existing.length) return NO;
    }
    char *resolved = realpath(existing.fileSystemRepresentation, NULL);
    if (!resolved) return NO;
    NSString *ancestor = [[NSFileManager defaultManager]
        stringWithFileSystemRepresentation:resolved length:strlen(resolved)];
    free(resolved);
    while (ancestor.length) {
        NSString *marker = [ancestor stringByAppendingPathComponent:@".macbox-root"];
        if (lstat(marker.fileSystemRepresentation, &st) == 0 || (errno != ENOENT && errno != ENOTDIR)) return NO;
        if ([ancestor isEqualToString:@"/"]) break;
        ancestor = ancestor.stringByDeletingLastPathComponent;
    }
    return YES;
}

static uint64_t ir_compat_flags(void);

// `raw`: the cache folder the caller found in its environment (empty: none).
static int is_transient_compiler_error(NSError *error);
static u64 now_ns(void);

static void init_cache(const char *raw)
{
    for (gpu_family = 1010; gpu_family > 1001 && ![device supportsFamily:(MTLGPUFamily)gpu_family]; gpu_family--) {}
    ir_cache = [NSMutableDictionary new];
    if (!raw[0]) return;
    // Convert Wine Z:\... paths to POSIX /...
    char buf[1024];
    size_t i = 0, o = 0;
    if ((raw[0] == 'Z' || raw[0] == 'z') && raw[1] == ':') i = 2;
    for (; raw[i] && o + 1 < sizeof(buf); i++) buf[o++] = raw[i] == '\\' ? '/' : raw[i];
    buf[o] = 0;
    if (raw[i] || buf[0] != '/') return;
    NSString *base = [NSString stringWithUTF8String:buf];
    NSString *tag = [NSString stringWithFormat:@"metal-cache-v2-f%d-c%llx", gpu_family, (unsigned long long)ir_compat_flags()];
    NSString *root = [base stringByAppendingPathComponent:tag];
    ir_cache_dir = [root stringByAppendingPathComponent:@"ir"];
    archive_root = root;
    NSError *err = nil;
    if (!external_cache_path(ir_cache_dir) || ![[NSFileManager defaultManager] createDirectoryAtPath:ir_cache_dir withIntermediateDirectories:YES attributes:nil error:&err]) {
        fprintf(stderr, "macbox_metal: cache %s unusable (%s); pipelines are not cached\n",
                root.UTF8String ?: "?", err ? err.localizedDescription.UTF8String ?: "?" : "inside the source tree");
        ir_cache_dir = nil;
        archive_root = nil;
        return;
    }
    dispatch_queue_attr_t qa = dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_BACKGROUND, 0);
    archive_save_queue = dispatch_queue_create("macbox.metal.archive_save", qa);
    archive_skip = [NSMutableSet new];
    NSString *poison = [NSString stringWithContentsOfFile:[base stringByAppendingPathComponent:@"macbox-test-archive-poison"]
                                                 encoding:NSUTF8StringEncoding error:nil];
    archive_poison = poison ? strtoull(poison.UTF8String ?: "", NULL, 10) : 0;
    archive_poison_grown = [poison hasPrefix:@"grown"];
    grown_archives = [NSHashTable weakObjectsHashTable];
    NSString *skip_list = [NSString stringWithContentsOfFile:[root stringByAppendingPathComponent:@"pipelines-skip.txt"]
                                                    encoding:NSUTF8StringEncoding error:nil];
    for (NSString *line in [skip_list componentsSeparatedByString:@"\n"]) {
        unsigned long long key = strtoull(line.UTF8String ?: "", NULL, 16);
        if (key) [archive_skip addObject:@(key)];
    }
    // Leftovers of interrupted saves, older than an hour (so never another
    // running process's): Metal's own UUID-named temporary .metallib files
    // and our `.tmp.<pid>` / `.probe.<pid>` files.
    dispatch_async(archive_save_queue, ^{
        @autoreleasepool {
            NSArray<NSString *> *names = [[NSFileManager defaultManager] contentsOfDirectoryAtPath:root error:nil];
            time_t now = time(NULL);
            u64 removed = 0, bytes = 0;
            for (NSString *name in names) {
                BOOL uuid = [name.pathExtension isEqualToString:@"metallib"]
                    && [[NSUUID alloc] initWithUUIDString:name.stringByDeletingPathExtension] != nil;
                NSRange tmp = [name rangeOfString:@".metallib.tmp."];
                if (tmp.location == NSNotFound) tmp = [name rangeOfString:@".metallib.probe."];
                BOOL ours = tmp.location != NSNotFound && [name hasPrefix:@"pipelines"];
                if (ours) {
                    NSString *pid = [name substringFromIndex:NSMaxRange(tmp)];
                    ours = pid.length > 0 && [pid rangeOfCharacterFromSet:[NSCharacterSet decimalDigitCharacterSet].invertedSet].location == NSNotFound;
                }
                if (!uuid && !ours) continue;
                NSString *path = [root stringByAppendingPathComponent:name];
                struct stat st;
                if (lstat(path.fileSystemRepresentation, &st) != 0 || !S_ISREG(st.st_mode) || now - st.st_mtime < 3600) continue;
                if (!external_cache_path(path) || unlink(path.fileSystemRepresentation) != 0) continue;
                removed++;
                bytes += (u64)st.st_size;
            }
            if (removed)
                fprintf(stderr, "macbox_metal: binary archive: removed %llu leftover files of interrupted saves (%llu MiB)\n",
                        (unsigned long long)removed, (unsigned long long)(bytes >> 20));
        }
    });
    NSMutableArray<id<MTLBinaryArchive>> *loaded = [NSMutableArray new];
    for (int kind = 0; kind < ARCHIVE_KINDS; kind++) {
        NSUInteger first_of_kind = loaded.count;
        int last_existing = -1;
        for (int idx = 0; idx <= ARCHIVE_MAX_SHARDS; idx++) {
            NSString *p = archive_shard_path(kind, idx);
            u64 sz = file_size_bytes(p);
            if (!sz) continue;
            MTLBinaryArchiveDescriptor *bd = [MTLBinaryArchiveDescriptor new];
            bd.url = [NSURL fileURLWithPath:p];
            err = nil;
            id<MTLBinaryArchive> a = [device newBinaryArchiveWithDescriptor:bd error:&err];
            if (a) {
                [loaded addObject:a];
                atomic_fetch_add(&archive_shards_loaded, 1);
                last_existing = idx;
            } else {
                fprintf(stderr, "macbox_metal: binary archive %s reload failed (%s), skipping\n",
                        p.lastPathComponent.UTF8String ?: "?", err.localizedDescription.UTF8String ?: "?");
            }
        }
        // New pipelines go into a new shard after the last one: a shard on
        // disk is never reopened for writing, so everything in the shard
        // being written was registered by this run and can be registered
        // again if the shard has to be rebuilt. (Reopened shards carried
        // pipelines no run could re-register, and one gpuarchiver would not
        // pack failed every later save of that shard.) Past the last index,
        // nothing more is written.
        kind_archives[kind] = [loaded subarrayWithRange:NSMakeRange(first_of_kind, loaded.count - first_of_kind)];
        write_shard_idx[kind] = last_existing + 1;
        write_archive_path[kind] = write_shard_idx[kind] <= ARCHIVE_MAX_SHARDS ? archive_shard_path(kind, write_shard_idx[kind]) : nil;
    }
    read_archives = [loaded copy];
    vertex_archives = [kind_archives[ARCHIVE_KIND_RENDER] arrayByAddingObjectsFromArray:kind_archives[ARCHIVE_KIND_DEPTH]];
}

// A pipeline from the archives: `make` is given the shards of its kind
// first (`kind` -1: render or depth-only), then, on a miss, all of them
// (shards written by builds that filed some pipelines under another kind).
static id archive_lookup(int kind, id (^make)(NSArray<id<MTLBinaryArchive>> *archives))
{
    NSArray<id<MTLBinaryArchive>> *own = kind < 0 ? vertex_archives : kind_archives[kind];
    id pipeline = own.count ? make(own) : nil;
    if (!pipeline && own.count < read_archives.count) pipeline = make(read_archives);
    return pipeline;
}

static void ensure_write_archive_on_queue(int kind)
{
    if (write_archive_loaded[kind]) return;
    write_archive_loaded[kind] = 1;
    write_entries[kind] = [NSMutableArray new];
    if (!write_archive_path[kind]) return;
    NSError *err = nil;
    write_archive[kind] = [device newBinaryArchiveWithDescriptor:[MTLBinaryArchiveDescriptor new] error:&err];
    if (!write_archive[kind]) archive_warn(&archive_save_failures, "creation", write_archive_path[kind], err.localizedDescription.UTF8String);
    else if (archive_poison_grown) [grown_archives addObject:write_archive[kind]];
}

// Tests: with a file `macbox-test-archive-poison` holding n in the cache
// folder (read at init; Wine does not hand a child's Windows environment to
// this side), the n-th pipeline this process registers makes every archive
// holding it fail to serialize, as one gpuarchiver cannot pack does.
static u64 archive_poison_nth(void)
{
    return archive_poison;
}

// Serializes `a`, which holds `entries`, to `url`.
static BOOL archive_serialize(id<MTLBinaryArchive> a, NSArray<NSArray *> *entries, NSURL *url, NSError **err)
{
    if (archive_poison_grown && [grown_archives containsObject:a]) {
        if (err) *err = [NSError errorWithDomain:@"macbox" code:1 userInfo:@{NSLocalizedDescriptionKey:
            @"test poison: grown archive"}];
        return NO;
    }
    if (archive_poison_nth()) {
        for (NSArray *e in entries) {
            if ([e[2] boolValue]) {
                if (err) *err = [NSError errorWithDomain:@"macbox" code:1 userInfo:@{NSLocalizedDescriptionKey:
                    @"test poison: expecting 'fragment' stage in pipeline"}];
                return NO;
            }
        }
    }
    return [a serializeToURL:url error:err];
}

// A fresh archive with `entries` registered; those that registered go into
// `kept`.
static id<MTLBinaryArchive> archive_from_entries(NSArray<NSArray *> *entries, NSMutableArray<NSArray *> *kept)
{
    NSError *err = nil;
    id<MTLBinaryArchive> a = [device newBinaryArchiveWithDescriptor:[MTLBinaryArchiveDescriptor new] error:&err];
    if (!a) return nil;
    for (NSArray *e in entries) {
        archive_add_fn add = e[1];
        if (!add(a)) [kept addObject:e];
    }
    return a;
}

// Whether `entries` serialize together, tried through `tmp` (removed after);
// a transient compiler failure sets `*transient`.
static BOOL entries_serialize(NSArray<NSArray *> *entries, NSString *tmp, int *transient)
{
    @autoreleasepool {
        NSMutableArray<NSArray *> *kept = [NSMutableArray new];
        id<MTLBinaryArchive> a = archive_from_entries(entries, kept);
        if (!a) return NO;
        NSError *err = nil;
        BOOL ok = archive_serialize(a, kept, [NSURL fileURLWithPath:tmp], &err);
        unlink(tmp.UTF8String);
        if (!ok && is_transient_compiler_error(err)) *transient = 1;
        return ok;
    }
}

// Bisects `entries`, which do not serialize together, for those that do not
// serialize even alone, into `out`.
static void find_offenders(NSArray<NSArray *> *entries, NSString *tmp, NSMutableArray<NSArray *> *out, int *transient)
{
    if (*transient) return;
    if (entries.count <= 1) {
        [out addObjectsFromArray:entries];
        return;
    }
    NSUInteger half = entries.count / 2;
    NSArray<NSArray *> *parts[2] = {
        [entries subarrayWithRange:NSMakeRange(0, half)],
        [entries subarrayWithRange:NSMakeRange(half, entries.count - half)],
    };
    for (int i = 0; i < 2 && !*transient; i++) {
        if (!entries_serialize(parts[i], tmp, transient) && !*transient) find_offenders(parts[i], tmp, out, transient);
    }
}

// Puts a pipeline that breaks shards on the skip list, for this run and
// the next ones.
static void skip_offender_on_queue(int kind, NSArray *entry, const char *why)
{
    NSNumber *key = entry[0];
    atomic_fetch_add(&archive_offenders, 1);
    if ([archive_skip containsObject:key]) return;
    [archive_skip addObject:key];
    fprintf(stderr, "macbox_metal: binary archive: pipeline %016llx (kind %d) breaks its shard and is no longer archived (%s)\n",
            key.unsignedLongLongValue, kind, why ?: "?");
    NSString *path = [archive_root stringByAppendingPathComponent:@"pipelines-skip.txt"];
    if (!external_cache_path(path)) return;
    int fd = open(path.fileSystemRepresentation, O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (fd < 0) return;
    char line[32];
    int n = snprintf(line, sizeof(line), "%016llx\n", key.unsignedLongLongValue);
    if (write(fd, line, (size_t)n) != n) {}
    close(fd);
}

// Writes `a` (holding `entries`) as the shard of `kind` being written,
// through a temporary file: 0 when written, 1 when it would not serialize
// (`*err`), 2 for any other failure (already reported).
static int write_shard_on_queue(int kind, id<MTLBinaryArchive> a, NSArray<NSArray *> *entries, NSError **err)
{
    NSString *path = write_archive_path[kind];
    NSString *tmp = [NSString stringWithFormat:@"%@.tmp.%d", path, (int)getpid()];
    if (!external_cache_path(tmp) || !external_cache_path(path)) {
        archive_warn(&archive_save_failures, "save", path, "path inside the source tree");
        return 2;
    }
    if (!archive_serialize(a, entries, [NSURL fileURLWithPath:tmp], err)) {
        unlink(tmp.UTF8String);
        return 1;
    }
    if (rename(tmp.UTF8String, path.UTF8String) != 0) {
        archive_warn(&archive_rename_failures, "rename", path, strerror(errno));
        unlink(tmp.UTF8String);
        return 2;
    }
    atomic_fetch_add(&archive_shards_written, 1);
    return 0;
}

// Moves the writes of `kind` to a fresh shard at the next index.
static void next_write_shard_on_queue(int kind)
{
    write_archive[kind] = nil;
    write_archive_loaded[kind] = 0;
    write_entries[kind] = nil;
    if (write_shard_idx[kind] < ARCHIVE_MAX_SHARDS) {
        write_shard_idx[kind]++;
        write_archive_path[kind] = archive_shard_path(kind, write_shard_idx[kind]);
    } else if (write_archive_path[kind]) {
        fprintf(stderr, "macbox_metal: binary archive: all %d shards of kind %d are used; new pipelines of that kind are not archived\n",
                ARCHIVE_MAX_SHARDS + 1, kind);
        write_archive_path[kind] = nil;
    }
}

// After a shard of `kind` is written: a full one is closed.
static void shard_written_on_queue(int kind)
{
    if (file_size_bytes(write_archive_path[kind]) >= ARCHIVE_SHARD_MAX_BYTES
        || write_entries[kind].count >= ARCHIVE_SHARD_MAX_ENTRIES) next_write_shard_on_queue(kind);
}

// Writes `entries` (none of which fails alone) as the shard of `kind` being
// written, and makes them its write archive. Pipelines that fail only
// together are split over shards of their own, at most `depth` times.
static void write_entries_on_queue(int kind, NSArray<NSArray *> *entries, int depth)
{
    if (!write_archive_path[kind]) return;
    NSMutableArray<NSArray *> *kept = [NSMutableArray new];
    id<MTLBinaryArchive> a = archive_from_entries(entries, kept);
    if (!a) {
        next_write_shard_on_queue(kind);
        return;
    }
    write_archive[kind] = a;
    write_entries[kind] = kept;
    write_archive_loaded[kind] = 1;
    if (!kept.count) return;
    NSError *err = nil;
    int r = write_shard_on_queue(kind, a, kept, &err);
    if (r == 0) {
        shard_written_on_queue(kind);
        return;
    }
    if (r == 2) return;
    archive_warn(&archive_save_failures, "serialization (rebuilt shard)", write_archive_path[kind], err.localizedDescription.UTF8String);
    if (kept.count == 1) {
        skip_offender_on_queue(kind, kept[0], err.localizedDescription.UTF8String);
        write_archive[kind] = nil;
        write_archive_loaded[kind] = 0;
        return;
    }
    if (depth <= 0) {
        // Left out for this run only: compiled again (and retried) next run.
        fprintf(stderr, "macbox_metal: binary archive %s: %lu pipelines still fail together; not archived this run\n",
                write_archive_path[kind].lastPathComponent.UTF8String ?: "?", (unsigned long)kept.count);
        write_archive[kind] = nil;
        write_archive_loaded[kind] = 0;
        return;
    }
    NSUInteger half = kept.count / 2;
    write_entries_on_queue(kind, [kept subarrayWithRange:NSMakeRange(0, half)], depth - 1);
    next_write_shard_on_queue(kind);
    write_entries_on_queue(kind, [kept subarrayWithRange:NSMakeRange(half, kept.count - half)], depth - 1);
}

// The shard of `kind` would not serialize (not transiently): rebuilds it
// without the pipelines that break it, which go on the skip list.
static void rebuild_shard_on_queue(int kind, u64 dirty)
{
    NSArray<NSArray *> *entries = [write_entries[kind] copy] ?: @[];
    u64 fresh_started = now_ns();
    {
        // First the same pipelines in a fresh archive: usually it is the
        // grown archive object that will not serialize, not a pipeline.
        NSMutableArray<NSArray *> *kept = [NSMutableArray new];
        id<MTLBinaryArchive> a = archive_from_entries(entries, kept);
        NSError *err = nil;
        int r = a ? write_shard_on_queue(kind, a, kept, &err) : 2;
        if (r == 0 || r == 2) {
            if (a) {
                write_archive[kind] = a;
                write_entries[kind] = kept;
                write_archive_loaded[kind] = 1;
            }
            if (r == 0) {
                atomic_fetch_add(&archive_rebuilds, 1);
                fprintf(stderr, "macbox_metal: binary archive %s: rewritten from a fresh archive with all %lu pipelines (%llu ms)\n",
                        write_archive_path[kind].lastPathComponent.UTF8String ?: "?", (unsigned long)kept.count,
                        (unsigned long long)((now_ns() - fresh_started) / 1000000));
                shard_written_on_queue(kind);
            }
            return;
        }
        if (is_transient_compiler_error(err)) {
            atomic_fetch_add(&archive_dirty_count[kind], dirty);
            return;
        }
    }
    NSString *probe = [NSString stringWithFormat:@"%@.probe.%d", write_archive_path[kind], (int)getpid()];
    if (!external_cache_path(probe)) return;
    u64 started = now_ns();
    int transient = 0;
    NSMutableArray<NSArray *> *bad = [NSMutableArray new];
    find_offenders(entries, probe, bad, &transient);
    if (transient) {
        // Try again at the next save.
        atomic_fetch_add(&archive_dirty_count[kind], dirty);
        return;
    }
    atomic_fetch_add(&archive_rebuilds, 1);
    NSMutableArray<NSArray *> *good = [NSMutableArray arrayWithCapacity:entries.count];
    for (NSArray *e in entries) {
        if ([bad indexOfObjectIdenticalTo:e] == NSNotFound) [good addObject:e];
    }
    for (NSArray *e in bad) skip_offender_on_queue(kind, e, "fails to serialize even alone");
    fprintf(stderr, "macbox_metal: binary archive %s: rebuilding with %lu of %lu pipelines (%llu ms to find %lu that break it)\n",
            write_archive_path[kind].lastPathComponent.UTF8String ?: "?", (unsigned long)good.count,
            (unsigned long)entries.count, (unsigned long long)((now_ns() - started) / 1000000), (unsigned long)bad.count);
    write_entries_on_queue(kind, good, 3);
}

static void save_archive_kind_on_queue(int kind)
{
    if (!write_archive[kind] || !write_archive_path[kind]) return;
    u64 dirty = atomic_exchange(&archive_dirty_count[kind], 0);
    if (!dirty) return;
    NSError *err = nil;
    int r = write_shard_on_queue(kind, write_archive[kind], write_entries[kind], &err);
    if (r == 0) {
        shard_written_on_queue(kind);
        return;
    }
    if (r == 2) return;
    archive_warn(&archive_save_failures, "serialization", write_archive_path[kind], err.localizedDescription.UTF8String);
    if (is_transient_compiler_error(err)) {
        atomic_fetch_add(&archive_dirty_count[kind], dirty);
        return;
    }
    rebuild_shard_on_queue(kind, dirty);
}

static void save_archive_on_queue(void)
{
    for (int kind = 0; kind < ARCHIVE_KINDS; kind++) {
        save_archive_kind_on_queue(kind);
    }
}

static void mark_archive_dirty_on_queue(int kind)
{
    u64 n = atomic_fetch_add(&archive_dirty_count[kind], 1) + 1;
    if (!archive_save_queue) return;
    if (n >= 128 || write_entries[kind].count >= ARCHIVE_SHARD_MAX_ENTRIES) {
        save_archive_kind_on_queue(kind);
        return;
    }
    if (atomic_exchange(&archive_save_scheduled, 1) == 0) {
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 15LL * NSEC_PER_SEC), archive_save_queue, ^{
            @autoreleasepool {
                save_archive_on_queue();
            }
            atomic_store(&archive_save_scheduled, 0);
        });
    }
}

static int archive_write_enabled(void)
{
    static int on = -1;
    if (on < 0) on = !getenv("MTL_SHADER_VALIDATION");
    return on && archive_save_queue != nil;
}

// An archive registration's error, never nil.
static NSError *archive_add_error(NSError *e)
{
    return e ?: [NSError errorWithDomain:@"macbox" code:2 userInfo:@{NSLocalizedDescriptionKey: @"registration failed"}];
}

// FNV-1a over `len` bytes at `p`, continuing from `h`: what names a pipeline
// on the skip list across runs (its programs and state).
static u64 archive_key_add(u64 h, const void *p, u64 len)
{
    const unsigned char *b = p;
    for (u64 i = 0; i < len; i++) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

// Records a pipeline compiled live in the shard of `kind` being written,
// on the archive queue; `what` names it in warnings.
static void enqueue_archive_add(int kind, u64 key, const char *what, archive_add_fn add_fn)
{
    if (!archive_write_enabled()) return;
    if (atomic_fetch_add(&archive_pending, 1) >= 4096) {
        atomic_fetch_sub(&archive_pending, 1);
        return;
    }
    archive_add_fn add = [add_fn copy];
    dispatch_async(archive_save_queue, ^{
        @autoreleasepool {
            static u64 registered;
            if ([archive_skip containsObject:@(key)]) {
                atomic_fetch_add(&archive_skipped, 1);
            } else {
                ensure_write_archive_on_queue(kind);
                if (write_archive[kind]) {
                    NSError *e = add(write_archive[kind]);
                    if (e) {
                        archive_warn(&archive_add_failures, what, write_archive_path[kind], e.localizedDescription.UTF8String);
                    } else {
                        registered++;
                        BOOL poisoned = archive_poison_nth() == registered;
                        [write_entries[kind] addObject:@[@(key), add, @(poisoned)]];
                        mark_archive_dirty_on_queue(kind);
                    }
                }
            }
        }
        atomic_fetch_sub(&archive_pending, 1);
    });
}
// Serials are taken and committed under this lock, so they rise in the
// queue's order.
static pthread_mutex_t submit_lock = PTHREAD_MUTEX_INITIALIZER;
static u64 last_serial;
// PE memory: the last serial the GPU finished, and how many command buffers
// ended in an error.
static _Atomic u64 *completion_word;
static _Atomic u64 *error_word;
// Nanoseconds the GPU spent running command buffers, summed.
static _Atomic u64 *gpu_word;

static u64 now_ns(void)
{
    static mach_timebase_info_data_t base;
    if (!base.denom) mach_timebase_info(&base);
    return mach_absolute_time() * base.numer / base.denom;
}

// Opt-in GPU stream profiler (`MACBOX_METAL_STATS=1`: counts/frame;
// `MACBOX_METAL_STATS=2`: counts/frame + Apple Silicon hardware GPU pass timestamps).
static int metal_stats = -1;
struct stream_stats {
    u64 frames, cbs, words, tlab_bytes;
    u64 compute_enc, render_enc, blit_enc, render_pipelined;
    u64 dispatches, draws, mesh_draws;
    u64 ind_c_batches, ind_c_calls, ind_c_u1, ind_r_batches, ind_r_calls;
    u64 barriers_c, barriers_c_imp, barriers_r, barriers_c_lean, sync_depth, clear_uav, res_commits;
    // What came before each render pass, and passes that reopen the targets of the one before.
    u64 rp_after_compute, rp_after_blit, rp_after_barrier, rp_after_clamp, rp_same_targets;
    u64 res_commit_ns;
    u64 enc_cpu_ns;
    u64 last_report_ns;
};
static struct stream_stats gstats;
static _Atomic u64 gstats_gpu_gap_ns;
static _Atomic u64 gstats_gpu_gap_n02;
static _Atomic u64 gstats_gpu_gap_n2;
static _Atomic u64 gstats_gpu_gap_max_ns;
// Compute encoders left untimed because their command buffer used up its samples.
static _Atomic u64 gprof_untimed;
static double gstats_last_gpu_end;
static os_unfair_lock gstats_gap_lock = OS_UNFAIR_LOCK_INIT;

// Host time of the last commit of title work, under `submit_lock`.
static double last_commit_at;

// The GPU's idle time before a command buffer that ran from `gpu_start` to
// `gpu_end`, for the stats line; returns it in seconds (0 if none).
static double stats_note_gpu_span(double gpu_start, double gpu_end)
{
    double gap = 0.0;
    os_unfair_lock_lock(&gstats_gap_lock);
    if (gstats_last_gpu_end > 0.0 && gpu_start > gstats_last_gpu_end) {
        gap = gpu_start - gstats_last_gpu_end;
        if (gap < 1.0) {
            u64 gn = (u64)(gap * 1e9);
            atomic_fetch_add(&gstats_gpu_gap_ns, gn);
            if (gn > 200000ull) atomic_fetch_add(&gstats_gpu_gap_n02, 1);
            if (gn > 2000000ull) atomic_fetch_add(&gstats_gpu_gap_n2, 1);
            u64 prev_max = atomic_load(&gstats_gpu_gap_max_ns);
            while (gn > prev_max && !atomic_compare_exchange_weak(&gstats_gpu_gap_max_ns, &prev_max, gn)) {}
        }
    }
    if (gpu_end > gstats_last_gpu_end) gstats_last_gpu_end = gpu_end;
    os_unfair_lock_unlock(&gstats_gap_lock);
    return gap;
}

// `stats_note_gpu_span` for `done`. A gap past 100 ms is written at once with
// when `done` was committed: late after the commit before it, the CPU held the
// work back; late after its own commit, the GPU did.
static void note_gpu_gap(id<MTLCommandBuffer> done, const char *what, u64 serial, double committed, double prev_committed)
{
    double gap = stats_note_gpu_span(done.GPUStartTime, done.GPUEndTime);
    if (gap > 0.1 && gap < 1.0)
        fprintf(stderr,
                "macbox_metal: GPU idle %.0f ms before %s %llu: committed %.0f ms after the commit before, "
                "started %.0f ms after its own commit, ran %.1f ms\n",
                gap * 1e3, what, serial, (committed - prev_committed) * 1e3, (done.GPUStartTime - committed) * 1e3,
                (done.GPUEndTime - done.GPUStartTime) * 1e3);
}

enum {
    GPROF_COMP_TITLE = 0,
    GPROF_COMP_CLAMP = 1,
    GPROF_COMP_MIX   = 2,
    GPROF_COMP_AUX   = 3,
    GPROF_REND_VTX   = 4,
    GPROF_REND_FRAG  = 5,
    GPROF_REND_DEPTH = 6,
    GPROF_REND_COLOR = 7,
    GPROF_BLIT_SDEPTH = 8,
    GPROF_BLIT_OTHER  = 9,
    GPROF_CB_WALL_NS  = 10,
    GPROF_MFX_WALL_NS = 11,
    GPROF_BUCKETS     = 12,
    GPROF_MAX_SAMPLES = 4096,
    GPROF_MAX_RECS    = 2048,  // a compute or blit encoder takes 2 of the 4096 samples, a render pass 4
    GPROF_SLOTS       = 32,
};

struct gprof_rec {
    uint16_t kind;   // 0=compute, 1=render, 2=blit
    uint16_t flags;  // compute: 1=title 2=clamp 4=aux; render: 1=depth_only; blit: 1=sdepth 2=other
    uint16_t s0, s1, s2, s3;
    uint16_t rw, rh;
    uint32_t ndisp;  // compute: dispatch commands recorded in the encoder
    u64 cpipe;       // 0=none, ~0ull=multi-pipeline, else single pipeline handle
};

struct gprof_cmeta { u64 handle, hash; uint32_t dxil_len; uint16_t tx, ty, tz; };
struct gprof_chot  { u64 cpipe, ticks, encs, disp; };
// Whole-run totals per compute pipeline (`gpu_prog_run` line), in ms.
struct gprof_run { u64 cpipe; double ms, frames, encs, disp; };
static struct gprof_run gprof_run_tab[1024];
static u64 gprof_run_n;
static double gprof_run_frames, gprof_run_cb_ms, gprof_run_windows;
// Pipeline handle -> profiler key, for encoder labels (`MACBOX_METAL_STATS>=1`).
#define GPROF_KEYS 16384
static _Atomic u64 gprof_key_handle[GPROF_KEYS];
static _Atomic u64 gprof_key_value[GPROF_KEYS];
struct gprof_rhot  { uint16_t w, h, depth_only; u64 ticks, encs; };
static os_unfair_lock gprof_hot_lock = OS_UNFAIR_LOCK_INIT;
static struct gprof_cmeta gprof_cmeta_tab[4096];
static u64 gprof_cmeta_n;
static struct gprof_chot gprof_chot_tab[512];
static u64 gprof_chot_n;
static struct gprof_rhot gprof_rhot_tab[64];
static u64 gprof_rhot_n;

static void gprof_note_cpipe(u64 handle, const uint8_t *dxil, u64 len, u64 tx, u64 ty, u64 tz)
{
    u64 h = 14695981039346656037ull;
    for (u64 i = 0; i < len && i < 4096; i++) { h ^= dxil[i]; h *= 1099511628211ull; }
    h ^= len * 1099511628211ull;
    for (u64 i = 0, slot = (handle >> 4) * 0x9E3779B97F4A7C15ull; i < 64; i++) {
        u64 at = (slot + i) % GPROF_KEYS, expected = 0;
        if (atomic_compare_exchange_strong(&gprof_key_handle[at], &expected, handle) || expected == handle) {
            atomic_store(&gprof_key_value[at], h & 0xffffffffull);
            break;
        }
    }
    os_unfair_lock_lock(&gprof_hot_lock);
    if (gprof_cmeta_n < 4096) {
        gprof_cmeta_tab[gprof_cmeta_n++] = (struct gprof_cmeta){
            .handle = handle, .hash = h, .dxil_len = (uint32_t)len,
            .tx = (uint16_t)tx, .ty = (uint16_t)ty, .tz = (uint16_t)tz,
        };
    }
    os_unfair_lock_unlock(&gprof_hot_lock);
}

// The profiler key `gprof_note_cpipe` gave pipeline `handle`, or 0.
static u64 gprof_key_of(u64 handle)
{
    for (u64 i = 0, slot = (handle >> 4) * 0x9E3779B97F4A7C15ull; i < 64; i++) {
        u64 at = (slot + i) % GPROF_KEYS, hd = atomic_load_explicit(&gprof_key_handle[at], memory_order_relaxed);
        if (hd == handle) return atomic_load_explicit(&gprof_key_value[at], memory_order_relaxed);
        if (!hd) return 0;
    }
    return 0;
}

// `MACBOX_METAL_TRACE_KEYS=k1,k2,...` (profiler keys in hex, up to 8):
// what the dispatches of those compute programs are, logged every 10 s as
// `macbox_metal: trace <key>`. Diagnostic only: it changes no command.
// Per dispatch: the path (direct `dispatchThreadgroups`, an indirect one
// read straight from the title's record, or one through the clamp batch),
// the group counts (an indirect one's read at encoding and again when the
// command buffer completes: `stable` counts those equal, so arguments the
// CPU wrote; others came from the GPU), whether it opened its compute
// encoder and what ended the encoder before (`after`), and the compute
// memory barriers since the previous title dispatch.
#define TRACE_MAX_KEYS 8
#define TRACE_GRIDS 6
struct trace_grid { uint32_t g[3]; u64 n; };
struct trace_key {
    u64 key;
    u64 n, path[3], fresh, after[4], bars, zero, groups, stable, unread, grid_other;
    struct trace_grid grid[TRACE_GRIDS];
};
struct trace_rec {
    int8_t ki;
    uint8_t path, fresh, after, bars, _pad[3];
    uint32_t g[3];
    const uint32_t *args;
};
static struct trace_key trace_tab[TRACE_MAX_KEYS];
static int trace_n = -1;
static os_unfair_lock trace_lock = OS_UNFAIR_LOCK_INIT;
static u64 trace_t0;

static int trace_keys_on(void)
{
    if (trace_n < 0) {
        int n = 0;
        const char *v = getenv("MACBOX_METAL_TRACE_KEYS");
        while (v && *v && n < TRACE_MAX_KEYS) {
            char *end = NULL;
            unsigned long long k = strtoull(v, &end, 16);
            if (end == v) break;
            if (k) trace_tab[n++].key = k & 0xffffffffull;
            v = (*end == ',') ? end + 1 : end;
        }
        trace_n = n;
    }
    return trace_n;
}

// The `trace_tab` index of pipeline `handle`, or -1.
static int trace_index(u64 handle)
{
    if (trace_n <= 0 || !handle) return -1;
    u64 k = gprof_key_of(handle);
    for (int i = 0; k && i < trace_n; i++)
        if (trace_tab[i].key == k) return i;
    return -1;
}

static void trace_grid_note(struct trace_key *t, const uint32_t g[3])
{
    for (int i = 0; i < TRACE_GRIDS; i++) {
        struct trace_grid *e = &t->grid[i];
        if (e->n && e->g[0] == g[0] && e->g[1] == g[1] && e->g[2] == g[2]) { e->n++; return; }
        if (!e->n) { memcpy(e->g, g, sizeof(e->g)); e->n = 1; return; }
    }
    t->grid_other++;
}

// Where an indirect dispatch's group counts can be read on the CPU, or NULL.
static const uint32_t *trace_args(id<MTLBuffer> b, u64 off)
{
    if (!b || b.storageMode != MTLStorageModeShared) return NULL;
    uint8_t *c = (uint8_t *)b.contents;
    return c ? (const uint32_t *)(c + off) : NULL;
}

// Called when a command buffer that held traced dispatches completes.
static void trace_complete(const struct trace_rec *recs, u64 n)
{
    os_unfair_lock_lock(&trace_lock);
    for (u64 i = 0; i < n; i++) {
        const struct trace_rec *r = &recs[i];
        struct trace_key *t = &trace_tab[r->ki];
        uint32_t g[3] = { r->g[0], r->g[1], r->g[2] };
        if (r->path) {
            if (r->args) {
                uint32_t now[3] = { r->args[0], r->args[1], r->args[2] };
                if (now[0] == g[0] && now[1] == g[1] && now[2] == g[2]) t->stable++;
                memcpy(g, now, sizeof(g));
            } else {
                t->unread++;
            }
        }
        t->n++;
        t->path[r->path < 3 ? r->path : 2]++;
        if (r->fresh) { t->fresh++; t->after[r->after & 3]++; }
        t->bars += r->bars;
        u64 groups = (u64)g[0] * g[1] * g[2];
        if (!groups) t->zero++;
        t->groups += groups;
        trace_grid_note(t, g);
    }
    u64 now = now_ns();
    if (!trace_t0) trace_t0 = now;
    if (now - trace_t0 >= 10000000000ull) {
        double secs = (now - trace_t0) * 1e-9;
        for (int k = 0; k < trace_n; k++) {
            struct trace_key *t = &trace_tab[k];
            char grids[256];
            int at = 0;
            grids[0] = 0;
            for (int i = 0; i < TRACE_GRIDS && t->grid[i].n && at < (int)sizeof(grids) - 48; i++)
                at += snprintf(grids + at, sizeof(grids) - at, " %ux%ux%u:%llu", t->grid[i].g[0], t->grid[i].g[1], t->grid[i].g[2], t->grid[i].n);
            double d = t->n ? (double)t->n : 1.0;
            fprintf(stderr, "macbox_metal: trace %08llx (%.1fs): n=%llu path(direct=%llu ind=%llu clamped=%llu) fresh=%llu after(cb=%llu c=%llu b=%llu r=%llu) bars/disp=%.2f zero=%llu groups/disp=%.1f stable=%llu unread=%llu grids:%s other=%llu\n",
                    t->key, secs, t->n, t->path[0], t->path[1], t->path[2], t->fresh,
                    t->after[0], t->after[1], t->after[2], t->after[3], t->bars / d, t->zero, t->groups / d,
                    t->stable, t->unread, grids, t->grid_other);
            u64 key = t->key;
            memset(t, 0, sizeof(*t));
            t->key = key;
        }
        trace_t0 = now;
    }
    os_unfair_lock_unlock(&trace_lock);
}

static _Atomic u64 gprof_accum[GPROF_BUCKETS];
static id<MTLCounterSet> gprof_ts_set;
static int gprof_ts_checked;
static __strong id<MTLCounterSampleBuffer> gprof_ring_sb[GPROF_SLOTS];
static _Atomic int gprof_ring_busy[GPROF_SLOTS];
static u64 gprof_cal_wall_ns;
static MTLTimestamp gprof_cal_gpu;

// `K_TIMESTAMP`: one counter sample buffer per command buffer that holds
// timestamps, from a ring, and a 4-byte buffer the timing passes fill.
#define TS_SLOTS 16
#define TS_MAX 256
static __strong id<MTLCounterSampleBuffer> ts_ring_sb[TS_SLOTS];
static _Atomic int ts_ring_busy[TS_SLOTS];
static id<MTLCounterSet> ts_set;
static __strong id<MTLBuffer> ts_scratch;
static int ts_checked;

static id<MTLCounterSampleBuffer> ts_acquire(int *out_slot)
{
    *out_slot = -1;
    if (!device) return nil;
    if (!ts_checked) {
        ts_checked = 1;
        if ([device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) {
            for (id<MTLCounterSet> cs in device.counterSets) {
                if ([cs.name isEqualToString:MTLCommonCounterSetTimestamp]) { ts_set = cs; break; }
            }
        }
        if (ts_set) ts_scratch = [device newBufferWithLength:16 options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked];
        fprintf(stderr, "macbox_metal: GPU timestamps %s\n",
                (ts_set && ts_scratch) ? "sampled at stage boundaries" : "not sampled (no stage-boundary timestamp counters): completion times instead");
    }
    if (!ts_set || !ts_scratch) return nil;
    for (int i = 0; i < TS_SLOTS; i++) {
        int expected = 0;
        if (atomic_compare_exchange_strong(&ts_ring_busy[i], &expected, 1)) {
            if (!ts_ring_sb[i]) {
                MTLCounterSampleBufferDescriptor *d = [MTLCounterSampleBufferDescriptor new];
                d.counterSet = ts_set;
                d.sampleCount = TS_MAX;
                d.storageMode = MTLStorageModeShared;
                NSError *err = nil;
                ts_ring_sb[i] = [device newCounterSampleBufferWithDescriptor:d error:&err];
                if (!ts_ring_sb[i]) {
                    atomic_store(&ts_ring_busy[i], 0);
                    return nil;
                }
            }
            *out_slot = i;
            return ts_ring_sb[i];
        }
    }
    return nil;
}

static int stats_enabled(void)
{
    if (metal_stats < 0) {
        const char *v = getenv("MACBOX_METAL_STATS");
        metal_stats = (v && v[0]) ? atoi(v) : 0;
    }
    return metal_stats;
}

// `MACBOX_METAL_STATS=3` ends the compute encoder at every change of compute
// pipeline, so each program's GPU time is its own; that is about 1,500
// encoders a frame where there were 90, and the frame is a third longer.
// With `MACBOX_METAL_STATS_SAMPLE=K` (2 to 256) only the pipelines of one class
// in K get encoders of their own, a different class in each stats interval:
// K intervals time every program once and a frame gets about 2/K of the
// extra encoders. `a` and `b`: the pipeline before the change and after it.
// Encoders of their own are the only way to time a program on Apple GPUs:
// an M1 Max (Apple 7) samples counters at stage boundaries only
// (`supportsCounterSampling:` is NO for draw, dispatch, tile-dispatch and
// blit boundaries), and its one counter set is "timestamp".
static _Atomic u64 stats_interval;
static int stats_splits(int st, u64 a, u64 b)
{
    static int k = -1;
    if (st < 3) return 0;
    if (k < 0) {
        const char *v = getenv("MACBOX_METAL_STATS_SAMPLE");
        int n = (v && v[0]) ? atoi(v) : 1;
        k = n < 1 ? 1 : n > 256 ? 256 : n;
    }
    if (k == 1) return 1;
    u64 cls = atomic_load_explicit(&stats_interval, memory_order_relaxed) % (u64)k;
    return (((a >> 4) * 0x9E3779B97F4A7C15ull) >> 40) % (u64)k == cls
        || (((b >> 4) * 0x9E3779B97F4A7C15ull) >> 40) % (u64)k == cls;
}

static id<MTLCounterSampleBuffer> gprof_acquire_sb(int *out_slot)
{
    *out_slot = -1;
    if (!device) return nil;
    if (!gprof_ts_checked) {
        gprof_ts_checked = 1;
        if ([device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) {
            for (id<MTLCounterSet> cs in device.counterSets) {
                if ([cs.name isEqualToString:MTLCommonCounterSetTimestamp]) {
                    gprof_ts_set = cs;
                    break;
                }
            }
        }
        if (gprof_ts_set) {
            MTLTimestamp c0 = 0, g0 = 0;
            [device sampleTimestamps:&c0 gpuTimestamp:&g0];
            gprof_cal_wall_ns = now_ns();
            gprof_cal_gpu = g0;
        }
    }
    if (!gprof_ts_set) return nil;
    for (int i = 0; i < GPROF_SLOTS; i++) {
        int expected = 0;
        if (atomic_compare_exchange_strong(&gprof_ring_busy[i], &expected, 1)) {
            if (!gprof_ring_sb[i]) {
                MTLCounterSampleBufferDescriptor *d = [MTLCounterSampleBufferDescriptor new];
                d.counterSet = gprof_ts_set;
                d.sampleCount = GPROF_MAX_SAMPLES;
                d.storageMode = MTLStorageModeShared;
                NSError *err = nil;
                gprof_ring_sb[i] = [device newCounterSampleBufferWithDescriptor:d error:&err];
                if (!gprof_ring_sb[i]) {
                    atomic_store(&gprof_ring_busy[i], 0);
                    return nil;
                }
            }
            *out_slot = i;
            return gprof_ring_sb[i];
        }
    }
    return nil;
}

static void sparse_report_line(void);
static void sched_report_line(double frames);
static void stats_maybe_report_locked(void)
{
    int st = stats_enabled();
    if (!st) return;
    gstats.frames++;
    u64 now = now_ns();
    // Present-to-present intervals for the `frame times` line.
    static u64 ft_last;
    static float ft_ms[4096];
    static unsigned ft_n;
    if (ft_last && ft_n < 4096) ft_ms[ft_n++] = (float)((now - ft_last) * 1e-6);
    ft_last = now;
    if (!gstats.last_report_ns) {
        gstats.last_report_ns = now;
        return;
    }
    u64 dt_ns = now - gstats.last_report_ns;
    if (dt_ns < 5000000000ull || !gstats.frames) return;
    atomic_fetch_add_explicit(&stats_interval, 1, memory_order_relaxed);
    double f = (double)gstats.frames;
    os_unfair_lock_lock(&residency_lock);
    u64 res_allocs = residency.allocationCount + residency_churn.allocationCount;
    u64 res_bytes = residency.allocatedSize + residency_churn.allocatedSize;
    os_unfair_lock_unlock(&residency_lock);
    u64 gap_ns = atomic_exchange(&gstats_gpu_gap_ns, 0);
    u64 gap_n02 = atomic_exchange(&gstats_gpu_gap_n02, 0);
    u64 gap_n2 = atomic_exchange(&gstats_gpu_gap_n2, 0);
    u64 gap_max = atomic_exchange(&gstats_gpu_gap_max_ns, 0);
    fprintf(stderr,
            "macbox_metal: stats/frame (n=%llu %.1fs): cbs=%.1f enc(c=%.1f r=%.1f b=%.1f) "
            "disp=%.1f draw=%.1f mesh=%.1f ind(c=%.1f/%.1f/u1=%.1f r=%.1f/%.1f) "
            "bar(c=%.1f+%.1f r=%.1f lean=%.1f) sdepth=%.1f clruav=%.1f rpipe=%.1f "
            "rprev(comp=%.1f blit=%.1f bar=%.1f clamp=%.1f same=%.1f) res_commit=%.2f(%.2fms) "
            "enc_cpu=%.2fms gpu_gap=%.2fms(>.2:%.1f >2:%.1f max:%.2fms) "
            "tlab=%.0fKiB res=%llu(%.2fGiB w=%llu/%.2fG th=%llu/%.2fG rh=%llu/%.2fG bh=%llu/%.2fG st=%llu/%.2fG sb=%llu/%.2fG) "
            "dev=%.2fGiB arch=%llu/%llu shards(l=%llu w=%llu) arch_fail(add=%llu save=%llu mv=%llu)\n",
            gstats.frames, dt_ns * 1e-9,
            gstats.cbs / f, gstats.compute_enc / f, gstats.render_enc / f, gstats.blit_enc / f,
            gstats.dispatches / f, gstats.draws / f, gstats.mesh_draws / f,
            gstats.ind_c_batches / f, gstats.ind_c_calls / f, gstats.ind_c_u1 / f,
            gstats.ind_r_batches / f, gstats.ind_r_calls / f,
            gstats.barriers_c / f, gstats.barriers_c_imp / f, gstats.barriers_r / f, gstats.barriers_c_lean / f,
            gstats.sync_depth / f, gstats.clear_uav / f, gstats.render_pipelined / f,
            gstats.rp_after_compute / f, gstats.rp_after_blit / f, gstats.rp_after_barrier / f,
            gstats.rp_after_clamp / f, gstats.rp_same_targets / f,
            gstats.res_commits / f, (gstats.res_commit_ns * 1e-6) / f,
            (gstats.enc_cpu_ns * 1e-6) / f, (gap_ns * 1e-6) / f,
            gap_n02 / f, gap_n2 / f, gap_max * 1e-6,
            (gstats.tlab_bytes / f) / 1024.0,
            res_allocs, res_bytes / 1073741824.0,
            atomic_load(&res_wrap_cnt), atomic_load(&res_wrap_bytes) / 1073741824.0,
            atomic_load(&res_th_cnt), atomic_load(&res_th_bytes) / 1073741824.0,
            atomic_load(&res_rh_cnt), atomic_load(&res_rh_bytes) / 1073741824.0,
            atomic_load(&res_bh_cnt), atomic_load(&res_bh_bytes) / 1073741824.0,
            atomic_load(&res_stex_cnt), atomic_load(&res_stex_bytes) / 1073741824.0,
            atomic_load(&res_sbuf_cnt), atomic_load(&res_sbuf_bytes) / 1073741824.0,
            device ? device.currentAllocatedSize / 1073741824.0 : 0.0,
            atomic_load(&archive_hits), atomic_load(&archive_misses),
            atomic_load(&archive_shards_loaded), atomic_load(&archive_shards_written),
            atomic_load(&archive_add_failures), atomic_load(&archive_save_failures), atomic_load(&archive_rename_failures));
    if (ft_n) {
        // One write: stderr is unbuffered.
        static char ft_line[4096 * 9 + 64];
        int at = snprintf(ft_line, sizeof(ft_line), "macbox_metal: frame times intervals=%u ms=", ft_n);
        for (unsigned i = 0; i < ft_n && at < (int)sizeof(ft_line) - 16; i++)
            at += snprintf(ft_line + at, sizeof(ft_line) - at, i ? ",%.1f" : "%.1f", ft_ms[i]);
        fprintf(stderr, "%s\n", ft_line);
        ft_n = 0;
    }
    sparse_report_line();
    sched_report_line(f);
    if (st >= 2 && gprof_ts_set && device) {
        MTLTimestamp c1 = 0, g1 = 0;
        [device sampleTimestamps:&c1 gpuTimestamp:&g1];
        u64 w1 = now_ns();
        u64 raw[GPROF_BUCKETS];
        for (int b = 0; b < GPROF_BUCKETS; b++) raw[b] = atomic_exchange(&gprof_accum[b], 0);
        if (w1 > gprof_cal_wall_ns && g1 > gprof_cal_gpu) {
            double to_ms = ((double)(w1 - gprof_cal_wall_ns) / (double)(g1 - gprof_cal_gpu)) * 1e-6 / f;
            double cb_ms = (double)raw[GPROF_CB_WALL_NS] * 1e-6 / f;
            double mfx_ms = (double)raw[GPROF_MFX_WALL_NS] * 1e-6 / f;
            double ct = raw[GPROF_COMP_TITLE] * to_ms;
            double cc = raw[GPROF_COMP_CLAMP] * to_ms;
            double cm = raw[GPROF_COMP_MIX] * to_ms;
            double ca = raw[GPROF_COMP_AUX] * to_ms;
            double rv = raw[GPROF_REND_VTX] * to_ms;
            double rf = raw[GPROF_REND_FRAG] * to_ms;
            double rd = raw[GPROF_REND_DEPTH] * to_ms;
            double rc = raw[GPROF_REND_COLOR] * to_ms;
            double bs = raw[GPROF_BLIT_SDEPTH] * to_ms;
            double bo = raw[GPROF_BLIT_OTHER] * to_ms;
            double enc_sum = ct + cc + cm + ca + rd + rc + bs + bo;
            fprintf(stderr,
                    "macbox_metal: gpu_ms/frame (n=%llu): cb=%.2f mfx=%.2f | comp(title=%.2f clamp=%.2f mix=%.2f aux=%.2f) "
                    "| rend(vtx=%.2f frag=%.2f depth=%.2f color=%.2f) | blit(sdepth=%.2f other=%.2f) | enc_sum=%.2f untimed_c=%.1f\n",
                    gstats.frames, cb_ms, mfx_ms, ct, cc, cm, ca, rv, rf, rd, rc, bs, bo, enc_sum,
                    atomic_exchange(&gprof_untimed, 0) / f);
            struct gprof_chot csnap[512];
            struct gprof_rhot rsnap[64];
            u64 cn = 0, rn = 0;
            os_unfair_lock_lock(&gprof_hot_lock);
            cn = gprof_chot_n;
            if (cn > 512) cn = 512;
            memcpy(csnap, gprof_chot_tab, cn * sizeof(csnap[0]));
            gprof_chot_n = 0;
            rn = gprof_rhot_n;
            if (rn > 64) rn = 64;
            memcpy(rsnap, gprof_rhot_tab, rn * sizeof(rsnap[0]));
            gprof_rhot_n = 0;
            os_unfair_lock_unlock(&gprof_hot_lock);
            // Whole-run totals, from every pipeline timed in this window.
            gprof_run_frames += f;
            gprof_run_cb_ms += cb_ms * f;
            gprof_run_windows += 1.0;
            for (u64 i = 0; i < cn; i++) {
                u64 g = gprof_run_n;
                for (u64 j = 0; j < gprof_run_n; j++) if (gprof_run_tab[j].cpipe == csnap[i].cpipe) { g = j; break; }
                if (g == gprof_run_n) {
                    if (gprof_run_n >= 1024) continue;
                    gprof_run_tab[gprof_run_n++] = (struct gprof_run){ .cpipe = csnap[i].cpipe };
                }
                gprof_run_tab[g].ms += csnap[i].ticks * to_ms * f;
                gprof_run_tab[g].frames += f;
                gprof_run_tab[g].encs += (double)csnap[i].encs;
                gprof_run_tab[g].disp += (double)csnap[i].disp;
            }
            u64 top_c = (st >= 3) ? 24 : 6;
            // Selection-sort top compute & top 5 render buckets.
            for (u64 i = 0; i < cn && i < top_c; i++) {
                u64 best = i;
                for (u64 j = i + 1; j < cn; j++) if (csnap[j].ticks > csnap[best].ticks) best = j;
                if (best != i) { struct gprof_chot tmp = csnap[i]; csnap[i] = csnap[best]; csnap[best] = tmp; }
            }
            for (u64 i = 0; i < rn && i < 5; i++) {
                u64 best = i;
                for (u64 j = i + 1; j < rn; j++) if (rsnap[j].ticks > rsnap[best].ticks) best = j;
                if (best != i) { struct gprof_rhot tmp = rsnap[i]; rsnap[i] = rsnap[best]; rsnap[best] = tmp; }
            }
            fprintf(stderr, "macbox_metal: gpu_hot/frame: comp=[");
            for (u64 i = 0; i < cn && i < top_c; i++) {
                if (i) fprintf(stderr, " ");
                if (csnap[i].cpipe == ~0ull) {
                    fprintf(stderr, "multi:%.2fms(%.1f/%.1fd)", csnap[i].ticks * to_ms, csnap[i].encs / f, csnap[i].disp / f);
                } else {
                    u64 h = 0; uint32_t dl = 0; uint16_t tx = 0, ty = 0, tz = 0;
                    os_unfair_lock_lock(&gprof_hot_lock);
                    for (u64 m = 0; m < gprof_cmeta_n; m++) {
                        if (gprof_cmeta_tab[m].handle == csnap[i].cpipe) {
                            h = gprof_cmeta_tab[m].hash; dl = gprof_cmeta_tab[m].dxil_len;
                            tx = gprof_cmeta_tab[m].tx; ty = gprof_cmeta_tab[m].ty; tz = gprof_cmeta_tab[m].tz;
                            break;
                        }
                    }
                    os_unfair_lock_unlock(&gprof_hot_lock);
                    fprintf(stderr, "%08llx(%ux%ux%u,%uB):%.2fms(%.1f/%.1fd)",
                            h & 0xffffffffull, tx, ty, tz, dl, csnap[i].ticks * to_ms, csnap[i].encs / f, csnap[i].disp / f);
                }
            }
            fprintf(stderr, "] rend=[");
            for (u64 i = 0; i < rn && i < 5; i++) {
                if (i) fprintf(stderr, " ");
                fprintf(stderr, "%ux%u%c:%.2fms(%.1f)",
                        rsnap[i].w, rsnap[i].h, rsnap[i].depth_only ? 'd' : 'c',
                        rsnap[i].ticks * to_ms, rsnap[i].encs / f);
            }
            fprintf(stderr, "]\n");
            // The whole run's ranking: each pipeline's ms per frame over the
            // frames it was timed in (with `_SAMPLE`, its class's windows),
            // its share of the run's command-buffer time per frame,
            // dispatches and encoders per frame, and the frames behind it.
            if (gprof_run_n && gprof_run_frames > 0) {
                u64 order[1024], on = gprof_run_n;
                for (u64 i = 0; i < on; i++) order[i] = i;
                for (u64 i = 0; i < on && i < 40; i++) {
                    u64 best = i;
                    for (u64 j = i + 1; j < on; j++) if (gprof_run_tab[order[j]].ms > gprof_run_tab[order[best]].ms) best = j;
                    u64 t = order[i]; order[i] = order[best]; order[best] = t;
                }
                double run_cb = gprof_run_cb_ms / gprof_run_frames;
                fprintf(stderr, "macbox_metal: gpu_prog_run (windows=%.0f frames=%.0f cb=%.2fms/frame programs=%llu): [",
                        gprof_run_windows, gprof_run_frames, run_cb, gprof_run_n);
                for (u64 i = 0; i < on && i < 40; i++) {
                    struct gprof_run *r = &gprof_run_tab[order[i]];
                    double per = r->ms / r->frames;
                    if (i) fprintf(stderr, " ");
                    if (r->cpipe == ~0ull) {
                        fprintf(stderr, "multi");
                    } else {
                        u64 h = 0; uint32_t dl = 0; uint16_t tx = 0, ty = 0, tz = 0;
                        os_unfair_lock_lock(&gprof_hot_lock);
                        for (u64 m = 0; m < gprof_cmeta_n; m++) {
                            if (gprof_cmeta_tab[m].handle == r->cpipe) {
                                h = gprof_cmeta_tab[m].hash; dl = gprof_cmeta_tab[m].dxil_len;
                                tx = gprof_cmeta_tab[m].tx; ty = gprof_cmeta_tab[m].ty; tz = gprof_cmeta_tab[m].tz;
                                break;
                            }
                        }
                        os_unfair_lock_unlock(&gprof_hot_lock);
                        fprintf(stderr, "%08llx(%ux%ux%u,%uB)", h & 0xffffffffull, tx, ty, tz, dl);
                    }
                    fprintf(stderr, ":%.3fms/%.1f%%/%.1fd/%.1fe/%.0ff", per, run_cb > 0 ? 100.0 * per / run_cb : 0.0,
                            r->disp / r->frames, r->encs / r->frames, r->frames);
                }
                fprintf(stderr, "]\n");
            }
        }
        gprof_cal_wall_ns = w1;
        gprof_cal_gpu = g1;
    }
    memset(&gstats, 0, sizeof(gstats));
    gstats.last_report_ns = now;
}

#define SAY(field, ...) snprintf(field, sizeof(field), __VA_ARGS__)
#define OBJ(handle) ((__bridge id)(void *)(uintptr_t)(handle))

static u64 hand_out(id object) { return (u64)(uintptr_t)(__bridge_retained void *)object; }

static u64 host_mem_bytes, host_wire_limit_bytes;
static _Atomic u64 wrap_refused_total;
static id<NSObject> app_nap_activity;

// Scoped per-process App Nap suppression (never touches global NSAppSleepDisabled).
// Default ON once a presentation window attaches (disable with MACBOX_NO_APPNAP=0);
// also activates in init() when MACBOX_NO_APPNAP=1 is set explicitly.
static void app_nap_suppress(int from_init)
{
    const char *e = getenv("MACBOX_NO_APPNAP");
    if (e && (strcmp(e, "0") == 0 || strcasecmp(e, "off") == 0 || strcasecmp(e, "false") == 0))
        return;
    if (from_init && (!e || !e[0])) return;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSActivityOptions opts = NSActivityUserInitiatedAllowingIdleSystemSleep | NSActivityLatencyCritical;
        app_nap_activity = [[NSProcessInfo processInfo] beginActivityWithOptions:opts
                                                                          reason:@"MacBox Metal GPU rendering"];
        if (app_nap_activity) {
            fprintf(stderr, "macbox_metal: App Nap suppressed for this process "
                    "(NSActivityUserInitiatedAllowingIdleSystemSleep | NSActivityLatencyCritical)\n");
        }
    });
}

// The process's name and icon in the Dock and the app switcher
// (`MACBOX_APP_NAME`, `MACBOX_APP_ICON`). gdk-run.exe is an unbundled Wine
// process, so macOS shows it as "wine" with the generic executable icon.
// The name is MACBOX_APP_NAME, else the first line of
// ~/Library/Application Support/Troy/AppName.txt, else "Troy"; the icon is the image at MACBOX_APP_ICON, else
// ~/Library/Application Support/Troy/AppIcon.png when that file exists (kept
// out of the repository: images are not allowed in it). `0` turns either
// off. The display name goes through LaunchServices'
// _LSSetApplicationInformationItem (looked up at run time; nothing happens
// when it is missing). Applied once at init and again when a presentation
// window attaches, since Wine's macOS driver may set an icon of its own.
static void app_identity(void)
{
    const char *name = getenv("MACBOX_APP_NAME");
    static char name_buf[128];
    if (!name || !name[0]) {
        // Else the first line of ~/Library/Application Support/Troy/AppName.txt.
        NSString *f = [NSHomeDirectory() stringByAppendingPathComponent:
                       @"Library/Application Support/Troy/AppName.txt"];
        NSString *t = [NSString stringWithContentsOfFile:f encoding:NSUTF8StringEncoding error:nil];
        t = [[t componentsSeparatedByCharactersInSet:[NSCharacterSet newlineCharacterSet]] firstObject];
        t = [t stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceCharacterSet]];
        if (t.length && [t getCString:name_buf maxLength:sizeof(name_buf) encoding:NSUTF8StringEncoding])
            name = name_buf;
    }
    if (!name || !name[0]) name = "Troy";
    const char *icon = getenv("MACBOX_APP_ICON");
    NSString *icon_path = nil;
    if (icon && icon[0]) {
        if (strcmp(icon, "0") != 0) icon_path = [NSString stringWithUTF8String:icon];
    } else {
        NSString *d = [NSHomeDirectory() stringByAppendingPathComponent:
                       @"Library/Application Support/Troy/AppIcon.png"];
        if ([[NSFileManager defaultManager] fileExistsAtPath:d]) icon_path = d;
    }
    NSString *ns_name = strcmp(name, "0") == 0 ? nil : [NSString stringWithUTF8String:name];
    dispatch_async(dispatch_get_main_queue(), ^{
        @autoreleasepool {
            static int said;
            if (ns_name) {
                [[NSProcessInfo processInfo] setProcessName:ns_name];
                typedef void *(*asn_fn)(void);
                typedef OSStatus (*set_fn)(int, void *, CFStringRef, CFTypeRef, CFDictionaryRef *);
                void *ls = dlopen("/System/Library/Frameworks/CoreServices.framework/CoreServices", RTLD_LAZY);
                asn_fn get_asn = ls ? (asn_fn)dlsym(ls, "_LSGetCurrentApplicationASN") : NULL;
                set_fn set_item = ls ? (set_fn)dlsym(ls, "_LSSetApplicationInformationItem") : NULL;
                CFStringRef *key = ls ? (CFStringRef *)dlsym(ls, "_kLSDisplayNameKey") : NULL;
                void *asn = get_asn ? get_asn() : NULL;
                if (asn && set_item && key && *key)
                    set_item(-2 /* kLSDefaultSessionID */, asn, *key, (__bridge CFStringRef)ns_name, NULL);
            }
            NSImage *img = icon_path ? [[NSImage alloc] initWithContentsOfFile:icon_path] : nil;
            if (img) [NSApp setApplicationIconImage:img];
            if (!said) {
                said = 1;
                fprintf(stderr, "macbox_metal: app identity name=%s icon=%s (MACBOX_APP_NAME, MACBOX_APP_ICON)\n",
                        ns_name ? name : "(unchanged)",
                        img ? [icon_path UTF8String] : (icon_path ? "unreadable" : "(none)"));
            }
        }
    });
}

static void os_health_init(void)
{
    size_t sz = sizeof(host_mem_bytes);
    if (sysctlbyname("hw.memsize", &host_mem_bytes, &sz, NULL, 0) != 0) host_mem_bytes = 0;
    sz = sizeof(host_wire_limit_bytes);
    if (sysctlbyname("vm.global_user_wire_limit", &host_wire_limit_bytes, &sz, NULL, 0) != 0) host_wire_limit_bytes = 0;

    u64 ws = device ? (u64)device.recommendedMaxWorkingSetSize : 0;
    if (ws > 0 && host_wire_limit_bytes > 0 && host_wire_limit_bytes < ws) {
        fprintf(stderr,
                "macbox_metal: WARNING: vm.global_user_wire_limit is %.1f GiB "
                "(RAM %.1f GiB, Metal working set %.1f GiB) — GPU evictions "
                "may cause submission stalls\n",
                host_wire_limit_bytes / 1073741824.0,
                host_mem_bytes / 1073741824.0,
                ws / 1073741824.0);
    }
    app_nap_suppress(1);
}

static void sparse_error_line(void);

// GPU memory and residency summary, reported on GPU errors and refused wraps.
static void say_memory(const char *when)
{
    os_unfair_lock_lock(&residency_lock);
    u64 resident = residency.allocatedSize + residency_churn.allocatedSize;
    u64 count = residency.allocationCount + residency_churn.allocationCount;
    os_unfair_lock_unlock(&residency_lock);
    u64 refused = atomic_load(&wrap_refused_total);
    fprintf(stderr,
            "macbox_metal: memory at %s: device %.1f GiB allocated of %.1f GiB working set"
            " (wire_limit %.1f GiB); residency set %.1f GiB in %llu allocations; refused_wraps=%llu\n",
            when, device.currentAllocatedSize / 1073741824.0, device.recommendedMaxWorkingSetSize / 1073741824.0,
            host_wire_limit_bytes / 1073741824.0, resident / 1073741824.0, count, refused);
    sparse_error_line();
}

static void make_resident_in(id<MTLAllocation> allocation, int churn)
{
    os_unfair_lock_lock(&residency_lock);
    if (churn) {
        [residency_churn addAllocation:allocation];
        objc_setAssociatedObject(allocation, &churn_key, @1, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
        churn_added = 1;
    } else {
        [residency addAllocation:allocation];
        residency_added = 1;
    }
    os_unfair_lock_unlock(&residency_lock);
}
static void make_resident(id<MTLAllocation> allocation) { make_resident_in(allocation, 0); }

// Per-CB useResidencySet: avoids queue-attached kernel re-wiring slow modes
// (MACBOX_METAL_PER_CB_RESIDENCY=0 restores queue-attached mode).
static int per_cb_residency = 1;
static inline void attach_residency(id<MTLCommandBuffer> cb)
{
    if (per_cb_residency && residency && cb) {
        [cb useResidencySet:residency];
        [cb useResidencySet:residency_churn];
    }
}

static void mfx_fg_init(void);

// 0: the device, its queue, the completion event and the residency set,
// made once. `completion` and `errors` are PE words this library writes.
struct init_args { u64 abi, ok, completion, errors, gpu_ns, max_buffer, working_set, unified, max_samplers, gpu_cores, family; char cache[1024]; char name[64]; char err[128]; };

// The GPU's core count from the IORegistry (`gpu-core-count` on the
// accelerator); 0 when not found.
static u64 gpu_core_count(void)
{
    u64 cores = 0;
    io_iterator_t it = 0;
    if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("IOAccelerator"), &it) != KERN_SUCCESS) return 0;
    io_object_t svc;
    while (!cores && (svc = IOIteratorNext(it))) {
        CFTypeRef v = IORegistryEntrySearchCFProperty(svc, kIOServicePlane, CFSTR("gpu-core-count"), kCFAllocatorDefault,
                                                      kIORegistryIterateRecursively | kIORegistryIterateParents);
        if (v) {
            if (CFGetTypeID(v) == CFNumberGetTypeID()) {
                long long n = 0;
                CFNumberGetValue((CFNumberRef)v, kCFNumberLongLongType, &n);
                if (n > 0) cores = (u64)n;
            }
            CFRelease(v);
        }
        IOObjectRelease(svc);
    }
    IOObjectRelease(it);
    return cores;
}

static NTSTATUS init(void *p)
{
    struct init_args *a = p;
    @autoreleasepool {
        if (a->abi != ABI) {
            SAY(a->err, "the library has ABI %d and the caller %llu: rebuild both", ABI, a->abi);
            a->abi = ABI;
            return 0;
        }
        if (!device) {
            device = MTLCreateSystemDefaultDevice();
            queue = [device newCommandQueueWithMaxCommandBufferCount:256];
            event = [device newSharedEvent];
            fence = [device newFence];
            rfence = [device newFence];
            MTLResidencySetDescriptor *rd = [MTLResidencySetDescriptor new];
            rd.label = @"macbox";
            rd.initialCapacity = 4096;
            NSError *e = nil;
            const char *pcbr = getenv("MACBOX_METAL_PER_CB_RESIDENCY");
            if (pcbr && pcbr[0] == '0' && pcbr[1] == '\0') per_cb_residency = 0;
            residency = [device newResidencySetWithDescriptor:rd error:&e];
            rd.label = @"macbox wraps";
            residency_churn = [device newResidencySetWithDescriptor:rd error:&e];
            if (residency && residency_churn) {
                [residency requestResidency];
                [residency_churn requestResidency];
                if (!per_cb_residency) {
                    [queue addResidencySet:residency];
                    [queue addResidencySet:residency_churn];
                }
            }
            init_cache(a->cache);
            os_health_init();
            mfx_fg_init();
            app_identity();
        }
        if (!device || !queue || !event || !fence || !residency || !residency_churn) {
            SAY(a->err, "no Metal device, queue, event or residency set");
            return 0;
        }
        completion_word = (_Atomic u64 *)(uintptr_t)a->completion;
        error_word = (_Atomic u64 *)(uintptr_t)a->errors;
        gpu_word = (_Atomic u64 *)(uintptr_t)a->gpu_ns;
        a->max_buffer = device.maxBufferLength;
        a->working_set = device.recommendedMaxWorkingSetSize;
        a->unified = device.hasUnifiedMemory;
        a->max_samplers = device.maxArgumentBufferSamplerCount;
        a->gpu_cores = gpu_core_count();
        a->family = [device supportsFamily:MTLGPUFamilyApple9] ? 9
                  : [device supportsFamily:MTLGPUFamilyApple8] ? 8
                  : [device supportsFamily:MTLGPUFamilyApple7] ? 7 : 0;
        strncpy(a->name, device.name.UTF8String, sizeof(a->name) - 1);
        a->ok = 1;
    }
    return 0;
}

// 1: nothing; the cost of a call.
static NTSTATUS nop(void *p)
{
    (void)p;
    return 0;
}

// 19: the host clock `K_TIMESTAMP` values are in (`now_ns`), for the PE side
// to put them on its own clock.
struct clock_args { u64 host_ns; };
static NTSTATUS host_clock(void *p)
{
    struct clock_args *a = p;
    a->host_ns = now_ns();
    return 0;
}

// 21: the calling thread's QoS class (`MACBOX_THREAD_QOS`). Wine starts
// threads with plain pthreads and no class, and the scheduler then treats
// MacBox's submit thread and the title's render thread like any other
// (they may land on efficiency cores and wake late). `cls` (a qos_class_t,
// QOS_CLASS_USER_INTERACTIVE by default) is asked for with
// pthread_set_qos_class_self_np; a Wine thread usually gets EPERM, and then
// the class's Mach latency and throughput tiers are set instead (XNU's own
// table, as MetalX does), which changes neither the class nor the base
// priority. Out: `error` (0 or the errno of the class), `how` (1: class set,
// 2: tiers set instead, 0: neither) and the class after.
struct thread_qos_args { u64 cls, error, how, after; };
static NTSTATUS thread_qos(void *p)
{
    struct thread_qos_args *a = p;
    qos_class_t cls = (qos_class_t)a->cls;
    a->how = 0;
    a->error = (u64)pthread_set_qos_class_self_np(cls, 0);
    if (a->error == 0) {
        a->how = 1;
    } else {
        integer_t latency, throughput;
        switch (cls) {
        case QOS_CLASS_USER_INTERACTIVE: latency = LATENCY_QOS_TIER_0; throughput = THROUGHPUT_QOS_TIER_0; break;
        case QOS_CLASS_USER_INITIATED: latency = LATENCY_QOS_TIER_1; throughput = THROUGHPUT_QOS_TIER_1; break;
        default: latency = 0; throughput = 0; break;
        }
        if (latency) {
            thread_act_t thread = pthread_mach_thread_np(pthread_self());
            thread_latency_qos_policy_data_t lat = {.thread_latency_qos_tier = latency};
            thread_throughput_qos_policy_data_t thr = {.thread_throughput_qos_tier = throughput};
            if (thread_policy_set(thread, THREAD_LATENCY_QOS_POLICY, (thread_policy_t)&lat, THREAD_LATENCY_QOS_POLICY_COUNT) == KERN_SUCCESS
                && thread_policy_set(thread, THREAD_THROUGHPUT_QOS_POLICY, (thread_policy_t)&thr, THREAD_THROUGHPUT_QOS_POLICY_COUNT) == KERN_SUCCESS)
                a->how = 2;
        }
    }
    qos_class_t now = QOS_CLASS_UNSPECIFIED;
    int rel = 0;
    pthread_get_qos_class_np(pthread_self(), &now, &rel);
    a->after = (u64)now;
    return 0;
}

// winemac's table for D3DMetal (winemac.drv/d3dmetal.c): its first ten
// entries. client_cocoa_view is at offset 24 of the window data.
struct macdrv_functions {
    void (*init_display_devices)(int);
    void *(*get_win_data)(void *hwnd);
    void (*release_win_data)(void *data);
    void *(*get_cocoa_window)(void *hwnd, int require_on_screen);
    void *(*create_metal_device)(void);
    void (*release_metal_device)(void *device);
    void *(*view_create_metal_view)(void *view, void *device);
    void *(*view_get_metal_layer)(void *metal_view);
    void (*view_release_metal_view)(void *metal_view);
    void (*on_main_thread)(dispatch_block_t block);
};
static struct macdrv_functions *macdrv;
static CAMetalLayer *layer;
static void *metal_view;
static int mfx_fg_enabled;

// The backing scale of the screen the layer's window is on (2 on Retina
// displays). winemac leaves the Metal layer at its default scale of 1, so on
// a 2x display the drawable had half the window's pixels in each direction
// and the system scaled the presented picture up again. On the main thread.
// MACBOX_METAL_RETINA=0 keeps the layer's own scale.
static CGFloat window_scale(void)
{
    static int keep = -1;
    if (keep < 0) {
        const char *v = getenv("MACBOX_METAL_RETINA");
        keep = v && !strcmp(v, "0");
    }
    if (keep) return layer.contentsScale;
    NSView *view = (__bridge NSView *)metal_view;
    NSWindow *window = [view isKindOfClass:[NSView class]] ? view.window : nil;
    CGFloat scale = window ? window.backingScaleFactor : NSScreen.mainScreen.backingScaleFactor;
    return scale >= 1 ? scale : layer.contentsScale;
}

// The layer's size in pixels from its bounds and its window's scale, on the
// main thread; set as its drawable size when it differs (the window was
// resized or moved to a screen of another scale).
static CGSize fit_layer(void)
{
    __block CGSize size;
    macdrv->on_main_thread(^{
        if (mfx_fg_enabled && layer.maximumDrawableCount < 3)
            layer.maximumDrawableCount = 3;
        CGSize points = layer.bounds.size;
        CGFloat scale = window_scale();
        if (layer.contentsScale != scale) layer.contentsScale = scale;
        CGSize pixels = CGSizeMake(points.width * scale, points.height * scale);
        if (pixels.width >= 1 && pixels.height >= 1 && !CGSizeEqualToSize(pixels, layer.drawableSize))
            layer.drawableSize = pixels;
        size = layer.drawableSize;
    });
    return size;
}

// ---- BEGIN native Mac window (MACBOX_MAC_SHORTCUTS, MACBOX_METAL_COLORSPACE,
// MACBOX_PRESENT_PACE, MACBOX_PRESENT_TIMES) ----
// A switch is off when it is "0", "off" or "false".
static int mac_switch(const char *name, int dflt)
{
    const char *e = getenv(name);
    if (!e || !e[0]) return dflt;
    return !(strcmp(e, "0") == 0 || strcasecmp(e, "off") == 0 || strcasecmp(e, "false") == 0);
}

// The display's shortest refresh interval (s): 1/120 on a ProMotion panel,
// 1/60 on most others. Read on the main thread when the layer attaches.
static _Atomic double mac_refresh_s = 1.0 / 60.0;

// `MACBOX_MAC_SHORTCUTS` (default on): the Mac shortcuts of the menus Wine's
// macOS driver builds. It gives Quit Cmd-Opt-Q, Hide and Minimize no key and
// Enter Full Screen Ctrl-Opt-Cmd-F; this makes them Cmd-Q, Cmd-H, Cmd-M and
// Ctrl-Cmd-F as in every Mac app. Menu key equivalents are taken before
// Wine sees the key, so the title never gets these four. Cmd-Q goes through
// Wine's quit request (WM_QUERYENDSESSION), which the runtime turns into a
// console suspend before the process ends (lifecycle.rs, MACBOX_QUIT_SUSPEND).
static void mac_menu_shortcuts(int attempt)
{
    NSMutableArray *menus = [NSMutableArray array];
    if (NSApp.mainMenu) [menus addObject:NSApp.mainMenu];
    int changed = 0, found = 0;
    while (menus.count) {
        NSMenu *menu = menus[0];
        [menus removeObjectAtIndex:0];
        for (NSMenuItem *item in menu.itemArray) {
            SEL action = item.action;
            NSString *key = nil;
            NSEventModifierFlags mask = NSEventModifierFlagCommand;
            if (action == @selector(terminate:)) key = @"q";
            else if (action == @selector(hide:)) key = @"h";
            else if (action == @selector(performMiniaturize:)) key = @"m";
            else if (action == @selector(toggleFullScreen:)) {
                key = @"f";
                mask |= NSEventModifierFlagControl;
            }
            if (key) found++;
            if (key && (![item.keyEquivalent isEqualToString:key] || item.keyEquivalentModifierMask != mask)) {
                item.keyEquivalent = key;
                item.keyEquivalentModifierMask = mask;
                changed++;
            }
            if (item.hasSubmenu) [menus addObject:item.submenu];
        }
    }
    // Wine builds its menus when the first window is shown; look again
    // a little later if they are not there yet.
    if (found < 4 && attempt < 10) {
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 2 * NSEC_PER_SEC), dispatch_get_main_queue(), ^{
            mac_menu_shortcuts(attempt + 1);
        });
        if (!changed) return;
    }
    fprintf(stderr, "macbox_metal: Mac shortcuts: Cmd-Q quit, Cmd-H hide, Cmd-M minimize, "
            "Ctrl-Cmd-F full screen (%d of %d menu items changed; MACBOX_MAC_SHORTCUTS=0 keeps Wine's)\n",
            changed, found);
}

// ---- BEGIN native mouse capture and full screen (MACBOX_MOUSE_LOOK,
// MACBOX_MOUSE_AUTO_CAPTURE, MACBOX_FULLSCREEN, MACBOX_ACTIVATE) ----
// The AppKit half of mouse look (gameinput_mouse.rs polls `mac_input`). A
// Win32 ClipCursor under Wine's macOS driver needs an event tap (and with it
// the Accessibility permission) or the window's confinement rect; without
// them the cursor ran out of the window while turning and a click there took
// the focus away. Here the cursor is held natively: warped to the centre of
// the game window, then dissociated from the mouse
// (CGAssociateMouseAndMouseCursorPosition(false)) and hidden, which needs no
// permission; motion is read from NSEvent deltas by a local event monitor,
// which keeps it (and the clicks) from Wine while captured.
// Captured whenever mouse look is on, the app is active and the game window
// is key (`MACBOX_MOUSE_AUTO_CAPTURE`, on unless `0`; `0`: a click in the
// window captures, as before). F10 lets it go and takes it again, as does a
// click in the window; leaving the app (Cmd-Tab, Mission Control, a click
// elsewhere) lets it go and coming back takes it again.
struct mac_input_args {
    u64 mode;                 // in: 0 poll, 1 on with auto capture, 2 on, click to capture
    u64 captured;             // out: the cursor is held
    double dx, dy;            // out: pointer motion since the last call (points)
    double sx, sy;            // out: two-finger scrolling, in the fingers' direction (points)
    double mx, my;            // out: the same for scrolling momentum (inertia)
    u64 buttons;              // out: bit 0 left, bit 1 right: held, or pressed since the last call
    u64 trackpad;             // out: 1 no external mouse is connected (the trackpad is the pointer)
    u64 active;               // out: the app is active and the game window key
};

static os_unfair_lock mi_lock = OS_UNFAIR_LOCK_INIT;
static double mi_dx, mi_dy, mi_sx, mi_sy, mi_mx, mi_my;
static u64 mi_latched;
static _Atomic int mi_captured, mi_active, mi_trackpad = 1;
// Main thread only.
static int mi_enabled, mi_auto = 1, mi_released, mi_hidden, mi_transition;
static _Atomic double mi_last_check;

static NSWindow *mi_window(void)
{
    NSView *view = (__bridge NSView *)metal_view;
    return [view isKindOfClass:[NSView class]] ? view.window : nil;
}

// The centre of the game window's content, in global display coordinates
// (origin at the top left of the primary screen).
static CGPoint mi_centre(NSWindow *w)
{
    NSRect r = [w contentRectForFrameRect:w.frame];
    CGFloat top = NSScreen.screens.count ? NSScreen.screens[0].frame.size.height : 0;
    return CGPointMake(NSMidX(r), top - NSMidY(r));
}

// Whether an external (non built-in, non trackpad) mouse is connected, from
// the I/O registry (no Input Monitoring permission needed).
static int mi_external_mouse(char *names, size_t cap)
{
    int found = 0;
    io_iterator_t it = 0;
    if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("IOHIDDevice"), &it) != KERN_SUCCESS)
        return 0;
    io_object_t dev;
    while ((dev = IOIteratorNext(it))) {
        CFTypeRef page = IORegistryEntryCreateCFProperty(dev, CFSTR("PrimaryUsagePage"), kCFAllocatorDefault, 0);
        CFTypeRef usage = IORegistryEntryCreateCFProperty(dev, CFSTR("PrimaryUsage"), kCFAllocatorDefault, 0);
        CFTypeRef product = IORegistryEntryCreateCFProperty(dev, CFSTR("Product"), kCFAllocatorDefault, 0);
        CFTypeRef builtin = IORegistryEntryCreateCFProperty(dev, CFSTR("Built-In"), kCFAllocatorDefault, 0);
        int p = 0, u = 0;
        if (page && CFGetTypeID(page) == CFNumberGetTypeID()) CFNumberGetValue(page, kCFNumberIntType, &p);
        if (usage && CFGetTypeID(usage) == CFNumberGetTypeID()) CFNumberGetValue(usage, kCFNumberIntType, &u);
        NSString *name = product && CFGetTypeID(product) == CFStringGetTypeID() ? (__bridge NSString *)product : @"";
        int is_builtin = builtin && ((CFGetTypeID(builtin) == CFBooleanGetTypeID() && CFBooleanGetValue(builtin))
                                     || (CFGetTypeID(builtin) == CFNumberGetTypeID() && [(__bridge NSNumber *)builtin intValue]));
        if (p == 1 && u == 2 && !is_builtin && [name rangeOfString:@"Trackpad" options:NSCaseInsensitiveSearch].location == NSNotFound
            && [name rangeOfString:@"Virtual" options:NSCaseInsensitiveSearch].location == NSNotFound) {
            found = 1;
            if (names && strlen(names) + name.length + 3 < cap) {
                if (names[0]) strcat(names, ", ");
                strcat(names, name.length ? name.UTF8String : "unnamed");
            }
        }
        if (page) CFRelease(page);
        if (usage) CFRelease(usage);
        if (product) CFRelease(product);
        if (builtin) CFRelease(builtin);
        IOObjectRelease(dev);
    }
    IOObjectRelease(it);
    return found;
}

// Holds or lets go of the cursor. Main thread.
static void mi_set(int on)
{
    NSWindow *w = mi_window();
    if (on && w) {
        CGWarpMouseCursorPosition(mi_centre(w));
        CGAssociateMouseAndMouseCursorPosition(false);
        if (!mi_hidden) { [NSCursor hide]; mi_hidden = 1; }
        // The device list at most every 10 s: focus can come and go quickly.
        static char names[256];
        static int mouse;
        static double looked;
        double now = CFAbsoluteTimeGetCurrent();
        if (now - looked > 10) {
            looked = now;
            names[0] = 0;
            mouse = mi_external_mouse(names, sizeof names);
        }
        atomic_store(&mi_trackpad, !mouse);
        os_unfair_lock_lock(&mi_lock);
        mi_dx = mi_dy = mi_sx = mi_sy = mi_mx = mi_my = 0;
        mi_latched = 0;
        os_unfair_lock_unlock(&mi_lock);
        atomic_store(&mi_captured, 1);
        fprintf(stderr, "macbox_metal: mouse captured (cursor held in the window; F10 or leaving the app lets it go); "
                "pointer: %s%s%s\n", mouse ? "mouse (" : "trackpad", names, mouse ? ")" : "");
    } else {
        int was = atomic_exchange(&mi_captured, 0);
        CGAssociateMouseAndMouseCursorPosition(true);
        if (mi_hidden) { [NSCursor unhide]; mi_hidden = 0; }
        if (was) fprintf(stderr, "macbox_metal: mouse let go\n");
    }
}

// Captures or lets go as the state asks; when held, puts the cursor back if
// something (Wine) moved it or tied it to the mouse again. Main thread.
static void mi_update(void)
{
    NSWindow *w = mi_window();
    int key = w && NSApp.isActive && w.isKeyWindow && !w.isMiniaturized;
    atomic_store(&mi_active, key);
    int want = mi_enabled && !mi_released && key && !mi_transition;
    int have = atomic_load(&mi_captured);
    if (want != have) {
        mi_set(want);
    } else if (have) {
        CGPoint c = mi_centre(w);
        CGEventRef e = CGEventCreate(NULL);
        CGPoint at = e ? CGEventGetLocation(e) : c;
        if (e) CFRelease(e);
        if (fabs(at.x - c.x) > 4 || fabs(at.y - c.y) > 4) CGWarpMouseCursorPosition(c);
        CGAssociateMouseAndMouseCursorPosition(false);
    }
}

static int mi_in_content(NSEvent *e, NSWindow *w)
{
    if (!w || e.window != w) return 0;
    NSPoint p = e.locationInWindow;
    NSRect content = [w contentRectForFrameRect:w.frame];
    return p.x >= 0 && p.y >= 0 && p.x < content.size.width && p.y < content.size.height;
}

// Once, on the main thread: the event monitor and the focus observers.
static void mi_install(void)
{
    static int done;
    if (done) return;
    done = 1;
    NSEventMask mask = NSEventMaskMouseMoved | NSEventMaskLeftMouseDragged | NSEventMaskRightMouseDragged
        | NSEventMaskOtherMouseDragged | NSEventMaskScrollWheel | NSEventMaskLeftMouseDown
        | NSEventMaskRightMouseDown | NSEventMaskOtherMouseDown | NSEventMaskLeftMouseUp
        | NSEventMaskRightMouseUp | NSEventMaskKeyDown;
    [NSEvent addLocalMonitorForEventsMatchingMask:mask handler:^NSEvent *(NSEvent *e) {
        NSWindow *w = mi_window();
        int held = atomic_load(&mi_captured);
        switch (e.type) {
        case NSEventTypeKeyDown:
            // F10 (kVK_F10): let go, or take it again. Wine still gets the key.
            if (e.keyCode == 109 && !e.isARepeat && mi_enabled && w && e.window == w) {
                mi_released = held;
                mi_update();
            }
            return e;
        case NSEventTypeLeftMouseDown:
            if (!held && mi_enabled && mi_released && w && w.isKeyWindow && NSApp.isActive && mi_in_content(e, w)) {
                // A click in the window takes the mouse again; the click
                // itself is not the title's.
                mi_released = 0;
                mi_update();
                return nil;
            }
            if (!held) return e;
            os_unfair_lock_lock(&mi_lock);
            mi_latched |= 1;
            os_unfair_lock_unlock(&mi_lock);
            return nil;
        case NSEventTypeRightMouseDown:
            if (!held) return e;
            os_unfair_lock_lock(&mi_lock);
            mi_latched |= 2;
            os_unfair_lock_unlock(&mi_lock);
            return nil;
        case NSEventTypeOtherMouseDown:
            return held ? nil : e;
        case NSEventTypeLeftMouseUp:
        case NSEventTypeRightMouseUp:
            // Always Wine's too: a press it saw must not stay down for it.
            return e;
        case NSEventTypeScrollWheel:
            if (!held) return e;
            if (e.hasPreciseScrollingDeltas) {
                // In the direction the fingers move, whatever the natural
                // scrolling setting.
                double k = e.isDirectionInvertedFromDevice ? 1.0 : -1.0;
                os_unfair_lock_lock(&mi_lock);
                if (e.momentumPhase != NSEventPhaseNone) {
                    mi_mx += k * e.scrollingDeltaX;
                    mi_my += k * e.scrollingDeltaY;
                } else {
                    mi_sx += k * e.scrollingDeltaX;
                    mi_sy += k * e.scrollingDeltaY;
                }
                os_unfair_lock_unlock(&mi_lock);
            }
            // A notched wheel does not turn the camera.
            return nil;
        default:
            if (!held) return e;
            os_unfair_lock_lock(&mi_lock);
            mi_dx += e.deltaX;
            mi_dy += e.deltaY;
            os_unfair_lock_unlock(&mi_lock);
            return nil;
        }
    }];
    NSNotificationCenter *nc = NSNotificationCenter.defaultCenter;
    [nc addObserverForName:NSApplicationDidResignActiveNotification object:nil queue:nil usingBlock:^(NSNotification *n) {
        (void)n;
        mi_released = !mi_auto; // coming back takes it again (with auto capture)
        mi_update();
    }];
    [nc addObserverForName:NSApplicationWillTerminateNotification object:nil queue:nil usingBlock:^(NSNotification *n) {
        (void)n;
        mi_enabled = 0;
        mi_update();
    }];
    NSArray *names = @[NSApplicationDidBecomeActiveNotification, NSWindowDidBecomeKeyNotification,
                       NSWindowDidResignKeyNotification, NSWindowDidMoveNotification,
                       NSWindowDidResizeNotification, NSWindowDidMiniaturizeNotification,
                       NSWindowDidDeminiaturizeNotification];
    for (NSString *name in names)
        [nc addObserverForName:name object:nil queue:nil usingBlock:^(NSNotification *n) {
            (void)n;
            mi_update();
        }];
    for (NSString *name in @[NSWindowWillEnterFullScreenNotification, NSWindowWillExitFullScreenNotification])
        [nc addObserverForName:name object:nil queue:nil usingBlock:^(NSNotification *n) {
            if (n.object != mi_window()) return;
            int serial = ++mi_transition;
            mi_update();
            // A transition that fails sends no notification: give up waiting.
            dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 3 * NSEC_PER_SEC), dispatch_get_main_queue(), ^{
                if (mi_transition == serial) { mi_transition = 0; mi_update(); }
            });
        }];
    for (NSString *name in @[NSWindowDidEnterFullScreenNotification, NSWindowDidExitFullScreenNotification])
        [nc addObserverForName:name object:nil queue:nil usingBlock:^(NSNotification *n) {
            if (n.object == mi_window()) { mi_transition = 0; mi_update(); }
        }];
}

static NTSTATUS mac_input(void *p)
{
    struct mac_input_args *a = p;
    static int feel = -1;
    if (feel < 0) feel = mac_switch("MACBOX_GAME_FEEL", 1);
    if (!feel) a->mode = 0;
    static _Atomic int asked;
    if ((a->mode == 1 || a->mode == 2) && !atomic_exchange(&asked, 1)) {
        int autocap = a->mode == 1;
        dispatch_async(dispatch_get_main_queue(), ^{
            mi_install();
            if (!mi_enabled) {
                mi_enabled = 1;
                mi_auto = autocap;
                mi_released = !autocap;
                fprintf(stderr, "macbox_metal: native mouse capture on (%s; MACBOX_MOUSE_AUTO_CAPTURE)\n",
                        autocap ? "held while the game window has the focus" : "a click in the window captures");
            }
            mi_update();
        });
    }
    os_unfair_lock_lock(&mi_lock);
    a->dx = mi_dx; a->dy = mi_dy;
    a->sx = mi_sx; a->sy = mi_sy;
    a->mx = mi_mx; a->my = mi_my;
    a->buttons = mi_latched;
    mi_dx = mi_dy = mi_sx = mi_sy = mi_mx = mi_my = 0;
    mi_latched = 0;
    os_unfair_lock_unlock(&mi_lock);
    a->captured = (u64)atomic_load(&mi_captured);
    if (a->captured) {
        NSUInteger pressed = NSEvent.pressedMouseButtons;
        a->buttons |= (pressed & 1) | (pressed & 2);
    }
    a->trackpad = (u64)atomic_load(&mi_trackpad);
    a->active = (u64)atomic_load(&mi_active);
    // A few times a second, look again on the main thread (focus changes
    // without a notification, Wine moving or freeing the cursor).
    double now = CFAbsoluteTimeGetCurrent();
    if (atomic_load(&asked) && now - mi_last_check > 0.25) {
        mi_last_check = now;
        dispatch_async(dispatch_get_main_queue(), ^{ mi_update(); });
    }
    return 0;
}

// `MACBOX_GAME_FEEL=0` turns this and the native capture off at once.
// `MACBOX_FULLSCREEN` (on unless `0`): the game window goes native full
// screen once it shows the first frame (own Space, menu bar and Dock away,
// Game Mode); `0` keeps the window. Ctrl-Cmd-F switches at any time.
// `MACBOX_ACTIVATE` (on unless `0`): the app is brought to the front and the
// game window made key at that point, so keys and the mouse go to it.
// Main thread.
static void mac_fullscreen_start(NSWindow *window)
{
    if (!window) return;
    if (!mac_switch("MACBOX_GAME_FEEL", 1)) {
        fprintf(stderr, "macbox_metal: full screen and activation: off (MACBOX_GAME_FEEL=0)\n");
        return;
    }
    if (mac_switch("MACBOX_ACTIVATE", 1)) {
        [NSApp activateIgnoringOtherApps:YES];
        [window makeKeyAndOrderFront:nil];
    }
    if (!mac_switch("MACBOX_FULLSCREEN", 1)) {
        fprintf(stderr, "macbox_metal: full screen: off (MACBOX_FULLSCREEN=0); Ctrl-Cmd-F switches\n");
        return;
    }
    if (window.styleMask & NSWindowStyleMaskFullScreen) return;
    window.collectionBehavior = (window.collectionBehavior & ~NSWindowCollectionBehaviorFullScreenAuxiliary)
        | NSWindowCollectionBehaviorFullScreenPrimary;
    // A moment later: Wine is still settling the window it just showed.
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC / 2), dispatch_get_main_queue(), ^{
        if (!(window.styleMask & NSWindowStyleMaskFullScreen)) {
            [window toggleFullScreen:nil];
            fprintf(stderr, "macbox_metal: full screen: entering (MACBOX_FULLSCREEN=0 keeps the window; "
                    "Ctrl-Cmd-F switches)\n");
        }
    });
}
// ---- END native mouse capture and full screen ----

// Called on the main thread once the layer is on the window.
static void mac_window_attach(void)
{
    NSView *view = (__bridge NSView *)metal_view;
    NSWindow *window = [view isKindOfClass:[NSView class]] ? view.window : nil;
    NSScreen *screen = window.screen ?: NSScreen.mainScreen;
    double refresh = 1.0 / 60.0;
    if (@available(macOS 12.0, *)) {
        if (screen.minimumRefreshInterval > 0.001) refresh = screen.minimumRefreshInterval;
    }
    atomic_store(&mac_refresh_s, refresh);
    // `MACBOX_METAL_COLORSPACE=srgb|p3` (off by default): tag the layer so
    // macOS colour-matches the picture to the display, as a native app's
    // sRGB content is. Untagged (the default), the title's sRGB values go to a
    // wide-gamut panel as they are and look more saturated than intended.
    // Opt-in because it changes what is on screen.
    const char *cs = getenv("MACBOX_METAL_COLORSPACE");
    CFStringRef cs_name = NULL;
    if (cs && !strcasecmp(cs, "srgb")) cs_name = kCGColorSpaceSRGB;
    else if (cs && !strcasecmp(cs, "p3")) cs_name = kCGColorSpaceDisplayP3;
    if (cs_name) {
        CGColorSpaceRef space = CGColorSpaceCreateWithName(cs_name);
        if (space) {
            layer.colorspace = space;
            CGColorSpaceRelease(space);
        }
    }
    fprintf(stderr, "macbox_metal: window: screen %.0fx%.0f pt scale %.1f refresh %.1f Hz, "
            "full screen %s, colorspace %s (MACBOX_METAL_COLORSPACE)\n",
            screen.frame.size.width, screen.frame.size.height, screen.backingScaleFactor, 1.0 / refresh,
            (window.collectionBehavior & NSWindowCollectionBehaviorFullScreenPrimary) ? "available" : "not offered",
            cs_name ? cs : "untagged");
    if (mac_switch("MACBOX_MAC_SHORTCUTS", 1)) mac_menu_shortcuts(0);
    mac_fullscreen_start(window); // MACBOX_FULLSCREEN, MACBOX_ACTIVATE (above)
}

// Present pacing. `MACBOX_PRESENT_PACE` (off by default): `auto` paces to
// the rate the title reaches (the median of the last 15 present intervals,
// rounded down to whole display refreshes), `<fps>` (e.g. 30) to a fixed
// rate. Each drawable is presented with `presentDrawable:afterMinimumDuration:`,
// so it stays on screen at least that long after the one before: on a
// ProMotion panel frames that are ready early wait for their slot instead of
// showing for 3 refreshes, then 5, then 4. Pixels are the same; a frame
// ready early is shown up to one interval later. Off when MetalFX frame
// interpolation paces its own frames.
// `MACBOX_PRESENT_TIMES=1` (implied by MACBOX_PRESENT_PACE): every 5 s one
// `present pacing` line with the on-screen intervals Core Animation reports
// (`presentedTime` of each drawable): mean, spread, percentiles, drops.
static int present_pace_mode(double *fixed)
{
    static int mode = -1;
    static double fixed_s;
    if (mode < 0) {
        const char *e = getenv("MACBOX_PRESENT_PACE");
        mode = 0;
        if (e && e[0] && strcmp(e, "0") && strcasecmp(e, "off")) {
            double fps = atof(e);
            if (!strcasecmp(e, "auto") || !strcmp(e, "1")) mode = 1;
            else if (fps >= 5 && fps <= 240) { mode = 2; fixed_s = 1.0 / fps; }
        }
        if (mode) fprintf(stderr, "macbox_metal: present pacing %s (MACBOX_PRESENT_PACE)\n",
                          mode == 1 ? "to the reached rate" : e);
    }
    *fixed = fixed_s;
    return mode;
}

static int present_times_enabled(void)
{
    static int on = -1;
    double f;
    if (on < 0) on = present_pace_mode(&f) || mac_switch("MACBOX_PRESENT_TIMES", 0);
    return on;
}

// The minimum on-screen time for the drawable committed at `now` (s), 0 for
// a plain present. On the presenting thread, under the submit lock.
static double present_pace_interval(double now)
{
    double fixed;
    int mode = present_pace_mode(&fixed);
    if (!mode) return 0.0;
    double refresh = atomic_load(&mac_refresh_s);
    if (mode == 2) return fixed - refresh * 0.25; // a little under: never a whole refresh late
    static double last, ring[15], target;
    static int n, pos, pending, pending_count;
    if (last > 0) {
        double dt = now - last;
        if (dt > 0.002 && dt < 0.5) {
            ring[pos] = dt;
            pos = (pos + 1) % 15;
            if (n < 15) n++;
        }
    }
    last = now;
    if (n < 5) return target;
    double sorted[15];
    memcpy(sorted, ring, sizeof(double) * n);
    for (int i = 1; i < n; i++)
        for (int j = i; j > 0 && sorted[j - 1] > sorted[j]; j--) {
            double t = sorted[j]; sorted[j] = sorted[j - 1]; sorted[j - 1] = t;
        }
    int frames = (int)floor(sorted[n / 2] / refresh + 0.15);
    if (frames < 1) frames = 1;
    double want = frames * refresh;
    // Hysteresis: a new interval only after 8 presents in a row ask for it.
    if (fabs(want - target) > refresh * 0.5) {
        if (pending == frames) pending_count++;
        else { pending = frames; pending_count = 1; }
        if (pending_count >= 8 || target == 0) {
            target = want;
            pending_count = 0;
            fprintf(stderr, "macbox_metal: present pacing: %.1f ms (%d refreshes of %.2f ms)\n",
                    target * 1e3, frames, refresh * 1e3);
        }
    } else {
        pending_count = 0;
    }
    return target > 0 ? target - refresh * 0.25 : 0.0;
}

static os_unfair_lock present_times_lock = OS_UNFAIR_LOCK_INIT;
static double present_times_last, present_times_report, present_times_iv[512];
static int present_times_n, present_times_dropped;
static double present_times_target;

static void present_times_note(double shown, double target)
{
    os_unfair_lock_lock(&present_times_lock);
    present_times_target = target;
    if (shown <= 0) {
        present_times_dropped++;
    } else {
        if (present_times_last > 0 && shown > present_times_last && present_times_n < 512)
            present_times_iv[present_times_n++] = shown - present_times_last;
        present_times_last = shown;
        if (present_times_report == 0) present_times_report = shown;
    }
    if (shown > 0 && shown - present_times_report >= 5.0 && present_times_n > 1) {
        double iv[512], sum = 0, sq = 0;
        int n = present_times_n;
        memcpy(iv, present_times_iv, sizeof(double) * n);
        for (int i = 0; i < n; i++) sum += iv[i];
        double mean = sum / n;
        for (int i = 0; i < n; i++) sq += (iv[i] - mean) * (iv[i] - mean);
        for (int i = 1; i < n; i++)
            for (int j = i; j > 0 && iv[j - 1] > iv[j]; j--) {
                double t = iv[j]; iv[j] = iv[j - 1]; iv[j - 1] = t;
            }
        fprintf(stderr, "macbox_metal: present pacing: on-screen intervals over %d frames: mean %.1f ms, "
                "sd %.1f ms, p5 %.1f p50 %.1f p95 %.1f max %.1f ms, dropped %d, target %.1f ms, refresh %.2f ms\n",
                n, mean * 1e3, sqrt(sq / n) * 1e3, iv[n * 5 / 100] * 1e3, iv[n / 2] * 1e3,
                iv[n * 95 / 100] * 1e3, iv[n - 1] * 1e3, present_times_dropped, present_times_target * 1e3,
                atomic_load(&mac_refresh_s) * 1e3);
        present_times_n = 0;
        present_times_dropped = 0;
        present_times_report = shown;
    }
    os_unfair_lock_unlock(&present_times_lock);
}
// ---- END native Mac window ----

// 2: a Metal layer on window `hwnd`'s client area, through winemac.
struct layer_args { u64 hwnd, ok, width, height; char err[128]; };
static NTSTATUS make_layer(void *p)
{
    struct layer_args *a = p;
    @autoreleasepool {
        if (!device) {
            SAY(a->err, "no device yet");
            return 0;
        }
        if (!macdrv) macdrv = dlsym(RTLD_DEFAULT, "macdrv_functions");
        if (!macdrv) {
            SAY(a->err, "winemac's macdrv_functions not found");
            return 0;
        }
        if (!layer) {
            void *data = macdrv->get_win_data((void *)a->hwnd);
            if (!data) {
                SAY(a->err, "no winemac data for the window");
                return 0;
            }
            void *view = *(void **)((char *)data + 24);
            metal_view = view ? macdrv->view_create_metal_view(view, (__bridge void *)device) : NULL;
            layer = metal_view ? (__bridge CAMetalLayer *)macdrv->view_get_metal_layer(metal_view) : nil;
            macdrv->release_win_data(data);
            if (!layer) {
                SAY(a->err, view ? "no Metal layer on the window's view" : "the window has no view yet");
                return 0;
            }
            macdrv->on_main_thread(^{
                layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
                mac_window_attach(); // native Mac window (MACBOX_MAC_SHORTCUTS, ...)
            });
            app_nap_suppress(0);
            app_identity();
        }
        CGSize size = fit_layer();
        a->width = size.width;
        a->height = size.height;
        a->ok = 1;
    }
    return 0;
}

// The present pass: a full-screen triangle that samples the plane at the
// nearest texel centre for each drawable pixel (composite.rs's rule), plus
// an optional live FPS HUD pill (disable with MACBOX_METAL_FPS_OVERLAY=0).
static id<MTLRenderPipelineState> present_pipeline, overlay_pipeline, fps_hud_pipeline;
struct fps_hud_uniform {
    float rect[4];
    float inv_target[4];
    float color[4];
    uint32_t count0, fps_chars, count1, pad1;
    uint8_t chars[64];
};
static NSString *const PRESENT_SOURCE = @
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct V { float4 position [[position]]; float2 uv; };\n"
    "vertex V present_vertex(uint id [[vertex_id]]) {\n"
    "    float2 uv = float2((id << 1) & 2, id & 2);\n"
    "    V v; v.position = float4(uv * float2(2, -2) + float2(-1, 1), 0, 1); v.uv = uv; return v;\n"
    "}\n"
    "fragment float4 present_fragment(V v [[stage_in]], texture2d<float> plane [[texture(0)]]) {\n"
    "    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);\n"
    "    return float4(plane.sample(s, v.uv).rgb, 1);\n"
    "}\n"
    // `MACBOX_PRESENT_FILTER=bicubic`: separable Catmull-Rom over the 4x4
    // nearest texels (exact reads, edge-clamped), for the scene plane only.
    "fragment float4 present_fragment_bicubic(V v [[stage_in]], texture2d<float> plane [[texture(0)]]) {\n"
    "    int2 hi = int2(plane.get_width(), plane.get_height()) - 1;\n"
    "    float2 p = v.uv * float2(hi + 1) - 0.5f;\n"
    "    float2 b = floor(p), f = p - b;\n"
    "    float2 w[4] = { f * (-0.5f + f * (1.0f - 0.5f * f)), 1.0f + f * f * (-2.5f + 1.5f * f),\n"
    "                    f * (0.5f + f * (2.0f - 1.5f * f)), f * f * (-0.5f + 0.5f * f) };\n"
    "    int2 o = int2(b) - 1;\n"
    "    float3 c = 0.0f;\n"
    "    for (int j = 0; j < 4; j++) {\n"
    "        int y = clamp(o.y + j, 0, hi.y);\n"
    "        float3 r = 0.0f;\n"
    "        for (int i = 0; i < 4; i++) r += w[i].x * plane.read(uint2(clamp(o.x + i, 0, hi.x), y)).rgb;\n"
    "        c += w[j].y * r;\n"
    "    }\n"
    "    return float4(saturate(c), 1);\n"
    "}\n"
    "fragment float4 overlay_fragment(V v [[stage_in]], texture2d<float> plane [[texture(0)]]) {\n"
    "    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);\n"
    "    return plane.sample(s, v.uv);\n"
    "}\n"
    "struct FpsHud {\n"
    "    float4 rect;\n"
    "    float4 inv_target;\n"
    "    float4 color;\n"
    "    uint count0, fps_chars, count1, pad1;\n"
    "    uchar chars[64];\n"
    "};\n"
    "constant uchar kHudGlyphs[26][7] = {\n"
    "    {0x0E,0x11,0x13,0x15,0x19,0x11,0x0E},\n" // 0
    "    {0x04,0x0C,0x04,0x04,0x04,0x04,0x0E},\n" // 1
    "    {0x0E,0x11,0x01,0x06,0x08,0x10,0x1F},\n" // 2
    "    {0x0E,0x11,0x01,0x06,0x01,0x11,0x0E},\n" // 3
    "    {0x02,0x06,0x0A,0x12,0x1F,0x02,0x02},\n" // 4
    "    {0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E},\n" // 5
    "    {0x0E,0x10,0x1E,0x11,0x11,0x11,0x0E},\n" // 6
    "    {0x1F,0x01,0x02,0x04,0x08,0x08,0x08},\n" // 7
    "    {0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E},\n" // 8
    "    {0x0E,0x11,0x11,0x0F,0x01,0x01,0x0E},\n" // 9
    "    {0x00,0x00,0x00,0x00,0x00,0x0C,0x0C},\n" // 10: .
    "    {0x00,0x00,0x00,0x00,0x00,0x00,0x00},\n" // 11: space
    "    {0x1F,0x10,0x10,0x1E,0x10,0x10,0x10},\n" // 12: F
    "    {0x1E,0x11,0x11,0x1E,0x10,0x10,0x10},\n" // 13: P
    "    {0x0F,0x10,0x10,0x0E,0x01,0x01,0x1E},\n" // 14: S
    "    {0x00,0x00,0x1A,0x15,0x15,0x11,0x11},\n" // 15: m
    "    {0x00,0x00,0x0F,0x10,0x0E,0x01,0x1E},\n" // 16: s
    "    {0x00,0x00,0x00,0x1F,0x00,0x00,0x00},\n" // 17: -
    "    {0x00,0x00,0x00,0x04,0x00,0x00,0x00},\n" // 18: dot sep
    "    {0x0E,0x11,0x10,0x10,0x10,0x11,0x0E},\n" // 19: C
    "    {0x11,0x11,0x11,0x11,0x11,0x11,0x0E},\n" // 20: U
    "    {0x18,0x19,0x02,0x04,0x08,0x13,0x03},\n" // 21: %
    "    {0x1E,0x11,0x11,0x1E,0x14,0x12,0x11},\n" // 22: R
    "    {0x0E,0x11,0x11,0x1F,0x11,0x11,0x11},\n" // 23: A
    "    {0x11,0x1B,0x15,0x15,0x11,0x11,0x11},\n" // 24: M
    "    {0x0E,0x11,0x10,0x17,0x11,0x11,0x0F},\n" // 25: G
    "};\n"
    "static inline bool hud_hit(int2 gp, constant FpsHud &h, thread uint &row_out, thread uint &ci_out) {\n"
    "    if (gp.x < 0 || gp.y < 0) return false;\n"
    "    uint row, ry, cnt;\n"
    "    if (gp.y < 7) {\n"
    "        row = 0u; ry = uint(gp.y); cnt = h.count0;\n"
    "    } else if (gp.y >= 10 && gp.y < 17) {\n"
    "        row = 1u; ry = uint(gp.y - 10); cnt = h.count1;\n"
    "    } else {\n"
    "        return false;\n"
    "    }\n"
    "    uint ci = uint(gp.x) / 6u;\n"
    "    uint gx = uint(gp.x) % 6u;\n"
    "    if (ci >= cnt || gx >= 5u) return false;\n"
    "    uchar g = h.chars[row * 32u + ci];\n"
    "    if (g >= 26u) return false;\n"
    "    row_out = row;\n"
    "    ci_out = ci;\n"
    "    return ((kHudGlyphs[g][ry] >> (4u - gx)) & 1u) != 0u;\n"
    "}\n"
    "vertex V fps_hud_vertex(uint id [[vertex_id]], constant FpsHud &h [[buffer(0)]]) {\n"
    "    const float2 c[6] = { float2(0,0), float2(1,0), float2(0,1), float2(1,0), float2(1,1), float2(0,1) };\n"
    "    float2 k = c[id];\n"
    "    float2 px = h.rect.xy + k * h.rect.zw;\n"
    "    float2 ndc = float2(px.x * h.inv_target.x * 2.0 - 1.0, 1.0 - px.y * h.inv_target.y * 2.0);\n"
    "    V o; o.position = float4(ndc, 0.0, 1.0); o.uv = k * h.rect.zw; return o;\n"
    "}\n"
    "fragment float4 fps_hud_fragment(V v [[stage_in]], constant FpsHud &h [[buffer(0)]]) {\n"
    "    float sc = h.inv_target.z;\n"
    "    float radius = 3.5 * sc;\n"
    "    float2 half_sz = h.rect.zw * 0.5;\n"
    "    float2 q = abs(v.uv - half_sz) - (half_sz - radius);\n"
    "    float d = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - radius;\n"
    "    if (d > 0.5) discard_fragment();\n"
    "    float edge_a = clamp(0.5 - d, 0.0, 1.0);\n"
    "    float border = smoothstep(-1.5, -0.5, d);\n"
    "    float4 bg = mix(float4(0.05, 0.07, 0.10, 0.76), float4(1.0, 1.0, 1.0, 0.24), border);\n"
    "    bg.a *= edge_a;\n"
    "    int2 gp = int2(floor((v.uv - float2(5.0 * sc, 3.0 * sc)) / sc));\n"
    "    uint row = 0, ci = 0;\n"
    "    if (hud_hit(gp, h, row, ci)) {\n"
    "        float3 fg = (row == 0u) ? ((ci < h.fps_chars) ? h.color.rgb : float3(0.86, 0.90, 0.94)) : float3(0.76, 0.84, 0.92);\n"
    "        return float4(fg, 0.98 * edge_a);\n"
    "    }\n"
    "    uint srow = 0, sci = 0;\n"
    "    if (hud_hit(gp - int2(1, 1), h, srow, sci)) {\n"
    "        return float4(0.0, 0.0, 0.0, 0.85 * edge_a);\n"
    "    }\n"
    "    return bg;\n"
    "}\n";

static int fps_overlay_enabled(void)
{
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("MACBOX_METAL_FPS_OVERLAY");
        on = (!e || strcmp(e, "0") != 0) ? 1 : 0;
    }
    return on;
}

static int present_stretch_enabled(void)
{
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("MACBOX_METAL_STRETCH");
        on = (e && strcmp(e, "1") == 0) ? 1 : 0;
    }
    return on;
}

static uint8_t hud_char_code(char ch)
{
    if (ch >= '0' && ch <= '9') return (uint8_t)(ch - '0');
    switch (ch) {
    case '.': return 10;
    case ' ': return 11;
    case 'F': return 12;
    case 'P': return 13;
    case 'S': return 14;
    case 'm': return 15;
    case 's': return 16;
    case '-': return 17;
    case '|': return 18;
    case 'C': return 19;
    case 'U': return 20;
    case '%': return 21;
    case 'R': return 22;
    case 'A': return 23;
    case 'M': return 24;
    case 'G': return 25;
    default:  return 11;
    }
}

static void fill_fps_hud(struct fps_hud_uniform *hud, float target_w, float target_h, int presented_frames, int fg_active)
{
    static u64 ts[128];
    static uint8_t fw[128];
    static int head = 0, count = 0;
    static double disp_fps = -1.0, disp_ms = -1.0;
    static int disp_fg = 0;
    static double disp_cpu = -1.0, disp_ram_gb = -1.0;
    static u64 last_update = 0, last_sys_update = 0;
    static int have_cpu = 0;
    static u64 prev_active = 0, prev_total = 0;

    u64 now = now_ns();
    if (presented_frames > 0) {
        ts[head] = now;
        fw[head] = (uint8_t)presented_frames;
        head = (head + 1) & 127;
        if (count < 128) count++;
        disp_fg = fg_active ? 1 : 0;

        if (count >= 2 && (last_update == 0 || now - last_update >= 200000000ull)) {
            // Walk back up to ~500 ms (at least 2 samples) and sum presented frames
            // after `oldest` so MetalFX FG interpolated frames are counted accurately.
            int samples = 1;
            int oldest_idx = (head - 1) & 127;
            u64 oldest = ts[oldest_idx];
            u64 sum_frames = fw[oldest_idx];
            for (int i = 1; i < count; i++) {
                int idx = (head - 1 - i) & 127;
                u64 t = ts[idx];
                if (now - t > 500000000ull && samples >= 2) break;
                oldest = t;
                oldest_idx = idx;
                sum_frames += fw[idx];
                samples++;
            }
            u64 total_frames = sum_frames - fw[oldest_idx];
            if (samples >= 2 && now > oldest && total_frames > 0) {
                double dt = (double)(now - oldest) * 1e-9;
                disp_fps = (double)total_frames / dt;
                disp_ms = (disp_fps > 0.01) ? (1000.0 / disp_fps) : 999.9;
                last_update = now;
            }
        }
    }

    if (last_sys_update == 0 || now - last_sys_update >= 500000000ull) {
        last_sys_update = now;
        host_cpu_load_info_data_t cpu;
        mach_msg_type_number_t ccnt = HOST_CPU_LOAD_INFO_COUNT;
        if (host_statistics(mach_host_self(), HOST_CPU_LOAD_INFO, (host_info_t)&cpu, &ccnt) == KERN_SUCCESS) {
            u64 active = (u64)cpu.cpu_ticks[CPU_STATE_USER]
                       + (u64)cpu.cpu_ticks[CPU_STATE_SYSTEM]
                       + (u64)cpu.cpu_ticks[CPU_STATE_NICE];
            u64 total = active + (u64)cpu.cpu_ticks[CPU_STATE_IDLE];
            if (have_cpu && total > prev_total) {
                double pct = 100.0 * (double)(active - prev_active) / (double)(total - prev_total);
                if (pct < 0.0) pct = 0.0;
                if (pct > 100.0) pct = 100.0;
                disp_cpu = pct;
            }
            prev_active = active;
            prev_total = total;
            have_cpu = 1;
        }
        task_vm_info_data_t vm;
        mach_msg_type_number_t vcnt = TASK_VM_INFO_COUNT;
        if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm, &vcnt) == KERN_SUCCESS) {
            u64 bytes = vm.phys_footprint ? (u64)vm.phys_footprint : (u64)vm.resident_size;
            disp_ram_gb = (double)bytes / 1073741824.0;
        }
    }

    char row0[32], row1[32];
    int fps_len = 8;
    if (disp_fps >= 0.0) {
        double f = disp_fps > 999.9 ? 999.9 : disp_fps;
        double m = disp_ms > 999.9 ? 999.9 : disp_ms;
        fps_len = snprintf(row0, sizeof(row0), "%4.1f FPS", f);
        if (fps_len < 0) fps_len = 8;
        if (fps_len > 12) fps_len = 12;
        snprintf(row0 + fps_len, sizeof(row0) - (size_t)fps_len, "%s | %4.1f ms", disp_fg ? " FG" : "", m);
    } else {
        snprintf(row0, sizeof(row0), "--.- FPS | --.- ms");
    }
    if (disp_cpu >= 0.0 && disp_ram_gb >= 0.0) {
        double r = disp_ram_gb > 99.9 ? 99.9 : disp_ram_gb;
        snprintf(row1, sizeof(row1), "CPU %3.0f%% | RAM %4.1fG", disp_cpu, r);
    } else if (disp_ram_gb >= 0.0) {
        double r = disp_ram_gb > 99.9 ? 99.9 : disp_ram_gb;
        snprintf(row1, sizeof(row1), "CPU  --%% | RAM %4.1fG", r);
    } else {
        snprintf(row1, sizeof(row1), "CPU  --%% | RAM --.-G");
    }

    memset(hud, 0, sizeof(*hud));
    uint32_t len0 = (uint32_t)strlen(row0);
    uint32_t len1 = (uint32_t)strlen(row1);
    if (len0 > 32) len0 = 32;
    if (len1 > 32) len1 = 32;
    for (uint32_t i = 0; i < len0; i++) hud->chars[i] = hud_char_code(row0[i]);
    for (uint32_t i = 0; i < len1; i++) hud->chars[32u + i] = hud_char_code(row1[i]);
    hud->count0 = len0;
    hud->fps_chars = (uint32_t)fps_len;
    hud->count1 = len1;

    uint32_t max_len = len0 > len1 ? len0 : len1;
    float sc = (target_h >= 1200.0f) ? 4.0f : ((target_h >= 800.0f) ? 3.0f : 2.0f);
    float box_w = ((float)(max_len * 6u - 1u) + 10.0f) * sc;
    float box_h = (17.0f + 6.0f) * sc;
    float margin = 6.0f * sc;
    hud->rect[0] = margin;
    hud->rect[1] = margin;
    hud->rect[2] = box_w;
    hud->rect[3] = box_h;
    hud->inv_target[0] = target_w > 0.0f ? (1.0f / target_w) : 0.0f;
    hud->inv_target[1] = target_h > 0.0f ? (1.0f / target_h) : 0.0f;
    hud->inv_target[2] = sc;
    hud->inv_target[3] = 0.0f;

    if (disp_fps < 0.0 || disp_fps >= 28.0) {
        hud->color[0] = 0.35f; hud->color[1] = 0.96f; hud->color[2] = 0.55f; hud->color[3] = 1.0f;
    } else if (disp_fps >= 20.0) {
        hud->color[0] = 1.00f; hud->color[1] = 0.82f; hud->color[2] = 0.25f; hud->color[3] = 1.0f;
    } else {
        hud->color[0] = 1.00f; hud->color[1] = 0.38f; hud->color[2] = 0.35f; hud->color[3] = 1.0f;
    }
}

// `MACBOX_PRESENT_FILTER` (default `linear`): how the shown plane is scaled
// to the drawable. `bicubic`: Catmull-Rom (present_fragment_bicubic).
// `metalfx`: MetalFX spatial upscaling to the drawable's viewport size, then a
// 1:1 copy; bicubic where MetalFX cannot (downscaling, refused formats or
// sizes, frame interpolation frames). The overlay plane stays linear.
static int present_filter_mode(void)
{
    static int mode = -1;
    if (mode < 0) {
        const char *e = getenv("MACBOX_PRESENT_FILTER");
        mode = 0;
        if (e && (!strcasecmp(e, "bicubic") || !strcasecmp(e, "cubic") || !strcasecmp(e, "catmull-rom"))) mode = 1;
        else if (e && (!strcasecmp(e, "metalfx") || !strcasecmp(e, "spatial"))) mode = 2;
        fprintf(stderr, "macbox_metal: present filter %s (MACBOX_PRESENT_FILTER=linear|bicubic|metalfx)\n",
                mode == 2 ? "metalfx" : mode == 1 ? "bicubic" : "linear");
    }
    return mode;
}

static id<MTLRenderPipelineState> present_pipeline_bicubic;

// The scene plane's pipeline for the present filter (linear when off).
static id<MTLRenderPipelineState> present_scene_pipeline(void)
{
    return (present_filter_mode() && present_pipeline_bicubic) ? present_pipeline_bicubic : present_pipeline;
}

// MetalFX spatial scaler for the present (`MACBOX_PRESENT_FILTER=metalfx`)
// and its private output, rebuilt when the sizes or format change. Under
// submit_lock.
static id<MTLFXSpatialScaler> present_mfx;
static id<MTLTexture> present_mfx_out;
static NSUInteger present_mfx_key[5];
static int present_mfx_failed_said;

// Encodes `src` scaled to w x h into the present scaler's output on
// `commands`, after everything the fence guards; nil when it cannot.
static id<MTLTexture> present_mfx_scale(id<MTLCommandBuffer> commands, id<MTLTexture> src, NSUInteger w, NSUInteger h, int wait_rfence)
{
    if (!src || w < src.width || h < src.height || w > 2 * src.width || h > 2 * src.height
        || src.textureType != MTLTextureType2D || ![MTLFXSpatialScalerDescriptor supportsDevice:device])
        return nil;
    NSUInteger key[5] = { src.width, src.height, w, h, (NSUInteger)src.pixelFormat };
    if (!present_mfx || memcmp(key, present_mfx_key, sizeof(key)) != 0) {
        present_mfx = nil;
        present_mfx_out = nil;
        MTLFXSpatialScalerDescriptor *d = [MTLFXSpatialScalerDescriptor new];
        d.colorTextureFormat = src.pixelFormat;
        d.outputTextureFormat = src.pixelFormat;
        d.inputWidth = src.width;
        d.inputHeight = src.height;
        d.outputWidth = w;
        d.outputHeight = h;
        d.colorProcessingMode = MTLFXSpatialScalerColorProcessingModePerceptual;
        id<MTLFXSpatialScaler> s = [d newSpatialScalerWithDevice:device];
        id<MTLTexture> out = nil;
        if (s) {
            MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:src.pixelFormat
                                                                                         width:w height:h mipmapped:NO];
            td.usage = s.outputTextureUsage | MTLTextureUsageShaderRead;
            td.storageMode = MTLStorageModePrivate;
            out = [device newTextureWithDescriptor:td];
        }
        if (!s || !out) {
            if (present_mfx_failed_said++ < 4)
                fprintf(stderr, "macbox_metal: present MetalFX spatial refused %lux%lu fmt=%lu -> %lux%lu; bicubic instead\n",
                        (unsigned long)src.width, (unsigned long)src.height, (unsigned long)src.pixelFormat,
                        (unsigned long)w, (unsigned long)h);
            memcpy(present_mfx_key, key, sizeof(key));
            return nil;
        }
        present_mfx = s;
        present_mfx_out = out;
        memcpy(present_mfx_key, key, sizeof(key));
        fprintf(stderr, "macbox_metal: present MetalFX spatial %lux%lu -> %lux%lu (fmt=%lu, perceptual)\n",
                (unsigned long)src.width, (unsigned long)src.height, (unsigned long)w, (unsigned long)h,
                (unsigned long)src.pixelFormat);
    }
    if (!present_mfx || (src.usage & present_mfx.colorTextureUsage) != present_mfx.colorTextureUsage) return nil;
    // Behind every encoder submitted before (the fence), as the present pass is.
    id<MTLBlitCommandEncoder> gate = [commands blitCommandEncoder];
    [gate waitForFence:fence];
    if (wait_rfence) [gate waitForFence:rfence];
    [gate updateFence:fence];
    [gate endEncoding];
    present_mfx.colorTexture = src;
    present_mfx.outputTexture = present_mfx_out;
    present_mfx.inputContentWidth = src.width;
    present_mfx.inputContentHeight = src.height;
    present_mfx.fence = fence;
    [present_mfx encodeToCommandBuffer:commands];
    return present_mfx_out;
}

static id<MTLRenderPipelineState> make_present_pipeline(void)
{
    if (present_pipeline) return present_scene_pipeline();
    NSError *e = nil;
    id<MTLLibrary> library = [device newLibraryWithSource:PRESENT_SOURCE options:nil error:&e];
    if (!library) {
        fprintf(stderr, "macbox_metal: present shader failed: %s\n", e.localizedDescription.UTF8String ?: "?");
        return nil;
    }
    MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [library newFunctionWithName:@"present_vertex"];
    d.fragmentFunction = [library newFunctionWithName:@"present_fragment"];
    d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    present_pipeline = [device newRenderPipelineStateWithDescriptor:d error:&e];
    if (present_filter_mode()) {
        d.fragmentFunction = [library newFunctionWithName:@"present_fragment_bicubic"];
        present_pipeline_bicubic = [device newRenderPipelineStateWithDescriptor:d error:&e];
        if (!present_pipeline_bicubic)
            fprintf(stderr, "macbox_metal: bicubic present shader failed: %s\n", e.localizedDescription.UTF8String ?: "?");
    }
    // The overlay plane over it: lerp by the overlay's alpha (composite.rs).
    d.fragmentFunction = [library newFunctionWithName:@"overlay_fragment"];
    d.colorAttachments[0].blendingEnabled = YES;
    d.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
    d.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    d.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorZero;
    d.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOne;
    overlay_pipeline = [device newRenderPipelineStateWithDescriptor:d error:&e];
    // Live FPS HUD overlay (drawn on top of game & UI overlay).
    d.vertexFunction = [library newFunctionWithName:@"fps_hud_vertex"];
    d.fragmentFunction = [library newFunctionWithName:@"fps_hud_fragment"];
    fps_hud_pipeline = [device newRenderPipelineStateWithDescriptor:d error:&e];
    return present_pipeline ? present_scene_pipeline() : nil;
}

// MetalFX Frame Interpolation (`MTLFXFrameInterpolator`, macOS 26+).
// Live presentation FG (`MACBOX_METALFX_FG=1`) consumes the exact depth and
// motion-vector snapshots captured by `K_TEMPORAL_UPSCALE`, generates an
// intermediate frame with `MTLFXFrameInterpolator`, composites the crisp UI
// overlay onto both frames independently, and paces the real frame via
// non-blocking `presentDrawable:afterMinimumDuration:`.
static int mfx_fg_ok;
static int mfx_fg_mtl4_ok;
static int fg_mv_scale_custom;
static float fg_mv_sx = 1.0f, fg_mv_sy = 1.0f;

#if MACBOX_HAVE_MFX_FG
struct mfx_fg_entry {
    int used;
    int failed;
    u64 color_fmt, depth_fmt, motion_fmt, ui_fmt, output_fmt;
    u64 in_w, in_h, out_w, out_h;
    u64 last_use;
    __strong id interp; // id<MTLFXFrameInterpolator> on macOS 26+
};
#define MFX_FG_CACHE_CAP 4
static struct mfx_fg_entry mfx_fg_cache[MFX_FG_CACHE_CAP];
static u64 mfx_fg_use_clock;
#endif

// Guarded by `submit_lock`; `fg_snap_valid` and `fg_prev_ready` are atomic for
// lock-free pre-checks before `[layer nextDrawable]`.
static _Atomic int fg_snap_valid;
static _Atomic int fg_prev_ready;
static id<MTLTexture> fg_depth_r32f;
static u64 fg_depth_w, fg_depth_h, fg_depth_fmt, fg_depth_usage;
static id<MTLTexture> fg_motion_snap;
static u64 fg_mv_w, fg_mv_h, fg_mv_fmt, fg_mv_usage;
static id<MTLTexture> fg_prev_color;
static u64 fg_prev_w, fg_prev_h, fg_prev_fmt, fg_prev_usage;
static id<MTLTexture> fg_curr_color;
static u64 fg_curr_w, fg_curr_h, fg_curr_fmt, fg_curr_usage;
static id<MTLTexture> fg_interp_out;
static u64 fg_out_w, fg_out_h, fg_out_fmt, fg_out_usage;
static NSUInteger fg_snap_w, fg_snap_h;
static float fg_snap_mv_sx = 1.0f, fg_snap_mv_sy = 1.0f;
static int fg_snap_depth_rev = 1;
static int fg_snap_reset = 0;
static u64 fg_prev_time_ns;
static double fg_ema_dt = 1.0 / 30.0;
static int fg_need_reset = 1;
static u64 fg_interp_count;
static id<MTLComputePipelineState> fg_depth_pso;
static int fg_depth_pso_failed;

static int mfx_is_depth_format(MTLPixelFormat f)
{
    return f == MTLPixelFormatDepth32Float
        || f == MTLPixelFormatDepth32Float_Stencil8
        || f == MTLPixelFormatDepth16Unorm
        || f == MTLPixelFormatDepth24Unorm_Stencil8;
}

static void mfx_fg_init(void)
{
#if MACBOX_HAVE_MFX_FG
    if (@available(macOS 26.0, *)) {
        if ([MTLFXFrameInterpolatorDescriptor class]) {
            mfx_fg_ok = [MTLFXFrameInterpolatorDescriptor supportsDevice:device] ? 1 : 0;
            mfx_fg_mtl4_ok = [MTLFXFrameInterpolatorDescriptor supportsMetal4FX:device] ? 1 : 0;
        }
    }
#endif
    const char *fg = getenv("MACBOX_METALFX_FG");
    if (fg && fg[0] && strcmp(fg, "0") != 0 && strcasecmp(fg, "false") != 0 && strcasecmp(fg, "off") != 0) {
        if (mfx_fg_ok) {
            mfx_fg_enabled = 1;
            const char *mvs = getenv("MACBOX_METALFX_FG_MV_SCALE");
            if (mvs && mvs[0]) {
                float sx = 0.0f, sy = 0.0f;
                if (sscanf(mvs, "%f,%f", &sx, &sy) == 2) {
                    fg_mv_scale_custom = 1;
                    fg_mv_sx = sx;
                    fg_mv_sy = sy;
                }
            }
            fprintf(stderr, "macbox_metal: MetalFX Frame Interpolation enabled (fg=1, metal4fx=%d, mv_scale=%s)\n",
                    mfx_fg_mtl4_ok, fg_mv_scale_custom ? mvs : "temporal-input-px");
        } else {
            fprintf(stderr, "macbox_metal: MACBOX_METALFX_FG=1 requested but MTLFXFrameInterpolator is unavailable on this OS/GPU; falling back\n");
        }
    }
}

static id<MTLComputePipelineState> mfx_depth_r32f_pipeline(void)
{
    if (fg_depth_pso || fg_depth_pso_failed || !device) return fg_depth_pso;
    static NSString *const src =
        @"#include <metal_stdlib>\n"
        @"using namespace metal;\n"
        @"kernel void depth_to_r32f(\n"
        @"    depth2d<float, access::read> src [[texture(0)]],\n"
        @"    texture2d<float, access::write> dst [[texture(1)]],\n"
        @"    uint2 gid [[thread_position_in_grid]])\n"
        @"{\n"
        @"    if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;\n"
        @"    dst.write(float4(src.read(gid), 0.0f, 0.0f, 1.0f), gid);\n"
        @"}\n";
    NSError *err = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:src options:nil error:&err];
    id<MTLFunction> fn = lib ? [lib newFunctionWithName:@"depth_to_r32f"] : nil;
    fg_depth_pso = fn ? [device newComputePipelineStateWithFunction:fn error:&err] : nil;
    if (!fg_depth_pso) {
        fg_depth_pso_failed = 1;
        fprintf(stderr, "macbox_metal: depth_to_r32f pipeline failed: %s\n",
                err.localizedDescription.UTF8String ?: "?");
    }
    return fg_depth_pso;
}

static id<MTLTexture> mfx_ensure_private_tex(
    __strong id<MTLTexture> *slot, u64 *sw, u64 *sh, u64 *sfmt, u64 *susage,
    NSUInteger w, NSUInteger h, MTLPixelFormat fmt, MTLTextureUsage usage,
    NSMutableArray *cb_retain)
{
    if (*slot && *sw == (u64)w && *sh == (u64)h && *sfmt == (u64)fmt
        && ((*susage & (u64)usage) == (u64)usage)) {
        return *slot;
    }
    if (*slot) {
        if (cb_retain) [cb_retain addObject:*slot];
        leave_residency(*slot);
        *slot = nil;
    }
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                                  width:w
                                                                                 height:h
                                                                              mipmapped:NO];
    td.storageMode = MTLStorageModePrivate;
    td.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    td.usage = usage;
    id<MTLTexture> t = [device newTextureWithDescriptor:td];
    if (!t) return nil;
    make_resident(t);
    *slot = t;
    *sw = (u64)w;
    *sh = (u64)h;
    *sfmt = (u64)fmt;
    *susage = (u64)usage;
    return t;
}

#if MACBOX_HAVE_MFX_FG
API_AVAILABLE(macos(26.0))
static id<MTLFXFrameInterpolator> mfx_get_frame_interpolator(
    MTLPixelFormat color_fmt, MTLPixelFormat depth_fmt, MTLPixelFormat motion_fmt,
    MTLPixelFormat ui_fmt, MTLPixelFormat output_fmt,
    NSUInteger in_w, NSUInteger in_h, NSUInteger out_w, NSUInteger out_h)
{
    if (!mfx_fg_ok || !in_w || !in_h || !out_w || !out_h) return nil;
    int victim = 0;
    u64 oldest = ~0ull;
    for (int i = 0; i < MFX_FG_CACHE_CAP; i++) {
        struct mfx_fg_entry *e = &mfx_fg_cache[i];
        if (e->used && e->color_fmt == (u64)color_fmt && e->depth_fmt == (u64)depth_fmt
            && e->motion_fmt == (u64)motion_fmt && e->ui_fmt == (u64)ui_fmt
            && e->output_fmt == (u64)output_fmt
            && e->in_w == (u64)in_w && e->in_h == (u64)in_h
            && e->out_w == (u64)out_w && e->out_h == (u64)out_h) {
            e->last_use = ++mfx_fg_use_clock;
            return e->failed ? nil : (id<MTLFXFrameInterpolator>)e->interp;
        }
        if (!e->used) { victim = i; oldest = 0; }
        else if (e->last_use < oldest) { oldest = e->last_use; victim = i; }
    }
    MTLFXFrameInterpolatorDescriptor *d = [MTLFXFrameInterpolatorDescriptor new];
    d.colorTextureFormat = color_fmt;
    d.outputTextureFormat = output_fmt;
    d.depthTextureFormat = depth_fmt;
    d.motionTextureFormat = motion_fmt;
    if (ui_fmt != MTLPixelFormatInvalid) d.uiTextureFormat = ui_fmt;
    d.inputWidth = in_w;
    d.inputHeight = in_h;
    d.outputWidth = out_w;
    d.outputHeight = out_h;
    id<MTLFXFrameInterpolator> fg = [d newFrameInterpolatorWithDevice:device];
    struct mfx_fg_entry *slot = &mfx_fg_cache[victim];
    slot->used = 1;
    slot->failed = (fg == nil) ? 1 : 0;
    slot->color_fmt = (u64)color_fmt;
    slot->depth_fmt = (u64)depth_fmt;
    slot->motion_fmt = (u64)motion_fmt;
    slot->ui_fmt = (u64)ui_fmt;
    slot->output_fmt = (u64)output_fmt;
    slot->in_w = (u64)in_w;
    slot->in_h = (u64)in_h;
    slot->out_w = (u64)out_w;
    slot->out_h = (u64)out_h;
    slot->last_use = ++mfx_fg_use_clock;
    slot->interp = fg;
    if (!fg) {
        static _Atomic u64 fg_fail;
        if (atomic_fetch_add(&fg_fail, 1) < 4)
            fprintf(stderr, "macbox_metal: MTLFXFrameInterpolator creation failed (%lux%lu c=%lu d=%lu mv=%lu ui=%lu -> %lux%lu o=%lu)\n",
                    (unsigned long)in_w, (unsigned long)in_h, (unsigned long)color_fmt,
                    (unsigned long)depth_fmt, (unsigned long)motion_fmt, (unsigned long)ui_fmt,
                    (unsigned long)out_w, (unsigned long)out_h, (unsigned long)output_fmt);
        return nil;
    }
    return fg;
}
#endif

static void present_fit_rect(
    id<MTLTexture> src, id<MTLTexture> target,
    MTLViewport *vp, MTLScissorRect *sc, int *letterboxed)
{
    *vp = (MTLViewport){ 0.0, 0.0, (double)target.width, (double)target.height, 0.0, 1.0 };
    *sc = (MTLScissorRect){ 0, 0, target.width, target.height };
    *letterboxed = 0;
    if (src && !present_stretch_enabled()
        && src.width > 0 && src.height > 0 && target.width > 0 && target.height > 0) {
        double sw = (double)src.width, sh = (double)src.height;
        double tw = (double)target.width, th = (double)target.height;
        double scale = fmin(tw / sw, th / sh);
        double vw = floor(sw * scale + 0.5);
        double vh = floor(sh * scale + 0.5);
        if (vw < 1.0) vw = 1.0;
        if (vh < 1.0) vh = 1.0;
        if (vw > tw) vw = tw;
        if (vh > th) vh = th;
        if (fabs(vw - tw) > 1.5 || fabs(vh - th) > 1.5) {
            vp->originX = floor((tw - vw) * 0.5);
            vp->originY = floor((th - vh) * 0.5);
            vp->width = vw;
            vp->height = vh;
            sc->x = (NSUInteger)vp->originX;
            sc->y = (NSUInteger)vp->originY;
            sc->width = (NSUInteger)vp->width;
            sc->height = (NSUInteger)vp->height;
            *letterboxed = 1;
        }
    }
}

// 3: presents frame `frame`: texture `texture` scaled to the drawable, or a
// clear to a colour that moves with the frame number when it is 0. The
// present is committed behind everything submitted before it. `cpu_ns` is
// the time in this call, `waited_ns` the part of it spent waiting for a
// drawable. Every `refit` frames the drawable size follows the window.
struct present_args { u64 frame, refit, texture, overlay, ok, width, height, cpu_ns, waited_ns; };
static NTSTATUS present(void *p)
{
    struct present_args *a = p;
    @autoreleasepool {
        if (!layer) return 0;
        u64 start = now_ns();
        if (a->refit) fit_layer();
        u64 asked = now_ns();
        int want_fg = (mfx_fg_enabled && mfx_fg_ok && a->texture
                       && atomic_load_explicit(&fg_snap_valid, memory_order_acquire)
                       && atomic_load_explicit(&fg_prev_ready, memory_order_acquire));
        id<CAMetalDrawable> drawable_interp = want_fg ? [layer nextDrawable] : nil;
        id<CAMetalDrawable> drawable = [layer nextDrawable];
        a->waited_ns = now_ns() - asked;
        if (!drawable) {
            drawable_interp = nil;
            a->cpu_ns = now_ns() - start;
            return 0;
        }
        id<MTLTexture> target = drawable.texture;
        id<MTLTexture> src = a->texture ? OBJ(a->texture) : nil;
        MTLViewport vp;
        MTLScissorRect sc;
        int letterboxed = 0;
        present_fit_rect(src, target, &vp, &sc, &letterboxed);
        MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = target;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderPipelineState> pipeline = src ? make_present_pipeline() : nil;
        if (!pipeline && fps_overlay_enabled()) make_present_pipeline();
        if (pipeline) {
            if (letterboxed) {
                pass.colorAttachments[0].loadAction = MTLLoadActionClear;
                pass.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 1.0);
            } else {
                pass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
            }
        } else {
            double f = (double)(a->frame % 240) / 240.0;
            pass.colorAttachments[0].loadAction = MTLLoadActionClear;
            pass.colorAttachments[0].clearColor = MTLClearColorMake(0.1 + 0.5 * f, 0.25, 0.6 - 0.5 * f, 1.0);
        }
        // Encoded and committed under the submit lock: Metal orders a fence's
        // waits and updates as they are encoded, so a command buffer must
        // be committed in the order its fence waits were encoded, or one
        // waits for an update committed after it and the queue stalls.
        pthread_mutex_lock(&submit_lock);
        id<MTLTexture> present_src = src;
        int fg_seeded_this_frame = 0;
        int fg_paced_real = 0;
        double fg_pace_dt = 0.0;
        id<MTLTexture> fg_seed_dst = nil;
        if (__builtin_expect(mfx_fg_enabled && mfx_fg_ok, 0)) {
            int has_snap = atomic_exchange_explicit(&fg_snap_valid, 0, memory_order_acq_rel);
            NSUInteger snap_w = fg_snap_w, snap_h = fg_snap_h;
            fg_snap_w = 0;
            fg_snap_h = 0;
            if (has_snap && src && pipeline && fg_depth_r32f && fg_motion_snap) {
#if MACBOX_HAVE_MFX_FG
                if (@available(macOS 26.0, *)) {
                    NSUInteger in_w = snap_w, in_h = snap_h;
                    NSUInteger out_w = src.width, out_h = src.height;
                    id<MTLFXFrameInterpolator> fg = mfx_get_frame_interpolator(
                        src.pixelFormat, MTLPixelFormatR32Float, fg_motion_snap.pixelFormat,
                        MTLPixelFormatInvalid, src.pixelFormat,
                        in_w, in_h, out_w, out_h);
                    if (fg
                        && (fg_depth_r32f.usage & fg.depthTextureUsage) == fg.depthTextureUsage
                        && (fg_motion_snap.usage & fg.motionTextureUsage) == fg.motionTextureUsage) {
                        MTLTextureUsage col_u = MTLTextureUsageShaderRead | fg.colorTextureUsage;
                        MTLTextureUsage out_u = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget | fg.outputTextureUsage;
                        int prev_matches = atomic_load_explicit(&fg_prev_ready, memory_order_acquire)
                            && fg_prev_color != nil
                            && fg_prev_w == (u64)out_w && fg_prev_h == (u64)out_h
                            && fg_prev_fmt == (u64)src.pixelFormat
                            && (fg_prev_usage & (u64)col_u) == (u64)col_u;
                        if (!prev_matches || !drawable_interp) {
                            id<MTLTexture> seed = mfx_ensure_private_tex(
                                &fg_prev_color, &fg_prev_w, &fg_prev_h, &fg_prev_fmt, &fg_prev_usage,
                                out_w, out_h, src.pixelFormat, col_u, nil);
                            if (seed) {
                                fg_seed_dst = seed;
                                fg_seeded_this_frame = 1;
                                atomic_store_explicit(&fg_prev_ready, 1, memory_order_release);
                                fg_need_reset = 1;
                                fg_prev_time_ns = now_ns();
                            } else {
                                atomic_store_explicit(&fg_prev_ready, 0, memory_order_release);
                                fg_need_reset = 1;
                            }
                            drawable_interp = nil;
                        } else {
                            NSMutableArray *fg_retain = [NSMutableArray new];
                            id<MTLTexture> cur_c = mfx_ensure_private_tex(
                                &fg_curr_color, &fg_curr_w, &fg_curr_h, &fg_curr_fmt, &fg_curr_usage,
                                out_w, out_h, src.pixelFormat, col_u, fg_retain);
                            id<MTLTexture> out_c = mfx_ensure_private_tex(
                                &fg_interp_out, &fg_out_w, &fg_out_h, &fg_out_fmt, &fg_out_usage,
                                out_w, out_h, src.pixelFormat, out_u, fg_retain);
                            if (cur_c && out_c) {
                                os_unfair_lock_lock(&residency_lock);
                                commit_residency_locked(0);
                                os_unfair_lock_unlock(&residency_lock);

                                u64 now_fg = now_ns();
                                double elapsed_s = (fg_prev_time_ns > 0 && now_fg > fg_prev_time_ns)
                                    ? (double)(now_fg - fg_prev_time_ns) * 1e-9 : (1.0 / 30.0);
                                fg_prev_time_ns = now_fg;
                                if (elapsed_s > 0.25) {
                                    fg_need_reset = 1;
                                    fg_ema_dt = 1.0 / 30.0;
                                } else {
                                    double clamped_e = elapsed_s < 0.008 ? 0.008 : (elapsed_s > 0.125 ? 0.125 : elapsed_s);
                                    fg_ema_dt = 0.85 * fg_ema_dt + 0.15 * clamped_e;
                                }
                                float dt = (float)elapsed_s;
                                if (dt < 0.008f) dt = 0.008f;
                                if (dt > 0.125f) dt = 0.125f;
                                double half_dt = fg_ema_dt * 0.35;
                                if (half_dt < 0.004) half_dt = 0.004;
                                if (half_dt > 0.014) half_dt = 0.014;

                                // MTLFXFrameInterpolator expects motionVectorScale in inputWidth x inputHeight
                                // pixel units and internally scales to outputWidth x outputHeight.
                                float mv_sx = fg_mv_scale_custom ? fg_mv_sx : fg_snap_mv_sx;
                                float mv_sy = fg_mv_scale_custom ? fg_mv_sy : fg_snap_mv_sy;

                                id<MTLCommandBuffer> cb_interp = [queue commandBuffer];
                                id<MTLBlitCommandEncoder> fg_blit = [cb_interp blitCommandEncoder];
                                [fg_blit waitForFence:fence];
                                if (rfence_armed) {
                                    [fg_blit waitForFence:rfence];
                                    rfence_armed = 0;
                                    render_barrier_pending = 0;
                                }
                                [fg_blit copyFromTexture:src sourceSlice:0 sourceLevel:0
                                            sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(out_w, out_h, 1)
                                               toTexture:cur_c destinationSlice:0 destinationLevel:0
                                       destinationOrigin:MTLOriginMake(0, 0, 0)];
                                [fg_blit updateFence:fence];
                                [fg_blit endEncoding];

                                fg.colorTexture = cur_c;
                                fg.prevColorTexture = fg_prev_color;
                                fg.depthTexture = fg_depth_r32f;
                                fg.motionTexture = fg_motion_snap;
                                fg.uiTexture = nil;
                                fg.uiTextureComposited = NO;
                                fg.outputTexture = out_c;
                                fg.motionVectorScaleX = mv_sx;
                                fg.motionVectorScaleY = mv_sy;
                                // `src` at present() has already been de-jittered by K_TEMPORAL_UPSCALE
                                // (MTLFXTemporalScaler), so pass 0 jitter to MTLFXFrameInterpolator.
                                fg.jitterOffsetX = 0.0f;
                                fg.jitterOffsetY = 0.0f;
                                fg.deltaTime = dt;
                                fg.nearPlane = 0.1f;
                                fg.farPlane = 1000.0f;
                                fg.fieldOfView = 60.0f;
                                fg.aspectRatio = (float)out_w / (float)out_h;
                                fg.shouldResetHistory = (fg_need_reset || fg_snap_reset) ? YES : NO;
                                fg.depthReversed = fg_snap_depth_rev ? YES : NO;
                                fg.fence = fence;
                                [fg encodeToCommandBuffer:cb_interp];
                                fg.colorTexture = nil;
                                fg.prevColorTexture = nil;
                                fg.depthTexture = nil;
                                fg.motionTexture = nil;
                                fg.uiTexture = nil;
                                fg.outputTexture = nil;
                                fg_need_reset = 0;

                                u64 fg_seq = ++fg_interp_count;
                                if (fg_seq == 1) {
                                    fprintf(stderr,
                                            "macbox_metal: MetalFX Frame Generation active (world=%lux%lu fmt=%lu, mv/depth=%lux%lu, mv_scale=%.2f,%.2f, drawable=%lux%lu)\n",
                                            (unsigned long)out_w, (unsigned long)out_h, (unsigned long)src.pixelFormat,
                                            (unsigned long)in_w, (unsigned long)in_h, mv_sx, mv_sy,
                                            (unsigned long)drawable_interp.texture.width, (unsigned long)drawable_interp.texture.height);
                                }

                                id<MTLTexture> itarget = drawable_interp.texture;
                                MTLViewport ivp;
                                MTLScissorRect isc;
                                int iletterboxed = 0;
                                present_fit_rect(out_c, itarget, &ivp, &isc, &iletterboxed);
                                MTLRenderPassDescriptor *ipass = [MTLRenderPassDescriptor renderPassDescriptor];
                                ipass.colorAttachments[0].texture = itarget;
                                ipass.colorAttachments[0].storeAction = MTLStoreActionStore;
                                if (iletterboxed) {
                                    ipass.colorAttachments[0].loadAction = MTLLoadActionClear;
                                    ipass.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 1.0);
                                } else {
                                    ipass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
                                }
                                id<MTLRenderCommandEncoder> ienc = [cb_interp renderCommandEncoderWithDescriptor:ipass];
                                [ienc waitForFence:fence beforeStages:MTLRenderStageFragment];
                                if (iletterboxed) {
                                    [ienc setViewport:ivp];
                                    [ienc setScissorRect:isc];
                                }
                                [ienc setRenderPipelineState:pipeline];
                                [ienc setFragmentTexture:out_c atIndex:0];
                                [ienc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                                if (a->overlay && overlay_pipeline) {
                                    [ienc setRenderPipelineState:overlay_pipeline];
                                    [ienc setFragmentTexture:OBJ(a->overlay) atIndex:0];
                                    [ienc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                                }
                                if (fps_overlay_enabled() && fps_hud_pipeline) {
                                    struct fps_hud_uniform ihud;
                                    fill_fps_hud(&ihud, (float)ivp.width, (float)ivp.height, 2, 1);
                                    [ienc setRenderPipelineState:fps_hud_pipeline];
                                    [ienc setVertexBytes:&ihud length:sizeof(ihud) atIndex:0];
                                    [ienc setFragmentBytes:&ihud length:sizeof(ihud) atIndex:0];
                                    [ienc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
                                }
                                [ienc updateFence:fence afterStages:MTLRenderStageFragment];
                                [ienc endEncoding];

                                [fg_retain addObject:fg];
                                [cb_interp addCompletedHandler:^(id<MTLCommandBuffer> done) {
                                    (void)fg_retain;
                                    if (done.status == MTLCommandBufferStatusError) {
                                        if (error_word) atomic_fetch_add(error_word, 1);
                                        static _Atomic u64 fgsaid;
                                        if (atomic_fetch_add(&fgsaid, 1) < 4)
                                            fprintf(stderr, "macbox_metal: fg interp command buffer failed: code %ld, %s\n",
                                                    (long)done.error.code, done.error.localizedDescription.UTF8String ?: "?");
                                    } else if (gpu_word && done.status == MTLCommandBufferStatusCompleted
                                               && done.GPUEndTime > done.GPUStartTime && (done.GPUEndTime - done.GPUStartTime) < 60.0) {
                                        u64 cb_ns = (u64)((done.GPUEndTime - done.GPUStartTime) * 1e9);
                                        atomic_fetch_add(gpu_word, cb_ns);
                                    }
                                }];
                                [cb_interp presentDrawable:drawable_interp];
                                attach_residency(cb_interp);
                                [cb_interp commit];

                                // Swap fg_prev_color <-> fg_curr_color for O(1) history handoff
                                // and present the already-copied `cur_c` as the paced real frame.
                                present_src = cur_c;
                                id<MTLTexture> tmp_t = fg_prev_color; fg_prev_color = fg_curr_color; fg_curr_color = tmp_t;
                                u64 tmp_u;
                                tmp_u = fg_prev_w; fg_prev_w = fg_curr_w; fg_curr_w = tmp_u;
                                tmp_u = fg_prev_h; fg_prev_h = fg_curr_h; fg_curr_h = tmp_u;
                                tmp_u = fg_prev_fmt; fg_prev_fmt = fg_curr_fmt; fg_curr_fmt = tmp_u;
                                tmp_u = fg_prev_usage; fg_prev_usage = fg_curr_usage; fg_curr_usage = tmp_u;

                                fg_paced_real = 1;
                                fg_pace_dt = half_dt;
                                drawable_interp = nil;
                            } else {
                                drawable_interp = nil;
                            }
                        }
                    } else {
                        drawable_interp = nil;
                    }
                } else {
                    drawable_interp = nil;
                }
#else
                (void)snap_w; (void)snap_h;
                drawable_interp = nil;
#endif
            } else {
                // Frames without a temporal depth/MV snapshot (e.g. menus): reset history.
                atomic_store_explicit(&fg_prev_ready, 0, memory_order_release);
                fg_need_reset = 1;
                drawable_interp = nil;
            }
        }
        id<MTLCommandBuffer> commands = [queue commandBuffer];
        if (__builtin_expect(fg_seeded_this_frame && fg_seed_dst != nil && present_src != nil, 0)) {
            os_unfair_lock_lock(&residency_lock);
            commit_residency_locked(0);
            os_unfair_lock_unlock(&residency_lock);
            id<MTLBlitCommandEncoder> sblit = [commands blitCommandEncoder];
            [sblit waitForFence:fence];
            if (rfence_armed) {
                [sblit waitForFence:rfence];
                rfence_armed = 0;
                render_barrier_pending = 0;
            }
            [sblit copyFromTexture:present_src sourceSlice:0 sourceLevel:0
                      sourceOrigin:MTLOriginMake(0, 0, 0)
                        sourceSize:MTLSizeMake(present_src.width, present_src.height, 1)
                         toTexture:fg_seed_dst destinationSlice:0 destinationLevel:0
                 destinationOrigin:MTLOriginMake(0, 0, 0)];
            [sblit updateFence:fence];
            [sblit endEncoding];
        }
        // `MACBOX_PRESENT_FILTER=metalfx`: the scene plane upscaled to the
        // viewport by MetalFX spatial, then drawn 1:1 by the linear pipeline.
        id<MTLRenderPipelineState> scene_pipeline = pipeline;
        id<MTLTexture> scene_src = present_src;
        if (pipeline && present_src && present_filter_mode() == 2) {
            id<MTLTexture> up = present_mfx_scale(commands, present_src, (NSUInteger)vp.width, (NSUInteger)vp.height, rfence_armed);
            if (up) {
                scene_src = up;
                scene_pipeline = present_pipeline;
            }
        }
        id<MTLRenderCommandEncoder> encoder = [commands renderCommandEncoderWithDescriptor:pass];
        // After every encoder submitted before it, and before the next frame
        // overwrites the presented texture (all untracked).
        [encoder waitForFence:fence beforeStages:MTLRenderStageFragment];
        if (rfence_armed) [encoder waitForFence:rfence beforeStages:MTLRenderStageFragment];
        if (letterboxed) {
            [encoder setViewport:vp];
            [encoder setScissorRect:sc];
        }
        if (pipeline) {
            [encoder setRenderPipelineState:scene_pipeline];
            [encoder setFragmentTexture:scene_src atIndex:0];
            [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            if (a->overlay && overlay_pipeline) {
                [encoder setRenderPipelineState:overlay_pipeline];
                [encoder setFragmentTexture:OBJ(a->overlay) atIndex:0];
                [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            }
        }
        if (fps_overlay_enabled() && fps_hud_pipeline) {
            struct fps_hud_uniform hud;
            fill_fps_hud(&hud, (float)vp.width, (float)vp.height, fg_paced_real ? 0 : 1, fg_paced_real);
            [encoder setRenderPipelineState:fps_hud_pipeline];
            [encoder setVertexBytes:&hud length:sizeof(hud) atIndex:0];
            [encoder setFragmentBytes:&hud length:sizeof(hud) atIndex:0];
            [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
        }
        [encoder updateFence:fence afterStages:MTLRenderStageFragment];
        rfence_armed = 0;
        render_barrier_pending = 0;
        [encoder endEncoding];
        int st_on = stats_enabled();
        u64 shown = a->frame;
        double committed = CACurrentMediaTime(), prev_committed = last_commit_at;
        last_commit_at = committed;
        [commands addCompletedHandler:^(id<MTLCommandBuffer> done) {
            if (st_on && done.status == MTLCommandBufferStatusCompleted && done.GPUEndTime > done.GPUStartTime)
                note_gpu_gap(done, "the present of frame", shown, committed, prev_committed);
            if (done.status == MTLCommandBufferStatusError) {
                static _Atomic u64 psaid;
                if (atomic_fetch_add(&psaid, 1) < 4)
                    fprintf(stderr, "macbox_metal: present command buffer failed: code %ld, %s\n",
                            (long)done.error.code, done.error.localizedDescription.UTF8String ?: "?");
            }
        }];
        // Present pacing and on-screen times (MACBOX_PRESENT_PACE,
        // MACBOX_PRESENT_TIMES; native Mac window block).
        double mac_pace_dt = fg_paced_real ? 0.0 : present_pace_interval(committed);
        if (present_times_enabled()) {
            double target = fg_paced_real ? fg_pace_dt : mac_pace_dt;
            [drawable addPresentedHandler:^(id<MTLDrawable> shown_drawable) {
                present_times_note(shown_drawable.presentedTime, target);
            }];
        }
        if (fg_paced_real) {
            [commands presentDrawable:drawable afterMinimumDuration:fg_pace_dt];
        } else if (mac_pace_dt > 0.0) {
            [commands presentDrawable:drawable afterMinimumDuration:mac_pace_dt];
        } else {
            [commands presentDrawable:drawable];
        }
        attach_residency(commands);
        [commands commit];
        os_unfair_lock_lock(&residency_lock);
        {
            u64 r0 = stats_enabled() ? now_ns() : 0;
            if (commit_residency_locked((a->frame & 31) == 0 ? 1 : 64) && stats_enabled()) {
                gstats.res_commits++;
                gstats.res_commit_ns += now_ns() - r0;
            }
        }
        os_unfair_lock_unlock(&residency_lock);
        stats_maybe_report_locked();
        pthread_mutex_unlock(&submit_lock);
        a->width = target.width;
        a->height = target.height;
        a->cpu_ns = now_ns() - start;
        a->ok = 1;
    }
    return 0;
}

// Wine implements MEM_WRITE_WATCH by keeping untouched pages at Mach
// VM_PROT_READ while VirtualQuery reports PAGE_READWRITE (and
// VirtualProtect(PAGE_READWRITE) leaves VPROT_WRITEWATCH pages
// VM_PROT_READ). On Apple Silicon, newBufferWithBytesNoCopy maps
// VM_PROT_READ pages read-only in the GPU MMU, so a GPU write there
// faults. Lift any writable-max read-only Mach subregions before
// wrapping so every page receives a read-write GPU mapping.
// Returns how many subregions it lifted.
static int lift_readonly(u64 va, u64 len)
{
    int lifted = 0;
    mach_vm_address_t cur = (mach_vm_address_t)va;
    mach_vm_address_t end = cur + (mach_vm_address_t)len;
    natural_t depth = 0;
    while (cur < end) {
        mach_vm_address_t reg_addr = cur;
        mach_vm_size_t reg_size = 0;
        vm_region_submap_info_data_64_t info;
        mach_msg_type_number_t count = VM_REGION_SUBMAP_INFO_COUNT_64;
        kern_return_t kr = mach_vm_region_recurse(mach_task_self(), &reg_addr, &reg_size, &depth,
                                                  (vm_region_recurse_info_t)&info, &count);
        if (kr != KERN_SUCCESS || reg_size == 0) break;
        if (info.is_submap) {
            depth++;
            continue;
        }
        if (reg_addr >= end) break;
        mach_vm_address_t seg_start = reg_addr > cur ? reg_addr : cur;
        mach_vm_address_t seg_end = reg_addr + reg_size;
        if (seg_end > end) seg_end = end;
        if (seg_end <= cur) break;
        if ((info.protection & VM_PROT_READ) && !(info.protection & VM_PROT_WRITE)
            && (info.max_protection & VM_PROT_WRITE)) {
            if (mach_vm_protect(mach_task_self(), seg_start, seg_end - seg_start, FALSE,
                                info.protection | VM_PROT_WRITE) == KERN_SUCCESS)
                lifted++;
        }
        cur = seg_end;
        depth = 0;
    }
    return lifted;
}

// 4: wraps PE memory [va, va + len) as a shared, untracked Metal buffer with
// no copy, and makes it resident. Both ends must be page-aligned.
struct wrap_args { u64 va, len, ok, handle, gpu; };
enum { WRAP_RETRIES = 2 };
static NTSTATUS wrap(void *p)
{
    struct wrap_args *a = p;
    @autoreleasepool {
        // Wine's write watch can set pages read-only again on another
        // thread between the lift and the wrap, and newBufferWithBytesNoCopy
        // then refuses the range; lift again and retry.
        lift_readonly(a->va, a->len);
        id<MTLBuffer> b = [device newBufferWithBytesNoCopy:(void *)(uintptr_t)a->va length:a->len
                                                    options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked
                                                deallocator:nil];
        for (int k = 1; !b && k <= WRAP_RETRIES; k++) {
            int lifted = lift_readonly(a->va, a->len);
            b = [device newBufferWithBytesNoCopy:(void *)(uintptr_t)a->va length:a->len
                                         options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked
                                     deallocator:nil];
            static _Atomic u64 retry_said;
            if (atomic_fetch_add(&retry_said, 1) < 16) {
                fprintf(stderr, "macbox_metal: wrap retry %d of %d (%d read-only subregions lifted again): %s\n",
                        k, WRAP_RETRIES, lifted, b ? "made" : "still refused");
            }
            if (!b && lifted == 0) break;
        }
        if (!b) {
            if (atomic_fetch_add(&wrap_refused_total, 1) < 4) {
                char why[96];
                snprintf(why, sizeof(why), "a refused wrap (va=0x%llx len=%llu)", a->va, a->len);
                say_memory(why);
            }
            return 0;
        }
        b.label = WRAP_LABEL;
        make_resident_in(b, 1);
        atomic_fetch_add(&res_wrap_cnt, 1);
        atomic_fetch_add(&res_wrap_bytes, (u64)b.allocatedSize);
        a->handle = hand_out(b);
        a->gpu = b.gpuAddress;
        a->ok = 1;
    }
    return 0;
}

// 5: releases a handle (any object this library handed out); a buffer or
// texture also leaves the residency set.
static void prune_empty_tex_heaps(void);
struct release_args { u64 handle; };
static int sp_is_sparse(id object, int release);
// Sparse textures released since sparse_prepare last committed the churn
// residency set's removals (see there).
static _Atomic u64 sp_released_uncommitted;
static NTSTATUS release_handle(void *p)
{
    struct release_args *a = p;
    @autoreleasepool {
        id object = (__bridge_transfer id)(void *)(uintptr_t)a->handle;
        // Heap-backed resources stay resident via their owning MTLHeap, and
        // texture/buffer views stay resident via their parent; none of them
        // are added to or removed from the residency set individually.
        int from_heap = [object conformsToProtocol:@protocol(MTLResource)] && [(id<MTLResource>)object heap] != nil;
        // A physical section's buffer fills a placement heap of its own
        // (`make_buffer` flags & 2): the heap leaves the set with it.
        if (from_heap && [object conformsToProtocol:@protocol(MTLBuffer)]) {
            id<MTLHeap> ph = [(id<MTLBuffer>)object heap];
            if (ph.type == MTLHeapTypePlacement && [(id<MTLBuffer>)object length] == ph.size) {
                atomic_fetch_sub(&res_sbuf_cnt, 1);
                atomic_fetch_sub(&res_sbuf_bytes, (u64)ph.size);
                leave_residency(ph);
            }
        }
        int is_view = [object conformsToProtocol:@protocol(MTLTexture)]
            && ([(id<MTLTexture>)object parentTexture] != nil || [(id<MTLTexture>)object buffer] != nil);
        if (!from_heap && !is_view && [object conformsToProtocol:@protocol(MTLAllocation)]) {
            u64 sz = (u64)[(id<MTLAllocation>)object allocatedSize];
            if (sp_is_sparse(object, 1)) {
                // counted by the sparse textures' own statistics
                atomic_fetch_add(&sp_released_uncommitted, 1);
            } else if ([object conformsToProtocol:@protocol(MTLTexture)]) {
                atomic_fetch_sub(&res_stex_cnt, 1);
                atomic_fetch_sub(&res_stex_bytes, sz);
            } else if ([object conformsToProtocol:@protocol(MTLBuffer)]) {
                if ([(id<MTLBuffer>)object label] == WRAP_LABEL) {
                    atomic_fetch_sub(&res_wrap_cnt, 1);
                    atomic_fetch_sub(&res_wrap_bytes, sz);
                } else {
                    atomic_fetch_sub(&res_sbuf_cnt, 1);
                    atomic_fetch_sub(&res_sbuf_bytes, sz);
                }
            }
            leave_residency(object);
        }
        object = nil;
        if (from_heap) {
            static _Atomic u64 heap_releases = 0;
            if ((atomic_fetch_add(&heap_releases, 1) & 63) == 63)
                prune_empty_tex_heaps();
        }
    }
    return 0;
}

// The converter's C API (Apple's Metal shader converter), loaded at run time
// from MACBOX_MSC_LIB. The shader's DXIL container carries its root
// signature, which the converter honours.
typedef struct IRCompiler IRCompiler;
typedef struct IRObject IRObject;
typedef struct IRError IRError;
typedef struct IRMetalLibBinary IRMetalLibBinary;
typedef struct IRShaderReflection IRShaderReflection;
static struct {
    IRCompiler *(*CompilerCreate)(void);
    void (*CompilerDestroy)(IRCompiler *);
    IRObject *(*ObjectCreateFromDXIL)(const uint8_t *, size_t, int);
    IRObject *(*CompileAndLink)(IRCompiler *, const char *, const IRObject *, IRError **);
    int (*ObjectStage)(const IRObject *);
    IRMetalLibBinary *(*LibCreate)(void);
    bool (*ObjectLib)(const IRObject *, int, IRMetalLibBinary *);
    size_t (*LibSize)(const IRMetalLibBinary *);
    size_t (*LibBytes)(const IRMetalLibBinary *, uint8_t *);
    void (*LibDestroy)(IRMetalLibBinary *);
    uint32_t (*ErrorCode)(const IRError *);
    void (*ErrorDestroy)(IRError *);
    IRShaderReflection *(*ReflCreate)(void);
    bool (*ObjectRefl)(const IRObject *, int, IRShaderReflection *);
    const char *(*ReflEntry)(const IRShaderReflection *);
    const char *(*ReflJSON)(const IRShaderReflection *);
    void (*ReflReleaseString)(const char *);
    void (*ReflDestroy)(IRShaderReflection *);
    void (*ObjectDestroy)(IRObject *);
    // Geometry emulation; may be missing (then kind 3 pipelines are refused).
    void (*EnableEmulation)(IRCompiler *, bool);
    void (*HasGeometryShader)(IRCompiler *, bool);
    void (*InputTopology)(IRCompiler *, int);
    // Dual-source blending (IRDualSourceBlendingConfiguration); may be missing.
    void (*DualSource)(IRCompiler *, int);
    // The settings D3DMetal makes (`configure`); each may be missing.
    void (*CompatibilityFlags)(IRCompiler *, uint64_t);
    void (*MinimumFamily)(IRCompiler *, int);
    void (*Yield)(IRCompiler *, bool, int, uint16_t, uint16_t);
    void (*GloballyCoherent)(IRCompiler *, bool);
    void (*FP64Emulation)(IRCompiler *, bool);
    void (*FloatToUnorm)(IRCompiler *, bool);
    void (*PayloadReadWA)(IRCompiler *, bool);
    void (*ShaderDetection)(IRCompiler *, bool);
} ir;
static pthread_mutex_t converter_lock = PTHREAD_MUTEX_INITIALIZER;

static int load_converter(char *err, size_t errlen)
{
    pthread_mutex_lock(&converter_lock);
    int ok = ir.CompilerCreate != NULL;
    if (!ok) {
        const char *path = getenv("MACBOX_MSC_LIB");
        void *h = path ? dlopen(path, RTLD_NOW | RTLD_LOCAL) : NULL;
        ok = h != NULL;
        if (!h) snprintf(err, errlen, "dlopen %s: %s", path ? path : "(MACBOX_MSC_LIB unset)", dlerror());
#define SYM(field, name) if (ok && !(*(void **)&ir.field = dlsym(h, name))) { snprintf(err, errlen, "missing %s", name); ok = 0; }
        SYM(CompilerDestroy, "IRCompilerDestroy")
        SYM(ObjectCreateFromDXIL, "IRObjectCreateFromDXIL") SYM(CompileAndLink, "IRCompilerAllocCompileAndLink")
        SYM(ObjectStage, "IRObjectGetMetalIRShaderStage") SYM(LibCreate, "IRMetalLibBinaryCreate")
        SYM(ObjectLib, "IRObjectGetMetalLibBinary") SYM(LibSize, "IRMetalLibGetBytecodeSize")
        SYM(LibBytes, "IRMetalLibGetBytecode") SYM(LibDestroy, "IRMetalLibBinaryDestroy")
        SYM(ErrorCode, "IRErrorGetCode") SYM(ErrorDestroy, "IRErrorDestroy")
        SYM(ReflCreate, "IRShaderReflectionCreate") SYM(ObjectRefl, "IRObjectGetReflection")
        SYM(ReflEntry, "IRShaderReflectionGetEntryPointFunctionName") SYM(ReflDestroy, "IRShaderReflectionDestroy")
        SYM(ReflJSON, "IRShaderReflectionCopyJSONString") SYM(ReflReleaseString, "IRShaderReflectionReleaseString")
        SYM(ObjectDestroy, "IRObjectDestroy")
        if (ok) {
            *(void **)&ir.EnableEmulation = dlsym(h, "IRCompilerEnableGeometryAndTessellationEmulation");
            *(void **)&ir.HasGeometryShader = dlsym(h, "IRCompilerSetHasGeometryShader");
            *(void **)&ir.InputTopology = dlsym(h, "IRCompilerSetInputTopology");
            *(void **)&ir.DualSource = dlsym(h, "IRCompilerSetDualSourceBlendingConfiguration");
            *(void **)&ir.CompatibilityFlags = dlsym(h, "IRCompilerSetCompatibilityFlags");
            *(void **)&ir.MinimumFamily = dlsym(h, "IRCompilerSetMinimumGPUFamily");
            // C++ entries of the converter D3DMetal ships, by their mangled names.
            *(void **)&ir.Yield = dlsym(h, "_Z21IRCompilerEnableYieldP10IRCompilerb17DXIL2AIRYieldModett");
            *(void **)&ir.GloballyCoherent = dlsym(h, "_Z33IRCompilerSupportGloballyCoherentP10IRCompilerb");
            *(void **)&ir.FP64Emulation = dlsym(h, "_Z29IRCompilerEnableFP64EmulationP10IRCompilerb");
            *(void **)&ir.FloatToUnorm = dlsym(h, "_Z27IRCompilerPatchFloatToUnormP10IRCompilerb");
            *(void **)&ir.PayloadReadWA = dlsym(h, "_Z32IRCompilerEnableGOSPayloadReadWAP10IRCompilerb");
            *(void **)&ir.ShaderDetection = dlsym(h, "_Z31IRCompilerEnableShaderDetectionP10IRCompilerb");
        }
        // Last: the other calls test this one to know the table is whole.
        SYM(CompilerCreate, "IRCompilerCreate")
#undef SYM
    }
    pthread_mutex_unlock(&converter_lock);
    return ok;
}

static int fast_ir_mode(void)
{
    static int mode = -1;
    if (mode < 0) {
        const char *v = getenv("MACBOX_METAL_FAST_IR");
        mode = (v && v[0]) ? atoi(v) : 1;
    }
    return mode;
}

static uint64_t ir_compat_flags(void)
{
    // MACBOX_METAL_IR_FLAGS: the exact compatibility flags, for A/B checks.
    static int have_override = -1;
    static uint64_t override_flags;
    if (have_override < 0) {
        const char *v = getenv("MACBOX_METAL_IR_FLAGS");
        have_override = v && v[0];
        if (have_override) override_flags = strtoull(v, NULL, 0);
    }
    if (have_override) return override_flags;
    int family = gpu_family;
    int fast = fast_ir_mode();
    // Bounds check 1, positions inf to NaN 2, minimum LOD clamp 4, LOD bias 8
    // (below Apple 10), position invariance 16, sample NaN to zero 32 (below
    // Apple 10), D3DMetal's 0x80 and 0x100 (below Apple 8 only), and 0x600.
    // Bit 0x100 is omitted on Apple 8/9 GPUs where it causes flat-colour panels
    // and zeroed deferred lighting/sky HDR outputs.
    uint64_t flags = 1 | 2 | 4 | 16 | 0x80 | 0x600;
    if (family < 1010) flags |= 8 | 32;
    if (family < 1008) flags |= 0x100;
    // Local: an M1 Pro (Apple 7) drew flat colours with LOD bias 8 and 0x100, as gdkrt did.
    // 0x100 is the bit Apple 8/9 already drop for flat-colour panels; 8 makes converted
    // shaders apply each sampler's MipLODBias (Metal samplers have none), and without it
    // a title's negative bias is lost and textures sample coarser mips (blurry, blocky).
    // Below Apple 8: 0x100 off unless MACBOX_METAL_EXTRA_FLAGS=1; 8 stays on unless
    // MACBOX_METAL_APPLE7_LOD_BIAS=0 (the old local behaviour, both off).
    if (family < 1008) {
        const char *e = getenv("MACBOX_METAL_EXTRA_FLAGS");
        if (!(e && e[0] == '1')) {
            const char *b = getenv("MACBOX_METAL_APPLE7_LOD_BIAS");
            flags &= ~(uint64_t)((b && b[0] == '0') ? (8 | 0x100) : 0x100);
        }
    }
    // Fast IR 1 drops the bounds checks; it keeps sample NaN to zero (32), so a
    // NaN texel filters to 0 as on the console instead of spreading NaN through
    // HDR, bloom and temporal history, unless MACBOX_METAL_FAST_IR_NAN=0.
    if (fast >= 1) {
        const char *n = getenv("MACBOX_METAL_FAST_IR_NAN");
        flags &= ~(uint64_t)((n && n[0] == '0') ? (1 | 32) : 1);
    }
    if (fast >= 2) flags &= ~(uint64_t)(2 | 16 | 32 | 0x100);
    return flags;
}

// MACBOX_METAL_BOUNDS_SHADERS (upstream #106): programs whose bounds checks
// stay whatever MACBOX_METAL_FAST_IR drops (a caller asks for it with bit 32 of
// a compute pipeline's kind), by a hash of their DXIL. Flag 1 is the
// converter's bounds checks.
static u64 dxil_hash(u64 dxil, u64 len)
{
    const uint8_t *p = (const uint8_t *)(uintptr_t)dxil;
    u64 h = 14695981039346656037ull;
    for (u64 i = 0; i < len && i < 4096; i++) { h ^= p[i]; h *= 1099511628211ull; }
    return h ^ (len * 1099511628211ull);
}
static u64 bounds_checked[256];
static _Atomic int n_bounds_checked;
static uint64_t ir_checked(u64 dxil, u64 len)
{
    int n = atomic_load(&n_bounds_checked);
    if (!n) return 0;
    u64 h = dxil_hash(dxil, len);
    for (int i = 0; i < n; i++) if (bounds_checked[i] == h) return 1;
    return 0;
}

// Configure the shader converter with bounds checks, loop yield on Apple 9/10,
// globally coherent views, FP64 emulation, and family workarounds for the
// highest GPU family supported by the device (up to Apple 10). `extra`: flags
// on top (`ir_checked`).
static void configure(IRCompiler *compiler, uint64_t extra)
{
    int family = gpu_family;
    int fast = fast_ir_mode();
    int yield = (fast == 0) && (family == 1009 || family == 1010);
    uint64_t flags = ir_compat_flags() | extra;
    if (ir.CompatibilityFlags) ir.CompatibilityFlags(compiler, flags);
    if (ir.MinimumFamily) ir.MinimumFamily(compiler, family);
    if (ir.Yield) ir.Yield(compiler, yield, yield ? 3 : 0, yield ? 128 : 0, yield ? 2048 : 0);
    if (ir.GloballyCoherent) ir.GloballyCoherent(compiler, fast >= 2 ? 0 : 1);
    if (ir.FP64Emulation) ir.FP64Emulation(compiler, fast >= 2 ? 0 : 1);
    if (ir.FloatToUnorm) ir.FloatToUnorm(compiler, 1);
    if (ir.PayloadReadWA) ir.PayloadReadWA(compiler, 1);
    if (ir.ShaderDetection) ir.ShaderDetection(compiler, family >= 1008);
}

// How convert() takes a program: by itself, or as one of the converter's
// geometry emulation: a vertex program feeding a geometry program (its
// object function) or the geometry program (a mesh function).
enum { PLAIN = 0, EMULATED_VERTEX = 1, EMULATED_GEOMETRY = 2 };

// The attribute index the converter gave vertex input `name` (its
// "vertex_inputs" entry's "index"), or -1 if the program reads no such input.
static long vertex_input_index(NSString *json, const char *name)
{
    const char *text = json.UTF8String;
    const char *start = text ? strstr(text, "\"vertex_inputs\":[") : NULL;
    if (!start) return -1;
    const char *end = strchr(start, ']');
    char key[64];
    snprintf(key, sizeof(key), "\"name\":\"%s\"", name);
    const char *at = strstr(start, key);
    if (!at || (end && at > end)) return -1;
    const char *object = at;
    while (object > start && *object != '{') object--;
    const char *index = strstr(object, "\"index\":");
    return index && index < at ? strtol(index + 8, NULL, 10) : -1;
}

// "name":number in a reflection's text, else `otherwise`.
static long number(NSString *json, const char *name, long otherwise)
{
    const char *text = json.UTF8String;
    char key[96];
    snprintf(key, sizeof(key), "\"%s\":", name);
    const char *at = text ? strstr(text, key) : NULL;
    long value;
    return at && sscanf(at + strlen(key), "%ld", &value) == 1 ? value : otherwise;
}

static NSString *ir_cache_key(u64 dxil, u64 len, int mode, int dual)
{
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    uint32_t hdr[3] = {(uint32_t)mode, (uint32_t)dual, (uint32_t)gpu_family};
    CC_SHA256_Update(&ctx, hdr, sizeof(hdr));
    uint64_t flags = ir_compat_flags() | ir_checked(dxil, len);
    CC_SHA256_Update(&ctx, &flags, sizeof(flags));
    int fast = fast_ir_mode();
    if (fast) {
        uint32_t fv = (uint32_t)fast;
        CC_SHA256_Update(&ctx, &fv, sizeof(fv));
    }
    CC_SHA256_Update(&ctx, (const void *)(uintptr_t)dxil, (CC_LONG)len);
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &ctx);
    char hex[CC_SHA256_DIGEST_LENGTH * 2 + 1];
    static const char d[] = "0123456789abcdef";
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; i++) {
        hex[i * 2] = d[digest[i] >> 4];
        hex[i * 2 + 1] = d[digest[i] & 15];
    }
    hex[CC_SHA256_DIGEST_LENGTH * 2] = 0;
    return [NSString stringWithUTF8String:hex];
}

static void on_big_stack(void (^body)(void));

// Converts one DXIL container (carrying its root signature) to a Metal
// function; with `json`, the converter's reflection as text. The emulated
// programs are specialized with the vertex program's output size,
// `*vertex_output` (the vertex program sets it). A pixel program for
// dual-source blending (`dual`) writes its second target as the first
// target's second source. Uses an in-memory and on-disk IR cache; only
// cache misses invoke `libmetalirconverter` (on a big stack).
// mac (gdk-shader `emit::msl`, MACBOX_SHADER_BACKEND=msl): a translated
// compute container's MSL0 part, when the host has put the root
// arguments' offsets in its source (flags bit 0): four words (magic, flags,
// thread-group size), then the source.
static int msl_part(u64 dxil, u64 len, const char **src, size_t *src_len, uint32_t threads[3])
{
    const uint8_t *p = (const uint8_t *)(uintptr_t)dxil;
    if (len < 32 || memcmp(p, "DXBC", 4)) return 0;
    uint32_t count;
    memcpy(&count, p + 28, 4);
    for (uint32_t i = 0; i < count && 32 + 4 * (u64)i + 4 <= len; i++) {
        uint32_t at, size;
        memcpy(&at, p + 32 + 4 * i, 4);
        if ((u64)at + 8 > len) return 0;
        memcpy(&size, p + at + 4, 4);
        if ((u64)at + 8 + size > len || memcmp(p + at, "MSL0", 4) || size < 20) continue;
        const uint8_t *d = p + at + 8;
        uint32_t flags;
        memcpy(&flags, d + 4, 4);
        if (!(flags & 1) || memcmp(d, "MSL0", 4)) return 0;
        memcpy(threads, d + 8, 12);
        *src = (const char *)(d + 20);
        *src_len = size - 20;
        return 1;
    }
    return 0;
}

// The function an MSL0 part's source compiles to (safe math: no fast-math
// flags on plain operations, as the converter's output has none; the source
// names its fast math functions itself), from an in-memory cache by the
// source's hash; with `json` the thread-group size as the converter's
// reflection gives it.
static id<MTLFunction> compile_msl(const char *src, size_t src_len, const uint32_t threads[3], char *err, size_t errlen, NSString **json)
{
    static os_unfair_lock lock = OS_UNFAIR_LOCK_INIT;
    static NSMutableDictionary<NSString *, id<MTLLibrary>> *cache;
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(src, (CC_LONG)src_len, digest);
    NSString *key = [[NSData dataWithBytes:digest length:sizeof(digest)] base64EncodedStringWithOptions:0];
    os_unfair_lock_lock(&lock);
    if (!cache) cache = [NSMutableDictionary dictionary];
    id<MTLLibrary> library = cache[key];
    os_unfair_lock_unlock(&lock);
    if (!library) {
        NSString *source = [[NSString alloc] initWithBytes:src length:src_len encoding:NSUTF8StringEncoding];
        MTLCompileOptions *o = [MTLCompileOptions new];
        if (@available(macOS 15.0, *)) {
            o.mathMode = MTLMathModeSafe;
            o.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        }
        o.languageVersion = MTLLanguageVersion3_2;
        NSError *e = nil;
        library = source ? [device newLibraryWithSource:source options:o error:&e] : nil;
        if (!library) {
            snprintf(err, errlen, "MSL: %s", e.localizedDescription.UTF8String ?: "not UTF-8");
            return nil;
        }
        os_unfair_lock_lock(&lock);
        if (cache.count >= 512) [cache removeAllObjects];
        cache[key] = library;
        os_unfair_lock_unlock(&lock);
    }
    if (json) *json = [NSString stringWithFormat:@"{\"tg_size\":[%u,%u,%u]}", threads[0], threads[1], threads[2]];
    id<MTLFunction> f = [library newFunctionWithName:@"macbox_main"];
    if (!f) snprintf(err, errlen, "MSL: no macbox_main");
    return f;
}

static id<MTLFunction> convert_as(u64 dxil, u64 len, int mode, long *vertex_output, int dual, char *err, size_t errlen, NSString **json)
{
    static const uint32_t IR_MAGIC = 0x564D4952u; // "VMIR"
    {
        const char *src;
        size_t src_len;
        uint32_t threads[3];
        if (mode == PLAIN && msl_part(dxil, len, &src, &src_len, threads))
            return compile_msl(src, src_len, threads, err, errlen, json);
    }
    NSString *key = ir_cache_key(dxil, len, mode, dual);
    id<MTLLibrary> library = nil;
    NSString *entry = nil, *reflected = nil;

    // 1. In-memory IR cache lookup.
    os_unfair_lock_lock(&ir_cache_lock);
    NSArray *cached = ir_cache[key];
    os_unfair_lock_unlock(&ir_cache_lock);
    if (cached) {
        library = cached[0];
        entry = cached[1];
        NSString *r = cached[2];
        reflected = r.length ? r : nil;
    }

    // 2. On-disk IR cache lookup.
    NSString *file_path = (!library && ir_cache_dir) ? [ir_cache_dir stringByAppendingPathComponent:[key stringByAppendingString:@".ir"]] : nil;
    if (!library && file_path) {
        NSData *blob = [NSData dataWithContentsOfFile:file_path];
        if (blob.length >= 16) {
            const uint8_t *p = (const uint8_t *)blob.bytes;
            uint32_t h[4];
            memcpy(h, p, 16);
            if (h[0] == IR_MAGIC && (size_t)16 + h[1] + h[2] + h[3] == blob.length && h[1] > 0 && h[3] > 0) {
                NSString *e_str = [[NSString alloc] initWithBytes:p + 16 length:h[1] encoding:NSUTF8StringEncoding];
                NSString *j_str = h[2] ? [[NSString alloc] initWithBytes:p + 16 + h[1] length:h[2] encoding:NSUTF8StringEncoding] : nil;
                dispatch_data_t data = dispatch_data_create(p + 16 + h[1] + h[2], h[3], NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
                NSError *lib_err = nil;
                id<MTLLibrary> lib = [device newLibraryWithData:data error:&lib_err];
                if (lib && e_str) {
                    library = lib;
                    entry = e_str;
                    reflected = j_str;
                    os_unfair_lock_lock(&ir_cache_lock);
                    if (ir_cache_dir && ir_cache.count >= 512) [ir_cache removeAllObjects];
                    ir_cache[key] = @[library, entry, reflected ?: @""];
                    os_unfair_lock_unlock(&ir_cache_lock);
                }
            }
        }
    }

    // 3. Cache miss: run Apple's DXIL-to-Metal-IR converter.
    if (!library) {
        if (!load_converter(err, errlen)) return nil;
        IRCompiler *compiler = ir.CompilerCreate();
        configure(compiler, ir_checked(dxil, len));
        if (dual) {
            if (!ir.DualSource) {
                snprintf(err, errlen, "this converter has no dual-source blending");
                ir.CompilerDestroy(compiler);
                return nil;
            }
            // IRDualSourceBlendingConfigurationForceEnabled.
            ir.DualSource(compiler, 1);
        }
        if (mode != PLAIN) {
            if (!ir.EnableEmulation || !ir.HasGeometryShader || !ir.InputTopology) {
                snprintf(err, errlen, "this converter has no geometry emulation");
                ir.CompilerDestroy(compiler);
                return nil;
            }
            ir.EnableEmulation(compiler, true);
            if (mode == EMULATED_VERTEX) {
                ir.HasGeometryShader(compiler, true);
                // Triangles: the only input the recorder feeds a geometry program.
                ir.InputTopology(compiler, 3);
            }
        }
        IRObject *in = ir.ObjectCreateFromDXIL((const uint8_t *)(uintptr_t)dxil, len, 0);
        __block IRError *e = NULL;
        __block IRObject *out = NULL;
        if (in) {
            on_big_stack(^{
                out = ir.CompileAndLink(compiler, NULL, in, &e);
            });
        }
        if (!out) {
            snprintf(err, errlen, "the converter refused it (error %u)", e ? ir.ErrorCode(e) : 0);
            if (e) ir.ErrorDestroy(e);
            if (in) ir.ObjectDestroy(in);
            ir.CompilerDestroy(compiler);
            return nil;
        }
        int stage = ir.ObjectStage(out);
        IRMetalLibBinary *lib = ir.LibCreate();
        NSMutableData *bytes = nil;
        if (ir.ObjectLib(out, stage, lib)) {
            bytes = [NSMutableData dataWithLength:ir.LibSize(lib)];
            ir.LibBytes(lib, bytes.mutableBytes);
        }
        entry = @"main";
        IRShaderReflection *r = ir.ReflCreate();
        if (ir.ObjectRefl(out, stage, r)) {
            if (ir.ReflEntry(r)) entry = [NSString stringWithUTF8String:ir.ReflEntry(r)];
            // Always capture reflection JSON so cache hits serve any caller needing it.
            const char *text = ir.ReflJSON(r);
            if (text) {
                reflected = [NSString stringWithUTF8String:text];
                ir.ReflReleaseString(text);
            }
        }
        ir.ReflDestroy(r);
        ir.LibDestroy(lib);
        ir.ObjectDestroy(out);
        ir.ObjectDestroy(in);
        ir.CompilerDestroy(compiler);
        if (!bytes) {
            snprintf(err, errlen, "no metallib for stage %d", stage);
            return nil;
        }
        NSError *lib_err = nil;
        dispatch_data_t data = dispatch_data_create(bytes.bytes, bytes.length, NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        library = [device newLibraryWithData:data error:&lib_err];
        if (!library) {
            snprintf(err, errlen, "newLibraryWithData: %s", lib_err.localizedDescription.UTF8String ?: "?");
            return nil;
        }
        os_unfair_lock_lock(&ir_cache_lock);
        if (ir_cache_dir && ir_cache.count >= 512) [ir_cache removeAllObjects];
        ir_cache[key] = @[library, entry, reflected ?: @""];
        os_unfair_lock_unlock(&ir_cache_lock);
        if (file_path) {
            NSData *e_data = [entry dataUsingEncoding:NSUTF8StringEncoding];
            NSData *j_data = reflected ? [reflected dataUsingEncoding:NSUTF8StringEncoding] : [NSData data];
            uint32_t h[4] = {IR_MAGIC, (uint32_t)e_data.length, (uint32_t)j_data.length, (uint32_t)bytes.length};
            NSMutableData *out_blob = [NSMutableData dataWithCapacity:16 + e_data.length + j_data.length + bytes.length];
            [out_blob appendBytes:h length:16];
            [out_blob appendData:e_data];
            [out_blob appendData:j_data];
            [out_blob appendData:bytes];
            NSString *tmp = [NSString stringWithFormat:@"%@.tmp.%d.%llu", file_path, (int)getpid(), (u64)(uintptr_t)pthread_self()];
            if (external_cache_path(tmp) && external_cache_path(file_path) && [out_blob writeToFile:tmp atomically:YES]) {
                rename(tmp.UTF8String, file_path.UTF8String);
            } else {
                unlink(tmp.UTF8String);
            }
        }
    }

    if (json) *json = reflected;
    NSError *error = nil;
    if (mode == PLAIN) {
        id<MTLFunction> function = [library newFunctionWithName:entry];
        if (!function) snprintf(err, errlen, "no function: %s", error.localizedDescription.UTF8String ?: "");
        return function;
    }
    if (mode == EMULATED_VERTEX) {
        *vertex_output = number(reflected, "vertex_output_size_in_bytes", 0);
        entry = [entry stringByAppendingString:@".dxil_irconverter_object_shader"];
    }
    MTLFunctionConstantValues *constants = [MTLFunctionConstantValues new];
    bool tessellation = false;
    int size = (int)*vertex_output;
    [constants setConstantValue:&tessellation type:MTLDataTypeBool withName:@"tessellationEnabled"];
    [constants setConstantValue:&size type:MTLDataTypeInt withName:@"vertex_shader_output_size_fc"];
    id<MTLFunction> function = [library newFunctionWithName:entry constantValues:constants error:&error];
    if (!function) snprintf(err, errlen, "no %s: %s", entry.UTF8String, error.localizedDescription.UTF8String ?: "");
    return function;
}

static id<MTLFunction> convert(u64 dxil, u64 len, char *err, size_t errlen, NSString **json)
{
    return convert_as(dxil, len, PLAIN, NULL, 0, err, errlen, json);
}

// "name":[x,y,z] in a reflection's text, into `out`.
static void three(NSString *json, const char *name, u64 *out)
{
    const char *text = json.UTF8String;
    char key[64];
    snprintf(key, sizeof(key), "\"%s\":[", name);
    const char *at = text ? strstr(text, key) : NULL;
    unsigned x = 0, y = 0, z = 0;
    if (at && sscanf(at + strlen(key), "%u,%u,%u", &x, &y, &z) == 3) {
        out[0] = x;
        out[1] = y;
        out[2] = z;
    }
}

// Runs `body` on a thread with a 16 MiB stack (the converter recurses
// deeply; the unix-call stack is 1 MiB).
static void *run_block(void *p)
{
    void (^body)(void) = (__bridge void (^)(void))p;
    body();
    return NULL;
}
static void on_big_stack(void (^body)(void))
{
    pthread_attr_t attr;
    pthread_t thread;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 16 << 20);
    if (pthread_create(&thread, &attr, run_block, (__bridge void *)body) == 0) pthread_join(thread, NULL);
    pthread_attr_destroy(&attr);
}

// 6: a compute pipeline from a DXIL container that carries its root
// signature; `threads` is its thread-group size.
struct pipeline_args { u64 kind, dxil, len, ok, handle, threads_x, threads_y, threads_z, convert_us, build_us; char err[256]; };
static int use_binary_archive(void)
{
    static int on = -1;
    if (on < 0) on = !getenv("MTL_SHADER_VALIDATION");
    return on && read_archives.count > 0;
}

// The blit option that moves a combined depth-stencil texture's depth plane
// to or from a buffer (Metal refuses such a blit without one); none for any
// other texture.
static MTLBlitOption depth_plane_option(id<MTLTexture> t)
{
    switch (t.pixelFormat) {
    case MTLPixelFormatDepth32Float_Stencil8:
    case MTLPixelFormatDepth24Unorm_Stencil8:
        return MTLBlitOptionDepthFromDepthStencil;
    default:
        return MTLBlitOptionNone;
    }
}

static int is_transient_compiler_error(NSError *error)
{
    if (!error) return 0;
    NSString *desc = error.localizedDescription;
    if (!desc) return 0;
    return ([desc rangeOfString:@"interrupt" options:NSCaseInsensitiveSearch].location != NSNotFound
            || [desc rangeOfString:@"compiler service" options:NSCaseInsensitiveSearch].location != NSNotFound
            || [desc rangeOfString:@"XPC" options:NSCaseInsensitiveSearch].location != NSNotFound);
}

// Cap concurrent live Metal compiler XPC requests (archive hits stay unthrottled)
// and serialize transient XPC retries so worker bursts never thundering-herd
// MTLCompilerService into dropping connections. The cap
// (`MACBOX_METAL_COMPILER_JOBS`) defaults to the performance cores (at least
// 4): with 4 on a 10-core machine, cold loads compiled 4 pipelines at a time
// while the other workers waited here.
static _Atomic u64 compiler_jobs, compiles_running, compiles_waiting;
static dispatch_semaphore_t compiler_xpc_sem(void)
{
    static dispatch_semaphore_t sem;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        const char *v = getenv("MACBOX_METAL_COMPILER_JOBS");
        long n = 0;
        if (v && v[0]) {
            n = strtol(v, NULL, 10);
        } else {
            int perf = 0;
            size_t len = sizeof(perf);
            if (sysctlbyname("hw.perflevel0.physicalcpu", &perf, &len, NULL, 0) != 0) perf = 0;
            n = perf > 4 ? perf : 4;
        }
        if (n < 1) n = 1;
        if (n > 16) n = 16;
        atomic_store(&compiler_jobs, (u64)n);
        sem = dispatch_semaphore_create(n);
    });
    return sem;
}
static pthread_mutex_t compiler_retry_lock = PTHREAD_MUTEX_INITIALIZER;

// One live compile under the cap, counted for the pipeline line.
static id compile_capped(dispatch_semaphore_t sem, NSError **err, id (^build)(NSError **))
{
    atomic_fetch_add(&compiles_waiting, 1);
    dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
    atomic_fetch_sub(&compiles_waiting, 1);
    atomic_fetch_add(&compiles_running, 1);
    id obj = build(err);
    atomic_fetch_sub(&compiles_running, 1);
    dispatch_semaphore_signal(sem);
    return obj;
}

static id compile_with_retry(const char *kind_name, NSError **out_error, id (^build)(NSError **))
{
    dispatch_semaphore_t sem = compiler_xpc_sem();
    NSError *err = nil;
    id obj = compile_capped(sem, &err, build);
    if (!obj && is_transient_compiler_error(err)) {
        pthread_mutex_lock(&compiler_retry_lock);
        for (int retry = 0; !obj && retry < 2 && is_transient_compiler_error(err); retry++) {
            fprintf(stderr, "macbox_metal: compiler service interrupted; retrying %s pipeline (%d/2)\n", kind_name, retry + 1);
            usleep((useconds_t)(100000u << retry));
            err = nil;
            obj = compile_capped(sem, &err, build);
        }
        pthread_mutex_unlock(&compiler_retry_lock);
    }
    if (out_error) *out_error = err;
    return obj;
}

static NTSTATUS make_pipeline(void *p)
{
    struct pipeline_args *a = p;
    if (a->kind >> 32) {
        static os_unfair_lock lock = OS_UNFAIR_LOCK_INIT;
        os_unfair_lock_lock(&lock);
        int n = atomic_load(&n_bounds_checked);
        if (n < 256 && !ir_checked(a->dxil, a->len)) {
            bounds_checked[n] = dxil_hash(a->dxil, a->len);
            atomic_store(&n_bounds_checked, n + 1);
        }
        os_unfair_lock_unlock(&lock);
        a->kind &= 0xffffffff;
    }
    // Kind 2: only convert the program to Metal IR, into the IR cache (the
    // whole-package pass, for vertex, pixel and mesh programs whose
    // pipelines still need their render state); no pipeline is made.
    if (a->kind == 2) {
        @autoreleasepool {
            u64 t = now_ns();
            id<MTLFunction> function = convert(a->dxil, a->len, a->err, sizeof(a->err), NULL);
            a->convert_us = (now_ns() - t) / 1000;
            a->ok = function != nil;
        }
        return 0;
    }
    if (a->kind != 0) {
        SAY(a->err, "pipeline kind %llu: use the graphics entry", a->kind);
        return 0;
    }
    @autoreleasepool {
        u64 t = now_ns();
        NSString *json = nil;
        id<MTLFunction> function = convert(a->dxil, a->len, a->err, sizeof(a->err), &json);
        a->convert_us = (now_ns() - t) / 1000;
        if (!function) return 0;
        three(json, "tg_size", &a->threads_x);
        t = now_ns();
        NSError *error = nil;
        id<MTLComputePipelineState> pipeline = nil;
        MTLComputePipelineDescriptor *cd = [MTLComputePipelineDescriptor new];
        cd.computeFunction = function;
        u64 cthreads = a->threads_x * (a->threads_y ? a->threads_y : 1) * (a->threads_z ? a->threads_z : 1);
        if (cthreads > 0 && cthreads <= 1024) {
            cd.maxTotalThreadsPerThreadgroup = (NSUInteger)cthreads;
            if ((cthreads & 31) == 0) cd.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
        }
        if (use_binary_archive()) {
            pipeline = archive_lookup(ARCHIVE_KIND_COMPUTE, ^id(NSArray<id<MTLBinaryArchive>> *ar) {
                cd.binaryArchives = ar;
                return [device newComputePipelineStateWithDescriptor:cd options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:nil];
            });
        }
        if (pipeline) {
            atomic_fetch_add(&archive_hits, 1);
        } else {
            if (use_binary_archive()) atomic_fetch_add(&archive_misses, 1);
            cd.binaryArchives = nil;
            pipeline = compile_with_retry("compute", &error, ^id(NSError **e) {
                return [device newComputePipelineStateWithDescriptor:cd options:MTLPipelineOptionNone reflection:nil error:e];
            });
            if (pipeline) {
                u64 key = archive_key_add(archive_key_add(14695981039346656037ull, &a->len, sizeof(a->len)),
                                          (const void *)(uintptr_t)a->dxil, a->len);
                key = archive_key_add(key, &a->threads_x, 3 * sizeof(u64)) | 1;
                enqueue_archive_add(ARCHIVE_KIND_COMPUTE, key, "compute pipeline registration", ^NSError *(id<MTLBinaryArchive> wa) {
                    NSError *e = nil;
                    return [wa addComputePipelineFunctionsWithDescriptor:cd error:&e] ? nil : archive_add_error(e);
                });
            }
        }
        a->build_us = (now_ns() - t) / 1000;
        if (!pipeline) {
            SAY(a->err, "pipeline: %s", error.localizedDescription.UTF8String ?: "?");
            return 0;
        }
        a->handle = hand_out(pipeline);
        if (stats_enabled() >= 1 || trace_keys_on() > 0) {
            gprof_note_cpipe(a->handle, (const uint8_t *)(uintptr_t)a->dxil, a->len,
                             a->threads_x, a->threads_y, a->threads_z);
        }
        a->ok = 1;
    }
    return 0;
}

// 12: a render pipeline: kind 1, a vertex and a fragment program; kind 2, a
// mesh and a fragment program (no object stage); kind 3, a vertex, a
// geometry and a fragment program, through the converter's geometry
// emulation (the vertex program as an object function, the geometry
// program as a mesh function). `fragment` may be 0 (depth only). Formats are MTLPixelFormat values; each `blend` word packs
// one target's state: enabled (bit 0), source and destination factors and
// operation for colour (bits 1-5, 6-10, 11-13) and alpha (14-18, 19-23,
// 24-26), and the MTLColorWriteMask (27-30). `topology` is the input
// MTLPrimitiveTopologyClass of a vertex pipeline. `threads` returns a mesh
// program's thread-group size; for kind 3, the vertices an object thread
// group runs (whole triangles whose outputs fit the payload), the input
// triangles a mesh thread group takes and the geometry program's instances.
// A vertex input of an input layout: the converter's name for it (the
// semantic in lower case and its index), MTLVertexFormat, byte offset, the
// title's vertex buffer slot, per instance, instance step rate.
struct vertex_input { char name[40]; u64 format, offset, slot, instanced, step_rate; };
struct graphics_args {
    u64 kind, first, first_len, geometry, geometry_len, fragment, fragment_len;
    u64 colors[8], depth, stencil, samples, alpha_to_coverage, topology, blend[8];
    u64 inputs;
    struct vertex_input input[16];
    u64 ok, handle, threads[3], convert_us, build_us;
    char err[256];
};
// The skip-list key of a graphics pipeline: its programs and state.
static u64 graphics_archive_key(const struct graphics_args *a)
{
    u64 lens[4] = { a->kind, a->first_len, a->geometry ? a->geometry_len : 0, a->fragment ? a->fragment_len : 0 };
    u64 h = archive_key_add(14695981039346656037ull, lens, sizeof(lens));
    h = archive_key_add(h, (const void *)(uintptr_t)a->first, a->first_len);
    if (a->geometry) h = archive_key_add(h, (const void *)(uintptr_t)a->geometry, a->geometry_len);
    if (a->fragment) h = archive_key_add(h, (const void *)(uintptr_t)a->fragment, a->fragment_len);
    h = archive_key_add(h, a->colors, offsetof(struct graphics_args, input) - offsetof(struct graphics_args, colors));
    h = archive_key_add(h, a->input, (a->inputs < 16 ? a->inputs : 16) * sizeof(a->input[0]));
    return h | 1;
}
static NTSTATUS make_graphics(void *p)
{
    struct graphics_args *a = p;
    @autoreleasepool {
        u64 t = now_ns();
        NSString *json = nil;
        long vertex_output = 0;
        id<MTLFunction> first = a->kind == 3
            ? convert_as(a->first, a->first_len, EMULATED_VERTEX, &vertex_output, 0, a->err, sizeof(a->err), NULL)
            : convert(a->first, a->first_len, a->err, sizeof(a->err), &json);
        id<MTLFunction> geometry = first && a->kind == 3
            ? convert_as(a->geometry, a->geometry_len, EMULATED_GEOMETRY, &vertex_output, 0, a->err, sizeof(a->err), &json)
            : nil;
        // Dual-source blending: the first target's blending reads the
        // second source (MTLBlendFactorSource1Color to
        // OneMinusSource1Alpha, 15 to 18).
        static const int factors_at[] = {1, 6, 14, 19};
        int dual = 0;
        for (int i = 0; i < 4 && (a->blend[0] & 1); i++) {
            u64 factor = a->blend[0] >> factors_at[i] & 31;
            dual |= factor >= 15 && factor <= 18;
        }
        id<MTLFunction> fragment = first && (a->kind != 3 || geometry) && a->fragment
            ? convert_as(a->fragment, a->fragment_len, PLAIN, NULL, dual, a->err, sizeof(a->err), NULL) : nil;
        a->convert_us = (now_ns() - t) / 1000;
        if (!first || (a->kind == 3 && !geometry) || (a->fragment && !fragment)) return 0;
            t = now_ns();
            NSError *error = nil;
            id<MTLRenderPipelineState> pipeline = nil;
            void (^targets)(MTLRenderPipelineColorAttachmentDescriptorArray *) = ^(MTLRenderPipelineColorAttachmentDescriptorArray *colors) {
                for (int i = 0; i < 8; i++) {
                    if (!a->colors[i]) continue;
                    MTLRenderPipelineColorAttachmentDescriptor *c = colors[i];
                    u64 b = a->blend[i];
                    c.pixelFormat = (MTLPixelFormat)a->colors[i];
                    c.blendingEnabled = b & 1;
                    c.sourceRGBBlendFactor = (MTLBlendFactor)(b >> 1 & 31);
                    c.destinationRGBBlendFactor = (MTLBlendFactor)(b >> 6 & 31);
                    c.rgbBlendOperation = (MTLBlendOperation)(b >> 11 & 7);
                    c.sourceAlphaBlendFactor = (MTLBlendFactor)(b >> 14 & 31);
                    c.destinationAlphaBlendFactor = (MTLBlendFactor)(b >> 19 & 31);
                    c.alphaBlendOperation = (MTLBlendOperation)(b >> 24 & 7);
                    c.writeMask = (MTLColorWriteMask)(b >> 27 & 15);
                }
            };
            if (a->kind == 1) {
                MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
                d.vertexFunction = first;
                d.fragmentFunction = fragment;
                targets(d.colorAttachments);
                d.depthAttachmentPixelFormat = (MTLPixelFormat)a->depth;
                d.stencilAttachmentPixelFormat = (MTLPixelFormat)a->stencil;
                d.rasterSampleCount = a->samples ? a->samples : 1;
                d.alphaToCoverageEnabled = a->alpha_to_coverage != 0;
                d.inputPrimitiveTopology = (MTLPrimitiveTopologyClass)a->topology;
                // An input layout: Metal's vertex fetch, the converter's
                // stage-in attributes from 11, the title's slot s at buffer
                // 6 + s, strides given with each draw's buffers.
                if (a->inputs) {
                    MTLVertexDescriptor *v = [MTLVertexDescriptor vertexDescriptor];
                    for (u64 i = 0; i < a->inputs && i < 16; i++) {
                        const struct vertex_input *e = &a->input[i];
                        char name[41];
                        memcpy(name, e->name, 40);
                        name[40] = 0;
                        long index = vertex_input_index(json, name);
                        if (index < 0) continue;
                        MTLVertexAttributeDescriptor *at = v.attributes[11 + index];
                        at.format = (MTLVertexFormat)e->format;
                        at.offset = e->offset;
                        at.bufferIndex = 6 + e->slot;
                        MTLVertexBufferLayoutDescriptor *l = v.layouts[6 + e->slot];
                        l.stride = MTLBufferLayoutStrideDynamic;
                        if (!e->instanced) {
                            l.stepFunction = MTLVertexStepFunctionPerVertex;
                        } else if (e->step_rate) {
                            l.stepFunction = MTLVertexStepFunctionPerInstance;
                            l.stepRate = e->step_rate;
                        } else {
                            l.stepFunction = MTLVertexStepFunctionConstant;
                            l.stepRate = 0;
                        }
                    }
                    d.vertexDescriptor = v;
                }
                if (use_binary_archive()) {
                    pipeline = archive_lookup(-1, ^id(NSArray<id<MTLBinaryArchive>> *ar) {
                        d.binaryArchives = ar;
                        return [device newRenderPipelineStateWithDescriptor:d options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:nil];
                    });
                }
                if (pipeline) {
                    atomic_fetch_add(&archive_hits, 1);
                } else {
                    if (use_binary_archive()) atomic_fetch_add(&archive_misses, 1);
                    d.binaryArchives = nil;
                    pipeline = compile_with_retry("render", &error, ^id(NSError **e) {
                        return [device newRenderPipelineStateWithDescriptor:d error:e];
                    });
                    // Depth-only render pipelines (fragment == nil) go into
                    // shards of their own: mixed with pipelines that have a
                    // fragment stage, gpuarchiver fails to pack the shard
                    // ("expecting 'fragment' stage").
                    if (pipeline) {
                        enqueue_archive_add(fragment ? ARCHIVE_KIND_RENDER : ARCHIVE_KIND_DEPTH, graphics_archive_key(a),
                                            fragment ? "render pipeline registration" : "depth-only pipeline registration",
                                            ^NSError *(id<MTLBinaryArchive> wa) {
                            NSError *e = nil;
                            return [wa addRenderPipelineFunctionsWithDescriptor:d error:&e] ? nil : archive_add_error(e);
                        });
                    }
                }
            } else if (a->kind == 2) {
                three(json, "num_threads", a->threads);
                MTLMeshRenderPipelineDescriptor *d = [MTLMeshRenderPipelineDescriptor new];
                d.meshFunction = first;
                d.fragmentFunction = fragment;
                targets(d.colorAttachments);
                d.depthAttachmentPixelFormat = (MTLPixelFormat)a->depth;
                d.stencilAttachmentPixelFormat = (MTLPixelFormat)a->stencil;
                d.rasterSampleCount = a->samples ? a->samples : 1;
                d.alphaToCoverageEnabled = a->alpha_to_coverage != 0;
                u64 threads = a->threads[0] * (a->threads[1] ? a->threads[1] : 1) * (a->threads[2] ? a->threads[2] : 1);
                if (threads) {
                    d.maxTotalThreadsPerMeshThreadgroup = threads;
                    if ((threads & 31) == 0) d.meshThreadgroupSizeIsMultipleOfThreadExecutionWidth = YES;
                }
                if (use_binary_archive()) {
                    pipeline = archive_lookup(ARCHIVE_KIND_MESH, ^id(NSArray<id<MTLBinaryArchive>> *ar) {
                        d.binaryArchives = ar;
                        return [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:nil];
                    });
                }
                if (pipeline) {
                    atomic_fetch_add(&archive_hits, 1);
                } else {
                    if (use_binary_archive()) atomic_fetch_add(&archive_misses, 1);
                    d.binaryArchives = nil;
                    pipeline = compile_with_retry("mesh", &error, ^id(NSError **e) {
                        return [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionNone reflection:nil error:e];
                    });
                    if (pipeline && fragment) {
                        enqueue_archive_add(ARCHIVE_KIND_MESH, graphics_archive_key(a), "mesh pipeline registration", ^NSError *(id<MTLBinaryArchive> wa) {
                            NSError *e = nil;
                            return [wa addMeshRenderPipelineFunctionsWithDescriptor:d error:&e] ? nil : archive_add_error(e);
                        });
                    }
                }
            } else if (a->kind == 3) {
                long payload = number(json, "max_payload_size_in_bytes", 0);
                long prims = number(json, "max_input_primitives_per_mesh_threadgroup", 0);
                if (vertex_output <= 0 || payload <= 0 || prims <= 0) {
                    SAY(a->err, "geometry emulation sizes: vertex output %ld, payload %ld, primitives %ld", vertex_output, payload, prims);
                    return 0;
                }
                MTLMeshRenderPipelineDescriptor *d = [MTLMeshRenderPipelineDescriptor new];
                d.objectFunction = first;
                d.meshFunction = geometry;
                d.fragmentFunction = fragment;
                targets(d.colorAttachments);
                d.depthAttachmentPixelFormat = (MTLPixelFormat)a->depth;
                d.stencilAttachmentPixelFormat = (MTLPixelFormat)a->stencil;
                d.rasterSampleCount = a->samples ? a->samples : 1;
                d.alphaToCoverageEnabled = a->alpha_to_coverage != 0;
                if (use_binary_archive()) {
                    pipeline = archive_lookup(ARCHIVE_KIND_GEOM, ^id(NSArray<id<MTLBinaryArchive>> *ar) {
                        d.binaryArchives = ar;
                        return [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:nil];
                    });
                }
                if (pipeline) {
                    atomic_fetch_add(&archive_hits, 1);
                } else {
                    if (use_binary_archive()) atomic_fetch_add(&archive_misses, 1);
                    d.binaryArchives = nil;
                    pipeline = compile_with_retry("geom", &error, ^id(NSError **e) {
                        return [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionNone reflection:nil error:e];
                    });
                    if (pipeline && fragment) {
                        enqueue_archive_add(ARCHIVE_KIND_GEOM, graphics_archive_key(a), "geom pipeline registration", ^NSError *(id<MTLBinaryArchive> wa) {
                            NSError *e = nil;
                            return [wa addMeshRenderPipelineFunctionsWithDescriptor:d error:&e] ? nil : archive_add_error(e);
                        });
                    }
                }
                // Whole triangles: as many as the payload holds and an
                // object thread group runs.
                long most = pipeline ? (long)pipeline.maxTotalThreadsPerObjectThreadgroup : 0;
                long vertices = payload / vertex_output / 3 * 3;
                if (vertices > most / 3 * 3) vertices = most / 3 * 3;
                if (pipeline && vertices < 3) {
                    SAY(a->err, "geometry emulation: a %ld-byte vertex leaves no triangle in %ld payload bytes", vertex_output, payload);
                    return 0;
                }
                a->threads[0] = (u64)vertices;
                a->threads[1] = (u64)prims;
                a->threads[2] = (u64)number(json, "instance_count", 1);
            } else {
                SAY(a->err, "graphics kind %llu unknown", a->kind);
                return 0;
            }
            a->build_us = (now_ns() - t) / 1000;
            if (!pipeline) {
                SAY(a->err, "pipeline: %s", error.localizedDescription.UTF8String ?: "?");
                return 0;
            }
            a->handle = hand_out(pipeline);
            a->ok = 1;
        }
    return 0;
}

// 13: a depth-stencil state. Compares are MTLCompareFunction values, the
// stencil operations MTLStencilOperation values (front, then back face:
// fail, depth fail, pass, compare).
struct depth_args { u64 compare, write, stencil, front[4], back[4], read_mask, write_mask, ok, handle; };
static NTSTATUS make_depth(void *p)
{
    struct depth_args *a = p;
    @autoreleasepool {
        MTLDepthStencilDescriptor *d = [MTLDepthStencilDescriptor new];
        d.depthCompareFunction = (MTLCompareFunction)a->compare;
        d.depthWriteEnabled = a->write != 0;
        if (a->stencil) {
            MTLStencilDescriptor *faces[2] = {[MTLStencilDescriptor new], [MTLStencilDescriptor new]};
            const u64 *ops[2] = {a->front, a->back};
            for (int f = 0; f < 2; f++) {
                faces[f].stencilFailureOperation = (MTLStencilOperation)ops[f][0];
                faces[f].depthFailureOperation = (MTLStencilOperation)ops[f][1];
                faces[f].depthStencilPassOperation = (MTLStencilOperation)ops[f][2];
                faces[f].stencilCompareFunction = (MTLCompareFunction)ops[f][3];
                faces[f].readMask = (uint32_t)a->read_mask;
                faces[f].writeMask = (uint32_t)a->write_mask;
            }
            d.frontFaceStencil = faces[0];
            d.backFaceStencil = faces[1];
        }
        id<MTLDepthStencilState> state = [device newDepthStencilStateWithDescriptor:d];
        if (!state) return 0;
        a->handle = hand_out(state);
        a->ok = 1;
    }
    return 0;
}

// The command stream: 64-bit words, each command a header word (kind in
// bits 0-15, its length in words, header included, in bits 16-31) and its
// operands. Kinds (crates/gdk-gpu/src/metal/stream.rs keeps the same):
enum {
    K_DISPATCH = 1,  // pipeline, resource heap, sampler heap, tlab address, tlab bytes, groups x y z, threads x y z
    K_BARRIER = 2,   // (nothing): earlier writes are visible to later commands
    K_COPY = 3,      // source buffer, source offset, destination buffer, destination offset, bytes
    K_FILL = 4,      // buffer, offset, bytes, byte value
    K_PASS = 5,      // a render pass: 8 colours (texture, level | slice << 16, load | store << 8,
                     // clear red | green << 32, clear blue | alpha << 32, as float bits), depth
                     // (texture, level | slice << 16, load | store << 8, clear depth bits), stencil
                     // (texture, level | slice << 16, load | store << 8, clear value), width,
                     // height, samples, layers. Load: 0 load, 1 clear, 2 don't care. Store: 0
                     // store, 1 don't care.
    K_END_PASS = 6,  // (nothing)
    K_RENDER_PIPELINE = 7, // pipeline, depth-stencil state (0: none)
    K_RASTER = 8,    // cull, winding, fill, depth bias, slope, clamp (float bits), depth clip mode
    K_VIEWPORTS = 9, // count, then x | y << 32, width | height << 32, near | far << 32 (float bits) each
    K_SCISSORS = 10, // count, then x | y << 32, width | height << 32 each
    K_BLEND_COLOR = 11, // red | green << 32, blue | alpha << 32 (float bits)
    K_STENCIL_REF = 12, // front, back
    K_ARGS = 13,     // stage (0 vertex, 1 fragment, 2 mesh, 3 object), tlab address, tlab bytes, resource heap, sampler heap
    K_DRAW = 14,     // primitive, vertex start, vertex count, instances, base instance
    K_DRAW_INDEXED = 15, // primitive, index count, index type (0 16-bit, 1 32-bit), index buffer,
                     // index offset, instances, base vertex, base instance
    K_DRAW_MESH = 16, // groups x y z, threads per mesh group x y z
    K_UPLOAD = 17,   // buffer, offset, row bytes, image bytes, texture, level, slice, x, y, z, width, height, depth
    K_DOWNLOAD = 18, // texture, level, slice, x, y, z, width, height, depth, buffer, offset, row bytes, image bytes
    K_DRAW_GEOMETRY = 19, // through a kind 3 pipeline: index type (0 none, 1 16-bit, 2 32-bit), index
                     // buffer GPU address, count, instances, first vertex or index, base vertex,
                     // base instance, vertices per object group, triangles per mesh group, instances
                     // of the geometry program
    K_COPY_TEXTURE = 20, // source texture, slice, level, x, y, z, width, height, depth, destination
                     // texture, slice, level, x, y, z
    K_VERTEX_BUFFERS = 22, // count, then per buffer: the title's slot, buffer, offset, stride
    K_INDIRECT = 21, // ExecuteIndirect of one argument: kind (0 draw, 1 indexed draw, 2 dispatch, 3 mesh
                     // dispatch), records buffer, offset, stride, most records, count buffer (0: none),
                     // offset, the most groups in x; then a draw's primitive, an indexed draw's primitive,
                     // index type (0 16-bit, 1 32-bit), index buffer and offset, a dispatch's pipeline,
                     // resource heap, sampler heap, tlab address, tlab bytes, threads x y z, a mesh
                     // dispatch's threads x y z (16 operands in all)
    K_SYNC_DEPTH = 23, // mode (0 u16->d, 1 d->u16, 2 u32->d, 3 d->u32, 4 u8->s, 5 s->u8), src tex, dst tex, w, h
    K_CLEAR_UAV = 25, // mode (0 buf, 1..9 tex), handle, p2, p3, p4, v0|v1, v2|v3
    K_SPATIAL_UPSCALE = 27,
    K_TEMPORAL_UPSCALE = 28,
    K_SPARSE_UNMAP = 33, // texture, level, slice: give a sparse subresource's tiles back after this command buffer
    K_QUERY = 34,    // occlusion query: op (0 begin, 1 end, 2 resolve), slot, mode (bit 0 binary, bit 8 zero
                     // the slot first), destination buffer, destination offset (see `occlusion_vis`)
    K_RESOLVE = 29, // src tex, src_lvl | src_slc<<16, dst tex, dst_lvl | dst_slc<<16, format (0: src), flags (bit0: depth)
    K_METALFX_INTERPOLATE = 31, // flags, color, prev_color, depth, motion, ui, output, mv_scale, jitter, dt|near, far|fov, aspect, pad
    K_EXPAND_RECTS_INDIRECT = 26, // slot, src_buf, src_off, stride, max_rects, elems_len, elems...
    K_TIMESTAMP = 30, // host address of a u64: once the command buffer has run, the host time (`now_ns`
                     // clock) at which the GPU finished all work before it (a GPU timestamp, sampled at
                     // the end of a one-fill blit pass that waits for everything before it)
};
// Header bit 32 on K_BARRIER: texture-only barrier that cannot synchronize
// indirect argument buffers, so clamp look-ahead may batch across it while
// the barrier itself still executes at its exact stream position.
static const u64 K_BARRIER_NO_IND = 1ull << 32;
// Header bit 33 on K_BARRIER: no hazard of this barrier involves a compute
// dispatch (every transition is between non-UAV, non-COMMON states, so the
// writers and readers it orders are render passes and copies, which already
// sit in other encoders ordered by `fence`/`rfence`, or copy kernels that
// carry their own barriers). With `MACBOX_METAL_LEAN_COMPUTE_BARRIERS=1` an
// open compute encoder skips its memory barrier for it (crates/gdk-gpu/src/
// metal/stream.rs: `Stream::BARRIER_NO_COMPUTE_BIT`).
static const u64 K_BARRIER_NO_COMPUTE = 1ull << 33;
// Barrier flag (`MACBOX_METAL_PREFRAG_OVERLAP=1` on the MacBox side): no
// hazard it orders involves a vertex, mesh or object stage of a later render
// pass, so the pass after it waits for the pass before only in its fragment
// stage, as one with no barrier between does.
static const u64 K_BARRIER_NO_PREFRAG = 1ull << 34;

// `MACBOX_METAL_OCCLUSION=1` (opt-in, default off): occlusion queries count
// real samples. Every render pass of a submission gets this buffer as its
// visibility result buffer, accumulating (a query may span passes): `K_QUERY`
// begin zeroes its slot (on the CPU, as it is encoded: a slot is reused only
// after `OCCLUSION_SLOTS` more queries, hundreds of frames later) and turns
// counting on in the open pass, end turns it off, and resolve copies the slot
// to the title's buffer in a blit, which waits for the passes before it.
// crates/gdk-gpu/src/list/metal.rs (`occlusion_queries`) drives it.
enum { OCCLUSION_SLOTS = 16384 };
static __strong id<MTLBuffer> occlusion_vis_buf;
static id<MTLBuffer> occlusion_vis(void)
{
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("MACBOX_METAL_OCCLUSION");
        on = v && strcmp(v, "1") == 0;
    }
    if (!on) return nil;
    if (!occlusion_vis_buf) {
        occlusion_vis_buf = [device newBufferWithLength:OCCLUSION_SLOTS * 8
                                                options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
        if (occlusion_vis_buf) {
            memset(occlusion_vis_buf.contents, 0, OCCLUSION_SLOTS * 8);
            occlusion_vis_buf.label = @"occlusion queries";
        }
    }
    return occlusion_vis_buf;
}

// Indirect records are clamped on the GPU before they run, as the D3D12
// path clamps them (src/indirect-clamp.hlsl, the same rules): vertex and
// index counts to 2^24, instances to 2^26 vertex instances, groups to
// 65,535 a dimension (x up to `widest`) and 2^20 a dispatch, mesh
// dispatches one-dimensional, and a budget of 2^27 vertex instances or
// threads per command buffer past which records run empty. Records past
// the count run empty too. The clamped records go to the command buffer's
// scratch, 20 bytes each (a budget word first); indirect draws are clamped
// before their render pass, so that nothing comes between its draws.
static const char *CLAMP_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "static uint clamped(device const uint *a, device uint *d, uint kind, uint widest, uint vertices) {\n"
    "    if (kind <= 1 || kind >= 4) {\n"
    "        uint indexed = (kind == 1 || kind == 5) ? 1u : 0u;\n"
    "        uint count = min(a[0], 1u << 24);\n"
    "        uint instances = min(a[1], (1u << 26) / max(count, 1u));\n"
    "        d[0] = count; d[1] = instances; d[2] = a[2]; d[3] = a[3]; d[4] = indexed ? a[4] : 0;\n"
    "        if (kind >= 4) {\n"
    "            uint gx = (count && instances && vertices) ? (count + vertices - 1u) / vertices : 0u;\n"
    "            d[5] = gx; d[6] = gx ? instances : 0u; d[7] = gx ? 1u : 0u;\n"
    "        }\n"
    "        return count * instances;\n"
    "    }\n"
    "    uint3 g = uint3(a[0], a[1], a[2]);\n"
    "    if (kind == 2) {\n"
    "        g = uint3(g.x <= widest ? g.x : 65535u, min(g.y, 65535u), min(g.z, 65535u));\n"
    "        if ((g.y != 0 && g.x > (1u << 20) / g.y) || (g.z != 0 && g.x * g.y > (1u << 20) / g.z)) g = uint3(0);\n"
    "    } else {\n"
    "        g = uint3(min(g.x, 65535u), 1u, 1u);\n"
    "    }\n"
    "    d[0] = g.x; d[1] = g.y; d[2] = g.z; d[3] = 0; d[4] = 0;\n"
    "    return g.x * g.y * g.z * (kind == 2 ? 64u : 128u);\n"
    "}\n"
    "struct ClampJob {\n"
    "    ulong in_gpu;\n"
    "    ulong count_gpu;\n"
    "    uint out_off, kind, stride, records, counted, widest, vertices, _pad;\n"
    "};\n"
    "kernel void clamp_batch(device const ClampJob *jobs [[buffer(0)]], device atomic_uint *budget [[buffer(1)]],\n"
    "                        device uchar *dest_base [[buffer(2)]], uint tg [[threadgroup_position_in_grid]],\n"
    "                        uint lane [[thread_index_in_threadgroup]]) {\n"
    "    ClampJob r = jobs[tg];\n"
    "    device const uchar *args = (device const uchar *)r.in_gpu;\n"
    "    device const uint *count = (device const uint *)r.count_gpu;\n"
    "    device uint *dest = (device uint *)(dest_base + r.out_off);\n"
    "    threadgroup uint costs[64];\n"
    "    uint walked = r.counted ? min(r.records, count[0]) : r.records;\n"
    "    uint words = r.kind >= 4 ? 8u : 5u;\n"
    "    for (uint tile = 0; tile < (r.records + 63) / 64; tile++) {\n"
    "        uint record = tile * 64 + lane;\n"
    "        device uint *d = dest + record * words;\n"
    "        uint cost = 0;\n"
    "        if (record < walked) cost = clamped((device const uint *)(args + record * r.stride), d, r.kind, r.widest, r.vertices);\n"
    "        else if (record < r.records) {\n"
    "            for (uint j = 0; j < words; j++) d[j] = 0;\n"
    "        }\n"
    "        costs[lane] = cost;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (lane == 0 && tile * 64 < walked) {\n"
    "            uint used = atomic_load_explicit(budget, memory_order_relaxed);\n"
    "            uint left = (1u << 27) - min(used, 1u << 27);\n"
    "            uint spent = 0;\n"
    "            for (uint i = 0; i < 64; i++) {\n"
    "                if (costs[i] > left) { costs[i] = 0xffffffffu; left = 0; } else { left -= costs[i]; spent += costs[i]; }\n"
    "            }\n"
    "            if (spent) atomic_fetch_add_explicit(budget, spent, memory_order_relaxed);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (costs[lane] == 0xffffffffu) {\n"
    "            d[0] = 0;\n"
    "            if (r.kind >= 4) { d[5] = 0; d[6] = 0; d[7] = 0; }\n"
    "        }\n"
    "    }\n"
    "}\n";

// Compute kernels that sync a depth/stencil texture with its compute-writable twin
// (matching crates/gdk-gpu/src/twin.rs, including the 16-bit 0x37800080 scale).
// Apple Silicon forbids compute `access::write` on depth/stencil pixel formats, so
// twin -> depth/stencil copies go through a scratch buffer + MTLBlitCommandEncoder
// (with `u16_to_f32_buf` converting R16_UINT -> float32 for upgraded D16 -> Depth32Float).
static const char *SYNC_DEPTH_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "kernel void u16_to_f32_buf(texture2d<uint, access::read> s [[texture(0)]], device float *d [[buffer(0)]], constant uint &stride [[buffer(1)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < s.get_width() && p.y < s.get_height()) d[p.y * stride + p.x] = float(s.read(p).x) * as_type<float>(0x37800080u);\n"
    "}\n"
    "kernel void depth_to_u16(texture2d<float, access::read> s [[texture(0)]], texture2d<uint, access::write> d [[texture(1)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < d.get_width() && p.y < d.get_height()) d.write(uint4(uint(saturate(s.read(p).x) * 65535.0f + 0.5f), 0, 0, 0), p);\n"
    "}\n"
    "kernel void depth_to_u32(texture2d<float, access::read> s [[texture(0)]], texture2d<uint, access::write> d [[texture(1)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < d.get_width() && p.y < d.get_height()) d.write(uint4(as_type<uint>(s.read(p).x), 0, 0, 0), p);\n"
    "}\n"
    "kernel void u8_copy(texture2d<uint, access::read> s [[texture(0)]], texture2d<uint, access::write> d [[texture(1)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < d.get_width() && p.y < d.get_height()) d.write(uint4(s.read(p).x, 0, 0, 0), p);\n"
    "}\n";

static id<MTLComputePipelineState> sync_depth_pipeline(u64 mode)
{
    static id<MTLComputePipelineState> made[4];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:SYNC_DEPTH_SOURCE] options:nil error:&e];
        static NSString *names[4] = {@"u16_to_f32_buf", @"depth_to_u16", @"depth_to_u32", @"u8_copy"};
        for (int i = 0; i < 4; i++) {
            id<MTLFunction> f = [l newFunctionWithName:names[i]];
            made[i] = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
            if (!made[i]) fprintf(stderr, "macbox_metal: sync_depth[%d] failed: %s\n", i, e.localizedDescription.UTF8String ?: "?");
        }
    });
    return mode < 4 ? made[mode] : nil;
}

// Serial-ring pool of private scratch MTLBuffers (never overwritten while in-flight on GPU).
static id<MTLBuffer> acquire_private_scratch(
    __strong id<MTLBuffer> *ring, u64 *serials, int cap_slots,
    u64 bytes, u64 done_serial, int *out_slot)
{
    *out_slot = -1;
    for (int i = 0; i < cap_slots; i++) {
        if (ring[i] && serials[i] <= done_serial && ring[i].length >= bytes) {
            *out_slot = i;
            return ring[i];
        }
    }
    u64 want = (bytes + 65535ull) & ~65535ull;
    if (want < (1ull << 20)) want = 1ull << 20;
    id<MTLBuffer> next = [device newBufferWithLength:want
                                             options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked];
    if (!next) return nil;
    for (int i = 0; i < cap_slots; i++) {
        if (!ring[i] || serials[i] <= done_serial) {
            ring[i] = next;
            *out_slot = i;
            break;
        }
    }
    return next;
}

// Compute kernels for ClearUnorderedAccessViewUint / Float (buffers & 2D/2DArray/3D textures).
static const char *CLEAR_UAV_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct ClearUavArgs { uint4 v; uint x0; uint y0; uint w; uint h; uint slices; uint channels; uint z0; uint _pad; };\n"
    "kernel void clear_buf_u32(device uint *dst [[buffer(0)]], constant ClearUavArgs &a [[buffer(1)]], uint id [[thread_position_in_grid]]) {\n"
    "    if (id < a.w) { uint ch = max(a.channels, 1u); dst[id] = a.v[id % ch]; }\n"
    "}\n"
    "kernel void clear_tex2d_f(texture2d<float, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h) d.write(as_type<float4>(a.v), uint2(a.x0 + p.x, a.y0 + p.y));\n"
    "}\n"
    "kernel void clear_tex2d_u(texture2d<uint, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h) d.write(a.v, uint2(a.x0 + p.x, a.y0 + p.y));\n"
    "}\n"
    "kernel void clear_tex2d_i(texture2d<int, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h) d.write(as_type<int4>(a.v), uint2(a.x0 + p.x, a.y0 + p.y));\n"
    "}\n"
    "kernel void clear_tex2da_f(texture2d_array<float, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(as_type<float4>(a.v), uint2(a.x0 + p.x, a.y0 + p.y), p.z);\n"
    "}\n"
    "kernel void clear_tex2da_u(texture2d_array<uint, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(a.v, uint2(a.x0 + p.x, a.y0 + p.y), p.z);\n"
    "}\n"
    "kernel void clear_tex2da_i(texture2d_array<int, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(as_type<int4>(a.v), uint2(a.x0 + p.x, a.y0 + p.y), p.z);\n"
    "}\n"
    "kernel void clear_tex3d_f(texture3d<float, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(as_type<float4>(a.v), uint3(a.x0 + p.x, a.y0 + p.y, a.z0 + p.z));\n"
    "}\n"
    "kernel void clear_tex3d_u(texture3d<uint, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(a.v, uint3(a.x0 + p.x, a.y0 + p.y, a.z0 + p.z));\n"
    "}\n"
    "kernel void clear_tex3d_i(texture3d<int, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(as_type<int4>(a.v), uint3(a.x0 + p.x, a.y0 + p.y, a.z0 + p.z));\n"
    "}\n"
    "kernel void scale_tex3d_f(texture3d<float, access::read_write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) { uint3 c = uint3(a.x0 + p.x, a.y0 + p.y, a.z0 + p.z); d.write(d.read(c) * as_type<float>(a.v.x), c); }\n"
    "}\n";

static id<MTLComputePipelineState> spatial_upscale_pipeline(int dst_rgb9e5)
{
    static id<MTLComputePipelineState> pipelines[2];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSString *source = @"#include <metal_stdlib>\nusing namespace metal;\n"
            "static inline uint pack_rgb9e5(float3 v) {"
            "float3 c = clamp(select(float3(0.0f), v, isfinite(v)), float3(0.0f), float3(65408.0f));"
            "float max_c = max(c.r, max(c.g, c.b));"
            "int exp_shared = max(-16, (max_c > 0.0f) ? int(floor(log2(max_c))) : -16) + 16;"
            "float denom = exp2(float(exp_shared - 24));"
            "int max_m = int(floor(max_c / denom + 0.5f));"
            "if (max_m == 512) { denom *= 2.0f; exp_shared += 1; }"
            "uint r = min(511u, uint(floor(c.r / denom + 0.5f)));"
            "uint g = min(511u, uint(floor(c.g / denom + 0.5f)));"
            "uint b = min(511u, uint(floor(c.b / denom + 0.5f)));"
            "return r | (g << 9u) | (b << 18u) | (uint(clamp(exp_shared, 0, 31)) << 27u); }\n"
            "kernel void upscale(texture2d<float,access::sample> src [[texture(0)]],"
            "texture2d<float,access::write> dst [[texture(1)]],constant uint4 &size [[buffer(0)]],"
            "uint2 p [[thread_position_in_grid]]) {"
            "if (any(p >= size.zw)) return;"
            "constexpr sampler s(coord::pixel, address::clamp_to_edge, filter::linear);"
            "float2 uv = clamp((float2(p)+0.5f)*float2(size.xy)/float2(size.zw), float2(0.5f), float2(size.xy)-0.5f);"
            "dst.write(src.sample(s, uv), p); }\n"
            "kernel void upscale_rgb9e5(texture2d<float,access::sample> src [[texture(0)]],"
            "texture2d<uint,access::write> dst [[texture(1)]],constant uint4 &size [[buffer(0)]],"
            "uint2 p [[thread_position_in_grid]]) {"
            "if (any(p >= size.zw)) return;"
            "constexpr sampler s(coord::pixel, address::clamp_to_edge, filter::linear);"
            "float2 uv = clamp((float2(p)+0.5f)*float2(size.xy)/float2(size.zw), float2(0.5f), float2(size.xy)-0.5f);"
            "dst.write(uint4(pack_rgb9e5(src.sample(s, uv).rgb), 0u, 0u, 0u), p); }";
        NSError *error = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:source options:nil error:&error];
        NSString *names[2] = { @"upscale", @"upscale_rgb9e5" };
        for (int i = 0; i < 2; i++) {
            id<MTLFunction> f = [lib newFunctionWithName:names[i]];
            if (f) pipelines[i] = [device newComputePipelineStateWithFunction:f error:&error];
            if (!pipelines[i]) fprintf(stderr, "macbox_metal: spatial upscaler (%s): %s\n",
                names[i].UTF8String, error.localizedDescription.UTF8String ?: "?");
        }
    });
    return pipelines[dst_rgb9e5 ? 1 : 0];
}

struct mfx_finish_args { uint32_t w, h; float sharpness, pad; };

static id<MTLComputePipelineState> mfx_finish_pipeline(int idx)
{
    static id<MTLComputePipelineState> pipelines[3];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSString *source = @"#include <metal_stdlib>\nusing namespace metal;\n"
            "struct Args { uint w; uint h; float sharpness; float pad; };\n"
            "static inline uint pack_rgb9e5(float3 v) {\n"
            "    float3 c = clamp(select(float3(0.0f), v, isfinite(v)), float3(0.0f), float3(65408.0f));\n"
            "    float max_c = max(c.r, max(c.g, c.b));\n"
            "    int exp_shared = max(-16, (max_c > 0.0f) ? int(floor(log2(max_c))) : -16) + 16;\n"
            "    float denom = exp2(float(exp_shared - 24));\n"
            "    int max_m = int(floor(max_c / denom + 0.5f));\n"
            "    if (max_m == 512) { denom *= 2.0f; exp_shared += 1; }\n"
            "    uint r = min(511u, uint(floor(c.r / denom + 0.5f)));\n"
            "    uint g = min(511u, uint(floor(c.g / denom + 0.5f)));\n"
            "    uint b = min(511u, uint(floor(c.b / denom + 0.5f)));\n"
            "    return r | (g << 9u) | (b << 18u) | (uint(clamp(exp_shared, 0, 31)) << 27u);\n"
            "}\n"
            "static inline float luma(float3 v) { return dot(max(v, 0.0f), float3(0.2126f, 0.7152f, 0.0722f)); }\n"
            "static inline float3 to_perceptual(float3 v) { float3 c = max(select(float3(0.0f), v, isfinite(v)), 0.0f); return c / (1.0f + luma(c)); }\n"
            "static inline float3 from_perceptual(float3 v) { return v / max(1.0f - luma(v), 1e-4f); }\n"
            "static inline float3 cas_sample(texture2d<float, access::read> src, uint2 p, Args a) {\n"
            "    float3 c = src.read(p).rgb;\n"
            "    if (a.sharpness <= 0.001f) return c;\n"
            "    uint2 hi = uint2(a.w - 1u, a.h - 1u);\n"
            "    float3 tc = to_perceptual(c);\n"
            "    float3 tn = to_perceptual(src.read(uint2(p.x, p.y > 0u ? p.y - 1u : 0u)).rgb);\n"
            "    float3 ts = to_perceptual(src.read(uint2(p.x, min(p.y + 1u, hi.y))).rgb);\n"
            "    float3 tw = to_perceptual(src.read(uint2(p.x > 0u ? p.x - 1u : 0u, p.y)).rgb);\n"
            "    float3 te = to_perceptual(src.read(uint2(min(p.x + 1u, hi.x), p.y)).rgb);\n"
            "    float3 mn = min(tc, min(min(tn, ts), min(tw, te)));\n"
            "    float3 mx = max(tc, max(max(tn, ts), max(tw, te)));\n"
            "    float3 amp = sqrt(clamp(min(mn, 1.0f - mx) / max(mx, 1e-5f), 0.0f, 1.0f));\n"
            "    float3 wt = amp * (-0.125f * clamp(a.sharpness, 0.0f, 1.0f));\n"
            "    float3 out_t = clamp((tc + (tn + ts + tw + te) * wt) / (1.0f + 4.0f * wt), mn, mx);\n"
            "    return max(from_perceptual(out_t), 0.0f);\n"
            "}\n"
            "kernel void mfx_finish(texture2d<float, access::read> src [[texture(0)]],\n"
            "                       texture2d<float, access::write> dst [[texture(1)]],\n"
            "                       constant Args &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
            "    if (p.x >= a.w || p.y >= a.h) return;\n"
            "    float4 c = src.read(p);\n"
            "    dst.write(float4(cas_sample(src, p, a), c.a), p);\n"
            "}\n"
            "kernel void mfx_finish_rgb9e5(texture2d<float, access::read> src [[texture(0)]],\n"
            "                              texture2d<uint, access::write> dst [[texture(1)]],\n"
            "                              constant Args &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
            "    if (p.x >= a.w || p.y >= a.h) return;\n"
            "    dst.write(uint4(pack_rgb9e5(cas_sample(src, p, a)), 0u, 0u, 0u), p);\n"
            "}\n"
            "kernel void mfx_copy_exposure(texture2d<float, access::read> src [[texture(0)]],\n"
            "                              texture2d<half, access::write> dst [[texture(1)]],\n"
            "                              uint2 p [[thread_position_in_grid]]) {\n"
            "    if (p.x != 0u || p.y != 0u) return;\n"
            "    float e = src.read(uint2(0u, 0u)).r;\n"
            "    if (!isfinite(e) || e <= 0.0f) e = 1.0f;\n"
            "    dst.write(half4(half(clamp(e, 1e-4f, 65504.0f)), 0.0h, 0.0h, 1.0h), uint2(0u, 0u));\n"
            "}\n";
        NSError *error = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:source options:nil error:&error];
        NSString *names[3] = { @"mfx_finish", @"mfx_finish_rgb9e5", @"mfx_copy_exposure" };
        for (int i = 0; i < 3; i++) {
            id<MTLFunction> f = [lib newFunctionWithName:names[i]];
            if (f) pipelines[i] = [device newComputePipelineStateWithFunction:f error:&error];
            if (!pipelines[i]) fprintf(stderr, "macbox_metal: mfx finish (%s): %s\n",
                names[i].UTF8String, error.localizedDescription.UTF8String ?: "?");
        }
    });
    return (idx >= 0 && idx < 3) ? pipelines[idx] : nil;
}

// Cached MetalFX scaler + private intermediate textures (guarded by submit_lock).
struct mfx_temporal_key {
    MTLPixelFormat color_fmt, depth_fmt, motion_fmt, reactive_fmt;
    NSUInteger in_w, in_h, out_w, out_h;
    uint64_t cfg_flags;
};
struct mfx_spatial_key {
    MTLPixelFormat color_fmt;
    NSUInteger in_w, in_h, out_w, out_h;
    MTLFXSpatialScalerColorProcessingMode mode;
};
static id<MTLFXTemporalScaler> mfx_temporal;
static struct mfx_temporal_key mfx_temporal_k;
static id<MTLFXSpatialScaler> mfx_spatial;
static struct mfx_spatial_key mfx_spatial_k;
static id<MTLTexture> mfx_out;
static NSUInteger mfx_out_w, mfx_out_h;
static MTLTextureUsage mfx_out_usage;
static id<MTLTexture> mfx_exp;

// MetalFX temporal upscaling needs a process with a valid code signature.
// Without one the Neural Engine refuses to compile the scaler's model. After
// that, under load, the scaler's command buffers have been seen to take about
// 4 s each and time out, and after a few such timeouts macOS ignores all of
// this process's work. Wine runs every program as its loader
// (lib/wine/x86_64-unix/wine), which setup.sh signs. csops has no public
// header: CS_OPS_STATUS is 0 and CS_VALID is 0x1.
extern int csops(pid_t pid, unsigned int ops, void *useraddr, size_t usersize);
static int mfx_temporal_allowed(void)
{
    static _Atomic int known = -1;
    int v = atomic_load(&known);
    if (v < 0) {
        uint32_t flags = 0;
        int ok = csops(getpid(), 0, &flags, sizeof(flags)) == 0 && (flags & 0x1u) != 0;
        int expect = -1;
        if (atomic_compare_exchange_strong(&known, &expect, ok) && !ok)
            fprintf(stderr, "macbox_metal: MetalFX temporal upscaling is off and spatial is used: this process has no valid code signature, "
                            "so the Neural Engine refuses the temporal scaler and the GPU would time out. The title still jitters its frames for temporal, "
                            "so the image shimmers. Run ./setup.sh to sign Wine's loader, or set MACBOX_FIDELITYFX_METALFX=spatial for a steady image.\n");
        v = ok;
    }
    return v;
}

static id<MTLTexture> ensure_mfx_out(NSUInteger w, NSUInteger h, MTLTextureUsage req_usage, NSMutableArray *cb_retain)
{
    MTLTextureUsage need = req_usage | MTLTextureUsageShaderRead;
    if (mfx_out && mfx_out_w == w && mfx_out_h == h && (mfx_out_usage & need) == need) return mfx_out;
    if (mfx_out) {
        [cb_retain addObject:mfx_out];
        leave_residency(mfx_out);
        mfx_out = nil;
    }
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                                 width:w height:h mipmapped:NO];
    d.storageMode = MTLStorageModePrivate;
    d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    d.usage = need;
    mfx_out = [device newTextureWithDescriptor:d];
    if (mfx_out) {
        make_resident(mfx_out);
        mfx_out_w = w;
        mfx_out_h = h;
        mfx_out_usage = need;
    }
    return mfx_out;
}

static id<MTLTexture> ensure_mfx_exp(void)
{
    if (mfx_exp) return mfx_exp;
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR16Float
                                                                                 width:1 height:1 mipmapped:NO];
    d.storageMode = MTLStorageModePrivate;
    d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    mfx_exp = [device newTextureWithDescriptor:d];
    if (mfx_exp) make_resident(mfx_exp);
    return mfx_exp;
}

// A 1x1 R16Float exposure of 1.0 for MetalFX temporal when the title asks
// for automatic exposure (or gives none) and MACBOX_METALFX_AUTO_EXP is not 1:
// MetalFX's own auto exposure turns the whole frame black or corrupt once
// the HDR colour holds a +Inf texel.
static id<MTLTexture> mfx_exp_one;
static id<MTLTexture> ensure_mfx_exp_one(void)
{
    if (mfx_exp_one) return mfx_exp_one;
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR16Float
                                                                                 width:1 height:1 mipmapped:NO];
    d.storageMode = MTLStorageModeShared;
    d.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> t = [device newTextureWithDescriptor:d];
    if (t) {
        uint16_t one = 0x3C00; // 1.0 in binary16
        [t replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:&one bytesPerRow:2];
        make_resident(t);
        mfx_exp_one = t;
    }
    return mfx_exp_one;
}

static int mfx_auto_exposure_allowed(void)
{
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("MACBOX_METALFX_AUTO_EXP");
        on = v && strcmp(v, "1") == 0;
    }
    return on;
}

struct clear_uav_args { uint32_t v[4]; uint32_t x0, y0, w, h, slices, channels, z0, _pad; };

// `MACBOX_METAL_COPY_IN_COMPUTE=1` (opt-in): a buffer copy (`K_COPY`) or
// fill (`K_FILL`) met while a compute encoder is open runs as a compute
// kernel in that encoder, between two memory barriers, instead of ending it
// for a blit encoder and opening a new compute encoder after (two encoder
// boundaries, each a GPU drain). The barriers keep the order the blit
// encoder's fences gave: everything before the copy is visible to it and it
// is visible to everything after. Bytes are moved as they are (bit-exact).
static int copy_in_compute(void)
{
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("MACBOX_METAL_COPY_IN_COMPUTE");
        on = v && v[0] == '1';
        if (on) fprintf(stderr, "macbox_metal: MACBOX_METAL_COPY_IN_COMPUTE=1: buffer copies and fills inside compute run as kernels\n");
    }
    return on;
}
struct copy_kernel_args { uint32_t src_skew, dst_skew, bytes, value; };
static const char *COPY_KERNEL_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct A { uint src_skew; uint dst_skew; uint bytes; uint value; };\n"
    "kernel void copy_bytes16(const device uint4 *s [[buffer(0)]], device uint4 *d [[buffer(1)]],\n"
    "                         constant A &a [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n"
    "    if (i < a.bytes / 16u) d[i] = s[i];\n"
    "}\n"
    "kernel void copy_bytes1(const device uchar *s [[buffer(0)]], device uchar *d [[buffer(1)]],\n"
    "                        constant A &a [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n"
    "    if (i < a.bytes) d[a.dst_skew + i] = s[a.src_skew + i];\n"
    "}\n"
    "kernel void fill_bytes16(device uint4 *d [[buffer(1)]], constant A &a [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n"
    "    if (i < a.bytes / 16u) d[i] = uint4(a.value * 0x01010101u);\n"
    "}\n"
    "kernel void fill_bytes1(device uchar *d [[buffer(1)]], constant A &a [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n"
    "    if (i < a.bytes) d[a.dst_skew + i] = uchar(a.value);\n"
    "}\n";
// 0 copy16, 1 copy1, 2 fill16, 3 fill1.
static id<MTLComputePipelineState> copy_kernel_pipeline(int which)
{
    static id<MTLComputePipelineState> made[4];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:COPY_KERNEL_SOURCE] options:nil error:&e];
        static NSString *names[4] = { @"copy_bytes16", @"copy_bytes1", @"fill_bytes16", @"fill_bytes1" };
        for (int i = 0; i < 4; i++) {
            id<MTLFunction> f = [l newFunctionWithName:names[i]];
            made[i] = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
            if (!made[i]) fprintf(stderr, "macbox_metal: copy kernel %d failed: %s\n", i, e.localizedDescription.UTF8String ?: "?");
        }
    });
    return (which >= 0 && which < 4) ? made[which] : nil;
}
// Encodes a copy (`src` non-nil) or a fill of `bytes` bytes into `compute`.
// Returns 0 (nothing encoded) when it cannot: the caller then uses a blit.
static int encode_copy_kernel(id<MTLComputeCommandEncoder> compute, id<MTLBuffer> src, u64 src_off,
                              id<MTLBuffer> dst, u64 dst_off, u64 bytes, uint32_t value)
{
    if (!compute || !dst || !bytes || bytes >= (1ull << 31)) return 0;
    int vec = (dst_off % 16) == 0 && (bytes % 16) == 0 && (!src || (src_off % 16) == 0);
    int which = src ? (vec ? 0 : 1) : (vec ? 2 : 3);
    id<MTLComputePipelineState> p = copy_kernel_pipeline(which);
    if (!p) return 0;
    struct copy_kernel_args ka = {
        .src_skew = (uint32_t)(src_off & 15), .dst_skew = (uint32_t)(dst_off & 15),
        .bytes = (uint32_t)bytes, .value = value & 0xff,
    };
    [compute setComputePipelineState:p];
    if (src) [compute setBuffer:src offset:src_off & ~15ull atIndex:0];
    [compute setBuffer:dst offset:dst_off & ~15ull atIndex:1];
    [compute setBytes:&ka length:sizeof(ka) atIndex:2];
    NSUInteger n = vec ? (NSUInteger)(bytes / 16) : (NSUInteger)bytes;
    [compute dispatchThreadgroups:MTLSizeMake((n + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 1;
}

static id<MTLComputePipelineState> clear_uav_pipeline(u64 mode)
{
    static id<MTLComputePipelineState> made[11];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:CLEAR_UAV_SOURCE] options:nil error:&e];
        static NSString *names[11] = {
            @"clear_buf_u32",
            @"clear_tex2d_f", @"clear_tex2d_u", @"clear_tex2d_i",
            @"clear_tex2da_f", @"clear_tex2da_u", @"clear_tex2da_i",
            @"clear_tex3d_f", @"clear_tex3d_u", @"clear_tex3d_i",
            @"scale_tex3d_f"
        };
        for (int i = 0; i < 11; i++) {
            id<MTLFunction> f = [l newFunctionWithName:names[i]];
            made[i] = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
            if (!made[i]) fprintf(stderr, "macbox_metal: clear_uav[%d] failed: %s\n", i, e.localizedDescription.UTF8String ?: "?");
        }
    });
    return mode < 11 ? made[mode] : nil;
}

// Compute kernels for GPU-side indirect RECTANGLE_LIST vertex expansion (3 corners -> 6 triangle vertices).
static const char *EXPAND_RECTS_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct RectExpandParams {\n"
    "    uint stride; uint max_rects; uint elems_len; uint indexed; uint src_verts;\n"
    "    uint elem_off[16]; uint elem_kind[16]; uint elem_n[16];\n"
    "};\n"
    "struct RectRewriteParams { uint max_rects; uint is_indexed; };\n"
    "static inline uint elem_bytes(uint k) { return k == 0 ? 4u : ((k == 1 || k == 2 || k == 4) ? 2u : 1u); }\n"
    "static inline float read_comp(const device uchar *p, uint k) {\n"
    "    if (k == 0) { uint u = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24); return as_type<float>(u); }\n"
    "    if (k == 1) { ushort u = ushort(p[0]) | (ushort(p[1]) << 8); return float(as_type<half>(u)); }\n"
    "    if (k == 2) { ushort u = ushort(p[0]) | (ushort(p[1]) << 8); return float(u) / 65535.0f; }\n"
    "    if (k == 3) { return float(p[0]) / 255.0f; }\n"
    "    if (k == 4) { short s = as_type<short>(ushort(uint(p[0]) | (uint(p[1]) << 8))); return max(float(s) / 32767.0f, -1.0f); }\n"
    "    char s = as_type<char>(p[0]); return max(float(s) / 127.0f, -1.0f);\n"
    "}\n"
    "static inline void write_comp(device uchar *p, uint k, float v) {\n"
    "    if (k == 0) { uint u = as_type<uint>(v); p[0]=u&255; p[1]=(u>>8)&255; p[2]=(u>>16)&255; p[3]=(u>>24)&255; }\n"
    "    else if (k == 1) { ushort u = as_type<ushort>(half(v)); p[0]=u&255; p[1]=(u>>8)&255; }\n"
    "    else if (k == 2) { ushort u = ushort(rint(clamp(v, 0.0f, 1.0f) * 65535.0f)); p[0]=u&255; p[1]=(u>>8)&255; }\n"
    "    else if (k == 3) { p[0] = uchar(rint(clamp(v, 0.0f, 1.0f) * 255.0f)); }\n"
    "    else if (k == 4) { ushort u = as_type<ushort>(short(rint(clamp(v, -1.0f, 1.0f) * 32767.0f))); p[0]=u&255; p[1]=(u>>8)&255; }\n"
    "    else { p[0] = as_type<uchar>(char(rint(clamp(v, -1.0f, 1.0f) * 127.0f))); }\n"
    "}\n"
    "static inline uint fetch_index(const device uchar *ib, uint idx, uint indexed, int base_v, uint max_v) {\n"
    "    uint raw = (indexed == 2u)\n"
    "        ? (uint(ib[idx*4u]) | (uint(ib[idx*4u+1u]) << 8) | (uint(ib[idx*4u+2u]) << 16) | (uint(ib[idx*4u+3u]) << 24))\n"
    "        : (uint(ib[idx*2u]) | (uint(ib[idx*2u+1u]) << 8));\n"
    "    int v = int(raw) + base_v;\n"
    "    return uint(clamp(v, 0, max(int(max_v) - 1, 0)));\n"
    "}\n"
    "kernel void expand_rects_indirect(\n"
    "    const device uint *args [[buffer(0)]],\n"
    "    const device uchar *src [[buffer(1)]],\n"
    "    device uchar *dst [[buffer(2)]],\n"
    "    constant RectExpandParams &p [[buffer(3)]],\n"
    "    const device uchar *ib [[buffer(4)]],\n"
    "    uint rid [[thread_position_in_grid]]\n"
    ") {\n"
    "    uint rects = min(args[0] / 3u, p.max_rects);\n"
    "    if (rid >= rects || p.stride == 0 || p.src_verts == 0) return;\n"
    "    uint start_i = args[2];\n"
    "    uint v0, v1, v2;\n"
    "    if (p.indexed == 0u) {\n"
    "        uint last = p.src_verts - 1u;\n"
    "        v0 = min(start_i + rid * 3u, last);\n"
    "        v1 = min(v0 + 1u, last);\n"
    "        v2 = min(v0 + 2u, last);\n"
    "    } else {\n"
    "        int bv = as_type<int>(args[3]);\n"
    "        v0 = fetch_index(ib, start_i + rid * 3u, p.indexed, bv, p.src_verts);\n"
    "        v1 = fetch_index(ib, start_i + rid * 3u + 1u, p.indexed, bv, p.src_verts);\n"
    "        v2 = fetch_index(ib, start_i + rid * 3u + 2u, p.indexed, bv, p.src_verts);\n"
    "    }\n"
    "    uint s0 = v0 * p.stride;\n"
    "    uint s1 = v1 * p.stride;\n"
    "    uint s2 = v2 * p.stride;\n"
    "    uint right = 1u;\n"
    "    for (uint e = 0; e < p.elems_len; e++) {\n"
    "        uint k = p.elem_kind[e], off = p.elem_off[e], n = p.elem_n[e];\n"
    "        uint eb = elem_bytes(k);\n"
    "        if (k <= 1u && n >= 2u && off + 2u * eb <= p.stride) {\n"
    "            float2 q0 = float2(read_comp(src + s0 + off, k), read_comp(src + s0 + off + eb, k));\n"
    "            float2 q1 = float2(read_comp(src + s1 + off, k), read_comp(src + s1 + off + eb, k));\n"
    "            float2 q2 = float2(read_comp(src + s2 + off, k), read_comp(src + s2 + off + eb, k));\n"
    "            float d0 = abs(dot(q1 - q0, q2 - q0));\n"
    "            float d1 = abs(dot(q0 - q1, q2 - q1));\n"
    "            float d2 = abs(dot(q0 - q2, q1 - q2));\n"
    "            right = (d0 <= d1 && d0 <= d2) ? 0u : ((d1 <= d2) ? 1u : 2u);\n"
    "            break;\n"
    "        }\n"
    "    }\n"
    "    uint a = (right + 2u) % 3u, b = (right + 1u) % 3u;\n"
    "    uint sv[3] = { s0, s1, s2 };\n"
    "    uint map[6] = { 0u, 1u, 2u, a, b, a };\n"
    "    uint db = rid * 6u * p.stride;\n"
    "    for (uint slot = 0; slot < 6u; slot++) {\n"
    "        uint sp = sv[map[slot]], dp = db + slot * p.stride;\n"
    "        for (uint i = 0; i < p.stride; i++) dst[dp + i] = src[sp + i];\n"
    "    }\n"
    "    uint d5 = db + 5u * p.stride;\n"
    "    for (uint e = 0; e < p.elems_len; e++) {\n"
    "        uint k = p.elem_kind[e], off = p.elem_off[e], n = p.elem_n[e];\n"
    "        uint eb = elem_bytes(k);\n"
    "        uint inside = (off < p.stride) ? ((p.stride - off) / eb) : 0u;\n"
    "        uint cnt = min(n, inside);\n"
    "        for (uint c = 0; c < cnt; c++) {\n"
    "            uint co = off + c * eb;\n"
    "            float va = read_comp(src + sv[a] + co, k);\n"
    "            float vb = read_comp(src + sv[b] + co, k);\n"
    "            float vr = read_comp(src + sv[right] + co, k);\n"
    "            write_comp(dst + d5 + co, k, va + vb - vr);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "kernel void rewrite_rect_indirect(device uint *args [[buffer(0)]], constant RectRewriteParams &rw [[buffer(1)]]) {\n"
    "    uint rects = min(args[0] / 3u, rw.max_rects);\n"
    "    args[0] = rects * 6u;\n"
    "    args[2] = 0u;\n"
    "    if (rw.is_indexed != 0u) args[3] = args[4];\n"
    "}\n";

struct rect_expand_params {
    uint32_t stride, max_rects, elems_len, indexed, src_verts;
    uint32_t elem_off[16], elem_kind[16], elem_n[16];
};
struct rect_rewrite_params { uint32_t max_rects, is_indexed; };

static id<MTLComputePipelineState> expand_rects_pipeline(int rewrite)
{
    static id<MTLComputePipelineState> made[2];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:EXPAND_RECTS_SOURCE] options:nil error:&e];
        static NSString *names[2] = {@"expand_rects_indirect", @"rewrite_rect_indirect"};
        for (int i = 0; i < 2; i++) {
            id<MTLFunction> f = [l newFunctionWithName:names[i]];
            made[i] = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
            if (!made[i]) fprintf(stderr, "macbox_metal: expand_rects[%d] failed: %s\n", i, e.localizedDescription.UTF8String ?: "?");
        }
    });
    return made[rewrite ? 1 : 0];
}

static id<MTLComputePipelineState> clamp_batch_pipeline(void)
{
    static id<MTLComputePipelineState> made;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:CLAMP_SOURCE] options:nil error:&e];
        id<MTLFunction> f = [l newFunctionWithName:@"clamp_batch"];
        made = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
        if (!made) fprintf(stderr, "macbox_metal: indirect clamp did not build: %s\n", e.localizedDescription.UTF8String ?: "?");
    });
    return made;
}

struct clamp_job {
    u64 in_gpu;
    u64 count_gpu;
    uint32_t out_off, kind, stride, records, counted, widest, vertices, _pad;
};
_Static_assert(sizeof(struct clamp_job) == 48, "clamp_job must match MSL ClampJob (48 bytes)");

// Dispatches `n_jobs` clamp_job entries written at `scratch + jobs_off`.
static void dispatch_clamp_batch(id<MTLComputeCommandEncoder> compute, id<MTLBuffer> scratch, u64 jobs_off, u64 n_jobs)
{
    id<MTLComputePipelineState> p = clamp_batch_pipeline();
    if (!p || !scratch || !n_jobs) return;
    [compute setComputePipelineState:p];
    [compute setBuffer:scratch offset:jobs_off atIndex:0];
    [compute setBuffer:scratch offset:0 atIndex:1];
    [compute setBuffer:scratch offset:0 atIndex:2];
    [compute dispatchThreadgroups:MTLSizeMake(n_jobs, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}

// What the converter's emulated stages read at buffer 5 (object and mesh).
struct __attribute__((packed)) draw_info {
    uint16_t index_type;
    uint8_t topology, threads_per_patch;
    uint16_t primitives_per_mesh_group, object_group_vertices, mesh_group_primitives;
    uint16_t geometry_instances, patches_per_object_group, control_points;
    uint64_t index_buffer;
};
_Static_assert(sizeof(struct draw_info) == 24, "the converter's draw info is 24 bytes");

static float as_float(u64 bits)
{
    uint32_t b = (uint32_t)bits;
    float f;
    memcpy(&f, &b, 4);
    return f;
}

// A float clear channel for an integer target, saturated to the format's
// exact bounds in double precision, as D3D12's ClearRenderTargetView does.
// Under Rosetta the driver converts MTLClearColor's doubles to integer
// formats unchecked: +inf or >= 2^32 became 0 on R32Uint (a 0xFFFFFFFF
// sentinel cleared to 0) and 0x80000000 on R32Sint. Other formats as given.
static double clamp_int_clear(MTLPixelFormat fmt, int ch, float v)
{
    double d = (double)v, lo, hi;
    switch (fmt) {
    case MTLPixelFormatR8Uint: case MTLPixelFormatRG8Uint: case MTLPixelFormatRGBA8Uint:
        lo = 0.0; hi = 255.0; break;
    case MTLPixelFormatR8Sint: case MTLPixelFormatRG8Sint: case MTLPixelFormatRGBA8Sint:
        lo = -128.0; hi = 127.0; break;
    case MTLPixelFormatR16Uint: case MTLPixelFormatRG16Uint: case MTLPixelFormatRGBA16Uint:
        lo = 0.0; hi = 65535.0; break;
    case MTLPixelFormatR16Sint: case MTLPixelFormatRG16Sint: case MTLPixelFormatRGBA16Sint:
        lo = -32768.0; hi = 32767.0; break;
    case MTLPixelFormatR32Uint: case MTLPixelFormatRG32Uint: case MTLPixelFormatRGBA32Uint:
        lo = 0.0; hi = (double)UINT32_MAX; break;
    case MTLPixelFormatR32Sint: case MTLPixelFormatRG32Sint: case MTLPixelFormatRGBA32Sint:
        lo = (double)INT32_MIN; hi = (double)INT32_MAX; break;
    case MTLPixelFormatRGB10A2Uint:
        lo = 0.0; hi = ch == 3 ? 3.0 : 1023.0; break;
    default:
        return d;
    }
    if (isnan(d)) return 0.0;
    if (d <= lo) return lo;
    if (d >= hi) return hi;
    return trunc(d);
}

static MTLClearColor make_clear_color(MTLPixelFormat fmt, u64 w0, u64 w1)
{
    return MTLClearColorMake(clamp_int_clear(fmt, 0, as_float(w0)), clamp_int_clear(fmt, 1, as_float(w0 >> 32)),
                             clamp_int_clear(fmt, 2, as_float(w1)), clamp_int_clear(fmt, 3, as_float(w1 >> 32)));
}

// The stages a fence or barrier waits for or covers in a render pass.
static const MTLRenderStages ALL_RENDER = MTLRenderStageVertex | MTLRenderStageFragment | MTLRenderStageObject | MTLRenderStageMesh;

// Report the first few command buffers that caused GPU errors (not the victims
// of an earlier fault, code 1).
static void report_error(id<MTLCommandBuffer> done, u64 serial)
{
    static _Atomic u64 said, said_code1;
    NSError *e = done.error;
    if (e.code == 1) {
        if (atomic_fetch_add(&said_code1, 1) >= 4) return;
    } else if (atomic_fetch_add(&said, 1) >= 10) {
        return;
    }
    say_memory("a GPU error");
    // The serials around it, for MacBox's lifetime log (`metal::lifetime`):
    // the newest committed and the last the GPU finished (racy reads, for
    // the log only).
    fprintf(stderr, "macbox_metal: command buffer %llu failed: code %ld, %s (newest committed %llu, finished %llu)\n", serial,
            (long)e.code, e.localizedDescription.UTF8String ?: "?", last_serial, (u64)event.signaledValue);
}

// `MACBOX_METAL_TBDR_PIPELINE`: unset or anything else 1, `0` off, `2` the
// wider overlap (see `submit`).
static int tbdr_pipeline_mode(const char *v)
{
    if (!v || !v[0]) return 1;
    if (strcmp(v, "0") == 0) return 0;
    if (strcmp(v, "2") == 0) return 2;
    return 1;
}

// Whether a barrier with `header` makes the next render pass wait for the
// one before in all its stages, in TBDR mode `mode`.
static int barrier_serializes_render(u64 header, int mode)
{
    return mode < 2 || (header & K_BARRIER_NO_IND) == 0;
}

// 7: encodes one stream into one command buffer and commits it. `serial`
// gets the number the completion word reaches when the GPU has finished it.
// `bad` names the word where decoding stopped, when it did.
// ---- Placement sparse textures (MACBOX_TEX_SPARSE=1) ----
// A CPU-fed texture made sparse has no memory of its own: 16 KiB tiles of
// placement heaps are mapped to a subresource the first time the GPU
// writes it (an upload, a copy or a resolve into it), on an MTL4 command
// queue, before the command buffer that writes it runs. Unmapped tiles read
// as zero, which is what a subresource never written holds in a texture
// that has memory, so every read (sample at any LOD, texel load, blit,
// dimensions) returns what it would. Mapped tiles of a placement heap keep
// stale bytes, so a subresource newly mapped is first filled with zeros by
// a blit from a twin texture with nothing mapped. When MacBox uploads zeros
// over a whole subresource it asks (`K_SPARSE_UNMAP`) for its tiles back:
// they are unmapped once the command buffer of that submission is done and
// go to the next mapping. A texture's tiles are freed when its Metal object
// goes away (after `memory::bury`'s grave frames and its views). The mip
// tail of a slice (one 16 KiB tile) is mapped whole and never unmapped.
//
// The heaps are sized to what is mapped, because a heap costs its whole
// size while one tile of it is in use (with 32 MiB heaps for everything, a
// measured run held 4.59 GiB of heaps for 2.18 GiB of tiles once textures
// had come and gone). A subresource of a shared heap's size or more gets a
// heap of exactly its size, which goes when the subresource does. Smaller
// ones share heaps of `sp_shared_tiles` tiles (1 MiB; another size with
// MACBOX_TEX_SPARSE_HEAP_KB, 1024 to 32768), each taken from the fullest
// heap it fits in whole, so that heaps little used drain and are released.
typedef uint32_t u32;
#define SP_PAGE MTLSparsePageSize16
#define SP_TILE 16384u
#define SP_SHARED_MAX 2048u
// Tiles of a shared heap for a value of MACBOX_TEX_SPARSE_HEAP_KB: 64
// (1 MiB) by default, whole 1 MiB steps, 32 MiB at most.
static u32 sp_shared_tiles_for(const char *v)
{
    u64 kb = v && v[0] ? strtoull(v, NULL, 10) : 1024;
    u64 tiles = kb / (SP_TILE / 1024) / 64 * 64;
    if (tiles < 64) tiles = 64;
    if (tiles > SP_SHARED_MAX) tiles = SP_SHARED_MAX;
    return (u32)tiles;
}
static u32 sp_shared_tiles;  // set with the first sparse texture
static id sp_queue;  // id<MTL4CommandQueue>, made with the first sparse texture
static id<MTLSharedEvent> sp_event;
static u64 sp_value;
static int sp_state;  // 0 untried, 1 available, -1 not available
static os_unfair_lock sp_lock = OS_UNFAIR_LOCK_INIT;
static NSMutableArray *sp_heaps;  // MBSpHeap, or NSNull where one was released
// Per slot of `sp_heaps` (sp_lock held): what is there, and for a shared
// heap its free tiles (0 for any other slot), so that the walks over
// thousands of heaps touch no object.
enum { SP_SLOT_HEAP = 1, SP_SLOT_SHARED = 2, SP_SLOT_EMPTY = 4 };
static uint8_t *sp_slot_state;
static u32 *sp_slot_free;
static u32 sp_slots, sp_slots_cap;
static _Atomic u64 sp_heap_tiles;  // tiles of every heap
static NSMutableDictionary<NSString *, id<MTLTexture>> *sp_twins;
static _Atomic u64 sp_tex_cnt, sp_dense_bytes, sp_mapped_tiles, sp_heap_cnt, sp_maps, sp_unmaps, sp_fallbacks, sp_zero_fills,
    sp_heaps_released;
static char sp_key;
static id<MTLTexture> sp_twin(id<MTLTexture> t);

@interface MBSpHeap : NSObject {
@public
    id<MTLHeap> heap;
    uint64_t bits[SP_SHARED_MAX / 64];  // a shared heap's tiles in use
    u32 tiles, used;
    int shared;  // else one subresource's own, of exactly its size
    u64 empty_serial, empty_value;
}
@end
@implementation MBSpHeap
@end

struct sp_run { u32 heap, start, count; };

// A sparse texture's tiles go back when its Metal object goes away (the
// MBSparse dealloc), not when MacBox releases its handle: a view of the
// texture, or the residency set until its next commit, still holds the
// object and may still read it, as it would a dense texture's memory. Freed
// earlier, the tiles' heap could be released under a texture still read,
// and the GPU faulted on the address (kIOGPUCommandBufferCallbackErrorPageFault).
// The dealloc may run anywhere, a residency commit (residency_lock held)
// included, so it only queues the runs here under this leaf lock; they are
// freed under sp_lock by the next sparse_prepare (sp_reap_dead_locked).
struct sp_dead { struct sp_run *r; u32 n; };
static os_unfair_lock sp_dead_lock = OS_UNFAIR_LOCK_INIT;
static struct sp_dead *sp_dead;
static u32 sp_dead_n, sp_dead_cap;
// Empty heaps kept for the next mappings rather than released, in tiles
// (MACBOX_TEX_SPARSE_SPARE_MB, 32 MiB by default, 0 to 1024): textures come
// and go in waves while streaming, and each release and new heap is a
// residency change. One shared heap is kept whatever this is.
static u32 sp_spare_tiles;
static _Atomic u64 sp_heaps_reused;
// Fault bisection switches (GPU page faults were seen minutes into play with
// sparse textures on; neither changes a texel):
// MACBOX_TEX_SPARSE_KEEP_HEAPS=1 never releases an empty placement heap (its
// tiles only go to later mappings), so no tile mapping can ever outlive its
// heap; heaps then cost their high-water mark.
// MACBOX_TEX_SPARSE_UNMAP=0 ignores the requests to give back the tiles of a
// subresource uploaded as all zeros: it stays mapped (and holds zeros).
static int sp_keep_heaps, sp_no_unmap;
// When (now_ns) a heap was last released, tiles were last unmapped, and the
// tiles of a gone texture were last freed: printed at a GPU error to tell
// which of those came just before it.
static _Atomic u64 sp_last_release_ns, sp_last_unmap_ns, sp_last_dead_ns, sp_dead_runs_freed;
static u32 sp_spare_tiles_for(const char *v)
{
    u64 mb = v && v[0] ? strtoull(v, NULL, 10) : 32;
    if (mb > 1024) mb = 1024;
    return (u32)(mb * (1048576 / SP_TILE));
}

@interface MBSparse : NSObject {
@public
    u32 slices, levels, tail, per_slice, tail_tiles;
    u32 tw[16], th[16];
    u64 dense_bytes;
    uint8_t *mapped;
    struct sp_run **runs;
    u32 *nruns;
}
@end

static void sp_free_runs_locked(struct sp_run *r, u32 n, u64 serial, u64 value)
{
    for (u32 k = 0; k < n; k++) {
        if (r[k].heap >= sp_heaps.count) continue;
        MBSpHeap *h = sp_heaps[r[k].heap];
        if (![h isKindOfClass:[MBSpHeap class]]) continue;
        if (h->shared) {
            for (u32 i = r[k].start; i < r[k].start + r[k].count; i++) h->bits[i >> 6] &= ~(1ull << (i & 63));
            sp_slot_free[r[k].heap] += r[k].count;
        }
        if (r[k].count > h->used) {
            // Never seen; a heap released under mapped tiles would fault.
            static int said;
            if (!said++) fprintf(stderr, "macbox_metal: sparse textures: a heap's tile count went below zero; it is kept\n");
            h->used = 0;
            atomic_fetch_sub(&sp_mapped_tiles, r[k].count);
            continue;
        }
        h->used -= r[k].count;
        if (!h->used) {
            h->empty_serial = serial;
            h->empty_value = value;
            sp_slot_state[r[k].heap] |= SP_SLOT_EMPTY;
        }
        atomic_fetch_sub(&sp_mapped_tiles, r[k].count);
    }
}

@implementation MBSparse
// The Metal texture is gone: its tiles wait in `sp_dead` (see there).
- (void)dealloc
{
    u32 subs = slices * per_slice;
    os_unfair_lock_lock(&sp_dead_lock);
    for (u32 s = 0; s < subs; s++) {
        if (!runs || !runs[s]) continue;
        if (!nruns[s]) {
            free(runs[s]);
        } else {
            if (sp_dead_n == sp_dead_cap) {
                u32 cap = sp_dead_cap ? sp_dead_cap * 2 : 256;
                struct sp_dead *d = realloc(sp_dead, cap * sizeof *d);
                if (!d) {
                    // The tiles stay counted as used: never freed, never faulted on.
                    free(runs[s]);
                    runs[s] = NULL;
                    continue;
                }
                sp_dead = d;
                sp_dead_cap = cap;
            }
            sp_dead[sp_dead_n++] = (struct sp_dead){runs[s], nruns[s]};
        }
        runs[s] = NULL;
    }
    os_unfair_lock_unlock(&sp_dead_lock);
    // Counted only once sp_make made it whole (with `runs`).
    if (runs) {
        atomic_fetch_sub(&sp_tex_cnt, 1);
        atomic_fetch_sub(&sp_dense_bytes, dense_bytes);
    }
    free(runs);
    free(nruns);
    free(mapped);
}
@end

static MBSparse *sp_info(id object, u32 *level, u32 *slice)
{
    if (!object || !atomic_load(&sp_tex_cnt)) return nil;
    MBSparse *s = objc_getAssociatedObject(object, &sp_key);
    if (s) return s;
    if (![object conformsToProtocol:@protocol(MTLTexture)]) return nil;
    id<MTLTexture> t = object;
    id<MTLTexture> parent = t.parentTexture;
    if (!parent) return nil;
    s = objc_getAssociatedObject(parent, &sp_key);
    if (s) {
        *level += (u32)t.parentRelativeLevel;
        *slice += (u32)t.parentRelativeSlice;
    }
    return s;
}

static int sp_available(void)
{
    if (sp_state) return sp_state > 0;
    sp_state = -1;
    if (@available(macOS 26.0, *)) {
        id<MTL4CommandQueue> q4 = [device newMTL4CommandQueue];
        id<MTLSharedEvent> ev = [device newSharedEvent];
        if (q4 && ev && [device sparseTileSizeInBytesForSparsePageSize:SP_PAGE] == SP_TILE) {
            sp_queue = q4;
            sp_event = ev;
            sp_heaps = [NSMutableArray new];
            sp_shared_tiles = sp_shared_tiles_for(getenv("MACBOX_TEX_SPARSE_HEAP_KB"));
            sp_spare_tiles = sp_spare_tiles_for(getenv("MACBOX_TEX_SPARSE_SPARE_MB"));
            sp_twins = [NSMutableDictionary new];
            const char *keep = getenv("MACBOX_TEX_SPARSE_KEEP_HEAPS"), *unmap = getenv("MACBOX_TEX_SPARSE_UNMAP");
            sp_keep_heaps = keep && !strcmp(keep, "1");
            sp_no_unmap = unmap && !strcmp(unmap, "0");
            if (sp_keep_heaps) fprintf(stderr, "macbox_metal: MACBOX_TEX_SPARSE_KEEP_HEAPS=1: empty placement heaps are kept for later mappings, never released\n");
            if (sp_no_unmap) fprintf(stderr, "macbox_metal: MACBOX_TEX_SPARSE_UNMAP=0: subresources uploaded as zeros keep their tiles\n");
            sp_state = 1;
        }
    }
    fprintf(stderr, "macbox_metal: sparse textures %s\n", sp_state > 0 ? "available (placement heaps, 16 KiB tiles)" : "not available on this system");
    return sp_state > 0;
}

// A sparse texture for `d` (2D or 2D array, one sample, private, neither a
// target nor shader-written), or nil.
static id<MTLTexture> sp_make(MTLTextureDescriptor *d)
{
    if (d.textureType != MTLTextureType2D && d.textureType != MTLTextureType2DArray) return nil;
    if (d.sampleCount != 1 || d.mipmapLevelCount < 2 || d.mipmapLevelCount > 16 || d.storageMode != MTLStorageModePrivate) return nil;
    if (d.usage & (MTLTextureUsageRenderTarget | MTLTextureUsageShaderWrite)) return nil;
    pthread_mutex_lock(&submit_lock);
    int ok = sp_available();
    pthread_mutex_unlock(&submit_lock);
    if (!ok) return nil;
    id<MTLTexture> t = nil;
    MBSparse *s = [MBSparse new];
    if (@available(macOS 26.0, *)) {
        MTLTextureDescriptor *sd = [d copy];
        sd.placementSparsePageSize = SP_PAGE;
        t = [device newTextureWithDescriptor:sd];
        if (!t) {
            atomic_fetch_add(&sp_fallbacks, 1);
            return nil;
        }
        s->slices = d.textureType == MTLTextureType2DArray ? (u32)d.arrayLength : 1;
        s->levels = (u32)d.mipmapLevelCount;
        s->tail = (u32)MIN(t.firstMipmapInTail, (NSUInteger)s->levels);
        s->per_slice = s->tail < s->levels ? s->tail + 1 : s->levels;
        s->tail_tiles = s->tail < s->levels ? (u32)((t.tailSizeInBytes + SP_TILE - 1) / SP_TILE) : 0;
        if (s->tail < s->levels && !s->tail_tiles) s->tail_tiles = 1;
        MTLSize ts = [device sparseTileSizeWithTextureType:d.textureType pixelFormat:d.pixelFormat sampleCount:1 sparsePageSize:SP_PAGE];
        if (!ts.width || !ts.height) {
            atomic_fetch_add(&sp_fallbacks, 1);
            return nil;
        }
        for (u32 l = 0; l < s->tail && l < 16; l++) {
            NSUInteger w = MAX(d.width >> l, 1u), h = MAX(d.height >> l, 1u);
            s->tw[l] = (u32)((w + ts.width - 1) / ts.width);
            s->th[l] = (u32)((h + ts.height - 1) / ts.height);
        }
    }
    // The zeros a newly mapped subresource is filled with come from a twin.
    pthread_mutex_lock(&submit_lock);
    id<MTLTexture> twin = sp_twin(t);
    pthread_mutex_unlock(&submit_lock);
    if (!twin) {
        atomic_fetch_add(&sp_fallbacks, 1);
        return nil;
    }
    u32 subs = s->slices * s->per_slice;
    s->mapped = calloc(subs, 1);
    s->runs = calloc(subs, sizeof(struct sp_run *));
    s->nruns = calloc(subs, sizeof(u32));
    s->dense_bytes = (u64)[device heapTextureSizeAndAlignWithDescriptor:d].size;
    objc_setAssociatedObject(t, &sp_key, s, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    atomic_fetch_add(&sp_tex_cnt, 1);
    atomic_fetch_add(&sp_dense_bytes, s->dense_bytes);
    return t;
}

// A new placement heap of `tiles` tiles in a free slot of `sp_heaps`: its
// slot, or UINT32_MAX.
static u32 sp_new_heap_locked(u32 tiles, int shared)
{
    id<MTLHeap> mh = nil;
    if (@available(macOS 26.0, *)) {
        MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
        hd.type = MTLHeapTypePlacement;
        hd.storageMode = MTLStorageModePrivate;
        hd.hazardTrackingMode = MTLHazardTrackingModeUntracked;
        hd.maxCompatiblePlacementSparsePageSize = SP_PAGE;
        hd.size = (NSUInteger)tiles * SP_TILE;
        mh = [device newHeapWithDescriptor:hd];
    }
    if (!mh) return UINT32_MAX;
    u32 slot = 0;
    while (slot < sp_slots && sp_slot_state[slot]) slot++;
    if (slot == sp_slots) {
        if (sp_slots == sp_slots_cap) {
            u32 cap = sp_slots_cap ? sp_slots_cap * 2 : 256;
            uint8_t *st = realloc(sp_slot_state, cap);
            if (st) sp_slot_state = st;
            u32 *fr = realloc(sp_slot_free, cap * sizeof *fr);
            if (fr) sp_slot_free = fr;
            if (!st || !fr) return UINT32_MAX;
            sp_slots_cap = cap;
        }
        [sp_heaps addObject:[NSNull null]];
        sp_slots++;
    }
    MBSpHeap *h = [MBSpHeap new];
    h->heap = mh;
    h->tiles = tiles;
    h->shared = shared;
    // Heaps come and go with the textures: the residency set for those.
    make_resident_in(mh, 1);
    sp_heaps[slot] = h;
    sp_slot_state[slot] = SP_SLOT_HEAP | (shared ? SP_SLOT_SHARED : 0) | SP_SLOT_EMPTY;
    sp_slot_free[slot] = shared ? tiles : 0;
    atomic_fetch_add(&sp_heap_cnt, 1);
    atomic_fetch_add(&sp_heap_tiles, tiles);
    return slot;
}

// The slot of the shared heap `want` tiles should come from: the fullest
// one with that many free (the least free tiles that are enough), or
// UINT32_MAX when none has. `free_tiles[i]` is slot i's free tiles, 0 for
// a slot that holds no shared heap.
static u32 sp_pick_shared(const u32 *free_tiles, u32 slots, u32 want)
{
    u32 best = UINT32_MAX, best_free = UINT32_MAX;
    for (u32 i = 0; i < slots; i++) {
        u32 f = free_tiles[i];
        if (f >= want && f < best_free) {
            best = i;
            best_free = f;
            if (f == want) break;
        }
    }
    return best;
}

// `n` tiles as runs: a heap of their own for a shared heap's size or more,
// else (and if that heap cannot be made) from shared heaps, a shared
// heap's worth at a time from the fullest one that has it.
static int sp_alloc_locked(u32 n, struct sp_run **out, u32 *nout)
{
    u32 cap = 4, cnt = 0, need = n;
    struct sp_run *r = malloc(cap * sizeof *r);
    if (n >= sp_shared_tiles) {
        // An empty heap of a subresource of the same size first (kept by
        // sp_trim_locked): already resident, no new allocation. Tiles of a
        // texture gone may still be mapped over it, which nothing reads.
        // With MACBOX_TEX_SPARSE_KEEP_HEAPS=1 nothing is released, so an
        // empty heap of up to twice the size is taken too (the smallest
        // that fits): the run starts at its tile 0, the rest stays unused.
        u32 hi = UINT32_MAX, best = UINT32_MAX, most = sp_keep_heaps ? 2 * n : n;
        for (u32 i = 0; i < sp_slots; i++) {
            if ((sp_slot_state[i] & (SP_SLOT_HEAP | SP_SLOT_SHARED | SP_SLOT_EMPTY)) != (SP_SLOT_HEAP | SP_SLOT_EMPTY)) continue;
            u32 tiles = ((MBSpHeap *)sp_heaps[i])->tiles;
            if (tiles >= n && tiles <= most && tiles < best) {
                hi = i;
                best = tiles;
                if (tiles == n) break;
            }
        }
        if (hi != UINT32_MAX) atomic_fetch_add(&sp_heaps_reused, 1);
        if (hi == UINT32_MAX) hi = sp_new_heap_locked(n, 0);
        if (hi != UINT32_MAX) {
            MBSpHeap *h = sp_heaps[hi];
            h->used = n;
            sp_slot_state[hi] &= ~SP_SLOT_EMPTY;
            r[cnt++] = (struct sp_run){hi, 0, n};
            need = 0;
        }
    }
    while (need) {
        u32 want = MIN(need, sp_shared_tiles);
        u32 hi = sp_pick_shared(sp_slot_free, sp_slots, want);
        if (hi == UINT32_MAX) hi = sp_new_heap_locked(sp_shared_tiles, 1);
        if (hi == UINT32_MAX) break;
        MBSpHeap *h = sp_heaps[hi];
        u32 left = want;
        for (u32 i = 0; i < h->tiles && left;) {
            if ((i & 63) == 0 && h->bits[i >> 6] == ~0ull) {
                i += 64;
                continue;
            }
            if (h->bits[i >> 6] >> (i & 63) & 1) {
                i++;
                continue;
            }
            u32 j = i;
            while (j < h->tiles && j - i < left && !(h->bits[j >> 6] >> (j & 63) & 1)) j++;
            for (u32 k = i; k < j; k++) h->bits[k >> 6] |= 1ull << (k & 63);
            if (cnt == cap) r = realloc(r, (cap *= 2) * sizeof *r);
            r[cnt++] = (struct sp_run){hi, i, j - i};
            left -= j - i;
            i = j;
        }
        u32 took = want - left;  // `want`: the slot's free count said so
        h->used += took;
        sp_slot_free[hi] -= took;
        sp_slot_state[hi] &= ~SP_SLOT_EMPTY;
        need -= took;
        if (!took) break;
    }
    atomic_fetch_add(&sp_mapped_tiles, n - need);
    if (need) {  // no heap could be made
        sp_free_runs_locked(r, cnt, last_serial, sp_value);
        free(r);
        return 0;
    }
    *out = r;
    *nout = cnt;
    return 1;
}

// Frees the tiles of sparse textures whose Metal object went away (see
// `sp_dead`), as of the work committed so far.
static void sp_reap_dead_locked(void)
{
    os_unfair_lock_lock(&sp_dead_lock);
    struct sp_dead *d = sp_dead;
    u32 n = sp_dead_n;
    sp_dead = NULL;
    sp_dead_n = sp_dead_cap = 0;
    os_unfair_lock_unlock(&sp_dead_lock);
    for (u32 i = 0; i < n; i++) {
        sp_free_runs_locked(d[i].r, d[i].n, last_serial, sp_value);
        free(d[i].r);
    }
    free(d);
    if (n) {
        atomic_store(&sp_last_dead_ns, now_ns());
        atomic_fetch_add(&sp_dead_runs_freed, n);
    }
}

// Releases heaps that have been empty since work that is now done, keeping
// one shared heap and up to `sp_spare_tiles` of empty heaps for the next
// mappings.
static void sp_trim_locked(void)
{
    if (sp_keep_heaps) return;  // MACBOX_TEX_SPARSE_KEEP_HEAPS=1
    u64 done = event.signaledValue, sdone = sp_event.signaledValue;
    int spare = 0;
    u32 spare_tiles = 0;
    for (u32 hi = 0; hi < sp_slots; hi++) {
        if (!(sp_slot_state[hi] & SP_SLOT_EMPTY)) continue;
        MBSpHeap *h = sp_heaps[hi];
        if (h->shared && !spare) {
            spare = 1;
            continue;
        }
        if (spare_tiles + h->tiles <= sp_spare_tiles) {
            spare_tiles += h->tiles;
            continue;
        }
        if (done < h->empty_serial || sdone < h->empty_value) continue;
        leave_residency(h->heap);
        atomic_fetch_sub(&sp_heap_cnt, 1);
        atomic_fetch_sub(&sp_heap_tiles, h->tiles);
        atomic_fetch_add(&sp_heaps_released, 1);
        atomic_store(&sp_last_release_ns, now_ns());
        sp_heaps[hi] = [NSNull null];
        sp_slot_state[hi] = 0;
        sp_slot_free[hi] = 0;
    }
}

// A texture of `t`'s format with nothing mapped (it reads zero) to copy
// zeros from: of `t`'s size and levels for block formats, whose copies must
// end at a texture's edge, else 16384 square for any size.
static id<MTLTexture> sp_twin(id<MTLTexture> t)
{
    MTLPixelFormat f = t.pixelFormat;
    int block = f >= MTLPixelFormatBC1_RGBA && f <= MTLPixelFormatBC7_RGBAUnorm_sRGB;
    NSString *key = block ? [NSString stringWithFormat:@"%lu/%lu/%lu/%lu", (unsigned long)f, (unsigned long)t.width,
                                                       (unsigned long)t.height, (unsigned long)t.mipmapLevelCount]
                          : [NSString stringWithFormat:@"%lu", (unsigned long)f];
    id<MTLTexture> z = sp_twins[key];
    if (z) return z;
    if (@available(macOS 26.0, *)) {
        MTLTextureDescriptor *d = [MTLTextureDescriptor new];
        d.textureType = MTLTextureType2D;
        d.pixelFormat = f;
        d.width = block ? t.width : 16384;
        d.height = block ? t.height : 16384;
        d.mipmapLevelCount = block ? t.mipmapLevelCount : 1;
        d.storageMode = MTLStorageModePrivate;
        d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
        d.usage = MTLTextureUsageShaderRead;
        d.placementSparsePageSize = SP_PAGE;
        z = [device newTextureWithDescriptor:d];
    }
    if (!z) return nil;
    make_resident(z);
    sp_twins[key] = z;
    return z;
}

struct sp_fill { __unsafe_unretained id<MTLTexture> t; u32 level, slice; };

// Maps every subresource the stream writes that has no tiles, on the MTL4
// queue, and fills them with zeros in a command buffer of their own that
// waits for the mapping; returns the value `commands` must wait for (0: no
// mapping). Collects the stream's unmap requests in `*unmaps` (submit lock held).
static u64 sparse_prepare(const u64 *w, u64 words, NSMutableData **unmaps)
{
    // With no sparse texture left, heaps and tiles of gone ones still go back.
    if (sp_state <= 0 || (!atomic_load(&sp_tex_cnt) && !atomic_load(&sp_heap_cnt))) return 0;
    // A released sparse texture lives on in the churn residency set until
    // that set is committed, and its tiles go back only once it is gone (its
    // MBSparse dealloc). A submit commits the sets only when something was
    // added, so with no additions (no new wraps or textures: an idle stretch,
    // or the tests) its tiles and heaps were never given back. Its removal
    // is committed here, before the stream that follows, which no longer
    // names the texture.
    if (atomic_exchange(&sp_released_uncommitted, 0)) {
        os_unfair_lock_lock(&residency_lock);
        if (churn_removed || churn_added) {
            [residency_churn commit];
            churn_added = 0;
            churn_removed = 0;
        }
        os_unfair_lock_unlock(&residency_lock);
    }
    struct sp_fill *fills = NULL;
    u64 nfill = 0, capfill = 0, mapped_any = 0;
    if (@available(macOS 26.0, *)) {
        id<MTL4CommandQueue> q4 = sp_queue;
        MTL4UpdateSparseTextureMappingOperation *ops = NULL;
        u64 nops = 0, capops = 0;
        id<MTLTexture> op_tex = nil;
        u32 op_heap = 0;
#define SP_FLUSH() do { \
            if (nops) { \
                MBSpHeap *_h = sp_heaps[op_heap]; \
                [q4 updateTextureMappings:op_tex heap:_h->heap operations:ops count:nops]; \
                nops = 0; \
            } \
        } while (0)
        os_unfair_lock_lock(&sp_lock);
        sp_reap_dead_locked();
        sp_trim_locked();
        // Command buffers already committed may still read subresources that
        // are mapped here, and read zero while they are not: tiles appear
        // (with stale bytes until the zero fill) only once those are done.
        int waited = 0;
        for (u64 i = 0; i < words;) {
            u64 h = w[i], k = h & 0xffff, l = (h >> 16) & 0xffff;
            if (l == 0 || i + l > words) break;
            const u64 *o = w + i + 1;
            u64 th = 0;
            u32 level = 0, slice = 0;
            if (k == K_UPLOAD && l == 14) { th = o[4]; level = (u32)o[5]; slice = (u32)o[6]; }
            else if (k == K_COPY_TEXTURE && l == 16) { th = o[9]; slice = (u32)o[10]; level = (u32)o[11]; }
            else if (k == K_RESOLVE && l >= 5) { th = o[2]; level = (u32)(o[3] & 0xffff); slice = (u32)(o[3] >> 16); }
            else if (k == K_SPARSE_UNMAP && l == 4) {
                if (!*unmaps) *unmaps = [NSMutableData new];
                [*unmaps appendBytes:o length:3 * sizeof(u64)];
            }
            i += l;
            if (!th) continue;
            id<MTLTexture> t = OBJ(th);
            MBSparse *s = sp_info(t, &level, &slice);
            if (!s || level >= s->levels || slice >= s->slices) continue;
            if (t.parentTexture && objc_getAssociatedObject(t, &sp_key) == nil) t = t.parentTexture;
            u32 lv = level < s->tail ? level : s->tail;
            u32 sub = slice * s->per_slice + lv;
            if (s->mapped[sub]) continue;
            u32 n = lv < s->tail ? s->tw[lv] * s->th[lv] : s->tail_tiles;
            struct sp_run *r = NULL;
            u32 nr = 0;
            if (!sp_alloc_locked(n, &r, &nr)) {
                static int said;
                if (!said++) fprintf(stderr, "macbox_metal: sparse textures: no placement heap for %u tiles; the write is dropped\n", n);
                continue;
            }
            if (!waited) {
                [q4 waitForEvent:event value:last_serial];
                waited = 1;
            }
            s->mapped[sub] = 1;
            s->runs[sub] = r;
            s->nruns[sub] = nr;
            atomic_fetch_add(&sp_maps, 1);
            mapped_any = 1;
            // Tiles go in X then Y order; a run fills whole rows where it can.
            u32 tw = lv < s->tail ? s->tw[lv] : s->tail_tiles, at = 0;
            for (u32 q = 0; q < nr; q++) {
                u32 left = r[q].count, off = r[q].start;
                if (op_tex != t || op_heap != r[q].heap) {
                    SP_FLUSH();
                    op_tex = t;
                    op_heap = r[q].heap;
                }
                while (left) {
                    u32 x = at % tw, y = at / tw, cw, ch;
                    if (x == 0 && left >= tw && lv < s->tail) { cw = tw; ch = left / tw; }
                    else { cw = MIN(left, tw - x); ch = 1; }
                    if (nops == capops) ops = realloc(ops, (capops = capops ? capops * 2 : 64) * sizeof *ops);
                    MTL4UpdateSparseTextureMappingOperation op = {0};
                    op.mode = MTLSparseTextureMappingModeMap;
                    op.textureRegion = MTLRegionMake2D(x, lv < s->tail ? y : 0, cw, ch);
                    op.textureLevel = lv;
                    op.textureSlice = slice;
                    op.heapOffset = off;
                    ops[nops++] = op;
                    off += cw * ch;
                    at += cw * ch;
                    left -= cw * ch;
                }
            }
            // Zeros for what this subresource held before (stale tiles otherwise):
            // the level, or every level of the tail.
            for (u32 zl = lv; zl < (lv < s->tail ? lv + 1 : s->levels); zl++) {
                if (nfill == capfill) fills = realloc(fills, (capfill = capfill ? capfill * 2 : 32) * sizeof *fills);
                fills[nfill++] = (struct sp_fill){t, zl, slice};
            }
        }
        SP_FLUSH();
#undef SP_FLUSH
        os_unfair_lock_unlock(&sp_lock);
        free(ops);
        if (!mapped_any) {
            free(fills);
            return 0;
        }
        u64 value = ++sp_value;
        [q4 signalEvent:sp_event value:value];
        id<MTLCommandBuffer> zcb = [queue commandBufferWithUnretainedReferences];
        NSMutableArray *keep = [NSMutableArray new];
        for (u64 f = 0; f < nfill; f++) {
            id<MTLTexture> z = sp_twin(fills[f].t);
            [keep addObject:z ? (id)z : (id)[NSNull null]];
        }
        // New placement heaps joined the wraps' set (make_resident_in(.., 1)):
        // both sets are committed before the zero fill that writes them is.
        os_unfair_lock_lock(&residency_lock);
        commit_residency_locked(0);
        os_unfair_lock_unlock(&residency_lock);
        [zcb encodeWaitForEvent:sp_event value:value];
        id<MTLBlitCommandEncoder> zb = [zcb blitCommandEncoder];
        for (u64 f = 0; f < nfill; f++) {
            id<MTLTexture> t = fills[f].t, z = keep[f];
            if ((id)z == [NSNull null]) continue;
            u32 lvl = fills[f].level;
            NSUInteger lw = MAX(t.width >> lvl, 1u), lh = MAX(t.height >> lvl, 1u);
            [zb copyFromTexture:z sourceSlice:0 sourceLevel:(z.mipmapLevelCount > 1 ? lvl : 0) sourceOrigin:MTLOriginMake(0, 0, 0)
                     sourceSize:MTLSizeMake(lw, lh, 1) toTexture:t destinationSlice:fills[f].slice destinationLevel:lvl
              destinationOrigin:MTLOriginMake(0, 0, 0)];
        }
        atomic_fetch_add(&sp_zero_fills, nfill);
        [zb updateFence:fence];
        [zb endEncoding];
        [zcb addCompletedHandler:^(id<MTLCommandBuffer> done) {
            (void)keep;
            if (done.status == MTLCommandBufferStatusError && error_word) {
                atomic_fetch_add(error_word, 1);
                fprintf(stderr, "macbox_metal: sparse zero fill failed: %s\n", done.error.localizedDescription.UTF8String ?: "?");
            }
        }];
        attach_residency(zcb);
        [zcb commit];
        free(fills);
        return value;
    }
    return 0;
}

// After the command buffer of serial `serial` was committed: its unmap
// requests (texture, level, slice), once it has run (submit lock held).
static void sparse_unmap_after(u64 serial, NSData *unmaps)
{
    if (!unmaps.length || sp_state <= 0 || sp_no_unmap) return;
    if (@available(macOS 26.0, *)) {
        id<MTL4CommandQueue> q4 = sp_queue;
        const u64 *u = unmaps.bytes;
        u64 n = unmaps.length / (3 * sizeof(u64)), did = 0;
        os_unfair_lock_lock(&sp_lock);
        for (u64 k = 0; k < n; k++) {
            u32 level = (u32)u[3 * k + 1], slice = (u32)u[3 * k + 2];
            id<MTLTexture> t = OBJ(u[3 * k]);
            MBSparse *s = sp_info(t, &level, &slice);
            if (!s || level >= s->levels || slice >= s->slices || level >= s->tail) continue;
            if (t.parentTexture && objc_getAssociatedObject(t, &sp_key) == nil) t = t.parentTexture;
            u32 sub = slice * s->per_slice + level;
            if (!s->mapped[sub]) continue;
            if (!did) [q4 waitForEvent:event value:serial];
            MTL4UpdateSparseTextureMappingOperation op = {0};
            op.mode = MTLSparseTextureMappingModeUnmap;
            op.textureRegion = MTLRegionMake2D(0, 0, s->tw[level], s->th[level]);
            op.textureLevel = level;
            op.textureSlice = slice;
            [q4 updateTextureMappings:t heap:nil operations:&op count:1];
            did++;
            s->mapped[sub] = 0;
            sp_free_runs_locked(s->runs[sub], s->nruns[sub], serial, sp_value + 1);
            free(s->runs[sub]);
            s->runs[sub] = NULL;
            s->nruns[sub] = 0;
        }
        os_unfair_lock_unlock(&sp_lock);
        if (did) {
            [q4 signalEvent:sp_event value:++sp_value];
            atomic_fetch_add(&sp_unmaps, did);
            atomic_store(&sp_last_unmap_ns, now_ns());
        }
    }
}

// 18: the sparse textures' counters (`MACBOX_TEX_SPARSE`).
struct sparse_stats_args { u64 available, textures, dense_bytes, mapped_bytes, heap_bytes, heaps, maps, unmaps, fallbacks, zero_fills, released, twins; };
static NTSTATUS sparse_stats(void *p)
{
    struct sparse_stats_args *a = p;
    a->available = sp_state > 0;
    a->textures = atomic_load(&sp_tex_cnt);
    a->dense_bytes = atomic_load(&sp_dense_bytes);
    a->mapped_bytes = atomic_load(&sp_mapped_tiles) * SP_TILE;
    a->heaps = atomic_load(&sp_heap_cnt);
    a->heap_bytes = atomic_load(&sp_heap_tiles) * SP_TILE;
    a->maps = atomic_load(&sp_maps);
    a->unmaps = atomic_load(&sp_unmaps);
    a->fallbacks = atomic_load(&sp_fallbacks);
    a->zero_fills = atomic_load(&sp_zero_fills);
    a->released = atomic_load(&sp_heaps_released);
    pthread_mutex_lock(&submit_lock);
    a->twins = sp_twins.count;
    pthread_mutex_unlock(&submit_lock);
    return 0;
}

static void sparse_report_line(void)
{
    if (sp_state <= 0) return;
    u64 dense = atomic_load(&sp_dense_bytes), heaps = atomic_load(&sp_heap_tiles) * SP_TILE;
    fprintf(stderr,
            "macbox_metal: sparse textures: %llu, dense size %.2f GiB, mapped %.2f GiB, placement heaps %llu (%.2f GiB), "
            "saved %.2f GiB; maps %llu unmaps %llu zero fills %llu heaps released %llu reused %llu fallbacks %llu\n",
            (unsigned long long)atomic_load(&sp_tex_cnt), dense / 1073741824.0,
            atomic_load(&sp_mapped_tiles) * (double)SP_TILE / 1073741824.0, (unsigned long long)atomic_load(&sp_heap_cnt),
            heaps / 1073741824.0, ((double)dense - (double)heaps) / 1073741824.0, (unsigned long long)atomic_load(&sp_maps),
            (unsigned long long)atomic_load(&sp_unmaps), (unsigned long long)atomic_load(&sp_zero_fills),
            (unsigned long long)atomic_load(&sp_heaps_released), (unsigned long long)atomic_load(&sp_heaps_reused),
            (unsigned long long)atomic_load(&sp_fallbacks));
}

// At a GPU error (say_memory): the sparse counters, and how long ago a heap
// was released, tiles were unmapped and a gone texture's tiles were freed,
// so that a fault can be laid next to the event that came just before it.
static void sparse_error_line(void)
{
    if (sp_state <= 0) return;
    sparse_report_line();
    u64 now = now_ns();
    u64 at[3] = {atomic_load(&sp_last_release_ns), atomic_load(&sp_last_unmap_ns), atomic_load(&sp_last_dead_ns)};
    double ms[3];
    for (int k = 0; k < 3; k++) ms[k] = at[k] ? (double)(now - at[k]) / 1e6 : -1.0;
    fprintf(stderr,
            "macbox_metal: sparse textures at a GPU error: last heap release %.1f ms ago, last unmap %.1f ms ago, "
            "last gone-texture free %.1f ms ago (%llu runs freed); keep_heaps=%d unmap=%d (-1: never)\n",
            ms[0], ms[1], ms[2], (unsigned long long)atomic_load(&sp_dead_runs_freed), sp_keep_heaps, !sp_no_unmap);
}
// ---- end sparse textures ----

// Whether `object` is a sparse texture. `release` (from release_handle)
// changes nothing: its tiles go back when the Metal object goes away (see
// `sp_dead`), since a view or the residency set may still hold it.
static int sp_is_sparse(id object, int release)
{
    (void)release;
    return object && objc_getAssociatedObject(object, &sp_key) != nil;
}

// ---- scheduling stats (`MACBOX_METAL_STATS>=1`, the `sched/frame` line) ----
// Encoder kinds: 0 command-buffer start, 1 compute, 2 blit, 3 render.
// `sched_trans[new][previous]`: what each encoder follows; `sched_open_by
// [new][K_*]`: the stream command that opened it (0: the clamp hoist at the
// head of a stream). `sched_same[why]`: render passes on the very targets of
// the pass before, by what came between (bits: 1 compute, 2 blit, 4 full
// barrier, 8 texture-only barrier, 16 timestamp, 32 command-buffer split).
// `sched_ld/st`: attachment loads (Load) and stores (Store) and their pixels.
// All under `submit_lock`.
enum { SCHED_K = 40 };
static u64 sched_trans[4][4], sched_open_by[4][SCHED_K], sched_same[64];
static u64 sched_ld, sched_ld_px, sched_st, sched_st_px, sched_clr, sched_dc, sched_msaa_st;
static u64 sched_rr_bar_only, sched_cc_split, sched_copy_in_comp;
// D3D12 lets work with no barrier between overlap: render passes opened
// right after compute dispatches with no barrier since them (`rc_nobar`),
// compute encoders opened after a render pass with no barrier since it
// (`cr_nobar`); both wait for everything before them today.
static u64 sched_rc_nobar, sched_cr_nobar;
// Compute encoders `MACBOX_METAL_RC_OVERLAP` opened without waiting for the
// render passes before them (`cr_overlap`).
static u64 sched_cr_overlap;
// Render->render by what lies between (nothing, texture-only barrier, full
// barrier), passes that drew nothing, and depth/stencil loads/stores apart.
static u64 sched_rr_none, sched_rr_noind, sched_rr_full, sched_empty, sched_dld_px, sched_dst_px;
static void sched_report_line(double f)
{
    if (f <= 0) return;
    char line[2048];
    int at = snprintf(line, sizeof(line), "macbox_metal: sched/frame:");
    static const char kn[4] = {'-', 'c', 'b', 'r'};
    for (int n = 1; n < 4; n++) {
        at += snprintf(line + at, sizeof(line) - at, " %c<(", kn[n]);
        for (int p = 0; p < 4; p++)
            at += snprintf(line + at, sizeof(line) - at, p ? " %c=%.1f" : "%c=%.1f", kn[p], sched_trans[n][p] / f);
        at += snprintf(line + at, sizeof(line) - at, " by");
        for (int k = 0; k < SCHED_K && at < (int)sizeof(line) - 64; k++)
            if (sched_open_by[n][k] >= f * 0.05) at += snprintf(line + at, sizeof(line) - at, " K%d=%.1f", k, sched_open_by[n][k] / f);
        at += snprintf(line + at, sizeof(line) - at, ")");
    }
    at += snprintf(line + at, sizeof(line) - at, " same(");
    int first = 1;
    for (int m = 0; m < 64 && at < (int)sizeof(line) - 64; m++)
        if (sched_same[m] >= f * 0.05) {
            at += snprintf(line + at, sizeof(line) - at, first ? "%02x=%.1f" : " %02x=%.1f", m, sched_same[m] / f);
            first = 0;
        }
    snprintf(line + at, sizeof(line) - at,
             ") rr(none=%.1f noind=%.1f full=%.1f) empty=%.1f rr_bar_only=%.1f rc_nobar=%.1f cr_nobar=%.1f cc_split=%.1f att(ld=%.1f/%.2fMpx st=%.1f/%.2fMpx clr=%.1f dc=%.1f msaa_st=%.1f ds_ld=%.2fMpx ds_st=%.2fMpx) copy_in_comp=%.1f cr_overlap=%.1f",
             sched_rr_none / f, sched_rr_noind / f, sched_rr_full / f, sched_empty / f,
             sched_rr_bar_only / f, sched_rc_nobar / f, sched_cr_nobar / f, sched_cc_split / f, sched_ld / f, sched_ld_px / f * 1e-6, sched_st / f, sched_st_px / f * 1e-6,
             sched_clr / f, sched_dc / f, sched_msaa_st / f, sched_dld_px / f * 1e-6, sched_dst_px / f * 1e-6, sched_copy_in_comp / f, sched_cr_overlap / f);
    fprintf(stderr, "%s\n", line);
    memset(sched_trans, 0, sizeof(sched_trans));
    memset(sched_open_by, 0, sizeof(sched_open_by));
    memset(sched_same, 0, sizeof(sched_same));
    sched_ld = sched_ld_px = sched_st = sched_st_px = sched_clr = sched_dc = sched_msaa_st = 0;
    sched_rr_bar_only = sched_cc_split = sched_copy_in_comp = 0;
    sched_rc_nobar = sched_cr_nobar = sched_cr_overlap = 0;
    sched_rr_none = sched_rr_noind = sched_rr_full = sched_empty = sched_dld_px = sched_dst_px = 0;
}

struct submit_args { u64 stream, words, ok, serial, bad; };
static NTSTATUS submit(void *p)
{
    struct submit_args *a = p;
    @autoreleasepool {
        const u64 *w = (const u64 *)(uintptr_t)a->stream;
        // Encoded and committed under the submit lock, in one piece: fence
        // waits are ordered as encoded (see `present`).
        pthread_mutex_lock(&submit_lock);
        id<MTLCommandBuffer> commands = [queue commandBufferWithUnretainedReferences];
        // Tiles for sparse textures this stream writes (see sparse_prepare).
        NSMutableData *sp_unmaps = nil;
        u64 sp_wait = sparse_prepare(w, a->words, &sp_unmaps);
        if (sp_wait) [commands encodeWaitForEvent:sp_event value:sp_wait];
        NSMutableArray *cb_retain = nil;
        id<MTLComputeCommandEncoder> compute = nil;
        id<MTLBlitCommandEncoder> blit = nil;
        id<MTLRenderCommandEncoder> render = nil;
        u64 cur_cpipe = 0, cur_ch0 = 0, cur_ch1 = 0;
        int cur_ctlab = 0, cur_rtlab[4] = {0, 0, 0, 0};
        u64 cur_rpipe = 0, cur_rdstate = ~0ull, cur_rh[4][2] = {{0}};
        u64 cur_raster[7] = {0}, cur_blend[2] = {0}, cur_sref[2] = {0};
        u64 cur_vp_n = 0, cur_vp[48] = {0}, cur_sc_n = 0, cur_sc[32] = {0};
        u64 cur_vb_buf[32] = {0}, cur_vb_off[32] = {0}, cur_vb_str[32] = {0};
        uint8_t cur_vb_set[32] = {0};
        int cur_has_raster = 0, cur_has_blend = 0, cur_has_sref = 0;
        int compute_dirty = 0, render_dirty = 0, rect_expanded_next = 0;
        // Compute encoder dispatch mode (`MACBOX_METAL_SERIAL_COMPUTE`):
        // - default (`pipeline`): `MTLDispatchTypeConcurrent` with an automatic
        //   memory barrier on every compute pipeline switch (both direct and
        //   indirect).
        // - `direct`: opt-in `MTLDispatchTypeConcurrent` with an automatic
        //   memory barrier only on direct compute (`K_DISPATCH`) pipeline
        //   switches, letting back-to-back indirect compute (`K_INDIRECT`)
        //   passes overlap until an explicit `K_BARRIER`.
        // - `1`: strict `MTLDispatchTypeSerial` (drains after every dispatch).
        // - `0`: full `MTLDispatchTypeConcurrent` (only explicit barriers sync).
        static int serial_compute = -1;
        if (serial_compute < 0) {
            const char *v = getenv("MACBOX_METAL_SERIAL_COMPUTE");
            if (!v || !v[0] || strcmp(v, "pipeline") == 0) serial_compute = 2;
            else if (strcmp(v, "direct") == 0) serial_compute = 3;
            else if (strcmp(v, "0") == 0) serial_compute = 0;
            else serial_compute = 1;
        }
        // `MACBOX_METAL_LEAN_COMPUTE_BARRIERS=1` (opt-in, default off): a
        // barrier marked `K_BARRIER_NO_COMPUTE` does not drain the open compute
        // encoder, as long as everything it ran since its last memory barrier
        // is title dispatches (`lean_other` is 0). Backend kernels in between
        // (depth syncs, upscales, UAV clears, copies) keep every barrier.
        static int lean_compute_barriers = -1;
        if (lean_compute_barriers < 0) {
            const char *v = getenv("MACBOX_METAL_LEAN_COMPUTE_BARRIERS");
            lean_compute_barriers = (v && strcmp(v, "1") == 0) ? 1 : 0;
            if (lean_compute_barriers)
                fprintf(stderr, "macbox_metal: MACBOX_METAL_LEAN_COMPUTE_BARRIERS=1: graphics-only barriers do not drain compute encoders\n");
        }
        // Whether the command being encoded is a title dispatch, and whether
        // the open compute encoder ran anything else since its last barrier.
        int lean_title_cmd = 0, lean_other = 1;
        // `MACBOX_METAL_RC_OVERLAP=1` (opt-in, default off): D3D12 orders work
        // only at barriers, so a compute encoder opened by a title dispatch
        // after render passes, with no barrier since the first of those passes
        // began (`rchain_bar` 0), does not wait for them (`rfence`) and can
        // overlap their tail. It still waits `fence`, so it stays ordered after
        // everything before the passes. Any other use of such an encoder (a
        // backend kernel, a copy routed to compute), and any barrier, ends it
        // first; `rfence` then stays armed, so whatever comes next still waits
        // for the passes. A new submission starts with `rchain_bar` set, like
        // `render_barrier_pending`.
        static int rc_overlap = -1;
        if (rc_overlap < 0) {
            const char *v = getenv("MACBOX_METAL_RC_OVERLAP");
            rc_overlap = (v && strcmp(v, "1") == 0) ? 1 : 0;
            if (rc_overlap)
                fprintf(stderr, "macbox_metal: MACBOX_METAL_RC_OVERLAP=1: title dispatches after render passes with no barrier between do not wait for the passes\n");
        }
        int compute_nowait = 0, want_nowait = 0, rchain_bar = rfence_armed ? 1 : 0;
        static id<MTLDepthStencilState> default_depth = nil;
        if (!default_depth) {
            MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new];
            dd.depthCompareFunction = MTLCompareFunctionAlways;
            dd.depthWriteEnabled = NO;
            default_depth = [device newDepthStencilStateWithDescriptor:dd];
        }
        int st_on = stats_enabled();
        u64 st_enc_t0 = st_on ? now_ns() : 0;
        u64 st_cenc = 0, st_renc = 0, st_benc = 0, st_rpipe = 0;
        u64 st_disp = 0, st_draw = 0, st_mesh = 0;
        u64 st_icb = 0, st_icc = 0, st_icu1 = 0, st_irb = 0, st_irc = 0;
        u64 st_bc = 0, st_bc_imp = 0, st_bc_lean = 0, st_br = 0, st_sdepth = 0, st_cuav = 0, st_rcom = 0, st_rcom_ns = 0, st_extra_cbs = 0;
        u64 pass_w = 0, pass_h = 0;
        u64 st_rp_comp = 0, st_rp_blit = 0, st_rp_bar = 0, st_rp_clamp = 0, st_rp_same = 0;
        u64 prev_targets[20] = {0};
        int have_prev_targets = 0;
        int depth_scratch_dirty = 0, cb_encoded = 0, sub_cb_committed = 0;
        static int tbdr_pipeline = -1;
        if (tbdr_pipeline < 0) {
            // `0`: every render pass waits for the one before in all its stages.
            // `1` (default): a pass right after another, with no barrier between,
            // waits for it only in its fragment stage.
            // `2` (opt-in): so does a pass after a barrier that names only textures
            // (`K_BARRIER_NO_IND`), and one whose only work in between is the
            // clamping of its own indirect draws. It rests on no vertex, mesh or
            // object stage reading a texture the pass before renders, and on no
            // fragment stage writing indirect arguments.
            const char *v = getenv("MACBOX_METAL_TBDR_PIPELINE");
            tbdr_pipeline = tbdr_pipeline_mode(v);
        }
        // Direct dispatch for uncounted single-record indirect compute (`o[5] == 0 && records == 1`):
        // avoids GPU clamp_batch + MTLFence compute encoder splits (`=1` default, `=2` fence split on dirty, `=0` off).
        static int direct_ind_c = -1;
        if (direct_ind_c < 0) {
            const char *v = getenv("MACBOX_METAL_DIRECT_INDIRECT_COMPUTE");
            direct_ind_c = (v && v[0]) ? atoi(v) : 1;
        }
        int compute_wrote_since_enc = 0;
        // `sched/frame` bookkeeping (STATS only): the last encoder kind ended,
        // the command being encoded, and what came since the last render pass.
        int sched_last = 0, sched_since = 0;
        u64 sched_kind = 0, sched_draws0 = 0;
        int ind_c_saw_barrier = 0;
        int saved_rfence_armed = rfence_armed;
        int saved_render_barrier = render_barrier_pending;
        // Command buffers split across separate submissions always serialize at entry.
        if (rfence_armed) render_barrier_pending = 1;
        int gprof_slot = -1;
        id<MTLCounterSampleBuffer> gprof_sb = (st_on >= 2) ? gprof_acquire_sb(&gprof_slot) : nil;
        MTLTimestamp gprof_min_ts = 0;
        if (gprof_sb) {
            MTLTimestamp _c = 0;
            [device sampleTimestamps:&_c gpuTimestamp:&gprof_min_ts];
        }
        struct gprof_rec gprof_recs[GPROF_MAX_RECS];
        u64 gprof_rc = 0, gprof_nsamp = 0;
        // `K_TIMESTAMP`s: where each value goes, and the samples behind them.
        int ts_slot = -1, ts_tried = 0;
        id<MTLCounterSampleBuffer> ts_sb = nil;
        u64 *ts_addr = NULL, ts_n = 0, ts_cap = 0, ts_u0 = 0;
        MTLTimestamp ts_g0 = 0;
        int gprof_cur = -1;
        // `MACBOX_METAL_TRACE_KEYS` records (see `trace_complete`).
        int tr_on = trace_keys_on() > 0;
        struct trace_rec *tr_recs = NULL;
        u64 tr_n = 0, tr_cap = 0, tr_enc_disp = 0, tr_bar_mark = 0;
#define TRACE_DISPATCH(h, p, gx, gy, gz, argp) do { if (tr_on) { int _ki = trace_index(h); \
            if (_ki >= 0) { \
                if (tr_n == tr_cap) { \
                    u64 _c = tr_cap ? tr_cap * 2 : 64; \
                    struct trace_rec *_r = realloc(tr_recs, _c * sizeof(*_r)); \
                    if (_r) { tr_recs = _r; tr_cap = _c; } \
                } \
                if (tr_n < tr_cap) { \
                    const uint32_t *_a = (argp); \
                    u64 _b = st_bc + st_bc_imp - tr_bar_mark; \
                    tr_recs[tr_n++] = (struct trace_rec){ .ki = (int8_t)_ki, .path = (p), .fresh = tr_enc_disp == 0, \
                        .after = (uint8_t)sched_last, .bars = (uint8_t)(_b > 255 ? 255 : _b), \
                        .g = { _a ? _a[0] : (uint32_t)(gx), _a ? _a[1] : (uint32_t)(gy), _a ? _a[2] : (uint32_t)(gz) }, \
                        .args = _a }; \
                } \
            } \
            tr_enc_disp++; tr_bar_mark = st_bc + st_bc_imp; } } while (0)
        // Encoder labels with the profiler key (`MACBOX_METAL_STATS>=1`), for
        // Instruments: "c <key>" or "c <first key> +<pipeline changes>".
        void *lab_enc = NULL;
        u64 lab_first = 0, lab_last = 0, lab_n = 0;
#define STATS_LABEL(h) do { if (st_on && compute && (h)) { \
            if (lab_enc != (__bridge void *)compute) { \
                lab_enc = (__bridge void *)compute; lab_first = lab_last = (h); lab_n = 0; \
                compute.label = [NSString stringWithFormat:@"c %08llx", gprof_key_of(h)]; \
            } else if (lab_last != (h)) { \
                lab_last = (h); lab_n++; \
                compute.label = [NSString stringWithFormat:@"c %08llx +%llu", gprof_key_of(lab_first), lab_n]; \
            } \
        } } while (0)
// `MACBOX_METAL_STATS=3`: a timed compute encoder holds one title pipeline
// (or, with `_SAMPLE`, one of the sampled class). Decided on the pipeline
// the encoder's record already holds, not on `cur_cpipe`: the backend's own
// kernels (indirect clamps, expansions, fills) reset `cur_cpipe` inside an
// encoder, which used to let the next title pipeline join it ("multi").
#define STATS_SPLIT_BEFORE(h) (compute && gprof_cur >= 0 && gprof_recs[gprof_cur].cpipe \
            && gprof_recs[gprof_cur].cpipe != (h) \
            && stats_splits(st_on, gprof_recs[gprof_cur].cpipe == ~0ull ? (h) : gprof_recs[gprof_cur].cpipe, (h)))
#define GPROF_TAG(bit) do { if (gprof_cur >= 0) gprof_recs[gprof_cur].flags |= (uint16_t)(bit); } while (0)
#define GPROF_CPIPE(h) do { if (gprof_cur >= 0 && (h)) { \
            u64 _cp = gprof_recs[gprof_cur].cpipe; \
            if (_cp == 0) gprof_recs[gprof_cur].cpipe = (h); \
            else if (_cp != (h)) gprof_recs[gprof_cur].cpipe = ~0ull; \
            gprof_recs[gprof_cur].ndisp++; \
        } STATS_LABEL(h); } while (0)
#define RESET_COMPUTE_CACHE() do { cur_cpipe = 0; cur_ch0 = 0; cur_ch1 = 0; cur_ctlab = 0; } while (0)
#define RESET_RENDER_CACHE() do { cur_rpipe = 0; cur_rdstate = ~0ull; memset(cur_rh, 0, sizeof(cur_rh)); memset(cur_rtlab, 0, sizeof(cur_rtlab)); cur_has_raster = 0; cur_has_blend = 0; cur_has_sref = 0; cur_vp_n = 0; cur_sc_n = 0; memset(cur_vb_set, 0, sizeof(cur_vb_set)); } while (0)
#define END_COMPUTE if (compute) { [compute updateFence:fence]; [compute endEncoding]; compute = nil; lab_enc = NULL; tr_enc_disp = 0; compute_dirty = 0; compute_wrote_since_enc = 0; ind_c_saw_barrier = 0; if (!compute_nowait) { rfence_armed = 0; render_barrier_pending = 0; } compute_nowait = 0; gprof_cur = -1; RESET_COMPUTE_CACHE(); sched_last = 1; }
#define END_BLIT if (blit) { [blit updateFence:fence]; [blit endEncoding]; blit = nil; depth_scratch_dirty = 0; rfence_armed = 0; render_barrier_pending = 0; gprof_cur = -1; sched_last = 2; }
#define END_RENDER if (render) { [render updateFence:rfence afterStages:ALL_RENDER]; [render endEncoding]; render = nil; render_dirty = 0; rect_expanded_next = 0; pass_w = 0; pass_h = 0; rfence_armed = 1; gprof_cur = -1; RESET_RENDER_CACHE(); sched_last = 3; sched_since = 0; \
            if (st_on && st_draw + st_mesh + st_irc == sched_draws0) sched_empty++; }
#define COMPUTE { if (compute && compute_nowait && !want_nowait) { END_COMPUTE } \
        if (!compute) { END_BLIT END_RENDER \
            if (gprof_sb && gprof_nsamp + 2 <= GPROF_MAX_SAMPLES && gprof_rc < GPROF_MAX_RECS) { \
                MTLComputePassDescriptor *cpd = [MTLComputePassDescriptor computePassDescriptor]; \
                cpd.dispatchType = (serial_compute == 1) ? MTLDispatchTypeSerial : MTLDispatchTypeConcurrent; \
                cpd.sampleBufferAttachments[0].sampleBuffer = gprof_sb; \
                cpd.sampleBufferAttachments[0].startOfEncoderSampleIndex = (NSUInteger)gprof_nsamp; \
                cpd.sampleBufferAttachments[0].endOfEncoderSampleIndex = (NSUInteger)(gprof_nsamp + 1); \
                compute = [commands computeCommandEncoderWithDescriptor:cpd]; \
                gprof_cur = (int)gprof_rc; \
                gprof_recs[gprof_rc++] = (struct gprof_rec){ .kind = 0, .flags = 0, .s0 = (uint16_t)gprof_nsamp, .s1 = (uint16_t)(gprof_nsamp + 1), .s2 = 0, .s3 = 0 }; \
                gprof_nsamp += 2; \
            } else { \
                compute = [commands computeCommandEncoderWithDispatchType:(serial_compute == 1) ? MTLDispatchTypeSerial : MTLDispatchTypeConcurrent]; \
                if (gprof_sb) atomic_fetch_add_explicit(&gprof_untimed, 1, memory_order_relaxed); \
                gprof_cur = -1; \
            } \
            [compute waitForFence:fence]; \
            compute_nowait = rc_overlap && want_nowait && rfence_armed && !rchain_bar; \
            if (rfence_armed && !compute_nowait) [compute waitForFence:rfence]; \
            if (st_on && compute_nowait) sched_cr_overlap++; \
            st_cenc++; cb_encoded = 1; \
            lean_other = !lean_title_cmd; \
            if (st_on) { sched_trans[1][sched_last]++; sched_open_by[1][sched_kind < SCHED_K ? sched_kind : SCHED_K - 1]++; \
                         if (sched_last == 1) sched_cc_split++; \
                         if (sched_last == 3 && !(sched_since & (4 | 8))) sched_cr_nobar++; sched_since |= 1; } } \
            want_nowait = 0; }
#define BLIT if (!blit) { END_COMPUTE END_RENDER \
            if (gprof_sb && gprof_nsamp + 2 <= GPROF_MAX_SAMPLES && gprof_rc < GPROF_MAX_RECS) { \
                MTLBlitPassDescriptor *bpd = [MTLBlitPassDescriptor blitPassDescriptor]; \
                bpd.sampleBufferAttachments[0].sampleBuffer = gprof_sb; \
                bpd.sampleBufferAttachments[0].startOfEncoderSampleIndex = (NSUInteger)gprof_nsamp; \
                bpd.sampleBufferAttachments[0].endOfEncoderSampleIndex = (NSUInteger)(gprof_nsamp + 1); \
                blit = [commands blitCommandEncoderWithDescriptor:bpd]; \
                gprof_cur = (int)gprof_rc; \
                gprof_recs[gprof_rc++] = (struct gprof_rec){ .kind = 2, .flags = 0, .s0 = (uint16_t)gprof_nsamp, .s1 = (uint16_t)(gprof_nsamp + 1), .s2 = 0, .s3 = 0 }; \
                gprof_nsamp += 2; \
            } else { \
                blit = [commands blitCommandEncoder]; \
                gprof_cur = -1; \
            } \
            [blit waitForFence:fence]; if (rfence_armed) [blit waitForFence:rfence]; st_benc++; cb_encoded = 1; \
            if (st_on) { sched_trans[2][sched_last]++; sched_open_by[2][sched_kind < SCHED_K ? sched_kind : SCHED_K - 1]++; sched_since |= 2; } }
#define FLUSH_RESIDENCY() do { \
            os_unfair_lock_lock(&residency_lock); \
            u64 _r0 = st_on ? now_ns() : 0; \
            if (commit_residency_locked(0)) { \
                if (st_on) st_rcom_ns += now_ns() - _r0; \
                st_rcom++; \
            } \
            os_unfair_lock_unlock(&residency_lock); \
        } while (0)
#define FLUSH_PRE_MFX() do { \
            if (render || rfence_armed) { BLIT END_BLIT } \
            else { END_COMPUTE END_BLIT END_RENDER } \
            FLUSH_RESIDENCY(); \
            if (cb_encoded) { \
                id<MTLCommandBuffer> _pre_cb = commands; \
                u64 _pre_ser = last_serial + 1; \
                double _pre_at = CACurrentMediaTime(), _pre_prev = last_commit_at; \
                last_commit_at = _pre_at; \
                [_pre_cb addCompletedHandler:^(id<MTLCommandBuffer> done) { \
                    if (done.status == MTLCommandBufferStatusError && error_word) { \
                        atomic_fetch_add(error_word, 1); \
                        report_error(done, _pre_ser); \
                    } \
                    if (gpu_word && done.status == MTLCommandBufferStatusCompleted \
                        && done.GPUEndTime > done.GPUStartTime && (done.GPUEndTime - done.GPUStartTime) < 60.0) { \
                        u64 cb_ns = (u64)((done.GPUEndTime - done.GPUStartTime) * 1e9); \
                        atomic_fetch_add(gpu_word, cb_ns); \
                        if (gprof_sb) atomic_fetch_add(&gprof_accum[GPROF_CB_WALL_NS], cb_ns); \
                        if (st_on) note_gpu_gap(done, "serial", _pre_ser, _pre_at, _pre_prev); \
                    } \
                }]; \
                attach_residency(_pre_cb); \
                [_pre_cb commit]; \
                commands = [queue commandBufferWithUnretainedReferences]; \
                if (sp_wait) [commands encodeWaitForEvent:sp_event value:sp_wait]; \
                cb_encoded = 0; \
                sub_cb_committed = 1; \
                sched_last = 0; sched_since |= 32; \
                st_extra_cbs++; \
            } \
        } while (0)
        // Indirect commands + TLAB arguments: pre-size pooled scratch and TLAB
        // shared buffers in one pass so dispatches/draws use `setBufferOffset:`
        // instead of per-call `setBytes:`.
        u64 indirect = 0, scratch_bytes = 16, tlab_bytes = 0;
        u64 rect_expands = 0, rect_scratch_bytes = 0, sync_depth_max_bytes = 0;
        u64 sync_depth_run_bytes = 0, sync_depth_run_count = 0;
        for (u64 i = 0; i < a->words;) {
            u64 h = w[i], k = h & 0xffff, l = (h >> 16) & 0xffff;
            if (l == 0) break;
            int is_write_sdepth = 0;
            if (k == K_DISPATCH && l == 12) {
                tlab_bytes += (w[i + 5] + 15) & ~15ull;
            } else if (k == K_ARGS && l == 6) {
                tlab_bytes += (w[i + 3] + 15) & ~15ull;
            } else if (k == K_INDIRECT && l == 17) {
                indirect++;
                u64 rec_bytes = w[i + 1] >= 4 ? 32 : 20;
                scratch_bytes += ((w[i + 5] * rec_bytes + 15) & ~15ull) + sizeof(struct clamp_job);
                if (w[i + 1] == 2) tlab_bytes += (w[i + 13] + 15) & ~15ull;
            } else if (k == K_EXPAND_RECTS_INDIRECT && l >= 9) {
                rect_expands++;
                u64 out_b = w[i + 5] * 6ull * (w[i + 4] & 0xffffffffu);
                rect_scratch_bytes += (out_b + 15) & ~15ull;
            } else if (k == K_SYNC_DEPTH && l == 6) {
                u64 smode = w[i + 1];
                if (smode == 0 || smode == 2 || smode == 4) {
                    is_write_sdepth = 1;
                    if (sync_depth_run_count >= 64) {
                        sync_depth_run_bytes = 0;
                        sync_depth_run_count = 0;
                    }
                    u64 sw = w[i + 4], sh = w[i + 5];
                    u64 sbpp = (smode == 4) ? 1 : 4;
                    u64 sbpr = ((sw * sbpp) + 255ull) & ~255ull;
                    u64 sb = (sbpr * sh + 255ull) & ~255ull;
                    sync_depth_run_bytes += sb;
                    sync_depth_run_count++;
                    if (sync_depth_run_bytes > sync_depth_max_bytes) sync_depth_max_bytes = sync_depth_run_bytes;
                }
            }
            if (!is_write_sdepth) {
                sync_depth_run_bytes = 0;
                sync_depth_run_count = 0;
            }
            i += l;
        }
        static u64 rect_ring_serial[16], depth_ring_serial[16];
        static __strong id<MTLBuffer> rect_ring_buf[16], depth_ring_buf[16];
        static u64 scratch_serial[32];
        static __strong id<MTLBuffer> scratch_buf[32];
        id<MTLBuffer> scratch = nil;
        int scratch_slot = -1, rect_slot = -1, depth_slot = -1;
        u64 *clamped_at = NULL, scratch_used = 16, indirect_seen = 0;
        u64 done_serial = (indirect || tlab_bytes || rect_scratch_bytes || sync_depth_max_bytes) ? event.signaledValue : 0;
        id<MTLBuffer> rect_scratch = rect_scratch_bytes > 0
            ? acquire_private_scratch(rect_ring_buf, rect_ring_serial, 16, rect_scratch_bytes, done_serial, &rect_slot)
            : nil;
        id<MTLBuffer> depth_scratch = sync_depth_max_bytes > 0
            ? acquire_private_scratch(depth_ring_buf, depth_ring_serial, 16, sync_depth_max_bytes, done_serial, &depth_slot)
            : nil;
        u64 *rect_offs = rect_expands ? calloc(rect_expands, sizeof(u64)) : NULL;
        u64 rect_scratch_used = 0, rect_seen = 0, rect_prepped = 0;
        if (indirect) {
            for (int i = 0; i < 32; i++) {
                if (scratch_buf[i] && scratch_serial[i] <= done_serial && scratch_buf[i].length >= scratch_bytes) {
                    scratch = scratch_buf[i];
                    scratch_slot = i;
                    break;
                }
            }
            if (!scratch) {
                u64 want = (scratch_bytes + 65535) & ~65535ull;
                scratch = [device newBufferWithLength:want options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
                if (scratch) {
                    for (int i = 0; i < 32; i++) {
                        if (!scratch_buf[i] || scratch_serial[i] <= done_serial) {
                            scratch_buf[i] = scratch;
                            scratch_slot = i;
                            break;
                        }
                    }
                }
            }
            if (scratch) memset(scratch.contents, 0, 16);
            clamped_at = calloc(indirect, sizeof(u64));
        }
        static u64 tlab_serial[32];
        static __strong id<MTLBuffer> tlab_buf[32];
        id<MTLBuffer> tlab = nil;
        uint8_t *tlab_ptr = NULL;
        u64 tlab_cap = 0, tlab_used = 0;
        int tlab_slot = -1;
        if (tlab_bytes) {
            for (int i = 0; i < 32; i++) {
                if (tlab_buf[i] && tlab_serial[i] <= done_serial && tlab_buf[i].length >= tlab_bytes) {
                    tlab = tlab_buf[i];
                    tlab_slot = i;
                    break;
                }
            }
            if (!tlab) {
                u64 want = (tlab_bytes + 262143) & ~262143ull;
                if (want < 1048576) want = 1048576;
                tlab = [device newBufferWithLength:want options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
                if (tlab) {
                    for (int i = 0; i < 32; i++) {
                        if (!tlab_buf[i] || tlab_serial[i] <= done_serial) {
                            tlab_buf[i] = tlab;
                            tlab_slot = i;
                            break;
                        }
                    }
                }
            }
            if (tlab) {
                tlab_ptr = (uint8_t *)tlab.contents;
                tlab_cap = tlab.length;
            }
        }
        // `MACBOX_METAL_CLAMP_HOIST` (default on, `0` off): the compute
        // indirect commands of the stream's head (up to the first command that
        // is not a barrier-free dispatch, a texture-only barrier or a texture
        // UAV clear) are clamped in one compute pass at the very start, before
        // any of the stream's own work. Their arguments cannot come from that
        // work: D3D12 orders a UAV write before an indirect argument fetch only
        // through a barrier, which ends the head, and the look-ahead batching
        // below already clamps past the same commands. So what they read is
        // what earlier submissions (ordered by `fence`, which this pass waits
        // for) and the CPU wrote, as before. The clamp then costs no split of
        // the title's compute encoder: the indirect dispatches find their
        // records clamped (`clamped_at`). Arguments written inside the stream
        // keep the per-batch split below.
        static int clamp_hoist = -1;
        if (clamp_hoist < 0) {
            const char *v = getenv("MACBOX_METAL_CLAMP_HOIST");
            clamp_hoist = !(v && v[0] == '0' && v[1] == '\0');
        }
        if (clamp_hoist && scratch && clamped_at) {
            u64 n_jobs = 0;
            for (u64 si = 0; si < a->words;) {
                u64 sh = w[si], sl = (sh >> 16) & 0xffff, skind = sh & 0xffff;
                if (sl == 0 || si + sl > a->words) break;
                if (skind == K_INDIRECT && sl == 17 && w[si + 1] == 2) {
                    const u64 *co = w + si + 1;
                    int direct = direct_ind_c > 0 && co[5] == 0 && co[4] == 1 && co[1];
                    if (!direct && co[4] && co[1]) n_jobs++;
                } else if (!((skind == K_DISPATCH && sl == 12)
                             || (skind == K_BARRIER && (sh & K_BARRIER_NO_IND) != 0)
                             || (skind == K_CLEAR_UAV && sl == 8 && w[si + 1] >= 1))) {
                    break;
                }
                si += sl;
            }
            if (n_jobs > 0) {
                u64 jobs_off = scratch_used;
                scratch_used += n_jobs * sizeof(struct clamp_job);
                struct clamp_job *jobs = (struct clamp_job *)((uint8_t *)scratch.contents + jobs_off);
                u64 ji = 0;
                for (u64 si = 0, sk = 0; si < a->words && ji < n_jobs;) {
                    u64 sh = w[si], sl = (sh >> 16) & 0xffff, skind = sh & 0xffff;
                    if (sl == 0 || si + sl > a->words) break;
                    if (skind == K_INDIRECT && sl == 17 && w[si + 1] == 2) {
                        const u64 *co = w + si + 1;
                        int direct = direct_ind_c > 0 && co[5] == 0 && co[4] == 1 && co[1];
                        if (!direct && co[4] && co[1]) {
                            u64 out_off = scratch_used;
                            scratch_used += (co[4] * 20 + 15) & ~15ull;
                            __unsafe_unretained id<MTLBuffer> inb = OBJ(co[1]);
                            __unsafe_unretained id<MTLBuffer> cntb = co[5] ? OBJ(co[5]) : nil;
                            jobs[ji++] = (struct clamp_job){
                                .in_gpu = inb.gpuAddress + co[2],
                                .count_gpu = cntb ? (cntb.gpuAddress + co[6]) : 0,
                                .out_off = (uint32_t)out_off,
                                .kind = 2,
                                .stride = (uint32_t)co[3],
                                .records = (uint32_t)co[4],
                                .counted = co[5] != 0,
                                .widest = (uint32_t)co[7],
                                .vertices = 0,
                                ._pad = 0,
                            };
                            clamped_at[sk] = out_off;
                        }
                        sk++;
                    } else if (!((skind == K_DISPATCH && sl == 12)
                                 || (skind == K_BARRIER && (sh & K_BARRIER_NO_IND) != 0)
                                 || (skind == K_CLEAR_UAV && sl == 8 && w[si + 1] >= 1))) {
                        break;
                    }
                    si += sl;
                }
                COMPUTE
                dispatch_clamp_batch(compute, scratch, jobs_off, ji);
                GPROF_TAG(2);
                st_icb++;
                END_COMPUTE
            }
        }
        u64 at = 0;
        int ok = 1;
        while (at < a->words) {
            u64 header = w[at];
            u64 kind = header & 0xffff, len = (header >> 16) & 0xffff;
            if (len == 0 || at + len > a->words) { ok = 0; break; }
            const u64 *o = w + at + 1;
            sched_kind = kind;
            lean_title_cmd = kind == K_DISPATCH || (kind == K_INDIRECT && len == 17 && o[0] == 2);
            if (!lean_title_cmd && kind != K_BARRIER) lean_other = 1;
            switch (kind) {
            case K_INDIRECT: {
                if (len != 17) { ok = 0; break; }
                u64 k = indirect_seen++, records = o[4];
                if (!records) { rect_expanded_next = 0; break; }
                u64 off = ~0ull;
                if (o[0] == 2) {
                    want_nowait = 1;
                    COMPUTE
                    if (direct_ind_c > 0 && o[5] == 0 && records == 1 && o[1]) {
                        if (direct_ind_c == 2 && compute_wrote_since_enc && (ind_c_saw_barrier || (cur_cpipe && cur_cpipe != o[8]))) {
                            END_COMPUTE
                            COMPUTE
                        } else if (compute_dirty && serial_compute == 2 && cur_cpipe && cur_cpipe != o[8]) {
                            [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                            st_bc_imp++;
                            compute_dirty = 0;
                        }
                        if (STATS_SPLIT_BEFORE(o[8])) { END_COMPUTE COMPUTE }
                        st_icu1++;
                        if (cur_cpipe != o[8]) { [compute setComputePipelineState:OBJ(o[8])]; cur_cpipe = o[8]; }
                        if (o[9] && cur_ch0 != o[9]) { [compute setBuffer:OBJ(o[9]) offset:0 atIndex:0]; cur_ch0 = o[9]; }
                        if (o[10] && cur_ch1 != o[10]) { [compute setBuffer:OBJ(o[10]) offset:0 atIndex:1]; cur_ch1 = o[10]; }
                        if (tlab_ptr && o[12] && tlab_used + o[12] <= tlab_cap) {
                            u64 toff = tlab_used;
                            memcpy(tlab_ptr + toff, (const void *)(uintptr_t)o[11], o[12]);
                            tlab_used += (o[12] + 15) & ~15ull;
                            if (!cur_ctlab) { [compute setBuffer:tlab offset:toff atIndex:2]; cur_ctlab = 1; }
                            else [compute setBufferOffset:toff atIndex:2];
                        } else {
                            [compute setBytes:(const void *)(uintptr_t)o[11] length:o[12] atIndex:2];
                            cur_ctlab = 0;
                        }
                        [compute dispatchThreadgroupsWithIndirectBuffer:OBJ(o[1]) indirectBufferOffset:o[2]
                                                  threadsPerThreadgroup:MTLSizeMake(o[13], o[14], o[15])];
                        GPROF_TAG(1);
                        GPROF_CPIPE(o[8]);
                        TRACE_DISPATCH(o[8], 1, 0, 0, 0, trace_args(OBJ(o[1]), o[2]));
                        st_icc += 1;
                        compute_dirty = 1;
                        compute_wrote_since_enc = 1;
                        break;
                    }
                    if (clamped_at && clamped_at[k]) {
                        off = clamped_at[k];
                    } else if (scratch && clamped_at) {
                        // Batch all kind-2 K_INDIRECTs across barrier-free compute dispatches,
                        // texture-only barriers (K_BARRIER_NO_IND), and texture-only UAV clears,
                        // cutting redundant clamp + MTLFence compute encoder splits.
                        u64 n_jobs = 0;
                        for (u64 si = at, sk = k; si < a->words;) {
                            u64 sh = w[si], sl = (sh >> 16) & 0xffff, skind = sh & 0xffff;
                            if (sl == 0) break;
                            if (skind == K_INDIRECT && sl == 17 && w[si + 1] == 2) {
                                if (!clamped_at[sk] && w[si + 5] && w[si + 2]) n_jobs++;
                                sk++;
                            } else if ((skind == K_DISPATCH && sl == 12)
                                       || (skind == K_BARRIER && (sh & K_BARRIER_NO_IND) != 0)
                                       || (skind == K_CLEAR_UAV && sl == 8 && w[si + 1] >= 1)) {
                                // Cannot modify indirect argument buffers: safe to look past.
                            } else {
                                break;
                            }
                            si += sl;
                        }
                        if (n_jobs > 0) {
                            u64 jobs_off = scratch_used;
                            scratch_used += n_jobs * sizeof(struct clamp_job);
                            struct clamp_job *jobs = (struct clamp_job *)((uint8_t *)scratch.contents + jobs_off);
                            u64 ji = 0;
                            for (u64 si = at, sk = k; si < a->words && ji < n_jobs;) {
                                u64 sh = w[si], sl = (sh >> 16) & 0xffff, skind = sh & 0xffff;
                                if (sl == 0) break;
                                if (skind == K_INDIRECT && sl == 17 && w[si + 1] == 2) {
                                    const u64 *co = w + si + 1;
                                    if (!clamped_at[sk] && co[4] && co[1]) {
                                        u64 out_off = scratch_used;
                                        scratch_used += (co[4] * 20 + 15) & ~15ull;
                                        __unsafe_unretained id<MTLBuffer> inb = OBJ(co[1]);
                                        __unsafe_unretained id<MTLBuffer> cntb = co[5] ? OBJ(co[5]) : nil;
                                        jobs[ji++] = (struct clamp_job){
                                            .in_gpu = inb.gpuAddress + co[2],
                                            .count_gpu = cntb ? (cntb.gpuAddress + co[6]) : 0,
                                            .out_off = (uint32_t)out_off,
                                            .kind = 2,
                                            .stride = (uint32_t)co[3],
                                            .records = (uint32_t)co[4],
                                            .counted = co[5] != 0,
                                            .widest = (uint32_t)co[7],
                                            .vertices = 0,
                                            ._pad = 0,
                                        };
                                        clamped_at[sk] = out_off;
                                    }
                                    sk++;
                                } else if ((skind == K_DISPATCH && sl == 12)
                                           || (skind == K_BARRIER && (sh & K_BARRIER_NO_IND) != 0)
                                           || (skind == K_CLEAR_UAV && sl == 8 && w[si + 1] >= 1)) {
                                    // Cannot modify indirect argument buffers: keep scanning.
                                } else {
                                    break;
                                }
                                si += sl;
                            }
                            if (compute_dirty) {
                                [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                                compute_dirty = 0;
                            }
                            dispatch_clamp_batch(compute, scratch, jobs_off, ji);
                            GPROF_TAG(2);
                            st_icb++;
                            // End and restart the compute encoder so the indirect command
                            // processor waits on the MTLFence before reading clamped args
                            // from `scratch` (`MTLBarrierScopeBuffers` only orders shader
                            // buffer reads, not indirect dispatch fetches).
                            END_COMPUTE
                            COMPUTE
                        }
                        off = clamped_at[k] ? clamped_at[k] : ~0ull;
                    }
                    if (off == ~0ull) break;
                    if (STATS_SPLIT_BEFORE(o[8])) { END_COMPUTE COMPUTE }
                    if (compute_dirty && serial_compute == 2 && cur_cpipe && cur_cpipe != o[8]) {
                        [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                        st_bc_imp++;
                        compute_dirty = 0;
                    }
                    if (o[5] == 0 && records == 1) st_icu1++;
                    if (cur_cpipe != o[8]) { [compute setComputePipelineState:OBJ(o[8])]; cur_cpipe = o[8]; }
                    if (o[9] && cur_ch0 != o[9]) { [compute setBuffer:OBJ(o[9]) offset:0 atIndex:0]; cur_ch0 = o[9]; }
                    if (o[10] && cur_ch1 != o[10]) { [compute setBuffer:OBJ(o[10]) offset:0 atIndex:1]; cur_ch1 = o[10]; }
                    if (tlab_ptr && o[12] && tlab_used + o[12] <= tlab_cap) {
                        u64 toff = tlab_used;
                        memcpy(tlab_ptr + toff, (const void *)(uintptr_t)o[11], o[12]);
                        tlab_used += (o[12] + 15) & ~15ull;
                        if (!cur_ctlab) { [compute setBuffer:tlab offset:toff atIndex:2]; cur_ctlab = 1; }
                        else [compute setBufferOffset:toff atIndex:2];
                    } else {
                        [compute setBytes:(const void *)(uintptr_t)o[11] length:o[12] atIndex:2];
                        cur_ctlab = 0;
                    }
                    for (u64 r = 0; r < records; r++)
                        [compute dispatchThreadgroupsWithIndirectBuffer:scratch indirectBufferOffset:off + 20 * r
                                                 threadsPerThreadgroup:MTLSizeMake(o[13], o[14], o[15])];
                    GPROF_TAG(1);
                    GPROF_CPIPE(o[8]);
                    TRACE_DISPATCH(o[8], 2, 0, 0, 0, trace_args(scratch, off));
                    st_icc += records;
                    compute_dirty = 1;
                    compute_wrote_since_enc = 1;
                    break;
                }
                if (!render) { ok = 0; break; }
                off = clamped_at ? clamped_at[k] : 0;
                if (!off || off == ~0ull) { rect_expanded_next = 0; break; }
                render_dirty = 1;
                st_irc += records;
                if (o[0] == 4 || o[0] == 5) {
                    uint32_t vertices = (uint32_t)o[8], prims = (uint32_t)o[9];
                    if (!vertices || !prims) break;
                    struct draw_info info = {
                        .index_type = (uint16_t)(o[0] == 5 ? o[11] : 0), .topology = 3,
                        .primitives_per_mesh_group = (uint16_t)prims, .object_group_vertices = (uint16_t)vertices,
                        .mesh_group_primitives = (uint16_t)prims, .geometry_instances = (uint16_t)(o[10] ? o[10] : 1),
                        .index_buffer = o[0] == 5 ? o[12] : 0,
                    };
                    [render setObjectBytes:&info length:sizeof(info) atIndex:5];
                    [render setMeshBytes:&info length:sizeof(info) atIndex:5];
                    for (u64 r = 0; r < records; r++) {
                        u64 rec = off + 32 * r;
                        [render setObjectBuffer:scratch offset:rec atIndex:4];
                        [render drawMeshThreadgroupsWithIndirectBuffer:scratch indirectBufferOffset:rec + 20
                                           threadsPerObjectThreadgroup:MTLSizeMake(vertices, 1, 1)
                                             threadsPerMeshThreadgroup:MTLSizeMake(prims, 1, 1)];
                    }
                    break;
                }
                for (u64 r = 0; r < records; r++) {
                    u64 rec = off + 20 * r;
                    if (o[0] == 0 || (o[0] == 1 && rect_expanded_next))
                        [render drawPrimitives:(MTLPrimitiveType)o[8] indirectBuffer:scratch indirectBufferOffset:rec];
                    else if (o[0] == 1)
                        [render drawIndexedPrimitives:(MTLPrimitiveType)o[8] indexType:o[9] ? MTLIndexTypeUInt32 : MTLIndexTypeUInt16
                                          indexBuffer:OBJ(o[10]) indexBufferOffset:o[11] indirectBuffer:scratch indirectBufferOffset:rec];
                    else
                        [render drawMeshThreadgroupsWithIndirectBuffer:scratch indirectBufferOffset:rec
                                           threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
                                             threadsPerMeshThreadgroup:MTLSizeMake(o[8], o[9], o[10])];
                }
                rect_expanded_next = 0;
                break;
            }
            case K_DISPATCH:
                if (len != 12) { ok = 0; break; }
                if (STATS_SPLIT_BEFORE(o[0])) { END_COMPUTE }
                want_nowait = 1;
                COMPUTE
                if (compute_dirty && (serial_compute == 2 || serial_compute == 3) && cur_cpipe && cur_cpipe != o[0]) {
                    [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                    st_bc_imp++;
                    compute_dirty = 0;
                }
                if (cur_cpipe != o[0]) { [compute setComputePipelineState:OBJ(o[0])]; cur_cpipe = o[0]; }
                if (o[1] && cur_ch0 != o[1]) { [compute setBuffer:OBJ(o[1]) offset:0 atIndex:0]; cur_ch0 = o[1]; }
                if (o[2] && cur_ch1 != o[2]) { [compute setBuffer:OBJ(o[2]) offset:0 atIndex:1]; cur_ch1 = o[2]; }
                if (tlab_ptr && o[4] && tlab_used + o[4] <= tlab_cap) {
                    u64 toff = tlab_used;
                    memcpy(tlab_ptr + toff, (const void *)(uintptr_t)o[3], o[4]);
                    tlab_used += (o[4] + 15) & ~15ull;
                    if (!cur_ctlab) { [compute setBuffer:tlab offset:toff atIndex:2]; cur_ctlab = 1; }
                    else [compute setBufferOffset:toff atIndex:2];
                } else {
                    [compute setBytes:(const void *)(uintptr_t)o[3] length:o[4] atIndex:2];
                    cur_ctlab = 0;
                }
                [compute dispatchThreadgroups:MTLSizeMake(o[5], o[6], o[7])
                        threadsPerThreadgroup:MTLSizeMake(o[8], o[9], o[10])];
                GPROF_TAG(1);
                GPROF_CPIPE(o[0]);
                TRACE_DISPATCH(o[0], 0, o[5], o[6], o[7], NULL);
                st_disp++;
                compute_dirty = 1;
                compute_wrote_since_enc = 1;
                break;
            case K_BARRIER:
                // Inside a compute encoder or a render pass, a memory barrier;
                // skip redundant barriers with no intervening work (new encoders
                // already synchronized via `waitForFence:`).
                // A barrier with no compute hazard (`K_BARRIER_NO_COMPUTE`, see
                // `lean_compute_barriers`) leaves `compute_dirty` set, so the
                // next barrier that has one still drains.
                // `MACBOX_METAL_RC_OVERLAP`: an encoder that skipped the render
                // passes ends here, so what follows the barrier waits for them.
                if (compute && compute_nowait) { END_COMPUTE }
                if (render || rfence_armed) rchain_bar = 1;
                if (compute && compute_dirty) {
                    if (lean_compute_barriers && (header & K_BARRIER_NO_COMPUTE) && !lean_other) {
                        st_bc_lean++;
                    } else {
                        [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                        st_bc++;
                        compute_dirty = 0;
                        lean_other = 0;
                    }
                } else if (compute) {
                    // Nothing unsynchronized since the last barrier.
                    lean_other = 0;
                }
                if (compute && (header & K_BARRIER_NO_IND) == 0) ind_c_saw_barrier = 1;
                sched_since |= (header & K_BARRIER_NO_IND) ? 8 : 4;
                if (render && render_dirty) {
                    [render memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures
                                       afterStages:ALL_RENDER
                                      beforeStages:ALL_RENDER];
                    st_br++;
                    render_dirty = 0;
                }
                if (rfence_armed && barrier_serializes_render(header, tbdr_pipeline) && !(tbdr_pipeline && (header & K_BARRIER_NO_PREFRAG))) render_barrier_pending = 1;
                END_BLIT
                break;
            case K_COPY:
                if (len != 6) { ok = 0; break; }
                if (compute && compute_nowait) { END_COMPUTE }
                // `MACBOX_METAL_COPY_IN_COMPUTE` (see `copy_in_compute`).
                if (compute && !blit && copy_in_compute()) {
                    if (compute_dirty) [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                    if (encode_copy_kernel(compute, OBJ(o[0]), o[1], OBJ(o[2]), o[3], o[4], 0)) {
                        [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                        RESET_COMPUTE_CACHE();
                        compute_dirty = 0;
                        GPROF_TAG(2);
                        if (st_on) sched_copy_in_comp++;
                        break;
                    }
                    compute_dirty = 0;
                }
                BLIT
                GPROF_TAG(2);
                [blit copyFromBuffer:OBJ(o[0]) sourceOffset:o[1] toBuffer:OBJ(o[2]) destinationOffset:o[3] size:o[4]];
                break;
            case K_FILL:
                if (len != 5) { ok = 0; break; }
                if (compute && compute_nowait) { END_COMPUTE }
                if (compute && !blit && copy_in_compute()) {
                    if (compute_dirty) [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                    if (encode_copy_kernel(compute, nil, 0, OBJ(o[0]), o[1], o[2], (uint32_t)o[3])) {
                        [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                        RESET_COMPUTE_CACHE();
                        compute_dirty = 0;
                        GPROF_TAG(2);
                        if (st_on) sched_copy_in_comp++;
                        break;
                    }
                    compute_dirty = 0;
                }
                BLIT
                GPROF_TAG(2);
                [blit fillBuffer:OBJ(o[0]) range:NSMakeRange(o[1], o[2]) value:(uint8_t)o[3]];
                break;
            case K_PASS: {
                if (len != 53) { ok = 0; break; }
                if (st_on) {
                    if (compute) st_rp_comp++;
                    else if (blit) st_rp_blit++;
                    else if (rfence_armed && render_barrier_pending) st_rp_bar++;
                    u64 targets[20];
                    for (int ti = 0; ti < 8; ti++) { targets[2 * ti] = o[5 * ti]; targets[2 * ti + 1] = o[5 * ti + 1]; }
                    targets[16] = o[40]; targets[17] = o[41]; targets[18] = o[44]; targets[19] = o[45];
                    if (have_prev_targets && memcmp(targets, prev_targets, sizeof(targets)) == 0) {
                        st_rp_same++;
                        sched_same[sched_since & 63]++;
                    }
                    if (sched_last == 3 && (sched_since & ~(4 | 8)) == 0) sched_rr_bar_only++;
                    if (!compute && !blit && sched_last == 3) {
                        if (sched_since & 4) sched_rr_full++;
                        else if (sched_since & 8) sched_rr_noind++;
                        else if (!sched_since) sched_rr_none++;
                    }
                    if (compute && compute_dirty) sched_rc_nobar++;
                    sched_trans[3][compute ? 1 : blit ? 2 : render ? 3 : sched_last]++;
                    sched_open_by[3][K_PASS]++;
                    for (int ai = 0; ai < 10; ai++) {
                        const u64 *c = ai < 8 ? o + 5 * ai : (ai == 8 ? o + 40 : o + 44);
                        if (!c[0]) continue;
                        u64 px = o[48] * o[49] * (o[50] ? o[50] : 1) * (o[51] > 1 ? o[51] : 1);
                        u64 ld = (c[2] & 0xff) % 3, sto = (c[2] >> 8 & 0xff) % 2;
                        if (ld == 0) { sched_ld++; sched_ld_px += px; if (ai >= 8) sched_dld_px += px; }
                        else if (ld == 1) sched_clr++;
                        else sched_dc++;
                        if (sto == 0) { sched_st++; sched_st_px += px; if (ai >= 8) sched_dst_px += px; if (o[50] > 1) sched_msaa_st++; }
                    }
                    memcpy(prev_targets, targets, sizeof(targets));
                    have_prev_targets = 1;
                }
                END_BLIT
                END_RENDER
                // TBDR mode 2: the clamp of this pass's own indirect draws, alone
                // between two render passes, does not wait for the fragment stage of
                // the pass before, and the pass still overlaps it.
                int keep_rfence = tbdr_pipeline >= 2 && !compute && rfence_armed && !render_barrier_pending;
                if (keep_rfence) rfence_armed = 0;
                u64 cenc_before_hoist = st_cenc;
                // Hoist indirect-draw clamping across all consecutive barrier-free render
                // passes (no intervening K_BARRIER / compute / blit), avoiding redundant
                // RENDER -> COMPUTE(clamp) -> RENDER pipeline drains between back-to-back
                // render passes and keeping TBDR vertex/fragment overlap intact.
                if (clamped_at && scratch) {
                    u64 n_jobs = 0;
                    for (u64 i = at + len, k = indirect_seen; i < a->words;) {
                        u64 h = w[i], l = (h >> 16) & 0xffff, sk = h & 0xffff;
                        if (l == 0) break;
                        if (sk == K_INDIRECT && l == 17) {
                            if (w[i + 1] == 2) break;
                            if (!clamped_at[k] && w[i + 5] && w[i + 2]) n_jobs++;
                            k++;
                        } else if (sk == K_PASS || sk == K_END_PASS || sk == K_RENDER_PIPELINE
                                   || sk == K_RASTER || sk == K_VIEWPORTS || sk == K_SCISSORS
                                   || sk == K_BLEND_COLOR || sk == K_STENCIL_REF || sk == K_ARGS
                                   || sk == K_DRAW || sk == K_DRAW_INDEXED || sk == K_VERTEX_BUFFERS
                                   || sk == K_DRAW_GEOMETRY || sk == K_DRAW_MESH
                                   || sk == K_EXPAND_RECTS_INDIRECT
                                   || (sk == K_BARRIER && (h & K_BARRIER_NO_IND) != 0)
                                   || (sk == K_QUERY && l == 6 && w[i + 1] != 2)) {
                            // Barrier-free render pass or texture-only barrier: safe to hoist clamps across.
                        } else {
                            break;
                        }
                        i += l;
                    }
                    if (n_jobs > 0) {
                        u64 jobs_off = scratch_used;
                        scratch_used += n_jobs * sizeof(struct clamp_job);
                        struct clamp_job *jobs = (struct clamp_job *)((uint8_t *)scratch.contents + jobs_off);
                        u64 ji = 0;
                        for (u64 i = at + len, k = indirect_seen; i < a->words && ji < n_jobs;) {
                            u64 h = w[i], l = (h >> 16) & 0xffff, sk = h & 0xffff;
                            if (l == 0) break;
                            if (sk == K_INDIRECT && l == 17) {
                                if (w[i + 1] == 2) break;
                                const u64 *c = w + i + 1;
                                if (!clamped_at[k] && c[4] && c[1]) {
                                    u64 rec_bytes = c[0] >= 4 ? 32 : 20;
                                    u64 out_off = scratch_used;
                                    scratch_used += (c[4] * rec_bytes + 15) & ~15ull;
                                    __unsafe_unretained id<MTLBuffer> inb = OBJ(c[1]);
                                    __unsafe_unretained id<MTLBuffer> cntb = c[5] ? OBJ(c[5]) : nil;
                                    jobs[ji++] = (struct clamp_job){
                                        .in_gpu = inb.gpuAddress + c[2],
                                        .count_gpu = cntb ? (cntb.gpuAddress + c[6]) : 0,
                                        .out_off = (uint32_t)out_off,
                                        .kind = (uint32_t)c[0],
                                        .stride = (uint32_t)c[3],
                                        .records = (uint32_t)c[4],
                                        .counted = c[5] != 0,
                                        .widest = (uint32_t)c[7],
                                        .vertices = (uint32_t)(c[0] >= 4 ? c[8] : 0),
                                        ._pad = 0,
                                    };
                                    clamped_at[k] = out_off;
                                }
                                k++;
                            } else if (sk == K_PASS || sk == K_END_PASS || sk == K_RENDER_PIPELINE
                                       || sk == K_RASTER || sk == K_VIEWPORTS || sk == K_SCISSORS
                                       || sk == K_BLEND_COLOR || sk == K_STENCIL_REF || sk == K_ARGS
                                       || sk == K_DRAW || sk == K_DRAW_INDEXED || sk == K_VERTEX_BUFFERS
                                       || sk == K_DRAW_GEOMETRY || sk == K_DRAW_MESH
                                       || sk == K_EXPAND_RECTS_INDIRECT
                                       || (sk == K_BARRIER && (h & K_BARRIER_NO_IND) != 0)
                                       || (sk == K_QUERY && l == 6 && w[i + 1] != 2)) {
                                // Keep scanning the same render-pass region.
                            } else {
                                break;
                            }
                            i += l;
                        }
                        COMPUTE
                        if (compute_dirty) {
                            [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                            compute_dirty = 0;
                        }
                        dispatch_clamp_batch(compute, scratch, jobs_off, ji);
                        GPROF_TAG(2);
                        st_irb++;
                        RESET_COMPUTE_CACHE();
                    }
                    // GPU-side indirect RECTANGLE_LIST vertex expansion right after clamping.
                    if (rect_scratch && rect_offs) {
                        u64 n_rects_pass = 0;
                        for (u64 i = at + len; i < a->words;) {
                            u64 h = w[i], l = (h >> 16) & 0xffff;
                            if (l == 0 || (h & 0xffff) == K_END_PASS || (h & 0xffff) == K_PASS) break;
                            if ((h & 0xffff) == K_EXPAND_RECTS_INDIRECT && l >= 9) n_rects_pass++;
                            i += l;
                        }
                        if (n_rects_pass > 0) {
                            id<MTLComputePipelineState> ep = expand_rects_pipeline(0);
                            id<MTLComputePipelineState> rp = expand_rects_pipeline(1);
                            COMPUTE
                            [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];
                            for (u64 i = at + len, k = indirect_seen; i < a->words;) {
                                u64 h = w[i], l = (h >> 16) & 0xffff;
                                if (l == 0 || (h & 0xffff) == K_END_PASS || (h & 0xffff) == K_PASS) break;
                                if ((h & 0xffff) == K_EXPAND_RECTS_INDIRECT && l >= 9) {
                                    // Find the immediately following K_INDIRECT's clamped slot `k` and rewrite once.
                                    u64 group_start = i, group_end = i;
                                    u64 min_max_rects = ~0ull;
                                    uint32_t group_indexed = 0;
                                    while (group_end < a->words) {
                                        u64 gh = w[group_end], gl = (gh >> 16) & 0xffff;
                                        if (gl == 0 || (gh & 0xffff) != K_EXPAND_RECTS_INDIRECT || gl < 9) break;
                                        if (w[group_end + 5] < min_max_rects) min_max_rects = w[group_end + 5];
                                        if ((w[group_end + 1] >> 33) & 1u) group_indexed = 1;
                                        group_end += gl;
                                    }
                                    u64 args_off = (k < indirect) ? clamped_at[k] : 0;
                                    for (u64 gi = group_start; gi < group_end;) {
                                        u64 gl = (w[gi] >> 16) & 0xffff;
                                        const u64 *ro = w + gi + 1;
                                        u64 stride = ro[3] & 0xffffffffu, src_verts = ro[3] >> 32;
                                        u64 max_rects = ro[4], elen = ro[5];
                                        uint32_t is_idx = (uint32_t)((ro[0] >> 33) & 1u);
                                        uint32_t wide_idx = (uint32_t)((ro[0] >> 32) & 1u);
                                        if (elen > 16) elen = 16;
                                        u64 out_b = (max_rects * 6ull * stride + 15) & ~15ull;
                                        u64 out_off = rect_scratch_used;
                                        rect_scratch_used += out_b;
                                        if (rect_prepped < rect_expands) rect_offs[rect_prepped++] = out_off;
                                        if (ep && args_off && ro[1] && (!is_idx || ro[6]) && max_rects > 0 && stride > 0) {
                                            struct rect_expand_params prm = {0};
                                            prm.stride = (uint32_t)stride;
                                            prm.max_rects = (uint32_t)max_rects;
                                            prm.elems_len = (uint32_t)elen;
                                            prm.indexed = is_idx ? (wide_idx ? 2u : 1u) : 0u;
                                            prm.src_verts = (uint32_t)src_verts;
                                            for (u64 ei = 0; ei < elen; ei++) {
                                                u64 ew = ro[8 + ei];
                                                prm.elem_off[ei] = (uint32_t)(ew & 0xffffffffu);
                                                prm.elem_kind[ei] = (uint32_t)((ew >> 32) & 0xffu);
                                                prm.elem_n[ei] = (uint32_t)((ew >> 40) & 0xffu);
                                            }
                                            [compute setComputePipelineState:ep];
                                            [compute setBuffer:scratch offset:args_off atIndex:0];
                                            [compute setBuffer:OBJ(ro[1]) offset:ro[2] atIndex:1];
                                            [compute setBuffer:rect_scratch offset:out_off atIndex:2];
                                            [compute setBytes:&prm length:sizeof(prm) atIndex:3];
                                            [compute setBuffer:(is_idx ? OBJ(ro[6]) : scratch) offset:(is_idx ? ro[7] : 0) atIndex:4];
                                            [compute dispatchThreadgroups:MTLSizeMake((max_rects + 63) / 64, 1, 1)
                                                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                                        }
                                        gi += gl;
                                    }
                                    if (rp && args_off && min_max_rects != ~0ull) {
                                        struct rect_rewrite_params rw = { (uint32_t)min_max_rects, group_indexed };
                                        [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];
                                        [compute setComputePipelineState:rp];
                                        [compute setBuffer:scratch offset:args_off atIndex:0];
                                        [compute setBytes:&rw length:sizeof(rw) atIndex:1];
                                        [compute dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                                                threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                                        [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];
                                    }
                                    RESET_COMPUTE_CACHE();
                                    i = group_end;
                                    continue;
                                }
                                if ((h & 0xffff) == K_INDIRECT && l == 17) k++;
                                i += l;
                            }
                        }
                    }
                }
                END_COMPUTE
                if (st_cenc != cenc_before_hoist) st_rp_clamp++;
                if (keep_rfence) { rfence_armed = 1; render_barrier_pending = 0; }
                MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
                if (occlusion_vis()) {
                    pass.visibilityResultBuffer = occlusion_vis();
                    // Before macOS 26 a pass restarts the counts of the slots it uses,
                    // so a query spanning passes reports its last pass only.
                    if (@available(macOS 26.0, *)) pass.visibilityResultType = MTLVisibilityResultTypeAccumulate;
                }
                static const MTLLoadAction loads[3] = {MTLLoadActionLoad, MTLLoadActionClear, MTLLoadActionDontCare};
                static const MTLStoreAction stores[2] = {MTLStoreActionStore, MTLStoreActionDontCare};
                for (int i = 0; i < 8; i++) {
                    const u64 *c = o + 5 * i;
                    if (!c[0]) continue;
                    __unsafe_unretained MTLRenderPassColorAttachmentDescriptor *d = pass.colorAttachments[i];
                    __unsafe_unretained id<MTLTexture> ct = OBJ(c[0]);
                    d.texture = ct;
                    d.level = c[1] & 0xffff;
                    // A 3D texture's slices are its depth planes.
                    if (ct.textureType == MTLTextureType3D) d.depthPlane = c[1] >> 16 & 0xffff;
                    else d.slice = c[1] >> 16 & 0xffff;
                    d.loadAction = loads[(c[2] & 0xff) % 3];
                    d.storeAction = stores[(c[2] >> 8 & 0xff) % 2];
                    d.clearColor = make_clear_color(ct.pixelFormat, c[3], c[4]);
                }
                const u64 *dp = o + 40, *st = o + 44;
                if (dp[0]) {
                    __unsafe_unretained MTLRenderPassDepthAttachmentDescriptor *da = pass.depthAttachment;
                    da.texture = OBJ(dp[0]);
                    da.level = dp[1] & 0xffff;
                    da.slice = dp[1] >> 16 & 0xffff;
                    da.loadAction = loads[(dp[2] & 0xff) % 3];
                    da.storeAction = stores[(dp[2] >> 8 & 0xff) % 2];
                    da.clearDepth = as_float(dp[3]);
                }
                if (st[0]) {
                    __unsafe_unretained MTLRenderPassStencilAttachmentDescriptor *sa = pass.stencilAttachment;
                    sa.texture = OBJ(st[0]);
                    sa.level = st[1] & 0xffff;
                    sa.slice = st[1] >> 16 & 0xffff;
                    sa.loadAction = loads[(st[2] & 0xff) % 3];
                    sa.storeAction = stores[(st[2] >> 8 & 0xff) % 2];
                    sa.clearStencil = (uint32_t)st[3];
                }
                // A pass with no attachment (rasterizing for its side effects)
                // needs its size and sample count given.
                pass.renderTargetWidth = o[48];
                pass.renderTargetHeight = o[49];
                pass.defaultRasterSampleCount = o[50] ? o[50] : 1;
                if (o[51] > 1) pass.renderTargetArrayLength = o[51];
                int has_color_att = 0;
                for (int ci = 0; ci < 8; ci++) {
                    if (o[5 * ci]) { has_color_att = 1; break; }
                }
                if (gprof_sb && gprof_nsamp + 4 <= GPROF_MAX_SAMPLES && gprof_rc < GPROF_MAX_RECS) {
                    pass.sampleBufferAttachments[0].sampleBuffer = gprof_sb;
                    pass.sampleBufferAttachments[0].startOfVertexSampleIndex = (NSUInteger)gprof_nsamp;
                    pass.sampleBufferAttachments[0].endOfVertexSampleIndex = (NSUInteger)(gprof_nsamp + 1);
                    pass.sampleBufferAttachments[0].startOfFragmentSampleIndex = (NSUInteger)(gprof_nsamp + 2);
                    pass.sampleBufferAttachments[0].endOfFragmentSampleIndex = (NSUInteger)(gprof_nsamp + 3);
                    gprof_cur = (int)gprof_rc;
                    gprof_recs[gprof_rc++] = (struct gprof_rec){
                        .kind = 1, .flags = (uint16_t)(has_color_att ? 0 : 1),
                        .s0 = (uint16_t)gprof_nsamp, .s1 = (uint16_t)(gprof_nsamp + 1),
                        .s2 = (uint16_t)(gprof_nsamp + 2), .s3 = (uint16_t)(gprof_nsamp + 3),
                        .rw = (uint16_t)o[48], .rh = (uint16_t)o[49], .cpipe = 0,
                    };
                    gprof_nsamp += 4;
                } else {
                    gprof_cur = -1;
                }
                // A pass opened with no render passes pending starts a new chain
                // for `MACBOX_METAL_RC_OVERLAP`'s barrier check.
                if (!rfence_armed) rchain_bar = 0;
                render = [commands renderCommandEncoderWithDescriptor:pass];
                sched_draws0 = st_draw + st_mesh + st_irc;
                if (!render) { ok = 0; break; }
                st_renc++;
                cb_encoded = 1;
                RESET_RENDER_CACHE();
                [render waitForFence:fence beforeStages:ALL_RENDER];
                if (rfence_armed) {
                    if (render_barrier_pending || !tbdr_pipeline) {
                        [render waitForFence:rfence beforeStages:ALL_RENDER];
                        render_barrier_pending = 0;
                    } else {
                        [render waitForFence:rfence beforeStages:MTLRenderStageFragment];
                        st_rpipe++;
                    }
                }
                pass_w = o[48];
                pass_h = o[49];
                break;
            }
            case K_END_PASS:
                END_RENDER
                break;
            case K_TIMESTAMP: {
                if (len != 2) { ok = 0; break; }
                if (ts_n == ts_cap) {
                    u64 cap = ts_cap ? ts_cap * 2 : 16;
                    u64 *grown = realloc(ts_addr, cap * sizeof(u64));
                    if (!grown) { ok = 0; break; }
                    ts_addr = grown;
                    ts_cap = cap;
                }
                u64 idx = ts_n;
                ts_addr[ts_n++] = o[0];
                if (!ts_tried) {
                    ts_tried = 1;
                    ts_sb = ts_acquire(&ts_slot);
                    if (ts_sb) {
                        MTLTimestamp c0 = 0;
                        [device sampleTimestamps:&c0 gpuTimestamp:&ts_g0];
                        ts_u0 = now_ns();
                    }
                }
                if (!ts_sb || idx >= TS_MAX) break;
                // Between passes (the PE side holds a timestamp asked for in a
                // pass until the pass ends): a one-fill blit pass that waits for
                // everything before it, sampled when it ends.
                END_COMPUTE
                END_BLIT
                END_RENDER
                MTLBlitPassDescriptor *tpd = [MTLBlitPassDescriptor blitPassDescriptor];
                tpd.sampleBufferAttachments[0].sampleBuffer = ts_sb;
                tpd.sampleBufferAttachments[0].startOfEncoderSampleIndex = MTLCounterDontSample;
                tpd.sampleBufferAttachments[0].endOfEncoderSampleIndex = (NSUInteger)idx;
                id<MTLBlitCommandEncoder> tb = [commands blitCommandEncoderWithDescriptor:tpd];
                [tb waitForFence:fence];
                if (rfence_armed) [tb waitForFence:rfence];
                [tb fillBuffer:ts_scratch range:NSMakeRange(0, 4) value:0];
                [tb updateFence:fence];
                [tb endEncoding];
                rfence_armed = 0;
                render_barrier_pending = 0;
                sched_last = 2;
                sched_since |= 16;
                cb_encoded = 1;
                st_benc++;
                break;
            }
            case K_RENDER_PIPELINE:
                if (len != 3 || !render) { ok = 0; break; }
                if (cur_rpipe != o[0]) { [render setRenderPipelineState:OBJ(o[0])]; cur_rpipe = o[0]; }
                if (cur_rdstate != o[1]) { [render setDepthStencilState:o[1] ? OBJ(o[1]) : default_depth]; cur_rdstate = o[1]; }
                break;
            case K_RASTER:
                if (len != 8 || !render) { ok = 0; break; }
                if (!cur_has_raster || memcmp(cur_raster, o, sizeof(cur_raster)) != 0) {
                    memcpy(cur_raster, o, sizeof(cur_raster));
                    cur_has_raster = 1;
                    [render setCullMode:(MTLCullMode)o[0]];
                    [render setFrontFacingWinding:(MTLWinding)o[1]];
                    [render setTriangleFillMode:(MTLTriangleFillMode)o[2]];
                    [render setDepthBias:as_float(o[3]) slopeScale:as_float(o[4]) clamp:as_float(o[5])];
                    [render setDepthClipMode:(MTLDepthClipMode)o[6]];
                }
                break;
            case K_VIEWPORTS: {
                if (len < 2 || !render || len != 2 + 3 * o[0] || o[0] > 16) { ok = 0; break; }
                u64 vn = o[0];
                if (cur_vp_n == vn && memcmp(cur_vp, o + 1, vn * 3 * sizeof(u64)) == 0) break;
                cur_vp_n = vn;
                memcpy(cur_vp, o + 1, vn * 3 * sizeof(u64));
                MTLViewport v[16];
                for (u64 i = 0; i < vn; i++) {
                    const u64 *x = o + 1 + 3 * i;
                    v[i] = (MTLViewport){as_float(x[0]), as_float(x[0] >> 32), as_float(x[1]), as_float(x[1] >> 32),
                                         as_float(x[2]), as_float(x[2] >> 32)};
                }
                [render setViewports:v count:vn];
                break;
            }
            case K_SCISSORS: {
                if (len < 2 || !render || len != 2 + 2 * o[0] || o[0] > 16) { ok = 0; break; }
                u64 sn = o[0];
                if (cur_sc_n == sn && memcmp(cur_sc, o + 1, sn * 2 * sizeof(u64)) == 0) break;
                cur_sc_n = sn;
                memcpy(cur_sc, o + 1, sn * 2 * sizeof(u64));
                MTLScissorRect r[16];
                for (u64 i = 0; i < sn; i++) {
                    const u64 *x = o + 1 + 2 * i;
                    NSUInteger sx = (NSUInteger)(x[0] & 0xffffffff), sy = (NSUInteger)(x[0] >> 32);
                    NSUInteger sw = (NSUInteger)(x[1] & 0xffffffff), sh = (NSUInteger)(x[1] >> 32);
                    if (pass_w && sx > pass_w) sx = pass_w;
                    if (pass_h && sy > pass_h) sy = pass_h;
                    if (pass_w && sx + sw > pass_w) sw = pass_w - sx;
                    if (pass_h && sy + sh > pass_h) sh = pass_h - sy;
                    r[i] = (MTLScissorRect){sx, sy, sw, sh};
                }
                [render setScissorRects:r count:sn];
                break;
            }
            case K_BLEND_COLOR:
                if (len != 3 || !render) { ok = 0; break; }
                if (!cur_has_blend || cur_blend[0] != o[0] || cur_blend[1] != o[1]) {
                    cur_blend[0] = o[0]; cur_blend[1] = o[1]; cur_has_blend = 1;
                    [render setBlendColorRed:as_float(o[0]) green:as_float(o[0] >> 32) blue:as_float(o[1]) alpha:as_float(o[1] >> 32)];
                }
                break;
            case K_STENCIL_REF:
                if (len != 3 || !render) { ok = 0; break; }
                if (!cur_has_sref || cur_sref[0] != o[0] || cur_sref[1] != o[1]) {
                    cur_sref[0] = o[0]; cur_sref[1] = o[1]; cur_has_sref = 1;
                    [render setStencilFrontReferenceValue:(uint32_t)o[0] backReferenceValue:(uint32_t)o[1]];
                }
                break;
            case K_ARGS: {
                if (len != 6 || !render) { ok = 0; break; }
                const void *bytes = (const void *)(uintptr_t)o[1];
                int use_tlab = (tlab_ptr && o[2] && tlab_used + o[2] <= tlab_cap);
                u64 toff = 0;
                if (use_tlab) {
                    toff = tlab_used;
                    memcpy(tlab_ptr + toff, bytes, o[2]);
                    tlab_used += (o[2] + 15) & ~15ull;
                }
                switch (o[0]) {
                case 0:
                    if (o[3] && cur_rh[0][0] != o[3]) { [render setVertexBuffer:OBJ(o[3]) offset:0 atIndex:0]; cur_rh[0][0] = o[3]; }
                    if (o[4] && cur_rh[0][1] != o[4]) { [render setVertexBuffer:OBJ(o[4]) offset:0 atIndex:1]; cur_rh[0][1] = o[4]; }
                    if (use_tlab) {
                        if (!cur_rtlab[0]) { [render setVertexBuffer:tlab offset:toff atIndex:2]; cur_rtlab[0] = 1; }
                        else [render setVertexBufferOffset:toff atIndex:2];
                    } else { [render setVertexBytes:bytes length:o[2] atIndex:2]; cur_rtlab[0] = 0; }
                    break;
                case 1:
                    if (o[3] && cur_rh[1][0] != o[3]) { [render setFragmentBuffer:OBJ(o[3]) offset:0 atIndex:0]; cur_rh[1][0] = o[3]; }
                    if (o[4] && cur_rh[1][1] != o[4]) { [render setFragmentBuffer:OBJ(o[4]) offset:0 atIndex:1]; cur_rh[1][1] = o[4]; }
                    if (use_tlab) {
                        if (!cur_rtlab[1]) { [render setFragmentBuffer:tlab offset:toff atIndex:2]; cur_rtlab[1] = 1; }
                        else [render setFragmentBufferOffset:toff atIndex:2];
                    } else { [render setFragmentBytes:bytes length:o[2] atIndex:2]; cur_rtlab[1] = 0; }
                    break;
                case 2:
                    if (o[3] && cur_rh[2][0] != o[3]) { [render setMeshBuffer:OBJ(o[3]) offset:0 atIndex:0]; cur_rh[2][0] = o[3]; }
                    if (o[4] && cur_rh[2][1] != o[4]) { [render setMeshBuffer:OBJ(o[4]) offset:0 atIndex:1]; cur_rh[2][1] = o[4]; }
                    if (use_tlab) {
                        if (!cur_rtlab[2]) { [render setMeshBuffer:tlab offset:toff atIndex:2]; cur_rtlab[2] = 1; }
                        else [render setMeshBufferOffset:toff atIndex:2];
                    } else { [render setMeshBytes:bytes length:o[2] atIndex:2]; cur_rtlab[2] = 0; }
                    break;
                case 3:
                    if (o[3] && cur_rh[3][0] != o[3]) { [render setObjectBuffer:OBJ(o[3]) offset:0 atIndex:0]; cur_rh[3][0] = o[3]; }
                    if (o[4] && cur_rh[3][1] != o[4]) { [render setObjectBuffer:OBJ(o[4]) offset:0 atIndex:1]; cur_rh[3][1] = o[4]; }
                    if (use_tlab) {
                        if (!cur_rtlab[3]) { [render setObjectBuffer:tlab offset:toff atIndex:2]; cur_rtlab[3] = 1; }
                        else [render setObjectBufferOffset:toff atIndex:2];
                    } else { [render setObjectBytes:bytes length:o[2] atIndex:2]; cur_rtlab[3] = 0; }
                    break;
                default:
                    ok = 0;
                }
                break;
            }
            case K_DRAW:
                if (len != 6 || !render) { ok = 0; break; }
                render_dirty = 1;
                st_draw++;
                [render drawPrimitives:(MTLPrimitiveType)o[0] vertexStart:o[1] vertexCount:o[2] instanceCount:o[3] baseInstance:o[4]];
                break;
            case K_DRAW_INDEXED:
                if (len != 9 || !render) { ok = 0; break; }
                render_dirty = 1;
                st_draw++;
                [render drawIndexedPrimitives:(MTLPrimitiveType)o[0] indexCount:o[1]
                                    indexType:o[2] ? MTLIndexTypeUInt32 : MTLIndexTypeUInt16
                                  indexBuffer:OBJ(o[3]) indexBufferOffset:o[4]
                                instanceCount:o[5] baseVertex:(NSInteger)o[6] baseInstance:o[7]];
                break;
            case K_UPLOAD:
                if (len != 14) { ok = 0; break; }
                BLIT
                GPROF_TAG(2);
                // A combined depth-stencil texture takes its depth plane
                // (the plane D3D12 copies as subresource plane 0).
                [blit copyFromBuffer:OBJ(o[0]) sourceOffset:o[1] sourceBytesPerRow:o[2] sourceBytesPerImage:o[3]
                          sourceSize:MTLSizeMake(o[10], o[11], o[12]) toTexture:OBJ(o[4]) destinationSlice:o[6]
                    destinationLevel:o[5] destinationOrigin:MTLOriginMake(o[7], o[8], o[9])
                             options:depth_plane_option(OBJ(o[4]))];
                break;
            case K_COPY_TEXTURE:
                if (len != 16) { ok = 0; break; }
                BLIT
                GPROF_TAG(2);
                [blit copyFromTexture:OBJ(o[0]) sourceSlice:o[1] sourceLevel:o[2] sourceOrigin:MTLOriginMake(o[3], o[4], o[5])
                           sourceSize:MTLSizeMake(o[6], o[7], o[8]) toTexture:OBJ(o[9]) destinationSlice:o[10]
                     destinationLevel:o[11] destinationOrigin:MTLOriginMake(o[12], o[13], o[14])];
                break;
            case K_DOWNLOAD:
                if (len != 14) { ok = 0; break; }
                BLIT
                GPROF_TAG(2);
                [blit copyFromTexture:OBJ(o[0]) sourceSlice:o[2] sourceLevel:o[1] sourceOrigin:MTLOriginMake(o[3], o[4], o[5])
                           sourceSize:MTLSizeMake(o[6], o[7], o[8]) toBuffer:OBJ(o[9]) destinationOffset:o[10]
               destinationBytesPerRow:o[11] destinationBytesPerImage:o[12]
                              options:depth_plane_option(OBJ(o[0]))];
                break;
            case K_VERTEX_BUFFERS: {
                if (len < 2 || !render || len != 2 + 4 * o[0]) { ok = 0; break; }
                for (u64 i = 0; i < o[0]; i++) {
                    const u64 *b = o + 1 + 4 * i;
                    u64 slot = b[0];
                    if (slot < 32 && cur_vb_set[slot] && cur_vb_buf[slot] == b[1]
                        && cur_vb_off[slot] == b[2] && cur_vb_str[slot] == b[3]) {
                        continue;
                    }
                    if (slot < 32) {
                        cur_vb_set[slot] = 1;
                        cur_vb_buf[slot] = b[1];
                        cur_vb_off[slot] = b[2];
                        cur_vb_str[slot] = b[3];
                    }
                    [render setVertexBuffer:OBJ(b[1]) offset:b[2] attributeStride:b[3] atIndex:6 + slot];
                }
                break;
            }
            case K_DRAW_GEOMETRY: {
                if (len != 11 || !render) { ok = 0; break; }
                uint32_t count = (uint32_t)o[2], instances = (uint32_t)o[3];
                uint32_t vertices = (uint32_t)o[7], prims = (uint32_t)o[8];
                if (!count || !instances || !vertices || !prims) break;
                // {count, instances, first, base instance} drawn, {count,
                // instances, first index, base vertex, base instance} indexed.
                uint32_t args[5] = {count, instances, (uint32_t)o[4], (uint32_t)(o[0] ? o[5] : o[6]), (uint32_t)(o[0] ? o[6] : 0)};
                struct draw_info info = {
                    .index_type = (uint16_t)o[0], .topology = 3,
                    .primitives_per_mesh_group = (uint16_t)prims, .object_group_vertices = (uint16_t)vertices,
                    .mesh_group_primitives = (uint16_t)prims, .geometry_instances = (uint16_t)(o[9] ? o[9] : 1),
                    .index_buffer = o[1],
                };
                [render setObjectBytes:args length:sizeof(args) atIndex:4];
                [render setObjectBytes:&info length:sizeof(info) atIndex:5];
                [render setMeshBytes:&info length:sizeof(info) atIndex:5];
                render_dirty = 1;
                st_mesh++;
                [render drawMeshThreadgroups:MTLSizeMake((count + vertices - 1) / vertices, instances, 1)
                 threadsPerObjectThreadgroup:MTLSizeMake(vertices, 1, 1)
                   threadsPerMeshThreadgroup:MTLSizeMake(prims, 1, 1)];
                break;
            }
            case K_DRAW_MESH:
                if (len != 7 || !render) { ok = 0; break; }
                render_dirty = 1;
                st_mesh++;
                [render drawMeshThreadgroups:MTLSizeMake(o[0], o[1], o[2])
                 threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
                   threadsPerMeshThreadgroup:MTLSizeMake(o[3], o[4], o[5])];
                break;
            case K_SYNC_DEPTH: {
                if (len != 6) { ok = 0; break; }
                u64 mode = o[0], dw = o[3], dh = o[4];
                if (mode == 1 || mode == 3 || mode == 5) {
                    if (!o[1] || !o[2] || !dw || !dh) break;
                    st_sdepth++;
                    // Depth/stencil -> color uint twin: compute read of depth/stencil is valid on Metal.
                    u64 pidx = mode == 1 ? 1 : (mode == 3 ? 2 : 3);
                    __unsafe_unretained id<MTLComputePipelineState> sp = sync_depth_pipeline(pidx);
                    if (!sp) break;
                    COMPUTE
                    if (compute_dirty) {
                        [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                        compute_dirty = 0;
                    }
                    [compute setComputePipelineState:sp];
                    cur_cpipe = 0;
                    [compute setTexture:OBJ(o[1]) atIndex:0];
                    [compute setTexture:OBJ(o[2]) atIndex:1];
                    [compute dispatchThreadgroups:MTLSizeMake((dw + 7) / 8, (dh + 7) / 8, 1)
                            threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                    GPROF_TAG(4);
                    int next_read_sync = 0;
                    if (at + len < a->words) {
                        const u64 *nc = w + at + len;
                        u64 nh = nc[0];
                        if ((nh & 0xffff) == K_SYNC_DEPTH && ((nh >> 16) & 0xffff) == 6) {
                            u64 nm = nc[1];
                            next_read_sync = (nm == 1 || nm == 3 || nm == 5);
                        }
                    }
                    if (!next_read_sync) {
                        [compute memoryBarrierWithScope:MTLBarrierScopeTextures];
                    }
                } else if (mode == 0 || mode == 2 || mode == 4) {
                    // Color uint twin -> depth/stencil: batch consecutive write-syncs
                    // (e.g. 6-slice shadow cubemaps) into disjoint `depth_scratch` offsets
                    // so all source reads and all depth writes each share one encoder.
                    struct dsync_item {
                        __unsafe_unretained id<MTLTexture> sv, st, dt;
                        NSUInteger sl, ss, dl, ds;
                        u64 dw, dh, bpr, bytes, off;
                        MTLBlitOption bopt;
                        int upgraded;
                    };
                    struct dsync_item items[64];
                    u64 n_items = 0, run_off = 0, run_end = at;
                    int any_upgraded = 0, any_native = 0;
                    while (run_end < a->words && n_items < 64) {
                        u64 sh = w[run_end], sk = sh & 0xffff, slen = (sh >> 16) & 0xffff;
                        if (sk != K_SYNC_DEPTH || slen != 6 || run_end + slen > a->words) break;
                        const u64 *so = w + run_end + 1;
                        u64 sm = so[0], sw = so[3], shh = so[4];
                        if (sm != 0 && sm != 2 && sm != 4) break;
                        if (!so[1] || !so[2] || !sw || !shh) {
                            run_end += slen;
                            continue;
                        }
                        __unsafe_unretained id<MTLTexture> sv = OBJ(so[1]);
                        __unsafe_unretained id<MTLTexture> dv = OBJ(so[2]);
                        __unsafe_unretained id<MTLTexture> st = sv.parentTexture ?: sv;
                        NSUInteger sl = sv.parentTexture ? sv.parentRelativeLevel : 0;
                        NSUInteger ss = sv.parentTexture ? sv.parentRelativeSlice : 0;
                        __unsafe_unretained id<MTLTexture> dt = dv.parentTexture ?: dv;
                        NSUInteger dl = dv.parentTexture ? dv.parentRelativeLevel : 0;
                        NSUInteger ds = dv.parentTexture ? dv.parentRelativeSlice : 0;
                        MTLPixelFormat dfmt = dt.pixelFormat;
                        MTLBlitOption bopt = MTLBlitOptionNone;
                        if (dfmt == MTLPixelFormatDepth32Float_Stencil8) {
                            bopt = (sm == 4) ? MTLBlitOptionStencilFromDepthStencil : MTLBlitOptionDepthFromDepthStencil;
                        }
                        int upgraded = (sm == 0 && dfmt != MTLPixelFormatDepth16Unorm);
                        u64 bpp = upgraded ? 4 : ((sm == 0) ? 2 : (sm == 2 ? 4 : 1));
                        u64 bpr = ((sw * bpp) + 255ull) & ~255ull;
                        u64 bytes = bpr * shh;
                        u64 aligned_bytes = (bytes + 255ull) & ~255ull;
                        if (!depth_scratch || run_off + bytes > depth_scratch.length) break;
                        items[n_items++] = (struct dsync_item){
                            .sv = sv, .st = st, .dt = dt,
                            .sl = sl, .ss = ss, .dl = dl, .ds = ds,
                            .dw = sw, .dh = shh, .bpr = bpr, .bytes = bytes, .off = run_off,
                            .bopt = bopt, .upgraded = upgraded,
                        };
                        run_off += aligned_bytes;
                        if (upgraded) any_upgraded = 1;
                        else any_native = 1;
                        st_sdepth++;
                        run_end += slen;
                    }
                    if (n_items > 0) {
                        __unsafe_unretained id<MTLComputePipelineState> sp_up = any_upgraded ? sync_depth_pipeline(0) : nil;
                        if (any_upgraded && sp_up) {
                            COMPUTE
                            if (compute_dirty) {
                                [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                                compute_dirty = 0;
                            }
                            [compute setComputePipelineState:sp_up];
                            RESET_COMPUTE_CACHE();
                            for (u64 k = 0; k < n_items; k++) {
                                if (!items[k].upgraded) continue;
                                uint32_t stride = (uint32_t)(items[k].bpr / 4);
                                [compute setTexture:items[k].sv atIndex:0];
                                [compute setBuffer:depth_scratch offset:items[k].off atIndex:0];
                                [compute setBytes:&stride length:sizeof(stride) atIndex:1];
                                [compute dispatchThreadgroups:MTLSizeMake((items[k].dw + 7) / 8, (items[k].dh + 7) / 8, 1)
                                        threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                            }
                            GPROF_TAG(4);
                            compute_dirty = 1;
                        }
                        if (any_native) {
                            if (blit && depth_scratch_dirty) {
                                END_BLIT
                            }
                            BLIT
                            GPROF_TAG(1);
                            for (u64 k = 0; k < n_items; k++) {
                                if (items[k].upgraded) continue;
                                [blit copyFromTexture:items[k].st sourceSlice:items[k].ss sourceLevel:items[k].sl
                                         sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(items[k].dw, items[k].dh, 1)
                                             toBuffer:depth_scratch destinationOffset:items[k].off
                                 destinationBytesPerRow:items[k].bpr destinationBytesPerImage:items[k].bytes];
                            }
                            // Separate write and read on the untracked scratch buffer via a fence.
                            END_BLIT
                        }
                        if (any_native || sp_up) {
                            BLIT
                            GPROF_TAG(1);
                            for (u64 k = 0; k < n_items; k++) {
                                if (items[k].upgraded && !sp_up) continue;
                                [blit copyFromBuffer:depth_scratch sourceOffset:items[k].off
                                   sourceBytesPerRow:items[k].bpr sourceBytesPerImage:items[k].bytes
                                          sourceSize:MTLSizeMake(items[k].dw, items[k].dh, 1)
                                           toTexture:items[k].dt destinationSlice:items[k].ds destinationLevel:items[k].dl
                                   destinationOrigin:MTLOriginMake(0, 0, 0) options:items[k].bopt];
                            }
                            depth_scratch_dirty = 1;
                        }
                    }
                    if (run_end > at) at = run_end - len;
                }
                break;
            }
            case K_SPATIAL_UPSCALE: {
                if (len != 7) { ok = 0; break; }
                id<MTLTexture> src_tex = OBJ(o[0]);
                id<MTLTexture> dst_tex = OBJ(o[1]);
                if (!src_tex || !dst_tex) { ok = 0; break; }
                int dst_rgb9e5 = (dst_tex.pixelFormat == MTLPixelFormatR32Uint);
                id<MTLTexture> src_view = (src_tex.pixelFormat == MTLPixelFormatR32Uint)
                    ? [src_tex newTextureViewWithPixelFormat:MTLPixelFormatRGB9E5Float]
                    : src_tex;
                if (!src_view) { ok = 0; break; }
                if (src_view != src_tex) {
                    if (!cb_retain) cb_retain = [NSMutableArray new];
                    [cb_retain addObject:src_view];
                }
                id<MTLComputePipelineState> pipeline = spatial_upscale_pipeline(dst_rgb9e5);
                if (!pipeline) { ok = 0; break; }
                uint32_t sizes[] = { (uint32_t)o[2], (uint32_t)o[3], (uint32_t)o[4], (uint32_t)o[5] };
                COMPUTE
                if (compute_dirty) [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                [compute setComputePipelineState:pipeline];
                RESET_COMPUTE_CACHE();
                [compute setTexture:src_view atIndex:0];
                [compute setTexture:dst_tex atIndex:1];
                [compute setBytes:sizes length:sizeof(sizes) atIndex:0];
                [compute dispatchThreadgroups:MTLSizeMake((sizes[2]+7)/8, (sizes[3]+7)/8, 1)
                        threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                [compute memoryBarrierWithScope:MTLBarrierScopeTextures];
                GPROF_TAG(4);
                compute_dirty = 0;
                break;
            }
            case K_TEMPORAL_UPSCALE: {
                if (len != 15) { ok = 0; break; }
                id<MTLTexture> color_tex = o[0] ? OBJ(o[0]) : nil;
                id<MTLTexture> depth_tex = o[1] ? OBJ(o[1]) : nil;
                id<MTLTexture> motion_tex = o[2] ? OBJ(o[2]) : nil;
                id<MTLTexture> exp_tex = o[3] ? OBJ(o[3]) : nil;
                id<MTLTexture> reactive_tex = o[4] ? OBJ(o[4]) : nil;
                id<MTLTexture> dst_tex = o[5] ? OBJ(o[5]) : nil;
                if (!color_tex || !dst_tex) { ok = 0; break; }
                uint32_t in_w = (uint32_t)(o[6] & 0xffffffffull);
                uint32_t in_h = (uint32_t)(o[6] >> 32);
                uint32_t out_w = (uint32_t)(o[7] & 0xffffffffull);
                uint32_t out_h = (uint32_t)(o[7] >> 32);
                float jx = as_float(o[9] & 0xffffffffull);
                float jy = as_float(o[9] >> 32);
                float mvx = as_float(o[10] & 0xffffffffull);
                float mvy = as_float(o[10] >> 32);
                float pre_exp = as_float(o[11] & 0xffffffffull);
                float sharpness = as_float(o[11] >> 32);
                u64 uflags = o[12];
                int umode = (int)((uflags >> 18) & 3ull); // 0=temporal, 1=spatial, 2=bilinear
                int reset = (uflags & (1ull << 16)) != 0;
                int enable_sharpen = (uflags & (1ull << 17)) != 0;
                static int env_init = 0;
                static float env_j_sign_x = 1.0f, env_j_sign_y = 1.0f;
                static float env_mv_sign_x = 1.0f, env_mv_sign_y = 1.0f;
                static float env_sharp = -1.0f;
                if (!env_init) {
                    env_init = 1;
                    const char *s = getenv("MACBOX_METALFX_SHARPNESS");
                    if (s && s[0]) env_sharp = strtof(s, NULL);
                    const char *js = getenv("MACBOX_METALFX_JITTER_SIGN");
                    if (js && js[0]) {
                        if (strcmp(js, "-1") == 0 || strcmp(js, "--") == 0) { env_j_sign_x = -1.0f; env_j_sign_y = -1.0f; }
                        else if (strcmp(js, "+-") == 0) { env_j_sign_x = 1.0f; env_j_sign_y = -1.0f; }
                        else if (strcmp(js, "-+") == 0) { env_j_sign_x = -1.0f; env_j_sign_y = 1.0f; }
                    }
                    const char *ms = getenv("MACBOX_METALFX_MV_SIGN");
                    if (ms && ms[0]) {
                        if (strcmp(ms, "-1") == 0 || strcmp(ms, "--") == 0) { env_mv_sign_x = -1.0f; env_mv_sign_y = -1.0f; }
                        else if (strcmp(ms, "+-") == 0) { env_mv_sign_x = 1.0f; env_mv_sign_y = -1.0f; }
                        else if (strcmp(ms, "-+") == 0) { env_mv_sign_x = -1.0f; env_mv_sign_y = 1.0f; }
                    }
                }
                float use_sharp = (env_sharp >= 0.0f) ? env_sharp : (enable_sharpen ? sharpness : 0.0f);
                if (!isfinite(use_sharp) || use_sharp < 0.0f) use_sharp = 0.0f;
                if (use_sharp > 1.0f) use_sharp = 1.0f;
                int dst_rgb9e5 = (dst_tex.pixelFormat == MTLPixelFormatR32Uint);
                id<MTLTexture> color_view = (color_tex.pixelFormat == MTLPixelFormatR32Uint)
                    ? [color_tex newTextureViewWithPixelFormat:MTLPixelFormatRGB9E5Float]
                    : color_tex;
                if (!color_view) { ok = 0; break; }
                if (color_view != color_tex) {
                    if (!cb_retain) cb_retain = [NSMutableArray new];
                    [cb_retain addObject:color_view];
                }
                int did_mfx = 0;
                // Prefer MetalFX Temporal when depth & motion vectors are supplied.
                if (umode == 0 && depth_tex && motion_tex && [MTLFXTemporalScalerDescriptor supportsDevice:device]
                    && mfx_temporal_allowed()) {
                    int want_auto_exp = ((uflags & 0x20ull) != 0) || !exp_tex;
                    int auto_exp = want_auto_exp && mfx_auto_exposure_allowed();
                    int disp_mv = (uflags & 0x2ull) != 0;
                    int jit_mv = (uflags & 0x4ull) != 0;
                    int dyn_res = ((uflags & 0x40ull) != 0) || in_w != color_view.width || in_h != color_view.height;
                    int use_reactive = reactive_tex != nil && reactive_tex.width >= in_w && reactive_tex.height >= in_h;
                    struct mfx_temporal_key want;
                    memset(&want, 0, sizeof(want));
                    want.color_fmt = color_view.pixelFormat;
                    want.depth_fmt = depth_tex.pixelFormat;
                    want.motion_fmt = motion_tex.pixelFormat;
                    want.reactive_fmt = use_reactive ? reactive_tex.pixelFormat : MTLPixelFormatInvalid;
                    want.in_w = color_view.width;
                    want.in_h = color_view.height;
                    want.out_w = out_w;
                    want.out_h = out_h;
                    want.cfg_flags = (uint64_t)((auto_exp ? 1u : 0u) | (disp_mv ? 2u : 0u) | (jit_mv ? 4u : 0u) | (dyn_res ? 8u : 0u) | (use_reactive ? 16u : 0u));
                    int just_created = 0;
                    if (!mfx_temporal || memcmp(&mfx_temporal_k, &want, sizeof(want)) != 0) {
                        if (mfx_temporal) {
                            if (!cb_retain) cb_retain = [NSMutableArray new];
                            [cb_retain addObject:mfx_temporal];
                            mfx_temporal = nil;
                        }
                        MTLFXTemporalScalerDescriptor *md = [MTLFXTemporalScalerDescriptor new];
                        md.colorTextureFormat = want.color_fmt;
                        md.depthTextureFormat = want.depth_fmt;
                        md.motionTextureFormat = want.motion_fmt;
                        md.outputTextureFormat = MTLPixelFormatRGBA16Float;
                        md.inputWidth = want.in_w;
                        md.inputHeight = want.in_h;
                        md.outputWidth = want.out_w;
                        md.outputHeight = want.out_h;
                        md.autoExposureEnabled = auto_exp ? YES : NO;
                        md.requiresSynchronousInitialization = YES;
                        if (dyn_res) {
                            md.inputContentPropertiesEnabled = YES;
                            float min_s = [MTLFXTemporalScalerDescriptor supportedInputContentMinScaleForDevice:device];
                            float max_s = [MTLFXTemporalScalerDescriptor supportedInputContentMaxScaleForDevice:device];
                            md.inputContentMinScale = min_s > 1.0f ? min_s : 1.0f;
                            md.inputContentMaxScale = max_s < 3.0f ? max_s : 3.0f;
                        }
                        if (use_reactive) {
                            md.reactiveMaskTextureEnabled = YES;
                            md.reactiveMaskTextureFormat = want.reactive_fmt;
                        }
                        if (disp_mv && [md respondsToSelector:@selector(setOutputResolutionMotionVectorsEnabled:)]) {
                            ((void (*)(id, SEL, BOOL))objc_msgSend)(md, @selector(setOutputResolutionMotionVectorsEnabled:), YES);
                        }
                        if (jit_mv && [md respondsToSelector:@selector(setJitteredMotionVectorsEnabled:)]) {
                            ((void (*)(id, SEL, BOOL))objc_msgSend)(md, @selector(setJitteredMotionVectorsEnabled:), YES);
                        }
                        mfx_temporal = [md newTemporalScalerWithDevice:device];
                        if (mfx_temporal) {
                            mfx_temporal_k = want;
                            just_created = 1;
                            fprintf(stderr, "macbox_metal: MetalFX temporal scaler created %lux%lu -> %lux%lu (cfmt=%lu dfmt=%lu mfmt=%lu rfmt=%lu auto_exp=%d dyn=%d)\n",
                                    (unsigned long)want.in_w, (unsigned long)want.in_h, (unsigned long)want.out_w, (unsigned long)want.out_h,
                                    (unsigned long)want.color_fmt, (unsigned long)want.depth_fmt, (unsigned long)want.motion_fmt,
                                    (unsigned long)want.reactive_fmt, auto_exp, dyn_res);
                        } else {
                            fprintf(stderr, "macbox_metal: MetalFX temporal scaler unsupported for cfmt=%lu dfmt=%lu mfmt=%lu %lux%lu->%lux%lu; falling back\n",
                                    (unsigned long)want.color_fmt, (unsigned long)want.depth_fmt, (unsigned long)want.motion_fmt,
                                    (unsigned long)want.in_w, (unsigned long)want.in_h, (unsigned long)want.out_w, (unsigned long)want.out_h);
                        }
                    }
                    if (mfx_temporal) {
                        MTLTextureUsage req_reactive = 0;
                        if (use_reactive) {
                            if ([mfx_temporal respondsToSelector:@selector(reactiveMaskTextureUsage)]) {
                                req_reactive = ((MTLTextureUsage (*)(id, SEL))objc_msgSend)(mfx_temporal, @selector(reactiveMaskTextureUsage));
                            } else if ([mfx_temporal respondsToSelector:@selector(reactiveTextureUsage)]) {
                                req_reactive = ((MTLTextureUsage (*)(id, SEL))objc_msgSend)(mfx_temporal, @selector(reactiveTextureUsage));
                            }
                        }
                        int usage_ok = ((color_view.usage & mfx_temporal.colorTextureUsage) == mfx_temporal.colorTextureUsage)
                            && ((depth_tex.usage & mfx_temporal.depthTextureUsage) == mfx_temporal.depthTextureUsage)
                            && ((motion_tex.usage & mfx_temporal.motionTextureUsage) == mfx_temporal.motionTextureUsage)
                            && (!use_reactive || (reactive_tex.usage & req_reactive) == req_reactive);
                        if (!cb_retain) cb_retain = [NSMutableArray new];
                        id<MTLTexture> out_tex = usage_ok ? ensure_mfx_out(out_w, out_h, mfx_temporal.outputTextureUsage, cb_retain) : nil;
                        if (out_tex) {
                            id<MTLTexture> exp_r16 = nil;
                            if (!auto_exp && want_auto_exp) {
                                exp_r16 = ensure_mfx_exp_one();
                            } else if (!auto_exp && exp_tex) {
                                if (exp_tex.pixelFormat == MTLPixelFormatR16Float) {
                                    exp_r16 = exp_tex;
                                } else {
                                    exp_r16 = ensure_mfx_exp();
                                    id<MTLComputePipelineState> ep = mfx_finish_pipeline(2);
                                    if (exp_r16 && ep) {
                                        COMPUTE
                                        if (compute_dirty) [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                                        [compute setComputePipelineState:ep];
                                        RESET_COMPUTE_CACHE();
                                        [compute setTexture:exp_tex atIndex:0];
                                        [compute setTexture:exp_r16 atIndex:1];
                                        [compute dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                                        compute_dirty = 1;
                                    }
                                }
                            }
                            FLUSH_PRE_MFX();
                            mfx_temporal.colorTexture = color_view;
                            mfx_temporal.depthTexture = depth_tex;
                            mfx_temporal.motionTexture = motion_tex;
                            mfx_temporal.outputTexture = out_tex;
                            mfx_temporal.exposureTexture = auto_exp ? nil : exp_r16;
                            mfx_temporal.reactiveMaskTexture = use_reactive ? reactive_tex : nil;
                            mfx_temporal.inputContentWidth = in_w;
                            mfx_temporal.inputContentHeight = in_h;
                            mfx_temporal.jitterOffsetX = (isfinite(jx) ? jx : 0.0f) * env_j_sign_x;
                            mfx_temporal.jitterOffsetY = (isfinite(jy) ? jy : 0.0f) * env_j_sign_y;
                            mfx_temporal.motionVectorScaleX = (isfinite(mvx) ? mvx : 1.0f) * env_mv_sign_x;
                            mfx_temporal.motionVectorScaleY = (isfinite(mvy) ? mvy : 1.0f) * env_mv_sign_y;
                            mfx_temporal.depthReversed = (uflags & 0x8ull) != 0 ? YES : NO;
                            mfx_temporal.preExposure = (isfinite(pre_exp) && pre_exp > 0.0f) ? pre_exp : 1.0f;
                            mfx_temporal.reset = (reset || just_created) ? YES : NO;
                            mfx_temporal.fence = fence;
                            // Encode MetalFX into its own retained command buffer so MetalFX's
                            // internal resources, ANE handoff, and completion handler are isolated
                            // from the title's unretained multi-pass command buffers.
                            id<MTLCommandBuffer> mfx_cb = [queue commandBuffer];
                            [mfx_temporal encodeToCommandBuffer:mfx_cb];
                            [mfx_cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
                                if (done.status == MTLCommandBufferStatusError) {
                                    if (error_word) atomic_fetch_add(error_word, 1);
                                    static _Atomic u64 mfx_err_said;
                                    if (atomic_fetch_add(&mfx_err_said, 1) < 8) {
                                        say_memory("a MetalFX temporal GPU error");
                                        fprintf(stderr, "macbox_metal: MetalFX temporal command buffer failed: code %ld, %s\n",
                                                (long)done.error.code, done.error.localizedDescription.UTF8String ?: "?");
                                    }
                                } else if (gpu_word && done.status == MTLCommandBufferStatusCompleted
                                           && done.GPUEndTime > done.GPUStartTime && (done.GPUEndTime - done.GPUStartTime) < 60.0) {
                                    u64 cb_ns = (u64)((done.GPUEndTime - done.GPUStartTime) * 1e9);
                                    atomic_fetch_add(gpu_word, cb_ns);
                                    if (gprof_sb) {
                                        atomic_fetch_add(&gprof_accum[GPROF_CB_WALL_NS], cb_ns);
                                        atomic_fetch_add(&gprof_accum[GPROF_MFX_WALL_NS], cb_ns);
                                    }
                                    if (st_on) stats_note_gpu_span(done.GPUStartTime, done.GPUEndTime);
                                }
                            }];
                            attach_residency(mfx_cb);
                            [mfx_cb commit];
                            sub_cb_committed = 1;
                            st_extra_cbs++;
                            // Copy / sharpen / RGB9E5-pack MetalFX output into the title's destination texture.
                            id<MTLComputePipelineState> fp = mfx_finish_pipeline(dst_rgb9e5 ? 1 : 0);
                            if (fp) {
                                struct mfx_finish_args fa = { out_w, out_h, use_sharp, 0.0f };
                                COMPUTE
                                [compute setComputePipelineState:fp];
                                RESET_COMPUTE_CACHE();
                                [compute setTexture:out_tex atIndex:0];
                                [compute setTexture:dst_tex atIndex:1];
                                [compute setBytes:&fa length:sizeof(fa) atIndex:0];
                                [compute dispatchThreadgroups:MTLSizeMake((out_w + 7) / 8, (out_h + 7) / 8, 1)
                                        threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                                [compute memoryBarrierWithScope:MTLBarrierScopeTextures];
                                GPROF_TAG(4);
                                compute_dirty = 0;
                                did_mfx = 1;
                            }
                        }
                    }
                }
                // Snapshot exact depth (as R32Float) and motion vectors for live
                // MetalFX Frame Interpolation (`MACBOX_METALFX_FG=1`) before later
                // passes can reuse or clear those transient textures. Keep the largest
                // viewport snapshot per frame so smaller secondary passes don't clobber it.
                if (mfx_fg_enabled && mfx_fg_ok && depth_tex && motion_tex
                    && depth_tex.width == motion_tex.width && depth_tex.height == motion_tex.height
                    && depth_tex.width >= 64 && depth_tex.height >= 64) {
                    NSUInteger sw = depth_tex.width, sh = depth_tex.height;
                    int snap_active = atomic_load_explicit(&fg_snap_valid, memory_order_acquire);
                    if (!snap_active || (u64)sw * (u64)sh >= (u64)fg_snap_w * (u64)fg_snap_h) {
                        if (!cb_retain) cb_retain = [NSMutableArray new];
                        id<MTLTexture> snap_d = mfx_ensure_private_tex(
                            &fg_depth_r32f, &fg_depth_w, &fg_depth_h, &fg_depth_fmt, &fg_depth_usage,
                            sw, sh, MTLPixelFormatR32Float,
                            MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, cb_retain);
                        id<MTLTexture> snap_m = mfx_ensure_private_tex(
                            &fg_motion_snap, &fg_mv_w, &fg_mv_h, &fg_mv_fmt, &fg_mv_usage,
                            sw, sh, motion_tex.pixelFormat, MTLTextureUsageShaderRead, cb_retain);
                        if (snap_d && snap_m) {
                            int d_ok = 0;
                            if (depth_tex.pixelFormat == MTLPixelFormatR32Float) {
                                BLIT
                                [blit copyFromTexture:depth_tex sourceSlice:0 sourceLevel:0
                                         sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(sw, sh, 1)
                                            toTexture:snap_d destinationSlice:0 destinationLevel:0
                                    destinationOrigin:MTLOriginMake(0, 0, 0)];
                                d_ok = 1;
                            } else if ((depth_tex.usage & MTLTextureUsageShaderRead) != 0
                                       && mfx_is_depth_format(depth_tex.pixelFormat)) {
                                id<MTLComputePipelineState> dpso = mfx_depth_r32f_pipeline();
                                if (dpso) {
                                    COMPUTE
                                    if (compute_dirty) [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                                    [compute setComputePipelineState:dpso];
                                    RESET_COMPUTE_CACHE();
                                    [compute setTexture:depth_tex atIndex:0];
                                    [compute setTexture:snap_d atIndex:1];
                                    [compute dispatchThreadgroups:MTLSizeMake((sw + 15) / 16, (sh + 15) / 16, 1)
                                            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                                    compute_dirty = 1;
                                    d_ok = 1;
                                }
                            }
                            if (d_ok) {
                                BLIT
                                [blit copyFromTexture:motion_tex sourceSlice:0 sourceLevel:0
                                         sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(sw, sh, 1)
                                            toTexture:snap_m destinationSlice:0 destinationLevel:0
                                    destinationOrigin:MTLOriginMake(0, 0, 0)];
                                fg_snap_w = sw;
                                fg_snap_h = sh;
                                fg_snap_mv_sx = (isfinite(mvx) ? mvx : 1.0f) * env_mv_sign_x;
                                fg_snap_mv_sy = (isfinite(mvy) ? mvy : 1.0f) * env_mv_sign_y;
                                fg_snap_depth_rev = (uflags & 0x8ull) != 0 ? 1 : 0;
                                fg_snap_reset = reset ? 1 : 0;
                                atomic_store_explicit(&fg_snap_valid, 1, memory_order_release);
                            }
                        }
                    }
                }
                // MetalFX Spatial fallback (when mode == 1 or temporal unavailable/unsupported).
                if (!did_mfx && umode != 2 && [MTLFXSpatialScalerDescriptor supportsDevice:device]) {
                    MTLFXSpatialScalerColorProcessingMode cm = (uflags & 1ull)
                        ? MTLFXSpatialScalerColorProcessingModeHDR
                        : MTLFXSpatialScalerColorProcessingModePerceptual;
                    struct mfx_spatial_key want;
                    memset(&want, 0, sizeof(want));
                    want.color_fmt = color_view.pixelFormat;
                    want.in_w = color_view.width;
                    want.in_h = color_view.height;
                    want.out_w = out_w;
                    want.out_h = out_h;
                    want.mode = cm;
                    if (!mfx_spatial || memcmp(&mfx_spatial_k, &want, sizeof(want)) != 0) {
                        if (mfx_spatial) {
                            if (!cb_retain) cb_retain = [NSMutableArray new];
                            [cb_retain addObject:mfx_spatial];
                            mfx_spatial = nil;
                        }
                        MTLFXSpatialScalerDescriptor *sd = [MTLFXSpatialScalerDescriptor new];
                        sd.colorTextureFormat = want.color_fmt;
                        sd.outputTextureFormat = MTLPixelFormatRGBA16Float;
                        sd.inputWidth = want.in_w;
                        sd.inputHeight = want.in_h;
                        sd.outputWidth = want.out_w;
                        sd.outputHeight = want.out_h;
                        sd.colorProcessingMode = want.mode;
                        mfx_spatial = [sd newSpatialScalerWithDevice:device];
                        if (mfx_spatial) mfx_spatial_k = want;
                    }
                    if (mfx_spatial && (color_view.usage & mfx_spatial.colorTextureUsage) == mfx_spatial.colorTextureUsage) {
                        if (!cb_retain) cb_retain = [NSMutableArray new];
                        id<MTLTexture> out_tex = ensure_mfx_out(out_w, out_h, mfx_spatial.outputTextureUsage, cb_retain);
                        if (out_tex) {
                            FLUSH_PRE_MFX();
                            mfx_spatial.colorTexture = color_view;
                            mfx_spatial.outputTexture = out_tex;
                            mfx_spatial.inputContentWidth = in_w;
                            mfx_spatial.inputContentHeight = in_h;
                            mfx_spatial.fence = fence;
                            id<MTLCommandBuffer> mfx_cb = [queue commandBuffer];
                            [mfx_spatial encodeToCommandBuffer:mfx_cb];
                            [mfx_cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
                                if (done.status == MTLCommandBufferStatusError) {
                                    if (error_word) atomic_fetch_add(error_word, 1);
                                    static _Atomic u64 mfx_sp_err_said;
                                    if (atomic_fetch_add(&mfx_sp_err_said, 1) < 8) {
                                        say_memory("a MetalFX spatial GPU error");
                                        fprintf(stderr, "macbox_metal: MetalFX spatial command buffer failed: code %ld, %s\n",
                                                (long)done.error.code, done.error.localizedDescription.UTF8String ?: "?");
                                    }
                                } else if (gpu_word && done.status == MTLCommandBufferStatusCompleted
                                           && done.GPUEndTime > done.GPUStartTime && (done.GPUEndTime - done.GPUStartTime) < 60.0) {
                                    u64 cb_ns = (u64)((done.GPUEndTime - done.GPUStartTime) * 1e9);
                                    atomic_fetch_add(gpu_word, cb_ns);
                                    if (gprof_sb) {
                                        atomic_fetch_add(&gprof_accum[GPROF_CB_WALL_NS], cb_ns);
                                        atomic_fetch_add(&gprof_accum[GPROF_MFX_WALL_NS], cb_ns);
                                    }
                                    if (st_on) stats_note_gpu_span(done.GPUStartTime, done.GPUEndTime);
                                }
                            }];
                            attach_residency(mfx_cb);
                            [mfx_cb commit];
                            sub_cb_committed = 1;
                            st_extra_cbs++;
                            id<MTLComputePipelineState> fp = mfx_finish_pipeline(dst_rgb9e5 ? 1 : 0);
                            if (fp) {
                                struct mfx_finish_args fa = { out_w, out_h, use_sharp, 0.0f };
                                COMPUTE
                                [compute setComputePipelineState:fp];
                                RESET_COMPUTE_CACHE();
                                [compute setTexture:out_tex atIndex:0];
                                [compute setTexture:dst_tex atIndex:1];
                                [compute setBytes:&fa length:sizeof(fa) atIndex:0];
                                [compute dispatchThreadgroups:MTLSizeMake((out_w + 7) / 8, (out_h + 7) / 8, 1)
                                        threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                                [compute memoryBarrierWithScope:MTLBarrierScopeTextures];
                                GPROF_TAG(4);
                                compute_dirty = 0;
                                did_mfx = 1;
                            }
                        }
                    }
                }
                // Bilinear fallback if MetalFX could not run.
                if (!did_mfx) {
                    id<MTLComputePipelineState> pipeline = spatial_upscale_pipeline(dst_rgb9e5);
                    if (!pipeline) { ok = 0; break; }
                    uint32_t sizes[] = { in_w, in_h, out_w, out_h };
                    COMPUTE
                    if (compute_dirty) [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                    [compute setComputePipelineState:pipeline];
                    RESET_COMPUTE_CACHE();
                    [compute setTexture:color_view atIndex:0];
                    [compute setTexture:dst_tex atIndex:1];
                    [compute setBytes:sizes length:sizeof(sizes) atIndex:0];
                    [compute dispatchThreadgroups:MTLSizeMake((out_w + 7) / 8, (out_h + 7) / 8, 1)
                            threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                    [compute memoryBarrierWithScope:MTLBarrierScopeTextures];
                    GPROF_TAG(4);
                    compute_dirty = 0;
                }
                break;
            }
            case K_METALFX_INTERPOLATE: {
                if (len != 14) { ok = 0; break; }
                id<MTLTexture> color_t = o[1] ? OBJ(o[1]) : nil;
                id<MTLTexture> out_t = o[6] ? OBJ(o[6]) : nil;
                if (!color_t || !out_t) { ok = 0; break; }
                int encoded = 0;
#if MACBOX_HAVE_MFX_FG
                if (@available(macOS 26.0, *)) {
                    u64 fg_flags = o[0];
                    int reset_hist = (fg_flags & 1u) != 0;
                    int depth_rev = ((fg_flags >> 1) & 1u) != 0;
                    int ui_comp = ((fg_flags >> 2) & 1u) != 0;
                    id<MTLTexture> prev_t = o[2] ? OBJ(o[2]) : nil;
                    id<MTLTexture> depth_t = o[3] ? OBJ(o[3]) : nil;
                    id<MTLTexture> motion_t = o[4] ? OBJ(o[4]) : nil;
                    id<MTLTexture> ui_t = o[5] ? OBJ(o[5]) : nil;
                    if (mfx_fg_ok && prev_t && depth_t && motion_t
                        && prev_t.width == color_t.width && prev_t.height == color_t.height
                        && prev_t.pixelFormat == color_t.pixelFormat
                        && motion_t.width == depth_t.width && motion_t.height == depth_t.height
                        && out_t.storageMode == MTLStorageModePrivate) {
                        MTLPixelFormat uifmt = ui_t ? ui_t.pixelFormat : MTLPixelFormatInvalid;
                        id<MTLFXFrameInterpolator> fg = mfx_get_frame_interpolator(
                            color_t.pixelFormat, depth_t.pixelFormat, motion_t.pixelFormat,
                            uifmt, out_t.pixelFormat,
                            depth_t.width, depth_t.height, out_t.width, out_t.height);
                        if (fg
                            && (color_t.usage & fg.colorTextureUsage) == fg.colorTextureUsage
                            && (depth_t.usage & fg.depthTextureUsage) == fg.depthTextureUsage
                            && (motion_t.usage & fg.motionTextureUsage) == fg.motionTextureUsage
                            && (out_t.usage & fg.outputTextureUsage) == fg.outputTextureUsage
                            && (!ui_t || (ui_t.usage & fg.uiTextureUsage) == fg.uiTextureUsage)) {
                            FLUSH_PRE_MFX();
                            fg.colorTexture = color_t;
                            fg.prevColorTexture = prev_t;
                            fg.depthTexture = depth_t;
                            fg.motionTexture = motion_t;
                            if (ui_t) {
                                fg.uiTexture = ui_t;
                                fg.uiTextureComposited = ui_comp ? YES : NO;
                            } else {
                                fg.uiTexture = nil;
                                fg.uiTextureComposited = NO;
                            }
                            fg.outputTexture = out_t;
                            fg.motionVectorScaleX = as_float(o[7] & 0xffffffffu);
                            fg.motionVectorScaleY = as_float(o[7] >> 32);
                            fg.jitterOffsetX = as_float(o[8] & 0xffffffffu);
                            fg.jitterOffsetY = as_float(o[8] >> 32);
                            float dt = as_float(o[9] & 0xffffffffu);
                            float near_p = as_float(o[9] >> 32);
                            float far_p = as_float(o[10] & 0xffffffffu);
                            float fov = as_float(o[10] >> 32);
                            float aspect = as_float(o[11] & 0xffffffffu);
                            fg.deltaTime = dt > 0.0f ? dt : (1.0f / 30.0f);
                            fg.nearPlane = near_p > 0.0f ? near_p : 0.1f;
                            fg.farPlane = far_p > 0.0f ? far_p : 1000.0f;
                            fg.fieldOfView = fov > 0.0f ? fov : 60.0f;
                            fg.aspectRatio = aspect > 0.0f ? aspect : ((float)out_t.width / (float)out_t.height);
                            fg.shouldResetHistory = reset_hist ? YES : NO;
                            fg.depthReversed = depth_rev ? YES : NO;
                            fg.fence = fence;
                            id<MTLCommandBuffer> mfx_cb = [queue commandBuffer];
                            [fg encodeToCommandBuffer:mfx_cb];
                            fg.colorTexture = nil;
                            fg.prevColorTexture = nil;
                            fg.depthTexture = nil;
                            fg.motionTexture = nil;
                            fg.uiTexture = nil;
                            fg.outputTexture = nil;
                            [mfx_cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
                                (void)fg;
                                if (done.status == MTLCommandBufferStatusError) {
                                    if (error_word) atomic_fetch_add(error_word, 1);
                                    static _Atomic u64 fg_err_said;
                                    if (atomic_fetch_add(&fg_err_said, 1) < 8) {
                                        say_memory("a MetalFX frame interpolator GPU error");
                                        fprintf(stderr, "macbox_metal: MetalFX frame interpolator failed: code %ld, %s\n",
                                                (long)done.error.code, done.error.localizedDescription.UTF8String ?: "?");
                                    }
                                } else if (gpu_word && done.status == MTLCommandBufferStatusCompleted
                                           && done.GPUEndTime > done.GPUStartTime && (done.GPUEndTime - done.GPUStartTime) < 60.0) {
                                    u64 cb_ns = (u64)((done.GPUEndTime - done.GPUStartTime) * 1e9);
                                    atomic_fetch_add(gpu_word, cb_ns);
                                    if (gprof_sb) {
                                        atomic_fetch_add(&gprof_accum[GPROF_CB_WALL_NS], cb_ns);
                                        atomic_fetch_add(&gprof_accum[GPROF_MFX_WALL_NS], cb_ns);
                                    }
                                    if (st_on) stats_note_gpu_span(done.GPUStartTime, done.GPUEndTime);
                                }
                            }];
                            attach_residency(mfx_cb);
                            [mfx_cb commit];
                            sub_cb_committed = 1;
                            st_extra_cbs++;
                            encoded = 1;
                        }
                    }
                }
#endif
                if (!encoded) {
                    if (color_t.pixelFormat == out_t.pixelFormat
                        && color_t.width == out_t.width && color_t.height == out_t.height) {
                        BLIT
                        [blit copyFromTexture:color_t sourceSlice:0 sourceLevel:0
                                 sourceOrigin:MTLOriginMake(0, 0, 0)
                                   sourceSize:MTLSizeMake(color_t.width, color_t.height, 1)
                                    toTexture:out_t destinationSlice:0 destinationLevel:0
                            destinationOrigin:MTLOriginMake(0, 0, 0)];
                    } else {
                        ok = 0;
                    }
                }
                break;
            }
            case K_CLEAR_UAV: {
                if (len != 8) { ok = 0; break; }
                u64 mode = o[0];
                __unsafe_unretained id<MTLComputePipelineState> cp = clear_uav_pipeline(mode);
                if (!cp || !o[1]) break;
                st_cuav++;
                struct clear_uav_args ca = {
                    .v = { (uint32_t)o[5], (uint32_t)(o[5] >> 32), (uint32_t)o[6], (uint32_t)(o[6] >> 32) },
                    .x0 = (uint32_t)o[2],
                    .y0 = (uint32_t)(o[2] >> 32),
                    .w = (uint32_t)o[3],
                    .h = (uint32_t)(o[3] >> 32),
                    .slices = (uint32_t)o[4],
                    .channels = (uint32_t)(o[3] >> 32),
                    .z0 = (uint32_t)(o[4] >> 32),
                    ._pad = 0,
                };
                if (mode == 0) {
                    if (!ca.w) break;
                    COMPUTE
                    if (compute_dirty) [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                    [compute setComputePipelineState:cp];
                    RESET_COMPUTE_CACHE();
                    [compute setBuffer:OBJ(o[1]) offset:o[2] atIndex:0];
                    [compute setBytes:&ca length:sizeof(ca) atIndex:1];
                    [compute dispatchThreadgroups:MTLSizeMake((ca.w + 63) / 64, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    GPROF_TAG(4);
                    [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                    compute_dirty = 0;
                } else if (mode <= 10) {
                    if (!ca.w || !ca.h) break;
                    u64 z = (mode >= 4) ? (ca.slices ? ca.slices : 1) : 1;
                    COMPUTE
                    if (compute_dirty) [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                    [compute setComputePipelineState:cp];
                    RESET_COMPUTE_CACHE();
                    [compute setTexture:OBJ(o[1]) atIndex:0];
                    [compute setBytes:&ca length:sizeof(ca) atIndex:0];
                    if (mode <= 3) {
                        [compute dispatchThreadgroups:MTLSizeMake((ca.w + 7) / 8, (ca.h + 7) / 8, 1)
                                threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                    } else {
                        [compute dispatchThreadgroups:MTLSizeMake((ca.w + 7) / 8, (ca.h + 7) / 8, z)
                                threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                    }
                    GPROF_TAG(4);
                    [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                    compute_dirty = 0;
                }
                break;
            }
            case K_EXPAND_RECTS_INDIRECT: {
                if (len < 9 || !render) { ok = 0; break; }
                if (rect_scratch && rect_offs && rect_seen < rect_expands) {
                    u64 rslot = o[0] & 0xffffffffu;
                    if (rslot < 32) cur_vb_set[rslot] = 0;
                    [render setVertexBuffer:rect_scratch
                                     offset:rect_offs[rect_seen++]
                            attributeStride:(o[3] & 0xffffffffu)
                                    atIndex:6 + rslot];
                    rect_expanded_next = 1;
                }
                break;
            }
            case K_RESOLVE: {
                if (len != 7) { ok = 0; break; }
                if (!o[0] || !o[2]) break;
                END_COMPUTE
                END_BLIT
                END_RENDER
                id<MTLTexture> src_t = OBJ(o[0]);
                id<MTLTexture> dst_t = OBJ(o[2]);
                NSUInteger slvl = (NSUInteger)(o[1] & 0xffff), sslc = (NSUInteger)((o[1] >> 16) & 0xffff);
                NSUInteger dlvl = (NSUInteger)(o[3] & 0xffff), dslc = (NSUInteger)((o[3] >> 16) & 0xffff);
                if (slvl >= src_t.mipmapLevelCount || sslc >= src_t.arrayLength
                    || dlvl >= dst_t.mipmapLevelCount || dslc >= dst_t.arrayLength) break;
                NSUInteger sw = src_t.width >> slvl; if (!sw) sw = 1;
                NSUInteger sh = src_t.height >> slvl; if (!sh) sh = 1;
                NSUInteger dw = dst_t.width >> dlvl; if (!dw) dw = 1;
                NSUInteger dh = dst_t.height >> dlvl; if (!dh) dh = 1;
                if (src_t.sampleCount <= 1) {
                    id<MTLTexture> copy_src = src_t;
                    if (src_t.pixelFormat != dst_t.pixelFormat) {
                        if (src_t.usage & MTLTextureUsagePixelFormatView) {
                            id<MTLTexture> v = [src_t newTextureViewWithPixelFormat:dst_t.pixelFormat];
                            if (!v) break;
                            if (!cb_retain) cb_retain = [NSMutableArray new];
                            [cb_retain addObject:v];
                            copy_src = v;
                        } else {
                            break;
                        }
                    }
                    NSUInteger cw = sw < dw ? sw : dw, ch = sh < dh ? sh : dh;
                    BLIT
                    [blit copyFromTexture:copy_src sourceSlice:sslc sourceLevel:slvl
                             sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(cw, ch, 1)
                                toTexture:dst_t destinationSlice:dslc destinationLevel:dlvl
                        destinationOrigin:MTLOriginMake(0, 0, 0)];
                    GPROF_TAG(2);
                    break;
                }
                if (dst_t.sampleCount != 1 || !(src_t.usage & MTLTextureUsageRenderTarget)) break;
                MTLPixelFormat fmt = o[4] ? (MTLPixelFormat)o[4] : src_t.pixelFormat;
                id<MTLTexture> src_v = src_t;
                if (src_t.pixelFormat != fmt && (src_t.usage & MTLTextureUsagePixelFormatView)) {
                    id<MTLTexture> v = [src_t newTextureViewWithPixelFormat:fmt];
                    if (v) {
                        if (!cb_retain) cb_retain = [NSMutableArray new];
                        [cb_retain addObject:v];
                        src_v = v;
                    } else {
                        fmt = src_t.pixelFormat;
                    }
                } else {
                    fmt = src_t.pixelFormat;
                }
                id<MTLTexture> tmp_t = nil;
                id<MTLTexture> blit_src = nil;
                id<MTLTexture> target_dst = dst_t;
                NSUInteger target_lvl = dlvl, target_slc = dslc;
                int direct_ok = ((dst_t.usage & MTLTextureUsageRenderTarget) != 0) && (sw == dw && sh == dh);
                if (direct_ok && dst_t.pixelFormat != fmt) {
                    if (dst_t.usage & MTLTextureUsagePixelFormatView) {
                        id<MTLTexture> v = [dst_t newTextureViewWithPixelFormat:fmt];
                        if (v) {
                            if (!cb_retain) cb_retain = [NSMutableArray new];
                            [cb_retain addObject:v];
                            target_dst = v;
                        } else {
                            direct_ok = 0;
                        }
                    } else {
                        direct_ok = 0;
                    }
                }
                if (!direct_ok) {
                    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                                                  width:sw height:sh mipmapped:NO];
                    td.storageMode = MTLStorageModePrivate;
                    td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead
                        | (dst_t.pixelFormat != fmt ? MTLTextureUsagePixelFormatView : 0);
                    td.hazardTrackingMode = MTLHazardTrackingModeUntracked;
                    tmp_t = [device newTextureWithDescriptor:td];
                    if (!tmp_t) break;
                    blit_src = tmp_t;
                    if (dst_t.pixelFormat != fmt) {
                        id<MTLTexture> v = [tmp_t newTextureViewWithPixelFormat:dst_t.pixelFormat];
                        if (!v) break;
                        blit_src = v;
                    }
                    if (!cb_retain) cb_retain = [NSMutableArray new];
                    [cb_retain addObject:tmp_t];
                    if (blit_src != tmp_t) [cb_retain addObject:blit_src];
                    target_dst = tmp_t;
                    target_lvl = 0;
                    target_slc = 0;
                }
                MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
                if (o[5] & 1) {
                    rpd.depthAttachment.texture = src_v;
                    rpd.depthAttachment.level = slvl;
                    rpd.depthAttachment.slice = sslc;
                    rpd.depthAttachment.loadAction = MTLLoadActionLoad;
                    rpd.depthAttachment.resolveTexture = target_dst;
                    rpd.depthAttachment.resolveLevel = target_lvl;
                    rpd.depthAttachment.resolveSlice = target_slc;
                    rpd.depthAttachment.depthResolveFilter = MTLMultisampleDepthResolveFilterSample0;
                    rpd.depthAttachment.storeAction = MTLStoreActionStoreAndMultisampleResolve;
                } else {
                    rpd.colorAttachments[0].texture = src_v;
                    rpd.colorAttachments[0].level = slvl;
                    rpd.colorAttachments[0].slice = sslc;
                    rpd.colorAttachments[0].loadAction = MTLLoadActionLoad;
                    rpd.colorAttachments[0].resolveTexture = target_dst;
                    rpd.colorAttachments[0].resolveLevel = target_lvl;
                    rpd.colorAttachments[0].resolveSlice = target_slc;
                    rpd.colorAttachments[0].storeAction = MTLStoreActionStoreAndMultisampleResolve;
                }
                if (gprof_sb && gprof_nsamp + 4 <= GPROF_MAX_SAMPLES && gprof_rc < GPROF_MAX_RECS) {
                    rpd.sampleBufferAttachments[0].sampleBuffer = gprof_sb;
                    rpd.sampleBufferAttachments[0].startOfVertexSampleIndex = (NSUInteger)gprof_nsamp;
                    rpd.sampleBufferAttachments[0].endOfVertexSampleIndex = (NSUInteger)(gprof_nsamp + 1);
                    rpd.sampleBufferAttachments[0].startOfFragmentSampleIndex = (NSUInteger)(gprof_nsamp + 2);
                    rpd.sampleBufferAttachments[0].endOfFragmentSampleIndex = (NSUInteger)(gprof_nsamp + 3);
                    gprof_recs[gprof_rc++] = (struct gprof_rec){
                        .kind = 1, .flags = (uint16_t)(o[5] & 1),
                        .s0 = (uint16_t)gprof_nsamp, .s1 = (uint16_t)(gprof_nsamp + 1),
                        .s2 = (uint16_t)(gprof_nsamp + 2), .s3 = (uint16_t)(gprof_nsamp + 3),
                        .rw = (uint16_t)sw, .rh = (uint16_t)sh,
                    };
                    gprof_nsamp += 4;
                }
                id<MTLRenderCommandEncoder> renc = [commands renderCommandEncoderWithDescriptor:rpd];
                if (!renc) { ok = 0; break; }
                [renc waitForFence:fence beforeStages:ALL_RENDER];
                if (rfence_armed) [renc waitForFence:rfence beforeStages:ALL_RENDER];
                [renc updateFence:fence afterStages:ALL_RENDER];
                [renc endEncoding];
                sched_last = 3;
                rfence_armed = 0;
                render_barrier_pending = 0;
                st_renc++;
                cb_encoded = 1;
                if (blit_src) {
                    NSUInteger cw = sw < dw ? sw : dw, ch = sh < dh ? sh : dh;
                    BLIT
                    [blit copyFromTexture:blit_src sourceSlice:0 sourceLevel:0
                             sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(cw, ch, 1)
                                toTexture:dst_t destinationSlice:dslc destinationLevel:dlvl
                        destinationOrigin:MTLOriginMake(0, 0, 0)];
                    GPROF_TAG(2);
                }
                break;
            }
            case K_QUERY: {
                if (len != 6) { ok = 0; break; }
                __unsafe_unretained id<MTLBuffer> vis = occlusion_vis();
                if (!vis || o[1] >= OCCLUSION_SLOTS) break;
                if (o[0] == 0) {
                    if (o[2] & 0x100) ((u64 *)vis.contents)[o[1]] = 0;
                    if (render) [render setVisibilityResultMode:(o[2] & 1) ? MTLVisibilityResultModeBoolean : MTLVisibilityResultModeCounting
                                                         offset:(NSUInteger)(o[1] * 8)];
                } else if (o[0] == 1) {
                    if (render) [render setVisibilityResultMode:MTLVisibilityResultModeDisabled offset:0];
                } else if (o[0] == 2 && o[3]) {
                    BLIT
                    GPROF_TAG(2);
                    [blit copyFromBuffer:vis sourceOffset:(NSUInteger)(o[1] * 8) toBuffer:OBJ(o[3])
                       destinationOffset:(NSUInteger)o[4] size:8];
                }
                break;
            }
            case K_SPARSE_UNMAP:  // done after the commit (sparse_unmap_after)
                if (len != 4) ok = 0;
                break;
            default:
                ok = 0;
            }
            if (!ok) break;
            at += len;
        }
        END_COMPUTE
        END_BLIT
        END_RENDER
        free(clamped_at);
        free(rect_offs);
#undef GPROF_CPIPE
#undef TRACE_DISPATCH
#undef GPROF_TAG
#undef RESET_COMPUTE_CACHE
#undef RESET_RENDER_CACHE
#undef END_COMPUTE
#undef END_BLIT
#undef END_RENDER
#undef FLUSH_PRE_MFX
#undef FLUSH_RESIDENCY
#undef COMPUTE
#undef BLIT
        if (!ok) {
            if (!sub_cb_committed) {
                rfence_armed = saved_rfence_armed;
                render_barrier_pending = saved_render_barrier;
            }
            if (gprof_slot >= 0) atomic_store(&gprof_ring_busy[gprof_slot], 0);
            if (ts_slot >= 0) atomic_store(&ts_ring_busy[ts_slot], 0);
            free(ts_addr);
            free(tr_recs);
            a->bad = at;
            pthread_mutex_unlock(&submit_lock);
            return 0;
        }
        os_unfair_lock_lock(&residency_lock);
        u64 r0 = st_on ? now_ns() : 0;
        if (commit_residency_locked(0)) {
            if (st_on) st_rcom_ns += now_ns() - r0;
            st_rcom++;
        }
        os_unfair_lock_unlock(&residency_lock);
        if (st_on) {
            gstats.cbs += 1 + st_extra_cbs;
            gstats.words += a->words;
            gstats.tlab_bytes += tlab_used;
            gstats.compute_enc += st_cenc;
            gstats.render_enc += st_renc;
            gstats.render_pipelined += st_rpipe;
            gstats.rp_after_compute += st_rp_comp;
            gstats.rp_after_blit += st_rp_blit;
            gstats.rp_after_barrier += st_rp_bar;
            gstats.rp_after_clamp += st_rp_clamp;
            gstats.rp_same_targets += st_rp_same;
            gstats.blit_enc += st_benc;
            gstats.dispatches += st_disp;
            gstats.draws += st_draw;
            gstats.mesh_draws += st_mesh;
            gstats.ind_c_batches += st_icb;
            gstats.ind_c_calls += st_icc;
            gstats.ind_c_u1 += st_icu1;
            gstats.ind_r_batches += st_irb;
            gstats.ind_r_calls += st_irc;
            gstats.barriers_c += st_bc;
            gstats.barriers_c_imp += st_bc_imp;
            gstats.barriers_r += st_br;
            gstats.barriers_c_lean += st_bc_lean;
            gstats.sync_depth += st_sdepth;
            gstats.clear_uav += st_cuav;
            gstats.res_commits += st_rcom;
            gstats.res_commit_ns += st_rcom_ns;
            gstats.enc_cpu_ns += now_ns() - st_enc_t0;
        }
        u64 serial = ++last_serial;
        if (scratch_slot >= 0) scratch_serial[scratch_slot] = serial;
        if (tlab_slot >= 0) tlab_serial[tlab_slot] = serial;
        if (rect_slot >= 0) rect_ring_serial[rect_slot] = serial;
        if (depth_slot >= 0) depth_ring_serial[depth_slot] = serial;
        struct gprof_rec *recs_heap = NULL;
        if (gprof_sb && gprof_rc > 0 && gprof_nsamp > 0) {
            recs_heap = malloc(gprof_rc * sizeof(struct gprof_rec));
            if (recs_heap) memcpy(recs_heap, gprof_recs, gprof_rc * sizeof(struct gprof_rec));
        }
        if (gprof_slot >= 0 && !recs_heap) {
            atomic_store(&gprof_ring_busy[gprof_slot], 0);
            gprof_slot = -1;
            gprof_sb = nil;
        }
        u64 recs_count = recs_heap ? gprof_rc : 0;
        u64 nsamp_cap = recs_heap ? gprof_nsamp : 0;
        double committed = CACurrentMediaTime(), prev_committed = last_commit_at;
        last_commit_at = committed;
        [commands encodeSignalEvent:event value:serial];
        struct trace_rec *tr_done = tr_recs;
        u64 tr_done_n = tr_n;
        tr_recs = NULL;
        [commands addCompletedHandler:^(id<MTLCommandBuffer> done) {
            if (tr_done) {
                if (done.status == MTLCommandBufferStatusCompleted) trace_complete(tr_done, tr_done_n);
                free(tr_done);
            }
            // Keep pooled scratch, TLAB, rect-expand, depth-sync, and transient view objects alive until the GPU finishes.
            (void)scratch;
            (void)tlab;
            (void)rect_scratch;
            (void)depth_scratch;
            (void)cb_retain;
            if (done.status == MTLCommandBufferStatusError && error_word) {
                atomic_fetch_add(error_word, 1);
                report_error(done, serial);
            }
            if (gpu_word && done.status == MTLCommandBufferStatusCompleted
                && done.GPUEndTime > done.GPUStartTime && (done.GPUEndTime - done.GPUStartTime) < 60.0) {
                u64 cb_ns = (u64)((done.GPUEndTime - done.GPUStartTime) * 1e9);
                atomic_fetch_add(gpu_word, cb_ns);
                if (gprof_sb && recs_heap) atomic_fetch_add(&gprof_accum[GPROF_CB_WALL_NS], cb_ns);
                if (st_on) note_gpu_gap(done, "serial", serial, committed, prev_committed);
            }
            if (gprof_sb && recs_heap) {
                if (done.status == MTLCommandBufferStatusCompleted && nsamp_cap > 0) {
                    NSData *resolved = [gprof_sb resolveCounterRange:NSMakeRange(0, (NSUInteger)nsamp_cap)];
                    if (resolved && resolved.length >= nsamp_cap * sizeof(MTLCounterResultTimestamp)) {
                        const MTLCounterResultTimestamp *ts = (const MTLCounterResultTimestamp *)resolved.bytes;
                        u64 loc[GPROF_BUCKETS] = {0};
                        struct gprof_chot lchot[256];
                        struct gprof_rhot lrhot[32];
                        u64 lcn = 0, lrn = 0;
                        for (u64 ri = 0; ri < recs_count; ri++) {
                            struct gprof_rec rec = recs_heap[ri];
                            if (rec.kind == 0) {
                                u64 a0 = ts[rec.s0].timestamp, a1 = ts[rec.s1].timestamp;
                                if (a0 != 0 && a1 != 0 && a0 != MTLCounterErrorValue && a1 != MTLCounterErrorValue
                                    && a0 >= gprof_min_ts && a1 >= a0) {
                                    u64 dt = a1 - a0;
                                    int b = GPROF_COMP_AUX;
                                    if ((rec.flags & 3) == 3) b = GPROF_COMP_MIX;
                                    else if (rec.flags & 1) b = GPROF_COMP_TITLE;
                                    else if (rec.flags & 2) b = GPROF_COMP_CLAMP;
                                    loc[b] += dt;
                                    if (rec.cpipe) {
                                        u64 found = lcn;
                                        for (u64 ci = 0; ci < lcn; ci++) if (lchot[ci].cpipe == rec.cpipe) { found = ci; break; }
                                        if (found < lcn) { lchot[found].ticks += dt; lchot[found].encs++; lchot[found].disp += rec.ndisp; }
                                        else if (lcn < 256) lchot[lcn++] = (struct gprof_chot){ rec.cpipe, dt, 1, rec.ndisp };
                                    }
                                }
                            } else if (rec.kind == 1) {
                                u64 v0 = ts[rec.s0].timestamp, v1 = ts[rec.s1].timestamp;
                                u64 f0 = ts[rec.s2].timestamp, f1 = ts[rec.s3].timestamp;
                                int v_ok = (v0 != 0 && v1 != 0 && v0 != MTLCounterErrorValue && v1 != MTLCounterErrorValue
                                            && v0 >= gprof_min_ts && v1 >= v0);
                                int f_ok = (f0 != 0 && f1 != 0 && f0 != MTLCounterErrorValue && f1 != MTLCounterErrorValue
                                            && f0 >= gprof_min_ts && f1 >= f0);
                                if (v_ok) loc[GPROF_REND_VTX] += (v1 - v0);
                                if (f_ok) loc[GPROF_REND_FRAG] += (f1 - f0);
                                u64 span = 0;
                                if (v_ok && f_ok) {
                                    u64 lo = v0 < f0 ? v0 : f0;
                                    u64 hi = v1 > f1 ? v1 : f1;
                                    if (hi >= lo) span = hi - lo;
                                } else if (v_ok) span = v1 - v0;
                                else if (f_ok) span = f1 - f0;
                                uint16_t d_only = (uint16_t)(rec.flags & 1);
                                loc[d_only ? GPROF_REND_DEPTH : GPROF_REND_COLOR] += span;
                                if (span && rec.rw && rec.rh) {
                                    u64 found = lrn;
                                    for (u64 ri2 = 0; ri2 < lrn; ri2++) {
                                        if (lrhot[ri2].w == rec.rw && lrhot[ri2].h == rec.rh && lrhot[ri2].depth_only == d_only) {
                                            found = ri2; break;
                                        }
                                    }
                                    if (found < lrn) { lrhot[found].ticks += span; lrhot[found].encs++; }
                                    else if (lrn < 32) lrhot[lrn++] = (struct gprof_rhot){ rec.rw, rec.rh, d_only, span, 1 };
                                }
                            } else if (rec.kind == 2) {
                                u64 a0 = ts[rec.s0].timestamp, a1 = ts[rec.s1].timestamp;
                                if (a0 != 0 && a1 != 0 && a0 != MTLCounterErrorValue && a1 != MTLCounterErrorValue
                                    && a0 >= gprof_min_ts && a1 >= a0) {
                                    loc[(rec.flags & 1) ? GPROF_BLIT_SDEPTH : GPROF_BLIT_OTHER] += (a1 - a0);
                                }
                            }
                        }
                        for (int b = 0; b < GPROF_CB_WALL_NS; b++) {
                            if (loc[b]) atomic_fetch_add(&gprof_accum[b], loc[b]);
                        }
                        if (lcn || lrn) {
                            os_unfair_lock_lock(&gprof_hot_lock);
                            for (u64 ci = 0; ci < lcn; ci++) {
                                u64 f2 = gprof_chot_n;
                                for (u64 g = 0; g < gprof_chot_n; g++) if (gprof_chot_tab[g].cpipe == lchot[ci].cpipe) { f2 = g; break; }
                                if (f2 < gprof_chot_n) { gprof_chot_tab[f2].ticks += lchot[ci].ticks; gprof_chot_tab[f2].encs += lchot[ci].encs; gprof_chot_tab[f2].disp += lchot[ci].disp; }
                                else if (gprof_chot_n < 512) gprof_chot_tab[gprof_chot_n++] = lchot[ci];
                            }
                            for (u64 ri2 = 0; ri2 < lrn; ri2++) {
                                u64 f2 = gprof_rhot_n;
                                for (u64 g = 0; g < gprof_rhot_n; g++) {
                                    if (gprof_rhot_tab[g].w == lrhot[ri2].w && gprof_rhot_tab[g].h == lrhot[ri2].h && gprof_rhot_tab[g].depth_only == lrhot[ri2].depth_only) {
                                        f2 = g; break;
                                    }
                                }
                                if (f2 < gprof_rhot_n) { gprof_rhot_tab[f2].ticks += lrhot[ri2].ticks; gprof_rhot_tab[f2].encs += lrhot[ri2].encs; }
                                else if (gprof_rhot_n < 64) gprof_rhot_tab[gprof_rhot_n++] = lrhot[ri2];
                            }
                            os_unfair_lock_unlock(&gprof_hot_lock);
                        }
                    }
                }
                free(recs_heap);
                if (gprof_slot >= 0) atomic_store(&gprof_ring_busy[gprof_slot], 0);
            }
            if (ts_addr) {
                // Each timestamp's GPU time on the host clock, through this
                // command buffer's two (GPU, host) readings; the completion
                // time when a sample is missing. Written before the serial
                // counts as finished, so what the PE side copies then is set.
                MTLTimestamp g1 = 0, c1 = 0;
                const MTLCounterResultTimestamp *res = NULL;
                NSData *resolved = nil;
                u64 nres = ts_n < TS_MAX ? ts_n : TS_MAX;
                if (ts_sb && done.status == MTLCommandBufferStatusCompleted) {
                    resolved = [ts_sb resolveCounterRange:NSMakeRange(0, (NSUInteger)nres)];
                    if (resolved && resolved.length >= nres * sizeof(MTLCounterResultTimestamp))
                        res = (const MTLCounterResultTimestamp *)resolved.bytes;
                    [device sampleTimestamps:&c1 gpuTimestamp:&g1];
                }
                u64 u1 = now_ns();
                for (u64 ti = 0; ti < ts_n; ti++) {
                    u64 v = u1;
                    if (res && ti < nres && g1 > ts_g0 && u1 > ts_u0) {
                        u64 g = res[ti].timestamp;
                        if (g != 0 && g != MTLCounterErrorValue && g >= ts_g0 && g <= g1)
                            v = ts_u0 + (u64)((double)(g - ts_g0) * (double)(u1 - ts_u0) / (double)(g1 - ts_g0));
                    }
                    if (ts_addr[ti]) __atomic_store_n((u64 *)(uintptr_t)ts_addr[ti], v, __ATOMIC_RELEASE);
                }
                free(ts_addr);
                if (ts_slot >= 0) atomic_store(&ts_ring_busy[ts_slot], 0);
            }
            if (!completion_word) return;
            u64 seen = atomic_load(completion_word);
            while (seen < serial && !atomic_compare_exchange_weak(completion_word, &seen, serial)) {}
        }];
        attach_residency(commands);
        [commands commit];
        sparse_unmap_after(serial, sp_unmaps);
        pthread_mutex_unlock(&submit_lock);
        a->serial = serial;
        a->ok = 1;
    }
    return 0;
}

// 8: waits until the GPU has finished serial `serial` or `timeout_ms` passed;
// `done` is the last serial finished.
struct wait_args { u64 serial, timeout_ms, done; };
static NTSTATUS wait_serial(void *p)
{
    struct wait_args *a = p;
    @autoreleasepool {
        [event waitUntilSignaledValue:a->serial timeoutMS:a->timeout_ms];
        a->done = event.signaledValue;
    }
    return 0;
}

// Private texture heap pools: separate long-lived render/depth targets (64 MiB
// heaps) from streamed CPU-fed textures (32 MiB heaps) so transient loading
// textures never pin render-target heaps and empty heaps reclaim cleanly.
static NSMutableArray<id<MTLHeap>> *tex_heaps;
static NSMutableArray<id<MTLHeap>> *rt_heaps;
static NSMutableArray<id<MTLHeap>> *buf_heaps;
static os_unfair_lock tex_heap_lock = OS_UNFAIR_LOCK_INIT;
static os_unfair_lock buf_heap_lock = OS_UNFAIR_LOCK_INIT;
static const NSUInteger TEX_HEAP_BYTES = 32ull << 20;
static const NSUInteger RT_HEAP_BYTES = 64ull << 20;
static const NSUInteger TEX_HEAP_MAX_ALLOC = 64ull << 20;

static void prune_heap_pool_locked(NSMutableArray<id<MTLHeap>> *pool, NSUInteger keep, _Atomic u64 *cnt_p, _Atomic u64 *bytes_p)
{
    if (!pool || pool.count <= keep) return;
    for (NSInteger k = (NSInteger)pool.count - 1; k >= 0 && pool.count > keep; k--) {
        id<MTLHeap> eh = pool[(NSUInteger)k];
        if (eh.usedSize == 0) {
            u64 sz = (u64)eh.allocatedSize;
            atomic_fetch_sub(cnt_p, 1);
            atomic_fetch_sub(bytes_p, sz);
            leave_residency(eh);
            [pool removeObjectAtIndex:(NSUInteger)k];
        }
    }
}

static void prune_empty_tex_heaps(void)
{
    os_unfair_lock_lock(&tex_heap_lock);
    prune_heap_pool_locked(tex_heaps, 2, &res_th_cnt, &res_th_bytes);
    prune_heap_pool_locked(rt_heaps, 1, &res_rh_cnt, &res_rh_bytes);
    os_unfair_lock_unlock(&tex_heap_lock);
    os_unfair_lock_lock(&buf_heap_lock);
    prune_heap_pool_locked(buf_heaps, 1, &res_bh_cnt, &res_bh_bytes);
    os_unfair_lock_unlock(&buf_heap_lock);
}

// Private textures are made on their own (exact size, nothing held by
// half-empty heaps) and staging heaps are 64 MiB. Shared 32 and 64 MiB
// texture heaps held 10.6 GiB for 6.65 GiB in use on a measured run; on
// their own the textures cost what they use, at the same frame rate.
// MACBOX_TIGHT_HEAPS=0 goes back to the shared texture heaps and 256 MiB
// staging heaps; any other value, or none, keeps the default.
static int tight_heaps_for(const char *v)
{
    return !(v && strcmp(v, "0") == 0);
}

static int tight_heaps(void)
{
    static int on = -1;
    if (on < 0) on = tight_heaps_for(getenv("MACBOX_TIGHT_HEAPS"));
    return on;
}

static id<MTLTexture> alloc_private_texture(MTLTextureDescriptor *d)
{
    if (tight_heaps()) return nil;
    MTLSizeAndAlign sa = [device heapTextureSizeAndAlignWithDescriptor:d];
    if (sa.size == 0 || sa.size > TEX_HEAP_MAX_ALLOC) return nil;
    int is_rt = (d.usage & MTLTextureUsageRenderTarget) != 0;
    os_unfair_lock_lock(&tex_heap_lock);
    if (!tex_heaps) tex_heaps = [NSMutableArray new];
    if (!rt_heaps) rt_heaps = [NSMutableArray new];
    NSMutableArray<id<MTLHeap>> *pool = is_rt ? rt_heaps : tex_heaps;
    NSUInteger heap_bytes = is_rt ? RT_HEAP_BYTES : TEX_HEAP_BYTES;
    id<MTLTexture> t = nil;
    NSUInteger count = pool.count;
    // First-fit from oldest heap so long-lived textures pack into early heaps
    // and newer heaps empty out cleanly after loading bursts.
    for (NSUInteger k = 0; k < count; k++) {
        id<MTLHeap> h = pool[k];
        if ([h maxAvailableSizeWithAlignment:sa.align] >= sa.size) {
            t = [h newTextureWithDescriptor:d];
            if (t) break;
        }
    }
    if (!t) {
        prune_heap_pool_locked(pool, is_rt ? 1 : 2, is_rt ? &res_rh_cnt : &res_th_cnt, is_rt ? &res_rh_bytes : &res_th_bytes);
        MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
        hd.type = MTLHeapTypeAutomatic;
        hd.storageMode = MTLStorageModePrivate;
        hd.cpuCacheMode = MTLCPUCacheModeDefaultCache;
        hd.hazardTrackingMode = MTLHazardTrackingModeUntracked;
        hd.size = sa.size > heap_bytes ? sa.size : heap_bytes;
        id<MTLHeap> h = [device newHeapWithDescriptor:hd];
        if (h) {
            make_resident(h);
            if (is_rt) {
                atomic_fetch_add(&res_rh_cnt, 1);
                atomic_fetch_add(&res_rh_bytes, (u64)h.allocatedSize);
            } else {
                atomic_fetch_add(&res_th_cnt, 1);
                atomic_fetch_add(&res_th_bytes, (u64)h.allocatedSize);
            }
            [pool addObject:h];
            t = [h newTextureWithDescriptor:d];
        }
    }
    os_unfair_lock_unlock(&tex_heap_lock);
    return t;
}

// 9: a texture, made resident. `usage` and `storage` are MTLTextureUsage and
// MTLStorageMode values; `resource_id` is its gpuResourceID for heap entries.
// `sparse`: in, 1 asks for a sparse texture (MACBOX_TEX_SPARSE); out, 1 if it is one.
struct texture_args { u64 type, format, width, height, depth, layers, levels, samples, usage, storage, ok, handle, resource_id, place, place_offset, place_limit, place_row, sparse; };

static NTSTATUS make_texture(void *p)
{
    struct texture_args *a = p;
    @autoreleasepool {
        MTLTextureDescriptor *d = [MTLTextureDescriptor new];
        d.textureType = (MTLTextureType)a->type;
        d.pixelFormat = (MTLPixelFormat)a->format;
        d.width = a->width;
        d.height = a->height;
        d.depth = a->depth ? a->depth : 1;
        d.arrayLength = a->layers ? a->layers : 1;
        d.mipmapLevelCount = a->levels ? a->levels : 1;
        d.sampleCount = a->samples ? a->samples : 1;
        d.usage = (MTLTextureUsage)a->usage;
        d.storageMode = (MTLStorageMode)a->storage;
        d.cpuCacheMode = MTLCPUCacheModeDefaultCache;
        d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
        id<MTLTexture> t = nil;
        int pooled = 0, sparse = 0;
        // `place` names a buffer that fills a placement heap (a physical
        // section, `make_buffer` flags & 2): the texture goes in that heap
        // at the buffer's byte `place_offset`, over the title's own memory,
        // when Metal's size fits in `place_limit` bytes there
        // (MACBOX_TARGETS_IN_TITLE). Otherwise nothing is made.
        if (a->place) {
            id<MTLBuffer> b = OBJ(a->place);
            id<MTLHeap> h = b.heap;
            d.storageMode = MTLStorageModeShared;
            if (!h || h.type != MTLHeapTypePlacement) {
                // Any other buffer (title memory wrapped with no copy): a
                // linear texture over it, `place_row` bytes a row unpadded
                // (0: not linear-able: depth, mips, layers, blocks).
                if (!a->place_row) return 0;
                NSUInteger la = [device minimumLinearTextureAlignmentForPixelFormat:d.pixelFormat];
                if (la == 0) return 0;
                u64 row = (a->place_row + la - 1) / la * la;
                if (a->place_offset % la || row * d.height > a->place_limit || a->place_offset + row * d.height > b.length) return 0;
                t = [b newTextureWithDescriptor:d offset:a->place_offset bytesPerRow:row];
                if (!t) return 0;
                a->resource_id = t.gpuResourceID._impl;
                a->handle = hand_out(t);
                a->ok = 1;
                return 0;
            }
            MTLSizeAndAlign sa = [device heapTextureSizeAndAlignWithDescriptor:d];
            u64 off = (u64)b.heapOffset + a->place_offset;
            if (sa.size == 0 || sa.align == 0 || off % sa.align || sa.size > a->place_limit || off + sa.size > h.size) return 0;
            t = [h newTextureWithDescriptor:d offset:off];
            if (!t) return 0;
            a->resource_id = t.gpuResourceID._impl;
            a->handle = hand_out(t);
            a->ok = 1;
            return 0;
        }
        if (a->sparse && a->storage == MTLStorageModePrivate) {
            t = sp_make(d);
            sparse = (t != nil);
        }
        if (!t && a->storage == MTLStorageModePrivate) {
            t = alloc_private_texture(d);
            pooled = (t != nil);
        }
        if (!t) t = [device newTextureWithDescriptor:d];
        if (!t) return 0;
        a->sparse = sparse;
        if (sparse) {
            make_resident_in(t, 1);
        } else if (!pooled) {
            make_resident_in(t, 1);
            atomic_fetch_add(&res_stex_cnt, 1);
            atomic_fetch_add(&res_stex_bytes, (u64)t.allocatedSize);
        }
        a->resource_id = t.gpuResourceID._impl;
        a->handle = hand_out(t);
        a->ok = 1;
    }
    return 0;
}

// 10: a sampler that heaps can hold. Filters, address modes and the compare
// function are MTLSampler* values; LOD clamps are float bits.
struct sampler_args { u64 min, mag, mip, u, v, w, compare, anisotropy, lod_min, lod_max, border, normalized, ok, handle, resource_id; };
static NTSTATUS make_sampler(void *p)
{
    struct sampler_args *a = p;
    @autoreleasepool {
        MTLSamplerDescriptor *d = [MTLSamplerDescriptor new];
        d.minFilter = (MTLSamplerMinMagFilter)a->min;
        d.magFilter = (MTLSamplerMinMagFilter)a->mag;
        d.mipFilter = (MTLSamplerMipFilter)a->mip;
        d.sAddressMode = (MTLSamplerAddressMode)a->u;
        d.tAddressMode = (MTLSamplerAddressMode)a->v;
        d.rAddressMode = (MTLSamplerAddressMode)a->w;
        d.compareFunction = (MTLCompareFunction)a->compare;
        d.maxAnisotropy = a->anisotropy ? a->anisotropy : 1;
        float lod_min, lod_max;
        uint32_t bits = (uint32_t)a->lod_min;
        memcpy(&lod_min, &bits, 4);
        bits = (uint32_t)a->lod_max;
        memcpy(&lod_max, &bits, 4);
        d.lodMinClamp = lod_min;
        d.lodMaxClamp = lod_max;
        d.borderColor = (MTLSamplerBorderColor)a->border;
        d.normalizedCoordinates = a->normalized != 0;
        d.supportArgumentBuffers = YES;
        id<MTLSamplerState> s = [device newSamplerStateWithDescriptor:d];
        if (!s) return 0;
        a->resource_id = s.gpuResourceID._impl;
        a->handle = hand_out(s);
        a->ok = 1;
    }
    return 0;
}

// 11: copies bytes between PE memory and a region of a shared texture on the
// CPU: `write` 1 uploads from `memory`, 0 reads into it. For tests and shots;
// the GPU must not be using the texture.
struct region_args { u64 texture, write, level, slice, x, y, z, width, height, depth, memory, row_bytes, image_bytes, ok; };
static NTSTATUS texture_region(void *p)
{
    struct region_args *a = p;
    @autoreleasepool {
        id<MTLTexture> t = OBJ(a->texture);
        MTLRegion r = MTLRegionMake3D(a->x, a->y, a->z, a->width, a->height, a->depth ? a->depth : 1);
        if (a->write)
            [t replaceRegion:r mipmapLevel:a->level slice:a->slice withBytes:(const void *)(uintptr_t)a->memory
                 bytesPerRow:a->row_bytes bytesPerImage:a->image_bytes];
        else
            [t getBytes:(void *)(uintptr_t)a->memory bytesPerRow:a->row_bytes bytesPerImage:a->image_bytes
                fromRegion:r mipmapLevel:a->level slice:a->slice];
        a->ok = 1;
    }
    return 0;
}

// 14: a view of a texture in another format, type, range of levels and
// slices, or channel order (`swizzle`: MTLTextureSwizzle red, green, blue,
// alpha in bytes 0-3; 0 keeps the identity).
struct view_args { u64 texture, format, type, level, levels, slice, slices, swizzle, ok, handle, resource_id; };
static NTSTATUS make_view(void *p)
{
    struct view_args *a = p;
    @autoreleasepool {
        id<MTLTexture> t = OBJ(a->texture);
        MTLTextureSwizzleChannels s = MTLTextureSwizzleChannelsDefault;
        if (a->swizzle)
            s = MTLTextureSwizzleChannelsMake(a->swizzle & 0xff, a->swizzle >> 8 & 0xff, a->swizzle >> 16 & 0xff, a->swizzle >> 24 & 0xff);
        id<MTLTexture> v = [t newTextureViewWithPixelFormat:(MTLPixelFormat)a->format textureType:(MTLTextureType)a->type
                                                     levels:NSMakeRange(a->level, a->levels)
                                                     slices:NSMakeRange(a->slice, a->slices)
                                                    swizzle:s];
        if (!v) return 0;
        a->resource_id = v.gpuResourceID._impl;
        a->handle = hand_out(v);
        a->ok = 1;
    }
    return 0;
}

// 15: a typed buffer view: a texture buffer of `width` texels of `format`
// over `buffer` from byte `offset` (16-byte aligned), read and written by
// shaders. The converter takes a typed view's heap entry as {address,
// the texture buffer's resource id, length}; it applies no element offset
// of its own, so the view starts where the title's does.
struct buffer_view_args { u64 buffer, offset, width, format, bytes_per_texel, ok, handle, resource_id; };
static NTSTATUS make_buffer_view(void *p)
{
    struct buffer_view_args *a = p;
    @autoreleasepool {
        id<MTLBuffer> b = OBJ(a->buffer);
        MTLTextureUsage usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        switch (a->format) {
        // Non-writable Metal pixel formats (A8, sRGB, packed 16-bit, RGB9E5):
        // requesting ShaderWrite makes newTextureWithDescriptor return nil.
        case 1: case 11: case 31: case 40: case 41: case 42: case 43: case 71: case 81: case 93:
            usage = MTLTextureUsageShaderRead;
            break;
        default:
            break;
        }
        MTLTextureDescriptor *d = [MTLTextureDescriptor textureBufferDescriptorWithPixelFormat:(MTLPixelFormat)a->format
                                                                                         width:a->width
                                                                               resourceOptions:b.resourceOptions
                                                                                         usage:usage];
        id<MTLTexture> t = [b newTextureWithDescriptor:d offset:a->offset bytesPerRow:a->width * a->bytes_per_texel];
        if (!t && (usage & MTLTextureUsageShaderWrite)) {
            d.usage = MTLTextureUsageShaderRead;
            t = [b newTextureWithDescriptor:d offset:a->offset bytesPerRow:a->width * a->bytes_per_texel];
        }
        if (!t) return 0;
        a->resource_id = t.gpuResourceID._impl;
        a->handle = hand_out(t);
        a->ok = 1;
    }
    return 0;
}

// Shared buffer heap pool for PhysicalHeap sections <= 32 MiB (64 KiB aligned),
// keeping the residency set small even when the title allocates many small
// physical-page sections.
static const NSUInteger BUF_HEAP_BYTES_DEFAULT = 256ull << 20;
#define BUF_HEAP_BYTES (tight_heaps() ? (64ull << 20) : BUF_HEAP_BYTES_DEFAULT)
static const NSUInteger BUF_HEAP_MAX_ALLOC = 32ull << 20;

// 16: allocates a shared, untracked Metal buffer of `len` bytes (zeroed unless
// `flags & 1`, for overwrite-only staging/copy buffers) for backing a
// physical-page section or staging chunk, made resident (directly or via its heap).
struct new_buffer_args { u64 len, flags, ok, handle, gpu, cpu; };
static NTSTATUS make_buffer(void *p)
{
    struct new_buffer_args *a = p;
    @autoreleasepool {
        if (a->len == 0) return 0;
        MTLResourceOptions opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        id<MTLBuffer> b = nil;
        int pooled = 0;
        // flags & 2: a placement heap filled by the buffer, so that textures
        // can be placed over the buffer's memory (`make_texture` `place`).
        if (a->flags & 2) {
            MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
            hd.type = MTLHeapTypePlacement;
            hd.storageMode = MTLStorageModeShared;
            hd.cpuCacheMode = MTLCPUCacheModeDefaultCache;
            hd.hazardTrackingMode = MTLHazardTrackingModeUntracked;
            hd.size = a->len;
            id<MTLHeap> h = [device newHeapWithDescriptor:hd];
            id<MTLBuffer> hb = h ? [h newBufferWithLength:a->len options:opts offset:0] : nil;
            if (hb && ((uintptr_t)hb.contents & 0x3fffull) == 0) {
                make_resident(h);
                atomic_fetch_add(&res_sbuf_cnt, 1);
                atomic_fetch_add(&res_sbuf_bytes, (u64)h.size);
                a->handle = hand_out(hb);
                a->gpu = hb.gpuAddress;
                a->cpu = (u64)(uintptr_t)hb.contents;
                a->ok = 1;
                return 0;
            }
        }
        // Suballocate 64 KiB-multiple sections up to 32 MiB from 256 MiB shared
        // heaps; verify 16 KiB page alignment required by mach_vm_remap.
        if (a->len <= BUF_HEAP_MAX_ALLOC && (a->len & 0xffffull) == 0) {
            MTLSizeAndAlign sa = [device heapBufferSizeAndAlignWithLength:a->len options:opts];
            if (sa.size > 0 && sa.size <= BUF_HEAP_BYTES) {
                os_unfair_lock_lock(&buf_heap_lock);
                if (!buf_heaps) buf_heaps = [NSMutableArray new];
                NSUInteger count = buf_heaps.count;
                for (NSUInteger k = 0; k < count; k++) {
                    id<MTLHeap> h = buf_heaps[k];
                    if ([h maxAvailableSizeWithAlignment:sa.align] >= sa.size) {
                        id<MTLBuffer> cand = [h newBufferWithLength:a->len options:opts];
                        if (cand && ((uintptr_t)cand.contents & 0x3fffull) == 0) {
                            b = cand;
                            pooled = 1;
                            break;
                        }
                    }
                }
                if (!b) {
                    prune_heap_pool_locked(buf_heaps, 1, &res_bh_cnt, &res_bh_bytes);
                    MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
                    hd.type = MTLHeapTypeAutomatic;
                    hd.storageMode = MTLStorageModeShared;
                    hd.cpuCacheMode = MTLCPUCacheModeDefaultCache;
                    hd.hazardTrackingMode = MTLHazardTrackingModeUntracked;
                    hd.size = BUF_HEAP_BYTES;
                    id<MTLHeap> h = [device newHeapWithDescriptor:hd];
                    if (h) {
                        make_resident(h);
                        atomic_fetch_add(&res_bh_cnt, 1);
                        atomic_fetch_add(&res_bh_bytes, (u64)h.allocatedSize);
                        [buf_heaps addObject:h];
                        id<MTLBuffer> cand = [h newBufferWithLength:a->len options:opts];
                        if (cand && ((uintptr_t)cand.contents & 0x3fffull) == 0) {
                            b = cand;
                            pooled = 1;
                        }
                    }
                }
                os_unfair_lock_unlock(&buf_heap_lock);
            }
        }
        if (pooled) {
            // Reused heap regions are not guaranteed zeroed by Metal; skip
            // zero-fill when the caller will overwrite all bytes (`flags & 1`).
            if ((a->flags & 1) == 0) {
                memset(b.contents, 0, a->len);
            }
        } else {
            b = [device newBufferWithLength:a->len options:opts];
            if (!b) return 0;
            make_resident(b);
            atomic_fetch_add(&res_sbuf_cnt, 1);
            atomic_fetch_add(&res_sbuf_bytes, (u64)b.allocatedSize);
        }
        a->handle = hand_out(b);
        a->gpu = b.gpuAddress;
        a->cpu = (u64)(uintptr_t)b.contents;
        a->ok = 1;
    }
    return 0;
}

// 17: the pipeline archive's counters; with `flush`, first waits for queued
// registrations and writes the shard if it changed.
struct archive_stats_args { u64 flush, enabled, hits, misses, shards_loaded, shards_written, add_failures, save_failures, rename_failures, offenders, rebuilds, skipped, compiler_jobs, compiles_running, compiles_waiting; };
static NTSTATUS archive_stats(void *p)
{
    struct archive_stats_args *a = p;
    if (a->flush && archive_save_queue) {
        dispatch_sync(archive_save_queue, ^{
            @autoreleasepool {
                save_archive_on_queue();
            }
        });
    }
    a->enabled = archive_write_enabled();
    a->hits = atomic_load(&archive_hits);
    a->misses = atomic_load(&archive_misses);
    a->shards_loaded = atomic_load(&archive_shards_loaded);
    a->shards_written = atomic_load(&archive_shards_written);
    a->add_failures = atomic_load(&archive_add_failures);
    a->save_failures = atomic_load(&archive_save_failures);
    a->rename_failures = atomic_load(&archive_rename_failures);
    a->offenders = atomic_load(&archive_offenders);
    a->rebuilds = atomic_load(&archive_rebuilds);
    a->skipped = atomic_load(&archive_skipped);
    compiler_xpc_sem();
    a->compiler_jobs = atomic_load(&compiler_jobs);
    a->compiles_running = atomic_load(&compiles_running);
    a->compiles_waiting = atomic_load(&compiles_waiting);
    return 0;
}

// 18: what the library's allocations come to (bytes), for the caller's
// memory line: the process's physical footprint, the device's allocated
// size, and each pool's count, allocated bytes and (heaps) bytes in use.
struct memory_stats_args { u64 footprint, device, wrap_cnt, wrap_bytes, th_cnt, th_bytes, th_used, rh_cnt, rh_bytes, rh_used, bh_cnt, bh_bytes, bh_used, stex_cnt, stex_bytes, sbuf_cnt, sbuf_bytes; };
static u64 heap_pool_used_locked(NSArray<id<MTLHeap>> *pool)
{
    u64 used = 0;
    for (id<MTLHeap> h in pool) used += (u64)h.usedSize;
    return used;
}
static NTSTATUS memory_stats(void *p)
{
    struct memory_stats_args *a = p;
    @autoreleasepool {
        task_vm_info_data_t info;
        mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
        if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count) == KERN_SUCCESS)
            a->footprint = info.phys_footprint;
        a->device = device ? (u64)device.currentAllocatedSize : 0;
        a->wrap_cnt = atomic_load(&res_wrap_cnt);
        a->wrap_bytes = atomic_load(&res_wrap_bytes);
        a->stex_cnt = atomic_load(&res_stex_cnt);
        a->stex_bytes = atomic_load(&res_stex_bytes);
        a->sbuf_cnt = atomic_load(&res_sbuf_cnt);
        a->sbuf_bytes = atomic_load(&res_sbuf_bytes);
        os_unfair_lock_lock(&tex_heap_lock);
        a->th_cnt = atomic_load(&res_th_cnt);
        a->th_bytes = atomic_load(&res_th_bytes);
        a->th_used = heap_pool_used_locked(tex_heaps);
        a->rh_cnt = atomic_load(&res_rh_cnt);
        a->rh_bytes = atomic_load(&res_rh_bytes);
        a->rh_used = heap_pool_used_locked(rt_heaps);
        os_unfair_lock_unlock(&tex_heap_lock);
        os_unfair_lock_lock(&buf_heap_lock);
        a->bh_cnt = atomic_load(&res_bh_cnt);
        a->bh_bytes = atomic_load(&res_bh_bytes);
        a->bh_used = heap_pool_used_locked(buf_heaps);
        os_unfair_lock_unlock(&buf_heap_lock);
    }
    return 0;
}

// Ray tracing on Metal's own acceleration structures
// (`MACBOX_METAL_RT_NATIVE=1`; crates/gdk-gpu/src/metal/rt.rs, which says
// what is built from what). Nothing here runs unless the PE side calls it.
//
// A bottom-level structure is built from triangle geometry in buffers of
// ours; a top-level one from an array of
// MTLAccelerationStructureUserIDInstanceDescriptor and the bottom-level
// structures it names. A top-level structure also gets the 64-byte header
// Metal Shader Converter's ray queries read through a view slot
// (IRRaytracingAccelerationStructureGPUHeader: the structure's resource id,
// then the address of one dword an instance, its hit-group contribution),
// with those dwords behind it in the same buffer.
//
// A view slot does not name that header but a header of the structure's
// title address that follows it (`follow`): the build's command buffer
// copies the new header's two words over it right after the build, so every
// dispatch queued before the build still traces the structure before it and
// every one queued after traces the new one, whenever the slot was written.
//
// Structures and headers come and go with the title's scene, so they live in
// the churn set. Builds go to the one queue under the submission lock, in
// the fence's order like every other encoder: a build is in the queue's
// order before every submission made after the call that asked for it.
struct rt_geom {
    u64 vertex_buf, vertex_offset, vertex_stride, vertex_count;
    u64 index_buf, index_offset, index_count;
    u64 index_type; // 0: none, 1: 16-bit, 2: 32-bit
    u64 transform_buf, transform_offset;
    u64 opaque;
};
// 22: whether the device traces rays, and a structure's sizes.
// kind 0: bottom level of `count` geometries at `geoms`; 1: top level of `count` instances.
struct rt_sizes_args { u64 kind, count, geoms, flags, supported, size, build_scratch, refit_scratch, ok; };
// 23: builds a structure. flags: 1 waits for the build, 2 makes it
// refittable, 4 refits `handle` in place (no new structure), 8 prefers a
// fast build over fast traces.
struct rt_build_args {
    u64 kind, count, geoms;
    u64 instances, instances_offset;
    u64 blas, blas_count;   // top level: `blas_count` handles at `blas`
    u64 contributions;      // top level: `count` dwords, or 0
    u64 follow;             // top level: the buffer whose first 16 bytes follow the new header, or 0
    u64 flags;
    u64 handle;             // out (in with flags & 4): the structure
    u64 header, header_gpu; // out, top level: the header buffer and its GPU address
    u64 resource_id;        // out
    u64 size;               // out: the structure's bytes
    u64 ok;
};

static _Atomic u64 rt_built[2], rt_build_errors;

static MTLPrimitiveAccelerationStructureDescriptor *rt_blas_descriptor(const struct rt_geom *geoms, u64 count, u64 flags)
{
    NSMutableArray<MTLAccelerationStructureGeometryDescriptor *> *all = [NSMutableArray arrayWithCapacity:(NSUInteger)count];
    for (u64 i = 0; i < count; i++) {
        const struct rt_geom *g = &geoms[i];
        MTLAccelerationStructureTriangleGeometryDescriptor *d = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
        d.vertexBuffer = OBJ(g->vertex_buf);
        d.vertexBufferOffset = (NSUInteger)g->vertex_offset;
        d.vertexStride = (NSUInteger)(g->vertex_stride ? g->vertex_stride : 12);
        d.vertexFormat = MTLAttributeFormatFloat3;
        if (g->index_buf && g->index_count && g->index_type) {
            d.indexBuffer = OBJ(g->index_buf);
            d.indexBufferOffset = (NSUInteger)g->index_offset;
            d.indexType = g->index_type == 1 ? MTLIndexTypeUInt16 : MTLIndexTypeUInt32;
            d.triangleCount = (NSUInteger)(g->index_count / 3);
        } else {
            d.triangleCount = (NSUInteger)(g->vertex_count / 3);
        }
        if (g->transform_buf) {
            d.transformationMatrixBuffer = OBJ(g->transform_buf);
            d.transformationMatrixBufferOffset = (NSUInteger)g->transform_offset;
        }
        d.opaque = g->opaque ? YES : NO;
        [all addObject:d];
    }
    MTLPrimitiveAccelerationStructureDescriptor *desc = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
    desc.geometryDescriptors = all;
    MTLAccelerationStructureUsage usage = MTLAccelerationStructureUsageNone;
    if (flags & 2) usage |= MTLAccelerationStructureUsageRefit;
    if (flags & 8) usage |= MTLAccelerationStructureUsagePreferFastBuild;
    desc.usage = usage;
    return desc;
}

static MTLInstanceAccelerationStructureDescriptor *rt_tlas_descriptor(const struct rt_build_args *a, u64 count, u64 flags)
{
    MTLInstanceAccelerationStructureDescriptor *desc = [MTLInstanceAccelerationStructureDescriptor descriptor];
    desc.instanceCount = (NSUInteger)count;
    desc.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeUserID;
    if (a) {
        if (a->instances) {
            desc.instanceDescriptorBuffer = OBJ(a->instances);
            desc.instanceDescriptorBufferOffset = (NSUInteger)a->instances_offset;
        }
        const u64 *handles = (const u64 *)(uintptr_t)a->blas;
        NSMutableArray<id<MTLAccelerationStructure>> *blas = [NSMutableArray arrayWithCapacity:(NSUInteger)a->blas_count];
        for (u64 i = 0; handles && i < a->blas_count; i++) [blas addObject:OBJ(handles[i])];
        desc.instancedAccelerationStructures = blas;
    }
    MTLAccelerationStructureUsage usage = MTLAccelerationStructureUsageNone;
    if (flags & 2) usage |= MTLAccelerationStructureUsageRefit;
    if (flags & 8) usage |= MTLAccelerationStructureUsagePreferFastBuild;
    desc.usage = usage;
    return desc;
}

static NTSTATUS rt_sizes(void *p)
{
    struct rt_sizes_args *a = p;
    a->ok = 0;
    a->supported = device && device.supportsRaytracing;
    if (!a->supported) return 0;
    @autoreleasepool {
        MTLAccelerationStructureDescriptor *desc;
        if (a->kind == 0) {
            if (a->count && !a->geoms) return 0;
            desc = rt_blas_descriptor((const struct rt_geom *)(uintptr_t)a->geoms, a->count, a->flags);
        } else {
            desc = rt_tlas_descriptor(NULL, a->count, a->flags);
        }
        MTLAccelerationStructureSizes sizes = [device accelerationStructureSizesWithDescriptor:desc];
        a->size = sizes.accelerationStructureSize;
        a->build_scratch = sizes.buildScratchBufferSize;
        a->refit_scratch = sizes.refitScratchBufferSize;
        a->ok = 1;
    }
    return 0;
}

static NTSTATUS rt_build(void *p)
{
    struct rt_build_args *a = p;
    a->ok = 0;
    if (!device || !queue || !device.supportsRaytracing) return 0;
    @autoreleasepool {
        MTLAccelerationStructureDescriptor *desc;
        if (a->kind == 0) {
            if (!a->count || !a->geoms) return 0;
            desc = rt_blas_descriptor((const struct rt_geom *)(uintptr_t)a->geoms, a->count, a->flags);
        } else {
            desc = rt_tlas_descriptor(a, a->count, a->flags);
        }
        MTLAccelerationStructureSizes sizes = [device accelerationStructureSizesWithDescriptor:desc];
        int refit = (a->flags & 4) && a->handle;
        NSUInteger scratch_len = refit ? sizes.refitScratchBufferSize : sizes.buildScratchBufferSize;
        // A scratch buffer of the build's own: builds of several command
        // buffers may run at once. The command buffer keeps it.
        id<MTLBuffer> scratch = [device newBufferWithLength:MAX(scratch_len, (NSUInteger)256) options:MTLResourceStorageModePrivate];
        if (!scratch) return 0;
        id<MTLAccelerationStructure> as;
        if (refit) {
            as = OBJ(a->handle);
        } else {
            as = [device newAccelerationStructureWithSize:MAX(sizes.accelerationStructureSize, (NSUInteger)256)];
            if (!as) return 0;
            make_resident_in(as, 1);
        }
        id<MTLBuffer> header = nil;
        if (a->kind == 1 && !refit) {
            u64 n = a->contributions ? a->count : 0;
            u64 len = 64 + ((n * 4 + 15) & ~15ull);
            header = [device newBufferWithLength:(NSUInteger)len options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
            if (!header) {
                leave_residency(as);
                return 0;
            }
            u64 *words = header.contents;
            memset(words, 0, (size_t)len);
            words[0] = as.gpuResourceID._impl;
            if (n) {
                memcpy((uint8_t *)header.contents + 64, (const void *)(uintptr_t)a->contributions, (size_t)(n * 4));
                words[1] = header.gpuAddress + 64;
            }
            make_resident_in(header, 1);
            atomic_fetch_add(&res_sbuf_cnt, 1);
            atomic_fetch_add(&res_sbuf_bytes, (u64)header.allocatedSize);
        }
        u64 kind = a->kind ? 1 : 0;
        pthread_mutex_lock(&submit_lock);
        os_unfair_lock_lock(&residency_lock);
        commit_residency_locked(0);
        os_unfair_lock_unlock(&residency_lock);
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLAccelerationStructureCommandEncoder> enc = [cb accelerationStructureCommandEncoder];
        // After everything encoded before it (the geometry may be written
        // by the GPU), and before everything after.
        [enc waitForFence:fence];
        if (rfence_armed) [enc waitForFence:rfence];
        if (refit)
            [enc refitAccelerationStructure:as descriptor:desc destination:nil scratchBuffer:scratch scratchBufferOffset:0];
        else
            [enc buildAccelerationStructure:as descriptor:desc scratchBuffer:scratch scratchBufferOffset:0];
        [enc updateFence:fence];
        [enc endEncoding];
        if (header && a->follow) {
            id<MTLBlitCommandEncoder> follow = [cb blitCommandEncoder];
            [follow waitForFence:fence];
            [follow copyFromBuffer:header sourceOffset:0 toBuffer:OBJ(a->follow) destinationOffset:0 size:16];
            [follow updateFence:fence];
            [follow endEncoding];
        }
        [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
            if (done.status == MTLCommandBufferStatusError) {
                atomic_fetch_add(&rt_build_errors, 1);
                if (error_word) atomic_fetch_add(error_word, 1);
                fprintf(stderr, "macbox_metal: acceleration structure build failed (%s level): %s\n", kind ? "top" : "bottom",
                        done.error.localizedDescription.UTF8String ?: "?");
            }
        }];
        attach_residency(cb);
        [cb commit];
        pthread_mutex_unlock(&submit_lock);
        atomic_fetch_add(&rt_built[kind], 1);
        if (a->flags & 1) {
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError) {
                if (!refit) leave_residency(as);
                if (header) leave_residency(header);
                return 0;
            }
        }
        if (!refit) a->handle = hand_out(as);
        if (header) {
            a->header = hand_out(header);
            a->header_gpu = header.gpuAddress;
        }
        a->resource_id = as.gpuResourceID._impl;
        a->size = (u64)as.allocatedSize;
        a->ok = 1;
    }
    return 0;
}

/* BCPack decoding in a native arm64 helper (MACBOX_BCPACK_HELPER=1, gdk-hle's
   dstorage; crates/gdk-formats/src/bin/bcpack-helper.rs). Under Rosetta the
   decoder runs at about a third of its native speed. Each DirectStorage
   worker thread that asks gets a helper process of its own and BCP_SIZE
   bytes of memory shared with it: the worker copies the packed bytes in,
   `bcpack` (op 1) has the helper decode them in place, and the worker copies
   the blocks out. Any failure (no helper named in MACBOX_BCPACK_HELPER_PATH, it
   would not start, it died, it took over BCP_TIMEOUT_MS, it found the
   stream corrupt) answers status 2 or 1, and the worker decodes in its own
   process as before; a thread whose helper failed does not start another. */
#define BCP_SIZE ((u64)64 << 20)
#define BCP_TIMEOUT_MS 30000
struct bcpack_args {
    u64 op;                                  /* in: 0 open this thread's helper, 1 decode */
    u64 bc, src_len, dst_at, dst_len;        /* in (op 1): BC number, packed bytes at 0, blocks at dst_at */
    u64 base, size;                          /* out (op 0): the shared memory, 0 without a helper */
    u64 status;                              /* out: 0 done, 1 the helper refused the stream, 2 no helper */
};
static __thread pid_t bcp_pid;
static __thread int bcp_socket = -1;
static __thread void *bcp_base;
static __thread int bcp_failed;
static _Atomic unsigned bcp_started, bcp_lost, bcp_names;

static void bcp_give_up(const char *why)
{
    if (bcp_socket >= 0) close(bcp_socket);
    bcp_socket = -1;
    if (bcp_pid > 0) {
        kill(bcp_pid, SIGKILL);
        waitpid(bcp_pid, NULL, WNOHANG);
    }
    bcp_pid = 0;
    if (bcp_base) munmap(bcp_base, BCP_SIZE);
    bcp_base = NULL;
    bcp_failed = 1;
    if (atomic_fetch_add(&bcp_lost, 1) < 8)
        fprintf(stderr, "macbox_metal: bcpack helper given up (%s); this worker decodes in-process\n", why);
}

static int bcp_start(void)
{
    const char *helper = getenv("MACBOX_BCPACK_HELPER_PATH");
    if (!helper || !*helper) return 0;
    char name[32];
    snprintf(name, sizeof name, "/mbx-bcp.%d.%u", (int)getpid(), atomic_fetch_add(&bcp_names, 1));
    int shm = shm_open(name, O_CREAT | O_EXCL | O_RDWR, 0600);
    if (shm < 0) {
        bcp_give_up("shm_open failed");
        return 0;
    }
    shm_unlink(name);
    int sv[2] = {-1, -1};
    void *base = MAP_FAILED;
    if (ftruncate(shm, (off_t)BCP_SIZE) == 0) base = mmap(NULL, BCP_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, shm, 0);
    if (base == MAP_FAILED || socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) {
        if (base != MAP_FAILED) munmap(base, BCP_SIZE);
        close(shm);
        bcp_give_up("no shared memory or socket");
        return 0;
    }
    int one = 1;
    setsockopt(sv[0], SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one);
    fcntl(sv[0], F_SETFD, FD_CLOEXEC);
    // Above 4, so the dup2s below cannot clobber one another.
    int mem_fd = fcntl(shm, F_DUPFD_CLOEXEC, 10), sock_fd = fcntl(sv[1], F_DUPFD_CLOEXEC, 10);
    close(shm);
    close(sv[1]);
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_adddup2(&fa, mem_fd, 3);
    posix_spawn_file_actions_adddup2(&fa, sock_fd, 4);
    posix_spawn_file_actions_addinherit_np(&fa, 2);
    posix_spawnattr_t at;
    posix_spawnattr_init(&at);
    // Only fds 2-4, and the arm64 slice of the helper even from under Rosetta.
    posix_spawnattr_setflags(&at, POSIX_SPAWN_CLOEXEC_DEFAULT);
    cpu_type_t arm = CPU_TYPE_ARM64;
    size_t got = 0;
    posix_spawnattr_setbinpref_np(&at, 1, &arm, &got);
    // The title's own level, not above it (MACBOX_BCPACK_QOS=utility|initiated):
    // at utility macOS keeps the helper on the efficiency cores, at half speed.
    const char *qos = getenv("MACBOX_BCPACK_QOS");
    qos_class_t cls = QOS_CLASS_DEFAULT;
    if (qos && !strcmp(qos, "utility")) cls = QOS_CLASS_UTILITY;
    if (qos && !strcmp(qos, "initiated")) cls = QOS_CLASS_USER_INITIATED;
    posix_spawnattr_set_qos_class_np(&at, cls);
    char size[24];
    snprintf(size, sizeof size, "%llu", (unsigned long long)BCP_SIZE);
    char *argv[] = {(char *)helper, size, NULL};
    char *envp[] = {NULL};
    pid_t pid = 0;
    int err = posix_spawn(&pid, helper, &fa, &at, argv, envp);
    posix_spawn_file_actions_destroy(&fa);
    posix_spawnattr_destroy(&at);
    close(mem_fd);
    close(sock_fd);
    bcp_socket = sv[0];
    bcp_base = base;
    if (err != 0) {
        char why[96];
        snprintf(why, sizeof why, "%s did not start: %s", helper, strerror(err));
        bcp_give_up(why);
        return 0;
    }
    bcp_pid = pid;
    if (atomic_fetch_add(&bcp_started, 1) < 16)
        fprintf(stderr, "macbox_metal: bcpack helper %d started for a worker (%s)\n", (int)pid, helper);
    return 1;
}

// All of `len` bytes of `buf` through the helper's socket; 0 on its end,
// an error or the timeout.
static int bcp_io(void *buf, size_t len, int out)
{
    char *p = buf;
    while (len) {
        struct pollfd pf = {.fd = bcp_socket, .events = out ? POLLOUT : POLLIN};
        int r = poll(&pf, 1, BCP_TIMEOUT_MS);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return 0;
        ssize_t n = out ? write(bcp_socket, p, len) : read(bcp_socket, p, len);
        if (n < 0 && (errno == EINTR || errno == EAGAIN)) continue;
        if (n <= 0) return 0;
        p += n;
        len -= (size_t)n;
    }
    return 1;
}

static NTSTATUS bcpack(void *p)
{
    struct bcpack_args *a = p;
    a->status = 2;
    if (bcp_socket < 0 && (bcp_failed || !bcp_start())) {
        a->base = 0;
        a->size = 0;
        return 0;
    }
    if (a->op == 0) {
        a->base = (u64)(uintptr_t)bcp_base;
        a->size = BCP_SIZE;
        a->status = 0;
        return 0;
    }
    u64 head[4] = {a->bc, a->src_len, a->dst_at, a->dst_len};
    u64 answer = 2;
    if (!bcp_io(head, sizeof head, 1) || !bcp_io(&answer, sizeof answer, 0)) {
        bcp_give_up("it ended or did not answer");
        return 0;
    }
    a->status = answer == 0 ? 0 : 1;
    return 0;
}

__attribute__((visibility("default"))) const void *__wine_unix_call_funcs[] = {
    init,
    nop,
    make_layer,
    present,
    wrap,
    release_handle,
    make_pipeline,
    submit,
    wait_serial,
    make_texture,
    make_sampler,
    texture_region,
    make_graphics,
    make_depth,
    make_view,
    make_buffer_view,
    make_buffer,
    archive_stats,
    memory_stats,
    host_clock,
    sparse_stats,
    thread_qos,
    rt_sizes,
    rt_build,
    mac_input,
    bcpack,
};
OBJC
codesign -s - -f "$so_tmp" 2>/dev/null

"$cc" -O2 -shared -o "$dll_tmp" -x c - <<'C'
/* The PE side of the Metal bridge: nothing but a module for Wine to bind
   macbox_metal.so to. MacBox finds the library's calls through ntdll. */
#include <windows.h>
BOOL WINAPI DllMain(HINSTANCE instance, DWORD reason, LPVOID reserved)
{
    (void)instance; (void)reason; (void)reserved;
    return TRUE;
}
C
# Wine treats a PE file as builtin when "Wine builtin DLL" and a NUL are at
# offset 0x40 (server/mapping.c). That is in the DOS stub, before the PE
# header (its offset is the 32-bit word at 0x3c), which must start at 0x60
# or later for the 32 bytes to fit.
pe=$(od -An -t u4 -j 60 -N 4 "$dll_tmp" | tr -d ' ')
[ "$pe" -ge 96 ] || { echo "$dll: PE header at $pe, inside the builtin mark" >&2; exit 1; }
{ printf 'Wine builtin DLL'; head -c 16 /dev/zero; } | dd of="$dll_tmp" bs=1 seek=64 conv=notrunc 2>/dev/null
nm -gU "$so_tmp" | grep -q ___wine_unix_call_funcs || { echo "$so: no __wine_unix_call_funcs" >&2; exit 1; }
mv -f "$so_tmp" "$so"
mv -f "$dll_tmp" "$dll"
