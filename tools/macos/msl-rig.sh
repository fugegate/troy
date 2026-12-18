#!/bin/sh
# Exactness and timing rig for the native MSL backend (gdk-shader
# `emit::bitcode::msl`): builds the harness below and runs it.
#   tools/macos/msl-rig.sh [-g GX GY] [-n RUNS] <stem>...
# Each <stem>.dxil, <stem>.metal and <stem>.plan come from gdk-shader's
# `writes_the_exactness_rig_inputs` test (MACBOX_MSL_RIG_DIR, _OUT). The
# harness runs the DXIL way (Apple's converter, configured as
# metal-bridge.sh configures it) and the MSL way on the same made-up inputs,
# compares every buffer and writable texture bit for bit, then times both.
# GPU work: run it under the coordinator's GPU lock. The source is kept here
# because the asset policy allows shell scripts but not Objective-C files.
# x86_64: the converter the game loads has no arm64 slice (Rosetta runs it).
set -e
: "${MACBOX_MSC_LIB:=$HOME/Library/Caches/macbox-gdk/target/wine-cx/lib/external/D3DMetal.framework/Versions/A/Resources/libmetalirconverter.dylib}"
export MACBOX_MSC_LIB
bin="${TMPDIR:-/tmp}/macbox-msl-rig"
clang -arch x86_64 -fobjc-arc -O1 -w -x objective-c - -framework Foundation -framework Metal -o "$bin" <<'OBJC'
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dlfcn.h>
#import <objc/runtime.h>
#include <stdlib.h>

typedef struct IRCompiler IRCompiler;
typedef struct IRObject IRObject;
typedef struct IRError IRError;
typedef struct IRMetalLibBinary IRMetalLibBinary;
typedef struct IRShaderReflection IRShaderReflection;
static struct {
    IRCompiler *(*CompilerCreate)(void);
    IRObject *(*ObjectCreateFromDXIL)(const uint8_t *, size_t, int);
    IRObject *(*CompileAndLink)(IRCompiler *, const char *, const IRObject *, IRError **);
    int (*ObjectStage)(const IRObject *);
    IRMetalLibBinary *(*LibCreate)(void);
    bool (*ObjectLib)(const IRObject *, int, IRMetalLibBinary *);
    size_t (*LibSize)(const IRMetalLibBinary *);
    size_t (*LibBytes)(const IRMetalLibBinary *, uint8_t *);
    IRShaderReflection *(*ReflCreate)(void);
    bool (*ObjectRefl)(const IRObject *, int, IRShaderReflection *);
    const char *(*ReflEntry)(const IRShaderReflection *);
    uint32_t (*ErrorCode)(const IRError *);
    void (*CompatibilityFlags)(IRCompiler *, uint64_t);
    void (*MinimumFamily)(IRCompiler *, int);
    void (*GloballyCoherent)(IRCompiler *, bool);
    void (*FP64Emulation)(IRCompiler *, bool);
    void (*FloatToUnorm)(IRCompiler *, bool);
    void (*PayloadReadWA)(IRCompiler *, bool);
    void (*ShaderDetection)(IRCompiler *, bool);
} ir;

static id<MTLDevice> dev;
static int family;

static int load_converter(void)
{
    const char *path = getenv("MACBOX_MSC_LIB");
    void *h = path ? dlopen(path, RTLD_NOW | RTLD_LOCAL) : NULL;
    if (!h) { fprintf(stderr, "dlopen %s: %s\n", path ? path : "(MACBOX_MSC_LIB unset)", dlerror()); return 0; }
#define SYM(f, n) *(void **)&ir.f = dlsym(h, n);
    SYM(CompilerCreate, "IRCompilerCreate") SYM(ObjectCreateFromDXIL, "IRObjectCreateFromDXIL")
    SYM(CompileAndLink, "IRCompilerAllocCompileAndLink") SYM(ObjectStage, "IRObjectGetMetalIRShaderStage")
    SYM(LibCreate, "IRMetalLibBinaryCreate") SYM(ObjectLib, "IRObjectGetMetalLibBinary")
    SYM(LibSize, "IRMetalLibGetBytecodeSize") SYM(LibBytes, "IRMetalLibGetBytecode")
    SYM(ReflCreate, "IRShaderReflectionCreate") SYM(ObjectRefl, "IRObjectGetReflection")
    SYM(ReflEntry, "IRShaderReflectionGetEntryPointFunctionName") SYM(ErrorCode, "IRErrorGetCode")
    SYM(CompatibilityFlags, "IRCompilerSetCompatibilityFlags") SYM(MinimumFamily, "IRCompilerSetMinimumGPUFamily")
    SYM(GloballyCoherent, "_Z33IRCompilerSupportGloballyCoherentP10IRCompilerb")
    SYM(FP64Emulation, "_Z29IRCompilerEnableFP64EmulationP10IRCompilerb")
    SYM(FloatToUnorm, "_Z27IRCompilerPatchFloatToUnormP10IRCompilerb")
    SYM(PayloadReadWA, "_Z32IRCompilerEnableGOSPayloadReadWAP10IRCompilerb")
    SYM(ShaderDetection, "_Z31IRCompilerEnableShaderDetectionP10IRCompilerb")
#undef SYM
    return ir.CompilerCreate != NULL;
}

// The bridge's ir_compat_flags() with its defaults (no MACBOX_METAL_* overrides).
static uint64_t compat_flags(void)
{
    const char *v = getenv("MACBOX_METAL_IR_FLAGS");
    if (v && v[0]) return strtoull(v, NULL, 0);
    uint64_t f = 1 | 2 | 4 | 16 | 0x80 | 0x600;
    if (family < 1010) f |= 8 | 32;
    if (family < 1008) f |= 0x100;
    if (family < 1008) f &= ~(uint64_t)0x100;
    return f;
}

static id<MTLFunction> convert(NSData *dxil, double *ms)
{
    NSDate *t = [NSDate date];
    IRCompiler *c = ir.CompilerCreate();
    if (ir.CompatibilityFlags) ir.CompatibilityFlags(c, compat_flags());
    if (ir.MinimumFamily) ir.MinimumFamily(c, family);
    if (ir.GloballyCoherent) ir.GloballyCoherent(c, 1);
    if (ir.FP64Emulation) ir.FP64Emulation(c, 1);
    if (ir.FloatToUnorm) ir.FloatToUnorm(c, 1);
    if (ir.PayloadReadWA) ir.PayloadReadWA(c, 1);
    if (ir.ShaderDetection) ir.ShaderDetection(c, family >= 1008);
    IRObject *in = ir.ObjectCreateFromDXIL(dxil.bytes, dxil.length, 0);
    IRError *e = NULL;
    IRObject *out = in ? ir.CompileAndLink(c, NULL, in, &e) : NULL;
    if (!out) { fprintf(stderr, "converter refused it (%u)\n", e ? ir.ErrorCode(e) : 0); return nil; }
    int stage = ir.ObjectStage(out);
    IRMetalLibBinary *lib = ir.LibCreate();
    ir.ObjectLib(out, stage, lib);
    NSMutableData *bytes = [NSMutableData dataWithLength:ir.LibSize(lib)];
    ir.LibBytes(lib, bytes.mutableBytes);
    IRShaderReflection *r = ir.ReflCreate();
    NSString *entry = @"main";
    if (ir.ObjectRefl(out, stage, r) && ir.ReflEntry(r)) entry = @(ir.ReflEntry(r));
    // RIG_DUMP=<file>: the converter's metallib, to read.
    const char *dump = getenv("RIG_DUMP");
    if (dump) [bytes writeToFile:@(dump) atomically:NO];
    NSError *err = nil;
    dispatch_data_t d = dispatch_data_create(bytes.bytes, bytes.length, NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    id<MTLLibrary> l = [dev newLibraryWithData:d error:&err];
    *ms = -[t timeIntervalSinceNow] * 1000;
    if (!l) { fprintf(stderr, "newLibraryWithData: %s\n", err.localizedDescription.UTF8String); return nil; }
    return [l newFunctionWithName:entry];
}

static id<MTLFunction> compile_msl(NSString *src, double *ms)
{
    NSDate *t = [NSDate date];
    MTLCompileOptions *o = [MTLCompileOptions new];
    // MSL_MATH=safe|relaxed|fast, MSL_FUNCS=precise|fast: to compare.
    const char *mm = getenv("MSL_MATH"), *mf = getenv("MSL_FUNCS");
    o.mathMode = mm && !strcmp(mm, "fast") ? MTLMathModeFast : mm && !strcmp(mm, "relaxed") ? MTLMathModeRelaxed : MTLMathModeSafe;
    o.mathFloatingPointFunctions = mf && !strcmp(mf, "fast") ? MTLMathFloatingPointFunctionsFast : MTLMathFloatingPointFunctionsPrecise;
    o.languageVersion = MTLLanguageVersion3_2;
    NSError *e = nil;
    id<MTLLibrary> l = [dev newLibraryWithSource:src options:o error:&e];
    *ms = -[t timeIntervalSinceNow] * 1000;
    if (!l) { fprintf(stderr, "MSL: %s\n", e.localizedDescription.UTF8String); return nil; }
    return [l newFunctionWithName:@"macbox_main"];
}

// ---- made-up inputs ----

static uint64_t rng_state = 0x9E3779B97F4A7C15ull;
static uint32_t rnd(void)
{
    rng_state ^= rng_state << 13; rng_state ^= rng_state >> 7; rng_state ^= rng_state << 17;
    return (uint32_t)(rng_state >> 16);
}
static float rndf(void) { return (rnd() & 0xFFFFFF) / 16777216.0f; }

typedef struct { uint64_t gpu, view, meta; } Entry;

@interface Res : NSObject
@property id<MTLBuffer> buf;     // a buffer, or a texture's initial texels
@property id<MTLTexture> tex;
@property BOOL writable;
@property NSString *name;
@end
@implementation Res
@end

static NSMutableArray<Res *> *resources;

static id<MTLBuffer> random_buffer(NSUInteger bytes, int ints)
{
    id<MTLBuffer> b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    uint32_t *w = b.contents;
    for (NSUInteger i = 0; i < bytes / 4; i++) {
        float f = rndf();
        w[i] = ints ? (rnd() & 15) : *(uint32_t *)&f;
    }
    return b;
}

static Res *make_texture(int kind, int uav, int comp)
{
    MTLTextureDescriptor *d = [MTLTextureDescriptor new];
    int integer = comp == 4 || comp == 5;
    d.pixelFormat = uav ? (integer ? MTLPixelFormatR32Uint : MTLPixelFormatRGBA32Float)
                        : (integer ? MTLPixelFormatRGBA32Uint : MTLPixelFormatRGBA16Float);
    d.usage = MTLTextureUsageShaderRead | (uav ? MTLTextureUsageShaderWrite | (integer ? MTLTextureUsageShaderAtomic : 0) : 0);
    d.storageMode = MTLStorageModeShared;
    NSUInteger w = 256, h = 256, depth = 1, layers = 1;
    switch (kind) {
    case 1: d.textureType = MTLTextureType1D; h = 1; break;
    case 2: d.textureType = MTLTextureType2D; break;
    case 4: d.textureType = MTLTextureType3D; w = h = depth = 32; break;
    case 5: d.textureType = MTLTextureTypeCube; w = h = 64; break;
    case 7: d.textureType = MTLTextureType2DArray; w = h = 128; layers = 4; break;
    default: return nil;
    }
    if (uav && kind == 2) { w = 512; h = 512; }
    d.width = w; d.height = h; d.depth = depth; d.arrayLength = layers;
    if (!uav && kind != 1) d.mipmapLevelCount = (NSUInteger)floor(log2((double)MAX(w, h))) + 1;
    if (integer && uav) d.mipmapLevelCount = 1;
    id<MTLTexture> t = [dev newTextureWithDescriptor:d];
    Res *r = [Res new];
    r.tex = t;
    r.writable = uav;
    NSUInteger slices = (kind == 5 ? 6 : layers);
    for (NSUInteger level = 0; level < t.mipmapLevelCount; level++) {
        NSUInteger lw = MAX(w >> level, 1u), lh = MAX(h >> level, 1u), ld = MAX(depth >> level, 1u);
        NSUInteger bpp = uav ? (integer ? 4 : 16) : (integer ? 16 : 8);
        NSUInteger bytes = lw * lh * ld * bpp;
        NSMutableData *px = [NSMutableData dataWithLength:bytes];
        uint16_t *h16 = px.mutableBytes;
        uint32_t *w32 = px.mutableBytes;
        for (NSUInteger i = 0; i < bytes / (bpp == 8 ? 2 : 4); i++) {
            if (bpp == 8) { __fp16 v = (__fp16)rndf(); h16[i] = *(uint16_t *)&v; }
            else if (integer) w32[i] = rnd() & 255;
            else { float v = rndf(); w32[i] = *(uint32_t *)&v; }
        }
        for (NSUInteger s = 0; s < slices; s++)
            [t replaceRegion:MTLRegionMake3D(0, 0, 0, lw, lh, ld) mipmapLevel:level slice:s withBytes:px.bytes
                 bytesPerRow:lw * bpp bytesPerImage:lw * lh * bpp];
    }
    return r;
}

static id<MTLSamplerState> make_sampler(int cmp)
{
    MTLSamplerDescriptor *s = [MTLSamplerDescriptor new];
    s.minFilter = s.magFilter = MTLSamplerMinMagFilterLinear;
    s.mipFilter = MTLSamplerMipFilterLinear;
    s.sAddressMode = s.tAddressMode = s.rAddressMode = MTLSamplerAddressModeClampToEdge;
    s.supportArgumentBuffers = YES;
    if (cmp) s.compareFunction = MTLCompareFunctionLessEqual;
    return [dev newSamplerStateWithDescriptor:s];
}

// The program's inputs, built from its plan; writable ones are restored
// from their initial copies before each run.
typedef struct {
    id<MTLBuffer> heap, sheap, root;
    NSMutableArray *keep;
    NSUInteger threads[3];
} Bound;

static NSMutableArray<NSData *> *initial;

static BOOL bind_plan(NSString *plan, Bound *b)
{
    resources = [NSMutableArray array];
    b->keep = [NSMutableArray array];
    rng_state = 0x9E3779B97F4A7C15ull;
    b->heap = [dev newBufferWithLength:24 * 4096 options:MTLResourceStorageModeShared];
    b->sheap = [dev newBufferWithLength:24 * 2048 options:MTLResourceStorageModeShared];
    b->root = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    memset(b->root.contents, 0, 4096);
    Entry *heap = b->heap.contents, *sheap = b->sheap.contents;
    id<MTLSamplerState> lin = make_sampler(0), cmp = make_sampler(1);
    [b->keep addObjectsFromArray:@[ lin, cmp ]];
    for (NSString *line in [plan componentsSeparatedByString:@"\n"]) {
        NSArray<NSString *> *f = [line componentsSeparatedByString:@" "];
        if (f.count == 0 || f[0].length == 0) continue;
        NSString *k = f[0];
        if ([k isEqual:@"unknown"]) { fprintf(stderr, "a heap index depends on memory: skipped\n"); return NO; }
        if ([k isEqual:@"threads"]) for (int i = 0; i < 3; i++) b->threads[i] = f[1 + i].integerValue;
        else if ([k isEqual:@"view"]) {
            // Root views: the host's tables and title root views alike, small values.
            id<MTLBuffer> v = random_buffer(1 << 18, 1);
            Res *r = [Res new]; r.buf = v; r.writable = f[2].intValue == 1; r.name = line;
            [resources addObject:r];
            uint64_t a = v.gpuAddress;
            memcpy((uint8_t *)b->root.contents + f[1].integerValue, &a, 8);
        } else if ([k isEqual:@"samplers"]) {
            id<MTLBuffer> t = [dev newBufferWithLength:24 * 16 options:MTLResourceStorageModeShared];
            [b->keep addObject:t];
            uint64_t a = t.gpuAddress;
            memcpy((uint8_t *)b->root.contents + f[1].integerValue, &a, 8);
            objc_setAssociatedObject(b->root, "table", t, OBJC_ASSOCIATION_RETAIN);
        } else if ([k isEqual:@"ssamp"]) {
            id<MTLBuffer> t = objc_getAssociatedObject(b->root, "table");
            Entry *e = (Entry *)t.contents + f[1].integerValue;
            e->gpu = (f[2].intValue ? cmp : lin).gpuResourceID._impl;
        } else if ([k isEqual:@"sheap"]) {
            sheap[f[1].integerValue].gpu = (f[2].intValue ? cmp : lin).gpuResourceID._impl;
        } else if ([k isEqual:@"heap"]) {
            int idx = f[1].intValue, kind = f[2].intValue, uav = f[3].intValue, comp = f[4].intValue;
            Res *r = nil;
            if (kind == 11 || kind == 12) {
                r = [Res new];
                r.buf = random_buffer(1 << 18, 0);
                r.writable = uav;
                // RIG_META=0: sizes of 0, to see whether the converter's
                // bounds checks read them.
                const char *meta = getenv("RIG_META");
                heap[idx] = (Entry){ r.buf.gpuAddress, 0, meta && meta[0] == '0' ? 0 : r.buf.length };
            } else if (kind == 10) {
                r = [Res new];
                r.buf = random_buffer(1 << 20, 0);
                r.writable = uav;
                MTLTextureDescriptor *d = [MTLTextureDescriptor textureBufferDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
                    width:(1 << 20) / 16 resourceOptions:MTLResourceStorageModeShared
                    usage:MTLTextureUsageShaderRead | (uav ? MTLTextureUsageShaderWrite : 0)];
                r.tex = [r.buf newTextureWithDescriptor:d offset:0 bytesPerRow:1 << 20];
                heap[idx] = (Entry){ 0, r.tex.gpuResourceID._impl, 0 };
            } else {
                r = make_texture(kind, uav, comp);
                if (!r) { fprintf(stderr, "no texture of kind %d\n", kind); return NO; }
                heap[idx] = (Entry){ 0, r.tex.gpuResourceID._impl, 0 };
            }
            r.name = line;
            [resources addObject:r];
        }
    }
    // Initial copies of everything writable.
    initial = [NSMutableArray array];
    for (Res *r in resources) {
        if (r.tex && r.writable && !r.buf) {
            NSUInteger bpp = r.tex.pixelFormat == MTLPixelFormatR32Uint ? 4 : 16;
            NSUInteger bytes = r.tex.width * r.tex.height * r.tex.depth * r.tex.arrayLength * bpp;
            NSMutableData *d = [NSMutableData dataWithLength:bytes];
            [r.tex getBytes:d.mutableBytes bytesPerRow:r.tex.width * bpp bytesPerImage:r.tex.width * r.tex.height * bpp
                 fromRegion:MTLRegionMake3D(0, 0, 0, r.tex.width, r.tex.height, r.tex.depth) mipmapLevel:0 slice:0];
            [initial addObject:d];
        } else if (r.buf) {
            [initial addObject:[NSData dataWithBytes:r.buf.contents length:r.buf.length]];
        } else {
            [initial addObject:[NSData data]];
        }
    }
    return YES;
}

static void restore(void)
{
    for (NSUInteger i = 0; i < resources.count; i++) {
        Res *r = resources[i];
        NSData *d = initial[i];
        if (r.buf) memcpy(r.buf.contents, d.bytes, d.length);
        else if (r.tex && r.writable) {
            NSUInteger bpp = r.tex.pixelFormat == MTLPixelFormatR32Uint ? 4 : 16;
            [r.tex replaceRegion:MTLRegionMake3D(0, 0, 0, r.tex.width, r.tex.height, r.tex.depth) mipmapLevel:0 slice:0
                       withBytes:d.bytes bytesPerRow:r.tex.width * bpp bytesPerImage:r.tex.width * r.tex.height * bpp];
        }
    }
}

// Everything writable after a run.
static NSArray<NSData *> *snapshot(void)
{
    NSMutableArray *out = [NSMutableArray array];
    for (Res *r in resources) {
        if (!r.writable) { [out addObject:[NSData data]]; continue; }
        if (r.buf) { [out addObject:[NSData dataWithBytes:r.buf.contents length:r.buf.length]]; continue; }
        NSUInteger bpp = r.tex.pixelFormat == MTLPixelFormatR32Uint ? 4 : 16;
        NSMutableData *d = [NSMutableData dataWithLength:r.tex.width * r.tex.height * r.tex.depth * bpp];
        [r.tex getBytes:d.mutableBytes bytesPerRow:r.tex.width * bpp bytesPerImage:r.tex.width * r.tex.height * bpp
             fromRegion:MTLRegionMake3D(0, 0, 0, r.tex.width, r.tex.height, r.tex.depth) mipmapLevel:0 slice:0];
        [out addObject:d];
    }
    return out;
}

static double run(id<MTLComputePipelineState> p, Bound *b, NSUInteger gx, NSUInteger gy, int times, id<MTLCommandQueue> q)
{
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:p];
    [enc setBuffer:b->heap offset:0 atIndex:0];
    [enc setBuffer:b->sheap offset:0 atIndex:1];
    [enc setBuffer:b->root offset:0 atIndex:2];
    for (Res *r in resources) {
        MTLResourceUsage u = MTLResourceUsageRead | (r.writable ? MTLResourceUsageWrite : 0);
        if (r.buf) [enc useResource:r.buf usage:u];
        if (r.tex) [enc useResource:r.tex usage:u];
    }
    for (id o in b->keep) if ([o conformsToProtocol:@protocol(MTLBuffer)]) [enc useResource:o usage:MTLResourceUsageRead];
    for (int i = 0; i < times; i++) {
        [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(b->threads[0], b->threads[1], b->threads[2])];
        if (times > 1) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
    }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) fprintf(stderr, "GPU error: %s\n", cb.error.localizedDescription.UTF8String);
    return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
}

static id<MTLComputePipelineState> pipeline(id<MTLFunction> f, Bound *b)
{
    MTLComputePipelineDescriptor *d = [MTLComputePipelineDescriptor new];
    d.computeFunction = f;
    NSUInteger n = b->threads[0] * b->threads[1] * b->threads[2];
    d.maxTotalThreadsPerThreadgroup = n;
    if ((n & 31) == 0) d.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
    NSError *e = nil;
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithDescriptor:d options:0 reflection:nil error:&e];
    if (!p) fprintf(stderr, "pipeline: %s\n", e.localizedDescription.UTF8String);
    // Without the limit: how many threads its registers allow.
    MTLComputePipelineDescriptor *free_d = [MTLComputePipelineDescriptor new];
    free_d.computeFunction = f;
    id<MTLComputePipelineState> fp = [dev newComputePipelineStateWithDescriptor:free_d options:0 reflection:nil error:&e];
    if (fp) objc_setAssociatedObject(p, "free", @(fp.maxTotalThreadsPerThreadgroup), OBJC_ASSOCIATION_RETAIN);
    return p;
}

static void compare(NSString *what, NSArray<NSData *> *a, NSArray<NSData *> *b, int *bad)
{
    for (NSUInteger i = 0; i < a.count; i++) {
        if ([a[i] isEqualToData:b[i]]) continue;
        const uint32_t *x = a[i].bytes, *y = b[i].bytes;
        NSUInteger n = MIN(a[i].length, b[i].length) / 4, diff = 0, first = NSNotFound;
        for (NSUInteger k = 0; k < n; k++) if (x[k] != y[k]) { diff++; if (first == NSNotFound) first = k; }
        printf("  %s: %s: %lu of %lu dwords differ; first at %lu: %08x vs %08x (%g vs %g)\n", what.UTF8String,
               resources[i].name.UTF8String, (unsigned long)diff, (unsigned long)n, (unsigned long)first, x[first], y[first],
               *(float *)&x[first], *(float *)&y[first]);
        if (getenv("RIG_VERBOSE")) {
            printf("    at:");
            int shown = 0;
            for (NSUInteger k = 0; k < n && shown < 24; k++) if (x[k] != y[k]) { printf(" %lu", (unsigned long)k); shown++; }
            printf("\n");
        }
        (*bad)++;
    }
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        for (family = 1010; family > 1001 && ![dev supportsFamily:(MTLGPUFamily)family]; family--) {}
        if (!load_converter()) return 2;
        id<MTLCommandQueue> q = [dev newCommandQueue];
        NSUInteger gx = 60, gy = 68;
        int times = 20, failures = 0;
        for (int i = 1; i < argc; i++) {
            if (!strcmp(argv[i], "-g") && i + 2 < argc) { gx = atoi(argv[i + 1]); gy = atoi(argv[i + 2]); i += 2; continue; }
            if (!strcmp(argv[i], "-n") && i + 1 < argc) { times = atoi(argv[++i]); continue; }
            NSString *stem = @(argv[i]);
            NSString *name = stem.lastPathComponent;
            if (name.length > 16) name = [name substringToIndex:16];
            NSData *dxil = [NSData dataWithContentsOfFile:[stem stringByAppendingString:@".dxil"]];
            NSString *src = [NSString stringWithContentsOfFile:[stem stringByAppendingString:@".metal"] encoding:NSUTF8StringEncoding error:nil];
            NSString *plan = [NSString stringWithContentsOfFile:[stem stringByAppendingString:@".plan"] encoding:NSUTF8StringEncoding error:nil];
            if (!dxil || !src || !plan) { printf("%s: missing inputs\n", name.UTF8String); failures++; continue; }
            Bound b = {0};
            if (!bind_plan(plan, &b)) { printf("%s: skipped\n", name.UTF8String); continue; }
            double cms = 0, mms = 0;
            id<MTLFunction> fd = convert(dxil, &cms), fm = compile_msl(src, &mms);
            id<MTLComputePipelineState> pd = fd ? pipeline(fd, &b) : nil, pm = fm ? pipeline(fm, &b) : nil;
            if (!pd || !pm) { printf("%s: no pipeline (dxil %d, msl %d)\n", name.UTF8String, pd != nil, pm != nil); failures++; continue; }
            // Each way twice: a way that differs from itself (atomics, races)
            // is no evidence either way.
            restore(); run(pd, &b, gx, gy, 1, q); NSArray *d1 = snapshot();
            restore(); run(pd, &b, gx, gy, 1, q); NSArray *d2 = snapshot();
            restore(); run(pm, &b, gx, gy, 1, q); NSArray *m1 = snapshot();
            int bad = 0, self_bad = 0;
            {
                uint64_t hsh = 1469598103934665603ull;
                for (NSData *d in d1) { const uint8_t *p = d.bytes; for (NSUInteger k = 0; k < d.length; k++) hsh = (hsh ^ p[k]) * 1099511628211ull; }
                printf("%s: dxil output digest %016llx\n", name.UTF8String, hsh);
            }
            compare(@"dxil vs dxil", d1, d2, &self_bad);
            compare(@"dxil vs msl", d1, m1, &bad);
            // Timing: a second of both to bring the GPU's clock up, then
            // nine alternating batches each, the median.
            NSDate *warm = [NSDate date];
            while (-[warm timeIntervalSinceNow] < 1.0) { run(pd, &b, gx, gy, times, q); run(pm, &b, gx, gy, times, q); }
            double xs[9], ys[9];
            for (int k = 0; k < 9; k++) { xs[k] = run(pd, &b, gx, gy, times, q); ys[k] = run(pm, &b, gx, gy, times, q); }
            int (^cmpd)(const void *, const void *) = nil;
            (void)cmpd;
            qsort_b(xs, 9, sizeof(double), ^int(const void *p1, const void *p2) { double d = *(double *)p1 - *(double *)p2; return d < 0 ? -1 : d > 0; });
            qsort_b(ys, 9, sizeof(double), ^int(const void *p1, const void *p2) { double d = *(double *)p1 - *(double *)p2; return d < 0 ? -1 : d > 0; });
            double td = xs[4], tm = ys[4];
            printf("%s: %s  dxil %.3f ms  msl %.3f ms  (%+.1f%%) per dispatch of %lux%lu groups; compile %.0f / %.0f ms; registers-limited threads %lu / %lu\n",
                   name.UTF8String, bad ? "DIFFERS" : (self_bad ? "same (dxil not deterministic)" : "EXACT"),
                   td / times, tm / times, (tm - td) / td * 100.0, (unsigned long)gx, (unsigned long)gy, cms, mms,
                   [objc_getAssociatedObject(pd, "free") unsignedLongValue], [objc_getAssociatedObject(pm, "free") unsignedLongValue]);
            failures += bad != 0;
        }
        return failures ? 1 : 0;
    }
}
OBJC
exec "$bin" "$@"
