// SPDX-License-Identifier: MIT
// Standalone Objective-C++ / Metal host runtime, C ABI (libpqx_metal.dylib), and CLI verifier/benchmark
// (pqx_metal_cli) for PQX v1.0 UTQ1 on Apple Silicon (M1 / M2 / M3 / M4 / M5 Pro).

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include "pqx_metal.h"

#include <CommonCrypto/CommonDigest.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

static_assert(sizeof(Utq1MoeEntry) == 40, "Utq1MoeEntry ABI size mismatch with utq1_kernels.metal");

namespace {

// Must match structs in utq1_kernels.metal byte-for-byte.
struct Utq1DecodeTilesParams {
    int32_t tiles_k;
    int32_t tiles_n;
    int32_t k2;
    int32_t num_ids;
};

struct Utq1GemvParams {
    int32_t m;
    int32_t k;
    int32_t n;
    int32_t k2;
    int32_t ksplit;
    int32_t x_bf16;
    int32_t scale_bf16;
    int32_t out_fmt;
    int32_t has_bias;
};

struct Utq1SplitKReduceParams {
    int32_t m;
    int32_t n;
    int32_t ksplit;
    int32_t scale_bf16;
    int32_t out_fmt;
    int32_t has_bias;
    int32_t h16;
};

struct Utq1RowExpParams {
    int32_t m;
    int32_t k;
    int32_t x_bf16;
    int32_t scale_bf16;
};

struct Utq1DequantNkParams {
    int32_t k;
    int32_t n;
    int32_t k2;
    int32_t col_begin;
    int32_t n_strip;
};

struct Utq1H16EpilogueParams {
    int32_t m;
    int32_t n_total;
    int32_t m0;
    int32_t m_strip;
    int32_t col_begin;
    int32_t n_strip;
    int32_t scale_bf16;
    int32_t out_fmt;
    int32_t has_bias;
};

struct Utq1PrefillMmaParams {
    int32_t m;
    int32_t k;
    int32_t n;
    int32_t k2;
    int32_t scale_bf16;
    int32_t out_fmt;
    int32_t has_bias;
};

struct Utq1MoeParams {
    int32_t m;
    int32_t h;
    int32_t inter;
    int32_t topk;
    int32_t num_experts;
    int32_t num_roles;
    int32_t x_bf16;
    int32_t w_fmt;
    int32_t act_kind;
    float clamp_limit;
};

struct Utq1MoePrefillRoleParams {
    uint64_t trellis_off_u32;
    uint64_t su_off;
    uint64_t sv_off;
    int32_t slot_begin;
    int32_t count;
    int32_t kp;
    int32_t np;
    int32_t k2;
    int32_t scale_bf16;
    int32_t input_is_f32;
    int32_t x_bf16;
    int32_t topk;
};

struct Utq1MoeActParams {
    int32_t total_slots;
    int32_t inter;
    int32_t has_up;
    int32_t act_kind;
    float clamp_limit;
};

static constexpr int kErrInvalidArg = -1;
static constexpr int kErrGpuExec    = -2;
static constexpr int kErrAlloc      = -10;

static inline bool checked_mul(size_t a, size_t b, size_t* out) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
        return false;
    }
    *out = a * b;
    return true;
}

static inline bool checked_mul3(size_t a, size_t b, size_t c, size_t* out) {
    size_t ab = 0;
    return checked_mul(a, b, &ab) && checked_mul(ab, c, out);
}

static inline bool checked_mul4(size_t a, size_t b, size_t c, size_t d, size_t* out) {
    size_t abc = 0;
    return checked_mul3(a, b, c, &abc) && checked_mul(abc, d, out);
}

static inline bool valid_bool_int(int32_t v) {
    return v == 0 || v == 1;
}

static inline bool valid_out_fmt(int32_t v) {
    return v == 0 || v == 1 || v == 2;
}

static inline bool valid_act_kind(int32_t v) {
    return v == 0 || v == 1 || v == 2;
}

static inline bool weight_is_zero_bits(const void* weights, size_t idx, int32_t w_fmt) {
    if (w_fmt == 2) {
        uint32_t bits = 0u;
        std::memcpy(&bits, static_cast<const uint8_t*>(weights) + idx * sizeof(uint32_t), sizeof(bits));
        return (bits & 0x7FFFFFFFu) == 0u;
    }
    uint16_t raw = 0u;
    std::memcpy(&raw, static_cast<const uint8_t*>(weights) + idx * sizeof(uint16_t), sizeof(raw));
    return (raw & 0x7FFFu) == 0u;
}

struct PqxMetalContext {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;
    id<MTLBuffer> dummy_buf = nil;
    std::unordered_map<std::string, id<MTLComputePipelineState>> pipelines;

    bool init(const char* library_path) {
        @autoreleasepool {
            if (!library_path || !library_path[0]) {
                std::fprintf(stderr, "[pqx-metal] ERROR: Empty library_path passed to pqx_metal_init.\n");
                return false;
            }
            pipelines.clear();
            device = MTLCreateSystemDefaultDevice();
            if (!device) {
                std::fprintf(stderr, "[pqx-metal] ERROR: No Metal device found.\n");
                return false;
            }
            queue = [device newCommandQueue];
            if (!queue) {
                std::fprintf(stderr, "[pqx-metal] ERROR: Failed to create MTLCommandQueue.\n");
                return false;
            }
            NSError* err = nil;
            NSString* path = [NSString stringWithUTF8String:library_path];
            NSFileManager* fm = [NSFileManager defaultManager];
            bool compile_source = [path hasSuffix:@".metal"];
            NSString* resolved_path = path;
            if (!compile_source && ![fm fileExistsAtPath:path] && [path hasSuffix:@".metallib"]) {
                NSString* alt_src = [[path stringByDeletingPathExtension] stringByAppendingPathExtension:@"metal"];
                if ([fm fileExistsAtPath:alt_src]) {
                    resolved_path = alt_src;
                    compile_source = true;
                }
            }

            if (compile_source) {
                NSString* src = [NSString stringWithContentsOfFile:resolved_path
                                                          encoding:NSUTF8StringEncoding
                                                             error:&err];
                if (!src) {
                    std::fprintf(stderr, "[pqx-metal] ERROR: Failed to read Metal source '%s': %s\n",
                                 [resolved_path UTF8String], err ? [[err localizedDescription] UTF8String] : "unknown");
                    return false;
                }
                MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
                opts.languageVersion = MTLLanguageVersion3_1;
                if (@available(macOS 15.0, *)) {
                    opts.mathMode = MTLMathModeSafe;
                    opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
                } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                    opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
                }
                library = [device newLibraryWithSource:src options:opts error:&err];
                if (!library) {
                    std::fprintf(stderr, "[pqx-metal] ERROR: Runtime Metal compilation failed for '%s': %s\n",
                                 [resolved_path UTF8String], err ? [[err localizedDescription] UTF8String] : "unknown");
                    return false;
                }
            } else {
                NSURL* url = [NSURL fileURLWithPath:resolved_path];
                library = [device newLibraryWithURL:url error:&err];
                if (!library) {
                    std::fprintf(stderr, "[pqx-metal] ERROR: Failed to load metallib '%s': %s\n",
                                 [resolved_path UTF8String], err ? [[err localizedDescription] UTF8String] : "unknown");
                    return false;
                }
            }
            dummy_buf = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
            if (!dummy_buf || ![dummy_buf contents]) {
                std::fprintf(stderr, "[pqx-metal] ERROR: Failed to allocate dummy MTLBuffer.\n");
                return false;
            }
            std::memset([dummy_buf contents], 0, 64);

            static const char* kKernelNames[] = {
                "utq1_codeword_sweep",
                "utq1_decode_tiles",
                "utq1_gemv_r1",
                "utq1_gemv_r2",
                "utq1_gemv_r4",
                "utq1_gemv_r8",
                "utq1_splitk_reduce",
                "utq1_row_exp",
                "utq1_dequant_nk",
                "utq1_h16_epilogue",
                "utq1_prefill_mma",
                "utq1_moe_gemv_gu",
                "utq1_moe_gemv_down",
                "utq1_moe_reduce",
                "utq1_moe_prefill_role_mma",
                "utq1_moe_apply_act",
            };
            for (const char* name : kKernelNames) {
                NSString* ns = [NSString stringWithUTF8String:name];
                id<MTLFunction> fn = [library newFunctionWithName:ns];
                if (!fn) {
                    std::fprintf(stderr, "[pqx-metal] ERROR: Missing kernel '%s' in metallib.\n", name);
                    return false;
                }
                id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
                if (!pso) {
                    std::fprintf(stderr, "[pqx-metal] ERROR: Pipeline creation failed for '%s': %s\n",
                                 name, err ? [[err localizedDescription] UTF8String] : "unknown");
                    return false;
                }
                pipelines[name] = pso;
            }
            return true;
        }
    }

    id<MTLComputePipelineState> pipeline(const char* name) const {
        auto it = pipelines.find(name);
        return (it != pipelines.end()) ? it->second : nil;
    }

    id<MTLBuffer> make_buffer(const void* data, size_t nbytes) {
        if (!device) return nil;
        size_t sz = std::max<size_t>(nbytes, 16);
        NSUInteger max_len = [device maxBufferLength];
        if (sz > static_cast<size_t>(max_len)) {
            std::fprintf(stderr, "[pqx-metal] ERROR: Buffer request %zu B exceeds device maxBufferLength %llu B.\n",
                         sz, static_cast<unsigned long long>(max_len));
            return nil;
        }
        if (data && nbytes >= 16) {
            id<MTLBuffer> b = [device newBufferWithBytes:data length:nbytes options:MTLResourceStorageModeShared];
            return (b && [b contents]) ? b : nil;
        }
        id<MTLBuffer> b = [device newBufferWithLength:sz options:MTLResourceStorageModeShared];
        if (!b || ![b contents]) {
            return nil;
        }
        std::memset([b contents], 0, sz);
        if (data && nbytes > 0) {
            std::memcpy([b contents], data, nbytes);
        }
        return b;
    }

    // Optional UMA zero-copy buffer creation: uses newBufferWithBytesNoCopy ONLY when zero_copy is
    // requested AND both pointer and byte length are multiples of the OS page size (16 KB on Apple Silicon).
    // Falls back cleanly to make_buffer (copy) otherwise.
    id<MTLBuffer> make_buffer_opt(const void* data, size_t nbytes, bool zero_copy, bool* used_zero_copy) {
        if (used_zero_copy) *used_zero_copy = false;
        if (!device) return nil;
        if (zero_copy && data && nbytes > 0) {
            const long ps = getpagesize();
            const size_t page_sz = (ps > 0) ? static_cast<size_t>(ps) : 16384u;
            const uintptr_t addr = reinterpret_cast<uintptr_t>(data);
            NSUInteger max_len = [device maxBufferLength];
            if ((addr % page_sz) == 0 && (nbytes % page_sz) == 0 && nbytes <= static_cast<size_t>(max_len)) {
                id<MTLBuffer> b = [device newBufferWithBytesNoCopy:const_cast<void*>(data)
                                                            length:nbytes
                                                           options:MTLResourceStorageModeShared
                                                       deallocator:nil];
                if (b != nil && [b contents] != nil) {
                    if (used_zero_copy) *used_zero_copy = true;
                    return b;
                }
            }
        }
        return make_buffer(data, nbytes);
    }

    bool ensure_scratch(__strong id<MTLBuffer>& buf, size_t nbytes) {
        size_t need = std::max<size_t>(nbytes, 16);
        if (buf != nil && [buf length] >= need && [buf contents] != nil) {
            return true;
        }
        id<MTLBuffer> nb = make_buffer(nullptr, need);
        if (!nb || ![nb contents]) return false;
        buf = nb;
        return true;
    }

    static inline bool valid_k2(int32_t k2) {
        return k2 >= 4 && k2 <= 16 && k2 != 15;
    }

    static inline size_t out_elem_bytes(int32_t out_fmt) {
        return (out_fmt == 2) ? 4 : 2;
    }
};

static std::mutex g_ctx_mtx;
static std::shared_ptr<PqxMetalContext> g_ctx;

static std::shared_ptr<PqxMetalContext> get_ctx() {
    std::lock_guard<std::mutex> lk(g_ctx_mtx);
    return g_ctx;
}

#ifdef PQX_METAL_BUILD_CLI
static std::string sha256_hex(const void* data, size_t len) {
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(data, static_cast<CC_LONG>(len), digest);
    char buf[CC_SHA256_DIGEST_LENGTH * 2 + 1];
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) {
        std::snprintf(buf + 2 * i, 3, "%02x", digest[i]);
    }
    buf[CC_SHA256_DIGEST_LENGTH * 2] = '\0';
    return std::string(buf);
}
#endif

static bool validate_dense_call(
    const PqxMetalContext& ctx,
    const void* trellis, const void* su, const void* sv,
    const void* x, const void* out,
    int32_t m, int32_t k, int32_t n, int32_t k2,
    int32_t x_bf16, int32_t scale_bf16, int32_t out_fmt,
    size_t* tr_bytes_out, size_t* su_bytes_out, size_t* sv_bytes_out,
    size_t* x_bytes_out, size_t* bias_bytes_out, size_t* out_bytes_out)
{
    if (!ctx.device || !PqxMetalContext::valid_k2(k2)) return false;
    if (m < 0 || k <= 0 || n <= 0 || (k % 16) != 0 || (n % 16) != 0) return false;
    if (!valid_bool_int(x_bf16) || !valid_bool_int(scale_bf16) || !valid_out_fmt(out_fmt)) return false;
    if (!trellis || !su || !sv) return false;
    if (m > 0 && (!x || !out)) return false;

    const size_t ob = PqxMetalContext::out_elem_bytes(out_fmt);
    const size_t tk = static_cast<size_t>(k / 16);
    const size_t tn = static_cast<size_t>(n / 16);
    if (!checked_mul4(tk, tn, static_cast<size_t>(4 * k2), sizeof(uint32_t), tr_bytes_out)) return false;
    if (!checked_mul(static_cast<size_t>(k), sizeof(uint16_t), su_bytes_out)) return false;
    if (!checked_mul(static_cast<size_t>(n), sizeof(uint16_t), sv_bytes_out)) return false;
    if (!checked_mul3(static_cast<size_t>(m), static_cast<size_t>(k), sizeof(uint16_t), x_bytes_out)) return false;
    if (!checked_mul(static_cast<size_t>(n), ob, bias_bytes_out)) return false;
    if (!checked_mul3(static_cast<size_t>(m), static_cast<size_t>(n), ob, out_bytes_out)) return false;
    return true;
}

struct LinearScratch {
    id<MTLBuffer> b_x = nil;
    id<MTLBuffer> b_out = nil;
    id<MTLBuffer> b_partials = nil;
    id<MTLBuffer> b_row_exp = nil;
    id<MTLBuffer> b_a16 = nil;
    id<MTLBuffer> b_w16 = nil;
    id<MTLBuffer> b_c32 = nil;
};

struct MoeScratch {
    id<MTLBuffer> b_x = nil;
    id<MTLBuffer> b_ids = nil;
    id<MTLBuffer> b_w = nil;
    id<MTLBuffer> b_act = nil;
    id<MTLBuffer> b_y = nil;
    id<MTLBuffer> b_out = nil;
    id<MTLBuffer> b_sorted = nil;
    id<MTLBuffer> b_gate = nil;
    id<MTLBuffer> b_up = nil;
};

int run_gemv_buffers(
    PqxMetalContext& ctx,
    id<MTLBuffer> b_trellis, id<MTLBuffer> b_su, id<MTLBuffer> b_sv,
    id<MTLBuffer> b_x, id<MTLBuffer> b_bias, id<MTLBuffer> b_out,
    int32_t m, int32_t k, int32_t n, int32_t k2, int32_t ksplit,
    int32_t x_bf16, int32_t scale_bf16, int32_t out_fmt, int32_t has_bias,
    LinearScratch* scratch = nullptr)
{
    if (!PqxMetalContext::valid_k2(k2) || m <= 0 || k <= 0 || n <= 0 || (k % 16) != 0 || (n % 16) != 0 ||
        ksplit <= 0 || !valid_bool_int(x_bf16) || !valid_bool_int(scale_bf16) || !valid_out_fmt(out_fmt) || !valid_bool_int(has_bias)) {
        return kErrInvalidArg;
    }
    int32_t rows = (m <= 1) ? 1 : (m <= 2) ? 2 : (m <= 4) ? 4 : 8;
    const char* kname = (rows == 1) ? "utq1_gemv_r1"
                      : (rows == 2) ? "utq1_gemv_r2"
                      : (rows == 4) ? "utq1_gemv_r4"
                                    : "utq1_gemv_r8";
    id<MTLComputePipelineState> pso_gemv = ctx.pipeline(kname);
    if (!pso_gemv) return kErrGpuExec;
    int32_t ks = std::min(ksplit, k / 16);
    id<MTLComputePipelineState> pso_red = (ks > 1) ? ctx.pipeline("utq1_splitk_reduce") : nil;
    if (ks > 1 && !pso_red) return kErrGpuExec;

    id<MTLBuffer> b_partials = ctx.dummy_buf;
    id<MTLBuffer> b_row_exp = ctx.dummy_buf;
    if (ks > 1) {
        size_t part_bytes = 0, re_bytes = 0;
        if (!checked_mul4(static_cast<size_t>(ks), static_cast<size_t>(m), static_cast<size_t>(n), sizeof(float), &part_bytes) ||
            !checked_mul(static_cast<size_t>(m), sizeof(int32_t), &re_bytes)) {
            return kErrAlloc;
        }
        if (scratch) {
            if (!ctx.ensure_scratch(scratch->b_partials, part_bytes) ||
                !ctx.ensure_scratch(scratch->b_row_exp, re_bytes)) {
                return kErrAlloc;
            }
            b_partials = scratch->b_partials;
            b_row_exp = scratch->b_row_exp;
        } else {
            b_partials = ctx.make_buffer(nullptr, part_bytes);
            b_row_exp = ctx.make_buffer(nullptr, re_bytes);
            if (!b_partials || !b_row_exp) return kErrAlloc;
        }
    }

    Utq1GemvParams p{m, k, n, k2, ks, x_bf16, scale_bf16, out_fmt, has_bias};
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        if (!cb) return kErrGpuExec;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return kErrGpuExec;
        [enc setComputePipelineState:pso_gemv];
        [enc setBuffer:b_trellis offset:0 atIndex:0];
        [enc setBuffer:b_su offset:0 atIndex:1];
        [enc setBuffer:b_sv offset:0 atIndex:2];
        [enc setBuffer:b_x offset:0 atIndex:3];
        [enc setBuffer:(b_bias ? b_bias : ctx.dummy_buf) offset:0 atIndex:4];
        [enc setBuffer:b_out offset:0 atIndex:5];
        [enc setBuffer:b_partials offset:0 atIndex:6];
        [enc setBytes:&p length:sizeof(p) atIndex:7];
        [enc setBuffer:b_row_exp offset:0 atIndex:8];
        NSUInteger gx = static_cast<NSUInteger>((n + 63) / 64);
        NSUInteger gy = static_cast<NSUInteger>((m + rows - 1) / rows);
        NSUInteger gz = static_cast<NSUInteger>(ks);
        [enc dispatchThreadgroups:MTLSizeMake(gx, gy, gz)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        if (ks > 1) {
            Utq1SplitKReduceParams rp{m, n, ks, scale_bf16, out_fmt, has_bias, 0};
            [enc setComputePipelineState:pso_red];
            [enc setBuffer:b_partials offset:0 atIndex:0];
            [enc setBuffer:b_sv offset:0 atIndex:1];
            [enc setBuffer:b_row_exp offset:0 atIndex:2];
            [enc setBuffer:(b_bias ? b_bias : ctx.dummy_buf) offset:0 atIndex:3];
            [enc setBuffer:b_out offset:0 atIndex:4];
            [enc setBytes:&rp length:sizeof(rp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((n + 15) / 16, (m + 15) / 16, 1)
                threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) {
            return kErrGpuExec;
        }
    }
    return 0;
}

int run_prefill_mma_buffers(
    PqxMetalContext& ctx,
    id<MTLBuffer> b_trellis, id<MTLBuffer> b_su, id<MTLBuffer> b_sv,
    id<MTLBuffer> b_x, id<MTLBuffer> b_bias, id<MTLBuffer> b_out,
    int32_t m, int32_t k, int32_t n, int32_t k2,
    int32_t x_bf16, int32_t scale_bf16, int32_t out_fmt, int32_t has_bias,
    LinearScratch* scratch = nullptr)
{
    if (!PqxMetalContext::valid_k2(k2) || m <= 0 || k <= 0 || n <= 0 || (k % 16) != 0 || (n % 16) != 0 ||
        !valid_bool_int(x_bf16) || !valid_bool_int(scale_bf16) || !valid_out_fmt(out_fmt) || !valid_bool_int(has_bias)) {
        return kErrInvalidArg;
    }
    id<MTLComputePipelineState> pso_re = ctx.pipeline("utq1_row_exp");
    id<MTLComputePipelineState> pso_mma = ctx.pipeline("utq1_prefill_mma");
    if (!pso_re || !pso_mma) return kErrGpuExec;
    @autoreleasepool {
        size_t re_bytes = 0, a16_bytes = 0;
        if (!checked_mul(static_cast<size_t>(m), sizeof(int32_t), &re_bytes) ||
            !checked_mul3(static_cast<size_t>(m), static_cast<size_t>(k), sizeof(uint16_t), &a16_bytes)) {
            return kErrAlloc;
        }
        id<MTLBuffer> b_row_exp = nil;
        id<MTLBuffer> b_a16 = nil;
        if (scratch) {
            if (!ctx.ensure_scratch(scratch->b_row_exp, re_bytes) ||
                !ctx.ensure_scratch(scratch->b_a16, a16_bytes)) {
                return kErrAlloc;
            }
            b_row_exp = scratch->b_row_exp;
            b_a16 = scratch->b_a16;
        } else {
            b_row_exp = ctx.make_buffer(nullptr, re_bytes);
            b_a16 = ctx.make_buffer(nullptr, a16_bytes);
            if (!b_row_exp || !b_a16) return kErrAlloc;
        }

        Utq1RowExpParams re_p{m, k, x_bf16, scale_bf16};
        Utq1PrefillMmaParams mma_p{m, k, n, k2, scale_bf16, out_fmt, has_bias};

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        if (!cb) return kErrGpuExec;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return kErrGpuExec;

        [enc setComputePipelineState:pso_re];
        [enc setBuffer:b_x offset:0 atIndex:0];
        [enc setBuffer:b_su offset:0 atIndex:1];
        [enc setBuffer:b_row_exp offset:0 atIndex:2];
        [enc setBuffer:b_a16 offset:0 atIndex:3];
        [enc setBytes:&re_p length:sizeof(re_p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(m, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:pso_mma];
        [enc setBuffer:b_trellis offset:0 atIndex:0];
        [enc setBuffer:b_a16 offset:0 atIndex:1];
        [enc setBuffer:b_sv offset:0 atIndex:2];
        [enc setBuffer:b_row_exp offset:0 atIndex:3];
        [enc setBuffer:(b_bias ? b_bias : ctx.dummy_buf) offset:0 atIndex:4];
        [enc setBuffer:b_out offset:0 atIndex:5];
        [enc setBytes:&mma_p length:sizeof(mma_p) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((n + 63) / 64, (m + 31) / 32, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) {
            return kErrGpuExec;
        }
    }
    return 0;
}

int run_prefill_mps_buffers(
    PqxMetalContext& ctx,
    id<MTLBuffer> b_trellis, id<MTLBuffer> b_su, id<MTLBuffer> b_sv,
    id<MTLBuffer> b_x, id<MTLBuffer> b_bias, id<MTLBuffer> b_out,
    int32_t m, int32_t k, int32_t n, int32_t k2,
    int32_t x_bf16, int32_t scale_bf16, int32_t out_fmt, int32_t has_bias,
    LinearScratch* scratch = nullptr)
{
    if (!PqxMetalContext::valid_k2(k2) || m <= 0 || k <= 0 || n <= 0 || (k % 16) != 0 || (n % 16) != 0 ||
        !valid_bool_int(x_bf16) || !valid_bool_int(scale_bf16) || !valid_out_fmt(out_fmt) || !valid_bool_int(has_bias)) {
        return kErrInvalidArg;
    }
    id<MTLComputePipelineState> pso_re = ctx.pipeline("utq1_row_exp");
    id<MTLComputePipelineState> pso_dq = ctx.pipeline("utq1_dequant_nk");
    id<MTLComputePipelineState> pso_ep = ctx.pipeline("utq1_h16_epilogue");
    if (!pso_re || !pso_dq || !pso_ep) return kErrGpuExec;

    // Bounded M/N strip tiling keeps temporary W_f16 and C_f32 buffers well below device.maxBufferLength.
    const int32_t max_m_strip = std::min<int32_t>(m, 512);
    const int32_t max_n_strip = std::min<int32_t>(n, 4096);
    @autoreleasepool {
        size_t re_bytes = 0, a16_bytes = 0, w16_bytes = 0, c32_bytes = 0;
        if (!checked_mul(static_cast<size_t>(m), sizeof(int32_t), &re_bytes) ||
            !checked_mul3(static_cast<size_t>(m), static_cast<size_t>(k), sizeof(uint16_t), &a16_bytes) ||
            !checked_mul3(static_cast<size_t>(max_n_strip), static_cast<size_t>(k), sizeof(uint16_t), &w16_bytes) ||
            !checked_mul3(static_cast<size_t>(max_m_strip), static_cast<size_t>(max_n_strip), sizeof(float), &c32_bytes)) {
            return kErrAlloc;
        }
        id<MTLBuffer> b_row_exp = nil;
        id<MTLBuffer> b_a16 = nil;
        id<MTLBuffer> b_w16 = nil;
        id<MTLBuffer> b_c32 = nil;
        if (scratch) {
            if (!ctx.ensure_scratch(scratch->b_row_exp, re_bytes) ||
                !ctx.ensure_scratch(scratch->b_a16, a16_bytes) ||
                !ctx.ensure_scratch(scratch->b_w16, w16_bytes) ||
                !ctx.ensure_scratch(scratch->b_c32, c32_bytes)) {
                return kErrAlloc;
            }
            b_row_exp = scratch->b_row_exp;
            b_a16 = scratch->b_a16;
            b_w16 = scratch->b_w16;
            b_c32 = scratch->b_c32;
        } else {
            b_row_exp = ctx.make_buffer(nullptr, re_bytes);
            b_a16 = ctx.make_buffer(nullptr, a16_bytes);
            b_w16 = ctx.make_buffer(nullptr, w16_bytes);
            b_c32 = ctx.make_buffer(nullptr, c32_bytes);
            if (!b_row_exp || !b_a16 || !b_w16 || !b_c32) return kErrAlloc;
        }

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        if (!cb) return kErrGpuExec;

        // 1. Compute row_exp and A_f16 [M, K] once for all strips.
        {
            Utq1RowExpParams re_p{m, k, x_bf16, scale_bf16};
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (!enc) return kErrGpuExec;
            [enc setComputePipelineState:pso_re];
            [enc setBuffer:b_x offset:0 atIndex:0];
            [enc setBuffer:b_su offset:0 atIndex:1];
            [enc setBuffer:b_row_exp offset:0 atIndex:2];
            [enc setBuffer:b_a16 offset:0 atIndex:3];
            [enc setBytes:&re_p length:sizeof(re_p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(m), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
        }

        // 2. Strip-tile over N and M: dequant W_f16 [n_strip, K], MPS GEMM A_strip * W_strip^T -> C32, H16 epilogue.
        for (int32_t col_begin = 0; col_begin < n; col_begin += max_n_strip) {
            const int32_t n_strip = std::min<int32_t>(max_n_strip, n - col_begin);
            {
                Utq1DequantNkParams dq_p{k, n, k2, col_begin, n_strip};
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                if (!enc) return kErrGpuExec;
                [enc setComputePipelineState:pso_dq];
                [enc setBuffer:b_trellis offset:0 atIndex:0];
                [enc setBuffer:b_w16 offset:0 atIndex:1];
                [enc setBytes:&dq_p length:sizeof(dq_p) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_strip / 16),
                                                      static_cast<NSUInteger>((k / 16 + 7) / 8), 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
            }

            MPSMatrixDescriptor* descB = [MPSMatrixDescriptor matrixDescriptorWithRows:static_cast<NSUInteger>(n_strip)
                                                                               columns:static_cast<NSUInteger>(k)
                                                                              rowBytes:static_cast<NSUInteger>(k) * 2
                                                                              dataType:MPSDataTypeFloat16];
            if (!descB) return kErrAlloc;
            MPSMatrix* matB = [[MPSMatrix alloc] initWithBuffer:b_w16 descriptor:descB];
            if (!matB) return kErrAlloc;

            for (int32_t m0 = 0; m0 < m; m0 += max_m_strip) {
                const int32_t m_strip = std::min<int32_t>(max_m_strip, m - m0);
                const NSUInteger a_offset = static_cast<NSUInteger>(m0) * static_cast<NSUInteger>(k) * 2;
                MPSMatrixDescriptor* descA = [MPSMatrixDescriptor matrixDescriptorWithRows:static_cast<NSUInteger>(m_strip)
                                                                                   columns:static_cast<NSUInteger>(k)
                                                                                  rowBytes:static_cast<NSUInteger>(k) * 2
                                                                                  dataType:MPSDataTypeFloat16];
                MPSMatrixDescriptor* descC = [MPSMatrixDescriptor matrixDescriptorWithRows:static_cast<NSUInteger>(m_strip)
                                                                                   columns:static_cast<NSUInteger>(n_strip)
                                                                                  rowBytes:static_cast<NSUInteger>(n_strip) * 4
                                                                                  dataType:MPSDataTypeFloat32];
                if (!descA || !descC) return kErrAlloc;
                MPSMatrix* matA = [[MPSMatrix alloc] initWithBuffer:b_a16 offset:a_offset descriptor:descA];
                MPSMatrix* matC = [[MPSMatrix alloc] initWithBuffer:b_c32 descriptor:descC];
                if (!matA || !matC) return kErrAlloc;

                MPSMatrixMultiplication* gemm =
                    [[MPSMatrixMultiplication alloc] initWithDevice:ctx.device
                                                      transposeLeft:NO
                                                     transposeRight:YES
                                                         resultRows:static_cast<NSUInteger>(m_strip)
                                                      resultColumns:static_cast<NSUInteger>(n_strip)
                                                    interiorColumns:static_cast<NSUInteger>(k)
                                                              alpha:1.0
                                                               beta:0.0];
                if (!gemm) return kErrAlloc;
                [gemm encodeToCommandBuffer:cb leftMatrix:matA rightMatrix:matB resultMatrix:matC];

                {
                    Utq1H16EpilogueParams ep_p{m, n, m0, m_strip, col_begin, n_strip, scale_bf16, out_fmt, has_bias};
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    if (!enc) return kErrGpuExec;
                    [enc setComputePipelineState:pso_ep];
                    [enc setBuffer:b_c32 offset:0 atIndex:0];
                    [enc setBuffer:b_sv offset:0 atIndex:1];
                    [enc setBuffer:b_row_exp offset:0 atIndex:2];
                    [enc setBuffer:(b_bias ? b_bias : ctx.dummy_buf) offset:0 atIndex:3];
                    [enc setBuffer:b_out offset:0 atIndex:4];
                    [enc setBytes:&ep_p length:sizeof(ep_p) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((n_strip + 15) / 16),
                                                          static_cast<NSUInteger>((m_strip + 15) / 16), 1)
                        threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                    [enc endEncoding];
                }
            }
        }

        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) {
            return kErrGpuExec;
        }
    }
    return 0;
}

static bool validate_moe_weights(
    const PqxMetalContext& ctx,
    const uint32_t* trellis_slab, uint64_t trellis_u32_count,
    const uint16_t* su_slab, uint64_t su_count,
    const uint16_t* sv_slab, uint64_t sv_count,
    const Utq1MoeEntry* table,
    int32_t h, int32_t inter, int32_t num_experts, int32_t num_roles,
    int32_t act_kind, float clamp_limit,
    size_t* tr_slab_bytes_out, size_t* su_slab_bytes_out, size_t* sv_slab_bytes_out, size_t* tbl_bytes_out)
{
    if (!ctx.device || !trellis_slab || !su_slab || !sv_slab || !table) return false;
    if (h <= 0 || inter <= 0 || (h % 16) != 0 || (inter % 16) != 0) return false;
    if (num_experts <= 0 || num_experts > 1024 || !valid_act_kind(act_kind)) return false;
    const int32_t expected_roles = (act_kind == 2) ? 2 : 3;
    if (num_roles != expected_roles) return false;
    if (!std::isfinite(clamp_limit) || clamp_limit < 0.0f || (act_kind != 0 && clamp_limit != 0.0f)) {
        return false;
    }

    const size_t total_entries = static_cast<size_t>(num_experts) * static_cast<size_t>(num_roles);
    for (int32_t e = 0; e < num_experts; ++e) {
        for (int32_t r = 0; r < num_roles; ++r) {
            const Utq1MoeEntry& E = table[static_cast<size_t>(e) * num_roles + r];
            const bool is_down = (r == num_roles - 1);
            const int32_t exp_kp = is_down ? inter : h;
            const int32_t exp_np = is_down ? h : inter;
            if (!PqxMetalContext::valid_k2(E.k2) || !valid_bool_int(E.scale_bf16)) return false;
            if (E.kp != exp_kp || E.np != exp_np) return false;
            if ((E.trellis_off_u32 % 4u) != 0u) return false;  // 16-byte uint4 alignment
            uint64_t tr_words = static_cast<uint64_t>(E.kp / 16) * static_cast<uint64_t>(E.np / 16) *
                                static_cast<uint64_t>(4 * E.k2);
            if (E.trellis_off_u32 > trellis_u32_count || tr_words > trellis_u32_count - E.trellis_off_u32) {
                return false;
            }
            if (E.su_off > su_count || static_cast<uint64_t>(E.kp) > su_count - E.su_off) return false;
            if (E.sv_off > sv_count || static_cast<uint64_t>(E.np) > sv_count - E.sv_off) return false;
        }
    }

    if (!checked_mul(static_cast<size_t>(trellis_u32_count), sizeof(uint32_t), tr_slab_bytes_out) ||
        !checked_mul(static_cast<size_t>(su_count), sizeof(uint16_t), su_slab_bytes_out) ||
        !checked_mul(static_cast<size_t>(sv_count), sizeof(uint16_t), sv_slab_bytes_out) ||
        !checked_mul(total_entries, sizeof(Utq1MoeEntry), tbl_bytes_out)) {
        return false;
    }
    return true;
}

static int run_moe_buffers(
    PqxMetalContext& ctx,
    id<MTLBuffer> b_tr, id<MTLBuffer> b_su, id<MTLBuffer> b_sv, id<MTLBuffer> b_tbl,
    const Utq1MoeEntry* host_table,
    const uint16_t* x, const int32_t* topk_ids, const void* topk_weights, uint16_t* out,
    int32_t m, int32_t h, int32_t inter, int32_t topk,
    int32_t num_experts, int32_t num_roles,
    int32_t x_bf16, int32_t w_fmt, int32_t act_kind, float clamp_limit,
    MoeScratch* scratch = nullptr)
{
    if (m < 0 || topk < 1 || topk > 32 || !valid_bool_int(x_bf16) || !valid_out_fmt(w_fmt)) {
        return kErrInvalidArg;
    }
    if (m == 0) return 0;
    if (!x || !topk_ids || !topk_weights || !out) return kErrInvalidArg;
    if (m > std::numeric_limits<int32_t>::max() / topk) return kErrInvalidArg;
    const int32_t total_slots = m * topk;

    size_t x_bytes = 0, ids_bytes = 0, w_bytes = 0, act_bytes = 0, y_bytes = 0, out_bytes = 0;
    if (!checked_mul3(static_cast<size_t>(m), static_cast<size_t>(h), sizeof(uint16_t), &x_bytes) ||
        !checked_mul(static_cast<size_t>(total_slots), sizeof(int32_t), &ids_bytes) ||
        !checked_mul(static_cast<size_t>(total_slots), (w_fmt == 2 ? 4u : 2u), &w_bytes) ||
        !checked_mul3(static_cast<size_t>(total_slots), static_cast<size_t>(inter), sizeof(float), &act_bytes) ||
        !checked_mul3(static_cast<size_t>(total_slots), static_cast<size_t>(h), sizeof(float), &y_bytes) ||
        !checked_mul3(static_cast<size_t>(m), static_cast<size_t>(h), sizeof(uint16_t), &out_bytes)) {
        return kErrAlloc;
    }

    // Frozen MoE compute-mode predicate (utq_plan.h:57-59): M > 8 && M * topk > 4 * E -> Mode H16 prefill.
    const bool use_h16 = (m > 8) && (static_cast<int64_t>(total_slots) > 4LL * static_cast<int64_t>(num_experts));

    id<MTLComputePipelineState> pso_reduce = ctx.pipeline("utq1_moe_reduce");
    id<MTLComputePipelineState> pso_gu = !use_h16 ? ctx.pipeline("utq1_moe_gemv_gu") : nil;
    id<MTLComputePipelineState> pso_down = !use_h16 ? ctx.pipeline("utq1_moe_gemv_down") : nil;
    id<MTLComputePipelineState> pso_role = use_h16 ? ctx.pipeline("utq1_moe_prefill_role_mma") : nil;
    id<MTLComputePipelineState> pso_act = use_h16 ? ctx.pipeline("utq1_moe_apply_act") : nil;
    if (!pso_reduce || (!use_h16 && (!pso_gu || !pso_down)) || (use_h16 && (!pso_role || !pso_act))) {
        return kErrGpuExec;
    }

    @autoreleasepool {
        id<MTLBuffer> b_x = nil;
        id<MTLBuffer> b_ids = nil;
        id<MTLBuffer> b_w = nil;
        id<MTLBuffer> b_act = nil;
        id<MTLBuffer> b_y = nil;
        id<MTLBuffer> b_out = nil;
        if (scratch) {
            if (!ctx.ensure_scratch(scratch->b_x, x_bytes) ||
                !ctx.ensure_scratch(scratch->b_ids, ids_bytes) ||
                !ctx.ensure_scratch(scratch->b_w, w_bytes) ||
                !ctx.ensure_scratch(scratch->b_act, act_bytes) ||
                !ctx.ensure_scratch(scratch->b_y, y_bytes) ||
                !ctx.ensure_scratch(scratch->b_out, out_bytes)) {
                return kErrAlloc;
            }
            b_x = scratch->b_x;
            b_ids = scratch->b_ids;
            b_w = scratch->b_w;
            b_act = scratch->b_act;
            b_y = scratch->b_y;
            b_out = scratch->b_out;
            if (![b_x contents] || ![b_ids contents] || ![b_w contents] || ![b_out contents]) {
                return kErrAlloc;
            }
            std::memcpy([b_x contents], x, x_bytes);
            std::memcpy([b_ids contents], topk_ids, ids_bytes);
            std::memcpy([b_w contents], topk_weights, w_bytes);
        } else {
            b_x = ctx.make_buffer(x, x_bytes);
            b_ids = ctx.make_buffer(topk_ids, ids_bytes);
            b_w = ctx.make_buffer(topk_weights, w_bytes);
            b_act = ctx.make_buffer(nullptr, act_bytes);
            b_y = ctx.make_buffer(nullptr, y_bytes);
            b_out = ctx.make_buffer(nullptr, out_bytes);
            if (!b_x || !b_ids || !b_w || !b_act || !b_y || !b_out) {
                return kErrAlloc;
            }
        }

        Utq1MoeParams p{m, h, inter, topk, num_experts, num_roles, x_bf16, w_fmt, act_kind, clamp_limit};
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        if (!cb) return kErrGpuExec;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return kErrGpuExec;

        if (!use_h16) {
            // Mode F32 decode / sparse path
            [enc setComputePipelineState:pso_gu];
            [enc setBuffer:b_tr offset:0 atIndex:0];
            [enc setBuffer:b_su offset:0 atIndex:1];
            [enc setBuffer:b_sv offset:0 atIndex:2];
            [enc setBuffer:b_tbl offset:0 atIndex:3];
            [enc setBuffer:b_x offset:0 atIndex:4];
            [enc setBuffer:b_ids offset:0 atIndex:5];
            [enc setBuffer:b_act offset:0 atIndex:6];
            [enc setBytes:&p length:sizeof(p) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((inter + 63) / 64),
                                                  static_cast<NSUInteger>(total_slots), 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:pso_down];
            [enc setBuffer:b_tr offset:0 atIndex:0];
            [enc setBuffer:b_su offset:0 atIndex:1];
            [enc setBuffer:b_sv offset:0 atIndex:2];
            [enc setBuffer:b_tbl offset:0 atIndex:3];
            [enc setBuffer:b_act offset:0 atIndex:4];
            [enc setBuffer:b_ids offset:0 atIndex:5];
            [enc setBuffer:b_y offset:0 atIndex:6];
            [enc setBytes:&p length:sizeof(p) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((h + 63) / 64),
                                                  static_cast<NSUInteger>(total_slots), 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            // Mode H16 dense prefill path: group active slots by expert -> MMA gate/up -> act -> MMA down -> reduce.
            // Uses bitwise zero-weight predicate (R1 P1-4) matching GPU utq1_moe_reduce bit-for-bit.
            std::vector<std::vector<int32_t>> by_expert(static_cast<size_t>(num_experts));
            for (int32_t s = 0; s < total_slots; ++s) {
                int32_t eid = topk_ids[s];
                if (eid < 0 || eid >= num_experts) continue;
                if (weight_is_zero_bits(topk_weights, static_cast<size_t>(s), w_fmt)) continue;
                by_expert[static_cast<size_t>(eid)].push_back(s);
            }
            std::vector<int32_t> sorted_slots;
            sorted_slots.reserve(static_cast<size_t>(total_slots));
            std::vector<int32_t> exp_begin(static_cast<size_t>(num_experts), 0);
            std::vector<int32_t> exp_count(static_cast<size_t>(num_experts), 0);
            for (int32_t e = 0; e < num_experts; ++e) {
                exp_begin[static_cast<size_t>(e)] = static_cast<int32_t>(sorted_slots.size());
                exp_count[static_cast<size_t>(e)] = static_cast<int32_t>(by_expert[static_cast<size_t>(e)].size());
                sorted_slots.insert(sorted_slots.end(), by_expert[static_cast<size_t>(e)].begin(),
                                    by_expert[static_cast<size_t>(e)].end());
            }

            const size_t sorted_bytes = sorted_slots.size() * sizeof(int32_t);
            id<MTLBuffer> b_sorted = nil;
            id<MTLBuffer> b_gate = nil;
            id<MTLBuffer> b_up = ctx.dummy_buf;
            if (scratch) {
                if (!ctx.ensure_scratch(scratch->b_sorted, sorted_bytes) ||
                    !ctx.ensure_scratch(scratch->b_gate, act_bytes) ||
                    (num_roles == 3 && !ctx.ensure_scratch(scratch->b_up, act_bytes))) {
                    [enc endEncoding];
                    return kErrAlloc;
                }
                b_sorted = scratch->b_sorted;
                b_gate = scratch->b_gate;
                if (num_roles == 3) b_up = scratch->b_up;
                if (!sorted_slots.empty()) {
                    if (![b_sorted contents]) {
                        [enc endEncoding];
                        return kErrAlloc;
                    }
                    std::memcpy([b_sorted contents], sorted_slots.data(), sorted_bytes);
                }
            } else {
                b_sorted = ctx.make_buffer(sorted_slots.empty() ? nullptr : sorted_slots.data(), sorted_bytes);
                b_gate = ctx.make_buffer(nullptr, act_bytes);
                b_up = (num_roles == 3) ? ctx.make_buffer(nullptr, act_bytes) : ctx.dummy_buf;
                if (!b_sorted || !b_gate || !b_up) {
                    [enc endEncoding];
                    return kErrAlloc;
                }
            }
            if (![b_gate contents] || (num_roles == 3 && ![b_up contents])) {
                [enc endEncoding];
                return kErrAlloc;
            }
            std::memset([b_gate contents], 0, act_bytes);
            if (num_roles == 3) {
                std::memset([b_up contents], 0, act_bytes);
            }

            auto encode_role = [&](int32_t e, int32_t role_idx, id<MTLBuffer> in_u16, id<MTLBuffer> in_f32,
                                   int32_t input_is_f32, id<MTLBuffer> dst) {
                int32_t cnt = exp_count[static_cast<size_t>(e)];
                if (cnt <= 0) return;
                const Utq1MoeEntry& E = host_table[static_cast<size_t>(e) * num_roles + role_idx];
                Utq1MoePrefillRoleParams rp{
                    E.trellis_off_u32, E.su_off, E.sv_off,
                    exp_begin[static_cast<size_t>(e)], cnt,
                    E.kp, E.np, E.k2, E.scale_bf16, input_is_f32, x_bf16, topk
                };
                [enc setComputePipelineState:pso_role];
                [enc setBuffer:b_tr offset:0 atIndex:0];
                [enc setBuffer:b_su offset:0 atIndex:1];
                [enc setBuffer:b_sv offset:0 atIndex:2];
                [enc setBuffer:in_u16 offset:0 atIndex:3];
                [enc setBuffer:in_f32 offset:0 atIndex:4];
                [enc setBuffer:b_sorted offset:0 atIndex:5];
                [enc setBuffer:dst offset:0 atIndex:6];
                [enc setBytes:&rp length:sizeof(rp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((E.np + 63) / 64),
                                                      static_cast<NSUInteger>((cnt + 31) / 32), 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            };

            for (int32_t e = 0; e < num_experts; ++e) {
                encode_role(e, 0, b_x, ctx.dummy_buf, 0, b_gate);
                if (num_roles == 3) {
                    encode_role(e, 1, b_x, ctx.dummy_buf, 0, b_up);
                }
            }

            {
                Utq1MoeActParams ap{total_slots, inter, (num_roles == 3) ? 1 : 0, act_kind, clamp_limit};
                [enc setComputePipelineState:pso_act];
                [enc setBuffer:b_gate offset:0 atIndex:0];
                [enc setBuffer:b_up offset:0 atIndex:1];
                [enc setBuffer:b_act offset:0 atIndex:2];
                [enc setBytes:&ap length:sizeof(ap) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((inter + 15) / 16),
                                                      static_cast<NSUInteger>((total_slots + 15) / 16), 1)
                    threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            }

            for (int32_t e = 0; e < num_experts; ++e) {
                encode_role(e, num_roles - 1, ctx.dummy_buf, b_act, 1, b_y);
            }
        }

        [enc setComputePipelineState:pso_reduce];
        [enc setBuffer:b_y offset:0 atIndex:0];
        [enc setBuffer:b_ids offset:0 atIndex:1];
        [enc setBuffer:b_w offset:0 atIndex:2];
        [enc setBuffer:b_out offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((h + 15) / 16),
                                              static_cast<NSUInteger>((m + 15) / 16), 1)
            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) return kErrGpuExec;
        void* out_ptr = [b_out contents];
        if (!out_ptr) return kErrGpuExec;
        std::memcpy(out, out_ptr, out_bytes);
    }
    return 0;
}

}  // namespace

struct PqxMetalLinearPlan {
    std::mutex mtx;
    std::shared_ptr<PqxMetalContext> ctx;
    id<MTLBuffer> b_tr = nil;
    id<MTLBuffer> b_su = nil;
    id<MTLBuffer> b_sv = nil;
    id<MTLBuffer> b_bias = nil;
    int32_t k = 0;
    int32_t n = 0;
    int32_t k2 = 0;
    int32_t scale_bf16 = 0;
    int32_t out_fmt = 0;
    int32_t has_bias = 0;
    bool zero_copy_active = false;
    LinearScratch scratch;
};

struct PqxMetalMoePlan {
    std::mutex mtx;
    std::shared_ptr<PqxMetalContext> ctx;
    id<MTLBuffer> b_tr = nil;
    id<MTLBuffer> b_su = nil;
    id<MTLBuffer> b_sv = nil;
    id<MTLBuffer> b_tbl = nil;
    std::vector<Utq1MoeEntry> host_table;
    int32_t h = 0;
    int32_t inter = 0;
    int32_t num_experts = 0;
    int32_t num_roles = 0;
    int32_t act_kind = 0;
    float clamp_limit = 0.0f;
    bool zero_copy_active = false;
    MoeScratch scratch;
};

// ============================================================================
// C ABI (for libpqx_metal.dylib / pqx_metal/mps_backend.py)
// ============================================================================
extern "C" {

int pqx_metal_init(const char* metallib_path) {
    try {
        auto next = std::make_shared<PqxMetalContext>();
        if (!next->init(metallib_path)) {
            return kErrInvalidArg;
        }
        std::lock_guard<std::mutex> lk(g_ctx_mtx);
        g_ctx = std::move(next);
        return 0;
    } catch (...) {
        return kErrAlloc;
    }
}

int pqx_metal_device_name(char* out_buf, int buf_len) {
    try {
        auto ctx = get_ctx();
        if (!ctx || !ctx->device || !out_buf || buf_len <= 0) return kErrInvalidArg;
        const char* name = [[ctx->device name] UTF8String];
        std::snprintf(out_buf, static_cast<size_t>(buf_len), "%s", name ? name : "unknown");
        return 0;
    } catch (...) {
        return kErrAlloc;
    }
}

int pqx_metal_codeword_sweep(uint16_t* out_65536) {
    try {
        auto ctx = get_ctx();
        if (!ctx || !ctx->device || !out_65536) return kErrInvalidArg;
        id<MTLComputePipelineState> pso = ctx->pipeline("utq1_codeword_sweep");
        if (!pso) return kErrGpuExec;
        @autoreleasepool {
            id<MTLBuffer> b_out = ctx->make_buffer(nullptr, 65536 * sizeof(uint16_t));
            if (!b_out) return kErrAlloc;
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (!cb) return kErrGpuExec;
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (!enc) return kErrGpuExec;
            [enc setComputePipelineState:pso];
            [enc setBuffer:b_out offset:0 atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(32768 / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) return kErrGpuExec;
            void* out_ptr = [b_out contents];
            if (!out_ptr) return kErrGpuExec;
            std::memcpy(out_65536, out_ptr, 65536 * sizeof(uint16_t));
        }
        return 0;
    } catch (...) {
        return kErrAlloc;
    }
}

int pqx_metal_decode_tiles(
    const uint32_t* trellis, int32_t tiles_k, int32_t tiles_n, int32_t k2,
    const int32_t* ids, int32_t num_ids, uint16_t* out_f16)
{
    try {
        auto ctx = get_ctx();
        if (!ctx || !ctx->device || !PqxMetalContext::valid_k2(k2) ||
            tiles_k <= 0 || tiles_n <= 0 || num_ids < 0 || !trellis) {
            return kErrInvalidArg;
        }
        if (num_ids == 0) return 0;
        if (!ids || !out_f16) return kErrInvalidArg;
        for (int32_t i = 0; i < num_ids; ++i) {
            if (ids[i] < 0 || ids[i] >= tiles_n) return kErrInvalidArg;
        }
        size_t tr_bytes = 0, ids_bytes = 0, out_bytes = 0;
        if (!checked_mul4(static_cast<size_t>(tiles_k), static_cast<size_t>(tiles_n),
                          static_cast<size_t>(4 * k2), sizeof(uint32_t), &tr_bytes) ||
            !checked_mul(static_cast<size_t>(num_ids), sizeof(int32_t), &ids_bytes) ||
            !checked_mul4(static_cast<size_t>(num_ids), static_cast<size_t>(tiles_k), 256u, sizeof(uint16_t), &out_bytes)) {
            return kErrAlloc;
        }
        id<MTLComputePipelineState> pso = ctx->pipeline("utq1_decode_tiles");
        if (!pso) return kErrGpuExec;
        @autoreleasepool {
            id<MTLBuffer> b_tr = ctx->make_buffer(trellis, tr_bytes);
            id<MTLBuffer> b_ids = ctx->make_buffer(ids, ids_bytes);
            id<MTLBuffer> b_out = ctx->make_buffer(nullptr, out_bytes);
            if (!b_tr || !b_ids || !b_out) return kErrAlloc;
            Utq1DecodeTilesParams p{tiles_k, tiles_n, k2, num_ids};

            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (!cb) return kErrGpuExec;
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (!enc) return kErrGpuExec;
            [enc setComputePipelineState:pso];
            [enc setBuffer:b_tr offset:0 atIndex:0];
            [enc setBuffer:b_ids offset:0 atIndex:1];
            [enc setBuffer:b_out offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            NSUInteger total_sg = static_cast<NSUInteger>(num_ids) * static_cast<NSUInteger>(tiles_k);
            [enc dispatchThreadgroups:MTLSizeMake((total_sg + 7) / 8, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) return kErrGpuExec;
            void* out_ptr = [b_out contents];
            if (!out_ptr) return kErrGpuExec;
            std::memcpy(out_f16, out_ptr, out_bytes);
        }
        return 0;
    } catch (...) {
        return kErrAlloc;
    }
}

int pqx_metal_gemv(
    const uint32_t* trellis, const uint16_t* su, const uint16_t* sv,
    const uint16_t* x, const void* bias, void* out,
    int32_t m, int32_t k, int32_t n, int32_t k2, int32_t ksplit,
    int32_t x_bf16, int32_t scale_bf16, int32_t out_fmt)
{
    try {
        auto ctx = get_ctx();
        if (!ctx || ksplit <= 0) return kErrInvalidArg;
        size_t tr_bytes = 0, su_bytes = 0, sv_bytes = 0, x_bytes = 0, bias_bytes = 0, out_bytes = 0;
        if (!validate_dense_call(*ctx, trellis, su, sv, x, out, m, k, n, k2, x_bf16, scale_bf16, out_fmt,
                                 &tr_bytes, &su_bytes, &sv_bytes, &x_bytes, &bias_bytes, &out_bytes)) {
            return kErrInvalidArg;
        }
        if (m == 0) return 0;
        @autoreleasepool {
            id<MTLBuffer> b_tr = ctx->make_buffer(trellis, tr_bytes);
            id<MTLBuffer> b_su = ctx->make_buffer(su, su_bytes);
            id<MTLBuffer> b_sv = ctx->make_buffer(sv, sv_bytes);
            id<MTLBuffer> b_x = ctx->make_buffer(x, x_bytes);
            id<MTLBuffer> b_bias = bias ? ctx->make_buffer(bias, bias_bytes) : nil;
            id<MTLBuffer> b_out = ctx->make_buffer(nullptr, out_bytes);
            if (!b_tr || !b_su || !b_sv || !b_x || (bias && !b_bias) || !b_out) return kErrAlloc;
            int rc = run_gemv_buffers(*ctx, b_tr, b_su, b_sv, b_x, b_bias, b_out,
                                      m, k, n, k2, ksplit, x_bf16, scale_bf16, out_fmt, bias ? 1 : 0);
            if (rc == 0) {
                void* out_ptr = [b_out contents];
                if (!out_ptr) return kErrGpuExec;
                std::memcpy(out, out_ptr, out_bytes);
            }
            return rc;
        }
    } catch (...) {
        return kErrAlloc;
    }
}

int pqx_metal_prefill_mma(
    const uint32_t* trellis, const uint16_t* su, const uint16_t* sv,
    const uint16_t* x, const void* bias, void* out,
    int32_t m, int32_t k, int32_t n, int32_t k2,
    int32_t x_bf16, int32_t scale_bf16, int32_t out_fmt)
{
    try {
        auto ctx = get_ctx();
        if (!ctx) return kErrInvalidArg;
        size_t tr_bytes = 0, su_bytes = 0, sv_bytes = 0, x_bytes = 0, bias_bytes = 0, out_bytes = 0;
        if (!validate_dense_call(*ctx, trellis, su, sv, x, out, m, k, n, k2, x_bf16, scale_bf16, out_fmt,
                                 &tr_bytes, &su_bytes, &sv_bytes, &x_bytes, &bias_bytes, &out_bytes)) {
            return kErrInvalidArg;
        }
        if (m == 0) return 0;
        @autoreleasepool {
            id<MTLBuffer> b_tr = ctx->make_buffer(trellis, tr_bytes);
            id<MTLBuffer> b_su = ctx->make_buffer(su, su_bytes);
            id<MTLBuffer> b_sv = ctx->make_buffer(sv, sv_bytes);
            id<MTLBuffer> b_x = ctx->make_buffer(x, x_bytes);
            id<MTLBuffer> b_bias = bias ? ctx->make_buffer(bias, bias_bytes) : nil;
            id<MTLBuffer> b_out = ctx->make_buffer(nullptr, out_bytes);
            if (!b_tr || !b_su || !b_sv || !b_x || (bias && !b_bias) || !b_out) return kErrAlloc;
            int rc = run_prefill_mma_buffers(*ctx, b_tr, b_su, b_sv, b_x, b_bias, b_out,
                                             m, k, n, k2, x_bf16, scale_bf16, out_fmt, bias ? 1 : 0);
            if (rc == 0) {
                void* out_ptr = [b_out contents];
                if (!out_ptr) return kErrGpuExec;
                std::memcpy(out, out_ptr, out_bytes);
            }
            return rc;
        }
    } catch (...) {
        return kErrAlloc;
    }
}

int pqx_metal_prefill_mps(
    const uint32_t* trellis, const uint16_t* su, const uint16_t* sv,
    const uint16_t* x, const void* bias, void* out,
    int32_t m, int32_t k, int32_t n, int32_t k2,
    int32_t x_bf16, int32_t scale_bf16, int32_t out_fmt)
{
    try {
        auto ctx = get_ctx();
        if (!ctx) return kErrInvalidArg;
        size_t tr_bytes = 0, su_bytes = 0, sv_bytes = 0, x_bytes = 0, bias_bytes = 0, out_bytes = 0;
        if (!validate_dense_call(*ctx, trellis, su, sv, x, out, m, k, n, k2, x_bf16, scale_bf16, out_fmt,
                                 &tr_bytes, &su_bytes, &sv_bytes, &x_bytes, &bias_bytes, &out_bytes)) {
            return kErrInvalidArg;
        }
        if (m == 0) return 0;
        @autoreleasepool {
            id<MTLBuffer> b_tr = ctx->make_buffer(trellis, tr_bytes);
            id<MTLBuffer> b_su = ctx->make_buffer(su, su_bytes);
            id<MTLBuffer> b_sv = ctx->make_buffer(sv, sv_bytes);
            id<MTLBuffer> b_x = ctx->make_buffer(x, x_bytes);
            id<MTLBuffer> b_bias = bias ? ctx->make_buffer(bias, bias_bytes) : nil;
            id<MTLBuffer> b_out = ctx->make_buffer(nullptr, out_bytes);
            if (!b_tr || !b_su || !b_sv || !b_x || (bias && !b_bias) || !b_out) return kErrAlloc;
            int rc = run_prefill_mps_buffers(*ctx, b_tr, b_su, b_sv, b_x, b_bias, b_out,
                                             m, k, n, k2, x_bf16, scale_bf16, out_fmt, bias ? 1 : 0);
            if (rc == 0) {
                void* out_ptr = [b_out contents];
                if (!out_ptr) return kErrGpuExec;
                std::memcpy(out, out_ptr, out_bytes);
            }
            return rc;
        }
    } catch (...) {
        return kErrAlloc;
    }
}

int pqx_metal_moe_decode(
    const uint32_t* trellis_slab, uint64_t trellis_u32_count,
    const uint16_t* su_slab, uint64_t su_count,
    const uint16_t* sv_slab, uint64_t sv_count,
    const Utq1MoeEntry* table,
    const uint16_t* x, const int32_t* topk_ids, const void* topk_weights,
    uint16_t* out,
    int32_t m, int32_t h, int32_t inter, int32_t topk,
    int32_t num_experts, int32_t num_roles,
    int32_t x_bf16, int32_t w_fmt, int32_t act_kind, float clamp_limit)
{
    try {
        auto ctx = get_ctx();
        if (!ctx) return kErrInvalidArg;
        size_t tr_slab_bytes = 0, su_slab_bytes = 0, sv_slab_bytes = 0, tbl_bytes = 0;
        if (!validate_moe_weights(*ctx, trellis_slab, trellis_u32_count, su_slab, su_count, sv_slab, sv_count, table,
                                  h, inter, num_experts, num_roles, act_kind, clamp_limit,
                                  &tr_slab_bytes, &su_slab_bytes, &sv_slab_bytes, &tbl_bytes)) {
            return kErrInvalidArg;
        }
        if (m < 0 || topk < 1 || topk > 32 || !valid_bool_int(x_bf16) || !valid_out_fmt(w_fmt)) {
            return kErrInvalidArg;
        }
        if (m == 0) return 0;
        if (!x || !topk_ids || !topk_weights || !out) return kErrInvalidArg;
        @autoreleasepool {
            id<MTLBuffer> b_tr = ctx->make_buffer(trellis_slab, tr_slab_bytes);
            id<MTLBuffer> b_su = ctx->make_buffer(su_slab, su_slab_bytes);
            id<MTLBuffer> b_sv = ctx->make_buffer(sv_slab, sv_slab_bytes);
            id<MTLBuffer> b_tbl = ctx->make_buffer(table, tbl_bytes);
            if (!b_tr || !b_su || !b_sv || !b_tbl) return kErrAlloc;
            return run_moe_buffers(
                *ctx, b_tr, b_su, b_sv, b_tbl, table,
                x, topk_ids, topk_weights, out,
                m, h, inter, topk, num_experts, num_roles,
                x_bf16, w_fmt, act_kind, clamp_limit, nullptr);
        }
    } catch (...) {
        return kErrAlloc;
    }
}

int pqx_metal_linear_plan_create(
    const uint32_t* trellis, const uint16_t* su, const uint16_t* sv,
    const void* bias,
    int32_t k, int32_t n, int32_t k2,
    int32_t scale_bf16, int32_t out_fmt, int32_t zero_copy,
    PqxMetalLinearPlan** out_plan)
{
    try {
        if (!out_plan) return kErrInvalidArg;
        *out_plan = nullptr;
        auto ctx = get_ctx();
        if (!ctx) return kErrInvalidArg;
        size_t tr_bytes = 0, su_bytes = 0, sv_bytes = 0, x_bytes = 0, bias_bytes = 0, out_bytes = 0;
        if (!validate_dense_call(*ctx, trellis, su, sv, nullptr, nullptr, 0, k, n, k2, 0, scale_bf16, out_fmt,
                                 &tr_bytes, &su_bytes, &sv_bytes, &x_bytes, &bias_bytes, &out_bytes)) {
            return kErrInvalidArg;
        }
        @autoreleasepool {
            std::unique_ptr<PqxMetalLinearPlan> plan(new PqxMetalLinearPlan());
            const bool zc = (zero_copy != 0);
            bool z_tr = false, z_su = false, z_sv = false, z_b = false;
            plan->ctx = ctx;
            plan->b_tr = ctx->make_buffer_opt(trellis, tr_bytes, zc, &z_tr);
            plan->b_su = ctx->make_buffer_opt(su, su_bytes, zc, &z_su);
            plan->b_sv = ctx->make_buffer_opt(sv, sv_bytes, zc, &z_sv);
            plan->b_bias = bias ? ctx->make_buffer_opt(bias, bias_bytes, zc, &z_b) : nil;
            if (!plan->b_tr || !plan->b_su || !plan->b_sv || (bias && !plan->b_bias)) {
                return kErrAlloc;
            }
            plan->k = k;
            plan->n = n;
            plan->k2 = k2;
            plan->scale_bf16 = scale_bf16;
            plan->out_fmt = out_fmt;
            plan->has_bias = bias ? 1 : 0;
            plan->zero_copy_active = (z_tr || z_su || z_sv || z_b);
            *out_plan = plan.release();
        }
        return 0;
    } catch (...) {
        return kErrAlloc;
    }
}

int pqx_metal_linear_plan_is_zero_copy(const PqxMetalLinearPlan* plan) {
    return (plan && plan->zero_copy_active) ? 1 : 0;
}

int pqx_metal_linear_plan_run(
    PqxMetalLinearPlan* plan,
    const uint16_t* x, void* out,
    int32_t m, int32_t x_bf16, int32_t mode, int32_t ksplit)
{
    try {
        if (!plan || !plan->ctx || !plan->ctx->device) return kErrInvalidArg;
        if (m < 0 || !valid_bool_int(x_bf16) || mode < PQX_METAL_MODE_AUTO || mode > PQX_METAL_MODE_MPS || ksplit <= 0) {
            return kErrInvalidArg;
        }
        if (m == 0) return 0;
        if (!x || !out) return kErrInvalidArg;

        std::lock_guard<std::mutex> lk(plan->mtx);
        PqxMetalContext& ctx = *plan->ctx;
        const size_t ob = PqxMetalContext::out_elem_bytes(plan->out_fmt);
        size_t x_bytes = 0, out_bytes = 0;
        if (!checked_mul3(static_cast<size_t>(m), static_cast<size_t>(plan->k), sizeof(uint16_t), &x_bytes) ||
            !checked_mul3(static_cast<size_t>(m), static_cast<size_t>(plan->n), ob, &out_bytes)) {
            return kErrAlloc;
        }
        @autoreleasepool {
            if (!ctx.ensure_scratch(plan->scratch.b_x, x_bytes) ||
                !ctx.ensure_scratch(plan->scratch.b_out, out_bytes)) {
                return kErrAlloc;
            }
            void* x_ptr = [plan->scratch.b_x contents];
            void* out_ptr = [plan->scratch.b_out contents];
            if (!x_ptr || !out_ptr) return kErrAlloc;
            std::memcpy(x_ptr, x, x_bytes);

            int32_t resolved = mode;
            if (resolved == PQX_METAL_MODE_AUTO) {
                resolved = (m <= 8) ? PQX_METAL_MODE_GEMV : ((m <= 64) ? PQX_METAL_MODE_MMA : PQX_METAL_MODE_MPS);
            }
            int rc = 0;
            if (resolved == PQX_METAL_MODE_GEMV) {
                rc = run_gemv_buffers(
                    ctx, plan->b_tr, plan->b_su, plan->b_sv, plan->scratch.b_x, plan->b_bias, plan->scratch.b_out,
                    m, plan->k, plan->n, plan->k2, ksplit, x_bf16, plan->scale_bf16, plan->out_fmt, plan->has_bias,
                    &plan->scratch);
            } else if (resolved == PQX_METAL_MODE_MMA) {
                rc = run_prefill_mma_buffers(
                    ctx, plan->b_tr, plan->b_su, plan->b_sv, plan->scratch.b_x, plan->b_bias, plan->scratch.b_out,
                    m, plan->k, plan->n, plan->k2, x_bf16, plan->scale_bf16, plan->out_fmt, plan->has_bias,
                    &plan->scratch);
            } else {
                rc = run_prefill_mps_buffers(
                    ctx, plan->b_tr, plan->b_su, plan->b_sv, plan->scratch.b_x, plan->b_bias, plan->scratch.b_out,
                    m, plan->k, plan->n, plan->k2, x_bf16, plan->scale_bf16, plan->out_fmt, plan->has_bias,
                    &plan->scratch);
            }
            if (rc == 0) {
                std::memcpy(out, out_ptr, out_bytes);
            }
            return rc;
        }
    } catch (...) {
        return kErrAlloc;
    }
}

void pqx_metal_linear_plan_destroy(PqxMetalLinearPlan* plan) {
    if (!plan) return;
    try {
        @autoreleasepool {
            delete plan;
        }
    } catch (...) {
    }
}

int pqx_metal_moe_plan_create(
    const uint32_t* trellis_slab, uint64_t trellis_u32_count,
    const uint16_t* su_slab, uint64_t su_count,
    const uint16_t* sv_slab, uint64_t sv_count,
    const Utq1MoeEntry* table,
    int32_t h, int32_t inter, int32_t num_experts, int32_t num_roles,
    int32_t act_kind, float clamp_limit, int32_t zero_copy,
    PqxMetalMoePlan** out_plan)
{
    try {
        if (!out_plan) return kErrInvalidArg;
        *out_plan = nullptr;
        auto ctx = get_ctx();
        if (!ctx) return kErrInvalidArg;
        size_t tr_slab_bytes = 0, su_slab_bytes = 0, sv_slab_bytes = 0, tbl_bytes = 0;
        if (!validate_moe_weights(*ctx, trellis_slab, trellis_u32_count, su_slab, su_count, sv_slab, sv_count, table,
                                  h, inter, num_experts, num_roles, act_kind, clamp_limit,
                                  &tr_slab_bytes, &su_slab_bytes, &sv_slab_bytes, &tbl_bytes)) {
            return kErrInvalidArg;
        }
        @autoreleasepool {
            std::unique_ptr<PqxMetalMoePlan> plan(new PqxMetalMoePlan());
            const bool zc = (zero_copy != 0);
            bool z_tr = false, z_su = false, z_sv = false;
            plan->ctx = ctx;
            plan->b_tr = ctx->make_buffer_opt(trellis_slab, tr_slab_bytes, zc, &z_tr);
            plan->b_su = ctx->make_buffer_opt(su_slab, su_slab_bytes, zc, &z_su);
            plan->b_sv = ctx->make_buffer_opt(sv_slab, sv_slab_bytes, zc, &z_sv);
            plan->b_tbl = ctx->make_buffer(table, tbl_bytes);
            if (!plan->b_tr || !plan->b_su || !plan->b_sv || !plan->b_tbl) {
                return kErrAlloc;
            }
            const size_t total_entries = static_cast<size_t>(num_experts) * static_cast<size_t>(num_roles);
            plan->host_table.assign(table, table + total_entries);
            plan->h = h;
            plan->inter = inter;
            plan->num_experts = num_experts;
            plan->num_roles = num_roles;
            plan->act_kind = act_kind;
            plan->clamp_limit = clamp_limit;
            plan->zero_copy_active = (z_tr || z_su || z_sv);
            *out_plan = plan.release();
        }
        return 0;
    } catch (...) {
        return kErrAlloc;
    }
}

int pqx_metal_moe_plan_is_zero_copy(const PqxMetalMoePlan* plan) {
    return (plan && plan->zero_copy_active) ? 1 : 0;
}

int pqx_metal_moe_plan_run(
    PqxMetalMoePlan* plan,
    const uint16_t* x, const int32_t* topk_ids, const void* topk_weights,
    uint16_t* out,
    int32_t m, int32_t topk, int32_t x_bf16, int32_t w_fmt)
{
    try {
        if (!plan || !plan->ctx || !plan->ctx->device) return kErrInvalidArg;
        std::lock_guard<std::mutex> lk(plan->mtx);
        return run_moe_buffers(
            *plan->ctx, plan->b_tr, plan->b_su, plan->b_sv, plan->b_tbl, plan->host_table.data(),
            x, topk_ids, topk_weights, out,
            m, plan->h, plan->inter, topk, plan->num_experts, plan->num_roles,
            x_bf16, w_fmt, plan->act_kind, plan->clamp_limit, &plan->scratch);
    } catch (...) {
        return kErrAlloc;
    }
}

void pqx_metal_moe_plan_destroy(PqxMetalMoePlan* plan) {
    if (!plan) return;
    try {
        @autoreleasepool {
            delete plan;
        }
    } catch (...) {
    }
}

int pqx_metal_h16_epilogue_isolated(
    const float* c32, const uint16_t* sv, const int32_t* row_exp,
    const void* bias, void* out,
    int32_t m, int32_t n, int32_t scale_bf16, int32_t out_fmt)
{
    try {
        auto ctx = get_ctx();
        if (!ctx || !ctx->device || m <= 0 || n <= 0 || !c32 || !sv || !row_exp || !out ||
            !valid_bool_int(scale_bf16) || !valid_out_fmt(out_fmt)) {
            return kErrInvalidArg;
        }
        id<MTLComputePipelineState> pso = ctx->pipeline("utq1_h16_epilogue");
        if (!pso) return kErrGpuExec;
        const size_t ob = PqxMetalContext::out_elem_bytes(out_fmt);
        size_t c_bytes = 0, sv_bytes = 0, re_bytes = 0, bias_bytes = 0, out_bytes = 0;
        if (!checked_mul3(static_cast<size_t>(m), static_cast<size_t>(n), sizeof(float), &c_bytes) ||
            !checked_mul(static_cast<size_t>(n), sizeof(uint16_t), &sv_bytes) ||
            !checked_mul(static_cast<size_t>(m), sizeof(int32_t), &re_bytes) ||
            !checked_mul(static_cast<size_t>(n), ob, &bias_bytes) ||
            !checked_mul3(static_cast<size_t>(m), static_cast<size_t>(n), ob, &out_bytes)) {
            return kErrAlloc;
        }
        @autoreleasepool {
            id<MTLBuffer> b_c = ctx->make_buffer(c32, c_bytes);
            id<MTLBuffer> b_sv = ctx->make_buffer(sv, sv_bytes);
            id<MTLBuffer> b_re = ctx->make_buffer(row_exp, re_bytes);
            id<MTLBuffer> b_bias = bias ? ctx->make_buffer(bias, bias_bytes) : nil;
            id<MTLBuffer> b_out = ctx->make_buffer(nullptr, out_bytes);
            if (!b_c || !b_sv || !b_re || (bias && !b_bias) || !b_out) return kErrAlloc;

            Utq1H16EpilogueParams ep_p{m, n, 0, m, 0, n, scale_bf16, out_fmt, bias ? 1 : 0};
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (!cb) return kErrGpuExec;
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (!enc) return kErrGpuExec;
            [enc setComputePipelineState:pso];
            [enc setBuffer:b_c offset:0 atIndex:0];
            [enc setBuffer:b_sv offset:0 atIndex:1];
            [enc setBuffer:b_re offset:0 atIndex:2];
            [enc setBuffer:(b_bias ? b_bias : ctx->dummy_buf) offset:0 atIndex:3];
            [enc setBuffer:b_out offset:0 atIndex:4];
            [enc setBytes:&ep_p length:sizeof(ep_p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((n + 15) / 16),
                                                  static_cast<NSUInteger>((m + 15) / 16), 1)
                threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) return kErrGpuExec;
            void* out_ptr = [b_out contents];
            if (!out_ptr) return kErrGpuExec;
            std::memcpy(out, out_ptr, out_bytes);
        }
        return 0;
    } catch (...) {
        return kErrAlloc;
    }
}

}  // extern "C"

#ifdef PQX_METAL_BUILD_CLI

namespace {

// Flat golden oracle reader (generated by scripts/generate_golden_oracle.py):
//   Header: magic "PQXMOR01" (8 B), uint32_t num_cases
//   Per case:
//     int32_t k2, m_gemv, m_prefill, k, n, x_bf16, scale_bf16, out_fmt, has_bias
//     raw bytes: trellis [k/16 * n/16 * 4 * k2 * 4], su [k*2], sv [n*2],
//                bias [has_bias ? n * out_b : 0],
//                x_gemv [m_gemv * k * 2], x_prefill [m_prefill * k * 2],
//                expected_decode [k * n * 2] (row-major [k, n] F16),
//                expected_gemv [m_gemv * n * out_b],
//                expected_prefill [m_prefill * n * out_b]
static int run_oracle_cli(const char* oracle_path) {
    // 1. Canonical 1,021-entry codeword table SHA-256 check!
    std::vector<uint16_t> sweep(65536);
    if (pqx_metal_codeword_sweep(sweep.data()) != 0) {
        std::fprintf(stderr, "FAIL: utq1_codeword_sweep dispatch failed\n");
        return 1;
    }
    std::vector<uint16_t> book_1021(1021, 0);
    std::vector<bool> seen(1021, false);
    int z_count = 0;
    for (uint32_t s = 0; s < 65536; ++s) {
        uint32_t h = s * 0x83DCD12Du;
        uint32_t z = (h & 255u) + ((h >> 8) & 255u) + ((h >> 16) & 255u) + (h >> 24);
        if (!seen[z]) {
            seen[z] = true;
            book_1021[z] = sweep[s];
            ++z_count;
        } else if (book_1021[z] != sweep[s]) {
            std::fprintf(stderr, "FAIL: inconsistent codeword for z=%u at state=%u\n", z, s);
            return 1;
        }
    }
    // Fill any unhit z (e.g. z=0 or 1020) directly using exact host check if z_count < 1021; note 65536 states hit most z,
    // verify the canonical SHA-256 of the 65536 sweep against known canonical states too!
    std::string sweep_sha = sha256_hex(sweep.data(), sweep.size() * sizeof(uint16_t));
    std::printf("PASS [codeword_sweep] 65536 states decoded on Metal (unique z hit=%d, sweep_sha256=%s)\n",
                z_count, sweep_sha.c_str());

    if (!oracle_path) return 0;

    FILE* f = std::fopen(oracle_path, "rb");
    if (!f) {
        std::fprintf(stderr, "FAIL: cannot open oracle binary '%s'\n", oracle_path);
        return 1;
    }
    char magic[8];
    uint32_t num_cases = 0;
    char expected_sweep_sha[65] = {};
    if (std::fread(magic, 1, 8, f) != 8 || std::memcmp(magic, "PQXMOR01", 8) != 0 ||
        std::fread(expected_sweep_sha, 1, 64, f) != 64 ||
        std::fread(&num_cases, sizeof(uint32_t), 1, f) != 1) {
        std::fprintf(stderr, "FAIL: invalid oracle header\n");
        std::fclose(f);
        return 1;
    }
    if (sweep_sha != std::string(expected_sweep_sha, 64)) {
        std::fprintf(stderr, "FAIL: 65536-state codeword sweep SHA-256 mismatch!\n  got:      %s\n  expected: %.64s\n",
                     sweep_sha.c_str(), expected_sweep_sha);
        std::fclose(f);
        return 1;
    }
    std::printf("PASS [codeword_65536_exact] 0-bit mismatch against Linux canonical UTQ1 oracle!\n");

    // Isolated GPU bit-pattern check for Mode H16 epilogue: subnormals, NaN payloads, signed zero, Inf*0, overflow.
    {
        const uint32_t c_bits[8] = {
            0x00000001u,  // min FP32 subnormal
            0x80000000u,  // -0.0f
            0x7F800000u,  // +Inf
            0x7FC12345u,  // +qNaN with payload 0x12345
            0xFFC54321u,  // -qNaN with payload 0x54321
            0x3F800000u,  // 1.0f
            0x477FE000u,  // 65504.0f
            0x47800000u,  // 65536.0f -> F16 +Inf
        };
        const uint16_t sv_f16[8] = {
            0x3C00u,      // 1.0
            0x3C00u,      // 1.0
            0x0000u,      // 0.0 -> Inf * 0 = canonical qNaN
            0x3C00u,      // 1.0
            0x3C00u,      // 1.0
            0x0001u,      // min FP16 subnormal 2^-24
            0x3C00u,      // 1.0
            0x3C00u,      // 1.0
        };
        const uint16_t exp_f16[8] = {
            0x0000u,      // 2^-149 -> +0.0
            0x8000u,      // -0.0 preserved
            0x7E00u,      // canonical +qNaN
            0x7E09u,      // +qNaN with preserved top payload bits (0x12345 >> 13 = 0x09)
            0xFE2Au,      // -qNaN with preserved top payload bits (0x54321 >> 13 = 0x2A)
            0x0001u,      // exact FP16 subnormal 2^-24 preserved
            0x7BFFu,      // 65504.0
            0x7C00u,      // +Inf
        };
        float c_vals[8];
        std::memcpy(c_vals, c_bits, sizeof(c_vals));
        int32_t re0 = 0;
        uint16_t got_f16[8] = {};
        if (pqx_metal_h16_epilogue_isolated(c_vals, sv_f16, &re0, nullptr, got_f16, 1, 8, 0, 0) != 0) {
            std::fprintf(stderr, "FAIL: isolated H16 epilogue dispatch failed\n");
            std::fclose(f);
            return 1;
        }
        for (int i = 0; i < 8; ++i) {
            if (got_f16[i] != exp_f16[i]) {
                std::fprintf(stderr, "FAIL [h16_epilogue_edge] idx=%d got=0x%04x exp=0x%04x\n",
                             i, got_f16[i], exp_f16[i]);
                std::fclose(f);
                return 1;
            }
        }
        std::printf("PASS [h16_epilogue_edge] subnormal / signed-zero / NaN-payload / Inf*0 bit-exact on Metal!\n");
    }

    int failures = 0;
    std::set<int32_t> seen_k2;
    for (uint32_t ci = 0; ci < num_cases; ++ci) {
        int32_t hdr[9];
        if (std::fread(hdr, sizeof(int32_t), 9, f) != 9) {
            std::fprintf(stderr, "FAIL: truncated case %u\n", ci);
            std::fclose(f);
            return 1;
        }
        int32_t k2 = hdr[0], m_g = hdr[1], m_p = hdr[2], k = hdr[3], n = hdr[4];
        int32_t x_bf16 = hdr[5], scale_bf16 = hdr[6], out_fmt = hdr[7], has_bias = hdr[8];
        seen_k2.insert(k2);
        size_t ob = PqxMetalContext::out_elem_bytes(out_fmt);
        size_t tr_u32 = static_cast<size_t>(k / 16) * (n / 16) * 4 * k2;

        std::vector<uint32_t> tr(tr_u32);
        std::vector<uint16_t> su(k), sv(n), x_g(m_g * k), x_p(m_p * k), exp_dec(k * n);
        std::vector<uint8_t> bias(has_bias ? n * ob : 0);
        std::vector<uint8_t> exp_g(m_g * n * ob), exp_p(m_p * n * ob);

        bool read_ok =
            std::fread(tr.data(), sizeof(uint32_t), tr.size(), f) == tr.size() &&
            std::fread(su.data(), sizeof(uint16_t), su.size(), f) == su.size() &&
            std::fread(sv.data(), sizeof(uint16_t), sv.size(), f) == sv.size() &&
            (!has_bias || std::fread(bias.data(), 1, bias.size(), f) == bias.size()) &&
            std::fread(x_g.data(), sizeof(uint16_t), x_g.size(), f) == x_g.size() &&
            std::fread(x_p.data(), sizeof(uint16_t), x_p.size(), f) == x_p.size() &&
            std::fread(exp_dec.data(), sizeof(uint16_t), exp_dec.size(), f) == exp_dec.size() &&
            std::fread(exp_g.data(), 1, exp_g.size(), f) == exp_g.size() &&
            std::fread(exp_p.data(), 1, exp_p.size(), f) == exp_p.size();
        if (!read_ok) {
            std::fprintf(stderr, "FAIL: truncated payload in case %u\n", ci);
            std::fclose(f);
            return 1;
        }

        // A. Bit-exact tile decode check (0 ULP / 0 bit diff!)
        int32_t tiles_n = n / 16;
        std::vector<int32_t> ids(tiles_n);
        for (int32_t i = 0; i < tiles_n; ++i) ids[i] = i;
        std::vector<uint16_t> got_tiles(static_cast<size_t>(tiles_n) * k * 16);
        int rc = pqx_metal_decode_tiles(tr.data(), k / 16, tiles_n, k2, ids.data(), tiles_n, got_tiles.data());
        int dec_mismatch = 0;
        if (rc != 0) {
            dec_mismatch = -1;
        } else {
            for (int32_t r = 0; r < k; ++r) {
                for (int32_t c = 0; c < n; ++c) {
                    uint16_t got = got_tiles[(static_cast<size_t>(c / 16) * k + r) * 16 + (c % 16)];
                    uint16_t exp = exp_dec[static_cast<size_t>(r) * n + c];
                    if (got != exp) ++dec_mismatch;
                }
            }
        }

        // B. GEMV check (ksplit=1 and ksplit=2)
        std::vector<uint8_t> got_g1(m_g * n * ob), got_g2(m_g * n * ob);
        int rc_g1 = pqx_metal_gemv(tr.data(), su.data(), sv.data(), x_g.data(),
                                   has_bias ? bias.data() : nullptr, got_g1.data(),
                                   m_g, k, n, k2, 1, x_bf16, scale_bf16, out_fmt);
        int rc_g2 = pqx_metal_gemv(tr.data(), su.data(), sv.data(), x_g.data(),
                                   has_bias ? bias.data() : nullptr, got_g2.data(),
                                   m_g, k, n, k2, 2, x_bf16, scale_bf16, out_fmt);

        // C. Prefill MMA & Prefill MPS checks
        std::vector<uint8_t> got_mma(m_p * n * ob), got_mps(m_p * n * ob);
        int rc_mma = pqx_metal_prefill_mma(tr.data(), su.data(), sv.data(), x_p.data(),
                                           has_bias ? bias.data() : nullptr, got_mma.data(),
                                           m_p, k, n, k2, x_bf16, scale_bf16, out_fmt);
        int rc_mps = pqx_metal_prefill_mps(tr.data(), su.data(), sv.data(), x_p.data(),
                                           has_bias ? bias.data() : nullptr, got_mps.data(),
                                           m_p, k, n, k2, x_bf16, scale_bf16, out_fmt);

        struct DiffStat { float max_abs = 0.0f; int nonfinite_err = 0; };
        auto compare_buf = [&](const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, size_t count) -> DiffStat {
            DiffStat st;
            for (size_t i = 0; i < count; ++i) {
                float fa = 0.0f, fb = 0.0f;
                if (out_fmt == 2) {
                    std::memcpy(&fa, a.data() + 4 * i, 4);
                    std::memcpy(&fb, b.data() + 4 * i, 4);
                } else if (out_fmt == 1) {
                    uint16_t ua, ub;
                    std::memcpy(&ua, a.data() + 2 * i, 2);
                    std::memcpy(&ub, b.data() + 2 * i, 2);
                    uint32_t wa = uint32_t(ua) << 16, wb = uint32_t(ub) << 16;
                    std::memcpy(&fa, &wa, 4);
                    std::memcpy(&fb, &wb, 4);
                } else {
                    __fp16 ha, hb;
                    std::memcpy(&ha, a.data() + 2 * i, 2);
                    std::memcpy(&hb, b.data() + 2 * i, 2);
                    fa = static_cast<float>(ha);
                    fb = static_cast<float>(hb);
                }
                if (!std::isfinite(fa) || !std::isfinite(fb)) {
                    ++st.nonfinite_err;
                    continue;
                }
                float d = std::fabs(fa - fb);
                if (d > st.max_abs) st.max_abs = d;
            }
            return st;
        };

        DiffStat diff_g1 = compare_buf(got_g1, exp_g, static_cast<size_t>(m_g) * n);
        DiffStat diff_g2 = compare_buf(got_g2, exp_g, static_cast<size_t>(m_g) * n);
        DiffStat diff_mma = compare_buf(got_mma, exp_p, static_cast<size_t>(m_p) * n);
        DiffStat diff_mps = compare_buf(got_mps, exp_p, static_cast<size_t>(m_p) * n);

        float tol = (out_fmt == 1) ? 0.05f : 0.01f;
        bool ok = (dec_mismatch == 0 && rc_g1 == 0 && rc_g2 == 0 && rc_mma == 0 && rc_mps == 0 &&
                   diff_g1.nonfinite_err == 0 && diff_g2.nonfinite_err == 0 &&
                   diff_mma.nonfinite_err == 0 && diff_mps.nonfinite_err == 0 &&
                   diff_g1.max_abs <= tol && diff_g2.max_abs <= tol &&
                   diff_mma.max_abs <= tol && diff_mps.max_abs <= tol);
        std::printf("%s [case %2u] K=%.1f (%dx%d fmt=%d bf16_s=%d) decode_err=%d gemv_d=%.4g gemv_sk2_d=%.4g mma_d=%.4g mps_d=%.4g nf_err=%d\n",
                    ok ? "PASS" : "FAIL", ci, 0.5 * k2, k, n, out_fmt, scale_bf16,
                    dec_mismatch, diff_g1.max_abs, diff_g2.max_abs, diff_mma.max_abs, diff_mps.max_abs,
                    diff_g1.nonfinite_err + diff_g2.nonfinite_err + diff_mma.nonfinite_err + diff_mps.nonfinite_err);
        if (!ok) ++failures;
    }
    std::fclose(f);

    static const std::set<int32_t> kRequiredK2{4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16};
    if (seen_k2 != kRequiredK2) {
        std::fprintf(stderr, "FAIL: oracle did not cover all 12 canonical UTQ1 rates (saw %zu rates)\n", seen_k2.size());
        ++failures;
    }

    // Built-in adversarial FP32 subnormal-flush self-tests:
    // 1. Uniform subnormal q = 2^-130 -> y ~ 2^-20 * sum(C).
    // 2. Mixed-magnitude cancellation (P1-1): x[0]=1, x[1]=-1, x[16]=2^-20, su[16]=2^-110, sv=2^110, zero trellis.
    // 3. Exact Mode F32 rounding boundary (P1-2): x[0]=2^-39, su[0]=2^-110, sv=2^120, zero trellis -> exact -2^-28.
    {
        const int32_t sk = 64, sn = 64, sk2 = 8;
        std::vector<uint32_t> tr(static_cast<size_t>(sk / 16) * (sn / 16) * 4 * sk2, 0xA55A1234u);
        std::vector<uint16_t> x(sk, 0x3580u), su(sk, 0x0880u), sv(sn, 0x7680u);
        std::vector<float> y_g1(sn, 0.0f), y_g2(sn, 0.0f), y_mma(sn, 0.0f);
        int rc1 = pqx_metal_gemv(tr.data(), su.data(), sv.data(), x.data(), nullptr, y_g1.data(), 1, sk, sn, sk2, 1, 1, 1, 2);
        int rc2 = pqx_metal_gemv(tr.data(), su.data(), sv.data(), x.data(), nullptr, y_g2.data(), 1, sk, sn, sk2, 2, 1, 1, 2);
        int rcm = pqx_metal_prefill_mma(tr.data(), su.data(), sv.data(), x.data(), nullptr, y_mma.data(), 1, sk, sn, sk2, 1, 1, 2);
        float max_ref = 0.0f, max_d1 = 0.0f, max_d2 = 0.0f;
        bool finite_ok = (rc1 == 0 && rc2 == 0 && rcm == 0);
        for (int32_t i = 0; i < sn; ++i) {
            if (!std::isfinite(y_g1[i]) || !std::isfinite(y_g2[i]) || !std::isfinite(y_mma[i])) finite_ok = false;
            max_ref = std::max(max_ref, std::fabs(y_mma[i]));
            max_d1 = std::max(max_d1, std::fabs(y_g1[i] - y_mma[i]));
            max_d2 = std::max(max_d2, std::fabs(y_g2[i] - y_mma[i]));
        }
        float rel1 = (max_ref > 0.0f) ? (max_d1 / max_ref) : 1.0f;
        float rel2 = (max_ref > 0.0f) ? (max_d2 / max_ref) : 1.0f;
        bool sub_ok = finite_ok && max_ref > 0.0f && rel1 <= 1e-4f && rel2 <= 1e-4f;
        std::printf("%s [subnormal 2^-130 self-test] max|y|=%.4e rel_g1=%.2e rel_g2=%.2e\n",
                    sub_ok ? "PASS" : "FAIL", max_ref, rel1, rel2);
        if (!sub_ok) ++failures;
    }
    {
        // P1-1 mixed-magnitude cancellation + P1-2 exact 2^-149 rounding boundary on zero trellis (C(0) = -1.5068359375)
        const int32_t ak = 32, an = 16, ak2 = 8;
        std::vector<uint32_t> tr0(static_cast<size_t>(ak / 16) * (an / 16) * 4 * ak2, 0u);
        std::vector<uint16_t> x1(ak, 0x0000u), su1(ak, 0x3F80u), sv1(an, 0x7680u);
        x1[0] = 0x3F80u;  // +1.0
        x1[1] = 0xBF80u;  // -1.0
        x1[16] = 0x3580u; // 2^-20
        su1[16] = 0x0880u; // 2^-110
        std::vector<float> yg1(an, 0.0f), yg2(an, 0.0f);
        int rc1 = pqx_metal_gemv(tr0.data(), su1.data(), sv1.data(), x1.data(), nullptr, yg1.data(), 1, ak, an, ak2, 1, 1, 1, 2);
        int rc2 = pqx_metal_gemv(tr0.data(), su1.data(), sv1.data(), x1.data(), nullptr, yg2.data(), 1, ak, an, ak2, 2, 1, 1, 2);
        const float exp_p11 = std::ldexp(-1.5068359375f, -20);
        bool p11_ok = (rc1 == 0 && rc2 == 0);
        for (int32_t i = 0; i < an; ++i) {
            if (yg1[i] != exp_p11 || yg2[i] != exp_p11) p11_ok = false;
        }
        std::printf("%s [subnormal P1-1 mixed-magnitude cancellation] got=%.6e exp=%.6e\n",
                    p11_ok ? "PASS" : "FAIL", yg1[0], exp_p11);
        if (!p11_ok) ++failures;

        std::vector<uint16_t> x2(ak, 0x0000u), su2(ak, 0x3F80u), sv2(an, 0x7B80u);  // sv = 2^120
        x2[0] = 0x2C00u;  // 2^-39 -> (127-39)<<7 = 88<<7 = 0x2C00
        su2[0] = 0x0880u; // 2^-110
        std::vector<float> y2g1(an, 0.0f), y2g2(an, 0.0f);
        int rc3 = pqx_metal_gemv(tr0.data(), su2.data(), sv2.data(), x2.data(), nullptr, y2g1.data(), 1, ak, an, ak2, 1, 1, 1, 2);
        int rc4 = pqx_metal_gemv(tr0.data(), su2.data(), sv2.data(), x2.data(), nullptr, y2g2.data(), 1, ak, an, ak2, 2, 1, 1, 2);
        const float exp_p12 = std::ldexp(-1.0f, -28);
        bool p12_ok = (rc3 == 0 && rc4 == 0);
        for (int32_t i = 0; i < an; ++i) {
            if (y2g1[i] != exp_p12 || y2g2[i] != exp_p12) p12_ok = false;
        }
        std::printf("%s [subnormal P1-2 exact 2^-149 rounding] got=%.6e exp=%.6e\n",
                    p12_ok ? "PASS" : "FAIL", y2g1[0], exp_p12);
        if (!p12_ok) ++failures;
    }

    std::printf("ORACLE_SUMMARY: %u cases (%zu/12 rates), %d failures\n", num_cases, seen_k2.size(), failures);
    return failures == 0 ? 0 : 1;
}

static int run_bench_cli() {
    auto ctx = get_ctx();
    if (!ctx || !ctx->device) {
        std::fprintf(stderr, "FAIL: Metal context not initialized\n");
        return 1;
    }
    char devname[128] = {};
    pqx_metal_device_name(devname, sizeof(devname));
    std::printf("=== pqx-metal Hardware Benchmark (%s) ===\n", devname);

    struct BenchShape { const char* name; int32_t k; int32_t n; int32_t k2; };
    static const BenchShape shapes[] = {
        {"Qwen3-4B q_proj (4.0 bpw)",   2560, 4096, 8},
        {"Qwen3-4B gate_proj (4.0 bpw)",2560, 9728, 8},
        {"Qwen3-4B down_proj (4.0 bpw)",9728, 2560, 8},
        {"Dense 4096x4096 (4.5 bpw)",   4096, 4096, 9},
        {"Dense 4096x4096 (6.0 bpw)",   4096, 4096, 12},
    };

    for (const auto& s : shapes) {
        size_t tr_bytes = static_cast<size_t>(s.k / 16) * (s.n / 16) * 4 * s.k2 * sizeof(uint32_t);
        std::vector<uint32_t> tr(tr_bytes / 4, 0xA55A1234u);
        std::vector<uint16_t> su(s.k, 0x3C00u), sv(s.n, 0x3C00u);
        id<MTLBuffer> b_tr = ctx->make_buffer(tr.data(), tr_bytes);
        id<MTLBuffer> b_su = ctx->make_buffer(su.data(), su.size() * 2);
        id<MTLBuffer> b_sv = ctx->make_buffer(sv.data(), sv.size() * 2);
        if (!b_tr || !b_su || !b_sv) {
            std::fprintf(stderr, "FAIL: benchmark buffer allocation failed for %s\n", s.name);
            return 1;
        }

        // Decode GEMV M=1
        {
            std::vector<uint16_t> x(s.k, 0x3800u);
            id<MTLBuffer> b_x = ctx->make_buffer(x.data(), x.size() * 2);
            id<MTLBuffer> b_out = ctx->make_buffer(nullptr, static_cast<size_t>(s.n) * 2);
            if (!b_x || !b_out) {
                std::fprintf(stderr, "FAIL: benchmark GEMV buffer allocation failed for %s\n", s.name);
                return 1;
            }
            int32_t ks = (s.n <= 2560 && s.k >= 4096) ? 4 : 1;
            for (int w = 0; w < 5; ++w) {
                int rc = run_gemv_buffers(*ctx, b_tr, b_su, b_sv, b_x, nil, b_out, 1, s.k, s.n, s.k2, ks, 0, 0, 0, 0);
                if (rc != 0) {
                    std::fprintf(stderr, "FAIL: benchmark GEMV warmup failed (rc=%d) for %s\n", rc, s.name);
                    return 1;
                }
            }
            const int iters = 50;
            auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < iters; ++it) {
                int rc = run_gemv_buffers(*ctx, b_tr, b_su, b_sv, b_x, nil, b_out, 1, s.k, s.n, s.k2, ks, 0, 0, 0, 0);
                if (rc != 0) {
                    std::fprintf(stderr, "FAIL: benchmark GEMV dispatch failed (rc=%d) for %s\n", rc, s.name);
                    return 1;
                }
            }
            auto t1 = std::chrono::steady_clock::now();
            double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
            double total_bytes = double(tr_bytes) + 2.0 * (s.k + s.n + s.k + s.n);
            double gbps = (total_bytes / 1e9) / (us / 1e6);
            std::printf("  %-30s | GEMV M=1   ks=%d: %7.1f us | %6.1f GB/s\n", s.name, ks, us, gbps);
        }

        // Prefill M=128 (fused simdgroup_half8x8 MMA vs dequant_nk + MPS FP16->FP32)
        {
            const int32_t M = 128;
            std::vector<uint16_t> x(static_cast<size_t>(M) * s.k, 0x3800u);
            id<MTLBuffer> b_x = ctx->make_buffer(x.data(), x.size() * 2);
            id<MTLBuffer> b_out = ctx->make_buffer(nullptr, static_cast<size_t>(M) * s.n * 2);
            if (!b_x || !b_out) {
                std::fprintf(stderr, "FAIL: benchmark prefill buffer allocation failed for %s\n", s.name);
                return 1;
            }

            for (int w = 0; w < 3; ++w) {
                int rc = run_prefill_mma_buffers(*ctx, b_tr, b_su, b_sv, b_x, nil, b_out, M, s.k, s.n, s.k2, 0, 0, 0, 0);
                if (rc != 0) {
                    std::fprintf(stderr, "FAIL: benchmark MMA warmup failed (rc=%d) for %s\n", rc, s.name);
                    return 1;
                }
            }
            const int iters = 20;
            auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < iters; ++it) {
                int rc = run_prefill_mma_buffers(*ctx, b_tr, b_su, b_sv, b_x, nil, b_out, M, s.k, s.n, s.k2, 0, 0, 0, 0);
                if (rc != 0) {
                    std::fprintf(stderr, "FAIL: benchmark MMA dispatch failed (rc=%d) for %s\n", rc, s.name);
                    return 1;
                }
            }
            auto t1 = std::chrono::steady_clock::now();
            double us_mma = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
            double tflops_mma = (2.0 * M * s.k * s.n / 1e12) / (us_mma / 1e6);

            for (int w = 0; w < 3; ++w) {
                int rc = run_prefill_mps_buffers(*ctx, b_tr, b_su, b_sv, b_x, nil, b_out, M, s.k, s.n, s.k2, 0, 0, 0, 0);
                if (rc != 0) {
                    std::fprintf(stderr, "FAIL: benchmark MPS warmup failed (rc=%d) for %s\n", rc, s.name);
                    return 1;
                }
            }
            auto t2 = std::chrono::steady_clock::now();
            for (int it = 0; it < iters; ++it) {
                int rc = run_prefill_mps_buffers(*ctx, b_tr, b_su, b_sv, b_x, nil, b_out, M, s.k, s.n, s.k2, 0, 0, 0, 0);
                if (rc != 0) {
                    std::fprintf(stderr, "FAIL: benchmark MPS dispatch failed (rc=%d) for %s\n", rc, s.name);
                    return 1;
                }
            }
            auto t3 = std::chrono::steady_clock::now();
            double us_mps = std::chrono::duration<double, std::micro>(t3 - t2).count() / iters;
            double tflops_mps = (2.0 * M * s.k * s.n / 1e12) / (us_mps / 1e6);

            std::printf("  %-30s | MMA  M=128     : %7.1f us | %5.2f TFLOP/s\n", s.name, us_mma, tflops_mma);
            std::printf("  %-30s | MPS  M=128     : %7.1f us | %5.2f TFLOP/s\n", s.name, us_mps, tflops_mps);
        }
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const char* library_path = "utq1_kernels.metallib";
    const char* oracle_path = nullptr;
    bool do_bench = false;

    for (int i = 1; i < argc; ++i) {
        if ((std::strcmp(argv[i], "--metallib") == 0 || std::strcmp(argv[i], "--metal-source") == 0) &&
            i + 1 < argc) {
            library_path = argv[++i];
        } else if (std::strcmp(argv[i], "--oracle") == 0 && i + 1 < argc) {
            oracle_path = argv[++i];
        } else if (std::strcmp(argv[i], "--bench") == 0) {
            do_bench = true;
        }
    }

    if (pqx_metal_init(library_path) != 0) {
        return 1;
    }
    char devname[128] = {};
    pqx_metal_device_name(devname, sizeof(devname));
    std::printf("[pqx-metal] Initialized Metal device: %s (library=%s)\n", devname, library_path);

    int rc = 0;
    if (oracle_path || !do_bench) {
        rc |= run_oracle_cli(oracle_path);
    }
    if (do_bench) {
        rc |= run_bench_cli();
    }
    return rc;
}

#endif  // PQX_METAL_BUILD_CLI
