// SPDX-License-Identifier: MIT
// Public C ABI for libpqx_metal.dylib (Apple Silicon Metal UTQ1 runtime).
// Exposes both one-shot calls and persistent UMA weight-buffer plan handles
// Persistent weight-plan handles with optional page-aligned zero-copy via newBufferWithBytesNoCopy.

#ifndef PQX_METAL_H
#define PQX_METAL_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Output/weight wire format codes (matches reference.py OUT_F16/OUT_BF16/OUT_F32).
#define PQX_METAL_FMT_F16  0
#define PQX_METAL_FMT_BF16 1
#define PQX_METAL_FMT_F32  2

// MoE activation codes (matches reference.py ACT_SILU/ACT_GELU_TANH/ACT_RELU2).
#define PQX_METAL_ACT_SILU      0
#define PQX_METAL_ACT_GELU_TANH 1
#define PQX_METAL_ACT_RELU2     2

// Linear execution mode codes for pqx_metal_linear_plan_run.
#define PQX_METAL_MODE_AUTO 0
#define PQX_METAL_MODE_GEMV 1
#define PQX_METAL_MODE_MMA  2
#define PQX_METAL_MODE_MPS  3

// Must match Utq1MoeEntry in utq1_kernels.metal byte-for-byte.
typedef struct Utq1MoeEntry {
    uint64_t trellis_off_u32;
    uint64_t su_off;
    uint64_t sv_off;
    int32_t k2;
    int32_t scale_bf16;
    int32_t kp;
    int32_t np;
} Utq1MoeEntry;

// Opaque persistent GPU weight-plan handles (eliminate per-call weight buffer alloc/copy).
typedef struct PqxMetalLinearPlan PqxMetalLinearPlan;
typedef struct PqxMetalMoePlan PqxMetalMoePlan;

// Runtime lifecycle & device discovery.
int pqx_metal_init(const char* library_path);
int pqx_metal_device_name(char* out_buf, int buf_len);

// Verification & one-shot execution API.
int pqx_metal_codeword_sweep(uint16_t* out_65536);

int pqx_metal_decode_tiles(
    const uint32_t* trellis, int32_t tiles_k, int32_t tiles_n, int32_t k2,
    const int32_t* ids, int32_t num_ids, uint16_t* out_f16);

int pqx_metal_gemv(
    const uint32_t* trellis, const uint16_t* su, const uint16_t* sv,
    const uint16_t* x, const void* bias, void* out,
    int32_t m, int32_t k, int32_t n, int32_t k2, int32_t ksplit,
    int32_t x_bf16, int32_t scale_bf16, int32_t out_fmt);

int pqx_metal_prefill_mma(
    const uint32_t* trellis, const uint16_t* su, const uint16_t* sv,
    const uint16_t* x, const void* bias, void* out,
    int32_t m, int32_t k, int32_t n, int32_t k2,
    int32_t x_bf16, int32_t scale_bf16, int32_t out_fmt);

int pqx_metal_prefill_mps(
    const uint32_t* trellis, const uint16_t* su, const uint16_t* sv,
    const uint16_t* x, const void* bias, void* out,
    int32_t m, int32_t k, int32_t n, int32_t k2,
    int32_t x_bf16, int32_t scale_bf16, int32_t out_fmt);

int pqx_metal_moe_decode(
    const uint32_t* trellis_slab, uint64_t trellis_u32_count,
    const uint16_t* su_slab, uint64_t su_count,
    const uint16_t* sv_slab, uint64_t sv_count,
    const Utq1MoeEntry* table,
    const uint16_t* x, const int32_t* topk_ids, const void* topk_weights,
    uint16_t* out,
    int32_t m, int32_t h, int32_t inter, int32_t topk,
    int32_t num_experts, int32_t num_roles,
    int32_t x_bf16, int32_t w_fmt, int32_t act_kind, float clamp_limit);

int pqx_metal_h16_epilogue_isolated(
    const float* c32, const uint16_t* sv, const int32_t* row_exp,
    const void* bias, void* out,
    int32_t m, int32_t n, int32_t scale_bf16, int32_t out_fmt);

// Persistent dense linear plan handle.
// When zero_copy != 0, Metal attempts newBufferWithBytesNoCopy for each page-aligned buffer
// whose starting address and byte length are multiples of getpagesize() and whose storage
// occupies a single contiguous VM region; unaligned buffers fall back cleanly to copying.
// pqx_metal_linear_plan_is_zero_copy(plan) returns 1 iff AT LEAST ONE weight/bias buffer was
// borrowed zero-copy; when 1, the caller MUST keep the trellis/su/sv/bias memory alive and
// immutable until pqx_metal_linear_plan_destroy(plan).
//
// Thread-safety & ownership contract:
//   - Concurrent pqx_metal_linear_plan_run() calls on the same handle are serialized internally
//     by a per-plan mutex.
//   - Callers MUST hold exclusive ownership when calling pqx_metal_linear_plan_destroy(plan)
//     (no concurrent _run or _is_zero_copy calls may be in flight during destruction).
//   - Each plan retains the Metal context captured at creation time; subsequent pqx_metal_init()
//     calls cannot invalidate live plans.
int pqx_metal_linear_plan_create(
    const uint32_t* trellis, const uint16_t* su, const uint16_t* sv,
    const void* bias,
    int32_t k, int32_t n, int32_t k2,
    int32_t scale_bf16, int32_t out_fmt, int32_t zero_copy,
    PqxMetalLinearPlan** out_plan);

int pqx_metal_linear_plan_is_zero_copy(const PqxMetalLinearPlan* plan);

int pqx_metal_linear_plan_run(
    PqxMetalLinearPlan* plan,
    const uint16_t* x, void* out,
    int32_t m, int32_t x_bf16, int32_t mode, int32_t ksplit);

void pqx_metal_linear_plan_destroy(PqxMetalLinearPlan* plan);

// Persistent MoE slab plan handle.
// Uploads or zero-copy wraps the packed expert slabs and descriptor table once at creation,
// reusing scratch buffers across calls. pqx_metal_moe_plan_is_zero_copy(plan) returns 1 iff
// AT LEAST ONE slab buffer was borrowed zero-copy (requires page-aligned address, page-multiple
// byte length, and a single contiguous VM region). Same lifetime, per-plan serialized execution,
// exclusive-ownership destruction, and captured-context guarantees apply.
int pqx_metal_moe_plan_create(
    const uint32_t* trellis_slab, uint64_t trellis_u32_count,
    const uint16_t* su_slab, uint64_t su_count,
    const uint16_t* sv_slab, uint64_t sv_count,
    const Utq1MoeEntry* table,
    int32_t h, int32_t inter, int32_t num_experts, int32_t num_roles,
    int32_t act_kind, float clamp_limit, int32_t zero_copy,
    PqxMetalMoePlan** out_plan);

int pqx_metal_moe_plan_is_zero_copy(const PqxMetalMoePlan* plan);

int pqx_metal_moe_plan_run(
    PqxMetalMoePlan* plan,
    const uint16_t* x, const int32_t* topk_ids, const void* topk_weights,
    uint16_t* out,
    int32_t m, int32_t topk, int32_t x_bf16, int32_t w_fmt);

void pqx_metal_moe_plan_destroy(PqxMetalMoePlan* plan);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // PQX_METAL_H
