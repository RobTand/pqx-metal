# SPDX-License-Identifier: MIT
"""Track 1: Native Apple Silicon MLX backend for PQX v1.0 UTQ1 via mx.fast.metal_kernel.

Zero Xcode/CMake build step required on macOS — works out of the box with `pip install mlx`.
Provides:
  - utq1_codeword_sweep_mlx(): Hardware Metal verification of all 65,536 UTQ1 states (0-bit drift).
  - utq1_decode_tiles_mlx(): Bit-exact tile decode across all 12 rates (2.0..8.0 bpw).
  - utq1_gemv_mlx(): Bandwidth-saturated UMA SIMD-group decode GEMV (M = 1..8, Mode F32, auto split-K).
  - utq1_dequant_nk_mlx() + utq1_row_exp_mlx() + utq1_h16_epilogue_mlx(): Coalesced dequant + exact Mode H16 epilogue.
  - utq1_prefill_mlx(mode='auto'|'mpp'|'mma'|'dequant_matmul'): Mode H16 prefill supporting Metal 4 MPP Neural Accelerators (auto-probed via has_metal4_mpp_mlx()), double-pumped simdgroup_half8x8 MMA (8 KB union SMEM), and dequantized FP32 matmul.
  - Utq1Linear (mlx.nn.Module): Drop-in quantized linear layer (F16/BF16, optional bias, mixed rates, prefill_mode='auto').
  - Utq1MoE (mlx.nn.Module): Fused routed-expert MoE on Unified Memory with 100% on-device GPU routing (zero host syncs).
"""

from __future__ import annotations

import math
import warnings
from functools import lru_cache
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .reference import (
    ACT_GELU_TANH,
    ACT_RELU2,
    ACT_SILU,
    OUT_BF16,
    OUT_F16,
    OUT_F32,
    utq1_moe_is_h16,
    validate_k2,
)

try:
    import mlx.core as mx
    import mlx.nn as nn

    HAS_MLX = True
except Exception:  # pragma: no cover - Linux verification has no MLX
    mx = None
    nn = None
    HAS_MLX = False


def _require_mlx() -> None:
    if not HAS_MLX:
        raise RuntimeError(
            "MLX is not installed in this Python environment. "
            "On Apple Silicon macOS, install with: pip install mlx"
        )


# Shared Metal Shading Language helper header injected into mx.fast.metal_kernel
UTQ1_MLX_HEADER = r"""
#include <metal_simdgroup_matrix>

// Disable implicit FP contraction (a*b + c -> FMA) so SwiGLU, scale products, and MoE weighted
// reductions match IEEE-754 separate-rounding semantics bit-for-bit. Explicit fma() calls remain fused.
#pragma METAL fp contract(off)

constant uint kUtqHashM = 0x83DCD12Du;
constant int kUtqThreads = 256;
constant int kUtqSimdGroups = 8;
constant int kUtqGroupCols = 64;

inline float utq1_bf16_to_f32(ushort h) {
    return as_type<float>(uint(h) << 16u);
}

inline float utq1_f16_to_f32(ushort h) {
    return float(as_type<half>(h));
}

inline float utq1_h2f(ushort h, int is_bf16) {
    return is_bf16 ? utq1_bf16_to_f32(h) : utq1_f16_to_f32(h);
}

inline ushort utq1_f32_to_bf16(float f) {
    uint u = as_type<uint>(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return ushort(0x7FC0u);
    return ushort((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
}

inline ushort utq1_f32_to_f16(float f) {
    uint u = as_type<uint>(f);
    uint a = u & 0x7FFFFFFFu;
    uint sign = (u >> 16u) & 0x8000u;
    uint h;
    if (a > 0x7F800000u) {
        h = 0x7E00u;
    } else if (a >= 0x477FF000u) {
        h = 0x7C00u;
    } else if (a >= 0x38800000u) {
        uint r = a - 0x38000000u;
        h = (r + 0x0FFFu + ((r >> 13u) & 1u)) >> 13u;
    } else if (a <= 0x33000000u) {
        h = 0u;
    } else {
        uint shift = 126u - (a >> 23u);
        uint m = (a & 0x007FFFFFu) | 0x00800000u;
        uint q = m >> shift;
        uint rem = m & ((1u << shift) - 1u);
        uint half_bit = 1u << (shift - 1u);
        h = q + ((rem > half_bit || (rem == half_bit && (q & 1u))) ? 1u : 0u);
    }
    return ushort(sign | h);
}

inline int utq1_floor_log2(uint abs_bits) {
    int ex = int(abs_bits >> 23u);
    if (ex != 0) return ex - 127;
    uint m = abs_bits & 0x7FFFFFu;
    int lz = int(clz(m)) - 9;
    return -127 - lz;
}

inline float utq1_pow2(int e) {
    return as_type<float>(uint(e + 127) << 23u);
}

template <int EB, int P, int BIAS>
inline uint utq1_h16_exact_finite(uint sb, uint vb, int row_e) {
    constexpr uint EMAX = (1u << EB) - 1u;
    uint sign = ((sb ^ vb) >> 31u) << (EB + P);
    uint s_abs = sb & 0x7FFFFFFFu;
    uint v_abs = vb & 0x7FFFFFFFu;
    uint s_exp = s_abs >> 23u;
    uint v_exp = v_abs >> 23u;

    int es = int(s_exp) - 127;
    uint ms = (s_abs & 0x7FFFFFu) | 0x800000u;
    if (s_exp == 0u) {
        uint sm = s_abs & 0x7FFFFFu;
        int lz = int(clz(sm)) - 8;
        es = -126 - lz;
        ms = sm << uint(lz);
    }
    int ev = int(v_exp) - 127;
    uint mv = (v_abs & 0x7FFFFFu) | 0x800000u;
    if (v_exp == 0u) {
        uint vm = v_abs & 0x7FFFFFu;
        int lz = int(clz(vm)) - 8;
        ev = -126 - lz;
        mv = vm << uint(lz);
    }

    ulong prod = ulong(ms) * ulong(mv);
    int e_tot = es + ev + row_e;
    if (prod >= (1ul << 47u)) {
        ++e_tot;
    } else {
        prod <<= 1u;
    }
    int te = e_tot + BIAS;
    if (te >= int(EMAX)) return sign | (EMAX << P);

    ulong sig;
    int shift;
    uint base;
    if (te < 1) {
        sig = prod;
        shift = (47 - P) + (1 - te);
        base = 0u;
        if (shift >= 49) return sign;
    } else {
        sig = prod & ((1ul << 47u) - 1ul);
        shift = 47 - P;
        base = uint(te) << P;
    }
    ulong half_bit = 1ul << uint(shift - 1);
    ulong rem = sig & ((half_bit << 1u) - 1ul);
    uint r = base + uint(sig >> uint(shift));
    r += (rem > half_bit || (rem == half_bit && (r & 1u))) ? 1u : 0u;
    return sign | r;
}

template <int EB, int P, int BIAS>
inline uint utq1_h16_elem(float s, float sv, int row_e) {
    constexpr uint EMAX = (1u << EB) - 1u;
    uint sb = as_type<uint>(s);
    uint vb = as_type<uint>(sv);
    uint sa = sb & 0x7FFFFFFFu;
    uint va = vb & 0x7FFFFFFFu;
    if (sa != 0u && va != 0u && sa < 0x7F800000u && va < 0x7F800000u) {
        return utq1_h16_exact_finite<EB, P, BIAS>(sb, vb, row_e);
    }
    bool s_nan = sa > 0x7F800000u;
    bool v_nan = va > 0x7F800000u;
    bool s_inf = sa == 0x7F800000u;
    bool v_inf = va == 0x7F800000u;
    bool s_zero = sa == 0u;
    bool v_zero = va == 0u;
    if (s_nan) {
        uint qnan_sign = (sb >> 31u) << (EB + P);
        uint payload = (sa & 0x7FFFFFu) >> uint(23 - P);
        return qnan_sign | (EMAX << P) | (1u << (P - 1)) | payload;
    }
    if (v_nan) {
        uint qnan_sign = (vb >> 31u) << (EB + P);
        uint payload = (va & 0x7FFFFFu) >> uint(23 - P);
        return qnan_sign | (EMAX << P) | (1u << (P - 1)) | payload;
    }
    if ((s_inf && v_zero) || (v_inf && s_zero)) {
        return (EMAX << P) | (1u << (P - 1));
    }
    uint sign = ((sb ^ vb) >> 31u) << (EB + P);
    if (s_inf || v_inf) return sign | (EMAX << P);
    return sign;
}

inline bool utq1_flush_proof(uint u) {
    return (u & 0x7F800000u) != 0u || (u & 0x007FFFFFu) == 0u;
}

inline bool utq1_flush_clear(uint u) {
    return (u & 0x7F800000u) >= 0x01000000u;
}

inline float utq1_fmul_ieee(float a, float b) {
    float p = a * b;
    uint ua = as_type<uint>(a);
    uint ub = as_type<uint>(b);
    uint up = as_type<uint>(p);
    if (utq1_flush_proof(ua) && utq1_flush_proof(ub) &&
        (utq1_flush_clear(up) || (ua & 0x7FFFFFFFu) == 0u || (ub & 0x7FFFFFFFu) == 0u)) {
        return p;
    }
    return as_type<float>(utq1_h16_elem<8, 23, 127>(a, b, 0));
}

inline float utq1_ldexp_pos_exact(float q, int shift) {
    if (shift <= 0) return q;
    uint u = as_type<uint>(q);
    uint a = u & 0x7FFFFFFFu;
    if (a == 0u || a >= 0x7F800000u) return q;
    uint sign = u & 0x80000000u;
    uint exp = a >> 23u;
    int e;
    uint m;
    if (exp == 0u) {
        uint sm = a & 0x7FFFFFu;
        int lz = int(clz(sm)) - 8;
        e = 1 - lz;
        m = (sm << uint(lz)) & 0x7FFFFFu;
    } else {
        e = int(exp);
        m = a & 0x7FFFFFu;
    }
    int ne = e + shift;
    if (ne >= 255) return as_type<float>(sign | 0x7F800000u);
    if (ne <= 0) {
        uint full = m | 0x800000u;
        uint rshift = uint(1 - ne);
        if (rshift >= 24u) return as_type<float>(sign);
        return as_type<float>(sign | (full >> rshift));
    }
    return as_type<float>(sign | (uint(ne) << 23u) | m);
}

inline ushort utq1_scale_pow2_to_f16(float q, int e) {
    uint uq = as_type<uint>(q);
    uint aq = uq & 0x7FFFFFFFu;
    if (aq == 0u || aq >= 0x7F800000u) {
        return utq1_f32_to_f16(q);
    }
    return ushort(utq1_h16_exact_finite<5, 10, 15>(uq, 0x3F800000u, -e));
}

inline ushort utq1_h16_elem_16(float s, float sv, int row_e, int is_bf16) {
    return is_bf16 ? ushort(utq1_h16_elem<8, 7, 127>(s, sv, row_e))
                   : ushort(utq1_h16_elem<5, 10, 15>(s, sv, row_e));
}

inline float utq1_h16_elem_f32(float s, float sv, int row_e) {
    return as_type<float>(utq1_h16_elem<8, 23, 127>(s, sv, row_e));
}

inline uint utq1_pair_needs_ieee(float xv, float suv) {
    uint ux = as_type<uint>(xv) & 0x7FFFFFFFu;
    uint us = as_type<uint>(suv) & 0x7FFFFFFFu;
    uint ex = ux >> 23u;
    uint es = us >> 23u;
    bool x_nz = (ux != 0u);
    bool s_nz = (us != 0u);
    if ((x_nz && ex == 0u) || (s_nz && es == 0u)) return 1u;
    if (x_nz && s_nz && ex < 255u && es < 255u && (ex + es) < 184u) return 1u;
    return 0u;
}

inline float utq1_fadd_ieee(float a, float b) {
    uint ua = as_type<uint>(a);
    uint ub = as_type<uint>(b);
    float s = a + b;
    uint us = as_type<uint>(s);
    if (utq1_flush_proof(ua) && utq1_flush_proof(ub) &&
        (utq1_flush_clear(us) || ((ua & 0x7FFFFFFFu) == 0u && (ub & 0x7FFFFFFFu) == 0u) ||
         ((ua ^ ub) == 0x80000000u && (ua & 0x7FFFFFFFu) < 0x7F800000u))) {
        return s;
    }
    uint aa = ua & 0x7FFFFFFFu;
    uint ab = ub & 0x7FFFFFFFu;
    if (aa >= 0x7F800000u || ab >= 0x7F800000u) return s;
    if (aa == 0u) return (ab == 0u) ? s : b;
    if (ab == 0u) return a;
    if (aa < 0x5D800000u && ab < 0x5D800000u) {
        float sum64 = utq1_ldexp_pos_exact(a, 64) + utq1_ldexp_pos_exact(b, 64);
        return utq1_h16_elem_f32(sum64, 1.0f, -64);
    }
    return (aa > ab) ? a : b;
}

inline uint utq1_fshr(uint lo, uint hi, uint n) {
    uint s = n & 31u;
    return (s == 0u) ? lo : ((lo >> s) | (hi << (32u - s)));
}

inline half2 utq1_cw2(uint s0, uint s1) {
    uint h0 = s0 * kUtqHashM;
    uint h1 = s1 * kUtqHashM;
    ushort a0 = ushort(0x6400u + (h0 & 0xFFu) + ((h0 >> 8u) & 0xFFu) + ((h0 >> 16u) & 0xFFu) + (h0 >> 24u));
    ushort a1 = ushort(0x6400u + (h1 & 0xFFu) + ((h1 >> 8u) & 0xFFu) + ((h1 >> 16u) & 0xFFu) + (h1 >> 24u));
    half2 a = as_type<half2>(ushort2(a0, a1));
    const half2 g   = half2(as_type<half>(ushort(0x16EEu)));
    const half2 b   = half2(as_type<half>(ushort(0xC131u)));
    const half2 one = half2(as_type<half>(ushort(0x3C00u)));
    half2 t = fma(a, g, b);
    half2 t2p1 = fma(t, t, one);
    return t * t2p1;
}

inline uint utq1_h2bits(half2 h) { return as_type<uint>(h); }

inline uint utq1_ring_window_dev(device const uint* tile, int k2, int p) {
    uint words = uint(4 * k2);
    uint end = uint(((p + 1) * k2) >> 1);
    uint cur = (end - 1u) >> 5u;
    uint prev = (cur == 0u) ? (words - 1u) : (cur - 1u);
    uint sh = (32u - (end & 31u)) & 31u;
    return utq1_fshr(tile[cur], tile[prev], sh) & 0xFFFFu;
}

inline void utq1_lane_cw_dev(device const uint* tile, int k2, int lane, thread half2 (&cw)[4]) {
    int p0 = 8 * lane;
    cw[0] = utq1_cw2(utq1_ring_window_dev(tile, k2, p0 + 0), utq1_ring_window_dev(tile, k2, p0 + 1));
    cw[1] = utq1_cw2(utq1_ring_window_dev(tile, k2, p0 + 2), utq1_ring_window_dev(tile, k2, p0 + 3));
    cw[2] = utq1_cw2(utq1_ring_window_dev(tile, k2, p0 + 4), utq1_ring_window_dev(tile, k2, p0 + 5));
    cw[3] = utq1_cw2(utq1_ring_window_dev(tile, k2, p0 + 6), utq1_ring_window_dev(tile, k2, p0 + 7));
}

inline void utq1_span_load_align_tg(threadgroup const uint* tile, int k2, int c, thread uint (&v)[9]) {
    int first = (c * k2) >> 1;
    int wrap = (c != 0) ? (first - 1) : (4 * k2 - 1);
    int w_cnt = ((k2 & 1) == 0) ? (k2 / 2 + 1) : ((k2 + 3) / 2);
    uint u[10];
    u[0] = tile[wrap];
    for (int m = 0; m < w_cnt - 1; ++m) u[m + 1] = tile[first + m];
    if ((k2 & 1) == 0) {
        for (int m = 0; m < w_cnt; ++m) v[m] = u[m];
    } else {
        uint sh16 = 16u - 16u * uint(c & 1);
        for (int m = 0; m < w_cnt - 1; ++m) v[m] = utq1_fshr(u[m + 1], u[m], sh16);
    }
}

inline uint utq1_span_win(thread const uint (&v)[9], int k2, int j) {
    uint e = uint(((k2 & 1) == 0 ? 32 : 16) + (((j + 1) * k2) >> 1));
    uint m = (e - 1u) >> 5u;
    uint sh = (32u - (e & 31u)) & 31u;
    if (sh <= 16u) return (v[m] >> sh) & 0xFFFFu;
    return utq1_fshr(v[m], v[m - 1u], sh) & 0xFFFFu;
}

// Compile-time K2 specializations (pure C++14 / MSL 3.1): keep v[9] / u[10] 100% scalarized in GPU registers (zero UMA stack spills!).
template <int K2, bool IsEven = ((K2 & 1) == 0)>
struct Utq1SpanLoader;

template <int K2>
struct Utq1SpanLoader<K2, true> {
    static inline void load(threadgroup const uint* tile, int c, thread uint (&v)[9]) {
        constexpr int W_CNT = K2 / 2 + 1;
        int first = (c * K2) >> 1;
        int wrap = (c != 0) ? (first - 1) : (4 * K2 - 1);
        v[0] = tile[wrap];
        #pragma unroll
        for (int m = 0; m < W_CNT - 1; ++m) v[m + 1] = tile[first + m];
    }
};

template <int K2>
struct Utq1SpanLoader<K2, false> {
    static inline void load(threadgroup const uint* tile, int c, thread uint (&v)[9]) {
        constexpr int W_CNT = (K2 + 3) / 2;
        int first = (c * K2) >> 1;
        int wrap = (c != 0) ? (first - 1) : (4 * K2 - 1);
        uint u[10];
        u[0] = tile[wrap];
        #pragma unroll
        for (int m = 0; m < W_CNT - 1; ++m) u[m + 1] = tile[first + m];
        uint sh16 = 16u - 16u * uint(c & 1);
        #pragma unroll
        for (int m = 0; m < W_CNT - 1; ++m) v[m] = utq1_fshr(u[m + 1], u[m], sh16);
    }
};

template <int K2>
inline void utq1_span_load_align_tg_t(threadgroup const uint* tile, int c, thread uint (&v)[9]) {
    Utq1SpanLoader<K2>::load(tile, c, v);
}

template <uint M, uint SH, bool Direct = (SH <= 16u)>
struct Utq1SpanWin;

template <uint M, uint SH>
struct Utq1SpanWin<M, SH, true> {
    static inline uint extract(thread const uint (&v)[9]) {
        return (v[M] >> SH) & 0xFFFFu;
    }
};

template <uint M, uint SH>
struct Utq1SpanWin<M, SH, false> {
    static inline uint extract(thread const uint (&v)[9]) {
        return utq1_fshr(v[M], v[M - 1u], SH) & 0xFFFFu;
    }
};

template <int K2, int J>
inline uint utq1_span_win_t(thread const uint (&v)[9]) {
    constexpr uint e = uint(((K2 & 1) == 0 ? 32 : 16) + (((J + 1) * K2) >> 1));
    constexpr uint m = (e - 1u) >> 5u;
    constexpr uint sh = (32u - (e & 31u)) & 31u;
    return Utq1SpanWin<m, sh>::extract(v);
}

template <int K2>
inline uint utq1_ring_window_tg_t(threadgroup const uint* tile, int p) {
    constexpr uint words = uint(4 * K2);
    uint end = uint(((p + 1) * K2) >> 1);
    uint cur = (end - 1u) >> 5u;
    uint prev = (cur == 0u) ? (words - 1u) : (cur - 1u);
    uint sh = (32u - (end & 31u)) & 31u;
    return utq1_fshr(tile[cur], tile[prev], sh) & 0xFFFFu;
}

template <int K2>
inline void utq1_lane_cw_tg_t(threadgroup const uint* tile, int lane, thread half2 (&cw)[4]) {
    int p0 = 8 * lane;
    cw[0] = utq1_cw2(utq1_ring_window_tg_t<K2>(tile, p0 + 0), utq1_ring_window_tg_t<K2>(tile, p0 + 1));
    cw[1] = utq1_cw2(utq1_ring_window_tg_t<K2>(tile, p0 + 2), utq1_ring_window_tg_t<K2>(tile, p0 + 3));
    cw[2] = utq1_cw2(utq1_ring_window_tg_t<K2>(tile, p0 + 4), utq1_ring_window_tg_t<K2>(tile, p0 + 5));
    cw[3] = utq1_cw2(utq1_ring_window_tg_t<K2>(tile, p0 + 6), utq1_ring_window_tg_t<K2>(tile, p0 + 7));
}

template <int K2, int Q>
inline void utq1_accum_1row_qtr(
    thread const uint (&v)[9],
    threadgroup const float (&q)[16],
    thread float& acc0,
    thread float& acc1)
{
    float2 f0 = float2(utq1_cw2(utq1_span_win_t<K2, 8 * Q + 0>(v), utq1_span_win_t<K2, 8 * Q + 1>(v)));
    float2 f1 = float2(utq1_cw2(utq1_span_win_t<K2, 8 * Q + 2>(v), utq1_span_win_t<K2, 8 * Q + 3>(v)));
    float2 f2 = float2(utq1_cw2(utq1_span_win_t<K2, 8 * Q + 4>(v), utq1_span_win_t<K2, 8 * Q + 5>(v)));
    float2 f3 = float2(utq1_cw2(utq1_span_win_t<K2, 8 * Q + 6>(v), utq1_span_win_t<K2, 8 * Q + 7>(v)));
    float q0 = q[4 * Q + 0], q1 = q[4 * Q + 1];
    float q8 = q[4 * Q + 2], q9 = q[4 * Q + 3];
    acc0 = fma(f0.x, q0, acc0); acc0 = fma(f0.y, q1, acc0);
    acc0 = fma(f1.x, q8, acc0); acc0 = fma(f1.y, q9, acc0);
    acc1 = fma(f2.x, q0, acc1); acc1 = fma(f2.y, q1, acc1);
    acc1 = fma(f3.x, q8, acc1); acc1 = fma(f3.y, q9, acc1);
}

template <int K2>
inline void utq1_accum_1row_tile_t(
    threadgroup const uint* tile,
    int c,
    threadgroup const float (&q)[16],
    thread float& acc0,
    thread float& acc1)
{
    uint v[9];
    utq1_span_load_align_tg_t<K2>(tile, c, v);
    utq1_accum_1row_qtr<K2, 0>(v, q, acc0, acc1);
    utq1_accum_1row_qtr<K2, 1>(v, q, acc0, acc1);
    utq1_accum_1row_qtr<K2, 2>(v, q, acc0, acc1);
    utq1_accum_1row_qtr<K2, 3>(v, q, acc0, acc1);
}

inline void utq1_accum_1row_tile_dispatch(
    threadgroup const uint* tile,
    int k2,
    int c,
    threadgroup const float (&q)[16],
    thread float& acc0,
    thread float& acc1)
{
    switch (k2) {
        case  4: utq1_accum_1row_tile_t< 4>(tile, c, q, acc0, acc1); break;
        case  5: utq1_accum_1row_tile_t< 5>(tile, c, q, acc0, acc1); break;
        case  6: utq1_accum_1row_tile_t< 6>(tile, c, q, acc0, acc1); break;
        case  7: utq1_accum_1row_tile_t< 7>(tile, c, q, acc0, acc1); break;
        case  8: utq1_accum_1row_tile_t< 8>(tile, c, q, acc0, acc1); break;
        case  9: utq1_accum_1row_tile_t< 9>(tile, c, q, acc0, acc1); break;
        case 10: utq1_accum_1row_tile_t<10>(tile, c, q, acc0, acc1); break;
        case 11: utq1_accum_1row_tile_t<11>(tile, c, q, acc0, acc1); break;
        case 12: utq1_accum_1row_tile_t<12>(tile, c, q, acc0, acc1); break;
        case 13: utq1_accum_1row_tile_t<13>(tile, c, q, acc0, acc1); break;
        case 14: utq1_accum_1row_tile_t<14>(tile, c, q, acc0, acc1); break;
        case 16: utq1_accum_1row_tile_t<16>(tile, c, q, acc0, acc1); break;
        default: break;
    }
}

inline void utq1_accum_1row_qtr_ieee(
    thread const uint (&v)[9],
    int k2,
    int qtr,
    threadgroup const float (&q)[16],
    thread float& acc0,
    thread float& acc1)
{
    int base = 8 * qtr;
    float2 f0 = float2(utq1_cw2(utq1_span_win(v, k2, base + 0), utq1_span_win(v, k2, base + 1)));
    float2 f1 = float2(utq1_cw2(utq1_span_win(v, k2, base + 2), utq1_span_win(v, k2, base + 3)));
    float2 f2 = float2(utq1_cw2(utq1_span_win(v, k2, base + 4), utq1_span_win(v, k2, base + 5)));
    float2 f3 = float2(utq1_cw2(utq1_span_win(v, k2, base + 6), utq1_span_win(v, k2, base + 7)));
    float w0[4] = {f0.x, f0.y, f1.x, f1.y};
    float w1[4] = {f2.x, f2.y, f3.x, f3.y};
    int qb = 4 * qtr;
    float a = acc0, b = acc1;
    #pragma clang loop unroll(disable)
    for (int s = 0; s < 4; ++s) {
        float qv = q[qb + s];
        a = utq1_fadd_ieee(a, utq1_fmul_ieee(w0[s], qv));
        b = utq1_fadd_ieee(b, utq1_fmul_ieee(w1[s], qv));
    }
    acc0 = a; acc1 = b;
}

inline void utq1_accum_1row_tile_ieee_dispatch(
    threadgroup const uint* tile,
    int k2,
    int c,
    threadgroup const float (&q)[16],
    thread float& acc0,
    thread float& acc1)
{
    uint v[9];
    utq1_span_load_align_tg(tile, k2, c, v);
    #pragma clang loop unroll(disable)
    for (int qtr = 0; qtr < 4; ++qtr) {
        utq1_accum_1row_qtr_ieee(v, k2, qtr, q, acc0, acc1);
    }
}

template <int ROWS, int K2, int Q>
inline void utq1_accum_rows_qtr(
    thread const uint (&v)[9],
    threadgroup const float (&q)[ROWS][16],
    thread float (&acc)[ROWS][2])
{
    float2 f0 = float2(utq1_cw2(utq1_span_win_t<K2, 8 * Q + 0>(v), utq1_span_win_t<K2, 8 * Q + 1>(v)));
    float2 f1 = float2(utq1_cw2(utq1_span_win_t<K2, 8 * Q + 2>(v), utq1_span_win_t<K2, 8 * Q + 3>(v)));
    float2 f2 = float2(utq1_cw2(utq1_span_win_t<K2, 8 * Q + 4>(v), utq1_span_win_t<K2, 8 * Q + 5>(v)));
    float2 f3 = float2(utq1_cw2(utq1_span_win_t<K2, 8 * Q + 6>(v), utq1_span_win_t<K2, 8 * Q + 7>(v)));
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        float q0 = q[r][4 * Q + 0], q1 = q[r][4 * Q + 1];
        float q8 = q[r][4 * Q + 2], q9 = q[r][4 * Q + 3];
        float a = acc[r][0], b = acc[r][1];
        a = fma(f0.x, q0, a); a = fma(f0.y, q1, a); a = fma(f1.x, q8, a); a = fma(f1.y, q9, a);
        b = fma(f2.x, q0, b); b = fma(f2.y, q1, b); b = fma(f3.x, q8, b); b = fma(f3.y, q9, b);
        acc[r][0] = a; acc[r][1] = b;
    }
}

template <int ROWS>
inline void utq1_accum_rows_qtr_ieee(
    thread const uint (&v)[9],
    int k2,
    int qtr,
    threadgroup const float (&q)[ROWS][16],
    thread float (&acc)[ROWS][2])
{
    int base = 8 * qtr;
    float2 f0 = float2(utq1_cw2(utq1_span_win(v, k2, base + 0), utq1_span_win(v, k2, base + 1)));
    float2 f1 = float2(utq1_cw2(utq1_span_win(v, k2, base + 2), utq1_span_win(v, k2, base + 3)));
    float2 f2 = float2(utq1_cw2(utq1_span_win(v, k2, base + 4), utq1_span_win(v, k2, base + 5)));
    float2 f3 = float2(utq1_cw2(utq1_span_win(v, k2, base + 6), utq1_span_win(v, k2, base + 7)));
    float w0[4] = {f0.x, f0.y, f1.x, f1.y};
    float w1[4] = {f2.x, f2.y, f3.x, f3.y};
    int qb = 4 * qtr;
    #pragma clang loop unroll(disable)
    for (int r = 0; r < ROWS; ++r) {
        float a = acc[r][0], b = acc[r][1];
        #pragma clang loop unroll(disable)
        for (int s = 0; s < 4; ++s) {
            float qv = q[r][qb + s];
            a = utq1_fadd_ieee(a, utq1_fmul_ieee(w0[s], qv));
            b = utq1_fadd_ieee(b, utq1_fmul_ieee(w1[s], qv));
        }
        acc[r][0] = a; acc[r][1] = b;
    }
}

inline int utq1_q_slot(int k) {
    return 4 * ((k & 7) >> 1) + 2 * (k >> 3) + (k & 1);
}

inline bool utq1_flt_bits(uint a, uint b) {
    int ka = ((a >> 31u) != 0u) ? -int(a & 0x7FFFFFFFu) : int(a);
    int kb = ((b >> 31u) != 0u) ? -int(b & 0x7FFFFFFFu) : int(b);
    return ka < kb;
}

inline bool utq1_fnan_bits(uint u) {
    return (u & 0x7FFFFFFFu) > 0x7F800000u;
}

inline float utq1_clamp_max_nan(float v, float hi) {
    uint u = as_type<uint>(v);
    if (utq1_fnan_bits(u)) return v;
    return utq1_flt_bits(as_type<uint>(hi), u) ? hi : v;
}

inline float utq1_clamp_nan(float v, float lo, float hi) {
    uint u = as_type<uint>(v);
    if (utq1_fnan_bits(u)) return v;
    if (utq1_flt_bits(u, as_type<uint>(lo))) return lo;
    return utq1_flt_bits(as_type<uint>(hi), u) ? hi : v;
}

inline float utq1_moe_exp(float t) {
    constexpr uint kExpMaxBits = 0x42B17217u;
    if (utq1_flt_bits(kExpMaxBits, as_type<uint>(t))) {
        return as_type<float>(0x7F800000u);
    }
    const float kLog2e   = 1.44269502162933349609375f;
    const float kLn2Hi   = 0.693359375f;
    const float kLn2Lo   = -2.12194440e-4f;
    const float kShifter = 12582912.0f;
    float kf = (t * kLog2e) + kShifter;
    int n = int(as_type<uint>(kf)) - int(as_type<uint>(kShifter));
    float nf = kf - kShifter;
    float r = (t - (nf * kLn2Hi)) - (nf * kLn2Lo);
    float p = 1.98412701e-4f;
    p = (p * r) + 1.38888892e-3f;
    p = (p * r) + 8.33333377e-3f;
    p = (p * r) + 4.16666679e-2f;
    p = (p * r) + 1.66666672e-1f;
    p = (p * r) + 0.5f;
    p = (p * r) + 1.0f;
    p = (p * r) + 1.0f;
    int n1 = n >> 1;
    int n2 = n - n1;
    return (p * utq1_pow2(n1)) * utq1_pow2(n2);
}

inline float utq1_moe_silu(float g) {
    constexpr uint kSigOneBits = 0x41851592u;
    uint ug = as_type<uint>(g);
    if (!utq1_flt_bits(ug, kSigOneBits)) return g;
    if ((ug & 0x7F800000u) <= 0x01000000u) return utq1_fmul_ieee(g, 0.5f);
    float denom = 1.0f + utq1_moe_exp(-g);
    return g / denom;
}

inline float utq1_moe_swiglu_one(float gv, float uv, float limit) {
    float g = gv;
    float u = uv;
    if ((as_type<uint>(limit) & 0x7FFFFFFFu) != 0u) {
        g = utq1_clamp_max_nan(g, limit);
        u = utq1_clamp_nan(u, -limit, limit);
    }
    float s = utq1_fnan_bits(as_type<uint>(g)) ? g : utq1_moe_silu(g);
    float v = utq1_fmul_ieee(s, u);
    return utq1_fnan_bits(as_type<uint>(v)) ? as_type<float>(0x7FC00000u) : v;
}

// Metal ABI Note (activation math):
//   - ACT_SILU uses bit-exact Cody-Waite polynomial exp() with #pragma METAL fp contract(off)
//     and flush-proof g * 0.5f for |g| < 2^-124.
//   - ACT_GELU_TANH matches CUDA/ROCm left-to-right inner association gv + (((0.044715f * gv) * gv) * gv)
//     with no FMA contraction and flush-proof utq1_fmul_ieee for 0.5f*gv and final up-scaling.
//   - ACT_RELU2 uses bitwise positive check and utq1_fmul_ieee.
inline float utq1_moe_act(float gv, float uv, int act_kind, float limit) {
    if (act_kind == 2) {
        uint ug = as_type<uint>(gv);
        if (utq1_fnan_bits(ug)) return gv;
        bool is_pos = ((ug & 0x80000000u) == 0u) && ((ug & 0x7FFFFFFFu) != 0u);
        return is_pos ? utq1_fmul_ieee(gv, gv) : 0.0f;
    }
    if (act_kind == 1) {
        uint ug = as_type<uint>(gv);
        if (utq1_fnan_bits(ug)) return gv;
        float half_g = utq1_fmul_ieee(0.5f, gv);
        float one_plus_t;
        if ((ug & 0x7F800000u) <= 0x31800000u) {
            one_plus_t = 1.0f;
        } else {
            float c3 = ((0.044715f * gv) * gv) * gv;
            float t = tanh(0.7978845608028654f * (gv + c3));
            one_plus_t = 1.0f + t;
        }
        return utq1_fmul_ieee(utq1_fmul_ieee(half_g, one_plus_t), uv);
    }
    return utq1_moe_swiglu_one(gv, uv, limit);
}

struct Utq1ScanSmem {
    uint unsafe[kUtqSimdGroups];
};

template <int ROWS, int K2 = 16>
union Utq1GemvSmem {
    struct {
        uint4 tiles[kUtqSimdGroups][4 * K2];
        float q[kUtqSimdGroups][ROWS][16];
    } stage;
    float red[kUtqSimdGroups][ROWS][kUtqGroupCols];
};
"""


def _gemv_source(rows: int, is_f32_out: bool, write_partials: bool, k2: int, subnorm_guard: bool) -> str:
    load_hi_pre0 = "if (lane + 32 < chunks) pre1 = src[long(kt) * kstride + lane + 32];" if 4 * k2 > 32 else ""
    load_hi_stg  = "if (lane + 32 < chunks) stage[lane + 32] = pre1;" if 4 * k2 > 32 else ""
    load_hi_nxt  = "if (lane + 32 < chunks) pre1 = src[long(nk) * kstride + lane + 32];" if 4 * k2 > 32 else ""
    if subnorm_guard:
        scan_decl = "threadgroup Utq1ScanSmem scan;\n    bool any_unsafe = false;"
        scan_block = """
    {
        uint local_unsafe = 0u;
        const int kk_begin = 16 * kt0;
        const int kk_end = 16 * kt1;
        for (int r = 0; r < ROWS; ++r) {
            if (row0 + r >= m) continue;
            device const ushort* xr = x + ulong(row0 + r) * ulong(k);
            for (int kk = kk_begin + int(tid); kk < kk_end; kk += kUtqThreads) {
                local_unsafe |= utq1_pair_needs_ieee(
                    utq1_h2f(xr[kk], x_bf16),
                    utq1_h2f(su[kk], scale_bf16));
            }
        }
        local_unsafe = simd_or(local_unsafe);
        if (lane == 0) scan.unsafe[sg] = local_unsafe;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint tg_unsafe = 0u;
        for (int w = 0; w < kUtqSimdGroups; ++w) tg_unsafe |= scan.unsafe[w];
        any_unsafe = (tg_unsafe != 0u);
    }
        """
        loop_block = f"""
    if (!any_unsafe) {{
        for (; kt < kt1; kt += kUtqSimdGroups) {{
            if (lane < chunks) stage[lane] = pre0;
            {load_hi_stg}
            for (int j = 0; j < NQ; ++j) {{
                int i = lane + 32 * j;
                int r = i >> 4;
                if (i < ROWS * 16) {{
                    sm.stage.q[sg][r][utq1_q_slot(i & 15)] =
                        (row0 + r < m) ? (utq1_h2f(qx[j], x_bf16) * utq1_h2f(qs[j], scale_bf16)) : 0.0f;
                }}
            }}
            int nk = kt + kUtqSimdGroups;
            if (nk < kt1) {{
                if (lane < chunks) pre0 = src[long(nk) * kstride + lane];
                {load_hi_nxt}
                for (int j = 0; j < NQ; ++j) {{
                    int i = lane + 32 * j;
                    int r = i >> 4;
                    int kk = 16 * nk + (i & 15);
                    if (i < ROWS * 16 && row0 + r < m) {{
                        qx[j] = x[long(row0 + r) * k + kk];
                        qs[j] = su[kk];
                    }}
                }}
            }}
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (t < ntiles) {{
                uint v[9];
                utq1_span_load_align_tg_t<K2>(tile, c, v);
                utq1_accum_rows_qtr<ROWS, K2, 0>(v, sm.stage.q[sg], acc);
                utq1_accum_rows_qtr<ROWS, K2, 1>(v, sm.stage.q[sg], acc);
                utq1_accum_rows_qtr<ROWS, K2, 2>(v, sm.stage.q[sg], acc);
                utq1_accum_rows_qtr<ROWS, K2, 3>(v, sm.stage.q[sg], acc);
            }}
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }}
    }} else {{
        for (; kt < kt1; kt += kUtqSimdGroups) {{
            if (lane < chunks) stage[lane] = pre0;
            {load_hi_stg}
            for (int j = 0; j < NQ; ++j) {{
                int i = lane + 32 * j;
                int r = i >> 4;
                if (i < ROWS * 16) {{
                    sm.stage.q[sg][r][utq1_q_slot(i & 15)] =
                        (row0 + r < m) ? utq1_fmul_ieee(utq1_h2f(qx[j], x_bf16), utq1_h2f(qs[j], scale_bf16)) : 0.0f;
                }}
            }}
            int nk = kt + kUtqSimdGroups;
            if (nk < kt1) {{
                if (lane < chunks) pre0 = src[long(nk) * kstride + lane];
                {load_hi_nxt}
                for (int j = 0; j < NQ; ++j) {{
                    int i = lane + 32 * j;
                    int r = i >> 4;
                    int kk = 16 * nk + (i & 15);
                    if (i < ROWS * 16 && row0 + r < m) {{
                        qx[j] = x[long(row0 + r) * k + kk];
                        qs[j] = su[kk];
                    }}
                }}
            }}
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (t < ntiles) {{
                uint v[9];
                utq1_span_load_align_tg(tile, K2, c, v);
                #pragma clang loop unroll(disable)
                for (int qtr = 0; qtr < 4; ++qtr) {{
                    utq1_accum_rows_qtr_ieee<ROWS>(v, K2, qtr, sm.stage.q[sg], acc);
                }}
            }}
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }}
    }}
        """
        red_stmt = """
        float s = 0.0f;
        if (!any_unsafe) {
            for (int w = 0; w < kUtqSimdGroups; ++w) s = s + sm.red[w][r][cc];
        } else {
            #pragma clang loop unroll(disable)
            for (int w = 0; w < kUtqSimdGroups; ++w) s = utq1_fadd_ieee(s, sm.red[w][r][cc]);
        }
        """
        y_expr = """
            float sv_f = utq1_h2f(sv[col], scale_bf16);
            float y = utq1_fmul_ieee(s, sv_f);
        """
        fadd_bias_f32 = "out[o] = has_bias ? utq1_fadd_ieee(y, bias[col]) : y;"
        fadd_bias_u16 = "float sum = utq1_fadd_ieee(utq1_h2f(v, out_bf16), utq1_h2f(bias[col], out_bf16));"
    else:
        scan_decl = ""
        scan_block = ""
        loop_block = f"""
    for (; kt < kt1; kt += kUtqSimdGroups) {{
        if (lane < chunks) stage[lane] = pre0;
        {load_hi_stg}
        for (int j = 0; j < NQ; ++j) {{
            int i = lane + 32 * j;
            int r = i >> 4;
            if (i < ROWS * 16) {{
                sm.stage.q[sg][r][utq1_q_slot(i & 15)] =
                    (row0 + r < m) ? (utq1_h2f(qx[j], 0) * utq1_h2f(qs[j], 0)) : 0.0f;
            }}
        }}
        int nk = kt + kUtqSimdGroups;
        if (nk < kt1) {{
            if (lane < chunks) pre0 = src[long(nk) * kstride + lane];
            {load_hi_nxt}
            for (int j = 0; j < NQ; ++j) {{
                int i = lane + 32 * j;
                int r = i >> 4;
                int kk = 16 * nk + (i & 15);
                if (i < ROWS * 16 && row0 + r < m) {{
                    qx[j] = x[long(row0 + r) * k + kk];
                    qs[j] = su[kk];
                }}
            }}
        }}
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (t < ntiles) {{
            uint v[9];
            utq1_span_load_align_tg_t<K2>(tile, c, v);
            utq1_accum_rows_qtr<ROWS, K2, 0>(v, sm.stage.q[sg], acc);
            utq1_accum_rows_qtr<ROWS, K2, 1>(v, sm.stage.q[sg], acc);
            utq1_accum_rows_qtr<ROWS, K2, 2>(v, sm.stage.q[sg], acc);
            utq1_accum_rows_qtr<ROWS, K2, 3>(v, sm.stage.q[sg], acc);
        }}
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }}
        """
        red_stmt = """
        float s = 0.0f;
        for (int w = 0; w < kUtqSimdGroups; ++w) s = s + sm.red[w][r][cc];
        """
        y_expr = "float y = s * utq1_h2f(sv[col], 0);"
        fadd_bias_f32 = "out[o] = has_bias ? utq1_fadd_ieee(y, bias[col]) : y;"
        fadd_bias_u16 = "float sum = utq1_fadd_ieee(utq1_h2f(v, out_bf16), utq1_h2f(bias[col], out_bf16));"

    store_stmt = (
        "out[ulong(z) * ulong(m) * ulong(n) + o] = s;"
        if write_partials
        else (
            f"""
            {y_expr}
            {fadd_bias_f32}
            """
            if is_f32_out
            else f"""
            {y_expr}
            ushort v = out_bf16 ? utq1_f32_to_bf16(y) : utq1_f32_to_f16(y);
            if (has_bias) {{
                {fadd_bias_u16}
                v = out_bf16 ? utq1_f32_to_bf16(sum) : utq1_f32_to_f16(sum);
            }}
            out[o] = v;
            """
        )
    )
    return f"""
    constexpr int ROWS = {rows};
    constexpr int K2 = {k2};
    threadgroup Utq1GemvSmem<ROWS, K2> sm;
    {scan_decl}
    const int m          = params[0];
    const int k          = params[1];
    const int n          = params[2];
    const int ksplit     = params[4];
    const int x_bf16     = params[5];
    const int scale_bf16 = params[6];
    const int out_bf16   = params[7];
    const int has_bias   = params[8];

    const uint tid = thread_index_in_threadgroup;
    const int sg   = int(tid >> 5u);
    const int lane = int(tid & 31u);
    const int c    = lane & 7;
    const int t    = lane >> 3;

    const int g    = int(threadgroup_position_in_grid.x);
    const int row0 = int(threadgroup_position_in_grid.y) * ROWS;
    const int z    = int(threadgroup_position_in_grid.z);
    const int col0 = g * kUtqGroupCols;
    if (col0 >= n) return;

    const int ntiles  = min((n - col0) / 16, 4);
    const int tiles_k = k / 16;
    const int tiles_n = n / 16;
    const int kt0     = int((long(tiles_k) * z) / ksplit);
    const int kt1     = int((long(tiles_k) * (z + 1)) / ksplit);
    {scan_block}

    const int chunks   = ntiles * K2;
    const long kstride = long(tiles_n) * K2;
    device const uint4* src = (device const uint4*)trellis + long(col0 / 16) * K2;
    threadgroup uint4* stage = sm.stage.tiles[sg];
    threadgroup const uint* tile = (threadgroup const uint*)(stage + t * K2);

    float acc[ROWS][2];
    for (int r = 0; r < ROWS; ++r) {{ acc[r][0] = 0.0f; acc[r][1] = 0.0f; }}

    constexpr int NQ = (ROWS * 16 + 31) / 32;
    uint4 pre0 = uint4(0u), pre1 = uint4(0u);
    ushort qx[NQ], qs[NQ];
    for (int j = 0; j < NQ; ++j) {{ qx[j] = 0u; qs[j] = 0u; }}

    int kt = kt0 + sg;
    if (kt < kt1) {{
        if (lane < chunks) pre0 = src[long(kt) * kstride + lane];
        {load_hi_pre0}
        for (int j = 0; j < NQ; ++j) {{
            int i = lane + 32 * j;
            int r = i >> 4;
            int kk = 16 * kt + (i & 15);
            if (i < ROWS * 16 && row0 + r < m) {{
                qx[j] = x[long(row0 + r) * k + kk];
                qs[j] = su[kk];
            }}
        }}
    }}
    {loop_block}

    threadgroup_barrier(mem_flags::mem_threadgroup);
    int col_loc = 16 * t + c;
    for (int r = 0; r < ROWS; ++r) {{
        sm.red[sg][r][col_loc]     = acc[r][0];
        sm.red[sg][r][col_loc + 8] = acc[r][1];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = int(tid); i < ROWS * kUtqGroupCols; i += kUtqThreads) {{
        int r = i / kUtqGroupCols;
        int cc = i % kUtqGroupCols;
        if (row0 + r >= m || cc >= ntiles * 16) continue;
        {red_stmt}
        int col = col0 + cc;
        ulong o = ulong(row0 + r) * ulong(n) + ulong(col);
        {store_stmt}
    }}
    """


@lru_cache(maxsize=None)
def _get_codeword_sweep_kernel():
    _require_mlx()
    return mx.fast.metal_kernel(
        name="utq1_mlx_codeword_sweep",
        input_names=["dummy"],
        output_names=["out"],
        header=UTQ1_MLX_HEADER,
        source="""
        uint tid = thread_position_in_grid.x;
        if (tid < 32768u) {
            out[tid] = utq1_h2bits(utq1_cw2(2u * tid, 2u * tid + 1u));
        }
        """,
    )


@lru_cache(maxsize=None)
def _get_decode_tiles_kernel():
    _require_mlx()
    return mx.fast.metal_kernel(
        name="utq1_mlx_decode_tiles",
        input_names=["trellis", "ids", "params"],
        output_names=["out"],
        header=UTQ1_MLX_HEADER,
        source="""
        int tiles_k = params[0];
        int tiles_n = params[1];
        int k2      = params[2];
        int num_ids = params[3];
        uint tid = thread_index_in_threadgroup;
        int lane = int(tid & 31u);
        int sg   = int(tid >> 5u);
        long w = long(threadgroup_position_in_grid.x) * kUtqSimdGroups + sg;
        if (w >= long(num_ids) * tiles_k) return;
        long g = w / tiles_k;
        int kt = int(w % tiles_k);
        int id = ids[g];
        device ushort* o = out + (g * tiles_k + kt) * 256L;
        int c = lane >> 2;
        int r = 2 * (lane & 3);
        uint v[4] = {0u, 0u, 0u, 0u};
        if (id >= 0 && id < tiles_n) {
            device const uint* tile = trellis + (long(kt) * tiles_n + id) * (4L * k2);
            half2 cw[4];
            utq1_lane_cw_dev(tile, k2, lane, cw);
            for (int i = 0; i < 4; ++i) v[i] = utq1_h2bits(cw[i]);
        }
        o[(r + 0) * 16 + c]     = ushort(v[0] & 0xFFFFu);
        o[(r + 1) * 16 + c]     = ushort(v[0] >> 16u);
        o[(r + 8) * 16 + c]     = ushort(v[1] & 0xFFFFu);
        o[(r + 9) * 16 + c]     = ushort(v[1] >> 16u);
        o[(r + 0) * 16 + c + 8] = ushort(v[2] & 0xFFFFu);
        o[(r + 1) * 16 + c + 8] = ushort(v[2] >> 16u);
        o[(r + 8) * 16 + c + 8] = ushort(v[3] & 0xFFFFu);
        o[(r + 9) * 16 + c + 8] = ushort(v[3] >> 16u);
        """,
    )


@lru_cache(maxsize=None)
def _get_gemv_kernel(rows: int, is_f32_out: bool, write_partials: bool, k2: int, subnorm_guard: bool = False):
    _require_mlx()
    tag = "part" if write_partials else ("f32" if is_f32_out else "u16")
    gtag = "_sg" if subnorm_guard else ""
    return mx.fast.metal_kernel(
        name=f"utq1_mlx_gemv_r{rows}_k{k2}_{tag}{gtag}",
        input_names=["trellis", "su", "sv", "x", "bias", "params"],
        output_names=["out"],
        header=UTQ1_MLX_HEADER,
        source=_gemv_source(rows, is_f32_out, write_partials, k2, subnorm_guard),
    )


@lru_cache(maxsize=None)
def _get_splitk_reduce_kernel(is_f32_out: bool, subnorm_guard: bool = False):
    _require_mlx()
    add_stmt = (
        "for (int z = 0; z < ksplit; ++z) s = utq1_fadd_ieee(s, partials[ulong(z) * mn + o]);"
        if subnorm_guard
        else "for (int z = 0; z < ksplit; ++z) s = s + partials[ulong(z) * mn + o];"
    )
    y_expr = "float y = utq1_fmul_ieee(s, sv_f);" if subnorm_guard else "float y = s * sv_f;"
    store_stmt = (
        f"""
        {y_expr}
        out[o] = has_bias ? utq1_fadd_ieee(y, bias[col]) : y;
        """
        if is_f32_out
        else f"""
        {y_expr}
        ushort v = out_bf16 ? utq1_f32_to_bf16(y) : utq1_f32_to_f16(y);
        if (has_bias) {{
            float sum = utq1_fadd_ieee(utq1_h2f(v, out_bf16), utq1_h2f(bias[col], out_bf16));
            v = out_bf16 ? utq1_f32_to_bf16(sum) : utq1_f32_to_f16(sum);
        }}
        out[o] = v;
        """
    )
    gtag = "_sg" if subnorm_guard else ""
    return mx.fast.metal_kernel(
        name=f"utq1_mlx_splitk_reduce_{'f32' if is_f32_out else 'u16'}{gtag}",
        input_names=["partials", "sv", "bias", "params"],
        output_names=["out"],
        header=UTQ1_MLX_HEADER,
        source=f"""
        int m = params[0], n = params[1], ksplit = params[2];
        int scale_bf16 = params[3], out_bf16 = params[4], has_bias = params[5];
        int col = int(thread_position_in_grid.x);
        int row = int(thread_position_in_grid.y);
        if (col >= n || row >= m) return;
        ulong mn = ulong(m) * ulong(n);
        ulong o = ulong(row) * ulong(n) + ulong(col);
        float s = 0.0f;
        {add_stmt}
        float sv_f = utq1_h2f(sv[col], scale_bf16);
        {store_stmt}
        """,
    )


@lru_cache(maxsize=None)
def _get_row_exp_kernel():
    _require_mlx()
    return mx.fast.metal_kernel(
        name="utq1_mlx_row_exp",
        input_names=["x", "su", "params"],
        output_names=["row_exp", "a16"],
        header=UTQ1_MLX_HEADER,
        source="""
        threadgroup uint s_max[kUtqSimdGroups];
        threadgroup uint s_bad[kUtqSimdGroups];
        threadgroup int s_e;
        int m = params[0], k = params[1], x_bf16 = params[2], scale_bf16 = params[3];
        int row = int(threadgroup_position_in_grid.x);
        if (row >= m) return;
        uint tid = thread_index_in_threadgroup;
        int sg = int(tid >> 5u);
        int lane = int(tid & 31u);
        device const ushort* xr = x + ulong(row) * ulong(k);
        uint amax = 0u, bad = 0u;
        for (int kk = int(tid); kk < k; kk += kUtqThreads) {
            float qv = utq1_fmul_ieee(utq1_h2f(xr[kk], x_bf16), utq1_h2f(su[kk], scale_bf16));
            uint b = as_type<uint>(qv) & 0x7FFFFFFFu;
            bad |= (b >= 0x7F800000u) ? 1u : 0u;
            amax = (b > amax) ? b : amax;
        }
        amax = simd_max(amax);
        bad = simd_or(bad);
        if (lane == 0) { s_max[sg] = amax; s_bad[sg] = bad; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint gmax = s_max[0], gbad = s_bad[0];
            for (int w = 1; w < kUtqSimdGroups; ++w) {
                gmax = (s_max[w] > gmax) ? s_max[w] : gmax;
                gbad |= s_bad[w];
            }
            s_e = (gbad != 0u || gmax == 0u) ? 0 : (utq1_floor_log2(gmax) - 13);
            row_exp[row] = s_e;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int e = s_e;
        device half* ar = a16 + ulong(row) * ulong(k);
        for (int kk = int(tid); kk < k; kk += kUtqThreads) {
            float qv = utq1_fmul_ieee(utq1_h2f(xr[kk], x_bf16), utq1_h2f(su[kk], scale_bf16));
            ar[kk] = as_type<half>(utq1_scale_pow2_to_f16(qv, e));
        }
        """,
    )


@lru_cache(maxsize=None)
def _get_dequant_nk_kernel(k2: int):
    _require_mlx()
    return mx.fast.metal_kernel(
        name=f"utq1_mlx_dequant_nk_k{k2}",
        input_names=["trellis", "params"],
        output_names=["w16"],
        header=UTQ1_MLX_HEADER,
        source=f"""
        constexpr int K2 = {k2};
        alignas(16) threadgroup uint s_w[16][64];
        threadgroup uint4 s_t[kUtqSimdGroups][K2];
        int k = params[0], n = params[1];
        uint tid = thread_index_in_threadgroup;
        int sg = int(tid >> 5u);
        int lane = int(tid & 31u);
        int row_loc = int(tid >> 4u);
        int vec = int(tid & 15u);
        int nt_idx = int(threadgroup_position_in_grid.x);
        int kb_idx = int(threadgroup_position_in_grid.y);
        int tiles_k = k / 16;
        int tiles_n = n / 16;
        if (nt_idx >= tiles_n) return;
        int kt = kb_idx * 8 + sg;
        if (kt < tiles_k) {{
            device const uint4* src = (device const uint4*)trellis + (long(kt) * tiles_n + nt_idx) * long(K2);
            if (lane < K2) s_t[sg][lane] = src[lane];
            simdgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup const uint* tile = (threadgroup const uint*)s_t[sg];
            half2 cw[4];
            utq1_lane_cw_tg_t<K2>(tile, lane, cw);
            int c = lane >> 2, r = lane & 3;
            int v0 = 2 * sg, v1 = v0 + 1;
            s_w[c][((v0 ^ c) << 2) + r] = utq1_h2bits(cw[0]);
            s_w[c][((v1 ^ c) << 2) + r] = utq1_h2bits(cw[1]);
            int c8 = c + 8;
            s_w[c8][((v0 ^ c8) << 2) + r] = utq1_h2bits(cw[2]);
            s_w[c8][((v1 ^ c8) << 2) + r] = utq1_h2bits(cw[3]);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int k_col = kb_idx * 128 + vec * 8;
        if (k_col < k) {{
            int swiz_vec = vec ^ row_loc;
            uint4 v = *(threadgroup const uint4*)(&s_w[row_loc][swiz_vec << 2]);
            ulong w_off = (ulong(nt_idx) * 16ul + ulong(row_loc)) * ulong(k) + ulong(k_col);
            *(device uint4*)(w16 + w_off) = v;
        }}
        """,
    )


@lru_cache(maxsize=None)
def _get_h16_epilogue_kernel(is_f32_out: bool):
    _require_mlx()
    store_stmt = (
        """
        float v = utq1_h16_elem_f32(acc, sv_f, e);
        out[o] = has_bias ? utq1_fadd_ieee(v, bias[col]) : v;
        """
        if is_f32_out
        else """
        ushort v = utq1_h16_elem_16(acc, sv_f, e, out_bf16);
        if (has_bias) {
            float s = utq1_fadd_ieee(utq1_h2f(v, out_bf16), utq1_h2f(bias[col], out_bf16));
            v = out_bf16 ? utq1_f32_to_bf16(s) : utq1_f32_to_f16(s);
        }
        out[o] = v;
        """
    )
    return mx.fast.metal_kernel(
        name=f"utq1_mlx_h16_epilogue_{'f32' if is_f32_out else 'u16'}",
        input_names=["c32", "sv", "row_exp", "bias", "params"],
        output_names=["out"],
        header=UTQ1_MLX_HEADER,
        source=f"""
        int m = params[0], n = params[1], scale_bf16 = params[2], out_bf16 = params[3], has_bias = params[4];
        int col = int(thread_position_in_grid.x);
        int row = int(thread_position_in_grid.y);
        if (col >= n || row >= m) return;
        ulong o = ulong(row) * ulong(n) + ulong(col);
        float acc = c32[o];
        float sv_f = utq1_h2f(sv[col], scale_bf16);
        int e = row_exp[row];
        {store_stmt}
        """,
    )


@lru_cache(maxsize=None)
def _get_prefill_mma_kernel(is_f32_out: bool, k2: int):
    _require_mlx()
    store_stmt = (
        """
        float v = utq1_h16_elem_f32(sm.c[rm][rn], sv_f, e);
        out[o] = has_bias ? utq1_fadd_ieee(v, bias[gn]) : v;
        """
        if is_f32_out
        else """
        ushort v = utq1_h16_elem_16(sm.c[rm][rn], sv_f, e, out_bf16);
        if (has_bias) {
            float s = utq1_fadd_ieee(utq1_h2f(v, out_bf16), utq1_h2f(bias[gn], out_bf16));
            v = out_bf16 ? utq1_f32_to_bf16(s) : utq1_f32_to_f16(s);
        }
        out[o] = v;
        """
    )
    return mx.fast.metal_kernel(
        name=f"utq1_mlx_prefill_mma_dp_k{k2}_{'f32' if is_f32_out else 'u16'}",
        input_names=["trellis", "a16", "sv", "row_exp", "bias", "params"],
        output_names=["out"],
        header=UTQ1_MLX_HEADER,
        source=f"""
        constexpr int K2 = {k2};
        union Utq1PrefillMmaSmem {{
            struct {{
                half a[32][32];
                half b[32][64];
                uint4 t[8][K2];
            }} st;
            float c[32][64];
        }};
        threadgroup Utq1PrefillMmaSmem sm;

        int m = params[0], k = params[1], n = params[2];
        int scale_bf16 = params[4], out_bf16 = params[5], has_bias = params[6];

        uint tid = thread_index_in_threadgroup;
        int sg = int(tid >> 5u);
        int lane = int(tid & 31u);
        int sg_m = sg >> 2;
        int sg_n = sg & 3;
        int kt_sub = sg >> 2;
        int nt_sub = sg & 3;

        int m0 = int(threadgroup_position_in_grid.y) * 32;
        int n0 = int(threadgroup_position_in_grid.x) * 64;
        if (m0 >= m || n0 >= n) return;

        int tiles_k = k / 16, tiles_n = n / 16, nt_base = n0 / 16;
        int ntiles = min((n - n0) / 16, 4);

        simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (int kt = 0; kt < tiles_k; kt += 2) {{
            bool has_kt1 = (kt + 1 < tiles_k);
            int k_elems = has_kt1 ? 32 : 16;
            for (int idx = int(tid); idx < 32 * 32; idx += kUtqThreads) {{
                int rm = idx >> 5, rk = idx & 31, gm = m0 + rm, gk = kt * 16 + rk;
                sm.st.a[rm][rk] = (gm < m && gk < k) ? a16[ulong(gm) * ulong(k) + ulong(gk)] : half(0.0h);
            }}
            int kt_cur = kt + kt_sub;
            if (kt_cur < tiles_k) {{
                int c = lane >> 2, r = 2 * (lane & 3) + kt_sub * 16, nc = nt_sub * 16 + c;
                if (nt_sub < ntiles) {{
                    device const uint4* src = (device const uint4*)trellis + (long(kt_cur) * tiles_n + (nt_base + nt_sub)) * long(K2);
                    if (lane < K2) sm.st.t[sg][lane] = src[lane];
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    threadgroup const uint* tile = (threadgroup const uint*)sm.st.t[sg];
                    half2 cw[4];
                    utq1_lane_cw_tg_t<K2>(tile, lane, cw);
                    sm.st.b[r + 0][nc]     = cw[0].x; sm.st.b[r + 1][nc]     = cw[0].y;
                    sm.st.b[r + 8][nc]     = cw[1].x; sm.st.b[r + 9][nc]     = cw[1].y;
                    sm.st.b[r + 0][nc + 8] = cw[2].x; sm.st.b[r + 1][nc + 8] = cw[2].y;
                    sm.st.b[r + 8][nc + 8] = cw[3].x; sm.st.b[r + 9][nc + 8] = cw[3].y;
                }} else {{
                    sm.st.b[r + 0][nc]     = half(0.0h); sm.st.b[r + 1][nc]     = half(0.0h);
                    sm.st.b[r + 8][nc]     = half(0.0h); sm.st.b[r + 9][nc]     = half(0.0h);
                    sm.st.b[r + 0][nc + 8] = half(0.0h); sm.st.b[r + 1][nc + 8] = half(0.0h);
                    sm.st.b[r + 8][nc + 8] = half(0.0h); sm.st.b[r + 9][nc + 8] = half(0.0h);
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < k_elems; ks += 8) {{
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, &sm.st.a[sg_m * 16 + 0][ks], 32);
                simdgroup_load(a1, &sm.st.a[sg_m * 16 + 8][ks], 32);
                simdgroup_load(b0, &sm.st.b[ks][sg_n * 16 + 0], 64);
                simdgroup_load(b1, &sm.st.b[ks][sg_n * 16 + 8], 64);
                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
                simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}

        simdgroup_store(acc00, &sm.c[sg_m * 16 + 0][sg_n * 16 + 0], 64);
        simdgroup_store(acc01, &sm.c[sg_m * 16 + 0][sg_n * 16 + 8], 64);
        simdgroup_store(acc10, &sm.c[sg_m * 16 + 8][sg_n * 16 + 0], 64);
        simdgroup_store(acc11, &sm.c[sg_m * 16 + 8][sg_n * 16 + 8], 64);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int idx = int(tid); idx < 32 * 64; idx += kUtqThreads) {{
            int rm = idx >> 6, rn = idx & 63;
            int gm = m0 + rm, gn = n0 + rn;
            if (gm < m && gn < n) {{
                float sv_f = utq1_h2f(sv[gn], scale_bf16);
                int e = row_exp[gm];
                ulong o = ulong(gm) * ulong(n) + ulong(gn);
                {store_stmt}
            }}
        }}
        """,
    )


@lru_cache(maxsize=1)
def has_metal4_mpp_mlx() -> bool:
    """Probe whether this Apple Silicon GPU + macOS + MLX runtime supports Metal 4 MPP matmul2d."""
    if not HAS_MLX:
        return False
    try:
        kern = mx.fast.metal_kernel(
            name="utq1_mlx_mpp_probe",
            input_names=["a", "b"],
            output_names=["c"],
            header="#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n",
            source="""
            using namespace metal;
            using namespace mpp::tensor_ops;
            auto A = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device half*>(a), dextents<int32_t, 2>(16, 16));
            auto B = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                const_cast<device half*>(b), dextents<int32_t, 2>(16, 16));
            constexpr auto desc = matmul2d_descriptor(
                16, 16, static_cast<int>(dynamic_extent),
                false, true, false,
                matmul2d_descriptor::mode::multiply);
            matmul2d<desc, execution_simdgroups<4>> op;
            auto cT = op.get_destination_cooperative_tensor<decltype(A), decltype(B), float>();
            op.run(A, B, cT);
            #pragma clang loop unroll(full)
            for (unsigned short i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) {
                    auto idx = cT.get_multidimensional_index(i);
                    int gn = int(idx[0]);
                    int gm = int(idx[1]);
                    if (gm < 16 && gn < 16) c[gm * 16 + gn] = cT[i];
                }
            }
            """,
        )
        eye = mx.eye(16, dtype=mx.float16)
        (c,) = kern(
            inputs=[eye, eye],
            grid=(128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(16, 16)],
            output_dtypes=[mx.float32],
        )
        mx.eval(c)
        diff = float(mx.max(mx.abs(c - mx.eye(16, dtype=mx.float32))).item())
        return math.isfinite(diff) and diff == 0.0
    except Exception:
        return False


@lru_cache(maxsize=None)
def _get_prefill_mpp_kernel(bm: int, bn: int, is_f32_out: bool):
    _require_mlx()
    store_stmt = (
        """
        float v = utq1_h16_elem_f32(acc, sv_f, e);
        out[o] = has_bias ? utq1_fadd_ieee(v, bias[gn]) : v;
        """
        if is_f32_out
        else """
        ushort v = utq1_h16_elem_16(acc, sv_f, e, out_bf16);
        if (has_bias) {
            float s = utq1_fadd_ieee(utq1_h2f(v, out_bf16), utq1_h2f(bias[gn], out_bf16));
            v = out_bf16 ? utq1_f32_to_bf16(s) : utq1_f32_to_f16(s);
        }
        out[o] = v;
        """
    )
    mpp_header = (
        "#include <metal_tensor>\n"
        "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
        + UTQ1_MLX_HEADER
    )
    return mx.fast.metal_kernel(
        name=f"utq1_mlx_prefill_mpp_{bm}x{bn}_{'f32' if is_f32_out else 'u16'}",
        input_names=["a16", "w16", "sv", "row_exp", "bias", "params"],
        output_names=["out"],
        header=mpp_header,
        source=f"""
        using namespace metal;
        using namespace mpp::tensor_ops;

        constexpr int BM = {bm};
        constexpr int BN = {bn};

        int m = params[0], k = params[1], n = params[2];
        int scale_bf16 = params[3], out_bf16 = params[4], has_bias = params[5];
        int n0 = int(threadgroup_position_in_grid.x) * BN;
        int m0 = int(threadgroup_position_in_grid.y) * BM;
        if (m0 >= m || n0 >= n) return;

        auto A = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device half*>(a16), dextents<int32_t, 2>(k, m));
        auto B = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device half*>(w16), dextents<int32_t, 2>(k, n));
        auto mA = A.slice(0, m0);
        auto mB = B.slice(0, n0);

        constexpr auto desc = matmul2d_descriptor(
            BM, BN, static_cast<int>(dynamic_extent),
            false, true, false,
            matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroups<4>> op;
        auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
        op.run(mA, mB, cT);

        #pragma clang loop unroll(full)
        for (unsigned short i = 0; i < cT.get_capacity(); ++i) {{
            if (cT.is_valid_element(i)) {{
                auto idx = cT.get_multidimensional_index(i);
                int gn = n0 + int(idx[0]);
                int gm = m0 + int(idx[1]);
                if (gm < m && gn < n) {{
                    float acc = cT[i];
                    float sv_f = utq1_h2f(sv[gn], scale_bf16);
                    int e = row_exp[gm];
                    ulong o = ulong(gm) * ulong(n) + ulong(gn);
                    {store_stmt}
                }}
            }}
        }}
        """,
    )


@lru_cache(maxsize=None)
def _get_moe_gu_kernel(max_k2_le8: bool = False):
    _require_mlx()
    max_chunks = 32 if max_k2_le8 else 64
    hi_cases = "" if max_k2_le8 else """
        case  9: utq1_mlx_moe_kloop_u16_t< 9>(src, su, x_row_u16, x_bf16, scale_bf16, tiles_k, ntiles, kstride, sg, lane, c, t, stage, sq, acc0, acc1); break;
        case 10: utq1_mlx_moe_kloop_u16_t<10>(src, su, x_row_u16, x_bf16, scale_bf16, tiles_k, ntiles, kstride, sg, lane, c, t, stage, sq, acc0, acc1); break;
        case 11: utq1_mlx_moe_kloop_u16_t<11>(src, su, x_row_u16, x_bf16, scale_bf16, tiles_k, ntiles, kstride, sg, lane, c, t, stage, sq, acc0, acc1); break;
        case 12: utq1_mlx_moe_kloop_u16_t<12>(src, su, x_row_u16, x_bf16, scale_bf16, tiles_k, ntiles, kstride, sg, lane, c, t, stage, sq, acc0, acc1); break;
        case 13: utq1_mlx_moe_kloop_u16_t<13>(src, su, x_row_u16, x_bf16, scale_bf16, tiles_k, ntiles, kstride, sg, lane, c, t, stage, sq, acc0, acc1); break;
        case 14: utq1_mlx_moe_kloop_u16_t<14>(src, su, x_row_u16, x_bf16, scale_bf16, tiles_k, ntiles, kstride, sg, lane, c, t, stage, sq, acc0, acc1); break;
        case 16: utq1_mlx_moe_kloop_u16_t<16>(src, su, x_row_u16, x_bf16, scale_bf16, tiles_k, ntiles, kstride, sg, lane, c, t, stage, sq, acc0, acc1); break;
    """
    return mx.fast.metal_kernel(
        name=f"utq1_mlx_moe_gemv_gu_{'le8' if max_k2_le8 else 'all'}",
        input_names=["trellis_slab", "su_slab", "sv_slab", "offsets_u64", "meta_i32", "x", "topk_ids", "params", "clamp_f32"],
        output_names=["act"],
        header=UTQ1_MLX_HEADER + f"""
union Utq1MoeGuSmem {{
    struct {{
        uint4 tiles[kUtqSimdGroups][{max_chunks}];
        float q[kUtqSimdGroups][16];
    }} stage;
    float red[kUtqSimdGroups][kUtqGroupCols];
}};

template <bool HasHi>
struct Utq1MoeHiChunk;

template <>
struct Utq1MoeHiChunk<false> {{
    static inline uint4 load(device const uint4*, long, int, int) {{ return uint4(0u); }}
    static inline void store(threadgroup uint4*, int, int, uint4) {{}}
}};

template <>
struct Utq1MoeHiChunk<true> {{
    static inline uint4 load(device const uint4* src, long row_off, int lane, int chunks) {{
        return (lane + 32 < chunks) ? src[row_off + lane + 32] : uint4(0u);
    }}
    static inline void store(threadgroup uint4* stage, int lane, int chunks, uint4 v) {{
        if (lane + 32 < chunks) stage[lane + 32] = v;
    }}
}};

template <int K2>
inline void utq1_mlx_moe_kloop_u16_t(
    device const uint4* src,
    device const ushort* su,
    device const ushort* x_row_u16,
    int x_bf16, int scale_bf16,
    int tiles_k, int ntiles, long kstride,
    int sg, int lane, int c, int t,
    threadgroup uint4* stage,
    threadgroup float (&sq)[16],
    thread float& acc0, thread float& acc1)
{{
    constexpr bool HAS_HI = (4 * K2 > 32);
    const int chunks = ntiles * K2;
    threadgroup const uint* tile = (threadgroup const uint*)(stage + t * K2);
    int kt = sg;
    if (kt >= tiles_k) return;

    long row_off = long(kt) * kstride;
    uint4 pre0 = (lane < chunks) ? src[row_off + lane] : uint4(0u);
    uint4 pre1 = Utq1MoeHiChunk<HAS_HI>::load(src, row_off, lane, chunks);
    ushort qx = 0u, qs = 0u;
    if (lane < 16) {{
        int kk = 16 * kt + lane;
        qx = x_row_u16[kk];
        qs = su[kk];
    }}

    for (; kt < tiles_k; kt += kUtqSimdGroups) {{
        if (lane < chunks) stage[lane] = pre0;
        Utq1MoeHiChunk<HAS_HI>::store(stage, lane, chunks, pre1);
        if (lane < 16) {{
            sq[utq1_q_slot(lane)] = utq1_h2f(qx, x_bf16) * utq1_h2f(qs, scale_bf16);
        }}
        int nk = kt + kUtqSimdGroups;
        if (nk < tiles_k) {{
            long nrow = long(nk) * kstride;
            if (lane < chunks) pre0 = src[nrow + lane];
            pre1 = Utq1MoeHiChunk<HAS_HI>::load(src, nrow, lane, chunks);
            if (lane < 16) {{
                int kk = 16 * nk + lane;
                qx = x_row_u16[kk];
                qs = su[kk];
            }}
        }}
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (t < ntiles) {{
            utq1_accum_1row_tile_t<K2>(tile, c, sq, acc0, acc1);
        }}
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }}
}}

inline void utq1_mlx_moe_role_1slot(
    device const uint* trellis_slab,
    device const ushort* su_slab,
    device const ushort* sv_slab,
    ulong tr_off, ulong su_off, ulong sv_off,
    int k2, int scale_bf16, int kp, int np,
    device const ushort* x_row_u16,
    int x_bf16, int g, uint tid,
    threadgroup Utq1MoeGuSmem& sm,
    threadgroup float (&y_out)[kUtqGroupCols],
    threadgroup Utq1ScanSmem& scan)
{{
    int sg = int(tid >> 5u), lane = int(tid & 31u), c = lane & 7, t = lane >> 3;
    int col0 = g * kUtqGroupCols;
    int ntiles = min((np - col0) / 16, 4);
    int tiles_k = kp / 16, tiles_n = np / 16, chunks = ntiles * k2;
    long kstride = long(tiles_n) * k2;
    device const uint4* src = (device const uint4*)(trellis_slab + tr_off) + long(col0 / 16) * k2;
    device const ushort* su = su_slab + su_off;
    device const ushort* sv = sv_slab + sv_off;
    threadgroup uint4* stage = sm.stage.tiles[sg];
    threadgroup float (&sq)[16] = sm.stage.q[sg];

    const bool need_guard = (x_bf16 != 0 || scale_bf16 != 0);
    bool any_unsafe = false;
    if (need_guard) {{
        uint local_unsafe = 0u;
        for (int kk = int(tid); kk < kp; kk += kUtqThreads) {{
            float xv = utq1_h2f(x_row_u16[kk], x_bf16);
            float suv = utq1_h2f(su[kk], scale_bf16);
            local_unsafe |= utq1_pair_needs_ieee(xv, suv);
        }}
        local_unsafe = simd_or(local_unsafe);
        if (lane == 0) scan.unsafe[sg] = local_unsafe;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint tg_unsafe = 0u;
        for (int w = 0; w < kUtqSimdGroups; ++w) tg_unsafe |= scan.unsafe[w];
        any_unsafe = (tg_unsafe != 0u);
    }}

    float acc0 = 0.0f, acc1 = 0.0f;
    if (!any_unsafe) {{
        switch (k2) {{
            case  4: utq1_mlx_moe_kloop_u16_t< 4>(src, su, x_row_u16, x_bf16, scale_bf16, tiles_k, ntiles, kstride, sg, lane, c, t, stage, sq, acc0, acc1); break;
            case  5: utq1_mlx_moe_kloop_u16_t< 5>(src, su, x_row_u16, x_bf16, scale_bf16, tiles_k, ntiles, kstride, sg, lane, c, t, stage, sq, acc0, acc1); break;
            case  6: utq1_mlx_moe_kloop_u16_t< 6>(src, su, x_row_u16, x_bf16, scale_bf16, tiles_k, ntiles, kstride, sg, lane, c, t, stage, sq, acc0, acc1); break;
            case  7: utq1_mlx_moe_kloop_u16_t< 7>(src, su, x_row_u16, x_bf16, scale_bf16, tiles_k, ntiles, kstride, sg, lane, c, t, stage, sq, acc0, acc1); break;
            case  8: utq1_mlx_moe_kloop_u16_t< 8>(src, su, x_row_u16, x_bf16, scale_bf16, tiles_k, ntiles, kstride, sg, lane, c, t, stage, sq, acc0, acc1); break;
            {hi_cases}
            default: break;
        }}
    }} else {{
        threadgroup const uint* tile = (threadgroup const uint*)(stage + t * k2);
        for (int kt = sg; kt < tiles_k; kt += kUtqSimdGroups) {{
            if (lane < chunks) stage[lane] = src[long(kt) * kstride + lane];
            Utq1MoeHiChunk<{str(not max_k2_le8).lower()}>::store(
                stage, lane, chunks,
                Utq1MoeHiChunk<{str(not max_k2_le8).lower()}>::load(src, long(kt) * kstride, lane, chunks));
            if (lane < 16) {{
                int kk = 16 * kt + lane;
                float xv = utq1_h2f(x_row_u16[kk], x_bf16);
                float suv = utq1_h2f(su[kk], scale_bf16);
                sq[utq1_q_slot(lane)] = utq1_fmul_ieee(xv, suv);
            }}
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (t < ntiles) {{
                utq1_accum_1row_tile_ieee_dispatch(tile, k2, c, sq, acc0, acc1);
            }}
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int col_loc = 16 * t + c;
    sm.red[sg][col_loc] = acc0;
    sm.red[sg][col_loc + 8] = acc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < uint(kUtqGroupCols)) {{
        int cc = int(tid);
        float s = 0.0f;
        if (!any_unsafe) {{
            for (int w = 0; w < kUtqSimdGroups; ++w) s = s + sm.red[w][cc];
        }} else {{
            for (int w = 0; w < kUtqSimdGroups; ++w) s = utq1_fadd_ieee(s, sm.red[w][cc]);
        }}
        int col = col0 + cc;
        if (col < np) {{
            float sv_f = utq1_h2f(sv[col], scale_bf16);
            y_out[cc] = need_guard ? utq1_fmul_ieee(s, sv_f) : (s * sv_f);
        }} else {{
            y_out[cc] = 0.0f;
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
}}
""",
        source="""
        threadgroup Utq1MoeGuSmem sm;
        threadgroup float y_gate[kUtqGroupCols];
        threadgroup float y_up[kUtqGroupCols];
        threadgroup Utq1ScanSmem scan;

        int m = params[0], h = params[1], inter = params[2], topk = params[3];
        int num_experts = params[4], num_roles = params[5], x_bf16 = params[6], act_kind = params[7];
        float clamp_limit = clamp_f32[0];

        int g = int(threadgroup_position_in_grid.x);
        int slot = int(threadgroup_position_in_grid.y);
        uint tid = thread_index_in_threadgroup;
        if (slot >= m * topk) return;

        int eid = topk_ids[slot];
        int col0 = g * kUtqGroupCols;
        if (eid < 0 || eid >= num_experts) {
            if (tid < uint(kUtqGroupCols)) {
                int col = col0 + int(tid);
                if (col < inter) act[ulong(slot) * ulong(inter) + ulong(col)] = 0.0f;
            }
            return;
        }
        int tok = slot / topk;
        device const ushort* x_row = x + ulong(tok) * ulong(h);

        int e0 = eid * num_roles + 0;
        utq1_mlx_moe_role_1slot(
            trellis_slab, su_slab, sv_slab,
            offsets_u64[e0 * 3 + 0], offsets_u64[e0 * 3 + 1], offsets_u64[e0 * 3 + 2],
            meta_i32[e0 * 4 + 0], meta_i32[e0 * 4 + 1], meta_i32[e0 * 4 + 2], meta_i32[e0 * 4 + 3],
            x_row, x_bf16, g, tid, sm, y_gate, scan);

        if (num_roles == 3) {
            int e1 = eid * num_roles + 1;
            utq1_mlx_moe_role_1slot(
                trellis_slab, su_slab, sv_slab,
                offsets_u64[e1 * 3 + 0], offsets_u64[e1 * 3 + 1], offsets_u64[e1 * 3 + 2],
                meta_i32[e1 * 4 + 0], meta_i32[e1 * 4 + 1], meta_i32[e1 * 4 + 2], meta_i32[e1 * 4 + 3],
                x_row, x_bf16, g, tid, sm, y_up, scan);
        }
        if (tid < uint(kUtqGroupCols)) {
            int cc = int(tid);
            int col = col0 + cc;
            if (col < inter) {
                float uv = (num_roles == 3) ? y_up[cc] : 1.0f;
                act[ulong(slot) * ulong(inter) + ulong(col)] = utq1_moe_act(y_gate[cc], uv, act_kind, clamp_limit);
            }
        }
        """,
    )


@lru_cache(maxsize=None)
def _get_moe_down_kernel(max_k2_le8: bool = False):
    _require_mlx()
    max_chunks = 32 if max_k2_le8 else 64
    hi_cases = "" if max_k2_le8 else """
        case  9: utq1_mlx_moe_kloop_f32_t< 9>(src, su, x_row_f32, scale_bf16, tiles_k, ntiles, kstride, sg, lane, c, t, stage, sq, acc0, acc1); break;
        case 10: utq1_mlx_moe_kloop_f32_t<10>(src, su, x_row_f32, scale_bf16, tiles_k, ntiles, kstride, sg, lane, c, t, stage, sq, acc0, acc1); break;
        case 11: utq1_mlx_moe_kloop_f32_t<11>(src, su, x_row_f32, scale_bf16, tiles_k, ntiles, kstride, sg, lane, c, t, stage, sq, acc0, acc1); break;
        case 12: utq1_mlx_moe_kloop_f32_t<12>(src, su, x_row_f32, scale_bf16, tiles_k, ntiles, kstride, sg, lane, c, t, stage, sq, acc0, acc1); break;
        case 13: utq1_mlx_moe_kloop_f32_t<13>(src, su, x_row_f32, scale_bf16, tiles_k, ntiles, kstride, sg, lane, c, t, stage, sq, acc0, acc1); break;
        case 14: utq1_mlx_moe_kloop_f32_t<14>(src, su, x_row_f32, scale_bf16, tiles_k, ntiles, kstride, sg, lane, c, t, stage, sq, acc0, acc1); break;
        case 16: utq1_mlx_moe_kloop_f32_t<16>(src, su, x_row_f32, scale_bf16, tiles_k, ntiles, kstride, sg, lane, c, t, stage, sq, acc0, acc1); break;
    """
    return mx.fast.metal_kernel(
        name=f"utq1_mlx_moe_gemv_down_{'le8' if max_k2_le8 else 'all'}",
        input_names=["trellis_slab", "su_slab", "sv_slab", "offsets_u64", "meta_i32", "act", "topk_ids", "params"],
        output_names=["y_slots"],
        header=UTQ1_MLX_HEADER + f"""
union Utq1MoeDownSmem {{
    struct {{
        uint4 tiles[kUtqSimdGroups][{max_chunks}];
        float q[kUtqSimdGroups][16];
    }} stage;
    float red[kUtqSimdGroups][kUtqGroupCols];
}};

template <bool HasHi>
struct Utq1MoeDownHiChunk;

template <>
struct Utq1MoeDownHiChunk<false> {{
    static inline uint4 load(device const uint4*, long, int, int) {{ return uint4(0u); }}
    static inline void store(threadgroup uint4*, int, int, uint4) {{}}
}};

template <>
struct Utq1MoeDownHiChunk<true> {{
    static inline uint4 load(device const uint4* src, long row_off, int lane, int chunks) {{
        return (lane + 32 < chunks) ? src[row_off + lane + 32] : uint4(0u);
    }}
    static inline void store(threadgroup uint4* stage, int lane, int chunks, uint4 v) {{
        if (lane + 32 < chunks) stage[lane + 32] = v;
    }}
}};

template <int K2>
inline void utq1_mlx_moe_kloop_f32_t(
    device const uint4* src,
    device const ushort* su,
    device const float* x_row_f32,
    int scale_bf16,
    int tiles_k, int ntiles, long kstride,
    int sg, int lane, int c, int t,
    threadgroup uint4* stage,
    threadgroup float (&sq)[16],
    thread float& acc0, thread float& acc1)
{{
    constexpr bool HAS_HI = (4 * K2 > 32);
    const int chunks = ntiles * K2;
    threadgroup const uint* tile = (threadgroup const uint*)(stage + t * K2);
    int kt = sg;
    if (kt >= tiles_k) return;

    long row_off = long(kt) * kstride;
    uint4 pre0 = (lane < chunks) ? src[row_off + lane] : uint4(0u);
    uint4 pre1 = Utq1MoeDownHiChunk<HAS_HI>::load(src, row_off, lane, chunks);
    float qx = 0.0f;
    ushort qs = 0u;
    if (lane < 16) {{
        int kk = 16 * kt + lane;
        qx = x_row_f32[kk];
        qs = su[kk];
    }}

    for (; kt < tiles_k; kt += kUtqSimdGroups) {{
        if (lane < chunks) stage[lane] = pre0;
        Utq1MoeDownHiChunk<HAS_HI>::store(stage, lane, chunks, pre1);
        if (lane < 16) {{
            sq[utq1_q_slot(lane)] = qx * utq1_h2f(qs, scale_bf16);
        }}
        int nk = kt + kUtqSimdGroups;
        if (nk < tiles_k) {{
            long nrow = long(nk) * kstride;
            if (lane < chunks) pre0 = src[nrow + lane];
            pre1 = Utq1MoeDownHiChunk<HAS_HI>::load(src, nrow, lane, chunks);
            if (lane < 16) {{
                int kk = 16 * nk + lane;
                qx = x_row_f32[kk];
                qs = su[kk];
            }}
        }}
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (t < ntiles) {{
            utq1_accum_1row_tile_t<K2>(tile, c, sq, acc0, acc1);
        }}
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }}
}}
""",
        source=f"""
        threadgroup Utq1MoeDownSmem sm;
        threadgroup Utq1ScanSmem scan;

        int m = params[0], h = params[1], inter = params[2], topk = params[3];
        int num_experts = params[4], num_roles = params[5];
        int g = int(threadgroup_position_in_grid.x);
        int slot = int(threadgroup_position_in_grid.y);
        uint tid = thread_index_in_threadgroup;
        if (slot >= m * topk) return;

        int eid = topk_ids[slot];
        int col0 = g * kUtqGroupCols;
        if (eid < 0 || eid >= num_experts) {{
            if (tid < uint(kUtqGroupCols)) {{
                int col = col0 + int(tid);
                if (col < h) y_slots[ulong(slot) * ulong(h) + ulong(col)] = 0.0f;
            }}
            return;
        }}
        device const float* x_row_f32 = act + ulong(slot) * ulong(inter);
        int ed = eid * num_roles + (num_roles - 1);
        ulong tr_off = offsets_u64[ed * 3 + 0];
        ulong su_off = offsets_u64[ed * 3 + 1];
        ulong sv_off = offsets_u64[ed * 3 + 2];
        int k2 = meta_i32[ed * 4 + 0];
        int scale_bf16 = meta_i32[ed * 4 + 1];
        int kp = meta_i32[ed * 4 + 2];
        int np = meta_i32[ed * 4 + 3];

        int sg = int(tid >> 5u), lane = int(tid & 31u), c = lane & 7, t = lane >> 3;
        int ntiles = min((np - col0) / 16, 4);
        int tiles_k = kp / 16, tiles_n = np / 16, chunks = ntiles * k2;
        long kstride = long(tiles_n) * k2;
        device const uint4* src = (device const uint4*)(trellis_slab + tr_off) + long(col0 / 16) * k2;
        device const ushort* su = su_slab + su_off;
        device const ushort* sv = sv_slab + sv_off;
        threadgroup uint4* stage = sm.stage.tiles[sg];
        threadgroup float (&sq)[16] = sm.stage.q[sg];

        uint local_unsafe = 0u;
        for (int kk = int(tid); kk < kp; kk += kUtqThreads) {{
            local_unsafe |= utq1_pair_needs_ieee(x_row_f32[kk], utq1_h2f(su[kk], scale_bf16));
        }}
        local_unsafe = simd_or(local_unsafe);
        if (lane == 0) scan.unsafe[sg] = local_unsafe;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint tg_unsafe = 0u;
        for (int w = 0; w < kUtqSimdGroups; ++w) tg_unsafe |= scan.unsafe[w];
        bool any_unsafe = (tg_unsafe != 0u);

        float acc0 = 0.0f, acc1 = 0.0f;
        if (!any_unsafe) {{
            switch (k2) {{
                case  4: utq1_mlx_moe_kloop_f32_t< 4>(src, su, x_row_f32, scale_bf16, tiles_k, ntiles, kstride, sg, lane, c, t, stage, sq, acc0, acc1); break;
                case  5: utq1_mlx_moe_kloop_f32_t< 5>(src, su, x_row_f32, scale_bf16, tiles_k, ntiles, kstride, sg, lane, c, t, stage, sq, acc0, acc1); break;
                case  6: utq1_mlx_moe_kloop_f32_t< 6>(src, su, x_row_f32, scale_bf16, tiles_k, ntiles, kstride, sg, lane, c, t, stage, sq, acc0, acc1); break;
                case  7: utq1_mlx_moe_kloop_f32_t< 7>(src, su, x_row_f32, scale_bf16, tiles_k, ntiles, kstride, sg, lane, c, t, stage, sq, acc0, acc1); break;
                case  8: utq1_mlx_moe_kloop_f32_t< 8>(src, su, x_row_f32, scale_bf16, tiles_k, ntiles, kstride, sg, lane, c, t, stage, sq, acc0, acc1); break;
                {hi_cases}
                default: break;
            }}
        }} else {{
            threadgroup const uint* tile = (threadgroup const uint*)(stage + t * k2);
            for (int kt = sg; kt < tiles_k; kt += kUtqSimdGroups) {{
                if (lane < chunks) stage[lane] = src[long(kt) * kstride + lane];
                Utq1MoeDownHiChunk<{str(not max_k2_le8).lower()}>::store(
                    stage, lane, chunks,
                    Utq1MoeDownHiChunk<{str(not max_k2_le8).lower()}>::load(src, long(kt) * kstride, lane, chunks));
                if (lane < 16) {{
                    int kk = 16 * kt + lane;
                    float suv = utq1_h2f(su[kk], scale_bf16);
                    sq[utq1_q_slot(lane)] = utq1_fmul_ieee(x_row_f32[kk], suv);
                }}
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (t < ntiles) {{
                    utq1_accum_1row_tile_ieee_dispatch(tile, k2, c, sq, acc0, acc1);
                }}
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int col_loc = 16 * t + c;
        sm.red[sg][col_loc] = acc0;
        sm.red[sg][col_loc + 8] = acc1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < uint(kUtqGroupCols)) {{
            int cc = int(tid);
            float s = 0.0f;
            if (!any_unsafe) {{
                for (int w = 0; w < kUtqSimdGroups; ++w) s = s + sm.red[w][cc];
            }} else {{
                for (int w = 0; w < kUtqSimdGroups; ++w) s = utq1_fadd_ieee(s, sm.red[w][cc]);
            }}
            int col = col0 + cc;
            if (col < h) {{
                float sv_f = utq1_h2f(sv[col], scale_bf16);
                y_slots[ulong(slot) * ulong(h) + ulong(col)] = utq1_fmul_ieee(s, sv_f);
            }}
        }}
        """,
    )


@lru_cache(maxsize=None)
def _get_moe_reduce_kernel():
    _require_mlx()
    return mx.fast.metal_kernel(
        name="utq1_mlx_moe_reduce",
        input_names=["y_slots", "topk_ids", "topk_weights_f32", "params"],
        output_names=["out"],
        header=UTQ1_MLX_HEADER,
        source="""
        int m = params[0], h = params[1], topk = params[2], num_experts = params[3], out_bf16 = params[4];
        int col = int(thread_position_in_grid.x);
        int tok = int(thread_position_in_grid.y);
        if (col >= h || tok >= m) return;
        float acc = 0.0f;
        for (int k = 0; k < topk; ++k) {
            int slot = tok * topk + k;
            int eid = topk_ids[slot];
            if (eid < 0 || eid >= num_experts) continue;
            float w = topk_weights_f32[slot];
            if ((as_type<uint>(w) & 0x7FFFFFFFu) == 0u) continue;
            float prod = utq1_fmul_ieee(w, y_slots[ulong(slot) * ulong(h) + ulong(col)]);
            acc = utq1_fadd_ieee(acc, prod);
        }
        out[ulong(tok) * ulong(h) + ulong(col)] = out_bf16 ? utq1_f32_to_bf16(acc) : utq1_f32_to_f16(acc);
        """,
    )


@lru_cache(maxsize=None)
def _get_moe_route_plan_kernel():
    _require_mlx()
    return mx.fast.metal_kernel(
        name="utq1_mlx_moe_route_plan",
        input_names=["sorted_keys", "params"],
        output_names=["sorted_slots", "slot_to_sorted", "chunks_i32", "chunk_meta"],
        header=UTQ1_MLX_HEADER,
        source="""
        threadgroup uint s_sg_tot[8];
        threadgroup uint s_sg_off[8];
        threadgroup uint s_strip_tot;

        uint total_slots = uint(params[0]);
        uint num_experts = uint(params[1]);

        uint tid = thread_index_in_threadgroup;
        uint sg = tid >> 5u;
        uint lane = tid & 31u;

        // 1. Populate sorted_slots & inverse map slot_to_sorted (invalid IDs map to -1)
        for (uint i = tid; i < total_slots; i += uint(kUtqThreads)) {
            ulong key = sorted_keys[i];
            uint eid = uint(key >> 32ul);
            uint slot = uint(key & 0xFFFFFFFFul);
            bool active = (eid < num_experts);
            sorted_slots[i] = active ? int(slot) : -1;
            slot_to_sorted[slot] = active ? int(i) : -1;
        }

        // 2. Partition experts into 32-slot MMA chunks in 256-expert strips (arbitrary E >= 1)
        uint running_chunks = 0u;
        for (uint e_base = 0u; e_base < num_experts; e_base += uint(kUtqThreads)) {
            uint e = e_base + tid;
            uint lo = 0u, cnt = 0u, nc = 0u;
            if (e < num_experts) {
                uint a = 0u, b = total_slots;
                while (a < b) {
                    uint mid = a + ((b - a) >> 1u);
                    if (uint(sorted_keys[mid] >> 32ul) < e) a = mid + 1u;
                    else b = mid;
                }
                lo = a;
                uint b2 = total_slots;
                while (a < b2) {
                    uint mid = a + ((b2 - a) >> 1u);
                    if (uint(sorted_keys[mid] >> 32ul) <= e) a = mid + 1u;
                    else b2 = mid;
                }
                cnt = a - lo;
                nc = (cnt + 31u) >> 5u;
            }
            uint sg_excl = simd_prefix_exclusive_sum(nc);
            uint sg_tot = simd_sum(nc);
            if (lane == 0u) s_sg_tot[sg] = sg_tot;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg == 0u) {
                uint v = (lane < 8u) ? s_sg_tot[lane] : 0u;
                uint p = simd_prefix_exclusive_sum(v);
                uint strip_sum = simd_sum(v);
                if (lane < 8u) s_sg_off[lane] = p;
                if (lane == 0u) s_strip_tot = strip_sum;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint ch_base = running_chunks + s_sg_off[sg] + sg_excl;
            for (uint c = 0u; c < nc; ++c) {
                ulong ch = ulong(ch_base + c);
                uint off = c * 32u;
                chunks_i32[ch * 3ul + 0ul] = int(e);
                chunks_i32[ch * 3ul + 1ul] = int(lo + off);
                chunks_i32[ch * 3ul + 2ul] = int(min(32u, cnt - off));
            }
            running_chunks += s_strip_tot;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 3. Publish dynamic [num_chunks, num_active] metadata on device (zero host syncs!)
        if (tid == 0u) {
            uint a = 0u, b = total_slots;
            while (a < b) {
                uint mid = a + ((b - a) >> 1u);
                if (uint(sorted_keys[mid] >> 32ul) < num_experts) a = mid + 1u;
                else b = mid;
            }
            chunk_meta[0] = int(running_chunks);
            chunk_meta[1] = int(a);
        }
        """,
    )


@lru_cache(maxsize=None)
def _get_moe_prefill_role_mma_kernel(input_is_f32: bool):
    _require_mlx()
    in_decl = "x_f32" if input_is_f32 else "x_u16"
    load_xv = (
        "x_f32[ulong(row_in) * ulong(kp) + ulong(kk)]"
        if input_is_f32
        else "utq1_h2f(x_u16[ulong(row_in) * ulong(kp) + ulong(kk)], x_bf16)"
    )
    row_in_expr = "s_pos[r]" if input_is_f32 else "(s_slots[r] / topk)"
    row_in_expr_a = "s_pos[rm]" if input_is_f32 else "(s_slots[rm] / topk)"
    return mx.fast.metal_kernel(
        name=f"utq1_mlx_moe_prefill_role_mma_u8k_{'f32' if input_is_f32 else 'u16'}",
        input_names=[
            "trellis_slab", "su_slab", "sv_slab", "offsets_u64", "meta_i32",
            in_decl, "sorted_slots", "chunks_i32", "chunk_meta", "params",
        ],
        output_names=["dst_sorted"],
        header=UTQ1_MLX_HEADER,
        source=f"""
        union Utq1MoeBaseSmem {{
            struct {{
                half a[32][16];
                half b[16][64];
            }} st;
            float c[32][64];
        }};
        threadgroup Utq1MoeBaseSmem sm;
        threadgroup int s_slots[32];
        threadgroup int s_pos[32];
        threadgroup int s_row_e[32];

        int num_roles = params[0], role_idx = params[1], kp = params[2], np = params[3];
        int topk = params[4], x_bf16 = params[5];
        int num_chunks = chunk_meta[0];

        uint tid = thread_index_in_threadgroup;
        int sg = int(tid >> 5u);
        int lane = int(tid & 31u);
        int sg_m = sg >> 2;
        int sg_n = sg & 3;

        int n0 = int(threadgroup_position_in_grid.x) * 64;
        int ch = int(threadgroup_position_in_grid.y);
        if (ch >= num_chunks || n0 >= np) return;

        int eid = chunks_i32[ch * 3 + 0];
        int slot_begin = chunks_i32[ch * 3 + 1];
        int count = chunks_i32[ch * 3 + 2];

        int entry = eid * num_roles + role_idx;
        device const uint* trellis = trellis_slab + offsets_u64[entry * 3 + 0];
        device const ushort* su = su_slab + offsets_u64[entry * 3 + 1];
        device const ushort* sv = sv_slab + offsets_u64[entry * 3 + 2];
        int k2 = meta_i32[entry * 4 + 0];
        int scale_bf16 = meta_i32[entry * 4 + 1];

        int tiles_k = kp / 16;
        int tiles_n = np / 16;
        int nt_base = n0 / 16;
        int ntiles = min((np - n0) / 16, 4);

        if (tid < 32u) {{
            int r = int(tid);
            if (r < count) {{
                s_pos[r] = slot_begin + r;
                s_slots[r] = sorted_slots[slot_begin + r];
            }} else {{
                s_pos[r] = -1;
                s_slots[r] = -1;
            }}
            s_row_e[r] = 0;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int r = sg; r < 32; r += kUtqSimdGroups) {{
            int active = s_pos[r];
            uint amax = 0u, bad = 0u;
            if (active >= 0) {{
                int row_in = {row_in_expr};
                for (int kk = lane; kk < kp; kk += 32) {{
                    float xv = {load_xv};
                    float qv = utq1_fmul_ieee(xv, utq1_h2f(su[kk], scale_bf16));
                    uint b = as_type<uint>(qv) & 0x7FFFFFFFu;
                    bad |= (b >= 0x7F800000u) ? 1u : 0u;
                    amax = (b > amax) ? b : amax;
                }}
            }}
            amax = simd_max(amax);
            bad = simd_or(bad);
            if (lane == 0) {{
                s_row_e[r] = (active < 0 || bad != 0u || amax == 0u) ? 0 : (utq1_floor_log2(amax) - 13);
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (int kt = 0; kt < tiles_k; ++kt) {{
            for (int idx = int(tid); idx < 32 * 16; idx += kUtqThreads) {{
                int rm = idx >> 4;
                int rk = idx & 15;
                if (s_pos[rm] >= 0) {{
                    int kk = kt * 16 + rk;
                    int row_in = {row_in_expr_a};
                    float xv = {load_xv};
                    float qv = utq1_fmul_ieee(xv, utq1_h2f(su[kk], scale_bf16));
                    sm.st.a[rm][rk] = as_type<half>(utq1_scale_pow2_to_f16(qv, s_row_e[rm]));
                }} else {{
                    sm.st.a[rm][rk] = half(0.0h);
                }}
            }}

            if (sg < 4) {{
                int c = lane >> 2;
                int r = 2 * (lane & 3);
                int nc = sg * 16 + c;
                if (sg < ntiles) {{
                    device const uint* tile = trellis + (long(kt) * tiles_n + (nt_base + sg)) * (4L * k2);
                    half2 cw[4];
                    utq1_lane_cw_dev(tile, k2, lane, cw);
                    sm.st.b[r + 0][nc]     = cw[0].x;
                    sm.st.b[r + 1][nc]     = cw[0].y;
                    sm.st.b[r + 8][nc]     = cw[1].x;
                    sm.st.b[r + 9][nc]     = cw[1].y;
                    sm.st.b[r + 0][nc + 8] = cw[2].x;
                    sm.st.b[r + 1][nc + 8] = cw[2].y;
                    sm.st.b[r + 8][nc + 8] = cw[3].x;
                    sm.st.b[r + 9][nc + 8] = cw[3].y;
                }} else {{
                    sm.st.b[r + 0][nc]     = half(0.0h);
                    sm.st.b[r + 1][nc]     = half(0.0h);
                    sm.st.b[r + 8][nc]     = half(0.0h);
                    sm.st.b[r + 9][nc]     = half(0.0h);
                    sm.st.b[r + 0][nc + 8] = half(0.0h);
                    sm.st.b[r + 1][nc + 8] = half(0.0h);
                    sm.st.b[r + 8][nc + 8] = half(0.0h);
                    sm.st.b[r + 9][nc + 8] = half(0.0h);
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int ks = 0; ks < 16; ks += 8) {{
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, &sm.st.a[sg_m * 16 + 0][ks], 16);
                simdgroup_load(a1, &sm.st.a[sg_m * 16 + 8][ks], 16);
                simdgroup_load(b0, &sm.st.b[ks][sg_n * 16 + 0], 64);
                simdgroup_load(b1, &sm.st.b[ks][sg_n * 16 + 8], 64);
                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
                simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}

        simdgroup_store(acc00, &sm.c[sg_m * 16 + 0][sg_n * 16 + 0], 64);
        simdgroup_store(acc01, &sm.c[sg_m * 16 + 0][sg_n * 16 + 8], 64);
        simdgroup_store(acc10, &sm.c[sg_m * 16 + 8][sg_n * 16 + 0], 64);
        simdgroup_store(acc11, &sm.c[sg_m * 16 + 8][sg_n * 16 + 8], 64);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int idx = int(tid); idx < 32 * 64; idx += kUtqThreads) {{
            int rm = idx >> 6;
            int rn = idx & 63;
            int pos = s_pos[rm];
            int gn = n0 + rn;
            if (pos >= 0 && gn < np) {{
                float sv_f = utq1_h2f(sv[gn], scale_bf16);
                dst_sorted[ulong(pos) * ulong(np) + ulong(gn)] = utq1_h16_elem_f32(sm.c[rm][rn], sv_f, s_row_e[rm]);
            }}
        }}
        """,
    )


@lru_cache(maxsize=None)
def _get_moe_apply_act_kernel():
    _require_mlx()
    return mx.fast.metal_kernel(
        name="utq1_mlx_moe_apply_act_dyn",
        input_names=["gate_sorted", "up_sorted", "chunk_meta", "params", "clamp_f32"],
        output_names=["act_sorted"],
        header=UTQ1_MLX_HEADER,
        source="""
        int num_active = chunk_meta[1];
        int inter = params[0], has_up = params[1], act_kind = params[2];
        float clamp_limit = clamp_f32[0];
        int col = int(thread_position_in_grid.x);
        int row = int(thread_position_in_grid.y);
        if (col >= inter || row >= num_active) return;
        ulong idx = ulong(row) * ulong(inter) + ulong(col);
        float gv = gate_sorted[idx];
        float uv = has_up ? up_sorted[idx] : 1.0f;
        act_sorted[idx] = utq1_moe_act(gv, uv, act_kind, clamp_limit);
        """,
    )


@lru_cache(maxsize=None)
def _get_moe_reduce_sorted_kernel():
    _require_mlx()
    return mx.fast.metal_kernel(
        name="utq1_mlx_moe_reduce_sorted",
        input_names=["y_sorted", "slot_to_sorted", "topk_weights_f32", "params"],
        output_names=["out"],
        header=UTQ1_MLX_HEADER,
        source="""
        int m = params[0], h = params[1], topk = params[2], out_bf16 = params[3];
        int col = int(thread_position_in_grid.x);
        int tok = int(thread_position_in_grid.y);
        if (col >= h || tok >= m) return;
        float acc = 0.0f;
        for (int k = 0; k < topk; ++k) {
            int slot = tok * topk + k;
            int pos = slot_to_sorted[slot];
            if (pos < 0) continue;
            float w = topk_weights_f32[slot];
            if ((as_type<uint>(w) & 0x7FFFFFFFu) == 0u) continue;
            float prod = utq1_fmul_ieee(w, y_sorted[ulong(pos) * ulong(h) + ulong(col)]);
            acc = utq1_fadd_ieee(acc, prod);
        }
        out[ulong(tok) * ulong(h) + ulong(col)] = out_bf16 ? utq1_f32_to_bf16(acc) : utq1_f32_to_f16(acc);
        """,
    )


# ============================================================================
# Public MLX functional API
# ============================================================================

def _validate_trellis_mlx(trellis, k2: int) -> Tuple[int, int]:
    validate_k2(k2)
    if trellis.ndim != 3:
        raise ValueError(f"trellis must be 3D [K/16, N/16, 8*k2], got ndim={trellis.ndim}")
    if trellis.dtype != mx.int16:
        raise ValueError(f"trellis must have dtype int16, got {trellis.dtype}")
    tiles_k, tiles_n, words = (int(trellis.shape[0]), int(trellis.shape[1]), int(trellis.shape[2]))
    if tiles_k <= 0 or tiles_n <= 0:
        raise ValueError(f"trellis tile dimensions must be positive, got ({tiles_k}, {tiles_n})")
    if words != 8 * int(k2):
        raise ValueError(f"trellis last dim must be 8*k2={8 * int(k2)}, got {words}")
    return tiles_k, tiles_n


def _validate_dense_mlx(
    x, trellis, su, sv, k2: int, *, bias=None, out_dtype=None
) -> Tuple[int, int, int, object]:
    tiles_k, tiles_n = _validate_trellis_mlx(trellis, k2)
    k = tiles_k * 16
    n = tiles_n * 16
    if x.ndim < 2:
        raise ValueError(f"x must have at least 2 dimensions [..., K], got shape {x.shape}")
    if x.dtype not in (mx.float16, mx.bfloat16):
        raise ValueError(f"x must have dtype float16 or bfloat16, got {x.dtype}")
    if int(x.shape[-1]) != k:
        raise ValueError(f"x last dim {x.shape[-1]} does not match trellis K={k}")
    if su.ndim != 1 or int(su.shape[0]) != k:
        raise ValueError(f"su must be 1D of length K={k}, got shape {su.shape}")
    if sv.ndim != 1 or int(sv.shape[0]) != n:
        raise ValueError(f"sv must be 1D of length N={n}, got shape {sv.shape}")
    if su.dtype not in (mx.float16, mx.bfloat16) or sv.dtype != su.dtype:
        raise ValueError(f"su and sv must share dtype float16 or bfloat16, got {su.dtype} and {sv.dtype}")
    resolved_out = x.dtype if out_dtype is None else out_dtype
    if resolved_out not in (mx.float16, mx.bfloat16, mx.float32):
        raise ValueError(f"out_dtype must be float16, bfloat16, or float32, got {resolved_out}")
    if bias is not None:
        if bias.ndim != 1 or int(bias.shape[0]) != n:
            raise ValueError(f"bias must be 1D of length N={n}, got shape {bias.shape}")
        if bias.dtype not in (mx.float16, mx.bfloat16, mx.float32):
            raise ValueError(f"bias must have dtype float16, bfloat16, or float32, got {bias.dtype}")
    m = 0 if int(x.size) == 0 else int(x.size // k)
    return m, k, n, resolved_out


_MLX_GRID_MAX_I32 = 0x7FFFFFFF


def _check_mlx_grid_i32(gx: int, gy: int = 1, gz: int = 1, *, op: str) -> None:
    """Reject MLX metal_kernel grid dimensions outside signed int32 range (mlx fast.cpp binding limit)."""
    if gx <= 0 or gy <= 0 or gz <= 0 or gx > _MLX_GRID_MAX_I32 or gy > _MLX_GRID_MAX_I32 or gz > _MLX_GRID_MAX_I32:
        raise ValueError(
            f"{op}: Metal dispatch grid ({gx}, {gy}, {gz}) exceeds signed 32-bit MLX binding limit ({_MLX_GRID_MAX_I32})"
        )


def utq1_codeword_sweep_mlx():
    """Run hardware Metal utq1_cw2 across all 65,536 states; returns mx.array [65536] float16."""
    _require_mlx()
    k = _get_codeword_sweep_kernel()
    dummy = mx.zeros((1,), dtype=mx.uint32)
    (out_u32,) = k(
        inputs=[dummy],
        grid=(32768, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(32768,)],
        output_dtypes=[mx.uint32],
    )
    return out_u32.view(mx.float16).reshape((65536,))


def utq1_decode_tiles_mlx(trellis, k2: int, ids=None):
    """Decode UTQ1 trellis [K/16, N/16, 8*k2] (int16) -> [num_ids, K, 16] float16."""
    _require_mlx()
    tiles_k, tiles_n = _validate_trellis_mlx(trellis, k2)
    if ids is None:
        ids_i32 = mx.arange(tiles_n, dtype=mx.int32)
    else:
        if ids.ndim != 1:
            raise ValueError(f"ids must be 1D, got shape {ids.shape}")
        if ids.dtype not in (mx.int16, mx.int32, mx.int64, mx.uint16, mx.uint32):
            raise ValueError(f"ids must have an integer dtype, got {ids.dtype}")
        if int(ids.shape[0]) == 0:
            return mx.zeros((0, tiles_k * 16, 16), dtype=mx.float16)
        if bool(mx.any((ids < 0) | (ids >= tiles_n)).item()):
            raise ValueError(f"ids contains out-of-range column-tile indices for tiles_n={tiles_n}")
        ids_i32 = mx.contiguous(ids.astype(mx.int32))
    num_ids = int(ids_i32.shape[0])
    if num_ids == 0:
        return mx.zeros((0, tiles_k * 16, 16), dtype=mx.float16)
    tr_u32 = mx.contiguous(trellis).view(mx.uint32)
    params = mx.array([tiles_k, tiles_n, k2, num_ids], dtype=mx.int32)
    total_sg = num_ids * tiles_k
    num_tg = (total_sg + 7) // 8
    _check_mlx_grid_i32(num_tg * 256, 1, 1, op="utq1_decode_tiles_mlx")
    (out_u16,) = _get_decode_tiles_kernel()(
        inputs=[tr_u32, ids_i32, params],
        grid=(num_tg * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(num_ids, tiles_k * 16, 16)],
        output_dtypes=[mx.uint16],
    )
    return out_u16.view(mx.float16)


def utq1_dequant_nk_mlx(trellis, k2: int):
    """Coalesced dequantization of UTQ1 trellis [K/16, N/16, 8*k2] -> W_f16 [N, K] row-major float16."""
    _require_mlx()
    tiles_k, tiles_n = _validate_trellis_mlx(trellis, k2)
    k = tiles_k * 16
    n = tiles_n * 16
    tr_u32 = mx.contiguous(trellis).view(mx.uint32)
    params = mx.array([k, n, k2], dtype=mx.int32)
    kb_count = (tiles_k + 7) // 8
    _check_mlx_grid_i32(tiles_n * 256, kb_count, 1, op="utq1_dequant_nk_mlx")
    (w16,) = _get_dequant_nk_kernel(int(k2))(
        inputs=[tr_u32, params],
        grid=(tiles_n * 256, kb_count, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(n, k)],
        output_dtypes=[mx.float16],
    )
    return w16


def utq1_row_exp_mlx(x, su):
    """Exact Mode H16 row exponents and scaled FP16 activations (row_exp [M] int32, a16 [M, K] float16)."""
    _require_mlx()
    if x.ndim < 2 or x.dtype not in (mx.float16, mx.bfloat16):
        raise ValueError(f"x must be >=2D float16/bfloat16, got shape {x.shape}, dtype {x.dtype}")
    if su.ndim != 1 or su.dtype not in (mx.float16, mx.bfloat16):
        raise ValueError(f"su must be 1D float16/bfloat16, got shape {su.shape}, dtype {su.dtype}")
    k = int(su.shape[0])
    if k <= 0 or (k % 16) != 0 or int(x.shape[-1]) != k:
        raise ValueError(f"invalid K={k} for x shape {x.shape}")
    m = 0 if int(x.size) == 0 else int(x.size // k)
    if m == 0:
        return mx.zeros((0,), dtype=mx.int32), mx.zeros((0, k), dtype=mx.float16)
    _check_mlx_grid_i32(m * 256, 1, 1, op="utq1_row_exp_mlx")
    x_bf16 = 1 if x.dtype == mx.bfloat16 else 0
    scale_bf16 = 1 if su.dtype == mx.bfloat16 else 0
    x2d = mx.contiguous(x.reshape(m, k))
    re_params = mx.array([m, k, x_bf16, scale_bf16], dtype=mx.int32)
    row_exp, a16 = _get_row_exp_kernel()(
        inputs=[x2d.view(mx.uint16), mx.contiguous(su).view(mx.uint16), re_params],
        grid=(m * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(m,), (m, k)],
        output_dtypes=[mx.int32, mx.float16],
    )
    return row_exp, a16


def utq1_h16_epilogue_mlx(c32, sv, row_exp, *, bias=None, out_dtype=None):
    """Exact zero-FP64 Mode H16 epilogue: out = cast(c32 * sv * 2^row_exp) + bias."""
    _require_mlx()
    if c32.ndim < 2 or c32.dtype != mx.float32:
        raise ValueError(f"c32 must be >=2D float32, got shape {c32.shape}, dtype {c32.dtype}")
    if sv.ndim != 1 or sv.dtype not in (mx.float16, mx.bfloat16):
        raise ValueError(f"sv must be 1D float16/bfloat16, got shape {sv.shape}, dtype {sv.dtype}")
    n = int(sv.shape[0])
    if n <= 0 or int(c32.shape[-1]) != n:
        raise ValueError(f"sv length {n} does not match c32 last dim {c32.shape[-1]}")
    m = 0 if int(c32.size) == 0 else int(c32.size // n)
    if row_exp.ndim != 1 or row_exp.dtype != mx.int32 or int(row_exp.shape[0]) != m:
        raise ValueError(f"row_exp must be 1D int32 of length M={m}, got shape {row_exp.shape}, dtype {row_exp.dtype}")
    resolved_out = sv.dtype if out_dtype is None else out_dtype
    if resolved_out not in (mx.float16, mx.bfloat16, mx.float32):
        raise ValueError(f"out_dtype must be float16, bfloat16, or float32, got {resolved_out}")
    if bias is not None:
        if bias.ndim != 1 or int(bias.shape[0]) != n or bias.dtype not in (mx.float16, mx.bfloat16, mx.float32):
            raise ValueError(f"bias must be 1D float16/bfloat16/float32 of length {n}")
    if m == 0:
        return mx.zeros((*c32.shape[:-1], n), dtype=resolved_out)
    scale_bf16 = 1 if sv.dtype == mx.bfloat16 else 0
    is_f32_out = resolved_out == mx.float32
    out_bf16 = 1 if resolved_out == mx.bfloat16 else 0
    has_bias = 1 if bias is not None else 0
    if has_bias:
        b_arr = mx.contiguous(bias.astype(mx.float32)) if is_f32_out else mx.contiguous(bias.astype(resolved_out)).view(mx.uint16)
    else:
        b_arr = mx.zeros((1,), dtype=mx.float32 if is_f32_out else mx.uint16)
    ep_params = mx.array([m, n, scale_bf16, out_bf16, has_bias], dtype=mx.int32)
    ep_gx = ((n + 15) // 16) * 16
    ep_gy = ((m + 15) // 16) * 16
    _check_mlx_grid_i32(ep_gx, ep_gy, 1, op="utq1_h16_epilogue_mlx")
    (out_raw,) = _get_h16_epilogue_kernel(is_f32_out)(
        inputs=[mx.contiguous(c32.reshape(m, n)), mx.contiguous(sv).view(mx.uint16), mx.contiguous(row_exp), b_arr, ep_params],
        grid=(ep_gx, ep_gy, 1),
        threadgroup=(16, 16, 1),
        output_shapes=[(m, n)],
        output_dtypes=[mx.float32 if is_f32_out else mx.uint16],
    )
    out = out_raw if is_f32_out else out_raw.view(resolved_out)
    return out.reshape(*c32.shape[:-1], n)


def _dtype_flags(x_dtype, scale_dtype, out_dtype) -> Tuple[int, int, int, bool]:
    x_bf16 = 1 if x_dtype == mx.bfloat16 else 0
    scale_bf16 = 1 if scale_dtype == mx.bfloat16 else 0
    is_f32_out = out_dtype == mx.float32
    out_bf16 = 1 if out_dtype == mx.bfloat16 else 0
    return x_bf16, scale_bf16, out_bf16, is_f32_out


def utq1_gemv_mlx(
    x, trellis, su, sv, k2: int,
    *, bias=None, out_dtype=None, ksplit: int = 0,
):
    """Bandwidth-saturated UMA SIMD-group decode GEMV (M = 1..8, Mode F32)."""
    _require_mlx()
    m, k, n, out_dtype = _validate_dense_mlx(x, trellis, su, sv, k2, bias=bias, out_dtype=out_dtype)
    orig_shape = x.shape
    if m == 0:
        return mx.zeros((*orig_shape[:-1], n), dtype=out_dtype)
    x2d = mx.contiguous(x.reshape(m, k))
    x_bf16, scale_bf16, out_bf16, is_f32_out = _dtype_flags(x.dtype, su.dtype, out_dtype)

    tr_u32 = mx.contiguous(trellis).view(mx.uint32)
    su_u16 = mx.contiguous(su).view(mx.uint16)
    sv_u16 = mx.contiguous(sv).view(mx.uint16)
    x_u16 = x2d.view(mx.uint16)

    has_bias = 1 if bias is not None else 0
    if has_bias:
        b_arr = mx.contiguous(bias.astype(mx.float32)) if is_f32_out else mx.contiguous(bias.astype(out_dtype)).view(mx.uint16)
    else:
        b_arr = mx.zeros((1,), dtype=mx.float32 if is_f32_out else mx.uint16)

    rows = 1 if m <= 1 else (2 if m <= 2 else (4 if m <= 4 else 8))
    groups = (n + 63) // 64
    tiles_k = k // 16
    if ksplit <= 0:
        # Auto split-K only when very narrow N underfills Apple Silicon GPU cores AND K is deep enough
        # to amortize the second reduction kernel launch.
        ksplit = 4 if (groups <= 8 and tiles_k >= 256) else (2 if (groups <= 16 and tiles_k >= 256) else 1)
    ksplit = max(1, min(ksplit, tiles_k))

    subnorm_guard = bool(x_bf16 or scale_bf16)
    params = mx.array([m, k, n, k2, ksplit, x_bf16, scale_bf16, out_bf16, has_bias], dtype=mx.int32)
    gx = groups * 256
    gy = (m + rows - 1) // rows
    _check_mlx_grid_i32(gx, gy, ksplit, op="utq1_gemv_mlx")

    if ksplit == 1:
        (out_raw,) = _get_gemv_kernel(rows, is_f32_out, False, int(k2), subnorm_guard)(
            inputs=[tr_u32, su_u16, sv_u16, x_u16, b_arr, params],
            grid=(gx, gy, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(m, n)],
            output_dtypes=[mx.float32 if is_f32_out else mx.uint16],
        )
    else:
        red_gx = ((n + 15) // 16) * 16
        red_gy = ((m + 15) // 16) * 16
        _check_mlx_grid_i32(red_gx, red_gy, 1, op="utq1_splitk_reduce_mlx")
        (partials,) = _get_gemv_kernel(rows, False, True, int(k2), subnorm_guard)(
            inputs=[tr_u32, su_u16, sv_u16, x_u16, b_arr, params],
            grid=(gx, gy, ksplit),
            threadgroup=(256, 1, 1),
            output_shapes=[(ksplit, m, n)],
            output_dtypes=[mx.float32],
        )
        r_params = mx.array([m, n, ksplit, scale_bf16, out_bf16, has_bias], dtype=mx.int32)
        (out_raw,) = _get_splitk_reduce_kernel(is_f32_out, subnorm_guard)(
            inputs=[partials, sv_u16, b_arr, r_params],
            grid=(red_gx, red_gy, 1),
            threadgroup=(16, 16, 1),
            output_shapes=[(m, n)],
            output_dtypes=[mx.float32 if is_f32_out else mx.uint16],
        )

    out = out_raw if is_f32_out else out_raw.view(out_dtype)
    return out.reshape(*orig_shape[:-1], n)


def utq1_prefill_mlx(
    x, trellis, su, sv, k2: int,
    *, bias=None, out_dtype=None, mode: str = "auto",
):
    """Prefill (M >= 9) with exact Mode H16 row-exponent scaling + zero-FP64 exact integer epilogue.

    mode:
      - "auto": Uses Metal 4 MPP Neural Accelerators when available (M >= 16 and int32-safe dims),
        falling back to "dequant_matmul" (M >= 64) or double-pumped "mma" on pre-Metal-4 Macs.
      - "mpp": Coalesced utq1_dequant_nk + Metal 4 MPP matmul2d (half x half -> float) with fused
        in-register exact Mode H16 epilogue (falls back to "dequant_matmul" with warning if unavailable).
      - "mma": Double-pumped simdgroup_half8x8 -> simdgroup_float8x8 MMA (8 KB union SMEM, zero W_f16 buffer).
      - "dequant_matmul": utq1_dequant_nk + FP32-accumulated mx.matmul + utq1_h16_epilogue.
    """
    _require_mlx()
    m, k, n, out_dtype = _validate_dense_mlx(x, trellis, su, sv, k2, bias=bias, out_dtype=out_dtype)
    if mode not in ("auto", "mpp", "mma", "dequant_matmul"):
        raise ValueError(f"Unknown prefill mode {mode!r}; expected 'auto', 'mpp', 'mma', or 'dequant_matmul'")
    orig_shape = x.shape
    if m == 0:
        return mx.zeros((*orig_shape[:-1], n), dtype=out_dtype)

    mpp_dims_ok = (m * k < (1 << 30)) and (n * k < (1 << 30))
    if mode == "auto":
        if has_metal4_mpp_mlx() and m >= 16 and mpp_dims_ok:
            resolved_mode = "mpp"
        elif m >= 64:
            resolved_mode = "dequant_matmul"
        else:
            resolved_mode = "mma"
    elif mode == "mpp":
        if has_metal4_mpp_mlx() and mpp_dims_ok:
            resolved_mode = "mpp"
        else:
            warnings.warn(
                "Metal 4 MPP prefill unavailable for this device/shape; falling back to 'dequant_matmul'",
                RuntimeWarning,
                stacklevel=2,
            )
            resolved_mode = "dequant_matmul"
    else:
        resolved_mode = mode

    x2d = mx.contiguous(x.reshape(m, k))
    x_bf16, scale_bf16, out_bf16, is_f32_out = _dtype_flags(x.dtype, su.dtype, out_dtype)

    tr_u32 = mx.contiguous(trellis).view(mx.uint32)
    sv_u16 = mx.contiguous(sv).view(mx.uint16)

    has_bias = 1 if bias is not None else 0
    if has_bias:
        b_arr = mx.contiguous(bias.astype(mx.float32)) if is_f32_out else mx.contiguous(bias.astype(out_dtype)).view(mx.uint16)
    else:
        b_arr = mx.zeros((1,), dtype=mx.float32 if is_f32_out else mx.uint16)

    # Validate all Metal 32-bit signed grid bounds before launching kernels (R1 P2-1).
    _check_mlx_grid_i32(m * 256, 1, 1, op="utq1_prefill_mlx(row_exp)")
    if resolved_mode == "mpp":
        bm, bn = (64, 64) if (m <= 64 or n < 128) else (64, 128)
        _check_mlx_grid_i32(((n + bn - 1) // bn) * 128, (m + bm - 1) // bm, 1, op="utq1_prefill_mlx(mpp)")
    elif resolved_mode == "mma":
        _check_mlx_grid_i32(((n + 63) // 64) * 256, (m + 31) // 32, 1, op="utq1_prefill_mlx(mma)")

    # Step 1: exact Mode H16 row exponents and FP16 operands a16 = RN16(RN32(x * su) * 2^-e)
    row_exp, a16 = utq1_row_exp_mlx(x2d, su)

    if resolved_mode == "mpp":
        w16 = utq1_dequant_nk_mlx(trellis, k2)  # [N, K] float16
        mpp_params = mx.array([m, k, n, scale_bf16, out_bf16, has_bias], dtype=mx.int32)
        (out_raw,) = _get_prefill_mpp_kernel(bm, bn, is_f32_out)(
            inputs=[a16, w16, sv_u16, row_exp, b_arr, mpp_params],
            grid=(((n + bn - 1) // bn) * 128, (m + bm - 1) // bm, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(m, n)],
            output_dtypes=[mx.float32 if is_f32_out else mx.uint16],
        )
        out = out_raw if is_f32_out else out_raw.view(out_dtype)
        return out.reshape(*orig_shape[:-1], n)

    if resolved_mode == "dequant_matmul":
        w16 = utq1_dequant_nk_mlx(trellis, k2)  # [N, K] float16
        # Accumulate in FP32 so large K never overflows FP16 before sv & 2^row_exp epilogue
        c32 = mx.matmul(a16.astype(mx.float32), w16.astype(mx.float32).T)
        out = utq1_h16_epilogue_mlx(c32, sv, row_exp, bias=bias, out_dtype=out_dtype)
        return out.reshape(*orig_shape[:-1], n)

    mma_params = mx.array([m, k, n, k2, scale_bf16, out_bf16, has_bias], dtype=mx.int32)
    (out_raw,) = _get_prefill_mma_kernel(is_f32_out, int(k2))(
        inputs=[tr_u32, a16, sv_u16, row_exp, b_arr, mma_params],
        grid=(((n + 63) // 64) * 256, (m + 31) // 32, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(m, n)],
        output_dtypes=[mx.float32 if is_f32_out else mx.uint16],
    )
    out = out_raw if is_f32_out else out_raw.view(out_dtype)
    return out.reshape(*orig_shape[:-1], n)


# ============================================================================
# MLX Modules: Utq1Linear & Utq1MoE
# ============================================================================

_BaseModule = nn.Module if HAS_MLX else object


class _Utq1LinearDecodeCache:
    """Non-parameter cache of contiguous views & static M=1 GEMV params for Utq1Linear decode."""

    __slots__ = ("trellis_ref", "su_ref", "sv_ref", "bias_ref", "tr_u32", "su_u16", "sv_u16", "gx", "ksplit", "entries")

    def __init__(self, trellis, su, sv, bias, k: int, n: int) -> None:
        self.trellis_ref = trellis
        self.su_ref = su
        self.sv_ref = sv
        self.bias_ref = bias
        self.tr_u32 = mx.contiguous(trellis).view(mx.uint32)
        self.su_u16 = mx.contiguous(su).view(mx.uint16)
        self.sv_u16 = mx.contiguous(sv).view(mx.uint16)
        groups = (n + 63) // 64
        tiles_k = k // 16
        self.gx = groups * 256
        self.ksplit = 4 if (groups <= 8 and tiles_k >= 256) else (2 if (groups <= 16 and tiles_k >= 256) else 1)
        self.entries: dict = {}


class Utq1Linear(_BaseModule):
    """Drop-in MLX module for a PQX v1.0 UTQ1 linear projection."""

    def __init__(
        self,
        trellis,
        su,
        sv,
        k2: int,
        bias=None,
        *,
        prefill_mode: str = "auto",
        gemv_max_m: int = 8,
    ):
        _require_mlx()
        super().__init__()
        tiles_k, tiles_n = _validate_trellis_mlx(trellis, k2)
        k = tiles_k * 16
        n = tiles_n * 16
        if su.ndim != 1 or int(su.shape[0]) != k:
            raise ValueError(f"su must be 1D of length K={k}, got shape {su.shape}")
        if sv.ndim != 1 or int(sv.shape[0]) != n:
            raise ValueError(f"sv must be 1D of length N={n}, got shape {sv.shape}")
        if su.dtype not in (mx.float16, mx.bfloat16) or sv.dtype != su.dtype:
            raise ValueError(f"su and sv must share dtype float16 or bfloat16, got {su.dtype} and {sv.dtype}")
        if bias is not None:
            if bias.ndim != 1 or int(bias.shape[0]) != n:
                raise ValueError(f"bias must be 1D of length N={n}, got shape {bias.shape}")
            if bias.dtype not in (mx.float16, mx.bfloat16, mx.float32):
                raise ValueError(f"bias must have dtype float16, bfloat16, or float32, got {bias.dtype}")
        if prefill_mode not in ("auto", "mpp", "mma", "dequant_matmul"):
            raise ValueError(f"Unknown prefill_mode {prefill_mode!r}; expected 'auto', 'mpp', 'mma', or 'dequant_matmul'")
        if int(gemv_max_m) < 0:
            raise ValueError(f"gemv_max_m must be >= 0, got {gemv_max_m}")
        self.trellis = mx.contiguous(trellis)
        self.su = mx.contiguous(su)
        self.sv = mx.contiguous(sv)
        self.bias = mx.contiguous(bias) if bias is not None else None
        self.k2 = int(k2)
        self.in_features = k
        self.out_features = n
        self.prefill_mode = prefill_mode
        self.gemv_max_m = int(gemv_max_m)
        self._decode_cache = _Utq1LinearDecodeCache(self.trellis, self.su, self.sv, self.bias, k, n)

    def _get_m1_fast(self, x_dtype):
        dc = self._decode_cache
        if (
            dc.trellis_ref is not self.trellis
            or dc.su_ref is not self.su
            or dc.sv_ref is not self.sv
            or dc.bias_ref is not self.bias
        ):
            dc = _Utq1LinearDecodeCache(self.trellis, self.su, self.sv, self.bias, self.in_features, self.out_features)
            self._decode_cache = dc
        if dc.ksplit != 1:
            return None
        entry = dc.entries.get(x_dtype)
        if entry is None:
            _check_mlx_grid_i32(dc.gx, 1, 1, op="Utq1Linear(m1)")
            x_bf16 = 1 if x_dtype == mx.bfloat16 else 0
            scale_bf16 = 1 if self.su.dtype == mx.bfloat16 else 0
            out_bf16 = x_bf16
            has_bias = 1 if self.bias is not None else 0
            if has_bias:
                b_arr = mx.contiguous(self.bias.astype(x_dtype)).view(mx.uint16)
            else:
                b_arr = mx.zeros((1,), dtype=mx.uint16)
            subnorm_guard = bool(x_bf16 or scale_bf16)
            params = mx.array(
                [1, self.in_features, self.out_features, self.k2, 1, x_bf16, scale_bf16, out_bf16, has_bias],
                dtype=mx.int32,
            )
            kern = _get_gemv_kernel(1, False, False, self.k2, subnorm_guard)
            entry = (kern, dc.tr_u32, dc.su_u16, dc.sv_u16, b_arr, params, dc.gx)
            dc.entries[x_dtype] = entry
        return entry

    def __call__(self, x):
        if x.ndim < 2 or int(x.shape[-1]) != self.in_features:
            raise ValueError(f"x must be >=2D with last dim {self.in_features}, got shape {x.shape}")
        m = 0 if int(x.size) == 0 else int(x.size // self.in_features)
        if m == 0:
            if x.dtype not in (mx.float16, mx.bfloat16):
                raise ValueError(f"x must have dtype float16 or bfloat16, got {x.dtype}")
            return mx.zeros((*x.shape[:-1], self.out_features), dtype=x.dtype)
        if m == 1 and self.gemv_max_m >= 1 and x.dtype in (mx.float16, mx.bfloat16):
            fast = self._get_m1_fast(x.dtype)
            if fast is not None:
                kern, tr_u32, su_u16, sv_u16, b_arr, params, gx = fast
                x_u16 = mx.contiguous(x.reshape(1, self.in_features)).view(mx.uint16)
                (out_raw,) = kern(
                    inputs=[tr_u32, su_u16, sv_u16, x_u16, b_arr, params],
                    grid=(gx, 1, 1),
                    threadgroup=(256, 1, 1),
                    output_shapes=[(1, self.out_features)],
                    output_dtypes=[mx.uint16],
                )
                return out_raw.view(x.dtype).reshape(*x.shape[:-1], self.out_features)
        if m <= self.gemv_max_m:
            return utq1_gemv_mlx(x, self.trellis, self.su, self.sv, self.k2, bias=self.bias)
        return utq1_prefill_mlx(
            x, self.trellis, self.su, self.sv, self.k2, bias=self.bias, mode=self.prefill_mode
        )


class Utq1MoE(_BaseModule):
    """Fused routed-expert UTQ1 MoE module on Apple Silicon Unified Memory.

    Supports per-expert mixed k2 AND split gate/up k2 in a single packed UMA slab.
    Dispatches exact Mode F32 for decode (M <= 8 or M*topk <= 4*E) and exact Mode H16
    grouped-expert MMA for prefill (M > 8 and M*topk > 4*E).
    """

    def __init__(
        self,
        experts: Sequence[dict],
        *,
        act_kind: int = ACT_SILU,
        clamp_limit: float = 0.0,
    ):
        _require_mlx()
        super().__init__()
        if not experts:
            raise ValueError("Utq1MoE requires at least one expert")
        self.act_kind = int(act_kind)
        if self.act_kind not in (ACT_SILU, ACT_GELU_TANH, ACT_RELU2):
            raise ValueError(f"Unsupported act_kind={self.act_kind}; expected ACT_SILU/ACT_GELU_TANH/ACT_RELU2")
        self.clamp_limit = float(clamp_limit)
        if not math.isfinite(self.clamp_limit) or self.clamp_limit < 0.0:
            raise ValueError(f"clamp_limit must be finite and >= 0, got {clamp_limit}")
        if self.clamp_limit > 0.0 and self.act_kind != ACT_SILU:
            raise ValueError("clamp_limit > 0 is only supported for ACT_SILU")

        self.num_experts = len(experts)
        self.has_up = self.act_kind != ACT_RELU2
        self.num_roles = 3 if self.has_up else 2
        role_names = ("gate", "up", "down") if self.has_up else ("gate", "down")

        tr_chunks = []
        su_chunks = []
        sv_chunks = []
        offsets_rows: List[List[int]] = []
        meta_rows: List[List[int]] = []
        tr_off = 0
        su_off = 0
        sv_off = 0
        hidden_size: Optional[int] = None
        inter_size: Optional[int] = None

        for eid, exp in enumerate(experts):
            if self.has_up and ("up" not in exp or exp["up"] is None):
                raise ValueError(f"Expert {eid} missing required 'up' projection for gated activation {self.act_kind}")
            if not self.has_up and exp.get("up") is not None:
                raise ValueError(f"Expert {eid} provides 'up' projection for non-gated ACT_RELU2")
            for rname in role_names:
                if rname not in exp or exp[rname] is None:
                    raise ValueError(f"Expert {eid} missing required projection {rname!r}")
                leaf = exp[rname]
                k2 = validate_k2(leaf["k2"])
                tiles_k, tiles_n = _validate_trellis_mlx(leaf["trellis"], k2)
                kp = tiles_k * 16
                np_dim = tiles_n * 16
                su = leaf["su"]
                sv = leaf["sv"]
                if su.ndim != 1 or int(su.shape[0]) != kp:
                    raise ValueError(f"Expert {eid}.{rname} su shape {su.shape} != ({kp},)")
                if sv.ndim != 1 or int(sv.shape[0]) != np_dim:
                    raise ValueError(f"Expert {eid}.{rname} sv shape {sv.shape} != ({np_dim},)")
                if su.dtype not in (mx.float16, mx.bfloat16) or sv.dtype != su.dtype:
                    raise ValueError(f"Expert {eid}.{rname} su/sv must share dtype float16 or bfloat16")
                if hidden_size is None:
                    hidden_size = kp
                    inter_size = np_dim
                elif rname in ("gate", "up"):
                    if kp != hidden_size or np_dim != inter_size:
                        raise ValueError(
                            f"Expert {eid}.{rname} shape ({kp}, {np_dim}) != ({hidden_size}, {inter_size})"
                        )
                else:
                    if kp != inter_size or np_dim != hidden_size:
                        raise ValueError(
                            f"Expert {eid}.down shape ({kp}, {np_dim}) != ({inter_size}, {hidden_size})"
                        )
                tr_u32 = mx.contiguous(leaf["trellis"]).view(mx.uint32).reshape(-1)
                if int(tr_u32.size) % 4 != 0:
                    raise ValueError("UTQ1 trellis uint32 count must be a multiple of 4 (16 B aligned)")
                su_u16 = mx.contiguous(su).view(mx.uint16).reshape(-1)
                sv_u16 = mx.contiguous(sv).view(mx.uint16).reshape(-1)
                scale_bf16 = 1 if su.dtype == mx.bfloat16 else 0
                offsets_rows.append([tr_off, su_off, sv_off])
                meta_rows.append([k2, scale_bf16, kp, np_dim])
                tr_chunks.append(tr_u32)
                su_chunks.append(su_u16)
                sv_chunks.append(sv_u16)
                tr_off += int(tr_u32.size)
                su_off += int(su_u16.size)
                sv_off += int(sv_u16.size)

        assert hidden_size is not None and inter_size is not None
        self.hidden_size = hidden_size
        self.intermediate_size = inter_size
        self.max_k2_le8 = all(row[0] <= 8 for row in meta_rows)
        self.trellis_slab = mx.concatenate(tr_chunks, axis=0)
        self.su_slab = mx.concatenate(su_chunks, axis=0)
        self.sv_slab = mx.concatenate(sv_chunks, axis=0)
        self.offsets_u64 = mx.array(offsets_rows, dtype=mx.uint64).reshape(-1)
        self.meta_i32 = mx.array(meta_rows, dtype=mx.int32).reshape(-1)
        self._clamp_arr = mx.array([self.clamp_limit], dtype=mx.float32)
        self._sh16_u32 = mx.array(16, dtype=mx.uint32)
        self._f32_param_cache: dict = {}

    @classmethod
    def from_packed_slabs(
        cls,
        *,
        trellis_slab,
        su_slab,
        sv_slab,
        offsets_u64,
        meta_i32,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        act_kind: int = ACT_SILU,
        clamp_limit: float = 0.0,
        max_k2: Optional[int] = None,
    ) -> "Utq1MoE":
        """Construct ``Utq1MoE`` directly from pre-packed contiguous UMA slabs (fast multi-expert load)."""
        _require_mlx()
        if num_experts <= 0 or hidden_size <= 0 or intermediate_size <= 0:
            raise ValueError("num_experts, hidden_size, and intermediate_size must be positive")
        if (hidden_size % 16) != 0 or (intermediate_size % 16) != 0:
            raise ValueError("hidden_size and intermediate_size must be multiples of 16")
        act_k = int(act_kind)
        if act_k not in (ACT_SILU, ACT_GELU_TANH, ACT_RELU2):
            raise ValueError(f"Unsupported act_kind={act_k}")
        clamp_v = float(clamp_limit)
        if not math.isfinite(clamp_v) or clamp_v < 0.0:
            raise ValueError(f"clamp_limit must be finite and >= 0, got {clamp_limit}")
        if clamp_v > 0.0 and act_k != ACT_SILU:
            raise ValueError("clamp_limit > 0 is only supported for ACT_SILU")
        num_roles = 3 if act_k != ACT_RELU2 else 2
        if int(offsets_u64.size) != num_experts * num_roles * 3 or offsets_u64.dtype != mx.uint64:
            raise ValueError("Invalid offsets_u64 shape or dtype")
        if int(meta_i32.size) != num_experts * num_roles * 4 or meta_i32.dtype != mx.int32:
            raise ValueError("Invalid meta_i32 shape or dtype")
        if trellis_slab.dtype != mx.uint32 or su_slab.dtype != mx.uint16 or sv_slab.dtype != mx.uint16:
            raise ValueError("Invalid slab dtypes: expected uint32 trellis_slab and uint16 su_slab/sv_slab")

        obj = cls.__new__(cls)
        _BaseModule.__init__(obj)
        obj.act_kind = act_k
        obj.clamp_limit = clamp_v
        obj.num_experts = int(num_experts)
        obj.has_up = act_k != ACT_RELU2
        obj.num_roles = num_roles
        obj.hidden_size = int(hidden_size)
        obj.intermediate_size = int(intermediate_size)
        obj.max_k2_le8 = (max_k2 is not None and int(max_k2) <= 8)
        obj.trellis_slab = mx.contiguous(trellis_slab).reshape(-1)
        obj.su_slab = mx.contiguous(su_slab).reshape(-1)
        obj.sv_slab = mx.contiguous(sv_slab).reshape(-1)
        obj.offsets_u64 = mx.contiguous(offsets_u64).reshape(-1)
        obj.meta_i32 = mx.contiguous(meta_i32).reshape(-1)
        obj._clamp_arr = mx.array([clamp_v], dtype=mx.float32)
        obj._sh16_u32 = mx.array(16, dtype=mx.uint32)
        obj._f32_param_cache = {}
        return obj

    def _get_f32_decode_entry(self, m: int, topk: int, x_bf16: int):
        key = (m, topk, x_bf16)
        entry = self._f32_param_cache.get(key)
        if entry is None:
            total_slots = m * topk
            gu_gx = ((self.intermediate_size + 63) // 64) * 256
            dn_gx = ((self.hidden_size + 63) // 64) * 256
            rd_gx = ((self.hidden_size + 15) // 16) * 16
            rd_gy = ((m + 15) // 16) * 16
            _check_mlx_grid_i32(gu_gx, total_slots, 1, op="Utq1MoE(f32_gu)")
            _check_mlx_grid_i32(dn_gx, total_slots, 1, op="Utq1MoE(f32_down)")
            _check_mlx_grid_i32(rd_gx, rd_gy, 1, op="Utq1MoE(f32_reduce)")
            gu_params = mx.array(
                [m, self.hidden_size, self.intermediate_size, topk, self.num_experts, self.num_roles, x_bf16, self.act_kind],
                dtype=mx.int32,
            )
            down_params = mx.array(
                [m, self.hidden_size, self.intermediate_size, topk, self.num_experts, self.num_roles],
                dtype=mx.int32,
            )
            red_params = mx.array([m, self.hidden_size, topk, self.num_experts, x_bf16], dtype=mx.int32)
            entry = (
                _get_moe_gu_kernel(self.max_k2_le8),
                _get_moe_down_kernel(self.max_k2_le8),
                _get_moe_reduce_kernel(),
                gu_params,
                down_params,
                red_params,
                gu_gx,
                dn_gx,
                rd_gx,
                rd_gy,
            )
            if m <= 8:
                self._f32_param_cache[key] = entry
        return entry

    def __call__(self, x, topk_ids, topk_weights):
        if x.ndim < 2 or x.dtype not in (mx.float16, mx.bfloat16):
            raise ValueError(f"x must be >=2D float16/bfloat16, got shape {x.shape}, dtype {x.dtype}")
        if int(x.shape[-1]) != self.hidden_size:
            raise ValueError(f"x last dim {x.shape[-1]} != hidden_size={self.hidden_size}")
        if topk_ids.ndim < 2 or topk_weights.shape != topk_ids.shape:
            raise ValueError(
                f"topk_ids {topk_ids.shape} and topk_weights {topk_weights.shape} must have matching >=2D shape"
            )
        if topk_ids.dtype not in (mx.int32, mx.int64):
            raise ValueError(f"topk_ids must have dtype int32 or int64, got {topk_ids.dtype}")
        if topk_weights.dtype not in (mx.float16, mx.bfloat16, mx.float32):
            raise ValueError(f"topk_weights must have float16/bfloat16/float32 dtype, got {topk_weights.dtype}")

        orig_shape = x.shape
        m = 0 if int(x.size) == 0 else int(x.size // self.hidden_size)
        topk = int(topk_ids.shape[-1])
        if topk < 1 or topk > 32:
            raise ValueError(f"topk must be in [1, 32], got {topk}")
        if int(topk_ids.size) != m * topk:
            raise ValueError(f"topk_ids element count {topk_ids.size} != M*topk ({m}*{topk})")
        if m == 0:
            return mx.zeros(orig_shape, dtype=x.dtype)

        x2d = mx.contiguous(x.reshape(m, self.hidden_size))
        ids_raw = mx.contiguous(topk_ids.reshape(-1))
        if topk_weights.dtype == mx.float32:
            w_f32 = mx.contiguous(topk_weights.reshape(-1))
        elif topk_weights.dtype == mx.bfloat16:
            # Bitwise shift preserves BF16 subnormals identically even on Apple GPU DAZ/FTZ.
            w_u32 = mx.contiguous(topk_weights.reshape(-1)).view(mx.uint16).astype(mx.uint32)
            w_f32 = (w_u32 << self._sh16_u32).view(mx.float32)
        else:
            w_f32 = mx.contiguous(topk_weights.reshape(-1).astype(mx.float32))
        x_bf16 = 1 if x.dtype == mx.bfloat16 else 0
        total_slots = m * topk
        clamp_arr = self._clamp_arr

        if utq1_moe_is_h16(m, topk, self.num_experts):
            # Range-check in source dtype BEFORE casting int64 -> int32 to prevent 32-bit wrap-around!
            valid_ids = (ids_raw >= 0) & (ids_raw < self.num_experts)
            ids_i32 = mx.where(valid_ids, ids_raw, -1).astype(mx.int32)
            # Frozen Mode H16 grouped-expert MMA prefill (M > 8 and M*topk > 4*E),
            # 100% on-device GPU routing & chunk planning (zero host syncs).
            if total_slots > 0x7FFFFFF0 or self.num_experts > 0x7FFFFFFE:
                raise ValueError(
                    f"MoE routing exceeds 32-bit key bounds: total_slots={total_slots}, num_experts={self.num_experts}"
                )
            k_max = min(total_slots, self.num_experts)
            max_chunks = max(1, k_max + (total_slots - k_max) // 32)
            _check_mlx_grid_i32(((self.intermediate_size + 63) // 64) * 256, max_chunks, 1, op="Utq1MoE(h16_gu)")
            _check_mlx_grid_i32(((self.hidden_size + 63) // 64) * 256, max_chunks, 1, op="Utq1MoE(h16_down)")
            _check_mlx_grid_i32(((self.intermediate_size + 15) // 16) * 16, ((total_slots + 15) // 16) * 16, 1, op="Utq1MoE(h16_act)")
            _check_mlx_grid_i32(((self.hidden_size + 15) // 16) * 16, ((m + 15) // 16) * 16, 1, op="Utq1MoE(h16_reduce)")

            safe_ids_u64 = mx.where(valid_ids, ids_i32, self.num_experts).astype(mx.uint64)
            slot_idx_u64 = mx.arange(total_slots, dtype=mx.uint64)
            keys_u64 = (safe_ids_u64 << mx.array(32, dtype=mx.uint64)) | slot_idx_u64
            sorted_keys = mx.sort(keys_u64)

            plan_params = mx.array([total_slots, self.num_experts], dtype=mx.int32)
            sorted_slots, slot_to_sorted, chunks_i32, chunk_meta = _get_moe_route_plan_kernel()(
                inputs=[sorted_keys, plan_params],
                grid=(256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(total_slots,), (total_slots,), (max_chunks * 3,), (2,)],
                output_dtypes=[mx.int32, mx.int32, mx.int32, mx.int32],
            )

            gate_params = mx.array(
                [self.num_roles, 0, self.hidden_size, self.intermediate_size, topk, x_bf16],
                dtype=mx.int32,
            )
            (gate_sorted,) = _get_moe_prefill_role_mma_kernel(False)(
                inputs=[
                    self.trellis_slab, self.su_slab, self.sv_slab,
                    self.offsets_u64, self.meta_i32,
                    x2d.view(mx.uint16), sorted_slots, chunks_i32, chunk_meta, gate_params,
                ],
                grid=(((self.intermediate_size + 63) // 64) * 256, max_chunks, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(total_slots, self.intermediate_size)],
                output_dtypes=[mx.float32],
            )
            if self.has_up:
                up_params = mx.array(
                    [self.num_roles, 1, self.hidden_size, self.intermediate_size, topk, x_bf16],
                    dtype=mx.int32,
                )
                (up_sorted,) = _get_moe_prefill_role_mma_kernel(False)(
                    inputs=[
                        self.trellis_slab, self.su_slab, self.sv_slab,
                        self.offsets_u64, self.meta_i32,
                        x2d.view(mx.uint16), sorted_slots, chunks_i32, chunk_meta, up_params,
                    ],
                    grid=(((self.intermediate_size + 63) // 64) * 256, max_chunks, 1),
                    threadgroup=(256, 1, 1),
                    output_shapes=[(total_slots, self.intermediate_size)],
                    output_dtypes=[mx.float32],
                )
            else:
                up_sorted = mx.zeros((1,), dtype=mx.float32)

            act_params = mx.array(
                [self.intermediate_size, 1 if self.has_up else 0, self.act_kind],
                dtype=mx.int32,
            )
            (act_sorted,) = _get_moe_apply_act_kernel()(
                inputs=[gate_sorted, up_sorted, chunk_meta, act_params, clamp_arr],
                grid=(
                    ((self.intermediate_size + 15) // 16) * 16,
                    ((total_slots + 15) // 16) * 16,
                    1,
                ),
                threadgroup=(16, 16, 1),
                output_shapes=[(total_slots, self.intermediate_size)],
                output_dtypes=[mx.float32],
            )

            down_role = 2 if self.has_up else 1
            down_params = mx.array(
                [self.num_roles, down_role, self.intermediate_size, self.hidden_size, topk, 0],
                dtype=mx.int32,
            )
            (y_sorted,) = _get_moe_prefill_role_mma_kernel(True)(
                inputs=[
                    self.trellis_slab, self.su_slab, self.sv_slab,
                    self.offsets_u64, self.meta_i32,
                    act_sorted, sorted_slots, chunks_i32, chunk_meta, down_params,
                ],
                grid=(((self.hidden_size + 63) // 64) * 256, max_chunks, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(total_slots, self.hidden_size)],
                output_dtypes=[mx.float32],
            )

            red_params = mx.array([m, self.hidden_size, topk, x_bf16], dtype=mx.int32)
            (out_u16,) = _get_moe_reduce_sorted_kernel()(
                inputs=[y_sorted, slot_to_sorted, w_f32, red_params],
                grid=(((self.hidden_size + 15) // 16) * 16, ((m + 15) // 16) * 16, 1),
                threadgroup=(16, 16, 1),
                output_shapes=[(m, self.hidden_size)],
                output_dtypes=[mx.uint16],
            )
            return out_u16.view(x.dtype).reshape(orig_shape)

        # Mode F32 decode path (M <= 8 or M*topk <= 4*E).
        # Metal kernels already bounds-check `eid < 0 || eid >= num_experts` for int32;
        # only int64 requires range-clamping before narrowing to int32 to avoid wrap-around.
        if ids_raw.dtype == mx.int32:
            ids_i32 = ids_raw
        else:
            valid_ids = (ids_raw >= 0) & (ids_raw < self.num_experts)
            ids_i32 = mx.where(valid_ids, ids_raw, -1).astype(mx.int32)

        gu_k, dn_k, rd_k, gu_params, down_params, red_params, gu_gx, dn_gx, rd_gx, rd_gy = (
            self._get_f32_decode_entry(m, topk, x_bf16)
        )
        (act,) = gu_k(
            inputs=[
                self.trellis_slab, self.su_slab, self.sv_slab,
                self.offsets_u64, self.meta_i32,
                x2d.view(mx.uint16), ids_i32, gu_params, clamp_arr,
            ],
            grid=(gu_gx, total_slots, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(total_slots, self.intermediate_size)],
            output_dtypes=[mx.float32],
        )

        (y_slots,) = dn_k(
            inputs=[
                self.trellis_slab, self.su_slab, self.sv_slab,
                self.offsets_u64, self.meta_i32,
                act, ids_i32, down_params,
            ],
            grid=(dn_gx, total_slots, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(total_slots, self.hidden_size)],
            output_dtypes=[mx.float32],
        )

        (out_u16,) = rd_k(
            inputs=[y_slots, ids_i32, w_f32, red_params],
            grid=(rd_gx, rd_gy, 1),
            threadgroup=(16, 16, 1),
            output_shapes=[(m, self.hidden_size)],
            output_dtypes=[mx.uint16],
        )
        return out_u16.view(x.dtype).reshape(orig_shape)
