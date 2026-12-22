// SPDX-License-Identifier: MIT
// Native Apple Silicon Metal Shading Language (MSL 3.1+) kernels for PQX v1.0 UTQ1 cubic trellis quantization.
// Normative reference: PQX_SPEC_v1.0.md §5.2.1, csrc/utq/{utq_codeword,utq_params,utq_gemv,utq_prefill,utq_moe}.cuh.
//
// Supported rates (12 total): k2 = 2 * bits_per_weight in {4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16}
//   (2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 8.0 bpw; 7.5 is NOT a UTQ1 rate).
// Codeword table SHA-256 (1,021 FP16 values, z = 0..1020, little-endian U16):
//   d0d291f668ab6bcbb2cabbccd99f262229078c37f5248d646d843372b3b6d01a
//
// Zero FP64 (double) instructions anywhere: Mode H16 epilogue uses exact 48-bit integer mantissa multiplication
// + single RNE rounding, bit-identical to ldexp(double(acc) * double(sv), row_exp) across normals, subnormals,
// overflow, underflow, ties-to-even, signed zero, Inf, and NaN.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>

// Disable implicit FP contraction (a*b + c -> FMA) across the translation unit so SwiGLU,
// scale products, and MoE weighted reductions match IEEE-754 separate-rounding semantics bit-for-bit.
// Explicit fma() calls in utq1_cw2 and dot-product loops remain fused hardware FMA instructions.
#pragma METAL fp contract(off)

using namespace metal;

constant uint kUtqHashM = 0x83DCD12Du;
constant int kUtqThreads = 256;
constant int kUtqSimdGroups = 8;    // 256 / 32 (Apple Silicon SIMD-group width is 32)
constant int kUtqGroupCols = 64;    // 4 N-tiles per threadgroup in GEMV / MMA

enum UtqOutFmt : int {
    kUtqOutF16  = 0,
    kUtqOutBF16 = 1,
    kUtqOutF32  = 2,
};

enum UtqActKind : int {
    kUtqActSilu     = 0,
    kUtqActGeluTanh = 1,
    kUtqActRelu2    = 2,
};

// ============================================================================
// 1. Exact IEEE-754 Bit Helpers (FP16 / BF16 / FP32, Zero FP64)
// ============================================================================

inline float utq1_bf16_to_f32(ushort h) {
    return as_type<float>(uint(h) << 16u);
}

inline float utq1_f16_to_f32(ushort h) {
    // Hardware half -> float conversion on Apple Silicon preserves IEEE-754 subnormals exactly.
    return float(as_type<half>(h));
}

inline float utq1_h2f(ushort h, int is_bf16) {
    return is_bf16 ? utq1_bf16_to_f32(h) : utq1_f16_to_f32(h);
}

// Exact IEEE-754 FP32 -> BF16 round-to-nearest-even; NaN -> 0x7FC0 (matches pqx_f32_to_bf16).
inline ushort utq1_f32_to_bf16(float f) {
    uint u = as_type<uint>(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return ushort(0x7FC0u);
    }
    return ushort((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
}

// Exact IEEE-754 FP32 -> FP16 round-to-nearest-even, subnormals kept, overflow -> Inf, NaN -> sign | 0x7E00.
// Matches pqx_f32_to_f16 bit-for-bit regardless of Metal fast-math flags.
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

// Exact floor(log2(|x|)) for finite nonzero FP32 bit pattern |bits|.
inline int utq1_floor_log2(uint abs_bits) {
    int ex = int(abs_bits >> 23u);
    if (ex != 0) {
        return ex - 127;
    }
    uint m = abs_bits & 0x7FFFFFu;
    int lz = int(clz(m)) - 9;  // top bit of 23-bit mantissa is bit 22 => clz == 9 for 0x400000
    return -127 - lz;
}

inline float utq1_pow2(int e) {
    return as_type<float>(uint(e + 127) << 23u);
}

// Exact bit-identical Mode H16 scale + single RNE rounding for finite nonzero FP32 operands s, sv, and row_e:
//   RN_target(ldexp(double(s) * double(sv), row_e))
// EB = exponent bits, P = fraction bits, BIAS = exponent bias:
//   F16:  EB=5, P=10, BIAS=15
//   BF16: EB=8, P=7,  BIAS=127
//   F32:  EB=8, P=23, BIAS=127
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

    ulong prod = ulong(ms) * ulong(mv);   // in [2^46, 2^48 - 1]
    int e_tot = es + ev + row_e;
    if (prod >= (1ul << 47u)) {
        ++e_tot;
    } else {
        prod <<= 1u;
    }

    int te = e_tot + BIAS;
    if (te >= int(EMAX)) {
        return sign | (EMAX << P);
    }

    ulong sig;
    int shift;
    uint base;
    if (te < 1) {
        sig = prod;
        shift = (47 - P) + (1 - te);
        base = 0u;
        if (shift >= 49) {
            return sign;
        }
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

// Complete Mode H16 element conversion (handles finite nonzero, zero, Inf, and NaN with ZERO FP64).
// Preserves NaN sign and quiet payload matching utq_d2n<P, BIAS> / pqx_d2f_rn bit-for-bit.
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
    // Non-finite or zero: exact IEEE-754 semantics for ldexp(double(s) * double(sv), row_e).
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
        // Canonical quiet NaN for Inf * 0
        return (EMAX << P) | (1u << (P - 1));
    }
    uint sign = ((sb ^ vb) >> 31u) << (EB + P);
    if (s_inf || v_inf) {
        return sign | (EMAX << P);
    }
    // Zero * finite -> signed zero
    return sign;
}

// IEEE-754 flush-proof FP32 multiply (matches pqx_bf16_fmul even if hardware flushes subnormals).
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

// Exact bit-level ldexp(q, shift) for shift >= 0 with zero FP32 ALU (immune to Apple GPU DAZ/FTZ).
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

// Exact RN16(q * 2^(-e)) with zero hardware denormal-flush dependence.
inline ushort utq1_scale_pow2_to_f16(float q, int e) {
    uint uq = as_type<uint>(q);
    uint aq = uq & 0x7FFFFFFFu;
    if (aq == 0u || aq >= 0x7F800000u) {
        return utq1_f32_to_f16(q);
    }
    // Use exact integer Mode H16 helper with sv = 1.0f and row_e = -e:
    // bit-exact RN16(ldexp(double(q), -e)) across all normal and subnormal q and all e.
    return ushort(utq1_h16_exact_finite<5, 10, 15>(uq, 0x3F800000u, -e));
}

inline ushort utq1_h16_elem_16(float s, float sv, int row_e, int is_bf16) {
    return is_bf16 ? ushort(utq1_h16_elem<8, 7, 127>(s, sv, row_e))
                   : ushort(utq1_h16_elem<5, 10, 15>(s, sv, row_e));
}

inline float utq1_h16_elem_f32(float s, float sv, int row_e) {
    return as_type<float>(utq1_h16_elem<8, 23, 127>(s, sv, row_e));
}

// Integer safety predicate for Mode F32 decode fast loop:
// Returns 0 iff NEITHER operand is subnormal AND every finite nonzero product q = RN32(x * su)
// satisfies |q| >= 2^-70 (LSB >= 2^-93). Since every FP16 codeword w is an exact multiple of 2^-24,
// every exact product w * q and every inductively accumulated FMA / reduction value is an exact
// multiple of 2^-117 (512x above 2^-126), so neither DAZ nor FTZ can EVER trigger, even under
// arbitrary exact/near cancellation or split-K partitioning.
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

// Flush-proof IEEE-754 FP32 addition (immune to Apple GPU hardware DAZ/FTZ on subnormal operands or results).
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

inline void utq1_store_f32_out(device void* out, ulong idx, float y,
                               device const void* bias, ulong bi, int has_bias, int out_fmt) {
    if (out_fmt == kUtqOutF32) {
        float v = has_bias ? utq1_fadd_ieee(y, ((device const float*)bias)[bi]) : y;
        ((device float*)out)[idx] = v;
        return;
    }
    int bf = (out_fmt == kUtqOutBF16) ? 1 : 0;
    ushort v = bf ? utq1_f32_to_bf16(y) : utq1_f32_to_f16(y);
    if (has_bias) {
        float s = utq1_fadd_ieee(utq1_h2f(v, bf), utq1_h2f(((device const ushort*)bias)[bi], bf));
        v = bf ? utq1_f32_to_bf16(s) : utq1_f32_to_f16(s);
    }
    ((device ushort*)out)[idx] = v;
}

inline void utq1_store_h16_out(device void* out, ulong idx, float acc, float sv, int row_e,
                               device const void* bias, ulong bi, int has_bias, int out_fmt) {
    if (out_fmt == kUtqOutF32) {
        float v = utq1_h16_elem_f32(acc, sv, row_e);
        if (has_bias) {
            v = utq1_fadd_ieee(v, ((device const float*)bias)[bi]);
        }
        ((device float*)out)[idx] = v;
        return;
    }
    int bf = (out_fmt == kUtqOutBF16) ? 1 : 0;
    ushort v = utq1_h16_elem_16(acc, sv, row_e, bf);
    if (has_bias) {
        float s = utq1_fadd_ieee(utq1_h2f(v, bf), utq1_h2f(((device const ushort*)bias)[bi], bf));
        v = bf ? utq1_f32_to_bf16(s) : utq1_f32_to_f16(s);
    }
    ((device ushort*)out)[idx] = v;
}

// ============================================================================
// 2. Normative UTQ1 Cubic Codeword & Trellis Ring Bit Extraction
// ============================================================================

inline uint utq1_fshr(uint lo, uint hi, uint n) {
    uint s = n & 31u;
    return (s == 0u) ? lo : ((lo >> s) | (hi << (32u - s)));
}

// Normative FP16x2 odd-cubic map matching utq_codeword.cuh bit-for-bit (0 ULP drift):
//   h = (s * 0x83DCD12D) mod 2^32
//   z = sum of the 4 unsigned bytes of h (0..1020)
//   t = FMA16(halfbits(0x6400 + z), halfbits(0x16EE), halfbits(0xC131))
//   C = RN16(t * FMA16(t, t, 1.0))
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

inline uint utq1_h2bits(half2 h) {
    return as_type<uint>(h);
}

// Extract a single 16-bit trellis state at ring position p (0..255) from a tile of 4*k2 uint32 words.
inline uint utq1_ring_window_dev(device const uint* tile, int k2, int p) {
    uint words = uint(4 * k2);
    uint end = uint(((p + 1) * k2) >> 1);
    uint cur = (end - 1u) >> 5u;
    uint prev = (cur == 0u) ? (words - 1u) : (cur - 1u);
    uint sh = (32u - (end & 31u)) & 31u;
    return utq1_fshr(tile[cur], tile[prev], sh) & 0xFFFFu;
}

inline uint utq1_ring_window_tg(threadgroup const uint* tile, int k2, int p) {
    uint words = uint(4 * k2);
    uint end = uint(((p + 1) * k2) >> 1);
    uint cur = (end - 1u) >> 5u;
    uint prev = (cur == 0u) ? (words - 1u) : (cur - 1u);
    uint sh = (32u - (end & 31u)) & 31u;
    return utq1_fshr(tile[cur], tile[prev], sh) & 0xFFFFu;
}

// High-throughput lane span extraction (matching trellis_ring.cuh pqx_span_*):
// For column c in 0..7, positions 32*c .. 32*c + 31 lie in W contiguous ring words:
//   W = (k2 % 2 == 0) ? (k2 / 2 + 1) : ((k2 + 3) / 2)   (at most 9 words for k2 <= 16).
//   u[0] = tile[wrap], u[1..W-1] = tile[first .. first + W - 2].
// Aligning odd k2 by sh16 = 16 - 16 * (c & 1) gives a uniform stream v[0..V-1] where
// window j (0..31) ends at bit (even ? 32 : 16) + (((j + 1) * k2) >> 1) of v.
inline void utq1_span_load_align_tg(threadgroup const uint* tile, int k2, int c, thread uint (&v)[9]) {
    int first = (c * k2) >> 1;
    int wrap = (c != 0) ? (first - 1) : (4 * k2 - 1);
    int w_cnt = ((k2 & 1) == 0) ? (k2 / 2 + 1) : ((k2 + 3) / 2);
    uint u[10];
    u[0] = tile[wrap];
    for (int m = 0; m < w_cnt - 1; ++m) {
        u[m + 1] = tile[first + m];
    }
    if ((k2 & 1) == 0) {
        for (int m = 0; m < w_cnt; ++m) {
            v[m] = u[m];
        }
    } else {
        uint sh16 = 16u - 16u * uint(c & 1);
        for (int m = 0; m < w_cnt - 1; ++m) {
            v[m] = utq1_fshr(u[m + 1], u[m], sh16);
        }
    }
}

inline uint utq1_span_win(thread const uint (&v)[9], int k2, int j) {
    uint e = uint(((k2 & 1) == 0 ? 32 : 16) + (((j + 1) * k2) >> 1));
    uint m = (e - 1u) >> 5u;
    uint sh = (32u - (e & 31u)) & 31u;
    if (sh <= 16u) {
        return (v[m] >> sh) & 0xFFFFu;
    }
    return utq1_fshr(v[m], v[m - 1u], sh) & 0xFFFFu;
}

// Compile-time K2 specializations (pure C++14 / MSL 3.1) so v[9]/u[10] stay 100% scalarized in registers.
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

inline void utq1_lane_cw_tg_dispatch(threadgroup const uint* tile, int k2, int lane, thread half2 (&cw)[4]) {
    switch (k2) {
        case  4: utq1_lane_cw_tg_t< 4>(tile, lane, cw); break;
        case  5: utq1_lane_cw_tg_t< 5>(tile, lane, cw); break;
        case  6: utq1_lane_cw_tg_t< 6>(tile, lane, cw); break;
        case  7: utq1_lane_cw_tg_t< 7>(tile, lane, cw); break;
        case  8: utq1_lane_cw_tg_t< 8>(tile, lane, cw); break;
        case  9: utq1_lane_cw_tg_t< 9>(tile, lane, cw); break;
        case 10: utq1_lane_cw_tg_t<10>(tile, lane, cw); break;
        case 11: utq1_lane_cw_tg_t<11>(tile, lane, cw); break;
        case 12: utq1_lane_cw_tg_t<12>(tile, lane, cw); break;
        case 13: utq1_lane_cw_tg_t<13>(tile, lane, cw); break;
        case 14: utq1_lane_cw_tg_t<14>(tile, lane, cw); break;
        case 16: utq1_lane_cw_tg_t<16>(tile, lane, cw); break;
        default: break;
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

template <int ROWS, int K2>
inline void utq1_accum_rows_tile_t(
    threadgroup const uint* tile,
    int c,
    threadgroup const float (&q)[ROWS][16],
    thread float (&acc)[ROWS][2])
{
    uint v[9];
    utq1_span_load_align_tg_t<K2>(tile, c, v);
    utq1_accum_rows_qtr<ROWS, K2, 0>(v, q, acc);
    utq1_accum_rows_qtr<ROWS, K2, 1>(v, q, acc);
    utq1_accum_rows_qtr<ROWS, K2, 2>(v, q, acc);
    utq1_accum_rows_qtr<ROWS, K2, 3>(v, q, acc);
}

template <int ROWS>
inline void utq1_accum_rows_tile_dispatch(
    threadgroup const uint* tile,
    int k2,
    int c,
    threadgroup const float (&q)[ROWS][16],
    thread float (&acc)[ROWS][2])
{
    switch (k2) {
        case  4: utq1_accum_rows_tile_t<ROWS,  4>(tile, c, q, acc); break;
        case  5: utq1_accum_rows_tile_t<ROWS,  5>(tile, c, q, acc); break;
        case  6: utq1_accum_rows_tile_t<ROWS,  6>(tile, c, q, acc); break;
        case  7: utq1_accum_rows_tile_t<ROWS,  7>(tile, c, q, acc); break;
        case  8: utq1_accum_rows_tile_t<ROWS,  8>(tile, c, q, acc); break;
        case  9: utq1_accum_rows_tile_t<ROWS,  9>(tile, c, q, acc); break;
        case 10: utq1_accum_rows_tile_t<ROWS, 10>(tile, c, q, acc); break;
        case 11: utq1_accum_rows_tile_t<ROWS, 11>(tile, c, q, acc); break;
        case 12: utq1_accum_rows_tile_t<ROWS, 12>(tile, c, q, acc); break;
        case 13: utq1_accum_rows_tile_t<ROWS, 13>(tile, c, q, acc); break;
        case 14: utq1_accum_rows_tile_t<ROWS, 14>(tile, c, q, acc); break;
        case 16: utq1_accum_rows_tile_t<ROWS, 16>(tile, c, q, acc); break;
        default: break;
    }
}

// Exact IEEE-754 DAZ/FTZ-proof tile accumulation (used ONLY on rows flagged by utq1_pair_needs_ieee).
// Preserves exact Mode F32 subnormal products and rounding boundaries (zero exponent rescaling distortion).
// Compact non-unrolled loop over dynamic k2/qtr/row keeps MTLCompilerService IR tiny (< 2s compile).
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

template <int ROWS>
inline void utq1_accum_rows_tile_ieee_dispatch(
    threadgroup const uint* tile,
    int k2,
    int c,
    threadgroup const float (&q)[ROWS][16],
    thread float (&acc)[ROWS][2])
{
    uint v[9];
    utq1_span_load_align_tg(tile, k2, c, v);
    #pragma clang loop unroll(disable)
    for (int qtr = 0; qtr < 4; ++qtr) {
        utq1_accum_rows_qtr_ieee<ROWS>(v, k2, qtr, q, acc);
    }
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

// Decode the 8 codewords of lane L (0..31) of a 16x16 tile into 4 half2s:
//   c = L >> 2 (0..7), r = L & 3 (0..3)
//   cw[0] = (2r, c) | (2r+1, c),  cw[1] = (2r+8, c) | (2r+9, c)
//   cw[2] = (2r, c+8) | (2r+1, c+8),  cw[3] = (2r+8, c+8) | (2r+9, c+8)
inline void utq1_lane_cw_dev(device const uint* tile, int k2, int lane, thread half2 (&cw)[4]) {
    int p0 = 8 * lane;
    uint w0 = utq1_ring_window_dev(tile, k2, p0 + 0);
    uint w1 = utq1_ring_window_dev(tile, k2, p0 + 1);
    uint w2 = utq1_ring_window_dev(tile, k2, p0 + 2);
    uint w3 = utq1_ring_window_dev(tile, k2, p0 + 3);
    uint w4 = utq1_ring_window_dev(tile, k2, p0 + 4);
    uint w5 = utq1_ring_window_dev(tile, k2, p0 + 5);
    uint w6 = utq1_ring_window_dev(tile, k2, p0 + 6);
    uint w7 = utq1_ring_window_dev(tile, k2, p0 + 7);
    cw[0] = utq1_cw2(w0, w1);
    cw[1] = utq1_cw2(w2, w3);
    cw[2] = utq1_cw2(w4, w5);
    cw[3] = utq1_cw2(w6, w7);
}

inline int utq1_q_slot(int k) {
    return 4 * ((k & 7) >> 1) + 2 * (k >> 3) + (k & 1);
}

// ============================================================================
// 3. Verification & Utility Kernels: Codeword Sweep & Tile Decode
// ============================================================================

// Computes C(s) for all 65,536 16-bit states (2 states per thread, 32,768 threads).
kernel void utq1_codeword_sweep(
    device uint* out [[buffer(0)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid < 32768u) {
        out[tid] = utq1_h2bits(utq1_cw2(2u * tid, 2u * tid + 1u));
    }
}

struct Utq1DecodeTilesParams {
    int tiles_k;
    int tiles_n;
    int k2;
    int num_ids;
};

// Decodes requested output tile IDs into unscaled FP16 [num_ids, K, 16] (1 SIMD-group per (g, kt)).
kernel void utq1_decode_tiles(
    device const uint* trellis [[buffer(0)]],
    device const int* ids [[buffer(1)]],
    device ushort* out [[buffer(2)]],
    constant Utq1DecodeTilesParams& p [[buffer(3)]],
    uint3 tgp_id [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]])
{
    int lane = int(tid_in_tg & 31u);
    int sg = int(tid_in_tg >> 5u);
    long w = long(tgp_id.x) * kUtqSimdGroups + sg;
    if (w >= long(p.num_ids) * p.tiles_k) return;

    long g = w / p.tiles_k;
    int kt = int(w % p.tiles_k);
    int id = ids[g];
    device ushort* o = out + (g * p.tiles_k + kt) * 256L;
    int c = lane >> 2;
    int r = 2 * (lane & 3);
    uint v[4] = {0u, 0u, 0u, 0u};

    if (id >= 0 && id < p.tiles_n) {
        device const uint* tile = trellis + (long(kt) * p.tiles_n + id) * (4L * p.k2);
        half2 cw[4];
        utq1_lane_cw_dev(tile, p.k2, lane, cw);
        for (int i = 0; i < 4; ++i) {
            v[i] = utq1_h2bits(cw[i]);
        }
    }

    o[(r + 0) * 16 + c]     = ushort(v[0] & 0xFFFFu);
    o[(r + 1) * 16 + c]     = ushort(v[0] >> 16u);
    o[(r + 8) * 16 + c]     = ushort(v[1] & 0xFFFFu);
    o[(r + 9) * 16 + c]     = ushort(v[1] >> 16u);
    o[(r + 0) * 16 + c + 8] = ushort(v[2] & 0xFFFFu);
    o[(r + 1) * 16 + c + 8] = ushort(v[2] >> 16u);
    o[(r + 8) * 16 + c + 8] = ushort(v[3] & 0xFFFFu);
    o[(r + 9) * 16 + c + 8] = ushort(v[3] >> 16u);
}

// ============================================================================
// 4. Kernel 1 — Bandwidth-Saturated UMA Decode GEMV (M = 1..8, Mode F32)
// ============================================================================

struct Utq1GemvParams {
    int m;
    int k;
    int n;
    int k2;
    int ksplit;
    int x_bf16;
    int scale_bf16;
    int out_fmt;
    int has_bias;
};

struct Utq1ScanSmem {
    uint unsafe[kUtqSimdGroups];
};

template <int ROWS>
union Utq1GemvSmem {
    struct {
        uint4 tiles[kUtqSimdGroups][64];
        float q[kUtqSimdGroups][ROWS][16];
    } stage;
    float red[kUtqSimdGroups][ROWS][kUtqGroupCols];
};

template <int ROWS>
inline void utq1_gemv_impl(
    device const uint* trellis,
    device const ushort* su,
    device const ushort* sv,
    device const ushort* x,
    device const void* bias,
    device void* out,
    device float* partials,
    device int* row_exp,
    constant Utq1GemvParams& p,
    uint3 tgp_id,
    uint tid_in_tg,
    threadgroup Utq1GemvSmem<ROWS>& sm,
    threadgroup Utq1ScanSmem& scan)
{
    const int sg = int(tid_in_tg >> 5u);
    const int lane = int(tid_in_tg & 31u);
    const int c = lane & 7;
    const int t = lane >> 3;

    const int g = int(tgp_id.x);
    const int row0 = int(tgp_id.y) * ROWS;
    const int z = int(tgp_id.z);
    const int col0 = g * kUtqGroupCols;
    if (col0 >= p.n) return;

    const int ntiles = min((p.n - col0) / 16, 4);
    const int tiles_k = p.k / 16;
    const int tiles_n = p.n / 16;
    const int kt0 = int((long(tiles_k) * z) / p.ksplit);
    const int kt1 = int((long(tiles_k) * (z + 1)) / p.ksplit);

    // FP32 subnormal-flush protection:
    // FP16-x * FP16-su leaves have min nonzero |q| = 2^-48 (guaranteed safe; 0 scan overhead).
    // BF16-x or BF16-scale leaves scan [16*kt0, 16*kt1) with utq1_pair_needs_ieee:
    //   - Safe rows (normal LLM inputs): run untouched hardware fast loop.
    //   - Unsafe rows (subnormal operands, mixed-magnitude cancellation, tiny products):
    //     run exact IEEE-754 Mode F32 accumulation without exponent rescaling so rounding
    //     boundaries (e.g. 2^-149) match reference bit-for-bit.
    const bool need_guard = (p.x_bf16 != 0 || p.scale_bf16 != 0);
    bool any_unsafe = false;
    if (need_guard) {
        uint local_unsafe = 0u;
        const int kk_begin = 16 * kt0;
        const int kk_end = 16 * kt1;
        for (int r = 0; r < ROWS; ++r) {
            if (row0 + r >= p.m) continue;
            device const ushort* xr = x + ulong(row0 + r) * ulong(p.k);
            for (int kk = kk_begin + int(tid_in_tg); kk < kk_end; kk += kUtqThreads) {
                local_unsafe |= utq1_pair_needs_ieee(
                    utq1_h2f(xr[kk], p.x_bf16),
                    utq1_h2f(su[kk], p.scale_bf16));
            }
        }
        local_unsafe = simd_or(local_unsafe);
        if (lane == 0) scan.unsafe[sg] = local_unsafe;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint tg_unsafe = 0u;
        for (int w = 0; w < kUtqSimdGroups; ++w) tg_unsafe |= scan.unsafe[w];
        any_unsafe = (tg_unsafe != 0u);
    }
    if (p.ksplit > 1 && g == 0 && z == 0 && int(tid_in_tg) < ROWS && row0 + int(tid_in_tg) < p.m) {
        row_exp[row0 + int(tid_in_tg)] = 0;
    }

    const int chunks = ntiles * p.k2;
    const long kstride = long(tiles_n) * p.k2;
    device const uint4* src = (device const uint4*)trellis + long(col0 / 16) * p.k2;
    threadgroup uint4* stage = sm.stage.tiles[sg];
    threadgroup const uint* tile = (threadgroup const uint*)(stage + t * p.k2);

    float acc[ROWS][2];
    for (int r = 0; r < ROWS; ++r) {
        acc[r][0] = 0.0f;
        acc[r][1] = 0.0f;
    }

    constexpr int NQ = (ROWS * 16 + 31) / 32;
    uint4 pre0 = uint4(0u), pre1 = uint4(0u);
    ushort qx[NQ];
    ushort qs[NQ];
    for (int j = 0; j < NQ; ++j) {
        qx[j] = 0u;
        qs[j] = 0u;
    }

    int kt = kt0 + sg;
    if (kt < kt1) {
        if (lane < chunks) pre0 = src[long(kt) * kstride + lane];
        if (lane + 32 < chunks) pre1 = src[long(kt) * kstride + lane + 32];
        for (int j = 0; j < NQ; ++j) {
            int i = lane + 32 * j;
            int r = i >> 4;
            int kk = 16 * kt + (i & 15);
            if (i < ROWS * 16 && row0 + r < p.m) {
                qx[j] = x[long(row0 + r) * p.k + kk];
                qs[j] = su[kk];
            }
        }
    }

    if (!any_unsafe) {
        for (; kt < kt1; kt += kUtqSimdGroups) {
            stage[lane] = pre0;
            stage[lane + 32] = pre1;
            for (int j = 0; j < NQ; ++j) {
                int i = lane + 32 * j;
                int r = i >> 4;
                if (i < ROWS * 16) {
                    float qv = (row0 + r < p.m)
                        ? (utq1_h2f(qx[j], p.x_bf16) * utq1_h2f(qs[j], p.scale_bf16))
                        : 0.0f;
                    sm.stage.q[sg][r][utq1_q_slot(i & 15)] = qv;
                }
            }

            int nk = kt + kUtqSimdGroups;
            if (nk < kt1) {
                if (lane < chunks) pre0 = src[long(nk) * kstride + lane];
                if (lane + 32 < chunks) pre1 = src[long(nk) * kstride + lane + 32];
                for (int j = 0; j < NQ; ++j) {
                    int i = lane + 32 * j;
                    int r = i >> 4;
                    int kk = 16 * nk + (i & 15);
                    if (i < ROWS * 16 && row0 + r < p.m) {
                        qx[j] = x[long(row0 + r) * p.k + kk];
                        qs[j] = su[kk];
                    }
                }
            }

            simdgroup_barrier(mem_flags::mem_threadgroup);

            if (t < ntiles) {
                utq1_accum_rows_tile_dispatch<ROWS>(tile, p.k2, c, sm.stage.q[sg], acc);
            }

            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        for (; kt < kt1; kt += kUtqSimdGroups) {
            stage[lane] = pre0;
            stage[lane + 32] = pre1;
            for (int j = 0; j < NQ; ++j) {
                int i = lane + 32 * j;
                int r = i >> 4;
                if (i < ROWS * 16) {
                    float qv = (row0 + r < p.m)
                        ? utq1_fmul_ieee(utq1_h2f(qx[j], p.x_bf16), utq1_h2f(qs[j], p.scale_bf16))
                        : 0.0f;
                    sm.stage.q[sg][r][utq1_q_slot(i & 15)] = qv;
                }
            }

            int nk = kt + kUtqSimdGroups;
            if (nk < kt1) {
                if (lane < chunks) pre0 = src[long(nk) * kstride + lane];
                if (lane + 32 < chunks) pre1 = src[long(nk) * kstride + lane + 32];
                for (int j = 0; j < NQ; ++j) {
                    int i = lane + 32 * j;
                    int r = i >> 4;
                    int kk = 16 * nk + (i & 15);
                    if (i < ROWS * 16 && row0 + r < p.m) {
                        qx[j] = x[long(row0 + r) * p.k + kk];
                        qs[j] = su[kk];
                    }
                }
            }

            simdgroup_barrier(mem_flags::mem_threadgroup);

            if (t < ntiles) {
                utq1_accum_rows_tile_ieee_dispatch<ROWS>(tile, p.k2, c, sm.stage.q[sg], acc);
            }

            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // All SIMD-groups finished reading sm.stage before aliasing sm.red
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int col_loc = 16 * t + c;
    for (int r = 0; r < ROWS; ++r) {
        sm.red[sg][r][col_loc]     = acc[r][0];
        sm.red[sg][r][col_loc + 8] = acc[r][1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = int(tid_in_tg); i < ROWS * kUtqGroupCols; i += kUtqThreads) {
        int r = i / kUtqGroupCols;
        int cc = i % kUtqGroupCols;
        if (row0 + r >= p.m || cc >= ntiles * 16) continue;
        float s = 0.0f;
        if (!any_unsafe) {
            for (int w = 0; w < kUtqSimdGroups; ++w) {
                s = s + sm.red[w][r][cc];
            }
        } else {
            #pragma clang loop unroll(disable)
            for (int w = 0; w < kUtqSimdGroups; ++w) {
                s = utq1_fadd_ieee(s, sm.red[w][r][cc]);
            }
        }
        int col = col0 + cc;
        ulong o = ulong(row0 + r) * ulong(p.n) + ulong(col);
        if (p.ksplit > 1) {
            partials[ulong(z) * ulong(p.m) * ulong(p.n) + o] = s;
        } else {
            float sv_f = utq1_h2f(sv[col], p.scale_bf16);
            float y = need_guard ? utq1_fmul_ieee(s, sv_f) : (s * sv_f);
            utq1_store_f32_out(out, o, y, bias, ulong(col), p.has_bias, p.out_fmt);
        }
    }
}

kernel void utq1_gemv_r1(
    device const uint* trellis [[buffer(0)]],
    device const ushort* su [[buffer(1)]],
    device const ushort* sv [[buffer(2)]],
    device const ushort* x [[buffer(3)]],
    device const void* bias [[buffer(4)]],
    device void* out [[buffer(5)]],
    device float* partials [[buffer(6)]],
    constant Utq1GemvParams& p [[buffer(7)]],
    device int* row_exp [[buffer(8)]],
    uint3 tgp_id [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]])
{
    threadgroup Utq1GemvSmem<1> sm;
    threadgroup Utq1ScanSmem scan;
    utq1_gemv_impl<1>(trellis, su, sv, x, bias, out, partials, row_exp, p, tgp_id, tid_in_tg, sm, scan);
}

kernel void utq1_gemv_r2(
    device const uint* trellis [[buffer(0)]],
    device const ushort* su [[buffer(1)]],
    device const ushort* sv [[buffer(2)]],
    device const ushort* x [[buffer(3)]],
    device const void* bias [[buffer(4)]],
    device void* out [[buffer(5)]],
    device float* partials [[buffer(6)]],
    constant Utq1GemvParams& p [[buffer(7)]],
    device int* row_exp [[buffer(8)]],
    uint3 tgp_id [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]])
{
    threadgroup Utq1GemvSmem<2> sm;
    threadgroup Utq1ScanSmem scan;
    utq1_gemv_impl<2>(trellis, su, sv, x, bias, out, partials, row_exp, p, tgp_id, tid_in_tg, sm, scan);
}

kernel void utq1_gemv_r4(
    device const uint* trellis [[buffer(0)]],
    device const ushort* su [[buffer(1)]],
    device const ushort* sv [[buffer(2)]],
    device const ushort* x [[buffer(3)]],
    device const void* bias [[buffer(4)]],
    device void* out [[buffer(5)]],
    device float* partials [[buffer(6)]],
    constant Utq1GemvParams& p [[buffer(7)]],
    device int* row_exp [[buffer(8)]],
    uint3 tgp_id [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]])
{
    threadgroup Utq1GemvSmem<4> sm;
    threadgroup Utq1ScanSmem scan;
    utq1_gemv_impl<4>(trellis, su, sv, x, bias, out, partials, row_exp, p, tgp_id, tid_in_tg, sm, scan);
}

kernel void utq1_gemv_r8(
    device const uint* trellis [[buffer(0)]],
    device const ushort* su [[buffer(1)]],
    device const ushort* sv [[buffer(2)]],
    device const ushort* x [[buffer(3)]],
    device const void* bias [[buffer(4)]],
    device void* out [[buffer(5)]],
    device float* partials [[buffer(6)]],
    constant Utq1GemvParams& p [[buffer(7)]],
    device int* row_exp [[buffer(8)]],
    uint3 tgp_id [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]])
{
    threadgroup Utq1GemvSmem<8> sm;
    threadgroup Utq1ScanSmem scan;
    utq1_gemv_impl<8>(trellis, su, sv, x, bias, out, partials, row_exp, p, tgp_id, tid_in_tg, sm, scan);
}

struct Utq1SplitKReduceParams {
    int m;
    int n;
    int ksplit;
    int scale_bf16;
    int out_fmt;
    int has_bias;
    int h16;
};

kernel void utq1_splitk_reduce(
    device const float* partials [[buffer(0)]],
    device const ushort* sv [[buffer(1)]],
    device const int* row_exp [[buffer(2)]],
    device const void* bias [[buffer(3)]],
    device void* out [[buffer(4)]],
    constant Utq1SplitKReduceParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    int col = int(gid.x);
    int row = int(gid.y);
    if (col >= p.n || row >= p.m) return;

    ulong mn = ulong(p.m) * ulong(p.n);
    ulong o = ulong(row) * ulong(p.n) + ulong(col);
    float s = 0.0f;
    for (int z = 0; z < p.ksplit; ++z) {
        s = utq1_fadd_ieee(s, partials[ulong(z) * mn + o]);
    }
    float sv_f = utq1_h2f(sv[col], p.scale_bf16);
    if (p.h16) {
        utq1_store_h16_out(out, o, s, sv_f, row_exp[row], bias, ulong(col), p.has_bias, p.out_fmt);
    } else {
        float y = utq1_fmul_ieee(s, sv_f);
        utq1_store_f32_out(out, o, y, bias, ulong(col), p.has_bias, p.out_fmt);
    }
}

// ============================================================================
// 5. Kernel 2 — Prefill Pipeline: Row-Exp, Dequant NK, Exact H16 Epilogue,
//    AND Direct Fused simdgroup_half8x8 MMA (Apple GPU Matrix / M5 Neural Units)
// ============================================================================

struct Utq1RowExpParams {
    int m;
    int k;
    int x_bf16;
    int scale_bf16;
};

// One 256-thread threadgroup per row: computes e = floor(log2(max_k |RN32(x * su)|)) - 13
// (0 if zero or non-finite), and writes a16[row, k] = RN16(RN32(x * su) * 2^-e).
kernel void utq1_row_exp(
    device const ushort* x [[buffer(0)]],
    device const ushort* su [[buffer(1)]],
    device int* row_exp [[buffer(2)]],
    device half* a16 [[buffer(3)]],
    constant Utq1RowExpParams& p [[buffer(4)]],
    uint3 tgp_id [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]])
{
    threadgroup uint s_max[kUtqSimdGroups];
    threadgroup uint s_bad[kUtqSimdGroups];
    threadgroup int s_e[1];

    int row = int(tgp_id.x);
    if (row >= p.m) return;

    int sg = int(tid_in_tg >> 5u);
    int lane = int(tid_in_tg & 31u);
    device const ushort* xr = x + ulong(row) * ulong(p.k);

    uint amax = 0u;
    uint bad = 0u;
    for (int kk = int(tid_in_tg); kk < p.k; kk += kUtqThreads) {
        float qv = utq1_fmul_ieee(utq1_h2f(xr[kk], p.x_bf16), utq1_h2f(su[kk], p.scale_bf16));
        uint b = as_type<uint>(qv) & 0x7FFFFFFFu;
        bad |= (b >= 0x7F800000u) ? 1u : 0u;
        amax = (b > amax) ? b : amax;
    }

    amax = simd_max(amax);
    bad = simd_or(bad);
    if (lane == 0) {
        s_max[sg] = amax;
        s_bad[sg] = bad;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid_in_tg == 0u) {
        uint gmax = s_max[0];
        uint gbad = s_bad[0];
        for (int w = 1; w < kUtqSimdGroups; ++w) {
            gmax = (s_max[w] > gmax) ? s_max[w] : gmax;
            gbad |= s_bad[w];
        }
        s_e[0] = (gbad != 0u || gmax == 0u) ? 0 : (utq1_floor_log2(gmax) - 13);
        row_exp[row] = s_e[0];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int e = s_e[0];
    device half* ar = a16 + ulong(row) * ulong(p.k);
    for (int kk = int(tid_in_tg); kk < p.k; kk += kUtqThreads) {
        float qv = utq1_fmul_ieee(utq1_h2f(xr[kk], p.x_bf16), utq1_h2f(su[kk], p.scale_bf16));
        ar[kk] = as_type<half>(utq1_scale_pow2_to_f16(qv, e));
    }
}

struct Utq1DequantNkParams {
    int k;
    int n;
    int k2;
    int col_begin;
    int n_strip;
};

// Coalesced bank-conflict-free dequantization of UTQ1 trellis into row-major W_f16 [n_strip, K].
// Each 256-thread threadgroup decodes 1 N-tile (16 rows) x 8 K-tiles (128 FP16 cols) = 4 KB threadgroup buffer.
kernel void utq1_dequant_nk(
    device const uint* trellis [[buffer(0)]],
    device half* w16 [[buffer(1)]],
    constant Utq1DequantNkParams& p [[buffer(2)]],
    uint3 tgp_id [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]])
{
    alignas(16) threadgroup uint s_w[16][64];
    threadgroup uint4 s_t[kUtqSimdGroups][16];

    int sg = int(tid_in_tg >> 5u);
    int lane = int(tid_in_tg & 31u);
    int row_loc = int(tid_in_tg >> 4u);    // 0..15
    int vec = int(tid_in_tg & 15u);        // 0..15 (8 halfs = 16 B each -> 128 halfs)

    int nt_idx = int(tgp_id.x);
    int kb_idx = int(tgp_id.y);
    int tiles_k = p.k / 16;
    int tiles_n = p.n / 16;
    if (nt_idx >= p.n_strip / 16) return;

    int nt_leaf = (p.col_begin / 16) + nt_idx;
    int kt = kb_idx * 8 + sg;
    if (kt < tiles_k) {
        device const uint4* src = (device const uint4*)trellis + (long(kt) * tiles_n + nt_leaf) * long(p.k2);
        if (lane < p.k2) s_t[sg][lane] = src[lane];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const uint* tile = (threadgroup const uint*)s_t[sg];
        half2 cw[4];
        utq1_lane_cw_tg_dispatch(tile, p.k2, lane, cw);
        int c = lane >> 2;
        int r = lane & 3;
        int v0 = 2 * sg;
        int v1 = v0 + 1;
        s_w[c][((v0 ^ c) << 2) + r]      = utq1_h2bits(cw[0]);
        s_w[c][((v1 ^ c) << 2) + r]      = utq1_h2bits(cw[1]);
        int c8 = c + 8;
        s_w[c8][((v0 ^ c8) << 2) + r]    = utq1_h2bits(cw[2]);
        s_w[c8][((v1 ^ c8) << 2) + r]    = utq1_h2bits(cw[3]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int k_col = kb_idx * 128 + vec * 8;
    if (k_col < p.k) {
        int swiz_vec = vec ^ row_loc;
        uint4 v = *(threadgroup const uint4*)(&s_w[row_loc][swiz_vec << 2]);
        ulong w_off = (ulong(nt_idx) * 16ul + ulong(row_loc)) * ulong(p.k) + ulong(k_col);
        *(device uint4*)(w16 + w_off) = v;
    }
}

struct Utq1H16EpilogueParams {
    int m;
    int n_total;
    int m0;
    int m_strip;
    int col_begin;
    int n_strip;
    int scale_bf16;
    int out_fmt;
    int has_bias;
};

// Exact zero-FP64 Mode H16 epilogue: out[m0 + r, col_begin + c] = RN_out(ldexp(FP64(c32) * FP64(sv), row_exp)) + bias.
kernel void utq1_h16_epilogue(
    device const float* c32 [[buffer(0)]],
    device const ushort* sv [[buffer(1)]],
    device const int* row_exp [[buffer(2)]],
    device const void* bias [[buffer(3)]],
    device void* out [[buffer(4)]],
    constant Utq1H16EpilogueParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    int n_loc = int(gid.x);
    int m_loc = int(gid.y);
    if (n_loc >= p.n_strip || m_loc >= p.m_strip) return;

    int row = p.m0 + m_loc;
    int col = p.col_begin + n_loc;
    float acc = c32[ulong(m_loc) * ulong(p.n_strip) + ulong(n_loc)];
    float sv_f = utq1_h2f(sv[col], p.scale_bf16);
    int e = row_exp[row];
    ulong o = ulong(row) * ulong(p.n_total) + ulong(col);
    utq1_store_h16_out(out, o, acc, sv_f, e, bias, ulong(col), p.has_bias, p.out_fmt);
}

struct Utq1PrefillMmaParams {
    int m;
    int k;
    int n;
    int k2;
    int scale_bf16;
    int out_fmt;
    int has_bias;
};

// Direct Fused Prefill MMA using Apple Silicon hardware simdgroup_half8x8 -> simdgroup_float8x8.
// Threadgroup: 256 threads (8 SIMD-groups) computes a 32 (M) x 64 (N) output tile:
//   - 2x4 SIMD-group grid: sg_m = sg >> 2 (0..1, 16 M-rows each), sg_n = sg & 3 (0..3, 16 N-cols each).
//   - Double-pumped K-loop: all 8 SIMD-groups decode in parallel (sg 0..3 decode kt,
//     sg 4..7 decode kt+1 when kt+1 < tiles_k), eliminating 50% idle SIMD-groups and halving barriers.
//   - 8 KB union threadgroup memory aliases {a[32][32], b[32][64], t[8][16]} with output c[32][64].
//   - Applies exact Mode H16 epilogue (sv, row_exp, bias) on store.
union Utq1PrefillMmaSmem {
    struct {
        half a[32][32];          // 2048 B: 32 M-rows x 32 K (2 K-tiles)
        half b[32][64];          // 4096 B: 32 K x 64 N-cols (row-major [k][n])
        uint4 t[8][16];          // 2048 B: staged trellis uint4 tiles for all 8 SIMD-groups
    } st;
    float c[32][64];             // 8192 B: FP32 tile output staging for epilogue
};

kernel void utq1_prefill_mma(
    device const uint* trellis [[buffer(0)]],
    device const half* a16 [[buffer(1)]],
    device const ushort* sv [[buffer(2)]],
    device const int* row_exp [[buffer(3)]],
    device const void* bias [[buffer(4)]],
    device void* out [[buffer(5)]],
    constant Utq1PrefillMmaParams& p [[buffer(6)]],
    uint3 tgp_id [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]])
{
    threadgroup Utq1PrefillMmaSmem sm;

    const int sg = int(tid_in_tg >> 5u);
    const int lane = int(tid_in_tg & 31u);
    const int sg_m = sg >> 2;              // 0..1 -> M-rows [16*sg_m .. +15]
    const int sg_n = sg & 3;               // 0..3 -> N-cols [16*sg_n .. +15]

    const int m0 = int(tgp_id.y) * 32;
    const int n0 = int(tgp_id.x) * 64;
    if (m0 >= p.m || n0 >= p.n) return;

    const int tiles_k = p.k / 16;
    const int tiles_n = p.n / 16;
    const int nt_base = n0 / 16;
    const int ntiles = min((p.n - n0) / 16, 4);

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int kt_off = sg >> 2;            // 0 -> kt, 1 -> kt + 1
    const int nt_loc = sg & 3;             // 0..3 N-tile within this 64-col group
    const int c_loc = lane >> 2;
    const int r_loc = 2 * (lane & 3);
    const int nc = nt_loc * 16 + c_loc;
    const int rb = kt_off * 16 + r_loc;

    for (int kt = 0; kt < tiles_k; kt += 2) {
        const int has_next = (kt + 1 < tiles_k) ? 1 : 0;
        const int k_elems = has_next ? 32 : 16;

        // 1. Load A tile [32, k_elems] across all 256 threads
        for (int idx = int(tid_in_tg); idx < 32 * k_elems; idx += kUtqThreads) {
            int rm = has_next ? (idx >> 5) : (idx >> 4);
            int rk = has_next ? (idx & 31) : (idx & 15);
            int gm = m0 + rm;
            sm.st.a[rm][rk] = (gm < p.m) ? a16[ulong(gm) * ulong(p.k) + ulong(kt * 16 + rk)] : half(0.0h);
        }

        // 2. All 8 SIMD-groups decode in parallel: sg 0..3 -> kt, sg 4..7 -> kt + 1
        if (kt_off == 0 || has_next) {
            if (nt_loc < ntiles) {
                device const uint4* src = (device const uint4*)trellis + (long(kt + kt_off) * tiles_n + (nt_base + nt_loc)) * long(p.k2);
                if (lane < p.k2) sm.st.t[sg][lane] = src[lane];
                simdgroup_barrier(mem_flags::mem_threadgroup);
                threadgroup const uint* tile = (threadgroup const uint*)sm.st.t[sg];
                half2 cw[4];
                utq1_lane_cw_tg_dispatch(tile, p.k2, lane, cw);
                sm.st.b[rb + 0][nc]     = cw[0].x;
                sm.st.b[rb + 1][nc]     = cw[0].y;
                sm.st.b[rb + 8][nc]     = cw[1].x;
                sm.st.b[rb + 9][nc]     = cw[1].y;
                sm.st.b[rb + 0][nc + 8] = cw[2].x;
                sm.st.b[rb + 1][nc + 8] = cw[2].y;
                sm.st.b[rb + 8][nc + 8] = cw[3].x;
                sm.st.b[rb + 9][nc + 8] = cw[3].y;
            } else {
                sm.st.b[rb + 0][nc]     = half(0.0h);
                sm.st.b[rb + 1][nc]     = half(0.0h);
                sm.st.b[rb + 8][nc]     = half(0.0h);
                sm.st.b[rb + 9][nc]     = half(0.0h);
                sm.st.b[rb + 0][nc + 8] = half(0.0h);
                sm.st.b[rb + 1][nc + 8] = half(0.0h);
                sm.st.b[rb + 8][nc + 8] = half(0.0h);
                sm.st.b[rb + 9][nc + 8] = half(0.0h);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Hardware simdgroup_half8x8 -> simdgroup_float8x8 MMA over ks = 0, 8 (, 16, 24)
        for (int ks = 0; ks < k_elems; ks += 8) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &sm.st.a[sg_m * 16 + 0][ks], 32);
            simdgroup_load(a1, &sm.st.a[sg_m * 16 + 8][ks], 32);
            simdgroup_load(b0, &sm.st.b[ks][sg_n * 16 + 0], 64);
            simdgroup_load(b1, &sm.st.b[ks][sg_n * 16 + 8], 64);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store FP32 accumulators to sm.c[32][64] (aliases sm.st after loop barrier) and run exact Mode H16 epilogue
    simdgroup_store(acc00, &sm.c[sg_m * 16 + 0][sg_n * 16 + 0], 64);
    simdgroup_store(acc01, &sm.c[sg_m * 16 + 0][sg_n * 16 + 8], 64);
    simdgroup_store(acc10, &sm.c[sg_m * 16 + 8][sg_n * 16 + 0], 64);
    simdgroup_store(acc11, &sm.c[sg_m * 16 + 8][sg_n * 16 + 8], 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int idx = int(tid_in_tg); idx < 32 * 64; idx += kUtqThreads) {
        int rm = idx >> 6;
        int rn = idx & 63;
        int gm = m0 + rm;
        int gn = n0 + rn;
        if (gm < p.m && gn < p.n) {
            float sv_f = utq1_h2f(sv[gn], p.scale_bf16);
            int e = row_exp[gm];
            ulong o = ulong(gm) * ulong(p.n) + ulong(gn);
            utq1_store_h16_out(out, o, sm.c[rm][rn], sv_f, e, bias, ulong(gn), p.has_bias, p.out_fmt);
        }
    }
}

// ============================================================================
// 6. Kernel 3 — Fused Routed-Expert MoE on Unified Memory (Mixed k2 & Split G/U)
// ============================================================================

// Offset-based descriptor into packed expert slabs (zero raw device pointers -> compatible with both MLX & MTLBuffer!).
struct Utq1MoeEntry {
    ulong trellis_off_u32;   // offset in uint32 words into trellis_slab
    ulong su_off;            // offset in ushort elements into su_slab
    ulong sv_off;            // offset in ushort elements into sv_slab
    int k2;                  // 4..14 or 16
    int scale_bf16;          // 0 = F16, 1 = BF16
    int kp;                  // input dimension (multiple of 16)
    int np;                  // output dimension (multiple of 16)
};

struct Utq1MoeParams {
    int m;
    int h;
    int inter;
    int topk;
    int num_experts;
    int num_roles;           // 3 (gate, up, down) or 2 (gate, down for ReLU2)
    int x_bf16;
    int w_fmt;               // 0 = F16, 1 = BF16, 2 = F32
    int act_kind;            // UtqActKind
    float clamp_limit;       // > 0.0f enables pre-SiLU clamp (Qwen/GPT-OSS), 0.0f disables
};

// Exact bit-ordered FP32 comparison (non-NaN), -0 == +0 (matches pqx_bf16_flt).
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

// Exact Cody-Waite + degree-7 Horner Taylor exp(t) matching pqx_moe_bf16_swiglu.cuh:376-416 bit-for-bit.
// With #pragma METAL fp contract(off) active, no multiply-add contracts into FMA.
inline float utq1_moe_exp(float t) {
    constexpr uint kExpMaxBits = 0x42B17217u;   // 88.72283
    if (utq1_flt_bits(kExpMaxBits, as_type<uint>(t))) {
        return as_type<float>(0x7F800000u);
    }
    const float kLog2e   = 1.44269502162933349609375f;  // 0x3FB8AA3B
    const float kLn2Hi   = 0.693359375f;                // 355 / 512
    const float kLn2Lo   = -2.12194440e-4f;
    const float kShifter = 12582912.0f;                 // 1.5 * 2^23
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
    constexpr uint kSigOneBits = 0x41851592u;   // 24 ln 2 = 16.6355323
    uint ug = as_type<uint>(g);
    if (!utq1_flt_bits(ug, kSigOneBits)) {
        return g;
    }
    // Subnormal and lowest normal exponent bins (|g| < 2^-124):
    // exp(-g) == 1.0f in FP32 => 1 + exp(-g) == 2.0f => exact flush-proof g * 0.5f.
    if ((ug & 0x7F800000u) <= 0x01000000u) {
        return utq1_fmul_ieee(g, 0.5f);
    }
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
    if (act_kind == kUtqActRelu2) {
        uint ug = as_type<uint>(gv);
        if (utq1_fnan_bits(ug)) return gv;
        bool is_pos = ((ug & 0x80000000u) == 0u) && ((ug & 0x7FFFFFFFu) != 0u);
        return is_pos ? utq1_fmul_ieee(gv, gv) : 0.0f;
    }
    if (act_kind == kUtqActGeluTanh) {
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

// Helper: evaluate one 64-column group of a single UTQ1 expert role for 1 active slot (decode GEMV core).
inline void utq1_moe_eval_group_1slot(
    device const uint* trellis_slab,
    device const ushort* su_slab,
    device const ushort* sv_slab,
    Utq1MoeEntry E,
    device const ushort* x_row_u16,
    device const float* x_row_f32,
    int input_is_f32,
    int x_bf16,
    int g,
    uint tid_in_tg,
    threadgroup uint4 (&s_tiles)[kUtqSimdGroups][64],
    threadgroup float (&s_q)[kUtqSimdGroups][16],
    threadgroup float (&s_red)[kUtqSimdGroups][kUtqGroupCols],
    threadgroup float (&y_out)[kUtqGroupCols],
    threadgroup Utq1ScanSmem& scan)
{
    const int sg = int(tid_in_tg >> 5u);
    const int lane = int(tid_in_tg & 31u);
    const int c = lane & 7;
    const int t = lane >> 3;
    const int col0 = g * kUtqGroupCols;
    const int ntiles = min((E.np - col0) / 16, 4);
    const int tiles_k = E.kp / 16;
    const int tiles_n = E.np / 16;
    const int chunks = ntiles * E.k2;
    const long kstride = long(tiles_n) * E.k2;

    device const uint4* src = (device const uint4*)(trellis_slab + E.trellis_off_u32) + long(col0 / 16) * E.k2;
    device const ushort* su = su_slab + E.su_off;
    device const ushort* sv = sv_slab + E.sv_off;
    threadgroup uint4* stage = s_tiles[sg];
    threadgroup const uint* tile = (threadgroup const uint*)(stage + t * E.k2);

    // FP32 subnormal-flush protection
    const bool need_guard = (input_is_f32 != 0 || x_bf16 != 0 || E.scale_bf16 != 0);
    bool any_unsafe = false;
    if (need_guard) {
        uint local_unsafe = 0u;
        for (int kk = int(tid_in_tg); kk < E.kp; kk += kUtqThreads) {
            float xv = input_is_f32 ? x_row_f32[kk] : utq1_h2f(x_row_u16[kk], x_bf16);
            float suv = utq1_h2f(su[kk], E.scale_bf16);
            local_unsafe |= utq1_pair_needs_ieee(xv, suv);
        }
        local_unsafe = simd_or(local_unsafe);
        if (lane == 0) scan.unsafe[sg] = local_unsafe;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint tg_unsafe = 0u;
        for (int w = 0; w < kUtqSimdGroups; ++w) tg_unsafe |= scan.unsafe[w];
        any_unsafe = (tg_unsafe != 0u);
    }

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    if (!any_unsafe) {
        for (int kt = sg; kt < tiles_k; kt += kUtqSimdGroups) {
            stage[lane] = (lane < chunks) ? src[long(kt) * kstride + lane] : uint4(0u);
            stage[lane + 32] = (lane + 32 < chunks) ? src[long(kt) * kstride + lane + 32] : uint4(0u);
            if (lane < 16) {
                int kk = 16 * kt + lane;
                float xv = input_is_f32 ? x_row_f32[kk] : utq1_h2f(x_row_u16[kk], x_bf16);
                float suv = utq1_h2f(su[kk], E.scale_bf16);
                s_q[sg][utq1_q_slot(lane)] = xv * suv;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            if (t < ntiles) {
                utq1_accum_1row_tile_dispatch(tile, E.k2, c, s_q[sg], acc0, acc1);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        for (int kt = sg; kt < tiles_k; kt += kUtqSimdGroups) {
            stage[lane] = (lane < chunks) ? src[long(kt) * kstride + lane] : uint4(0u);
            stage[lane + 32] = (lane + 32 < chunks) ? src[long(kt) * kstride + lane + 32] : uint4(0u);
            if (lane < 16) {
                int kk = 16 * kt + lane;
                float xv = input_is_f32 ? x_row_f32[kk] : utq1_h2f(x_row_u16[kk], x_bf16);
                float suv = utq1_h2f(su[kk], E.scale_bf16);
                s_q[sg][utq1_q_slot(lane)] = utq1_fmul_ieee(xv, suv);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            if (t < ntiles) {
                utq1_accum_1row_tile_ieee_dispatch(tile, E.k2, c, s_q[sg], acc0, acc1);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    int col_loc = 16 * t + c;
    s_red[sg][col_loc]     = acc0;
    s_red[sg][col_loc + 8] = acc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid_in_tg < uint(kUtqGroupCols)) {
        int cc = int(tid_in_tg);
        float s = 0.0f;
        if (!any_unsafe) {
            for (int w = 0; w < kUtqSimdGroups; ++w) {
                s = s + s_red[w][cc];
            }
        } else {
            for (int w = 0; w < kUtqSimdGroups; ++w) {
                s = utq1_fadd_ieee(s, s_red[w][cc]);
            }
        }
        int col = col0 + cc;
        if (col < E.np) {
            float sv_f = utq1_h2f(sv[col], E.scale_bf16);
            y_out[cc] = need_guard ? utq1_fmul_ieee(s, sv_f) : (s * sv_f);
        } else {
            y_out[cc] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Fused MoE Gate + Up + Activation kernel:
// Grid: x = ceil(inter / 64), y = m * topk (one threadgroup per (64-col group, active routing slot)).
kernel void utq1_moe_gemv_gu(
    device const uint* trellis_slab [[buffer(0)]],
    device const ushort* su_slab [[buffer(1)]],
    device const ushort* sv_slab [[buffer(2)]],
    device const Utq1MoeEntry* table [[buffer(3)]],
    device const ushort* x [[buffer(4)]],
    device const int* topk_ids [[buffer(5)]],
    device float* act [[buffer(6)]],
    constant Utq1MoeParams& p [[buffer(7)]],
    uint3 tgp_id [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]])
{
    threadgroup uint4 s_tiles[kUtqSimdGroups][64];
    threadgroup float s_q[kUtqSimdGroups][16];
    threadgroup float s_red[kUtqSimdGroups][kUtqGroupCols];
    threadgroup float y_gate[kUtqGroupCols];
    threadgroup float y_up[kUtqGroupCols];
    threadgroup Utq1ScanSmem scan;

    int g = int(tgp_id.x);
    int slot = int(tgp_id.y);
    if (slot >= p.m * p.topk) return;

    int eid = topk_ids[slot];
    int col0 = g * kUtqGroupCols;
    if (eid < 0 || eid >= p.num_experts) {
        if (tid_in_tg < uint(kUtqGroupCols)) {
            int col = col0 + int(tid_in_tg);
            if (col < p.inter) {
                act[ulong(slot) * ulong(p.inter) + ulong(col)] = 0.0f;
            }
        }
        return;
    }

    int tok = slot / p.topk;
    device const ushort* x_row = x + ulong(tok) * ulong(p.h);
    Utq1MoeEntry E_gate = table[eid * p.num_roles + 0];
    utq1_moe_eval_group_1slot(trellis_slab, su_slab, sv_slab, E_gate,
                              x_row, nullptr, 0, p.x_bf16, g, tid_in_tg,
                              s_tiles, s_q, s_red, y_gate, scan);

    if (p.num_roles == 3) {
        Utq1MoeEntry E_up = table[eid * p.num_roles + 1];
        utq1_moe_eval_group_1slot(trellis_slab, su_slab, sv_slab, E_up,
                                  x_row, nullptr, 0, p.x_bf16, g, tid_in_tg,
                                  s_tiles, s_q, s_red, y_up, scan);
    }

    if (tid_in_tg < uint(kUtqGroupCols)) {
        int cc = int(tid_in_tg);
        int col = col0 + cc;
        if (col < p.inter) {
            float uv = (p.num_roles == 3) ? y_up[cc] : 1.0f;
            act[ulong(slot) * ulong(p.inter) + ulong(col)] =
                utq1_moe_act(y_gate[cc], uv, p.act_kind, p.clamp_limit);
        }
    }
}

// Fused MoE Down projection kernel:
// Grid: x = ceil(h / 64), y = m * topk.
kernel void utq1_moe_gemv_down(
    device const uint* trellis_slab [[buffer(0)]],
    device const ushort* su_slab [[buffer(1)]],
    device const ushort* sv_slab [[buffer(2)]],
    device const Utq1MoeEntry* table [[buffer(3)]],
    device const float* act [[buffer(4)]],
    device const int* topk_ids [[buffer(5)]],
    device float* y_slots [[buffer(6)]],
    constant Utq1MoeParams& p [[buffer(7)]],
    uint3 tgp_id [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]])
{
    threadgroup uint4 s_tiles[kUtqSimdGroups][64];
    threadgroup float s_q[kUtqSimdGroups][16];
    threadgroup float s_red[kUtqSimdGroups][kUtqGroupCols];
    threadgroup float y_out[kUtqGroupCols];
    threadgroup Utq1ScanSmem scan;

    int g = int(tgp_id.x);
    int slot = int(tgp_id.y);
    if (slot >= p.m * p.topk) return;

    int eid = topk_ids[slot];
    int col0 = g * kUtqGroupCols;
    if (eid < 0 || eid >= p.num_experts) {
        if (tid_in_tg < uint(kUtqGroupCols)) {
            int col = col0 + int(tid_in_tg);
            if (col < p.h) {
                y_slots[ulong(slot) * ulong(p.h) + ulong(col)] = 0.0f;
            }
        }
        return;
    }

    device const float* act_row = act + ulong(slot) * ulong(p.inter);
    Utq1MoeEntry E_down = table[eid * p.num_roles + (p.num_roles - 1)];
    utq1_moe_eval_group_1slot(trellis_slab, su_slab, sv_slab, E_down,
                              nullptr, act_row, 1, 0, g, tid_in_tg,
                              s_tiles, s_q, s_red, y_out, scan);

    if (tid_in_tg < uint(kUtqGroupCols)) {
        int cc = int(tid_in_tg);
        int col = col0 + cc;
        if (col < p.h) {
            y_slots[ulong(slot) * ulong(p.h) + ulong(col)] = y_out[cc];
        }
    }
}

// Exact FP32 weighted MoE slot reduction in deterministic order 0..topk-1 -> F16/BF16 output.
kernel void utq1_moe_reduce(
    device const float* y_slots [[buffer(0)]],
    device const int* topk_ids [[buffer(1)]],
    device const void* topk_weights [[buffer(2)]],
    device ushort* out [[buffer(3)]],
    constant Utq1MoeParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    int col = int(gid.x);
    int tok = int(gid.y);
    if (col >= p.h || tok >= p.m) return;

    float acc = 0.0f;
    for (int k = 0; k < p.topk; ++k) {
        int slot = tok * p.topk + k;
        int eid = topk_ids[slot];
        if (eid < 0 || eid >= p.num_experts) continue;
        float w;
        if (p.w_fmt == 2) {
            w = ((device const float*)topk_weights)[slot];
        } else {
            w = utq1_h2f(((device const ushort*)topk_weights)[slot], p.w_fmt);
        }
        if ((as_type<uint>(w) & 0x7FFFFFFFu) == 0u) continue;
        // Separate RN32 multiply and flush-proof RN32 add (#pragma METAL fp contract(off) prevents FMA).
        float prod = utq1_fmul_ieee(w, y_slots[ulong(slot) * ulong(p.h) + ulong(col)]);
        acc = utq1_fadd_ieee(acc, prod);
    }
    ulong o = ulong(tok) * ulong(p.h) + ulong(col);
    out[o] = p.x_bf16 ? utq1_f32_to_bf16(acc) : utq1_f32_to_f16(acc);
}

// ============================================================================
// 7. Grouped MoE Batched Prefill MMA (simdgroup_half8x8 -> simdgroup_float8x8)
// ============================================================================
// Processes one expert's grouped active slots [slot_begin .. slot_begin + count) for a single role
// (gate, up, or down) using hardware simdgroup_half8x8 -> FP32 accumulation, writing FP32 outputs
// to dst_slots[sorted_slots[s], col] so arbitrary mixed-k2 & split-gate/up experts share one dispatch path.
struct Utq1MoePrefillRoleParams {
    ulong trellis_off_u32;
    ulong su_off;
    ulong sv_off;
    int slot_begin;        // offset into sorted_slots for this expert
    int count;             // active slots for this expert
    int kp;
    int np;
    int k2;
    int scale_bf16;
    int input_is_f32;      // 0 = gather from x[slot/topk] (u16 F16/BF16), 1 = gather from act[slot] (f32)
    int x_bf16;
    int topk;
};

union Utq1MoeMmaSmem {
    struct {
        half a[32][16];
        half b[16][64];
        uint4 t[4][16];
    } st;
    float c[32][64];
};

kernel void utq1_moe_prefill_role_mma(
    device const uint* trellis_slab [[buffer(0)]],
    device const ushort* su_slab [[buffer(1)]],
    device const ushort* sv_slab [[buffer(2)]],
    device const ushort* x_u16 [[buffer(3)]],
    device const float* x_f32 [[buffer(4)]],
    device const int* sorted_slots [[buffer(5)]],
    device float* dst_slots [[buffer(6)]],
    constant Utq1MoePrefillRoleParams& p [[buffer(7)]],
    uint3 tgp_id [[threadgroup_position_in_grid]],
    uint tid_in_tg [[thread_index_in_threadgroup]])
{
    threadgroup Utq1MoeMmaSmem sm;
    threadgroup int s_slots[32];
    threadgroup int s_row_e[32];

    const int sg = int(tid_in_tg >> 5u);
    const int lane = int(tid_in_tg & 31u);
    const int sg_m = sg >> 2;
    const int sg_n = sg & 3;

    const int m0 = int(tgp_id.y) * 32;
    const int n0 = int(tgp_id.x) * 64;
    if (m0 >= p.count || n0 >= p.np) return;

    device const uint* trellis = trellis_slab + p.trellis_off_u32;
    device const ushort* su = su_slab + p.su_off;
    device const ushort* sv = sv_slab + p.sv_off;
    device const int* expert_slots = sorted_slots + p.slot_begin;

    const int tiles_k = p.kp / 16;
    const int tiles_n = p.np / 16;
    const int nt_base = n0 / 16;
    const int ntiles = min((p.np - n0) / 16, 4);

    // Load active slot indices and compute per-row power-of-two scale exponent e for this 32-slot chunk
    if (tid_in_tg < 32u) {
        int idx = m0 + int(tid_in_tg);
        s_slots[tid_in_tg] = (idx < p.count) ? expert_slots[idx] : -1;
        s_row_e[tid_in_tg] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 8 SIMD-groups cooperatively compute row_exp for the 32 rows (4 rows per SIMD-group)
    for (int r = sg; r < 32; r += kUtqSimdGroups) {
        int slot = s_slots[r];
        uint amax = 0u;
        uint bad = 0u;
        if (slot >= 0) {
            int tok = slot / p.topk;
            for (int kk = lane; kk < p.kp; kk += 32) {
                float xv = p.input_is_f32
                    ? x_f32[ulong(slot) * ulong(p.kp) + ulong(kk)]
                    : utq1_h2f(x_u16[ulong(tok) * ulong(p.kp) + ulong(kk)], p.x_bf16);
                float qv = utq1_fmul_ieee(xv, utq1_h2f(su[kk], p.scale_bf16));
                uint b = as_type<uint>(qv) & 0x7FFFFFFFu;
                bad |= (b >= 0x7F800000u) ? 1u : 0u;
                amax = (b > amax) ? b : amax;
            }
        }
        amax = simd_max(amax);
        bad = simd_or(bad);
        if (lane == 0) {
            s_row_e[r] = (slot < 0 || bad != 0u || amax == 0u) ? 0 : (utq1_floor_log2(amax) - 13);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (int kt = 0; kt < tiles_k; ++kt) {
        for (int idx = int(tid_in_tg); idx < 32 * 16; idx += kUtqThreads) {
            int rm = idx >> 4;
            int rk = idx & 15;
            int slot = s_slots[rm];
            if (slot >= 0) {
                int kk = kt * 16 + rk;
                int tok = slot / p.topk;
                float xv = p.input_is_f32
                    ? x_f32[ulong(slot) * ulong(p.kp) + ulong(kk)]
                    : utq1_h2f(x_u16[ulong(tok) * ulong(p.kp) + ulong(kk)], p.x_bf16);
                float qv = utq1_fmul_ieee(xv, utq1_h2f(su[kk], p.scale_bf16));
                sm.st.a[rm][rk] = as_type<half>(utq1_scale_pow2_to_f16(qv, s_row_e[rm]));
            } else {
                sm.st.a[rm][rk] = half(0.0h);
            }
        }

        if (sg < 4) {
            int c = lane >> 2;
            int r = 2 * (lane & 3);
            int nc = sg * 16 + c;
            if (sg < ntiles) {
                device const uint4* src = (device const uint4*)trellis + (long(kt) * tiles_n + (nt_base + sg)) * long(p.k2);
                if (lane < p.k2) sm.st.t[sg][lane] = src[lane];
                simdgroup_barrier(mem_flags::mem_threadgroup);
                threadgroup const uint* tile = (threadgroup const uint*)sm.st.t[sg];
                half2 cw[4];
                utq1_lane_cw_tg_dispatch(tile, p.k2, lane, cw);
                sm.st.b[r + 0][nc]     = cw[0].x;
                sm.st.b[r + 1][nc]     = cw[0].y;
                sm.st.b[r + 8][nc]     = cw[1].x;
                sm.st.b[r + 9][nc]     = cw[1].y;
                sm.st.b[r + 0][nc + 8] = cw[2].x;
                sm.st.b[r + 1][nc + 8] = cw[2].y;
                sm.st.b[r + 8][nc + 8] = cw[3].x;
                sm.st.b[r + 9][nc + 8] = cw[3].y;
            } else {
                sm.st.b[r + 0][nc]     = half(0.0h);
                sm.st.b[r + 1][nc]     = half(0.0h);
                sm.st.b[r + 8][nc]     = half(0.0h);
                sm.st.b[r + 9][nc]     = half(0.0h);
                sm.st.b[r + 0][nc + 8] = half(0.0h);
                sm.st.b[r + 1][nc + 8] = half(0.0h);
                sm.st.b[r + 8][nc + 8] = half(0.0h);
                sm.st.b[r + 9][nc + 8] = half(0.0h);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int ks = 0; ks < 16; ks += 8) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &sm.st.a[sg_m * 16 + 0][ks], 16);
            simdgroup_load(a1, &sm.st.a[sg_m * 16 + 8][ks], 16);
            simdgroup_load(b0, &sm.st.b[ks][sg_n * 16 + 0], 64);
            simdgroup_load(b1, &sm.st.b[ks][sg_n * 16 + 8], 64);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, &sm.c[sg_m * 16 + 0][sg_n * 16 + 0], 64);
    simdgroup_store(acc01, &sm.c[sg_m * 16 + 0][sg_n * 16 + 8], 64);
    simdgroup_store(acc10, &sm.c[sg_m * 16 + 8][sg_n * 16 + 0], 64);
    simdgroup_store(acc11, &sm.c[sg_m * 16 + 8][sg_n * 16 + 8], 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int idx = int(tid_in_tg); idx < 32 * 64; idx += kUtqThreads) {
        int rm = idx >> 6;
        int rn = idx & 63;
        int slot = s_slots[rm];
        int gn = n0 + rn;
        if (slot >= 0 && gn < p.np) {
            float sv_f = utq1_h2f(sv[gn], p.scale_bf16);
            float y = utq1_h16_elem_f32(sm.c[rm][rn], sv_f, s_row_e[rm]);
            dst_slots[ulong(slot) * ulong(p.np) + ulong(gn)] = y;
        }
    }
}

struct Utq1MoeActParams {
    int total_slots;
    int inter;
    int has_up;
    int act_kind;
    float clamp_limit;
};

kernel void utq1_moe_apply_act(
    device const float* gate_slots [[buffer(0)]],
    device const float* up_slots [[buffer(1)]],
    device float* act_slots [[buffer(2)]],
    constant Utq1MoeActParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int col = int(gid.x);
    int slot = int(gid.y);
    if (col >= p.inter || slot >= p.total_slots) return;
    ulong idx = ulong(slot) * ulong(p.inter) + ulong(col);
    float gv = gate_slots[idx];
    float uv = p.has_up ? up_slots[idx] : 1.0f;
    act_slots[idx] = utq1_moe_act(gv, uv, p.act_kind, p.clamp_limit);
}
