# SPDX-License-Identifier: MIT
"""Bit-exact CPU mirror of metal/utq1_kernels.metal for Linux verification & golden oracle generation.

Replicates the exact bit extraction, span alignment, FP16x2 odd-cubic codeword math,
Mode F32 GEMV accumulation, Mode H16 row-exponent scaling + zero-FP64 integer RNE epilogue,
and MoE routing/activation/reduction of metal/utq1_kernels.metal.
"""

from __future__ import annotations

import hashlib
import math
import struct
from typing import Optional, Sequence

import numpy as np

UTQ1_MAGIC = 0x31515455  # Little-endian bytes: 55 54 51 31 ("UTQ1")
UTQ1_RATES = (2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 8.0)
UTQ1_VALID_K2 = (4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16)
UTQ1_HASH_M = 0x83DCD12D
CANONICAL_BOOK_1021_SHA256 = "d0d291f668ab6bcbb2cabbccd99f262229078c37f5248d646d843372b3b6d01a"

OUT_F16 = 0
OUT_BF16 = 1
OUT_F32 = 2

ACT_SILU = 0
ACT_GELU_TANH = 1
ACT_RELU2 = 2


def validate_k2(k2: int) -> int:
    k2_int = int(k2)
    if k2_int not in UTQ1_VALID_K2:
        raise ValueError(f"Unsupported UTQ1 k2={k2_int}; valid k2 in {UTQ1_VALID_K2} (7.5 bpw is not a UTQ1 rate)")
    return k2_int


# ---------------------------------------------------------------------------
# Exact IEEE-754 bit helpers mirroring metal/utq1_kernels.metal
# ---------------------------------------------------------------------------

def f32_to_u32(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def u32_to_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]


def f16_bits_to_f32(h: int) -> float:
    return float(np.uint16(h).view(np.float16).astype(np.float32))


def bf16_bits_to_f32(h: int) -> float:
    return u32_to_f32((int(h) & 0xFFFF) << 16)


def bf16_u16_to_f32_array(arr_u16: np.ndarray) -> np.ndarray:
    return (arr_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def f16_u16_to_f32_array(arr_u16: np.ndarray) -> np.ndarray:
    return arr_u16.view(np.float16).astype(np.float32)


def u16_to_f32_array(arr_u16: np.ndarray, is_bf16: bool) -> np.ndarray:
    return bf16_u16_to_f32_array(arr_u16) if is_bf16 else f16_u16_to_f32_array(arr_u16)


def f32_to_bf16_u16(f: float) -> int:
    """Exact mirror of utq1_f32_to_bf16 / pqx_f32_to_bf16."""
    u = f32_to_u32(f)
    if (u & 0x7FFFFFFF) > 0x7F800000:
        return 0x7FC0
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF


def f32_to_f16_u16(f: float) -> int:
    """Exact mirror of utq1_f32_to_f16 / pqx_f32_to_f16 (RNE, subnormals kept, NaN -> sign|0x7E00)."""
    u = f32_to_u32(f)
    a = u & 0x7FFFFFFF
    sign = (u >> 16) & 0x8000
    if a > 0x7F800000:
        h = 0x7E00
    elif a >= 0x477FF000:
        h = 0x7C00
    elif a >= 0x38800000:
        r = a - 0x38000000
        h = (r + 0x0FFF + ((r >> 13) & 1)) >> 13
    elif a <= 0x33000000:
        h = 0
    else:
        shift = 126 - (a >> 23)
        m = (a & 0x007FFFFF) | 0x00800000
        q = m >> shift
        rem = m & ((1 << shift) - 1)
        half_bit = 1 << (shift - 1)
        h = q + (1 if (rem > half_bit or (rem == half_bit and (q & 1))) else 0)
    return (sign | h) & 0xFFFF


def f32_array_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u = np.asarray(arr, dtype=np.float32).view(np.uint32)
    is_nan = (u & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounded = ((u.astype(np.uint64) + 0x7FFF + ((u >> np.uint32(16)) & np.uint32(1))) >> 16).astype(np.uint16)
    return np.where(is_nan, np.uint16(0x7FC0), rounded)


def f32_array_to_f16_u16(arr: np.ndarray) -> np.ndarray:
    flat = np.asarray(arr, dtype=np.float32).reshape(-1)
    u = flat.view(np.uint32)
    # Fast vectorized path for normal/zero/inf, exact scalar fallback for rare NaN/subnormal edge bits
    a = u & np.uint32(0x7FFFFFFF)
    is_nan = a > np.uint32(0x7F800000)
    out = flat.astype(np.float16).view(np.uint16)
    if np.any(is_nan):
        sign = ((u >> np.uint32(16)) & np.uint32(0x8000)).astype(np.uint16)
        out = np.where(is_nan, sign | np.uint16(0x7E00), out)
    return out.reshape(arr.shape)


def f16_u16_to_f32(arr_u16: np.ndarray) -> np.ndarray:
    """Decode raw IEEE-754 binary16 uint16 bit array to float32."""
    return u16_to_f32_array(arr_u16, is_bf16=False)


def bf16_u16_to_f32(arr_u16: np.ndarray) -> np.ndarray:
    """Decode raw bfloat16 uint16 bit array to float32."""
    return u16_to_f32_array(arr_u16, is_bf16=True)


def utq1_floor_log2_u32(abs_bits: int) -> int:
    """Exact mirror of utq1_floor_log2 in metal/utq1_kernels.metal."""
    ex = abs_bits >> 23
    if ex != 0:
        return ex - 127
    m = abs_bits & 0x7FFFFF
    # 32-bit clz(m) - 9
    clz = 32 - m.bit_length()
    lz = clz - 9
    return -127 - lz


def utq1_pow2_f32(e: int) -> float:
    return u32_to_f32(((e + 127) & 0xFF) << 23)


def utq1_h16_exact_finite(sb: int, vb: int, row_e: int, eb: int, p: int, bias: int) -> int:
    """Exact integer mirror of utq1_h16_exact_finite<EB, P, BIAS> in metal/utq1_kernels.metal."""
    emax = (1 << eb) - 1
    sign = (((sb ^ vb) >> 31) & 1) << (eb + p)
    s_abs = sb & 0x7FFFFFFF
    v_abs = vb & 0x7FFFFFFF
    s_exp = s_abs >> 23
    v_exp = v_abs >> 23

    if s_exp != 0:
        es = s_exp - 127
        ms = (s_abs & 0x7FFFFF) | 0x800000
    else:
        sm = s_abs & 0x7FFFFF
        lz = (32 - sm.bit_length()) - 8
        es = -126 - lz
        ms = sm << lz

    if v_exp != 0:
        ev = v_exp - 127
        mv = (v_abs & 0x7FFFFF) | 0x800000
    else:
        vm = v_abs & 0x7FFFFF
        lz = (32 - vm.bit_length()) - 8
        ev = -126 - lz
        mv = vm << lz

    prod = ms * mv
    e_tot = es + ev + row_e
    if prod >= (1 << 47):
        e_tot += 1
    else:
        prod <<= 1

    te = e_tot + bias
    if te >= emax:
        return sign | (emax << p)

    if te < 1:
        sig = prod
        shift = (47 - p) + (1 - te)
        base = 0
        if shift >= 49:
            return sign
    else:
        sig = prod & ((1 << 47) - 1)
        shift = 47 - p
        base = te << p

    half_bit = 1 << (shift - 1)
    rem = sig & ((half_bit << 1) - 1)
    r = base + (sig >> shift)
    if rem > half_bit or (rem == half_bit and (r & 1)):
        r += 1
    return sign | r


def utq1_h16_elem(s: float, sv: float, row_e: int, eb: int, p: int, bias: int) -> int:
    """Exact mirror of utq1_h16_elem<EB, P, BIAS> (zero FP64)."""
    emax = (1 << eb) - 1
    sb = f32_to_u32(s)
    vb = f32_to_u32(sv)
    sa = sb & 0x7FFFFFFF
    va = vb & 0x7FFFFFFF
    if sa != 0 and va != 0 and sa < 0x7F800000 and va < 0x7F800000:
        return utq1_h16_exact_finite(sb, vb, row_e, eb, p, bias)
    s_nan = sa > 0x7F800000
    v_nan = va > 0x7F800000
    s_inf = sa == 0x7F800000
    v_inf = va == 0x7F800000
    s_zero = sa == 0
    v_zero = va == 0
    if s_nan:
        qnan_sign = ((sb >> 31) & 1) << (eb + p)
        payload = (sa & 0x7FFFFF) >> (23 - p)
        return qnan_sign | (emax << p) | (1 << (p - 1)) | payload
    if v_nan:
        qnan_sign = ((vb >> 31) & 1) << (eb + p)
        payload = (va & 0x7FFFFF) >> (23 - p)
        return qnan_sign | (emax << p) | (1 << (p - 1)) | payload
    if (s_inf and v_zero) or (v_inf and s_zero):
        return (emax << p) | (1 << (p - 1))
    sign = (((sb ^ vb) >> 31) & 1) << (eb + p)
    if s_inf or v_inf:
        return sign | (emax << p)
    return sign


# ---------------------------------------------------------------------------
# Normative UTQ1 cubic codeword & trellis ring bit extraction
# ---------------------------------------------------------------------------

def _fma_f16_exact(a_f64: np.ndarray, b_f64: np.ndarray, c_f64: np.ndarray) -> np.ndarray:
    """Exact single-rounding IEEE-754 binary16 FMA: RN16(a * b + c) using exact float64 intermediates."""
    # All inputs are exact binary16 values, so a*b + c is exact in binary64 (53-bit significand >> 22 bits).
    return (a_f64 * b_f64 + c_f64).astype(np.float16)


def utq1_codeword_book_1021() -> np.ndarray:
    """Return the 1,021 canonical FP16 codewords for z = 0..1020 (dtype '<f2')."""
    z = np.arange(1021, dtype=np.uint16)
    a = (np.uint16(0x6400) + z).view("<f2").astype(np.float64)
    g = np.uint16(0x16EE).view("<f2").astype(np.float64)
    b = np.uint16(0xC131).view("<f2").astype(np.float64)
    one = np.uint16(0x3C00).view("<f2").astype(np.float64)
    t = _fma_f16_exact(a, g, b).astype(np.float64)
    t2p1 = _fma_f16_exact(t, t, one).astype(np.float64)
    c = (t * t2p1).astype("<f2")
    return c


def utq1_codeword_sweep_65536() -> np.ndarray:
    """Return C(s) for all 65,536 16-bit states s = 0..65535 (dtype '<f2')."""
    book = utq1_codeword_book_1021()
    s = np.arange(65536, dtype=np.uint32)
    h = (s * np.uint32(UTQ1_HASH_M)) & np.uint32(0xFFFFFFFF)
    z = (h & 0xFF) + ((h >> 8) & 0xFF) + ((h >> 16) & 0xFF) + (h >> 24)
    return book[z]


def utq1_codeword_book_sha256() -> str:
    book = utq1_codeword_book_1021()
    return hashlib.sha256(book.view("<u2").tobytes()).hexdigest()


def utq1_fshr_u32(lo: int, hi: int, n: int) -> int:
    s = n & 31
    if s == 0:
        return lo & 0xFFFFFFFF
    return (((lo & 0xFFFFFFFF) >> s) | (((hi & 0xFFFFFFFF) << (32 - s)) & 0xFFFFFFFF)) & 0xFFFFFFFF


def utq1_span_extract_tile_mirror(tile_u32: np.ndarray, k2: int) -> np.ndarray:
    """Exact step-by-step mirror of utq1_span_load_align_tg + utq1_span_win in utq1_kernels.metal.

    Returns [16, 16] uint16 FP16 codeword bits in [k_row, n_col] order for one tile.
    """
    validate_k2(k2)
    book_u16 = utq1_codeword_sweep_65536().view(np.uint16)
    out = np.empty((16, 16), dtype=np.uint16)
    w_cnt = (k2 // 2 + 1) if (k2 & 1) == 0 else ((k2 + 3) // 2)

    for c in range(8):
        first = (c * k2) >> 1
        wrap = (first - 1) if c != 0 else (4 * k2 - 1)
        u = [0] * w_cnt
        u[0] = int(tile_u32[wrap])
        for m in range(w_cnt - 1):
            u[m + 1] = int(tile_u32[first + m])
        v = [0] * 9
        if (k2 & 1) == 0:
            for m in range(w_cnt):
                v[m] = u[m]
        else:
            sh16 = 16 - 16 * (c & 1)
            for m in range(w_cnt - 1):
                v[m] = utq1_fshr_u32(u[m + 1], u[m], sh16)

        for qtr in range(4):
            base_j = 8 * qtr
            states = []
            for dj in range(8):
                j = base_j + dj
                e = (32 if (k2 & 1) == 0 else 16) + (((j + 1) * k2) >> 1)
                m_idx = (e - 1) >> 5
                sh = (32 - (e & 31)) & 31
                if sh <= 16:
                    st = (v[m_idx] >> sh) & 0xFFFF
                else:
                    st = utq1_fshr_u32(v[m_idx], v[m_idx - 1], sh) & 0xFFFF
                states.append(st)
            r = 2 * qtr
            out[r + 0, c] = book_u16[states[0]]
            out[r + 1, c] = book_u16[states[1]]
            out[r + 8, c] = book_u16[states[2]]
            out[r + 9, c] = book_u16[states[3]]
            out[r + 0, c + 8] = book_u16[states[4]]
            out[r + 1, c + 8] = book_u16[states[5]]
            out[r + 8, c + 8] = book_u16[states[6]]
            out[r + 9, c + 8] = book_u16[states[7]]
    return out


def utq1_decode_cpu(trellis_i16: np.ndarray, k2: int) -> np.ndarray:
    """Decode UTQ1 trellis [K/16, N/16, 8*k2] I16 into unscaled FP16 [K, N]."""
    validate_k2(k2)
    tr = np.ascontiguousarray(trellis_i16)
    if tr.ndim != 3 or tr.shape[2] != 8 * k2 or tr.dtype != np.dtype("<i2"):
        raise ValueError(f"Expected contiguous int16 [K/16, N/16, {8*k2}], got {tr.shape} {tr.dtype}")
    tiles_k, tiles_n, _ = tr.shape
    words = tr.view("<u4").astype(np.uint64)  # [tiles_k, tiles_n, 4*k2]
    end = (np.arange(1, 257, dtype=np.uint64) * np.uint64(k2)) >> np.uint64(1)
    pairs = (np.roll(words, 1, axis=2) << np.uint64(32)) | words
    windows = (pairs[..., (end - 1) // 32] >> ((-end) % 32)).astype("<u2")

    r, c = np.indices((16, 16))
    slot = 32 * (c % 8) + 8 * ((r % 8) // 2) + 4 * (c // 8) + 2 * (r // 8) + (r % 2)
    book = utq1_codeword_sweep_65536()
    # [tiles_k, tiles_n, 16, 16] -> [tiles_k, 16, tiles_n, 16] -> [K, N]
    decoded = book[windows[..., slot]].transpose(0, 2, 1, 3).reshape(tiles_k * 16, tiles_n * 16)
    return decoded


def _apply_bias_and_cast(y_f32: np.ndarray, bias: Optional[np.ndarray], out_fmt: int) -> np.ndarray:
    """Apply UTQ1 bias rule: out = RN_out(RN_out(y) + bias)."""
    if out_fmt == OUT_F32:
        out = y_f32.astype(np.float32, copy=True)
        if bias is not None:
            out = (out + np.asarray(bias, dtype=np.float32)).astype(np.float32)
        return out
    bf = out_fmt == OUT_BF16
    v_u16 = f32_array_to_bf16_u16(y_f32) if bf else f32_array_to_f16_u16(y_f32)
    if bias is not None:
        b_u16 = np.asarray(bias, dtype=np.uint16)
        s = u16_to_f32_array(v_u16, bf) + u16_to_f32_array(b_u16, bf)
        v_u16 = f32_array_to_bf16_u16(s) if bf else f32_array_to_f16_u16(s)
    return v_u16


def _f32_matmul_exact(q: np.ndarray, w_f32: np.ndarray) -> np.ndarray:
    """True IEEE-754 Mode F32 accumulation: acc = RN32(acc + RN32(q[m, k] * w[k, n]))."""
    m, k = q.shape
    n = w_f32.shape[1]
    acc = np.zeros((m, n), dtype=np.float32)
    for kk in range(k):
        prod = (q[:, kk : kk + 1] * w_f32[kk : kk + 1, :]).astype(np.float32)
        acc = (acc + prod).astype(np.float32)
    return acc


def utq1_gemv_cpu(
    trellis_i16: np.ndarray,
    su_u16: np.ndarray,
    sv_u16: np.ndarray,
    x_u16: np.ndarray,
    k2: int,
    *,
    x_bf16: bool = False,
    scale_bf16: bool = False,
    out_fmt: int = OUT_F16,
    bias: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Mode F32 GEMV reference: q = RN32(x * su), FP32 sum of C * q, y = RN32(acc * sv), cast + bias.

    Returns uint16 raw bits for OUT_F16/OUT_BF16, or float32 array for OUT_F32.
    """
    w_f32 = utq1_decode_cpu(trellis_i16, k2).astype(np.float32)  # [K, N]
    x_f32 = u16_to_f32_array(x_u16, x_bf16)  # [M, K]
    su_f32 = u16_to_f32_array(su_u16, scale_bf16)  # [K]
    sv_f32 = u16_to_f32_array(sv_u16, scale_bf16)  # [N]
    q = (x_f32 * su_f32[None, :]).astype(np.float32)
    acc = _f32_matmul_exact(q, w_f32)
    y = (acc * sv_f32[None, :]).astype(np.float32)
    return _apply_bias_and_cast(y, bias, out_fmt)


def utq1_row_exp_cpu(
    x_u16: np.ndarray,
    su_u16: np.ndarray,
    *,
    x_bf16: bool = False,
    scale_bf16: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact mirror of utq1_row_exp in metal/utq1_kernels.metal.

    Returns (row_exp [M] int32, a16 [M, K] float16).
    """
    x_f32 = u16_to_f32_array(x_u16, x_bf16)
    su_f32 = u16_to_f32_array(su_u16, scale_bf16)
    q = (x_f32 * su_f32[None, :]).astype(np.float32)
    m, k = q.shape
    row_exp = np.zeros((m,), dtype=np.int32)
    a16 = np.empty((m, k), dtype=np.float16)
    q_bits = q.view(np.uint32)
    for r in range(m):
        abs_b = q_bits[r] & np.uint32(0x7FFFFFFF)
        bad = bool(np.any(abs_b >= np.uint32(0x7F800000)))
        amax = int(np.max(abs_b)) if k > 0 else 0
        e = 0 if (bad or amax == 0) else (utq1_floor_log2_u32(amax) - 13)
        row_exp[r] = e
        e1 = -e if -e < 127 else 127
        s1 = np.float32(utq1_pow2_f32(e1))
        s2 = np.float32(utq1_pow2_f32(-e - e1))
        scaled = (q[r] * s1) * s2
        a16[r] = f32_array_to_f16_u16(scaled).view(np.float16)
    return row_exp, a16


def utq1_prefill_h16_cpu(
    trellis_i16: np.ndarray,
    su_u16: np.ndarray,
    sv_u16: np.ndarray,
    x_u16: np.ndarray,
    k2: int,
    *,
    x_bf16: bool = False,
    scale_bf16: bool = False,
    out_fmt: int = OUT_F16,
    bias: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Exact Mode H16 prefill reference mirroring utq1_row_exp + MMA/MPS + utq1_h16_epilogue."""
    row_exp, a16 = utq1_row_exp_cpu(x_u16, su_u16, x_bf16=x_bf16, scale_bf16=scale_bf16)
    w_f16 = utq1_decode_cpu(trellis_i16, k2)  # [K, N]
    c32 = (a16.astype(np.float32).astype(np.float64) @ w_f16.astype(np.float32).astype(np.float64)).astype(np.float32)
    sv_f32 = u16_to_f32_array(sv_u16, scale_bf16)
    m, n = c32.shape

    if out_fmt == OUT_F32:
        out = np.empty((m, n), dtype=np.float32)
        for r in range(m):
            e = int(row_exp[r])
            for c in range(n):
                bits = utq1_h16_elem(float(c32[r, c]), float(sv_f32[c]), e, 8, 23, 127)
                v = u32_to_f32(bits)
                if bias is not None:
                    v = float(np.float32(v) + np.float32(bias[c]))
                out[r, c] = v
        return out

    bf = out_fmt == OUT_BF16
    eb, p_bits, exp_bias = (8, 7, 127) if bf else (5, 10, 15)
    out_u16 = np.empty((m, n), dtype=np.uint16)
    b_u16 = np.asarray(bias, dtype=np.uint16) if bias is not None else None
    for r in range(m):
        e = int(row_exp[r])
        for c in range(n):
            v = utq1_h16_elem(float(c32[r, c]), float(sv_f32[c]), e, eb, p_bits, exp_bias)
            if b_u16 is not None:
                vf = bf16_bits_to_f32(v) if bf else f16_bits_to_f32(v)
                bf_val = bf16_bits_to_f32(int(b_u16[c])) if bf else f16_bits_to_f32(int(b_u16[c]))
                s = float(np.float32(vf) + np.float32(bf_val))
                v = f32_to_bf16_u16(s) if bf else f32_to_f16_u16(s)
            out_u16[r, c] = v
    return out_u16


def utq1_moe_is_h16(m: int, topk: int, num_experts: int) -> bool:
    """Frozen UTQ1 MoE compute-mode predicate (utq_plan.h:57-59): M > 8 and M * topk > 4 * E."""
    return m > 8 and (m * topk) > (4 * num_experts)


def _utq1_flt_bits(a: int, b: int) -> bool:
    ka = -(a & 0x7FFFFFFF) if (a >> 31) else a
    kb = -(b & 0x7FFFFFFF) if (b >> 31) else b
    return ka < kb


def _utq1_moe_exp_scalar(t: float) -> float:
    tf = np.float32(t)
    if _utq1_flt_bits(0x42B17217, f32_to_u32(float(tf))):
        return float("inf")
    k_log2e = np.float32(1.44269502162933349609375)
    k_ln2_hi = np.float32(0.693359375)
    k_ln2_lo = np.float32(-2.12194440e-4)
    k_shifter = np.float32(12582912.0)
    kf = np.float32(np.float32(tf * k_log2e) + k_shifter)
    n = int(f32_to_u32(float(kf))) - int(f32_to_u32(float(k_shifter)))
    nf = np.float32(kf - k_shifter)
    r = np.float32(np.float32(tf - np.float32(nf * k_ln2_hi)) - np.float32(nf * k_ln2_lo))
    p = np.float32(1.98412701e-4)
    for c in (1.38888892e-3, 8.33333377e-3, 4.16666679e-2, 1.66666672e-1, 0.5, 1.0, 1.0):
        p = np.float32(np.float32(p * r) + np.float32(c))
    n1 = n >> 1
    n2 = n - n1
    return float(np.float32(np.float32(p * np.float32(utq1_pow2_f32(n1))) * np.float32(utq1_pow2_f32(n2))))


def _utq1_moe_silu_scalar(g: float) -> float:
    gf = np.float32(g)
    ug = f32_to_u32(float(gf))
    if not _utq1_flt_bits(ug, 0x41851592):
        return float(gf)
    if (ug & 0x7F800000) == 0:
        return float(np.float32(gf * np.float32(0.5)))
    denom = np.float32(np.float32(1.0) + np.float32(_utq1_moe_exp_scalar(float(-gf))))
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.float32(gf / denom))


def _moe_act_f32(gv: np.ndarray, uv: np.ndarray, act_kind: int, clamp_limit: float) -> np.ndarray:
    gv = gv.astype(np.float32)
    uv = uv.astype(np.float32)
    if act_kind == ACT_RELU2:
        return np.where(np.isnan(gv), gv, np.where(gv > 0.0, gv * gv, np.float32(0.0))).astype(np.float32)
    if act_kind == ACT_GELU_TANH:
        # Match CUDA/ROCm left-to-right association: gv + (((0.044715f * gv) * gv) * gv)
        c3 = (((np.float32(0.044715) * gv).astype(np.float32) * gv).astype(np.float32) * gv).astype(np.float32)
        t = np.tanh((np.float32(0.7978845608028654) * (gv + c3).astype(np.float32)).astype(np.float32)).astype(np.float32)
        return (((np.float32(0.5) * gv).astype(np.float32) * (np.float32(1.0) + t).astype(np.float32)).astype(np.float32) * uv).astype(np.float32)
    # Exact Cody-Waite SwiGLU matching pqx_moe_bf16_swiglu.cuh:376-416
    flat_g = gv.reshape(-1)
    flat_u = uv.reshape(-1)
    lim_u32 = f32_to_u32(float(np.float32(clamp_limit)))
    do_clamp = (lim_u32 & 0x7FFFFFFF) != 0
    lim = np.float32(clamp_limit)
    out = np.empty_like(flat_g)
    for idx in range(flat_g.size):
        g_val = float(flat_g[idx])
        u_val = float(flat_u[idx])
        if do_clamp:
            if not math.isnan(g_val) and g_val > float(lim):
                g_val = float(lim)
            if not math.isnan(u_val):
                if u_val < float(-lim):
                    u_val = float(-lim)
                elif u_val > float(lim):
                    u_val = float(lim)
        s_val = g_val if math.isnan(g_val) else _utq1_moe_silu_scalar(g_val)
        v_val = float(np.float32(np.float32(s_val) * np.float32(u_val)))
        out[idx] = u32_to_f32(0x7FC00000) if math.isnan(v_val) else np.float32(v_val)
    return out.reshape(gv.shape)


def _moe_role_h16_row(x_row_f32: np.ndarray, w_f16: np.ndarray, su_f32: np.ndarray, sv_f32: np.ndarray) -> np.ndarray:
    """Single-row exact Mode H16 projection matching utq1_moe_prefill_role_mma."""
    q = (x_row_f32 * su_f32).astype(np.float32)
    u = q.view(np.uint32) & np.uint32(0x7FFFFFFF)
    bad = bool(np.any(u >= np.uint32(0x7F800000)))
    amax = int(np.max(u)) if u.size else 0
    row_e = 0 if (bad or amax == 0) else (utq1_floor_log2_u32(amax) - 13)
    a16 = np.empty(q.shape[0], dtype=np.float16)
    a16_u16 = a16.view(np.uint16)
    for kk in range(q.shape[0]):
        uq = int(q[kk].view(np.uint32))
        aq = uq & 0x7FFFFFFF
        if aq == 0 or aq >= 0x7F800000:
            a16_u16[kk] = f32_to_f16_u16(float(q[kk]))
        else:
            a16_u16[kk] = utq1_h16_exact_finite(uq, 0x3F800000, -row_e, 5, 10, 15)
    c32 = (a16.astype(np.float32).astype(np.float64) @ w_f16.astype(np.float32).astype(np.float64)).astype(np.float32)
    out = np.empty(c32.shape[0], dtype=np.float32)
    for cc in range(c32.shape[0]):
        out[cc] = u32_to_f32(utq1_h16_elem(float(c32[cc]), float(sv_f32[cc]), row_e, 8, 23, 127))
    return out


def utq1_moe_cpu(
    experts: Sequence[dict],
    x_u16: np.ndarray,
    topk_ids: np.ndarray,
    topk_weights: np.ndarray,
    *,
    x_bf16: bool = False,
    w_fmt: int = 2,
    act_kind: int = ACT_SILU,
    clamp_limit: float = 0.0,
) -> np.ndarray:
    """Bit-accurate CPU reference for UTQ1 MoE with per-expert mixed k2 & split gate/up k2.

    Automatically follows the frozen Mode F32 vs Mode H16 rule:
      M > 8 and M * topk > 4 * E -> Mode H16 (utq1_moe_prefill_role_mma)
      otherwise                  -> Mode F32 (utq1_moe_gemv_gu/down)
    """
    m, h = x_u16.shape
    topk = topk_ids.shape[1]
    num_experts = len(experts)
    if m == 0:
        return np.empty((0, h), dtype=np.uint16)
    x_f32 = u16_to_f32_array(x_u16, x_bf16)
    use_h16 = utq1_moe_is_h16(m, topk, num_experts)

    if w_fmt == 2:
        w_f32 = np.asarray(topk_weights, dtype=np.float32)
    else:
        w_f32 = u16_to_f32_array(np.asarray(topk_weights, dtype=np.uint16), is_bf16=(w_fmt == 1))

    # Pre-decode experts
    dec_experts = []
    for exp in experts:
        entry = {}
        for role in ("gate", "up", "down"):
            if role in exp and exp[role] is not None:
                r = exp[role]
                entry[role] = (
                    utq1_decode_cpu(r["trellis"], r["k2"]),
                    u16_to_f32_array(r["su"], bool(r.get("scale_bf16", False))),
                    u16_to_f32_array(r["sv"], bool(r.get("scale_bf16", False))),
                )
        dec_experts.append(entry)

    out_f32 = np.zeros((m, h), dtype=np.float32)
    for t in range(m):
        acc = np.zeros((h,), dtype=np.float32)
        for k_idx in range(topk):
            eid = int(topk_ids[t, k_idx])
            w_val = float(w_f32[t, k_idx])
            if eid < 0 or eid >= num_experts or w_val == 0.0:
                continue
            exp = dec_experts[eid]
            wg, sug, svg = exp["gate"]
            if use_h16:
                yg = _moe_role_h16_row(x_f32[t], wg, sug, svg)
            else:
                qg = (x_f32[t] * sug).astype(np.float32)
                yg = (_f32_matmul_exact(qg[None, :], wg.astype(np.float32))[0] * svg).astype(np.float32)
            if "up" in exp:
                wu, suu, svu = exp["up"]
                if use_h16:
                    yu = _moe_role_h16_row(x_f32[t], wu, suu, svu)
                else:
                    qu = (x_f32[t] * suu).astype(np.float32)
                    yu = (_f32_matmul_exact(qu[None, :], wu.astype(np.float32))[0] * svu).astype(np.float32)
            else:
                yu = np.ones_like(yg)
            act = _moe_act_f32(yg, yu, act_kind, clamp_limit)
            wd, sud, svd = exp["down"]
            if use_h16:
                yd = _moe_role_h16_row(act, wd, sud, svd)
            else:
                qd = (act * sud).astype(np.float32)
                yd = (_f32_matmul_exact(qd[None, :], wd.astype(np.float32))[0] * svd).astype(np.float32)
            prod = (np.float32(w_val) * yd).astype(np.float32)
            acc = (acc + prod).astype(np.float32)
        out_f32[t] = acc

    return f32_array_to_bf16_u16(out_f32) if x_bf16 else f32_array_to_f16_u16(out_f32)
