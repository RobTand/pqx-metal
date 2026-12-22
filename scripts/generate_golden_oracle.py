# SPDX-License-Identifier: MIT
"""Generate compact precomputed golden UTQ1 oracle vectors (oracle_golden.npz & oracle_golden.bin).

Runs on CPU using the canonical bit-exact UTQ1 reference so Apple Silicon machines
can verify hardware Metal kernels (both standalone xcrun metal CLI and MLX)
directly against the canonical golden oracle across all 12 rates (2.0..8.0 bpw) + MoE
(Mode F32 decode & Mode H16 prefill, SiLU+clamp / GELU-tanh / ReLU2).
"""

from __future__ import annotations

import hashlib
import struct
import sys
from pathlib import Path

import numpy as np

# Ensure pqx_metal package is importable when run as a script
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pqx_metal.reference import (
    ACT_GELU_TANH,
    ACT_RELU2,
    ACT_SILU,
    CANONICAL_BOOK_1021_SHA256,
    OUT_BF16,
    OUT_F16,
    OUT_F32,
    f32_array_to_bf16_u16,
    f32_array_to_f16_u16,
    utq1_codeword_book_sha256,
    utq1_codeword_sweep_65536,
    utq1_decode_cpu,
    utq1_gemv_cpu,
    utq1_moe_cpu,
    utq1_prefill_h16_cpu,
    utq1_row_exp_cpu,
)


def _rand_16(rng: np.random.Generator, shape: tuple[int, ...], is_bf16: bool, scale: float = 0.5) -> np.ndarray:
    vals = (rng.standard_normal(shape) * scale).astype(np.float32)
    return f32_array_to_bf16_u16(vals) if is_bf16 else f32_array_to_f16_u16(vals)


def _rand_scale(rng: np.random.Generator, n: int, is_bf16: bool) -> np.ndarray:
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(n,))
    mags = rng.uniform(0.25, 2.0, size=(n,)).astype(np.float32)
    vals = signs * mags
    return f32_array_to_bf16_u16(vals) if is_bf16 else f32_array_to_f16_u16(vals)


def build_golden_oracle(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    book_sha = utq1_codeword_book_sha256()
    if book_sha != CANONICAL_BOOK_1021_SHA256:
        raise RuntimeError(f"Canonical 1,021-entry SHA-256 mismatch: {book_sha} != {CANONICAL_BOOK_1021_SHA256}")

    sweep = utq1_codeword_sweep_65536().view("<u2")
    sweep_sha = hashlib.sha256(sweep.tobytes()).hexdigest()

    rng = np.random.default_rng(20261221)

    # 12 comprehensive test cases covering ALL 12 UTQ1 rates (2.0..8.0 bpw),
    # odd N (48, 80, 112), non-128 K (48, 80), F16/BF16 scales & inputs, F16/BF16/F32 outputs,
    # bias on/off, GEMV M in {1, 2, 3, 4, 5, 6, 8}, Prefill M in {17, 19, 32, 33, 35}.
    # Tuple: (k2, m_gemv, m_prefill, k, n, x_bf16, scale_bf16, out_fmt, has_bias)
    specs = [
        (4,  1, 17,  64,  64, 0, 0, OUT_F16,  0),  # 2.0 bpw F16
        (5,  2, 32,  64,  48, 0, 0, OUT_F16,  1),  # 2.5 bpw (0xAAAA), odd N=48, with bias
        (6,  3, 35,  80,  80, 1, 1, OUT_BF16, 1),  # 3.0 bpw BF16 input/scale/out + non-128 K=80
        (7,  4, 17, 128,  64, 0, 1, OUT_F16,  0),  # 3.5 bpw (0xAAAA), mixed F16 x / BF16 scale
        (8,  1, 32, 128, 128, 0, 0, OUT_F16,  1),  # 4.0 bpw standard Qwen3 rate
        (9,  5, 33,  64, 112, 1, 0, OUT_BF16, 0),  # 4.5 bpw (0xAAAA), odd N=112, r8 GEMV (m=5)
        (10, 8, 32,  64,  64, 0, 0, OUT_F32,  1),  # 5.0 bpw F32 output + F32 bias, r8 GEMV (m=8)
        (11, 2, 19,  48,  48, 1, 1, OUT_BF16, 1),  # 5.5 bpw (0xAAAA), K=48, N=48 (Qwen3.8 in_proj_a/b shape!)
        (12, 3, 32, 128,  64, 0, 0, OUT_F16,  0),  # 6.0 bpw
        (13, 4, 35,  64,  80, 0, 1, OUT_F32,  0),  # 6.5 bpw (0xAAAA), BF16 scale -> F32 out
        (14, 1, 17,  64,  64, 1, 1, OUT_BF16, 0),  # 7.0 bpw BF16
        (16, 6, 32,  64,  96, 0, 0, OUT_F16,  1),  # 8.0 bpw (max rate)
    ]

    npz_dict: dict[str, np.ndarray] = {
        "codeword_sweep_65536_u16": sweep,
        "num_cases": np.array([len(specs)], dtype=np.int32),
    }

    bin_chunks: list[bytes] = [
        b"PQXMOR01",
        sweep_sha.encode("ascii"),
        struct.pack("<I", len(specs)),
    ]

    for ci, (k2, m_g, m_p, k, n, x_bf16, scale_bf16, out_fmt, has_bias) in enumerate(specs):
        tr = rng.integers(-32768, 32768, size=(k // 16, n // 16, 8 * k2), dtype=np.int16)
        su = _rand_scale(rng, k, bool(scale_bf16))
        sv = _rand_scale(rng, n, bool(scale_bf16))
        x_g = _rand_16(rng, (m_g, k), bool(x_bf16))
        x_p = _rand_16(rng, (m_p, k), bool(x_bf16))

        bias = None
        if has_bias:
            if out_fmt == OUT_F32:
                bias = (rng.standard_normal((n,)) * 0.25).astype(np.float32)
            else:
                bias = _rand_16(rng, (n,), out_fmt == OUT_BF16, scale=0.25)

        exp_dec = utq1_decode_cpu(tr, k2).view("<u2")
        exp_row_exp, exp_a16 = utq1_row_exp_cpu(
            x_p, su, x_bf16=bool(x_bf16), scale_bf16=bool(scale_bf16)
        )
        exp_g = utq1_gemv_cpu(
            tr, su, sv, x_g, k2,
            x_bf16=bool(x_bf16), scale_bf16=bool(scale_bf16), out_fmt=out_fmt, bias=bias,
        )
        exp_p = utq1_prefill_h16_cpu(
            tr, su, sv, x_p, k2,
            x_bf16=bool(x_bf16), scale_bf16=bool(scale_bf16), out_fmt=out_fmt, bias=bias,
        )

        pfx = f"case_{ci}_"
        npz_dict[pfx + "meta"] = np.array([k2, m_g, m_p, k, n, x_bf16, scale_bf16, out_fmt, has_bias], dtype=np.int32)
        npz_dict[pfx + "trellis"] = tr
        npz_dict[pfx + "su"] = su
        npz_dict[pfx + "sv"] = sv
        npz_dict[pfx + "x_gemv"] = x_g
        npz_dict[pfx + "x_prefill"] = x_p
        npz_dict[pfx + "exp_decode"] = exp_dec
        npz_dict[pfx + "exp_row_exp"] = exp_row_exp
        npz_dict[pfx + "exp_a16"] = exp_a16.view("<u2")
        npz_dict[pfx + "exp_gemv"] = exp_g
        npz_dict[pfx + "exp_prefill"] = exp_p
        if has_bias:
            npz_dict[pfx + "bias"] = bias

        bin_chunks.append(struct.pack("<9i", k2, m_g, m_p, k, n, x_bf16, scale_bf16, out_fmt, has_bias))
        bin_chunks.append(np.ascontiguousarray(tr).view("<u4").tobytes())
        bin_chunks.append(np.ascontiguousarray(su, dtype="<u2").tobytes())
        bin_chunks.append(np.ascontiguousarray(sv, dtype="<u2").tobytes())
        if has_bias:
            bin_chunks.append(np.ascontiguousarray(bias).tobytes())
        bin_chunks.append(np.ascontiguousarray(x_g, dtype="<u2").tobytes())
        bin_chunks.append(np.ascontiguousarray(x_p, dtype="<u2").tobytes())
        bin_chunks.append(np.ascontiguousarray(exp_dec, dtype="<u2").tobytes())
        bin_chunks.append(np.ascontiguousarray(exp_g).tobytes())
        bin_chunks.append(np.ascontiguousarray(exp_p).tobytes())

    # MoE golden vectors: 4 experts, mixed k2 & split gate/up k2, mixed F16/BF16 scales.
    moe_h, moe_i, moe_m_dec, moe_m_pre, moe_topk = 64, 48, 3, 18, 2
    moe_rates = [
        (4, 5, 8, False),    # expert 0: gate=2.0, up=2.5 (split!), down=4.0, F16 scales
        (7, 9, 6, True),     # expert 1: gate=3.5, up=4.5 (split!), down=3.0, BF16 scales
        (11, 12, 10, False), # expert 2: gate=5.5, up=6.0, down=5.0, F16 scales
        (13, 14, 16, True),  # expert 3: gate=6.5, up=7.0, down=8.0, BF16 scales
    ]
    moe_experts = []
    moe_experts_relu2 = []
    npz_dict["moe_num_experts"] = np.array([len(moe_rates)], dtype=np.int32)
    for ei, (kg, ku, kd, sbf) in enumerate(moe_rates):
        exp = {}
        for rname, kp, np_dim, rk2 in (("gate", moe_h, moe_i, kg), ("up", moe_h, moe_i, ku), ("down", moe_i, moe_h, kd)):
            tr = rng.integers(-32768, 32768, size=(kp // 16, np_dim // 16, 8 * rk2), dtype=np.int16)
            su = _rand_scale(rng, kp, sbf)
            sv = _rand_scale(rng, np_dim, sbf)
            exp[rname] = {"trellis": tr, "su": su, "sv": sv, "k2": rk2, "scale_bf16": sbf}
            kpfx = f"moe_e{ei}_{rname}_"
            npz_dict[kpfx + "trellis"] = tr
            npz_dict[kpfx + "su"] = su
            npz_dict[kpfx + "sv"] = sv
            npz_dict[kpfx + "k2"] = np.array([rk2], dtype=np.int32)
            npz_dict[kpfx + "scale_bf16"] = np.array([int(sbf)], dtype=np.int32)
        moe_experts.append(exp)
        moe_experts_relu2.append({"gate": exp["gate"], "down": exp["down"]})

    # 1) Mode F32 Decode MoE (M=3, topk=2, E=4 -> M <= 8)
    moe_x = _rand_16(rng, (moe_m_dec, moe_h), False, scale=0.35)
    moe_ids = np.array([[0, 3], [1, -1], [2, 1]], dtype=np.int32)  # includes invalid -1 slot
    moe_w = np.array([[0.6, 0.4], [1.0, 0.0], [0.25, 0.75]], dtype=np.float32)  # includes 0.0 weight
    moe_exp_out = utq1_moe_cpu(moe_experts, moe_x, moe_ids, moe_w, x_bf16=False, w_fmt=2, act_kind=ACT_SILU, clamp_limit=7.0)
    moe_exp_gelu = utq1_moe_cpu(moe_experts, moe_x, moe_ids, moe_w, x_bf16=False, w_fmt=2, act_kind=ACT_GELU_TANH, clamp_limit=0.0)
    moe_exp_relu2 = utq1_moe_cpu(moe_experts_relu2, moe_x, moe_ids, moe_w, x_bf16=False, w_fmt=2, act_kind=ACT_RELU2, clamp_limit=0.0)
    npz_dict["moe_x"] = moe_x
    npz_dict["moe_ids"] = moe_ids
    npz_dict["moe_weights"] = moe_w
    npz_dict["moe_exp_out"] = moe_exp_out
    npz_dict["moe_exp_gelu"] = moe_exp_gelu
    npz_dict["moe_exp_relu2"] = moe_exp_relu2

    # 2) Mode H16 Prefill MoE (M=18, topk=2, E=4 -> M > 8 and 36 > 16!)
    moe_pre_x = _rand_16(rng, (moe_m_pre, moe_h), False, scale=0.35)
    moe_pre_ids = rng.integers(0, len(moe_rates), size=(moe_m_pre, moe_topk), dtype=np.int32)
    moe_pre_ids[0, 1] = -1  # inactive slot
    moe_pre_ids[7, 0] = 99  # out-of-range slot
    moe_pre_w = rng.uniform(0.1, 0.9, size=(moe_m_pre, moe_topk)).astype(np.float32)
    moe_pre_w[3, 1] = 0.0
    moe_pre_exp_silu = utq1_moe_cpu(
        moe_experts, moe_pre_x, moe_pre_ids, moe_pre_w, x_bf16=False, w_fmt=2, act_kind=ACT_SILU, clamp_limit=7.0
    )
    moe_pre_exp_gelu = utq1_moe_cpu(
        moe_experts, moe_pre_x, moe_pre_ids, moe_pre_w, x_bf16=False, w_fmt=2, act_kind=ACT_GELU_TANH, clamp_limit=0.0
    )
    moe_pre_exp_relu2 = utq1_moe_cpu(
        moe_experts_relu2, moe_pre_x, moe_pre_ids, moe_pre_w, x_bf16=False, w_fmt=2, act_kind=ACT_RELU2, clamp_limit=0.0
    )
    npz_dict["moe_pre_x"] = moe_pre_x
    npz_dict["moe_pre_ids"] = moe_pre_ids
    npz_dict["moe_pre_weights"] = moe_pre_w
    npz_dict["moe_pre_exp_silu"] = moe_pre_exp_silu
    npz_dict["moe_pre_exp_gelu"] = moe_pre_exp_gelu
    npz_dict["moe_pre_exp_relu2"] = moe_pre_exp_relu2

    # 3) Adversarial FP32 subnormal-flush golden vectors
    # 8 dense + 4 MoE cases covering uniform subnormal q, mixed-magnitude cancellation,
    # exact 2^-149 rounding boundary, mixed DAZ BF16 x + bias, cross-split normal-normal->subnormal
    # cancellation + bias, GELU tiny-gate/huge-up, SiLU lowest-normal-bin, and
    # subnormal FP32 routing weights.
    subnorm_cases = []

    def _add_uniform_subnorm(
        sname: str, k2: int, m_g: int, m_p: int, k: int, n: int,
        x_bf16: int, scale_bf16: int, out_fmt: int, xv: float, suv: float, svv: float,
    ) -> None:
        tr = rng.integers(-32768, 32768, size=(k // 16, n // 16, 8 * k2), dtype=np.int16)
        su_f = np.full((k,), suv, dtype=np.float32)
        sv_f = np.full((n,), svv, dtype=np.float32)
        xg_f = np.full((m_g, k), xv, dtype=np.float32)
        xp_f = np.full((m_p, k), xv, dtype=np.float32)
        su = f32_array_to_bf16_u16(su_f) if scale_bf16 else f32_array_to_f16_u16(su_f)
        sv = f32_array_to_bf16_u16(sv_f) if scale_bf16 else f32_array_to_f16_u16(sv_f)
        x_g = f32_array_to_bf16_u16(xg_f) if x_bf16 else f32_array_to_f16_u16(xg_f)
        x_p = f32_array_to_bf16_u16(xp_f) if x_bf16 else f32_array_to_f16_u16(xp_f)
        subnorm_cases.append((sname, k2, m_g, m_p, k, n, x_bf16, scale_bf16, out_fmt, tr, su, sv, x_g, x_p, None, 0, 1))

    # Cases 0..3: uniform subnormal cases
    _add_uniform_subnorm("bf16_x_bf16_s_2m130", 8, 2, 17, 64, 64, 1, 1, OUT_F32,  2.0**-20,  2.0**-110, 2.0**110)
    _add_uniform_subnorm("fp16_x_bf16_s_2m130", 9, 1, 17, 64, 48, 0, 1, OUT_F32,  2.0**-20,  2.0**-110, 2.0**110)
    _add_uniform_subnorm("bf16_x_fp16_s_2m134", 8, 1, 17, 64, 64, 1, 0, OUT_F32,  2.0**-120, 2.0**-14,  2.0**14)
    _add_uniform_subnorm("bf16_daz_subnorm_x",  5, 2, 17, 64, 64, 1, 1, OUT_BF16, 2.0**-130, 2.0**120,  1.0)

    # Case 4: mixed-magnitude cancellation (+1.0, -1.0, 2^-130) on zero trellis (C(0) = -1.5068359375)
    # Mode F32 exact output = +/-C(0)*2^-20 (0-bit exact required); Mode H16 legitimately flushes 2^-130 vs 1.0 -> 0.0.
    tr_p11 = np.zeros((64 // 16, 64 // 16, 8 * 8), dtype=np.int16)
    su_p11 = np.ones((64,), dtype=np.float32)
    su_p11[16] = np.float32(2.0**-110)
    su_p11[32] = np.float32(2.0**-110)
    sv_p11 = np.full((64,), 2.0**110, dtype=np.float32)
    xg_p11 = np.zeros((2, 64), dtype=np.float32)
    xg_p11[0, 0], xg_p11[0, 1], xg_p11[0, 16] = 1.0, -1.0, np.float32(2.0**-20)
    xg_p11[1, 0], xg_p11[1, 1], xg_p11[1, 32] = 2.0, -2.0, np.float32(-(2.0**-20))
    xp_p11 = np.tile(xg_p11[0:1, :], (17, 1))
    subnorm_cases.append((
        "p11_mixed_mag_cancel", 8, 2, 17, 64, 64, 1, 1, OUT_F32,
        tr_p11, f32_array_to_bf16_u16(su_p11), f32_array_to_bf16_u16(sv_p11),
        f32_array_to_bf16_u16(xg_p11), f32_array_to_bf16_u16(xp_p11), None, 1, 0,
    ))

    # Case 5: exact 2^-149 subnormal rounding boundary on zero trellis
    # Mode F32 exact output = RN32(C(0)*2^-149)*2^120 = -2^-28 (0-bit exact required); Mode H16 = C(0)*2^-29 (nonzero).
    tr_p12 = np.zeros((64 // 16, 64 // 16, 8 * 8), dtype=np.int16)
    su_p12 = np.ones((64,), dtype=np.float32)
    su_p12[0] = np.float32(2.0**-110)
    sv_p12 = np.full((64,), 2.0**120, dtype=np.float32)
    xg_p12 = np.zeros((1, 64), dtype=np.float32)
    xg_p12[0, 0] = np.float32(2.0**-39)
    xp_p12 = np.tile(xg_p12, (17, 1))
    subnorm_cases.append((
        "p12_exact_2m149_round", 8, 1, 17, 64, 64, 1, 1, OUT_F32,
        tr_p12, f32_array_to_bf16_u16(su_p12), f32_array_to_bf16_u16(sv_p12),
        f32_array_to_bf16_u16(xg_p12), f32_array_to_bf16_u16(xp_p12), None, 1, 1,
    ))

    # Case 6: mixed DAZ BF16 subnormal x (k<32) + FTZ product x*su (k>=32) + odd N=48 + nonzero F32 bias
    tr_c6 = rng.integers(-32768, 32768, size=(64 // 16, 48 // 16, 8 * 9), dtype=np.int16)
    su_c6 = np.concatenate([np.full((32,), 1.0, dtype=np.float32), np.full((32,), 2.0**-110, dtype=np.float32)])
    sv_c6 = np.full((48,), 2.0**110, dtype=np.float32)
    xg_c6 = np.concatenate(
        [np.full((2, 32), 2.0**-130, dtype=np.float32), np.full((2, 32), 2.0**-20, dtype=np.float32)],
        axis=1,
    )
    xp_c6 = np.tile(xg_c6[0:1, :], (17, 1))
    bias_c6 = (rng.uniform(0.5, 1.5, size=(48,)).astype(np.float32) * np.float32(2.0**-17)).astype(np.float32)
    subnorm_cases.append((
        "mixed_daz_ftz_oddn_bias", 9, 2, 17, 64, 48, 1, 1, OUT_F32,
        tr_c6, f32_array_to_bf16_u16(su_c6), f32_array_to_bf16_u16(sv_c6),
        f32_array_to_bf16_u16(xg_c6), f32_array_to_bf16_u16(xp_c6), bias_c6, 0, 1,
    ))

    # Case 7: cross-split normal-minus-normal -> subnormal cancellation + bias (tests split-K reduce utq1_fadd_ieee!)
    # Split 0 (kt=0): +(1+2^-7)*2^-120 * C(0); Split 1 (kt=2): -1.0*2^-120 * C(0); sum = C(0)*2^-127 (subnormal!)
    tr_c7 = np.zeros((64 // 16, 64 // 16, 8 * 8), dtype=np.int16)
    su_c7 = np.ones((64,), dtype=np.float32)
    sv_c7 = np.full((64,), 2.0**110, dtype=np.float32)
    xg_c7 = np.zeros((2, 64), dtype=np.float32)
    xg_c7[:, 0] = np.float32((1.0 + 2.0**-7) * (2.0**-120))
    xg_c7[:, 32] = np.float32(-(2.0**-120))
    xp_c7 = np.tile(xg_c7[0:1, :], (17, 1))
    bias_c7 = np.full((64,), 2.0**-18, dtype=np.float32)
    subnorm_cases.append((
        "splitk_cross_cancel_bias", 8, 2, 17, 64, 64, 1, 1, OUT_F32,
        tr_c7, f32_array_to_bf16_u16(su_c7), f32_array_to_bf16_u16(sv_c7),
        f32_array_to_bf16_u16(xg_c7), f32_array_to_bf16_u16(xp_c7), bias_c7, 1, 1,
    ))

    npz_dict["subnorm_num_cases"] = np.array([len(subnorm_cases)], dtype=np.int32)
    for si, (sname, k2, m_g, m_p, k, n, x_bf16, scale_bf16, out_fmt, tr, su, sv, x_g, x_p, bias, req_exact, chk_pre_nz) in enumerate(subnorm_cases):
        has_bias = 1 if bias is not None else 0
        exp_g = utq1_gemv_cpu(
            tr, su, sv, x_g, k2, x_bf16=bool(x_bf16), scale_bf16=bool(scale_bf16), out_fmt=out_fmt, bias=bias,
        )
        exp_p = utq1_prefill_h16_cpu(
            tr, su, sv, x_p, k2, x_bf16=bool(x_bf16), scale_bf16=bool(scale_bf16), out_fmt=out_fmt, bias=bias,
        )
        chk_g = exp_g if out_fmt == OUT_F32 else (exp_g.astype(np.uint32) << 16).view(np.float32)
        chk_p = exp_p if out_fmt == OUT_F32 else (exp_p.astype(np.uint32) << 16).view(np.float32)
        if not (np.all(np.isfinite(chk_g)) and np.all(chk_g != 0.0)):
            raise RuntimeError(f"Subnormal dense golden case {sname} produced zero/non-finite GEMV oracle output")
        if chk_pre_nz and not (np.all(np.isfinite(chk_p)) and np.all(chk_p != 0.0)):
            raise RuntimeError(f"Subnormal dense golden case {sname} produced zero/non-finite Prefill oracle output")
        spfx = f"subnorm_{si}_"
        npz_dict[spfx + "meta"] = np.array(
            [k2, m_g, m_p, k, n, x_bf16, scale_bf16, out_fmt, has_bias, req_exact, chk_pre_nz],
            dtype=np.int32,
        )
        npz_dict[spfx + "trellis"] = tr
        npz_dict[spfx + "su"] = su
        npz_dict[spfx + "sv"] = sv
        npz_dict[spfx + "x_gemv"] = x_g
        npz_dict[spfx + "x_prefill"] = x_p
        npz_dict[spfx + "exp_gemv"] = exp_g
        npz_dict[spfx + "exp_prefill"] = exp_p
        if bias is not None:
            npz_dict[spfx + "bias"] = bias

    # 4 Adversarial MoE subnormal cases (both Mode F32 decode M=2 and Mode H16 prefill M=10):
    #   Case 0: x=2^-20, su=2^-110, sv_gu=2^120, sv_down=2^110 (SiLU)
    #   Case 1: GELU-tanh lowest-normal-bin gate (~1.5*2^-126) * huge up (~1.5*2^120)
    #   Case 2: SiLU lowest-normal-bin gate (~1.5*2^-126) * huge up (~1.5*2^120)
    #   Case 3: subnormal FP32 routing weight w=2^-130 * large expert output (~2^125)
    sm_h, sm_i, sm_e = 64, 48, 2

    def _build_moe_subnorm_case(
        ci: int, act_kind: int, random_tr: bool,
        su_g: float, sv_g: float, su_u: float, sv_u: float, su_d: float, sv_d: float,
        x_dec_f32: np.ndarray, w_val: float,
    ) -> None:
        experts = []
        mpfx = f"subnorm_moe_c{ci}_"
        npz_dict[mpfx + "meta"] = np.array([sm_e, act_kind, sm_h, sm_i], dtype=np.int32)
        for ei in range(sm_e):
            exp = {}
            for rname, kp, np_dim, rk2, su_m, sv_m in (
                ("gate", sm_h, sm_i, 8, su_g, sv_g),
                ("up",   sm_h, sm_i, 9 if random_tr else 8, su_u, sv_u),
                ("down", sm_i, sm_h, 8, su_d, sv_d),
            ):
                tr = (
                    rng.integers(-32768, 32768, size=(kp // 16, np_dim // 16, 8 * rk2), dtype=np.int16)
                    if random_tr
                    else np.zeros((kp // 16, np_dim // 16, 8 * rk2), dtype=np.int16)
                )
                su = f32_array_to_bf16_u16(np.full((kp,), su_m, dtype=np.float32))
                sv = f32_array_to_bf16_u16(np.full((np_dim,), sv_m, dtype=np.float32))
                exp[rname] = {"trellis": tr, "su": su, "sv": sv, "k2": rk2, "scale_bf16": True}
                kpfx = f"{mpfx}e{ei}_{rname}_"
                npz_dict[kpfx + "trellis"] = tr
                npz_dict[kpfx + "su"] = su
                npz_dict[kpfx + "sv"] = sv
                npz_dict[kpfx + "k2"] = np.array([rk2], dtype=np.int32)
                npz_dict[kpfx + "scale_bf16"] = np.array([1], dtype=np.int32)
            experts.append(exp)
        x_dec = f32_array_to_bf16_u16(x_dec_f32)
        ids_dec = np.array([[0], [1]], dtype=np.int32)
        w_dec = np.full((2, 1), w_val, dtype=np.float32)
        exp_dec = utq1_moe_cpu(experts, x_dec, ids_dec, w_dec, x_bf16=True, w_fmt=2, act_kind=act_kind, clamp_limit=0.0)
        x_pre = f32_array_to_bf16_u16(np.tile(x_dec_f32[0:1, :], (10, 1)))
        ids_pre = np.array([[i % sm_e] for i in range(10)], dtype=np.int32)
        w_pre = np.full((10, 1), w_val, dtype=np.float32)
        exp_pre = utq1_moe_cpu(experts, x_pre, ids_pre, w_pre, x_bf16=True, w_fmt=2, act_kind=act_kind, clamp_limit=0.0)
        chk_dec = (exp_dec.astype(np.uint32) << 16).view(np.float32)
        chk_pre = (exp_pre.astype(np.uint32) << 16).view(np.float32)
        if not (np.all(np.isfinite(chk_dec)) and float(np.max(np.abs(chk_dec))) > 0.0):
            raise RuntimeError(f"Subnormal MoE case {ci} produced zero/non-finite decode oracle output")
        if not (np.all(np.isfinite(chk_pre)) and float(np.max(np.abs(chk_pre))) > 0.0):
            raise RuntimeError(f"Subnormal MoE case {ci} produced zero/non-finite prefill oracle output")
        npz_dict[mpfx + "x_dec"] = x_dec
        npz_dict[mpfx + "ids_dec"] = ids_dec
        npz_dict[mpfx + "w_dec"] = w_dec
        npz_dict[mpfx + "exp_dec"] = exp_dec
        npz_dict[mpfx + "x_pre"] = x_pre
        npz_dict[mpfx + "ids_pre"] = ids_pre
        npz_dict[mpfx + "w_pre"] = w_pre
        npz_dict[mpfx + "exp_pre"] = exp_pre

    x_one_hot = np.zeros((2, sm_h), dtype=np.float32)
    x_one_hot[:, 0] = 1.0
    npz_dict["subnorm_moe_num_cases"] = np.array([4], dtype=np.int32)
    _build_moe_subnorm_case(
        0, ACT_SILU, True,
        2.0**-110, 2.0**120, 2.0**-110, 2.0**120, 2.0**-110, 2.0**110,
        np.full((2, sm_h), 2.0**-20, dtype=np.float32), 1.0,
    )
    _build_moe_subnorm_case(
        1, ACT_GELU_TANH, False,
        2.0**-126, 1.0, 1.0, 2.0**120, 1.0, 1.0,
        x_one_hot, 1.0,
    )
    _build_moe_subnorm_case(
        2, ACT_SILU, False,
        2.0**-126, 1.0, 1.0, 2.0**120, 1.0, 1.0,
        x_one_hot, 1.0,
    )
    _build_moe_subnorm_case(
        3, ACT_SILU, False,
        1.0, 1.0, 1.0, 1.0, 1.0, 2.0**120,
        x_one_hot, 2.0**-130,
    )

    npz_path = out_dir / "oracle_golden.npz"
    bin_path = out_dir / "oracle_golden.bin"
    np.savez_compressed(npz_path, **npz_dict)
    bin_path.write_bytes(b"".join(bin_chunks))

    print(
        f"ORACLE_GOLDEN_WRITTEN book_sha256={book_sha} sweep_sha256={sweep_sha} "
        f"cases={len(specs)} subnorm_dense={len(subnorm_cases)} subnorm_moe=4 "
        f"npz_bytes={npz_path.stat().st_size} bin_bytes={bin_path.stat().st_size}"
    )


if __name__ == "__main__":
    build_golden_oracle(ROOT / "oracle_data")
