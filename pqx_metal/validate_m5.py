# SPDX-License-Identifier: MIT
"""Hardware Apple Silicon Metal validation & benchmark harness (MLX + standalone dylib + optional Qwen3 E2E).

Run on Apple Silicon macOS via ./run_m5_validation.sh (or python3 -m pqx_metal.validate_m5).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import json
import struct
import sys
import time
from pathlib import Path
from typing import Tuple

import numpy as np

from .reference import (
    ACT_GELU_TANH,
    ACT_RELU2,
    ACT_SILU,
    OUT_BF16,
    OUT_F16,
    OUT_F32,
    UTQ1_VALID_K2,
    f16_u16_to_f32,
    f32_array_to_f16_u16,
    u16_to_f32_array,
    utq1_h16_elem,
)


def _u16_or_f32_to_f32(arr: np.ndarray, out_fmt: int) -> np.ndarray:
    if out_fmt == OUT_F32:
        return arr.astype(np.float32)
    return u16_to_f32_array(arr.view(np.uint16), is_bf16=(out_fmt == OUT_BF16))


def _compare_finite(got: np.ndarray, exp: np.ndarray, out_fmt: int, tol: float) -> Tuple[bool, float]:
    gf = _u16_or_f32_to_f32(got, out_fmt)
    ef = _u16_or_f32_to_f32(exp, out_fmt)
    if gf.shape != ef.shape:
        return False, float("inf")
    if not (np.all(np.isfinite(gf)) and np.all(np.isfinite(ef))):
        return False, float("inf")
    d = float(np.max(np.abs(gf - ef))) if gf.size > 0 else 0.0
    return (np.isfinite(d) and d <= tol), d


def _compare_subnorm_elemwise(
    got: np.ndarray,
    exp: np.ndarray,
    out_fmt: int,
    rel_tol: float,
    *,
    require_exact_bits: bool = False,
    require_nonzero: bool = True,
) -> Tuple[bool, float, float]:
    """Strict elementwise comparison for subnormal-flush verification.

    Fails closed on:
      - empty or shape-mismatched outputs
      - any non-finite element
      - any unexpected nonzero->zero erasure (even a single flushed element!)
      - any elementwise relative error |got - exp| / |exp| > rel_tol
      - any nonzero got where exp == 0
      - any bit mismatch when require_exact_bits=True
    """
    gf = _u16_or_f32_to_f32(got, out_fmt).astype(np.float64)
    ef = _u16_or_f32_to_f32(exp, out_fmt).astype(np.float64)
    if gf.shape != ef.shape or gf.size == 0:
        return False, float("inf"), 0.0
    if not (np.all(np.isfinite(gf)) and np.all(np.isfinite(ef))):
        return False, float("inf"), 0.0
    gmax = float(np.max(np.abs(gf)))
    if require_exact_bits:
        got_bits = np.ascontiguousarray(got).view("<u4" if out_fmt == OUT_F32 else "<u2")
        exp_bits = np.ascontiguousarray(exp).view("<u4" if out_fmt == OUT_F32 else "<u2")
        if not np.array_equal(got_bits, exp_bits):
            nz = ef != 0.0
            rel = float(np.max(np.abs(gf[nz] - ef[nz]) / np.abs(ef[nz]))) if np.any(nz) else float(np.max(np.abs(gf - ef)))
            return False, rel, gmax
        return True, 0.0, gmax

    nz = ef != 0.0
    if require_nonzero and not np.any(nz):
        return False, 1.0, gmax
    if np.any(nz) and np.any(gf[nz] == 0.0):
        return False, 1.0, gmax
    z = ~nz
    if np.any(z) and np.any(gf[z] != 0.0):
        return False, float("inf"), gmax
    max_rel = float(np.max(np.abs(gf[nz] - ef[nz]) / np.abs(ef[nz]))) if np.any(nz) else 0.0
    return (np.isfinite(max_rel) and max_rel <= rel_tol), max_rel, gmax


def _build_h16_epilogue_edge_vectors():
    """Adversarial H16 epilogue inputs: subnormals, -0.0, +/-qNaN payloads, Inf*0, overflow, underflow."""
    c32 = np.array(
        [
            [
                struct.unpack("<f", struct.pack("<I", 0x00000001))[0],  # min FP32 subnormal
                -0.0,
                struct.unpack("<f", struct.pack("<I", 0x7FC01234))[0],  # +qNaN payload
                struct.unpack("<f", struct.pack("<I", 0xFFC55000))[0],  # -qNaN payload
                float("inf"),                                           # Inf * 0.0 -> NaN
                65000.0,                                                # overflow in F16
                1.5,                                                    # exact normal
                -1.0 / 1024.0,                                          # exact subnormal under e=-15
            ]
        ],
        dtype=np.float32,
    )
    sv_u16 = f32_array_to_f16_u16(np.array([1.0, 1.0, 1.0, 1.0, 0.0, 2.0, 1.25, 0.5], dtype=np.float32))
    row_exp = np.array([0], dtype=np.int32)
    return c32, sv_u16, row_exp


def verify_mlx_oracle(oracle_npz: Path) -> bool:
    import mlx.core as mx
    from .mlx_backend import (
        Utq1MoE,
        has_metal4_mpp_mlx,
        utq1_codeword_sweep_mlx,
        utq1_decode_tiles_mlx,
        utq1_dequant_nk_mlx,
        utq1_gemv_mlx,
        utq1_h16_epilogue_mlx,
        utq1_prefill_mlx,
        utq1_row_exp_mlx,
    )

    print(f"=== [Track 1: MLX Metal] Verifying against {oracle_npz.name} ===")
    mpp_avail = has_metal4_mpp_mlx()
    print(f"INFO [MLX Metal 4 MPP] available={mpp_avail}")
    data = np.load(oracle_npz, allow_pickle=False)

    # 1. Exact 65,536-state codeword sweep SHA-256
    got_sweep = np.array(utq1_codeword_sweep_mlx(), copy=False).view("<u2")
    exp_sweep = data["codeword_sweep_65536_u16"]
    diff_cw = int(np.sum(got_sweep != exp_sweep))
    if diff_cw != 0:
        print(f"FAIL [MLX codeword_sweep] {diff_cw} mismatched states out of 65536!")
        return False
    print("PASS [MLX codeword_sweep] 0-bit mismatch across all 65,536 states (canonical SHA-256 verified)")

    # 2. Direct isolated Mode H16 epilogue edge-case test (bit-exact across F16, BF16, F32)
    failures = 0
    edge_c32, edge_sv_u16, edge_re = _build_h16_epilogue_edge_vectors()
    edge_c32_mx = mx.array(edge_c32, dtype=mx.float32)
    edge_sv_mx = mx.array(edge_sv_u16, dtype=mx.uint16).view(mx.float16)
    edge_re_mx = mx.array(edge_re, dtype=mx.int32)
    for out_fmt, out_dt, eb, p_bits, exp_bias in (
        (OUT_F16, mx.float16, 5, 10, 15),
        (OUT_BF16, mx.bfloat16, 8, 7, 127),
        (OUT_F32, mx.float32, 8, 23, 127),
    ):
        got_ep = utq1_h16_epilogue_mlx(edge_c32_mx, edge_sv_mx, edge_re_mx, out_dtype=out_dt)
        got_bits = np.array(got_ep.view(mx.uint32 if out_fmt == OUT_F32 else mx.uint16), copy=False).reshape(-1)
        ep_mismatch = 0
        for col in range(edge_c32.shape[1]):
            exp_bits = utq1_h16_elem(
                float(edge_c32[0, col]),
                float(f16_u16_to_f32(edge_sv_u16[col : col + 1])[0]),
                int(edge_re[0]),
                eb,
                p_bits,
                exp_bias,
            )
            if int(got_bits[col]) != exp_bits:
                ep_mismatch += 1
        if ep_mismatch != 0:
            print(f"FAIL [MLX H16 epilogue edges fmt={out_fmt}] {ep_mismatch} bit mismatch(es)")
            failures += 1
        else:
            print(f"PASS [MLX H16 epilogue edges fmt={out_fmt}] 0-bit exact (subnormal/-0.0/NaN payloads/Inf*0/overflow)")

    # 3. All 12 rates (2.0..8.0 bpw) + exact row_exp/a16 + odd N + BF16 scales + bias + split-K + MMA + dequant_matmul
    num_cases = int(data["num_cases"][0])
    seen_k2 = set()
    for ci in range(num_cases):
        pfx = f"case_{ci}_"
        meta = data[pfx + "meta"]
        k2, m_g, m_p, k, n, x_bf16, scale_bf16, out_fmt, has_bias = [int(v) for v in meta]
        seen_k2.add(k2)

        tr_np = data[pfx + "trellis"]
        su_np = data[pfx + "su"]
        sv_np = data[pfx + "sv"]
        x_g_np = data[pfx + "x_gemv"]
        x_p_np = data[pfx + "x_prefill"]
        exp_dec = data[pfx + "exp_decode"]
        exp_row_exp = data[pfx + "exp_row_exp"]
        exp_a16 = data[pfx + "exp_a16"]
        exp_g = data[pfx + "exp_gemv"]
        exp_p = data[pfx + "exp_prefill"]

        tr_mx = mx.array(tr_np, dtype=mx.int16)
        su_mx = mx.array(su_np, dtype=mx.uint16).view(mx.bfloat16 if scale_bf16 else mx.float16)
        sv_mx = mx.array(sv_np, dtype=mx.uint16).view(mx.bfloat16 if scale_bf16 else mx.float16)
        x_g_mx = mx.array(x_g_np, dtype=mx.uint16).view(mx.bfloat16 if x_bf16 else mx.float16)
        x_p_mx = mx.array(x_p_np, dtype=mx.uint16).view(mx.bfloat16 if x_bf16 else mx.float16)
        out_dtype = mx.float32 if out_fmt == OUT_F32 else (mx.bfloat16 if out_fmt == OUT_BF16 else mx.float16)
        bias_mx = None
        if has_bias:
            b_np = data[pfx + "bias"]
            bias_mx = mx.array(b_np, dtype=mx.float32) if out_fmt == OUT_F32 else mx.array(b_np, dtype=mx.uint16).view(out_dtype)

        # Decode tiles (0-bit exact)
        tiles_mx = utq1_decode_tiles_mlx(tr_mx, k2)
        got_dec = np.array(tiles_mx.view(mx.uint16), copy=False).transpose(1, 0, 2).reshape(k, n)
        dec_err = int(np.sum(got_dec != exp_dec))

        # Dequant NK (0-bit exact, transposed [N, K])
        w_nk_mx = utq1_dequant_nk_mlx(tr_mx, k2)
        got_nk = np.array(w_nk_mx.view(mx.uint16), copy=False)
        nk_err = int(np.sum(got_nk != exp_dec.T))

        # Exact Mode H16 row_exp and a16 (0-bit exact)
        re_mx, a16_mx = utq1_row_exp_mlx(x_p_mx, su_mx)
        re_err = int(np.sum(np.array(re_mx, copy=False) != exp_row_exp))
        a16_err = int(np.sum(np.array(a16_mx.view(mx.uint16), copy=False) != exp_a16))

        # GEMV (ksplit=1 and ksplit=2)
        g1_mx = utq1_gemv_mlx(x_g_mx, tr_mx, su_mx, sv_mx, k2, bias=bias_mx, out_dtype=out_dtype, ksplit=1)
        g2_mx = utq1_gemv_mlx(x_g_mx, tr_mx, su_mx, sv_mx, k2, bias=bias_mx, out_dtype=out_dtype, ksplit=2)
        g1_np = np.array(g1_mx if out_fmt == OUT_F32 else g1_mx.view(mx.uint16), copy=False)
        g2_np = np.array(g2_mx if out_fmt == OUT_F32 else g2_mx.view(mx.uint16), copy=False)

        # Prefill MMA, dequant_matmul, and Metal 4 MPP (when available)
        pm_mx = utq1_prefill_mlx(x_p_mx, tr_mx, su_mx, sv_mx, k2, bias=bias_mx, out_dtype=out_dtype, mode="mma")
        pd_mx = utq1_prefill_mlx(x_p_mx, tr_mx, su_mx, sv_mx, k2, bias=bias_mx, out_dtype=out_dtype, mode="dequant_matmul")
        pm_np = np.array(pm_mx if out_fmt == OUT_F32 else pm_mx.view(mx.uint16), copy=False)
        pd_np = np.array(pd_mx if out_fmt == OUT_F32 else pd_mx.view(mx.uint16), copy=False)

        tol = 0.05 if out_fmt == OUT_BF16 else 0.01
        ok_g1, d_g1 = _compare_finite(g1_np, exp_g, out_fmt, tol)
        ok_g2, d_g2 = _compare_finite(g2_np, exp_g, out_fmt, tol)
        ok_pm, d_pm = _compare_finite(pm_np, exp_p, out_fmt, tol)
        ok_pd, d_pd = _compare_finite(pd_np, exp_p, out_fmt, tol)
        if mpp_avail:
            pp_mx = utq1_prefill_mlx(x_p_mx, tr_mx, su_mx, sv_mx, k2, bias=bias_mx, out_dtype=out_dtype, mode="mpp")
            pp_np = np.array(pp_mx if out_fmt == OUT_F32 else pp_mx.view(mx.uint16), copy=False)
            ok_pp, d_pp = _compare_finite(pp_np, exp_p, out_fmt, tol)
            mpp_str = f" mpp={d_pp:.3g}"
        else:
            ok_pp = True
            mpp_str = ""

        ok = dec_err == 0 and nk_err == 0 and re_err == 0 and a16_err == 0 and ok_g1 and ok_g2 and ok_pm and ok_pd and ok_pp
        print(
            f"{'PASS' if ok else 'FAIL'} [MLX case {ci:2d}] K={0.5*k2:3.1f} ({k}x{n} fmt={out_fmt} bf16_s={scale_bf16}) "
            f"dec={dec_err} nk={nk_err} re={re_err} a16={a16_err} gemv={d_g1:.3g} sk2={d_g2:.3g} mma={d_pm:.3g} dqmm={d_pd:.3g}{mpp_str}"
        )
        if not ok:
            failures += 1

    missing_rates = sorted(set(UTQ1_VALID_K2) - seen_k2)
    if missing_rates:
        print(f"FAIL [MLX coverage] Missing canonical UTQ1 rates (k2): {missing_rates}")
        failures += 1

    # 4. Mixed-rate + split-gate/up MoE verification (Mode F32 decode + Mode H16 prefill, SiLU/GELU/ReLU2 + int64 safety)
    moe_e = int(data["moe_num_experts"][0])
    moe_experts = []
    moe_experts_relu2 = []
    for ei in range(moe_e):
        exp_dict = {}
        for rname in ("gate", "up", "down"):
            kpfx = f"moe_e{ei}_{rname}_"
            sbf = bool(data[kpfx + "scale_bf16"][0])
            exp_dict[rname] = {
                "trellis": mx.array(data[kpfx + "trellis"], dtype=mx.int16),
                "su": mx.array(data[kpfx + "su"], dtype=mx.uint16).view(mx.bfloat16 if sbf else mx.float16),
                "sv": mx.array(data[kpfx + "sv"], dtype=mx.uint16).view(mx.bfloat16 if sbf else mx.float16),
                "k2": int(data[kpfx + "k2"][0]),
            }
        moe_experts.append(exp_dict)
        moe_experts_relu2.append({"gate": exp_dict["gate"], "down": exp_dict["down"]})

    moe_silu = Utq1MoE(moe_experts, act_kind=ACT_SILU, clamp_limit=7.0)
    moe_gelu = Utq1MoE(moe_experts, act_kind=ACT_GELU_TANH, clamp_limit=0.0)
    moe_relu2 = Utq1MoE(moe_experts_relu2, act_kind=ACT_RELU2, clamp_limit=0.0)

    moe_checks = [
        ("MoE F32 decode SiLU+clamp", moe_silu, data["moe_x"], data["moe_ids"], data["moe_weights"], data["moe_exp_out"]),
        ("MoE F32 decode GELU-tanh", moe_gelu, data["moe_x"], data["moe_ids"], data["moe_weights"], data["moe_exp_gelu"]),
        ("MoE F32 decode ReLU2", moe_relu2, data["moe_x"], data["moe_ids"], data["moe_weights"], data["moe_exp_relu2"]),
        ("MoE H16 prefill SiLU+clamp", moe_silu, data["moe_pre_x"], data["moe_pre_ids"], data["moe_pre_weights"], data["moe_pre_exp_silu"]),
        ("MoE H16 prefill GELU-tanh", moe_gelu, data["moe_pre_x"], data["moe_pre_ids"], data["moe_pre_weights"], data["moe_pre_exp_gelu"]),
        ("MoE H16 prefill ReLU2", moe_relu2, data["moe_pre_x"], data["moe_pre_ids"], data["moe_pre_weights"], data["moe_pre_exp_relu2"]),
    ]
    for label, mod, x_np, ids_np, w_np, exp_np in moe_checks:
        got_np = np.array(
            mod(
                mx.array(x_np, dtype=mx.uint16).view(mx.float16),
                mx.array(ids_np, dtype=mx.int32),
                mx.array(w_np, dtype=mx.float32),
            ).view(mx.uint16),
            copy=False,
        )
        ok_m, d_m = _compare_finite(got_np, exp_np, OUT_F16, 0.02)
        print(f"{'PASS' if ok_m else 'FAIL'} [MLX {label}] max_abs_diff={d_m:.4g}")
        if not ok_m:
            failures += 1

    # Verify int64 out-of-range expert ID (1 << 32) does NOT wrap to expert 0 (both F32 decode and H16 on-device routing!)
    bad_ids_i64 = mx.array([[1 << 32, -5]], dtype=mx.int64)
    w_one = mx.array([[1.0, 1.0]], dtype=mx.float32)
    x_one = mx.array(data["moe_x"][:1], dtype=mx.uint16).view(mx.float16)
    got_oob = np.array(moe_silu(x_one, bad_ids_i64, w_one).view(mx.uint16), copy=False)
    oob_ok = bool(np.all(got_oob == 0))
    print(f"{'PASS' if oob_ok else 'FAIL'} [MLX MoE int64 OOB expert ID (1<<32) decode] all_zero={oob_ok}")
    if not oob_ok:
        failures += 1

    m_pre = int(data["moe_pre_x"].shape[0])
    bad_ids_pre = mx.array([[1 << 32, -5]] * m_pre, dtype=mx.int64)
    w_pre_one = mx.ones((m_pre, 2), dtype=mx.float32)
    x_pre_mx = mx.array(data["moe_pre_x"], dtype=mx.uint16).view(mx.float16)
    got_oob_pre = np.array(moe_silu(x_pre_mx, bad_ids_pre, w_pre_one).view(mx.uint16), copy=False)
    oob_pre_ok = bool(np.all(got_oob_pre == 0))
    print(f"{'PASS' if oob_pre_ok else 'FAIL'} [MLX MoE H16 all-invalid on-device routing] all_zero={oob_pre_ok}")
    if not oob_pre_ok:
        failures += 1

    # 5. Adversarial FP32 subnormal-flush golden vectors (strict elementwise)
    if "subnorm_num_cases" not in data or int(data["subnorm_num_cases"][0]) != 8:
        got_n = int(data["subnorm_num_cases"][0]) if "subnorm_num_cases" in data else -1
        print(f"FAIL [MLX subnormal] expected 8 dense subnormal cases in oracle_golden.npz, got {got_n}")
        failures += 1
    else:
        n_sub = int(data["subnorm_num_cases"][0])
        for si in range(n_sub):
            spfx = f"subnorm_{si}_"
            meta_s = [int(v) for v in data[spfx + "meta"]]
            k2, m_g, m_p, k, n, x_bf16, scale_bf16, out_fmt, has_bias, req_exact, chk_pre_nz = meta_s
            tr_mx = mx.array(data[spfx + "trellis"], dtype=mx.int16)
            su_mx = mx.array(data[spfx + "su"], dtype=mx.uint16).view(mx.bfloat16 if scale_bf16 else mx.float16)
            sv_mx = mx.array(data[spfx + "sv"], dtype=mx.uint16).view(mx.bfloat16 if scale_bf16 else mx.float16)
            xg_mx = mx.array(data[spfx + "x_gemv"], dtype=mx.uint16).view(mx.bfloat16 if x_bf16 else mx.float16)
            xp_mx = mx.array(data[spfx + "x_prefill"], dtype=mx.uint16).view(mx.bfloat16 if x_bf16 else mx.float16)
            out_dt = mx.float32 if out_fmt == OUT_F32 else (mx.bfloat16 if out_fmt == OUT_BF16 else mx.float16)
            bias_mx = None
            if has_bias:
                b_np = data[spfx + "bias"]
                bias_mx = mx.array(b_np, dtype=mx.float32) if out_fmt == OUT_F32 else mx.array(b_np, dtype=mx.uint16).view(out_dt)

            g1_mx = utq1_gemv_mlx(xg_mx, tr_mx, su_mx, sv_mx, k2, bias=bias_mx, out_dtype=out_dt, ksplit=1)
            g2_mx = utq1_gemv_mlx(xg_mx, tr_mx, su_mx, sv_mx, k2, bias=bias_mx, out_dtype=out_dt, ksplit=2)
            pm_mx = utq1_prefill_mlx(xp_mx, tr_mx, su_mx, sv_mx, k2, bias=bias_mx, out_dtype=out_dt, mode="mma")
            pd_mx = utq1_prefill_mlx(xp_mx, tr_mx, su_mx, sv_mx, k2, bias=bias_mx, out_dtype=out_dt, mode="dequant_matmul")

            g1_np = np.array(g1_mx if out_fmt == OUT_F32 else g1_mx.view(mx.uint16), copy=False)
            g2_np = np.array(g2_mx if out_fmt == OUT_F32 else g2_mx.view(mx.uint16), copy=False)
            pm_np = np.array(pm_mx if out_fmt == OUT_F32 else pm_mx.view(mx.uint16), copy=False)
            pd_np = np.array(pd_mx if out_fmt == OUT_F32 else pd_mx.view(mx.uint16), copy=False)

            rel_tol = 1e-4 if out_fmt == OUT_F32 else 2e-2
            ok1, r1, m1 = _compare_subnorm_elemwise(
                g1_np, data[spfx + "exp_gemv"], out_fmt, rel_tol, require_exact_bits=bool(req_exact), require_nonzero=True
            )
            ok2, r2, _ = _compare_subnorm_elemwise(
                g2_np, data[spfx + "exp_gemv"], out_fmt, rel_tol, require_exact_bits=bool(req_exact), require_nonzero=True
            )
            okm, rm, _ = _compare_subnorm_elemwise(
                pm_np, data[spfx + "exp_prefill"], out_fmt, rel_tol, require_nonzero=bool(chk_pre_nz)
            )
            okd, rd, _ = _compare_subnorm_elemwise(
                pd_np, data[spfx + "exp_prefill"], out_fmt, rel_tol, require_nonzero=bool(chk_pre_nz)
            )
            if mpp_avail:
                pp_mx = utq1_prefill_mlx(xp_mx, tr_mx, su_mx, sv_mx, k2, bias=bias_mx, out_dtype=out_dt, mode="mpp")
                pp_np = np.array(pp_mx if out_fmt == OUT_F32 else pp_mx.view(mx.uint16), copy=False)
                okp, rp, _ = _compare_subnorm_elemwise(
                    pp_np, data[spfx + "exp_prefill"], out_fmt, rel_tol, require_nonzero=bool(chk_pre_nz)
                )
                mpp_s = f" mpp={rp:.2e}"
            else:
                okp = True
                mpp_s = ""
            ok = ok1 and ok2 and okm and okd and okp
            print(
                f"{'PASS' if ok else 'FAIL'} [MLX subnorm dense {si}] k2={k2} x_bf={x_bf16} s_bf={scale_bf16} fmt={out_fmt} "
                f"bias={has_bias} exact={req_exact} max|y|={m1:.3e} elem_rel(g1={r1:.2e} g2={r2:.2e} mma={rm:.2e} dqmm={rd:.2e}{mpp_s})"
            )
            if not ok:
                failures += 1

    if "subnorm_moe_num_cases" not in data or int(data["subnorm_moe_num_cases"][0]) != 4:
        got_m = int(data["subnorm_moe_num_cases"][0]) if "subnorm_moe_num_cases" in data else -1
        print(f"FAIL [MLX subnorm MoE] expected 4 MoE subnormal cases in oracle_golden.npz, got {got_m}")
        failures += 1
    else:
        n_smoe = int(data["subnorm_moe_num_cases"][0])
        for ci in range(n_smoe):
            mpfx = f"subnorm_moe_c{ci}_"
            sm_e, sm_act, _, _ = [int(v) for v in data[mpfx + "meta"]]
            sm_experts = []
            for ei in range(sm_e):
                ed = {}
                for rname in ("gate", "up", "down"):
                    kpfx = f"{mpfx}e{ei}_{rname}_"
                    ed[rname] = {
                        "trellis": mx.array(data[kpfx + "trellis"], dtype=mx.int16),
                        "su": mx.array(data[kpfx + "su"], dtype=mx.uint16).view(mx.bfloat16),
                        "sv": mx.array(data[kpfx + "sv"], dtype=mx.uint16).view(mx.bfloat16),
                        "k2": int(data[kpfx + "k2"][0]),
                    }
                sm_experts.append(ed)
            sm_moe = Utq1MoE(sm_experts, act_kind=sm_act, clamp_limit=0.0)
            for label, xk, ik, wk, ek in (
                (f"subnorm MoE c{ci} F32 decode", mpfx + "x_dec", mpfx + "ids_dec", mpfx + "w_dec", mpfx + "exp_dec"),
                (f"subnorm MoE c{ci} H16 prefill", mpfx + "x_pre", mpfx + "ids_pre", mpfx + "w_pre", mpfx + "exp_pre"),
            ):
                got_sm = np.array(
                    sm_moe(
                        mx.array(data[xk], dtype=mx.uint16).view(mx.bfloat16),
                        mx.array(data[ik], dtype=mx.int32),
                        mx.array(data[wk], dtype=mx.float32),
                    ).view(mx.uint16),
                    copy=False,
                )
                ok_sm, rel_sm, max_sm = _compare_subnorm_elemwise(got_sm, data[ek], OUT_BF16, 2e-2, require_nonzero=True)
                print(f"{'PASS' if ok_sm else 'FAIL'} [MLX {label}] act={sm_act} max|y|={max_sm:.3e} elem_rel={rel_sm:.2e}")
                if not ok_sm:
                    failures += 1

    return failures == 0


def verify_dylib_bridge(oracle_npz: Path) -> bool:
    """Verify Track 2 Python ctypes bridge (PqxMetalDylib), persistent C ABI plans, & optional PyTorch MPS interop."""
    from .mps_backend import PqxMetalDylib, alloc_page_aligned_array, utq1_linear_torch_mps

    print(f"\n=== [Track 2: ctypes libpqx_metal.dylib Bridge] Verifying against {oracle_npz.name} ===")
    lib = PqxMetalDylib()
    print(f"Device: {lib.device_name()}")
    data = np.load(oracle_npz, allow_pickle=False)
    failures = 0

    got_sweep = lib.codeword_sweep().view("<u2")
    if not np.array_equal(got_sweep, data["codeword_sweep_65536_u16"]):
        print("FAIL [dylib codeword_sweep] mismatch")
        return False
    print("PASS [dylib codeword_sweep] 0-bit exact across 65,536 states")

    # Isolated H16 epilogue edge test via ctypes
    edge_c32, edge_sv_u16, edge_re = _build_h16_epilogue_edge_vectors()
    for out_fmt, eb, p_bits, exp_bias in ((OUT_F16, 5, 10, 15), (OUT_BF16, 8, 7, 127), (OUT_F32, 8, 23, 127)):
        got = lib.h16_epilogue_isolated(edge_c32, edge_sv_u16, edge_re, out_fmt=out_fmt)
        got_bits = got.view("<u4" if out_fmt == OUT_F32 else "<u2").reshape(-1)
        bad = 0
        for col in range(edge_c32.shape[1]):
            eb_val = utq1_h16_elem(
                float(edge_c32[0, col]),
                float(f16_u16_to_f32(edge_sv_u16[col : col + 1])[0]),
                0,
                eb,
                p_bits,
                exp_bias,
            )
            if int(got_bits[col]) != eb_val:
                bad += 1
        if bad != 0:
            print(f"FAIL [dylib H16 epilogue edges fmt={out_fmt}] {bad} bit mismatch(es)")
            failures += 1
        else:
            print(f"PASS [dylib H16 epilogue edges fmt={out_fmt}] 0-bit exact")

    # Test case 1 (K=2.5 with F16 bias) and case 4 (K=4.0 with F16 bias) across gemv/mma/mps
    for ci in (1, 4, 6):
        pfx = f"case_{ci}_"
        k2, m_g, m_p, k, n, x_bf16, scale_bf16, out_fmt, has_bias = [int(v) for v in data[pfx + "meta"]]
        b_np = data[pfx + "bias"] if has_bias else None
        b_tag = ("F32" if out_fmt == OUT_F32 else ("BF16" if out_fmt == OUT_BF16 else "F16")) if has_bias else None
        g_got = lib.linear(
            data[pfx + "trellis"], data[pfx + "su"], data[pfx + "sv"], data[pfx + "x_gemv"], k2,
            x_bf16=bool(x_bf16), scale_bf16=bool(scale_bf16), out_fmt=out_fmt,
            bias=b_np, bias_dtype=b_tag, mode="gemv",
        )
        p_got = lib.linear(
            data[pfx + "trellis"], data[pfx + "su"], data[pfx + "sv"], data[pfx + "x_prefill"], k2,
            x_bf16=bool(x_bf16), scale_bf16=bool(scale_bf16), out_fmt=out_fmt,
            bias=b_np, bias_dtype=b_tag, mode="mps",
        )
        tol = 0.05 if out_fmt == OUT_BF16 else 0.01
        ok_g, dg = _compare_finite(g_got, data[pfx + "exp_gemv"], out_fmt, tol)
        ok_p, dp = _compare_finite(p_got, data[pfx + "exp_prefill"], out_fmt, tol)
        with lib.create_linear_plan(
            data[pfx + "trellis"], data[pfx + "su"], data[pfx + "sv"], k2,
            scale_bf16=bool(scale_bf16), out_fmt=out_fmt, bias=b_np, bias_dtype=b_tag, zero_copy=False,
        ) as plan:
            pg = plan.run(data[pfx + "x_gemv"], x_bf16=bool(x_bf16), mode="gemv")
            pm = plan.run(data[pfx + "x_prefill"], x_bf16=bool(x_bf16), mode="mma")
            ps = plan.run(data[pfx + "x_prefill"], x_bf16=bool(x_bf16), mode="mps")
        ok_pg, dpg = _compare_finite(pg, data[pfx + "exp_gemv"], out_fmt, tol)
        ok_pm, dpm = _compare_finite(pm, data[pfx + "exp_prefill"], out_fmt, tol)
        ok_ps, dps = _compare_finite(ps, data[pfx + "exp_prefill"], out_fmt, tol)
        ok_case = ok_g and ok_p and ok_pg and ok_pm and ok_ps
        print(
            f"{'PASS' if ok_case else 'FAIL'} [dylib case {ci}] gemv={dg:.3g} mps={dp:.3g} "
            f"plan(gemv={dpg:.3g} mma={dpm:.3g} mps={dps:.3g})"
        )
        if not ok_case:
            failures += 1

    # Verify page-aligned UMA zero-copy PqxMetalLinearPlan (>= 16 KiB trellis -> is_zero_copy=True) + closed fail-closed
    rng_zc = np.random.default_rng(202612)
    zc_k, zc_n, zc_k2 = 256, 128, 8  # 16 * 8 * 64 * 2 = 16,384 B (exact 1 Apple Silicon page!)
    tr_zc = alloc_page_aligned_array(
        rng_zc.integers(-32768, 32768, size=(zc_k // 16, zc_n // 16, 8 * zc_k2), dtype=np.int16)
    )
    su_zc = f32_array_to_f16_u16(rng_zc.uniform(0.5, 1.5, size=(zc_k,)).astype(np.float32))
    sv_zc = f32_array_to_f16_u16(rng_zc.uniform(0.5, 1.5, size=(zc_n,)).astype(np.float32))
    x_zc = f32_array_to_f16_u16((rng_zc.standard_normal((2, zc_k)) * 0.25).astype(np.float32))
    ref_zc = lib.linear(tr_zc, su_zc, sv_zc, x_zc, zc_k2, mode="gemv")
    plan_zc = lib.create_linear_plan(tr_zc, su_zc, sv_zc, zc_k2, zero_copy=True)
    zc_active = plan_zc.is_zero_copy
    got_zc = plan_zc.run(x_zc, mode="gemv")

    # Runtime safety checks on persistent C ABI plans:
    # 1. Shallow/deep copy forbidden (TypeError)
    copy_blocked = True
    for fn in (copy.copy, copy.deepcopy):
        try:
            fn(plan_zc)
            copy_blocked = False
        except TypeError:
            pass
    # 2. Metadata properties read-only (AttributeError)
    immut_ok = True
    for attr, val in (("out_fmt", OUT_F32), ("in_features", 16), ("out_features", 16)):
        try:
            setattr(plan_zc, attr, val)
            immut_ok = False
        except AttributeError:
            pass
    # 3. Concurrent multi-threaded plan.run() serialized without race/corruption
    def _run_worker(_i: int) -> bool:
        out_t = plan_zc.run(x_zc, mode="gemv")
        return bool(np.array_equal(out_t, ref_zc))

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        mt_ok = all(pool.map(_run_worker, range(16)))
    # 4. Failed pqx_metal_init preserves existing context and live plan execution (P0-3)
    bad_init_rc = int(lib._lib.pqx_metal_init(b"/nonexistent/pqx_metal_invalid.metallib"))
    post_bad_init_eq = bool(np.array_equal(plan_zc.run(x_zc, mode="gemv"), ref_zc))
    reinit_safe = (bad_init_rc != 0) and post_bad_init_eq

    plan_zc.close()
    closed_ok = False
    try:
        plan_zc.run(x_zc, mode="gemv")
    except RuntimeError:
        closed_ok = True
    zc_bit_eq = bool(np.array_equal(got_zc, ref_zc))
    zc_ok = zc_active and zc_bit_eq and closed_ok and copy_blocked and immut_ok and mt_ok and reinit_safe
    print(
        f"{'PASS' if zc_ok else 'FAIL'} [dylib PqxMetalLinearPlan safety & zero-copy] "
        f"is_zero_copy={zc_active} bit_eq={zc_bit_eq} closed_guard={closed_ok} "
        f"no_copy={copy_blocked} immut={immut_ok} mt_ok={mt_ok} bad_reinit_safe={reinit_safe}"
    )
    if not zc_ok:
        failures += 1

    # MoE Mode F32 decode + Mode H16 prefill via ctypes
    moe_e = int(data["moe_num_experts"][0])
    moe_experts = []
    for ei in range(moe_e):
        exp = {}
        for rname in ("gate", "up", "down"):
            kpfx = f"moe_e{ei}_{rname}_"
            exp[rname] = {
                "trellis": data[kpfx + "trellis"],
                "su": data[kpfx + "su"],
                "sv": data[kpfx + "sv"],
                "k2": int(data[kpfx + "k2"][0]),
                "scale_bf16": bool(data[kpfx + "scale_bf16"][0]),
            }
        moe_experts.append(exp)

    with lib.create_moe_plan(moe_experts, act_kind=ACT_SILU, clamp_limit=7.0, zero_copy=True) as moe_plan:
        moe_copy_blocked = True
        for fn in (copy.copy, copy.deepcopy):
            try:
                fn(moe_plan)
                moe_copy_blocked = False
            except TypeError:
                pass
        moe_immut_ok = False
        try:
            moe_plan.hidden_size = 16
        except AttributeError:
            moe_immut_ok = True
        for label, x_k, ids_k, w_k, exp_k in (
            ("MoE F32 decode", "moe_x", "moe_ids", "moe_weights", "moe_exp_out"),
            ("MoE H16 prefill", "moe_pre_x", "moe_pre_ids", "moe_pre_weights", "moe_pre_exp_silu"),
        ):
            got = lib.moe_forward(
                moe_experts, data[x_k], data[ids_k], data[w_k],
                x_bf16=False, w_fmt=OUT_F32, act_kind=ACT_SILU, clamp_limit=7.0,
            )
            got_p = moe_plan.run(data[x_k], data[ids_k], data[w_k], x_bf16=False, w_fmt=OUT_F32)
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as mpool:
                mt_m_ok = all(
                    mpool.map(
                        lambda _i: bool(
                            np.array_equal(
                                moe_plan.run(data[x_k], data[ids_k], data[w_k], x_bf16=False, w_fmt=OUT_F32),
                                got_p,
                            )
                        ),
                        range(8),
                    )
                )
            ok_m, dm = _compare_finite(got, data[exp_k], OUT_F16, 0.02)
            plan_eq = bool(np.array_equal(got, got_p))
            ok_both = ok_m and plan_eq and moe_copy_blocked and moe_immut_ok and mt_m_ok
            print(
                f"{'PASS' if ok_both else 'FAIL'} [dylib {label}] max_abs_diff={dm:.4g} "
                f"plan_bit_eq={plan_eq} no_copy={moe_copy_blocked} immut={moe_immut_ok} mt_ok={mt_m_ok}"
            )
            if not ok_both:
                failures += 1

    # Adversarial FP32 subnormal-flush golden vectors via ctypes dylib
    if "subnorm_num_cases" not in data or int(data["subnorm_num_cases"][0]) != 8:
        got_n = int(data["subnorm_num_cases"][0]) if "subnorm_num_cases" in data else -1
        print(f"FAIL [dylib subnormal] expected 8 dense subnormal cases in oracle_golden.npz, got {got_n}")
        failures += 1
    else:
        n_sub = int(data["subnorm_num_cases"][0])
        for si in range(n_sub):
            spfx = f"subnorm_{si}_"
            meta_s = [int(v) for v in data[spfx + "meta"]]
            k2, m_g, m_p, k, n, x_bf16, scale_bf16, out_fmt, has_bias, req_exact, chk_pre_nz = meta_s
            b_np = data[spfx + "bias"] if has_bias else None
            b_tag = ("F32" if out_fmt == OUT_F32 else ("BF16" if out_fmt == OUT_BF16 else "F16")) if has_bias else None
            g1 = lib.linear(
                data[spfx + "trellis"], data[spfx + "su"], data[spfx + "sv"], data[spfx + "x_gemv"], k2,
                x_bf16=bool(x_bf16), scale_bf16=bool(scale_bf16), out_fmt=out_fmt,
                bias=b_np, bias_dtype=b_tag, ksplit=1, mode="gemv",
            )
            g2 = lib.linear(
                data[spfx + "trellis"], data[spfx + "su"], data[spfx + "sv"], data[spfx + "x_gemv"], k2,
                x_bf16=bool(x_bf16), scale_bf16=bool(scale_bf16), out_fmt=out_fmt,
                bias=b_np, bias_dtype=b_tag, ksplit=2, mode="gemv",
            )
            pm = lib.linear(
                data[spfx + "trellis"], data[spfx + "su"], data[spfx + "sv"], data[spfx + "x_prefill"], k2,
                x_bf16=bool(x_bf16), scale_bf16=bool(scale_bf16), out_fmt=out_fmt,
                bias=b_np, bias_dtype=b_tag, mode="mma",
            )
            ps = lib.linear(
                data[spfx + "trellis"], data[spfx + "su"], data[spfx + "sv"], data[spfx + "x_prefill"], k2,
                x_bf16=bool(x_bf16), scale_bf16=bool(scale_bf16), out_fmt=out_fmt,
                bias=b_np, bias_dtype=b_tag, mode="mps",
            )
            rel_tol = 1e-4 if out_fmt == OUT_F32 else 2e-2
            ok1, r1, m1 = _compare_subnorm_elemwise(
                g1, data[spfx + "exp_gemv"], out_fmt, rel_tol, require_exact_bits=bool(req_exact), require_nonzero=True
            )
            ok2, r2, _ = _compare_subnorm_elemwise(
                g2, data[spfx + "exp_gemv"], out_fmt, rel_tol, require_exact_bits=bool(req_exact), require_nonzero=True
            )
            okm, rm, _ = _compare_subnorm_elemwise(
                pm, data[spfx + "exp_prefill"], out_fmt, rel_tol, require_nonzero=bool(chk_pre_nz)
            )
            oks, rs, _ = _compare_subnorm_elemwise(
                ps, data[spfx + "exp_prefill"], out_fmt, rel_tol, require_nonzero=bool(chk_pre_nz)
            )
            ok = ok1 and ok2 and okm and oks
            print(
                f"{'PASS' if ok else 'FAIL'} [dylib subnorm dense {si}] bias={has_bias} exact={req_exact} "
                f"max|y|={m1:.3e} elem_rel(g1={r1:.2e} g2={r2:.2e} mma={rm:.2e} mps={rs:.2e})"
            )
            if not ok:
                failures += 1

    if "subnorm_moe_num_cases" not in data or int(data["subnorm_moe_num_cases"][0]) != 4:
        got_m = int(data["subnorm_moe_num_cases"][0]) if "subnorm_moe_num_cases" in data else -1
        print(f"FAIL [dylib subnorm MoE] expected 4 MoE subnormal cases in oracle_golden.npz, got {got_m}")
        failures += 1
    else:
        n_smoe = int(data["subnorm_moe_num_cases"][0])
        for ci in range(n_smoe):
            mpfx = f"subnorm_moe_c{ci}_"
            sm_e, sm_act, _, _ = [int(v) for v in data[mpfx + "meta"]]
            sm_experts_np = []
            for ei in range(sm_e):
                ed = {}
                for rname in ("gate", "up", "down"):
                    kpfx = f"{mpfx}e{ei}_{rname}_"
                    ed[rname] = {
                        "trellis": data[kpfx + "trellis"],
                        "su": data[kpfx + "su"],
                        "sv": data[kpfx + "sv"],
                        "k2": int(data[kpfx + "k2"][0]),
                        "scale_bf16": True,
                    }
                sm_experts_np.append(ed)
            for label, xk, ik, wk, ek in (
                (f"subnorm MoE c{ci} F32 decode", mpfx + "x_dec", mpfx + "ids_dec", mpfx + "w_dec", mpfx + "exp_dec"),
                (f"subnorm MoE c{ci} H16 prefill", mpfx + "x_pre", mpfx + "ids_pre", mpfx + "w_pre", mpfx + "exp_pre"),
            ):
                got_sm = lib.moe_forward(
                    sm_experts_np, data[xk], data[ik], data[wk],
                    x_bf16=True, w_fmt=OUT_F32, act_kind=sm_act, clamp_limit=0.0,
                )
                ok_sm, rel_sm, max_sm = _compare_subnorm_elemwise(got_sm, data[ek], OUT_BF16, 2e-2, require_nonzero=True)
                print(f"{'PASS' if ok_sm else 'FAIL'} [dylib {label}] act={sm_act} max|y|={max_sm:.3e} elem_rel={rel_sm:.2e}")
                if not ok_sm:
                    failures += 1

    # Optional PyTorch MPS interop check when torch is installed
    try:
        import torch

        pfx = "case_4_"
        k2 = int(data[pfx + "meta"][0])
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
        x_t = torch.from_numpy(data[pfx + "x_gemv"].copy()).view(torch.float16).to(dev)
        b_t = torch.from_numpy(data[pfx + "bias"].copy()).view(torch.float16).to(dev)
        y_t = utq1_linear_torch_mps(
            x_t, data[pfx + "trellis"], data[pfx + "su"], data[pfx + "sv"], k2,
            scale_bf16=False, bias_torch=b_t, mode="gemv", metal_lib=lib,
        )
        y_u16 = y_t.to("cpu").contiguous().view(torch.uint16).numpy()
        ok_t, dt = _compare_finite(y_u16, data[pfx + "exp_gemv"], OUT_F16, 0.01)
        print(f"{'PASS' if ok_t else 'FAIL'} [PyTorch {dev} interop case 4] max_abs_diff={dt:.4g}")
        if not ok_t:
            failures += 1
    except ImportError:
        print("INFO [PyTorch MPS interop] torch not installed; skipping optional PyTorch MPS wrapper check")

    return failures == 0


def bench_mlx() -> None:
    import mlx.core as mx
    from .mlx_backend import Utq1MoE, has_metal4_mpp_mlx, utq1_gemv_mlx, utq1_prefill_mlx

    mpp_avail = has_metal4_mpp_mlx()
    print(f"\n=== [Track 1: MLX Metal] M5 Pro Bandwidth & Throughput Benchmark (Metal 4 MPP={mpp_avail}) ===")
    shapes = [
        ("Qwen3-4B q_proj (4.0 bpw)", 2560, 4096, 8),
        ("Qwen3-4B gate_proj (4.0 bpw)", 2560, 9728, 8),
        ("Qwen3-4B down_proj (4.0 bpw)", 9728, 2560, 8),
        ("Dense 4096x4096 (4.5 bpw)", 4096, 4096, 9),
        ("Dense 4096x4096 (6.0 bpw)", 4096, 4096, 12),
    ]
    for name, k, n, k2 in shapes:
        tr = mx.zeros((k // 16, n // 16, 8 * k2), dtype=mx.int16)
        su = mx.ones((k,), dtype=mx.float16)
        sv = mx.ones((n,), dtype=mx.float16)
        x1 = mx.ones((1, k), dtype=mx.float16)
        x128 = mx.ones((128, k), dtype=mx.float16)
        mx.eval(tr, su, sv, x1, x128)

        # Decode M=1
        for _ in range(5):
            mx.eval(utq1_gemv_mlx(x1, tr, su, sv, k2))
        iters = 50
        t0 = time.perf_counter()
        for _ in range(iters):
            mx.eval(utq1_gemv_mlx(x1, tr, su, sv, k2))
        us_dec = (time.perf_counter() - t0) * 1e6 / iters
        bytes_read = (k // 16) * (n // 16) * 8 * k2 * 2 + 2 * (k + n + k + n)
        gbps = (bytes_read / 1e9) / (us_dec / 1e6)

        # Prefill M=128 MMA vs dequant_matmul
        for _ in range(3):
            mx.eval(utq1_prefill_mlx(x128, tr, su, sv, k2, mode="mma"))
            mx.eval(utq1_prefill_mlx(x128, tr, su, sv, k2, mode="dequant_matmul"))
        p_iters = 20
        t1 = time.perf_counter()
        for _ in range(p_iters):
            mx.eval(utq1_prefill_mlx(x128, tr, su, sv, k2, mode="mma"))
        us_mma = (time.perf_counter() - t1) * 1e6 / p_iters
        tf_mma = (2.0 * 128 * k * n / 1e12) / (us_mma / 1e6)

        t2 = time.perf_counter()
        for _ in range(p_iters):
            mx.eval(utq1_prefill_mlx(x128, tr, su, sv, k2, mode="dequant_matmul"))
        us_dq = (time.perf_counter() - t2) * 1e6 / p_iters
        tf_dq = (2.0 * 128 * k * n / 1e12) / (us_dq / 1e6)

        mpp_col = ""
        if mpp_avail:
            for _ in range(3):
                mx.eval(utq1_prefill_mlx(x128, tr, su, sv, k2, mode="mpp"))
            t3 = time.perf_counter()
            for _ in range(p_iters):
                mx.eval(utq1_prefill_mlx(x128, tr, su, sv, k2, mode="mpp"))
            us_mpp = (time.perf_counter() - t3) * 1e6 / p_iters
            tf_mpp = (2.0 * 128 * k * n / 1e12) / (us_mpp / 1e6)
            mpp_col = f" | MPP M=128: {us_mpp:7.1f} us ({tf_mpp:4.2f} TF/s)"

        print(
            f"  {name:30s} | GEMV M=1: {us_dec:7.1f} us ({gbps:5.1f} GB/s) "
            f"| MMA M=128: {us_mma:7.1f} us ({tf_mma:4.2f} TF/s) "
            f"| DQ+MM M=128: {us_dq:7.1f} us ({tf_dq:4.2f} TF/s){mpp_col}"
        )

    # Synthetic Qwen4-35B-A3B style MoE decode benchmark (4 active of 16 experts, H=2048, I=1024, 4.0 bpw)
    h, inter, num_e, topk, k2 = 2048, 1024, 16, 4, 8
    experts = [
        {
            "gate": {"trellis": mx.zeros((h // 16, inter // 16, 8 * k2), dtype=mx.int16), "su": mx.ones((h,), dtype=mx.float16), "sv": mx.ones((inter,), dtype=mx.float16), "k2": k2},
            "up": {"trellis": mx.zeros((h // 16, inter // 16, 8 * k2), dtype=mx.int16), "su": mx.ones((h,), dtype=mx.float16), "sv": mx.ones((inter,), dtype=mx.float16), "k2": k2},
            "down": {"trellis": mx.zeros((inter // 16, h // 16, 8 * k2), dtype=mx.int16), "su": mx.ones((inter,), dtype=mx.float16), "sv": mx.ones((h,), dtype=mx.float16), "k2": k2},
        }
        for _ in range(num_e)
    ]
    moe = Utq1MoE(experts)
    mx_x = mx.ones((1, h), dtype=mx.float16)
    mx_ids = mx.array([[0, 3, 7, 11]], dtype=mx.int32)
    mx_w = mx.array([[0.4, 0.3, 0.2, 0.1]], dtype=mx.float32)
    mx.eval(moe.trellis_slab, mx_x, mx_ids, mx_w)
    for _ in range(3):
        mx.eval(moe(mx_x, mx_ids, mx_w))
    t0 = time.perf_counter()
    for _ in range(30):
        mx.eval(moe(mx_x, mx_ids, mx_w))
    us_moe = (time.perf_counter() - t0) * 1e6 / 30
    active_bytes = topk * 3 * (h * inter * k2 // 16)
    moe_gbps = (active_bytes / 1e9) / (us_moe / 1e6)
    print(f"  {'MoE topk=4/16 H=2048 I=1024':30s} | Decode M=1: {us_moe:7.1f} us ({moe_gbps:5.1f} GB/s)")


def main() -> int:
    ap = argparse.ArgumentParser(description="pqx-metal M5 Pro hardware validation & benchmark")
    ap.add_argument("--oracle", type=Path, default=Path(__file__).resolve().parent.parent / "oracle_data" / "oracle_golden.npz")
    ap.add_argument("--bench", action="store_true", help="Run MLX decode/prefill/MoE microbenchmarks")
    ap.add_argument("--check-dylib", action="store_true", help="Also verify Track 2 ctypes libpqx_metal.dylib bridge")
    ap.add_argument("--model", type=Path, default=None, help="Optional path to qwen3-4b-4bit-utq1 PQX checkpoint for live generation")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--prefill-mode", choices=("auto", "mpp", "mma", "dequant_matmul"), default="auto")
    args = ap.parse_args()

    ok = verify_mlx_oracle(args.oracle)
    if args.check_dylib:
        ok = verify_dylib_bridge(args.oracle) and ok
    if args.bench:
        bench_mlx()
    if args.model is not None:
        from .qwen3_mlx import generate_greedy

        print(f"\n=== [Live E2E Generation] {args.model} (prefill_mode={args.prefill_mode}) ===")
        res = generate_greedy(args.model, max_new_tokens=args.max_tokens, prefill_mode=args.prefill_mode)
        print(json.dumps(res, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
