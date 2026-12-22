# SPDX-License-Identifier: MIT
"""Bit-exact Linux verification of pqx-metal math mirror against canonical UTQ1 oracle & fixtures."""

from __future__ import annotations

import importlib.util
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

from pqx_metal.mps_backend import encode_bias_for_metal, encode_scale_for_metal
from pqx_metal.reference import (
    ACT_GELU_TANH,
    ACT_RELU2,
    ACT_SILU,
    CANONICAL_BOOK_1021_SHA256,
    OUT_BF16,
    OUT_F16,
    OUT_F32,
    UTQ1_VALID_K2,
    _utq1_moe_silu_scalar,
    bf16_bits_to_f32,
    f16_bits_to_f32,
    f32_array_to_bf16_u16,
    f32_array_to_f16_u16,
    f32_to_bf16_u16,
    f32_to_f16_u16,
    u16_to_f32_array,
    u32_to_f32,
    utq1_codeword_book_1021,
    utq1_codeword_book_sha256,
    utq1_codeword_sweep_65536,
    utq1_decode_cpu,
    utq1_floor_log2_u32,
    utq1_gemv_cpu,
    utq1_h16_elem,
    utq1_moe_cpu,
    utq1_moe_is_h16,
    utq1_prefill_h16_cpu,
    utq1_row_exp_cpu,
    utq1_span_extract_tile_mirror,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
ORACLE_NPZ = ROOT_DIR / "oracle_data" / "oracle_golden.npz"
METAL_SRC = ROOT_DIR / "metal" / "utq1_kernels.metal"
HOST_SRC = ROOT_DIR / "metal" / "pqx_metal_host.mm"
MLX_SRC = ROOT_DIR / "pqx_metal" / "mlx_backend.py"
PYPROJECT = ROOT_DIR / "pyproject.toml"


def test_codeword_book_canonical_sha256():
    """Verify exact 1,021-entry FP16 codeword table matches canonical SHA-256 and bundled golden oracle."""
    assert utq1_codeword_book_sha256() == CANONICAL_BOOK_1021_SHA256
    book = utq1_codeword_book_1021()
    assert book.shape == (1021,)
    assert book.dtype == np.dtype("<f2")
    # Normative invariants: no codeword is zero (|C| >= 4.5e-4), all finite
    assert np.all(np.isfinite(book))
    assert float(np.min(np.abs(book.astype(np.float32)))) >= 4.5e-4

    oracle = np.load(ORACLE_NPZ)
    ref_sweep = oracle["codeword_sweep_65536_u16"]
    got_sweep = utq1_codeword_sweep_65536()
    assert np.array_equal(got_sweep.view("<u2"), ref_sweep), "0-bit match required for all 65,536 states"


@pytest.mark.parametrize("k2", UTQ1_VALID_K2)
def test_span_extractor_bit_exact_all_12_rates(k2: int):
    """Exact 0-bit match of Metal span loader/aligner/window extractor vs vectorized decode across all 12 rates."""
    rng = np.random.default_rng(1000 + k2)
    trellis = rng.integers(-32768, 32768, size=(2, 3, 8 * k2), dtype=np.int16)
    got_dec = utq1_decode_cpu(trellis, k2)

    # Compare exact Metal span-loader mirror tile-by-tile (utq1_span_load_align_tg + utq1_span_win)
    words = trellis.view("<u4")
    for kt in range(2):
        for nt in range(3):
            tile_bits = utq1_span_extract_tile_mirror(words[kt, nt], k2)
            exp_bits = got_dec[16 * kt : 16 * (kt + 1), 16 * nt : 16 * (nt + 1)].view("<u2")
            assert np.array_equal(tile_bits, exp_bits), f"Span mismatch at k2={k2}, tile=({kt},{nt})"


def test_golden_oracle_all_12_rates_bit_exact():
    """Verify bit-exact decode and span extraction against all 12 cases in bundled oracle_golden.npz."""
    oracle = np.load(ORACLE_NPZ)
    num_cases = int(oracle["num_cases"][0])
    assert num_cases == len(UTQ1_VALID_K2)
    seen_k2 = set()
    for ci in range(num_cases):
        pfx = f"case_{ci}_"
        meta = oracle[pfx + "meta"]
        k2 = int(meta[0])
        seen_k2.add(k2)
        trellis = oracle[pfx + "trellis"]
        exp_dec = oracle[pfx + "exp_decode"]

        dec = utq1_decode_cpu(trellis, k2)
        assert np.array_equal(dec.view("<u2"), exp_dec), f"Golden decode mismatch on case {ci} (k2={k2})"

        words = trellis.view("<u4")
        for kt in range(words.shape[0]):
            for nt in range(words.shape[1]):
                got_tile = utq1_span_extract_tile_mirror(words[kt, nt], k2)
                exp_tile = exp_dec[16 * kt : 16 * (kt + 1), 16 * nt : 16 * (nt + 1)]
                assert np.array_equal(got_tile, exp_tile), (
                    f"Span mirror mismatch on golden case {ci} (k2={k2}) tile=({kt},{nt})"
                )
    assert seen_k2 == set(UTQ1_VALID_K2)


def test_h16_zero_fp64_epilogue_bit_exact_against_fp64_ldexp():
    """Verify zero-FP64 utq1_h16_elem matches exact IEEE-754 FP64 ldexp across normals, subnormals, overflow, ties, NaN/Inf."""
    test_vals = [
        0.0, -0.0, 1.0, -1.0, 1.5, -3.25, 1e-38, -1e-38, 1e-42,  # includes FP32 subnormals
        65504.0, 65519.99, 65520.0, 1e20, -1e20,
        float("inf"), float("-inf"), float("nan"),
        2.0 ** -14, 2.0 ** -24, 2.0 ** -25, 3.0 * (2.0 ** -25),  # FP16 subnormal & tie-to-even boundaries
    ]
    exps = [-30, -15, -1, 0, 1, 13, 30]

    for s in test_vals:
        sf = float(np.float32(s))
        for sv in (0.0, -0.0, 1.0, -0.5, 1.375, 2.0 ** -10, float("inf"), float("nan")):
            svf = float(np.float32(sv))
            for e in exps:
                y64 = math.ldexp(sf * svf, e)
                # Check F16
                got_f16 = utq1_h16_elem(sf, svf, e, 5, 10, 15)
                if math.isnan(y64):
                    assert (got_f16 & 0x7FFF) > 0x7C00, f"Expected F16 NaN for ({sf},{svf},{e})"
                else:
                    with np.errstate(over="ignore"):
                        exp_f16 = int(np.float16(y64).view(np.uint16))
                    assert got_f16 == exp_f16, f"F16 mismatch for ({sf},{svf},{e}): got=0x{got_f16:04x} exp=0x{exp_f16:04x}"

                # Check F32
                got_f32_bits = utq1_h16_elem(sf, svf, e, 8, 23, 127)
                if math.isnan(y64):
                    assert (got_f32_bits & 0x7FFFFFFF) > 0x7F800000
                else:
                    with np.errstate(over="ignore"):
                        exp_f32_bits = int(np.float32(y64).view(np.uint32))
                    assert got_f32_bits == exp_f32_bits, (
                        f"F32 mismatch for ({sf},{svf},{e}): got=0x{got_f32_bits:08x} exp=0x{exp_f32_bits:08x}"
                    )

                # Check BF16 (single rounding from FP64!)
                got_bf16 = utq1_h16_elem(sf, svf, e, 8, 7, 127)
                if math.isnan(y64):
                    assert (got_bf16 & 0x7FFF) > 0x7F80
                elif math.isinf(y64):
                    exp_bf16 = (0x8000 if math.copysign(1.0, y64) < 0 else 0) | 0x7F80
                    assert got_bf16 == exp_bf16
                elif y64 == 0.0:
                    exp_bf16 = 0x8000 if math.copysign(1.0, y64) < 0 else 0
                    assert got_bf16 == exp_bf16
                else:
                    # Single RNE from exact FP64 bits (same as utq_d2n<7, 127>)
                    b64 = int(np.float64(y64).view(np.uint64))
                    sign = ((b64 >> 63) & 1) << 15
                    e64 = (b64 >> 52) & 0x7FF
                    m64 = b64 & ((1 << 52) - 1)
                    te = e64 - 1023 + 127
                    if te >= 255:
                        exp_bf16 = sign | 0x7F80
                    elif te < 1:
                        shift = (52 - 7) + (1 - te)
                        if e64 == 0 or shift >= 64:
                            exp_bf16 = sign
                        else:
                            sig = (1 << 52) | m64
                            hb = 1 << (shift - 1)
                            rem = sig & ((hb << 1) - 1)
                            q = sig >> shift
                            q += 1 if (rem > hb or (rem == hb and (q & 1))) else 0
                            exp_bf16 = sign | q
                    else:
                        shift = 52 - 7
                        hb = 1 << (shift - 1)
                        rem = m64 & ((hb << 1) - 1)
                        r = (te << 7) + (m64 >> shift)
                        r += 1 if (rem > hb or (rem == hb and (r & 1))) else 0
                        exp_bf16 = sign | r
                    assert got_bf16 == exp_bf16, f"BF16 mismatch for ({sf},{svf},{e}): got=0x{got_bf16:04x} exp=0x{exp_bf16:04x}"


def test_gemv_and_prefill_h16_parity_and_edge_shapes():
    """Verify GEMV Mode F32 and Prefill Mode H16 agree tightly across odd N=48, BF16 scales, and bias."""
    rng = np.random.default_rng(42)
    for k2 in (4, 5, 8, 9, 13, 16):
        k, n, m = 48, 48, 4
        tr = rng.integers(-32768, 32768, size=(k // 16, n // 16, 8 * k2), dtype=np.int16)
        for scale_bf16 in (False, True):
            su = f32_array_to_bf16_u16(rng.uniform(0.5, 1.5, size=(k,)).astype(np.float32)) if scale_bf16 else f32_array_to_f16_u16(rng.uniform(0.5, 1.5, size=(k,)).astype(np.float32))
            sv = f32_array_to_bf16_u16(rng.uniform(0.5, 1.5, size=(n,)).astype(np.float32)) if scale_bf16 else f32_array_to_f16_u16(rng.uniform(0.5, 1.5, size=(n,)).astype(np.float32))
            x = f32_array_to_f16_u16((rng.standard_normal((m, k)) * 0.5).astype(np.float32))
            bias = f32_array_to_f16_u16((rng.standard_normal((n,)) * 0.1).astype(np.float32))

            y_gemv = utq1_gemv_cpu(tr, su, sv, x, k2, scale_bf16=scale_bf16, out_fmt=OUT_F16, bias=bias)
            y_h16 = utq1_prefill_h16_cpu(tr, su, sv, x, k2, scale_bf16=scale_bf16, out_fmt=OUT_F16, bias=bias)
            diff = np.max(np.abs(u16_to_f32_array(y_gemv, False) - u16_to_f32_array(y_h16, False)))
            assert diff < 0.02, f"GEMV vs H16 diverged at k2={k2}, scale_bf16={scale_bf16}: max_diff={diff}"


def test_moe_mixed_rates_split_gate_up_and_activations():
    """Verify MoE mixed per-expert k2, split K_gate != K_up, invalid slots, and all 3 activation modes."""
    rng = np.random.default_rng(77)
    h, inter = 64, 48
    experts = []
    for kg, ku, kd, sbf in ((5, 8, 4, False), (9, 13, 16, True)):
        exp = {}
        for role, kp, np_d, rk2 in (("gate", h, inter, kg), ("up", h, inter, ku), ("down", inter, h, kd)):
            tr = rng.integers(-32768, 32768, size=(kp // 16, np_d // 16, 8 * rk2), dtype=np.int16)
            su = f32_array_to_bf16_u16(np.ones((kp,), dtype=np.float32)) if sbf else f32_array_to_f16_u16(np.ones((kp,), dtype=np.float32))
            sv = f32_array_to_bf16_u16(np.ones((np_d,), dtype=np.float32)) if sbf else f32_array_to_f16_u16(np.ones((np_d,), dtype=np.float32))
            exp[role] = {"trellis": tr, "su": su, "sv": sv, "k2": rk2, "scale_bf16": sbf}
        experts.append(exp)

    x = f32_array_to_f16_u16((rng.standard_normal((2, h)) * 0.25).astype(np.float32))
    ids = np.array([[0, 1], [-1, 0]], dtype=np.int32)
    w = np.array([[0.7, 0.3], [0.5, 0.0]], dtype=np.float32)  # row 1 has invalid expert + zero weight -> exact 0!
    for act in (ACT_SILU, ACT_GELU_TANH, ACT_RELU2):
        out = utq1_moe_cpu(experts, x, ids, w, x_bf16=False, w_fmt=2, act_kind=act, clamp_limit=7.0)
        out_f32 = u16_to_f32_array(out, False)
        assert np.all(np.isfinite(out_f32))
        assert np.all(out_f32[1] == 0.0), "Row with only invalid/zero-weight slots must be exactly 0"


def test_metal_msl_static_invariants():
    """Static lint on metal/utq1_kernels.metal & mlx_backend.py for MSL 3.1+ compliance."""
    metal_text = METAL_SRC.read_text(encoding="utf-8")
    mlx_text = MLX_SRC.read_text(encoding="utf-8")

    # Strip comments before checking for forbidden FP64 `double` or non-existent `precise::fma`
    def strip_comments(src: str) -> str:
        src = re.sub(r"//.*", "", src)
        src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
        return src

    clean_metal = strip_comments(metal_text)
    assert not re.search(r"\bdouble\b", clean_metal), "MSL does not support FP64 `double`!"
    assert "precise::fma" not in clean_metal, "Use metal::fma (not non-standard precise::fma)"
    assert "precise::fma" not in mlx_text
    assert "0x83DCD12Du" in clean_metal
    assert "0x16EEu" in clean_metal and "0xC131u" in clean_metal and "0x6400u" in clean_metal
    assert "simdgroup_half8x8" in clean_metal and "simdgroup_float8x8" in clean_metal
    assert "simdgroup_half8x8" in mlx_text and "simdgroup_float8x8" in mlx_text
    assert "#pragma METAL fp contract(off)" in metal_text
    assert "#pragma METAL fp contract(off)" in mlx_text
    assert "utq1_moe_prefill_role_mma" in metal_text
    assert "utq1_mlx_moe_prefill_role_mma_" in mlx_text
    host_text = HOST_SRC.read_text(encoding="utf-8")
    assert "#ifdef PQX_METAL_BUILD_CLI" in host_text
    assert "pqx_metal_h16_epilogue_isolated" in host_text
    assert "mlx>=0.33.0" in PYPROJECT.read_text(encoding="utf-8")


def test_h16_nan_payload_preservation():
    """Verify utq1_h16_elem preserves NaN sign + top payload bits matching utq_d2n<P, BIAS>."""
    import struct

    pos_qnan = struct.unpack("<f", struct.pack("<I", 0x7FC01234))[0]
    neg_qnan = struct.unpack("<f", struct.pack("<I", 0xFFC55000))[0]

    # F16: eb=5, p=10, bias=15 -> payload = (mantissa23 >> 13)
    assert utq1_h16_elem(pos_qnan, 1.0, 0, 5, 10, 15) == (0x7E00 | ((0x00401234) >> 13))
    assert utq1_h16_elem(neg_qnan, 1.0, 0, 5, 10, 15) == (0xFE00 | ((0x00455000) >> 13))
    # BF16: eb=8, p=7, bias=127 -> payload = (mantissa23 >> 16)
    assert utq1_h16_elem(neg_qnan, 1.0, 0, 8, 7, 127) == (0xFFC0 | ((0x00455000) >> 16))
    # F32: preserves full sign + quiet bit + 23-bit payload
    assert utq1_h16_elem(neg_qnan, 1.0, 0, 8, 23, 127) == 0xFFC55000
    # Inf * 0.0 -> canonical positive qNaN
    assert utq1_h16_elem(float("inf"), 0.0, 0, 5, 10, 15) == 0x7E00
    assert utq1_h16_elem(float("inf"), 0.0, 0, 8, 7, 127) == 0x7FC0


def test_moe_predicate_cody_waite_and_h16_prefill():
    """Verify frozen MoE H16 predicate, Cody-Waite SiLU edge points, and Mode H16 prefill parity."""
    assert not utq1_moe_is_h16(8, 2, 2)    # M <= 8 -> Mode F32
    assert not utq1_moe_is_h16(9, 2, 5)    # 18 <= 20 -> Mode F32
    assert utq1_moe_is_h16(9, 2, 4)        # M > 8 and 18 > 16 -> Mode H16

    # Cody-Waite SiLU edge invariants: saturation for g >= 0x41851592 (~16.6355), subnormal -> g*0.5
    assert _utq1_moe_silu_scalar(20.0) == 20.0
    assert _utq1_moe_silu_scalar(0.0) == 0.0
    assert abs(_utq1_moe_silu_scalar(1.0) - (1.0 / (1.0 + math.exp(-1.0)))) < 1e-6

    rng = np.random.default_rng(123)
    h, inter = 64, 48
    experts = []
    for kg, ku, kd, sbf in ((4, 5, 8, False), (7, 9, 6, True), (11, 12, 10, False), (13, 14, 16, True)):
        exp = {}
        for role, kp, np_d, rk2 in (("gate", h, inter, kg), ("up", h, inter, ku), ("down", inter, h, kd)):
            tr = rng.integers(-32768, 32768, size=(kp // 16, np_d // 16, 8 * rk2), dtype=np.int16)
            su = f32_array_to_bf16_u16(np.ones((kp,), dtype=np.float32)) if sbf else f32_array_to_f16_u16(np.ones((kp,), dtype=np.float32))
            sv = f32_array_to_bf16_u16(np.ones((np_d,), dtype=np.float32)) if sbf else f32_array_to_f16_u16(np.ones((np_d,), dtype=np.float32))
            exp[role] = {"trellis": tr, "su": su, "sv": sv, "k2": rk2, "scale_bf16": sbf}
        experts.append(exp)

    # M=18, topk=2, E=4 -> Mode H16 prefill
    x = f32_array_to_f16_u16((rng.standard_normal((18, h)) * 0.25).astype(np.float32))
    ids = rng.integers(0, 4, size=(18, 2), dtype=np.int32)
    ids[0, :] = [-1, 99]  # completely inactive row -> exact 0
    w = rng.uniform(0.2, 0.8, size=(18, 2)).astype(np.float32)
    for act in (ACT_SILU, ACT_GELU_TANH, ACT_RELU2):
        out = utq1_moe_cpu(experts, x, ids, w, x_bf16=False, w_fmt=2, act_kind=act, clamp_limit=7.0 if act == ACT_SILU else 0.0)
        out_f32 = u16_to_f32_array(out, False)
        assert np.all(np.isfinite(out_f32))
        assert np.all(out_f32[0] == 0.0)


def test_encode_bias_for_metal_wire_semantics():
    """Verify bias encoding preserves IEEE-754 bit patterns instead of float->int truncation."""
    b_f16 = np.array([1.0, -2.5, 0.0], dtype=np.float16)
    enc_f16 = encode_bias_for_metal(b_f16, OUT_F16)
    assert enc_f16.dtype == np.dtype("<u2")
    assert enc_f16.tolist() == [0x3C00, 0xC100, 0x0000]  # 1.0 in F16 is 0x3C00, NEVER 1!

    enc_bf16 = encode_bias_for_metal(b_f16, OUT_BF16)
    assert enc_bf16.tolist() == [0x3F80, 0xC020, 0x0000]

    enc_f32 = encode_bias_for_metal(np.array([0x3F80, 0xC020], dtype=np.uint16), OUT_F32, bias_dtype="BF16")
    assert enc_f32.dtype == np.dtype("<f4")
    assert enc_f32.tolist() == [1.0, -2.5]

    with pytest.raises(ValueError, match="Ambiguous uint16 bias"):
        encode_bias_for_metal(np.array([0x3C00], dtype=np.uint16), OUT_F32)


def test_encode_scale_for_metal_preserves_f16_bits():
    """Verify FP16 scale vectors preserve exact IEEE-754 bit patterns (never numeric cast to uint16)."""
    s_f16 = np.array([1.0, 0.5, 2.0], dtype=np.float16)
    got = encode_scale_for_metal(s_f16, 3, scale_bf16=False)
    assert got.dtype == np.dtype("<u2")
    assert got.tolist() == [0x3C00, 0x3800, 0x4000]

    s_bf16 = np.array([0x3F80, 0x3F00, 0x4000], dtype=np.uint16)
    assert encode_scale_for_metal(s_bf16, 3, scale_bf16=True).tolist() == [0x3F80, 0x3F00, 0x4000]

    with pytest.raises(ValueError, match="raw uint16"):
        encode_scale_for_metal(s_f16, 3, scale_bf16=True)


def test_msl31_strict_cpp14_and_k2_specializations():
    """Verify MSL 3.1 sources contain zero C++17 `if constexpr` extensions and retain K2 templates."""
    from pathlib import Path

    pkg_root = Path(__file__).resolve().parent.parent
    metal_src = (pkg_root / "metal" / "utq1_kernels.metal").read_text()
    mlx_src = (pkg_root / "pqx_metal" / "mlx_backend.py").read_text()
    for name, src in (("utq1_kernels.metal", metal_src), ("mlx_backend.py", mlx_src)):
        assert "if constexpr" not in src, f"C++17 `if constexpr` breaks strict MSL 3.1 -Werror in {name}"
        assert "struct Utq1SpanLoader" in src, f"Missing compile-time K2 Utq1SpanLoader in {name}"
        assert "struct Utq1SpanWin" in src, f"Missing compile-time K2 Utq1SpanWin in {name}"
    assert "union Utq1PrefillMmaSmem" in metal_src and "uint4 t[8][16];" in metal_src
    assert "union Utq1PrefillMmaSmem" in mlx_src and "uint4 t[8][K2];" in mlx_src
    assert "union Utq1MoeMmaSmem" in metal_src
    assert "union Utq1MoeBaseSmem" in mlx_src


def test_zero_xcode_runtime_safe_math_host_contract():
    """Verify ObjC++ host supports zero-Xcode runtime safe-math compilation and has no stray ksplit."""
    from pathlib import Path
    import re

    pkg_root = Path(__file__).resolve().parent.parent
    host_src = (pkg_root / "metal" / "pqx_metal_host.mm").read_text()
    assert "newLibraryWithSource:" in host_src
    assert "MTLMathModeSafe" in host_src
    assert "MTLMathFloatingPointFunctionsPrecise" in host_src
    assert "fastMathEnabled = NO" in host_src
    for fn_name in ("pqx_metal_prefill_mma", "pqx_metal_prefill_mps"):
        m = re.search(rf"int {fn_name}\([^)]*\)\s*\{{.*?\n\}}", host_src, flags=re.S)
        assert m is not None, f"Missing {fn_name} in pqx_metal_host.mm"
        assert "ksplit" not in m.group(0), f"Undeclared `ksplit` found inside {fn_name}"


def test_qwen3_mlx_tokenizers_v1_and_async_decode():
    """Verify Qwen3 runner handles HuggingFace tokenizers>=1.0 `.compile()` and async decode lookahead."""
    from pathlib import Path

    pkg_root = Path(__file__).resolve().parent.parent
    q3_src = (pkg_root / "pqx_metal" / "qwen3_mlx.py").read_text()
    assert 'hasattr(tok, "compile")' in q3_src
    assert "mx.async_eval" in q3_src


def test_subnormal_and_gelu_association_invariants():
    """Verify subnormal-flush guards, adversarial subnormal CPU math, and gelu_tanh association."""
    from pqx_metal.reference import _moe_act_f32

    metal_src = METAL_SRC.read_text(encoding="utf-8")
    mlx_src = MLX_SRC.read_text(encoding="utf-8")
    for name, src in (("utq1_kernels.metal", metal_src), ("mlx_backend.py", mlx_src)):
        assert "utq1_ldexp_pos_exact" in src, f"Missing utq1_ldexp_pos_exact in {name}"
        assert "utq1_fadd_ieee" in src, f"Missing utq1_fadd_ieee in {name}"
        assert "((0.044715f * gv) * gv) * gv" in src, f"Unaligned gelu_tanh association in {name}"

    # Adversarial subnormal vector: x = 2^-20, su = 2^-110, sv = 2^110 => q = 2^-130 (FP32 subnormal)
    rng = np.random.default_rng(2026)
    k, n, k2 = 64, 64, 8
    tr = rng.integers(-32768, 32768, size=(k // 16, n // 16, 8 * k2), dtype=np.int16)
    x_bf = f32_array_to_bf16_u16(np.full((1, k), 2.0**-20, dtype=np.float32))
    su_bf = f32_array_to_bf16_u16(np.full((k,), 2.0**-110, dtype=np.float32))
    sv_bf = f32_array_to_bf16_u16(np.full((n,), 2.0**110, dtype=np.float32))
    y_gemv = utq1_gemv_cpu(tr, su_bf, sv_bf, x_bf, k2, x_bf16=True, scale_bf16=True, out_fmt=OUT_F32)
    y_h16 = utq1_prefill_h16_cpu(tr, su_bf, sv_bf, x_bf, k2, x_bf16=True, scale_bf16=True, out_fmt=OUT_F32)
    assert np.all(np.isfinite(y_gemv)) and float(np.max(np.abs(y_gemv))) > 1e-7
    rel = float(np.max(np.abs(y_gemv - y_h16)) / np.max(np.abs(y_gemv)))
    assert rel < 1e-3, f"Subnormal GEMV vs H16 relative mismatch too large: {rel}"

    # Verify gelu_tanh reference matches left-to-right CUDA/ROCm inner term association
    gv = np.array([-2.345, -0.125, 0.777, 3.14159], dtype=np.float32)
    uv = np.array([1.25, -0.5, 2.0, 0.375], dtype=np.float32)
    got = _moe_act_f32(gv, uv, ACT_GELU_TANH, 0.0)
    c3 = (((np.float32(0.044715) * gv).astype(np.float32) * gv).astype(np.float32) * gv).astype(np.float32)
    t = np.tanh((np.float32(0.7978845608028654) * (gv + c3).astype(np.float32)).astype(np.float32)).astype(np.float32)
    exp = (((np.float32(0.5) * gv).astype(np.float32) * (np.float32(1.0) + t).astype(np.float32)).astype(np.float32) * uv).astype(np.float32)
    assert np.array_equal(got.view(np.uint32), exp.view(np.uint32))


def test_perf_and_persistent_c_abi_contracts():
    """Verify Metal 4 MPP probe, on-device MoE routing, and persistent C ABI handle contracts."""
    from pqx_metal.mps_backend import (
        PqxMetalLinearPlan,
        PqxMetalMoePlan,
        alloc_page_aligned_array,
    )

    hdr_path = ROOT_DIR / "metal" / "pqx_metal.h"
    assert hdr_path.exists(), "Missing public C ABI header metal/pqx_metal.h"
    hdr_src = hdr_path.read_text(encoding="utf-8")
    host_src = HOST_SRC.read_text(encoding="utf-8")
    mlx_src = MLX_SRC.read_text(encoding="utf-8")

    for sym in (
        "pqx_metal_linear_plan_create",
        "pqx_metal_linear_plan_is_zero_copy",
        "pqx_metal_linear_plan_run",
        "pqx_metal_linear_plan_destroy",
        "pqx_metal_moe_plan_create",
        "pqx_metal_moe_plan_is_zero_copy",
        "pqx_metal_moe_plan_run",
        "pqx_metal_moe_plan_destroy",
    ):
        assert sym in hdr_src, f"Missing {sym} in metal/pqx_metal.h"
        assert sym in host_src, f"Missing {sym} in metal/pqx_metal_host.mm"

    assert "newBufferWithBytesNoCopy" in host_src
    assert "has_metal4_mpp_mlx" in mlx_src
    assert "utq1_mlx_prefill_mpp_" in mlx_src
    assert "utq1_mlx_moe_route_plan" in mlx_src
    # On-device MoE routing must not contain the old host sync np.asarray(ids_i32)
    assert "np.asarray(ids_i32" not in mlx_src

    # Verify page-aligned array allocator works on Linux and macOS
    arr = np.arange(1024, dtype=np.int16).reshape(32, 32)
    aligned = alloc_page_aligned_array(arr, page_size=4096)
    assert aligned.ctypes.data % 4096 == 0
    assert aligned.flags.c_contiguous
    assert np.array_equal(aligned, arr)
    assert PqxMetalLinearPlan is not None and PqxMetalMoePlan is not None


def test_plan_locking_immutability_and_no_copy():
    """Verify plan RLock serialization, read-only metadata, and copy/pickle rejection."""
    import concurrent.futures
    import copy
    import ctypes
    import pickle
    import threading
    from types import SimpleNamespace

    from pqx_metal.mps_backend import PqxMetalLinearPlan, PqxMetalMoePlan

    class _FakeLib:
        def __init__(self):
            self.guard = threading.Lock()
            self.in_flight = 0
            self.overlap_detected = False
            self.run_after_destroy = False
            self.destroyed_linear = 0
            self.destroyed_moe = 0
            self.run_linear_calls = 0
            self.run_moe_calls = 0

        def pqx_metal_linear_plan_is_zero_copy(self, _h):
            return 1

        def pqx_metal_moe_plan_is_zero_copy(self, _h):
            return 1

        def pqx_metal_linear_plan_run(self, _h, _x, _out, _m, _x_bf16, _mode, _ksplit):
            with self.guard:
                if self.destroyed_linear > 0:
                    self.run_after_destroy = True
                if self.in_flight != 0:
                    self.overlap_detected = True
                self.in_flight += 1
                self.run_linear_calls += 1
            # Yield briefly to expose any unsynchronized concurrent caller
            threading.Event().wait(0.0005)
            with self.guard:
                self.in_flight -= 1
            return 0

        def pqx_metal_linear_plan_destroy(self, _h):
            with self.guard:
                if self.in_flight != 0:
                    self.overlap_detected = True
                self.destroyed_linear += 1

        def pqx_metal_moe_plan_run(self, _h, _x, _ids, _w, _out, _m, _topk, _x_bf16, _w_fmt):
            with self.guard:
                if self.destroyed_moe > 0:
                    self.run_after_destroy = True
                if self.in_flight != 0:
                    self.overlap_detected = True
                self.in_flight += 1
                self.run_moe_calls += 1
            threading.Event().wait(0.0005)
            with self.guard:
                self.in_flight -= 1
            return 0

        def pqx_metal_moe_plan_destroy(self, _h):
            with self.guard:
                if self.in_flight != 0:
                    self.overlap_detected = True
                self.destroyed_moe += 1

    fake = _FakeLib()
    owner = SimpleNamespace(_lib=fake)
    lin = PqxMetalLinearPlan(
        owner, ctypes.c_void_p(0x1000),
        k=32, n=16, k2=8, scale_bf16=False, out_fmt=OUT_F16, backing_refs=(),
    )
    moe = PqxMetalMoePlan(
        owner, ctypes.c_void_p(0x2000),
        hidden_size=32, intermediate_size=16, num_experts=2, num_roles=3,
        act_kind=ACT_SILU, clamp_limit=0.0, backing_refs=(),
    )

    # P0-2: shallow copy, deep copy, and pickle must fail closed with TypeError
    for plan in (lin, moe):
        with pytest.raises(TypeError):
            copy.copy(plan)
        with pytest.raises(TypeError):
            copy.deepcopy(plan)
        with pytest.raises(TypeError):
            pickle.dumps(plan)

    # P0-2: creation-time metadata must be read-only @property
    for attr, val in (("in_features", 64), ("out_features", 64), ("k2", 16), ("scale_bf16", True), ("out_fmt", OUT_F32)):
        with pytest.raises(AttributeError):
            setattr(lin, attr, val)
    for attr, val in (
        ("hidden_size", 64), ("intermediate_size", 64), ("num_experts", 8),
        ("num_roles", 2), ("act_kind", ACT_RELU2), ("clamp_limit", 1.0),
    ):
        with pytest.raises(AttributeError):
            setattr(moe, attr, val)

    # P0-1: concurrent run() + close() never overlaps destroy with run, never runs after destroy, destroys once
    x_dummy = np.zeros((2, 32), dtype=np.uint16)
    ids_dummy = np.zeros((2, 1), dtype=np.int32)
    w_dummy = np.ones((2, 1), dtype=np.float32)

    def _lin_worker(idx: int):
        if idx == 6:
            lin.close()
            return
        try:
            lin.run(x_dummy)
        except RuntimeError:
            pass

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(_lin_worker, range(12)))
    lin.close()
    assert not fake.overlap_detected
    assert not fake.run_after_destroy
    assert fake.destroyed_linear == 1
    assert lin.closed

    def _moe_worker(idx: int):
        if idx == 6:
            moe.close()
            return
        try:
            moe.run(x_dummy, ids_dummy, w_dummy)
        except RuntimeError:
            pass

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(_moe_worker, range(12)))
    moe.close()
    assert not fake.overlap_detected
    assert not fake.run_after_destroy
    assert fake.destroyed_moe == 1
    assert moe.closed


def test_host_and_kernel_contracts():
    """Static safety and precision contract audit across Metal, ObjC++, and MLX sources."""
    metal_src = METAL_SRC.read_text(encoding="utf-8")
    host_src = HOST_SRC.read_text(encoding="utf-8")
    mlx_src = MLX_SRC.read_text(encoding="utf-8")

    # P0-1 / P0-3 / P1-4 / P1-6 in pqx_metal_host.mm
    assert "std::shared_ptr<PqxMetalContext> g_ctx;" in host_src
    assert "std::mutex g_ctx_mtx;" in host_src
    assert "std::shared_ptr<PqxMetalContext> ctx;" in host_src
    assert "std::mutex mtx;" in host_src
    assert "weight_is_zero_bits" in host_src
    assert "read_weight_f32" not in host_src
    assert "g_ctx.pipelines.clear()" not in host_src  # construct-then-publish: never clobber live g_ctx on failed init
    assert "catch (...)" in host_src

    # P1-1 / P1-2 / P1-3 in both metal/utq1_kernels.metal and pqx_metal/mlx_backend.py
    for name, src in (("utq1_kernels.metal", metal_src), ("mlx_backend.py", mlx_src)):
        assert "utq1_pair_needs_ieee" in src, f"Missing utq1_pair_needs_ieee in {name}"
        assert "utq1_accum_rows_qtr_ieee" in src, f"Missing utq1_accum_rows_qtr_ieee in {name}"
        assert "utq1_accum_1row_qtr_ieee" in src, f"Missing utq1_accum_1row_qtr_ieee in {name}"
        assert "(ug & 0x7F800000u) <= 0x01000000u" in src, f"Missing P1-3 SiLU <= 0x01000000u guard in {name}"
        assert "utq1_fmul_ieee(0.5f, gv)" in src, f"Missing P1-3 GELU-tanh utq1_fmul_ieee(0.5f, gv) in {name}"
        assert "(ug & 0x7F800000u) <= 0x31800000u" in src, f"Missing P1-3 GELU-tanh tiny-g shortcut in {name}"
        assert "utq1_scaled_q_ieee" not in src, f"Stale P1-2 erow helper utq1_scaled_q_ieee remained in {name}"

    # P2-1 / P3-1 in pqx_metal/mlx_backend.py
    assert "for (uint e_base = 0u;" in mlx_src
    assert "(cnt + 31u) >> 5u" in mlx_src
    assert "_check_mlx_grid_i32" in mlx_src
    assert "utq1_prefill_mma_mlx" not in mlx_src
    assert "utq1_prefill_dequant_matmul_mlx" not in mlx_src


def test_adversarial_subnormal_cpu_oracle_and_elemwise_comparator():
    """Verify exact CPU math for adversarial subnormal cases and strict elementwise zero-erasure check."""
    from pqx_metal.validate_m5 import _compare_subnorm_elemwise

    # P1-1 mixed-magnitude cancellation: x=[+1, -1, 2^-20], su=[1, 1, 2^-110], sv=2^110 on zero trellis (C(0) = -1.5068359375)
    tr0 = np.zeros((2, 1, 64), dtype=np.int16)
    su1 = np.ones((32,), dtype=np.float32)
    su1[16] = np.float32(2.0**-110)
    sv1 = np.full((16,), 2.0**110, dtype=np.float32)
    x1 = np.zeros((1, 32), dtype=np.float32)
    x1[0, 0], x1[0, 1], x1[0, 16] = 1.0, -1.0, np.float32(2.0**-20)
    y_p11 = utq1_gemv_cpu(
        tr0, f32_array_to_bf16_u16(su1), f32_array_to_bf16_u16(sv1),
        f32_array_to_bf16_u16(x1), 8, x_bf16=True, scale_bf16=True, out_fmt=OUT_F32,
    )
    exp_p11 = np.float32(math.ldexp(-1.5068359375, -20))
    assert np.all(y_p11 == exp_p11)

    # P1-2 exact 2^-149 rounding boundary: Mode F32 -> -2^-28; Mode H16 -> -1.5068359375 * 2^-29
    su2 = np.ones((32,), dtype=np.float32)
    su2[0] = np.float32(2.0**-110)
    sv2 = np.full((16,), 2.0**120, dtype=np.float32)
    x2 = np.zeros((1, 32), dtype=np.float32)
    x2[0, 0] = np.float32(2.0**-39)
    y_p12_f32 = utq1_gemv_cpu(
        tr0, f32_array_to_bf16_u16(su2), f32_array_to_bf16_u16(sv2),
        f32_array_to_bf16_u16(x2), 8, x_bf16=True, scale_bf16=True, out_fmt=OUT_F32,
    )
    y_p12_h16 = utq1_prefill_h16_cpu(
        tr0, f32_array_to_bf16_u16(su2), f32_array_to_bf16_u16(sv2),
        f32_array_to_bf16_u16(x2), 8, x_bf16=True, scale_bf16=True, out_fmt=OUT_F32,
    )
    assert np.all(y_p12_f32 == np.float32(-(2.0**-28)))
    assert np.all(y_p12_h16 == np.float32(math.ldexp(-1.5068359375, -29)))

    # P1-5: _compare_subnorm_elemwise MUST fail if even 1 small nonzero element is flushed to 0!
    exp_vec = np.array([1.0e4, 1.0e-5, 2.0], dtype=np.float32)
    flushed_one = np.array([1.0e4, 0.0, 2.0], dtype=np.float32)
    ok_flush, _, _ = _compare_subnorm_elemwise(flushed_one, exp_vec, OUT_F32, 1e-4)
    assert not ok_flush, "Elementwise comparator must reject single nonzero->zero erasure"

    ok_exact_pass, _, _ = _compare_subnorm_elemwise(exp_vec.copy(), exp_vec, OUT_F32, 1e-4, require_exact_bits=True)
    assert ok_exact_pass
    perturbed = exp_vec.copy()
    perturbed[0] = np.nextafter(perturbed[0], np.float32(np.inf))
    ok_exact_fail, _, _ = _compare_subnorm_elemwise(perturbed, exp_vec, OUT_F32, 1e-4, require_exact_bits=True)
    assert not ok_exact_fail, "require_exact_bits=True must reject 1-ULP difference"

    ok_empty, _, _ = _compare_subnorm_elemwise(np.array([], dtype=np.float32), np.array([], dtype=np.float32), OUT_F32, 1e-4)
    assert not ok_empty


def test_mlx_grid_i32_guard():
    """Verify _check_mlx_grid_i32 rejects signed 32-bit overflow grids."""
    from pqx_metal.mlx_backend import _check_mlx_grid_i32

    _check_mlx_grid_i32(0x7FFFFFFF, 1, 1, op="ok_edge")
    with pytest.raises(ValueError, match="32-bit"):
        _check_mlx_grid_i32((1 << 23) * 256, 1, 1, op="overflow_x")
    with pytest.raises(ValueError, match="32-bit"):
        _check_mlx_grid_i32(256, 0x80000000, 1, op="overflow_y")
    with pytest.raises(ValueError, match="32-bit"):
        _check_mlx_grid_i32(0, 1, 1, op="zero_x")
