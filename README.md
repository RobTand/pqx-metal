# `pqx-metal`

Native Apple Silicon (**M1 / M2 / M3 / M4 / M5**) Unified Memory (UMA) Metal and MLX runtime for **PQX v1.0 URTQ** (wire token `utq1`) unrotated cubic trellis checkpoints across all **12 normative bitrates** (`2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 8.0` bpw).

## Install

```bash
# Track 1 (MLX — zero Xcode required on Apple Silicon macOS):
pip install "pqx-metal[mlx]"

# Track 2 (PyTorch MPS / standalone Objective-C++ Metal bridge):
pip install "pqx-metal[mps]"
```

## Architecture

- **Zero rotation, zero intermediate weight buffers on decode:** `utq1_gemv` streams packed 16-bit trellis tiles directly from Unified Memory with coalesced `uint4` loads, decodes all 12 rates inline in registers via native IEEE-754 `half2` FMA (`utq1_cw2`), scales by `(su, sv)`, accumulates in FP32, and supports auto split-K (`utq1_splitk_reduce`) for narrow projections.
- **DAZ/FTZ-Proof FP32 Subnormal Protection:** Apple GPUs flush FP32 subnormals on input and output (`DAZ + FTZ`) even under safe-math compilation flags. Both `metal/utq1_kernels.metal` and `pqx_metal/mlx_backend.py` execute an unguarded fast path on safe rows (gated by the integer exponent safety predicate `utq1_pair_needs_ieee`) and fall back to exact IEEE-754 soft-float arithmetic (`utq1_accum_rows_qtr_ieee`, `utq1_accum_1row_qtr_ieee`, `utq1_fmul_ieee`, `utq1_fadd_ieee`) on rows containing subnormal or near-subnormal `(x, su)` pairs. FP16-activation x FP16-scale leaves (`subnorm_guard=False`) run completely unguarded at full decode bandwidth.
- **Apple Silicon Prefill Tiers (Metal 4 Neural Accelerators, Double-Pumped MMA, and MPS):**
  - `mode="mpp"` (default via `prefill_mode="auto"` on Metal 4 GPUs, runtime-probed with `has_metal4_mpp_mlx()`): coalesced `utq1_dequant_nk` + Metal 4 MPP `matmul2d` (`half x half -> float`, `execution_simdgroups<4>`) with a fused in-register exact Mode H16 epilogue. Automatically falls back to `dequant_matmul` / `mma` on pre-Metal-4 Macs (M1-M4).
  - `mode="mma"`: double-pumped 8-SIMD-group `simdgroup_half8x8 -> simdgroup_float8x8` MMA using an 8 KiB union threadgroup memory layout (`Utq1PrefillMmaSmem`), exact Mode H16 row-exponent scaling, and a zero-FP64 exact 48-bit integer RNE epilogue (`utq1_h16_exact_finite`).
  - `mode="dequant_matmul"` (MLX) / `pqx_metal_prefill_mps` (Objective-C++): coalesced `[N, K]` FP16 dequantization into `mx.matmul` or bounded-strip `MPSMatrixMultiplication` + exact Mode H16 epilogue.
- **Fused UMA MoE (`Utq1MoE` & `pqx_metal_moe_plan_*`):** Offset-based packed expert slab supporting per-expert mixed bitrates and split `K_gate != K_up` with exact Cody-Waite SwiGLU (pre-SiLU clamp), GELU-tanh, and ReLU2. Mode F32 handles decode (`M <= 8` or `M*topk <= 4*E`); Mode H16 grouped-expert MMA handles dense prefill (`M > 8` and `M*topk > 4*E`). Track 1 MLX runs 100% on-device GPU routing and 256-expert-strip prefix-sum chunk planning with zero host syncs.
- **Dual Host Tracks & Persistent C ABI Plan Handles (`metal/pqx_metal.h`):**
  1. **Track 1 — MLX (`pqx_metal/mlx_backend.py`, requires `mlx>=0.33.0`):** Zero-Xcode `mx.fast.metal_kernel` kernels, `Utq1Linear` / `Utq1MoE` (`mlx.nn.Module`), and `Qwen3Utq1Model` (`pqx_metal/qwen3_mlx.py`).
  2. **Track 2 — Standalone Objective-C++ / Metal (`metal/` + `pqx_metal/mps_backend.py`):** Compiles cleanly with `-Wall -Wextra -Werror` (offline `xcrun metal` when Xcode is installed, or runtime safe-math `MTLDevice.newLibraryWithSource:` with Command Line Tools only), exposing thread-safe persistent weight-plan handles (`PqxMetalLinearPlan`, `PqxMetalMoePlan`) with optional 16 KiB page-aligned UMA zero-copy (`newBufferWithBytesNoCopy`).

## Hardware Validation on Apple Silicon

```bash
# Run full hardware oracle verification (all 12 rates, H16 edges, adversarial subnormals,
# Metal 4 MPP, persistent C ABI plans, and MoE F32/H16) + microbenchmarks:
./run_m5_validation.sh

# Run live greedy generation + tok/s & UMA GB/s on a PQX v1.0 URTQ checkpoint:
./run_m5_validation.sh --model /path/to/urtq-checkpoint --max-tokens 64

# MLX-only (no Xcode / Command Line Tools required):
./run_m5_validation.sh --skip-xcode
```

## Verified Apple M5 Pro Benchmarks (18 CPU / 20 GPU, 64 GB UMA, Metal 4)

| Benchmark / Verification | Result | Notes |
| --- | --- | --- |
| Canonical 65,536-state codeword sweep & 12/12 rates (`2.0..8.0` bpw) | **100% PASS** | 0-bit mismatch on 65,536-state sweep and H16 epilogue edge cases; all 12/12 rates pass across MLX, MPP, and C ABI |
| Adversarial FP32 subnormal suite (8 dense + 4 MoE, strict elementwise) | **100% PASS** | `0.00e+00` relative error across mixed-magnitude cancellation, exact `2^-149` rounding, split-K, and MoE subnormal routing |
| `Qwen3-4B-4bit-URTQ` decode (`M=1`, 64 tokens) | **55.88-60.02 tok/s** | Zero overhead on FP16 leaves (`subnorm_guard=False`); 2.79x vs FP16 |
| `Qwen3-4B-4bit-URTQ` prefill (`M=128 / 512 / 2048`, `mpp`) | **1,256.9 / 2,365.6 / 2,595.3 tok/s** | 2.41x / 4.09x / 4.68x vs `mma`; matching first-token argmax |
| Dense `4096x4096` (`4.5 bpw`, `M=2048`) & `2560x9728` (`4.0 bpw`, `M=2048`) | **23.03 / 23.34 TFLOP/s** | Metal 4 MPP + fused H16 epilogue (`0.00e+00` max diff vs `dequant_matmul`) |
| Persistent C ABI `PqxMetalLinearPlan` / `PqxMetalMoePlan` (`zero_copy=True`) | **3.82x-7.41x** | 16 KiB aligned zero-copy UMA slabs; bit-exact vs one-shot calls |

## License

MIT — see [LICENSE](LICENSE).
