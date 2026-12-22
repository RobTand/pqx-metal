#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# One-command Apple Silicon (M1 / M2 / M3 / M4 / M5 Pro) validation & benchmark script for pqx-metal.
#
# Usage:
#   ./run_m5_validation.sh
#   ./run_m5_validation.sh --model /path/to/qwen3-4b-4bit-utq1
#   ./run_m5_validation.sh --skip-mlx        # Standalone xcrun metal CLI only
#   ./run_m5_validation.sh --skip-xcode      # MLX mx.fast.metal_kernel only (no Xcode CLI tools required)

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

MODEL_PATH=""
SKIP_MLX=0
SKIP_XCODE=0
MAX_TOKENS=64

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)
      if [[ $# -lt 2 ]]; then echo "Missing value for --model" >&2; exit 2; fi
      MODEL_PATH="$2"; shift 2 ;;
    --max-tokens)
      if [[ $# -lt 2 ]]; then echo "Missing value for --max-tokens" >&2; exit 2; fi
      MAX_TOKENS="$2"; shift 2 ;;
    --skip-mlx) SKIP_MLX=1; shift ;;
    --skip-xcode) SKIP_XCODE=1; shift ;;
    -h|--help)
      sed -n '2,12p' "$0"
      exit 0
      ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ "$SKIP_XCODE" -eq 1 && "$SKIP_MLX" -eq 1 ]]; then
  echo "ERROR: Cannot specify both --skip-xcode and --skip-mlx (zero validation tracks enabled)." >&2
  exit 2
fi

echo "================================================================"
echo "  pqx-metal Apple Silicon UTQ1 Hardware Validation & Benchmark  "
echo "================================================================"
echo "Host:   $(uname -m) / macOS $(sw_vers -productVersion 2>/dev/null || echo unknown)"
echo "Chip:   $(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo unknown)"
echo "Memory: $(( $(sysctl -n hw.memsize 2>/dev/null || echo 0) / 1073741824 )) GB Unified Memory"
echo ""

COMPLETED_ORACLES=0

# 1. Track 2: Standalone Metal ObjC++ CLI & dylib (offline xcrun metal if present, else runtime safe-math newLibraryWithSource:)
if [[ "$SKIP_XCODE" -eq 0 ]]; then
  if ! xcrun -sdk macosx --find clang++ >/dev/null 2>&1; then
    echo "ERROR: Standalone Metal build requires Apple Command Line Tools (clang++)." >&2
    echo "       Install with: xcode-select --install" >&2
    echo "       Or run MLX-only track explicitly with: ./run_m5_validation.sh --skip-xcode" >&2
    exit 1
  fi
  if xcrun -sdk macosx --find metal >/dev/null 2>&1; then
    echo ">>> [1/2] Compiling metal/utq1_kernels.metal offline (-std=metal3.1 -fno-fast-math -Wall -Werror) + ObjC++ host..."
    make -C "$ROOT/metal" clean all
    METAL_LIB_FLAG=(--metallib "$ROOT/metal/utq1_kernels.metallib")
  else
    echo ">>> [1/2] Compiling ObjC++ host (Command Line Tools only; runtime safe-math MTLDevice.newLibraryWithSource:)..."
    make -C "$ROOT/metal" clean all
    METAL_LIB_FLAG=(--metal-source "$ROOT/metal/utq1_kernels.metal")
  fi
  echo ">>> [1/2] Running standalone Metal CLI golden oracle (all 12 rates 2.0..8.0 bpw + H16 edge tests) + benchmark..."
  "$ROOT/metal/pqx_metal_cli" \
    "${METAL_LIB_FLAG[@]}" \
    --oracle "$ROOT/oracle_data/oracle_golden.bin" \
    --bench
  COMPLETED_ORACLES=$((COMPLETED_ORACLES + 1))
else
  echo ">>> [1/2] Skipped standalone ObjC++ Metal (--skip-xcode)."
fi

echo ""

# 2. Track 1: MLX Native Metal Kernel Oracle + Bandwidth/Throughput Benchmark
if [[ "$SKIP_MLX" -eq 0 ]]; then
  PY="${PYTHON:-python3}"
  if ! "$PY" -c "import mlx.core" >/dev/null 2>&1; then
    echo "ERROR: MLX is not installed in $PY. Install with:" >&2
    echo "       pip install 'mlx>=0.33.0' numpy safetensors zstandard tokenizers" >&2
    echo "       Or run standalone Metal CLI explicitly with: ./run_m5_validation.sh --skip-mlx" >&2
    exit 1
  fi
  echo ">>> [2/2] Running MLX mx.fast.metal_kernel oracle (all 12 rates + H16 edges + MoE F32/H16) + benchmark..."
  # Keep VAL_ARGS non-empty for macOS default Bash 3.2 compatibility under `set -u`.
  VAL_ARGS=(--oracle "$ROOT/oracle_data/oracle_golden.npz" --bench)
  if [[ "$SKIP_XCODE" -eq 0 ]]; then
    VAL_ARGS+=(--check-dylib)
  fi
  if [[ -n "$MODEL_PATH" ]]; then
    VAL_ARGS+=(--model "$MODEL_PATH" --max-tokens "$MAX_TOKENS")
  fi
  PYTHONPATH="$ROOT" "$PY" -m pqx_metal.validate_m5 "${VAL_ARGS[@]}"
  COMPLETED_ORACLES=$((COMPLETED_ORACLES + 1))
else
  echo ">>> [2/2] Skipped MLX (--skip-mlx)."
fi

if [[ "$COMPLETED_ORACLES" -lt 1 ]]; then
  echo "ERROR: No hardware oracle validation track ran." >&2
  exit 1
fi

echo ""
echo "================================================================"
echo "  pqx-metal validation COMPLETE ($COMPLETED_ORACLES track(s) passed)! "
echo "================================================================"
