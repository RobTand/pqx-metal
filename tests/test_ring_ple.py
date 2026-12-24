# SPDX-License-Identifier: MIT
"""Tests for mul1_ring PLE n-gram sidecar validation, CPU reference, and MLX Metal parity."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pytest

from pqx_metal.ring import (
    MUL1_CODEBOOK,
    MUL1_MULTIPLIER,
    PleRingTable,
    mul1_ring_decode_cpu,
    ngram_hash_cpu,
    validate_ple_sidecar_file,
)


def _scalar_mul1_ring_reference(
    packed: np.ndarray,
    k: int,
    *,
    dim: int,
    heads: np.ndarray | None = None,
    aux: np.ndarray | None = None,
    rotate: bool = False,
) -> np.ndarray:
    """Independent bit-by-bit scalar reference implementing mul1_ring decode."""
    u_count = packed.shape[0]
    sw = packed.view("<u2")
    k_inv = float(np.uint16(0x1EEE).view(np.float16))
    k_bias = float(np.uint16(0xC931).view(np.float16))
    out = np.zeros((u_count, dim), dtype=np.float32)

    for r in range(u_count):
        scale = float(sw[r, 0].view(np.float16))
        vals = np.zeros(dim, dtype=np.float32)
        for i in range(dim):
            state = 0
            for m in range(16):
                pos = (i - (m // k)) % dim
                sb = pos * k + (m % k)
                w = int(sw[r, 1 + (sb >> 4)])
                bit = (w >> (sb & 15)) & 1
                state |= bit << m
            prod = (state * MUL1_MULTIPLIER) & 0xFFFFFFFF
            byte_sum = (prod & 0xFF) + ((prod >> 8) & 0xFF) + ((prod >> 16) & 0xFF) + ((prod >> 24) & 0xFF)
            h = 1024.0 + float(byte_sum)
            cb = float(np.float16(h * k_inv + k_bias))
            vals[i] = cb * scale

        if rotate:
            s = 1
            while s < dim:
                for base in range(0, dim, 2 * s):
                    for j in range(s):
                        a = vals[base + j]
                        b = vals[base + s + j]
                        vals[base + j] = a + b
                        vals[base + s + j] = a - b
                s <<= 1
            vals *= 1.0 / math.sqrt(float(dim))

        if aux is not None:
            hi = int(heads[r]) if heads is not None else (r % aux.shape[0])
            hi = max(0, min(hi, aux.shape[0] - 1))
            a_vec = aux[hi].astype(np.float32)
            vals = vals * a_vec if rotate else vals + a_vec

        out[r] = vals
    return out


def _write_safetensors_raw(
    path: Path,
    tensors: list[Tuple[str, np.ndarray, str]],
    metadata: Dict[str, str],
) -> None:
    hdr: Dict[str, object] = {"__metadata__": metadata}
    blobs: list[bytes] = []
    offset = 0
    for name, arr, dtype_str in tensors:
        raw = np.ascontiguousarray(arr).tobytes()
        hdr[name] = {
            "dtype": dtype_str,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"".join(blobs))


def _make_ple_sidecar(
    path: Path,
    *,
    k: int = 4,
    dim: int = 32,
    num_heads: int = 4,
    shard_rows: int = 16,
    num_shards: int = 2,
    seed: int = 123,
) -> Tuple[Path, Dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    rows = shard_rows * num_shards
    row_words = 1 + (dim * k) // 16
    prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"

    packed = rng.integers(-32768, 32768, size=(rows, row_words), dtype=np.int16)
    # Keep scales finite and moderate.
    scales = rng.uniform(0.05, 0.5, size=(rows,)).astype(np.float16)
    packed[:, 0] = scales.view(np.int16)

    head_bias = rng.uniform(-0.1, 0.1, size=(num_heads, dim)).astype(np.float16)
    # Partition rows disjointly across num_heads
    per_head = rows // num_heads
    head_offsets = np.arange(0, num_heads * per_head, per_head, dtype=np.int64)
    head_vocab_sizes = np.full((num_heads,), per_head, dtype=np.int64)
    layer_multipliers = np.array([1000003, 2000003, 3000017], dtype=np.int64)

    tensors: list[Tuple[str, np.ndarray, str]] = [
        (f"{prefix}.head_bias", head_bias, "F16"),
        (f"{prefix}.head_offsets", head_offsets, "I64"),
        (f"{prefix}.head_vocab_sizes", head_vocab_sizes, "I64"),
        (f"{prefix}.layer_multipliers", layer_multipliers, "I64"),
    ]
    for s in range(num_shards):
        sl = packed[s * shard_rows : (s + 1) * shard_rows]
        tensors.append((f"{prefix}.shard_{s}.trellis", sl, "I16"))

    meta = {
        "format": "exl3_ngram_trellis",
        "version": "1",
        "codebook": MUL1_CODEBOOK,
        "source": "",
        "K": str(k),
        "rows": str(rows),
        "row_dim": str(dim),
        "shard_rows": str(shard_rows),
        "prefix": prefix,
    }
    _write_safetensors_raw(path, tensors, meta)
    return path, {
        "packed": packed,
        "head_bias": head_bias,
        "head_offsets": head_offsets,
        "head_vocab_sizes": head_vocab_sizes,
        "layer_multipliers": layer_multipliers,
    }


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("rotate", [False, True])
def test_mul1_ring_decode_cpu_matches_scalar_reference(k: int, rotate: bool):
    rng = np.random.default_rng(100 + k * 7 + int(rotate))
    dim = 32
    words = 1 + (dim * k) // 16
    packed = rng.integers(-32768, 32768, size=(11, words), dtype=np.int16)
    packed[:, 0] = rng.uniform(-0.5, 0.5, size=(11,)).astype(np.float16).view(np.int16)
    aux = rng.uniform(-0.2, 0.2, size=(4, dim)).astype(np.float16)
    heads = np.array([i % 4 for i in range(11)], dtype=np.int32)

    ref_f32 = _scalar_mul1_ring_reference(packed, k, dim=dim, heads=heads, aux=aux, rotate=rotate)
    got_f32 = mul1_ring_decode_cpu(packed, k, heads=heads, aux=aux, dim=dim, rotate=rotate, out_dtype=np.float32)
    np.testing.assert_allclose(got_f32, ref_f32, rtol=0.0, atol=1e-6)

    got_f16 = mul1_ring_decode_cpu(packed, k, heads=heads, aux=aux, dim=dim, rotate=rotate, out_dtype=np.float16)
    np.testing.assert_array_equal(got_f16.view(np.uint16), ref_f32.astype(np.float16).view(np.uint16))


def test_ngram_hash_cpu_eos_segmentation_and_incremental_parity():
    mult = np.array([1000003, 2000003, 3000017], dtype=np.int64)
    offsets = np.array([0, 100, 200, 300], dtype=np.int64)
    sizes = np.array([100, 100, 100, 100], dtype=np.int64)
    eos = 248044

    # Sequence with an embedded EOS token; tokens after EOS must not see tokens before EOS.
    seq = np.array([[10, 20, 30, eos, 40, 50]], dtype=np.int64)
    ctx0 = np.full((1, 2), eos, dtype=np.int64)
    full_hist = np.concatenate([ctx0, seq], axis=1)
    u_full, inv_full, h_full = ngram_hash_cpu(full_hist, 6, mult, offsets, sizes, heads_per_ngram=2, eos_token=eos)
    rows_full = u_full[inv_full].reshape(1, 6, 4)

    # Incremental 1-token-at-a-time decode must produce identical row IDs for every token.
    ctx = ctx0.copy()
    step_rows = []
    for t in range(6):
        tok = seq[:, t : t + 1]
        hist = np.concatenate([ctx, tok], axis=1)
        ctx = hist[:, -2:].copy()
        u_s, inv_s, _ = ngram_hash_cpu(hist, 1, mult, offsets, sizes, heads_per_ngram=2, eos_token=eos)
        step_rows.append(u_s[inv_s].reshape(1, 1, 4))
    rows_inc = np.concatenate(step_rows, axis=1)
    np.testing.assert_array_equal(rows_inc, rows_full)

    # Token 4 (value 40, right after EOS) must match a fresh sequence starting with [40]!
    fresh_hist = np.array([[eos, eos, 40]], dtype=np.int64)
    u_fr, inv_fr, _ = ngram_hash_cpu(fresh_hist, 1, mult, offsets, sizes, heads_per_ngram=2, eos_token=eos)
    np.testing.assert_array_equal(rows_full[0, 4], u_fr[inv_fr])


def test_ple_sidecar_validation_and_table_mmap_vs_resident(tmp_path: Path):
    p, _ = _make_ple_sidecar(tmp_path / "ngram_embedding.safetensors", k=4, dim=32, num_heads=4)
    spec = validate_ple_sidecar_file(p)
    assert spec.k == 4
    assert spec.rows == 32
    assert spec.row_dim == 32
    assert spec.num_heads == 4
    assert spec.contiguous_shards is True

    tbl_mmap = PleRingTable(spec, resident=False)
    tbl_res = PleRingTable(spec, resident=True)

    hist = np.array([[248044, 248044, 5, 17, 42, 99]], dtype=np.int64)
    out_mmap = tbl_mmap.lookup_cpu(hist, 4, heads_per_ngram=2, eos_token=248044, out_dtype=np.float16)
    out_res = tbl_res.lookup_cpu(hist, 4, heads_per_ngram=2, eos_token=248044, out_dtype=np.float16)
    assert out_mmap.shape == (1, 4, 4 * 32)
    np.testing.assert_array_equal(out_mmap.view(np.uint16), out_res.view(np.uint16))

    # Corrupt codebook in metadata -> must fail closed.
    raw = p.read_bytes()
    hlen = struct.unpack("<Q", raw[:8])[0]
    hdr = json.loads(raw[8 : 8 + hlen].decode("utf-8"))
    hdr["__metadata__"]["codebook"] = "unknown_codebook"
    bad_p = tmp_path / "bad_cb.safetensors"
    hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    bad_p.write_bytes(struct.pack("<Q", len(hb)) + hb + raw[8 + hlen :])
    with pytest.raises(ValueError, match="Unsupported PLE sidecar codebook"):
        validate_ple_sidecar_file(bad_p)


def test_mul1_ring_decode_mlx_bit_exact(tmp_path: Path):
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("Metal GPU device unavailable in this environment")
    from pqx_metal.ring import mul1_ring_decode_mlx

    rng = np.random.default_rng(777)
    dim = 128
    for k in (1, 2, 4, 8):
        words = 1 + (dim * k) // 16
        packed = rng.integers(-32768, 32768, size=(19, words), dtype=np.int16)
        packed[:, 0] = rng.uniform(-0.5, 0.5, size=(19,)).astype(np.float16).view(np.int16)
        aux = rng.uniform(-0.2, 0.2, size=(16, dim)).astype(np.float16)
        heads = np.array([i % 16 for i in range(19)], dtype=np.int32)

        for rotate in (False, True):
            # FP16 bit-exact check
            cpu_f16 = mul1_ring_decode_cpu(packed, k, heads=heads, aux=aux, dim=dim, rotate=rotate, out_dtype=np.float16)
            mlx_f16 = mul1_ring_decode_mlx(
                mx.array(packed), k, heads=mx.array(heads), aux=mx.array(aux), dim=dim, rotate=rotate, out_dtype=mx.float16
            )
            mx.eval(mlx_f16)
            np.testing.assert_array_equal(
                np.asarray(mlx_f16.view(mx.uint16)),
                cpu_f16.view(np.uint16),
            )

            # BF16 bit-exact check (half -> bfloat16 rounding)
            cpu_bf16_u16 = mul1_ring_decode_cpu(packed, k, heads=heads, aux=aux, dim=dim, rotate=rotate, out_dtype="bf16")
            mlx_bf16 = mul1_ring_decode_mlx(
                mx.array(packed), k, heads=mx.array(heads), aux=mx.array(aux), dim=dim, rotate=rotate, out_dtype=mx.bfloat16
            )
            mx.eval(mlx_bf16)
            np.testing.assert_array_equal(
                np.asarray(mlx_bf16.view(mx.uint16)),
                cpu_bf16_u16,
            )

    # End-to-end PleRingTable.lookup_mlx vs lookup_cpu
    p, _ = _make_ple_sidecar(tmp_path / "ngram_embedding.safetensors", k=4, dim=128, num_heads=16, shard_rows=32, num_shards=2)
    spec = validate_ple_sidecar_file(p)
    tbl = PleRingTable(spec, resident=False)
    hist = np.array([[248044, 248044, 1, 2, 3, 4, 248044, 7]], dtype=np.int64)
    cpu_bf16 = tbl.lookup_cpu(hist, 6, heads_per_ngram=8, eos_token=248044, out_dtype="bf16")
    mlx_bf16 = tbl.lookup_mlx(hist, 6, heads_per_ngram=8, eos_token=248044, out_dtype=mx.bfloat16)
    mx.eval(mlx_bf16)
    np.testing.assert_array_equal(np.asarray(mlx_bf16.view(mx.uint16)), cpu_bf16)
