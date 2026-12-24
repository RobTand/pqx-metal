# SPDX-License-Identifier: MIT
"""PQX v1.0 mul1_ring Per-Layer Embedding (PLE) sidecar validator, CPU reference, and MLX Metal decoder.

Implements the exact tail-biting mul1 ring trellis codec used by Qwen4 Per-Layer
Embeddings (PLE, stored in ``ngram_embedding.safetensors`` at K=1..8 bpw) and
quantized ring token embeddings:
  - Fail-closed safetensors header, contiguity, and metadata validation.
  - Exact EOS-segmented n-gram hashing + deduplication (O(H) decode fast path).
  - File-backed ``mmap`` lazy row gather (~0 B GPU residency by default) with
    optional ``resident=True`` full UMA residency on high-memory Apple Silicon.
  - Bit-exact CPU NumPy decoder and native Apple Silicon Metal (MLX) decoder.
"""

from __future__ import annotations

import json
import math
import re
import struct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

SIDECAR_NGRAM = "ngram_embedding.safetensors"
NGRAM_FORMAT_VERSION = "1"
NGRAM_FORMAT_NAMES = ("exl3_ngram_trellis", "pqx_ngram_trellis")
MUL1_CODEBOOK = "mul1"
MUL1_MULTIPLIER = 0x83DCD12D
MUL1_K_INV_F16_BITS = 0x1EEE
MUL1_K_BIAS_F16_BITS = 0xC931
PLE_MIN_DIM = 16
PLE_MAX_DIM = 256
RING_TILE = 16
MAX_PLE_HEADER_BYTES = 100_000_000

_PLE_K_INV_F32 = float(np.frombuffer(struct.pack("<H", MUL1_K_INV_F16_BITS), dtype="<f2")[0])
_PLE_K_BIAS_F32 = float(np.frombuffer(struct.pack("<H", MUL1_K_BIAS_F16_BITS), dtype="<f2")[0])

_DTYPE_WIDTH = {
    "I8": 1,
    "U8": 1,
    "I16": 2,
    "U16": 2,
    "I32": 4,
    "U32": 4,
    "I64": 8,
    "F16": 2,
    "BF16": 2,
    "F32": 4,
}


class PleValidationError(ValueError):
    """Raised when a PLE sidecar or ring tensor violates the wire contract."""


@dataclass(frozen=True)
class PleTensorInfo:
    key: str
    dtype: str
    shape: Tuple[int, ...]
    data_start: int
    n_bytes: int


@dataclass(frozen=True)
class PleSidecarSpec:
    path: Path
    prefix: str
    k: int
    row_dim: int
    rows: int
    shard_rows: int
    shard_names: Tuple[str, ...]
    num_heads: int
    num_layers: int
    row_words: int
    row_bytes: int
    contiguous_shards: bool
    shards_data_start: int
    tensors: Dict[str, PleTensorInfo]

    def check_heads(self, offsets: np.ndarray, sizes: np.ndarray) -> None:
        if offsets.shape != (self.num_heads,) or sizes.shape != (self.num_heads,):
            raise PleValidationError(
                f"PLE head index shape mismatch: offsets={offsets.shape}, sizes={sizes.shape}, "
                f"expected ({self.num_heads},)"
            )
        end = 0
        for h, (start_v, size_v) in enumerate(zip(offsets.tolist(), sizes.tolist())):
            if not isinstance(start_v, int) or not isinstance(size_v, int) or size_v <= 0:
                raise PleValidationError(f"PLE head {h} invalid range start={start_v!r}, size={size_v!r}")
            if start_v < end or start_v > self.rows - size_v:
                raise PleValidationError(
                    f"PLE head {h} range [{start_v}, {start_v + size_v}) overlaps or exceeds rows={self.rows}"
                )
            end = start_v + size_v


def _reject_json_constant(token: str) -> Any:
    raise PleValidationError(f"Non-standard JSON constant forbidden in PLE sidecar: {token!r}")


def _reject_duplicate_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise PleValidationError(f"Duplicate JSON key in PLE sidecar header: {k!r}")
        out[k] = v
    return out


def _is_non_bool_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def validate_ple_sidecar_file(path: str | Path) -> PleSidecarSpec:
    """Fail-closed validation of an ``ngram_embedding.safetensors`` PLE sidecar."""
    p = Path(path)
    if not p.is_file():
        raise PleValidationError(f"PLE sidecar file does not exist: {p}")
    file_size = p.stat().st_size
    if file_size < 8:
        raise PleValidationError(f"Truncated PLE sidecar: {p}")

    with p.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        if hdr_len == 0 or hdr_len > MAX_PLE_HEADER_BYTES or 8 + hdr_len > file_size:
            raise PleValidationError(f"Invalid safetensors header length {hdr_len} in {p.name}")
        raw_hdr = f.read(hdr_len)

    try:
        header = json.loads(
            raw_hdr.decode("utf-8"),
            parse_constant=_reject_json_constant,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except PleValidationError:
        raise
    except Exception as exc:
        raise PleValidationError(f"Malformed JSON header in {p.name}: {exc}") from exc
    if not isinstance(header, dict):
        raise PleValidationError(f"PLE sidecar header must be a JSON object: {p.name}")

    metadata = header.get("__metadata__")
    if not isinstance(metadata, dict) or not all(
        isinstance(mk, str) and isinstance(mv, str) for mk, mv in metadata.items()
    ):
        raise PleValidationError(f"Invalid or missing __metadata__ in {p.name}")
    if metadata.get("format") not in NGRAM_FORMAT_NAMES:
        raise PleValidationError(f"Unsupported PLE sidecar format={metadata.get('format')!r}")
    if metadata.get("version") != NGRAM_FORMAT_VERSION:
        raise PleValidationError(f"Unsupported PLE sidecar version={metadata.get('version')!r}")
    if metadata.get("codebook") != MUL1_CODEBOOK:
        raise PleValidationError(
            f"Unsupported PLE sidecar codebook={metadata.get('codebook')!r} (expected {MUL1_CODEBOOK!r})"
        )
    if metadata.get("source") != "":
        raise PleValidationError(f"Invalid PLE sidecar source={metadata.get('source')!r} (expected '')")

    def _pos_int_meta(key: str) -> int:
        val = metadata.get(key, "")
        if not re.fullmatch(r"[1-9][0-9]*", val):
            raise PleValidationError(f"Invalid PLE __metadata__[{key!r}]={val!r}")
        return int(val)

    k = _pos_int_meta("K")
    row_dim = _pos_int_meta("row_dim")
    rows = _pos_int_meta("rows")
    shard_rows = _pos_int_meta("shard_rows")
    if not (1 <= k <= 8):
        raise PleValidationError(f"PLE K={k} out of supported range [1, 8]")
    if not (PLE_MIN_DIM <= row_dim <= PLE_MAX_DIM) or (row_dim % RING_TILE != 0):
        raise PleValidationError(f"PLE row_dim={row_dim} must be a multiple of {RING_TILE} in [{PLE_MIN_DIM}, {PLE_MAX_DIM}]")

    data_base = 8 + hdr_len
    payload_len = file_size - data_base

    # Parse physical entries and verify strict contiguity & non-overlap.
    tensors: Dict[str, PleTensorInfo] = {}
    intervals: List[Tuple[int, int, str]] = []
    for key, info in header.items():
        if key == "__metadata__":
            continue
        if key.startswith(("__pqx_pad__.", "__exl3_pad__.")):
            raise PleValidationError(f"Pad tensors are forbidden in PLE sidecar: {key!r}")
        if not isinstance(info, dict):
            raise PleValidationError(f"Invalid tensor header entry {key!r} in {p.name}")
        dtype = info.get("dtype")
        shape_raw = info.get("shape")
        offsets = info.get("data_offsets")
        if not isinstance(dtype, str) or dtype not in _DTYPE_WIDTH:
            raise PleValidationError(f"Unsupported dtype {dtype!r} on PLE tensor {key!r}")
        if not isinstance(shape_raw, list) or not all(_is_non_bool_int(d) and d > 0 for d in shape_raw):
            raise PleValidationError(f"Invalid shape {shape_raw!r} on PLE tensor {key!r}")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not _is_non_bool_int(offsets[0])
            or not _is_non_bool_int(offsets[1])
        ):
            raise PleValidationError(f"Invalid data_offsets {offsets!r} on PLE tensor {key!r}")
        off0, off1 = offsets[0], offsets[1]
        if off0 < 0 or off1 < off0 or off1 > payload_len:
            raise PleValidationError(f"Out-of-bounds data_offsets [{off0}, {off1}] on {key!r}")
        shape = tuple(shape_raw)
        n_bytes = off1 - off0
        expected_bytes = math.prod(shape) * _DTYPE_WIDTH[dtype]
        if n_bytes != expected_bytes:
            raise PleValidationError(f"Byte size mismatch on PLE tensor {key!r}: {n_bytes} != {expected_bytes}")
        intervals.append((off0, off1, key))
        tensors[key] = PleTensorInfo(
            key=key,
            dtype=dtype,
            shape=shape,
            data_start=data_base + off0,
            n_bytes=n_bytes,
        )

    intervals.sort(key=lambda t: (t[0], t[1]))
    cursor = 0
    for off0, off1, kname in intervals:
        if off0 != cursor:
            raise PleValidationError(
                f"Non-contiguous or overlapping offsets in {p.name} at {kname!r}: expected {cursor}, got {off0}"
            )
        cursor = off1
    if cursor != payload_len:
        raise PleValidationError(f"Trailing unindexed bytes in {p.name}: covered {cursor} != payload {payload_len}")

    ordered_keys = [kname for _, _, kname in intervals]
    shard_positions = [i for i, kname in enumerate(ordered_keys) if kname.endswith(".trellis")]
    if not shard_positions or shard_positions[-1] - shard_positions[0] + 1 != len(shard_positions):
        raise PleValidationError(f"PLE .trellis shards must be physically adjacent in {p.name}")
    shard_names = tuple(ordered_keys[i] for i in shard_positions)
    prefix = re.sub(r"(?:\.shard_[0-9]+)?\.trellis$", "", shard_names[0])
    if not prefix:
        raise PleValidationError(f"Illegal empty PLE prefix from {shard_names[0]!r}")

    companion_keys = (
        f"{prefix}.head_bias",
        f"{prefix}.head_offsets",
        f"{prefix}.head_vocab_sizes",
        f"{prefix}.layer_multipliers",
    )
    if set(tensors.keys()) != set(shard_names) | set(companion_keys):
        raise PleValidationError(f"Unexpected or missing companion tensors in {p.name}")

    expected_shards = (f"{prefix}.trellis",) if len(shard_names) == 1 and shard_names[0] == f"{prefix}.trellis" else tuple(
        f"{prefix}.shard_{i}.trellis" for i in range(-(-rows // shard_rows))
    )
    if shard_names != expected_shards:
        raise PleValidationError(
            f"PLE shard sequence mismatch in {p.name}: got {shard_names[:3]}.. ({len(shard_names)}), "
            f"expected {expected_shards[:3]}.. ({len(expected_shards)})"
        )

    row_words = 1 + (row_dim * k) // RING_TILE
    for i, sname in enumerate(shard_names):
        st = tensors[sname]
        count = rows if len(shard_names) == 1 else min(shard_rows, rows - i * shard_rows)
        if st.dtype != "I16" or st.shape != (count, row_words):
            raise PleValidationError(
                f"PLE shard {sname!r} has {st.dtype} {st.shape}, expected I16 ({count}, {row_words})"
            )

    hb = tensors[companion_keys[0]]
    ho = tensors[companion_keys[1]]
    hs = tensors[companion_keys[2]]
    lm = tensors[companion_keys[3]]
    if hb.dtype != "F16" or len(hb.shape) != 2 or hb.shape[1] != row_dim:
        raise PleValidationError(f"PLE head_bias has {hb.dtype} {hb.shape}, expected F16 (H, {row_dim})")
    num_heads = hb.shape[0]
    if ho.dtype != "I64" or ho.shape != (num_heads,) or hs.dtype != "I64" or hs.shape != (num_heads,):
        raise PleValidationError(f"PLE head_offsets/head_vocab_sizes must be I64 ({num_heads},)")
    if lm.dtype != "I64" or len(lm.shape) != 1:
        raise PleValidationError(f"PLE layer_multipliers must be 1D I64, got {lm.dtype} {lm.shape}")

    contiguous_shards = all(
        tensors[shard_names[i]].data_start == tensors[shard_names[i - 1]].data_start + tensors[shard_names[i - 1]].n_bytes
        for i in range(1, len(shard_names))
    )
    spec = PleSidecarSpec(
        path=p,
        prefix=prefix,
        k=k,
        row_dim=row_dim,
        rows=rows,
        shard_rows=shard_rows,
        shard_names=shard_names,
        num_heads=num_heads,
        num_layers=lm.shape[0],
        row_words=row_words,
        row_bytes=row_words * 2,
        contiguous_shards=contiguous_shards,
        shards_data_start=tensors[shard_names[0]].data_start,
        tensors=tensors,
    )

    # Validate head_offsets and head_vocab_sizes payloads fail-closed.
    with p.open("rb") as f:
        f.seek(ho.data_start)
        offs_arr = np.frombuffer(f.read(ho.n_bytes), dtype="<i8").copy()
        f.seek(hs.data_start)
        sizes_arr = np.frombuffer(f.read(hs.n_bytes), dtype="<i8").copy()
    spec.check_heads(offs_arr, sizes_arr)
    return spec


# ============================================================================
# Exact EOS-segmented n-gram hashing + deduplication (matches ngram_hash_cpu)
# ============================================================================


def ngram_hash_cpu(
    ids: np.ndarray,
    seq_len: int,
    multipliers: np.ndarray,
    offsets: np.ndarray,
    sizes: np.ndarray,
    heads_per_ngram: int,
    eos_token: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """EOS-segmented n-gram hash + global deduplication matching native ``ngram_hash_cpu``.

    Args:
        ids: ``[bsz, ctx + seq_len]`` int64 array of token IDs (previous context + new tokens).
        seq_len: Number of trailing positions to hash.
        multipliers: ``[ngram_size]`` int64 layer multipliers.
        offsets: ``[H]`` int64 per-head table offsets (strictly ascending disjoint ranges).
        sizes: ``[H]`` int64 per-head prime vocabulary sizes.
        heads_per_ngram: Number of hash heads per n-gram order.
        eos_token: EOS token ID used for segment resets and left padding.

    Returns:
        ``(uids [U] int64, inverse [bsz * seq_len * H] int64, heads [U] int32)``
    """
    ids_i64 = np.ascontiguousarray(ids, dtype=np.int64)
    if ids_i64.ndim != 2:
        raise ValueError(f"ids must be 2D [bsz, ctx + seq_len], got shape {ids_i64.shape}")
    bsz, total_t = ids_i64.shape
    ctx = total_t - int(seq_len)
    if seq_len < 0 or ctx < 0:
        raise ValueError(f"Invalid seq_len={seq_len} for ids length {total_t}")
    mult = np.ascontiguousarray(multipliers, dtype=np.int64)
    offs = np.ascontiguousarray(offsets, dtype=np.int64)
    szs = np.ascontiguousarray(sizes, dtype=np.int64)
    ngram_size = int(mult.shape[0])
    num_heads = int(offs.shape[0])
    if num_heads != (ngram_size - 1) * int(heads_per_ngram) or szs.shape != (num_heads,):
        raise ValueError("Mismatched ngram_size / heads_per_ngram / offsets / sizes")
    if seq_len == 0 or bsz == 0:
        return np.empty((0,), dtype=np.int64), np.empty((0,), dtype=np.int64), np.empty((0,), dtype=np.int32)

    # Single-token decode fast path (bsz == 1, seq_len == 1, disjoint ascending head ranges):
    # Every head lands in its own disjoint ascending range => already sorted & unique (U == H).
    if bsz == 1 and seq_len == 1 and bool(np.all(offs[:-1] + szs[:-1] <= offs[1:])):
        row = ids_i64[0]
        p = ctx
        prev_eos = -1
        scan_lo = max(0, p - (ngram_size - 1))
        for q in range(p - 1, scan_lo - 1, -1):
            if int(row[q]) == eos_token:
                prev_eos = q
                break
        seg_start = prev_eos + 1
        mask64 = (1 << 64) - 1
        sign64 = 1 << 63
        mixed = (int(row[p]) * int(mult[0])) & mask64
        uids = np.empty((num_heads,), dtype=np.int64)
        for s in range(1, ngram_size):
            src = int(row[p - s]) if (p - s >= seg_start and p - s >= 0) else eos_token
            mixed ^= (src * int(mult[s])) & mask64
            # Convert uint64 -> signed int64, then Python % gives exact Euclidean remainder in [0, sz-1].
            signed_mixed = mixed - (1 << 64) if (mixed & sign64) else mixed
            lo = (s - 1) * heads_per_ngram
            for h in range(lo, lo + heads_per_ngram):
                uids[h] = (signed_mixed % int(szs[h])) + int(offs[h])
        inv = np.arange(num_heads, dtype=np.int64)
        heads = np.arange(num_heads, dtype=np.int32)
        return uids, inv, heads

    # Vectorized general path for prefill / batched sequences.
    positions = np.arange(total_t, dtype=np.int64)
    eos_pos = np.where(ids_i64 == eos_token, positions[None, :], -1)
    prev_eos_incl = np.maximum.accumulate(eos_pos, axis=1)
    prev_eos = np.concatenate([np.full((bsz, 1), -1, dtype=np.int64), prev_eos_incl[:, :-1]], axis=1)
    seg_start = prev_eos[:, ctx:] + 1  # [bsz, seq_len]
    out_pos = positions[None, ctx:]  # [1, seq_len]

    with np.errstate(over="ignore"):
        mixed_u64 = ids_i64[:, ctx:].astype(np.uint64) * np.uint64(int(mult[0]) & ((1 << 64) - 1))
        blocks: List[np.ndarray] = []
        for s in range(1, ngram_size):
            src_pos = out_pos - s
            valid = (src_pos >= seg_start) & (src_pos >= 0)
            gather_pos = np.maximum(src_pos, 0)
            gathered = np.take_along_axis(ids_i64, np.broadcast_to(gather_pos, (bsz, seq_len)), axis=1)
            shifted = np.where(valid, gathered, eos_token)
            mixed_u64 = np.bitwise_xor(
                mixed_u64,
                shifted.astype(np.uint64) * np.uint64(int(mult[s]) & ((1 << 64) - 1)),
            )
            signed_mixed = mixed_u64.view(np.int64)
            lo = (s - 1) * heads_per_ngram
            hi = lo + heads_per_ngram
            # NumPy % on int64 is floor-modulo (matches PyTorch torch.remainder & C++ Euclidean remainder).
            rem = np.remainder(signed_mixed[:, :, None], szs[None, None, lo:hi])
            blocks.append(rem + offs[None, None, lo:hi])

    all_ids = np.concatenate(blocks, axis=-1).reshape(-1)  # [bsz * seq_len * H]
    uids, inverse = np.unique(all_ids, return_inverse=True)
    heads = (np.searchsorted(offs, uids, side="right") - 1).astype(np.int32)
    return uids.astype(np.int64), inverse.astype(np.int64), heads


# ============================================================================
# Bit-exact CPU mul1_ring decoder (matches ngram_dequant_kernel)
# ============================================================================


def _f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    """IEEE-754 RNE FP32 -> BF16 uint16 payload bits."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    is_nan = (u & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    rounded = ((u + np.uint32(0x7FFF) + lsb) >> np.uint32(16)).astype(np.uint16)
    return np.where(is_nan, ((u >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16), rounded)


def mul1_ring_decode_cpu(
    packed: np.ndarray,
    k: int,
    *,
    heads: Optional[np.ndarray] = None,
    aux: Optional[np.ndarray] = None,
    dim: int = 128,
    rotate: bool = False,
    out_dtype: Any = np.float16,
) -> np.ndarray:
    """Exact CPU reference for ``mul1_ring`` trellis row decoding.

    Matches ``ngram_dequant_kernel`` bit-for-bit across K in 1..8, both PLE
    (``rotate=False``, additive ``head_bias``) and token embeddings
    (``rotate=True``, Walsh-Hadamard butterfly + multiplicative signs).
    Pass ``out_dtype="bf16"`` to return raw uint16 BF16 bit patterns (matching
    ``half -> bfloat16`` conversion in the wire contract).
    """
    if not (1 <= int(k) <= 8):
        raise ValueError(f"mul1_ring k must be in [1, 8], got {k}")
    if dim <= 0 or dim > PLE_MAX_DIM or (dim % RING_TILE) != 0:
        raise ValueError(f"mul1_ring dim must be a multiple of 16 in [16, 256], got {dim}")
    if rotate and (dim & (dim - 1)) != 0:
        raise ValueError(f"mul1_ring rotate=True requires power-of-two dim, got {dim}")
    p = np.ascontiguousarray(packed, dtype="<i2")
    words = 1 + (dim * int(k)) // RING_TILE
    if p.ndim != 2 or p.shape[1] != words:
        raise ValueError(f"packed must be 2D [U, {words}], got {p.shape}")
    u_count = p.shape[0]
    if u_count == 0:
        if out_dtype == "bf16":
            return np.zeros((0, dim), dtype="<u2")
        return np.zeros((0, dim), dtype=out_dtype)

    sw = p.view("<u2")  # [U, words]
    scale = sw[:, 0].view("<f2").astype(np.float32)[:, None]  # [U, 1]

    # Precompute bit extraction indices for all i in 0..dim-1, m in 0..15.
    i_idx = np.arange(dim, dtype=np.int32)[:, None]  # [dim, 1]
    m_idx = np.arange(16, dtype=np.int32)[None, :]  # [1, 16]
    pos = (i_idx - (m_idx // int(k))) % dim
    sb = pos * int(k) + (m_idx % int(k))
    word_idx = 1 + (sb >> 4)  # [dim, 16]
    bit_shift = (sb & 15).astype(np.uint16)  # [dim, 16]

    gathered_words = sw[:, word_idx]  # [U, dim, 16]
    bits = ((gathered_words >> bit_shift[None, :, :]) & np.uint16(1)).astype(np.uint32)
    state = np.sum(bits << np.arange(16, dtype=np.uint32)[None, None, :], axis=-1, dtype=np.uint32)

    with np.errstate(over="ignore"):
        prod = state * np.uint32(MUL1_MULTIPLIER)
    byte_sum = (
        (prod & np.uint32(0xFF))
        + ((prod >> np.uint32(8)) & np.uint32(0xFF))
        + ((prod >> np.uint32(16)) & np.uint32(0xFF))
        + ((prod >> np.uint32(24)) & np.uint32(0xFF))
    )
    h = np.float32(1024.0) + byte_sum.astype(np.float32)
    cb = (h * np.float32(_PLE_K_INV_F32) + np.float32(_PLE_K_BIAS_F32)).astype(np.float16).astype(np.float32)
    v = cb * scale

    a: Optional[np.ndarray] = None
    if aux is not None:
        aux_f16 = np.ascontiguousarray(aux, dtype="<f2")
        if aux_f16.ndim != 2 or aux_f16.shape[1] != dim or aux_f16.shape[0] == 0:
            raise ValueError(f"aux must be [num_heads, {dim}] float16, got {aux_f16.shape}")
        num_heads = aux_f16.shape[0]
        if heads is not None:
            h_idx = np.clip(np.ascontiguousarray(heads, dtype=np.int32), 0, num_heads - 1)
            if h_idx.shape != (u_count,):
                raise ValueError(f"heads shape {h_idx.shape} != ({u_count},)")
        else:
            h_idx = np.arange(u_count, dtype=np.int32) % num_heads
        a = aux_f16[h_idx].astype(np.float32)

    if rotate:
        # Exact Walsh-Hadamard butterfly matching ngram_dequant_kernel.
        sf = v.copy()
        s = 1
        while s < dim:
            sf = sf.reshape(u_count, dim // (2 * s), 2, s)
            lo = sf[:, :, 0, :]
            hi = sf[:, :, 1, :]
            sf = np.stack([lo + hi, lo - hi], axis=2).reshape(u_count, dim)
            s <<= 1
        v = sf * np.float32(1.0 / math.sqrt(float(dim)))
        if a is not None:
            v = v * a
    elif a is not None:
        v = v + a

    if out_dtype == np.float32:
        return v.astype(np.float32)
    out_f16 = v.astype(np.float16)
    if out_dtype == "bf16":
        return _f32_to_bf16_u16(out_f16.astype(np.float32))
    return out_f16.astype(out_dtype)


# ============================================================================
# Native Apple Silicon Metal (MLX) mul1_ring decoder
# ============================================================================


@lru_cache(maxsize=None)
def _get_mul1_ring_mlx_kernel(dim: int, k: int, rotate: bool, has_aux: bool, has_heads: bool, out_mode: str):
    import mlx.core as mx

    words = 1 + (dim * k) // RING_TILE
    # out_mode: "f16" -> half (returned as uint16), "bf16" -> half->bf16 (returned as uint16), "f32" -> float
    if out_mode == "f32":
        store_stmt = "out[ulong(r) * ulong(DIM) + ulong(i)] = v;"
    elif out_mode == "bf16":
        store_stmt = """
        float vh = float(half(v));
        uint u = as_type<uint>(vh);
        uint lsb = (u >> 16u) & 1u;
        ushort bf = ((u & 0x7FFFFFFFu) > 0x7F800000u)
            ? ushort((u >> 16u) | 0x0040u)
            : ushort((u + 0x7FFFu + lsb) >> 16u);
        out[ulong(r) * ulong(DIM) + ulong(i)] = bf;
        """
    else:
        store_stmt = "out[ulong(r) * ulong(DIM) + ulong(i)] = as_type<ushort>(half(v));"

    aux_block = ""
    if has_aux:
        head_expr = "heads[r]" if has_heads else "(r % num_heads)"
        aux_block = f"""
        int head = {head_expr};
        head = max(0, min(head, num_heads - 1));
        a = float(as_type<half>(aux[ulong(head) * ulong(DIM) + ulong(i)]));
        """

    rot_block = (
        """
        sf[i] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int s = 1; s < DIM; s <<= 1) {
            float lo = sf[i & ~s];
            float hi = sf[i | s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            sf[i] = (i & s) ? (lo - hi) : (lo + hi);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        v = sf[i] * (1.0f / sqrt(float(DIM)));
        if (HAS_AUX) v *= a;
        """
        if rotate
        else "v += a;"
    )

    return mx.fast.metal_kernel(
        name=f"pqx_mul1_ring_d{dim}_k{k}_{'rot' if rotate else 'ple'}_{int(has_aux)}_{int(has_heads)}_{out_mode}",
        input_names=["packed_u16", "heads", "aux", "params"],
        output_names=["out"],
        header="""
        #include <metal_stdlib>
        using namespace metal;
        constant uint kMul1 = 0x83DCD12Du;
        """,
        source=f"""
        constexpr int DIM = {dim};
        constexpr int K = {k};
        constexpr int WORDS = {words};
        constexpr bool HAS_AUX = {'true' if has_aux else 'false'};

        int u_count = params[0];
        int num_heads = params[1];
        int r = int(threadgroup_position_in_grid.x);
        int i = int(thread_index_in_threadgroup);
        if (r >= u_count || i >= DIM) return;

        threadgroup ushort sw[WORDS];
        threadgroup float sf[DIM];

        for (int w = i; w < WORDS; w += DIM) {{
            sw[w] = packed_u16[ulong(r) * ulong(WORDS) + ulong(w)];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float scale = float(as_type<half>(sw[0]));

        uint state = 0u;
        #pragma unroll 4
        for (int m = 0; m < 16; ++m) {{
            int pos = i - (m / K);
            if (pos < 0) pos += DIM;
            int sb = pos * K + (m % K);
            uint bit = (uint(sw[1 + (sb >> 4)]) >> uint(sb & 15)) & 1u;
            state |= (bit << uint(m));
        }}

        uint prod = state * kMul1;
        float h = 1024.0f + float(
            (prod & 0xFFu) + ((prod >> 8u) & 0xFFu) + ((prod >> 16u) & 0xFFu) + ((prod >> 24u) & 0xFFu)
        );
        float k_inv = float(as_type<half>(ushort(0x1EEEu)));
        float k_bias = float(as_type<half>(ushort(0xC931u)));
        float v = float(half(h * k_inv + k_bias)) * scale;

        float a = 0.0f;
        {aux_block}
        {rot_block}
        {store_stmt}
        """,
    )


def mul1_ring_decode_mlx(
    packed,
    k: int,
    *,
    heads=None,
    aux=None,
    dim: int = 128,
    rotate: bool = False,
    out_dtype=None,
):
    """Native Apple Silicon Metal (MLX) decoder for ``mul1_ring`` trellis rows."""
    import mlx.core as mx

    if not (1 <= int(k) <= 8):
        raise ValueError(f"mul1_ring k must be in [1, 8], got {k}")
    if dim <= 0 or dim > PLE_MAX_DIM or (dim % RING_TILE) != 0:
        raise ValueError(f"mul1_ring dim must be a multiple of 16 in [16, 256], got {dim}")
    if rotate and (dim & (dim - 1)) != 0:
        raise ValueError(f"mul1_ring rotate=True requires power-of-two dim, got {dim}")
    words = 1 + (dim * int(k)) // RING_TILE
    if packed.ndim != 2 or int(packed.shape[1]) != words or packed.dtype != mx.int16:
        raise ValueError(f"packed must be int16 [U, {words}], got {packed.dtype} {packed.shape}")

    resolved_out = mx.float16 if out_dtype is None else out_dtype
    if resolved_out == mx.float32:
        out_mode = "f32"
        out_raw_dtype = mx.float32
    elif resolved_out == mx.bfloat16:
        out_mode = "bf16"
        out_raw_dtype = mx.uint16
    elif resolved_out == mx.float16:
        out_mode = "f16"
        out_raw_dtype = mx.uint16
    else:
        raise ValueError(f"Unsupported out_dtype={resolved_out!r}; expected float16, bfloat16, or float32")

    u_count = int(packed.shape[0])
    if u_count == 0:
        return mx.zeros((0, dim), dtype=resolved_out)

    has_aux = aux is not None
    if has_aux:
        if aux.ndim != 2 or int(aux.shape[1]) != dim or int(aux.shape[0]) == 0 or aux.dtype != mx.float16:
            raise ValueError(f"aux must be float16 [num_heads, {dim}], got {aux.dtype} {aux.shape}")
        num_heads = int(aux.shape[0])
        aux_u16 = mx.contiguous(aux).view(mx.uint16)
    else:
        num_heads = 1
        aux_u16 = mx.zeros((1,), dtype=mx.uint16)

    has_heads = heads is not None
    if has_heads:
        if not has_aux:
            raise ValueError("heads requires aux")
        heads_i32 = mx.contiguous(heads.astype(mx.int32))
    else:
        heads_i32 = mx.zeros((1,), dtype=mx.int32)

    packed_u16 = mx.contiguous(packed).view(mx.uint16)
    params = mx.array([u_count, num_heads], dtype=mx.int32)
    kern = _get_mul1_ring_mlx_kernel(int(dim), int(k), bool(rotate), has_aux, has_heads, out_mode)
    (out_raw,) = kern(
        inputs=[packed_u16, heads_i32, aux_u16, params],
        grid=(u_count * dim, 1, 1),
        threadgroup=(dim, 1, 1),
        output_shapes=[(u_count, dim)],
        output_dtypes=[out_raw_dtype],
    )
    return out_raw if out_mode == "f32" else out_raw.view(resolved_out)


# ============================================================================
# File-backed mmap / optional-resident PLE table for Qwen4
# ============================================================================


class PleRingTable:
    """Zero-GPU-overhead file-backed (or optionally UMA-resident) PLE mul1_ring table."""

    def __init__(self, spec: PleSidecarSpec, *, resident: bool = False) -> None:
        self.spec = spec
        self.resident = bool(resident)
        self._table: Optional[np.ndarray] = None
        self._shard_mmaps: Optional[List[np.ndarray]] = None

        p = spec.path
        with p.open("rb") as f:
            hb_info = spec.tensors[f"{spec.prefix}.head_bias"]
            f.seek(hb_info.data_start)
            self.head_bias_np = np.frombuffer(f.read(hb_info.n_bytes), dtype="<f2").reshape(hb_info.shape).copy()

            ho_info = spec.tensors[f"{spec.prefix}.head_offsets"]
            f.seek(ho_info.data_start)
            self.head_offsets_np = np.frombuffer(f.read(ho_info.n_bytes), dtype="<i8").reshape(ho_info.shape).copy()

            hs_info = spec.tensors[f"{spec.prefix}.head_vocab_sizes"]
            f.seek(hs_info.data_start)
            self.head_vocab_sizes_np = np.frombuffer(f.read(hs_info.n_bytes), dtype="<i8").reshape(hs_info.shape).copy()

            lm_info = spec.tensors[f"{spec.prefix}.layer_multipliers"]
            f.seek(lm_info.data_start)
            self.layer_multipliers_np = np.frombuffer(f.read(lm_info.n_bytes), dtype="<i8").reshape(lm_info.shape).copy()

        if spec.contiguous_shards:
            mm = np.memmap(
                p,
                dtype="<i2",
                mode="r",
                offset=spec.shards_data_start,
                shape=(spec.rows, spec.row_words),
            )
            self._table = np.array(mm, copy=True) if self.resident else mm
        else:
            shards = []
            for sname in spec.shard_names:
                st = spec.tensors[sname]
                sm = np.memmap(p, dtype="<i2", mode="r", offset=st.data_start, shape=st.shape)
                shards.append(np.array(sm, copy=True) if self.resident else sm)
            self._shard_mmaps = shards

        self._head_bias_mlx = None

    def gather_packed_rows(self, row_ids: np.ndarray) -> np.ndarray:
        """Gather ``[U, row_words]`` int16 packed rows from the mmap/resident table."""
        rids = np.ascontiguousarray(row_ids, dtype=np.int64)
        if rids.size == 0:
            return np.zeros((0, self.spec.row_words), dtype="<i2")
        if self._table is not None:
            return np.ascontiguousarray(self._table[rids], dtype="<i2")
        assert self._shard_mmaps is not None
        out = np.empty((rids.shape[0], self.spec.row_words), dtype="<i2")
        sr = self.spec.shard_rows
        for idx, rid in enumerate(rids.tolist()):
            si, local = divmod(rid, sr)
            out[idx] = self._shard_mmaps[si][local]
        return out

    def lookup_cpu(
        self,
        token_history: np.ndarray,
        seq_len: int,
        *,
        heads_per_ngram: int,
        eos_token: int,
        out_dtype: Any = np.float16,
    ) -> np.ndarray:
        """Hash ``token_history [B, ctx + seq_len]`` and return decoded ``[B, seq_len, H * row_dim]``."""
        bsz = int(token_history.shape[0])
        uids, inv, heads = ngram_hash_cpu(
            token_history,
            seq_len,
            self.layer_multipliers_np,
            self.head_offsets_np,
            self.head_vocab_sizes_np,
            heads_per_ngram,
            eos_token,
        )
        packed = self.gather_packed_rows(uids)
        decoded = mul1_ring_decode_cpu(
            packed,
            self.spec.k,
            heads=heads,
            aux=self.head_bias_np,
            dim=self.spec.row_dim,
            rotate=False,
            out_dtype=out_dtype,
        )
        return decoded[inv].reshape(bsz, seq_len, self.spec.num_heads * self.spec.row_dim)

    def lookup_mlx(
        self,
        token_history: np.ndarray,
        seq_len: int,
        *,
        heads_per_ngram: int,
        eos_token: int,
        out_dtype=None,
    ):
        """Hash on CPU, gather minimal unique rows from mmap, decode on Apple Silicon Metal via MLX."""
        import mlx.core as mx

        resolved_out = mx.bfloat16 if out_dtype is None else out_dtype
        bsz = int(token_history.shape[0])
        uids, inv, heads = ngram_hash_cpu(
            token_history,
            seq_len,
            self.layer_multipliers_np,
            self.head_offsets_np,
            self.head_vocab_sizes_np,
            heads_per_ngram,
            eos_token,
        )
        packed = self.gather_packed_rows(uids)
        if self._head_bias_mlx is None:
            self._head_bias_mlx = mx.array(self.head_bias_np, dtype=mx.float16)
        decoded = mul1_ring_decode_mlx(
            mx.array(packed, dtype=mx.int16),
            self.spec.k,
            heads=mx.array(heads, dtype=mx.int32),
            aux=self._head_bias_mlx,
            dim=self.spec.row_dim,
            rotate=False,
            out_dtype=resolved_out,
        )
        inv_mx = mx.array(inv.astype(np.int32), dtype=mx.int32)
        return decoded[inv_mx].reshape(bsz, seq_len, self.spec.num_heads * self.spec.row_dim)
