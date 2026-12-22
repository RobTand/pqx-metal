# SPDX-License-Identifier: MIT
"""Track 2: Standalone libpqx_metal.dylib ctypes & PyTorch MPS bridge.

Loads metal/libpqx_metal.dylib + metal/utq1_kernels.metallib compiled via `make -C metal`
with `xcrun -sdk macosx metal -std=metal3.1 -fno-fast-math -Wall -Werror`.
"""

from __future__ import annotations

import ctypes
import math
import mmap
import threading
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np

from .reference import (
    ACT_GELU_TANH,
    ACT_RELU2,
    ACT_SILU,
    OUT_BF16,
    OUT_F16,
    OUT_F32,
    bf16_u16_to_f32,
    f16_u16_to_f32,
    f32_array_to_bf16_u16,
    f32_array_to_f16_u16,
    validate_k2,
)

PQX_METAL_MODE_AUTO = 0
PQX_METAL_MODE_GEMV = 1
PQX_METAL_MODE_MMA = 2
PQX_METAL_MODE_MPS = 3

_MODE_TO_CODE = {
    "auto": PQX_METAL_MODE_AUTO,
    "gemv": PQX_METAL_MODE_GEMV,
    "mma": PQX_METAL_MODE_MMA,
    "mps": PQX_METAL_MODE_MPS,
}


def alloc_page_aligned_array(arr: np.ndarray, *, page_size: Optional[int] = None) -> np.ndarray:
    """Return a C-contiguous copy of `arr` whose starting address is page-aligned.

    On Apple Silicon UMA (16 KiB pages), buffers whose address and byte length are both
    multiples of `mmap.PAGESIZE` qualify for zero-copy Metal `newBufferWithBytesNoCopy`
    inside `PqxMetalLinearPlan` / `PqxMetalMoePlan`.
    """
    src = np.ascontiguousarray(arr)
    ps = int(mmap.PAGESIZE if page_size is None else page_size)
    if ps <= 0 or (ps & (ps - 1)) != 0:
        raise ValueError(f"page_size must be a positive power of two, got {ps}")
    nbytes = int(src.nbytes)
    if nbytes == 0:
        return src.copy()
    raw = np.empty(nbytes + ps, dtype=np.uint8)
    offset = (-int(raw.ctypes.data)) % ps
    aligned = raw[offset : offset + nbytes].view(src.dtype).reshape(src.shape)
    np.copyto(aligned, src)
    return aligned


def _prepare_x_u16(x_u16: np.ndarray, expected_k: int, *, x_bf16: bool) -> np.ndarray:
    x = np.asarray(x_u16)
    if x.ndim != 2 or x.shape[1] != expected_k:
        raise ValueError(f"x_u16 must be 2D [M, {expected_k}], got {x.shape}")
    if x_bf16:
        if x.dtype != np.uint16:
            raise ValueError(f"x_u16 with x_bf16=True must have raw uint16 dtype, got {x.dtype}")
        return np.ascontiguousarray(x, dtype="<u2")
    if x.dtype == np.float16:
        return np.ascontiguousarray(x, dtype="<f2").view("<u2")
    if x.dtype == np.uint16:
        return np.ascontiguousarray(x, dtype="<u2")
    raise ValueError(f"x_u16 must have float16 or uint16 dtype, got {x.dtype}")


def _validate_dense_weights_numpy(
    trellis_i16: np.ndarray,
    su_u16: np.ndarray,
    sv_u16: np.ndarray,
    k2: int,
    out_fmt: int,
    *,
    scale_bf16: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    validate_k2(k2)
    if out_fmt not in (OUT_F16, OUT_BF16, OUT_F32):
        raise ValueError(f"Invalid out_fmt={out_fmt}")
    tr = np.asarray(trellis_i16)
    if tr.ndim != 3 or tr.dtype != np.int16:
        raise ValueError(f"trellis_i16 must be 3D int16 [K/16, N/16, 8*k2], got {tr.shape} {tr.dtype}")
    tiles_k, tiles_n, words = tr.shape
    if tiles_k <= 0 or tiles_n <= 0 or words != 8 * int(k2):
        raise ValueError(f"Invalid trellis shape {tr.shape} for k2={k2}")
    k = tiles_k * 16
    n = tiles_n * 16
    su_c = encode_scale_for_metal(su_u16, k, scale_bf16=scale_bf16, name="su_u16")
    sv_c = encode_scale_for_metal(sv_u16, n, scale_bf16=scale_bf16, name="sv_u16")
    tr_c = np.ascontiguousarray(tr, dtype="<i2")
    return tr_c, su_c, sv_c, k, n


def _pack_moe_experts(
    experts: Sequence[dict],
    act_kind: int,
    clamp_limit: float,
    *,
    page_align_slabs: bool = False,
):
    if not experts:
        raise ValueError("experts must be non-empty")
    if act_kind not in (ACT_SILU, ACT_GELU_TANH, ACT_RELU2):
        raise ValueError(f"Invalid act_kind={act_kind}")
    if not math.isfinite(clamp_limit) or clamp_limit < 0.0 or (act_kind != ACT_SILU and clamp_limit != 0.0):
        raise ValueError(f"Invalid clamp_limit={clamp_limit} for act_kind={act_kind}")

    has_up = act_kind != ACT_RELU2
    num_roles = 3 if has_up else 2
    role_names = ("gate", "up", "down") if has_up else ("gate", "down")
    num_experts = len(experts)

    tr_parts = []
    su_parts = []
    sv_parts = []
    entries = (_Utq1MoeEntryC * (num_experts * num_roles))()
    tr_off = 0
    su_off = 0
    sv_off = 0
    hidden_size: Optional[int] = None
    inter_size: Optional[int] = None

    for eid, exp in enumerate(experts):
        if has_up and ("up" not in exp or exp["up"] is None):
            raise ValueError(f"Expert {eid} missing required 'up' leaf")
        if not has_up and exp.get("up") is not None:
            raise ValueError(f"Expert {eid} provides 'up' leaf for non-gated ACT_RELU2")
        for ridx, rname in enumerate(role_names):
            leaf = exp[rname]
            k2 = validate_k2(leaf["k2"])
            tr = np.asarray(leaf["trellis"])
            if tr.ndim != 3 or tr.dtype != np.int16 or tr.shape[2] != 8 * k2:
                raise ValueError(f"Expert {eid}.{rname} invalid trellis {tr.shape} {tr.dtype}")
            kp = int(tr.shape[0]) * 16
            np_dim = int(tr.shape[1]) * 16
            if hidden_size is None:
                hidden_size, inter_size = kp, np_dim
            elif rname in ("gate", "up"):
                if kp != hidden_size or np_dim != inter_size:
                    raise ValueError(f"Expert {eid}.{rname} shape mismatch")
            else:
                if kp != inter_size or np_dim != hidden_size:
                    raise ValueError(f"Expert {eid}.down shape mismatch")
            tr_u32 = np.ascontiguousarray(tr, dtype="<i2").view("<u4").reshape(-1)
            if tr_u32.size % 4 != 0:
                raise ValueError("trellis uint32 size must be a multiple of 4 (16 B aligned)")
            scale_bf16 = bool(leaf.get("scale_bf16", False))
            su = encode_scale_for_metal(leaf["su"], kp, scale_bf16=scale_bf16, name=f"Expert {eid}.{rname}.su")
            sv = encode_scale_for_metal(leaf["sv"], np_dim, scale_bf16=scale_bf16, name=f"Expert {eid}.{rname}.sv")
            entries[eid * num_roles + ridx] = _Utq1MoeEntryC(
                tr_off, su_off, sv_off, k2, 1 if scale_bf16 else 0, kp, np_dim
            )
            tr_parts.append(tr_u32)
            su_parts.append(su)
            sv_parts.append(sv)
            tr_off += int(tr_u32.size)
            su_off += int(su.size)
            sv_off += int(sv.size)

    assert hidden_size is not None and inter_size is not None
    tr_slab = np.ascontiguousarray(np.concatenate(tr_parts), dtype="<u4")
    su_slab = np.ascontiguousarray(np.concatenate(su_parts), dtype="<u2")
    sv_slab = np.ascontiguousarray(np.concatenate(sv_parts), dtype="<u2")
    if page_align_slabs:
        tr_slab = alloc_page_aligned_array(tr_slab)
        su_slab = alloc_page_aligned_array(su_slab)
        sv_slab = alloc_page_aligned_array(sv_slab)
    return tr_slab, su_slab, sv_slab, entries, hidden_size, inter_size, num_experts, num_roles


def _prepare_moe_routing_numpy(
    topk_ids: np.ndarray,
    topk_weights: np.ndarray,
    m: int,
    num_experts: int,
    w_fmt: int,
) -> Tuple[np.ndarray, np.ndarray, int]:
    if w_fmt not in (OUT_F16, OUT_BF16, OUT_F32):
        raise ValueError(f"Invalid w_fmt={w_fmt}")
    ids_raw = np.asarray(topk_ids)
    if ids_raw.ndim != 2 or ids_raw.shape[0] != m or not np.issubdtype(ids_raw.dtype, np.integer):
        raise ValueError(f"topk_ids must be 2D integer [M={m}, topk], got {ids_raw.shape} {ids_raw.dtype}")
    topk = int(ids_raw.shape[1])
    if topk < 1 or topk > 32:
        raise ValueError(f"topk must be in [1, 32], got {topk}")
    ids_safe = np.where((ids_raw >= 0) & (ids_raw < num_experts), ids_raw, -1).astype("<i4", copy=False)
    ids_c = np.ascontiguousarray(ids_safe, dtype="<i4")

    w_raw = np.asarray(topk_weights)
    if w_raw.shape != (m, topk):
        raise ValueError(f"topk_weights shape {w_raw.shape} != {(m, topk)}")
    if w_fmt == OUT_F32:
        w_c = np.ascontiguousarray(w_raw, dtype="<f4")
    elif w_fmt == OUT_F16:
        w_c = encode_bias_for_metal(w_raw.reshape(-1), OUT_F16).reshape(m, topk)
    else:
        w_c = encode_bias_for_metal(w_raw.reshape(-1), OUT_BF16).reshape(m, topk)
    return ids_c, w_c, topk


class _Utq1MoeEntryC(ctypes.Structure):
    _fields_ = [
        ("trellis_off_u32", ctypes.c_uint64),
        ("su_off", ctypes.c_uint64),
        ("sv_off", ctypes.c_uint64),
        ("k2", ctypes.c_int32),
        ("scale_bf16", ctypes.c_int32),
        ("kp", ctypes.c_int32),
        ("np", ctypes.c_int32),
    ]


def encode_bias_for_metal(
    bias: np.ndarray,
    out_fmt: int,
    *,
    expected_n: Optional[int] = None,
    bias_dtype: Optional[str] = None,
) -> np.ndarray:
    """Encode a 1-D bias array into the exact Metal wire representation for `out_fmt`.

    Never uses `float16.astype(uint16)` (which truncates values to integers!).
    Preserves raw bit-patterns when the source wire format already matches `out_fmt`,
    and performs IEEE-754 RNE conversion via FP32 when converting across wire formats.
    """
    if out_fmt not in (OUT_F16, OUT_BF16, OUT_F32):
        raise ValueError(f"Invalid out_fmt={out_fmt}; expected OUT_F16/OUT_BF16/OUT_F32")
    arr = np.asarray(bias)
    if arr.ndim != 1:
        raise ValueError(f"bias must be 1D, got shape {arr.shape}")
    if expected_n is not None and arr.shape[0] != expected_n:
        raise ValueError(f"bias length {arr.shape[0]} != expected N={expected_n}")

    # Normalize explicit bias_dtype tag if provided.
    src_kind: str
    if bias_dtype is not None:
        tag = bias_dtype.upper()
        if tag not in ("F16", "BF16", "F32"):
            raise ValueError(f"Unsupported bias_dtype={bias_dtype!r}; expected 'F16', 'BF16', or 'F32'")
        if tag == "F32":
            if arr.dtype != np.float32:
                raise ValueError(f"bias_dtype='F32' requires float32 array, got {arr.dtype}")
        elif tag == "F16":
            if arr.dtype not in (np.float16, np.uint16):
                raise ValueError(f"bias_dtype='F16' requires float16 or uint16 array, got {arr.dtype}")
        elif tag == "BF16":
            if arr.dtype != np.uint16:
                raise ValueError(f"bias_dtype='BF16' requires raw uint16 array, got {arr.dtype}")
        src_kind = tag
    else:
        if arr.dtype == np.float32:
            src_kind = "F32"
        elif arr.dtype == np.float16:
            src_kind = "F16"
        elif arr.dtype == np.uint16:
            if out_fmt == OUT_F16:
                src_kind = "F16"
            elif out_fmt == OUT_BF16:
                src_kind = "BF16"
            else:
                raise ValueError(
                    "Ambiguous uint16 bias for OUT_F32 output; pass bias_dtype='F16' or 'BF16'"
                )
        else:
            raise ValueError(
                f"Unsupported bias dtype {arr.dtype}; expected float16, float32, or raw uint16"
            )

    if out_fmt == OUT_F16:
        if src_kind == "F16":
            if arr.dtype == np.float16:
                return np.ascontiguousarray(arr, dtype="<f2").view("<u2")
            return np.ascontiguousarray(arr, dtype="<u2")
        if src_kind == "BF16":
            f32 = bf16_u16_to_f32(np.ascontiguousarray(arr, dtype="<u2"))
            return np.ascontiguousarray(f32_array_to_f16_u16(f32), dtype="<u2")
        return np.ascontiguousarray(f32_array_to_f16_u16(np.ascontiguousarray(arr, dtype=np.float32)), dtype="<u2")

    if out_fmt == OUT_BF16:
        if src_kind == "BF16":
            return np.ascontiguousarray(arr, dtype="<u2")
        if src_kind == "F16":
            u16 = (
                np.ascontiguousarray(arr, dtype="<f2").view("<u2")
                if arr.dtype == np.float16
                else np.ascontiguousarray(arr, dtype="<u2")
            )
            f32 = f16_u16_to_f32(u16)
            return np.ascontiguousarray(f32_array_to_bf16_u16(f32), dtype="<u2")
        return np.ascontiguousarray(f32_array_to_bf16_u16(np.ascontiguousarray(arr, dtype=np.float32)), dtype="<u2")

    # out_fmt == OUT_F32
    if src_kind == "F32":
        return np.ascontiguousarray(arr, dtype="<f4")
    if src_kind == "F16":
        u16 = (
            np.ascontiguousarray(arr, dtype="<f2").view("<u2")
            if arr.dtype == np.float16
            else np.ascontiguousarray(arr, dtype="<u2")
        )
        return np.ascontiguousarray(f16_u16_to_f32(u16), dtype="<f4")
    return np.ascontiguousarray(bf16_u16_to_f32(np.ascontiguousarray(arr, dtype="<u2")), dtype="<f4")


def encode_scale_for_metal(
    scale: np.ndarray,
    expected_len: int,
    *,
    scale_bf16: bool,
    name: str = "scale",
) -> np.ndarray:
    """Validate and bit-preserve a 1-D UTQ1 scale vector as contiguous raw uint16 words.

    - For F16 scales (`scale_bf16=False`): accepts `np.float16` (viewed bit-exact as `<u2`,
      NEVER numerically cast via `.astype(uint16)`) or raw `np.uint16`.
    - For BF16 scales (`scale_bf16=True`): requires raw `np.uint16` BF16 bit words.
    """
    arr = np.asarray(scale)
    if arr.ndim != 1 or arr.shape[0] != expected_len:
        raise ValueError(f"{name} must be 1D of length {expected_len}, got shape {arr.shape}")
    if scale_bf16:
        if arr.dtype != np.uint16:
            raise ValueError(f"{name} with scale_bf16=True must have raw uint16 dtype, got {arr.dtype}")
        return np.ascontiguousarray(arr, dtype="<u2")
    if arr.dtype == np.float16:
        return np.ascontiguousarray(arr, dtype="<f2").view("<u2")
    if arr.dtype == np.uint16:
        return np.ascontiguousarray(arr, dtype="<u2")
    raise ValueError(f"{name} with scale_bf16=False must have float16 or uint16 dtype, got {arr.dtype}")


def _validate_dense_numpy(
    trellis_i16: np.ndarray,
    su_u16: np.ndarray,
    sv_u16: np.ndarray,
    x_u16: np.ndarray,
    k2: int,
    out_fmt: int,
    *,
    x_bf16: bool = False,
    scale_bf16: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, int]:
    tr_c, su_c, sv_c, k, n = _validate_dense_weights_numpy(
        trellis_i16, su_u16, sv_u16, k2, out_fmt, scale_bf16=scale_bf16
    )
    x_c = _prepare_x_u16(x_u16, k, x_bf16=x_bf16)
    return tr_c, su_c, sv_c, x_c, int(x_c.shape[0]), k, n


class PqxMetalLinearPlan:
    """Persistent GPU weight-plan handle wrapping pqx_metal_linear_plan_*.

    Keeps resident MTLBuffers for trellis/su/sv/bias and reuses activation/scratch MTLBuffers
    across calls. When created with `zero_copy=True`, holds strong references to any backing
    host arrays until `close()` (or context manager exit) destroys the Metal handle first.
    Thread-safe: `run()` and `close()` serialize on an internal per-plan RLock; creation-time
    dimensions and format metadata are immutable; copying/pickling is rejected to prevent
    double-destruction of the native handle.
    """

    def __init__(
        self,
        owner: "PqxMetalDylib",
        handle: ctypes.c_void_p,
        *,
        k: int,
        n: int,
        k2: int,
        scale_bf16: bool,
        out_fmt: int,
        backing_refs: Tuple[object, ...],
    ) -> None:
        self._lock = threading.RLock()
        self._owner = owner
        self._lib = owner._lib
        self._handle: Optional[ctypes.c_void_p] = handle
        self._in_features = int(k)
        self._out_features = int(n)
        self._k2 = int(k2)
        self._scale_bf16 = bool(scale_bf16)
        self._out_fmt = int(out_fmt)
        self._backing_refs: Tuple[object, ...] = backing_refs
        self._zero_copy = bool(self._lib.pqx_metal_linear_plan_is_zero_copy(handle))

    @property
    def in_features(self) -> int:
        return self._in_features

    @property
    def out_features(self) -> int:
        return self._out_features

    @property
    def k2(self) -> int:
        return self._k2

    @property
    def scale_bf16(self) -> bool:
        return self._scale_bf16

    @property
    def out_fmt(self) -> int:
        return self._out_fmt

    @property
    def is_zero_copy(self) -> bool:
        return self._zero_copy

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._handle is None

    def __copy__(self):
        raise TypeError("PqxMetalLinearPlan owns a native Metal handle and cannot be copied")

    def __deepcopy__(self, memo):
        raise TypeError("PqxMetalLinearPlan owns a native Metal handle and cannot be copied")

    def __reduce__(self):
        raise TypeError("PqxMetalLinearPlan owns a native Metal handle and cannot be pickled")

    def __reduce_ex__(self, protocol):
        raise TypeError("PqxMetalLinearPlan owns a native Metal handle and cannot be pickled")

    def close(self) -> None:
        with self._lock:
            h = self._handle
            if h is not None:
                self._handle = None
                try:
                    self._lib.pqx_metal_linear_plan_destroy(h)
                finally:
                    self._backing_refs = ()

    def __enter__(self) -> "PqxMetalLinearPlan":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        if not hasattr(self, "_lock"):
            return
        try:
            self.close()
        except Exception:
            pass

    def run(
        self,
        x_u16: np.ndarray,
        *,
        x_bf16: bool = False,
        mode: str = "auto",
        ksplit: int = 1,
    ) -> np.ndarray:
        if mode not in _MODE_TO_CODE:
            raise ValueError(f"Unknown mode {mode!r}; expected 'auto', 'gemv', 'mma', or 'mps'")
        if int(ksplit) <= 0:
            raise ValueError(f"ksplit must be >= 1, got {ksplit}")
        with self._lock:
            h = self._handle
            if h is None:
                raise RuntimeError("PqxMetalLinearPlan has been closed")
            x_c = _prepare_x_u16(x_u16, self._in_features, x_bf16=bool(x_bf16))
            m = int(x_c.shape[0])
            out = np.empty((m, self._out_features), dtype="<f4" if self._out_fmt == OUT_F32 else "<u2")
            if m == 0:
                return out
            rc = self._lib.pqx_metal_linear_plan_run(
                h,
                x_c.ctypes.data,
                out.ctypes.data,
                m,
                int(bool(x_bf16)),
                _MODE_TO_CODE[mode],
                int(ksplit),
            )
            if rc != 0:
                raise RuntimeError(f"pqx_metal_linear_plan_run failed with code {rc}")
            return out


class PqxMetalMoePlan:
    """Persistent GPU MoE slab plan handle wrapping pqx_metal_moe_plan_*.

    Thread-safe: `run()` and `close()` serialize on an internal per-plan RLock; creation-time
    dimensions and activation metadata are immutable; copying/pickling is rejected to prevent
    double-destruction of the native handle.
    """

    def __init__(
        self,
        owner: "PqxMetalDylib",
        handle: ctypes.c_void_p,
        *,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
        num_roles: int,
        act_kind: int,
        clamp_limit: float,
        backing_refs: Tuple[object, ...],
    ) -> None:
        self._lock = threading.RLock()
        self._owner = owner
        self._lib = owner._lib
        self._handle: Optional[ctypes.c_void_p] = handle
        self._hidden_size = int(hidden_size)
        self._intermediate_size = int(intermediate_size)
        self._num_experts = int(num_experts)
        self._num_roles = int(num_roles)
        self._act_kind = int(act_kind)
        self._clamp_limit = float(clamp_limit)
        self._backing_refs: Tuple[object, ...] = backing_refs
        self._zero_copy = bool(self._lib.pqx_metal_moe_plan_is_zero_copy(handle))

    @property
    def hidden_size(self) -> int:
        return self._hidden_size

    @property
    def intermediate_size(self) -> int:
        return self._intermediate_size

    @property
    def num_experts(self) -> int:
        return self._num_experts

    @property
    def num_roles(self) -> int:
        return self._num_roles

    @property
    def act_kind(self) -> int:
        return self._act_kind

    @property
    def clamp_limit(self) -> float:
        return self._clamp_limit

    @property
    def is_zero_copy(self) -> bool:
        return self._zero_copy

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._handle is None

    def __copy__(self):
        raise TypeError("PqxMetalMoePlan owns a native Metal handle and cannot be copied")

    def __deepcopy__(self, memo):
        raise TypeError("PqxMetalMoePlan owns a native Metal handle and cannot be copied")

    def __reduce__(self):
        raise TypeError("PqxMetalMoePlan owns a native Metal handle and cannot be pickled")

    def __reduce_ex__(self, protocol):
        raise TypeError("PqxMetalMoePlan owns a native Metal handle and cannot be pickled")

    def close(self) -> None:
        with self._lock:
            h = self._handle
            if h is not None:
                self._handle = None
                try:
                    self._lib.pqx_metal_moe_plan_destroy(h)
                finally:
                    self._backing_refs = ()

    def __enter__(self) -> "PqxMetalMoePlan":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        if not hasattr(self, "_lock"):
            return
        try:
            self.close()
        except Exception:
            pass

    def run(
        self,
        x_u16: np.ndarray,
        topk_ids: np.ndarray,
        topk_weights: np.ndarray,
        *,
        x_bf16: bool = False,
        w_fmt: int = OUT_F32,
    ) -> np.ndarray:
        with self._lock:
            h = self._handle
            if h is None:
                raise RuntimeError("PqxMetalMoePlan has been closed")
            x_c = _prepare_x_u16(x_u16, self._hidden_size, x_bf16=bool(x_bf16))
            m = int(x_c.shape[0])
            ids_c, w_c, topk = _prepare_moe_routing_numpy(topk_ids, topk_weights, m, self._num_experts, w_fmt)
            out = np.empty((m, self._hidden_size), dtype="<u2")
            if m == 0:
                return out
            rc = self._lib.pqx_metal_moe_plan_run(
                h,
                x_c.ctypes.data,
                ids_c.ctypes.data,
                w_c.ctypes.data,
                out.ctypes.data,
                m,
                topk,
                int(bool(x_bf16)),
                w_fmt,
            )
            if rc != 0:
                raise RuntimeError(f"pqx_metal_moe_plan_run failed with code {rc}")
            return out


class PqxMetalDylib:
    """Thin ctypes wrapper around metal/libpqx_metal.dylib (Apple Silicon Metal)."""

    def __init__(
        self,
        dylib_path: Optional[str | Path] = None,
        metallib_path: Optional[str | Path] = None,
    ) -> None:
        metal_dir = Path(__file__).resolve().parent.parent / "metal"
        self.dylib_path = Path(dylib_path) if dylib_path else (metal_dir / "libpqx_metal.dylib")
        if metallib_path is not None:
            self.metallib_path = Path(metallib_path)
        else:
            prebuilt = metal_dir / "utq1_kernels.metallib"
            self.metallib_path = prebuilt if prebuilt.exists() else (metal_dir / "utq1_kernels.metal")
        if not self.dylib_path.exists():
            raise FileNotFoundError(
                f"Missing {self.dylib_path}. Build first on macOS with: make -C {metal_dir}"
            )
        if not self.metallib_path.exists():
            raise FileNotFoundError(
                f"Missing {self.metallib_path}. Build first on macOS with: make -C {metal_dir}"
            )
        self._lib = ctypes.CDLL(str(self.dylib_path))
        self._bind()
        rc = self._lib.pqx_metal_init(str(self.metallib_path).encode("utf-8"))
        if rc != 0:
            raise RuntimeError(f"pqx_metal_init failed with code {rc}")

    def _bind(self) -> None:
        c_p = ctypes.c_void_p
        c_i = ctypes.c_int32
        c_u64 = ctypes.c_uint64
        c_f = ctypes.c_float

        self._lib.pqx_metal_init.argtypes = [ctypes.c_char_p]
        self._lib.pqx_metal_init.restype = c_i

        self._lib.pqx_metal_device_name.argtypes = [ctypes.c_char_p, c_i]
        self._lib.pqx_metal_device_name.restype = c_i

        self._lib.pqx_metal_codeword_sweep.argtypes = [c_p]
        self._lib.pqx_metal_codeword_sweep.restype = c_i

        self._lib.pqx_metal_decode_tiles.argtypes = [c_p, c_i, c_i, c_i, c_p, c_i, c_p]
        self._lib.pqx_metal_decode_tiles.restype = c_i

        self._lib.pqx_metal_gemv.argtypes = [c_p, c_p, c_p, c_p, c_p, c_p, c_i, c_i, c_i, c_i, c_i, c_i, c_i, c_i]
        self._lib.pqx_metal_gemv.restype = c_i

        self._lib.pqx_metal_prefill_mma.argtypes = [c_p, c_p, c_p, c_p, c_p, c_p, c_i, c_i, c_i, c_i, c_i, c_i, c_i]
        self._lib.pqx_metal_prefill_mma.restype = c_i

        self._lib.pqx_metal_prefill_mps.argtypes = [c_p, c_p, c_p, c_p, c_p, c_p, c_i, c_i, c_i, c_i, c_i, c_i, c_i]
        self._lib.pqx_metal_prefill_mps.restype = c_i

        self._lib.pqx_metal_moe_decode.argtypes = [
            c_p, c_u64, c_p, c_u64, c_p, c_u64, c_p,
            c_p, c_p, c_p, c_p,
            c_i, c_i, c_i, c_i, c_i, c_i, c_i, c_i, c_i, c_f,
        ]
        self._lib.pqx_metal_moe_decode.restype = c_i

        self._lib.pqx_metal_h16_epilogue_isolated.argtypes = [c_p, c_p, c_p, c_p, c_p, c_i, c_i, c_i, c_i]
        self._lib.pqx_metal_h16_epilogue_isolated.restype = c_i

        self._lib.pqx_metal_linear_plan_create.argtypes = [
            c_p, c_p, c_p, c_p, c_i, c_i, c_i, c_i, c_i, c_i, ctypes.POINTER(c_p),
        ]
        self._lib.pqx_metal_linear_plan_create.restype = c_i

        self._lib.pqx_metal_linear_plan_is_zero_copy.argtypes = [c_p]
        self._lib.pqx_metal_linear_plan_is_zero_copy.restype = c_i

        self._lib.pqx_metal_linear_plan_run.argtypes = [c_p, c_p, c_p, c_i, c_i, c_i, c_i]
        self._lib.pqx_metal_linear_plan_run.restype = c_i

        self._lib.pqx_metal_linear_plan_destroy.argtypes = [c_p]
        self._lib.pqx_metal_linear_plan_destroy.restype = None

        self._lib.pqx_metal_moe_plan_create.argtypes = [
            c_p, c_u64, c_p, c_u64, c_p, c_u64, c_p,
            c_i, c_i, c_i, c_i, c_i, c_f, c_i, ctypes.POINTER(c_p),
        ]
        self._lib.pqx_metal_moe_plan_create.restype = c_i

        self._lib.pqx_metal_moe_plan_is_zero_copy.argtypes = [c_p]
        self._lib.pqx_metal_moe_plan_is_zero_copy.restype = c_i

        self._lib.pqx_metal_moe_plan_run.argtypes = [c_p, c_p, c_p, c_p, c_p, c_i, c_i, c_i, c_i]
        self._lib.pqx_metal_moe_plan_run.restype = c_i

        self._lib.pqx_metal_moe_plan_destroy.argtypes = [c_p]
        self._lib.pqx_metal_moe_plan_destroy.restype = None

    def device_name(self) -> str:
        buf = ctypes.create_string_buffer(256)
        self._lib.pqx_metal_device_name(buf, 256)
        return buf.value.decode("utf-8", errors="replace")

    def codeword_sweep(self) -> np.ndarray:
        out = np.empty((65536,), dtype="<f2")
        rc = self._lib.pqx_metal_codeword_sweep(out.ctypes.data)
        if rc != 0:
            raise RuntimeError(f"pqx_metal_codeword_sweep failed: {rc}")
        return out

    def decode_tiles(self, trellis_i16: np.ndarray, k2: int, ids: Optional[np.ndarray] = None) -> np.ndarray:
        validate_k2(k2)
        tr = np.asarray(trellis_i16)
        if tr.ndim != 3 or tr.dtype != np.int16:
            raise ValueError(f"trellis_i16 must be 3D int16, got {tr.shape} {tr.dtype}")
        tiles_k, tiles_n, words = tr.shape
        if tiles_k <= 0 or tiles_n <= 0 or words != 8 * int(k2):
            raise ValueError(f"Invalid trellis shape {tr.shape} for k2={k2}")
        tr_c = np.ascontiguousarray(tr, dtype="<i2")
        if ids is None:
            ids_i32 = np.arange(tiles_n, dtype="<i4")
        else:
            ids_arr = np.asarray(ids)
            if ids_arr.ndim != 1 or not np.issubdtype(ids_arr.dtype, np.integer):
                raise ValueError(f"ids must be 1D integer array, got {ids_arr.shape} {ids_arr.dtype}")
            if ids_arr.size == 0:
                return np.empty((0, tiles_k * 16, 16), dtype="<f2")
            if np.any((ids_arr < 0) | (ids_arr >= tiles_n)):
                raise ValueError(f"ids out of range [0, {tiles_n})")
            ids_i32 = np.ascontiguousarray(ids_arr, dtype="<i4")
        out = np.empty((ids_i32.shape[0], tiles_k * 16, 16), dtype="<f2")
        rc = self._lib.pqx_metal_decode_tiles(
            tr_c.ctypes.data, tiles_k, tiles_n, k2, ids_i32.ctypes.data, ids_i32.shape[0], out.ctypes.data
        )
        if rc != 0:
            raise RuntimeError(f"pqx_metal_decode_tiles failed: {rc}")
        return out

    def linear(
        self,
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
        bias_dtype: Optional[str] = None,
        mode: str = "auto",
        ksplit: int = 1,
    ) -> np.ndarray:
        """Execute UTQ1 linear on Metal via libpqx_metal.dylib (returns raw uint16 for F16/BF16, float32 for F32)."""
        tr, su, sv, x, m, k, n = _validate_dense_numpy(
            trellis_i16, su_u16, sv_u16, x_u16, k2, out_fmt,
            x_bf16=bool(x_bf16), scale_bf16=bool(scale_bf16),
        )
        if mode not in ("auto", "gemv", "mma", "mps"):
            raise ValueError(f"Unknown mode {mode!r}; expected 'auto', 'gemv', 'mma', or 'mps'")
        if int(ksplit) <= 0:
            raise ValueError(f"ksplit must be >= 1, got {ksplit}")
        b_ptr = 0
        b_buf = None
        if bias is not None:
            b_buf = encode_bias_for_metal(bias, out_fmt, expected_n=n, bias_dtype=bias_dtype)
            b_ptr = b_buf.ctypes.data
        out = np.empty((m, n), dtype="<f4" if out_fmt == OUT_F32 else "<u2")
        if m == 0:
            return out

        resolved_mode = ("gemv" if m <= 8 else ("mma" if m <= 64 else "mps")) if mode == "auto" else mode
        if resolved_mode == "gemv":
            rc = self._lib.pqx_metal_gemv(
                tr.ctypes.data, su.ctypes.data, sv.ctypes.data, x.ctypes.data, b_ptr, out.ctypes.data,
                m, k, n, k2, int(ksplit), int(bool(x_bf16)), int(bool(scale_bf16)), out_fmt,
            )
        elif resolved_mode == "mma":
            rc = self._lib.pqx_metal_prefill_mma(
                tr.ctypes.data, su.ctypes.data, sv.ctypes.data, x.ctypes.data, b_ptr, out.ctypes.data,
                m, k, n, k2, int(bool(x_bf16)), int(bool(scale_bf16)), out_fmt,
            )
        else:
            rc = self._lib.pqx_metal_prefill_mps(
                tr.ctypes.data, su.ctypes.data, sv.ctypes.data, x.ctypes.data, b_ptr, out.ctypes.data,
                m, k, n, k2, int(bool(x_bf16)), int(bool(scale_bf16)), out_fmt,
            )
        if rc != 0:
            raise RuntimeError(f"pqx_metal_{resolved_mode} failed with code {rc}")
        return out

    def h16_epilogue_isolated(
        self,
        c32: np.ndarray,
        sv_u16: np.ndarray,
        row_exp: np.ndarray,
        *,
        scale_bf16: bool = False,
        out_fmt: int = OUT_F16,
        bias: Optional[np.ndarray] = None,
        bias_dtype: Optional[str] = None,
    ) -> np.ndarray:
        """Directly test the zero-FP64 Mode H16 epilogue kernel on arbitrary C32/row_exp edge inputs."""
        if out_fmt not in (OUT_F16, OUT_BF16, OUT_F32):
            raise ValueError(f"Invalid out_fmt={out_fmt}")
        c_arr = np.ascontiguousarray(c32, dtype="<f4")
        if c_arr.ndim != 2 or c_arr.shape[0] <= 0 or c_arr.shape[1] <= 0:
            raise ValueError(f"c32 must be non-empty 2D float32, got {c_arr.shape}")
        m, n = c_arr.shape
        sv_c = encode_scale_for_metal(sv_u16, n, scale_bf16=bool(scale_bf16), name="sv_u16")
        re_c = np.ascontiguousarray(row_exp, dtype="<i4")
        if re_c.ndim != 1 or re_c.shape[0] != m:
            raise ValueError(f"row_exp must be 1D int32 of length {m}")
        b_ptr = 0
        b_buf = None
        if bias is not None:
            b_buf = encode_bias_for_metal(bias, out_fmt, expected_n=n, bias_dtype=bias_dtype)
            b_ptr = b_buf.ctypes.data
        out = np.empty((m, n), dtype="<f4" if out_fmt == OUT_F32 else "<u2")
        rc = self._lib.pqx_metal_h16_epilogue_isolated(
            c_arr.ctypes.data, sv_c.ctypes.data, re_c.ctypes.data, b_ptr, out.ctypes.data,
            m, n, int(bool(scale_bf16)), out_fmt,
        )
        if rc != 0:
            raise RuntimeError(f"pqx_metal_h16_epilogue_isolated failed with code {rc}")
        return out

    def create_linear_plan(
        self,
        trellis_i16: np.ndarray,
        su_u16: np.ndarray,
        sv_u16: np.ndarray,
        k2: int,
        *,
        scale_bf16: bool = False,
        out_fmt: int = OUT_F16,
        bias: Optional[np.ndarray] = None,
        bias_dtype: Optional[str] = None,
        zero_copy: bool = False,
    ) -> PqxMetalLinearPlan:
        """Create a persistent dense UTQ1 Metal plan (eliminates per-call weight upload overhead).

        Pass page-aligned arrays (e.g. via `alloc_page_aligned_array`) with `zero_copy=True` to
        use zero-copy UMA `newBufferWithBytesNoCopy` for page-multiple buffers.
        """
        tr_c, su_c, sv_c, k, n = _validate_dense_weights_numpy(
            trellis_i16, su_u16, sv_u16, k2, out_fmt, scale_bf16=bool(scale_bf16)
        )
        b_ptr = 0
        b_buf = None
        if bias is not None:
            b_buf = encode_bias_for_metal(bias, out_fmt, expected_n=n, bias_dtype=bias_dtype)
            b_ptr = b_buf.ctypes.data

        handle = ctypes.c_void_p()
        rc = self._lib.pqx_metal_linear_plan_create(
            tr_c.ctypes.data,
            su_c.ctypes.data,
            sv_c.ctypes.data,
            b_ptr,
            k,
            n,
            int(k2),
            int(bool(scale_bf16)),
            out_fmt,
            1 if zero_copy else 0,
            ctypes.byref(handle),
        )
        if rc != 0 or not handle.value:
            raise RuntimeError(f"pqx_metal_linear_plan_create failed with code {rc}")
        backing: Tuple[object, ...] = (
            (tr_c, su_c, sv_c, b_buf) if zero_copy else ()
        )
        return PqxMetalLinearPlan(
            self,
            handle,
            k=k,
            n=n,
            k2=int(k2),
            scale_bf16=bool(scale_bf16),
            out_fmt=out_fmt,
            backing_refs=backing,
        )

    def create_moe_plan(
        self,
        experts: Sequence[dict],
        *,
        act_kind: int = ACT_SILU,
        clamp_limit: float = 0.0,
        zero_copy: bool = False,
    ) -> PqxMetalMoePlan:
        """Create a persistent MoE UTQ1 Metal slab plan (uploads packed expert slabs once)."""
        tr_slab, su_slab, sv_slab, entries, hidden_size, inter_size, num_experts, num_roles = _pack_moe_experts(
            experts, act_kind, clamp_limit, page_align_slabs=bool(zero_copy)
        )
        handle = ctypes.c_void_p()
        rc = self._lib.pqx_metal_moe_plan_create(
            tr_slab.ctypes.data,
            int(tr_slab.size),
            su_slab.ctypes.data,
            int(su_slab.size),
            sv_slab.ctypes.data,
            int(sv_slab.size),
            ctypes.byref(entries),
            hidden_size,
            inter_size,
            num_experts,
            num_roles,
            act_kind,
            float(clamp_limit),
            1 if zero_copy else 0,
            ctypes.byref(handle),
        )
        if rc != 0 or not handle.value:
            raise RuntimeError(f"pqx_metal_moe_plan_create failed with code {rc}")
        backing: Tuple[object, ...] = (
            (tr_slab, su_slab, sv_slab) if zero_copy else ()
        )
        return PqxMetalMoePlan(
            self,
            handle,
            hidden_size=hidden_size,
            intermediate_size=inter_size,
            num_experts=num_experts,
            num_roles=num_roles,
            act_kind=act_kind,
            clamp_limit=float(clamp_limit),
            backing_refs=backing,
        )

    def moe_forward(
        self,
        experts: Sequence[dict],
        x_u16: np.ndarray,
        topk_ids: np.ndarray,
        topk_weights: np.ndarray,
        *,
        x_bf16: bool = False,
        w_fmt: int = OUT_F32,
        act_kind: int = ACT_SILU,
        clamp_limit: float = 0.0,
    ) -> np.ndarray:
        """Execute UTQ1 MoE (Mode F32 decode or Mode H16 prefill) via libpqx_metal.dylib."""
        tr_slab, su_slab, sv_slab, entries, hidden_size, inter_size, num_experts, num_roles = _pack_moe_experts(
            experts, act_kind, clamp_limit, page_align_slabs=False
        )
        x_c = _prepare_x_u16(x_u16, hidden_size, x_bf16=bool(x_bf16))
        m = int(x_c.shape[0])
        ids_c, w_c, topk = _prepare_moe_routing_numpy(topk_ids, topk_weights, m, num_experts, w_fmt)

        out = np.empty((m, hidden_size), dtype="<u2")
        if m == 0:
            return out

        rc = self._lib.pqx_metal_moe_decode(
            tr_slab.ctypes.data, int(tr_slab.size),
            su_slab.ctypes.data, int(su_slab.size),
            sv_slab.ctypes.data, int(sv_slab.size),
            ctypes.byref(entries),
            x_c.ctypes.data, ids_c.ctypes.data, w_c.ctypes.data, out.ctypes.data,
            m, hidden_size, inter_size, topk, num_experts, num_roles,
            int(bool(x_bf16)), w_fmt, act_kind, float(clamp_limit),
        )
        if rc != 0:
            raise RuntimeError(f"pqx_metal_moe_decode failed with code {rc}")
        return out


def utq1_linear_torch_mps(
    x_torch,
    trellis_i16: np.ndarray,
    su_u16: np.ndarray,
    sv_u16: np.ndarray,
    k2: int,
    *,
    scale_bf16: bool = False,
    bias_torch=None,
    mode: str = "auto",
    metal_lib: Optional[PqxMetalDylib] = None,
):
    """PyTorch MPS interop wrapper: accepts a PyTorch tensor (CPU or MPS) and returns on the same device & dtype."""
    import torch

    lib = metal_lib if metal_lib is not None else PqxMetalDylib()
    orig_dev = x_torch.device
    orig_dtype = x_torch.dtype
    orig_shape = x_torch.shape
    if x_torch.ndim < 2:
        raise ValueError(f"x_torch must be >=2D, got shape {orig_shape}")
    x_cpu = x_torch.detach().to("cpu").contiguous().reshape(-1, orig_shape[-1])
    if orig_dtype == torch.bfloat16:
        x_bf16 = True
        out_fmt = OUT_BF16
        bias_tag = "BF16"
        x_u16 = x_cpu.view(torch.uint16).numpy()
    elif orig_dtype == torch.float16:
        x_bf16 = False
        out_fmt = OUT_F16
        bias_tag = "F16"
        x_u16 = x_cpu.view(torch.uint16).numpy()
    else:
        raise ValueError(f"Unsupported torch dtype {orig_dtype}; expected float16 or bfloat16")

    bias_np = None
    if bias_torch is not None:
        bias_np = bias_torch.detach().to("cpu", dtype=orig_dtype).contiguous().view(torch.uint16).numpy()

    out_u16 = lib.linear(
        trellis_i16, su_u16, sv_u16, x_u16, k2,
        x_bf16=x_bf16, scale_bf16=scale_bf16, out_fmt=out_fmt,
        bias=bias_np, bias_dtype=bias_tag if bias_np is not None else None,
        mode=mode,
    )
    out_t = torch.from_numpy(out_u16).view(orig_dtype).reshape(*orig_shape[:-1], sv_u16.shape[0])
    return out_t.to(orig_dev)
