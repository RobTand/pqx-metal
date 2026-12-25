# SPDX-License-Identifier: MIT
"""PQX v1.0 .safetensors checkpoint loader & fail-closed validator for URTQ1 + passthrough leaves.

Supports:
  - Single-shard (model.safetensors) and sharded (model.safetensors.index.json) checkpoints.
  - Plain JSON (.json), gzip (.json.gz), and Zstandard (.json.zst) quantization_config sidecars
    with streaming 256 MiB bounds and strict JSON parsing (no NaN/Infinity, no duplicate keys).
  - Both explicit `tensor_storage` and compact `leaf_defaults` + `leaf_overrides` schemas (§2.3).
  - Bidirectional type-sensitive metadata parity between config.json and sidecar.
  - Physical shard contiguity, non-overlap, stray-shard rejection, zero-filled pad validation.
  - Fail-closed `must_understand` capability preflight AND physical-to-declared derivation (§3.2).
  - Mandatory physical .urtq1 (and legacy .utq1) magic bytes verification (0x31515455 = 55 54 51 31),
    URTQ1 §5.2 descriptor/rotation/codebook/scale-finiteness/stored_tensors checks, with strict
    per-checkpoint wire-token consistency (never mixing urtq1 and legacy utq1 in one checkpoint).
  - Direct zero-torch binary reading from safetensors shards (handling BF16, F16, F32, I16, I32).
"""

from __future__ import annotations

import gzip
import json
import math
import re
import shutil
import struct
import subprocess
from dataclasses import dataclass
from contextlib import contextmanager
from pathlib import Path
from typing import Any, BinaryIO, Dict, Iterator, List, Optional, Set, Tuple

import numpy as np

from .reference import UTQ1_MAGIC, UTQ1_VALID_K2, bf16_u16_to_f32, f16_u16_to_f32
from .ring import (
    SIDECAR_NGRAM,
    PleSidecarSpec,
    PleValidationError,
    validate_ple_sidecar_file,
)

MAX_SIDECAR_BYTES = 256 * 1024 * 1024
MAX_SAFETENSORS_HEADER_BYTES = 100_000_000

URTQ1_WIRE_PROFILES: Dict[str, Tuple[str, str]] = {
    "urtq1": ("urtq1_cubic", ".urtq1"),
    "utq1": ("utq1_cubic", ".utq1"),
}
URTQ1_QUANT_FORMATS = frozenset(URTQ1_WIRE_PROFILES.keys())
URTQ1_CODEBOOK_TO_FORMAT: Dict[str, str] = {cb: fmt for fmt, (cb, _) in URTQ1_WIRE_PROFILES.items()}
URTQ1_MARKER_SUFFIXES: Tuple[str, ...] = tuple(sfx for _, sfx in URTQ1_WIRE_PROFILES.values())

SUPPORTED_MUST_UNDERSTAND = frozenset(
    {
        "urtq1",
        "utq1",
        "custom_rotation",
        "bf16_scales",
        "per_expert_mixed_k",
        "split_gate_up_k",
        "pad_tensors",
        "per_leaf_activation_precision",
        "per_leaf_activation_precision_v2",
    }
)

ALLOWED_ACTIVATION_FORMATS = frozenset({"bf16", "fp16", "fp8_e4m3", "int8", "nvfp4", "iu4"})
ALLOWED_ACTIVATION_BITS = frozenset({4, 8, 16})

TORCH_TO_WIRE_DTYPE = {
    "torch.int8": "I8",
    "torch.uint8": "U8",
    "torch.int16": "I16",
    "torch.uint16": "U16",
    "torch.int32": "I32",
    "torch.uint32": "U32",
    "torch.int64": "I64",
    "torch.float16": "F16",
    "torch.bfloat16": "BF16",
    "torch.float32": "F32",
    "torch.float8_e4m3fn": "F8_E4M3",
    "torch.float8_e5m2": "F8_E5M2",
}

WIRE_DTYPE_WIDTH = {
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
    "F8_E4M3": 1,
    "F8_E5M2": 1,
}

WIRE_DTYPE_NUMPY = {
    "I8": np.dtype("<i1"),
    "U8": np.dtype("<u1"),
    "I16": np.dtype("<i2"),
    "U16": np.dtype("<u2"),
    "I32": np.dtype("<i4"),
    "U32": np.dtype("<u4"),
    "I64": np.dtype("<i8"),
    "F16": np.dtype("<f2"),
    "BF16": np.dtype("<u2"),  # Raw 16-bit BF16 payload bits
    "F32": np.dtype("<f4"),
}

MULTI_DOT_SUFFIXES = (
    ".ext.trellis",
    ".ext.weight_packed",
    ".ext.weight",
)

UTQ1_ALLOWED_SUFFIXES = frozenset({".ext.trellis", ".utq1", ".su", ".sv", ".bias"})
UTQ1_FORBIDDEN_SUFFIXES = (".mul1", ".trellis", ".suh", ".svh")
UTQ1_FORBIDDEN_META_FIELDS = (
    "hadamard",
    "trellis_bits",
    "mcg",
    "mul1",
    "mul1_multiplier",
    "period16_mask",
    "suh",
    "svh",
)

_EXPERT_LEAF_RE = re.compile(r"^(.*)\.experts\.(\d+)\.([^.]+)$")


class PqxValidationError(ValueError):
    """Raised when a PQX v1.0 checkpoint violates a fail-closed wire contract."""


@dataclass(frozen=True)
class TensorEntry:
    key: str
    shard_path: Path
    dtype: str
    shape: Tuple[int, ...]
    data_start: int
    n_bytes: int


@dataclass(frozen=True)
class LeafDescriptor:
    name: str
    quant_format: str  # "urtq1" | "utq1" | "passthrough" | "fp16" | "bf16"
    bits_per_weight: Optional[float]
    k2: Optional[int]
    in_features: Optional[int]
    out_features: Optional[int]
    scale_dtype: Optional[str]  # "F16" | "BF16" | None
    tensors: Dict[str, TensorEntry]  # suffix (e.g. ".ext.trellis", ".su", ".weight") -> TensorEntry
    activation_format: Optional[str] = None  # optional per-leaf activation format (Metal executes A16)
    activation_bits: Optional[int] = None  # optional per-leaf activation bits (Metal executes A16)

    @property
    def is_urtq1(self) -> bool:
        return self.quant_format in URTQ1_QUANT_FORMATS


def _reject_json_constant(token: str) -> Any:
    raise PqxValidationError(f"Non-standard JSON constant forbidden: {token!r}")


def _reject_duplicate_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise PqxValidationError(f"Duplicate JSON object key forbidden: {k!r}")
        out[k] = v
    return out


def _strict_json_loads(text: str, *, source: str) -> Any:
    try:
        return json.loads(
            text,
            parse_constant=_reject_json_constant,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except PqxValidationError:
        raise
    except Exception as exc:
        raise PqxValidationError(f"Malformed JSON in {source}: {exc}") from exc


def _json_equal_strict(a: Any, b: Any) -> bool:
    """Recursive type-sensitive JSON equality (rejects bool/int/float cross-type conflation)."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        if a.keys() != b.keys():
            return False
        return all(_json_equal_strict(a[k], b[k]) for k in a)
    if isinstance(a, list):
        if len(a) != len(b):
            return False
        return all(_json_equal_strict(x, y) for x, y in zip(a, b))
    return a == b


def _is_non_bool_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _split_leaf_and_suffix(key: str) -> Tuple[str, str]:
    for sfx in MULTI_DOT_SUFFIXES:
        if key.endswith(sfx):
            leaf = key[: -len(sfx)]
            if not leaf or leaf == "ext" or leaf.endswith(".ext"):
                raise PqxValidationError(f"Illegal leaf name in key {key!r}")
            return leaf, sfx
    dot = key.rfind(".")
    if dot <= 0:
        raise PqxValidationError(f"Tensor key has no suffix: {key!r}")
    leaf, sfx = key[:dot], key[dot:]
    if leaf == "ext" or leaf.endswith(".ext"):
        raise PqxValidationError(f"Illegal leaf name ending in .ext: {key!r}")
    return leaf, sfx


def _read_bounded_stream(stream: Any, max_bytes: int, label: str) -> bytes:
    chunks: List[bytes] = []
    total = 0
    while True:
        chunk = stream.read(min(1024 * 1024, max_bytes + 1 - total))
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise PqxValidationError(f"Decompressed {label} exceeds {max_bytes} byte limit")
        chunks.append(chunk)
    return b"".join(chunks)


def _decompress_gzip_file_bounded(path: Path, *, max_bytes: int) -> bytes:
    try:
        with gzip.open(path, "rb") as gz:
            return _read_bounded_stream(gz, max_bytes, path.name)
    except PqxValidationError:
        raise
    except Exception as exc:
        raise PqxValidationError(f"Failed to decompress gzip sidecar {path.name}: {exc}") from exc


def _decompress_zstd_file_bounded(path: Path, *, max_bytes: int) -> bytes:
    """Stream-decompress a .zst file with strict max_bytes cap before full materialization."""
    try:
        import zstandard as zstd  # type: ignore

        dctx = zstd.ZstdDecompressor()
        with path.open("rb") as raw_f, dctx.stream_reader(raw_f) as reader:
            return _read_bounded_stream(reader, max_bytes, path.name)
    except ImportError:
        pass
    except PqxValidationError:
        raise
    except Exception as exc:
        raise PqxValidationError(f"zstandard decompression failed for {path.name}: {exc}") from exc

    try:
        from compression import zstd as std_zstd  # type: ignore  # Python 3.14+

        with std_zstd.open(path, "rb") as reader:
            return _read_bounded_stream(reader, max_bytes, path.name)
    except ImportError:
        pass
    except PqxValidationError:
        raise
    except Exception as exc:
        raise PqxValidationError(f"compression.zstd failed for {path.name}: {exc}") from exc

    zstd_bin = shutil.which("zstd")
    if zstd_bin is None:
        for cand in ("/usr/bin/zstd", "/opt/homebrew/bin/zstd", "/usr/local/bin/zstd"):
            if Path(cand).is_file():
                zstd_bin = cand
                break
    if zstd_bin is not None:
        proc = subprocess.Popen(
            [zstd_bin, "-dc", "--no-progress", str(path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert proc.stdout is not None and proc.stderr is not None
        chunks: List[bytes] = []
        total = 0
        try:
            while True:
                chunk = proc.stdout.read(min(1024 * 1024, max_bytes + 1 - total))
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    proc.kill()
                    proc.wait()
                    raise PqxValidationError(f"Decompressed {path.name} exceeds {max_bytes} byte limit")
                chunks.append(chunk)
            stderr_bytes = proc.stderr.read()
            rc = proc.wait()
        finally:
            proc.stdout.close()
            proc.stderr.close()
        if rc != 0:
            raise PqxValidationError(
                f"zstd decompression failed (rc={rc}): {stderr_bytes.decode('utf-8', 'replace').strip()}"
            )
        return b"".join(chunks)

    raise PqxValidationError(
        "zstandard package or `zstd` CLI is required to read quantization_config.json.zst "
        "(pip install zstandard or brew install zstd)"
    )


def _load_sidecar_json(model_dir: Path) -> Dict[str, Any]:
    candidates = [
        model_dir / "quantization_config.json",
        model_dir / "quantization_config.json.zst",
        model_dir / "quantization_config.json.gz",
    ]
    present = [p for p in candidates if p.exists() or p.is_symlink()]
    if len(present) == 0:
        raise PqxValidationError(f"Missing quantization_config.json(.zst/.gz) sidecar in {model_dir}")
    if len(present) > 1:
        raise PqxValidationError(
            f"Multiple quantization_config sidecars found in {model_dir}: {[p.name for p in present]}"
        )
    sidecar = present[0]
    if sidecar.suffix == ".gz":
        data = _decompress_gzip_file_bounded(sidecar, max_bytes=MAX_SIDECAR_BYTES)
    elif sidecar.suffix == ".zst":
        data = _decompress_zstd_file_bounded(sidecar, max_bytes=MAX_SIDECAR_BYTES)
    else:
        if sidecar.stat().st_size > MAX_SIDECAR_BYTES:
            raise PqxValidationError(f"Sidecar {sidecar.name} exceeds {MAX_SIDECAR_BYTES} byte limit")
        data = sidecar.read_bytes()
    obj = _strict_json_loads(data.decode("utf-8"), source=sidecar.name)
    if not isinstance(obj, dict):
        raise PqxValidationError(f"Sidecar {sidecar.name} must decode to a JSON object")
    return obj


def _read_safetensors_header(shard_path: Path) -> Tuple[int, int, Dict[str, Any]]:
    file_size = shard_path.stat().st_size
    if file_size < 8:
        raise PqxValidationError(f"Truncated safetensors shard: {shard_path}")
    with shard_path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        if header_len > MAX_SAFETENSORS_HEADER_BYTES or 8 + header_len > file_size:
            raise PqxValidationError(f"Invalid safetensors header length {header_len} in {shard_path}")
        raw_hdr = f.read(header_len)
    header = _strict_json_loads(raw_hdr.decode("utf-8"), source=shard_path.name)
    if not isinstance(header, dict):
        raise PqxValidationError(f"Safetensors header must be a JSON object: {shard_path}")
    data_base = 8 + header_len
    return data_base, file_size, header


class PqxCheckpoint:
    """Validated PQX v1.0 checkpoint reader (UTQ1 + mixed BF16/FP16 passthrough)."""

    def __init__(self, model_dir: str | Path, *, verify_utq1_magic: bool = True) -> None:
        if not verify_utq1_magic:
            raise PqxValidationError(
                "verify_utq1_magic=False is forbidden by PQX v1.0 fail-closed validation contract"
            )
        self.model_dir = Path(model_dir)
        if not self.model_dir.is_dir():
            raise PqxValidationError(f"Checkpoint directory does not exist: {self.model_dir}")

        cfg_path = self.model_dir / "config.json"
        if not cfg_path.exists():
            raise PqxValidationError(f"Missing config.json in {self.model_dir}")
        cfg_obj = _strict_json_loads(cfg_path.read_text(encoding="utf-8"), source="config.json")
        if not isinstance(cfg_obj, dict):
            raise PqxValidationError("config.json must be a JSON object")
        self.config: Dict[str, Any] = cfg_obj
        self.quant_config: Dict[str, Any] = _load_sidecar_json(self.model_dir)

        self._validate_top_level()
        self._shard_fhs: Optional[Dict[Path, BinaryIO]] = None
        self.has_pad_tensors: bool = False
        self.ple_sidecar: Optional[PleSidecarSpec] = None
        self.tensors: Dict[str, TensorEntry] = self._index_shards()
        with self.open_shards():
            self.leaves: Dict[str, LeafDescriptor] = self._build_and_validate_leaves()
        self._validate_derived_must_understand()

    @contextmanager
    def open_shards(self) -> Iterator[None]:
        """Keep shard file handles open across batched reads to avoid per-tensor open/close overhead."""
        if self._shard_fhs is not None:
            yield
            return
        cache: Dict[Path, BinaryIO] = {}
        self._shard_fhs = cache
        try:
            yield
        finally:
            self._shard_fhs = None
            for fh in cache.values():
                try:
                    fh.close()
                except Exception:
                    pass

    def _validate_top_level(self) -> None:
        qc = self.quant_config
        qmethod = qc.get("quant_method")
        if qmethod != "pqx":
            raise PqxValidationError(f"Expected quant_method='pqx', got {qmethod!r}")
        fver = qc.get("format_version")
        if fver != "1.0":
            raise PqxValidationError(f"Expected format_version='1.0', got {fver!r}")
        cprof = qc.get("compat_profile")
        if cprof != "pqx-1.0":
            raise PqxValidationError(f"Expected compat_profile='pqx-1.0', got {cprof!r}")
        bits_val = qc.get("bits")
        if (
            isinstance(bits_val, bool)
            or not isinstance(bits_val, (int, float))
            or not math.isfinite(float(bits_val))
            or float(bits_val) <= 0.0
        ):
            raise PqxValidationError(f"Invalid or missing required summary field bits={bits_val!r}")
        cb_summary = qc.get("codebook")
        if not isinstance(cb_summary, str) or cb_summary not in URTQ1_CODEBOOK_TO_FORMAT:
            raise PqxValidationError(
                f"Invalid or missing required summary field codebook={cb_summary!r} "
                f"(expected 'urtq1_cubic' or legacy 'utq1_cubic')"
            )
        self.wire_format: str = URTQ1_CODEBOOK_TO_FORMAT[cb_summary]
        self.wire_codebook: str = cb_summary
        self.wire_marker_suffix: str = URTQ1_WIRE_PROFILES[self.wire_format][1]

        must = qc.get("must_understand")
        if (
            not isinstance(must, list)
            or not all(isinstance(tok, str) for tok in must)
            or len(must) != len(set(must))
        ):
            raise PqxValidationError(f"Invalid must_understand field: {must!r}")
        unsupported = [tok for tok in must if tok not in SUPPORTED_MUST_UNDERSTAND]
        if unsupported:
            raise PqxValidationError(f"Fail-closed: unsupported must_understand tokens {unsupported}")
        mixed_wire = sorted((set(must) & URTQ1_QUANT_FORMATS) - {self.wire_format})
        if mixed_wire:
            raise PqxValidationError(
                f"Fail-closed: checkpoint codebook {cb_summary!r} cannot mix must_understand wire tokens {mixed_wire}"
            )

        # Bidirectional type-sensitive parity between config.json["quantization_config"] and sidecar.
        summary = self.config.get("quantization_config")
        if not isinstance(summary, dict):
            raise PqxValidationError("config.json missing required 'quantization_config' summary object")
        sidecar_only = {"tensor_storage", "leaf_defaults", "leaf_overrides"}
        for bad in sidecar_only:
            if bad in summary:
                raise PqxValidationError(f"config.json['quantization_config'] must not contain {bad!r}")
        expected_summary = {k: v for k, v in qc.items() if k not in sidecar_only}
        if not _json_equal_strict(summary, expected_summary):
            raise PqxValidationError(
                "Metadata parity mismatch between config.json['quantization_config'] and sidecar"
            )

    def _index_shards(self) -> Dict[str, TensorEntry]:
        index_path = self.model_dir / "model.safetensors.index.json"
        single_path = self.model_dir / "model.safetensors"
        all_safetensors = sorted(p.name for p in self.model_dir.glob("*.safetensors"))
        shard_files: List[Path] = []
        weight_map: Optional[Dict[str, str]] = None
        declared_total_size: Optional[int] = None

        if index_path.exists():
            if single_path.exists():
                raise PqxValidationError(
                    f"Ambiguous checkpoint: both model.safetensors and model.safetensors.index.json exist in {self.model_dir}"
                )
            idx_obj = _strict_json_loads(index_path.read_text(encoding="utf-8"), source=index_path.name)
            if not isinstance(idx_obj, dict):
                raise PqxValidationError(f"Invalid JSON object in {index_path}")
            wm = idx_obj.get("weight_map")
            if not isinstance(wm, dict) or not wm or not all(
                isinstance(k, str) and isinstance(v, str) for k, v in wm.items()
            ):
                raise PqxValidationError(f"Invalid weight_map in {index_path}")
            weight_map = wm
            meta = idx_obj.get("metadata")
            if not isinstance(meta, dict) or "total_size" not in meta:
                raise PqxValidationError(f"Indexed checkpoint {index_path} missing required metadata.total_size")
            ts_val = meta["total_size"]
            if not _is_non_bool_int(ts_val) or ts_val < 0:
                raise PqxValidationError(f"Invalid metadata.total_size in {index_path}: {ts_val!r}")
            declared_total_size = ts_val

            seen_names = sorted(set(weight_map.values()))
            for name in seen_names:
                if Path(name).name != name or not name.endswith(".safetensors"):
                    raise PqxValidationError(f"Illegal shard filename in weight_map: {name!r}")
            stray = sorted(set(all_safetensors) - set(seen_names))
            if SIDECAR_NGRAM in stray:
                stray.remove(SIDECAR_NGRAM)
                try:
                    self.ple_sidecar = validate_ple_sidecar_file(self.model_dir / SIDECAR_NGRAM)
                except PleValidationError as exc:
                    raise PqxValidationError(f"Invalid {SIDECAR_NGRAM} PLE sidecar: {exc}") from exc
            if stray:
                raise PqxValidationError(
                    f"Fail-closed: unreferenced/unsupported safetensors shard(s) in {self.model_dir}: {stray}"
                )
            shard_files = [self.model_dir / name for name in seen_names]
        elif single_path.exists():
            stray = [name for name in all_safetensors if name != "model.safetensors"]
            if SIDECAR_NGRAM in stray:
                stray.remove(SIDECAR_NGRAM)
                try:
                    self.ple_sidecar = validate_ple_sidecar_file(self.model_dir / SIDECAR_NGRAM)
                except PleValidationError as exc:
                    raise PqxValidationError(f"Invalid {SIDECAR_NGRAM} PLE sidecar: {exc}") from exc
            if stray:
                raise PqxValidationError(
                    f"Fail-closed: stray/unsupported safetensors shard(s) alongside model.safetensors: {stray}"
                )
            shard_files = [single_path]
        else:
            raise PqxValidationError(
                f"Neither model.safetensors nor model.safetensors.index.json in {self.model_dir}"
            )

        tensors: Dict[str, TensorEntry] = {}
        all_physical_keys: Set[str] = set()
        actual_total_bytes = 0
        for sp in shard_files:
            if not sp.exists():
                raise PqxValidationError(f"Missing safetensors shard: {sp}")
            data_base, file_size, header = _read_safetensors_header(sp)
            payload_len = file_size - data_base
            intervals: List[Tuple[int, int, str]] = []
            pad_entries: List[Tuple[int, int, str]] = []

            for key, info in header.items():
                if key == "__metadata__":
                    if not isinstance(info, dict) or not all(
                        isinstance(mk, str) and isinstance(mv, str) for mk, mv in info.items()
                    ):
                        raise PqxValidationError(f"Invalid __metadata__ in {sp.name}")
                    continue
                if not isinstance(info, dict):
                    raise PqxValidationError(f"Invalid tensor header entry for {key!r} in {sp.name}")
                dtype = info.get("dtype")
                shape_raw = info.get("shape")
                offsets = info.get("data_offsets")
                if not isinstance(dtype, str) or dtype not in WIRE_DTYPE_WIDTH:
                    raise PqxValidationError(f"Unsupported wire dtype {dtype!r} on tensor {key!r}")
                if not isinstance(shape_raw, list) or not all(_is_non_bool_int(d) and d >= 0 for d in shape_raw):
                    raise PqxValidationError(f"Invalid shape {shape_raw!r} on tensor {key!r}")
                if (
                    not isinstance(offsets, list)
                    or len(offsets) != 2
                    or not _is_non_bool_int(offsets[0])
                    or not _is_non_bool_int(offsets[1])
                ):
                    raise PqxValidationError(f"Invalid data_offsets {offsets!r} on tensor {key!r}")
                off0, off1 = offsets[0], offsets[1]
                if off0 < 0 or off1 < off0 or off1 > payload_len:
                    raise PqxValidationError(
                        f"Out-of-bounds data_offsets [{off0}, {off1}] on {key!r} (payload={payload_len})"
                    )
                shape = tuple(shape_raw)
                n_bytes = off1 - off0
                expected_bytes = math.prod(shape) * WIRE_DTYPE_WIDTH[dtype]
                if n_bytes != expected_bytes:
                    raise PqxValidationError(
                        f"Byte size mismatch on {key!r}: header {n_bytes} != expected {expected_bytes}"
                    )
                if key in all_physical_keys:
                    raise PqxValidationError(f"Duplicate tensor key across shards: {key!r}")
                if weight_map is not None:
                    mapped = weight_map.get(key)
                    if mapped != sp.name:
                        raise PqxValidationError(
                            f"Tensor {key!r} in shard {sp.name!r} does not match weight_map entry {mapped!r}"
                        )
                all_physical_keys.add(key)
                actual_total_bytes += n_bytes
                intervals.append((off0, off1, key))

                if key.startswith("__pqx_pad__."):
                    if dtype != "U8" or len(shape) != 1:
                        raise PqxValidationError(f"Pad tensor {key!r} must be 1D U8, got {dtype} {shape}")
                    self.has_pad_tensors = True
                    pad_entries.append((data_base + off0, n_bytes, key))
                    continue

                tensors[key] = TensorEntry(
                    key=key,
                    shard_path=sp,
                    dtype=dtype,
                    shape=shape,
                    data_start=data_base + off0,
                    n_bytes=n_bytes,
                )

            # Enforce strict non-overlapping contiguity from 0..payload_len.
            intervals.sort(key=lambda t: (t[0], t[1]))
            cursor = 0
            for off0, off1, kname in intervals:
                if off0 != cursor:
                    raise PqxValidationError(
                        f"Non-contiguous or overlapping safetensors offset in {sp.name} at {kname!r}: "
                        f"expected {cursor}, got {off0}"
                    )
                cursor = off1
            if cursor != payload_len:
                raise PqxValidationError(
                    f"Trailing unindexed bytes in {sp.name}: covered {cursor} != payload {payload_len}"
                )

            # Enforce zero-filled pad tensor payloads.
            if pad_entries:
                with sp.open("rb") as pf:
                    for pstart, plen, pname in pad_entries:
                        pf.seek(pstart)
                        rem = plen
                        while rem > 0:
                            buf = pf.read(min(rem, 1024 * 1024))
                            if len(buf) != min(rem, 1024 * 1024):
                                raise PqxValidationError(f"Truncated pad tensor {pname!r} in {sp.name}")
                            if any(buf):
                                raise PqxValidationError(f"Non-zero byte in pad tensor {pname!r} in {sp.name}")
                            rem -= len(buf)

        if weight_map is not None:
            missing_wm = set(weight_map.keys()) - all_physical_keys
            if missing_wm:
                raise PqxValidationError(
                    f"weight_map references tensor(s) absent from shards: {sorted(missing_wm)[:5]}"
                )
            if declared_total_size is not None and declared_total_size != actual_total_bytes:
                raise PqxValidationError(
                    f"index metadata.total_size={declared_total_size} != actual total tensor bytes {actual_total_bytes}"
                )

        if not tensors:
            raise PqxValidationError(f"No non-pad tensors found in {self.model_dir}")
        return tensors

    def _effective_leaf_meta(self, leaf_name: str) -> Dict[str, Any]:
        qc = self.quant_config
        if "tensor_storage" in qc:
            ts = qc["tensor_storage"]
            if not isinstance(ts, dict):
                raise PqxValidationError("tensor_storage must be a JSON object")
            if "leaf_defaults" in qc or "leaf_overrides" in qc:
                raise PqxValidationError("Sidecar cannot combine tensor_storage with leaf_defaults/leaf_overrides")
            if leaf_name not in ts:
                raise PqxValidationError(f"Physical leaf {leaf_name!r} missing from tensor_storage")
            if not isinstance(ts[leaf_name], dict):
                raise PqxValidationError(f"tensor_storage[{leaf_name!r}] must be a JSON object")
            return dict(ts[leaf_name])
        if "leaf_defaults" not in qc or not isinstance(qc["leaf_defaults"], dict):
            raise PqxValidationError("Sidecar must contain either tensor_storage or leaf_defaults object")
        defaults = dict(qc["leaf_defaults"])
        overrides = qc.get("leaf_overrides", {})
        if not isinstance(overrides, dict):
            raise PqxValidationError("leaf_overrides must be a JSON object")
        ov = overrides.get(leaf_name)
        if ov is None:
            return defaults
        if not isinstance(ov, dict):
            raise PqxValidationError(f"leaf_overrides[{leaf_name!r}] must be a JSON object")
        if "quant_format" in ov and ov["quant_format"] != defaults.get("quant_format"):
            # Per §2.3: explicit quant_format change uses override alone
            return dict(ov)
        merged = dict(defaults)
        for k, v in ov.items():
            if k in ("rotation", "compute_hint") and isinstance(v, dict) and isinstance(merged.get(k), dict):
                sub = dict(merged[k])
                sub.update(v)
                merged[k] = sub
            else:
                merged[k] = v
        return merged

    def _get_shard_fh(self, shard_path: Path) -> Tuple[BinaryIO, bool]:
        if self._shard_fhs is not None:
            fh = self._shard_fhs.get(shard_path)
            if fh is None:
                fh = shard_path.open("rb")
                self._shard_fhs[shard_path] = fh
            return fh, False
        return shard_path.open("rb"), True

    def _read_raw_bytes(self, entry: TensorEntry) -> bytes:
        fh, should_close = self._get_shard_fh(entry.shard_path)
        try:
            fh.seek(entry.data_start)
            data = fh.read(entry.n_bytes)
        finally:
            if should_close:
                fh.close()
        if len(data) != entry.n_bytes:
            raise PqxValidationError(f"Short read on tensor {entry.key!r}")
        return data

    def _read_into_buffer(self, entry: TensorEntry, dst: memoryview) -> None:
        if dst.nbytes != entry.n_bytes:
            raise PqxValidationError(f"Buffer size {dst.nbytes} != tensor {entry.key!r} n_bytes={entry.n_bytes}")
        fh, should_close = self._get_shard_fh(entry.shard_path)
        try:
            fh.seek(entry.data_start)
            n_read = fh.readinto(dst)
        finally:
            if should_close:
                fh.close()
        if n_read != entry.n_bytes:
            raise PqxValidationError(f"Short read into buffer on tensor {entry.key!r}: {n_read} != {entry.n_bytes}")

    def _validate_stored_tensors(self, leaf_name: str, meta: Dict[str, Any], sfx_map: Dict[str, Any]) -> None:
        if "stored_tensors" not in meta:
            return
        st = meta["stored_tensors"]
        if not isinstance(st, dict):
            raise PqxValidationError(f"stored_tensors on {leaf_name!r} must be a JSON object")
        phys_by_key = {e.key: e for e in sfx_map.values()}
        if set(st.keys()) != set(phys_by_key.keys()):
            raise PqxValidationError(
                f"stored_tensors key mismatch on {leaf_name!r}: "
                f"meta={sorted(st.keys())} vs physical={sorted(phys_by_key.keys())}"
            )
        for tkey, tmeta in st.items():
            if not isinstance(tmeta, dict):
                raise PqxValidationError(f"Invalid stored_tensors entry {tkey!r} on {leaf_name!r}")
            pe = phys_by_key[tkey]
            raw_dt = tmeta.get("dtype")
            norm_dt = TORCH_TO_WIRE_DTYPE.get(raw_dt, raw_dt) if isinstance(raw_dt, str) else raw_dt
            if norm_dt != pe.dtype:
                raise PqxValidationError(
                    f"stored_tensors dtype mismatch on {tkey!r}: meta={raw_dt!r} vs physical={pe.dtype!r}"
                )
            if tmeta.get("shape") != list(pe.shape):
                raise PqxValidationError(
                    f"stored_tensors shape mismatch on {tkey!r}: meta={tmeta.get('shape')!r} vs physical={list(pe.shape)!r}"
                )
            if not _is_non_bool_int(tmeta.get("n_bytes")) or tmeta.get("n_bytes") != pe.n_bytes:
                raise PqxValidationError(
                    f"stored_tensors n_bytes mismatch on {tkey!r}: meta={tmeta.get('n_bytes')!r} vs physical={pe.n_bytes}"
                )

    def _build_and_validate_leaves(self) -> Dict[str, LeafDescriptor]:
        grouped: Dict[str, Dict[str, TensorEntry]] = {}
        for key, entry in self.tensors.items():
            leaf, sfx = _split_leaf_and_suffix(key)
            grouped.setdefault(leaf, {})[sfx] = entry

        ple_prefix = self.ple_sidecar.prefix if self.ple_sidecar is not None else None
        if ple_prefix is not None and ple_prefix in grouped:
            raise PqxValidationError(f"PLE sidecar prefix {ple_prefix!r} collides with main-shard leaf")

        known_leaves = set(grouped.keys()) | ({ple_prefix} if ple_prefix is not None else set())
        if "tensor_storage" in self.quant_config:
            ts = self.quant_config["tensor_storage"]
            if not isinstance(ts, dict):
                raise PqxValidationError("tensor_storage must be a JSON object")
            extra = set(ts.keys()) - known_leaves
            if extra:
                raise PqxValidationError(f"tensor_storage declares leaves absent from shards: {sorted(extra)[:5]}")
            if ple_prefix is not None and ple_prefix in ts:
                ple_meta = ts[ple_prefix]
                if not isinstance(ple_meta, dict):
                    raise PqxValidationError(f"tensor_storage[{ple_prefix!r}] must be a JSON object")
                assert self.ple_sidecar is not None
                self._validate_stored_tensors(ple_prefix, ple_meta, self.ple_sidecar.tensors)
        elif "leaf_overrides" in self.quant_config:
            overrides = self.quant_config["leaf_overrides"]
            if not isinstance(overrides, dict):
                raise PqxValidationError("leaf_overrides must be a JSON object")
            extra_ov = set(overrides.keys()) - known_leaves
            if extra_ov:
                raise PqxValidationError(f"leaf_overrides declares leaves absent from shards: {sorted(extra_ov)[:5]}")

        leaves: Dict[str, LeafDescriptor] = {}
        for leaf_name, sfx_map in grouped.items():
            meta = self._effective_leaf_meta(leaf_name)
            self._validate_stored_tensors(leaf_name, meta, sfx_map)
            qfmt = meta.get("quant_format") or "passthrough"

            if qfmt in URTQ1_QUANT_FORMATS:
                tag = qfmt.upper()
                if qfmt != self.wire_format:
                    raise PqxValidationError(
                        f"Leaf {leaf_name!r} quant_format={qfmt!r} does not match checkpoint wire format "
                        f"{self.wire_format!r} (codebook={self.wire_codebook!r})"
                    )
                marker_sfx = self.wire_marker_suffix
                other_markers = tuple(s for s in URTQ1_MARKER_SUFFIXES if s != marker_sfx)
                allowed_suffixes = frozenset({".ext.trellis", marker_sfx, ".su", ".sv", ".bias"})

                for bad_field in UTQ1_FORBIDDEN_META_FIELDS:
                    if bad_field in meta:
                        raise PqxValidationError(
                            f"{tag} leaf {leaf_name!r} contains forbidden legacy metadata field {bad_field!r}"
                        )
                for bad_sfx in UTQ1_FORBIDDEN_SUFFIXES + other_markers:
                    if bad_sfx in sfx_map:
                        raise PqxValidationError(f"{tag} leaf {leaf_name!r} has forbidden legacy suffix {bad_sfx!r}")
                unknown_sfx = set(sfx_map.keys()) - allowed_suffixes
                if unknown_sfx:
                    raise PqxValidationError(
                        f"{tag} leaf {leaf_name!r} has unsupported suffix(es): {sorted(unknown_sfx)}"
                    )
                for req in (".ext.trellis", marker_sfx, ".su", ".sv"):
                    if req not in sfx_map:
                        raise PqxValidationError(f"{tag} leaf {leaf_name!r} missing required tensor {req!r}")

                # §5.2 codebook validation (required explicitly in effective leaf descriptor)
                if "codebook" not in meta or meta["codebook"] != self.wire_codebook:
                    raise PqxValidationError(
                        f"{tag} leaf {leaf_name!r} missing or invalid codebook={meta.get('codebook')!r} "
                        f"(expected {self.wire_codebook!r})"
                    )

                tr_e = sfx_map[".ext.trellis"]
                mk_e = sfx_map[marker_sfx]
                su_e = sfx_map[".su"]
                sv_e = sfx_map[".sv"]

                if mk_e.dtype != "I32" or mk_e.shape != () or mk_e.n_bytes != 4:
                    raise PqxValidationError(f"{tag} marker {mk_e.key!r} must be scalar I32 (4 bytes)")
                magic_val = struct.unpack("<I", self._read_raw_bytes(mk_e))[0]
                if magic_val != UTQ1_MAGIC:
                    raise PqxValidationError(
                        f"{tag} marker mismatch on {mk_e.key!r}: got 0x{magic_val:08X}, expected 0x{UTQ1_MAGIC:08X}"
                    )

                if tr_e.dtype != "I16" or len(tr_e.shape) != 3:
                    raise PqxValidationError(f"{tag} trellis {tr_e.key!r} must be 3D I16, got {tr_e.dtype} {tr_e.shape}")
                tiles_k, tiles_n, tile_words = tr_e.shape
                if tiles_k <= 0 or tiles_n <= 0 or tile_words % 8 != 0 or (tile_words // 8) not in UTQ1_VALID_K2:
                    raise PqxValidationError(f"Invalid {tag} trellis shape {tr_e.shape} on {leaf_name!r}")
                k2 = tile_words // 8
                bpw = k2 / 2.0
                if "bits_per_weight" not in meta:
                    raise PqxValidationError(f"{tag} leaf {leaf_name!r} missing required bits_per_weight")
                mb = meta["bits_per_weight"]
                if isinstance(mb, bool) or not isinstance(mb, (int, float)) or float(mb) != bpw:
                    raise PqxValidationError(
                        f"bits_per_weight mismatch on {leaf_name!r}: meta={mb!r} vs wire={bpw}"
                    )
                if "tile_words" in meta:
                    mtw = meta["tile_words"]
                    if not _is_non_bool_int(mtw) or mtw != tile_words:
                        raise PqxValidationError(
                            f"tile_words mismatch on {leaf_name!r}: meta={mtw!r} vs wire={tile_words}"
                        )

                in_f, out_f = tiles_k * 16, tiles_n * 16
                if "logical_shape" in meta:
                    ls = meta["logical_shape"]
                    if (
                        not isinstance(ls, list)
                        or len(ls) != 2
                        or not _is_non_bool_int(ls[0])
                        or not _is_non_bool_int(ls[1])
                        or ls != [in_f, out_f]
                    ):
                        raise PqxValidationError(
                            f"logical_shape mismatch on {leaf_name!r}: meta={ls!r} vs wire={[in_f, out_f]}"
                        )
                if su_e.shape != (in_f,) or sv_e.shape != (out_f,):
                    raise PqxValidationError(
                        f"Scale shape mismatch on {leaf_name!r}: su={su_e.shape} vs ({in_f},), sv={sv_e.shape} vs ({out_f},)"
                    )
                if su_e.dtype not in ("F16", "BF16") or sv_e.dtype != su_e.dtype:
                    raise PqxValidationError(
                        f"{tag} scales on {leaf_name!r} must share dtype F16 or BF16; got su={su_e.dtype}, sv={sv_e.dtype}"
                    )

                # §5.2 rotation descriptor validation
                expected_rot_scale = "fp16" if su_e.dtype == "F16" else "bf16"
                rot = meta.get("rotation")
                expected_rot = {
                    "kind": "none",
                    "block_size": 0,
                    "sides": "none",
                    "scale_dtype": expected_rot_scale,
                }
                if not isinstance(rot, dict) or not _json_equal_strict(rot, expected_rot):
                    raise PqxValidationError(
                        f"{tag} leaf {leaf_name!r} rotation mismatch: got {rot!r}, expected {expected_rot!r}"
                    )

                # §5.2 scale finiteness validation (no NaN/Inf in su or sv)
                su_raw = np.frombuffer(self._read_raw_bytes(su_e), dtype="<u2")
                sv_raw = np.frombuffer(self._read_raw_bytes(sv_e), dtype="<u2")
                su_f32 = bf16_u16_to_f32(su_raw) if su_e.dtype == "BF16" else f16_u16_to_f32(su_raw)
                sv_f32 = bf16_u16_to_f32(sv_raw) if sv_e.dtype == "BF16" else f16_u16_to_f32(sv_raw)
                if not (np.all(np.isfinite(su_f32)) and np.all(np.isfinite(sv_f32))):
                    raise PqxValidationError(f"{tag} leaf {leaf_name!r} contains non-finite (NaN/Inf) su/sv scales")

                if ".bias" in sfx_map:
                    b_e = sfx_map[".bias"]
                    if b_e.shape != (out_f,) or b_e.dtype not in ("F16", "BF16", "F32"):
                        raise PqxValidationError(f"Invalid bias on {leaf_name!r}: {b_e.dtype} {b_e.shape}")

                act_fmt = meta.get("activation_format")
                if act_fmt is not None:
                    if not isinstance(act_fmt, str) or act_fmt not in ALLOWED_ACTIVATION_FORMATS:
                        raise PqxValidationError(
                            f"Unsupported activation_format={act_fmt!r} on {tag} leaf {leaf_name!r}"
                        )
                act_bits = meta.get("activation_bits")
                if act_bits is not None:
                    if not _is_non_bool_int(act_bits) or act_bits not in ALLOWED_ACTIVATION_BITS:
                        raise PqxValidationError(
                            f"Unsupported activation_bits={act_bits!r} on {tag} leaf {leaf_name!r}"
                        )

                leaves[leaf_name] = LeafDescriptor(
                    name=leaf_name,
                    quant_format=qfmt,
                    bits_per_weight=bpw,
                    k2=k2,
                    in_features=in_f,
                    out_features=out_f,
                    scale_dtype=su_e.dtype,
                    tensors=sfx_map,
                    activation_format=act_fmt,
                    activation_bits=act_bits,
                )
            elif qfmt in ("passthrough", "fp16", "bf16"):
                leaves[leaf_name] = LeafDescriptor(
                    name=leaf_name,
                    quant_format=qfmt,
                    bits_per_weight=None,
                    k2=None,
                    in_features=None,
                    out_features=None,
                    scale_dtype=None,
                    tensors=sfx_map,
                )
            else:
                raise PqxValidationError(f"Unsupported quant_format={qfmt!r} on leaf {leaf_name!r} in pqx-metal")
        return leaves

    def _validate_derived_must_understand(self) -> None:
        required: Set[str] = set()
        shard_align = self.quant_config.get("shard_alignment")
        if self.has_pad_tensors or (isinstance(shard_align, dict) and shard_align.get("pad_tensors") is True):
            required.add("pad_tensors")

        expert_role_k2: Dict[Tuple[str, str], Set[int]] = {}
        expert_gu_k2: Dict[Tuple[str, int], Dict[str, int]] = {}

        for lf in self.leaves.values():
            if lf.quant_format in URTQ1_QUANT_FORMATS:
                required.add(lf.quant_format)
                required.add("custom_rotation")
                if lf.scale_dtype == "BF16":
                    required.add("bf16_scales")
                m = _EXPERT_LEAF_RE.match(lf.name)
                if m and lf.k2 is not None:
                    pfx, eid_s, proj = m.group(1), m.group(2), m.group(3)
                    expert_role_k2.setdefault((pfx, proj), set()).add(lf.k2)
                    if proj in ("gate_proj", "up_proj", "w1", "w3"):
                        expert_gu_k2.setdefault((pfx, int(eid_s)), {})[proj] = lf.k2

        if any(len(ks) > 1 for ks in expert_role_k2.values()):
            required.add("per_expert_mixed_k")
        for gu_map in expert_gu_k2.values():
            if ("gate_proj" in gu_map and "up_proj" in gu_map and gu_map["gate_proj"] != gu_map["up_proj"]) or (
                "w1" in gu_map and "w3" in gu_map and gu_map["w1"] != gu_map["w3"]
            ):
                required.add("split_gate_up_k")

        declared = set(self.quant_config.get("must_understand", []))
        needs_act_prec = any(
            lf.quant_format in URTQ1_QUANT_FORMATS
            and (lf.activation_format not in (None, "bf16", "fp16") or lf.activation_bits in (4, 8))
            for lf in self.leaves.values()
        )
        if needs_act_prec and not (declared & {"per_leaf_activation_precision_v2", "per_leaf_activation_precision"}):
            required.add("per_leaf_activation_precision_v2")
        missing = sorted(required - declared)
        if missing:
            raise PqxValidationError(
                f"Fail-closed: physical checkpoint requires must_understand token(s) {missing} "
                f"missing from declared {sorted(declared)}"
            )

    def summary(self) -> Dict[str, Any]:
        utq_leaves = [lf for lf in self.leaves.values() if lf.quant_format in URTQ1_QUANT_FORMATS]
        pass_leaves = [lf for lf in self.leaves.values() if lf.quant_format not in URTQ1_QUANT_FORMATS]
        rates = sorted({lf.bits_per_weight for lf in utq_leaves if lf.bits_per_weight is not None})
        scale_dtypes = sorted({lf.scale_dtype for lf in utq_leaves if lf.scale_dtype is not None})
        act_formats = sorted({lf.activation_format for lf in utq_leaves if lf.activation_format is not None})
        out: Dict[str, Any] = {
            "model_dir": str(self.model_dir),
            "model_type": self.config.get("model_type"),
            "wire_format": self.wire_format,
            "num_leaves": len(self.leaves),
            "num_urtq1_leaves": len(utq_leaves),
            "num_utq1_leaves": len(utq_leaves),
            "num_passthrough_leaves": len(pass_leaves),
            "urtq1_rates_bpw": rates,
            "utq1_rates_bpw": rates,
            "scale_dtypes": scale_dtypes,
            "activation_formats": act_formats,
            "must_understand": self.quant_config.get("must_understand", []),
        }
        if self.ple_sidecar is not None:
            out["ple_sidecar"] = {
                "prefix": self.ple_sidecar.prefix,
                "k": self.ple_sidecar.k,
                "row_dim": self.ple_sidecar.row_dim,
                "rows": self.ple_sidecar.rows,
                "num_heads": self.ple_sidecar.num_heads,
            }
        return out

    def load_tensor_numpy(self, key: str) -> Tuple[np.ndarray, str]:
        """Return (numpy_array, wire_dtype). For BF16, numpy_array is raw uint16 bits."""
        entry = self.tensors[key]
        raw = self._read_raw_bytes(entry)
        arr = np.frombuffer(raw, dtype=WIRE_DTYPE_NUMPY[entry.dtype]).reshape(entry.shape).copy()
        return arr, entry.dtype

    def load_utq1_leaf_numpy(self, leaf_name: str) -> Dict[str, Any]:
        lf = self.leaves[leaf_name]
        if lf.quant_format not in URTQ1_QUANT_FORMATS:
            raise PqxValidationError(f"Leaf {leaf_name!r} is not URTQ1/UTQ1 (format={lf.quant_format!r})")
        trellis, _ = self.load_tensor_numpy(lf.tensors[".ext.trellis"].key)
        su, su_dt = self.load_tensor_numpy(lf.tensors[".su"].key)
        sv, sv_dt = self.load_tensor_numpy(lf.tensors[".sv"].key)
        su_u16 = su.view("<u2") if su_dt == "F16" else su
        sv_u16 = sv.view("<u2") if sv_dt == "F16" else sv
        bias = None
        bias_dt = None
        if ".bias" in lf.tensors:
            bias, bias_dt = self.load_tensor_numpy(lf.tensors[".bias"].key)
        return {
            "trellis": trellis,
            "su_u16": su_u16,
            "sv_u16": sv_u16,
            "k2": lf.k2,
            "scale_bf16": su_dt == "BF16",
            "in_features": lf.in_features,
            "out_features": lf.out_features,
            "bias": bias,
            "bias_dtype": bias_dt,
        }

    def load_tensor_mlx(self, key: str):
        import mlx.core as mx

        arr, dt = self.load_tensor_numpy(key)
        if dt == "BF16":
            return mx.array(arr, dtype=mx.uint16).view(mx.bfloat16)
        if dt == "F16":
            return mx.array(arr, dtype=mx.float16)
        if dt == "F32":
            return mx.array(arr, dtype=mx.float32)
        if dt == "I16":
            return mx.array(arr, dtype=mx.int16)
        if dt == "I32":
            return mx.array(arr, dtype=mx.int32)
        raise PqxValidationError(f"Unsupported MLX wire dtype {dt!r} on {key!r}")

    def load_utq1_linear_mlx(self, leaf_name: str, *, prefill_mode: str = "auto"):
        from .mlx_backend import Utq1Linear

        lf = self.leaves[leaf_name]
        if lf.quant_format not in URTQ1_QUANT_FORMATS:
            raise PqxValidationError(f"Leaf {leaf_name!r} is not URTQ1/UTQ1")
        trellis = self.load_tensor_mlx(lf.tensors[".ext.trellis"].key)
        su = self.load_tensor_mlx(lf.tensors[".su"].key)
        sv = self.load_tensor_mlx(lf.tensors[".sv"].key)
        bias = self.load_tensor_mlx(lf.tensors[".bias"].key) if ".bias" in lf.tensors else None
        return Utq1Linear(trellis, su, sv, lf.k2, bias=bias, prefill_mode=prefill_mode)

    def load_utq1_moe_mlx(
        self,
        experts_prefix: str,
        num_experts: int,
        *,
        role_suffixes: Tuple[str, ...] = ("gate_proj", "up_proj", "down_proj"),
        act_kind: Optional[int] = None,
        clamp_limit: float = 0.0,
        consumed: Optional[Set[str]] = None,
    ):
        """Stream all ``num_experts`` UTQ1 leaves straight into a single packed UMA ``Utq1MoE`` slab."""
        import mlx.core as mx
        from .mlx_backend import ACT_SILU, Utq1MoE

        if num_experts <= 0:
            raise ValueError(f"num_experts must be > 0, got {num_experts}")
        num_roles = len(role_suffixes)
        if num_roles not in (2, 3):
            raise ValueError(f"role_suffixes must have 2 or 3 entries, got {role_suffixes!r}")

        # Pass 1: validate metadata & compute exact flat slab offsets with zero I/O.
        leaf_entries: List[Tuple[LeafDescriptor, TensorEntry, TensorEntry, TensorEntry]] = []
        offsets_rows: List[List[int]] = []
        meta_rows: List[List[int]] = []
        tr_off = 0
        su_off = 0
        sv_off = 0
        hidden_size: Optional[int] = None
        inter_size: Optional[int] = None

        for eid in range(num_experts):
            for ridx, rname in enumerate(role_suffixes):
                lname = f"{experts_prefix}.{eid}.{rname}"
                if lname not in self.leaves:
                    raise PqxValidationError(f"Missing MoE expert leaf {lname!r}")
                lf = self.leaves[lname]
                if lf.quant_format not in URTQ1_QUANT_FORMATS or lf.k2 is None or lf.in_features is None or lf.out_features is None:
                    raise PqxValidationError(f"MoE expert leaf {lname!r} must be URTQ1/UTQ1, got {lf.quant_format!r}")
                if ".bias" in lf.tensors:
                    raise PqxValidationError(f"MoE expert leaf {lname!r} has unsupported bias tensor")
                kp, np_dim = lf.in_features, lf.out_features
                if hidden_size is None:
                    hidden_size = kp
                    inter_size = np_dim
                elif ridx < num_roles - 1:
                    if kp != hidden_size or np_dim != inter_size:
                        raise PqxValidationError(
                            f"Expert leaf {lname!r} shape ({kp}, {np_dim}) != ({hidden_size}, {inter_size})"
                        )
                else:
                    if kp != inter_size or np_dim != hidden_size:
                        raise PqxValidationError(
                            f"Expert down leaf {lname!r} shape ({kp}, {np_dim}) != ({inter_size}, {hidden_size})"
                        )
                tr_e = lf.tensors[".ext.trellis"]
                su_e = lf.tensors[".su"]
                sv_e = lf.tensors[".sv"]
                tr_u32_count = tr_e.n_bytes // 4
                if tr_e.n_bytes % 16 != 0:
                    raise PqxValidationError(f"UTQ1 trellis {tr_e.key!r} is not 16-byte aligned")
                su_u16_count = su_e.n_bytes // 2
                sv_u16_count = sv_e.n_bytes // 2
                scale_bf16 = 1 if lf.scale_dtype == "BF16" else 0
                offsets_rows.append([tr_off, su_off, sv_off])
                meta_rows.append([lf.k2, scale_bf16, kp, np_dim])
                leaf_entries.append((lf, tr_e, su_e, sv_e))
                tr_off += tr_u32_count
                su_off += su_u16_count
                sv_off += sv_u16_count
                if consumed is not None:
                    for t_ent in lf.tensors.values():
                        consumed.add(t_ent.key)

        assert hidden_size is not None and inter_size is not None

        # Pass 2: preallocate single contiguous NumPy slabs and stream directly from shard files.
        tr_slab_np = np.empty((tr_off,), dtype="<u4")
        su_slab_np = np.empty((su_off,), dtype="<u2")
        sv_slab_np = np.empty((sv_off,), dtype="<u2")
        tr_mv = memoryview(tr_slab_np).cast("B")
        su_mv = memoryview(su_slab_np).cast("B")
        sv_mv = memoryview(sv_slab_np).cast("B")

        with self.open_shards():
            for (lf, tr_e, su_e, sv_e), (o_tr, o_su, o_sv) in zip(leaf_entries, offsets_rows):
                self._read_into_buffer(tr_e, tr_mv[o_tr * 4 : o_tr * 4 + tr_e.n_bytes])
                self._read_into_buffer(su_e, su_mv[o_su * 2 : o_su * 2 + su_e.n_bytes])
                self._read_into_buffer(sv_e, sv_mv[o_sv * 2 : o_sv * 2 + sv_e.n_bytes])

        return Utq1MoE.from_packed_slabs(
            trellis_slab=mx.array(tr_slab_np),
            su_slab=mx.array(su_slab_np),
            sv_slab=mx.array(sv_slab_np),
            offsets_u64=mx.array(offsets_rows, dtype=mx.uint64).reshape(-1),
            meta_i32=mx.array(meta_rows, dtype=mx.int32).reshape(-1),
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=inter_size,
            act_kind=ACT_SILU if act_kind is None else act_kind,
            clamp_limit=clamp_limit,
            max_k2=max(row[0] for row in meta_rows),
        )
