# SPDX-License-Identifier: MIT
"""Self-contained PQX v1.0 checkpoint loader tests across all 12 UTQ1 rates + fail-closed cases."""

from __future__ import annotations

import json
import os
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

from pqx_metal.loader import URTQ1_QUANT_FORMATS, PqxCheckpoint, PqxValidationError
from pqx_metal.reference import UTQ1_MAGIC, UTQ1_VALID_K2, utq1_decode_cpu

ORACLE_NPZ = Path(__file__).resolve().parent.parent / "oracle_data" / "oracle_golden.npz"


def _compress_zstd(data: bytes) -> bytes:
    try:
        import zstandard

        return zstandard.ZstdCompressor().compress(data)
    except ImportError:
        proc = subprocess.run(["zstd", "-c", "-q"], input=data, capture_output=True, check=True)
        return proc.stdout


def _write_safetensors(tensors: dict[str, np.ndarray], path: Path) -> None:
    dtype_map = {
        np.dtype("<i2"): "I16",
        np.dtype("<i4"): "I32",
        np.dtype("<f2"): "F16",
        np.dtype("<f4"): "F32",
        np.dtype("<u1"): "U8",
    }
    header: dict[str, object] = {}
    chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors):
        arr = np.asarray(tensors[name])
        if arr.ndim > 0 and not arr.flags.c_contiguous:
            arr = np.ascontiguousarray(arr)
        dt = dtype_map[arr.dtype.newbyteorder("<")]
        raw = arr.astype(arr.dtype.newbyteorder("<"), copy=False).tobytes()
        header[name] = {
            "dtype": dt,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"".join(chunks))


def _make_utq1_checkpoint(
    dst: Path,
    *,
    k2: int = 8,
    k: int = 64,
    n: int = 64,
    trellis: np.ndarray | None = None,
    su_f16: np.ndarray | None = None,
    sv_f16: np.ndarray | None = None,
    zst_sidecar: bool = True,
    wire_format: str = "utq1",
) -> Path:
    """Write a minimal valid PQX v1.0 URTQ1 or legacy UTQ1 checkpoint into `dst`."""
    dst.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(100 + k2)
    bits: int | float = k2 // 2 if (k2 % 2 == 0) else (k2 / 2.0)
    codebook = "urtq1_cubic" if wire_format == "urtq1" else "utq1_cubic"
    marker_sfx = ".urtq1" if wire_format == "urtq1" else ".utq1"

    if trellis is None:
        trellis = rng.integers(-32768, 32768, size=(k // 16, n // 16, 8 * k2), dtype=np.int16)
    if su_f16 is None:
        su_f16 = rng.uniform(0.5, 1.5, size=(k,)).astype(np.float16)
    if sv_f16 is None:
        sv_f16 = rng.uniform(0.5, 1.5, size=(n,)).astype(np.float16)

    qcfg = {
        "quant_method": "pqx",
        "format_version": "1.0",
        "compat_profile": "pqx-1.0",
        "bits": bits,
        "codebook": codebook,
        "must_understand": [wire_format, "custom_rotation"],
    }
    (dst / "config.json").write_text(json.dumps({"quantization_config": qcfg}), encoding="utf-8")

    sidecar = dict(qcfg)
    sidecar["leaf_defaults"] = {
        "quant_format": wire_format,
        "codebook": codebook,
        "bits_per_weight": bits,
        "rotation": {"kind": "none", "block_size": 0, "sides": "none", "scale_dtype": "fp16"},
    }
    sidecar_bytes = json.dumps(sidecar, separators=(",", ":")).encode("utf-8")
    if zst_sidecar:
        (dst / "quantization_config.json.zst").write_bytes(_compress_zstd(sidecar_bytes))
    else:
        (dst / "quantization_config.json").write_bytes(sidecar_bytes)

    tensors = {
        "proj.ext.trellis": np.ascontiguousarray(trellis, dtype=np.int16),
        f"proj{marker_sfx}": np.array(UTQ1_MAGIC, dtype=np.int32),
        "proj.su": np.ascontiguousarray(su_f16, dtype=np.float16),
        "proj.sv": np.ascontiguousarray(sv_f16, dtype=np.float16),
    }
    _write_safetensors(tensors, dst / "model.safetensors")
    return dst


def test_load_optional_external_qwen3_utq1_checkpoint():
    """Optional integration test when PQX_METAL_TEST_MODEL_DIR points to a full URTQ1/UTQ1 checkpoint."""
    model_dir_env = os.environ.get("PQX_METAL_TEST_MODEL_DIR")
    if not model_dir_env:
        pytest.skip("Set PQX_METAL_TEST_MODEL_DIR to run full-model checkpoint integration test")
    ckpt = PqxCheckpoint(Path(model_dir_env), verify_utq1_magic=True)
    summary = ckpt.summary()
    assert summary["num_urtq1_leaves"] > 0
    first_leaf_name = next(
        name for name, lf in ckpt.leaves.items() if lf.quant_format in URTQ1_QUANT_FORMATS
    )
    leaf = ckpt.load_utq1_leaf_numpy(first_leaf_name)
    w_slice = utq1_decode_cpu(leaf["trellis"][:2, :2, :], leaf["k2"])
    assert w_slice.shape == (32, 32)
    assert np.all(np.isfinite(w_slice))
    assert float(np.min(np.abs(w_slice.astype(np.float32)))) >= 4.5e-4


@pytest.mark.parametrize("wire_format", ["urtq1", "utq1"])
def test_load_all_12_utq1_zst_checkpoints(tmp_path: Path, wire_format: str):
    """Validate .json.zst sidecar loading, physical .urtq1/.utq1 marker, and exact decode across all 12 rates."""
    oracle = np.load(ORACLE_NPZ)
    num_cases = int(oracle["num_cases"][0])
    assert num_cases == len(UTQ1_VALID_K2)
    seen_k2 = set()
    for ci in range(num_cases):
        pfx = f"case_{ci}_"
        meta = oracle[pfx + "meta"]
        k2, _mg, _mp, k, n = int(meta[0]), int(meta[1]), int(meta[2]), int(meta[3]), int(meta[4])
        seen_k2.add(k2)
        tr = oracle[pfx + "trellis"]
        exp_dec = oracle[pfx + "exp_decode"]

        ckpt_dir = _make_utq1_checkpoint(
            tmp_path / f"{wire_format}_k2_{k2}", k2=k2, k=k, n=n, trellis=tr, wire_format=wire_format
        )
        ckpt = PqxCheckpoint(ckpt_dir, verify_utq1_magic=True)
        assert ckpt.wire_format == wire_format
        assert ckpt.leaves["proj"].quant_format == wire_format
        assert ckpt.leaves["proj"].is_urtq1 is True
        leaf = ckpt.load_utq1_leaf_numpy("proj")
        assert leaf["k2"] == k2
        decoded = utq1_decode_cpu(leaf["trellis"], leaf["k2"])
        assert np.array_equal(decoded.view("<u2"), exp_dec), f"Loader decode mismatch on {wire_format} k2={k2}"
    assert seen_k2 == set(UTQ1_VALID_K2)


def test_fail_closed_unknown_must_understand(tmp_path: Path):
    """Fail-closed rejection when must_understand contains an unsupported token (e.g. rtq2)."""
    dst = _make_utq1_checkpoint(tmp_path / "bad_mu", zst_sidecar=False)
    cfg = json.loads((dst / "config.json").read_text(encoding="utf-8"))
    cfg["quantization_config"]["must_understand"] = ["utq1", "custom_rotation", "rtq2"]
    (dst / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    sidecar = dict(cfg["quantization_config"])
    sidecar["leaf_defaults"] = {"quant_format": "utq1", "bits_per_weight": 4}
    (dst / "quantization_config.json").write_text(json.dumps(sidecar), encoding="utf-8")
    with pytest.raises(PqxValidationError, match="unsupported must_understand"):
        PqxCheckpoint(dst)


def test_fail_closed_corrupted_utq1_magic(tmp_path: Path):
    """Fail-closed rejection when physical .utq1 marker bytes do not equal 0x31515455."""
    dst = _make_utq1_checkpoint(tmp_path / "bad_magic")
    st_path = dst / "model.safetensors"
    raw = bytearray(st_path.read_bytes())
    magic_bytes = struct.pack("<I", UTQ1_MAGIC)
    pos = raw.find(magic_bytes)
    assert pos > 0
    raw[pos : pos + 4] = b"\x00\x00\x00\x00"
    st_path.write_bytes(bytes(raw))
    with pytest.raises(PqxValidationError, match="UTQ1 marker mismatch"):
        PqxCheckpoint(dst, verify_utq1_magic=True)


def test_fail_closed_multiple_sidecars(tmp_path: Path):
    """Fail-closed rejection when both quantization_config.json and .json.zst exist."""
    dst = _make_utq1_checkpoint(tmp_path / "dup_sidecar", zst_sidecar=True)
    (dst / "quantization_config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(PqxValidationError, match="Multiple quantization_config sidecars"):
        PqxCheckpoint(dst)


def test_fail_closed_verify_utq1_magic_bypass_forbidden(tmp_path: Path):
    """Fail-closed rejection when caller attempts verify_utq1_magic=False."""
    dst = _make_utq1_checkpoint(tmp_path / "no_bypass")
    with pytest.raises(PqxValidationError, match="verify_utq1_magic=False is forbidden"):
        PqxCheckpoint(dst, verify_utq1_magic=False)


def test_fail_closed_duplicate_json_key_and_nan_constant(tmp_path: Path):
    """Strict JSON parser rejects duplicate object keys and NaN/Infinity constants."""
    dst_dup = _make_utq1_checkpoint(tmp_path / "dup_key", zst_sidecar=False)
    (dst_dup / "quantization_config.json").write_text(
        '{"quant_method":"pqx","quant_method":"pqx","format_version":"1.0"}', encoding="utf-8"
    )
    with pytest.raises(PqxValidationError, match="Duplicate JSON object key"):
        PqxCheckpoint(dst_dup)

    dst_nan = _make_utq1_checkpoint(tmp_path / "nan_const", zst_sidecar=False)
    (dst_nan / "quantization_config.json").write_text(
        '{"quant_method":"pqx","format_version":"1.0","compat_profile":"pqx-1.0","bits":NaN}', encoding="utf-8"
    )
    with pytest.raises(PqxValidationError, match="Non-standard JSON constant"):
        PqxCheckpoint(dst_nan)


def test_fail_closed_config_sidecar_parity_and_stray_shard(tmp_path: Path):
    """Bidirectional config/sidecar parity & stray safetensors shard rejection."""
    dst_par = _make_utq1_checkpoint(tmp_path / "parity")
    cfg = json.loads((dst_par / "config.json").read_text(encoding="utf-8"))
    cfg["quantization_config"]["bits"] = 4.0  # int 4 in sidecar vs float 4.0 in config
    (dst_par / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(PqxValidationError, match="Metadata parity mismatch"):
        PqxCheckpoint(dst_par)

    dst_stray = _make_utq1_checkpoint(tmp_path / "stray_shard")
    (dst_stray / "extra_weights.safetensors").write_bytes(b"\x00" * 16)
    with pytest.raises(PqxValidationError, match="stray/unsupported safetensors shard"):
        PqxCheckpoint(dst_stray)

    dst_bad_ple = _make_utq1_checkpoint(tmp_path / "bad_ple_sidecar")
    (dst_bad_ple / "ngram_embedding.safetensors").write_bytes(b"\x00" * 16)
    with pytest.raises(PqxValidationError, match="Invalid ngram_embedding.safetensors PLE sidecar"):
        PqxCheckpoint(dst_bad_ple)


def test_fail_closed_missing_derived_must_understand_and_bad_rotation(tmp_path: Path):
    """Fail-closed when derived must_understand token is omitted or rotation/codebook is invalid."""
    dst_mu = _make_utq1_checkpoint(tmp_path / "missing_derived_mu", zst_sidecar=False)
    cfg = json.loads((dst_mu / "config.json").read_text(encoding="utf-8"))
    cfg["quantization_config"]["must_understand"] = ["utq1"]  # missing required custom_rotation!
    (dst_mu / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    sidecar = dict(cfg["quantization_config"])
    sidecar["leaf_defaults"] = {
        "quant_format": "utq1",
        "codebook": "utq1_cubic",
        "bits_per_weight": 4,
        "rotation": {"kind": "none", "block_size": 0, "sides": "none", "scale_dtype": "fp16"},
    }
    (dst_mu / "quantization_config.json").write_text(json.dumps(sidecar), encoding="utf-8")
    with pytest.raises(PqxValidationError, match="custom_rotation"):
        PqxCheckpoint(dst_mu)

    dst_rot = _make_utq1_checkpoint(tmp_path / "bad_rot", zst_sidecar=False)
    cfg2 = json.loads((dst_rot / "config.json").read_text(encoding="utf-8"))
    sidecar2 = dict(cfg2["quantization_config"])
    sidecar2["leaf_defaults"] = {
        "quant_format": "utq1",
        "codebook": "utq1_cubic",
        "bits_per_weight": 4,
        "rotation": {"kind": "hadamard", "block_size": 16, "sides": "both", "scale_dtype": "fp16"},
    }
    (dst_rot / "quantization_config.json").write_text(json.dumps(sidecar2), encoding="utf-8")
    with pytest.raises(PqxValidationError, match="rotation mismatch"):
        PqxCheckpoint(dst_rot)


def test_fail_closed_non_finite_scale(tmp_path: Path):
    """Fail-closed rejection when physical .su scale contains NaN."""
    dst = _make_utq1_checkpoint(tmp_path / "nan_scale")
    st_path = dst / "model.safetensors"
    raw = bytearray(st_path.read_bytes())
    hdr_len = struct.unpack("<Q", raw[:8])[0]
    hdr = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
    su_off0 = 8 + hdr_len + hdr["proj.su"]["data_offsets"][0]
    raw[su_off0 : su_off0 + 2] = struct.pack("<H", 0x7E00)  # FP16 qNaN
    st_path.write_bytes(bytes(raw))
    with pytest.raises(PqxValidationError, match="non-finite"):
        PqxCheckpoint(dst)


def test_fail_closed_invalid_summary_and_utq1_leaf_descriptor(tmp_path: Path):
    """Reject matching invalid summary bits=false, missing leaf codebook/bpw, forbidden fields, and shard_alignment pad_tensors."""
    # 1. Matching bits: false in both config and sidecar
    dst_bits = _make_utq1_checkpoint(tmp_path / "bad_bits", zst_sidecar=False)
    cfg = json.loads((dst_bits / "config.json").read_text(encoding="utf-8"))
    cfg["quantization_config"]["bits"] = False
    (dst_bits / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    sc = dict(cfg["quantization_config"])
    sc["leaf_defaults"] = {
        "quant_format": "utq1",
        "codebook": "utq1_cubic",
        "bits_per_weight": 4,
        "rotation": {"kind": "none", "block_size": 0, "sides": "none", "scale_dtype": "fp16"},
    }
    (dst_bits / "quantization_config.json").write_text(json.dumps(sc), encoding="utf-8")
    with pytest.raises(PqxValidationError, match="bits"):
        PqxCheckpoint(dst_bits)

    # 2. Missing leaf codebook (must not silently inherit summary)
    dst_cb = _make_utq1_checkpoint(tmp_path / "missing_leaf_cb", zst_sidecar=False)
    cfg2 = json.loads((dst_cb / "config.json").read_text(encoding="utf-8"))
    sc2 = dict(cfg2["quantization_config"])
    sc2["leaf_defaults"] = {
        "quant_format": "utq1",
        "bits_per_weight": 4,
        "rotation": {"kind": "none", "block_size": 0, "sides": "none", "scale_dtype": "fp16"},
    }
    (dst_cb / "quantization_config.json").write_text(json.dumps(sc2), encoding="utf-8")
    with pytest.raises(PqxValidationError, match="missing or invalid codebook"):
        PqxCheckpoint(dst_cb)

    # 3. Forbidden legacy metadata field on UTQ1 leaf
    dst_forb = _make_utq1_checkpoint(tmp_path / "forbidden_legacy_meta", zst_sidecar=False)
    sc3 = dict(cfg2["quantization_config"])
    sc3["leaf_defaults"] = {
        "quant_format": "utq1",
        "codebook": "utq1_cubic",
        "bits_per_weight": 4,
        "mul1_multiplier": 1.0,
        "rotation": {"kind": "none", "block_size": 0, "sides": "none", "scale_dtype": "fp16"},
    }
    (dst_forb / "quantization_config.json").write_text(json.dumps(sc3), encoding="utf-8")
    with pytest.raises(PqxValidationError, match="forbidden legacy metadata field"):
        PqxCheckpoint(dst_forb)

    # 4. shard_alignment.pad_tensors == true requires must_understand += pad_tensors
    dst_sa = _make_utq1_checkpoint(tmp_path / "shard_align_pad", zst_sidecar=False)
    cfg4 = json.loads((dst_sa / "config.json").read_text(encoding="utf-8"))
    cfg4["quantization_config"]["shard_alignment"] = {"pad_tensors": True}
    (dst_sa / "config.json").write_text(json.dumps(cfg4), encoding="utf-8")
    sc4 = dict(cfg4["quantization_config"])
    sc4["leaf_defaults"] = {
        "quant_format": "utq1",
        "codebook": "utq1_cubic",
        "bits_per_weight": 4,
        "rotation": {"kind": "none", "block_size": 0, "sides": "none", "scale_dtype": "fp16"},
    }
    (dst_sa / "quantization_config.json").write_text(json.dumps(sc4), encoding="utf-8")
    with pytest.raises(PqxValidationError, match="pad_tensors"):
        PqxCheckpoint(dst_sa)


def test_indexed_padded_checkpoint_accepts_valid_and_requires_total_size(tmp_path: Path):
    """Valid indexed sharded checkpoint with zero-filled pad tensor loads cleanly; missing total_size fails."""
    dst = _make_utq1_checkpoint(tmp_path / "indexed_padded", zst_sidecar=False)

    # Append a 16-byte zero-filled __pqx_pad__.0 tensor to model-00001-of-00001.safetensors
    orig_raw = (dst / "model.safetensors").read_bytes()
    (dst / "model.safetensors").unlink()
    hdr_len = struct.unpack("<Q", orig_raw[:8])[0]
    hdr = json.loads(orig_raw[8 : 8 + hdr_len].decode("utf-8"))
    payload = orig_raw[8 + hdr_len :]
    pad_len = 16
    hdr["__pqx_pad__.0"] = {"dtype": "U8", "shape": [pad_len], "data_offsets": [len(payload), len(payload) + pad_len]}
    new_hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    shard_name = "model-00001-of-00001.safetensors"
    (dst / shard_name).write_bytes(struct.pack("<Q", len(new_hdr_bytes)) + new_hdr_bytes + payload + (b"\x00" * pad_len))

    wm = {k: shard_name for k in hdr if k != "__metadata__"}
    idx = {"metadata": {"total_size": len(payload) + pad_len}, "weight_map": wm}
    (dst / "model.safetensors.index.json").write_text(json.dumps(idx), encoding="utf-8")

    cfg = json.loads((dst / "config.json").read_text(encoding="utf-8"))
    cfg["quantization_config"]["must_understand"] = ["utq1", "custom_rotation", "pad_tensors"]
    (dst / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    sc = dict(cfg["quantization_config"])
    sc["leaf_defaults"] = {
        "quant_format": "utq1",
        "codebook": "utq1_cubic",
        "bits_per_weight": 4,
        "rotation": {"kind": "none", "block_size": 0, "sides": "none", "scale_dtype": "fp16"},
    }
    (dst / "quantization_config.json").write_text(json.dumps(sc), encoding="utf-8")

    ckpt = PqxCheckpoint(dst)
    assert ckpt.has_pad_tensors is True
    assert "__pqx_pad__.0" not in ckpt.tensors
    assert "proj" in ckpt.leaves

    # Removing metadata.total_size must fail closed
    (dst / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}), encoding="utf-8")
    with pytest.raises(PqxValidationError, match="metadata.total_size"):
        PqxCheckpoint(dst)


def test_fail_closed_int64_shape_overflow(tmp_path: Path):
    """shape=[4294967296, 4294967296] with 0-byte span must fail closed at header parse."""
    dst = _make_utq1_checkpoint(tmp_path / "int64_overflow")
    st_path = dst / "model.safetensors"
    orig_raw = st_path.read_bytes()
    hdr_len = struct.unpack("<Q", orig_raw[:8])[0]
    hdr = json.loads(orig_raw[8 : 8 + hdr_len].decode("utf-8"))
    payload = orig_raw[8 + hdr_len :]
    # 4294967296 * 4294967296 = 2^64 == 0 mod 2^64 -> would pass int64 np.prod with [0, 0] span!
    hdr["evil_overflow.weight"] = {
        "dtype": "F16",
        "shape": [4294967296, 4294967296],
        "data_offsets": [0, 0],
    }
    new_hdr = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    st_path.write_bytes(struct.pack("<Q", len(new_hdr)) + new_hdr + payload)
    with pytest.raises(PqxValidationError, match="Byte size mismatch"):
        PqxCheckpoint(dst)


def test_per_leaf_activation_precision_v2_and_torch_dtypes(tmp_path: Path):
    """PACT v2 per-leaf activation formats and torch.* dtype strings validate fail-closed."""
    from pqx_metal.cli import inspect_checkpoint

    dst = _make_utq1_checkpoint(tmp_path / "pact_a8", zst_sidecar=False)
    cfg = json.loads((dst / "config.json").read_text(encoding="utf-8"))
    cfg["quantization_config"]["must_understand"] = [
        "custom_rotation",
        "per_leaf_activation_precision_v2",
        "utq1",
    ]
    (dst / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    sc = dict(cfg["quantization_config"])
    sc["tensor_storage"] = {
        "proj": {
            "quant_format": "utq1",
            "codebook": "utq1_cubic",
            "bits_per_weight": 4,
            "activation_format": "fp8_e4m3",
            "rotation": {"kind": "none", "block_size": 0, "sides": "none", "scale_dtype": "fp16"},
            "stored_tensors": {
                "proj.su": {"dtype": "torch.float16", "shape": [64], "n_bytes": 128},
                "proj.sv": {"dtype": "torch.float16", "shape": [64], "n_bytes": 128},
                "proj.ext.trellis": {"dtype": "torch.int16", "shape": [4, 4, 64], "n_bytes": 2048},
                "proj.utq1": {"dtype": "torch.int32", "shape": [], "n_bytes": 4},
            },
        }
    }
    (dst / "quantization_config.json").write_text(json.dumps(sc), encoding="utf-8")

    ckpt = PqxCheckpoint(dst)
    assert ckpt.leaves["proj"].activation_format == "fp8_e4m3"
    info = inspect_checkpoint(dst)
    assert info["num_utq1_leaves"] == 1
    assert info["activation_format_histogram"] == {"fp8_e4m3": 1}

    # Omitting per_leaf_activation_precision(_v2) from must_understand must fail closed.
    cfg["quantization_config"]["must_understand"] = ["custom_rotation", "utq1"]
    (dst / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    sc["must_understand"] = ["custom_rotation", "utq1"]
    (dst / "quantization_config.json").write_text(json.dumps(sc), encoding="utf-8")
    with pytest.raises(PqxValidationError, match="per_leaf_activation_precision"):
        PqxCheckpoint(dst)


def test_urtq1_wire_inspect_and_fail_closed_mixing(tmp_path: Path):
    """Canonical urtq1 checkpoints validate & inspect cleanly; mixing urtq1/utq1 tokens or markers fails closed."""
    from pqx_metal.cli import inspect_checkpoint

    # 1. Canonical urtq1 checkpoint with activation_bits=8 and inspect_checkpoint
    dst = _make_utq1_checkpoint(tmp_path / "canon_urtq1", zst_sidecar=False, wire_format="urtq1")
    info = inspect_checkpoint(dst)
    assert info["wire_format"] == "urtq1"
    assert info["codebook"] == "urtq1_cubic"
    assert info["num_urtq1_leaves"] == 1
    assert info["num_utq1_leaves"] == 1
    # Marker tensor (4 bytes) excluded from non-MoE active weight bytes
    assert info["text_non_moe_bytes"] == info["total_tensor_bytes"] - 4

    # 2. Corrupted .urtq1 physical marker magic must fail closed
    dst_bad_magic = _make_utq1_checkpoint(tmp_path / "urtq1_bad_magic", wire_format="urtq1")
    st_path = dst_bad_magic / "model.safetensors"
    raw = bytearray(st_path.read_bytes())
    pos = raw.find(struct.pack("<I", UTQ1_MAGIC))
    assert pos > 0
    raw[pos : pos + 4] = b"\x00\x00\x00\x00"
    st_path.write_bytes(bytes(raw))
    with pytest.raises(PqxValidationError, match="URTQ1 marker mismatch"):
        PqxCheckpoint(dst_bad_magic)

    # 3. Mixing codebook='urtq1_cubic' with must_understand=['utq1', ...] must fail closed
    dst_mix_mu = _make_utq1_checkpoint(tmp_path / "mix_mu", zst_sidecar=False, wire_format="urtq1")
    cfg = json.loads((dst_mix_mu / "config.json").read_text(encoding="utf-8"))
    cfg["quantization_config"]["must_understand"] = ["utq1", "urtq1", "custom_rotation"]
    (dst_mix_mu / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    sc = json.loads((dst_mix_mu / "quantization_config.json").read_text(encoding="utf-8"))
    sc["must_understand"] = ["utq1", "urtq1", "custom_rotation"]
    (dst_mix_mu / "quantization_config.json").write_text(json.dumps(sc), encoding="utf-8")
    with pytest.raises(PqxValidationError, match="cannot mix must_understand wire tokens"):
        PqxCheckpoint(dst_mix_mu)

    # 4. Mixing codebook='urtq1_cubic' with leaf quant_format='utq1' must fail closed
    dst_mix_leaf = _make_utq1_checkpoint(tmp_path / "mix_leaf", zst_sidecar=False, wire_format="urtq1")
    sc2 = json.loads((dst_mix_leaf / "quantization_config.json").read_text(encoding="utf-8"))
    sc2["leaf_defaults"]["quant_format"] = "utq1"
    (dst_mix_leaf / "quantization_config.json").write_text(json.dumps(sc2), encoding="utf-8")
    with pytest.raises(PqxValidationError, match="does not match checkpoint wire format"):
        PqxCheckpoint(dst_mix_leaf)

    # 5. Mixing codebook='urtq1_cubic' with physical .utq1 marker tensor must fail closed
    dst_mix_sfx = _make_utq1_checkpoint(tmp_path / "mix_sfx", zst_sidecar=False, wire_format="urtq1")
    orig = (dst_mix_sfx / "model.safetensors").read_bytes()
    hdr_len = struct.unpack("<Q", orig[:8])[0]
    hdr = json.loads(orig[8 : 8 + hdr_len].decode("utf-8"))
    hdr["proj.utq1"] = hdr.pop("proj.urtq1")
    new_hdr = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    (dst_mix_sfx / "model.safetensors").write_bytes(struct.pack("<Q", len(new_hdr)) + new_hdr + orig[8 + hdr_len :])
    with pytest.raises(PqxValidationError, match="forbidden legacy suffix '.utq1'"):
        PqxCheckpoint(dst_mix_sfx)

    # 6. activation_bits=8 requires per_leaf_activation_precision_v2 and invalid activation_bits fails closed
    dst_ab = _make_utq1_checkpoint(tmp_path / "act_bits", zst_sidecar=False, wire_format="urtq1")
    sc3 = json.loads((dst_ab / "quantization_config.json").read_text(encoding="utf-8"))
    sc3["leaf_defaults"]["activation_bits"] = 8
    (dst_ab / "quantization_config.json").write_text(json.dumps(sc3), encoding="utf-8")
    with pytest.raises(PqxValidationError, match="per_leaf_activation_precision"):
        PqxCheckpoint(dst_ab)

    cfg3 = json.loads((dst_ab / "config.json").read_text(encoding="utf-8"))
    cfg3["quantization_config"]["must_understand"] = ["custom_rotation", "per_leaf_activation_precision_v2", "urtq1"]
    (dst_ab / "config.json").write_text(json.dumps(cfg3), encoding="utf-8")
    sc3["must_understand"] = cfg3["quantization_config"]["must_understand"]
    (dst_ab / "quantization_config.json").write_text(json.dumps(sc3), encoding="utf-8")
    ckpt_ab = PqxCheckpoint(dst_ab)
    assert ckpt_ab.leaves["proj"].activation_bits == 8

    sc3["leaf_defaults"]["activation_bits"] = 3
    (dst_ab / "quantization_config.json").write_text(json.dumps(sc3), encoding="utf-8")
    with pytest.raises(PqxValidationError, match="Unsupported activation_bits"):
        PqxCheckpoint(dst_ab)
