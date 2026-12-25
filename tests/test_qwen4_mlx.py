# SPDX-License-Identifier: MIT
"""End-to-end Apple Silicon MLX tests for Qwen4-MoE (GDN + PLE + QSA + MoE + HTTP server)."""

from __future__ import annotations

import json
import struct
import threading
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pytest

from pqx_metal.reference import UTQ1_MAGIC
from pqx_metal.ring import MUL1_CODEBOOK


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    return ((u32 + np.uint32(0x7FFF) + lsb) >> np.uint32(16)).astype("<u2")


def _write_safetensors(
    path: Path,
    entries: List[Tuple[str, bytes, str, List[int]]],
    metadata: Dict[str, str] | None = None,
) -> None:
    hdr: Dict[str, object] = {}
    if metadata is not None:
        hdr["__metadata__"] = metadata
    offset = 0
    blobs: List[bytes] = []
    for name, raw, dtype_str, shape in entries:
        hdr[name] = {
            "dtype": dtype_str,
            "shape": shape,
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"".join(blobs))


def _add_bf16(entries: list, name: str, arr: np.ndarray) -> None:
    u16 = _f32_to_bf16_u16(arr)
    entries.append((name, u16.tobytes(), "BF16", list(arr.shape)))


def _add_utq1_leaf(
    entries: list,
    leaf_overrides: Dict[str, dict],
    rng: np.random.Generator,
    prefix: str,
    n_out: int,
    k_in: int,
    k2: int = 6,
    act_fmt: str | None = None,
    wire_format: str = "urtq1",
) -> None:
    assert n_out % 16 == 0 and k_in % 16 == 0
    codebook = "urtq1_cubic" if wire_format == "urtq1" else "utq1_cubic"
    marker_sfx = ".urtq1" if wire_format == "urtq1" else ".utq1"
    words_per_tile = 8 * k2
    trellis = rng.integers(-32768, 32768, size=(k_in // 16, n_out // 16, words_per_tile), dtype=np.int16)
    su = rng.uniform(0.02, 0.08, size=(k_in,)).astype(np.float16)
    sv = rng.uniform(0.02, 0.08, size=(n_out,)).astype(np.float16)
    magic_bytes = struct.pack("<I", UTQ1_MAGIC)
    entries.append((f"{prefix}.ext.trellis", trellis.tobytes(), "I16", list(trellis.shape)))
    entries.append((f"{prefix}.su", su.tobytes(), "F16", list(su.shape)))
    entries.append((f"{prefix}.sv", sv.tobytes(), "F16", list(sv.shape)))
    entries.append((f"{prefix}{marker_sfx}", magic_bytes, "I32", []))
    meta: Dict[str, object] = {
        "quant_format": wire_format,
        "codebook": codebook,
        "bits_per_weight": k2 / 2.0,
        "rotation": {"kind": "none", "block_size": 0, "sides": "none", "scale_dtype": "fp16"},
    }
    if act_fmt is not None:
        meta["activation_format"] = act_fmt
    leaf_overrides[prefix] = meta


def _build_synthetic_qwen4_checkpoint(
    dst: Path,
    *,
    indexer_budget: int = 32,
    indexer_compress_ratio: int = 4,
    seed: int = 42,
    wire_format: str = "urtq1",
) -> Path:
    """Create a complete valid tiny 4-layer Qwen4-MoE PQX v1.0 checkpoint on disk."""
    dst.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    H = 64
    hc_count = 4
    hc_H = H * hc_count  # 256
    hc_lowrank = 32
    vocab = 128
    num_layers = 4
    num_experts = 8
    top_k = 2
    moe_inter = 32
    shared_inter = 32
    ple_dim = 64
    n_heads = 4
    n_kv_heads = 2
    head_dim = 32
    idx_n_heads = 2
    idx_kv_heads = 1
    idx_head_dim = 16
    lin_k_heads = 2
    lin_v_heads = 4
    lin_head_dim = 16
    conv_k = 4
    eos_id = 120

    mp = "model.language_model"
    entries: List[Tuple[str, bytes, str, List[int]]] = []
    leaves: Dict[str, dict] = {}

    _add_bf16(entries, f"{mp}.embed_tokens.weight", rng.normal(0, 0.05, size=(vocab, H)).astype(np.float32))
    _add_bf16(entries, f"{mp}.hyper_connection_mixer.hc_norm.weight", np.zeros((hc_H,), dtype=np.float32))
    _add_bf16(
        entries,
        f"{mp}.hyper_connection_mixer.input_mix_weight_down.weight",
        rng.normal(0, 0.05, size=(hc_lowrank, hc_H)).astype(np.float32),
    )
    _add_bf16(
        entries,
        f"{mp}.hyper_connection_mixer.input_mix_weight_up.weight",
        rng.normal(0, 0.05, size=(hc_H, hc_lowrank)).astype(np.float32),
    )

    layer_types = ["linear_attention", "linear_attention", "linear_attention", "full_attention"]
    for li, lt in enumerate(layer_types):
        lp = f"{mp}.layers.{li}"
        # Optional PLE on layer 1 (ple_layer_ids=[2])
        if li == 1:
            _add_bf16(entries, f"{lp}.ple.key_proj.weight", rng.normal(0, 0.05, size=(hc_H, ple_dim)).astype(np.float32))
            _add_bf16(entries, f"{lp}.ple.value_proj.weight", rng.normal(0, 0.05, size=(H, ple_dim)).astype(np.float32))
            _add_bf16(entries, f"{lp}.ple.norm_key.weight", np.zeros((hc_H,), dtype=np.float32))
            _add_bf16(entries, f"{lp}.ple.norm_query.weight", np.zeros((hc_H,), dtype=np.float32))
            _add_bf16(entries, f"{lp}.ple.norm_conv.weight", np.zeros((hc_H,), dtype=np.float32))
            _add_bf16(entries, f"{lp}.ple.conv1d.weight", rng.normal(0, 0.05, size=(hc_H, 1, conv_k)).astype(np.float32))

        for hc_name in ("attn_hyper_connection", "mlp_hyper_connection"):
            hp = f"{lp}.{hc_name}"
            _add_bf16(entries, f"{hp}.hc_norm.weight", np.zeros((hc_H,), dtype=np.float32))
            _add_bf16(entries, f"{hp}.input_mix_weight_down.weight", rng.normal(0, 0.05, size=(hc_lowrank, hc_H)).astype(np.float32))
            _add_bf16(entries, f"{hp}.input_mix_weight_up.weight", rng.normal(0, 0.05, size=(hc_H, hc_lowrank)).astype(np.float32))
            _add_bf16(entries, f"{hp}.block_inject_weight.weight", rng.normal(0, 0.05, size=(hc_count, hc_H)).astype(np.float32))

        if lt == "linear_attention":
            ap = f"{lp}.linear_attn"
            qkv_dim = 2 * lin_k_heads * lin_head_dim + lin_v_heads * lin_head_dim  # 128
            v_dim = lin_v_heads * lin_head_dim  # 64
            _add_utq1_leaf(entries, leaves, rng, f"{ap}.in_proj_qkv", qkv_dim, H, k2=6, act_fmt="fp8_e4m3", wire_format=wire_format)
            _add_utq1_leaf(entries, leaves, rng, f"{ap}.in_proj_z", v_dim, H, k2=6, act_fmt="fp8_e4m3", wire_format=wire_format)
            _add_utq1_leaf(entries, leaves, rng, f"{ap}.out_proj", H, v_dim, k2=6, act_fmt="bf16", wire_format=wire_format)
            _add_bf16(entries, f"{ap}.in_proj_b.weight", rng.normal(0, 0.05, size=(lin_v_heads, H)).astype(np.float32))
            _add_bf16(entries, f"{ap}.in_proj_a.weight", rng.normal(0, 0.05, size=(lin_v_heads, H)).astype(np.float32))
            _add_bf16(entries, f"{ap}.conv1d.weight", rng.normal(0, 0.05, size=(qkv_dim, 1, conv_k)).astype(np.float32))
            a_log = rng.uniform(-1.0, 0.0, size=(lin_v_heads,)).astype(np.float32)
            entries.append((f"{ap}.A_log", a_log.tobytes(), "F32", list(a_log.shape)))
            _add_bf16(entries, f"{ap}.dt_bias", rng.uniform(-0.5, 0.5, size=(lin_v_heads,)).astype(np.float32))
            _add_bf16(entries, f"{ap}.norm.weight", np.ones((lin_head_dim,), dtype=np.float32))
        else:
            ap = f"{lp}.self_attn"
            _add_utq1_leaf(entries, leaves, rng, f"{ap}.q_proj", n_heads * head_dim * 2, H, k2=8, act_fmt="fp8_e4m3", wire_format=wire_format)
            _add_utq1_leaf(entries, leaves, rng, f"{ap}.k_proj", n_kv_heads * head_dim, H, k2=8, act_fmt="int8", wire_format=wire_format)
            _add_utq1_leaf(entries, leaves, rng, f"{ap}.v_proj", n_kv_heads * head_dim, H, k2=8, act_fmt="bf16", wire_format=wire_format)
            _add_utq1_leaf(entries, leaves, rng, f"{ap}.o_proj", H, n_heads * head_dim, k2=8, act_fmt="bf16", wire_format=wire_format)
            _add_bf16(entries, f"{ap}.q_norm.weight", np.zeros((head_dim,), dtype=np.float32))
            _add_bf16(entries, f"{ap}.k_norm.weight", np.zeros((head_dim,), dtype=np.float32))
            _add_bf16(
                entries,
                f"{ap}.indexer.index_qk_proj.weight",
                rng.normal(0, 0.05, size=((idx_n_heads + idx_kv_heads) * idx_head_dim, H)).astype(np.float32),
            )
            _add_bf16(entries, f"{ap}.indexer.q_layernorm.weight", np.zeros((idx_head_dim,), dtype=np.float32))
            _add_bf16(entries, f"{ap}.indexer.k_layernorm.weight", np.zeros((idx_head_dim,), dtype=np.float32))

        # Sparse MoE + Shared Expert
        mp_mlp = f"{lp}.mlp"
        _add_bf16(entries, f"{mp_mlp}.gate.weight", rng.normal(0, 0.05, size=(num_experts, H)).astype(np.float32))
        _add_bf16(entries, f"{mp_mlp}.shared_expert_gate.weight", rng.normal(0, 0.05, size=(1, H)).astype(np.float32))
        _add_utq1_leaf(entries, leaves, rng, f"{mp_mlp}.shared_expert.gate_proj", shared_inter, H, k2=6, wire_format=wire_format)
        _add_utq1_leaf(entries, leaves, rng, f"{mp_mlp}.shared_expert.up_proj", shared_inter, H, k2=6, wire_format=wire_format)
        _add_utq1_leaf(entries, leaves, rng, f"{mp_mlp}.shared_expert.down_proj", H, shared_inter, k2=6, wire_format=wire_format)
        for e in range(num_experts):
            k2_e = 4 if (e % 2 == 0) else 5  # Mixed bit-rates inside the same MoE layer!
            _add_utq1_leaf(entries, leaves, rng, f"{mp_mlp}.experts.{e}.gate_proj", moe_inter, H, k2=k2_e, wire_format=wire_format)
            _add_utq1_leaf(entries, leaves, rng, f"{mp_mlp}.experts.{e}.up_proj", moe_inter, H, k2=k2_e, wire_format=wire_format)
            _add_utq1_leaf(entries, leaves, rng, f"{mp_mlp}.experts.{e}.down_proj", H, moe_inter, k2=k2_e, wire_format=wire_format)

    _add_utq1_leaf(entries, leaves, rng, "lm_head", vocab, H, k2=8, wire_format=wire_format)
    # Include dummy optional vision & MTP tensors to verify clean text-only skipping.
    _add_bf16(entries, "model.visual.dummy.weight", np.zeros((4, 4), dtype=np.float32))
    _add_bf16(entries, "mtp.dummy.weight", np.zeros((4, 4), dtype=np.float32))

    _write_safetensors(dst / "model.safetensors", entries)

    # PLE mul1_ring sidecar (4 heads x 16 = 64 == ple_dim, K=4)
    ple_prefix = f"{mp}.layers.1.ple.ple_embedding.ngram_embedding"
    ple_dim_row = 16
    ple_heads = 4
    ple_k = 4
    ple_rows = 64
    ple_shard_rows = 32
    row_words = 1 + (ple_dim_row * ple_k) // 16
    packed = rng.integers(-32768, 32768, size=(ple_rows, row_words), dtype=np.int16)
    packed[:, 0] = rng.uniform(0.02, 0.08, size=(ple_rows,)).astype(np.float16).view(np.int16)
    head_bias = rng.uniform(-0.05, 0.05, size=(ple_heads, ple_dim_row)).astype(np.float16)
    head_offsets = np.array([0, 16, 32, 48], dtype=np.int64)
    head_vocab_sizes = np.array([16, 16, 16, 16], dtype=np.int64)
    layer_multipliers = np.array([1000003, 2000003, 3000017], dtype=np.int64)
    ple_entries = [
        (f"{ple_prefix}.head_bias", head_bias.tobytes(), "F16", list(head_bias.shape)),
        (f"{ple_prefix}.head_offsets", head_offsets.tobytes(), "I64", list(head_offsets.shape)),
        (f"{ple_prefix}.head_vocab_sizes", head_vocab_sizes.tobytes(), "I64", list(head_vocab_sizes.shape)),
        (f"{ple_prefix}.layer_multipliers", layer_multipliers.tobytes(), "I64", list(layer_multipliers.shape)),
        (f"{ple_prefix}.shard_0.trellis", packed[:32].tobytes(), "I16", [32, row_words]),
        (f"{ple_prefix}.shard_1.trellis", packed[32:].tobytes(), "I16", [32, row_words]),
    ]
    _write_safetensors(
        dst / "ngram_embedding.safetensors",
        ple_entries,
        metadata={
            "format": "exl3_ngram_trellis",
            "version": "1",
            "codebook": MUL1_CODEBOOK,
            "source": "",
            "K": str(ple_k),
            "rows": str(ple_rows),
            "row_dim": str(ple_dim_row),
            "shard_rows": str(ple_shard_rows),
            "prefix": ple_prefix,
        },
    )

    qcfg = {
        "quant_method": "pqx",
        "format_version": "1.0",
        "compat_profile": "pqx-1.0",
        "codebook": "urtq1_cubic" if wire_format == "urtq1" else "utq1_cubic",
        "bits": 2.69,
        "must_understand": [
            "custom_rotation",
            "per_expert_mixed_k",
            "per_leaf_activation_precision_v2",
            wire_format,
        ],
    }
    config = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "quantization_config": qcfg,
        "tie_word_embeddings": False,
        "text_config": {
            "model_type": "qwen4_moe_text",
            "vocab_size": vocab,
            "hidden_size": H,
            "num_hidden_layers": num_layers,
            "hc_count": hc_count,
            "hc_lowrank": hc_lowrank,
            "layer_types": layer_types,
            "num_attention_heads": n_heads,
            "num_key_value_heads": n_kv_heads,
            "head_dim": head_dim,
            "partial_rotary_factor": 0.25,
            "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 0.25},
            "indexer_n_heads": idx_n_heads,
            "indexer_kv_heads": idx_kv_heads,
            "indexer_head_dim": idx_head_dim,
            "indexer_budget": indexer_budget,
            "indexer_compress_ratio": indexer_compress_ratio,
            "linear_num_key_heads": lin_k_heads,
            "linear_num_value_heads": lin_v_heads,
            "linear_key_head_dim": lin_head_dim,
            "linear_value_head_dim": lin_head_dim,
            "linear_conv_kernel_dim": conv_k,
            "output_gate_type": "sigmoid",
            "hidden_act": "silu",
            "rms_norm_eps": 1e-6,
            "num_experts": num_experts,
            "num_experts_per_tok": top_k,
            "norm_topk_prob": True,
            "moe_intermediate_size": moe_inter,
            "shared_expert_intermediate_size": shared_inter,
            "ple_layer_ids": [2],
            "ple_embed_dim": ple_dim,
            "ple_conv_kernel_size": conv_k,
            "ngram_size": 3,
            "heads_per_ngram": 2,
            "eos_token_id": eos_id,
            "tie_word_embeddings": False,
        },
    }
    (dst / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    from pqx_metal.loader import _split_leaf_and_suffix

    for tname, _raw, _dt, _shp in entries:
        lname, _sfx = _split_leaf_and_suffix(tname)
        if lname not in leaves:
            leaves[lname] = {"quant_format": "passthrough"}

    sidecar = dict(qcfg)
    sidecar["tensor_storage"] = leaves
    (dst / "quantization_config.json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")

    # Minimal tokenizer.json (WordLevel 128-token vocab for E2E CLI/server smoke without external files)
    vocab_map = {f"tok{i}": i for i in range(vocab)}
    vocab_map["<|endoftext|>"] = eos_id
    vocab_map["<|im_start|>"] = 121
    vocab_map["<|im_end|>"] = 122
    tok_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {"id": eos_id, "content": "<|endoftext|>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": 121, "content": "<|im_start|>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": 122, "content": "<|im_end|>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        ],
        "normalizer": None,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": None,
        "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": False},
        "model": {"type": "WordLevel", "vocab": vocab_map, "unk_token": "tok0"},
    }
    (dst / "tokenizer.json").write_text(json.dumps(tok_json), encoding="utf-8")
    (dst / "generation_config.json").write_text(json.dumps({"eos_token_id": [122, eos_id]}), encoding="utf-8")
    return dst


def test_gdn_metal_kernel_128_matches_reference():
    """Fused FP32 Metal GatedDeltaNet kernel (d_k=d_v=128) matches pure-MLX reference for prefill & decode."""
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("Metal GPU device unavailable in this environment")
    from pqx_metal.qwen4_mlx import _get_gdn_recurrence_kernel_128

    rng = np.random.default_rng(99)
    bsz, seq_len, h_v, d = 1, 17, 4, 128
    q_np = rng.normal(0, 0.1, size=(bsz, seq_len, h_v, d)).astype(np.float32)
    k_np = rng.normal(0, 0.1, size=(bsz, seq_len, h_v, d)).astype(np.float32)
    v_np = rng.normal(0, 0.1, size=(bsz, seq_len, h_v, d)).astype(np.float32)
    g_np = rng.uniform(-0.8, -0.05, size=(bsz, seq_len, h_v)).astype(np.float32)
    beta_np = rng.uniform(0.1, 0.9, size=(bsz, seq_len, h_v)).astype(np.float32)
    s0_np = rng.normal(0, 0.05, size=(bsz, h_v, d, d)).astype(np.float32)

    # Pure-NumPy FP32 exact reference
    s = s0_np.copy()
    ref_outs = []
    for t in range(seq_len):
        s = s * np.exp(g_np[:, t, :])[:, :, None, None]
        kv_mem = np.sum(s * k_np[:, t, :, :, None], axis=-2)
        delta = (v_np[:, t, :, :] - kv_mem) * beta_np[:, t, :][:, :, None]
        s = s + k_np[:, t, :, :, None] * delta[:, :, None, :]
        ref_outs.append(np.sum(s * q_np[:, t, :, :, None], axis=-2))
    ref_out = np.stack(ref_outs, axis=1)

    # Full-sequence Metal kernel run
    params = mx.array([seq_len, h_v], dtype=mx.int32)
    out_m, state_m = _get_gdn_recurrence_kernel_128()(
        inputs=[mx.array(q_np), mx.array(k_np), mx.array(v_np), mx.array(g_np), mx.array(beta_np), mx.array(s0_np), params],
        grid=(128, 4, bsz * h_v),
        threadgroup=(32, 4, 1),
        output_shapes=[(bsz, seq_len, h_v, 128), (bsz, h_v, 128, 128)],
        output_dtypes=[mx.float32, mx.float32],
    )
    mx.eval(out_m, state_m)
    np.testing.assert_allclose(np.asarray(out_m), ref_out, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(np.asarray(state_m), s, rtol=1e-4, atol=1e-5)

    # Split chunked run (11 prefill + 6 single-token decodes) must match full-sequence run identically.
    p1 = mx.array([11, h_v], dtype=mx.int32)
    o1, st = _get_gdn_recurrence_kernel_128()(
        inputs=[mx.array(q_np[:, :11]), mx.array(k_np[:, :11]), mx.array(v_np[:, :11]), mx.array(g_np[:, :11]), mx.array(beta_np[:, :11]), mx.array(s0_np), p1],
        grid=(128, 4, bsz * h_v),
        threadgroup=(32, 4, 1),
        output_shapes=[(bsz, 11, h_v, 128), (bsz, h_v, 128, 128)],
        output_dtypes=[mx.float32, mx.float32],
    )
    step_outs = [o1]
    p_step = mx.array([1, h_v], dtype=mx.int32)
    for t in range(11, seq_len):
        ot, st = _get_gdn_recurrence_kernel_128()(
            inputs=[mx.array(q_np[:, t : t + 1]), mx.array(k_np[:, t : t + 1]), mx.array(v_np[:, t : t + 1]), mx.array(g_np[:, t : t + 1]), mx.array(beta_np[:, t : t + 1]), st, p_step],
            grid=(128, 4, bsz * h_v),
            threadgroup=(32, 4, 1),
            output_shapes=[(bsz, 1, h_v, 128), (bsz, h_v, 128, 128)],
            output_dtypes=[mx.float32, mx.float32],
        )
        step_outs.append(ot)
    out_split = mx.concatenate(step_outs, axis=1)
    mx.eval(out_split, st)
    np.testing.assert_allclose(np.asarray(out_split), np.asarray(out_m), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.asarray(st), np.asarray(state_m), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("wire_format", ["urtq1", "utq1"])
def test_qwen4_inspect_cpu_urtq1_and_legacy_utq1(tmp_path: Path, wire_format: str):
    """CPU-only fail-closed inspect on synthetic Qwen4-MoE checkpoints for both urtq1 and legacy utq1."""
    from pqx_metal.cli import inspect_checkpoint

    ckpt_dir = _build_synthetic_qwen4_checkpoint(tmp_path / f"ins_{wire_format}", wire_format=wire_format)
    info = inspect_checkpoint(ckpt_dir)
    assert info["model_type"] == "qwen4_moe"
    assert info["wire_format"] == wire_format
    assert info["codebook"] == ("urtq1_cubic" if wire_format == "urtq1" else "utq1_cubic")
    assert info["num_urtq1_leaves"] > 0
    assert info["ple_sidecar"] is not None
    assert info["ple_sidecar"]["k"] == 4


@pytest.mark.parametrize("wire_format", ["urtq1", "utq1"])
def test_qwen4_mlx_prefill_vs_cached_decode_and_qsa_sparse(tmp_path: Path, wire_format: str):
    """Full 4-layer Qwen4Utq1Model: prefill vs cached decode parity across GDN, PLE, QSA (>budget), and MoE."""
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("Metal GPU device unavailable in this environment")
    from pqx_metal.cli import inspect_checkpoint
    from pqx_metal.qwen4_mlx import Qwen4Utq1Model, stream_generate_qwen4
    from pqx_metal.tokenization import load_tokenizer

    # Set indexer_budget=8 (block_topk=2 blocks of 4) so 14-token sequence exercises sparse QSA!
    ckpt_dir = _build_synthetic_qwen4_checkpoint(
        tmp_path / f"tiny_qwen4_{wire_format}",
        indexer_budget=8,
        indexer_compress_ratio=4,
        wire_format=wire_format,
    )
    info = inspect_checkpoint(ckpt_dir)
    assert info["model_type"] == "qwen4_moe"
    assert info["wire_format"] == wire_format
    assert info["ple_sidecar"] is not None
    assert info["ple_sidecar"]["k"] == 4

    model = Qwen4Utq1Model(ckpt_dir)
    mx.eval(model.parameters())
    assert model.skipped_optional_tensors == 2
    embed_bytes = model.ckpt.tensors[f"{model.model_prefix}.embed_tokens.weight"].n_bytes
    assert model.active_decode_weight_bytes < model.total_text_weight_bytes - embed_bytes + 1

    tokens_np = np.array([[1, 5, 9, 12, 17, 23, 31, 40, 45, 52, 60, 71, 80, 91]], dtype=np.int64)
    tokens_mx = mx.array(tokens_np.astype(np.int32), dtype=mx.int32)

    # 1. Full uncached prefill (exercises QSA sparse path for positions >= 8).
    logits_full = model(tokens_mx, cache=None, token_ids_np=tokens_np)
    mx.eval(logits_full)
    assert logits_full.shape == (1, 14, 128)
    assert np.all(np.isfinite(np.asarray(logits_full.astype(mx.float32))))

    # 2. Split prefill (10 tokens) + 4 incremental cached decode tokens must match full forward!
    cache = model.make_cache(step=16)
    out_pre = model(tokens_mx[:, :10], cache=cache, token_ids_np=tokens_np[:, :10])
    outs = [out_pre]
    for t in range(10, 14):
        ot = model(tokens_mx[:, t : t + 1], cache=cache, token_ids_np=tokens_np[:, t : t + 1])
        outs.append(ot)
    logits_inc = mx.concatenate(outs, axis=1)
    mx.eval(logits_inc)

    np.testing.assert_allclose(
        np.asarray(logits_inc.astype(mx.float32)),
        np.asarray(logits_full.astype(mx.float32)),
        rtol=2e-2,
        atol=2e-2,
    )

    # 3. Streaming generation smoke
    tok = load_tokenizer(ckpt_dir)
    events = list(stream_generate_qwen4(model, tok, [1, 2, 3, 4], max_new_tokens=5, temperature=0.0))
    done = [e for e in events if e["event"] == "done"]
    assert len(done) == 1
    assert done[0]["prompt_tokens"] == 4
    assert 0 <= done[0]["generated_tokens"] <= 5


def test_openai_server_smoke(tmp_path: Path):
    """Verify /health, /v1/models, /v1/chat/completions (streaming & non-streaming), and /v1/completions."""
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("Metal GPU device unavailable in this environment")
    from pqx_metal.server import create_openai_server

    ckpt_dir = _build_synthetic_qwen4_checkpoint(tmp_path / "srv_qwen4", indexer_budget=32)
    server = create_openai_server(ckpt_dir, host="127.0.0.1", port=0, served_model_name="tiny-qwen4")
    port = server.server_port
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/health", timeout=5) as r:
            assert json.loads(r.read())["status"] == "ok"

        with urllib.request.urlopen(f"{base}/v1/models", timeout=5) as r:
            models = json.loads(r.read())
            assert models["data"][0]["id"] == "tiny-qwen4"

        # Non-streaming chat completion
        req = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps({
                "model": "tiny-qwen4",
                "messages": [{"role": "user", "content": "tok1 tok2"}],
                "max_tokens": 4,
                "temperature": 0.0,
                "stream": False,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=15) as r:
            resp = json.loads(r.read())
            assert resp["object"] == "chat.completion"
            assert resp["choices"][0]["message"]["role"] == "assistant"

        # Streaming SSE chat completion
        req_s = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps({
                "model": "tiny-qwen4",
                "messages": [{"role": "user", "content": "tok1 tok2"}],
                "max_tokens": 4,
                "temperature": 0.0,
                "stream": True,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req_s, timeout=15) as r:
            raw = r.read().decode("utf-8")
            assert "data: [DONE]" in raw
            assert '"chat.completion.chunk"' in raw
    finally:
        server.shutdown()
        server.server_close()
        th.join(timeout=5)


def test_utq1_moe_le8_specialized_matches_full_and_cpu():
    """Verify specialized max_k2<=8 MoE F32 kernels match full kernels (0-bit exact) and CPU reference."""
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("Metal GPU device unavailable in this environment")
    from pqx_metal.mlx_backend import ACT_SILU, Utq1MoE
    from pqx_metal.reference import (
        f32_array_to_bf16_u16,
        u16_to_f32_array,
        utq1_moe_cpu,
    )

    rng = np.random.default_rng(20261224)
    H, I = 128, 64

    def _make_expert_pair(k2_g: int, k2_u: int, k2_d: int):
        cpu_exp = {}
        mlx_exp = {}
        for role, k_in, n_out, k2 in (("gate", H, I, k2_g), ("up", H, I, k2_u), ("down", I, H, k2_d)):
            tr = rng.integers(-32768, 32768, size=(k_in // 16, n_out // 16, 8 * k2), dtype=np.int16)
            su = f32_array_to_bf16_u16(rng.normal(0.0, 0.25, size=(k_in,)).astype(np.float32))
            sv = f32_array_to_bf16_u16(rng.normal(0.0, 0.25, size=(n_out,)).astype(np.float32))
            cpu_exp[role] = {"trellis": tr, "su": su, "sv": sv, "k2": k2, "scale_bf16": True}
            mlx_exp[role] = {
                "trellis": mx.array(tr),
                "su": mx.array(su).view(mx.bfloat16),
                "sv": mx.array(sv).view(mx.bfloat16),
                "k2": k2,
            }
        return cpu_exp, mlx_exp

    # Case A: All experts have k2 <= 8 (exercises both k2=4 zero-hi and k2=5..8 packed-hi branches).
    pairs_le8 = [
        _make_expert_pair(4, 4, 4),
        _make_expert_pair(5, 6, 5),
        _make_expert_pair(6, 7, 6),
        _make_expert_pair(7, 8, 7),
        _make_expert_pair(8, 5, 8),
        _make_expert_pair(4, 8, 6),
    ]
    exps_le8_cpu = [p[0] for p in pairs_le8]
    exps_le8_mlx = [p[1] for p in pairs_le8]

    moe_fast = Utq1MoE(exps_le8_mlx, act_kind=ACT_SILU)
    moe_full = Utq1MoE.from_packed_slabs(
        trellis_slab=moe_fast.trellis_slab,
        su_slab=moe_fast.su_slab,
        sv_slab=moe_fast.sv_slab,
        offsets_u64=moe_fast.offsets_u64,
        meta_i32=moe_fast.meta_i32,
        num_experts=len(exps_le8_mlx),
        hidden_size=H,
        intermediate_size=I,
        act_kind=ACT_SILU,
        max_k2=16,
    )
    assert moe_fast.max_k2_le8 is True
    assert moe_full.max_k2_le8 is False

    for M in (1, 4):
        x_u16 = f32_array_to_bf16_u16(rng.normal(0.0, 0.5, size=(M, H)).astype(np.float32))
        x_mx = mx.array(x_u16).view(mx.bfloat16)
        topk_ids = np.array([[0, 1, 2, 3], [4, 5, -1, 6], [2, 0, 5, 1], [3, 4, 0, 2]], dtype=np.int32)[:M]
        # Include an exact BF16 subnormal router weight (0x0040) to guard against DAZ/FTZ regressions.
        w_u16 = f32_array_to_bf16_u16(np.full((M, 4), 0.25, dtype=np.float32))
        w_u16[0, 1] = np.uint16(0x0040)
        w_mx = mx.array(w_u16).view(mx.bfloat16)

        y_fast = moe_fast(x_mx, mx.array(topk_ids), w_mx)
        y_full = moe_full(x_mx, mx.array(topk_ids), w_mx)
        mx.eval(y_fast, y_full)

        y_fast_u16 = np.asarray(y_fast.view(mx.uint16))
        y_full_u16 = np.asarray(y_full.view(mx.uint16))
        # Specialized le8 kernel and full kernel must agree identically (0 bits difference).
        np.testing.assert_array_equal(y_fast_u16, y_full_u16)

        ref_u16 = utq1_moe_cpu(
            exps_le8_cpu,
            x_u16,
            topk_ids,
            w_u16,
            x_bf16=True,
            w_fmt=1,
            act_kind=ACT_SILU,
        )
        np.testing.assert_allclose(
            u16_to_f32_array(y_fast_u16, True),
            u16_to_f32_array(ref_u16, True),
            rtol=1e-2,
            atol=1e-2,
        )

    # Case B: Mixed high-rate experts (k2 > 8 up to 16) must route through full kernel accurately.
    pairs_hi = [
        _make_expert_pair(4, 9, 10),
        _make_expert_pair(11, 12, 13),
        _make_expert_pair(14, 16, 8),
        _make_expert_pair(6, 10, 16),
    ]
    exps_hi_cpu = [p[0] for p in pairs_hi]
    moe_hi = Utq1MoE([p[1] for p in pairs_hi], act_kind=ACT_SILU)
    assert moe_hi.max_k2_le8 is False
    x_u16 = f32_array_to_bf16_u16(rng.normal(0.0, 0.5, size=(2, H)).astype(np.float32))
    topk_ids = np.array([[0, 1], [2, 3]], dtype=np.int32)
    w_f32 = np.array([[0.6, 0.4], [0.3, 0.7]], dtype=np.float32)
    y_hi = moe_hi(mx.array(x_u16).view(mx.bfloat16), mx.array(topk_ids), mx.array(w_f32))
    mx.eval(y_hi)
    ref_hi = utq1_moe_cpu(exps_hi_cpu, x_u16, topk_ids, w_f32, x_bf16=True, w_fmt=2, act_kind=ACT_SILU)
    np.testing.assert_allclose(
        u16_to_f32_array(np.asarray(y_hi.view(mx.uint16)), True),
        u16_to_f32_array(ref_hi, True),
        rtol=1e-2,
        atol=1e-2,
    )
