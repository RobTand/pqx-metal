# SPDX-License-Identifier: MIT
"""Self-contained Qwen4-MoE (hybrid GatedDeltaNet + QSA + PLE + MoE) inference on Apple Silicon MLX."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple

import numpy as np

try:
    import mlx.core as mx
    import mlx.nn as nn
except ImportError as exc:  # pragma: no cover - CPU-only hosts
    raise ImportError(
        "pqx_metal.qwen4_mlx requires Apple Silicon MLX. Install with: pip install 'pqx-metal[mlx]'"
    ) from exc

from .loader import (
    URTQ1_MARKER_SUFFIXES,
    URTQ1_QUANT_FORMATS,
    PqxCheckpoint,
    PqxValidationError,
)
from .mlx_backend import ACT_SILU, Utq1Linear, Utq1MoE
from .ring import PleRingTable
from .tokenization import PqxTokenizer, load_tokenizer


# ============================================================================
# Helpers: dense / UTQ1 linear consumption, RoPE, sampling
# ============================================================================


class _DenseLinear(nn.Module):
    """BF16/FP16/FP32 unquantized linear projection."""

    def __init__(self, weight: mx.array, bias: Optional[mx.array] = None):
        super().__init__()
        self.weight = weight
        self.bias = bias

    def __call__(self, x: mx.array) -> mx.array:
        y = x @ self.weight.T
        if self.bias is not None:
            y = y + self.bias
        return y


def _consume_tensor_mlx(
    ckpt: PqxCheckpoint,
    key: str,
    consumed: Set[str],
    *,
    dtype: Optional[mx.Dtype] = None,
) -> mx.array:
    if key not in ckpt.tensors:
        raise PqxValidationError(f"Missing required checkpoint tensor '{key}'")
    consumed.add(key)
    arr = ckpt.load_tensor_mlx(key)
    if dtype is not None and arr.dtype != dtype:
        arr = arr.astype(dtype)
    return arr


def _consume_linear_or_dense_mlx(
    ckpt: PqxCheckpoint,
    prefix: str,
    prefill_mode: str,
    consumed: Set[str],
) -> nn.Module:
    leaf = ckpt.leaves.get(prefix)
    if leaf is not None and leaf.quant_format in URTQ1_QUANT_FORMATS:
        for te in leaf.tensors.values():
            consumed.add(te.key)
        return ckpt.load_utq1_linear_mlx(prefix, prefill_mode=prefill_mode)

    w_key = f"{prefix}.weight"
    if w_key in ckpt.tensors:
        w = _consume_tensor_mlx(ckpt, w_key, consumed)
        b_key = f"{prefix}.bias"
        b = _consume_tensor_mlx(ckpt, b_key, consumed) if b_key in ckpt.tensors else None
        return _DenseLinear(w, b)

    raise PqxValidationError(
        f"Missing required linear projection '{prefix}' (neither a UTQ1 leaf nor '{w_key}' found)"
    )


def _mark_moe_consumed(
    ckpt: PqxCheckpoint,
    experts_prefix: str,
    num_experts: int,
    consumed: Set[str],
) -> None:
    for e in range(num_experts):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            lname = f"{experts_prefix}.{e}.{proj}"
            leaf = ckpt.leaves.get(lname)
            if leaf is not None:
                for te in leaf.tensors.values():
                    consumed.add(te.key)
            else:
                w_key = f"{lname}.weight"
                if w_key in ckpt.tensors:
                    consumed.add(w_key)


def _rotate_half(x: mx.array) -> mx.array:
    half = int(x.shape[-1]) // 2
    return mx.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def _apply_partial_rope(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    """Apply rotary embeddings to the leading ``rotary_dim = cos.shape[-1]`` channels."""
    rot_dim = int(cos.shape[-1])
    x_rot = x[..., :rot_dim]
    x_pass = x[..., rot_dim:]
    x_rot = (x_rot * cos) + (_rotate_half(x_rot) * sin)
    if rot_dim == int(x.shape[-1]):
        return x_rot
    return mx.concatenate([x_rot, x_pass], axis=-1)


def _compute_rope_cos_sin(
    start_pos: int,
    length: int,
    inv_freq: mx.array,
    dtype: mx.Dtype,
) -> Tuple[mx.array, mx.array]:
    """Compute ``(cos, sin)`` of shape ``[1, length, rotary_dim]`` in ``dtype``."""
    pos = mx.arange(start_pos, start_pos + length, dtype=mx.float32)[:, None]  # [L, 1]
    freqs = pos * inv_freq[None, :]  # [L, rot_dim // 2]
    emb = mx.concatenate([freqs, freqs], axis=-1)[None, :, :]  # [1, L, rot_dim]
    return mx.cos(emb).astype(dtype), mx.sin(emb).astype(dtype)


def _depthwise_dilated_conv1d(
    x: mx.array,
    weight_2d: mx.array,
    conv_state: Optional[mx.array],
    *,
    kernel_size: int,
    dilation: int,
) -> Tuple[mx.array, mx.array]:
    """Exact causal dilated depthwise conv1d over ``x [B, T, C]`` with ``weight_2d [C, K]``.

    Returns ``(silu(conv_out), new_conv_state)`` where ``new_conv_state`` has shape
    ``[B, (K - 1) * dilation, C]``.
    """
    bsz, seq_len, channels = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    state_len = (kernel_size - 1) * dilation
    if conv_state is None:
        conv_state = mx.zeros((bsz, state_len, channels), dtype=x.dtype)
    x_ext = mx.concatenate([conv_state, x], axis=1)  # [B, state_len + T, C]
    new_state = x_ext[:, -state_len:, :] if state_len > 0 else conv_state

    # Compute in weight dtype matching PyTorch F.conv1d.
    xw = x_ext.astype(weight_2d.dtype)
    acc = xw[:, 0:seq_len, :] * weight_2d[:, 0]
    for k in range(1, kernel_size):
        off = k * dilation
        acc = acc + xw[:, off : off + seq_len, :] * weight_2d[:, k]
    out = nn.silu(acc.astype(mx.float32)).astype(x.dtype)
    return out, new_state


def sample_next_token(
    logits: mx.array,
    *,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
) -> mx.array:
    """Sample a single token index ``[B]`` (int32) from 2D ``logits [B, V]``."""
    if temperature <= 0.0:
        return mx.argmax(logits, axis=-1).astype(mx.int32)

    scaled = logits.astype(mx.float32) / float(temperature)
    vocab = int(scaled.shape[-1])

    if top_k > 0 and top_k < vocab:
        kth = int(top_k)
        # Partition descending: top-k largest values are at indices [:kth].
        part = mx.partition(-scaled, kth=kth - 1, axis=-1)
        thresh = -part[:, kth - 1 : kth]
        scaled = mx.where(scaled >= thresh, scaled, mx.array(-1e30, dtype=mx.float32))

    if 0.0 < top_p < 1.0:
        sorted_idx = mx.argsort(-scaled, axis=-1)
        sorted_logits = mx.take_along_axis(scaled, sorted_idx, axis=-1)
        sorted_probs = mx.softmax(sorted_logits, axis=-1)
        cum_probs = mx.cumsum(sorted_probs, axis=-1)
        # Keep the first token that pushes cumulative probability over top_p.
        keep = (cum_probs - sorted_probs) < float(top_p)
        masked_sorted = mx.where(keep, sorted_logits, mx.array(-1e30, dtype=mx.float32))
        sampled_pos = mx.random.categorical(masked_sorted, axis=-1)  # [B]
        return mx.take_along_axis(sorted_idx, sampled_pos[:, None], axis=-1).squeeze(-1).astype(mx.int32)

    return mx.random.categorical(scaled, axis=-1).astype(mx.int32)


# ============================================================================
# Native Metal FP32 GatedDeltaNet Recurrence Kernel
# ============================================================================


@lru_cache(maxsize=None)
def _get_gdn_recurrence_kernel_128():
    """Fused FP32 GatedDeltaNet recurrence kernel for ``d_k = 128, d_v = 128``.

    Each threadgroup ``(32, 4, 1)`` covers one ``(b, h_v, v_tile)`` with ``32`` columns
    of ``d_v`` and keeps all ``32`` rows of ``S[dk, dv]`` in registers across the entire
    sequence ``t = 0 .. T-1`` — zero intermediate global state traffic during prefill
    and a single read + write of ``S`` during decode.
    """
    return mx.fast.metal_kernel(
        name="pqx_gdn_recurrent_128_f32",
        input_names=["q", "k", "v", "g", "beta", "state_in", "params"],
        output_names=["out", "state_out"],
        source="""
        const int T = params[0];
        const int H_v = params[1];

        const uint tx = thread_position_in_threadgroup.x;   // 0..31 (dv_local)
        const uint ty = thread_position_in_threadgroup.y;   // 0..3  (dk tile)
        const uint dv = thread_position_in_grid.x;          // 0..127
        const uint bh = threadgroup_position_in_grid.z;     // 0..(B*H_v - 1)
        const uint b = bh / uint(H_v);
        const uint h = bh % uint(H_v);
        const uint tid = ty * 32u + tx;                     // 0..127
        const uint dk_base = ty * 32u;

        threadgroup float s_q[128];
        threadgroup float s_k[128];
        threadgroup float s_red[4][32];

        float s_reg[32];
        const ulong state_head_base = ulong(bh) * 16384ul;
        for (uint i = 0u; i < 32u; ++i) {
            s_reg[i] = state_in[state_head_base + ulong(dk_base + i) * 128ul + ulong(dv)];
        }

        for (int t = 0; t < T; ++t) {
            const ulong bt_h = (ulong(b) * ulong(T) + ulong(t)) * ulong(H_v) + ulong(h);
            const ulong vec_base = bt_h * 128ul;

            s_q[tid] = q[vec_base + ulong(tid)];
            s_k[tid] = k[vec_base + ulong(tid)];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float decay = exp(g[bt_h]);
            const float beta_val = beta[bt_h];
            const float v_val = v[vec_base + ulong(dv)];

            float partial_kv = 0.0f;
            for (uint i = 0u; i < 32u; ++i) {
                s_reg[i] *= decay;
                partial_kv = fma(s_reg[i], s_k[dk_base + i], partial_kv);
            }
            s_red[ty][tx] = partial_kv;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float kv_mem = s_red[0][tx] + s_red[1][tx] + s_red[2][tx] + s_red[3][tx];
            const float delta_val = (v_val - kv_mem) * beta_val;

            float partial_out = 0.0f;
            for (uint i = 0u; i < 32u; ++i) {
                s_reg[i] = fma(s_k[dk_base + i], delta_val, s_reg[i]);
                partial_out = fma(s_reg[i], s_q[dk_base + i], partial_out);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            s_red[ty][tx] = partial_out;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (ty == 0u) {
                out[vec_base + ulong(dv)] = s_red[0][tx] + s_red[1][tx] + s_red[2][tx] + s_red[3][tx];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint i = 0u; i < 32u; ++i) {
            state_out[state_head_base + ulong(dk_base + i) * 128ul + ulong(dv)] = s_reg[i];
        }
        """,
    )


@mx.compile
def _hc_mix_dense_compiled(
    h: mx.array,
    norm_w_grouped: mx.array,
    w_down_inj: mx.array,
    w_up: mx.array,
    eps: float,
    inv_hc: float,
    hc_count: int,
    hidden_size: int,
) -> Tuple[mx.array, mx.array]:
    bsz, seq_len = h.shape[0], h.shape[1]
    h4 = h.reshape(bsz, seq_len, hc_count, hidden_size)
    xn4 = (mx.fast.rms_norm(h4.astype(mx.float32), None, eps) * norm_w_grouped).astype(h.dtype)
    xn = xn4.reshape(bsz, seq_len, hc_count * hidden_size)
    di = xn @ w_down_inj.T
    d = nn.silu(di[..., :-hc_count] * inv_hc)
    inj = 2.0 * mx.sigmoid(di[..., -hc_count:] * inv_hc)
    w = mx.sigmoid(d @ w_up.T).reshape(bsz, seq_len, hc_count, hidden_size)
    mixed = mx.mean(w * xn4, axis=-2)
    return mixed, inj


@mx.compile
def _hc_combine_compiled(h: mx.array, block_out: mx.array, inj: mx.array) -> mx.array:
    return h + (block_out[:, :, None, :] * inj[:, :, :, None]).reshape(h.shape)


@mx.compile
def _rms_norm_gated_sigmoid(x: mx.array, gate: mx.array, weight: mx.array, eps: float) -> mx.array:
    in_dtype = x.dtype
    normed = mx.fast.rms_norm(x.astype(mx.float32), None, eps).astype(in_dtype) * weight
    return (normed.astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32))).astype(in_dtype)


@mx.compile
def _rms_norm_gated_silu(x: mx.array, gate: mx.array, weight: mx.array, eps: float) -> mx.array:
    in_dtype = x.dtype
    normed = mx.fast.rms_norm(x.astype(mx.float32), None, eps).astype(in_dtype) * weight
    return (normed.astype(mx.float32) * nn.silu(gate.astype(mx.float32))).astype(in_dtype)


@mx.compile
def _gdn_post_conv_prep(
    mixed_qkv: mx.array,
    ba: mx.array,
    a_log_f32: mx.array,
    dt_bias_f32: mx.array,
    key_dim: int,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    q_scale: float,
) -> Tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
    bsz, seq_len = mixed_qkv.shape[0], mixed_qkv.shape[1]
    q_f = mixed_qkv[:, :, :key_dim].reshape(bsz, seq_len, num_k_heads, head_k_dim).astype(mx.float32)
    k_f = mixed_qkv[:, :, key_dim : 2 * key_dim].reshape(bsz, seq_len, num_k_heads, head_k_dim).astype(mx.float32)
    v_f = mixed_qkv[:, :, 2 * key_dim :].reshape(bsz, seq_len, num_v_heads, head_v_dim).astype(mx.float32)
    q_f = q_f * mx.rsqrt(mx.sum(q_f * q_f, axis=-1, keepdims=True) + 1e-6) * q_scale
    k_f = k_f * mx.rsqrt(mx.sum(k_f * k_f, axis=-1, keepdims=True) + 1e-6)
    if num_v_heads != num_k_heads:
        rep = num_v_heads // num_k_heads
        q_f = mx.repeat(q_f, rep, axis=2)
        k_f = mx.repeat(k_f, rep, axis=2)
    b = ba[:, :, :num_v_heads].astype(mx.float32)
    a = ba[:, :, num_v_heads:].astype(mx.float32)
    beta = mx.sigmoid(b)
    g = -mx.exp(a_log_f32) * nn.softplus(a + dt_bias_f32)
    return q_f, k_f, v_f, g, beta


@mx.compile
def _qsa_qk_norm_rope(
    q: mx.array,
    k: mx.array,
    q_w_f32: mx.array,
    k_w_f32: mx.array,
    cur_cos: mx.array,
    cur_sin: mx.array,
    eps: float,
) -> Tuple[mx.array, mx.array]:
    in_dtype = q.dtype
    qn = mx.fast.rms_norm(q.astype(mx.float32), q_w_f32, eps).astype(in_dtype).transpose(0, 2, 1, 3)
    kn = mx.fast.rms_norm(k.astype(mx.float32), k_w_f32, eps).astype(in_dtype).transpose(0, 2, 1, 3)
    return _apply_partial_rope(qn, cur_cos, cur_sin), _apply_partial_rope(kn, cur_cos, cur_sin)


@mx.compile
def _moe_route_topk_norm(router_logits: mx.array, top_k: int) -> Tuple[mx.array, mx.array]:
    probs = mx.softmax(router_logits.astype(mx.float32), axis=-1)
    topk_ids = mx.argpartition(-probs, kth=top_k - 1, axis=-1)[..., :top_k].astype(mx.int32)
    topk_weights = mx.take_along_axis(probs, topk_ids, axis=-1)
    topk_weights = topk_weights / mx.sum(topk_weights, axis=-1, keepdims=True)
    return topk_ids, topk_weights.astype(router_logits.dtype)


@mx.compile
def _moe_route_topk_unnorm(router_logits: mx.array, top_k: int) -> Tuple[mx.array, mx.array]:
    probs = mx.softmax(router_logits.astype(mx.float32), axis=-1)
    topk_ids = mx.argpartition(-probs, kth=top_k - 1, axis=-1)[..., :top_k].astype(mx.int32)
    topk_weights = mx.take_along_axis(probs, topk_ids, axis=-1)
    return topk_ids, topk_weights.astype(router_logits.dtype)


@mx.compile
def _swiglu_mul(g: mx.array, u: mx.array) -> mx.array:
    return nn.silu(g) * u


@mx.compile
def _add_gated_shared(expert_out: mx.array, shared_gate: mx.array, shared_out: mx.array) -> mx.array:
    return expert_out + mx.sigmoid(shared_gate) * shared_out


@lru_cache(maxsize=64)
def _gdn_t1_params(h_v: int) -> mx.array:
    return mx.array([1, int(h_v)], dtype=mx.int32)


def gdn_recurrent_mlx(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: Optional[mx.array],
) -> Tuple[mx.array, mx.array]:
    """Run FP32 GatedDeltaNet recurrence over ``[B, T, H_v, D_k/D_v]``.

    Uses the fused Metal register-resident kernel for production ``D_k == D_v == 128``
    shapes and falls back to exact pure-MLX FP32 recurrence for arbitrary synthetic shapes.
    """
    bsz, seq_len, h_v, d_k = int(q.shape[0]), int(q.shape[1]), int(q.shape[2]), int(q.shape[3])
    d_v = int(v.shape[3])

    q_f = mx.contiguous(q if q.dtype == mx.float32 else q.astype(mx.float32))
    k_f = mx.contiguous(k if k.dtype == mx.float32 else k.astype(mx.float32))
    v_f = mx.contiguous(v if v.dtype == mx.float32 else v.astype(mx.float32))
    g_f = mx.contiguous(g if g.dtype == mx.float32 else g.astype(mx.float32))
    beta_f = mx.contiguous(beta if beta.dtype == mx.float32 else beta.astype(mx.float32))
    if state is None:
        state_f = mx.zeros((bsz, h_v, d_k, d_v), dtype=mx.float32)
    else:
        state_f = mx.contiguous(state if state.dtype == mx.float32 else state.astype(mx.float32))

    if d_k == 128 and d_v == 128:
        params = _gdn_t1_params(h_v) if seq_len == 1 else mx.array([seq_len, h_v], dtype=mx.int32)
        out, new_state = _get_gdn_recurrence_kernel_128()(
            inputs=[q_f, k_f, v_f, g_f, beta_f, state_f, params],
            grid=(128, 4, bsz * h_v),
            threadgroup=(32, 4, 1),
            output_shapes=[(bsz, seq_len, h_v, 128), (bsz, h_v, 128, 128)],
            output_dtypes=[mx.float32, mx.float32],
        )
        return out, new_state

    # Exact pure-MLX fallback for non-128 synthetic test dimensions.
    s = state_f
    outs: List[mx.array] = []
    for t in range(seq_len):
        q_t = q_f[:, t, :, :]  # [B, H_v, D_k]
        k_t = k_f[:, t, :, :]  # [B, H_v, D_k]
        v_t = v_f[:, t, :, :]  # [B, H_v, D_v]
        decay_t = mx.exp(g_f[:, t, :])[:, :, None, None]  # [B, H_v, 1, 1]
        beta_t = beta_f[:, t, :][:, :, None]  # [B, H_v, 1]

        s = s * decay_t
        kv_mem = mx.sum(s * k_t[:, :, :, None], axis=-2)  # [B, H_v, D_v]
        delta = (v_t - kv_mem) * beta_t
        s = s + k_t[:, :, :, None] * delta[:, :, None, :]
        out_t = mx.sum(s * q_t[:, :, :, None], axis=-2)  # [B, H_v, D_v]
        outs.append(out_t)
    return mx.stack(outs, axis=1), s


# ============================================================================
# Qwen4 Core Modules (Norms, Hyper-Connections, PLE, GDN, QSA, MoE)
# ============================================================================


class Qwen4RMSNorm(nn.Module):
    """One-centered RMSNorm ``(1 + weight) * rms_norm(x)`` with optional ``group_size``."""

    def __init__(self, weight: mx.array, eps: float = 1e-6, group_size: Optional[int] = None):
        super().__init__()
        # Keep (1 + weight) in FP32 so small near-zero weights do not quantize to 1.0 in BF16.
        self.w_f32 = 1.0 + weight.astype(mx.float32)
        self.eps = float(eps)
        self.group_size = int(group_size) if group_size is not None else None
        self.dim = int(weight.shape[-1])
        self.w_grouped = (
            self.w_f32.reshape(self.dim // self.group_size, self.group_size)
            if (self.group_size is not None and self.group_size != self.dim)
            else None
        )

    def __call__(self, x: mx.array) -> mx.array:
        in_dtype = x.dtype
        x_f = x.astype(mx.float32)
        if self.w_grouped is not None and self.group_size is not None:
            num_groups = self.dim // self.group_size
            xg = x_f.reshape(*x.shape[:-1], num_groups, self.group_size)
            normed = mx.fast.rms_norm(xg, None, self.eps) * self.w_grouped
            return normed.reshape(x.shape).astype(in_dtype)
        return mx.fast.rms_norm(x_f, self.w_f32, self.eps).astype(in_dtype)


class Qwen4RMSNormGated(nn.Module):
    """Standard-weight (NOT 1+weight) gated RMSNorm used in Qwen4 GatedDeltaNet."""

    def __init__(self, weight: mx.array, eps: float = 1e-6, activation: str = "sigmoid"):
        super().__init__()
        self.weight = weight
        self.eps = float(eps)
        self.activation = str(activation)

    def __call__(self, x: mx.array, gate: mx.array) -> mx.array:
        if self.activation == "sigmoid":
            return _rms_norm_gated_sigmoid(x, gate, self.weight, self.eps)
        if self.activation == "silu":
            return _rms_norm_gated_silu(x, gate, self.weight, self.eps)
        raise ValueError(f"Unsupported Qwen4RMSNormGated activation: {self.activation!r}")


class Qwen4GatedResidual(nn.Module):
    """Hyper-connection mix & combine block (`attn_hyper_connection`, `mlp_hyper_connection`, mixer)."""

    def __init__(
        self,
        ckpt: PqxCheckpoint,
        prefix: str,
        *,
        hidden_size: int,
        hc_count: int,
        eps: float,
        use_combine: bool,
        prefill_mode: str,
        consumed: Set[str],
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.hc_count = int(hc_count)
        self.inv_hc = 1.0 / float(self.hc_count)
        self.eps = float(eps)
        self.use_combine = bool(use_combine)
        self.hc_norm = Qwen4RMSNorm(
            _consume_tensor_mlx(ckpt, f"{prefix}.hc_norm.weight", consumed),
            eps=eps,
            group_size=self.hidden_size,
        )
        self.input_mix_weight_down = _consume_linear_or_dense_mlx(
            ckpt, f"{prefix}.input_mix_weight_down", prefill_mode, consumed
        )
        self.input_mix_weight_up = _consume_linear_or_dense_mlx(
            ckpt, f"{prefix}.input_mix_weight_up", prefill_mode, consumed
        )
        self.block_inject_weight = (
            _consume_linear_or_dense_mlx(ckpt, f"{prefix}.block_inject_weight", prefill_mode, consumed)
            if self.use_combine
            else None
        )
        # Fast fused dense path when down/up/inject are dense bias-free BF16/FP16 projections.
        self.w_down_inj: Optional[mx.array] = None
        if (
            self.use_combine
            and isinstance(self.input_mix_weight_down, _DenseLinear)
            and self.input_mix_weight_down.bias is None
            and isinstance(self.input_mix_weight_up, _DenseLinear)
            and self.input_mix_weight_up.bias is None
            and isinstance(self.block_inject_weight, _DenseLinear)
            and self.block_inject_weight.bias is None
            and self.hc_norm.w_grouped is not None
        ):
            self.w_down_inj = mx.contiguous(
                mx.concatenate([self.input_mix_weight_down.weight, self.block_inject_weight.weight], axis=0)
            )
            # Release duplicate references so fused slab carries zero extra UMA footprint.
            self.input_mix_weight_down = None  # type: ignore[assignment]
            self.block_inject_weight = None

    def __call__(self, hyper_input: mx.array):
        if self.w_down_inj is not None:
            assert self.hc_norm.w_grouped is not None and isinstance(self.input_mix_weight_up, _DenseLinear)
            mixed, inj = _hc_mix_dense_compiled(
                hyper_input,
                self.hc_norm.w_grouped,
                self.w_down_inj,
                self.input_mix_weight_up.weight,
                self.eps,
                self.inv_hc,
                self.hc_count,
                self.hidden_size,
            )
            return mixed, hyper_input, inj

        bsz, seq_len = int(hyper_input.shape[0]), int(hyper_input.shape[1])
        xn = self.hc_norm(hyper_input)
        w = nn.silu(self.input_mix_weight_down(xn) * self.inv_hc)
        w = mx.sigmoid(self.input_mix_weight_up(w)).reshape(bsz, seq_len, self.hc_count, self.hidden_size)
        mixed = mx.mean(
            w * xn.reshape(bsz, seq_len, self.hc_count, self.hidden_size),
            axis=-2,
        )
        if self.block_inject_weight is None:
            return mixed
        inj = 2.0 * mx.sigmoid(self.block_inject_weight(xn) * self.inv_hc)
        return mixed, hyper_input, inj


@dataclass
class GdnLayerCache:
    conv_state: Optional[mx.array] = None  # [B, K-1, C]
    recurrent_state: Optional[mx.array] = None  # [B, H_v, D_k, D_v] (fp32)


@dataclass
class AttnLayerCache:
    step: int = 256
    keys: Optional[mx.array] = None  # [B, H_kv, cap, head_dim]
    values: Optional[mx.array] = None  # [B, H_kv, cap, head_dim]
    indexer_raw_keys: Optional[mx.array] = None  # [B, cap, index_head_dim]
    offset: int = 0

    def update_kv(self, k: mx.array, v: mx.array) -> Tuple[mx.array, mx.array]:
        bsz, n_kv, seq_len, head_dim = int(k.shape[0]), int(k.shape[1]), int(k.shape[2]), int(k.shape[3])
        prev = self.offset
        if self.keys is None or (prev + seq_len) > int(self.keys.shape[2]):
            new_steps = ((prev + seq_len + self.step - 1) // self.step) * self.step
            k_buf = mx.zeros((bsz, n_kv, new_steps, head_dim), dtype=k.dtype)
            v_buf = mx.zeros((bsz, n_kv, new_steps, head_dim), dtype=v.dtype)
            if self.keys is not None and prev > 0:
                k_buf[:, :, :prev, :] = self.keys[:, :, :prev, :]
                v_buf[:, :, :prev, :] = self.values[:, :, :prev, :]
            self.keys, self.values = k_buf, v_buf
        self.keys[:, :, prev : prev + seq_len, :] = k
        self.values[:, :, prev : prev + seq_len, :] = v
        self.offset = prev + seq_len
        return self.keys[:, :, : self.offset, :], self.values[:, :, : self.offset, :]

    def update_indexer(self, raw_keys: mx.array) -> mx.array:
        """Append ``raw_keys [B, T, index_head_dim]`` and return ``[B, offset + T, index_head_dim]``."""
        bsz, seq_len, dim = int(raw_keys.shape[0]), int(raw_keys.shape[1]), int(raw_keys.shape[2])
        prev = self.offset
        if self.indexer_raw_keys is None or (prev + seq_len) > int(self.indexer_raw_keys.shape[1]):
            new_steps = ((prev + seq_len + self.step - 1) // self.step) * self.step
            buf = mx.zeros((bsz, new_steps, dim), dtype=raw_keys.dtype)
            if self.indexer_raw_keys is not None and prev > 0:
                buf[:, :prev, :] = self.indexer_raw_keys[:, :prev, :]
            self.indexer_raw_keys = buf
        self.indexer_raw_keys[:, prev : prev + seq_len, :] = raw_keys
        return self.indexer_raw_keys[:, : prev + seq_len, :]


@dataclass
class PleLayerCache:
    ngram_context: Optional[np.ndarray] = None  # [B, ngram_size - 1] int64
    conv_state: Optional[mx.array] = None  # [B, (K - 1) * dilation, hc_hidden]


@dataclass
class Qwen4Cache:
    layer_caches: List[Any] = field(default_factory=list)
    ple_caches: Dict[int, PleLayerCache] = field(default_factory=dict)
    seen_tokens: int = 0


class Qwen4PLELayer(nn.Module):
    """Per-Layer Embedding (hashed n-gram `mul1_ring` table + gated dilated conv1d)."""

    def __init__(
        self,
        ckpt: PqxCheckpoint,
        layer_prefix: str,
        text_cfg: Dict[str, Any],
        ple_table: PleRingTable,
        prefill_mode: str,
        consumed: Set[str],
    ):
        super().__init__()
        self.hidden_size = int(text_cfg["hidden_size"])
        self.hc_count = int(text_cfg.get("hc_count", 4))
        self.ngram_size = int(text_cfg.get("ngram_size", 3))
        self.heads_per_ngram = int(text_cfg.get("heads_per_ngram", 8))
        self.conv_kernel_size = int(text_cfg.get("ple_conv_kernel_size", 4))
        self.conv_dilation = self.ngram_size
        eos = text_cfg.get("eos_token_id", 248044)
        self.eos_token_id = int(eos[0] if isinstance(eos, list) else eos)
        eps = float(text_cfg.get("rms_norm_eps", 1e-6))

        self.ple_table = ple_table
        p = f"{layer_prefix}.ple"
        self.key_proj = _consume_linear_or_dense_mlx(ckpt, f"{p}.key_proj", prefill_mode, consumed)
        self.value_proj = _consume_linear_or_dense_mlx(ckpt, f"{p}.value_proj", prefill_mode, consumed)
        self.norm_key = Qwen4RMSNorm(
            _consume_tensor_mlx(ckpt, f"{p}.norm_key.weight", consumed),
            eps=eps,
            group_size=self.hidden_size,
        )
        self.norm_query = Qwen4RMSNorm(
            _consume_tensor_mlx(ckpt, f"{p}.norm_query.weight", consumed),
            eps=eps,
            group_size=self.hidden_size,
        )
        self.norm_conv = Qwen4RMSNorm(
            _consume_tensor_mlx(ckpt, f"{p}.norm_conv.weight", consumed),
            eps=eps,
            group_size=self.hidden_size,
        )
        conv_w = _consume_tensor_mlx(ckpt, f"{p}.conv1d.weight", consumed)
        self.conv_weight_2d = conv_w.squeeze(1) if conv_w.ndim == 3 else conv_w  # [hc_hidden, K]

    def __call__(
        self,
        hidden_states: mx.array,
        input_ids_np: np.ndarray,
        ple_cache: Optional[PleLayerCache],
    ) -> mx.array:
        bsz, seq_len = int(hidden_states.shape[0]), int(hidden_states.shape[1])
        ctx_len = self.ngram_size - 1
        if ple_cache is not None and ple_cache.ngram_context is not None:
            ctx = ple_cache.ngram_context
        else:
            ctx = np.full((bsz, ctx_len), self.eos_token_id, dtype=np.int64)
        token_history = np.concatenate([ctx, input_ids_np], axis=1)
        if ple_cache is not None:
            ple_cache.ngram_context = token_history[:, -ctx_len:].copy()

        embeddings = self.ple_table.lookup_mlx(
            token_history,
            seq_len,
            heads_per_ngram=self.heads_per_ngram,
            eos_token=self.eos_token_id,
            out_dtype=hidden_states.dtype,
        )
        key_normed = self.norm_key(self.key_proj(embeddings)).reshape(bsz, seq_len, self.hc_count, self.hidden_size)
        value = self.value_proj(embeddings)
        query_normed = self.norm_query(hidden_states).reshape(bsz, seq_len, self.hc_count, self.hidden_size)

        gate = mx.sum(key_normed * query_normed, axis=-1, keepdims=True) / math.sqrt(float(self.hidden_size))
        gate_f = gate.astype(mx.float32)
        gate_signed = (mx.sqrt(mx.maximum(mx.abs(gate_f), 1e-6)) * mx.sign(gate_f)).astype(hidden_states.dtype)
        gated_value = (mx.sigmoid(gate_signed) * value[:, :, None, :]).reshape(bsz, seq_len, -1)
        gated_value_normed = self.norm_conv(gated_value)

        conv_state = ple_cache.conv_state if ple_cache is not None else None
        conv_out, new_conv_state = _depthwise_dilated_conv1d(
            gated_value_normed,
            self.conv_weight_2d,
            conv_state,
            kernel_size=self.conv_kernel_size,
            dilation=self.conv_dilation,
        )
        if ple_cache is not None:
            ple_cache.conv_state = new_conv_state
        return gated_value + conv_out


class Qwen4GatedDeltaNet(nn.Module):
    """Linear attention block with causal conv1d + FP32 GatedDeltaNet recurrence."""

    def __init__(
        self,
        ckpt: PqxCheckpoint,
        layer_prefix: str,
        text_cfg: Dict[str, Any],
        prefill_mode: str,
        consumed: Set[str],
    ):
        super().__init__()
        self.num_k_heads = int(text_cfg["linear_num_key_heads"])
        self.num_v_heads = int(text_cfg["linear_num_value_heads"])
        self.head_k_dim = int(text_cfg["linear_key_head_dim"])
        self.head_v_dim = int(text_cfg["linear_value_head_dim"])
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.conv_kernel_size = int(text_cfg.get("linear_conv_kernel_dim", 4))
        eps = float(text_cfg.get("rms_norm_eps", 1e-6))
        gate_act = str(text_cfg.get("output_gate_type") or text_cfg.get("hidden_act", "silu"))

        p = f"{layer_prefix}.linear_attn"
        self.in_proj_qkv = _consume_linear_or_dense_mlx(ckpt, f"{p}.in_proj_qkv", prefill_mode, consumed)
        self.in_proj_z = _consume_linear_or_dense_mlx(ckpt, f"{p}.in_proj_z", prefill_mode, consumed)
        self.in_proj_b = _consume_linear_or_dense_mlx(ckpt, f"{p}.in_proj_b", prefill_mode, consumed)
        self.in_proj_a = _consume_linear_or_dense_mlx(ckpt, f"{p}.in_proj_a", prefill_mode, consumed)
        self.out_proj = _consume_linear_or_dense_mlx(ckpt, f"{p}.out_proj", prefill_mode, consumed)
        self.w_ba: Optional[mx.array] = None
        if (
            isinstance(self.in_proj_b, _DenseLinear)
            and self.in_proj_b.bias is None
            and isinstance(self.in_proj_a, _DenseLinear)
            and self.in_proj_a.bias is None
        ):
            self.w_ba = mx.contiguous(mx.concatenate([self.in_proj_b.weight, self.in_proj_a.weight], axis=0))
            self.in_proj_b = None  # type: ignore[assignment]
            self.in_proj_a = None  # type: ignore[assignment]
        self._q_scale = float(self.head_k_dim ** -0.5)

        conv_w = _consume_tensor_mlx(ckpt, f"{p}.conv1d.weight", consumed)
        self.conv_weight_2d = conv_w.squeeze(1) if conv_w.ndim == 3 else conv_w
        self.A_log_f32 = _consume_tensor_mlx(ckpt, f"{p}.A_log", consumed, dtype=mx.float32)
        self.dt_bias_f32 = _consume_tensor_mlx(ckpt, f"{p}.dt_bias", consumed, dtype=mx.float32)
        self.norm = Qwen4RMSNormGated(
            _consume_tensor_mlx(ckpt, f"{p}.norm.weight", consumed),
            eps=eps,
            activation=gate_act,
        )

    def __call__(self, x: mx.array, cache: Optional[GdnLayerCache]) -> mx.array:
        bsz, seq_len = int(x.shape[0]), int(x.shape[1])
        mixed_qkv = self.in_proj_qkv(x)
        z = self.in_proj_z(x).reshape(bsz, seq_len, self.num_v_heads, self.head_v_dim)
        ba = (x @ self.w_ba.T) if self.w_ba is not None else mx.concatenate([self.in_proj_b(x), self.in_proj_a(x)], axis=-1)

        conv_state = cache.conv_state if cache is not None else None
        mixed_qkv, new_conv_state = _depthwise_dilated_conv1d(
            mixed_qkv,
            self.conv_weight_2d,
            conv_state,
            kernel_size=self.conv_kernel_size,
            dilation=1,
        )
        if cache is not None:
            cache.conv_state = new_conv_state

        q_f, k_f, v_f, g, beta = _gdn_post_conv_prep(
            mixed_qkv,
            ba,
            self.A_log_f32,
            self.dt_bias_f32,
            self.key_dim,
            self.num_k_heads,
            self.num_v_heads,
            self.head_k_dim,
            self.head_v_dim,
            self._q_scale,
        )

        rec_state = cache.recurrent_state if cache is not None else None
        core_out, new_rec_state = gdn_recurrent_mlx(q_f, k_f, v_f, g, beta, rec_state)
        if cache is not None:
            cache.recurrent_state = new_rec_state

        core_out = self.norm(core_out.astype(x.dtype), z).reshape(bsz, seq_len, self.value_dim)
        return self.out_proj(core_out)


class Qwen4QSAIndexer(nn.Module):
    """Query-Sparse Attention block indexer (`indexer_budget=2048`, `compress_ratio=4`)."""

    def __init__(
        self,
        ckpt: PqxCheckpoint,
        prefix: str,
        text_cfg: Dict[str, Any],
        prefill_mode: str,
        consumed: Set[str],
    ):
        super().__init__()
        self.n_heads = int(text_cfg.get("indexer_n_heads", 4))
        self.kv_heads = int(text_cfg.get("indexer_kv_heads", 1))
        self.head_dim = int(text_cfg.get("indexer_head_dim", 128))
        self.token_budget = int(text_cfg.get("indexer_budget", 2048))
        self.compress_ratio = int(text_cfg.get("indexer_compress_ratio", 4))
        self.block_topk = self.token_budget // self.compress_ratio
        eps = float(text_cfg.get("rms_norm_eps", 1e-6))

        self.index_qk_proj = _consume_linear_or_dense_mlx(ckpt, f"{prefix}.index_qk_proj", prefill_mode, consumed)
        self.q_layernorm = Qwen4RMSNorm(_consume_tensor_mlx(ckpt, f"{prefix}.q_layernorm.weight", consumed), eps=eps)
        self.k_layernorm = Qwen4RMSNorm(_consume_tensor_mlx(ckpt, f"{prefix}.k_layernorm.weight", consumed), eps=eps)

    def __call__(
        self,
        x: mx.array,
        full_cos: mx.array,
        full_sin: mx.array,
        cache: Optional[AttnLayerCache],
    ) -> Optional[mx.array]:
        """Update indexer raw-key cache and return a boolean visibility mask ``[B, 1, T, kv_len]``
        when ``kv_len > token_budget``, or ``None`` when dense causal SDPA is exact.
        """
        bsz, seq_len = int(x.shape[0]), int(x.shape[1])
        qk = self.index_qk_proj(x)
        q_dim = self.n_heads * self.head_dim
        q = qk[:, :, :q_dim].reshape(bsz, seq_len, self.n_heads, self.head_dim)
        raw_k = qk[:, :, q_dim:].reshape(bsz, seq_len, self.head_dim)

        all_raw_k = cache.update_indexer(raw_k) if cache is not None else raw_k
        kv_len = int(all_raw_k.shape[1])
        start_pos = kv_len - seq_len

        # When every query sees <= token_budget tokens (all complete blocks <= block_topk),
        # QSA selects 100% of causal tokens — mathematically identical to dense causal SDPA.
        if (kv_len // self.compress_ratio) <= self.block_topk:
            return None

        cur_cos = full_cos[:, start_pos:kv_len, :][:, :, None, :]  # [1, T, 1, rot]
        cur_sin = full_sin[:, start_pos:kv_len, :][:, :, None, :]
        q = self.q_layernorm(q)
        q = _apply_partial_rope(q, cur_cos, cur_sin)  # [B, T, n_heads, head_dim]

        num_blocks = kv_len // self.compress_ratio
        trimmed = all_raw_k[:, : num_blocks * self.compress_ratio, :].reshape(
            bsz, num_blocks, self.compress_ratio, self.head_dim
        )
        pooled = mx.mean(trimmed.astype(mx.float32), axis=2).astype(all_raw_k.dtype)
        pooled = self.k_layernorm(pooled)
        block_starts = mx.arange(0, num_blocks * self.compress_ratio, self.compress_ratio, dtype=mx.int32)
        blk_cos = full_cos[:, block_starts, :]  # [1, num_blocks, rot]
        blk_sin = full_sin[:, block_starts, :]
        block_keys = _apply_partial_rope(pooled, blk_cos, blk_sin)  # [B, num_blocks, head_dim]

        # Scores: [B, T, n_heads, head_dim] @ [B, 1, head_dim, num_blocks] -> [B, T, n_heads, num_blocks]
        scores_h = mx.matmul(
            q.astype(mx.float32),
            mx.swapaxes(block_keys.astype(mx.float32), -1, -2)[:, None, :, :],
        )
        scores = mx.sum(mx.maximum(scores_h, 0.0), axis=2) * (self.head_dim ** -0.5)  # [B, T, num_blocks]

        # Mask incomplete / future blocks per query position p: complete blocks satisfy (b + 1) * cr <= p + 1.
        q_pos = mx.arange(start_pos, kv_len, dtype=mx.int32)[None, :, None]  # [1, T, 1]
        b_idx = mx.arange(num_blocks, dtype=mx.int32)[None, None, :]  # [1, 1, num_blocks]
        blk_valid = ((b_idx + 1) * self.compress_ratio) <= (q_pos + 1)
        masked_scores = mx.where(blk_valid, scores, mx.array(-1e30, dtype=mx.float32))

        k_sel = min(self.block_topk, num_blocks)
        if k_sel < num_blocks:
            # Threshold at the k_sel-th largest score per query; tie-break stably via argpartition.
            top_ids = mx.argpartition(-masked_scores, kth=k_sel - 1, axis=-1)[:, :, :k_sel]  # [B, T, k_sel]
            # Build block selection mask [B, T, num_blocks]
            blk_sel = mx.any(top_ids[:, :, :, None] == b_idx[:, :, None, :], axis=2) & blk_valid
        else:
            blk_sel = blk_valid

        # Expand block mask to token positions [0 .. num_blocks * cr - 1]
        tok_blk_mask = mx.repeat(blk_sel, self.compress_ratio, axis=-1)  # [B, T, num_blocks * cr]
        rem = kv_len - num_blocks * self.compress_ratio
        if rem > 0:
            tok_blk_mask = mx.concatenate(
                [tok_blk_mask, mx.zeros((bsz, seq_len, rem), dtype=mx.bool_)],
                axis=-1,
            )

        # Always include the causal tail tokens inside each query's own incomplete block.
        k_pos = mx.arange(kv_len, dtype=mx.int32)[None, None, :]  # [1, 1, kv_len]
        tail_start = ((q_pos + 1) // self.compress_ratio) * self.compress_ratio
        tail_mask = (k_pos >= tail_start) & (k_pos <= q_pos)
        causal_mask = k_pos <= q_pos
        visible = (tok_blk_mask | tail_mask) & causal_mask
        return visible[:, None, :, :]  # [B, 1, T, kv_len]


class Qwen4Attention(nn.Module):
    """Full attention block with gated Q projection, Q/K RMSNorm, partial RoPE, and QSA Indexer."""

    def __init__(
        self,
        ckpt: PqxCheckpoint,
        layer_prefix: str,
        text_cfg: Dict[str, Any],
        prefill_mode: str,
        consumed: Set[str],
    ):
        super().__init__()
        self.n_heads = int(text_cfg["num_attention_heads"])
        self.n_kv_heads = int(text_cfg["num_key_value_heads"])
        self.head_dim = int(text_cfg.get("head_dim", int(text_cfg["hidden_size"]) // self.n_heads))
        self.scale = self.head_dim ** -0.5
        eps = float(text_cfg.get("rms_norm_eps", 1e-6))

        p = f"{layer_prefix}.self_attn"
        self.q_proj = _consume_linear_or_dense_mlx(ckpt, f"{p}.q_proj", prefill_mode, consumed)
        self.k_proj = _consume_linear_or_dense_mlx(ckpt, f"{p}.k_proj", prefill_mode, consumed)
        self.v_proj = _consume_linear_or_dense_mlx(ckpt, f"{p}.v_proj", prefill_mode, consumed)
        self.o_proj = _consume_linear_or_dense_mlx(ckpt, f"{p}.o_proj", prefill_mode, consumed)
        self.q_norm = Qwen4RMSNorm(_consume_tensor_mlx(ckpt, f"{p}.q_norm.weight", consumed), eps=eps)
        self.k_norm = Qwen4RMSNorm(_consume_tensor_mlx(ckpt, f"{p}.k_norm.weight", consumed), eps=eps)
        self.indexer = Qwen4QSAIndexer(ckpt, f"{p}.indexer", text_cfg, prefill_mode, consumed)

    def __call__(
        self,
        x: mx.array,
        full_cos: mx.array,
        full_sin: mx.array,
        cache: Optional[AttnLayerCache],
    ) -> mx.array:
        bsz, seq_len = int(x.shape[0]), int(x.shape[1])
        qsa_mask = self.indexer(x, full_cos, full_sin, cache)

        start_pos = cache.offset if cache is not None else 0
        cur_cos = full_cos[:, start_pos : start_pos + seq_len, :][:, None, :, :]  # [1, 1, T, rot]
        cur_sin = full_sin[:, start_pos : start_pos + seq_len, :][:, None, :, :]

        qg = self.q_proj(x).reshape(bsz, seq_len, self.n_heads, self.head_dim * 2)
        q = qg[..., : self.head_dim]
        gate = qg[..., self.head_dim :].reshape(bsz, seq_len, self.n_heads * self.head_dim)

        k = self.k_proj(x).reshape(bsz, seq_len, self.n_kv_heads, self.head_dim)
        v = self.v_proj(x).reshape(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        q, k = _qsa_qk_norm_rope(q, k, self.q_norm.w_f32, self.k_norm.w_f32, cur_cos, cur_sin, self.q_norm.eps)

        if cache is not None:
            k, v = cache.update_kv(k, v)

        if qsa_mask is not None:
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=qsa_mask)
        else:
            mask = "causal" if seq_len > 1 else None
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)

        out = out.transpose(0, 2, 1, 3).reshape(bsz, seq_len, self.n_heads * self.head_dim)
        out = out * mx.sigmoid(gate)
        return self.o_proj(out)


class Qwen4SharedMLP(nn.Module):
    def __init__(self, ckpt: PqxCheckpoint, prefix: str, prefill_mode: str, consumed: Set[str]):
        super().__init__()
        self.gate_proj = _consume_linear_or_dense_mlx(ckpt, f"{prefix}.gate_proj", prefill_mode, consumed)
        self.up_proj = _consume_linear_or_dense_mlx(ckpt, f"{prefix}.up_proj", prefill_mode, consumed)
        self.down_proj = _consume_linear_or_dense_mlx(ckpt, f"{prefix}.down_proj", prefill_mode, consumed)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(_swiglu_mul(self.gate_proj(x), self.up_proj(x)))


class Qwen4SparseMoeBlock(nn.Module):
    """Top-K routed UTQ1 MoE + sigmoid-gated shared expert."""

    def __init__(
        self,
        ckpt: PqxCheckpoint,
        layer_prefix: str,
        text_cfg: Dict[str, Any],
        prefill_mode: str,
        consumed: Set[str],
    ):
        super().__init__()
        self.num_experts = int(text_cfg["num_experts"])
        self.top_k = int(text_cfg["num_experts_per_tok"])
        self.norm_topk_prob = bool(text_cfg.get("norm_topk_prob", True))

        p = f"{layer_prefix}.mlp"
        self.gate = _consume_linear_or_dense_mlx(ckpt, f"{p}.gate", prefill_mode, consumed)
        self.shared_expert = Qwen4SharedMLP(ckpt, f"{p}.shared_expert", prefill_mode, consumed)
        self.shared_expert_gate = _consume_linear_or_dense_mlx(
            ckpt, f"{p}.shared_expert_gate", prefill_mode, consumed
        )

        experts_prefix = f"{p}.experts"
        self.experts: Utq1MoE = ckpt.load_utq1_moe_mlx(
            experts_prefix,
            self.num_experts,
            act_kind=ACT_SILU,
            clamp_limit=0.0,
            consumed=consumed,
        )

    def __call__(self, x: mx.array) -> mx.array:
        router_logits = self.gate(x)
        if self.norm_topk_prob:
            topk_ids, topk_weights = _moe_route_topk_norm(router_logits, self.top_k)
        else:
            topk_ids, topk_weights = _moe_route_topk_unnorm(router_logits, self.top_k)

        expert_out = self.experts(x, topk_ids, topk_weights)
        return _add_gated_shared(expert_out, self.shared_expert_gate(x), self.shared_expert(x))


class Qwen4Layer(nn.Module):
    def __init__(
        self,
        ckpt: PqxCheckpoint,
        model_prefix: str,
        layer_idx: int,
        text_cfg: Dict[str, Any],
        ple_table: Optional[PleRingTable],
        prefill_mode: str,
        consumed: Set[str],
    ):
        super().__init__()
        self.layer_idx = int(layer_idx)
        layer_types = text_cfg.get("layer_types") or []
        self.layer_type = (
            str(layer_types[layer_idx])
            if layer_idx < len(layer_types)
            else ("full_attention" if (layer_idx + 1) % int(text_cfg.get("full_attention_interval", 4)) == 0 else "linear_attention")
        )
        hidden_size = int(text_cfg["hidden_size"])
        hc_count = int(text_cfg.get("hc_count", 4))
        eps = float(text_cfg.get("rms_norm_eps", 1e-6))

        lp = f"{model_prefix}.layers.{layer_idx}"
        ple_ids_1based = set(int(x) for x in (text_cfg.get("ple_layer_ids") or []))
        if (layer_idx + 1) in ple_ids_1based:
            if ple_table is None:
                raise PqxValidationError(
                    f"Layer {layer_idx} requires PLE (ple_layer_ids={sorted(ple_ids_1based)}), "
                    "but ngram_embedding.safetensors sidecar was not found."
                )
            self.ple: Optional[Qwen4PLELayer] = Qwen4PLELayer(
                ckpt, lp, text_cfg, ple_table, prefill_mode, consumed
            )
        else:
            self.ple = None

        self.attn_hyper_connection = Qwen4GatedResidual(
            ckpt,
            f"{lp}.attn_hyper_connection",
            hidden_size=hidden_size,
            hc_count=hc_count,
            eps=eps,
            use_combine=True,
            prefill_mode=prefill_mode,
            consumed=consumed,
        )
        if self.layer_type == "linear_attention":
            self.linear_attn: Optional[Qwen4GatedDeltaNet] = Qwen4GatedDeltaNet(
                ckpt, lp, text_cfg, prefill_mode, consumed
            )
            self.self_attn: Optional[Qwen4Attention] = None
        elif self.layer_type == "full_attention":
            self.linear_attn = None
            self.self_attn = Qwen4Attention(ckpt, lp, text_cfg, prefill_mode, consumed)
        else:
            raise PqxValidationError(f"Unsupported Qwen4 layer_type={self.layer_type!r} at layer {layer_idx}")

        self.mlp_hyper_connection = Qwen4GatedResidual(
            ckpt,
            f"{lp}.mlp_hyper_connection",
            hidden_size=hidden_size,
            hc_count=hc_count,
            eps=eps,
            use_combine=True,
            prefill_mode=prefill_mode,
            consumed=consumed,
        )
        self.mlp = Qwen4SparseMoeBlock(ckpt, lp, text_cfg, prefill_mode, consumed)

    def __call__(
        self,
        h: mx.array,
        *,
        input_ids_np: Optional[np.ndarray],
        full_cos: mx.array,
        full_sin: mx.array,
        layer_cache: Any,
        ple_cache: Optional[PleLayerCache],
    ) -> mx.array:
        bsz, seq_len = int(h.shape[0]), int(h.shape[1])
        if self.ple is not None:
            assert input_ids_np is not None
            h = h + self.ple(h, input_ids_np, ple_cache)

        x_attn, hyper_in, inj = self.attn_hyper_connection(h)
        if self.linear_attn is not None:
            block_out = self.linear_attn(x_attn, layer_cache)
        else:
            assert self.self_attn is not None
            block_out = self.self_attn(x_attn, full_cos, full_sin, layer_cache)
        h = _hc_combine_compiled(hyper_in, block_out, inj)

        x_mlp, hyper_in, inj = self.mlp_hyper_connection(h)
        block_out = self.mlp(x_mlp)
        h = _hc_combine_compiled(hyper_in, block_out, inj)
        return h


# ============================================================================
# Top-Level Qwen4Utq1Model
# ============================================================================


def _resolve_qwen4_text_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    mt = cfg.get("model_type")
    if mt == "qwen4_moe":
        tc = cfg.get("text_config")
        if not isinstance(tc, dict):
            raise PqxValidationError("qwen4_moe config.json is missing text_config dict")
        return tc
    if mt == "qwen4_moe_text":
        return cfg
    raise PqxValidationError(f"Expected Qwen4 model_type ('qwen4_moe' or 'qwen4_moe_text'), got {mt!r}")


class Qwen4Utq1Model(nn.Module):
    """Native Apple Silicon Metal/MLX Qwen4-MoE text runner for PQX v1.0 checkpoints."""

    OPTIONAL_NON_TEXT_PREFIXES = ("model.visual.", "visual.", "mtp.")

    def __init__(
        self,
        model_dir: str | Path,
        *,
        prefill_mode: str = "auto",
        ple_resident: bool = False,
        verify_utq1_magic: bool = True,
    ):
        super().__init__()
        self.model_dir = Path(model_dir)
        self.ckpt = PqxCheckpoint(self.model_dir, verify_utq1_magic=verify_utq1_magic)
        self.cfg = self.ckpt.config
        self.text_cfg = _resolve_qwen4_text_config(self.cfg)
        self.prefill_mode = prefill_mode

        self.hidden_size = int(self.text_cfg["hidden_size"])
        self.hc_count = int(self.text_cfg.get("hc_count", 4))
        self.num_layers = int(self.text_cfg["num_hidden_layers"])
        self.head_dim = int(self.text_cfg.get("head_dim", 256))
        self.tie_word_embeddings = bool(self.text_cfg.get("tie_word_embeddings", self.cfg.get("tie_word_embeddings", False)))
        eps = float(self.text_cfg.get("rms_norm_eps", 1e-6))

        rope_params = self.text_cfg.get("rope_parameters") or {}
        rope_theta = float(rope_params.get("rope_theta", self.text_cfg.get("rope_theta", 10_000_000.0)))
        partial_rotary = float(rope_params.get("partial_rotary_factor", self.text_cfg.get("partial_rotary_factor", 0.25)))
        self.rotary_dim = int(self.head_dim * partial_rotary)
        self.inv_freq = 1.0 / (
            rope_theta ** (mx.arange(0, self.rotary_dim, 2, dtype=mx.float32) / float(self.rotary_dim))
        )

        # Auto-detect root prefix (multimodal wrapper uses model.language_model.*).
        if "model.language_model.embed_tokens.weight" in self.ckpt.tensors:
            self.model_prefix = "model.language_model"
        elif "model.embed_tokens.weight" in self.ckpt.tensors:
            self.model_prefix = "model"
        else:
            raise PqxValidationError("Missing embed_tokens.weight under 'model.language_model' or 'model'")

        # Open optional PLE mul1_ring sidecar (mmap by default -> ~0 B GPU residency).
        self.ple_table: Optional[PleRingTable] = None
        if self.ckpt.ple_sidecar is not None:
            self.ple_table = PleRingTable(self.ckpt.ple_sidecar, resident=ple_resident)

        consumed: Set[str] = set()
        with self.ckpt.open_shards():
            self.embed_tokens = _consume_tensor_mlx(self.ckpt, f"{self.model_prefix}.embed_tokens.weight", consumed)
            self.layers = [
                Qwen4Layer(
                    self.ckpt,
                    self.model_prefix,
                    i,
                    self.text_cfg,
                    self.ple_table,
                    prefill_mode,
                    consumed,
                )
                for i in range(self.num_layers)
            ]
            self.hyper_connection_mixer = Qwen4GatedResidual(
                self.ckpt,
                f"{self.model_prefix}.hyper_connection_mixer",
                hidden_size=self.hidden_size,
                hc_count=self.hc_count,
                eps=eps,
                use_combine=False,
                prefill_mode=prefill_mode,
                consumed=consumed,
            )

            has_lm_head = ("lm_head" in self.ckpt.leaves) or ("lm_head.weight" in self.ckpt.tensors)
            if not self.tie_word_embeddings:
                if not has_lm_head:
                    raise PqxValidationError("tie_word_embeddings=False requires an explicit 'lm_head'")
                self.lm_head: Optional[nn.Module] = _consume_linear_or_dense_mlx(
                    self.ckpt, "lm_head", prefill_mode, consumed
                )
            else:
                if has_lm_head:
                    raise PqxValidationError("tie_word_embeddings=True contradicts presence of 'lm_head'")
                self.lm_head = None

        skipped_optional: List[str] = []
        unexpected_unconsumed: List[str] = []
        for k in sorted(set(self.ckpt.tensors.keys()) - consumed):
            if k.startswith(self.OPTIONAL_NON_TEXT_PREFIXES):
                skipped_optional.append(k)
            else:
                unexpected_unconsumed.append(k)
        if unexpected_unconsumed:
            raise PqxValidationError(
                f"Fail-closed: {len(unexpected_unconsumed)} text checkpoint tensor(s) not consumed by "
                f"Qwen4Utq1Model: {unexpected_unconsumed[:5]}"
            )
        self.skipped_optional_tensors = len(skipped_optional)

        # Active per-token decode weight bytes (non-embedding dense + lm_head + top-k/E routed MoE).
        # Decode reads only 1 embedding row (~4 KB), not the full embed_tokens table.
        embed_key = f"{self.model_prefix}.embed_tokens.weight"
        embed_bytes = 0
        dense_bytes = 0
        moe_bytes = 0
        for k, t in self.ckpt.tensors.items():
            if k not in consumed or k.endswith(URTQ1_MARKER_SUFFIXES):
                continue
            if k == embed_key:
                embed_bytes += t.n_bytes
            elif ".mlp.experts." in k:
                moe_bytes += t.n_bytes
            else:
                dense_bytes += t.n_bytes
        num_e = max(1, int(self.text_cfg.get("num_experts", 256)))
        top_k = int(self.text_cfg.get("num_experts_per_tok", 8))
        self.total_text_weight_bytes = embed_bytes + dense_bytes + moe_bytes
        self.active_decode_weight_bytes = dense_bytes + int(round(moe_bytes * (top_k / float(num_e))))
        self._has_ple = any(layer.ple is not None for layer in self.layers)
        self._rope_cache: Optional[Tuple[mx.array, mx.array, mx.Dtype]] = None

    def _get_rope_cos_sin(self, total_len: int, dtype: mx.Dtype) -> Tuple[mx.array, mx.array]:
        """Return cached ``(cos, sin)`` covering positions ``[0, total_len)`` (extends in 512-pos chunks)."""
        if self._rope_cache is not None:
            cos_c, sin_c, dt_c = self._rope_cache
            if dt_c == dtype and int(cos_c.shape[1]) >= total_len:
                return cos_c, sin_c
        alloc_len = max(512, ((total_len + 511) // 512) * 512)
        cos_c, sin_c = _compute_rope_cos_sin(0, alloc_len, self.inv_freq, dtype)
        mx.eval(cos_c, sin_c)
        self._rope_cache = (cos_c, sin_c, dtype)
        return cos_c, sin_c

    def make_cache(self, step: int = 256) -> Qwen4Cache:
        layer_caches: List[Any] = []
        ple_caches: Dict[int, PleLayerCache] = {}
        for i, layer in enumerate(self.layers):
            if layer.layer_type == "linear_attention":
                layer_caches.append(GdnLayerCache())
            else:
                layer_caches.append(AttnLayerCache(step=step))
            if layer.ple is not None:
                ple_caches[i] = PleLayerCache()
        return Qwen4Cache(layer_caches=layer_caches, ple_caches=ple_caches, seen_tokens=0)

    def __call__(
        self,
        tokens: mx.array,
        cache: Optional[Qwen4Cache] = None,
        *,
        token_ids_np: Optional[np.ndarray] = None,
        last_token_only: bool = False,
    ) -> mx.array:
        bsz, seq_len = int(tokens.shape[0]), int(tokens.shape[1])
        if token_ids_np is None and self._has_ple:
            token_ids_np = np.asarray(tokens, dtype=np.int64)

        start_pos = cache.seen_tokens if cache is not None else 0
        total_len = start_pos + seq_len

        embed = self.embed_tokens[tokens]  # [B, T, hidden_size]
        h = mx.tile(embed, (1, 1, self.hc_count))  # [B, T, hc_count * hidden_size]

        full_cos, full_sin = self._get_rope_cos_sin(total_len, embed.dtype)

        for i, layer in enumerate(self.layers):
            lcache = cache.layer_caches[i] if cache is not None else None
            pcache = cache.ple_caches.get(i) if cache is not None else None
            h = layer(
                h,
                input_ids_np=token_ids_np,
                full_cos=full_cos,
                full_sin=full_sin,
                layer_cache=lcache,
                ple_cache=pcache,
            )

        if cache is not None:
            cache.seen_tokens = total_len

        if last_token_only:
            h = h[:, -1:, :]
        h = self.hyper_connection_mixer(h)
        if self.lm_head is not None:
            return self.lm_head(h)
        return h @ self.embed_tokens.T


# ============================================================================
# Streaming & Turnkey Generation API
# ============================================================================


def stream_generate_qwen4(
    model: Qwen4Utq1Model,
    tokenizer: PqxTokenizer,
    prompt_ids: Sequence[int],
    *,
    max_new_tokens: int = 256,
    temperature: float = 0.0,
    top_p: float = 0.95,
    top_k: int = 20,
    stop_token_ids: Optional[Set[int]] = None,
) -> Iterator[Dict[str, Any]]:
    """Yield incremental token chunks plus final timing/UMA bandwidth summary."""
    if not prompt_ids:
        raise ValueError("Prompt tokenized to 0 tokens")
    if int(max_new_tokens) < 1:
        raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")

    eos_set = set(tokenizer.eos_token_ids)
    if stop_token_ids:
        eos_set |= set(stop_token_ids)

    cache = model.make_cache()
    prompt_np = np.asarray([list(prompt_ids)], dtype=np.int64)
    prompt_mx = mx.array(prompt_np.astype(np.int32), dtype=mx.int32)

    t0 = time.perf_counter()
    logits = model(prompt_mx, cache=cache, token_ids_np=prompt_np, last_token_only=True)
    next_tok_arr = sample_next_token(
        logits[:, -1, :], temperature=temperature, top_p=top_p, top_k=top_k
    )
    first_tok = int(next_tok_arr.item())
    t_prefill = time.perf_counter() - t0

    generated: List[int] = []
    emitted_text = ""
    finish_reason = "length"
    decode_steps = 0

    if first_tok in eos_set:
        finish_reason = "stop"
    else:
        generated.append(first_tok)
        delta, emitted_text = tokenizer.decode_stream_delta(generated, emitted_text, skip_special_tokens=False)
        yield {
            "event": "token",
            "token_id": first_tok,
            "delta": delta,
            "step": 0,
        }

    t_dec0 = time.perf_counter()
    cur_tok = first_tok
    if finish_reason != "stop" and int(max_new_tokens) > 1:
        for step_idx in range(1, int(max_new_tokens)):
            tok_np = np.array([[cur_tok]], dtype=np.int64)
            tok_mx = mx.array([[cur_tok]], dtype=mx.int32)
            step_logits = model(tok_mx, cache=cache, token_ids_np=tok_np, last_token_only=True)
            next_arr = sample_next_token(
                step_logits[:, -1, :], temperature=temperature, top_p=top_p, top_k=top_k
            )
            cur_tok = int(next_arr.item())
            decode_steps += 1
            if cur_tok in eos_set:
                finish_reason = "stop"
                break
            generated.append(cur_tok)
            delta, emitted_text = tokenizer.decode_stream_delta(
                generated, emitted_text, skip_special_tokens=False
            )
            yield {
                "event": "token",
                "token_id": cur_tok,
                "delta": delta,
                "step": step_idx,
            }
    t_decode = time.perf_counter() - t_dec0

    # Flush any pending partial UTF-8 sequence at end of stream.
    final_text = tokenizer.decode(generated, skip_special_tokens=False)
    if final_text.startswith(emitted_text) and len(final_text) > len(emitted_text):
        yield {
            "event": "token",
            "token_id": None,
            "delta": final_text[len(emitted_text) :],
            "step": len(generated),
        }

    prefill_tps = len(prompt_ids) / t_prefill if t_prefill > 0 else 0.0
    decode_tps: Optional[float] = (decode_steps / t_decode) if (decode_steps > 0 and t_decode > 0) else None
    eff_gbps: Optional[float] = (
        (model.active_decode_weight_bytes * decode_tps) / 1e9 if decode_tps is not None else None
    )

    yield {
        "event": "done",
        "finish_reason": finish_reason,
        "prompt_tokens": len(prompt_ids),
        "generated_tokens": len(generated),
        "decode_steps": decode_steps,
        "prefill_s": t_prefill,
        "prefill_tok_per_s": prefill_tps,
        "decode_s": t_decode,
        "decode_tok_per_s": decode_tps,
        "active_decode_weight_bytes": model.active_decode_weight_bytes,
        "total_text_weight_bytes": model.total_text_weight_bytes,
        "effective_uma_gbps": eff_gbps,
        "token_ids": generated,
        "text": final_text,
    }


def generate_qwen4(
    model_dir: str | Path,
    prompt: str = "Explain why unified memory on Apple Silicon is ideal for low-bit LLM quantization.",
    *,
    max_new_tokens: int = 128,
    temperature: float = 0.0,
    top_p: float = 0.95,
    top_k: int = 20,
    chat: bool = True,
    enable_thinking: Optional[bool] = False,
    reasoning_effort: Optional[str] = None,
    prefill_mode: str = "auto",
    ple_resident: bool = False,
) -> Dict[str, Any]:
    """One-call Qwen4-MoE text generation helper on Apple Silicon Metal/MLX."""
    t_load0 = time.perf_counter()
    model = Qwen4Utq1Model(model_dir, prefill_mode=prefill_mode, ple_resident=ple_resident)
    mx.eval(model.parameters())
    load_s = time.perf_counter() - t_load0

    tok = load_tokenizer(model_dir)
    if chat:
        prompt_ids = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
        )
    else:
        prompt_ids = tok.encode(prompt, allow_special=True)

    summary: Dict[str, Any] = {}
    for ev in stream_generate_qwen4(
        model,
        tok,
        prompt_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
    ):
        if ev["event"] == "done":
            summary = ev
    summary["model_dir"] = str(model_dir)
    summary["load_s"] = load_s
    return summary
