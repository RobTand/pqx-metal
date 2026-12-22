# SPDX-License-Identifier: MIT
"""Live Qwen3-4B-4bit-UTQ1 runner on Apple Silicon MLX (mixed UTQ1 + BF16/FP16 passthrough).

Loads real PQX v1.0 checkpoints (e.g. qwen3-4b-4bit-utq1) directly from .safetensors,
enforces strict architecture/tie_word_embeddings/complete-consumption contracts,
executes greedy generation with a pre-allocated slice-updating KV-cache, and reports
prefill tok/s, decode tok/s, and effective Apple Silicon Unified Memory bandwidth (GB/s).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import mlx.core as mx
import mlx.nn as nn

from .loader import PqxCheckpoint, PqxValidationError


class KVCache:
    """Chunk-allocated KV cache avoiding per-step O(T^2) concatenation copies."""

    def __init__(self, step: int = 256) -> None:
        self.step = int(step)
        self.keys: Optional[mx.array] = None
        self.values: Optional[mx.array] = None
        self.offset: int = 0

    def update_and_fetch(self, k: mx.array, v: mx.array) -> Tuple[mx.array, mx.array]:
        prev = self.offset
        n_new = int(k.shape[2])
        if self.keys is None or (prev + n_new) > int(self.keys.shape[2]):
            b, n_kv_heads, _, head_dim = k.shape
            n_steps = (self.step + n_new - 1) // self.step
            alloc = n_steps * self.step
            k_ext = mx.zeros((b, n_kv_heads, alloc, head_dim), dtype=k.dtype)
            v_ext = mx.zeros((b, n_kv_heads, alloc, head_dim), dtype=v.dtype)
            if self.keys is not None:
                if prev % self.step != 0:
                    self.keys = self.keys[:, :, :prev, :]
                    self.values = self.values[:, :, :prev, :]
                self.keys = mx.concatenate([self.keys, k_ext], axis=2)
                self.values = mx.concatenate([self.values, v_ext], axis=2)
            else:
                self.keys = k_ext
                self.values = v_ext
        self.offset = prev + n_new
        self.keys[:, :, prev : self.offset, :] = k
        self.values[:, :, prev : self.offset, :] = v
        return self.keys[:, :, : self.offset, :], self.values[:, :, : self.offset, :]


class PassthroughLinear(nn.Module):
    """Dense FP16/BF16 passthrough linear layer for mixed checkpoints."""

    def __init__(self, weight, bias=None) -> None:
        super().__init__()
        self.weight = weight
        self.bias = bias

    def __call__(self, x):
        y = x @ self.weight.T
        return y + self.bias if self.bias is not None else y


class RMSNorm(nn.Module):
    def __init__(self, weight, eps: float = 1e-6):
        super().__init__()
        self.weight = weight
        self.eps = eps

    def __call__(self, x):
        return mx.fast.rms_norm(x, self.weight, self.eps)


def _consume_tensor_mlx(ckpt: PqxCheckpoint, key: str, consumed: Set[str]):
    if key not in ckpt.tensors:
        raise PqxValidationError(f"Missing required Qwen3 tensor: {key!r}")
    consumed.add(key)
    return ckpt.load_tensor_mlx(key)


def _consume_linear_mlx(ckpt: PqxCheckpoint, leaf_name: str, prefill_mode: str, consumed: Set[str]):
    if leaf_name not in ckpt.leaves:
        raise PqxValidationError(f"Missing required Qwen3 linear leaf: {leaf_name!r}")
    lf = ckpt.leaves[leaf_name]
    if lf.quant_format == "utq1":
        for sfx in (".ext.trellis", ".utq1", ".su", ".sv"):
            consumed.add(lf.tensors[sfx].key)
        if ".bias" in lf.tensors:
            consumed.add(lf.tensors[".bias"].key)
        return ckpt.load_utq1_linear_mlx(leaf_name, prefill_mode=prefill_mode)
    if ".weight" not in lf.tensors:
        raise PqxValidationError(f"Passthrough linear leaf {leaf_name!r} missing .weight tensor")
    w_key = lf.tensors[".weight"].key
    consumed.add(w_key)
    w = ckpt.load_tensor_mlx(w_key)
    b = None
    if ".bias" in lf.tensors:
        b_key = lf.tensors[".bias"].key
        consumed.add(b_key)
        b = ckpt.load_tensor_mlx(b_key)
    return PassthroughLinear(w, b)


def _validate_qwen3_config(cfg: dict) -> bool:
    """Validate Qwen3ForCausalLM config fields; returns effective tie_word_embeddings boolean."""
    model_type = cfg.get("model_type")
    if model_type != "qwen3":
        raise PqxValidationError(f"Unsupported model_type={model_type!r}; Qwen3Utq1Model requires 'qwen3'")
    archs = cfg.get("architectures")
    if archs is not None:
        if not isinstance(archs, list) or "Qwen3ForCausalLM" not in archs:
            raise PqxValidationError(f"Unsupported architectures={archs!r}; expected Qwen3ForCausalLM")
    if cfg.get("rope_scaling") is not None:
        raise PqxValidationError(f"Unsupported rope_scaling={cfg.get('rope_scaling')!r} in Qwen3Utq1Model")
    if cfg.get("use_sliding_window") is True or cfg.get("sliding_window") is not None:
        raise PqxValidationError(
            f"Unsupported sliding_window config (use_sliding_window={cfg.get('use_sliding_window')!r}, "
            f"sliding_window={cfg.get('sliding_window')!r})"
        )
    hidden_act = cfg.get("hidden_act", "silu")
    if hidden_act != "silu":
        raise PqxValidationError(f"Unsupported hidden_act={hidden_act!r}; expected 'silu'")

    root_tie = cfg.get("tie_word_embeddings")
    has_text_cfg = "text_config" in cfg and cfg["text_config"] is not None
    text_cfg = cfg.get("text_config")
    if has_text_cfg and not isinstance(text_cfg, dict):
        raise PqxValidationError("config.json text_config must be a JSON object when present")
    text_tie = text_cfg.get("tie_word_embeddings") if isinstance(text_cfg, dict) else None
    if root_tie is not None and not isinstance(root_tie, bool):
        raise PqxValidationError(f"config.json tie_word_embeddings must be bool, got {root_tie!r}")
    if text_tie is not None and not isinstance(text_tie, bool):
        raise PqxValidationError(f"text_config.tie_word_embeddings must be bool, got {text_tie!r}")
    if has_text_cfg:
        if root_tie is False and text_tie is False:
            return False
        if root_tie is False or text_tie is False:
            raise PqxValidationError(
                f"Incomplete/contradictory tie_word_embeddings: root={root_tie!r}, text_config={text_tie!r} "
                "(untied head requires explicit false in both root and text_config)"
            )
        return True
    return root_tie is not False


class Qwen3Attention(nn.Module):
    def __init__(
        self,
        ckpt: PqxCheckpoint,
        layer_idx: int,
        cfg: dict,
        prefill_mode: str,
        consumed: Set[str],
    ):
        super().__init__()
        pfx = f"model.layers.{layer_idx}.self_attn"
        self.n_heads = int(cfg["num_attention_heads"])
        self.n_kv_heads = int(cfg["num_key_value_heads"])
        self.head_dim = int(cfg.get("head_dim", cfg["hidden_size"] // self.n_heads))
        self.scale = self.head_dim ** -0.5
        eps = float(cfg.get("rms_norm_eps", 1e-6))
        rope_theta = float(cfg.get("rope_theta", 1_000_000.0))

        self.q_proj = _consume_linear_mlx(ckpt, f"{pfx}.q_proj", prefill_mode, consumed)
        self.k_proj = _consume_linear_mlx(ckpt, f"{pfx}.k_proj", prefill_mode, consumed)
        self.v_proj = _consume_linear_mlx(ckpt, f"{pfx}.v_proj", prefill_mode, consumed)
        self.o_proj = _consume_linear_mlx(ckpt, f"{pfx}.o_proj", prefill_mode, consumed)
        self.q_norm = RMSNorm(_consume_tensor_mlx(ckpt, f"{pfx}.q_norm.weight", consumed), eps=eps)
        self.k_norm = RMSNorm(_consume_tensor_mlx(ckpt, f"{pfx}.k_norm.weight", consumed), eps=eps)
        self.rope = nn.RoPE(self.head_dim, traditional=False, base=rope_theta)

    def __call__(self, x, mask=None, cache: Optional[KVCache] = None):
        b, l, _ = x.shape
        q = self.q_proj(x).reshape(b, l, self.n_heads, self.head_dim)
        k = self.k_proj(x).reshape(b, l, self.n_kv_heads, self.head_dim)
        v = self.v_proj(x).reshape(b, l, self.n_kv_heads, self.head_dim)

        q = self.q_norm(q).transpose(0, 2, 1, 3)
        k = self.k_norm(k).transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)

        offset = cache.offset if cache is not None else 0
        q = self.rope(q, offset=offset)
        k = self.rope(k, offset=offset)

        if cache is not None:
            k, v = cache.update_and_fetch(k, v)

        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        out = out.transpose(0, 2, 1, 3).reshape(b, l, self.n_heads * self.head_dim)
        return self.o_proj(out)


class Qwen3MLP(nn.Module):
    def __init__(self, ckpt: PqxCheckpoint, layer_idx: int, prefill_mode: str, consumed: Set[str]):
        super().__init__()
        pfx = f"model.layers.{layer_idx}.mlp"
        self.gate_proj = _consume_linear_mlx(ckpt, f"{pfx}.gate_proj", prefill_mode, consumed)
        self.up_proj = _consume_linear_mlx(ckpt, f"{pfx}.up_proj", prefill_mode, consumed)
        self.down_proj = _consume_linear_mlx(ckpt, f"{pfx}.down_proj", prefill_mode, consumed)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen3Layer(nn.Module):
    def __init__(
        self,
        ckpt: PqxCheckpoint,
        layer_idx: int,
        cfg: dict,
        prefill_mode: str,
        consumed: Set[str],
    ):
        super().__init__()
        eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.input_layernorm = RMSNorm(
            _consume_tensor_mlx(ckpt, f"model.layers.{layer_idx}.input_layernorm.weight", consumed), eps=eps
        )
        self.self_attn = Qwen3Attention(ckpt, layer_idx, cfg, prefill_mode, consumed)
        self.post_attention_layernorm = RMSNorm(
            _consume_tensor_mlx(ckpt, f"model.layers.{layer_idx}.post_attention_layernorm.weight", consumed), eps=eps
        )
        self.mlp = Qwen3MLP(ckpt, layer_idx, prefill_mode, consumed)

    def __call__(self, x, mask=None, cache: Optional[KVCache] = None):
        h = self.self_attn(self.input_layernorm(x), mask=mask, cache=cache)
        x = x + h
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class Qwen3Utq1Model(nn.Module):
    """Minimal self-contained Qwen3ForCausalLM running UTQ1 projections natively on Apple Silicon Metal."""

    def __init__(self, model_dir: str | Path, *, prefill_mode: str = "auto"):
        super().__init__()
        self.ckpt = PqxCheckpoint(model_dir)
        self.cfg = self.ckpt.config
        self.tie_word_embeddings = _validate_qwen3_config(self.cfg)

        consumed: Set[str] = set()
        self.embed_tokens = _consume_tensor_mlx(self.ckpt, "model.embed_tokens.weight", consumed)
        num_layers = int(self.cfg["num_hidden_layers"])
        self.layers = [
            Qwen3Layer(self.ckpt, i, self.cfg, prefill_mode, consumed) for i in range(num_layers)
        ]
        self.norm = RMSNorm(
            _consume_tensor_mlx(self.ckpt, "model.norm.weight", consumed),
            eps=float(self.cfg.get("rms_norm_eps", 1e-6)),
        )

        has_lm_head = "lm_head" in self.ckpt.leaves
        if not self.tie_word_embeddings:
            if not has_lm_head:
                raise PqxValidationError(
                    "tie_word_embeddings=False requires an explicit 'lm_head' leaf in the checkpoint"
                )
            self.lm_head = _consume_linear_mlx(self.ckpt, "lm_head", prefill_mode, consumed)
        else:
            if has_lm_head:
                raise PqxValidationError(
                    "tie_word_embeddings=True contradicts presence of a separate 'lm_head' leaf in checkpoint"
                )
            self.lm_head = None

        unconsumed = sorted(set(self.ckpt.tensors.keys()) - consumed)
        if unconsumed:
            raise PqxValidationError(
                f"Fail-closed: {len(unconsumed)} physical checkpoint tensor(s) not consumed by Qwen3Utq1Model: "
                f"{unconsumed[:5]}"
            )

        # Total resident model bytes read per single-token decode step (weights + scales + norms + head)
        self.decode_weight_bytes = sum(
            t.n_bytes for t in self.ckpt.tensors.values() if not t.key.endswith(".utq1")
        )

    def make_cache(self, step: int = 256) -> List[KVCache]:
        return [KVCache(step=step) for _ in self.layers]

    def __call__(self, tokens, cache: Optional[List[KVCache]] = None):
        h = self.embed_tokens[tokens]
        seq_len = int(tokens.shape[1])
        mask = "causal" if seq_len > 1 else None
        for i, layer in enumerate(self.layers):
            layer_cache = cache[i] if cache is not None else None
            h = layer(h, mask=mask, cache=layer_cache)
        h = self.norm(h)
        if self.lm_head is not None:
            logits = self.lm_head(h)
        else:
            logits = h @ self.embed_tokens.T
        return logits


def generate_greedy(
    model_dir: str | Path,
    prompt: str = "Explain why unified memory on Apple Silicon is ideal for low-bit LLM quantization:",
    max_new_tokens: int = 64,
    prefill_mode: str = "auto",
) -> dict:
    from tokenizers import Tokenizer

    if int(max_new_tokens) < 1:
        raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")

    model_dir = Path(model_dir)
    t_load0 = time.perf_counter()
    model = Qwen3Utq1Model(model_dir, prefill_mode=prefill_mode)
    mx.eval(model.parameters())
    load_s = time.perf_counter() - t_load0

    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    if not hasattr(tok, "encode") and hasattr(tok, "compile"):
        tok = tok.compile()
    prompt_ids = tok.encode(prompt).ids
    if not prompt_ids:
        raise ValueError("Prompt tokenized to 0 tokens")
    eos_id = model.cfg.get("eos_token_id")
    eos_set = set(eos_id) if isinstance(eos_id, list) else ({int(eos_id)} if eos_id is not None else set())

    cache = model.make_cache()

    # Prefill
    inp = mx.array([prompt_ids], dtype=mx.int32)
    t0 = time.perf_counter()
    logits = model(inp, cache=cache)
    next_tok = int(mx.argmax(logits[:, -1, :], axis=-1).item())
    t_prefill = time.perf_counter() - t0

    generated: List[int] = [next_tok]
    decode_steps = 0
    t_dec0 = time.perf_counter()
    remaining = int(max_new_tokens) - 1
    if remaining > 0 and next_tok not in eos_set:
        # 1-token asynchronous lookahead overlaps CPU Metal graph build with GPU execution
        pending = mx.argmax(
            model(mx.array([[next_tok]], dtype=mx.int32), cache=cache)[:, -1, :],
            axis=-1,
        )
        mx.async_eval(pending)
        for step_idx in range(remaining):
            cur = pending
            if step_idx + 1 < remaining:
                next_pending = mx.argmax(
                    model(cur.astype(mx.int32).reshape(1, 1), cache=cache)[:, -1, :],
                    axis=-1,
                )
                mx.async_eval(next_pending)
            else:
                next_pending = None
            tok_id = int(cur.item())
            generated.append(tok_id)
            decode_steps += 1
            if tok_id in eos_set:
                if next_pending is not None:
                    mx.eval(next_pending)
                break
            pending = next_pending
    t_decode = time.perf_counter() - t_dec0

    prefill_tps = len(prompt_ids) / t_prefill if t_prefill > 0 else 0.0
    decode_tps: Optional[float] = (decode_steps / t_decode) if (decode_steps > 0 and t_decode > 0) else None
    eff_gbps: Optional[float] = (
        (model.decode_weight_bytes * decode_tps) / 1e9 if decode_tps is not None else None
    )

    return {
        "model_dir": str(model_dir),
        "load_s": load_s,
        "prompt_tokens": len(prompt_ids),
        "generated_tokens": len(generated),
        "decode_steps": decode_steps,
        "prefill_s": t_prefill,
        "prefill_tok_per_s": prefill_tps,
        "decode_s": t_decode,
        "decode_tok_per_s": decode_tps,
        "effective_uma_gbps": eff_gbps,
        "text": tok.decode(generated),
    }
