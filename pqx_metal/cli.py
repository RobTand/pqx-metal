# SPDX-License-Identifier: MIT
"""Turnkey CLI for inspecting, running, and serving PQX v1.0 checkpoints on Apple Silicon."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple

from .loader import (
    URTQ1_MARKER_SUFFIXES,
    URTQ1_QUANT_FORMATS,
    PqxCheckpoint,
    PqxValidationError,
)
from .ring import MUL1_CODEBOOK
from .tokenization import PqxTokenizer, load_tokenizer


def resolve_model_path(model_or_repo: str, *, revision: Optional[str] = None) -> Path:
    """Resolve a local directory path or download a Hugging Face repo snapshot."""
    p = Path(model_or_repo).expanduser()
    if p.is_dir():
        return p.resolve()
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise FileNotFoundError(
            f"Local model directory not found: '{model_or_repo}'. "
            "To download directly from Hugging Face, install huggingface_hub: "
            "pip install 'pqx-metal[mlx]'."
        ) from exc

    local_dir = snapshot_download(repo_id=model_or_repo, revision=revision)
    return Path(local_dir).resolve()


def inspect_checkpoint(model_dir: str | Path) -> Dict[str, Any]:
    """Validate and summarize any PQX v1.0 checkpoint (works on CPU-only hosts without MLX)."""
    ckpt = PqxCheckpoint(model_dir, verify_utq1_magic=True)
    cfg = ckpt.config
    qcfg = cfg.get("quantization_config") or {}
    model_type = str(cfg.get("model_type", "unknown"))

    urtq1_leaves = [
        leaf for leaf in ckpt.leaves.values() if leaf.quant_format in URTQ1_QUANT_FORMATS and leaf.k2 is not None
    ]
    rate_hist = Counter(int(leaf.k2) for leaf in urtq1_leaves if leaf.k2 is not None)
    act_hist = Counter(leaf.activation_format or "bf16" for leaf in urtq1_leaves)
    num_shards = len({t.shard_path for t in ckpt.tensors.values()})

    total_shard_bytes = sum(t.n_bytes for t in ckpt.tensors.values())
    moe_bytes = sum(
        t.n_bytes for k, t in ckpt.tensors.items() if ".mlp.experts." in k and not k.endswith(URTQ1_MARKER_SUFFIXES)
    )
    non_moe_bytes = sum(
        t.n_bytes
        for k, t in ckpt.tensors.items()
        if ".mlp.experts." not in k
        and not k.endswith(URTQ1_MARKER_SUFFIXES)
        and not k.startswith(("model.visual.", "visual.", "mtp."))
    )
    optional_bytes = sum(
        t.n_bytes for k, t in ckpt.tensors.items() if k.startswith(("model.visual.", "visual.", "mtp."))
    )

    info: Dict[str, Any] = {
        "model_dir": str(ckpt.model_dir),
        "model_type": model_type,
        "architectures": cfg.get("architectures", []),
        "compat_profile": qcfg.get("compat_profile"),
        "wire_format": ckpt.wire_format,
        "codebook": qcfg.get("codebook"),
        "bits": qcfg.get("bits"),
        "must_understand": list(qcfg.get("must_understand", [])),
        "num_shards": num_shards,
        "num_tensors": len(ckpt.tensors),
        "num_urtq1_leaves": len(urtq1_leaves),
        "num_utq1_leaves": len(urtq1_leaves),
        "rate_histogram_bpw": {f"{k2 / 2.0:.1f}": int(cnt) for k2, cnt in sorted(rate_hist.items())},
        "activation_format_histogram": dict(sorted(act_hist.items())),
        "total_tensor_bytes": int(total_shard_bytes),
        "text_non_moe_bytes": int(non_moe_bytes),
        "text_moe_bytes": int(moe_bytes),
        "optional_vision_mtp_bytes": int(optional_bytes),
        "ple_sidecar": None,
    }
    if ckpt.ple_sidecar is not None:
        ple = ckpt.ple_sidecar
        info["ple_sidecar"] = {
            "path": str(ple.path),
            "file_bytes": int(ple.path.stat().st_size),
            "codebook": MUL1_CODEBOOK,
            "k": int(ple.k),
            "rows": int(ple.rows),
            "row_dim": int(ple.row_dim),
            "num_heads": int(ple.num_heads),
            "num_shards": len(ple.shard_names),
            "contiguous_shards": bool(ple.contiguous_shards),
        }
    return info


def load_mlx_model(
    model_dir: str | Path,
    *,
    prefill_mode: str = "auto",
    ple_resident: bool = False,
) -> Tuple[Any, PqxTokenizer, float]:
    """Auto-detect model architecture and load into Apple Silicon MLX."""
    import mlx.core as mx

    model_dir = Path(model_dir)
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        raise PqxValidationError(f"Missing config.json in {model_dir}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    model_type = str(cfg.get("model_type", ""))

    t0 = time.perf_counter()
    if model_type in ("qwen4_moe", "qwen4_moe_text"):
        from .qwen4_mlx import Qwen4Utq1Model

        model: Any = Qwen4Utq1Model(model_dir, prefill_mode=prefill_mode, ple_resident=ple_resident)
    elif model_type == "qwen3":
        from .qwen3_mlx import Qwen3Utq1Model

        model = Qwen3Utq1Model(model_dir, prefill_mode=prefill_mode)
    else:
        raise PqxValidationError(
            f"Unsupported model_type={model_type!r}. Supported Apple Silicon MLX architectures: "
            "'qwen4_moe', 'qwen4_moe_text', 'qwen3'."
        )
    mx.eval(model.parameters())
    load_s = time.perf_counter() - t0
    tokenizer = load_tokenizer(model_dir)
    return model, tokenizer, load_s


def stream_generate_any(
    model: Any,
    tokenizer: PqxTokenizer,
    prompt_ids: Sequence[int],
    *,
    max_new_tokens: int = 256,
    temperature: float = 0.0,
    top_p: float = 0.95,
    top_k: int = 20,
    stop_token_ids: Optional[Set[int]] = None,
) -> Iterator[Dict[str, Any]]:
    """Architecture-agnostic streaming generator for Qwen4Utq1Model and Qwen3Utq1Model."""
    from .qwen4_mlx import Qwen4Utq1Model, sample_next_token, stream_generate_qwen4

    if isinstance(model, Qwen4Utq1Model):
        yield from stream_generate_qwen4(
            model,
            tokenizer,
            prompt_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            stop_token_ids=stop_token_ids,
        )
        return

    import mlx.core as mx

    if not prompt_ids:
        raise ValueError("Prompt tokenized to 0 tokens")
    if int(max_new_tokens) < 1:
        raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")

    eos_set = set(tokenizer.eos_token_ids)
    if stop_token_ids:
        eos_set |= set(stop_token_ids)

    cache = model.make_cache()
    inp = mx.array([list(prompt_ids)], dtype=mx.int32)
    t0 = time.perf_counter()
    logits = model(inp, cache=cache)
    first_tok = int(
        sample_next_token(logits[:, -1, :], temperature=temperature, top_p=top_p, top_k=top_k).item()
    )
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
        yield {"event": "token", "token_id": first_tok, "delta": delta, "step": 0}

    t_dec0 = time.perf_counter()
    cur_tok = first_tok
    if finish_reason != "stop" and int(max_new_tokens) > 1:
        for step_idx in range(1, int(max_new_tokens)):
            step_logits = model(mx.array([[cur_tok]], dtype=mx.int32), cache=cache)
            cur_tok = int(
                sample_next_token(
                    step_logits[:, -1, :], temperature=temperature, top_p=top_p, top_k=top_k
                ).item()
            )
            decode_steps += 1
            if cur_tok in eos_set:
                finish_reason = "stop"
                break
            generated.append(cur_tok)
            delta, emitted_text = tokenizer.decode_stream_delta(
                generated, emitted_text, skip_special_tokens=False
            )
            yield {"event": "token", "token_id": cur_tok, "delta": delta, "step": step_idx}
    t_decode = time.perf_counter() - t_dec0

    final_text = tokenizer.decode(generated, skip_special_tokens=False)
    if final_text.startswith(emitted_text) and len(final_text) > len(emitted_text):
        yield {"event": "token", "token_id": None, "delta": final_text[len(emitted_text) :], "step": len(generated)}

    prefill_tps = len(prompt_ids) / t_prefill if t_prefill > 0 else 0.0
    decode_tps: Optional[float] = (decode_steps / t_decode) if (decode_steps > 0 and t_decode > 0) else None
    weight_bytes = int(getattr(model, "decode_weight_bytes", 0))
    eff_gbps: Optional[float] = (weight_bytes * decode_tps) / 1e9 if (decode_tps and weight_bytes) else None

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
        "active_decode_weight_bytes": weight_bytes,
        "effective_uma_gbps": eff_gbps,
        "token_ids": generated,
        "text": final_text,
    }


def _cmd_inspect(args: argparse.Namespace) -> int:
    model_dir = resolve_model_path(args.model, revision=args.revision)
    info = inspect_checkpoint(model_dir)
    if args.json:
        print(json.dumps(info, indent=2))
        return 0

    print(f"Checkpoint : {info['model_dir']}")
    print(f"Model type : {info['model_type']} ({', '.join(info['architectures']) or 'n/a'})")
    bits = info["bits"]
    bits_s = f"{bits:.3f} bpp" if isinstance(bits, (int, float)) else "n/a"
    print(f"Format     : {info['compat_profile']} / {info['codebook']} ({bits_s})")
    wire_tag = str(info.get("wire_format") or "urtq1").upper()
    print(f"Leaves     : {info['num_urtq1_leaves']:,} {wire_tag} leaves across {info['num_shards']} shard(s)")
    print(f"Rates (bpw): {info['rate_histogram_bpw']}")
    print(f"Prefill act: {info['activation_format_histogram']}")
    print(
        f"Text body  : {(info['text_non_moe_bytes'] + info['text_moe_bytes']) / 1e9:.2f} GB "
        f"(dense {info['text_non_moe_bytes'] / 1e9:.2f} GB, MoE {info['text_moe_bytes'] / 1e9:.2f} GB)"
    )
    if info["optional_vision_mtp_bytes"] > 0:
        print(f"Optional   : {info['optional_vision_mtp_bytes'] / 1e9:.2f} GB (vision/MTP — skipped in text mode)")
    ple = info["ple_sidecar"]
    if ple is not None:
        print(
            f"PLE sidecar: K={ple['k']} ({ple['codebook']}), {ple['rows']:,} rows x {ple['row_dim']}, "
            f"{ple['file_bytes'] / 1e9:.2f} GB, contiguous={ple['contiguous_shards']}"
        )
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    import mlx.core as mx

    model_dir = resolve_model_path(args.model, revision=args.revision)
    model, tok, load_s = load_mlx_model(
        model_dir,
        prefill_mode=args.prefill_mode,
        ple_resident=args.ple_resident,
    )

    if args.no_chat:
        prompt_ids = tok.encode(args.prompt, allow_special=True)
    else:
        messages: List[Dict[str, str]] = []
        if args.system:
            messages.append({"role": "system", "content": args.system})
        messages.append({"role": "user", "content": args.prompt})
        enable_thinking: Optional[bool]
        if args.no_think:
            enable_thinking = False
        elif args.think:
            enable_thinking = True
        else:
            enable_thinking = None
        prompt_ids = tok.apply_chat_template(
            messages,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
            reasoning_effort=args.reasoning_effort,
            trust_remote_code=args.trust_remote_code,
        )

    summary: Dict[str, Any] = {}
    for ev in stream_generate_any(
        model,
        tok,
        prompt_ids,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
    ):
        if ev["event"] == "token":
            if not args.json and ev["delta"]:
                sys.stdout.write(ev["delta"])
                sys.stdout.flush()
        elif ev["event"] == "done":
            summary = ev

    peak_gb = None
    if hasattr(mx, "get_peak_memory"):
        peak_gb = float(mx.get_peak_memory()) / 1e9
    summary["model_dir"] = str(model_dir)
    summary["load_s"] = load_s
    summary["peak_memory_gb"] = peak_gb

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        sys.stdout.write("\n")
        dec_tps = summary.get("decode_tok_per_s")
        dec_s = f"{dec_tps:.2f} tok/s" if dec_tps is not None else "n/a"
        gbps = summary.get("effective_uma_gbps")
        gbps_s = f", {gbps:.1f} GB/s active UMA" if gbps is not None else ""
        peak_s = f", peak MLX {peak_gb:.2f} GB" if peak_gb is not None else ""
        sys.stderr.write(
            f"[pqx-metal] load={load_s:.2f}s | "
            f"prefill={summary['prompt_tokens']} tok @ {summary['prefill_tok_per_s']:.1f} tok/s "
            f"({summary['prefill_s']*1000:.1f} ms) | "
            f"decode={summary['generated_tokens']} tok @ {dec_s}{gbps_s}{peak_s}\n"
        )
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    from .server import serve_openai

    model_dir = resolve_model_path(args.model, revision=args.revision)
    serve_openai(
        model_dir,
        host=args.host,
        port=args.port,
        served_model_name=args.served_model_name or args.model,
        prefill_mode=args.prefill_mode,
        ple_resident=args.ple_resident,
        trust_remote_code=args.trust_remote_code,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pqx-metal",
        description="Native Apple Silicon Metal/MLX runner for PQX v1.0 (URTQ) checkpoints.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ins = sub.add_parser("inspect", help="Validate and inspect a local or Hugging Face PQX checkpoint.")
    p_ins.add_argument("model", help="Local checkpoint directory or Hugging Face repo id.")
    p_ins.add_argument("--revision", default=None, help="Hugging Face branch/tag/commit revision.")
    p_ins.add_argument("--json", action="store_true", help="Emit JSON summary.")
    p_ins.set_defaults(func=_cmd_inspect)

    p_run = sub.add_parser("run", help="Run interactive single-prompt text generation on Apple Silicon MLX.")
    p_run.add_argument("model", help="Local checkpoint directory or Hugging Face repo id.")
    p_run.add_argument("--revision", default=None, help="Hugging Face branch/tag/commit revision.")
    p_run.add_argument(
        "-p",
        "--prompt",
        default="Explain in three concise sentences why unified memory helps low-bit LLM quantization.",
        help="Prompt text.",
    )
    p_run.add_argument("--system", default=None, help="Optional system message for chat mode.")
    p_run.add_argument("--no-chat", action="store_true", help="Send raw prompt without chat template.")
    p_run.add_argument("--think", action="store_true", help="Enable model reasoning/thinking mode.")
    p_run.add_argument("--no-think", action="store_true", help="Disable reasoning/thinking mode.")
    p_run.add_argument(
        "--reasoning-effort",
        choices=["off", "low", "high", "xhigh"],
        default=None,
        help="Optional Qwen4 reasoning effort level.",
    )
    p_run.add_argument("--max-tokens", type=int, default=256, help="Maximum new tokens to generate.")
    p_run.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0 = greedy).")
    p_run.add_argument("--top-p", type=float, default=0.95, help="Nucleus sampling top-p.")
    p_run.add_argument("--top-k", type=int, default=20, help="Top-k sampling cutoff (0 = disabled).")
    p_run.add_argument(
        "--prefill-mode",
        choices=["auto", "mpp", "mma", "dequant_matmul"],
        default="auto",
        help="UTQ1 prefill kernel mode.",
    )
    p_run.add_argument(
        "--ple-resident",
        action="store_true",
        help="Load the PLE n-gram sidecar table into UMA RAM instead of memory-mapping it.",
    )
    p_run.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Allow loading checkpoint-local encoding_qwen4.py for chat rendering.",
    )
    p_run.add_argument("--json", action="store_true", help="Emit JSON output instead of streaming.")
    p_run.set_defaults(func=_cmd_run)

    p_srv = sub.add_parser("serve", help="Start an OpenAI-compatible HTTP API server on Apple Silicon MLX.")
    p_srv.add_argument("model", help="Local checkpoint directory or Hugging Face repo id.")
    p_srv.add_argument("--revision", default=None, help="Hugging Face branch/tag/commit revision.")
    p_srv.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    p_srv.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000).")
    p_srv.add_argument("--served-model-name", default=None, help="Model id reported by /v1/models.")
    p_srv.add_argument(
        "--prefill-mode",
        choices=["auto", "mpp", "mma", "dequant_matmul"],
        default="auto",
        help="UTQ1 prefill kernel mode.",
    )
    p_srv.add_argument(
        "--ple-resident",
        action="store_true",
        help="Load the PLE n-gram sidecar table into UMA RAM instead of memory-mapping it.",
    )
    p_srv.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Allow loading checkpoint-local encoding_qwen4.py for chat rendering.",
    )
    p_srv.set_defaults(func=_cmd_serve)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
