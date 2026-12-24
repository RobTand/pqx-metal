# SPDX-License-Identifier: MIT
"""Zero-transformers tokenizers for PQX v1.0 models (Qwen4 tiktoken + HF tokenizer.json)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

QWEN4_PAT_STR = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

QWEN4_RESERVED_SPECIAL_SLOTS = 276

_THINKING_MAPPING: Dict[Tuple[Optional[bool], Optional[str]], Optional[str]] = {
    (None, None): "high",
    (None, "off"): "off",
    (None, "low"): "low",
    (None, "high"): "high",
    (None, "xhigh"): "xhigh",
    (False, None): "off",
    (False, "off"): "off",
    (False, "low"): None,
    (False, "high"): None,
    (False, "xhigh"): None,
    (True, None): "high",
    (True, "off"): None,
    (True, "low"): "low",
    (True, "high"): "high",
    (True, "xhigh"): "xhigh",
}


def _collect_eos_ids(model_dir: Path, token_to_id: Optional[Dict[str, int]] = None) -> Set[int]:
    eos_ids: Set[int] = set()

    def _add(val: Any) -> None:
        if isinstance(val, int):
            eos_ids.add(int(val))
        elif isinstance(val, list):
            for x in val:
                if isinstance(x, int):
                    eos_ids.add(int(x))
        elif isinstance(val, str) and token_to_id and val in token_to_id:
            eos_ids.add(int(token_to_id[val]))

    gen_cfg_path = model_dir / "generation_config.json"
    if gen_cfg_path.is_file():
        gen_cfg = json.loads(gen_cfg_path.read_text(encoding="utf-8"))
        _add(gen_cfg.get("eos_token_id"))

    cfg_path = model_dir / "config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        _add(cfg.get("eos_token_id"))
        if isinstance(cfg.get("text_config"), dict):
            _add(cfg["text_config"].get("eos_token_id"))

    tok_cfg_path = model_dir / "tokenizer_config.json"
    if tok_cfg_path.is_file():
        tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
        eos_tok = tok_cfg.get("eos_token")
        if isinstance(eos_tok, dict):
            eos_tok = eos_tok.get("content")
        _add(eos_tok)

    return eos_ids


class PqxTokenizer:
    """Common lightweight tokenizer interface for CLI, server, and MLX runners."""

    vocab_size: int
    eos_token_ids: Set[int]
    special_token_ids: Set[int]

    def encode(self, text: str, *, allow_special: bool = True) -> List[int]:
        raise NotImplementedError

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> List[int]:
        return self.encode(text, allow_special=allow_special)

    def decode(
        self,
        token_ids: Union[int, Sequence[int]],
        *,
        skip_special_tokens: bool = False,
    ) -> str:
        raise NotImplementedError

    def apply_chat_template(
        self,
        messages: Sequence[Dict[str, Any]],
        *,
        add_generation_prompt: bool = True,
        enable_thinking: Optional[bool] = None,
        reasoning_effort: Optional[str] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        trust_remote_code: bool = False,
    ) -> List[int]:
        raise NotImplementedError

    def decode_stream_delta(
        self,
        all_ids: Sequence[int],
        prev_text: str,
        *,
        skip_special_tokens: bool = False,
    ) -> Tuple[str, str]:
        """Decode incremental delta without splitting multi-byte UTF-8 characters."""
        full = self.decode(all_ids, skip_special_tokens=skip_special_tokens)
        if full.endswith("\ufffd"):
            return "", prev_text
        if full.startswith(prev_text):
            return full[len(prev_text) :], full
        return full, full


def _normalize_message_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "".join(parts)
    return str(content)


class Qwen4TiktokenTokenizer(PqxTokenizer):
    """Zero-transformers Qwen4 tokenizer backed directly by tiktoken.model."""

    def __init__(self, model_dir: str | Path):
        try:
            import tiktoken
            from tiktoken.load import load_tiktoken_bpe
        except ImportError as exc:
            raise ImportError(
                "Qwen4 tiktoken checkpoints require 'tiktoken'. "
                "Install with: pip install 'pqx-metal[mlx]' (or pip install tiktoken)."
            ) from exc

        self.model_dir = Path(model_dir)
        vocab_file = self.model_dir / "tiktoken.model"
        if not vocab_file.is_file():
            raise FileNotFoundError(f"Missing Qwen4 tiktoken.model in {self.model_dir}")

        tok_cfg: Dict[str, Any] = {}
        tok_cfg_path = self.model_dir / "tokenizer_config.json"
        if tok_cfg_path.is_file():
            tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))

        known_specials: Dict[int, str] = {}
        special_flags: Set[int] = set()
        for tid_str, spec in (tok_cfg.get("added_tokens_decoder") or {}).items():
            tid = int(tid_str)
            if isinstance(spec, dict):
                known_specials[tid] = str(spec["content"])
                if spec.get("special", False):
                    special_flags.add(tid)
            else:
                known_specials[tid] = str(spec)
                special_flags.add(tid)

        mergeable_ranks = load_tiktoken_bpe(str(vocab_file))
        first_special = len(mergeable_ranks)
        # Support custom vocab sizes in synthetic tests while matching Qwen4's 276 reserved slots.
        n_reserved = QWEN4_RESERVED_SPECIAL_SLOTS
        if known_specials:
            max_known = max(known_specials.keys())
            if max_known >= first_special + n_reserved:
                n_reserved = (max_known - first_special) + 1
        final_vocab_size = first_special + n_reserved

        self.special_tokens: Dict[str, int] = {
            known_specials.get(tid, f"<|reserved_token_{tid}|>"): tid
            for tid in range(first_special, final_vocab_size)
        }
        pat_str = str(tok_cfg.get("pretokenize_regex") or QWEN4_PAT_STR)
        self._enc = tiktoken.Encoding(
            name=vocab_file.name,
            pat_str=pat_str,
            mergeable_ranks=mergeable_ranks,
            special_tokens=self.special_tokens,
        )
        self.vocab_size = int(self._enc.n_vocab)
        self.special_token_ids = special_flags | set(range(first_special, final_vocab_size))
        self.eos_token_ids = _collect_eos_ids(self.model_dir, self.special_tokens)
        if not self.eos_token_ids:
            for name in ("<|im_end|>", "<|endoftext|>"):
                if name in self.special_tokens:
                    self.eos_token_ids.add(self.special_tokens[name])
        self._chat_encoder_cls: Optional[Any] = None

    def encode(self, text: str, *, allow_special: bool = True) -> List[int]:
        if allow_special:
            return self._enc.encode(text, allowed_special="all")
        return self._enc.encode(text, disallowed_special=())

    def decode(
        self,
        token_ids: Union[int, Sequence[int]],
        *,
        skip_special_tokens: bool = False,
    ) -> str:
        ids = [int(token_ids)] if isinstance(token_ids, int) else [int(x) for x in token_ids]
        if skip_special_tokens:
            ids = [t for t in ids if t not in self.special_token_ids]
        if not ids:
            return ""
        return self._enc.decode(ids, errors="replace")

    def _load_remote_chat_encoder(self) -> Optional[Any]:
        if self._chat_encoder_cls is not None:
            return self._chat_encoder_cls
        enc_py = self.model_dir / "encoding_qwen4.py"
        if not enc_py.is_file():
            return None
        mod_name = "_pqx_qwen4_chat_encoder"
        spec = importlib.util.spec_from_file_location(mod_name, str(enc_py))
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        self._chat_encoder_cls = getattr(mod, "Qwen4ChatEncoder", None)
        return self._chat_encoder_cls

    def apply_chat_template(
        self,
        messages: Sequence[Dict[str, Any]],
        *,
        add_generation_prompt: bool = True,
        enable_thinking: Optional[bool] = None,
        reasoning_effort: Optional[str] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        trust_remote_code: bool = False,
    ) -> List[int]:
        if trust_remote_code:
            cls = self._load_remote_chat_encoder()
            if cls is not None:
                enc = cls(self)
                return list(
                    enc.render_tokens(
                        list(messages),
                        tools=tools,
                        add_generation_prompt=add_generation_prompt,
                        enable_thinking=enable_thinking,
                        reasoning_effort=reasoning_effort,
                    )
                )

        if tools:
            raise ValueError(
                "Tool schemas require trust_remote_code=True with encoding_qwen4.py present in the checkpoint."
            )

        effective_effort = _THINKING_MAPPING.get((enable_thinking, reasoning_effort))
        if effective_effort is None:
            raise ValueError(
                f"Conflicting thinking settings: enable_thinking={enable_thinking!r}, "
                f"reasoning_effort={reasoning_effort!r}"
            )

        # Pure-Python safe Qwen4 ChatML protocol (matches encoding_qwen4.py without executing untrusted code).
        msgs: List[Dict[str, Any]] = [
            {"role": "system", "content": f"Reasoning effort is set to {effective_effort}."}
        ]
        for m in messages:
            role = str(m.get("role", "user"))
            if role == "developer":
                role = "system"
            if role not in ("system", "user", "assistant", "tool"):
                raise ValueError(f"Unsupported chat role: {role!r}")
            msgs.append(
                {
                    "role": role,
                    "content": _normalize_message_text(m.get("content", "")),
                    "reasoning_content": _normalize_message_text(
                        m.get("reasoning_content", m.get("reasoning", ""))
                    ),
                }
            )

        ids: List[int] = []

        def _sp(s: str) -> None:
            if s:
                ids.extend(self.tokenize_segment(s, allow_special=True))

        def _dt(s: str) -> None:
            if s:
                ids.extend(self.tokenize_segment(s, allow_special=False))

        for m in msgs:
            role = m["role"]
            content = m["content"]
            if role == "assistant":
                _sp("<|im_start|>assistant\n")
                rc = m.get("reasoning_content", "")
                if rc or effective_effort != "off":
                    _sp("<think>")
                    _dt(rc)
                    _sp("</think>")
                _dt(content)
                _sp("<|im_end|>\n")
            else:
                _sp(f"<|im_start|>{role}\n")
                _dt(content)
                _sp("<|im_end|>\n")

        if add_generation_prompt:
            _sp("<|im_start|>assistant\n")
            _sp("<think>")
            if effective_effort == "off":
                _sp("</think>")
        return ids


class HfJsonTokenizer(PqxTokenizer):
    """Lightweight Hugging Face tokenizer.json wrapper (Qwen3 and standard BPE models)."""

    def __init__(self, model_dir: str | Path):
        try:
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise ImportError(
                "tokenizer.json checkpoints require 'tokenizers'. "
                "Install with: pip install 'pqx-metal[mlx]'."
            ) from exc

        self.model_dir = Path(model_dir)
        tok_path = self.model_dir / "tokenizer.json"
        if not tok_path.is_file():
            raise FileNotFoundError(f"Missing tokenizer.json in {self.model_dir}")
        tok = Tokenizer.from_file(str(tok_path))
        if not hasattr(tok, "encode") and hasattr(tok, "compile"):
            tok = tok.compile()
        self._tok = tok
        self.vocab_size = int(tok.get_vocab_size())
        vocab = tok.get_vocab()
        self.special_token_ids = set()
        tok_cfg_path = self.model_dir / "tokenizer_config.json"
        if tok_cfg_path.is_file():
            tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
            for tid_str, spec in (tok_cfg.get("added_tokens_decoder") or {}).items():
                if isinstance(spec, dict) and spec.get("special", False):
                    self.special_token_ids.add(int(tid_str))
        self.eos_token_ids = _collect_eos_ids(self.model_dir, vocab)

    def encode(self, text: str, *, allow_special: bool = True) -> List[int]:
        return list(self._tok.encode(text, add_special_tokens=allow_special).ids)

    def decode(
        self,
        token_ids: Union[int, Sequence[int]],
        *,
        skip_special_tokens: bool = False,
    ) -> str:
        ids = [int(token_ids)] if isinstance(token_ids, int) else [int(x) for x in token_ids]
        return str(self._tok.decode(ids, skip_special_tokens=skip_special_tokens))

    def apply_chat_template(
        self,
        messages: Sequence[Dict[str, Any]],
        *,
        add_generation_prompt: bool = True,
        enable_thinking: Optional[bool] = None,
        reasoning_effort: Optional[str] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        trust_remote_code: bool = False,
    ) -> List[int]:
        parts: List[str] = []
        for m in messages:
            role = str(m.get("role", "user"))
            content = _normalize_message_text(m.get("content", ""))
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
            if enable_thinking is False or reasoning_effort == "off":
                parts.append("<think>\n\n</think>\n\n")
        return self.encode("".join(parts), allow_special=True)


def load_tokenizer(model_dir: str | Path) -> PqxTokenizer:
    """Auto-detect and load a zero-transformers tokenizer for a PQX checkpoint."""
    d = Path(model_dir)
    if (d / "tiktoken.model").is_file():
        return Qwen4TiktokenTokenizer(d)
    if (d / "tokenizer.json").is_file():
        return HfJsonTokenizer(d)
    raise FileNotFoundError(
        f"No supported tokenizer file ('tiktoken.model' or 'tokenizer.json') found in {d}"
    )


def split_thinking_content(text: str, *, prefilled_think_open: bool = False) -> Tuple[str, str]:
    """Split Qwen4/Qwen3 ``<think>...</think>`` output into ``(reasoning, content)``."""
    s = text
    if prefilled_think_open and not s.startswith("<think>"):
        s = "<think>" + s
    if "<think>" in s and "</think>" in s:
        _, rest = s.split("<think>", 1)
        reasoning, content = rest.split("</think>", 1)
        return reasoning.strip(), content.lstrip("\n")
    return "", text
