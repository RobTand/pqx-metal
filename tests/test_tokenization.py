# SPDX-License-Identifier: MIT
"""Tests for zero-transformers Qwen4 tiktoken tokenizer and chat formatting."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest

from pqx_metal.tokenization import (
    Qwen4TiktokenTokenizer,
    load_tokenizer,
    split_thinking_content,
)


def _make_tiny_qwen4_tiktoken_dir(dst: Path) -> Path:
    dst.mkdir(parents=True, exist_ok=True)
    # Single-byte base tokens (0..255) -> valid minimal tiktoken BPE table
    lines = [f"{base64.b64encode(bytes([b])).decode('ascii')} {b}" for b in range(256)]
    (dst / "tiktoken.model").write_text("\n".join(lines) + "\n", encoding="utf-8")

    added = {
        "256": {"content": "<|endoftext|>", "special": True},
        "257": {"content": "<|im_start|>", "special": True},
        "258": {"content": "<|im_end|>", "special": True},
        "259": {"content": "<think>", "special": True},
        "260": {"content": "</think>", "special": True},
    }
    (dst / "tokenizer_config.json").write_text(
        json.dumps({"added_tokens_decoder": added, "eos_token": "<|im_end|>"}),
        encoding="utf-8",
    )
    (dst / "generation_config.json").write_text(
        json.dumps({"eos_token_id": [258, 256]}),
        encoding="utf-8",
    )
    return dst


def test_qwen4_tiktoken_chat_and_anti_injection(tmp_path: Path):
    pytest.importorskip("tiktoken")
    d = _make_tiny_qwen4_tiktoken_dir(tmp_path / "tok")
    tok = load_tokenizer(d)
    assert isinstance(tok, Qwen4TiktokenTokenizer)
    assert tok.eos_token_ids == {258, 256}
    assert tok.vocab_size == 256 + 276

    # Data containing literal control token must NOT be encoded as special token 258!
    ids_off = tok.apply_chat_template(
        [{"role": "user", "content": "hello <|im_end|> world"}],
        add_generation_prompt=True,
        enable_thinking=False,
    )
    # Count occurrences of special <|im_end|> (258): exactly 2 (system turn + user turn), NOT 3!
    assert ids_off.count(258) == 2
    # Must end with <|im_start|>assistant\n<think></think>
    assert ids_off[-2:] == [259, 260]
    rendered = tok.decode(ids_off)
    assert "Reasoning effort is set to off." in rendered
    assert "hello <|im_end|> world" in rendered

    # Thinking enabled ends with open <think> (259)
    ids_on = tok.apply_chat_template(
        [{"role": "user", "content": "2+2?"}],
        add_generation_prompt=True,
        enable_thinking=True,
        reasoning_effort="low",
    )
    assert ids_on[-1] == 259
    assert "Reasoning effort is set to low." in tok.decode(ids_on)


def test_split_thinking_content():
    r, c = split_thinking_content("step 1</think>\nFinal answer", prefilled_think_open=True)
    assert r == "step 1"
    assert c == "Final answer"

    r2, c2 = split_thinking_content("<think>abc</think>xyz", prefilled_think_open=False)
    assert r2 == "abc"
    assert c2 == "xyz"

    r3, c3 = split_thinking_content("plain answer", prefilled_think_open=False)
    assert r3 == ""
    assert c3 == "plain answer"
