# SPDX-License-Identifier: MIT
"""Zero-dependency OpenAI-compatible HTTP server for PQX v1.0 checkpoints on Apple Silicon MLX."""

from __future__ import annotations

import json
import queue
import sys
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Sequence

from .cli import load_mlx_model, stream_generate_any
from .tokenization import split_thinking_content


class _MlxInferenceWorker:
    """Dedicated single-thread MLX GPU executor so all Metal streams stay bound to one OS thread."""

    def __init__(
        self,
        model_dir: Path,
        *,
        prefill_mode: str = "auto",
        ple_resident: bool = False,
    ):
        self._jobs: "queue.Queue[Optional[tuple[dict[str, Any], queue.Queue[Any]]]]" = queue.Queue()
        self._ready = threading.Event()
        self._load_error: Optional[BaseException] = None
        self.model: Any = None
        self.tokenizer: Any = None
        self.load_s: float = 0.0

        self._model_dir = model_dir
        self._prefill_mode = prefill_mode
        self._ple_resident = ple_resident
        self._thread = threading.Thread(target=self._run, name="pqx-mlx-worker", daemon=True)
        self._thread.start()
        self._ready.wait()
        if self._load_error is not None:
            raise self._load_error

    def _run(self) -> None:
        try:
            self.model, self.tokenizer, self.load_s = load_mlx_model(
                self._model_dir,
                prefill_mode=self._prefill_mode,
                ple_resident=self._ple_resident,
            )
        except BaseException as exc:  # pragma: no cover
            self._load_error = exc
            self._ready.set()
            return
        self._ready.set()

        while True:
            item = self._jobs.get()
            if item is None:
                break
            req_kwargs, out_q = item
            try:
                for ev in stream_generate_any(self.model, self.tokenizer, **req_kwargs):
                    out_q.put(("ev", ev))
            except BaseException as exc:
                out_q.put(("err", exc))
            finally:
                out_q.put(("end", None))

    def stream(self, prompt_ids: Sequence[int], **kwargs: Any) -> Iterator[Dict[str, Any]]:
        out_q: "queue.Queue[tuple[str, Any]]" = queue.Queue()
        self._jobs.put(({"prompt_ids": list(prompt_ids), **kwargs}, out_q))
        while True:
            kind, payload = out_q.get()
            if kind == "ev":
                yield payload
            elif kind == "err":
                raise payload
            else:
                break

    def close(self) -> None:
        self._jobs.put(None)
        self._thread.join(timeout=5)


def _make_handler(
    *,
    worker: _MlxInferenceWorker,
    served_model_name: str,
    trust_remote_code: bool,
):
    created_ts = int(time.time())
    tokenizer = worker.tokenizer

    class _OpenAIHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[pqx-metal serve] {self.address_string()} - {fmt % args}\n")

        def _send_json(self, payload: Dict[str, Any], status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> Optional[Dict[str, Any]]:
            raw_len = self.headers.get("Content-Length", "0")
            try:
                length = int(raw_len)
            except ValueError:
                self._send_json({"error": {"message": "Invalid Content-Length"}}, HTTPStatus.BAD_REQUEST)
                return None
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                data = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self._send_json({"error": {"message": f"Invalid JSON body: {exc}"}}, HTTPStatus.BAD_REQUEST)
                return None
            if not isinstance(data, dict):
                self._send_json({"error": {"message": "JSON body must be an object"}}, HTTPStatus.BAD_REQUEST)
                return None
            return data

        def do_OPTIONS(self) -> None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/health", "/v1/health"):
                self._send_json({"status": "ok", "model": served_model_name})
                return
            if path == "/v1/models":
                self._send_json(
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": served_model_name,
                                "object": "model",
                                "created": created_ts,
                                "owned_by": "pqx-metal",
                            }
                        ],
                    }
                )
                return
            self._send_json({"error": {"message": f"Not found: {path}"}}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/v1/chat/completions":
                self._handle_chat_completions()
            elif path == "/v1/completions":
                self._handle_completions()
            else:
                self._send_json({"error": {"message": f"Not found: {path}"}}, HTTPStatus.NOT_FOUND)

        def _handle_chat_completions(self) -> None:
            req = self._read_json()
            if req is None:
                return
            messages = req.get("messages")
            if not isinstance(messages, list) or not messages:
                self._send_json({"error": {"message": "'messages' must be a non-empty list"}}, HTTPStatus.BAD_REQUEST)
                return

            max_tokens = int(req.get("max_completion_tokens") or req.get("max_tokens") or 512)
            temperature = float(req.get("temperature", 0.7))
            top_p = float(req.get("top_p", 0.95))
            top_k = int(req.get("top_k", 20))
            stream = bool(req.get("stream", False))

            ctk = req.get("chat_template_kwargs") or {}
            enable_thinking = ctk.get("enable_thinking", req.get("enable_thinking"))
            reasoning_effort = ctk.get("reasoning_effort", req.get("reasoning_effort"))
            tools = req.get("tools")

            try:
                prompt_ids = tokenizer.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                    reasoning_effort=reasoning_effort,
                    tools=tools,
                    trust_remote_code=trust_remote_code,
                )
            except Exception as exc:
                self._send_json({"error": {"message": str(exc)}}, HTTPStatus.BAD_REQUEST)
                return

            prefilled_think_open = not (enable_thinking is False or reasoning_effort == "off")
            req_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
            now = int(time.time())

            if stream:
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.close_connection = True

                def _send_sse(obj: Dict[str, Any]) -> None:
                    self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode("utf-8"))
                    self.wfile.flush()

                _send_sse(
                    {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": now,
                        "model": served_model_name,
                        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                    }
                )
                for ev in worker.stream(
                    prompt_ids,
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                ):
                    if ev["event"] == "token" and ev["delta"]:
                        _send_sse(
                            {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": now,
                                "model": served_model_name,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {"content": ev["delta"]},
                                        "finish_reason": None,
                                    }
                                ],
                            }
                        )
                    elif ev["event"] == "done":
                        _send_sse(
                            {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": now,
                                "model": served_model_name,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {},
                                        "finish_reason": ev["finish_reason"],
                                    }
                                ],
                                "usage": {
                                    "prompt_tokens": ev["prompt_tokens"],
                                    "completion_tokens": ev["generated_tokens"],
                                    "total_tokens": ev["prompt_tokens"] + ev["generated_tokens"],
                                },
                            }
                        )
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            summary: Dict[str, Any] = {}
            for ev in worker.stream(
                prompt_ids,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
            ):
                if ev["event"] == "done":
                    summary = ev

            reasoning, content = split_thinking_content(
                summary.get("text", ""), prefilled_think_open=prefilled_think_open
            )
            msg: Dict[str, Any] = {"role": "assistant", "content": content}
            if reasoning:
                msg["reasoning_content"] = reasoning

            self._send_json(
                {
                    "id": req_id,
                    "object": "chat.completion",
                    "created": now,
                    "model": served_model_name,
                    "choices": [
                        {
                            "index": 0,
                            "message": msg,
                            "finish_reason": summary.get("finish_reason", "stop"),
                        }
                    ],
                    "usage": {
                        "prompt_tokens": summary.get("prompt_tokens", 0),
                        "completion_tokens": summary.get("generated_tokens", 0),
                        "total_tokens": summary.get("prompt_tokens", 0) + summary.get("generated_tokens", 0),
                    },
                    "timings": {
                        "prefill_tok_per_s": summary.get("prefill_tok_per_s"),
                        "decode_tok_per_s": summary.get("decode_tok_per_s"),
                        "effective_uma_gbps": summary.get("effective_uma_gbps"),
                    },
                }
            )

        def _handle_completions(self) -> None:
            req = self._read_json()
            if req is None:
                return
            prompt = req.get("prompt")
            if not isinstance(prompt, str) or not prompt:
                self._send_json({"error": {"message": "'prompt' must be a non-empty string"}}, HTTPStatus.BAD_REQUEST)
                return

            max_tokens = int(req.get("max_tokens") or 256)
            temperature = float(req.get("temperature", 0.0))
            top_p = float(req.get("top_p", 0.95))
            top_k = int(req.get("top_k", 20))
            stream = bool(req.get("stream", False))

            prompt_ids = tokenizer.encode(prompt, allow_special=True)
            req_id = f"cmpl-{uuid.uuid4().hex[:24]}"
            now = int(time.time())

            if stream:
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.close_connection = True

                def _send_sse(obj: Dict[str, Any]) -> None:
                    self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode("utf-8"))
                    self.wfile.flush()

                for ev in worker.stream(
                    prompt_ids,
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                ):
                    if ev["event"] == "token" and ev["delta"]:
                        _send_sse(
                            {
                                "id": req_id,
                                "object": "text_completion",
                                "created": now,
                                "model": served_model_name,
                                "choices": [{"index": 0, "text": ev["delta"], "finish_reason": None}],
                            }
                        )
                    elif ev["event"] == "done":
                        _send_sse(
                            {
                                "id": req_id,
                                "object": "text_completion",
                                "created": now,
                                "model": served_model_name,
                                "choices": [{"index": 0, "text": "", "finish_reason": ev["finish_reason"]}],
                            }
                        )
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            summary: Dict[str, Any] = {}
            for ev in worker.stream(
                prompt_ids,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
            ):
                if ev["event"] == "done":
                    summary = ev

            self._send_json(
                {
                    "id": req_id,
                    "object": "text_completion",
                    "created": now,
                    "model": served_model_name,
                    "choices": [
                        {
                            "index": 0,
                            "text": summary.get("text", ""),
                            "finish_reason": summary.get("finish_reason", "stop"),
                        }
                    ],
                    "usage": {
                        "prompt_tokens": summary.get("prompt_tokens", 0),
                        "completion_tokens": summary.get("generated_tokens", 0),
                        "total_tokens": summary.get("prompt_tokens", 0) + summary.get("generated_tokens", 0),
                    },
                }
            )

    return _OpenAIHandler


class PqxOpenAIServer(ThreadingHTTPServer):
    """ThreadingHTTPServer that cleanly shuts down its dedicated MLX GPU worker."""

    def __init__(self, server_address, RequestHandlerClass, worker: _MlxInferenceWorker):
        self._mlx_worker = worker
        super().__init__(server_address, RequestHandlerClass)

    def server_close(self) -> None:
        super().server_close()
        self._mlx_worker.close()


def create_openai_server(
    model_dir: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    served_model_name: Optional[str] = None,
    prefill_mode: str = "auto",
    ple_resident: bool = False,
    trust_remote_code: bool = False,
) -> PqxOpenAIServer:
    """Load a checkpoint on a dedicated MLX worker thread and build an OpenAI HTTP server."""
    model_dir = Path(model_dir)
    worker = _MlxInferenceWorker(
        model_dir,
        prefill_mode=prefill_mode,
        ple_resident=ple_resident,
    )
    name = served_model_name or model_dir.name
    handler_cls = _make_handler(
        worker=worker,
        served_model_name=name,
        trust_remote_code=trust_remote_code,
    )
    server = PqxOpenAIServer((host, int(port)), handler_cls, worker)
    sys.stderr.write(
        f"[pqx-metal serve] Loaded '{name}' in {worker.load_s:.2f}s — listening on http://{host}:{server.server_port}\n"
    )
    sys.stderr.flush()
    return server


def serve_openai(
    model_dir: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    served_model_name: Optional[str] = None,
    prefill_mode: str = "auto",
    ple_resident: bool = False,
    trust_remote_code: bool = False,
) -> None:
    server = create_openai_server(
        model_dir,
        host=host,
        port=port,
        served_model_name=served_model_name,
        prefill_mode=prefill_mode,
        ple_resident=ple_resident,
        trust_remote_code=trust_remote_code,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
