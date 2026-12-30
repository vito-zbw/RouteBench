"""OpenAI-compatible chat client for a vLLM server on the same node (CUDA or ROCm).

It mirrors ``OllamaClient.chat`` exactly: same arguments, same ledger accounting,
same retry and truncation rules, so plans and drivers can use either backend.
The server must listen on the loopback interface of the node running the job.
"""

import hashlib
import json
import time
from collections.abc import Callable
from typing import Any
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

from routebench.inference.ollama import InferenceError, Result, Transport
from routebench.ledger import Attempt, Ledger

LOOPBACK = ("http://127.0.0.1:", "http://localhost:")


# Never route loopback calls through an HTTP proxy (a cluster's, or a sandbox's).
_DIRECT = build_opener(ProxyHandler({}))


def loopback_transport(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    if not url.startswith(LOOPBACK):
        raise ValueError("Inference must use the local loopback interface")
    request = Request(url, data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    try:
        with _DIRECT.open(request, timeout=timeout) as response:
            result = json.load(response)
    except (URLError, TimeoutError, OSError) as exc:
        raise InferenceError(f"Local server unavailable: {exc}") from exc
    if not isinstance(result, dict):
        raise InferenceError("Server response must be an object")
    return result


def served_model(model: str, port: int = 8000) -> str:
    """Confirm the server serves ``model``; return its served root path or ID."""
    try:
        with _DIRECT.open(f"http://127.0.0.1:{port}/v1/models", timeout=5) as response:
            listing = json.load(response)
    except (URLError, TimeoutError, OSError) as exc:
        raise InferenceError(f"Local server unavailable: {exc}") from exc
    for item in listing.get("data", []):
        if item.get("id") == model:
            return str(item.get("root") or item["id"])
    raise InferenceError(f"Model {model!r} is not served on port {port}")


class OpenAICompatClient:
    def __init__(
        self, ledger: Ledger, *, model: str, digest: str, transport: Transport = loopback_transport,
        port: int = 8000, timeout: float = 300.0, structured: str = "response_format",
        context: int = 4096,
    ) -> None:
        if not model or not digest:
            raise ValueError("Frozen model name and digest (e.g. HF revision) are required")
        if structured not in ("response_format", "guided_json"):
            raise ValueError("structured must be response_format or guided_json")
        self.ledger = ledger
        self.model = model
        self.digest = digest
        self.transport = transport
        self.url = f"http://127.0.0.1:{port}/v1/chat/completions"
        self.timeout = timeout
        self.structured = structured
        self.context = context

    def chat(
        self, prompt: str, *, stage: str, schema: dict[str, Any] | None = None,
        messages: list[dict[str, str]] | None = None,
        validate: Callable[[dict[str, Any]], None] | None = None,
        cache: bool = False, max_attempts: int = 2, num_predict: int = 128,
        allow_truncation: bool = False, extra: dict[str, Any] | None = None,
    ) -> Result:
        """``allow_truncation`` with a schema returns the cut-off JSON text unparsed
        (``truncated=True``) for the caller to salvage. ``extra`` adds sampling fields
        such as ``repetition_penalty`` to the request (and so to the cache key)."""
        if max_attempts < 1:
            raise ValueError("max_attempts must be positive")
        payload: dict[str, Any] = {
            "model": self.model, "messages": messages or [{"role": "user", "content": prompt}],
            "temperature": 0, "seed": 42, "max_tokens": num_predict, "stream": False,
            **(extra or {}),
        }
        if schema is not None:
            if self.structured == "response_format":
                payload["response_format"] = {
                    "type": "json_schema", "json_schema": {"name": "output", "schema": schema},
                }
            else:
                payload["guided_json"] = schema
        canonical = json.dumps([stage, self.digest, payload], sort_keys=True, separators=(",", ":"))
        key = hashlib.sha256(canonical.encode()).hexdigest()
        if cache and (saved := self.ledger.cached(key)) is not None:
            return Result(saved, None, None, True)
        last_error = "unknown failure"
        for _ in range(max_attempts):
            number = self.ledger.next_attempt(key)
            start = time.perf_counter_ns()
            raw: dict[str, Any] = {}
            content: str | None = None
            truncated = False
            try:
                raw = self.transport(self.url, payload, self.timeout)
                choices = raw.get("choices")
                if raw.get("model") != self.model or not isinstance(choices, list) or not choices:
                    raise InferenceError("Model identity or choices missing")
                message = choices[0].get("message") or {}
                content = message.get("content")
                if not isinstance(content, str) or not content.strip():
                    raise InferenceError("Empty response")
                if choices[0].get("finish_reason") == "length":
                    if not allow_truncation:
                        raise InferenceError("Generation truncated")
                    truncated = True
                if schema is not None and not truncated:
                    parsed = json.loads(content)
                    if not isinstance(parsed, dict):
                        raise InferenceError("Structured response must be an object")
                    if any(field not in parsed for field in schema.get("required", [])):
                        raise InferenceError("Structured response missing required field")
                    if validate is not None:
                        validate(parsed)
                status = "ok"
                last_error = ""
            except (InferenceError, ValueError, TypeError, json.JSONDecodeError) as exc:
                last_error = str(exc)
                status = "failed"
                content = None
            elapsed = (time.perf_counter_ns() - start) / 1_000_000
            usage = raw.get("usage") or {}
            input_tokens = usage.get("prompt_tokens")
            output_tokens = usage.get("completion_tokens")
            self.ledger.record(
                Attempt(key, number, self.model, elapsed, status,
                        input_tokens if isinstance(input_tokens, int) else None,
                        output_tokens if isinstance(output_tokens, int) else None,
                        last_error or None),
                content if cache else None,
            )
            if content is not None:
                return Result(content, input_tokens, output_tokens, False, truncated)
        raise InferenceError(f"{max_attempts} attempts failed: {last_error}")
