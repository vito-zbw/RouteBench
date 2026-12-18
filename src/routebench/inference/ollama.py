"""Single-request local Ollama client with durable attempt accounting."""

import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen

from routebench.ledger import Attempt, Ledger


class InferenceError(RuntimeError):
    """A local inference attempt failed or returned invalid output."""


Transport = Callable[[str, dict[str, Any], float], dict[str, Any]]


def model_digest(model: str, port: int = 11434) -> str:
    """Resolve the installed Ollama model digest without contacting a remote host."""
    try:
        with urlopen(f"http://127.0.0.1:{port}/api/tags", timeout=3) as response:
            listing = json.load(response)
    except (URLError, TimeoutError, OSError) as exc:
        raise InferenceError(f"Local Ollama unavailable: {exc}") from exc
    for item in listing.get("models", []):
        if item.get("name") == model and isinstance(item.get("digest"), str):
            return str(item["digest"])
    raise InferenceError(f"Model {model!r} is not installed in Ollama")


def local_transport(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    if not url.startswith("http://127.0.0.1:"):
        raise ValueError("Inference must use the local loopback interface")
    request = Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=timeout) as response:
            result = json.load(response)
    except (URLError, TimeoutError, OSError) as exc:
        raise InferenceError(f"Local Ollama unavailable: {exc}") from exc
    if not isinstance(result, dict):
        raise InferenceError("Ollama response must be an object")
    return result


@dataclass(frozen=True)
class Result:
    content: str
    input_tokens: int | None
    output_tokens: int | None
    cached: bool
    truncated: bool = False


class OllamaClient:
    def __init__(
        self, ledger: Ledger, *, model: str, digest: str, transport: Transport = local_transport,
        port: int = 11434, timeout: float = 120.0,
    ) -> None:
        if not model or not digest:
            raise ValueError("Frozen model name and digest are required")
        self.ledger = ledger
        self.model = model
        self.digest = digest
        self.transport = transport
        self.url = f"http://127.0.0.1:{port}/api/chat"
        self.timeout = timeout

    def chat(
        self, prompt: str, *, stage: str, schema: dict[str, Any] | None = None,
        messages: list[dict[str, str]] | None = None,
        validate: Callable[[dict[str, Any]], None] | None = None,
        cache: bool = False, max_attempts: int = 2, num_predict: int = 128,
        allow_truncation: bool = False,
    ) -> Result:
        if max_attempts < 1:
            raise ValueError("max_attempts must be positive")
        payload: dict[str, Any] = {
            "model": self.model, "messages": messages or [{"role": "user", "content": prompt}],
            "stream": False, "keep_alive": "30m",
            "options": {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": num_predict},
        }
        if schema is not None:
            payload["format"] = schema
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
                message = raw.get("message")
                if raw.get("model") != self.model or not isinstance(message, dict):
                    raise InferenceError("Model identity or message missing")
                content = message.get("content")
                if not isinstance(content, str) or not content.strip():
                    raise InferenceError("Empty response")
                if raw.get("done_reason") == "length":
                    # Free-text answers may stop at the shared output cap; they are scored
                    # as they stand instead of retried, identically for every plan.
                    if schema is not None or not allow_truncation:
                        raise InferenceError("Generation truncated")
                    truncated = True
                if schema is not None:
                    parsed = json.loads(content)
                    if not isinstance(parsed, dict):
                        raise InferenceError("Structured response must be an object")
                    required = schema.get("required", [])
                    if any(field not in parsed for field in required):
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
            input_tokens = raw.get("prompt_eval_count")
            output_tokens = raw.get("eval_count")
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
