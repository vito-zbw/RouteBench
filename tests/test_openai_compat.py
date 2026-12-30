"""The vLLM client keeps the Ollama client's accounting and truncation rules."""

import json
from pathlib import Path
from typing import Any

import pytest

from routebench.inference.ollama import InferenceError
from routebench.inference.openai_compat import OpenAICompatClient
from routebench.ledger import Ledger


def reply(content: str, finish: str = "stop") -> dict[str, Any]:
    return {"model": "m", "choices": [{"message": {"content": content}, "finish_reason": finish}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 3}}


def test_structured_output_and_usage(tmp_path: Path) -> None:
    sent = []

    def transport(_url: str, payload: dict[str, Any], _timeout: float) -> dict[str, Any]:
        sent.append(payload)
        return reply(json.dumps({"entities": ["Ada"]}))

    ledger = Ledger(tmp_path / "calls.sqlite")
    client = OpenAICompatClient(ledger, model="m", digest="rev", transport=transport)
    schema = {"type": "object", "required": ["entities"]}
    result = client.chat("x", stage="s", schema=schema, num_predict=64)
    assert (result.input_tokens, result.output_tokens) == (11, 3)
    assert sent[0]["response_format"]["json_schema"]["schema"] == schema
    assert sent[0]["max_tokens"] == 64 and sent[0]["temperature"] == 0
    ledger.close()


def test_truncation_rules(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "calls.sqlite")
    client = OpenAICompatClient(ledger, model="m", digest="rev",
                                transport=lambda *_: reply("partial", "length"))
    with pytest.raises(InferenceError):
        client.chat("x", stage="s")
    assert client.chat("x", stage="t", allow_truncation=True).truncated
    ledger.close()


def test_rejects_non_loopback(tmp_path: Path) -> None:
    from routebench.inference.openai_compat import loopback_transport
    with pytest.raises(ValueError):
        loopback_transport("http://10.0.0.1:8000/v1/chat/completions", {}, 1)
