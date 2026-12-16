"""No network or model is used by these tests."""

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from routebench.inference.ollama import InferenceError, OllamaClient, local_transport
from routebench.ledger import Ledger


def test_retry_records_failure_and_usage_then_resume(tmp_path: Path) -> None:
    path = tmp_path / "ledger.sqlite"
    seen: list[dict[str, Any]] = []

    def fake(_url: str, payload: dict[str, Any], _timeout: float) -> dict[str, Any]:
        seen.append(payload)
        content = "broken" if len(seen) == 1 else '{"entities": ["Ada"]}'
        return {"model": "local-model", "message": {"content": content},
                "prompt_eval_count": 9, "eval_count": 4}

    schema = {"type": "object", "required": ["entities"]}
    ledger = Ledger(path)
    client = OllamaClient(ledger, model="local-model", digest="sha256:fixture", transport=fake)
    result = client.chat("Invented question", stage="extract", schema=schema, cache=True)
    assert json.loads(result.content) == {"entities": ["Ada"]}
    assert not result.cached
    ledger.close()
    resumed = Ledger(path)
    second = OllamaClient(resumed, model="local-model", digest="sha256:fixture", transport=fake)
    assert second.chat("Invented question", stage="extract", schema=schema, cache=True).cached
    assert len(seen) == 2
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT status FROM attempts ORDER BY attempt").fetchall() == [
            ("failed",), ("ok",)
        ]
        assert db.execute("SELECT SUM(input_tokens) FROM attempts").fetchone()[0] == 18
    resumed.close()


def test_missing_server_cost_is_preserved(tmp_path: Path) -> None:
    def unavailable(_url: str, _payload: dict[str, Any], _timeout: float) -> dict[str, Any]:
        raise InferenceError("server absent")

    ledger = Ledger(tmp_path / "ledger.sqlite")
    client = OllamaClient(ledger, model="local-model", digest="sha256:fixture", transport=unavailable)
    with pytest.raises(InferenceError, match="2 attempts failed"):
        client.chat("Invented question", stage="extract", cache=True)
    assert ledger.connection.execute("SELECT COUNT(*) FROM attempts").fetchone()[0] == 2
    assert ledger.connection.execute("SELECT SUM(input_tokens) FROM attempts").fetchone()[0] is None
    ledger.close()


def test_reject_non_loopback() -> None:
    with pytest.raises(ValueError, match="loopback"):
        local_transport("https://example.invalid/api/chat", {}, 1)
