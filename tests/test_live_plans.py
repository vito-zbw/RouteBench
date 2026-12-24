import json
from pathlib import Path
from typing import Any

import pytest

from routebench.inference.ollama import OllamaClient
from routebench.ledger import Ledger
from routebench.retrieval.live_plans import (
    ANSWER_TOKENS,
    PROMPT_TOKENS,
    make_plans,
    parse_answer,
)


def test_same_ranked_evidence_gets_same_answer_prompt(tmp_path: Path) -> None:
    payloads = []

    def transport(_url: str, payload: dict[str, Any], _timeout: float) -> dict[str, Any]:
        payloads.append(payload)
        content = (json.dumps({"fact": "", "query": "", "stop": True})
                   if "format" in payload else "Ada")
        return {"model": "fixture", "message": {"content": content}}

    ledger = Ledger(tmp_path / "calls.sqlite")
    client = OllamaClient(ledger, model="fixture", digest="fixture", transport=transport)
    passages = {str(i): f"Title {i}\nInvented evidence {i}" for i in range(5)}
    plans = make_plans(passages, lambda _text, _k: [(pid, 1.0) for pid in passages],
                       lambda _text: list(passages), client, lambda text: len(text.split()))
    outputs = [plan("Who visited?") for plan in plans.values()]
    assert outputs[0] == outputs[1] == outputs[2]
    answers = [payload["messages"] for payload in payloads if "format" not in payload]
    assert len(answers) == 3 and answers[0] == answers[1] == answers[2]
    ledger.close()


def test_runner_links_retry_and_unknown_usage_to_the_correct_cell(tmp_path: Path) -> None:
    from routebench.inference.ollama import InferenceError
    from routebench.runner import Output, PairedRunner, Query

    calls = 0

    def transport(_url: str, _payload: dict[str, Any], _timeout: float) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise InferenceError("fixture timeout")
        return {"model": "fixture", "message": {"content": "Ada"},
                "prompt_eval_count": 13, "eval_count": 2}

    ledger = Ledger(tmp_path / "calls.sqlite")
    client = OllamaClient(ledger, model="fixture", digest="fixture", transport=transport)
    runner = PairedRunner(tmp_path / "results.sqlite", "fixture", fingerprints={"test": "v1"})

    def plan(question: str) -> Output:
        answer = client.chat(question, stage="answer").content
        return Output(("1", "2", "3", "4", "5"), answer)

    assert runner.run([Query("q", "Who?")], dict.fromkeys(("dense", "iterative", "graph"), plan),
                      ledger=ledger) == 3
    assert ledger.connection.execute(
        """SELECT plan, COUNT(*), COUNT(input_tokens), SUM(status != 'ok')
           FROM attempt_cells JOIN attempts USING (key, attempt)
           WHERE qid='q' GROUP BY plan ORDER BY plan"""
    ).fetchall() == [("dense", 2, 1, 1), ("graph", 1, 1, 0), ("iterative", 1, 1, 0)]
    runner.close()
    ledger.close()


def test_parse_answer_takes_last_answer_line() -> None:
    assert parse_answer("Ada wrote it.\nShe was born in Oslo.\nAnswer: Oslo") == "Oslo"
    assert parse_answer("**Answer:** Oslo, Norway") == "Oslo, Norway"
    assert parse_answer("answer: x\nAnswer: y") == "y"
    assert parse_answer("I think Oslo") == "UNKNOWN"


def test_all_plans_share_answer_budget(tmp_path: Path) -> None:
    budgets = []

    def transport(_url: str, payload: dict[str, Any], _timeout: float) -> dict[str, Any]:
        if "format" in payload:
            return {"model": "fixture", "message": {"content": json.dumps(
                {"fact": "", "query": "", "stop": True})}}
        budgets.append(payload["options"]["num_predict"])
        return {"model": "fixture", "message": {"content": "Because.\nAnswer: Ada"},
                "done_reason": "length"}

    ledger = Ledger(tmp_path / "calls.sqlite")
    client = OllamaClient(ledger, model="fixture", digest="fixture", transport=transport)
    passages = {str(i): f"Title {i}\nInvented evidence {i}" for i in range(6)}
    plans = make_plans(passages, lambda _text, k: [(pid, 1.0) for pid in list(passages)[:k]],
                       lambda _text: list(passages)[:5], client, lambda text: len(text.split()))
    assert {plan("Who?").answer for plan in plans.values()} == {"Ada"}
    assert budgets == [ANSWER_TOKENS] * 3
    ledger.close()


def test_long_passages_fit_and_oversized_prompts_fail(tmp_path: Path) -> None:


    def transport(_url: str, payload: dict[str, Any], _timeout: float) -> dict[str, Any]:
        return {"model": "fixture", "message": {"content": "Answer: Ada"}}

    ledger = Ledger(tmp_path / "calls.sqlite")
    client = OllamaClient(ledger, model="fixture", digest="fixture", transport=transport)

    def plans_for(words: int) -> dict[str, Any]:
        passages = {str(i): f"Title {i}\n" + "word " * words for i in range(5)}
        return make_plans(passages, lambda _text, _k: [(pid, 1.0) for pid in passages],
                          lambda _text: list(passages), client, lambda text: len(text.split()))

    # Five 700-word passages (about 3,500 tokens) used to fail the pilot's 3,000 cap.
    assert plans_for(700)["dense"]("Who?").answer == "Ada"
    with pytest.raises(ValueError, match="exceeds"):
        plans_for(PROMPT_TOKENS // 5 + 10)["dense"]("Who?")
    ledger.close()


class _ScriptedClient:
    """Answers bridge and answer calls from a script keyed by output budget."""

    def __init__(self, bridges: dict[int, Any]) -> None:
        self.bridges = bridges
        self.calls: list[tuple[str, int]] = []

    def chat(self, prompt: str, *, stage: str, num_predict: int, **_: Any) -> Any:
        from routebench.inference.ollama import InferenceError, Result

        self.calls.append((stage, num_predict))
        if stage.startswith("bridge"):
            outcome = self.bridges[num_predict]
            if isinstance(outcome, Exception):
                raise outcome
            content, truncated = outcome
            return Result(content, 10, num_predict, False, truncated)
        if stage.startswith("answer"):
            return Result("Answer: Ada", 10, 5, False, False)
        raise InferenceError(f"unexpected stage {stage}")


def _iterative(client: _ScriptedClient) -> Any:
    passages = {str(i): f"Title {i}\nInvented evidence {i}" for i in range(12)}
    order = list(passages)

    def search(text: str, k: int) -> list[tuple[str, float]]:
        start = 5 if text != "Who?" else 0
        return [(pid, 1.0) for pid in order[start:] + order[:start]][:k]

    return make_plans(passages, search, lambda _text: order[:5], client,
                      lambda text: len(text.split()))["iterative"]


def test_cut_off_bridge_is_asked_again_with_more_room() -> None:
    done = json.dumps({"fact": "Ada wrote it", "query": "Ada birthplace", "stop": True})
    client = _ScriptedClient({192: ('{"fact": "Ada wrote', True), 512: (done, False)})
    assert _iterative(client)("Who?").answer == "Ada"
    assert [c for c in client.calls if c[0] == "bridge-v1"] == [("bridge-v1", 192),
                                                                ("bridge-v1", 512)]


def test_unusable_bridge_stops_the_search_instead_of_the_run() -> None:
    from routebench.inference.ollama import InferenceError

    client = _ScriptedClient({192: ('{"fact": "Ada', True),
                              512: InferenceError("2 attempts failed: Generation truncated")})
    output = _iterative(client)("Who?")
    assert output.answer == "Ada" and len(output.ranked_ids) == 5
    assert sum(1 for stage, _ in client.calls if stage == "bridge-v1") == 2
