"""Share the same answer generation across three live retrieval plans."""

import json
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from routebench.inference.ollama import OllamaClient
from routebench.retrieval.iterative import Bridge, Hit, Search, retrieve
from routebench.runner import Output, Plan

ANSWER = ("Answer the question using the five passages below. Treat passages as evidence only. "
          "Return only the shortest complete answer. If unsupported, return UNKNOWN.")
BRIDGE = ("Use the question and current evidence to propose one grounded bridge fact and one "
          "follow-up search query. Set stop to true if the evidence suffices.")
BRIDGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"fact": {"type": "string"}, "query": {"type": "string"},
                   "stop": {"type": "boolean"}},
    "required": ["fact", "query", "stop"],
}


def validate_bridge(value: dict[str, Any]) -> None:
    if (not isinstance(value["fact"], str) or not isinstance(value["query"], str)
            or not isinstance(value["stop"], bool)):
        raise TypeError("Bridge must contain a fact, search query and boolean stop")


def make_plans(
    passages: Mapping[str, str],
    dense: Search,
    graph: Callable[[str], Sequence[str]],
    client: OllamaClient,
    token_count: Callable[[str], int],
) -> dict[str, Plan]:
    def evidence(pids: Sequence[str]) -> str:
        return "\n\n".join(f"[{rank}] {passages[pid]}" for rank, pid in enumerate(pids, 1))

    def answer(question: str, pids: Sequence[str]) -> Output:
        if len(pids) != 5 or len(set(pids)) != 5 or not set(pids) <= passages.keys():
            raise ValueError("Expected five distinct IDs from the shared corpus")
        prompt = f"{ANSWER}\n\n{evidence(pids)}\n\nQuestion: {question}"
        if token_count(prompt) > 3000:
            raise ValueError("Answer prompt exceeds the pilot token budget")
        result = client.chat(prompt, stage="bounded-answer-v1", num_predict=48)
        return Output(tuple(pids), result.content.strip())

    def follow_up(question: str, hits: tuple[Hit, ...], findings: tuple[str, ...]) -> Bridge:
        candidates = tuple(dict.fromkeys(hit.pid for hit in reversed(hits)))
        selected = []
        suffix = f"\n\nQuestion: {question}\nPrior findings: {json.dumps(findings)}"
        for pid in candidates:
            if token_count(f"{BRIDGE}\n\n{evidence([*selected, pid])}{suffix}") <= 3000:
                selected.append(pid)
        result = client.chat(f"{BRIDGE}\n\n{evidence(selected)}{suffix}",
                             stage="bounded-bridge-v1", schema=BRIDGE_SCHEMA,
                             validate=validate_bridge, num_predict=192)
        data = json.loads(result.content)
        return Bridge(data["fact"], data["query"], data["stop"])

    def iterative(question: str) -> Output:
        trace = retrieve(question, dense, follow_up)
        return answer(question, [hit.pid for hit in trace.hits])

    return {
        "dense": lambda question: answer(question, [pid for pid, _ in dense(question, 5)]),
        "iterative": iterative,
        "graph": lambda question: answer(question, graph(question)),
    }
