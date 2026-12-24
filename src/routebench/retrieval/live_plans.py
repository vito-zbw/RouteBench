"""Share the same answer generation across three live retrieval plans."""

import json
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from routebench.retrieval.iterative import Bridge, Hit, Search, retrieve
from routebench.runner import Output, Plan

# Every plan gets the same answer prompt and the same output-token budget, so
# reasoning length cannot differ by retrieval strategy.
ANSWER_TOKENS = 256
# Longest prompt, counted with the dense retriever's tokenizer. Five of the corpus's
# longest MuSiQue passages come to about 3,000 such tokens, so the pilot's 3,000 was
# too tight for the full corpus. 6,144 plus the answer budget stays well inside the
# served model's 8,192-token context.
PROMPT_TOKENS = 6144
ANSWER = ("Answer the question using the five passages below. Treat passages as evidence only. "
          "Reason step by step in at most a few short sentences, then give the final answer "
          "on its own last line in the form 'Answer: <shortest complete answer>'. "
          "If the passages do not support an answer, write 'Answer: UNKNOWN'.")
FINAL = re.compile(r"^\s*\**\s*answer\s*\**\s*:\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)


def parse_answer(text: str) -> str:
    """Return the last 'Answer:' line; output with no such line is scored as UNKNOWN."""
    found = FINAL.findall(text)
    return found[-1].strip().strip("*").strip() if found else "UNKNOWN"


BRIDGE = ("Use the question and current evidence to propose one grounded bridge fact and one "
          "standalone follow-up search query for the information still missing. "
          "Set stop to true if the evidence suffices.")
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
    client: Any,
    token_count: Callable[[str], int],
    *,
    iterative_query_mode: str = "followup",
) -> dict[str, Plan]:
    def evidence(pids: Sequence[str]) -> str:
        return "\n\n".join(f"[{rank}] {passages[pid]}" for rank, pid in enumerate(pids, 1))

    def answer(question: str, pids: Sequence[str]) -> Output:
        if len(pids) != 5 or len(set(pids)) != 5 or not set(pids) <= passages.keys():
            raise ValueError("Expected five distinct IDs from the shared corpus")
        prompt = f"{ANSWER}\n\n{evidence(pids)}\n\nQuestion: {question}"
        if token_count(prompt) > PROMPT_TOKENS:
            raise ValueError(f"Answer prompt exceeds {PROMPT_TOKENS} tokens")
        result = client.chat(prompt, stage="answer-cot-v2", num_predict=ANSWER_TOKENS,
                             allow_truncation=True)
        return Output(tuple(pids), parse_answer(result.content), result.content)

    def follow_up(question: str, hits: tuple[Hit, ...], findings: tuple[str, ...]) -> Bridge:
        candidates = tuple(dict.fromkeys(hit.pid for hit in reversed(hits)))
        selected = []
        suffix = f"\n\nQuestion: {question}\nPrior findings: {json.dumps(findings)}"
        for pid in candidates:
            if token_count(f"{BRIDGE}\n\n{evidence([*selected, pid])}{suffix}") <= PROMPT_TOKENS:
                selected.append(pid)
        result = client.chat(f"{BRIDGE}\n\n{evidence(selected)}{suffix}",
                             stage="bridge-v1", schema=BRIDGE_SCHEMA,
                             validate=validate_bridge, num_predict=192)
        data = json.loads(result.content)
        return Bridge(data["fact"], data["query"], data["stop"])

    def iterative(question: str) -> Output:
        trace = retrieve(question, dense, follow_up, query_mode=iterative_query_mode)
        return answer(question, [hit.pid for hit in trace.hits])

    return {
        "dense": lambda question: answer(question, [pid for pid, _ in dense(question, 5)]),
        "iterative": iterative,
        "graph": lambda question: answer(question, graph(question)),
    }
