"""Share the same answer generation across three live retrieval plans."""

import json
import os
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from routebench.inference.ollama import InferenceError
from routebench.retrieval.iterative import Bridge, Hit, Search, retrieve
from routebench.runner import Output, Plan

# A bridge (the iterative plan's next search) gets 192 output tokens. One that runs
# out of room is asked again with this many; if it still can't give a complete bridge,
# the iterative plan stops searching and answers from the passages it already has.
BRIDGE_TOKENS = 192
BRIDGE_RETRY_TOKENS = 512
# Every plan gets the same answer prompt and the same output-token budget, so
# reasoning length cannot differ by retrieval strategy. 256 by default (Qwen2.5-7B
# almost never reaches it). Llama 3.1 8B reasons at greater length: at 256, 21% of its
# dense answers on MuSiQue were cut off before the final answer line, so its runs set
# RB_ANSWER_TOKENS=512. The budget is recorded in each matrix's fingerprint.
ANSWER_TOKENS = int(os.environ.get("RB_ANSWER_TOKENS") or 256)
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
        prompt = f"{BRIDGE}\n\n{evidence(selected)}{suffix}"
        for budget in (BRIDGE_TOKENS, BRIDGE_RETRY_TOKENS):
            try:
                result = client.chat(prompt, stage="bridge-v1", schema=BRIDGE_SCHEMA,
                                     validate=validate_bridge, num_predict=budget,
                                     allow_truncation=True)
            except InferenceError:
                continue  # every attempt was cut off or malformed; try the larger budget
            if not result.truncated:
                data = json.loads(result.content)
                return Bridge(data["fact"], data["query"], data["stop"])
        # No usable bridge: stop searching. The failed calls stay in the ledger, so their
        # time and tokens still count toward this question's cost.
        return Bridge("", "", True)

    def iterative(question: str) -> Output:
        trace = retrieve(question, dense, follow_up, query_mode=iterative_query_mode)
        return answer(question, [hit.pid for hit in trace.hits])

    return {
        "dense": lambda question: answer(question, [pid for pid, _ in dense(question, 5)]),
        "iterative": iterative,
        "graph": lambda question: answer(question, graph(question)),
    }
