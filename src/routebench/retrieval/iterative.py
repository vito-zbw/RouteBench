"""IRCoT-inspired four-search controller with reciprocal-rank fusion."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Hit:
    pid: str
    score: float
    rank: int
    round: int


@dataclass(frozen=True)
class Bridge:
    fact: str
    query: str
    stop: bool = False


@dataclass(frozen=True)
class Trace:
    hits: tuple[Hit, ...]
    searches: tuple[str, ...]
    stop_reason: str


Search = Callable[[str, int], Sequence[tuple[str, float]]]
Plan = Callable[[str, tuple[Hit, ...], tuple[str, ...]], Bridge]


def _normalized(query: str) -> str:
    return " ".join(query.casefold().split())


def retrieve(question: str, search: Search, plan: Plan, *, k: int = 5) -> Trace:
    if not question.strip() or k < 1:
        raise ValueError("Question and k must be valid")
    searches: list[str] = []
    findings: list[str] = []
    observations: list[Hit] = []
    seen_queries: set[str] = set()
    stop_reason = "four_search_cap"
    next_query = question
    for round_number in range(1, 5):
        searches.append(next_query)
        seen_queries.add(_normalized(next_query))
        raw = search(next_query, k)
        if len({pid for pid, _ in raw}) != len(raw):
            raise ValueError("Search returned duplicate passage IDs")
        before = {hit.pid for hit in observations}
        observations.extend(
            Hit(pid, score, rank, round_number)
            for rank, (pid, score) in enumerate(raw[:k], start=1)
        )
        if round_number > 1 and {pid for pid, _ in raw}.issubset(before):
            stop_reason = "no_new_passages"
            break
        if round_number == 4:
            break
        bridge = plan(question, tuple(observations), tuple(findings))
        if bridge.stop:
            stop_reason = "model_stop"
            break
        proposed = f"{question} {bridge.query.strip()}" if bridge.query.strip() else ""
        if not proposed or _normalized(proposed) in seen_queries:
            stop_reason = "empty_or_repeated_query"
            break
        findings.append(bridge.fact)
        next_query = proposed
    scores: dict[str, float] = {}
    for hit in observations:
        scores[hit.pid] = scores.get(hit.pid, 0.0) + 1 / (60 + hit.rank)
    ranked = sorted(scores, key=lambda pid: (-scores[pid], pid))[:k]
    final = tuple(Hit(pid, scores[pid], rank, 0) for rank, pid in enumerate(ranked, start=1))
    return Trace(final, tuple(searches), stop_reason)
