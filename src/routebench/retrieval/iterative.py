"""IRCoT-style iterative dense retrieval with a fixed five-passage budget.

Each round after the first searches with a model-generated follow-up query and
retrieves only passages that earlier rounds have not returned (IRCoT accumulates
new paragraphs per reasoning step). Because the answer model sees exactly ``k``
passages, the final list is filled round-robin across rounds by within-round
rank, so later rounds are guaranteed slots instead of being outvoted by the
first search.

Query modes:
- ``followup`` (default, closest to IRCoT): later rounds search with the
  follow-up query alone, as IRCoT searches with its latest reasoning sentence.
- ``question+followup``: later rounds search with the original question plus the
  follow-up query, so the question still weights retrieval; already-returned
  passages are still excluded.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

QUERY_MODES = ("followup", "question+followup")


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


def select_round_robin(rounds: Sequence[Sequence[Hit]], k: int) -> tuple[Hit, ...]:
    """Take rank 1 of every round, then rank 2 of every round, and so on."""
    chosen: list[Hit] = []
    seen: set[str] = set()
    depth = max((len(hits) for hits in rounds), default=0)
    for position in range(depth):
        for hits in rounds:
            if position < len(hits) and hits[position].pid not in seen:
                seen.add(hits[position].pid)
                chosen.append(hits[position])
                if len(chosen) == k:
                    return tuple(chosen)
    return tuple(chosen)


def retrieve(
    question: str, search: Search, plan: Plan, *, k: int = 5, max_rounds: int = 4,
    query_mode: str = "followup",
) -> Trace:
    if not question.strip() or k < 1 or max_rounds < 1:
        raise ValueError("Question, k and max_rounds must be valid")
    if query_mode not in QUERY_MODES:
        raise ValueError(f"query_mode must be one of {QUERY_MODES}")
    searches: list[str] = []
    findings: list[str] = []
    rounds: list[list[Hit]] = []
    seen_pids: set[str] = set()
    seen_queries: set[str] = set()
    stop_reason = f"{max_rounds}_search_cap"
    next_query = question
    for round_number in range(1, max_rounds + 1):
        searches.append(next_query)
        seen_queries.add(_normalized(next_query))
        # Over-fetch so that k unseen passages remain after excluding earlier rounds.
        raw = search(next_query, k + len(seen_pids))
        if len({pid for pid, _ in raw}) != len(raw):
            raise ValueError("Search returned duplicate passage IDs")
        fresh = [(pid, score) for pid, score in raw if pid not in seen_pids][:k]
        if round_number > 1 and not fresh:
            stop_reason = "no_new_passages"
            break
        hits = [Hit(pid, score, rank, round_number)
                for rank, (pid, score) in enumerate(fresh, start=1)]
        rounds.append(hits)
        seen_pids.update(pid for pid, _ in fresh)
        if round_number == max_rounds:
            break
        observed = tuple(hit for round_hits in rounds for hit in round_hits)
        bridge = plan(question, observed, tuple(findings))
        if bridge.stop:
            stop_reason = "model_stop"
            break
        follow = bridge.query.strip()
        proposed = follow if query_mode == "followup" else (f"{question} {follow}" if follow else "")
        if not proposed or _normalized(proposed) in seen_queries:
            stop_reason = "empty_or_repeated_query"
            break
        findings.append(bridge.fact)
        next_query = proposed
    final = select_round_robin(rounds, k)
    # Top up from deeper first-round results if the rounds together returned fewer than k.
    if len(final) < k:
        extra = [pid for pid, _ in search(question, k + len(seen_pids)) if pid not in
                 {hit.pid for hit in final}]
        final = final + tuple(Hit(pid, 0.0, 0, 0) for pid in extra[:k - len(final)])
    ranked = tuple(Hit(hit.pid, hit.score, rank, hit.round)
                   for rank, hit in enumerate(final, start=1))
    return Trace(ranked, tuple(searches), stop_reason)
