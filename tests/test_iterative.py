"""Invented search responses exercise stopping, exclusion and round-robin selection."""

import pytest

from routebench.retrieval.iterative import Bridge, Hit, retrieve, select_round_robin


def corpus_search(ranking_by_query: dict[str, list[str]]):
    def search(query: str, k: int) -> list[tuple[str, float]]:
        ranked = ranking_by_query.get(query, ranking_by_query["*"])
        return [(pid, 1.0 / rank) for rank, pid in enumerate(ranked[:k], start=1)]
    return search


def test_stop_and_unique_results() -> None:
    trace = retrieve("Where?", corpus_search({"*": ["b", "a", "c", "d", "e", "f"]}),
                     lambda _q, _hits, _facts: Bridge("", "", True))
    assert trace.stop_reason == "model_stop"
    assert [hit.pid for hit in trace.hits] == ["b", "a", "c", "d", "e"]
    assert len(trace.searches) == 1


def test_later_rounds_get_slots_and_exclude_earlier_passages() -> None:
    search = corpus_search({
        "Where?": ["a", "b", "c", "d", "e", "f", "g"],
        "bridge": ["a", "b", "x", "y", "z", "w"],
        "*": ["a", "b", "c", "d", "e"],
    })
    calls = iter([Bridge("fact", "bridge"), Bridge("", "", True)])
    trace = retrieve("Where?", search, lambda *_: next(calls))
    assert trace.searches == ("Where?", "bridge")
    # Round 2 cannot return a or b again; its best new passage takes slot two.
    assert [hit.pid for hit in trace.hits] == ["a", "x", "b", "y", "c"]
    assert {hit.round for hit in trace.hits} == {1, 2}


def test_question_weighted_mode_prepends_question() -> None:
    seen = []

    def search(query: str, k: int) -> list[tuple[str, float]]:
        seen.append(query)
        return [(f"{len(seen)}-{i}", 1.0) for i in range(k)]

    calls = iter([Bridge("fact", "bridge"), Bridge("", "", True)])
    retrieve("Where?", search, lambda *_: next(calls), query_mode="question+followup")
    assert seen[:2] == ["Where?", "Where? bridge"]
    with pytest.raises(ValueError):
        retrieve("Where?", search, lambda *_: Bridge("", "", True), query_mode="other")


def test_no_new_passages_and_search_cap() -> None:
    fixed = corpus_search({"*": ["a", "b", "c", "d", "e"]})
    repeated = retrieve("Where?", fixed, lambda *_: Bridge("fact", "next"))
    assert repeated.stop_reason == "no_new_passages"
    assert len(repeated.searches) == 2

    calls = 0

    def search(_query: str, k: int) -> list[tuple[str, float]]:
        nonlocal calls
        calls += 1
        return [(f"{calls}-{i}", 1.0) for i in range(k)]

    capped = retrieve("Where?", search, lambda *_: Bridge("fact", f"q{calls}"))
    assert capped.stop_reason == "4_search_cap"
    assert calls == 4
    assert [hit.round for hit in capped.hits] == [1, 2, 3, 4, 1]


def test_empty_and_repeated_query() -> None:
    fixed = corpus_search({"*": ["a", "b", "c", "d", "e", "f"]})
    empty = retrieve("Where?", fixed, lambda *_: Bridge("", ""))
    assert empty.stop_reason == "empty_or_repeated_query"
    same = retrieve("Where?", fixed, lambda *_: Bridge("", "Where?"))
    assert same.stop_reason == "empty_or_repeated_query"


def test_round_robin_skips_duplicates() -> None:
    rounds = [[Hit("a", 1, 1, 1), Hit("b", 1, 2, 1)], [Hit("a", 1, 1, 2), Hit("c", 1, 2, 2)]]
    assert [hit.pid for hit in select_round_robin(rounds, 3)] == ["a", "b", "c"]
