"""Invented search responses exercise stopping and fusion."""

from routebench.retrieval.iterative import Bridge, retrieve


def test_stop_and_unique_results() -> None:
    trace = retrieve("Where?", lambda _q, _k: [("b", 1), ("a", 0.5)],
                     lambda _q, _hits, _facts: Bridge("", "", True))
    assert trace.stop_reason == "model_stop"
    assert [hit.pid for hit in trace.hits] == ["b", "a"]
    assert len(trace.searches) == 1


def test_no_new_passages_and_four_search_cap() -> None:
    repeated = retrieve("Where?", lambda _q, _k: [("a", 1)],
                        lambda *_: Bridge("fact", "next"))
    assert repeated.stop_reason == "no_new_passages"
    assert len(repeated.searches) == 2

    calls = 0

    def search(_query: str, _k: int) -> list[tuple[str, float]]:
        nonlocal calls
        calls += 1
        return [(str(calls), 1)]

    capped = retrieve("Where?", search, lambda *_: Bridge("fact", str(calls)))
    assert capped.stop_reason == "four_search_cap"
    assert calls == 4
    assert len(capped.hits) == 4


def test_empty_and_repeated_query() -> None:
    empty = retrieve("Where?", lambda *_: [("a", 1)], lambda *_: Bridge("", ""))
    assert empty.stop_reason == "empty_or_repeated_query"
    repeated = retrieve("Where?", lambda *_: [("a", 1)], lambda *_: Bridge("", "next"))
    assert repeated.stop_reason == "no_new_passages"
