"""Crash and resume with synthetic plans and no gold data."""

from collections.abc import Callable
from pathlib import Path

import pytest

from routebench.runner import Output, PairedRunner, Query

FINGERPRINTS = {"config": "fixture-config", "model": "fixture-model"}


def test_resume_without_duplicate_results(tmp_path: Path) -> None:
    calls: list[str] = []
    broken = True

    def make_plan(name: str) -> Callable[[str], Output]:
        def invoke(_question: str) -> Output:
            nonlocal broken
            if name == "graph" and broken:
                broken = False
                raise RuntimeError("fixture interruption")
            calls.append(name)
            return Output(("a", "b", "c", "d", "e"), "Ada")

        return invoke

    plans = {name: make_plan(name) for name in ("dense", "iterative", "graph")}
    path = tmp_path / "results.sqlite"
    queries = [Query("p1/m", "Invented question"), Query("p2/m", "Another question")]
    first = PairedRunner(path, "fixture", fingerprints=FINGERPRINTS)
    with pytest.raises(RuntimeError, match="interruption"):
        first.run(queries, plans)
    assert first.coverage() == {"dense": 1, "iterative": 1, "graph": 0}
    first.close()
    second = PairedRunner(path, "fixture", fingerprints=FINGERPRINTS)
    assert second.run(queries, plans) == 4
    assert second.run(queries, plans) == 0
    assert second.coverage() == {"dense": 2, "iterative": 2, "graph": 2}
    assert len(calls) == 6
    [(qid, plan, elapsed, error)] = second.db.execute(
        "SELECT qid, plan, total_ms, error_type FROM failed_attempts"
    ).fetchall()
    assert (qid, plan, error) == ("p1/m", "graph", "RuntimeError")
    assert elapsed >= 0
    second.close()


def test_reject_duplicate_ids_and_invalid_hits(tmp_path: Path) -> None:
    runner = PairedRunner(tmp_path / "results.sqlite", "fixture", fingerprints=FINGERPRINTS)
    plans = {name: lambda _q: Output(("a",) * 5, "Ada")
             for name in ("dense", "iterative", "graph")}
    with pytest.raises(ValueError, match="Duplicate question ID"):
        runner.run([Query("same", "Q"), Query("same", "Q")], plans)
    with pytest.raises(ValueError, match="five unique"):
        runner.run([Query("one", "Q")], plans)
    runner.close()


def test_resume_rejects_changed_question_or_rotation(tmp_path: Path) -> None:
    runner = PairedRunner(tmp_path / "results.sqlite", "fixture", fingerprints=FINGERPRINTS)
    plans = {name: lambda _q: Output(("a", "b", "c", "d", "e"), "Ada")
             for name in ("dense", "iterative", "graph")}
    original = [Query("one", "First?"), Query("two", "Second?")]
    assert runner.run(original, plans) == 6
    with pytest.raises(ValueError, match="text or order changed"):
        runner.run([Query("one", "Changed?"), original[1]], plans)
    with pytest.raises(ValueError, match="text or order changed"):
        runner.run(list(reversed(original)), plans)
    with pytest.raises(ValueError, match="text or order changed"):
        runner.run(original[:1], plans)
    assert runner.coverage() == {"dense": 2, "iterative": 2, "graph": 2}
    runner.close()


def test_resume_rejects_changed_fingerprint_before_running_plans(tmp_path: Path) -> None:
    path = tmp_path / "results.sqlite"

    def unexpected_plan(_question: str) -> Output:
        pytest.fail("Plan executed despite changed fingerprint")

    plans = dict.fromkeys(("dense", "iterative", "graph"), unexpected_plan)
    first = PairedRunner(path, "fixture", fingerprints=FINGERPRINTS)
    assert first.run([], plans) == 0
    first.close()
    second = PairedRunner(path, "fixture", fingerprints={**FINGERPRINTS, "model": "changed"})
    with pytest.raises(ValueError, match="fingerprints changed"):
        second.run([Query("one", "First?")], plans)
    second.close()
