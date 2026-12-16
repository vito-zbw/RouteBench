"""Hand-computed offline evaluation cases."""

import pytest

from routebench.metrics import all_support_at_k, answer_scores, recall_at_k


def test_support_and_answer_examples() -> None:
    ranked = ["a", "x", "b", "y", "z"]
    gold = {"a", "b", "c"}
    assert recall_at_k(ranked, gold, 2) == pytest.approx(1 / 3)
    assert recall_at_k(ranked, gold, 5) == pytest.approx(2 / 3)
    assert not all_support_at_k(ranked, gold, 5)
    assert answer_scores("The Blue blue", ["blue"]) == (0.0, pytest.approx(2 / 3))


def test_unknown_and_duplicate_ranking() -> None:
    assert answer_scores("UNKNOWN", ["Oslo"]) == (0, 0)
    with pytest.raises(ValueError, match="unique"):
        recall_at_k(["a", "a"], {"a"}, 2)
