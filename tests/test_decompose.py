"""Invented decomposition examples only."""

import pytest

from routebench.data.decompose import Step, resolve_steps


def test_full_integer_repeated_and_multiple_references() -> None:
    steps = [Step(1, "Who wrote River?", "Ada Lee", 7),
             Step(10, "Where was #1 born?", "Oslo", 3),
             Step(11, "Compare #10, #1 and #1", "Comparison", 2)]
    result = resolve_steps(steps)
    assert result[1].question == "Where was Ada Lee born?"
    assert result[2].question == "Compare Oslo, Ada Lee and Ada Lee"
    assert result[1].support_idx == 3


@pytest.mark.parametrize("question", ["Where was #10 born?", "Where was #2 born?", "#99"])
def test_missing_or_forward_reference(question: str) -> None:
    with pytest.raises(ValueError, match="reference"):
        resolve_steps([Step(1, question, "Ada", 7)])


def test_reject_duplicate_and_empty_answer() -> None:
    with pytest.raises(ValueError, match="Invalid"):
        resolve_steps([Step(1, "Who?", "Ada", 1), Step(1, "Again?", "Bob", 2)])
    with pytest.raises(ValueError, match="Invalid"):
        resolve_steps([Step(1, "Who?", " ", 1)])
