"""Resolve only prior, explicitly identified gold decomposition answers."""

import re
from dataclasses import dataclass

PLACEHOLDER = re.compile(r"#([0-9]+)")


@dataclass(frozen=True)
class Step:
    step_id: int
    question: str
    answer: str
    support_idx: int


@dataclass(frozen=True)
class ResolvedStep:
    step_id: int
    question: str
    answer: str
    support_idx: int


def resolve_steps(steps: list[Step]) -> list[ResolvedStep]:
    """Reject future/missing references; never use the parent answer for a child."""
    answers: dict[int, str] = {}
    resolved: list[ResolvedStep] = []
    for step in steps:
        if step.step_id in answers or step.step_id < 1 or not step.answer.strip():
            raise ValueError(f"Invalid or duplicate step {step.step_id}")
        if step.support_idx < 0:
            raise ValueError("Missing support paragraph index")

        def replace(match: re.Match[str], step_id: int = step.step_id) -> str:
            reference = int(match.group(1))
            if reference not in answers:
                raise ValueError(f"Missing or forward reference #{reference} in step {step_id}")
            return answers[reference]

        text = PLACEHOLDER.sub(replace, step.question)
        if "#" in text:
            raise ValueError(f"Dangling placeholder in step {step.step_id}")
        resolved.append(ResolvedStep(step.step_id, text, step.answer, step.support_idx))
        answers[step.step_id] = step.answer
    return resolved
