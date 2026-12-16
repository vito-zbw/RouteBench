"""Threshold-aware training labels and policy evaluation primitives."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

PLANS = ("dense", "iterative", "graph")


@dataclass(frozen=True)
class Observation:
    plan: str
    f1: float
    latency_ms: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    calls: int | None = None


def select_label(rows: Sequence[Observation], threshold: float = 0.5,
                 cost: str = "latency") -> str | None:
    """Return the cheapest qualifying plan; None means all plans failed quality."""
    if {row.plan for row in rows} != set(PLANS) or len(rows) != len(PLANS):
        raise ValueError("Exactly one observation per plan is required")
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1")

    def measured(row: Observation) -> float:
        if cost == "latency":
            value: float | int | None = row.latency_ms
        elif cost == "tokens":
            value = (row.input_tokens + row.output_tokens) if (
                row.input_tokens is not None and row.output_tokens is not None
            ) else None
        elif cost == "calls":
            value = row.calls
        else:
            raise ValueError("Unknown cost unit")
        if value is None or value < 0:
            raise ValueError("Missing or negative cost is not zero")
        return float(value)

    costs = {row.plan: measured(row) for row in rows}
    valid = [row for row in rows if row.f1 >= threshold]
    return min(valid, key=lambda row: (costs[row.plan], PLANS.index(row.plan))).plan if valid else None


def oracle(rows: Sequence[Observation], threshold: float = 0.5) -> str:
    selected = select_label(rows, threshold)
    if selected is not None:
        return selected
    by_plan: Mapping[str, Observation] = {row.plan: row for row in rows}
    return min(PLANS, key=lambda plan: (by_plan[plan].latency_ms, PLANS.index(plan)))
