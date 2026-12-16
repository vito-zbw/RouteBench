"""Analytic workload accounting with shared build dependencies."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Build:
    name: str
    seconds: float
    dependencies: tuple[str, ...] = ()


def union_build_cost(builds: Mapping[str, Build], selected: Sequence[str]) -> float:
    visited: set[str] = set()

    def visit(name: str) -> float:
        if name in visited:
            return 0.0
        if name not in builds:
            raise ValueError(f"Unknown build: {name}")
        visited.add(name)
        item = builds[name]
        if item.seconds < 0:
            raise ValueError("Negative build cost")
        return item.seconds + sum(visit(dependency) for dependency in item.dependencies)

    return sum(visit(name) for name in selected)


def first_strictly_cheaper(build_a: float, query_a: float,
                           build_b: float, query_b: float) -> int | None:
    """First nonnegative integer N where A costs strictly less than B."""
    if any(value < 0 for value in (build_a, query_a, build_b, query_b)):
        raise ValueError("Costs must be nonnegative")
    if build_a < build_b:
        return 0
    if query_a >= query_b:
        return None
    tie = (build_a - build_b) / (query_b - query_a)
    return int(tie) + 1
