"""Small deterministic inner-product oracle for ANN parity fixtures."""

from collections.abc import Mapping, Sequence
from math import isfinite


def exact_top_k(vectors: Mapping[str, Sequence[float]], query: Sequence[float],
                k: int) -> list[tuple[str, float]]:
    """Rank raw dot products; use only for fixtures or explicit exact comparisons."""
    if k < 1 or not query:
        raise ValueError("k and query must be nonempty")
    scored: list[tuple[str, float]] = []
    for pid, vector in vectors.items():
        if len(vector) != len(query):
            raise ValueError("Vector dimensions differ")
        score = sum(a * b for a, b in zip(vector, query, strict=True))
        if not isfinite(score):
            raise ValueError("Nonfinite dot product")
        scored.append((pid, score))
    return sorted(scored, key=lambda item: (-item[1], item[0]))[:k]
