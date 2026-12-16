"""Offline evaluation; callers must keep gold outside retriever inputs."""

import re
import string
from collections import Counter
from collections.abc import Sequence


def recall_at_k(ranked_ids: Sequence[str], support_ids: set[str], k: int) -> float:
    if not support_ids:
        raise ValueError("Gold support set cannot be empty")
    if k < 1 or len(set(ranked_ids)) != len(ranked_ids):
        raise ValueError("k must be positive and ranked IDs unique")
    return len(set(ranked_ids[:k]) & support_ids) / len(support_ids)


def all_support_at_k(ranked_ids: Sequence[str], support_ids: set[str], k: int) -> bool:
    if not support_ids:
        raise ValueError("Gold support set cannot be empty")
    return support_ids.issubset(ranked_ids[:k])


def normalize_answer(text: str) -> str:
    lowered = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", lowered).split())


def answer_scores(prediction: str, aliases: Sequence[str]) -> tuple[float, float]:
    if not aliases:
        raise ValueError("At least one gold answer is required")
    predicted = normalize_answer(prediction)
    if not predicted or predicted == "unknown":
        return 0.0, 0.0
    exact = 0.0
    f1 = 0.0
    for alias in aliases:
        gold = normalize_answer(alias)
        if not gold:
            raise ValueError("Empty normalized gold answer")
        exact = max(exact, float(predicted == gold))
        overlap = sum((Counter(predicted.split()) & Counter(gold.split())).values())
        f1 = max(f1, 2 * overlap / (len(predicted.split()) + len(gold.split())))
    return exact, f1
