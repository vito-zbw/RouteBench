"""Raw inner product and stable PID ordering."""

import pytest

from routebench.retrieval.dense import exact_top_k


def test_dot_product_differs_from_cosine_and_ties_are_stable() -> None:
    vectors = {"z": [2.0, 0.0], "a": [2.0, 0.0], "c": [0.0, 1.0]}
    assert exact_top_k(vectors, [1.0, 0.0], 3) == [
        ("a", 2.0), ("z", 2.0), ("c", 0.0)
    ]
    with pytest.raises(ValueError, match="dimensions"):
        exact_top_k(vectors, [1.0], 2)
