"""Hand-check labels and shared-build accounting."""

import pytest

from routebench.router import Observation, oracle, select_label
from routebench.workload import Build, first_strictly_cheaper, union_build_cost

ROWS = [Observation("dense", .49, 1), Observation("iterative", .50, 4),
        Observation("graph", .9, 6)]


def test_threshold_labels_and_all_fail() -> None:
    assert select_label(ROWS, .5) == "iterative"
    assert select_label(ROWS, .25) == "dense"
    assert select_label(ROWS, .75) == "graph"
    failing = [Observation(row.plan, 0, row.latency_ms) for row in ROWS]
    assert select_label(failing) is None
    assert oracle(failing) == "dense"
    with pytest.raises(ValueError, match="Missing"):
        select_label(ROWS, cost="tokens")


def test_shared_build_and_crossing() -> None:
    builds = {"shared": Build("shared", 10),
              "dense": Build("dense", 2, ("shared",)),
              "graph": Build("graph", 8, ("shared",))}
    assert union_build_cost(builds, ["dense", "graph"]) == 20
    assert first_strictly_cheaper(100, .8, 0, 1) == 501
    assert first_strictly_cheaper(100, 1, 0, 1) is None
