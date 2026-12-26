"""Workload and break-even analysis (RQ3) for one finished run's results folder.

Adapted from the bounded pilot's export (scripts/export_bounded_report.py) so that it
reads the files collect.sh copies to results/<run>/: scores.json, extraction_costs.json,
graph_build.json, sweep.json and, if present, a router results file with per-question
decisions (router-v2-results.json). Nothing is rerun; no GPU or model is needed.

Cost model (the outline's): total = construction + volume x mean cost per question, at a
given share of multi-hop questions. Dense and iterative need the dense index; graph needs
extraction plus the graph build; a routed system pays for every index it can choose.
Costs are in accounted seconds (extraction counts the summed time of its model calls) and,
separately, in LLM tokens. Writes workload.csv, crossings.csv and workload.json.
"""
import argparse
import csv
import json
import sys
from itertools import combinations
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from routebench.workload import Build, first_strictly_cheaper, union_build_cost

PLANS = ("dense", "iterative", "graph")
SHARES = tuple(i / 10 for i in range(11))
VOLUMES = tuple(10 ** power for power in range(8))
REQUIRED = {"dense": ("dense",), "iterative": ("dense",), "graph": ("graph",),
            "router": ("dense", "graph")}


def per_kind(rows: list[dict]) -> dict[str, dict[str, float]]:
    """Mean F1, seconds and LLM tokens per question, by question kind."""
    out = {}
    for kind in ("single", "multi"):
        group = [r for r in rows if r["kind"] == kind]
        if not group:
            raise ValueError(f"No {kind} questions")
        out[kind] = {"f1": mean(r["f1"] for r in group),
                     "seconds": mean(r["total_ms"] for r in group) / 1000,
                     "tokens": mean(r["input_tokens"] + r["output_tokens"] for r in group),
                     "n": len(group)}
    return out


def export_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True, help="results/<run> folder")
    parser.add_argument("--router", default="router-v2-results.json",
                        help="router results file with per-question decisions, if any")
    parser.add_argument("--policy", default="0.5:latency", help="routed policy to cost")
    parser.add_argument("--output", type=Path, help="default: <results>/workload")
    args = parser.parse_args()
    folder = args.results
    output = args.output or folder / "workload"
    output.mkdir(parents=True, exist_ok=True)

    scores = json.loads((folder / "scores.json").read_bytes())
    extraction = json.loads((folder / "extraction_costs.json").read_bytes())
    graph_s = float(json.loads((folder / "graph_build.json").read_bytes())["graph_build_seconds"])
    sweep = json.loads((folder / "sweep.json").read_bytes())
    builds = {
        "dense": Build("dense", sweep["dense_build_s"]),
        "extraction": Build("extraction", extraction["seconds"]),
        "graph": Build("graph", graph_s, ("extraction",)),
    }
    build_tokens = {"dense": 0, "iterative": 0, "graph": 0, "router": 0}
    build_tokens["graph"] = build_tokens["router"] = (extraction["input_tokens"]
                                                     + extraction["output_tokens"])

    # Per-question costs for every fixed plan, on all questions and on the test split
    # (the routed system can only be measured on test, so compare like with like there).
    by_plan = {p: [r for r in scores if r["plan"] == p] for p in PLANS}
    populations = {"all": {p: per_kind(rows) for p, rows in by_plan.items()},
                   "test": {p: per_kind([r for r in rows if r["split"] == "test"])
                            for p, rows in by_plan.items()}}
    router_note = None
    router_path = folder / args.router
    if router_path.exists():
        routed = json.loads(router_path.read_bytes())
        decisions = routed.get("decisions", {}).get(args.policy)
        if decisions:
            cells = {(r["qid"], r["plan"]): r for r in scores}
            rows = [cells[qid, plan] for qid, plan in decisions.items()]
            overhead_ms = routed["test"][args.policy].get("overhead_ms", 0.0)
            populations["test"]["router"] = per_kind(
                [{**r, "total_ms": r["total_ms"] + overhead_ms} for r in rows])
        else:
            router_note = f"{router_path.name} has no per-question decisions for {args.policy}"
    else:
        router_note = f"no {router_path.name}; run cluster/4_router.sbatch to include the router"

    workload, crossings = [], []
    for population, plans in populations.items():
        for share in SHARES:
            line = {}
            for plan, kinds in plans.items():
                mix = {k: (1 - share) * kinds["single"][k] + share * kinds["multi"][k]
                       for k in ("f1", "seconds", "tokens")}
                build_s = union_build_cost(builds, REQUIRED[plan])
                line[plan] = {"build_s": build_s, "seconds": mix["seconds"],
                              "build_tokens": build_tokens[plan], "tokens": mix["tokens"],
                              "f1": mix["f1"]}
                for n in VOLUMES:
                    workload.append({
                        "population": population, "multi_share": share, "plan": plan,
                        "requests": n, "f1": mix["f1"], "online_s_per_query": mix["seconds"],
                        "online_tokens_per_query": mix["tokens"], "build_s_accounted": build_s,
                        "build_llm_tokens": build_tokens[plan],
                        "total_s_accounted": build_s + n * mix["seconds"],
                        "total_llm_tokens": build_tokens[plan] + n * mix["tokens"]})
            for a, b in combinations(line, 2):
                for unit, intercept, slope in (("seconds", "build_s", "seconds"),
                                               ("llm_tokens", "build_tokens", "tokens")):
                    ra, rb = line[a], line[b]
                    build_delta = ra[intercept] - rb[intercept]
                    slope_delta = rb[slope] - ra[slope]
                    tie = build_delta / slope_delta if slope_delta else None
                    crosses = tie is not None and tie > 0
                    after = min((a, b), key=lambda p: line[p][slope]) if slope_delta else None
                    before = (min((a, b), key=lambda p: line[p][intercept]) if build_delta
                              else after)
                    higher, lower = (ra, rb) if slope_delta > 0 else (rb, ra)
                    crossings.append({
                        "population": population, "multi_share": share, "unit": unit,
                        "plan_a": a, "plan_b": b,
                        "tie_requests": tie if crosses else None,
                        "first_strictly_cheaper_after_tie": first_strictly_cheaper(
                            higher[intercept], higher[slope], lower[intercept], lower[slope]
                        ) if crosses else None,
                        "cheaper_before_tie_or_throughout": before,
                        "cheaper_after_tie": after if crosses else None,
                        "f1_a": ra["f1"], "f1_b": rb["f1"]})
    export_csv(output / "workload.csv", workload)
    export_csv(output / "crossings.csv", crossings)
    summary = {
        "builds_s": {name: build.seconds for name, build in builds.items()},
        "build_s_by_plan": {p: union_build_cost(builds, REQUIRED[p]) for p in REQUIRED},
        "build_llm_tokens_graph": build_tokens["graph"],
        "per_question": populations,
        "router_policy": args.policy if "router" in populations["test"] else None,
        "router_note": router_note,
    }
    (output / "workload.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
