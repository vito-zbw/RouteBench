"""Export sanitized tables, workload scenarios and figures from the bounded runs."""
import argparse
import csv
import hashlib
import json
import math
import re
import sqlite3
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import mean, median

from routebench.workload import Build, first_strictly_cheaper, union_build_cost

PLANS = ("dense", "iterative", "graph")
NAMES = {"dense": "Dense", "iterative": "Iterative", "graph": "HippoRAG"}
COLORS = ("#2563a6", "#ac531d", "#18765a")


def chart(path, title, x_label, y_label, ticks, series, y_ticks):
    """Render small line charts with explicit numeric axes and an accessible title."""
    from xml.sax.saxutils import escape

    x_min, x_max = ticks[0][0], ticks[-1][0]
    y_min, y_max = y_ticks[0][0], y_ticks[-1][0]

    def x(v):
        return 82 + 563 * (v - x_min) / (x_max - x_min)

    def y(v):
        return 304 - 230 * (v - y_min) / (y_max - y_min)

    def label(px, py, value, size=14, anchor="middle"):
        return (f'<text x="{px}" y="{py}" text-anchor="{anchor}" '
                f'font-size="{size}">{escape(str(value))}</text>')

    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 682 414" role="img">',
             f'<title>{escape(title)}</title><rect width="682" height="414" fill="white"/>',
             '<g font-family="system-ui,sans-serif" fill="#172637">',
             label(24, 31, title, 21, "start"), label(82, 56, y_label, 13, "start")]
    for value, name in y_ticks:
        py = y(value)
        parts.extend((f'<path d="M82 {py}H645" stroke="#dce4ea"/>', label(74, py + 5, name, 12, "end")))
    for value, name in ticks:
        parts.append(label(x(value), 326, name, 12))
    parts.append(label(363, 354, x_label))
    for i, (name, points) in enumerate(series):
        color = COLORS[i]
        coords = " ".join(f"{x(a):.2f},{y(b):.2f}" for a, b in points)
        parts.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2.8"/>')
        parts.extend(f'<circle cx="{x(a):.2f}" cy="{y(b):.2f}" r="3.5" fill="{color}"/>'
                     for a, b in points)
        lx = 100 + i * 196
        parts.append(f'<circle cx="{lx}" cy="382" r="5" fill="{color}"/>')
        parts.append(label(lx + 12, 387, name, 13, "start"))
    path.write_text("\n".join([*parts, "</g></svg>"]) + "\n")


def export_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.artifacts.resolve()
    output = args.output
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    def read(path):
        return json.loads((root / path).read_bytes())

    metrics = ("recall2", "recall5", "f1", "em", "total_ms", "model_calls",
               "input_tokens", "output_tokens")
    full_path = "v1-bounded-full-01/scores.json"
    scores = read(full_path)
    qids = {r["qid"] for r in scores}
    assert len(qids) == 89 and len(scores) == len({(r["qid"], r["plan"]) for r in scores}) == 267
    assert all(r["failed_calls"] == 0 for r in scores)
    cohorts = {
        "all": scores,
        "derived_single": [r for r in scores if not r["qid"].endswith("/m")],
        "original_multi": [r for r in scores if r["qid"].endswith("/m")],
        **{s: [r for r in scores if r["split"] == s] for s in ("train", "validation", "test")},
        **{f"{n}hop": [r for r in scores if r["qid"].startswith(f"{n}hop")
                       and r["qid"].endswith("/m")] for n in (2, 3, 4)},
    }
    quality = []
    for name, rows in cohorts.items():
        for plan in PLANS:
            cells = [r for r in rows if r["plan"] == plan]
            quality.append({"cohort": name, "plan": plan, "queries": len(cells),
                            **{k: mean(r[k] for r in cells) for k in metrics},
                            "all_support5": mean(r["recall5"] == 1 for r in cells),
                            "total_calls": sum(r["model_calls"] for r in cells),
                            "total_input_tokens": sum(r["input_tokens"] for r in cells),
                            "total_output_tokens": sum(r["output_tokens"] for r in cells)})
    export_csv(output / "benchmark.csv", quality)
    paired = {(r["cohort"], r["plan"]): r for r in quality}

    sweep_path = "v1-bounded-sweep-01/sweep.json"
    sweep = read(sweep_path)
    sweep_rows = []
    for ef in (8, 16, 32, 64, 128, 256):
        group = [r for r in sweep["rows"] if r["ef"] == ef]
        reused = [r for r in group if r["reuse_historic_qa"]]
        assert {r["qid"] for r in group} == qids and len(group) == 89
        sweep_rows.append({"ef": ef, "queries": len(group), "qa_reused": len(reused),
                           "qa_missing": len(group) - len(reused),
                           "historical_f1_if_complete": mean(r["f1"] for r in reused)
                           if len(group) == len(reused) else None,
                           "median_search_us": median(r["search_us"] for r in group),
                           **{k: mean(r[k] for r in group) for k in
                              ("recall2", "recall5", "exact_overlap5")}})
    assert sweep_rows[3]["qa_reused"] == 89 and sweep["reload_parity"]
    export_csv(output / "dense-sweep.csv", sweep_rows)

    graph_root = root / "v1-bounded-graph-build-01"
    build_s = float(re.findall(r"^real (\S+)$", (graph_root / "build.stderr").read_text(), re.MULTILINE)[-1])
    graph_bytes = sum(p.stat().st_size for d in ("output", "data")
                      for p in (graph_root / d).rglob("*") if p.is_file())
    ledger = root / "v1-bounded-01/calls.sqlite"
    with sqlite3.connect(ledger.as_uri() + "?mode=ro", uri=True) as db:
        attempts = db.execute("SELECT status, elapsed_ms, input_tokens, output_tokens FROM attempts"
                              ).fetchall()
    assert all(a[2] is not None and a[3] is not None for a in attempts)
    extraction_s = sum(a[1] for a in attempts) / 1000
    extraction_tokens = sum(a[2] + a[3] for a in attempts)
    builds = {
        "dense": Build("dense", sweep["dense_build_s"]),
        "extraction": Build("extraction", extraction_s),
        "graph": Build("graph", build_s, ("extraction",)),
    }
    required = {"dense": ("dense",), "iterative": ("dense",), "graph": ("graph",)}
    workload = []
    for share in (i / 10 for i in range(11)):
        for plan in PLANS:
            single, multi = (paired[c, plan] for c in ("derived_single", "original_multi"))

            mix = {k: (1 - share) * single[k] + share * multi[k] for k in metrics}
            seconds = mix["total_ms"] / 1000
            tokens = mix["input_tokens"] + mix["output_tokens"]
            build = union_build_cost(builds, required[plan])
            start_tokens = extraction_tokens if plan == "graph" else 0
            for n in (10 ** power for power in range(8)):
                workload.append({"multi_share": share, "plan": plan, "requests": n,
                                 "f1": mix["f1"], "online_s_per_query": seconds,
                                 "online_tokens_per_query": tokens, "build_s_accounted": build,
                                 "build_llm_tokens": start_tokens, "total_s_accounted": build + n * seconds,
                                 "total_llm_tokens": start_tokens + n * tokens})
    export_csv(output / "workload.csv", workload)

    crossings = []
    for share in (i / 10 for i in range(11)):
        rows = {r["plan"]: r for r in workload if r["multi_share"] == share and r["requests"] == 1}
        for a, b in combinations(PLANS, 2):
            for unit, intercept, slope in (
                ("seconds", "build_s_accounted", "online_s_per_query"),
                ("llm_tokens", "build_llm_tokens", "online_tokens_per_query"),
            ):
                ra, rb = rows[a], rows[b]
                build_delta = ra[intercept] - rb[intercept]
                slope_delta = rb[slope] - ra[slope]
                tie = build_delta / slope_delta if slope_delta else None
                winner_after = min((a, b), key=lambda p: rows[p][slope]) if slope_delta else None
                crosses = tie is not None and tie > 0
                winner_before = min((a, b), key=lambda p: rows[p][intercept]) if build_delta else None
                if not crosses and winner_before is None:
                    winner_before = winner_after
                higher, lower = (ra, rb) if slope_delta > 0 else (rb, ra)
                crossings.append({
                    "multi_share": share, "unit": unit, "plan_a": a, "plan_b": b,
                    "tie_requests": tie if crosses else None,
                    "first_strictly_cheaper_after_tie": first_strictly_cheaper(
                        higher[intercept], higher[slope], lower[intercept], lower[slope]
                    ) if crosses else None,
                    "cheaper_before_tie_or_throughout": winner_before,
                    "cheaper_after_tie": winner_after if crosses else None,
                    "f1_a": ra["f1"], "f1_b": rb["f1"],
                })
    export_csv(output / "crossings.csv", crossings)

    training = read("v1-bounded-router-01/results.json")
    live = read("v1-bounded-router-live-01/summary.json")
    router_rows = [{"policy": key, **{k: r[k] for k in
                   ("f1", "em", "ms", "overhead_ms", "calls", "input", "output")}}
                   for key, r in training["test"].items()]
    export_csv(output / "router-test.csv", router_rows)
    assert training["policy_sha256"] == live["policy_sha256"]
    audit_paths = (full_path, sweep_path, "v1-bounded-router-01/policy.json",
                   "v1-bounded-router-01/results.json", "v1-bounded-router-live-01/summary.json")
    prep = read("musique-v1-prefix25/data_manifest.json")
    extraction = read("v1-bounded-01/inputs.json")
    saved = {
        "scope": {"parents": 25, "passages": 399, "queries": 89, "cells": 267,
                  "split_counts": dict(Counter(r["split"] for r in scores if r["plan"] == "dense"))},
        "upstream_sha": extraction["upstream"], "model_digest": live["model_digest"],
        "policy_sha256": live["policy_sha256"], "prepared_inputs": prep["outputs"],
        "run_artifact_sha256": {p: hashlib.sha256((root / p).read_bytes()).hexdigest()
                                for p in audit_paths},
        "build": {"dense_s": sweep["dense_build_s"], "dense_index_bytes": sweep["index_bytes"],
                  "graph_rebuild_s": build_s, "graph_files_bytes": graph_bytes,
                  "extraction_recorded_rpc_s": extraction_s,
                  "extraction_attempts": len(attempts),
                  "extraction_failed_attempts": sum(a[0] != "ok" for a in attempts),
                  "extraction_input_tokens": sum(a[2] for a in attempts),
                  "extraction_output_tokens": sum(a[3] for a in attempts),
                  "router_index_union_s_accounted": union_build_cost(builds, ("dense", "graph")),
                  "train_matrix_online_s": sum(r["total_ms"] for r in cohorts["train"]) / 1000,
                  "train_matrix_llm_tokens": sum(r["input_tokens"] + r["output_tokens"]
                                                 for r in cohorts["train"])},
        "live": {"queries": live["queries"], "means": live["means"],
                 "same_answers": sum(r["same_raw_answer"] for r in live["per_query"]),
                 "same_rankings": sum(r["same_ranking"] for r in live["per_query"]),
                 "calls": live["calls"], "failed_calls": live["failed_calls"]},
    }
    (output / "manifest.json").write_text(json.dumps(saved, indent=2) + "\n")

    chart(figures / "quality.svg", "Answer quality by query type", "Query cohort", "Mean answer F1 (%)",
          [(0, "All 89"), (1, "Derived single-hop"), (2, "Original multi-hop")],
          [(NAMES[p], [(i, paired[c, p]["f1"] * 100) for i, c in
                       enumerate(("all", "derived_single", "original_multi"))]) for p in PLANS],
          [(i, i) for i in range(0, 61, 15)])
    chart(figures / "search-effort.svg", "Dense retrieval versus HNSW effort",
          "HNSW ef (powers of two)", "Mean overlap or recall (%)",
          [(i, r["ef"]) for i, r in enumerate(sweep_rows)],
          [("Exact top-5 overlap", [(i, 100 * r["exact_overlap5"]) for i, r in enumerate(sweep_rows)]),
           ("Gold Recall@5", [(i, 100 * r["recall5"]) for i, r in enumerate(sweep_rows)])],
          [(i, i) for i in range(75, 101, 5)])
    chart(figures / "router.svg", "Held-out policies", "Mean seconds per query", "Mean answer F1 (%)",
          [(i, i) for i in range(7)],
          [(name, [(rr["ms"] / 1000, rr["f1"] * 100) for rr in router_rows if rr["policy"] in keys])
           for name, keys in (("Fixed dense / graph", ("dense", "graph")),
                              ("Learned router", ("0.5:latency",)), ("Oracle", ("oracle",)))],
          [(i, i) for i in range(60, 91, 10)])
    chart(figures / "workload.svg", "Accounted compute at 30% multi-hop",
          "Number of requests (log scale)", "Compute seconds (log scale)",
          [(i, f"10^{i}") for i in range(8)],
          [(NAMES[p], [(i, math.log10(r["total_s_accounted"])) for i, r in enumerate(
              r for r in workload if r["plan"] == p and r["multi_share"] == 0.3)]) for p in PLANS],
          [(i, f"10^{i}") for i in range(1, 9)])


if __name__ == "__main__":
    main()
