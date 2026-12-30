"""Recompute the paper's result tables from the saved results of the three final runs.

    uv run --no-project --with numpy python paper/make_tables.py            # print as Markdown
    uv run --no-project --with numpy python paper/make_tables.py --check    # integrity checks only

Needs only NumPy and the files in paper/results/: no GPU, model or dataset.
Intervals are 95% bootstrap intervals that resample multi-hop questions together with
their single-hop parts: 10,000 draws for the fixed plans, drawn afresh here, so an
interval's ends can differ from the printed ones by up to 0.002; the router's intervals (2,000
draws) are read from the router results, where scripts/train_router.py stored them.
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PLANS = ("dense", "iterative", "graph")
# Name, results folder and router files of each run.
RUNS = (("MuSiQue, Qwen", "musique-full-02-r4", "router"),
        ("MuSiQue, Llama", "musique-full-01-llama3.1-8b-r3", "router"),
        ("2Wiki, Qwen", "2wiki-full-01-r1", "router-v2"))
PUBLISHED = {"MuSiQue": {"dense": "34.8 / 46.6", "iterative": "39.1 / 52.2", "graph": "41.0 / 52.1"},
             "2Wiki": {"dense": "46.6 / 57.5", "iterative": "51.6 / 63.8", "graph": "71.5 / 89.5"}}
POLICIES = (("Length heuristic", "heuristic"), ("Main router", "0.5:latency"),
            ("F1 threshold 0.25", "0.25:latency"), ("F1 threshold 0.75", "0.75:latency"),
            ("cost in tokens", "0.5:tokens"), ("cost in model calls", "0.5:calls"),
            ("Oracle", "oracle"))


class Run:
    def __init__(self, name: str, folder: str, router: str) -> None:
        self.name, self.path = name, HERE / "results" / folder
        self.scores = self.load("scores.json")
        self.router = self.load(f"{router}-results.json")
        self.sweep, self.extraction = self.load("sweep.json"), self.load("extraction_costs.json")
        self.graph_s = self.load("graph_build.json")["graph_build_seconds"]
        self.cell = {(r["qid"], r["plan"]): r for r in self.scores}
        self.question = {r["qid"]: r for r in self.scores if r["plan"] == "dense"}
        if len(self.cell) != len(self.scores) or len(self.scores) != 3 * len(self.question):
            raise SystemExit(f"{name}: every question needs exactly one row per plan")
        digest = hashlib.sha256((self.path / "scores.json").read_bytes()).hexdigest()
        if digest != self.router["scores_sha256"]:
            raise SystemExit(f"{name}: the router was not trained on this scores.json")
        digest = hashlib.sha256((self.path / f"{router}-policy.json").read_bytes()).hexdigest()
        if digest != self.router["policy_sha256"]:
            raise SystemExit(f"{name}: the router results belong to another policy file")

    def load(self, file: str):
        return json.loads((self.path / file).read_text())

    def pick(self, kind: str = "all", hops: int = 0, split: str = "") -> list[str]:
        return [q for q, r in self.question.items()
                if kind in ("all", r["kind"]) and hops in (0, r["hop_count"])
                and split in ("", r["split"])]

    def mean(self, qids: list[str], plan: str, key: str) -> float:
        return float(np.mean([float(self.cell[q, plan][key]) for q in qids]))

    def difference(self, qids: list[str], a: str, b: str) -> str:
        delta = np.array([self.cell[q, a]["f1"] - self.cell[q, b]["f1"] for q in qids])
        parents, index = np.unique([self.question[q]["parent_id"] for q in qids],
                                   return_inverse=True)
        total, count = np.bincount(index, delta), np.bincount(index)
        n = len(parents)
        draws = np.random.default_rng(42).multinomial(n, np.ones(n) / n, size=10_000)
        low, high = np.percentile((draws @ total) / (draws @ count), [2.5, 97.5])
        return f"{delta.mean():+.3f} [{low:+.3f}, {high:+.3f}]"

    def policy(self, name: str, qids: list[str]) -> tuple[float, float]:
        """Mean F1 and seconds of a policy; a routed policy also pays its own overhead."""
        if name in PLANS:
            choice, extra = dict.fromkeys(qids, name), 0.0
        else:
            choice = self.router["decisions"][name]
            extra = self.router["test"][name]["overhead_ms"]
        rows = [self.cell[q, choice[q]] for q in qids]
        return (float(np.mean([r["f1"] for r in rows])),
                (float(np.mean([r["total_ms"] for r in rows])) + extra) / 1000)


def show(title: str, head: list[str], rows: list[list]) -> None:
    print(f"\n### {title}\n\n| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for row in rows:
        print("| " + " | ".join(str(c) for c in row) + " |")


def quality(runs: list[Run]) -> None:
    rows = []
    for run in runs:
        for label, kind, hops in (("all", "all", 0), ("single-hop", "single", 0),
                                  ("multi-hop", "multi", 0), ("2-hop", "multi", 2),
                                  ("3-hop", "multi", 3), ("4-hop", "multi", 4)):
            q = run.pick(kind, hops)
            if q:
                rows.append([f"{run.name}: {label}", len(q)]
                            + [f"{run.mean(q, p, 'f1'):.3f}" for p in PLANS]
                            + [f"{run.mean(q, p, 'em'):.3f}" for p in PLANS]
                            + [f"{100 * run.mean(q, p, 'recall5'):.1f}" for p in PLANS]
                            + [run.difference(q, a, b) for a, b in
                               (("graph", "dense"), ("iterative", "dense"), ("graph", "iterative"))])
    show("Answer and retrieval quality", ["Questions", "n", "F1 D", "F1 I", "F1 G", "EM D", "EM I",
         "EM G", "R@5 D", "R@5 I", "R@5 G", "Graph - dense", "Iterative - dense",
         "Graph - iterative"], rows)


def published(runs: list[Run]) -> None:
    rows = [[run.name, p] + [" / ".join(f"{100 * run.mean(run.pick('multi'), p, k):.1f}"
                                        for k in ("recall2", "recall5")),
                             PUBLISHED[run.name.split(",")[0]][p]] for run in runs for p in PLANS]
    show("Multi-hop recall@2 / recall@5 against HippoRAG's published values (Contriever)",
         ["Run", "Plan", "Ours", "Published"], rows)


def cost(runs: list[Run]) -> None:
    rows = []
    for run in runs:
        q, multi, test = run.pick(), run.pick("multi"), run.pick(split="test")
        build = {"dense": (f"{run.sweep['dense_build_s']:.0f} s", 0), "iterative": (0, 0),
                 "graph": (f"{(run.extraction['seconds'] + run.graph_s) / 3600:.1f} h",
                           f"{(run.extraction['input_tokens'] + run.extraction['output_tokens']) / 1e6:.1f}")}
        for p in PLANS:
            full = [x for x in multi if run.cell[x, p]["all_support5"]]
            part = [x for x in multi if not run.cell[x, p]["all_support5"]]
            rows.append([run.name, p, f"{run.mean(q, p, 'total_ms') / 1000:.2f}",
                         f"{run.mean(q, p, 'input_tokens') + run.mean(q, p, 'output_tokens'):,.0f}",
                         f"{run.mean(test, p, 'model_calls'):.2f}", *build[p],
                         f"{100 * len(full) / len(multi):.1f}", f"{run.mean(full, p, 'f1'):.3f}",
                         f"{run.mean(part, p, 'f1'):.3f}"])
    show("Cost per question, construction cost and evidence on multi-hop questions",
         ["Run", "Plan", "Seconds", "Tokens", "Model calls (test)", "Build time",
          "Build tokens (M)", "Complete %", "F1 if complete", "F1 if incomplete"], rows)


def sweep(runs: list[Run]) -> None:
    rows = []
    for run in (runs[0], runs[2]):   # dense retrieval does not depend on the language model
        for kind in ("multi", "single", ""):
            line = [run.name.split(",")[0], {"multi": "multi-hop recall@5 (%)", "": "median time (ms)",
                                             "single": "single-hop recall@5 (%)"}[kind]]
            for ef in (8, 16, 32, 64, 128, 256):
                found = [r for r in run.sweep["rows"] if r["ef"] == ef
                         and kind in ("", run.question[r["qid"]]["kind"])]
                # the tiny offset rounds exact halves up, as in the paper
                line.append(f"{100 * np.mean([r['recall5'] for r in found]) + 1e-9:.1f}" if kind
                            else f"{np.median([r['search_us'] for r in found]) / 1000:.2f}")
            exact = np.median([r["exact_search_us"] for r in run.sweep["rows"]]) / 1000
            rows.append(line + ["-" if kind else f"{exact:.2f}"])
    show("Dense retrieval by search effort (efSearch)",
         ["Dataset", "Measure", "8", "16", "32", "64", "128", "256", "Exact"], rows)


def router(runs: list[Run]) -> None:
    policies = [(f"Always {p}", p) for p in PLANS] + list(POLICIES)
    for title, kind in (("test questions", "all"), ("single-hop test questions", "single"),
                        ("multi-hop test questions", "multi")):
        show(f"Routing policies on the {title}: F1 / seconds", ["Policy", *(r.name for r in runs)],
             [[label] + ["{:.3f} / {:.2f}".format(*r.policy(key, r.pick(kind, split="test")))
                         for r in runs] for label, key in policies])
    rows = []
    for label, key in POLICIES[:-1]:
        for p in PLANS:
            line = [label, p]
            for run in runs:
                v = run.router["test"][key]["versus"][p]
                line.append("{:+.3f} [{:+.3f}, {:+.3f}]".format(v["f1_delta"], *v["f1_delta_ci"]))
            rows.append(line)
    show("F1 of each routed policy minus each fixed plan, test questions",
         ["Policy", "Minus", *(r.name for r in runs)], rows)
    rows = []
    for run in runs:
        labels = Counter()
        for q in run.pick(split="train"):
            good = [p for p in PLANS if run.cell[q, p]["f1"] >= 0.5]
            labels[min(good, key=lambda p, q=q: run.cell[q, p]["total_ms"]) if good else None] += 1
        rows.append([run.name, "training labels", *(labels[p] for p in PLANS), labels[None]])
        for label, key, kind in (("router, single-hop", "0.5:latency", "single"),
                                 ("router, multi-hop", "0.5:latency", "multi"),
                                 ("length heuristic", "heuristic", "all"), ("oracle", "oracle", "all")):
            c = Counter(run.router["decisions"][key][q] for q in run.pick(kind, split="test"))
            rows.append([run.name, label, *(c[p] for p in PLANS), ""])
    show("Questions assigned to each plan", ["Run", "Policy", "D", "I", "G", "No label"], rows)


def overlap(runs: list[Run]) -> None:
    table = {}
    for run in runs:
        for q, r in run.question.items():
            good = tuple(p for p in PLANS if run.cell[q, p]["f1"] >= 0.5)
            table.setdefault(good, Counter())[run.name, r["kind"]] += 1
    show("Questions answered (F1 >= 0.5) by each combination of plans",
         ["Successful plans", *(f"{r.name}: {k}" for r in runs for k in ("single", "multi"))],
         [[" + ".join(good) or "none", *(table[good][r.name, k] for r in runs
           for k in ("single", "multi"))] for good in sorted(table, key=lambda g: (len(g), g))])


def break_even(runs: list[Run]) -> None:
    rows = []
    for run in runs:
        dense = run.sweep["dense_build_s"]
        graph = run.extraction["seconds"] + run.graph_s
        tokens = run.extraction["input_tokens"] + run.extraction["output_tokens"]
        both = dense + graph

        def cross(gap: float, slow: str, fast: str, split: str, unit: str = "s", run=run) -> str:
            out = []
            for kind in ("single", "multi"):
                q = run.pick(kind, split=split)
                if unit == "s":
                    saving = run.policy(slow, q)[1] - run.policy(fast, q)[1]
                else:
                    saving = sum(s * run.mean(q, p, k) for s, p in ((1, slow), (-1, fast))
                                 for k in ("input_tokens", "output_tokens"))
                out.append(f"{gap / saving:,.0f}" if saving > 0 else "never")
            return " to ".join(out)

        rows += [[run.name, "graph vs iterative, time", cross(graph - dense, "iterative", "graph", "")],
                 [run.name, "graph vs iterative, tokens", cross(tokens, "iterative", "graph", "", "t")],
                 [run.name, "router vs graph, time", cross(both - graph, "graph", "0.5:latency", "test")],
                 [run.name, "router vs iterative, time",
                  cross(both - dense, "iterative", "0.5:latency", "test")]]
    show("Break-even volume in questions, entirely single-hop to entirely multi-hop",
         ["Run", "First plan becomes cheaper than the second", "Questions"], rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="only verify the saved results")
    args = parser.parse_args()
    runs = [Run(*r) for r in RUNS]
    print("Results verified:", ", ".join(f"{r.name} ({len(r.question):,} questions)" for r in runs))
    if not args.check:
        for table in (quality, published, cost, sweep, router, overlap, break_even):
            table(runs)


if __name__ == "__main__":
    main()
