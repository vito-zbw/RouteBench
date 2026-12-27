"""Train, freeze and evaluate the routers against a completed paired matrix.

Validation selects every policy, which is hashed and saved before any test row
is read. Works for any prepared cohort produced by run_matrix.py.
"""
import argparse
import hashlib
import json
from collections import Counter
from itertools import combinations, product
from pathlib import Path
from time import perf_counter_ns
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from transformers import AutoModel, AutoTokenizer

from routebench.retrieval.contriever import (
    CONTRIEVER,
    REVISION,
    DenseIndex,
    default_device,
    local_only,
)
from routebench.router import PLANS, Observation, oracle, select_label


def fit(x: np.ndarray, labels: list[str], c: float, balanced: bool) -> dict[str, Any]:
    classes, y, counts = np.unique(labels, return_inverse=True, return_counts=True)
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale == 0] = 1
    z = np.column_stack(((x - center) / scale, np.ones(len(x))))
    weights = len(y) / (len(classes) * counts[y]) if balanced else np.ones(len(y))
    target = np.eye(len(classes))[y]
    shape = (z.shape[1], len(classes))

    def objective(flat: np.ndarray) -> tuple[float, np.ndarray]:
        coef = flat.reshape(shape)
        logits = z @ coef
        log_prob = logits - logsumexp(logits, axis=1, keepdims=True)
        loss = -(target * log_prob * weights[:, None]).sum()
        gradient = z.T @ ((np.exp(log_prob) - target) * weights[:, None])
        gradient[:-1] += coef[:-1] / c
        return float(loss + (coef[:-1] ** 2).sum() / (2 * c)), gradient.ravel()

    result = minimize(objective, np.zeros(np.prod(shape)), jac=True, method="L-BFGS-B",
                      options={"maxiter": 20000, "gtol": 1e-8, "ftol": 1e-12})
    # With weak regularization (large c) and nearly separable classes the loss keeps
    # creeping down, so the iteration cap can be reached. The model is still the same
    # deterministic fit and is judged on validation like every other candidate, so keep
    # it and record that it stopped at the cap. Any other optimizer failure is an error.
    capped = not result.success and "ITERATIONS" in str(result.message).upper()
    if not result.success and not capped:
        raise RuntimeError(str(result.message))
    return {"classes": classes.tolist(), "center": center.tolist(), "scale": scale.tolist(),
                "coef": result.x.reshape(shape).tolist(), "c": c, "balanced": balanced,
                "converged": not capped, "iterations": int(result.nit)}


def predict(model: dict[str, Any], x: np.ndarray) -> str:
    if "constant" in model:
        return model["constant"]
    z = (x - model["center"]) / model["scale"]
    return model["classes"][np.argmax(np.append(z, 1) @ np.asarray(model["coef"]))]


def summary(rows: list[dict[str, Any]], overhead: list[float]) -> dict[str, Any]:
    return {
        "f1": float(np.mean([r["f1"] for r in rows])),
        "em": float(np.mean([r["em"] for r in rows])),
        "ms": float(np.mean([r["total_ms"] + t for r, t in zip(rows, overhead, strict=True)])),
        "overhead_ms": float(np.mean(overhead)),
        "calls": float(np.mean([r["model_calls"] for r in rows])),
        "input": float(np.mean([r["input_tokens"] for r in rows])),
        "output": float(np.mean([r["output_tokens"] for r in rows])),
        "choices": dict(Counter(r["plan"] for r in rows)),
    }


def choose(candidates: list[tuple[Any, dict[str, Any]]], baseline: float) -> tuple[Any, dict]:
    eligible = [item for item in candidates if item[1]["f1"] >= baseline - 0.01 - 1e-12]
    if eligible:
        return min(eligible, key=lambda item: (item[1]["ms"], -item[1]["f1"]))
    return min(candidates, key=lambda item: (-item[1]["f1"], item[1]["ms"]))


def decide(cuts: Any, plans: Any, length: int) -> str:
    return plans[int(np.searchsorted(cuts, length, side="right"))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir()
    manifest = json.loads((args.prepared / "data_manifest.json").read_bytes())

    def prepared(name: str) -> Any:
        data = (args.prepared / name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == manifest["outputs"][name]
        return json.loads(data)

    split = prepared("split.json")["parents"]
    queries = prepared("queries.json")
    groups = {s: [q for q in queries if split[q["parent_id"]] == s]
              for s in ("train", "validation", "test")}
    print(json.dumps({split: len(group) for split, group in groups.items()}), flush=True)
    scores_bytes = args.scores.read_bytes()
    # Stream each row as text until its split is eligible for evaluation.
    score_text = scores_bytes.decode()
    decoder = json.JSONDecoder()

    def matrix(split_name: str) -> dict:
        rows = {}
        for chunk in score_text.strip()[1:-1].split("\n  {")[1:]:
            row_text = "{" + chunk
            if f'"split": "{split_name}"' in row_text:
                row, _ = decoder.raw_decode(row_text)
                rows[row["qid"], row["plan"]] = row
        assert set(rows) == {(q["qid"], p) for q in groups[split_name] for p in PLANS}
        return rows

    def observations(rows: dict, q: dict) -> list[Observation]:
        cells = [rows[q["qid"], p] for p in PLANS]
        return [Observation(r["plan"], r["f1"], r["total_ms"], r["input_tokens"],
                            r["output_tokens"], r["model_calls"]) for r in cells]

    # Reuse the benchmark's exact encoding method without building a passage index.
    encoder = object.__new__(DenseIndex)
    encoder.device = default_device()
    encoder.tokenizer = AutoTokenizer.from_pretrained(
        CONTRIEVER, revision=REVISION, local_files_only=local_only())
    encoder.model = AutoModel.from_pretrained(
        CONTRIEVER, revision=REVISION, local_files_only=local_only()).eval().to(encoder.device)

    def features(q: dict) -> tuple[np.ndarray, float]:
        start = perf_counter_ns()
        x = np.append(encoder.encode([q["text"]])[0], len(q["text"].split()))
        return x, (perf_counter_ns() - start) / 1e6

    def evaluate(rows: dict, group: list[dict], decisions: list[str], times: list[float]) -> dict:
        return summary([rows[q["qid"], p] for q, p in zip(group, decisions, strict=True)], times)

    train, val = groups["train"], groups["validation"]
    train_rows, val_rows = matrix("train"), matrix("validation")
    features(train[0])
    xt = np.stack([features(q)[0] for q in train])
    xv = [features(q) for q in val]
    fixed = {p: evaluate(val_rows, val, [p] * len(val), [0.] * len(val)) for p in PLANS}
    reference = min(PLANS, key=lambda p: (-fixed[p]["f1"], fixed[p]["ms"]))
    baseline = fixed[reference]["f1"]
    deciles = sorted(set(np.percentile(xt[:, -1], np.arange(10, 100, 10)).tolist()))
    heuristics = []
    for n in (1, 2):
        for cuts in combinations(deciles, n):
            for plans in product(PLANS, repeat=n + 1):
                decisions = [decide(cuts, plans, int(x[-1])) for x, _ in xv]
                heuristics.append(((cuts, plans), evaluate(val_rows, val, decisions,
                                                          [0.] * len(val))))
    heuristic, heuristic_val = choose(heuristics, baseline)

    configs = ((.5, "latency"), (.25, "latency"), (.75, "latency"), (.5, "tokens"), (.5, "calls"))
    variants = {}
    for threshold, cost in configs:
        labels = [select_label(observations(train_rows, q), threshold, cost) for q in train]
        mask = [label is not None for label in labels]
        valid = [label for label in labels if label is not None]
        candidates = []
        grid = list(product((.01, .1, 1., 10.), (False, True)))
        if len(set(valid)) < 2:
            # One observed class cannot train a classifier; report a constant policy instead.
            grid = [None]
        for setting in grid:
            model = ({"constant": valid[0] if valid else "dense"} if setting is None
                     else fit(xt[mask], valid, *setting))
            decisions = [predict(model, x) for x, _ in xv]
            candidates.append((model, evaluate(val_rows, val, decisions, [t for _, t in xv])))
        model, metrics = choose(candidates, baseline)
        variants[f"{threshold}:{cost}"] = {
            "model": model, "validation": metrics, "labels": dict(Counter(l or "all_fail" for l in labels)),
            "feasible": metrics["f1"] >= baseline - .01 - 1e-12}

    frozen = {"reference": reference, "fixed_validation": fixed, "heuristic": heuristic,
                  "heuristic_validation": heuristic_val, "variants": variants, "revision": REVISION,
                  "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    bundle = json.dumps(frozen, sort_keys=True).encode()
    (args.output / "policy.json").write_bytes(bundle)
    policy_hash = hashlib.sha256(bundle).hexdigest()
    (args.output / "policy.sha256").write_text(policy_hash + "\n")
    print(f"Frozen policy SHA-256 {policy_hash}", flush=True)

    test = groups["test"]
    test_rows = matrix("test")
    test_features = [features(q) for q in test]
    result = {p: evaluate(test_rows, test, [p] * len(test), [0.] * len(test)) for p in PLANS}
    decisions_by_policy: dict[str, list[str]] = {}
    times_by_policy: dict[str, list[float]] = {}
    h_decisions, h_times = [], []
    for q in test:
        start = perf_counter_ns()
        h_decisions.append(decide(*heuristic, len(q["text"].split())))
        h_times.append((perf_counter_ns() - start) / 1e6)
    result["heuristic"] = evaluate(test_rows, test, h_decisions, h_times)
    decisions_by_policy["heuristic"], times_by_policy["heuristic"] = h_decisions, h_times
    oracle_decisions = [oracle(observations(test_rows, q)) for q in test]
    result["oracle"] = evaluate(test_rows, test, oracle_decisions, [0.] * len(test))
    decisions_by_policy["oracle"] = oracle_decisions

    # One set of parent-clustered bootstrap draws, shared by every comparison below.
    clusters = [[i for i, q in enumerate(test) if q["parent_id"] == parent]
                for parent in dict.fromkeys(q["parent_id"] for q in test)]
    draws = [[i for cluster in draw for i in clusters[cluster]]
             for draw in np.random.default_rng(42).integers(0, len(clusters),
                                                            size=(2000, len(clusters)))]

    def paired(decisions: list[str], times: list[float], against: str) -> dict[str, Any]:
        """F1 gain and time saved by a policy against one fixed plan, with 95% intervals."""
        a = [test_rows[q["qid"], d] for q, d in zip(test, decisions, strict=True)]
        b = [test_rows[q["qid"], against] for q in test]

        def stats(idx: list[int]) -> tuple[float, float]:
            delta = float(np.mean([a[i]["f1"] - b[i]["f1"] for i in idx]))
            saved = 1 - (sum(a[i]["total_ms"] + times[i] for i in idx)
                         / sum(b[i]["total_ms"] for i in idx))
            return delta, saved

        point = stats(list(range(len(test))))
        boot = np.array([stats(idx) for idx in draws])
        return {"f1_delta": point[0], "f1_delta_ci": np.percentile(boot[:, 0], [2.5, 97.5]).tolist(),
                "savings": point[1], "savings_ci": np.percentile(boot[:, 1], [2.5, 97.5]).tolist()}

    for key, variant in variants.items():
        model = variant["model"]
        decisions, times = [], []
        for x, t in test_features:
            start = perf_counter_ns()
            decisions.append(predict(model, x))
            times.append(t + (perf_counter_ns() - start) / 1e6)
        result[key] = evaluate(test_rows, test, decisions, times)
        decisions_by_policy[key], times_by_policy[key] = decisions, times
        cutoff, cost = key.split(":")
        labels = [select_label(observations(test_rows, q), float(cutoff), cost) for q in test]
        result[key]["confusion"] = dict(Counter(f"{label}->{p}" for label, p in
                                               zip(labels, decisions, strict=True) if label))
        labelled = [(label, p) for label, p in zip(labels, decisions, strict=True) if label]
        result[key]["label_accuracy"] = (sum(label == p for label, p in labelled) / len(labelled)
                                         if labelled else None)
        if key == "0.5:latency":
            # Against the plan that validation chose, as frozen before the test split was read.
            versus = paired(decisions, times, reference)
            result[key]["f1_delta_ci"] = versus["f1_delta_ci"]
            result[key]["savings_ci"] = versus["savings_ci"]

    # Every routed policy against every fixed plan, including the best one on test.
    for key, decisions in decisions_by_policy.items():
        if key != "oracle":
            result[key]["versus"] = {p: paired(decisions, times_by_policy[key], p) for p in PLANS}
    decisions_export = {key: dict(zip([q["qid"] for q in test], decisions, strict=True))
                        for key, decisions in decisions_by_policy.items()}

    export = {"test": result, "reference": reference, "decisions": decisions_export,
              "policy_sha256": policy_hash,
              "scores_sha256": hashlib.sha256(scores_bytes).hexdigest()}
    (args.output / "results.json").write_text(json.dumps(export, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
