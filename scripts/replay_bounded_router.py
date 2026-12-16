"""Run the frozen primary router on all six bounded test queries using local Ollama."""

import argparse
import fcntl
import json
import os
import sqlite3
import statistics
import sys
from importlib import import_module
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from routebench.data.prepare import digest
from routebench.inference.ollama import OllamaClient, model_digest
from routebench.ledger import Ledger
from routebench.metrics import answer_scores
from routebench.retrieval.contriever import REVISION, DenseIndex
from routebench.retrieval.hippo_extraction import extract_query_entities, load_prompts
from routebench.retrieval.live_plans import make_plans

POLICY_SHA = "e900ea7b53cc3816c089c5610bcf27b46b746cf1c9b5b321092cd51053ce3cf9"
MODEL = "qwen2.5:7b"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Absolute checkout directory")
    parser.add_argument("--upstream", type=Path, required=True, help="Pinned HippoRAG v1 checkout")
    parser.add_argument("--output", type=Path, required=True, help="New private output directory")
    args = parser.parse_args()
    root, upstream, output = (p.resolve() for p in (args.root, args.upstream, args.output))
    artifacts = root / "artifacts"
    graph = artifacts / "v1-bounded-01"
    prepared = artifacts / "musique-v1-prefix25"
    ranker_source = artifacts / "v1-query-source"
    previous = artifacts / "v1-bounded-full-01" / "results.sqlite"
    with sqlite3.connect(previous.as_uri() + "?mode=ro", uri=True) as db:
        frozen, = db.execute(
            "SELECT fingerprints FROM run_inputs WHERE run_id='bounded-full'"
        ).fetchone()
        historical_queries = db.execute(
            "SELECT qid, text_hash FROM run_queries WHERE run_id='bounded-full' ORDER BY position"
        ).fetchall()
    fingerprints = json.loads(frozen)
    policy = (artifacts / "v1-bounded-router-01" / "policy.json").read_bytes()
    if digest(policy) != POLICY_SHA:
        raise ValueError("Router does not match the frozen primary policy")
    policy_data = json.loads(policy)
    model = policy_data["variants"]["0.5:latency"]["model"]
    center, scale, coef = (np.asarray(model[k]) for k in ("center", "scale", "coef"))
    manifest = json.loads((prepared / "data_manifest.json").read_bytes())

    def read(name: str) -> bytes:
        value = (prepared / name).read_bytes()
        if digest(value) != manifest["outputs"][name]:
            raise ValueError(f"Prepared artifact changed: {name}")
        return value

    corpus_bytes = read("corpus.json")
    corpus = {r["pid"]: f'{r["title"]}\n{r["text"]}' for r in json.loads(corpus_bytes)}
    pids = json.loads((graph / "row_to_pid.json").read_bytes())
    splits = json.loads(read("split.json"))["parents"]
    queries = json.loads(read("queries.json"))
    if [(q["qid"], digest(q["text"].encode())) for q in queries] != historical_queries:
        raise ValueError("Query text or order differs from the frozen benchmark")
    test = [q for q in queries if splits[q["parent_id"]] == "test"]
    warmup = next(q for q in queries if splits[q["parent_id"]] == "train")
    prompts = load_prompts(upstream, query=True)
    package = Path(sys.modules["routebench"].__file__).parent
    actual = {
        "contriever": REVISION,
        "corpus": digest(corpus_bytes),
        "split": digest(read("split.json")),
        "prompts": digest(json.dumps(prompts, sort_keys=True).encode()),
        "upstream_ranker": digest((ranker_source / "src/hipporag.py").read_bytes()),
        **{p.name: digest(p.read_bytes()) for p in (graph / "output").glob("*.p")},
        **{p.relative_to(package).as_posix(): digest(p.read_bytes()) for p in package.rglob("*.py")},
    }
    if any(fingerprints.get(k) != v for k, v in actual.items()) or (
        set(fingerprints) != set(actual) | {"driver", "ollama"}
    ):
        raise ValueError("Replay inputs differ from the frozen benchmark")
    if pids != list(corpus) or len(corpus) != 399 or len(test) != 6:
        raise ValueError("Unexpected benchmark coverage")

    with (graph / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        model_hash = model_digest(MODEL)
        if model_hash != fingerprints["ollama"]:
            raise ValueError("Local Ollama model digest differs from the benchmark")
        output.mkdir()
        sys.path.insert(0, str(ranker_source))
        hipporag = import_module("src.hipporag")
        os.chdir(graph)
        dense = DenseIndex(corpus)
        ledger = Ledger(output / "calls.sqlite")
        try:
            client = OllamaClient(ledger, model=MODEL, digest=model_hash)
            ranker = hipporag.HippoRAG(
                corpus_name="bounded", extraction_model_name="qwen2.5-7b",
                damping=0.5, doc_ensemble=False,
                local_query_ner=lambda text: extract_query_entities(text, prompts, client),
            )

            def graph_search(question: str) -> list[str]:
                hits, _, _ = ranker.rank_docs(question, top_k=5)
                return [pids[i] for i in hits]

            plans = make_plans(corpus, dense.search, graph_search, client,
                               lambda text: len(dense.tokenizer.encode(text, verbose=False)))
            with ledger.for_cell("warmup", warmup["qid"], "dense"):
                plans["dense"](warmup["text"])

            results = []
            with (output / "live.jsonl").open("x") as stream:
                for query in test:
                    text, qid = query["text"], query["qid"]
                    start = perf_counter_ns()
                    features = np.append(dense.encode([text])[0], len(text.split()))
                    logits = np.append((features - center) / scale, 1) @ coef
                    plan = model["classes"][int(np.argmax(logits))]
                    routed = perf_counter_ns()
                    with ledger.for_cell("live", qid, plan):
                        result = plans[plan](text)
                    finish = perf_counter_ns()
                    row = {"qid": qid, "plan": plan, "routing_ms": (routed - start) / 1e6,
                           "total_ms": (finish - start) / 1e6, "answer": result.answer,
                           "ranked_ids": list(result.ranked_ids)}
                    stream.write(json.dumps(row) + "\n")
                    stream.flush()
                    results.append(row)

            usage = ledger.connection.execute(
                """SELECT COUNT(*), SUM(status != 'ok'),
                   CASE WHEN COUNT(input_tokens) = COUNT(*) THEN SUM(input_tokens) END,
                   CASE WHEN COUNT(output_tokens) = COUNT(*) THEN SUM(output_tokens) END
                   FROM attempts JOIN attempt_cells USING (key, attempt) WHERE run_id='live'"""
            ).fetchone()
        finally:
            ledger.close()

    # Open evaluation data only after all live requests have returned.
    gold = {row["qid"]: row["answers"] for row in json.loads(read("evaluation.json"))}
    with sqlite3.connect(previous.as_uri() + "?mode=ro", uri=True) as db:
        baseline = {(q, p): (a, json.loads(ids), t) for q, p, a, ids, t in db.execute(
            "SELECT qid, plan, answer, ranked_ids, total_ms FROM results WHERE run_id='bounded-full'"
        )}
    comparison = []
    for row in results:
        qid, plan = row["qid"], row["plan"]
        historic_answer, historic_ids, historic_ms = baseline[qid, plan]
        em, f1 = answer_scores(row["answer"], gold[qid])
        _, historic_f1 = answer_scores(historic_answer, gold[qid])
        comparison.append({
            "plan": plan, "matches_replay_plan": plan == "dense",
            "same_raw_answer": row["answer"] == historic_answer,
            "same_ranking": row["ranked_ids"] == historic_ids, "em": em, "f1": f1,
            "historic_f1_same_plan": historic_f1, "historic_plan_ms": historic_ms,
            "routing_ms": row["routing_ms"], "total_ms": row["total_ms"],
        })
    summary = {
        "policy_sha256": POLICY_SHA, "model_digest": model_hash,
        "queries": len(comparison), "calls": usage[0], "failed_calls": usage[1],
        "input_tokens": usage[2], "output_tokens": usage[3],
        "means": {metric: statistics.mean(r[metric] for r in comparison) for metric in (
            "em", "f1", "routing_ms", "total_ms", "historic_plan_ms", "historic_f1_same_plan"
        )},
        "per_query": comparison,
    }
    report = json.dumps(summary, indent=2) + "\n"
    (output / "summary.json").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
