"""Run a resumable, paired benchmark on the 399-passage corpus."""

import argparse
import json
import os
import statistics
import sys
from importlib import import_module
from pathlib import Path

from routebench.data.prepare import digest
from routebench.inference.ollama import OllamaClient, model_digest
from routebench.ledger import Ledger
from routebench.metrics import answer_scores, recall_at_k
from routebench.retrieval.contriever import REVISION, DenseIndex
from routebench.retrieval.hippo_extraction import extract_query_entities, load_prompts
from routebench.retrieval.live_plans import make_plans
from routebench.runner import PairedRunner, Query


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--patched-source", required=True, type=Path)
    parser.add_argument("--graph", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--questions", type=int, default=12)
    parser.add_argument("--full", action="store_true", help="Run all 89 frozen queries")
    args = parser.parse_args()
    if args.questions < 1:
        parser.error("--questions must be positive")
    prepared, graph_root, output = (p.resolve() for p in (args.prepared, args.graph, args.output))
    manifest = json.loads((prepared / "data_manifest.json").read_bytes())

    def read(name: str) -> bytes:
        value = (prepared / name).read_bytes()
        if digest(value) != manifest["outputs"][name]:
            raise ValueError(f"Prepared artifact changed: {name}")
        return value

    corpus_bytes = read("corpus.json")
    corpus = {r["pid"]: f'{r["title"]}\n{r["text"]}' for r in json.loads(corpus_bytes)}
    graph_pids = json.loads((graph_root / "row_to_pid.json").read_bytes())
    if graph_pids != list(corpus) or len(corpus) != 399:
        raise ValueError("Graph and dense corpus must have the same 399 ordered IDs")
    split = json.loads(read("split.json"))["parents"]
    query_rows = json.loads(read("queries.json"))
    splits = {row["qid"]: split[row["parent_id"]] for row in query_rows}
    queries = [Query(row["qid"], row["text"]) for row in query_rows]
    training = [query for query in queries if splits[query.qid] == "train"]
    by_kind = (
        [query for query in training if query.qid.endswith("/m")],
        [query for query in training if not query.qid.endswith("/m")],
    )
    selected = [q for pair in zip(*by_kind, strict=False) for q in pair][:args.questions]
    if len(selected) != args.questions:
        raise ValueError("Insufficient balanced training questions")
    if args.full:
        if len(queries) != 89 or len(splits) != 89:
            raise ValueError("Expected all 89 frozen queries")
        selected = queries
    source = args.patched_source.resolve()
    sys.path.insert(0, str(source))
    hipporag = import_module("src.hipporag")
    prompts = load_prompts(args.upstream, query=True)
    dense = DenseIndex(corpus)
    output.mkdir(parents=True, exist_ok=True)
    model = "qwen2.5:7b"
    model_hash = model_digest(model)
    ledger = Ledger(output / "calls.sqlite")
    client = OllamaClient(ledger, model=model, digest=model_hash)
    os.chdir(graph_root)
    fingerprints = {
        "corpus": digest(corpus_bytes), "split": manifest["outputs"]["split.json"],
        "ollama": model_hash, "contriever": REVISION,
        "prompts": digest(json.dumps(prompts, sort_keys=True).encode()),
        "driver": digest(Path(__file__).read_bytes()),
        **{path.name: digest(path.read_bytes()) for path in (graph_root / "output").glob("*.p")},
    }
    package = Path(sys.modules["routebench"].__file__).parent
    fingerprints.update({path.relative_to(package).as_posix(): digest(path.read_bytes())
                         for path in package.rglob("*.py")})
    fingerprints["upstream_ranker"] = digest((source / "src" / "hipporag.py").read_bytes())
    runner = PairedRunner(output / "results.sqlite", "bounded-full" if args.full else "bounded-training",
                          fingerprints=fingerprints)
    try:
        ranker = hipporag.HippoRAG(
            corpus_name="bounded", extraction_model_name="qwen2.5-7b",
            damping=0.5, doc_ensemble=False,
            local_query_ner=lambda text: extract_query_entities(text, prompts, client),
        )

        def graph(question: str) -> list[str]:
            rows, _, _ = ranker.rank_docs(question, top_k=5)
            return [graph_pids[row] for row in rows]

        plans = make_plans(corpus, dense.search, graph, client,
                           lambda text: len(dense.tokenizer.encode(text, verbose=False)))
        runner.run(selected, plans, ledger=ledger)
        costs = {
            (qid, plan): {
                "model_calls": calls, "failed_calls": failures, "input_tokens": inputs,
                "output_tokens": outputs, "llm_ms": wall,
            }
            for qid, plan, calls, failures, inputs, outputs, wall in ledger.connection.execute(
                """SELECT qid, plan, COUNT(*), SUM(status != 'ok'),
                   CASE WHEN COUNT(input_tokens) = COUNT(*) THEN SUM(input_tokens) END,
                   CASE WHEN COUNT(output_tokens) = COUNT(*) THEN SUM(output_tokens) END,
                   SUM(elapsed_ms)
                   FROM attempts JOIN attempt_cells USING (key, attempt)
                   WHERE run_id=? GROUP BY qid, plan""", (runner.run_id,),
            )
        }
        coverage = runner.coverage()
        rows = runner.db.execute(
            "SELECT qid, plan, ranked_ids, answer, total_ms FROM results WHERE run_id=?",
            (runner.run_id,),
        ).fetchall()
    finally:
        runner.close()
        ledger.close()
    # Evaluation data is opened only after every live call has returned.
    gold = {row["qid"]: row for row in json.loads(read("evaluation.json"))}
    equivalents = json.loads(read("equivalent_pids.json"))
    canonical = {member: pid for pid, members in equivalents.items() for member in members}
    scores = []
    for qid, plan, ids, answer, latency in rows:
        reference = gold[qid]
        ranked = list(dict.fromkeys(canonical.get(pid, pid) for pid in json.loads(ids)))
        supports = {canonical.get(pid, pid) for pid in reference["support_ids"]}
        em, f1 = answer_scores(answer, reference["answers"])
        scores.append({"qid": qid, "plan": plan, "split": splits[qid], "em": em, "f1": f1,
                       "total_ms": latency, **costs[qid, plan],
                       "recall2": recall_at_k(ranked, supports, 2),
                       "recall5": recall_at_k(ranked, supports, 5)})
    if any(count != len(selected) for count in coverage.values()):
        raise ValueError("Incomplete paired pilot")
    if len(costs) != len(scores):
        raise ValueError("Model-call ledger and result cells differ")
    means = {plan: {metric: statistics.mean(row[metric] for row in scores if row["plan"] == plan)
                    for metric in ("em", "f1", "recall2", "recall5", "total_ms")}
             for plan in coverage}
    (output / "scores.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print(json.dumps({"coverage": coverage, "means": means}, indent=2))


if __name__ == "__main__":
    main()
