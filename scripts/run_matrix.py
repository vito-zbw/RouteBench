"""Run the resumable paired matrix (dense, iterative, HippoRAG) on any prepared cohort.

Every selected question runs all three plans against the same corpus, the same
answer prompt and the same answer-token budget. Gold answers and supports are
read only after the last live call returns. Results resume by run ID.

Use --limit for a smoke run; omit it for the full matrix. Timing is only
comparable within one GPU type, so run the whole matrix on one node type.
"""

import argparse
import json
import os
import statistics
import sys
from collections import defaultdict
from importlib import import_module
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from routebench.data.prepare import digest
from routebench.inference import factory
from routebench.ledger import Ledger
from routebench.metrics import all_support_at_k, answer_scores, recall_at_k
from routebench.retrieval.contriever import REVISION, DenseIndex
from routebench.retrieval.hippo_extraction import extract_query_entities, load_prompts
from routebench.retrieval.iterative import QUERY_MODES
from routebench.retrieval.live_plans import ANSWER, ANSWER_TOKENS, make_plans
from routebench.runner import PairedRunner, Query


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--upstream", required=True, type=Path, help="Pinned HippoRAG v1 git checkout")
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--patched-source", required=True, type=Path,
                        help="v1 checkout after hipporag-v1-cpu.patch and apply_device_patch.py")
    parser.add_argument("--graph", required=True, type=Path, help="Built graph directory")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--name", default="study")
    parser.add_argument("--tag", required=True, help="Extraction model tag used for the graph")
    parser.add_argument("--splits", default="train,validation,test")
    parser.add_argument("--limit", type=int, help="Smoke run: first N questions in frozen order")
    parser.add_argument("--iterative-query-mode", choices=QUERY_MODES, default="followup")
    factory.add_arguments(parser)
    args = parser.parse_args()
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
    if graph_pids != list(corpus):
        pids = list(corpus)
        first = next((i for i, (a, b) in enumerate(zip(graph_pids, pids)) if a != b),
                     min(len(graph_pids), len(pids)))
        raise ValueError(
            "Graph and dense corpus must have the same ordered passage IDs: the graph in "
            f"{graph_root} has {len(graph_pids)} passages, the corpus in {prepared} has "
            f"{len(pids)}, and they first differ at position {first}. The graph was probably "
            "built from another prepared corpus (check RB_PARENTS and RB_STUDY).")
    split_info = json.loads(read("split.json"))
    split = split_info["parents"]
    wanted = set(args.splits.split(","))
    query_rows = json.loads(read("queries.json"))
    splits = {row["qid"]: split[row["parent_id"]] for row in query_rows}
    # Frozen component order keeps nested prefixes balanced across splits and hop counts.
    order = {parent: i for i, component in enumerate(split_info["components"])
             for parent in component}
    query_rows.sort(key=lambda row: (order[row["parent_id"]], row["qid"]))
    selected = [Query(row["qid"], row["text"]) for row in query_rows if splits[row["qid"]] in wanted]
    if args.limit:
        selected = selected[:args.limit]
    source = args.patched_source.resolve()
    sys.path.insert(0, str(source))
    hipporag = import_module("src.hipporag")
    prompts = load_prompts(args.upstream, query=True)
    dense = DenseIndex(corpus)
    output.mkdir(parents=True, exist_ok=True)
    model_hash = factory.model_fingerprint(args)
    ledger = Ledger(output / "calls.sqlite")
    client = factory.make_client(args, ledger, model_hash)
    os.chdir(graph_root)
    fingerprints = {
        "corpus": digest(corpus_bytes), "split": manifest["outputs"]["split.json"],
        "backend": args.backend, "model": args.model, "model_digest": model_hash,
        "contriever": REVISION, "device": dense.device, "dense_similarity": DenseIndex.SIMILARITY,
        "dense_ef_search": str(DenseIndex.EF_SEARCH),
        "prompts": digest(json.dumps(prompts, sort_keys=True).encode()),
        "answer_prompt": digest(ANSWER.encode()), "answer_tokens": str(ANSWER_TOKENS),
        "iterative_query_mode": args.iterative_query_mode,
        "driver": digest(Path(__file__).read_bytes()),
        **{path.name: digest(path.read_bytes()) for path in (graph_root / "output").glob("*.p")},
    }
    package = Path(sys.modules["routebench"].__file__).parent
    fingerprints.update({path.relative_to(package).as_posix(): digest(path.read_bytes())
                         for path in package.rglob("*.py")})
    fingerprints["upstream_ranker"] = digest((source / "src" / "hipporag.py").read_bytes())
    runner = PairedRunner(output / "results.sqlite", args.run_id, fingerprints=fingerprints)
    try:
        ranker = hipporag.HippoRAG(
            corpus_name=args.name, extraction_model_name=args.tag,
            damping=0.5, doc_ensemble=False,
            local_query_ner=lambda text: extract_query_entities(text, prompts, client),
        )

        def graph(question: str) -> list[str]:
            rows, _, _ = ranker.rank_docs(question, top_k=5)
            return [graph_pids[row] for row in rows]

        plans = make_plans(corpus, dense.search, graph, client,
                           lambda text: len(dense.tokenizer.encode(text, verbose=False)),
                           iterative_query_mode=args.iterative_query_mode)
        # Three excluded warm-up questions load models and caches before timing.
        for query in selected[:3]:
            for plan in plans.values():
                plan(query.text)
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
    parents = {row["qid"]: row["parent_id"] for row in query_rows}
    scores = []
    for qid, plan, ids, answer, latency in rows:
        reference = gold[qid]
        ranked = list(dict.fromkeys(canonical.get(pid, pid) for pid in json.loads(ids)))
        supports = {canonical.get(pid, pid) for pid in reference["support_ids"]}
        em, f1 = answer_scores(answer, reference["answers"])
        scores.append({"qid": qid, "parent_id": parents[qid], "plan": plan, "split": splits[qid],
                       "kind": reference["kind"], "hop_count": reference["hop_count"],
                       "em": em, "f1": f1, "total_ms": latency, **costs[qid, plan],
                       "recall2": recall_at_k(ranked, supports, 2),
                       "recall5": recall_at_k(ranked, supports, 5),
                       "all_support5": all_support_at_k(ranked, supports, 5)})
    if any(count != len(selected) for count in coverage.values()):
        raise SystemExit(f"Incomplete matrix: {coverage}; rerun the same command to resume")
    if len(costs) != len(scores):
        raise SystemExit("Model-call ledger and result cells differ")
    summary: dict = defaultdict(dict)
    for kind in ("all", "multi", "single"):
        for plan in coverage:
            cells = [r for r in scores if r["plan"] == plan and kind in ("all", r["kind"])]
            if cells:
                summary[kind][plan] = {
                    "n": len(cells), **{metric: statistics.mean(float(r[metric]) for r in cells)
                                        for metric in ("em", "f1", "recall2", "recall5", "total_ms")}}
    (output / "scores.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"coverage": coverage, "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
