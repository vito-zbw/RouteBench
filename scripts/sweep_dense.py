"""Measure HNSW search effort (efSearch) on a prepared corpus without model generation.

Reuses a completed paired matrix's dense answers wherever the ranking is unchanged;
changed cells get retrieval metrics only (rerun QA separately if wanted).
"""
import argparse
import json
import os
import sqlite3
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns

# One BLAS thread, so the brute-force timing is comparable with single-threaded HNSW.
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from routebench.data.prepare import digest
from routebench.metrics import recall_at_k
from routebench.retrieval.contriever import DenseIndex


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--matrix", type=Path, required=True, help="run_matrix.py output directory")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--efforts", default="8,16,32,64,128,256")
    parser.add_argument("--repeats", type=int, default=15)
    args = parser.parse_args()
    prepared = args.prepared.resolve()
    manifest = json.loads((prepared / "data_manifest.json").read_bytes())
    output = args.output.resolve()

    def read(name: str) -> list | dict:
        data = (prepared / name).read_bytes()
        if digest(data) != manifest["outputs"][name]:
            raise ValueError(f"Frozen artifact changed: {name}")
        return json.loads(data)

    corpus = {r["pid"]: f'{r["title"]}\n{r["text"]}' for r in read("corpus.json")}
    queries = read("queries.json")
    start = perf_counter_ns()
    dense = DenseIndex(corpus)
    build_s = (perf_counter_ns() - start) / 1e9
    dense.index.knn_query(dense.vectors[:1], k=5, num_threads=1)
    exact = {}
    exact_us = {}
    measured = {}
    efforts = tuple(int(value) for value in args.efforts.split(","))
    matrix_ef = DenseIndex.EF_SEARCH
    if matrix_ef not in efforts:
        raise SystemExit(f"efforts must include {matrix_ef}, the matrix setting")
    pids = np.asarray(dense.pids)
    for q in queries:
        qid = q["qid"]
        vector = dense.embed_query([q["text"]])
        exact[qid] = pids[np.argsort(-(dense.vectors @ vector[0]), kind="stable")[:5]].tolist()
        times = []
        for _ in range(args.repeats):
            # Brute-force top 5 over every passage: the baseline the HNSW index must beat.
            start = perf_counter_ns()
            scores = dense.vectors @ vector[0]
            top = np.argpartition(-scores, 5)[:5]
            top[np.argsort(-scores[top])]
            times.append((perf_counter_ns() - start) / 1000)
        exact_us[qid] = median(times)
        measured[qid] = {}
        for ef in efforts:
            dense.index.set_ef(ef)
            times = []
            for _ in range(args.repeats):
                start = perf_counter_ns()
                hits, _ = dense.index.knn_query(vector, k=5, num_threads=1)
                times.append((perf_counter_ns() - start) / 1000)
            measured[qid][ef] = (pids[hits[0]].tolist(), median(times))
    dense.index.set_ef(matrix_ef)
    output.mkdir()
    index_path = output / "hnsw.bin"
    dense.index.save_index(str(index_path))
    (output / "row_to_pid.json").write_text(json.dumps(dense.pids))
    import hnswlib

    reloaded = hnswlib.Index(space="ip", dim=dense.vectors.shape[1])
    reloaded.load_index(str(index_path))
    reloaded.set_ef(matrix_ef)
    for q in queries:
        hits, _ = reloaded.knn_query(dense.embed_query([q["text"]]), k=5, num_threads=1)
        assert pids[hits[0]].tolist() == measured[q["qid"]][matrix_ef][0]

    # Gold is used only after search and reload parity have been checked.
    gold = {r["qid"]: r["support_ids"] for r in read("evaluation.json")}
    canonical = {m: p for p, members in read("equivalent_pids.json").items() for m in members}
    historic = args.matrix.resolve()
    dense_scores = {r["qid"]: r for r in json.loads((historic / "scores.json").read_bytes())
                    if r["plan"] == "dense"}
    with sqlite3.connect((historic / "results.sqlite").as_uri() + "?mode=ro", uri=True) as db:
        prior = {q: json.loads(ids) for q, ids in db.execute(
            "SELECT qid, ranked_ids FROM results WHERE run_id=? AND plan='dense'",
            (args.run_id,))}
    rows = []
    for q in queries:
        qid = q["qid"]
        if qid not in prior:
            continue
        supports = {canonical.get(p, p) for p in gold[qid]}
        for ef in efforts:
            hits, latency = measured[qid][ef]
            ranked = list(dict.fromkeys(canonical.get(p, p) for p in hits))
            same = hits == prior[qid]
            rows.append({
                "qid": qid, "ef": ef, "search_us": latency,
                "exact_overlap5": len(set(hits) & set(exact[qid])) / 5,
                "exact_search_us": exact_us[qid],
                "recall2": recall_at_k(ranked, supports, 2),
                "recall5": recall_at_k(ranked, supports, 5),
                "reuse_historic_qa": same,
                "f1": dense_scores[qid]["f1"] if same else None,
                "em": dense_scores[qid]["em"] if same else None,
            })
    (output / "sweep.json").write_text(json.dumps({
        "rows": rows, "dense_build_s": build_s, "index_bytes": index_path.stat().st_size,
        "passage_vector_bytes": dense.vectors.nbytes, "reload_parity": True,
        "similarity": DenseIndex.SIMILARITY, "matrix_ef": matrix_ef,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
