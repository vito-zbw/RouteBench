"""Measure HNSW search effort on the frozen bounded corpus without model generation."""
import argparse
import json
import sqlite3
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

from routebench.data.prepare import digest
from routebench.metrics import recall_at_k
from routebench.retrieval.contriever import DenseIndex


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.artifacts.resolve()
    prepared = root / "musique-v1-prefix25"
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
    measured = {}
    efforts = (8, 16, 32, 64, 128, 256)
    pids = np.asarray(dense.pids)
    for q in queries:
        qid = q["qid"]
        vector = dense.encode([q["text"]])
        exact[qid] = pids[np.argsort(-(dense.vectors @ vector[0]), kind="stable")[:5]].tolist()
        measured[qid] = {}
        for ef in efforts:
            dense.index.set_ef(ef)
            times = []
            for _ in range(15):
                start = perf_counter_ns()
                hits, _ = dense.index.knn_query(vector, k=5, num_threads=1)
                times.append((perf_counter_ns() - start) / 1000)
            measured[qid][ef] = (pids[hits[0]].tolist(), median(times))
    dense.index.set_ef(64)
    output.mkdir()
    index_path = output / "hnsw.bin"
    dense.index.save_index(str(index_path))
    (output / "row_to_pid.json").write_text(json.dumps(dense.pids))
    import hnswlib

    reloaded = hnswlib.Index(space="ip", dim=dense.vectors.shape[1])
    reloaded.load_index(str(index_path))
    reloaded.set_ef(64)
    for q in queries:
        hits, _ = reloaded.knn_query(dense.encode([q["text"]]), k=5, num_threads=1)
        assert pids[hits[0]].tolist() == measured[q["qid"]][64][0]

    # Gold is used only after search and reload parity have been checked.
    gold = {r["qid"]: r["support_ids"] for r in read("evaluation.json")}
    canonical = {m: p for p, members in read("equivalent_pids.json").items() for m in members}
    historic = root / "v1-bounded-full-01"
    dense_scores = {r["qid"]: r for r in json.loads((historic / "scores.json").read_bytes())
                    if r["plan"] == "dense"}
    with sqlite3.connect((historic / "results.sqlite").as_uri() + "?mode=ro", uri=True) as db:
        prior = {q: json.loads(ids) for q, ids in db.execute(
            "SELECT qid, ranked_ids FROM results WHERE run_id='bounded-full' AND plan='dense'")}
    rows = []
    for q in queries:
        qid = q["qid"]
        supports = {canonical.get(p, p) for p in gold[qid]}
        for ef in efforts:
            hits, latency = measured[qid][ef]
            ranked = list(dict.fromkeys(canonical.get(p, p) for p in hits))
            same = hits == prior[qid]
            rows.append({
                "qid": qid, "ef": ef, "search_us": latency,
                "exact_overlap5": len(set(hits) & set(exact[qid])) / 5,
                "recall2": recall_at_k(ranked, supports, 2),
                "recall5": recall_at_k(ranked, supports, 5),
                "reuse_historic_qa": same,
                "f1": dense_scores[qid]["f1"] if same else None,
                "em": dense_scores[qid]["em"] if same else None,
            })
    (output / "sweep.json").write_text(json.dumps({
        "rows": rows, "dense_build_s": build_s, "index_bytes": index_path.stat().st_size,
        "passage_vector_bytes": dense.vectors.nbytes, "reload_parity": True,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
