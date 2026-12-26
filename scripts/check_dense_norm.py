"""Retrieval-only check: Contriever dense recall with raw inner product (as the matrix
runs it) against cosine (L2-normalized vectors, as HippoRAG v1's dense baseline does).

Exact search, so efSearch plays no part. No LLM. Prints recall@2 and @5 by question kind.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from routebench.metrics import recall_at_k
from routebench.retrieval.contriever import DenseIndex


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    args = parser.parse_args()
    corpus = {r["pid"]: f'{r["title"]}\n{r["text"]}'
              for r in json.loads((args.prepared / "corpus.json").read_bytes())}
    queries = json.loads((args.prepared / "queries.json").read_bytes())
    gold = {r["qid"]: r for r in json.loads((args.prepared / "evaluation.json").read_bytes())}
    equivalents = json.loads((args.prepared / "equivalent_pids.json").read_bytes())
    canonical = {member: pid for pid, members in equivalents.items() for member in members}

    index = DenseIndex(corpus)
    pids = list(corpus)
    texts_all = list(corpus.values())
    # Raw encoder output (the index itself now stores unit vectors).
    passages = np.concatenate([index.encode(texts_all[i:i + 8]) for i in range(0, len(texts_all), 8)])
    unit = passages / np.linalg.norm(passages, axis=1, keepdims=True)
    texts = [q["text"] for q in queries]
    asked = np.concatenate([index.encode(texts[i:i + 64]) for i in range(0, len(texts), 64)])
    asked_unit = asked / np.linalg.norm(asked, axis=1, keepdims=True)

    report: dict[str, dict[str, float]] = {}
    for name, (p, q) in {"inner_product": (passages, asked), "cosine": (unit, asked_unit)}.items():
        top = np.argsort(-(q @ p.T), axis=1)[:, :5]
        sums: dict[str, list[float]] = {}
        for row, query in zip(top, queries, strict=True):
            ranked = list(dict.fromkeys(canonical.get(pids[i], pids[i]) for i in row))
            ref = gold[query["qid"]]
            supports = {canonical.get(pid, pid) for pid in ref["support_ids"]}
            for kind in (ref["kind"], "all"):
                cell = sums.setdefault(kind, [0.0, 0.0, 0])
                cell[0] += recall_at_k(ranked, supports, 2)
                cell[1] += recall_at_k(ranked, supports, 5)
                cell[2] += 1
        report[name] = {f"{kind}_recall{k}": round(v[i] / v[2], 4)
                        for kind, v in sums.items() for i, k in ((0, 2), (1, 5))}
    # With raw inner product, longer passages tend to have larger vectors and so score higher.
    report["vector_norm_vs_passage_words_corr"] = round(float(np.corrcoef(
        np.linalg.norm(passages, axis=1), [len(t.split()) for t in corpus.values()])[0, 1]), 3)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
