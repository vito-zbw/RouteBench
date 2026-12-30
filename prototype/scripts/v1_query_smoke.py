"""Trace one question through the patched original v1 graph ranker."""

import argparse
import json
import math
import os
import sys
from importlib import import_module
from pathlib import Path

from routebench.inference.ollama import OllamaClient, model_digest
from routebench.ledger import Ledger
from routebench.retrieval.hippo_extraction import extract_query_entities, load_prompts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--patched-source", type=Path, required=True)
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--question", required=True)
    args = parser.parse_args()
    query_prompts = load_prompts(args.upstream, query=True)
    sys.path.insert(0, str(args.patched_source.resolve()))
    hipporag = import_module("src.hipporag")
    os.chdir(args.graph)
    pid_order = json.loads(Path("row_to_pid.json").read_bytes())
    model = "qwen2.5:7b"
    ledger = Ledger(Path("query-calls.sqlite"))
    client = OllamaClient(ledger, model=model, digest=model_digest(model))
    try:
        ranker = hipporag.HippoRAG(
            corpus_name="smoke", extraction_model_name="qwen2.5-7b",
            damping=0.5, doc_ensemble=False,
            local_query_ner=lambda text: extract_query_entities(text, query_prompts, client),
        )
        rows, scores, trace = ranker.rank_docs(args.question, top_k=5)
    finally:
        ledger.close()
    if len(rows) != 5 or len(set(rows)) != 5 or not all(map(math.isfinite, scores)):
        raise ValueError("Unexpected graph ranking")
    print(json.dumps({"pids": [pid_order[row] for row in rows], "scores": scores, "trace": trace}))


if __name__ == "__main__":
    main()
