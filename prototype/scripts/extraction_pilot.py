"""Measure sequential v1 NER plus OpenIE on frozen training candidates."""

import argparse
import json
import statistics
import time
from pathlib import Path

from routebench.data.prepare import SOURCES, digest
from routebench.inference.ollama import InferenceError, OllamaClient, model_digest
from routebench.ledger import Ledger
from routebench.retrieval.hippo_extraction import extract_passage, load_prompts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New private directory")
    parser.add_argument("--per-quartile", type=int, default=8)
    args = parser.parse_args()
    if args.per_quartile < 1:
        parser.error("--per-quartile must be positive")

    manifest = json.loads((args.prepared / "data_manifest.json").read_bytes())
    split = (args.prepared / "split.json").read_bytes()
    corpus = (args.prepared / "corpus.json").read_bytes()
    if any(digest(raw) != manifest["outputs"][name] for name, raw in (
        ("split.json", split), ("corpus.json", corpus),
    )):
        raise ValueError("Prepared inputs differ from the frozen manifest")
    parents = (args.upstream / "data" / "musique.json").read_bytes()
    if digest(parents) != SOURCES["musique.json"][1]:
        raise ValueError("Candidate cohort differs from the pinned source")
    split_by_parent = json.loads(split)["parents"]
    candidates = {
        (p["title"], p["paragraph_text"])
        for row in json.loads(parents) if split_by_parent[row["id"]] == "train"
        for p in row["paragraphs"]
    }
    # Selection uses passage length and a stable hash. It never reads support flags.
    passages = sorted(
        (p for p in json.loads(corpus) if (p["title"], p["text"]) in candidates),
        key=lambda p: (len(p["text"].split()), p["pid"]),
    )
    selected = []
    for quartile in range(4):
        bucket = passages[len(passages) * quartile // 4:len(passages) * (quartile + 1) // 4]
        ranked = sorted(bucket, key=lambda p: digest(f'42:{p["pid"]}'.encode()))
        selected.extend(ranked[:args.per_quartile])
    warmups = [p for p in passages if p not in selected][:3]
    longest = passages[-1]
    prompts = load_prompts(args.upstream)
    model = "qwen2.5:7b"
    model_hash = model_digest(model)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "inputs.json").write_text(json.dumps({
        "model": model, "digest": model_hash, "split_sha256": digest(split),
        "corpus_sha256": digest(corpus),
        "prompt_source_sha256": digest(json.dumps(prompts, sort_keys=True).encode()),
        "warmups": [p["pid"] for p in warmups], "sample": [p["pid"] for p in selected],
        "longest_probe": longest["pid"],
    }), encoding="utf-8")
    ledger = Ledger(args.output / "calls.sqlite")
    client = OllamaClient(ledger, model=model, digest=model_hash)
    timings = []
    consecutive_failures = 0
    try:
        with (args.output / "passages.jsonl").open("x", encoding="utf-8") as log:
            for phase, rows in (("warmup", warmups), ("sample", selected), ("longest", [longest])):
                for p in rows:
                    start = time.perf_counter_ns()
                    result = {}
                    error = None
                    try:
                        result = extract_passage(f'{p["title"]}\n{p["text"]}', prompts, client)
                    except InferenceError as exc:
                        error = str(exc)
                    elapsed = (time.perf_counter_ns() - start) / 1e6
                    log.write(json.dumps({
                        "phase": phase, "pid": p["pid"], "total_ms": elapsed,
                        "error": error, **result,
                    }) + "\n")
                    log.flush()
                    consecutive_failures = consecutive_failures + 1 if error else 0
                    if consecutive_failures >= 3:
                        raise InferenceError("Three consecutive extraction failures; pilot paused")
                    if phase == "sample" and error is None:
                        timings.append(elapsed)
    finally:
        ledger.close()
    print(json.dumps({"sampled": len(selected), "schema_valid": len(timings),
                      "mean_valid_ms": statistics.mean(timings) if timings else None}))


if __name__ == "__main__":
    main()
