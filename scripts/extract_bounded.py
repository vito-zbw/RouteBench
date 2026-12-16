"""Resume local v1 passage extraction and stage the complete bounded corpus."""

import argparse
import fcntl
import json
import time
from pathlib import Path

from routebench.data.prepare import REVISION, digest
from routebench.inference.ollama import InferenceError, OllamaClient, model_digest
from routebench.ledger import Ledger
from routebench.retrieval.hippo_extraction import extract_passage, load_prompts


def write_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    raw = (args.prepared / "corpus.json").read_bytes()
    manifest = json.loads((args.prepared / "data_manifest.json").read_bytes())
    corpus = json.loads(raw)
    corpus_hash = digest(raw)
    if manifest["outputs"]["corpus.json"] != corpus_hash or manifest["parents"] != 25:
        parser.error("Expected the frozen 25-parent corpus")
    if len(corpus) != 399 or len({row["pid"] for row in corpus}) != 399:
        parser.error("Expected 399 unique corpus rows")
    model = "qwen2.5:7b"
    model_hash = model_digest(model)
    prompts = load_prompts(args.upstream)
    code = Path(__file__).resolve().parent.parent / "src" / "routebench"
    fingerprint = {
        "corpus": corpus_hash, "upstream": REVISION, "model": model, "digest": model_hash,
        "prompts": digest(json.dumps(prompts, sort_keys=True).encode()),
        "source": {
            path.relative_to(code).as_posix(): digest(path.read_bytes())
            for path in sorted(code.rglob("*.py"))
        },
        "driver": digest(Path(__file__).read_bytes()),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "worker.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Another worker owns this extraction run")
        frozen = args.output / "inputs.json"
        if frozen.exists():
            if json.loads(frozen.read_bytes()) != fingerprint:
                parser.error("Extraction inputs changed; use the original snapshot or a new run")
        else:
            write_json(frozen, fingerprint)
        checkpoint = args.output / "passages"
        checkpoint.mkdir(exist_ok=True)
        ledger = Ledger(args.output / "calls.sqlite")
        client = OllamaClient(ledger, model=model, digest=model_hash)
        failed = []
        completed = []
        consecutive = 0
        try:
            for row in corpus:
                pid = row["pid"]
                target = checkpoint / f"{pid}.json"
                passage = f'{row["title"]}\n{row["text"]}'
                if target.exists():
                    result = json.loads(target.read_bytes())
                    if result["pid"] != pid or result["passage"] != passage:
                        raise ValueError(f"Invalid checkpoint for {pid}")
                else:
                    start = time.perf_counter()
                    try:
                        extraction = extract_passage(passage, prompts, client, cache=True)
                    except InferenceError as exc:
                        with (args.output / "failures.jsonl").open("a", encoding="utf-8") as log:
                            log.write(json.dumps({
                                "pid": pid, "seconds": time.perf_counter() - start, "error": str(exc),
                            }) + "\n")
                        failed.append(pid)
                        consecutive += 1
                        if consecutive >= 3:
                            break
                        continue
                    result = {**row, **extraction}
                    write_json(target, result)
                    print(json.dumps({
                        "pid": pid, "seconds": time.perf_counter() - start,
                        "triples": len(result["extracted_triples"]),
                    }), flush=True)
                completed.append(result)
                consecutive = 0
        finally:
            ledger.close()
        print(json.dumps({"completed": len(completed), "failed": failed, "expected": len(corpus)}),
              flush=True)
        if len(completed) != len(corpus):
            raise SystemExit(2)
        output = args.output / "output"
        output.mkdir(exist_ok=True)
        write_json(output / f"openie_bounded_results_ner_qwen2.5-7b_{len(corpus)}.json",
                   {"docs": completed})
        write_json(args.output / "row_to_pid.json", [row["pid"] for row in completed])


if __name__ == "__main__":
    main()
