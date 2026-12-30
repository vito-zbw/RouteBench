"""Resumable HippoRAG v1 passage extraction for any prepared corpus.

Runs the original v1 NER and OpenIE prompts through a local model server
(vLLM on CUDA/ROCm, or Ollama). Work can be split across GPUs: start one
process per shard (``--shard I --of N``), each with its own model server, all
writing per-passage checkpoints into the same ``--output``. Each shard keeps its
own call ledger, so build cost is the sum of recorded call time and tokens.

Every passage gets up to four attempts, in order, until one parses:
  primary         NER 256 / OpenIE 512 output tokens, as in the pilot
  repair-v1       NER 512 / OpenIE 1024
  repair-compact  the same budgets with an "at most 16 triples" instruction
  repair-lenient  as compact, with repetition penalty 1.1 against loops; output cut
                  off at the limit keeps its complete entities and triples, and
                  malformed triples are dropped (HippoRAG v1 keeps only well-formed
                  ones). The row's "salvaged" field records what was cut or dropped.
Each row records the attempt that produced it, and every call, failed ones
included, is in the ledger, so retries count toward the build cost.

Passes:
  default     all passages of the shard; exits 2 if any passage fails all attempts
  --repair    the same attempts, only for passages still missing (e.g. after a crash)
  --finalize  check every passage is present, then write the HippoRAG input files
"""

import argparse
import fcntl
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from routebench.data.prepare import REVISION, digest
from routebench.inference import factory
from routebench.inference.ollama import InferenceError
from routebench.ledger import Ledger
from routebench.retrieval import hippo_extraction
from routebench.retrieval.hippo_extraction import extract_passage, load_prompts

ATTEMPTS = [("primary", {}),
            ("repair-v1", {"ner_tokens": 512, "openie_tokens": 1024}),
            ("repair-compact", {"ner_tokens": 512, "openie_tokens": 1024, "compact": True}),
            ("repair-lenient", {"ner_tokens": 512, "openie_tokens": 1024, "compact": True,
                                "repetition_penalty": 1.1, "lenient": True})]


def write_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(f".tmp{time.monotonic_ns()}")
    temporary.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def load_corpus(prepared: Path) -> list[dict]:
    raw = (prepared / "corpus.json").read_bytes()
    manifest = json.loads((prepared / "data_manifest.json").read_bytes())
    if manifest["outputs"]["corpus.json"] != digest(raw):
        raise SystemExit("Prepared corpus changed since preparation")
    corpus = json.loads(raw)
    if len({row["pid"] for row in corpus}) != len(corpus):
        raise SystemExit("Duplicate passage IDs in corpus")
    return corpus


def finalize(corpus: list[dict], output: Path, name: str, tag: str) -> None:
    checkpoint = output / "passages"
    missing = [row["pid"] for row in corpus if not (checkpoint / f'{row["pid"]}.json').exists()]
    if missing:
        raise SystemExit(f"{len(missing)} passages missing, e.g. {missing[:5]}; run --repair")
    docs = []
    for row in corpus:
        result = json.loads((checkpoint / f'{row["pid"]}.json').read_bytes())
        if result["pid"] != row["pid"] or result["passage"] != f'{row["title"]}\n{row["text"]}':
            raise SystemExit(f"Checkpoint mismatch for {row['pid']}")
        docs.append(result)
    (output / "output").mkdir(exist_ok=True)
    (output / "data").mkdir(exist_ok=True)
    write_json(output / "output" / f"openie_{name}_results_ner_{tag}_{len(docs)}.json",
               {"docs": docs})
    write_json(output / "data" / f"{name}_corpus.json",
               [{"title": row["title"], "text": row["text"]} for row in corpus])
    write_json(output / "row_to_pid.json", [row["pid"] for row in docs])
    protocols: dict[str, int] = {}
    for row in docs:
        protocols[row.get("protocol", "primary")] = protocols.get(row.get("protocol", "primary"), 0) + 1
    print(json.dumps({"finalized": len(docs), "protocols": protocols}), flush=True)


def show_failures(log: Path, pids: list[str], limit: int = 10) -> None:
    """Print each failed passage's error per attempt, so the job output explains it."""
    wanted = set(pids[:limit])
    latest: dict[tuple[str, str], str] = {}
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if record["pid"] in wanted:
                latest[(record["pid"], record["protocol"])] = record["error"][:300]
    for pid in pids[:limit]:
        for protocol, _ in ATTEMPTS:
            print(f"  {pid} {protocol}: {latest.get((pid, protocol), 'no record')}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--upstream", required=True, type=Path, help="Pinned HippoRAG v1 git checkout")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--name", default="study", help="Corpus name passed to HippoRAG")
    parser.add_argument("--tag", required=True, help="Model tag in HippoRAG file names, e.g. qwen2.5-7b")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--of", type=int, default=1)
    parser.add_argument("--repair", action="store_true")
    parser.add_argument("--finalize", action="store_true")
    parser.add_argument("--max-consecutive-failures", type=int, default=3)
    factory.add_arguments(parser)
    args = parser.parse_args()
    if not 0 <= args.shard < args.of:
        parser.error("--shard must be in [0, --of)")
    corpus = load_corpus(args.prepared)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.finalize:
        # Never finalize (and so rebuild the graph from) another corpus's extraction:
        # with RB_PARENTS set by mistake, a full study's checkpoints would pass for a smoke one.
        frozen = args.output / "inputs.json"
        corpus_digest = digest((args.prepared / "corpus.json").read_bytes())
        if frozen.exists() and json.loads(frozen.read_bytes())["corpus"] != corpus_digest:
            raise SystemExit(f"{args.output} was extracted from another prepared corpus than "
                             f"{args.prepared}; check RB_PARENTS and RB_STUDY")
        finalize(corpus, args.output, args.name, args.tag)
        return
    model_hash = factory.model_fingerprint(args)
    prompts = load_prompts(args.upstream)
    fingerprint = {
        "corpus": digest((args.prepared / "corpus.json").read_bytes()), "upstream": REVISION,
        "backend": args.backend, "model": args.model, "digest": model_hash,
        "prompts": digest(json.dumps(prompts, sort_keys=True).encode()),
        "protocol": digest(json.dumps(ATTEMPTS).encode()
                           + Path(hippo_extraction.__file__).read_bytes()),
    }
    frozen = args.output / "inputs.json"
    if frozen.exists():
        if json.loads(frozen.read_bytes()) != fingerprint:
            parser.error("Extraction inputs changed; use the original settings or a new output")
    else:
        write_json(frozen, fingerprint)
    checkpoint = args.output / "passages"
    checkpoint.mkdir(exist_ok=True)
    mine = [row for index, row in enumerate(corpus) if index % args.of == args.shard]
    label = f"shard{args.shard}of{args.of}" + ("-repair" if args.repair else "")
    with (args.output / f"worker-{label}.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Another worker owns this shard")
        ledger = Ledger(args.output / f"calls-{label}.sqlite")
        client = factory.make_client(args, ledger, model_hash)
        done = failed = consecutive = 0
        stopped = False
        failed_pids: list[str] = []
        try:
            for row in mine:
                pid = row["pid"]
                target = checkpoint / f"{pid}.json"
                if target.exists():
                    done += 1
                    continue
                passage = f'{row["title"]}\n{row["text"]}'
                result = None
                for protocol, settings in ATTEMPTS:
                    start = time.perf_counter()
                    try:
                        extraction = extract_passage(passage, prompts, client, cache=True, **settings)
                        result = {**row, **extraction, "protocol": protocol}
                        break
                    except InferenceError as exc:
                        with (args.output / f"failures-{label}.jsonl").open("a", encoding="utf-8") as log:
                            log.write(json.dumps({"pid": pid, "protocol": protocol, "error": str(exc),
                                                  "seconds": time.perf_counter() - start}) + "\n")
                if result is None:
                    failed += 1
                    failed_pids.append(pid)
                    consecutive += 1
                    if consecutive >= args.max_consecutive_failures and not args.repair:
                        print("Stopping after repeated failures; check the model server", flush=True)
                        stopped = True
                        break
                    continue
                write_json(target, result)
                done += 1
                consecutive = 0
                if done % 50 == 0:
                    print(json.dumps({"shard": label, "done": done, "of": len(mine),
                                      "failed": failed}), flush=True)
        finally:
            ledger.close()
    print(json.dumps({"shard": label, "done": done, "assigned": len(mine), "failed": failed}),
          flush=True)
    if stopped:
        raise SystemExit(3)
    if failed:
        print(f"{failed} passages failed all {len(ATTEMPTS)} attempts; see failures-{label}.jsonl",
              flush=True)
        show_failures(args.output / f"failures-{label}.jsonl", failed_pids)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
