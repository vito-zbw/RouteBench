"""Stage complete RouteBench passage extractions in the original HippoRAG v1 layout."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

UPSTREAM_FILE = "openie_musique_results_ner_gpt-3.5-turbo-1106_11656.json"
UPSTREAM_SHA256 = "0c2d543028a3b24ab600f6b812f54eafb057b9935fcc632875427a30816f9b92"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pilot", type=Path)
    source.add_argument("--upstream", type=Path, help="Pinned checkout for reused extractions")
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New v1 working directory")
    args = parser.parse_args()
    raw_corpus = (args.prepared / "corpus.json").read_bytes()
    manifest = json.loads((args.prepared / "data_manifest.json").read_bytes())
    if sha256(raw_corpus).hexdigest() != manifest["outputs"]["corpus.json"]:
        parser.error("Corpus differs from the frozen manifest")
    corpus = json.loads(raw_corpus)
    if args.upstream:
        raw = (args.upstream / "output" / UPSTREAM_FILE).read_bytes()
        if sha256(raw).hexdigest() != UPSTREAM_SHA256:
            parser.error("Extraction artifact differs from the pinned release")
        upstream_docs = json.loads(raw)["docs"]
        if len(upstream_docs) != len(corpus) or any(
            row["passage"] != f'{p["title"]}\n{p["text"]}'
            for row, p in zip(upstream_docs, corpus, strict=True)
        ):
            parser.error("Extraction artifact and full corpus differ in count or order")
        docs = [{**row, "pid": p["pid"]} for row, p in zip(upstream_docs, corpus, strict=True)]
        dataset = "musique"
        model = "gpt-3.5-turbo-1106"
        extraction_source = {"source": UPSTREAM_FILE, "sha256": UPSTREAM_SHA256, "build_seconds": None}
    else:
        rows = [
            json.loads(line) for line in (args.pilot / "passages.jsonl").read_text().splitlines()
        ]
        selected = json.loads((args.pilot / "inputs.json").read_text())["sample"]
        sample = [row for row in rows if row["phase"] == "sample"]
        if [row["pid"] for row in sample] != selected or any(row["error"] for row in sample):
            parser.error("Pilot subset is incomplete or contains failed extractions")
        by_pid = {row["pid"]: row for row in sample}
        docs = []
        for passage in corpus:
            pid = passage["pid"]
            if pid not in by_pid:
                continue
            extraction = by_pid[pid]
            if extraction["passage"] != f'{passage["title"]}\n{passage["text"]}':
                parser.error(f"Extraction and corpus mismatch for {pid}")
            docs.append({
                **passage, **{field: extraction[field] for field in (
                    "passage", "extracted_entities", "extracted_triples",
                )},
            })
        if len(docs) != len(sample) or len(by_pid) != len(sample):
            parser.error("Extraction IDs are duplicated or absent from the corpus")
        dataset = "smoke"
        model = "qwen2.5-7b"
        extraction_source = {"source": "local_extraction_pilot", "build_seconds": None}
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "output").mkdir()
    (args.output / "data").mkdir()
    (args.output / "output" / f"openie_{dataset}_results_ner_{model}_{len(docs)}.json").write_text(
        json.dumps({"docs": docs}, ensure_ascii=False), encoding="utf-8",
    )
    (args.output / "data" / f"{dataset}_corpus.json").write_text(
        json.dumps([{"title": row["title"], "text": row["text"]} for row in docs], ensure_ascii=False),
        encoding="utf-8",
    )
    (args.output / "extraction_source.json").write_text(
        json.dumps(extraction_source, indent=2), encoding="utf-8",
    )
    (args.output / "row_to_pid.json").write_text(
        json.dumps([row["pid"] for row in docs]), encoding="utf-8",
    )


if __name__ == "__main__":
    main()
