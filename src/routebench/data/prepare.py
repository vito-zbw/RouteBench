"""Prepare the pinned HippoRAG MuSiQue cohort for offline evaluation."""

import argparse
import hashlib
import json
import tempfile
import unicodedata
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from typing import Any

from routebench.data.decompose import Step, resolve_steps

REVISION = "b144c46df14cabe5f5822d8caded4bec5f709461"
SOURCES = {
    "musique.json": (1000, "98ed4e21d3076532f6388d42320fb809599c63a0d8dffca8ece5e41922be6b46"),
    "musique_corpus.json": (
        11656, "73157a03ce3f0b1a5673dd5dc12bb970c24976dbffc688af9eecdd758c97ffcb"
    ),
}
SHARES = {"train": 70, "validation": 15, "test": 15}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def allocate(
    groups: dict[str, list[str]], hops: dict[str, int], seed: int,
) -> tuple[dict[str, str], list[list[str]]]:
    totals = Counter(hops.values())
    counts = {split: Counter() for split in SHARES}
    assignment: dict[str, str] = {}
    strata: dict[tuple[str, int], list[list[str]]] = defaultdict(list)

    def seeded(value: str) -> str:
        return digest(f"{seed}:{value}".encode())

    for root in sorted(groups, key=lambda key: (-len(groups[key]), seeded(key))):
        members = groups[root]
        composition = Counter(hops[parent] for parent in members)
        split = max(SHARES, key=lambda name: (
            sum(size * (SHARES[name] * totals[hop] - 100 * counts[name][hop])
                for hop, size in composition.items()),
            seeded(f"{root}:{name}"),
        ))
        counts[split].update(composition)
        assignment.update(dict.fromkeys(members, split))
        dominant = max(composition, key=lambda hop: (composition[hop], hop))
        strata[split, dominant].append(members)

    scheduled = []
    for stratum, components in strata.items():
        components.sort(key=lambda members: seeded(members[0]))
        total = sum(map(len, components))
        offset = 0
        for members in components:
            scheduled.append((Fraction(2 * offset + len(members), 2 * total), stratum, members))
            offset += len(members)
    return assignment, [members for _, _, members in sorted(scheduled)]


def prepare(
    source: Path, destination: Path, seed: int = 42, *, parents: int | None = None,
) -> dict[str, Any]:
    if parents is not None and not 1 <= parents <= SOURCES["musique.json"][0]:
        raise ValueError("Requested parent count must be between 1 and 1000")
    if destination.exists():
        raise ValueError("Output already exists; use a new destination")
    loaded = {}
    inputs = {}
    for name, (count, expected_hash) in SOURCES.items():
        raw = (source / name).read_bytes()
        if digest(raw) != expected_hash:
            raise ValueError(f"Unexpected pinned source hash for {name}")
        loaded[name] = json.loads(raw)
        if len(loaded[name]) != count:
            raise ValueError(f"Unexpected row count for {name}")
        inputs[name] = {"bytes": len(raw), "sha256": expected_hash, "rows": count}

    corpus = []
    by_text: dict[tuple[str, str], list[str]] = defaultdict(list)
    for index, passage in enumerate(loaded["musique_corpus.json"]):
        pid = f"p{index:05d}"
        corpus.append({"pid": pid, **passage})
        by_text[normalize(passage["title"]), normalize(passage["text"])].append(pid)

    queries = []
    gold = []
    support_map = {}
    hops = {}
    roots = {}
    first_parent = {}
    normalized_queries = {}

    def root(parent: str) -> str:
        while roots[parent] != parent:
            roots[parent] = roots[roots[parent]]
            parent = roots[parent]
        return parent

    for row in loaded["musique.json"]:
        parent = row["id"]
        if parent in roots or not row["answerable"]:
            raise ValueError(f"Duplicate or unanswerable parent {parent}")
        roots[parent] = parent
        supports = {}
        paragraph_ids = set()
        for paragraph in row["paragraphs"]:
            idx = paragraph["idx"]
            if idx in paragraph_ids:
                raise ValueError(f"Duplicate local paragraph index for {parent}")
            paragraph_ids.add(idx)
            if paragraph["is_supporting"]:
                key = normalize(paragraph["title"]), normalize(paragraph["paragraph_text"])
                if key not in by_text:
                    raise ValueError(f"Unmapped support for {parent}, paragraph {idx}")
                supports[idx] = by_text[key]
        support_map[parent] = supports
        # MuSiQue references use one-based positions, while step IDs are source IDs.
        steps = resolve_steps([
            Step(position, step["question"], step["answer"], step["paragraph_support_idx"])
            for position, step in enumerate(row["question_decomposition"], start=1)
        ])
        hops[parent] = len(steps)
        if not supports or set(supports) != {step.support_idx for step in steps}:
            raise ValueError(f"Support and decomposition mismatch for {parent}")
        parent_answers = list(dict.fromkeys([row["answer"], *row["answer_aliases"]]))
        evidence = list(dict.fromkeys(values[0] for values in supports.values()))
        records = [(f"{parent}/m", row["question"], "multi", None, parent_answers, evidence)]
        records.extend(
            (f"{parent}/s{step.step_id}", step.question, "single", step.step_id,
             [step.answer], [supports[step.support_idx][0]]) for step in steps
        )
        for qid, question, kind, step_id, answers, support_ids in records:
            key = normalize(question).casefold()
            if not key or not answers[0].strip():
                raise ValueError(f"Empty question or answer for {qid}")
            previous = first_parent.setdefault(key, parent)
            roots[root(parent)] = root(previous)
            normalized_queries[qid] = key
            queries.append({"qid": qid, "parent_id": parent, "text": question})
            gold.append({
                "qid": qid, "kind": kind, "hop_count": 1 if step_id else len(steps),
                "step_id": step_id, "answers": answers, "support_ids": support_ids,
                "gold_conditioned": step_id is not None,
            })

    groups: dict[str, list[str]] = defaultdict(list)
    for parent in sorted(hops):
        groups[root(parent)].append(parent)
    splits, schedule = allocate(groups, hops, seed)
    if parents is not None:
        scope = set()
        for component in schedule:
            scope.update(component)
            if len(scope) >= parents:
                break
        schedule = [component for component in schedule if component[0] in scope]
        splits = {parent: splits[parent] for parent in scope}
        hops = {parent: hops[parent] for parent in scope}
        support_map = {parent: support_map[parent] for parent in scope}
        queries = [query for query in queries if query["parent_id"] in scope]
        qids = {query["qid"] for query in queries}
        gold = [record for record in gold if record["qid"] in qids]
        selected_pids = set()
        for row in loaded["musique.json"]:
            if row["id"] in scope:
                for paragraph in row["paragraphs"]:
                    key = normalize(paragraph["title"]), normalize(paragraph["paragraph_text"])
                    if key not in by_text:
                        raise ValueError("Scoped candidate passage missing from the pinned corpus")
                    selected_pids.update(by_text[key])
        corpus = [passage for passage in corpus if passage["pid"] in selected_pids]
    query_splits = {}
    passages_by_split: dict[str, set[str]] = defaultdict(set)
    answers_by_split: dict[str, set[str]] = defaultdict(set)
    for query, record in zip(queries, gold, strict=True):
        split = splits[query["parent_id"]]
        record["split"] = split
        passages_by_split[split].update(record["support_ids"])
        answers_by_split[split].update(normalize(answer).casefold() for answer in record["answers"])
        key = normalized_queries[query["qid"]]
        if query_splits.setdefault(key, split) != split:
            raise ValueError("Normalized question overlaps across splits")

    corpus_pids = {passage["pid"] for passage in corpus}
    equivalents = {
        ids[0]: ids for ids in by_text.values() if len(ids) > 1 and ids[0] in corpus_pids
    }
    counts = Counter(splits.values())
    manifest = {
        "upstream": "https://github.com/OSU-NLP-Group/HippoRAG",
        "revision": REVISION,
        "fetch_command": 'sh scripts/fetch.sh "$HOME/HippoRAG-v1"',
        "license": "Upstream code: MIT. Dataset terms were not verified for redistribution.",
        "inputs": inputs, "seed": seed, "parents": len(hops), "passages": len(corpus),
        "derived_questions": len(queries) - len(hops),
        "parents_by_hop": dict(Counter(hops.values())),
        "parents_by_split": dict(counts),
        "questions_by_split": dict(Counter(row["split"] for row in gold)),
        "components": len(schedule), "largest_component": max(map(len, schedule)),
        "equivalent_pid_groups": len(equivalents), "unresolved": 0,
        "normalized_question_cross_split_overlap": 0,
        "support_and_answer_overlap": {
            f"{left}/{right}": {
                "support_ids": len(passages_by_split[left] & passages_by_split[right]),
                "normalized_answers": len(answers_by_split[left] & answers_by_split[right]),
            }
            for left, right in combinations(SHARES, 2)
        },
        "entity_overlap": None,

    }
    if parents is not None:
        manifest["requested_parent_prefix"] = parents
    payloads = {
        "corpus": corpus, "queries": queries, "evaluation": gold, "support_map": support_map,
        "equivalent_pids": equivalents, "split": {"parents": splits, "components": schedule},
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        staged = Path(temporary) / "prepared"
        staged.mkdir()
        hashes = {}
        for name, payload in payloads.items():
            filename = f"{name}.json"
            content = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()
            (staged / filename).write_bytes(content)
            hashes[filename] = digest(content)
        manifest["outputs"] = hashes
        (staged / "data_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        staged.rename(destination)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Pinned checkout's data directory")
    parser.add_argument("--output", required=True, type=Path, help="New private artifact directory")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--parents", type=int, help="Build a reduced corpus from a complete parent prefix")
    args = parser.parse_args()
    try:
        print(json.dumps(prepare(args.source, args.output, args.seed, parents=args.parents), indent=2))
    except (OSError, ValueError) as exc:
        parser.exit(2, f"prepare: {exc}\n")


if __name__ == "__main__":
    main()
