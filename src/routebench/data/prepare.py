"""Prepare a pinned HippoRAG v1 cohort (MuSiQue, 2WikiMultiHopQA or HotpotQA)."""

import argparse
import hashlib
import json
import tempfile
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from typing import Any

from routebench.data.decompose import Step, resolve_steps

REVISION = "b144c46df14cabe5f5822d8caded4bec5f709461"
# Files released in data/ of HippoRAG v1.0.0, with their row counts and SHA-256.
PINNED = {
    "musique": {
        "musique.json": (1000, "98ed4e21d3076532f6388d42320fb809599c63a0d8dffca8ece5e41922be6b46"),
        "musique_corpus.json": (
            11656, "73157a03ce3f0b1a5673dd5dc12bb970c24976dbffc688af9eecdd758c97ffcb"),
    },
    "2wikimultihopqa": {
        "2wikimultihopqa.json": (
            1000, "895cba294064df0c3302c76847b1fc08d99b5619f7663dfaa3b65cd780f1cac4"),
        "2wikimultihopqa_corpus.json": (
            6119, "9d6e352952aafb18dab22bf8195039461321a44a949df902ae83bce134ad238a"),
    },
    "hotpotqa": {
        "hotpotqa.json": (1000, "64654fe78f44ffe6dabd44693743bf620e6051613a6241b4568583ce233f3b2c"),
        "hotpotqa_corpus.json": (
            9221, "61776e344b99aaf1c0507df6ecc78b203b92c25e12734f8b86a4e8018a56c217"),
    },
}
SOURCES = PINNED["musique"]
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


DATASETS = ("musique", "2wikimultihopqa", "hotpotqa")


@dataclass
class Parent:
    """One original multi-hop question, its support passages and any derived singles."""
    id: str
    question: str
    answers: list[str]
    supports: dict[Any, list[str]]
    hops: int
    stratum: Any
    singles: list[tuple[int | str, str, str, Any]]
    candidates: list[tuple[str, str]]


def _load_pinned(source: Path, dataset: str) -> tuple[dict[str, Any], dict[str, Any]]:
    loaded = {}
    inputs = {}
    for name, (count, expected_hash) in PINNED[dataset].items():
        raw = (source / name).read_bytes()
        if digest(raw) != expected_hash:
            raise ValueError(f"Unexpected pinned source hash for {name}")
        loaded[name] = json.loads(raw)
        if len(loaded[name]) != count:
            raise ValueError(f"Unexpected row count for {name}")
        inputs[name] = {"bytes": len(raw), "sha256": expected_hash, "rows": count}
    return loaded, inputs


def _musique(loaded: dict[str, Any]) -> tuple[list[dict[str, str]], list[Parent], dict]:
    passages = [{"title": p["title"], "text": p["text"]} for p in loaded["musique_corpus.json"]]
    by_text = _index_by_text(passages)
    parents = []
    for row in loaded["musique.json"]:
        parent = row["id"]
        if not row["answerable"]:
            raise ValueError(f"Unanswerable parent {parent}")
        supports = {}
        paragraph_ids = set()
        candidates = []
        for paragraph in row["paragraphs"]:
            idx = paragraph["idx"]
            if idx in paragraph_ids:
                raise ValueError(f"Duplicate local paragraph index for {parent}")
            paragraph_ids.add(idx)
            key = normalize(paragraph["title"]), normalize(paragraph["paragraph_text"])
            candidates.append(key)
            if paragraph["is_supporting"]:
                if key not in by_text:
                    raise ValueError(f"Unmapped support for {parent}, paragraph {idx}")
                supports[idx] = by_text[key]
        # MuSiQue references use one-based positions, while step IDs are source IDs.
        steps = resolve_steps([
            Step(position, step["question"], step["answer"], step["paragraph_support_idx"])
            for position, step in enumerate(row["question_decomposition"], start=1)
        ])
        if not supports or set(supports) != {step.support_idx for step in steps}:
            raise ValueError(f"Support and decomposition mismatch for {parent}")
        parents.append(Parent(
            parent, row["question"], list(dict.fromkeys([row["answer"], *row["answer_aliases"]])),
            supports, len(steps), len(steps),
            [(step.step_id, step.question, step.answer, step.support_idx) for step in steps],
            candidates,
        ))
    return passages, parents, {"singles": "gold decomposition, placeholders resolved"}


def _titled(loaded: dict[str, Any], dataset: str) -> tuple[list[dict[str, str]], list[Parent], dict]:
    """2WikiMultiHopQA and HotpotQA: passages are whole Wikipedia paragraphs keyed by title."""
    if dataset == "2wikimultihopqa":
        passages = [{"title": p["title"], "text": p["text"]}
                    for p in loaded["2wikimultihopqa_corpus.json"]]
        rows = loaded["2wikimultihopqa.json"]
    else:
        passages = [{"title": title, "text": "".join(sentences).strip()}
                    for title, sentences in loaded["hotpotqa_corpus.json"].items()]
        rows = loaded["hotpotqa.json"]
    by_title: dict[str, list[str]] = defaultdict(list)
    for index, passage in enumerate(passages):
        by_title[normalize(passage["title"]).casefold()].append(f"p{index:05d}")
    by_text = _index_by_text(passages)
    parents = []
    skipped = {"unmapped_support_parents": 0, "evidence_without_support": 0,
               "identical_duplicate_rows": 0}
    seen_rows: dict[str, Any] = {}
    for row in rows:
        if row["_id"] in seen_rows:
            if seen_rows[row["_id"]] != row:
                raise ValueError(f"Conflicting duplicate parent {row['_id']}")
            skipped["identical_duplicate_rows"] += 1
            continue
        seen_rows[row["_id"]] = row
        titles = list(dict.fromkeys(title for title, _ in row["supporting_facts"]))
        supports = {title: by_title.get(normalize(title).casefold(), []) for title in titles}
        if not titles or any(not pids for pids in supports.values()):
            skipped["unmapped_support_parents"] += 1
            continue
        candidates = []
        for title, sentences in row["context"]:
            text = (" " if dataset == "2wikimultihopqa" else "").join(sentences).strip()
            key = normalize(title), normalize(text)
            if key not in by_text:
                pids = by_title.get(normalize(title).casefold(), [])
                key = (normalize(passages[int(pids[0][1:])]["title"]),
                       normalize(passages[int(pids[0][1:])]["text"])) if pids else key
            candidates.append(key)
        singles = []
        if dataset == "2wikimultihopqa":
            lookup = {normalize(title).casefold(): title for title in titles}
            for number, (subject, relation, obj) in enumerate(row["evidences"], start=1):
                title = lookup.get(normalize(subject).casefold())
                if title is None or not str(obj).strip():
                    skipped["evidence_without_support"] += 1
                    continue
                question = f"What is the {relation} of {subject}?"
                singles.append((f"e{number}", question, str(obj), title))
        parents.append(Parent(row["_id"], row["question"], [row["answer"]], supports,
                              len(titles), row["type"], singles, candidates))
    singles_note = ("templated from evidence triples: 'What is the <relation> of <subject>?'"
                    if dataset == "2wikimultihopqa" else "none (no gold decomposition)")
    return passages, parents, {"singles": singles_note, **skipped}


def _index_by_text(passages: list[dict[str, str]]) -> dict[tuple[str, str], list[str]]:
    by_text: dict[tuple[str, str], list[str]] = defaultdict(list)
    for index, passage in enumerate(passages):
        by_text[normalize(passage["title"]), normalize(passage["text"])].append(f"p{index:05d}")
    return by_text


def prepare(
    source: Path, destination: Path, seed: int = 42, *, parents: int | None = None,
    dataset: str = "musique",
) -> dict[str, Any]:
    if dataset not in DATASETS:
        raise ValueError(f"dataset must be one of {DATASETS}")
    if destination.exists():
        raise ValueError("Output already exists; use a new destination")
    loaded, inputs = _load_pinned(source, dataset)
    raw_passages, records, notes = (
        _musique(loaded) if dataset == "musique" else _titled(loaded, dataset))
    if parents is not None and not 1 <= parents <= len(records):
        raise ValueError(f"Requested parent count must be between 1 and {len(records)}")
    corpus = [{"pid": f"p{index:05d}", **passage} for index, passage in enumerate(raw_passages)]
    by_text = _index_by_text(raw_passages)

    queries = []
    gold = []
    support_map = {}
    hops = {}
    strata = {}
    roots = {}
    first_parent = {}
    normalized_queries = {}
    candidates_by_parent = {}

    def root(parent: str) -> str:
        while roots[parent] != parent:
            roots[parent] = roots[roots[parent]]
            parent = roots[parent]
        return parent

    for record in records:
        parent = record.id
        if parent in roots:
            raise ValueError(f"Duplicate parent {parent}")
        roots[parent] = parent
        support_map[parent] = record.supports
        hops[parent] = record.hops
        strata[parent] = record.stratum
        candidates_by_parent[parent] = record.candidates
        evidence = list(dict.fromkeys(values[0] for values in record.supports.values()))
        items = [(f"{parent}/m", record.question, "multi", None, record.answers, evidence)]
        items.extend(
            (f"{parent}/s{step_id}" if isinstance(step_id, int) else f"{parent}/{step_id}",
             question, "single", step_id, [answer],
             [record.supports[key][0]]) for step_id, question, answer, key in record.singles
        )
        for qid, question, kind, step_id, answers, support_ids in items:
            key = normalize(question).casefold()
            if not key or not answers[0].strip():
                raise ValueError(f"Empty question or answer for {qid}")
            previous = first_parent.setdefault(key, parent)
            roots[root(parent)] = root(previous)
            normalized_queries[qid] = key
            queries.append({"qid": qid, "parent_id": parent, "text": question})
            gold.append({
                "qid": qid, "kind": kind, "hop_count": 1 if step_id else record.hops,
                "step_id": step_id, "answers": answers, "support_ids": support_ids,
                "gold_conditioned": step_id is not None,
                # Kept out of MuSiQue records so its prepared hashes match earlier runs.
                **({} if dataset == "musique" else {"stratum": str(record.stratum)}),
            })

    groups: dict[str, list[str]] = defaultdict(list)
    for parent in sorted(hops):
        groups[root(parent)].append(parent)
    splits, schedule = allocate(groups, strata, seed)
    if parents is not None:
        scope = set()
        for component in schedule:
            scope.update(component)
            if len(scope) >= parents:
                break
        schedule = [component for component in schedule if component[0] in scope]
        splits = {parent: splits[parent] for parent in scope}
        hops = {parent: hops[parent] for parent in scope}
        strata = {parent: strata[parent] for parent in scope}
        support_map = {parent: support_map[parent] for parent in scope}
        queries = [query for query in queries if query["parent_id"] in scope]
        qids = {query["qid"] for query in queries}
        gold = [record for record in gold if record["qid"] in qids]
        selected_pids = set()
        for parent in scope:
            for key in candidates_by_parent[parent]:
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
        "dataset": dataset, "dataset_notes": notes,
        "upstream": "https://github.com/OSU-NLP-Group/HippoRAG",
        "revision": REVISION,
        "fetch_command": 'sh scripts/fetch.sh "$HOME/HippoRAG-v1"',
        "license": "Upstream code: MIT. Dataset terms were not verified for redistribution.",
        "inputs": inputs, "seed": seed, "parents": len(hops), "passages": len(corpus),
        "derived_questions": len(queries) - len(hops),
        "parents_by_hop": dict(Counter(hops.values())),
        "parents_by_stratum": {str(k): v for k, v in Counter(strata.values()).items()},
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
    parser.add_argument("--dataset", choices=DATASETS, default="musique")
    args = parser.parse_args()
    try:
        print(json.dumps(prepare(args.source, args.output, args.seed, parents=args.parents,
                                 dataset=args.dataset), indent=2))
    except (OSError, ValueError) as exc:
        parser.exit(2, f"prepare: {exc}\n")


if __name__ == "__main__":
    main()
