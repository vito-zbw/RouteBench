import json
from pathlib import Path

from pytest import MonkeyPatch

from routebench.data import prepare


def test_prefix_keeps_duplicate_query_component_and_distractors(
    tmp_path: Path, monkeypatch: MonkeyPatch,
) -> None:
    corpus = [{"title": title, "text": f"{title} text"} for title in ("A", "B", "Distractor")]
    rows = [{
        "id": parent, "answerable": True, "question": question, "answer": "A",
        "answer_aliases": [], "paragraphs": [
            {"idx": 7, "title": "A", "paragraph_text": "A text", "is_supporting": True},
            {"idx": 9, "title": "Distractor", "paragraph_text": "Distractor text",
             "is_supporting": False},
        ], "question_decomposition": [
            {"id": 153, "question": "Shared question", "answer": "A", "paragraph_support_idx": 7},
        ],
    } for parent, question in (("first", "First parent?"), ("second", "Second parent?"))]
    sources = {}
    for name, data in (("musique.json", rows), ("musique_corpus.json", corpus)):
        raw = json.dumps(data).encode()
        (tmp_path / name).write_bytes(raw)
        sources[name] = (len(data), prepare.digest(raw))
    monkeypatch.setattr(prepare, "SOURCES", sources)
    target = tmp_path / "prefix"
    manifest = prepare.prepare(tmp_path, target, parents=1)
    assert manifest["parents"] == 2
    assert manifest["passages"] == 2
    assert manifest["components"] == 1
    assert [row["pid"] for row in json.loads((target / "corpus.json").read_bytes())] == [
        "p00000", "p00002",
    ]
    assert all(set(row) == {"qid", "parent_id", "text"} for row in json.loads(
        (target / "queries.json").read_bytes(),
    ))
