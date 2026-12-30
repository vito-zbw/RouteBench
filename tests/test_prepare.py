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
    monkeypatch.setitem(prepare.PINNED, "musique", sources)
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


def test_two_wiki_templated_singles_and_title_supports(
    tmp_path: Path, monkeypatch: MonkeyPatch,
) -> None:
    corpus = [{"title": t, "text": f"{t} said."} for t in ("Film", "Director", "Other")]
    rows = [{
        "_id": "w1", "type": "compositional", "question": "Who directed Film's director?",
        "answer": "1950", "supporting_facts": [["Film", 0], ["Director", 0]],
        "context": [[t, [f"{t} said."]] for t in ("Film", "Director", "Other")],
        "evidences": [["Film", "director", "Director"], ["Director", "date of birth", "1950"],
                      ["Nowhere", "x", "y"]],
    }]
    sources = {}
    for name, data in (("2wikimultihopqa.json", rows), ("2wikimultihopqa_corpus.json", corpus)):
        raw = json.dumps(data).encode()
        (tmp_path / name).write_bytes(raw)
        sources[name] = (len(data), prepare.digest(raw))
    monkeypatch.setitem(prepare.PINNED, "2wikimultihopqa", sources)
    manifest = prepare.prepare(tmp_path, tmp_path / "out", dataset="2wikimultihopqa")
    assert manifest["derived_questions"] == 2
    assert manifest["dataset_notes"]["evidence_without_support"] == 1
    gold = {r["qid"]: r for r in json.loads((tmp_path / "out" / "evaluation.json").read_bytes())}
    assert gold["w1/m"]["support_ids"] == ["p00000", "p00001"]
    assert gold["w1/e2"]["answers"] == ["1950"] and gold["w1/e2"]["support_ids"] == ["p00001"]
    texts = [q["text"] for q in json.loads((tmp_path / "out" / "queries.json").read_bytes())]
    assert "What is the date of birth of Director?" in texts
