import json
from pathlib import Path
from typing import Any

from routebench.inference.ollama import OllamaClient
from routebench.ledger import Ledger
from routebench.retrieval.hippo_extraction import extract_passage


def test_extraction_preserves_roles_and_retries_invalid_triples(tmp_path: Path) -> None:
    payloads = []
    responses = iter([
        {"named_entities": ["Birch", "Ada", "Ada"]},
        {"triples": [["Ada", "visited"]]},
        {"triples": [["Ada", "visited", "Birch"]]},
    ])

    def transport(_url: str, payload: dict[str, Any], _timeout: float) -> dict[str, Any]:
        payloads.append(payload)
        return {"model": "fixture", "message": {"content": json.dumps(next(responses))}}

    ledger = Ledger(tmp_path / "calls.sqlite")
    client = OllamaClient(ledger, model="fixture", digest="fixture", transport=transport)
    prompts = {
        "ner_instruction": "Find entities", "openie_post_ner_instruction": "Find triples",
        "one_shot_passage": "Example", "one_shot_passage_entities": '{"named_entities":[]}',
        "one_shot_passage_triples": '{"triples":[]}', "ner_user_input": "{user_input}",
        "openie_post_ner_frame": "{passage}\n{named_entity_json}",
    }
    result = extract_passage("Ada visited Birch.", prompts, client)
    assert result["extracted_entities"] == ["Ada", "Birch"]
    assert result["extracted_triples"] == [["Ada", "visited", "Birch"]]
    assert [m["role"] for m in payloads[0]["messages"]] == ["system", "user", "assistant", "user"]
    assert payloads[1]["messages"][-1]["content"].endswith('{"named_entities": ["Ada", "Birch"]}')
    assert ledger.connection.execute("SELECT status FROM attempts ORDER BY rowid").fetchall() == [
        ("ok",), ("failed",), ("ok",),
    ]
    ledger.close()
