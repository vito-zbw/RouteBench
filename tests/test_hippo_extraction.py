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


def test_salvage_keeps_complete_items_from_cut_off_output() -> None:
    from routebench.retrieval.hippo_extraction import salvage_entities, salvage_triples
    entities, dropped = salvage_entities('{"named_entities": ["Ada", "", "Birch", "Cha')
    assert (entities, dropped) == (["Ada", "Birch"], 1)
    cut = '{"triples": [["Ada", "visited", "Birch"], ["Ada", "met \\"Bo\\"", "Cy"], ["Ada", "li'
    triples, dropped = salvage_triples(cut)
    assert triples == [["Ada", "visited", "Birch"], ["Ada", 'met "Bo"', "Cy"]] and dropped == 0
    whole = json.dumps({"triples": [["Ada", "visited", ""], ["Ada", "visited", "Birch"], ["x"]]})
    assert salvage_triples(whole) == ([["Ada", "visited", "Birch"]], 2)


def test_lenient_attempt_accepts_truncated_openie(tmp_path: Path) -> None:
    from routebench.inference.openai_compat import OpenAICompatClient
    sent = []
    replies = iter([
        ('{"named_entities": ["Ada", "Birch"]}', "stop"),
        ('{"triples": [["Ada", "visited", "Birch"], ["Ada", "visited", "Bir', "length"),
    ])

    def transport(_url: str, payload: dict[str, Any], _timeout: float) -> dict[str, Any]:
        sent.append(payload)
        content, finish = next(replies)
        return {"model": "m", "choices": [{"message": {"content": content},
                                           "finish_reason": finish}], "usage": {}}

    ledger = Ledger(tmp_path / "calls.sqlite")
    client = OpenAICompatClient(ledger, model="m", digest="rev", transport=transport)
    prompts = {
        "ner_instruction": "Find entities", "openie_post_ner_instruction": "Find triples",
        "one_shot_passage": "Example", "one_shot_passage_entities": '{"named_entities":[]}',
        "one_shot_passage_triples": '{"triples":[]}', "ner_user_input": "{user_input}",
        "openie_post_ner_frame": "{passage}\n{named_entity_json}",
    }
    result = extract_passage("Ada visited Birch.", prompts, client, openie_tokens=1024,
                             repetition_penalty=1.1, lenient=True)
    assert result["extracted_triples"] == [["Ada", "visited", "Birch"]]
    assert result["salvaged"]["openie_truncated"] and not result["salvaged"]["ner_truncated"]
    assert sent[1]["repetition_penalty"] == 1.1 and sent[1]["max_tokens"] == 1024
    ledger.close()


def test_query_entities_recover_from_cut_off_output() -> None:
    from routebench.inference.ollama import InferenceError, Result
    from routebench.retrieval.hippo_extraction import extract_query_entities

    prompts = {"query_prompt_one_shot_input": "Q", "query_prompt_one_shot_output": "{}",
               "query_prompt_template": "{}"}

    class Client:
        def __init__(self, script: dict[int, Any]) -> None:
            self.script = script

        def chat(self, _prompt: str, *, num_predict: int, **_: Any) -> Any:
            outcome = self.script[num_predict]
            if isinstance(outcome, Exception):
                raise outcome
            return Result(outcome[0], 1, num_predict, False, outcome[1])

    whole = json.dumps({"named_entities": ["Ada", "Oslo"]})
    assert extract_query_entities("Who?", prompts, Client(
        {128: ('{"named_entities": ["Ada", "Os', True), 256: (whole, False)})) == ["Ada", "Oslo"]
    assert extract_query_entities("Who?", prompts, Client(
        {128: ('{"named_entities": ["Ada", "Os', True),
         256: ('{"named_entities": ["Ada", "Oslo", "Be', True)})) == ["Ada", "Oslo"]
    assert extract_query_entities("Who?", prompts, Client(
        {128: InferenceError("bad"), 256: InferenceError("bad")})) == []
