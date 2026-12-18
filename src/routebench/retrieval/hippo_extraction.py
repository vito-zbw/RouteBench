"""Route the two passage extraction calls from HippoRAG v1 through a local model server."""

import ast
import json
import subprocess
from pathlib import Path
from typing import Any

from routebench.data.prepare import REVISION

NER_SCHEMA = {
    "type": "object",
    "properties": {"named_entities": {"type": "array", "items": {"type": "string"}}},
    "required": ["named_entities"],
}
TRIPLE_SCHEMA = {
    "type": "object",
    "properties": {"triples": {
        "type": "array",
        "items": {"type": "array", "minItems": 3, "maxItems": 3, "items": {"type": "string"}},
    }},
    "required": ["triples"],
}


def load_prompts(checkout: Path, *, query: bool = False) -> dict[str, str]:
    path = ("src/named_entity_extraction_parallel.py" if query
            else "src/openie_extraction_instructions.py")
    source = subprocess.check_output(
        ["git", "-C", str(checkout), "show", f"{REVISION}:{path}"], text=True,
    )
    strings = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
            target = node.targets[0]
            if isinstance(target, ast.Name) and isinstance(node.value.value, str):
                strings[target.id] = node.value.value
    return strings


def validate_entities(value: dict[str, Any]) -> None:
    entities = value["named_entities"]
    if not isinstance(entities, list) or any(
        not isinstance(entity, str) or not entity.strip() for entity in entities
    ):
        raise ValueError("Named entities must be nonempty strings")


def validate_triples(value: dict[str, Any]) -> None:
    triples = value["triples"]
    if not isinstance(triples, list):
        raise TypeError("Triples must be an array")
    for triple in triples:
        if not isinstance(triple, list) or len(triple) != 3 or any(
            not isinstance(part, str) or not part.strip() for part in triple
        ):
            raise ValueError("Each triple must contain three nonempty strings")


COMPACT = ("\nReturn at most 16 concise triples covering the most important facts.")


def extract_passage(
    passage: str, prompts: dict[str, str], client: Any, *, cache: bool = False,
    ner_tokens: int = 256, openie_tokens: int = 512, compact: bool = False,
) -> dict[str, Any]:
    """``ner_tokens``/``openie_tokens``/``compact`` are only raised for the repair pass."""
    ner_messages = [
        {"role": "system", "content": prompts["ner_instruction"]},
        {"role": "user", "content": f'Paragraph:\n```\n{prompts["one_shot_passage"]}\n```\n'},
        {"role": "assistant", "content": prompts["one_shot_passage_entities"]},
        {"role": "user", "content": prompts["ner_user_input"].format(user_input=passage)},
    ]
    ner = client.chat("", stage=f"v1-ner:{REVISION}", messages=ner_messages, schema=NER_SCHEMA,
                      validate=validate_entities, num_predict=ner_tokens, cache=cache)
    entities = sorted(set(json.loads(ner.content)["named_entities"]))
    frame = prompts["openie_post_ner_frame"]
    triple_messages = [
        {"role": "system", "content": prompts["openie_post_ner_instruction"]
         + (COMPACT if compact else "")},
        {"role": "user", "content": frame.format(
            passage=prompts["one_shot_passage"], named_entity_json=prompts["one_shot_passage_entities"],
        )},
        {"role": "assistant", "content": prompts["one_shot_passage_triples"]},
        {"role": "user", "content": frame.format(
            passage=passage, named_entity_json=json.dumps({"named_entities": entities}),
        )},
    ]
    openie = client.chat("", stage=f"v1-openie:{REVISION}", messages=triple_messages,
                         schema=TRIPLE_SCHEMA, validate=validate_triples,
                         num_predict=openie_tokens, cache=cache)
    return {
        "passage": passage, "extracted_entities": entities,
        "extracted_triples": json.loads(openie.content)["triples"],
    }


def extract_query_entities(
    question: str, prompts: dict[str, str], client: Any,
) -> list[str]:
    messages = [
        {"role": "system", "content": "You're a very effective entity extraction system."},
        {"role": "user", "content": prompts["query_prompt_one_shot_input"]},
        {"role": "assistant", "content": prompts["query_prompt_one_shot_output"]},
        {"role": "user", "content": prompts["query_prompt_template"].format(question)},
    ]
    result = client.chat("", stage=f"v1-query-ner:{REVISION}", messages=messages,
                         schema=NER_SCHEMA, validate=validate_entities, num_predict=128)
    return list(json.loads(result.content)["named_entities"])
