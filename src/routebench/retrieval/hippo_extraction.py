"""Route the two passage extraction calls from HippoRAG v1 through a local model server."""

import ast
import json
import re
import subprocess
from pathlib import Path
from typing import Any

from routebench.data.prepare import REVISION
from routebench.inference.ollama import InferenceError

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

_STRING = r'"(?:[^"\\]|\\.)*"'
_TRIPLE = re.compile(r"\[\s*(" + _STRING + r")\s*,\s*(" + _STRING + r")\s*,\s*(" + _STRING + r")\s*\]")


def _usable(text: Any) -> bool:
    return isinstance(text, str) and bool(text.strip())


def salvage_entities(content: str) -> tuple[list[str], int]:
    """Lenient NER parse: the full JSON if it parses, else every complete string in the
    cut-off array. Drops empty or non-string entries; returns (entities, dropped)."""
    try:
        values = json.loads(content).get("named_entities", [])
        values = values if isinstance(values, list) else []
    except (json.JSONDecodeError, AttributeError):
        start = content.find("[")
        values = [json.loads(match) for match in re.findall(_STRING, content[start + 1:])] \
            if start >= 0 else []
    kept = [value for value in values if _usable(value)]
    return kept, len(values) - len(kept)


def salvage_triples(content: str) -> tuple[list[list[str]], int]:
    """Lenient OpenIE parse: the full JSON if it parses, else every complete
    three-string triple in the cut-off text (as HippoRAG v1 keeps only well-formed
    triples). Returns (triples, dropped malformed triples)."""
    try:
        values = json.loads(content).get("triples", [])
        values = values if isinstance(values, list) else []
    except (json.JSONDecodeError, AttributeError):
        values = [[json.loads(part) for part in match] for match in _TRIPLE.findall(content)]
    kept = [triple for triple in values
            if isinstance(triple, list) and len(triple) == 3 and all(map(_usable, triple))]
    return kept, len(values) - len(kept)


def extract_passage(
    passage: str, prompts: dict[str, str], client: Any, *, cache: bool = False,
    ner_tokens: int = 256, openie_tokens: int = 512, compact: bool = False,
    repetition_penalty: float | None = None, lenient: bool = False,
) -> dict[str, Any]:
    """``ner_tokens``/``openie_tokens``/``compact`` are only raised for retries.

    ``lenient`` is the last resort: cut-off output is accepted and only its complete
    entities and triples are kept, and malformed ones are dropped instead of failing the
    passage. The result then records ``salvaged`` and the ``dropped`` counts."""
    options: dict[str, Any] = {}
    if repetition_penalty is not None:
        options["extra"] = {"repetition_penalty": repetition_penalty}
    if lenient:
        options["allow_truncation"] = True
    ner_messages = [
        {"role": "system", "content": prompts["ner_instruction"]},
        {"role": "user", "content": f'Paragraph:\n```\n{prompts["one_shot_passage"]}\n```\n'},
        {"role": "assistant", "content": prompts["one_shot_passage_entities"]},
        {"role": "user", "content": prompts["ner_user_input"].format(user_input=passage)},
    ]
    ner = client.chat("", stage=f"v1-ner:{REVISION}", messages=ner_messages, schema=NER_SCHEMA,
                      validate=None if lenient else validate_entities, num_predict=ner_tokens,
                      cache=cache, **options)
    if lenient:
        found, dropped_entities = salvage_entities(ner.content)
        entities = sorted(set(found))
    else:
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
                         schema=TRIPLE_SCHEMA, validate=None if lenient else validate_triples,
                         num_predict=openie_tokens, cache=cache, **options)
    if not lenient:
        return {
            "passage": passage, "extracted_entities": entities,
            "extracted_triples": json.loads(openie.content)["triples"],
        }
    triples, dropped_triples = salvage_triples(openie.content)
    return {
        "passage": passage, "extracted_entities": entities, "extracted_triples": triples,
        "salvaged": {"ner_truncated": ner.truncated, "openie_truncated": openie.truncated,
                     "dropped_entities": dropped_entities, "dropped_triples": dropped_triples},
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
    # A question's entity list that runs out of room is asked again with twice the room;
    # if that is cut off too, the complete entities in it are kept (as at extraction).
    # With none, HippoRAG v1 itself falls back to a uniform start over the passages.
    cut_off = ""
    for budget in (128, 256):
        try:
            result = client.chat("", stage=f"v1-query-ner:{REVISION}", messages=messages,
                                 schema=NER_SCHEMA, validate=validate_entities,
                                 num_predict=budget, allow_truncation=True)
        except InferenceError:
            continue
        if not result.truncated:
            return list(json.loads(result.content)["named_entities"])
        cut_off = result.content
    return salvage_entities(cut_off)[0] if cut_off else []
