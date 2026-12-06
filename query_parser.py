from __future__ import annotations

import re

from .openai_client import OpenAIClient


def _clean_recipe_context(value: str) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    text = re.split(r"[。.!?？\n]", text, maxsplit=1)[0].strip()
    text = re.split(r"(?:で|の)[^での、。.!?！？\n]+の代わり", text, maxsplit=1)[0].strip()
    text = re.split(r"重視点|条件|代替なら|使える食材", text, maxsplit=1)[0].strip(" 、。")
    text = re.sub(r"[、,]?$", "", text).strip()
    text = re.sub(r"(?:で|の)$", "", text).strip()
    return text[:40]


QUERY_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "recipe_context": {"type": "string"},
        "source_ingredient": {"type": "string"},
    },
    "required": ["recipe_context", "source_ingredient"],
}


def parse_query(client: OpenAIClient, query: str) -> dict[str, str]:
    system_prompt = (
        "あなたはレシピ文から置換対象食材を抽出するアシスタントです。"
        "recipe_context には料理名または短い料理文脈だけを入れてください。"
        "重視点、候補説明、代替条件、余計な文章は recipe_context に含めないでください。"
        "置換したい食材名を source_ingredient に抽出してください。"
        "余計な説明は出さず、必ず JSON Schema に従ってください。"
    )
    user_prompt = f"入力文: {query}"
    result = client.structured_json(system_prompt, user_prompt, "query_parse", QUERY_SCHEMA)
    result["recipe_context"] = _clean_recipe_context(result.get("recipe_context", ""))
    return result
