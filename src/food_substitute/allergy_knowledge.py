from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .normalizer import display_food_name, normalize_text
from .ranker import normalize_name


ALLERGEN_ALIASES = {
    "卵": {"卵", "鶏卵", "卵白", "卵黄"},
    "乳": {"乳", "乳成分", "牛乳", "乳製品", "ミルク"},
    "小麦": {"小麦", "小麦粉", "グルテン"},
    "大豆": {"大豆", "豆乳", "豆腐"},
    "落花生": {"落花生", "ピーナッツ"},
    "えび": {"えび", "エビ", "海老"},
    "かに": {"かに", "カニ", "蟹"},
    "そば": {"そば", "蕎麦"},
}

USE_CASE_TERMS = (
    "凝固", "固め", "衣", "つなぎ", "ホットケーキ", "焼き菓子", "マヨネーズ",
    "洋菓子", "クリーム", "シチュー", "グラタン", "パン", "ケーキ", "菓子",
    "麺", "餃子", "しゅうまい", "皮", "ルウ", "とろみ", "調味料", "主食",
)


def canonical_allergen(value: Any) -> str:
    text = normalize_text(str(value)).lower().replace("アレルギー", "").replace("由来", "").strip()
    for canonical, aliases in ALLERGEN_ALIASES.items():
        if text in {alias.lower() for alias in aliases}:
            return canonical
    return text


def canonical_allergens(values: list[Any]) -> set[str]:
    return {canonical_allergen(value) for value in values if normalize_text(str(value))}


def load_allergy_substitutions(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid allergy substitution JSONL at line {line_number}: {error}") from error
        if not item.get("allergen") or not item.get("substitutes"):
            raise ValueError(f"Allergy substitution record at line {line_number} requires allergen and substitutes")
        rows.append(item)
    return rows


def _context_text(role_analysis: dict[str, Any]) -> str:
    role = role_analysis.get("role_in_dish", {})
    return " ".join(
        [
            str(role_analysis.get("dish", "")),
            str(role_analysis.get("source_ingredient", "")),
            " ".join(role.get("primary", [])),
            " ".join(role.get("secondary", [])),
            " ".join(role.get("cooking_method", [])),
            " ".join(role.get("must_preserve", [])),
        ]
    )


def allergy_candidate_indexes(
    knowledge: list[dict[str, Any]],
    role_analysis: dict[str, Any],
    records: list[dict[str, Any]],
    per_substitute_limit: int = 3,
) -> tuple[dict[int, str], dict[int, list[str]]]:
    avoided = canonical_allergens(role_analysis.get("user_constraints", {}).get("avoid_allergens", []))
    if not avoided:
        return {}, {}

    context = _context_text(role_analysis)
    selected = [item for item in knowledge if canonical_allergen(item.get("allergen")) in avoided]
    context_terms = {term for term in USE_CASE_TERMS if term in context}
    use_case_matches = [
        item for item in selected
        if any(term in str(item.get("use_case", "")) for term in context_terms)
    ]
    if use_case_matches:
        selected = use_case_matches
    selected.sort(key=lambda item: (str(item.get("use_case", "")) not in context, -float(item.get("confidence", 0))))

    routes: dict[int, str] = {}
    checks: dict[int, list[str]] = {}
    for item in selected:
        for substitute in item.get("substitutes", []):
            target = normalize_name(str(substitute))
            matches: list[tuple[int, int]] = []
            for index, record in enumerate(records):
                # The food composition table also contains complete prepared dishes.
                # External substitution names should resolve to ingredients, not dishes.
                if str(record.get("raw", {}).get("column_1", "")) == "18":
                    continue
                record_name = normalize_name(record.get("name", ""))
                display_name = normalize_name(display_food_name(record.get("name", "")))
                direct_match = target and (
                    target in {record_name, display_name}
                    or record_name.startswith(target)
                    or record_name.endswith(target)
                    or display_name.startswith(target)
                    or display_name.endswith(target)
                )
                if direct_match:
                    exact_penalty = 0 if target in {record_name, display_name} else 1
                    matches.append((exact_penalty, index))
            matches.sort(key=lambda pair: (pair[0], len(str(records[pair[1]].get("name", "")))))
            for _, index in matches[:per_substitute_limit]:
                routes[index] = f"allergy_source:{canonical_allergen(item['allergen'])}:{item.get('use_case', 'general')}"
                values = [item.get("instructions", ""), *item.get("required_checks", [])]
                checks.setdefault(index, []).extend(str(value) for value in values if str(value).strip())
    return routes, {index: sorted(set(values)) for index, values in checks.items()}


def allergy_substitution_hints(
    knowledge: list[dict[str, Any]],
    role_analysis: dict[str, Any],
) -> list[dict[str, Any]]:
    avoided = canonical_allergens(role_analysis.get("user_constraints", {}).get("avoid_allergens", []))
    if not avoided:
        return []
    context = _context_text(role_analysis)
    selected = [item for item in knowledge if canonical_allergen(item.get("allergen")) in avoided]
    context_terms = {term for term in USE_CASE_TERMS if term in context}
    use_case_matches = [item for item in selected if any(term in str(item.get("use_case", "")) for term in context_terms)]
    if use_case_matches:
        selected = use_case_matches
    return [
        {
            "knowledge_type": "allergy",
            "source_id": item.get("source_id"),
            "source_url": item.get("source_url"),
            "source_ingredient_group": item.get("source_ingredient_group"),
            "use_case": item.get("use_case"),
            "substitutes": item.get("substitutes", []),
            "instructions": item.get("instructions", ""),
            "required_checks": item.get("required_checks", []),
        }
        for item in selected[:8]
    ]
