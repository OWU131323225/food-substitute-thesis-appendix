from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .normalizer import display_food_name, normalize_text
from .ranker import normalize_name
from .dietary_constraints import diet_policy


def load_general_substitutions(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid general substitution JSONL at line {line_number}: {error}") from error
        if not item.get("source_ingredient_group") or not item.get("substitutes"):
            raise ValueError(f"General substitution record at line {line_number} requires source_ingredient_group and substitutes")
        rows.append(item)
    return rows


def _source_matches(group: str, source: str) -> bool:
    normalized_source = normalize_name(source)
    parts = [normalize_name(part) for part in re.split(r"[・、,/]+", group) if normalize_text(part)]
    return any(part in normalized_source or normalized_source in part for part in parts)


def _plant_based_requested(role_analysis: dict[str, Any]) -> bool:
    excluded, allowed = diet_policy(role_analysis)
    return "animal" in excluded and not allowed


def general_candidate_indexes(
    knowledge: list[dict[str, Any]],
    role_analysis: dict[str, Any],
    records: list[dict[str, Any]],
    per_substitute_limit: int = 3,
) -> tuple[dict[int, str], dict[int, list[str]]]:
    source = str(role_analysis.get("source_ingredient", ""))
    selected = [item for item in knowledge if _source_matches(str(item.get("source_ingredient_group", "")), source)]
    if _plant_based_requested(role_analysis):
        selected = [item for item in selected if "plant_based_possible" in item.get("suitability", [])]
    if not selected:
        return {}, {}

    routes: dict[int, str] = {}
    notes: dict[int, list[str]] = {}
    for item in selected:
        for substitute in item.get("substitutes", []):
            target = normalize_name(str(substitute))
            matches: list[tuple[int, int]] = []
            for index, record in enumerate(records):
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
                routes[index] = f"general_source:{item.get('source_id', 'external')}:{item.get('use_case', 'general')}"
                values = [item.get("instructions", ""), *item.get("required_checks", [])]
                notes.setdefault(index, []).extend(str(value) for value in values if str(value).strip())
    return routes, {index: sorted(set(values)) for index, values in notes.items()}


def general_substitution_hints(
    knowledge: list[dict[str, Any]],
    role_analysis: dict[str, Any],
) -> list[dict[str, Any]]:
    source = str(role_analysis.get("source_ingredient", ""))
    selected = [item for item in knowledge if _source_matches(str(item.get("source_ingredient_group", "")), source)]
    if _plant_based_requested(role_analysis):
        selected = [item for item in selected if "plant_based_possible" in item.get("suitability", [])]
    return [
        {
            "knowledge_type": "general",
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
