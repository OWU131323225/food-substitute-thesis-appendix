from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from openpyxl import load_workbook

from .excel_tagger import DEFAULT_SHEET, FIRST_DATA_ROW
from .normalizer import normalize_text
from .ranker import normalize_name


TAG_KEYS = {
    "tag_texture",
    "tag_flavor",
    "tag_aroma",
    "tag_role",
    "water_release",
    "oil_content",
    "umami",
    "heat_tolerance",
    "fragility",
    "absorbs_sauce",
    "can_be_minced",
    "can_be_mashed",
    "can_be_fried",
    "can_be_simmered",
    "can_bind",
    "can_be_main",
    "vegan",
    "allergens",
    "needs_adjustment",
    "adjustment_notes",
    "confidence",
    "needs_review",
    "tag_source",
    "functional_tags_json",
}


def _split_tags(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [normalize_text(str(item)) for item in value if normalize_text(str(item))]
    text = normalize_text(str(value))
    if not text:
        return []
    return [part.strip() for part in text.replace("，", "、").split("、") if part.strip()]


def _boolish(value: Any) -> str:
    text = normalize_text(str(value)).lower()
    if text in {"true", "1", "yes", "はい", "可"}:
        return "true"
    if text in {"false", "0", "no", "いいえ", "不可"}:
        return "false"
    return "unknown"


def _normalize_profile(raw: dict[str, Any]) -> dict[str, Any]:
    profile = dict(raw)
    if raw.get("functional_tags_json"):
        try:
            embedded = json.loads(str(raw["functional_tags_json"]))
            if isinstance(embedded, dict):
                profile.update(embedded)
        except json.JSONDecodeError:
            pass

    for key in ("texture", "flavor", "aroma", "role", "allergens", "adjustment_notes"):
        legacy_key = {
            "texture": "tag_texture",
            "flavor": "tag_flavor",
            "aroma": "tag_aroma",
            "role": "tag_role",
        }.get(key, key)
        profile[key] = _split_tags(profile.get(key) or profile.get(legacy_key))

    for key in (
        "can_be_minced",
        "can_be_mashed",
        "can_be_fried",
        "can_be_simmered",
        "can_bind",
        "can_be_main",
        "vegan",
        "needs_adjustment",
    ):
        profile[key] = _boolish(profile.get(key))

    for key in ("water_release", "oil_content", "umami", "heat_tolerance", "fragility", "absorbs_sauce"):
        value = normalize_text(str(profile.get(key) or "不明"))
        profile[key] = value if value in {"低", "中", "高"} else "不明"

    return profile


def load_functional_dictionary(path: Path, sheet_name: str = DEFAULT_SHEET) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}

    workbook = load_workbook(path, read_only=True, data_only=True)
    if sheet_name not in workbook.sheetnames:
        workbook.close()
        raise ValueError(f"Worksheet not found: {sheet_name}")

    sheet = workbook[sheet_name]
    headers = [normalize_text(str(cell.value or "")) for cell in sheet[12]]
    indexes = {header: index for index, header in enumerate(headers) if header in TAG_KEYS}

    by_name: dict[str, dict[str, Any]] = {}
    for values in sheet.iter_rows(min_row=FIRST_DATA_ROW, values_only=True):
        name = normalize_text(str(values[3] if len(values) > 3 and values[3] is not None else ""))
        if not name:
            continue

        raw = {
            key: values[index] if index < len(values) else ""
            for key, index in indexes.items()
        }
        profile = _normalize_profile(raw)
        profile["name"] = name
        by_name[normalize_name(name)] = profile

    workbook.close()
    return by_name


def profile_for_record(record: dict[str, Any], functional_dictionary: dict[str, dict[str, Any]]) -> dict[str, Any]:
    profile = functional_dictionary.get(normalize_name(record["name"]), {})
    if profile:
        return profile

    raw = record.get("raw", {})
    fallback = {
        "name": record["name"],
        "texture": _split_tags(raw.get("tag_texture") or record.get("texture")),
        "flavor": _split_tags(raw.get("tag_flavor") or record.get("taste")),
        "aroma": _split_tags(raw.get("tag_aroma")),
        "role": _split_tags(raw.get("tag_role") or record.get("role")),
        "allergens": _split_tags(raw.get("allergens")),
        "adjustment_notes": _split_tags(raw.get("adjustment_notes")),
        "water_release": raw.get("water_release", "不明"),
        "oil_content": raw.get("oil_content", "不明"),
        "umami": raw.get("umami", "不明"),
        "heat_tolerance": raw.get("heat_tolerance", "不明"),
        "fragility": raw.get("fragility", "不明"),
        "absorbs_sauce": raw.get("absorbs_sauce", "不明"),
        "can_be_minced": raw.get("can_be_minced", "unknown"),
        "can_be_mashed": raw.get("can_be_mashed", "unknown"),
        "can_be_fried": raw.get("can_be_fried", "unknown"),
        "can_be_simmered": raw.get("can_be_simmered", "unknown"),
        "can_bind": raw.get("can_bind", "unknown"),
        "can_be_main": raw.get("can_be_main", "unknown"),
        "vegan": raw.get("vegan", "unknown"),
        "needs_adjustment": raw.get("needs_adjustment", "unknown"),
    }
    return _normalize_profile(fallback)
