from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from openpyxl import load_workbook

from .openai_client import OpenAIClient


DEFAULT_SHEET = "表全体"
COMPONENT_ROW = 12
DISPLAY_HEADER_ROW = 3
FIRST_DATA_ROW = 13

TAG_COLUMNS = [
    ("tag_texture", "食感タグ"),
    ("tag_flavor", "味タグ"),
    ("tag_aroma", "香りタグ"),
    ("tag_role", "役割タグ"),
    ("water_release", "水分放出"),
    ("oil_content", "油脂感"),
    ("umami", "旨味"),
    ("heat_tolerance", "加熱耐性"),
    ("fragility", "崩れやすさ"),
    ("absorbs_sauce", "ソース吸収"),
    ("can_be_minced", "刻める"),
    ("can_be_mashed", "すり潰せる"),
    ("can_be_fried", "揚げられる"),
    ("can_be_simmered", "煮込める"),
    ("can_bind", "つなぎになる"),
    ("can_be_main", "主材になれる"),
    ("vegan", "ヴィーガン"),
    ("allergens", "アレルゲン"),
    ("needs_adjustment", "代替時補正必要"),
    ("adjustment_notes", "補正メモ"),
    ("confidence", "信頼度"),
    ("needs_review", "要確認"),
    ("tag_source", "タグ根拠"),
    ("functional_tags_json", "機能タグJSON"),
]


@dataclass(frozen=True)
class ExcelFoodRow:
    row_number: int
    item_id: str
    food_group: str
    food_code: str
    index_code: str
    name: str
    components: dict[str, str]


def _normalize_cell(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).replace("\u3000", " ").strip()
    return " ".join(text.split())


def _component_headers(sheet: Any) -> list[str]:
    row = next(sheet.iter_rows(min_row=COMPONENT_ROW, max_row=COMPONENT_ROW, values_only=True))
    headers: list[str] = []
    for index, value in enumerate(row, start=1):
        header = _normalize_cell(value)
        if not header:
            header = f"column_{index}"
        headers.append(header)
    return headers


def _extract_rows(path: Path, sheet_name: str, limit: int) -> list[ExcelFoodRow]:
    workbook = load_workbook(path, read_only=True, data_only=True)
    if sheet_name not in workbook.sheetnames:
        raise ValueError(f"Worksheet not found: {sheet_name}")

    sheet = workbook[sheet_name]
    headers = _component_headers(sheet)
    rows: list[ExcelFoodRow] = []

    for row_number, values in enumerate(sheet.iter_rows(min_row=FIRST_DATA_ROW, values_only=True), start=FIRST_DATA_ROW):
        name = _normalize_cell(values[3] if len(values) > 3 else "")
        if not name:
            continue

        components: dict[str, str] = {}
        for index, header in enumerate(headers):
            if index >= len(values):
                continue
            value = _normalize_cell(values[index])
            if value:
                components[header] = value

        rows.append(
            ExcelFoodRow(
                row_number=row_number,
                item_id=f"row-{row_number}",
                food_group=_normalize_cell(values[0] if len(values) > 0 else ""),
                food_code=_normalize_cell(values[1] if len(values) > 1 else ""),
                index_code=_normalize_cell(values[2] if len(values) > 2 else ""),
                name=name,
                components=components,
            )
        )
        if len(rows) >= limit:
            break

    workbook.close()
    return rows


def _compact_components(components: dict[str, str]) -> dict[str, str]:
    relevant_keys = [
        "WATER",
        "ENERC_KCAL",
        "PROT-",
        "PROTCAA",
        "FAT-",
        "FATNLEA",
        "CHOAVL",
        "CHOAVLM",
        "FIB-",
        "ASH",
        "NA",
        "K",
        "CA",
        "FE",
        "NACL_EQ",
        "ALC",
    ]
    return {key: components[key] for key in relevant_keys if components.get(key)}


def _schema() -> dict[str, Any]:
    level = {"type": "string", "enum": ["低", "中", "高", "不明"]}
    bool_or_unknown = {"type": "string", "enum": ["true", "false", "unknown"]}

    item_schema: dict[str, Any] = {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "item_id",
            "name",
            "texture",
            "flavor",
            "aroma",
            "role",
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
        ],
        "properties": {
            "item_id": {"type": "string"},
            "name": {"type": "string"},
            "texture": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 6},
            "flavor": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 6},
            "aroma": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 5},
            "role": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 6},
            "water_release": level,
            "oil_content": level,
            "umami": level,
            "heat_tolerance": level,
            "fragility": level,
            "absorbs_sauce": level,
            "can_be_minced": bool_or_unknown,
            "can_be_mashed": bool_or_unknown,
            "can_be_fried": bool_or_unknown,
            "can_be_simmered": bool_or_unknown,
            "can_bind": bool_or_unknown,
            "can_be_main": bool_or_unknown,
            "vegan": bool_or_unknown,
            "allergens": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
            "needs_adjustment": bool_or_unknown,
            "adjustment_notes": {"type": "array", "items": {"type": "string"}, "maxItems": 6},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "needs_review": {"type": "string", "enum": ["true", "false"]},
            "tag_source": {"type": "string"},
        },
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["items"],
        "properties": {
            "items": {
                "type": "array",
                "items": item_schema,
            }
        },
    }


def _system_prompt() -> str:
    return (
        "あなたは日本語の食材データベース設計者です。食品名と栄養成分から、"
        "代替食材検索に使う機能タグを推定してください。"
        "成分表だけでは断定できない官能情報は一般的な調理知識に基づいて控えめに推定し、"
        "曖昧な場合はconfidenceを下げneeds_reviewをtrueにしてください。"
        "タグは短い日本語名詞句にしてください。"
    )


def _user_prompt(rows: list[ExcelFoodRow]) -> str:
    payload = [
        {
            "item_id": row.item_id,
            "name": row.name,
            "food_group": row.food_group,
            "food_code": row.food_code,
            "index_code": row.index_code,
            "components": _compact_components(row.components),
        }
        for row in rows
    ]
    return (
        "以下の食品30件以内について、指定スキーマで機能タグを返してください。\n"
        "水分量はWATER、油脂感はFAT-/FATNLEA、たんぱく源性はPROT-、"
        "糖質/でん粉感はCHO系、食塩感はNACL_EQやNAを参考にしてください。\n"
        "allergensは日本の一般的な表示対象・推奨対象や食材名から推定できるものを入れ、"
        "不明なら空配列にしてください。\n\n"
        f"{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )


def _index_by_item_id(result: dict[str, Any], rows: list[ExcelFoodRow]) -> dict[str, dict[str, Any]]:
    expected_ids = {row.item_id for row in rows}
    items = result.get("items", [])
    if not isinstance(items, list):
        raise ValueError("Model response did not contain items array")

    by_id: dict[str, dict[str, Any]] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        item_id = str(item.get("item_id", ""))
        if item_id in expected_ids:
            by_id[item_id] = item

    missing = sorted(expected_ids - set(by_id))
    if missing:
        raise ValueError(f"Model response missing item_ids: {', '.join(missing)}")

    return by_id


def _excel_value(value: Any) -> str | float:
    if isinstance(value, list):
        return "、".join(str(item) for item in value)
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return float(value)
    return str(value)


def tag_excel(
    input_path: Path,
    output_path: Path,
    client: OpenAIClient,
    sheet_name: str = DEFAULT_SHEET,
    limit: int = 30,
    batch_size: int = 30,
) -> dict[str, Any]:
    rows = _extract_rows(input_path, sheet_name, limit)
    if not rows:
        raise ValueError("No food rows found to tag")

    if batch_size <= 0:
        raise ValueError("batch_size must be greater than 0")

    tags_by_id: dict[str, dict[str, Any]] = {}
    total_batches = (len(rows) + batch_size - 1) // batch_size
    for batch_index, start in enumerate(range(0, len(rows), batch_size), start=1):
        batch_rows = rows[start : start + batch_size]
        result = client.structured_json(
            system_prompt=_system_prompt(),
            user_prompt=_user_prompt(batch_rows),
            schema_name="food_functional_tags_batch",
            schema=_schema(),
        )
        tags_by_id.update(_index_by_item_id(result, batch_rows))
        print(
            f"tagged batch {batch_index}/{total_batches} "
            f"rows {batch_rows[0].row_number}-{batch_rows[-1].row_number}",
            file=sys.stderr,
            flush=True,
        )

    workbook = load_workbook(input_path)
    sheet = workbook[sheet_name]
    start_column = sheet.max_column + 1

    for offset, (key, label) in enumerate(TAG_COLUMNS):
        column = start_column + offset
        sheet.cell(row=DISPLAY_HEADER_ROW, column=column).value = label
        sheet.cell(row=COMPONENT_ROW, column=column).value = key

    for row in rows:
        item = tags_by_id[row.item_id]
        full_json = json.dumps(item, ensure_ascii=False, sort_keys=True)
        values = {
            "tag_texture": item["texture"],
            "tag_flavor": item["flavor"],
            "tag_aroma": item["aroma"],
            "tag_role": item["role"],
            "water_release": item["water_release"],
            "oil_content": item["oil_content"],
            "umami": item["umami"],
            "heat_tolerance": item["heat_tolerance"],
            "fragility": item["fragility"],
            "absorbs_sauce": item["absorbs_sauce"],
            "can_be_minced": item["can_be_minced"],
            "can_be_mashed": item["can_be_mashed"],
            "can_be_fried": item["can_be_fried"],
            "can_be_simmered": item["can_be_simmered"],
            "can_bind": item["can_bind"],
            "can_be_main": item["can_be_main"],
            "vegan": item["vegan"],
            "allergens": item["allergens"],
            "needs_adjustment": item["needs_adjustment"],
            "adjustment_notes": item["adjustment_notes"],
            "confidence": item["confidence"],
            "needs_review": item["needs_review"],
            "tag_source": item["tag_source"],
            "functional_tags_json": full_json,
        }
        for offset, (key, _) in enumerate(TAG_COLUMNS):
            sheet.cell(row=row.row_number, column=start_column + offset).value = _excel_value(values[key])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(output_path)

    review_count = sum(1 for item in tags_by_id.values() if item.get("needs_review") == "true")
    return {
        "status": "ok",
        "input": str(input_path),
        "output": str(output_path),
        "sheet": sheet_name,
        "tagged_rows": len(rows),
        "batch_size": batch_size,
        "first_data_row": rows[0].row_number,
        "last_data_row": rows[-1].row_number,
        "needs_review": review_count,
    }
