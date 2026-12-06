from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any

from openpyxl import load_workbook
import requests

from .config import Settings
from .excel_tagger import DEFAULT_SHEET, FIRST_DATA_ROW
from .models import FoodRecord, NUTRITION_COLUMNS
from .normalizer import add_semantic_tags, normalize_text


def _decode_csv_bytes(raw_bytes: bytes) -> str:
    return raw_bytes.decode("utf-8-sig")


def _read_csv_rows(settings: Settings) -> list[dict[str, str]]:
    if settings.data_source == "csv_url":
        if not settings.sheet_csv_url:
            raise ValueError("SHEET_CSV_URL is required when DATA_SOURCE=csv_url")

        rows: list[dict[str, str]] = []

        for sheet_csv_url in settings.sheet_csv_url:
            response = requests.get(sheet_csv_url, timeout=30)
            response.raise_for_status()
            csv_text = _decode_csv_bytes(response.content)
            rows.extend(csv.DictReader(io.StringIO(csv_text)))

        if not rows:
            raise ValueError("No CSV data was loaded from SHEET_CSV_URL")

        return rows

    if settings.data_source == "local_csv":
        if not settings.local_csv_path:
            raise ValueError("LOCAL_CSV_PATH is required when DATA_SOURCE=local_csv")
        csv_text = Path(settings.local_csv_path).read_text(encoding="utf-8-sig")
        return list(csv.DictReader(io.StringIO(csv_text)))

    raise ValueError(f"Unsupported DATA_SOURCE: {settings.data_source}")


def _build_components(row: dict[str, str]) -> str:
    parts: list[str] = []
    for column in NUTRITION_COLUMNS:
        value = normalize_text(row.get(column, ""))
        if value:
            parts.append(f"{column}:{value}")
    return " ".join(parts)


def _stringify_cell(value: Any) -> str:
    if value is None:
        return ""
    return normalize_text(str(value))


def _build_excel_components(raw: dict[str, str]) -> str:
    column_labels = {
        "WATER": "水分",
        "PROTCAA": "たんぱく質",
        "FATNLEA": "脂質",
        "ENERC_KCAL": "エネルギー",
        "NA": "ナトリウム",
        "K": "カリウム",
        "CA": "カルシウム",
        "FE": "鉄",
    }
    parts: list[str] = []
    for column, label in column_labels.items():
        value = raw.get(column, "")
        if value:
            parts.append(f"{label}:{value}")
    return " ".join(parts)


def _load_excel_dictionary_records(path: Path, sheet_name: str = DEFAULT_SHEET) -> list[FoodRecord]:
    if not path.exists():
        raise FileNotFoundError(f"Dictionary Excel not found: {path}")

    workbook = load_workbook(path, read_only=True, data_only=True)
    if sheet_name not in workbook.sheetnames:
        workbook.close()
        raise ValueError(f"Worksheet not found: {sheet_name}")

    sheet = workbook[sheet_name]
    header_values = next(sheet.iter_rows(min_row=12, max_row=12, values_only=True))
    headers = [_stringify_cell(value) or f"column_{index}" for index, value in enumerate(header_values, start=1)]

    records: list[FoodRecord] = []
    for values in sheet.iter_rows(min_row=FIRST_DATA_ROW, values_only=True):
        raw = {
            header: _stringify_cell(values[index]) if index < len(values) else ""
            for index, header in enumerate(headers)
        }
        name_value = values[3] if len(values) > 3 else None
        name = str(name_value).strip() if name_value is not None else ""
        if not name:
            continue

        records.append(
            FoodRecord(
                row_id=len(records),
                name=name,
                taste=add_semantic_tags(raw.get("tag_flavor", ""), "味"),
                texture=add_semantic_tags(raw.get("tag_texture", ""), "食感"),
                role=add_semantic_tags(raw.get("tag_role", ""), "役割"),
                aroma=raw.get("tag_aroma", ""),
                components=_build_excel_components(raw),
                raw=raw,
            )
        )

    workbook.close()
    if not records:
        raise ValueError(f"No food records were loaded from {path}")
    return records


def load_food_records(settings: Settings) -> list[FoodRecord]:
    if settings.data_source == "excel_dictionary":
        return _load_excel_dictionary_records(settings.food_all_dictionary_path)

    rows = _read_csv_rows(settings)
    records: list[FoodRecord] = []

    for row in rows:
        name = str(row.get("食品名", "") or "").strip()
        if not name:
            continue

        records.append(
            FoodRecord(
                row_id=len(records),
                name=name,
                taste=add_semantic_tags(row.get("味", ""), "味"),
                texture=add_semantic_tags(row.get("食感", ""), "食感"),
                role=add_semantic_tags(row.get("役割", ""), "役割"),
                aroma=normalize_text(row.get("香り", "")),
                components=_build_components(row),
                raw={key: normalize_text(value) for key, value in row.items()},
            )
        )

    return records
