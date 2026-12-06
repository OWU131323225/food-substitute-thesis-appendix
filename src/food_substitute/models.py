from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


NUTRITION_COLUMNS = [
    "水分",
    "たんぱく質",
    "グルタミン酸",
    "アスパラギン酸",
    "グリシン",
    "アラニン",
]

SEARCH_COLUMNS = [
    "食品名",
    "味",
    "食感",
    "役割",
    "香り",
    *NUTRITION_COLUMNS,
]


@dataclass
class FoodRecord:
    row_id: int
    name: str
    taste: str
    texture: str
    role: str
    aroma: str
    components: str
    raw: dict[str, str]


@dataclass
class CandidateScore:
    row_id: int
    name: str
    total_score: float
    texture_score: float
    taste_score: float
    role_score: float
    components_score: float
    aroma_score: float | None


@dataclass
class AdvancedCandidateScore:
    row_id: int
    name: str
    total_score: float
    scores: dict[str, float | None]
    routes: list[str]
    matched_features: list[str]
    risks: list[str]
    required_adjustments: list[str]
    record: dict[str, Any]
    functional_profile: dict[str, Any]
    aroma_evaluation: dict[str, Any] = field(default_factory=dict)
