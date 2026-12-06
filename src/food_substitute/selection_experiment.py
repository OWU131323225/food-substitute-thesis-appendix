from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .candidate_engine import evaluate_constraints
from .config import Settings
from .data_loader import load_food_records
from .functional_dictionary import load_functional_dictionary, profile_for_record
from .models import FoodRecord
from .normalizer import normalize_text
from .openai_client import OpenAIClient
from .ranker import normalize_name


MODES = ("single_ai", "single_ai_classic", "multi_ai", "multi_ai_classic")
TOP_K = 3
RETRIEVAL_K = 200
PROMPT_VERSION = "selection-v3"
CLASSIC_SCORE_VERSION = "tag-normalization-v2"
CONSTRAINT_CHECKER_VERSION = "selection-constraints-v1"
CLASSIC_SCORE_WEIGHTS = {
    "role_tags": 0.30,
    "texture_tags": 0.25,
    "flavor_tags": 0.20,
    "capability_tags": 0.15,
    "lexical_ngrams": 0.10,
}
TAG_EQUIVALENCES = {
    "role": {
        "主菜素材": "主材", "主材代替": "主材", "主材": "主材",
        "たんぱく源": "たんぱく", "たんぱく補強": "たんぱく",
        "凝固材": "凝固", "凝固素材": "凝固",
        "だし素材": "だし", "だし": "だし",
        "うま味付与": "うま味", "うま味付け": "うま味",
        "油脂供給": "油脂", "加熱油脂": "油脂", "炒め油": "油脂", "揚げ油": "油脂",
        "増粘剤": "増粘", "増粘": "増粘",
    },
    "texture": {
        "やわらかい": "やわらか", "やわらかめ": "やわらか", "やわらか": "やわらか",
        "粒感": "粒感", "そぼろ状": "粒感", "粒状": "粒感",
        "なめらか": "なめらか", "滑らか": "なめらか",
        "液体": "液状", "液状": "液状",
    },
    "flavor": {
        "淡泊": "淡白", "淡白": "淡白",
        "強いうま味": "うま味", "うま味濃厚": "うま味", "うま味": "うま味",
    },
}

CATALOG_FIELDS = (
    "texture", "flavor", "aroma", "role", "water_release", "oil_content", "umami",
    "heat_tolerance", "fragility", "absorbs_sauce", "can_be_minced", "can_be_mashed",
    "can_be_fried", "can_be_simmered", "can_bind", "can_be_main", "vegan", "allergens",
    "needs_adjustment", "adjustment_notes", "needs_review",
)

FINAL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["query", "recipe_context", "source_ingredient", "candidates", "verification_notes"],
    "properties": {
        "query": {"type": "string"},
        "recipe_context": {"type": "string"},
        "source_ingredient": {"type": "string"},
        "candidates": {
            "type": "array", "minItems": 0, "maxItems": TOP_K,
            "items": {
                "type": "object", "additionalProperties": False,
                "required": ["rank", "candidate_id", "ingredient_name", "why_it_works", "how_to_use", "failure_risks"],
                "properties": {
                    "rank": {"type": "integer", "minimum": 1, "maximum": TOP_K},
                    "candidate_id": {"type": "integer"},
                    "ingredient_name": {"type": "string"},
                    "why_it_works": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
                    "how_to_use": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
                    "failure_risks": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
                },
            },
        },
        "verification_notes": {"type": "array", "items": {"type": "string"}, "maxItems": 6},
    },
}

PLAN_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["must_preserve", "must_avoid", "checks"],
    "properties": {
        "must_preserve": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
        "must_avoid": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
        "checks": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
    },
}

WORK_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["candidates"],
    "properties": {
        "candidates": {
            "type": "array", "minItems": 0, "maxItems": 8,
            "items": {
                "type": "object", "additionalProperties": False,
                "required": ["candidate_id", "why_it_works", "how_to_use", "failure_risks"],
                "properties": {
                    "candidate_id": {"type": "integer"},
                    "why_it_works": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
                    "how_to_use": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
                    "failure_risks": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
                },
            },
        },
    },
}

REVIEW_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["candidate_ids", "rejections", "verification_notes"],
    "properties": {
        "candidate_ids": {"type": "array", "items": {"type": "integer"}, "maxItems": 8},
        "rejections": {
            "type": "array", "items": {
                "type": "object", "additionalProperties": False,
                "required": ["candidate_id", "reason"],
                "properties": {"candidate_id": {"type": "integer"}, "reason": {"type": "string"}},
            }, "maxItems": 8,
        },
        "verification_notes": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
    },
}


def _record_dict(record: FoodRecord) -> dict[str, Any]:
    return {
        "row_id": record.row_id,
        "name": record.name,
        "taste": record.taste,
        "texture": record.texture,
        "role": record.role,
        "aroma": record.aroma,
        "components": record.components,
        "raw": record.raw,
    }


def _record_food_group(record: dict[str, Any]) -> str:
    return str(record.get("raw", {}).get("column_1", "")).strip().zfill(2)


def _profile_text(profile: dict[str, Any], key: str) -> str:
    value = profile.get(key, [])
    if isinstance(value, list):
        return "、".join(str(item) for item in value)
    return str(value or "")


def _catalog_row(record: dict[str, Any], profile: dict[str, Any]) -> list[str | int]:
    values: list[str | int] = [int(record["row_id"]), _record_food_group(record), record["name"]]
    for key in CATALOG_FIELDS:
        if key in {"texture", "flavor", "aroma", "role", "allergens", "adjustment_notes"}:
            value = _profile_text(profile, key)
        else:
            value = str(profile.get(key, "unknown" if key.startswith("can_") or key == "vegan" else ""))
        values.append(value.replace("\t", " ").replace("\r", " ").replace("\n", " "))
    return values


def _catalog_tsv(records: list[dict[str, Any]], profiles: dict[int, dict[str, Any]]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, delimiter="\t", lineterminator="\n", quoting=csv.QUOTE_MINIMAL)
    writer.writerow(["candidate_id", "food_group", "name", *CATALOG_FIELDS])
    for record in records:
        writer.writerow(_catalog_row(record, profiles[int(record["row_id"])]))
    return buffer.getvalue()


def _tag_set(values: Any, tag_type: str) -> set[str]:
    if values is None:
        return set()
    if not isinstance(values, list):
        values = re.split(r"[、，,/・\s]+", str(values))
    aliases = TAG_EQUIVALENCES[tag_type]
    return {
        aliases.get(normalize_text(str(value)), normalize_text(str(value)))
        for value in values if normalize_text(str(value))
    }


def _jaccard(left: set[str], right: set[str]) -> float:
    return len(left & right) / len(left | right) if left or right else 0.0


def _ngrams(value: str) -> set[str]:
    pieces = re.split(r"[\s、，。,.・/\\:：;；!?！？()（）\[\]［］<>＜＞]+", normalize_text(value).lower())
    result: set[str] = set()
    for piece in pieces:
        if not piece:
            continue
        if len(piece) == 1:
            result.add(piece)
        else:
            result.update(
                piece[index:index + size]
                for size in (2, 3)
                for index in range(max(0, len(piece) - size + 1))
            )
    return result


def _constraint_analysis(case_input: dict[str, Any]) -> dict[str, Any]:
    constraints = case_input.get("constraints", {})
    return {
        "user_constraints": {
            "diet": list(constraints.get("diet", [])),
            "avoid_allergens": list(constraints.get("avoid_allergens", [])),
            "category_rules": list(constraints.get("category_rules", [])),
            "priority": [],
        },
        "substitution_intent": {"intent": "unspecified"},
        "role_in_dish": {"cooking_method": []},
        "substitution_requirements": {"avoid_features": []},
    }


def _candidate_payload(
    record: dict[str, Any], profile: dict[str, Any], score: float | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "candidate_id": int(record["row_id"]),
        "name": record["name"],
        "food_group": _record_food_group(record),
        "texture": profile.get("texture", []),
        "flavor": profile.get("flavor", []),
        "role": profile.get("role", []),
        "water_release": profile.get("water_release", "不明"),
        "oil_content": profile.get("oil_content", "不明"),
        "umami": profile.get("umami", "不明"),
        "heat_tolerance": profile.get("heat_tolerance", "不明"),
        "fragility": profile.get("fragility", "不明"),
        "absorbs_sauce": profile.get("absorbs_sauce", "不明"),
        "capabilities": {
            key: profile.get(key, "unknown")
            for key in ("can_be_minced", "can_be_mashed", "can_be_fried", "can_be_simmered", "can_bind", "can_be_main")
        },
        "vegan": profile.get("vegan", "unknown"),
        "allergens": profile.get("allergens", []),
        "adjustment_notes": profile.get("adjustment_notes", []),
    }
    if score is not None:
        result["classic_score"] = round(score, 6)
    return result


def _resolve_source(case_input: dict[str, Any], records: list[dict[str, Any]]) -> dict[str, Any]:
    source_name = normalize_text(str(case_input.get("source_ingredient", "")))
    exact = [record for record in records if normalize_name(record["name"]) == normalize_name(source_name)]
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1:
        raise ValueError(f"置換元「{source_name}」が辞書で重複しています。candidate_idを指定してください")
    raise ValueError(f"置換元「{source_name}」が食品辞書の正式名称と一致しません")


def _classic_candidates(
    case_input: dict[str, Any],
    source: dict[str, Any],
    records: list[dict[str, Any]],
    profiles: dict[int, dict[str, Any]],
    pool_size: int = RETRIEVAL_K,
) -> list[dict[str, Any]]:
    source_id = int(source["row_id"])
    source_profile = profiles[source_id]
    source_capabilities = {
        key for key in ("can_be_minced", "can_be_mashed", "can_be_fried", "can_be_simmered", "can_bind", "can_be_main")
        if source_profile.get(key) == "true"
    }
    query_text = " ".join((str(case_input.get("query", "")), str(case_input.get("dish", "")), source["name"]))
    query_ngrams = _ngrams(query_text)
    source_ngrams = _ngrams(" ".join((source["name"], source["texture"], source["taste"], source["role"])))
    lexical_query = query_ngrams | source_ngrams
    hard_check = _constraint_analysis(case_input)
    ranked: list[dict[str, Any]] = []

    for record in records:
        row_id = int(record["row_id"])
        if row_id == source_id or _record_food_group(record) == "18":
            continue
        profile = profiles[row_id]
        if any(item.severity == "hard" for item in evaluate_constraints(record, profile, hard_check)):
            continue

        role_score = _jaccard(_tag_set(source_profile.get("role"), "role"), _tag_set(profile.get("role"), "role"))
        texture_score = _jaccard(_tag_set(source_profile.get("texture"), "texture"), _tag_set(profile.get("texture"), "texture"))
        flavor_score = _jaccard(_tag_set(source_profile.get("flavor"), "flavor"), _tag_set(profile.get("flavor"), "flavor"))
        candidate_capabilities = {
            key for key in ("can_be_minced", "can_be_mashed", "can_be_fried", "can_be_simmered", "can_bind", "can_be_main")
            if profile.get(key) == "true"
        }
        capability_score = _jaccard(source_capabilities, candidate_capabilities)
        candidate_ngrams = _ngrams(" ".join((record["name"], record["texture"], record["taste"], record["role"])))
        lexical_score = _jaccard(lexical_query, candidate_ngrams)
        scores = {
            "role_tags": role_score,
            "texture_tags": texture_score,
            "flavor_tags": flavor_score,
            "capability_tags": capability_score,
            "lexical_ngrams": lexical_score,
        }
        score = sum(CLASSIC_SCORE_WEIGHTS[key] * scores[key] for key in CLASSIC_SCORE_WEIGHTS)
        ranked.append({**_candidate_payload(record, profile, score), "score_components": scores})

    ranked.sort(key=lambda item: (-item["classic_score"], item["candidate_id"]))
    return ranked[:pool_size]


def _shared_task(
    case_input: dict[str, Any], source: dict[str, Any], source_profile: dict[str, Any],
) -> dict[str, Any]:
    return {
        "query": case_input.get("query", ""),
        "recipe_context": case_input.get("dish", ""),
        "source_ingredient": source["name"],
        "source_candidate_id": int(source["row_id"]),
        "source_dictionary_profile": _candidate_payload(source, source_profile),
        "user_constraints": case_input.get("constraints", {}),
    }


def _sanitize_orchestrator_plan(plan: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Drop agent-process instructions that do not belong in downstream criteria."""
    process_markers = ("この段階", "司令塔", "作業担当", "確認担当", "出力担当")
    action_pattern = re.compile(
        r"(?:候補を)?(?:選定|選択|推薦|提案|回答|出力).{0,10}(?:しない|せず|禁止|不要|行わない)"
    )
    sanitized: dict[str, Any] = {}
    changed = False
    for key in ("must_preserve", "must_avoid", "checks"):
        values = plan.get(key, [])
        if not isinstance(values, list):
            values = []
            changed = True
        kept: list[str] = []
        for value in values:
            text = str(value).strip()
            if not text:
                changed = True
                continue
            if any(marker in text for marker in process_markers) or action_pattern.search(text):
                changed = True
                continue
            kept.append(text)
        sanitized[key] = kept
    return sanitized, changed


def _normalized_answer(
    raw: dict[str, Any],
    shared: dict[str, Any],
    records_by_id: dict[int, dict[str, Any]],
    allowed_ids: set[int],
    top_k: int = TOP_K,
) -> dict[str, Any]:
    candidates: list[dict[str, Any]] = []
    seen: set[int] = set()
    source_id = int(shared["source_candidate_id"])
    for item in raw.get("candidates", []):
        try:
            candidate_id = int(item.get("candidate_id"))
        except (TypeError, ValueError):
            continue
        if candidate_id not in allowed_ids or candidate_id == source_id or candidate_id in seen:
            continue
        record = records_by_id.get(candidate_id)
        if record is None:
            continue
        seen.add(candidate_id)
        candidates.append({
            "rank": len(candidates) + 1,
            "candidate_id": candidate_id,
            "ingredient_name": record["name"],
            "why_it_works": [str(value) for value in item.get("why_it_works", [])][:4],
            "how_to_use": [str(value) for value in item.get("how_to_use", [])][:4],
            "failure_risks": [str(value) for value in item.get("failure_risks", [])][:4],
        })
        if len(candidates) >= top_k:
            break
    return {
        "query": str(shared["query"]),
        "recipe_context": str(shared["recipe_context"]),
        "source_ingredient": str(shared["source_ingredient"]),
        "candidates": candidates,
        "verification_notes": [str(value) for value in raw.get("verification_notes", [])][:6],
    }


def _single_ai(
    client: OpenAIClient,
    shared: dict[str, Any],
    catalog: str,
    candidate_pool: list[dict[str, Any]] | None,
) -> tuple[dict[str, Any], set[int] | None]:
    system_prompt = (
        "あなたは食材置換候補を選ぶ推薦AIです。料理・置換元・明示制約を使い、"
        "料理で果たす機能が近い候補を上位3件まで選び、日本語で回答してください。"
        "ヴィーガン、アレルゲン、明示された食品カテゴリ制約を守ってください。"
        "元食材自身と食品群18（調理済み料理）は選ばないでください。"
        "候補IDは与えられた食品辞書のIDだけを使い、新しい候補を作らないでください。"
        "代替に必要な補正は候補に追加せず、使い方に記載してください。"
        "適切な候補がない場合は空配列を返してください。"
    )
    if candidate_pool is None:
        user_prompt = (
            f"共通入力:\n{json.dumps(shared, ensure_ascii=False)}\n\n"
            "全食品カタログ（タブ区切り。列名は先頭行）:\n" + catalog
        )
        allowed_ids = None
    else:
        user_prompt = (
            f"共通入力:\n{json.dumps(shared, ensure_ascii=False)}\n\n"
            "検索・採点済み候補。ここにある候補IDだけから選んでください:\n"
            + json.dumps(candidate_pool, ensure_ascii=False)
        )
        allowed_ids = {int(item["candidate_id"]) for item in candidate_pool}
    raw = client.structured_json(system_prompt, user_prompt, "selection_single_ai", FINAL_SCHEMA)
    return raw, allowed_ids


def _multi_ai(
    client: OpenAIClient,
    shared: dict[str, Any],
    catalog: str,
    candidate_pool: list[dict[str, Any]] | None,
    records: list[dict[str, Any]],
) -> tuple[dict[str, Any], set[int], list[str], dict[str, Any]]:
    plan_prompt = (
        "あなたは食材置換推薦の司令塔です。依頼内容と明示制約を読み、"
        "作業担当が使う食品の評価観点と確認事項を短く整理してください。"
        "must_avoidには避けるべき食品・食品の特徴だけを書き、担当者の役割や処理手順を書かないでください。"
        "この呼び出しで候補を選ばないという役割上の指示は、作業担当や確認担当への制約ではありません。"
        "入力されていない食事制限やアレルゲン制約を追加しないでください。"
    )
    raw_plan = client.structured_json(
        plan_prompt, json.dumps(shared, ensure_ascii=False), "selection_orchestrator", PLAN_SCHEMA,
    )
    plan, plan_sanitized = _sanitize_orchestrator_plan(raw_plan)

    work_prompt = (
        "あなたは食材置換推薦の作業担当です。与えられた食品情報から候補を最大8件選び、"
        "日本語で料理に役立つ理由、使い方、失敗リスクを記してください。元食材、食品群18、"
        "制約違反候補は選ばず、新しい食材を作らないでください。"
        "司令塔の観点は食品の評価基準です。司令塔自身が候補を選ばないという役割上の指示を引き継がず、"
        "条件に合う候補があれば少なくとも1件を選んでください。全候補が不適切な場合に限り空配列にしてください。"
    )
    if candidate_pool is None:
        work_input = (
            f"共通入力:\n{json.dumps(shared, ensure_ascii=False)}\n\n"
            f"司令塔の観点:\n{json.dumps(plan, ensure_ascii=False)}\n\n"
            "全食品カタログ（タブ区切り。列名は先頭行）:\n" + catalog
        )
        allowed_ids = {
            int(record["row_id"]) for record in records
            if int(record["row_id"]) != int(shared["source_candidate_id"])
            and _record_food_group(record) != "18"
        }
        reviewer_pool = None
    else:
        work_input = (
            f"共通入力:\n{json.dumps(shared, ensure_ascii=False)}\n\n"
            f"司令塔の観点:\n{json.dumps(plan, ensure_ascii=False)}\n\n"
            "検索・採点済み候補:\n" + json.dumps(candidate_pool, ensure_ascii=False)
        )
        allowed_ids = {int(item["candidate_id"]) for item in candidate_pool}
        reviewer_pool = candidate_pool
    worker = client.structured_json(work_prompt, work_input, "selection_worker", WORK_SCHEMA)
    worker["candidates"] = [
        item for item in worker.get("candidates", [])
        if int(item.get("candidate_id", -1)) in allowed_ids
        and int(item.get("candidate_id", -1)) != int(shared["source_candidate_id"])
    ]

    review_prompt = (
        "あなたは食材置換推薦の確認担当です。作業結果を料理としての適合性、"
        "明示制約、食品群18の除外、調理手順の現実性から検証してください。"
        "候補IDは許可候補一覧にあるものだけを返してください。より適切な候補が一覧内にあれば"
        "作業担当の候補と入れ替えて構いません。司令塔の役割上の指示を推薦禁止の条件として扱わないでください。"
        "作業担当に有効な候補があり、明示制約を満たすなら1件以上を返してください。"
        "候補が全て不適切な場合に限り空配列にしてください。"
    )
    if reviewer_pool is None:
        reviewer_source = "全食品カタログ（タブ区切り。列名は先頭行）:\n" + catalog
    else:
        reviewer_source = "検索・採点済みの許可候補一覧:\n" + json.dumps(reviewer_pool, ensure_ascii=False)
    review_input = (
        f"共通入力:\n{json.dumps(shared, ensure_ascii=False)}\n\n"
        f"司令塔の観点:\n{json.dumps(plan, ensure_ascii=False)}\n\n"
        f"作業担当の結果:\n{json.dumps(worker, ensure_ascii=False)}\n\n"
        f"{reviewer_source}"
    )
    review = client.structured_json(review_prompt, review_input, "selection_reviewer", REVIEW_SCHEMA)
    verified_ids: list[int] = []
    for candidate_id in review.get("candidate_ids", []):
        try:
            normalized_id = int(candidate_id)
        except (TypeError, ValueError):
            continue
        if (
            normalized_id in allowed_ids
            and normalized_id != int(shared["source_candidate_id"])
            and normalized_id not in verified_ids
        ):
            verified_ids.append(normalized_id)
    verified_ids = verified_ids[:TOP_K]

    if reviewer_pool is None:
        output_records = [records_by_id for records_by_id in records if int(records_by_id["row_id"]) in set(verified_ids)]
    else:
        verified_set = set(verified_ids)
        output_records = [
            {"row_id": item["candidate_id"], "name": item["name"]}
            for item in reviewer_pool if int(item["candidate_id"]) in verified_set
        ]
    work_by_id = {int(item["candidate_id"]): item for item in worker.get("candidates", [])}
    writer_input = {
        "shared_input": shared,
        "verification_notes": review.get("verification_notes", []),
        "verified_candidates": [
            {
                "candidate_id": int(record["row_id"]),
                "name": record["name"],
                "worker_notes": work_by_id.get(int(record["row_id"]), {}),
                **({"classic_score": next((item["classic_score"] for item in reviewer_pool
                                              if int(item["candidate_id"]) == int(record["row_id"])), None)}
                   if reviewer_pool is not None else {}),
            }
            for record in output_records
        ],
    }
    writer_prompt = (
        "あなたは食材置換推薦の出力担当です。確認済み候補だけを使って同じJSON Schemaの回答を作ります。"
        "candidate_idと食品名を変更・追加せず、候補は最大3件にしてください。"
        "理由、具体的な使い方、失敗リスクを日本語で記載してください。"
    )
    raw = client.structured_json(
        writer_prompt, json.dumps(writer_input, ensure_ascii=False), "selection_output_writer", FINAL_SCHEMA,
    )
    # The writer is presentation-only; the reviewer controls the allowed ID set and order.
    raw_ids = {int(item["candidate_id"]) for item in raw.get("candidates", [])
               if str(item.get("candidate_id", "")).lstrip("-").isdigit()}
    ranked_raw = {int(item["candidate_id"]): item for item in raw.get("candidates", [])
                  if str(item.get("candidate_id", "")).lstrip("-").isdigit()}
    writer_returned_ids = list(ranked_raw)
    ordered = [ranked_raw[candidate_id] for candidate_id in verified_ids if candidate_id in raw_ids]
    for candidate_id in verified_ids:
        if candidate_id not in raw_ids:
            fallback = work_by_id.get(candidate_id, {})
            ordered.append({"candidate_id": candidate_id, **fallback})
    raw["candidates"] = ordered[:TOP_K]
    raw["verification_notes"] = review.get("verification_notes", [])
    diagnostics = {
        "orchestrator_plan_sanitized": plan_sanitized,
        "orchestrator_plan": plan,
        "worker_candidate_ids": [int(item["candidate_id"]) for item in worker.get("candidates", [])],
        "review_candidate_ids": verified_ids,
        "writer_returned_candidate_ids": writer_returned_ids,
    }
    return raw, allowed_ids, list(review.get("verification_notes", [])), diagnostics


def _constraint_metrics(
    candidate_ids: list[int],
    records_by_id: dict[int, dict[str, Any]],
    profiles: dict[int, dict[str, Any]],
    analysis: dict[str, Any],
) -> tuple[int, int]:
    hard = 0
    unverified = 0
    for candidate_id in candidate_ids:
        record = records_by_id.get(candidate_id)
        if not record:
            continue
        violations = evaluate_constraints(record, profiles[candidate_id], analysis)
        hard += int(any(item.severity == "hard" for item in violations))
        unverified += int(any(item.code == "diet_unverified" for item in violations))
    return hard, unverified


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    items = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}:{line_number}: JSONとして読み込めません: {error}") from error
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{line_number}: 各行はJSONオブジェクトにしてください")
        items.append(value)
    return items


def _write_jsonl(path: Path, items: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item, ensure_ascii=False))
            handle.write("\n")


def run_selection_experiment(
    settings: Settings,
    inputs_path: Path,
    output_dir: Path,
    modes: list[str] | None = None,
    top_k: int = TOP_K,
    retrieval_k: int = RETRIEVAL_K,
) -> dict[str, Any]:
    selected_modes = modes or list(MODES)
    if top_k != TOP_K:
        raise ValueError(f"この比較仕様では top_k={TOP_K} に固定します")
    if retrieval_k != RETRIEVAL_K:
        raise ValueError(f"この比較仕様では retrieval_k={RETRIEVAL_K} に固定します")
    unknown = set(selected_modes) - set(MODES)
    if unknown:
        raise ValueError(f"未対応の方式です: {', '.join(sorted(unknown))}")

    input_cases = _read_jsonl(inputs_path)
    input_ids = [str(item.get("id", "")) for item in input_cases]
    if any(not case_id for case_id in input_ids) or len(input_ids) != len(set(input_ids)):
        raise ValueError("input file must have non-empty, unique case IDs")
    if settings.data_source != "excel_dictionary":
        raise ValueError("候補選択比較では同一Excelを使うため DATA_SOURCE=excel_dictionary が必要です")

    food_records = load_food_records(settings)
    records = [_record_dict(record) for record in food_records]
    records_by_id = {int(record["row_id"]): record for record in records}
    functional_dictionary = load_functional_dictionary(settings.food_all_dictionary_path)
    profiles = {
        int(record["row_id"]): profile_for_record(record, functional_dictionary)
        for record in records
    }
    catalog = _catalog_tsv(records, profiles)
    dictionary_hash = hashlib.sha256(settings.food_all_dictionary_path.read_bytes()).hexdigest()
    client = OpenAIClient(
        api_key=settings.openai_api_key,
        model=settings.openai_model,
        embedding_model=settings.embedding_model,
    )
    created_at = datetime.now(timezone.utc)
    output_dir.mkdir(parents=True, exist_ok=False)

    predictions: dict[str, list[dict[str, Any]]] = {mode: [] for mode in selected_modes}
    traces: dict[str, list[dict[str, Any]]] = {mode: [] for mode in selected_modes}
    for case in input_cases:
        case_id = str(case["id"])
        case_input = case["input"]
        source = _resolve_source(case_input, records)
        shared = _shared_task(case_input, source, profiles[int(source["row_id"])])
        needs_classic = any(mode.endswith("_classic") for mode in selected_modes)
        classic_pool = (
            _classic_candidates(case_input, source, records, profiles, retrieval_k)
            if needs_classic else None
        )
        constraints_analysis = _constraint_analysis(case_input)

        for mode in selected_modes:
            is_classic = mode.endswith("_classic")
            pool_payload = classic_pool if is_classic else None
            usage_start = len(client.usage_events)
            started = time.perf_counter()
            review_notes: list[str] = []
            pipeline_diagnostics: dict[str, Any] | None = None
            if mode.startswith("single_"):
                raw, model_allowed = _single_ai(
                    client, shared, catalog, pool_payload,
                )
                allowed_ids = model_allowed if model_allowed is not None else {
                    candidate_id for candidate_id, record in records_by_id.items()
                    if candidate_id != int(shared["source_candidate_id"])
                    and _record_food_group(record) != "18"
                }
            else:
                raw, allowed_ids, review_notes, pipeline_diagnostics = _multi_ai(
                    client, shared, catalog, pool_payload, records,
                )
            normalized = _normalized_answer(raw, shared, records_by_id, allowed_ids, top_k)
            elapsed = time.perf_counter() - started
            final_ids = [int(item["candidate_id"]) for item in normalized["candidates"]]
            hard_count, unverified_count = _constraint_metrics(
                final_ids, records_by_id, profiles, constraints_analysis,
            )
            prediction: dict[str, Any] = {
                "id": case_id,
                "candidates": [
                    {"candidate_id": item["candidate_id"], "ingredient_name": item["ingredient_name"]}
                    for item in normalized["candidates"]
                ],
            }
            if is_classic:
                prediction["retrieved_candidates"] = [
                    {"candidate_id": item["candidate_id"], "name": item["name"]}
                    for item in (classic_pool or [])
                ]
            predictions[mode].append(prediction)
            trace = {
                "id": case_id,
                "mode": mode,
                "prompt_version": PROMPT_VERSION,
                "classic_score_version": CLASSIC_SCORE_VERSION,
                "constraint_checker_version": CONSTRAINT_CHECKER_VERSION,
                "model": settings.openai_model,
                "dictionary_sha256": dictionary_hash,
                "llm_calls": client.usage_events[usage_start:],
                "elapsed_seconds": round(elapsed, 3),
                "candidate_pool_count": len(classic_pool) if is_classic else len(records),
                "retrieved_ids_and_scores": [
                    {"candidate_id": item["candidate_id"], "score": item["classic_score"], "components": item["score_components"]}
                    for item in (classic_pool or [])
                ] if is_classic else [],
                "final_candidate_ids": final_ids,
                "hard_constraint_violation_count": hard_count,
                "diet_unverified_candidate_count": unverified_count,
                "verification_notes": review_notes or normalized.get("verification_notes", []),
            }
            if pipeline_diagnostics is not None:
                trace["pipeline_diagnostics"] = pipeline_diagnostics
            traces[mode].append(trace)

    summaries: dict[str, Any] = {}
    output_artifacts: dict[str, dict[str, dict[str, str]]] = {}
    for mode in selected_modes:
        predictions_path = output_dir / f"{mode}.predictions.jsonl"
        trace_path = output_dir / f"{mode}.trace.jsonl"
        _write_jsonl(predictions_path, predictions[mode])
        _write_jsonl(trace_path, traces[mode])
        output_artifacts[mode] = {
            "predictions": {
                "path": predictions_path.name,
                "sha256": hashlib.sha256(predictions_path.read_bytes()).hexdigest(),
            },
            "trace": {
                "path": trace_path.name,
                "sha256": hashlib.sha256(trace_path.read_bytes()).hexdigest(),
            },
        }
        averaged: dict[str, float | None] = {}
        averaged["prediction_coverage"] = sum(bool(item["candidates"]) for item in predictions[mode]) / len(predictions[mode]) if predictions[mode] else 0.0
        averaged["avg_elapsed_seconds"] = sum(item["elapsed_seconds"] for item in traces[mode]) / len(traces[mode]) if traces[mode] else 0.0
        averaged["llm_call_count"] = sum(len(item["llm_calls"]) for item in traces[mode])
        averaged["input_tokens"] = sum(int(call.get("input_tokens") or 0) for item in traces[mode] for call in item["llm_calls"])
        averaged["output_tokens"] = sum(int(call.get("output_tokens") or 0) for item in traces[mode] for call in item["llm_calls"])
        summaries[mode] = averaged

    summary = {
        "run_id": output_dir.name,
        "output_dir": str(output_dir.resolve()),
        "cases": len(input_cases),
        "prompt_version": PROMPT_VERSION,
        "model": settings.openai_model,
        "record_count": len(records),
        "dictionary": str(settings.food_all_dictionary_path),
        "dictionary_sha256": dictionary_hash,
        "inputs_sha256": hashlib.sha256(inputs_path.read_bytes()).hexdigest(),
        "classic_score_weights": CLASSIC_SCORE_WEIGHTS,
        "classic_score_version": CLASSIC_SCORE_VERSION,
        "top_k": top_k,
        "retrieval_k": retrieval_k,
        "external_knowledge_enabled": False,
        "feedback_log_enabled": False,
        "modes": summaries,
    }
    manifest = {
        "schema_version": "inference-run-v1",
        "run_id": output_dir.name,
        "created_at_utc": created_at.isoformat(),
        "run_type": "inference_only",
        "inputs_path": str(inputs_path.resolve()),
        "inputs_sha256": summary["inputs_sha256"],
        "dictionary_path": str(settings.food_all_dictionary_path.resolve()),
        "dictionary_sha256": dictionary_hash,
        "model": settings.openai_model,
        "prompt_version": PROMPT_VERSION,
        "classic_score_version": CLASSIC_SCORE_VERSION,
        "constraint_checker_version": CONSTRAINT_CHECKER_VERSION,
        "modes": selected_modes,
        "artifacts": output_artifacts,
        "top_k": top_k,
        "retrieval_k": retrieval_k,
        "classic_score_weights": CLASSIC_SCORE_WEIGHTS,
        "external_knowledge_enabled": False,
        "feedback_log_enabled": False,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
