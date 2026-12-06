from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .aroma import aroma_tags, evaluate_aroma
from .allergy_knowledge import allergy_candidate_indexes, canonical_allergens
from .functional_dictionary import profile_for_record
from .dietary_constraints import diet_policy, candidate_categories
from .general_knowledge import general_candidate_indexes
from .models import AdvancedCandidateScore
from .ranker import aroma_similarity_scores, cosine_similarity_matrix, normalize_name, rerank_candidates
from .vegan_knowledge import vegan_candidate_indexes


CAPABILITY_TO_PROFILE_KEY = {
    "刻める": "can_be_minced",
    "みじん切り": "can_be_minced",
    "粒状": "can_be_minced",
    "崩せる": "fragility",
    "すり潰せる": "can_be_mashed",
    "揚げる": "can_be_fried",
    "揚げられる": "can_be_fried",
    "炒める": "can_be_fried",
    "煮る": "can_be_simmered",
    "煮込む": "can_be_simmered",
    "ソース": "absorbs_sauce",
    "吸う": "absorbs_sauce",
    "つなぎ": "can_bind",
    "主材": "can_be_main",
}

@dataclass(frozen=True)
class ConstraintViolation:
    code: str
    severity: str
    reason: str


def _tokens(values: Any) -> set[str]:
    if values is None:
        return set()
    if isinstance(values, str):
        values = values.replace("，", "、").replace(" ", "、").split("、")
    return {str(value).strip().lower() for value in values if str(value).strip()}


def _overlap_score(requirements: list[str], values: list[str], text: str = "") -> tuple[float, list[str]]:
    if not requirements:
        return 0.0, []

    haystack = " ".join([*values, text]).lower()
    matched = [item for item in requirements if item.lower() in haystack]
    score = len(matched) / max(len(requirements), 1)
    if score == 0:
        req_tokens = _tokens(requirements)
        value_tokens = _tokens(values)
        token_matches = sorted(req_tokens & value_tokens)
        score = len(token_matches) / max(len(req_tokens), 1)
        matched = token_matches
    return min(1.0, score), matched


def _level_score(value: str, desired: str = "高") -> float:
    if value == desired:
        return 1.0
    if value == "中":
        return 0.65
    if value == "低":
        return 0.25
    return 0.15


def _bool_score(value: str) -> float:
    if value == "true":
        return 1.0
    if value == "false":
        return 0.0
    return 0.15


def _diet_reject(profile: dict[str, Any], constraints: dict[str, Any]) -> str | None:
    avoid_allergens = canonical_allergens(constraints.get("avoid_allergens", []))
    allergens = canonical_allergens(profile.get("allergens", []))
    if avoid_allergens & allergens:
        return f"避けたいアレルゲンを含む可能性があります: {', '.join(sorted(avoid_allergens & allergens))}"
    return None


def _cooking_reject(profile: dict[str, Any], role_analysis: dict[str, Any]) -> str | None:
    methods = role_analysis["role_in_dish"].get("cooking_method", [])
    method_text = " ".join(methods)
    if ("煮" in method_text or "煮込" in method_text) and profile.get("can_be_simmered") == "false":
        return "煮る調理に向きにくい機能タグです"
    if ("揚" in method_text) and profile.get("can_be_fried") == "false":
        return "揚げ調理に向きにくい機能タグです"
    if ("炒" in method_text) and profile.get("heat_tolerance") == "低":
        return "炒め調理に対する加熱耐性が低い可能性があります"
    return None


def evaluate_constraints(
    record: dict[str, Any],
    profile: dict[str, Any],
    role_analysis: dict[str, Any],
) -> list[ConstraintViolation]:
    violations: list[ConstraintViolation] = []
    # Keep prepared dishes in the dictionary/index, but never recommend them
    # as ingredient substitutes, regardless of the retrieval route.
    if str(record.get("raw", {}).get("column_1", "")).strip() == "18":
        violations.append(ConstraintViolation(
            "prepared_dish", "hard", "調理済み食品（食品群18）は食材の置換候補から除外します",
        ))
    diet_reason = _diet_reject(profile, role_analysis.get("user_constraints", {}))
    if diet_reason:
        violations.append(ConstraintViolation("diet_or_allergen", "hard", diet_reason))

    excluded, allowed = diet_policy(role_analysis)
    categories = candidate_categories(record, profile)
    # Ingredient tags can reveal excluded categories in mixed foods. They do
    # not prove that a mixed food contains ONLY an explicitly permitted category.
    allergens = canonical_allergens(profile.get("allergens", []))
    contained = {category for allergen, category in {
        "卵": "egg", "乳": "dairy", "牛肉": "meat", "豚肉": "meat", "鶏肉": "meat",
        "さけ": "fish", "さば": "fish", "えび": "fish", "かに": "fish",
    }.items() if allergen in allergens}
    banned = (categories | contained) & excluded
    if banned:
        violations.append(ConstraintViolation("excluded_category", "hard", f"回避対象の食品カテゴリです: {', '.join(sorted(banned))}"))
    if "animal" in excluded and (profile.get("vegan") == "false" or categories or contained):
        if not categories or not (categories | contained) <= allowed:
            violations.append(ConstraintViolation("animal_product", "hard", "動物性回避条件に反します"))
    elif excluded and not categories and profile.get("vegan") != "true":
        violations.append(ConstraintViolation("diet_unverified", "soft", "食事条件への適合をタグだけでは確認できません。原材料を確認してください"))

    cooking_reason = _cooking_reject(profile, role_analysis)
    if cooking_reason:
        violations.append(ConstraintViolation("cooking_incompatible", "soft", cooking_reason + "。別調理や投入タイミングで対応できるか確認し、成立しなければ採用しないでください"))

    avoid_features = role_analysis["substitution_requirements"].get("avoid_features", [])
    all_text = " ".join(
        [
            record.get("name", ""),
            record.get("taste", ""),
            record.get("texture", ""),
            record.get("role", ""),
            " ".join(profile.get("flavor", [])),
            " ".join(profile.get("texture", [])),
            " ".join(profile.get("role", [])),
        ]
    )
    for feature in avoid_features:
        if feature and feature in all_text:
            violations.append(ConstraintViolation("avoided_feature", "soft", f"避けたい特徴に該当する可能性があります: {feature}"))

    method_text = " ".join(role_analysis["role_in_dish"].get("cooking_method", []))
    if "揚" in method_text and profile.get("water_release") == "高":
        violations.append(ConstraintViolation("high_water_release", "soft", "水分放出が高く、揚げ物では失敗しやすい可能性があります"))
    return violations


def hard_filter(
    record: dict[str, Any],
    profile: dict[str, Any],
    role_analysis: dict[str, Any],
) -> list[str]:
    """Return only reasons that actually exclude the candidate."""
    return [item.reason for item in evaluate_constraints(record, profile, role_analysis) if item.severity == "hard"]


def _tag_route_score(profile: dict[str, Any], role_analysis: dict[str, Any], record: dict[str, Any]) -> tuple[float, list[str]]:
    requirements = role_analysis["substitution_requirements"]
    tag_requirements = requirements.get("required_tags", []) + requirements.get("preferred_tags", [])
    capability_requirements = requirements.get("required_capabilities", [])
    if not tag_requirements and not capability_requirements:
        return 0.0, []
    role_score, role_matches = _overlap_score(
        tag_requirements,
        profile.get("role", []) + profile.get("texture", []) + profile.get("flavor", []),
        " ".join([record.get("role", ""), record.get("texture", ""), record.get("taste", "")]),
    )

    capability_scores: list[float] = []
    capability_matches: list[str] = []
    for requirement in capability_requirements:
        for keyword, key in CAPABILITY_TO_PROFILE_KEY.items():
            if keyword in requirement:
                value = profile.get(key, "unknown")
                score = _level_score(value) if key in {"fragility", "absorbs_sauce"} else _bool_score(value)
                capability_scores.append(score)
                if score >= 0.65:
                    capability_matches.append(requirement)
                break

    if not capability_scores:
        return role_score, role_matches
    return (role_score + sum(capability_scores) / len(capability_scores)) / 2, role_matches + capability_matches


def _score_candidate(
    record: dict[str, Any],
    profile: dict[str, Any],
    role_analysis: dict[str, Any],
    vector_score: float,
    tag_score: float,
    routes: list[str],
    external_checks: list[str] | None = None,
    aroma_score: float | None = None,
    aroma_evaluation: dict[str, Any] | None = None,
) -> AdvancedCandidateScore:
    role = role_analysis["role_in_dish"]
    role_fit, role_matches = _overlap_score(role.get("must_preserve", []) + role.get("primary", []), profile.get("role", []), record.get("role", ""))
    texture_fit, texture_matches = _overlap_score(role.get("texture_requirement", []), profile.get("texture", []), record.get("texture", ""))
    flavor_fit, flavor_matches = _overlap_score(role.get("flavor_requirement", []), profile.get("flavor", []), record.get("taste", ""))

    method_text = " ".join(role.get("cooking_method", []))
    cooking_parts: list[float] = []
    if "煮" in method_text:
        cooking_parts.append(_bool_score(profile.get("can_be_simmered", "unknown")))
    if "炒" in method_text or "焼" in method_text:
        cooking_parts.append(max(_bool_score(profile.get("can_be_fried", "unknown")), _level_score(profile.get("heat_tolerance", "不明"))))
    if "揚" in method_text:
        cooking_parts.append(_bool_score(profile.get("can_be_fried", "unknown")))
    cooking_fit = sum(cooking_parts) / len(cooking_parts) if cooking_parts else _level_score(profile.get("heat_tolerance", "不明"))

    violations = evaluate_constraints(record, profile, role_analysis)
    risk_reasons = [item.reason for item in violations]
    risk = min(1.0, sum(0.35 if item.severity == "hard" else 0.12 for item in violations))
    if profile.get("needs_review") == "true":
        risk = min(1.0, risk + 0.12)
        risk_reasons.append("機能タグが要確認です")

    availability = 0.75

    scores = {
        "role_fit": role_fit,
        "texture_fit": texture_fit,
        "flavor_fit": max(flavor_fit, _level_score(profile.get("umami", "不明")) * 0.75),
        "cooking_fit": cooking_fit,
        "availability": availability,
        "risk": risk,
        "adjustability": 0.55 if profile.get("needs_adjustment") == "true" else 0.78,
        "aroma_fit": aroma_score,
        "binding": _bool_score(profile.get("can_bind", "unknown")),
        "fat_content": _level_score(profile.get("oil_content", "不明")),
        "oil_fit": _level_score(profile.get("oil_content", "不明")),
        "sauce_absorption": _level_score(profile.get("absorbs_sauce", "不明")),
        "raw_edible": 0.5,
        "vector_fit": min(1.0, max(0.0, vector_score)),
        "tag_fit": min(1.0, max(0.0, tag_score)),
    }

    weights = role_analysis.get("scoring_weights", {})
    weighted_total = 0.0
    available_weight = 0.0
    for key, weight in weights.items():
        if scores.get(key, 0.0) is None:
            continue
        available_weight += float(weight)
        value = 1.0 - scores["risk"] if key == "risk" else scores.get(key, 0.0)
        weighted_total += float(weight) * value
    total_weight = sum(float(weight) for weight in weights.values())
    if available_weight > 0:
        weighted_total *= total_weight / available_weight
    route_bonus = 0.0
    if "過去成功事例" in routes:
        route_bonus += 0.14
    if any(route.startswith("allergy_source:") for route in routes):
        route_bonus += 0.16
    if any(route.startswith("vegan_source:") for route in routes):
        route_bonus += 0.14
    if any(route.startswith("general_source:") for route in routes):
        route_bonus += 0.08
    base_total = 0.78 * weighted_total + 0.12 * scores["vector_fit"] + 0.10 * scores["tag_fit"]
    if total_weight > 0 and available_weight == 0:
        # No evaluable weighted criteria: use the remaining retrieval signals.
        base_total /= 0.22
    total = min(1.0, base_total + route_bonus)

    return AdvancedCandidateScore(
        row_id=int(record["row_id"]),
        name=record["name"],
        total_score=float(total),
        scores=scores,
        routes=sorted(set(routes)),
        matched_features=sorted(set(role_matches + texture_matches + flavor_matches)),
        risks=risk_reasons,
        required_adjustments=list(profile.get("adjustment_notes", [])) + list(external_checks or [])
        + [item.reason for item in violations if item.code in {"cooking_incompatible", "diet_unverified"}],
        record=record,
        functional_profile=profile,
        aroma_evaluation=aroma_evaluation or {},
    )


def _success_candidate_indexes(
    log_path: Path,
    dish: str,
    source_ingredient: str,
    records: list[dict[str, Any]],
) -> dict[int, str]:
    if not log_path.exists():
        return {}
    name_to_index = {normalize_name(record["name"]): index for index, record in enumerate(records)}
    results: dict[int, str] = {}
    with log_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if item.get("human_rating", 0) and float(item["human_rating"]) < 4:
                continue
            if dish and dish not in str(item.get("dish", "")):
                continue
            if source_ingredient and source_ingredient not in str(item.get("source_ingredient", "")):
                continue
            for name in item.get("good_substitutes", []):
                index = name_to_index.get(normalize_name(str(name)))
                if index is not None:
                    results[index] = "過去成功事例"
    return results


def generate_candidates(
    source_record: dict[str, Any],
    records: list[dict[str, Any]],
    embeddings: dict[str, np.ndarray],
    functional_dictionary: dict[str, dict[str, Any]],
    role_analysis: dict[str, Any],
    evaluation_log_path: Path,
    allergy_knowledge: list[dict[str, Any]] | None = None,
    vegan_knowledge: list[dict[str, Any]] | None = None,
    general_knowledge: list[dict[str, Any]] | None = None,
    requirement_embedding: np.ndarray | None = None,
    pool_size: int = 80,
    aroma_semantic_scores: dict[str, list[float | None]] | None = None,
) -> tuple[list[AdvancedCandidateScore], list[dict[str, Any]]]:
    vector_ranked = rerank_candidates(source_record, records, embeddings, top_n=pool_size)
    aroma_scores = aroma_similarity_scores(int(source_record["row_id"]), records, embeddings)
    vector_by_index = {item.row_id: item.total_score for item in vector_ranked}
    routes_by_index: dict[int, list[str]] = {item.row_id: ["vector"] for item in vector_ranked}

    source_profile = profile_for_record(source_record, functional_dictionary)
    source_tags = aroma_tags(source_profile.get("aroma")) or aroma_tags(source_record.get("aroma"))
    aroma_evaluations = {}
    for index, record in enumerate(records):
        profile = profile_for_record(record, functional_dictionary)
        tags = aroma_tags(profile.get("aroma")) or aroma_tags(record.get("aroma"))
        evaluation = evaluate_aroma(
            role_analysis.get("aroma_requirements"), tags, source_tags, aroma_scores[index],
            {feature: values[index] for feature, values in (aroma_semantic_scores or {}).items()},
        )
        aroma_evaluations[index] = evaluation
        # A positive aroma match can retrieve foods outside the original vector pool.
        if index != int(source_record["row_id"]) and any(
            item["kind"] in {"desired", "preserve_source"} and item["match"] is not None
            and item["match"] >= 0.65 for item in evaluation["details"]
        ):
            routes_by_index.setdefault(index, []).append("aroma_requirement")

    requirement_scores: dict[int, float] = {}
    if requirement_embedding is not None:
        similarities = cosine_similarity_matrix(requirement_embedding, embeddings["profile"])
        request_count = min(pool_size, len(records))
        request_indexes = np.argsort(similarities)[::-1][:request_count]
        for raw_index in request_indexes:
            index = int(raw_index)
            if index == int(source_record["row_id"]):
                continue
            requirement_scores[index] = float(similarities[index])
            routes_by_index.setdefault(index, []).append("requirement_vector")

    tag_scores: dict[int, float] = {}
    for index, record in enumerate(records):
        if index == int(source_record["row_id"]):
            continue
        profile = profile_for_record(record, functional_dictionary)
        score, _ = _tag_route_score(profile, role_analysis, record)
        if score >= 0.25:
            tag_scores[index] = score
            routes_by_index.setdefault(index, []).append("tag")

    for index, route in _success_candidate_indexes(
        evaluation_log_path,
        role_analysis["dish"],
        role_analysis["source_ingredient"],
        records,
    ).items():
        routes_by_index.setdefault(index, []).append(route)

    external_checks: dict[int, list[str]] = {}
    if allergy_knowledge:
        allergy_routes, external_checks = allergy_candidate_indexes(allergy_knowledge, role_analysis, records)
        for index, route in allergy_routes.items():
            routes_by_index.setdefault(index, []).append(route)

    if vegan_knowledge:
        vegan_routes, vegan_checks = vegan_candidate_indexes(vegan_knowledge, role_analysis, records)
        for index, route in vegan_routes.items():
            routes_by_index.setdefault(index, []).append(route)
            external_checks.setdefault(index, []).extend(vegan_checks.get(index, []))

    if general_knowledge:
        general_routes, general_checks = general_candidate_indexes(general_knowledge, role_analysis, records)
        for index, route in general_routes.items():
            routes_by_index.setdefault(index, []).append(route)
            external_checks.setdefault(index, []).extend(general_checks.get(index, []))

    rejected: list[dict[str, Any]] = []
    candidates: list[AdvancedCandidateScore] = []
    for index, routes in routes_by_index.items():
        record = records[index]
        if normalize_name(record["name"]) == normalize_name(source_record["name"]):
            continue
        profile = profile_for_record(record, functional_dictionary)
        violations = evaluate_constraints(record, profile, role_analysis)
        hard_violations = [item for item in violations if item.severity == "hard"]
        if hard_violations:
            rejected.append({
                "name": record["name"],
                "reason": " / ".join(item.reason for item in hard_violations),
                "codes": [item.code for item in hard_violations],
            })
            continue
        candidate = _score_candidate(
            record=record,
            profile=profile,
            role_analysis=role_analysis,
            vector_score=max(float(vector_by_index.get(index, 0.0)), float(requirement_scores.get(index, 0.0))),
            tag_score=float(tag_scores.get(index, 0.0)),
            routes=routes,
            external_checks=external_checks.get(index, []),
            aroma_score=aroma_evaluations[index]["score"],
            aroma_evaluation=aroma_evaluations[index],
        )
        candidates.append(candidate)

    candidates.sort(key=lambda item: item.total_score, reverse=True)
    return candidates[:pool_size], rejected[:40]
