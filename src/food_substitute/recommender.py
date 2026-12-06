from __future__ import annotations

from typing import Any

from .models import AdvancedCandidateScore
from .openai_client import OpenAIClient


COMPONENT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["name", "component_type", "role", "amount_hint", "source"],
    "properties": {
        "name": {"type": "string"},
        "component_type": {"type": "string", "enum": ["main_ingredient"]},
        "role": {"type": "string"},
        "amount_hint": {"type": "string"},
        "source": {
            "type": "string",
            "enum": ["retrieved_candidate"],
        },
    },
}

RERANK_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["ranked_candidates", "rejected_candidates"],
    "properties": {
        "ranked_candidates": {
            "type": "array",
            "minItems": 1,
            "maxItems": 10,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "candidate_id",
                    "candidate_type",
                    "name",
                    "components",
                    "score",
                    "why_it_works",
                    "weaknesses",
                    "required_adjustments",
                ],
                "properties": {
                    "candidate_id": {"type": "integer"},
                    "candidate_type": {"type": "string", "enum": ["single"]},
                    "name": {"type": "string"},
                    "components": {"type": "array", "items": COMPONENT_SCHEMA, "minItems": 1, "maxItems": 1},
                    "score": {"type": "number", "minimum": 0, "maximum": 100},
                    "why_it_works": {"type": "array", "items": {"type": "string"}, "maxItems": 6},
                    "weaknesses": {"type": "array", "items": {"type": "string"}, "maxItems": 6},
                    "required_adjustments": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
                },
            },
        },
        "rejected_candidates": {
            "type": "array",
            "maxItems": 8,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["name", "reason"],
                "properties": {
                    "name": {"type": "string"},
                    "reason": {"type": "string"},
                },
            },
        },
    },
}


CRITIC_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["issues", "revised_ranking", "additional_rejections", "verification_notes"],
    "properties": {
        "issues": {
            "type": "array",
            "maxItems": 10,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["candidate", "severity", "issue", "fix"],
                "properties": {
                    "candidate": {"type": "string"},
                    "severity": {"type": "string", "enum": ["low", "medium", "high"]},
                    "issue": {"type": "string"},
                    "fix": {"type": "string"},
                },
            },
        },
        "revised_ranking": {"type": "array", "items": {"type": "integer"}, "minItems": 1, "maxItems": 8},
        "additional_rejections": {
            "type": "array",
            "maxItems": 6,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["name", "reason"],
                "properties": {"name": {"type": "string"}, "reason": {"type": "string"}},
            },
        },
        "verification_notes": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
    },
}


FINAL_ANSWER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "query",
        "recipe_context",
        "source_ingredient",
        "role_analysis_summary",
        "candidates",
        "rejected_candidates",
        "verification_notes",
    ],
    "properties": {
        "query": {"type": "string"},
        "recipe_context": {"type": "string"},
        "source_ingredient": {"type": "string"},
        "role_analysis_summary": {
            "type": "object",
            "additionalProperties": False,
            "required": ["must_preserve", "can_change", "cooking_context"],
            "properties": {
                "must_preserve": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
                "can_change": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
                "cooking_context": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
            },
        },
        "candidates": {
            "type": "array",
            "minItems": 1,
            "maxItems": 8,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "rank",
                    "candidate_id",
                    "candidate_type",
                    "ingredient_name",
                    "components",
                    "score",
                    "why_it_works",
                    "how_to_use",
                    "what_to_compensate",
                    "failure_risks",
                ],
                "properties": {
                    "rank": {"type": "integer"},
                    "candidate_id": {"type": "integer"},
                    "candidate_type": {"type": "string", "enum": ["single"]},
                    "ingredient_name": {"type": "string"},
                    "components": {"type": "array", "items": COMPONENT_SCHEMA, "minItems": 1, "maxItems": 1},
                    "score": {"type": "number"},
                    "why_it_works": {"type": "array", "items": {"type": "string"}, "maxItems": 6},
                    "how_to_use": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 8},
                    "what_to_compensate": {"type": "array", "items": {"type": "string"}, "maxItems": 6},
                    "failure_risks": {"type": "array", "items": {"type": "string"}, "maxItems": 6},
                },
            },
        },
        "rejected_candidates": {
            "type": "array",
            "maxItems": 8,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["name", "reason"],
                "properties": {"name": {"type": "string"}, "reason": {"type": "string"}},
            },
        },
        "verification_notes": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
    },
}


def _candidate_payload(candidates: list[AdvancedCandidateScore]) -> list[dict[str, Any]]:
    payload = []
    for candidate in candidates:
        profile = candidate.functional_profile
        payload.append(
            {
                "candidate_id": candidate.row_id,
                "name": candidate.name,
                "dictionary_name": candidate.record.get("name", candidate.name),
                "system_score": round(candidate.total_score, 4),
                "routes": candidate.routes,
                "scores": {key: (round(value, 4) if value is not None else None) for key, value in candidate.scores.items()},
                "aroma_evaluation": candidate.aroma_evaluation,
                "matched_features": candidate.matched_features,
                "risks": candidate.risks,
                "required_adjustments": candidate.required_adjustments,
                "features": {
                    "texture": profile.get("texture", []),
                    "flavor": profile.get("flavor", []),
                    "aroma": profile.get("aroma", []),
                    "role": profile.get("role", []),
                    "water_release": profile.get("water_release", "不明"),
                    "oil_content": profile.get("oil_content", "不明"),
                    "umami": profile.get("umami", "不明"),
                    "heat_tolerance": profile.get("heat_tolerance", "不明"),
                    "fragility": profile.get("fragility", "不明"),
                    "absorbs_sauce": profile.get("absorbs_sauce", "不明"),
                    "can_be_minced": profile.get("can_be_minced", "unknown"),
                    "can_be_mashed": profile.get("can_be_mashed", "unknown"),
                    "can_be_fried": profile.get("can_be_fried", "unknown"),
                    "can_be_simmered": profile.get("can_be_simmered", "unknown"),
                    "can_bind": profile.get("can_bind", "unknown"),
                    "can_be_main": profile.get("can_be_main", "unknown"),
                    "allergens": profile.get("allergens", []),
                    "vegan": profile.get("vegan", "unknown"),
                },
            }
        )
    return payload


def _normalize_final_candidates(
    candidates: list[dict[str, Any]],
    allowed_candidates: list[AdvancedCandidateScore],
    top_k: int,
) -> list[dict[str, Any]]:
    normalized_candidates: list[dict[str, Any]] = []
    allowed_by_id = {candidate.row_id: candidate for candidate in allowed_candidates}
    seen_ids: set[int] = set()

    for candidate in candidates:
        try:
            candidate_id = int(candidate.get("candidate_id"))
        except (TypeError, ValueError):
            continue
        if candidate_id not in allowed_by_id or candidate_id in seen_ids:
            continue

        allowed = allowed_by_id[candidate_id]
        canonical_name = allowed.name
        supplied_component = next(
            (item for item in candidate.get("components", []) if isinstance(item, dict)),
            {},
        )
        candidate["candidate_id"] = candidate_id
        candidate["candidate_type"] = "single"
        candidate["ingredient_name"] = canonical_name
        candidate["components"] = [{
            "name": canonical_name,
            "component_type": "main_ingredient",
            "role": str(supplied_component.get("role") or "置換する主食材"),
            "amount_hint": str(supplied_component.get("amount_hint") or "元食材の量を基準に調整"),
            "source": "retrieved_candidate",
        }]
        seen_ids.add(candidate_id)
        normalized_candidates.append(candidate)
        if len(normalized_candidates) >= top_k:
            break

    for index, candidate in enumerate(normalized_candidates, start=1):
        candidate["rank"] = index
    return normalized_candidates


def _normalize_reranked_candidates(
    result: dict[str, Any],
    allowed_candidates: list[AdvancedCandidateScore],
) -> dict[str, Any]:
    allowed_by_id = {candidate.row_id: candidate for candidate in allowed_candidates}
    normalized: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    for item in result.get("ranked_candidates", []):
        try:
            candidate_id = int(item.get("candidate_id"))
        except (TypeError, ValueError):
            continue
        if candidate_id not in allowed_by_id or candidate_id in seen_ids:
            continue
        allowed = allowed_by_id[candidate_id]
        item["candidate_id"] = candidate_id
        item["candidate_type"] = "single"
        item["name"] = allowed.name
        item["components"] = [{
            "name": allowed.name,
            "component_type": "main_ingredient",
            "role": "置換する主食材",
            "amount_hint": "元食材の量を基準に調整",
            "source": "retrieved_candidate",
        }]
        normalized.append(item)
        seen_ids.add(candidate_id)
    if not normalized:
        raise ValueError("AIの再ランキング結果に検索済み候補が含まれていません")
    result["ranked_candidates"] = normalized
    return result


def llm_rerank_candidates(
    client: OpenAIClient,
    query: str,
    role_analysis: dict[str, Any],
    source_record: dict[str, Any],
    candidates: list[AdvancedCandidateScore],
    rejected_candidates: list[dict[str, str]],
    external_hints: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    system_prompt = (
        "あなたは食材置換システムの審査員です。"
        "候補は検索・タグ・ルール・評価ログから集められ、機械スコアも付いています。"
        "scoresのnullはデータ不足による未評価であり、不適合や0点を意味しません。"
        "aroma_evaluationの根拠と未評価項目を尊重し、タグ上の非一致を香りの不存在と断定しないでください。"
        "料理文脈で本当に成立する順に再ランキングしてください。"
        "候補一覧にあるcandidate_idだけを選択し、候補を新規作成・追加・合成してはいけません。"
        "各候補は必ず単一食材とし、componentsには同じcandidate_idの食材を1件だけ入れてください。"
        "不足する機能を補う油脂・調味料・香味補正は候補にせず、required_adjustmentsに入れてください。"
        "外部代替食品ヒントは説明と検証にのみ使い、候補一覧にない食材を追加してはいけません。"
        "置換元食材そのものを候補に含めないでください。"
        "substitution_intentがnon_meat_preferred、avoid_meat、avoid_animalの場合、肉そのものの別部位は上位に置かず、非肉候補を優先してください。"
        "componentsのroleとamount_hintは必ず自然な日本語で書き、英語ラベルを使わないでください。"
        "返す候補は異なる原料カテゴリや機能アプローチに分散してください。"
        "自由回答は禁止です。必ずJSON Schemaに従い、弱点と補正方法も明示してください。"
    )
    user_prompt = f"""
元クエリ: {query}
役割分析:
{role_analysis}

置換元食材:
{source_record}

候補:
{_candidate_payload(candidates[:16])}

ルールで除外済み候補:
{rejected_candidates[:12]}

外部代替食品ヒント:
{external_hints or []}
""".strip()
    result = client.structured_json(system_prompt, user_prompt, "ingredient_llm_rerank", RERANK_SCHEMA)
    return _normalize_reranked_candidates(result, candidates)


def critique_ranking(
    client: OpenAIClient,
    query: str,
    role_analysis: dict[str, Any],
    reranked: dict[str, Any],
    candidates: list[AdvancedCandidateScore],
    external_hints: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    system_prompt = (
        "あなたは食材置換推薦の批判的検証器です。"
        "推薦が料理として不自然でないか、調理失敗リスクや制約違反がないか、"
        "より良い候補を落としていないかを検証してください。"
        "すべての候補が候補一覧のcandidate_idに対応する単一食材か検証してください。"
        "候補一覧にない食材や複合候補があれば、採用せず問題として報告してください。"
        "ユーザーの代替意図と異なるカテゴリの候補が上位にある場合は、意図不一致として順位を下げてください。"
        "肉回避は卵・乳製品の禁止ではありません。category_rulesの明示的な許容を尊重し、アレルゲン回避は必ず守ってください。"
        "調理不適合の注意がある候補は、加工・別調理・投入タイミングで成立する具体的手順を検証し、成立しない場合は除外してください。"
        "必要なら順位修正と追加除外をJSONで返してください。"
        "外部ヒント由来候補は、用途とrequired_checksを満たすかも検証してください。"
    )
    user_prompt = f"""
元クエリ: {query}
役割分析:
{role_analysis}

審査員ランキング:
{reranked}

候補の構造化データ:
{_candidate_payload(candidates[:16])}

外部代替食品ヒント:
{external_hints or []}
""".strip()
    return client.structured_json(system_prompt, user_prompt, "ingredient_critic", CRITIC_SCHEMA)


def generate_verified_answer(
    client: OpenAIClient,
    query: str,
    role_analysis: dict[str, Any],
    reranked: dict[str, Any],
    critique: dict[str, Any],
    hard_rejections: list[dict[str, str]],
    allowed_candidates: list[AdvancedCandidateScore],
    top_k: int,
    external_hints: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    system_prompt = (
        "あなたは食材置換システムの最終回答生成器です。"
        "候補と調理方法の提示で回答を完結させ、ユーザーへの追加質問は生成しないでください。"
        "候補名だけでなく、なぜ合うか、どう加工するか、何を補うか、"
        "失敗しやすい点まで、実際に調理できる粒度で出してください。"
        "審査員ランキングにあるcandidate_idだけを選択し、候補を新規作成・追加・合成してはいけません。"
        "すべて単一食材候補とし、componentsにはその候補自身を1件だけ入れてください。"
        "不足する機能を補う油脂・調味料・香味補正は候補にせず、how_to_useまたはwhat_to_compensateに書いてください。"
        "単一候補でもcomponentsにはその1食材を入れてください。"
        "componentsのroleとamount_hintは必ず日本語で書き、mainやfat supportのような英語ラベルを使わないでください。"
        "ingredient_nameはcandidate_idに対応する候補名から変更しないでください。"
        "表示名には辞書上の長い生データ名を使わないでください。"
        "置換元食材そのものは候補や構成要素に含めないでください。"
        "substitution_intentがnon_meat_preferred、avoid_meat、avoid_animalの場合は、肉そのものの別部位を最終候補の上位に置かず、非肉候補を優先してください。"
        "返す候補数が3件以上ある場合は、異なる原料カテゴリや機能アプローチへ分散してください。"
        "how_to_useには、元食材の分量が推定できる場合は「赤ワイン100mlの代わりに」のような置換量、"
        "推定できない場合も「少なめから調整」のような実用的な使い方を含めてください。"
        "香り評価の根拠を説明に反映し、partial/unevaluatedの不足情報や回避対象との一致はfailure_risksに明示してください。"
        "タグに記載がないことを香りの不存在と断定しないでください。"
        "審査員と批判役の結果を統合し、誇張せずJSON Schemaに従ってください。"
        "外部ヒント由来候補はrequired_checksを確認し、必要な商品確認をwhat_to_compensateまたはfailure_risksへ明示してください。"
    )
    user_prompt = f"""
元クエリ: {query}
役割分析:
{role_analysis}

審査員ランキング:
{reranked}

批判役の検証:
{critique}

ルール除外:
{hard_rejections[:8]}

候補の香り評価:
{[{"candidate_id": c.row_id, "aroma_evaluation": c.aroma_evaluation} for c in allowed_candidates]}

返す候補数: {top_k}

外部代替食品ヒント:
{external_hints or []}
""".strip()
    result = client.structured_json(system_prompt, user_prompt, "verified_ingredient_answer", FINAL_ANSWER_SCHEMA)
    result["candidates"] = _normalize_final_candidates(result["candidates"], allowed_candidates, top_k)
    if not result["candidates"]:
        raise ValueError("最終AIの回答に検索済み候補が含まれていません")
    return result
