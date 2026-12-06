from __future__ import annotations

from typing import Any

from .openai_client import OpenAIClient
from .aroma import tag_match
from .dietary_constraints import normalize_constraints, diet_policy


ROLE_ANALYSIS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "dish",
        "source_ingredient",
        "substitution_intent",
        "user_constraints",
        "role_in_dish",
        "substitution_requirements",
        "scoring_weights",
    ],
    "properties": {
        "dish": {"type": "string"},
        "source_ingredient": {"type": "string"},
        "substitution_intent": {
            "type": "object",
            "additionalProperties": False,
            "required": ["intent", "allow_same_category", "same_category_policy"],
            "properties": {
                "intent": {
                    "type": "string",
                    "enum": ["avoid_animal", "avoid_meat", "non_meat_preferred", "same_category_allowed", "unspecified"],
                },
                "allow_same_category": {"type": "string", "enum": ["true", "false", "unknown"]},
                "same_category_policy": {"type": "string", "enum": ["exclude", "deprioritize", "allow"]},
            },
        },
        "user_constraints": {
            "type": "object",
            "additionalProperties": False,
            "required": ["diet", "avoid_allergens", "priority", "category_rules"],
            "properties": {
                "category_rules": {
                    "type": "array", "maxItems": 12,
                    "items": {
                        "type": "object", "additionalProperties": False,
                        "required": ["category", "action", "evidence"],
                        "properties": {
                            "category": {"type": "string", "enum": ["animal", "meat", "fish", "egg", "dairy"]},
                            "action": {"type": "string", "enum": ["avoid", "allow"]},
                            "evidence": {"type": "string"},
                        },
                    },
                },
                "diet": {"type": "array", "items": {"type": "string"}, "maxItems": 6},
                "avoid_allergens": {"type": "array", "items": {"type": "string"}, "maxItems": 10},
                "priority": {"type": "array", "items": {"type": "string"}, "maxItems": 6},
            },
        },
        "role_in_dish": {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "primary",
                "secondary",
                "must_preserve",
                "can_change",
                "cooking_method",
                "texture_requirement",
                "flavor_requirement",
            ],
            "properties": {
                "primary": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 8},
                "secondary": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
                "must_preserve": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 8},
                "can_change": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
                "cooking_method": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
                "texture_requirement": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
                "flavor_requirement": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
            },
        },
        "substitution_requirements": {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "required_tags",
                "preferred_tags",
                "required_capabilities",
                "avoid_features",
                "adjustment_focus",
            ],
            "properties": {
                "required_tags": {"type": "array", "items": {"type": "string"}, "maxItems": 12},
                "preferred_tags": {"type": "array", "items": {"type": "string"}, "maxItems": 16},
                "required_capabilities": {"type": "array", "items": {"type": "string"}, "maxItems": 12},
                "avoid_features": {"type": "array", "items": {"type": "string"}, "maxItems": 12},
                "adjustment_focus": {"type": "array", "items": {"type": "string"}, "maxItems": 10},
            },
        },
        "scoring_weights": {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "role_fit",
                "texture_fit",
                "flavor_fit",
                "cooking_fit",
                "availability",
                "risk",
                "adjustability",
                "aroma_fit",
                "binding",
                "fat_content",
                "oil_fit",
                "sauce_absorption",
                "raw_edible",
            ],
            "properties": {
                "role_fit": {"type": "number", "minimum": 0, "maximum": 1},
                "texture_fit": {"type": "number", "minimum": 0, "maximum": 1},
                "flavor_fit": {"type": "number", "minimum": 0, "maximum": 1},
                "cooking_fit": {"type": "number", "minimum": 0, "maximum": 1},
                "availability": {"type": "number", "minimum": 0, "maximum": 1},
                "risk": {"type": "number", "minimum": 0, "maximum": 1},
                "adjustability": {"type": "number", "minimum": 0, "maximum": 1},
                "aroma_fit": {"type": "number", "minimum": 0, "maximum": 1},
                "binding": {"type": "number", "minimum": 0, "maximum": 1},
                "fat_content": {"type": "number", "minimum": 0, "maximum": 1},
                "oil_fit": {"type": "number", "minimum": 0, "maximum": 1},
                "sauce_absorption": {"type": "number", "minimum": 0, "maximum": 1},
                "raw_edible": {"type": "number", "minimum": 0, "maximum": 1},
            },
        },
    },
}


AROMA_FEATURE_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["feature", "origin", "evidence"],
    "properties": {
        "feature": {"type": "string"},
        "origin": {"type": "string", "enum": ["user", "dish"]},
        "evidence": {"type": "string"},
    },
}
ROLE_ANALYSIS_SCHEMA["required"].append("aroma_requirements")
ROLE_ANALYSIS_SCHEMA["properties"]["aroma_requirements"] = {
    "type": "object", "additionalProperties": False,
    "required": ["desired", "avoid", "preserve_source", "importance", "reason"],
    "properties": {
        "desired": {"type": "array", "items": AROMA_FEATURE_SCHEMA, "maxItems": 8},
        "avoid": {"type": "array", "items": AROMA_FEATURE_SCHEMA, "maxItems": 8},
        "preserve_source": {"type": "string", "enum": ["yes", "no", "unknown"]},
        "importance": {"type": "number", "minimum": 0, "maximum": 1},
        "reason": {"type": "string"},
    },
}


def normalize_aroma_requirements(result: dict[str, Any], query: str) -> None:
    requirements = result.setdefault("aroma_requirements", {
        "desired": [], "avoid": [], "preserve_source": "unknown", "importance": 0.0,
        "reason": "香りの要求なし",
    })
    for kind in ("desired", "avoid"):
        # Avoidance needs an explicit user quotation; inferred preferences are not bans.
        requirements[kind] = [item for item in requirements.get(kind, [])
                              if item.get("feature", "").strip()
                              and (item.get("origin") == "dish" and kind == "desired"
                                   or item.get("origin") == "user" and item.get("evidence", "").strip()
                                   and item["evidence"] in query)]
    # An inferred preference must not contradict an explicit avoidance request.
    requirements["desired"] = [item for item in requirements["desired"]
                               if item.get("origin") != "dish" or not any(
                                   tag_match(avoid["feature"], [item["feature"]])[0] == 1.0
                                   for avoid in requirements["avoid"])]
    has_requirements = (requirements["desired"] or requirements["avoid"]
                        or requirements.get("preserve_source") == "yes")
    importance = min(1.0, max(0.0, float(requirements.get("importance", 0)))) if has_requirements else 0.0
    requirements["importance"] = importance
    weights = normalize_weights(result.get("scoring_weights", {}))
    others = {key: value for key, value in weights.items() if key != "aroma_fit"}
    total = sum(others.values())
    if total == 0 and importance < 1:
        others = {key: value for key, value in normalize_weights({}).items() if key != "aroma_fit"}
        total = sum(others.values())
    result["scoring_weights"] = {key: value * (1 - importance) / total if total else 0.0
                                 for key, value in others.items()}
    result["scoring_weights"]["aroma_fit"] = importance


def analyze_role(
    client: OpenAIClient,
    query: str,
    recipe_context: str,
    source_ingredient: str,
) -> dict[str, Any]:
    system_prompt = (
        "あなたは食材置換システムの料理文脈分析器です。"
        "候補名を直接出すのではなく、料理内で元食材が果たす機能、"
        "代替に必要な条件、制約、評価重みを構造化してください。"
        "scoring_weightsは、この料理と元食材の組み合わせ専用に動的に決め、"
        "全項目の合計が必ず1.0に近くなるようにしてください。"
        "substitution_intentでは、ユーザーが動物性食材を避ける場合はavoid_animal、"
        "肉だけを避ける場合はavoid_meat、同じ食材カテゴリも許容すると明示した場合はsame_category_allowedにしてください。"
        "ヴィーガンではない等の否定は制限にしないでください。肉回避と動物性全般回避、ベジタリアンとヴィーガンを区別してください。"
        "category_rulesはユーザーが明示した回避・許容だけを抽出し、evidenceに元クエリの該当部分をそのまま引用してください。推測した制限は禁止です。"
        "卵や乳製品の許容も個別に記録してください。許容はアレルゲン回避を解除しません。"
        "avoid_featuresには食感・風味の希望だけを入れ、食事制限はcategory_rules、アレルギーはavoid_allergensへ入れてください。"
        "料理の加熱工程を、すべての候補に必須の工程と決めつけないでください。"
        "aroma_requirementsでは必要な香りdesiredと避けたい香りavoidを分離してください。"
        "featureは肯定形の短い香りタグ（例: 柑橘香、魚香、燻製香）とし、否定や強さは混ぜないでください。"
        "ユーザーが明示した要求はorigin=user、evidenceは元クエリの正確な引用にしてください。"
        "料理文脈からの推定はorigin=dishとして根拠を説明し、ユーザーの希望に反する推定は追加しないでください。"
        "avoidにはユーザーが明示した回避だけを入れ、料理名から推定した禁止を作らないでください。"
        "元食材の香りを残す場合だけpreserve_source=yes、避ける希望ならno、不明ならunknownにしてください。"
        "importanceは総合評価で香りが占める重み0〜1で、scoring_weights.aroma_fitと揃えてください。"
        "香りの要求がなければdesired/avoidは空、preserve_source=unknown、importance=0にしてください。"
        "香りの強さや加熱後の変化はタグだけでは断定せずreasonに不足情報を残してください。"
        "ユーザー条件が曖昧でも勝手に断定せず、明示された条件に基づいて分析し、追加質問は生成しないでください。"
    )
    user_prompt = f"""
元クエリ: {query}
料理文脈: {recipe_context}
置換元食材: {source_ingredient}

機能軸:
- 食感、味、香り、旨味、油脂感、水分量、加熱耐性、崩れやすさ
- 刻めるか、すり潰せるか、ソースを吸うか、主材になれるか、つなぎになるか
- アレルゲン、食事制限、代替時の補正可能性
""".strip()
    result = client.structured_json(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        schema_name="dish_role_analysis",
        schema=ROLE_ANALYSIS_SCHEMA,
    )
    result["user_constraints"] = normalize_constraints(query, result["user_constraints"])
    result["substitution_intent"] = infer_substitution_intent(
        query, source_ingredient, result.get("substitution_intent", {}), result["user_constraints"]
    )
    normalize_aroma_requirements(result, query)
    return result


def infer_substitution_intent(
    query: str,
    source_ingredient: str,
    llm_intent: dict[str, Any] | None = None,
    constraints: dict[str, Any] | None = None,
) -> dict[str, str]:
    constraints = normalize_constraints(query, constraints or {})
    excluded, allowed = diet_policy({"user_constraints": constraints})
    if "animal" in excluded:
        intent, allow, policy = "avoid_animal", "false", "exclude"
    elif "meat" in excluded:
        intent, allow, policy = "avoid_meat", "false", "exclude"
    elif "meat" in allowed:
        intent, allow, policy = "same_category_allowed", "true", "allow"
    elif (llm_intent or {}).get("intent") == "non_meat_preferred":
        # An inferred preference can affect ranking, never hard exclusion.
        intent, allow, policy = "non_meat_preferred", "unknown", "deprioritize"
    else:
        intent, allow, policy = "unspecified", "unknown", "allow"
    return {"intent": intent, "allow_same_category": allow, "same_category_policy": policy}


def normalize_weights(weights: dict[str, Any]) -> dict[str, float]:
    numeric = {key: max(float(value or 0), 0.0) for key, value in weights.items()}
    total = sum(numeric.values())
    if total <= 0:
        return {
            "role_fit": 0.25,
            "texture_fit": 0.25,
            "flavor_fit": 0.2,
            "cooking_fit": 0.15,
            "availability": 0.05,
            "risk": 0.05,
            "adjustability": 0.05,
            "aroma_fit": 0.0,
            "binding": 0.0,
            "fat_content": 0.0,
            "oil_fit": 0.0,
            "sauce_absorption": 0.0,
            "raw_edible": 0.0,
        }
    return {key: value / total for key, value in numeric.items()}


def build_requirement_query(role_analysis: dict[str, Any]) -> str:
    """Build a retrieval query describing what the dish needs, not what the source resembles."""
    role = role_analysis.get("role_in_dish", {})
    requirements = role_analysis.get("substitution_requirements", {})
    constraints = role_analysis.get("user_constraints", {})
    fields = [
        f"料理:{role_analysis.get('dish', '')}",
        f"必要な役割:{'、'.join(role.get('primary', []) + role.get('must_preserve', []))}",
        f"必要な食感:{'、'.join(role.get('texture_requirement', []))}",
        f"必要な香り:{'、'.join(item['feature'] for item in role_analysis.get('aroma_requirements', {}).get('desired', []))}",
        f"必要な風味:{'、'.join(role.get('flavor_requirement', []))}",
        f"調理方法:{'、'.join(role.get('cooking_method', []))}",
        f"必須機能:{'、'.join(requirements.get('required_tags', []) + requirements.get('required_capabilities', []))}",
        f"優先機能:{'、'.join(requirements.get('preferred_tags', []))}",
        f"食事条件:{'、'.join(constraints.get('diet', []))}",
    ]
    return " | ".join(field for field in fields if not field.endswith(":"))
