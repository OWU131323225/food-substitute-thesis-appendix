"""Explicit dietary policies, separate from inferred culinary preferences."""
from __future__ import annotations

import re
from typing import Any

DIET_TERMS = {
    "vegan": r"ヴィーガン|ビーガン|vegan",
    "vegetarian": r"ベジタリアン|vegetarian",
    "plant_based": r"植物性",
}
CATEGORY_TERMS = {
    "animal": r"動物性(?:食品|食材)?",
    "meat": r"肉",
    "fish": r"魚介(?:類)?|魚",
    "egg": r"鶏卵|卵",
    "dairy": r"乳製品|牛乳",
}
NEGATION = r"\s*(?:では|じゃ|で|は)?\s*(?:ありません|ない|なく|不要|なくてよい|なくてもよい)"


def explicit_diets(query: str) -> list[str]:
    result = []
    for diet, pattern in DIET_TERMS.items():
        for match in re.finditer(pattern, query, re.I):
            before, after = query[:match.start()], query[match.end():]
            if re.match(NEGATION, after) or re.search(r"(?:not|non)[ -]*$", before, re.I):
                continue
            if re.match(r"\s*(?:である)?必要(?:は|が)?(?:ない|ありません)", after):
                continue
            result.append(diet)
            break
    return result


def explicit_category_rules(query: str) -> list[dict[str, str]]:
    rules = []
    avoid = r"(?:以外|なし|抜き|不使用|(?:を|は)(?:使わない|使えない|避ける|食べない|食べられない|禁止))"
    allow = r"(?:(?:でも|は|も)(?:可(?!能ではない)|よい|良い|いい|使える|使ってよい|使っていい|食べられる|大丈夫|OK)|を使っても(?:よい|いい))"
    for category, term in CATEGORY_TERMS.items():
        for action, suffix in [("avoid", avoid), ("allow", allow)]:
            for match in re.finditer(rf"(?:{term})\s*{suffix}", query, re.I):
                # A negated restriction/permission must not become a hard rule.
                if re.match(NEGATION, query[match.end():]):
                    continue
                rules.append({"category": category, "action": action, "evidence": match.group()})
    if "ノンミート" in query:
        rules.append({"category": "meat", "action": "avoid", "evidence": "ノンミート"})
    return rules


def normalize_constraints(query: str, constraints: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(constraints)
    # A model's diet label alone must not turn a negated/unstated diet into a ban.
    normalized["diet"] = explicit_diets(query)
    rules = []
    for rule in constraints.get("category_rules", []):
        evidence = rule.get("evidence", "")
        if rule.get("category") not in CATEGORY_TERMS or rule.get("action") not in {"allow", "avoid"}:
            continue
        if not evidence or evidence not in query:
            continue
        # Known negated forms cannot be reintroduced by a model extraction.
        occurrences = list(re.finditer(re.escape(evidence), query))
        if all(re.match(NEGATION, query[m.end():]) for m in occurrences):
            continue
        if re.search(r"(?:では|じゃ)(?:ない|ありません)$", evidence):
            continue
        if any(re.search(pattern, evidence, re.I) for pattern in DIET_TERMS.values()) and not explicit_diets(evidence):
            continue
        rules.append(dict(rule))
    # Deterministic extraction takes precedence for the same category.
    explicit = explicit_category_rules(query)
    explicit_categories = {rule["category"] for rule in explicit}
    rules = [rule for rule in rules if rule["category"] not in explicit_categories] + explicit
    normalized["category_rules"] = rules
    return normalized


def diet_policy(analysis: dict[str, Any]) -> tuple[set[str], set[str]]:
    constraints = analysis.get("user_constraints", {})
    diets = explicit_diets("、".join(constraints.get("diet", [])))
    # Canonical labels emitted by normalize_constraints.
    diets += [d for d in constraints.get("diet", []) if d == "plant_based"]
    excluded: set[str] = set()
    allowed: set[str] = set()
    if any(d in diets for d in ("vegan", "plant_based")):
        excluded.add("animal")
    if "vegetarian" in diets:
        excluded.update(("meat", "fish"))
    intent = analysis.get("substitution_intent", {}).get("intent")
    if intent == "avoid_animal":
        excluded.add("animal")
    elif intent == "avoid_meat":
        excluded.add("meat")
    for rule in constraints.get("category_rules", []):
        category = rule.get("category")
        if category not in CATEGORY_TERMS:
            continue
        if rule.get("action") == "avoid":
            excluded.add(category)
        elif rule.get("action") == "allow":
            allowed.add(category)
    # Explicit bans win conflicting permissions; allergy checks are independent.
    allowed -= excluded
    return excluded, allowed


def candidate_categories(record: dict[str, Any], profile: dict[str, Any]) -> set[str]:
    group = str(record.get("raw", {}).get("column_1", "")).zfill(2)
    category = {"10": "fish", "11": "meat", "12": "egg", "13": "dairy"}.get(group)
    if category:
        return {category}
    name = record.get("name", "")
    for category, pattern in {
        "meat": r"^(?:＜畜肉類＞|＜鳥肉類＞|豚肉|牛肉|鶏肉|豚ひき肉|牛ひき肉|鶏ひき肉|豚肩肉|牛肩肉|鶏もも肉|鶏むね肉)",
        "fish": r"^(?:＜魚類＞|＜貝類＞|魚肉|さけ(?: |$)|鮭(?: |$))",
        "egg": r"^(?:鶏卵|卵$|卵白$|卵黄$)",
        "dairy": r"^(?:＜牛乳及び乳製品＞|牛乳$|普通牛乳$|バター$|チーズ$)",
    }.items():
        if re.search(pattern, name):
            return {category}
    return set()
