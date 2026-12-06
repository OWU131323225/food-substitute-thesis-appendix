from __future__ import annotations

from typing import Any


def _as_list(value: Any) -> list[str]:
    if not value:
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    text = str(value).strip()
    return [text] if text else []


def _sentence(text: str) -> str:
    text = text.strip()
    if not text:
        return ""
    if text.endswith(("。", "！", "？", ".", "!", "?")):
        return text
    return f"{text}。"


def _candidate_reason(candidate: dict[str, Any]) -> str:
    reasons = _as_list(candidate.get("why_it_works"))
    compensation = _as_list(candidate.get("what_to_compensate"))
    risks = _as_list(candidate.get("failure_risks"))

    if reasons:
        return _sentence("、".join(reasons[:2]))
    if compensation:
        return _sentence("補正点は" + "、".join(compensation[:2]))
    if risks:
        return _sentence("注意点は" + "、".join(risks[:2]))
    return "料理全体のバランスを見ながら少なめから調整してください。"


def format_recommendation_text(result: dict[str, Any]) -> str:
    query = str(result.get("query") or "").strip()
    recipe_context = str(result.get("recipe_context") or "").strip()
    source_ingredient = str(result.get("source_ingredient") or "").strip()
    candidates = list(result.get("candidates") or [])

    if recipe_context and source_ingredient:
        title = f"{recipe_context}の{source_ingredient}代替なら、実用上はこの順です。"
    elif query:
        title = f"{query}なら、実用上はこの順です。"
    else:
        title = "代替候補は、実用上はこの順です。"

    lines: list[str] = []
    if query:
        lines.append(query)
    lines.append(title)
    lines.append("")

    for index, candidate in enumerate(candidates, start=1):
        name = str(candidate.get("ingredient_name") or "").strip() or f"候補{index}"
        lines.append(f"{index}. {name}")

        how_to_use = _as_list(candidate.get("how_to_use"))
        for item in how_to_use[:3]:
            lines.append(f"    - {_sentence(item)}")

        lines.append(f"    - {_candidate_reason(candidate)}")

        risks = _as_list(candidate.get("failure_risks"))
        if risks:
            lines.append(f"    - {_sentence(risks[0])}")
        lines.append("")

    if candidates:
        best = str(candidates[0].get("ingredient_name") or "").strip()
        summary = f"一番おすすめは {best} です。"
        role_summary = result.get("role_analysis_summary") or {}
        must_preserve = _as_list(role_summary.get("must_preserve"))
        if must_preserve:
            summary += f"{source_ingredient}の「{'・'.join(must_preserve[:3])}」の役割を補いやすいです。"
        lines.append(summary)

    return "\n".join(lines).rstrip()
