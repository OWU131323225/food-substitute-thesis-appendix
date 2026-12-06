from __future__ import annotations

import json
import hashlib
import math
from pathlib import Path
from typing import Any
from datetime import datetime, timezone

from .food_names import food_identity


def _alias_map(case: dict[str, Any]) -> dict[str, str]:
    """Case-local equivalences: {canonical_name: [accepted_name, ...]}."""
    aliases: dict[str, str] = {}
    for canonical, variants in case.get("aliases", {}).items():
        if not isinstance(variants, list) or not isinstance(canonical, str):
            raise ValueError("aliases は正規名から別名リストへの対応表にしてください")
        target = food_identity(canonical)
        for value in [canonical, *variants]:
            if not isinstance(value, str) or not food_identity(value):
                raise ValueError("別名には空でない文字列が必要です")
            key = food_identity(value)
            if key in aliases and aliases[key] != target:
                raise ValueError(f"別名の対応が重複しています: {value}")
            aliases[key] = target
    return aliases


def _names(values: list[Any], aliases: dict[str, str]) -> list[str]:
    result: list[str] = []
    for value in values:
        if isinstance(value, dict):
            # Only a shared canonical_id is portable across systems; row IDs are not.
            if value.get("canonical_id") is not None:
                result.append("id:" + str(value["canonical_id"]))
                continue
            value = value.get("ingredient_name") or value.get("name") or ""
        if not isinstance(value, str) or not food_identity(value):
            raise ValueError("評価候補には食品名または canonical_id が必要です")
        name = food_identity(value)
        result.append("name:" + aliases.get(name, name))
    return result


def _validate_cutoffs(k: int, retrieval_k: int) -> None:
    if k <= 0 or retrieval_k <= 0:
        raise ValueError("top-k と retrieval-k は正の整数にしてください")


def evaluate_case(case: dict[str, Any], prediction: dict[str, Any], k: int = 3, retrieval_k: int = 20) -> dict[str, float | None]:
    _validate_cutoffs(k, retrieval_k)
    aliases = _alias_map(case)
    relevant = set(_names(case.get("relevant", case.get("good_substitutes", [])), aliases))
    forbidden = set(_names(case.get("forbidden", case.get("bad_substitutes", [])), aliases))
    if relevant & forbidden:
        raise ValueError("正解候補と禁止候補が重複しています")
    ranked = _names(prediction.get("candidates", prediction.get("ranked_candidates", [])), aliases)
    top = ranked[:k]
    recall = None
    if "retrieved_candidates" in prediction:
        retrieved = _names(prediction["retrieved_candidates"], aliases)[:retrieval_k]
        recall = len(relevant & set(retrieved)) / len(relevant) if relevant else 0.0

    precision = len(relevant & set(top)) / k
    # Duplicates occupy slots but never earn additional relevance credit.
    seen: set[str] = set()
    dcg = 0.0
    for index, name in enumerate(top):
        if name in relevant and name not in seen:
            dcg += 1.0 / math.log2(index + 2)
        seen.add(name)
    ideal = sum(1.0 / math.log2(index + 2) for index in range(min(len(relevant), k)))
    return {
        f"recall@{retrieval_k}": recall,
        f"precision@{k}": precision,
        f"ndcg@{k}": dcg / ideal if ideal else 0.0,
        "constraint_violation_rate": sum(name in forbidden for name in top) / len(top) if top else 0.0,
    }


def _index_cases(items: list[dict[str, Any]], label: str) -> dict[str, dict[str, Any]]:
    indexed = {}
    for item in items:
        if item.get("id") is None or not str(item["id"]).strip():
            raise ValueError(f"{label} に id がありません")
        key = str(item["id"])
        if key in indexed:
            raise ValueError(f"{label} の id が重複しています: {key}")
        indexed[key] = item
    return indexed


def evaluate_files(gold_path: Path, predictions_path: Path, k: int = 3, retrieval_k: int = 20) -> dict[str, Any]:
    _validate_cutoffs(k, retrieval_k)
    gold = [json.loads(line) for line in gold_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    predictions = [json.loads(line) for line in predictions_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    gold_by_id = _index_cases(gold, "正解データ")
    by_id = _index_cases(predictions, "予測データ")
    if by_id.keys() - gold_by_id.keys():
        raise ValueError("予測データに正解データにない id があります")
    results: list[dict[str, Any]] = []
    missing = 0
    retrieval_scored = 0
    for case_id, case in gold_by_id.items():
        prediction = by_id.get(case_id)
        error = {}
        if prediction is None:
            missing += 1
            error = {"error": "missing_prediction"}
            prediction = {"candidates": [], "retrieved_candidates": []}
        elif "retrieved_candidates" in prediction:
            retrieval_scored += 1
        results.append({"id": case_id, **error, **evaluate_case(case, prediction, k, retrieval_k)})

    metric_keys = [f"recall@{retrieval_k}", f"precision@{k}", f"ndcg@{k}", "constraint_violation_rate"]
    # Never hide incomplete retrieval logging by averaging only available cases.
    summary = {}
    for key in metric_keys:
        values = [item[key] for item in results]
        summary[key] = None if not values or any(value is None for value in values) else sum(values) / len(values)
    return {
        "cases": len(gold), "scored": len(gold) - missing, "missing": missing,
        "prediction_coverage": (len(gold) - missing) / len(gold) if gold else 0.0,
        "retrieval_scored": retrieval_scored, "metrics": summary, "details": results,
    }


def _graded_judgments(case: dict[str, Any], aliases: dict[str, str]) -> dict[str, int]:
    raw_judgments = case.get("judgments")
    if not isinstance(raw_judgments, list) or not raw_judgments:
        raise ValueError("graded gold の各ケースには空でない judgments が必要です")

    grades: dict[str, int] = {}
    for judgment in raw_judgments:
        if not isinstance(judgment, dict):
            raise ValueError("judgments の各要素はオブジェクトにしてください")
        grade = judgment.get("grade")
        if type(grade) is not int or grade not in (0, 1, 2):
            raise ValueError("grade は 0、1、2 の整数にしてください")
        reason = judgment.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("judgments には空でない reason が必要です")
        name = _names([judgment], aliases)[0]
        if name in grades:
            raise ValueError(f"同じ候補に複数の判定があります: {name}")
        grades[name] = grade
    return grades


def _candidate_display_name(candidate: Any) -> str:
    if isinstance(candidate, dict):
        value = candidate.get("ingredient_name") or candidate.get("name") or candidate.get("canonical_id") or ""
        return str(value)
    return str(candidate)


def evaluate_graded_case(
    case: dict[str, Any],
    prediction: dict[str, Any],
    k: int = 3,
    retrieval_k: int = 20,
) -> dict[str, Any]:
    """Score ranked candidates against grades 0/1/2; omitted judgments are unjudged."""
    _validate_cutoffs(k, retrieval_k)
    aliases = _alias_map(case)
    grades = _graded_judgments(case, aliases)

    raw_ranked = prediction.get("candidates", prediction.get("ranked_candidates", []))
    if not isinstance(raw_ranked, list):
        raise ValueError("予測データの candidates は配列にしてください")
    ranked = _names(raw_ranked, aliases)
    top = ranked[:k]

    unjudged_keys: set[str] = set()
    for name in top:
        if name not in grades:
            unjudged_keys.add(name)
    display_by_key: dict[str, str] = {}
    for candidate, name in zip(raw_ranked[:k], top):
        display_by_key.setdefault(name, _candidate_display_name(candidate))
    unjudged = [display_by_key[name] for name in sorted(unjudged_keys)]

    metrics: dict[str, float | None] = {
        f"graded_precision@{k}": None,
        f"grade2_precision@{k}": None,
        f"graded_ndcg@{k}": None,
    }
    if not unjudged_keys:
        seen: set[str] = set()
        gain_total = 0
        grade2_total = 0
        dcg = 0.0
        for index, name in enumerate(top):
            if name in seen:
                continue
            seen.add(name)
            grade = grades[name]
            gain_total += grade
            grade2_total += grade == 2
            dcg += grade / math.log2(index + 2)

        ideal_grades = sorted(grades.values(), reverse=True)[:k]
        ideal_dcg = sum(grade / math.log2(index + 2) for index, grade in enumerate(ideal_grades))
        metrics = {
            f"graded_precision@{k}": gain_total / (2 * k),
            f"grade2_precision@{k}": grade2_total / k,
            f"graded_ndcg@{k}": dcg / ideal_dcg if ideal_dcg else 0.0,
        }

    accepted = {name for name, grade in grades.items() if grade > 0}
    recall: float | None = None
    if "retrieved_candidates" in prediction:
        raw_retrieved = prediction["retrieved_candidates"]
        if not isinstance(raw_retrieved, list):
            raise ValueError("予測データの retrieved_candidates は配列にしてください")
        retrieved = set(_names(raw_retrieved, aliases)[:retrieval_k])
        recall = len(accepted & retrieved) / len(accepted) if accepted else None

    judged_count = sum(name in grades for name in top)
    return {
        "case_status": "needs_judgment" if unjudged_keys else "scored",
        "unjudged_candidates": unjudged,
        "judged_candidate_count": judged_count,
        "top_k_candidate_count": len(top),
        f"accepted_recall@{retrieval_k}": recall,
        **metrics,
    }


def evaluate_graded_files(
    gold_path: Path,
    predictions_path: Path,
    k: int = 3,
    retrieval_k: int = 20,
    gold_manifest_path: Path | None = None,
) -> dict[str, Any]:
    _validate_cutoffs(k, retrieval_k)
    gold = [json.loads(line) for line in gold_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    predictions = [json.loads(line) for line in predictions_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    gold_by_id = _index_cases(gold, "正解データ")
    by_id = _index_cases(predictions, "予測データ")
    if by_id.keys() - gold_by_id.keys():
        raise ValueError("予測データに正解データにない id があります")

    selected_manifest_path = gold_manifest_path
    if selected_manifest_path is None:
        adjacent_manifest = gold_path.with_suffix(".manifest.json")
        if adjacent_manifest.is_file():
            selected_manifest_path = adjacent_manifest
    gold_manifest: dict[str, Any] | None = None
    gold_status = "unversioned"
    gold_manifest_sha256: str | None = None
    if selected_manifest_path is not None:
        gold_manifest = json.loads(selected_manifest_path.read_text(encoding="utf-8"))
        gold_status = str(gold_manifest.get("status", ""))
        if gold_status not in {"draft_for_review", "reviewed"}:
            raise ValueError("graded gold manifest の status は draft_for_review または reviewed にしてください")
        if gold_manifest.get("cases") is not None and gold_manifest["cases"] != len(gold):
            raise ValueError("graded gold manifest の cases と正解データ件数が一致しません")
        declared_gold_hash = gold_manifest.get("gold_sha256")
        if declared_gold_hash is not None:
            actual_gold_hash = hashlib.sha256(gold_path.read_bytes()).hexdigest()
            if declared_gold_hash != actual_gold_hash:
                raise ValueError("graded gold のSHA-256がmanifestと一致しません")
        if gold_status == "reviewed":
            if gold_manifest.get("schema_version") != "graded-gold-v1":
                raise ValueError("reviewed gold は schema_version=graded-gold-v1 が必要です")
            if not declared_gold_hash:
                raise ValueError("reviewed gold manifest には gold_sha256 が必要です")
            if not str(gold_manifest.get("rubric_version", "")).strip():
                raise ValueError("reviewed gold manifest には rubric_version が必要です")
            if not str(gold_manifest.get("reviewed_at", "")).strip():
                raise ValueError("reviewed gold manifest には reviewed_at が必要です")
            if not str(gold_manifest.get("reviewer", "")).strip():
                raise ValueError("reviewed gold manifest には reviewer が必要です")
        gold_manifest_sha256 = hashlib.sha256(selected_manifest_path.read_bytes()).hexdigest()

    results: list[dict[str, Any]] = []
    missing = 0
    retrieval_scored = 0
    for case_id, case in gold_by_id.items():
        prediction = by_id.get(case_id)
        error: dict[str, str] = {}
        if prediction is None:
            missing += 1
            error["error"] = "missing_prediction"
            prediction = {"candidates": []}
        elif "retrieved_candidates" in prediction:
            retrieval_scored += 1
        results.append({"id": case_id, **error, **evaluate_graded_case(case, prediction, k, retrieval_k)})

    ranking_keys = [f"graded_precision@{k}", f"grade2_precision@{k}", f"graded_ndcg@{k}"]
    summary: dict[str, float | None] = {}
    scored_cases = [item for item in results if item["case_status"] == "scored"]
    for key in ranking_keys:
        values = [item[key] for item in scored_cases]
        summary[key] = sum(float(value) for value in values) / len(values) if values else None

    recall_key = f"accepted_recall@{retrieval_k}"
    recall_values = [item[recall_key] for item in results]
    # Do not conceal cases without retrieval logs by averaging only the available ones.
    summary[recall_key] = (
        None
        if not recall_values or any(value is None for value in recall_values)
        else sum(float(value) for value in recall_values) / len(recall_values)
    )

    returned_top_k = sum(item["top_k_candidate_count"] for item in results)
    judged_top_k = sum(item["judged_candidate_count"] for item in results)
    needs_judgment = sum(item["case_status"] == "needs_judgment" for item in results)
    total_cases = len(gold)
    provisional_reasons: list[str] = []
    if gold_status != "reviewed":
        provisional_reasons.append("gold_not_reviewed")
    if needs_judgment:
        provisional_reasons.append("unjudged_top_k_candidates")
    return {
        "profile": "graded-v1",
        "gold_status": gold_status,
        "gold_manifest_path": str(selected_manifest_path.resolve()) if selected_manifest_path else None,
        "gold_manifest_sha256": gold_manifest_sha256,
        "official": not provisional_reasons,
        "provisional_reasons": provisional_reasons,
        "cases": total_cases,
        "scored_cases": len(scored_cases),
        "needs_judgment": needs_judgment,
        "missing_predictions": missing,
        "prediction_coverage": (total_cases - missing) / total_cases if total_cases else 0.0,
        "judged_case_coverage": len(scored_cases) / total_cases if total_cases else 0.0,
        "judged_candidate_coverage": judged_top_k / returned_top_k if returned_top_k else 1.0,
        "provisional": bool(provisional_reasons),
        "retrieval_scored": retrieval_scored,
        "metrics": summary,
        "details": results,
    }


def _constraint_assessment_status(
    candidate_count: int,
    hard_violation_count: int,
    diet_unverified_candidate_count: int,
) -> str:
    if candidate_count <= 0:
        return "not_evaluated"
    if hard_violation_count > 0:
        return "fail"
    if diet_unverified_candidate_count > 0:
        return "needs_review"
    return "pass"


def add_constraint_diagnostics(
    result: dict[str, Any],
    predictions_path: Path,
    trace_path: Path,
    run_manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Aggregate runtime constraint checks from a saved inference trace."""
    predictions = [
        json.loads(line) for line in predictions_path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    traces = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    prediction_by_id = _index_cases(predictions, "予測データ")
    trace_by_id = _index_cases(traces, "トレース")
    if prediction_by_id.keys() != trace_by_id.keys():
        raise ValueError("予測データとトレースの id が一致しません")

    versions = {str(item.get("constraint_checker_version", "")) for item in traces}
    if len(versions) != 1 or not next(iter(versions)):
        raise ValueError("トレースに一貫した constraint_checker_version がありません")
    modes = {str(item.get("mode", "")) for item in traces}
    if len(modes) != 1 or not next(iter(modes)):
        raise ValueError("トレースに一貫した mode がありません")

    run_manifest: dict[str, Any] | None = None
    run_manifest_sha256: str | None = None
    if run_manifest_path is not None:
        run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
        if run_manifest.get("schema_version") != "inference-run-v1":
            raise ValueError("未対応の推論実行マニフェストです")
        mode = next(iter(modes))
        if mode not in run_manifest.get("modes", []):
            raise ValueError(f"方式 {mode} は推論実行マニフェストにありません")
        artifacts = run_manifest.get("artifacts", {}).get(mode, {})
        for artifact_key, actual_path in (("predictions", predictions_path), ("trace", trace_path)):
            artifact = artifacts.get(artifact_key, {})
            expected_path = (run_manifest_path.parent / str(artifact.get("path", ""))).resolve()
            if not artifact.get("path") or expected_path != actual_path.resolve():
                raise ValueError(f"{artifact_key} ファイルが推論実行マニフェストと一致しません")
            actual_sha256 = hashlib.sha256(actual_path.read_bytes()).hexdigest()
            if actual_sha256 != artifact.get("sha256"):
                raise ValueError(f"{artifact_key} のSHA-256が推論実行マニフェストと一致しません")
        dictionary_hashes = {str(item.get("dictionary_sha256", "")) for item in traces}
        if dictionary_hashes != {str(run_manifest.get("dictionary_sha256", ""))}:
            raise ValueError("traceの辞書ハッシュが推論実行マニフェストと一致しません")
        run_manifest_sha256 = hashlib.sha256(run_manifest_path.read_bytes()).hexdigest()

    total_candidates = 0
    hard_violations = 0
    diet_unverified_candidates = 0
    cases_with_hard_violation = 0
    detail_by_id = {str(item["id"]): item for item in result.get("details", [])}
    for case_id, prediction in prediction_by_id.items():
        candidates = prediction.get("candidates", prediction.get("ranked_candidates", []))
        if not isinstance(candidates, list):
            raise ValueError(f"予測データ {case_id} の candidates は配列にしてください")
        trace = trace_by_id[case_id]
        hard = trace.get("hard_constraint_violation_count")
        unverified = trace.get("diet_unverified_candidate_count")
        if type(hard) is not int or hard < 0 or type(unverified) is not int or unverified < 0:
            raise ValueError(f"トレース {case_id} の制約チェック件数が不正です")
        if hard > len(candidates) or unverified > len(candidates):
            raise ValueError(f"トレース {case_id} の制約チェック件数が候補数を超えています")
        total_candidates += len(candidates)
        hard_violations += hard
        diet_unverified_candidates += unverified
        cases_with_hard_violation += int(hard > 0)
        detail = detail_by_id.get(case_id)
        if detail is not None:
            detail["hard_constraint_violation_count"] = hard
            detail["diet_unverified_candidate_count"] = unverified

    case_count = len(prediction_by_id)
    result["constraint_diagnostics"] = {
        "checker_version": next(iter(versions)),
        "mode": next(iter(modes)),
        "inference_run_id": run_manifest.get("run_id") if run_manifest else None,
        "inference_run_manifest_sha256": run_manifest_sha256,
        "traced_cases": case_count,
        "candidate_count": total_candidates,
        "hard_violation_count": hard_violations,
        "hard_violation_rate": hard_violations / total_candidates if total_candidates else None,
        "cases_with_hard_violation": cases_with_hard_violation,
        "hard_violation_case_rate": cases_with_hard_violation / case_count if case_count else None,
        "diet_unverified_candidate_count": diet_unverified_candidates,
        "diet_unverified_candidate_rate": diet_unverified_candidates / total_candidates if total_candidates else None,
        "assessment_status": _constraint_assessment_status(
            total_candidates, hard_violations, diet_unverified_candidates,
        ),
    }
    return result


def compare_selection_run(
    gold_path: Path,
    run_dir: Path,
    modes: list[str],
    output_dir: Path,
    k: int = 3,
    retrieval_k: int = 200,
    gold_manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Compare methods on the same cases that have fully judged top-k outputs."""
    if not modes or len(modes) != len(set(modes)):
        raise ValueError("比較方式は重複のないリストで指定してください")
    _validate_cutoffs(k, retrieval_k)

    run_manifest_path = run_dir / "manifest.json"
    run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    if run_manifest.get("schema_version") != "inference-run-v1":
        raise ValueError("未対応の推論実行マニフェストです")
    if set(run_manifest.get("modes", [])) != set(modes):
        raise ValueError("比較方式と推論実行マニフェストの方式が一致しません")
    if run_manifest.get("top_k") != k:
        raise ValueError(f"top_k は推論実行の設定 {run_manifest.get('top_k')} と一致させてください")
    if run_manifest.get("retrieval_k") != retrieval_k:
        raise ValueError(f"retrieval_k は推論実行の設定 {run_manifest.get('retrieval_k')} と一致させてください")

    evaluated: dict[str, dict[str, Any]] = {}
    traces_by_mode: dict[str, dict[str, dict[str, Any]]] = {}
    for mode in modes:
        predictions_path = run_dir / f"{mode}.predictions.jsonl"
        trace_path = run_dir / f"{mode}.trace.jsonl"
        mode_result = evaluate_graded_files(
            gold_path, predictions_path, k=k, retrieval_k=retrieval_k,
            gold_manifest_path=gold_manifest_path,
        )
        evaluated[mode] = add_constraint_diagnostics(
            mode_result, predictions_path, trace_path, run_manifest_path,
        )
        traces = [
            json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        traces_by_mode[mode] = _index_cases(traces, f"{mode} trace")

    gold_ids = [str(item["id"]) for item in evaluated[modes[0]]["details"]]
    details_by_mode = {
        mode: {str(item["id"]): item for item in evaluated[mode]["details"]}
        for mode in modes
    }
    common_case_ids: list[str] = []
    excluded_cases: list[dict[str, Any]] = []
    case_details: list[dict[str, Any]] = []
    for case_id in gold_ids:
        method_details = {mode: details_by_mode[mode][case_id] for mode in modes}
        reasons: dict[str, dict[str, Any]] = {}
        for mode, detail in method_details.items():
            if detail.get("error") == "missing_prediction":
                reasons[mode] = {"reason": "missing_prediction"}
            elif detail.get("case_status") == "needs_judgment":
                reasons[mode] = {
                    "reason": "unjudged_top_k_candidates",
                    "candidates": detail.get("unjudged_candidates", []),
                }
        included = not reasons
        if included:
            common_case_ids.append(case_id)
        else:
            excluded_cases.append({"id": case_id, "reasons_by_mode": reasons})
        case_details.append({
            "id": case_id,
            "included_in_common_comparison": included,
            "exclusion_reasons_by_mode": reasons,
            "methods": {
                mode: {
                    key: value for key, value in detail.items()
                    if key not in {"id", "error"}
                }
                for mode, detail in method_details.items()
            },
        })

    ranking_keys = [f"graded_ndcg@{k}", f"graded_precision@{k}", f"grade2_precision@{k}"]
    recall_key = f"accepted_recall@{retrieval_k}"
    method_summaries: dict[str, dict[str, Any]] = {}
    for mode in modes:
        mode_details = details_by_mode[mode]
        own_scored = [
            item for item in mode_details.values()
            if item.get("case_status") == "scored" and item.get("error") != "missing_prediction"
        ]
        common_details = [mode_details[case_id] for case_id in common_case_ids]
        metrics: dict[str, float | None] = {}
        for key in [*ranking_keys, recall_key]:
            values = [item.get(key) for item in common_details]
            metrics[key] = (
                None if not values or any(value is None for value in values)
                else sum(float(value) for value in values) / len(values)
            )

        candidate_count = sum(int(item.get("top_k_candidate_count", 0)) for item in common_details)
        hard_count = sum(int(item.get("hard_constraint_violation_count", 0)) for item in common_details)
        diet_unverified_count = sum(int(item.get("diet_unverified_candidate_count", 0)) for item in common_details)
        hard_violation_cases = sum(int(item.get("hard_constraint_violation_count", 0) > 0) for item in common_details)
        all_constraint_diagnostics = evaluated[mode]["constraint_diagnostics"]
        traces = traces_by_mode[mode]
        elapsed_values = [float(item.get("elapsed_seconds", 0) or 0) for item in traces.values()]
        input_tokens = sum(int(call.get("input_tokens") or 0) for item in traces.values() for call in item.get("llm_calls", []))
        output_tokens = sum(int(call.get("output_tokens") or 0) for item in traces.values() for call in item.get("llm_calls", []))
        method_summaries[mode] = {
            "scored_cases": len(own_scored),
            "scored_case_coverage": len(own_scored) / len(gold_ids) if gold_ids else 0.0,
            "common_case_count": len(common_details),
            "metrics_on_common_cases": metrics,
            "constraints_on_common_cases": {
                "candidate_count": candidate_count,
                "hard_violation_count": hard_count,
                "hard_violation_rate": hard_count / candidate_count if candidate_count else None,
                "cases_with_hard_violation": hard_violation_cases,
                "hard_violation_case_rate": hard_violation_cases / len(common_details) if common_details else None,
                "diet_unverified_candidate_count": diet_unverified_count,
                "diet_unverified_candidate_rate": diet_unverified_count / candidate_count if candidate_count else None,
                "assessment_status": _constraint_assessment_status(
                    candidate_count, hard_count, diet_unverified_count,
                ),
            },
            "constraint_assessment_all_run_cases": {
                "status": all_constraint_diagnostics["assessment_status"],
                "candidate_count": all_constraint_diagnostics["candidate_count"],
                "hard_violation_count": all_constraint_diagnostics["hard_violation_count"],
                "diet_unverified_candidate_count": all_constraint_diagnostics["diet_unverified_candidate_count"],
                "scope": "all traced predictions; independent of the common relevance-scored case set",
            },
            "execution_all_cases": {
                "avg_elapsed_seconds": sum(elapsed_values) / len(elapsed_values) if elapsed_values else None,
                "llm_call_count": sum(len(item.get("llm_calls", [])) for item in traces.values()),
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
            },
        }

    first_result = evaluated[modes[0]]
    provisional_reasons: list[str] = []
    if first_result.get("gold_status") != "reviewed":
        provisional_reasons.append("gold_not_reviewed")
    if excluded_cases:
        provisional_reasons.append("cases_excluded_from_common_comparison")
    summary = {
        "profile": "graded-four-way-comparison-v1",
        "inference_run_id": run_manifest.get("run_id"),
        "gold_status": first_result.get("gold_status"),
        "official": not provisional_reasons,
        "provisional": bool(provisional_reasons),
        "provisional_reasons": provisional_reasons,
        "cases_total": len(gold_ids),
        "common_case_count": len(common_case_ids),
        "common_case_coverage": len(common_case_ids) / len(gold_ids) if gold_ids else 0.0,
        "common_case_ids": common_case_ids,
        "excluded_case_count": len(excluded_cases),
        "excluded_cases": excluded_cases,
        "top_k": k,
        "retrieval_k": retrieval_k,
        "primary_metric": f"graded_ndcg@{k}",
        "secondary_metrics": [f"graded_precision@{k}", f"grade2_precision@{k}"],
        "methods": method_summaries,
    }

    output_dir.mkdir(parents=True, exist_ok=False)
    gold_manifest = first_result.get("gold_manifest_path")
    manifest = {
        "schema_version": "graded-comparison-artifact-v1",
        "comparison_id": output_dir.name,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "inference_run_id": run_manifest.get("run_id"),
        "inference_run_manifest_path": str(run_manifest_path.resolve()),
        "inference_run_manifest_sha256": hashlib.sha256(run_manifest_path.read_bytes()).hexdigest(),
        "gold_path": str(gold_path.resolve()),
        "gold_sha256": hashlib.sha256(gold_path.read_bytes()).hexdigest(),
        "gold_status": first_result.get("gold_status"),
        "gold_manifest_path": gold_manifest,
        "gold_manifest_sha256": first_result.get("gold_manifest_sha256"),
        "methods": {
            mode: run_manifest["artifacts"][mode]
            for mode in modes
        },
        "top_k": k,
        "retrieval_k": retrieval_k,
        "scorer": "food_substitute.evaluation.compare_selection_run",
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "cases.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in case_details), encoding="utf-8",
    )
    return {"comparison_id": output_dir.name, "output_dir": str(output_dir), "summary": summary}


def write_evaluation_artifact(
    result: dict[str, Any],
    gold_path: Path,
    predictions_path: Path,
    output_dir: Path,
    profile: str,
    k: int,
    retrieval_k: int,
    trace_path: Path | None = None,
    run_manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Persist an evaluation without modifying its gold or prediction inputs."""
    output_dir.mkdir(parents=True, exist_ok=False)
    details = result.get("details", [])
    summary = {key: value for key, value in result.items() if key != "details"}
    metric_profile = "graded-v1" if profile == "graded" else "binary-v1"
    manifest = {
        "schema_version": "evaluation-artifact-v1",
        "evaluation_id": output_dir.name,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "profile": metric_profile,
        "gold_path": str(gold_path.resolve()),
        "gold_sha256": hashlib.sha256(gold_path.read_bytes()).hexdigest(),
        "gold_status": result.get("gold_status"),
        "gold_manifest_path": result.get("gold_manifest_path"),
        "gold_manifest_sha256": result.get("gold_manifest_sha256"),
        "official": result.get("official"),
        "provisional": result.get("provisional"),
        "provisional_reasons": result.get("provisional_reasons"),
        "predictions_path": str(predictions_path.resolve()),
        "predictions_sha256": hashlib.sha256(predictions_path.read_bytes()).hexdigest(),
        "trace_path": str(trace_path.resolve()) if trace_path else None,
        "trace_sha256": hashlib.sha256(trace_path.read_bytes()).hexdigest() if trace_path else None,
        "inference_run_manifest_path": str(run_manifest_path.resolve()) if run_manifest_path else None,
        "inference_run_manifest_sha256": (
            hashlib.sha256(run_manifest_path.read_bytes()).hexdigest() if run_manifest_path else None
        ),
        "inference_run_id": result.get("constraint_diagnostics", {}).get("inference_run_id"),
        "method": result.get("constraint_diagnostics", {}).get("mode"),
        "top_k": k,
        "retrieval_k": retrieval_k,
        "scorer": "food_substitute.evaluation",
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    (output_dir / "cases.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in details), encoding="utf-8",
    )
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    return {"evaluation_id": output_dir.name, "output_dir": str(output_dir)}
