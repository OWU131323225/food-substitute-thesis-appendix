from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .allergy_knowledge import allergy_substitution_hints, load_allergy_substitutions
from .aroma import semantic_aroma_scores
from .candidate_engine import evaluate_constraints, generate_candidates
from .config import get_settings
from .data_loader import load_food_records
from .excel_tagger import DEFAULT_SHEET, tag_excel
from .evaluation import (
    add_constraint_diagnostics,
    compare_selection_run,
    evaluate_files,
    evaluate_graded_files,
    write_evaluation_artifact,
)
from .functional_dictionary import load_functional_dictionary, profile_for_record
from .general_knowledge import general_substitution_hints, load_general_substitutions
from .indexer import build_index, load_index
from .openai_client import OpenAIClient
from .output_formatter import format_recommendation_text
from .query_parser import parse_query
from .ranker import resolve_source_record
from .recommender import critique_ranking, generate_verified_answer, llm_rerank_candidates
from .role_analyzer import analyze_role, build_requirement_query
from .selection_experiment import MODES as SELECTION_MODES, RETRIEVAL_K as SELECTION_RETRIEVAL_K, run_selection_experiment
from .vegan_knowledge import load_vegan_substitutions, vegan_substitution_hints


RECOMMEND_PROMPT_VERSION = "recommend-v1"
CONSTRAINT_CHECKER_VERSION = "selection-constraints-v1"


def _file_provenance(path: Path) -> dict[str, Any]:
    exists = path.is_file()
    return {
        "path": str(path.resolve()),
        "exists": exists,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest() if exists else None,
    }


def _recommendation_data_provenance(settings: Any) -> dict[str, Any]:
    data_dir = Path(settings.data_dir)
    dictionary_path = Path(settings.food_all_dictionary_path)
    index_manifest_path = data_dir / "manifest.json"
    index_files = [
        "records.jsonl",
        "embeddings_texture.npy",
        "embeddings_taste.npy",
        "embeddings_role.npy",
        "embeddings_components.npy",
        "embeddings_aroma.npy",
        "embeddings_profile.npy",
    ]
    if index_manifest_path.is_file():
        try:
            listed = json.loads(index_manifest_path.read_text(encoding="utf-8")).get("files", [])
            safe_names = [str(name) for name in listed if Path(str(name)).name == str(name)]
            if safe_names:
                index_files = safe_names
        except (json.JSONDecodeError, OSError):
            pass
    external_names = (
        "external_allergy_substitutions.jsonl",
        "external_vegan_substitutions.jsonl",
        "external_general_substitutions.jsonl",
        "evaluation_log.jsonl",
    )
    return {
        "data_source_type": settings.data_source,
        "food_dictionary": _file_provenance(dictionary_path),
        "index_manifest": _file_provenance(index_manifest_path),
        "index_files": {name: _file_provenance(data_dir / name) for name in index_files},
        "external_knowledge_and_feedback": {
            name: _file_provenance(data_dir / name) for name in external_names
        },
    }


def _write_jsonl_text(items: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items)


def _save_recommendation_run(
    output_dir: Path,
    case_id: str,
    query: str,
    parsed: dict[str, Any],
    role_analysis: dict[str, Any],
    result: dict[str, Any],
    displayed_output: str,
    trace: dict[str, Any],
    manifest_context: dict[str, Any],
) -> None:
    run_id = output_dir.name
    input_record = {
        "id": case_id,
        "query": query,
        "recipe_context": parsed["recipe_context"],
        "source_ingredient": parsed["source_ingredient"],
        "user_constraints": role_analysis.get("user_constraints", {}),
    }
    prediction_record = {
        "id": case_id,
        "candidates": [
            {
                "candidate_id": item["candidate_id"],
                "ingredient_name": item["ingredient_name"],
            }
            for item in result.get("candidates", [])
        ],
        "displayed_output": displayed_output,
    }
    trace_record = {"id": case_id, **trace}
    file_texts = {
        "input.jsonl": _write_jsonl_text([input_record]),
        "predictions.jsonl": _write_jsonl_text([prediction_record]),
        "trace.jsonl": _write_jsonl_text([trace_record]),
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    for filename, content in file_texts.items():
        (output_dir / filename).write_text(content, encoding="utf-8")

    artifact_hashes = {
        filename: hashlib.sha256(content.encode("utf-8")).hexdigest()
        for filename, content in file_texts.items()
    }
    try:
        app_version = importlib.metadata.version("food-substitute")
    except importlib.metadata.PackageNotFoundError:
        app_version = "unknown"
    created_at = datetime.now(timezone.utc).isoformat()
    manifest = {
        "schema_version": "inference-run-v1",
        "run_id": run_id,
        "created_at_utc": created_at,
        "run_type": "interactive_recommendation",
        "inputs_path": str((output_dir / "input.jsonl").resolve()),
        "inputs_sha256": artifact_hashes["input.jsonl"],
        "dictionary_path": manifest_context["data_sources"]["food_dictionary"]["path"],
        "dictionary_sha256": manifest_context["data_sources"]["food_dictionary"]["sha256"],
        "model": manifest_context["model"],
        "embedding_model": manifest_context["embedding_model"],
        "prompt_version": RECOMMEND_PROMPT_VERSION,
        "constraint_checker_version": CONSTRAINT_CHECKER_VERSION,
        "modes": ["recommend"],
        "artifacts": {
            "recommend": {
                "predictions": {
                    "path": "predictions.jsonl",
                    "sha256": artifact_hashes["predictions.jsonl"],
                },
                "trace": {
                    "path": "trace.jsonl",
                    "sha256": artifact_hashes["trace.jsonl"],
                },
            },
            "input": {"path": "input.jsonl", "sha256": artifact_hashes["input.jsonl"]},
        },
        "top_k": manifest_context["top_k"],
        "json_output": manifest_context["json_output"],
        "application_version": app_version,
        "data_sources": manifest_context["data_sources"],
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8",
    )


def build_index_command() -> None:
    settings = get_settings()
    records = load_food_records(settings)
    client = OpenAIClient(
        api_key=settings.openai_api_key,
        model=settings.openai_model,
        embedding_model=settings.embedding_model,
    )
    try:
        build_index(records, client, settings.data_dir)
    except Exception as error:
        raise SystemExit(f"インデックス作成に失敗しました: {error}") from error
    print(json.dumps({"status": "ok", "records_indexed": len(records)}, ensure_ascii=False))


def recommend_command(
    query: str,
    json_output: bool = False,
    top_k_override: int | None = None,
    save_run: bool = False,
    output_dir: str | None = None,
    case_id: str | None = None,
) -> None:
    print("loading settings", file=sys.stderr, flush=True)
    settings = get_settings()
    if output_dir and not save_run:
        raise ValueError("--output-dir は --save-run と一緒に指定してください")
    if case_id and not save_run:
        raise ValueError("--case-id は --save-run と一緒に指定してください")
    if case_id is not None and not case_id.strip():
        raise ValueError("--case-id は空にできません")
    if save_run:
        if output_dir is None:
            run_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            run_output_dir = Path(settings.data_dir) / "recommendation_runs" / f"run-{run_stamp}"
        else:
            run_output_dir = Path(output_dir)
        if run_output_dir.exists():
            raise FileExistsError(f"{run_output_dir} already exists; recommendation runs are never overwritten")
    else:
        run_output_dir = None
    inference_started = time.perf_counter()
    client = OpenAIClient(
        api_key=settings.openai_api_key,
        model=settings.openai_model,
        embedding_model=settings.embedding_model,
    )

    index_dir = Path(settings.data_dir)
    print("loading index", file=sys.stderr, flush=True)
    try:
        records, embeddings = load_index(index_dir)
    except FileNotFoundError as error:
        raise SystemExit(
            f"{error}\n"
            "推薦用インデックスがありません。先に次を実行してください:\n"
            "  food-substitute build-index"
        ) from error

    usage_start = len(client.usage_events)
    print("parsing query", file=sys.stderr, flush=True)
    parsed = parse_query(client, query)
    print(f"parsed query: dish={parsed['recipe_context']} source={parsed['source_ingredient']}", file=sys.stderr, flush=True)
    query_embedding = client.embed_texts([parsed["source_ingredient"]], label="query")[0]
    print("resolving source ingredient", file=sys.stderr, flush=True)
    source_record = resolve_source_record(
        parsed["source_ingredient"],
        records,
        embeddings["profile"],
        query_embedding,
    )
    print(f"resolved source: {source_record['name']}", file=sys.stderr, flush=True)

    requested_top_k = top_k_override if top_k_override is not None else settings.top_k
    top_k = min(max(requested_top_k, 1), 8)

    print("loading functional dictionary", file=sys.stderr, flush=True)
    functional_dictionary = load_functional_dictionary(settings.food_all_dictionary_path)
    print("analyzing role", file=sys.stderr, flush=True)
    role_analysis = analyze_role(
        client=client,
        query=query,
        recipe_context=parsed["recipe_context"],
        source_ingredient=parsed["source_ingredient"],
    )
    role_analysis["dish"] = role_analysis.get("dish") or parsed["recipe_context"]
    role_analysis["source_ingredient"] = role_analysis.get("source_ingredient") or parsed["source_ingredient"]

    requirement_query = build_requirement_query(role_analysis)
    print("embedding dish requirements", file=sys.stderr, flush=True)
    requirement_embedding = client.embed_texts([requirement_query], label="requirements")[0]

    aroma_scores = semantic_aroma_scores(client, role_analysis.get("aroma_requirements", {}), records, embeddings)

    print("generating candidates", file=sys.stderr, flush=True)
    allergy_knowledge = load_allergy_substitutions(Path(settings.data_dir) / "external_allergy_substitutions.jsonl")
    vegan_knowledge = load_vegan_substitutions(Path(settings.data_dir) / "external_vegan_substitutions.jsonl")
    general_knowledge = load_general_substitutions(Path(settings.data_dir) / "external_general_substitutions.jsonl")
    candidates, hard_rejections = generate_candidates(
        source_record=source_record,
        records=records,
        embeddings=embeddings,
        functional_dictionary=functional_dictionary,
        role_analysis=role_analysis,
        evaluation_log_path=Path(settings.data_dir) / "evaluation_log.jsonl",
        allergy_knowledge=allergy_knowledge,
        vegan_knowledge=vegan_knowledge,
        general_knowledge=general_knowledge,
        requirement_embedding=requirement_embedding,
        aroma_semantic_scores=aroma_scores,
        pool_size=max(80, top_k * 16),
    )
    if not candidates:
        raise ValueError("No candidates remained after retrieval and hard filtering")
    external_hints = [
        *allergy_substitution_hints(allergy_knowledge, role_analysis),
        *vegan_substitution_hints(vegan_knowledge, role_analysis),
        *general_substitution_hints(general_knowledge, role_analysis),
    ]
    print(f"generated candidates: {len(candidates)} kept, {len(hard_rejections)} hard rejected", file=sys.stderr, flush=True)

    print("reranking candidates", file=sys.stderr, flush=True)
    reranked = llm_rerank_candidates(
        client=client,
        query=query,
        role_analysis=role_analysis,
        source_record=source_record,
        candidates=candidates[:24],
        rejected_candidates=hard_rejections,
        external_hints=external_hints,
    )
    print("critiquing ranking", file=sys.stderr, flush=True)
    critique = critique_ranking(
        client=client,
        query=query,
        role_analysis=role_analysis,
        reranked=reranked,
        candidates=candidates[:24],
        external_hints=external_hints,
    )
    print("generating final answer", file=sys.stderr, flush=True)
    result = generate_verified_answer(
        client=client,
        query=query,
        role_analysis=role_analysis,
        reranked=reranked,
        critique=critique,
        hard_rejections=hard_rejections + reranked.get("rejected_candidates", []) + critique.get("additional_rejections", []),
        allowed_candidates=candidates[:24],
        top_k=top_k,
        external_hints=external_hints,
    )
    result["recipe_context"] = parsed["recipe_context"]
    result["source_ingredient"] = parsed["source_ingredient"]
    records_by_id = {int(record["row_id"]): record for record in records}
    constraint_checks: list[dict[str, Any]] = []
    hard_violation_count = 0
    diet_unverified_count = 0
    for item in result.get("candidates", []):
        candidate_id = int(item["candidate_id"])
        record = records_by_id[candidate_id]
        violations = evaluate_constraints(
            record, profile_for_record(record, functional_dictionary), role_analysis,
        )
        has_hard = any(violation.severity == "hard" for violation in violations)
        has_diet_unverified = any(violation.code == "diet_unverified" for violation in violations)
        hard_violation_count += int(has_hard)
        diet_unverified_count += int(has_diet_unverified)
        constraint_checks.append({
            "candidate_id": candidate_id,
            "ingredient_name": item["ingredient_name"],
            "assessment_status": "fail" if has_hard else "needs_review" if has_diet_unverified else "pass",
            "violations": [
                {"code": violation.code, "severity": violation.severity, "reason": violation.reason}
                for violation in violations
            ],
        })
    inference_elapsed_seconds = round(time.perf_counter() - inference_started, 3)
    data_sources = _recommendation_data_provenance(settings) if save_run else None
    run_trace = {
        "mode": "recommend",
        "prompt_version": RECOMMEND_PROMPT_VERSION,
        "constraint_checker_version": CONSTRAINT_CHECKER_VERSION,
        "source_record": source_record["name"],
        "dictionary": str(settings.food_all_dictionary_path),
        "dictionary_sha256": data_sources["food_dictionary"]["sha256"] if data_sources else None,
        "candidate_generation": {
            "retrieved_count": len(candidates),
            "hard_rejected_count": len(hard_rejections),
            "external_hint_count": len(external_hints),
            "routes": sorted({route for candidate in candidates for route in candidate.routes}),
        },
        "dynamic_weights": role_analysis["scoring_weights"],
        "aroma_requirements": role_analysis.get("aroma_requirements", {}),
        "aroma_evaluations": [
            {"candidate_id": c.row_id, "name": c.name, **c.aroma_evaluation}
            for c in candidates[:24]
        ],
        "retrieved_ids_and_scores": [
            {
                "candidate_id": candidate.row_id,
                "name": candidate.name,
                "score": candidate.total_score,
                "components": candidate.scores,
                "routes": candidate.routes,
            }
            for candidate in candidates[:24]
        ],
        "final_candidate_ids": [int(item["candidate_id"]) for item in result.get("candidates", [])],
        "final_candidates": [
            {
                "rank": rank,
                "candidate_id": int(item["candidate_id"]),
                "ingredient_name": item["ingredient_name"],
                "retrieval_score": next(
                    (candidate.total_score for candidate in candidates if candidate.row_id == int(item["candidate_id"])),
                    None,
                ),
            }
            for rank, item in enumerate(result.get("candidates", []), start=1)
        ],
        "constraint_checks": constraint_checks,
        "hard_constraint_violation_count": hard_violation_count,
        "diet_unverified_candidate_count": diet_unverified_count,
        "llm_calls": client.usage_events[usage_start:],
        "elapsed_seconds": inference_elapsed_seconds,
    }
    result["trace"] = run_trace
    print("done", file=sys.stderr, flush=True)
    displayed_output = (
        json.dumps(result, ensure_ascii=False, indent=2)
        if json_output else format_recommendation_text(result)
    )
    if run_output_dir is not None:
        _save_recommendation_run(
            run_output_dir, case_id.strip() if case_id else run_output_dir.name,
            query, parsed, role_analysis, result,
            displayed_output, run_trace,
            {
                "model": settings.openai_model,
                "embedding_model": settings.embedding_model,
                "top_k": top_k,
                "json_output": json_output,
                "data_sources": data_sources,
            },
        )
        print(f"saved recommendation run: {run_output_dir}", file=sys.stderr, flush=True)
    if json_output:
        print(displayed_output)
    else:
        print(displayed_output)


def tag_excel_command(input_path: str, output_path: str, sheet_name: str, limit: int, batch_size: int, overwrite: bool) -> None:
    output_file = Path(output_path)
    if output_file.exists() and not overwrite:
        raise FileExistsError(f"{output_file} already exists. Pass --overwrite only when you intentionally want to replace it.")

    settings = get_settings()
    client = OpenAIClient(
        api_key=settings.openai_api_key,
        model=settings.openai_model,
        embedding_model=settings.embedding_model,
    )
    result = tag_excel(
        input_path=Path(input_path),
        output_path=output_file,
        client=client,
        sheet_name=sheet_name,
        limit=limit,
        batch_size=batch_size,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def log_feedback_command(args: argparse.Namespace) -> None:
    settings = get_settings()
    log_path = Path(settings.data_dir) / "evaluation_log.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    item: dict[str, Any] = {
        "query": args.query,
        "dish": args.dish,
        "source_ingredient": args.source_ingredient,
        "good_substitutes": args.good,
        "bad_substitutes": args.bad,
        "reason": args.reason,
        "cooking_notes": args.cooking_notes,
        "human_rating": args.rating,
    }
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(item, ensure_ascii=False))
        handle.write("\n")
    print(json.dumps({"status": "ok", "path": str(log_path), "logged": item}, ensure_ascii=False, indent=2))


def evaluate_command(
    gold: str,
    predictions: str,
    top_k: int,
    retrieval_k: int,
    profile: str = "binary",
    output_dir: str | None = None,
    trace: str | None = None,
    run_manifest: str | None = None,
    gold_manifest: str | None = None,
) -> None:
    if profile == "graded":
        result = evaluate_graded_files(
            Path(gold), Path(predictions), k=top_k, retrieval_k=retrieval_k,
            gold_manifest_path=Path(gold_manifest) if gold_manifest else None,
        )
    else:
        if gold_manifest:
            raise ValueError("--gold-manifest は --profile graded の場合だけ使えます")
        result = evaluate_files(Path(gold), Path(predictions), k=top_k, retrieval_k=retrieval_k)
    run_manifest_path = Path(run_manifest) if run_manifest else None
    if trace:
        trace_path = Path(trace)
        if run_manifest_path is None and (trace_path.parent / "manifest.json").is_file():
            run_manifest_path = trace_path.parent / "manifest.json"
        result = add_constraint_diagnostics(result, Path(predictions), trace_path, run_manifest_path)
    elif run_manifest_path is not None:
        raise ValueError("--run-manifest は --trace と一緒に指定してください")
    if output_dir:
        artifact = write_evaluation_artifact(
            result, Path(gold), Path(predictions), Path(output_dir), profile, top_k, retrieval_k,
            Path(trace) if trace else None, run_manifest_path,
        )
        summary = {key: value for key, value in result.items() if key != "details"}
        result = {"status": "ok", **artifact, "summary": summary}
    print(json.dumps(result, ensure_ascii=False, indent=2))


def selection_experiment_command(
    inputs: str,
    output_dir: str | None,
    modes: list[str],
    top_k: int,
    retrieval_k: int,
) -> None:
    if output_dir is None:
        run_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output_dir = f"data/selection_runs/run-{run_stamp}"
    result = run_selection_experiment(
        settings=get_settings(),
        inputs_path=Path(inputs),
        output_dir=Path(output_dir),
        modes=modes,
        top_k=top_k,
        retrieval_k=retrieval_k,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def compare_selection_command(
    gold: str,
    run_dir: str,
    output_dir: str | None,
    top_k: int,
    retrieval_k: int,
    gold_manifest: str | None = None,
) -> None:
    if output_dir is None:
        run_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output_dir = f"data/evaluations/comparison-{run_stamp}"
    result = compare_selection_run(
        gold_path=Path(gold),
        run_dir=Path(run_dir),
        modes=list(SELECTION_MODES),
        output_dir=Path(output_dir),
        k=top_k,
        retrieval_k=retrieval_k,
        gold_manifest_path=Path(gold_manifest) if gold_manifest else None,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="AI食材置換システム")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("build-index", help="Build vector index from the configured food data source")

    recommend_parser = subparsers.add_parser("recommend", help="Recommend substitute ingredients with retrieval, reasoning, and verification")
    recommend_parser.add_argument("query", help="Natural language query such as '麻婆豆腐でひき肉の代わりは？'")
    recommend_parser.add_argument("--json", action="store_true", help="Output raw JSON instead of a readable Japanese answer")
    recommend_parser.add_argument("--top-k", type=int, help="Number of final candidates to return. Defaults to TOP_K and is capped at 8.")
    recommend_parser.add_argument(
        "--save-run", action="store_true",
        help="Explicitly save this recommendation and its structured trace for later offline evaluation",
    )
    recommend_parser.add_argument(
        "--output-dir", help="Run artifact directory; requires --save-run (default: unique data/recommendation_runs directory)",
    )
    recommend_parser.add_argument(
        "--case-id", help="Optional ID matching a row in the gold JSONL when saving a single-case run",
    )

    tag_parser = subparsers.add_parser("tag-excel", help="Add structured functional tags to an Excel food table")
    tag_parser.add_argument("--input", required=True, help="Input .xlsx path")
    tag_parser.add_argument("--output", default="data/food_dictionary_tagged_candidate.xlsx", help="Output .xlsx path")
    tag_parser.add_argument("--sheet", default=DEFAULT_SHEET, help="Worksheet name to tag")
    tag_parser.add_argument("--limit", type=int, default=30, help="Number of food rows to tag")
    tag_parser.add_argument("--batch-size", type=int, default=30, help="Rows to tag per OpenAI request")
    tag_parser.add_argument("--overwrite", action="store_true", help="Allow replacing an existing output file")

    feedback_parser = subparsers.add_parser("log-feedback", help="Append human evaluation data for future candidate generation")
    feedback_parser.add_argument("--query", required=True)
    feedback_parser.add_argument("--dish", required=True)
    feedback_parser.add_argument("--source-ingredient", required=True)
    feedback_parser.add_argument("--good", action="append", default=[], help="Good substitute. Can be repeated.")
    feedback_parser.add_argument("--bad", action="append", default=[], help="Bad substitute. Can be repeated.")
    feedback_parser.add_argument("--reason", default="")
    feedback_parser.add_argument("--cooking-notes", default="")
    feedback_parser.add_argument("--rating", type=float, default=0)

    evaluate_parser = subparsers.add_parser("evaluate", help="Evaluate saved recommendations against a JSONL gold set")
    evaluate_parser.add_argument("--gold", required=True, help="Gold JSONL with id, relevant, and forbidden fields")
    evaluate_parser.add_argument("--predictions", required=True, help="Prediction JSONL with matching id and candidates fields")
    evaluate_parser.add_argument("--top-k", type=int, default=3)
    evaluate_parser.add_argument("--retrieval-k", type=int, default=20)
    evaluate_parser.add_argument(
        "--profile", choices=("binary", "graded"), default="binary",
        help="Scoring profile; graded expects per-case judgments with grade 0, 1, or 2",
    )
    evaluate_parser.add_argument(
        "--output-dir", help="Optional new directory for manifest.json, cases.jsonl, and summary.json",
    )
    evaluate_parser.add_argument(
        "--trace", help="Optional matching inference trace JSONL for offline constraint-diagnostic metrics",
    )
    evaluate_parser.add_argument(
        "--run-manifest", help="Optional inference manifest; auto-detected beside --trace when available",
    )
    evaluate_parser.add_argument(
        "--gold-manifest", help="Graded gold review-status manifest; auto-detected beside --gold when available",
    )

    compare_parser = subparsers.add_parser(
        "compare-selection",
        help="Compare all four selection methods on the same fully judged cases",
    )
    compare_parser.add_argument("--gold", required=True, help="Graded gold JSONL")
    compare_parser.add_argument("--run-dir", required=True, help="Inference run directory containing manifest and four method outputs")
    compare_parser.add_argument("--top-k", type=int, default=3)
    compare_parser.add_argument("--retrieval-k", type=int, default=200)
    compare_parser.add_argument(
        "--output-dir", help="New comparison artifact directory (default: unique UTC directory)",
    )
    compare_parser.add_argument(
        "--gold-manifest", help="Gold review-status manifest; auto-detected beside --gold when available",
    )

    selection_parser = subparsers.add_parser(
        "selection-experiment",
        help="Run the controlled four-arm candidate-selection comparison",
    )
    selection_parser.add_argument(
        "--inputs", default="data/selection_benchmark_new10_v4.inputs.jsonl",
        help="JSONL inputs shared by all methods (must not contain gold labels)",
    )
    selection_parser.add_argument(
        "--output-dir",
        help="New directory for manifest, predictions, traces, and summary (default: unique UTC run directory)",
    )
    selection_parser.add_argument(
        "--modes", nargs="+", choices=SELECTION_MODES, default=list(SELECTION_MODES),
        help="Methods to run; default runs all four",
    )
    selection_parser.add_argument("--top-k", type=int, default=3)
    selection_parser.add_argument("--retrieval-k", type=int, default=SELECTION_RETRIEVAL_K)

    args = parser.parse_args()

    if args.command == "build-index":
        build_index_command()
        return

    if args.command == "recommend":
        recommend_command(args.query, args.json, args.top_k, args.save_run, args.output_dir, args.case_id)
        return

    if args.command == "tag-excel":
        tag_excel_command(args.input, args.output, args.sheet, args.limit, args.batch_size, args.overwrite)
        return

    if args.command == "log-feedback":
        log_feedback_command(args)
        return

    if args.command == "evaluate":
        evaluate_command(
            args.gold, args.predictions, args.top_k, args.retrieval_k, args.profile, args.output_dir, args.trace,
            args.run_manifest, args.gold_manifest,
        )
        return

    if args.command == "compare-selection":
        compare_selection_command(
            args.gold, args.run_dir, args.output_dir, args.top_k, args.retrieval_k, args.gold_manifest,
        )
        return

    if args.command == "selection-experiment":
        selection_experiment_command(
            args.inputs, args.output_dir, args.modes, args.top_k, args.retrieval_k,
        )
        return


if __name__ == "__main__":
    main()
