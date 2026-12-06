from __future__ import annotations

import math
import re
import unicodedata

import numpy as np

from .models import CandidateScore
from .food_names import food_identity, SOURCE_DEFAULTS


WEIGHTS = {
    "texture": 0.45,
    "taste": 0.25,
    "role": 0.20,
    "components": 0.07,
    "aroma": 0.03,
}


def cosine_similarity_matrix(query_vector: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    query_norm = np.linalg.norm(query_vector)
    matrix_norm = np.linalg.norm(matrix, axis=1)
    safe_denominator = np.maximum(matrix_norm * max(query_norm, 1e-12), 1e-12)
    return (matrix @ query_vector) / safe_denominator


def aroma_similarity_scores(source_idx: int, records: list[dict], embeddings: dict[str, np.ndarray]) -> list[float | None]:
    """Compare only documented aroma data; missing/invalid data stays unevaluated."""
    matrix = embeddings.get("aroma")
    unknown = {"", "不明", "unknown", "未評価", "未記載", "n/a", "null"}
    def valid(index: int) -> bool:
        text = str(records[index].get("aroma") or "").strip().lower()
        return (text not in unknown and matrix is not None
                and np.isfinite(matrix[index]).all() and np.linalg.norm(matrix[index]) > 1e-12)
    if not valid(source_idx):
        return [None] * len(records)
    similarities = cosine_similarity_matrix(matrix[source_idx], matrix)
    return [float(np.clip(similarities[i], 0.0, 1.0)) if valid(i) else None
            for i in range(len(records))]


def normalize_name(name: str) -> str:
    return "".join(name.split()).lower()


def resolve_source_record(source_ingredient: str, records: list[dict], profile_embeddings: np.ndarray, client_query_embedding: np.ndarray) -> dict:
    if not source_ingredient.strip() or not records:
        raise ValueError("元食材名と食品辞書が必要です")
    target = food_identity(source_ingredient)

    def unique(matches: list[dict]) -> dict:
        if len(matches) != 1:
            raise ValueError(f"元食材「{source_ingredient}」を一意に特定できません。種類・加工状態を指定してください")
        return matches[0]

    exact = [record for record in records if normalize_name(record["name"]) == normalize_name(source_ingredient)]
    if exact:
        return unique(exact)
    identities = [food_identity(record["name"]) for record in records]
    equivalent = [record for record, identity in zip(records, identities) if identity == target]
    if equivalent:
        return unique(equivalent)
    for representative in SOURCE_DEFAULTS.get(target, ()):
        matches = [record for record, identity in zip(records, identities) if identity == food_identity(representative)]
        if matches:
            return unique(matches)

    # Match complete tokens, never compound substrings (バター != バターピーナッツ).
    matches = []
    for record in records:
        tokens = re.split(r"[\s\[\]()<>（）［］＜＞]+", unicodedata.normalize("NFKC", record["name"]))
        if target in {food_identity(token) for token in tokens if token}:
            matches.append(record)
    if matches:
        return unique(matches)
    # Embedding proximity alone is not evidence of food identity. Keep the
    # embedding arguments for call compatibility, but fail rather than guess.
    raise ValueError(f"元食材「{source_ingredient}」に対応する辞書項目がありません。別名または正式名称を指定してください")


def rerank_candidates(
    source_record: dict,
    records: list[dict],
    embeddings: dict[str, np.ndarray],
    top_n: int = 10,
) -> list[CandidateScore]:
    source_idx = int(source_record["row_id"])

    texture_scores = cosine_similarity_matrix(embeddings["texture"][source_idx], embeddings["texture"])
    taste_scores = cosine_similarity_matrix(embeddings["taste"][source_idx], embeddings["taste"])
    role_scores = cosine_similarity_matrix(embeddings["role"][source_idx], embeddings["role"])
    components_scores = cosine_similarity_matrix(embeddings["components"][source_idx], embeddings["components"])
    aroma_scores = aroma_similarity_scores(source_idx, records, embeddings)

    candidates: list[CandidateScore] = []
    source_name_norm = normalize_name(source_record["name"])

    for idx, record in enumerate(records):
        if idx == source_idx:
            continue
        if normalize_name(record["name"]) == source_name_norm:
            continue

        total = (
            WEIGHTS["texture"] * texture_scores[idx]
            + WEIGHTS["taste"] * taste_scores[idx]
            + WEIGHTS["role"] * role_scores[idx]
            + WEIGHTS["components"] * components_scores[idx]
            + WEIGHTS["aroma"] * (aroma_scores[idx] or 0.0)
        )

        if aroma_scores[idx] is None:
            total /= sum(WEIGHTS.values()) - WEIGHTS["aroma"]

        if math.isnan(total):
            continue

        candidates.append(
            CandidateScore(
                row_id=int(record["row_id"]),
                name=record["name"],
                total_score=float(total),
                texture_score=float(texture_scores[idx]),
                taste_score=float(taste_scores[idx]),
                role_score=float(role_scores[idx]),
                components_score=float(components_scores[idx]),
                aroma_score=aroma_scores[idx],
            )
        )

    candidates.sort(key=lambda item: item.total_score, reverse=True)
    return candidates[:top_n]
