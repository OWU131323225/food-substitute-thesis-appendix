"""Dish-specific aroma evaluation, with explicit uncertainty and evidence."""
from __future__ import annotations

import re
import unicodedata
from typing import Any

import numpy as np

UNKNOWN = {'', '不明', 'unknown', '未評価', '未記載', 'n/a', 'null'}
# Conservative aliases for aroma families, not claims about cooking transformations.
FAMILIES = {
    '柑橘': ('柑橘', 'シトラス', 'レモン', 'ライム', 'ゆず', '柚子'),
    '魚': ('魚', 'フィッシュ'),
    '燻製': ('燻', 'スモーク', 'くん製', 'くんせい'),
    '乳': ('乳', 'ミルク', 'ミルキー'),
    '豆': ('豆',),
    '青葉': ('青葉', '青い香り', '青菜', '草', '青臭'),
    '焙煎': ('焙煎', 'ロースト', '香ばし', '焼き香', '焼成香'),
    '発酵': ('発酵',),
    '果実': ('果実', 'フルーティ', 'フルーツ'),
    'ナッツ': ('ナッツ',),
    'きのこ': ('きのこ', 'キノコ'),
    'スパイス': ('スパイス', '香辛料'),
    '甘い': ('甘い香', '甘い芳香'),
}
NEGATION = re.compile(r'ない|なく|無し|なし|無い|抑え|控え|少な|弱|ほぼ|穏やか|not\b|without\b', re.I)


def aroma_tags(value: Any) -> list[str]:
    values = value if isinstance(value, list) else re.split(r'[、,，;；|]', str(value or ''))
    return [str(v).strip() for v in values if str(v).strip().lower() not in UNKNOWN]


def _normalized(text: str) -> str:
    return unicodedata.normalize('NFKC', text).strip().lower()


def _families(text: str) -> set[str]:
    return {key for key, aliases in FAMILIES.items() if any(alias in text for alias in aliases)}


def tag_match(feature: str, tags: list[str]) -> tuple[float | None, str]:
    """Never treat negation/weakness or an unrecognized tag as proof of absence."""
    feature = _normalized(feature)
    if not feature or NEGATION.search(feature):
        return None, '要求の否定・強さの解釈を確認してください'
    family = _families(feature)
    known_other = False
    uncertain = False
    for raw in tags:
        tag = _normalized(raw)
        if tag in {'無臭', '香りなし'}:
            known_other = True
            continue
        if NEGATION.search(tag):
            uncertain = True
            continue
        if feature == tag or (family and family & _families(tag)):
            return 1.0, f'香りタグ「{raw}」に一致'
        if _families(tag):
            known_other = True
        else:
            uncertain = True
    if known_other and not uncertain and family:
        return 0.0, '記載された香りタグ上は一致なし（不存在の保証ではありません）'
    return None, '香りタグだけでは判定できません'


def semantic_aroma_scores(client: Any, requirements: dict, records: list[dict], embeddings: dict) -> dict[str, list[float | None]]:
    """Embed positive requests only. Avoidance is never decided by embeddings."""
    matrix = embeddings.get('aroma')
    desired = list(dict.fromkeys(item['feature'] for item in requirements.get('desired', [])
                                if not NEGATION.search(item['feature'])))
    if matrix is None or not desired:
        return {}
    vectors = client.embed_texts(desired, label='aroma_requirements')
    if vectors.shape[1] != matrix.shape[1]:
        return {}
    output = {}
    for feature, vector in zip(desired, vectors):
        values = []
        for record, candidate in zip(records, matrix):
            tags = aroma_tags(record.get('aroma'))
            norm = np.linalg.norm(vector) * np.linalg.norm(candidate)
            if (not tags or any(NEGATION.search(t) for t in tags) or norm <= 1e-12
                    or not np.isfinite(vector).all() or not np.isfinite(candidate).all()):
                values.append(None)
            else:
                values.append(float(np.clip(np.dot(vector, candidate) / norm, 0, 1)))
        output[feature] = values
    return output


def evaluate_aroma(requirements: dict | None, tags: list[str], source_tags: list[str],
                   source_similarity: float | None, semantic: dict[str, float | None] | None = None) -> dict:
    # Older saved analyses retain stage-one behavior.
    if requirements is None:
        return dict(score=source_similarity, status='evaluated' if source_similarity is not None else 'unevaluated',
                    basis='source_similarity', details=[], reasons=['旧形式の分析: 元食材との香り類似度'])
    details = []
    desired_scores = []
    avoid_scores = []
    preserve_scores = []
    for kind, target in [('desired', desired_scores), ('avoid', avoid_scores)]:
        for item in requirements.get(kind, []):
            feature = item['feature']
            value, reason = tag_match(feature, tags) if tags else (None, '候補の香りデータがありません')
            # Only supplement unresolved positive matches, never override tag evidence.
            if value is None and kind == 'desired' and tags and not any(NEGATION.search(t) for t in tags):
                value = (semantic or {}).get(feature)
                if value is not None:
                    reason = '香り専用埋め込みによる類似度（補助評価）'
            details.append(dict(kind=kind, feature=feature, match=value, reason=reason,
                                origin=item.get('origin', 'unknown'), evidence=item.get('evidence', '')))
            if value is not None:
                target.append(value)
    if requirements.get('preserve_source') == 'yes':
        value = source_similarity if tags and source_tags and not any(NEGATION.search(t) for t in tags + source_tags) else None
        reason = '元食材との香り専用類似度'
        if value is None and source_tags and tags:
            matches = [tag_match(t, tags)[0] for t in source_tags]
            available = [v for v in matches if v is not None]
            value = sum(available) / len(available) if available else None
            reason = '元食材の香りタグとの比較'
            if len(available) < len(matches):
                details.append(dict(kind='preserve_source', feature='元食材の未解釈タグ', match=None,
                                    reason='一部の元食材タグを比較できません'))
        details.append(dict(kind='preserve_source', feature='元食材の香り', match=value, reason=reason))
        if value is not None:
            preserve_scores.append(value)
    positives = ([] if not desired_scores else [sum(desired_scores) / len(desired_scores)]) + preserve_scores
    if positives:
        score = sum(positives) / len(positives)
    elif avoid_scores:
        score = 1.0
    else:
        score = None
    if score is not None and avoid_scores:
        score *= 1.0 - max(avoid_scores)
    unknown = any(d['match'] is None for d in details)
    reasons = [f"{'回避対象' if d['kind'] == 'avoid' else '香り要求'}「{d['feature']}」: {d['reason']}"
               for d in details]
    if not details:
        reasons.append('香りの要求・維持指定がないため未評価')
    return dict(score=score, status='unevaluated' if score is None else ('partial' if unknown else 'evaluated'),
                basis='dish_requirements', details=details, reasons=reasons)
