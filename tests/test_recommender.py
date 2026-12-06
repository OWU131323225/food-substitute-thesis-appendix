from __future__ import annotations

import unittest

from food_substitute.models import AdvancedCandidateScore
from food_substitute.recommender import _normalize_final_candidates, _normalize_reranked_candidates


def retrieved_candidate(row_id: int = 7, name: str = "厚揚げ") -> AdvancedCandidateScore:
    return AdvancedCandidateScore(
        row_id=row_id,
        name=name,
        total_score=0.8,
        scores={},
        routes=["vector"],
        matched_features=[],
        risks=[],
        required_adjustments=[],
        record={"row_id": row_id, "name": name},
        functional_profile={},
    )


class RecommenderGroundingTests(unittest.TestCase):
    def test_final_candidate_is_forced_to_retrieved_single_food(self) -> None:
        generated = [{
            "candidate_id": 7,
            "candidate_type": "single",
            "ingredient_name": "辞書外食材",
            "components": [
                {"name": "辞書外食材", "role": "主材", "amount_hint": "適量"},
                {"name": "別の食材", "role": "補助", "amount_hint": "適量"},
            ],
            "what_to_compensate": [],
        }]

        result = _normalize_final_candidates(generated, [retrieved_candidate()], top_k=3)

        self.assertEqual(result[0]["ingredient_name"], "厚揚げ")
        self.assertEqual(result[0]["candidate_type"], "single")
        self.assertEqual([item["name"] for item in result[0]["components"]], ["厚揚げ"])

    def test_unretrieved_candidate_id_is_removed(self) -> None:
        result = _normalize_final_candidates(
            [{"candidate_id": 999, "ingredient_name": "辞書外食材", "components": []}],
            [retrieved_candidate()],
            top_k=3,
        )
        self.assertEqual(result, [])

    def test_reranker_cannot_rename_or_combine_candidate(self) -> None:
        generated = {
            "ranked_candidates": [{
                "candidate_id": 7,
                "candidate_type": "single",
                "name": "辞書外食材 + 別の食材",
                "components": [],
            }],
            "rejected_candidates": [],
        }

        result = _normalize_reranked_candidates(generated, [retrieved_candidate()])

        candidate = result["ranked_candidates"][0]
        self.assertEqual(candidate["name"], "厚揚げ")
        self.assertEqual([item["name"] for item in candidate["components"]], ["厚揚げ"])


if __name__ == "__main__":
    unittest.main()
