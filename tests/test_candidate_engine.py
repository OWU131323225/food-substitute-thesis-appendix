from __future__ import annotations

import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from food_substitute.allergy_knowledge import allergy_candidate_indexes, allergy_substitution_hints, canonical_allergen
from food_substitute.candidate_engine import _bool_score, _level_score, _tag_route_score, evaluate_constraints, generate_candidates
from food_substitute.general_knowledge import general_candidate_indexes, general_substitution_hints
from food_substitute.vegan_knowledge import vegan_candidate_indexes, vegan_substitution_hints


def role_analysis() -> dict:
    return {
        "substitution_intent": {"intent": "avoid_animal", "same_category_policy": "exclude"},
        "user_constraints": {"diet": ["ヴィーガン"], "avoid_allergens": ["卵"]},
        "role_in_dish": {"cooking_method": ["炒める"]},
        "substitution_requirements": {"required_tags": [], "preferred_tags": [], "required_capabilities": [], "avoid_features": []},
    }


class CandidateEngineTests(unittest.TestCase):
    def test_prepared_dishes_are_excluded_across_retrieval_routes(self) -> None:
        records = [
            {"row_id": i, "name": name, "raw": {"column_1": group}, "role": "主材"}
            for i, (name, group) in enumerate([
                ("豚肉", "11"), ("豆腐ハンバーグ", "18"), ("厚揚げ", "04"),
            ])
        ]
        embeddings = {key: np.ones((3, 2)) for key in
                      ("texture", "taste", "role", "components", "aroma", "profile")}
        analysis = role_analysis()
        analysis.update(dish="炒め物", source_ingredient="豚肉")
        analysis["substitution_intent"] = {"intent": "unspecified"}
        analysis["user_constraints"] = {"diet": [], "avoid_allergens": []}
        analysis["substitution_requirements"]["required_tags"] = ["主材"]
        with TemporaryDirectory() as directory:
            log = Path(directory) / "feedback.jsonl"
            log.write_text(json.dumps({
                "dish": "炒め物", "source_ingredient": "豚肉", "human_rating": 5,
                "good_substitutes": ["豆腐ハンバーグ", "厚揚げ"],
            }, ensure_ascii=False), encoding="utf-8")
            candidates, rejected = generate_candidates(
                records[0], records, embeddings, {}, analysis, log,
                requirement_embedding=np.ones(2),
            )
        self.assertEqual([candidate.row_id for candidate in candidates], [2])
        self.assertTrue({"vector", "requirement_vector", "tag", "過去成功事例"}
                        <= set(candidates[0].routes))
        self.assertTrue(any(item["name"] == "豆腐ハンバーグ"
                            and "prepared_dish" in item["codes"] for item in rejected))
        self.assertEqual(len(records), 3)
        self.assertEqual(records[1]["raw"]["column_1"], "18")

    def test_allergen_is_a_hard_violation_by_itself(self) -> None:
        profile = {"vegan": "true", "allergens": ["卵"], "heat_tolerance": "高"}
        violations = evaluate_constraints({"name": "卵加工品"}, profile, role_analysis())
        self.assertTrue(any(item.severity == "hard" and item.code == "diet_or_allergen" for item in violations))

    def test_empty_tag_requirements_do_not_match_every_record(self) -> None:
        score, _ = _tag_route_score({}, role_analysis(), {"role": "", "texture": "", "taste": ""})
        self.assertEqual(score, 0.0)

    def test_unknown_values_are_penalized(self) -> None:
        self.assertLess(_bool_score("unknown"), 0.5)
        self.assertLess(_level_score("不明"), 0.5)

    def test_allergen_aliases_are_canonicalized(self) -> None:
        self.assertEqual(canonical_allergen("牛乳アレルギー"), "乳")
        profile = {"vegan": "unknown", "allergens": ["乳成分"], "heat_tolerance": "高"}
        analysis = role_analysis()
        analysis["user_constraints"]["avoid_allergens"] = ["牛乳"]
        violations = evaluate_constraints({"name": "乳入り食品"}, profile, analysis)
        self.assertTrue(any(item.code == "diet_or_allergen" for item in violations))

    def test_external_allergy_route_requires_an_avoided_allergen(self) -> None:
        knowledge = [{"allergen": "卵", "use_case": "つなぎ", "substitutes": ["米粉"], "required_checks": ["原材料表示"], "confidence": 0.9}]
        records = [{"name": "こめ 米粉"}, {"name": "鶏卵"}]
        analysis = role_analysis()
        analysis["user_constraints"]["avoid_allergens"] = []
        routes, _ = allergy_candidate_indexes(knowledge, analysis, records)
        self.assertEqual(routes, {})

        analysis["user_constraints"]["avoid_allergens"] = ["鶏卵"]
        routes, checks = allergy_candidate_indexes(knowledge, analysis, records)
        self.assertEqual(routes[0], "allergy_source:卵:つなぎ")
        self.assertIn("原材料表示", checks[0])
        hints = allergy_substitution_hints(knowledge, analysis)
        self.assertEqual(hints[0]["knowledge_type"], "allergy")

    def test_external_route_avoids_compound_food_substring_matches(self) -> None:
        knowledge = [{"allergen": "小麦", "use_case": "ルウ・とろみ", "substitutes": ["米粉"], "required_checks": [], "confidence": 0.9}]
        records = [
            {"name": "こめ 米粉", "raw": {"column_1": "01"}},
            {"name": "こめ 米粉めん", "raw": {"column_1": "01"}},
            {"name": "料理 米粉", "raw": {"column_1": "18"}},
        ]
        analysis = role_analysis()
        analysis["source_ingredient"] = "小麦粉ルウ"
        analysis["role_in_dish"]["primary"] = ["とろみ"]
        analysis["user_constraints"]["avoid_allergens"] = ["小麦"]
        routes, _ = allergy_candidate_indexes(knowledge, analysis, records)
        self.assertIn(0, routes)
        self.assertNotIn(1, routes)
        self.assertNotIn(2, routes)

    def test_vegan_route_requires_diet_or_animal_avoidance_and_source_match(self) -> None:
        knowledge = [{
            "source_id": "test", "source_ingredient_group": "肉", "use_case": "主材",
            "substitutes": ["テンペ"], "instructions": "焼いて使う", "required_checks": ["大豆アレルゲン"],
        }]
        records = [{"name": "テンペ", "raw": {"column_1": "04"}}]
        analysis = role_analysis()
        analysis["source_ingredient"] = "豚肉"
        analysis["substitution_intent"] = {"intent": "unspecified", "same_category_policy": "allow"}
        analysis["user_constraints"]["diet"] = []
        routes, _ = vegan_candidate_indexes(knowledge, analysis, records)
        self.assertEqual(routes, {})

        analysis["user_constraints"]["diet"] = ["ヴィーガン"]
        routes, notes = vegan_candidate_indexes(knowledge, analysis, records)
        self.assertTrue(routes[0].startswith("vegan_source:test:"))
        self.assertIn("焼いて使う", notes[0])
        self.assertIn("大豆アレルゲン", notes[0])
        hints = vegan_substitution_hints(knowledge, analysis)
        self.assertEqual(hints[0]["knowledge_type"], "vegan")

        analysis["source_ingredient"] = "牛乳"
        routes, _ = vegan_candidate_indexes(knowledge, analysis, records)
        self.assertEqual(routes, {})

    def test_general_route_respects_plant_based_suitability(self) -> None:
        knowledge = [
            {"source_id": "test", "source_ingredient_group": "肉", "use_case": "加工肉", "substitutes": ["魚肉ソーセージ"], "suitability": ["general"], "required_checks": []},
            {"source_id": "test", "source_ingredient_group": "肉", "use_case": "主材", "substitutes": ["大豆ミート"], "suitability": ["general", "plant_based_possible"], "required_checks": []},
        ]
        records = [{"name": "魚肉ソーセージ"}, {"name": "大豆ミート"}]
        analysis = role_analysis()
        analysis["source_ingredient"] = "豚肉"
        analysis["substitution_intent"] = {"intent": "unspecified"}
        analysis["user_constraints"]["diet"] = []
        routes, _ = general_candidate_indexes(knowledge, analysis, records)
        self.assertEqual(set(routes), {0, 1})

        analysis["user_constraints"]["diet"] = ["ヴィーガン"]
        routes, _ = general_candidate_indexes(knowledge, analysis, records)
        self.assertEqual(set(routes), {1})
        hints = general_substitution_hints(knowledge, analysis)
        self.assertEqual(hints[0]["substitutes"], ["大豆ミート"])


if __name__ == "__main__":
    unittest.main()
