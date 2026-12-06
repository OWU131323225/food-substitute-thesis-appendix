from __future__ import annotations

import unittest
from unittest.mock import Mock
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from food_substitute.role_analyzer import analyze_role, infer_substitution_intent
from food_substitute.dietary_constraints import normalize_constraints
from food_substitute.candidate_engine import evaluate_constraints, hard_filter, generate_candidates
from food_substitute.general_knowledge import _plant_based_requested
from food_substitute.vegan_knowledge import _vegan_requested


def analysis(query, **constraints):
    normalized = normalize_constraints(query, constraints)
    return {
        "dish": "煮物", "source_ingredient": "豚肉",
        "user_constraints": normalized,
        "substitution_intent": infer_substitution_intent(query, "豚肉", constraints=normalized),
        "role_in_dish": {"cooking_method": ["煮る"]},
        "substitution_requirements": {"avoid_features": []},
        "scoring_weights": {"risk": 1.0},
    }


class DietaryConstraintTests(unittest.TestCase):
    def test_negated_diets_do_not_enable_restrictions_or_external_routes(self):
        for query in ["ヴィーガンではありません。肉の代わりは？", "ビーガンじゃない", "ベジタリアンではない", "植物性でなくてもよい", "not vegan"]:
            with self.subTest(query=query):
                result = analysis(query, diet=["ヴィーガン"])
                self.assertEqual(result["user_constraints"]["diet"], [])
                self.assertEqual(result["substitution_intent"]["intent"], "unspecified")
                self.assertFalse(_vegan_requested(result))
                self.assertFalse(_plant_based_requested(result))
                self.assertEqual(hard_filter({"name": "鶏卵"}, {"vegan": "false"}, result), [])

    def test_model_cannot_restore_negated_diet(self):
        query = "ヴィーガンではありません"
        client = Mock()
        client.structured_json.return_value = {
            "user_constraints": {"diet": ["ヴィーガン"], "avoid_allergens": [], "category_rules": [{"category": "animal", "action": "avoid", "evidence": "ヴィーガン"}]},
            "substitution_intent": {"intent": "avoid_animal"},
            "scoring_weights": {"risk": 1.0},
        }
        result = analyze_role(client, query, "料理", "肉")
        self.assertEqual(result["substitution_intent"]["intent"], "unspecified")
        self.assertEqual(result["user_constraints"]["category_rules"], [])

    def test_meat_avoidance_keeps_egg_dairy_and_fish(self):
        result = analysis("肉以外で、卵でもいいので代用品を教えて")
        self.assertEqual(result["substitution_intent"]["intent"], "avoid_meat")
        for name, group in [("鶏卵", "12"), ("牛乳", "13"), ("さば", "10")]:
            self.assertFalse(hard_filter({"name": name, "raw": {"column_1": group}}, {"vegan": "false"}, result))
        self.assertTrue(hard_filter({"name": "豚肉", "raw": {"column_1": "11"}}, {"vegan": "false"}, result))

    def test_vegetarian_keeps_eggs_and_milk_but_rejects_meat_and_fish(self):
        result = analysis("ベジタリアン向け")
        for group, rejected in [("12", False), ("13", False), ("11", True), ("10", True)]:
            with self.subTest(group=group):
                self.assertEqual(bool(hard_filter({"name": "食品", "raw": {"column_1": group}}, {"vegan": "false"}, result)), rejected)

    def test_vegan_exception_does_not_override_allergy_or_other_bans(self):
        result = analysis("ヴィーガンですが卵は可", avoid_allergens=[])
        self.assertFalse(hard_filter({"name": "鶏卵"}, {"vegan": "false", "allergens": ["卵"]}, result))
        self.assertTrue(hard_filter({"name": "豚肉"}, {"vegan": "false"}, result))
        self.assertTrue(hard_filter({"name": "牛乳"}, {"vegan": "false"}, result))
        self.assertFalse(_plant_based_requested(result))
        result["user_constraints"]["avoid_allergens"] = ["卵"]
        self.assertTrue(hard_filter({"name": "鶏卵"}, {"vegan": "false", "allergens": ["卵"]}, result))

    def test_explicit_egg_ban_rejects_mixed_food_with_egg_tag(self):
        result = analysis("卵を使わない代用品")
        self.assertTrue(hard_filter({"name": "加工品"}, {"vegan": "false", "allergens": ["卵"]}, result))

    def test_egg_permission_does_not_allow_meat_in_mixed_food(self):
        result = analysis("ヴィーガンですが卵は可")
        self.assertTrue(hard_filter({"name": "卵料理", "raw": {"column_1": "12"}}, {"vegan": "false", "allergens": ["卵", "鶏肉"]}, result))

    def test_unknown_composition_is_flagged_not_certified(self):
        result = analysis("ベジタリアン向け")
        violations = evaluate_constraints({"name": "加工品"}, {"vegan": "false"}, result)
        self.assertTrue(any(v.code == "diet_unverified" and v.severity == "soft" for v in violations))

    def test_negation_does_not_erase_independent_meat_ban(self):
        self.assertEqual(analysis("ヴィーガンではないが、肉を使わない")['substitution_intent']['intent'], 'avoid_meat')
        self.assertEqual(analysis("肉なしではない。肉でもいい")['substitution_intent']['intent'], 'same_category_allowed')

    def test_unstated_model_intent_never_becomes_hard_ban(self):
        result = infer_substitution_intent("代用品は？", "肉", {"intent": "avoid_animal"})
        self.assertEqual(result["intent"], "unspecified")
        result = normalize_constraints("代用品は？", {"category_rules": [{"category": "animal", "action": "avoid", "evidence": "動物性なし"}]})
        self.assertEqual(result["category_rules"], [])

    def test_cooking_warnings_retain_candidate_with_adjustment_and_penalty(self):
        result = analysis("肉の代わりは？")
        records = [{"row_id": 0, "name": "豚肉"}, {"row_id": 1, "name": "候補"}]
        embeddings = {key: np.ones((2, 2)) for key in ["texture", "taste", "role", "components", "aroma", "profile"]}
        with TemporaryDirectory() as directory:
            def generate(simmer):
                return generate_candidates(records[0], records, embeddings, {"候補": {"vegan": "true", "can_be_simmered": simmer}}, result, Path(directory) / "feedback")
            candidates, rejected = generate("false")
            good, _ = generate("true")
        self.assertEqual(len(candidates), 1)
        self.assertEqual(rejected, [])
        self.assertTrue(any("投入タイミング" in note for note in candidates[0].required_adjustments))
        self.assertLess(candidates[0].total_score, good[0].total_score)

    def test_all_cooking_flags_are_soft_and_allergy_still_hard(self):
        result = analysis("代用品は？", avoid_allergens=["卵"])
        for method, profile in [("煮る", {"can_be_simmered": "false"}), ("揚げる", {"can_be_fried": "false"}), ("炒める", {"heat_tolerance": "低"})]:
            result["role_in_dish"]["cooking_method"] = [method]
            profile.update({"vegan": "true", "allergens": ["卵"]})
            violations = evaluate_constraints({"name": "候補"}, profile, result)
            self.assertTrue(any(v.code == "cooking_incompatible" and v.severity == "soft" for v in violations))
            self.assertTrue(any(v.code == "diet_or_allergen" and v.severity == "hard" for v in violations))


if __name__ == "__main__":
    unittest.main()
