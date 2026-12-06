from __future__ import annotations

import unittest
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from food_substitute.evaluation import evaluate_case, evaluate_files


class EvaluationTests(unittest.TestCase):
    def test_metrics_include_retrieval_ranking_and_constraints(self) -> None:
        case = {"relevant": ["厚揚げ", "大豆ミート"], "forbidden": ["豚肩肉"]}
        prediction = {
            "retrieved_candidates": ["厚揚げ", "大豆ミート", "豚肩肉"],
            "candidates": [{"ingredient_name": "厚揚げ"}, {"ingredient_name": "豚肩肉"}],
        }
        metrics = evaluate_case(case, prediction, k=2, retrieval_k=3)
        self.assertEqual(metrics["recall@3"], 1.0)
        self.assertEqual(metrics["precision@2"], 0.5)
        self.assertEqual(metrics["constraint_violation_rate"], 0.5)

    def test_duplicates_keep_slots_without_extra_credit(self):
        metrics = evaluate_case({"relevant": ["厚揚げ", "高野豆腐"]}, {"candidates": ["厚揚げ", "生揚げ", "高野豆腐"]})
        self.assertAlmostEqual(metrics["ndcg@3"], 1.5 / (1 + 1 / math.log2(3)))
        self.assertAlmostEqual(metrics["precision@3"], 2 / 3)
        repeated = evaluate_case({"relevant": ["厚揚げ"]}, {"candidates": ["厚揚げ"] * 3})
        self.assertEqual(repeated["ndcg@3"], 1.0)

    def test_forbidden_duplicates_count_each_slot(self):
        metrics = evaluate_case({"forbidden": ["厚揚げ"]}, {"candidates": ["厚揚げ", "生揚げ", "卵"]})
        self.assertAlmostEqual(metrics["constraint_violation_rate"], 2 / 3)

    def test_aliases_preserve_cooking_states(self):
        case = {"relevant": ["厚揚げ", "高野豆腐 乾"]}
        prediction = {"candidates": ["だいず ［豆腐・油揚げ類］ 生揚げ", "だいず ［豆腐・油揚げ類］ 凍り豆腐 水煮"]}
        self.assertEqual(evaluate_case(case, prediction, k=2)["precision@2"], 0.5)
        case["aliases"] = {"高野豆腐 乾": ["凍り豆腐 水煮"]}
        self.assertEqual(evaluate_case(case, prediction, k=2)["precision@2"], 1.0)

    def test_shared_ids_and_case_local_soy_alias(self):
        case = {"relevant": [{"canonical_id": "food-1", "name": "別名"}]}
        pred = {"candidates": [{"canonical_id": "food-1", "ingredient_name": "表示名"}]}
        self.assertEqual(evaluate_case(case, pred, k=1)["precision@1"], 1.0)
        case = {"relevant": ["大豆ミート"], "aliases": {"大豆ミート": ["粒状大豆たんぱく"]}}
        pred = {"candidates": ["だいず ［その他］ 大豆たんぱく 粒状大豆たんぱく"]}
        self.assertEqual(evaluate_case(case, pred, k=1)["precision@1"], 1.0)

    def evaluate_rows(self, gold, predictions):
        with TemporaryDirectory() as directory:
            paths = [Path(directory) / name for name in ["gold", "predictions"]]
            for path, rows in zip(paths, [gold, predictions]):
                path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
            return evaluate_files(*paths, k=1)

    def test_missing_predictions_are_zero_in_full_dataset_average(self):
        result = self.evaluate_rows([{"id": "a", "relevant": ["卵"]}, {"id": "b", "relevant": ["卵"]}], [{"id": "a", "candidates": ["卵"], "retrieved_candidates": ["卵"]}])
        self.assertEqual(result["metrics"]["precision@1"], 0.5)
        self.assertEqual(result["metrics"]["ndcg@1"], 0.5)
        self.assertEqual(result["metrics"]["recall@20"], 0.5)
        self.assertEqual(result["prediction_coverage"], 0.5)
        self.assertEqual(result["missing"], 1)

    def test_missing_retrieval_is_not_final_answer_recall(self):
        self.assertIsNone(evaluate_case({"relevant": ["卵"]}, {"candidates": ["卵"]})["recall@20"])
        result = self.evaluate_rows([{"id": "a", "relevant": ["卵"]}], [{"id": "a", "candidates": ["卵"]}])
        self.assertIsNone(result["metrics"]["recall@20"])
        self.assertEqual(result["retrieval_scored"], 0)

    def test_invalid_evaluation_inputs_are_rejected(self):
        for gold, predictions in [([{"id": "a"}, {"id": "a"}], []), ([{}], []), ([{"id": "a"}], [{"id": "a"}, {"id": "a"}]), ([{"id": "a"}], [{"id": "b"}])]:
            with self.assertRaises(ValueError):
                self.evaluate_rows(gold, predictions)
        for k, retrieval_k in [(0, 20), (3, -1)]:
            with self.assertRaises(ValueError):
                evaluate_case({}, {}, k=k, retrieval_k=retrieval_k)
        with self.assertRaises(ValueError):
            evaluate_case({"relevant": ["厚揚げ"], "forbidden": ["生揚げ"]}, {})


if __name__ == "__main__":
    unittest.main()
