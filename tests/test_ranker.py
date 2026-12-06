from __future__ import annotations

import unittest
import numpy as np

from food_substitute.ranker import resolve_source_record


class SourceResolutionTests(unittest.TestCase):
    def resolve(self, query, names):
        records = [{"row_id": i, "name": name} for i, name in enumerate(names)]
        return resolve_source_record(query, records, np.ones((len(records), 2)), np.ones(2))["name"]

    def test_common_names_do_not_select_compound_foods(self):
        cases = [
            ("卵", ["あひる卵 ピータン", "鶏卵 卵黄 生", "鶏卵 全卵 生"], "鶏卵 全卵 生"),
            ("バター", ["らっかせい バターピーナッツ", "らっかせい ピーナッツバター", "（バター類） 無発酵バター 有塩バター"], "（バター類） 無発酵バター 有塩バター"),
            ("豆腐", ["ごま豆腐", "だいず ［豆腐・油揚げ類］ 木綿豆腐"], "だいず ［豆腐・油揚げ類］ 木綿豆腐"),
            ("牛乳", ["＜牛乳及び乳製品＞ 生乳 ジャージー種", "＜牛乳及び乳製品＞ （液状乳類） 普通牛乳"], "＜牛乳及び乳製品＞ （液状乳類） 普通牛乳"),
        ]
        for query, names, expected in cases:
            with self.subTest(query=query):
                self.assertEqual(self.resolve(query, names), expected)
                self.assertEqual(self.resolve(query, names[::-1]), expected)

    def test_alias_and_explicit_state(self):
        names = ["だいず ［豆腐・油揚げ類］ 生揚げ", "鶏卵 全卵 生", "鶏卵 全卵 ゆで"]
        self.assertEqual(self.resolve("厚揚げ", names), names[0])
        self.assertEqual(self.resolve("鶏卵 全卵 ゆで", names), names[2])

    def test_minced_meat_uses_actual_mince(self):
        names = ["＜畜肉類＞ ぶた ［大型種肉］ かた 生", "＜畜肉類＞ うし ［ひき肉］ 生", "＜畜肉類＞ ぶた ［ひき肉］ 生"]
        self.assertEqual(self.resolve("ひき肉", names), names[2])
        self.assertEqual(self.resolve("牛ひき肉", names), names[1])

    def test_ambiguous_or_unknown_input_does_not_guess(self):
        for query, names in [("", ["食品"]), ("存在しない食品", ["食品"]), ("バター", ["バターピーナッツ"]), ("エリンギ", ["エリンギ 生", "エリンギ ゆで"]), ("卵", [])]:
            with self.subTest(query=query):
                with self.assertRaises(ValueError):
                    self.resolve(query, names)


if __name__ == "__main__":
    unittest.main()
