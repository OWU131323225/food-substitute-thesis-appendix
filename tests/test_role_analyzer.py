from __future__ import annotations

import unittest

from food_substitute.role_analyzer import build_requirement_query


class RequirementQueryTests(unittest.TestCase):
    def test_query_contains_dish_requirements(self) -> None:
        query = build_requirement_query({
            "dish": "麻婆豆腐",
            "role_in_dish": {
                "primary": ["主材"], "must_preserve": ["粒状感"],
                "texture_requirement": ["弾力"], "flavor_requirement": ["旨味"],
                "cooking_method": ["炒める"],
            },
            "substitution_requirements": {"required_tags": ["ソース吸収"], "required_capabilities": ["刻める"], "preferred_tags": []},
            "user_constraints": {"diet": ["植物性"]},
        })
        self.assertIn("麻婆豆腐", query)
        self.assertIn("粒状感", query)
        self.assertIn("刻める", query)


if __name__ == "__main__":
    unittest.main()
