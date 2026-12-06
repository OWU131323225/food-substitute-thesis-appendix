"""Shared, conservative food-name identities; cooking states remain significant."""
from __future__ import annotations

import re
import unicodedata


def food_identity(name: str) -> str:
    text = unicodedata.normalize("NFKC", name).strip().lower()
    text = re.sub(r"<[^<>]*>", " ", text)
    # Remove taxonomy labels, not ingredient/state labels such as [小麦粉].
    text = re.sub(r"[<＜(（\[［][^<>＜＞()（）\[\]［］]*類[>＞)）\]］]", " ", text)
    text = re.sub(r"^だいず\s+", "", text)
    text = re.sub(r"[\[［]その他[\]］]", " ", text)
    text = "".join(text.split())
    aliases = {
        "生揚げ": "厚揚げ",
        "凍り豆腐": "高野豆腐",
        "凍り豆腐乾": "高野豆腐乾",
        "凍り豆腐水煮": "高野豆腐水煮",
        "大豆たんぱく粒状大豆たんぱく": "粒状大豆たんぱく",
        "たまご": "卵",
    }
    return aliases.get(text, text)


# These are source-resolution defaults, NOT evaluation equivalences.
# Broad queries have a documented representative; explicit states override defaults.
SOURCE_DEFAULTS = {
    "卵": ("鶏卵 全卵 生",),
    "鶏卵": ("鶏卵 全卵 生",),
    "全卵": ("鶏卵 全卵 生",),
    "卵白": ("鶏卵 卵白 生",),
    "卵黄": ("鶏卵 卵黄 生",),
    "牛乳": ("普通牛乳",),
    "バター": ("無発酵バター 有塩バター", "有塩バター"),
    "無塩バター": ("無発酵バター 食塩不使用バター", "食塩不使用バター"),
    "豆腐": ("木綿豆腐",),
    "高野豆腐": ("高野豆腐 乾",),
    "大豆ミート": ("粒状大豆たんぱく",),
    "ひき肉": ("ぶた [ひき肉] 生",),
    "挽肉": ("ぶた [ひき肉] 生",),
    "挽き肉": ("ぶた [ひき肉] 生",),
    "豚ひき肉": ("ぶた [ひき肉] 生",),
    "豚挽き肉": ("ぶた [ひき肉] 生",),
    "牛ひき肉": ("うし [ひき肉] 生",),
    "牛挽き肉": ("うし [ひき肉] 生",),
    "鶏ひき肉": ("にわとり [二次品目] ひき肉 生",),
}
