from __future__ import annotations

import re


SYNONYM_TAGS = {
    "食感": {
        "弾力系": ["プリプリ", "ぷりぷり", "弾力", "歯ごたえ", "しまって", "コシ"],
        "やわらか系": ["やわらか", "柔らか", "ふわふわ", "なめらか", "とろ", "しっとり"],
        "サクサク系": ["サクサク", "カリカリ", "パリパリ", "クリスピー"],
        "ねっとり系": ["ねっとり", "もちもち", "粘り", "粘性"],
        "ほろほろ系": ["ほろほろ", "崩れ", "ほどけ"],
    },
    "味": {
        "甘味系": ["甘い", "甘み", "甘味"],
        "塩味系": ["塩", "塩味", "しょっぱい"],
        "酸味系": ["酸味", "酸っぱい", "さわやか"],
        "苦味系": ["苦味", "苦い"],
        "旨味系": ["旨味", "うま味", "コク", "だし感"],
        "香り強め": ["香り", "芳香", "スパイス", "クセ", "風味"],
    },
    "役割": {
        "主材": ["主役", "主菜", "メイン", "主体"],
        "つなぎ": ["つなぎ", "結着", "まとめる"],
        "増量": ["かさ増し", "ボリューム", "増量"],
        "食感付与": ["食感", "歯ごたえ", "アクセント"],
        "旨味付与": ["旨味", "コク", "だし"],
    },
}


def normalize_text(value: str) -> str:
    text = (value or "").strip()
    text = text.replace("\u3000", " ")
    text = re.sub(r"\s+", " ", text)
    return text


def display_food_name(name: str) -> str:
    text = normalize_text(name)
    if "+" in text:
        return " + ".join(display_food_name(part) for part in text.split("+") if normalize_text(part))
    replacements = [
        ("生しいたけ 菌床栽培 生", "生しいたけ"),
        ("生しいたけ 原木栽培 生", "生しいたけ"),
        ("うし 輸入牛肉 かた 脂身つき 生", "牛肩肉"),
        ("うし 輸入牛肉 かた 赤肉 生", "牛肩肉"),
        ("うし 和牛肉 かた 脂身つき 生", "牛肩肉"),
        ("うし 和牛肉 かた 赤肉 生", "牛肩肉"),
        ("ぶた かた 脂身つき 生", "豚肩肉"),
        ("ぶた かた 赤肉 生", "豚肩肉"),
        ("ぶた かたロース 脂身つき 生", "豚肩ロース"),
        ("にわとり 若どり もも 皮つき 生", "鶏もも肉"),
        ("にわとり 若どり むね 皮なし 生", "鶏むね肉"),
    ]
    for source, replacement in replacements:
        if source in text:
            return replacement

    text = re.sub(r"\s*(菌床栽培|原木栽培)\s*", "", text)
    text = re.sub(r"\s*(脂身つき|赤肉|皮つき|皮なし)\s*", "", text)
    text = re.sub(r"\s*(生|ゆで|水煮)$", "", text)
    text = text.replace("うし 輸入牛肉", "牛").replace("うし 和牛肉", "牛")
    text = text.replace("ぶた", "豚").replace("にわとり 若どり", "鶏")
    return normalize_text(text)


def add_semantic_tags(text: str, category: str) -> str:
    normalized = normalize_text(text)
    tags: list[str] = []

    for tag, variants in SYNONYM_TAGS.get(category, {}).items():
        if any(variant in normalized for variant in variants):
            tags.append(tag)

    if not tags:
        return normalized
    return f"{normalized} タグ:{' '.join(tags)}"
