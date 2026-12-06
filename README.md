# 卒業論文付録「食材の役割を考慮した食材置換候補の選定手法」

卒業論文の第3〜5章に対応する実装と、10件の評価ケースで4方式を各3回比較した実験の記録です。保存済みの出力を使って、OpenAI API キーなしでケース別得点と方式別集計を再計算できます。

## 実装とデータ

| ファイル | 内容 |
| --- | --- |
| [selection_experiment.py](src/food_substitute/selection_experiment.py) | 4方式の候補選択、辞書検索・固定採点、LLMに渡した指示 |
| [evaluation.py](src/food_substitute/evaluation.py) | 共通の判定データによる方式別の評価 |
| [評価ケース](data/selection_benchmark_new10_v4.inputs.jsonl) | 最終比較の10ケース |
| [判定データ](data/selection_benchmark_new10_v4-repro2.graded.jsonl) | 3回の評価に共通して用いた候補ごとの3段階の判定 |
| [判定のメタデータ](data/selection_benchmark_new10_v4-repro2.graded.manifest.json) | 判定基準と判定データの作成経緯 |
| [食材辞書](data/food_dictionary_tagged_all.xlsx) | 2,538件の食材項目と構造化タグ |

| 実行回 | 候補選択の記録 | 共通判定データによる評価 |
| --- | --- | --- |
| 1回目 | [予測・詳細記録・設定](data/selection_runs/gpt-6-luna-new10-v4-retry1/) | [方式別集計](data/evaluations/comparison-gpt-6-luna-new10-v4-run1-samegold/summary.json) · [ケース別得点](data/evaluations/comparison-gpt-6-luna-new10-v4-run1-samegold/cases.jsonl) |
| 2回目 | [予測・詳細記録・設定](data/selection_runs/gpt-6-luna-new10-v4-repro2/) | [方式別集計](data/evaluations/comparison-gpt-6-luna-new10-v4-repro2-final/summary.json) · [ケース別得点](data/evaluations/comparison-gpt-6-luna-new10-v4-repro2-final/cases.jsonl) |
| 3回目 | [予測・詳細記録・設定](data/selection_runs/gpt-6-luna-new10-v4-repro3/) | [方式別集計](data/evaluations/comparison-gpt-6-luna-new10-v4-repro3/summary.json) · [ケース別得点](data/evaluations/comparison-gpt-6-luna-new10-v4-repro3/cases.jsonl) |

本文のNDCG@3などの評価指標は各回の方式別集計に、呼び出し回数・トークン数・所要時間は候補選択の各回の `summary.json` にあります。公開にあたり、メタデータのファイルパスをリポジトリからの相対パスに揃え、評価者の表記を一般化しました。判定のメタデータにある先行版は、最終比較より前の判定データを示す履歴情報です。

## 保存済みの出力を採点する

Python 3.11 以上を使用します。リポジトリのルートでセットアップします。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

次のコマンドで、3回分の集計とケース別得点を `recomputed/` に保存します。再度実行する場合は、出力先に新しいディレクトリを指定してください。

```bash
for run in retry1 repro2 repro3; do
  food-substitute compare-selection \
    --gold data/selection_benchmark_new10_v4-repro2.graded.jsonl \
    --run-dir "data/selection_runs/gpt-6-luna-new10-v4-${run}" \
    --output-dir "recomputed/${run}"
done
```

各ディレクトリの `summary.json` と `cases.jsonl` を上の表にある元の結果と照合できます。

## 候補選択を新たに実行する

候補選択には OpenAI API を使います。必要な場合は `.env.example` を `.env` にコピーし、手元の環境で `OPENAI_API_KEY` を設定します。

```bash
food-substitute selection-experiment \
  --inputs data/selection_benchmark_new10_v4.inputs.jsonl \
  --top-k 3 --retrieval-k 200
```

論文の実験条件はモデル `gpt-6-luna`、プロンプト `selection-v3`、固定採点 `tag-normalization-v2` です。候補選択を新たに実行すると、LLMの出力によって結果が変わる場合があります。

## 食材辞書の出典

文部科学省「日本食品標準成分表（八訂）増補2023年」を出典とし、本研究で構造化タグを追加しました。[日本食品標準成分表（八訂）増補2023年](https://www.mext.go.jp/a_menu/syokuhinseibun/mext_00001.html) · [文部科学省ウェブサイト利用規約](https://www.mext.go.jp/b_menu/1351168.htm)
