# adaptive-self-assessment-sim
少ない質問数で評価精度を保つ ー 機械学習による適応型自己評価シミュレーションのフレームワーク

大量の質問に対する回答負担を軽減するため、
回答パターンに応じて質問を選択し、
未回答項目を機械学習で補完して評価結果を推定します。

本フレームワークにより、「すべての質問に答えなくても同じ評価ができるか？」を検証できます。

教育評価・アンケート設計・自己評価システムの研究および設計検討に利用できます。

## デモ
サンプルデータでシミュレーションを実行できます。
```bash
python scripts/run_adaptive_sim.py --config configs/config.yaml
```

実行例：
```text
=== WS2 Simulation Started ===
input: data/sample/ws2/ws2_data_sample.csv
skill: sample
model(item): logistic_regression
model(overall): logistic_regression
question_selection.strategy: random
thresholds: RC=0.9, RI=0.7
cv: method=kfold, folds=2, stratified=True, seed=42
Dropped ignore_items columns: ['past_reflection_length', 'current_reflection_length']

==== WS2: sample ====
csv: data/sample/ws2/ws2_data_sample.csv
n_rows: 100, n_cols: 33
---- Fold 1/2 ----
---- Fold 2/2 ----

=== WS2 Simulation Results ===
average_answered_questions: 6.91 / 15
reduction_rate: 53.9%
accuracy_all: 0.6800
f1_macro_all: 0.4933

Saved results to: outputs/results/ws2/sim_results/20260916_191804/ws2_results_rc0p9_ri0p7_sample.csv
Saved fold results to: outputs/results/ws2/sim_results/20260916_191804/ws2_fold_results_rc0p9_ri0p7_sample.csv
Saved user logs to: outputs/logs/ws2/20260916_191804/ws2_user_logs_rc0p9_ri0p7_sample.csv

=== WS2 Simulation Completed ===
```

## 特徴
- 機械学習による適応型自己評価アルゴリズムのシミュレーション環境
- 単回評価（WS1）と継続評価（WS2；過去＋現在）に対応
- 回答パターンに応じた質問選択戦略に対応（ランダム選択・Max-Relevance・mRMR）
- 未回答項目を信頼度に基づいて逐次補完
- Cross-validationによる再現性のある性能評価
- YAML設定のみで実験条件・モデル・閾値を変更可能
- 全項目回答（非適応型）との比較により質問削減率と精度のトレードを検証可能

## インストール

### 前提条件
- Python 3.10 以上
- pip

### インストール手順
```bash
# 1. リポジトリをクローン
git clone https://github.com/yuta-wakui/adaptive-self-assessment-sim.git

# 2. ディレクトリ移動
cd adaptive-self-assessment-sim

# 3. 仮想環境の作成
python -m venv venv

# 4. 仮想環境の有効化
source venv/bin/activate # macOS / Linux
venv\Scripts\activate # Windows

# 5. パッケージをインストール
pip install -e .
```

### インストール確認
```bash
python -c "import adaptive_self_assessment; print('OK')"
```

### （任意）テスト用依存関係
テストを実行する場合：
```bash
pip install pytest
pytest
```

## 使用方法

### 1. 設定ファイルを確認
サンプル設定ファイルをそのまま使用できます。

`configs/config.yaml`

### 2. 適応型自己評価シミュレーションの実行
```bash
python scripts/run_adaptive_sim.py --config configs/config.yaml
```

実行するとクロスバリデーションによるシミュレーションが行われ、
結果がコンソールに表示されます。

出力例：
```text
=== WS2 Simulation Results ===
average_answered_questions: 6.91 / 15
reduction_rate: 53.9%
accuracy_all: 0.6800
f1_macro_all: 0.4933
```

また、結果ファイルは以下に保存されます：
```bash
outputs/results/
outputs/logs/
```

### 3. 非適応（ベースライン）との比較
```bash
python scripts/run_non_adaptive_sim.py --config configs/config.yaml
```

これにより「全項目回答」との性能比較が可能です。

出力例：
```text
=== WS2 Non-Adaptive Results ===
Use all questions:
accuracy_all: 0.7100
f1_macro_all: 0.5165
```

## シミュレーション設定
### データセット配置
本フレームワークではCSV形式の評価データを使用します。

データは任意の場所に配置できますが、管理しやすさの観点から`data/`ディレクトリに置くことを推奨します。

### 実験設定（YAMLファイル）
シミュレーションの挙動はYAMLファイルで制御します。

まずはテンプレートをコピーして使用してください。（[configs/template.yaml](configs/template.yaml)）

各パラメータの役割は以下の通りです。

### configパラメータ一覧

| セクション                 | パラメータ                 | 型            | 説明                                       |
| --------------------- | --------------------- | ------------ | ---------------------------------------- |
| `mode`                | `ws1 / ws2`           | string       | 使用するデータ形式を指定（`ws1`: 単回評価 / `ws2`: 継続評価）  |
| `data.common`         | `skill_name`          | string       | 評価対象スキル名（ログ・出力に使用）                       |
|                       | `id_col`              | string       | 評価対象者の識別子列名                              |
|                       | `ignore_items`        | list[string] | 評価に使用しない列名のリスト（任意）                       |
| `data.ws1`            | `input_path`          | string       | WS1用CSVデータのパス                            |
|                       | `overall_col`         | string       | 総合評価の正解ラベル列                              |
|                       | `item_cols`           | list[string] | 質問項目列（カテゴリ値または0/1を想定）                    |
| `data.ws2`            | `input_path`          | string       | WS2用CSVデータのパス                            |
|                       | `past_overall_col`    | string       | 過去の総合評価列                                 |
|                       | `past_item_cols`      | list[string] | 過去の質問項目列（カテゴリ値または0/1）                    |
|                       | `current_overall_col` | string       | 今回の総合評価列                                 |
|                       | `current_item_cols`   | list[string] | 今回の質問項目列（カテゴリ値または0/1）                    |
| `model.item_model`    | `type`                | string       | 未回答項目補完モデル（`"logistic_regression"` / `"random_forest"`） |
|                       | `params`              | dict         | モデルパラメータ（任意）                             |
| `model.overall_model` | `type`                | string       | 総合評価推定モデル（`"logistic_regression"` / `"random_forest"`）  |
|                       | `params`              | dict         | モデルパラメータ（任意）                             |
| `thresholds`          | `RC`                  | float        | 未回答項目補完の信頼度閾値                             |
|                       | `RI`                  | float        | 総合評価を確定する信頼度閾値                           |
| `cv`                  | `method`              | string       | CV手法（`"kfold"`: K分割交差検証 / `"loo"`: Leave-One-Out交差検証） |
|                       | `folds`               | int          | 分割数（`method: "kfold"` のときのみ有効）            |
|                       | `stratified`          | bool         | 層化分割を行うか（`method: "kfold"` のときのみ有効）       |
|                       | `random_seed`         | int          | 乱数シード                                    |
| `question_selection`  | `strategy`            | string       | 質問選択戦略（[質問選択戦略](#質問選択戦略)の6種から指定） |
| `results`             | `save_csv`            | bool         | 結果CSVを保存するか                              |
|                       | `output_dir`          | string       | 出力先ディレクトリ                                |
|                       | `timestamped`         | bool         | タイムスタンプ付きフォルダを作成するか                      |
|                       | `filename_suffix`     | string       | 出力ファイル名のサフィックス                           |
|                       | `save_fold_results`   | bool         | 各foldの結果を保存するか                           |
| `logging`             | `save_logs`           | bool         | 個別ログを保存するか                               |
|                       | `log_dir`             | string       | ログ保存先ディレクトリ                              |
|                       | `timestamped`         | bool         | タイムスタンプ付きフォルダを作成するか                      |

## 質問選択戦略
`question_selection.strategy` には以下を指定できます。いずれも相互情報量 $I(\cdot;\cdot)$ をfoldの訓練データのみから推定するため、テスト対象回答者の回答値・正解ルーブリックは質問選択に使用されません。

$F$ は全チェック項目、$A$ は回答済み（信頼度閾値以上で補完された項目を含む）、$U=F\setminus A$ は未回答項目、$Y$ はルーブリックによる総合評価、$S$ は `rubric_based_mrmr` が順位構築中に既に選択した項目集合を表します。

| `strategy` | 手法 | スコア | 選択の適応性 |
| --- | --- | --- | --- |
| `random` | Random | ― | 未回答項目から一様ランダム |
| `rubric_based_maxrev` | Max-Relevance | $I(Q_i;Y)$ | fold内で固定順序 |
| `rubric_based_mrmr` | Rubric-based mRMR | $I(Q_i;Y)-\frac{1}{\vert S\vert}\sum_{Q_j\in S}I(Q_i;Q_j)$ | fold内で固定順序 |
| `inter_item_relevance_all` | Inter-Item Relevance (All) | $\frac{1}{\vert F\vert-1}\sum_{Q_j\in F\setminus\{Q_i\}}I(Q_i;Q_j)$ | fold内で固定順序 |
| `inter_item_relevance_unanswered` | Inter-Item Relevance (Unanswered) | $\frac{1}{\vert U\vert-1}\sum_{Q_j\in U\setminus\{Q_i\}}I(Q_i;Q_j)$ | 未回答集合 $U$ に適応 |
| `inter_item_mrmr_unanswered` | Inter-Item mRMR (Unanswered) | 上式 $-\frac{1}{\vert A\vert}\sum_{Q_j\in A}I(Q_i;Q_j)$ | 集合 $A,U$ に適応 |

### 戦略を変えて比較する
`strategy` 以外の設定（CV分割、モデル、閾値、乱数シード）を揃えたまま、戦略ごとに実行します。

```bash
mkdir -p outputs/configs

for s in random rubric_based_maxrev rubric_based_mrmr \
         inter_item_relevance_all \
         inter_item_relevance_unanswered \
         inter_item_mrmr_unanswered; do
  python - "$s" <<'PY'
import sys, yaml
strategy = sys.argv[1]
cfg = yaml.safe_load(open("configs/config.yaml", encoding="utf-8"))
cfg["question_selection"]["strategy"] = strategy
cfg["results"]["filename_suffix"] = strategy
with open(f"outputs/configs/{strategy}.yaml", "w", encoding="utf-8") as f:
    yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
PY
  python scripts/run_adaptive_sim.py --config "outputs/configs/$s.yaml"
done
```

`configs/config.yaml` を雛形として `strategy` と `results.filename_suffix` のみを書き換えた設定を
`outputs/configs/` に生成するため、CV分割・モデル・閾値・乱数シードは全戦略で揃います。
結果は `results.filename_suffix` により戦略ごとに分かれて `outputs/results/` 以下に保存されます。

## テスト
本リポジトリでは、主要コンポーネントのユニットテストと、サンプルデータを用いた統合テストを提供します。
### 実行方法
```bash
pytest 
```

標準出力も含めて確認したい場合：
```bash
pytest -s 
```

特定のテストだけ実行したい場合：
```bash
pytest tests/unit/test_selector.py -s
pytest tests/integration/test_sim.py -s
```

## ライセンス
MIT License

## コード構成と拡張ポイント

- `scripts/run_adaptive_sim.py`, `scripts/run_non_adaptive_sim.py`: CLI・設定読み込み・交差検証・結果保存
- `src/adaptive_self_assessment/simulation/adaptive_ws1.py`: WS1（現在の回答のみ）の逐次シミュレーション
- `src/adaptive_self_assessment/simulation/adaptive_ws2.py`: WS2（過去・現在の回答）の逐次シミュレーション
- `src/adaptive_self_assessment/simulation/non_adaptive_ws*.py`: 全項目回答の比較基準
- `src/adaptive_self_assessment/simulation/common.py`: 設定検証と評価指標の集計
- `src/adaptive_self_assessment/components/selector.py`: 質問選択手法、fold単位の事前統計量
- `src/adaptive_self_assessment/components/predictor.py`: 未回答項目と総合評価の予測
- `src/adaptive_self_assessment/components/model_store.py`: モデルのキャッシュ
- `src/adaptive_self_assessment/components/rng.py`: 回答者・foldごとの質問選択乱数seed
- `tests/unit/`, `tests/integration/`: 単体・統合テスト

### 質問選択手法の追加場所（Information Gainは未実装）

既存の質問選択では `QuestionSelector.select(C, A)` を呼び出します。`C` は未回答項目、
`A` は回答済みおよび補完済み項目の **名前** です。現在のAPIには回答値が渡されないため、
回答パターンに条件付けたInformation Gainを導入する際は、
`select` の入力に現在の回答値を安全に追加する設計が必要です。
単純に既存の集合 `A` だけで条件付きIGを計算することはできません。

現在の `prepare_selection(train_df, item_cols, target_col, strategy)` は、
foldの訓練データだけを使い、既存手法向けの順序または相互情報量行列を1回準備します。
新手法を追加する際は以下の順序を推奨します。

1. `SelectionStrategy` に新たな値を追加する。
2. `prepare_selection` で訓練データから必要なモデル・統計量だけを準備する。
3. `QuestionSelector.select` の入力契約を拡張して回答値を利用可能にする（既存手法の出力は維持）。
4. `adaptive_ws1.py` と `adaptive_ws2.py` の選択呼び出しで現在の回答値を渡す。
5. 新手法の単体テストと、同じfold・seed・モデル・閾値での既存手法との比較テストを追加する。

**データリーク防止:** 訓練・検証分割を行ってから質問選択用統計量をfitし、
検証対象の真の未回答値や正解の総合評価を質問選択に使わないでください。
既存の6手法は回答値ではなく項目集合または事前順位を使うため、
現在の実装を回答値条件付きInformation Gainと呼ぶことはできません。

### リファクタリング時の回帰確認

```bash
python -m pip install -e ".[dev]"
python -m pytest
python scripts/run_adaptive_sim.py --config configs/config.yaml
python scripts/run_non_adaptive_sim.py --config configs/config.yaml
```

同一の入力CSV、設定YAML、依存ライブラリ、CV分割および乱数seedで旧版と新版を実行し、
保存されたCSVの `accuracy_all`、`f1_macro_all`、回答項目数、補完項目数、削減率を比較します。
質問選択順と補完ログも照合してください。
`response_time`、タイムスタンプ、保存先パスは非決定的なため値の厳密一致比較から除きます。
本リポジトリのサンプルデータは動作確認用であり、論文で報告した数値の再現を保証しません。
