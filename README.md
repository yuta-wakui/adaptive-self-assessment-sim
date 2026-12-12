# adaptive-self-assessment-sim

A machine learning-based simulation framework for adaptive self-assessment that aims to reduce the number of questions while maintaining evaluation performance.

The framework selects checklist items, sequentially imputes unanswered items using machine learning, and predicts the overall evaluation. It supports research on educational assessment, questionnaire design, and self-assessment systems.

## Demo

Run a simulation using the included sample data:

```bash
python scripts/run_adaptive_sim.py --config configs/config.yaml
```

Example output:

```text
=== DSA Simulation Started ===
input: data/sample/dsa/dsa_data_sample.csv
skill: sample
model(item): logistic_regression
model(overall): logistic_regression
question_selection.strategy: random
thresholds: RC=0.9, RI=0.7
cv: method=kfold, folds=2, stratified=True, seed=42
Dropped ignore_items columns: ['past_reflection_length', 'current_reflection_length']

==== DSA: sample ====
csv: data/sample/dsa/dsa_data_sample.csv
n_rows: 100, n_cols: 33
---- Fold 1/2 ----
---- Fold 2/2 ----

=== DSA Simulation Results ===
average_answered_questions: 6.91 / 15
reduction_rate: 53.9%
accuracy_all: 0.6800
f1_macro_all: 0.4933

Saved results to: outputs/results/dsa/sim_results/20260916_191804/dsa_results_rc0p9_ri0p7_sample.csv
Saved fold results to: outputs/results/dsa/sim_results/20260916_191804/dsa_fold_results_rc0p9_ri0p7_sample.csv
Saved user logs to: outputs/logs/dsa/20260916_191804/dsa_user_logs_rc0p9_ri0p7_sample.csv

=== DSA Simulation Completed ===
```

## Features

- Simulation of machine learning-based adaptive self-assessment.
- Single Self-Assessment (SSA) and Dual Self-Assessment (DSA), incorporating previous and current assessment data.
- Six question selection strategies, including random selection, Max-Relevance, and mRMR.
- Sequential imputation of unanswered items based on prediction confidence.
- Reproducible performance evaluation using cross-validation.
- YAML-based configuration of experiment settings, models, and thresholds.
- Comparison with full-item assessment to evaluate the trade-off between question reduction and prediction performance.

## Installation

### Requirements

- Python 3.10 or later
- pip

### Setup

```bash
# 1. Clone the repository
git clone https://github.com/yuta-wakui/adaptive-self-assessment-sim.git

# 2. Enter the repository
cd adaptive-self-assessment-sim

# 3. Create a virtual environment
python -m venv venv

# 4. Activate the virtual environment
source venv/bin/activate # macOS / Linux
venv\Scripts\activate # Windows

# 5. Install the package
pip install -e .
```

Verify the installation:

```bash
python -c "import adaptive_self_assessment; print('OK')"
```

For development and testing:

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

## Usage

### 1. Configure the experiment

Use the sample configuration at `configs/config.yaml` or copy [configs/template.yaml](configs/template.yaml) to create a custom configuration.

### 2. Run adaptive self-assessment

```bash
python scripts/run_adaptive_sim.py --config configs/config.yaml
```

The simulation performs cross-validation and prints the results to the console. Example:

```text
=== DSA Simulation Results ===
average_answered_questions: 6.91 / 15
reduction_rate: 53.9%
accuracy_all: 0.6800
f1_macro_all: 0.4933
```

Results and user logs are saved under `outputs/results/` and `outputs/logs/`, respectively, when enabled.

### 3. Run the non-adaptive baseline

```bash
python scripts/run_non_adaptive_sim.py --config configs/config.yaml
```

The baseline evaluates prediction performance using all checklist responses. Example:

```text
=== DSA Non-Adaptive Results ===
Use all questions:
accuracy_all: 0.7100
f1_macro_all: 0.5165
```

## Simulation configuration

### Dataset placement

The framework uses CSV assessment data. Files can be placed anywhere, but the `data/` directory is recommended. See [data/README.md](data/README.md) for dataset documentation.

### YAML parameters

| Section | Parameter | Type | Description |
| --- | --- | --- | --- |
| Root | `mode` | string | `ssa`: single-session data; `dsa`: two-session data |
| `data.common` | `skill_name` | string | Target skill name used in logs and outputs |
| | `id_col` | string | Respondent identifier column |
| | `ignore_items` | list[string] | Optional columns excluded from evaluation |
| `data.ssa` | `input_path` | string | Path to the SSA CSV |
| | `overall_col` | string | Ground-truth overall evaluation column |
| | `item_cols` | list[string] | Checklist item columns (categorical or binary values) |
| `data.dsa` | `input_path` | string | Path to the DSA CSV |
| | `past_overall_col` | string | Previous overall evaluation column |
| | `past_item_cols` | list[string] | Previous checklist item columns |
| | `current_overall_col` | string | Current overall evaluation column |
| | `current_item_cols` | list[string] | Current checklist item columns |
| `model.item_model` | `type` | string | Imputation model: `logistic_regression` or `random_forest` |
| | `params` | dict | Optional model parameters |
| `model.overall_model` | `type` | string | Overall evaluation model: `logistic_regression` or `random_forest` |
| | `params` | dict | Optional model parameters |
| `thresholds` | `RC` | float | Confidence threshold for item imputation |
| | `RI` | float | Confidence threshold for overall evaluation prediction |
| `cv` | `method` | string | `kfold` or `loo` (Leave-One-Out) |
| | `folds` | int | Number of folds for k-fold cross-validation |
| | `stratified` | bool | Whether to stratify k-fold splits |
| | `random_seed` | int | Random seed |
| `question_selection` | `strategy` | string | One of the six [question selection strategies](#question-selection-strategies) |
| `results` | `save_csv` | bool | Whether to save summary CSV results |
| | `output_dir` | string | Result output directory |
| | `timestamped` | bool | Whether to create timestamped directories |
| | `filename_suffix` | string | Result filename suffix |
| | `save_fold_results` | bool | Whether to save per-fold results |
| `logging` | `save_logs` | bool | Whether to save respondent-level logs |
| | `log_dir` | string | Log output directory |
| | `timestamped` | bool | Whether to create timestamped log directories |

## Question selection strategies

The following values are supported by `question_selection.strategy`. Mutual-information statistics, where required, are estimated using only the training data in each fold. The respondent's true unanswered values and current ground-truth rubric score are not used for question selection. Existing strategies do not directly condition their scores on observed response values.

Let $F$ be the full checklist item set, $A$ the set of answered or confidently imputed items, $U=F\\setminus A$ the unanswered set, $Y$ the rubric-based overall evaluation, and $S$ the set of items already selected while constructing the `rubric_based_mrmr` ranking.

| `strategy` | Method | Score | Selection behavior |
| --- | --- | --- | --- |
| `random` | Random | ― | Uniform random selection from unanswered items |
| `rubric_based_maxrev` | Max-Relevance | $I(Q_i;Y)$ | Fixed order within each fold |
| `rubric_based_mrmr` | Rubric-based mRMR | $I(Q_i;Y)-\frac{1}{\vert S\vert}\sum_{Q_j\in S}I(Q_i;Q_j)$ | Fixed order within each fold |
| `inter_item_relevance_all` | Inter-Item Relevance (All) | $\frac{1}{\vert F\vert-1}\sum_{Q_j\in F\setminus\{Q_i\}}I(Q_i;Q_j)$ | Fixed order within each fold |
| `inter_item_relevance_unanswered` | Inter-Item Relevance (Unanswered) | $\frac{1}{\vert U\vert-1}\sum_{Q_j\in U\setminus\{Q_i\}}I(Q_i;Q_j)$ | Adapts to unanswered set $U$ |
| `inter_item_mrmr_unanswered` | Inter-Item mRMR (Unanswered) | Previous score $-\frac{1}{\vert A\vert}\sum_{Q_j\in A}I(Q_i;Q_j)$ | Adapts to sets $A,U$ |

### Compare strategies

Use the dedicated comparison script to evaluate all implemented question selection strategies under the same dataset, cross-validation splits, model settings, confidence thresholds, and random seed:

```bash
python scripts/cmp_strategies.py --configs configs/config.yaml
```

To compare only selected strategies, use `--strategies`:

```bash
python scripts/cmp_strategies.py --configs configs/config.yaml --strategies random rubric_based_maxrev rubric_based_mrmr
```

Multiple skill configurations can be supplied to `--configs`. The script saves per-skill and combined comparison tables under `outputs/results/cmp_strategies/<timestamp>/`, with one row per skill and strategy in the combined table. Respondent-level logs are saved under `outputs/logs/<mode>/user_logs_strategies/` by default, subject to the logging configuration. Use `--no_user_logs` to disable them.

**Note:** The comparison script currently supports k-fold cross-validation (including stratified k-fold), not Leave-One-Out (LOO). For LOO experiments, use `scripts/run_adaptive_sim.py` with `cv.method: loo` and run each selection strategy separately while keeping the remaining experimental settings fixed.

## Code structure and extension points

| Module | Responsibility |
| --- | --- |
| `scripts/run_adaptive_sim.py`, `scripts/run_non_adaptive_sim.py` | CLI, configuration loading, cross-validation, and result persistence |
| `scripts/cmp_strategies.py`, `scripts/cmp_params.py`, `scripts/cmp_thresholds.py` | Experiment comparisons |
| `scripts/check_regression.py` | Cross-revision regression verification |
| `simulation/adaptive_ssa.py` | Sequential simulation using current responses |
| `simulation/adaptive_dsa.py` | Sequential simulation using previous and current responses |
| `simulation/non_adaptive_ws*.py` | Full-item assessment baselines |
| `simulation/common.py` | Configuration validation and metric aggregation |
| `components/selector.py` | Question selection strategies and fold-level statistics |
| `components/predictor.py` | Unanswered-item and overall evaluation prediction |
| `components/model_store.py` | Model caching |
| `components/rng.py` | Respondent- and fold-specific selection seeds |
| `tests/unit/`, `tests/integration/` | Unit and integration tests |

The `simulation/` and `components/` modules reside in `src/adaptive_self_assessment/`.

### Adding a question selection strategy

Information Gain conditioned on response values is **not implemented**.

The existing API, `QuestionSelector.select(C, A)`, receives the remaining items `C` and the names of answered or imputed items `A`, not their values. Conditional Information Gain requires a safe extension of this interface to expose the appropriate observed values.

The shared `prepare_selection(train_df, item_cols, target_col, strategy)` function prepares rankings or mutual-information matrices once per fold using training data only.

To add a new strategy:

1. Add a value to `SelectionStrategy`.
2. Extend `prepare_selection` to prepare any required models or statistics from training data.
3. Extend the `QuestionSelector.select` input contract to accept response values while preserving existing behavior.
4. Update the selection calls in `adaptive_ssa.py` and `adaptive_dsa.py` to provide the permitted response values.
5. Add unit tests and compare the new strategy with existing strategies using the same folds, seeds, models, and thresholds.

**Data leakage prevention:** Fit selection statistics or models only after splitting the training and test data. Never expose the test respondent's true unanswered item values or current ground-truth overall evaluation to the selector. When designing a conditional strategy, explicitly distinguish observed responses from imputed values and specify how previous assessment data is used.

## Testing and regression verification

Run the unit and integration tests:

```bash
python -m pytest
```

Show captured output:

```bash
python -m pytest -s
```

Run selected tests:

```bash
pytest tests/unit/test_selector.py -s
pytest tests/integration/test_sim.py -s
```

For regression verification between Git revisions, run from the repository root:

```bash
python scripts/check_regression.py --base 2bf062e --head HEAD --output outputs/regression
```

The script uses temporary Git worktrees and the same interpreter and input files. By default, it compares SSA and DSA across all six existing strategies, using the same sample configuration for both revisions. It compares summary, fold-level, and respondent-level CSV outputs exactly, excluding response-time columns. The report is saved to `outputs/regression/comparison.csv`. Choose a new output directory for each run. For comparison with revisions predating the SSA/DSA naming migration, the regression script adapts configuration keys and normalizes legacy mode labels only. Existing external configurations and Python imports using WS1/WS2 names must be migrated to SSA/DSA; the public CLI now uses `ssa` and `dsa`.

To check an individual configuration, use `--config`, `--modes`, or `--strategies` as appropriate. The sample datasets are intended for functional testing and do not guarantee reproduction of published research results. Reproducing those results requires the corresponding research data, experiment settings, and dependency versions.

## License

MIT License
