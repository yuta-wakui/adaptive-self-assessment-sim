# adaptive-self-assessment-sim

A machine learning-based simulation framework for adaptive self-assessment that aims to reduce the number of questions while maintaining evaluation performance.

The framework selects checklist items, sequentially imputes unanswered items using machine learning, and predicts the overall evaluation. It supports research on educational assessment, questionnaire design, and self-assessment systems.

## Demo

Run a simulation using the included sample data:

```bash
python scripts/run_adaptive_sim.py --mode dsa --config configs/config.yaml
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
average_answered_questions: 6.98 / 15
reduction_rate: 53.5%
accuracy_all: 0.7041
f1_macro_all: 0.6771

Saved results to: outputs/results/dsa/sim_results/20260916_191804/dsa_results_rc0p9_ri0p7_sample.csv
Saved fold results to: outputs/results/dsa/sim_results/20260916_191804/dsa_fold_results_rc0p9_ri0p7_sample.csv
Saved user logs to: outputs/logs/dsa/20260916_191804/dsa_user_logs_rc0p9_ri0p7_sample.csv
Saved run config to: outputs/results/dsa/sim_results/20260916_191804/dsa_config_rc0p9_ri0p7_sample.yaml

=== DSA Simulation Completed ===
```

## Features

- Simulation of machine learning-based adaptive self-assessment.
- Single Self-Assessment (SSA) and Dual Self-Assessment (DSA), incorporating previous and current assessment data.
- Eight question selection strategies, including random selection, Max-Relevance, mRMR, and Information Gain.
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

The sample configuration and the template restrict the evaluation to sufficiently frequent score classes with `data.common.min_class_ratio: 0.025`. Classes below this share of a fold's training data are removed from that training data. Test respondents in those classes are excluded from all metrics and counted in `num_test_excluded`. Remove the setting to keep every class.

### 2. Run adaptive self-assessment

```bash
python scripts/run_adaptive_sim.py --mode dsa --config configs/config.yaml
```

The simulation performs cross-validation and prints the results to the console. Example:

```text
=== DSA Simulation Results ===
average_answered_questions: 6.98 / 15
reduction_rate: 53.5%
accuracy_all: 0.7041
f1_macro_all: 0.6771
```

Results and user logs are saved under `outputs/results/` and `outputs/logs/`, respectively, when enabled. The configuration actually used is saved as YAML next to the results and can be passed back to `--config`. The Git commit and library versions are saved alongside it as `*_environment.json`.

Every simulation and comparison script requires `--mode ssa` (single self-assessment) or `--mode dsa` (dual self-assessment). Configuration files contain the data settings of both modes, so the same file serves both:

```bash
python scripts/run_adaptive_sim.py --mode ssa --config configs/config.yaml
```

The saved configuration records the mode. When it is passed back to `--config`, `--mode` must match it.

### 3. Run the non-adaptive baseline

```bash
python scripts/run_non_adaptive_sim.py --mode dsa --config configs/config.yaml
```

The baseline evaluates prediction performance using all checklist responses. Example:

```text
=== DSA Non-Adaptive Results ===
Use all questions:
accuracy_all: 0.7245
f1_macro_all: 0.6957
```

## Simulation configuration

### Dataset placement

The framework uses CSV assessment data. Files can be placed anywhere, but the `data/` directory is recommended. See [data/README.md](data/README.md) for dataset documentation.

### YAML parameters

| Section | Parameter | Type | Description |
| --- | --- | --- | --- |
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
| `question_selection` | `strategy` | string | One of the eight [question selection strategies](#question-selection-strategies) |
| | `information_gain` | dict | Optional IG settings: `masks_per_row` (default 8) and logistic regression `model_params` |
| `results` | `save_csv` | bool | Whether to save summary CSV results |
| | `output_dir` | string | Result output directory |
| | `timestamped` | bool | Whether to create timestamped directories |
| | `filename_suffix` | string | Result filename suffix |
| | `save_fold_results` | bool | Whether to save per-fold results |
| `logging` | `save_logs` | bool | Whether to save respondent-level logs |
| | `log_dir` | string | Log output directory |
| | `timestamped` | bool | Whether to create timestamped log directories |

Omitted or `null` settings use their defaults. Results and logs of earlier runs are never overwritten: a timestamped directory that already exists, for example from a run started in the same second, gets the suffix `_2`, `_3`, ..., and with `timestamped: false` a run stops before simulating if any of its output files exists. Change `filename_suffix` or the output directory to keep several untimestamped runs side by side. This check happens only at the start, so it does not prevent two untimestamped runs started at the same time from writing the same files. Use `timestamped: true` (the default) for the main experiments.

## Question selection strategies

The following values are supported by `question_selection.strategy`. Mutual-information statistics, where required, are estimated using only the training data in each fold. The respondent's true unanswered values and current ground-truth rubric score are not used for question selection. Only the two Information Gain (IG) strategies condition their scores on available response values: actual responses, adopted imputed values and, for DSA, the previous assessment.

Let $F$ be the full checklist item set, $A$ the set of answered or confidently imputed items, $U=F\\setminus A$ the unanswered set, $Y$ the rubric-based overall evaluation, and $S$ the set of items already selected while constructing the `rubric_based_mrmr` ranking.

| `strategy` | Method | Score | Selection behavior |
| --- | --- | --- | --- |
| `random` | Random | ― | Uniform random selection from unanswered items |
| `rubric_based_maxrev` | Max-Relevance | $I(Q_i;Y)$ | Fixed order within each fold |
| `rubric_based_mrmr` | Rubric-based mRMR | $I(Q_i;Y)-\frac{1}{\vert S\vert}\sum_{Q_j\in S}I(Q_i;Q_j)$ | Fixed order within each fold |
| `inter_item_relevance_all` | Inter-Item Relevance (All) | $\frac{1}{\vert F\vert-1}\sum_{Q_j\in F\setminus\{Q_i\}}I(Q_i;Q_j)$ | Fixed order within each fold |
| `inter_item_relevance_unanswered` | Inter-Item Relevance (Unanswered) | $\frac{1}{\vert U\vert-1}\sum_{Q_j\in U\setminus\{Q_i\}}I(Q_i;Q_j)$ | Adapts to unanswered set $U$ |
| `inter_item_mrmr_unanswered` | Inter-Item mRMR (Unanswered) | Previous score $-\frac{1}{\vert A\vert}\sum_{Q_j\in A}I(Q_i;Q_j)$ | Adapts to sets $A,U$ |
| `rubric_based_ig` | Information Gain (Rubric) | Expected entropy reduction of $Y$ | Adapts to available response values |
| `inter_item_ig_unanswered` | Information Gain (Items) | Mean expected entropy reduction of the other items in $U$ | Adapts to available response values |

IG scores are expressed in bits and use dedicated logistic regression models fitted on masked training data in each fold. They are model-based estimates and can be negative. Respondent-level logs for these strategies include `ig_*` diagnostic columns.

### Compare strategies

Use the dedicated comparison script to evaluate all implemented question selection strategies under the same dataset, cross-validation splits, model settings, confidence thresholds, and random seed:

```bash
python scripts/cmp_strategies.py --mode dsa --configs configs/config.yaml
```

To compare only selected strategies, use `--strategies`:

```bash
python scripts/cmp_strategies.py --mode dsa --configs configs/config.yaml --strategies random rubric_based_maxrev rubric_based_mrmr
```

Multiple skill configurations can be supplied to `--configs`. The script saves per-skill and combined comparison tables under `outputs/results/cmp_strategies/<timestamp>/`, with one row per skill and strategy in the combined table. Respondent-level logs are saved under `outputs/logs/<mode>/user_logs_strategies/` by default, subject to the logging configuration. Use `--no_user_logs` to disable them.

To report the mean and standard deviation over several random seeds, use `--seeds`. Use `--jobs` to run evaluations in parallel:

```bash
python scripts/cmp_strategies.py --mode dsa --include_baseline --seeds 42 43 44 45 46 --jobs 8
```

Each seed replaces `cv.random_seed` for every strategy and the baseline, so all of them share the same splits within a seed. The seed sets:

- the k-fold splits (with LOO, the splits do not depend on the seed);
- the respondent-specific random generator of question selection, used only by the `random` strategy;
- the `random_state` of the item and overall models, which affects random forests (logistic regression with the default solver is deterministic);
- the masks and model seed of the IG probability models.

With LOO, logistic regression models and a strategy other than `random` and the IG strategies, all seeds therefore give the same result. The standard deviation describes variation from re-splitting the same data and refitting the models, not from sampling new respondents.

Per-seed results are saved in `seed<seed>/`. The `seed_summary_*.csv` files contain, by skill and overall, the mean, the standard deviation (missing for a single seed) and the number of seeds with a defined value (`<metric>_num_seeds`). The overall tables average the skills within each seed first; `seed_summary_overall_by_seed.csv` lists these skill means with the number of skills each is based on, and `<metric>_min_num_skills` in `seed_summary_overall.csv` falls below `num_skills` when a metric is undefined for some skill. Undefined metrics stay empty and are never counted as 0. The `difference_*` tables hold paired differences from the random strategy (strategy minus random) at the same skill and seed. `--include_baseline` adds full-item assessment (`all_items`) on the same splits, and the `loss_*` tables report the performance loss (baseline minus strategy). The summary stops with an error if a strategy is missing or duplicated for any skill and seed, if a metric column is missing, or if a metric holds a value other than a finite number or an empty value.

Computation times (`elapsed_sec`, `avg_response_time`, `avg_selection_time`, `avg_prediction_time`, `fit_time_per_fold` and `selection_preparation_time`) are summarized by skill and overall. Parallel evaluations compete for the same cores, so the times are only comparable between strategies with `--jobs 1`; the `jobs` column records the setting.

All scripts support k-fold and Leave-One-Out (LOO) cross-validation through `cv.method`. Summary metrics are computed once over the respondents of all folds pooled together, for both k-fold and LOO. Fold-level metrics are saved for reference only.

### Compare thresholds

`scripts/cmp_thresholds.py` evaluates the thresholds in `thresholds.rc_grid` and `thresholds.ri_grid`:

```bash
python scripts/cmp_thresholds.py --mode dsa --config configs/config.yaml
```

The columns `acc_ri*`, `f1_ri*`, and `cov_ri*` recompute `accuracy_over_threshold`, `f1_macro_over_threshold`, and `coverage_over_threshold` at each RI value. Like all summary metrics, they are fractions computed over the respondents of all folds pooled together.

## Code structure and extension points

| Module | Responsibility |
| --- | --- |
| `scripts/run_adaptive_sim.py`, `scripts/run_non_adaptive_sim.py` | CLI, configuration loading, cross-validation, and result persistence |
| `scripts/cmp_strategies.py`, `scripts/cmp_params.py`, `scripts/cmp_thresholds.py` | Experiment comparisons |
| `scripts/check_regression.py` | Cross-revision regression verification |
| `simulation/adaptive_ssa.py` | Sequential simulation using current responses |
| `simulation/adaptive_dsa.py` | Sequential simulation using previous and current responses |
| `simulation/non_adaptive_ws*.py` | Full-item assessment baselines |
| `simulation/preprocessing.py` | Fold-level handling of rare score classes |
| `simulation/config.py` | Configuration loading and validation |
| `simulation/metrics.py` | Metric calculation and aggregation |
| `simulation/experiment.py` | Data loading, cross-validation and run records shared by the scripts |
| `components/selector.py` | Question selection strategies and fold-level statistics |
| `components/information_gain.py` | Entropy, IG scores and diagnostics |
| `components/probability_estimator.py` | Masked conditional probability models for IG |
| `components/predictor.py` | Unanswered-item and overall evaluation prediction |
| `components/model_store.py` | Model caching |
| `components/rng.py` | Respondent- and fold-specific selection seeds |
| `tests/unit/`, `tests/integration/` | Unit and integration tests |

The `simulation/` and `components/` modules reside in `src/adaptive_self_assessment/`.

### Adding a question selection strategy

`QuestionSelector.select(C, A, known=..., past=...)` receives the remaining items `C`, the names of answered or imputed items `A`, their available values `known`, and the previous assessment values `past` (DSA only). Only IG strategies use `known` and `past`.

The shared `prepare_selection` function prepares rankings, mutual-information matrices, or IG probability models once per fold using training data only.

To add a new strategy:

1. Add a value to `SelectionStrategy`.
2. Extend `prepare_selection` to prepare any required models or statistics from training data.
3. Implement the scoring in `QuestionSelector.select` while preserving existing behavior.
4. If the strategy needs new inputs, update the selection calls in `adaptive_ssa.py` and `adaptive_dsa.py` to provide only permitted values.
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
pytest tests/integration/test_strategies.py -s
```

### Regression verification

Verify that existing simulation results remain unchanged between Git revisions. Set `BASE_REF` to the commit or branch to compare against:

```bash
BASE_REF=main
python scripts/check_regression.py --base "$BASE_REF" --head HEAD --output outputs/regression
```

By default, the script compares summary, fold-level, and respondent-level CSV outputs across SSA and DSA for all strategies, excluding computation-time columns. Strategies that the base revision does not implement are reported as `SKIP`. Both revisions use temporary Git worktrees and the same Python interpreter, input data, and experimental settings.

Use `--help` to view available options and specify a new output directory for each run.

## Reproducibility

The sample datasets are intended for functional testing. Reproducing published research results requires the corresponding research data, experimental settings, and dependency versions.

## License

MIT License
