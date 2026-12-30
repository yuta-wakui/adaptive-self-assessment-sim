# adaptive-self-assessment-sim

A machine learning-based simulation framework for adaptive self-assessment that aims to reduce the number of questions while maintaining assessment performance.

The framework sequentially selects checklist items, imputes unanswered items based on prediction confidence, and predicts the overall assessment. It supports research on educational assessment, questionnaire design, and adaptive self-assessment systems.

## Demo

Run an adaptive self-assessment simulation using the included sample data:

```bash
python scripts/run_adaptive_sim.py --mode dsa --config configs/config.yaml
```

The simulation reports:

- Average number of answered questions
- Question reduction rate
- Overall assessment prediction performance (accuracy and macro F1)
- Additional prediction, imputation, and computation-time metrics

The results, respondent-level logs, and experiment configuration can be saved for further analysis.

## Features

- Simulation of machine learning-based adaptive self-assessment.
- Support for Single Self-Assessment (SSA) and Dual Self-Assessment (DSA).
- Eight question selection strategies, including random selection, Max-Relevance, mRMR, and Information Gain.
- Sequential imputation of unanswered checklist items based on prediction confidence.
- Overall assessment prediction using actual and imputed responses.
- Reproducible evaluation using k-fold and Leave-One-Out cross-validation.
- Fold-level handling of rare overall assessment classes.
- YAML-based configuration of datasets, models, thresholds, and experimental settings.
- Comparison of question selection strategies, model parameters, and confidence thresholds.
- Comparison with non-adaptive assessment using all checklist responses.
- Multiple-seed evaluation and parallel execution of strategy comparisons.

## Installation

### Requirements

- Python 3.10 or later
- pip

### Setup

Clone the repository and create a virtual environment:

```bash
git clone https://github.com/yuta-wakui/adaptive-self-assessment-sim.git
cd adaptive-self-assessment-sim
python -m venv venv
```

Activate the virtual environment.

macOS / Linux:

```bash
source venv/bin/activate
```

Windows (Command Prompt):

```bat
venv\Scripts\activate.bat
```

Install the package:

```bash
python -m pip install -e .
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

To reproduce the experiments with the exact package versions they were run with, install from `requirements-lock.txt` instead. It was generated with Python 3.14.3 and also includes pytest and ipykernel (for the notebook):

```bash
python -m pip install -r requirements-lock.txt
python -m pip install --no-deps -e .
```

## Assessment modes

The framework supports two assessment modes.

| Mode | Description | Available assessment data |
| --- | --- | --- |
| `ssa` | Single Self-Assessment (SSA) | Current checklist responses |
| `dsa` | Dual Self-Assessment (DSA) | Previous checklist responses, previous overall assessment, and current checklist responses |

In DSA, previous assessment values are available throughout the simulation.

The objective in both modes is to reduce the number of current checklist items that respondents need to answer while maintaining overall assessment prediction performance.

## Simulation procedure

Adaptive self-assessment is simulated as follows:

1. Prepare question selection statistics or probability models using the training data of the current fold.
2. Select a question from the remaining unanswered checklist items.
3. Obtain the respondent's actual answer to the selected question.
4. Predict the values of the remaining unanswered items using the currently available responses.
5. Impute items whose prediction confidence meets the item imputation threshold (`RC`).
6. Repeat steps 2–5 until all checklist items are answered or imputed.
7. Predict the overall assessment using all available checklist responses.
8. Determine whether the overall prediction meets the overall assessment confidence threshold (`RI`).

Actual responses and adopted imputed values are treated as available responses in subsequent steps.

In DSA, previous assessment values are additionally used for item imputation and overall assessment prediction. They are also used by the Information Gain question selection strategies.

The overall assessment confidence threshold (`RI`) is used to identify high-confidence predictions for evaluation. It does not terminate question selection or item imputation.

## Usage

### 1. Configure the experiment

Use the included sample configuration at `configs/config.yaml` or copy [configs/template.yaml](configs/template.yaml) to create a custom configuration.

A configuration file contains dataset definitions for both SSA and DSA, together with model settings, question selection strategies, confidence thresholds, and cross-validation settings.

All simulation and comparison scripts require an explicit execution mode:

- `--mode ssa`
- `--mode dsa`

### 2. Run adaptive self-assessment

Run SSA:

```bash
python scripts/run_adaptive_sim.py --mode ssa --config configs/config.yaml
```

Run DSA:

```bash
python scripts/run_adaptive_sim.py --mode dsa --config configs/config.yaml
```

The simulation performs cross-validation and reports the results to the console.

Results and respondent-level logs are saved under `outputs/results/` and `outputs/logs/`, respectively, when enabled.

The effective experiment configuration is saved as a YAML file alongside the results, or alongside the logs when only logs are saved. The Git commit and dependency versions are recorded in the corresponding `*_environment.json` file.

A saved configuration can be reused through `--config`. The specified `--mode` must match the mode recorded in the saved configuration.

### 3. Run the non-adaptive baseline

Run SSA:

```bash
python scripts/run_non_adaptive_sim.py --mode ssa --config configs/config.yaml
```

Run DSA:

```bash
python scripts/run_non_adaptive_sim.py --mode dsa --config configs/config.yaml
```

The non-adaptive baseline predicts the overall assessment using all actual current checklist responses.

For DSA, previous assessment values are also included.

No question selection or item imputation is performed. The baseline provides a reference for evaluating the trade-off between question reduction and overall assessment prediction performance.

### 4. Prepare Matched datasets (optional)

To compare SSA and DSA on the same respondents, build the Matched datasets with
[notebooks/prepare_matched_datasets.ipynb](notebooks/prepare_matched_datasets.ipynb):

1. Open the notebook in Jupyter or VS Code, with a kernel from the environment set up above.
2. In the settings cell, set `DATASET_ID` and list every ability in `ABILITIES` with its
   experiment configuration and its DSA CSV file. The defaults process the public sample.
3. Run all cells.

The notebook imports the package from `src/` when it is not installed in the kernel.
Clear the outputs before committing the notebook, so that no data values are stored in it.

See [Matched datasets](#matched-datasets) for what the notebook builds and how to run
the simulation on the results.

## Simulation configuration

### Dataset placement

The framework uses CSV assessment datasets.

Files can be placed anywhere, but the `data/` directory is recommended.

See [data/README.md](data/README.md) for dataset documentation.

### Matched datasets

To measure the effect of past data, SSA and DSA can be run on the same respondents.
[notebooks/prepare_matched_datasets.ipynb](notebooks/prepare_matched_datasets.ipynb)
builds, for every ability listed in its settings, a Matched DSA and a Matched SSA from
the ability's DSA file, given by any path. By default it processes the public sample
(`configs/config.yaml` and `data/sample/dsa/dsa_data_sample.csv`). The outputs are written to
`data/matched/dsa/<dataset_id>/` and `data/matched/ssa/<dataset_id>/`:

- The Matched DSA keeps the DSA rows with no missing respondent ID, past or current
  overall score, or past or current checklist item. Values are never imputed.
- The Matched SSA holds the respondent ID, the current overall score and the current
  checklist items of the same rows, in the same order, under the DSA column names.

The column names come from the experiment configuration of each ability. The notebook
stops if a response value is not an integer in the valid range, and records the counts
of removed rows in `data/matched/<dataset_id>_summary.csv`.
Rare classes are still excluded inside each fold by the simulation.

Run both modes with one configuration whose `data.ssa` and `data.dsa` point at the
matched files, so that they share the splits, models and seed. For the sample:

```yaml
data:
  ssa:
    input_path: "data/matched/ssa/sample/sample.csv"
    overall_col: "current_overall_score"
    item_cols: ["current_item_1", "current_item_2", ...]
  dsa:
    input_path: "data/matched/dsa/sample/sample.csv"
cv:
  method: "loo"
```

### YAML parameters

| Section | Parameter | Type | Description |
| --- | --- | --- | --- |
| `data.common` | `skill_name` | string | Target skill name used in logs and results |
| | `id_col` | string | Respondent identifier column |
| | `ignore_items` | list[string] | Optional columns removed from the input data |
| | `min_class_ratio` | float or null | Minimum proportion of a current overall assessment class in the training data |
| | `merge_rare_classes.min_count` | int | Optional. Minimum number of respondents of a current overall assessment class; smaller classes are merged into an adjacent class |
| `data.ssa` | `input_path` | string | Path to the SSA CSV |
| | `overall_col` | string | Ground-truth overall assessment column |
| | `item_cols` | list[string] | Current checklist item columns |
| `data.dsa` | `input_path` | string | Path to the DSA CSV |
| | `past_overall_col` | string | Previous overall assessment column |
| | `past_item_cols` | list[string] | Previous checklist item columns |
| | `current_overall_col` | string | Current overall assessment column |
| | `current_item_cols` | list[string] | Current checklist item columns |
| `model.item_model` | `type` | string | Item imputation model: `logistic_regression` or `random_forest` |
| | `params` | dict | Optional model parameters |
| | `param_grid` | dict | Parameter grids for item model comparison |
| `model.overall_model` | `type` | string | Overall assessment model: `logistic_regression` or `random_forest` |
| | `params` | dict | Optional model parameters |
| | `param_grid` | dict | Parameter grids for overall model comparison |
| `thresholds` | `RC` | float | Confidence threshold for item imputation |
| | `RI` | float | Confidence threshold for overall assessment prediction |
| | `rc_grid` | list[float] | Item imputation thresholds for threshold comparison |
| | `ri_grid` | list[float] | Overall assessment confidence thresholds for threshold comparison |
| `cv` | `method` | string | `kfold` or `loo` |
| | `folds` | int | Number of folds for k-fold cross-validation |
| | `stratified` | bool | Whether to stratify k-fold splits |
| | `random_seed` | int | Random seed for experimental reproducibility |
| `question_selection` | `strategy` | string | Question selection strategy |
| | `information_gain` | dict | Settings for Information Gain probability models |
| `results` | `save_csv` | bool | Whether to save summary CSV results |
| | `output_dir` | string | Result output directory |
| | `timestamped` | bool | Whether to create timestamped result directories |
| | `filename_suffix` | string | Result filename suffix |
| | `save_fold_results` | bool | Whether to save per-fold results |
| `logging` | `save_logs` | bool | Whether to save respondent-level logs |
| | `log_dir` | string | Log output directory |
| | `timestamped` | bool | Whether to create timestamped log directories |

### Rare overall assessment classes

The sample configuration and template specify:

```yaml
data:
  common:
    min_class_ratio: 0.025
```

Classes whose proportion is below `min_class_ratio` in a fold's training data are removed from that training data.

The proportion of class $r$ is calculated as:

```math
p_r = \frac{n_r}{N_{\mathrm{train}}}
```

where:

- $n_r$ is the number of training respondents belonging to class $r$.
- $N_{\mathrm{train}}$ is the total number of training respondents before rare-class removal.

The following rules apply:

- Rare classes are identified independently in each fold using training data only.
- Only current overall assessment classes are considered.
- Previous DSA assessment classes are not used to determine rare classes.
- All test respondents are simulated and logged.
- Test respondents whose current overall assessment class is absent from the retained training data are excluded from performance evaluation.
- Evaluation eligibility is determined after prediction and does not affect question selection, item imputation, or overall assessment prediction.

The number of removed training respondents, retained classes, and excluded test respondents is recorded in the fold-level results.

Prediction performance, question reduction, imputation accuracy, and Information Gain diagnostics are calculated using evaluated respondents only. Computation-time statistics include all simulated respondents.

To disable rare-class removal and its associated evaluation filtering, omit `min_class_ratio` or set it to `null`:

```yaml
data:
  common:
    min_class_ratio: null
```

If fewer than two overall assessment classes remain in a fold's training data, the simulation stops with an error.

### Merging rare overall assessment classes

Instead of excluding them, small current overall assessment classes can be merged into an adjacent class. Merging is disabled unless it is configured:

```yaml
data:
  common:
    merge_rare_classes:
      min_count: 10
```

The following rules apply:

- Merging is decided once when the data are loaded, after rows with missing values are removed and before the cross-validation splits. It uses only the number of respondents in each class of all loaded rows, so every fold predicts the same classes.
- While a class has fewer than `min_count` respondents, the smallest such class (the lowest if several are equally small) is merged, and merging repeats until every class is large enough.
- A class at either end of the scale is merged into its inner neighbour.
- A class in the middle is merged into the smaller of its two neighbours. If both neighbours have the same size, it goes to the neighbour closer to the centre of the current range of classes, and to the lower neighbour if both are equally close.
- Merged respondents take the value of the class they are merged into.
- Previous DSA assessment classes are input features and are never merged.
- If merging would leave fewer than two classes, the simulation stops with an error.
- Rare-class removal (`min_class_ratio`) still applies after merging.

When merging is enabled, the results record `merged_classes` (for example `{"1": 2}`, or `{}` if no class was merged) and `class_counts_before_merge` as JSON strings.

Individual folds may contain no evaluated test respondents. However, if no evaluated respondents remain across all folds, the experiment stops with an error.

### Output settings

Omitted or `null` output settings use their defaults.

With timestamped output enabled, each run uses a newly reserved output directory. If a directory with the same timestamp already exists, a suffix such as `_2` or `_3` is appended.

With `timestamped: false`, the scripts check whether their output files already exist and stop before running the simulation if a conflict is found.

Change `filename_suffix` or the output directory to retain multiple untimestamped runs.

The untimestamped file check does not protect against concurrent runs writing to the same output files. Timestamped output is therefore recommended for experiments.

## Question selection strategies

Eight question selection strategies are supported by `question_selection.strategy`.

Let:

- $F$ be the full set of current checklist items.
- $A$ be the set of answered or confidently imputed items.
- $U = F \setminus A$ be the remaining unanswered and unimputed items.
- $Q_i$ be a candidate checklist item.
- $Y$ be the current overall assessment.
- $S$ be the set of items already selected while constructing an mRMR ranking.
- $I(X;Y)$ be the mutual information between $X$ and $Y$.

| `strategy` | Method | Score | Selection behavior |
| --- | --- | --- | --- |
| `random` | Random | ― | Uniform random selection from $U$ |
| `rubric_based_maxrev` | Rubric-Based Max-Relevance | $I(Q_i;Y)$ | Fixed order within each fold |
| `rubric_based_mrmr` | Rubric-Based mRMR | $I(Q_i;Y)-\frac{1}{\vert S\vert}\sum_{Q_j\in S}I(Q_i;Q_j)$ | Fixed order within each fold |
| `inter_item_relevance_all` | Inter-Item Relevance (All) | $\frac{1}{\vert F\vert-1}\sum_{Q_j\in F\setminus\{Q_i\}}I(Q_i;Q_j)$ | Fixed order within each fold |
| `inter_item_relevance_unanswered` | Inter-Item Relevance (Unanswered) | $\frac{1}{\vert U\vert-1}\sum_{Q_j\in U\setminus\{Q_i\}}I(Q_i;Q_j)$ | Adapts to $U$ |
| `inter_item_mrmr_unanswered` | Inter-Item mRMR (Unanswered) | $\frac{1}{\vert U\vert-1}\sum_{Q_j\in U\setminus\{Q_i\}}I(Q_i;Q_j)-\frac{1}{\vert A\vert}\sum_{Q_j\in A}I(Q_i;Q_j)$ | Adapts to $A$ and $U$ |
| `rubric_based_ig` | Rubric-Based Information Gain | Expected entropy reduction of $Y$ | Adapts to available response values |
| `inter_item_ig_unanswered` | Inter-Item Information Gain (Unanswered) | Mean expected entropy reduction of the other items in $U$ | Adapts to available response values |

All mutual information statistics are estimated using only the training data of the current fold.

Mutual information is calculated for discrete variables and expressed in nats.

The following conventions apply:

- The redundancy term is omitted when $S$ or $A$ is empty.
- When only one candidate remains, it is selected directly without further scoring.
- Ties between deterministic candidate scores are resolved using the configured item order.

### Fixed-order strategies

The following strategies determine a fixed question order once per fold:

- `rubric_based_maxrev`
- `rubric_based_mrmr`
- `inter_item_relevance_all`

Their rankings are shared by all respondents within the same fold.

### Set-adaptive strategies

The following strategies recompute candidate scores at each selection step:

- `inter_item_relevance_unanswered`
- `inter_item_mrmr_unanswered`

These strategies depend on the membership of the answered and unanswered item sets, but not on the respondents' actual answer values.

### Value-adaptive strategies

The following Information Gain strategies recompute candidate scores based on available response values:

- `rubric_based_ig`
- `inter_item_ig_unanswered`

Available values include:

- Actual current checklist responses.
- Adopted imputed current checklist responses.
- Previous checklist responses and overall assessment in DSA.

The true values of unanswered or imputed current items and the current ground-truth overall assessment are never used for question selection.

### Information Gain

Information Gain estimates the expected reduction in uncertainty obtained by asking a candidate question.

Let $K$ denote the currently available assessment values.

For Rubric-Based Information Gain:

```math
\widehat{\mathrm{IG}}(Q_i;Y\mid K)
=
\widehat{H}(Y\mid K)
-
\sum_v
\widehat{P}(Q_i=v\mid K)
\widehat{H}(Y\mid K,Q_i=v)
```

For Inter-Item Information Gain (Unanswered):

```math
\widehat{\mathrm{IG}}_{\mathrm{items}}(Q_i\mid K)
=
\frac{1}{|U|-1}
\sum_{Q_j\in U\setminus\{Q_i\}}
\widehat{\mathrm{IG}}(Q_i;Q_j\mid K)
```

where $v$ ranges over the response classes of the candidate item observed in the training data.

Entropy and Information Gain scores are expressed in bits.

Conditional probabilities are estimated using dedicated logistic regression models fitted on masked training data.

The probability estimation procedure has the following properties:

- One probability model is fitted for each current checklist item and the current overall assessment.
- The prediction target is excluded from its own input features.
- Current checklist features are masked during training to represent partially available responses.
- Mask indicators distinguish unavailable responses from observed zero-valued responses.
- Previous DSA assessment values are always available and are not masked.
- Augmented training samples are weighted to preserve the total weight of each original training row.
- The models are fitted once per fold using training data only.

Information Gain settings can be specified as follows:

```yaml
question_selection:
  strategy: rubric_based_ig
  information_gain:
    masks_per_row: 8
    model_params:
      C: 1.0
      max_iter: 5000
```

`masks_per_row` specifies the number of additional randomly sampled intermediate masks per training row.

Empty and full masks are also included whenever distinct.

The probability models used for Information Gain are separate from the models used for item imputation and overall assessment prediction.

Because Information Gain is estimated from independently predicted conditional distributions, the estimated scores may be negative even though theoretical conditional mutual information is nonnegative.

Negative scores are retained without clipping. The candidate with the highest estimated score is selected even when all candidate scores are negative.

Respondent-level logs for Information Gain strategies include `ig_*` diagnostic fields.

## Experiment comparisons

### Compare question selection strategies

Use `scripts/cmp_strategies.py` to compare question selection strategies under controlled experimental conditions:

```bash
python scripts/cmp_strategies.py --mode dsa --configs configs/config.yaml
```

By default, all eight question selection strategies are evaluated.

Within each seed, the strategies share the same:

- Dataset
- Cross-validation splits
- Rare-class removal settings
- Evaluated respondents
- Prediction models
- Confidence thresholds

To compare only selected strategies:

```bash
python scripts/cmp_strategies.py \
  --mode dsa \
  --configs configs/config.yaml \
  --strategies random rubric_based_maxrev rubric_based_mrmr
```

Multiple skill configurations can be supplied through `--configs`.

To include the non-adaptive baseline:

```bash
python scripts/cmp_strategies.py \
  --mode dsa \
  --configs configs/config.yaml \
  --include_baseline
```

The non-adaptive baseline is identified as `all_items` in the strategy comparison results.

Per-skill and combined comparison tables are saved under:

```text
outputs/results/cmp_strategies/<timestamp>/
```

Respondent-level logs are saved under the configured log directory.

Use `--no_user_logs` to disable respondent-level log saving.

### Multiple-seed evaluation

Use `--seeds` to evaluate strategies across multiple random seeds.

Use `--jobs` to execute evaluations in parallel.

```bash
python scripts/cmp_strategies.py \
  --mode dsa \
  --configs configs/config.yaml \
  --include_baseline \
  --seeds 42 43 44 45 46 \
  --jobs 2
```

Each supplied seed replaces `cv.random_seed` for all strategies and the baseline.

The seed controls:

- K-fold cross-validation splits.
- Respondent-specific random question selection.
- Random states of item imputation and overall assessment models.
- Mask sampling and model fitting for Information Gain.

Leave-One-Out cross-validation splits do not depend on the seed.

With LOO, deterministic logistic regression settings, and a strategy other than random selection or Information Gain, changing the seed is expected to produce the same prediction results.

The standard deviation across seeds describes variation caused by the experimental random processes applied to the same dataset. It does not measure variation obtained by sampling new respondents.

### Multiple-seed results

Per-seed results are saved in `seed<seed>/` directories.

The summary files include:

- Mean performance across seeds.
- Sample standard deviation across seeds.
- Number of seeds with defined metric values.
- Skill-level and overall results.
- Paired differences from random question selection.
- Performance loss relative to the non-adaptive baseline, when included.

The `seed_summary_*.csv` files contain the mean, standard deviation, and number of valid seeds for each metric.

Overall results are calculated by averaging the skills within each seed and then aggregating across seeds.

The `seed_summary_overall_by_seed.csv` file records the skill-level means aggregated within each seed, together with the number of skills used for each metric.

In `seed_summary_overall.csv`, `<metric>_min_num_skills` indicates the minimum number of skills with a defined metric value across seeds.

Undefined metrics remain missing and are not treated as zero.

The `difference_*` tables report paired differences from random question selection:

```math
\Delta_{\mathrm{random}}
= M_{\mathrm{strategy}} - M_{\mathrm{random}}
```

The `loss_*` tables report performance loss relative to the non-adaptive baseline:

```math
L_{\mathrm{baseline}}
= M_{\mathrm{all\_items}} - M_{\mathrm{strategy}}
```

where $M$ denotes the corresponding evaluation metric for the same skill and seed.

The summary procedure validates that the required conditions and metric columns are present, that strategy records are not duplicated, and that metric values are finite or missing.

### Run a full experiment grid

Use `scripts/run_experiment_grid.py` to run every combination of mode, skill configuration, random seed, RC threshold and strategy in one resumable run:

```bash
python scripts/run_experiment_grid.py \
  --modes ssa dsa \
  --configs configs/soft_skills/0[1-8]_*.yaml \
  --cv ssa=kfold:5 dsa=loo \
  --rc 0.70 0.80 0.90 \
  --seeds 42 43 44 45 46 \
  --include_baseline \
  --jobs 1
```

| Option | Description |
|---|---|
| `--modes` | Modes to run (`ssa`, `dsa` or both); required |
| `--configs` | Skill configuration files (default: `configs/soft_skills/*.yaml`) |
| `--strategies` | Strategies to compare (default: all implemented strategies) |
| `--seeds` | Values replacing `cv.random_seed` (default: the configured seed) |
| `--rc` | Values replacing `thresholds.RC` (default: the configured RC) |
| `--cv` | CV per mode, replacing `cv.method` and `cv.folds`: `MODE=loo` or `MODE=kfold:FOLDS` (default: the configured CV) |
| `--include_baseline` | Also evaluate the full-item baseline |
| `--jobs` | Number of parallel processes (default 1) |
| `--outdir` | Base output directory (default: `outputs/results/experiment_grid`) |
| `--resume RUN_DIR` | Resume an interrupted run |

Each evaluation is the same as in `cmp_strategies.py`: only the strategy, seed, RC and CV settings replace those of the configuration. The full-item baseline does not depend on RC, so it is evaluated once per mode, skill and seed and compared with the strategies at every RC value. RI is not varied, because it affects only the metrics over the confidence threshold; they can be recomputed from the respondent-level logs.

Outputs are saved in a timestamped run directory:

```text
outputs/results/experiment_grid/<timestamp>/
├── run_spec.json          # settings, config file hashes and code revision
├── input_sha256.json      # hashes of the input data
├── configs/               # configuration of each mode and skill, with the CV override
├── tasks/                 # one result file per finished evaluation
├── logs/<mode>/user_logs_strategies/seed<seed>/<rc label>/
├── results.csv            # one row per mode, skill, seed, RC and strategy
└── seed_summary_*.csv     # the tables of cmp_strategies.py, with an "rc" column
```

The `rc` column is empty for the baseline. Its logs are saved under `baseline/`, and those of the strategies under `rc<value>/`, such as `rc0.8/`. The seed summaries are written when every evaluation has finished.

Each result is saved as soon as its evaluation finishes. If a run is interrupted, resume it with the settings it was started with:

```bash
python scripts/run_experiment_grid.py --resume outputs/results/experiment_grid/<timestamp>
```

Only unfinished evaluations are run. `--jobs` may be changed when resuming; other settings may not. The run is refused if a configuration file, the input data, the code revision, the uncommitted changes to `src/` or `scripts/` (compared by a hash of their content) or the package versions differ from those at the start.

### Compare confidence thresholds

Use `scripts/cmp_thresholds.py` to compare confidence thresholds specified in `thresholds.rc_grid` and `thresholds.ri_grid`.

For example:

```yaml
thresholds:
  RC: 0.90
  RI: 0.70

  rc_grid: [0.80, 0.85, 0.90, 0.95]
  ri_grid: [0.60, 0.70, 0.80, 0.90]
```

Run the comparison:

```bash
python scripts/cmp_thresholds.py --mode dsa --config configs/config.yaml
```

The simulation is executed once for each RC value.

Since RI does not affect question selection, item imputation, or overall assessment predictions, the RI-specific metrics are recomputed from the respondent-level logs without repeating the simulation.

The output columns include:

- `acc_ri*`: accuracy among high-confidence predictions.
- `f1_ri*`: macro F1 among high-confidence predictions.
- `cov_ri*`: proportion of evaluated respondents with high-confidence predictions.

For example, `acc_ri0p70` represents accuracy among evaluated respondents whose overall assessment prediction confidence is at least 0.70.

In the saved respondent-level logs, `is_confident` refers to the configured `RI`, recorded in `RI_THRESHOLD`, rather than each value in the RI grid.

If a threshold grid is omitted or set to `null`, the corresponding configured threshold is used.

### Compare model parameters

Use `scripts/cmp_params.py` to compare item imputation and overall assessment model parameters.

For example:

```yaml
model:
  item_model:
    type: logistic_regression
    params:
      max_iter: 5000
    param_grid:
      logistic_regression:
        C: [0.1, 1.0, 10.0]

  overall_model:
    type: logistic_regression
    params:
      max_iter: 5000
    param_grid:
      logistic_regression:
        C: [0.1, 1.0, 10.0]
```

Run the comparison:

```bash
python scripts/cmp_params.py --mode dsa --config configs/config.yaml
```

The script evaluates the Cartesian product of the item model and overall model parameter combinations.

Model types, cross-validation splits, question selection strategy, Information Gain settings, and confidence thresholds remain fixed.

Parameter grid values override the corresponding configured model parameters.

The `item_params` and `overall_params` columns record the parameters passed to the estimators in JSON format, excluding defaults applied internally by scikit-learn.

Information Gain probability model parameters are not included in this parameter grid comparison.

When parameter comparison is used for model selection, independent evaluation or nested cross-validation is recommended to avoid optimistic performance estimates.

## Evaluation metrics

### Prediction performance

| Metric | Description |
| --- | --- |
| `accuracy_all` | Accuracy across all evaluated respondents |
| `f1_macro_all` | Macro-averaged F1 score across all evaluated respondents |
| `accuracy_over_threshold` | Accuracy among evaluated respondents whose prediction confidence meets RI |
| `f1_macro_over_threshold` | Macro-averaged F1 score among evaluated respondents whose prediction confidence meets RI |
| `coverage_over_threshold` | Proportion of evaluated respondents whose prediction confidence meets RI |

A prediction is considered high-confidence when its confidence is greater than or equal to RI.

Macro F1 is calculated using the classes present in the ground-truth or predicted labels of the corresponding evaluation subset.

Consequently, the classes included in the macro average may differ between all evaluated respondents and the high-confidence subset.

If no evaluated predictions meet RI, coverage is zero and the corresponding accuracy and macro F1 are undefined.

### Question reduction

| Metric | Description |
| --- | --- |
| `total_questions` | Total number of current checklist items |
| `avg_answered_questions` | Average number of items actually answered |
| `avg_reduction_rate` | Average proportion of checklist items omitted through imputation |
| `pooled_complement_accuracy` | Accuracy across all imputed item predictions |

The question reduction rate is defined as:

```math
\mathrm{RR}
= 1-\frac{N_{\mathrm{answered}}}{N_{\mathrm{total}}}
```

Pooled imputation accuracy is defined as:

```math
\mathrm{CA}
= \frac{N_{\mathrm{correctly\ imputed}}}{N_{\mathrm{imputed}}}
```

If no items are imputed, pooled imputation accuracy is undefined.

### Cross-validation aggregation

All simulation and comparison scripts support:

- K-fold cross-validation (`kfold`)
- Leave-One-Out cross-validation (`loo`)

Summary prediction metrics are computed by pooling the out-of-fold predictions of evaluated respondents across all folds.

This applies to both k-fold and LOO cross-validation.

Fold-level metrics are retained for reference and are not averaged to calculate summary accuracy or macro F1.

Question reduction, pooled imputation accuracy, and Information Gain diagnostics are also aggregated across evaluated respondents.

### Computation time

The framework records computation-time statistics including:

| Metric | Description |
| --- | --- |
| `elapsed_sec` | Elapsed execution time |
| `avg_response_time` | Average simulation time per respondent |
| `avg_selection_time` | Average time spent selecting questions per respondent |
| `avg_prediction_time` | Average remaining simulation time after excluding model fitting and question selection |
| `fit_time_per_fold` | Average predictive model fitting time per fold |
| `selection_preparation_time` | Time spent preparing fold-specific question selection resources |

Computation-time statistics include all simulated respondents, including those excluded from performance evaluation.

Predictive models are cached within each fold. Model fitting may therefore be performed when a model is first required and reused for subsequent respondents.

Question selection preparation includes the construction of fixed rankings, mutual information matrices, or Information Gain probability models, depending on the strategy.

Parallel evaluations compete for computational resources. For controlled computation-time comparisons between strategies, use:

```bash
--jobs 1
```

The `jobs` column records the parallel execution setting.

## Code structure and extension points

| Module | Responsibility |
| --- | --- |
| `scripts/run_adaptive_sim.py` | Adaptive self-assessment experiment execution |
| `scripts/run_non_adaptive_sim.py` | Non-adaptive baseline experiment execution |
| `scripts/cmp_strategies.py` | Question selection strategy comparison |
| `scripts/cmp_thresholds.py` | Confidence threshold comparison |
| `scripts/cmp_params.py` | Model parameter comparison |
| `notebooks/prepare_matched_datasets.ipynb` | Matched SSA and Matched DSA dataset preparation |
| `simulation/adaptive_ssa.py` | Adaptive simulation for SSA |
| `simulation/adaptive_dsa.py` | Adaptive simulation for DSA |
| `simulation/non_adaptive_ssa.py` | Non-adaptive baseline for SSA |
| `simulation/non_adaptive_dsa.py` | Non-adaptive baseline for DSA |
| `simulation/config.py` | Configuration loading and validation |
| `simulation/preprocessing.py` | Fold-level handling of rare overall assessment classes |
| `simulation/metrics.py` | Metric calculation and aggregation |
| `simulation/experiment.py` | Data loading, cross-validation, and shared experiment management |
| `components/selector.py` | Question selection strategies and fold-specific preparation |
| `components/information_gain.py` | Entropy, Information Gain scores, and diagnostics |
| `components/probability_estimator.py` | Masked conditional probability models for Information Gain |
| `components/predictor.py` | Item imputation and overall assessment prediction |
| `components/model_store.py` | Trained model caching |
| `components/rng.py` | Reproducible respondent-specific and fold-specific random seeds |
| `tests/unit/` | Unit tests |
| `tests/integration/` | Integration tests |

The `simulation/` and `components/` modules are located under `src/adaptive_self_assessment/`.

### Adding a question selection strategy

The `QuestionSelector.select()` method receives:

- `C`: Remaining unanswered and unimputed checklist items.
- `A`: Names of answered or imputed items.
- `known`: Available current response values.
- `past`: Previous assessment values in DSA.

The shared `prepare_selection()` function prepares the required rankings, mutual information matrices, or probability models using training data only.

To implement a new question selection strategy:

1. Add a new value to `SelectionStrategy`.
2. Extend `prepare_selection()` to prepare the required fold-specific statistics or models.
3. Implement the selection algorithm in `QuestionSelector`.
4. Update the SSA and DSA simulation calls if additional inputs are required.
5. Add unit and integration tests.
6. Compare the new strategy with existing strategies under controlled experimental conditions.

### Data leakage prevention

All data-dependent question selection statistics, probability estimation models, and prediction models must be fitted using only the training data of the current fold.

The question selector must not receive:

- True values of unanswered current checklist items.
- True values of imputed current checklist items.
- The current ground-truth overall assessment.

Actual test responses are revealed to the simulation only when their corresponding questions are selected.

The true values of imputed items are used only to evaluate imputation accuracy.

Previous DSA assessment values are permitted inputs because they are available before the current assessment begins.

## Testing

Install the development dependencies:

```bash
python -m pip install -e ".[dev]"
```

Run all unit and integration tests:

```bash
python -m pytest
```

Run the tests with concise output:

```bash
python -m pytest -q
```

Show captured output:

```bash
python -m pytest -s
```

Run unit tests only:

```bash
python -m pytest tests/unit/
```

Run integration tests only:

```bash
python -m pytest tests/integration/
```

Run selected tests:

```bash
python -m pytest tests/unit/test_selector.py
python -m pytest tests/integration/test_strategies.py
```

The test suite covers:

- Configuration loading and validation.
- Question selection algorithms.
- Conditional probability estimation.
- Information Gain calculation and diagnostics.
- Reproducibility.
- Model prediction and caching.
- Rare-class removal and evaluation eligibility.
- Prediction metrics and aggregation.
- SSA and DSA simulation procedures.
- K-fold and Leave-One-Out cross-validation.
- Experiment comparison scripts.
- Result persistence and overwrite prevention.

## Reproducibility

The included sample datasets are intended for functional testing and demonstration.

Reproducing published research results requires the corresponding research datasets, experimental configurations, source code revision, and dependency versions.

For reproducible experiments, retain:

- The input dataset or its version identifier.
- The effective experiment configuration.
- The Git commit identifier.
- The Python and dependency versions.
- Cross-validation settings and random seeds.
- Summary results and respondent-level logs.

The saved experiment configuration and environment information support reproducibility, but do not replace access to the original research data.

## License

This project is licensed under the MIT License.

See [LICENSE](LICENSE) for details.