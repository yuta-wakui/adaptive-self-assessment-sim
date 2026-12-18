# Verification before the main experiments

This directory holds the scripts used for the final verification before the
main experiments, and the record of that verification. The scripts use only
the sample data in `data/sample/` and the sample configuration
`configs/config.yaml`. Write their outputs under `outputs/verification/`,
which Git ignores.

## Scripts

| Script | What it checks |
|---|---|
| `check_selection.py` | For all eight strategies in SSA and DSA: each question is chosen from the items neither answered nor imputed, imputed items are treated as known, the chosen items are those logged, and changing the true values of the items a respondent never answered changes neither the questions, the imputed values, the prediction nor its confidence |
| `check_cv.py` | For SSA/DSA x k-fold/LOO, all eight strategies and the non-adaptive baseline with seeds 1 and 2: every condition shares the folds and the evaluated respondents, and accuracy, macro F1, coverage, accuracy over the threshold, the reduction rate and the pooled imputation accuracy recomputed from the respondent logs match the results |
| `run_sample_scripts.py` | Runs all five experiment scripts on the sample data (56 runs) for one checkout, for regression checks |
| `compare_outputs.py` | Compares the CSV outputs of two `run_sample_scripts.py` runs, ignoring computation times and paths |

## Commands

Run from the repository root. The regression check needs a checkout of the
earlier revision; a temporary Git worktree avoids switching branches.

```bash
python -m pytest -q
python scripts/verification/check_selection.py
python scripts/verification/check_cv.py outputs/verification/cv

git worktree add outputs/verification/wt_7cfb1bb 7cfb1bb
python scripts/verification/run_sample_scripts.py outputs/verification/wt_7cfb1bb outputs/verification/before
python scripts/verification/run_sample_scripts.py . outputs/verification/after
python scripts/verification/compare_outputs.py outputs/verification/before outputs/verification/after
git worktree remove outputs/verification/wt_7cfb1bb
```

`check_cv.py` and `run_sample_scripts.py` refuse an output directory that
already exists. The checks are independent; run them one at a time to limit
memory use.

## Record of 2026-12-19

Environment: Python 3.12.1, scikit-learn 1.5.0, pytest 9.0.0, macOS.

### Revisions

- Verified code: `4e176bf` (fix: make experiment scripts safe to aggregate,
  record and save results). The later commits `10b8ff2`, `4dfb8d7` and
  `8033740` add these scripts and change `.gitignore` and `pyproject.toml`
  only.
- Regression baseline: `7cfb1bb`, the revision before the final script review.

### Test suite

`python -m pytest -q` at `4e176bf`: 612 tests, 610 passed, 0 failed,
2 skipped, in 6 min 35 s.

- Skipped: `tests/integration/test_strategies.py:209` for the two DSA IG
  strategies. DSA IG conditions the first question on the past assessment, so
  the check that deterministic strategies share their first item does not
  apply.
- Warnings: a scikit-learn `UserWarning` (a class with two members split
  into three folds), intended in
  `test_metrics_pool_folds_with_different_numbers_of_evaluated_respondents`;
  and an `argparse` `UserWarning` printed by pytest 9.0.0 on Python 3.12.1
  at start-up, unrelated to this project.

### Verification scripts

- `check_selection.py`: no failure for any of the 16 strategy and mode
  combinations; 16 to 72 unanswered true values were changed per combination.
- `check_cv.py`: no problem in SSA/DSA x k-fold (2 folds) / LOO (20 and 17
  folds), 18 rows each. No respondent was excluded by the minimum class ratio
  in these subsets.

### Regression

`run_sample_scripts.py` at `7cfb1bb` and at `4e176bf`: 56 runs each, none
failed. `compare_outputs.py` compared 442 CSV files; every file was matched
and no column was removed. All predictions and metric values agree; the only
columns whose values differ are `item_params` and `overall_params`. The added
columns are `cv_seed`, `jobs`, `num_skills`, `<metric>_num_seeds` and
`<metric>_min_num_skills` for the summary metrics, and the mean, standard
deviation and counts of the six computation times. Only the second run has
the three `seed_summary_*overall_by_seed.csv` files.

`check_selection.py` and `check_cv.py` were run again from this directory
with the same results.

The intended changes between the two revisions are the added columns
(`cv_seed`, `jobs`, per-metric counts of seeds and skills, computation time
summaries), the recording of `item_params` and `overall_params` as the full
estimator parameters in JSON, and the per-seed summaries
(`seed_summary_*overall_by_seed.csv`). Changes of the research specification
made before `7cfb1bb`, such as metrics pooled over folds, are verified against
the current specification by the test suite, not against older outputs.

### Not verified

- Runs on the data for the main experiments, and their run time and memory
  use.
- Runs without evaluated respondents occurring naturally; they were produced
  by marking respondents as not evaluated.
- Exclusion by the minimum class ratio in `check_cv.py`; it is covered by the
  test suite and by part of the regression runs.
- Agreement of sequential and parallel runs beyond SSA with two jobs.
- Whether the measured computation times are plausible.
- Overwrite protection between untimestamped runs started at the same time
  (documented as not provided).
- Other Python and scikit-learn versions.
