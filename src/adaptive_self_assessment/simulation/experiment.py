"""Shared cross-validation workflow for the simulation scripts.

Copyright (c) 2026 Yuta Wakui
Licensed under the MIT License.
"""

import json
import os
import platform
import subprocess
import warnings
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from importlib import metadata
from itertools import count
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import KFold, LeaveOneOut, StratifiedKFold

from adaptive_self_assessment.components.selector import IG_STRATEGIES
from adaptive_self_assessment.simulation.adaptive_dsa import run_dsa_simulation
from adaptive_self_assessment.simulation.adaptive_ssa import run_ssa_simulation
from adaptive_self_assessment.simulation.config import (
    MODES,
    AppConfig,
    load_app_config,
)
from adaptive_self_assessment.simulation.metrics import (
    summarize_ig_diagnostics,
    summarize_log_stats,
    select_evaluated,
    summarize_prediction_metrics,
)
from adaptive_self_assessment.simulation.non_adaptive_dsa import (
    run_non_adaptive_dsa_simulation,
)
from adaptive_self_assessment.simulation.non_adaptive_ssa import (
    run_non_adaptive_ssa_simulation,
)
from adaptive_self_assessment.simulation.preprocessing import (
    merge_rare_classes,
    remove_missing_rows,
)

# Libraries that can affect numerical results.
RECORDED_PACKAGES = ("numpy", "pandas", "scikit-learn", "scipy")


@dataclass(frozen=True)
class Experiment:
    """Data and fixed cross-validation splits for one configuration.

    Attributes
    ----------
    app : AppConfig
        Validated configuration.
    mode : str
        "ssa" or "dsa".
    input_path : str
        Path to the assessment data.
    df : pd.DataFrame
        Assessment data without the ignored columns and without rows that have
        a missing value in a used column, with rare overall score classes merged
        if configured.
    dropped_cols : List[str]
        Ignored columns removed from the data.
    num_rows_loaded : int
        Number of rows in the input file.
    removed_missing_ids : List[Any]
        Respondent IDs of the rows removed for missing values, in file order.
    num_items : int
        Number of current checklist items.
    splits : List[Tuple[np.ndarray, np.ndarray]]
        Training and test row positions of each fold.
    class_merge : Dict[str, Any]
        Class sizes before and after merging rare overall score classes and the
        merged classes, from merge_rare_classes; empty if merging is disabled.
    """

    app: AppConfig
    mode: str
    input_path: str
    df: pd.DataFrame
    dropped_cols: List[str]
    num_rows_loaded: int
    removed_missing_ids: List[Any]
    num_items: int
    splits: List[Tuple[np.ndarray, np.ndarray]]
    class_merge: Dict[str, Any]


@dataclass(frozen=True)
class CVResult:
    """Outputs of one cross-validation run.

    Attributes
    ----------
    folds : pd.DataFrame
        One row of simulation results per fold.
    logs : pd.DataFrame
        Respondent logs of all folds.
    """

    folds: pd.DataFrame
    logs: pd.DataFrame


def load_config(path: str) -> Dict[str, Any]:
    """Load a YAML configuration mapping.

    Parameters
    ----------
    path : str
        Path to the configuration file.

    Returns
    -------
    Dict[str, Any]
        Configuration mapping.

    Raises
    ------
    ValueError
        If the YAML root is not a mapping.
    """
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError("Configuration must be a YAML mapping.")
    return cfg


def load_experiment(cfg: Dict[str, Any]) -> Experiment:
    """Validate the configuration, load its data and fix the CV splits.

    The splits depend only on the data and the CV settings, so conditions that
    share an experiment are compared on identical folds.

    Parameters
    ----------
    cfg : Dict[str, Any]
        Application configuration.

    Returns
    -------
    Experiment
        Data and splits for the configured mode.

    Rows with a missing value in any used column (the respondent ID, the
    overall scores and the checklist items of the mode) are removed before the
    splits. Ignored columns are dropped first, so they never remove a row.
    Rare classes of the overall score to predict are then merged into an
    adjacent class if data.common.merge_rare_classes is set, also before the
    splits, so every fold predicts the same classes.

    Raises
    ------
    ValueError
        If the configuration, the mode, the data path or the label is invalid,
        a used column is missing from the data, or no rows remain.
    """
    app = load_app_config(cfg)
    if "mode" not in cfg:
        raise ValueError("The execution mode is not set; pass --mode ssa or --mode dsa.")
    mode = str(cfg["mode"]).lower()
    if mode not in MODES:
        raise ValueError(f"Unsupported mode: {mode} (expected one of {MODES})")

    id_col = app.common_data.id_col
    if mode == "ssa":
        input_path = app.ssa_data.input_path
        overall_col, item_cols = app.ssa_data.overall_col, app.ssa_data.item_cols
        used_cols = [id_col, overall_col, *item_cols]
    else:
        dsa = app.dsa_data
        input_path = dsa.input_path
        overall_col = dsa.current_overall_col
        item_cols = dsa.current_item_cols
        used_cols = [
            id_col, dsa.past_overall_col, overall_col,
            *dsa.past_item_cols, *item_cols,
        ]
    if not input_path or not os.path.exists(input_path):
        raise ValueError(f"Input path does not exist: {input_path}")

    df = pd.read_csv(input_path)
    dropped_cols = [c for c in app.common_data.ignore_items if c in df.columns]
    df = df.drop(columns=dropped_cols)
    if overall_col not in df.columns:
        raise ValueError(f"Label column '{overall_col}' not found in {input_path}")
    num_rows_loaded = len(df)
    df, removed = remove_missing_rows(df, used_cols)
    df, class_merge = merge_rare_classes(df, overall_col, app.common_data.merge_min_count)

    cv = app.cv
    y = None
    if cv.method == "loo":
        splitter = LeaveOneOut()
    elif cv.stratified:
        splitter = StratifiedKFold(cv.folds, shuffle=True, random_state=cv.random_seed)
        y = df[overall_col].astype(int).values
    else:
        splitter = KFold(cv.folds, shuffle=True, random_state=cv.random_seed)

    return Experiment(
        app=app,
        mode=mode,
        input_path=input_path,
        df=df,
        dropped_cols=dropped_cols,
        num_rows_loaded=num_rows_loaded,
        removed_missing_ids=removed[id_col].tolist(),
        num_items=len(item_cols),
        splits=list(splitter.split(df, y)),
        class_merge=class_merge,
    )


def validate_condition(experiment: Experiment, cfg: Dict[str, Any]) -> None:
    """Require a run configuration to share the experiment's data and splits.

    Conditions compared on one experiment may differ in the question selection
    strategy, thresholds and models, but not in the mode, the data, the columns,
    the rare-class rule or the CV settings, which define the folds and the
    evaluated respondents.

    Raises
    ------
    ValueError
        If any of these settings differs from those of the experiment.
    """
    mode = str(cfg.get("mode", "")).lower()
    if mode != experiment.mode:
        raise ValueError(
            f"The configuration mode '{mode}' differs from the experiment mode "
            f"'{experiment.mode}'."
        )
    app, base = load_app_config(cfg), experiment.app
    data = "ssa_data" if mode == "ssa" else "dsa_data"
    checks = {
        f"data.{mode}": (getattr(app, data), getattr(base, data)),
        "data.common.id_col": (app.common_data.id_col, base.common_data.id_col),
        "data.common.ignore_items": (
            app.common_data.ignore_items, base.common_data.ignore_items
        ),
        "data.common.min_class_ratio": (
            app.common_data.min_class_ratio, base.common_data.min_class_ratio
        ),
        "data.common.merge_rare_classes": (
            app.common_data.merge_min_count, base.common_data.merge_min_count
        ),
        "cv": (app.cv, base.cv),
    }
    differing = [name for name, (run, fixed) in checks.items() if run != fixed]
    if differing:
        raise ValueError(
            f"The configuration differs from the experiment in {differing}; "
            "load a new experiment for different data or CV settings."
        )


def run_cross_validation(
    experiment: Experiment,
    cfg: Dict[str, Any],
    adaptive: bool = True,
    show_progress: bool = False,
) -> CVResult:
    """Run the simulation on every fold of an experiment.

    Parameters
    ----------
    experiment : Experiment
        Data and fixed splits.
    cfg : Dict[str, Any]
        Configuration of the condition to run. Its data and CV settings must be
        those of the experiment.
    adaptive : bool
        Whether to run adaptive assessment instead of the full-item baseline.
    show_progress : bool
        Whether to print each fold as it starts.

    Returns
    -------
    CVResult
        Fold results and respondent logs.

    Raises
    ------
    ValueError
        If cfg does not share the experiment's data and CV settings.
    """
    validate_condition(experiment, cfg)
    if experiment.mode == "ssa":
        simulate = run_ssa_simulation if adaptive else run_non_adaptive_ssa_simulation
    else:
        simulate = run_dsa_simulation if adaptive else run_non_adaptive_dsa_simulation

    label = "LOO" if experiment.app.cv.method == "loo" else "Fold"
    fold_results: List[Dict[str, Any]] = []
    all_logs: List[pd.DataFrame] = []
    for fold, (train_idx, test_idx) in enumerate(experiment.splits):
        if show_progress:
            print(f"---- {label} {fold + 1}/{len(experiment.splits)} ----")
        result, logs = simulate(
            train_df=experiment.df.iloc[train_idx].copy(),
            test_df=experiment.df.iloc[test_idx].copy(),
            cfg=cfg,
            fold=fold,
        )
        fold_results.append({
            **result,
            "fold": fold,
            "cv_seed": experiment.app.cv.random_seed,
            "mode": experiment.mode,
            "csv_path": experiment.input_path,
            "num_rows_loaded": experiment.num_rows_loaded,
            "num_rows_removed_missing": len(experiment.removed_missing_ids),
            **merge_columns(experiment),
        })
        all_logs.append(logs)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        logs_df = pd.concat(all_logs, ignore_index=True)
    return CVResult(folds=pd.DataFrame(fold_results), logs=logs_df)


def merge_columns(experiment: Experiment) -> Dict[str, Any]:
    """Return the class merge as JSON result columns, or {} if merging is disabled.

    merged_classes maps each merged original class to the class it now belongs
    to ("{}" if no class was rare); class_counts_before_merge gives the class
    sizes of the loaded rows.
    """
    merge = experiment.class_merge
    if not merge:
        return {}
    return {
        "merged_classes": json.dumps({str(k): v for k, v in merge["merged_classes"].items()}),
        "class_counts_before_merge": json.dumps(
            {str(k): v for k, v in merge["class_counts_before_merge"].items()}
        ),
    }


def summarize_metrics(experiment: Experiment, result: CVResult) -> Dict[str, Any]:
    """Summarize a run over the respondents of all folds pooled together.

    Every respondent is tested in exactly one fold, so k-fold and LOO metrics
    are computed in the same way from the out-of-fold predictions. Macro F1 is
    not additive across folds, and the number of confident predictions varies
    by fold, so fold means are not used.

    Parameters
    ----------
    experiment : Experiment
        Data and fixed splits.
    result : CVResult
        Outputs of the run.

    Returns
    -------
    Dict[str, Any]
        Question counts, imputation accuracy, prediction metrics as fractions and
        computation times. Times cover every test respondent, including those
        excluded from the metrics; model fitting is the mean total per fold.

    Raises
    ------
    ValueError
        If no test respondent of any fold could be evaluated, because all of them
        belong to overall score classes removed from the training data. A run
        without confident predictions is a valid result and is not an error.
    """
    if select_evaluated(result.logs).empty:
        app = experiment.app
        raise ValueError(
            f"No test respondent can be evaluated for {experiment.mode} skill "
            f"'{app.common_data.skill_name}' (cv seed {app.cv.random_seed}): all "
            f"{len(result.logs)} test respondents belong to overall score classes "
            "removed from the training data by the minimum class ratio."
        )
    values = {
        **summarize_prediction_metrics(result.logs),
        **summarize_log_stats(result.logs, total_questions=experiment.num_items),
    }
    return {
        "total_questions": experiment.num_items,
        "avg_answered_questions": values["avg_answered_questions"],
        "avg_complemented_questions": values["avg_complemented_questions"],
        "avg_reduction_rate": values["reduction_rate"],
        "accuracy_over_threshold": values["accuracy_over_threshold"],
        "f1_macro_over_threshold": values["f1_macro_over_threshold"],
        "coverage_over_threshold": values["coverage_over_threshold"],
        "accuracy_all": values["accuracy_all"],
        "f1_macro_all": values["f1_macro_all"],
        **{
            name: values[name]
            for name in (
                "avg_response_time", "avg_selection_time", "avg_prediction_time",
                "fit_time_per_fold",
            )
            if name in values
        },
    }


def summarize_diagnostics(result: CVResult, strategy: Any) -> Dict[str, Any]:
    """Pool IG diagnostics across respondents, or return {} for other strategies.

    Raises
    ------
    ValueError
        If an IG strategy produced no diagnostics.
    """
    if strategy not in IG_STRATEGIES:
        return {}
    stats = summarize_ig_diagnostics(result.logs)
    if not stats:
        raise ValueError(f"Missing IG diagnostics for strategy '{strategy.value}'.")
    return stats


@lru_cache(maxsize=1)
def _environment() -> Dict[str, Any]:
    """Return the code revision and library versions of this process.

    The Git fields are None if the package is not run from a Git checkout.
    """
    def git(*args: str) -> Optional[str]:
        try:
            return subprocess.run(
                ["git", *args], cwd=Path(__file__).parent,
                capture_output=True, text=True, check=True,
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    # An installed copy may sit inside an unrelated repository.
    tracked = git("ls-files", "--error-unmatch", "__init__.py") is not None
    commit = git("rev-parse", "HEAD") if tracked else None
    changes = git("status", "--porcelain", "--", ":/src", ":/scripts") if commit else None
    return {
        "git_commit": commit,
        "git_uncommitted_code_changes": None if changes is None else bool(changes),
        "python": platform.python_version(),
        "packages": {name: metadata.version(name) for name in RECORDED_PACKAGES},
    }


def save_run_config(cfg: Dict[str, Any], directory: str, filename: str) -> str:
    """Save the configuration and the software environment used for a run.

    The environment is saved next to the configuration as
    ``<configuration name>_environment.json``.

    Parameters
    ----------
    cfg : Dict[str, Any]
        Configuration after applying command-line overrides.
    directory : str
        Output directory, created if necessary.
    filename : str
        Output file name of the configuration.

    Returns
    -------
    str
        Path to the saved configuration, which can be passed back to the scripts.
    """
    os.makedirs(directory, exist_ok=True)
    path, environment_path = run_config_paths(directory, filename)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    with open(environment_path, "w", encoding="utf-8") as f:
        json.dump(_environment(), f, indent=2)
        f.write("\n")
    print(f"Saved run config to: {path}")
    return path


def reserve_run_id(parents: Iterable[str]) -> str:
    """Create a new timestamped run directory under each parent directory.

    The run ID is the current time to the second. If a directory of that name
    already exists under any parent, for example because another run started in
    the same second, "_2", "_3", ... is appended, so earlier results are never
    written to.

    Parameters
    ----------
    parents : Iterable[str]
        Directories that will contain the run directory.

    Returns
    -------
    str
        Run ID, the name of the created directories.
    """
    parents = list(dict.fromkeys(parents))
    # Create the parents outside the retry loop: a parent that exists as a file
    # raises FileExistsError, which must not be taken for a run ID clash.
    for parent in parents:
        os.makedirs(parent, exist_ok=True)
    base = datetime.now().strftime("%Y%m%d_%H%M%S")
    for n in count(1):
        run_id = base if n == 1 else f"{base}_{n}"
        created: List[str] = []
        try:
            for parent in parents:
                path = os.path.join(parent, run_id)
                os.mkdir(path)
                created.append(path)
            return run_id
        except FileExistsError:
            for path in created:
                os.rmdir(path)
    raise AssertionError("unreachable")


def require_new_files(paths: Iterable[str]) -> None:
    """Refuse to start a run that would overwrite existing outputs.

    The check runs once before the simulation. It does not lock the files, so
    two untimestamped runs started at the same time can still write the same
    outputs; timestamped run directories (reserve_run_id) avoid this.

    Parameters
    ----------
    paths : Iterable[str]
        Every file the run will write.

    Raises
    ------
    FileExistsError
        If any of the files exists.
    """
    existing = sorted(path for path in set(paths) if os.path.exists(path))
    if existing:
        raise FileExistsError(
            f"Outputs of an earlier run would be overwritten: {existing}. Enable "
            "timestamped outputs, or change the output directory or filename_suffix."
        )


def run_config_paths(directory: str, filename: str) -> List[str]:
    """Return the files written by save_run_config."""
    path = os.path.join(directory, filename)
    return [path, f"{os.path.splitext(path)[0]}_environment.json"]
