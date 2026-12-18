"""Compare question selection strategies under fixed experimental conditions.

Copyright (c) 2026 Yuta Wakui
Licensed under the MIT License.
"""

import argparse
import glob
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from adaptive_self_assessment.components.selector import SelectionStrategy
from adaptive_self_assessment.simulation.config import (
    MODES,
    load_app_config,
    load_output_settings,
    apply_mode,
)
from adaptive_self_assessment.simulation.experiment import (
    load_config,
    load_experiment,
    require_new_files,
    reserve_run_id,
    run_cross_validation,
    save_run_config,
    summarize_diagnostics,
    summarize_metrics,
)
from adaptive_self_assessment.simulation.metrics import summarize_fold_totals

ALL_STRATEGIES: List[str] = [s.value for s in SelectionStrategy]

# Metrics summarized across random seeds.
SUMMARY_METRICS: List[str] = [
    "accuracy_all",
    "f1_macro_all",
    "avg_reduction_rate",
    "pooled_complement_accuracy",
    "coverage_over_threshold",
    "accuracy_over_threshold",
    "f1_macro_over_threshold",
]
REFERENCE_STRATEGY = SelectionStrategy.RANDOM.value

# Computation times summarized across random seeds (not differenced). They are
# only comparable between strategies when the evaluations run with --jobs 1.
TIME_METRICS: List[str] = [
    "elapsed_sec",
    "avg_response_time",
    "avg_selection_time",
    "avg_prediction_time",
    "fit_time_per_fold",
    "selection_preparation_time",
]
# Metrics that are absent when no evaluated condition has them (the selection
# preparation time of the full-item baseline). Every other metric is required.
OPTIONAL_METRICS = {"selection_preparation_time"}

# Full-item assessment, evaluated alongside the strategies on the same splits.
BASELINE = "all_items"
LOSS_METRICS: List[str] = ["accuracy_all", "f1_macro_all"]


def _user_log_path(
    cfg: Dict[str, Any], mode: str, skill_name: str, strategy: str, log_run_dir: str
) -> str:
    """Return the path of the user-log CSV of one evaluation."""
    log_dir = load_output_settings(cfg).log_dir
    return os.path.join(
        log_dir, mode, "user_logs_strategies", log_run_dir,
        f"{mode}_{skill_name}_user_logs_{strategy}.csv",
    )


def evaluate_strategy(
    cfg: Dict[str, Any],
    strategy: str,
    save_user_logs: bool,
    log_run_dir: str,
) -> Dict[str, Any]:
    """
    Cross-validate one question selection strategy for a single skill configuration.
    Fold splits depend only on the data and the cfg's CV settings, so every strategy
    evaluated with the same cfg shares identical splits.
    Metrics and IG diagnostics pool the respondents of all folds, for both
    k-fold and LOO.

    Parameters
    ----------
    cfg : Dict[str, Any]
        Skill configuration (a single skill, mode and random seed)
    strategy : str
        Strategy replacing question_selection.strategy, or BASELINE to predict the
        overall score from all actual responses without question selection
    save_user_logs : bool
        Whether to save a user-log CSV
    log_run_dir : str
        Run- and seed-specific subdirectory for user logs

    Returns
    -------
    row : Dict[str, Any]
        Experimental conditions and metrics
    """
    experiment = load_experiment(cfg)
    app, mode = experiment.app, experiment.mode
    skill_name = app.common_data.skill_name

    is_baseline = strategy == BASELINE
    if not is_baseline:
        selection = {**(cfg.get("question_selection") or {}), "strategy": strategy}
        cfg = {**cfg, "question_selection": selection}

    print(f"\n=== {mode.upper()} [{skill_name}] strategy={strategy} ===")

    start = time.time()
    result = run_cross_validation(experiment, cfg, adaptive=not is_baseline)
    elapsed_sec = time.time() - start

    # Check that respondents can be evaluated before the IG diagnostics, which
    # are undefined without them.
    metrics = summarize_metrics(experiment, result)
    ig_stats = (
        {} if is_baseline
        else summarize_diagnostics(result, SelectionStrategy(strategy))
    )

    # Secondary metric "computation time" at the strategy level (wall time for the full
    # CV run). avg_response_time is per respondent and includes model fitting;
    # avg_selection_time and avg_prediction_time exclude it, and model fitting
    # is reported per fold as fit_time_per_fold.
    row: Dict[str, Any] = {
        "mode": mode,
        "skill_name": skill_name,
        "csv_path": experiment.input_path,
        "cv_seed": app.cv.random_seed,
        "strategy": strategy,
        "item_model": None if is_baseline else app.item_model.type,
        "overall_model": app.overall_model.type,
        "RC_THRESHOLD": None if is_baseline else app.thresholds.rc,
        "RI_THRESHOLD": app.thresholds.ri,
        "cv_method": app.cv.method,
        "num_folds": len(experiment.splits),
        **metrics,
        "elapsed_sec": float(elapsed_sec),
        **ig_stats,
        **summarize_fold_totals(result.folds),
    }

    if save_user_logs and load_output_settings(cfg).save_logs:
        log_path = _user_log_path(cfg, mode, skill_name, strategy, log_run_dir)
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        logs_all_df = result.logs.assign(
            mode=mode, skill_name=skill_name, strategy=strategy
        )
        logs_all_df.to_csv(log_path, index=False)
        print(f"Saved user logs: {log_path}")

    return row


def _with_seed(cfg: Dict[str, Any], seed: Optional[int]) -> Dict[str, Any]:
    """Return the configuration with cv.random_seed replaced, if a seed is given."""
    if seed is None:
        return cfg
    return {**cfg, "cv": {**(cfg.get("cv") or {}), "random_seed": seed}}


def _run_tasks(
    tasks: List[Tuple[Dict[str, Any], str, bool, str]], jobs: int
) -> Iterator[Tuple[int, Dict[str, Any]]]:
    """Yield (task index, row) as soon as each evaluation finishes."""
    if jobs == 1:
        for i, task in enumerate(tasks):
            yield i, evaluate_strategy(*task)
        return

    # One numerical thread per process avoids competing for the same cores.
    with ProcessPoolExecutor(
        max_workers=jobs, initializer=threadpool_limits, initargs=(1,)
    ) as pool:
        futures = {pool.submit(evaluate_strategy, *t): i for i, t in enumerate(tasks)}
        try:
            for future in as_completed(futures):
                yield futures[future], future.result()
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise


def _numeric_column(df: pd.DataFrame, col: str) -> pd.Series:
    """Return a metric column as floats, keeping missing values as NaN.

    Missing values (None or NaN) mark undefined metrics, such as confident
    accuracy without confident predictions, and stay missing. Only the
    selection preparation time may be absent as a column, when only the
    baseline was run; it is then all missing.

    Raises
    ------
    ValueError
        If a required column is absent, or the column contains booleans,
        infinite values or values that are neither numbers nor missing.
    """
    if col not in df.columns:
        if col in OPTIONAL_METRICS:
            return pd.Series(float("nan"), index=df.index)
        raise ValueError(f"The results have no {col} column.")
    raw = df[col]
    values = pd.to_numeric(raw.astype(object), errors="coerce")
    invalid = (
        (values.isna() & raw.notna())
        | raw.map(lambda v: isinstance(v, (bool, np.bool_)))
        | np.isinf(values.astype(float))
    )
    if invalid.any():
        raise ValueError(
            f"{col} must contain finite numbers or missing values: "
            f"{sorted(set(map(repr, raw[invalid])))[:5]}"
        )
    return values.astype(float)


def summarize_seeds(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """
    Summarize strategy results across random seeds.

    Standard deviations use n - 1 and describe variation from re-splitting the same
    data and refitting the models, not from sampling new respondents. They are
    missing when a metric is defined for fewer than two seeds. Differences are
    paired: each strategy is compared with the reference at the same mode, skill
    and seed before averaging. Undefined metrics stay missing and are never
    replaced by 0; means skip them, and the "_num_seeds" and "_num_skills"
    columns count the values each mean is based on.

    Parameters
    ----------
    df : pd.DataFrame
        One row per mode, skill, seed and strategy, for every combination of them

    Returns
    -------
    tables : Dict[str, pd.DataFrame]
        "by_skill": mean, SD and number of seeds for each skill.
        "overall_by_seed": skill means within each seed, with the number of skills
        each mean is based on ("<metric>_num_skills") and evaluated ("num_skills").
        "overall": mean and SD over seeds of these skill means. If
        "<metric>_min_num_skills" is below "num_skills", the metric was undefined
        for some skill in some seed.
        Computation times are summarized in these three tables only.
        "difference_*": the same for differences from the reference strategy
        (strategy minus reference), if it was evaluated.
        "loss_*": the same for the performance loss, defined as the full-item
        baseline minus the strategy, if the baseline was evaluated.

    Raises
    ------
    ValueError
        If a combination of mode, skill, seed and strategy is duplicated or
        missing, or a metric contains values that are not numbers.
    """
    keys = ["mode", "skill_name", "cv_seed", "strategy"]
    units = keys[:-1]
    if df.duplicated(keys).any():
        duplicated = df.loc[df.duplicated(keys, keep=False), keys]
        raise ValueError(
            "Each skill, seed and strategy must be evaluated once; duplicated: "
            f"{duplicated.drop_duplicates().to_dict('records')}"
        )
    # Paired comparisons need every strategy at every skill and seed.
    expected = df[["mode"]].drop_duplicates()
    for col in keys[1:]:
        expected = expected.merge(df[[col]].drop_duplicates(), how="cross")
    found = expected.merge(df[keys], on=keys, how="left", indicator=True)
    missing = found.loc[found["_merge"] == "left_only", keys]
    if not missing.empty:
        raise ValueError(
            "Every strategy must be evaluated for every skill and seed; missing: "
            f"{missing.to_dict('records')}"
        )

    values = df[keys].copy()
    for col in [*SUMMARY_METRICS, *TIME_METRICS]:
        values[col] = _numeric_column(df, col)

    def aggregate(data: pd.DataFrame, by: List[str], metrics: List[str]) -> pd.DataFrame:
        groups = data.groupby(by, sort=False)
        out = groups[metrics].agg(["mean", "std", "count"])
        out.columns = [
            f"{metric}_{'num_seeds' if stat == 'count' else stat}"
            for metric, stat in out.columns
        ]
        out.insert(0, "num_seeds", groups["cv_seed"].nunique())
        return out

    def summarize(data: pd.DataFrame, metrics: List[str]) -> Tuple[pd.DataFrame, ...]:
        by_skill = aggregate(data, ["mode", "skill_name", "strategy"], metrics)
        groups = data.groupby(["mode", "strategy", "cv_seed"], sort=False)
        by_seed = pd.concat(
            [groups[metrics].mean(), groups[metrics].count().add_suffix("_num_skills")],
            axis=1,
        )
        by_seed.insert(0, "num_skills", groups["skill_name"].nunique())
        by_seed = by_seed.reset_index()
        overall = aggregate(by_seed, ["mode", "strategy"], metrics)
        by_strategy = by_seed.groupby(["mode", "strategy"], sort=False)
        overall.insert(1, "num_skills", by_strategy["num_skills"].max())
        for metric in metrics:
            overall[f"{metric}_min_num_skills"] = by_strategy[f"{metric}_num_skills"].min()
        return by_skill.reset_index(), by_seed, overall.reset_index()

    def paired(data: pd.DataFrame, name: str, metrics: List[str], minus: bool) -> pd.DataFrame:
        """Return data minus the named strategy (or the reverse) at the same unit."""
        reference = values.loc[values["strategy"] == name, units + metrics]
        merged = data[keys + metrics].merge(
            reference, on=units, how="left", suffixes=("", "_reference"),
            validate="many_to_one",
        )
        out = merged[keys].copy()
        for metric in metrics:
            diff = merged[metric] - merged[f"{metric}_reference"]
            out[metric] = diff if minus else -diff
        return out

    names = ("by_skill", "overall_by_seed", "overall")
    tables = dict(zip(names, summarize(values, [*SUMMARY_METRICS, *TIME_METRICS])))
    evaluated = set(values["strategy"])
    adaptive = values[values["strategy"] != BASELINE]
    others = adaptive[adaptive["strategy"] != REFERENCE_STRATEGY]
    if REFERENCE_STRATEGY in evaluated and not others.empty:
        diff = paired(others, REFERENCE_STRATEGY, SUMMARY_METRICS, minus=True)
        tables.update(zip(
            (f"difference_{name}" for name in names), summarize(diff, SUMMARY_METRICS)
        ))
    if BASELINE in evaluated and not adaptive.empty:
        loss = paired(adaptive, BASELINE, LOSS_METRICS, minus=False)
        tables.update(zip((f"loss_{name}" for name in names), summarize(loss, LOSS_METRICS)))
    return tables


def compare_strategies_across_skills(
    config_paths: List[str],
    mode: str,
    strategies: Optional[List[str]] = None,
    output_dir: str = "outputs/results/cmp_strategies",
    save_user_logs: bool = True,
    seeds: Optional[List[int]] = None,
    jobs: int = 1,
    include_baseline: bool = False,
) -> pd.DataFrame:
    """
    Compare question selection strategies for each of several skill configuration files,
    swapping only question_selection.strategy. Each skill keeps its fold splits, model
    settings, and thresholds fixed at its own config's values; only the set of strategies
    (and the random seeds, if given) is shared across skills.

    Parameters
    ----------
    config_paths : List[str]
        Paths to the skill configuration files to compare
    mode : str
        Execution mode ("ssa" or "dsa") applied to every skill
    strategies : Optional[List[str]]
        Strategies to compare (default: all implemented strategies)
    output_dir : str
        Base output directory for the comparison CSV
    save_user_logs : bool
        Whether to save a user-log CSV per skill-strategy pair
    seeds : Optional[List[int]]
        Random seeds replacing cv.random_seed. Results are kept per seed and
        summarized across seeds (default: the configured seed only)
    jobs : int
        Number of evaluations run in parallel, recorded in the "jobs" column.
        Results do not depend on it, but parallel evaluations compete for the
        same cores, so computation times are only comparable with a single job
    include_baseline : bool
        Whether to evaluate full-item assessment on the same splits as "all_items"

    Returns
    -------
    combined_df : pd.DataFrame
        One row per skill, seed and strategy
    """
    strategies = [SelectionStrategy(s).value for s in (strategies or ALL_STRATEGIES)]
    if len(set(strategies)) != len(strategies):
        raise ValueError("Strategies must be distinct.")
    if include_baseline:
        strategies = [BASELINE, *strategies]
    if seeds is not None and len(set(seeds)) != len(seeds):
        raise ValueError("Seeds must be distinct.")
    if jobs < 1:
        raise ValueError(f"jobs must be >= 1: {jobs}")

    # Validate every configuration before starting a potentially long run.
    base_cfgs = [(path, apply_mode(load_config(path), mode)) for path in config_paths]
    names: List[str] = []
    skills: List[str] = []
    for path, cfg in base_cfgs:
        app = load_app_config(cfg)
        data = app.ssa_data if mode == "ssa" else app.dsa_data
        if not os.path.exists(data.input_path):
            raise ValueError(f"Input CSV path '{data.input_path}' does not exist.")
        skills.append(app.common_data.skill_name)
        names.append(f"{mode}_{app.common_data.skill_name}_strategy_comparison")
    if len(set(names)) != len(names):
        raise ValueError(f"Each skill_name must appear once: {names}")

    # A new run directory never reuses one of an earlier run, even one started
    # in the same second; with untimestamped logs, existing logs stop the run.
    outputs = [load_output_settings(cfg) for _, cfg in base_cfgs]
    save_logs = [save_user_logs and out.save_logs for out in outputs]
    run_id = reserve_run_id([output_dir] + [
        os.path.join(out.log_dir, mode, "user_logs_strategies")
        for out, save in zip(outputs, save_logs) if save and out.logs_timestamped
    ])
    out_base = os.path.join(output_dir, run_id)

    tasks: List[Tuple[Dict[str, Any], str, bool, str]] = []
    table_paths: List[str] = []
    task_configs: List[str] = []
    log_paths: List[str] = []
    run_configs: List[Tuple[Dict[str, Any], str, str]] = []
    for seed in (seeds if seeds is not None else [None]):
        seed_dir = "" if seed is None else f"seed{seed}"
        directory = os.path.join(out_base, seed_dir)
        for (path, base_cfg), name, skill, out, save in zip(
            base_cfgs, names, skills, outputs, save_logs
        ):
            cfg = _with_seed(base_cfg, seed)
            log_run_dir = os.path.join(run_id, seed_dir) if out.logs_timestamped else seed_dir
            load_app_config(cfg)  # validate the seed
            # The compared strategies are recorded in the comparison table.
            run_configs.append((cfg, directory, f"{name}_config.yaml"))
            for strategy in strategies:
                tasks.append((cfg, strategy, save_user_logs, log_run_dir))
                task_configs.append(path)
                table_paths.append(os.path.join(directory, f"{name}.csv"))
                if save:
                    log_paths.append(_user_log_path(cfg, mode, skill, strategy, log_run_dir))
    require_new_files(log_paths)
    for cfg, directory, filename in run_configs:
        save_run_config(cfg, directory, filename)
    if jobs > 1:
        print(f"Running {jobs} evaluations in parallel: computation times are not "
              "comparable between strategies.")

    # Save after every evaluation so that an interrupted run keeps finished results.
    out_path = os.path.join(out_base, "all_skills_strategy_comparison.csv")
    rows: Dict[int, Dict[str, Any]] = {}
    combined_df = pd.DataFrame()
    for done, (i, row) in enumerate(_run_tasks(tasks, jobs), start=1):
        rows[i] = {**row, "jobs": jobs}
        done_tasks = sorted(rows)
        # IG columns exist only in some rows, so config_path is added last.
        combined_df = pd.DataFrame([rows[k] for k in done_tasks]).assign(
            config_path=[task_configs[k] for k in done_tasks]
        )
        combined_df.to_csv(out_path, index=False)
        pd.DataFrame(
            [rows[k] for k in done_tasks if table_paths[k] == table_paths[i]]
        ).to_csv(table_paths[i], index=False)
        print(f"[{done}/{len(tasks)}] finished: {row['mode']} {row['skill_name']} "
              f"seed={row['cv_seed']} {row['strategy']}", flush=True)

    print(f"\nSaved combined comparison to: {out_path}")

    if seeds is not None:
        for name, table in summarize_seeds(combined_df).items():
            path = os.path.join(out_base, f"seed_summary_{name}.csv")
            table.to_csv(path, index=False)
            print(f"Saved seed summary to: {path}")

    return combined_df


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--configs",
        nargs="+",
        default=None,
        help="Config file paths to compare (default: configs/soft_skills/*.yaml)",
    )
    p.add_argument(
        "--strategies",
        nargs="+",
        default=None,
        help="Strategies to compare (default: all implemented strategies)",
    )
    p.add_argument(
        "--mode", choices=MODES, required=True,
        help="Execution mode: ssa (single) or dsa (dual self-assessment)",
    )
    p.add_argument(
        "--seeds", nargs="+", type=int, default=None,
        help="Random seeds to run and summarize (default: the configured seed)",
    )
    p.add_argument(
        "--jobs", type=int, default=1,
        help="Number of parallel processes (use 1 to compare computation times)",
    )
    p.add_argument(
        "--include_baseline", action="store_true",
        help="Also evaluate the full-item baseline and the performance loss",
    )
    p.add_argument("--outdir", default="outputs/results/cmp_strategies")
    p.add_argument("--no_user_logs", action="store_true")
    args = p.parse_args()

    config_paths = args.configs or sorted(glob.glob("configs/soft_skills/*.yaml"))
    if not config_paths:
        raise SystemExit("No config files found. Pass --configs explicitly.")

    compare_strategies_across_skills(
        config_paths=config_paths,
        strategies=args.strategies,
        output_dir=args.outdir,
        save_user_logs=(not args.no_user_logs),
        mode=args.mode,
        seeds=args.seeds,
        jobs=args.jobs,
        include_baseline=args.include_baseline,
    )