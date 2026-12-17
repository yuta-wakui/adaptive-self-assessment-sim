"""Compare question selection strategies under fixed experimental conditions.

Copyright (c) 2026 Yuta Wakui
Licensed under the MIT License.
"""

import argparse
import glob
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from typing import Any, Dict, Iterator, List, Optional, Tuple

import pandas as pd
from threadpoolctl import threadpool_limits

from adaptive_self_assessment.components.selector import SelectionStrategy
from adaptive_self_assessment.simulation.config import (
    MODES,
    load_app_config,
    override_mode,
)
from adaptive_self_assessment.simulation.experiment import (
    load_config,
    load_experiment,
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
    "avg_complement_accuracy",
    "pooled_complement_accuracy",
    "coverage_over_threshold",
    "accuracy_over_threshold",
    "f1_macro_over_threshold",
]
REFERENCE_STRATEGY = SelectionStrategy.RANDOM.value

# Full-item assessment, evaluated alongside the strategies on the same splits.
BASELINE = "all_items"
LOSS_METRICS: List[str] = ["accuracy_all", "f1_macro_all"]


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
    K-Fold uses fold means; LOO pools respondent predictions. IG diagnostics
    are pooled for both CV methods.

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

    ig_stats = (
        {} if is_baseline
        else summarize_diagnostics(result, SelectionStrategy(strategy))
    )

    # Secondary metric "computation time" at the strategy level (wall time for the full
    # CV run). avg_response_time is per respondent and includes model fitting;
    # avg_selection_time and avg_prediction_time exclude it.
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
        **summarize_metrics(experiment, result),
        "elapsed_sec": float(elapsed_sec),
        **ig_stats,
        **summarize_fold_totals(result.folds),
    }

    logging_cfg = cfg.get("logging") or {}
    if save_user_logs and bool(logging_cfg.get("save_logs", True)):
        log_subdir = os.path.join(
            logging_cfg.get("log_dir", "outputs/logs"), mode, "user_logs_strategies", log_run_dir
        )
        os.makedirs(log_subdir, exist_ok=True)

        log_name = f"{mode}_{skill_name}_user_logs_{strategy}.csv"
        logs_all_df = result.logs.assign(
            mode=mode, skill_name=skill_name, strategy=strategy
        )
        logs_all_df.to_csv(os.path.join(log_subdir, log_name), index=False)
        print(f"Saved user logs: {os.path.join(log_subdir, log_name)}")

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


def summarize_seeds(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """
    Summarize strategy results across random seeds.

    Standard deviations use n - 1 and describe variation from re-splitting the same
    data and refitting the models, not from sampling new respondents. Differences are
    paired: each strategy is compared with the reference at the same seed (and skill)
    before averaging.

    Parameters
    ----------
    df : pd.DataFrame
        One row per mode, skill, seed and strategy

    Returns
    -------
    tables : Dict[str, pd.DataFrame]
        "by_skill": mean and SD over seeds for each skill.
        "overall": skills are averaged within each seed, then mean and SD over seeds.
        "difference_by_skill", "difference_overall": the same for differences from the
        reference strategy, if it was evaluated.
        "loss_by_skill", "loss_overall": the same for the performance loss, defined as
        the full-item baseline minus the strategy, if the baseline was evaluated.
    """
    keys = ["mode", "skill_name", "cv_seed", "strategy"]
    if df.duplicated(keys).any():
        raise ValueError("Each skill, seed and strategy must be evaluated once.")

    values = df[keys].copy()
    for col in SUMMARY_METRICS:
        values[col] = pd.to_numeric(df[col], errors="coerce")

    def aggregate(data: pd.DataFrame, by: List[str]) -> pd.DataFrame:
        metrics = [c for c in SUMMARY_METRICS if c in data.columns]
        groups = data.groupby(by, sort=False)
        out = groups[metrics].agg(["mean", "std"])
        out.columns = [f"{metric}_{stat}" for metric, stat in out.columns]
        out.insert(0, "num_seeds", groups["cv_seed"].nunique())
        return out.reset_index()

    def summarize(data: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        skill_means = data.drop(columns="skill_name").groupby(
            ["mode", "strategy", "cv_seed"], sort=False
        ).mean().reset_index()
        return (
            aggregate(data, ["mode", "skill_name", "strategy"]),
            aggregate(skill_means, ["mode", "strategy"]),
        )

    def subtract(data: pd.DataFrame, name: str, metrics: List[str]) -> pd.DataFrame:
        """Return data minus the named strategy at the same skill and seed."""
        units = ["mode", "skill_name", "cv_seed"]
        other = data[units].merge(
            values[values["strategy"] == name], on=units, how="left"
        )
        out = data[keys].copy()
        out[metrics] = data[metrics].to_numpy() - other[metrics].to_numpy()
        return out

    tables = dict(zip(("by_skill", "overall"), summarize(values)))
    evaluated = set(values["strategy"])
    adaptive = values[values["strategy"] != BASELINE]
    others = adaptive[adaptive["strategy"] != REFERENCE_STRATEGY]
    if REFERENCE_STRATEGY in evaluated and not others.empty:
        diff = subtract(others, REFERENCE_STRATEGY, SUMMARY_METRICS)
        tables.update(zip(("difference_by_skill", "difference_overall"), summarize(diff)))
    if BASELINE in evaluated and not adaptive.empty:
        loss = subtract(adaptive, BASELINE, LOSS_METRICS)
        loss[LOSS_METRICS] = -loss[LOSS_METRICS]
        tables.update(zip(("loss_by_skill", "loss_overall"), summarize(loss)))
    return tables


def compare_strategies_across_skills(
    config_paths: List[str],
    strategies: Optional[List[str]] = None,
    output_dir: str = "outputs/results/cmp_strategies",
    save_user_logs: bool = True,
    mode: Optional[str] = None,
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
    strategies : Optional[List[str]]
        Strategies to compare (default: all implemented strategies)
    output_dir : str
        Base output directory for the comparison CSV
    save_user_logs : bool
        Whether to save a user-log CSV per skill-strategy pair
    mode : Optional[str]
        Execution mode applied to every skill, replacing the configured modes
    seeds : Optional[List[int]]
        Random seeds replacing cv.random_seed. Results are kept per seed and
        summarized across seeds (default: the configured seed only)
    jobs : int
        Number of evaluations run in parallel. Results do not depend on it, but
        computation times are only comparable with a single job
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

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_base = os.path.join(output_dir, run_id)

    # Validate every configuration before starting a potentially long run.
    base_cfgs = [(path, override_mode(load_config(path), mode)) for path in config_paths]
    names: List[str] = []
    for path, cfg in base_cfgs:
        app = load_app_config(cfg)
        cfg_mode = str(cfg.get("mode", "ssa")).lower()
        if cfg_mode not in MODES:
            raise ValueError(f"Unsupported mode in {path}: {cfg_mode}")
        data = app.ssa_data if cfg_mode == "ssa" else app.dsa_data
        if not os.path.exists(data.input_path):
            raise ValueError(f"Input CSV path '{data.input_path}' does not exist.")
        names.append(f"{cfg_mode}_{app.common_data.skill_name}_strategy_comparison")
    if len(set(names)) != len(names):
        raise ValueError(f"Each mode and skill_name must appear once: {names}")

    tasks: List[Tuple[Dict[str, Any], str, bool, str]] = []
    table_paths: List[str] = []
    task_configs: List[str] = []
    for seed in (seeds if seeds is not None else [None]):
        seed_dir = "" if seed is None else f"seed{seed}"
        directory = os.path.join(out_base, seed_dir)
        for (path, base_cfg), name in zip(base_cfgs, names):
            cfg = _with_seed(base_cfg, seed)
            timestamped = bool((cfg.get("logging") or {}).get("timestamped", True))
            log_run_dir = os.path.join(run_id, seed_dir) if timestamped else seed_dir
            load_app_config(cfg)  # validate the seed
            # The compared strategies are recorded in the comparison table.
            save_run_config(cfg, directory, f"{name}_config.yaml")
            for strategy in strategies:
                tasks.append((cfg, strategy, save_user_logs, log_run_dir))
                task_configs.append(path)
                table_paths.append(os.path.join(directory, f"{name}.csv"))

    # Save after every evaluation so that an interrupted run keeps finished results.
    out_path = os.path.join(out_base, "all_skills_strategy_comparison.csv")
    rows: Dict[int, Dict[str, Any]] = {}
    combined_df = pd.DataFrame()
    for done, (i, row) in enumerate(_run_tasks(tasks, jobs), start=1):
        rows[i] = row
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
        "--mode", choices=MODES, default=None,
        help="Execution mode, overriding the config file",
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
