"""
Run adaptive self-assessment simulations.
This script executes simulations for SSA and DSA based on the provided configuration file.

Copyright (c) 2026 Yuta Wakui
Licensed under the MIT License.
"""

import argparse
import os
from typing import Any, Dict, Optional, Tuple

import pandas as pd

from adaptive_self_assessment.components.selector import IG_STRATEGIES
from adaptive_self_assessment.simulation.config import MODES, apply_mode, load_output_settings
from adaptive_self_assessment.simulation.experiment import (
    load_config,
    load_experiment,
    require_new_files,
    reserve_run_id,
    run_config_paths,
    run_cross_validation,
    save_run_config,
    summarize_diagnostics,
    summarize_metrics,
)
from adaptive_self_assessment.simulation.metrics import summarize_fold_totals


def _parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns
    -------
    argparse.Namespace
        Parsed arguments containing the configuration path.
    """
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True, help="Path to the config file")
    p.add_argument(
        "--mode", choices=MODES, required=True,
        help="Execution mode: ssa (single) or dsa (dual self-assessment)",
    )
    return p.parse_args()


def run_simulations(
    config_path: str,
    mode: str,
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """Run cross-validated adaptive self-assessment simulations.

    Parameters
    ----------
    config_path : str
        Path to the YAML configuration file.
    mode : str
        Execution mode ("ssa" or "dsa").

    Returns
    -------
    pd.DataFrame
        Summary metrics for the full cross-validation run.
    Optional[pd.DataFrame]
        Combined respondent logs if log saving is enabled, otherwise None.
    """
    # load config
    cfg = apply_mode(load_config(config_path), mode)
    experiment = load_experiment(cfg)
    app, mode = experiment.app, experiment.mode

    # model type
    item_model_type = app.item_model.type
    overall_model_type = app.overall_model.type

    # question selection strategy
    selector_strategy = app.selector.strategy

    # thresholds
    RC_THRESHOLD: float = float(app.thresholds.rc)
    RI_THRESHOLD: float = float(app.thresholds.ri)
    rc_str = str(RC_THRESHOLD).replace(".", "p")
    ri_str = str(RI_THRESHOLD).replace(".", "p")

    skill_name = app.common_data.skill_name
    cv = app.cv

    # output settings (omitted or null values use the defaults)
    out = load_output_settings(cfg)
    save_csv, save_fold_results, save_logs = out.save_csv, out.save_fold_results, out.save_logs
    suffix = f"_{out.filename_suffix}" if out.filename_suffix else ""

    print(f"\n=== {mode.upper()} Simulation Started ===")
    print(f"input: {experiment.input_path}")
    print(f"skill: {skill_name}")
    print(f"model(item): {item_model_type}")
    print(f"model(overall): {overall_model_type}")
    print(f"question_selection.strategy: {selector_strategy.value}")
    if selector_strategy in IG_STRATEGIES:
        print(f"question_selection.information_gain: {app.selector.information_gain}")
    print(f"thresholds: RC={RC_THRESHOLD}, RI={RI_THRESHOLD}")
    if cv.method == "loo":
        print(f"cv: method=loo, seed={cv.random_seed}")
    else:
        print(
            f"cv: method=kfold, folds={cv.folds}, stratified={cv.stratified}, "
            f"seed={cv.random_seed}"
        )

    if experiment.dropped_cols:
        print(f"Dropped ignore_items columns: {experiment.dropped_cols}")
    if experiment.removed_missing_ids:
        print(
            f"Removed {len(experiment.removed_missing_ids)} of "
            f"{experiment.num_rows_loaded} rows with missing values "
            f"(IDs: {experiment.removed_missing_ids})"
        )
    if experiment.class_merge:
        merge = experiment.class_merge
        print(
            f"Merged rare overall score classes {merge['merged_classes']} "
            f"(class sizes {merge['class_counts_before_merge']} -> "
            f"{merge['class_counts_after_merge']})"
        )

    print(f"\n==== {mode.upper()}: {skill_name} ====")
    print(f"csv: {experiment.input_path}")
    print(f"n_rows: {len(experiment.df)}, n_cols: {len(experiment.df.columns)}")

    # Fix the output paths and refuse to overwrite earlier results before running.
    results_dir = os.path.join(out.output_dir, mode, "sim_results")
    log_dir = os.path.join(out.log_dir, mode)
    save_results = save_csv or save_fold_results
    timestamped_parents = (
        ([results_dir] if save_results and out.results_timestamped else [])
        + ([log_dir] if save_logs and out.logs_timestamped else [])
    )
    run_id = reserve_run_id(timestamped_parents) if timestamped_parents else ""
    subdir = os.path.join(results_dir, run_id) if out.results_timestamped else results_dir
    log_subdir = os.path.join(log_dir, run_id) if out.logs_timestamped else log_dir

    out_path = os.path.join(subdir, f"{mode}_results_rc{rc_str}_ri{ri_str}{suffix}.csv")
    fold_out_path = os.path.join(
        subdir, f"{mode}_fold_results_rc{rc_str}_ri{ri_str}{suffix}.csv"
    )
    log_out_path = os.path.join(
        log_subdir, f"{mode}_user_logs_rc{rc_str}_ri{ri_str}{suffix}.csv"
    )
    config_name = f"{mode}_config_rc{rc_str}_ri{ri_str}{suffix}.yaml"
    # The effective config is saved next to the results, or next to the logs if
    # only logs are saved.
    config_dir = subdir if save_results else log_subdir if save_logs else None
    require_new_files(
        ([out_path] if save_csv else [])
        + ([fold_out_path] if save_fold_results else [])
        + ([log_out_path] if save_logs else [])
        + (run_config_paths(config_dir, config_name) if config_dir else [])
    )

    result = run_cross_validation(experiment, cfg, show_progress=True)
    df_fold = result.folds
    df_fold.insert(
        df_fold.columns.get_loc("csv_path"), "selection_strategy", selector_strategy.value
    )

    # Check that respondents can be evaluated before the IG diagnostics, which
    # are undefined without them.
    metrics = summarize_metrics(experiment, result)
    ig_stats = summarize_diagnostics(result, selector_strategy)

    # summarize results
    row = {
        "mode": mode,
        "skill_name": skill_name,
        "item_model": item_model_type,
        "overall_model": overall_model_type,
        "selection_strategy": selector_strategy.value,
        "RC_THRESHOLD": RC_THRESHOLD,
        "RI_THRESHOLD": RI_THRESHOLD,
        "cv_method": cv.method,
        "cv_seed": cv.random_seed,
        "num_folds": len(experiment.splits),
        **metrics,
        **ig_stats,
        **summarize_fold_totals(df_fold),
    }

    results_df = pd.DataFrame([row])

    print(f"\n=== {mode.upper()} Simulation Results ===")
    print(f"average_answered_questions: {results_df['avg_answered_questions'].iloc[0]:.2f} / {results_df['total_questions'].iloc[0]:.0f}")
    print(f"reduction_rate: {results_df['avg_reduction_rate'].iloc[0]*100:.1f}%")
    print(f"accuracy_all: {results_df['accuracy_all'].iloc[0]:.4f}")
    print(f"f1_macro_all: {results_df['f1_macro_all'].iloc[0]:.4f}")

    if ig_stats:
        print("\nIG diagnostics (scores in bits):")
        for name, value in ig_stats.items():
            print(f"{name}: {value}")

    # save results CSV
    if save_csv:
        os.makedirs(subdir, exist_ok=True)
        results_df.to_csv(out_path, index=False)
        print(f"\nSaved results to: {out_path}")

    # save fold results CSV
    if save_fold_results:
        os.makedirs(subdir, exist_ok=True)
        df_fold.to_csv(fold_out_path, index=False)
        print(f"Saved fold results to: {fold_out_path}")

    # save user logs
    logs_all_df: Optional[pd.DataFrame] = None
    if save_logs:
        logs_all_df = result.logs
        os.makedirs(log_subdir, exist_ok=True)
        logs_all_df.to_csv(log_out_path, index=False)
        print(f"Saved user logs to: {log_out_path}")

    if config_dir:
        save_run_config(cfg, config_dir, config_name)

    print(f"\n=== {mode.upper()} Simulation Completed ===")
    return results_df, logs_all_df


if __name__ == "__main__":
    args = _parse_args()
    run_simulations(config_path=args.config, mode=args.mode)