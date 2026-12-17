"""
Run adaptive self-assessment simulations.
This script executes simulations for SSA and DSA based on the provided configuration file.

Copyright (c) 2026 Yuta Wakui
Licensed under the MIT License.
"""

import argparse
import os
from datetime import datetime
from typing import Any, Dict, Optional, Tuple

import pandas as pd

from adaptive_self_assessment.components.selector import IG_STRATEGIES
from adaptive_self_assessment.simulation.config import MODES, override_mode
from adaptive_self_assessment.simulation.experiment import (
    load_config,
    load_experiment,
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
        "--mode", choices=MODES, default=None,
        help="Execution mode, overriding the config file",
    )
    return p.parse_args()


def run_simulations(
    config_path: str,
    mode_override: Optional[str] = None,
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """Run cross-validated adaptive self-assessment simulations.

    Parameters
    ----------
    config_path : str
        Path to the YAML configuration file.
    mode_override : Optional[str]
        Execution mode ("ssa" or "dsa") replacing the configured mode.

    Returns
    -------
    pd.DataFrame
        Summary metrics for the full cross-validation run.
    Optional[pd.DataFrame]
        Combined respondent logs if log saving is enabled, otherwise None.
    """
    # load config
    cfg = override_mode(load_config(config_path), mode_override)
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

    # execution ID for timestamped outputs
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    # results saving settings
    results_cfg = cfg.get("results", {}) or {}
    save_csv: bool = bool(results_cfg.get("save_csv", True))
    output_dir: str = str(results_cfg.get("output_dir", "outputs/results"))
    out_timestamped: bool = bool(results_cfg.get("timestamped", True))
    filename_suffix: str = str(results_cfg.get("filename_suffix", "")).strip()
    save_fold_results: bool = bool(results_cfg.get("save_fold_results", False))
    suffix = f"_{filename_suffix}" if filename_suffix else ""

    # execution log saving settings
    logging_cfg = cfg.get("logging", {}) or {}
    save_logs = bool(logging_cfg.get("save_logs", True))
    base_log_dir = str(logging_cfg.get("log_dir", "outputs/logs"))
    timestamped = bool(logging_cfg.get("timestamped", True))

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

    print(f"\n==== {mode.upper()}: {skill_name} ====")
    print(f"csv: {experiment.input_path}")
    print(f"n_rows: {len(experiment.df)}, n_cols: {len(experiment.df.columns)}")

    result = run_cross_validation(experiment, cfg, show_progress=True)
    df_fold = result.folds
    df_fold.insert(
        df_fold.columns.get_loc("csv_path"), "selection_strategy", selector_strategy.value
    )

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
        "num_folds": len(experiment.splits),
        **summarize_metrics(experiment, result),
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

    # output directory
    subdir = os.path.join(output_dir, mode, "sim_results")
    if out_timestamped:
        subdir = os.path.join(subdir, run_id)

    # save results CSV
    if save_csv:
        os.makedirs(subdir, exist_ok=True)

        # save summary results
        out_name = f"{mode}_results_rc{rc_str}_ri{ri_str}{suffix}.csv"
        out_path = os.path.join(subdir, out_name)
        results_df.to_csv(out_path, index=False)
        print(f"\nSaved results to: {out_path}")

    # save fold results CSV
    if save_fold_results:
        os.makedirs(subdir, exist_ok=True)

        fold_out_name = f"{mode}_fold_results_rc{rc_str}_ri{ri_str}{suffix}.csv"
        fold_out_path = os.path.join(subdir, fold_out_name)
        df_fold.to_csv(fold_out_path, index=False)
        print(f"Saved fold results to: {fold_out_path}")

    # save user logs
    logs_all_df: Optional[pd.DataFrame] = None
    if save_logs:
        logs_all_df = result.logs

        log_subdir = os.path.join(base_log_dir, mode)
        if timestamped:
            log_subdir = os.path.join(log_subdir, run_id)

        os.makedirs(log_subdir, exist_ok=True)

        log_out_name = f"{mode}_user_logs_rc{rc_str}_ri{ri_str}{suffix}.csv"
        log_out_path = os.path.join(log_subdir, log_out_name)
        logs_all_df.to_csv(log_out_path, index=False)
        print(f"Saved user logs to: {log_out_path}")

    # Save the effective config next to the results, or next to the logs if only
    # logs are saved.
    config_name = f"{mode}_config_rc{rc_str}_ri{ri_str}{suffix}.yaml"
    if save_csv or save_fold_results:
        save_run_config(cfg, subdir, config_name)
    elif logs_all_df is not None:
        save_run_config(cfg, log_subdir, config_name)

    print(f"\n=== {mode.upper()} Simulation Completed ===")
    return results_df, logs_all_df


if __name__ == "__main__":
    args = _parse_args()
    run_simulations(config_path=args.config, mode_override=args.mode)
