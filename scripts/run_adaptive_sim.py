"""
Run adaptive self-assessment simulations.
This script executes simulations for SSA and DSA based on the provided configuration file.

Copyright (c) 2026 Yuta Wakui
Licensed under the MIT License.
"""

import argparse
import os
import warnings
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import yaml
from sklearn.model_selection import KFold, LeaveOneOut, StratifiedKFold

from adaptive_self_assessment.components.selector import IG_STRATEGIES
from adaptive_self_assessment.simulation.adaptive_dsa import run_dsa_simulation
from adaptive_self_assessment.simulation.adaptive_ssa import run_ssa_simulation
from adaptive_self_assessment.simulation.config import (
    MODES,
    load_app_config,
    override_mode,
    save_run_config,
)
from adaptive_self_assessment.simulation.metrics import (
    summarize_fold_totals,
    summarize_ig_diagnostics,
    summarize_log_stats,
    summarize_prediction_metrics,
)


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


def _load_config(config_path: str = "configs/config.yaml") -> Dict[str, Any]:
    """Load a YAML configuration file.

    Parameters
    ----------
    config_path : str
        Path to the YAML configuration file.

    Returns
    -------
    Dict[str, Any]
        Configuration mapping.

    Raises
    ------
    ValueError
        If the YAML root is not a dictionary.
    """
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError("Configuration must be a YAML mapping.")
    return cfg


def _calc_mean(df: pd.DataFrame, col: str) -> Optional[float]:
    """Calculate the mean of a column, excluding missing values.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing the column.
    col : str
        Column name.

    Returns
    -------
    Optional[float]
        Mean value, or None if no valid values exist.
    """
    if col not in df.columns or df.empty:
        return None
    s = df[col].dropna()
    if s.empty:
        return None
    return float(s.mean())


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
    cfg = override_mode(_load_config(config_path), mode_override)
    app = load_app_config(cfg)

    # Execution mode (SSA/DSA)
    mode: str = str(cfg.get("mode", "ssa")).lower()
    if mode not in ("ssa", "dsa"):
        raise ValueError(f"Unsupported mode: {mode} (expected 'ssa' or 'dsa')")

    # Select the assessment data configuration.
    if mode == "ssa":
        data_config = app.ssa_data
        ra_col = data_config.overall_col
    else:
        data_config = app.dsa_data
        ra_col = data_config.current_overall_col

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

    # data settings
    input_path: str = data_config.input_path
    skill_name: str = app.common_data.skill_name
    ignore_items: List[str] = app.common_data.ignore_items

    if not input_path or not os.path.exists(input_path):
        raise ValueError(f"Input path does not exist: {input_path}")

    # CV settings
    cv_method: str = app.cv.method
    K: int = int(app.cv.folds)
    stratified: bool = bool(app.cv.stratified)
    random_seed: int = int(app.cv.random_seed)

    if cv_method == "loo":
        splitter = LeaveOneOut()
    else:
        splitter = (
            StratifiedKFold(n_splits=K, shuffle=True, random_state=random_seed)
            if stratified
            else KFold(n_splits=K, shuffle=True, random_state=random_seed)
        )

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
    print(f"input: {input_path}")
    print(f"skill: {skill_name}")
    print(f"model(item): {item_model_type}")
    print(f"model(overall): {overall_model_type}")
    print(f"question_selection.strategy: {selector_strategy.value}")
    if selector_strategy in IG_STRATEGIES:
        print(f"question_selection.information_gain: {app.selector.information_gain}")
    print(f"thresholds: RC={RC_THRESHOLD}, RI={RI_THRESHOLD}")
    if cv_method == "loo":
        print(f"cv: method=loo, seed={random_seed}")
    else:
        print(f"cv: method=kfold, folds={K}, stratified={stratified}, seed={random_seed}")

    # load data
    df = pd.read_csv(input_path)

    # drop ignore_items columns
    drop_cols = [col for col in ignore_items if col in df.columns]
    if drop_cols:
        df = df.drop(columns=drop_cols)
        print(f"Dropped ignore_items columns: {drop_cols}")

    print(f"\n==== {mode.upper()}: {skill_name} ====")
    print(f"csv: {input_path}")
    print(f"n_rows: {len(df)}, n_cols: {len(df.columns)}")

    if ra_col not in df.columns:
        raise ValueError(f"Label column '{ra_col}' not found in {input_path}.")

    # for stratifiedKFold
    if cv_method == "loo":
        y = None
        n_splits = len(df)
    else:
        y = df[ra_col].astype(int).values if stratified else None
        n_splits = K

    fold_results: List[Dict[str, Any]] = []
    all_logs: List[pd.DataFrame] = []

    # CV execution
    for fold, (train_idx, test_idx) in enumerate(splitter.split(df, y), start=0):
        print(f"---- {'LOO' if cv_method == 'loo' else 'Fold'} {fold+1}/{n_splits} ----")
        train_df = df.iloc[train_idx].copy()
        test_df = df.iloc[test_idx].copy()

        if mode == "ssa":
            sim_result, logs_df = run_ssa_simulation(train_df=train_df, test_df=test_df, cfg=cfg, fold=fold)
        else:
            sim_result, logs_df = run_dsa_simulation(train_df=train_df, test_df=test_df, cfg=cfg, fold=fold)

        # store fold results
        sim_result = dict(sim_result)
        sim_result["fold"] = fold
        sim_result["mode"] = mode
        sim_result["selection_strategy"] = selector_strategy.value
        sim_result["csv_path"] = input_path
        fold_results.append(sim_result)
        all_logs.append(logs_df)

    df_fold = pd.DataFrame(fold_results)

    # Combine respondent logs once, independently of whether CSV logs are saved.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        logs_all = pd.concat(all_logs, ignore_index=True)

    # Pool counts and scores across folds rather than averaging fold-level rates.
    ig_stats = summarize_ig_diagnostics(logs_all)

    # compute overall metrics
    if cv_method == "loo":
        # calculate metrics from all logs combined
        if mode == "ssa":
            total_q = len(app.ssa_data.item_cols)
        else:
            total_q = len(app.dsa_data.current_item_cols)

        pred_metrics = summarize_prediction_metrics(logs_all)
        log_stats = summarize_log_stats(logs_all, total_questions=total_q)

        accuracy_over_threshold = pred_metrics.get("accuracy_over_threshold")
        f1_macro_over_threshold = pred_metrics.get("f1_macro_over_threshold")
        coverage_over_threshold = pred_metrics.get("coverage_over_threshold")
        accuracy_all = pred_metrics.get("accuracy_all")
        f1_macro_all = pred_metrics.get("f1_macro_all")

        avg_answered_questions = log_stats.get("avg_answered_questions")
        avg_complemented_questions = log_stats.get("avg_complemented_questions")
        avg_complement_accuracy = log_stats.get("avg_complement_accuracy")
        avg_reduction_rate = log_stats.get("reduction_rate")
        avg_response_time = log_stats.get("avg_response_time")

    else:
        # calculate mean metrics across folds
        total_q = _calc_mean(df_fold, "total_questions")
        avg_answered_questions = _calc_mean(df_fold, "avg_answered_questions")
        avg_complemented_questions = _calc_mean(df_fold, "avg_complemented_questions")
        avg_complement_accuracy = _calc_mean(df_fold, "avg_complement_accuracy")
        avg_reduction_rate = _calc_mean(df_fold, "reduction_rate")
        accuracy_over_threshold = _calc_mean(df_fold, "accuracy_over_threshold")
        f1_macro_over_threshold = _calc_mean(df_fold, "f1_macro_over_threshold")
        coverage_over_threshold = _calc_mean(df_fold, "coverage_over_threshold")
        accuracy_all = _calc_mean(df_fold, "accuracy_all")
        f1_macro_all = _calc_mean(df_fold, "f1_macro_all")
        avg_response_time = _calc_mean(df_fold, "avg_response_time")

    # summarize results
    row = {
        "mode": mode,
        "skill_name": skill_name,
        "item_model": item_model_type,
        "overall_model": overall_model_type,
        "selection_strategy": selector_strategy.value,
        "RC_THRESHOLD": RC_THRESHOLD,
        "RI_THRESHOLD": RI_THRESHOLD,
        "cv_method": cv_method,
        "num_folds": n_splits,
        "total_questions": total_q,
        "avg_answered_questions": avg_answered_questions,
        "avg_complemented_questions": avg_complemented_questions,
        "avg_complement_accuracy": avg_complement_accuracy,
        "avg_reduction_rate": avg_reduction_rate,
        "accuracy_over_threshold": accuracy_over_threshold,
        "f1_macro_over_threshold": f1_macro_over_threshold,
        "coverage_over_threshold": coverage_over_threshold,
        "accuracy_all": accuracy_all,
        "f1_macro_all": f1_macro_all,
        "avg_response_time": avg_response_time,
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
    if save_fold_results and fold_results:
        os.makedirs(subdir, exist_ok=True)

        fold_out_name = f"{mode}_fold_results_rc{rc_str}_ri{ri_str}{suffix}.csv"
        fold_out_path = os.path.join(subdir, fold_out_name)
        df_fold.to_csv(fold_out_path, index=False)
        print(f"Saved fold results to: {fold_out_path}")

    # save user logs
    logs_all_df: Optional[pd.DataFrame] = None
    if save_logs and all_logs:
        logs_all_df = logs_all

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