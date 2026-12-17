"""Compare confidence thresholds for adaptive self-assessment simulations.

Copyright (c) 2026 Yuta Wakui
Licensed under the MIT License.
"""

import argparse
import os
import warnings
from datetime import datetime
from typing import Any, Dict, List, Optional

import pandas as pd
import yaml
from sklearn.model_selection import KFold, LeaveOneOut, StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score

from adaptive_self_assessment.simulation.adaptive_ssa import run_ssa_simulation
from adaptive_self_assessment.simulation.adaptive_dsa import run_dsa_simulation

from adaptive_self_assessment.components.selector import IG_STRATEGIES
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
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="Path to config.yaml")
    p.add_argument(
        "--mode", choices=MODES, default=None,
        help="Execution mode, overriding the config file",
    )
    p.add_argument("--outdir", default="outputs/results/cmp_thresholds")
    p.add_argument("--no_user_logs", action="store_true")
    return p.parse_args()

def _load_config(path: str) -> Dict[str, Any]:
    """Load a YAML configuration mapping.

    Parameters
    ----------
    path : str
        Path to the YAML configuration file.

    Returns
    -------
    Dict[str, Any]
        Configuration mapping.
    """
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError("Configuration must be a YAML mapping.")
    return cfg


def _calc_mean(df: pd.DataFrame, col: str) -> Optional[float]:
    """Calculate the mean of a column, excluding missing values.

    Parameters
    ----------
    df : pd.DataFrame
        Fold-level results.
    col : str
        Column to aggregate.

    Returns
    -------
    Optional[float]
        Mean, or None if no valid values exist.
    """
    if col not in df.columns or df.empty:
        return None
    s = df[col].dropna()
    if s.empty:
        return None
    return float(s.mean())

def _to_p_str(x: float) -> str:
    # Preserve two decimal places for existing thresholds without rounding others.
    s = str(float(x))
    if "e" not in s and "." in s:
        whole, fraction = s.split(".")
        s = whole + "." + fraction.ljust(2, "0")
    return s.replace(".", "p")


def _validate_grid(values: Any, name: str) -> List[float]:
    """Validate a nonempty grid of distinct confidence thresholds."""
    if not isinstance(values, list) or not values:
        raise ValueError(f"thresholds.{name} must be a nonempty list.")
    if any(isinstance(value, bool) for value in values):
        raise ValueError(f"thresholds.{name} must contain numeric thresholds.")
    result = [float(value) for value in values]
    if any(not 0.0 <= value <= 1.0 for value in result):
        raise ValueError(f"thresholds.{name} values must be in [0, 1].")
    if len(set(result)) != len(result):
        raise ValueError(f"thresholds.{name} values must be distinct.")
    return result


def _metrics_over_threshold_by_ri(logs_df: pd.DataFrame, ri: float) -> Dict[str, Optional[float]]:
    """Recompute conditional prediction metrics at a given RI threshold.

    Parameters
    ----------
    logs_df : pd.DataFrame
        Combined respondent logs.
    ri : float
        Overall prediction confidence threshold.

    Returns
    -------
    Dict[str, Optional[float]]
        Accuracy, macro F1, and coverage in percent (acc, f1, cov).
    """
    if logs_df is None or logs_df.empty:
        return {"acc": None, "f1": None, "cov": None}

    required = {"actual_ra", "predicted_ra", "confidence"}
    missing = required - set(logs_df.columns)
    if missing:
        raise ValueError(f"logs_df missing required columns for RI re-aggregation: {missing}")

    confident_df = logs_df[logs_df["confidence"].astype(float) >= float(ri)]
    if confident_df.empty:
        return {"acc": None, "f1": None, "cov": 0.0}

    y_true = confident_df["actual_ra"].astype(int)
    y_pred = confident_df["predicted_ra"].astype(int)

    acc = float(accuracy_score(y_true, y_pred) * 100.0)
    f1 = float(f1_score(y_true, y_pred, average="macro") * 100.0)
    cov = float(len(confident_df) / len(logs_df) * 100.0)
    return {"acc": acc, "f1": f1, "cov": cov}


def compare_thresholds(
    cfg: Dict[str, Any],
    output_dir: str = "outputs/results/cmp_thresholds",
    save_user_logs: bool = True,
) -> pd.DataFrame:
    """Compare RC and RI confidence thresholds using fixed CV splits.

    Simulations run once per RC value. RI-specific metrics are recomputed
    from pooled respondent logs without repeating the simulation.

    Parameters
    ----------
    cfg : Dict[str, Any]
        Simulation configuration.
    output_dir : str
        Base output directory for comparison results.
    save_user_logs : bool
        Whether to save respondent logs for each RC value.

    Returns
    -------
    pd.DataFrame
        One comparison row per RC value.
    """
    # execution mode（SSA/DSA)
    mode = str(cfg.get("mode", "ssa")).lower()
    if mode not in ("ssa", "dsa"):
        raise ValueError(f"Unsupported mode: {mode}")

    app = load_app_config(cfg)
    model_type = app.overall_model.type
    selector_strategy = app.selector.strategy
    is_ig = selector_strategy in IG_STRATEGIES
    data_config = app.ssa_data if mode == "ssa" else app.dsa_data
    input_path = data_config.input_path
    if not input_path or not os.path.exists(input_path):
        raise ValueError(f"Input path does not exist: {input_path}")

    skill_name = app.common_data.skill_name
    ignore_items = app.common_data.ignore_items
    if mode == "ssa":
        ra_col = app.ssa_data.overall_col
        total_q = len(app.ssa_data.item_cols)
    else:
        ra_col = app.dsa_data.current_overall_col
        total_q = len(app.dsa_data.current_item_cols)

    cv_method = app.cv.method
    K = app.cv.folds
    stratified = app.cv.stratified
    random_seed = app.cv.random_seed
    if cv_method == "loo":
        splitter = LeaveOneOut()
    else:
        splitter = (
            StratifiedKFold(n_splits=K, shuffle=True, random_state=random_seed)
            if stratified
            else KFold(n_splits=K, shuffle=True, random_state=random_seed)
        )

    thresholds_cfg = cfg.get("thresholds", {}) or {}
    rc_values = _validate_grid(
        thresholds_cfg.get("rc_grid", [app.thresholds.rc]), "rc_grid"
    )
    ri_values = _validate_grid(
        thresholds_cfg.get("ri_grid", [app.thresholds.ri]), "ri_grid"
    )

    # results saving settings
    logging_cfg = cfg.get("logging", {}) or {}
    save_logs = bool(logging_cfg.get("save_logs", True))
    base_log_dir = logging_cfg.get("log_dir", "outputs/logs")
    timestamped = bool(logging_cfg.get("timestamped", True))

    # load df once
    df = pd.read_csv(input_path)
    drop_cols = [c for c in ignore_items if c in df.columns]
    if drop_cols:
        df = df.drop(columns=drop_cols)

    if ra_col not in df.columns:
        raise ValueError(f"Label column '{ra_col}' not found in {input_path}")

    y = df[ra_col].astype(int).values if cv_method == "kfold" and stratified else None

    # fixed splits for all thresholds
    splits = list(splitter.split(df, y))

    # output base
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_base = os.path.join(output_dir, mode, run_id)
    os.makedirs(out_base, exist_ok=True)
    save_run_config(cfg, out_base, f"{mode}_threshold_comparison_config.yaml")

    comparison_rows: List[Dict[str, Any]] = []

    # choose simulation function
    sim_fn = run_ssa_simulation if mode == "ssa" else run_dsa_simulation

    for RC in rc_values:
        # overwrite RC in cfg
        cfg_g = dict(cfg)
        cfg_g["thresholds"] = dict(cfg.get("thresholds", {}) or {})
        cfg_g["thresholds"]["RC"] = float(RC)

        # prevent per-fold log saving inside sim
        cfg_g["logging"] = dict(cfg.get("logging", {}) or {})
        cfg_g["logging"]["save_logs"] = False

        fold_results: List[Dict[str, Any]] = []
        all_logs: List[pd.DataFrame] = []

        print(f"\n=== {mode.upper()} Grid: RC={RC} ===")

        # CV execution
        for fold, (train_idx, test_idx) in enumerate(splits, start=0):
            train_df = df.iloc[train_idx].copy()
            test_df = df.iloc[test_idx].copy()

            sim_result, logs_df = sim_fn(train_df=train_df, test_df=test_df, cfg=cfg_g, fold=fold)

            sim_result = dict(sim_result)
            sim_result["fold"] = fold
            sim_result["mode"] = mode
            sim_result["csv_path"] = input_path
            fold_results.append(sim_result)

            logs_df = logs_df.copy()
            logs_df["fold"] = fold
            logs_df["mode"] = mode
            logs_df["RC_THRESHOLD"] = float(RC)
            all_logs.append(logs_df)

        df_fold = pd.DataFrame(fold_results)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            logs_all_df = pd.concat(all_logs, ignore_index=True)

        ig_stats = summarize_ig_diagnostics(logs_all_df) if is_ig else {}
        if is_ig and not ig_stats:
            raise ValueError("Missing IG diagnostics for an IG strategy.")

        # Preserve existing K-Fold means; pool all predictions for LOO.
        if cv_method == "loo":
            pred_metrics = summarize_prediction_metrics(logs_all_df)
            log_stats = summarize_log_stats(logs_all_df, total_questions=total_q)
            metrics = {
                "total_questions": total_q,
                "avg_answered_questions": log_stats["avg_answered_questions"],
                "avg_complemented_questions": log_stats["avg_complemented_questions"],
                "avg_complement_accuracy": log_stats["avg_complement_accuracy"],
                "avg_reduction_rate": log_stats["reduction_rate"],
                "accuracy_all": pred_metrics["accuracy_all"],
                "f1_macro_all": pred_metrics["f1_macro_all"],
                "avg_response_time": log_stats["avg_response_time"],
            }
        else:
            metrics = {
                "total_questions": _calc_mean(df_fold, "total_questions"),
                "avg_answered_questions": _calc_mean(df_fold, "avg_answered_questions"),
                "avg_complemented_questions": _calc_mean(df_fold, "avg_complemented_questions"),
                "avg_complement_accuracy": _calc_mean(df_fold, "avg_complement_accuracy"),
                "avg_reduction_rate": _calc_mean(df_fold, "reduction_rate"),
                "accuracy_all": _calc_mean(df_fold, "accuracy_all"),
                "f1_macro_all": _calc_mean(df_fold, "f1_macro_all"),
                "avg_response_time": _calc_mean(df_fold, "avg_response_time"),
            }

        row = {
            "mode": mode,
            "skill_name": skill_name,
            "model(overall)": model_type,
            "csv_path": input_path,
            "cv_seed": random_seed,
            "RC_THRESHOLD": float(RC),
            "cv_method": cv_method,
            "selection_strategy": selector_strategy.value,
            "num_folds": len(splits),
            **metrics,
            **ig_stats,
            **summarize_fold_totals(df_fold),
        }

        # vary RI and compute metrics
        for RI in ri_values:
            ri_key = _to_p_str(float(RI))  # e.g. 0.8 -> 0p80
            m = _metrics_over_threshold_by_ri(logs_all_df, float(RI))
            row[f"acc_ri{ri_key}"] = m["acc"]
            row[f"f1_ri{ri_key}"] = m["f1"]
            row[f"cov_ri{ri_key}"] = m["cov"]

        comparison_rows.append(row)

        if save_user_logs and save_logs and all_logs:
            log_subdir = os.path.join(base_log_dir, mode, "user_logs_thresholds")
            if timestamped:
                log_subdir = os.path.join(log_subdir, run_id)
            os.makedirs(log_subdir, exist_ok=True)

            log_name = f"{mode}_user_logs_cmp_thresholds_rc{_to_p_str(RC)}.csv"
            logs_all_df.to_csv(os.path.join(log_subdir, log_name), index=False)
            print(f"Saved user logs: {os.path.join(log_subdir, log_name)}")

    comparison_df = pd.DataFrame(comparison_rows)
    comp_path = os.path.join(out_base, f"{mode}_threshold_comparison.csv")
    comparison_df.to_csv(comp_path, index=False)
    print(f"\nSaved comparison to: {comp_path}")
    return comparison_df


if __name__ == "__main__":
    args = _parse_args()
    cfg = override_mode(_load_config(args.config), args.mode)
    compare_thresholds(
        cfg=cfg,
        output_dir=args.outdir,
        save_user_logs=(not args.no_user_logs),
    )