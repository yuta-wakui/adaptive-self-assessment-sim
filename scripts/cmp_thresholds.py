"""Compare confidence thresholds for adaptive self-assessment simulations.

Copyright (c) 2026 Yuta Wakui
Licensed under the MIT License.
"""

import argparse
import os
from datetime import datetime
from numbers import Real
from typing import Any, Dict, List, Optional

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from adaptive_self_assessment.simulation.config import MODES, apply_mode
from adaptive_self_assessment.simulation.experiment import (
    load_config,
    load_experiment,
    run_cross_validation,
    save_run_config,
    summarize_diagnostics,
    summarize_metrics,
)
from adaptive_self_assessment.simulation.metrics import (
    select_evaluated,
    summarize_fold_totals,
)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="Path to config.yaml")
    p.add_argument(
        "--mode", choices=MODES, required=True,
        help="Execution mode: ssa (single) or dsa (dual self-assessment)",
    )
    p.add_argument("--outdir", default="outputs/results/cmp_thresholds")
    p.add_argument("--no_user_logs", action="store_true")
    return p.parse_args()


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
    if any(isinstance(value, bool) or not isinstance(value, Real) for value in values):
        raise ValueError(f"thresholds.{name} must contain numeric thresholds.")
    result = [float(value) for value in values]
    if any(not 0.0 <= value <= 1.0 for value in result):
        raise ValueError(f"thresholds.{name} values must be in [0, 1].")
    if len(set(result)) != len(result):
        raise ValueError(f"thresholds.{name} values must be distinct.")
    return result


def _metrics_over_threshold_by_ri(logs_df: pd.DataFrame, ri: float) -> Dict[str, Optional[float]]:
    """Recompute conditional prediction metrics at a given RI threshold.

    Respondents are pooled across folds. Those excluded from the evaluation
    because of a rare overall score class are ignored.

    Parameters
    ----------
    logs_df : pd.DataFrame
        Combined respondent logs.
    ri : float
        Overall prediction confidence threshold.

    Returns
    -------
    Dict[str, Optional[float]]
        Accuracy, macro F1, and coverage as fractions (acc, f1, cov).
    """
    logs_df = select_evaluated(logs_df)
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

    acc = float(accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, average="macro"))
    cov = float(len(confident_df) / len(logs_df))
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
    experiment = load_experiment(cfg)
    app, mode = experiment.app, experiment.mode
    selector_strategy = app.selector.strategy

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

    # output base
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_base = os.path.join(output_dir, mode, run_id)
    os.makedirs(out_base, exist_ok=True)
    save_run_config(cfg, out_base, f"{mode}_threshold_comparison_config.yaml")

    comparison_rows: List[Dict[str, Any]] = []

    for RC in rc_values:
        cfg_g = {**cfg, "thresholds": {**thresholds_cfg, "RC": RC}}

        print(f"\n=== {mode.upper()} Grid: RC={RC} ===")
        result = run_cross_validation(experiment, cfg_g)
        logs_all_df = result.logs.assign(mode=mode)

        # Metrics at the configured RI are replaced by the RI grid below.
        metrics = {
            name: value
            for name, value in summarize_metrics(experiment, result).items()
            if not name.endswith("_over_threshold")
        }

        row = {
            "mode": mode,
            "skill_name": app.common_data.skill_name,
            "model(overall)": app.overall_model.type,
            "csv_path": experiment.input_path,
            "cv_seed": app.cv.random_seed,
            "RC_THRESHOLD": RC,
            "cv_method": app.cv.method,
            "selection_strategy": selector_strategy.value,
            "num_folds": len(experiment.splits),
            **metrics,
            **summarize_diagnostics(result, selector_strategy),
            **summarize_fold_totals(result.folds),
        }

        # vary RI and compute metrics
        for RI in ri_values:
            ri_key = _to_p_str(RI)  # e.g. 0.8 -> 0p80
            m = _metrics_over_threshold_by_ri(logs_all_df, RI)
            row[f"acc_ri{ri_key}"] = m["acc"]
            row[f"f1_ri{ri_key}"] = m["f1"]
            row[f"cov_ri{ri_key}"] = m["cov"]

        comparison_rows.append(row)

        if save_user_logs and save_logs:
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
    cfg = apply_mode(load_config(args.config), args.mode)
    compare_thresholds(
        cfg=cfg,
        output_dir=args.outdir,
        save_user_logs=(not args.no_user_logs),
    )
