"""Compare predictive model parameters under fixed experimental conditions.

Copyright (c) 2026 Yuta Wakui
Licensed under the MIT License.
"""

import argparse
import copy
import json
import os
from itertools import product
from typing import Any, Dict, List

import pandas as pd

from adaptive_self_assessment.components.predictor import estimator_params
from adaptive_self_assessment.simulation.config import MODES, apply_mode, load_output_settings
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


def _expand_grid(grid: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Expand the parameter grid and return all parameter combinations.
    e.g., {"C": [0.1, 1.0], "solver": ["lbfgs", "liblinear"]}
    -> [{"C": 0.1, "solver": "lbfgs"}, {"C": 0.1, "solver": "liblinear"},
        {"C": 1.0, "solver": "lbfgs"}, {"C": 1.0, "solver": "liblinear"}]
    """
    if not grid:
        return [{}]

    keys = list(grid.keys())
    values_list = []
    for k in keys:
        v = grid[k]
        values_list.append(v if isinstance(v, list) else [v])

    combos: List[Dict[str, Any]] = []
    for combination in product(*values_list):
        combos.append(dict(zip(keys, combination)))
    return combos

def _merge_params(base: Dict[str, Any], extra: Dict[str, Any]) -> Dict[str, Any]:
    """
    Merge extra parameters into base parameters, overriding existing values, and return the result.
    """
    out = dict(base or {})
    for k, v in extra.items():
        out[k] = v
    return out

def compare_params(
    cfg: Dict[str, Any],
    output_dir: str = "outputs/results/cmp_params",
    save_user_logs: bool = True,
) -> pd.DataFrame:
    """Compare item and overall model parameter combinations.

    Question selection and IG model settings remain fixed. Metrics and IG
    diagnostics pool the respondents of all folds, for both k-fold and LOO.
    item_params and overall_params record, as JSON, the parameters passed to the
    estimators: the fixed settings of the predictor, overridden by the configured
    params, overridden by the grid values. Defaults inside scikit-learn are not
    included. C of logistic regression is recorded as configured; scikit-learn
    1.10 and later receive it as alpha = 1 / C, which gives the same model.

    Parameters
    ----------
    cfg : Dict[str, Any]
        Simulation configuration, including model parameter grids.
    output_dir : str
        Base directory for comparison results.
    save_user_logs : bool
        Whether to save respondent logs for each combination, subject to
        the logging configuration.

    Returns
    -------
    pd.DataFrame
        One row per parameter combination.
    """
    experiment = load_experiment(cfg)
    app, mode = experiment.app, experiment.mode
    selector_strategy = app.selector.strategy
    RC_THRESHOLD = app.thresholds.rc
    RI_THRESHOLD = app.thresholds.ri

    # ---- model ----
    # Omitted or null sections use the defaults validated by load_experiment.
    model_cfg = cfg.get("model") or {}
    item_cfg = model_cfg.get("item_model") or {}
    overall_cfg = model_cfg.get("overall_model") or {}
    item_type = app.item_model.type
    overall_type = app.overall_model.type

    item_params_base = app.item_model.params
    overall_params_base = app.overall_model.params

    item_grid = (item_cfg.get("param_grid") or {}).get(item_type) or {}
    overall_grid = (overall_cfg.get("param_grid") or {}).get(overall_type) or {}

    item_param_combos = _expand_grid(item_grid)
    overall_param_combos = _expand_grid(overall_grid)

    total_combos = len(item_param_combos) * len(overall_param_combos)
    if total_combos == 0:
        raise ValueError("Parameter grids must contain at least one combination.")

    # ---- outputs ----
    # Fix the output paths and refuse to overwrite earlier results before running.
    out = load_output_settings(cfg)
    save_logs = save_user_logs and out.save_logs
    log_dir = os.path.join(out.log_dir, mode, "user_logs_params")
    run_id = reserve_run_id(
        [os.path.join(output_dir, mode)]
        + ([log_dir] if save_logs and out.logs_timestamped else [])
    )
    out_base = os.path.join(output_dir, mode, run_id)
    log_subdir = os.path.join(log_dir, run_id) if out.logs_timestamped else log_dir
    log_paths = [
        os.path.join(log_subdir, f"{mode}_user_logs_combo{n:03d}.csv")
        for n in range(1, total_combos + 1)
    ]
    if save_logs:
        require_new_files(log_paths)
    save_run_config(cfg, out_base, f"{mode}_params_comparison_config.yaml")

    comparison_rows: List[Dict[str, Any]] = []
    combo_no = 0

    for item_var in item_param_combos:
        for overall_var in overall_param_combos:
            combo_no += 1
            # Build the configuration for this combination.
            cfg_g = copy.deepcopy(cfg)

            # set model params (sections may be omitted or null)
            cfg_g["model"] = cfg_g.get("model") or {}
            for kind in ("item_model", "overall_model"):
                cfg_g["model"][kind] = cfg_g["model"].get(kind) or {}

            cfg_g["model"]["item_model"]["type"] = item_type
            cfg_g["model"]["overall_model"]["type"] = overall_type
            cfg_g["model"]["item_model"]["params"] = _merge_params(item_params_base, item_var)
            cfg_g["model"]["overall_model"]["params"] = _merge_params(overall_params_base, overall_var)

            print(f"\n=== {mode.upper()} Combo {combo_no}/{total_combos} ===")
            print(f"  thresholds: RC={RC_THRESHOLD}, RI={RI_THRESHOLD}")
            print(f"  item: type={item_type}, params={cfg_g['model']['item_model']['params']}")
            print(f"  overall: type={overall_type}, params={cfg_g['model']['overall_model']['params']}")

            result = run_cross_validation(experiment, cfg_g)
            logs_all_df = result.logs.assign(
                mode=mode,
                RC_THRESHOLD=RC_THRESHOLD,
                RI_THRESHOLD=RI_THRESHOLD,
                combo=combo_no,
                **{f"item_param_{k}": v for k, v in item_var.items()},
                **{f"overall_param_{k}": v for k, v in overall_var.items()},
            )

            row: Dict[str, Any] = {
                "mode": mode,
                "skill_name": app.common_data.skill_name,
                "csv_path": experiment.input_path,
                "cv_seed": app.cv.random_seed,
                "RC_THRESHOLD": RC_THRESHOLD,
                "RI_THRESHOLD": RI_THRESHOLD,
                "cv_method": app.cv.method,
                "num_folds": len(experiment.splits),
                "selection_strategy": selector_strategy.value,
                "combo_no": combo_no,
                "item_type": item_type,
                "overall_type": overall_type,
                "item_params": json.dumps(estimator_params(
                    item_type, cfg_g["model"]["item_model"]["params"], app.cv.random_seed
                ), sort_keys=True),
                "overall_params": json.dumps(estimator_params(
                    overall_type, cfg_g["model"]["overall_model"]["params"], app.cv.random_seed
                ), sort_keys=True),
                **summarize_metrics(experiment, result),
                **summarize_diagnostics(result, selector_strategy),
                **summarize_fold_totals(result.folds),
            }

            # flatten variable params for easy filtering/sorting
            for k, v in item_var.items():
                row[f"item_param_{k}"] = v
            for k, v in overall_var.items():
                row[f"overall_param_{k}"] = v

            comparison_rows.append(row)

            if save_logs:
                os.makedirs(log_subdir, exist_ok=True)
                logs_all_df.to_csv(log_paths[combo_no - 1], index=False)
                print(f"Saved user logs: {log_paths[combo_no - 1]}")

    comparison_df = pd.DataFrame(comparison_rows)
    comp_path = os.path.join(out_base, f"{mode}_params_comparison.csv")
    comparison_df.to_csv(comp_path, index=False)
    print(f"\nSaved comparison to: {comp_path}")
    return comparison_df


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="Path to config.yaml")
    p.add_argument(
        "--mode", choices=MODES, required=True,
        help="Execution mode: ssa (single) or dsa (dual self-assessment)",
    )
    p.add_argument("--outdir", default="outputs/results/cmp_params")
    p.add_argument("--no_user_logs", action="store_true")
    args = p.parse_args()

    cfg = apply_mode(load_config(args.config), args.mode)
    compare_params(
        cfg=cfg,
        output_dir=args.outdir,
        save_user_logs=(not args.no_user_logs),
    )