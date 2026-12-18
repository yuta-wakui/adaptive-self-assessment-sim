
"""Simulation module for DSA non-adaptive self-assessment.

Copyright (c) 2026 Yuta Wakui
Licensed under the MIT License.
"""

import time
from typing import Any, Dict, List, Tuple

import pandas as pd

from adaptive_self_assessment.components.model_store import ModelStore
from adaptive_self_assessment.components.predictor import predict_overall_dsa
from adaptive_self_assessment.simulation.config import load_app_config
from adaptive_self_assessment.simulation.metrics import (
    summarize_log_stats,
    summarize_prediction_metrics,
    validate_columns,
)
from adaptive_self_assessment.simulation.preprocessing import (
    mark_evaluated,
    remove_rare_classes,
    require_multiple_classes,
)


def run_non_adaptive_dsa_simulation(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cfg: Dict[str, Any],
    fold: int = 0,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Run a non-adaptive self-assessment simulation for DSA.

    All actual current checklist responses and past assessment values
    are available for overall assessment prediction. No question
    selection or item complementation is performed.

    Parameters
    ----------
    train_df : pd.DataFrame
        Training data for the current fold.
    test_df : pd.DataFrame
        Test respondents for the current fold.
    cfg : Dict[str, Any]
        Simulation configuration.
    fold : int
        Current cross-validation fold number.

    Returns
    -------
    Dict[str, Any]
        Fold-level simulation metrics.
    pd.DataFrame
        Detailed per-respondent logs.

    Raises
    ------
    ValueError
        If required inputs or data columns are missing.
    """
    if cfg is None:
        raise ValueError("config must be provided.")
    if train_df is None or test_df is None:
        raise ValueError("train_df and test_df must be provided.")

    app = load_app_config(cfg)

    RI_THRESHOLD = app.thresholds.ri

    id_col = app.common_data.id_col
    skill_name = app.common_data.skill_name or "unknown_skill"

    pra_col = app.dsa_data.past_overall_col
    pca_cols = app.dsa_data.past_item_cols
    ra_col = app.dsa_data.current_overall_col
    ca_cols = app.dsa_data.current_item_cols

    required = [id_col, pra_col, ra_col] + pca_cols + ca_cols

    validate_columns(train_df, required, "train_df")
    validate_columns(test_df, required, "test_df")

    # Rare classes are identified in and removed from the training data only.
    min_class_ratio = app.common_data.min_class_ratio
    train_df, preprocessing_stats = remove_rare_classes(
        train_df, ra_col, min_class_ratio
    )
    require_multiple_classes(train_df, ra_col, fold)

    overall_model_type = app.overall_model.type
    cv_seed = int(app.cv.random_seed)

    store = ModelStore()
    logs: List[Dict[str, Any]] = []

    for _, user in test_df.iterrows():
        user_id = user[id_col]

        # Use past assessment values and all actual current responses.
        Pra: int = int(user[pra_col])
        Pca: Dict[str, int] = {
            c: int(user[c]) for c in pca_cols
        }
        Ca: Dict[str, int] = {
            c: int(user[c]) for c in ca_cols
        }

        fit_time_before = store.fit_time
        start_time = time.perf_counter()

        # Predict the current overall assessment.
        Ra_pred, Ra_conf = predict_overall_dsa(
            Pra=Pra,
            Pca=Pca,
            Ca=Ca,
            df_train=train_df,
            cfg=cfg,
            fold=fold,
            store=store,
            random_state=cv_seed,
        )

        time_log = time.perf_counter() - start_time
        # Models are cached within a fold, so fitting is charged to whichever
        # respondent needs a model first. It is reported separately.
        fit_time = store.fit_time - fit_time_before

        actual_Ra = int(user[ra_col])
        is_confident = float(Ra_conf) >= RI_THRESHOLD

        user_log = {
            "user_id": user_id,
            "skill": skill_name,
            "actual_ra": actual_Ra,
            "predicted_ra": int(Ra_pred),
            "confidence": float(Ra_conf),
            "is_confident": bool(is_confident),
            "correct": int(int(Ra_pred) == int(actual_Ra)),
            "total_questions": len(ca_cols),
            "num_answered_questions": len(ca_cols),
            "num_complemented_questions": 0,
            "complement_accuracy": None,
            "answered_items": sorted(Ca.keys()),
            "complemented_items": [],
            "response_time": float(time_log),
            "fit_time": fit_time,
            "selection_time": 0.0,
            "prediction_time": time_log - fit_time,
            "RC_THRESHOLD": None,
            "RI_THRESHOLD": float(RI_THRESHOLD),
            "num_train": len(train_df),
            "model_type": overall_model_type,
            "selector_strategy": None,
            "user_seed": None,
            "cv_seed": cv_seed,
            "fold": fold,
        }

        logs.append(user_log)

    logs_df = pd.DataFrame(logs)
    logs_df, evaluation_stats = mark_evaluated(
        logs_df, train_df[ra_col], min_class_ratio
    )

    pred_metrics = summarize_prediction_metrics(logs_df)
    log_stats = summarize_log_stats(
        logs_df,
        total_questions=len(ca_cols),
    )

    sim_results: Dict[str, Any] = {
        "skill": skill_name,
        "model_type": overall_model_type,
        "RC_THRESHOLD": None,
        "RI_THRESHOLD": float(RI_THRESHOLD),
        "num_train": len(train_df),
        "num_test": len(test_df),
        "selector_strategy": None,
        **pred_metrics,
        **log_stats,
        **preprocessing_stats,
        **evaluation_stats,
    }

    return sim_results, logs_df