
"""Simulation module for DSA adaptive self-assessment.

Copyright (c) 2026 Yuta Wakui
Licensed under the MIT License.
"""

import time
from typing import Any, Dict, List, Tuple

import pandas as pd

from adaptive_self_assessment.components.model_store import ModelStore
from adaptive_self_assessment.components.predictor import (
    predict_item_dsa,
    predict_overall_dsa,
)
from adaptive_self_assessment.components.rng import make_selector_seed
from adaptive_self_assessment.components.selector import (
    QuestionSelector,
    prepare_selection,
)
from adaptive_self_assessment.simulation.config import load_app_config
from adaptive_self_assessment.simulation.metrics import (
    ComplementedItem,
    complement_accuracy,
    summarize_ig_diagnostics,
    summarize_log_stats,
    summarize_prediction_metrics,
    validate_columns,
)
from adaptive_self_assessment.simulation.preprocessing import (
    mark_evaluated,
    remove_rare_classes,
    require_multiple_classes,
)


def run_dsa_simulation(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cfg: Dict[str, Any],
    fold: int = 0,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Run an adaptive self-assessment simulation for DSA.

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
        Fold-level simulation metrics, including IG diagnostics when used.
    pd.DataFrame
        Detailed per-respondent logs.
    """
    if cfg is None:
        raise ValueError("config must be provided.")
    if train_df is None or test_df is None:
        raise ValueError("train_df and test_df must be provided.")

    app = load_app_config(cfg)
    RC_THRESHOLD = app.thresholds.rc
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
    logs: List[Dict[str, Any]] = []
    store = ModelStore()
    cv_seed = int(app.cv.random_seed)
    selector_strategy = app.selector.strategy

    # Prepare fold-specific resources using training data only.
    preparation_start = time.perf_counter()
    selection = prepare_selection(
        train_df=train_df,
        item_cols=ca_cols,
        target_col=ra_col,
        strategy=selector_strategy,
        past_cols=[*pca_cols, pra_col],
        random_state=cv_seed,
        fold=fold,
        ig_config=app.selector.information_gain,
    )
    selection_preparation_time = time.perf_counter() - preparation_start

    for _, user in test_df.iterrows():
        user_id = user[id_col]
        Pra: int = int(user[pra_col])
        Pca: Dict[str, int] = {c: int(user[c]) for c in pca_cols}
        past_values: Dict[str, int] = {**Pca, pra_col: Pra}

        C: List[str] = ca_cols.copy()
        Ca: Dict[str, int] = {}
        answered_items: List[str] = []
        complemented_items: List[ComplementedItem] = []

        seed = make_selector_seed(
            cv_seed=cv_seed, fold=fold, user_id=user_id
        )
        selector = QuestionSelector(
            strategy=selector_strategy,
            seed=seed,
            importance_order=selection.importance_order,
            redundancy=selection.redundancy,
            ig_estimator=selection.ig_estimator,
        )

        fit_time_before = store.fit_time
        selection_time = 0.0
        start_time = time.perf_counter()

        # Repeat until all items are answered or complemented.
        while C:
            # Only available response values (and DSA history) reach the selector.
            # Unknown current true values and the current overall score do not.
            selection_start = time.perf_counter()
            ci = selector.select(
                C,
                A=list(Ca.keys()),
                known=Ca,
                past=past_values,
            )
            selection_time += time.perf_counter() - selection_start

            # Reveal the actual response only after selecting the question.
            answer = int(user[ci])
            Ca[ci] = answer
            C.remove(ci)
            answered_items.append(ci)

            Rc_preds, Rc_confidences = predict_item_dsa(
                Pra=Pra,
                Pca=Pca,
                Ca=Ca,
                C=C,
                df_train=train_df,
                cfg=cfg,
                fold=fold,
                store=store,
                random_state=cv_seed,
            )

            # Complement remaining items that meet the confidence threshold.
            for item in C[:]:
                conf = float(Rc_confidences.get(item, 0.0))
                if conf >= RC_THRESHOLD:
                    pred_value = int(Rc_preds[item])
                    Ca[item] = pred_value
                    C.remove(item)

                    # The true value is used only for evaluation, not selection.
                    actual_value = int(user[item])
                    complemented_items.append(
                        (item, pred_value, conf, actual_value)
                    )

        # Predict the overall score after all current items are available.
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
        is_confident = Ra_conf >= RI_THRESHOLD
        comp_acc, correct_comp_items = complement_accuracy(
            complemented_items
        )

        user_log = {
            "user_id": user_id,
            "skill": skill_name,
            "total_questions": len(ca_cols),
            "num_answered_questions": len(answered_items),
            "num_complemented_questions": len(complemented_items),
            "predicted_ra": int(Ra_pred),
            "actual_ra": actual_Ra,
            "confidence": float(Ra_conf),
            "is_confident": bool(is_confident),
            "correct": int(int(Ra_pred) == int(actual_Ra)),
            "complement_accuracy": comp_acc,
            "answered_items": answered_items,
            "complemented_items": complemented_items,
            "correct_complement_items": correct_comp_items,
            "response_time": float(time_log),
            "fit_time": fit_time,
            "selection_time": selection_time,
            "prediction_time": time_log - fit_time - selection_time,
            "RC_THRESHOLD": float(RC_THRESHOLD),
            "RI_THRESHOLD": float(RI_THRESHOLD),
            "num_train": len(train_df),
            "model_type": overall_model_type,
            "selector_strategy": selector_strategy.value,
            "user_seed": seed,
            "cv_seed": cv_seed,
            "fold": fold,
        }

        if selector.ig_diagnostics is not None:
            user_log.update(selector.ig_diagnostics.as_dict())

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
    ig_stats = summarize_ig_diagnostics(logs_df)

    sim_results: Dict[str, Any] = {
        "skill": skill_name,
        "model_type": overall_model_type,
        "RC_THRESHOLD": RC_THRESHOLD,
        "RI_THRESHOLD": RI_THRESHOLD,
        "num_train": len(train_df),
        "num_test": len(test_df),
        "selector_strategy": selector_strategy.value,
        **pred_metrics,
        **log_stats,
        "selection_preparation_time": selection_preparation_time,
        **ig_stats,
        **preprocessing_stats,
        **evaluation_stats,
    }

    return sim_results, logs_df