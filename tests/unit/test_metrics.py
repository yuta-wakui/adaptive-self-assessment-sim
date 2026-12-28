"""Unit tests for prediction, imputation and computation time metrics.

Copyright (c) 2026 Yuta Wakui
Licensed under the MIT License.
"""

import pandas as pd
import pytest

from adaptive_self_assessment.simulation.metrics import (
    TIME_COLS,
    summarize_fold_totals,
    summarize_log_stats,
    summarize_prediction_metrics,
    summarize_times,
)


@pytest.mark.parametrize("confident, coverage", [
    ([False, False], 0.0), ([True, False], 0.5), ([True, True], 1.0),
])
def test_coverage_is_defined_for_any_number_of_confident_predictions(confident, coverage):
    logs = pd.DataFrame({
        "actual_ra": [1, 2], "predicted_ra": [1, 1], "is_confident": confident,
    })
    metrics = summarize_prediction_metrics(logs)
    assert metrics["coverage_over_threshold"] == coverage
    # Conditional performance stays undefined without confident predictions.
    assert (metrics["accuracy_over_threshold"] is None) == (coverage == 0.0)
    assert (metrics["f1_macro_over_threshold"] is None) == (coverage == 0.0)


def test_empty_logs_have_undefined_coverage():
    assert summarize_prediction_metrics(pd.DataFrame())["coverage_over_threshold"] is None


def test_prediction_metrics_match_hand_calculation():
    logs = pd.DataFrame({
        "actual_ra": [1, 1, 1, 2, 2, 3],
        "predicted_ra": [1, 1, 2, 2, 1, 1],
        "is_confident": [True, False, True, True, False, True],
    })
    metrics = summarize_prediction_metrics(logs)
    # Class F1: 4/7 (TP 2, FP 2, FN 1), 1/2 (TP 1, FP 1, FN 1) and 0.
    assert metrics["accuracy_all"] == pytest.approx(3 / 6)
    assert metrics["f1_macro_all"] == pytest.approx((4 / 7 + 1 / 2 + 0) / 3)
    # Confident predictions: 1->1, 1->2, 2->2, 3->1; class F1 1/2, 2/3 and 0.
    assert metrics["accuracy_over_threshold"] == pytest.approx(2 / 4)
    assert metrics["f1_macro_over_threshold"] == pytest.approx((1 / 2 + 2 / 3 + 0) / 3)
    assert metrics["coverage_over_threshold"] == pytest.approx(4 / 6)


def test_confident_accuracy_uses_confident_predictions_only():
    logs = pd.DataFrame({
        "actual_ra": [1, 2, 2], "predicted_ra": [1, 1, 1],
        "is_confident": [True, False, False],
    })
    metrics = summarize_prediction_metrics(logs)
    assert metrics["accuracy_over_threshold"] == 1.0
    assert metrics["accuracy_all"] == pytest.approx(1 / 3)


def _flag_logs(is_confident, is_evaluated):
    return pd.DataFrame({
        "actual_ra": [1, 2, 2, 3],
        "predicted_ra": [1, 2, 1, 3],
        "is_confident": is_confident,
        "is_evaluated": is_evaluated,
    })


@pytest.mark.parametrize("is_confident, is_evaluated", [
    ([True, False, True, False], [True, True, True, False]),
    (["True", "False", "True", "False"], ["True", "True", "True", "False"]),
    (["true", "FALSE", " True ", "false"], ["TRUE", "true", "True", "False"]),
    ([1, 0, 1, 0], [1, 1, 1, 0]),
    ([1.0, 0.0, 1.0, 0.0], [1.0, 1.0, 1.0, 0.0]),
])
def test_flags_are_read_without_implicit_truthiness(is_confident, is_evaluated):
    metrics = summarize_prediction_metrics(_flag_logs(is_confident, is_evaluated))
    # Evaluated: rows 0-2; confident among them: rows 0 and 2.
    assert metrics["accuracy_all"] == pytest.approx(2 / 3)
    assert metrics["coverage_over_threshold"] == pytest.approx(2 / 3)
    assert metrics["accuracy_over_threshold"] == pytest.approx(1 / 2)


@pytest.mark.parametrize("column, values", [
    ("is_confident", [True, None, True, False]),
    ("is_confident", ["True", "maybe", "True", "False"]),
    ("is_evaluated", [True, True, float("nan"), True]),
    ("is_evaluated", [1, 2, 1, 1]),
    ("is_evaluated", ["yes", "no", "yes", "yes"]),
])
def test_invalid_flags_are_rejected(column, values):
    logs = _flag_logs([True] * 4, [True] * 4).assign(**{column: values})
    with pytest.raises(ValueError, match=f"{column} must contain True/False"):
        summarize_prediction_metrics(logs)


def test_flags_survive_a_csv_round_trip(tmp_path):
    logs = _flag_logs([True, False, True, False], [True, True, True, False])
    path = tmp_path / "logs.csv"
    logs.to_csv(path, index=False)
    expected = summarize_prediction_metrics(logs)
    assert summarize_prediction_metrics(pd.read_csv(path)) == expected
    # Missing values make pandas read the flags as strings.
    logs.assign(note=[None, "x", None, None]).astype({"is_confident": object}).to_csv(
        path, index=False
    )
    text = pd.read_csv(path, dtype={"is_confident": str})
    assert summarize_prediction_metrics(text) == expected


def _logs(counts, accuracies):
    return pd.DataFrame({
        "num_answered_questions": [10 - n for n in counts],
        "num_complemented_questions": counts,
        "complement_accuracy": accuracies,
        "response_time": [1.0] * len(counts),
    })


def test_pooled_accuracy_weights_imputed_responses_equally():
    stats = summarize_log_stats(_logs([1, 9, 0], [0.0, 1.0, None]), 10)
    assert "avg_complement_accuracy" not in stats
    assert stats["pooled_complement_accuracy"] == 0.9
    assert (stats["num_complemented_correct"], stats["num_complemented_total"]) == (9, 10)


def test_pooled_accuracy_is_undefined_without_imputation():
    stats = summarize_log_stats(_logs([0, 0], [None, None]), 10)
    assert stats["pooled_complement_accuracy"] is None
    assert stats["num_complemented_total"] == 0
    assert summarize_fold_totals(pd.DataFrame([stats]))["pooled_complement_accuracy"] is None


def test_pooled_accuracy_across_folds_uses_counts():
    folds = pd.DataFrame([
        summarize_log_stats(_logs([1], [0.0]), 10),
        summarize_log_stats(_logs([3], [2 / 3]), 10),
    ])
    assert summarize_fold_totals(folds)["pooled_complement_accuracy"] == 0.5


def test_fold_totals_report_the_class_merge_once_for_the_data():
    folds = pd.DataFrame([summarize_log_stats(_logs([1], [1.0]), 10)] * 2)
    assert "merged_classes" not in summarize_fold_totals(folds)
    folds["merged_classes"] = '{"1": 2}'
    folds["class_counts_before_merge"] = '{"1": 2, "2": 30}'
    totals = summarize_fold_totals(folds)
    assert totals["merged_classes"] == '{"1": 2}'
    assert totals["class_counts_before_merge"] == '{"1": 2, "2": 30}'


def test_times_include_excluded_respondents_and_sum_fitting_per_fold():
    logs = pd.DataFrame({
        "fold": [0, 0, 1, 1],
        "is_evaluated": [True, False, True, True],
        "fit_time": [0.0, 4.0, 2.0, 0.0],
        "selection_time": [1.0, 3.0, 1.0, 1.0],
        "prediction_time": [1.0, 1.0, 1.0, 1.0],
    })
    logs["response_time"] = logs[list(TIME_COLS)].sum(axis=1)
    times = summarize_times(logs)
    # Fold 0 fitted for 4 s through an excluded respondent, fold 1 for 2 s.
    assert times["fit_time_per_fold"] == 3.0
    assert times["avg_selection_time"] == 1.5
    assert times["avg_response_time"] == pytest.approx(logs["response_time"].mean())
    assert times["max_response_time"] == 8.0
    logs = logs.assign(
        num_answered_questions=10, num_complemented_questions=0, complement_accuracy=None
    )
    stats = summarize_log_stats(logs, 10)
    assert {name: stats[name] for name in times} == times
