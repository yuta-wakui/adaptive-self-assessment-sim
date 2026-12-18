"""Unit tests for prediction metrics at the overall confidence threshold.

Copyright (c) 2026 Yuta Wakui
Licensed under the MIT License.
"""

import pandas as pd
import pytest

from adaptive_self_assessment.simulation.metrics import summarize_prediction_metrics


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
