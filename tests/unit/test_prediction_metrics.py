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
