"""Unit tests for missing-value removal and rare overall score classes.

Copyright (c) 2026 Yuta Wakui
Licensed under the MIT License.
"""

import pandas as pd
import pytest

from adaptive_self_assessment.simulation.metrics import (
    summarize_log_stats,
    summarize_prediction_metrics,
)
from adaptive_self_assessment.simulation.preprocessing import (
    mark_evaluated,
    remove_missing_rows,
    remove_rare_classes,
    require_multiple_classes,
)


def test_missing_rows_are_removed_only_for_used_columns():
    raw = pd.DataFrame({
        "id": [1, 2, 3, 4],
        "y": [1, None, 2, 1],
        "q1": [0, 1, 2, None],
        "note": [None, 5, 6, 7],
    })
    out, removed = remove_missing_rows(raw, ["id", "y", "q1"])
    assert out["id"].tolist() == [1, 3]
    assert out.index.tolist() == [0, 1]
    assert removed["id"].tolist() == [2, 4]
    assert out["note"].isna().tolist() == [True, False]
    assert raw["y"].isna().sum() == 1  # input unchanged


def test_columns_read_as_float_because_of_missing_values_become_integers():
    raw = pd.DataFrame({"y": [1, None, 2], "x": [0.5, 1.0, 1.5]})
    out, _ = remove_missing_rows(raw, ["y", "x"])
    assert out["y"].dtype == "int64" and out["y"].tolist() == [1, 2]
    assert out["x"].dtype == "float64"


def test_data_without_missing_values_are_unchanged():
    raw = pd.DataFrame({"y": [1, 2, 1], "q1": [0, 1, 2]})
    out, removed = remove_missing_rows(raw, ["y", "q1"])
    pd.testing.assert_frame_equal(out, raw)
    assert removed.empty


def test_absent_column_or_no_remaining_rows_is_an_error():
    raw = pd.DataFrame({"y": [None, None], "q1": [0, 1]})
    with pytest.raises(ValueError, match="not found"):
        remove_missing_rows(raw, ["y", "q2"])
    with pytest.raises(ValueError, match="No rows remain"):
        remove_missing_rows(raw, ["y", "q1"])


@pytest.fixture
def df():
    """Class 2 is 2 of 10 rows."""
    return pd.DataFrame({"y": [1] * 8 + [2] * 2}, index=range(100, 110))


def test_no_ratio_changes_nothing(df):
    out, stats = remove_rare_classes(df, "y", None)
    assert out is df and stats == {}


@pytest.mark.parametrize("ratio, n_kept", [(0.1, 10), (0.2, 10), (0.21, 8)])
def test_only_classes_below_the_ratio_are_removed(df, ratio, n_kept):
    before = df.copy()
    out, stats = remove_rare_classes(df, "y", ratio)
    assert list(out.index) == list(range(100, 100 + n_kept))
    assert stats["num_train_removed"] == 10 - n_kept
    assert stats["num_train_before_removal"] == 10
    pd.testing.assert_frame_equal(df, before)


def test_removed_and_retained_classes_are_recorded():
    df = pd.DataFrame({"y": [3] * 6 + [1] * 3 + [2]})
    _, stats = remove_rare_classes(df, "y", 0.2)
    assert stats == {
        "num_train_before_removal": 10,
        "num_train_removed": 1,
        "removed_classes": [2],
        "retained_classes": [1, 3],
        "num_retained_classes": 2,
    }


def test_class_at_exactly_the_default_ratio_is_kept():
    df = pd.DataFrame({"y": [1] * 1014 + [2] * 26})
    assert len(remove_rare_classes(df, "y", 0.025)[0]) == 1040


def test_empty_result_is_an_error(df):
    with pytest.raises(ValueError, match="No training rows"):
        remove_rare_classes(df, "y", 0.9)


def test_excluded_respondents_do_not_affect_any_metric():
    logs = pd.DataFrame({
        "actual_ra": [2, 3, 0], "predicted_ra": [2, 3, 2], "is_confident": [True, False, True],
        "num_answered_questions": [4, 6, 10], "num_complemented_questions": [6, 4, 0],
        "complement_accuracy": [1.0, 0.5, None], "response_time": [1.0, 3.0, 99.0],
    })
    marked, stats = mark_evaluated(logs, pd.Series([2, 3, 4]), 0.025)
    assert stats == {"num_test_evaluated": 2, "num_test_excluded": 1}
    metrics = summarize_prediction_metrics(marked)
    assert metrics["accuracy_all"] == metrics["f1_macro_all"] == 1.0
    assert metrics["coverage_over_threshold"] == 0.5
    assert summarize_log_stats(marked, 10)["reduction_rate"] == 0.5


def test_nobody_is_excluded_without_a_minimum_class_ratio():
    logs = pd.DataFrame({"actual_ra": [9]})
    out, stats = mark_evaluated(logs, pd.Series([1]), None)
    assert out is logs and stats == {}


def test_two_overall_classes_are_enough():
    df = pd.DataFrame({"y": [1, 1, 2]})
    require_multiple_classes(df, "y", fold=0)
    with pytest.raises(ValueError, match=r"Fold 2: .*classes: \[1\], training rows: 2"):
        require_multiple_classes(df.head(2), "y", fold=2)
