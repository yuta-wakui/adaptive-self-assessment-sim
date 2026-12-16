"""Unit tests for expected fallbacks and error propagation in item prediction.

Copyright (c) 2026 Yuta Wakui
Licensed under the MIT License.
"""

import pandas as pd
import pytest

from adaptive_self_assessment.components import predictor
from adaptive_self_assessment.components.predictor import predict_item_dsa, predict_item_ssa


@pytest.fixture
def train_df():
    return pd.DataFrame({
        "q1": [0, 1, 2, 1, 0, 2],
        "q2": [0, 1, 1, 1, 0, 1],
        "constant": [1, 1, 1, 1, 1, 1],
        "past": [0, 1, 2, 2, 0, 1],
        "past_overall": [1, 2, 3, 2, 1, 3],
    })


def _predict(mode, train_df, items, model_type="logistic_regression", params=None):
    columns = ["q1", "q2", "constant"]
    cfg = {
        "model": {"item_model": {"type": model_type, "params": params or {}}},
        "data": {
            "ssa": {"item_cols": columns},
            "dsa": {
                "past_overall_col": "past_overall",
                "past_item_cols": ["past"],
                "current_item_cols": columns,
            },
        },
    }
    kwargs = dict(Ca={"q1": 1}, C=items, df_train=train_df, cfg=cfg, fold=0)
    if mode == "ssa":
        return predict_item_ssa(**kwargs)
    return predict_item_dsa(Pra=2, Pca={"past": 1}, **kwargs)


MODES = pytest.mark.parametrize("mode", ["ssa", "dsa"])


@MODES
def test_constant_item_gets_zero_confidence_without_affecting_others(mode, train_df):
    preds, confidences = _predict(mode, train_df, ["constant", "q2"])
    assert preds["constant"] == 1
    assert confidences["constant"] == 0.0
    assert confidences["q2"] > 0.0


@MODES
def test_random_forest_still_fits_a_constant_item(mode, train_df):
    preds, confidences = _predict(
        mode, train_df, ["constant"], "random_forest", {"n_estimators": 5}
    )
    assert (preds["constant"], confidences["constant"]) == (1, 1.0)


@MODES
def test_unexpected_errors_propagate(mode, train_df, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("unexpected")

    monkeypatch.setattr(predictor, "_predict_with_model", fail)
    with pytest.raises(RuntimeError, match="unexpected"):
        _predict(mode, train_df, ["q2"])


@MODES
def test_invalid_model_parameters_propagate(mode, train_df):
    with pytest.raises(ValueError):
        _predict(mode, train_df, ["q2"], params={"C": -1.0})


@MODES
def test_missing_training_column_is_rejected(mode, train_df):
    with pytest.raises(ValueError, match="not found in training data"):
        _predict(mode, train_df, ["missing"])


def test_ssa_requires_an_available_item(train_df):
    cfg = {"data": {"ssa": {"item_cols": ["q1", "q2"]}}}
    with pytest.raises(ValueError, match="No usable features"):
        predict_item_ssa(Ca={}, C=["q2"], df_train=train_df, cfg=cfg, fold=0)
