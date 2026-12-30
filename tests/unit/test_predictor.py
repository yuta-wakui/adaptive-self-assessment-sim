"""Unit tests for the item and overall predictors.

The last tests follow one sample respondent through a full set of predictions.

Copyright (c) 2026 Yuta Wakui
Licensed under the MIT License.
"""

import numpy as np
import pandas as pd
import pytest

from adaptive_self_assessment.components import predictor
from adaptive_self_assessment.components.model_store import ModelStore
from adaptive_self_assessment.components.predictor import (
    predict_item_dsa,
    predict_item_ssa,
    predict_overall_dsa,
    predict_overall_ssa,
)
from adaptive_self_assessment.components.selector import QuestionSelector

from helpers import load_config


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


def test_predict_item_ssa():
    cfg = load_config()
    df_w1 = pd.read_csv(cfg["data"]["ssa"]["input_path"])

    data_cfg = cfg.get("data", {})
    ca_cols_ssa = data_cfg.get("ssa", {}).get("item_cols", [])
    if not ca_cols_ssa:
        raise ValueError("item_cols must be specified in config for SSA.")

    np.random.seed(42)
    store = ModelStore()
    fold = 0

    used_id = int(np.random.choice(df_w1.index))
    df_w1_train = df_w1[df_w1.index != used_id]

    Ca = {}
    C = ca_cols_ssa.copy()

    selector = QuestionSelector(seed=123)

    while C:
        selected_question = selector.select(C)
        assert selected_question in C

        Ca[selected_question] = int(df_w1.loc[used_id, selected_question])
        C.remove(selected_question)

        preds, confidences = predict_item_ssa(
            Ca=Ca,
            C=C,
            df_train=df_w1_train,
            cfg=cfg,
            fold=fold,
            store=store,
            random_state=42,
        )

        assert set(preds.keys()) == set(C)
        assert set(confidences.keys()) == set(C)

    assert len(Ca) == len(ca_cols_ssa)
    assert C == []


def test_predict_item_dsa():
    cfg = load_config()
    df_w2 = pd.read_csv(cfg["data"]["dsa"]["input_path"])

    data_cfg = cfg.get("data", {})
    dsa_cfg = data_cfg.get("dsa", {})
    pra_col_dsa = dsa_cfg.get("past_overall_col", "")
    pca_cols_dsa = dsa_cfg.get("past_item_cols", [])
    ca_cols_dsa = dsa_cfg.get("current_item_cols", [])
    if not pra_col_dsa or not pca_cols_dsa or not ca_cols_dsa:
        raise ValueError("past_overall_col, past_item_cols and current_item_cols must be specified in config for DSA.")
    
    np.random.seed(0)
    store = ModelStore()
    fold = 0

    used_id = int(np.random.choice(df_w2.index))
    df_w2_train = df_w2[df_w2.index != used_id]

    Pra = int(df_w2.loc[used_id, pra_col_dsa])
    Pca = {c: int(df_w2.loc[used_id, c]) for c in pca_cols_dsa}
    Ca = {}
    C = ca_cols_dsa.copy()

    selector = QuestionSelector(seed=123)

    while C:
        selected_question = selector.select(C)
        assert selected_question in C
        
        Ca[selected_question] = int(df_w2.loc[used_id, selected_question])
        C.remove(selected_question)

        preds, confidences = predict_item_dsa(
            Pra=Pra,
            Pca=Pca,
            Ca=Ca,
            C=C,
            df_train=df_w2_train,
            cfg=cfg,
            fold=fold,
            store=store,
            random_state=42,
        )

        assert set(preds.keys()) == set(C)
        assert set(confidences.keys()) == set(C)

    assert len(Ca) == len(ca_cols_dsa)
    assert C == []


def test_predict_overall_ssa():
    cfg = load_config()
    df_w1 = pd.read_csv(cfg["data"]["ssa"]["input_path"])

    ssa_cfg = cfg.get("data", {}).get("ssa", {})
    ca_cols_ssa = ssa_cfg.get("item_cols", [])
    ra_col_ssa = ssa_cfg.get("overall_col")
    if not ca_cols_ssa or ra_col_ssa is None:
        raise ValueError("item_cols and overall_col must be specified in config for SSA.")

    np.random.seed(0)
    store = ModelStore()
    fold = 0

    used_id = int(np.random.choice(df_w1.index))
    df_w1_train = df_w1[df_w1.index != used_id]

    Ca = {c: int(df_w1.loc[used_id, c]) for c in ca_cols_ssa}

    pred, confidence = predict_overall_ssa(
        Ca=Ca,
        df_train=df_w1_train,
        cfg=cfg,
        fold=fold,
        store=store,
        random_state=42,
    )

    assert pred in [1, 2, 3, 4]
    assert 0.0 <= confidence <= 1.0


def test_predict_overall_dsa():
    cfg = load_config()
    df_w2 = pd.read_csv(cfg["data"]["dsa"]["input_path"])

    dsa_cfg = cfg.get("data", {}).get("dsa", {})
    pra_col_dsa = dsa_cfg.get("past_overall_col", "")
    pca_cols_dsa = dsa_cfg.get("past_item_cols", [])
    ca_cols_dsa = dsa_cfg.get("current_item_cols", [])
    ra_col_dsa = dsa_cfg.get("current_overall_col")
    if not pra_col_dsa or not pca_cols_dsa or not ca_cols_dsa or ra_col_dsa is None:
        raise ValueError("past_overall_col, past_item_cols, current_item_cols and current_overall_col must be specified in config for DSA.")

    np.random.seed(0)
    store = ModelStore()
    fold = 0

    used_id = int(np.random.choice(df_w2.index))
    df_w2_train = df_w2[df_w2.index != used_id]

    Pra = int(df_w2.loc[used_id, pra_col_dsa])
    Pca = {c: int(df_w2.loc[used_id, c]) for c in pca_cols_dsa}
    Ca = {c: int(df_w2.loc[used_id, c]) for c in ca_cols_dsa}

    pred, confidence = predict_overall_dsa(
        Pra=Pra,
        Pca=Pca,
        Ca=Ca,
        df_train=df_w2_train,
        cfg=cfg,
        fold=fold,
        store=store,
        random_state=42,
    )

    assert pred in [1, 2, 3, 4]
    assert 0.0 <= confidence <= 1.0


@pytest.mark.parametrize("kind", ["item_model", "overall_model"])
def test_an_empty_model_section_uses_the_default_model(kind):
    # "model:" with every child commented out loads as None.
    model_type, params = predictor._get_model_config({"model": None}, kind)
    assert (model_type, params) == ("logistic_regression", {})
