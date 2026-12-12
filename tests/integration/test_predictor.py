# -*- coding: utf-8 -*-
"""
Integration tests for predictors used during adaptive self-assessment simulations.
This module tests the item-level and overall-level predictors used during adaptive self-assessment simulations.

Copyright (c) 2026 Yuta Wakui
Licensed under the MIT License.
"""

# File: tests/integration/test_predictor.py
# Author: Yuta Wakui
# Date: 2026-02-11
# Description: Integration tests for predictors during adaptive self-assessment

import os
import pandas as pd
import numpy as np
import pytest
import yaml

from adaptive_self_assessment.components.selector import QuestionSelector
from adaptive_self_assessment.components.predictor import (
    predict_item_ssa, predict_item_dsa,
    predict_overall_ssa, predict_overall_dsa
)
from adaptive_self_assessment.components.model_store import ModelStore


def _load_config(config_path: str = "configs/config.yaml"):
    """
    load configuration from a YAML file
    
    Parameters:
    ----------
    config_path: str
        path to the configuration file (default: "configs/config.yaml")
    
    Returns:
    -------
    cfg: Dict[str, Any] 
        configuration dictionary loaded from the file
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


@pytest.mark.parametrize("ssa_path", [
    "data/sample/ssa/ssa_data_sample.csv",
])
def test_predict_item_ssa(ssa_path):
    # load data
    if not os.path.exists(ssa_path):
        pytest.skip(f"File not found: {ssa_path}")
    df_w1 = pd.read_csv(ssa_path)

    # get column names
    cfg = _load_config()
    data_cfg = cfg.get("data", {})
    ca_cols_ssa = data_cfg.get("ssa", {}).get("item_cols", [])
    if not ca_cols_ssa:
        raise ValueError("item_cols must be specified in config for SSA.")

    np.random.seed(42)
    store = ModelStore()
    fold = 0

    used_id = int(np.random.choice(df_w1.index))
    df_w1_train = df_w1[df_w1.index != used_id]

    print(f"Using user ID: {used_id} for testing.")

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

@pytest.mark.parametrize("dsa_path", [
    "data/sample/dsa/dsa_data_sample.csv",
])
def test_predict_item_dsa(dsa_path):
    # load data
    if not os.path.exists(dsa_path):
        pytest.skip(f"File not found: {dsa_path}")
    df_w2 = pd.read_csv(dsa_path)

    # get column names
    cfg = _load_config()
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

    print(f"Using user ID: {used_id} for testing.")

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

@pytest.mark.parametrize("ssa_path", ["data/sample/ssa/ssa_data_sample.csv"])
def test_predict_overall_ssa(ssa_path):
    if not os.path.exists(ssa_path):
        pytest.skip(f"File not found: {ssa_path}")
    df_w1 = pd.read_csv(ssa_path)

    cfg = _load_config()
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

    print(f"Using user ID: {used_id} for testing.")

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


@pytest.mark.parametrize("dsa_path", ["data/sample/dsa/dsa_data_sample.csv"])
def test_predict_overall_dsa(dsa_path):
    if not os.path.exists(dsa_path):
        pytest.skip(f"File not found: {dsa_path}")
    df_w2 = pd.read_csv(dsa_path)

    cfg = _load_config()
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

    print(f"Using user ID: {used_id} for testing.")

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