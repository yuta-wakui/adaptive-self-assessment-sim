# -*- coding: utf-8 -*-
"""
Integration tests for non-adaptive self-assessment simulations.
This module tests the end-to-end functionality of the non-adaptive self-assessment simulations for both
SSA and DSA.

Copyright (c) 2026 Yuta Wakui
Licensed under the MIT License.
"""

# File: tests/integration/test_non_adaptive_sim.py
# Author: Yuta Wakui
# Date: 2026-02-14
# Description: Integration tests for non-adaptive self-assessment simulations (SSA and DSA)

import os
import yaml
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from adaptive_self_assessment.simulation.non_adaptive_ssa import run_non_adaptive_ssa_simulation
from adaptive_self_assessment.simulation.non_adaptive_dsa import run_non_adaptive_dsa_simulation

def _load_config(config_path = "configs/config.yaml"):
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
    with open(config_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    return cfg

@pytest.mark.parametrize(
    ("ssa_path", "cfg_path"),
    [
        ("data/sample/ssa/ssa_data_sample.csv", "configs/config.yaml"),
    ]
)
def test_run_non_adaptive_ssa_simulation(ssa_path, cfg_path):
    print("=== Non-Adaptive SSA Simulation Test ===")

    # load data
    if not os.path.exists(ssa_path):
        pytest.skip(f"File not found: {ssa_path}")
    df_ssa = pd.read_csv(ssa_path)

    # load config
    if not os.path.exists(cfg_path):
        pytest.skip(f"Config file not found: {cfg_path}")
    cfg = _load_config(cfg_path)

    # split into train and test sets (80% train, 20% test)
    df_ssa_train, df_ssa_test = train_test_split(df_ssa, test_size=0.2, random_state=42, shuffle=True)
    print(f"Training data size: {len(df_ssa_train)}, Test data size: {len(df_ssa_test)}")

    # run simulation
    sim_results, logs_df = run_non_adaptive_ssa_simulation(
        train_df=df_ssa_train,
        test_df=df_ssa_test,
        cfg=cfg,
    )

    # validate results
    assert isinstance(sim_results, dict)
    assert isinstance(logs_df, pd.DataFrame)

    expected_keys = {
        "skill","model_type","RC_THRESHOLD","RI_THRESHOLD","num_train","num_test",
        "accuracy_over_threshold","accuracy_all",
        "f1_macro_over_threshold","f1_macro_all",
        "coverage_over_threshold","total_questions",
        "avg_answered_questions","avg_complemented_questions",
        "pooled_complement_accuracy",
        "reduction_rate",
        "avg_response_time","max_response_time","min_response_time",
    }

    missing = expected_keys - set(sim_results.keys())
    assert not missing, f"Missing keys in simulation results: {missing}"

    # non-adaptive specific assertions
    assert float(sim_results["reduction_rate"]) == 0.0
    assert float(sim_results["avg_complemented_questions"]) == 0.0
    assert sim_results["pooled_complement_accuracy"] is None
    assert all(logs_df["num_complemented_questions"] == 0)
    assert all(logs_df["num_answered_questions"] == logs_df["total_questions"])

    print("Non-Adaptive SSA simulation Results: ", sim_results)

@pytest.mark.parametrize(
    ("dsa_path", "cfg_path"),
    [
        ("data/sample/dsa/dsa_data_sample.csv", "configs/config.yaml"),
    ]
)
def test_run_non_adaptive_dsa_simulation(dsa_path, cfg_path):
    print("=== Non-Adaptive DSA Simulation Test ===")

    # load data
    if not os.path.exists(dsa_path):
        pytest.skip(f"File not found: {dsa_path}")
    df_dsa = pd.read_csv(dsa_path)

    # load config
    if not os.path.exists(cfg_path):
        pytest.skip(f"Config not found: {cfg_path}")
    cfg = _load_config(cfg_path)

    # split into train and test sets (80% train, 20% test)
    df_dsa_train, df_dsa_test = train_test_split(df_dsa, test_size=0.2, random_state=42, shuffle=True)
    print(f"Training data size: {len(df_dsa_train)}, Test data size: {len(df_dsa_test)}")

    # run simulation
    sim_results, logs_df = run_non_adaptive_dsa_simulation(
        train_df=df_dsa_train,
        test_df=df_dsa_test,
        cfg=cfg,
    )

    # validate results
    assert isinstance(sim_results, dict)
    assert isinstance(logs_df, pd.DataFrame)

    expected_keys = {
        "skill","model_type","RC_THRESHOLD","RI_THRESHOLD","num_train","num_test",
        "accuracy_over_threshold","accuracy_all",
        "f1_macro_over_threshold","f1_macro_all",
        "coverage_over_threshold","total_questions",
        "avg_answered_questions","avg_complemented_questions",
        "pooled_complement_accuracy",
        "reduction_rate",
        "avg_response_time","max_response_time","min_response_time",
    }

    missing = expected_keys - set(sim_results.keys())
    assert not missing, f"Missing keys in simulation results: {missing}"

    # non-adaptive specific assertions
    assert float(sim_results["reduction_rate"]) == 0.0
    assert float(sim_results["avg_complemented_questions"]) == 0.0
    assert sim_results["pooled_complement_accuracy"] is None
    assert all(logs_df["num_complemented_questions"] == 0)
    assert all(logs_df["num_answered_questions"] == logs_df["total_questions"])

    print("Non-Adaptive DSA simulation Results: ", sim_results)
