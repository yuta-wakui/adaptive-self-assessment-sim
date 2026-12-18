"""Integration tests for the non-adaptive SSA and DSA simulations.

Copyright (c) 2026 Yuta Wakui
Licensed under the MIT License.
"""

import pandas as pd
from sklearn.model_selection import train_test_split

from adaptive_self_assessment.simulation.non_adaptive_dsa import run_non_adaptive_dsa_simulation
from adaptive_self_assessment.simulation.non_adaptive_ssa import run_non_adaptive_ssa_simulation

from helpers import load_config


def test_run_non_adaptive_ssa_simulation():
    cfg = load_config()
    df_ssa = pd.read_csv(cfg["data"]["ssa"]["input_path"])

    # split into train and test sets (80% train, 20% test)
    df_ssa_train, df_ssa_test = train_test_split(df_ssa, test_size=0.2, random_state=42, shuffle=True)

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


def test_run_non_adaptive_dsa_simulation():
    cfg = load_config()
    df_dsa = pd.read_csv(cfg["data"]["dsa"]["input_path"])

    # split into train and test sets (80% train, 20% test)
    df_dsa_train, df_dsa_test = train_test_split(df_dsa, test_size=0.2, random_state=42, shuffle=True)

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
