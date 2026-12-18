"""Integration tests that run the four simulation functions on the sample data.

Copyright (c) 2026 Yuta Wakui
Licensed under the MIT License.
"""

import copy

import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from adaptive_self_assessment.components import predictor
from adaptive_self_assessment.components.selector import SelectionStrategy
from adaptive_self_assessment.simulation import (
    adaptive_dsa,
    adaptive_ssa,
    non_adaptive_dsa,
    non_adaptive_ssa,
    run_dsa_simulation,
    run_non_adaptive_dsa_simulation,
    run_non_adaptive_ssa_simulation,
    run_ssa_simulation,
)
from adaptive_self_assessment.simulation.metrics import TIME_COLS

from helpers import load_config


SIMULATIONS = {
    "ssa": [(adaptive_ssa, "run_ssa_simulation"),
            (non_adaptive_ssa, "run_non_adaptive_ssa_simulation")],
    "dsa": [(adaptive_dsa, "run_dsa_simulation"),
            (non_adaptive_dsa, "run_non_adaptive_dsa_simulation")],
}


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


@pytest.mark.parametrize("simulate, mode", [
    (run_ssa_simulation, "ssa"), (run_dsa_simulation, "dsa"),
    (run_non_adaptive_ssa_simulation, "ssa"), (run_non_adaptive_dsa_simulation, "dsa"),
])
def test_times_are_separated(simulate, mode):
    cfg = load_config()
    cfg["mode"] = mode
    df = pd.read_csv(cfg["data"][mode]["input_path"])
    # The same respondent twice: every model is already fitted the second time.
    cfg["question_selection"]["strategy"] = "rubric_based_maxrev"
    result, logs = simulate(df.iloc[:80], df.iloc[[80, 80]], cfg)

    assert logs["fit_time"].iloc[0] > 0
    assert logs["fit_time"].iloc[1] == 0
    assert (logs[list(TIME_COLS)] >= 0).all().all()
    assert logs[list(TIME_COLS)].sum(axis=1).tolist() == pytest.approx(
        logs["response_time"].tolist()
    )
    adaptive = simulate in (run_ssa_simulation, run_dsa_simulation)
    assert (logs["selection_time"] > 0).all() == adaptive
    assert ("selection_preparation_time" in result) == adaptive
    assert result["fit_time_per_fold"] == pytest.approx(logs["fit_time"].sum())
    for col in ("selection_time", "prediction_time"):
        assert result[f"avg_{col}"] == pytest.approx(logs[col].mean())
    assert "avg_fit_time" not in result


def _run_with_seed(simulate, mode, seed):
    cfg = load_config()
    cfg["mode"] = mode
    cfg["cv"]["random_seed"] = seed
    for kind in ("item_model", "overall_model"):
        cfg["model"][kind] = {"type": "random_forest", "params": {"n_estimators": 5}}
    df = pd.read_csv(cfg["data"][mode]["input_path"])
    return simulate(df.iloc[:80], df.iloc[80:83], cfg)[1]


@pytest.mark.parametrize("simulate, mode", [
    (run_ssa_simulation, "ssa"), (run_dsa_simulation, "dsa"),
    (run_non_adaptive_ssa_simulation, "ssa"), (run_non_adaptive_dsa_simulation, "dsa"),
])
def test_random_forest_uses_the_configured_seed(simulate, mode, monkeypatch):
    seeds = []
    build = predictor._build_model

    def spy(**kwargs):
        model = build(**kwargs)
        seeds.append(model.named_steps["clf"].random_state)
        return model

    monkeypatch.setattr(predictor, "_build_model", spy)
    first = _run_with_seed(simulate, mode, 7).drop(columns=["response_time", *TIME_COLS])
    assert set(seeds) == {7}
    second = _run_with_seed(simulate, mode, 7).drop(columns=["response_time", *TIME_COLS])
    pd.testing.assert_frame_equal(first, second)


@pytest.mark.parametrize("mode, module, name", [
    (mode, *sim) for mode, sims in SIMULATIONS.items() for sim in sims
])
def test_simulation_removes_rare_classes_and_excludes_them_from_metrics(mode, module, name, monkeypatch):
    cfg = load_config()
    cfg["mode"] = mode
    data = cfg["data"][mode]
    df = pd.read_csv(data["input_path"])
    train, test = df.iloc[:80], df.iloc[80:]
    target = data["overall_col" if mode == "ssa" else "current_overall_col"]
    # Make one class rare so that only classes below the threshold are removed.
    rare = test[target].value_counts().idxmax()
    train = train.drop(train.index[train[target] == rare][2:])
    cfg["data"]["common"]["min_class_ratio"] = 2.5 / len(train)

    seen = []
    original = module.remove_rare_classes
    def spy(frame, *args):
        seen.append(frame)
        return original(frame, *args)
    monkeypatch.setattr(module, "remove_rare_classes", spy)

    result, logs = getattr(module, name)(train, test, copy.deepcopy(cfg), fold=0)

    assert len(seen) == 1
    pd.testing.assert_frame_equal(seen[0], train)
    in_rare_class = train[target].map(train[target].value_counts()) <= 2
    assert result["num_train_removed"] == in_rare_class.sum() >= 2
    assert result["num_train"] == (~in_rare_class).sum()
    assert result["num_test"] == len(test)
    assert list(logs["user_id"]) == list(test[cfg["data"]["common"]["id_col"]])

    # Only respondents in the dropped class are excluded, and only from metrics.
    excluded = logs["actual_ra"] == rare
    assert excluded.any()
    assert (logs["is_evaluated"] == ~excluded).all()
    assert result["num_test_excluded"] == excluded.sum()
    assert result["num_test_evaluated"] == (~excluded).sum()
    assert result["accuracy_all"] == pytest.approx(logs.loc[~excluded, "correct"].mean())
    assert result["avg_answered_questions"] == pytest.approx(
        logs.loc[~excluded, "num_answered_questions"].mean()
    )


def test_rare_past_class_is_kept_in_dsa():
    cfg = load_config()
    cfg["data"]["common"]["min_class_ratio"] = 0.025
    data = cfg["data"]["dsa"]
    df = pd.read_csv(data["input_path"])
    train, test = df.iloc[:80].copy(), df.iloc[80:]
    frequent = train[data["current_overall_col"]].value_counts().idxmax()
    row = train.index[train[data["current_overall_col"]] == frequent][0]
    train.loc[row, data["past_overall_col"]] = 0

    result, _ = non_adaptive_dsa.run_non_adaptive_dsa_simulation(train, test, cfg)
    shares = train[data["current_overall_col"]].value_counts(normalize=True)
    rare = train[data["current_overall_col"]].map(shares) < 0.025
    assert not rare[row]
    assert result["num_train_removed"] == rare.sum()


def _single_class_fold(mode, ratio):
    cfg = load_config()
    cfg["mode"] = mode
    data = cfg["data"][mode]
    target = data["overall_col" if mode == "ssa" else "current_overall_col"]
    df = pd.read_csv(data["input_path"])
    majority = df[target].value_counts().idxmax()
    train = df[df[target] == majority].head(20)
    if ratio is not None:
        # One respondent of another class falls below the ratio and is removed.
        train = pd.concat([train, df[df[target] != majority].head(1)])
    cfg["data"]["common"]["min_class_ratio"] = ratio
    return cfg, train, df.tail(10), majority


SINGLE_CLASS_RUNS = [
    (mode, module, name, strategy)
    for mode, sims in SIMULATIONS.items()
    for module, name in sims
    for strategy in (
        [s.value for s in SelectionStrategy] if name.startswith("run_") and "non_adaptive" not in name
        else ["random"]
    )
]


@pytest.mark.parametrize("model_type", ["logistic_regression", "random_forest"])
@pytest.mark.parametrize("ratio", [0.1, None])
@pytest.mark.parametrize("mode, module, name, strategy", SINGLE_CLASS_RUNS)
def test_a_single_overall_class_stops_before_model_fitting(
    mode, module, name, strategy, ratio, model_type, monkeypatch
):
    cfg, train, test, majority = _single_class_fold(mode, ratio)
    cfg["question_selection"]["strategy"] = strategy
    cfg["model"]["overall_model"]["type"] = model_type

    def no_fitting(*args, **kwargs):
        raise AssertionError("a model was prepared")
    monkeypatch.setattr(predictor, "_build_model", no_fitting)
    if hasattr(module, "prepare_selection"):
        monkeypatch.setattr(module, "prepare_selection", no_fitting)

    message = (rf"Fold 3: .* fewer than two classes .* \(classes: \[{majority}\], "
               rf"training rows: 20\)")
    with pytest.raises(ValueError, match=message):
        getattr(module, name)(train, test, cfg, fold=3)


@pytest.mark.parametrize("mode, module, name, strategy", [
    (mode, module, name, strategy)
    for mode, sims in SIMULATIONS.items() for module, name in sims
    for strategy in (["random"] if "non_adaptive" in name else ["random", "rubric_based_ig"])
])
def test_a_fold_without_evaluated_respondents_still_runs(mode, module, name, strategy):
    cfg = load_config()
    cfg["mode"] = mode
    cfg["question_selection"]["strategy"] = strategy
    data = cfg["data"][mode]
    target = data["overall_col" if mode == "ssa" else "current_overall_col"]
    df = pd.read_csv(data["input_path"])
    # The test respondents all belong to a class with one training respondent,
    # which the minimum class ratio removes.
    rare = df[target].value_counts().idxmax()
    in_rare = df[df[target] == rare]
    train = pd.concat([df[df[target] != rare].head(60), in_rare.head(1)])
    cfg["data"]["common"]["min_class_ratio"] = 2.5 / len(train)

    result, logs = getattr(module, name)(train, in_rare.iloc[1:4], cfg, fold=0)

    assert result["num_test_evaluated"] == 0
    assert result["num_test_excluded"] == 3
    assert not logs["is_evaluated"].any()
    for metric in ("accuracy_all", "f1_macro_all", "coverage_over_threshold",
                   "pooled_complement_accuracy", "reduction_rate"):
        assert result[metric] is None, metric
