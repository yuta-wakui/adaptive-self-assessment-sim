"""Tests for the cross-validation workflow shared by the scripts.

Copyright (c) 2026 Yuta Wakui
Licensed under the MIT License.
"""

import copy
import importlib.util
import json

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.metrics import f1_score

from adaptive_self_assessment.components import predictor
from adaptive_self_assessment.components.sklearn_compat import logistic_regression_kwargs
from adaptive_self_assessment.simulation.experiment import (
    load_experiment,
    run_cross_validation,
    summarize_metrics,
)
from adaptive_self_assessment.simulation.metrics import select_evaluated

from helpers import SCRIPTS_DIR, load_config

def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def cfg(tmp_path):
    out = load_config()
    out["mode"] = "ssa"
    out["logging"].update(log_dir=str(tmp_path / "logs"), timestamped=False)
    return out


def _use_rows_of(cfg, tmp_path, mode, n):
    data = cfg["data"][mode]
    df = pd.read_csv(data["input_path"])
    df = df if n is None else pd.concat([df[df[data["current_overall_col"]] == 1],
                                         df[df[data["current_overall_col"]] != 1]]).head(n)
    data["input_path"] = str(tmp_path / f"{mode}.csv")
    df.to_csv(data["input_path"], index=False)


def _use_rows(cfg, tmp_path, n):
    data = cfg["data"]["ssa"]
    df = pd.read_csv(data["input_path"]).head(n)
    data["input_path"] = str(tmp_path / "data.csv")
    df.to_csv(data["input_path"], index=False)


@pytest.mark.parametrize("mode", ["ssa", "dsa"])
def test_rows_with_missing_used_values_are_removed_before_the_splits(cfg, tmp_path, mode):
    cfg["mode"] = mode
    data = cfg["data"][mode]
    df = pd.read_csv(data["input_path"]).head(30)
    id_col = cfg["data"]["common"]["id_col"]
    past_item = data["item_cols"][0] if mode == "ssa" else data["past_item_cols"][0]
    ignored = next(c for c in cfg["data"]["common"]["ignore_items"] if c in df.columns)
    df = df.astype({past_item: float, ignored: float})
    df.loc[3, past_item] = np.nan
    df.loc[7, ignored] = np.nan  # ignored columns never remove a row
    data["input_path"] = str(tmp_path / "data.csv")
    df.to_csv(data["input_path"], index=False)

    experiment = load_experiment(cfg)
    assert experiment.num_rows_loaded == 30
    assert experiment.removed_missing_ids == [df.loc[3, id_col]]
    assert len(experiment.df) == 29
    assert experiment.df[past_item].dtype == "int64"
    assert sum(len(test) for _, test in experiment.splits) == 29

    folds = run_cross_validation(experiment, cfg).folds
    assert (folds["num_rows_loaded"] == 30).all()
    assert (folds["num_rows_removed_missing"] == 1).all()


@pytest.mark.parametrize("method", ["kfold", "loo"])
def test_rare_classes_are_merged_before_the_splits(cfg, tmp_path, method):
    # The sample DSA data contain one overall score class (1) with two respondents.
    cfg["mode"] = "dsa"
    data = cfg["data"]["dsa"]
    _use_rows_of(cfg, tmp_path, "dsa", 40 if method == "loo" else None)
    raw = pd.read_csv(data["input_path"])
    rare = raw[data["current_overall_col"]].value_counts().idxmin()
    assert raw[data["current_overall_col"]].value_counts().min() < 3
    cfg["data"]["common"]["merge_rare_classes"] = {"min_count": 3}
    cfg["cv"]["method"] = method

    experiment = load_experiment(cfg)
    target = experiment.df[data["current_overall_col"]]
    assert rare not in set(target)
    assert experiment.class_merge["merged_classes"] == {int(rare): int(rare) + 1}
    assert (target == raw[data["current_overall_col"]].replace({rare: rare + 1})).all()
    # Past scores are input features and keep their original classes.
    assert experiment.df[data["past_overall_col"]].equals(raw[data["past_overall_col"]])

    result = run_cross_validation(experiment, cfg)
    assert rare not in set(result.logs["actual_ra"])
    assert (result.folds["merged_classes"] == json.dumps({str(rare): int(rare) + 1})).all()
    counts = json.loads(result.folds["class_counts_before_merge"].iloc[0])
    assert counts == {str(k): int(v) for k, v in
                      raw[data["current_overall_col"]].value_counts().sort_index().items()}


def test_results_have_no_merge_columns_when_merging_is_disabled(cfg, tmp_path):
    _use_rows(cfg, tmp_path, 20)
    experiment = load_experiment(cfg)
    assert experiment.class_merge == {}
    folds = run_cross_validation(experiment, cfg).folds
    assert "merged_classes" not in folds and "class_counts_before_merge" not in folds


def test_splits_depend_only_on_data_and_cv_settings(cfg):
    first = load_experiment(cfg).splits
    cfg["question_selection"]["strategy"] = "rubric_based_mrmr"
    cfg["thresholds"]["RC"] = 0.5
    for (train_a, test_a), (train_b, test_b) in zip(first, load_experiment(cfg).splits):
        np.testing.assert_array_equal(train_a, train_b)
        np.testing.assert_array_equal(test_a, test_b)
        assert not set(train_a) & set(test_a)


@pytest.mark.parametrize("method", ["kfold", "loo"])
def test_metrics_pool_the_respondents_of_all_folds(cfg, tmp_path, method):
    # 23 respondents give folds of unequal size, where fold means would differ.
    _use_rows(cfg, tmp_path, 23)
    cfg["cv"].update(method=method, stratified=False)
    experiment = load_experiment(cfg)
    result = run_cross_validation(experiment, cfg)
    metrics = summarize_metrics(experiment, result)

    assert len(result.logs) == 23
    logs = select_evaluated(result.logs)
    assert len(experiment.splits) == (23 if method == "loo" else cfg["cv"]["folds"])
    confident = logs[logs["is_confident"]]
    assert metrics["accuracy_all"] == pytest.approx(logs["correct"].mean())
    assert metrics["f1_macro_all"] == pytest.approx(
        f1_score(logs["actual_ra"], logs["predicted_ra"], average="macro")
    )
    assert metrics["accuracy_over_threshold"] == pytest.approx(confident["correct"].mean())
    assert metrics["f1_macro_over_threshold"] == pytest.approx(
        f1_score(confident["actual_ra"], confident["predicted_ra"], average="macro")
    )
    assert metrics["coverage_over_threshold"] == pytest.approx(len(confident) / len(logs))
    assert "avg_complement_accuracy" not in metrics
    assert metrics["avg_answered_questions"] == pytest.approx(
        logs["num_answered_questions"].mean()
    )


def test_metrics_pool_folds_with_different_numbers_of_evaluated_respondents(cfg, tmp_path):
    # The sample DSA data contain one overall score class with two respondents.
    cfg["mode"] = "dsa"
    cfg["data"]["common"]["min_class_ratio"] = 0.12
    cfg["cv"]["folds"] = 3
    experiment = load_experiment(cfg)
    result = run_cross_validation(experiment, cfg)
    metrics = summarize_metrics(experiment, result)

    evaluated = select_evaluated(result.logs)
    per_fold = evaluated.groupby("fold").size()
    assert per_fold.nunique() > 1
    assert result.folds["num_test_evaluated"].tolist() == per_fold.tolist()
    assert metrics["accuracy_all"] == pytest.approx(evaluated["correct"].mean())
    assert metrics["f1_macro_all"] == pytest.approx(
        f1_score(evaluated["actual_ra"], evaluated["predicted_ra"], average="macro")
    )
    answered = evaluated["num_answered_questions"].mean()
    assert metrics["avg_reduction_rate"] == pytest.approx(1 - answered / experiment.num_items)


def test_loo_macro_f1_is_not_the_mean_of_single_respondent_folds(cfg, tmp_path):
    _use_rows(cfg, tmp_path, 20)
    cfg["cv"].update(method="loo", stratified=False)
    experiment = load_experiment(cfg)
    result = run_cross_validation(experiment, cfg)
    metrics = summarize_metrics(experiment, result)

    logs = select_evaluated(result.logs)
    # A single respondent per fold makes each fold's macro F1 its accuracy.
    assert result.folds["f1_macro_all"].tolist() == result.folds["accuracy_all"].tolist()
    assert metrics["f1_macro_all"] == pytest.approx(
        f1_score(logs["actual_ra"], logs["predicted_ra"], average="macro")
    )
    assert metrics["f1_macro_all"] != pytest.approx(metrics["accuracy_all"])


def test_metrics_without_confident_predictions(cfg, tmp_path):
    _use_rows(cfg, tmp_path, 20)
    experiment = load_experiment(cfg)
    result = run_cross_validation(experiment, cfg, adaptive=False)
    result.logs["is_confident"] = False
    metrics = summarize_metrics(experiment, result)
    assert metrics["coverage_over_threshold"] == 0.0
    assert metrics["accuracy_over_threshold"] is None
    assert metrics["f1_macro_over_threshold"] is None
    assert metrics["accuracy_all"] == pytest.approx(result.logs["correct"].mean())


def test_a_run_without_evaluated_respondents_stops(cfg, tmp_path):
    _use_rows(cfg, tmp_path, 20)
    experiment = load_experiment(cfg)
    result = run_cross_validation(experiment, cfg, adaptive=False)
    result.logs["is_evaluated"] = False
    message = r"No test respondent can be evaluated for ssa skill '.+' \(cv seed 42\): all 20"
    with pytest.raises(ValueError, match=message):
        summarize_metrics(experiment, result)
    # A single evaluated respondent is enough.
    result.logs.loc[0, "is_evaluated"] = True
    assert summarize_metrics(experiment, result)["accuracy_all"] in (0.0, 1.0)


def _without_evaluated_respondents(module, monkeypatch):
    """Make every test respondent of the module's runs excluded from the metrics."""
    original = module.run_cross_validation

    def run(*args, **kwargs):
        result = original(*args, **kwargs)
        result.logs["is_evaluated"] = False
        return result
    monkeypatch.setattr(module, "run_cross_validation", run)


NO_EVALUATED = "No test respondent can be evaluated"


@pytest.mark.parametrize("strategy", [
    "rubric_based_ig", "inter_item_ig_unanswered", "random", "all_items",
])
def test_strategy_comparison_reports_runs_without_evaluated_respondents(
    cfg, tmp_path, monkeypatch, strategy
):
    # IG diagnostics are undefined without evaluated respondents; the cause
    # must be reported instead of missing diagnostics.
    _use_rows(cfg, tmp_path, 20)
    module = _load_script("cmp_strategies")
    _without_evaluated_respondents(module, monkeypatch)
    with pytest.raises(ValueError, match=NO_EVALUATED):
        module.evaluate_strategy(cfg, strategy, False, "")


@pytest.mark.parametrize("script, strategy", [
    ("run_adaptive_sim", "rubric_based_ig"),
    ("run_adaptive_sim", "random"),
    ("run_non_adaptive_sim", "random"),
    ("cmp_thresholds", "rubric_based_ig"),
    ("cmp_params", "rubric_based_ig"),
])
def test_scripts_report_runs_without_evaluated_respondents(
    cfg, tmp_path, monkeypatch, script, strategy
):
    _use_rows(cfg, tmp_path, 20)
    cfg["question_selection"]["strategy"] = strategy
    cfg["results"]["output_dir"] = str(tmp_path / "results")
    module = _load_script(script)
    _without_evaluated_respondents(module, monkeypatch)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match=NO_EVALUATED):
        if script == "run_adaptive_sim":
            module.run_simulations(str(path), "ssa")
        elif script == "run_non_adaptive_sim":
            module.run_non_adaptive_simulations(str(path), "ssa")
        elif script == "cmp_thresholds":
            module.compare_thresholds(cfg, output_dir=str(tmp_path / "results"))
        else:
            module.compare_params(cfg, output_dir=str(tmp_path / "results"))
    assert not list((tmp_path / "logs").rglob("*.csv"))
    assert not list((tmp_path / "results").rglob("*.csv"))


def test_folds_without_evaluated_respondents_do_not_stop_the_run(cfg, tmp_path):
    _use_rows(cfg, tmp_path, 20)
    experiment = load_experiment(cfg)
    result = run_cross_validation(experiment, cfg, adaptive=False)
    result.logs.loc[result.logs["fold"] == 0, "is_evaluated"] = False
    metrics = summarize_metrics(experiment, result)
    evaluated = result.logs[result.logs["fold"] != 0]
    assert metrics["accuracy_all"] == pytest.approx(evaluated["correct"].mean())


def test_recorded_model_parameters_are_those_of_the_fitted_models(cfg, tmp_path, monkeypatch):
    _use_rows(cfg, tmp_path, 40)
    cfg["model"]["item_model"] = {
        "type": "logistic_regression", "params": {"C": 0.5, "tol": 0.001},
        "param_grid": {"logistic_regression": {"C": [1.0, 2.0]}},
    }
    cfg["model"]["overall_model"] = {
        "type": "random_forest", "params": {"n_estimators": 5},
        "param_grid": {"random_forest": {"max_depth": [2]}},
    }
    built = {"logistic_regression": [], "random_forest": []}
    original = predictor._build_model

    def spy(model_name, params, random_state):
        model = original(model_name=model_name, params=params, random_state=random_state)
        built[model_name].append(model.named_steps["clf"].get_params())
        return model

    monkeypatch.setattr(predictor, "_build_model", spy)
    table = _load_script("cmp_params").compare_params(
        cfg, output_dir=str(tmp_path / "results"), save_user_logs=False
    )

    assert table["item_param_C"].tolist() == [1.0, 2.0]
    assert table["overall_param_max_depth"].tolist() == [2, 2]
    item = [json.loads(v) for v in table["item_params"]]
    assert item == [{"C": c, "max_iter": 5000, "random_state": 42, "tol": 0.001}
                    for c in (1.0, 2.0)]
    assert json.loads(table["overall_params"].iloc[0]) == {
        "max_depth": 2, "n_estimators": 5, "random_state": 42,
    }
    for column, model_type in (("item_params", "logistic_regression"),
                               ("overall_params", "random_forest")):
        recorded = {json.dumps(json.loads(v), sort_keys=True) for v in table[column]}
        # C is recorded as configured and passed as alpha = 1 / C where supported.
        expected = {
            json.dumps(logistic_regression_kwargs(json.loads(v)) if model_type == "logistic_regression"
                       else json.loads(v), sort_keys=True)
            for v in recorded
        }
        keys = json.loads(next(iter(expected)))
        fitted = {
            json.dumps({k: params[k] for k in keys}, sort_keys=True)
            for params in built[model_type]
        }
        assert fitted == expected


def test_threshold_table_reports_only_the_ri_grid(cfg, tmp_path):
    _use_rows(cfg, tmp_path, 40)
    cfg["thresholds"].update(RI=0.7, rc_grid=[0.8], ri_grid=[0.5, 0.9])
    table = _load_script("cmp_thresholds").compare_thresholds(
        cfg, output_dir=str(tmp_path / "results")
    )
    assert not [c for c in table.columns if "over_threshold" in c or c == "RI_THRESHOLD"]
    assert {"acc_ri0p50", "f1_ri0p50", "cov_ri0p90"} <= set(table.columns)
    # The saved logs state the RI that their is_confident flags refer to.
    logs = pd.read_csv(next((tmp_path / "logs").rglob("*.csv")))
    assert set(logs["RI_THRESHOLD"]) == {0.7}
    assert (logs["is_confident"] == (logs["confidence"] >= 0.7)).all()


@pytest.mark.parametrize("path, value", [
    ("mode", "dsa"),
    ("data.ssa.input_path", "other.csv"),
    ("data.ssa.overall_col", "other"),
    ("data.ssa.item_cols", ["q1"]),
    ("data.common.id_col", "other"),
    ("data.common.ignore_items", []),
    ("data.common.min_class_ratio", 0.1),
    ("data.common.merge_rare_classes", {"min_count": 3}),
    ("cv.method", "loo"),
    ("cv.folds", 3),
    ("cv.stratified", False),
    ("cv.random_seed", 7),
])
def test_condition_must_share_the_experiment_data_and_splits(cfg, path, value):
    experiment = load_experiment(cfg)
    changed = copy.deepcopy(cfg)
    *parents, last = path.split(".")
    node = changed
    for key in parents:
        node = node[key]
    node[last] = value
    with pytest.raises(ValueError, match="differs from the experiment"):
        run_cross_validation(experiment, changed)


def test_strategy_threshold_and_model_may_change_within_an_experiment(cfg, tmp_path):
    _use_rows(cfg, tmp_path, 20)
    experiment = load_experiment(cfg)
    changed = copy.deepcopy(cfg)
    changed["question_selection"]["strategy"] = "rubric_based_mrmr"
    changed["thresholds"].update(RC=0.7, RI=0.5)
    changed["model"]["overall_model"].update(type="random_forest", params={"n_estimators": 5})
    result = run_cross_validation(experiment, changed)
    assert len(result.logs) == 20
    assert (result.logs["selector_strategy"] == "rubric_based_mrmr").all()


def test_strategy_comparison_supports_loo(cfg, tmp_path):
    _use_rows(cfg, tmp_path, 15)
    cfg["cv"]["method"] = "loo"
    row = _load_script("cmp_strategies").evaluate_strategy(
        cfg, "rubric_based_maxrev", save_user_logs=True, log_run_dir=""
    )
    logs = pd.read_csv(next((tmp_path / "logs").rglob("*.csv")))
    assert row["cv_method"] == "loo"
    assert row["num_folds"] == len(logs) == 15
    assert row["accuracy_all"] == pytest.approx(logs["correct"].mean())


def test_ri_metrics_ignore_respondents_outside_the_evaluation():
    logs = pd.DataFrame({
        "actual_ra": [1, 2, 2, 0],
        "predicted_ra": [1, 2, 1, 1],
        "confidence": [0.9, 0.9, 0.4, 0.9],
        "is_evaluated": [True, True, True, False],
    })
    metrics = _load_script("cmp_thresholds")._metrics_over_threshold_by_ri(logs, 0.7)
    assert metrics["acc"] == 1.0
    assert metrics["cov"] == pytest.approx(2 / 3)


def test_ri_grid_agrees_with_the_overall_metrics(cfg, tmp_path):
    """With every respondent confident, the RI metrics equal the pooled accuracy."""
    # The sample DSA data contain one overall score class with two respondents.
    cfg["mode"] = "dsa"
    cfg["data"]["common"]["min_class_ratio"] = 0.12
    cfg["thresholds"].update(rc_grid=[0.8], ri_grid=[0.0])
    table = _load_script("cmp_thresholds").compare_thresholds(
        cfg, output_dir=str(tmp_path / "results")
    )
    logs = pd.read_csv(next((tmp_path / "logs").rglob("*.csv")))
    assert table["num_test_excluded"].iloc[0] > 0
    evaluated = logs[logs["is_evaluated"]]
    assert table["acc_ri0p00"].iloc[0] == pytest.approx(evaluated["correct"].mean())