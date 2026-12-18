"""Tests for the cross-validation workflow shared by the scripts.

Copyright (c) 2026 Yuta Wakui
Licensed under the MIT License.
"""

import copy
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.metrics import f1_score

from adaptive_self_assessment.components.selector import SelectionStrategy
from adaptive_self_assessment.simulation.experiment import (
    load_experiment,
    run_cross_validation,
    summarize_metrics,
)
from adaptive_self_assessment.simulation.metrics import select_evaluated

ROOT = Path(__file__).resolve().parents[2]


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def cfg(tmp_path):
    out = yaml.safe_load((ROOT / "configs/config.yaml").read_text(encoding="utf-8"))
    out["mode"] = "ssa"
    data = out["data"]["ssa"]
    data["input_path"] = str(ROOT / data["input_path"])
    out["logging"].update(log_dir=str(tmp_path / "logs"), timestamped=False)
    return out


def _use_rows(cfg, tmp_path, n):
    data = cfg["data"]["ssa"]
    df = pd.read_csv(data["input_path"]).head(n)
    data["input_path"] = str(tmp_path / "data.csv")
    df.to_csv(data["input_path"], index=False)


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
    cfg["data"]["dsa"]["input_path"] = str(ROOT / cfg["data"]["dsa"]["input_path"])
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


@pytest.mark.parametrize("path, value", [
    ("mode", "dsa"),
    ("data.ssa.input_path", "other.csv"),
    ("data.ssa.overall_col", "other"),
    ("data.ssa.item_cols", ["q1"]),
    ("data.common.id_col", "other"),
    ("data.common.ignore_items", []),
    ("data.common.min_class_ratio", 0.1),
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
    cfg["data"]["dsa"]["input_path"] = str(ROOT / cfg["data"]["dsa"]["input_path"])
    cfg["data"]["common"]["min_class_ratio"] = 0.12
    cfg["thresholds"].update(rc_grid=[0.8], ri_grid=[0.0])
    table = _load_script("cmp_thresholds").compare_thresholds(
        cfg, output_dir=str(tmp_path / "results")
    )
    logs = pd.read_csv(next((tmp_path / "logs").rglob("*.csv")))
    assert table["num_test_excluded"].iloc[0] > 0
    evaluated = logs[logs["is_evaluated"]]
    assert table["acc_ri0p00"].iloc[0] == pytest.approx(evaluated["correct"].mean())


def test_regression_checker_knows_every_strategy(tmp_path):
    checker = _load_script("check_regression")
    assert set(checker.STRATEGIES) == {s.value for s in SelectionStrategy}
    assert all(checker.supports_strategy(ROOT, s) for s in checker.STRATEGIES)
    assert not checker.supports_strategy(ROOT, "unknown_strategy")
