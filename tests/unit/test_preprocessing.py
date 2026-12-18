"""Unit tests for fold-level handling of rare overall score classes.

Copyright (c) 2026 Yuta Wakui
Licensed under the MIT License.
"""

import copy
from pathlib import Path

import pandas as pd
import pytest
import yaml

from adaptive_self_assessment.components import predictor
from adaptive_self_assessment.components.selector import SelectionStrategy
from adaptive_self_assessment.simulation import (
    adaptive_dsa, adaptive_ssa, non_adaptive_dsa, non_adaptive_ssa,
)
from adaptive_self_assessment.simulation.metrics import (
    summarize_log_stats,
    summarize_prediction_metrics,
)
from adaptive_self_assessment.simulation.preprocessing import (
    mark_evaluated,
    remove_rare_classes,
    require_multiple_classes,
)

SIMULATIONS = {
    "ssa": [(adaptive_ssa, "run_ssa_simulation"),
            (non_adaptive_ssa, "run_non_adaptive_ssa_simulation")],
    "dsa": [(adaptive_dsa, "run_dsa_simulation"),
            (non_adaptive_dsa, "run_non_adaptive_dsa_simulation")],
}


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


@pytest.mark.parametrize("mode, module, name", [
    (mode, *sim) for mode, sims in SIMULATIONS.items() for sim in sims
])
def test_simulation_removes_rare_classes_and_excludes_them_from_metrics(mode, module, name, monkeypatch):
    cfg = yaml.safe_load(Path("configs/config.yaml").read_text(encoding="utf-8"))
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


def test_rare_past_class_is_kept_in_dsa():
    cfg = yaml.safe_load(Path("configs/config.yaml").read_text(encoding="utf-8"))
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
    cfg = yaml.safe_load(Path("configs/config.yaml").read_text(encoding="utf-8"))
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


def test_two_overall_classes_are_enough():
    df = pd.DataFrame({"y": [1, 1, 2]})
    require_multiple_classes(df, "y", fold=0)
    with pytest.raises(ValueError, match=r"Fold 2: .*classes: \[1\], training rows: 2"):
        require_multiple_classes(df.head(2), "y", fold=2)
