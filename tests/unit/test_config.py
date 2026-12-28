"""Unit tests for loading and validating the configuration.

Copyright (c) 2026 Yuta Wakui
Licensed under the MIT License.
"""

import copy
from pathlib import Path

import pytest
import yaml

from adaptive_self_assessment.simulation.config import (
    CVConfig,
    OutputSettings,
    load_app_config,
    load_cv_config,
    load_output_settings,
)

from helpers import CONFIG_PATH, TEMPLATE_PATH, load_yaml

PUBLIC_CONFIGS = [CONFIG_PATH, TEMPLATE_PATH]


@pytest.fixture
def cfg():
    return {
        "mode": "dsa",
        "data": {
            "common": {"skill_name": "s", "id_col": "id", "ignore_items": ["memo"],
                       "min_class_ratio": 0.025},
            "ssa": {"input_path": "a.csv", "overall_col": "y", "item_cols": ["q1", "q2"]},
            "dsa": {
                "input_path": "b.csv",
                "past_overall_col": "py",
                "past_item_cols": ["p1", "p2"],
                "current_overall_col": "y",
                "current_item_cols": ["q1", "q2"],
            },
        },
        "model": {
            "item_model": {
                "type": "logistic_regression", "params": {},
                "param_grid": {"logistic_regression": {"C": [1.0]}},
            },
            "overall_model": {"type": "random_forest", "params": {"n_estimators": 5}},
        },
        "thresholds": {"RC": 0.8, "RI": 1, "rc_grid": [0.8], "ri_grid": [0.7]},
        "cv": {"method": "kfold", "folds": 5, "stratified": True, "random_seed": 42},
        "question_selection": {"strategy": "random", "information_gain": {}},
        "logging": {"save_logs": True, "log_dir": "l", "timestamped": True},
        "results": {
            "save_csv": True, "output_dir": "o", "timestamped": True,
            "filename_suffix": "", "save_fold_results": True,
        },
    }


def _set(cfg, path, value):
    out = copy.deepcopy(cfg)
    node = out
    *parents, last = path.split(".")
    for key in parents:
        node = node[key]
    node[last] = value
    return out


@pytest.mark.parametrize("path", PUBLIC_CONFIGS, ids=lambda p: p.name)
def test_public_configs_are_valid(path):
    load_app_config(load_yaml(path))


@pytest.mark.parametrize("path", PUBLIC_CONFIGS, ids=lambda p: p.name)
def test_commented_ig_settings_can_be_uncommented_in_place(path):
    text = Path(path).read_text(encoding="utf-8")
    start = text.index("  # information_gain:")
    end = text.index("\n\n", start)
    block = text[start:end].replace("  # ", "  ")
    app = load_app_config(yaml.safe_load(text[:start] + block + text[end:]))
    assert app.selector.information_gain == {"masks_per_row": 8, "model_params": {}}


def test_complete_config_is_accepted(cfg):
    app = load_app_config(cfg)
    assert app.thresholds.ri == 1.0
    assert app.cv.folds == 5


@pytest.mark.parametrize("settings, expected", [
    ({}, CVConfig(method="kfold", folds=5, stratified=True, random_seed=42)),
    ({"cv": {"folds": 5, "stratified": True, "random_seed": 42}},
     CVConfig(method="kfold", folds=5, stratified=True, random_seed=42)),
    ({"cv": {"method": "kfold", "folds": 3, "stratified": False, "random_seed": 0}},
     CVConfig(method="kfold", folds=3, stratified=False, random_seed=0)),
    # LOO does not use the number of folds, so a single fold is accepted.
    ({"cv": {"method": "loo", "folds": 1, "stratified": False, "random_seed": 42}},
     CVConfig(method="loo", folds=1, stratified=False, random_seed=42)),
])
def test_cv_settings_are_loaded(settings, expected):
    assert load_cv_config(settings) == expected


def test_optional_sections_may_be_omitted_or_empty(cfg):
    for key in ("model", "thresholds", "cv", "question_selection", "logging", "results"):
        load_app_config(_set(cfg, key, None))
    load_app_config({"data": cfg["data"]})


@pytest.mark.parametrize("path", [
    "threshold",
    "data.sssa",
    "data.common.ignore_item",
    "data.common.merge_rare_class",
    "data.ssa.items",
    "data.ssa.preprocessing",
    "data.dsa.current_items",
    "model.item",
    "model.item_model.tpye",
    "model.overall_model.param",
    "model.item_model.param_grid.logistic",
    "thresholds.Rc",
    "cv.fold",
    "cv.information_gain",
    "question_selection.stratgy",
    "logging.save_log",
    "results.save_fold_result",
])
def test_unknown_keys_are_rejected(cfg, path):
    with pytest.raises(ValueError, match="Unknown keys"):
        load_app_config(_set(cfg, path, 1))


@pytest.mark.parametrize("path, value, message", [
    ("cv", [1], "cv must be a mapping"),
    ("model.item_model", "logistic_regression", "must be a mapping"),
    ("model.item_model.type", "svm", "type must be one of"),
    ("cv.folds", 2.9, "cv.folds must be an integer"),
    ("cv.folds", True, "cv.folds must be an integer"),
    ("cv.random_seed", "42", "cv.random_seed must be an integer"),
    ("cv.random_seed", -1, "nonnegative"),
    ("cv.folds", 1, "cv.folds must be >= 2"),
    ("cv.method", "stratified_loo", "cv.method must be 'kfold' or 'loo'"),
    ("cv.stratified", "yes", "cv.stratified must be a boolean"),
    ("thresholds.RC", "0.8", "thresholds.RC must be a number"),
    ("thresholds.RI", True, "thresholds.RI must be a number"),
    ("thresholds.RC", 80, r"\[0, 1\]"),
    ("thresholds.RC", float("nan"), r"\[0, 1\]"),
    ("data.common.min_class_ratio", "0.025", "must be a number"),
    ("data.common.min_class_ratio", 0, r"\(0, 1\)"),
    ("data.common.min_class_ratio", 2.5, r"\(0, 1\)"),
    ("data.common.merge_rare_classes", 10, "must be a mapping"),
    ("data.common.merge_rare_classes", {}, "min_count must be set"),
    ("data.common.merge_rare_classes", {"min_count": None}, "min_count must be set"),
    ("data.common.merge_rare_classes", {"min_count": "10"}, "must be an integer"),
    ("data.common.merge_rare_classes", {"min_count": True}, "must be an integer"),
    ("data.common.merge_rare_classes", {"min_count": 2.5}, "must be an integer"),
    ("data.common.merge_rare_classes", {"min_count": 0}, ">= 1"),
    ("data.ssa.item_cols", "q1", "must be a list"),
    ("data.dsa.past_item_cols", "p1", "must be a list"),
])
def test_invalid_values_are_rejected(cfg, path, value, message):
    with pytest.raises(ValueError, match=message):
        load_app_config(_set(cfg, path, value))


@pytest.mark.parametrize("path, value", [
    # Falsy values of the wrong type must not fall back to the defaults.
    ("model.item_model.params", False),
    ("model.item_model.params", 0),
    ("model.item_model.params", ""),
    ("model.item_model.params", []),
    ("model.item_model.param_grid.logistic_regression", False),
    ("model.item_model.param_grid.logistic_regression", {"C": []}),
    ("model.item_model.type", 1),
    ("data.common.ignore_items", False),
    ("data.common.ignore_items", ""),
    ("data.common.ignore_items", [None]),
    ("data.ssa.item_cols", 0),
    ("data.ssa.item_cols", ["q1", 2]),
    ("data.dsa.current_item_cols", [None, "q2"]),
    # Column names must not be converted to strings such as "None" or "1".
    ("data.common.id_col", 1),
    ("data.common.skill_name", False),
    ("data.ssa.overall_col", 0),
    ("data.ssa.input_path", ["a.csv"]),
    ("data.dsa.past_overall_col", 1),
    ("data.dsa.current_overall_col", True),
    ("cv.method", 1),
    ("cv.stratified", "false"),
    ("logging.save_logs", "false"),
    ("logging.timestamped", 0),
    ("logging.log_dir", 1),
    ("results.save_csv", "no"),
    ("results.save_fold_results", 1),
    ("results.output_dir", False),
    ("results.filename_suffix", 1),
])
def test_values_of_the_wrong_type_are_rejected(cfg, path, value):
    with pytest.raises(ValueError, match="must"):
        load_app_config(_set(cfg, path, value))


@pytest.mark.parametrize("path, attribute, expected", [
    ("model.item_model.params", lambda app: app.item_model.params, {}),
    ("data.common.ignore_items", lambda app: app.common_data.ignore_items, []),
    ("data.common.id_col", lambda app: app.common_data.id_col, "ID"),
    ("cv.stratified", lambda app: app.cv.stratified, True),
])
def test_null_values_use_the_defaults(cfg, path, attribute, expected):
    assert attribute(load_app_config(_set(cfg, path, None))) == expected


def test_null_required_columns_are_reported_as_missing(cfg):
    with pytest.raises(ValueError, match="overall_col must be provided"):
        load_app_config(_set(cfg, "data.ssa.overall_col", None))


@pytest.mark.parametrize("path, value", [
    ("data.ssa.item_cols", ["q1", "q1"]),               # duplicated item
    ("data.ssa.item_cols", ["q1", "y"]),                # ground truth as an item
    ("data.ssa.item_cols", ["q1", "id"]),               # identifier as an item
    ("data.dsa.current_item_cols", ["q1", "y"]),        # ground truth as an item
    ("data.dsa.past_item_cols", ["p1", "y"]),           # ground truth as past data
    ("data.dsa.past_item_cols", ["p1", "q1"]),          # current item as past data
    ("data.dsa.past_overall_col", "y"),                 # ground truth as past score
])
def test_columns_must_have_a_single_role(cfg, path, value):
    with pytest.raises(ValueError, match="must be distinct"):
        load_app_config(_set(cfg, path, value))


@pytest.mark.parametrize("outputs", [
    {},
    {"logging": None, "results": None},
    {"logging": {key: None for key in ("save_logs", "log_dir", "timestamped")},
     "results": {key: None for key in (
         "save_csv", "output_dir", "timestamped", "filename_suffix", "save_fold_results")}},
])
def test_omitted_or_null_output_settings_use_the_defaults(outputs):
    assert load_output_settings(outputs) == OutputSettings()
    assert OutputSettings() == OutputSettings(
        save_logs=True, log_dir="outputs/logs", logs_timestamped=True, save_csv=True,
        output_dir="outputs/results", results_timestamped=True, filename_suffix="",
        save_fold_results=False,
    )


def test_output_settings_keep_false_and_given_values():
    settings = load_output_settings({
        "logging": {"save_logs": False, "log_dir": "l", "timestamped": False},
        "results": {"save_csv": False, "output_dir": "o", "timestamped": False,
                    "filename_suffix": " run1 ", "save_fold_results": True},
    })
    assert settings == OutputSettings(
        save_logs=False, log_dir="l", logs_timestamped=False, save_csv=False,
        output_dir="o", results_timestamped=False, filename_suffix="run1",
        save_fold_results=True,
    )


def test_output_settings_of_the_wrong_type_are_rejected():
    with pytest.raises(ValueError, match="results.save_csv must be a boolean"):
        load_output_settings({"results": {"save_csv": "false"}})


def test_class_merging_is_disabled_unless_configured(cfg):
    assert load_app_config(cfg).common_data.merge_min_count is None
    assert load_app_config(
        _set(cfg, "data.common.merge_rare_classes", None)
    ).common_data.merge_min_count is None


def test_minimum_class_size_for_merging_is_loaded(cfg):
    app = load_app_config(_set(cfg, "data.common.merge_rare_classes", {"min_count": 10}))
    assert app.common_data.merge_min_count == 10


def test_unknown_keys_of_class_merging_are_rejected(cfg):
    with pytest.raises(ValueError, match="Unknown keys"):
        load_app_config(_set(cfg, "data.common.merge_rare_classes", {"min": 10}))
