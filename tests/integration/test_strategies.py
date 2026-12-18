# -*- coding: utf-8 -*-
"""
Integration tests for question selection strategies in adaptive simulations.
This module runs every SelectionStrategy end-to-end through both the SSA and DSA
simulations, so that a strategy cannot be added to the selector without also being
wired into the simulation loop.

Copyright (c) 2026 Yuta Wakui
Licensed under the MIT License.
"""

# File: tests/integration/test_strategies.py
# Author: Yuta Wakui
# Date: 2026-10-30
# Description: Integration tests for every question selection strategy (SSA and DSA)

import copy
import os
import sys
from typing import Any, Callable, Dict, List, Tuple

import pandas as pd
import pytest
import yaml
from sklearn.model_selection import train_test_split

from adaptive_self_assessment.components.selector import IG_STRATEGIES, SelectionStrategy
from adaptive_self_assessment.simulation.adaptive_ssa import run_ssa_simulation
from adaptive_self_assessment.simulation.adaptive_dsa import run_dsa_simulation

CFG_PATH = "configs/config.yaml"

# mode -> (simulation function, item column key, overall column key)
MODES: Dict[str, Tuple[Callable, str, str]] = {
    "ssa": (run_ssa_simulation, "item_cols", "overall_col"),
    "dsa": (run_dsa_simulation, "current_item_cols", "current_overall_col"),
}

ALL_STRATEGIES: List[SelectionStrategy] = list(SelectionStrategy)


# ----------------------------
# Helpers / fixtures
# ----------------------------

def _load_config(config_path: str = CFG_PATH) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@pytest.fixture(scope="module")
def base_cfg() -> Dict[str, Any]:
    if not os.path.exists(CFG_PATH):
        pytest.skip(f"Config file not found: {CFG_PATH}")
    return _load_config(CFG_PATH)


@pytest.fixture(scope="module")
def splits(base_cfg) -> Dict[str, Tuple[pd.DataFrame, pd.DataFrame]]:
    """Fixed train/test split per mode, shared by every strategy."""
    out = {}
    for mode in MODES:
        path = base_cfg["data"][mode]["input_path"]
        if not os.path.exists(path):
            pytest.skip(f"File not found: {path}")
        df = pd.read_csv(path)
        ignore = base_cfg["data"]["common"].get("ignore_items") or []
        df = df.drop(columns=[c for c in ignore if c in df.columns])
        out[mode] = train_test_split(df, test_size=0.2, random_state=42, shuffle=True)
    return out


_cache: Dict[Tuple[str, str], Tuple[Dict[str, Any], pd.DataFrame]] = {}


def _run(mode: str, strategy: SelectionStrategy, base_cfg, splits):
    """Run one (mode, strategy) simulation; results are cached across tests."""
    key = (mode, strategy.value)
    if key not in _cache:
        cfg = copy.deepcopy(base_cfg)
        cfg["question_selection"]["strategy"] = strategy.value
        train_df, test_df = splits[mode]
        sim_fn = MODES[mode][0]
        _cache[key] = sim_fn(train_df=train_df, test_df=test_df, cfg=cfg, fold=0)
    return _cache[key]


def _item_cols(mode: str, cfg: Dict[str, Any]) -> List[str]:
    return list(cfg["data"][mode][MODES[mode][1]])


# ----------------------------
# Tests
# ----------------------------

@pytest.mark.parametrize("mode", list(MODES))
@pytest.mark.parametrize("strategy", ALL_STRATEGIES, ids=lambda s: s.value)
def test_every_strategy_runs_end_to_end(mode, strategy, base_cfg, splits):
    """Every strategy must run through the simulation without raising."""
    sim_results, logs_df = _run(mode, strategy, base_cfg, splits)

    _, test_df = splits[mode]
    assert sim_results["selector_strategy"] == strategy.value
    assert len(logs_df) == len(test_df)
    assert (logs_df["selector_strategy"] == strategy.value).all()

    rr = sim_results["reduction_rate"]
    assert rr is not None and 0.0 <= rr <= 1.0

    expected_keys = {
        "skill", "model_type", "RC_THRESHOLD", "RI_THRESHOLD", "num_train", "num_test",
        "accuracy_over_threshold", "accuracy_all",
        "f1_macro_over_threshold", "f1_macro_all", "coverage_over_threshold",
        "total_questions", "avg_answered_questions", "avg_complemented_questions",
        "pooled_complement_accuracy",
        "avg_response_time", "max_response_time", "min_response_time",
    }
    assert expected_keys <= set(sim_results)


@pytest.mark.parametrize("mode", list(MODES))
@pytest.mark.parametrize("strategy", ALL_STRATEGIES, ids=lambda s: s.value)
def test_items_are_partitioned(mode, strategy, base_cfg, splits):
    """Answered and complemented items must be disjoint and together cover all items."""
    _, logs_df = _run(mode, strategy, base_cfg, splits)
    items = set(_item_cols(mode, base_cfg))

    for _, row in logs_df.iterrows():
        answered = list(row["answered_items"])
        complemented = [c[0] for c in row["complemented_items"]]

        assert len(answered) >= 1, "at least one item must be asked"
        assert len(answered) == len(set(answered)), "an item was asked twice"
        assert len(complemented) == len(set(complemented)), "an item was complemented twice"
        assert set(answered).isdisjoint(complemented)
        assert set(answered) | set(complemented) == items
        assert row["num_answered_questions"] + row["num_complemented_questions"] == len(items)


@pytest.mark.parametrize("mode", list(MODES))
@pytest.mark.parametrize("strategy", ALL_STRATEGIES, ids=lambda s: s.value)
def test_strategy_is_reproducible(mode, strategy, base_cfg, splits):
    """Running the same strategy twice must ask the same items in the same order."""
    _, logs_first = _run(mode, strategy, base_cfg, splits)

    cfg = copy.deepcopy(base_cfg)
    cfg["question_selection"]["strategy"] = strategy.value
    train_df, test_df = splits[mode]
    _, logs_second = MODES[mode][0](train_df=train_df, test_df=test_df, cfg=cfg, fold=0)

    assert logs_first["answered_items"].tolist() == logs_second["answered_items"].tolist()
    assert logs_first["predicted_ra"].tolist() == logs_second["predicted_ra"].tolist()


@pytest.mark.parametrize("mode", list(MODES))
@pytest.mark.parametrize("strategy", ALL_STRATEGIES, ids=lambda s: s.value)
def test_test_rubric_labels_do_not_leak_into_the_run(mode, strategy, base_cfg, splits):
    """Rewriting the test respondents' rubric labels must not change the simulation.

    The ground-truth label of a test respondent may only be read when the final
    prediction is scored.
    """
    _, logs = _run(mode, strategy, base_cfg, splits)

    cfg = copy.deepcopy(base_cfg)
    cfg["question_selection"]["strategy"] = strategy.value
    train_df, test_df = splits[mode]
    ra_col = cfg["data"][mode][MODES[mode][2]]
    classes = sorted(train_df[ra_col].unique())
    shifted = dict(zip(classes, classes[1:] + classes[:1]))
    corrupted = test_df.assign(**{ra_col: test_df[ra_col].map(shifted)})
    # Five respondents are enough: each one is simulated independently.
    _, corrupted_logs = MODES[mode][0](
        train_df=train_df, test_df=corrupted.head(5), cfg=cfg, fold=0
    )

    original = logs.head(5)
    for col in ("answered_items", "complemented_items", "predicted_ra", "confidence"):
        assert corrupted_logs[col].tolist() == original[col].tolist()
    # The labels really did change, so the check above is not vacuous.
    assert corrupted_logs["actual_ra"].tolist() != original["actual_ra"].tolist()


@pytest.mark.parametrize("mode", list(MODES))
def test_unanswered_relevance_starts_like_all_relevance(mode, base_cfg, splits):
    """
    With A empty and U equal to the full item set, Inter-Item Relevance (Unanswered)
    reduces to Inter-Item Relevance (All), so both must ask the same first item.
    """
    _, logs_all = _run(mode, SelectionStrategy.INTER_ITEM_RELEVANCE_ALL, base_cfg, splits)
    _, logs_unans = _run(mode, SelectionStrategy.INTER_ITEM_RELEVANCE_UNANSWERED, base_cfg, splits)

    first_all = [items[0] for items in logs_all["answered_items"]]
    first_unans = [items[0] for items in logs_unans["answered_items"]]
    assert first_all == first_unans


@pytest.mark.parametrize("mode", list(MODES))
def test_mrmr_redundancy_term_is_active(mode, base_cfg, splits):
    """
    Inter-Item mRMR (Unanswered) must receive the answered set A from the simulation.
    If A were not passed, the redundancy term would vanish and mRMR would behave exactly
    like Inter-Item Relevance (Unanswered).

    Note: this relies on the sample data producing at least one differing question order.
    """
    _, logs_rel = _run(mode, SelectionStrategy.INTER_ITEM_RELEVANCE_UNANSWERED, base_cfg, splits)
    _, logs_mrmr = _run(mode, SelectionStrategy.INTER_ITEM_MRMR_UNANSWERED, base_cfg, splits)

    assert logs_rel["answered_items"].tolist() != logs_mrmr["answered_items"].tolist()


@pytest.mark.parametrize("mode", list(MODES))
@pytest.mark.parametrize(
    "strategy",
    [s for s in ALL_STRATEGIES if s != SelectionStrategy.RANDOM],
    ids=lambda s: s.value,
)
def test_deterministic_strategies_share_first_item(mode, strategy, base_cfg, splits):
    """
    Before any current answer is available, non-random strategies score items from the
    training data only, so every user in a fold must be asked the same first item.
    DSA IG is the exception: it conditions on each respondent's past assessment.
    """
    if mode == "dsa" and strategy in IG_STRATEGIES:
        pytest.skip("DSA IG conditions the first question on past assessment values.")
    _, logs_df = _run(mode, strategy, base_cfg, splits)
    first_items = {items[0] for items in logs_df["answered_items"]}
    assert len(first_items) == 1


@pytest.mark.parametrize("mode", list(MODES))
@pytest.mark.parametrize("strategy", ALL_STRATEGIES, ids=lambda s: s.value)
def test_ig_diagnostics_are_logged_only_for_ig(mode, strategy, base_cfg, splits):
    """Existing strategies keep their log columns; IG logs consistent diagnostics."""
    _, logs_df = _run(mode, strategy, base_cfg, splits)
    ig_cols = [c for c in logs_df.columns if c.startswith("ig_")]
    if strategy not in IG_STRATEGIES:
        assert ig_cols == []
        return
    steps = logs_df["ig_scored_steps"] + logs_df["ig_bypassed_steps"]
    assert (steps == logs_df["num_answered_questions"]).all()


@pytest.mark.parametrize("mode", list(MODES))
@pytest.mark.parametrize("strategy", sorted(IG_STRATEGIES), ids=lambda s: s.value)
def test_ig_selection_uses_only_available_values(
    mode, strategy, base_cfg, splits, monkeypatch
):
    """The selector sees answers and imputed predictions, never hidden true values."""
    module = sys.modules[MODES[mode][0].__module__]
    calls = []

    class RecordingSelector(module.QuestionSelector):
        def select(self, C, A=None, *, known=None, past=None):
            picked = super().select(C, A, known=known, past=past)
            calls.append((id(self), self, dict(known), dict(past or {}), picked))
            return picked

    monkeypatch.setattr(module, "QuestionSelector", RecordingSelector)
    cfg = copy.deepcopy(base_cfg)
    cfg["question_selection"]["strategy"] = strategy.value
    train_df, test_df = splits[mode]
    _, logs_df = MODES[mode][0](train_df=train_df, test_df=test_df, cfg=cfg, fold=0)

    by_selector = {}
    for key, _, known, past, picked in calls:
        by_selector.setdefault(key, []).append((known, past, picked))
    assert len(by_selector) == len(test_df)

    data_cfg = cfg["data"][mode]
    past_cols = (
        [] if mode == "ssa"
        else [*data_cfg["past_item_cols"], data_cfg["past_overall_col"]]
    )
    for steps, (_, log), (_, user) in zip(
        by_selector.values(), logs_df.iterrows(), test_df.iterrows()
    ):
        assert [picked for _, _, picked in steps] == log["answered_items"]
        imputed = {item: pred for item, pred, *_ in log["complemented_items"]}
        for i, (known, past, _) in enumerate(steps):
            assert past == {c: int(user[c]) for c in past_cols}
            answered = set(log["answered_items"][:i])
            assert answered <= set(known)
            for item, value in known.items():
                expected = int(user[item]) if item in answered else imputed[item]
                assert value == expected


@pytest.mark.parametrize("mode", list(MODES))
def test_every_strategy_evaluates_the_same_respondents(mode, base_cfg, splits):
    """The evaluated respondents depend on the fold, not on the strategy."""
    from adaptive_self_assessment.simulation import (
        run_non_adaptive_dsa_simulation, run_non_adaptive_ssa_simulation,
    )
    cfg = copy.deepcopy(base_cfg)
    # The sample DSA data contain one overall score class with two respondents.
    cfg["data"]["common"]["min_class_ratio"] = 0.12
    train_df, test_df = splits[mode]
    flags = {}
    for strategy in ALL_STRATEGIES:
        cfg["question_selection"]["strategy"] = strategy.value
        _, logs = MODES[mode][0](train_df=train_df, test_df=test_df, cfg=cfg, fold=0)
        flags[strategy.value] = logs.set_index("user_id")["is_evaluated"]
    baseline = (run_non_adaptive_ssa_simulation if mode == "ssa"
                else run_non_adaptive_dsa_simulation)
    _, logs = baseline(train_df=train_df, test_df=test_df, cfg=cfg, fold=0)
    flags["all_items"] = logs.set_index("user_id")["is_evaluated"]

    reference = flags["random"]
    for name, evaluated in flags.items():
        pd.testing.assert_series_equal(evaluated, reference, check_names=False, obj=name)
    if mode == "dsa":
        assert not reference.all()
