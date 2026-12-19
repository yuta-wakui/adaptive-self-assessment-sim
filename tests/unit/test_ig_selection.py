"""Unit tests for Information Gain strategies in QuestionSelector.

Copyright (c) 2026 Yuta Wakui
Licensed under the MIT License.
"""

import numpy as np
import pandas as pd
import pytest

from adaptive_self_assessment.components.selector import (
    IG_STRATEGIES,
    QuestionSelector,
    SelectionStrategy,
    prepare_selection,
)
from adaptive_self_assessment.simulation.config import load_selector_config

ITEMS = ["q1", "q2", "q3"]
IG_PARAMS = sorted(IG_STRATEGIES)


class StubEstimator:
    """Hand-defined distributions; the informative item depends on q1's value."""

    item_cols = tuple(ITEMS)
    overall_col = "overall"

    def __init__(self, kind="value", past_cols=()):
        self.kind = kind
        self.past_cols = tuple(past_cols)

    def predict_proba(self, target, states, past=None):
        rows = []
        for state in states:
            if target != "overall" or self.kind == "tie":
                rows.append([0.5, 0.5])
            elif self.kind == "negative":
                # Certain before asking; least uncertain after asking q2.
                rows.append([1.0, 0.0] if not state
                            else [0.9, 0.1] if "q2" in state else [0.5, 0.5])
            else:
                relevant = "q2" if state["q1"] == 0 else "q3"
                rows.append([1.0, 0.0] if relevant in state else [0.5, 0.5])
        return np.array([0, 1]), np.array(rows)


def make_selector(kind="value", strategy=SelectionStrategy.RUBRIC_BASED_IG, **kwargs):
    return QuestionSelector(strategy, ig_estimator=StubEstimator(kind, **kwargs))


@pytest.mark.parametrize("strategy", IG_PARAMS)
def test_ig_requires_estimator(strategy):
    with pytest.raises(ValueError, match="ig_estimator"):
        QuestionSelector(strategy)


@pytest.mark.parametrize("value, expected", [(0, "q2"), (1, "q3")])
def test_selection_depends_on_known_value(value, expected):
    selector = make_selector()
    assert selector.select(["q2", "q3"], A=["q1"], known={"q1": value}) == expected
    assert selector.last_ig_scores[expected] == pytest.approx(1.0)


@pytest.mark.parametrize("strategy", IG_PARAMS)
def test_ties_follow_configuration_order(strategy):
    selector = make_selector("tie", strategy)
    assert selector.select(ITEMS[::-1], known={}) == "q1"


def test_all_negative_scores_select_the_maximum():
    selector = make_selector("negative")
    assert selector.select(ITEMS, known={}) == "q2"
    assert all(score < 0 for score in selector.last_ig_scores.values())
    assert selector.ig_diagnostics.all_negative_steps == 1


@pytest.mark.parametrize("strategy", IG_PARAMS)
def test_single_candidate_bypasses_scoring(strategy):
    selector = make_selector(strategy=strategy)
    assert selector.select(["q3"], known={"q1": 0, "q2": 1}) == "q3"
    assert selector.last_ig_scores is None
    assert selector.ig_diagnostics.bypassed_steps == 1
    assert selector.ig_diagnostics.scored_steps == 0


@pytest.mark.parametrize("C, kwargs", [
    ([], {"known": {}}),
    (["q2", "q3"], {}),                                  # known omitted
    (["q2", "q3"], {"A": [], "known": {"q1": 0}}),       # A disagrees with known
    (["q1", "q2", "q3"], {"known": {"q1": 0}}),          # overlap
    (["q2"], {"known": {"q1": 0}}),                      # q3 unaccounted for
    (["q2", "q2", "q3"], {"known": {"q1": 0}}),          # duplicate
    (["q2", "q3"], {"known": {"q1": 0}, "past": {"p": 1}}),  # unexpected past
])
def test_invalid_state_is_rejected(C, kwargs):
    with pytest.raises(ValueError):
        make_selector().select(C, **kwargs)


def test_missing_past_is_rejected():
    with pytest.raises(ValueError, match="Past"):
        make_selector(past_cols=["p"]).select(["q2", "q3"], known={"q1": 0})


@pytest.fixture
def train_df():
    rng = np.random.default_rng(0)
    return pd.DataFrame(rng.integers(0, 3, (40, 5)), columns=[*ITEMS, "overall", "past"])


def _scores(train_df, **kwargs):
    strategy = SelectionStrategy.RUBRIC_BASED_IG
    prepared = prepare_selection(train_df, ITEMS, "overall", strategy, **kwargs)
    selector = QuestionSelector(strategy, ig_estimator=prepared.ig_estimator)
    selector.select(ITEMS, known={})
    return selector.last_ig_scores


def test_prepare_selection_is_reproducible_and_fold_specific(train_df):
    assert _scores(train_df, fold=0) == _scores(train_df, fold=0)
    assert _scores(train_df, fold=0) != _scores(train_df, fold=1)


def test_prepare_selection_passes_ig_settings_and_past_columns(train_df):
    assert _scores(train_df) != _scores(
        train_df, ig_config={"model_params": {"C": 0.01}}
    )
    prepared = prepare_selection(
        train_df, ITEMS, "overall", SelectionStrategy.RUBRIC_BASED_IG, past_cols=["past"]
    )
    assert prepared.ig_estimator.past_cols == ("past",)


def test_prepare_selection_rejects_unknown_ig_settings(train_df):
    with pytest.raises(ValueError, match="Unknown information_gain"):
        _scores(train_df, ig_config={"mask_per_row": 4})


def test_selector_config_loads_ig_settings():
    ig = {"masks_per_row": 4, "model_params": {"C": 0.1}}
    loaded = load_selector_config({
        "question_selection": {"strategy": "rubric_based_ig", "information_gain": ig}
    })
    assert loaded.strategy == SelectionStrategy.RUBRIC_BASED_IG
    assert loaded.information_gain == ig
    assert load_selector_config({}).information_gain == {}


def test_selector_config_rejects_non_mapping_ig_settings():
    with pytest.raises(ValueError, match="information_gain"):
        load_selector_config({"question_selection": {"information_gain": [1]}})
