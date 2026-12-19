"""Unit tests for entropy and the Information Gain calculation.

Copyright (c) 2026 Yuta Wakui
Licensed under the MIT License.
"""

import math

import numpy as np
import pytest

from adaptive_self_assessment.components.information_gain import (
    IGDiagnostics, compute_information_gain, entropy,
)

ITEMS = ["q1", "q2", "q3"]

@pytest.mark.parametrize("p, expected", [([1.0, 0.0], 0.0), ([0.5, 0.5], 1.0)])
def test_entropy(p, expected):
    assert float(entropy(np.array(p))) == pytest.approx(expected)

@pytest.mark.parametrize("p", [[-0.1, 1.1], [0.2, 0.2], [float("nan"), 1.0], []])
def test_entropy_rejects_invalid_distribution(p):
    with pytest.raises(ValueError):
        entropy(np.array(p))

class ToyEstimator:
    """Known distributions for independent formula checks."""
    item_cols = ("q1", "q2", "q3")
    overall_col = "overall"
    past_cols = ()

    def predict_proba(self, target, states, past=None):
        classes = np.array([0, 1])
        result = []
        for state in states:
            assert target not in state
            if target == "overall":
                # Direct baseline is certain, hypothetical distribution less so.
                p = 1.0 if not state else 0.5
            elif not state:
                p = {"q1": 0.5, "q2": 0.8, "q3": 0.3}[target]
            else:
                # Target- and candidate-dependent distributions.
                item, value = next(iter(state.items()))
                p = 0.5 if target == "q3" else (0.1 if value else 0.7)
                if item == "q3":
                    p = 0.9 if value else 0.4
            result.append([p, 1.0 - p])
        return classes, np.array(result)

def test_item_ig_matches_independent_direct_formula():
    m = ToyEstimator()
    scores = compute_information_gain(m, ITEMS, {}, objective="items")
    for i in ITEMS:
        classes, q = m.predict_proba(i, [{}])
        expected = 0.0
        for j in ITEMS:
            if i == j:
                continue
            _, p0 = m.predict_proba(j, [{}])
            post = 0.0
            for v, weight in zip(classes, q[0]):
                _, p1 = m.predict_proba(j, [{i: int(v)}])
                post += float(weight * independent_entropy(p1[0]))
            expected += float(independent_entropy(p0[0])) - post
        assert scores[i] == pytest.approx(expected / (len(ITEMS) - 1))

class ValueDependentEstimator:
    """Hand-defined model whose best candidate depends on a known value."""
    item_cols = ("q1", "q2", "q3")
    overall_col = "overall"
    past_cols = ()

    def predict_proba(self, target, states, past=None):
        distributions = []
        for state in states:
            assert target not in state
            if target != "overall":
                distributions.append([0.5, 0.5])
                continue
            relevant = "q2" if state["q1"] == 0 else "q3"
            if relevant in state:
                v = state[relevant]
                distributions.append([1.0, 0.0] if v == 0 else [0.0, 1.0])
            else:
                distributions.append([0.5, 0.5])
        return np.array([0, 1]), np.asarray(distributions)

def independent_entropy(p):
    return -sum(float(v) * math.log2(float(v)) for v in p if v > 0)


def test_entropy_batch():
    np.testing.assert_allclose(entropy(np.array([[0.5, 0.5], [0, 1]])), [1, 0])


def test_negative_rubric_ig_and_configuration_order():
    model = ToyEstimator()
    scores = compute_information_gain(model, ITEMS[::-1], {})
    assert list(scores) == ITEMS
    assert scores == pytest.approx(dict.fromkeys(ITEMS, -1.0))


@pytest.mark.parametrize("value, best", [(0, "q2"), (1, "q3")])
def test_rubric_hand_calculation_and_input_immutability(value, best):
    known = {"q1": value}
    candidates = ["q3", "q2"]
    past = {}
    scores = compute_information_gain(ValueDependentEstimator(), candidates, known, past=past)
    assert scores[best] == pytest.approx(1.0)
    assert scores[next(q for q in candidates if q != best)] == pytest.approx(0.0)
    assert known == {"q1": value}
    assert candidates == ["q3", "q2"]
    assert past == {}


@pytest.mark.parametrize("candidates, known", [([], {}), (["q1"], {}), (["q1", "q1"], {}), (["q1", "q2"], {}), (ITEMS, {"q1": 0})])
def test_invalid_candidate_partition(candidates, known):
    with pytest.raises(ValueError):
        compute_information_gain(ToyEstimator(), candidates, known)


def test_invalid_objective():
    with pytest.raises(ValueError):
        compute_information_gain(ToyEstimator(), ITEMS, {}, objective="invalid")


def test_diagnostics_negative_and_total_statistics():
    d = IGDiagnostics()
    d.record(dict(zip(ITEMS + ["q4"], [-0.2, 0.5, 0.1, 0.2])))
    out = d.as_dict()
    assert out["ig_mean_score"] == pytest.approx(0.15)
    assert out["ig_negative_mean_score"] == pytest.approx(-0.2)
    assert out["ig_negative_min_score"] == pytest.approx(-0.2)
    d.record({"q1": -0.4, "q2": -0.1})
    d.record_bypass()
    out = d.as_dict()
    assert out["ig_scored_steps"] == 2
    assert out["ig_candidate_scores"] == 6
    assert out["ig_negative_scores"] == 3
    assert out["ig_negative_rate"] == pytest.approx(0.5)
    assert out["ig_all_negative_steps"] == 1
    assert out["ig_all_negative_step_rate"] == pytest.approx(0.5)
    assert out["ig_negative_score_sum"] == pytest.approx(-0.7)
    assert out["ig_negative_mean_score"] == pytest.approx(-0.7 / 3)
    assert out["ig_negative_min_score"] == pytest.approx(-0.4)
    assert out["ig_bypassed_steps"] == 1


def test_diagnostics_no_negative_scores():
    d = IGDiagnostics()
    d.record_bypass()
    assert d.as_dict()["ig_negative_rate"] is None
    d.record({"q1": 0.1, "q2": 0.2})
    out = d.as_dict()
    assert out["ig_negative_rate"] == 0
    assert out["ig_negative_score_sum"] == 0
    assert out["ig_negative_mean_score"] is None
    assert out["ig_negative_min_score"] is None
    assert out["ig_min_score"] == pytest.approx(0.1)


@pytest.mark.parametrize("scores", [{}, {"q1": float("nan")}, {"q1": float("inf")}])
def test_invalid_diagnostics_do_not_mutate_state(scores):
    d = IGDiagnostics()
    before = d.as_dict()
    with pytest.raises(ValueError):
        d.record(scores)
    assert d.as_dict() == before
