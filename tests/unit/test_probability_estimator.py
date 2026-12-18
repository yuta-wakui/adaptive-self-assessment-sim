"""Unit tests for the masked probability estimator used by Information Gain.

Copyright (c) 2026 Yuta Wakui
Licensed under the MIT License.
"""

import numpy as np
import pandas as pd
import pytest

from adaptive_self_assessment.components.probability_estimator import (
    MaskedProbabilityEstimator, _mask_features, _sample_masks,
)

def make_data():
    rng = np.random.default_rng(123)
    q1 = rng.integers(0, 3, 80)
    q2 = (q1 + rng.integers(0, 2, 80)) % 3
    q3 = rng.integers(0, 3, 80)
    return pd.DataFrame({"q1": q1, "q2": q2, "q3": q3,
                         "overall": (q1 + q2 + q3) // 2,
                         "past_overall": q1, "past_q1": q2})

ITEMS = ["q1", "q2", "q3"]

def test_mask_encoding_distinguishes_zero_from_missing():
    X = _mask_features(np.array([[0.0], [0.0]]),
                       np.array([[True], [False]]), np.empty((2, 0)))
    np.testing.assert_array_equal(X, [[0.0, 1.0], [0.0, 0.0]])

def test_masks_have_expected_sizes_and_boundary_states():
    masks = _sample_masks(10, 4, 8, np.random.default_rng(0))
    assert masks.shape == (10, 10, 4)
    assert not masks[0].any()
    assert masks[1].all()
    assert ((masks[2:].sum(axis=2) >= 1) & (masks[2:].sum(axis=2) < 4)).all()

@pytest.mark.parametrize("past_cols", [[], ["past_overall", "past_q1"]])
def test_real_estimator_reproducible_and_excludes_targets(past_cols):
    train = make_data()
    kwargs = dict(past_cols=past_cols, masks_per_row=2, random_state=23)
    m1 = MaskedProbabilityEstimator.fit(train, ITEMS, "overall", **kwargs)
    m2 = MaskedProbabilityEstimator.fit(train, ITEMS, "overall", **kwargs)
    past = {c: 1 for c in past_cols}
    assert len(m1._models) == 4
    for target in [*ITEMS, "overall"]:
        assert target not in m1._models[target].feature_items
        classes, p = m1.predict_proba(target, [{}, {"q2": 0}] if target != "q2" else [{}, {"q1": 0}], past)
        classes2, p2 = m2.predict_proba(target, [{}, {"q2": 0}] if target != "q2" else [{}, {"q1": 0}], past)
        np.testing.assert_array_equal(classes, classes2)
        np.testing.assert_allclose(p, p2, atol=1e-12)
        np.testing.assert_allclose(p.sum(axis=1), 1)
    with pytest.raises(ValueError, match="Invalid features"):
        m1.predict_proba("q1", [{"q1": 2}], past)

def test_constant_target_and_no_feature_prior():
    data = pd.DataFrame({"q": [0, 0, 2, 2, 2], "overall": [1, 1, 1, 1, 1]})
    m = MaskedProbabilityEstimator.fit(data, ["q"], "overall")
    c, p = m.predict_proba("q", [{}])
    np.testing.assert_array_equal(c, [0, 2])
    np.testing.assert_allclose(p, [[0.4, 0.6]])
    c, p = m.predict_proba("overall", [{}, {"q": 2}])
    np.testing.assert_array_equal(c, [1])
    np.testing.assert_allclose(p, [[1], [1]])

def test_dsa_history_required_and_training_missing_values_rejected():
    data = make_data()
    m = MaskedProbabilityEstimator.fit(data, ITEMS, "overall", past_cols=["past_overall"])
    with pytest.raises(ValueError, match="Past response columns"):
        m.predict_proba("q1", [{}])
    data.loc[0, "q1"] = np.nan
    with pytest.raises(ValueError, match="finite numeric values"):
        MaskedProbabilityEstimator.fit(data, ITEMS, "overall")

@pytest.mark.parametrize("count", [0, -1, True, 1.5])
def test_invalid_mask_counts(count):
    with pytest.raises(ValueError, match="positive integer"):
        MaskedProbabilityEstimator.fit(make_data(), ITEMS, "overall", masks_per_row=count)


def test_numpy_integer_mask_count():
    MaskedProbabilityEstimator.fit(make_data(), ITEMS, "overall", masks_per_row=np.int64(2))


@pytest.mark.parametrize("weight", ["balanced", {0: 2}])
def test_class_weights_rejected(weight):
    with pytest.raises(ValueError, match="Class weighting"):
        MaskedProbabilityEstimator.fit(make_data(), ITEMS, "overall", model_params={"class_weight": weight})


def test_augmented_sample_weight_preserves_original_weight(monkeypatch):
    from sklearn.pipeline import Pipeline

    original = Pipeline.fit
    calls = []

    def capture(self, X, y, **kwargs):
        weights = kwargs["clf__sample_weight"]
        assert len(weights) == len(y)
        assert weights.sum() == pytest.approx(len(make_data()))
        np.testing.assert_allclose(weights, len(make_data()) / len(y))
        calls.append(len(y))
        return original(self, X, y, **kwargs)

    monkeypatch.setattr(Pipeline, "fit", capture)
    MaskedProbabilityEstimator.fit(make_data(), ITEMS, "overall", masks_per_row=3)
    assert len(calls) == 4
