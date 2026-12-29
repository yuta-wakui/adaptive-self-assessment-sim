"""Unit tests for passing the logistic regression C to scikit-learn.

Copyright (c) 2026 Yuta Wakui
Licensed under the MIT License.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from adaptive_self_assessment.components import predictor, sklearn_compat
from adaptive_self_assessment.components.probability_estimator import (
    MaskedProbabilityEstimator,
)
from adaptive_self_assessment.components.sklearn_compat import (
    LOGISTIC_REGRESSION_HAS_ALPHA,
    logistic_regression_kwargs,
)

needs_alpha = pytest.mark.skipif(
    not LOGISTIC_REGRESSION_HAS_ALPHA, reason="scikit-learn without alpha in LogisticRegression"
)


@needs_alpha
def test_c_is_passed_as_its_reciprocal_alpha():
    params = {"C": 0.25, "max_iter": 5000}
    assert logistic_regression_kwargs(params) == {"alpha": 4.0, "max_iter": 5000}
    assert params == {"C": 0.25, "max_iter": 5000}  # input unchanged


def test_arguments_without_c_are_unchanged():
    assert logistic_regression_kwargs({"max_iter": 10}) == {"max_iter": 10}


def test_c_is_kept_for_versions_without_alpha(monkeypatch):
    monkeypatch.setattr(sklearn_compat, "LOGISTIC_REGRESSION_HAS_ALPHA", False)
    assert logistic_regression_kwargs({"C": 0.5}) == {"C": 0.5}


@needs_alpha
@pytest.mark.parametrize("params, message", [
    ({"C": 1.0, "alpha": 1.0}, "either C or alpha"),
    ({"C": 0}, "positive number"),
    ({"C": -1.0}, "positive number"),
    ({"C": float("nan")}, "positive number"),
    ({"C": True}, "positive number"),
    ({"C": "1.0"}, "positive number"),
])
def test_invalid_c_is_rejected(params, message):
    with pytest.raises(ValueError, match=message):
        logistic_regression_kwargs(params)


@needs_alpha
@pytest.mark.parametrize("c", [0.01, 0.3, 1.0, 5.0])
def test_alpha_gives_the_same_model_as_c(c):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 3))
    y = (X[:, 0] + 0.5 * rng.normal(size=60) > 0).astype(int) + (X[:, 1] > 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        old = LogisticRegression(C=c, max_iter=5000).fit(X, y)
    new = LogisticRegression(**logistic_regression_kwargs({"C": c, "max_iter": 5000})).fit(X, y)
    np.testing.assert_allclose(new.predict_proba(X), old.predict_proba(X), rtol=0, atol=1e-12)


def test_models_with_c_are_built_without_deprecation_warnings():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(40, 2))
    y = (X[:, 0] > 0).astype(int)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        predictor._build_model("logistic_regression", {"C": 0.5}, random_state=0).fit(X, y)
        MaskedProbabilityEstimator.fit(
            pd.DataFrame({"q1": y, "q2": 1 - y, "y": y}), ["q1", "q2"], "y",
            masks_per_row=2, random_state=0, model_params={"C": 0.5},
        )
