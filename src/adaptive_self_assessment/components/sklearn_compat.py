"""Compatibility with the scikit-learn versions supported by the project.

scikit-learn 1.10 deprecated the regularization parameter ``C`` of
``LogisticRegression`` in favour of ``alpha = 1 / C``, which gives the same
model, and will remove ``C`` in 1.14. Configurations keep using ``C``; it is
passed as ``alpha`` only to versions that accept ``alpha``.

Copyright (c) 2026 Yuta Wakui
Licensed under the MIT License.
"""

import inspect
import math
from numbers import Real
from typing import Any, Dict, Mapping

from sklearn.linear_model import LogisticRegression

LOGISTIC_REGRESSION_HAS_ALPHA = "alpha" in inspect.signature(LogisticRegression).parameters


def logistic_regression_kwargs(params: Mapping[str, Any]) -> Dict[str, Any]:
    """Return LogisticRegression arguments, passing C as alpha = 1 / C if supported.

    Parameters
    ----------
    params : Mapping[str, Any]
        Arguments for LogisticRegression, possibly with C. It is not modified.

    Returns
    -------
    Dict[str, Any]
        The same arguments. If the installed scikit-learn accepts alpha and C is
        given, C is replaced by alpha = 1 / C; otherwise they are unchanged.

    Raises
    ------
    ValueError
        If C is converted and is not a positive number, or alpha is also given.
    """
    out = dict(params)
    if not LOGISTIC_REGRESSION_HAS_ALPHA or "C" not in out:
        return out
    if "alpha" in out:
        raise ValueError("Specify either C or alpha for logistic regression, not both.")
    c = out.pop("C")
    if isinstance(c, bool) or not isinstance(c, Real) or math.isnan(c) or c <= 0:
        raise ValueError(f"Logistic regression C must be a positive number: {c!r}")
    out["alpha"] = 1.0 / c
    return out
