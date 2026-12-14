
"""Reproducible random seed generation for question selection.

Copyright (c) 2026 Yuta Wakui
Licensed under the MIT License.
"""

import hashlib
from typing import Hashable


def make_selector_seed(cv_seed: int, fold: int, user_id: Hashable) -> int:
    """Generate a reproducible random seed for question selection.

    The seed is deterministically derived from the cross-validation
    seed, fold number, and user identifier using SHA-256.

    Reproducibility assumes that user_id has a stable string
    representation across runs.

    Parameters
    ----------
    cv_seed : int
        Cross-validation random seed.
    fold : int
        Fold number.
    user_id : Hashable
        User identifier (e.g., str or int).

    Returns
    -------
    int
        Random seed in the range [0, 2**32 - 1].
    """
    seed_bytes = f"selector|{cv_seed}_{fold}_{user_id}".encode("utf-8")
    digest = hashlib.sha256(seed_bytes).digest()
    return int.from_bytes(digest[:4], "big", signed=False)