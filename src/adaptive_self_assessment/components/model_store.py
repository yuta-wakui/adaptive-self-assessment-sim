"""In-memory cache for trained scikit-learn estimators.

Copyright (c) 2026 Yuta Wakui
Licensed under the MIT License.
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, Hashable, Optional, Tuple

from sklearn.base import BaseEstimator

logger = logging.getLogger(__name__)

CacheKey = Tuple[Hashable, ...]


@dataclass
class ModelStore:
    """Manage trained estimators using hashable cache keys.

    Attributes
    ----------
    models : Dict[CacheKey, BaseEstimator]
        Cached estimators.
    fit_time : float
        Total seconds spent fitting the estimators stored here.
    """

    models: Dict[CacheKey, BaseEstimator] = field(default_factory=dict)
    fit_time: float = 0.0

    def clear(self) -> None:
        """Clear all cached models."""
        self.models.clear()
        logger.debug("[CACHE][CLEAR] All cached models have been cleared.")

    def size(self) -> int:
        """Return the number of cached models."""
        return len(self.models)

    def get(self, key: CacheKey) -> Optional[BaseEstimator]:
        """Retrieve a cached model, or None if the key does not exist."""
        model = self.models.get(key)

        if model is None:
            logger.debug("[CACHE][MISS] key=%s (size=%d)", key, self.size())
        else:
            logger.debug("[CACHE][HIT] key=%s (size=%d)", key, self.size())

        return model

    def set(self, key: CacheKey, model: BaseEstimator) -> None:
        """Store a trained model under the given cache key."""
        self.models[key] = model
        logger.debug("[CACHE][STORE] key=%s (size=%d)", key, self.size())