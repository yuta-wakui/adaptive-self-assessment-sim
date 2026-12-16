
"""Masked conditional probability models for information-gain selection.

Copyright (c) 2026 Yuta Wakui
Licensed under the MIT License.
"""

from dataclasses import dataclass
from numbers import Integral
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class _TargetModel:
    """Store a fitted target-specific probability model.

    Attributes
    ----------
    feature_items : tuple[str, ...]
        Current item features, excluding the prediction target.
    classes : np.ndarray
        Class labels observed in the training data.
    prior : np.ndarray
        Empirical class probability distribution in the training data.
    estimator : Optional[Pipeline]
        Fitted probability model. If None, the empirical prior is used.
    """

    feature_items: tuple[str, ...]
    classes: np.ndarray
    prior: np.ndarray
    estimator: Optional[Pipeline]


def _mask_features(
    values: np.ndarray,
    masks: np.ndarray,
    past_values: np.ndarray,
) -> np.ndarray:
    """Encode available values, binary availability indicators and past values.

    Parameters
    ----------
    values : np.ndarray
        Current feature values, shape (n_rows, n_items).
    masks : np.ndarray
        Boolean availability indicators with the same shape as values.
    past_values : np.ndarray
        Always-available history features, shape (n_rows, n_past_features).

    Returns
    -------
    np.ndarray
        Concatenated masked values, availability indicators and history,
        shape (n_rows, 2 * n_items + n_past_features).
    """
    return np.concatenate(
        [
            np.where(masks, values, 0.0),
            masks.astype(float),
            past_values,
        ],
        axis=1,
    )


def _sample_masks(
    n_rows: int,
    n_items: int,
    masks_per_row: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate empty, full and randomly sized intermediate masks.

    For intermediate masks, the number of available items is sampled
    uniformly from 1 to n_items - 1. Items are then selected randomly
    without replacement within each mask.

    Parameters
    ----------
    n_rows : int
        Number of original training rows.
    n_items : int
        Number of current item features, excluding the prediction target.
    masks_per_row : int
        Number of additional random intermediate masks per training row.
    rng : np.random.Generator
        Random generator used only for mask sampling.

    Returns
    -------
    np.ndarray
        Boolean masks with shape (n_patterns, n_rows, n_items).
    """
    # Include the state with no available current items.
    empty = np.zeros((n_rows, n_items), dtype=bool)
    patterns = [empty]

    # Include the state with all current items available.
    if n_items:
        patterns.append(np.ones_like(empty))

    # Generate random intermediate response states.
    if n_items > 1:
        for _ in range(masks_per_row):
            sizes = rng.integers(1, n_items, size=n_rows)

            # Assign a random rank to each item within each training row.
            order = rng.random((n_rows, n_items)).argsort(axis=1)
            ranks = order.argsort(axis=1)

            # Select the specified number of items without replacement.
            patterns.append(ranks < sizes[:, None])

    return np.stack(patterns)


class MaskedProbabilityEstimator:
    """Estimate target probabilities from partially available current items.

    Each target has its own model with a fixed feature layout. The target
    item is excluded from its own input features.

    Past DSA features are always available and are not masked.
    Real and imputed response values use the same encoding.
    """

    def __init__(
        self,
        item_cols: Sequence[str],
        overall_col: str,
        past_cols: Sequence[str],
        models: Mapping[str, _TargetModel],
    ) -> None:
        """Store fitted probability models and their feature definitions.

        Parameters
        ----------
        item_cols : Sequence[str]
            Current item names in configuration order.
        overall_col : str
            Overall assessment target name.
        past_cols : Sequence[str]
            Always-available history column names.
        models : Mapping[str, _TargetModel]
            Fitted probability models indexed by prediction target.
        """
        self.item_cols = tuple(item_cols)
        self.overall_col = overall_col
        self.past_cols = tuple(past_cols)
        self._models = dict(models)

    @classmethod
    def fit(
        cls,
        train_df: pd.DataFrame,
        item_cols: Sequence[str],
        overall_col: str,
        *,
        past_cols: Sequence[str] = (),
        masks_per_row: int = 8,
        random_state: int = 42,
        model_params: Optional[Mapping[str, Any]] = None,
    ) -> "MaskedProbabilityEstimator":
        """Fit one conditional model per item and one for the overall assessment.

        Each original training row is augmented with multiple availability
        masks. Sample weights are normalized so that the total weight of
        the augmented samples derived from each original row equals one.

        Parameters
        ----------
        train_df : pd.DataFrame
            Original training rows from the current fold only.
        item_cols : Sequence[str]
            Current checklist item columns in configuration order.
        overall_col : str
            Current overall assessment column.
        past_cols : Sequence[str]
            Always-available past assessment columns (empty for SSA).
        masks_per_row : int
            Additional intermediate masks per training row.
            Empty and full masks are also included whenever distinct.
            Must be a positive integer.
        random_state : int
            Fold-specific seed for mask generation and model fitting.
        model_params : Optional[Mapping[str, Any]]
            Optional logistic regression parameters.
            The random_state parameter must be specified separately.
            Class weighting other than None is not supported.

        Returns
        -------
        MaskedProbabilityEstimator
            Fitted target-specific probability models.
        """
        # Define prediction targets and required training columns.
        items = tuple(item_cols)
        past = tuple(past_cols)
        targets = (*items, overall_col)
        columns = (*targets, *past)

        # Validate training configuration.
        if not items or len(set(columns)) != len(columns):
            raise ValueError(
                "Current items, overall target and past columns "
                "must be distinct."
            )

        if (
            not isinstance(masks_per_row, Integral)
            or isinstance(masks_per_row, bool)
            or masks_per_row < 1
        ):
            raise ValueError(
                "masks_per_row must be a positive integer."
            )

        masks_per_row = int(masks_per_row)

        if train_df.empty:
            raise ValueError("Training data must not be empty.")

        if not train_df.columns.is_unique:
            raise ValueError(
                "Training data must have unique column names."
            )

        missing = set(columns) - set(train_df.columns)

        if missing:
            raise ValueError(
                "Missing probability-model training columns: "
                f"{sorted(missing)}."
            )

        # Convert the required training columns to a numeric array.
        values = train_df.loc[:, list(columns)].to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(
                "Probability-model training data must contain "
                "finite numeric values."
            )

        positions = {
            c: i for i, c in enumerate(columns)
        }

        # Validate discrete target labels.
        target_values = values[:, :len(targets)]

        if not np.equal(
            target_values,
            np.trunc(target_values),
        ).all():
            raise ValueError(
                "Probability-model target labels must be integers."
            )

        if (
            np.any(target_values < -(2**53 - 1))
            or np.any(target_values > 2**53 - 1)
        ):
            raise ValueError(
                "Probability-model target labels exceed "
                "the supported integer range."
            )

        # Extract always-available past assessment features.
        history = values[:, [positions[c] for c in past]]

        # Configure logistic regression.
        params = {"max_iter": 5000}
        params.update(dict(model_params or {}))

        if "random_state" in params:
            raise ValueError(
                "Specify random_state separately from IG model_params."
            )

        if params.get("class_weight") is not None:
            raise ValueError(
                "Class weighting is not supported for IG probability models."
            )

        # Generate independent random streams for each target model.
        target_seeds = np.random.SeedSequence(
            random_state
        ).spawn(len(targets))

        models: dict[str, _TargetModel] = {}

        # Fit one model per current item and overall assessment.
        for target, child_seed in zip(targets, target_seeds):
            # Separate random streams for mask sampling and model fitting.
            mask_seed, model_seed = child_seed.spawn(2)

            rng = np.random.default_rng(mask_seed)
            seed = int(model_seed.generate_state(1)[0])

            # Exclude the prediction target from its own input features.
            feature_items = tuple(
                c for c in items if c != target
            )

            current = values[
                :, [positions[c] for c in feature_items]
            ]

            y = values[:, positions[target]].astype(np.int64)

            # Estimate the empirical class probability distribution.
            classes, counts = np.unique(y, return_counts=True)
            prior = counts / counts.sum()

            estimator = None

            # Use the empirical prior if only one class is observed
            # or no possible input features are available.
            if len(classes) > 1 and (feature_items or past):
                # Generate availability masks for training augmentation.
                masks = _sample_masks(
                    n_rows=len(y),
                    n_items=len(feature_items),
                    masks_per_row=masks_per_row,
                    rng=rng,
                )

                # Construct augmented features and corresponding targets.
                X = np.concatenate(
                    [
                        _mask_features(current, mask, history)
                        for mask in masks
                    ],
                    axis=0,
                )

                y_aug = np.tile(y, len(masks))

                # Build the probability estimation pipeline.
                estimator = Pipeline([
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        LogisticRegression(
                            **params,
                            random_state=seed,
                        ),
                    ),
                ])

                # Preserve the total sample weight of the original data.
                sample_weights = np.full(
                    len(y_aug),
                    1.0 / len(masks),
                    dtype=float,
                )

                # Fit the weighted logistic regression model.
                estimator.fit(
                    X,
                    y_aug,
                    clf__sample_weight=sample_weights,
                )

                classes = np.asarray(estimator.classes_)

            # Store the target-specific model and class information.
            models[target] = _TargetModel(
                feature_items=feature_items,
                classes=classes,
                prior=prior,
                estimator=estimator,
            )

        return cls(items, overall_col, past, models)

    def predict_proba(
        self,
        target: str,
        states: Sequence[Mapping[str, int]],
        past: Optional[Mapping[str, int]] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict class distributions for a batch of current response states.

        Parameters
        ----------
        target : str
            Item or overall assessment to predict.
        states : Sequence[Mapping[str, int]]
            Current available item values for each state.
            A target item must not appear in its own state.
            Missing items have mask zero.
        past : Optional[Mapping[str, int]]
            Past DSA values, identical across the batch (empty for SSA).

        Returns
        -------
        classes : np.ndarray
            Class labels observed in the training fold, in
            probability-column order.
        probabilities : np.ndarray
            Conditional probabilities, shape
            (len(states), len(classes)).
        """
        # Validate the requested prediction target.
        if not states:
            raise ValueError(
                "At least one response state is required."
            )

        if target not in self._models:
            raise ValueError(
                f"Unknown probability-model target: {target!r}."
            )

        model = self._models[target]

        # Validate always-available past assessment features.
        history = {} if past is None else past

        if set(history) != set(self.past_cols):
            raise ValueError(
                "Past response columns do not match "
                "the fitted probability models."
            )

        # Reject unknown features and the prediction target itself.
        valid_items = set(model.feature_items)

        for state in states:
            unknown = set(state) - valid_items

            if unknown:
                raise ValueError(
                    f"Invalid features for target {target!r}: "
                    f"{sorted(unknown)}."
                )

        # Encode current response values in the fitted feature order.
        current = np.asarray(
            [
                [
                    state.get(c, 0)
                    for c in model.feature_items
                ]
                for state in states
            ],
            dtype=float,
        )

        # Distinguish unavailable items from available items with value zero.
        masks = np.asarray(
            [
                [
                    c in state
                    for c in model.feature_items
                ]
                for state in states
            ],
            dtype=bool,
        )

        # Repeat the same past assessment values across the batch.
        past_values = np.asarray(
            [history[c] for c in self.past_cols],
            dtype=float,
        )

        past_values = np.tile(
            past_values,
            (len(states), 1),
        )

        # Construct features using the same encoding as training.
        X = _mask_features(
            current,
            masks,
            past_values,
        )

        if not np.isfinite(X).all():
            raise ValueError(
                "Available response values must be finite numeric values."
            )

        # Predict conditional probabilities or use the empirical prior.
        if model.estimator is None:
            probabilities = np.tile(
                model.prior,
                (len(states), 1),
            )
        else:
            probabilities = model.estimator.predict_proba(X)

        return model.classes.copy(), probabilities