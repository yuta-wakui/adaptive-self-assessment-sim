"""Data preprocessing: missing-value removal and rare overall score classes.

Rows with a missing value in any column used by the simulation are removed
when the data are loaded, before the cross-validation splits. Whether a row is
removed depends only on that row, so no information is shared between
training and test data.

Classes below the configured minimum class proportion are excluded
from the target classes. They are identified using only the training
data of each fold and removed from it. Test respondents in excluded
classes are simulated and logged but are not included in the
evaluation metrics.

Copyright (c) 2026 Yuta Wakui
Licensed under the MIT License.
"""

from typing import Any, Dict, Optional, Sequence, Tuple

import pandas as pd


def remove_missing_rows(
    df: pd.DataFrame,
    columns: Sequence[str],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Remove rows with a missing value in any of the used columns.

    Missing values in other columns do not remove a row. Used columns that
    were read as floating point only because of missing values are converted
    back to integers when all retained values are whole numbers.

    Parameters
    ----------
    df : pd.DataFrame
        Loaded data. It is not modified.
    columns : Sequence[str]
        Columns used by the simulation.

    Returns
    -------
    pd.DataFrame
        Retained rows in their original order, with a new default index.
    pd.DataFrame
        Removed rows, with their original index.

    Raises
    ------
    ValueError
        If a used column is not in the data or no rows remain.
    """
    absent = [c for c in columns if c not in df.columns]
    if absent:
        raise ValueError(f"Columns not found in the data: {absent}")
    missing = df[list(columns)].isna().any(axis=1)
    removed = df[missing].copy()
    out = df[~missing].reset_index(drop=True)
    if out.empty:
        raise ValueError(
            f"No rows remain after removing rows with missing values "
            f"({len(df)} rows loaded)."
        )
    for col in columns:
        values = out[col]
        if pd.api.types.is_float_dtype(values) and (values % 1 == 0).all():
            out[col] = values.astype("int64")
    return out, removed


def remove_rare_classes(
    train_df: pd.DataFrame,
    target_col: str,
    min_class_ratio: Optional[float],
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Remove rows of rare overall score classes from one fold's training data.

    The classes are judged in each fold's training data, so a class near the
    threshold can be a target class in some folds and not in others.

    Parameters
    ----------
    train_df : pd.DataFrame
        Training data of the current fold. It is not modified.
    target_col : str
        Overall score to predict. Past DSA scores are input features, so their
        class sizes are not considered.
    min_class_ratio : Optional[float]
        Minimum proportion of the training rows required to keep a class.
        None disables the step.

    Returns
    -------
    pd.DataFrame
        Retained training rows in their original order.
    Dict[str, Any]
        Training rows before removal and removed, the removed and retained
        classes in ascending order and the number of retained classes; empty
        if the step is disabled.

    Raises
    ------
    ValueError
        If no training rows remain.
    """
    if min_class_ratio is None:
        return train_df, {}

    counts = train_df[target_col].value_counts()
    retained = counts.index[counts / len(train_df) >= min_class_ratio]
    out = train_df[train_df[target_col].isin(retained)].copy()
    if out.empty:
        raise ValueError("No training rows remain after removing rare classes.")
    return out, {
        "num_train_before_removal": len(train_df),
        "num_train_removed": len(train_df) - len(out),
        "removed_classes": sorted(counts.index.difference(retained).tolist()),
        "retained_classes": sorted(retained.tolist()),
        "num_retained_classes": len(retained),
    }


def require_multiple_classes(train_df: pd.DataFrame, target_col: str, fold: int) -> None:
    """Stop before model fitting if the overall score has fewer than two classes.

    This applies after rare-class removal, and also when it is disabled.
    Training data with a single overall score class do not support a
    meaningful multiclass classification experiment. Such folds are
    neither skipped nor handled using constant predictions.

    Parameters
    ----------
    train_df : pd.DataFrame
        Training data of the current fold after preprocessing.
    target_col : str
        Overall score to predict.
    fold : int
        Fold number, reported in the error message.

    Raises
    ------
    ValueError
        If the training data contain fewer than two overall score classes.
    """
    classes = sorted(train_df[target_col].dropna().unique().tolist())
    if len(classes) < 2:
        raise ValueError(
            f"Fold {fold}: the overall score '{target_col}' has fewer than two classes "
            f"in the training data after preprocessing (classes: {classes}, "
            f"training rows: {len(train_df)})."
        )


def mark_evaluated(
    logs_df: pd.DataFrame,
    train_targets: pd.Series,
    min_class_ratio: Optional[float],
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Flag test respondents whose overall score class is a target class.

    The target classes are those retained in the training data. This is decided
    after prediction and only affects the metrics. Nobody is excluded unless a
    minimum class ratio is configured.

    Parameters
    ----------
    logs_df : pd.DataFrame
        Per-respondent logs of the current fold, containing actual_ra.
    train_targets : pd.Series
        Current overall scores of the retained training rows.
    min_class_ratio : Optional[float]
        Setting used by remove_rare_classes.

    Returns
    -------
    pd.DataFrame
        Logs with an is_evaluated column, or unchanged logs if not applicable.
    Dict[str, int]
        Numbers of evaluated and excluded test respondents, if applicable.
    """
    if min_class_ratio is None:
        return logs_df, {}
    evaluated = logs_df["actual_ra"].isin(train_targets.unique())
    return logs_df.assign(is_evaluated=evaluated), {
        "num_test_evaluated": int(evaluated.sum()),
        "num_test_excluded": int((~evaluated).sum()),
    }