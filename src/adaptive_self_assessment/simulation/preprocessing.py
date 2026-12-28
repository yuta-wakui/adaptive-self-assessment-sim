"""Data preprocessing: missing-value removal and rare overall score classes.

Rows with a missing value in any column used by the simulation are removed
when the data are loaded, before the cross-validation splits. Whether a row is
removed depends only on that row, so no information is shared between
training and test data.

Rare classes of the overall score to predict can be merged into an adjacent
class when the data are loaded, before the splits. The merge is decided once
from the class sizes of all loaded rows and fixes the classes to predict for
every fold; it is a definition of the prediction target, not a statistic
fitted to the training data. Past DSA scores are input features and are
never merged.

Classes below the configured minimum class proportion are excluded
from the target classes. They are identified using only the training
data of each fold and removed from it. Test respondents in excluded
classes are simulated and logged but are not included in the
evaluation metrics.

Copyright (c) 2026 Yuta Wakui
Licensed under the MIT License.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple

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


def _plain(value: Any) -> Any:
    """Return a class label as a plain Python number, for logging and JSON."""
    value = value.item() if hasattr(value, "item") else value
    return int(value) if isinstance(value, float) and value.is_integer() else value


def _merge_target(classes: List[Any], sizes: Dict[Any, int], rare: Any) -> Any:
    """Return the adjacent class that a rare class is merged into.

    An edge class goes to its only neighbour. A middle class goes to the
    smaller neighbour; if both are the same size, to the neighbour closer to
    the centre of the current range of classes, and to the lower one if they
    are equally close.
    """
    i = classes.index(rare)
    if i == 0:
        return classes[1]
    if i == len(classes) - 1:
        return classes[-2]
    lower, upper = classes[i - 1], classes[i + 1]
    if sizes[lower] != sizes[upper]:
        return lower if sizes[lower] < sizes[upper] else upper
    centre = (classes[0] + classes[-1]) / 2
    return lower if abs(lower - centre) <= abs(upper - centre) else upper


def merge_rare_classes(
    df: pd.DataFrame,
    target_col: str,
    min_count: Optional[int],
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Merge overall score classes with fewer than min_count rows into a neighbour.

    The classes are ordinal. While a class has fewer than min_count rows, the
    smallest such class (the lowest one if several are equally small) is merged
    into an adjacent class chosen by _merge_target, and the merged rows take the
    label of that class. Merging repeats, so a class can absorb a merged class
    and then be merged itself. The decision uses the class sizes of all rows
    passed in, once, before the cross-validation splits.

    Parameters
    ----------
    df : pd.DataFrame
        Loaded data after missing-value removal. It is not modified.
    target_col : str
        Overall score to predict. Past DSA scores are not merged.
    min_count : Optional[int]
        Minimum number of rows required to keep a class. None disables the step.

    Returns
    -------
    pd.DataFrame
        Data with the merged labels, in the original row order.
    Dict[str, Any]
        Class sizes before and after merging and the original classes that
        were merged with the class they now belong to; empty if disabled.

    Raises
    ------
    ValueError
        If merging would leave fewer than two classes.
    """
    if min_count is None:
        return df, {}

    counts = df[target_col].value_counts()
    sizes = {_plain(c): int(n) for c, n in counts.items()}
    before = dict(sorted(sizes.items()))
    mapping = {c: c for c in before}
    while True:
        classes = sorted(sizes)
        rare = [c for c in classes if sizes[c] < min_count]
        if not rare:
            break
        if len(classes) <= 2:
            raise ValueError(
                f"Merging overall score classes with fewer than {min_count} rows in "
                f"'{target_col}' would leave fewer than two classes "
                f"(class sizes: {before})."
            )
        merged = min(rare, key=lambda c: (sizes[c], c))
        target = _merge_target(classes, sizes, merged)
        sizes[target] += sizes.pop(merged)
        mapping = {c: target if m == merged else m for c, m in mapping.items()}

    out = df.copy()
    out[target_col] = df[target_col].map(lambda v: mapping[_plain(v)]).astype(
        df[target_col].dtype
    )
    return out, {
        "class_counts_before_merge": before,
        "class_counts_after_merge": dict(sorted(sizes.items())),
        "merged_classes": {c: m for c, m in mapping.items() if c != m},
    }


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