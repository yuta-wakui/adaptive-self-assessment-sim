"""Metric calculation and aggregation for self-assessment simulations.

Copyright (c) 2026 Yuta Wakui
Licensed under the MIT License.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

PRED_REQUIRED_COLS = [
    "actual_ra",
    "predicted_ra",
    "is_confident"
]

LOG_STATS_REQUIRED_COLS = [
    "num_answered_questions",
    "num_complemented_questions",
    "complement_accuracy",
    "response_time",
]

# Components of response_time, in seconds per respondent.
TIME_COLS = ("fit_time", "selection_time", "prediction_time")

# ----------------------------
# Validation helpers
# ----------------------------

def validate_columns(df: pd.DataFrame, required: Sequence[str], df_name: str) -> None:
    """
    Validate that required columns are present in the DataFrame.
    Parameters:
    -----------
        df: pd.DataFrame
            DataFrame to validate
        required: Sequence[str]
            List of required column names
        df_name: str
            Name of the DataFrame (for error messages)
    Returns:
    -------
        None
    """
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in {df_name}: {missing}")

# (item, predicted, confidence, actual)
ComplementedItem = Tuple[str, int, float, int]

def complement_accuracy(complemented_items: Sequence[ComplementedItem]) -> Tuple[Optional[float], List[str]]:
    """
    Calculate the accuracy of complemented items.
    Parameters:
    -----------
        complemented_items: Sequence[ComplementedItem]
            List of tuples (item, predicted, confidence, actual)
    Returns:
    -------
        accuracy: Optional[float]
            Accuracy of complemented items, or None if no items
        correct_items: List[str]
            List of correctly complemented item names
    """
    if not complemented_items:
        return None, []

    correct_items = [item for (item, pred, _, actual) in complemented_items if pred == actual]
    return len(correct_items) / len(complemented_items), correct_items

# ----------------------------
# Metrics summarization
# ----------------------------

_BOOLEAN_STRINGS = {"true": True, "false": False}

def boolean_column(logs_df: pd.DataFrame, col: str) -> pd.Series:
    """Return a logged flag as booleans without implicit truthiness.

    Accepted values are booleans, the integers 0 and 1, and the strings "True"
    and "False" in any case, as written to and read back from CSV files. A
    plain ``astype(bool)`` would treat the string "False" as True.

    Raises
    ------
    ValueError
        If the column contains missing or other values.
    """
    def convert(value: Any) -> Optional[bool]:
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        if isinstance(value, (int, float, np.integer, np.floating)) and value in (0, 1):
            return bool(value)
        if isinstance(value, str):
            return _BOOLEAN_STRINGS.get(value.strip().lower())
        return None

    values = logs_df[col]
    if values.dtype == bool:
        return values
    converted = values.map(convert)
    invalid = values[converted.isna()]
    if not invalid.empty:
        raise ValueError(
            f"{col} must contain True/False values: {sorted(set(map(repr, invalid)))[:5]}"
        )
    return converted.astype(bool)

def select_evaluated(logs_df: pd.DataFrame) -> pd.DataFrame:
    """Return the logs of respondents included in the metrics.

    Respondents outside the target classes are flagged by is_evaluated. Logs
    without this column are returned unchanged.
    """
    if logs_df is None or "is_evaluated" not in logs_df.columns:
        return logs_df
    return logs_df[boolean_column(logs_df, "is_evaluated")]

def _pooled_complement_accuracy(num_correct: int, num_complemented: int) -> Optional[float]:
    """Return the accuracy over all imputed responses, or None without imputation."""
    return num_correct / num_complemented if num_complemented else None

def summarize_fold_totals(df_fold: pd.DataFrame) -> Dict[str, Any]:
    """Aggregate fold-level counts and computation times across folds.

    Parameters
    ----------
    df_fold : pd.DataFrame
        One row of simulation results per fold.

    Returns
    -------
    Dict[str, Any]
        Imputation accuracy pooled over all imputed responses, the mean selection
        preparation time per fold, the numbers of evaluated and excluded
        respondents, the numbers of loaded rows and rows removed for missing
        values, and the merged overall score classes, if recorded.
    """
    num_complemented = int(df_fold["num_complemented_total"].sum())
    num_correct = int(df_fold["num_complemented_correct"].sum())
    result: Dict[str, Any] = {
        "num_complemented_total": num_complemented,
        "num_complemented_correct": num_correct,
        "pooled_complement_accuracy": _pooled_complement_accuracy(
            num_correct, num_complemented
        ),
    }
    if "selection_preparation_time" in df_fold.columns:
        result["selection_preparation_time"] = float(
            df_fold["selection_preparation_time"].mean()
        )
    for col in ("num_test_evaluated", "num_test_excluded"):
        if col in df_fold.columns:
            result[col] = int(df_fold[col].sum())
    # Data-level counts, identical in every fold.
    for col in ("num_rows_loaded", "num_rows_removed_missing"):
        if col in df_fold.columns:
            result[col] = int(df_fold[col].iloc[0])
    for col in ("merged_classes", "class_counts_before_merge"):
        if col in df_fold.columns:
            result[col] = df_fold[col].iloc[0]
    return result

def summarize_prediction_metrics(
        logs_df: pd.DataFrame
) -> Dict[str, Any]:
    """
    Summarize prediction performance metrics from logs DataFrame.

    Only evaluated respondents are used (see select_evaluated). Macro F1 averages
    over the classes present in the true or predicted labels of the respondents
    it is computed on, so the classes of the confident subset can differ from
    those of all evaluated respondents.
    Parameters:
    -----------
        logs_df: pd.DataFrame
            Logs DataFrame containing simulation results
    Returns:
    -------
        metrics: Dict[str, Any]
            Dictionary of summarized prediction metrics
    Required columns:
        - actual_ra
        - predicted_ra
        - is_confident
    """

    logs_df = select_evaluated(logs_df)

    # empty guard
    if logs_df is None or logs_df.empty:
        return {
            "accuracy_all": None,
            "f1_macro_all": None,
            "accuracy_over_threshold": None,
            "f1_macro_over_threshold": None,
            "coverage_over_threshold": None,
        }

    validate_columns(logs_df, PRED_REQUIRED_COLS, "logs_df")

    y_true = logs_df["actual_ra"].astype(int)
    y_pred = logs_df["predicted_ra"].astype(int)

    accuracy_all = float(accuracy_score(y_true, y_pred))
    f1_macro_all = float(f1_score(y_true, y_pred, average="macro"))

    confident_df = logs_df[boolean_column(logs_df, "is_confident")]
    if not confident_df.empty:
        y_true_c = confident_df["actual_ra"].astype(int)
        y_pred_c = confident_df["predicted_ra"].astype(int)
        accuracy_over = float(accuracy_score(y_true_c, y_pred_c))
        f1_over = float(f1_score(y_true_c, y_pred_c, average="macro"))
        coverage = float(len(confident_df) / len(logs_df))
    else:
        accuracy_over = None
        f1_over = None
        coverage = 0.0  # defined even when no prediction is confident

    return {
        "accuracy_all": accuracy_all,
        "f1_macro_all": f1_macro_all,
        "accuracy_over_threshold": accuracy_over,
        "f1_macro_over_threshold": f1_over,
        "coverage_over_threshold": coverage,
    }


def summarize_log_stats(
    logs_df: pd.DataFrame,
    total_questions: int,
) -> Dict[str, Any]:
    """
    Summarize log/statistics metrics from logs DataFrame.

    Question counts, the reduction rate and imputation accuracy use evaluated
    respondents only. Computation times use every test respondent, since they
    measure the computation actually performed (see summarize_times).
    Parameters:
    -----------
        logs_df: pd.DataFrame
            Logs DataFrame containing simulation results
        total_questions: int
            Total number of questions in the assessment
    Returns:
    -------
        metrics: Dict[str, Any]
            Dictionary of summarized log/statistics metrics
    Required columns:
        - num_answered_questions
        - num_complemented_questions
        - complement_accuracy
        - response_time
    """

    # Computation times cover every test respondent, evaluated or not.
    times = summarize_times(logs_df)
    logs_df = select_evaluated(logs_df)

    # empty guard
    if logs_df is None or logs_df.empty:
        return {
            "total_questions": int(total_questions),
            "avg_answered_questions": None,
            "avg_complemented_questions": None,
            "reduction_rate": None,
            "num_complemented_total": 0,
            "num_complemented_correct": 0,
            "pooled_complement_accuracy": None,
            **times,
        }

    validate_columns(logs_df, LOG_STATS_REQUIRED_COLS, "logs_df")

    avg_answered = float(logs_df["num_answered_questions"].mean())
    avg_complemented = float(logs_df["num_complemented_questions"].mean())

    if total_questions <= 0:
        reduction_rate = None
    else:
        reduction_rate = float(1.0 - avg_answered / total_questions)

    valid_comp = logs_df[logs_df["num_complemented_questions"] > 0]
    # Imputation accuracy weights every imputed response equally. A mean of the
    # per-respondent accuracies would skip respondents without imputation.
    num_complemented = int(logs_df["num_complemented_questions"].sum())
    num_correct = int(round(
        (valid_comp["complement_accuracy"].astype(float)
         * valid_comp["num_complemented_questions"]).sum()
    ))

    return {
        "total_questions": int(total_questions),
        "avg_answered_questions": avg_answered,
        "avg_complemented_questions": avg_complemented,
        "reduction_rate": reduction_rate,
        "num_complemented_total": num_complemented,
        "num_complemented_correct": num_correct,
        "pooled_complement_accuracy": _pooled_complement_accuracy(
            num_correct, num_complemented
        ),
        **times,
    }


def summarize_times(logs_df: Optional[pd.DataFrame]) -> Dict[str, Optional[float]]:
    """Summarize computation times over every test respondent.

    Models are cached within a fold, so a model's fitting time is charged to the
    first respondent who needs it. Fitting is therefore reported as the total per
    fold, averaged over folds; the other times are means per respondent.

    Parameters
    ----------
    logs_df : Optional[pd.DataFrame]
        Respondent logs of one or more folds, including respondents excluded
        from the metrics.

    Returns
    -------
    Dict[str, Optional[float]]
        Response time statistics, mean selection and prediction times per
        respondent, and fit_time_per_fold if these columns are recorded.
    """
    result: Dict[str, Optional[float]] = {
        "avg_response_time": None,
        "max_response_time": None,
        "min_response_time": None,
    }
    if logs_df is None or logs_df.empty:
        return result
    rt = logs_df["response_time"].dropna()
    if not rt.empty:
        result.update(
            avg_response_time=float(rt.mean()),
            max_response_time=float(rt.max()),
            min_response_time=float(rt.min()),
        )
    for col in ("selection_time", "prediction_time"):
        if col in logs_df.columns:
            result[f"avg_{col}"] = float(logs_df[col].mean())
    if "fit_time" in logs_df.columns:
        per_fold = (
            logs_df.groupby("fold")["fit_time"].sum()
            if "fold" in logs_df.columns else pd.Series([logs_df["fit_time"].sum()])
        )
        result["fit_time_per_fold"] = float(per_fold.mean())
    return result

IG_COUNT_COLS = (
    "ig_scored_steps",
    "ig_candidate_scores",
    "ig_negative_scores",
    "ig_all_negative_steps",
    "ig_bypassed_steps",
)
IG_SUM_COLS = ("ig_score_sum", "ig_negative_score_sum")
IG_MIN_COLS = ("ig_min_score", "ig_negative_min_score")


def summarize_ig_diagnostics(logs_df: pd.DataFrame) -> Dict[str, Any]:
    """Aggregate per-respondent IG diagnostics in bits.

    Rates and means are pooled using their original counts, rather than
    averaging respondent-level rates. Only evaluated respondents are used, as
    for the other metrics. Non-IG logs return an empty dictionary.

    Parameters
    ----------
    logs_df : pd.DataFrame
        Per-respondent logs containing the fields from IGDiagnostics.as_dict().
        Rows must represent distinct diagnostic observations for one strategy
        and experimental condition.

    Returns
    -------
    Dict[str, Any]
        Pooled counts, sums, rates, means and minima. Undefined statistics
        are None. No IG fields are returned for empty or non-IG logs.

    Raises
    ------
    ValueError
        If IG fields are incomplete or contain invalid aggregate inputs.
    """
    logs_df = select_evaluated(logs_df)
    if logs_df is None or logs_df.empty:
        return {}

    required = (*IG_COUNT_COLS, *IG_SUM_COLS, *IG_MIN_COLS)
    if not any(col in logs_df.columns for col in required):
        return {}
    validate_columns(logs_df, required, "IG logs")

    counts = logs_df[list(IG_COUNT_COLS)].apply(pd.to_numeric, errors="raise")
    sums = logs_df[list(IG_SUM_COLS)].apply(pd.to_numeric, errors="raise")
    minima = logs_df[list(IG_MIN_COLS)].apply(pd.to_numeric, errors="raise")

    # Reject missing counts and sums rather than silently dropping rows.
    c = counts.to_numpy(dtype=float)
    if not np.isfinite(c).all() or (c < 0).any() or (c != np.floor(c)).any():
        raise ValueError("IG counts must be finite nonnegative integers.")
    if not np.isfinite(sums.to_numpy(dtype=float)).all():
        raise ValueError("IG score sums must be finite.")
    if np.isinf(minima.to_numpy(dtype=float)).any():
        raise ValueError("IG minima must be finite or missing.")

    scored = counts["ig_scored_steps"]
    candidates = counts["ig_candidate_scores"]
    negative = counts["ig_negative_scores"]
    all_negative = counts["ig_all_negative_steps"]
    if ((negative > candidates) | (all_negative > scored)
            | (candidates < 2 * scored)
            | ((scored == 0) & (candidates != 0))).any():
        raise ValueError("Inconsistent IG diagnostic counts.")
    for count, sum_col, min_col in (
        (candidates, "ig_score_sum", "ig_min_score"),
        (negative, "ig_negative_score_sum", "ig_negative_min_score"),
    ):
        if ((count == 0) & (sums[sum_col] != 0)).any():
            raise ValueError("IG score sum must be zero when its count is zero.")
        if ((count == 0) != minima[min_col].isna()).any():
            raise ValueError("IG minimum must be missing exactly when its count is zero.")
    if ((negative > 0) & ((sums["ig_negative_score_sum"] >= 0)
                        | (minima["ig_negative_min_score"] >= 0))).any():
        raise ValueError("Negative IG statistics must be strictly negative.")

    result = {col: int(counts[col].sum()) for col in IG_COUNT_COLS}
    result.update({col: float(sums[col].sum()) for col in IG_SUM_COLS})
    for col in IG_MIN_COLS:
        valid = minima[col].dropna()
        result[col] = float(valid.min()) if not valid.empty else None

    n = result["ig_candidate_scores"]
    n_negative = result["ig_negative_scores"]
    n_steps = result["ig_scored_steps"]
    result.update({
        "ig_negative_rate": n_negative / n if n else None,
        "ig_all_negative_step_rate": (
            result["ig_all_negative_steps"] / n_steps if n_steps else None
        ),
        "ig_mean_score": result["ig_score_sum"] / n if n else None,
        "ig_negative_mean_score": (
            result["ig_negative_score_sum"] / n_negative if n_negative else None
        ),
    })
    return result
