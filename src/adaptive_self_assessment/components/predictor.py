"""Item and overall assessment prediction for SSA and DSA.

Copyright (c) 2026 Yuta Wakui
Licensed under the MIT License.
"""

import logging
import time
from typing import Any, Dict, Hashable, List, Optional, Tuple

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from adaptive_self_assessment.components.model_store import CacheKey, ModelStore
from adaptive_self_assessment.components.sklearn_compat import logistic_regression_kwargs

logger = logging.getLogger(__name__)

FrozenParams = Tuple[Tuple[str, Hashable], ...]

SUPPORTED_MODEL_TYPES = ("logistic_regression", "random_forest")


def _freeze_params(params: Dict[str, Any]) -> FrozenParams:
    """
    Convert model parameters to a hashable tuple.
    Parameters:
    ----------
        params: Dict[str, Any]
            model parameters dictionary
    Returns:
    -------
        FrozenParams
            hashable tuple-form parameters
    """
    def freeze(v: Any) -> Hashable:
        if isinstance(v, dict):
            return _freeze_params(v)
        elif isinstance(v, (list, tuple)):
            return tuple(freeze(i) for i in v)
        else:
            return v if isinstance(v, (str, int, float, bool, type(None))) else str(v)

    return tuple(sorted((k, freeze(params[k])) for k in params))


def _get_model_config(cfg: Dict[str, Any], kind: str) -> Tuple[str, Dict[str, Any]]:
    """
    Read model settings from the configuration dictionary.
    Parameters:
    ----------
        cfg: Dict[str, Any]
            configuration dictionary
        kind: str
            model kind ("item_model" or "overall_model")
    Returns:
    -------
        model_type: str
            model type (e.g., "logistic_regression")
        params: Dict[str, Any]
            model parameter settings
    """
    if kind not in ["item_model", "overall_model"]:
        raise ValueError(f"Unsupported model kind: {kind}")

    model_cfg = cfg.get("model") or {}  # an empty "model:" key loads as None
    sub_cfg = model_cfg.get(kind, {}) or {}

    model_type = str(sub_cfg.get("type", "logistic_regression")) # if not specified, default to logistic_regression
    params = sub_cfg.get("params", {}) or {}

    if not isinstance(params, dict):
        raise ValueError(f"model.{kind}.params must be a dictionary.")

    return model_type, params


def estimator_params(model_name: str, params: Dict[str, Any], random_state: int = 42) -> Dict[str, Any]:
    """
    Return the parameters passed to the estimator of a model.

    The fixed settings of this module (max_iter or n_estimators and random_state)
    are overridden by the configured parameters. Defaults inside scikit-learn are
    not included.
    Parameters:
    ----------
        model_name: str
            model type (e.g., "logistic_regression")
        params: Dict[str, Any]
            model parameter settings
        random_state: int
            random seed
    Returns:
    -------
        estimator_params: Dict[str, Any]
            parameters passed to the estimator constructor
    """
    if model_name == "logistic_regression":
        base_params = {"max_iter": 5000, "random_state": random_state}
    elif model_name == "random_forest":
        base_params = {"n_estimators": 100, "random_state": random_state}
    else:
        raise ValueError(f"Unsupported model_name: {model_name}")
    base_params.update(params) # override parameters
    return base_params


def _build_model(model_name: str, params: Dict[str, Any], random_state: int = 42) -> BaseEstimator:
    """
    Build an estimator pipeline from the model name and parameters.
    Parameters:
    ----------
        model_name: str
            model type (e.g., "logistic_regression")
        params: Dict[str, Any]
            model parameter settings
        random_state: int
            random seed
    Returns:
    -------
        model: BaseEstimator
            constructed model pipeline
    """
    clf_params = estimator_params(model_name, params, random_state)
    if model_name == "logistic_regression":
        clf = LogisticRegression(**logistic_regression_kwargs(clf_params))
        return Pipeline([("scaler", StandardScaler()), ("clf", clf)])
    clf = RandomForestClassifier(**clf_params)
    return Pipeline([("clf", clf)])


def _predict_with_model(
        model: BaseEstimator,
        x_cols: List[str],
        x_values: List[Any]
) -> Tuple[int, float]:
    """
    Predict a class label and its maximum estimated probability.
    Parameters:
    ----------
        model: BaseEstimator
            model used for prediction
        x_cols: List[str]
            feature column names to use
        x_values: List[Any]
            feature data for prediction
    Returns:
    -------
        pred: int
            predicted class label
        confidence: float
            prediction confidence
    Raises:
    -------
        ValueError
            If the model does not support predict_proba()
    """
    x_pred = pd.DataFrame([x_values], columns=x_cols)

    # check if model supports predict_proba
    if not hasattr(model, "predict_proba"):
        raise ValueError("Model does not support predict_proba().")

    proba = model.predict_proba(x_pred)[0]
    pred_idx = int(np.argmax(proba))

    classes = None

    named_steps = getattr(model, "named_steps", None)
    if isinstance(named_steps, dict) and "clf" in named_steps and hasattr(named_steps["clf"], "classes_"):
        classes = named_steps["clf"].classes_
    elif hasattr(model, "classes_"):
        classes = model.classes_

    if classes is None:
        raise ValueError("Cannot retrieve class labels from the model.")

    return int(classes[pred_idx]), float(proba[pred_idx])


def _validate_columns_exist(df: pd.DataFrame, cols: List[str], where: str) -> None:
    """
    Check that required columns exist in the DataFrame.
    """
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Required columns missing in {where}: {missing}")


def _cache_key(*parts: Any) -> Tuple[Hashable, ...]:
    """
    Create a hashable cache key from the given parts.
    """
    def normalize(v):
        if isinstance(v, (list, tuple)):
            return tuple(normalize(x) for x in v)
        elif isinstance(v, dict):
            return tuple(sorted((k, normalize(val)) for k, val in v.items()))
        else:
            return v

    return tuple(normalize(p) for p in parts)


def _constant_target_value(target: pd.Series, model_type: str) -> Optional[int]:
    """
    Return the only observed training label if it prevents model fitting.

    Logistic regression requires at least two classes. Callers assign such items
    zero confidence, so they are asked rather than imputed (unless RC is zero).
    Other model types handle a single class themselves.

    Parameters
    ----------
    target : pd.Series
        Training labels of the item to predict.
    model_type : str
        Item model type (e.g., "logistic_regression").

    Returns
    -------
    Optional[int]
        The constant label, or None if a model can be fitted.
    """
    if model_type != "logistic_regression" or target.nunique(dropna=False) != 1:
        return None
    if target.isna().any():
        return None  # all labels missing: let fitting report the invalid data
    return int(target.iloc[0])


def _get_or_fit_model(
    key: CacheKey,
    df_train: pd.DataFrame,
    x_cols: List[str],
    target_col: str,
    model_type: str,
    model_params: Dict[str, Any],
    random_state: int,
    store: Optional[ModelStore],
) -> BaseEstimator:
    """
    Retrieve a cached estimator or fit and store a new one.

    Parameters
    ----------
    key : CacheKey
        Cache key used to identify the trained model.
    df_train : pd.DataFrame
        Training data used to fit the model.
    x_cols : List[str]
        Feature column names used for model training.
    target_col : str
        Target column name used for model training.
    model_type : str
        Model type (e.g., "logistic_regression").
    model_params : Dict[str, Any]
        Model hyperparameter settings.
    random_state : int
        Random seed for model training.
    store : Optional[ModelStore]
        Model store used for caching. If None, the model is
        trained without caching.

    Returns
    -------
    BaseEstimator
        Cached or newly trained estimator.
    """
    model = store.get(key) if store is not None else None

    if model is None:
        X_train = df_train[x_cols]
        y_train = df_train[target_col]

        model = _build_model(
            model_name=model_type,
            params=model_params,
            random_state=random_state,
        )
        start_time = time.perf_counter()
        model.fit(X_train, y_train)

        if store is not None:
            store.fit_time += time.perf_counter() - start_time
            store.set(key, model)

    return model


def predict_overall_ssa(
        Ca: Dict[str, int],
        df_train: pd.DataFrame,
        cfg: Dict[str, Any],
        fold: int,
        store: Optional[ModelStore] = None,
        random_state: int = 42,
) -> Tuple[int, float]:
    """
    Predict the overall score for SSA using answered/complemented items Ca.
    Parameters:
    ----------
        Ca: Dict[str, int]
            answered or complemented items
        df_train: pd.DataFrame
            training data used for prediction
        cfg: Dict[str, Any]
            configuration dictionary
        fold: int
            cross-validation fold number
        store: Optional[ModelStore]
            model store (for caching)
        random_state: int
            random seed
    Returns:
    -------
        pred: int
            predicted overall score
        confidence: float
            prediction confidence
    """
    # if config is None
    if cfg is None:
        raise ValueError("config must be provided.")

    # get column names
    data_cfg = cfg.get("data", {})
    ssa_cfg = data_cfg.get("ssa", {})
    item_cols: List[str] = ssa_cfg.get("item_cols", [])
    overall_col: Optional[str] = ssa_cfg.get("overall_col")

    if overall_col is None or not item_cols:
        raise ValueError("overall_col and item_cols must be specified in config for SSA.")

    _validate_columns_exist(df_train, item_cols + [overall_col], "training data (SSA overall)")

    missing_ca = [c for c in item_cols if c not in Ca]
    if missing_ca:
        raise ValueError(f"Missing features in Ca: {missing_ca}")

    # get model configuration from config
    model_type, model_params = _get_model_config(cfg=cfg, kind="overall_model")
    frozen_params = _freeze_params(model_params)

    # get model from model store
    key = _cache_key(
        "ssa",
        "overall",
        int(fold),
        int(random_state),
        tuple(item_cols),
        str(model_type),
        frozen_params
    )

    model = _get_or_fit_model(
        key=key,
        df_train=df_train,
        x_cols=item_cols,
        target_col=overall_col,
        model_type=model_type,
        model_params=model_params,
        random_state=random_state,
        store=store,
    )

    # predict overall score
    x_values = [Ca[c] for c in item_cols]
    pred, confidence = _predict_with_model(model, item_cols, x_values)
    logger.debug(
        f"[SSA][OVERALL] fold={fold} pred={pred} conf={confidence:.4f} "
        f"x_cols={item_cols} x_values={x_values}"
    )

    return pred, confidence


def predict_overall_dsa(
        Pra: int,
        Pca: Dict[str, int],
        Ca: Dict[str, int],
        df_train: pd.DataFrame,
        cfg: Dict[str, Any],
        fold: int,
        store: Optional[ModelStore] = None,
        random_state: int = 42,
) -> Tuple[int, float]:
    """
    Predict the overall score for DSA using past overall Pra, past checklist Pca, and answered/complemented items Ca.
    Parameters:
    ----------
        Pra: int
            past overall score
        Pca: Dict[str, int]
            past checklist results
        Ca: Dict[str, int]
            answered or complemented items
        df_train: pd.DataFrame
            training data used for prediction
        cfg: Dict[str, Any]
            configuration dictionary
        fold: int
            cross-validation fold number
        store: Optional[ModelStore]
            model store (for caching)
        random_state: int
            random seed
    Returns:
    -------
        pred: int
            predicted overall score
        confidence: float
            prediction confidence
    """
    # if config is None
    if cfg is None:
        raise ValueError("config must be provided.")

    # get column names
    dsa_cfg = cfg.get("data", {}).get("dsa", {})
    pra_col: Optional[str] = dsa_cfg.get("past_overall_col")
    pca_cols: List[str] = dsa_cfg.get("past_item_cols", [])
    ca_cols: List[str] = dsa_cfg.get("current_item_cols", [])
    ra_col: Optional[str] = dsa_cfg.get("current_overall_col")

    if pra_col is None or not pca_cols or not ca_cols or ra_col is None:
        raise ValueError("pra_col, pca_cols, ca_cols and ra_col must be specified in config for DSA.")

    X_cols = [pra_col] + pca_cols + ca_cols
    _validate_columns_exist(df_train, X_cols + [ra_col], "training data (DSA overall)")

    missing_pca = [c for c in pca_cols if c not in Pca]
    missing_ca = [c for c in ca_cols if c not in Ca]
    if missing_pca or missing_ca:
        raise ValueError(f"Missing features in Pca/Ca: {missing_pca + missing_ca}")

    # get model configuration from config
    model_type, model_params = _get_model_config(cfg=cfg, kind="overall_model")
    frozen_params = _freeze_params(model_params)

    key = _cache_key(
        "dsa",
        "overall",
        int(fold),
        int(random_state),
        tuple(X_cols),
        str(model_type),
        frozen_params
    )

    model = _get_or_fit_model(
        key=key,
        df_train=df_train,
        x_cols=X_cols,
        target_col=ra_col,
        model_type=model_type,
        model_params=model_params,
        random_state=random_state,
        store=store,
    )

    # predict overall score
    x_values: List[int] = []
    for c in X_cols:
        if c == pra_col:
            x_values.append(Pra)
        elif c in pca_cols:
            x_values.append(Pca[c])
        else:
            x_values.append(Ca[c])

    pred, confidence = _predict_with_model(model, X_cols, x_values)
    logger.debug(
        f"[DSA][OVERALL] fold={fold} pred={pred} conf={confidence:.4f} "
        f"x_cols={X_cols} x_values={x_values}"
    )

    return pred, confidence


def predict_item_ssa(
        Ca: Dict[str, int],
        C: List[str],
        df_train: pd.DataFrame,
        cfg: Dict[str, Any],
        fold: int,
        store: Optional[ModelStore] = None,
        random_state: int = 42
    ) -> Tuple[Dict[str, int], Dict[str, float]]:
    """
    Predict unanswered items C one by one using answered/complemented items Ca.
    Parameters:
    ----------
        Ca: Dict[str, int]
            answered or complemented items
        C: List[str]
            remaining questions
        df_train: pd.DataFrame
            training data used for prediction
        cfg: Dict[str, Any]
            configuration dictionary
        fold: int
            cross-validation fold number
        store: Optional[ModelStore]
            model store (for caching)
        random_state: int
            random seed
    Returns:
    -------
        preds: Dict[str, int]
            predicted question answers
        confidences: Dict[str, float]
            confidence of each prediction
    """
    if not C:
        return {}, {}

    preds: Dict[str, int] = {}
    confidences: Dict[str, float] = {}

    # if config is None
    if cfg is None:
        raise ValueError("config must be provided.")

    # get model configuration from config
    model_type, model_params = _get_model_config(cfg=cfg, kind="item_model")
    frozen_params = _freeze_params(model_params)

    # only use columns that exist in Ca and df_train
    ssa_cfg = cfg.get("data", {}).get("ssa", {})
    item_cols: List[str] = ssa_cfg.get("item_cols", [])
    ca_cols_exist = [c for c in item_cols if c in Ca and c in df_train.columns]

    # predict each item
    for item in C:
        if item not in df_train.columns:
            raise ValueError(f"Target column '{item}' not found in training data.")

        constant = _constant_target_value(df_train[item], model_type)
        if constant is not None:
            logger.debug("Constant training target: item=%s value=%d", item, constant)
            preds[item] = constant
            confidences[item] = 0.0
            continue

        # columns used as features for training
        x_cols: List[str] = [c for c in ca_cols_exist if c != item]
        if not x_cols:
            raise ValueError("No usable features for prediction (x_cols is empty).")

        missing = [c for c in x_cols if c not in Ca]
        if missing:
            raise ValueError(f"Missing features in Ca: {missing}")

        key = _cache_key(
            "ssa",
            "item",
            int(fold),
            int(random_state),
            str(item),
            tuple(x_cols),
            model_type,
            frozen_params
        )

        model = _get_or_fit_model(
            key=key,
            df_train=df_train,
            x_cols=x_cols,
            target_col=item,
            model_type=model_type,
            model_params=model_params,
            random_state=random_state,
            store=store,
        )

        # predict the question item
        x_values = [Ca[c] for c in x_cols]
        pred, confidence = _predict_with_model(model, x_cols, x_values)
        preds[item] = pred
        confidences[item] = confidence

        logger.debug(
            f"[SSA][ITEM] fold={fold} item={item} "
            f"pred={pred} conf={confidence:.4f} "
            f"x_cols={x_cols} x_values={x_values}"
        )

    return preds, confidences


def predict_item_dsa(
        Pra: int,
        Pca: Dict[str, int],
        Ca: Dict[str, int],
        C: List[str],
        df_train: pd.DataFrame,
        cfg: Dict[str, Any],
        fold: int,
        store: Optional[ModelStore] = None,
        random_state: int = 42
    ) -> Tuple[Dict[str, int], Dict[str, float]]:
    """
    Predict unanswered items C one by one using past overall Pra, past checklist Pca, and answered/complemented items Ca.
    Parameters:
    ----------
        Pra: int
            past overall rating value
        Pca: Dict[str, int]
            past checklist results
        Ca: Dict[str, int]
            answered or complemented items
        C: List[str]
            remaining question items
        df_train: pd.DataFrame
            training data used for prediction
        cfg: Dict[str, Any]
            configuration dictionary
        fold: int
            cross-validation fold number
        store: Optional[ModelStore]
            model store (for caching)
        random_state: int
            random seed
    Returns:
    -------
        preds: Dict[str, int]
            predicted question answers
        confidences: Dict[str, float]
            confidence of each prediction
    """
    if not C:
        return {}, {}

    preds: Dict[str, int] = {}
    confidences: Dict[str, float] = {}

    # if cfg is None
    if cfg is None:
        raise ValueError("config must be provided.")

    # get past overall rating and past checklist column names
    dsa_cfg = cfg.get("data", {}).get("dsa", {})
    pra_col: Optional[str] = dsa_cfg.get("past_overall_col")
    pca_cols: List[str] = dsa_cfg.get("past_item_cols", [])

    if not pra_col or not pca_cols:
        raise ValueError("pra_col and pca_cols must be specified in config for DSA.")

    _validate_columns_exist(df_train, [pra_col] + pca_cols, "training data (DSA items)")

    missing_pca = [c for c in pca_cols if c not in Pca]
    if missing_pca:
        raise ValueError(f"Missing features in Pca: {missing_pca}")

    # get model configuration from config
    model_type, model_params = _get_model_config(cfg=cfg, kind="item_model")
    frozen_params = _freeze_params(model_params)

    # use only keys in Ca that exist as columns in Ca and df_train
    item_cols: List[str] = dsa_cfg.get("current_item_cols", [])
    if not item_cols:
        raise ValueError("data.dsa.current_item_cols must be specified in config.")
    ca_cols_exist = [c for c in item_cols if c in Ca and c in df_train.columns]

    # predict each item
    for item in C:
        if item not in df_train.columns:
            raise ValueError(f"Target column '{item}' not found in training data.")

        constant = _constant_target_value(df_train[item], model_type)
        if constant is not None:
            logger.debug("Constant training target: item=%s value=%d", item, constant)
            preds[item] = constant
            confidences[item] = 0.0
            continue

        # features used for training
        x_cols: List[str] = [pra_col] + pca_cols + [c for c in ca_cols_exist if c != item]

        missing: List[str] = []

        # columns needed in Ca
        ca_needed = [c for c in x_cols if c != pra_col and c not in pca_cols]
        missing += [c for c in ca_needed if c not in Ca]

        if missing:
            raise ValueError(f"Missing features in Pca/Ca: {missing}")

        key = _cache_key(
            "dsa",
            "item",
            int(fold),
            int(random_state),
            str(item),
            tuple(x_cols),
            str(model_type),
            frozen_params
        )

        model = _get_or_fit_model(
            key=key,
            df_train=df_train,
            x_cols=x_cols,
            target_col=item,
            model_type=model_type,
            model_params=model_params,
            random_state=random_state,
            store=store,
        )

        # predict the question item
        x_values: List[int] = []
        for c in x_cols:
            if c == pra_col:
                x_values.append(Pra)
            elif c in pca_cols:
                x_values.append(Pca[c])
            else:
                x_values.append(Ca[c])

        pred, confidence = _predict_with_model(model, x_cols, x_values)
        preds[item] = pred
        confidences[item] = confidence

        logger.debug(
            f"[DSA][ITEM] fold={fold} item={item} "
            f"pred={pred} conf={confidence:.4f} "
            f"x_cols={x_cols} x_values={x_values}"
        )

    return preds, confidences