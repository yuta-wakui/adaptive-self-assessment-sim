"""Configuration loading and validation for adaptive self-assessment simulations.

Copyright (c) 2026 Yuta Wakui
Licensed under the MIT License.
"""

import os
from collections import Counter
from dataclasses import dataclass, field
from numbers import Integral, Real
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

from adaptive_self_assessment.components.predictor import SUPPORTED_MODEL_TYPES
from adaptive_self_assessment.components.selector import SelectionStrategy

# ----------------------------
# Config dataclasses
# ----------------------------

@dataclass(frozen=True)
class Thresholds:
    """Confidence thresholds for the adaptive process."""
    rc: float = 0.80
    ri: float = 0.70

@dataclass(frozen=True)
class CVConfig:
    """Configuration for cross-validation."""
    method: str = "kfold"  # "kfold" or "loo"
    folds: int = 5
    stratified: bool = True
    random_seed: int = 42

@dataclass(frozen=True)
class ModelConfig:
    """Configuration for predictive models."""
    type: str = "logistic_regression"
    params: Dict[str, Any] = field(default_factory=dict)

# dataclass for common data configuration
@dataclass(frozen=True)
class CommonDataConfig:
    """Common data configuration settings."""
    skill_name: str = "unknown_skill"
    id_col: str = "ID"
    ignore_items: List[str] = field(default_factory=list)
    min_class_ratio: Optional[float] = None

@dataclass(frozen=True)
class SSADataConfig:
    """Data configuration settings specific to SSA."""
    input_path: str = ""
    overall_col: str = ""
    item_cols: List[str] = field(default_factory=list)

@dataclass(frozen=True)
class DSADataConfig:
    """Data configuration settings specific to DSA."""
    input_path: str = ""
    past_overall_col: str = ""
    past_item_cols: List[str] = field(default_factory=list)
    current_overall_col: str = ""
    current_item_cols: List[str] = field(default_factory=list)

@dataclass(frozen=True)
class SelectionConfig:
    """Configuration for question selection.

    Attributes
    ----------
    strategy : SelectionStrategy
        Question selection strategy used in the simulation.
    information_gain : Dict[str, Any]
        IG-specific settings, including masks_per_row and model_params.
    """
    strategy: SelectionStrategy = SelectionStrategy.RANDOM
    information_gain: Dict[str, Any] = field(default_factory=dict)

@dataclass(frozen=True)
class AppConfig:
    """ Overall application configuration."""
    thresholds: Thresholds = field(default_factory=Thresholds)
    cv: CVConfig = field(default_factory=CVConfig)
    item_model: ModelConfig = field(default_factory=ModelConfig)
    overall_model: ModelConfig = field(default_factory=ModelConfig)
    common_data: CommonDataConfig = field(default_factory=CommonDataConfig)
    ssa_data: SSADataConfig = field(default_factory=SSADataConfig)
    dsa_data: DSADataConfig = field(default_factory=DSADataConfig)
    selector: SelectionConfig = field(default_factory=SelectionConfig)

# ----------------------------
# Config validation
# ----------------------------

# Allowed keys per configuration section ("" is the root). Free-form mappings
# (model params and grids, IG settings) are validated where they are consumed.
CONFIG_KEYS: Dict[str, Tuple[str, ...]] = {
    "": (
        "mode", "data", "model", "thresholds", "cv",
        "question_selection", "logging", "results",
    ),
    "data": ("common", "ssa", "dsa"),
    "data.common": ("skill_name", "id_col", "ignore_items", "min_class_ratio"),
    "data.ssa": ("input_path", "overall_col", "item_cols"),
    "data.dsa": (
        "input_path", "past_overall_col", "past_item_cols",
        "current_overall_col", "current_item_cols",
    ),
    "model": ("item_model", "overall_model"),
    "model.item_model": ("type", "params", "param_grid"),
    "model.overall_model": ("type", "params", "param_grid"),
    "model.item_model.param_grid": SUPPORTED_MODEL_TYPES,
    "model.overall_model.param_grid": SUPPORTED_MODEL_TYPES,
    "thresholds": ("RC", "RI", "rc_grid", "ri_grid"),
    "cv": ("method", "folds", "stratified", "random_seed"),
    "question_selection": ("strategy", "information_gain"),
    "logging": ("save_logs", "log_dir", "timestamped"),
    "results": (
        "save_csv", "output_dir", "timestamped",
        "filename_suffix", "save_fold_results",
    ),
}

def validate_config_keys(cfg: Dict[str, Any]) -> None:
    """Reject unknown keys and non-mapping sections.

    Misspelled keys would otherwise be ignored and replaced by defaults,
    silently changing the experimental conditions. Omitted or empty
    sections remain valid.

    Parameters
    ----------
    cfg : Dict[str, Any]
        Application configuration loaded from YAML.

    Raises
    ------
    ValueError
        If a section is not a mapping or contains unknown keys.
    """
    for section, allowed in CONFIG_KEYS.items():
        node: Any = cfg
        for key in section.split(".") if section else ():
            node = node.get(key)
            if node is None:
                break
        if node is None:
            continue
        name = section or "configuration"
        if not isinstance(node, dict):
            raise ValueError(f"{name} must be a mapping.")
        unknown = sorted(set(node) - set(allowed), key=str)
        if unknown:
            raise ValueError(
                f"Unknown keys in {name}: {unknown}. Allowed keys: {list(allowed)}."
            )

def _require_integer(value: Any, name: str) -> int:
    """Return an integer setting, rejecting booleans and fractional values."""
    if not isinstance(value, Integral) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer: {value!r}")
    return int(value)

def _require_number(value: Any, name: str) -> float:
    """Return a numeric setting, rejecting booleans and strings."""
    if not isinstance(value, Real) or isinstance(value, bool):
        raise ValueError(f"{name} must be a number: {value!r}")
    return float(value)

def _load_column_list(section: Dict[str, Any], key: str, name: str) -> List[str]:
    """Return a list of column names, rejecting scalar values."""
    values = section.get(key) or []
    if not isinstance(values, list):
        raise ValueError(f"{name}.{key} must be a list.")
    return [str(x) for x in values]

def _load_min_class_ratio(common: Dict[str, Any]) -> Optional[float]:
    """Return the minimum class proportion, or None if it is not configured."""
    value = common.get("min_class_ratio")
    if value is None:
        return None
    ratio = _require_number(value, "data.common.min_class_ratio")
    if not 0.0 < ratio < 1.0:
        raise ValueError(f"data.common.min_class_ratio must be in (0, 1): {ratio}")
    return ratio

def validate_distinct_columns(section: str, columns: Sequence[str]) -> None:
    """Require each column to have a single role within an assessment mode.

    This rejects duplicated items and prevents the ground-truth overall score
    from being used as an item feature.

    Parameters
    ----------
    section : str
        Configuration section name used in the error message.
    columns : Sequence[str]
        Identifier, overall score and item columns.

    Raises
    ------
    ValueError
        If any column appears more than once.
    """
    duplicates = sorted(c for c, n in Counter(columns).items() if n > 1)
    if duplicates:
        raise ValueError(
            f"{section} columns must be distinct (id, overall and items): {duplicates}"
        )

def validate_thresholds(t: Thresholds) -> None:
    if not (0.0 <= t.rc <= 1.0 and 0.0 <= t.ri <= 1.0):
        raise ValueError(f"thresholds must be in [0, 1]: rc={t.rc}, ri={t.ri}")

def validate_cv_config(cv: CVConfig) -> None:
    if cv.method not in ("kfold", "loo"):
        raise ValueError(f"cv.method must be 'kfold' or 'loo': {cv.method}")
    if cv.method == "kfold" and cv.folds <= 1:
        raise ValueError(f"cv.folds must be >= 2: {cv.folds}")
    if cv.random_seed < 0:
        raise ValueError(f"cv.random_seed must be nonnegative: {cv.random_seed}")

def validate_ssa_config(ssa: SSADataConfig) -> None:
    if not ssa.overall_col:
        raise ValueError("data.ssa.overall_col must be provided.")
    if not ssa.item_cols:
        raise ValueError("data.ssa.item_cols must be a non-empty list.")

def validate_dsa_config(dsa: DSADataConfig) -> None:
    if not dsa.past_overall_col:
        raise ValueError("data.dsa.past_overall_col must be provided.")
    if not dsa.past_item_cols:
        raise ValueError("data.dsa.past_item_cols must be a non-empty list.")
    if not dsa.current_overall_col:
        raise ValueError("data.dsa.current_overall_col must be provided.")
    if not dsa.current_item_cols:
        raise ValueError("data.dsa.current_item_cols must be a non-empty list.")

# ----------------------------
# Loaders
# ----------------------------

def load_thresholds(cfg: Dict[str, Any]) -> Thresholds:
    t = cfg.get("thresholds", {}) or {}
    out = Thresholds(
        rc=_require_number(t.get("RC", 0.80), "thresholds.RC"),
        ri=_require_number(t.get("RI", 0.70), "thresholds.RI"),
    )
    validate_thresholds(out)
    return out

def load_cv_config(cfg: Dict[str, Any]) -> CVConfig:
    cv = cfg.get("cv", {}) or {}
    method = str(cv.get("method", "kfold")).strip().lower()
    strat = cv.get("stratified", True)
    if not isinstance(strat, bool):
        raise ValueError("cv.stratified must be a boolean.")
    out = CVConfig(
        method=method,
        folds=_require_integer(cv.get("folds", 5), "cv.folds"),
        stratified=strat,
        random_seed=_require_integer(cv.get("random_seed", 42), "cv.random_seed"),
    )
    validate_cv_config(out)
    return out

def load_model_config(cfg: Dict[str, Any], kind: str) -> ModelConfig:
    """
    kind: "item_model" or "overall_model"
    expects: cfg["model"][kind] = {"type": "...", "params": {...}}
    """
    if kind not in {"item_model", "overall_model"}:
        raise ValueError(f"kind must be 'item_model' or 'overall_model': {kind}")

    model = cfg.get("model", {}) or {}
    sub = model.get(kind, {}) or {}
    model_type = str(sub.get("type", "logistic_regression"))
    if model_type not in SUPPORTED_MODEL_TYPES:
        raise ValueError(
            f"model.{kind}.type must be one of {list(SUPPORTED_MODEL_TYPES)}: {model_type}"
        )
    params = sub.get("params", {}) or {}
    if not isinstance(params, dict):
        raise ValueError(f"model.{kind}.params must be a dict.")
    return ModelConfig(type=model_type, params=params)

def load_common_data_config(cfg: Dict[str, Any]) -> CommonDataConfig:
    common = (cfg.get("data", {}) or {}).get("common", {}) or {}
    ignore = common.get("ignore_items", []) or []
    if not isinstance(ignore, list):
        raise ValueError("data.common.ignore_items must be a list.")
    return CommonDataConfig(
        skill_name=str(common.get("skill_name", "unknown_skill")),
        id_col=str(common.get("id_col", "ID")),
        ignore_items=[str(x) for x in ignore],
        min_class_ratio=_load_min_class_ratio(common),
    )

def load_ssa_data_config(cfg: Dict[str, Any]) -> SSADataConfig:
    ssa = (cfg.get("data", {}) or {}).get("ssa", {}) or {}
    out = SSADataConfig(
        input_path=str(ssa.get("input_path", "")),
        overall_col=str(ssa.get("overall_col", "")),
        item_cols=_load_column_list(ssa, "item_cols", "data.ssa"),
    )
    validate_ssa_config(out)
    return out

def load_dsa_data_config(cfg: Dict[str, Any]) -> DSADataConfig:
    dsa = (cfg.get("data", {}) or {}).get("dsa", {}) or {}
    out = DSADataConfig(
        input_path=str(dsa.get("input_path", "")),
        past_overall_col=str(dsa.get("past_overall_col", "")),
        past_item_cols=_load_column_list(dsa, "past_item_cols", "data.dsa"),
        current_overall_col=str(dsa.get("current_overall_col", "")),
        current_item_cols=_load_column_list(dsa, "current_item_cols", "data.dsa"),
    )
    validate_dsa_config(out)
    return out

def load_selector_config(cfg: Dict[str, Any]) -> SelectionConfig:
    """Load question selection and validate IG-specific settings.

    Parameters
    ----------
    cfg : Dict[str, Any]
        Application configuration loaded from YAML.

    Returns
    -------
    SelectionConfig
        Selected strategy and optional IG model settings.

    Raises
    ------
    ValueError
        If the strategy or IG settings are invalid.
    """
    selector = cfg.get("question_selection")
    if selector is None:
        selector = {}
    if not isinstance(selector, dict):
        raise ValueError("question_selection must be a dict.")

    raw = selector.get("strategy", SelectionStrategy.RANDOM.value)
    ig = selector.get("information_gain")
    if ig is None:
        ig = {}
    if not isinstance(ig, dict):
        raise ValueError("question_selection.information_gain must be a dict.")

    unknown = set(ig) - {"masks_per_row", "model_params"}
    if unknown:
        raise ValueError(
            f"Unknown information_gain settings: {sorted(unknown, key=str)}."
        )

    settings = dict(ig)
    if "masks_per_row" in settings:
        masks = settings["masks_per_row"]
        if not isinstance(masks, Integral) or isinstance(masks, bool) or masks < 1:
            raise ValueError("information_gain.masks_per_row must be a positive integer.")
        settings["masks_per_row"] = int(masks)

    params = settings.get("model_params")
    if params is not None:
        if not isinstance(params, dict):
            raise ValueError("information_gain.model_params must be a dict.")
        if "random_state" in params:
            raise ValueError("IG random_state is derived from the CV seed and fold.")
        if params.get("class_weight") is not None:
            raise ValueError("Class weighting is not supported for IG probability models.")
        settings["model_params"] = dict(params)

    if isinstance(raw, SelectionStrategy):
        strategy = raw
    else:
        name = str(raw).strip()
        try:
            strategy = SelectionStrategy(name.lower())
        except ValueError:
            try:
                strategy = SelectionStrategy[name.upper()]
            except KeyError:
                raise ValueError(f"Unknown question selection strategy: {raw}") from None

    return SelectionConfig(strategy=strategy, information_gain=settings)


def load_app_config(cfg: Dict[str, Any]) -> AppConfig:
    """Load and validate the complete application configuration.

    Parameters
    ----------
    cfg : Dict[str, Any]
        Application configuration loaded from YAML.

    Returns
    -------
    AppConfig
        Validated settings.

    Raises
    ------
    ValueError
        If the configuration contains unknown keys or invalid values.
    """
    validate_config_keys(cfg)
    app = AppConfig(
        thresholds=load_thresholds(cfg),
        cv=load_cv_config(cfg),
        item_model=load_model_config(cfg, "item_model"),
        overall_model=load_model_config(cfg, "overall_model"),
        common_data=load_common_data_config(cfg),
        ssa_data=load_ssa_data_config(cfg),
        dsa_data=load_dsa_data_config(cfg),
        selector=load_selector_config(cfg),
    )
    id_col, ssa, dsa = app.common_data.id_col, app.ssa_data, app.dsa_data
    validate_distinct_columns("data.ssa", [id_col, ssa.overall_col, *ssa.item_cols])
    validate_distinct_columns("data.dsa", [
        id_col, dsa.past_overall_col, *dsa.past_item_cols,
        dsa.current_overall_col, *dsa.current_item_cols,
    ])
    return app

# ----------------------------
# Run configuration helpers
# ----------------------------

MODES = ("ssa", "dsa")

def override_mode(cfg: Dict[str, Any], mode: Optional[str]) -> Dict[str, Any]:
    """Return the configuration with the execution mode replaced.

    Parameters
    ----------
    cfg : Dict[str, Any]
        Application configuration. It is not modified.
    mode : Optional[str]
        "ssa" or "dsa", or None to keep the configured mode.

    Returns
    -------
    Dict[str, Any]
        Configuration used for the run.

    Raises
    ------
    ValueError
        If the mode is not supported.
    """
    if mode is None:
        return cfg
    if mode not in MODES:
        raise ValueError(f"Unsupported mode: {mode} (expected one of {MODES})")
    return {**cfg, "mode": mode}

def save_run_config(cfg: Dict[str, Any], directory: str, filename: str) -> str:
    """Save the configuration actually used for a run as YAML.

    Parameters
    ----------
    cfg : Dict[str, Any]
        Configuration after applying command-line overrides.
    directory : str
        Output directory, created if necessary.
    filename : str
        Output file name.

    Returns
    -------
    str
        Path to the saved file, which can be passed back to the scripts.
    """
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, filename)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    print(f"Saved run config to: {path}")
    return path
