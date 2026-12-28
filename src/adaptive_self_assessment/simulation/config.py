"""Configuration loading and validation for adaptive self-assessment simulations.

Copyright (c) 2026 Yuta Wakui
Licensed under the MIT License.
"""

from collections import Counter
from dataclasses import dataclass, field
from numbers import Integral, Real
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    merge_min_count: Optional[int] = None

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
    "data.common": (
        "skill_name", "id_col", "ignore_items", "min_class_ratio", "merge_rare_classes",
    ),
    "data.common.merge_rare_classes": ("min_count",),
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

def _optional(section: Dict[str, Any], key: str, default: Any, kind: type, name: str) -> Any:
    """Return a setting, or its default only if it is omitted or null.

    Other values of the wrong type, such as False, 0 or "" for a mapping, are
    rejected instead of being replaced by the default.
    """
    value = section.get(key)
    if value is None:
        return default
    if not isinstance(value, kind) or (kind is not bool and isinstance(value, bool)):
        type_name = {bool: "boolean", str: "string"}.get(kind, kind.__name__)
        raise ValueError(f"{name}.{key} must be a {type_name}: {value!r}")
    return value

def _load_column_list(section: Dict[str, Any], key: str, name: str) -> List[str]:
    """Return a list of column names, rejecting scalars and non-string names."""
    values = _optional(section, key, [], list, name)
    invalid = [x for x in values if not isinstance(x, str)]
    if invalid:
        raise ValueError(f"{name}.{key} must contain strings only: {invalid!r}")
    return list(values)

def _load_param_grid(sub: Dict[str, Any], name: str) -> None:
    """Validate a model parameter grid, mapping model types to parameter values."""
    grid = _optional(sub, "param_grid", {}, dict, name)
    for model_type, values in grid.items():
        values = _optional(grid, model_type, {}, dict, f"{name}.param_grid")
        for param, candidates in values.items():
            if isinstance(candidates, list) and not candidates:
                raise ValueError(
                    f"{name}.param_grid.{model_type}.{param} must not be an empty list."
                )

# Output settings read by the scripts; omitted or null values use the defaults.
OUTPUT_SETTING_TYPES: Dict[str, Dict[str, type]] = {
    "logging": {"save_logs": bool, "log_dir": str, "timestamped": bool},
    "results": {
        "save_csv": bool, "output_dir": str, "timestamped": bool,
        "filename_suffix": str, "save_fold_results": bool,
    },
}

def validate_output_settings(cfg: Dict[str, Any]) -> None:
    """Reject output settings of the wrong type, such as the string "false"."""
    for section, types in OUTPUT_SETTING_TYPES.items():
        node = cfg.get(section) or {}
        for key, kind in types.items():
            _optional(node, key, None, kind, section)

@dataclass(frozen=True)
class OutputSettings:
    """Where and how the scripts save results, respondent logs and configurations."""
    save_logs: bool = True
    log_dir: str = "outputs/logs"
    logs_timestamped: bool = True
    save_csv: bool = True
    output_dir: str = "outputs/results"
    results_timestamped: bool = True
    filename_suffix: str = ""
    save_fold_results: bool = False

def load_output_settings(cfg: Dict[str, Any]) -> OutputSettings:
    """Return the output settings, using the defaults only for omitted or null values.

    Raises
    ------
    ValueError
        If a setting has the wrong type.
    """
    validate_output_settings(cfg)
    logging = cfg.get("logging") or {}
    results = cfg.get("results") or {}
    default = OutputSettings()

    def get(section: Dict[str, Any], key: str, value: Any) -> Any:
        return value if section.get(key) is None else section[key]

    return OutputSettings(
        save_logs=get(logging, "save_logs", default.save_logs),
        log_dir=get(logging, "log_dir", default.log_dir),
        logs_timestamped=get(logging, "timestamped", default.logs_timestamped),
        save_csv=get(results, "save_csv", default.save_csv),
        output_dir=get(results, "output_dir", default.output_dir),
        results_timestamped=get(results, "timestamped", default.results_timestamped),
        filename_suffix=get(results, "filename_suffix", default.filename_suffix).strip(),
        save_fold_results=get(results, "save_fold_results", default.save_fold_results),
    )

def _load_min_class_ratio(common: Dict[str, Any]) -> Optional[float]:
    """Return the minimum class proportion, or None if it is not configured."""
    value = common.get("min_class_ratio")
    if value is None:
        return None
    ratio = _require_number(value, "data.common.min_class_ratio")
    if not 0.0 < ratio < 1.0:
        raise ValueError(f"data.common.min_class_ratio must be in (0, 1): {ratio}")
    return ratio

def _load_merge_min_count(common: Dict[str, Any]) -> Optional[int]:
    """Return the minimum class size for merging rare classes, or None if disabled."""
    merge = common.get("merge_rare_classes")
    if merge is None:
        return None
    if merge.get("min_count") is None:
        raise ValueError("data.common.merge_rare_classes.min_count must be set.")
    count = _require_integer(merge["min_count"], "data.common.merge_rare_classes.min_count")
    if count < 1:
        raise ValueError(
            f"data.common.merge_rare_classes.min_count must be >= 1: {count}"
        )
    return count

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
    method = _optional(cv, "method", "kfold", str, "cv").strip().lower()
    out = CVConfig(
        method=method,
        folds=_require_integer(cv.get("folds", 5), "cv.folds"),
        stratified=_optional(cv, "stratified", True, bool, "cv"),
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
    model_type = _optional(sub, "type", "logistic_regression", str, f"model.{kind}")
    if model_type not in SUPPORTED_MODEL_TYPES:
        raise ValueError(
            f"model.{kind}.type must be one of {list(SUPPORTED_MODEL_TYPES)}: {model_type}"
        )
    params = _optional(sub, "params", {}, dict, f"model.{kind}")
    _load_param_grid(sub, f"model.{kind}")
    return ModelConfig(type=model_type, params=params)

def load_common_data_config(cfg: Dict[str, Any]) -> CommonDataConfig:
    common = (cfg.get("data", {}) or {}).get("common", {}) or {}
    name = "data.common"
    return CommonDataConfig(
        skill_name=_optional(common, "skill_name", "unknown_skill", str, name),
        id_col=_optional(common, "id_col", "ID", str, name),
        ignore_items=_load_column_list(common, "ignore_items", name),
        min_class_ratio=_load_min_class_ratio(common),
        merge_min_count=_load_merge_min_count(common),
    )

def load_ssa_data_config(cfg: Dict[str, Any]) -> SSADataConfig:
    ssa = (cfg.get("data", {}) or {}).get("ssa", {}) or {}
    out = SSADataConfig(
        input_path=_optional(ssa, "input_path", "", str, "data.ssa"),
        overall_col=_optional(ssa, "overall_col", "", str, "data.ssa"),
        item_cols=_load_column_list(ssa, "item_cols", "data.ssa"),
    )
    validate_ssa_config(out)
    return out

def load_dsa_data_config(cfg: Dict[str, Any]) -> DSADataConfig:
    dsa = (cfg.get("data", {}) or {}).get("dsa", {}) or {}
    out = DSADataConfig(
        input_path=_optional(dsa, "input_path", "", str, "data.dsa"),
        past_overall_col=_optional(dsa, "past_overall_col", "", str, "data.dsa"),
        past_item_cols=_load_column_list(dsa, "past_item_cols", "data.dsa"),
        current_overall_col=_optional(dsa, "current_overall_col", "", str, "data.dsa"),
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
    validate_output_settings(cfg)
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

def apply_mode(cfg: Dict[str, Any], mode: str) -> Dict[str, Any]:
    """Return the configuration with the execution mode chosen for a run.

    Configuration files do not set the mode; it is given on the command line.
    A saved run configuration records its mode, which must then match.

    Parameters
    ----------
    cfg : Dict[str, Any]
        Application configuration. It is not modified.
    mode : str
        "ssa" or "dsa".

    Returns
    -------
    Dict[str, Any]
        Configuration used for the run, with its mode recorded.

    Raises
    ------
    ValueError
        If the mode is not supported or differs from the recorded mode.
    """
    if mode not in MODES:
        raise ValueError(f"Unsupported mode: {mode} (expected one of {MODES})")
    recorded = cfg.get("mode")
    if recorded is not None and str(recorded).lower() != mode:
        raise ValueError(
            f"The configuration records mode '{recorded}', which differs from the "
            f"requested mode '{mode}'."
        )
    return {**cfg, "mode": mode}
