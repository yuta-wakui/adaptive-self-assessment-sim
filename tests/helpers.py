"""Shared paths and configuration loading for the tests.

Paths are resolved from the repository root, so the tests do not depend on the
directory pytest is started from.

Copyright (c) 2026 Yuta Wakui
Licensed under the MIT License.
"""

from pathlib import Path
from typing import Any, Dict, Union

import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
CONFIG_PATH = ROOT / "configs" / "config.yaml"
TEMPLATE_PATH = ROOT / "configs" / "template.yaml"


def load_yaml(path: Union[str, Path]) -> Dict[str, Any]:
    """Load a YAML file as it is written."""
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def load_config(path: Union[str, Path] = CONFIG_PATH) -> Dict[str, Any]:
    """Load a configuration with its data paths resolved from the repository root."""
    cfg = load_yaml(path)
    for mode in ("ssa", "dsa"):
        data = (cfg.get("data") or {}).get(mode) or {}
        if data.get("input_path"):
            data["input_path"] = str(ROOT / data["input_path"])
    return cfg
