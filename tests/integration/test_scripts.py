"""Integration tests for the mode option and saved run configurations of the CLIs.

Copyright (c) 2026 Yuta Wakui
Licensed under the MIT License.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import sklearn
import yaml

from adaptive_self_assessment.simulation.config import override_mode

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = [
    "run_adaptive_sim", "run_non_adaptive_sim",
    "cmp_params", "cmp_thresholds", "cmp_strategies",
]


@pytest.fixture
def cfg(tmp_path):
    """Small DSA configuration whose data and outputs live in tmp_path."""
    out = yaml.safe_load((ROOT / "configs/config.yaml").read_text(encoding="utf-8"))
    for mode in ("ssa", "dsa"):
        data = out["data"][mode]
        df = pd.read_csv(ROOT / data["input_path"]).head(40)
        data["input_path"] = str(tmp_path / f"{mode}.csv")
        df.to_csv(data["input_path"], index=False)
    for kind in ("item_model", "overall_model"):
        out["model"][kind]["param_grid"] = {"logistic_regression": {"C": [1.0]}}
    out["cv"]["stratified"] = False
    out["thresholds"].update(rc_grid=[0.8], ri_grid=[0.7])
    out["results"]["output_dir"] = str(tmp_path / "results")
    out["logging"]["log_dir"] = str(tmp_path / "logs")
    return out


def _run(script, cfg, tmp_path, *args):
    path = tmp_path / "input.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    cmd = [sys.executable, str(ROOT / "scripts" / f"{script}.py")]
    cmd += ["--configs" if script == "cmp_strategies" else "--config", str(path)]
    if script.startswith("cmp_"):
        cmd += ["--outdir", str(tmp_path / "results")]
    if script == "cmp_strategies":
        cmd += ["--strategies", "random"]
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    return subprocess.run([*cmd, *args], cwd=tmp_path, env=env, capture_output=True, text=True)


@pytest.mark.parametrize("script", SCRIPTS)
def test_mode_option_is_applied_and_recorded(script, cfg, tmp_path):
    result = _run(script, cfg, tmp_path, "--mode", "ssa")
    assert result.returncode == 0, result.stderr

    saved = list((tmp_path / "results").rglob("*.yaml"))
    assert len(saved) == 1
    assert yaml.safe_load(saved[0].read_text(encoding="utf-8")) == {**cfg, "mode": "ssa"}

    environment, = (tmp_path / "results").rglob("*.json")
    assert environment.name == f"{saved[0].stem}_environment.json"
    environment = json.loads(environment.read_text(encoding="utf-8"))
    assert environment["packages"]["scikit-learn"] == sklearn.__version__
    assert "git_commit" in environment

    # The saved config sits next to the tables it produced.
    tables = list(saved[0].parent.glob("*.csv"))
    assert tables
    assert any((pd.read_csv(t).get("mode") == "ssa").all() for t in tables
               if "mode" in pd.read_csv(t).columns)


def test_configured_mode_is_used_without_the_option(cfg, tmp_path):
    result = _run("run_non_adaptive_sim", cfg, tmp_path)
    assert result.returncode == 0, result.stderr
    saved, = (tmp_path / "results").rglob("*.yaml")
    assert yaml.safe_load(saved.read_text(encoding="utf-8")) == cfg


@pytest.mark.parametrize("save_logs, location", [(True, "logs"), (False, None)])
def test_config_follows_the_enabled_outputs(cfg, tmp_path, save_logs, location):
    cfg["results"].update(save_csv=False, save_fold_results=False)
    cfg["logging"]["save_logs"] = save_logs
    result = _run("run_non_adaptive_sim", cfg, tmp_path)
    assert result.returncode == 0, result.stderr
    saved = [p.relative_to(tmp_path).parts[0] for p in tmp_path.rglob("*_config_*.yaml")]
    assert saved == ([location] if location else [])


def test_invalid_mode_is_rejected(cfg, tmp_path):
    assert _run("run_adaptive_sim", cfg, tmp_path, "--mode", "both").returncode != 0
    with pytest.raises(ValueError, match="Unsupported mode"):
        override_mode(cfg, "both")


def test_override_mode_does_not_modify_the_input(cfg):
    assert override_mode(cfg, "ssa")["mode"] == "ssa"
    assert cfg["mode"] == "dsa"
    assert override_mode(cfg, None) is cfg
