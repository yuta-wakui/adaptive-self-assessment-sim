"""Integration tests for the required mode option and saved run configurations of the CLIs.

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

from adaptive_self_assessment.simulation.config import apply_mode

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


def _run(script, cfg, tmp_path, *args, mode="dsa", path=None):
    if path is None:
        path = tmp_path / "input.yaml"
        path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    cmd = [sys.executable, str(ROOT / "scripts" / f"{script}.py")]
    cmd += ["--configs" if script == "cmp_strategies" else "--config", str(path)]
    if mode is not None:
        cmd += ["--mode", mode]
    if script.startswith("cmp_"):
        cmd += ["--outdir", str(tmp_path / "results")]
    if script == "cmp_strategies":
        cmd += ["--strategies", "random"]
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    return subprocess.run([*cmd, *args], cwd=tmp_path, env=env, capture_output=True, text=True)


@pytest.mark.parametrize("script", SCRIPTS)
def test_mode_option_is_applied_and_recorded(script, cfg, tmp_path):
    assert "mode" not in cfg
    result = _run(script, cfg, tmp_path, mode="ssa")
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

    # Pooled imputation accuracy, evaluated respondents and computation times
    # reach the final results.
    summary_columns = set().union(*(
        pd.read_csv(t).columns for t in tables if "fold_results" not in t.name
    ))
    required = {
        "num_complemented_total", "num_complemented_correct",
        "pooled_complement_accuracy", "num_test_evaluated", "num_test_excluded",
        "avg_response_time", "fit_time_per_fold",
    }
    if script != "run_non_adaptive_sim":
        required.add("selection_preparation_time")
    assert required <= summary_columns
    assert any((pd.read_csv(t).get("mode") == "ssa").all() for t in tables
               if "mode" in pd.read_csv(t).columns)


@pytest.mark.parametrize("script", SCRIPTS)
def test_mode_option_is_required(script, cfg, tmp_path):
    result = _run(script, cfg, tmp_path, mode=None)
    assert result.returncode != 0
    assert "--mode" in result.stderr
    assert not (tmp_path / "results").exists()


def test_saved_config_reruns_only_in_its_mode(cfg, tmp_path):
    assert _run("run_non_adaptive_sim", cfg, tmp_path, mode="ssa").returncode == 0
    saved, = (tmp_path / "results").rglob("*.yaml")

    rerun = _run("run_non_adaptive_sim", cfg, tmp_path, mode="ssa", path=saved)
    assert rerun.returncode == 0, rerun.stderr
    other = _run("run_non_adaptive_sim", cfg, tmp_path, mode="dsa", path=saved)
    assert other.returncode != 0
    assert "records mode 'ssa'" in other.stderr


@pytest.mark.parametrize("save_logs, location", [(True, "logs"), (False, None)])
def test_config_follows_the_enabled_outputs(cfg, tmp_path, save_logs, location):
    cfg["results"].update(save_csv=False, save_fold_results=False)
    cfg["logging"]["save_logs"] = save_logs
    result = _run("run_non_adaptive_sim", cfg, tmp_path)
    assert result.returncode == 0, result.stderr
    saved = [p.relative_to(tmp_path).parts[0] for p in tmp_path.rglob("*_config_*.yaml")]
    assert saved == ([location] if location else [])


def test_invalid_mode_is_rejected(cfg, tmp_path):
    assert _run("run_adaptive_sim", cfg, tmp_path, mode="both").returncode != 0
    with pytest.raises(ValueError, match="Unsupported mode"):
        apply_mode(cfg, "both")


def test_apply_mode_records_the_mode_without_modifying_the_input(cfg):
    assert apply_mode(cfg, "ssa")["mode"] == "ssa"
    assert "mode" not in cfg
    assert apply_mode({**cfg, "mode": "ssa"}, "ssa")["mode"] == "ssa"
    with pytest.raises(ValueError, match="records mode 'dsa'"):
        apply_mode({**cfg, "mode": "dsa"}, "ssa")
