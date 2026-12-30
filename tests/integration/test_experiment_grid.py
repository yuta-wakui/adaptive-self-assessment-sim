"""Integration tests for the experiment grid over modes, RC values, CV settings and seeds.

Copyright (c) 2026 Yuta Wakui
Licensed under the MIT License.
"""

import importlib.util
import json
import os
import subprocess
import sys

import pandas as pd
import pytest
import yaml

from helpers import ROOT, SCRIPTS_DIR, load_config

SCRIPT = SCRIPTS_DIR / "run_experiment_grid.py"
TIME_COLS = [
    "avg_response_time", "fit_time_per_fold", "avg_selection_time", "avg_prediction_time",
    "selection_preparation_time", "elapsed_sec",
]

spec = importlib.util.spec_from_file_location("run_experiment_grid", SCRIPT)
grid = importlib.util.module_from_spec(spec)
spec.loader.exec_module(grid)


def _config(tmp_path, skill):
    """A skill config with small SSA and DSA data and LOO, which --cv may override."""
    cfg = load_config()
    cfg["data"]["common"]["skill_name"] = skill
    for mode, col in (("ssa", "overall_col"), ("dsa", "current_overall_col")):
        data = cfg["data"][mode]
        # Eight respondents per overall score keep the repeated runs short.
        df = pd.read_csv(data["input_path"]).groupby(data[col]).head(8)
        data["input_path"] = str(tmp_path / f"{skill}_{mode}.csv")
        df.to_csv(data["input_path"], index=False)
    cfg["cv"].update(method="loo")
    cfg["logging"].update(log_dir=str(tmp_path / "unused_logs"))
    path = tmp_path / f"{skill}.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return str(path)


def _run(*args, check=True):
    cmd = [sys.executable, str(SCRIPT), *args]
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    result = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if check:
        assert result.returncode == 0, result.stderr
    return result


GRID_ARGS = [
    "--modes", "ssa", "dsa", "--strategies", "random", "rubric_based_maxrev",
    "--seeds", "1", "2", "--rc", "0.7", "0.9", "--cv", "ssa=kfold:2", "dsa=kfold:3",
    "--include_baseline",
]


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("grid")
    configs = [_config(tmp_path, "a"), _config(tmp_path, "b")]
    _run("--configs", *configs, "--outdir", str(tmp_path / "out"), *GRID_ARGS)
    (run_dir,) = (tmp_path / "out").iterdir()
    return tmp_path, configs, run_dir


def test_every_condition_is_run_once_and_the_baseline_once_per_seed(finished):
    _, _, run_dir = finished
    df = pd.read_csv(run_dir / "results.csv")
    # 2 modes x 2 skills x 2 seeds x (1 baseline + 2 RC x 2 strategies)
    assert len(df) == 2 * 2 * 2 * 5
    assert not df.duplicated(["mode", "skill_name", "cv_seed", "rc", "strategy"]).any()
    base = df[df["strategy"] == "all_items"]
    assert len(base) == 8 and base["rc"].isna().all() and base["RC_THRESHOLD"].isna().all()
    adaptive = df[df["strategy"] != "all_items"]
    assert (adaptive["rc"] == adaptive["RC_THRESHOLD"]).all()
    assert set(adaptive["rc"]) == {0.7, 0.9}
    # The CV override of each mode is applied.
    assert set(df.loc[df["mode"] == "ssa", "num_folds"]) == {2}
    assert set(df.loc[df["mode"] == "dsa", "num_folds"]) == {3}
    assert set(df["cv_method"]) == {"kfold"}


def test_results_match_cmp_strategies_for_the_same_condition(finished):
    tmp_path, configs, run_dir = finished
    cfg = yaml.safe_load(open(configs[0]))
    cfg["cv"].update(method="kfold", folds=3)
    cfg["thresholds"]["RC"] = 0.9
    cfg["logging"].update(log_dir=str(tmp_path / "cmp_logs"))
    path = tmp_path / "a_cmp.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    cmd = [sys.executable, str(SCRIPTS_DIR / "cmp_strategies.py"), "--mode", "dsa",
           "--configs", str(path), "--strategies", "random", "rubric_based_maxrev",
           "--seeds", "2", "--outdir", str(tmp_path / "cmp"), "--no_user_logs"]
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    assert subprocess.run(cmd, env=env, capture_output=True, text=True).returncode == 0
    (cmp_dir,) = (tmp_path / "cmp").iterdir()
    expected = pd.read_csv(cmp_dir / "all_skills_strategy_comparison.csv")

    df = pd.read_csv(run_dir / "results.csv")
    got = df[(df["mode"] == "dsa") & (df["skill_name"] == "a") & (df["cv_seed"] == 2)
             & (df["rc"] == 0.9)]
    cols = [c for c in expected.columns
            if c not in (*TIME_COLS, "jobs", "config_path", "csv_path")]
    pd.testing.assert_frame_equal(
        got[cols].reset_index(drop=True), expected[cols].reset_index(drop=True)
    )


def test_user_logs_and_summaries_are_saved(finished):
    _, _, run_dir = finished
    logs = run_dir / "logs" / "dsa" / "user_logs_strategies"
    assert (logs / "seed1" / "rc0.7" / "dsa_a_user_logs_random.csv").exists()
    assert (logs / "seed2" / "baseline" / "dsa_b_user_logs_all_items.csv").exists()
    overall = pd.read_csv(run_dir / "seed_summary_overall.csv")
    assert len(overall) == 2 * 2 * 3  # mode x RC x (baseline + 2 strategies)
    loss = pd.read_csv(run_dir / "seed_summary_loss_overall.csv")
    assert set(loss["rc"]) == {0.7, 0.9} and set(loss["strategy"]) == {
        "random", "rubric_based_maxrev"}
    assert (run_dir / "configs" / "ssa_a.yaml").exists()
    saved = json.loads((run_dir / "run_spec.json").read_text())
    assert saved["cv"] == {"ssa": {"method": "kfold", "folds": 2},
                           "dsa": {"method": "kfold", "folds": 3}}


def test_resume_runs_only_the_unfinished_evaluations(finished, tmp_path):
    _, _, run_dir = finished
    before = pd.read_csv(run_dir / "results.csv")
    tasks = sorted((run_dir / "tasks").iterdir())
    removed = tasks[:3]
    kept = {p: p.stat().st_mtime_ns for p in tasks[3:]}
    for p in removed:
        p.unlink()
    result = _run("--resume", str(run_dir), "--jobs", "2")
    assert f"running {len(removed)}." in result.stdout
    assert all(p.exists() for p in removed)
    assert all(p.stat().st_mtime_ns == t for p, t in kept.items())
    after = pd.read_csv(run_dir / "results.csv")
    cols = [c for c in before.columns if c not in (*TIME_COLS, "jobs")]
    pd.testing.assert_frame_equal(after[cols], before[cols])


def test_resume_refuses_changed_configs_and_new_settings(tmp_path):
    config = _config(tmp_path, "a")
    _run("--configs", config, "--outdir", str(tmp_path / "out"), "--modes", "ssa",
         "--strategies", "random", "--cv", "ssa=kfold:2")
    (run_dir,) = (tmp_path / "out").iterdir()
    result = _run("--resume", str(run_dir), "--seeds", "5", check=False)
    assert result.returncode != 0 and "pass only --resume" in result.stderr
    with open(config, "a", encoding="utf-8") as f:
        f.write("\n# edited\n")
    result = _run("--resume", str(run_dir), check=False)
    assert result.returncode != 0 and "Config changed" in result.stderr


@pytest.mark.parametrize("value", ["ssa", "ssa=kfold", "ssa=kfold:x", "xxx=loo", "dsa=loo:3"])
def test_invalid_cv_overrides_are_rejected(value):
    with pytest.raises(ValueError, match="--cv"):
        grid.parse_cv([value])


def test_cv_override_is_given_once_per_mode():
    assert grid.parse_cv(["SSA=KFold:5", "dsa=loo"]) == {
        "ssa": {"method": "kfold", "folds": 5}, "dsa": {"method": "loo"}}
    with pytest.raises(ValueError, match="twice"):
        grid.parse_cv(["ssa=loo", "ssa=kfold:2"])


def test_duplicate_rc_values_are_rejected(tmp_path):
    result = _run("--configs", _config(tmp_path, "a"), "--outdir", str(tmp_path / "o"),
                  "--modes", "ssa", "--rc", "0.8", "0.8", check=False)
    assert result.returncode != 0 and "RC values must be distinct" in result.stderr


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def test_code_changes_hash_follows_the_content_of_uncommitted_code(tmp_path):
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "a.py").write_text("x = 1\n")
    (repo / "docs.md").write_text("notes\n")
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@example.com",
         "commit", "-q", "-m", "init")
    assert grid.code_changes_sha256(repo) is None

    (repo / "docs.md").write_text("other notes\n")
    assert grid.code_changes_sha256(repo) is None

    (repo / "src" / "a.py").write_text("x = 2\n")
    first = grid.code_changes_sha256(repo)
    assert first is not None and grid.code_changes_sha256(repo) == first
    (repo / "src" / "a.py").write_text("x = 3\n")
    edited = grid.code_changes_sha256(repo)
    assert edited not in (None, first)

    (repo / "scripts").mkdir()
    (repo / "scripts" / "new.py").write_text("y = 1\n")
    untracked = grid.code_changes_sha256(repo)
    assert untracked != edited
    (repo / "scripts" / "new.py").write_text("y = 2\n")
    assert grid.code_changes_sha256(repo) != untracked

    assert grid.code_changes_sha256(tmp_path / "not_a_repo") is None


def test_resume_refuses_code_edited_after_the_start(tmp_path):
    config = _config(tmp_path, "a")
    _run("--configs", config, "--outdir", str(tmp_path / "out"), "--modes", "ssa",
         "--strategies", "random", "--cv", "ssa=kfold:2")
    (run_dir,) = (tmp_path / "out").iterdir()
    spec_path = run_dir / "run_spec.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    assert "code_changes_sha256" in spec["environment"]
    # Stand in for an edit made between the start and the resume.
    spec["environment"]["code_changes_sha256"] = "0" * 64
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    result = _run("--resume", str(run_dir), check=False)
    assert result.returncode != 0
    assert "code_changes_sha256 differs" in result.stderr
