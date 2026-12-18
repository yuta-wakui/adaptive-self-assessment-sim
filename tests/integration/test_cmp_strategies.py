"""Integration tests for multi-seed strategy comparison.

Copyright (c) 2026 Yuta Wakui
Licensed under the MIT License.
"""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "cmp_strategies.py"
TIME_COLS = [
    "avg_response_time", "fit_time_per_fold", "avg_selection_time", "avg_prediction_time",
    "selection_preparation_time", "elapsed_sec",
]

spec = importlib.util.spec_from_file_location("cmp_strategies", SCRIPT)
cmp_strategies = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cmp_strategies)


def _config(tmp_path, skill):
    cfg = yaml.safe_load((ROOT / "configs/config.yaml").read_text(encoding="utf-8"))
    cfg["data"]["common"]["skill_name"] = skill
    data = cfg["data"]["ssa"]
    # Ten respondents per overall score keep the repeated runs short.
    df = pd.read_csv(ROOT / data["input_path"]).groupby(data["overall_col"]).head(10)
    data["input_path"] = str(tmp_path / f"{skill}.csv")
    df.to_csv(data["input_path"], index=False)
    cfg["cv"]["folds"] = 2
    cfg["logging"].update(log_dir=str(tmp_path / "logs"), timestamped=False)
    path = tmp_path / f"{skill}.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return str(path)


def _run(configs, outdir, *args):
    cmd = [sys.executable, str(SCRIPT), "--mode", "ssa", "--configs", *configs, "--outdir", str(outdir),
           "--strategies", "random", "rubric_based_maxrev", *args]
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    result = subprocess.run(cmd, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    (out,) = outdir.iterdir()
    return out


def _table(out):
    df = pd.read_csv(out / "all_skills_strategy_comparison.csv")
    return df.drop(columns=TIME_COLS)


def test_seeds_and_parallel_jobs(tmp_path):
    configs = [_config(tmp_path, "a"), _config(tmp_path, "b")]
    parallel = _run(configs, tmp_path / "p", "--seeds", "1", "2", "--jobs", "2")
    single = _run(configs, tmp_path / "s", "--seeds", "2", "--no_user_logs")

    df = _table(parallel)
    assert len(df) == 2 * 2 * 2
    # Results depend on neither parallel execution nor the other seeds.
    pd.testing.assert_frame_equal(
        df[df["cv_seed"] == 2].reset_index(drop=True), _table(single)
    )
    assert df[df["cv_seed"] == 1]["accuracy_all"].tolist() != (
        df[df["cv_seed"] == 2]["accuracy_all"].tolist()
    )

    for seed in (1, 2):
        saved = yaml.safe_load(
            (parallel / f"seed{seed}" / "ssa_a_strategy_comparison_config.yaml").read_text()
        )
        assert saved["cv"]["random_seed"] == seed
        assert len(pd.read_csv(parallel / f"seed{seed}" / "ssa_a_strategy_comparison.csv")) == 2
        # Logs of different seeds are kept apart even without timestamps.
        logs = tmp_path / "logs" / "ssa" / "user_logs_strategies" / f"seed{seed}"
        assert len(list(logs.glob("*.csv"))) == 4
    assert len(list(parallel.glob("seed_summary_*.csv"))) == 4


def test_default_run_keeps_the_single_seed_layout(tmp_path):
    out = _run([_config(tmp_path, "a")], tmp_path / "d", "--no_user_logs")
    assert sorted(p.name for p in out.iterdir()) == [
        "all_skills_strategy_comparison.csv",
        "ssa_a_strategy_comparison.csv",
        "ssa_a_strategy_comparison_config.yaml",
        "ssa_a_strategy_comparison_config_environment.json",
    ]
    assert set(_table(out)["cv_seed"]) == {42}


def test_baseline_matches_the_non_adaptive_script(tmp_path):
    config = _config(tmp_path, "a")
    out = _run([config], tmp_path / "b", "--include_baseline", "--seeds", "42",
               "--no_user_logs")
    df = _table(out).set_index("strategy")
    assert list(df.index) == ["all_items", "random", "rubric_based_maxrev"]
    assert df.loc["all_items", "avg_reduction_rate"] == 0
    assert pd.isna(df.loc["all_items", "RC_THRESHOLD"])

    cfg = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    cfg["results"]["output_dir"] = str(tmp_path / "n")
    Path(config).write_text(yaml.safe_dump(cfg), encoding="utf-8")
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/run_non_adaptive_sim.py"), "--config", config,
         "--mode", "ssa"],
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")}, check=True, capture_output=True,
    )
    (path,) = (tmp_path / "n").rglob("non_adaptive_ssa_results_*.csv")
    expected = pd.read_csv(path).iloc[0]
    for metric in ("accuracy_all", "f1_macro_all", "coverage_over_threshold"):
        assert df.loc["all_items", metric] == expected[metric]

    loss = pd.read_csv(out / "seed_summary_loss_by_skill.csv").set_index("strategy")
    assert loss.loc["random", "accuracy_all_mean"] == pytest.approx(
        df.loc["all_items", "accuracy_all"] - df.loc["random", "accuracy_all"]
    )


def test_summary_uses_paired_loss_from_the_baseline():
    scores = {1: {"all_items": 0.8, "random": 0.6, "x": 0.7},
              2: {"all_items": 0.6, "random": 0.5, "x": 0.5}}
    df = pd.DataFrame([
        {"mode": "ssa", "skill_name": "a", "cv_seed": seed, "strategy": s,
         **{m: v for m in cmp_strategies.SUMMARY_METRICS}}
        for seed, values in scores.items() for s, v in values.items()
    ])
    tables = cmp_strategies.summarize_seeds(df)
    loss = tables["loss_overall"].set_index("strategy")
    assert list(loss.index) == ["random", "x"]
    assert loss["accuracy_all_mean"].tolist() == pytest.approx([0.15, 0.1])
    assert loss.loc["x", "accuracy_all_std"] == pytest.approx(0)
    assert "avg_reduction_rate_mean" not in loss.columns
    assert tables["difference_overall"]["strategy"].tolist() == ["x"]


def test_summary_uses_paired_differences():
    acc = {("a", 1): (0.5, 0.6), ("a", 2): (0.7, 0.9), ("b", 1): (0.1, 0.1), ("b", 2): (0.3, 0.3)}
    df = pd.DataFrame([
        {"mode": "ssa", "skill_name": skill, "cv_seed": seed, "strategy": s,
         **{m: v for m in cmp_strategies.SUMMARY_METRICS}}
        for (skill, seed), values in acc.items()
        for s, v in zip(("random", "x"), values)
    ])
    tables = cmp_strategies.summarize_seeds(df)

    skill = tables["by_skill"].set_index(["skill_name", "strategy"])
    assert skill.loc[("a", "x"), "accuracy_all_mean"] == pytest.approx(0.75)
    assert skill.loc[("a", "x"), "accuracy_all_std"] == pytest.approx(0.3 / 2 ** 0.5)
    assert (skill["num_seeds"] == 2).all()

    # Skills are averaged within each seed first: 0.35 and 0.60.
    overall = tables["overall"].set_index("strategy")
    assert overall.loc["x", "accuracy_all_mean"] == pytest.approx(0.475)
    assert overall.loc["x", "accuracy_all_std"] == pytest.approx(0.25 / 2 ** 0.5)

    # Paired differences are 0.1 and 0.2 for a, and 0.05 and 0.10 overall.
    diff = tables["difference_by_skill"].set_index("skill_name")
    assert diff.loc["a", "accuracy_all_mean"] == pytest.approx(0.15)
    assert diff.loc["a", "accuracy_all_std"] == pytest.approx(0.1 / 2 ** 0.5)
    diff = tables["difference_overall"]
    assert diff["accuracy_all_mean"].item() == pytest.approx(0.075)
    assert diff["accuracy_all_std"].item() == pytest.approx(0.05 / 2 ** 0.5)


@pytest.mark.parametrize("kwargs, message", [
    ({"seeds": [1, 1]}, "Seeds must be distinct"),
    ({"seeds": [-1]}, "nonnegative"),
    ({"jobs": 0}, "jobs must be >= 1"),
    ({"strategies": ["random", "random"]}, "Strategies must be distinct"),
])
def test_invalid_arguments_are_rejected(tmp_path, kwargs, message):
    with pytest.raises(ValueError, match=message):
        cmp_strategies.compare_strategies_across_skills(
            [_config(tmp_path, "a")], "ssa", output_dir=str(tmp_path / "o"), **kwargs
        )


def test_duplicate_skills_are_rejected_before_running(tmp_path):
    path = _config(tmp_path, "a")
    with pytest.raises(ValueError, match="must appear once"):
        cmp_strategies.compare_strategies_across_skills([path, path], "ssa", output_dir=str(tmp_path / "o"))
