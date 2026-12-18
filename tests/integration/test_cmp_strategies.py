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

from helpers import ROOT, SCRIPTS_DIR, load_config

SCRIPT = SCRIPTS_DIR / "cmp_strategies.py"
TIME_COLS = [
    "avg_response_time", "fit_time_per_fold", "avg_selection_time", "avg_prediction_time",
    "selection_preparation_time", "elapsed_sec",
]

spec = importlib.util.spec_from_file_location("cmp_strategies", SCRIPT)
cmp_strategies = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cmp_strategies)


def _config(tmp_path, skill):
    cfg = load_config()
    cfg["data"]["common"]["skill_name"] = skill
    data = cfg["data"]["ssa"]
    # Ten respondents per overall score keep the repeated runs short.
    df = pd.read_csv(data["input_path"]).groupby(data["overall_col"]).head(10)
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
    return df.drop(columns=[*TIME_COLS, "jobs"])


def test_seeds_and_parallel_jobs(tmp_path):
    configs = [_config(tmp_path, "a"), _config(tmp_path, "b")]
    parallel = _run(configs, tmp_path / "p", "--seeds", "1", "2", "--jobs", "2")
    single = _run(configs, tmp_path / "s", "--seeds", "2", "--no_user_logs")

    df = _table(parallel)
    assert len(df) == 2 * 2 * 2
    jobs = pd.read_csv(parallel / "all_skills_strategy_comparison.csv")["jobs"]
    assert set(jobs) == {2}
    assert set(pd.read_csv(single / "all_skills_strategy_comparison.csv")["jobs"]) == {1}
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
    assert len(list(parallel.glob("seed_summary_*.csv"))) == 6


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
        [sys.executable, str(SCRIPTS_DIR / "run_non_adaptive_sim.py"), "--config", config,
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


def _with_times(df):
    """Add the required computation times, which these tests do not examine."""
    for col in cmp_strategies.TIME_METRICS:
        if col not in cmp_strategies.OPTIONAL_METRICS:
            df[col] = 1.0
    return df


def test_summary_uses_paired_loss_from_the_baseline():
    scores = {1: {"all_items": 0.8, "random": 0.6, "x": 0.7},
              2: {"all_items": 0.6, "random": 0.5, "x": 0.5}}
    df = pd.DataFrame([
        {"mode": "ssa", "skill_name": "a", "cv_seed": seed, "strategy": s,
         **{m: v for m in cmp_strategies.SUMMARY_METRICS}}
        for seed, values in scores.items() for s, v in values.items()
    ])
    tables = cmp_strategies.summarize_seeds(_with_times(df))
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
    tables = cmp_strategies.summarize_seeds(_with_times(df))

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


def _rows(values, metrics=None):
    """Rows of one mode from {(skill, seed, strategy): value}, the same value for every metric."""
    return _with_times(pd.DataFrame([
        {"mode": "ssa", "skill_name": skill, "cv_seed": seed, "strategy": strategy,
         **{m: value for m in (metrics or cmp_strategies.SUMMARY_METRICS)}}
        for (skill, seed, strategy), value in values.items()
    ]))


def test_undefined_metrics_stay_missing_and_are_counted():
    df = _rows({("a", 1, "random"): 0.5, ("a", 2, "random"): 0.7, ("a", 3, "random"): 0.6,
                ("a", 1, "x"): 0.6, ("a", 2, "x"): 0.9, ("a", 3, "x"): 0.8})
    # Confident accuracy is undefined for x at seed 3 (no confident predictions).
    df["accuracy_over_threshold"] = df["accuracy_over_threshold"].astype(object)
    df.loc[(df["strategy"] == "x") & (df["cv_seed"] == 3), "accuracy_over_threshold"] = None
    tables = cmp_strategies.summarize_seeds(df)

    skill = tables["by_skill"].set_index("strategy").loc["x"]
    assert skill["num_seeds"] == 3
    assert skill["accuracy_over_threshold_num_seeds"] == 2
    assert skill["accuracy_over_threshold_mean"] == pytest.approx(0.75)
    assert skill["accuracy_over_threshold_std"] == pytest.approx(0.3 / 2 ** 0.5)
    assert skill["accuracy_all_num_seeds"] == 3
    # The paired difference at seed 3 is undefined, not 0 - 0.6.
    diff = tables["difference_by_skill"].set_index("strategy").loc["x"]
    assert diff["accuracy_over_threshold_num_seeds"] == 2
    assert diff["accuracy_over_threshold_mean"] == pytest.approx(0.15)


def test_skills_without_a_metric_are_reported_in_the_overall_summary():
    df = _rows({(skill, seed, strategy): value
                for skill, value in (("a", 0.4), ("b", 0.8))
                for seed in (1, 2) for strategy in ("random", "x")})
    df["f1_macro_over_threshold"] = df["f1_macro_over_threshold"].astype(object)
    undefined = (df["skill_name"] == "b") & (df["cv_seed"] == 1) & (df["strategy"] == "x")
    df.loc[undefined, "f1_macro_over_threshold"] = None
    tables = cmp_strategies.summarize_seeds(df)

    by_seed = tables["overall_by_seed"].set_index(["strategy", "cv_seed"])
    assert by_seed.loc[("x", 1), "num_skills"] == 2
    assert by_seed.loc[("x", 1), "f1_macro_over_threshold_num_skills"] == 1
    assert by_seed.loc[("x", 1), "f1_macro_over_threshold"] == pytest.approx(0.4)
    assert by_seed.loc[("x", 2), "f1_macro_over_threshold"] == pytest.approx(0.6)
    overall = tables["overall"].set_index("strategy").loc["x"]
    assert overall["num_skills"] == 2
    assert overall["f1_macro_over_threshold_min_num_skills"] == 1
    assert overall["accuracy_all_min_num_skills"] == 2


def test_a_single_seed_has_no_standard_deviation():
    tables = cmp_strategies.summarize_seeds(
        _rows({("a", 1, "random"): 0.5, ("a", 1, "x"): 0.6})
    )
    for name in ("by_skill", "overall", "difference_by_skill", "difference_overall"):
        table = tables[name]
        assert (table["num_seeds"] == 1).all()
        assert table["accuracy_all_std"].isna().all(), name


@pytest.mark.parametrize("value", ["0.6 (n=3)", float("inf"), -float("inf"), "inf", True, False])
def test_invalid_metric_values_are_rejected(value):
    df = _rows({("a", 1, "random"): 0.5, ("a", 1, "x"): 0.6})
    df["accuracy_all"] = df["accuracy_all"].astype(object)
    df.loc[1, "accuracy_all"] = value
    with pytest.raises(ValueError, match="accuracy_all must contain finite numbers"):
        cmp_strategies.summarize_seeds(df)


def test_boolean_metric_columns_are_rejected():
    df = _rows({("a", 1, "random"): 0.5, ("a", 1, "x"): 0.6})
    df["coverage_over_threshold"] = [True, False]
    with pytest.raises(ValueError, match="coverage_over_threshold must contain finite"):
        cmp_strategies.summarize_seeds(df)


@pytest.mark.parametrize("value", [None, float("nan")])
def test_missing_metric_values_are_kept(value):
    df = _rows({("a", 1, "random"): 0.5, ("a", 1, "x"): 0.6})
    df["accuracy_all"] = df["accuracy_all"].astype(object)
    df.loc[1, "accuracy_all"] = value
    tables = cmp_strategies.summarize_seeds(df)
    assert tables["by_skill"]["accuracy_all_num_seeds"].tolist() == [1, 0]
    assert tables["by_skill"]["accuracy_all_mean"].isna().tolist() == [False, True]


@pytest.mark.parametrize("column", [
    *cmp_strategies.SUMMARY_METRICS,
    *(c for c in cmp_strategies.TIME_METRICS if c not in cmp_strategies.OPTIONAL_METRICS),
])
def test_missing_required_metric_columns_are_rejected(column):
    df = _rows({("a", 1, "random"): 0.5, ("a", 1, "x"): 0.6}).drop(columns=column)
    with pytest.raises(ValueError, match=f"no {column} column"):
        cmp_strategies.summarize_seeds(df)


def test_the_selection_preparation_time_may_be_absent():
    # Only the baseline was run, which has no question selection.
    df = _rows({("a", 1, "all_items"): 0.5, ("a", 2, "all_items"): 0.6})
    table = cmp_strategies.summarize_seeds(df)["by_skill"]
    assert table["selection_preparation_time_num_seeds"].tolist() == [0]
    assert table["selection_preparation_time_mean"].isna().all()


def test_duplicated_comparisons_are_rejected():
    df = _rows({("a", 1, "random"): 0.5, ("a", 1, "x"): 0.6})
    with pytest.raises(ValueError, match="evaluated once; duplicated.*'x'"):
        cmp_strategies.summarize_seeds(pd.concat([df, df.tail(1)]))


@pytest.mark.parametrize("dropped", [
    ("a", 2, "random"),     # reference of x missing at one seed
    ("b", 1, "all_items"),  # baseline missing for one skill
    ("b", 2, "x"),          # strategy missing
])
def test_missing_comparisons_are_rejected(dropped):
    df = _rows({(skill, seed, strategy): 0.5 for skill in ("a", "b") for seed in (1, 2)
                for strategy in ("all_items", "random", "x")})
    keep = df[["skill_name", "cv_seed", "strategy"]].apply(tuple, axis=1) != dropped
    with pytest.raises(ValueError, match=f"missing.*'{dropped[2]}'"):
        cmp_strategies.summarize_seeds(df[keep])


def test_summaries_do_not_depend_on_the_row_order():
    values = {(skill, seed, strategy): 0.1 * len(skill + strategy) + 0.01 * seed
              for skill in ("a", "bb") for seed in (1, 2, 3)
              for strategy in ("all_items", "random", "x", "yy")}
    df = _rows(values)
    shuffled = df.sample(frac=1, random_state=0).reset_index(drop=True)
    assert not shuffled.equals(df)
    expected, actual = cmp_strategies.summarize_seeds(df), cmp_strategies.summarize_seeds(shuffled)
    assert expected.keys() == actual.keys()
    for name, table in expected.items():
        by = [c for c in ("mode", "skill_name", "strategy", "cv_seed") if c in table.columns]
        pd.testing.assert_frame_equal(
            table.sort_values(by).reset_index(drop=True),
            actual[name].sort_values(by).reset_index(drop=True),
            obj=name,
        )


def test_computation_times_are_summarized_but_not_differenced():
    df = _rows({("a", 1, "random"): 0.5, ("a", 2, "random"): 0.5,
                ("a", 1, "x"): 0.6, ("a", 2, "x"): 0.6})
    for col in cmp_strategies.TIME_METRICS:
        df[col] = [1.0, 3.0, 2.0, 6.0]
    tables = cmp_strategies.summarize_seeds(df)
    by_skill = tables["by_skill"].set_index("strategy")
    for col in cmp_strategies.TIME_METRICS:
        assert by_skill.loc["x", f"{col}_mean"] == pytest.approx(4.0)
        assert by_skill.loc["x", f"{col}_std"] == pytest.approx(8 ** 0.5)
        assert f"{col}_mean" in tables["overall"].columns
        assert f"{col}_mean" not in tables["difference_by_skill"].columns


def _small_config(tmp_path, mode, method):
    cfg = load_config()
    data = cfg["data"][mode]
    target = data["overall_col" if mode == "ssa" else "current_overall_col"]
    df = pd.read_csv(data["input_path"]).groupby(target).head(5 if method == "loo" else 10)
    data["input_path"] = str(tmp_path / f"{mode}.csv")
    df.to_csv(data["input_path"], index=False)
    cfg["cv"].update(method=method, folds=2)
    cfg["logging"].update(log_dir=str(tmp_path / "logs"), timestamped=False)
    path = tmp_path / f"{mode}.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return str(path), len(df)


@pytest.mark.parametrize("mode", ["ssa", "dsa"])
@pytest.mark.parametrize("method", ["kfold", "loo"])
def test_strategies_and_baseline_share_the_cv_splits(tmp_path, mode, method):
    path, n = _small_config(tmp_path, mode, method)
    table = cmp_strategies.compare_strategies_across_skills(
        [path], mode, strategies=["random", "rubric_based_maxrev"],
        output_dir=str(tmp_path / "out"), include_baseline=True,
    )
    assert table["strategy"].tolist() == ["all_items", "random", "rubric_based_maxrev"]
    assert set(table["num_folds"]) == {n if method == "loo" else 2}

    logs = sorted((tmp_path / "logs" / mode / "user_logs_strategies").glob("*.csv"))
    assert len(logs) == 3
    folds = [pd.read_csv(p).set_index("user_id")["fold"].sort_index() for p in logs]
    assert len(folds[0]) == n
    for other in folds[1:]:
        pd.testing.assert_series_equal(folds[0], other)
