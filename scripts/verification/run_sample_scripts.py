"""Run all five experiment scripts on the sample data, for regression checks.

Covers SSA/DSA x k-fold/LOO x two strategies (mRMR, rubric-based IG; IG is
skipped with LOO) x without/with the minimum class ratio (0.12), each through
run_adaptive_sim, run_non_adaptive_sim, cmp_thresholds and cmp_params, and
through cmp_strategies (random, mRMR, IG with k-fold, and the baseline, seeds
1 and 2). LOO uses the first 40 rows of the sample data. Results, fold
results and respondent logs are written untimestamped under the output
directory, one subdirectory per run.

Run it once per Git revision, giving the root of a checkout of that revision:

    git worktree add <path> <revision>
    python scripts/verification/run_sample_scripts.py <path> <output directory>

and compare the two output directories with compare_outputs.py.
"""
import copy
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import yaml

WORKERS = 3


def main():
    root, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    out.mkdir(parents=True)
    base = yaml.safe_load((root / "configs" / "config.yaml").read_text(encoding="utf-8"))
    env = {**os.environ, "PYTHONPATH": str(root / "src"), "PYTHONWARNINGS": "ignore"}

    def run(name, script, cfg, *extra, flag="--config"):
        d = out / name
        d.mkdir()
        cfg = copy.deepcopy(cfg)
        cfg["results"].update(output_dir=str(d / "res"), timestamped=False,
                              save_csv=True, save_fold_results=True)
        cfg["logging"].update(log_dir=str(d / "log"), timestamped=False, save_logs=True)
        (d / "in.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        result = subprocess.run(
            [sys.executable, str(root / "scripts" / script), flag, str(d / "in.yaml"),
             "--mode", cfg["mode"], *extra],
            env=env, capture_output=True, text=True, cwd=root)
        (d / "stdout.txt").write_text(result.stdout, encoding="utf-8")
        tail = result.stderr.strip().splitlines()[-1:] if result.returncode else ""
        print(name, result.returncode, tail, flush=True)
        return result.returncode

    small = {}
    for mode in ("ssa", "dsa"):
        small[mode] = str(out / f"{mode}_small.csv")
        pd.read_csv(root / base["data"][mode]["input_path"]).head(40).to_csv(
            small[mode], index=False)

    jobs = []
    with ThreadPoolExecutor(WORKERS) as pool:
        for mode in ("ssa", "dsa"):
            for method in ("kfold", "loo"):
                for strategy in ("rubric_based_mrmr", "rubric_based_ig"):
                    if method == "loo" and strategy == "rubric_based_ig":
                        continue
                    for ratio in (None, 0.12):
                        c = copy.deepcopy(base)
                        c["mode"] = mode
                        c["cv"]["method"] = method
                        c["question_selection"]["strategy"] = strategy
                        if method == "loo":
                            c["data"][mode]["input_path"] = small[mode]
                        if ratio:
                            c["data"]["common"]["min_class_ratio"] = ratio
                        c["data"]["common"]["ignore_items"] = ["nonexistent"]
                        n = f"{mode}_{method}_{strategy}_{ratio}"
                        jobs.append(pool.submit(run, n + "_run", "run_adaptive_sim.py", c))
                        jobs.append(pool.submit(run, n + "_non", "run_non_adaptive_sim.py", c))
                        t = copy.deepcopy(c)
                        t["thresholds"].update(rc_grid=[0.8, 0.9], ri_grid=[0.5, 0.7, 0.85])
                        jobs.append(pool.submit(run, n + "_thr", "cmp_thresholds.py", t,
                                                "--outdir", str(out / (n + "_thr") / "o")))
                        p = copy.deepcopy(c)
                        p["model"]["item_model"]["param_grid"] = {
                            "logistic_regression": {"C": [0.1, 1.0]}}
                        jobs.append(pool.submit(run, n + "_par", "cmp_params.py", p,
                                                "--outdir", str(out / (n + "_par") / "o")))
                        if strategy == "rubric_based_mrmr":
                            strategies = ["random", "rubric_based_mrmr"]
                            if method == "kfold":
                                strategies.append("rubric_based_ig")
                            jobs.append(pool.submit(
                                run, n + "_str", "cmp_strategies.py", c,
                                "--strategies", *strategies, "--include_baseline",
                                "--seeds", "1", "2", "--jobs", "1",
                                "--outdir", str(out / (n + "_str") / "o"), flag="--configs"))
        codes = [job.result() for job in jobs]
    failed = sum(code != 0 for code in codes)
    print(f"runs: {len(codes)}, failed: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
