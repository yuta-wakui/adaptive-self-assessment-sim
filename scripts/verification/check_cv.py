"""Check cross-validated runs of every strategy and the baseline on the sample data.

For SSA/DSA x k-fold/LOO, cmp_strategies runs all eight strategies and the
non-adaptive baseline with seeds 1 and 2 on a class-balanced subset of the
sample data. The check confirms that, for each seed, all conditions share the
fold of every respondent and the evaluated respondents, and recomputes
accuracy, macro F1, coverage, accuracy over the threshold, the reduction rate
and the pooled imputation accuracy from the saved respondent logs.

Usage:  python scripts/verification/check_cv.py <new output directory>
Exits with status 1 if a check fails.
"""
import ast
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "src")]

from helpers import load_config  # noqa: E402

SEEDS = (1, 2)
PER_CLASS = {"kfold": 15, "loo": 5}


def load_cmp_strategies():
    spec = importlib.util.spec_from_file_location(
        "cmp_strategies", ROOT / "scripts" / "cmp_strategies.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def expected_metrics(logs, ri, num_items):
    ev = logs[logs["is_evaluated"]]
    conf = ev[ev["confidence"] >= ri]
    imputed = [t for s in ev["complemented_items"] for t in ast.literal_eval(s)]
    return {
        "accuracy_all": accuracy_score(ev["actual_ra"], ev["predicted_ra"]),
        "f1_macro_all": f1_score(ev["actual_ra"], ev["predicted_ra"], average="macro"),
        "coverage_over_threshold": len(conf) / len(ev),
        "accuracy_over_threshold": (
            accuracy_score(conf["actual_ra"], conf["predicted_ra"]) if len(conf) else np.nan),
        "avg_reduction_rate": 1 - ev["num_answered_questions"].mean() / num_items,
        "pooled_complement_accuracy": (
            np.mean([int(t[1]) == int(t[3]) for t in imputed]) if imputed else np.nan),
    }


def check(cs, out, mode, method):
    problems = []
    work = out / f"{mode}_{method}"
    work.mkdir()
    cfg = load_config()
    data = cfg["data"][mode]
    target = data["overall_col" if mode == "ssa" else "current_overall_col"]
    df = pd.read_csv(data["input_path"]).groupby(target).head(PER_CLASS[method])
    data["input_path"] = str(work / "data.csv")
    df.to_csv(data["input_path"], index=False)
    cfg["cv"]["method"] = method
    cfg["logging"].update(log_dir=str(work / "logs"), timestamped=False)
    path = work / "config.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    table = cs.compare_strategies_across_skills(
        [str(path)], mode, output_dir=str(work / "out"), include_baseline=True,
        seeds=list(SEEDS),
    )
    num_items = len(data["item_cols" if mode == "ssa" else "current_item_cols"])
    ri = cfg["thresholds"]["RI"]
    if len(table) != len(SEEDS) * 9:
        problems.append(f"expected {len(SEEDS) * 9} rows, got {len(table)}")
    for seed in SEEDS:
        folds = evaluated = None
        for _, row in table[table["cv_seed"] == seed].iterrows():
            where = (mode, method, seed, row["strategy"])
            log_path = next((work / "logs").rglob(
                f"seed{seed}/*_user_logs_{row['strategy']}.csv"))
            logs = pd.read_csv(log_path)
            by_user = logs.set_index("user_id").sort_index()
            if folds is None:
                folds, evaluated = by_user["fold"], by_user["is_evaluated"]
            if not by_user["fold"].equals(folds):
                problems.append((*where, "folds differ"))
            if not by_user["is_evaluated"].equals(evaluated):
                problems.append((*where, "evaluated respondents differ"))
            ev = logs[logs["is_evaluated"]]
            if (ev["is_confident"] != (ev["confidence"] >= ri)).any():
                problems.append((*where, "is_confident"))
            for metric, value in expected_metrics(logs, ri, num_items).items():
                got = row[metric]
                if np.isnan(value) and pd.isna(got):
                    continue
                if not np.isclose(got, value, rtol=0, atol=1e-12):
                    problems.append((*where, metric, got, value))
    print(f"{mode} {method}: rows={len(table)} folds={table['num_folds'].iloc[0]}"
          f" excluded={int(table['num_test_excluded'].iloc[0])}", flush=True)
    return problems


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True)
    cs = load_cmp_strategies()
    problems = []
    for mode in ("ssa", "dsa"):
        for method in ("kfold", "loo"):
            problems += check(cs, out, mode, method)
    print("problems:", problems)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
