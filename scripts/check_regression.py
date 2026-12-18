"""Compare adaptive simulation outputs across two Git revisions.

Run from the repository root. Uses isolated temporary Git worktrees and the
same Python interpreter; does not switch branches or install dependencies.
"""
import argparse
import copy
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import pandas as pd
import yaml

from adaptive_self_assessment.components.selector import SelectionStrategy

STRATEGIES = tuple(s.value for s in SelectionStrategy)
TIMING_COLUMNS = {
    "response_time", "avg_response_time", "min_response_time", "max_response_time",
    "fit_time", "selection_time", "prediction_time",
    "avg_fit_time", "avg_selection_time", "avg_prediction_time", "fit_time_per_fold",
    "selection_preparation_time",
}


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def compare_csv(before, after):
    left, right = pd.read_csv(before), pd.read_csv(after)
    # The new revision may add columns, but must keep the existing ones in order.
    added = [c for c in right.columns if c not in set(left.columns)]
    if added:
        print(f"Added columns in {before.name}: {added}")
        right = right.drop(columns=added)
    if list(left.columns) != list(right.columns):
        raise AssertionError(f"Different columns: {before.name}")
    # Only normalize the explicitly renamed mode labels. Preserve all other values.
    for frame in (left, right):
        if "mode" in frame.columns:
            frame["mode"] = frame["mode"].replace({"ws1": "ssa", "ws2": "dsa"})
    columns = [c for c in left.columns if c not in TIMING_COLUMNS]
    pd.testing.assert_frame_equal(
        left[columns], right[columns], check_exact=True,
    )


def supports_strategy(worktree, strategy):
    """Return whether a revision implements the question selection strategy."""
    selector = worktree / "src/adaptive_self_assessment/components/selector.py"
    return f'"{strategy}"' in selector.read_text(encoding="utf-8")


def run_case(worktree, cfg, case_dir):
    case_dir.mkdir(parents=True)
    cfg = copy.deepcopy(cfg)
    # Adapt the canonical configuration to revisions using the legacy names.
    if (worktree / "src/adaptive_self_assessment/simulation/adaptive_ws1.py").exists():
        legacy = {"ssa": "ws1", "dsa": "ws2"}
        cfg["mode"] = legacy[cfg["mode"]]
        for new, old in legacy.items():
            cfg["data"][old] = cfg["data"].pop(new)
    cfg["results"].update(save_csv=True, save_fold_results=True,
                          timestamped=False, output_dir=str(case_dir / "results"))
    cfg["logging"].update(save_logs=True, timestamped=False,
                          log_dir=str(case_dir / "logs"))
    config_path = case_dir / "config.yaml"
    config_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    env = os.environ.copy()
    # Explicitly select the revision's package, not the editable installation.
    env["PYTHONPATH"] = str(worktree / "src")
    script = worktree / "scripts/run_adaptive_sim.py"
    cmd = [sys.executable, str(script), "--config", str(config_path)]
    # Later revisions take the mode on the command line; the configuration also
    # records it for earlier revisions.
    if '"--mode"' in script.read_text(encoding="utf-8"):
        cmd += ["--mode", cfg["mode"]]
    with (case_dir / "run.log").open("w", encoding="utf-8") as log:
        result = subprocess.run(cmd, cwd=worktree, env=env, stdout=log,
                                stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Simulation failed; see {case_dir / 'run.log'}")
    files = {}
    for kind, pattern in (
        ("summary", "*_results_rc*.csv"),
        ("folds", "*_fold_results_rc*.csv"),
        ("users", "*_user_logs_rc*.csv"),
    ):
        matches = [p for p in case_dir.rglob(pattern)
                   if kind != "summary" or "_fold_results_" not in p.name]
        if len(matches) != 1:
            raise RuntimeError(f"Expected one {kind} CSV in {case_dir}: {matches}")
        files[kind] = matches[0]
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, help="Before revision")
    parser.add_argument("--head", default="HEAD", help="After revision")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--output", default="outputs/regression")
    parser.add_argument("--modes", nargs="+", choices=["ssa", "dsa"],
                        default=["ssa", "dsa"])
    parser.add_argument("--strategies", nargs="+", choices=STRATEGIES,
                        default=list(STRATEGIES))
    args = parser.parse_args()
    root = Path(git(Path.cwd(), "rev-parse", "--show-toplevel"))
    revisions = {name: git(root, "rev-parse", "--verify", ref + "^{commit}")
                 for name, ref in (("before", args.base), ("after", args.head))}
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    for old, new in (("ws1", "ssa"), ("ws2", "dsa")):
        if old in cfg["data"]:
            if new in cfg["data"]:
                raise ValueError(f"Ambiguous data configuration: {old} and {new}")
            cfg["data"][new] = cfg["data"].pop(old)
    # Both revisions must read the exact same input files; resolve paths once.
    for mode in args.modes:
        path = Path(cfg["data"][mode]["input_path"]).resolve(strict=True)
        cfg["data"][mode]["input_path"] = str(path)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    print(f"Comparing {revisions}", flush=True)
    results = []
    with tempfile.TemporaryDirectory(prefix="asa-regression-") as temp:
        worktrees = {}
        try:
            for name, revision in revisions.items():
                worktree = Path(temp) / name
                git(root, "worktree", "add", "--detach", str(worktree), revision)
                worktrees[name] = worktree
            for mode in args.modes:
                for strategy in args.strategies:
                    case = copy.deepcopy(cfg)
                    case["mode"] = mode
                    case["question_selection"]["strategy"] = strategy
                    case_root = output / mode / strategy
                    status = "PASS"
                    details = ""
                    try:
                        # A strategy added after the base revision has no reference.
                        if not supports_strategy(worktrees["before"], strategy):
                            status, details = "SKIP", "not implemented in the base revision"
                            continue
                        files = {name: run_case(wt, case, case_root / name)
                                 for name, wt in worktrees.items()}
                        for kind in ("summary", "folds", "users"):
                            try:
                                compare_csv(files["before"][kind], files["after"][kind])
                            except AssertionError as exc:
                                raise AssertionError(f"{kind}: {exc}") from exc
                    except (AssertionError, RuntimeError) as exc:
                        status, details = "FAIL", str(exc)
                    finally:
                        results.append({"mode": mode, "strategy": strategy,
                                        "status": status, "details": details,
                                        "base": revisions["before"], "head": revisions["after"]})
                        pd.DataFrame(results).to_csv(output / "comparison.csv", index=False)
                        print(f"{status}: {mode} / {strategy}", flush=True)
        finally:
            for wt in worktrees.values():
                git(root, "worktree", "remove", "--force", str(wt))
    counts = {name: sum(r["status"] == name for r in results)
              for name in ("PASS", "FAIL", "SKIP")}
    print(f"{counts['PASS']} passed, {counts['FAIL']} failed, {counts['SKIP']} skipped; "
          f"{output / 'comparison.csv'}")
    return int(counts["FAIL"] != 0 or counts["PASS"] == 0)


if __name__ == "__main__":
    raise SystemExit(main())
