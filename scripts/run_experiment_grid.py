"""Run question selection strategies over modes, RC thresholds, CV settings and seeds.

One run evaluates every combination of mode, skill configuration, random seed, RC
value and strategy, and saves each result as soon as it is finished, so that an
interrupted run can be resumed. The full-item baseline does not depend on RC and is
evaluated once per mode, skill and seed.

Copyright (c) 2026 Yuta Wakui
Licensed under the MIT License.
"""

import argparse
import copy
import glob
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import pandas as pd
from threadpoolctl import threadpool_limits

# The strategy evaluation and the seed summaries are shared with cmp_strategies.py.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cmp_strategies import (  # noqa: E402
    ALL_STRATEGIES,
    BASELINE,
    evaluate_strategy,
    summarize_seeds,
)

from adaptive_self_assessment.components.selector import SelectionStrategy  # noqa: E402
from adaptive_self_assessment.simulation.config import (  # noqa: E402
    MODES,
    apply_mode,
    load_app_config,
)
from adaptive_self_assessment.simulation.experiment import (  # noqa: E402
    _environment,
    load_config,
    reserve_run_id,
    save_run_config,
)

SPEC_FILE = "run_spec.json"
RESULTS_FILE = "results.csv"

Task = Dict[str, Any]


def parse_cv(values: Optional[List[str]]) -> Dict[str, Dict[str, Any]]:
    """Parse "MODE=loo" or "MODE=kfold:FOLDS" overrides of the configured CV method.

    Parameters
    ----------
    values : Optional[List[str]]
        Overrides such as ["ssa=kfold:5", "dsa=loo"]. Modes without an override
        keep the method and number of folds of their configuration.

    Returns
    -------
    Dict[str, Dict[str, Any]]
        CV settings replacing cv.method (and cv.folds for k-fold) for each mode.

    Raises
    ------
    ValueError
        If an override is malformed or a mode is given twice.
    """
    out: Dict[str, Dict[str, Any]] = {}
    for value in values or []:
        mode, sep, spec = value.partition("=")
        mode, spec = mode.strip().lower(), spec.strip().lower()
        if not sep or mode not in MODES:
            raise ValueError(f"--cv must be MODE=loo or MODE=kfold:FOLDS: {value!r}")
        if mode in out:
            raise ValueError(f"--cv is given twice for {mode}.")
        method, _, folds = spec.partition(":")
        if method == "loo" and not folds:
            out[mode] = {"method": "loo"}
        elif method == "kfold" and folds.isdigit():
            out[mode] = {"method": "kfold", "folds": int(folds)}
        else:
            raise ValueError(f"--cv must be MODE=loo or MODE=kfold:FOLDS: {value!r}")
    return out


def _distinct(values: List[Any], name: str) -> List[Any]:
    if len(set(values)) != len(values):
        raise ValueError(f"{name} must be distinct: {values}")
    return values


def _rc_label(rc: Optional[float]) -> str:
    """Directory and key label of an RC value; the baseline has none."""
    return "baseline" if rc is None else f"rc{rc:g}"


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def code_changes_sha256(root: Path = Path(__file__).resolve().parent.parent) -> Optional[str]:
    """Return a SHA-256 of the uncommitted changes to src and scripts.

    The hash covers the diff of tracked files against HEAD and the content of
    untracked, not ignored files, so a resumed run can tell whether the code was
    edited again after the run started. It is None if there are no changes or
    root is not a Git checkout.
    """
    def git(*args: str) -> bytes:
        return subprocess.run(
            ["git", "-C", str(root), *args], capture_output=True, check=True,
        ).stdout

    try:
        diff = git("diff", "HEAD", "--binary", "--no-color", "--no-ext-diff",
                   "--", "src", "scripts")
        untracked = sorted(git("ls-files", "--others", "--exclude-standard", "-z",
                               "--", "src", "scripts").split(b"\0"))
    except (OSError, subprocess.CalledProcessError):
        return None
    untracked = [p for p in untracked if p]
    if not diff and not untracked:
        return None
    digest = hashlib.sha256(diff)
    for path in untracked:
        digest.update(b"\0" + path + b"\0" + _sha256(str(root / os.fsdecode(path))).encode())
    return digest.hexdigest()


def _run_environment() -> Dict[str, Any]:
    return {**_environment(), "code_changes_sha256": code_changes_sha256()}


def build_spec(args: argparse.Namespace) -> Dict[str, Any]:
    """Return the run settings that must stay identical when the run is resumed."""
    config_paths = args.configs or sorted(glob.glob("configs/soft_skills/*.yaml"))
    if not config_paths:
        raise ValueError("No config files found. Pass --configs explicitly.")
    strategies = [SelectionStrategy(s).value for s in (args.strategies or ALL_STRATEGIES)]
    return {
        "configs": [
            {"path": p, "sha256": _sha256(p)} for p in _distinct(list(config_paths), "Configs")
        ],
        "modes": _distinct([m.lower() for m in args.modes], "Modes"),
        "strategies": _distinct(strategies, "Strategies"),
        "seeds": None if args.seeds is None else _distinct(list(args.seeds), "Seeds"),
        "rc": None if args.rc is None else _distinct([float(r) for r in args.rc], "RC values"),
        "cv": parse_cv(args.cv),
        "include_baseline": bool(args.include_baseline),
        "save_user_logs": not args.no_user_logs,
        "jobs": int(args.jobs),
    }


def mode_config(path: str, mode: str, cv: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Load a configuration for one mode, with the CV override of that mode applied."""
    cfg = apply_mode(load_config(path), mode)
    if mode in cv:
        cfg["cv"] = {**(cfg.get("cv") or {}), **cv[mode]}
    return cfg


def build_tasks(spec: Dict[str, Any], run_dir: str) -> List[Task]:
    """Expand the run settings into one task per evaluation, validating every config.

    Each task holds the configuration of one evaluation: its mode, seed and RC are
    set, and its user logs go to <run_dir>/logs/<mode>/user_logs_strategies/
    seed<seed>/<rc label>/.
    """
    tasks: List[Task] = []
    seen_skills = set()
    for mode in spec["modes"]:
        for entry in spec["configs"]:
            base = mode_config(entry["path"], mode, spec["cv"])
            app = load_app_config(base)
            data = app.ssa_data if mode == "ssa" else app.dsa_data
            if not os.path.exists(data.input_path):
                raise ValueError(f"Input CSV path '{data.input_path}' does not exist.")
            skill = app.common_data.skill_name
            if (mode, skill) in seen_skills:
                raise ValueError(f"Each skill_name must appear once per mode: {skill}")
            seen_skills.add((mode, skill))
            seeds = spec["seeds"] if spec["seeds"] is not None else [app.cv.random_seed]
            rcs = spec["rc"] if spec["rc"] is not None else [app.thresholds.rc]
            for seed in seeds:
                conditions = [(None, BASELINE)] if spec["include_baseline"] else []
                conditions += [(rc, s) for rc in rcs for s in spec["strategies"]]
                for rc, strategy in conditions:
                    cfg = copy.deepcopy(base)
                    cfg["cv"] = {**(cfg.get("cv") or {}), "random_seed": seed}
                    if rc is not None:
                        cfg["thresholds"] = {**(cfg.get("thresholds") or {}), "RC": rc}
                    cfg["logging"] = {
                        **(cfg.get("logging") or {}),
                        "log_dir": os.path.join(run_dir, "logs"), "timestamped": False,
                    }
                    load_app_config(cfg)  # validate the seed and RC
                    key = f"{mode}/{skill}/seed{seed}/{_rc_label(rc)}/{strategy}"
                    tasks.append({
                        "key": key, "cfg": cfg, "strategy": strategy, "rc": rc,
                        "log_run_dir": os.path.join(f"seed{seed}", _rc_label(rc)),
                        "input_path": data.input_path, "config_path": entry["path"],
                    })
    return tasks


def _task_file(run_dir: str, key: str) -> str:
    return os.path.join(run_dir, "tasks", key.replace("/", "__") + ".json")


def _evaluate(task: Task, save_user_logs: bool) -> Dict[str, Any]:
    row = evaluate_strategy(task["cfg"], task["strategy"], save_user_logs, task["log_run_dir"])
    return {"task": task["key"], "rc": task["rc"], **row}


def _run(tasks: List[Task], jobs: int, save_user_logs: bool) -> Iterator[Tuple[Task, Dict]]:
    """Yield (task, row) as soon as each evaluation finishes."""
    if jobs == 1:
        for task in tasks:
            yield task, _evaluate(task, save_user_logs)
        return
    # One numerical thread per process avoids competing for the same cores.
    with ProcessPoolExecutor(
        max_workers=jobs, initializer=threadpool_limits, initargs=(1,)
    ) as pool:
        futures = {pool.submit(_evaluate, t, save_user_logs): t for t in tasks}
        try:
            for future in as_completed(futures):
                yield futures[future], future.result()
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise


def _write_json(path: str, data: Any) -> None:
    """Write JSON atomically, so an interrupted run never leaves a partial file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)
        f.write("\n")
    os.replace(tmp, path)


def load_results(run_dir: str, tasks: List[Task]) -> pd.DataFrame:
    """Return the saved rows of the finished tasks, in task order."""
    rows = []
    for task in tasks:
        path = _task_file(run_dir, task["key"])
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                rows.append({**json.load(f), "config_path": task["config_path"]})
    return pd.DataFrame(rows)


def summarize(results: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Summarize across seeds for each mode and RC value.

    The baseline rows of a mode are compared with the strategies at every RC value,
    so the loss tables of each RC use the same baseline. The tables of
    cmp_strategies.summarize_seeds get an "rc" column and are stacked.
    """
    tables: Dict[str, List[pd.DataFrame]] = {}
    adaptive = results[results["strategy"] != BASELINE]
    baseline = results[results["strategy"] == BASELINE]
    for (mode, rc), group in adaptive.groupby(["mode", "rc"], sort=False):
        data = pd.concat([baseline[baseline["mode"] == mode], group], ignore_index=True)
        for name, table in summarize_seeds(data).items():
            tables.setdefault(name, []).append(table.assign(rc=rc))
    return {
        name: pd.concat(parts, ignore_index=True).pipe(
            lambda t: t[["rc", *[c for c in t.columns if c != "rc"]]]
        )
        for name, parts in tables.items()
    }


def start_or_resume(args: argparse.Namespace) -> Tuple[str, Dict[str, Any]]:
    """Return the run directory and settings of a new or resumed run.

    Raises
    ------
    ValueError
        If a resumed run's configs, input data, code revision or settings differ
        from those it was started with.
    """
    if args.resume is None:
        spec = build_spec(args)
        run_dir = os.path.join(args.outdir, reserve_run_id([args.outdir]))
        spec["environment"] = _run_environment()
        _write_json(os.path.join(run_dir, SPEC_FILE), spec)
        return run_dir, spec

    run_dir = args.resume
    with open(os.path.join(run_dir, SPEC_FILE), encoding="utf-8") as f:
        spec = json.load(f)
    given = {
        name: getattr(args, name) for name in
        ("configs", "modes", "strategies", "seeds", "rc", "cv")
        if getattr(args, name) is not None
    }
    if given or args.include_baseline or args.no_user_logs:
        raise ValueError("A resumed run takes its settings from run_spec.json; "
                         "pass only --resume (and optionally --jobs).")
    for entry in spec["configs"]:
        if _sha256(entry["path"]) != entry["sha256"]:
            raise ValueError(f"Config changed since the run started: {entry['path']}")
    environment = _run_environment()
    for name in ("git_commit", "git_uncommitted_code_changes", "code_changes_sha256",
                 "packages"):
        # Runs saved before code_changes_sha256 was recorded match a clean tree only.
        if environment[name] != spec["environment"].get(name):
            raise ValueError(f"{name} differs from the run's: cannot resume.")
    if args.jobs is not None:
        spec = {**spec, "jobs": int(args.jobs)}
    return run_dir, spec


def run(args: argparse.Namespace) -> pd.DataFrame:
    """Run (or resume) the grid and return one row per finished evaluation."""
    run_dir, spec = start_or_resume(args)
    if spec["jobs"] < 1:
        raise ValueError(f"jobs must be >= 1: {spec['jobs']}")
    tasks = build_tasks(spec, run_dir)

    # Input data must not change between the start and a resumption.
    inputs = {t["input_path"]: None for t in tasks}
    hashes_path = os.path.join(run_dir, "input_sha256.json")
    hashes = {p: _sha256(p) for p in inputs}
    if os.path.exists(hashes_path):
        with open(hashes_path, encoding="utf-8") as f:
            if json.load(f) != hashes:
                raise ValueError("Input data changed since the run started: cannot resume.")
    else:
        _write_json(hashes_path, hashes)
        for mode in spec["modes"]:
            for entry in spec["configs"]:
                cfg = mode_config(entry["path"], mode, spec["cv"])
                skill = load_app_config(cfg).common_data.skill_name
                save_run_config(cfg, os.path.join(run_dir, "configs"), f"{mode}_{skill}.yaml")

    pending = [t for t in tasks if not os.path.exists(_task_file(run_dir, t["key"]))]
    print(f"Run directory: {run_dir}")
    print(f"{len(tasks) - len(pending)} of {len(tasks)} evaluations already finished; "
          f"running {len(pending)}.")
    if spec["jobs"] > 1:
        print(f"Running {spec['jobs']} evaluations in parallel: computation times are "
              "not comparable between strategies.")

    # A task's user log is written before its result, so a task without a result
    # is rerun and overwrites any partial log.
    for done, (task, row) in enumerate(_run(pending, spec["jobs"], spec["save_user_logs"]), 1):
        _write_json(_task_file(run_dir, task["key"]), {**row, "jobs": spec["jobs"]})
        load_results(run_dir, tasks).to_csv(os.path.join(run_dir, RESULTS_FILE), index=False)
        print(f"[{done}/{len(pending)}] finished: {task['key']}", flush=True)

    results = load_results(run_dir, tasks)
    results.to_csv(os.path.join(run_dir, RESULTS_FILE), index=False)
    if len(results) == len(tasks):
        for name, table in summarize(results).items():
            table.to_csv(os.path.join(run_dir, f"seed_summary_{name}.csv"), index=False)
        print(f"All {len(tasks)} evaluations finished. Results: {run_dir}")
    return results


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--configs", nargs="+", default=None,
                   help="Skill config files (default: configs/soft_skills/*.yaml)")
    p.add_argument("--modes", nargs="+", choices=MODES, default=None,
                   help="Modes to run, for example: --modes ssa dsa")
    p.add_argument("--strategies", nargs="+", default=None,
                   help="Strategies to compare (default: all implemented strategies)")
    p.add_argument("--seeds", nargs="+", type=int, default=None,
                   help="Random seeds (default: the configured seed)")
    p.add_argument("--rc", nargs="+", type=float, default=None,
                   help="RC thresholds (default: the configured RC)")
    p.add_argument("--cv", nargs="+", default=None,
                   help="CV per mode, overriding the config: MODE=loo or MODE=kfold:FOLDS")
    p.add_argument("--include_baseline", action="store_true",
                   help="Also evaluate the full-item baseline, once per mode, skill and seed")
    p.add_argument("--jobs", type=int, default=None,
                   help="Number of parallel processes (default 1; use 1 to compare times)")
    p.add_argument("--outdir", default="outputs/results/experiment_grid")
    p.add_argument("--no_user_logs", action="store_true")
    p.add_argument("--resume", default=None, metavar="RUN_DIR",
                   help="Resume an interrupted run with the settings it was started with")
    args = p.parse_args(argv)
    if args.resume is None:
        if args.modes is None:
            p.error("--modes is required unless --resume is given.")
        args.jobs = 1 if args.jobs is None else args.jobs
    return args


if __name__ == "__main__":
    run(parse_args())
