"""Check question selection for every strategy in SSA and DSA on the sample data.

For one train/test split per mode, this checks that
1. every question is chosen from the items that are neither answered nor
   imputed, the selector's known items are the answered and imputed items, and
   the chosen items are those logged as answered;
2. changing the true values of the items a respondent never answered changes
   neither the questions, the imputed values, the prediction nor its confidence.

Usage (from anywhere):  python scripts/verification/check_selection.py
Exits with status 1 if a check fails.
"""
import copy
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "src")]

from helpers import load_config  # noqa: E402
from adaptive_self_assessment.components.selector import SelectionStrategy  # noqa: E402
from adaptive_self_assessment.simulation import adaptive_dsa, adaptive_ssa  # noqa: E402

MODES = {
    "ssa": (adaptive_ssa, "run_ssa_simulation", "item_cols"),
    "dsa": (adaptive_dsa, "run_dsa_simulation", "current_item_cols"),
}
NUM_TEST = 8


def run_recorded(module, name, train, test, cfg):
    """Run a simulation and record each selector call per respondent."""
    calls = []
    original = module.QuestionSelector

    class Recording(original):
        count = 0

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            Recording.count += 1
            self.number = Recording.count

        def select(self, C, A=None, *, known=None, past=None):
            picked = super().select(C, A, known=known, past=past)
            calls.append((self.number, set(C), set(A or []), picked))
            return picked

    module.QuestionSelector = Recording
    try:
        _, logs = getattr(module, name)(train, test, cfg, fold=0)
    finally:
        module.QuestionSelector = original
    by_respondent = {}
    for number, C, A, picked in calls:
        by_respondent.setdefault(number, []).append((C, A, picked))
    return logs, list(by_respondent.values())


def selection_problems(logs, steps_per_respondent, items):
    problems = []
    if len(steps_per_respondent) != len(logs):
        return ["one selector per respondent expected"]
    for steps, (_, log) in zip(steps_per_respondent, logs.iterrows()):
        imputed = {c[0] for c in log["complemented_items"]}
        if [picked for _, _, picked in steps] != log["answered_items"]:
            problems.append(f"user {log['user_id']}: picks differ from the log")
        previous = set()
        for i, (C, A, picked) in enumerate(steps):
            answered = set(log["answered_items"][:i])
            ok = (C.isdisjoint(A) and C | A == set(items) and picked in C
                  and answered <= A and A - answered <= imputed and previous <= A)
            if not ok:
                problems.append(f"user {log['user_id']} step {i}: wrong candidate set")
            previous = A | {picked}
    return problems


def change_unanswered_values(test, logs, items, df):
    """Replace the true value of every never-answered item by another valid value."""
    changed = test.copy()
    for idx, (_, log) in zip(test.index, logs.iterrows()):
        for item in set(items) - set(log["answered_items"]):
            values = sorted(df[item].unique())
            current = changed.loc[idx, item]
            changed.loc[idx, item] = values[(values.index(current) + 1) % len(values)]
    return changed


def main():
    failures = []
    for mode, (module, name, item_key) in MODES.items():
        base = load_config()
        base["mode"] = mode
        df = pd.read_csv(base["data"][mode]["input_path"])
        train, test = train_test_split(df, test_size=0.2, random_state=42, shuffle=True)
        test = test.head(NUM_TEST)
        items = base["data"][mode][item_key]
        for strategy in SelectionStrategy:
            cfg = copy.deepcopy(base)
            cfg["question_selection"]["strategy"] = strategy.value
            logs, steps = run_recorded(module, name, train, test, cfg)
            problems = selection_problems(logs, steps, items)

            changed = change_unanswered_values(test, logs, items, df)
            num_changed = int((changed[items] != test[items]).to_numpy().sum())
            _, changed_logs = getattr(module, name)(train, changed, cfg, fold=0)
            for col in ("answered_items", "predicted_ra", "confidence"):
                if logs[col].tolist() != changed_logs[col].tolist():
                    problems.append(f"{col} depends on unanswered true values")
            imputed = [[c[:3] for c in row] for row in logs["complemented_items"]]
            imputed_changed = [[c[:3] for c in row] for row in changed_logs["complemented_items"]]
            if imputed != imputed_changed:
                problems.append("imputed values depend on unanswered true values")

            status = "ok" if not problems else "FAIL"
            print(f"{mode} {strategy.value}: imputed={int(logs['num_complemented_questions'].sum())}"
                  f" changed_values={num_changed} {status}", flush=True)
            failures += [(mode, strategy.value, p) for p in problems]
    print("failures:", failures)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
