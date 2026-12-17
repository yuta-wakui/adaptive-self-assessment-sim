"""Unit tests for imputation accuracy and computation time metrics.

Copyright (c) 2026 Yuta Wakui
Licensed under the MIT License.
"""

from pathlib import Path

import pandas as pd
import pytest
import yaml

from adaptive_self_assessment.simulation import (
    run_dsa_simulation,
    run_non_adaptive_dsa_simulation,
    run_non_adaptive_ssa_simulation,
    run_ssa_simulation,
)
from adaptive_self_assessment.simulation.metrics import (
    TIME_COLS,
    summarize_fold_totals,
    summarize_log_stats,
)


def _logs(counts, accuracies):
    return pd.DataFrame({
        "num_answered_questions": [10 - n for n in counts],
        "num_complemented_questions": counts,
        "complement_accuracy": accuracies,
        "response_time": [1.0] * len(counts),
    })


def test_pooled_accuracy_weights_imputed_responses_equally():
    stats = summarize_log_stats(_logs([1, 9, 0], [0.0, 1.0, None]), 10)
    assert stats["avg_complement_accuracy"] == 0.5
    assert stats["pooled_complement_accuracy"] == 0.9
    assert (stats["num_complemented_correct"], stats["num_complemented_total"]) == (9, 10)


def test_pooled_accuracy_is_undefined_without_imputation():
    stats = summarize_log_stats(_logs([0, 0], [None, None]), 10)
    assert stats["pooled_complement_accuracy"] is None
    assert stats["num_complemented_total"] == 0
    assert summarize_fold_totals(pd.DataFrame([stats]))["pooled_complement_accuracy"] is None


def test_pooled_accuracy_across_folds_uses_counts():
    folds = pd.DataFrame([
        summarize_log_stats(_logs([1], [0.0]), 10),
        summarize_log_stats(_logs([3], [2 / 3]), 10),
    ])
    assert summarize_fold_totals(folds)["pooled_complement_accuracy"] == 0.5


@pytest.mark.parametrize("simulate, mode", [
    (run_ssa_simulation, "ssa"), (run_dsa_simulation, "dsa"),
    (run_non_adaptive_ssa_simulation, "ssa"), (run_non_adaptive_dsa_simulation, "dsa"),
])
def test_times_are_separated(simulate, mode):
    cfg = yaml.safe_load(Path("configs/config.yaml").read_text(encoding="utf-8"))
    cfg["mode"] = mode
    df = pd.read_csv(cfg["data"][mode]["input_path"])
    # The same respondent twice: every model is already fitted the second time.
    cfg["question_selection"]["strategy"] = "rubric_based_maxrev"
    result, logs = simulate(df.iloc[:80], df.iloc[[80, 80]], cfg)

    assert logs["fit_time"].iloc[0] > 0
    assert logs["fit_time"].iloc[1] == 0
    assert (logs[list(TIME_COLS)] >= 0).all().all()
    assert logs[list(TIME_COLS)].sum(axis=1).tolist() == pytest.approx(
        logs["response_time"].tolist()
    )
    adaptive = simulate in (run_ssa_simulation, run_dsa_simulation)
    assert (logs["selection_time"] > 0).all() == adaptive
    assert ("selection_preparation_time" in result) == adaptive
    for col in TIME_COLS:
        assert result[f"avg_{col}"] == pytest.approx(logs[col].mean())
