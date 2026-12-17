"""Unit tests for the random seed of the predictive models in simulations.

Copyright (c) 2026 Yuta Wakui
Licensed under the MIT License.
"""

from pathlib import Path

import pandas as pd
import pytest
import yaml

from adaptive_self_assessment.components import predictor
from adaptive_self_assessment.simulation.adaptive_dsa import run_dsa_simulation
from adaptive_self_assessment.simulation.adaptive_ssa import run_ssa_simulation
from adaptive_self_assessment.simulation.metrics import TIME_COLS
from adaptive_self_assessment.simulation.non_adaptive_dsa import (
    run_non_adaptive_dsa_simulation,
)
from adaptive_self_assessment.simulation.non_adaptive_ssa import (
    run_non_adaptive_ssa_simulation,
)


def _run(simulate, mode, seed):
    cfg = yaml.safe_load(Path("configs/config.yaml").read_text(encoding="utf-8"))
    cfg["mode"] = mode
    cfg["cv"]["random_seed"] = seed
    for kind in ("item_model", "overall_model"):
        cfg["model"][kind] = {"type": "random_forest", "params": {"n_estimators": 5}}
    df = pd.read_csv(cfg["data"][mode]["input_path"])
    return simulate(df.iloc[:80], df.iloc[80:83], cfg)[1]


@pytest.mark.parametrize("simulate, mode", [
    (run_ssa_simulation, "ssa"), (run_dsa_simulation, "dsa"),
    (run_non_adaptive_ssa_simulation, "ssa"), (run_non_adaptive_dsa_simulation, "dsa"),
])
def test_random_forest_uses_the_configured_seed(simulate, mode, monkeypatch):
    seeds = []
    build = predictor._build_model

    def spy(**kwargs):
        model = build(**kwargs)
        seeds.append(model.named_steps["clf"].random_state)
        return model

    monkeypatch.setattr(predictor, "_build_model", spy)
    first = _run(simulate, mode, 7).drop(columns=["response_time", *TIME_COLS])
    assert set(seeds) == {7}
    second = _run(simulate, mode, 7).drop(columns=["response_time", *TIME_COLS])
    pd.testing.assert_frame_equal(first, second)
