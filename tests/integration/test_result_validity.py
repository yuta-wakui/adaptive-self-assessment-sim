"""Check simulation results against independent recalculations from the raw data.

Respondent logs are replayed with separately fitted scikit-learn models, so that an
error in imputation, thresholds, features or recorded values changes the expected result.

Copyright (c) 2026 Yuta Wakui
Licensed under the MIT License.
"""

from pathlib import Path

import pandas as pd
import pytest
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from adaptive_self_assessment.simulation import (
    experiment,
    run_dsa_simulation,
    run_non_adaptive_dsa_simulation,
    run_non_adaptive_ssa_simulation,
    run_ssa_simulation,
)

ROOT = Path(__file__).resolve().parents[2]
RC, RI = 0.75, 0.9


def _config(mode):
    cfg = yaml.safe_load((ROOT / "configs/config.yaml").read_text(encoding="utf-8"))
    cfg["mode"] = mode
    cfg["thresholds"].update(RC=RC, RI=RI)
    cfg["question_selection"]["strategy"] = "random"
    # The reference fits every class; the rare-class rule is tested separately.
    cfg["data"]["common"].pop("min_class_ratio", None)
    data = cfg["data"][mode]
    data["input_path"] = str(ROOT / data["input_path"])
    if mode == "ssa":
        return cfg, data["item_cols"], data["overall_col"], []
    past = [data["past_overall_col"], *data["past_item_cols"]]
    return cfg, data["current_item_cols"], data["current_overall_col"], past


class _Reference:
    """Predict from training data with models fitted independently of the package."""

    def __init__(self, train_df):
        self.train_df = train_df
        self.models = {}

    def predict(self, target, features):
        """Return the most probable class and its probability."""
        if self.train_df[target].nunique() == 1:
            return int(self.train_df[target].iloc[0]), 0.0
        cols = tuple(features)
        if (target, cols) not in self.models:
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
            self.models[target, cols] = model.fit(
                self.train_df[list(cols)], self.train_df[target]
            )
        model = self.models[target, cols]
        proba = model.predict_proba(pd.DataFrame([features]))[0]
        return max(zip(map(int, model.classes_), proba), key=lambda pair: pair[1])


@pytest.fixture(scope="module", params=["ssa", "dsa"])
def run(request):
    mode = request.param
    cfg, items, overall, past = _config(mode)
    df = pd.read_csv(cfg["data"][mode]["input_path"]).sample(frac=1, random_state=0)
    train_df, test_df = df.iloc[:80], df.iloc[80:90]
    simulate = run_ssa_simulation if mode == "ssa" else run_dsa_simulation
    result, logs = simulate(train_df, test_df, cfg)
    return cfg, items, overall, past, train_df, test_df, result, logs


def test_adaptive_run_matches_an_independent_replay(run):
    _, items, overall, past, train_df, test_df, _, logs = run
    reference = _Reference(train_df)

    for (_, user), log in zip(test_df.iterrows(), logs.itertuples()):
        history = {c: int(user[c]) for c in past}
        known, expected = {}, []
        for asked in log.answered_items:
            assert asked not in known
            known[asked] = int(user[asked])
            # All items are judged on the same information before any is imputed.
            available = dict(known)
            for item in items:
                if item in available:
                    continue
                features = {
                    **history, **{c: available[c] for c in items if c in available}
                }
                value, confidence = reference.predict(item, features)
                if confidence >= RC:
                    known[item] = value
                    expected.append((item, value, confidence, int(user[item])))
        assert set(known) == set(items)

        assert [c[:2] + c[3:] for c in log.complemented_items] == [
            c[:2] + c[3:] for c in expected
        ]
        assert [c[2] for c in log.complemented_items] == pytest.approx(
            [c[2] for c in expected]
        )

        value, confidence = reference.predict(
            overall, {**history, **{c: known[c] for c in items}}
        )
        assert log.predicted_ra == value
        assert log.confidence == pytest.approx(confidence)


def test_replayed_run_covers_the_relevant_cases(run):
    """The comparison above is only informative if both kinds of outcome occur."""
    logs = run[-1]
    imputed = [c for row in logs["complemented_items"] for c in row]
    assert {c[1] == c[3] for c in imputed} == {True, False}
    assert (logs["num_answered_questions"] > 1).any()


def test_logs_and_summary_match_the_raw_data(run):
    _, items, overall, _, _, test_df, result, logs = run
    assert logs["actual_ra"].tolist() == test_df[overall].tolist()
    assert (logs["correct"] == (logs["predicted_ra"] == logs["actual_ra"])).all()
    assert (logs["is_confident"] == (logs["confidence"] >= RI)).all()

    imputed = [c for row in logs["complemented_items"] for c in row]
    assert result["pooled_complement_accuracy"] == pytest.approx(
        sum(c[1] == c[3] for c in imputed) / len(imputed)
    )
    assert result["reduction_rate"] == pytest.approx(
        len(imputed) / (len(items) * len(logs))
    )
    assert result["accuracy_all"] == pytest.approx(
        (logs["predicted_ra"].to_numpy() == test_df[overall].to_numpy()).mean()
    )
    assert result["coverage_over_threshold"] == pytest.approx(
        (logs["confidence"] >= RI).mean()
    )


@pytest.mark.parametrize("mode", ["ssa", "dsa"])
def test_baseline_uses_every_actual_response(mode):
    cfg, items, overall, past = _config(mode)
    df = pd.read_csv(cfg["data"][mode]["input_path"]).sample(frac=1, random_state=0)
    train_df, test_df = df.iloc[:80], df.iloc[80:]
    simulate = (
        run_non_adaptive_ssa_simulation if mode == "ssa"
        else run_non_adaptive_dsa_simulation
    )
    _, logs = simulate(train_df, test_df, cfg)

    reference = _Reference(train_df)
    for (_, user), log in zip(test_df.iterrows(), logs.itertuples()):
        value, confidence = reference.predict(
            overall, {c: int(user[c]) for c in [*past, *items]}
        )
        assert log.predicted_ra == value
        assert log.confidence == pytest.approx(confidence)
        assert log.is_confident == (confidence >= RI)
        assert log.actual_ra == user[overall]


@pytest.mark.parametrize("adaptive", [True, False])
@pytest.mark.parametrize("mode", ["ssa", "dsa"])
@pytest.mark.parametrize("method", ["kfold", "loo"])
def test_no_respondent_is_in_both_training_and_test_data(
    mode, method, adaptive, monkeypatch
):
    cfg = _config(mode)[0]
    cfg["cv"].update(method=method, folds=5)
    if mode == "dsa":
        cfg["cv"]["stratified"] = False  # one sample class has two respondents
    seen = []

    def record(train_df, test_df, cfg, fold):
        seen.append((fold, set(train_df["user_id"]), set(test_df["user_id"])))
        return {}, test_df

    name = f"run_{'' if adaptive else 'non_adaptive_'}{mode}_simulation"
    monkeypatch.setattr(experiment, name, record)
    data = experiment.load_experiment(cfg)
    experiment.run_cross_validation(data, cfg, adaptive=adaptive)

    everyone = set(data.df["user_id"])
    assert [fold for fold, *_ in seen] == list(range(5 if method == "kfold" else 100))
    assert all(train == everyone - test for _, train, test in seen)
    # Every respondent is tested exactly once.
    assert sum(len(test) for *_, test in seen) == len(everyone)
    assert set().union(*(test for *_, test in seen)) == everyone
