"""Unit tests for run directories and the protection of earlier outputs.

Copyright (c) 2026 Yuta Wakui
Licensed under the MIT License.
"""

from datetime import datetime

import pytest

from adaptive_self_assessment.simulation import experiment
from adaptive_self_assessment.simulation.experiment import (
    require_new_files,
    reserve_run_id,
    run_config_paths,
)


@pytest.fixture
def frozen_clock(monkeypatch):
    """Make every run start in the same second."""
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 1, 2, 3, 4, 5)
    monkeypatch.setattr(experiment, "datetime", Clock)


def test_runs_in_the_same_second_get_separate_directories(tmp_path, frozen_clock):
    results, logs = tmp_path / "results", tmp_path / "logs"
    assert reserve_run_id([results, logs]) == "20260102_030405"
    assert reserve_run_id([results, logs]) == "20260102_030405_2"
    assert reserve_run_id([results]) == "20260102_030405_3"
    assert sorted(p.name for p in logs.iterdir()) == ["20260102_030405", "20260102_030405_2"]


def test_a_clash_under_any_parent_moves_every_directory(tmp_path, frozen_clock):
    results, logs = tmp_path / "results", tmp_path / "logs"
    (logs / "20260102_030405").mkdir(parents=True)
    assert reserve_run_id([results, logs]) == "20260102_030405_2"
    # The directory created under results before the clash was found is removed.
    assert [p.name for p in results.iterdir()] == ["20260102_030405_2"]


def test_existing_outputs_stop_the_run(tmp_path):
    new, old = tmp_path / "new.csv", tmp_path / "old.csv"
    old.write_text("x")
    require_new_files([str(new)])
    with pytest.raises(FileExistsError, match="old.csv"):
        require_new_files([str(new), str(old)])


def test_run_config_paths_cover_the_environment_file(tmp_path):
    assert run_config_paths(str(tmp_path), "a_config.yaml") == [
        str(tmp_path / "a_config.yaml"), str(tmp_path / "a_config_environment.json"),
    ]


def test_a_parent_that_is_a_file_raises_instead_of_retrying(tmp_path, frozen_clock):
    parent = tmp_path / "results.csv"
    parent.write_text("not a directory")
    with pytest.raises(FileExistsError):
        reserve_run_id([tmp_path / "logs", parent])
    assert parent.read_text() == "not a directory"
