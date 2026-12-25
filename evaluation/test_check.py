"""
test_check.py
What:  Checks the comparison with made-up runs in a temporary folder. Nothing is flown.
Core:  none
Shell: the tests
"""

import os
import sys
from datetime import datetime, timedelta

import numpy as np
import pytest
import yaml

from arena.quick_sim import COLUMNS, SNAPS, save_run
from controllers.shared.arm import PARAMS_FILE, Arm, load_params, load_urdf
from evaluation import check
from evaluation.scores import AT, worst_stray

PARAMS = load_params()
START, SWUNG, BEFORE = np.zeros(4), np.array([0.5, 0.0, 0.0, 0.0]), np.array([2.0, 1.0, 0.0, 0.0])
HOUR = timedelta(hours=1)


def make_log() -> np.ndarray:
    """Purpose: 1 s before the snap in another pose, then a full run where the base swings."""
    time = np.arange(PARAMS["fixed"]["scenarios"]["after_snap_s"] + 2)
    log = np.zeros((len(time), len(COLUMNS)))
    log[:, AT["time"]], log[1:, AT["elbow_failed"]] = time, 1
    log[:, AT["q_base"] : AT["q_base"] + 4] = [BEFORE, START, *[SWUNG] * (len(time) - 2)]
    return log


@pytest.fixture
def show(tmp_path, monkeypatch, capsys):
    """Purpose: runs the real command on tmp_path, with params.yaml saved an hour ago."""
    arm = Arm(PARAMS, load_urdf())
    stray = check.CM * worst_stray([arm.link2(START), arm.link2(SWUNG)])[0]
    params, expected = tmp_path / "params.yaml", tmp_path / "expected.yaml"
    params.write_text(PARAMS_FILE.read_text())
    hour_ago = (datetime.now() - HOUR).timestamp()
    os.utime(params, (hour_ago, hour_ago))
    book = {"max_torque_nm": 100.0, "worst_stray_cm": dict.fromkeys(SNAPS, stray)}
    expected.write_text(yaml.safe_dump({"smc": book}))
    monkeypatch.setattr(check, "PARAMS_FILE", params)
    monkeypatch.setattr(check, "EXPECTED_FILE", expected)
    monkeypatch.setattr(check, "RUNS", tmp_path / "elbow_failure")

    def run(*options, controller="smc") -> dict:
        monkeypatch.setattr(sys, "argv", ["check", "--controller", controller, *options])
        check.main()
        lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("| ")]
        cells = [[cell.strip() for cell in line.strip("|").split("|")] for line in lines]
        return {row[0]: row[1:] for row in cells[1:]}

    return run


def save(folder, snap, simulator="gazebo", controller="smc", log=None):
    """Purpose: one saved run. Returns its folder."""
    log = make_log() if log is None else log
    return save_run(log, controller, "elbow_failure", snap, simulator, folder)


def test_matching_runs(show, tmp_path):
    """Purpose: the same stray gives no difference, and only rows after the snap count."""
    for snap in SNAPS:
        save(tmp_path, snap)
    rows = show()
    assert list(rows) == [*SNAPS, "average"]
    assert all(row[2:4] == ["+0.0", "gazebo"] for row in rows.values())
    assert rows["edge"][1] == rows["edge"][0] + "*"
    assert list(show("--snap", "centre")) == ["centre"]


def test_missing_run(show, tmp_path):
    """Purpose: a missing run stays empty instead of borrowing the expected number."""
    save(tmp_path, "edge")
    rows = show()
    assert rows["centre"][1:3] == ["not run yet", "-"]
    assert "average" not in rows


def test_old_run(show, tmp_path):
    """Purpose: a run made before params.yaml changed is marked, a newer one is not."""
    about = save(tmp_path, "edge") / "meta.json"
    made = (datetime.now() - 2 * HOUR).isoformat(timespec="seconds")
    text = about.read_text()
    about.write_text(text.replace(yaml.safe_load(text)["made"], made))
    save(tmp_path, "centre")
    rows = show()
    assert rows["edge"][-1] == f"{made} (old run)"
    assert "old" not in rows["centre"][-1]


def test_mixed_simulators_get_no_average(show, tmp_path):
    """Purpose: Gazebo and quick runs never end up in one average."""
    for snap, simulator in zip(SNAPS, ("gazebo", "quick", "gazebo"), strict=True):
        save(tmp_path, snap, simulator)
    assert list(show()) == list(SNAPS)


def test_broken_logs(show, tmp_path):
    """Purpose: a log that is short, empty or cut off is named, and never crashes the check."""
    save(tmp_path, "edge", log=make_log()[:5])
    (save(tmp_path, "crossing") / "timeseries.csv").write_text("")
    (save(tmp_path, "centre") / "timeseries.csv").write_text(",".join(COLUMNS) + "\n0,1\n0,")
    assert [row[1] for row in show().values()] == ["unfinished run"] * len(SNAPS)


def test_no_expected_numbers(show, tmp_path):
    """Purpose: other controllers are still measured."""
    save(tmp_path, "edge", controller="pid")
    row = show(controller="pid")["edge"]
    assert row[0] == row[2] == "-"
    assert row[1].endswith("*")
