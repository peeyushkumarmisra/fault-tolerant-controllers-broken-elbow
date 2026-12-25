"""
test_retrace.py
What:  Checks the retrace benchmark with known answers, then flies every controller through all
       three snaps. The scores are for comparing, so there is no pass mark for them.
Core:  none
Shell: the tests
"""

from functools import cache

import numpy as np
import pytest

from arena.quick_sim import CONTROLLERS, SNAPS
from controllers.mpc.test_mpc import needs_cpp
from controllers.shared.arm import PARAMS_FILE, load_params
from evaluation.retrace import best_step, fly_one, rescue_links, to_table
from evaluation.scores import worst_stray
from evaluation.test_scores import Limp

PARAMS = load_params()["fixed"]
RULES = PARAMS["scoring"]
REALISTIC_NM = 100
ELBOW, HAND = np.array([0.6, 0.0, 0.8]), np.array([1.4, 0.0, 0.8])
BACK = np.array([-1.0, 0.0, 0.0])


def slide(sideways: float) -> np.ndarray:
    """Purpose: link 2 slides back 1 m along its line, and up to `sideways` m off it."""
    share = np.linspace(0, 1, 101)[:, None]
    move = share * BACK + np.sin(np.pi * share) * np.array([0.0, sideways, 0.0])
    return np.stack([ELBOW + move, HAND + move], axis=1)


def test_known_answers():
    """Purpose: a perfect slide scores 0, and leaving the line in 3D scores exactly that much."""
    assert worst_stray(slide(0.0)) == (pytest.approx(0.0, abs=1e-12), True)
    assert worst_stray(slide(0.1)) == (pytest.approx(0.1), True)


def test_no_safe_circle():
    """Purpose: straying counts right beside the shoulder too."""
    near = slide(0.1) - np.array([0.9, 0.0, 0.8])
    assert worst_stray(near)[0] == pytest.approx(0.1)


def test_pushing_forward_and_never_coming_back():
    """Purpose: the space beyond the old hand is not link 2's, and such a run is marked."""
    pushed = np.stack([[ELBOW, HAND], [ELBOW - 0.3 * BACK, HAND - 0.3 * BACK]])
    gap, came_back = worst_stray(pushed)
    assert gap == pytest.approx(0.3)
    assert not came_back


def test_table_has_average_best_and_worst():
    """Purpose: the smallest average comes first, and a hand that never came back gets a star."""
    rows = {"pid": [(0.3, True)] * 3, "smc": [(0.01, True), (0.02, False), (0.06, True)]}
    lines = to_table(rows).splitlines()
    assert lines[2] == "| smc | 1.0 | 2.0* | 6.0 | 3.0 | 1.0 | 6.0 |"
    assert lines[3].startswith("| pid |")


def test_torque_score_stops_when_more_torque_does_not_help():
    """Purpose: PKM's rule. Three the same: stop, and keep the lowest of them."""
    steps = [(100, 45.0), (200, 30.0), (400, 11.2), (800, 11.2)]
    assert best_step(steps, RULES) == (400, 11.2, False)
    assert best_step([*steps, (1600, 11.2)], RULES) == (400, 11.2, True)
    # the closest one still counts if more torque made it worse
    assert best_step([(100, 9.0), (200, 20.0), (400, 20.0), (800, 20.0)], RULES) == (
        100,
        9.0,
        True,
    )


def test_torque_score_stops_under_the_target():
    """Purpose: the smallest torque that gets there is the score."""
    assert best_step([(100, 9.0), (200, 0.4)], RULES) == (200, 0.4, True)


def test_everyone_gets_the_same_realistic_motor():
    """Purpose: the realistic score is only fair, and only comparable, at 100 N m."""
    assert PARAMS["arm"]["max_torque_nm"] == REALISTIC_NM


@cache
def dropped(snap: str) -> float:
    """Purpose: the stray in m of an arm that gives up at the snap."""
    return worst_stray(rescue_links(Limp(), snap))[0]


@needs_cpp
@pytest.mark.parametrize("snap", SNAPS)
@pytest.mark.parametrize("name", CONTROLLERS)
def test_every_rescue_beats_giving_up(name, snap):
    """Purpose: flies the whole benchmark. A rescue that loses to doing nothing is broken."""
    result = fly_one((name, snap, PARAMS_FILE))
    if result is None:
        pytest.skip(f"{name} is not trained yet")
    assert result[0] < dropped(snap)
