"""
test_retrace.py
What:  Checks the retrace comparison with known answers, then flies every controller through all
       three snaps and checks that link 2 goes back along the line it lay on.
Core:  none
Shell: the tests
"""

import numpy as np
import pytest

from arena.quick_sim import CONTROLLERS, SNAPS
from controllers.mpc.test_mpc import needs_cpp
from controllers.shared.arm import load_params
from evaluation.retrace import fly_one, rescue_links, to_table, worst_stray
from evaluation.test_scores import Limp

# PROVISIONAL pass mark: half of link 2's thickness. What the motors can reach is not known yet
PASS_MARK = load_params()["fixed"]["arm"]["link_radius_m"]
ELBOW, HAND = np.array([0.6, 0.0, 0.8]), np.array([1.4, 0.0, 0.8])
BACK = np.array([-1.0, 0.0, 0.0])
WHOLE_LINK = 9


def slide(sideways: float) -> np.ndarray:
    """Purpose: link 2 slides back 1 m along its line, and up to `sideways` m off it."""
    share = np.linspace(0, 1, 101)[:, None]
    move = share * BACK + np.sin(np.pi * share) * np.array([0.0, sideways, 0.0])
    return np.stack([ELBOW + move, HAND + move], axis=1)


@pytest.mark.parametrize("points", [1, WHOLE_LINK])
def test_known_answers(points):
    """Purpose: a perfect slide scores 0, and leaving the line in 3D scores exactly that much."""
    assert worst_stray(slide(0.0), points) == (pytest.approx(0.0, abs=1e-12), True)
    assert worst_stray(slide(0.1), points) == (pytest.approx(0.1), True)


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


def test_whole_link_sees_a_turning_link():
    """Purpose: a hand on the line is not enough when the whole link is scored."""
    turned = np.stack([[ELBOW, HAND], [HAND + [0.0, 0.8, 0.0], HAND]])
    assert worst_stray(turned, 1)[0] == pytest.approx(0.0)
    assert worst_stray(turned, WHOLE_LINK)[0] == pytest.approx(0.8)


def test_table_has_average_best_and_worst():
    """Purpose: the smallest average comes first, and a hand that never came back gets a star."""
    rows = {"pid": [(0.3, True)] * 3, "smc": [(0.01, True), (0.02, False), (0.06, True)]}
    lines = to_table(rows).splitlines()
    assert lines[2] == "| smc | 1.0 | 2.0* | 6.0 | 3.0 | 1.0 | 6.0 |"
    assert lines[3].startswith("| pid |")


@needs_cpp
@pytest.mark.parametrize("snap", SNAPS)
def test_a_falling_link_is_far_worse(snap):
    """Purpose: giving up must score worse than any try, or the comparison means nothing."""
    assert worst_stray(rescue_links(Limp(), snap))[0] > fly_one(("smc", snap))[0]


@needs_cpp
@pytest.mark.parametrize("snap", SNAPS)
@pytest.mark.parametrize("name", CONTROLLERS)
def test_link2_retraces_its_old_line(name, snap):
    """Purpose: the headline idea. Link 2 goes back along the exact line where it lay."""
    result = fly_one((name, snap))
    if result is None:
        pytest.skip(f"{name} is not trained yet")
    gap, came_back = result
    assert came_back, f"{name} at {snap}: the hand never slid back the full length of link 2"
    assert gap <= PASS_MARK, f"{name} at {snap}: {100 * gap:.1f} cm off, allowed {100 * PASS_MARK:.1f}"
