"""
test_retrace.py
What:  Flies every controller through all three snaps and checks that link 2 goes back through
       the space it filled when the elbow died, all the way until the hand is safe.
Core:  old_space_error, best_possible
Shell: rescue_angles, and the test functions
"""

from functools import cache

import numpy as np
import pytest

from arena.quick_sim import CONTROLLERS, SNAPS, QuickSim, fly, make_controller
from controllers.mpc.test_mpc import needs_cpp
from controllers.shared.arm import Arm, load_params, load_urdf
from evaluation.scores import AT, columns, retrace_error
from evaluation.test_scores import Limp

PARAMS = load_params()
ARM = Arm(PARAMS, load_urdf())
SIZE, RULES = PARAMS["fixed"]["arm"], PARAMS["fixed"]["scoring"]
# The elbow always sits exactly on the safe circle. This hair of extra radius stops rounding
# from counting it as outside.
SAFE_RADIUS = RULES["safe_radius_m"] * (1 + np.sqrt(np.finfo(float).eps))
SHOULDER_STEP, ELBOW_STEPS = np.radians(0.1), 100

pytestmark = needs_cpp


def old_space_error(line, q) -> float:
    """
    Purpose:    How far link 2 is from the space it filled at the snap.
    Input:      line, (elbow, hand) at the snap, (3,) m each. q (4,) rad, now.
    Output:     float m, the worst point of link 2 outside the safe circle.
    Complexity: O(link points).
    Hazards:    None.
    """
    return retrace_error(*line, *ARM.link2(q), ARM.shoulder, SAFE_RADIUS, RULES["link_points"])


@cache
def best_possible(snap: str) -> float:
    """
    Purpose:    The smallest worst error that any controller could reach. The elbow rides on a
                circle around the shoulder, so link 2 can't follow a straight line perfectly.
    Input:      snap, one of SNAPS.
    Output:     float m. Folding the elbow must pass every angle on the way in, so the worst
                angle, each with its best shoulder angle, is the limit.
    Complexity: O(elbow angles x shoulder angles).
    Hazards:    Only searches the arm's own upright plane, and a shoulder that goes up.
    """
    sim = QuickSim("elbow_failure", snap)
    _, shoulder0, elbow0, _ = sim.rules.target(sim.snap_time)[0]
    line = ARM.link2([0, shoulder0, elbow0, 0])
    shoulders = np.arange(shoulder0, np.pi / 2, SHOULDER_STEP)
    worst = 0.0
    for elbow in np.linspace(elbow0, -np.pi, ELBOW_STEPS):
        hand = ARM.link2([0, shoulder0, elbow, 0])[1]
        if np.linalg.norm(hand - ARM.shoulder) <= SAFE_RADIUS:
            break
        worst = max(worst, min(old_space_error(line, [0, s, elbow, 0]) for s in shoulders))
    return worst


def limit(snap: str) -> float:
    """Purpose: pass mark, m. The best possible, plus the thickness of link 2 to one side."""
    return best_possible(snap) + SIZE["link_radius_m"]


def rescue_angles(controller, snap: str) -> np.ndarray:
    """
    Purpose:    One flight without Gazebo, from the snap to the end.
    Input:      controller with command(). snap, one of SNAPS.
    Output:     (rows, 4) rad.
    Complexity: O(run time x rate).
    Hazards:    AssertionError if the arm ran away, because then the log ends early.
    """
    sim = QuickSim("elbow_failure", snap)
    log = fly(controller, sim)
    assert sim.time >= sim.end, "the arm ran away"
    return columns(log[log[:, AT["elbow_failed"]] > 0], "q")


@pytest.mark.parametrize("snap", SNAPS)
@pytest.mark.parametrize("name", CONTROLLERS)
def test_link2_retraces_its_own_space(name, snap):
    """Purpose: the headline idea. Link 2 leaves through the only space known to be empty."""
    try:
        controller = make_controller(name)
    except FileNotFoundError as missing:
        pytest.skip(str(missing))
    angles = rescue_angles(controller, snap)
    links = [ARM.link2(q) for q in angles]
    lengths = [np.linalg.norm(hand - elbow) for elbow, hand in links]
    assert lengths == pytest.approx([SIZE["link2_length_m"]] * len(links))

    worst = max(old_space_error(links[0], q) for q in angles)
    assert worst <= limit(snap), (
        f"{name} at {snap}: link 2 left its old space by {100 * worst:.1f} cm, "
        f"allowed {100 * limit(snap):.1f} cm, best possible {100 * best_possible(snap):.1f} cm"
    )


@pytest.mark.parametrize("snap", SNAPS)
def test_a_falling_link_is_caught(snap):
    """Purpose: the check must fail an arm that gives up, or passing it means nothing."""
    angles = rescue_angles(Limp(), snap)
    line = ARM.link2(angles[0])
    assert max(old_space_error(line, q) for q in angles) > limit(snap)
