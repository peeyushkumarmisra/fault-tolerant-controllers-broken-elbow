"""
test_mpc.py
What:  Checks the MPC: its formulas, its limits, and that it can draw and save.
Core:  none
Shell: the tests
"""

import numpy as np
import pytest

from controllers.mpc.mpc import Mpc, arm_equations
from controllers.shared.arm import PARAMS_FILE, Arm, load_params, load_urdf
from controllers.shared.bridge import find_library

PARAMS = load_params()
ARM = Arm(PARAMS, load_urdf())


def built() -> bool:
    """Purpose: True if the C++ code is there. The figure 8 lives in it."""
    try:
        return find_library().exists()
    except FileNotFoundError:
        return False


needs_cpp = pytest.mark.skipif(not built(), reason="run 'colcon build' first")


@pytest.mark.parametrize("seed", range(10))
def test_formulas_match_the_urdf(seed):
    """Purpose: the planner must believe in the same arm that Gazebo shows."""
    rng = np.random.default_rng(seed)
    q, dq, torque = rng.uniform(-1.2, 1.2, 4), rng.uniform(-2, 2, 4), rng.uniform(-40, 40, 4)
    move, points = arm_equations(PARAMS)
    change = np.asarray(move(np.r_[q, dq], torque)).ravel()
    assert change[4:] == pytest.approx(ARM.accelerate(q, dq, torque), abs=0.02)
    elbow, hand = ARM.link2(q)
    mine = [np.asarray(p).ravel() + ARM.shoulder for p in points(q)]
    assert mine[0] == pytest.approx(elbow, abs=1e-9)
    assert mine[1] == pytest.approx(hand, abs=1e-9)


@needs_cpp
def test_respects_limit_and_dead_motors():
    """Purpose: the plan itself must obey the rules, not only the gate after it."""
    mpc = Mpc(PARAMS, PARAMS_FILE)
    pose = mpc.figure8.target(8.0)[0]
    torque = mpc.command(pose, np.zeros(4), 8.0, False, 0.001)
    assert np.abs(torque).max() <= PARAMS["fixed"]["arm"]["max_torque_nm"] + 1e-6
    torque = mpc.command(pose, np.zeros(4), 8.1, True, 0.001)
    assert torque[2:] == pytest.approx(np.zeros(2), abs=1e-6)


@needs_cpp
def test_holds_the_plan_between_solves():
    """Purpose: planning every millisecond would be far too slow."""
    mpc = Mpc(PARAMS, PARAMS_FILE)
    pose = mpc.figure8.target(8.0)[0]
    first = mpc.command(pose, np.zeros(4), 8.0, False, 0.001).copy()
    assert mpc.command(pose + 0.01, np.zeros(4), 8.001, False, 0.001) == pytest.approx(first)
