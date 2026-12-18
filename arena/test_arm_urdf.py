"""
test_arm_urdf.py
What:  Checks that the 4-joint arm model matches the report's two-link equations.
Core:  report_dynamics, planar_state
Shell: load_arm, and the test functions
"""

from pathlib import Path

import numpy as np
import pinocchio as pin
import pytest
import xacro
import yaml

ARENA = Path(__file__).resolve().parent
IN_PLANE = [1, 2]  # shoulder, elbow_pitch
SIDEWAYS = [0, 3]  # base, elbow_side
TOLERANCE = 0.02


def load_arm():
    """
    Purpose:    Gives every test the same arm, built from the real files.
    Input:      None.
    Output:     (pin.Model, pin.Data, dict) arm model, its workspace, params.
    Complexity: O(file size) time and memory.
    Hazards:    FileNotFoundError if params.yaml or the xacro file moves.
    """
    params = yaml.safe_load((ARENA.parent / "params.yaml").read_text())
    urdf = xacro.process_file(str(ARENA / "arm.urdf.xacro")).toxml()
    model = pin.buildModelFromXML(urdf)
    return model, model.createData(), params["fixed"]["arm"]


def planar_state(model, shoulder, elbow):
    """
    Purpose:    Puts the arm in the report's flat plane: no base turn, no side bend.
    Input:      model pin.Model. shoulder, elbow float rad.
    Output:     (nq,) float64, joint positions in Pinocchio's layout.
    Complexity: O(1) time and memory.
    Hazards:    Endless joints are stored as cos and sin, so never fill q by hand.
    """
    return pin.integrate(model, pin.neutral(model), np.array([0.0, shoulder, elbow, 0.0]))


def report_dynamics(arm, q, dq, g):
    """
    Purpose:    The report's equations, the reference that the URDF must match.
    Input:      arm dict of params. q, dq (2,) rad and rad/s. g float m/s^2.
    Output:     (2, 2) kg m^2 inertia matrix, (2,) N m Coriolis plus gravity.
    Complexity: O(1) time and memory.
    Hazards:    Valid in the flat plane only.
    """
    l1, l2 = arm["link1_length_m"], arm["link2_length_m"]
    m1, m2, j = arm["link1_mass_kg"], arm["link2_mass_kg"], arm["link_inertia_kgm2"]
    m12 = m2 * l2**2 + m2 * l1 * l2 * np.cos(q[1]) + j
    m11 = (m1 + m2) * l1**2 + m2 * l2**2 + 2 * m2 * l1 * l2 * np.cos(q[1]) + 2 * j
    h = -m2 * l1 * l2 * np.sin(q[1])
    g2 = m2 * g * l2 * np.cos(q[0] + q[1])
    g1 = (m1 + m2) * g * l1 * np.cos(q[0]) + g2
    bias = np.array([h * dq[1] ** 2 + 2 * h * dq[0] * dq[1] + g1, -h * dq[0] ** 2 + g2])
    return np.array([[m11, m12], [m12, m2 * l2**2 + j]]), bias


def test_has_four_joints_in_order():
    """
    Purpose:    Controllers index joints by this order, so it must never change.
    Input:      None.
    Output:     None.
    Complexity: O(1) time and memory.
    Hazards:    AssertionError if a joint is renamed, added or moved.
    """
    model, _, _ = load_arm()
    assert list(model.names)[1:] == ["base", "shoulder", "elbow_pitch", "elbow_side"]


@pytest.mark.parametrize("seed", range(20))
def test_matches_report_in_plane(seed):
    """
    Purpose:    Proves the 4-joint arm still obeys the report when it moves in one plane.
    Input:      seed int, picks a random pose and speed.
    Output:     None.
    Complexity: O(1) time and memory.
    Hazards:    AssertionError if a mass, length, inertia or axis sign is wrong.
    """
    model, data, arm = load_arm()
    rng = np.random.default_rng(seed)
    angles, speeds = rng.uniform(-np.pi, np.pi, 2), rng.uniform(-2.0, 2.0, 2)
    q, dq = planar_state(model, *angles), np.array([0.0, *speeds, 0.0])
    inertia = pin.crba(model, data, q)
    bias = pin.nonLinearEffects(model, data, q, dq)
    want_inertia, want_bias = report_dynamics(arm, angles, speeds, abs(model.gravity.linear[2]))
    inertia = np.triu(inertia) + np.triu(inertia, 1).T
    assert inertia[np.ix_(IN_PLANE, IN_PLANE)] == pytest.approx(want_inertia, abs=TOLERANCE)
    assert bias[IN_PLANE] == pytest.approx(want_bias, abs=TOLERANCE)


@pytest.mark.parametrize("seed", range(20))
def test_flat_motion_stays_flat(seed):
    """
    Purpose:    A limp arm moving in the plane must not drift sideways by itself.
    Input:      seed int, picks a random pose and speed.
    Output:     None.
    Complexity: O(1) time and memory.
    Hazards:    AssertionError if a mass sits off the centre line.
    """
    model, data, _ = load_arm()
    rng = np.random.default_rng(seed)
    q = planar_state(model, *rng.uniform(-np.pi, np.pi, 2))
    dq = np.array([0.0, *rng.uniform(-2.0, 2.0, 2), 0.0])
    ddq = pin.aba(model, data, q, dq, np.zeros(model.nv))
    assert ddq[SIDEWAYS] == pytest.approx(np.zeros(2), abs=1e-9)


def test_hand_reach():
    """
    Purpose:    Straight and level, the hand must be one full arm length out.
    Input:      None.
    Output:     None.
    Complexity: O(1) time and memory.
    Hazards:    AssertionError if a link frame is placed wrongly.
    """
    model, data, arm = load_arm()
    pin.framesForwardKinematics(model, data, planar_state(model, 0.0, 0.0))
    hand = data.oMf[model.getFrameId("hand")].translation
    height = arm["block_height_m"] + arm["turret_height_m"]
    reach = arm["link1_length_m"] + arm["link2_length_m"]
    assert hand == pytest.approx([reach, 0.0, height])
