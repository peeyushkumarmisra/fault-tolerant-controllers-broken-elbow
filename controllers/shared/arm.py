"""
arm.py
What:  The arm for Python code: numbers, URDF and equations, all from the same files as the C++.
Core:  Arm.inertia, Arm.bias, Arm.accelerate, Arm.link2, still_arm_pose, still_arm_links
Shell: load_params, load_urdf (they read files)
"""

from functools import cache
from pathlib import Path

import numpy as np
import pinocchio as pin
import xacro
import yaml

ROOT = Path(__file__).resolve().parents[2]
PARAMS_FILE = ROOT / "params.yaml"
ARM_FILE = ROOT / "arena" / "arm.urdf.xacro"


def load_params(path=PARAMS_FILE) -> dict:
    """
    Purpose:    Every number in the project comes from here.
    Input:      path to params.yaml.
    Output:     dict with "tunable" and "fixed".
    Complexity: O(file size) time and memory.
    Hazards:    FileNotFoundError if the path is wrong.
    """
    return yaml.safe_load(Path(path).read_text())


@cache
def load_urdf(params_path=str(PARAMS_FILE), heavy: bool = False) -> str:
    """
    Purpose:    The same arm that Gazebo shows, as URDF text.
    Input:      params_path str. heavy, True adds the hidden weight at the hand.
    Output:     str, URDF.
    Complexity: O(file size); the result is kept, so later calls are free.
    Hazards:    Changes to params.yaml during a run are not seen.
    """
    choices = {"params_file": str(params_path), "heavy": str(heavy).lower()}
    return xacro.process_file(str(ARM_FILE), mappings=choices).toxml()


class Arm:
    """The arm's equations of motion, worked out by Pinocchio from the URDF."""

    def __init__(self, params: dict, urdf: str):
        """
        Purpose:    Loads the arm.
        Input:      params dict. urdf str.
        Output:     None.
        Complexity: O(text length).
        Hazards:    ValueError if the URDF is broken.
        """
        self.model = pin.buildModelFromXML(urdf)
        self.model.gravity.linear = np.array([0.0, 0.0, -params["fixed"]["arm"]["gravity_m_s2"]])
        self.data = self.model.createData()
        self._elbow = self.model.getFrameId("elbow_ball")
        self._hand = self.model.getFrameId("hand")
        self._neutral = pin.neutral(self.model)
        size = params["fixed"]["arm"]
        self.shoulder = np.array([0.0, 0.0, size["block_height_m"] + size["turret_height_m"]])

    def _full(self, q):
        # endless joints are stored as cos and sin, so let Pinocchio fill them in
        return pin.integrate(self.model, self._neutral, np.asarray(q, dtype=float))

    def inertia(self, q) -> np.ndarray:
        """
        Purpose:    How hard each joint is to speed up.
        Input:      q (4,) rad.
        Output:     (4, 4) kg m^2, symmetric.
        Complexity: O(1).
        Hazards:    None.
        """
        upper = np.triu(pin.crba(self.model, self.data, self._full(q)))
        return upper + np.triu(upper, 1).T

    def bias(self, q, dq) -> np.ndarray:
        """
        Purpose:    Torque that only carries the weight and the swinging forces.
        Input:      q (4,) rad. dq (4,) rad/s.
        Output:     (4,) N m.
        Complexity: O(1).
        Hazards:    None.
        """
        return pin.nonLinearEffects(self.model, self.data, self._full(q), np.asarray(dq)).copy()

    def accelerate(self, q, dq, torque) -> np.ndarray:
        """
        Purpose:    What the arm does under a torque.
        Input:      q (4,) rad. dq (4,) rad/s. torque (4,) N m.
        Output:     (4,) rad/s^2.
        Complexity: O(1).
        Hazards:    None.
        """
        full = self._full(q)
        return pin.aba(self.model, self.data, full, np.asarray(dq), np.asarray(torque)).copy()

    def link2(self, q) -> tuple[np.ndarray, np.ndarray]:
        """
        Purpose:    Where the forearm is: both its ends.
        Input:      q (4,) rad.
        Output:     elbow (3,) m, hand (3,) m, from the arm's own block on the floor.
        Complexity: O(1).
        Hazards:    None.
        """
        pin.framesForwardKinematics(self.model, self.data, self._full(q))
        elbow = self.data.oMf[self._elbow].translation.copy()
        return elbow, self.data.oMf[self._hand].translation.copy()


def still_arm_pose(params: dict) -> dict:
    """
    Purpose:    Pose of a still arm: its hand waits under the entry spot of the arm before it.
    Input:      params dict.
    Output:     dict: turn rad away from the middle, shoulder rad, elbow rad, reach m.
    Complexity: O(1).
    Hazards:    ValueError if the spot is out of reach.
    """
    layout, arm = params["fixed"]["layout"], params["fixed"]["arm"]
    step = 2 * np.pi / layout["arms"]
    ring, edge = layout["middle_to_block_m"], layout["middle_radius_m"]
    # seen from the still arm's block: along its line to the middle, and sideways
    ahead = ring - edge * np.cos(step)
    aside = edge * np.sin(step)
    reach = float(np.hypot(ahead, aside)) + layout["still_hand_overlap_m"]
    height = layout["still_hand_height_m"]
    l1, l2 = arm["link1_length_m"], arm["link2_length_m"]
    bend = (reach**2 + height**2 - l1**2 - l2**2) / (2 * l1 * l2)
    # CONTRACT
    if abs(bend) > 1:
        raise ValueError("a still arm can't reach the entry spot")
    # elbow down, so the hand comes up from below
    elbow = float(np.arccos(bend))
    shoulder = float(
        np.arctan2(height, reach) - np.arctan2(l2 * np.sin(elbow), l1 + l2 * np.cos(elbow))
    )
    turn = float(np.arctan2(aside, ahead))
    return {"turn": turn, "shoulder": shoulder, "elbow": elbow, "reach": reach}


def still_arm_links(params: dict) -> np.ndarray:
    """
    Purpose:    The next arm in line, seen from the live arm, for the crash check.
    Input:      params dict.
    Output:     (3, 3) m: its shoulder, elbow and hand. Live arm's block at 0, middle along +x.
    Complexity: O(1).
    Hazards:    Only the next arm is included; the others stay farther away.
    """
    layout, arm = params["fixed"]["layout"], params["fixed"]["arm"]
    pose = still_arm_pose(params)
    step = 2 * np.pi / layout["arms"]
    ring, edge = layout["middle_to_block_m"], layout["middle_radius_m"]
    up = arm["block_height_m"] + arm["turret_height_m"]
    block = np.array([ring - ring * np.cos(step), ring * np.sin(step), up])
    entry = np.array([ring - edge, 0.0, up])
    line = (entry - block) / np.linalg.norm(entry - block)
    lift = np.array([0.0, 0.0, 1.0])
    l1 = arm["link1_length_m"]
    elbow = block + l1 * (np.cos(pose["shoulder"]) * line + np.sin(pose["shoulder"]) * lift)
    hand = block + pose["reach"] * line + layout["still_hand_height_m"] * lift
    return np.array([block, elbow, hand])
