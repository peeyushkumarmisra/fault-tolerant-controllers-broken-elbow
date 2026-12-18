"""
practice.py
What:  The practice arena for RL: short runs in which the elbow may die at any moment.
Core:  observe, to_torque
Shell: Practice (a Gymnasium environment; it holds the running arm)
"""

import gymnasium as gym
import numpy as np

from arena.quick_sim import step_arm
from controllers.shared.arm import PARAMS_FILE, Arm, load_params, load_urdf, still_arm_links
from controllers.shared.bridge import Run
from evaluation.scores import gap_between, retrace_error

JOINTS = 4
ALIVE = 2
SENSES = 27


def observe(arm: Arm, q, dq, target, line, params: dict) -> np.ndarray:
    """
    Purpose:    What the network sees. Training and real runs use this same function.
    Input:      arm. q (4,) rad. dq (4,) rad/s. target (3, 4) from the figure 8.
                line, (elbow, hand) m at the snap, or None while everything works. params.
    Output:     (27,) float32, all roughly between -1 and 1.
    Complexity: O(1).
    Hazards:    Any change here makes an already trained policy useless.
    """
    top_speed = params["fixed"]["arm"]["max_speed_rad_s"]
    hand = arm.link2(q)[1]
    if line is None:
        error = np.remainder(target[0] - q + np.pi, 2 * np.pi) - np.pi
        wanted, stray = target[1] / top_speed, np.zeros(3)
    else:
        along = (line[0] - line[1]) / np.linalg.norm(line[0] - line[1])
        error, wanted = np.zeros(JOINTS), np.zeros(JOINTS)
        stray = hand - line[1] - ((hand - line[1]) @ along) * along
    broken = [float(line is not None)]
    seen = [
        np.sin(q),
        np.cos(q),
        dq / top_speed,
        error,
        wanted,
        broken,
        stray,
        hand - arm.shoulder,
    ]
    return np.concatenate(seen).astype(np.float32)


def to_torque(arm: Arm, q, action, failed: bool, params: dict) -> np.ndarray:
    """
    Purpose:    Turns the network's wish into torque, on top of holding the arm's weight.
    Input:      arm. q (4,) rad. action (4,) between -1 and 1. failed bool. params.
    Output:     (4,) N m. Elbow torques are 0 after the snap.
    Complexity: O(1).
    Hazards:    The gate still limits it afterwards.
    """
    torque = arm.bias(q, np.zeros(JOINTS))
    torque = torque + params["tunable"]["rl"]["action_torque_nm"] * np.clip(action, -1, 1)
    if failed:
        torque[ALIVE:] = 0.0
    return torque


class Practice(gym.Env):
    """Short practice runs. Reward: draw well, then leave along the dead link's own line."""

    def __init__(self, params_path=PARAMS_FILE):
        """
        Purpose:    Builds the practice arena.
        Input:      params_path to the numbers.
        Output:     None.
        Complexity: O(file size).
        Hazards:    Needs the C++ code to be built (figure 8 and gate).
        """
        self.params = load_params(params_path)
        self.gains = self.params["tunable"]["rl"]
        self.rules = self.params["fixed"]["scoring"]
        self.arm = Arm(self.params, load_urdf(str(params_path)))
        self.run = Run("none", params_path, "")
        self.next_arm = still_arm_links(self.params)
        self.thickness = 2 * self.params["fixed"]["arm"]["link_radius_m"]
        self.substeps = round(self.gains["control_step_s"] / self.gains["physics_step_s"])
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (SENSES,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (JOINTS,), np.float32)

    def reset(self, *, seed=None, options=None):
        """
        Purpose:    Starts somewhere on the 8, and picks a secret moment for the snap.
        Input:      seed, for repeatable runs. options, unused.
        Output:     (27,) observation, empty dict.
        Complexity: O(1).
        Hazards:    None.
        """
        super().reset(seed=seed)
        timing, random = self.params["fixed"]["figure8"], self.np_random
        self.time = timing["reach_s"] + timing["ramp_s"] + random.uniform(0, timing["loop_s"])
        healthy = random.random() < self.gains["healthy_share"]
        wait = random.uniform(0, self.gains["snap_within_s"])
        self.snap = np.inf if healthy else self.time + wait
        self.end = self.time + wait + self.gains["watch_after_s"]
        target = self.run.target(self.time)
        noise = random.normal(0, self.gains["start_noise_rad"], JOINTS)
        self.q, self.dq, self.line = target[0] + noise, target[1].copy(), None
        return observe(self.arm, self.q, self.dq, target, None, self.params), {}

    def step(self, action):
        """
        Purpose:    One decision of the network, then a few steps of physics.
        Input:      action (4,) between -1 and 1.
        Output:     observation, reward, crashed, out of time, empty dict.
        Complexity: O(physics steps per decision).
        Hazards:    None.
        """
        for _ in range(self.substeps):
            failed = self.time >= self.snap
            if failed and self.line is None:
                self.line = self.arm.link2(self.q)
            asked = to_torque(self.arm, self.q, action, failed, self.params)
            given, felt = self.run.gate(asked, self.time, failed, False)
            length = self.gains["physics_step_s"]
            self.q, self.dq = step_arm(self.arm, self.q, self.dq, felt, length)
            self.time += length
        target = self.run.target(self.time)
        reward, crashed = self._reward(target, given)
        seen = observe(self.arm, self.q, self.dq, target, self.line, self.params)
        return seen, reward, crashed, self.time >= self.end, {}

    def _reward(self, target, given):
        gains, (elbow, hand) = self.gains, self.arm.link2(self.q)
        reward = -gains["reward_torque"] * float(given @ given) * gains["control_step_s"]
        if self.line is None:
            miss = np.linalg.norm(hand - self.arm.link2(target[0])[1]) / gains["tracking_scale_m"]
            return reward + gains["reward_tracking"] * float(np.exp(-(miss**2))), False

        safe, points = self.rules["safe_radius_m"], self.rules["link_points"]
        stray = retrace_error(*self.line, elbow, hand, self.arm.shoulder, safe, points)
        inside = np.linalg.norm(hand - self.arm.shoulder) < safe
        reward += gains["reward_safe"] * inside - gains["reward_retrace"] * stray
        reward -= gains["reward_calm"] * float(self.dq[ALIVE:] @ self.dq[ALIVE:])
        gap = gap_between(elbow, hand, self.next_arm[1], self.next_arm[2])
        crashed = bool(gap < self.thickness)
        return reward - gains["reward_crash"] * crashed, crashed
