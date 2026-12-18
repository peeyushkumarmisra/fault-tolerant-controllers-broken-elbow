"""
rl.py
What:  Reinforcement learning: a small network that learned by practice what torque to give.
Core:  none
Shell: Rl (it loads the trained network and remembers the moment of the snap)
"""

import numpy as np

from controllers.rl.practice import JOINTS, observe, to_torque
from controllers.rl.train_rl import POLICY_FILE
from controllers.shared.arm import Arm, load_urdf
from controllers.shared.bridge import Run


class Rl:
    """Runs the trained network. The same two calls as every other controller."""

    def __init__(self, params: dict, params_path, policy_file=POLICY_FILE):
        """
        Purpose:    Loads the trained network.
        Input:      params dict. params_path to the numbers. policy_file from training.
        Output:     None.
        Complexity: O(file size).
        Hazards:    FileNotFoundError if nobody has trained it yet.
        """
        # CONTRACT
        if not policy_file.exists():
            raise FileNotFoundError(
                "RL has not been trained yet: run 'python3 -m controllers.rl.train_rl'"
            )
        from stable_baselines3 import PPO

        self.policy = PPO.load(policy_file, device="cpu")
        self.params, self.gains = params, params["tunable"]["rl"]
        self.arm = Arm(params, load_urdf(str(params_path)))
        self.figure8 = Run("none", params_path, "")
        self.next_choice, self.action, self.line = 0.0, np.zeros(JOINTS), None

    def command(self, q, dq, time: float, failed: bool, dt: float) -> np.ndarray:
        """
        Purpose:    Torque now.
        Input:      q (4,) rad. dq (4,) rad/s. time s. failed, True after the snap. dt s.
        Output:     (4,) N m.
        Complexity: O(network size) every control_step_s.
        Hazards:    Only as good as its training.
        """
        if failed and self.line is None:
            self.line, self.next_choice = self.arm.link2(q), time
        if time >= self.next_choice:
            target = self.figure8.target(time)
            seen = observe(self.arm, q, dq, target, self.line, self.params)
            self.action = self.policy.predict(seen, deterministic=True)[0]
            self.next_choice = time + self.gains["control_step_s"]
        return to_torque(self.arm, q, self.action, failed, self.params)
