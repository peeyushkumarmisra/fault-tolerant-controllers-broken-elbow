"""
train_rl.py
What:  Trains the RL controller in the practice arena. This is RL's version of tuning.
Core:  none
Shell: train, main (they run for a long time and write policy.zip)

python3 -m controllers.rl.train_rl
"""

import argparse
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from controllers.rl.practice import Practice
from controllers.shared.arm import load_params

POLICY_FILE = Path(__file__).resolve().parent / "policy.zip"


def train(steps: int, file=POLICY_FILE, arms: int | None = None):
    """
    Purpose:    Practises for a number of decisions, then saves the network.
    Input:      steps, decisions in total. file to write. arms that practise side by side.
    Output:     The trained model.
    Complexity: O(steps).
    Hazards:    Overwrites an older policy at the same place.
    """
    params = load_params()
    gains = params["tunable"]["rl"]
    arms = arms or int(gains["parallel_arms"])
    # separate processes only pay off with several arms
    kind = SubprocVecEnv if arms > 1 else None
    practice = make_vec_env(
        Practice, n_envs=arms, seed=params["fixed"]["seeds"]["rl"], vec_env_cls=kind
    )
    model = PPO(
        "MlpPolicy",
        practice,
        learning_rate=gains["learning_rate"],
        gamma=gains["discount"],
        n_steps=min(int(gains["steps_per_update"]), steps),
        batch_size=int(gains["batch_size"]),
        policy_kwargs={"net_arch": list(gains["hidden"])},
        seed=params["fixed"]["seeds"]["rl"],
        device="cpu",
        verbose=1,
    )
    model.learn(total_timesteps=steps)
    model.save(file)
    practice.close()
    return model


def main():
    """
    Purpose:    Starts training from the command line.
    Input:      None; reads the command line.
    Output:     None.
    Complexity: O(steps).
    Hazards:    The full training takes a long time. Try --steps 20000 first.
    """
    parser = argparse.ArgumentParser(description="Train the RL controller")
    parser.add_argument("--steps", type=int, default=None, help="default: from params.yaml")
    choice = parser.parse_args()
    steps = choice.steps or int(load_params()["tunable"]["rl"]["training_steps"])
    train(steps)
    print(f"saved {POLICY_FILE}")


if __name__ == "__main__":
    main()
