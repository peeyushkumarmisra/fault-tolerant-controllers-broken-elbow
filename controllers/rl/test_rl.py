"""
test_rl.py
What:  Checks the practice arena, the reward, and the whole train, save and load chain.
Core:  none
Shell: the tests
"""

import numpy as np
import pytest

from controllers.mpc.test_mpc import needs_cpp
from controllers.shared.arm import PARAMS_FILE, load_params

pytest.importorskip("stable_baselines3")

PARAMS = load_params()
pytestmark = needs_cpp


@pytest.fixture
def practice():
    """Purpose: a fresh practice arena for every test."""
    from controllers.rl.practice import Practice

    return Practice()


def test_follows_the_gymnasium_rules(practice):
    """Purpose: Stable-Baselines3 only works with a well-behaved environment."""
    from stable_baselines3.common.env_checker import check_env

    check_env(practice, skip_render_check=True)


def test_same_seed_same_run(practice):
    """Purpose: training must be repeatable."""
    first = practice.reset(seed=5)[0]
    again = practice.reset(seed=5)[0]
    assert first == pytest.approx(again)


def test_falling_link_crashes_and_costs(practice):
    """Purpose: doing nothing after the snap must be the worst thing to do."""
    practice.reset(seed=1)
    practice.time, practice.snap = 8.5, 8.5
    practice.end = practice.time + PARAMS["tunable"]["rl"]["watch_after_s"]
    target = practice.run.target(practice.time)
    practice.q, practice.dq, practice.line = target[0].copy(), target[1].copy(), None
    # the network adds torque on top of holding the weight, so cancel that to go limp
    crashed, reward, over = False, 0.0, False
    while not over and not crashed:
        hold = practice.arm.bias(practice.q, np.zeros(4))
        action = -hold / PARAMS["tunable"]["rl"]["action_torque_nm"]
        _, reward, crashed, over, _ = practice.step(action)
    assert crashed
    assert reward < -PARAMS["tunable"]["rl"]["reward_crash"] / 2


def test_untrained_controller_says_so(tmp_path):
    """Purpose: a missing policy must give a clear message, not a strange error."""
    from controllers.rl.rl import Rl

    with pytest.raises(FileNotFoundError, match="train"):
        Rl(PARAMS, PARAMS_FILE, tmp_path / "nothing.zip")


def test_train_save_load_command(tmp_path):
    """Purpose: the whole chain works. A few steps only, so it learns nothing useful."""
    from controllers.rl.rl import Rl
    from controllers.rl.train_rl import train

    file = tmp_path / "policy.zip"
    train(steps=256, file=file, arms=1)
    controller = Rl(PARAMS, PARAMS_FILE, file)
    pose = controller.figure8.target(8.0)[0]
    healthy = controller.command(pose, np.zeros(4), 8.0, False, 0.001)
    broken = controller.command(pose, np.zeros(4), 8.1, True, 0.001)
    assert np.isfinite(healthy).all()
    assert broken[2:] == pytest.approx(np.zeros(2))
