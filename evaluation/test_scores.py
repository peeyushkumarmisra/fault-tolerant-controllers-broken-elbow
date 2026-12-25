"""
test_scores.py
What:  Checks the scores with cases where the right answer is known.
Core:  none
Shell: the tests
"""

import numpy as np
import pytest

from controllers.mpc.test_mpc import needs_cpp
from controllers.shared.arm import Arm, load_params, load_urdf, still_arm_links, still_arm_pose
from evaluation.scoreboard import summarise, to_markdown
from evaluation.scores import gap_between, retrace_error, score_run
from evaluation.tune import with_changes

PARAMS = load_params()
ELBOW, HAND, SHOULDER = np.array([1.2, 0, 0.5]), np.array([2.0, 0, 0.5]), np.zeros(3)


def test_gap_between_known_links():
    """Purpose: two crossing links, 0.3 m apart."""
    a, b = np.array([0.0, 0, 0]), np.array([1.0, 0, 0])
    c, d = np.array([0.5, -1, 0.3]), np.array([0.5, 1, 0.3])
    assert gap_between(a, b, c, d) == pytest.approx(0.3)
    # side by side, and end to end
    assert gap_between(a, b, a + [0, 0.2, 0], b + [0, 0.2, 0]) == pytest.approx(0.2)
    assert gap_between(a, b, b + [0.4, 0, 0], b + [1, 0, 0]) == pytest.approx(0.4)


def test_perfect_retrace_is_zero():
    """Purpose: sliding straight back along its own line is the perfect rescue."""
    for slide in (0.0, 0.1, 0.5):
        back = np.array([-slide, 0, 0])
        stray = retrace_error(ELBOW, HAND, ELBOW + back, HAND + back, SHOULDER, 1.0, 9)
        assert stray == pytest.approx(0.0, abs=1e-12)


def test_dropping_is_not_retracing():
    """Purpose: a link that drops 10 cm is 10 cm away from its own line."""
    drop = np.array([0, 0, -0.1])
    stray = retrace_error(ELBOW, HAND, ELBOW + drop, HAND + drop, SHOULDER, 1.0, 9)
    assert stray == pytest.approx(0.1)


def test_pushing_forward_is_not_retracing():
    """Purpose: the space beyond the old hand may belong to someone else."""
    push = np.array([0.2, 0, 0])
    stray = retrace_error(ELBOW, HAND, ELBOW + push, HAND + push, SHOULDER, 1.0, 9)
    assert stray == pytest.approx(0.2)


def test_inside_the_safe_circle_nothing_counts():
    """Purpose: nobody else can be inside the arm's own safe circle."""
    near = np.array([0.2, 0.3, 0.1])
    assert retrace_error(ELBOW, HAND, near, near + [0.5, 0, 0], SHOULDER, 1.0, 9) == 0.0


def test_still_hand_waits_under_the_entry():
    """Purpose: the next arm's hand must reach the entry line, 25 cm below it."""
    links, layout = still_arm_links(PARAMS), PARAMS["fixed"]["layout"]
    arm = Arm(PARAMS, load_urdf())
    entry = layout["middle_to_block_m"] - layout["middle_radius_m"]
    assert links[2][2] - arm.shoulder[2] == pytest.approx(layout["still_hand_height_m"])
    assert np.hypot(links[2][0] - entry, links[2][1]) == pytest.approx(
        layout["still_hand_overlap_m"]
    )
    assert np.linalg.norm(links[1] - links[0]) == pytest.approx(1.0)
    assert np.linalg.norm(links[2] - links[1]) == pytest.approx(0.8)
    assert np.degrees(still_arm_pose(PARAMS)["turn"]) == pytest.approx(17.6, abs=0.5)


def test_with_changes_leaves_the_original_alone():
    """Purpose: the tuning bench must never change the real numbers."""
    changed = with_changes(PARAMS, "smc", ["boundary=0.2", "rescue_path.pull_speed_rad_s=3"])
    assert changed["tunable"]["smc"]["boundary"] == pytest.approx(0.2)
    assert changed["tunable"]["rescue_path"]["pull_speed_rad_s"] == pytest.approx(3.0)
    assert PARAMS["tunable"]["smc"]["boundary"] != pytest.approx(0.2)
    with pytest.raises(KeyError):
        with_changes(PARAMS, "smc", ["no_such_gain=1"])
    with pytest.raises(ValueError, match="needs 4"):
        with_changes(PARAMS, "pid", ["kp=1,2"])


def test_scoreboard_shows_the_worst_rescue():
    """Purpose: one bad rescue must not hide behind two good ones."""
    good = {
        "crashed": False, "retrace_worst_cm": 1.0, "closest_gap_cm": 9.0, "safe_after_s": 0.5,
        "final_sway_rad_s": 0.1,
    }  # fmt: skip
    bad = good | {"crashed": True, "retrace_worst_cm": 30.0, "closest_gap_cm": -1.0}
    line = summarise({"edge": good, "crossing": bad, "centre": good})
    assert (line["crashes"], line["retrace_worst_cm"], line["closest_gap_cm"]) == (1, 30.0, -1.0)
    assert line["retrace_average_cm"] == pytest.approx((1.0 + 30.0 + 1.0) / 3)
    assert "| pid | 1 | 10.67 | 30.00 | -1.00 |" in to_markdown({"pid": line})


class Limp:
    """A controller that gives up at the snap. Before that, it is plain SMC."""

    def __init__(self):
        """Purpose: borrows SMC for the drawing part."""
        from arena.quick_sim import make_controller

        self.smc = make_controller("smc")

    def command(self, q, dq, time, failed, dt):
        """Purpose: no torque at all after the snap."""
        return np.zeros(4) if failed else self.smc.command(q, dq, time, failed, dt)


@needs_cpp
@pytest.mark.parametrize("snap", ["edge", "crossing", "centre"])
def test_giving_up_crashes_and_smc_does_not(snap):
    """Purpose: the arena only makes sense if doing nothing always ends in a crash."""
    from arena.quick_sim import QuickSim, fly, make_controller

    arm = Arm(PARAMS, load_urdf())
    limp = score_run(fly(Limp(), QuickSim("elbow_failure", snap)), arm, PARAMS)
    smc = score_run(fly(make_controller("smc"), QuickSim("elbow_failure", snap)), arm, PARAMS)
    assert limp["crashed"]
    assert not smc["crashed"]
    assert smc["retrace_worst_cm"] < limp["retrace_worst_cm"]


@needs_cpp
def test_normal_drawing_never_touches_the_next_arm():
    """Purpose: a healthy arm must have free space under the whole 8."""
    from arena.quick_sim import QuickSim

    sim, next_arm = QuickSim("nominal", None), still_arm_links(PARAMS)
    arm, thickness = sim.arm, 2 * PARAMS["fixed"]["arm"]["link_radius_m"]
    for time in np.arange(0, 12, 0.02):
        elbow, hand = arm.link2(sim.rules.target(time)[0])
        assert gap_between(elbow, hand, next_arm[1], next_arm[2]) > thickness
