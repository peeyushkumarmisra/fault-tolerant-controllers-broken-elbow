"""
test_places.py
What:  Checks the decagon, using the real URDF of every arm, and the shared log columns.
Core:  none
Shell: the tests
"""

import numpy as np
import pinocchio as pin
import pytest
import xacro

from arena.places import arm_places
from arena.quick_sim import COLUMNS
from controllers.mpc.test_mpc import needs_cpp
from controllers.shared.arm import ARM_FILE, load_params, still_arm_links

PARAMS = load_params()
LAYOUT = PARAMS["fixed"]["layout"]


def points(place: dict) -> dict:
    """Purpose: shoulder, elbow and hand of one arm in the world, from its own URDF, m."""
    options = {name: str(value).lower() for name, value in place.items()}
    model = pin.buildModelFromXML(xacro.process_file(str(ARM_FILE), mappings=options).toxml())
    data = model.createData()
    pin.framesForwardKinematics(model, data, pin.neutral(model))
    names = {"shoulder": "turret", "elbow": "elbow_ball", "hand": "hand"}
    return {k: data.oMf[model.getFrameId(v)].translation.copy() for k, v in names.items()}


@pytest.mark.parametrize("live", range(10))
def test_next_hand_waits_under_the_entry(live):
    """Purpose: whichever arm is chosen, the next one must be in exactly the same place."""
    places = arm_places(PARAMS, live)
    me, following = places[live], places[(live + 1) % LAYOUT["arms"]]
    spot = points(following)
    # turn the world so that the live arm's block is at 0 and the middle lies along +x
    turn = np.array(
        [
            [np.cos(me["facing"]), np.sin(me["facing"]), 0],
            [-np.sin(me["facing"]), np.cos(me["facing"]), 0],
            [0, 0, 1],
        ]
    )
    block = np.array([me["place_x"], me["place_y"], 0])
    seen = [turn @ (spot[name] - block) for name in ("shoulder", "elbow", "hand")]
    assert np.array(seen) == pytest.approx(still_arm_links(PARAMS), abs=1e-6)


def test_only_one_arm_can_move():
    """Purpose: nine arms are frozen, so they cost the computer almost nothing."""
    moving = []
    for place in arm_places(PARAMS, 4):
        options = {name: str(value).lower() for name, value in place.items()}
        urdf = xacro.process_file(str(ARM_FILE), mappings=options).toxml()
        moving.append(pin.buildModelFromXML(urdf).nv)
    assert moving == [0, 0, 0, 0, 4, 0, 0, 0, 0, 0]


def test_there_is_no_eleventh_arm():
    """Purpose: a wrong number must fail at once."""
    with pytest.raises(ValueError, match="between 0 and 9"):
        arm_places(PARAMS, 10)


@needs_cpp
def test_gazebo_and_quick_logs_have_the_same_columns():
    """Purpose: one scoreboard reads both, so the columns must match exactly."""
    from controllers.shared.bridge import log_header

    assert log_header() == ",".join(COLUMNS)
