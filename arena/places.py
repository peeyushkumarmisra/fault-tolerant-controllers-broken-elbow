"""
places.py
What:  Where each of the ten arms stands, and how the still ones wait.
Core:  arm_places
Shell: none
"""

import numpy as np

from controllers.shared.arm import still_arm_pose


def arm_places(params: dict, live: int) -> list[dict]:
    """
    Purpose:    The decagon. The live arm faces the middle. Every still arm holds its hand under
                the entry spot of the arm before it.
    Input:      params dict. live, number of the arm that will move, 0 to 9.
    Output:     One dict per arm: place_x m, place_y m, facing rad, live bool,
                still_shoulder rad, still_elbow rad.
    Complexity: O(arms).
    Hazards:    ValueError if live is not an arm.
    """
    layout = params["fixed"]["layout"]
    count, ring, edge = layout["arms"], layout["middle_to_block_m"], layout["middle_radius_m"]
    # CONTRACT
    if not 0 <= live < count:
        raise ValueError(f"live must be between 0 and {count - 1}")
    pose = still_arm_pose(params)
    places = []
    for number in range(count):
        # counted clockwise, so the next arm in line stands on the live arm's left
        angle, before = (-2 * np.pi * n / count for n in (number, number - 1))
        block = ring * np.array([np.cos(angle), np.sin(angle)])
        entry = edge * np.array([np.cos(before), np.sin(before)])
        look = -block if number == live else entry - block
        places.append(
            {
                "place_x": float(block[0]),
                "place_y": float(block[1]),
                "facing": float(np.arctan2(look[1], look[0])),
                "live": number == live,
                "still_shoulder": pose["shoulder"],
                "still_elbow": pose["elbow"],
            }
        )
    return places
