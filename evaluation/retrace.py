"""
retrace.py
What:  The benchmark: how far the end of link 2 strays from the exact line it lay on when the
       elbow died, at the three snap points, with the average, best and worst per controller.
Core:  to_table; the measurement itself is scores.worst_stray
Shell: rescue_links, fly_one, main (they run flights and print)

python3 -m evaluation.retrace
python3 -m evaluation.retrace --controller smc pid
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from arena.quick_sim import CONTROLLERS, SNAPS, QuickSim, fly, make_controller
from evaluation.scores import AT, columns, worst_stray

CM = 100


def rescue_links(controller, snap: str) -> np.ndarray:
    """
    Purpose:    One flight without Gazebo, from the snap to the end.
    Input:      controller with command(). snap, one of SNAPS.
    Output:     (rows, 2, 3) m: elbow and hand.
    Complexity: O(run time x rate).
    Hazards:    RuntimeError if the arm ran away, because then the log ends early.
    """
    sim = QuickSim("elbow_failure", snap)
    log = fly(controller, sim)
    # NEGATIVE SPACE
    if sim.time < sim.end:
        raise RuntimeError(f"the arm ran away after the snap at {snap}")
    return np.array([sim.arm.link2(q) for q in columns(log[log[:, AT["elbow_failed"]] > 0], "q")])


def fly_one(case: tuple) -> tuple[float, bool] | None:
    """Purpose: worst_stray of one (controller, snap), or None if RL is not trained yet."""
    name, snap = case
    try:
        controller = make_controller(name)
    except FileNotFoundError:
        return None
    return worst_stray(rescue_links(controller, snap))


def to_table(strays: dict) -> str:
    """
    Purpose:    All controllers side by side, smallest average first.
    Input:      strays, name -> one worst_stray per snap, in the order of SNAPS.
    Output:     str, a Markdown table in cm. * = the hand never got the full length back.
    Complexity: O(controllers).
    Hazards:    None.
    """
    head = ["controller", *SNAPS, "average", "best", "worst"]
    lines = ["| " + " | ".join(head) + " |", "|---" * len(head) + "|"]
    values = {name: [gap for gap, _ in row] for name, row in strays.items()}
    for name in sorted(values, key=lambda name: np.mean(values[name])):
        cells = [f"{CM * gap:.1f}{'' if back else '*'}" for gap, back in strays[name]]
        cells += [f"{CM * sum_up(values[name]):.1f}" for sum_up in (np.mean, min, max)]
        lines.append("| " + " | ".join([name, *cells]) + " |")
    return "\n".join(lines)


def main():
    """
    Purpose:    Flies the chosen controllers at all three snap points and prints the table.
    Input:      None; reads the command line.
    Output:     None.
    Complexity: O(controllers); flights run side by side.
    Hazards:    Needs the C++ code to be built. MPC takes the longest.
    """
    parser = argparse.ArgumentParser(description="Compare how well controllers retrace link 2")
    parser.add_argument("--controller", nargs="+", choices=CONTROLLERS, default=CONTROLLERS)
    names = parser.parse_args().controller
    cases = [(name, snap) for name in names for snap in SNAPS]
    with ProcessPoolExecutor() as pool:
        results = dict(zip(cases, pool.map(fly_one, cases), strict=True))
    rows = {name: [results[name, snap] for snap in SNAPS] for name in names}
    print("Worst stray of the hand from link 2's old line, cm. 0 = perfect.")
    print("* = the hand never slid back the full length, so the whole run counted.\n")
    print(to_table({name: row for name, row in rows.items() if None not in row}))
    for name in (name for name, row in rows.items() if None in row):
        print(f"\n{name}: not trained yet")


if __name__ == "__main__":
    main()
