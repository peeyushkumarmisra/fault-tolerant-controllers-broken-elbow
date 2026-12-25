"""
retrace.py
What:  The benchmark: how far the end of link 2 strays from the exact line it lay on when the
       elbow died, at the three snap points, with the average, best and worst per controller.
Core:  to_table, best_step; the measurement itself is scores.worst_stray
Shell: rescue_links, fly_one, torque_score, main (they run flights and print)

python3 -m evaluation.retrace
python3 -m evaluation.retrace --controller smc pid --torque
"""

import argparse
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from arena.quick_sim import CONTROLLERS, SNAPS, QuickSim, fly, make_controller
from controllers.shared.arm import PARAMS_FILE, load_params
from evaluation.scores import AT, columns, worst_stray

CM = 100


def rescue_links(controller, snap: str, params_path=PARAMS_FILE) -> np.ndarray:
    """
    Purpose:    One flight without Gazebo, from the snap to the end.
    Input:      controller with command(). snap, one of SNAPS. params_path to the numbers.
    Output:     (rows, 2, 3) m: elbow and hand.
    Complexity: O(run time x rate).
    Hazards:    RuntimeError if the arm ran away, because then the log ends early.
    """
    sim = QuickSim("elbow_failure", snap, params_path)
    log = fly(controller, sim)
    # NEGATIVE SPACE
    if sim.time < sim.end:
        raise RuntimeError(f"the arm ran away after the snap at {snap}")
    return np.array([sim.arm.link2(q) for q in columns(log[log[:, AT["elbow_failed"]] > 0], "q")])


def fly_one(case: tuple) -> tuple[float, bool] | None:
    """
    Purpose:    One result of the benchmark.
    Input:      case: controller name, snap, params file.
    Output:     worst_stray, or None if RL is not trained yet. Infinite if the arm ran away.
    Complexity: One flight.
    Hazards:    None.
    """
    name, snap, params_path = case
    try:
        controller = make_controller(name, params_path)
    except FileNotFoundError:
        return None
    try:
        return worst_stray(rescue_links(controller, snap, params_path))
    except RuntimeError:
        return np.inf, False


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


def best_step(steps: list, rules: dict) -> tuple[float, float, bool]:
    """
    Purpose:    The torque score, from the steps flown so far.
    Input:      steps, (limit N m, average stray cm), limits rising. rules, fixed.scoring.
    Output:     float N m and float cm, the lowest limit that does as well as the best one, or
                the first under the target. bool, True when no higher limit is needed.
    Complexity: O(steps).
    Hazards:    ValueError if there are no steps.
    """
    # CONTRACT
    if not steps:
        raise ValueError("fly at least one step first")
    same, row = rules["same_stray_cm"], rules["same_in_a_row"]
    under = [step for step in steps if step[1] < rules["retrace_target_cm"]]
    if under:
        return *under[0], True
    closest = min(gap for _, gap in steps)
    limit, gap = next(step for step in steps if step[1] <= closest + same)
    last = [gap for _, gap in steps[-row:]]
    return limit, gap, len(last) == row and max(last) - min(last) <= same


def torque_score(name: str, pool) -> tuple[float, float]:
    """
    Purpose:    Same gains, no torque limit: how close can it get, and with how much torque?
    Input:      name of the controller. pool to fly the three snap points side by side.
    Output:     float N m, float cm average, see best_step.
    Complexity: O(steps); three flights per step.
    Hazards:    The answer is one of the steps, so the true torque can be a step lower.
    """
    params = load_params()
    rules, limit = params["fixed"]["scoring"], params["fixed"]["arm"]["max_torque_nm"]
    steps, done = [], False
    with tempfile.TemporaryDirectory() as folder:
        while not done and len(steps) < rules["torque_steps_max"]:
            params["fixed"]["arm"]["max_torque_nm"] = limit
            changed = Path(folder) / f"params_{len(steps)}.yaml"
            changed.write_text(yaml.safe_dump(params))
            row = list(pool.map(fly_one, [(name, snap, changed) for snap in SNAPS]))
            steps.append((limit, CM * float(np.mean([gap for gap, _ in row]))))
            best_limit, best_gap, done = best_step(steps, rules)
            limit *= rules["torque_step"]
    return best_limit, best_gap


def main():
    """
    Purpose:    Flies the chosen controllers at all three snap points and prints both scores.
    Input:      None; reads the command line.
    Output:     None.
    Complexity: O(controllers); flights run side by side.
    Hazards:    Needs the C++ code to be built. MPC takes the longest, above all with --torque.
    """
    parser = argparse.ArgumentParser(description="Compare how well controllers retrace link 2")
    parser.add_argument("--controller", nargs="+", choices=CONTROLLERS, default=CONTROLLERS)
    parser.add_argument("--torque", action="store_true", help="also find the torque score")
    choice = parser.parse_args()
    params = load_params()["fixed"]
    with ProcessPoolExecutor() as pool:
        cases = [(name, snap) for name in choice.controller for snap in SNAPS]
        flights = [(*case, PARAMS_FILE) for case in cases]
        results = dict(zip(cases, pool.map(fly_one, flights), strict=True))
        rows = {name: [results[name, snap] for snap in SNAPS] for name in choice.controller}
        flown = {name: row for name, row in rows.items() if None not in row}
        limit = params["arm"]["max_torque_nm"]
        print(f"Realistic score: worst stray in cm at {limit:g} N m. 0 = perfect.")
        print("* = the hand never slid back the full length, so the whole run counted.\n")
        print(to_table(flown))
        for name in rows.keys() - flown.keys():
            print(f"\n{name}: not trained yet")
        if choice.torque:
            target = params["scoring"]["retrace_target_cm"]
            print(f"\nTorque score: same gains, no limit. Target: under {target:g} cm.\n")
            print("| controller | closest average | torque limit needed | under target |")
            print("|---|---|---|---|")
            for name in flown:
                torque, gap = torque_score(name, pool)
                reached = "yes" if gap < target else "no"
                print(f"| {name} | {gap:.1f} | {torque:g} N m | {reached} |", flush=True)


if __name__ == "__main__":
    main()
