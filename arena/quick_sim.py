"""
quick_sim.py
What:  The arena without Gazebo: same arm, same 8, same gate, same log file, in about a second.
       Use it to tune. Use Gazebo to confirm.
Core:  step_arm
Shell: QuickSim, make_controller, fly, save_run (they hold state, time things, write files)

python3 -m arena.quick_sim --controller smc --scenario elbow_failure --snap centre
"""

import argparse
import json
import time as clock
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np

from controllers.shared.arm import PARAMS_FILE, ROOT, Arm, load_params, load_urdf
from controllers.shared.bridge import Run

CPP_CONTROLLERS = (
    "smc", "pid", "lqr", "computed_torque", "adaptive", "h_infinity", "backstepping", "nn_smc",
)  # fmt: skip
PYTHON_CONTROLLERS = ("mpc", "rl")
CONTROLLERS = CPP_CONTROLLERS + PYTHON_CONTROLLERS
SCENARIOS = ("nominal", "disturbed", "heavy_load", "elbow_failure")
SNAPS = ("edge", "crossing", "centre")
JOINTS = ("base", "shoulder", "elbow_pitch", "elbow_side")
COLUMNS = (
    ["time"]
    + [f"{kind}_{joint}" for kind in ("q", "dq", "q_want", "asked", "given") for joint in JOINTS]
    + ["elbow_failed", "compute_us", "compute_worst_us"]
)
RUNAWAY = 100.0


def step_arm(arm: Arm, q, dq, torque, dt: float):
    """
    Purpose:    Moves the arm on by one small step.
    Input:      arm. q (4,) rad. dq (4,) rad/s. torque (4,) N m. dt s.
    Output:     q (4,) rad, dq (4,) rad/s, one step later.
    Complexity: O(1).
    Hazards:    Steps much longer than a millisecond lose accuracy.
    """
    dq = dq + dt * arm.accelerate(q, dq, torque)
    return q + dt * dq, dq


class CppController:
    """A C++ controller in the same shape as the Python ones."""

    def __init__(self, name: str, params_path, urdf: str):
        """
        Purpose:    Starts the C++ controller.
        Input:      name, params_path, urdf.
        Output:     None.
        Complexity: O(file size).
        Hazards:    RuntimeError if the name is unknown.
        """
        self._run = Run(name, params_path, urdf)

    def command(self, q, dq, time, failed, dt):
        """
        Purpose:    One control step.
        Input:      q (4,) rad. dq (4,) rad/s. time s. failed bool. dt s.
        Output:     (4,) N m.
        Complexity: O(1).
        Hazards:    Call once per step.
        """
        return self._run.command(q, dq, time, failed, dt)


def make_controller(name: str, params_path=PARAMS_FILE):
    """
    Purpose:    Any of the ten controllers, by name.
    Input:      name. params_path to the numbers.
    Output:     An object with command(q, dq, time, failed, dt).
    Complexity: O(file size).
    Hazards:    The controller only knows the normal arm, never the hidden weight.
    """
    if name == "mpc":
        from controllers.mpc.mpc import Mpc

        return Mpc(load_params(params_path), params_path)
    if name == "rl":
        from controllers.rl.rl import Rl

        return Rl(load_params(params_path), params_path)
    return CppController(name, params_path, load_urdf(str(params_path)))


class QuickSim:
    """One live arm in the arena, stepped at the same rate as Gazebo."""

    def __init__(self, scenario: str, snap: str | None, params_path=PARAMS_FILE):
        """
        Purpose:    Sets the scene.
        Input:      scenario, one of SCENARIOS. snap, one of SNAPS, only for elbow_failure.
        Output:     None.
        Complexity: O(file size).
        Hazards:    ValueError for a scenario or snap that does not exist.
        """
        # CONTRACT
        if scenario not in SCENARIOS:
            raise ValueError(f"scenario must be one of {SCENARIOS}")
        if (scenario == "elbow_failure") != (snap in SNAPS):
            raise ValueError(f"elbow_failure needs a snap from {SNAPS}; the others need none")
        self.params = load_params(params_path)
        self.arm = Arm(self.params, load_urdf(str(params_path), heavy=scenario == "heavy_load"))
        self.rules = Run("none", params_path, "")
        self.pushed = scenario == "disturbed"
        control, length = self.params["fixed"]["control"], self.params["fixed"]["scenarios"]
        self.dt = 1.0 / control["rate_hz"]
        self.delay = int(control["quick_sim_delay_steps"])
        self.snap_time = self.rules.snap_time(snap) if snap else np.inf
        self.end = self.snap_time + length["after_snap_s"] if snap else length["healthy_run_s"]
        self.reset()

    def reset(self):
        """
        Purpose:    Back to the folded pose at time 0.
        Input:      None.
        Output:     None.
        Complexity: O(1).
        Hazards:    None.
        """
        self.step_count = 0
        start = self.rules.target(0.0)
        self.q, self.dq = start[0].copy(), start[1].copy()
        hold = self.arm.bias(self.q, self.dq)
        # torque arrives a little late, as it does in Gazebo
        self.waiting = deque([hold] * self.delay)

    @property
    def time(self) -> float:
        """Purpose: s since the start. Counted in steps, so it never drifts."""
        return self.step_count * self.dt

    @property
    def failed(self) -> bool:
        """Purpose: True from the snap onwards."""
        return self.time >= self.snap_time

    def step(self, asked):
        """
        Purpose:    One step: torque goes in, passes the gate, and moves the arm.
        Input:      asked (4,) N m, from the controller.
        Output:     given (4,) N m, what the motors really gave.
        Complexity: O(1).
        Hazards:    RuntimeError if asked is not a number.
        """
        self.waiting.append(np.asarray(asked, dtype=float))
        given, felt = self.rules.gate(self.waiting.popleft(), self.time, self.failed, self.pushed)
        self.q, self.dq = step_arm(self.arm, self.q, self.dq, felt, self.dt)
        self.step_count += 1
        return given


def fly(controller, sim: QuickSim) -> np.ndarray:
    """
    Purpose:    One full run, logged in the same columns as Gazebo.
    Input:      controller with command(). sim, freshly reset.
    Output:     (rows, len(COLUMNS)) float64.
    Complexity: O(run time x rate).
    Hazards:    Stops early if the arm runs away; the log then ends early too.
    """
    every = int(sim.params["fixed"]["scoring"]["log_every_steps"])
    rows, spent = [], []
    while sim.time < sim.end:
        now, q, dq, failed = sim.time, sim.q, sim.dq, sim.failed
        start = clock.perf_counter()
        asked = controller.command(q, dq, now, failed, sim.dt)
        spent.append((clock.perf_counter() - start) * 1e6)
        given = sim.step(asked)
        if (sim.step_count - 1) % every == 0:
            want = sim.rules.target(now)[0]
            times = [np.mean(spent), np.max(spent)]
            rows.append([now, *q, *dq, *want, *asked, *given, float(failed), *times])
            spent = []
        if np.abs(sim.dq).max() > RUNAWAY:
            break
    return np.array(rows)


def save_run(log, controller: str, scenario: str, snap, simulator: str, folder=ROOT / "results"):
    """
    Purpose:    Writes one run where the scoreboard looks for it.
    Input:      log from fly(). controller, scenario, snap, names. simulator, "quick" or "gazebo".
    Output:     Path of the run's folder.
    Complexity: O(rows).
    Hazards:    Overwrites an older run of the same case.
    """
    place = Path(folder) / scenario / controller / (snap or "run")
    place.mkdir(parents=True, exist_ok=True)
    np.savetxt(place / "timeseries.csv", log, delimiter=",", header=",".join(COLUMNS), comments="")
    about = {
        "controller": controller, "scenario": scenario, "snap": snap, "simulator": simulator,
        "made": datetime.now().isoformat(timespec="seconds"),
    }  # fmt: skip
    (place / "meta.json").write_text(json.dumps(about, indent=4) + "\n")
    return place


def main():
    """
    Purpose:    Flies one controller from the command line and saves the run.
    Input:      None; reads the command line.
    Output:     None.
    Complexity: O(run time x rate).
    Hazards:    Needs the C++ code to be built.
    """
    parser = argparse.ArgumentParser(description="Fly one controller without Gazebo")
    parser.add_argument("--controller", choices=CONTROLLERS, required=True)
    parser.add_argument("--scenario", choices=SCENARIOS, default="elbow_failure")
    parser.add_argument("--snap", choices=SNAPS, help="only for elbow_failure")
    choice = parser.parse_args()
    snap = choice.snap or ("centre" if choice.scenario == "elbow_failure" else None)
    log = fly(make_controller(choice.controller), QuickSim(choice.scenario, snap))
    print(f"saved in {save_run(log, choice.controller, choice.scenario, snap, 'quick')}")


if __name__ == "__main__":
    main()
