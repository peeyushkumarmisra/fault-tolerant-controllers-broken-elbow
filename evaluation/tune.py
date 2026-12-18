"""
tune.py
What:  The tuning bench. Try new gains, see old and new scores side by side, and get a plot.
       It never changes params.yaml: when you like a result, copy the number in yourself.
Core:  with_changes, table
Shell: try_gains, draw_plot, main (they run flights and write files)

python3 -m evaluation.tune --controller smc --set rescue_calm=20 --set rescue_path.pull_speed_rad_s=2.5
"""  # noqa: E501

import argparse
import copy
import tempfile
from pathlib import Path

import matplotlib
import numpy as np
import yaml

from arena.quick_sim import CONTROLLERS, SNAPS, QuickSim, fly, make_controller
from controllers.shared.arm import PARAMS_FILE, ROOT, Arm, load_params, load_urdf
from evaluation.scores import AT, columns, score_run

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CASES = [("nominal", None), ("heavy_load", None)] + [("elbow_failure", snap) for snap in SNAPS]
SHOWN = {
    "drawing": ["hand_error_mm", "shake_nm_s", "peak_torque_nm"],
    "rescue": [
        "crashed", "closest_gap_cm", "retrace_worst_cm", "safe_after_s", "final_sway_rad_s",
    ],  # fmt: skip
}


def with_changes(params: dict, controller: str, changes: list[str]) -> dict:
    """
    Purpose:    A copy of the numbers with some gains changed.
    Input:      params dict. controller, whose gains a short name means. changes, such as
                "boundary=0.1", "kp=300,400,200,200" or "rescue_path.pull_speed_rad_s=2.5".
    Output:     dict, the changed copy.
    Complexity: O(size of params).
    Hazards:    KeyError for a gain that does not exist, ValueError for a list of wrong length.
    """
    out = copy.deepcopy(params)
    for change in changes:
        name, _, text = change.partition("=")
        section, _, gain = name.rpartition(".")
        home = out["tunable"][section or controller]
        # CONTRACT
        if gain not in home:
            raise KeyError(f"{section or controller} has no gain called '{gain}'")
        old = home[gain]
        numbers = [type(old[0] if isinstance(old, list) else old)(x) for x in text.split(",")]
        if isinstance(old, list) and len(numbers) != len(old):
            raise ValueError(f"'{gain}' needs {len(old)} numbers")
        home[gain] = numbers if isinstance(old, list) else numbers[0]
    return out


def table(before: dict, after: dict | None) -> str:
    """
    Purpose:    Old and new scores side by side.
    Input:      before and after: {case name: scores}. after None shows only one side.
    Output:     str, ready to print.
    Complexity: O(cases x scores).
    Hazards:    None.
    """
    rows = []
    for case, scores in before.items():
        rows.append(case if scores["finished"] else f"{case}  (THE ARM RAN AWAY)")
        for name in SHOWN["rescue" if "crashed" in scores else "drawing"]:
            cells = [scores.get(name)] + ([after[case].get(name)] if after else [])
            texts = [f"{c:.2f}" if isinstance(c, float) else str(c) for c in cells]
            rows.append(f"    {name:<18}" + "  ->  ".join(f"{text:>8}" for text in texts))
    return "\n".join(rows)


def try_gains(controller: str, params_path):
    """
    Purpose:    Flies every case with one set of gains.
    Input:      controller name. params_path to the numbers to use.
    Output:     scores {case: dict}, logs {case: array}.
    Complexity: About a second per case; MPC takes longer.
    Hazards:    Needs the C++ code to be built.
    """
    params = load_params(params_path)
    arm = Arm(params, load_urdf(str(params_path)))
    scores, logs = {}, {}
    for scenario, snap in CASES:
        case = f"{scenario} {snap}" if snap else scenario
        logs[case] = fly(
            make_controller(controller, params_path), QuickSim(scenario, snap, params_path)
        )
        scores[case] = score_run(logs[case], arm, params)
    return scores, logs


def draw_plot(logs: dict, params: dict, title: str, file: Path):
    """
    Purpose:    One picture per try: the 8, the three rescues and the torques.
    Input:      logs from try_gains. params. title. file to write.
    Output:     None.
    Complexity: O(rows).
    Hazards:    Overwrites the file.
    """
    arm = Arm(params, load_urdf())
    ring = params["fixed"]["scoring"]["safe_radius_m"] * np.exp(1j * np.linspace(0, 2 * np.pi))
    figure, axes = plt.subplots(2, 3, figsize=(13, 7.5), layout="constrained")
    figure.suptitle(title)

    nominal = logs["nominal"]
    for kind, style in (("q_want", "k--"), ("q", "C0-")):
        hands = np.array([arm.link2(q)[1] for q in columns(nominal, kind)]) - arm.shoulder
        axes[0, 0].plot(hands[:, 0], hands[:, 2], style, lw=1)
    axes[0, 0].set(title="Figure 8: wanted (dashed) and real", xlabel="m", ylabel="m")
    axes[0, 1].plot(nominal[:, 0], columns(nominal, "given"), lw=0.8)
    axes[0, 1].set(title="Torque while drawing", xlabel="s", ylabel="N m")

    for place, snap in zip((axes[0, 2], axes[1, 0], axes[1, 1]), SNAPS, strict=True):
        log = logs[f"elbow_failure {snap}"]
        log = log[log[:, AT["elbow_failed"]] > 0]
        links = np.array([arm.link2(q) for q in columns(log, "q")]) - arm.shoulder
        place.plot(ring.real, ring.imag, "C0:", lw=1)
        place.plot(links[0, :, 0], links[0, :, 2], "k-", lw=4, alpha=0.3)
        place.plot(links[:, 1, 0], links[:, 1, 2], "C3-", lw=1)
        place.set(title=f"Snap at {snap}: hand, and the link's old line", aspect="equal")
        sway = np.abs(columns(log, "dq")[:, 2:]).max(axis=1)
        axes[1, 2].plot(log[:, 0] - log[0, 0], sway, lw=1, label=snap)
    axes[1, 2].set(title="Speed of the dead link", xlabel="s after the snap", ylabel="rad/s")
    axes[1, 2].legend()
    file.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(file, dpi=110)
    plt.close(figure)


def main():
    """
    Purpose:    The tuning bench on the command line.
    Input:      None; reads the command line.
    Output:     None.
    Complexity: About ten seconds; MPC about a minute.
    Hazards:    None. params.yaml is never changed.
    """
    parser = argparse.ArgumentParser(description="Try new gains without changing params.yaml")
    parser.add_argument("--controller", choices=CONTROLLERS, required=True)
    parser.add_argument("--set", action="append", default=[], metavar="gain=value", dest="changes")
    choice = parser.parse_args()

    scores, logs = try_gains(choice.controller, PARAMS_FILE)
    params, after = load_params(), None
    if choice.changes:
        params = with_changes(params, choice.controller, choice.changes)
        with tempfile.TemporaryDirectory() as folder:
            trial = Path(folder) / "params.yaml"
            trial.write_text(yaml.safe_dump(params))
            after, logs = try_gains(choice.controller, trial)
    print(table(scores, after))
    file = ROOT / "results" / "tuning" / f"{choice.controller}.png"
    draw_plot(logs, params, f"{choice.controller}  {'  '.join(choice.changes)}", file)
    print(f"\nplot: {file}")


if __name__ == "__main__":
    main()
