"""
scoreboard.py
What:  Reads every saved run and writes the comparison table: scoreboard.csv and scoreboard.md.
Core:  summarise, to_markdown
Shell: collect, main (they read runs and write files)

python3 -m evaluation.scoreboard --fly     flies all ten controllers first, without Gazebo
python3 -m evaluation.scoreboard           only scores what is already in results/
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from arena.quick_sim import CONTROLLERS, SNAPS, QuickSim, fly, make_controller, save_run
from controllers.shared.arm import ROOT, Arm, load_params, load_urdf
from evaluation.scores import score_run
from evaluation.tune import CASES

RESULTS = ROOT / "results"
HEADINGS = {
    "crashes": "Crashes (of 3)",
    "retrace_average_cm": "Off its own line, average (cm)",
    "retrace_worst_cm": "Off its own line, worst (cm)",
    "closest_gap_cm": "Closest pass (cm)",
    "safe_after_s": "Safe after, worst (s)",
    "final_sway_rad_s": "Sway at the end (rad/s)",
    "hand_error_mm": "Figure 8 error (mm)",
    "heavy_error_mm": "Same, hidden weight (mm)",
    "energy_nm2s": "Effort (N²m²s)",
    "shake_nm_s": "Shaking (N m/s)",
    "compute_slow_us": "Slowest compute (µs)",
}


def collect(folder=RESULTS) -> dict:
    """
    Purpose:    Scores every saved run.
    Input:      folder with the runs.
    Output:     {controller: {case: scores}}.
    Complexity: O(rows in all runs).
    Hazards:    Runs from Gazebo and from the quick simulator must not be mixed in one table.
    """
    params = load_params()
    arm = Arm(params, load_urdf())
    board, makers = {}, set()
    for about_file in sorted(Path(folder).glob("*/*/*/meta.json")):
        about = json.loads(about_file.read_text())
        log = np.loadtxt(about_file.with_name("timeseries.csv"), delimiter=",", skiprows=1)
        case = about["snap"] or about["scenario"]
        board.setdefault(about["controller"], {})[case] = score_run(log, arm, params)
        makers.add(about["simulator"])
    # CONTRACT
    if len(makers) > 1:
        raise ValueError("results/ mixes Gazebo and quick runs: delete one kind first")
    return board


def summarise(runs: dict) -> dict:
    """
    Purpose:    One line of the scoreboard: the three rescues, and the drawing.
    Input:      runs {case: scores} of one controller.
    Output:     dict with the keys of HEADINGS. None where a run is missing or never got safe.
    Complexity: O(cases).
    Hazards:    Only the retrace also gets an average; everything else shows the worst rescue.
    """
    rescues = [runs[snap] for snap in SNAPS if snap in runs]
    nominal, heavy = runs.get("nominal", {}), runs.get("heavy_load", {})

    def worst(name, pick=max):
        values = [run[name] for run in rescues]
        return None if not values or None in values else pick(values)

    return {
        "crashes": sum(run["crashed"] for run in rescues) if rescues else None,
        "retrace_average_cm": worst("retrace_worst_cm", np.mean),
        "retrace_worst_cm": worst("retrace_worst_cm"),
        "closest_gap_cm": worst("closest_gap_cm", min),
        "safe_after_s": worst("safe_after_s"),
        "final_sway_rad_s": worst("final_sway_rad_s"),
        "hand_error_mm": nominal.get("hand_error_mm"),
        "heavy_error_mm": heavy.get("hand_error_mm"),
        "energy_nm2s": nominal.get("energy_nm2s"),
        "shake_nm_s": nominal.get("shake_nm_s"),
        "compute_slow_us": nominal.get("compute_slow_us"),
    }


def to_markdown(lines: dict) -> str:
    """
    Purpose:    The scoreboard as a table for the README.
    Input:      lines {controller: summary}.
    Output:     str, Markdown.
    Complexity: O(controllers).
    Hazards:    None.
    """
    rows = [["Controller", *HEADINGS.values()], ["---"] * (len(HEADINGS) + 1)]
    for controller, line in lines.items():
        cells = [line[name] for name in HEADINGS]
        shown = [f"{c:.2f}" if isinstance(c, float) else str(c) for c in cells]
        rows.append([controller, *["never / none" if s == "None" else s for s in shown]])
    return "\n".join("| " + " | ".join(row) + " |" for row in rows) + "\n"


def main():
    """
    Purpose:    Writes the scoreboard.
    Input:      None; reads the command line and results/.
    Output:     None.
    Complexity: O(rows in all runs), plus the flights with --fly.
    Hazards:    --fly skips RL until it has been trained.
    """
    parser = argparse.ArgumentParser(description="Compare all controllers")
    parser.add_argument("--fly", action="store_true", help="fly every controller first")
    if parser.parse_args().fly:
        for controller in CONTROLLERS:
            try:
                for scenario, snap in CASES:
                    log = fly(make_controller(controller), QuickSim(scenario, snap))
                    save_run(log, controller, scenario, snap, "quick")
                print(f"{controller}: done")
            except FileNotFoundError as missing:
                print(f"{controller}: skipped, {missing}")
    lines = {name: summarise(runs) for name, runs in collect().items()}
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "scoreboard.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, ["controller", *HEADINGS])
        writer.writeheader()
        writer.writerows({"controller": name, **line} for name, line in lines.items())
    (RESULTS / "scoreboard.md").write_text(to_markdown(lines))
    print(to_markdown(lines))


if __name__ == "__main__":
    main()
