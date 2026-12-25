"""
check.py
What:  Puts the measured stray of the saved runs beside the expected numbers in expected.yaml.
       Expected numbers come from the quick simulator; measured ones only from results/.
Core:  measure, to_table
Shell: read_run, main (they read files and print)

python3 -m evaluation.check --controller smc
python3 -m evaluation.check --controller smc --snap centre
"""

import argparse
import json
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np

from arena.quick_sim import COLUMNS, CONTROLLERS, SNAPS
from controllers.shared.arm import PARAMS_FILE, ROOT, Arm, load_params, load_urdf
from evaluation.scores import AT, columns, worst_stray

RUNS = ROOT / "results" / "elbow_failure"
EXPECTED_FILE = ROOT / "evaluation" / "expected.yaml"
CM = 100


def measure(log, arm: Arm, watch_s: float) -> tuple[float, bool]:
    """
    Purpose:    The benchmark on a saved run, the same way as retrace.rescue_links.
    Input:      log (rows, columns). arm. watch_s, how long a full run goes on after the snap.
    Output:     worst_stray: float m, and bool, True if the hand slid the full length.
    Complexity: O(rows).
    Hazards:    ValueError if the log has gaps or stops early, because then the arm ran away or
                the file is not complete, and a short log can look better than it was.
    """
    # CONTRACT
    if log.shape[1] != len(COLUMNS) or not np.isfinite(log).all():
        raise ValueError("the log is damaged")
    after = log[log[:, AT["elbow_failed"]] > 0]
    if not len(after) or after[-1, AT["time"]] - after[0, AT["time"]] <= watch_s - 1:
        raise ValueError("the log stops early")
    return worst_stray([arm.link2(q) for q in columns(after, "q")])


def read_run(place: Path, arm: Arm, watch_s: float, changed: datetime) -> dict | None:
    """
    Purpose:    One saved run, measured.
    Input:      place, the run's folder. arm. watch_s, see measure. changed, when params.yaml
                was last saved.
    Output:     dict: stray (see measure, None if unfinished), simulator, made, old bool.
                None if there is no run.
    Complexity: O(rows).
    Hazards:    made has no time zone, so check on the computer that made the run.
    """
    table, about_file = place / "timeseries.csv", place / "meta.json"
    if not table.exists() and not about_file.exists():
        return None
    run = {"stray": None, "simulator": "-", "made": "-", "old": False}
    try:
        about = json.loads(about_file.read_text())
        run |= {name: about[name] for name in ("simulator", "made")}
        run["old"] = datetime.fromisoformat(run["made"]) < changed
        with warnings.catch_warnings():
            # numpy only warns about an empty file
            warnings.simplefilter("error", UserWarning)
            log = np.loadtxt(table, delimiter=",", skiprows=1, ndmin=2)
        run["stray"] = measure(log, arm, watch_s)
    except (OSError, ValueError, KeyError, UserWarning):
        pass
    return run


def to_table(runs: dict, expected: dict) -> str:
    """
    Purpose:    Expected and measured side by side.
    Input:      runs, snap -> read_run. expected, snap -> cm, empty if there are no numbers.
    Output:     str, a Markdown table. The average needs all three snaps from one simulator.
    Complexity: O(snaps).
    Hazards:    Measured cells only ever come from runs, never from expected.
    """
    head = ["snap", "expected cm", "measured cm", "difference", "simulator", "when made"]
    lines = ["| " + " | ".join(head) + " |", "|---" * len(head) + "|"]

    def add(name, want, got, star, simulator, made):
        cells = [
            "-" if want is None else f"{want:.1f}",
            got if isinstance(got, str) else f"{got:.1f}{star}",
            "-" if want is None or isinstance(got, str) else f"{got - want:+z.1f}",
        ]
        lines.append("| " + " | ".join([name, *cells, simulator, made]) + " |")

    for snap, run in runs.items():
        if run is None:
            add(snap, expected.get(snap), "not run yet", "", "-", "-")
            continue
        gap, back = run["stray"] or (None, True)
        got = "unfinished run" if gap is None else CM * gap
        made = run["made"] + (" (old run)" if run["old"] else "")
        add(snap, expected.get(snap), got, "" if back else "*", run["simulator"], made)

    done = [run for run in runs.values() if run and run["stray"]]
    if len(done) == len(SNAPS) and len({run["simulator"] for run in done}) == 1:
        want = float(np.mean([expected[snap] for snap in SNAPS])) if expected else None
        got = CM * float(np.mean([run["stray"][0] for run in done]))
        made = "has an old run" if any(run["old"] for run in done) else "-"
        add("average", want, got, "", done[0]["simulator"], made)
    return "\n".join(lines)


def main():
    """
    Purpose:    Prints the check for one controller.
    Input:      None; reads the command line.
    Output:     None.
    Complexity: O(rows in its runs).
    Hazards:    Measures what is saved. It never flies anything.
    """
    parser = argparse.ArgumentParser(description="Compare saved runs with the expected numbers")
    parser.add_argument("--controller", choices=CONTROLLERS, required=True)
    parser.add_argument("--snap", choices=SNAPS, help="only this one")
    choice = parser.parse_args()
    params = load_params(PARAMS_FILE)
    arm = Arm(params, load_urdf(str(PARAMS_FILE)))
    watch_s = params["fixed"]["scenarios"]["after_snap_s"]
    # made has whole seconds, so this must too
    changed = datetime.fromtimestamp(int(PARAMS_FILE.stat().st_mtime))
    runs = {
        snap: read_run(RUNS / choice.controller / snap, arm, watch_s, changed)
        for snap in ([choice.snap] if choice.snap else SNAPS)
    }
    book = load_params(EXPECTED_FILE).get(choice.controller, {})

    print(f"{choice.controller}: worst stray from link 2's old line. 0 = perfect.")
    print("Expected = quick simulator, from expected.yaml. Measured = your saved runs.")
    print("* = the hand never slid back the full length, so the whole run counted.\n")
    print(to_table(runs, book.get("worst_stray_cm", {})))
    limit = params["fixed"]["arm"]["max_torque_nm"]
    if book and book["max_torque_nm"] != limit:
        print(f"\nExpected is for {book['max_torque_nm']:g} N m; params.yaml has {limit:g} N m.")
    if any(run and run["old"] for run in runs.values()):
        print("\nold run = made before params.yaml was last changed. Run it again.")
    if len({run["simulator"] for run in runs.values() if run and run["stray"]}) > 1:
        print("\nNo average: these runs come from different simulators.")


if __name__ == "__main__":
    main()
