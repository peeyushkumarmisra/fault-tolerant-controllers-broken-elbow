"""
scores.py
What:  Turns one run into scores. The README explains every score in plain words.
Core:  every function: a log goes in, numbers come out
Shell: none
"""

import numpy as np

from arena.quick_sim import COLUMNS, JOINTS
from controllers.shared.arm import Arm, still_arm_links

AT = {name: i for i, name in enumerate(COLUMNS)}


def columns(log, kind: str) -> np.ndarray:
    """
    Purpose:    One kind of value for all four joints.
    Input:      log (rows, columns). kind: "q", "dq", "q_want", "asked" or "given".
    Output:     (rows, 4).
    Complexity: O(rows).
    Hazards:    KeyError for a kind that does not exist.
    """
    return log[:, [AT[f"{kind}_{joint}"] for joint in JOINTS]]


def gap_between(a, b, c, d) -> float:
    """
    Purpose:    Closest distance between two straight links.
    Input:      a, b (3,) m, ends of link one. c, d (3,) m, ends of link two.
    Output:     float m, between the centre lines.
    Complexity: O(1).
    Hazards:    Links must not have zero length.
    """
    u, v, w = b - a, d - c, a - c
    uu, uv, vv, uw, vw = u @ u, u @ v, v @ v, u @ w, v @ w
    cross = uu * vv - uv * uv
    s = np.clip((uv * vw - vv * uw) / cross, 0, 1) if cross > np.finfo(float).eps else 0.0
    t = np.clip((uv * s + vw) / vv, 0, 1)
    s = np.clip((uv * t - uw) / uu, 0, 1)
    return float(np.linalg.norm(w + s * u - t * v))


def retrace_error(elbow0, hand0, elbow, hand, shoulder, safe_radius: float, points: int) -> float:
    """
    Purpose:    How far the whole dead link is from its own line right now, for RL's reward.
                The benchmark is worst_stray.
    Input:      elbow0, hand0 (3,) m at the snap. elbow, hand (3,) m now. shoulder (3,) m.
                safe_radius m. points to check along the link.
    Output:     float m: the worst point that is still outside the safe circle. 0 = perfect.
    Complexity: O(points).
    Hazards:    Parts inside the safe circle don't count: nobody else can be there.
    """
    along = (elbow0 - hand0) / np.linalg.norm(elbow0 - hand0)
    link = elbow + np.linspace(0, 1, points)[:, None] * (hand - elbow)
    outside = np.linalg.norm(link - shoulder, axis=1) > safe_radius
    if not outside.any():
        return 0.0
    # the line starts at the old hand and runs back through the old elbow
    travelled = np.maximum((link[outside] - hand0) @ along, 0.0)
    closest = hand0 + travelled[:, None] * along
    return float(np.linalg.norm(link[outside] - closest, axis=1).max())


def worst_stray(links) -> tuple[float, bool]:
    """
    Purpose:    The benchmark. At the snap, link 2 lies on one exact 3D line. How far does its
                end, the hand, stray from that line on the way back?
    Input:      links (rows, 2, 3) m: elbow and hand, the first row at the snap.
    Output:     float m, the biggest stray until the hand has slid back the full length of
                link 2. 0 = perfect. What happens after that doesn't count.
                bool, True if the hand did get that far.
    Complexity: O(rows).
    Hazards:    If the hand never slides back that far, the whole run counts. The line starts at
                the old hand, so pushing past it counts as straying.
    """
    links = np.asarray(links, dtype=float)
    elbow0, hand0 = links[0]
    length = np.linalg.norm(elbow0 - hand0)
    along = (elbow0 - hand0) / length
    away = links[:, 1] - hand0
    slid = away @ along
    gaps = np.linalg.norm(away - np.maximum(slid, 0.0)[:, None] * along, axis=1)
    done = np.flatnonzero(slid >= length)
    return float(gaps[: done[0] + 1].max() if done.size else gaps.max()), done.size > 0


def drawing_scores(log, arm: Arm) -> dict:
    """
    Purpose:    How clean the figure 8 is, while everything works.
    Input:      log (rows, columns). arm.
    Output:     dict: hand_error_mm and joint_error_deg, both root mean square.
    Complexity: O(rows).
    Hazards:    Skips the reach: only rows of real drawing count, see draw_start in score_run.
    """
    q, want = columns(log, "q"), columns(log, "q_want")
    hands = np.array([arm.link2(row)[1] for row in q])
    wanted = np.array([arm.link2(row)[1] for row in want])
    error = np.remainder(want - q + np.pi, 2 * np.pi) - np.pi
    return {
        "hand_error_mm": 1000 * float(np.sqrt(((hands - wanted) ** 2).sum(axis=1).mean())),
        "joint_error_deg": float(np.degrees(np.sqrt((error**2).mean()))),
    }


def rescue_scores(log, arm: Arm, params: dict) -> dict:
    """
    Purpose:    How well the dead link was saved.
    Input:      log, rows from the snap onwards. arm. params.
    Output:     dict: crashed bool, closest_gap_cm (between surfaces), retrace_worst_cm,
                safe_after_s (None if never), final_sway_rad_s.
    Complexity: O(rows).
    Hazards:    Only checks the next arm, which is the closest one.
    """
    rules, size = params["fixed"]["scoring"], params["fixed"]["arm"]
    q, dq, time = columns(log, "q"), columns(log, "dq"), log[:, AT["time"]] - log[0, AT["time"]]
    ends = [arm.link2(row) for row in q]
    shoulder, next_arm = arm.shoulder, still_arm_links(params)
    thickness = 2 * size["link_radius_m"]

    gaps = [
        min(
            gap_between(start, end, *part)
            for start, end in ((elbow, hand), (shoulder, elbow))
            for part in (next_arm[1:], next_arm[:2])
        )
        for elbow, hand in ends
    ]
    outside = np.array([np.linalg.norm(h - shoulder) > rules["safe_radius_m"] for _, h in ends])
    settled = not outside[-1]
    last_out = np.flatnonzero(outside)[-1] + 1 if outside.any() else 0
    safe_after = float(time[min(last_out, len(time) - 1)]) if settled else None

    final = time > time[-1] - rules["final_window_s"]
    return {
        "crashed": bool(min(gaps) < thickness),
        "closest_gap_cm": 100 * float(min(gaps) - thickness),
        "retrace_worst_cm": 100 * worst_stray(ends)[0],
        "safe_after_s": safe_after,
        "final_sway_rad_s": float(np.abs(dq[final][:, 2:]).max()),
    }


def effort_scores(log, params: dict) -> dict:
    """
    Purpose:    How hard and how smoothly the motors worked, and how fast the maths was.
    Input:      log (rows, columns). params.
    Output:     dict: energy_nm2s, peak_torque_nm, at_limit_percent, shake_nm_s (torque change
                per second), compute_mean_us, compute_slow_us.
    Complexity: O(rows).
    Hazards:    compute times depend on the computer, so compare runs from one computer only.
    """
    rules = params["fixed"]["scoring"]
    limit = rules["torque_limit_share"] * params["fixed"]["arm"]["max_torque_nm"]
    time, given = log[:, AT["time"]], columns(log, "given")
    length = time[-1] - time[0]
    return {
        "energy_nm2s": float((given[:-1] ** 2).sum(axis=1) @ np.diff(time)),
        "peak_torque_nm": float(np.abs(given).max()),
        "at_limit_percent": 100 * float((np.abs(given) > limit).any(axis=1).mean()),
        "shake_nm_s": float(np.abs(np.diff(given, axis=0)).sum() / length),
        "compute_mean_us": float(log[:, AT["compute_us"]].mean()),
        "compute_slow_us": float(
            np.percentile(log[:, AT["compute_worst_us"]], rules["slow_share"])
        ),
    }


def score_run(log, arm: Arm, params: dict) -> dict:
    """
    Purpose:    Every score of one run.
    Input:      log (rows, columns). arm, the normal one. params.
    Output:     dict of scores. Rescue scores only if the elbow died in this run.
    Complexity: O(rows).
    Hazards:    A run that ended early (arm ran away) is marked finished = False.
    """
    timing, length = params["fixed"]["figure8"], params["fixed"]["scenarios"]
    time, failed = log[:, AT["time"]], log[:, AT["elbow_failed"]] > 0
    draw_start = timing["reach_s"] + timing["ramp_s"]
    drawing = (time >= draw_start) & ~failed
    scores = {"finished": True}
    if drawing.any():
        scores |= drawing_scores(log[drawing], arm)
    if failed.any():
        scores |= rescue_scores(log[failed], arm, params)
        watched = time[-1] - time[failed][0]
        scores["finished"] = bool(watched > length["after_snap_s"] - 1)
    else:
        scores["finished"] = bool(time[-1] > length["healthy_run_s"] - 1)
    return scores | effort_scores(log, params)
