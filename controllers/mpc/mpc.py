"""
mpc.py
What:  Model predictive control: plans the next half second again and again, within the torque
       limit, and uses the first piece of every plan.
Core:  arm_equations, build_planner (they only build formulas)
Shell: Mpc (it keeps its last plan between calls)
"""

import casadi as ca
import numpy as np

from controllers.shared.bridge import Run

JOINTS = 4
ALIVE = 2  # base and shoulder still work after the snap
STATES = 2 * JOINTS


def arm_equations(params: dict) -> tuple[ca.Function, ca.Function]:
    """
    Purpose:    The arm's equations as formulas, so the planner can look ahead.
    Input:      params dict.
    Output:     move(state (8,), torque (4,)) -> change of state (8,).
                points(q (4,)) -> elbow (3,) m, hand (3,) m, from the shoulder.
    Complexity: O(1) to evaluate.
    Hazards:    Must match the URDF; test_mpc.py compares the two.
    """
    size = params["fixed"]["arm"]
    q, dq, torque = ca.SX.sym("q", JOINTS), ca.SX.sym("dq", JOINTS), ca.SX.sym("u", JOINTS)
    base, tip = q[0], q[1] + q[2]
    up = ca.vertcat(0, 0, 1)
    ahead = ca.vertcat(ca.cos(base), ca.sin(base), 0)
    side = ca.vertcat(-ca.sin(base), ca.cos(base), 0)
    link1 = ca.cos(q[1]) * ahead + ca.sin(q[1]) * up
    ball_x = ca.cos(tip) * ahead + ca.sin(tip) * up
    ball_z = -ca.sin(tip) * ahead + ca.cos(tip) * up
    elbow = size["link1_length_m"] * link1
    hand = elbow + size["link2_length_m"] * (ca.cos(q[3]) * ball_x + ca.sin(q[3]) * side)

    # movement energy: two point weights, plus the spin of the turret and both links
    spin1 = dq[0] * up - dq[1] * side
    spin2 = spin1 - dq[2] * side + dq[3] * ball_z
    elbow_speed, hand_speed = ca.jtimes(elbow, q, dq), ca.jtimes(hand, q, dq)
    moving = (
        size["link1_mass_kg"] * ca.sumsqr(elbow_speed)
        + size["link2_mass_kg"] * ca.sumsqr(hand_speed)
        + size["link_inertia_kgm2"] * (ca.sumsqr(spin1) + ca.sumsqr(spin2))
        + size["turret_inertia_kgm2"] * dq[0] ** 2
    ) / 2
    lifted = size["gravity_m_s2"] * (
        size["link1_mass_kg"] * elbow[2] + size["link2_mass_kg"] * hand[2]
    )

    inertia = ca.hessian(moving, dq)[0]
    push = ca.mtimes(inertia, dq)
    bias = ca.jtimes(push, q, dq) - ca.gradient(moving, q) + ca.gradient(lifted, q)
    accel = ca.solve(inertia, torque - bias)
    move = ca.Function("move", [ca.vertcat(q, dq), torque], [ca.vertcat(dq, accel)])
    return move, ca.Function("points", [q], [elbow, hand])


def build_planner(params: dict, rescue: bool):
    """
    Purpose:    Writes the planning problem once, so each solve is fast.
    Input:      params dict. rescue, False for the figure 8, True after the snap.
    Output:     (solver, lower, upper): the solver and the limits of its unknowns.
    Complexity: O(steps ahead) to build.
    Hazards:    Unknowns are stacked as all torques, then all states.
    """
    gains, limit = params["tunable"]["mpc"], params["fixed"]["arm"]["max_torque_nm"]
    steps, length = int(gains["steps_ahead"]), gains["step_s"]
    move, points = arm_equations(params)
    start = ca.SX.sym("start", STATES)
    # figure 8: wanted states, one per step. Rescue: the dead link's old hand and direction
    goal = ca.SX.sym("goal", STATES, steps) if not rescue else ca.SX.sym("goal", 8, 1)
    torques, states = ca.SX.sym("u", JOINTS, steps), ca.SX.sym("x", STATES, steps)

    cost, rules, last = 0, [], start
    for k in range(steps):
        torque, state = torques[:, k], states[:, k]
        middle = last + length / 2 * move(last, torque)
        rules.append(state - (last + length * move(middle, torque)))
        if rescue:
            hand = points(state[:JOINTS])[1]
            from_old = hand - goal[:3]
            off_line = from_old - ca.dot(from_old, goal[3:6]) * goal[3:6]
            cost += gains["rescue_retrace_cost"] * ca.sumsqr(off_line)
            cost += gains["rescue_shoulder_cost"] * (state[1] - goal[6]) ** 2
            cost += gains["rescue_base_cost"] * (state[0] - goal[7]) ** 2
            cost += gains["rescue_speed_cost"] * ca.sumsqr(state[JOINTS:])
            cost += gains["rescue_torque_cost"] * ca.sumsqr(torque)
        else:
            error = state - goal[:, k]
            cost += gains["angle_cost"] * ca.sumsqr(error[:JOINTS])
            cost += gains["speed_cost"] * ca.sumsqr(error[JOINTS:])
            cost += gains["torque_cost"] * ca.sumsqr(torque)
        last = state

    problem = {
        "x": ca.veccat(torques, states), "p": ca.veccat(start, goal), "f": cost,
        "g": ca.vertcat(*rules),
    }  # fmt: skip
    quiet = {"ipopt.print_level": 0, "print_time": 0, "ipopt.sb": "yes", "expand": True}
    fast = {"ipopt.max_iter": 30, "ipopt.warm_start_init_point": "yes", "ipopt.tol": 1e-4}
    solver = ca.nlpsol("planner", "ipopt", problem, quiet | fast)

    # the plan may never use more torque than the gate allows, nor a dead motor
    top = np.full(JOINTS, limit)
    if rescue:
        top[ALIVE:] = 0.0
    free = np.full(STATES * steps, np.inf)
    return solver, np.r_[np.tile(-top, steps), -free], np.r_[np.tile(top, steps), free]


class Mpc:
    """Plans ahead. The same two calls as every other controller."""

    def __init__(self, params: dict, params_path):
        """
        Purpose:    Builds both planners.
        Input:      params dict. params_path, for the figure 8 it has to look ahead on.
        Output:     None.
        Complexity: A few seconds, once.
        Hazards:    Needs the C++ code to be built (figure 8).
        """
        self.params, self.gains = params, params["tunable"]["mpc"]
        self.steps = int(self.gains["steps_ahead"])
        self.figure8 = Run("none", params_path, "")
        self.move, self.points = arm_equations(params)
        self.draw = build_planner(params, rescue=False)
        self.save = build_planner(params, rescue=True)
        self.reset()

    def reset(self):
        """
        Purpose:    Forgets the last plan, for a new run.
        Input:      None.
        Output:     None.
        Complexity: O(1).
        Hazards:    None.
        """
        self.next_solve, self.torque, self.guess, self.rescue_goal = (
            0.0,
            np.zeros(JOINTS),
            None,
            None,
        )

    def command(self, q, dq, time: float, failed: bool, dt: float) -> np.ndarray:
        """
        Purpose:    Torque now: the first piece of the newest plan.
        Input:      q (4,) rad. dq (4,) rad/s. time s. failed, True after the snap. dt s.
        Output:     (4,) N m.
        Complexity: One planning problem every solve_every_s, O(1) in between.
        Hazards:    Between plans the torque is held, so a slow computer makes it clumsy.
        """
        if failed and self.rescue_goal is None:
            self.rescue_goal = self._line_to_retrace(q)
            self.guess, self.next_solve = None, time
        if time >= self.next_solve:
            self._plan(np.r_[q, dq], time, failed)
            self.next_solve = time + self.gains["solve_every_s"]
        return self.torque

    def _line_to_retrace(self, q):
        # old hand, direction from old hand to old elbow, where shoulder and base should go
        elbow, hand = (np.asarray(p).ravel() for p in self.points(q))
        along = (elbow - hand) / np.linalg.norm(elbow - hand)
        target = np.radians(self.params["tunable"]["rescue_path"]["target_shoulder_deg"])
        return np.r_[hand, along, target, q[0]]

    def _plan(self, state, time, failed):
        # turn endless joints back to the same lap as the targets
        state = state.copy()
        state[:JOINTS] = np.remainder(state[:JOINTS] + np.pi, 2 * np.pi) - np.pi
        if failed:
            # the dead link may hang past half a turn, so keep it on one side
            state[2] -= 2 * np.pi * (state[2] > np.pi / 2)
            (solver, low, high), goal = self.save, self.rescue_goal
        else:
            ahead = time + self.gains["step_s"] * np.arange(1, self.steps + 1)
            goal = np.concatenate([self.figure8.target(t)[:2].ravel() for t in ahead])
            solver, low, high = self.draw
        if self.guess is None:
            still = np.tile(state, self.steps)
            self.guess = np.r_[np.zeros(JOINTS * self.steps), still]
        rules = np.zeros(STATES * self.steps)
        plan = solver(x0=self.guess, p=np.r_[state, goal], lbx=low, ubx=high, lbg=rules, ubg=rules)
        best = np.asarray(plan["x"]).ravel()
        # NEGATIVE SPACE
        if not np.isfinite(best).all():
            raise RuntimeError("MPC could not find a plan")
        self.guess, self.torque = best, best[:JOINTS]
