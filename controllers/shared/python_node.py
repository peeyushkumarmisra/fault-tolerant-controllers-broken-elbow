#!/usr/bin/env python3
"""
python_node.py
What:  Runs the two Python controllers (MPC and RL) in ROS 2. Same topics as controller_node.
Core:  none; the maths lives in controllers/mpc and controllers/rl
Shell: PythonNode, main
"""

import sys
import time as clock
from pathlib import Path

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float64, Float64MultiArray
from trajectory_msgs.msg import JointTrajectoryPoint

# the installed file is a link, so this finds the project folder
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from arena.quick_sim import JOINTS, make_controller  # noqa: E402

NANOSECONDS = 1e-9


class PythonNode(Node):
    """Joints and target in, torque out."""

    def __init__(self):
        """
        Purpose:    Builds the chosen controller and connects its topics.
        Input:      ROS parameters: controller, params_file.
        Output:     None.
        Complexity: A few seconds for MPC.
        Hazards:    FileNotFoundError if RL has not been trained.
        """
        super().__init__("controller")
        name = self.declare_parameter("controller", "").value
        self.controller = make_controller(name, self.declare_parameter("params_file", "").value)
        self.q, self.dq, self.failed, self.last = None, None, False, 0.0
        self.torque_out = self.create_publisher(Float64MultiArray, "/arm/torque_cmd", 1)
        self.compute_out = self.create_publisher(Float64, "/arm/compute_us", 1)
        self.create_subscription(JointState, "/joint_states", self.on_joints, 1)
        self.create_subscription(Bool, "/arm/elbow_failed", self.on_failed, 1)
        self.create_subscription(JointTrajectoryPoint, "/arm/reference", self.on_target, 1)

    def on_joints(self, message):
        """
        Purpose:    Keeps the newest angles and speeds, in our own joint order.
        Input:      message JointState, in any order.
        Output:     None.
        Complexity: O(joints).
        Hazards:    ValueError if a joint is missing.
        """
        at = [message.name.index(joint) for joint in JOINTS]
        self.q = [message.position[i] for i in at]
        self.dq = [message.velocity[i] for i in at]

    def on_failed(self, message):
        """
        Purpose:    Remembers whether the elbow is dead.
        Input:      message Bool.
        Output:     None.
        Complexity: O(1).
        Hazards:    None.
        """
        self.failed = message.data

    def on_target(self, message):
        """
        Purpose:    One control step. The controller works out the target from the time.
        Input:      message JointTrajectoryPoint.
        Output:     None; publishes torque and compute time.
        Complexity: One controller step.
        Hazards:    While MPC plans, older messages are dropped on purpose.
        """
        if self.q is None:
            return
        stamp = message.time_from_start
        now = stamp.sec + stamp.nanosec * NANOSECONDS
        start = clock.perf_counter()
        torque = self.controller.command(self.q, self.dq, now, self.failed, now - self.last)
        spent = (clock.perf_counter() - start) * 1e6
        self.last = now
        self.torque_out.publish(Float64MultiArray(data=[float(x) for x in torque]))
        self.compute_out.publish(Float64(data=spent))


def main():
    """
    Purpose:    Starts MPC or RL.
    Input:      None; ROS 2 reads the command line.
    Output:     None.
    Complexity: O(run time).
    Hazards:    None.
    """
    rclpy.init()
    rclpy.spin(PythonNode())


if __name__ == "__main__":
    main()
