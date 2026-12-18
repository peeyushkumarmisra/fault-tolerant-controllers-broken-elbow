"""
demo.launch.py
What:  Starts one run in Gazebo: ten arms, one of them alive.
Core:  none
Shell: start, generate_launch_description

ros2 launch broken_elbow demo.launch.py controller:=smc scenario:=elbow_failure snap:=centre
"""

import sys
import tempfile
from pathlib import Path

import xacro
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    OpaqueFunction,
    RegisterEventHandler,
    Shutdown,
)
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

# the installed file is a link, so this finds the project folder
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from arena.places import arm_places  # noqa: E402
from arena.quick_sim import CONTROLLERS, PYTHON_CONTROLLERS, SCENARIOS, SNAPS  # noqa: E402
from controllers.shared.arm import ARM_FILE, PARAMS_FILE, load_params, load_urdf  # noqa: E402


def start(context):
    """
    Purpose:    Builds the world and the ten arms for the chosen case.
    Input:      context, with the launch arguments.
    Output:     list of everything to start.
    Complexity: O(arms).
    Hazards:    The order matters: first the arm, then its motors, then referee and controller.
    """
    choice = {
        name: LaunchConfiguration(name).perform(context)
        for name in ("controller", "scenario", "snap", "window")
    }
    numbers = {"params_file": str(PARAMS_FILE)}
    world = Path(tempfile.mkdtemp()) / "arena.sdf"
    world.write_text(
        xacro.process_file(str(ROOT / "arena" / "arena.sdf.xacro"), mappings=numbers).toxml()
    )
    flags = "-r" if choice["window"] == "true" else "-r -s"

    # every controller owns one corner of the decagon
    live = CONTROLLERS.index(choice["controller"])
    spawn, live_urdf = [], ""
    for number, place in enumerate(arm_places(load_params(), live)):
        options = numbers | {name: str(value).lower() for name, value in place.items()}
        if place["live"]:
            options |= {
                "gazebo": "true",
                "motors_file": str(ROOT / "arena" / "motors.yaml"),
                "heavy": str(choice["scenario"] == "heavy_load").lower(),
            }
        urdf = xacro.process_file(str(ARM_FILE), mappings=options).toxml()
        live_urdf = urdf if place["live"] else live_urdf
        name = f"arm{number + 1}_{CONTROLLERS[number]}"
        spawn.append(
            Node(
                package="ros_gz_sim",
                executable="create",
                arguments=["-string", urdf, "-name", name],
            )
        )

    sim_time = {"use_sim_time": True}
    # the controller only knows the normal arm, never the hidden weight
    shared = {
        "params_file": str(PARAMS_FILE),
        "robot_description": load_urdf(),
        "controller": choice["controller"],
    } | sim_time
    program = "python_node.py" if choice["controller"] in PYTHON_CONTROLLERS else "controller_node"
    referee = Node(
        package="broken_elbow",
        executable="referee_node",
        output="screen",
        parameters=[
            shared
            | {
                "scenario": choice["scenario"],
                "snap": choice["snap"],
                "results": str(ROOT / "results"),
            }
        ],
        on_exit=Shutdown(),
    )
    controller = Node(
        package="broken_elbow", executable=program, output="screen", parameters=[shared]
    )
    motors = Node(
        package="controller_manager",
        executable="spawner",
        arguments=["joint_state_broadcaster", "torque"],
    )
    return [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                [FindPackageShare("ros_gz_sim"), "/launch/gz_sim.launch.py"]
            ),
            launch_arguments={"gz_args": f"{flags} {world}"}.items(),
        ),
        Node(
            package="ros_gz_bridge",
            executable="parameter_bridge",
            arguments=["/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock"],
        ),
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            parameters=[{"robot_description": live_urdf} | sim_time],
        ),
        *spawn,
        RegisterEventHandler(OnProcessExit(target_action=spawn[live], on_exit=[motors])),
        RegisterEventHandler(OnProcessExit(target_action=motors, on_exit=[referee, controller])),
    ]


def generate_launch_description():
    """
    Purpose:    The choices you can make on the command line.
    Input:      None.
    Output:     LaunchDescription.
    Complexity: O(1).
    Hazards:    None.
    """
    return LaunchDescription(
        [
            DeclareLaunchArgument("controller", choices=list(CONTROLLERS)),
            DeclareLaunchArgument(
                "scenario", default_value="elbow_failure", choices=list(SCENARIOS)
            ),
            DeclareLaunchArgument("snap", default_value="centre", choices=list(SNAPS)),
            DeclareLaunchArgument("window", default_value="true", choices=["true", "false"]),
            OpaqueFunction(function=start),
        ]
    )
