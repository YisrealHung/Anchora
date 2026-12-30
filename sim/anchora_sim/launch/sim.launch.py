# Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
"""Gazebo with the robot, and optionally the recorder.

ros2 launch anchora_sim sim.launch.py worlds:=DIR world:=building cameras:=4 imu:=true seed:=1 route:=loop out:=DIR
With stereo:=0.095 every camera has a second one 95 mm to its right; focal:=377 sets the focal length in pixels.
Without `out` nothing is recorded and the simulation runs. The worlds are made by make_worlds.py.
"""
import pathlib

import xacro
import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, ExecuteProcess, OpaqueFunction, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

CAMERAS = ("front", "back", "left", "right")


def setup(context):
    get = lambda name: LaunchConfiguration(name).perform(context)
    share = pathlib.Path(get_package_share_directory("anchora_sim"))
    world, record = get("world"), bool(get("out"))
    route = get("route")  # a name in routes/ or a file
    route_file = pathlib.Path(route) if route.endswith(".yaml") else share / "routes" / f"{world}_{route}.yaml"
    x, y, yaw = yaml.safe_load(route_file.read_text())["start"]
    cameras = CAMERAS[:int(get("cameras"))]
    robot = xacro.process_file(str(share / "urdf/robot.urdf.xacro"),
                               mappings={k: get(k) for k in ("cameras", "imu", "seed", "stereo", "focal")}).toxml()
    topics = [f"/{c}/{k}@sensor_msgs/msg/Image[gz.msgs.Image" for c in cameras
              for k in ("image", "depth_image", *(["right_image"] if float(get("stereo")) > 0 else []))]
    topics += ["/imu@sensor_msgs/msg/Imu[gz.msgs.IMU", "/true_odometry@nav_msgs/msg/Odometry[gz.msgs.Odometry",
               "/wheel_odometry@nav_msgs/msg/Odometry[gz.msgs.Odometry", "/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist",
               "/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock", f"/world/{world}/control@ros_gz_interfaces/srv/ControlWorld"]
    gazebo = ExecuteProcess(
        cmd=["gz", "sim", "-s", "-v", "2", "--seed", get("seed")] + ([] if record else ["-r"]) + [f"{get('worlds')}/{world}.sdf"],
        # In WSL2 the graphics card is used only when asked for.
        additional_env={"GALLIUM_DRIVER": "d3d12", "MESA_D3D12_DEFAULT_ADAPTER_NAME": "NVIDIA"} if pathlib.Path("/dev/dxg").exists() else {},
        output="log")
    actions = [
        gazebo,
        Node(package="ros_gz_sim", executable="create", output="log",
             arguments=["-world", world, "-string", robot, "-name", "robot", "-x", str(x), "-y", str(y), "-z", "0.005", "-Y", str(yaw)]),
        Node(package="ros_gz_bridge", executable="parameter_bridge", output="log", arguments=topics),
        Node(package="robot_state_publisher", executable="robot_state_publisher", output="log",
             parameters=[{"robot_description": robot, "use_sim_time": True}]),
    ]
    if record:
        recorder = Node(package="anchora_sim", executable="record.py", output="screen", additional_env={"PYTHONUNBUFFERED": "1"},
                        parameters=[{"robot_description": robot, "route": str(route_file), "out": get("out"), "world": world,
                                     "seed": int(get("seed")), "focal": float(get("focal")), "max_seconds": float(get("max_seconds"))}])
        actions += [recorder, RegisterEventHandler(OnProcessExit(target_action=recorder, on_exit=[EmitEvent(event=Shutdown())]))]
    return actions


def generate_launch_description():
    defaults = {"worlds": "", "world": "building", "route": "loop", "cameras": "4", "imu": "true", "seed": "1", "out": "",
                "max_seconds": "0", "stereo": "0", "focal": "525"}
    return LaunchDescription([DeclareLaunchArgument(k, default_value=v) for k, v in defaults.items()] + [OpaqueFunction(function=setup)])
