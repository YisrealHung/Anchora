# Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
"""ros2 launch anchora_ros anchora.launch.py rig:=rig.yaml anchora:=SOURCE_TREE cameras:=front,back use_imu:=true use_wheels:=true"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, SetEnvironmentVariable
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def setup(context):
    get = lambda name: LaunchConfiguration(name).perform(context)
    parameters = {"rig": get("rig"), "use_imu": get("use_imu") == "true", "use_wheels": get("use_wheels") == "true",
                  "use_sim_time": get("use_sim_time") == "true"}
    if get("anchora"):
        parameters["frontend_config"] = get("anchora") + "/config/frontend_orbbec.yaml"
        parameters["odometry_config"] = get("anchora") + "/config/odometry.yaml"
    if get("cameras"):
        parameters["cameras"] = get("cameras").split(",")
    # Room for images in the shared memory, unless there is a profile already (see the file).
    profiles = "FASTRTPS_DEFAULT_PROFILES_FILE"
    memory = os.path.join(get_package_share_directory("anchora_ros"), "config", "shared_memory.xml")
    first = [] if profiles in os.environ else [SetEnvironmentVariable(profiles, memory)]
    return first + [Node(package="anchora_ros", executable="anchora_node", output="screen", parameters=[parameters])]


def generate_launch_description():
    defaults = {"rig": "", "anchora": "", "cameras": "", "use_imu": "true", "use_wheels": "false", "use_sim_time": "false"}
    return LaunchDescription([DeclareLaunchArgument(k, default_value=v) for k, v in defaults.items()] + [OpaqueFunction(function=setup)])
