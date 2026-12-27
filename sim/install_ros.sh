#!/bin/bash
# Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
# Installs ROS 2 Jazzy and Gazebo Harmonic on Ubuntu 24.04, following
# https://github.com/ros2/ros2_documentation/blob/jazzy/source/Installation/Ubuntu-Install-Debs.rst
# Needs sudo. About 0.6 GB to download, 2.8 GB installed. Nothing else is upgraded or removed on purpose:
# apt shows its list and asks before it starts.
set -euo pipefail
. /etc/os-release
[ "$VERSION_CODENAME" = noble ] || { echo "This is $PRETTY_NAME, not Ubuntu 24.04."; exit 1; }

version=1.3.0
sha256=f31d84adf5054c7d60ded0e82c0f776a77ea33af53d08f40b9ad7c94cca55296
dir=$(mktemp -d)
curl -fsSL -o "$dir/source.deb" \
  "https://github.com/ros-infrastructure/ros-apt-source/releases/download/$version/ros2-apt-source_$version.noble_all.deb"
echo "$sha256  $dir/source.deb" | sha256sum -c -
sudo dpkg -i "$dir/source.deb"  # the key and address of packages.ros.org
sudo apt-get update
sudo apt-get install ros-jazzy-ros-base ros-jazzy-ros-gz ros-jazzy-cv-bridge ros-jazzy-robot-state-publisher \
  ros-jazzy-xacro ros-dev-tools
set +u
. /opt/ros/jazzy/setup.bash
echo "Installed: ROS 2 $ROS_DISTRO, $(gz sim --versions | tail -1)"
