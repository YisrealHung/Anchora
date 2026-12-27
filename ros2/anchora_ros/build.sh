#!/bin/bash
# Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
# build.sh WORKSPACE VCPKG_INSTALLED: builds the node with colcon in WORKSPACE, with the libraries that Anchora's own
# build made (its vcpkg_installed folder). Needs /opt/ros/jazzy and vcpkg in ~/vcpkg (or $VCPKG_ROOT).
set -e
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$1/src"
ln -sfn "$here" "$1/src/anchora_ros"
source /opt/ros/jazzy/setup.bash
cd "$1"
colcon build --packages-select anchora_ros --cmake-args -DCMAKE_BUILD_TYPE=Release -DANCHORA_ROOT="$here/../.." \
  -DCMAKE_TOOLCHAIN_FILE="${VCPKG_ROOT:-$HOME/vcpkg}/scripts/buildsystems/vcpkg.cmake" -DVCPKG_MANIFEST_MODE=OFF \
  -DVCPKG_INSTALLED_DIR="$2" -DPython3_EXECUTABLE=/usr/bin/python3
