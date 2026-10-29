#!/usr/bin/env bash
# Linux counterpart of setup_deps.ps1: clones and bootstraps vcpkg, builds the dependencies
# from source and runs the license check.
#
# Usage: scripts/setup_deps.sh [--gui]
#   VCPKG_ROOT   where vcpkg lives (default ~/vcpkg)
#   VCPKG_MAX_CONCURRENCY  parallel compile jobs (default: one per 2 GB of memory, at least 1)
#   --gui        also build GTK for the live tools' windows (feature linux-gui); not needed headless
#
# Distribution packages are not used: Ubuntu's Ceres links SuiteSparse (LGPL / GPL parts, refused by
# the license check) and its OpenCV is older than the 4.7 the project needs.
set -euo pipefail

project_dir="$(cd "$(dirname "$0")/.." && pwd)"
export VCPKG_ROOT="${VCPKG_ROOT:-$HOME/vcpkg}"
triplet=x64-linux
features=()
[[ "${1:-}" == "--gui" ]] && features=(--x-feature=linux-gui)

if [[ -z "${VCPKG_MAX_CONCURRENCY:-}" ]]; then
  memory_gb=$(awk '/MemTotal/ { print int($2 / 1048576) }' /proc/meminfo)
  export VCPKG_MAX_CONCURRENCY=$(( memory_gb / 2 > 0 ? memory_gb / 2 : 1 ))
fi

if [[ ! -x "$VCPKG_ROOT/vcpkg" ]]; then
  [[ -d "$VCPKG_ROOT" ]] || git clone https://github.com/microsoft/vcpkg.git "$VCPKG_ROOT"
  "$VCPKG_ROOT/bootstrap-vcpkg.sh" -disableMetrics
fi

cd "$project_dir"
echo "vcpkg: $VCPKG_ROOT, $VCPKG_MAX_CONCURRENCY parallel jobs"
"$VCPKG_ROOT/vcpkg" install --triplet "$triplet" "${features[@]}"
python3 scripts/check_licenses.py --installed "vcpkg_installed/$triplet" --source .

echo
echo "Dependencies ready. For new terminals: export VCPKG_ROOT=$VCPKG_ROOT, then scripts/build.sh"
