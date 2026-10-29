#!/usr/bin/env bash
# Linux counterpart of build.ps1: configures, builds and tests with the linux-gcc preset.
# Usage: scripts/build.sh [--skip-tests] [--gui]     (VCPKG_ROOT defaults to ~/vcpkg)
#   --gui  build with the vcpkg feature linux-gui (GTK windows for the live tools)
set -euo pipefail

project_dir="$(cd "$(dirname "$0")/.." && pwd)"
export VCPKG_ROOT="${VCPKG_ROOT:-$HOME/vcpkg}"
run_tests=1
configure=()
for arg in "$@"; do
  case "$arg" in
    --skip-tests) run_tests=0 ;;
    --gui) configure+=(-DVCPKG_MANIFEST_FEATURES=linux-gui) ;;
    *) echo "unknown option $arg" >&2; exit 1 ;;
  esac
done

# The preset uses Ninja; without a system one, use the copy vcpkg fetches for its own builds.
if ! command -v ninja >/dev/null; then
  ninja_path="$("$VCPKG_ROOT/vcpkg" fetch ninja | tail -n 1)"
  export PATH="$(dirname "$ninja_path"):$PATH"
fi

cd "$project_dir"
cmake --preset linux-gcc "${configure[@]}"
cmake --build --preset linux-gcc
if [[ "$run_tests" == 1 ]]; then
  ctest --preset linux-gcc
fi
