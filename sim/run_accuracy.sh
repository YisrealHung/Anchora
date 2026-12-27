#!/bin/bash
# Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
# run_accuracy.sh ANCHORA_BUILD SOURCE_TREE RECORDING OUT ["1 2 3 4 5"] ["rgbd rgbd_imu"] ["1 2 3 4"]
# The third list also takes rgbd_wheels and rgbd_imu_wheels, with the odometry of the wheels; the last one is the
# numbers of cameras.
# 1-4 cameras, with and without the IMU, at the speed of the camera. 1 and 2 cameras: four runs at a time with four
# cores each. 3 and 4 cameras would fall behind the camera that way, so they run one at a time on the whole machine.
# Finished runs are skipped. Then: evaluate.py RECORDING OUT
set -u
build=$1 tree=$2 data=$3 out=$4 rounds=${5:-1 2 3 4 5} modes=${6:-rgbd rgbd_imu} counts=${7:-1 2 3 4}
mkdir -p "$out"
shared=() alone=()
for r in $rounds; do
  for m in $modes; do
    for c in $(for n in 1 2; do [[ " $counts " == *" $n "* ]] && echo front,back,left,right | cut -d, -f-$n; done); do shared+=("$c $m $r"); done
    for c in $(for n in 3 4; do [[ " $counts " == *" $n "* ]] && echo front,back,left,right | cut -d, -f-$n; done); do alone+=("$c $m $r"); done
  done
done
job() {
  local t=$out/$1.$2.$3 wheels=()
  [[ $2 == *_wheels ]] && wheels=(--wheels)
  [ -s "$t.ref" ] && return
  taskset -c "$4" "$build/anchora_run" --rig-dir "$data" --rig "$data/rig.yaml" --cameras "$1" --mode "${2%_wheels}" "${wheels[@]}" --headless --realtime \
    --config "$tree/config/frontend_orbbec.yaml" --odometry-config "$tree/config/odometry.yaml" --trajectory "$t.on" \
    --continuous-trajectory "$t.odom" --refined-trajectory "$t.ref" > "$t.log" 2>&1 || echo "FAILED $t"
}
for k in 0 1 2 3; do
  ( for ((i = k; i < ${#shared[@]}; i += 4)); do job ${shared[i]} $((4 * k))-$((4 * k + 3)); done ) &
done
wait
for j in "${alone[@]}"; do job $j 0-$(($(nproc) - 1)); done
echo "$(ls "$out"/*.ref 2>/dev/null | wc -l) of $((${#shared[@]} + ${#alone[@]})) runs in $out"
