# MyVO

A CPU real-time visual odometry library under the Apache-2.0 license, written from
published papers only (no GPL code). Development plan, architecture and phases: see
the development report and `docs/design/`.

Status: phase 0–6 (project setup, camera models, calibration tooling, recording,
front-end feature tracking, monocular initialization, PnP tracking with keyframes,
sliding-window bundle adjustment with marginalization in a background thread,
rotation-only handling and segment chaining after tracking loss, rotation-predicted
KLT and optional rolling shutter correction, RGB-D with metric scale).
`myvo_run --csv` writes per-frame stage timings (front end parts, depth, PnP, keyframe,
BA merge); RGB-D runs at p95 16–18 ms per frame on TUM fr1 (i5-8300H).

## Layout

```
include/myvo/camera        camera models (pinhole + Brown-Conrady / rational, Kannala-Brandt)
include/myvo/calibration   rig.yaml, importers, mode resolution, sanity checks, board tools
include/myvo/io            webcam, EuRoC reader, recorder
include/myvo/frontend      grid Shi-Tomasi detection, pyramidal KLT tracker, epipolar RANSAC
include/myvo/geometry      two-view geometry: DLT triangulation, Sampson / transfer errors, GRIC
include/myvo/initialization  monocular initialization (E vs H by GRIC, pose hypotheses)
include/myvo/odometry      PnP tracking, keyframes, continuous triangulation
include/myvo/optimization  sliding-window BA (Ceres, DENSE_SCHUR) and Schur marginalization
include/myvo/depth         depth units, own depth-to-color alignment, per-feature depth sampling
include/myvo/evaluation    TUM trajectories, Umeyama alignment, ATE / RPE
apps/                      myvo_calib, myvo_record, myvo_track, myvo_run, myvo_eval
tests/                     GoogleTest unit tests
docs/design/               clean-room design notes (written before the code)
scripts/                   dependency setup, build, license gate
```

`myvo_core` (camera + calibration) depends only on Eigen and yaml-cpp, so it builds on
targets without OpenCV. `myvo_vision` adds OpenCV for sensors and calibration boards.

## Build on Windows

Requirements: Visual Studio 2022 with the C++ workload (it ships CMake and Ninja), Git, Python 3.

```powershell
.\scripts\setup_deps.ps1      # clones vcpkg to D:\vcpkg, builds dependencies, checks licenses
.\scripts\build.ps1           # configure + build + run unit tests
```

Binaries end up in `build/windows-msvc/`.

## Calibrating a webcam

```powershell
# 1. Board: writes config/board_charuco.yaml if missing and renders a printable PNG
myvo_calib board --board config/board_charuco.yaml -o board.png

# 2a. Calibrate with MyVO (live; SPACE/auto capture, C to finish)
myvo_calib calibrate --board config/board_charuco.yaml --camera 0 -o rig.yaml --ros-out ost.yaml

# 2b. ...or import an existing ROS camera_calibration result
myvo_calib import ost.yaml -o rig.yaml

# 3. Check the result on new views
myvo_calib validate --rig rig.yaml --board config/board_charuco.yaml --camera 0

# 4. See what a mode will use
myvo_calib report --rig rig.yaml --mode mono --width 640 --height 480
```

Keep autofocus off and use the same resolution for calibration and runtime.

## Recording

```powershell
myvo_record --camera 0 -o recordings/desk_01    # R to start/stop, Q to quit
```

Recordings use the EuRoC folder layout, so they replay with the same reader as the
public datasets.

## Feature tracking

```powershell
# Live, with calibration (essential-matrix RANSAC). Q quit, SPACE pause, G grid.
myvo_track --camera 0 --rig rig.yaml

# Recorded sequence or EuRoC dataset, no window, summary + per-frame CSV
myvo_track --euroc recordings/desk_01 --rig rig.yaml --headless --csv track_stats.csv
```

Parameters live in `config/frontend.yaml` (`--config`). Without `--rig` the tool still
runs, using the fundamental matrix in pixels for outlier rejection.

## Monocular initialization

```powershell
# Move the camera sideways (rotation alone cannot create depth). R restarts.
myvo_track --camera 0 --rig rig.yaml --init --ply initial_map.ply
```

Each attempt prints the chosen model (essential / homography), GRIC scores, parallax and
the failure reason if any. The PLY file (landmarks plus both camera centers) opens in
MeshLab or CloudCompare.

## Visual odometry

```powershell
# Live: left the image (green = landmarks used by the pose), right a top view of the path.
myvo_run --camera 0 --rig rig.yaml --trajectory trajectory.txt

# Dataset, then accuracy against ground truth (each segment aligned with Sim(3))
myvo_run --tum <TUM sequence dir> --rig config/rig_tum_fr1.yaml --headless --trajectory traj.txt
myvo_eval --estimate traj.txt --groundtruth <TUM sequence dir>/groundtruth.txt
```

Parameters: `config/frontend.yaml`, `config/initializer.yaml`, `config/odometry.yaml`.
A monocular trajectory has no metric scale. After tracking is lost the odometry
re-initializes and starts a new segment; if the loss lasted under a second, the new
segment continues in the previous one's frame and scale (`--merge-segments` in
myvo_eval evaluates such a trajectory with a single alignment).

## RGB-D

```powershell
# Metric trajectory from color + depth (TUM sequences carry depth.txt)
myvo_run --tum <TUM sequence dir> --rig config/rig_tum_fr1.yaml --mode rgbd --trajectory traj.txt
myvo_eval --estimate traj.txt --groundtruth <TUM sequence dir>/groundtruth.txt --se3

# Depth calibration checks
myvo_calib validate-rgbd --rig rig.yaml --board board.yaml --tum <sequence with a board>
myvo_run --tum <TUM sequence dir> --rig rig.yaml --depth-check   # monocular, no board needed
```

The rig's `depth` section gives the scale, range and noise model; a depth camera that
is not aligned to the color camera is aligned by MyVO from `cameras.<depth camera>` and
`depth.T_color_depth`.

## Validation on public data

```powershell
myvo_track --tum <TUM sequence dir> --rig config/rig_tum_fr1.yaml --headless --init --init-repeat --init-log init.csv
python scripts/eval_init_tum.py init.csv <TUM sequence dir>/groundtruth.txt
```

Results and the parameter study are in `docs/validation/`. Datasets are kept outside the
repository and are not redistributed.

## License gate

`scripts/check_licenses.py` fails on any GPL / LGPL / AGPL dependency and on source
text that suggests copied code. `setup_deps.ps1` runs it after every install. Adding
a dependency also means adding a row to `THIRD_PARTY_NOTICES.md`.
