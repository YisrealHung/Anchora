# Third-party components

Every dependency linked into Anchora must be under a permissive license. Add a row here
before adding a dependency, and run `scripts/check_licenses.py` after installing it.

| Component | Used for | License | Linked | Notes |
| --- | --- | --- | --- | --- |
| Eigen | Linear algebra | MPL-2.0 | yes (header only) | |
| yaml-cpp | Calibration and config files | MIT | yes | |
| OpenCV (main modules) | Image IO, KLT, geometry, calibration boards | Apache-2.0 | yes | No opencv_contrib, no nonfree, no FFmpeg backend |
| Ceres Solver 2.2 | Sliding-window bundle adjustment | BSD-3-Clause | yes | Built without SuiteSparse, CXSparse, LAPACK, METIS; CMake refuses a SuiteSparse build |
| glog | Logging (Ceres dependency) | BSD-3-Clause | yes | |
| gflags | Flags (glog dependency) | BSD-3-Clause | yes | |
| GoogleTest | Unit tests | BSD-3-Clause | tests only | Not shipped |

Planned (added when the phase that needs them starts):

| Component | Phase | License | Notes |
| --- | --- | --- | --- |
| DBoW3 or fbow | later | BSD | Vocabulary trained in-house |
| Kalibr | 8 | BSD-3-Clause | External tool only, results imported |

Not allowed: anything GPL / LGPL / AGPL, opencv_contrib `xfeatures2d` nonfree (SURF),
and data files shipped with GPL projects (for example ORB-SLAM vocabularies).
