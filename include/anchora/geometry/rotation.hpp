// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
// Rotation helpers for motion prediction and rolling shutter correction.
// See docs/design/09_fast_rotation.md.
#pragma once

#include <Eigen/Core>

namespace anchora {

// Rotation matrix of the rotation vector w (axis * angle).
Eigen::Matrix3d expSO3(const Eigen::Vector3d& w);
// Rotation vector of R (inverse of expSO3 for angles below pi).
Eigen::Vector3d logSO3(const Eigen::Matrix3d& R);

// Angular velocity in the camera frame between two world-from-camera orientations
// dt seconds apart: R_wc1 = R_wc0 * exp(omega * dt).
Eigen::Vector3d angularVelocity(const Eigen::Matrix3d& R_wc0, const Eigen::Matrix3d& R_wc1, double dt);

// A rolling shutter exposes row `row` at t = (row - (height - 1) / 2) / height * readout
// relative to the frame center. Returns the bearing as the camera would see it at the
// frame center, assuming constant angular velocity omega (camera frame, rad/s).
Eigen::Vector3d rollingShutterCorrect(const Eigen::Vector3d& bearing, double row, int height, double readout_s,
                                      const Eigen::Vector3d& omega);

}  // namespace anchora
