// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
// Rotation helpers for motion prediction and rolling shutter correction.
// See docs/design/09_fast_rotation.md.
#pragma once

#include <Eigen/Core>

#include <cstdint>
#include <vector>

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

// Rotation of a camera between two views from 2D-2D correspondences alone (no depth, no
// translation): the bearings of a pure rotation satisfy b_cur = R * b_ref
// (docs/design/14_rotation_only.md).
struct RotationFit {
  bool success = false;
  Eigen::Matrix3d R_cur_from_ref = Eigen::Matrix3d::Identity();
  std::vector<uint8_t> inlier;  // one flag per correspondence
  int inliers = 0;
  double rms_px = 0.0;  // of the inliers
};

// `ref[i]` and `cur[i]` are normalized image coordinates (x/z, y/z) of one point. Robust by
// RANSAC over 2-point samples, then refined on all inliers (Kabsch). A point is an inlier
// if R * b_ref lands within `threshold_px` of the observation (`focal_px` converts the
// normalized residual to pixels). Deterministic for the same input.
RotationFit estimateRotation(const std::vector<Eigen::Vector2d>& ref, const std::vector<Eigen::Vector2d>& cur,
                             double focal_px, double threshold_px, int max_iterations = 200);

}  // namespace anchora
