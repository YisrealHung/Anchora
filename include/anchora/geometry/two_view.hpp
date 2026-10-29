// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
// Two-view geometry on normalized image coordinates (x/z, y/z).
// See docs/design/05_monocular_initialization.md.
#pragma once

#include <Eigen/Core>

#include <vector>

namespace anchora {

// Rigid motion taking points from frame A to frame B: X_b = R * X_a + t.
struct Pose {
  Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
  Eigen::Vector3d t = Eigen::Vector3d::Zero();

  Eigen::Vector3d apply(const Eigen::Vector3d& x) const { return R * x + t; }
  // Position of frame B's origin expressed in frame A.
  Eigen::Vector3d centerInA() const { return -R.transpose() * t; }
};

// Linear (DLT) triangulation of one point seen at `in_a` in frame A (camera [I|0]) and
// `in_b` in frame B (camera [R|t]). Returns false for a point at infinity.
bool triangulateDlt(const Eigen::Vector2d& in_a, const Eigen::Vector2d& in_b, const Pose& b_from_a,
                    Eigen::Vector3d* point_in_a);

// Angle in degrees between the two viewing rays of `point_in_a`.
double parallaxDeg(const Eigen::Vector3d& point_in_a, const Pose& b_from_a);

// Angle in degrees between the observed rays once the rotation is removed; it measures
// the parallax created by translation alone and is ~0 under pure rotation.
double rotationCompensatedParallaxDeg(const Eigen::Vector2d& in_a, const Eigen::Vector2d& in_b,
                                      const Eigen::Matrix3d& R_b_from_a);

// Squared Sampson distance of a correspondence to the epipolar constraint b^T E a = 0.
double sampsonErrorSq(const Eigen::Matrix3d& E, const Eigen::Vector2d& a, const Eigen::Vector2d& b);

// Mean of the squared forward (a -> b) and backward (b -> a) transfer errors of b ~ H a.
double homographyTransferErrorSq(const Eigen::Matrix3d& H, const Eigen::Vector2d& a, const Eigen::Vector2d& b);

// Torr's Geometric Robust Information Criterion for two-view correspondences (r = 4).
// `errors_sq` are squared residuals in the same units as `sigma`; d is the dimension of
// the model's manifold (H: 2, E/F: 3) and k its number of parameters (H: 8, E: 5).
double gric(const std::vector<double>& errors_sq, double sigma, int d, int k);

// Angle in degrees of the rotation R_a * R_b^T.
double rotationAngleDeg(const Eigen::Matrix3d& R_a, const Eigen::Matrix3d& R_b);

}  // namespace anchora
