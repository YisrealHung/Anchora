// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
// Rotations and pose differences in the tangent space, shared by the two solvers of the window.
#pragma once

#include <Eigen/Core>
#include <ceres/rotation.h>

#include <cmath>

namespace anchora {

using Vector6d = Eigen::Matrix<double, 6, 1>;

// The pose x relative to x0 in the tangent space at x0: [log(R R0^T), t - t0]. Unlike the
// difference of the rotation vectors it does not jump where a rotation reaches half a turn.
inline Vector6d poseDifference(const Vector6d& x, const Vector6d& x0) {
  Eigen::Matrix3d R, R0;
  ceres::AngleAxisToRotationMatrix(x.data(), R.data());
  ceres::AngleAxisToRotationMatrix(x0.data(), R0.data());
  const Eigen::Matrix3d relative = R * R0.transpose();
  Vector6d d;
  ceres::RotationMatrixToAngleAxis(relative.data(), d.data());
  d.tail<3>() = x.tail<3>() - x0.tail<3>();
  return d;
}

inline Eigen::Matrix3d skew(const Eigen::Vector3d& w) {
  Eigen::Matrix3d S;
  S << 0.0, -w.z(), w.y(), w.z(), 0.0, -w.x(), -w.y(), w.x(), 0.0;
  return S;
}

// Left Jacobian of SO(3): exp(w + dw) = exp(Jl(w) dw) exp(w). Invertible below a full turn.
inline Eigen::Matrix3d leftJacobian(const Eigen::Vector3d& w) {
  const double a = w.norm();
  const Eigen::Matrix3d S = skew(w);
  if (a < 1e-5) return Eigen::Matrix3d::Identity() + 0.5 * S;
  return Eigen::Matrix3d::Identity() + (1.0 - std::cos(a)) / (a * a) * S + (a - std::sin(a)) / (a * a * a) * S * S;
}

inline Eigen::Matrix3d leftJacobianInverse(const Eigen::Vector3d& w) {
  const double a = w.norm();
  const Eigen::Matrix3d S = skew(w);
  if (a < 1e-5) return Eigen::Matrix3d::Identity() - 0.5 * S;
  const double half = 0.5 * a;
  return Eigen::Matrix3d::Identity() - 0.5 * S + (1.0 - half * std::cos(half) / std::sin(half)) / (a * a) * S * S;
}

}  // namespace anchora
