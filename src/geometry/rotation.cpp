// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/geometry/rotation.hpp"

#include <Eigen/Geometry>

namespace anchora {

Eigen::Matrix3d expSO3(const Eigen::Vector3d& w) {
  const double angle = w.norm();
  if (angle < 1e-12) return Eigen::Matrix3d::Identity();
  return Eigen::AngleAxisd(angle, w / angle).toRotationMatrix();
}

Eigen::Vector3d logSO3(const Eigen::Matrix3d& R) {
  const Eigen::AngleAxisd aa(R);
  return aa.angle() * aa.axis();
}

Eigen::Vector3d angularVelocity(const Eigen::Matrix3d& R_wc0, const Eigen::Matrix3d& R_wc1, double dt) {
  if (dt <= 0.0) return Eigen::Vector3d::Zero();
  return logSO3(R_wc0.transpose() * R_wc1) / dt;
}

Eigen::Vector3d rollingShutterCorrect(const Eigen::Vector3d& bearing, double row, int height, double readout_s,
                                      const Eigen::Vector3d& omega) {
  if (readout_s <= 0.0 || height <= 0) return bearing;
  const double t = (row - (height - 1) / 2.0) / height * readout_s;
  // The row's camera is the center camera rotated by exp(omega * t); its bearing seen
  // from the center camera is rotated back accordingly.
  return expSO3(omega * t) * bearing;
}

}  // namespace anchora
