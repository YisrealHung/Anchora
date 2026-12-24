// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <Eigen/Core>

#include <cstdint>

namespace anchora {

// One 6-DoF IMU reading (angular velocity in rad/s, specific force in m/s^2).
// Timestamps share the nanosecond clock domain with ImageFrame::timestamp_ns.
struct ImuSample {
  int64_t timestamp_ns = 0;
  Eigen::Vector3d gyro = Eigen::Vector3d::Zero();
  Eigen::Vector3d accel = Eigen::Vector3d::Zero();
};

}  // namespace anchora
