// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
// IMU samples between two times summed up to one relative motion, after Forster et al., "On-Manifold
// Preintegration for Real-Time Visual-Inertial Odometry" (T-RO 2017). See docs/design/18_rgbd_imu.md.
#pragma once

#include "anchora/calibration/rig.hpp"

#include <Eigen/Core>

#include <cstdint>
#include <deque>
#include <vector>

namespace anchora {

struct ImuSample {
  int64_t timestamp_ns = 0;                         // on the camera's clock
  Eigen::Vector3d gyro = Eigen::Vector3d::Zero();   // rad/s
  Eigen::Vector3d acc = Eigen::Vector3d::Zero();    // m/s^2, specific force: at rest it points up
};

struct ImuBias {
  Eigen::Vector3d gyro = Eigen::Vector3d::Zero();
  Eigen::Vector3d acc = Eigen::Vector3d::Zero();
};

Eigen::Matrix3d crossMatrix(const Eigen::Vector3d& v);  // crossMatrix(v) * x = v x x

// Motion of the IMU from time i to j, without gravity and in its frame at i:
// R_j = R_i dR, v_j = v_i + g dt + R_i dv, p_j = p_i + v_i dt + g dt^2 / 2 + R_i dp.
struct Preintegration {
  double dt = 0.0;
  Eigen::Matrix3d dR = Eigen::Matrix3d::Identity();
  Eigen::Vector3d dv = Eigen::Vector3d::Zero(), dp = Eigen::Vector3d::Zero();
  // Derivatives with respect to the bias it was computed with.
  Eigen::Matrix3d dR_dbg = Eigen::Matrix3d::Zero(), dv_dbg = Eigen::Matrix3d::Zero(), dv_dba = Eigen::Matrix3d::Zero();
  Eigen::Matrix3d dp_dbg = Eigen::Matrix3d::Zero(), dp_dba = Eigen::Matrix3d::Zero();
  Eigen::Matrix<double, 9, 9> covariance = Eigen::Matrix<double, 9, 9>::Zero();  // of rotation, dv, dp

  // One more step with a constant rate and specific force (bias already removed).
  void step(const Eigen::Vector3d& gyro, const Eigen::Vector3d& acc, double seconds, const ImuNoise& noise);
};

// The samples of the last while, in time order.
class ImuBuffer {
 public:
  void add(const ImuSample& sample);  // one that is not later than the last is ignored
  void dropBefore(int64_t timestamp_ns);
  bool empty() const { return samples_.empty(); }
  int64_t newest() const { return samples_.empty() ? 0 : samples_.back().timestamp_ns; }
  // False if the samples do not cover [from, to] or have a gap of more than kMaxGapNs.
  bool integrate(int64_t from_ns, int64_t to_ns, const ImuBias& bias, const ImuNoise& noise, Preintegration* out) const;

  static constexpr int64_t kMaxGapNs = 50'000'000;

 private:
  std::deque<ImuSample> samples_;
};

}  // namespace anchora
