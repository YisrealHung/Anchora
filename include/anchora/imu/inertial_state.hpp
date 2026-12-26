// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
// Velocity, gravity and IMU biases from the last seconds of camera poses, and from them the pose while the
// camera sees nothing to track. See docs/design/18_rgbd_imu.md.
#pragma once

#include "anchora/geometry/two_view.hpp"
#include "anchora/imu/preintegration.hpp"

#include <vector>

namespace anchora {

struct TimedPose {
  int64_t timestamp_ns = 0;
  Pose cam_from_world;
};

class InertialState {
 public:
  // Throws std::invalid_argument without noise or T_cam_imu.
  explicit InertialState(const ImuCalibration& calibration);

  void add(const ImuSample& sample);  // with the IMU's own time
  // Fits the state to metric poses in one frame, oldest first. The biases and gravity (kept in the camera
  // frame, so the map may be moved in between) go on from the last fit. False if the poses are
  // too few or contradict the IMU: the state stays what it was after the last good fit.
  bool fit(const std::vector<TimedPose>& poses);
  bool valid() const { return valid_; }
  // Forgets the motion (the poses are in another frame now), keeps the biases.
  void invalidate() { valid_ = false; }

  // Pose at `to_ns` starting from a pose at `from_ns`, not before the end of the last fit.
  bool predict(const TimedPose& from, int64_t to_ns, Pose* cam_from_world) const;
  // Mean angular velocity of the camera between two times, in the camera frame. Needs no fit.
  bool angularVelocity(int64_t from_ns, int64_t to_ns, Eigen::Vector3d* rate) const;

  const ImuBias& bias() const { return bias_; }
  Eigen::Vector3d gravityWorld() const { return gravity_; }
  Eigen::Vector3d velocityWorld() const { return velocity_; }  // of the IMU at the end of the last fit
  double velocitySigma() const { return velocity_sigma_; }
  // Weighted RMS residual of the last fit: about 1 or less if poses and IMU fit each other.
  double fitError() const { return fit_error_; }

 private:
  ImuNoise noise_;
  Pose cam_from_imu_;
  int64_t offset_ns_ = 0;
  ImuBuffer buffer_;
  ImuBias bias_;
  bool has_bias_ = false;
  bool valid_ = false;
  bool has_gravity_ = false;
  Eigen::Vector3d gravity_cam_ = Eigen::Vector3d::Zero();  // at the end of the last fit
  Eigen::Vector3d gravity_ = Eigen::Vector3d::Zero();
  Eigen::Vector3d velocity_ = Eigen::Vector3d::Zero();
  int64_t fit_end_ns_ = 0;
  double velocity_sigma_ = 0.0, fit_error_ = 0.0;
};

}  // namespace anchora
