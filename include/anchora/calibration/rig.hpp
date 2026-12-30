// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "anchora/camera/camera_model.hpp"

#include <Eigen/Core>

#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace anchora {

struct DepthCalibration {
  // Camera the depth image is pixel-aligned with. Only "color" is supported for now.
  std::string registered_to = "color";
  double scale = 0.001;  // raw depth unit -> meters
  double min_range = 0.3;
  double max_range = 5.0;
  // Depth standard deviation in meters: sigma(z) = noise_a + noise_b * z^2.
  double noise_a = 0.0;
  double noise_b = 0.0;
  // Only when registered_to is a separate depth camera: X_color = T_color_depth * X_depth.
  std::optional<Eigen::Matrix4d> T_color_depth;
  // > 0: no depth image but the image of a second camera this many meters to the right, both rectified
  // (docs/design/23_stereo.md). `scale` has no meaning then.
  double stereo_baseline_m = 0.0;
  double disparity_noise_px = 0.3;  // gives noise_a and noise_b where they are not set
  double focal_px = 0.0;            // of the pair; set by resolveCalibration
  bool stereo() const { return stereo_baseline_m > 0.0; }
  std::string source;
};

// Everything known about one camera. Describes the hardware only; which fields are
// used at runtime is decided by resolveCalibration() (see mode.hpp).
struct CameraCalibration {
  std::string model = "pinhole_radtan";
  int width = 0;
  int height = 0;
  Eigen::Vector4d K = Eigen::Vector4d::Zero();  // fx, fy, cx, cy
  std::vector<double> D;
  // Projection matrix of the rectified image (ROS camera_info P).
  std::optional<Eigen::Matrix<double, 3, 4>> P;
  // Rectification rotation (ROS camera_info R), used for stereo.
  std::optional<Eigen::Matrix3d> R;
  bool rolling_shutter = true;
  // Time from the first to the last row of a rolling shutter exposure (0 = do not
  // correct). See docs/design/09_fast_rotation.md.
  double readout_s = 0.0;
  // With several RGB-D cameras: X_rig = T_rig_cam * X_cam, in any frame common to all of them.
  std::optional<Eigen::Matrix4d> T_rig_cam;
  // This camera's depth, if it differs from the rig's `depth`.
  std::optional<DepthCalibration> depth;
  std::string source;

  std::unique_ptr<CameraModel> makeModel() const;
};

// Continuous-time noise densities and random walks.
struct ImuNoise {
  double rate_hz = 0.0;
  double gyro_noise = 0.0;  // rad/s/sqrt(Hz)
  double gyro_walk = 0.0;   // rad/s^2/sqrt(Hz)
  double acc_noise = 0.0;   // m/s^2/sqrt(Hz)
  double acc_walk = 0.0;    // m/s^3/sqrt(Hz)
};

// Noise and camera-IMU extrinsics usually come from different files (for example
// Kalibr's imu.yaml and camchain-imucam.yaml), so each part is optional on its own.
struct ImuCalibration {
  std::optional<ImuNoise> noise;
  std::optional<Eigen::Matrix4d> T_cam_imu;
  // t_imu = t_cam + time_offset_s; belongs to the extrinsic calibration.
  double time_offset_s = 0.0;
  std::string source;
};

struct Rig {
  int version = 1;
  std::string name;
  std::map<std::string, CameraCalibration> cameras;
  // RGB-D cameras to run together, the reference first (docs/design/17_multi_rgbd.md).
  std::vector<std::string> rgbd_cameras;
  std::optional<DepthCalibration> depth;
  std::optional<ImuCalibration> imu;

  // Replaces every section that `other` defines and keeps the rest, so importing an
  // IMU calibration does not discard an existing camera calibration.
  void merge(const Rig& other);
};

}  // namespace anchora
