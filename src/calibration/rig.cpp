// Copyright 2026 MyVO contributors. SPDX-License-Identifier: Apache-2.0
#include "myvo/calibration/rig.hpp"

namespace myvo {

std::unique_ptr<CameraModel> CameraCalibration::makeModel() const {
  return makeCameraModel(model, width, height, K, D);
}

void Rig::merge(const Rig& other) {
  if (!other.name.empty()) name = other.name;
  for (const auto& [camera_name, camera] : other.cameras) cameras[camera_name] = camera;
  if (other.depth) depth = other.depth;
  if (other.imu) {
    if (!imu) imu = ImuCalibration{};
    if (other.imu->noise) imu->noise = other.imu->noise;
    if (other.imu->T_cam_imu) {
      imu->T_cam_imu = other.imu->T_cam_imu;
      imu->time_offset_s = other.imu->time_offset_s;
    }
    if (!other.imu->source.empty()) {
      imu->source = imu->source.empty() || imu->source == other.imu->source
                        ? other.imu->source
                        : imu->source + "+" + other.imu->source;
    }
  }
}

}  // namespace myvo
