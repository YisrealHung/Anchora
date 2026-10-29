// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "anchora/calibration/rig.hpp"

#include <string>

namespace anchora {

enum class CalibrationFormat {
  Native,     // rig.yaml
  Ros,        // ROS camera_calibration / camera_info (ost.yaml)
  OpenCv,     // cv::FileStorage YAML ("%YAML:1.0"), parsed by the vision library
  Kalibr,     // Kalibr camchain(-imucam).yaml
  KalibrImu,  // Kalibr IMU noise file (imu.yaml)
  Unknown,
};

std::string toString(CalibrationFormat format);
CalibrationFormat detectCalibrationFormat(const std::string& path);

// Each importer returns a partial Rig holding only the sections the file provides,
// ready to be merged into an existing rig. `camera` is the rig camera name to fill.
Rig importRos(const std::string& yaml_text, const std::string& camera = "color");
Rig importKalibr(const std::string& yaml_text, const std::string& camera = "color");
Rig importKalibrImu(const std::string& yaml_text);

// Loads a native, ROS or Kalibr file by content. OpenCV files throw CalibrationError
// here because they need the vision library (see opencv_import.hpp).
Rig importCalibrationFile(const std::string& path, const std::string& camera = "color");

// Writes a camera as a ROS camera_info YAML (the format of camera_calibration's ost.yaml).
std::string exportRos(const CameraCalibration& camera, const std::string& camera_name);

std::string readTextFile(const std::string& path);

}  // namespace anchora
