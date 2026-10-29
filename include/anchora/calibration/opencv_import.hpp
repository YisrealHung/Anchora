// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "anchora/calibration/rig.hpp"

#include <string>

namespace anchora {

// Reads a cv::FileStorage calibration (camera_matrix, distortion_coefficients,
// image_width, image_height, optional distortion_model: fisheye).
Rig importOpenCv(const std::string& path, const std::string& camera = "color");

// importCalibrationFile() plus OpenCV FileStorage support.
Rig importAnyCalibration(const std::string& path, const std::string& camera = "color");

}  // namespace anchora
