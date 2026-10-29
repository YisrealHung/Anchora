// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "anchora/calibration/board.hpp"
#include "anchora/calibration/rig.hpp"

#include <opencv2/core.hpp>

#include <string>
#include <vector>

namespace anchora {

struct CalibrationResult {
  CameraCalibration camera;
  double rms_px = 0.0;
  std::vector<double> per_view_rms_px;
  double coverage = 0.0;  // fraction of image grid cells that contain a board corner
  std::vector<std::string> warnings;
};

// Zhang's method via OpenCV (calibrateCamera / fisheye::calibrate). Reprojection errors
// are recomputed with Anchora's own camera model so the result is checked end to end.
// `model` is pinhole_radtan, pinhole_rational or kannala_brandt4.
CalibrationResult calibrateFromViews(const std::vector<BoardObservation>& views, cv::Size image_size,
                                     const std::string& model);

// Fraction of a grid_x x grid_y image grid touched by at least one corner. `cells`
// (optional) receives a CV_8U grid_y x grid_x map of corner counts (saturated at 255).
double boardCoverage(const std::vector<BoardObservation>& views, cv::Size image_size, int grid_x, int grid_y,
                     cv::Mat* cells = nullptr);

}  // namespace anchora
