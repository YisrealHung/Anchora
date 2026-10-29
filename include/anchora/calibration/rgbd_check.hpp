// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
// RGB-D calibration check against a calibration board (docs/design/10_rgbd.md, 6.1).
#pragma once

#include "anchora/calibration/board.hpp"
#include "anchora/camera/camera_model.hpp"

#include <opencv2/core.hpp>

#include <functional>
#include <string>
#include <vector>

namespace anchora {

struct RgbdBoardCheck {
  bool ok = false;
  double distance_m = 0.0;  // camera to board, from the color image alone
  int pixels = 0;           // depth pixels on the board interior
  double scale_ratio = 0.0; // median of measured depth / depth of the board plane on that ray
  double bias_m = 0.0;      // median signed distance of the depth points to the board plane
  double noise_m = 0.0;     // robust standard deviation of that distance
  // Offset of the depth image relative to the color image (pixels) that best explains the
  // board outline; valid only when the board stands out from its background.
  cv::Point offset;
  bool offset_observable = false;
};

// One color image (board detected in `observation`) and its aligned depth (meters).
// `sigma` is the depth noise model used to decide whether a depth lies on the board.
// `margin_m` is the physical border of the board around its squares: the offset can only
// be resolved beyond what that border hides, so give it when known (0 = cut at the squares).
RgbdBoardCheck checkRgbdBoard(const CameraModel& camera, const BoardConfig& board,
                              const BoardObservation& observation, const cv::Mat& depth_m,
                              const std::function<double(double)>& sigma, double margin_m = 0.0);

struct RgbdCheckSummary {
  int views = 0;
  double scale_ratio = 0.0;  // median over views
  double bias_m = 0.0;
  double noise_m = 0.0;
  cv::Point offset;
  int offset_views = 0;  // views where the offset was observable
  std::vector<std::string> findings;
};

// Thresholds: scale off by > 1% or offset > 1 px is reported as a problem.
RgbdCheckSummary summarizeRgbdChecks(const std::vector<RgbdBoardCheck>& checks);

}  // namespace anchora
