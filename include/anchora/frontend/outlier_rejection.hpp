// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <opencv2/core.hpp>

#include <vector>

namespace anchora {

enum class EpipolarModel {
  Essential,    // points are normalized image coordinates (calibrated camera)
  Fundamental,  // points are pixels (uncalibrated)
};

enum class RobustMethod {
  Ransac,  // plain RANSAC: the model of the best minimal sample decides the inliers
  Usac,    // OpenCV USAC: RANSAC with local optimization of the best model on its inliers
};

// Robust estimation of the epipolar constraint between matched points. `threshold` is in
// the units of the points. Sets inliers[i] to 1 or 0. Returns false (and marks every point
// an inlier) when no model can be estimated.
bool epipolarInliers(const std::vector<cv::Point2f>& previous, const std::vector<cv::Point2f>& current,
                     EpipolarModel model, double threshold, double confidence, std::vector<uchar>* inliers,
                     int max_iterations = 1000, RobustMethod method = RobustMethod::Usac);

}  // namespace anchora
