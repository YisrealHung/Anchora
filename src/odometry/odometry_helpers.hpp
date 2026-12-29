// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
// Shared by the parts of MonocularOdometry.
#pragma once

#include "anchora/geometry/two_view.hpp"

#include <opencv2/calib3d.hpp>

#include <vector>

namespace anchora {

inline Pose inverse(const Pose& p) { return {p.R.transpose(), -p.R.transpose() * p.t}; }

// (a * b)(x) = a(b(x))
inline Pose compose(const Pose& a, const Pose& b) { return {a.R * b.R, a.R * b.t + a.t}; }

// SQPnP RANSAC on normalized coordinates. A degenerate minimal sample can trip an assertion
// inside OpenCV's SQPnP (seen on TUM fr1_rpy); that counts as no pose rather than an abort.
inline bool solvePnPRansacSafe(const std::vector<cv::Point3d>& object, const std::vector<cv::Point2d>& image, int iterations,
                        double threshold, cv::Mat* rvec, cv::Mat* tvec, std::vector<int>* inliers) {
  try {
    return cv::solvePnPRansac(object, image, cv::Mat::eye(3, 3, CV_64F), cv::noArray(), *rvec, *tvec, false,
                              iterations, static_cast<float>(threshold), 0.999, *inliers, cv::SOLVEPNP_SQPNP);
  } catch (const cv::Exception&) {
    inliers->clear();
    return false;
  }
}

}  // namespace anchora
