// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "anchora/geometry/two_view.hpp"

#include <opencv2/core.hpp>

#include <cstddef>
#include <vector>

namespace anchora {

// Matches between old landmarks (map coordinates) and keypoints (normalized coordinates) that the
// current pose does not explain within `max_error` (normalized units).
//
// When the camera comes back after a loop, it also sees landmarks from shortly before. Those agree
// with the current, drifted pose. When they are the larger group, RANSAC on all matches finds the
// current pose again and hides the drift, so they must not take part in the search for a loop.
inline std::vector<size_t> unexplainedMatches(const std::vector<cv::Point3d>& landmarks,
                                              const std::vector<cv::Point2d>& keypoints, const Pose& cam_from_world,
                                              double max_error) {
  std::vector<size_t> out;
  for (size_t i = 0; i < landmarks.size(); ++i) {
    const Eigen::Vector3d X = cam_from_world.apply(Eigen::Vector3d(landmarks[i].x, landmarks[i].y, landmarks[i].z));
    const bool explained =
        X.z() > 0.0 &&
        (X.head<2>() / X.z() - Eigen::Vector2d(keypoints[i].x, keypoints[i].y)).norm() <= max_error;
    if (!explained) out.push_back(i);
  }
  return out;
}

}  // namespace anchora
