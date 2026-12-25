// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "anchora/geometry/rotation.hpp"
#include "anchora/geometry/two_view.hpp"

#include <Eigen/Cholesky>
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

// Assumed drift between consecutive keyframes, and the noise of a loop measurement. In fast turns the
// pose can be off by more than 10 cm within a few keyframes (TUM fr1_rpy), so this must not be tight.
struct DriftBudget {
  double step_sigma_m = 0.015;
  double step_sigma_deg = 0.3;
  double loop_sigma_m = 0.03;
  double loop_sigma_deg = 1.0;
};

// Squared Mahalanobis distance (6 degrees of freedom) between the camera pose a loop measured and the
// one the keyframe chain predicts. `chain` holds cam_from_world from the loop's old keyframe to the
// current one. Large: the chain cannot have drifted that far, the place only looks alike.
//
// This has to be asked before the pose graph is optimized. Afterwards hundreds of soft chain edges
// have absorbed any gap, and no residual shows that a single loop was wrong.
inline double loopDriftDistance(const std::vector<Pose>& chain, const Pose& measured, const DriftBudget& budget) {
  if (chain.size() < 2) return 0.0;
  const Pose& predicted = chain.back();
  const Eigen::Vector3d center = predicted.centerInA();
  const double deg = 3.14159265358979323846 / 180.0;
  const double step_t = budget.step_sigma_m * budget.step_sigma_m;
  const double step_r = budget.step_sigma_deg * budget.step_sigma_deg * deg * deg;
  Eigen::Matrix<double, 6, 6> cov = Eigen::Matrix<double, 6, 6>::Zero();
  cov.topLeftCorner<3, 3>().diagonal().setConstant(budget.loop_sigma_m * budget.loop_sigma_m);
  cov.bottomRightCorner<3, 3>().diagonal().setConstant(budget.loop_sigma_deg * budget.loop_sigma_deg * deg * deg);
  for (size_t i = 0; i + 1 < chain.size(); ++i) {
    // A rotation error at keyframe i swings everything after it around that keyframe.
    const Eigen::Vector3d lever = center - chain[i].centerInA();
    Eigen::Matrix3d swing;
    swing << 0.0, lever.z(), -lever.y(), -lever.z(), 0.0, lever.x(), lever.y(), -lever.x(), 0.0;
    cov.topLeftCorner<3, 3>() += step_r * swing * swing.transpose();
    cov.topRightCorner<3, 3>() += step_r * swing;
    cov.bottomLeftCorner<3, 3>() += step_r * swing.transpose();
    cov.topLeftCorner<3, 3>().diagonal().array() += step_t;
    cov.bottomRightCorner<3, 3>().diagonal().array() += step_r;
  }
  Eigen::Matrix<double, 6, 1> error;
  error.head<3>() = measured.centerInA() - center;
  error.tail<3>() = logSO3(measured.R.transpose() * predicted.R);
  return error.dot(cov.ldlt().solve(error));
}

}  // namespace anchora
