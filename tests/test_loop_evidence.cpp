// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/odometry/loop_evidence.hpp"

#include <gtest/gtest.h>
#include <opencv2/calib3d.hpp>

#include <random>

namespace anchora {
namespace {

// Back at the start after 0.6 m of drift. 60 landmarks from shortly before agree with the drifted
// pose, 35 from the start do not. Returns the distance between the pose RANSAC finds and the drifted one.
double shiftFound(bool only_unexplained) {
  constexpr double kFocal = 500.0;
  const Eigen::Vector3d drift(0.6, 0.0, 0.0);
  std::mt19937 rng(3);
  std::uniform_real_distribution<double> xy(-1.0, 1.0), z(2.0, 4.0);
  std::normal_distribution<double> noise(0.0, 0.5 / kFocal);
  std::vector<cv::Point3d> landmarks;
  std::vector<cv::Point2d> keypoints;
  for (int i = 0; i < 95; ++i) {
    const Eigen::Vector3d X(xy(rng), xy(rng), z(rng));  // where the camera sees it
    const Eigen::Vector3d map = i < 60 ? X : X + drift;  // where the map has it
    landmarks.emplace_back(map.x(), map.y(), map.z());
    keypoints.emplace_back(X.x() / X.z() + noise(rng), X.y() / X.z() + noise(rng));
  }
  if (only_unexplained) {
    std::vector<cv::Point3d> l;
    std::vector<cv::Point2d> k;
    for (size_t i : unexplainedMatches(landmarks, keypoints, Pose{}, 10.0 / kFocal)) {
      l.push_back(landmarks[i]);
      k.push_back(keypoints[i]);
    }
    landmarks = l;
    keypoints = k;
  }
  cv::Mat rvec, tvec;
  cv::setRNGSeed(0);
  EXPECT_TRUE(cv::solvePnPRansac(landmarks, keypoints, cv::Mat::eye(3, 3, CV_64F), cv::noArray(), rvec, tvec, false,
                                 300, 3.0f / static_cast<float>(kFocal)));
  return cv::norm(tvec);
}

TEST(LoopEvidence, LandmarksThatAgreeWithTheDriftedPoseHideTheLoop) {
  EXPECT_LT(shiftFound(false), 0.05);  // the reason for the filter
  EXPECT_NEAR(shiftFound(true), 0.6, 0.05);
}

TEST(LoopEvidence, KeepsWhatIsBehindTheCamera) {
  const std::vector<cv::Point3d> landmarks{{0.0, 0.0, 2.0}, {0.0, 0.0, -2.0}, {0.5, 0.0, 2.0}};
  const std::vector<cv::Point2d> keypoints(3, cv::Point2d(0.0, 0.0));
  EXPECT_EQ(unexplainedMatches(landmarks, keypoints, Pose{}, 0.02), (std::vector<size_t>{1, 2}));
}

}  // namespace
}  // namespace anchora
