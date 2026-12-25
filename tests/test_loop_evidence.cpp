// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/odometry/loop_evidence.hpp"

#include <Eigen/Geometry>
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

// 100 keyframes along a circle, each step with a random error of 3 mm and 0.05 deg.
std::vector<Pose> driftingChain(Pose* true_end) {
  std::mt19937 rng(11);
  std::normal_distribution<double> n(0.0, 1.0);
  const Pose step{Eigen::AngleAxisd(0.06, Eigen::Vector3d::UnitY()).toRotationMatrix(), Eigen::Vector3d(0.2, 0.0, 0.05)};
  std::vector<Pose> chain{Pose{}};
  *true_end = Pose{};
  for (int i = 1; i < 100; ++i) {
    const Eigen::Vector3d w = 0.05 * M_PI / 180.0 * Eigen::Vector3d(n(rng), n(rng), n(rng));
    const Eigen::Vector3d t = 0.003 * Eigen::Vector3d(n(rng), n(rng), n(rng));
    const Pose noisy{Eigen::AngleAxisd(w.norm(), w.normalized()).toRotationMatrix() * step.R, step.t + t};
    chain.push_back({noisy.R * chain.back().R, noisy.R * chain.back().t + noisy.t});
    *true_end = {step.R * true_end->R, step.R * true_end->t + step.t};
  }
  return chain;
}

TEST(LoopEvidence, DriftBudgetAcceptsTheRightPlaceAndRejectsALookalike) {
  Pose right;
  const std::vector<Pose> chain = driftingChain(&right);
  Pose lookalike = right;  // the same view 1.5 m further along x
  lookalike.t -= lookalike.R * Eigen::Vector3d(1.5, 0.0, 0.0);
  const double d_right = loopDriftDistance(chain, right, DriftBudget{});
  const double d_wrong = loopDriftDistance(chain, lookalike, DriftBudget{});
  std::printf("[ loop ] drift distance: right place %.1f, lookalike %.1f\n", d_right, d_wrong);
  EXPECT_GT(d_right, 0.0);
  EXPECT_LT(d_right, 22.5);
  EXPECT_GT(d_wrong, 22.5);
}

TEST(LoopEvidence, DriftBudgetGrowsWithTheLoop) {
  Pose right;
  const std::vector<Pose> chain = driftingChain(&right);
  const std::vector<Pose> last(chain.end() - 10, chain.end());
  Pose moved = chain.back();
  moved.t -= moved.R * Eigen::Vector3d(0.3, 0.0, 0.0);
  EXPECT_GT(loopDriftDistance(last, moved, DriftBudget{}), loopDriftDistance(chain, moved, DriftBudget{}));
}

}  // namespace
}  // namespace anchora
