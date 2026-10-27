// Copyright 2026 MyVO contributors. SPDX-License-Identifier: Apache-2.0
#include "myvo/evaluation/trajectory.hpp"
#include "myvo/odometry/monocular_odometry.hpp"

#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>

namespace myvo {
namespace {

constexpr double kFocal = 500.0;

// A field of 3D points and a camera moving sideways with a gentle yaw and forward drift,
// observed as an ideal front end would report them: one track id per 3D point.
class SyntheticSequence {
 public:
  explicit SyntheticSequence(uint32_t seed) : rng_(seed) {
    std::uniform_real_distribution<double> x(-3.0, 6.0), y(-1.5, 1.5), z(3.0, 8.0);
    for (int i = 0; i < 2500; ++i) points_.emplace_back(x(rng_), y(rng_), z(rng_));
  }

  // World-from-camera pose at frame i (30 fps, about 0.4 m/s sideways).
  StampedPose truth(int i) const {
    StampedPose p;
    p.timestamp_ns = 1'000'000'000LL + i * 33'333'333LL;
    const double s = i / 30.0;
    p.p = Eigen::Vector3d(0.4 * s, 0.05 * std::sin(1.3 * s), 0.1 * s);
    p.R = Eigen::AngleAxisd(0.15 * std::sin(0.8 * s), Eigen::Vector3d::UnitY()).toRotationMatrix();
    return p;
  }

  TrackedFrame frame(int i, double noise_px) {
    const StampedPose pose = truth(i);
    std::normal_distribution<double> noise(0.0, noise_px / kFocal);
    TrackedFrame f;
    f.timestamp_ns = pose.timestamp_ns;
    for (size_t id = 0; id < points_.size(); ++id) {
      const Eigen::Vector3d X = pose.R.transpose() * (points_[id] - pose.p);
      if (X.z() < 0.5) continue;
      const double nx = X.x() / X.z() + noise(rng_), ny = X.y() / X.z() + noise(rng_);
      if (std::abs(nx) > 0.62 || std::abs(ny) > 0.46) continue;
      TrackedFeature t;
      t.id = static_cast<int64_t>(id);
      t.normalized = cv::Point2f(static_cast<float>(nx), static_cast<float>(ny));
      t.pixel = cv::Point2f(static_cast<float>(nx * kFocal + 320), static_cast<float>(ny * kFocal + 240));
      t.has_normalized = true;
      f.features.push_back(t);
    }
    return f;
  }

 private:
  std::mt19937 rng_;
  std::vector<Eigen::Vector3d> points_;
};

StampedPose worldFromCam(int64_t t, const Pose& cam_from_world) {
  StampedPose p;
  p.timestamp_ns = t;
  p.R = cam_from_world.R.transpose();
  p.p = -p.R * cam_from_world.t;
  return p;
}

TEST(MonocularOdometry, TracksASyntheticSequence) {
  SyntheticSequence sequence(11);
  MonocularOdometry odometry(OdometryConfig{}, InitializerConfig{}, kFocal);
  TrajectorySegment estimate, truth;
  int initialized = 0, resets = 0, keyframes = 0, min_map = 1 << 30;
  for (int i = 0; i < 240; ++i) {
    const OdometryResult r = odometry.process(sequence.frame(i, 0.3));
    if (r.event == OdometryEvent::Initialized) ++initialized;
    if (r.event == OdometryEvent::InitializationRejected || r.event == OdometryEvent::TrackingLost) ++resets;
    if (r.keyframe_inserted) ++keyframes;
    if (r.has_pose) {
      estimate.push_back(worldFromCam(r.timestamp_ns, r.cam_from_world));
      truth.push_back(sequence.truth(i));
      if (r.event != OdometryEvent::Initialized) min_map = std::min(min_map, r.map_points);
    }
  }
  EXPECT_EQ(initialized, 1);
  EXPECT_EQ(resets, 0);
  EXPECT_GE(keyframes, 5);
  EXPECT_GE(min_map, 50);
  ASSERT_GT(estimate.size(), 150u);

  const SegmentEvaluation e = evaluateSegment(estimate, truth, EvaluationOptions{});
  std::printf("[ odometry ] %zu poses, path %.2f m, ATE %.4f m (%.2f%%), RPE %.4f m / %.3f deg per s\n",
              estimate.size(), e.length_m, e.ate_rmse_m, 100 * e.ate_rmse_m / e.length_m, e.rpe_translation_rmse_m,
              e.rpe_rotation_rmse_deg);
  EXPECT_LT(e.ate_rmse_m, 0.02 * e.length_m);
}

TEST(MonocularOdometry, RejectsAMapThatFailsProbation) {
  SyntheticSequence sequence(12);
  MonocularOdometry odometry(OdometryConfig{}, InitializerConfig{}, kFocal);
  int i = 0;
  for (; i < 200; ++i) {
    if (odometry.process(sequence.frame(i, 0.3)).event == OdometryEvent::Initialized) break;
  }
  ASSERT_EQ(odometry.state(), OdometryState::Probation);

  // Scramble which observation belongs to which track: the map no longer explains the image.
  TrackedFrame scrambled = sequence.frame(i + 1, 0.3);
  std::mt19937 rng(5);
  std::vector<cv::Point2f> normalized;
  for (const auto& f : scrambled.features) normalized.push_back(f.normalized);
  std::shuffle(normalized.begin(), normalized.end(), rng);
  for (size_t k = 0; k < normalized.size(); ++k) scrambled.features[k].normalized = normalized[k];

  const OdometryResult r = odometry.process(scrambled);
  EXPECT_EQ(r.event, OdometryEvent::InitializationRejected);
  EXPECT_EQ(odometry.state(), OdometryState::Initializing);
  EXPECT_FALSE(r.has_pose);
  EXPECT_EQ(r.segment, 1);
  EXPECT_TRUE(odometry.map().empty());
}

}  // namespace
}  // namespace myvo
