// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/initialization/monocular_initializer.hpp"

#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <random>

namespace anchora {
namespace {

constexpr double kFocal = 500.0;
// Field of view of a 640x480 image at f = 500.
constexpr double kHalfWidth = 0.62, kHalfHeight = 0.46;

// NearAndFar: 40% of the points 3-7 m away, 60% on a background 80-120 m away.
enum class Scene { General, Plane, NearAndFar };

struct Synthetic {
  std::vector<Correspondence> matches;
  std::map<int64_t, Eigen::Vector3d> truth;  // points in the reference frame
  Pose motion;
};

bool inView(const Eigen::Vector3d& X) {
  return X.z() > 0.1 && std::abs(X.x() / X.z()) < kHalfWidth && std::abs(X.y() / X.z()) < kHalfHeight;
}

Synthetic makeScene(Scene scene, const Pose& motion, int count, double noise_px, double outlier_ratio,
                    uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> u(-1.0, 1.0), z(3.0, 7.0), far(80.0, 120.0), coin(0.0, 1.0);
  std::normal_distribution<double> noise(0.0, noise_px / kFocal);
  Synthetic s;
  s.motion = motion;
  for (int64_t id = 0; static_cast<int>(s.matches.size()) < count && id < 50 * count; ++id) {
    Eigen::Vector3d X;
    if (scene == Scene::General || scene == Scene::NearAndFar) {
      const double depth = scene == Scene::NearAndFar && coin(rng) < 0.6 ? far(rng) : z(rng);
      X = Eigen::Vector3d(u(rng) * kHalfWidth * depth, u(rng) * kHalfHeight * depth, depth);
    } else {
      // Tilted plane z = 5 + 0.3 x.
      const double x = u(rng) * 3.0, y = u(rng) * 2.2;
      X = Eigen::Vector3d(x, y, 5.0 + 0.3 * x);
    }
    const Eigen::Vector3d Y = motion.apply(X);
    if (!inView(X) || !inView(Y)) continue;
    Correspondence c;
    c.id = id;
    c.ref = X.head<2>() / X.z() + Eigen::Vector2d(noise(rng), noise(rng));
    c.cur = Y.head<2>() / Y.z() + Eigen::Vector2d(noise(rng), noise(rng));
    if (coin(rng) < outlier_ratio) c.cur = Eigen::Vector2d(u(rng) * kHalfWidth, u(rng) * kHalfHeight);
    s.matches.push_back(c);
    s.truth[id] = X;
  }
  return s;
}

Pose generalMotion() {
  Pose p;
  p.R = (Eigen::AngleAxisd(0.06, Eigen::Vector3d::UnitY()) * Eigen::AngleAxisd(-0.02, Eigen::Vector3d::UnitX()))
            .toRotationMatrix();
  p.t = Eigen::Vector3d(-0.5, 0.05, 0.1);
  return p;
}

double angleDeg(const Eigen::Vector3d& a, const Eigen::Vector3d& b) {
  return std::atan2(a.cross(b).norm(), a.dot(b)) * 180.0 / M_PI;
}

// Relative 3D error after removing the unknown monocular scale.
double medianStructureError(const InitializationResult& r, const Synthetic& s) {
  std::vector<double> true_depths;
  for (const auto& l : r.landmarks) true_depths.push_back(s.truth.at(l.id).z());
  std::nth_element(true_depths.begin(), true_depths.begin() + true_depths.size() / 2, true_depths.end());
  const double scale = true_depths[true_depths.size() / 2];
  std::vector<double> errors;
  for (const auto& l : r.landmarks) {
    const Eigen::Vector3d X = s.truth.at(l.id);
    errors.push_back((l.position * scale - X).norm() / X.norm());
  }
  std::nth_element(errors.begin(), errors.begin() + errors.size() / 2, errors.end());
  return errors[errors.size() / 2];
}

TEST(InitializeTwoView, GeneralSceneWithNoiseAndOutliers) {
  const Synthetic s = makeScene(Scene::General, generalMotion(), 200, 0.5, 0.1, 1);
  const InitializationResult r = initializeTwoView(s.matches, kFocal, InitializerConfig{});
  ASSERT_TRUE(r.success) << toString(r.failure);
  EXPECT_EQ(r.model, TwoViewModel::Essential);
  EXPECT_GT(r.gric_homography, r.gric_essential);
  EXPECT_LT(rotationAngleDeg(r.cur_from_ref.R, s.motion.R), 0.2);
  EXPECT_LT(angleDeg(r.cur_from_ref.t, s.motion.t), 2.0);
  EXPECT_GE(static_cast<int>(r.landmarks.size()), 120);
  EXPECT_LT(medianStructureError(r, s), 0.02);

  // Median landmark depth is normalized to 1.
  std::vector<double> depths;
  for (const auto& l : r.landmarks) depths.push_back(l.position.z());
  std::nth_element(depths.begin(), depths.begin() + depths.size() / 2, depths.end());
  EXPECT_NEAR(depths[depths.size() / 2], 1.0, 1e-9);

  // Outliers never make it into the map.
  for (const auto& l : r.landmarks) {
    const auto& m = *std::find_if(s.matches.begin(), s.matches.end(), [&](const auto& c) { return c.id == l.id; });
    const Eigen::Vector3d Y = s.motion.apply(s.truth.at(l.id));
    EXPECT_LT((m.cur - Y.head<2>() / Y.z()).norm() * kFocal, 3.0);
  }
}

TEST(InitializeTwoView, GeneralSceneIsRepeatable) {
  // 20 random scenes: every one must initialize with the right model and good accuracy.
  double worst_r = 0, worst_t = 0, worst_structure = 0, total_ms = 0;
  for (uint32_t seed = 100; seed < 120; ++seed) {
    const Synthetic s = makeScene(Scene::General, generalMotion(), 200, 0.5, 0.1, seed);
    const InitializationResult r = initializeTwoView(s.matches, kFocal, InitializerConfig{});
    ASSERT_TRUE(r.success) << "seed " << seed << ": " << toString(r.failure);
    EXPECT_EQ(r.model, TwoViewModel::Essential) << "seed " << seed;
    worst_r = std::max(worst_r, rotationAngleDeg(r.cur_from_ref.R, s.motion.R));
    worst_t = std::max(worst_t, angleDeg(r.cur_from_ref.t, s.motion.t));
    worst_structure = std::max(worst_structure, medianStructureError(r, s));
    total_ms += r.ms;
  }
  std::printf("[ accuracy ] 20 scenes, 0.5 px noise, 10%% outliers: worst R %.3f deg, t %.2f deg, "
              "structure %.2f%%, mean %.1f ms\n",
              worst_r, worst_t, worst_structure * 100, total_ms / 20);
  EXPECT_LT(worst_r, 0.3);
  EXPECT_LT(worst_t, 3.0);
  EXPECT_LT(worst_structure, 0.03);
}

TEST(InitializeTwoView, PlanarSceneUsesHomography) {
  const Synthetic s = makeScene(Scene::Plane, generalMotion(), 200, 0.5, 0.0, 2);
  const InitializationResult r = initializeTwoView(s.matches, kFocal, InitializerConfig{});
  ASSERT_TRUE(r.success) << toString(r.failure);
  EXPECT_EQ(r.model, TwoViewModel::Homography);
  EXPECT_LT(rotationAngleDeg(r.cur_from_ref.R, s.motion.R), 0.3);
  EXPECT_LT(angleDeg(r.cur_from_ref.t, s.motion.t), 3.0);
  EXPECT_LT(medianStructureError(r, s), 0.03);
}

TEST(InitializeTwoView, DistantBackgroundDoesNotBlockNearPoints) {
  // Most tracks on a far background have almost no parallax; the near ones are plenty.
  const Synthetic s = makeScene(Scene::NearAndFar, generalMotion(), 300, 0.5, 0.0, 5);
  const InitializationResult r = initializeTwoView(s.matches, kFocal, InitializerConfig{});
  EXPECT_LT(r.compensated_parallax_deg, InitializerConfig{}.min_median_parallax_deg);
  ASSERT_TRUE(r.success) << toString(r.failure);
  EXPECT_GE(r.median_parallax_deg, InitializerConfig{}.min_median_parallax_deg);
  EXPECT_LT(rotationAngleDeg(r.cur_from_ref.R, s.motion.R), 0.3);
  EXPECT_LT(angleDeg(r.cur_from_ref.t, s.motion.t), 3.0);
}

TEST(InitializeTwoView, PureRotationFailsWithLowParallax) {
  Pose rotation = generalMotion();
  rotation.t.setZero();
  const Synthetic s = makeScene(Scene::General, rotation, 200, 0.5, 0.0, 3);
  const InitializationResult r = initializeTwoView(s.matches, kFocal, InitializerConfig{});
  EXPECT_FALSE(r.success);
  EXPECT_EQ(r.failure, InitFailure::LowParallax);
  EXPECT_EQ(r.model, TwoViewModel::Homography);
}

TEST(InitializeTwoView, TooFewCorrespondences) {
  const Synthetic s = makeScene(Scene::General, generalMotion(), 30, 0.5, 0.0, 4);
  EXPECT_EQ(initializeTwoView(s.matches, kFocal, InitializerConfig{}).failure,
            InitFailure::NotEnoughCorrespondences);
}

// Tracked frames for the stateful initializer, built from known 3D points.
TrackedFrame frameFrom(const std::map<int64_t, Eigen::Vector3d>& points, const Pose& cam_from_ref, int64_t t) {
  TrackedFrame frame;
  frame.timestamp_ns = t;
  for (const auto& [id, X] : points) {
    const Eigen::Vector3d Y = cam_from_ref.apply(X);
    if (!inView(Y)) continue;
    TrackedFeature f;
    f.id = id;
    f.normalized = cv::Point2f(static_cast<float>(Y.x() / Y.z()), static_cast<float>(Y.y() / Y.z()));
    f.pixel = cv::Point2f(static_cast<float>(f.normalized.x * kFocal + 320), static_cast<float>(f.normalized.y * kFocal + 240));
    f.has_normalized = true;
    frame.features.push_back(f);
  }
  return frame;
}

TEST(MonocularInitializer, WaitsForDisparityThenInitializes) {
  const Synthetic s = makeScene(Scene::General, generalMotion(), 200, 0.0, 0.0, 5);
  InitializerConfig config;
  config.min_disparity_px = 15.0;  // below this scene's motion, whatever the default is
  MonocularInitializer initializer(config, kFocal);

  EXPECT_TRUE(initializer.addFrame(frameFrom(s.truth, Pose{}, 0)).reference_changed);

  Pose small;
  small.t = Eigen::Vector3d(-0.02, 0, 0);  // ~2-3 px: below the disparity threshold
  const InitializerStatus waiting = initializer.addFrame(frameFrom(s.truth, small, 1));
  EXPECT_FALSE(waiting.attempted);
  EXPECT_LT(waiting.disparity_px, config.min_disparity_px);

  const InitializerStatus done = initializer.addFrame(frameFrom(s.truth, generalMotion(), 2));
  ASSERT_TRUE(done.attempted);
  EXPECT_TRUE(done.result.success) << toString(done.result.failure);
  EXPECT_EQ(done.reference_timestamp_ns, 0);
}

TEST(MonocularInitializer, ReplacesAStaleReference) {
  const Synthetic s = makeScene(Scene::General, generalMotion(), 200, 0.0, 0.0, 6);
  MonocularInitializer initializer(InitializerConfig{}, kFocal);
  initializer.addFrame(frameFrom(s.truth, Pose{}, 0));

  // Only a third of the reference tracks survive.
  std::map<int64_t, Eigen::Vector3d> few;
  int i = 0;
  for (const auto& entry : s.truth) {
    if (i++ % 3 == 0) few.insert(entry);
  }
  for (const auto& entry : makeScene(Scene::General, generalMotion(), 150, 0.0, 0.0, 7).truth) {
    few[entry.first + 100000] = entry.second;
  }
  const InitializerStatus status = initializer.addFrame(frameFrom(few, generalMotion(), 1));
  EXPECT_TRUE(status.reference_changed);
  EXPECT_FALSE(status.attempted);
  EXPECT_EQ(initializer.reference().timestamp_ns, 1);
}

}  // namespace
}  // namespace anchora
