// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/optimization/global_ba.hpp"

#include "anchora/evaluation/trajectory.hpp"

#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>

namespace anchora {
namespace {

constexpr double kFocal = 500.0;
constexpr int kLoop = 60;               // keyframes per turn

// A camera on a circle of 1.5 m, looking outwards at points about 2.5 m away, one turn in 60
// keyframes. `turn` and `radius` bend the path.
Pose onCircle(double i, double turn = 1.0, double radius = 1.5) {
  const double angle = turn * 2.0 * M_PI * i / kLoop;
  const Eigen::Matrix3d R_wc = Eigen::AngleAxisd(angle, Eigen::Vector3d::UnitY()).toRotationMatrix();
  return {R_wc.transpose(), -R_wc.transpose() * (R_wc * Eigen::Vector3d(0.0, 0.0, radius))};
}

struct Scene {
  std::map<int64_t, Pose> truth;
  std::vector<GlobalBaObservation> observations;
};

Scene makeScene(int keyframes) {
  std::mt19937 rng(3);
  std::uniform_real_distribution<double> angle(0.0, 2.0 * M_PI), height(-1.0, 1.0), distance(3.5, 4.5);
  std::normal_distribution<double> unit(0.0, 1.0);
  Scene scene;
  for (int i = 0; i < keyframes; ++i) scene.truth[i] = onCircle(i);
  for (int64_t p = 0; p < 900; ++p) {
    const double a = angle(rng), r = distance(rng);
    const Eigen::Vector3d X(r * std::sin(a), height(rng), r * std::cos(a));
    for (int i = 0; i < keyframes; ++i) {
      const Eigen::Vector3d c = scene.truth.at(i).apply(X);
      if (c.z() < 0.5 || std::abs(c.x() / c.z()) > 0.6 || std::abs(c.y() / c.z()) > 0.45) continue;
      const double sigma = 0.0015 + 0.0019 * c.z() * c.z();
      const Eigen::Vector2d noise(unit(rng), unit(rng));
      scene.observations.push_back({i, p, c.head<2>() / c.z() + 0.5 / kFocal * noise,
                                    c.z() + sigma * unit(rng)});
    }
  }
  std::stable_sort(scene.observations.begin(), scene.observations.end(),
                   [](const auto& a, const auto& b) { return a.keyframe < b.keyframe; });
  return scene;
}

SegmentEvaluation compareToTruth(const std::map<int64_t, Pose>& poses, const std::map<int64_t, Pose>& truth) {
  const auto trajectory = [](const std::map<int64_t, Pose>& from) {
    TrajectorySegment out;
    for (const auto& [index, pose] : from) {
      StampedPose p;
      p.timestamp_ns = index * 100000000;
      p.R = pose.R.transpose();
      p.p = pose.centerInA();
      out.push_back(p);
    }
    return out;
  };
  EvaluationOptions options;
  options.with_scale = true;  // reports the scale; the ATE below uses the rigid alignment
  SegmentEvaluation similarity = evaluateSegment(trajectory(poses), trajectory(truth), options);
  options.with_scale = false;
  similarity.ate_rmse_m = evaluateSegment(trajectory(poses), trajectory(truth), options).ate_rmse_m;
  return similarity;
}

GlobalBaConfig config() {
  GlobalBaConfig c;
  c.focal_px = kFocal;
  return c;
}

// What is left after a pose graph: closed at the ends, bent and 2 % short in between.
std::map<int64_t, Pose> bentLoop() {
  std::map<int64_t, Pose> bent;
  for (int i = 0; i < kLoop; ++i) {
    const double s = std::sin(M_PI * i / kLoop);
    bent[i] = onCircle(i + 0.4 * s * s, 1.0, 1.47);
    bent[i].t += Eigen::Vector3d(0.03 * std::sin(4.0 * M_PI * i / kLoop), 0.05 * s * s, 0.0);
  }
  return bent;
}

TEST(GlobalBa, StraightensABentLoop) {
  const Scene scene = makeScene(kLoop);
  const std::map<int64_t, Pose> bent = bentLoop();
  const GlobalBaResult result = globalBundleAdjustment(bent, pointsFromDepth(bent, scene.observations),
                                                       scene.observations, config());
  ASSERT_TRUE(result.stats.success) << result.stats.termination;
  const SegmentEvaluation before = compareToTruth(bent, scene.truth);
  const SegmentEvaluation after = compareToTruth(result.poses, scene.truth);
  std::printf("[ global_ba ] bent loop: ATE %.4f -> %.4f m, scale %.4f -> %.4f, RMS %.2f -> %.2f px, depth residual "
              "%.1f -> %.1f mm, %d iterations, %d of %zu observations removed, %.0f ms\n",
              before.ate_rmse_m, after.ate_rmse_m, before.alignment.scale, after.alignment.scale, result.stats.rms_before_px,
              result.stats.rms_after_px, 1000.0 * result.stats.depth_bias_before_m,
              1000.0 * result.stats.depth_bias_after_m, result.stats.iterations, result.stats.removed,
              scene.observations.size(), result.stats.ms);
  EXPECT_GT(std::abs(before.alignment.scale - 1.0), 0.01);
  EXPECT_LT(after.ate_rmse_m, 0.5 * before.ate_rmse_m);
  EXPECT_NEAR(after.alignment.scale, 1.0, 0.003);
  EXPECT_LT(result.stats.removed, 0.05 * static_cast<double>(scene.observations.size()));
  EXPECT_EQ(result.poses.at(0).t, bent.at(0).t);  // fixed
}

TEST(GlobalBa, EndsWhenCancelled) {
  const Scene scene = makeScene(kLoop);
  const std::map<int64_t, Pose> bent = bentLoop();
  const std::atomic<bool> cancel{true};
  const GlobalBaResult result = globalBundleAdjustment(bent, pointsFromDepth(bent, scene.observations),
                                                       scene.observations, config(), &cancel);
  std::printf("[ global_ba ] cancelled: %s after %d iterations\n", result.stats.termination.c_str(),
              result.stats.iterations);
  EXPECT_FALSE(result.stats.success);
  EXPECT_LE(result.stats.iterations, 1);
  EXPECT_TRUE(result.poses.empty());
}

TEST(GlobalBa, SurvivesAPointBehindTheCamera) {
  Scene scene = makeScene(kLoop);
  const std::map<int64_t, Pose> bent = bentLoop();
  const std::map<int64_t, Eigen::Vector3d> points = pointsFromDepth(bent, scene.observations);
  // The first keyframe claims to see a point that is behind it, on the other side of the circle.
  for (const auto& [id, X] : points) {
    if (bent.at(0).apply(X).z() > -1.0) continue;
    scene.observations.push_back({0, id, Eigen::Vector2d(0.1, 0.1), 0.0});
    break;
  }
  const GlobalBaResult result = globalBundleAdjustment(bent, points, scene.observations, config());
  std::printf("[ global_ba ] point behind the camera: %s\n", result.stats.termination.c_str());
  ASSERT_TRUE(result.stats.success);
  EXPECT_LT(compareToTruth(result.poses, scene.truth).ate_rmse_m, 0.5 * compareToTruth(bent, scene.truth).ate_rmse_m);
}

TEST(GlobalBa, KeyframesWithoutObservationsFollowTheirNeighbours) {
  Scene scene = makeScene(kLoop);
  scene.observations.erase(std::remove_if(scene.observations.begin(), scene.observations.end(),
                                          [](const auto& o) { return o.keyframe == 30; }),
                           scene.observations.end());
  const std::map<int64_t, Pose> bent = bentLoop();
  const GlobalBaResult result =
      globalBundleAdjustment(bent, pointsFromDepth(bent, scene.observations), scene.observations, config());
  ASSERT_TRUE(result.stats.success);
  EXPECT_EQ(result.stats.pose_edges, 2);
  const auto error = [&](const std::map<int64_t, Pose>& poses) {  // where it lies between its neighbours
    const Eigen::Vector3d is = poses.at(30).centerInA() - 0.5 * (poses.at(29).centerInA() + poses.at(31).centerInA());
    const Eigen::Vector3d should = scene.truth.at(30).centerInA() -
                                   0.5 * (scene.truth.at(29).centerInA() + scene.truth.at(31).centerInA());
    return (is - should).norm();
  };
  const double moved = (result.poses.at(30).centerInA() - bent.at(30).centerInA()).norm();
  std::printf("[ global_ba ] keyframe without observations: moved %.4f m, off its neighbours by %.4f m\n", moved,
              error(result.poses));
  EXPECT_GT(moved, 0.03);
  EXPECT_LT(error(result.poses), 0.01);
}

TEST(GlobalBa, RemovesWrongObservationsAndKeepsTheRest) {
  Scene scene = makeScene(kLoop);
  std::mt19937 rng(9);
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  int wrong = 0;
  for (auto& o : scene.observations) {
    const double u = uniform(rng);
    if (u < 0.03) {  // matched to another corner, 20-60 px away
      const double angle = 2.0 * M_PI * uniform(rng), px = 20.0 + 40.0 * uniform(rng);
      o.observed += px / kFocal * Eigen::Vector2d(std::cos(angle), std::sin(angle));
    } else if (u < 0.06) {
      o.depth += 0.5;
    } else {
      continue;
    }
    ++wrong;
  }
  const std::map<int64_t, Pose> bent = bentLoop();
  const GlobalBaResult result =
      globalBundleAdjustment(bent, pointsFromDepth(bent, scene.observations), scene.observations, config());
  ASSERT_TRUE(result.stats.success) << result.stats.termination;
  const SegmentEvaluation before = compareToTruth(bent, scene.truth), after = compareToTruth(result.poses, scene.truth);
  std::printf("[ global_ba ] %d wrong of %zu: %d removed, ATE %.4f -> %.4f m, scale %.4f\n", wrong,
              scene.observations.size(), result.stats.removed, before.ate_rmse_m, after.ate_rmse_m, after.alignment.scale);
  EXPECT_LT(after.ate_rmse_m, 0.25 * before.ate_rmse_m);
  EXPECT_NEAR(after.alignment.scale, 1.0, 0.003);
  EXPECT_GT(result.stats.removed, 0.9 * wrong);
  EXPECT_LT(result.stats.removed, wrong + 0.05 * static_cast<double>(scene.observations.size()));
}

TEST(GlobalBa, IgnoresANumberThatIsNotOne) {
  Scene scene = makeScene(kLoop);
  scene.observations[scene.observations.size() / 2].observed.x() = std::nan("");
  scene.observations[scene.observations.size() / 3].depth = std::nan("");
  const std::map<int64_t, Pose> bent = bentLoop();
  const GlobalBaResult result =
      globalBundleAdjustment(bent, pointsFromDepth(bent, scene.observations), scene.observations, config());
  EXPECT_TRUE(result.stats.success) << result.stats.termination;
}

TEST(GlobalBa, LeavesTheInputAloneWhenItCannotHelp) {
  const std::map<int64_t, Pose> bent = bentLoop();
  const GlobalBaResult result = globalBundleAdjustment(bent, {}, {}, config());
  EXPECT_TRUE(result.stats.ran);
  EXPECT_FALSE(result.stats.success);
  EXPECT_TRUE(result.poses.empty());
}

}  // namespace
}  // namespace anchora
