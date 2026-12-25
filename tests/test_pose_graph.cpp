// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/optimization/pose_graph.hpp"

#include "anchora/geometry/rotation.hpp"

#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <unordered_map>
#include <vector>

namespace anchora {
namespace {

Pose compose(const Pose& a_from_b, const Pose& b_from_c) {
  return {a_from_b.R * b_from_c.R, a_from_b.R * b_from_c.t + a_from_b.t};
}

Pose invertPose(const Pose& p) { return {p.R.transpose(), -p.R.transpose() * p.t}; }

Pose relative(const Pose& to_from_world, const Pose& from_from_world) {
  return compose(to_from_world, invertPose(from_from_world));
}

// Circular loop of N keyframes with constant per-step yaw + translation drift.
void runCircleLoopTest(int n, double max_err_m) {
  constexpr double kRadius = 4.0;
  std::vector<Pose> truth(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) {
    const double theta = 2.0 * M_PI * i / n;
    const Eigen::Vector3d center(kRadius * std::cos(theta), 0.0, kRadius * std::sin(theta));
    const Eigen::Matrix3d R_wc = Eigen::AngleAxisd(-theta, Eigen::Vector3d::UnitY()).toRotationMatrix();
    truth[static_cast<size_t>(i)] = {R_wc.transpose(), -R_wc.transpose() * center};
  }

  // Inject drift per odometry step: +0.25 deg yaw and +8 mm translation per keyframe.
  const Pose step_drift{Eigen::AngleAxisd(0.25 * M_PI / 180.0, Eigen::Vector3d::UnitY()).toRotationMatrix(),
                        Eigen::Vector3d(0.008, 0.002, -0.005)};
  std::unordered_map<int64_t, Pose> est;
  std::vector<PoseGraphEdge> edges;
  est[0] = truth[0];
  for (int i = 1; i < n; ++i) {
    const Pose rel_noisy = compose(step_drift, relative(truth[static_cast<size_t>(i)], truth[static_cast<size_t>(i - 1)]));
    est[i] = compose(rel_noisy, est[i - 1]);
    edges.push_back({i - 1, i, rel_noisy, 100.0, 100.0, false});
  }
  const double before_gap = (est[n - 1].centerInA() - truth[static_cast<size_t>(n - 1)].centerInA()).norm();
  ASSERT_GT(before_gap, 0.2);

  // Exact loop closure edge from keyframe 0 to keyframe n-1.
  edges.push_back({0, n - 1, relative(truth[static_cast<size_t>(n - 1)], truth[0]), 200.0, 200.0, true});

  const PoseGraphStats stats = optimizePoseGraph(est, edges, {0});
  EXPECT_EQ(stats.nodes, n);
  EXPECT_EQ(stats.loop_edges, 1);
  EXPECT_LT(stats.final_cost, stats.initial_cost);

  double after_gap = (est[n - 1].centerInA() - truth[static_cast<size_t>(n - 1)].centerInA()).norm();
  double rot_gap = rotationAngleDeg(est[n - 1].R, truth[static_cast<size_t>(n - 1)].R);
  std::printf("[ pose_graph ] N=%d: gap %.3f m -> %.4f m (rot %.3f deg) in %.1f ms (%d iters)\n",
              n, before_gap, after_gap, rot_gap, stats.ms, stats.iterations);
  EXPECT_LT(after_gap, max_err_m);
  EXPECT_LT(rot_gap, 0.5);
}

TEST(PoseGraph, ClosesDriftedLoop) { runCircleLoopTest(60, 0.01); }

TEST(PoseGraph, ClosesLargeLoop) { runCircleLoopTest(160, 0.02); }

// A noisy walk around a circle, with loops that do not agree exactly.
struct NoisyLoop {
  std::unordered_map<int64_t, Pose> poses;
  std::vector<PoseGraphEdge> edges;
};

NoisyLoop noisyLoop(int n) {
  std::mt19937 random(3);
  std::normal_distribution<double> noise;
  const auto truth = [n](int i) {
    const Eigen::Matrix3d R =
        Eigen::AngleAxisd(2.0 * M_PI * i / n, Eigen::Vector3d::UnitY()).toRotationMatrix();
    return Pose{R, -R * Eigen::Vector3d(3.0 * std::cos(2.0 * M_PI * i / n), 0.0, 3.0 * std::sin(2.0 * M_PI * i / n))};
  };
  NoisyLoop out;
  out.poses[0] = truth(0);
  for (int i = 1; i < n; ++i) {
    Pose step = relative(truth(i), truth(i - 1));
    step.t += 0.003 * Eigen::Vector3d(noise(random), noise(random), noise(random));
    step.R = step.R * Eigen::AngleAxisd(0.002 * noise(random), Eigen::Vector3d::UnitX()).toRotationMatrix();
    out.poses[i] = compose(step, out.poses[i - 1]);
    out.edges.push_back({i - 1, i, step, 100.0, 100.0, false});
  }
  out.edges.push_back({0, n - 1, relative(truth(n - 1), truth(0)), 200.0, 200.0, true});
  out.edges.push_back({n / 10, n - n / 10, relative(truth(n - n / 10), truth(n / 10)), 200.0, 200.0, true});
  return out;
}

// Loops are closed while the camera runs. The iterative solver used before stopped at its limit of
// iterations, 0.3 s later and short of the optimum.
TEST(PoseGraph, ConvergesOnALongChain) {
  NoisyLoop g = noisyLoop(700);
  const PoseGraphStats first = optimizePoseGraph(g.poses, g.edges, {0});
  EXPECT_LT(first.iterations, 15);
  EXPECT_LT(first.final_cost, first.initial_cost);
  PoseGraphConfig thorough;
  thorough.max_iterations = 300;
  const PoseGraphStats again = optimizePoseGraph(g.poses, g.edges, {0}, thorough);
  EXPECT_GT(again.final_cost, 0.999 * first.final_cost);
}

TEST(PoseGraph, KeepsFixedAndUnconnectedPoses) {
  NoisyLoop g = noisyLoop(50);
  g.poses[1000] = g.poses.at(7);  // no edge
  const std::unordered_map<int64_t, Pose> before = g.poses;
  optimizePoseGraph(g.poses, g.edges, {0, 20});
  const auto moved = [&](int64_t id) { return (g.poses.at(id).centerInA() - before.at(id).centerInA()).norm(); };
  EXPECT_LT(moved(0), 1e-12);
  EXPECT_LT(moved(20), 1e-12);
  EXPECT_LT(moved(1000), 1e-9);
  EXPECT_GT(moved(49), 1e-4);

  // Without a fixed pose, the first one stays.
  g = noisyLoop(50);
  optimizePoseGraph(g.poses, g.edges, {});
  EXPECT_LT(moved(0), 1e-12);
  EXPECT_GT(moved(20), 1e-4);
}

// The robust loss: a loop that is far off pulls less than its weight. Over a short distance: a long
// chain would absorb the whole error.
TEST(PoseGraph, LimitsThePullOfAWrongLoop) {
  const auto farthest = [](double huber) {
    NoisyLoop g = noisyLoop(200);
    optimizePoseGraph(g.poses, g.edges, {0});
    const std::unordered_map<int64_t, Pose> right = g.poses;
    PoseGraphEdge wrong = g.edges.back();
    wrong.from = 40;
    wrong.to = 42;
    wrong.to_from_from = relative(right.at(42), right.at(40));
    wrong.to_from_from.t.x() += 1.0;
    g.edges.push_back(wrong);
    PoseGraphConfig config;
    config.loop_huber = huber;
    optimizePoseGraph(g.poses, g.edges, {0}, config);
    double d = 0.0;
    for (const auto& [id, pose] : right) d = std::max(d, (g.poses.at(id).centerInA() - pose.centerInA()).norm());
    return d;
  };
  EXPECT_LT(farthest(5.0), 0.5 * farthest(0.0));
}

// So far from the optimum that whole steps can make it worse.
TEST(PoseGraph, ConvergesFromFarAway) {
  int refused = 0;
  for (int seed = 0; seed < 8; ++seed) {
    NoisyLoop g = noisyLoop(40);
    std::mt19937 random(static_cast<unsigned>(seed));
    std::normal_distribution<double> noise;
    for (int i = 1; i < 40; ++i) {
      Pose& p = g.poses.at(i);
      const Eigen::Vector3d turn(noise(random), noise(random), noise(random));
      p.R = p.R * Eigen::AngleAxisd(0.8 * turn.norm(), turn.normalized()).toRotationMatrix();
      p.t += Eigen::Vector3d(noise(random), noise(random), noise(random));
    }
    // One iteration at a time: the cost must never go up, and what is reported must be what is returned.
    PoseGraphConfig config;
    double cost = std::numeric_limits<double>::infinity();
    for (int limit = 1; limit <= 12; ++limit) {
      std::unordered_map<int64_t, Pose> poses = g.poses;
      config.max_iterations = limit;
      const PoseGraphStats stats = optimizePoseGraph(poses, g.edges, {0}, config);
      EXPECT_LE(stats.final_cost, cost);
      refused += stats.final_cost == cost ? 1 : 0;
      cost = stats.final_cost;
      EXPECT_NEAR(optimizePoseGraph(poses, g.edges, {0}, config).initial_cost, cost, 1e-6 * cost);
    }
    config.max_iterations = 1000;
    std::unordered_map<int64_t, Pose> poses = g.poses;
    const double first = optimizePoseGraph(poses, g.edges, {0}, config).final_cost;
    EXPECT_GT(optimizePoseGraph(poses, g.edges, {0}, config).final_cost, 0.99 * first);
  }
  EXPECT_GT(refused, 0);  // otherwise this tests nothing new
}

}  // namespace
}  // namespace anchora
