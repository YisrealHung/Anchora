// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/optimization/pose_graph.hpp"

#include "anchora/geometry/rotation.hpp"

#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include <cmath>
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

TEST(PoseGraph, ClosesDriftedLoopDense) { runCircleLoopTest(60, 0.01); }

TEST(PoseGraph, ClosesLargeLoopIterative) { runCircleLoopTest(160, 0.02); }

}  // namespace
}  // namespace anchora
