// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
// Bundle adjustment over all keyframes of an RGB-D map: every pose and point at once, from the
// measurements alone (no marginalization or position priors, which summarize the same measurements).
#pragma once

#include "anchora/camera/rig_geometry.hpp"
#include "anchora/odometry/map.hpp"

#include <Eigen/Core>

#include <atomic>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace anchora {

struct GlobalBaObservation {
  int64_t keyframe = 0;
  int64_t point = 0;
  Eigen::Vector2d observed = Eigen::Vector2d::Zero();  // normalized coordinates
  double depth = 0.0;                                  // sensor depth (m), 0 = none
  int camera = 0;                                      // of the rig, which saw it
};

struct GlobalBaConfig {
  double focal_px = 500.0;
  RigGeometry rig;  // several cameras: `poses` are the reference's
  // As in the window optimization (BaConfig).
  double huber_px = 2.0;
  double outlier_px = 4.0;
  double depth_noise_a = 0.0015;
  double depth_noise_b = 0.0019;
  int num_threads = 2;
  int iterations = 5;  // of the second round, after the outliers were removed; 15 or 60 gain nothing
  double max_seconds = 60.0;  // of solving; then the best state so far counts
};

struct GlobalBaStats {
  bool ran = false;
  bool success = false;
  std::string termination;  // of the last round, or why there was none
  int iterations = 0;       // both rounds
  int poses = 0, points = 0, observations = 0;  // in the last round
  int pose_edges = 0;       // relative-pose edges between weakly connected neighbours
  int removed = 0;          // observations dropped: behind the camera, too close, or outliers
  // Over the observations of the last round, with the input and with the result.
  double initial_cost = 0.0, final_cost = 0.0;
  double rms_before_px = 0.0, rms_after_px = 0.0;
  double depth_bias_before_m = 0.0, depth_bias_after_m = 0.0;  // mean of predicted - measured depth
  double ms = 0.0;
};

struct GlobalBaResult {
  GlobalBaStats stats;
  // Only with stats.success. Points seen by fewer than two keyframes are left out.
  std::map<int64_t, Pose> poses;
  std::map<int64_t, Eigen::Vector3d> points;
};

// Optimizes keyframe poses (index -> cam_from_world) and points (world) together. The oldest keyframe
// is fixed; depth gives the scale. Of several observations of a point in one keyframe the first counts.
// Setting `cancel` (optional) from another thread ends it at the next iteration, without success.
GlobalBaResult globalBundleAdjustment(const std::map<int64_t, Pose>& poses,
                                      const std::map<int64_t, Eigen::Vector3d>& points,
                                      const std::vector<GlobalBaObservation>& observations,
                                      const GlobalBaConfig& config, const std::atomic<bool>* cancel = nullptr);

// World positions from each point's first observation with depth (points without one are left out).
std::map<int64_t, Eigen::Vector3d> pointsFromDepth(const std::map<int64_t, Pose>& poses,
                                                   const std::vector<GlobalBaObservation>& observations,
                                                   const RigGeometry& rig = {});

}  // namespace anchora
