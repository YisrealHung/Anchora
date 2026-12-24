// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
// 6-DoF SE(3) pose graph optimization for RGB-D loop closure.
#pragma once

#include "anchora/geometry/two_view.hpp"

#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace anchora {

// Relative pose constraint between two keyframes:
// `to_from_from` maps a point in `from`'s camera frame into `to`'s camera frame,
// i.e. T_{to, from} = T_{to, world} * T_{from, world}^{-1}.
struct PoseGraphEdge {
  int64_t from = -1;
  int64_t to = -1;
  Pose to_from_from;
  // Inverse standard deviations (rad^-1 and m^-1).
  double rot_weight = 100.0;
  double trans_weight = 100.0;
  bool is_loop = false;
};

struct PoseGraphConfig {
  int max_iterations = 30;
  // Huber loss scale (in weighted residual units) applied to loop edges; 0 disables.
  double loop_huber = 5.0;
  int num_threads = 1;
};

struct PoseGraphStats {
  int nodes = 0;
  int edges = 0;
  int loop_edges = 0;
  int iterations = 0;
  double initial_cost = 0.0;
  double final_cost = 0.0;
  double ms = 0.0;
};

// Optimizes `poses` (keyframe index -> cam_from_world) in place to satisfy `edges`.
// Keyframes in `fixed` stay constant; if `fixed` is empty, the smallest keyframe index is fixed.
PoseGraphStats optimizePoseGraph(std::unordered_map<int64_t, Pose>& poses,
                                 const std::vector<PoseGraphEdge>& edges,
                                 const std::unordered_set<int64_t>& fixed,
                                 const PoseGraphConfig& config = {});

}  // namespace anchora
