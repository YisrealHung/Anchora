// Copyright 2026 MyVO contributors. SPDX-License-Identifier: Apache-2.0
// Keyframes and landmarks shared by the odometry and the window optimizer.
#pragma once

#include "myvo/geometry/two_view.hpp"

#include <Eigen/Core>

#include <cstdint>
#include <unordered_map>

namespace myvo {

struct MapPoint {
  Eigen::Vector3d position;  // world frame
  // Host: the first keyframe that observed the point; it is marginalized together with it.
  int64_t first_keyframe = 0;
  int observations = 0;
  int outlier_streak = 0;
  // Observations from keyframes with index <= marginalized_until are already folded into
  // the marginalization prior and must not be used again. Newer observations keep the
  // point alive as a variable, so a long track keeps improving after its host left.
  int64_t marginalized_until = -1;
  // Placed at an assumed depth along its viewing ray because it could not be
  // triangulated (rotation-only motion). Used by PnP only, never by the window optimization.
  bool provisional = false;
};

struct Keyframe {
  int64_t index = 0;
  int64_t timestamp_ns = 0;
  Pose cam_from_world;
  std::unordered_map<int64_t, Eigen::Vector2d> observations;  // track id -> normalized coordinates
  std::unordered_map<int64_t, double> depths;                 // track id -> sensor depth (m), RGB-D only
};

}  // namespace myvo
