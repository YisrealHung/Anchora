// Copyright 2026 MyVO contributors. SPDX-License-Identifier: Apache-2.0
// Keyframes and landmarks shared by the odometry and the window optimizer.
#pragma once

#include "myvo/geometry/two_view.hpp"

#include <Eigen/Core>

#include <array>
#include <cstdint>
#include <unordered_map>

namespace myvo {

// Image around a point in a keyframe, centered on it, for finding the point again by patch
// alignment (docs/design/11_local_map_reuse.md): pyramid levels 0 and 1 (half resolution).
struct ReferencePatch {
  static constexpr int kSize0 = 31;
  static constexpr int kSize1 = 17;
  std::array<uint8_t, kSize0 * kSize0> level0{};
  std::array<uint8_t, kSize1 * kSize1> level1{};
};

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
  // Position information (3x3, world frame) from the last marginalization that used at
  // least two measurements of the point; zero until then.
  Eigen::Matrix3d information = Eigen::Matrix3d::Zero();
};

struct Keyframe {
  int64_t index = 0;
  int64_t timestamp_ns = 0;
  Pose cam_from_world;
  std::unordered_map<int64_t, Eigen::Vector2d> observations;  // track id -> normalized coordinates
  std::unordered_map<int64_t, double> depths;                 // track id -> sensor depth (m), RGB-D only
};

// A map point whose track ended after its position had been estimated: kept outside the
// window so that it can be found again when the camera comes back
// (docs/design/11_local_map_reuse.md).
struct InactivePoint {
  Eigen::Vector3d position;  // world frame
  Eigen::Matrix3d information = Eigen::Matrix3d::Zero();
  ReferencePatch patch;      // in the last keyframe that observed it
  Pose reference_pose;       // that keyframe's cam_from_world
  Eigen::Vector3d normal = Eigen::Vector3d::UnitZ();  // unit viewing direction at the last keyframe
  int64_t last_keyframe = 0;
  int64_t last_timestamp_ns = 0;
  Eigen::Vector3d in_last_camera = Eigen::Vector3d::Zero();  // position in that keyframe's camera
  int visible = 0;  // times it projected into a keyframe that looked for it
  int found = 0;    // times it was matched there
};

}  // namespace myvo
