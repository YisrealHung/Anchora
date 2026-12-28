// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
// Keyframes and landmarks shared by the odometry and the window optimizer.
#pragma once

#include "anchora/geometry/two_view.hpp"

#include <Eigen/Core>

#include <array>
#include <cstdint>
#include <cstring>
#include <unordered_map>

namespace anchora {

// 256-bit ORB descriptor of a map point's appearance in a keyframe, for finding the point
// again (docs/design/12_orb_keyframe_map.md).
using Descriptor = std::array<uint8_t, 32>;
inline int hammingDistance(const Descriptor& a, const Descriptor& b) {
  uint64_t distance = 0;
  for (size_t i = 0; i < a.size(); i += sizeof(uint64_t)) {
    uint64_t x, y;
    std::memcpy(&x, a.data() + i, sizeof(x));
    std::memcpy(&y, b.data() + i, sizeof(y));
    x ^= y;
    // Counts the bits: in pairs, in fours, in bytes, then the sum of the bytes.
    x -= (x >> 1) & 0x5555555555555555u;
    x = (x & 0x3333333333333333u) + ((x >> 2) & 0x3333333333333333u);
    distance += (((x + (x >> 4)) & 0x0f0f0f0f0f0f0f0fu) * 0x0101010101010101u) >> 56;
  }
  return static_cast<int>(distance);
}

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
  // ORB landmarks from outside the window found in this keyframe, which anchor it to the
  // older map (docs/design/12_orb_keyframe_map.md §3.1 A).
  std::unordered_map<int64_t, Eigen::Vector2d> landmark_observations;  // landmark id -> normalized
  std::unordered_map<int64_t, double> landmark_depths;                 // landmark id -> sensor depth (m)
  std::unordered_map<int64_t, int> landmark_cameras;                   // landmark id -> camera of the rig, if not 0
};

// An observation kept for the global bundle adjustment after its keyframe left the window. Only
// measurements, nothing in world coordinates: they stay valid when the map is moved.
struct KeyframeObservation {
  int64_t point = 0;             // track id or landmark id
  float x = 0.0f, y = 0.0f;      // normalized coordinates
  float depth = 0.0f;            // sensor depth (m), 0 = none
  uint8_t camera = 0;            // of the rig, which saw it
};

// An ORB landmark as the window optimization sees it: a point with a Gaussian prior at the
// position the older map gives it (information already scaled by the prior weight), or
// held fixed there.
struct LandmarkAnchor {
  Eigen::Vector3d position = Eigen::Vector3d::Zero();
  Eigen::Matrix3d information = Eigen::Matrix3d::Zero();
  bool fixed = false;
};

// A map point whose track ended after its position had been estimated: kept outside the
// window so that it can be found again when the camera comes back
// (docs/design/11_local_map_reuse.md).
struct InactivePoint {
  Eigen::Vector3d position;  // world frame
  Eigen::Matrix3d information = Eigen::Matrix3d::Zero();
  Descriptor descriptor{};   // ORB, in the last keyframe that described it
  int octave = 0;            // pyramid level of that ORB keypoint
  double distance = 0.0;     // camera distance then (predicts the level at other distances)
  Eigen::Vector3d normal = Eigen::Vector3d::UnitZ();  // unit viewing direction at the last keyframe
  int64_t created_keyframe = 0;
  int64_t last_keyframe = 0;
  int64_t last_timestamp_ns = 0;
  Eigen::Vector3d in_last_camera = Eigen::Vector3d::Zero();  // position in that keyframe's camera
  int visible = 0;  // times it projected into a keyframe that looked for it
  int found = 0;    // times it was matched there
};

}  // namespace anchora
