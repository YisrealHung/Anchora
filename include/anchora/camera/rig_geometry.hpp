// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
// Several rigidly mounted, synchronized RGB-D cameras used as one sensor. Camera 0 is the reference:
// every pose of the odometry is its pose. See docs/design/17_multi_rgbd.md.
#pragma once

#include "anchora/geometry/two_view.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace anchora {

constexpr int kMaxRigCameras = 4;

// A feature is tracked in one camera, so its track id also says which: camera << 48 | id in that camera's
// tracker. Ids of camera 0 are the tracker's own, and those of ORB landmarks (from 1 << 40) stay apart.
constexpr int kTrackCameraShift = 48;
inline int64_t rigTrackId(int camera, int64_t id) { return (static_cast<int64_t>(camera) << kTrackCameraShift) | id; }
inline int cameraOfTrack(int64_t id) { return static_cast<int>(id >> kTrackCameraShift); }

struct RigCamera {
  Pose cam_from_ref;  // identity for camera 0
  double focal_px = 500.0;
  // Depth standard deviation: sigma(z) = depth_noise_a + depth_noise_b z^2.
  double depth_noise_a = 0.0015;
  double depth_noise_b = 0.0019;
};

struct RigGeometry {
  std::vector<RigCamera> cameras;  // camera 0 first; empty: a single camera

  bool single() const { return cameras.size() < 2; }
  // Pose of `camera` for a pose of the reference. That of camera 0 is returned as it is.
  Pose camFromWorld(int camera, const Pose& ref_from_world) const {
    if (camera <= 0) return ref_from_world;
    const Pose& c = cameras.at(static_cast<size_t>(camera)).cam_from_ref;
    return {c.R * ref_from_world.R, c.R * ref_from_world.t + c.t};
  }
};

}  // namespace anchora
