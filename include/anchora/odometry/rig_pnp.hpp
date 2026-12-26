// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
// Pose of a camera rig from 2D-3D matches in any of its cameras.
#pragma once

#include "anchora/camera/rig_geometry.hpp"

#include <Eigen/Core>

#include <vector>

namespace anchora {

struct RigMatch {
  Eigen::Vector3d world;
  Eigen::Vector2d normalized;  // in its camera
  int camera = 0;
};

struct RigPnpResult {
  bool found = false;
  Pose ref_from_world;
  std::vector<int> inliers;  // indices into the matches
};

// Matches within `threshold_px` of a pose of the reference camera.
std::vector<int> rigInliers(const std::vector<RigMatch>& matches, const RigGeometry& rig, const Pose& ref_from_world,
                            double threshold_px);

// RANSAC: a minimal sample from one camera gives the pose of the whole rig, the matches of all cameras
// judge it. `guess` (optional) is one more candidate. Then least squares on all inliers.
RigPnpResult solveRigPnp(const std::vector<RigMatch>& matches, const RigGeometry& rig, double threshold_px,
                         int max_iterations, const Pose* guess = nullptr);

}  // namespace anchora
