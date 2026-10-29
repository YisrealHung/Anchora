// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
// Trajectory files and accuracy metrics (ATE / RPE). See docs/design/06_tracking_and_keyframes.md.
#pragma once

#include <Eigen/Core>

#include <cstdint>
#include <iosfwd>
#include <string>
#include <vector>

namespace anchora {

// Camera pose in the world: X_world = R * X_cam + p.
struct StampedPose {
  int64_t timestamp_ns = 0;
  Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
  Eigen::Vector3d p = Eigen::Vector3d::Zero();
};

// A continuous piece of trajectory with its own (monocular) scale and origin.
using TrajectorySegment = std::vector<StampedPose>;

// TUM format "timestamp tx ty tz qx qy qz qw". A comment line starting with
// "# segment" begins a new segment; files without one hold a single segment.
std::vector<TrajectorySegment> readTumTrajectory(const std::string& path);
void writeTumPose(std::ostream& out, const StampedPose& pose);

// y = scale * R * x + t
struct Similarity {
  double scale = 1.0;
  Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
  Eigen::Vector3d t = Eigen::Vector3d::Zero();
  Eigen::Vector3d apply(const Eigen::Vector3d& x) const { return scale * R * x + t; }
};

// Least-squares alignment of `source` onto `target` (Umeyama 1991); with_scale = Sim(3).
Similarity alignTrajectories(const std::vector<Eigen::Vector3d>& source, const std::vector<Eigen::Vector3d>& target,
                             bool with_scale);

struct EvaluationOptions {
  double max_dt_s = 0.02;     // association window to the nearest ground-truth pose
  bool with_scale = true;     // Sim(3) for monocular, SE(3) when the scale is metric
  double rpe_delta_s = 1.0;   // time step of the relative pose error
};

struct SegmentEvaluation {
  int poses = 0;
  int matched = 0;
  double duration_s = 0.0;
  double length_m = 0.0;  // ground-truth path length over the matched poses
  Similarity alignment;
  double ate_rmse_m = 0.0, ate_mean_m = 0.0, ate_median_m = 0.0, ate_max_m = 0.0;
  int rpe_pairs = 0;
  double rpe_translation_rmse_m = 0.0;
  double rpe_rotation_rmse_deg = 0.0;
};

// Evaluates one segment against a ground truth sorted by time. Segments with fewer
// than 3 matched poses get matched < 3 and no metrics.
SegmentEvaluation evaluateSegment(const TrajectorySegment& estimate, const TrajectorySegment& groundtruth,
                                  const EvaluationOptions& options);

}  // namespace anchora
