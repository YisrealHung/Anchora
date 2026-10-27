// Copyright 2026 MyVO contributors. SPDX-License-Identifier: Apache-2.0
// Monocular visual odometry: initialization, PnP tracking, keyframes and continuous
// triangulation. See docs/design/06_tracking_and_keyframes.md.
#pragma once

#include "myvo/frontend/feature_tracker.hpp"
#include "myvo/geometry/two_view.hpp"
#include "myvo/initialization/monocular_initializer.hpp"
#include "myvo/odometry/map.hpp"
#include "myvo/optimization/window_optimizer.hpp"

#include <Eigen/Core>

#include <cstdint>
#include <deque>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace myvo {

struct OdometryConfig {
  int min_pnp_inliers = 30;
  double min_inlier_ratio = 0.5;
  double pnp_threshold_px = 3.0;
  int probation_frames = 15;
  // Mean PnP inlier ratio required over the probation frames (single frames only need
  // min_inlier_ratio, so one noisy frame does not discard a good map).
  double probation_min_mean_inlier_ratio = 0.75;
  // A landmark is dropped after this many consecutive PnP outlier verdicts.
  int max_outlier_streak = 3;
  int kf_min_frames = 3;
  int kf_max_frames = 20;
  double kf_min_tracked_ratio = 0.7;
  double kf_min_baseline_ratio = 0.05;
  int max_keyframes = 10;
  double max_reprojection_px = 2.0;
  double min_triangulation_parallax_deg = 1.0;
  BaConfig ba;
};

// Reads the keys present in a YAML file over the defaults; unknown keys are an error.
OdometryConfig loadOdometryConfig(const std::string& path);

enum class OdometryState { Initializing, Probation, Tracking };
const char* toString(OdometryState state);

enum class OdometryEvent {
  None,
  Initialized,
  InitializationRejected,  // the map failed its probation
  TrackingLost,
};
const char* toString(OdometryEvent event);

struct OdometryResult {
  int64_t timestamp_ns = 0;
  OdometryState state = OdometryState::Initializing;
  OdometryEvent event = OdometryEvent::None;
  bool has_pose = false;
  Pose cam_from_world;
  int segment = 0;  // increments after every reset; poses of different segments are unrelated
  int pnp_correspondences = 0;
  int pnp_inliers = 0;
  bool keyframe_inserted = false;
  int new_points = 0;
  int map_points = 0;
  bool ba_ran = false;
  BaStats ba;
  std::vector<int64_t> inlier_ids;   // landmarks used by this frame's pose
  std::vector<int64_t> outlier_ids;  // landmarks rejected (and removed) this frame
  InitializerStatus init;            // valid while initializing
  // When initialization succeeds, the reference frame gets a pose too (identity).
  bool reference_pose_emitted = false;
  int64_t reference_timestamp_ns = 0;
  double ms = 0.0;
};

class MonocularOdometry {
 public:
  MonocularOdometry(const OdometryConfig& config, const InitializerConfig& init_config, double focal_px);

  // Feed every frame from a tracker that has a camera model, in time order.
  OdometryResult process(const TrackedFrame& frame);
  void reset();

  OdometryState state() const { return state_; }
  const std::unordered_map<int64_t, MapPoint>& map() const { return map_; }
  const std::deque<Keyframe>& keyframes() const { return keyframes_; }

 private:
  void startFromInitialization(const TrackedFrame& frame, const InitializationResult& init);
  void dropMap();
  bool shouldInsertKeyframe(const TrackedFrame& frame, const Pose& pose, int tracked) const;
  void insertKeyframe(const TrackedFrame& frame, const Pose& pose, OdometryResult* result);
  // Removes points that no longer serve tracking or the window optimization.
  void pruneMap(const std::unordered_set<int64_t>& alive);
  int triangulateNewPoints(const Keyframe& current);

  OdometryConfig config_;
  double focal_px_;
  MonocularInitializer initializer_;
  OdometryState state_ = OdometryState::Initializing;
  std::unordered_map<int64_t, MapPoint> map_;
  std::deque<Keyframe> keyframes_;
  int64_t next_keyframe_index_ = 0;
  int frames_since_keyframe_ = 0;
  int frames_since_init_ = 0;
  double probation_ratio_sum_ = 0.0;
  int tracked_at_last_keyframe_ = 0;
  int segment_ = 0;
  WindowOptimizer optimizer_;
  std::unordered_set<int64_t> fixed_keyframes_;  // the two initialization keyframes
};

}  // namespace myvo
