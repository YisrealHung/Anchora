// Copyright 2026 MyVO contributors. SPDX-License-Identifier: Apache-2.0
// Monocular visual odometry: initialization, PnP tracking, keyframes and continuous
// triangulation. See docs/design/06_tracking_and_keyframes.md.
#pragma once

#include "myvo/calibration/rig.hpp"
#include "myvo/frontend/feature_tracker.hpp"
#include "myvo/geometry/two_view.hpp"
#include "myvo/initialization/monocular_initializer.hpp"
#include "myvo/odometry/map.hpp"
#include "myvo/optimization/window_optimizer.hpp"

#include <Eigen/Core>

#include <cstdint>
#include <deque>
#include <future>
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
  // Run the window optimization on the calling thread (deterministic; tests, comparisons).
  bool synchronous_ba = false;
  // Below this many tracked map points, tracks that cannot be triangulated get a
  // provisional point (rotation-only motion); see docs/design/08_async_ba_and_robustness.md.
  int provisional_trigger_points = 60;
  // ... or when fewer than this fraction of the tracked features have a map point (the map
  // is not keeping up with the motion, e.g. a fast turn).
  double provisional_trigger_ratio = 0.3;
  // After a re-initialization, continue in the previous segment's frame and scale, if
  // the last good pose is at most max_chain_gap_s older than the new reference frame
  // (the motion in between is unknown and assumed small).
  bool chain_segments = true;
  double max_chain_gap_s = 1.0;
  // RGB-D: a PnP pose that fails the inlier tests while tracking is still accepted if it
  // has at least reanchor_min_inliers inliers and the current frame's depths agree with
  // the predicted depths of at least reanchor_min_depth_agreement of the inliers that have
  // one. The map is then rebuilt from this frame's depths at that pose, in the same segment
  // (docs/design/10_rgbd.md). reanchor_min_inliers = 0 disables it.
  int reanchor_min_inliers = 15;
  double reanchor_min_depth_agreement = 0.6;
  // RGB-D: false skips the probation (a map built from depth has no two-view ambiguity), so
  // tracking (re-anchoring, the last good pose for chaining) starts right at initialization.
  // Halves the segments on fr1_rpy but loses about 0.7 cm of whole-run ATE, hence on by
  // default (docs/validation/2026-10-28_rgbd_reanchor.md §5).
  bool rgbd_probation = true;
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
  Reanchored,  // RGB-D: the map was rebuilt from this frame's depths, same segment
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
  // RGB-D: fraction of the PnP inliers with a depth whose depth agrees with the pose
  // (computed only when the inlier tests fail while tracking; -1 otherwise).
  double depth_agreement = -1.0;
  bool keyframe_inserted = false;
  int new_points = 0;
  int map_points = 0;
  bool ba_ran = false;     // a window optimization finished and was merged this frame
  BaStats ba;
  int provisional_points = 0;  // created this frame
  int upgraded_points = 0;     // provisional points that got a proper triangulation
  bool chained = false;        // this initialization continues the previous segment's frame
  std::vector<int64_t> inlier_ids;   // landmarks used by this frame's pose
  std::vector<int64_t> outlier_ids;  // landmarks rejected (and removed) this frame
  InitializerStatus init;            // valid while initializing
  // When initialization succeeds, the reference frame gets a pose too.
  bool reference_pose_emitted = false;
  int64_t reference_timestamp_ns = 0;
  Pose reference_cam_from_world;
  double ms = 0.0;
  // Breakdown of ms (the rest is bookkeeping).
  double ms_merge = 0.0;     // merging a finished background optimization
  double ms_pnp = 0.0;       // correspondences + PnP + inlier classification
  double ms_keyframe = 0.0;  // keyframe insertion: new points, BA job snapshot (or sync BA)
};

class MonocularOdometry {
 public:
  MonocularOdometry(const OdometryConfig& config, const InitializerConfig& init_config, double focal_px);
  ~MonocularOdometry();
  MonocularOdometry(const MonocularOdometry&) = delete;
  MonocularOdometry& operator=(const MonocularOdometry&) = delete;

  // Feed every frame from a tracker that has a camera model, in time order.
  OdometryResult process(const TrackedFrame& frame);
  // Starts over in a fresh, unrelated frame (no segment chaining).
  void reset();
  // Switches to RGB-D mode (docs/design/10_rgbd.md): features carry depth_m, the map is
  // metric, initialization needs no motion and BA uses depth residuals. Call before the
  // first frame.
  void enableDepth(const DepthCalibration& depth);
  bool rgbd() const { return rgbd_; }

  OdometryState state() const { return state_; }
  // Angular velocity from the last two posed frames, for the front end's next frame
  // (docs/design/09_fast_rotation.md). Invalid until two consecutive frames had a pose.
  MotionPrior motionPrior() const { return motion_prior_; }
  const std::unordered_map<int64_t, MapPoint>& map() const { return map_; }
  const std::deque<Keyframe>& keyframes() const { return keyframes_; }

 private:
  // A window optimization job: copies of the window, run on the worker thread.
  struct BaJob {
    std::deque<Keyframe> keyframes;
    std::unordered_map<int64_t, MapPoint> map;
    std::unordered_set<int64_t> fixed;            // gauge for optimize()
    std::unordered_set<int64_t> fixed_keyframes;  // initialization keyframes, for marginalization
    int max_keyframes = 0;
    bool marginalize = true;
  };
  struct BaJobResult {
    std::deque<Keyframe> keyframes;
    std::unordered_map<int64_t, MapPoint> map;
    std::vector<int64_t> removed_keyframes;  // marginalized or dropped, oldest first
    BaStats stats;
  };
  static BaJobResult runBaJob(WindowOptimizer& optimizer, BaJob job);

  void startFromInitialization(const TrackedFrame& frame, const InitializationResult& init, OdometryResult* result);
  void startFromDepth(const TrackedFrame& frame, OdometryResult* result);
  // Replaces the window and map with one keyframe at `pose` whose points come from the
  // frame's depths; tracks in `exclude` are left out of both.
  void seedFromDepth(const TrackedFrame& frame, const Pose& pose, const std::unordered_set<int64_t>& exclude = {});
  // Places the newly initialized keyframes and map in the previous segment's frame.
  void chain(double scale, OdometryResult* result);
  void restart(bool keep_continuity);
  void dropMap();
  // Starts a window optimization if keyframes were added since the last one.
  void maybeStartBa(OdometryResult* result);
  // Merges a finished optimization; returns true if one was merged.
  bool pollBa(BaStats* stats, bool wait);
  void mergeBa(BaJobResult result);
  bool shouldInsertKeyframe(const TrackedFrame& frame, const Pose& pose, int tracked) const;
  bool mapRunningLow(int tracked, size_t features) const;
  void insertKeyframe(const TrackedFrame& frame, const Pose& pose, OdometryResult* result);
  // Removes points that no longer serve tracking or the window optimization.
  void pruneMap(const std::unordered_set<int64_t>& alive);
  // New points, upgrades of provisional points, and provisional points when the map runs low.
  void triangulateNewPoints(const Keyframe& current, OdometryResult* result);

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
  WindowOptimizer optimizer_;  // owned by the BA job while one is running
  std::unordered_set<int64_t> fixed_keyframes_;  // the two initialization keyframes
  std::future<BaJobResult> ba_job_;
  int64_t last_optimized_keyframe_ = -1;
  // Last pose that passed probation, for chaining the next segment to it.
  bool has_last_good_ = false;
  Pose last_good_pose_;
  int64_t last_good_timestamp_ns_ = 0;
  double last_good_depth_ = 1.0;  // median depth of its PnP inliers
  // Constant angular velocity model.
  void updateMotion(const OdometryResult& result);
  MotionPrior motion_prior_;
  bool rgbd_ = false;
  int init_min_features_ = 100;
  bool has_previous_pose_ = false;
  Eigen::Matrix3d previous_R_wc_ = Eigen::Matrix3d::Identity();
  int64_t previous_pose_timestamp_ns_ = 0;
};

}  // namespace myvo
