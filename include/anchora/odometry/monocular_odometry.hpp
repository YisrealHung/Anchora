// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
// Monocular visual odometry: initialization, PnP tracking, keyframes and continuous
// triangulation. See docs/design/06_tracking_and_keyframes.md.
#pragma once

#include "anchora/calibration/rig.hpp"
#include "anchora/camera/camera_model.hpp"
#include "anchora/camera/rig_geometry.hpp"
#include "anchora/imu/inertial_state.hpp"
#include "anchora/depth/depth_image.hpp"
#include "anchora/frontend/feature_tracker.hpp"
#include "anchora/frontend/orb_features.hpp"
#include "anchora/geometry/two_view.hpp"
#include "anchora/initialization/monocular_initializer.hpp"
#include "anchora/odometry/map.hpp"
#include "anchora/odometry/place_loop.hpp"
#include "anchora/odometry/wheel_odometry.hpp"
#include "anchora/optimization/global_ba.hpp"
#include "anchora/optimization/pose_graph.hpp"
#include "anchora/optimization/window_optimizer.hpp"

#include <Eigen/Core>

#include <atomic>
#include <cstdint>
#include <deque>
#include <functional>
#include <future>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace anchora {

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
  // RGB-D: a point the window optimization moved further away than this many times the median
  // distance of the map (or behind the camera) is dropped. A point without sensor depth can
  // drift towards infinity, and one such point breaks the conditioning of PnP for all the
  // others (docs/design/16_rgbd_map_archive.md). 0 disables it.
  double max_point_distance_ratio = 50.0;
  // When the refined PnP pose explains fewer points than RANSAC's consensus, solve again from
  // the last good pose.
  bool pnp_refine_guard = true;
  // RGB-D: features with depth needed to start (or re-anchor) a map. A structured light camera
  // indoors often has depth on less than half of the image.
  int rgbd_init_min_features = 40;
  // RGB-D: in a fast turn half of the tracks can end up in the wrong place while the others still agree
  // on the pose, and the depth image (not taken at the same moment) cannot confirm it. With at least
  // reanchor_min_inliers of them, this lower inlier ratio is enough to go on with the map, as long as
  // the pose is a plausible motion away from the last good one (docs/design/10_rgbd.md).
  // min_inlier_ratio or more disables it.
  double rgbd_min_inlier_ratio = 0.35;
  BaConfig ba;
  // RGB-D (docs/design/22_fixed_keyframes.md), on with rgbdOdometryConfig(). Keyframes that have left the window hold
  // the points they saw, at their fixed poses, instead of the marginalization prior.
  bool fixed_older_keyframes = false;
  // RGB-D: points whose track has ended are searched for in every frame, by descriptor around the place
  // where the pose expects them, and go on under the new track. The tracker has to describe its features
  // (IFeatureTracker::setKeepKeypoints(usesLocalMap())); without that, nothing is found. Several cameras also need
  // setRig with their imaging; every camera searches for its own points.
  bool local_map_matching = false;
  // Background work (window optimization, landmark updates) runs below normal priority, so
  // that it yields the cores to tracking (docs/validation/2026-10-28_orb_map_phase2.md §5).
  bool background_low_priority = true;
  // Run the window optimization on the calling thread (tests, comparisons; bit-for-bit
  // reproducible together with ba.num_threads = 1).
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
  // Monocular: a pose that fails the inlier tests is kept if at least this many triangulated
  // (not provisional) points, and at least min_inlier_ratio of them, are inliers; a keyframe
  // with (provisional) points for every track is then inserted there. 0 disables it.
  int mono_rescue_min_inliers = 15;
  // RGB-D: false skips the probation (a map built from depth has no two-view ambiguity), so
  // tracking (re-anchoring, the last good pose for chaining) starts right at initialization.
  // Halves the segments on fr1_rpy but loses about 0.7 cm of whole-run ATE, hence on by
  // default (docs/validation/2026-10-28_rgbd_reanchor.md §5).
  bool rgbd_probation = true;
  // Map reuse (docs/design/12_orb_keyframe_map.md). Phase 1: every keyframe's ORB keypoints
  // with depth become landmarks of an ORB map (without depth images: the keypoints on a
  // tracked map point, at its depth); at later keyframes the landmarks are searched for among
  // the keyframe's keypoints, but the matches are only reported (OdometryResult::reuse_*),
  // never used. off | rgbd (report only; needs setCamera) |
  // anchor: as rgbd, and the landmarks from outside the window that a keyframe finds anchor
  // it in the window optimization (§3.1 A).
  std::string reuse_mode = "anchor";
  // anchor: weight of a landmark's position prior (its creation-time information times
  // this); negative holds the landmark fixed (the "frozen" control of design note 11 §4).
  double reuse_prior_weight = 0.3;
  // The same without depth images. Fixed by default: the old landmarks then hold the scale,
  // which otherwise drifts (docs/validation/2026-10-30_mono_orb_map.md).
  double reuse_mono_prior_weight = -1.0;
  // anchor: only landmarks created at least this many keyframes earlier, i.e. outside the window.
  int reuse_anchor_min_age = 10;
  // Without depth images: standard deviation along the line of sight of a landmark made from
  // a triangulated map point, relative to its depth (its information for the prior).
  double reuse_mono_depth_ratio = 0.1;
  // With map reuse: after a loss, the camera is first looked for among the landmarks
  // (descriptor matching + PnP, at least relocalize_min_inliers inliers); if it is found, the
  // map restarts there in the same segment (docs/design/12_orb_keyframe_map.md §4).
  // Monocular, only with relocalize_monocular (off: no measurable gain on TUM fr1, and the
  // attempts cost latency): tried until the two-view initialization succeeds.
  bool relocalize = true;
  bool relocalize_monocular = false;
  int relocalize_min_inliers = 30;
  // RGB-D: frames to keep trying (without a pose) before starting a new segment: a loss
  // usually comes with motion blur, which often lasts a few frames. Monocular: tried at each
  // of these frames, then at every 4th until the initialization succeeds.
  int relocalize_max_frames = 5;
  // Monocular: when the map cannot give a pose any more (a long rotation leaves too few
  // triangulated points, and the two-view initialization needs translation), the camera keeps
  // being tracked by its rotation alone, from the 2D-2D matches to the last posed frame; the
  // position is held. The segment continues, and the next initialization is placed at the
  // rotation-tracked pose (docs/design/14_rotation_only.md).
  bool rotation_only = true;
  int rotation_min_inliers = 20;
  double rotation_min_inlier_ratio = 0.4;
  double rotation_threshold_px = 3.0;
  // Frames without a rotation fit after which the rotation tracking ends (a new segment).
  int rotation_max_failed_frames = 10;
  // The reference of the rotation fit moves to the current frame when fewer than this
  // fraction of the reference's tracks are still matched.
  double rotation_reference_ratio = 0.85;
  // Monocular: the landmarks of the previous segment are kept when a new one starts. The first
  // keyframes of the new segment are localized among them (descriptor matches + PnP, as after a
  // loss); from two or more such keyframes with some baseline the new segment's frame in the old
  // map follows (rotation, scale and position), and the segment is moved there, so that the old
  // landmarks anchor it from then on (docs/design/15_segment_alignment.md). This replaces the
  // guess that chaining makes.
  bool align_segments = true;
  // Tracks that go on through a loss (the front end keeps them) tie the new initialization to the
  // map that was lost: the points of the old map that are still tracked when the new map starts
  // give the similarity transform between the two directly, scale included. Needs at least
  // align_tracks_min of them (agreeing within align_tracks_threshold_ratio of their spread).
  bool align_by_tracks = true;
  int align_tracks_min = 12;
  double align_tracks_threshold_ratio = 0.08;
  int align_min_matches = 20;
  int align_min_inliers = 20;
  int align_max_hamming = 60;
  // RGB-D: maps are joined at the place that explains the most old landmarks in the last keyframes, if that is more
  // than this many times what any other place explains; else a later keyframe has to tell (0: no check).
  double align_min_support_ratio = 1.1;
  double align_pnp_threshold_px = 3.0;
  // Two localized keyframes must be this far apart (new units), relative to the typical landmark distance.
  double align_min_baseline_ratio = 0.03;
  // Attempts every align_every keyframes, for the first align_max_keyframes keyframes of a segment.
  int align_every = 1;
  int align_max_keyframes = 60;
  // RGB-D: maps that were lost are kept (at most this many) and searched again for as long as the
  // run goes on: one of them every loop_every keyframes after the first align_max_keyframes, and at
  // every keyframe once it was recognized, until it is merged with the current one. 0: only the previous map, dropped after
  // align_max_keyframes (docs/design/16_rgbd_map_archive.md).
  int max_archived_maps = 8;
  // A landmark found in fewer than this share of the keyframes that should see it, in its first
  // keyframes, is dropped as not repeatable (0 keeps them all).
  double reuse_cull_found_ratio = 0.25;
  int reuse_max_points = 20000;
  int reuse_new_landmarks = 400;     // per keyframe, from its unmatched keypoints
  // 500 rather than ORB's usual 1000: half the background work, so that tracking keeps its
  // latency (docs/validation/2026-10-28_orb_map_phase2.md §5).
  OrbConfig orb = OrbConfig{500};
  double reuse_radius_px = 15.0;     // search radius around the projection, at pyramid level 0
  int reuse_max_hamming = 50;
  double reuse_max_error_px = 8.0;   // geometric check: projection to keypoint (allows drift)
  // RGB-D SE(3) loop closure + pose graph optimization (runs on the background landmark worker).
  bool loop_closure = true;
  int loop_every = 3;
  int loop_min_gap = 40;
  int loop_min_inliers = 15;
  // A loop that would need more drift than the keyframes in between can have is rejected: squared
  // Mahalanobis distance, 99.9 % of 6 degrees of freedom. 0 disables the check.
  double loop_max_drift_chi2 = 22.5;
  // Smaller corrections are not applied: detections only have to agree within 10 cm, so below that
  // a closure moves the map by its own noise (docs/validation/2026-12-24_rgbd_map_archive.md).
  double loop_min_shift_m = 0.10;
  // Search all old landmarks for the place, however far the drift has put them, and let several recent
  // keyframes confirm one common correction (odometry/place_loop.hpp). False: only the landmarks within
  // 6 m, and two detections have to agree within 10 cm.
  bool loop_by_place = true;
  // Several cameras: all of them make and find landmarks, look for loops and relocalize (not just the first).
  bool rig_landmarks = true;
  int loop_place_keyframes = 10;  // a place: landmarks created up to this many keyframes before or after
  // With loop_by_place: error of the position a loop measures, per meter of distance to the landmarks. It
  // sets the weight of the loop in the pose graph and the smallest correction. On the TUM hall the median
  // error is 0.2 m from about 5 m away. 0: every loop counts as exact to 5 mm.
  double loop_noise_ratio = 0.04;
  // A loop has to explain more than this many times the old landmarks that the poses explain as they are:
  // repeated patterns fit in several places (0: no check).
  double loop_min_support_ratio = 1.0;
  // With an IMU (docs/design/18_rgbd_imu.md): the front end expects the rotation the gyroscope measured, not
  // the last one again.
  bool imu_predict = true;
  // RGB-D: when the images give no pose, go on with the IMU's for up to this long (s); the map goes on where
  // enough features have depth again. Counted from the last pose that agreed with the IMU, so the images may be
  // gone for a little less. 0: the track is lost at once.
  double imu_bridge_s = 3.5;
  // With wheel odometry (docs/design/20_wheel_odometry.md): the front end expects the turn that the wheels
  // measured, unless a gyroscope measured it.
  bool wheel_predict = true;
  // RGB-D: when the images give no pose, go on with the motion of the wheels for up to this many meters, if the
  // wheels agreed with the images before. With an IMU the turn is the IMU's, and this comes before imu_bridge_s. 0: off.
  double wheel_bridge_m = 15.0;
  // RGB-D: finishOptimization() runs one bundle adjustment over every keyframe of the current map.
  // It changes the refined trajectory only. The observations of all keyframes are kept for it.
  bool global_ba = true;
  // RGB-D: the same in the background, a few keyframes after a loop was closed or a map was joined; the
  // result moves the map that is in use, and with it the poses from then on. One that has not finished
  // when the run ends is dropped: keep global_ba on for the refined trajectory.
  bool global_ba_online = true;
  int global_ba_iterations = 5;
  // Above this many stored observations, keyframes evenly spread over the run lose theirs.
  int global_ba_max_observations = 1500000;
  // The solver stops after this time and keeps what it has.
  double global_ba_max_seconds = 60.0;
};

// The defaults for monocular odometry: more ORB landmarks, and fewer of them dropped for being
// hard to find again, so that more of the old map is there to hold the scale when the camera comes
// back (docs/validation/2026-11-02_landmark_cull.md). RGB-D has depth for the scale and keeps the
// plain defaults.
OdometryConfig monocularOdometryConfig();

// The defaults for RGB-D odometry with this many cameras (all the same so far). Without an IMU or wheels ba.fast_solver,
// fixed_older_keyframes and local_map_matching are on (docs/validation/2026-12-29_fixed_keyframes.md, one camera, and
// 2026-12-31_rig_backend_and_flow.md, several). With them they have not been measured.
OdometryConfig rgbdOdometryConfig(size_t cameras = 1, bool imu_or_wheels = false);

// Reads the keys present in a YAML file over `defaults`; unknown keys are an error.
OdometryConfig loadOdometryConfig(const std::string& path, const OdometryConfig& defaults = OdometryConfig{});

enum class OdometryState { Initializing, Probation, Tracking };
const char* toString(OdometryState state);

enum class OdometryEvent {
  None,
  Initialized,
  InitializationRejected,  // the map failed its probation
  TrackingLost,
  Reanchored,  // RGB-D: the map was rebuilt from this frame's depths; monocular: kept on few
               // points (mono_rescue_min_inliers); same segment either way
  Relocalized,  // after a loss, found again among the landmarks; same segment
};
const char* toString(OdometryEvent event);

// A new track matched to an inactive map point at a keyframe (map reuse).
struct ReuseMatch {
  int64_t timestamp_ns = 0;          // the keyframe it was found in
  int64_t keyframe_gap = 0;          // keyframes since the point was last observed
  int64_t last_timestamp_ns = 0;     // that keyframe's time
  Eigen::Vector3d in_last_camera;    // the point in that keyframe's camera
  Eigen::Vector2d observed;          // normalized coordinates of the new track
  double depth_m = 0.0;              // sensor depth of the new track (0 = none)
  double error_px = 0.0;             // projection with the current pose to the track (drift)
  int hamming = 0;                   // descriptor distance
  int octave = 0;                    // pyramid level of the keypoint
  int depth_check = -1;              // -1 no depth, 0 disagrees, 1 agrees
  bool accepted = false;             // descriptor, error_px and depth passed
  // Not a match: a tracked point against its host keyframe, a known correspondence that
  // calibrates offline checks of the matches (e.g. against ground truth).
  bool control = false;
};

struct OdometryResult {
  int64_t timestamp_ns = 0;
  OdometryState state = OdometryState::Initializing;
  OdometryEvent event = OdometryEvent::None;
  bool has_pose = false;
  Pose cam_from_world;
  // The same camera without the corrections of the map (loops, global optimization, joined maps, the way back
  // from a stretch on the IMU): only the motion from image to image, for a controller. It never jumps but
  // drifts without bound. Where the motion is unknown, in a new segment after a loss, it goes on from the
  // last pose and `continuous` is false.
  Pose cam_from_odom;
  bool continuous = false;
  int64_t map = 0;  // the first keyframe of the map that cam_from_world is in: another map, another origin
  int segment = 0;  // increments after every reset; poses of different segments are unrelated
  int pnp_correspondences = 0;
  int pnp_inliers = 0;
  // RGB-D: fraction of the PnP inliers with a depth whose depth agrees with the pose
  // (computed only when the inlier tests fail while tracking; -1 otherwise).
  double depth_agreement = -1.0;
  // With local_map_matching:
  int local_matches = 0, local_inliers = 0;  // landmarks of the local map found in this frame; those the pose explains
  int local_merged = 0;                      // of these, joined with the track that shows them now
  bool local_predicted = false;              // searched for around the predicted pose: the tracks gave none
  bool local_saved = false;                  // the tracks alone would have been a loss
  double ms_local = 0.0;
  bool keyframe_inserted = false;
  int new_points = 0;
  int map_points = 0;
  bool ba_ran = false;     // a window optimization finished and was merged this frame
  BaStats ba;
  int provisional_points = 0;  // created this frame
  int upgraded_points = 0;     // provisional points that got a proper triangulation
  bool chained = false;        // this initialization continues the previous segment's frame
  // The pose comes from the rotation alone (position held at the last mapped pose); no map
  // behind it. pnp_inliers / pnp_correspondences are the rotation fit's.
  bool rotation_only = false;
  bool wheels_only = false;  // the same with the motion of the wheels (wheel_bridge_m)
  // The pose comes from the IMU: the images gave none (imu_bridge_s).
  bool inertial_only = false;
  // The new segment was moved onto the previous map this frame (segment alignment).
  bool aligned = false;
  double align_scale = 1.0;  // old map units per unit of the new segment
  int align_inliers = 0, align_matches = 0;
  // RGB-D: a loop was closed this frame via SE(3) pose graph optimization.
  bool loop_closed = false;
  int loop_inliers = 0;
  int loop_keyframes = 0;
  double loop_shift_m = 0.0;
  // A detected loop that was not applied, because it contradicts the keyframes in between or an
  // earlier loop.
  bool loop_rejected = false;
  double loop_drift_chi2 = 0.0;  // of the closed or rejected loop
  // A background global bundle adjustment ended this frame: taken into the map, or why it was not.
  bool global_ba_applied = false;
  std::string global_ba_discarded;
  double global_ba_shift_m = 0.0;  // how far it moved the newest keyframe
  std::vector<int64_t> inlier_ids;   // landmarks used by this frame's pose
  std::vector<int64_t> outlier_ids;  // landmarks rejected (and removed) this frame
  InitializerStatus init;            // valid while initializing
  // When initialization succeeds, the reference frame gets a pose too.
  bool reference_pose_emitted = false;
  int64_t reference_frame_keyframe = -1;  // the keyframe that the reference frame became
  int64_t reference_timestamp_ns = 0;
  Pose reference_cam_from_world;
  // With a pose: the pose relative to the newest keyframe, which keeps being refined after
  // this frame (MonocularOdometry::refinedPose). Without a keyframe (rotation-only tracking):
  // reference_keyframe is -1 and cam_from_reference is the absolute pose.
  int64_t reference_keyframe = -1;
  Pose cam_from_reference;
  double ms = 0.0;
  // Breakdown of ms (the rest is bookkeeping).
  double ms_merge = 0.0;     // merging a finished background optimization
  double ms_pnp = 0.0;       // correspondences + PnP + inlier classification
  double ms_keyframe = 0.0;  // keyframe insertion: new points, BA job snapshot (or sync BA)
  // Map reuse at this keyframe (reuse_mode on).
  bool reuse_ran = false;
  int reuse_inactive = 0;    // inactive map size before the search
  int reuse_visible = 0;     // inactive points projecting into the keyframe
  int reuse_new_tracks = 0;  // ORB keypoints not on a tracked map point (the candidates)
  std::vector<ReuseMatch> reuse_matches;
  double ms_reuse = 0.0;     // ORB detection + search (part of ms_keyframe)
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
  // Several synchronized RGB-D cameras (docs/design/17_multi_rgbd.md). Camera 0 is the one all poses, the ORB
  // landmarks, loops and relocalization belong to; features carry their camera in the track id (rigTrackId).
  // Call after enableDepth and before the first frame.
  // `imaging` (one per camera): lets the others make and find landmarks too, in TrackedFrame::other_cameras.
  void setRig(const RigGeometry& rig, const std::vector<RigImaging>& imaging = {});
  bool rgbd() const { return rgbd_; }
  // The camera of the tracked images: map reuse turns keyframe ORB keypoints into normalized
  // coordinates with it.
  void setCamera(CameraModelPtr camera) { camera_ = std::move(camera); }
  // Whether local_map_matching applies here (after enableDepth and setRig): the tracker then has to keep its keypoints.
  bool usesLocalMap() const;

  OdometryState state() const { return state_; }
  // Angular velocity from the last two posed frames, for the front end's next frame
  // (docs/design/09_fast_rotation.md). Invalid until two consecutive frames had a pose.
  MotionPrior motionPrior() const { return motion_prior_; }
  // The same for the way to a frame at `timestamp_ns`, from the gyroscope if there is one and it has got there.
  MotionPrior motionPrior(int64_t timestamp_ns) const;
  // Uses an IMU (docs/design/18_rgbd_imu.md); call before the first frame. T_cam_imu is that of camera 0.
  void setImu(const ImuCalibration& imu);
  // The samples up to just after the next frame, before it is processed.
  void addImu(const ImuSample& sample);
  // Uses the odometry of the wheels; call before the first frame. Poses of camera 0 in its frame, up to the next image.
  void useWheels() { wheels_.emplace(); }
  void addWheels(int64_t timestamp_ns, const Pose& cam_from_odom) {
    if (wheels_) wheels_->add(timestamp_ns, cam_from_odom);
  }
  const InertialState* inertialState() const { return inertial_ ? &*inertial_ : nullptr; }
  const std::unordered_map<int64_t, MapPoint>& map() const { return map_; }
  const std::deque<Keyframe>& keyframes() const { return keyframes_; }
  const std::unordered_map<int64_t, InactivePoint>& inactiveMap() const { return inactive_; }
  // Map reuse totals since construction.
  struct ReuseCounts {
    int created = 0;  // landmarks
    int culled = 0;   // ... removed for being found in less than a quarter of the keyframes that saw them
    int skipped = 0;  // keyframes without a landmark update (the previous one was still running)
    int anchored = 0;  // landmark observations handed to window keyframes (anchor mode)
  };
  ReuseCounts reuseCounts() const {
    ReuseCounts counts = reuse_counts_;
    counts.skipped = landmark_updates_skipped_;
    counts.anchored = landmarks_anchored_;
    return counts;
  }

  // Trajectory after the fact (docs/validation/2026-10-28_refined_output.md): a frame's pose
  // recomposed from its pose relative to its reference keyframe (OdometryResult::
  // reference_keyframe, cam_from_reference) and that keyframe's latest pose, i.e. the pose
  // it had when it left the window, after every optimization it took part in. Call
  // finishOptimization() first so that a running optimization is merged.
  // With global_ba it also runs the global bundle adjustment, once for the keyframes there are. Only
  // refinedPose() uses the result, until the next keyframe: tracking and the map stay as they are.
  void finishOptimization();
  const GlobalBaStats& globalBaStats() const { return global_ba_stats_; }
  // A background global bundle adjustment has started and was not collected yet.
  bool globalBaRunning() const { return global_ba_job_.valid(); }
  // By keyframe: the observations kept for the global bundle adjustment (empty without global_ba).
  const std::map<int64_t, std::vector<KeyframeObservation>>& storedObservations() const { return stored_observations_; }
  bool keyframePose(int64_t index, Pose* cam_from_world) const;
  bool refinedPose(int64_t reference_keyframe, const Pose& cam_from_reference, Pose* cam_from_world) const;
  // Does the keyframe belong to the current map (including the maps merged with it)? Poses of
  // keyframes in other maps are in frames of their own.
  bool inCurrentMap(int64_t keyframe) const;

 private:
  // A window optimization job: copies of the window, run on the worker thread.
  struct BaJob {
    std::deque<Keyframe> keyframes;
    std::unordered_map<int64_t, MapPoint> map;
    std::unordered_set<int64_t> fixed;            // gauge for optimize()
    std::unordered_set<int64_t> fixed_keyframes;  // initialization keyframes, for marginalization
    int max_keyframes = 0;
    bool marginalize = true;
    bool keep_observations = false;
    std::unordered_map<int64_t, LandmarkAnchor> anchors;
    bool use_outer = false;  // fixed_older_keyframes
    OuterKeyframes outer;
  };
  struct BaJobResult {
    std::deque<Keyframe> keyframes;
    std::unordered_map<int64_t, MapPoint> map;
    std::vector<int64_t> removed_keyframes;  // marginalized or dropped, oldest first
    std::vector<Pose> removed_poses;          // their optimized poses
    std::vector<OuterView> outer_rejected;    // observations of older keyframes that no longer fit
    std::vector<Keyframe> removed_cleaned;    // with global_ba: the same without rejected observations
    BaStats stats;
  };
  static BaJobResult runBaJob(WindowOptimizer& optimizer, BaJob job);

  void startFromInitialization(const TrackedFrame& frame, const InitializationResult& init, OdometryResult* result);
  void startFromDepth(const TrackedFrame& frame, OdometryResult* result);
  // A landmark matched to an image point (normalized coordinates).
  using LandmarkMatch = std::pair<Eigen::Vector2d, Eigen::Vector3d>;
  // The camera among the landmarks (after a loss); false when it cannot be found reliably.
  // `found` (optional) receives the PnP inliers. `expected`: from the wheels or the IMU, weighs in.
  bool relocalize(const TrackedFrame& frame, Pose* cam_from_world, int* inliers, int* matches,
                  OdometryResult* result, std::vector<LandmarkMatch>* found = nullptr,
                  const ExpectedPose* expected = nullptr);
  // Replaces the window and map with one keyframe at `pose` whose points come from the
  // frame's depths; tracks in `exclude` are left out of both.
  void seedFromDepth(const TrackedFrame& frame, const Pose& pose, const std::unordered_set<int64_t>& exclude = {});
  // Monocular: the same after relocalization. A track on a found landmark takes its position;
  // the others get a provisional point at the landmarks' median depth.
  void seedFromLandmarks(const TrackedFrame& frame, const Pose& pose, const std::vector<LandmarkMatch>& found);
  // Places the newly initialized keyframes and map in the previous segment's frame, with the
  // reference camera at `reference` (the last good pose, or the rotation-tracked pose of the
  // reference frame). Without `ignore_gap`, only if that pose is recent enough (max_chain_gap_s).
  void chain(double scale, const Pose& reference, bool ignore_gap, OdometryResult* result);
  void restart(bool keep_continuity);

  // --- Rotation-only tracking (docs/design/14_rotation_only.md).
  struct PosedFrame {
    bool valid = false;
    int64_t timestamp_ns = 0;
    Pose cam_from_world;
    std::unordered_map<int64_t, Eigen::Vector2d> observations;  // track id -> normalized coordinates
  };
  // The rotation of `frame` from the matches to `reference`; the pose holds the camera center.
  // False if too few matches agree on a rotation.
  bool fitRotation(const PosedFrame& reference, const TrackedFrame& frame, Pose* cam_from_world, int* inliers,
                   int* matches) const;
  // Records the pose of a frame as the reference for a rotation fit.
  static PosedFrame posedFrame(const TrackedFrame& frame, const Pose& cam_from_world);
  // While rotation tracking: this frame's pose from the rotation, if there is one.
  void trackRotation(const TrackedFrame& frame, OdometryResult* result);
  // The frame that became the initializer's reference gets the rotation-tracked pose it has.
  void noteInitializerReference(const OdometryResult& result);
  bool rotation_active_ = false;
  PosedFrame last_posed_;      // the newest frame that had a pose
  PosedFrame rotation_ref_;    // the reference of the rotation fit (its pose is rotation-tracked or mapped)
  Eigen::Vector3d rotation_center_ = Eigen::Vector3d::Zero();  // held camera center (world)
  int rotation_failed_frames_ = 0;
  bool init_reference_posed_ = false;  // the initializer's reference frame has init_reference_pose_
  Pose init_reference_pose_;
  void dropMap();
  // Starts a window optimization if keyframes were added since the last one.
  void maybeStartBa(OdometryResult* result);
  // Merges a finished optimization; returns true if one was merged.
  bool pollBa(BaStats* stats, bool wait);
  void mergeBa(BaJobResult result);
  // Drops the points an optimization moved out of any plausible range (max_point_distance_ratio).
  void dropDivergedPoints(const BaJobResult& result);
  bool shouldInsertKeyframe(const TrackedFrame& frame, const Pose& pose, int tracked) const;
  bool mapRunningLow(int tracked, size_t features) const;
  void insertKeyframe(const TrackedFrame& frame, const Pose& pose, OdometryResult* result);
  // Removes points that no longer serve tracking or the window optimization.
  void pruneMap(const std::unordered_set<int64_t>& alive);
  // New points, upgrades of provisional points, and provisional points when the map runs low.
  void triangulateNewPoints(const Keyframe& current, OdometryResult* result);

  // RGB-D: does a predicted depth match the sensor's, within noise and a few cm of pose error?
  bool depthAgrees(double predicted, double measured, int camera = 0) const;
  // Pose of the camera that tracks `track_id`, for a pose of the reference camera.
  Pose trackingCamera(int64_t track_id, const Pose& ref_from_world) const {
    return rig_.camFromWorld(cameraOfTrack(track_id), ref_from_world);
  }

  // --- Map reuse (docs/design/11_local_map_reuse.md).
  bool reuseEnabled() const { return camera_ && config_.reuse_mode != "off"; }
  // ORB keypoints of a keyframe image, with normalized coordinates and sensor depth.
  struct KeyframeOrb {
    std::vector<OrbKeypoint> keypoints;
    std::vector<Eigen::Vector2d> normalized;
    std::vector<bool> valid;     // the camera model could unproject it
    std::vector<double> depth;   // m, 0 = none
    std::vector<uint8_t> camera;  // of the rig
    void append(const KeyframeOrb& other);
  };
  KeyframeOrb detectKeyframeOrb(const CameraImages& images, int camera = 0) const;
  bool othersMakeLandmarks() const {
    return config_.rig_landmarks && !rig_.single() && rig_imaging_.size() == rig_.cameras.size();
  }
  // Standard deviation of a depth z of that camera (m).
  double depthSigma(double z, int camera) const {
    const bool own = camera != 0;
    const double a = own ? rig_.cameras[static_cast<size_t>(camera)].depth_noise_a : config_.ba.depth_noise_a;
    const double b = own ? rig_.cameras[static_cast<size_t>(camera)].depth_noise_b : config_.ba.depth_noise_b;
    return a + b * z * z;
  }
  double focalOf(int camera) const {
    return camera == 0 ? focal_px_ : rig_.cameras[static_cast<size_t>(camera)].focal_px;
  }
  // Pose of the reference camera from landmarks matched to image points (normalized) of the rig's cameras.
  bool poseAmongLandmarks(const std::vector<cv::Point3d>& object, const std::vector<cv::Point2d>& image,
                          const std::vector<int>& cameras, double threshold_px, bool refine, size_t min_inliers,
                          Pose* cam_from_world, std::vector<int>* inliers) const;
  // What a landmark update needs from a keyframe; it runs on a worker thread.
  struct LandmarkJob {
    int epoch = 0;
    int camera = 0;
    CameraImages images;
    Pose cam_from_world;
    int64_t keyframe = 0;
    int64_t timestamp_ns = 0;
    Eigen::Vector2d lo{1e9, 1e9}, hi{-1e9, -1e9};  // extent of the keyframe's features (normalized)
    // Without depth images: the keyframe's tracked map points (normalized observation, depth),
    // which give new landmarks their depth.
    std::vector<std::pair<Eigen::Vector2d, double>> tracked;
    bool look_for_place = false;  // collect what a loop search by place needs
    std::vector<LandmarkJob> others;  // the same keyframe in other cameras of the rig
  };
  // A landmark from outside the window found in a keyframe (anchor mode).
  struct FoundLandmark {
    int64_t keyframe = 0;
    int64_t id = 0;
    LandmarkAnchor anchor;
    Eigen::Vector2d observed;
    double depth = 0.0;  // 0 = none
    int camera = 0;
  };
  // The new segment's frame in the previous map's: X_old = scale * R * X_new + t.
  struct Alignment {
    bool found = false;
    double scale = 1.0;
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t = Eigen::Vector3d::Zero();
    int matches = 0, inliers = 0;
    std::vector<int64_t> new_ids;  // the new landmarks that agree: the old ones replace them
    int map = -1;  // index in archive_ of the map found; -1: previous_landmarks_
    // The match behind it: the current keyframe among the landmarks of an old one.
    int64_t target_keyframe = -1, current_keyframe = -1;
    Pose cam_from_old;
    std::vector<KeyframeObservation> observations;  // with global_ba: the old landmarks behind it
  };
  struct LoopDetection {
    bool found = false;
    double rot_weight = 200.0, trans_weight = 200.0;  // inverse standard deviations (rad^-1, m^-1)
    int64_t current_keyframe = -1;
    int64_t target_keyframe = -1;
    Pose cam_from_old;
    int inliers = 0;
    double shift_m = 0.0;
    std::vector<KeyframeObservation> observations;  // with global_ba: the old landmarks behind it
  };
  // A loop search by place compares with every old landmark, which takes longer than a landmark update
  // may: it works on copies, in a job of its own.
  struct PlaceSearch {
    int epoch = 0, map_version = 0;
    LoopView current;
    std::deque<LoopView> recent;
    std::vector<LoopLandmark> landmarks;  // their descriptors are in `descriptors`
    std::vector<Descriptor> descriptors;
    PlaceLoop loop;  // the outcome
  };
  // --- Older keyframes and the local map (local_map.cpp; docs/design/22_fixed_keyframes.md).
  // A point as it was last seen, to find it again.
  struct LocalLandmark {
    Eigen::Vector3d position = Eigen::Vector3d::Zero(), normal = Eigen::Vector3d::Zero();  // world; towards the point
    Descriptor descriptor{};
    int octave = 0;
    double distance = 0.0;  // from the camera
    int64_t last_keyframe = 0;
    int64_t id = 0;
    // Points whose track has ended: relative to a keyframe, so that they follow it when the map is moved, with what
    // the keyframes outside the window saw of them.
    int64_t reference = -1;
    Eigen::Vector3d in_reference = Eigen::Vector3d::Zero(), normal_in_reference = Eigen::Vector3d::Zero();
    std::shared_ptr<std::vector<OuterView>> views;
  };
  struct LocalMatch {
    int camera = 0, keypoint = 0;  // of that camera
    Eigen::Vector3d position;
    Eigen::Vector2d observed;
    int64_t id = 0;
  };
  // The frame's correspondences between tracks and the map, as process() collects them.
  struct TrackedPoints {
    const std::vector<int64_t>& ids;
    const std::vector<cv::Point3d>& object;
    const std::vector<cv::Point2d>& image;
    const std::vector<bool>& provisional;
    double threshold;  // inliers, in normalized coordinates of the first camera
  };
  bool holdsOlderKeyframes() const;
  void recordViews(const Keyframe& kf);  // into views_, before the keyframe leaves
  void refreshLocalMap(const std::vector<int64_t>& tracked);
  // Landmarks of the local map among the frame's keypoints, near where `pose` puts them; each in the camera whose
  // tracks showed it. `used`: keypoints that are taken, by camera.
  std::vector<LocalMatch> matchLocalMap(const TrackedFrame& frame, const Pose& pose, double radius_px,
                                        const std::vector<std::vector<bool>>& used) const;
  std::vector<LocalMatch> matchLocalMapIn(int camera, const TrackedFrame& frame, const Pose& cam_from_world,
                                          double radius_px, const std::vector<bool>& used) const;
  int cameraCount() const { return rig_.single() ? 1 : static_cast<int>(rig_.cameras.size()); }
  static const std::vector<OrbKeypoint>& keypointsOf(const TrackedFrame& frame, int camera);
  bool hasKeypoints(const TrackedFrame& frame) const;
  // The pose from the tracks and the local map together; the landmarks it explains go to `found`. True if these alone
  // show that the camera is not lost.
  bool refineWithLocalMap(const TrackedFrame& frame, const TrackedPoints& tracks, bool* ok, cv::Mat* rvec, cv::Mat* tvec,
                          std::vector<int>* inliers, std::vector<LocalMatch>* found, OdometryResult* result) const;
  // Joins the landmarks found with their new tracks and notes how the points in use look now.
  void updateLocalMap(const TrackedFrame& frame, const Pose& pose, const std::vector<LocalMatch>& found,
                      OdometryResult* result);
  // `track` shows the point that had the id `old`: one point from now on, under the id of the track.
  bool mergePoint(int64_t old, int64_t track, const Pose& pose, OdometryResult* result);
  static void rename(Keyframe* kf, int64_t from, int64_t to);
  void retirePoint(int64_t id, const MapPoint& point, int64_t reference);  // into retired_
  void retireWindow();  // before the window is dropped and seeded again in the same world
  void resumePoints(const std::unordered_set<int64_t>& ids);  // after that: these go on as they were
  void limitRetired();
  std::vector<LocalLandmark> local_map_;  // to be searched for in the current frame
  // How the points in use looked last, and the points whose track has ended (map_ no longer has them).
  std::unordered_map<int64_t, LocalLandmark> looks_, retired_;
  int local_epoch_ = -1, local_version_ = -1;  // of the map retired_ belongs to
  std::vector<int64_t> near_;  // of retired_, what the newest keyframe may see
  int64_t near_keyframe_ = -1;
  std::unordered_map<int64_t, std::vector<OuterView>> views_;  // of the points in map_, from keyframes outside the window
  std::vector<std::pair<int64_t, int64_t>> renamed_during_ba_;  // old point, the track that shows it now
  Pose last_motion_;  // camera to camera, between the last two frames
  int64_t last_motion_ns_ = -1;  // of the later one; -1: none

  struct LandmarkResult {
    std::unique_ptr<PlaceSearch> place_search;  // to be started
    int epoch = 0;
    int64_t keyframe = 0;
    // With global_ba: every landmark matched or created in the keyframe.
    std::vector<KeyframeObservation> observations;
    Alignment alignment;
    LoopDetection loop;
    int inactive = 0, visible = 0, candidates = 0;
    std::vector<ReuseMatch> matches;
    std::vector<FoundLandmark> found;
    double ms = 0.0;
  };
  // At a keyframe: start the landmark update (synchronously with synchronous_ba) and add
  // the control correspondences to `result`.
  void updateLandmarks(const TrackedFrame& frame, const Keyframe& kf, OdometryResult* result);
  // In the image of one camera (job.camera): search the landmarks among its ORB keypoints and add
  // landmarks for the keypoints that matched none. Returns the keypoints.
  KeyframeOrb updateLandmarksOf(const LandmarkJob& job, LandmarkResult* out);
  // That for the keyframe's cameras, then cull the landmarks that are rarely found and look for old places.
  LandmarkResult runLandmarkJob(const LandmarkJob& job);
  // Monocular: new landmarks from the keypoints matched (descriptor, epipolar line) to the
  // previous keyframe's free keypoints and triangulated with enough parallax.
  void triangulateKeypoints(const LandmarkJob& job, const KeyframeOrb& orb, std::vector<bool>* taken,
                            const std::function<void(size_t, const Eigen::Vector3d&, double)>& add,
                            const int* created);
  // Collects a finished update into `result` (may be null); returns true if one was collected.
  bool pollLandmarks(OdometryResult* result, bool wait);
  // Reports a finished update; in anchor mode also hands its found landmarks to their
  // keyframes (if still in the window) and to anchors_.
  void reportLandmarks(LandmarkResult done, OdometryResult* result);
  // --- Segment alignment (docs/design/15_segment_alignment.md). Worker-owned like inactive_.
  // Localizes this keyframe among previous_landmarks_ and, with the keyframes localized before,
  // solves for the new segment's frame in the old map; `found` is false until it is well supported.
  struct LocalizedKeyframe {
    Pose cam_from_old;
    Pose cam_from_new;
    int64_t keyframe = 0;
  };
  Alignment alignWithPrevious(const LandmarkJob& job, const KeyframeOrb& orb,
                              const std::unordered_map<int64_t, InactivePoint>& old_landmarks,
                              cv::Mat* old_descriptors, std::vector<int64_t>* old_ids,
                              std::vector<LocalizedKeyframe>* localized);
  // From the tracks that go on through a loss; false if too few of the lost map's points are in the new map.
  bool alignByTracks(Alignment* alignment, int* pairs) const;
  // Moves the new map (its keyframes and points) by a similarity transform: X_old = s R X_new + t.
  void moveNewMap(const Alignment& alignment);
  std::unordered_map<int64_t, Eigen::Vector3d> lost_points_;  // triangulated points of the map that was lost
  std::vector<LocalizedKeyframe> localized_;
  cv::Mat previous_descriptors_;  // one row per previous landmark, in previous_ids_ order
  std::vector<int64_t> previous_ids_;
  // Moves the new segment (keyframes, map, landmarks) onto the previous map and gives the
  // old landmarks back to the search. Main thread, no job running.
  void applyAlignment(const Alignment& alignment, OdometryResult* result);
  std::unordered_map<int64_t, InactivePoint> previous_landmarks_;
  // --- Map archive (RGB-D, docs/design/16_rgbd_map_archive.md). Worker-owned like inactive_.
  struct KeyframeRange {
    int64_t first = 0, last = 0;  // inclusive
  };
  // A map that was lost and has not been recognized since, in its own frame.
  struct ArchivedMap {
    std::unordered_map<int64_t, InactivePoint> landmarks;
    std::vector<KeyframeRange> ranges;  // its keyframes, oldest first
    cv::Mat descriptors;                // one row per landmark, in `ids` order
    std::vector<int64_t> ids;
    std::vector<LocalizedKeyframe> localized;
  };
  bool archiveEnabled() const {
    return rgbd_ && reuseEnabled() && config_.align_segments && config_.max_archived_maps > 0;
  }
  // Moves the landmarks of the map that was lost into the archive. No job running.
  void archiveMap();
  // Joins an archived map with the current one, in the frame of the older of the two.
  void mergeArchivedMap(const Alignment& alignment, OdometryResult* result);
  std::vector<ArchivedMap> archive_;
  int64_t archive_turn_ = 0;  // whose turn it is to be compared
  std::vector<KeyframeRange> map_ranges_{{0, std::numeric_limits<int64_t>::max()}};  // the current map's keyframes
  // --- RGB-D SE(3) loop closure (worker-owned detection, main-thread pose graph correction).
  struct LoopCandidate {
    int64_t keyframe = -1;
    int64_t target_keyframe = -1;
    Pose cam_from_old;
    Eigen::Matrix3d R_corr = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t_corr = Eigen::Vector3d::Zero();
    int inliers = 0;
    double shift_m = 0.0;
  };
  LoopDetection detectLoop(const LandmarkJob& job, const KeyframeOrb& orb);
  std::unique_ptr<PlaceSearch> collectPlaceSearch(const LandmarkJob& job, const KeyframeOrb& orb) const;
  void searchPlace(PlaceSearch* search) const;
  void applyPlaceSearch(const PlaceSearch& search, OdometryResult* result);
  // Collects a finished search. The map only moves while no landmark update runs; with `wait`, waits
  // for the search (the caller has collected the update).
  void pollPlaceSearch(OdometryResult* result, bool wait);
  static LoopView loopView(int64_t keyframe, const Pose& cam_from_world, const KeyframeOrb& orb);
  // The keyframe is one of those that can confirm the next loop.
  PlaceLoopConfig placeConfig() const;
  void rememberLoopView(const LandmarkJob& job, const KeyframeOrb& orb);
  // The poses of all keyframes of the current map, merged maps included.
  std::map<int64_t, Pose> mapPoses() const;
  // Moves the current map with its keyframes: each landmark with the keyframe that created it, the last
  // pose with the newest one. No job running. With `rigid_from`, the keyframes from there on (the window
  // among them) move as one piece: so do all points in use, and what the window knows stays valid.
  void moveMap(const std::map<int64_t, Pose>& from, const std::map<int64_t, Pose>& to, int64_t rigid_from);
  // False if the loop was rejected; nothing has changed then.
  bool applyLoopClosure(const LoopDetection& loop, OdometryResult* result);
  std::vector<LoopCandidate> loop_candidates_;
  // For loop_by_place: the last keyframes (owned by the landmark update while it runs), the running
  // search, how often the map has moved (older searches are stale), and until when to look at every keyframe.
  std::deque<LoopView> loop_views_;
  std::future<std::unique_ptr<PlaceSearch>> place_job_;
  int map_version_ = 0;
  int64_t place_follow_until_ = -1;
  std::vector<PoseGraphEdge> loop_edges_;
  int64_t loop_cooldown_until_ = 0;
  int align_keyframes_ = 0;  // keyframes of the new segment so far
  int landmark_epoch_ = 0;   // changes with every dropped map: older results are stale
  int64_t segment_first_keyframe_ = 0;
  // Landmarks referenced by window keyframes, for the window optimization (this thread).
  std::unordered_map<int64_t, LandmarkAnchor> anchors_;
  // Matches landmarks to the keyframe's ORB keypoints by projection and descriptor; an
  // accepted landmark is refreshed (reported only, not used for the pose yet).
  // matched[k]: keypoint k was taken; projected: where the visible landmarks fall.
  void searchInactive(const LandmarkJob& job, const KeyframeOrb& orb, std::vector<bool>* matched,
                      std::vector<Eigen::Vector2d>* projected, LandmarkResult* out);
  // Known-correct correspondences (tracked points against their host keyframe) that
  // calibrate offline checks of the matches.
  void addControls(const Keyframe& kf, OdometryResult* result) const;
  std::future<LandmarkResult> landmark_job_;  // owns inactive_ and the landmark counts while running
  int landmark_updates_skipped_ = 0;
  int landmarks_anchored_ = 0;
  CameraModelPtr camera_;
  int64_t next_landmark_id_ = int64_t{1} << 40;  // apart from track ids
  std::unique_ptr<DepthSampler> depth_sampler_;  // RGB-D: depth at keyframe ORB keypoints
  std::unordered_map<int64_t, InactivePoint> inactive_;
  ReuseCounts reuse_counts_;
  // Monocular: the previous keyframe's keypoints and which of them are (on) a landmark; the
  // others are triangulated with the next keyframe's. Owned by the landmark worker like inactive_.
  struct PendingKeypoints {
    KeyframeOrb orb;
    std::vector<bool> taken;
    Pose cam_from_world;
    int64_t keyframe = -1;
  };
  PendingKeypoints pending_keypoints_;
  // Keeps a keyframe's pose as it leaves the window (or the map is dropped).
  void retireKeyframe(const Keyframe& kf);
  std::unordered_map<int64_t, Pose> retired_keyframes_;

  // --- Global bundle adjustment (RGB-D).
  bool keepObservations() const { return (config_.global_ba || config_.global_ba_online) && rgbd_; }
  void storeObservations(int64_t keyframe, const std::vector<KeyframeObservation>& observations);
  // Copies of what it needs, so that it can run on another thread.
  struct GlobalBaJob {
    std::map<int64_t, Pose> poses;
    std::map<int64_t, std::vector<KeyframeObservation>> observations;
    GlobalBaConfig config;
    int64_t window_begin = 0;  // the oldest keyframe of the window then
  };
  GlobalBaJob globalBaJob() const;
  static GlobalBaResult solveGlobalBa(const GlobalBaJob& job, const std::atomic<bool>* cancel);
  // Background: takes a finished one into the map, starts one that is due.
  void updateGlobalBa(OdometryResult* result);
  // One is due or finished: no window optimization is started until it had its turn.
  bool globalBaWaits() const;
  void applyGlobalBa(const GlobalBaResult& done, OdometryResult* result);
  // Moves the map by the result. Returns why it could not, or nothing.
  std::string takeGlobalBa(const GlobalBaResult& done, double* shift_m);
  // The map has changed: a running one is worthless. The next one starts at `next_keyframe` (-1: none).
  void restartGlobalBa(int64_t next_keyframe);
  std::future<GlobalBaResult> global_ba_job_;
  std::atomic<bool> global_ba_cancel_{false};
  int64_t global_ba_window_begin_ = 0;  // GlobalBaJob::window_begin of the running one
  int64_t global_ba_due_ = -1;
  std::map<int64_t, std::vector<KeyframeObservation>> stored_observations_;  // this thread only
  size_t stored_count_ = 0;
  int64_t global_ba_until_ = 0;  // next_keyframe_index_ when it ran
  std::map<int64_t, Pose> global_ba_poses_;  // valid while global_ba_until_ is next_keyframe_index_
  GlobalBaStats global_ba_stats_;

  OdometryConfig config_;
  double focal_px_;
  RigGeometry rig_;
  std::vector<RigImaging> rig_imaging_;
  std::vector<std::unique_ptr<DepthSampler>> rig_samplers_;
  int64_t landmark_turn_ = 0;  // which of the other cameras is next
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
  // A loss whose new segment waits for the relocalization attempt.
  bool segment_pending_ = false;
  int relocalize_attempts_ = 0;
  // Monocular: this frame was kept on few points; its keyframe gives every track a point.
  bool rescue_keyframe_ = false;
  WindowOptimizer optimizer_;  // owned by the BA job while one is running
  // The last pose relative to its keyframe, which moves with the map, and the continuous one (cam_from_odom).
  struct LastPose {
    bool valid = false;
    int segment = 0;
    int64_t reference_keyframe = -1;
    Pose cam_from_reference, cam_from_odom;
  };
  LastPose last_pose_;
  std::optional<Pose> uncorrected_;  // this frame's pose before it was set to another one
  std::unordered_set<int64_t> fixed_keyframes_;  // the two initialization keyframes
  std::future<BaJobResult> ba_job_;
  int64_t last_optimized_keyframe_ = -1;
  // Map points removed while ba_job_ ran: its result must not bring them back (mergeBa).
  std::unordered_set<int64_t> removed_during_ba_;
  // Last pose that passed probation, for chaining the next segment to it.
  bool has_last_good_ = false;
  Pose last_good_pose_;
  int64_t last_good_timestamp_ns_ = 0;
  double last_good_depth_ = 1.0;  // median depth of its PnP inliers
  // --- IMU. A pose relative to its keyframe, so that it follows the map.
  struct RecentPose {
    int64_t timestamp_ns = 0;
    int64_t keyframe = 0;
    Pose cam_from_keyframe;
  };
  // Remembers a posed frame, and now and then fits velocity, gravity and biases to the last ones.
  void noteInertial(const OdometryResult& result);
  void noteWheels(const OdometryResult& result);
  bool carryByWheels(int64_t timestamp_ns, Pose* cam_from_world);
  // The pose from which the wheels would go on; false if there is none that is recent.
  bool wheelStart(int64_t timestamp_ns, RecentPose* start) const;
  bool wheelsContradict(int64_t timestamp_ns, const Pose& cam_from_world) const;
  void continuePose(OdometryResult* result);
  bool fitInertial(int64_t reference_keyframe);
  // The images gave no pose: takes the IMU's, and starts the map again if this frame has the depths for it.
  // `contradicted`: the frame's points of the map say otherwise, which does not make them a new map.
  bool bridge(const TrackedFrame& frame, bool contradicted, OdometryResult* result);
  std::optional<InertialState> inertial_;
  std::deque<RecentPose> recent_poses_;  // some of the last seconds
  RecentPose latest_pose_;               // the last of all
  bool bridging_ = false;
  RecentPose inertial_pose_;             // the last one that agreed with the IMU
  RecentPose bridge_from_;
  // The wheels: the last images' poses, the last one that agreed with them, and the pose that they are carrying on.
  std::optional<WheelOdometry> wheels_;
  std::deque<RecentPose> wheel_checks_;
  RecentPose wheel_pose_, carried_;
  Pose carried_wheels_;  // what the wheels were taken to have measured at carried_
  bool on_wheels_ = false, turn_by_imu_ = false;
  double carried_m_ = 0.0, wheels_missing_s_ = 0.0;
  int64_t last_frame_ns_ = 0;
  // Constant angular velocity model.
  void updateMotion(const OdometryResult& result);
  MotionPrior motion_prior_;
  bool rgbd_ = false;
  int init_min_features_ = 100;
  bool has_previous_pose_ = false;
  Eigen::Matrix3d previous_R_wc_ = Eigen::Matrix3d::Identity();
  int64_t previous_pose_timestamp_ns_ = 0;
};

}  // namespace anchora
