// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/odometry/monocular_odometry.hpp"

#include "anchora/calibration/importers.hpp"
#include "anchora/common/thread_priority.hpp"
#include "anchora/geometry/rotation.hpp"
#include "anchora/odometry/loop_evidence.hpp"
#include "anchora/odometry/rig_pnp.hpp"

#include "odometry_helpers.hpp"

#include <Eigen/Geometry>
#include <opencv2/calib3d.hpp>
#include <opencv2/features2d.hpp>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace anchora {

namespace {

double median(std::vector<double> v) {
  if (v.empty()) return 0.0;
  const auto mid = v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2);
  std::nth_element(v.begin(), mid, v.end());
  return *mid;
}

// Two loop detections at most this many keyframes apart have to agree.
constexpr int64_t kLoopFollowKeyframes = 15;

Keyframe makeKeyframe(int64_t index, const TrackedFrame& frame, const Pose& pose) {
  Keyframe kf;
  kf.index = index;
  kf.timestamp_ns = frame.timestamp_ns;
  kf.cam_from_world = pose;
  for (const auto& f : frame.features) {
    if (!f.has_normalized) continue;
    kf.observations[f.id] = Eigen::Vector2d(f.normalized.x, f.normalized.y);
    if (f.depth_m > 0.0f) kf.depths[f.id] = f.depth_m;
  }
  return kf;
}

KeyframeObservation observation(int64_t point, const Eigen::Vector2d& normalized, double depth, int camera = 0) {
  return {point, static_cast<float>(normalized.x()), static_cast<float>(normalized.y()), static_cast<float>(depth),
          static_cast<uint8_t>(camera)};
}

// The feature tracks a keyframe observed, with their depths.
std::vector<KeyframeObservation> trackObservations(const Keyframe& kf) {
  std::vector<KeyframeObservation> out;
  out.reserve(kf.observations.size());
  for (const auto& [id, observed] : kf.observations) {
    const auto depth = kf.depths.find(id);
    out.push_back(observation(id, observed, depth != kf.depths.end() ? depth->second : 0.0));
    out.back().camera = static_cast<uint8_t>(cameraOfTrack(id));
  }
  return out;
}

// Point in the camera frame from a normalized observation and its sensor depth (z).
Eigen::Vector3d fromDepth(const Eigen::Vector2d& normalized, double depth) {
  return Eigen::Vector3d(normalized.x(), normalized.y(), 1.0) * depth;
}

// Keyframes from a loop or merge to the global bundle adjustment: they find the old landmarks in the
// corrected map and tie the two passes together.
constexpr int64_t kGlobalBaDelay = 5;

}  // namespace

OdometryConfig monocularOdometryConfig() {
  OdometryConfig c;
  c.orb.features = 1000;
  c.reuse_new_landmarks = 600;
  c.reuse_cull_found_ratio = 0.1;
  return c;
}

OdometryConfig rgbdOdometryConfig(size_t cameras, bool imu_or_wheels) {
  OdometryConfig c;
  if (cameras <= 1 && !imu_or_wheels) c.ba.fast_solver = c.fixed_older_keyframes = c.local_map_matching = true;
  return c;
}

OdometryConfig loadOdometryConfig(const std::string& path, const OdometryConfig& defaults) {
  OdometryConfig c = defaults;
  const std::map<std::string, std::function<void(const YAML::Node&)>> fields = {
      {"min_pnp_inliers", [&](const YAML::Node& n) { c.min_pnp_inliers = n.as<int>(); }},
      {"min_inlier_ratio", [&](const YAML::Node& n) { c.min_inlier_ratio = n.as<double>(); }},
      {"pnp_threshold_px", [&](const YAML::Node& n) { c.pnp_threshold_px = n.as<double>(); }},
      {"probation_frames", [&](const YAML::Node& n) { c.probation_frames = n.as<int>(); }},
      {"probation_min_mean_inlier_ratio",
       [&](const YAML::Node& n) { c.probation_min_mean_inlier_ratio = n.as<double>(); }},
      {"max_outlier_streak", [&](const YAML::Node& n) { c.max_outlier_streak = n.as<int>(); }},
      {"kf_min_frames", [&](const YAML::Node& n) { c.kf_min_frames = n.as<int>(); }},
      {"kf_max_frames", [&](const YAML::Node& n) { c.kf_max_frames = n.as<int>(); }},
      {"kf_min_tracked_ratio", [&](const YAML::Node& n) { c.kf_min_tracked_ratio = n.as<double>(); }},
      {"kf_min_baseline_ratio", [&](const YAML::Node& n) { c.kf_min_baseline_ratio = n.as<double>(); }},
      {"max_keyframes", [&](const YAML::Node& n) { c.max_keyframes = n.as<int>(); }},
      {"max_reprojection_px", [&](const YAML::Node& n) { c.max_reprojection_px = n.as<double>(); }},
      {"min_triangulation_parallax_deg",
       [&](const YAML::Node& n) { c.min_triangulation_parallax_deg = n.as<double>(); }},
      {"max_point_distance_ratio", [&](const YAML::Node& n) { c.max_point_distance_ratio = n.as<double>(); }},
      {"pnp_refine_guard", [&](const YAML::Node& n) { c.pnp_refine_guard = n.as<bool>(); }},
      {"rgbd_init_min_features", [&](const YAML::Node& n) { c.rgbd_init_min_features = n.as<int>(); }},
      {"rgbd_min_inlier_ratio", [&](const YAML::Node& n) { c.rgbd_min_inlier_ratio = n.as<double>(); }},
      {"enable_ba", [&](const YAML::Node& n) { c.ba.enable_ba = n.as<bool>(); }},
      {"ba_huber_px", [&](const YAML::Node& n) { c.ba.huber_px = n.as<double>(); }},
      {"ba_max_iterations", [&](const YAML::Node& n) { c.ba.max_iterations = n.as<int>(); }},
      {"ba_outlier_px", [&](const YAML::Node& n) { c.ba.outlier_px = n.as<double>(); }},
      {"enable_marginalization", [&](const YAML::Node& n) { c.ba.enable_marginalization = n.as<bool>(); }},
      {"ba_fast_solver", [&](const YAML::Node& n) { c.ba.fast_solver = n.as<bool>(); }},
      {"fixed_older_keyframes", [&](const YAML::Node& n) { c.fixed_older_keyframes = n.as<bool>(); }},
      {"local_map_matching", [&](const YAML::Node& n) { c.local_map_matching = n.as<bool>(); }},
      {"ba_num_threads", [&](const YAML::Node& n) { c.ba.num_threads = n.as<int>(); }},
      {"synchronous_ba", [&](const YAML::Node& n) { c.synchronous_ba = n.as<bool>(); }},
      {"background_low_priority", [&](const YAML::Node& n) { c.background_low_priority = n.as<bool>(); }},
      {"provisional_trigger_points", [&](const YAML::Node& n) { c.provisional_trigger_points = n.as<int>(); }},
      {"provisional_trigger_ratio", [&](const YAML::Node& n) { c.provisional_trigger_ratio = n.as<double>(); }},
      {"chain_segments", [&](const YAML::Node& n) { c.chain_segments = n.as<bool>(); }},
      {"max_chain_gap_s", [&](const YAML::Node& n) { c.max_chain_gap_s = n.as<double>(); }},
      {"reanchor_min_inliers", [&](const YAML::Node& n) { c.reanchor_min_inliers = n.as<int>(); }},
      {"reanchor_min_depth_agreement",
       [&](const YAML::Node& n) { c.reanchor_min_depth_agreement = n.as<double>(); }},
      {"mono_rescue_min_inliers", [&](const YAML::Node& n) { c.mono_rescue_min_inliers = n.as<int>(); }},
      {"rgbd_probation", [&](const YAML::Node& n) { c.rgbd_probation = n.as<bool>(); }},
      {"reuse_mode",
       [&](const YAML::Node& n) {
         c.reuse_mode = n.as<std::string>();
         if (c.reuse_mode != "off" && c.reuse_mode != "rgbd" && c.reuse_mode != "anchor") {
           throw YAML::Exception(n.Mark(), "off | rgbd | anchor");
         }
       }},
      {"reuse_max_points", [&](const YAML::Node& n) { c.reuse_max_points = n.as<int>(); }},
      {"reuse_cull_found_ratio", [&](const YAML::Node& n) { c.reuse_cull_found_ratio = n.as<double>(); }},
      {"reuse_radius_px", [&](const YAML::Node& n) { c.reuse_radius_px = n.as<double>(); }},
      {"reuse_max_hamming", [&](const YAML::Node& n) { c.reuse_max_hamming = n.as<int>(); }},
      {"reuse_max_error_px", [&](const YAML::Node& n) { c.reuse_max_error_px = n.as<double>(); }},
      {"orb_features", [&](const YAML::Node& n) { c.orb.features = n.as<int>(); }},
      {"reuse_new_landmarks", [&](const YAML::Node& n) { c.reuse_new_landmarks = n.as<int>(); }},
      {"reuse_prior_weight", [&](const YAML::Node& n) { c.reuse_prior_weight = n.as<double>(); }},
      {"reuse_mono_prior_weight", [&](const YAML::Node& n) { c.reuse_mono_prior_weight = n.as<double>(); }},
      {"reuse_anchor_min_age", [&](const YAML::Node& n) { c.reuse_anchor_min_age = n.as<int>(); }},
      {"reuse_mono_depth_ratio", [&](const YAML::Node& n) { c.reuse_mono_depth_ratio = n.as<double>(); }},
      {"relocalize", [&](const YAML::Node& n) { c.relocalize = n.as<bool>(); }},
      {"relocalize_monocular", [&](const YAML::Node& n) { c.relocalize_monocular = n.as<bool>(); }},
      {"relocalize_min_inliers", [&](const YAML::Node& n) { c.relocalize_min_inliers = n.as<int>(); }},
      {"relocalize_max_frames", [&](const YAML::Node& n) { c.relocalize_max_frames = n.as<int>(); }},
      {"align_segments", [&](const YAML::Node& n) { c.align_segments = n.as<bool>(); }},
      {"align_by_tracks", [&](const YAML::Node& n) { c.align_by_tracks = n.as<bool>(); }},
      {"align_tracks_min", [&](const YAML::Node& n) { c.align_tracks_min = n.as<int>(); }},
      {"align_tracks_threshold_ratio",
       [&](const YAML::Node& n) { c.align_tracks_threshold_ratio = n.as<double>(); }},
      {"align_min_matches", [&](const YAML::Node& n) { c.align_min_matches = n.as<int>(); }},
      {"align_min_inliers", [&](const YAML::Node& n) { c.align_min_inliers = n.as<int>(); }},
      {"align_min_support_ratio", [&](const YAML::Node& n) { c.align_min_support_ratio = n.as<double>(); }},
      {"align_max_hamming", [&](const YAML::Node& n) { c.align_max_hamming = n.as<int>(); }},
      {"align_pnp_threshold_px", [&](const YAML::Node& n) { c.align_pnp_threshold_px = n.as<double>(); }},
      {"align_min_baseline_ratio", [&](const YAML::Node& n) { c.align_min_baseline_ratio = n.as<double>(); }},
      {"align_every", [&](const YAML::Node& n) { c.align_every = n.as<int>(); }},
      {"align_max_keyframes", [&](const YAML::Node& n) { c.align_max_keyframes = n.as<int>(); }},
      {"max_archived_maps", [&](const YAML::Node& n) { c.max_archived_maps = n.as<int>(); }},
      {"rotation_only", [&](const YAML::Node& n) { c.rotation_only = n.as<bool>(); }},
      {"rotation_min_inliers", [&](const YAML::Node& n) { c.rotation_min_inliers = n.as<int>(); }},
      {"rotation_min_inlier_ratio", [&](const YAML::Node& n) { c.rotation_min_inlier_ratio = n.as<double>(); }},
      {"rotation_threshold_px", [&](const YAML::Node& n) { c.rotation_threshold_px = n.as<double>(); }},
      {"rotation_max_failed_frames", [&](const YAML::Node& n) { c.rotation_max_failed_frames = n.as<int>(); }},
      {"rotation_reference_ratio", [&](const YAML::Node& n) { c.rotation_reference_ratio = n.as<double>(); }},
      {"loop_closure", [&](const YAML::Node& n) { c.loop_closure = n.as<bool>(); }},
      {"loop_every", [&](const YAML::Node& n) { c.loop_every = n.as<int>(); }},
      {"loop_min_gap", [&](const YAML::Node& n) { c.loop_min_gap = n.as<int>(); }},
      {"loop_min_inliers", [&](const YAML::Node& n) { c.loop_min_inliers = n.as<int>(); }},
      {"loop_max_drift_chi2", [&](const YAML::Node& n) { c.loop_max_drift_chi2 = n.as<double>(); }},
      {"loop_by_place", [&](const YAML::Node& n) { c.loop_by_place = n.as<bool>(); }},
      {"rig_landmarks", [&](const YAML::Node& n) { c.rig_landmarks = n.as<bool>(); }},
      {"loop_place_keyframes", [&](const YAML::Node& n) { c.loop_place_keyframes = n.as<int>(); }},
      {"imu_predict", [&](const YAML::Node& n) { c.imu_predict = n.as<bool>(); }},
      {"wheel_predict", [&](const YAML::Node& n) { c.wheel_predict = n.as<bool>(); }},
      {"wheel_bridge_m", [&](const YAML::Node& n) { c.wheel_bridge_m = n.as<double>(); }},
      {"imu_bridge_s", [&](const YAML::Node& n) { c.imu_bridge_s = n.as<double>(); }},
      {"loop_noise_ratio", [&](const YAML::Node& n) { c.loop_noise_ratio = n.as<double>(); }},
      {"loop_min_support_ratio", [&](const YAML::Node& n) { c.loop_min_support_ratio = n.as<double>(); }},
      {"loop_min_shift_m", [&](const YAML::Node& n) { c.loop_min_shift_m = n.as<double>(); }},
      {"global_ba", [&](const YAML::Node& n) { c.global_ba = n.as<bool>(); }},
      {"global_ba_online", [&](const YAML::Node& n) { c.global_ba_online = n.as<bool>(); }},
      {"global_ba_iterations", [&](const YAML::Node& n) { c.global_ba_iterations = n.as<int>(); }},
      {"global_ba_max_observations", [&](const YAML::Node& n) { c.global_ba_max_observations = n.as<int>(); }},
      {"global_ba_max_seconds", [&](const YAML::Node& n) { c.global_ba_max_seconds = n.as<double>(); }},
  };
  YAML::Node root;
  try {
    root = YAML::Load(readTextFile(path));
  } catch (const YAML::Exception& e) {
    throw std::runtime_error(path + " is not valid YAML: " + e.what());
  }
  if (!root.IsMap()) throw std::runtime_error(path + ": expected a map of odometry parameters");
  for (const auto& entry : root) {
    const std::string key = entry.first.as<std::string>();
    const auto field = fields.find(key);
    if (field == fields.end()) throw std::runtime_error(path + ": unknown odometry parameter '" + key + "'");
    try {
      field->second(entry.second);
    } catch (const YAML::Exception&) {
      throw std::runtime_error(path + ": bad value for '" + key + "'");
    }
  }
  return c;
}

const char* toString(OdometryState state) {
  switch (state) {
    case OdometryState::Initializing: return "initializing";
    case OdometryState::Probation: return "probation";
    case OdometryState::Tracking: return "tracking";
  }
  return "?";
}

const char* toString(OdometryEvent event) {
  switch (event) {
    case OdometryEvent::None: return "none";
    case OdometryEvent::Initialized: return "initialized";
    case OdometryEvent::InitializationRejected: return "initialization rejected";
    case OdometryEvent::TrackingLost: return "tracking lost";
    case OdometryEvent::Reanchored: return "re-anchored";
    case OdometryEvent::Relocalized: return "relocalized";
  }
  return "?";
}

MonocularOdometry::MonocularOdometry(const OdometryConfig& config, const InitializerConfig& init_config,
                                     double focal_px)
    : config_(config),
      focal_px_(focal_px),
      initializer_(init_config, focal_px),
      optimizer_(config.ba, focal_px),
      init_min_features_(init_config.min_features) {}

void MonocularOdometry::enableDepth(const DepthCalibration& depth) {
  rgbd_ = true;
  init_min_features_ = config_.rgbd_init_min_features;
  config_.ba.use_depth = true;
  config_.ba.depth_noise_a = depth.noise_a;
  config_.ba.depth_noise_b = depth.noise_b;
  depth_sampler_ = std::make_unique<DepthSampler>(depth);
  optimizer_.setConfig(config_.ba);
}

void MonocularOdometry::setRig(const RigGeometry& rig, const std::vector<RigImaging>& imaging) {
  if (!rgbd_) throw std::logic_error("several cameras need depth: call enableDepth first");
  if (rig.cameras.size() > static_cast<size_t>(kMaxRigCameras)) {
    throw std::invalid_argument("at most " + std::to_string(kMaxRigCameras) + " cameras");
  }
  if (!imaging.empty() && imaging.size() != rig.cameras.size()) throw std::invalid_argument("setRig: one imaging per camera");
  rig_ = rig;
  rig_imaging_ = imaging;
  rig_samplers_.clear();
  for (const RigImaging& i : imaging) rig_samplers_.push_back(std::make_unique<DepthSampler>(i.depth));
  optimizer_.setRig(rig);
}

bool MonocularOdometry::depthAgrees(double predicted, double measured, int camera) const {
  // Both the map point (from an earlier depth or a triangulation) and the measurement are
  // noisy, and a pose that is right to a few centimetres shifts every depth by as much:
  // this only has to reject wrong poses or matches, not grade good ones.
  const double sigma = depthSigma(measured, camera);
  return std::abs(predicted - measured) <= 3.0 * std::sqrt(2.0) * sigma + 0.03 * measured;
}

MonocularOdometry::~MonocularOdometry() {
  global_ba_cancel_ = true;
  if (global_ba_job_.valid()) global_ba_job_.wait();
  if (ba_job_.valid()) ba_job_.wait();
  if (landmark_job_.valid()) landmark_job_.wait();
  if (place_job_.valid()) place_job_.wait();
}

void MonocularOdometry::dropMap() {
  // A running optimization refers to the map being dropped: wait for it and discard it.
  if (ba_job_.valid()) ba_job_.get();
  // A landmark update still running writes inactive_, which the caller is about to touch
  // (seed, keep or clear it): wait for it. Its result was made for the map being dropped, so
  // it is not reported (its keyframes leave, its alignment no longer applies).
  pollLandmarks(nullptr, true);
  ++landmark_epoch_;
  map_.clear();
  views_.clear();
  renamed_during_ba_.clear();
  removed_during_ba_.clear();
  anchors_.clear();
  for (const auto& kf : keyframes_) retireKeyframe(kf);
  keyframes_.clear();
  frames_since_keyframe_ = 0;
  frames_since_init_ = 0;
  probation_ratio_sum_ = 0.0;
  tracked_at_last_keyframe_ = 0;
  optimizer_.reset();
  fixed_keyframes_.clear();
  last_optimized_keyframe_ = -1;
  loop_candidates_.clear();
  loop_views_.clear();
  place_follow_until_ = -1;
}

void MonocularOdometry::restart(bool keep_continuity) {
  // The triangulated points of the map that ends: the tracks that go on after the loss tie the
  // next initialization to them (alignByTracks).
  lost_points_.clear();
  if (keep_continuity && !rgbd_) {
    for (const auto& [id, point] : map_) {
      if (!point.provisional) lost_points_[id] = point.position;
    }
  }
  dropMap();
  initializer_.reset();
  state_ = OdometryState::Initializing;
  // With landmarks to relocalize against, the next segment waits for that attempt.
  if (keep_continuity && reuseEnabled() && config_.relocalize && (rgbd_ || config_.relocalize_monocular)) {
    segment_pending_ = true;
    relocalize_attempts_ = 0;
  } else {
    ++segment_;
  }
  if (!keep_continuity) {
    has_last_good_ = false;
    rotation_active_ = false;
    last_posed_ = PosedFrame{};
    init_reference_posed_ = false;
  }
}

MonocularOdometry::PosedFrame MonocularOdometry::posedFrame(const TrackedFrame& frame, const Pose& cam_from_world) {
  PosedFrame posed;
  posed.valid = true;
  posed.timestamp_ns = frame.timestamp_ns;
  posed.cam_from_world = cam_from_world;
  for (const auto& f : frame.features) {
    if (f.has_normalized) posed.observations[f.id] = Eigen::Vector2d(f.normalized.x, f.normalized.y);
  }
  return posed;
}

bool MonocularOdometry::fitRotation(const PosedFrame& reference, const TrackedFrame& frame, Pose* cam_from_world,
                                    int* inliers, int* matches) const {
  std::vector<Eigen::Vector2d> ref, cur;
  for (const auto& f : frame.features) {
    if (!f.has_normalized) continue;
    const auto it = reference.observations.find(f.id);
    if (it == reference.observations.end()) continue;
    ref.push_back(it->second);
    cur.emplace_back(f.normalized.x, f.normalized.y);
  }
  *matches = static_cast<int>(ref.size());
  *inliers = 0;
  if (ref.size() < static_cast<size_t>(std::max(config_.rotation_min_inliers, 2))) return false;
  const RotationFit fit = estimateRotation(ref, cur, focal_px_, config_.rotation_threshold_px);
  *inliers = fit.inliers;
  if (!fit.success || fit.inliers < config_.rotation_min_inliers ||
      fit.inliers < config_.rotation_min_inlier_ratio * static_cast<double>(ref.size())) {
    return false;
  }
  // X_cur = R_rel * R_ref * (X_world - C): the camera stays where the reference was.
  const Eigen::Vector3d center = reference.cam_from_world.centerInA();
  cam_from_world->R = fit.R_cur_from_ref * reference.cam_from_world.R;
  cam_from_world->t = -cam_from_world->R * center;
  return true;
}

void MonocularOdometry::trackRotation(const TrackedFrame& frame, OdometryResult* result) {
  Pose pose;
  int inliers = 0, matches = 0;
  if (!fitRotation(rotation_ref_, frame, &pose, &inliers, &matches)) {
    result->pnp_inliers = inliers;
    result->pnp_correspondences = matches;
    // The blur (or the translation) may be over soon; after too long, the rotation chain ends.
    if (++rotation_failed_frames_ > config_.rotation_max_failed_frames) {
      rotation_active_ = false;
      ++segment_;
    }
    return;
  }
  rotation_failed_frames_ = 0;
  result->has_pose = true;
  result->rotation_only = true;
  result->cam_from_world = pose;
  result->pnp_inliers = inliers;
  result->pnp_correspondences = matches;
  // If the new frame shares too little with the reference, it becomes the reference.
  if (static_cast<double>(inliers) < config_.rotation_reference_ratio * static_cast<double>(rotation_ref_.observations.size())) {
    rotation_ref_ = posedFrame(frame, pose);
  }
  // A new segment started after this still continues from here.
  has_last_good_ = true;
  last_good_pose_ = pose;
  last_good_timestamp_ns_ = frame.timestamp_ns;
}

void MonocularOdometry::noteInitializerReference(const OdometryResult& result) {
  if (!result.init.reference_changed) return;
  init_reference_posed_ = result.has_pose && result.rotation_only;
  if (init_reference_posed_) init_reference_pose_ = result.cam_from_world;
}

void MonocularOdometry::reset() {
  restartGlobalBa(-1);
  restart(false);
}

void MonocularOdometry::startFromInitialization(const TrackedFrame& frame, const InitializationResult& init,
                                                OdometryResult* result) {
  if (segment_pending_) {  // relocalization did not find the old map in time
    ++segment_;
    segment_pending_ = false;
  }
  dropMap();
  // The reference frame is the world origin.
  keyframes_.push_back(makeKeyframe(next_keyframe_index_++, initializer_.reference(), Pose{}));
  keyframes_.push_back(makeKeyframe(next_keyframe_index_++, frame, init.cur_from_ref));
  for (const auto& l : init.landmarks) {
    MapPoint point;
    point.position = l.position;
    point.first_keyframe = keyframes_.front().index;
    point.observations = 2;
    map_[l.id] = point;
  }

  // A monocular map has median depth 1: scale it to the depth seen at the last good pose.
  // After rotation-only tracking the reference camera goes where that tracking put it.
  Alignment by_tracks;
  int track_pairs = 0;
  const bool aligned_by_tracks = config_.align_by_tracks && !rgbd_ && alignByTracks(&by_tracks, &track_pairs);
  if (aligned_by_tracks) {
    if (rotation_active_ && !init_reference_posed_) ++segment_;
    moveNewMap(by_tracks);
    result->chained = true;
    result->aligned = true;
    result->align_scale = by_tracks.scale;
    result->align_inliers = by_tracks.inliers;
    result->align_matches = track_pairs;
  } else if (rotation_active_ && init_reference_posed_) {
    chain(last_good_depth_, init_reference_pose_, true, result);
  } else {
    if (rotation_active_) ++segment_;  // the reference frame had no rotation-tracked pose
    chain(last_good_depth_, last_good_pose_, false, result);
  }
  lost_points_.clear();
  rotation_active_ = false;
  pollLandmarks(result, true);
  if (aligned_by_tracks) {
    // The new map is in the old one's frame and scale: the old landmarks hold for it.
    pending_keypoints_ = {};
    previous_landmarks_.clear();
    previous_descriptors_ = cv::Mat();
    previous_ids_.clear();
    localized_.clear();
    fixed_keyframes_ = {keyframes_[0].index, keyframes_[1].index};
    tracked_at_last_keyframe_ = static_cast<int>(map_.size());
    align_keyframes_ = 0;
    segment_first_keyframe_ = keyframes_.front().index;
    state_ = OdometryState::Probation;
    return;
  }
  // Even when chained, the new map's pose and scale are only roughly those of the old one:
  // landmarks from before would contradict it. The landmarks of the map that ended are kept
  // apart: the new segment's own landmarks are used to find where the new segment lies in the
  // old map (alignWithPrevious).
  if (config_.align_segments && !inactive_.empty()) {
    previous_landmarks_ = std::move(inactive_);
    previous_descriptors_ = cv::Mat();
    previous_ids_.clear();
    localized_.clear();
  }
  inactive_.clear();
  align_keyframes_ = 0;
  segment_first_keyframe_ = keyframes_.front().index;
  pending_keypoints_ = {};

  // The two initialization keyframes fix the gauge (origin and scale) until they leave.
  fixed_keyframes_ = {keyframes_[0].index, keyframes_[1].index};
  tracked_at_last_keyframe_ = static_cast<int>(map_.size());
  state_ = OdometryState::Probation;
}

void MonocularOdometry::seedFromDepth(const TrackedFrame& frame, const Pose& pose,
                                      const std::unordered_set<int64_t>& exclude) {
  dropMap();
  // One frame is enough: the depth gives every point and the metric scale.
  keyframes_.push_back(makeKeyframe(next_keyframe_index_++, frame, pose));
  Keyframe& kf = keyframes_.front();
  for (int64_t id : exclude) {
    kf.observations.erase(id);
    kf.depths.erase(id);
  }
  for (const auto& [id, depth] : kf.depths) {
    MapPoint point;
    point.position = inverse(trackingCamera(id, pose)).apply(fromDepth(kf.observations.at(id), depth));
    point.first_keyframe = kf.index;
    point.observations = 1;
    map_[id] = point;
  }
  // Depth fixes the scale, so one keyframe is enough for the gauge.
  fixed_keyframes_ = {kf.index};
  tracked_at_last_keyframe_ = static_cast<int>(map_.size());
}

void MonocularOdometry::seedFromLandmarks(const TrackedFrame& frame, const Pose& pose,
                                          const std::vector<LandmarkMatch>& found) {
  dropMap();
  keyframes_.push_back(makeKeyframe(next_keyframe_index_++, frame, pose));
  const Keyframe& kf = keyframes_.front();
  std::vector<double> depths;
  for (const auto& f : found) depths.push_back(pose.apply(f.second).z());
  const double typical_depth = median(depths);
  const Pose world_from_cam = inverse(pose);
  const double same_corner = 2.0 / focal_px_;
  for (const auto& [id, observed] : kf.observations) {
    const LandmarkMatch* closest = nullptr;
    double best = same_corner;
    for (const auto& f : found) {
      const double d = (f.first - observed).norm();
      if (d > best) continue;
      best = d;
      closest = &f;
    }
    MapPoint point;
    point.first_keyframe = kf.index;
    point.observations = 1;
    if (closest) {
      point.position = closest->second;
    } else {
      point.position = world_from_cam.apply(Eigen::Vector3d(observed.x(), observed.y(), 1.0) * typical_depth);
      point.provisional = true;
    }
    map_[id] = point;
  }
  // The landmarks give the scale; the keyframe holds the gauge until it leaves the window.
  fixed_keyframes_ = {kf.index};
  tracked_at_last_keyframe_ = static_cast<int>(map_.size());
}

void MonocularOdometry::archiveMap() {
  // A map of a single keyframe (a start on a blank wall, rejected at once) is not worth finding
  // again; its place goes to one that is.
  constexpr int64_t kMinKeyframes = 2;
  ArchivedMap lost;
  lost.landmarks = std::move(inactive_);
  inactive_.clear();
  lost.ranges = map_ranges_;
  int64_t keyframes = 0;
  if (!lost.ranges.empty()) lost.ranges.back().last = next_keyframe_index_ - 1;
  for (const KeyframeRange& r : lost.ranges) keyframes += r.last - r.first + 1;
  if (keyframes < kMinKeyframes || static_cast<int>(lost.landmarks.size()) < config_.align_min_matches) return;
  archive_.push_back(std::move(lost));
  if (static_cast<int>(archive_.size()) > config_.max_archived_maps) {  // the smallest one goes
    archive_.erase(std::min_element(archive_.begin(), archive_.end(), [](const ArchivedMap& a, const ArchivedMap& b) {
      return a.landmarks.size() < b.landmarks.size();
    }));
  }
}

bool MonocularOdometry::inCurrentMap(int64_t keyframe) const {
  return std::any_of(map_ranges_.begin(), map_ranges_.end(),
                     [&](const KeyframeRange& r) { return keyframe >= r.first && keyframe <= r.last; });
}

void MonocularOdometry::startFromDepth(const TrackedFrame& frame, OdometryResult* result) {
  restartGlobalBa(-1);  // another map from here on
  if (segment_pending_) {
    ++segment_;
    segment_pending_ = false;
  }
  if (archiveEnabled()) {
    pollLandmarks(result, true);  // the worker must not hold the landmarks being moved
    archiveMap();
  }
  seedFromDepth(frame, Pose{});
  segment_first_keyframe_ = keyframes_.front().index;
  map_ranges_ = {{segment_first_keyframe_, std::numeric_limits<int64_t>::max()}};
  chain(1.0, last_good_pose_, false, result);  // already metric
  // Inactive points are only comparable within one frame of reference. When segment alignment is
  // enabled, keep the previous segment's landmarks so the background worker can snap this new
  // segment back onto the old map in SE(3) (eliminating any chaining offset).
  if (reuseEnabled()) {
    pollLandmarks(result, true);  // the worker must not hold the landmarks being moved
    if (archiveEnabled()) {
      align_keyframes_ = 0;
      for (ArchivedMap& m : archive_) m.localized.clear();
    } else if (config_.align_segments && !inactive_.empty()) {
      if (previous_landmarks_.empty()) {
        previous_landmarks_ = std::move(inactive_);
      } else {
        inactive_.clear();
      }
      previous_descriptors_ = cv::Mat();
      previous_ids_.clear();
      localized_.clear();
      align_keyframes_ = 0;
    } else if (!result->chained) {
      inactive_.clear();
    }
    updateLandmarks(frame, keyframes_.back(), result);
  }
  if (config_.rgbd_probation) {
    state_ = OdometryState::Probation;
    return;
  }
  state_ = OdometryState::Tracking;
  has_last_good_ = true;
  last_good_pose_ = keyframes_.front().cam_from_world;
  last_good_timestamp_ns_ = frame.timestamp_ns;
}

void MonocularOdometry::chain(double scale, const Pose& reference, bool ignore_gap, OdometryResult* result) {
  // Continue in the previous segment's frame: the new reference camera is placed at the
  // last good pose (the motion during the gap is unknown and assumed small).
  const double gap_s =
      static_cast<double>(keyframes_.front().timestamp_ns - last_good_timestamp_ns_) * 1e-9;
  if (!config_.chain_segments || !has_last_good_ || (!ignore_gap && gap_s > config_.max_chain_gap_s)) return;
  const double s = scale;
  const Pose& last = reference;
  for (auto& kf : keyframes_) {
    kf.cam_from_world = {kf.cam_from_world.R * last.R, kf.cam_from_world.R * last.t + s * kf.cam_from_world.t};
  }
  for (auto& entry : map_) entry.second.position = last.R.transpose() * (s * entry.second.position - last.t);
  result->chained = true;
}

MonocularOdometry::BaJobResult MonocularOdometry::runBaJob(WindowOptimizer& optimizer, BaJob job) {
  BaJobResult result;
  result.stats =
      optimizer.optimize(job.keyframes, job.map, job.fixed, &job.anchors, job.use_outer ? &job.outer : nullptr);
  result.outer_rejected = std::move(job.outer.rejected);
  while (static_cast<int>(job.keyframes.size()) > job.max_keyframes) {
    if (job.marginalize) optimizer.marginalizeOldest(job.keyframes, job.map, job.fixed_keyframes);
    job.fixed_keyframes.erase(job.keyframes.front().index);
    result.removed_keyframes.push_back(job.keyframes.front().index);
    result.removed_poses.push_back(job.keyframes.front().cam_from_world);
    if (job.keep_observations) result.removed_cleaned.push_back(std::move(job.keyframes.front()));
    job.keyframes.pop_front();
  }
  result.keyframes = std::move(job.keyframes);
  result.map = std::move(job.map);
  return result;
}

void MonocularOdometry::mergeBa(BaJobResult result) {
  // Points that got another track meanwhile.
  for (const auto& [from, to] : renamed_during_ba_) {
    for (auto& kf : result.keyframes) rename(&kf, from, to);
    for (auto& kf : result.removed_cleaned) rename(&kf, from, to);
    for (OuterView& v : result.outer_rejected) v.point = v.point == from ? to : v.point;
  }
  renamed_during_ba_.clear();
  for (const OuterView& v : result.outer_rejected) {
    const auto it = views_.find(v.point);
    if (it == views_.end()) continue;
    auto& views = it->second;
    views.erase(std::remove_if(views.begin(), views.end(), [&](const OuterView& w) { return w.keyframe == v.keyframe; }),
                views.end());
    if (views.empty()) views_.erase(it);
  }
  // Keyframe poses and the observations the optimization rejected.
  for (auto& optimized : result.keyframes) {
    for (auto& kf : keyframes_) {
      if (kf.index != optimized.index) continue;
      kf.cam_from_world = optimized.cam_from_world;
      kf.observations = std::move(optimized.observations);
      break;
    }
  }
  // Point positions. Points removed meanwhile are skipped, also when the same track was
  // triangulated again since (the result holds the removed point, not the new one); points
  // added meanwhile are not in the result.
  for (const auto& [id, optimized] : result.map) {
    if (removed_during_ba_.count(id)) continue;
    const auto it = map_.find(id);
    if (it == map_.end() || it->second.provisional) continue;
    it->second.position = optimized.position;
    if (optimized.marginalized_until > it->second.marginalized_until) it->second.information = optimized.information;
    it->second.marginalized_until = std::max(it->second.marginalized_until, optimized.marginalized_until);
  }
  removed_during_ba_.clear();
  if (rgbd_ && config_.max_point_distance_ratio > 0.0 && !result.keyframes.empty()) dropDivergedPoints(result);
  for (size_t r = 0; r < result.removed_keyframes.size(); ++r) {
    const int64_t removed = result.removed_keyframes[r];
    while (!keyframes_.empty() && keyframes_.front().index <= removed) {
      // A keyframe leaves with its last optimized pose.
      if (keyframes_.front().index == removed) {
        keyframes_.front().cam_from_world = result.removed_poses[r];
        if (!result.removed_cleaned.empty()) {
          keyframes_.front().observations = std::move(result.removed_cleaned[r].observations);
          keyframes_.front().depths = std::move(result.removed_cleaned[r].depths);
        }
      }
      retireKeyframe(keyframes_.front());
      fixed_keyframes_.erase(keyframes_.front().index);
      keyframes_.pop_front();
    }
  }
}

void MonocularOdometry::dropDivergedPoints(const BaJobResult& result) {
  const Pose& newest = result.keyframes.back().cam_from_world;
  const Eigen::Vector3d center = newest.centerInA();
  std::vector<double> distances;
  for (const auto& entry : map_) {
    if (!entry.second.provisional) distances.push_back((entry.second.position - center).norm());
  }
  const double limit = config_.max_point_distance_ratio * median(distances);
  if (!(limit > 0.0)) return;
  for (const auto& entry : result.map) {
    const auto it = map_.find(entry.first);
    if (it == map_.end() || it->second.provisional) continue;
    const double distance = (it->second.position - center).norm();
    // Seen by the newest keyframe but behind it: diverged through infinity.
    const bool behind = result.keyframes.back().observations.count(entry.first) &&
                        trackingCamera(entry.first, newest).apply(it->second.position).z() <= 0.0;
    if (distance <= limit && !behind) continue;  // (a NaN distance is dropped)
    map_.erase(it);
  }
}

bool MonocularOdometry::pollBa(BaStats* stats, bool wait) {
  if (!ba_job_.valid()) return false;
  if (!wait && ba_job_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return false;
  BaJobResult result = ba_job_.get();
  if (stats) *stats = result.stats;
  mergeBa(std::move(result));
  return true;
}

void MonocularOdometry::maybeStartBa(OdometryResult* result) {
  if (!config_.ba.enable_ba || ba_job_.valid() || keyframes_.size() < 2) return;
  if (globalBaWaits()) return;  // it needs a moment without jobs; the window is optimized right after
  if (keyframes_.back().index <= last_optimized_keyframe_) return;

  BaJob job;
  job.keyframes = keyframes_;
  for (const auto& [id, point] : map_) {
    if (!point.provisional) job.map.emplace(id, point);
  }
  job.fixed_keyframes = fixed_keyframes_;
  // Without marginalization the gauge has to come from fixing the two oldest keyframes.
  job.fixed = config_.ba.enable_marginalization
                  ? fixed_keyframes_
                  : std::unordered_set<int64_t>{keyframes_[0].index, keyframes_[1].index};
  job.max_keyframes = config_.max_keyframes;
  job.marginalize = config_.ba.enable_marginalization;
  if (holdsOlderKeyframes()) {
    // Older keyframes hold the window instead of the prior (docs/design/22_fixed_keyframes.md).
    constexpr size_t kPerPoint = 10;
    job.marginalize = false;
    job.use_outer = true;
    int observed = 0;
    for (const auto& entry : views_) {
      const auto& views = entry.second;
      if (!job.map.count(entry.first)) continue;
      // Spread over the time, the first one always.
      const size_t n = std::min(views.size(), kPerPoint);
      for (size_t k = 0; k < n; ++k) {
        OuterView v = views[k * views.size() / n];
        v.point = entry.first;
        if (!job.outer.poses.count(v.keyframe)) {
          Pose p;
          if (!keyframePose(v.keyframe, &p)) continue;
          job.outer.poses[v.keyframe] = p;
        }
        job.outer.views.push_back(v);
        ++observed;
      }
    }
    // Without enough of them the oldest keyframe of the window holds the rest.
    constexpr int kHold = 60;
    job.fixed.clear();
    if (observed < kHold) job.fixed.insert(keyframes_.front().index);
  }
  job.keep_observations = keepObservations();
  // The landmarks the window refers to; the others are no longer needed.
  if (!anchors_.empty()) {
    std::unordered_map<int64_t, LandmarkAnchor> referenced;
    for (const auto& kf : keyframes_) {
      for (const auto& entry : kf.landmark_observations) {
        const auto it = anchors_.find(entry.first);
        if (it != anchors_.end()) referenced.emplace(it->first, it->second);
      }
    }
    anchors_ = referenced;
    job.anchors = std::move(referenced);
  }
  last_optimized_keyframe_ = keyframes_.back().index;

  if (config_.synchronous_ba) {
    BaJobResult done = runBaJob(optimizer_, std::move(job));
    result->ba = done.stats;
    result->ba_ran = true;
    mergeBa(std::move(done));
    return;
  }
  // The worker only touches the copies in the job and optimizer_, which the tracking
  // thread leaves alone until the future has been collected.
  ba_job_ = std::async(std::launch::async, [this, job = std::move(job)]() mutable {
    const ScopedLowPriority low(config_.background_low_priority);
    return runBaJob(optimizer_, std::move(job));
  });
}

OdometryResult MonocularOdometry::process(const TrackedFrame& frame) {
  const auto start = std::chrono::steady_clock::now();
  OdometryResult result;
  result.timestamp_ns = frame.timestamp_ns;
  auto finish = [&]() {
    if (result.has_pose && !keyframes_.empty()) {
      // Relative to the newest keyframe, for a trajectory that follows the keyframes'
      // later refinement (refinedPose).
      const Keyframe& reference = keyframes_.back();
      result.reference_keyframe = reference.index;
      result.cam_from_reference = compose(result.cam_from_world, inverse(reference.cam_from_world));
    } else if (result.has_pose) {
      // No keyframe to refer to (rotation-only tracking): the pose is final as it is.
      result.reference_keyframe = -1;
      result.cam_from_reference = result.cam_from_world;
    }
    if (result.has_pose && !rgbd_ && config_.rotation_only) last_posed_ = posedFrame(frame, result.cam_from_world);
    updateMotion(result);
    noteInertial(result);
    noteWheels(result);
    last_frame_ns_ = frame.timestamp_ns;
    result.state = state_;
    result.segment = segment_;
    continuePose(&result);
    result.map = map_ranges_.front().first;
    result.map_points = static_cast<int>(map_.size());
    result.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return result;
  };

  // A finished background optimization is merged before tracking this frame.
  const auto since = [](std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
  };
  if (pollBa(&result.ba, false)) result.ba_ran = true;
  pollLandmarks(&result, false);
  pollPlaceSearch(&result, false);
  updateGlobalBa(&result);
  result.ms_merge = since(start);

  if (state_ == OdometryState::Initializing && rgbd_) {
    int with_depth = 0;
    for (const auto& f : frame.features) with_depth += (f.has_normalized && f.depth_m > 0.0f) ? 1 : 0;
    if (with_depth >= init_min_features_) {
      Pose found;
      int inliers = 0, matches = 0;
      const bool relocalized = segment_pending_ && relocalize(frame, &found, &inliers, &matches, &result);
      result.pnp_inliers = inliers;
      result.pnp_correspondences = matches;
      if (!relocalized && segment_pending_ && ++relocalize_attempts_ < config_.relocalize_max_frames) {
        return finish();  // try again on the next frame (the blur may be over)
      }
      if (relocalized) {
        // Back on the old map: start there, in the same segment.
        segment_pending_ = false;
        // The new window hangs on old landmarks, not on the window that a running one would move it with.
        if (global_ba_job_.valid() || global_ba_due_ >= 0) restartGlobalBa(next_keyframe_index_ + kGlobalBaDelay);
        seedFromDepth(frame, found);
        updateLandmarks(frame, keyframes_.back(), &result);
        state_ = config_.rgbd_probation ? OdometryState::Probation : OdometryState::Tracking;
        result.event = OdometryEvent::Relocalized;
      } else {
        startFromDepth(frame, &result);
        result.event = OdometryEvent::Initialized;
      }
      result.has_pose = true;
      result.cam_from_world = keyframes_.front().cam_from_world;
    }
    return finish();
  }

  if (state_ == OdometryState::Initializing) {
    // After a loss with no map to track against: the pose from the rotation alone, if the
    // matches to the last posed frame agree on one.
    if (rotation_active_) trackRotation(frame, &result);
    // Back on the old map, if it can be found, before a new one is initialized (with tracks
    // to continue on, as an initialization would need).
    int tracks = 0;
    for (const auto& f : frame.features) tracks += f.has_normalized ? 1 : 0;
    Pose found;
    int inliers = 0, matches = 0;
    std::vector<LandmarkMatch> points;
    // Each attempt costs an ORB detection and matching against every landmark: after the
    // first frames, only every 4th frame tries.
    const bool attempt = segment_pending_ && tracks >= init_min_features_ &&
                         (relocalize_attempts_++ < config_.relocalize_max_frames || relocalize_attempts_ % 4 == 0);
    const bool relocalized = attempt && relocalize(frame, &found, &inliers, &matches, &result, &points);
    result.pnp_inliers = inliers;
    result.pnp_correspondences = matches;
    if (relocalized) {
      segment_pending_ = false;
      initializer_.reset();
      seedFromLandmarks(frame, found, points);
      updateLandmarks(frame, keyframes_.back(), &result);
      state_ = OdometryState::Probation;
      result.event = OdometryEvent::Relocalized;
      result.has_pose = true;
      result.cam_from_world = found;
      return finish();
    }
    result.init = initializer_.addFrame(frame);
    noteInitializerReference(result);
    if (result.init.attempted && result.init.result.success) {
      result.reference_timestamp_ns = initializer_.reference().timestamp_ns;
      // The reference frame of a rotation-tracked stretch already has a pose in the output.
      const bool reference_has_pose = rotation_active_ && init_reference_posed_;
      startFromInitialization(frame, result.init.result, &result);
      result.event = OdometryEvent::Initialized;
      result.has_pose = true;
      result.rotation_only = false;
      result.cam_from_world = keyframes_.back().cam_from_world;
      result.reference_pose_emitted = !reference_has_pose;
      result.reference_cam_from_world = keyframes_.front().cam_from_world;
      result.reference_frame_keyframe = keyframes_.front().index;
    }
    return finish();
  }

  const auto pnp_start = std::chrono::steady_clock::now();
  // --- 2D-3D correspondences for the landmarks still being tracked.
  std::vector<cv::Point3d> object;
  std::vector<cv::Point2d> image;
  std::vector<int64_t> ids;
  std::vector<bool> provisional;
  std::vector<double> sensor_depth;  // 0 = none
  std::unordered_set<int64_t> alive;
  for (const auto& f : frame.features) {
    alive.insert(f.id);
    if (!f.has_normalized) continue;
    const auto it = map_.find(f.id);
    if (it == map_.end()) continue;
    const Eigen::Vector3d& X = it->second.position;
    object.emplace_back(X.x(), X.y(), X.z());
    image.emplace_back(f.normalized.x, f.normalized.y);
    ids.push_back(f.id);
    provisional.push_back(it->second.provisional);
    sensor_depth.push_back(f.depth_m);
  }
  result.pnp_correspondences = static_cast<int>(ids.size());

  // --- PnP: EPnP + RANSAC, then Levenberg-Marquardt on the inliers. Provisional points
  // are a fallback: when enough triangulated points are tracked, the pose comes from them
  // alone (provisional points with wrong depths must never outvote them), and provisional
  // points are only classified against that pose afterwards.
  std::vector<size_t> solve_set;
  for (size_t i = 0; i < ids.size(); ++i) {
    if (!provisional[i]) solve_set.push_back(i);
  }
  if (static_cast<int>(solve_set.size()) < config_.min_pnp_inliers) {
    solve_set.resize(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) solve_set[i] = i;
  }
  // Fewer points still give a pose that may be kept (monocular, see below).
  const bool rescue_possible = !rgbd_ && state_ == OdometryState::Tracking && config_.mono_rescue_min_inliers > 0;
  const int min_solve = rescue_possible ? std::min(config_.min_pnp_inliers, config_.mono_rescue_min_inliers)
                                        : config_.min_pnp_inliers;
  bool ok = static_cast<int>(solve_set.size()) >= min_solve;
  cv::Mat rvec, tvec;
  std::vector<int> inliers;
  const double threshold = config_.pnp_threshold_px / focal_px_;
  if (ok && !rig_.single()) {
    const auto match = [&](size_t i) {
      return RigMatch{{object[i].x, object[i].y, object[i].z}, {image[i].x, image[i].y}, cameraOfTrack(ids[i])};
    };
    std::vector<RigMatch> solve, all;
    for (size_t i : solve_set) solve.push_back(match(i));
    for (size_t i = 0; i < ids.size(); ++i) all.push_back(match(i));
    const RigPnpResult solved =
        solveRigPnp(solve, rig_, config_.pnp_threshold_px, 200, has_last_good_ ? &last_good_pose_ : nullptr);
    ok = solved.found;
    if (ok) {
      inliers = rigInliers(all, rig_, solved.ref_from_world, config_.pnp_threshold_px);
      cv::Mat R(3, 3, CV_64F);
      tvec.create(3, 1, CV_64F);
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) R.at<double>(r, c) = solved.ref_from_world.R(r, c);
        tvec.at<double>(r) = solved.ref_from_world.t[r];
      }
      cv::Rodrigues(R, rvec);
    }
  } else if (ok) {
    const cv::Mat identity = cv::Mat::eye(3, 3, CV_64F);
    std::vector<cv::Point3d> solve_object;
    std::vector<cv::Point2d> solve_image;
    for (size_t i : solve_set) {
      solve_object.push_back(object[i]);
      solve_image.push_back(image[i]);
    }
    std::vector<int> solve_inliers;
    ok = solvePnPRansacSafe(solve_object, solve_image, 200, threshold, &rvec, &tvec, &solve_inliers);
    if (ok && solve_inliers.size() >= 6) {
      std::vector<cv::Point3d> inlier_object;
      std::vector<cv::Point2d> inlier_image;
      for (int i : solve_inliers) {
        inlier_object.push_back(solve_object[static_cast<size_t>(i)]);
        inlier_image.push_back(solve_image[static_cast<size_t>(i)]);
      }
      cv::solvePnPRefineLM(inlier_object, inlier_image, identity, cv::noArray(), rvec, tvec);
    }
    // Classify every correspondence (provisional ones included) against the pose.
    const auto classify = [&](const cv::Mat& r_vec, const cv::Mat& t_vec) {
      cv::Mat R_mat;
      cv::Rodrigues(r_vec, R_mat);
      Eigen::Matrix3d R_eig;
      Eigen::Vector3d t_eig;
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) R_eig(r, c) = R_mat.at<double>(r, c);
        t_eig[r] = t_vec.at<double>(r);
      }
      std::vector<int> agree;
      for (size_t i = 0; i < object.size(); ++i) {
        const Eigen::Vector3d p = R_eig * Eigen::Vector3d(object[i].x, object[i].y, object[i].z) + t_eig;
        if (p.z() <= 1e-6) continue;
        if (std::hypot(p.x() / p.z() - image[i].x, p.y() / p.z() - image[i].y) <= threshold) {
          agree.push_back(static_cast<int>(i));
        }
      }
      return agree;
    };
    if (ok) inliers = classify(rvec, tvec);
    // The final solve on RANSAC's consensus (algebraic, then LM) can diverge although the
    // consensus is right. The last good pose is a frame away: refine from there instead.
    if (config_.pnp_refine_guard && ok && has_last_good_ && solve_inliers.size() >= 6 &&
        inliers.size() < solve_inliers.size()) {
      std::vector<cv::Point3d> consensus_object;
      std::vector<cv::Point2d> consensus_image;
      for (int i : solve_inliers) {
        consensus_object.push_back(solve_object[static_cast<size_t>(i)]);
        consensus_image.push_back(solve_image[static_cast<size_t>(i)]);
      }
      cv::Mat R_last(3, 3, CV_64F), t_last(3, 1, CV_64F), r_last;
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) R_last.at<double>(r, c) = last_good_pose_.R(r, c);
        t_last.at<double>(r) = last_good_pose_.t[r];
      }
      cv::Rodrigues(R_last, r_last);
      cv::solvePnPRefineLM(consensus_object, consensus_image, identity, cv::noArray(), r_last, t_last);
      std::vector<int> again = classify(r_last, t_last);
      if (again.size() > inliers.size()) {
        inliers = std::move(again);
        rvec = r_last;
        tvec = t_last;
      }
    }
  }
  // --- The landmarks near here, also those no track has shown for a while: they add to the pose and to the
  // decision whether it is lost.
  bool local_confirms = false;
  std::vector<LocalMatch> local_found;
  if (usesLocalMap() && camera_ && !frame.keypoints.empty()) {
    const auto local_start = std::chrono::steady_clock::now();
    refreshLocalMap(ids);
    local_confirms = refineWithLocalMap(frame, {ids, object, image, provisional, threshold}, &ok, &rvec, &tvec, &inliers,
                                        &local_found, &result);
    result.ms_local = since(local_start);
  }
  result.pnp_inliers = static_cast<int>(inliers.size());
  // Provisional points are expected to turn into outliers once the camera translates, so
  // they count when they agree with the pose but not against it when they do not.
  int provisional_total = 0, provisional_inliers = 0;
  for (bool p : provisional) provisional_total += p ? 1 : 0;
  for (int i : inliers) provisional_inliers += provisional[static_cast<size_t>(i)] ? 1 : 0;
  const int judged = static_cast<int>(ids.size()) - (provisional_total - provisional_inliers);
  const double ratio = judged > 0 ? static_cast<double>(inliers.size()) / judged : 0.0;
  bool failed = !ok || result.pnp_inliers < config_.min_pnp_inliers || ratio < config_.min_inlier_ratio;
  if (failed && ok && local_confirms && state_ == OdometryState::Tracking) {
    failed = false;
    result.local_saved = true;
  }
  // End of probation: the map must have explained the images well on average.
  if (!failed && state_ == OdometryState::Probation) {
    probation_ratio_sum_ += ratio;
    if (frames_since_init_ + 1 >= config_.probation_frames &&
        probation_ratio_sum_ / (frames_since_init_ + 1) < config_.probation_min_mean_inlier_ratio) {
      failed = true;
    }
  }
  Pose pose;
  if (ok) {
    cv::Mat R;
    cv::Rodrigues(rvec, R);
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) pose.R(r, c) = R.at<double>(r, c);
      pose.t[r] = tvec.at<double>(r);
    }
  }

  // How many inliers have a measured depth, and the share of those whose depth agrees with the pose.
  int with_depth = 0;
  const auto checkDepths = [&]() {
    int agreeing = 0;
    with_depth = 0;
    for (int i : inliers) {
      const double measured = sensor_depth[static_cast<size_t>(i)];
      if (measured <= 0.0 || provisional[static_cast<size_t>(i)]) continue;
      ++with_depth;
      const int64_t id = ids[static_cast<size_t>(i)];
      const Eigen::Vector3d& X = map_.at(id).position;
      if (depthAgrees(trackingCamera(id, pose).apply(X).z(), measured, cameraOfTrack(id))) ++agreeing;
    }
    result.depth_agreement = with_depth > 0 ? static_cast<double>(agreeing) / with_depth : 0.0;
  };

  // A few points, as on a white wall, can agree on a wrong pose. The wheels know better, if they were right so far.
  const bool contradicted = ok && state_ == OdometryState::Tracking &&
                            (failed || result.pnp_inliers < 2 * config_.min_pnp_inliers) &&
                            wheelsContradict(frame.timestamp_ns, pose);
  if (contradicted) failed = true;

  // RGB-D: many wrong tracks say little about a pose that enough others agree on
  // (docs/design/10_rgbd.md). A pose from a wrong consensus would jump.
  // When hardly any depth of the frame fits the pose, it only carries the tracking on: a keyframe
  // would bring its depths into the map.
  bool weak = false;
  if (failed && ok && !contradicted && rgbd_ && state_ == OdometryState::Tracking && has_last_good_ &&
      config_.reanchor_min_inliers > 0 && result.pnp_inliers >= config_.reanchor_min_inliers &&
      ratio >= config_.rgbd_min_inlier_ratio) {
    constexpr double kMaxSpeed = 2.0, kMaxTurnDeg = 360.0;   // hand-held, per second
    constexpr double kPoseNoise = 0.05, kPoseNoiseDeg = 2.0;  // of a pose from few, blurred points
    const double dt = std::max(static_cast<double>(frame.timestamp_ns - last_good_timestamp_ns_) * 1e-9, 1e-3);
    if ((pose.centerInA() - last_good_pose_.centerInA()).norm() <= kMaxSpeed * dt + kPoseNoise &&
        rotationAngleDeg(pose.R, last_good_pose_.R) <= kMaxTurnDeg * dt + kPoseNoiseDeg) {
      failed = false;
      constexpr double kMinDepthAgreement = 0.2;
      checkDepths();
      weak = result.depth_agreement < kMinDepthAgreement;
    }
  }

  // RGB-D: fast motion (blur, rolling shutter) can push the inlier ratio under the limit
  // while the pose is still right. The current frame's depths are an independent check of
  // that pose; if they confirm it, start a fresh map there instead of a new segment.
  if (failed && ok && !contradicted && rgbd_ && state_ == OdometryState::Tracking && config_.reanchor_min_inliers > 0 &&
      result.pnp_inliers >= config_.reanchor_min_inliers) {
    checkDepths();
    int frame_depths = 0;
    for (const auto& f : frame.features) frame_depths += (f.has_normalized && f.depth_m > 0.0f) ? 1 : 0;
    if (with_depth >= config_.reanchor_min_inliers &&
        result.depth_agreement >= config_.reanchor_min_depth_agreement && frame_depths >= init_min_features_) {
      // Tracks that contradict the pose are probably wrong in this frame: keep them out
      // of the new map (they get new points at the next keyframe if they recover).
      std::vector<bool> is_inlier(ids.size(), false);
      for (int i : inliers) is_inlier[static_cast<size_t>(i)] = true;
      std::unordered_set<int64_t> outliers;
      for (size_t i = 0; i < ids.size(); ++i) {
        if (!is_inlier[i]) outliers.insert(ids[i]);
      }
      if (usesLocalMap()) {
        std::unordered_set<int64_t> agreeing;
        for (int i : inliers) agreeing.insert(ids[static_cast<size_t>(i)]);
        retireWindow();
        seedFromDepth(frame, pose, outliers);
        resumePoints(agreeing);
      } else {
        seedFromDepth(frame, pose, outliers);
      }
      if (reuseEnabled()) updateLandmarks(frame, keyframes_.back(), &result);
      result.event = OdometryEvent::Reanchored;
      result.has_pose = true;
      result.cam_from_world = pose;
      result.ms_pnp = since(pnp_start);
      last_good_pose_ = pose;
      last_good_timestamp_ns_ = frame.timestamp_ns;
      return finish();
    }
  }

  // Monocular: under pure rotation or a fast turn the map runs out of points before new ones
  // can be triangulated, and tracking fails on the count while the remaining points still
  // agree on the pose. That pose is kept and a keyframe is inserted here at once, with
  // (provisional) points for every track, in the same window and scale. Only triangulated
  // points vouch for the pose: provisional ones (an assumed depth) agree with almost any
  // rotation, and a fast turn accepted on them puts the rest of the run off course.
  const int triangulated = static_cast<int>(ids.size()) - provisional_total;
  const int triangulated_inliers = result.pnp_inliers - provisional_inliers;
  if (failed && ok && rescue_possible && triangulated_inliers >= config_.mono_rescue_min_inliers &&
      triangulated_inliers >= config_.min_inlier_ratio * triangulated) {
    failed = false;
    result.event = OdometryEvent::Reanchored;
  }

  result.ms_pnp = since(pnp_start);
  if (failed && bridge(frame, contradicted, &result)) return finish();
  bridging_ = false;
  if (failed) {
    result.event = state_ == OdometryState::Probation ? OdometryEvent::InitializationRejected
                                                      : OdometryEvent::TrackingLost;
    // Monocular: the camera is still followed by its rotation, if the matches to the last
    // posed frame agree on one (docs/design/14_rotation_only.md).
    Pose rotated;
    int rotation_inliers = 0, rotation_matches = 0;
    const bool rotate = !rgbd_ && config_.rotation_only && last_posed_.valid &&
                        frame.timestamp_ns - last_posed_.timestamp_ns <= 200'000'000 &&
                        fitRotation(last_posed_, frame, &rotated, &rotation_inliers, &rotation_matches);
    const int segment_before = segment_;
    restart(true);
    // This frame becomes the reference of the next initialization.
    result.init = initializer_.addFrame(frame);
    if (rotate) {
      segment_ = segment_before;  // the same segment: the poses are in the same frame
      segment_pending_ = false;
      rotation_active_ = true;
      rotation_ref_ = posedFrame(frame, rotated);
      rotation_failed_frames_ = 0;
      result.has_pose = true;
      result.rotation_only = true;
      result.cam_from_world = rotated;
      result.pnp_inliers = rotation_inliers;
      result.pnp_correspondences = rotation_matches;
      has_last_good_ = true;
      last_good_pose_ = rotated;
      last_good_timestamp_ns_ = frame.timestamp_ns;
    }
    noteInitializerReference(result);
    return finish();
  }

  result.has_pose = true;
  result.cam_from_world = pose;

  // --- Map maintenance: drop persistent PnP outliers and points nobody needs any more.
  std::vector<bool> is_inlier(ids.size(), false);
  for (int i : inliers) is_inlier[static_cast<size_t>(i)] = true;
  std::vector<double> inlier_depths;
  for (size_t i = 0; i < ids.size(); ++i) {
    MapPoint& point = map_[ids[i]];
    if (is_inlier[i]) {
      ++point.observations;
      point.outlier_streak = 0;
      result.inlier_ids.push_back(ids[i]);
      inlier_depths.push_back(trackingCamera(ids[i], pose).apply(point.position).z());
    } else {
      // Unrefined landmarks miss the threshold now and then; only persistent outliers go.
      result.outlier_ids.push_back(ids[i]);
      if (++point.outlier_streak >= config_.max_outlier_streak) {
        map_.erase(ids[i]);
        if (ba_job_.valid()) removed_during_ba_.insert(ids[i]);
      }
    }
  }
  if (usesLocalMap() && !frame.keypoints.empty()) updateLocalMap(frame, pose, local_found, &result);
  pruneMap(alive);

  if (state_ == OdometryState::Probation && ++frames_since_init_ >= config_.probation_frames) {
    state_ = OdometryState::Tracking;
  }
  if (state_ == OdometryState::Tracking) {
    last_motion_ns_ = -1;
    if (has_last_good_ && last_good_timestamp_ns_ == last_frame_ns_) {
      last_motion_ = compose(pose, inverse(last_good_pose_));
      last_motion_ns_ = frame.timestamp_ns;
    }
    has_last_good_ = true;
    last_good_pose_ = pose;
    last_good_timestamp_ns_ = frame.timestamp_ns;
    last_good_depth_ = std::max(median(inlier_depths), 1e-6);
  }

  ++frames_since_keyframe_;
  const auto keyframe_start = std::chrono::steady_clock::now();
  rescue_keyframe_ = result.event == OdometryEvent::Reanchored;
  if (rescue_keyframe_ || (!weak && shouldInsertKeyframe(frame, pose, result.pnp_inliers))) {
    insertKeyframe(frame, pose, &result);
    rescue_keyframe_ = false;
    // The new keyframe is this frame; report its (possibly already optimized) pose.
    result.cam_from_world = keyframes_.back().cam_from_world;
    pruneMap(alive);
  } else {
    // Keyframes added while the previous optimization was running still need one.
    maybeStartBa(&result);
  }
  result.ms_keyframe = since(keyframe_start);
  return finish();
}

MotionPrior MonocularOdometry::motionPrior(int64_t timestamp_ns) const {
  MotionPrior prior;
  if (inertial_ && config_.imu_predict && last_frame_ns_ > 0 && timestamp_ns - last_frame_ns_ < 500'000'000 &&
      inertial_->angularVelocity(last_frame_ns_, timestamp_ns, &prior.angular_velocity)) {
    prior.valid = true;
    return prior;
  }
  Pose motion;
  const int64_t dt_ns = timestamp_ns - last_frame_ns_;
  if (wheels_ && config_.wheel_predict && last_frame_ns_ > 0 && dt_ns > 0 && dt_ns < 500'000'000 &&
      wheels_->motion(last_frame_ns_, timestamp_ns, &motion)) {
    prior.angular_velocity = angularVelocity(Eigen::Matrix3d::Identity(), motion.R.transpose(), static_cast<double>(dt_ns) * 1e-9);
    prior.valid = true;
    return prior;
  }
  return motion_prior_;
}

void MonocularOdometry::setImu(const ImuCalibration& imu) { inertial_.emplace(imu); }

void MonocularOdometry::addImu(const ImuSample& sample) {
  if (inertial_) inertial_->add(sample);
}

void MonocularOdometry::noteInertial(const OdometryResult& result) {
  if (!inertial_ || !rgbd_) return;  // a monocular map has no metric scale
  // Where the pose jumps, the motion before says nothing about the one after.
  if (!result.has_pose || result.event == OdometryEvent::Initialized || result.event == OdometryEvent::Relocalized ||
      result.aligned) {
    recent_poses_.clear();
    latest_pose_ = inertial_pose_ = RecentPose{};
    inertial_->invalidate();
  }
  // A pose on few points is not good enough to take a velocity from.
  if (!result.has_pose || result.inertial_only || result.wheels_only || result.reference_keyframe < 0 ||
      (result.event == OdometryEvent::None && result.pnp_inliers < 2 * config_.min_pnp_inliers)) {
    return;
  }
  latest_pose_ = {result.timestamp_ns, result.reference_keyframe, result.cam_from_reference};
  constexpr int64_t kEveryNs = 200'000'000;
  constexpr size_t kPoses = 12;
  if (!recent_poses_.empty() && result.timestamp_ns - recent_poses_.back().timestamp_ns < kEveryNs) return;
  recent_poses_.push_back(latest_pose_);
  if (recent_poses_.size() > kPoses) recent_poses_.pop_front();
  fitInertial(result.reference_keyframe);  // for the gyroscope's bias
}

bool MonocularOdometry::fitInertial(int64_t reference_keyframe) {
  Pose reference;
  if (!keyframePose(reference_keyframe, &reference)) return false;
  // In the frame of a keyframe: the map may be moved while the outcome is in use.
  std::vector<TimedPose> poses;
  const auto add = [&](const RecentPose& p) {
    Pose keyframe;
    if (!keyframePose(p.keyframe, &keyframe)) return;
    poses.push_back({p.timestamp_ns, compose(p.cam_from_keyframe, compose(keyframe, inverse(reference)))});
  };
  for (const RecentPose& p : recent_poses_) add(p);
  if (!recent_poses_.empty() && latest_pose_.timestamp_ns > recent_poses_.back().timestamp_ns) add(latest_pose_);
  if (!inertial_->fit(poses)) return false;
  inertial_pose_ = {latest_pose_.timestamp_ns, reference_keyframe, latest_pose_.cam_from_keyframe};
  return true;
}

namespace {

// Do the images and the wheels give the same motion?
bool sameMotion(const Pose& seen, const Pose& measured) {
  constexpr double kShare = 0.15, kMeters = 0.03, kDegrees = 2.0;
  const double way = seen.centerInA().norm(), turn = rotationAngleDeg(seen.R, Eigen::Matrix3d::Identity());
  return (seen.centerInA() - measured.centerInA()).norm() <= kMeters + kShare * way &&
         rotationAngleDeg(seen.R, measured.R) <= kDegrees + kShare * turn;
}

}  // namespace

// The wheels are trusted if they measured the same motion as the images over the last second.
void MonocularOdometry::noteWheels(const OdometryResult& result) {
  if (!wheels_ || !rgbd_) return;
  if (!result.has_pose || result.event == OdometryEvent::Initialized || result.event == OdometryEvent::Relocalized ||
      result.aligned) {
    wheel_checks_.clear();
    wheel_pose_ = RecentPose{};
    // Unless the wheels have just brought the tracking to this pose.
    if (carried_.timestamp_ns != result.timestamp_ns) carried_ = RecentPose{};
  }
  // Only what the images have seen since: the wheels would agree with themselves.
  if (result.inertial_only || result.wheels_only || carried_.timestamp_ns == result.timestamp_ns) wheel_checks_.clear();
  if (!result.has_pose || result.inertial_only || result.wheels_only || result.reference_keyframe < 0) return;
  constexpr int64_t kSpanNs = 1'000'000'000;
  const RecentPose latest{result.timestamp_ns, result.reference_keyframe, result.cam_from_reference};
  wheel_checks_.push_back(latest);
  while (wheel_checks_.size() > 1 && latest.timestamp_ns - wheel_checks_[1].timestamp_ns >= kSpanNs) wheel_checks_.pop_front();
  const RecentPose& before = wheel_checks_.front();
  Pose keyframe, measured;
  if (latest.timestamp_ns - before.timestamp_ns < kSpanNs / 2 || !keyframePose(before.keyframe, &keyframe) ||
      !wheels_->motion(before.timestamp_ns, latest.timestamp_ns, &measured)) {
    return;
  }
  const Pose seen = compose(result.cam_from_world, inverse(compose(before.cam_from_keyframe, keyframe)));
  if (sameMotion(seen, measured)) wheel_pose_ = latest;
}

// After the last pose that agreed with the wheels, they may have brought the tracking further already.
bool MonocularOdometry::wheelStart(int64_t timestamp_ns, RecentPose* start) const {
  constexpr int64_t kMaxAgeNs = 1'000'000'000;
  if (!wheels_ || !rgbd_ || config_.wheel_bridge_m <= 0.0) return false;
  *start = carried_.timestamp_ns > wheel_pose_.timestamp_ns ? carried_ : wheel_pose_;
  return start->timestamp_ns > 0 && timestamp_ns - start->timestamp_ns <= kMaxAgeNs;
}

bool MonocularOdometry::wheelsContradict(int64_t timestamp_ns, const Pose& cam_from_world) const {
  RecentPose start;
  Pose keyframe, measured;
  if (!wheelStart(timestamp_ns, &start) || !keyframePose(start.keyframe, &keyframe) ||
      !wheels_->motion(start.timestamp_ns, timestamp_ns, &measured)) {
    return false;
  }
  return !sameMotion(compose(cam_from_world, inverse(compose(start.cam_from_keyframe, keyframe))), measured);
}

// Goes on from the last pose that agreed with the wheels, image by image. The wheels measure the way well and the
// turn badly, the IMU the turn well: with both, each gives what it is good at.
bool MonocularOdometry::carryByWheels(int64_t timestamp_ns, Pose* cam_from_world) {
  Pose keyframe;
  if (!bridging_) {
    RecentPose start;
    if (!wheelStart(timestamp_ns, &start)) return false;
    // The way counts from the last pose that the images confirmed.
    const bool confirmed = start.timestamp_ns == wheel_pose_.timestamp_ns;
    if (confirmed) carried_m_ = 0.0;
    carried_ = start;
    // Fitted up to the last pose, which may be a later one than the wheels': then the wheels turn too.
    turn_by_imu_ = inertial_ && (!confirmed || (!recent_poses_.empty() && fitInertial(carried_.keyframe) &&
                                                inertial_pose_.timestamp_ns == carried_.timestamp_ns));
    on_wheels_ = wheels_->at(carried_.timestamp_ns, &carried_wheels_);
  }
  if (!on_wheels_ || !keyframePose(carried_.keyframe, &keyframe)) return false;
  Pose motion, now, by_imu;
  const bool turned = turn_by_imu_ &&
                      inertial_->predict({carried_.timestamp_ns, carried_.cam_from_keyframe}, timestamp_ns, &by_imu);
  wheels_missing_s_ = 0.0;
  if (!wheels_->motion(carried_.timestamp_ns, timestamp_ns, &motion) || !wheels_->at(timestamp_ns, &now)) {
    // Their poses are held up on the way: the IMU alone for the moment. carried_ stays, so that they take over
    // from there when they are back.
    wheels_missing_s_ = static_cast<double>(timestamp_ns - carried_.timestamp_ns) * 1e-9;
    if (!turned || wheels_missing_s_ > config_.imu_bridge_s) return false;
    *cam_from_world = compose(by_imu, keyframe);
    return true;
  }
  // From what was assumed before, not from what is known now of that time: a pose that came late corrects it.
  motion = compose(now, inverse(carried_wheels_));
  carried_wheels_ = now;
  const Eigen::Vector3d way = motion.centerInA();
  carried_m_ += way.norm();
  if (carried_m_ > config_.wheel_bridge_m) return false;
  if (turned) {
    motion.R = by_imu.R * carried_.cam_from_keyframe.R.transpose();
    motion.t = -motion.R * way;
  } else {
    turn_by_imu_ = false;
  }
  carried_.cam_from_keyframe = compose(motion, carried_.cam_from_keyframe);
  // Each step takes its rotation from the one before: without this, rounding grows from image to image.
  carried_.cam_from_keyframe.R = Eigen::Quaterniond(carried_.cam_from_keyframe.R).normalized().toRotationMatrix();
  carried_.timestamp_ns = timestamp_ns;
  *cam_from_world = compose(carried_.cam_from_keyframe, keyframe);
  return true;
}

bool MonocularOdometry::bridge(const TrackedFrame& frame, bool contradicted, OdometryResult* result) {
  if (!rgbd_ || state_ != OdometryState::Tracking) return false;
  Pose pose;
  double off_m = 0.0;  // that the pose may be off by now
  const bool by_wheels = carryByWheels(frame.timestamp_ns, &pose);
  if (!by_wheels) {
    if (!inertial_ || config_.imu_bridge_s <= 0.0 || (bridging_ && on_wheels_)) return false;
    on_wheels_ = false;
  }
  if (!by_wheels && !bridging_) {
    if (recent_poses_.empty() || keyframes_.empty()) return false;
    const int64_t reference = latest_pose_.keyframe;
    Pose keyframe;
    if (keyframePose(reference, &keyframe)) fitInertial(reference);
    // Where the last poses contradict the IMU (few points on a white wall), from the last one that did not.
    if (!inertial_->valid() || inertial_pose_.timestamp_ns == 0) return false;
    bridge_from_ = inertial_pose_;
  }
  const double seconds =
      static_cast<double>(frame.timestamp_ns - (by_wheels ? wheel_pose_ : bridge_from_).timestamp_ns) * 1e-9;
  Pose cam_from_keyframe, keyframe;
  ExpectedPose expected;
  if (by_wheels) {
    off_m = 0.1 + 0.05 * carried_m_ + 0.2 * wheels_missing_s_;
    expected.meters = 0.01 + 0.02 * carried_m_ + 0.015 * wheels_missing_s_ * wheels_missing_s_;
    expected.degrees = turn_by_imu_ ? 0.3 : 0.3 + 0.5 * carried_m_;
  } else if (seconds > config_.imu_bridge_s || !keyframePose(bridge_from_.keyframe, &keyframe) ||
      !inertial_->predict({bridge_from_.timestamp_ns, bridge_from_.cam_from_keyframe}, frame.timestamp_ns,
                          &cam_from_keyframe)) {
    return false;
  } else {
    pose = compose(cam_from_keyframe, keyframe);
    off_m = 0.1 + 0.2 * seconds;
    expected.meters = 0.02 + 0.015 * seconds * seconds;
    expected.degrees = 0.3 + 0.1 * seconds;
  }
  bridging_ = true;
  result->event = OdometryEvent::None;
  (by_wheels ? result->wheels_only : result->inertial_only) = true;

  int with_depth = 0;
  std::unordered_set<int64_t> wrong;
  for (const auto& f : frame.features) {
    if (contradicted && map_.count(f.id)) {
      wrong.insert(f.id);
    } else {
      with_depth += (f.has_normalized && f.depth_m > 0.0f) ? 1 : 0;
    }
  }
  if (with_depth >= init_min_features_) {
    result->event = OdometryEvent::Reanchored;
    result->inertial_only = result->wheels_only = false;
    // After a while the IMU is off by some centimeters: the old landmarks may tell where the camera is. What
    // they say has to be near, and counts for as much as there are of them.
    Pose found;
    int inliers = 0, matches = 0;
    expected.cam_from_old = pose;
    if (seconds > 0.5 && relocalize(frame, &found, &inliers, &matches, result, nullptr, &expected) &&
        (found.centerInA() - pose.centerInA()).norm() <= off_m &&
        rotationAngleDeg(found.R, pose.R) <= 5.0) {
      uncorrected_ = pose;
      pose = found;
      result->event = OdometryEvent::Relocalized;
    }
    seedFromDepth(frame, pose, wrong);
    if (by_wheels) carried_ = {frame.timestamp_ns, keyframes_.back().index, Pose{}};
    if (reuseEnabled()) updateLandmarks(frame, keyframes_.back(), result);
    bridging_ = false;
  }
  result->has_pose = true;
  result->cam_from_world = pose;
  has_last_good_ = true;
  last_good_pose_ = pose;
  last_good_timestamp_ns_ = frame.timestamp_ns;
  return true;
}

void MonocularOdometry::continuePose(OdometryResult* result) {
  const std::optional<Pose> uncorrected = std::exchange(uncorrected_, std::nullopt);
  if (!result->has_pose) return;
  // Both poses in the map as it is now: what has moved it in between moved both.
  Pose before = last_pose_.cam_from_reference, keyframe;
  bool known = last_pose_.valid && last_pose_.segment == result->segment;
  if (known && last_pose_.reference_keyframe >= 0) {
    known = keyframePose(last_pose_.reference_keyframe, &keyframe);
    if (known) before = compose(before, keyframe);
  }
  if (known) {
    const Pose motion = compose(uncorrected ? *uncorrected : result->cam_from_world, inverse(before));
    result->cam_from_odom = compose(motion, last_pose_.cam_from_odom);
    // A product of many rotations slowly stops being one.
    result->cam_from_odom.R = Eigen::Quaterniond(result->cam_from_odom.R).normalized().toRotationMatrix();
  } else {
    result->cam_from_odom = last_pose_.valid ? last_pose_.cam_from_odom : result->cam_from_world;
  }
  result->continuous = known;
  last_pose_ = {true, result->segment, result->reference_keyframe, result->cam_from_reference, result->cam_from_odom};
}

void MonocularOdometry::updateMotion(const OdometryResult& result) {
  if (!result.has_pose) {
    has_previous_pose_ = false;
    motion_prior_ = MotionPrior{};
    return;
  }
  const Eigen::Matrix3d R_wc = result.cam_from_world.R.transpose();
  const double dt = static_cast<double>(result.timestamp_ns - previous_pose_timestamp_ns_) * 1e-9;
  // Only consecutive frames give a usable rate; an initialization jumps over many frames.
  if (has_previous_pose_ && result.event != OdometryEvent::Initialized && dt > 0.0 && dt < 0.2) {
    motion_prior_.angular_velocity = angularVelocity(previous_R_wc_, R_wc, dt);
    motion_prior_.valid = true;
  } else {
    motion_prior_ = MotionPrior{};
  }
  has_previous_pose_ = true;
  previous_R_wc_ = R_wc;
  previous_pose_timestamp_ns_ = result.timestamp_ns;
}

void MonocularOdometry::pruneMap(const std::unordered_set<int64_t>& alive) {
  // A point whose track ended stays while a window keyframe still has an unused
  // observation of it, for the window optimization (provisional points never take part).
  std::unordered_map<int64_t, int64_t> newest_observation;
  for (const auto& kf : keyframes_) {
    for (const auto& entry : kf.observations) newest_observation[entry.first] = kf.index;
  }
  for (auto it = map_.begin(); it != map_.end();) {
    const auto seen = newest_observation.find(it->first);
    const bool keep = alive.count(it->first) ||
                      (!it->second.provisional && seen != newest_observation.end() &&
                       seen->second > it->second.marginalized_until);
    if (!keep) {
      if (ba_job_.valid()) removed_during_ba_.insert(it->first);
      if (usesLocalMap()) {
        const bool in_window = seen != newest_observation.end();
        if (in_window || views_.count(it->first)) {
          retirePoint(it->first, it->second, in_window ? seen->second : views_.at(it->first).back().keyframe);
        }
        looks_.erase(it->first);
      }
      views_.erase(it->first);
    }
    it = keep ? std::next(it) : map_.erase(it);
  }
  for (auto it = views_.begin(); it != views_.end();) it = map_.count(it->first) ? std::next(it) : views_.erase(it);
  limitRetired();
}

bool MonocularOdometry::mapRunningLow(int tracked, size_t features) const {
  return tracked < config_.provisional_trigger_points ||
         tracked < config_.provisional_trigger_ratio * static_cast<double>(features);
}

bool MonocularOdometry::shouldInsertKeyframe(const TrackedFrame& frame, const Pose& pose, int tracked) const {
  // The map is running low: a keyframe is the only place new (or provisional) points are
  // made, so do not wait for the usual spacing.
  if (frames_since_keyframe_ >= 1 && mapRunningLow(tracked, frame.features.size())) return true;
  if (frames_since_keyframe_ < config_.kf_min_frames) return false;
  if (frames_since_keyframe_ >= config_.kf_max_frames) return true;
  if (tracked < config_.kf_min_tracked_ratio * tracked_at_last_keyframe_) return true;

  // Baseline relative to the scene depth: enough to triangulate new points?
  std::vector<double> depths;
  for (const auto& entry : map_) depths.push_back(trackingCamera(entry.first, pose).apply(entry.second.position).z());
  const double depth = median(depths);
  if (depth <= 0.0 || keyframes_.empty()) return false;
  const double baseline =
      (pose.centerInA() - keyframes_.back().cam_from_world.centerInA()).norm();
  return baseline / depth >= config_.kf_min_baseline_ratio;
}

void MonocularOdometry::insertKeyframe(const TrackedFrame& frame, const Pose& pose, OdometryResult* result) {
  keyframes_.push_back(makeKeyframe(next_keyframe_index_++, frame, pose));
  result->keyframe_inserted = true;
  if (reuseEnabled()) updateLandmarks(frame, keyframes_.back(), result);
  triangulateNewPoints(keyframes_.back(), result);

  if (config_.ba.enable_ba) {
    maybeStartBa(result);
  } else {
    while (static_cast<int>(keyframes_.size()) > config_.max_keyframes) {
      retireKeyframe(keyframes_.front());
      fixed_keyframes_.erase(keyframes_.front().index);
      keyframes_.pop_front();
    }
  }
  frames_since_keyframe_ = 0;
  tracked_at_last_keyframe_ = 0;
  for (const auto& entry : keyframes_.back().observations) {
    if (map_.count(entry.first)) ++tracked_at_last_keyframe_;
  }
}

void MonocularOdometry::triangulateNewPoints(const Keyframe& current, OdometryResult* result) {

  // When the map is running out, tracks that cannot be triangulated get a provisional
  // point at the typical scene depth so that rotation-only motion keeps being tracked.
  int tracked = 0;
  std::vector<double> depths;
  for (const auto& entry : current.observations) {
    const auto it = map_.find(entry.first);
    if (it == map_.end()) continue;
    ++tracked;
    if (!it->second.provisional) depths.push_back(trackingCamera(entry.first, current.cam_from_world).apply(it->second.position).z());
  }
  const bool allow_provisional = rescue_keyframe_ || mapRunningLow(tracked, current.observations.size());
  const double typical_depth = depths.empty() ? 1.0 : std::max(median(depths), 1e-3);

  for (const auto& [id, in_current] : current.observations) {
    const auto existing = map_.find(id);
    const bool upgrade = existing != map_.end() && existing->second.provisional;
    if (existing != map_.end() && !upgrade) continue;
    const int camera = cameraOfTrack(id);
    const double max_error =
        config_.max_reprojection_px / (camera == 0 ? focal_px_ : rig_.cameras[static_cast<size_t>(camera)].focal_px);
    const Pose cam_from_world = trackingCamera(id, current.cam_from_world);
    const Pose world_from_current = inverse(cam_from_world);

    // RGB-D: a reliable sensor depth gives the point directly.
    const auto depth = current.depths.find(id);
    if (rgbd_ && depth != current.depths.end()) {
      MapPoint point;
      point.position = world_from_current.apply(fromDepth(in_current, depth->second));
      point.first_keyframe = current.index;
      point.observations = 1;
      map_[id] = point;
      if (upgrade) {
        ++result->upgraded_points;
      } else {
        ++result->new_points;
      }
      continue;
    }

    // The oldest keyframe that saw this track gives the widest baseline.
    const Keyframe* first = nullptr;
    for (const auto& kf : keyframes_) {
      if (kf.index == current.index) break;
      if (kf.observations.count(id)) {
        first = &kf;
        break;
      }
    }

    bool low_parallax = first == nullptr;
    if (first) {
      const Eigen::Vector2d& in_first = first->observations.at(id);
      const Pose first_from_world = trackingCamera(id, first->cam_from_world);
      const Pose current_from_first = compose(cam_from_world, inverse(first_from_world));
      low_parallax = rotationCompensatedParallaxDeg(in_first, in_current, current_from_first.R) <
                     config_.min_triangulation_parallax_deg;
      Eigen::Vector3d X;
      if (!low_parallax && triangulateDlt(in_first, in_current, current_from_first, &X)) {
        const Eigen::Vector3d Xc = current_from_first.apply(X);
        const bool good = X.z() > 0.0 && Xc.z() > 0.0 && (X.head<2>() / X.z() - in_first).norm() <= max_error &&
                          (Xc.head<2>() / Xc.z() - in_current).norm() <= max_error &&
                          parallaxDeg(X, current_from_first) >= config_.min_triangulation_parallax_deg;
        if (good) {
          MapPoint point;
          point.position = inverse(first_from_world).apply(X);
          point.first_keyframe = first->index;
          point.observations = 2;
          map_[id] = point;
          if (upgrade) {
            ++result->upgraded_points;
          } else {
            ++result->new_points;
          }
          continue;
        }
      }
    }
    // Only tracks without a usable baseline become provisional; a track that fails the
    // checks despite enough parallax is inconsistent and gets nothing.
    if (!upgrade && low_parallax && allow_provisional) {
      MapPoint point;
      point.position =
          world_from_current.apply(Eigen::Vector3d(in_current.x(), in_current.y(), 1.0) * typical_depth);
      point.first_keyframe = current.index;
      point.provisional = true;
      map_[id] = point;
      ++result->provisional_points;
    }
  }
}

void MonocularOdometry::KeyframeOrb::append(const KeyframeOrb& other) {
  keypoints.insert(keypoints.end(), other.keypoints.begin(), other.keypoints.end());
  normalized.insert(normalized.end(), other.normalized.begin(), other.normalized.end());
  valid.insert(valid.end(), other.valid.begin(), other.valid.end());
  depth.insert(depth.end(), other.depth.begin(), other.depth.end());
  camera.insert(camera.end(), other.camera.begin(), other.camera.end());
}

bool MonocularOdometry::poseAmongLandmarks(const std::vector<cv::Point3d>& object,
                                           const std::vector<cv::Point2d>& image, const std::vector<int>& cameras,
                                           double threshold_px, bool refine, size_t min_inliers, Pose* cam_from_world,
                                           std::vector<int>* inliers) const {
  if (!rig_.single()) {
    std::vector<RigMatch> matches;
    for (size_t i = 0; i < object.size(); ++i) {
      matches.push_back({{object[i].x, object[i].y, object[i].z}, {image[i].x, image[i].y}, cameras[i]});
    }
    RigPnpResult solved = solveRigPnp(matches, rig_, threshold_px, 300);
    *inliers = std::move(solved.inliers);
    *cam_from_world = solved.ref_from_world;
    return solved.found && inliers->size() >= min_inliers;
  }
  cv::Mat rvec, tvec;
  if (!solvePnPRansacSafe(object, image, 300, threshold_px / focal_px_, &rvec, &tvec, inliers) ||
      inliers->size() < min_inliers) {
    return false;
  }
  if (refine) {
    std::vector<cv::Point3d> inlier_object;
    std::vector<cv::Point2d> inlier_image;
    for (int i : *inliers) {
      inlier_object.push_back(object[static_cast<size_t>(i)]);
      inlier_image.push_back(image[static_cast<size_t>(i)]);
    }
    cv::solvePnPRefineLM(inlier_object, inlier_image, cv::Mat::eye(3, 3, CV_64F), cv::noArray(), rvec, tvec);
  }
  cv::Mat R;
  cv::Rodrigues(rvec, R);
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) cam_from_world->R(r, c) = R.at<double>(r, c);
    cam_from_world->t[r] = tvec.at<double>(r);
  }
  return true;
}

MonocularOdometry::KeyframeOrb MonocularOdometry::detectKeyframeOrb(const cv::Mat& gray, const cv::Mat& depth_m,
                                                                    int camera) const {
  KeyframeOrb orb;
  if (gray.empty()) return orb;
  const CameraModelPtr& model = camera == 0 ? camera_ : rig_imaging_[static_cast<size_t>(camera)].camera;
  const DepthSampler* sampler = camera == 0 ? depth_sampler_.get() : rig_samplers_[static_cast<size_t>(camera)].get();
  orb.keypoints = detectOrb(gray, config_.orb);
  for (const OrbKeypoint& k : orb.keypoints) {
    Eigen::Vector3d bearing;
    const bool ok = model->unproject(Eigen::Vector2d(k.pixel.x, k.pixel.y), &bearing) && bearing.z() > 1e-9;
    orb.valid.push_back(ok);
    orb.normalized.push_back(ok ? Eigen::Vector2d(bearing.head<2>() / bearing.z()) : Eigen::Vector2d::Zero());
    orb.depth.push_back(sampler && !depth_m.empty() ? sampler->sample(depth_m, k.pixel) : 0.0);
    orb.camera.push_back(static_cast<uint8_t>(camera));
  }
  return orb;
}

void MonocularOdometry::updateLandmarks(const TrackedFrame& frame, const Keyframe& kf, OdometryResult* result) {
  addControls(kf, result);  // needs the window, so it stays on this thread

  // One update at a time. Keyframes are about 0.1 s apart and an update takes about 20 ms,
  // so a keyframe that arrives while one is still running is rare; it is skipped.
  // Collected before the job is built: a finished update may carry an alignment that moves
  // the keyframes (kf included) and the map into the old segment's frame and scale.
  if (!config_.synchronous_ba && landmark_job_.valid() && !pollLandmarks(result, false)) {
    ++landmark_updates_skipped_;
    return;
  }
  if (globalBaWaits()) {  // it is served at the start of the next frame
    ++landmark_updates_skipped_;
    return;
  }

  LandmarkJob job;
  job.epoch = landmark_epoch_;
  job.gray = frame.gray;  // both images are fresh buffers per frame: sharing them is safe
  job.depth_m = frame.depth_m;
  job.cam_from_world = kf.cam_from_world;
  job.keyframe = kf.index;
  job.timestamp_ns = kf.timestamp_ns;
  if (othersMakeLandmarks() && !frame.other_cameras.empty()) {
    // The reference at every keyframe, the others by turns: the update has to be done by the next one.
    const size_t c = 1 + static_cast<size_t>(landmark_turn_++) % (rig_.cameras.size() - 1);
    if (c <= frame.other_cameras.size() && !frame.other_cameras[c - 1].gray.empty()) {
      LandmarkJob other;
      other.camera = static_cast<int>(c);
      other.gray = frame.other_cameras[c - 1].gray;
      other.depth_m = frame.other_cameras[c - 1].depth_m;
      other.cam_from_world = rig_.camFromWorld(other.camera, kf.cam_from_world);
      other.keyframe = kf.index;
      other.timestamp_ns = kf.timestamp_ns;
      for (const auto& entry : kf.observations) {
        if (cameraOfTrack(entry.first) != other.camera) continue;
        other.lo = other.lo.cwiseMin(entry.second);
        other.hi = other.hi.cwiseMax(entry.second);
      }
      job.others.push_back(std::move(other));
    }
  }
  for (const auto& entry : kf.observations) {
    if (cameraOfTrack(entry.first) != 0) continue;
    job.lo = job.lo.cwiseMin(entry.second);
    job.hi = job.hi.cwiseMax(entry.second);
    if (rgbd_) continue;
    const auto it = map_.find(entry.first);
    if (it == map_.end() || it->second.provisional) continue;
    const double z = kf.cam_from_world.apply(it->second.position).z();
    if (z > 0.0) job.tracked.emplace_back(entry.second, z);
  }
  job.look_for_place = rgbd_ && config_.loop_closure && config_.loop_by_place && !place_job_.valid() &&
                       kf.index >= loop_cooldown_until_ &&
                       kf.index - map_ranges_.front().first >= config_.loop_min_gap &&
                       (kf.index <= place_follow_until_ || kf.index % std::max(config_.loop_every, 1) == 0);
  if (config_.synchronous_ba) {
    reportLandmarks(runLandmarkJob(job), result);
    return;
  }
  // The worker owns inactive_, next_landmark_id_ and the landmark counts until collected.
  landmark_job_ = std::async(std::launch::async, [this, job = std::move(job)]() {
    const ScopedLowPriority low(config_.background_low_priority);
    return runLandmarkJob(job);
  });
}

bool MonocularOdometry::pollLandmarks(OdometryResult* result, bool wait) {
  if (!landmark_job_.valid()) return false;
  if (!wait && landmark_job_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return false;
  LandmarkResult done = landmark_job_.get();
  if (result) {
    reportLandmarks(std::move(done), result);
  } else {
    storeObservations(done.keyframe, done.observations);  // valid whatever happens to the map
  }
  return true;
}

void MonocularOdometry::reportLandmarks(LandmarkResult done, OdometryResult* result) {
  if (done.alignment.found && done.epoch == landmark_epoch_) {
    const Alignment& a = done.alignment;
    const bool current_moves =
        a.map < 0 || archive_[static_cast<size_t>(a.map)].ranges.front().first < map_ranges_.front().first;
    if (a.map >= 0) {
      mergeArchivedMap(a, result);
    } else {
      applyAlignment(a, result);
    }
    storeObservations(done.keyframe, a.observations);  // first, as for a loop below
    // The landmarks found by this update were made in the new segment's frame.
    for (FoundLandmark& f : done.found) {
      if (!current_moves) break;
      f.anchor.position = a.scale * (a.R * f.anchor.position) + a.t;
      f.anchor.information = a.R * f.anchor.information * a.R.transpose() / (a.scale * a.scale);
    }
  }
  if (done.loop.found && done.epoch == landmark_epoch_) {
    if (applyLoopClosure(done.loop, result)) {
      done.found.clear();  // anchors will be re-matched cleanly in the corrected frame
      // First, because the first observation of a landmark in a keyframe counts: the search with the
      // drifted pose may have put the same landmark on another keypoint.
      storeObservations(done.loop.current_keyframe, done.loop.observations);
    }
  }
  storeObservations(done.keyframe, done.observations);
  for (const FoundLandmark& f : done.found) {
    const auto kf = std::find_if(keyframes_.begin(), keyframes_.end(),
                                 [&](const Keyframe& k) { return k.index == f.keyframe; });
    if (kf == keyframes_.end()) continue;  // already left the window
    if (f.camera != 0 && kf->landmark_observations.count(f.id)) continue;  // the reference saw it too
    kf->landmark_observations[f.id] = f.observed;
    if (f.depth > 0.0) kf->landmark_depths[f.id] = f.depth;
    if (f.camera != 0) {
      kf->landmark_cameras[f.id] = f.camera;
    } else {
      kf->landmark_cameras.erase(f.id);
    }
    anchors_[f.id] = f.anchor;
    ++landmarks_anchored_;
  }
  if (done.place_search && done.epoch == landmark_epoch_ && done.place_search->map_version == map_version_) {
    if (config_.synchronous_ba) {
      searchPlace(done.place_search.get());
      applyPlaceSearch(*done.place_search, result);
    } else {
      place_job_ = std::async(std::launch::async, [this, search = std::move(done.place_search)]() mutable {
        const ScopedLowPriority low(config_.background_low_priority);
        searchPlace(search.get());
        return std::move(search);
      });
    }
  }
  result->reuse_ran = true;
  result->reuse_inactive = done.inactive;
  result->reuse_visible = done.visible;
  result->reuse_new_tracks = done.candidates;
  result->ms_reuse = done.ms;
  for (auto& m : done.matches) result->reuse_matches.push_back(std::move(m));
}

MonocularOdometry::KeyframeOrb MonocularOdometry::updateLandmarksOf(const LandmarkJob& job, LandmarkResult* out) {
  if (job.gray.empty()) return {};  // a black image: it neither shows landmarks nor says that they are gone
  const KeyframeOrb orb = detectKeyframeOrb(job.gray, job.depth_m, job.camera);
  std::vector<bool> matched(orb.keypoints.size(), false);
  std::vector<Eigen::Vector2d> projected;
  searchInactive(job, orb, &matched, &projected, out);

  // New landmarks from the keypoints with depth that matched none and do not sit on a
  // visible landmark (that one was there but its descriptor did not match this time).
  const double near = 3.0 / focalOf(job.camera);
  const auto cellOf = [near](double v) { return static_cast<int64_t>(std::floor(v / near)); };
  const auto key = [](int64_t cx, int64_t cy) { return cx * 1000003 + cy; };
  std::unordered_set<int64_t> occupied;
  for (const auto& n : projected) {
    for (int64_t dx = -1; dx <= 1; ++dx) {
      for (int64_t dy = -1; dy <= 1; ++dy) occupied.insert(key(cellOf(n.x()) + dx, cellOf(n.y()) + dy));
    }
  }
  // Without depth images a keypoint takes the depth of a tracked map point at the same corner.
  std::unordered_map<int64_t, std::vector<size_t>> tracked_cells;
  for (size_t t = 0; t < job.tracked.size(); ++t) {
    tracked_cells[key(cellOf(job.tracked[t].first.x()), cellOf(job.tracked[t].first.y()))].push_back(t);
  }
  const auto trackedDepth = [&](const Eigen::Vector2d& n) {
    constexpr double kSameCornerPx = 2.0;
    double best = kSameCornerPx / focalOf(job.camera), depth = 0.0;
    for (int64_t dx = -1; dx <= 1; ++dx) {
      for (int64_t dy = -1; dy <= 1; ++dy) {
        const auto bucket = tracked_cells.find(key(cellOf(n.x()) + dx, cellOf(n.y()) + dy));
        if (bucket == tracked_cells.end()) continue;
        for (size_t t : bucket->second) {
          const double d = (job.tracked[t].first - n).norm();
          if (d > best) continue;
          best = d;
          depth = job.tracked[t].second;
        }
      }
    }
    return depth;
  };

  const Pose world_from_cam = inverse(job.cam_from_world);
  const Eigen::Vector3d center = job.cam_from_world.centerInA();
  int created = 0;
  // A landmark for keypoint k at `in_camera`, sigma_z (m) along the line of sight.
  const auto addLandmark = [&](size_t k, const Eigen::Vector3d& in_camera, double sigma_z) {
    InactivePoint p;
    p.in_last_camera = in_camera;
    p.position = world_from_cam.apply(in_camera);
    // Information: 1 px across the line of sight, sigma_z along it, in pixel units like the
    // window optimization (camera axes, then rotated to the world).
    const double lateral = in_camera.z() / focalOf(job.camera);
    const Eigen::Vector3d inverse_variance(1.0 / (lateral * lateral), 1.0 / (lateral * lateral),
                                           1.0 / (sigma_z * sigma_z));
    p.information = world_from_cam.R * inverse_variance.asDiagonal() * job.cam_from_world.R;
    p.descriptor = orb.keypoints[k].descriptor;
    p.octave = orb.keypoints[k].octave;
    p.distance = (p.position - center).norm();
    p.normal = (p.position - center) / p.distance;
    p.created_keyframe = job.keyframe;
    p.last_keyframe = job.keyframe;
    p.last_timestamp_ns = job.timestamp_ns;
    if (keepObservations()) {
      out->observations.push_back(observation(next_landmark_id_, orb.normalized[k], orb.depth[k], job.camera));
    }
    inactive_[next_landmark_id_++] = p;
    ++created;
  };
  std::vector<bool> taken = matched;  // keypoints that are, or sit on, a landmark
  for (size_t k = 0; k < orb.keypoints.size() && created < config_.reuse_new_landmarks; ++k) {
    if (taken[k] || !orb.valid[k]) continue;
    const Eigen::Vector2d& n = orb.normalized[k];
    if (occupied.count(key(cellOf(n.x()), cellOf(n.y())))) {
      taken[k] = true;
      continue;
    }
    const bool sensor = orb.depth[k] > 0.0;
    const double z = sensor ? orb.depth[k] : (rgbd_ ? 0.0 : trackedDepth(n));
    if (z <= 0.0) continue;
    addLandmark(k, fromDepth(n, z),
                sensor ? depthSigma(z, job.camera) : config_.reuse_mono_depth_ratio * z);
    taken[k] = true;
  }
  if (!rgbd_) {
    triangulateKeypoints(job, orb, &taken, addLandmark, &created);
    pending_keypoints_ = {orb, taken, job.cam_from_world, job.keyframe};
  }
  reuse_counts_.created += created;
  return orb;
}

MonocularOdometry::LandmarkResult MonocularOdometry::runLandmarkJob(const LandmarkJob& job) {
  const auto start = std::chrono::steady_clock::now();
  LandmarkResult out;
  out.epoch = job.epoch;
  out.keyframe = job.keyframe;
  const KeyframeOrb reference = updateLandmarksOf(job, &out);
  KeyframeOrb orb = reference;
  for (const LandmarkJob& other : job.others) orb.append(updateLandmarksOf(other, &out));

  // A new landmark that is rarely found where it should be seen is not a repeatable feature
  // (docs/design/12_orb_keyframe_map.md §2 and its references). The test applies only while it is
  // new: an established landmark is kept through the keyframes that cannot see it well
  // (blur, a fast turn), which is when it matters that it is still there afterwards.
  constexpr int64_t kProbationKeyframes = 5;

  for (auto it = inactive_.begin(); it != inactive_.end();) {
    const InactivePoint& q = it->second;
    const bool cull =
        job.keyframe - q.created_keyframe <= kProbationKeyframes && q.visible >= 3 &&
        q.found < config_.reuse_cull_found_ratio * q.visible;
    if (cull) ++reuse_counts_.culled;
    it = cull ? inactive_.erase(it) : std::next(it);
  }

  // Over capacity (with some slack, so this does not run every keyframe): keep the
  // landmarks found most often when visible, then the most recent ones.
  const auto limit = static_cast<size_t>(std::max(config_.reuse_max_points, 0));
  if (inactive_.size() > limit + limit / 10) {
    std::vector<std::pair<double, int64_t>> score;  // (keep priority, id), lowest first
    for (const auto& [id, q] : inactive_) {
      score.emplace_back((q.found + 1.0) / (q.visible + 2.0) + 1e-9 * static_cast<double>(q.last_keyframe), id);
    }
    std::sort(score.begin(), score.end());
    for (size_t k = 0; k + limit < score.size(); ++k) inactive_.erase(score[k].second);
  }

  // Loop closure within the current map, on the keyframes that do not look for another map.
  // After a first candidate every keyframe is checked: a second one has to agree with it, and near
  // the inlier threshold most checks find nothing.
  const auto lookForLoop = [&]() {
    if (config_.loop_by_place) {
      if (job.look_for_place) out.place_search = collectPlaceSearch(job, orb);
      return;
    }
    const bool follow = !loop_candidates_.empty() &&
                        job.keyframe - loop_candidates_.back().keyframe <= kLoopFollowKeyframes;
    if (rgbd_ && config_.loop_closure && job.keyframe >= loop_cooldown_until_ &&
        job.keyframe - map_ranges_.front().first >= config_.loop_min_gap &&
        (follow || job.keyframe % std::max(config_.loop_every, 1) == 0)) {
      out.loop = detectLoop(job, reference);  // the old search, in the reference camera only
    }
  };
  if (archiveEnabled()) {
    ++align_keyframes_;
    // Only recent localizations: the current map drifts, older ones no longer agree.
    constexpr int64_t kRecentKeyframes = 30;
    // A map that was just recognized is compared at every keyframe until it is merged or not
    // recognized for this long: several localizations have to agree, and taking turns with many
    // maps they would come too far apart (or after the camera has left the place).
    constexpr int64_t kFollowKeyframes = 10;
    std::vector<size_t> compare;
    size_t followed = archive_.size();
    for (size_t m = 0; m < archive_.size(); ++m) {
      auto& localized = archive_[m].localized;
      localized.erase(std::remove_if(localized.begin(), localized.end(),
                                     [&](const LocalizedKeyframe& e) {
                                       return job.keyframe - e.keyframe > kRecentKeyframes;
                                     }),
                      localized.end());
      if (localized.empty() || job.keyframe - localized.back().keyframe > kFollowKeyframes) continue;
      if (followed == archive_.size() || localized.back().keyframe > archive_[followed].localized.back().keyframe) {
        followed = m;
      }
    }
    if (align_keyframes_ <= config_.align_max_keyframes) {  // the first keyframes try them all
      if (job.keyframe % std::max(config_.align_every, 1) == 0) {
        for (size_t m = 0; m < archive_.size(); ++m) compare.push_back(m);
      }
    } else if (!archive_.empty()) {
      // Then they take turns, also while one is followed: it may be the wrong one.
      const int every = std::max(config_.loop_every, 1);
      if (job.keyframe % every == (every > 1 ? 1 : 0)) {
        compare.push_back(static_cast<size_t>(archive_turn_++ % static_cast<int64_t>(archive_.size())));
      } else if (followed < archive_.size()) {
        compare.push_back(followed);
      }
    }
    for (size_t m : compare) {
      ArchivedMap& map = archive_[m];
      out.alignment = alignWithPrevious(job, orb, map.landmarks, &map.descriptors, &map.ids, &map.localized);
      out.alignment.map = static_cast<int>(m);
      if (out.alignment.found) break;
    }
    if (!out.alignment.found) lookForLoop();
    rememberLoopView(job, orb);
    out.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return out;
  }
  // The first keyframes of a new segment look for it among the previous segment's landmarks.
  if (!previous_landmarks_.empty()) {
    if (++align_keyframes_ > config_.align_max_keyframes) {
      previous_landmarks_.clear();
      previous_descriptors_ = cv::Mat();
      previous_ids_.clear();
      localized_.clear();
    } else if (align_keyframes_ % std::max(config_.align_every, 1) == 0) {
      out.alignment =
          alignWithPrevious(job, orb, previous_landmarks_, &previous_descriptors_, &previous_ids_, &localized_);
    }
  } else {
    lookForLoop();
  }
  rememberLoopView(job, orb);
  out.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  return out;
}

MonocularOdometry::Alignment MonocularOdometry::alignWithPrevious(
    const LandmarkJob& job, const KeyframeOrb& orb, const std::unordered_map<int64_t, InactivePoint>& old_landmarks,
    cv::Mat* old_descriptors, std::vector<int64_t>* old_ids, std::vector<LocalizedKeyframe>* localized) {
  Alignment found;
  if (old_descriptors->empty()) {
    *old_descriptors = cv::Mat(static_cast<int>(old_landmarks.size()), 32, CV_8U);
    old_ids->clear();
    int row = 0;
    for (const auto& [id, q] : old_landmarks) {
      std::memcpy(old_descriptors->ptr<uint8_t>(row++), q.descriptor.data(), 32);
      old_ids->push_back(id);
    }
  }

  // This keyframe's ORB keypoints against the old landmarks: nearest by descriptor, ratio test.
  cv::Mat query(0, 32, CV_8U);
  std::vector<size_t> keypoint_of;
  for (size_t k = 0; k < orb.keypoints.size(); ++k) {
    if (!orb.valid[k]) continue;
    query.push_back(cv::Mat(1, 32, CV_8U, const_cast<uint8_t*>(orb.keypoints[k].descriptor.data())));
    keypoint_of.push_back(k);
  }
  if (query.rows < config_.align_min_matches) return found;
  std::vector<std::vector<cv::DMatch>> nearest;
  cv::BFMatcher(cv::NORM_HAMMING).knnMatch(query, *old_descriptors, nearest, 2);
  std::vector<cv::Point3d> object;
  std::vector<cv::Point2d> image;
  std::vector<size_t> matched_kp;
  std::vector<int> cameras;
  std::vector<int64_t> matched_created, matched_id;
  for (const auto& k : nearest) {
    if (k.empty() || k[0].distance > config_.align_max_hamming) continue;
    if (k.size() > 1 && k[0].distance >= 0.8f * k[1].distance) continue;
    const int64_t id = (*old_ids)[static_cast<size_t>(k[0].trainIdx)];
    const InactivePoint& landmark = old_landmarks.at(id);
    const Eigen::Vector3d& X = landmark.position;
    const size_t kp_idx = keypoint_of[static_cast<size_t>(k[0].queryIdx)];
    const Eigen::Vector2d& n = orb.normalized[kp_idx];
    object.emplace_back(X.x(), X.y(), X.z());
    image.emplace_back(n.x(), n.y());
    matched_kp.push_back(kp_idx);
    cameras.push_back(orb.camera[kp_idx]);
    matched_created.push_back(landmark.created_keyframe);
    matched_id.push_back(id);
  }
  found.matches = static_cast<int>(object.size());
  if (found.matches < config_.align_min_matches) return found;

  std::vector<int> inliers;
  LocalizedKeyframe entry;
  if (!poseAmongLandmarks(object, image, cameras, config_.align_pnp_threshold_px, true,
                          static_cast<size_t>(std::max(config_.align_min_inliers, 0)), &entry.cam_from_old, &inliers)) {
    return found;
  }
  if (rgbd_) {
    int with_depth = 0, agreeing = 0;
    for (int i : inliers) {
      const double z_meas = orb.depth[matched_kp[static_cast<size_t>(i)]];
      if (z_meas <= 0.0) continue;
      ++with_depth;
      const Eigen::Vector3d X(object[static_cast<size_t>(i)].x, object[static_cast<size_t>(i)].y,
                              object[static_cast<size_t>(i)].z);
      const int camera = cameras[static_cast<size_t>(i)];
      if (depthAgrees(rig_.camFromWorld(camera, entry.cam_from_old).apply(X).z(), z_meas, camera)) ++agreeing;
    }
    if (with_depth < config_.align_min_inliers / 2 || agreeing < 0.6 * with_depth) return found;
  }
  entry.cam_from_new = job.cam_from_world;
  entry.keyframe = job.keyframe;
  found.inliers = static_cast<int>(inliers.size());
  localized->push_back(entry);
  if (localized->size() > 40) localized->erase(localized->begin());
  const size_t min_localized = 3;
  if (localized->size() < min_localized) return found;

  // The rotation R (new -> old) between the frames: R_co * R = R_cn => R = R_co^T * R_cn.
  std::vector<Eigen::Matrix3d> rotations;
  for (const auto& e : *localized) rotations.push_back(e.cam_from_old.R.transpose() * e.cam_from_new.R);
  constexpr double kRotationToleranceDeg = 3.0;
  size_t best_index = 0;
  int best_votes = -1;
  for (size_t i = 0; i < rotations.size(); ++i) {
    int votes = 0;
    for (const auto& other : rotations) votes += rotationAngleDeg(rotations[i], other) <= kRotationToleranceDeg ? 1 : 0;
    if (votes > best_votes) {
      best_votes = votes;
      best_index = i;
    }
  }
  std::vector<size_t> agree;
  for (size_t i = 0; i < rotations.size(); ++i) {
    if (rotationAngleDeg(rotations[best_index], rotations[i]) <= kRotationToleranceDeg) agree.push_back(i);
  }
  if (agree.size() < min_localized) return found;
  Eigen::Vector3d mean_rotation = Eigen::Vector3d::Zero();  // mean rotation vector about the best one
  for (size_t i : agree) mean_rotation += logSO3(rotations[best_index].transpose() * rotations[i]);
  Eigen::Matrix3d R = rotations[best_index] * expSO3(mean_rotation / static_cast<double>(agree.size()));

  double scale = 1.0;
  std::vector<double> distances;
  for (const auto& e : inactive_) distances.push_back(e.second.distance);
  if (!rgbd_) {
    // The scale: the distances between the keyframes' centers, in the old map over in the new
    // segment, for the pairs far enough apart to measure.
    const double min_baseline = config_.align_min_baseline_ratio * median(distances);
    std::vector<double> ratios;
    for (size_t a = 0; a < agree.size(); ++a) {
      for (size_t b = a + 1; b < agree.size(); ++b) {
        const LocalizedKeyframe& x = (*localized)[agree[a]];
        const LocalizedKeyframe& y = (*localized)[agree[b]];
        const double new_distance = (x.cam_from_new.centerInA() - y.cam_from_new.centerInA()).norm();
        if (new_distance < min_baseline) continue;
        ratios.push_back((x.cam_from_old.centerInA() - y.cam_from_old.centerInA()).norm() / new_distance);
      }
    }
    if (ratios.size() < 3) return found;
    scale = median(ratios);
    int consistent = 0;
    for (double r : ratios) consistent += (r > scale / 1.2 && r < scale * 1.2) ? 1 : 0;
    if (consistent < 0.7 * static_cast<double>(ratios.size()) || scale < 0.3 || scale > 3.3) return found;
  }

  // The position: the centers must map onto each other.
  Eigen::Vector3d t = Eigen::Vector3d::Zero();
  for (size_t i : agree) {
    t += (*localized)[i].cam_from_old.centerInA() - scale * (R * (*localized)[i].cam_from_new.centerInA());
  }
  t /= static_cast<double>(agree.size());
  double worst = 0.0;
  for (size_t i : agree) {
    worst = std::max(worst, ((*localized)[i].cam_from_old.centerInA() -
                             (scale * (R * (*localized)[i].cam_from_new.centerInA()) + t)).norm());
  }
  const double max_translation_err = rgbd_ ? 0.10 : 0.5 * median(distances) * scale;
  if (worst > max_translation_err) return found;  // not one rigid motion
  // The matches of one keyframe fit a few decimeters off as well where a pattern repeats or most of what is seen is
  // new. The place that explains the most in the last keyframes together counts, if it is clearly the best.
  if (rgbd_ && config_.align_min_support_ratio > 0.0) {
    std::vector<LoopLandmark> landmarks;
    landmarks.reserve(old_landmarks.size());
    for (const auto& [id, q] : old_landmarks) landmarks.push_back({id, q.position, &q.descriptor, q.created_keyframe});
    // old_from_new, applied to this keyframe.
    const Pose cam_from_old{job.cam_from_world.R * R.transpose(), job.cam_from_world.t - job.cam_from_world.R * R.transpose() * t};
    const PlaceFit fit = checkPlace(loopView(job.keyframe, job.cam_from_world, orb), loop_views_, landmarks, cam_from_old, placeConfig());
    if (fit.support < config_.align_min_inliers || fit.support <= config_.align_min_support_ratio * fit.rival) return found;
    entry.cam_from_old = fit.cam_from_old;
    R = fit.cam_from_old.R.transpose() * job.cam_from_world.R;
    t = fit.cam_from_old.centerInA() - R * job.cam_from_world.centerInA();
    // Only the matches that belong to this place tie the keyframe to the old map.
    inliers.erase(std::remove_if(inliers.begin(), inliers.end(), [&](int i) {
      const auto m = static_cast<size_t>(i);
      const int camera = cameras[m];
      const Eigen::Vector3d X = rig_.camFromWorld(camera, fit.cam_from_old).apply({object[m].x, object[m].y, object[m].z});
      const double focal = camera == 0 ? focal_px_ : rig_.cameras[static_cast<size_t>(camera)].focal_px;
      return X.z() <= 0.0 || focal * std::hypot(X.x() / X.z() - image[m].x, X.y() / X.z() - image[m].y) > config_.align_pnp_threshold_px;
    }), inliers.end());
    constexpr size_t kMinTied = 5;
    if (inliers.size() < kMinTied) return found;
  }
  found.found = true;
  // The old keyframe that made most of the landmarks found now: the two are tied in the pose graph.
  std::unordered_map<int64_t, int> votes;
  for (int i : inliers) ++votes[matched_created[static_cast<size_t>(i)]];
  int most = 0;
  for (const auto& [keyframe, count] : votes) {
    if (count <= most) continue;
    most = count;
    found.target_keyframe = keyframe;
  }
  found.current_keyframe = job.keyframe;
  found.cam_from_old = entry.cam_from_old;
  if (keepObservations()) {
    for (int i : inliers) {
      const size_t kp = matched_kp[static_cast<size_t>(i)];
      found.observations.push_back(observation(matched_id[static_cast<size_t>(i)], orb.normalized[kp], orb.depth[kp], orb.camera[kp]));
    }
  }
  found.scale = scale;
  found.R = R;
  found.t = t;

  // The new segment's landmarks of points the old map already has: once both maps are in one
  // frame they would be two landmarks of one point with near-equal descriptors, and the ratio
  // test of the later searches would reject both. The old landmark keeps the point. Same point:
  // within 5% of its viewing distance after the alignment and a descriptor that matches.
  // Runs once per aligned segment on the worker, which owns inactive_ here.
  constexpr double kSamePointRatio = 0.05;
  std::vector<std::pair<double, const InactivePoint*>> by_x;  // both maps can hold 20000 landmarks
  by_x.reserve(old_landmarks.size());
  for (const auto& entry : old_landmarks) by_x.emplace_back(entry.second.position.x(), &entry.second);
  std::sort(by_x.begin(), by_x.end(), [](const auto& l, const auto& r) { return l.first < r.first; });
  for (const auto& [id, q] : inactive_) {
    const Eigen::Vector3d x = scale * (R * q.position) + t;
    const double radius = kSamePointRatio * scale * q.distance;
    const double radius2 = radius * radius;
    auto it = std::lower_bound(by_x.begin(), by_x.end(), x.x() - radius,
                               [](const auto& e, double value) { return e.first < value; });
    for (; it != by_x.end() && it->first <= x.x() + radius; ++it) {
      if ((it->second->position - x).squaredNorm() > radius2) continue;
      if (hammingDistance(q.descriptor, it->second->descriptor) > config_.reuse_max_hamming) continue;
      found.new_ids.push_back(id);
      break;
    }
  }
  return found;
}

bool MonocularOdometry::alignByTracks(Alignment* out, int* pairs) const {
  std::vector<Eigen::Vector3d> from, to;  // the new map's points, the same points in the lost map
  for (const auto& [id, point] : map_) {
    if (point.provisional) continue;
    const auto old = lost_points_.find(id);
    if (old == lost_points_.end()) continue;
    from.push_back(point.position);
    to.push_back(old->second);
  }
  *pairs = static_cast<int>(from.size());
  if (*pairs < config_.align_tracks_min) return false;

  // How far apart the old points are sets the inlier threshold.
  Eigen::Vector3d middle;
  for (int axis = 0; axis < 3; ++axis) {
    std::vector<double> values;
    for (const auto& x : to) values.push_back(x[axis]);
    middle[axis] = median(values);
  }
  std::vector<double> spread;
  for (const auto& x : to) spread.push_back((x - middle).norm());
  const double threshold = config_.align_tracks_threshold_ratio * median(spread);
  if (threshold <= 0.0) return false;

  const auto fit = [&](const std::vector<size_t>& use, double* scale, Eigen::Matrix3d* R, Eigen::Vector3d* t) {
    Eigen::Matrix3Xd src(3, static_cast<Eigen::Index>(use.size()));
    Eigen::Matrix3Xd dst(3, static_cast<Eigen::Index>(use.size()));
    for (size_t k = 0; k < use.size(); ++k) {
      src.col(static_cast<Eigen::Index>(k)) = from[use[k]];
      dst.col(static_cast<Eigen::Index>(k)) = to[use[k]];
    }
    const Eigen::Matrix4d T = Eigen::umeyama(src, dst, true);
    *scale = T.block<3, 1>(0, 0).norm();
    if (!std::isfinite(*scale) || *scale < 0.2 || *scale > 5.0) return false;
    *R = T.topLeftCorner<3, 3>() / *scale;
    *t = T.topRightCorner<3, 1>();
    return true;
  };
  const auto inliersOf = [&](double scale, const Eigen::Matrix3d& R, const Eigen::Vector3d& t) {
    std::vector<size_t> inliers;
    for (size_t i = 0; i < from.size(); ++i) {
      if ((scale * (R * from[i]) + t - to[i]).norm() <= threshold) inliers.push_back(i);
    }
    return inliers;
  };

  std::mt19937 rng(11);
  std::uniform_int_distribution<size_t> pick(0, from.size() - 1);
  std::vector<size_t> best;
  for (int it = 0; it < 500; ++it) {
    const size_t a = pick(rng), b = pick(rng), c = pick(rng);
    if (a == b || b == c || a == c) continue;
    double scale;
    Eigen::Matrix3d R;
    Eigen::Vector3d t;
    if (!fit({a, b, c}, &scale, &R, &t)) continue;
    std::vector<size_t> inliers = inliersOf(scale, R, t);
    if (inliers.size() > best.size()) best = std::move(inliers);
  }
  double scale = 1.0;
  Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
  Eigen::Vector3d t = Eigen::Vector3d::Zero();
  for (int pass = 0; pass < 3 && best.size() >= 3; ++pass) {
    if (!fit(best, &scale, &R, &t)) return false;
    best = inliersOf(scale, R, t);
  }
  if (static_cast<int>(best.size()) < config_.align_tracks_min || best.size() < 0.6 * from.size()) return false;
  out->found = true;
  out->scale = scale;
  out->R = R;
  out->t = t;
  out->inliers = static_cast<int>(best.size());
  out->matches = *pairs;
  return true;
}

void MonocularOdometry::moveNewMap(const Alignment& a) {
  for (auto& kf : keyframes_) {
    const Eigen::Matrix3d rotation = kf.cam_from_world.R * a.R.transpose();
    kf.cam_from_world.t = -rotation * a.t + a.scale * kf.cam_from_world.t;
    kf.cam_from_world.R = rotation;
  }
  for (auto& entry : map_) entry.second.position = a.scale * (a.R * entry.second.position) + a.t;
}

void MonocularOdometry::mergeArchivedMap(const Alignment& a, OdometryResult* result) {
  ArchivedMap old = std::move(archive_[static_cast<size_t>(a.map)]);
  archive_.erase(archive_.begin() + a.map);
  // The older map keeps its frame. If that is the current one (it was merged with an older map
  // before), the archived one moves, and nothing that tracking uses changes.
  if (old.ranges.front().first < map_ranges_.front().first) {
    previous_landmarks_ = std::move(old.landmarks);
    applyAlignment(a, result);
  } else {
    const Eigen::Matrix3d R = a.R.transpose();  // X_current = R X_old + t
    const Eigen::Vector3d t = -(R * a.t);
    for (auto& [index, pose] : retired_keyframes_) {
      for (const KeyframeRange& r : old.ranges) {
        if (index < r.first || index > r.last) continue;
        pose.R = pose.R * R.transpose();
        pose.t = pose.t - pose.R * t;
        break;
      }
    }
    restartGlobalBa(a.current_keyframe + kGlobalBaDelay);
    for (int64_t id : a.new_ids) inactive_.erase(id);
    for (auto& [id, q] : old.landmarks) {
      q.position = R * q.position + t;
      q.information = R * q.information * R.transpose();
      q.normal = R * q.normal;
      inactive_[id] = q;
    }
    result->aligned = true;
    result->align_scale = 1.0;
    result->align_inliers = a.inliers;
    result->align_matches = a.matches;
  }
  map_ranges_.insert(map_ranges_.end(), old.ranges.begin(), old.ranges.end());
  std::sort(map_ranges_.begin(), map_ranges_.end(),
            [](const KeyframeRange& x, const KeyframeRange& y) { return x.first < y.first; });
  for (ArchivedMap& m : archive_) m.localized.clear();  // their keyframes have moved
  loop_candidates_.clear();
  loop_views_.clear();
  ++map_version_;
  loop_cooldown_until_ = a.current_keyframe + std::max(config_.loop_min_gap / 2, 10);
  // The match that joined the maps holds them together in later pose graphs.
  Pose target;
  if (a.target_keyframe >= 0 && keyframePose(a.target_keyframe, &target)) {
    // cam_from_old and `target` are both in the older frame if the current map moved into it;
    // otherwise `target` has moved with the archived map: take the match there too.
    Pose current = a.cam_from_old;
    if (map_ranges_.front().first < old.ranges.front().first) {
      const Eigen::Matrix3d R = a.R.transpose();
      const Eigen::Vector3d t = -(R * a.t);
      current.R = a.cam_from_old.R * R.transpose();
      current.t = a.cam_from_old.t - current.R * t;
    }
    loop_edges_.push_back({a.target_keyframe, a.current_keyframe, compose(current, inverse(target)), 200.0, 200.0, true});
  }
}

void MonocularOdometry::applyAlignment(const Alignment& a, OdometryResult* result) {
  restartGlobalBa(a.current_keyframe + kGlobalBaDelay);
  loop_views_.clear();
  ++map_version_;
  // A running optimization has the old poses; its result is merged first, then moved too. The
  // marginalization prior refers to the old coordinates and is dropped.
  BaStats merged;
  pollBa(&merged, true);
  optimizer_.reset();
  const double s = a.scale;
  const Eigen::Matrix3d& R = a.R;
  const Eigen::Vector3d& t = a.t;
  const auto movePose = [&](Pose* p) {
    const Eigen::Matrix3d rotation = p->R * R.transpose();
    p->t = -rotation * t + s * p->t;
    p->R = rotation;
  };
  const auto movePoint = [&](Eigen::Vector3d* x) { *x = s * (R * *x) + t; };
  const auto moveInformation = [&](Eigen::Matrix3d* info) { *info = R * *info * R.transpose() / (s * s); };

  for (auto& kf : keyframes_) movePose(&kf.cam_from_world);
  for (auto& [index, pose] : retired_keyframes_) {
    if (archiveEnabled() ? inCurrentMap(index) : index >= segment_first_keyframe_) movePose(&pose);
  }
  for (auto& entry : map_) {
    movePoint(&entry.second.position);
    moveInformation(&entry.second.information);
  }
  for (auto& entry : anchors_) {
    movePoint(&entry.second.position);
    moveInformation(&entry.second.information);
  }
  const std::unordered_set<int64_t> duplicates(a.new_ids.begin(), a.new_ids.end());
  for (auto it = inactive_.begin(); it != inactive_.end();) {
    if (duplicates.count(it->first)) {  // the old landmark of the same point replaces it
      it = inactive_.erase(it);
      continue;
    }
    InactivePoint& q = it->second;
    movePoint(&q.position);
    moveInformation(&q.information);
    q.in_last_camera *= s;
    q.distance *= s;
    q.normal = R * q.normal;
    ++it;
  }
  for (auto& entry : previous_landmarks_) inactive_[entry.first] = entry.second;
  previous_landmarks_.clear();
  if (pending_keypoints_.keyframe >= 0) movePose(&pending_keypoints_.cam_from_world);
  if (has_last_good_) {
    movePose(&last_good_pose_);
    last_good_depth_ *= s;
  }
  if (last_posed_.valid) movePose(&last_posed_.cam_from_world);
  previous_R_wc_ = R * previous_R_wc_;

  result->aligned = true;
  result->align_scale = s;
  result->align_inliers = a.inliers;
  result->align_matches = a.matches;
}

MonocularOdometry::LoopDetection MonocularOdometry::detectLoop(const LandmarkJob& job, const KeyframeOrb& orb) {
  LoopDetection detected;
  // Loops with fewer matches than this to choose from have not been seen; searching them anyway only
  // keeps the worker busy, and a late landmark update can cost the track on blurred frames.
  const int min_matches = std::max(config_.loop_min_inliers, 25);
  const int64_t cutoff = job.keyframe - config_.loop_min_gap;
  const Eigen::Vector3d cam_center = job.cam_from_world.centerInA();
  constexpr double kMaxLoopLandmarkDistM = 6.0;
  std::vector<int64_t> old_ids;
  old_ids.reserve(inactive_.size());
  for (const auto& [id, q] : inactive_) {
    if (inCurrentMap(q.created_keyframe) && q.created_keyframe <= cutoff &&
        (q.position - cam_center).norm() <= kMaxLoopLandmarkDistM) {
      old_ids.push_back(id);
    }
  }
  if (static_cast<int>(old_ids.size()) < min_matches) return detected;

  cv::Mat old_desc(static_cast<int>(old_ids.size()), 32, CV_8U);
  for (size_t i = 0; i < old_ids.size(); ++i) {
    std::memcpy(old_desc.ptr<uint8_t>(static_cast<int>(i)), inactive_.at(old_ids[i]).descriptor.data(), 32);
  }
  cv::Mat query(0, 32, CV_8U);
  std::vector<size_t> keypoint_of;
  for (size_t k = 0; k < orb.keypoints.size(); ++k) {
    if (!orb.valid[k]) continue;
    query.push_back(cv::Mat(1, 32, CV_8U, const_cast<uint8_t*>(orb.keypoints[k].descriptor.data())));
    keypoint_of.push_back(k);
  }
  if (query.rows < min_matches) return detected;

  std::vector<std::vector<cv::DMatch>> nearest;
  cv::BFMatcher(cv::NORM_HAMMING).knnMatch(query, old_desc, nearest, 2);
  std::vector<cv::Point3d> object;
  std::vector<cv::Point2d> image;
  std::vector<size_t> matched_kp;
  std::vector<int64_t> matched_kf, matched_id;
  for (const auto& k : nearest) {
    if (k.empty() || k[0].distance > config_.align_max_hamming) continue;
    if (k.size() > 1 && k[0].distance >= 0.8f * k[1].distance) continue;
    const InactivePoint& lm = inactive_.at(old_ids[static_cast<size_t>(k[0].trainIdx)]);
    const size_t kp_idx = keypoint_of[static_cast<size_t>(k[0].queryIdx)];
    const Eigen::Vector2d& n = orb.normalized[kp_idx];
    object.emplace_back(lm.position.x(), lm.position.y(), lm.position.z());
    image.emplace_back(n.x(), n.y());
    matched_kp.push_back(kp_idx);
    matched_kf.push_back(lm.created_keyframe);
    matched_id.push_back(old_ids[static_cast<size_t>(k[0].trainIdx)]);
  }
  // What the current pose explains (the places just passed) is no evidence of drift.
  constexpr double kExplainedPx = 10.0;
  const std::vector<size_t> evidence =
      unexplainedMatches(object, image, job.cam_from_world, kExplainedPx / focal_px_);
  for (size_t i = 0; i < evidence.size(); ++i) {
    object[i] = object[evidence[i]];
    image[i] = image[evidence[i]];
    matched_kp[i] = matched_kp[evidence[i]];
    matched_kf[i] = matched_kf[evidence[i]];
    matched_id[i] = matched_id[evidence[i]];
  }
  object.resize(evidence.size());
  image.resize(evidence.size());
  matched_kp.resize(evidence.size());
  matched_kf.resize(evidence.size());
  if (static_cast<int>(object.size()) < min_matches) return detected;

  cv::Mat rvec, tvec;
  std::vector<int> inliers;
  if (!solvePnPRansacSafe(object, image, 300, config_.pnp_threshold_px / focal_px_, &rvec, &tvec, &inliers) ||
      static_cast<int>(inliers.size()) < config_.loop_min_inliers) {
    return detected;
  }
  std::vector<cv::Point3d> inlier_obj;
  std::vector<cv::Point2d> inlier_img;
  for (int i : inliers) {
    inlier_obj.push_back(object[static_cast<size_t>(i)]);
    inlier_img.push_back(image[static_cast<size_t>(i)]);
  }
  cv::solvePnPRefineLM(inlier_obj, inlier_img, cv::Mat::eye(3, 3, CV_64F), cv::noArray(), rvec, tvec);
  cv::Mat R_mat;
  cv::Rodrigues(rvec, R_mat);
  Pose cam_from_old;
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) cam_from_old.R(r, c) = R_mat.at<double>(r, c);
    cam_from_old.t[r] = tvec.at<double>(r);
  }

  int with_depth = 0, agreeing = 0;
  std::unordered_map<int64_t, int> kf_votes;
  for (int i : inliers) {
    ++kf_votes[matched_kf[static_cast<size_t>(i)]];
    const double z_meas = orb.depth[matched_kp[static_cast<size_t>(i)]];
    if (z_meas <= 0.0) continue;
    ++with_depth;
    const Eigen::Vector3d X(object[static_cast<size_t>(i)].x, object[static_cast<size_t>(i)].y,
                            object[static_cast<size_t>(i)].z);
    if (depthAgrees(cam_from_old.apply(X).z(), z_meas)) ++agreeing;
  }
  if (with_depth < config_.loop_min_inliers / 2 || agreeing < 0.6 * with_depth) return detected;

  int64_t target_kf = -1;
  int best_votes = 0;
  for (const auto& [kf_id, count] : kf_votes) {
    if (count > best_votes) {
      best_votes = count;
      target_kf = kf_id;
    }
  }
  if (target_kf < 0) return detected;

  const Eigen::Matrix3d R_corr = cam_from_old.R.transpose() * job.cam_from_world.R;
  const Eigen::Vector3d t_corr = cam_from_old.centerInA() - R_corr * job.cam_from_world.centerInA();
  const double shift_m = (cam_from_old.centerInA() - job.cam_from_world.centerInA()).norm();
  if (shift_m < config_.loop_min_shift_m) return detected;

  LoopCandidate cand;
  cand.keyframe = job.keyframe;
  cand.target_keyframe = target_kf;
  cand.cam_from_old = cam_from_old;
  cand.R_corr = R_corr;
  cand.t_corr = t_corr;
  cand.inliers = static_cast<int>(inliers.size());
  cand.shift_m = shift_m;
  loop_candidates_.push_back(cand);
  if (loop_candidates_.size() > 10) loop_candidates_.erase(loop_candidates_.begin());

  // Require temporal consistency: another recent detection must predict the current camera
  // center within 10 cm and agree on rotation within 3 deg (avoiding origin lever-arm error).
  constexpr double kLoopRotTolDeg = 3.0;
  constexpr double kLoopTransTolM = 0.10;
  bool verified = false;
  for (size_t i = 0; i + 1 < loop_candidates_.size(); ++i) {
    const LoopCandidate& prev = loop_candidates_[i];
    if (job.keyframe - prev.keyframe > kLoopFollowKeyframes) continue;
    const Eigen::Vector3d pred_center = prev.R_corr * cam_center + prev.t_corr;
    if (rotationAngleDeg(prev.R_corr, cand.R_corr) <= kLoopRotTolDeg &&
        (pred_center - cam_from_old.centerInA()).norm() <= kLoopTransTolM) {
      verified = true;
      break;
    }
  }
  if (!verified) return detected;

  detected.found = true;
  detected.current_keyframe = job.keyframe;
  detected.target_keyframe = target_kf;
  detected.cam_from_old = cam_from_old;
  detected.inliers = cand.inliers;
  detected.shift_m = shift_m;
  if (keepObservations()) {
    for (int i : inliers) {
      const size_t kp = matched_kp[static_cast<size_t>(i)];
      detected.observations.push_back(observation(matched_id[static_cast<size_t>(i)], orb.normalized[kp], orb.depth[kp], orb.camera[kp]));
    }
  }
  loop_candidates_.clear();
  return detected;
}

void MonocularOdometry::rememberLoopView(const LandmarkJob& job, const KeyframeOrb& orb) {
  if (!rgbd_ || !config_.loop_closure || !config_.loop_by_place) return;
  constexpr size_t kViews = 6;
  loop_views_.push_back(loopView(job.keyframe, job.cam_from_world, orb));
  while (loop_views_.size() > kViews || job.keyframe - loop_views_.front().keyframe >= kLoopFollowKeyframes) {
    loop_views_.pop_front();
  }
}

LoopView MonocularOdometry::loopView(int64_t keyframe, const Pose& cam_from_world, const KeyframeOrb& orb) {
  LoopView view;
  view.keyframe = keyframe;
  view.cam_from_world = cam_from_world;
  for (size_t k = 0; k < orb.keypoints.size(); ++k) {
    if (!orb.valid[k]) continue;
    view.descriptors.push_back(orb.keypoints[k].descriptor);
    view.normalized.push_back(orb.normalized[k]);
    view.depth.push_back(orb.depth[k]);
    view.keypoint.push_back(k);
    view.camera.push_back(orb.camera[k]);
  }
  return view;
}

std::unique_ptr<MonocularOdometry::PlaceSearch> MonocularOdometry::collectPlaceSearch(const LandmarkJob& job,
                                                                                      const KeyframeOrb& orb) const {
  auto search = std::make_unique<PlaceSearch>();
  search->epoch = job.epoch;
  search->map_version = map_version_;
  search->current = loopView(job.keyframe, job.cam_from_world, orb);
  search->recent = loop_views_;
  const int64_t cutoff = job.keyframe - config_.loop_min_gap;
  search->landmarks.reserve(inactive_.size());
  search->descriptors.reserve(inactive_.size());  // no reallocation: the landmarks point into it
  for (const auto& [id, q] : inactive_) {
    if (q.created_keyframe > cutoff || !inCurrentMap(q.created_keyframe)) continue;
    search->descriptors.push_back(q.descriptor);
    search->landmarks.push_back({id, q.position, &search->descriptors.back(), q.created_keyframe});
  }
  return search;
}

PlaceLoopConfig MonocularOdometry::placeConfig() const {
  PlaceLoopConfig config;
  config.focal_px = focal_px_;
  config.rig = rig_;
  config.place_keyframes = config_.loop_place_keyframes;
  config.max_hamming = config_.align_max_hamming;
  config.threshold_px = config_.pnp_threshold_px;
  config.min_inliers = config_.loop_min_inliers;
  config.min_shift_m = config_.loop_min_shift_m;
  config.noise_ratio = config_.loop_noise_ratio;
  config.min_support_ratio = config_.loop_min_support_ratio;
  config.depth_agrees = [this](double predicted, double measured, int camera) {
    return depthAgrees(predicted, measured, camera);
  };
  return config;
}

void MonocularOdometry::searchPlace(PlaceSearch* search) const {
  search->loop = findPlaceLoop(search->current, search->recent, search->landmarks, placeConfig());
}

void MonocularOdometry::pollPlaceSearch(OdometryResult* result, bool wait) {
  if (!place_job_.valid()) return;
  if (!wait && (landmark_job_.valid() ||
                place_job_.wait_for(std::chrono::seconds(0)) != std::future_status::ready)) {
    return;
  }
  const std::unique_ptr<PlaceSearch> search = place_job_.get();
  applyPlaceSearch(*search, result);
}

void MonocularOdometry::applyPlaceSearch(const PlaceSearch& search, OdometryResult* result) {
  // The map it was made for has ended or has moved since.
  if (search.epoch != landmark_epoch_ || search.map_version != map_version_) return;
  const PlaceLoop& loop = search.loop;
  if (loop.candidate && !loop.found) place_follow_until_ = search.current.keyframe + kLoopFollowKeyframes;
  if (!loop.found) return;
  LoopDetection detected;
  detected.found = true;
  detected.current_keyframe = search.current.keyframe;
  detected.target_keyframe = loop.target_keyframe;
  detected.cam_from_old = loop.cam_from_old;
  detected.inliers = static_cast<int>(loop.matches.size());
  detected.shift_m = loop.shift_m;
  if (config_.loop_noise_ratio > 0.0) {
    // From a distance, a sideways step and a turn look alike: an error of the one comes with the other.
    detected.rot_weight = std::min(detected.rot_weight, 1.0 / config_.loop_noise_ratio);
    detected.trans_weight =
        std::min(detected.trans_weight, 1.0 / (config_.loop_noise_ratio * std::max(loop.distance_m, 0.1)));
  }
  if (!applyLoopClosure(detected, result) || !keepObservations()) return;
  std::vector<KeyframeObservation> observations;
  for (const auto& [landmark, entry] : loop.matches) {
    observations.push_back(observation(search.landmarks[landmark].id, search.current.normalized[entry],
                                       search.current.depth[entry], search.current.camera[entry]));
  }
  storeObservations(detected.current_keyframe, observations);
}

std::map<int64_t, Pose> MonocularOdometry::mapPoses() const {
  std::map<int64_t, Pose> poses;
  for (const auto& [index, pose] : retired_keyframes_) {
    if (inCurrentMap(index)) poses[index] = pose;
  }
  for (const auto& kf : keyframes_) poses[kf.index] = kf.cam_from_world;
  return poses;
}

bool MonocularOdometry::applyLoopClosure(const LoopDetection& loop, OdometryResult* result) {
  BaStats merged;
  pollBa(&merged, true);

  const std::map<int64_t, Pose> old_poses = mapPoses();
  if (old_poses.size() < 2 || !old_poses.count(loop.target_keyframe) || !old_poses.count(loop.current_keyframe)) {
    return false;
  }
  const auto reject = [&]() {
    loop_cooldown_until_ = loop.current_keyframe + 5;
    result->loop_rejected = true;
    result->loop_inliers = loop.inliers;
    result->loop_shift_m = loop.shift_m;
    return false;
  };
  std::vector<Pose> chain;
  for (auto it = old_poses.find(loop.target_keyframe); it != old_poses.end(); ++it) {
    chain.push_back(it->second);
    if (it->first == loop.current_keyframe) break;
  }
  result->loop_drift_chi2 = loopDriftDistance(chain, loop.cam_from_old, DriftBudget{});
  if (config_.loop_max_drift_chi2 > 0.0 && result->loop_drift_chi2 > config_.loop_max_drift_chi2) return reject();

  auto composePose = [](const Pose& a, const Pose& b) -> Pose { return {a.R * b.R, a.R * b.t + a.t}; };
  std::unordered_map<int64_t, Pose> opt_poses;
  std::vector<PoseGraphEdge> edges;
  int64_t prev_id = -1;
  Pose prev_pose;
  for (const auto& [id, pose] : old_poses) {
    opt_poses[id] = pose;
    if (prev_id >= 0) {
      edges.push_back({prev_id, id, composePose(pose, inverse(prev_pose)), 100.0, 100.0, false});
    }
    prev_id = id;
    prev_pose = pose;
  }
  for (const auto& e : loop_edges_) {
    if (opt_poses.count(e.from) && opt_poses.count(e.to)) edges.push_back(e);
  }
  const PoseGraphEdge new_loop{
      loop.target_keyframe, loop.current_keyframe,
      composePose(loop.cam_from_old, inverse(old_poses.at(loop.target_keyframe))), loop.rot_weight, loop.trans_weight, true};
  edges.push_back(new_loop);

  PoseGraphConfig pg_cfg;
  pg_cfg.num_threads = config_.ba.num_threads;
  const PoseGraphStats stats = optimizePoseGraph(opt_poses, edges, {old_poses.begin()->first}, pg_cfg);
  if (stats.nodes < 2) return false;
  // Loops that contradict each other cannot all be satisfied. A right one is met to within the
  // agreement asked of its detections, or two standard deviations of what it measured.
  if (config_.loop_max_drift_chi2 > 0.0) {
    for (const PoseGraphEdge& e : edges) {
      if (!e.is_loop) continue;
      const Pose is = composePose(opt_poses.at(e.to), inverse(opt_poses.at(e.from)));
      if ((is.centerInA() - e.to_from_from.centerInA()).norm() > std::max(0.10, 2.0 / e.trans_weight) ||
          rotationAngleDeg(is.R, e.to_from_from.R) > std::max(3.0, 2.0 / e.rot_weight * 180.0 / CV_PI)) {
        return reject();
      }
    }
  }
  moveMap(old_poses, {opt_poses.begin(), opt_poses.end()}, std::numeric_limits<int64_t>::min());

  loop_views_.clear();  // their poses are from the map before
  ++map_version_;
  place_follow_until_ = -1;
  loop_edges_.push_back(new_loop);
  loop_cooldown_until_ = loop.current_keyframe + std::max(config_.loop_min_gap / 2, 10);
  restartGlobalBa(loop.current_keyframe + kGlobalBaDelay);
  result->loop_closed = true;
  result->loop_inliers = loop.inliers;
  result->loop_keyframes = stats.nodes;
  result->loop_shift_m = loop.shift_m;
  return true;
}

void MonocularOdometry::moveMap(const std::map<int64_t, Pose>& from, const std::map<int64_t, Pose>& to,
                                int64_t rigid_from) {
  const bool rigid_window = rigid_from != std::numeric_limits<int64_t>::min();

  // Per-keyframe rigid world correction: X_new = R_d * X_old + t_d.
  struct RigidDelta {
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t = Eigen::Vector3d::Zero();
  };
  std::unordered_map<int64_t, RigidDelta> deltas;
  for (const auto& [id, old_p] : from) {
    const Pose& new_p = to.at(id);
    RigidDelta d;
    d.R = new_p.R.transpose() * old_p.R;
    d.t = new_p.centerInA() - d.R * old_p.centerInA();
    deltas[id] = d;
  }
  const RigidDelta& latest_delta = deltas.at(from.rbegin()->first);
  if (rigid_window) {
    optimizer_.moveWorld(latest_delta.R, latest_delta.t);
  } else {
    optimizer_.reset();  // its prior is about the poses before the correction
  }

  for (auto& [index, pose] : retired_keyframes_) {
    auto it = to.find(index);
    if (it != to.end()) pose = it->second;
  }
  for (auto& kf : keyframes_) {
    auto it = to.find(kf.index);
    if (it != to.end()) kf.cam_from_world = it->second;
    if (rigid_window) continue;
    kf.landmark_observations.clear();
    kf.landmark_depths.clear();
    kf.landmark_cameras.clear();
  }
  if (!rigid_window) anchors_.clear();
  for (auto& [id, anchor] : anchors_) {
    anchor.position = latest_delta.R * anchor.position + latest_delta.t;
    anchor.information = latest_delta.R * anchor.information * latest_delta.R.transpose();
  }

  for (auto& [id, pt] : map_) {
    auto it = deltas.find(pt.first_keyframe);
    const RigidDelta& d = it != deltas.end() && pt.first_keyframe >= rigid_from ? it->second : latest_delta;
    pt.position = d.R * pt.position + d.t;
    pt.information = d.R * pt.information * d.R.transpose();
  }
  for (auto& [id, q] : inactive_) {
    auto it = deltas.find(q.created_keyframe);
    if (it == deltas.end()) continue;
    const RigidDelta& d = it->second;
    q.position = d.R * q.position + d.t;
    q.information = d.R * q.information * d.R.transpose();
    q.normal = d.R * q.normal;
  }

  auto movePose = [](Pose* p, const RigidDelta& d) {
    const Eigen::Matrix3d R_new = p->R * d.R.transpose();
    p->t = -R_new * d.t + p->t;
    p->R = R_new;
  };
  if (has_last_good_) movePose(&last_good_pose_, latest_delta);
  if (last_posed_.valid) movePose(&last_posed_.cam_from_world, latest_delta);
  previous_R_wc_ = latest_delta.R * previous_R_wc_;
}

void MonocularOdometry::triangulateKeypoints(const LandmarkJob& job, const KeyframeOrb& orb, std::vector<bool>* taken,
                                             const std::function<void(size_t, const Eigen::Vector3d&, double)>& add,
                                             const int* created) {
  const PendingKeypoints& prev = pending_keypoints_;
  if (prev.keyframe < 0 || *created >= config_.reuse_new_landmarks) return;
  const Pose cur_from_prev = compose(job.cam_from_world, inverse(prev.cam_from_world));
  Eigen::Matrix3d t_cross;
  t_cross << 0.0, -cur_from_prev.t.z(), cur_from_prev.t.y(), cur_from_prev.t.z(), 0.0, -cur_from_prev.t.x(),
      -cur_from_prev.t.y(), cur_from_prev.t.x(), 0.0;
  const Eigen::Matrix3d E = t_cross * cur_from_prev.R;
  const double scale = config_.orb.scale_factor;

  // Each keypoint's closest descriptor among the previous keyframe's free keypoints within
  // 2 px (at its level) of its epipolar line.
  constexpr double kEpipolarPx = 2.0, kMinParallaxDeg = 1.5;
  std::vector<Eigen::Vector3d> lines(prev.orb.keypoints.size(), Eigen::Vector3d::Zero());
  for (size_t j = 0; j < prev.orb.keypoints.size(); ++j) {
    if (prev.taken[j] || !prev.orb.valid[j]) continue;
    const Eigen::Vector3d line = E * Eigen::Vector3d(prev.orb.normalized[j].x(), prev.orb.normalized[j].y(), 1.0);
    if (line.head<2>().norm() > 1e-12) lines[j] = line / line.head<2>().norm();
  }
  std::unordered_map<size_t, std::pair<size_t, int>> claimed;  // previous keypoint -> (keypoint, distance)
  for (size_t k = 0; k < orb.keypoints.size(); ++k) {
    if ((*taken)[k] || !orb.valid[k]) continue;
    const Eigen::Vector3d x(orb.normalized[k].x(), orb.normalized[k].y(), 1.0);
    const double tolerance = kEpipolarPx * std::pow(scale, orb.keypoints[k].octave) / focal_px_;
    int best = 1 << 30, second = 1 << 30;
    size_t match = 0;
    for (size_t j = 0; j < lines.size(); ++j) {
      if (lines[j].isZero() || std::abs(prev.orb.keypoints[j].octave - orb.keypoints[k].octave) > 1) continue;
      if (std::abs(x.dot(lines[j])) > tolerance) continue;
      const int distance = hammingDistance(orb.keypoints[k].descriptor, prev.orb.keypoints[j].descriptor);
      if (distance < best) {
        second = best;
        best = distance;
        match = j;
      } else if (distance < second) {
        second = distance;
      }
    }
    if (best > config_.reuse_max_hamming || best >= 0.8 * second) continue;
    const auto it = claimed.find(match);
    if (it == claimed.end() || it->second.second > best) claimed[match] = {k, best};
  }

  for (const auto& [j, pair] : claimed) {
    if (*created >= config_.reuse_new_landmarks) break;
    const size_t k = pair.first;
    Eigen::Vector3d in_prev;
    if (!triangulateDlt(prev.orb.normalized[j], orb.normalized[k], cur_from_prev, &in_prev)) continue;
    const Eigen::Vector3d in_cur = cur_from_prev.apply(in_prev);
    if (in_prev.z() <= 0.0 || in_cur.z() <= 0.0) continue;
    const double tolerance = kEpipolarPx * std::pow(scale, orb.keypoints[k].octave) / focal_px_;
    if ((in_prev.head<2>() / in_prev.z() - prev.orb.normalized[j]).norm() > tolerance ||
        (in_cur.head<2>() / in_cur.z() - orb.normalized[k]).norm() > tolerance) {
      continue;
    }
    const double parallax = parallaxDeg(in_prev, cur_from_prev);
    if (parallax < kMinParallaxDeg) continue;
    // 1 px of ray angle moves the intersection along the line of sight by about this much.
    add(k, in_cur, in_cur.z() / focal_px_ / std::sin(parallax * M_PI / 180.0));
    (*taken)[k] = true;
  }
}

void MonocularOdometry::searchInactive(const LandmarkJob& job, const KeyframeOrb& orb, std::vector<bool>* matched,
                                       std::vector<Eigen::Vector2d>* projected, LandmarkResult* out) {
  out->inactive = static_cast<int>(inactive_.size());
  if (inactive_.empty() || orb.keypoints.empty()) return;

  // Keypoints in a grid of cells one level-0 search radius wide.
  const double focal = focalOf(job.camera);
  const double cell = config_.reuse_radius_px / focal;
  const auto cellOf = [cell](double v) { return static_cast<int64_t>(std::floor(v / cell)); };
  const auto key = [](int64_t cx, int64_t cy) { return cx * 1000003 + cy; };
  std::unordered_map<int64_t, std::vector<size_t>> grid;
  for (size_t k = 0; k < orb.keypoints.size(); ++k) {
    if (!orb.valid[k]) continue;
    grid[key(cellOf(orb.normalized[k].x()), cellOf(orb.normalized[k].y()))].push_back(k);
    ++out->candidates;
  }

  // Each visible landmark looks for the closest descriptor among the keypoints near its
  // projection, on about the pyramid level it should appear on from here.
  struct Candidate {
    int64_t id = 0;
    size_t keypoint = 0;
    int best = 1 << 30;
    int second = 1 << 30;
    Eigen::Vector2d projected;
  };
  std::vector<Candidate> candidates;
  const Pose& pose = job.cam_from_world;
  const Eigen::Vector3d center = pose.centerInA();
  const double min_view_cos = std::cos(60.0 * M_PI / 180.0);
  const double log_scale = std::log(static_cast<double>(config_.orb.scale_factor));
  for (auto& entry : inactive_) {
    InactivePoint& point = entry.second;
    const Eigen::Vector3d p = pose.apply(point.position);
    if (p.z() <= 0.05) continue;
    const Eigen::Vector2d n = p.head<2>() / p.z();
    if ((n.array() < job.lo.array()).any() || (n.array() > job.hi.array()).any()) continue;
    const Eigen::Vector3d view = point.position - center;
    if (view.normalized().dot(point.normal) < min_view_cos) continue;
    ++point.visible;
    ++out->visible;
    projected->push_back(n);

    // Nearer than when it was described: it appears larger, on a coarser level.
    const int level = std::clamp(
        point.octave + static_cast<int>(std::lround(std::log(point.distance / view.norm()) / log_scale)), 0,
        config_.orb.levels - 1);
    const double radius = config_.reuse_radius_px * std::pow(config_.orb.scale_factor, level);
    const int64_t span = static_cast<int64_t>(std::ceil(radius / config_.reuse_radius_px));
    Candidate c;
    c.id = entry.first;
    c.projected = n;
    const int64_t cx = cellOf(n.x()), cy = cellOf(n.y());
    for (int64_t dx = -span; dx <= span; ++dx) {
      for (int64_t dy = -span; dy <= span; ++dy) {
        const auto bucket = grid.find(key(cx + dx, cy + dy));
        if (bucket == grid.end()) continue;
        for (size_t k : bucket->second) {
          if (std::abs(orb.keypoints[k].octave - level) > 1) continue;
          if ((orb.normalized[k] - n).norm() * focal > radius) continue;
          const int distance = hammingDistance(orb.keypoints[k].descriptor, point.descriptor);
          if (distance < c.best) {
            c.second = c.best;
            c.best = distance;
            c.keypoint = k;
          } else if (distance < c.second) {
            c.second = distance;
          }
        }
      }
    }
    if (c.best <= config_.reuse_max_hamming) candidates.push_back(c);
  }

  // Ratio test, then one landmark per keypoint (the closest descriptor).
  std::unordered_map<size_t, size_t> claimed;  // keypoint -> candidate
  for (size_t c = 0; c < candidates.size(); ++c) {
    if (candidates[c].best >= 0.8 * candidates[c].second) continue;
    const auto it = claimed.find(candidates[c].keypoint);
    if (it == claimed.end() || candidates[it->second].best > candidates[c].best) {
      claimed[candidates[c].keypoint] = c;
    }
  }

  // Report the matches that passed the descriptor tests; an accepted landmark takes the
  // keypoint's appearance and counts as found (nothing else uses it yet).
  for (const auto& [k, c] : claimed) {
    const Candidate& candidate = candidates[c];
    InactivePoint& point = inactive_.at(candidate.id);
    ReuseMatch match;
    match.timestamp_ns = job.timestamp_ns;
    match.keyframe_gap = job.keyframe - point.last_keyframe;
    match.last_timestamp_ns = point.last_timestamp_ns;
    match.in_last_camera = point.in_last_camera;
    match.observed = orb.normalized[k];
    match.error_px = (candidate.projected - match.observed).norm() * focal;
    match.hamming = candidate.best;
    match.octave = orb.keypoints[k].octave;
    if (orb.depth[k] > 0.0) {
      match.depth_m = orb.depth[k];
      match.depth_check = depthAgrees(pose.apply(point.position).z(), orb.depth[k], job.camera) ? 1 : 0;
    }
    match.accepted = match.error_px <= config_.reuse_max_error_px && match.depth_check != 0;
    out->matches.push_back(match);
    if (!match.accepted) continue;
    if (config_.reuse_mode == "anchor" && job.keyframe - point.created_keyframe >= config_.reuse_anchor_min_age) {
      FoundLandmark f;
      f.keyframe = job.keyframe;
      f.id = candidate.id;
      f.anchor.position = point.position;
      const double weight = rgbd_ ? config_.reuse_prior_weight : config_.reuse_mono_prior_weight;
      f.anchor.information = std::max(weight, 0.0) * point.information;
      f.anchor.fixed = weight < 0.0;
      f.observed = match.observed;
      f.depth = orb.depth[k];
      f.camera = job.camera;
      out->found.push_back(f);
    }
    if (keepObservations()) out->observations.push_back(observation(candidate.id, match.observed, orb.depth[k], job.camera));
    (*matched)[k] = true;
    ++point.found;
    point.descriptor = orb.keypoints[k].descriptor;
    point.octave = orb.keypoints[k].octave;
    point.distance = (point.position - center).norm();
    point.normal = (point.position - center) / point.distance;
    point.last_keyframe = job.keyframe;
    point.last_timestamp_ns = job.timestamp_ns;
    point.in_last_camera = pose.apply(point.position);
  }
}

void MonocularOdometry::addControls(const Keyframe& kf, OdometryResult* result) const {
  // Up to 20 tracked points whose host keyframe is still in the window.
  int controls = 0;
  for (const auto& [id, observed] : kf.observations) {
    if (controls >= 20) break;
    if (cameraOfTrack(id) != 0) continue;
    const auto it = map_.find(id);
    if (it == map_.end() || it->second.provisional || it->second.first_keyframe == kf.index) continue;
    const auto host = std::find_if(keyframes_.begin(), keyframes_.end(),
                                   [&](const Keyframe& k) { return k.index == it->second.first_keyframe; });
    if (host == keyframes_.end()) continue;
    ReuseMatch control;
    control.control = true;
    control.timestamp_ns = kf.timestamp_ns;
    control.keyframe_gap = kf.index - host->index;
    control.last_timestamp_ns = host->timestamp_ns;
    control.in_last_camera = host->cam_from_world.apply(it->second.position);
    control.observed = observed;
    const Eigen::Vector3d q = kf.cam_from_world.apply(it->second.position);
    control.error_px = (q.head<2>() / q.z() - observed).norm() * focal_px_;
    result->reuse_matches.push_back(control);
    ++controls;
  }
}

bool MonocularOdometry::relocalize(const TrackedFrame& frame, Pose* cam_from_world, int* inliers, int* matches,
                                   OdometryResult* result, std::vector<LandmarkMatch>* found_points,
                                   const ExpectedPose* expected) {
  pollLandmarks(result, true);  // the landmarks belong to a running update until it is collected
  if (!reuseEnabled() || inactive_.size() < static_cast<size_t>(config_.relocalize_min_inliers)) return false;
  std::vector<std::future<KeyframeOrb>> others;
  if (othersMakeLandmarks()) {
    for (size_t c = 1; c <= frame.other_cameras.size() && c < rig_.cameras.size(); ++c) {
      others.push_back(std::async(std::launch::async, [this, &images = frame.other_cameras[c - 1], c]() {
        return detectKeyframeOrb(images.gray, images.depth_m, static_cast<int>(c));
      }));
    }
  }
  KeyframeOrb orb = detectKeyframeOrb(frame.gray, frame.depth_m);
  for (auto& other : others) orb.append(other.get());
  if (orb.keypoints.size() < static_cast<size_t>(config_.relocalize_min_inliers)) return false;

  // Descriptor matching against every landmark, without a pose prior: the motion during the
  // gap is unknown and may be large (a fast turn is the usual reason for the loss).
  std::vector<int64_t> ids;
  cv::Mat landmarks(static_cast<int>(inactive_.size()), 32, CV_8U);
  for (const auto& [id, point] : inactive_) {
    std::memcpy(landmarks.ptr<uint8_t>(static_cast<int>(ids.size())), point.descriptor.data(), 32);
    ids.push_back(id);
  }
  std::vector<size_t> rows;
  cv::Mat keypoints;
  for (size_t k = 0; k < orb.keypoints.size(); ++k) {
    if (!orb.valid[k]) continue;
    keypoints.push_back(cv::Mat(1, 32, CV_8U, const_cast<uint8_t*>(orb.keypoints[k].descriptor.data())));
    rows.push_back(k);
  }
  if (keypoints.rows < config_.relocalize_min_inliers) return false;
  const cv::BFMatcher matcher(cv::NORM_HAMMING);
  std::vector<std::vector<cv::DMatch>> forward;
  std::vector<cv::DMatch> backward;
  matcher.knnMatch(keypoints, landmarks, forward, 2);
  matcher.match(landmarks, keypoints, backward);
  std::vector<cv::Point3d> object;
  std::vector<cv::Point2d> image;
  std::vector<double> depth;
  std::vector<int> cameras;
  std::vector<Eigen::Vector3d> positions;
  for (const auto& k : forward) {
    if (k.empty() || k[0].distance > 64) continue;
    if (k.size() > 1 && k[0].distance >= 0.8f * k[1].distance) continue;
    if (backward[static_cast<size_t>(k[0].trainIdx)].trainIdx != k[0].queryIdx) continue;
    const Eigen::Vector3d& X = inactive_.at(ids[static_cast<size_t>(k[0].trainIdx)]).position;
    const size_t kp = rows[static_cast<size_t>(k[0].queryIdx)];
    object.emplace_back(X.x(), X.y(), X.z());
    image.emplace_back(orb.normalized[kp].x(), orb.normalized[kp].y());
    depth.push_back(orb.depth[kp]);
    cameras.push_back(orb.camera[kp]);
    positions.push_back(X);
  }
  *matches = static_cast<int>(object.size());
  if (static_cast<int>(object.size()) < config_.relocalize_min_inliers) return false;

  std::vector<int> found;
  Pose pose;
  if (!poseAmongLandmarks(object, image, cameras, 3.0, false,
                          static_cast<size_t>(std::max(config_.relocalize_min_inliers, 0)), &pose, &found)) {
    *inliers = static_cast<int>(found.size());
    return false;
  }
  // The depths check the pose independently of the descriptors (as for re-anchoring).
  if (rgbd_) {
    int with_depth = 0, agreeing = 0;
    for (int i : found) {
      const double measured = depth[static_cast<size_t>(i)];
      if (measured <= 0.0) continue;
      ++with_depth;
      const int camera = cameras[static_cast<size_t>(i)];
      const Pose seen_from = rig_.camFromWorld(camera, pose);
      if (depthAgrees(seen_from.apply(positions[static_cast<size_t>(i)]).z(), measured, camera)) ++agreeing;
    }
    if (with_depth < config_.relocalize_min_inliers / 2 || agreeing < 0.6 * with_depth) return false;
  }
  if (expected) {
    std::vector<LoopLandmark> old;
    old.reserve(inactive_.size());
    for (const auto& [id, q] : inactive_) old.push_back({id, q.position, &q.descriptor, q.created_keyframe});
    int support = 0;
    pose = localizeExpected(loopView(-1, Pose{}, orb), old, pose, *expected, placeConfig(), &support);
    if (support < config_.relocalize_min_inliers) return false;
  }
  *cam_from_world = pose;
  *inliers = static_cast<int>(found.size());
  if (found_points) {
    for (int i : found) {
      const cv::Point2d& p = image[static_cast<size_t>(i)];
      found_points->emplace_back(Eigen::Vector2d(p.x, p.y), positions[static_cast<size_t>(i)]);
    }
  }
  return true;
}

bool MonocularOdometry::holdsOlderKeyframes() const { return config_.fixed_older_keyframes && rgbd_ && rig_.single(); }

bool MonocularOdometry::usesLocalMap() const { return config_.local_map_matching && rgbd_ && rig_.single(); }

void MonocularOdometry::recordViews(const Keyframe& kf) {
  if (!holdsOlderKeyframes() && !usesLocalMap()) return;
  for (const auto& [id, observed] : kf.observations) {
    const auto it = map_.find(id);
    if (it == map_.end() || it->second.provisional) continue;
    const auto depth = kf.depths.find(id);
    views_[id].push_back({id, kf.index, static_cast<float>(observed.x()), static_cast<float>(observed.y()),
                          depth != kf.depths.end() ? static_cast<float>(depth->second) : 0.0f});
  }
}

void MonocularOdometry::retireKeyframe(const Keyframe& kf) {
  retired_keyframes_[kf.index] = kf.cam_from_world;
  recordViews(kf);
  if (keepObservations()) storeObservations(kf.index, trackObservations(kf));
}

void MonocularOdometry::storeObservations(int64_t keyframe, const std::vector<KeyframeObservation>& observations) {
  if (observations.empty()) return;
  auto& stored = stored_observations_[keyframe];
  stored.insert(stored.end(), observations.begin(), observations.end());
  stored_count_ += observations.size();
  const auto limit = static_cast<size_t>(std::max(config_.global_ba_max_observations, 0));
  if (stored_count_ <= limit) return;
  const auto erase = [&](auto it) {
    stored_count_ -= it->second.size();
    return stored_observations_.erase(it);
  };
  // First the maps that can never come back: neither the current one nor in the archive.
  for (auto it = stored_observations_.begin(); it != stored_observations_.end();) {
    const bool archived = std::any_of(archive_.begin(), archive_.end(), [&](const ArchivedMap& m) {
      return std::any_of(m.ranges.begin(), m.ranges.end(),
                         [&](const KeyframeRange& r) { return it->first >= r.first && it->first <= r.last; });
    });
    it = archived || inCurrentMap(it->first) ? std::next(it) : erase(it);
  }
  // Then thinned out evenly, because a keyframe without observations follows its neighbours: the one
  // between the closest two goes, the oldest of several.
  while (stored_count_ > limit && stored_observations_.size() > 2) {
    auto closest = stored_observations_.end();
    int64_t gap = std::numeric_limits<int64_t>::max();
    for (auto it = std::next(stored_observations_.begin()); std::next(it) != stored_observations_.end(); ++it) {
      const int64_t between = std::next(it)->first - std::prev(it)->first;
      if (between >= gap) continue;
      gap = between;
      closest = it;
    }
    erase(closest);
  }
}

void MonocularOdometry::finishOptimization() {
  restartGlobalBa(-1);  // the one below covers everything
  pollBa(nullptr, true);
  // The last landmark update may hold observations and a loop that the global optimization needs.
  OdometryResult last;
  pollLandmarks(keepObservations() ? &last : nullptr, true);
  pollPlaceSearch(&last, true);
  restartGlobalBa(-1);  // the last landmark update may have asked for one
  if (global_ba_job_.valid()) global_ba_job_.get();  // two at a time would need twice the memory
  if (config_.global_ba && rgbd_ && global_ba_until_ != next_keyframe_index_) {
    global_ba_until_ = next_keyframe_index_;
    GlobalBaResult done = solveGlobalBa(globalBaJob(), nullptr);
    global_ba_stats_ = done.stats;
    global_ba_poses_ = std::move(done.poses);  // empty if it failed
  }
}

MonocularOdometry::GlobalBaJob MonocularOdometry::globalBaJob() const {
  GlobalBaJob job;
  job.poses = mapPoses();
  for (const auto& [index, stored] : stored_observations_) {
    if (job.poses.count(index)) job.observations[index] = stored;
  }
  for (const auto& kf : keyframes_) {  // not stored yet
    const auto tracks = trackObservations(kf);
    auto& stored = job.observations[kf.index];
    stored.insert(stored.end(), tracks.begin(), tracks.end());
  }
  if (!keyframes_.empty()) {
    job.window_begin = keyframes_.front().index;
  } else if (!job.poses.empty()) {
    job.window_begin = job.poses.rbegin()->first;
  }
  job.config.focal_px = focal_px_;
  job.config.rig = rig_;
  job.config.huber_px = config_.ba.huber_px;
  job.config.outlier_px = config_.ba.outlier_px;
  job.config.depth_noise_a = config_.ba.depth_noise_a;
  job.config.depth_noise_b = config_.ba.depth_noise_b;
  job.config.iterations = config_.global_ba_iterations;
  job.config.num_threads = config_.ba.num_threads;
  job.config.max_seconds = config_.global_ba_max_seconds;
  return job;
}

GlobalBaResult MonocularOdometry::solveGlobalBa(const GlobalBaJob& job, const std::atomic<bool>* cancel) {
  try {
    std::vector<GlobalBaObservation> observations;
    for (const auto& [index, stored] : job.observations) {
      for (const auto& o : stored) observations.push_back({index, o.point, Eigen::Vector2d(o.x, o.y), o.depth, o.camera});
    }
    // Positions from the measurements and today's poses: tracked points are gone from the map by now,
    // and the landmarks were placed with poses that have been optimized since.
    return globalBundleAdjustment(job.poses, pointsFromDepth(job.poses, observations, job.config.rig), observations,
                                  job.config, cancel);
  } catch (const std::exception& e) {  // out of memory on a very long run: the poses stay as they are
    GlobalBaResult failed;
    failed.stats.ran = true;
    failed.stats.termination = e.what();
    return failed;
  }
}

void MonocularOdometry::restartGlobalBa(int64_t next_keyframe) {
  global_ba_cancel_ = true;  // read again when it is collected
  global_ba_due_ = config_.global_ba_online && rgbd_ ? next_keyframe : -1;
}

bool MonocularOdometry::globalBaWaits() const {
  if (config_.synchronous_ba || !config_.global_ba_online) return false;
  if (global_ba_job_.valid()) {
    return global_ba_job_.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
  }
  return global_ba_due_ >= 0 && next_keyframe_index_ > global_ba_due_;
}

void MonocularOdometry::updateGlobalBa(OdometryResult* result) {
  if (!config_.global_ba_online || !rgbd_) return;
  // The window optimization and the landmark update hold poses and landmarks in the coordinates from
  // before: the map only moves while neither runs (globalBaWaits keeps the window waiting for that).
  if (ba_job_.valid() || landmark_job_.valid()) return;
  if (global_ba_job_.valid()) {
    if (global_ba_job_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
    applyGlobalBa(global_ba_job_.get(), result);
  }
  if (global_ba_due_ < 0 || next_keyframe_index_ <= global_ba_due_) return;
  global_ba_due_ = -1;
  global_ba_cancel_ = false;
  GlobalBaJob job = globalBaJob();
  global_ba_window_begin_ = job.window_begin;
  if (config_.synchronous_ba) {
    applyGlobalBa(solveGlobalBa(job, nullptr), result);
    return;
  }
  job.config.num_threads = 1;  // on the thread whose priority is lowered
  global_ba_job_ = std::async(std::launch::async, [this, job = std::move(job)]() {
    const ScopedLowPriority low(config_.background_low_priority);
    return solveGlobalBa(job, &global_ba_cancel_);
  });
}

void MonocularOdometry::applyGlobalBa(const GlobalBaResult& done, OdometryResult* result) {
  if (global_ba_cancel_) {
    result->global_ba_discarded = "the map has changed";
  } else if (!done.stats.success) {
    result->global_ba_discarded = "failed: " + done.stats.termination;
  } else {
    result->global_ba_discarded = takeGlobalBa(done, &result->global_ba_shift_m);
  }
  result->global_ba_applied = result->global_ba_discarded.empty();
}

std::string MonocularOdometry::takeGlobalBa(const GlobalBaResult& done, double* shift_m) {
  // The keyframes that had left the window take their new poses. The window has gone on since, so it
  // and everything after it move as one piece.
  const std::map<int64_t, Pose> before = mapPoses();
  const auto anchor = before.find(global_ba_window_begin_);
  if (anchor == before.end() || !done.poses.count(anchor->first)) return "no window to attach it to";
  const Pose world_from_new = inverse(done.poses.at(anchor->first));
  const Pose correction = compose(world_from_new, anchor->second);  // new world from old world
  std::map<int64_t, Pose> after;
  for (const auto& [index, pose] : before) {
    if (index >= anchor->first) {
      after[index] = compose(pose, inverse(correction));
    } else if (done.poses.count(index)) {
      after[index] = done.poses.at(index);
    } else {
      return "keyframe " + std::to_string(index) + " has no new pose";
    }
  }
  // Where a map was joined or the camera turned fast, neighbours can be 10 cm off and get corrected. Much
  // more than that means that the solution is wrong.
  constexpr double kMaxStepM = 0.30, kMaxStepDeg = 15.0;
  for (auto it = before.begin(); std::next(it) != before.end(); ++it) {
    const int64_t next = std::next(it)->first;
    const Pose was = compose(before.at(next), inverse(it->second));
    const Pose is = compose(after.at(next), inverse(after.at(it->first)));
    const double step_m = (was.t - is.t).norm(), step_deg = rotationAngleDeg(was.R, is.R);
    // Seen from the next keyframe, a turn moves the one before by their distance: far where maps were joined.
    if (step_m > kMaxStepM + was.t.norm() * kMaxStepDeg * M_PI / 180.0 || step_deg > kMaxStepDeg) {
      return "keyframe " + std::to_string(next) + " moved by " + std::to_string(step_m) + " m, " +
             std::to_string(step_deg) + " deg against " + std::to_string(it->first);
    }
  }

  moveMap(before, after, anchor->first);
  // Landmarks from before the window go where the solution has them, not only where their keyframe takes
  // them, unless that is so far that it is a point without depth that has drifted off.
  for (auto& [id, landmark] : inactive_) {
    if (landmark.created_keyframe >= anchor->first || !before.count(landmark.created_keyframe)) continue;
    const auto point = done.points.find(id);
    if (point == done.points.end() || (point->second - landmark.position).norm() > kMaxStepM) continue;
    landmark.position = point->second;
  }
  for (auto& [id, seen] : anchors_) {
    const auto landmark = inactive_.find(id);
    if (landmark != inactive_.end()) seen.position = landmark->second.position;
  }
  // The loops have been weighed against everything else: later pose graphs start from the outcome.
  for (PoseGraphEdge& e : loop_edges_) {
    if (after.count(e.from) && after.count(e.to)) e.to_from_from = compose(after.at(e.to), inverse(after.at(e.from)));
  }
  loop_candidates_.clear();  // measured against the map before
  loop_views_.clear();
  ++map_version_;
  for (ArchivedMap& m : archive_) m.localized.clear();
  *shift_m = (after.rbegin()->second.centerInA() - before.rbegin()->second.centerInA()).norm();
  return "";
}

bool MonocularOdometry::keyframePose(int64_t index, Pose* cam_from_world) const {
  for (const auto& kf : keyframes_) {
    if (kf.index != index) continue;
    *cam_from_world = kf.cam_from_world;
    return true;
  }
  const auto retired = retired_keyframes_.find(index);
  if (retired == retired_keyframes_.end()) return false;
  *cam_from_world = retired->second;
  return true;
}

bool MonocularOdometry::refinedPose(int64_t reference_keyframe, const Pose& cam_from_reference,
                                    Pose* cam_from_world) const {
  if (reference_keyframe < 0) {  // not tied to a keyframe: already absolute
    *cam_from_world = cam_from_reference;
    return true;
  }
  Pose reference;
  const auto optimized = global_ba_poses_.find(reference_keyframe);
  if (optimized != global_ba_poses_.end() && global_ba_until_ == next_keyframe_index_) {
    reference = optimized->second;
  } else if (!keyframePose(reference_keyframe, &reference)) {
    return false;
  }
  *cam_from_world = compose(cam_from_reference, reference);
  return true;
}

}  // namespace anchora
