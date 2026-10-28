// Copyright 2026 MyVO contributors. SPDX-License-Identifier: Apache-2.0
#include "myvo/odometry/monocular_odometry.hpp"

#include "myvo/calibration/importers.hpp"
#include "myvo/frontend/patch_alignment.hpp"
#include "myvo/geometry/rotation.hpp"

#include <opencv2/calib3d.hpp>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <map>
#include <stdexcept>
#include <unordered_set>

namespace myvo {

namespace {

Pose inverse(const Pose& p) { return {p.R.transpose(), -p.R.transpose() * p.t}; }

// (a * b)(x) = a(b(x))
Pose compose(const Pose& a, const Pose& b) { return {a.R * b.R, a.R * b.t + a.t}; }

double median(std::vector<double> v) {
  if (v.empty()) return 0.0;
  const auto mid = v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2);
  std::nth_element(v.begin(), mid, v.end());
  return *mid;
}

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

// Point in the camera frame from a normalized observation and its sensor depth (z).
Eigen::Vector3d fromDepth(const Eigen::Vector2d& normalized, double depth) {
  return Eigen::Vector3d(normalized.x(), normalized.y(), 1.0) * depth;
}

// How the neighbourhood of an inactive point maps from the keyframe of its patch into the
// camera `cur_from_world`, as pixel offsets: the patch is taken as a plane facing that
// keyframe at the point's depth there. False when the view is degenerate.
bool patchWarp(const Pose& cur_from_world, const InactivePoint& point, double focal_px,
               Eigen::Matrix2d* ref_from_cur) {
  const Pose cur_from_ref = compose(cur_from_world, inverse(point.reference_pose));
  const double z = point.in_last_camera.z();
  if (z <= 1e-6) return false;
  const Eigen::Vector2d n_ref = point.in_last_camera.head<2>() / z;
  const auto toCur = [&](const Eigen::Vector2d& m, Eigen::Vector2d* out) {
    const Eigen::Vector3d X = cur_from_ref.apply(Eigen::Vector3d(m.x(), m.y(), 1.0) * z);
    if (X.z() <= 1e-6) return false;
    *out = X.head<2>() / X.z();
    return true;
  };
  const double step = 2.0 / focal_px;  // 2 px
  Eigen::Vector2d c0, cx, cy;
  if (!toCur(n_ref, &c0) || !toCur(n_ref + Eigen::Vector2d(step, 0.0), &cx) ||
      !toCur(n_ref + Eigen::Vector2d(0.0, step), &cy)) {
    return false;
  }
  // Inverted by hand: Eigen 5.0.1's determinant() / inverse() of this Matrix2d overflowed the
  // stack here with MSVC 14.50 (Release).
  const Eigen::Vector2d a = (cx - c0) / step, b = (cy - c0) / step;  // columns of cur_from_ref
  const double det = a.x() * b.y() - b.x() * a.y();
  if (std::abs(det) < 1e-3) return false;
  *ref_from_cur << b.y() / det, -b.x() / det, -a.y() / det, a.x() / det;
  return true;
}

}  // namespace

OdometryConfig loadOdometryConfig(const std::string& path) {
  OdometryConfig c;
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
      {"enable_ba", [&](const YAML::Node& n) { c.ba.enable_ba = n.as<bool>(); }},
      {"ba_huber_px", [&](const YAML::Node& n) { c.ba.huber_px = n.as<double>(); }},
      {"ba_max_iterations", [&](const YAML::Node& n) { c.ba.max_iterations = n.as<int>(); }},
      {"ba_outlier_px", [&](const YAML::Node& n) { c.ba.outlier_px = n.as<double>(); }},
      {"enable_marginalization", [&](const YAML::Node& n) { c.ba.enable_marginalization = n.as<bool>(); }},
      {"ba_num_threads", [&](const YAML::Node& n) { c.ba.num_threads = n.as<int>(); }},
      {"synchronous_ba", [&](const YAML::Node& n) { c.synchronous_ba = n.as<bool>(); }},
      {"provisional_trigger_points", [&](const YAML::Node& n) { c.provisional_trigger_points = n.as<int>(); }},
      {"provisional_trigger_ratio", [&](const YAML::Node& n) { c.provisional_trigger_ratio = n.as<double>(); }},
      {"chain_segments", [&](const YAML::Node& n) { c.chain_segments = n.as<bool>(); }},
      {"max_chain_gap_s", [&](const YAML::Node& n) { c.max_chain_gap_s = n.as<double>(); }},
      {"reanchor_min_inliers", [&](const YAML::Node& n) { c.reanchor_min_inliers = n.as<int>(); }},
      {"reanchor_min_depth_agreement",
       [&](const YAML::Node& n) { c.reanchor_min_depth_agreement = n.as<double>(); }},
      {"rgbd_probation", [&](const YAML::Node& n) { c.rgbd_probation = n.as<bool>(); }},
      {"reuse_mode",
       [&](const YAML::Node& n) {
         c.reuse_mode = n.as<std::string>();
         if (c.reuse_mode != "off" && c.reuse_mode != "rgbd") throw YAML::Exception(n.Mark(), "off | rgbd");
       }},
      {"reuse_max_points", [&](const YAML::Node& n) { c.reuse_max_points = n.as<int>(); }},
      {"reuse_radius_px", [&](const YAML::Node& n) { c.reuse_radius_px = n.as<double>(); }},
      {"reuse_agree_px", [&](const YAML::Node& n) { c.reuse_agree_px = n.as<double>(); }},
      {"reuse_min_zncc", [&](const YAML::Node& n) { c.reuse_min_zncc = n.as<double>(); }},
      {"reuse_merge_m", [&](const YAML::Node& n) { c.reuse_merge_m = n.as<double>(); }},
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
  config_.ba.use_depth = true;
  config_.ba.depth_noise_a = depth.noise_a;
  config_.ba.depth_noise_b = depth.noise_b;
  optimizer_.setConfig(config_.ba);
}

bool MonocularOdometry::depthAgrees(double predicted, double measured) const {
  // Both the map point (from an earlier depth or a triangulation) and the measurement are
  // noisy, and a pose that is right to a few centimetres shifts every depth by as much:
  // this only has to reject wrong poses or matches, not grade good ones.
  const double sigma = config_.ba.depth_noise_a + config_.ba.depth_noise_b * measured * measured;
  return std::abs(predicted - measured) <= 3.0 * std::sqrt(2.0) * sigma + 0.03 * measured;
}

MonocularOdometry::~MonocularOdometry() {
  if (ba_job_.valid()) ba_job_.wait();
}

void MonocularOdometry::dropMap() {
  // A running optimization refers to the map being dropped: wait for it and discard it.
  if (ba_job_.valid()) ba_job_.get();
  for (const auto& [id, point] : map_) deactivate(id, point);
  map_.clear();
  appearance_.clear();
  for (const auto& kf : keyframes_) retireKeyframe(kf);
  keyframes_.clear();
  frames_since_keyframe_ = 0;
  frames_since_init_ = 0;
  probation_ratio_sum_ = 0.0;
  tracked_at_last_keyframe_ = 0;
  optimizer_.reset();
  fixed_keyframes_.clear();
  last_optimized_keyframe_ = -1;
}

void MonocularOdometry::restart(bool keep_continuity) {
  dropMap();
  initializer_.reset();
  state_ = OdometryState::Initializing;
  ++segment_;
  if (!keep_continuity) has_last_good_ = false;
}

void MonocularOdometry::reset() { restart(false); }

void MonocularOdometry::startFromInitialization(const TrackedFrame& frame, const InitializationResult& init,
                                                OdometryResult* result) {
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
  chain(last_good_depth_, result);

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
  const Pose world_from_cam = inverse(pose);
  for (const auto& [id, depth] : kf.depths) {
    MapPoint point;
    point.position = world_from_cam.apply(fromDepth(kf.observations.at(id), depth));
    point.first_keyframe = kf.index;
    point.observations = 1;
    map_[id] = point;
    // A track that continues through the reset is the same point: the new one replaces it.
    inactive_.erase(id);
  }
  // Depth fixes the scale, so one keyframe is enough for the gauge.
  fixed_keyframes_ = {kf.index};
  tracked_at_last_keyframe_ = static_cast<int>(map_.size());
}

void MonocularOdometry::startFromDepth(const TrackedFrame& frame, OdometryResult* result) {
  seedFromDepth(frame, Pose{});
  chain(1.0, result);  // already metric
  // Inactive points are only comparable within one frame of reference.
  if (!result->chained) inactive_.clear();
  captureSeed(frame);
  if (config_.rgbd_probation) {
    state_ = OdometryState::Probation;
    return;
  }
  state_ = OdometryState::Tracking;
  has_last_good_ = true;
  last_good_pose_ = keyframes_.front().cam_from_world;
  last_good_timestamp_ns_ = frame.timestamp_ns;
}

void MonocularOdometry::chain(double scale, OdometryResult* result) {
  // Continue in the previous segment's frame: the new reference camera is placed at the
  // last good pose (the motion during the gap is unknown and assumed small).
  const double gap_s =
      static_cast<double>(keyframes_.front().timestamp_ns - last_good_timestamp_ns_) * 1e-9;
  if (!config_.chain_segments || !has_last_good_ || gap_s > config_.max_chain_gap_s) return;
  const double s = scale;
  const Pose& last = last_good_pose_;
  for (auto& kf : keyframes_) {
    kf.cam_from_world = {kf.cam_from_world.R * last.R, kf.cam_from_world.R * last.t + s * kf.cam_from_world.t};
  }
  for (auto& entry : map_) entry.second.position = last.R.transpose() * (s * entry.second.position - last.t);
  result->chained = true;
}

MonocularOdometry::BaJobResult MonocularOdometry::runBaJob(WindowOptimizer& optimizer, BaJob job) {
  BaJobResult result;
  result.stats = optimizer.optimize(job.keyframes, job.map, job.fixed);
  while (static_cast<int>(job.keyframes.size()) > job.max_keyframes) {
    if (job.marginalize) optimizer.marginalizeOldest(job.keyframes, job.map, job.fixed_keyframes);
    job.fixed_keyframes.erase(job.keyframes.front().index);
    result.removed_keyframes.push_back(job.keyframes.front().index);
    result.removed_poses.push_back(job.keyframes.front().cam_from_world);
    job.keyframes.pop_front();
  }
  result.keyframes = std::move(job.keyframes);
  result.map = std::move(job.map);
  return result;
}

void MonocularOdometry::mergeBa(BaJobResult result) {
  // Keyframe poses and the observations the optimization rejected.
  for (auto& optimized : result.keyframes) {
    for (auto& kf : keyframes_) {
      if (kf.index != optimized.index) continue;
      kf.cam_from_world = optimized.cam_from_world;
      kf.observations = std::move(optimized.observations);
      break;
    }
  }
  // Point positions. Points removed meanwhile are skipped; points added meanwhile are
  // not in the result.
  for (const auto& [id, optimized] : result.map) {
    const auto it = map_.find(id);
    if (it == map_.end() || it->second.provisional) continue;
    it->second.position = optimized.position;
    if (optimized.marginalized_until > it->second.marginalized_until) it->second.information = optimized.information;
    it->second.marginalized_until = std::max(it->second.marginalized_until, optimized.marginalized_until);
  }
  for (size_t r = 0; r < result.removed_keyframes.size(); ++r) {
    const int64_t removed = result.removed_keyframes[r];
    while (!keyframes_.empty() && keyframes_.front().index <= removed) {
      // A keyframe leaves with its last optimized pose.
      if (keyframes_.front().index == removed) keyframes_.front().cam_from_world = result.removed_poses[r];
      retireKeyframe(keyframes_.front());
      fixed_keyframes_.erase(keyframes_.front().index);
      keyframes_.pop_front();
    }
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
  ba_job_ = std::async(std::launch::async,
                       [this, job = std::move(job)]() mutable { return runBaJob(optimizer_, std::move(job)); });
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
    }
    updateMotion(result);
    result.state = state_;
    result.segment = segment_;
    result.map_points = static_cast<int>(map_.size());
    result.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return result;
  };

  // A finished background optimization is merged before tracking this frame.
  const auto since = [](std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
  };
  if (pollBa(&result.ba, false)) result.ba_ran = true;
  result.ms_merge = since(start);

  if (state_ == OdometryState::Initializing && rgbd_) {
    int with_depth = 0;
    for (const auto& f : frame.features) with_depth += (f.has_normalized && f.depth_m > 0.0f) ? 1 : 0;
    if (with_depth >= init_min_features_) {
      startFromDepth(frame, &result);
      result.event = OdometryEvent::Initialized;
      result.has_pose = true;
      result.cam_from_world = keyframes_.front().cam_from_world;
    }
    return finish();
  }

  if (state_ == OdometryState::Initializing) {
    result.init = initializer_.addFrame(frame);
    if (result.init.attempted && result.init.result.success) {
      result.reference_timestamp_ns = initializer_.reference().timestamp_ns;
      startFromInitialization(frame, result.init.result, &result);
      result.event = OdometryEvent::Initialized;
      result.has_pose = true;
      result.cam_from_world = keyframes_.back().cam_from_world;
      result.reference_pose_emitted = true;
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
  bool ok = static_cast<int>(solve_set.size()) >= config_.min_pnp_inliers;
  cv::Mat rvec, tvec;
  std::vector<int> inliers;
  const double threshold = config_.pnp_threshold_px / focal_px_;
  if (ok) {
    const cv::Mat identity = cv::Mat::eye(3, 3, CV_64F);
    std::vector<cv::Point3d> solve_object;
    std::vector<cv::Point2d> solve_image;
    for (size_t i : solve_set) {
      solve_object.push_back(object[i]);
      solve_image.push_back(image[i]);
    }
    std::vector<int> solve_inliers;
    ok = cv::solvePnPRansac(solve_object, solve_image, identity, cv::noArray(), rvec, tvec, false, 200,
                            static_cast<float>(threshold), 0.999, solve_inliers, cv::SOLVEPNP_SQPNP);
    if (ok && solve_inliers.size() >= 6) {
      std::vector<cv::Point3d> inlier_object;
      std::vector<cv::Point2d> inlier_image;
      for (int i : solve_inliers) {
        inlier_object.push_back(solve_object[static_cast<size_t>(i)]);
        inlier_image.push_back(solve_image[static_cast<size_t>(i)]);
      }
      cv::solvePnPRefineLM(inlier_object, inlier_image, identity, cv::noArray(), rvec, tvec);
    }
    if (ok) {
      // Classify every correspondence (provisional ones included) against the pose.
      cv::Mat R_mat;
      cv::Rodrigues(rvec, R_mat);
      Eigen::Matrix3d R_eig;
      Eigen::Vector3d t_eig;
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) R_eig(r, c) = R_mat.at<double>(r, c);
        t_eig[r] = tvec.at<double>(r);
      }
      for (size_t i = 0; i < object.size(); ++i) {
        const Eigen::Vector3d p = R_eig * Eigen::Vector3d(object[i].x, object[i].y, object[i].z) + t_eig;
        if (p.z() <= 1e-6) continue;
        if (std::hypot(p.x() / p.z() - image[i].x, p.y() / p.z() - image[i].y) <= threshold) {
          inliers.push_back(static_cast<int>(i));
        }
      }
    }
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

  // RGB-D: fast motion (blur, rolling shutter) can push the inlier ratio under the limit
  // while the pose is still right. The current frame's depths are an independent check of
  // that pose; if they confirm it, start a fresh map there instead of a new segment.
  if (failed && ok && rgbd_ && state_ == OdometryState::Tracking && config_.reanchor_min_inliers > 0 &&
      result.pnp_inliers >= config_.reanchor_min_inliers) {
    int with_depth = 0, agreeing = 0;
    for (int i : inliers) {
      const double measured = sensor_depth[static_cast<size_t>(i)];
      if (measured <= 0.0 || provisional[static_cast<size_t>(i)]) continue;
      ++with_depth;
      const Eigen::Vector3d& X = map_.at(ids[static_cast<size_t>(i)]).position;
      if (depthAgrees((pose.R * X + pose.t).z(), measured)) ++agreeing;
    }
    int frame_depths = 0;
    for (const auto& f : frame.features) frame_depths += (f.has_normalized && f.depth_m > 0.0f) ? 1 : 0;
    result.depth_agreement = with_depth > 0 ? static_cast<double>(agreeing) / with_depth : 0.0;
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
      seedFromDepth(frame, pose, outliers);
      captureSeed(frame);
      result.event = OdometryEvent::Reanchored;
      result.has_pose = true;
      result.cam_from_world = pose;
      result.ms_pnp = since(pnp_start);
      last_good_pose_ = pose;
      last_good_timestamp_ns_ = frame.timestamp_ns;
      return finish();
    }
  }

  result.ms_pnp = since(pnp_start);
  if (failed) {
    result.event = state_ == OdometryState::Probation ? OdometryEvent::InitializationRejected
                                                      : OdometryEvent::TrackingLost;
    restart(true);
    // This frame becomes the reference of the next initialization.
    result.init = initializer_.addFrame(frame);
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
      inlier_depths.push_back((pose.R * point.position + pose.t).z());
    } else {
      // Unrefined landmarks miss the threshold now and then; only persistent outliers go.
      result.outlier_ids.push_back(ids[i]);
      if (++point.outlier_streak >= config_.max_outlier_streak) {
        map_.erase(ids[i]);
        appearance_.erase(ids[i]);
      }
    }
  }
  pruneMap(alive);

  if (state_ == OdometryState::Probation && ++frames_since_init_ >= config_.probation_frames) {
    state_ = OdometryState::Tracking;
  }
  if (state_ == OdometryState::Tracking) {
    has_last_good_ = true;
    last_good_pose_ = pose;
    last_good_timestamp_ns_ = frame.timestamp_ns;
    last_good_depth_ = std::max(median(inlier_depths), 1e-6);
  }

  ++frames_since_keyframe_;
  const auto keyframe_start = std::chrono::steady_clock::now();
  if (shouldInsertKeyframe(frame, pose, result.pnp_inliers)) {
    insertKeyframe(frame, pose, &result);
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
    if (keep) {
      ++it;
      continue;
    }
    deactivate(it->first, it->second);
    appearance_.erase(it->first);
    it = map_.erase(it);
  }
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
  for (const auto& entry : map_) depths.push_back((pose.R * entry.second.position + pose.t).z());
  const double depth = median(depths);
  if (depth <= 0.0 || keyframes_.empty()) return false;
  const double baseline =
      (pose.centerInA() - keyframes_.back().cam_from_world.centerInA()).norm();
  return baseline / depth >= config_.kf_min_baseline_ratio;
}

void MonocularOdometry::insertKeyframe(const TrackedFrame& frame, const Pose& pose, OdometryResult* result) {
  keyframes_.push_back(makeKeyframe(next_keyframe_index_++, frame, pose));
  result->keyframe_inserted = true;
  std::unordered_map<int64_t, ReferencePatch> patches;
  if (reuseEnabled()) {
    const auto reuse_start = std::chrono::steady_clock::now();
    const cv::Mat half = halfResolution(frame.gray);
    capturePatches(frame, half, keyframes_.back(), &patches);
    searchInactive(frame, half, keyframes_.back(), result);
    result->ms_reuse =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - reuse_start).count();
  }
  triangulateNewPoints(keyframes_.back(), result);
  rememberAppearance(keyframes_.back(), &patches);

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
  const double max_error = config_.max_reprojection_px / focal_px_;
  const Pose world_from_current = inverse(current.cam_from_world);

  // When the map is running out, tracks that cannot be triangulated get a provisional
  // point at the typical scene depth so that rotation-only motion keeps being tracked.
  int tracked = 0;
  std::vector<double> depths;
  for (const auto& entry : current.observations) {
    const auto it = map_.find(entry.first);
    if (it == map_.end()) continue;
    ++tracked;
    if (!it->second.provisional) depths.push_back(current.cam_from_world.apply(it->second.position).z());
  }
  const bool allow_provisional = mapRunningLow(tracked, current.observations.size());
  const double typical_depth = depths.empty() ? 1.0 : std::max(median(depths), 1e-3);

  for (const auto& [id, in_current] : current.observations) {
    const auto existing = map_.find(id);
    const bool upgrade = existing != map_.end() && existing->second.provisional;
    if (existing != map_.end() && !upgrade) continue;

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
      const Pose current_from_first = compose(current.cam_from_world, inverse(first->cam_from_world));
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
          point.position = inverse(first->cam_from_world).apply(X);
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

void MonocularOdometry::capturePatches(const TrackedFrame& frame, const cv::Mat& half, const Keyframe& kf,
                                       std::unordered_map<int64_t, ReferencePatch>* patches) const {
  for (const auto& f : frame.features) {
    if (!kf.observations.count(f.id)) continue;
    ReferencePatch patch;
    if (extractPatch(frame.gray, half, f.pixel, &patch)) (*patches)[f.id] = patch;
  }
}

void MonocularOdometry::rememberAppearance(const Keyframe& kf,
                                           std::unordered_map<int64_t, ReferencePatch>* patches) {
  for (auto& [id, patch] : *patches) {
    const auto it = map_.find(id);
    if (it == map_.end() || it->second.provisional) continue;
    appearance_[id] = Appearance{patch, kf.index, kf.timestamp_ns, kf.cam_from_world};
  }
}

void MonocularOdometry::captureSeed(const TrackedFrame& frame) {
  if (!reuseEnabled() || keyframes_.empty()) return;
  std::unordered_map<int64_t, ReferencePatch> patches;
  capturePatches(frame, halfResolution(frame.gray), keyframes_.back(), &patches);
  rememberAppearance(keyframes_.back(), &patches);
}

void MonocularOdometry::deactivate(int64_t id, const MapPoint& point) {
  // Only points whose position was estimated from several measurements (they went through
  // a marginalization) and whose appearance is known are worth finding again.
  if (!reuseEnabled() || point.provisional || point.information.trace() <= 0.0) return;
  const auto appearance = appearance_.find(id);
  if (appearance == appearance_.end()) return;
  const Appearance& a = appearance->second;
  InactivePoint p;
  p.position = point.position;
  p.information = point.information;
  p.patch = a.patch;
  p.reference_pose = a.cam_from_world;
  p.last_keyframe = a.keyframe;
  p.last_timestamp_ns = a.timestamp_ns;
  p.in_last_camera = a.cam_from_world.apply(point.position);
  p.normal = (point.position - a.cam_from_world.centerInA()).normalized();
  ++reuse_counts_.deactivated;

  // The same physical point is tracked again and again (a track ends, the corner is
  // detected anew): without merging, the inactive map collects copies that compete for the
  // same tracks. The newer copy replaces the closest one.
  auto duplicate = inactive_.end();
  double closest = config_.reuse_merge_m;
  for (auto it = inactive_.begin(); it != inactive_.end(); ++it) {
    const double distance = (it->second.position - p.position).norm();
    if (distance < closest) {
      closest = distance;
      duplicate = it;
    }
  }
  if (duplicate != inactive_.end()) {
    p.visible = duplicate->second.visible;
    p.found = duplicate->second.found;
    inactive_.erase(duplicate);
    ++reuse_counts_.merged;
  }
  inactive_[id] = p;

  // Over capacity (with some slack, so this does not run for every point): keep the points
  // that were found most often when visible, then the most recent ones.
  const auto limit = static_cast<size_t>(std::max(config_.reuse_max_points, 0));
  if (inactive_.size() <= limit + limit / 10) return;
  std::vector<std::pair<double, int64_t>> score;  // (keep priority, id), lowest first
  for (const auto& [key, q] : inactive_) {
    const double found_ratio = (q.found + 1.0) / (q.visible + 2.0);
    score.emplace_back(found_ratio + 1e-9 * static_cast<double>(q.last_keyframe), key);
  }
  std::sort(score.begin(), score.end());
  for (size_t k = 0; k + limit < score.size(); ++k) inactive_.erase(score[k].second);
}

void MonocularOdometry::searchInactive(const TrackedFrame& frame, const cv::Mat& half, const Keyframe& kf,
                                       OdometryResult* result) {
  result->reuse_ran = true;
  result->reuse_inactive = static_cast<int>(inactive_.size());
  if (inactive_.empty() || kf.observations.empty()) return;

  // Tracks without a map point, in a grid of cells one search radius wide.
  struct Candidate {
    int64_t id = 0;
    Eigen::Vector2d observed;
    cv::Point2f pixel;
    // Best alignment that agrees with the track (highest ZNCC), else the closest one.
    int64_t best = -1;  // inactive point id
    bool agrees = false;
    double agree_px = 1e9;
    double zncc = -1.0;
    Eigen::Vector2d projected;
  };
  const double cell = config_.reuse_radius_px / focal_px_;
  const auto cellOf = [cell](double v) { return static_cast<int64_t>(std::floor(v / cell)); };
  const auto key = [](int64_t cx, int64_t cy) { return cx * 1000003 + cy; };
  std::vector<Candidate> candidates;
  std::unordered_map<int64_t, std::vector<size_t>> grid;
  Eigen::Vector2d lo(1e9, 1e9), hi(-1e9, -1e9);
  for (const auto& f : frame.features) {
    const auto observed = kf.observations.find(f.id);
    if (observed == kf.observations.end()) continue;
    lo = lo.cwiseMin(observed->second);
    hi = hi.cwiseMax(observed->second);
    if (map_.count(f.id)) continue;
    grid[key(cellOf(observed->second.x()), cellOf(observed->second.y()))].push_back(candidates.size());
    Candidate candidate;
    candidate.id = f.id;
    candidate.observed = observed->second;
    candidate.pixel = f.pixel;
    candidates.push_back(candidate);
  }
  result->reuse_new_tracks = static_cast<int>(candidates.size());

  // Project every inactive point; align its patch at the tracks around the projection.
  const Pose& pose = kf.cam_from_world;
  const Eigen::Vector3d center = pose.centerInA();
  const double min_view_cos = std::cos(60.0 * M_PI / 180.0);
  for (auto& [id, point] : inactive_) {
    const Eigen::Vector3d p = pose.apply(point.position);
    if (p.z() <= 0.05) continue;
    const Eigen::Vector2d n = p.head<2>() / p.z();
    if ((n.array() < lo.array()).any() || (n.array() > hi.array()).any()) continue;
    if ((point.position - center).normalized().dot(point.normal) < min_view_cos) continue;
    ++point.visible;
    ++result->reuse_visible;

    // The warp is computed when the first track is near the projection.
    bool warp_known = false, warp_ok = false;
    Eigen::Matrix2d ref_from_cur;

    const int64_t cx = cellOf(n.x()), cy = cellOf(n.y());
    for (int64_t dx = -1; dx <= 1; ++dx) {
      for (int64_t dy = -1; dy <= 1; ++dy) {
        const auto bucket = grid.find(key(cx + dx, cy + dy));
        if (bucket == grid.end()) continue;
        for (size_t c : bucket->second) {
          Candidate& candidate = candidates[c];
          if ((candidate.observed - n).norm() * focal_px_ > config_.reuse_radius_px) continue;
          if (!warp_known) {
            warp_ok = patchWarp(pose, point, focal_px_, &ref_from_cur);
            warp_known = true;
          }
          if (!warp_ok) continue;
          // Start where the projection says the point is, i.e. offset from the track by the drift.
          const Eigen::Vector2d offset = (n - candidate.observed) * focal_px_;
          const cv::Point2f start =
              candidate.pixel + cv::Point2f(static_cast<float>(offset.x()), static_cast<float>(offset.y()));
          const PatchAlignment aligned = alignPatch(frame.gray, half, point.patch, ref_from_cur, start);
          if (!aligned.converged) continue;
          const double agree = cv::norm(aligned.position - candidate.pixel);
          const bool agrees = agree <= config_.reuse_agree_px;
          const bool better = agrees ? (!candidate.agrees || aligned.zncc > candidate.zncc)
                                     : (!candidate.agrees && agree < candidate.agree_px);
          if (!better) continue;
          candidate.best = id;
          candidate.agrees = agrees;
          candidate.agree_px = agree;
          candidate.zncc = aligned.zncc;
          candidate.projected = n;
        }
      }
    }
  }

  // One track per inactive point: the one it correlates with best.
  std::unordered_map<int64_t, size_t> claimed;  // inactive id -> candidate
  for (size_t c = 0; c < candidates.size(); ++c) {
    const Candidate& candidate = candidates[c];
    if (!candidate.agrees || candidate.zncc < config_.reuse_min_zncc) continue;
    const auto it = claimed.find(candidate.best);
    if (it == claimed.end() || candidates[it->second].zncc < candidate.zncc) claimed[candidate.best] = c;
  }

  // Report every track that an alignment converged on. Step 1 only reports; an accepted
  // match stands in for the merge of the later steps by retiring the inactive point (the
  // track gets a new point as before).
  std::vector<int64_t> retired;
  for (size_t c = 0; c < candidates.size(); ++c) {
    const Candidate& candidate = candidates[c];
    if (candidate.best < 0) continue;
    InactivePoint& point = inactive_.at(candidate.best);
    ReuseMatch match;
    match.keyframe_gap = kf.index - point.last_keyframe;
    match.last_timestamp_ns = point.last_timestamp_ns;
    match.in_last_camera = point.in_last_camera;
    match.observed = candidate.observed;
    match.error_px = (candidate.projected - candidate.observed).norm() * focal_px_;
    match.agree_px = candidate.agree_px;
    match.zncc = candidate.zncc;
    const auto depth = kf.depths.find(candidate.id);
    if (depth != kf.depths.end()) {
      match.depth_m = depth->second;
      match.depth_check = depthAgrees(pose.apply(point.position).z(), depth->second) ? 1 : 0;
    }
    const auto claim = claimed.find(candidate.best);
    match.accepted = claim != claimed.end() && claim->second == c && match.depth_check != 0;
    if (match.accepted) retired.push_back(candidate.best);
    result->reuse_matches.push_back(match);
  }
  for (int64_t id : retired) inactive_.erase(id);

  // Controls: up to 20 tracked points whose host keyframe is still in the window.
  int controls = 0;
  for (const auto& [id, observed] : kf.observations) {
    if (controls >= 20) break;
    const auto it = map_.find(id);
    if (it == map_.end() || it->second.provisional || it->second.first_keyframe == kf.index) continue;
    const auto host = std::find_if(keyframes_.begin(), keyframes_.end(),
                                   [&](const Keyframe& k) { return k.index == it->second.first_keyframe; });
    if (host == keyframes_.end()) continue;
    ReuseMatch control;
    control.control = true;
    control.keyframe_gap = kf.index - host->index;
    control.last_timestamp_ns = host->timestamp_ns;
    control.in_last_camera = host->cam_from_world.apply(it->second.position);
    control.observed = observed;
    const Eigen::Vector3d q = pose.apply(it->second.position);
    control.error_px = (q.head<2>() / q.z() - observed).norm() * focal_px_;
    result->reuse_matches.push_back(control);
    ++controls;
  }
}

void MonocularOdometry::retireKeyframe(const Keyframe& kf) { retired_keyframes_[kf.index] = kf.cam_from_world; }

void MonocularOdometry::finishOptimization() { pollBa(nullptr, true); }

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
  Pose reference;
  if (!keyframePose(reference_keyframe, &reference)) return false;
  *cam_from_world = compose(cam_from_reference, reference);
  return true;
}

}  // namespace myvo
