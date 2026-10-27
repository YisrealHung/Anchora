// Copyright 2026 MyVO contributors. SPDX-License-Identifier: Apache-2.0
#include "myvo/odometry/monocular_odometry.hpp"

#include "myvo/calibration/importers.hpp"

#include <opencv2/calib3d.hpp>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <chrono>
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
    if (f.has_normalized) kf.observations[f.id] = Eigen::Vector2d(f.normalized.x, f.normalized.y);
  }
  return kf;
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
  }
  return "?";
}

MonocularOdometry::MonocularOdometry(const OdometryConfig& config, const InitializerConfig& init_config,
                                     double focal_px)
    : config_(config),
      focal_px_(focal_px),
      initializer_(init_config, focal_px),
      optimizer_(config.ba, focal_px) {}

void MonocularOdometry::dropMap() {
  map_.clear();
  keyframes_.clear();
  frames_since_keyframe_ = 0;
  frames_since_init_ = 0;
  probation_ratio_sum_ = 0.0;
  tracked_at_last_keyframe_ = 0;
  optimizer_.reset();
  fixed_keyframes_.clear();
}

void MonocularOdometry::reset() {
  dropMap();
  initializer_.reset();
  state_ = OdometryState::Initializing;
  ++segment_;
}

void MonocularOdometry::startFromInitialization(const TrackedFrame& frame, const InitializationResult& init) {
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
  // The two initialization keyframes fix the gauge (origin and scale) until they leave.
  fixed_keyframes_ = {keyframes_[0].index, keyframes_[1].index};
  tracked_at_last_keyframe_ = static_cast<int>(map_.size());
  state_ = OdometryState::Probation;
}

OdometryResult MonocularOdometry::process(const TrackedFrame& frame) {
  const auto start = std::chrono::steady_clock::now();
  OdometryResult result;
  result.timestamp_ns = frame.timestamp_ns;
  auto finish = [&]() {
    result.state = state_;
    result.segment = segment_;
    result.map_points = static_cast<int>(map_.size());
    result.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return result;
  };

  if (state_ == OdometryState::Initializing) {
    result.init = initializer_.addFrame(frame);
    if (result.init.attempted && result.init.result.success) {
      result.reference_pose_emitted = true;
      result.reference_timestamp_ns = initializer_.reference().timestamp_ns;
      startFromInitialization(frame, result.init.result);
      result.event = OdometryEvent::Initialized;
      result.has_pose = true;
      result.cam_from_world = result.init.result.cur_from_ref;
    }
    return finish();
  }

  // --- 2D-3D correspondences for the landmarks still being tracked.
  std::vector<cv::Point3d> object;
  std::vector<cv::Point2d> image;
  std::vector<int64_t> ids;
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
  }
  result.pnp_correspondences = static_cast<int>(ids.size());

  // --- PnP: EPnP + RANSAC, then Levenberg-Marquardt on the inliers.
  bool ok = static_cast<int>(ids.size()) >= config_.min_pnp_inliers;
  cv::Mat rvec, tvec;
  std::vector<int> inliers;
  if (ok) {
    const cv::Mat identity = cv::Mat::eye(3, 3, CV_64F);
    ok = cv::solvePnPRansac(object, image, identity, cv::noArray(), rvec, tvec, false, 200,
                            static_cast<float>(config_.pnp_threshold_px / focal_px_), 0.999, inliers,
                            cv::SOLVEPNP_EPNP);
    if (ok && inliers.size() >= 6) {
      std::vector<cv::Point3d> inlier_object;
      std::vector<cv::Point2d> inlier_image;
      for (int i : inliers) {
        inlier_object.push_back(object[static_cast<size_t>(i)]);
        inlier_image.push_back(image[static_cast<size_t>(i)]);
      }
      cv::solvePnPRefineLM(inlier_object, inlier_image, identity, cv::noArray(), rvec, tvec);
    }
  }
  result.pnp_inliers = static_cast<int>(inliers.size());
  const double ratio = ids.empty() ? 0.0 : static_cast<double>(inliers.size()) / ids.size();
  bool failed = !ok || result.pnp_inliers < config_.min_pnp_inliers || ratio < config_.min_inlier_ratio;
  // End of probation: the map must have explained the images well on average.
  if (!failed && state_ == OdometryState::Probation) {
    probation_ratio_sum_ += ratio;
    if (frames_since_init_ + 1 >= config_.probation_frames &&
        probation_ratio_sum_ / (frames_since_init_ + 1) < config_.probation_min_mean_inlier_ratio) {
      failed = true;
    }
  }
  if (failed) {
    result.event = state_ == OdometryState::Probation ? OdometryEvent::InitializationRejected
                                                      : OdometryEvent::TrackingLost;
    reset();
    // This frame becomes the reference of the next initialization.
    result.init = initializer_.addFrame(frame);
    return finish();
  }

  cv::Mat R;
  cv::Rodrigues(rvec, R);
  Pose pose;
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) pose.R(r, c) = R.at<double>(r, c);
    pose.t[r] = tvec.at<double>(r);
  }
  result.has_pose = true;
  result.cam_from_world = pose;

  // --- Map maintenance: drop persistent PnP outliers and points nobody needs any more.
  std::vector<bool> is_inlier(ids.size(), false);
  for (int i : inliers) is_inlier[static_cast<size_t>(i)] = true;
  for (size_t i = 0; i < ids.size(); ++i) {
    MapPoint& point = map_[ids[i]];
    if (is_inlier[i]) {
      ++point.observations;
      point.outlier_streak = 0;
      result.inlier_ids.push_back(ids[i]);
    } else {
      // Unrefined landmarks miss the threshold now and then; only persistent outliers go.
      result.outlier_ids.push_back(ids[i]);
      if (++point.outlier_streak >= config_.max_outlier_streak) map_.erase(ids[i]);
    }
  }
  pruneMap(alive);

  if (state_ == OdometryState::Probation && ++frames_since_init_ >= config_.probation_frames) {
    state_ = OdometryState::Tracking;
  }
  ++frames_since_keyframe_;
  if (shouldInsertKeyframe(frame, pose, result.pnp_inliers)) {
    insertKeyframe(frame, pose, &result);
    // The new keyframe is this frame; report its optimized pose.
    result.cam_from_world = keyframes_.back().cam_from_world;
    pruneMap(alive);
  }
  return finish();
}

void MonocularOdometry::pruneMap(const std::unordered_set<int64_t>& alive) {
  // A point whose track ended stays while a window keyframe still has an unused
  // observation of it, for the window optimization.
  std::unordered_map<int64_t, int64_t> newest_observation;
  for (const auto& kf : keyframes_) {
    for (const auto& entry : kf.observations) newest_observation[entry.first] = kf.index;
  }
  for (auto it = map_.begin(); it != map_.end();) {
    const auto seen = newest_observation.find(it->first);
    const bool keep = alive.count(it->first) ||
                      (seen != newest_observation.end() && seen->second > it->second.marginalized_until);
    it = keep ? std::next(it) : map_.erase(it);
  }
}

bool MonocularOdometry::shouldInsertKeyframe(const TrackedFrame&, const Pose& pose, int tracked) const {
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
  result->new_points = triangulateNewPoints(keyframes_.back());

  if (config_.ba.enable_ba) {
    // Without marginalization the gauge has to come from fixing the two oldest keyframes.
    std::unordered_set<int64_t> fixed = fixed_keyframes_;
    if (!config_.ba.enable_marginalization && keyframes_.size() >= 2) {
      fixed = {keyframes_[0].index, keyframes_[1].index};
    }
    result->ba = optimizer_.optimize(keyframes_, map_, fixed);
    result->ba_ran = true;
  }
  while (static_cast<int>(keyframes_.size()) > config_.max_keyframes) {
    if (config_.ba.enable_ba && config_.ba.enable_marginalization) {
      optimizer_.marginalizeOldest(keyframes_, map_, fixed_keyframes_);
    }
    fixed_keyframes_.erase(keyframes_.front().index);
    keyframes_.pop_front();
  }
  frames_since_keyframe_ = 0;
  tracked_at_last_keyframe_ = 0;
  for (const auto& entry : keyframes_.back().observations) {
    if (map_.count(entry.first)) ++tracked_at_last_keyframe_;
  }
}

int MonocularOdometry::triangulateNewPoints(const Keyframe& current) {
  const double max_error = config_.max_reprojection_px / focal_px_;
  int added = 0;
  for (const auto& [id, in_current] : current.observations) {
    if (map_.count(id)) continue;
    // The oldest keyframe that saw this track gives the widest baseline.
    const Keyframe* first = nullptr;
    for (const auto& kf : keyframes_) {
      if (kf.index == current.index) break;
      if (kf.observations.count(id)) {
        first = &kf;
        break;
      }
    }
    if (!first) continue;
    const Eigen::Vector2d& in_first = first->observations.at(id);
    const Pose current_from_first = compose(current.cam_from_world, inverse(first->cam_from_world));

    Eigen::Vector3d X;
    if (!triangulateDlt(in_first, in_current, current_from_first, &X)) continue;
    const Eigen::Vector3d Xc = current_from_first.apply(X);
    if (X.z() <= 0.0 || Xc.z() <= 0.0) continue;
    if ((X.head<2>() / X.z() - in_first).norm() > max_error) continue;
    if ((Xc.head<2>() / Xc.z() - in_current).norm() > max_error) continue;
    if (parallaxDeg(X, current_from_first) < config_.min_triangulation_parallax_deg) continue;

    MapPoint point;
    point.position = inverse(first->cam_from_world).apply(X);
    point.first_keyframe = first->index;
    point.observations = 2;
    map_[id] = point;
    ++added;
  }
  return added;
}

}  // namespace myvo
