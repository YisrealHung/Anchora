// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
// The part of MonocularOdometry that finds points again after their track has ended, by descriptor and at the place
// where the pose expects them (docs/design/22_fixed_keyframes.md).
#include "anchora/frontend/orb_features.hpp"
#include "anchora/geometry/rotation.hpp"
#include "anchora/odometry/monocular_odometry.hpp"
#include "anchora/odometry/rig_pnp.hpp"

#include "odometry_helpers.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Geometry>
#include <opencv2/calib3d.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <future>
#include <iterator>
#include <map>
#include <memory>
#include <unordered_set>
#include <utility>

namespace anchora {

namespace {

constexpr int kMinTracks = 15;       // inliers among the tracks that give a pose to search around
constexpr double kNarrowPx = 8.0;    // search radius around it
constexpr double kWidePx = 30.0;     // around the predicted pose, without one
constexpr int kConfirm = 20;         // landmarks of the local map that show the camera is not lost
constexpr int kMaxHamming = 80;
constexpr double kMaxRatio = 0.9;    // best to second best distance
constexpr size_t kMaxRetired = 60000;

Pose toPose(const cv::Mat& rvec, const cv::Mat& tvec) {
  cv::Mat R;
  cv::Rodrigues(rvec, R);
  Pose p;
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) p.R(r, c) = R.at<double>(r, c);
    p.t[r] = tvec.at<double>(r);
  }
  return p;
}

// Distance in normalized coordinates between the projection of X and x.
double imageError(const Pose& p, const Eigen::Vector3d& X, const Eigen::Vector2d& x) {
  const Eigen::Vector3d q = p.apply(X);
  return q.z() > 1e-6 ? (q.head<2>() / q.z() - x).norm() : 1e9;
}

using PointPair = std::pair<Eigen::Vector3d, Eigen::Vector2d>;  // in the world; its normalized image position

// Gauss-Newton on the reprojection errors from `p` on: Huber at a third of `threshold`; far outliers are left out,
// more of them later on.
Pose refinePose(Pose p, const std::vector<PointPair>& points, double threshold) {
  for (int iteration = 0; iteration < 8; ++iteration) {
    const double huber = threshold / 3.0, cut = threshold * (iteration < 3 ? 3.0 : 1.5);
    Eigen::Matrix<double, 6, 6> H = Eigen::Matrix<double, 6, 6>::Zero();
    Eigen::Matrix<double, 6, 1> b = Eigen::Matrix<double, 6, 1>::Zero();
    int used = 0;
    for (const auto& [X, x] : points) {
      const Eigen::Vector3d q = p.apply(X);
      if (q.z() <= 1e-6) continue;
      const double iz = 1.0 / q.z(), u = q.x() * iz, v = q.y() * iz;
      const Eigen::Vector2d e(u - x.x(), v - x.y());
      const double n = e.norm();
      if (n > cut) continue;
      const double w = n <= huber ? 1.0 : huber / n;
      Eigen::Matrix<double, 2, 6> J;  // left perturbation: rotation, translation
      J << -u * v, 1.0 + u * u, -v, iz, 0.0, -u * iz, -1.0 - v * v, u * v, u, 0.0, iz, -v * iz;
      H.noalias() += w * J.transpose() * J;
      b.noalias() -= w * J.transpose() * e;
      ++used;
    }
    if (used < 10) return p;
    const Eigen::Matrix<double, 6, 1> d = H.ldlt().solve(b);
    if (!d.allFinite()) return p;
    const Eigen::Vector3d r = d.head<3>();
    const double angle = r.norm();
    const Eigen::Matrix3d dR = angle > 1e-12 ? Eigen::AngleAxisd(angle, r / angle).toRotationMatrix()
                                             : Eigen::Matrix3d(Eigen::Matrix3d::Identity());
    p.R = dR * p.R;
    p.t = dR * p.t + d.tail<3>();
    if (iteration >= 4 && d.norm() < 1e-7) break;
  }
  return p;
}

struct RigPoint {
  int camera;
  Eigen::Vector3d world;
  Eigen::Vector2d normalized;
};

// The same with several cameras, for the pose of the first one; errors in its normalized coordinates (`scale`: how
// much longer the focal length of each is).
Pose refineRigPose(Pose p, const std::vector<RigPoint>& points, const RigGeometry& rig, const std::vector<double>& scale,
                   double threshold) {
  for (int iteration = 0; iteration < 8; ++iteration) {
    const double huber = threshold / 3.0, cut = threshold * (iteration < 3 ? 3.0 : 1.5);
    Eigen::Matrix<double, 6, 6> H = Eigen::Matrix<double, 6, 6>::Zero();
    Eigen::Matrix<double, 6, 1> b = Eigen::Matrix<double, 6, 1>::Zero();
    int used = 0;
    for (const RigPoint& m : points) {
      const auto c = static_cast<size_t>(m.camera);
      const Pose& cam = rig.cameras[c].cam_from_ref;
      const Eigen::Vector3d in_ref = p.apply(m.world);
      const Eigen::Vector3d q = cam.R * in_ref + cam.t;
      if (q.z() <= 1e-6) continue;
      const double iz = 1.0 / q.z(), u = q.x() * iz, v = q.y() * iz;
      const Eigen::Vector2d e = scale[c] * Eigen::Vector2d(u - m.normalized.x(), v - m.normalized.y());
      const double n = e.norm();
      if (n > cut) continue;
      const double w = n <= huber ? 1.0 : huber / n;
      Eigen::Matrix<double, 2, 3> projection;
      projection << iz, 0.0, -u * iz, 0.0, iz, -v * iz;
      const Eigen::Matrix<double, 2, 3> by_point = scale[c] * projection * cam.R;
      Eigen::Matrix<double, 2, 6> J;  // left perturbation of the first camera's pose: rotation, translation
      for (int row = 0; row < 2; ++row) J.block<1, 3>(row, 0) = in_ref.cross(by_point.row(row).transpose()).transpose();
      J.rightCols<3>() = by_point;
      H.noalias() += w * J.transpose() * J;
      b.noalias() -= w * J.transpose() * e;
      ++used;
    }
    if (used < 10) return p;
    const Eigen::Matrix<double, 6, 1> d = H.ldlt().solve(b);
    if (!d.allFinite()) return p;
    const Eigen::Vector3d r = d.head<3>();
    const double angle = r.norm();
    const Eigen::Matrix3d dR = angle > 1e-12 ? Eigen::AngleAxisd(angle, r / angle).toRotationMatrix()
                                             : Eigen::Matrix3d(Eigen::Matrix3d::Identity());
    p = {dR * p.R, dR * p.t + d.tail<3>()};
    if (iteration >= 4 && d.norm() < 1e-7) break;
  }
  return p;
}

}  // namespace

const std::vector<OrbKeypoint>& MonocularOdometry::keypointsOf(const TrackedFrame& frame, int camera) {
  return camera == 0 ? frame.keypoints : frame.other_cameras.at(static_cast<size_t>(camera - 1)).keypoints;
}

bool MonocularOdometry::hasKeypoints(const TrackedFrame& frame) const {
  if (!rig_.single() && frame.other_cameras.size() + 1 != rig_.cameras.size()) return false;
  for (int c = 0; c < cameraCount(); ++c) {
    if (!keypointsOf(frame, c).empty()) return true;
  }
  return false;
}

void MonocularOdometry::refreshLocalMap(const std::vector<int64_t>& tracked) {
  if (local_epoch_ != landmark_epoch_ || local_version_ != map_version_) {
    if (local_epoch_ != landmark_epoch_) {
      retired_.clear();  // another map
    } else {  // the map was moved: the points follow their keyframes
      for (auto it = retired_.begin(); it != retired_.end();) {
        Pose p;
        if (!keyframePose(it->second.reference, &p)) {
          it = retired_.erase(it);
          continue;
        }
        it->second.position = inverse(p).apply(it->second.in_reference);
        it->second.normal = p.R.transpose() * it->second.normal_in_reference;
        ++it;
      }
    }
    local_epoch_ = landmark_epoch_;
    local_version_ = map_version_;
    near_keyframe_ = -1;
  }
  local_map_.clear();
  if (!has_last_good_) return;
  // Each point as seen from the camera whose tracks showed it.
  std::vector<Pose> poses;
  std::vector<Eigen::Vector3d> centers;
  for (int c = 0; c < cameraCount(); ++c) {
    poses.push_back(rig_.camFromWorld(c, last_good_pose_));
    centers.push_back(poses.back().centerInA());
  }
  const auto add = [&](int64_t id, const LocalLandmark& q, const Eigen::Vector3d& position) {
    const auto c = static_cast<size_t>(cameraOfTrack(id));
    const Pose& p = poses[c];
    const Eigen::Vector3d view = position - centers[c];
    const double z = p.R.row(2).dot(view), length = view.norm();
    if (z < 0.5 * length || view.dot(q.normal) < 0.5 * length) return;
    local_map_.push_back(q);
    local_map_.back().position = position;
    local_map_.back().id = id;
  };
  // Going through all of them is only needed when a keyframe has been added; the limits are wider for that.
  const int64_t newest = keyframes_.empty() ? -1 : keyframes_.back().index;
  if (near_keyframe_ != newest || newest < 0) {
    near_keyframe_ = newest;
    near_.clear();
    for (const auto& [id, q] : retired_) {
      const auto c = static_cast<size_t>(cameraOfTrack(id));
      const Pose& p = poses[c];
      const Eigen::Vector3d view = q.position - centers[c];
      const double length = view.norm();
      if (length > 2.0 * q.distance || length < 0.5 * q.distance || p.R.row(2).dot(view) < 0.3 * length ||
          view.dot(q.normal) < 0.4 * length) {
        continue;
      }
      near_.push_back(id);
    }
    std::sort(near_.begin(), near_.end());
  }
  for (int64_t id : near_) {
    const auto it = retired_.find(id);
    if (it != retired_.end() && !map_.count(id)) add(id, it->second, it->second.position);
  }
  // In the window still, but its track was not found in this frame.
  const std::unordered_set<int64_t> now(tracked.begin(), tracked.end());
  for (const auto& [id, point] : map_) {
    if (point.provisional || now.count(id)) continue;
    const auto look = looks_.find(id);
    if (look != looks_.end()) add(id, look->second, point.position);
  }
}

std::vector<MonocularOdometry::LocalMatch> MonocularOdometry::matchLocalMap(
    const TrackedFrame& frame, const Pose& pose, double radius_px, const std::vector<std::vector<bool>>& used) const {
  std::vector<std::future<std::vector<LocalMatch>>> others;
  for (int c = 1; c < cameraCount(); ++c) {
    others.push_back(std::async(std::launch::async, [&, c] {
      return matchLocalMapIn(c, frame, rig_.camFromWorld(c, pose), radius_px, used[static_cast<size_t>(c)]);
    }));
  }
  std::vector<LocalMatch> all = matchLocalMapIn(0, frame, pose, radius_px, used[0]);
  for (auto& other : others) {
    const std::vector<LocalMatch> more = other.get();
    all.insert(all.end(), more.begin(), more.end());
  }
  return all;
}

std::vector<MonocularOdometry::LocalMatch> MonocularOdometry::matchLocalMapIn(int camera, const TrackedFrame& frame,
                                                                              const Pose& pose, double radius_px,
                                                                              const std::vector<bool>& used) const {
  const auto& keypoints = keypointsOf(frame, camera);
  if (keypoints.empty()) return {};
  const auto index = static_cast<size_t>(camera);
  const CameraImages* other = camera > 0 ? &frame.other_cameras[index - 1] : nullptr;
  const cv::Mat& gray = other ? other->gray : frame.gray;
  const cv::Mat& depth_m = other ? other->depth_m : frame.depth_m;
  const auto& normalized = other ? other->keypoints_normalized : frame.keypoints_normalized;
  const CameraModelPtr& model = other ? rig_imaging_[index].camera : camera_;
  const DepthSampler* sampler = other ? rig_samplers_[index].get() : depth_sampler_.get();
  constexpr int kCell = 20;
  const int cols = gray.cols / kCell + 1, rows = gray.rows / kCell + 1;
  std::vector<std::vector<int>> grid(static_cast<size_t>(cols * rows));
  for (size_t k = 0; k < keypoints.size(); ++k) {
    if (std::isnan(normalized[k].x)) continue;
    const int x = std::clamp(static_cast<int>(keypoints[k].pixel.x) / kCell, 0, cols - 1);
    const int y = std::clamp(static_cast<int>(keypoints[k].pixel.y) / kCell, 0, rows - 1);
    grid[static_cast<size_t>(y * cols + x)].push_back(static_cast<int>(k));
  }
  const Eigen::Vector3d center = pose.centerInA();
  const double log_scale = std::log(static_cast<double>(config_.orb.scale_factor));
  const auto cell = [](double v) { return static_cast<int>(std::floor(v / kCell)); };
  // Calls f(k) for the keypoints within r of uv.
  const auto around = [&](const Eigen::Vector2d& uv, double r, const auto& f) {
    for (int y = std::max(0, cell(uv.y() - r)); y <= std::min(rows - 1, cell(uv.y() + r)); ++y) {
      for (int x = std::max(0, cell(uv.x() - r)); x <= std::min(cols - 1, cell(uv.x() + r)); ++x) {
        for (int k : grid[static_cast<size_t>(y * cols + x)]) {
          const cv::Point2f& o = keypoints[static_cast<size_t>(k)].pixel;
          if (std::hypot(o.x - uv.x(), o.y - uv.y()) <= r) f(static_cast<size_t>(k));
        }
      }
    }
  };
  // The keypoints are described in the image itself. A landmark that was seen from further away covers more of it
  // now: for these the keypoints around are described again in a smaller image. Each does for three levels.
  struct Expected {
    const LocalLandmark* landmark;
    double z;
    Eigen::Vector2d uv;
    double radius;
    size_t scale;  // of kScales
  };
  constexpr std::array<int, 3> kScales{0, 3, 6};
  std::vector<Expected> expected;
  std::array<std::vector<Descriptor>, kScales.size()> descriptors;
  std::array<std::vector<char>, kScales.size()> described;
  for (const LocalLandmark& q : local_map_) {
    if (cameraOfTrack(q.id) != camera) continue;
    const Eigen::Vector3d p = pose.apply(q.position);
    if (p.z() <= 0.05) continue;
    Eigen::Vector2d uv;
    if (!model->project(p, &uv)) continue;
    if (uv.x() < 0 || uv.y() < 0 || uv.x() >= gray.cols || uv.y() >= gray.rows) continue;
    const double view = (q.position - center).norm();
    const int level = std::clamp(q.octave + static_cast<int>(std::lround(std::log(q.distance / view) / log_scale)), 0,
                                 config_.orb.levels - 1);
    const double r = radius_px * std::pow(config_.orb.scale_factor, std::min(level, 4));
    const size_t scale = level < 2 ? 0 : level < 5 ? 1 : 2;
    expected.push_back({&q, p.z(), uv, r, scale});
    if (scale == 0) continue;
    described[scale].resize(keypoints.size(), 0);
    around(uv, r, [&](size_t k) { described[scale][k] = 1; });
  }
  for (size_t s = 1; s < kScales.size(); ++s) {
    std::vector<size_t> wanted;
    std::vector<cv::Point2f> pixels;
    for (size_t k = 0; k < described[s].size(); ++k) {
      if (!described[s][k]) continue;
      wanted.push_back(k);
      pixels.push_back(keypoints[k].pixel);
    }
    if (wanted.empty()) continue;
    std::vector<bool> ok;
    const std::vector<OrbKeypoint> smaller = describeAt(gray, pixels, &ok, kScales[s], config_.orb.scale_factor);
    descriptors[s].resize(keypoints.size());
    for (size_t i = 0; i < wanted.size(); ++i) {
      descriptors[s][wanted[i]] = smaller[i].descriptor;
      described[s][wanted[i]] = ok[i] ? 1 : 0;
    }
  }
  const auto own = std::find_if(frame.features.begin(), frame.features.end(),
                                [&](const TrackedFeature& f) { return cameraOfTrack(f.id) == camera; });
  const auto first_feature = static_cast<size_t>(own - frame.features.begin());
  std::vector<int> owner(keypoints.size(), -1), distance(keypoints.size(), 257);
  std::vector<LocalMatch> candidates;
  for (const Expected& e : expected) {
    const LocalLandmark& q = *e.landmark;
    int best = 257, second = 257, at = -1;
    around(e.uv, e.radius, [&](size_t k) {
      if (e.scale > 0 && !described[e.scale][k]) return;
      const int d = hammingDistance(e.scale > 0 ? descriptors[e.scale][k] : keypoints[k].descriptor, q.descriptor);
      // The same corner twice does not compete.
      const bool another = at < 0 || cv::norm(keypoints[static_cast<size_t>(at)].pixel - keypoints[k].pixel) > 4.0;
      if (d < best) {
        if (another) second = best;
        best = d;
        at = static_cast<int>(k);
      } else if (d < second && another) {
        second = d;
      }
    });
    if (at < 0 || best > kMaxHamming || best > kMaxRatio * second) continue;
    const auto k = static_cast<size_t>(at);
    if (used[k] || best >= distance[k]) continue;
    if (sampler && !depth_m.empty()) {
      const double measured = sampler->sample(depth_m, keypoints[k].pixel);
      if (measured > 0.0 && !depthAgrees(e.z, measured, camera)) continue;
    } else if (sampler && sampler->stereo()) {  // keypoint k is feature k of this camera
      const double measured = frame.features[first_feature + k].depth_m;
      if (measured > 0.0 && !depthAgrees(e.z, measured, camera)) continue;
    }
    distance[k] = best;
    owner[k] = static_cast<int>(candidates.size());
    const cv::Point2f& n = normalized[k];
    candidates.push_back({camera, at, q.position, {n.x, n.y}, q.id});
  }
  std::vector<LocalMatch> out;
  for (int i : owner) {
    if (i >= 0) out.push_back(candidates[static_cast<size_t>(i)]);
  }
  return out;
}

bool MonocularOdometry::refineWithLocalMap(const TrackedFrame& frame, const TrackedPoints& tracks, bool* ok,
                                           cv::Mat* rvec, cv::Mat* tvec, std::vector<int>* inliers,
                                           std::vector<LocalMatch>* found, OdometryResult* result) const {
  if (local_map_.empty()) return false;
  const double threshold = tracks.threshold;
  const size_t n = tracks.ids.size();
  const auto trackPoint = [&](size_t i) {
    return Eigen::Vector3d(tracks.object[i].x, tracks.object[i].y, tracks.object[i].z);
  };
  const auto trackPixel = [&](size_t i) { return Eigen::Vector2d(tracks.image[i].x, tracks.image[i].y); };
  // Errors count in the normalized coordinates of the first camera.
  std::vector<double> scale{1.0};
  for (int c = 1; c < cameraCount(); ++c) scale.push_back(rig_.cameras[static_cast<size_t>(c)].focal_px / rig_.cameras[0].focal_px);
  const auto cameraPoses = [&](const Pose& p) {
    std::vector<Pose> out;
    for (int c = 0; c < cameraCount(); ++c) out.push_back(rig_.camFromWorld(c, p));
    return out;
  };
  const auto errorIn = [&](const std::vector<Pose>& poses, int camera, const Eigen::Vector3d& X, const Eigen::Vector2d& x) {
    const auto c = static_cast<size_t>(camera);
    return scale[c] * imageError(poses[c], X, x);
  };
  const auto trackInliers = [&](const Pose& p) {
    const std::vector<Pose> poses = cameraPoses(p);
    std::vector<int> in;
    for (size_t i = 0; i < n; ++i) {
      if (errorIn(poses, cameraOfTrack(tracks.ids[i]), trackPoint(i), trackPixel(i)) <= threshold) in.push_back(static_cast<int>(i));
    }
    return in;
  };
  std::vector<std::vector<bool>> used;
  for (int c = 0; c < cameraCount(); ++c) used.emplace_back(keypointsOf(frame, c).size(), false);
  // A motion a handheld camera can make since the last good pose.
  const auto plausible = [&](const Pose& p) {
    if (!has_last_good_) return true;
    const double dt = std::max(static_cast<double>(frame.timestamp_ns - last_good_timestamp_ns_) * 1e-9, 1e-3);
    return (p.centerInA() - last_good_pose_.centerInA()).norm() <= 2.0 * dt + 0.05 &&
           rotationAngleDeg(p.R, last_good_pose_.R) <= 360.0 * dt + 2.0;
  };

  Pose start;
  bool have = false;
  if (*ok && static_cast<int>(inliers->size()) >= kMinTracks) {
    start = toPose(*rvec, *tvec);
    have = plausible(start);
  }
  if (!have && has_last_good_ && state_ == OdometryState::Tracking) {
    // The tracks give no pose: search around the predicted one.
    result->local_predicted = true;
    Pose predicted = last_good_pose_;
    if (last_motion_ns_ == last_good_timestamp_ns_) predicted = compose(last_motion_, last_good_pose_);
    const std::vector<LocalMatch> wide = matchLocalMap(frame, predicted, kWidePx, used);
    std::vector<cv::Point3d> X;
    std::vector<cv::Point2d> x;
    std::vector<RigMatch> rig_matches;
    if (!rig_.single()) {
      for (const LocalMatch& m : wide) rig_matches.push_back({m.position, m.observed, m.camera});
      for (size_t i = 0; i < n; ++i) {
        if (!tracks.provisional[i]) rig_matches.push_back({trackPoint(i), trackPixel(i), cameraOfTrack(tracks.ids[i])});
      }
      const RigPnpResult solved = solveRigPnp(rig_matches, rig_, threshold * rig_.cameras[0].focal_px, 200, &predicted);
      start = solved.ref_from_world;
      have = rig_matches.size() >= 15 && solved.found && solved.inliers.size() >= 10 && plausible(start);
    }
    for (const LocalMatch& m : wide) {
      X.emplace_back(m.position.x(), m.position.y(), m.position.z());
      x.emplace_back(m.observed.x(), m.observed.y());
    }
    for (size_t i = 0; i < n; ++i) {
      if (tracks.provisional[i]) continue;
      X.push_back(tracks.object[i]);
      x.push_back(tracks.image[i]);
    }
    cv::Mat r, t;
    std::vector<int> agree;
    if (rig_.single() && X.size() >= 15 && solvePnPRansacSafe(X, x, 200, threshold, &r, &t, &agree) && agree.size() >= 10) {
      start = toPose(r, t);
      have = plausible(start);
    }
  }
  if (!have) return false;

  // Keypoints of tracks that agree are taken, except those of young points: such a point may be an old one that has
  // got a new track.
  const std::vector<int> before = trackInliers(start);
  std::unordered_map<int64_t, int> keypoint_of;
  for (const auto& f : frame.features) keypoint_of[f.id] = f.keypoint;
  for (int i : before) {
    const int64_t id = tracks.ids[static_cast<size_t>(i)];
    if (!views_.count(id) && map_.at(id).observations < 30) continue;
    const int k = keypoint_of[id];
    if (k >= 0) used[static_cast<size_t>(cameraOfTrack(id))][static_cast<size_t>(k)] = true;
  }
  const std::vector<LocalMatch> local = matchLocalMap(frame, start, kNarrowPx, used);

  Pose refined;
  if (rig_.single()) {
    std::vector<PointPair> points;
    points.reserve(n + local.size());
    for (size_t i = 0; i < n; ++i) {
      if (!tracks.provisional[i]) points.emplace_back(trackPoint(i), trackPixel(i));
    }
    for (const LocalMatch& m : local) points.emplace_back(m.position, m.observed);
    refined = refinePose(start, points, threshold);
  } else {
    std::vector<RigPoint> points;
    points.reserve(n + local.size());
    for (size_t i = 0; i < n; ++i) {
      if (!tracks.provisional[i]) points.push_back({cameraOfTrack(tracks.ids[i]), trackPoint(i), trackPixel(i)});
    }
    for (const LocalMatch& m : local) points.push_back({m.camera, m.position, m.observed});
    refined = refineRigPose(start, points, rig_, scale, threshold);
  }

  const auto countLocal = [&](const Pose& p) {
    const std::vector<Pose> poses = cameraPoses(p);
    return static_cast<int>(std::count_if(local.begin(), local.end(), [&](const LocalMatch& m) {
      return errorIn(poses, m.camera, m.position, m.observed) <= threshold;
    }));
  };
  std::vector<int> after = trackInliers(refined);
  const int at_start = countLocal(start), at_refined = countLocal(refined);
  const bool better = plausible(refined) && at_refined + after.size() >= at_start + before.size();
  const Pose& chosen = better ? refined : start;
  result->local_matches = static_cast<int>(local.size());
  result->local_inliers = better ? at_refined : at_start;
  if (better || result->local_predicted) {
    *inliers = better ? std::move(after) : before;
    cv::Mat R(3, 3, CV_64F);
    tvec->create(3, 1, CV_64F);
    for (int a = 0; a < 3; ++a) {
      for (int b = 0; b < 3; ++b) R.at<double>(a, b) = chosen.R(a, b);
      tvec->at<double>(a) = chosen.t[a];
    }
    cv::Rodrigues(R, *rvec);
    *ok = true;
  }
  const std::vector<Pose> poses = cameraPoses(chosen);
  for (const LocalMatch& m : local) {
    if (errorIn(poses, m.camera, m.position, m.observed) <= threshold) found->push_back(m);
  }
  return result->local_inliers >= kConfirm && plausible(chosen);
}

void MonocularOdometry::updateLocalMap(const TrackedFrame& frame, const Pose& pose, const std::vector<LocalMatch>& found,
                                       OdometryResult* result) {
  std::map<std::pair<int, int>, int64_t> track_of;  // camera and keypoint -> track
  for (const auto& f : frame.features) {
    if (f.keypoint >= 0) track_of[{cameraOfTrack(f.id), f.keypoint}] = f.id;
  }
  for (const LocalMatch& m : found) {
    const auto track = track_of.find({m.camera, m.keypoint});
    if (track != track_of.end() && mergePoint(m.id, track->second, pose, result)) ++result->local_merged;
  }
  std::vector<Eigen::Vector3d> centers;
  for (int c = 0; c < cameraCount(); ++c) centers.push_back(rig_.camFromWorld(c, pose).centerInA());
  for (const auto& f : frame.features) {
    if (f.keypoint < 0) continue;
    const auto it = map_.find(f.id);
    if (it == map_.end() || it->second.outlier_streak > 0) continue;
    const int camera = cameraOfTrack(f.id);
    const Eigen::Vector3d view = it->second.position - centers[static_cast<size_t>(camera)];
    const OrbKeypoint& k = keypointsOf(frame, camera)[static_cast<size_t>(f.keypoint)];
    LocalLandmark& look = looks_[f.id];
    look = LocalLandmark{};
    look.position = it->second.position;
    look.normal = view.normalized();
    look.descriptor = k.descriptor;
    look.octave = k.octave;
    look.distance = view.norm();
    look.last_keyframe = keyframes_.empty() ? 0 : keyframes_.back().index;
    look.id = f.id;
  }
}

void MonocularOdometry::rename(Keyframe* kf, int64_t from, int64_t to) {
  const auto it = kf->observations.find(from);
  if (it != kf->observations.end()) {
    kf->observations.emplace(to, it->second);
    kf->observations.erase(from);
  }
  const auto depth = kf->depths.find(from);
  if (depth != kf->depths.end()) {
    kf->depths.emplace(to, depth->second);
    kf->depths.erase(from);
  }
}

void MonocularOdometry::retirePoint(int64_t id, const MapPoint& point, int64_t reference) {
  const auto look = looks_.find(id);
  Pose p;
  if (look == looks_.end() || point.provisional || point.outlier_streak > 0 || point.observations < 3 ||
      !keyframePose(reference, &p)) {
    return;
  }
  LocalLandmark q = look->second;
  q.position = point.position;
  q.reference = reference;
  q.in_reference = p.apply(point.position);
  q.normal_in_reference = p.R * q.normal;
  const auto views = views_.find(id);
  if (views != views_.end()) {
    q.views = std::make_shared<std::vector<OuterView>>(std::move(views->second));
    views_.erase(views);
  }
  retired_[id] = std::move(q);
  near_.push_back(id);
}

void MonocularOdometry::retireWindow() {
  pollBa(nullptr, true);
  std::unordered_map<int64_t, int64_t> newest;
  for (const auto& kf : keyframes_) {
    // Only the views: the keyframe itself is retired, and its observations stored, when the map is dropped.
    recordViews(kf);
    for (const auto& entry : kf.observations) newest[entry.first] = kf.index;
  }
  for (const auto& [id, point] : map_) {
    const auto it = newest.find(id);
    if (it != newest.end()) retirePoint(id, point, it->second);
  }
}

void MonocularOdometry::resumePoints(const std::unordered_set<int64_t>& ids) {
  local_epoch_ = landmark_epoch_;  // the same world: the retired points stay valid
  for (int64_t id : ids) {
    const auto old = retired_.find(id);
    const auto it = map_.find(id);
    if (old == retired_.end() || it == map_.end()) continue;
    it->second.position = old->second.position;
    if (old->second.views) views_[id] = *old->second.views;
    retired_.erase(old);
  }
}

bool MonocularOdometry::mergePoint(int64_t old, int64_t track, const Pose& pose, OdometryResult* result) {
  if (old == track) return false;
  const auto retired = retired_.find(old);
  const auto in_window = map_.find(old);
  if (retired == retired_.end() && in_window == map_.end()) return false;  // merged already
  const Eigen::Vector3d position = retired != retired_.end() ? retired->second.position : in_window->second.position;
  const auto now = map_.find(track);
  if (now != map_.end() && !now->second.provisional) {
    const double z = trackingCamera(track, pose).apply(position).z();
    if ((now->second.position - position).norm() > 0.02 + 0.02 * z) return false;
  }
  for (const auto& kf : keyframes_) {
    if (kf.observations.count(old) && kf.observations.count(track)) return false;  // two points after all
  }
  std::vector<OuterView> views;
  if (retired != retired_.end()) {
    if (retired->second.views) views = *retired->second.views;
  } else if (views_.count(old)) {
    views = views_.at(old);
  }
  const auto own = views_.find(track);
  if (own != views_.end()) views.insert(views.end(), own->second.begin(), own->second.end());
  std::sort(views.begin(), views.end(), [](const OuterView& a, const OuterView& b) { return a.keyframe < b.keyframe; });
  views.erase(std::unique(views.begin(), views.end(),
                          [](const OuterView& a, const OuterView& b) { return a.keyframe == b.keyframe; }),
              views.end());

  MapPoint point;
  if (in_window != map_.end()) {
    point = in_window->second;
  } else {
    point.first_keyframe = retired->second.reference;
  }
  point.position = position;
  point.observations = std::max(point.observations, 3);
  point.outlier_streak = 0;
  point.provisional = false;
  for (auto& kf : keyframes_) rename(&kf, old, track);
  if (ba_job_.valid()) {
    renamed_during_ba_.emplace_back(old, track);
    removed_during_ba_.insert(old);
    removed_during_ba_.insert(track);
  }
  if (now == map_.end()) result->inlier_ids.push_back(track);
  map_[track] = point;
  if (views.empty()) {
    views_.erase(track);
  } else {
    views_[track] = std::move(views);
  }
  views_.erase(old);
  const auto look = looks_.find(old);
  if (look != looks_.end()) {
    looks_[track] = look->second;
  } else if (retired != retired_.end()) {
    looks_[track] = retired->second;
  }
  looks_.erase(old);
  retired_.erase(old);
  map_.erase(old);
  return true;
}

void MonocularOdometry::limitRetired() {
  if (retired_.size() <= kMaxRetired + kMaxRetired / 10) return;
  std::vector<std::pair<int64_t, int64_t>> age;
  for (const auto& [id, q] : retired_) age.emplace_back(q.last_keyframe, id);
  std::sort(age.begin(), age.end());
  for (size_t k = 0; k + kMaxRetired < age.size(); ++k) retired_.erase(age[k].second);
}

}  // namespace anchora
