// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/evaluation/trajectory.hpp"

#include "anchora/common/time.hpp"
#include "anchora/geometry/two_view.hpp"

#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace anchora {

namespace {

// Index of the ground-truth pose nearest to t, or -1 when none is within max_dt.
int nearestPose(const TrajectorySegment& gt, int64_t t, int64_t max_dt_ns) {
  const auto it = std::lower_bound(gt.begin(), gt.end(), t,
                                   [](const StampedPose& p, int64_t value) { return p.timestamp_ns < value; });
  int best = -1;
  int64_t best_dt = max_dt_ns + 1;
  for (auto candidate : {it - 1, it}) {
    if (candidate < gt.begin() || candidate >= gt.end()) continue;
    const int64_t dt = std::llabs(candidate->timestamp_ns - t);
    if (dt < best_dt) {
      best_dt = dt;
      best = static_cast<int>(candidate - gt.begin());
    }
  }
  return best_dt <= max_dt_ns ? best : -1;
}

double median(std::vector<double> v) {
  if (v.empty()) return 0.0;
  const auto mid = v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2);
  std::nth_element(v.begin(), mid, v.end());
  return *mid;
}

}  // namespace

std::vector<TrajectorySegment> readTumTrajectory(const std::string& path) {
  std::ifstream file(path);
  if (!file) throw std::runtime_error("cannot open " + path);
  std::vector<TrajectorySegment> segments(1);
  std::string line;
  while (std::getline(file, line)) {
    if (line.rfind("# segment", 0) == 0) {
      if (!segments.back().empty()) segments.emplace_back();
      continue;
    }
    if (line.empty() || line[0] == '#') continue;
    std::istringstream fields(line);
    std::string stamp;
    double tx, ty, tz, qx, qy, qz, qw;
    if (!(fields >> stamp >> tx >> ty >> tz >> qx >> qy >> qz >> qw)) {
      throw std::runtime_error(path + ": malformed line: " + line);
    }
    StampedPose pose;
    pose.timestamp_ns = parseSecondsToNs(stamp);
    pose.p = Eigen::Vector3d(tx, ty, tz);
    pose.R = Eigen::Quaterniond(qw, qx, qy, qz).normalized().toRotationMatrix();
    segments.back().push_back(pose);
  }
  if (segments.back().empty()) segments.pop_back();
  for (auto& s : segments) {
    std::sort(s.begin(), s.end(), [](const auto& a, const auto& b) { return a.timestamp_ns < b.timestamp_ns; });
  }
  return segments;
}

void writeTumPose(std::ostream& out, const StampedPose& pose) {
  const Eigen::Quaterniond q(pose.R);
  out << formatNsAsSeconds(pose.timestamp_ns) << std::setprecision(9) << " " << pose.p.x() << " " << pose.p.y()
      << " " << pose.p.z() << " " << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << "\n";
}

Similarity alignTrajectories(const std::vector<Eigen::Vector3d>& source, const std::vector<Eigen::Vector3d>& target,
                             bool with_scale) {
  if (source.size() != target.size() || source.size() < 3) {
    throw std::invalid_argument("alignment needs at least 3 matched positions");
  }
  Eigen::Matrix3Xd src(3, source.size()), dst(3, target.size());
  for (size_t i = 0; i < source.size(); ++i) {
    src.col(static_cast<Eigen::Index>(i)) = source[i];
    dst.col(static_cast<Eigen::Index>(i)) = target[i];
  }
  const Eigen::Matrix4d T = Eigen::umeyama(src, dst, with_scale);
  Similarity s;
  s.scale = T.block<3, 1>(0, 0).norm();
  s.R = T.block<3, 3>(0, 0) / s.scale;
  s.t = T.block<3, 1>(0, 3);
  return s;
}

SegmentEvaluation evaluateSegment(const TrajectorySegment& estimate, const TrajectorySegment& groundtruth,
                                  const EvaluationOptions& options) {
  SegmentEvaluation result;
  result.poses = static_cast<int>(estimate.size());
  if (estimate.empty()) return result;
  result.duration_s = static_cast<double>(estimate.back().timestamp_ns - estimate.front().timestamp_ns) * 1e-9;

  const auto max_dt = static_cast<int64_t>(options.max_dt_s * 1e9);
  std::vector<const StampedPose*> est, gt;
  for (const auto& pose : estimate) {
    const int k = nearestPose(groundtruth, pose.timestamp_ns, max_dt);
    if (k < 0) continue;
    est.push_back(&pose);
    gt.push_back(&groundtruth[static_cast<size_t>(k)]);
  }
  result.matched = static_cast<int>(est.size());
  if (result.matched < 3) return result;
  for (size_t i = 1; i < gt.size(); ++i) result.length_m += (gt[i]->p - gt[i - 1]->p).norm();

  // --- ATE after Sim(3) / SE(3) alignment.
  std::vector<Eigen::Vector3d> source, target;
  for (size_t i = 0; i < est.size(); ++i) {
    source.push_back(est[i]->p);
    target.push_back(gt[i]->p);
  }
  result.alignment = alignTrajectories(source, target, options.with_scale);
  std::vector<double> errors;
  double sum_sq = 0.0;
  for (size_t i = 0; i < source.size(); ++i) {
    const double e = (result.alignment.apply(source[i]) - target[i]).norm();
    errors.push_back(e);
    sum_sq += e * e;
  }
  result.ate_rmse_m = std::sqrt(sum_sq / errors.size());
  result.ate_mean_m = std::accumulate(errors.begin(), errors.end(), 0.0) / errors.size();
  result.ate_median_m = median(errors);
  result.ate_max_m = *std::max_element(errors.begin(), errors.end());

  // --- RPE over a fixed time step; relative motions are frame independent except for scale.
  const auto delta = static_cast<int64_t>(options.rpe_delta_s * 1e9);
  double trans_sq = 0.0, rot_sq = 0.0;
  size_t j = 0;
  for (size_t i = 0; i < est.size(); ++i) {
    j = std::max(j, i + 1);
    while (j < est.size() && est[j]->timestamp_ns - est[i]->timestamp_ns < delta) ++j;
    if (j >= est.size()) break;
    const Eigen::Matrix3d R_est = est[i]->R.transpose() * est[j]->R;
    const Eigen::Vector3d t_est = result.alignment.scale * (est[i]->R.transpose() * (est[j]->p - est[i]->p));
    const Eigen::Matrix3d R_gt = gt[i]->R.transpose() * gt[j]->R;
    const Eigen::Vector3d t_gt = gt[i]->R.transpose() * (gt[j]->p - gt[i]->p);
    // Error transform E = rel_gt^-1 * rel_est.
    const Eigen::Vector3d e_t = R_gt.transpose() * (t_est - t_gt);
    trans_sq += e_t.squaredNorm();
    const double e_r = rotationAngleDeg(R_est, R_gt);
    rot_sq += e_r * e_r;
    ++result.rpe_pairs;
  }
  if (result.rpe_pairs > 0) {
    result.rpe_translation_rmse_m = std::sqrt(trans_sq / result.rpe_pairs);
    result.rpe_rotation_rmse_deg = std::sqrt(rot_sq / result.rpe_pairs);
  }
  return result;
}

}  // namespace anchora
