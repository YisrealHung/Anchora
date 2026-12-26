// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/odometry/rig_pnp.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Geometry>
#include <opencv2/calib3d.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <random>

namespace anchora {

namespace {

constexpr size_t kSample = 4;  // three for the solver, one to choose among its solutions

double errorPx(const RigMatch& m, const std::vector<Pose>& poses, const RigGeometry& rig) {
  const Eigen::Vector3d p = poses[static_cast<size_t>(m.camera)].apply(m.world);
  if (p.z() <= 1e-6) return std::numeric_limits<double>::infinity();
  return rig.cameras[static_cast<size_t>(m.camera)].focal_px * (p.head<2>() / p.z() - m.normalized).norm();
}

std::vector<Pose> cameraPoses(const RigGeometry& rig, const Pose& ref_from_world) {
  std::vector<Pose> poses;
  for (size_t c = 0; c < rig.cameras.size(); ++c) poses.push_back(rig.camFromWorld(static_cast<int>(c), ref_from_world));
  return poses;
}

// Rig poses that explain three matches of one camera; the one that fits the fourth best.
bool minimalPose(const std::vector<RigMatch>& matches, const std::array<int, kSample>& sample, const RigGeometry& rig,
                 Pose* ref_from_world) {
  std::vector<cv::Point3d> object;
  std::vector<cv::Point2d> image;
  for (size_t i = 0; i < 3; ++i) {
    const RigMatch& m = matches[static_cast<size_t>(sample[i])];
    object.emplace_back(m.world.x(), m.world.y(), m.world.z());
    image.emplace_back(m.normalized.x(), m.normalized.y());
  }
  std::vector<cv::Mat> rvecs, tvecs;
  try {
    cv::solveP3P(object, image, cv::Mat::eye(3, 3, CV_64F), cv::noArray(), rvecs, tvecs, cv::SOLVEPNP_AP3P);
  } catch (const cv::Exception&) {  // a degenerate sample
    return false;
  }
  const RigMatch& check = matches[static_cast<size_t>(sample[3])];
  double best = std::numeric_limits<double>::infinity();
  for (size_t s = 0; s < rvecs.size(); ++s) {
    cv::Mat R;
    cv::Rodrigues(rvecs[s], R);
    Pose cam;
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) cam.R(r, c) = R.at<double>(r, c);
      cam.t[r] = tvecs[s].at<double>(r);
    }
    if (!cam.R.allFinite() || !cam.t.allFinite()) continue;
    const Eigen::Vector3d p = cam.apply(check.world);
    if (p.z() <= 1e-6) continue;
    const double error = (p.head<2>() / p.z() - check.normalized).squaredNorm();
    if (error >= best) continue;
    best = error;
    const Pose& c = rig.cameras[static_cast<size_t>(check.camera)].cam_from_ref;
    *ref_from_world = {c.R.transpose() * cam.R, c.R.transpose() * (cam.t - c.t)};
  }
  return std::isfinite(best);
}

// Gauss-Newton on the pose of the reference with a Huber loss.
void refine(const std::vector<RigMatch>& matches, const std::vector<int>& used, const RigGeometry& rig,
            double huber_px, Pose* pose) {
  for (int iteration = 0; iteration < 10; ++iteration) {
    Eigen::Matrix<double, 6, 6> H = Eigen::Matrix<double, 6, 6>::Zero();
    Eigen::Matrix<double, 6, 1> b = Eigen::Matrix<double, 6, 1>::Zero();
    for (int i : used) {
      const RigMatch& m = matches[static_cast<size_t>(i)];
      const RigCamera& camera = rig.cameras[static_cast<size_t>(m.camera)];
      const Eigen::Vector3d in_ref = pose->apply(m.world);
      const Eigen::Vector3d p = camera.cam_from_ref.apply(in_ref);
      if (p.z() <= 1e-6) continue;
      const Eigen::Vector2d r = camera.focal_px * (p.head<2>() / p.z() - m.normalized);
      Eigen::Matrix<double, 2, 3> projection;
      projection << 1.0 / p.z(), 0.0, -p.x() / (p.z() * p.z()), 0.0, 1.0 / p.z(), -p.y() / (p.z() * p.z());
      Eigen::Matrix<double, 3, 6> motion;  // of the point in the reference, for [rotation, translation]
      motion << 0.0, in_ref.z(), -in_ref.y(), 1.0, 0.0, 0.0, -in_ref.z(), 0.0, in_ref.x(), 0.0, 1.0, 0.0, in_ref.y(),
          -in_ref.x(), 0.0, 0.0, 0.0, 1.0;
      const Eigen::Matrix<double, 2, 6> J = camera.focal_px * projection * camera.cam_from_ref.R * motion;
      const double e = r.norm();
      const double w = e > huber_px ? huber_px / e : 1.0;
      H += w * J.transpose() * J;
      b += w * J.transpose() * r;
    }
    const Eigen::Matrix<double, 6, 1> step = H.ldlt().solve(-b);
    if (!step.allFinite()) return;
    const double angle = step.head<3>().norm();
    const Eigen::Matrix3d R =
        angle > 0.0 ? Eigen::AngleAxisd(angle, step.head<3>() / angle).toRotationMatrix() : Eigen::Matrix3d::Identity();
    *pose = {R * pose->R, R * pose->t + step.tail<3>()};
    if (step.norm() < 1e-9) return;
  }
}

}  // namespace

std::vector<int> rigInliers(const std::vector<RigMatch>& matches, const RigGeometry& rig, const Pose& ref_from_world,
                            double threshold_px) {
  const std::vector<Pose> poses = cameraPoses(rig, ref_from_world);
  std::vector<int> inliers;
  for (size_t i = 0; i < matches.size(); ++i) {
    if (errorPx(matches[i], poses, rig) <= threshold_px) inliers.push_back(static_cast<int>(i));
  }
  return inliers;
}

RigPnpResult solveRigPnp(const std::vector<RigMatch>& matches, const RigGeometry& rig, double threshold_px,
                         int max_iterations, const Pose* guess) {
  RigPnpResult result;
  // A sample comes from one camera, each camera with the frequency of its matches.
  std::vector<std::vector<int>> by_camera(rig.cameras.size());
  for (size_t i = 0; i < matches.size(); ++i) {
    by_camera[static_cast<size_t>(matches[i].camera)].push_back(static_cast<int>(i));
  }
  std::vector<double> weights;
  for (const auto& c : by_camera) weights.push_back(c.size() >= kSample ? static_cast<double>(c.size()) : 0.0);
  const bool samples = std::any_of(weights.begin(), weights.end(), [](double w) { return w > 0.0; });

  const auto consider = [&](const Pose& pose) {
    std::vector<int> inliers = rigInliers(matches, rig, pose, threshold_px);
    if (inliers.size() <= result.inliers.size()) return;
    result.inliers = std::move(inliers);
    result.ref_from_world = pose;
  };
  if (guess) consider(*guess);
  std::mt19937 rng(0);  // the same input gives the same pose
  double needed = max_iterations;
  if (samples) {
    std::discrete_distribution<size_t> camera(weights.begin(), weights.end());
    for (int i = 0; i < max_iterations && i < needed; ++i) {
      const std::vector<int>& from = by_camera[camera(rng)];
      std::array<int, kSample> sample{};
      std::uniform_int_distribution<size_t> pick(0, from.size() - 1);
      for (size_t k = 0; k < kSample; ++k) {
        do {
          sample[k] = from[pick(rng)];
        } while (std::find(sample.begin(), sample.begin() + static_cast<std::ptrdiff_t>(k), sample[k]) !=
                 sample.begin() + static_cast<std::ptrdiff_t>(k));
      }
      Pose pose;
      if (!minimalPose(matches, sample, rig, &pose)) continue;
      consider(pose);
      // Enough to have drawn one sample without an outlier with 99.9 %.
      const double share = static_cast<double>(result.inliers.size()) / static_cast<double>(matches.size());
      const double good = std::pow(share, static_cast<double>(kSample));
      if (good > 0.0) needed = good < 1.0 ? std::log(1e-3) / std::log(1.0 - good) : 1.0;
    }
  }
  if (result.inliers.size() < 6) return result;
  for (int round = 0; round < 2; ++round) {
    Pose refined = result.ref_from_world;
    refine(matches, result.inliers, rig, 0.5 * threshold_px, &refined);
    std::vector<int> inliers = rigInliers(matches, rig, refined, threshold_px);
    if (inliers.size() < result.inliers.size()) break;
    result.inliers = std::move(inliers);
    result.ref_from_world = refined;
  }
  result.found = true;
  return result;
}

}  // namespace anchora
