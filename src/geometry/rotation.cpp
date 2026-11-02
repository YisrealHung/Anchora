// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/geometry/rotation.hpp"

#include <Eigen/Geometry>
#include <Eigen/SVD>

#include <algorithm>
#include <cmath>
#include <random>

namespace anchora {

namespace {

// Rotation R minimizing sum |b_i - R a_i|^2, given M = sum b_i a_i^T.
Eigen::Matrix3d kabsch(const Eigen::Matrix3d& M) {
  const Eigen::JacobiSVD<Eigen::Matrix3d> svd(M, Eigen::ComputeFullU | Eigen::ComputeFullV);
  Eigen::Matrix3d D = Eigen::Matrix3d::Identity();
  D(2, 2) = (svd.matrixU() * svd.matrixV().transpose()).determinant() < 0.0 ? -1.0 : 1.0;
  return svd.matrixU() * D * svd.matrixV().transpose();
}

Eigen::Vector3d bearing(const Eigen::Vector2d& xy) { return Eigen::Vector3d(xy.x(), xy.y(), 1.0).normalized(); }

// Pixel distance between R * a projected and the observation; negative if it falls behind the camera.
double residualPx(const Eigen::Matrix3d& R, const Eigen::Vector3d& a, const Eigen::Vector2d& observed,
                  double focal_px) {
  const Eigen::Vector3d p = R * a;
  if (p.z() <= 1e-9) return -1.0;
  return focal_px * (Eigen::Vector2d(p.x() / p.z(), p.y() / p.z()) - observed).norm();
}

}  // namespace

RotationFit estimateRotation(const std::vector<Eigen::Vector2d>& ref, const std::vector<Eigen::Vector2d>& cur,
                             double focal_px, double threshold_px, int max_iterations) {
  RotationFit fit;
  const size_t n = std::min(ref.size(), cur.size());
  fit.inlier.assign(n, 0);
  if (n < 2) return fit;

  std::vector<Eigen::Vector3d> a(n), b(n);
  for (size_t i = 0; i < n; ++i) {
    a[i] = bearing(ref[i]);
    b[i] = bearing(cur[i]);
  }
  auto count = [&](const Eigen::Matrix3d& R, std::vector<uint8_t>* flags, double* sum_sq) {
    int inliers = 0;
    double sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
      const double r = residualPx(R, a[i], cur[i], focal_px);
      const bool ok = r >= 0.0 && r <= threshold_px;
      if (flags) (*flags)[i] = ok ? 1 : 0;
      if (ok) {
        ++inliers;
        sq += r * r;
      }
    }
    if (sum_sq) *sum_sq = sq;
    return inliers;
  };

  std::mt19937 rng(12345);
  std::uniform_int_distribution<size_t> pick(0, n - 1);
  int best = 0;
  double best_sq = 0.0;
  Eigen::Matrix3d best_R = Eigen::Matrix3d::Identity();
  int iterations = max_iterations;
  for (int it = 0; it < iterations; ++it) {
    const size_t i = pick(rng), j = pick(rng);
    if (i == j) continue;
    // Two bearings that nearly coincide leave the rotation about them undetermined.
    const Eigen::Vector3d ca = a[i].cross(a[j]), cb = b[i].cross(b[j]);
    if (ca.norm() < 0.02 || cb.norm() < 0.02) continue;
    const Eigen::Matrix3d M = b[i] * a[i].transpose() + b[j] * a[j].transpose() +
                              cb.normalized() * ca.normalized().transpose();
    const Eigen::Matrix3d R = kabsch(M);
    double sq = 0.0;
    const int inliers = count(R, nullptr, &sq);
    if (inliers > best || (inliers == best && inliers > 0 && sq < best_sq)) {
      best = inliers;
      best_sq = sq;
      best_R = R;
      // Enough samples to have drawn an all-inlier pair with 99.9% probability.
      const double w = static_cast<double>(inliers) / static_cast<double>(n);
      const double all_good = w * w;
      if (all_good > 1e-9 && all_good < 1.0 - 1e-9) {
        iterations = std::min(max_iterations, static_cast<int>(std::ceil(std::log(0.001) / std::log(1.0 - all_good))));
      } else if (all_good >= 1.0 - 1e-9) {
        iterations = it + 1;
      }
    }
  }
  if (best < 2) return fit;

  // Refine on all inliers; the inlier set can change a little with the better model.
  Eigen::Matrix3d R = best_R;
  for (int pass = 0; pass < 3; ++pass) {
    std::vector<uint8_t> flags(n, 0);
    if (count(R, &flags, nullptr) < 2) break;
    Eigen::Matrix3d M = Eigen::Matrix3d::Zero();
    for (size_t i = 0; i < n; ++i) {
      if (flags[i]) M += b[i] * a[i].transpose();
    }
    R = kabsch(M);
  }
  fit.R_cur_from_ref = R;
  double sq = 0.0;
  fit.inliers = count(R, &fit.inlier, &sq);
  fit.rms_px = fit.inliers > 0 ? std::sqrt(sq / fit.inliers) : 0.0;
  fit.success = fit.inliers >= 2;
  return fit;
}

Eigen::Matrix3d expSO3(const Eigen::Vector3d& w) {
  const double angle = w.norm();
  if (angle < 1e-12) return Eigen::Matrix3d::Identity();
  return Eigen::AngleAxisd(angle, w / angle).toRotationMatrix();
}

Eigen::Vector3d logSO3(const Eigen::Matrix3d& R) {
  const Eigen::AngleAxisd aa(R);
  return aa.angle() * aa.axis();
}

Eigen::Vector3d angularVelocity(const Eigen::Matrix3d& R_wc0, const Eigen::Matrix3d& R_wc1, double dt) {
  if (dt <= 0.0) return Eigen::Vector3d::Zero();
  return logSO3(R_wc0.transpose() * R_wc1) / dt;
}

Eigen::Vector3d rollingShutterCorrect(const Eigen::Vector3d& bearing, double row, int height, double readout_s,
                                      const Eigen::Vector3d& omega) {
  if (readout_s <= 0.0 || height <= 0) return bearing;
  const double t = (row - (height - 1) / 2.0) / height * readout_s;
  // The row's camera is the center camera rotated by exp(omega * t); its bearing seen
  // from the center camera is rotated back accordingly.
  return expSO3(omega * t) * bearing;
}

}  // namespace anchora
