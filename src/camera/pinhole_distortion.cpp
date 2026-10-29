// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/camera/pinhole_distortion.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace anchora {

PinholeDistortion::PinholeDistortion(int width, int height, const Eigen::Vector4d& k,
                                     const std::vector<double>& d)
    : CameraModel(width, height, k), rational_(d.size() == 8) {
  if (d.size() != 5 && d.size() != 8) {
    throw std::invalid_argument("PinholeDistortion needs 5 or 8 distortion coefficients");
  }
  std::copy(d.begin(), d.end(), d_.begin());
}

std::string PinholeDistortion::type() const { return rational_ ? "pinhole_rational" : "pinhole_radtan"; }

std::vector<double> PinholeDistortion::distortion() const {
  return {d_.begin(), d_.begin() + (rational_ ? 8 : 5)};
}

Eigen::Vector2d PinholeDistortion::distort(const Eigen::Vector2d& xy) const {
  const double k1 = d_[0], k2 = d_[1], p1 = d_[2], p2 = d_[3], k3 = d_[4];
  const double k4 = d_[5], k5 = d_[6], k6 = d_[7];
  const double x = xy.x(), y = xy.y();
  const double r2 = x * x + y * y, r4 = r2 * r2, r6 = r4 * r2;
  const double radial = (1.0 + k1 * r2 + k2 * r4 + k3 * r6) / (1.0 + k4 * r2 + k5 * r4 + k6 * r6);
  return {x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x),
          y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y};
}

bool PinholeDistortion::undistort(const Eigen::Vector2d& xy_distorted, Eigen::Vector2d* xy) const {
  constexpr int kMaxIterations = 30;
  constexpr double kStep = 1e-7;
  auto jacobian_at = [&](const Eigen::Vector2d& p) {
    Eigen::Matrix2d jacobian;
    for (int c = 0; c < 2; ++c) {
      Eigen::Vector2d h = Eigen::Vector2d::Zero();
      h[c] = kStep;
      jacobian.col(c) = (distort(p + h) - distort(p - h)) / (2.0 * kStep);
    }
    return jacobian;
  };

  Eigen::Vector2d estimate = xy_distorted;
  for (int i = 0; i < kMaxIterations; ++i) {
    const Eigen::Vector2d residual = distort(estimate) - xy_distorted;
    if (residual.squaredNorm() < 1e-28) break;
    const Eigen::Matrix2d jacobian = jacobian_at(estimate);
    if (std::abs(jacobian.determinant()) < 1e-12) return false;
    const Eigen::Vector2d delta = jacobian.inverse() * residual;
    estimate -= delta;
    if (delta.squaredNorm() < 1e-30) break;
  }
  if ((distort(estimate) - xy_distorted).norm() > 1e-10) return false;

  // Strong distortion polynomials fold back beyond some radius. A solution found there
  // satisfies the equation but is not a ray the lens can image: reject it when the
  // radial factor flips sign or the mapping is no longer locally orientation-preserving.
  const double r2 = estimate.squaredNorm(), r4 = r2 * r2, r6 = r4 * r2;
  const double radial = (1.0 + d_[0] * r2 + d_[1] * r4 + d_[4] * r6) / (1.0 + d_[5] * r2 + d_[6] * r4 + d_[7] * r6);
  if (radial <= 0.0 || jacobian_at(estimate).determinant() <= 0.0) return false;

  *xy = estimate;
  return true;
}

bool PinholeDistortion::project(const Eigen::Vector3d& p_cam, Eigen::Vector2d* pixel) const {
  if (p_cam.z() <= 1e-9) return false;
  const Eigen::Vector2d d = distort(p_cam.head<2>() / p_cam.z());
  *pixel = {k_[0] * d.x() + k_[2], k_[1] * d.y() + k_[3]};
  return true;
}

bool PinholeDistortion::unproject(const Eigen::Vector2d& pixel, Eigen::Vector3d* bearing) const {
  const Eigen::Vector2d distorted((pixel.x() - k_[2]) / k_[0], (pixel.y() - k_[3]) / k_[1]);
  Eigen::Vector2d xy;
  if (!undistort(distorted, &xy)) return false;
  *bearing = Eigen::Vector3d(xy.x(), xy.y(), 1.0).normalized();
  return true;
}

std::unique_ptr<CameraModel> PinholeDistortion::clone() const {
  return std::make_unique<PinholeDistortion>(*this);
}

std::unique_ptr<CameraModel> PinholeDistortion::withIntrinsics(int width, int height,
                                                               const Eigen::Vector4d& k) const {
  return std::make_unique<PinholeDistortion>(width, height, k, distortion());
}

}  // namespace anchora
