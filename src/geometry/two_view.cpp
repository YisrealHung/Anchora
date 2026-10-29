// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/geometry/two_view.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>

namespace anchora {

namespace {

constexpr double kRadToDeg = 57.29577951308232;

double angleBetweenDeg(const Eigen::Vector3d& u, const Eigen::Vector3d& v) {
  // atan2 of |u x v| and u.v stays accurate for tiny angles, unlike acos.
  return std::atan2(u.cross(v).norm(), u.dot(v)) * kRadToDeg;
}

}  // namespace

bool triangulateDlt(const Eigen::Vector2d& in_a, const Eigen::Vector2d& in_b, const Pose& b_from_a,
                    Eigen::Vector3d* point_in_a) {
  Eigen::Matrix<double, 3, 4> P_b;
  P_b << b_from_a.R, b_from_a.t;
  // Each view contributes x * P.row(2) - P.row(0) and y * P.row(2) - P.row(1);
  // for view A, P = [I | 0].
  Eigen::Matrix4d A;
  A.row(0) << -1.0, 0.0, in_a.x(), 0.0;
  A.row(1) << 0.0, -1.0, in_a.y(), 0.0;
  A.row(2) = in_b.x() * P_b.row(2) - P_b.row(0);
  A.row(3) = in_b.y() * P_b.row(2) - P_b.row(1);

  const Eigen::JacobiSVD<Eigen::Matrix4d> svd(A, Eigen::ComputeFullV);
  // Coincident rays (no baseline) leave a two-dimensional null space: no unique point.
  const Eigen::Vector4d sv = svd.singularValues();
  if (sv[2] < 1e-10 * sv[0]) return false;
  const Eigen::Vector4d X = svd.matrixV().col(3);
  if (std::abs(X[3]) < 1e-12 * X.head<3>().norm()) return false;
  *point_in_a = X.head<3>() / X[3];
  return true;
}

double parallaxDeg(const Eigen::Vector3d& point_in_a, const Pose& b_from_a) {
  return angleBetweenDeg(point_in_a, point_in_a - b_from_a.centerInA());
}

double rotationCompensatedParallaxDeg(const Eigen::Vector2d& in_a, const Eigen::Vector2d& in_b,
                                      const Eigen::Matrix3d& R_b_from_a) {
  const Eigen::Vector3d ray_a(in_a.x(), in_a.y(), 1.0);
  const Eigen::Vector3d ray_b_in_a = R_b_from_a.transpose() * Eigen::Vector3d(in_b.x(), in_b.y(), 1.0);
  return angleBetweenDeg(ray_a, ray_b_in_a);
}

double sampsonErrorSq(const Eigen::Matrix3d& E, const Eigen::Vector2d& a, const Eigen::Vector2d& b) {
  const Eigen::Vector3d xa(a.x(), a.y(), 1.0), xb(b.x(), b.y(), 1.0);
  const Eigen::Vector3d Ea = E * xa;
  const Eigen::Vector3d Etb = E.transpose() * xb;
  const double numerator = xb.dot(Ea);
  const double denominator = Ea.x() * Ea.x() + Ea.y() * Ea.y() + Etb.x() * Etb.x() + Etb.y() * Etb.y();
  if (denominator < 1e-30) return 0.0;
  return numerator * numerator / denominator;
}

double homographyTransferErrorSq(const Eigen::Matrix3d& H, const Eigen::Vector2d& a, const Eigen::Vector2d& b) {
  const Eigen::Vector3d forward = H * Eigen::Vector3d(a.x(), a.y(), 1.0);
  const Eigen::Vector3d backward = H.inverse() * Eigen::Vector3d(b.x(), b.y(), 1.0);
  // A point mapped to infinity is as wrong as it gets; give it a huge error.
  if (std::abs(forward.z()) < 1e-12 || std::abs(backward.z()) < 1e-12) return 1e12;
  const double e_forward = (forward.head<2>() / forward.z() - b).squaredNorm();
  const double e_backward = (backward.head<2>() / backward.z() - a).squaredNorm();
  return 0.5 * (e_forward + e_backward);
}

double gric(const std::vector<double>& errors_sq, double sigma, int d, int k) {
  constexpr double r = 4.0;
  constexpr double lambda3 = 2.0;
  const double n = static_cast<double>(errors_sq.size());
  const double cap = lambda3 * (r - d);
  double residual = 0.0;
  for (double e : errors_sq) residual += std::min(e / (sigma * sigma), cap);
  return residual + std::log(r) * d * n + std::log(r * n) * k;
}

double rotationAngleDeg(const Eigen::Matrix3d& R_a, const Eigen::Matrix3d& R_b) {
  const Eigen::Matrix3d delta = R_a * R_b.transpose();
  const double c = std::clamp((delta.trace() - 1.0) / 2.0, -1.0, 1.0);
  return std::acos(c) * kRadToDeg;
}

}  // namespace anchora
