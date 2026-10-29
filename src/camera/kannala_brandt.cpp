// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/camera/kannala_brandt.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace anchora {

namespace {
constexpr double kPi = 3.14159265358979323846;
}  // namespace

KannalaBrandt4::KannalaBrandt4(int width, int height, const Eigen::Vector4d& k, const std::vector<double>& d)
    : CameraModel(width, height, k) {
  if (d.size() != 4) throw std::invalid_argument("KannalaBrandt4 needs 4 distortion coefficients");
  std::copy(d.begin(), d.end(), d_.begin());
}

double KannalaBrandt4::thetaDistorted(double theta) const {
  const double t2 = theta * theta;
  return theta * (1.0 + t2 * (d_[0] + t2 * (d_[1] + t2 * (d_[2] + t2 * d_[3]))));
}

bool KannalaBrandt4::project(const Eigen::Vector3d& p_cam, Eigen::Vector2d* pixel) const {
  const double r = std::hypot(p_cam.x(), p_cam.y());
  if (r < 1e-12) {
    // On the optical axis the direction is undefined; use the pinhole limit.
    if (p_cam.z() <= 0) return false;
    *pixel = {k_[0] * p_cam.x() / p_cam.z() + k_[2], k_[1] * p_cam.y() / p_cam.z() + k_[3]};
    return true;
  }
  const double theta = std::atan2(r, p_cam.z());
  if (theta >= kPi - 1e-6) return false;
  const double scale = thetaDistorted(theta) / r;
  *pixel = {k_[0] * scale * p_cam.x() + k_[2], k_[1] * scale * p_cam.y() + k_[3]};
  return true;
}

bool KannalaBrandt4::unproject(const Eigen::Vector2d& pixel, Eigen::Vector3d* bearing) const {
  const double mx = (pixel.x() - k_[2]) / k_[0];
  const double my = (pixel.y() - k_[3]) / k_[1];
  const double theta_d = std::hypot(mx, my);
  if (theta_d < 1e-12) {
    *bearing = Eigen::Vector3d(mx, my, 1.0).normalized();
    return true;
  }

  // Newton iterations on f(theta) = thetaDistorted(theta) - theta_d.
  double theta = theta_d;
  for (int i = 0; i < 30; ++i) {
    const double t2 = theta * theta;
    const double derivative =
        1.0 + t2 * (3.0 * d_[0] + t2 * (5.0 * d_[1] + t2 * (7.0 * d_[2] + t2 * 9.0 * d_[3])));
    if (std::abs(derivative) < 1e-12) return false;
    const double step = (thetaDistorted(theta) - theta_d) / derivative;
    theta -= step;
    if (std::abs(step) < 1e-15) break;
  }
  if (theta < 0 || theta >= kPi || std::abs(thetaDistorted(theta) - theta_d) > 1e-10) return false;

  const double s = std::sin(theta) / theta_d;
  *bearing = Eigen::Vector3d(s * mx, s * my, std::cos(theta));
  return true;
}

std::unique_ptr<CameraModel> KannalaBrandt4::clone() const { return std::make_unique<KannalaBrandt4>(*this); }

std::unique_ptr<CameraModel> KannalaBrandt4::withIntrinsics(int width, int height,
                                                            const Eigen::Vector4d& k) const {
  return std::make_unique<KannalaBrandt4>(width, height, k, distortion());
}

}  // namespace anchora
