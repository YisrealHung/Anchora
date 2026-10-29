// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/camera/camera_model.hpp"

#include "anchora/camera/kannala_brandt.hpp"
#include "anchora/camera/pinhole_distortion.hpp"

#include <stdexcept>

namespace anchora {

std::unique_ptr<CameraModel> CameraModel::scaled(int new_width, int new_height) const {
  if (new_width <= 0 || new_height <= 0) {
    throw std::invalid_argument("scaled(): resolution must be positive");
  }
  const double sx = static_cast<double>(new_width) / width_;
  const double sy = static_cast<double>(new_height) / height_;
  // Pixel centers sit at integer coordinates, so the image edge is at -0.5 and the
  // principal point scales about that edge rather than about 0.
  const Eigen::Vector4d k(k_[0] * sx, k_[1] * sy, (k_[2] + 0.5) * sx - 0.5, (k_[3] + 0.5) * sy - 0.5);
  return withIntrinsics(new_width, new_height, k);
}

bool CameraModel::inImage(const Eigen::Vector2d& pixel, double border) const {
  return pixel.x() >= border && pixel.y() >= border && pixel.x() <= width_ - 1 - border &&
         pixel.y() <= height_ - 1 - border;
}

bool CameraModel::unprojectNormalized(const Eigen::Vector2d& pixel, Eigen::Vector2d* xy) const {
  Eigen::Vector3d bearing;
  if (!unproject(pixel, &bearing) || bearing.z() <= 1e-9) return false;
  *xy = bearing.head<2>() / bearing.z();
  return true;
}

std::unique_ptr<CameraModel> makeCameraModel(const std::string& type, int width, int height,
                                             const Eigen::Vector4d& k,
                                             const std::vector<double>& distortion) {
  if (width <= 0 || height <= 0) throw std::invalid_argument("camera resolution must be positive");
  if (k[0] <= 0 || k[1] <= 0) throw std::invalid_argument("focal lengths fx, fy must be positive");

  auto require = [&](size_t n) {
    if (distortion.size() != n) {
      throw std::invalid_argument(type + " needs " + std::to_string(n) + " distortion coefficients, got " +
                                  std::to_string(distortion.size()));
    }
  };
  if (type == "pinhole_radtan") {
    require(5);
    return std::make_unique<PinholeDistortion>(width, height, k, distortion);
  }
  if (type == "pinhole_rational") {
    require(8);
    return std::make_unique<PinholeDistortion>(width, height, k, distortion);
  }
  if (type == "kannala_brandt4") {
    require(4);
    return std::make_unique<KannalaBrandt4>(width, height, k, distortion);
  }
  throw std::invalid_argument("unknown camera model '" + type +
                              "' (expected pinhole_radtan, pinhole_rational or kannala_brandt4)");
}

}  // namespace anchora
