// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "anchora/camera/camera_model.hpp"

#include <array>

namespace anchora {

// Pinhole projection with Brown-Conrady distortion and its rational extension.
// Coefficients: k1, k2, p1, p2, k3 (pinhole_radtan) or
//               k1, k2, p1, p2, k3, k4, k5, k6 (pinhole_rational).
class PinholeDistortion : public CameraModel {
 public:
  PinholeDistortion(int width, int height, const Eigen::Vector4d& k, const std::vector<double>& d);

  std::string type() const override;
  std::vector<double> distortion() const override;

  bool project(const Eigen::Vector3d& p_cam, Eigen::Vector2d* pixel) const override;
  bool unproject(const Eigen::Vector2d& pixel, Eigen::Vector3d* bearing) const override;
  std::unique_ptr<CameraModel> clone() const override;

  // Applies the distortion to undistorted normalized coordinates.
  Eigen::Vector2d distort(const Eigen::Vector2d& xy) const;
  // Inverts distort(); false if Gauss-Newton does not converge.
  bool undistort(const Eigen::Vector2d& xy_distorted, Eigen::Vector2d* xy) const;

 protected:
  std::unique_ptr<CameraModel> withIntrinsics(int width, int height,
                                              const Eigen::Vector4d& k) const override;

 private:
  bool rational_;
  // k1, k2, p1, p2, k3, k4, k5, k6 (the last three are zero for the 5-coefficient model)
  std::array<double, 8> d_{};
};

}  // namespace anchora
