// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "anchora/camera/camera_model.hpp"

#include <array>

namespace anchora {

// Equidistant fisheye model with a 4-term polynomial (Kannala & Brandt, TPAMI 2006).
// theta_d = theta * (1 + k1 theta^2 + k2 theta^4 + k3 theta^6 + k4 theta^8)
class KannalaBrandt4 : public CameraModel {
 public:
  KannalaBrandt4(int width, int height, const Eigen::Vector4d& k, const std::vector<double>& d);

  std::string type() const override { return "kannala_brandt4"; }
  std::vector<double> distortion() const override { return {d_.begin(), d_.end()}; }

  bool project(const Eigen::Vector3d& p_cam, Eigen::Vector2d* pixel) const override;
  bool unproject(const Eigen::Vector2d& pixel, Eigen::Vector3d* bearing) const override;
  std::unique_ptr<CameraModel> clone() const override;

 protected:
  std::unique_ptr<CameraModel> withIntrinsics(int width, int height,
                                              const Eigen::Vector4d& k) const override;

 private:
  double thetaDistorted(double theta) const;
  std::array<double, 4> d_{};
};

}  // namespace anchora
