// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <Eigen/Core>

#include <memory>
#include <string>
#include <vector>

namespace anchora {

// Maps 3D points in the camera frame to raw (distorted) image pixels and back.
// See docs/design/01_camera_models.md.
class CameraModel {
 public:
  virtual ~CameraModel() = default;

  // Model name as written in rig.yaml, e.g. "pinhole_radtan".
  virtual std::string type() const = 0;
  // Distortion coefficients in the order used by rig.yaml.
  virtual std::vector<double> distortion() const = 0;

  // False when the point is outside the model's domain (e.g. behind a pinhole camera).
  virtual bool project(const Eigen::Vector3d& p_cam, Eigen::Vector2d* pixel) const = 0;
  // Unit-norm bearing. False when the distortion inversion does not converge.
  virtual bool unproject(const Eigen::Vector2d& pixel, Eigen::Vector3d* bearing) const = 0;

  virtual std::unique_ptr<CameraModel> clone() const = 0;
  // Intrinsics for a pure resize to new_width x new_height (no cropping).
  std::unique_ptr<CameraModel> scaled(int new_width, int new_height) const;

  int width() const { return width_; }
  int height() const { return height_; }
  double fx() const { return k_[0]; }
  double fy() const { return k_[1]; }
  double cx() const { return k_[2]; }
  double cy() const { return k_[3]; }
  // fx, fy, cx, cy
  const Eigen::Vector4d& intrinsics() const { return k_; }

  bool inImage(const Eigen::Vector2d& pixel, double border = 0.0) const;
  // Undistorted normalized coordinates (x/z, y/z). False if unproject fails or z <= 0.
  bool unprojectNormalized(const Eigen::Vector2d& pixel, Eigen::Vector2d* xy) const;

 protected:
  CameraModel(int width, int height, const Eigen::Vector4d& k) : width_(width), height_(height), k_(k) {}
  virtual std::unique_ptr<CameraModel> withIntrinsics(int width, int height,
                                                      const Eigen::Vector4d& k) const = 0;

  int width_;
  int height_;
  Eigen::Vector4d k_;
};

using CameraModelPtr = std::shared_ptr<const CameraModel>;

// Builds a model from its rig.yaml description. Throws std::invalid_argument for an
// unknown type or a wrong number of distortion coefficients.
std::unique_ptr<CameraModel> makeCameraModel(const std::string& type, int width, int height,
                                             const Eigen::Vector4d& k,
                                             const std::vector<double>& distortion);

}  // namespace anchora
