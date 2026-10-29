// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/depth/depth_image.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace anchora {

cv::Mat depthToMeters(const cv::Mat& raw, double scale) {
  CV_Assert(raw.type() == CV_16UC1);
  cv::Mat meters;
  raw.convertTo(meters, CV_32F, scale);
  return meters;
}

DepthRegistration::DepthRegistration(CameraModelPtr depth_camera, CameraModelPtr color_camera,
                                     const Pose& color_from_depth)
    : color_camera_(std::move(color_camera)), color_from_depth_(color_from_depth) {
  if (!depth_camera || !color_camera_) throw std::invalid_argument("DepthRegistration needs both camera models");
  rays_ = cv::Mat(depth_camera->height(), depth_camera->width(), CV_32FC3, cv::Scalar::all(0));
  for (int v = 0; v < rays_.rows; ++v) {
    for (int u = 0; u < rays_.cols; ++u) {
      Eigen::Vector3d bearing;
      if (!depth_camera->unproject(Eigen::Vector2d(u, v), &bearing) || bearing.z() <= 1e-9) continue;
      bearing /= bearing.z();
      rays_.at<cv::Vec3f>(v, u) = cv::Vec3f(static_cast<float>(bearing.x()), static_cast<float>(bearing.y()), 1.0f);
    }
  }
}

cv::Mat DepthRegistration::apply(const cv::Mat& depth_m) const {
  CV_Assert(depth_m.type() == CV_32FC1 && depth_m.size() == rays_.size());
  cv::Mat out = cv::Mat::zeros(color_camera_->height(), color_camera_->width(), CV_32FC1);
  for (int v = 0; v < depth_m.rows; ++v) {
    for (int u = 0; u < depth_m.cols; ++u) {
      const float d = depth_m.at<float>(v, u);
      const cv::Vec3f& ray = rays_.at<cv::Vec3f>(v, u);
      if (d <= 0.0f || ray[2] == 0.0f) continue;
      const Eigen::Vector3d X = color_from_depth_.apply(Eigen::Vector3d(ray[0], ray[1], 1.0) * d);
      if (X.z() <= 1e-6) continue;
      Eigen::Vector2d pixel;
      if (!color_camera_->project(X, &pixel)) continue;
      const int x = static_cast<int>(std::lround(pixel.x())), y = static_cast<int>(std::lround(pixel.y()));
      if (x < 0 || y < 0 || x >= out.cols || y >= out.rows) continue;
      // z-buffer: an occluded measurement must not overwrite the foreground.
      float& target = out.at<float>(y, x);
      const auto z = static_cast<float>(X.z());
      if (target == 0.0f || z < target) target = z;
    }
  }
  return out;
}

DepthSampler::DepthSampler(const DepthCalibration& calibration) : calibration_(calibration) {}

double DepthSampler::sigma(double z) const { return calibration_.noise_a + calibration_.noise_b * z * z; }

double DepthSampler::sample(const cv::Mat& depth_m, const cv::Point2f& pixel) const {
  const int x = static_cast<int>(std::lround(pixel.x)), y = static_cast<int>(std::lround(pixel.y));
  if (x < 1 || y < 1 || x >= depth_m.cols - 1 || y >= depth_m.rows - 1) return 0.0;
  const double z = depth_m.at<float>(y, x);
  if (z <= 0.0 || z < calibration_.min_range || z > calibration_.max_range) return 0.0;
  // A depth edge mixes foreground and background; such measurements are not trusted.
  float lo = static_cast<float>(z), hi = lo;
  for (int dy = -1; dy <= 1; ++dy) {
    for (int dx = -1; dx <= 1; ++dx) {
      const float n = depth_m.at<float>(y + dy, x + dx);
      if (n <= 0.0f) return 0.0;
      lo = std::min(lo, n);
      hi = std::max(hi, n);
    }
  }
  if (hi - lo > std::max(3.0 * sigma(z), 0.02 * z)) return 0.0;
  return z;
}

void fillFeatureDepths(TrackedFrame* frame, const cv::Mat& depth_m, const DepthSampler& sampler) {
  for (auto& f : frame->features) f.depth_m = static_cast<float>(sampler.sample(depth_m, f.pixel));
  frame->depth_m = depth_m;
}

}  // namespace anchora
