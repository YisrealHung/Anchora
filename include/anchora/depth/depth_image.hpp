// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
// Depth images: unit conversion, alignment to the color camera, per-feature sampling.
// See docs/design/10_rgbd.md.
#pragma once

#include "anchora/calibration/rig.hpp"
#include "anchora/camera/camera_model.hpp"
#include "anchora/depth/stereo.hpp"
#include "anchora/frontend/feature_tracker.hpp"
#include "anchora/geometry/two_view.hpp"

#include <opencv2/core.hpp>

#include <optional>
#include <vector>

namespace anchora {

// Raw sensor depth (CV_16U) to meters (CV_32F); 0 stays 0 (no measurement).
cv::Mat depthToMeters(const cv::Mat& raw, double scale);

// Moves a depth image from a separate depth camera onto the color camera's pixel grid.
// Rays of the depth camera are computed once; each call reprojects every measurement
// with the color model (distortion included) and keeps the nearest one per pixel.
class DepthRegistration {
 public:
  DepthRegistration(CameraModelPtr depth_camera, CameraModelPtr color_camera, const Pose& color_from_depth);
  // depth_m: CV_32F meters in the depth camera. Returns CV_32F meters in the color grid.
  cv::Mat apply(const cv::Mat& depth_m) const;

 private:
  CameraModelPtr color_camera_;
  Pose color_from_depth_;
  cv::Mat rays_;  // CV_32FC3: depth-camera ray with z = 1 per pixel (0,0,0 where invalid)
};

// Depth of a feature from a depth image aligned to the color camera's raw pixels.
class DepthSampler {
 public:
  explicit DepthSampler(const DepthCalibration& calibration);

  // Standard deviation of a measurement at depth z (meters).
  double sigma(double z) const;
  // Depth at a raw (distorted) color pixel, or 0 when missing, out of range, or on a
  // depth discontinuity (the 3x3 neighborhood disagrees by more than max(3 sigma, 2%)).
  double sample(const cv::Mat& depth_m, const cv::Point2f& pixel) const;
  // The same for many pixels, from the depth image or, for a stereo pair, from its two images (0 without them).
  bool stereo() const { return matcher_.has_value(); }
  std::vector<double> sample(const CameraImages& images, const std::vector<cv::Point2f>& pixels) const;

 private:
  DepthCalibration calibration_;
  std::optional<StereoMatcher> matcher_;
};

// How one RGB-D camera of a rig sees.
struct RigImaging {
  CameraModelPtr camera;
  DepthCalibration depth;
};

// Sets TrackedFeature::depth_m for every feature of the frame, and the frame's depth_m.
void fillFeatureDepths(TrackedFrame* frame, const cv::Mat& depth_m, const DepthSampler& sampler);
// The same from the right image of a stereo pair (8 or 16 bit, grey or color); sets the frame's `right`.
void fillStereoDepths(TrackedFrame* frame, const cv::Mat& right, const DepthSampler& sampler);

}  // namespace anchora
