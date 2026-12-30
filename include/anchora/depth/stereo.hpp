// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
// Depth of single points from a rectified stereo pair. See docs/design/23_stereo.md.
#pragma once

#include <opencv2/core.hpp>

#include <vector>

namespace anchora {

struct StereoConfig {
  double focal_baseline = 0.0;  // focal length (px) times the distance of the two cameras (m)
  double min_depth = 0.3;
  double max_depth = 5.0;
  int search_radius = 4;           // px at half resolution: 9 x 9
  int refine_radius = 5;           // px at full resolution: 11 x 11
  double max_ambiguity = 0.8;      // (1 - best score) / (1 - score of the best other place)
  double min_correlation = 0.9;    // of the refined patches
  double min_gradient = 4.0;       // mean squared slope along the row, (grey levels / px)^2
};

class StereoMatcher {
 public:
  explicit StereoMatcher(const StereoConfig& config) : config_(config) {}

  // Depth (m) of every pixel of the left image, 0 where the right one shows no reliable match.
  // Both images: 8 bit, one channel, without distortion, a point on the same row in both.
  std::vector<float> depths(const cv::Mat& left, const cv::Mat& right, const std::vector<cv::Point2f>& pixels) const;

 private:
  StereoConfig config_;
};

}  // namespace anchora
