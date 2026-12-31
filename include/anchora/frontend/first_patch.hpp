// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
// Optical flow compares every image with the one before, so its small errors add up along a track. Comparing a feature
// with the image patch it started from as well keeps it on the same spot.
#pragma once

#include <Eigen/Core>
#include <opencv2/core.hpp>

#include <array>
#include <vector>

namespace anchora {

// The patch around a feature in the image where it was found, and how it has been distorted since.
class FirstPatch {
 public:
  // `half`: the patch has (2 half + 1)^2 pixels. False if it does not fit into the image or has no texture.
  bool start(const cv::Mat& gray, const cv::Point2f& at, int half);
  bool valid() const { return half_ > 0; }

  // Moves `at` (where optical flow put the feature in `gray`) to where the patch fits best, if it is at most
  // `max_shift_px` away and looks alike there. Otherwise `at` stays, and after a few times in a row the patch
  // becomes invalid: the feature is seen too differently by now.
  bool refine(const cv::Mat& gray, double max_shift_px, double min_correlation, cv::Point2f* at);

 private:
  bool inside(const cv::Mat& gray, const Eigen::Matrix2f& warp, const Eigen::Vector2f& position, int half) const;
  bool distort(const cv::Mat& gray, double max_shift_px, Eigen::Matrix2f* warp, Eigen::Vector2f* position) const;
  bool shift(const cv::Mat& gray, const Eigen::Matrix2f& warp, Eigen::Vector2f* position, float* correlation) const;

  int half_ = 0, stride_ = 0, misses_ = 0;
  std::vector<float> values_, dx_, dy_, inside_;  // the last one: 1 in the patch, 0 in the rest of a row
  std::array<std::array<float, 9 * 12>, 4> inner_;  // the same for the 9 x 9 pixels in the middle
  float inner_sum_ = 0.0f, inner_squares_ = 0.0f;
  Eigen::Matrix<float, 8, 8> affine_inverse_;  // of the normal equations: distortion, shift, gain, offset
  Eigen::Matrix<float, 4, 4> shift_inverse_;   // of the inner pixels: shift, gain, offset
  Eigen::Matrix2f warp_ = Eigen::Matrix2f::Identity();  // from the first image to this one
};

}  // namespace anchora
