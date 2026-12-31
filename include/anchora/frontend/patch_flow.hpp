// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
// Optical flow for sparse points (Lucas-Kanade on an image pyramid, with a brightness offset). Like
// cv::calcOpticalFlowPyrLK, but every second row of the window is enough, the gradients are taken only where they are
// needed, and a point stops as soon as it moves by less than what the next step repairs.
#pragma once

#include <opencv2/core.hpp>

#include <vector>

namespace anchora {

struct FlowPatch {
  int columns;     // a multiple of 8, at most 24
  int rows;        // at most 16 ...
  int row_step;    // ... this many pixels apart
  int iterations;  // at most, on each level
  float epsilon_px;
};
constexpr FlowPatch kLargePatch{24, 11, 2, 10, 0.03f};
constexpr FlowPatch kSmallPatch{8, 9, 1, 15, 0.005f};

// The pyramids are those of cv::buildOpticalFlowPyramid without derivatives, with a border of at least 21 pixels.
// `to`: where to start, then the result. status 0: no texture, or outside the image.
void patchFlow(const std::vector<cv::Mat>& from_pyramid, const std::vector<cv::Mat>& to_pyramid,
               const std::vector<cv::Point2f>& from, const FlowPatch& patch, int levels, std::vector<cv::Point2f>* to,
               std::vector<uchar>* status);

}  // namespace anchora
