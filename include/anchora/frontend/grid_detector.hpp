// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "anchora/frontend/frontend_config.hpp"

#include <opencv2/core.hpp>

#include <vector>

namespace anchora {

// Carried between frames so only the cells that need features are processed. The
// whole-image maximum response (the reference for the threshold) is recomputed when
// many cells need features or every `kFullRefreshFrames` frames.
struct GridDetectorState {
  double max_response = 0.0;
  int frames_since_full = 0;
};

// Shi-Tomasi corners with a per-cell quota and a minimum distance to `existing`
// features. The response threshold is relative to the whole image, so textureless
// cells stay empty instead of yielding noise. Returns only the new corners.
// Without `state` the whole image is evaluated every call.
std::vector<cv::Point2f> detectGridFeatures(const cv::Mat& gray, const std::vector<cv::Point2f>& existing,
                                            const FrontendConfig& config, GridDetectorState* state = nullptr);

}  // namespace anchora
