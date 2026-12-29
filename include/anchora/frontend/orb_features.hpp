// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
// Multi-scale ORB features of a keyframe, spread over the image, for finding map points
// again (docs/design/12_orb_keyframe_map.md).
#pragma once

#include "anchora/odometry/map.hpp"

#include <opencv2/core.hpp>

#include <vector>

namespace anchora {

struct OrbConfig {
  int features = 1000;
  int levels = 8;
  float scale_factor = 1.2f;
  // The detector is asked for oversample x features, then each cell of a grid_cols x
  // grid_rows grid keeps its strongest share, so that textured regions do not take all.
  float oversample = 1.5f;
  int grid_cols = 8;
  int grid_rows = 6;
};

struct OrbKeypoint {
  cv::Point2f pixel;  // level 0
  int octave = 0;     // pyramid level it was detected on
  Descriptor descriptor{};
};

std::vector<OrbKeypoint> detectOrb(const cv::Mat& gray, const OrbConfig& config = OrbConfig{});

// Moves keypoints of the finer levels from the pixel of their level onto the corner there.
void refineOrb(const cv::Mat& gray, std::vector<OrbKeypoint>* keypoints);

// The same kind of features for every frame, with the pyramid levels in parallel: about 60 % of the time.
// Not the very same keypoints as detectOrb: in a blurred image it finds more, from weaker corners.
std::vector<OrbKeypoint> detectOrbParallel(const cv::Mat& gray, const OrbConfig& config = OrbConfig{});

// Descriptors at given pixels of the image itself (level 0), one per pixel; `ok` false near the border, where there
// is none.
std::vector<OrbKeypoint> describeAt(const cv::Mat& gray, const std::vector<cv::Point2f>& pixels, std::vector<bool>* ok);

}  // namespace anchora
