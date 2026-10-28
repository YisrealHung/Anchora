// Copyright 2026 MyVO contributors. SPDX-License-Identifier: Apache-2.0
// Image patches of map points and their alignment in a later image, for finding map points
// again (docs/design/11_local_map_reuse.md).
#pragma once

#include "myvo/odometry/map.hpp"

#include <Eigen/Core>
#include <opencv2/core.hpp>

namespace myvo {

// Pyramid level 1 of an 8-bit image, as the patches expect it (cv::pyrDown: level-1
// coordinates are level-0 coordinates / 2).
cv::Mat halfResolution(const cv::Mat& gray);

// The patch of `gray` and its level 1 `half` centered on `pixel` (level 0). False when the
// patch does not fit in the image.
bool extractPatch(const cv::Mat& gray, const cv::Mat& half, const cv::Point2f& pixel, ReferencePatch* patch);

struct PatchAlignment {
  bool converged = false;
  cv::Point2f position;  // level 0
  double zncc = 0.0;     // zero-mean normalized correlation, 15x15 around the aligned position (0: no room)
};

// Finds `patch` in the current image (`gray`, and `half` from halfResolution) near `start`
// (level 0). ref_from_cur maps a pixel offset in the current image to the corresponding
// offset in the patch's image (rotation, scale and perspective of the view change). The
// patch is warped by it into an 8x8 template and aligned by inverse compositional
// Gauss-Newton on translation and brightness offset (Baker & Matthews 2004), on level 1,
// then level 0.
PatchAlignment alignPatch(const cv::Mat& gray, const cv::Mat& half, const ReferencePatch& patch,
                          const Eigen::Matrix2d& ref_from_cur, const cv::Point2f& start);

}  // namespace myvo
