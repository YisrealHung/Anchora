// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <opencv2/core.hpp>

#include <cstdint>

namespace anchora {

struct ImageFrame {
  int64_t timestamp_ns = 0;
  cv::Mat image;
  // Raw depth paired with the image (CV_16U, sensor units; empty when there is none).
  cv::Mat depth;
  // Stereo: the image of the camera to the right, taken at the same time (empty when there is none).
  cv::Mat right;
};

// A stream of timestamped images (live sensor or recorded sequence).
class ImageSource {
 public:
  virtual ~ImageSource() = default;
  // False at the end of the sequence or on a device error.
  virtual bool next(ImageFrame* frame) = 0;
  virtual int width() const = 0;
  virtual int height() const = 0;
};

}  // namespace anchora
