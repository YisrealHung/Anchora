// Copyright 2026 MyVO contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "myvo/io/image_source.hpp"

#include <opencv2/videoio.hpp>

#include <string>
#include <vector>

namespace myvo {

struct WebcamOptions {
  int index = 0;
  int width = 640;
  int height = 480;
  double fps = 30.0;
  // Autofocus changes the intrinsics, so it is turned off by default.
  bool disable_autofocus = true;
};

class WebcamSource : public ImageSource {
 public:
  explicit WebcamSource(const WebcamOptions& options);

  bool isOpened() const { return capture_.isOpened(); }
  // Settings the camera refused (for example autofocus control), worth showing the user.
  const std::vector<std::string>& warnings() const { return warnings_; }
  const std::string& backend() const { return backend_; }

  bool next(ImageFrame* frame) override;
  int width() const override { return width_; }
  int height() const override { return height_; }

 private:
  cv::VideoCapture capture_;
  std::vector<std::string> warnings_;
  std::string backend_;
  int width_ = 0;
  int height_ = 0;
};

// Monotonic clock in nanoseconds; the time base for every sensor in MyVO.
int64_t monotonicNowNs();

}  // namespace myvo
