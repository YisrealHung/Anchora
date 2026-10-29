// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/io/webcam_source.hpp"

#include <chrono>
#include <utility>

namespace anchora {

int64_t monotonicNowNs() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

WebcamSource::WebcamSource(const WebcamOptions& options) {
#ifdef _WIN32
  // DirectShow exposes more camera controls (autofocus, exposure) than Media Foundation.
  const std::vector<std::pair<int, const char*>> backends = {{cv::CAP_DSHOW, "DirectShow"},
                                                             {cv::CAP_MSMF, "MediaFoundation"}};
#else
  const std::vector<std::pair<int, const char*>> backends = {{cv::CAP_V4L2, "V4L2"}, {cv::CAP_ANY, "default"}};
#endif
  for (const auto& [api, name] : backends) {
    if (capture_.open(options.index, api)) {
      backend_ = name;
      break;
    }
  }
  if (!capture_.isOpened()) return;

  capture_.set(cv::CAP_PROP_FRAME_WIDTH, options.width);
  capture_.set(cv::CAP_PROP_FRAME_HEIGHT, options.height);
  capture_.set(cv::CAP_PROP_FPS, options.fps);
  if (options.disable_autofocus && !capture_.set(cv::CAP_PROP_AUTOFOCUS, 0)) {
    warnings_.push_back(
        "the camera did not accept 'autofocus off'; fix the focus manually, because refocusing changes the "
        "intrinsics");
  }

  width_ = static_cast<int>(capture_.get(cv::CAP_PROP_FRAME_WIDTH));
  height_ = static_cast<int>(capture_.get(cv::CAP_PROP_FRAME_HEIGHT));
  if (width_ != options.width || height_ != options.height) {
    warnings_.push_back("requested " + std::to_string(options.width) + "x" + std::to_string(options.height) +
                        " but the camera delivers " + std::to_string(width_) + "x" + std::to_string(height_));
  }
}

bool WebcamSource::next(ImageFrame* frame) {
  if (!capture_.grab()) return false;
  // USB webcams have no hardware timestamp; the grab time is the best estimate available.
  frame->timestamp_ns = monotonicNowNs();
  return capture_.retrieve(frame->image) && !frame->image.empty();
}

}  // namespace anchora
