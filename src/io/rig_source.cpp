// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/io/rig_source.hpp"

#include <future>
#include <stdexcept>

namespace anchora {

RigSource::RigSource(const std::string& root, const std::vector<std::string>& cameras, double max_dt_s,
                     const std::vector<bool>& stereo)
    : max_dt_ns_(static_cast<int64_t>(max_dt_s * 1e9)) {
  if (cameras.empty()) throw std::invalid_argument("RigSource: no camera");
  for (size_t i = 0; i < cameras.size(); ++i) {
    const bool pair = i < stereo.size() && stereo[i];
    cameras_.push_back(std::make_unique<TumSource>(root + "/" + cameras[i], true, pair ? max_dt_s : 0.02, pair));
  }
}

bool RigSource::next(std::vector<ImageFrame>* images) {
  images->assign(cameras_.size(), ImageFrame{});
  if (!cameras_[0]->next(&(*images)[0])) return false;
  // Most of the time is the decoding of the files, for every camera on its own.
  std::vector<std::future<void>> others;
  for (size_t i = 1; i < cameras_.size(); ++i) {
    others.push_back(std::async(std::launch::async, [this, images, i]() {
      cameras_[i]->nearest((*images)[0].timestamp_ns, max_dt_ns_, &(*images)[i]);
    }));
  }
  for (auto& other : others) other.get();
  return true;
}

}  // namespace anchora
