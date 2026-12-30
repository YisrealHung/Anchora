// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/io/tum_source.hpp"

#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <sstream>
#include <stdexcept>

namespace anchora {

namespace {

std::vector<std::pair<int64_t, std::string>> readList(const std::string& root, const std::string& name) {
  std::ifstream list(root + "/" + name);
  if (!list) throw std::runtime_error("cannot open " + root + "/" + name);
  std::vector<std::pair<int64_t, std::string>> entries;
  std::string line;
  while (std::getline(list, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream fields(line);
    std::string stamp, file;
    if (!(fields >> stamp >> file)) continue;
    entries.emplace_back(parseSecondsToNs(stamp), root + "/" + file);
  }
  return entries;
}

}  // namespace

TumSource::TumSource(const std::string& root, bool load_depth, double max_depth_dt_s, bool stereo) : stereo_(stereo) {
  for (auto& [stamp, path] : readList(root, "rgb.txt")) entries_.push_back({stamp, path, ""});
  if (load_depth) {
    auto depth = readList(root, stereo ? "right.txt" : "depth.txt");
    std::sort(depth.begin(), depth.end());
    const auto max_dt = static_cast<int64_t>(max_depth_dt_s * 1e9);
    for (auto& entry : entries_) {
      const auto it = std::lower_bound(depth.begin(), depth.end(), std::make_pair(entry.timestamp_ns, std::string()));
      int64_t best_dt = max_dt + 1;
      for (auto c : {it - (it == depth.begin() ? 0 : 1), it}) {
        if (c == depth.end()) continue;
        const int64_t dt = std::llabs(c->first - entry.timestamp_ns);
        if (dt < best_dt) {
          best_dt = dt;
          entry.depth_path = c->second;
        }
      }
      if (best_dt > max_dt) entry.depth_path.clear();
      if (!entry.depth_path.empty()) ++with_depth_;
    }
  }
  if (!entries_.empty()) {
    const cv::Mat first = cv::imread(entries_.front().path, cv::IMREAD_UNCHANGED);
    if (first.empty()) throw std::runtime_error("cannot read " + entries_.front().path);
    width_ = first.cols;
    height_ = first.rows;
  }
}

bool TumSource::next(ImageFrame* frame) {
  if (cursor_ >= entries_.size()) return false;
  read(entries_[cursor_++], frame);
  return true;
}

bool TumSource::nearest(int64_t timestamp_ns, int64_t max_dt_ns, ImageFrame* frame) const {
  auto it = std::lower_bound(entries_.begin(), entries_.end(), timestamp_ns,
                             [](const Entry& e, int64_t t) { return e.timestamp_ns < t; });
  if (it != entries_.begin() &&
      (it == entries_.end() || timestamp_ns - std::prev(it)->timestamp_ns < it->timestamp_ns - timestamp_ns)) {
    --it;
  }
  if (it == entries_.end() || std::llabs(it->timestamp_ns - timestamp_ns) > max_dt_ns) return false;
  read(*it, frame);
  return true;
}

void TumSource::read(const Entry& entry, ImageFrame* frame) const {
  frame->timestamp_ns = entry.timestamp_ns;
  frame->image = cv::imread(entry.path, cv::IMREAD_UNCHANGED);
  if (frame->image.empty()) throw std::runtime_error("cannot read " + entry.path);
  frame->depth.release();
  frame->right.release();
  if (stereo_ && !entry.depth_path.empty()) {
    frame->right = cv::imread(entry.depth_path, cv::IMREAD_UNCHANGED);
    if (frame->right.size() != frame->image.size()) throw std::runtime_error("not the size of the left image: " + entry.depth_path);
  } else if (!entry.depth_path.empty()) {
    frame->depth = cv::imread(entry.depth_path, cv::IMREAD_UNCHANGED);
    if (frame->depth.empty() || frame->depth.type() != CV_16UC1) {
      throw std::runtime_error("cannot read 16-bit depth " + entry.depth_path);
    }
  }
}

}  // namespace anchora
