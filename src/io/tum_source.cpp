// Copyright 2026 MyVO contributors. SPDX-License-Identifier: Apache-2.0
#include "myvo/io/tum_source.hpp"

#include <opencv2/imgcodecs.hpp>

#include <cctype>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace myvo {

int64_t parseSecondsToNs(const std::string& text) {
  const auto dot = text.find('.');
  const std::string whole = text.substr(0, dot);
  std::string fraction = dot == std::string::npos ? "" : text.substr(dot + 1);
  if (whole.empty() || fraction.size() > 9) throw std::runtime_error("bad timestamp '" + text + "'");
  for (char c : whole + fraction) {
    if (!std::isdigit(static_cast<unsigned char>(c))) throw std::runtime_error("bad timestamp '" + text + "'");
  }
  fraction.resize(9, '0');
  return std::stoll(whole) * 1'000'000'000LL + std::stoll(fraction);
}

TumSource::TumSource(const std::string& root) {
  std::ifstream list(root + "/rgb.txt");
  if (!list) throw std::runtime_error("cannot open " + root + "/rgb.txt");
  std::string line;
  while (std::getline(list, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream fields(line);
    std::string stamp, file;
    if (!(fields >> stamp >> file)) continue;
    entries_.push_back({parseSecondsToNs(stamp), root + "/" + file});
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
  const Entry& entry = entries_[cursor_++];
  frame->timestamp_ns = entry.timestamp_ns;
  frame->image = cv::imread(entry.path, cv::IMREAD_UNCHANGED);
  if (frame->image.empty()) throw std::runtime_error("cannot read " + entry.path);
  return true;
}

}  // namespace myvo
