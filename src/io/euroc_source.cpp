// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/io/euroc_source.hpp"

#include <opencv2/imgcodecs.hpp>

#include <fstream>
#include <stdexcept>

namespace anchora {

namespace {

std::string trim(const std::string& s) {
  const auto begin = s.find_first_not_of(" \t\r\n");
  if (begin == std::string::npos) return "";
  const auto end = s.find_last_not_of(" \t\r\n");
  return s.substr(begin, end - begin + 1);
}

}  // namespace

EurocSource::EurocSource(const std::string& root, const std::string& camera) {
  const std::string dir = root + "/mav0/" + camera;
  std::ifstream csv(dir + "/data.csv");
  if (!csv) throw std::runtime_error("cannot open " + dir + "/data.csv");

  std::string line;
  while (std::getline(csv, line)) {
    line = trim(line);
    if (line.empty() || line[0] == '#') continue;
    const auto comma = line.find(',');
    if (comma == std::string::npos) throw std::runtime_error("malformed line in " + dir + "/data.csv: " + line);
    entries_.push_back({std::stoll(line.substr(0, comma)), dir + "/data/" + trim(line.substr(comma + 1))});
  }
  if (!entries_.empty()) {
    const cv::Mat first = cv::imread(entries_.front().path, cv::IMREAD_UNCHANGED);
    if (first.empty()) throw std::runtime_error("cannot read " + entries_.front().path);
    width_ = first.cols;
    height_ = first.rows;
  }
}

bool EurocSource::next(ImageFrame* frame) {
  if (cursor_ >= entries_.size()) return false;
  const Entry& entry = entries_[cursor_++];
  frame->timestamp_ns = entry.timestamp_ns;
  frame->image = cv::imread(entry.path, cv::IMREAD_UNCHANGED);
  if (frame->image.empty()) throw std::runtime_error("cannot read " + entry.path);
  return true;
}

}  // namespace anchora
