// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/frontend/orb_features.hpp"

#include <opencv2/features2d.hpp>

#include <algorithm>
#include <cstring>

namespace anchora {

std::vector<OrbKeypoint> detectOrb(const cv::Mat& gray, const OrbConfig& config) {
  std::vector<OrbKeypoint> out;
  if (gray.empty() || gray.type() != CV_8UC1 || config.features <= 0) return out;
  const cv::Ptr<cv::ORB> orb = cv::ORB::create(static_cast<int>(config.features * config.oversample),
                                               config.scale_factor, config.levels);
  std::vector<cv::KeyPoint> detected;
  orb->detect(gray, detected);

  // Spread: every cell first keeps its strongest corners up to an equal share, then the
  // remaining budget goes to the strongest of the rest, wherever they are.
  const int cells = config.grid_cols * config.grid_rows;
  const size_t quota = static_cast<size_t>(std::max(1, config.features / cells));
  std::vector<std::vector<size_t>> by_cell(static_cast<size_t>(cells));
  const auto cellOf = [](float v, int cells, int size) {
    return std::clamp(static_cast<int>(v * cells / size), 0, cells - 1);
  };
  for (size_t i = 0; i < detected.size(); ++i) {
    const int cx = cellOf(detected[i].pt.x, config.grid_cols, gray.cols);
    const int cy = cellOf(detected[i].pt.y, config.grid_rows, gray.rows);
    by_cell[static_cast<size_t>(cy * config.grid_cols + cx)].push_back(i);
  }
  const auto stronger = [&](size_t a, size_t b) { return detected[a].response > detected[b].response; };
  std::vector<size_t> kept, rest;
  for (auto& cell : by_cell) {
    std::sort(cell.begin(), cell.end(), stronger);
    for (size_t k = 0; k < cell.size(); ++k) (k < quota ? kept : rest).push_back(cell[k]);
  }
  std::sort(rest.begin(), rest.end(), stronger);
  for (size_t k = 0; k < rest.size() && kept.size() < static_cast<size_t>(config.features); ++k) {
    kept.push_back(rest[k]);
  }
  std::vector<cv::KeyPoint> keypoints;
  for (size_t i : kept) keypoints.push_back(detected[i]);

  cv::Mat descriptors;
  orb->compute(gray, keypoints, descriptors);  // may drop points it cannot describe
  for (int k = 0; k < descriptors.rows; ++k) {
    OrbKeypoint p;
    p.pixel = keypoints[static_cast<size_t>(k)].pt;
    p.octave = keypoints[static_cast<size_t>(k)].octave;
    std::memcpy(p.descriptor.data(), descriptors.ptr<uint8_t>(k), p.descriptor.size());
    out.push_back(p);
  }
  return out;
}

}  // namespace anchora
