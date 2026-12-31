// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/frontend/orb_features.hpp"

#include <opencv2/features2d.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace anchora {

namespace {

// Every cell first keeps its strongest corners up to an equal share, then the remaining budget goes to the
// strongest of the rest, wherever they are.
std::vector<cv::KeyPoint> spread(const std::vector<cv::KeyPoint>& detected, const cv::Size& size, const OrbConfig& config) {
  const int cells = config.grid_cols * config.grid_rows;
  const size_t quota = static_cast<size_t>(std::max(1, config.features / cells));
  std::vector<std::vector<size_t>> by_cell(static_cast<size_t>(cells));
  const auto cellOf = [](float v, int cells, int size) {
    return std::clamp(static_cast<int>(v * cells / size), 0, cells - 1);
  };
  for (size_t i = 0; i < detected.size(); ++i) {
    const int cx = cellOf(detected[i].pt.x, config.grid_cols, size.width);
    const int cy = cellOf(detected[i].pt.y, config.grid_rows, size.height);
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

  return keypoints;
}

// Appends the keypoints with their descriptors; those that cannot be described are left out.
void describe(const cv::Mat& gray, cv::ORB& orb, std::vector<cv::KeyPoint> keypoints, std::vector<OrbKeypoint>* out) {
  cv::Mat descriptors;
  orb.compute(gray, keypoints, descriptors);
  for (int k = 0; k < descriptors.rows; ++k) {
    OrbKeypoint p;
    p.pixel = keypoints[static_cast<size_t>(k)].pt;
    p.octave = keypoints[static_cast<size_t>(k)].octave;
    std::memcpy(p.descriptor.data(), descriptors.ptr<uint8_t>(k), p.descriptor.size());
    out->push_back(p);
  }
}

}  // namespace

std::vector<OrbKeypoint> detectOrb(const cv::Mat& gray, const OrbConfig& config) {
  std::vector<OrbKeypoint> out;
  if (gray.empty() || gray.type() != CV_8UC1 || config.features <= 0) return out;
  const cv::Ptr<cv::ORB> orb = cv::ORB::create(static_cast<int>(config.features * config.oversample),
                                               config.scale_factor, config.levels);
  std::vector<cv::KeyPoint> detected;
  orb->detect(gray, detected);

  describe(gray, *orb, spread(detected, gray.size(), config), &out);
  return out;
}

std::vector<OrbKeypoint> describeAt(const cv::Mat& gray, const std::vector<cv::Point2f>& pixels, std::vector<bool>* ok) {
  constexpr int kHalf = 15;     // radius of the patch
  constexpr int kBorder = 24;   // the rotated sampling pattern has to fit in
  static const std::vector<int> reach = [] {
    std::vector<int> u;
    for (int v = 0; v <= kHalf; ++v) u.push_back(static_cast<int>(std::sqrt(static_cast<double>(kHalf * kHalf - v * v))));
    return u;
  }();
  std::vector<OrbKeypoint> out(pixels.size());
  ok->assign(pixels.size(), false);
  std::vector<cv::KeyPoint> points;
  for (size_t i = 0; i < pixels.size(); ++i) {
    out[i].pixel = pixels[i];
    const int x = cvRound(pixels[i].x), y = cvRound(pixels[i].y);
    if (x < kBorder || y < kBorder || x >= gray.cols - kBorder || y >= gray.rows - kBorder) continue;
    int m01 = 0, m10 = 0;  // intensity centroid
    for (int v = -kHalf; v <= kHalf; ++v) {
      const uchar* row = gray.ptr<uchar>(y + v) + x;
      const int r = reach[static_cast<size_t>(std::abs(v))];
      int sum = 0;
      for (int u = -r; u <= r; ++u) {
        sum += row[u];
        m10 += u * row[u];
      }
      m01 += v * sum;
    }
    cv::KeyPoint k(pixels[i], 31.0f, cv::fastAtan2(static_cast<float>(m01), static_cast<float>(m10)), 0.0f, 0, static_cast<int>(i));
    points.push_back(k);
  }
  if (points.empty()) return out;
  thread_local const cv::Ptr<cv::ORB> orb = cv::ORB::create(1000, 1.2f, 1, 23, 0, 2, cv::ORB::HARRIS_SCORE, 31);
  cv::Mat descriptors;
  orb->compute(gray, points, descriptors);
  for (size_t k = 0; k < points.size(); ++k) {
    const auto i = static_cast<size_t>(points[k].class_id);
    std::memcpy(out[i].descriptor.data(), descriptors.ptr(static_cast<int>(k)), 32);
    (*ok)[i] = true;
  }
  return out;
}

std::vector<OrbKeypoint> describeAt(const cv::Mat& gray, const std::vector<cv::Point2f>& pixels, std::vector<bool>* ok,
                                    int octave, double scale_factor) {
  if (octave <= 0) return describeAt(gray, pixels, ok);
  const double scale = std::pow(scale_factor, -octave);
  cv::Mat small;
  cv::resize(gray, small, cv::Size(cvRound(gray.cols * scale), cvRound(gray.rows * scale)), 0.0, 0.0, cv::INTER_AREA);
  const float sx = static_cast<float>(small.cols) / static_cast<float>(gray.cols);
  const float sy = static_cast<float>(small.rows) / static_cast<float>(gray.rows);
  std::vector<cv::Point2f> scaled;
  scaled.reserve(pixels.size());
  for (const cv::Point2f& p : pixels) scaled.emplace_back((p.x + 0.5f) * sx - 0.5f, (p.y + 0.5f) * sy - 0.5f);
  std::vector<OrbKeypoint> out = describeAt(small, scaled, ok);
  for (size_t i = 0; i < out.size(); ++i) {
    out[i].pixel = pixels[i];
    out[i].octave = octave;
  }
  return out;
}

}  // namespace anchora
