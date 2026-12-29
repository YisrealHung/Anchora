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

// The measure of Harris and Stephens, of the gradients in a window of 7 pixels.
float harris(const cv::Mat& image, int x, int y) {
  constexpr int kHalf = 3;
  constexpr double kScale = 1e-10;  // keeps the numbers small; only their order counts
  const auto step = static_cast<std::ptrdiff_t>(image.step);
  double xx = 0.0, yy = 0.0, xy = 0.0;
  for (int v = -kHalf; v <= kHalf; ++v) {
    const uchar* q = image.ptr<uchar>(y + v) + x - kHalf;
    for (int u = -kHalf; u <= kHalf; ++u, ++q) {
      const int dx = 2 * (q[1] - q[-1]) + (q[1 - step] - q[-1 - step]) + (q[1 + step] - q[-1 + step]);
      const int dy = 2 * (q[step] - q[-step]) + (q[step - 1] - q[-step - 1]) + (q[step + 1] - q[-step + 1]);
      xx += dx * dx;
      yy += dy * dy;
      xy += dx * dy;
    }
  }
  return static_cast<float>((xx * yy - xy * xy - 0.04 * (xx + yy) * (xx + yy)) * kScale);
}

// Direction from the corner to the centroid of the intensity around it (Rosin 1999; Rublee et al. 2011), degrees.
float orientation(const cv::Mat& image, int x, int y) {
  constexpr int kRadius = 15;
  int m01 = 0, m10 = 0;
  for (int v = -kRadius; v <= kRadius; ++v) {
    const uchar* row = image.ptr<uchar>(y + v) + x;
    const int half = cvRound(std::sqrt(static_cast<double>(kRadius * kRadius - v * v)));
    int sum = 0;
    for (int u = -half; u <= half; ++u) {
      m10 += u * row[u];
      sum += row[u];
    }
    m01 += v * sum;
  }
  return cv::fastAtan2(static_cast<float>(m01), static_cast<float>(m10));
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

void refineOrb(const cv::Mat& gray, std::vector<OrbKeypoint>* keypoints) {
  constexpr int kMaxOctave = 3;  // the corners of coarser levels are larger than the window
  std::vector<size_t> fine;
  for (size_t i = 0; i < keypoints->size(); ++i) {
    if ((*keypoints)[i].octave <= kMaxOctave) fine.push_back(i);
  }
  constexpr size_t kPart = 100;
  cv::parallel_for_(cv::Range(0, static_cast<int>((fine.size() + kPart - 1) / kPart)), [&](const cv::Range& range) {
    for (int part = range.start; part < range.end; ++part) {
      const size_t begin = static_cast<size_t>(part) * kPart, end = std::min(fine.size(), begin + kPart);
      std::vector<cv::Point2f> points;
      for (size_t i = begin; i < end; ++i) points.push_back((*keypoints)[fine[i]].pixel);
      cv::cornerSubPix(gray, points, cv::Size(3, 3), cv::Size(-1, -1),
                       cv::TermCriteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 10, 0.03));
      for (size_t i = begin; i < end; ++i) {
        OrbKeypoint& k = (*keypoints)[fine[i]];
        // Farther than a pixel of its level: another corner, or none.
        if (cv::norm(points[i - begin] - k.pixel) <= std::pow(1.2, k.octave)) k.pixel = points[i - begin];
      }
    }
  });
}

std::vector<OrbKeypoint> detectOrbParallel(const cv::Mat& gray, const OrbConfig& config) {
  std::vector<OrbKeypoint> out;
  if (gray.empty() || gray.type() != CV_8UC1 || config.features <= 0 || config.levels <= 0) return out;
  constexpr int kBorder = 31;  // what the descriptors need
  constexpr int kFastThreshold = 20, kFastThresholdBlurred = 7;
  const size_t levels = static_cast<size_t>(config.levels);
  std::vector<cv::Mat> pyramid{gray};
  std::vector<double> scale{1.0};
  double shares = 1.0;
  for (size_t l = 1; l < levels; ++l) {
    scale.push_back(scale.back() * config.scale_factor);
    shares += 1.0 / scale.back();
    cv::Mat smaller;
    cv::resize(pyramid.back(), smaller,
               cv::Size(std::max(1, cvRound(gray.cols / scale[l])), std::max(1, cvRound(gray.rows / scale[l]))));
    pyramid.push_back(smaller);
  }

  // Every level gives a share of the corners: FAST, the best of them by the measure of Harris.
  std::vector<std::vector<cv::KeyPoint>> by_level(levels);
  cv::parallel_for_(cv::Range(0, config.levels), [&](const cv::Range& range) {
    for (int level = range.start; level < range.end; ++level) {
      const size_t l = static_cast<size_t>(level);
      const cv::Mat& image = pyramid[l];
      const int wanted = cvRound(config.oversample * config.features / (scale[l] * shares));
      std::vector<cv::KeyPoint>& corners = by_level[l];
      // A blurred or dim image has few corners with much contrast: then the weaker ones as well.
      for (int threshold : {kFastThreshold, kFastThresholdBlurred}) {
        cv::FAST(image, corners, threshold, true);
        cv::KeyPointsFilter::runByImageBorder(corners, image.size(), kBorder);
        if (static_cast<int>(corners.size()) >= wanted) break;
      }
      cv::KeyPointsFilter::retainBest(corners, 2 * wanted);
      for (cv::KeyPoint& k : corners) k.response = harris(image, cvRound(k.pt.x), cvRound(k.pt.y));
      cv::KeyPointsFilter::retainBest(corners, wanted);
      for (cv::KeyPoint& k : corners) {
        k.angle = orientation(image, cvRound(k.pt.x), cvRound(k.pt.y));
        k.octave = level;
        k.size = static_cast<float>(31.0 * scale[l]);
        k.pt *= static_cast<float>(scale[l]);
      }
    }
  });
  std::vector<cv::KeyPoint> detected;
  for (const auto& corners : by_level) detected.insert(detected.end(), corners.begin(), corners.end());

  // The descriptors in two parts of about the same work: the two finest levels have a good third of the points
  // and most of the pixels.
  std::vector<cv::KeyPoint> parts[2];
  for (const cv::KeyPoint& k : spread(detected, gray.size(), config)) parts[k.octave < 2 ? 0 : 1].push_back(k);
  std::vector<OrbKeypoint> described[2];
  cv::parallel_for_(cv::Range(0, 2), [&](const cv::Range& range) {
    for (int p = range.start; p < range.end; ++p) {
      if (parts[p].empty()) continue;
      const cv::Ptr<cv::ORB> orb = cv::ORB::create(config.features, config.scale_factor, config.levels);
      describe(gray, *orb, std::move(parts[p]), &described[p]);
    }
  }, 2);
  out = std::move(described[0]);
  out.insert(out.end(), described[1].begin(), described[1].end());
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

}  // namespace anchora
