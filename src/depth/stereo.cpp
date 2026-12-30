// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/depth/stereo.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <optional>

namespace anchora {

namespace {

// Normalized correlation of a patch of `a` around (x, y) with those of `b` on the same row around first,
// first + 1, ... Both patches are taken without their mean: the exposures may differ.
void correlateRow(const cv::Mat& a, const cv::Mat& b, int x, int y, int radius, int first, int count,
                  std::vector<float>* scores) {
  const int side = 2 * radius + 1, width = count + side - 1;
  const auto n = static_cast<float>(side * side);
  // Whole numbers, and all places at once for each pixel of the patch: several times faster than place by place.
  thread_local std::vector<int> cross, sums, squares;
  cross.assign(static_cast<size_t>(count), 0);
  sums.assign(static_cast<size_t>(width), 0);
  squares.assign(static_cast<size_t>(width), 0);
  int sum = 0, square = 0;
  for (int dy = -radius; dy <= radius; ++dy) {
    const uchar* row = a.ptr<uchar>(y + dy) + x - radius;
    for (int i = 0; i < side; ++i) sum += row[i], square += row[i] * row[i];
  }
  const float variance = static_cast<float>(square) - static_cast<float>(sum) * static_cast<float>(sum) / n;
  scores->assign(static_cast<size_t>(count), -1.0f);
  if (variance < n) return;  // flat
  for (int dy = -radius; dy <= radius; ++dy) {
    const uchar* patch = a.ptr<uchar>(y + dy) + x - radius;
    const uchar* row = b.ptr<uchar>(y + dy) + first - radius;
    for (int i = 0; i < side; ++i) {
      const auto p = static_cast<unsigned short>(patch[i]);
      const uchar* __restrict q = row + i;
      int* __restrict out = cross.data();
      for (int c = 0; c < count; ++c) out[c] += static_cast<unsigned short>(p * q[c]);
    }
    int *__restrict s = sums.data(), *__restrict ss = squares.data();
    for (int i = 0; i < width; ++i) {
      const auto q = static_cast<unsigned short>(row[i]);
      s[i] += q;
      ss[i] += static_cast<unsigned short>(q * q);
    }
  }
  int s = 0, ss = 0;
  for (int i = 0; i < side - 1; ++i) s += sums[static_cast<size_t>(i)], ss += squares[static_cast<size_t>(i)];
  for (int c = 0; c < count; ++c) {
    s += sums[static_cast<size_t>(c + side - 1)];
    ss += squares[static_cast<size_t>(c + side - 1)];
    const float v = static_cast<float>(ss) - static_cast<float>(s) * static_cast<float>(s) / n;
    if (v >= n) {
      (*scores)[static_cast<size_t>(c)] = (static_cast<float>(cross[static_cast<size_t>(c)]) -
                                           static_cast<float>(sum) * static_cast<float>(s) / n) / std::sqrt(v * variance);
    }
    s -= sums[static_cast<size_t>(c)];
    ss -= squares[static_cast<size_t>(c)];
  }
}

// Column of the right image that shows the patch around `p` of the left one, starting within a pixel or two
// of `x`: Gauss-Newton steps on the interpolated image. A parabola through the scores of whole pixels would
// pull the result towards whole pixels, and with it every depth.
std::optional<double> refine(const cv::Mat& left, const cv::Mat& right, const cv::Point2f& p, double x,
                             const StereoConfig& config) {
  const int r = config.refine_radius, side = 2 * r + 1, n = side * side;
  const int u = static_cast<int>(std::floor(p.x)), v = static_cast<int>(std::floor(p.y));
  const float fu = p.x - static_cast<float>(u), fv = p.y - static_cast<float>(v);
  if (u < r || v < r || u + r + 1 >= left.cols || v + r + 1 >= left.rows) return std::nullopt;
  std::vector<float> a(static_cast<size_t>(n)), b(a.size()), g(a.size());
  float mean_a = 0.0f;
  size_t i = 0;
  for (int dy = -r; dy <= r; ++dy) {
    const uchar *top = left.ptr<uchar>(v + dy) + u - r, *bottom = left.ptr<uchar>(v + dy + 1) + u - r;
    for (int dx = 0; dx < side; ++dx, ++i) {
      a[i] = (1 - fv) * ((1 - fu) * top[dx] + fu * top[dx + 1]) + fv * ((1 - fu) * bottom[dx] + fu * bottom[dx + 1]);
      mean_a += a[i];
    }
  }
  mean_a /= static_cast<float>(n);
  float var_a = 0.0f;
  for (float& q : a) q -= mean_a, var_a += q * q;
  if (var_a <= 0.0f) return std::nullopt;
  const double start = x;
  double correlation = 0.0;
  for (int iteration = 0; iteration < 10; ++iteration) {
    const int c = static_cast<int>(std::floor(x));
    if (c - r < 1 || c + r + 2 >= right.cols) return std::nullopt;
    const auto f = static_cast<float>(x - c);
    float mean_b = 0.0f, mean_g = 0.0f;
    i = 0;
    for (int dy = -r; dy <= r; ++dy) {
      const uchar *top = right.ptr<uchar>(v + dy) + c - r, *bottom = right.ptr<uchar>(v + dy + 1) + c - r;
      const auto at = [&](int k) { return (1 - fv) * top[k] + fv * bottom[k]; };
      for (int dx = 0; dx < side; ++dx, ++i) {
        const float q0 = at(dx - 1), q1 = at(dx), q2 = at(dx + 1), q3 = at(dx + 2);
        b[i] = (1 - f) * q1 + f * q2;
        g[i] = 0.5f * ((1 - f) * (q2 - q0) + f * (q3 - q1));
        mean_b += b[i];
        mean_g += g[i];
      }
    }
    mean_b /= static_cast<float>(n);
    mean_g /= static_cast<float>(n);
    float var_b = 0.0f, ab = 0.0f, gg = 0.0f, ga = 0.0f, gb = 0.0f;
    for (i = 0; i < a.size(); ++i) {
      const float q = b[i] - mean_b, h = g[i] - mean_g;
      var_b += q * q;
      ab += a[i] * q;
      gg += h * h;
      ga += h * a[i];
      gb += h * q;
    }
    // Only an edge along the row: it looks the same everywhere on it.
    if (var_b <= 0.0f || gg < config.min_gradient * n) return std::nullopt;
    correlation = ab / std::sqrt(var_a * var_b);
    const double step = (ga * std::sqrt(var_b / var_a) - gb) / gg;
    x += step;
    if (std::abs(x - start) > 2.5) return std::nullopt;
    if (std::abs(step) < 0.01) break;
  }
  if (correlation < config.min_correlation) return std::nullopt;
  return x;
}

}  // namespace

std::vector<float> StereoMatcher::depths(const cv::Mat& left, const cv::Mat& right,
                                         const std::vector<cv::Point2f>& pixels) const {
  std::vector<float> out(pixels.size(), 0.0f);
  if (left.empty() || right.empty() || pixels.empty()) return out;
  CV_Assert(left.type() == CV_8UC1 && right.type() == CV_8UC1 && left.size() == right.size());
  // The whole range is searched at half the resolution, where a patch covers more and there is less to search.
  cv::Mat a, b;
  cv::resize(left, a, {left.cols / 2, left.rows / 2}, 0, 0, cv::INTER_AREA);
  cv::resize(right, b, a.size(), 0, 0, cv::INTER_AREA);
  const double min_disparity = config_.focal_baseline / config_.max_depth;
  const double max_disparity = config_.focal_baseline / config_.min_depth;
  const int nearest = static_cast<int>(std::ceil(max_disparity / 2)) + 1;
  const int farthest = std::max(0, static_cast<int>(std::floor(min_disparity / 2)) - 1);
  const int r = config_.search_radius;
  cv::parallel_for_(cv::Range(0, static_cast<int>(pixels.size())), [&](const cv::Range& range) {
    std::vector<float> scores;
    for (int k = range.start; k < range.end; ++k) {
      const cv::Point2f& p = pixels[static_cast<size_t>(k)];
      const int x = cvRound((p.x - 0.5f) / 2), y = cvRound((p.y - 0.5f) / 2);
      if (x < r || y < r || x + r >= a.cols || y + r >= a.rows) continue;
      const int first = std::max(r, x - nearest), last = x - farthest;
      if (last < first) continue;
      correlateRow(a, b, x, y, r, first, last - first + 1, &scores);
      const int best = static_cast<int>(std::max_element(scores.begin(), scores.end()) - scores.begin());
      const float score = scores[static_cast<size_t>(best)];
      if (score < 0.5f) continue;
      float other = -1.0f;
      for (int c = 0; c < static_cast<int>(scores.size()); ++c) {
        if (std::abs(c - best) > 2) other = std::max(other, scores[static_cast<size_t>(c)]);
      }
      if (1.0f - score > config_.max_ambiguity * (1.0f - other)) continue;
      // The other way round: a point that only the left camera sees gets somebody else's match.
      const int found = first + best;
      const int from = std::max(r, found + farthest), to = std::min(a.cols - 1 - r, found + nearest);
      if (from > to) continue;
      correlateRow(b, a, found, y, r, from, to - from + 1, &scores);
      if (std::abs(from + static_cast<int>(std::max_element(scores.begin(), scores.end()) - scores.begin()) - x) > 1) continue;
      const std::optional<double> column = refine(left, right, p, p.x - 2.0 * (x - found), config_);
      if (!column) continue;
      const double disparity = p.x - *column;
      if (disparity < min_disparity || disparity > max_disparity) continue;
      out[static_cast<size_t>(k)] = static_cast<float>(config_.focal_baseline / disparity);
    }
  }, 4);
  return out;
}

}  // namespace anchora
