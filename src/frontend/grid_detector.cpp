// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/frontend/grid_detector.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>

namespace anchora {

namespace {

constexpr int kFullRefreshFrames = 30;
// Context around a cell so the 3x3 gradient and block windows see real pixels.
constexpr int kCellMargin = 4;

cv::Mat shiTomasi(const cv::Mat& gray) {
  cv::Mat response;
  cv::cornerMinEigenVal(gray, response, 3, 3);
  return response;
}

}  // namespace

std::vector<cv::Point2f> detectGridFeatures(const cv::Mat& gray, const std::vector<cv::Point2f>& existing,
                                            const FrontendConfig& config, GridDetectorState* state) {
  CV_Assert(gray.type() == CV_8UC1);
  const int width = gray.cols, height = gray.rows;
  const int cells = config.grid_cols * config.grid_rows;
  // Rounded down so the total never exceeds max_features.
  const int quota = std::max(1, config.max_features / cells);
  const double cell_w = static_cast<double>(width) / config.grid_cols;
  const double cell_h = static_cast<double>(height) / config.grid_rows;
  auto cell_of = [&](const cv::Point2f& p) {
    const int cx = std::clamp(static_cast<int>(p.x / cell_w), 0, config.grid_cols - 1);
    const int cy = std::clamp(static_cast<int>(p.y / cell_h), 0, config.grid_rows - 1);
    return cy * config.grid_cols + cx;
  };
  auto cell_rect = [&](int index) {
    const int cx = index % config.grid_cols, cy = index / config.grid_cols;
    const int x0 = static_cast<int>(std::lround(cx * cell_w)), x1 = static_cast<int>(std::lround((cx + 1) * cell_w));
    const int y0 = static_cast<int>(std::lround(cy * cell_h)), y1 = static_cast<int>(std::lround((cy + 1) * cell_h));
    return cv::Rect(x0, y0, x1 - x0, y1 - y0);
  };

  // Features already tracked fill their cell's quota and block their neighborhood.
  std::vector<int> count(static_cast<size_t>(cells), 0);
  cv::Mat blocked = cv::Mat::zeros(gray.size(), CV_8U);
  const int radius = std::max(1, static_cast<int>(std::lround(config.min_distance_px)));
  for (const auto& p : existing) {
    ++count[static_cast<size_t>(cell_of(p))];
    cv::circle(blocked, p, radius, cv::Scalar(255), cv::FILLED);
  }
  std::vector<int> needy;
  for (int i = 0; i < cells; ++i) {
    if (count[static_cast<size_t>(i)] < quota) needy.push_back(i);
  }
  if (needy.empty()) return {};

  // Threshold reference: the whole-image maximum, recomputed only when needed.
  const bool full = !state || state->max_response <= 0.0 || 2 * needy.size() > static_cast<size_t>(cells) ||
                    state->frames_since_full >= kFullRefreshFrames;
  cv::Mat full_response;
  double reference = 0.0;
  if (full) {
    full_response = shiTomasi(gray);
    cv::minMaxLoc(full_response, nullptr, &reference);
    if (state) {
      state->max_response = reference;
      state->frames_since_full = 0;
    }
  } else {
    reference = state->max_response;
    ++state->frames_since_full;
  }
  const double threshold = std::max(config.quality_level * reference, config.min_response);
  const int border = std::max(config.border_px, 1);
  const cv::Rect usable(border, border, width - 2 * border, height - 2 * border);
  const cv::Rect image_rect(0, 0, width, height);

  std::vector<cv::Point2f> added;
  std::vector<cv::Point> local_points;
  std::vector<std::pair<float, cv::Point>> ranked;
  for (int index : needy) {
    int needed = quota - count[static_cast<size_t>(index)];
    const cv::Rect cell = cell_rect(index) & usable;
    if (cell.empty()) continue;
    const cv::Rect region =
        cv::Rect(cell.x - kCellMargin, cell.y - kCellMargin, cell.width + 2 * kCellMargin,
                 cell.height + 2 * kCellMargin) &
        image_rect;
    const cv::Mat response = full ? full_response(region) : shiTomasi(gray(region));
    if (!full) {
      double local_max = 0.0;
      cv::minMaxLoc(response, nullptr, &local_max);
      state->max_response = std::max(state->max_response, local_max);
    }

    // 3x3 non-maximum suppression above the threshold.
    cv::Mat dilated;
    cv::dilate(response, dilated, cv::Mat());
    const cv::Mat candidates = (response >= dilated) & (response > threshold);
    cv::findNonZero(candidates, local_points);

    ranked.clear();
    for (const auto& local : local_points) {
      const cv::Point p = local + region.tl();
      if (cell.contains(p)) ranked.emplace_back(response.at<float>(local), p);
    }
    std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    for (const auto& candidate : ranked) {
      if (needed == 0) break;
      if (blocked.at<uchar>(candidate.second) != 0) continue;
      added.emplace_back(static_cast<float>(candidate.second.x), static_cast<float>(candidate.second.y));
      cv::circle(blocked, candidate.second, radius, cv::Scalar(255), cv::FILLED);
      --needed;
    }
  }

  if (!added.empty()) {
    std::vector<cv::Point2f> refined = added;
    cv::cornerSubPix(gray, refined, cv::Size(3, 3), cv::Size(-1, -1),
                     cv::TermCriteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 20, 0.03));
    // Refinement is only trusted near the detected pixel: on corner-poor texture it can
    // drift by several pixels, which would break the spacing and the border margin.
    for (size_t i = 0; i < added.size(); ++i) {
      if (usable.contains(refined[i]) && cv::norm(refined[i] - added[i]) <= 1.0) added[i] = refined[i];
    }
  }
  return added;
}

}  // namespace anchora
