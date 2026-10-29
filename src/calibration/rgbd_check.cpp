// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/calibration/rgbd_check.hpp"

#include <Eigen/Core>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace anchora {

namespace {

double median(std::vector<double> v) {
  if (v.empty()) return 0.0;
  const auto mid = v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2);
  std::nth_element(v.begin(), mid, v.end());
  return *mid;
}

// Rectangle [x0, x1] x [y0, y1] on the board plane (z = 0), in board coordinates.
struct BoardRect {
  double x0, y0, x1, y1;
  BoardRect shrunk(double m) const { return {x0 + m, y0 + m, x1 - m, y1 - m}; }
};

// The squares of the board. ChArUco corners sit at multiples of the square size from
// the board's outer corner; Anchora's chessboard object points start at the first inner corner.
BoardRect squaresRect(const BoardConfig& c) {
  const double s = c.square_size;
  if (c.type == BoardConfig::Type::Charuco) return {0.0, 0.0, c.squares_x * s, c.squares_y * s};
  return {-s, -s, (c.squares_x - 1) * s, (c.squares_y - 1) * s};
}

}  // namespace

RgbdBoardCheck checkRgbdBoard(const CameraModel& camera, const BoardConfig& board,
                              const BoardObservation& observation, const cv::Mat& depth_m,
                              const std::function<double(double)>& sigma, double margin_m) {
  RgbdBoardCheck result;
  CV_Assert(depth_m.type() == CV_32FC1);

  // --- Board pose from the color image alone (PnP on normalized coordinates).
  std::vector<cv::Point3d> object;
  std::vector<cv::Point2d> normalized;
  for (size_t i = 0; i < observation.image.size(); ++i) {
    Eigen::Vector2d xy;
    if (!camera.unprojectNormalized(Eigen::Vector2d(observation.image[i].x, observation.image[i].y), &xy)) continue;
    object.emplace_back(observation.object[i].x, observation.object[i].y, observation.object[i].z);
    normalized.emplace_back(xy.x(), xy.y());
  }
  if (object.size() < 6) return result;
  const cv::Mat identity = cv::Mat::eye(3, 3, CV_64F);
  cv::Mat rvec, tvec;
  if (!cv::solvePnP(object, normalized, identity, cv::noArray(), rvec, tvec, false, cv::SOLVEPNP_IPPE)) return result;
  cv::solvePnPRefineLM(object, normalized, identity, cv::noArray(), rvec, tvec);
  cv::Mat Rm;
  cv::Rodrigues(rvec, Rm);
  Eigen::Matrix3d R;
  Eigen::Vector3d t;
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) R(r, c) = Rm.at<double>(r, c);
    t[r] = tvec.at<double>(r);
  }
  result.distance_m = t.norm();
  const Eigen::Vector3d n = R.col(2);  // board normal in the camera frame
  const double d = n.dot(t);           // plane: n . X = d

  // --- Board regions in the image: the squares (for the outline) and their interior.
  auto mask_of = [&](const BoardRect& rect) {
    std::vector<cv::Point> polygon;
    for (const auto& corner : {Eigen::Vector2d(rect.x0, rect.y0), Eigen::Vector2d(rect.x1, rect.y0),
                               Eigen::Vector2d(rect.x1, rect.y1), Eigen::Vector2d(rect.x0, rect.y1)}) {
      Eigen::Vector2d pixel;
      if (!camera.project(R * Eigen::Vector3d(corner.x(), corner.y(), 0.0) + t, &pixel)) return cv::Mat();
      polygon.emplace_back(static_cast<int>(std::lround(pixel.x())), static_cast<int>(std::lround(pixel.y())));
    }
    cv::Mat mask = cv::Mat::zeros(depth_m.size(), CV_8U);
    cv::fillConvexPoly(mask, polygon, cv::Scalar(255));
    return mask;
  };
  const BoardRect squares = squaresRect(board);
  const cv::Mat outline = mask_of(squares.shrunk(-margin_m));  // the physical board edge
  const cv::Mat interior = mask_of(squares.shrunk(0.5 * board.square_size));
  if (outline.empty() || interior.empty()) return result;

  // Depth of the board plane along each pixel's ray (0 where the ray misses it).
  cv::Mat plane = cv::Mat::zeros(depth_m.size(), CV_32F);
  const cv::Rect box = cv::boundingRect(outline);
  for (int v = box.y; v < box.y + box.height; ++v) {
    for (int u = box.x; u < box.x + box.width; ++u) {
      if (!outline.at<uchar>(v, u)) continue;
      Eigen::Vector3d b;
      if (!camera.unproject(Eigen::Vector2d(u, v), &b) || b.z() <= 1e-9) continue;
      b /= b.z();
      const double denominator = n.dot(b);
      if (std::abs(denominator) > 1e-9) plane.at<float>(v, u) = static_cast<float>(d / denominator);
    }
  }

  // --- Scale, bias and noise on the interior.
  std::vector<double> ratios, distances;
  for (int v = box.y; v < box.y + box.height; ++v) {
    for (int u = box.x; u < box.x + box.width; ++u) {
      if (!interior.at<uchar>(v, u)) continue;
      const double z = depth_m.at<float>(v, u), z_plane = plane.at<float>(v, u);
      if (z <= 0.0 || z_plane <= 0.0) continue;
      ratios.push_back(z / z_plane);
      // The measured point is z * b with b.z = 1, so its signed distance to the plane
      // scales the depth difference by n . b = d / z_plane.
      distances.push_back((z - z_plane) * d / z_plane);
    }
  }
  result.pixels = static_cast<int>(ratios.size());
  if (result.pixels < 100) return result;
  result.scale_ratio = median(ratios);
  result.bias_m = median(distances);
  std::vector<double> deviations;
  for (double x : distances) deviations.push_back(std::abs(x - result.bias_m));
  result.noise_m = 1.4826 * median(deviations);

  // --- Depth-to-color offset: the shift that makes the most outline pixels agree with
  // the plane. Near the board edge a wrong shift samples the background instead.
  constexpr int kMaxShift = 8;
  double best = -1.0, worst = 2.0;
  for (int dy = -kMaxShift; dy <= kMaxShift; ++dy) {
    for (int dx = -kMaxShift; dx <= kMaxShift; ++dx) {
      int total = 0, agree = 0;
      for (int v = box.y; v < box.y + box.height; ++v) {
        for (int u = box.x; u < box.x + box.width; ++u) {
          if (!outline.at<uchar>(v, u)) continue;
          const double z_plane = plane.at<float>(v, u);
          const int su = u + dx, sv = v + dy;
          if (z_plane <= 0.0 || su < 0 || sv < 0 || su >= depth_m.cols || sv >= depth_m.rows) continue;
          ++total;
          // Depth is corrected for the scale found above, so a scale error does not bias the offset.
          const double z = depth_m.at<float>(sv, su) / result.scale_ratio;
          if (z > 0.0 && std::abs(z - z_plane) <= std::max(3.0 * sigma(z_plane), 0.01 * z_plane)) ++agree;
        }
      }
      if (total == 0) continue;
      const double fraction = static_cast<double>(agree) / total;
      worst = std::min(worst, fraction);
      // Ties (shifts the border hides) resolve toward no offset.
      const bool closer = dx * dx + dy * dy < result.offset.x * result.offset.x + result.offset.y * result.offset.y;
      if (fraction > best + 1e-9 || (fraction > best - 1e-9 && closer)) {
        best = std::max(best, fraction);
        result.offset = cv::Point(dx, dy);
      }
    }
  }
  // A board flat against a wall has no outline in the depth image: the offset is unknown.
  result.offset_observable = best - worst >= 0.05;
  result.ok = true;
  return result;
}

RgbdCheckSummary summarizeRgbdChecks(const std::vector<RgbdBoardCheck>& checks) {
  RgbdCheckSummary summary;
  std::vector<double> scale, bias, noise, dx, dy;
  for (const auto& c : checks) {
    if (!c.ok) continue;
    scale.push_back(c.scale_ratio);
    bias.push_back(c.bias_m);
    noise.push_back(c.noise_m);
    if (c.offset_observable) {
      dx.push_back(c.offset.x);
      dy.push_back(c.offset.y);
    }
  }
  summary.views = static_cast<int>(scale.size());
  summary.offset_views = static_cast<int>(dx.size());
  if (scale.empty()) {
    summary.findings.push_back("no usable views (board not found or no depth on it)");
    return summary;
  }
  summary.scale_ratio = median(scale);
  summary.bias_m = median(bias);
  summary.noise_m = median(noise);
  summary.offset = cv::Point(static_cast<int>(std::lround(median(dx))), static_cast<int>(std::lround(median(dy))));

  std::ostringstream text;
  if (std::abs(summary.scale_ratio - 1.0) > 0.01) {
    text << std::fixed << std::setprecision(1) << "depth scale off by " << (summary.scale_ratio - 1.0) * 100
         << "% (depth.scale should be multiplied by " << std::setprecision(4) << 1.0 / summary.scale_ratio << ")";
    summary.findings.push_back(text.str());
    text.str("");
  }
  if (summary.offset_views == 0) {
    summary.findings.push_back("depth-to-color offset not observable: hold the board away from walls");
  } else if (std::abs(summary.offset.x) > 1 || std::abs(summary.offset.y) > 1) {
    text << "depth is offset by (" << summary.offset.x << ", " << summary.offset.y
         << ") px from the color image (check the alignment / depth.T_color_depth)";
    summary.findings.push_back(text.str());
    text.str("");
  }
  if (std::abs(summary.bias_m) > 3.0 * std::max(summary.noise_m, 1e-4)) {
    text << std::fixed << std::setprecision(1) << "depth bias " << summary.bias_m * 1000.0 << " mm against the board plane";
    summary.findings.push_back(text.str());
  }
  return summary;
}

}  // namespace anchora
