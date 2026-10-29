// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <opencv2/core.hpp>

#include <memory>
#include <string>
#include <vector>

namespace anchora {

struct BoardConfig {
  enum class Type { Chessboard, Charuco };
  Type type = Type::Charuco;
  // Number of squares along x and y (a chessboard has (squares_x-1) x (squares_y-1) inner corners).
  int squares_x = 7;
  int squares_y = 5;
  double square_size = 0.04;  // meters, measured on the printed board
  double marker_size = 0.03;  // meters, ChArUco only
  std::string dictionary = "DICT_5X5_100";
};

BoardConfig loadBoardConfig(const std::string& path);
void saveBoardConfig(const BoardConfig& config, const std::string& path);

// Board corners found in one image: 3D points on the board plane (z = 0) and their pixels.
struct BoardObservation {
  std::vector<cv::Point3f> object;
  std::vector<cv::Point2f> image;
};

class BoardDetector {
 public:
  explicit BoardDetector(const BoardConfig& config);
  ~BoardDetector();
  BoardDetector(const BoardDetector&) = delete;
  BoardDetector& operator=(const BoardDetector&) = delete;

  // Accepts gray or BGR images. False when too few corners are found.
  bool detect(const cv::Mat& image, BoardObservation* observation) const;
  // Printable board image with a white margin, `pixels_per_square` pixels per square.
  cv::Mat render(int pixels_per_square, int margin_pixels) const;
  int maxCorners() const;
  const BoardConfig& config() const { return config_; }

 private:
  struct Charuco;
  BoardConfig config_;
  std::unique_ptr<Charuco> charuco_;
};

}  // namespace anchora
