// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
// Helpers shared by the command line tools: argument parsing, image listing, live
// capture gating and on-screen drawing.
#pragma once

#include "anchora/calibration/board.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace anchora::app {

// "--name value", "--flag" and "-o value" (alias of --out); other tokens are positional.
class Args {
 public:
  Args(int argc, char** argv, int first) {
    for (int i = first; i < argc; ++i) {
      std::string token = argv[i];
      if (token == "-o") token = "--out";
      if (token.rfind("--", 0) != 0) {
        positional_.push_back(token);
        continue;
      }
      const std::string name = token.substr(2);
      if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0 && std::string(argv[i + 1]) != "-o") {
        options_[name] = argv[++i];
      } else {
        options_[name] = "true";
      }
    }
  }

  bool has(const std::string& name) const { return options_.count(name) > 0; }
  std::string get(const std::string& name, const std::string& fallback = "") const {
    const auto it = options_.find(name);
    return it == options_.end() ? fallback : it->second;
  }
  std::string require(const std::string& name) const {
    if (!has(name)) throw std::runtime_error("missing option --" + name);
    return get(name);
  }
  int getInt(const std::string& name, int fallback) const { return has(name) ? std::stoi(get(name)) : fallback; }
  double getDouble(const std::string& name, double fallback) const {
    return has(name) ? std::stod(get(name)) : fallback;
  }
  const std::vector<std::string>& positional() const { return positional_; }

  // Throws on options the command does not know, so typos do not pass silently.
  void allowOnly(const std::set<std::string>& known) const {
    for (const auto& entry : options_) {
      if (!known.count(entry.first)) throw std::runtime_error("unknown option --" + entry.first);
    }
  }

 private:
  std::map<std::string, std::string> options_;
  std::vector<std::string> positional_;
};

inline std::vector<std::string> listImages(const std::string& dir) {
  if (!std::filesystem::is_directory(dir)) throw std::runtime_error(dir + " is not a directory");
  std::vector<std::string> files;
  for (const auto& entry : std::filesystem::directory_iterator(dir)) {
    std::string ext = entry.path().extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".bmp") files.push_back(entry.path().string());
  }
  std::sort(files.begin(), files.end());
  if (files.empty()) throw std::runtime_error("no images in " + dir);
  return files;
}

// Decides when a live board detection is worth keeping: the board must be held still
// (no motion blur) and must have moved since the previous capture (new information).
class CaptureGate {
 public:
  explicit CaptureGate(cv::Size image_size) : image_size_(image_size) {}

  bool shouldCapture(const BoardObservation& observation, double now_s) {
    const cv::Rect2f box = cv::boundingRect(observation.image);
    const cv::Point2f center(box.x + box.width / 2, box.y + box.height / 2);
    const bool still = has_previous_ && cv::norm(center - previous_center_) < 1.5;
    previous_center_ = center;
    has_previous_ = true;
    if (!still || now_s - last_capture_s_ < 0.7) return false;
    if (captured_) {
      const double moved = cv::norm(center - last_center_) / image_size_.width;
      const double area_change = std::abs(box.area() - last_area_) / std::max(last_area_, 1.0);
      if (moved < 0.08 && area_change < 0.2) return false;
    }
    remember(center, box.area(), now_s);
    return true;
  }

  void markCaptured(const BoardObservation& observation, double now_s) {
    const cv::Rect2f box = cv::boundingRect(observation.image);
    remember({box.x + box.width / 2, box.y + box.height / 2}, box.area(), now_s);
  }

 private:
  void remember(const cv::Point2f& center, double area, double now_s) {
    last_center_ = center;
    last_area_ = area;
    last_capture_s_ = now_s;
    captured_ = true;
  }

  cv::Size image_size_;
  bool has_previous_ = false;
  cv::Point2f previous_center_;
  bool captured_ = false;
  cv::Point2f last_center_;
  double last_area_ = 0.0;
  double last_capture_s_ = -1e9;
};

inline void drawObservation(cv::Mat& canvas, const BoardObservation& observation, const cv::Scalar& color) {
  for (const auto& p : observation.image) cv::circle(canvas, p, 3, color, cv::FILLED, cv::LINE_AA);
}

// Outlines the grid cells already covered by captured corners.
inline void drawCoverage(cv::Mat& canvas, const cv::Mat& cells) {
  const double w = static_cast<double>(canvas.cols) / cells.cols;
  const double h = static_cast<double>(canvas.rows) / cells.rows;
  for (int y = 0; y < cells.rows; ++y) {
    for (int x = 0; x < cells.cols; ++x) {
      const cv::Rect cell(static_cast<int>(x * w), static_cast<int>(y * h), static_cast<int>(w), static_cast<int>(h));
      const bool covered = cells.at<uchar>(y, x) > 0;
      cv::rectangle(canvas, cell, covered ? cv::Scalar(0, 160, 0) : cv::Scalar(0, 0, 160), 1);
    }
  }
}

inline void drawText(cv::Mat& canvas, const std::string& text, int line, const cv::Scalar& color = {255, 255, 255}) {
  const cv::Point origin(10, 24 + 22 * line);
  cv::putText(canvas, text, origin, cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0, 0, 0), 3, cv::LINE_AA);
  cv::putText(canvas, text, origin, cv::FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv::LINE_AA);
}

inline cv::Mat toBgr(const cv::Mat& image) {
  if (image.channels() == 3) return image.clone();
  cv::Mat bgr;
  cv::cvtColor(image, bgr, image.channels() == 4 ? cv::COLOR_BGRA2BGR : cv::COLOR_GRAY2BGR);
  return bgr;
}

}  // namespace anchora::app
