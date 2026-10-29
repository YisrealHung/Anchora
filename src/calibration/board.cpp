// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/calibration/board.hpp"

#include "anchora/calibration/importers.hpp"
#include "anchora/calibration/rig_io.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect/charuco_detector.hpp>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <fstream>
#include <map>

namespace anchora {

namespace {

cv::aruco::Dictionary dictionaryByName(const std::string& name) {
  static const std::map<std::string, cv::aruco::PredefinedDictionaryType> kDictionaries = {
      {"DICT_4X4_50", cv::aruco::DICT_4X4_50},   {"DICT_4X4_100", cv::aruco::DICT_4X4_100},
      {"DICT_4X4_250", cv::aruco::DICT_4X4_250}, {"DICT_5X5_50", cv::aruco::DICT_5X5_50},
      {"DICT_5X5_100", cv::aruco::DICT_5X5_100}, {"DICT_5X5_250", cv::aruco::DICT_5X5_250},
      {"DICT_6X6_50", cv::aruco::DICT_6X6_50},   {"DICT_6X6_100", cv::aruco::DICT_6X6_100},
      {"DICT_6X6_250", cv::aruco::DICT_6X6_250}, {"DICT_ARUCO_ORIGINAL", cv::aruco::DICT_ARUCO_ORIGINAL},
  };
  const auto it = kDictionaries.find(name);
  if (it == kDictionaries.end()) throw CalibrationError("unknown ArUco dictionary " + name);
  return cv::aruco::getPredefinedDictionary(it->second);
}

void validateConfig(const BoardConfig& c) {
  if (c.squares_x < 3 || c.squares_y < 3) throw CalibrationError("board needs at least 3x3 squares");
  if (c.square_size <= 0) throw CalibrationError("board square_size must be > 0");
  if (c.type == BoardConfig::Type::Charuco && (c.marker_size <= 0 || c.marker_size >= c.square_size)) {
    throw CalibrationError("ChArUco marker_size must be > 0 and smaller than square_size");
  }
}

cv::Mat toGray(const cv::Mat& image) {
  if (image.channels() == 1) return image;
  cv::Mat gray;
  cv::cvtColor(image, gray, image.channels() == 4 ? cv::COLOR_BGRA2GRAY : cv::COLOR_BGR2GRAY);
  return gray;
}

// Corners on a single board row or column give no constraint on the other axis.
bool spansTwoAxes(const std::vector<cv::Point3f>& object, double square) {
  if (object.empty()) return false;
  const auto [min_x, max_x] = std::minmax_element(object.begin(), object.end(),
                                                  [](const auto& a, const auto& b) { return a.x < b.x; });
  const auto [min_y, max_y] = std::minmax_element(object.begin(), object.end(),
                                                  [](const auto& a, const auto& b) { return a.y < b.y; });
  return max_x->x - min_x->x > 0.5 * square && max_y->y - min_y->y > 0.5 * square;
}

}  // namespace

struct BoardDetector::Charuco {
  explicit Charuco(const BoardConfig& c)
      : board(cv::Size(c.squares_x, c.squares_y), static_cast<float>(c.square_size),
              static_cast<float>(c.marker_size), dictionaryByName(c.dictionary)),
        detector(board) {}
  cv::aruco::CharucoBoard board;
  cv::aruco::CharucoDetector detector;
};

BoardConfig loadBoardConfig(const std::string& path) {
  try {
    const YAML::Node root = YAML::Load(readTextFile(path));
    BoardConfig config;
    const std::string type = root["type"].as<std::string>();
    if (type == "charuco") {
      config.type = BoardConfig::Type::Charuco;
    } else if (type == "chessboard") {
      config.type = BoardConfig::Type::Chessboard;
    } else {
      throw CalibrationError(path + ": board type must be charuco or chessboard");
    }
    config.squares_x = root["squares"][0].as<int>();
    config.squares_y = root["squares"][1].as<int>();
    config.square_size = root["square_size"].as<double>();
    if (root["marker_size"]) config.marker_size = root["marker_size"].as<double>();
    if (root["dictionary"]) config.dictionary = root["dictionary"].as<std::string>();
    validateConfig(config);
    return config;
  } catch (const YAML::Exception& e) {
    throw CalibrationError(path + ": " + e.what());
  }
}

void saveBoardConfig(const BoardConfig& config, const std::string& path) {
  YAML::Emitter out;
  out << YAML::Comment("Calibration board. Measure square_size on the printed board, in meters.");
  out << YAML::BeginMap;
  out << YAML::Key << "type" << YAML::Value
      << (config.type == BoardConfig::Type::Charuco ? "charuco" : "chessboard");
  out << YAML::Key << "squares" << YAML::Value << YAML::Flow << YAML::BeginSeq << config.squares_x
      << config.squares_y << YAML::EndSeq;
  out << YAML::Key << "square_size" << YAML::Value << config.square_size;
  if (config.type == BoardConfig::Type::Charuco) {
    out << YAML::Key << "marker_size" << YAML::Value << config.marker_size;
    out << YAML::Key << "dictionary" << YAML::Value << config.dictionary;
  }
  out << YAML::EndMap;
  std::ofstream file(path, std::ios::binary);
  if (!file) throw CalibrationError("cannot write " + path);
  file << out.c_str() << "\n";
}

BoardDetector::BoardDetector(const BoardConfig& config) : config_(config) {
  validateConfig(config_);
  if (config_.type == BoardConfig::Type::Charuco) charuco_ = std::make_unique<Charuco>(config_);
}

BoardDetector::~BoardDetector() = default;

int BoardDetector::maxCorners() const { return (config_.squares_x - 1) * (config_.squares_y - 1); }

bool BoardDetector::detect(const cv::Mat& image, BoardObservation* observation) const {
  const cv::Mat gray = toGray(image);
  observation->object.clear();
  observation->image.clear();

  if (config_.type == BoardConfig::Type::Chessboard) {
    const cv::Size pattern(config_.squares_x - 1, config_.squares_y - 1);
    std::vector<cv::Point2f> corners;
    const int flags = cv::CALIB_CB_NORMALIZE_IMAGE | cv::CALIB_CB_EXHAUSTIVE | cv::CALIB_CB_ACCURACY;
    if (!cv::findChessboardCornersSB(gray, pattern, corners, flags)) return false;
    const float s = static_cast<float>(config_.square_size);
    for (int r = 0; r < pattern.height; ++r) {
      for (int c = 0; c < pattern.width; ++c) observation->object.emplace_back(c * s, r * s, 0.0f);
    }
    observation->image = corners;
    return true;
  }

  std::vector<cv::Point2f> corners;
  std::vector<int> ids;
  charuco_->detector.detectBoard(gray, corners, ids);
  if (ids.size() < 6) return false;
  const std::vector<cv::Point3f>& all = charuco_->board.getChessboardCorners();
  for (size_t i = 0; i < ids.size(); ++i) {
    observation->object.push_back(all[static_cast<size_t>(ids[i])]);
    observation->image.push_back(corners[i]);
  }
  return spansTwoAxes(observation->object, config_.square_size);
}

cv::Mat BoardDetector::render(int pixels_per_square, int margin_pixels) const {
  const cv::Size size(config_.squares_x * pixels_per_square + 2 * margin_pixels,
                      config_.squares_y * pixels_per_square + 2 * margin_pixels);
  cv::Mat image;
  if (config_.type == BoardConfig::Type::Charuco) {
    charuco_->board.generateImage(size, image, margin_pixels, 1);
    return image;
  }
  image = cv::Mat(size, CV_8UC1, cv::Scalar(255));
  for (int r = 0; r < config_.squares_y; ++r) {
    for (int c = 0; c < config_.squares_x; ++c) {
      if ((r + c) % 2 != 0) continue;
      cv::rectangle(image,
                    cv::Rect(margin_pixels + c * pixels_per_square, margin_pixels + r * pixels_per_square,
                             pixels_per_square, pixels_per_square),
                    cv::Scalar(0), cv::FILLED);
    }
  }
  return image;
}

}  // namespace anchora
