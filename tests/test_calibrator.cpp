// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/calibration/board.hpp"
#include "anchora/calibration/calibrator.hpp"
#include "anchora/calibration/validator.hpp"
#include "anchora/camera/kannala_brandt.hpp"
#include "anchora/camera/pinhole_distortion.hpp"

#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include <cmath>

namespace anchora {
namespace {

// Board views rendered analytically with a known camera: varied tilt, distance and
// position, keeping only views where every corner lands inside the image.
std::vector<BoardObservation> syntheticViews(const CameraModel& camera, int corners_x, int corners_y, float square) {
  std::vector<cv::Point3f> board;
  for (int r = 0; r < corners_y; ++r) {
    for (int c = 0; c < corners_x; ++c) board.emplace_back(c * square, r * square, 0.0f);
  }
  const Eigen::Vector3d center((corners_x - 1) * square / 2.0, (corners_y - 1) * square / 2.0, 0.0);

  std::vector<BoardObservation> views;
  for (int i = 0; i < 40 && views.size() < 20; ++i) {
    const Eigen::Matrix3d R = (Eigen::AngleAxisd(0.45 * std::sin(1.0 * i), Eigen::Vector3d::UnitX()) *
                               Eigen::AngleAxisd(0.45 * std::cos(1.3 * i), Eigen::Vector3d::UnitY()) *
                               Eigen::AngleAxisd(0.3 * std::sin(0.7 * i), Eigen::Vector3d::UnitZ()))
                                  .toRotationMatrix();
    const Eigen::Vector3d offset(0.08 * std::sin(2.1 * i), 0.06 * std::cos(1.7 * i), 0.38 + 0.12 * std::sin(0.5 * i));
    BoardObservation view;
    bool inside = true;
    for (const auto& X : board) {
      const Eigen::Vector3d p = R * (Eigen::Vector3d(X.x, X.y, X.z) - center) + offset;
      Eigen::Vector2d pixel;
      if (!camera.project(p, &pixel) || !camera.inImage(pixel, 2.0)) {
        inside = false;
        break;
      }
      view.object.push_back(X);
      view.image.emplace_back(static_cast<float>(pixel.x()), static_cast<float>(pixel.y()));
    }
    if (inside) views.push_back(view);
  }
  return views;
}

TEST(Calibrator, RecoversPinholeIntrinsics) {
  const PinholeDistortion truth(640, 480, Eigen::Vector4d(600, 605, 322, 238), {-0.2, 0.05, 0.001, -0.0005, 0.0});
  const auto views = syntheticViews(truth, 9, 6, 0.025f);
  ASSERT_GE(views.size(), 12u);

  const CalibrationResult result = calibrateFromViews(views, {640, 480}, "pinhole_radtan");
  EXPECT_EQ(result.camera.model, "pinhole_radtan");
  EXPECT_NEAR(result.camera.K[0], 600.0, 0.5);
  EXPECT_NEAR(result.camera.K[1], 605.0, 0.5);
  EXPECT_NEAR(result.camera.K[2], 322.0, 0.5);
  EXPECT_NEAR(result.camera.K[3], 238.0, 0.5);
  EXPECT_NEAR(result.camera.D[0], -0.2, 0.01);
  // Image points are stored as float, so the floor is float rounding, not zero.
  EXPECT_LT(result.rms_px, 0.01);
  EXPECT_EQ(result.per_view_rms_px.size(), views.size());
}

TEST(Calibrator, RecoversFisheyeIntrinsics) {
  const KannalaBrandt4 truth(640, 480, Eigen::Vector4d(300, 300, 318, 241), {0.02, -0.01, 0.003, -0.001});
  const auto views = syntheticViews(truth, 9, 6, 0.04f);
  ASSERT_GE(views.size(), 12u);

  const CalibrationResult result = calibrateFromViews(views, {640, 480}, "kannala_brandt4");
  EXPECT_NEAR(result.camera.K[0], 300.0, 1.0);
  EXPECT_NEAR(result.camera.K[2], 318.0, 1.0);
  EXPECT_LT(result.rms_px, 0.05);
}

TEST(Calibrator, RejectsTooFewViews) {
  EXPECT_ANY_THROW(calibrateFromViews({}, {640, 480}, "pinhole_radtan"));
}

TEST(Validator, PassesWithTheTrueCameraAndFailsWithAWrongOne) {
  const PinholeDistortion truth(640, 480, Eigen::Vector4d(600, 605, 322, 238), {-0.2, 0.05, 0.001, -0.0005, 0.0});
  const auto views = syntheticViews(truth, 9, 6, 0.025f);
  ASSERT_FALSE(views.empty());

  std::vector<ViewValidation> good;
  for (const auto& view : views) good.push_back(validateView(truth, view));
  const ValidationSummary pass = summarizeValidation(good, boardCoverage(views, {640, 480}, 8, 6));
  EXPECT_LT(pass.median_rms_px, 0.01);
  EXPECT_NE(pass.verdict, Verdict::Fail);

  // Wrong distortion sign: the classic symptom of a calibration from another camera.
  const PinholeDistortion wrong(640, 480, Eigen::Vector4d(600, 605, 322, 238), {0.2, 0.05, 0.001, -0.0005, 0.0});
  std::vector<ViewValidation> bad;
  for (const auto& view : views) bad.push_back(validateView(wrong, view));
  EXPECT_EQ(summarizeValidation(bad, 1.0).verdict, Verdict::Fail);
}

TEST(Coverage, CountsTouchedCells) {
  BoardObservation view;
  view.image = {{10, 10}, {630, 470}};
  cv::Mat cells;
  EXPECT_DOUBLE_EQ(boardCoverage({view}, {640, 480}, 4, 4, &cells), 2.0 / 16.0);
  EXPECT_EQ(cells.at<uchar>(0, 0), 1);
  EXPECT_EQ(cells.at<uchar>(3, 3), 1);
}

TEST(BoardDetector, FindsRenderedCharucoBoard) {
  BoardConfig config;  // default 7x5 ChArUco
  const BoardDetector detector(config);
  const cv::Mat image = detector.render(80, 40);
  BoardObservation observation;
  ASSERT_TRUE(detector.detect(image, &observation));
  EXPECT_EQ(static_cast<int>(observation.image.size()), detector.maxCorners());
  EXPECT_EQ(observation.object.size(), observation.image.size());
}

TEST(BoardDetector, FindsRenderedChessboard) {
  BoardConfig config;
  config.type = BoardConfig::Type::Chessboard;
  config.squares_x = 9;
  config.squares_y = 6;
  const BoardDetector detector(config);
  const cv::Mat image = detector.render(60, 60);
  BoardObservation observation;
  ASSERT_TRUE(detector.detect(image, &observation));
  EXPECT_EQ(static_cast<int>(observation.image.size()), 8 * 5);
}

}  // namespace
}  // namespace anchora
