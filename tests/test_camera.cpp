// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/calibration/sanity.hpp"
#include "anchora/camera/camera_model.hpp"
#include "anchora/camera/kannala_brandt.hpp"
#include "anchora/camera/pinhole_distortion.hpp"

#include <gtest/gtest.h>

#include <cmath>

namespace anchora {
namespace {

const Eigen::Vector4d kK(600.0, 605.0, 322.0, 238.0);

void expectRoundTrip(const CameraModel& camera, double tolerance_px) {
  int failures = -1;
  const double error = maxRoundTripError(camera, 24, &failures);
  EXPECT_EQ(failures, 0);
  EXPECT_LT(error, tolerance_px);
}

TEST(PinholeDistortion, MatchesPinholeFormulaWithoutDistortion) {
  const PinholeDistortion camera(640, 480, kK, std::vector<double>(5, 0.0));
  Eigen::Vector2d pixel;
  ASSERT_TRUE(camera.project({0.2, -0.1, 2.0}, &pixel));
  EXPECT_NEAR(pixel.x(), 600.0 * 0.1 + 322.0, 1e-12);
  EXPECT_NEAR(pixel.y(), 605.0 * -0.05 + 238.0, 1e-12);
}

TEST(PinholeDistortion, RejectsPointsBehindCamera) {
  const PinholeDistortion camera(640, 480, kK, std::vector<double>(5, 0.0));
  Eigen::Vector2d pixel;
  EXPECT_FALSE(camera.project({0.0, 0.0, -1.0}, &pixel));
}

TEST(PinholeDistortion, RadtanRoundTrip) {
  const PinholeDistortion camera(640, 480, kK, {-0.28, 0.07, 0.0008, -0.0004, 0.0});
  EXPECT_EQ(camera.type(), "pinhole_radtan");
  expectRoundTrip(camera, 1e-6);
}

TEST(PinholeDistortion, RationalRoundTrip) {
  const PinholeDistortion camera(640, 480, kK, {0.5, -0.1, 0.001, 0.0005, 0.01, 0.8, 0.02, 0.003});
  EXPECT_EQ(camera.type(), "pinhole_rational");
  EXPECT_EQ(camera.distortion().size(), 8u);
  expectRoundTrip(camera, 1e-6);
}

TEST(PinholeDistortion, BearingIsUnitAndPointsAtPixel) {
  const PinholeDistortion camera(640, 480, kK, {-0.28, 0.07, 0.0008, -0.0004, 0.0});
  const Eigen::Vector3d point(0.3, 0.2, 1.5);
  Eigen::Vector2d pixel;
  ASSERT_TRUE(camera.project(point, &pixel));
  Eigen::Vector3d bearing;
  ASSERT_TRUE(camera.unproject(pixel, &bearing));
  EXPECT_NEAR(bearing.norm(), 1.0, 1e-12);
  EXPECT_LT((bearing - point.normalized()).norm(), 1e-9);
}

TEST(KannalaBrandt4, RoundTrip) {
  const KannalaBrandt4 camera(640, 480, Eigen::Vector4d(280, 280, 320, 240), {0.01, -0.005, 0.002, -0.0005});
  expectRoundTrip(camera, 1e-6);
}

TEST(KannalaBrandt4, HandlesRaysBeyondNinetyDegrees) {
  const KannalaBrandt4 camera(1280, 1280, Eigen::Vector4d(300, 300, 640, 640), {0.0, 0.0, 0.0, 0.0});
  const Eigen::Vector3d point = Eigen::Vector3d(1.0, 0.2, -0.1).normalized();
  Eigen::Vector2d pixel;
  ASSERT_TRUE(camera.project(point, &pixel));
  Eigen::Vector3d bearing;
  ASSERT_TRUE(camera.unproject(pixel, &bearing));
  EXPECT_LT((bearing - point).norm(), 1e-9);
}

TEST(KannalaBrandt4, OpticalAxisMapsToPrincipalPoint) {
  const KannalaBrandt4 camera(640, 480, Eigen::Vector4d(280, 280, 320, 240), {0.01, -0.005, 0.002, -0.0005});
  Eigen::Vector2d pixel;
  ASSERT_TRUE(camera.project({0, 0, 1}, &pixel));
  EXPECT_NEAR(pixel.x(), 320.0, 1e-12);
  EXPECT_NEAR(pixel.y(), 240.0, 1e-12);
}

TEST(CameraModel, ScaledKeepsTheSameRays) {
  const PinholeDistortion camera(640, 480, kK, {-0.28, 0.07, 0.0008, -0.0004, 0.0});
  const auto half = camera.scaled(320, 240);
  EXPECT_EQ(half->width(), 320);
  EXPECT_NEAR(half->fx(), 300.0, 1e-12);
  EXPECT_NEAR(half->cx(), (322.0 + 0.5) * 0.5 - 0.5, 1e-12);

  // A ray hits the same relative image position at both resolutions.
  const Eigen::Vector3d point(0.3, -0.2, 1.5);
  Eigen::Vector2d full_pixel, half_pixel;
  ASSERT_TRUE(camera.project(point, &full_pixel));
  ASSERT_TRUE(half->project(point, &half_pixel));
  EXPECT_NEAR((half_pixel.x() + 0.5) * 2.0 - 0.5, full_pixel.x(), 1e-9);
  EXPECT_NEAR((half_pixel.y() + 0.5) * 2.0 - 0.5, full_pixel.y(), 1e-9);
}

TEST(CameraModel, FactoryValidatesInput) {
  EXPECT_THROW(makeCameraModel("pinhole_radtan", 640, 480, kK, {0.1, 0.2}), std::invalid_argument);
  EXPECT_THROW(makeCameraModel("double_sphere", 640, 480, kK, {}), std::invalid_argument);
  EXPECT_THROW(makeCameraModel("pinhole_radtan", 0, 480, kK, std::vector<double>(5, 0.0)), std::invalid_argument);
  EXPECT_EQ(makeCameraModel("kannala_brandt4", 640, 480, kK, {0, 0, 0, 0})->type(), "kannala_brandt4");
}

TEST(CameraModel, UnprojectNormalized) {
  const PinholeDistortion camera(640, 480, kK, {-0.28, 0.07, 0.0008, -0.0004, 0.0});
  Eigen::Vector2d pixel;
  ASSERT_TRUE(camera.project({0.4, 0.1, 2.0}, &pixel));
  Eigen::Vector2d xy;
  ASSERT_TRUE(camera.unprojectNormalized(pixel, &xy));
  EXPECT_NEAR(xy.x(), 0.2, 1e-9);
  EXPECT_NEAR(xy.y(), 0.05, 1e-9);
}

}  // namespace
}  // namespace anchora
