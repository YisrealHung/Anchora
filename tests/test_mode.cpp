// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/calibration/mode.hpp"
#include "anchora/calibration/rig_io.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <sstream>

namespace anchora {
namespace {

Rig webcamRig() {
  Rig rig;
  rig.name = "test";
  CameraCalibration c;
  c.model = "pinhole_radtan";
  c.width = 640;
  c.height = 480;
  c.K = Eigen::Vector4d(600, 600, 319.5, 239.5);
  c.D = {-0.1, 0.01, 0, 0, 0};
  Eigen::Matrix<double, 3, 4> P = Eigen::Matrix<double, 3, 4>::Zero();
  P(0, 0) = 580;
  P(1, 1) = 581;
  P(0, 2) = 318;
  P(1, 2) = 241;
  P(2, 2) = 1;
  c.P = P;
  rig.cameras["color"] = c;
  return rig;
}

bool contains(const std::vector<std::string>& lines, const std::string& text) {
  return std::any_of(lines.begin(), lines.end(), [&](const std::string& l) { return l.find(text) != std::string::npos; });
}

std::string errorOf(const Rig& rig, const ResolveOptions& options) {
  try {
    resolveCalibration(rig, options);
  } catch (const CalibrationError& e) {
    return e.what();
  }
  return "";
}

TEST(Mode, ParseAndPrint) {
  for (const char* name : {"mono", "rgbd", "mono_imu", "rgbd_imu"}) EXPECT_EQ(toString(parseMode(name)), name);
  EXPECT_THROW(parseMode("stereo_lidar"), CalibrationError);
  EXPECT_EQ(parseImageType("rectified"), ImageType::Rectified);
  EXPECT_THROW(parseImageType("fisheye"), CalibrationError);
}

TEST(Mode, MonoUsesKAndDAndIgnoresTheRest) {
  Rig rig = webcamRig();
  rig.depth = DepthCalibration{};
  rig.imu = ImuCalibration{};
  ResolveOptions options;
  const ResolvedCalibration r = resolveCalibration(rig, options);
  ASSERT_TRUE(r.camera);
  EXPECT_DOUBLE_EQ(r.camera->fx(), 600.0);
  EXPECT_EQ(r.camera->distortion()[0], -0.1);
  EXPECT_FALSE(r.depth.has_value());
  EXPECT_FALSE(r.imu.has_value());
  EXPECT_TRUE(contains(r.report.used, "cameras.color.K"));
  EXPECT_TRUE(contains(r.report.ignored, "cameras.color.P"));
  EXPECT_TRUE(contains(r.report.ignored, "depth"));
  EXPECT_TRUE(contains(r.report.ignored, "imu"));
}

TEST(Mode, RectifiedUsesPWithZeroDistortion) {
  ResolveOptions options;
  options.image_type = ImageType::Rectified;
  const ResolvedCalibration r = resolveCalibration(webcamRig(), options);
  EXPECT_DOUBLE_EQ(r.camera->fx(), 580.0);
  EXPECT_DOUBLE_EQ(r.camera->fy(), 581.0);
  EXPECT_DOUBLE_EQ(r.camera->cx(), 318.0);
  for (double d : r.camera->distortion()) EXPECT_EQ(d, 0.0);
  EXPECT_TRUE(contains(r.report.used, "cameras.color.P"));
  EXPECT_TRUE(contains(r.report.ignored, "cameras.color.K"));
}

TEST(Mode, RectifiedWithoutPFails) {
  Rig rig = webcamRig();
  rig.cameras["color"].P.reset();
  ResolveOptions options;
  options.image_type = ImageType::Rectified;
  EXPECT_NE(errorOf(rig, options).find("cameras.color.P"), std::string::npos);
}

TEST(Mode, ListsEveryMissingField) {
  ResolveOptions options;
  options.mode = Mode::RgbdImu;
  const std::string message = errorOf(webcamRig(), options);
  EXPECT_NE(message.find("depth"), std::string::npos);
  EXPECT_NE(message.find("imu noise"), std::string::npos);
  EXPECT_NE(message.find("imu.T_cam_imu"), std::string::npos);

  options.mode = Mode::Mono;
  EXPECT_NE(errorOf(Rig{}, options).find("cameras.color"), std::string::npos);
}

TEST(Mode, RgbdPassesDepthThrough) {
  Rig rig = webcamRig();
  DepthCalibration depth;
  depth.scale = 0.001;
  rig.depth = depth;
  ResolveOptions options;
  options.mode = Mode::Rgbd;
  const ResolvedCalibration r = resolveCalibration(rig, options);
  ASSERT_TRUE(r.depth.has_value());
  EXPECT_DOUBLE_EQ(r.depth->scale, 0.001);

  // Depth in a separate camera needs that camera and the extrinsics...
  rig.depth->registered_to = "ir";
  EXPECT_NE(errorOf(rig, options).find("depth.T_color_depth"), std::string::npos);

  // ...and with both, Anchora aligns the depth itself.
  CameraCalibration ir = rig.cameras.at("color");
  ir.width = 320;
  ir.height = 240;
  ir.K = Eigen::Vector4d(290, 290, 159.5, 119.5);
  rig.cameras["ir"] = ir;
  rig.depth->T_color_depth = Eigen::Matrix4d::Identity();
  const ResolvedCalibration aligned = resolveCalibration(rig, options);
  ASSERT_TRUE(aligned.depth_camera);
  EXPECT_EQ(aligned.depth_camera->width(), 320);
  EXPECT_TRUE(contains(aligned.report.used, "depth aligned by Anchora"));
  EXPECT_FALSE(contains(aligned.report.ignored, "cameras.ir"));
}

TEST(Mode, ResolutionMismatchNeedsAllowRescale) {
  ResolveOptions options;
  options.runtime_width = 320;
  options.runtime_height = 240;
  EXPECT_NE(errorOf(webcamRig(), options).find("calibrated at 640x480"), std::string::npos);

  options.allow_rescale = true;
  const ResolvedCalibration r = resolveCalibration(webcamRig(), options);
  EXPECT_EQ(r.camera->width(), 320);
  EXPECT_DOUBLE_EQ(r.camera->fx(), 300.0);
  EXPECT_FALSE(r.report.notes.empty());

  options.runtime_width = 640;
  options.runtime_height = 360;
  EXPECT_NE(errorOf(webcamRig(), options).find("aspect ratio"), std::string::npos);
}

TEST(Mode, UsageReportMentionsModeAndChecks) {
  ResolveOptions options;
  const Rig rig = webcamRig();
  const ResolvedCalibration r = resolveCalibration(rig, options);
  std::ostringstream out;
  printUsageReport(out, rig, options, r);
  EXPECT_NE(out.str().find("mode: mono"), std::string::npos);
  EXPECT_NE(out.str().find("round trip"), std::string::npos);
}

}  // namespace
}  // namespace anchora
