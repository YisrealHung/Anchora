// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/calibration/importers.hpp"
#include "anchora/calibration/rig_io.hpp"

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>

namespace anchora {
namespace {

// Same layout as the ost.yaml written by ROS camera_calibration.
constexpr const char* kRosOst = R"(image_width: 640
image_height: 480
camera_name: webcam
camera_matrix:
  rows: 3
  cols: 3
  data: [615.2, 0, 320.5, 0, 616.1, 240.3, 0, 0, 1]
distortion_model: plumb_bob
distortion_coefficients:
  rows: 1
  cols: 5
  data: [0.12, -0.25, 0.001, -0.002, 0.0]
rectification_matrix:
  rows: 3
  cols: 3
  data: [1, 0, 0, 0, 1, 0, 0, 0, 1]
projection_matrix:
  rows: 3
  cols: 4
  data: [600.1, 0, 321.0, 0, 0, 602.3, 239.0, 0, 0, 0, 1, 0]
)";

constexpr const char* kKalibrCamchain = R"(cam0:
  camera_model: pinhole
  intrinsics: [458.654, 457.296, 367.215, 248.375]
  distortion_model: radtan
  distortion_coeffs: [-0.28340811, 0.07395907, 0.00019359, 1.76187114e-05]
  resolution: [752, 480]
  T_cam_imu:
  - [0.0148655429818, -0.999880929698, 0.00414029679422, -0.0216401454975]
  - [0.999557249008, 0.0149672133247, 0.025715529948, -0.064676986768]
  - [-0.0257744366974, 0.00375618835797, 0.999660727178, 0.00981073058949]
  - [0.0, 0.0, 0.0, 1.0]
  timeshift_cam_imu: 0.0012
)";

constexpr const char* kKalibrImu = R"(accelerometer_noise_density: 2.0e-3
accelerometer_random_walk: 3.0e-3
gyroscope_noise_density: 1.7e-4
gyroscope_random_walk: 1.9e-5
update_rate: 200.0
)";

std::string writeTemp(const std::string& name, const std::string& text) {
  const auto path = std::filesystem::temp_directory_path() / name;
  std::ofstream(path, std::ios::binary) << text;
  return path.string();
}

TEST(ImportRos, ReadsOstYaml) {
  const Rig rig = importRos(kRosOst);
  ASSERT_EQ(rig.cameras.count("color"), 1u);
  const CameraCalibration& c = rig.cameras.at("color");
  EXPECT_EQ(rig.name, "webcam");
  EXPECT_EQ(c.model, "pinhole_radtan");
  EXPECT_EQ(c.width, 640);
  EXPECT_EQ(c.height, 480);
  EXPECT_DOUBLE_EQ(c.K[0], 615.2);
  EXPECT_DOUBLE_EQ(c.K[1], 616.1);
  EXPECT_DOUBLE_EQ(c.K[2], 320.5);
  EXPECT_DOUBLE_EQ(c.K[3], 240.3);
  ASSERT_EQ(c.D.size(), 5u);
  EXPECT_DOUBLE_EQ(c.D[1], -0.25);
  ASSERT_TRUE(c.P.has_value());
  EXPECT_DOUBLE_EQ((*c.P)(1, 1), 602.3);
  EXPECT_EQ(c.source, "ros_camera_calibration");
}

TEST(ImportRos, MapsDistortionModels) {
  std::string fisheye = kRosOst;
  fisheye.replace(fisheye.find("plumb_bob"), 9, "equidistant");
  fisheye.replace(fisheye.find("cols: 5"), 7, "cols: 4");
  fisheye.replace(fisheye.find("[0.12, -0.25, 0.001, -0.002, 0.0]"), 33, "[0.01, -0.002, 0.001, 0.0]");
  EXPECT_EQ(importRos(fisheye).cameras.at("color").model, "kannala_brandt4");

  std::string unknown = kRosOst;
  unknown.replace(unknown.find("plumb_bob"), 9, "magic");
  EXPECT_THROW(importRos(unknown), CalibrationError);
}

TEST(ImportRos, ExportRoundTrip) {
  const Rig original = importRos(kRosOst);
  const Rig again = importRos(exportRos(original.cameras.at("color"), "webcam"));
  const auto& a = original.cameras.at("color");
  const auto& b = again.cameras.at("color");
  EXPECT_EQ(a.model, b.model);
  EXPECT_TRUE(a.K.isApprox(b.K));
  EXPECT_EQ(a.D, b.D);
  EXPECT_TRUE(a.P->isApprox(*b.P));
}

TEST(ImportKalibr, ReadsCameraAndExtrinsics) {
  const Rig rig = importKalibr(kKalibrCamchain);
  const CameraCalibration& c = rig.cameras.at("color");
  EXPECT_EQ(c.model, "pinhole_radtan");
  EXPECT_EQ(c.width, 752);
  ASSERT_EQ(c.D.size(), 5u);
  EXPECT_DOUBLE_EQ(c.D[4], 0.0);
  ASSERT_TRUE(rig.imu.has_value());
  ASSERT_TRUE(rig.imu->T_cam_imu.has_value());
  EXPECT_FALSE(rig.imu->noise.has_value());
  EXPECT_DOUBLE_EQ((*rig.imu->T_cam_imu)(0, 3), -0.0216401454975);
  EXPECT_DOUBLE_EQ(rig.imu->time_offset_s, 0.0012);
}

TEST(Rig, MergeKeepsImuNoiseWhenAddingExtrinsics) {
  Rig rig = importKalibrImu(kKalibrImu);
  rig.merge(importKalibr(kKalibrCamchain));
  ASSERT_TRUE(rig.imu.has_value());
  EXPECT_TRUE(rig.imu->noise.has_value());
  EXPECT_TRUE(rig.imu->T_cam_imu.has_value());
  EXPECT_DOUBLE_EQ(rig.imu->noise->rate_hz, 200.0);
  EXPECT_EQ(rig.cameras.size(), 1u);
}

TEST(Rig, MergeReplacesOnlyGivenSections) {
  Rig rig = importRos(kRosOst);
  rig.depth = DepthCalibration{};
  Rig update;
  update.imu = ImuCalibration{};
  update.imu->noise = ImuNoise{};
  rig.merge(update);
  EXPECT_EQ(rig.cameras.size(), 1u);
  EXPECT_TRUE(rig.depth.has_value());
  EXPECT_TRUE(rig.imu.has_value());
}

TEST(RigIo, EmitParseRoundTrip) {
  Rig rig = importRos(kRosOst);
  rig.merge(importKalibrImu(kKalibrImu));
  rig.merge(importKalibr(kKalibrCamchain, "aux"));
  rig.cameras.at("color").readout_s = 0.0215;
  DepthCalibration depth;
  depth.scale = 0.0002;
  depth.min_range = 0.2;
  depth.max_range = 8.0;
  depth.noise_a = 0.0015;
  depth.noise_b = 0.0019;
  rig.depth = depth;

  const Rig parsed = parseRig(emitRig(rig));
  EXPECT_EQ(parsed.name, rig.name);
  ASSERT_EQ(parsed.cameras.size(), 2u);
  const auto& a = rig.cameras.at("color");
  const auto& b = parsed.cameras.at("color");
  EXPECT_EQ(a.model, b.model);
  EXPECT_EQ(a.width, b.width);
  EXPECT_TRUE(a.K.isApprox(b.K));
  EXPECT_EQ(a.D, b.D);
  EXPECT_TRUE(a.P->isApprox(*b.P));
  EXPECT_TRUE(a.R->isApprox(*b.R));
  EXPECT_DOUBLE_EQ(b.readout_s, 0.0215);
  EXPECT_DOUBLE_EQ(parsed.cameras.at("aux").readout_s, 0.0);
  ASSERT_TRUE(parsed.depth.has_value());
  EXPECT_DOUBLE_EQ(parsed.depth->scale, 0.0002);
  EXPECT_DOUBLE_EQ(parsed.depth->max_range, 8.0);
  ASSERT_TRUE(parsed.imu && parsed.imu->noise && parsed.imu->T_cam_imu);
  EXPECT_DOUBLE_EQ(parsed.imu->noise->gyro_noise, 1.7e-4);
  EXPECT_TRUE(parsed.imu->T_cam_imu->isApprox(*rig.imu->T_cam_imu));
}

TEST(RigIo, RejectsBrokenFiles) {
  EXPECT_THROW(parseRig("cameras: [1, 2"), CalibrationError);
  EXPECT_THROW(parseRig("version: 1\n"), CalibrationError);
  EXPECT_THROW(parseRig("cameras:\n  color:\n    model: pinhole_radtan\n    resolution: [640, 480]\n"
                        "    K: [600, 600, 320]\n    D: [0, 0, 0, 0, 0]\n"),
               CalibrationError);
  EXPECT_THROW(parseRig("cameras:\n  color:\n    model: pinhole_radtan\n    resolution: [640, 480]\n"
                        "    K: [600, 600, 320, 240]\n    D: [0, 0]\n"),
               CalibrationError);
}

TEST(DetectFormat, ByContent) {
  EXPECT_EQ(detectCalibrationFormat(writeTemp("anchora_ost.yaml", kRosOst)), CalibrationFormat::Ros);
  EXPECT_EQ(detectCalibrationFormat(writeTemp("anchora_camchain.yaml", kKalibrCamchain)), CalibrationFormat::Kalibr);
  EXPECT_EQ(detectCalibrationFormat(writeTemp("anchora_imu.yaml", kKalibrImu)), CalibrationFormat::KalibrImu);
  EXPECT_EQ(detectCalibrationFormat(writeTemp("anchora_rig.yaml", emitRig(importRos(kRosOst)))),
            CalibrationFormat::Native);
  EXPECT_EQ(detectCalibrationFormat(writeTemp("anchora_cv.yaml", "%YAML:1.0\n---\nimage_width: 640\n")),
            CalibrationFormat::OpenCv);
  EXPECT_EQ(detectCalibrationFormat(writeTemp("anchora_other.yaml", "hello: world\n")), CalibrationFormat::Unknown);
}

}  // namespace
}  // namespace anchora
