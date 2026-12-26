// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
// RGB-D with an IMU (docs/design/18_rgbd_imu.md).
#include "rig_scene.hpp"

#include "anchora/calibration/rig_io.hpp"
#include "anchora/frontend/rig_tracker.hpp"
#include "anchora/io/imu_file.hpp"

#include <gtest/gtest.h>

#include <cstdio>
#include <filesystem>
#include <fstream>

namespace anchora {
namespace {

using namespace scene;

const ImuNoise kNoise{200.0, 0.0002, 0.00002, 0.002, 0.0003};

ImuBuffer record(const SyntheticImu& imu, double from, double to) {
  ImuBuffer buffer;
  for (double s = from; s < to; s += 0.005) buffer.add(imu.exact(s));
  return buffer;
}

int64_t at(double s) { return walkAt(s).timestamp_ns; }

TEST(Preintegration, GivesTheMotionOfThePath) {
  const SyntheticImu imu(walkAt);
  const ImuBuffer buffer = record(imu, 0.9, 3.2);
  const double from = 1.0013, to = 2.5031, dt = to - from;  // between samples
  Preintegration m;
  ASSERT_TRUE(buffer.integrate(at(from), at(to), ImuBias{}, kNoise, &m));
  EXPECT_NEAR(m.dt, dt, 1e-9);
  const Eigen::Matrix3d Ri = walkAt(from).R * imu.cam_from_imu.R, Rj = walkAt(to).R * imu.cam_from_imu.R;
  const Eigen::Vector3d vi = imu.velocity(from);
  EXPECT_LT(rotationAngleDeg(Ri * m.dR, Rj), 1e-3);
  EXPECT_LT((vi + imu.gravity * dt + Ri * m.dv - imu.velocity(to)).norm(), 1e-3);
  EXPECT_LT((imu.position(from) + vi * dt + 0.5 * imu.gravity * dt * dt + Ri * m.dp - imu.position(to)).norm(), 1e-3);
}

TEST(Preintegration, KnowsWhatABiasChanges) {
  const SyntheticImu imu(walkAt);
  const ImuBuffer buffer = record(imu, 0.9, 2.2);
  Preintegration m;
  ASSERT_TRUE(buffer.integrate(at(1.0), at(2.0), ImuBias{}, kNoise, &m));
  for (int k = 0; k < 6; ++k) {
    ImuBias bias;
    const double h = 1e-4;
    const Eigen::Vector3d change = h * Eigen::Vector3d::Unit(k % 3);
    (k < 3 ? bias.gyro : bias.acc) = change;
    Preintegration n;
    ASSERT_TRUE(buffer.integrate(at(1.0), at(2.0), bias, kNoise, &n));
    const Eigen::Vector3d dv = k < 3 ? Eigen::Vector3d(m.dv_dbg * change) : Eigen::Vector3d(m.dv_dba * change);
    const Eigen::Vector3d dp = k < 3 ? Eigen::Vector3d(m.dp_dbg * change) : Eigen::Vector3d(m.dp_dba * change);
    const Eigen::Vector3d dr = k < 3 ? Eigen::Vector3d(m.dR_dbg * change) : Eigen::Vector3d::Zero();
    EXPECT_LT((n.dv - m.dv - dv).norm(), 0.02 * h * 10) << k;
    EXPECT_LT((n.dp - m.dp - dp).norm(), 0.02 * h * 5) << k;
    EXPECT_LT((logSO3(m.dR.transpose() * n.dR) - dr).norm(), 0.02 * h) << k;
  }
}

TEST(Preintegration, RefusesTimesWithoutSamples) {
  const SyntheticImu imu(walkAt);
  ImuBuffer buffer = record(imu, 1.0, 1.5);
  Preintegration m;
  EXPECT_FALSE(buffer.integrate(at(0.9), at(1.2), ImuBias{}, kNoise, &m));
  EXPECT_FALSE(buffer.integrate(at(1.2), at(1.6), ImuBias{}, kNoise, &m));
  for (double s = 1.7; s < 2.0; s += 0.005) buffer.add(imu.exact(s));  // after a gap
  EXPECT_FALSE(buffer.integrate(at(1.4), at(1.8), ImuBias{}, kNoise, &m));
  EXPECT_TRUE(buffer.integrate(at(1.75), at(1.8), ImuBias{}, kNoise, &m));
  buffer.dropBefore(at(1.8));
  EXPECT_FALSE(buffer.integrate(at(1.75), at(1.8), ImuBias{}, kNoise, &m));
  EXPECT_TRUE(buffer.integrate(at(1.801), at(1.9), ImuBias{}, kNoise, &m));
  EXPECT_FALSE(ImuBuffer{}.integrate(0, 1, ImuBias{}, kNoise, &m));
}

TEST(InertialState, PredictsTheCameraFromItsLastPoses) {
  const SyntheticImu imu(walkAt);
  std::mt19937 rng(4);
  std::normal_distribution<double> n(0.0, 1.0);
  InertialState state(imu.calibration);
  double sample_s = -0.01, worst_1s = 0.0, worst_deg = 0.0;
  std::vector<TimedPose> poses;
  int fits = 0;
  for (int i = 0; i < 60; ++i) {
    const double s = 0.2 * i;
    for (; sample_s < s + 1.02; sample_s += 0.005) state.add(imu.at(sample_s, rng));
    Pose cam = camFromWorld(walkAt(s));
    cam.t += 0.004 * Eigen::Vector3d(n(rng), n(rng), n(rng));
    cam.R = expSO3(0.0015 * Eigen::Vector3d(n(rng), n(rng), n(rng))) * cam.R;
    poses.push_back({at(s), cam});
    if (poses.size() > 12) poses.erase(poses.begin());
    if (!state.fit(poses)) continue;
    ++fits;
    if (i < 15) continue;
    Pose ahead;
    ASSERT_TRUE(state.predict(poses.back(), at(s + 1.0), &ahead));
    const Pose truth = camFromWorld(walkAt(s + 1.0));
    worst_1s = std::max(worst_1s, (ahead.centerInA() - truth.centerInA()).norm());
    worst_deg = std::max(worst_deg, rotationAngleDeg(ahead.R, truth.R));
  }
  std::printf("[ imu ] %d fits, 1 s ahead: worst %.3f m, %.2f deg; gyro bias off by %.4f rad/s, fit error %.2f\n", fits,
              worst_1s, worst_deg, (state.bias().gyro - imu.bias.gyro).norm(), state.fitError());
  EXPECT_GE(fits, 54);
  EXPECT_LT(worst_1s, 0.08);
  EXPECT_LT(worst_deg, 0.6);
  EXPECT_LT((state.bias().gyro - imu.bias.gyro).norm(), 0.003);
  EXPECT_LT(rotationAngleDeg(Eigen::Matrix3d::Identity(),
                             Eigen::Quaterniond::FromTwoVectors(state.gravityWorld(), imu.gravity).toRotationMatrix()),
            1.0);
}

// Before a white wall the poses go wrong slowly: by the time tracking is lost, the last ones no longer fit the IMU.
TEST(InertialState, KeepsTheLastGoodFitWhenLaterPosesContradictTheImu) {
  const SyntheticImu imu(walkAt);
  std::mt19937 rng(4);
  InertialState state(imu.calibration);
  for (double sample_s = -0.01; sample_s < 4.5; sample_s += 0.005) state.add(imu.at(sample_s, rng));
  std::vector<TimedPose> poses;
  for (int i = 0; i < 12; ++i) poses.push_back({at(0.2 * i), camFromWorld(walkAt(0.2 * i))});
  ASSERT_TRUE(state.fit(poses));
  const TimedPose good = poses.back();
  poses.erase(poses.begin(), poses.begin() + 3);
  for (int i = 12; i < 15; ++i) {
    Pose wrong = camFromWorld(walkAt(0.2 * i));
    wrong.t.x() += i % 2 == 0 ? 0.3 : -0.3;
    poses.push_back({at(0.2 * i), wrong});
  }
  EXPECT_FALSE(state.fit(poses));
  Pose ahead;
  ASSERT_TRUE(state.predict(good, at(3.0), &ahead));
  EXPECT_LT((ahead.centerInA() - camFromWorld(walkAt(3.0)).centerInA()).norm(), 0.08);
}

TEST(InertialState, DoesNotTrustPosesThatContradictTheImu) {
  SyntheticImu imu(walkAt);
  std::mt19937 rng(4);
  Eigen::Matrix4d wrong = *imu.calibration.T_cam_imu;
  wrong.topLeftCorner<3, 3>() = wrong.topLeftCorner<3, 3>().transpose().eval();
  imu.calibration.T_cam_imu = wrong;
  InertialState state(imu.calibration);
  std::vector<TimedPose> poses;
  double sample_s = -0.01;
  for (int i = 0; i < 12; ++i) {
    for (; sample_s < 0.2 * i + 0.02; sample_s += 0.005) state.add(imu.at(sample_s, rng));
    poses.push_back({at(0.2 * i), camFromWorld(walkAt(0.2 * i))});
  }
  EXPECT_FALSE(state.fit(poses));
  Pose pose;
  EXPECT_FALSE(state.predict(poses.back(), poses.back().timestamp_ns, &pose));
}

// 2.5 s without anything to see, for every camera.
const auto kDark = [](int, int frame) { return frame >= 130 && frame < 205; };

TEST(ImuOdometry, CarriesTheTrackingThroughTheDark) {
  const SyntheticImu imu(walkAt);
  for (size_t cameras : {1u, 4u}) {
    const RigGeometry rig = firstOf(fourCameras(), cameras);
    const RigRun without = run(rig, true, 270, kDark);
    EXPECT_GE(without.lost, 1);
    const RigRun with = run(rig, true, 270, kDark, &imu);
    std::printf("[ imu ] %zu cameras, 2.5 s dark: without lost %d, %zu poses; with lost %d, %zu poses, %d from the IMU, "
                "ATE %.4f m\n",
                cameras, without.lost, without.poses.size(), with.lost, with.poses.size(), with.inertial, rigidAte(with));
    EXPECT_EQ(with.lost, 0);
    EXPECT_EQ(with.last_segment, 0);
    EXPECT_EQ(with.poses.size(), 270u);
    EXPECT_NEAR(with.inertial, 75, 2);
    EXPECT_LT(rigidAte(with), 0.10);
  }
}

TEST(ImuOdometry, GivesUpAfterTheConfiguredTime) {
  const SyntheticImu imu(walkAt);
  OdometryConfig config;
  config.imu_bridge_s = 1.0;
  const RigRun r = run(firstOf(fourCameras(), 1), true, 270, kDark, &imu, config);
  EXPECT_EQ(r.lost, 1);
  EXPECT_NEAR(r.inertial, 30, 2);
  config.imu_bridge_s = 0.0;
  const RigRun off = run(firstOf(fourCameras(), 1), true, 270, kDark, &imu, config);
  EXPECT_EQ(off.inertial, 0);
  EXPECT_EQ(off.lost, 1);
}

TEST(ImuOdometry, ChangesNothingWhileTheImagesAreGood) {
  const SyntheticImu imu(walkAt);
  const RigRun with = run(firstOf(fourCameras(), 1), true, 120, kNoWall, &imu);
  EXPECT_EQ(with.inertial, 0);
  EXPECT_LT(rigidAte(with), 0.01);
}

TEST(ImuFile, ReadsSamplesAndRejectsBadLines) {
  const auto path = (std::filesystem::temp_directory_path() / "anchora_imu.txt").string();
  const auto write = [&](const std::string& text) { std::ofstream(path) << text; };
  write("# comment\n1.000 1 2 3 4 5 6\n\n1.005 1 2 3 4 5 9.8\r\n");
  const auto samples = loadImuFile(path);
  ASSERT_EQ(samples.size(), 2u);
  EXPECT_EQ(samples[1].timestamp_ns, 1'005'000'000);
  EXPECT_EQ(samples[1].acc, Eigen::Vector3d(4, 5, 9.8));
  EXPECT_EQ(samples[0].gyro, Eigen::Vector3d(1, 2, 3));
  write("1.000 1 2 3 4 5\n");
  EXPECT_THROW(loadImuFile(path), std::runtime_error);
  write("1.000 1 2 3 4 5 6\n1.000 1 2 3 4 5 6\n");
  EXPECT_THROW(loadImuFile(path), std::runtime_error);
  write("# nothing\n");
  EXPECT_THROW(loadImuFile(path), std::runtime_error);
  std::filesystem::remove(path);
}

TEST(RigCalibration, TheImuFollowsTheReferenceCamera) {
  const Rig rig = parseRig(R"(version: 1
cameras:
  front: {resolution: [320, 240], K: [260, 260, 160, 120], D: [0, 0, 0, 0, 0], T_rig_cam: [1,0,0,0, 0,1,0,0, 0,0,1,0.1, 0,0,0,1]}
  back: {resolution: [320, 240], K: [260, 260, 160, 120], D: [0, 0, 0, 0, 0], T_rig_cam: [-1,0,0,0, 0,1,0,0, 0,0,-1,-0.1, 0,0,0,1]}
rgbd_cameras: [front, back]
depth: {scale: 0.001}
imu: {rate_hz: 200, gyro_noise: 0.0002, gyro_walk: 0.00002, acc_noise: 0.002, acc_walk: 0.0003, T_cam_imu: [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]}
)");
  ResolveOptions options;
  options.mode = Mode::RgbdImu;
  const auto front = resolveRig(rig, {}, options), back = resolveRig(rig, {"back", "front"}, options);
  EXPECT_EQ(*front[0].calibration.imu->T_cam_imu, Eigen::Matrix4d::Identity());
  // The IMU sits in the front camera, 0.2 m behind the back one, which looks the other way.
  Eigen::Matrix4d expected = Eigen::Vector4d(-1, 1, -1, 1).asDiagonal().toDenseMatrix();
  expected(2, 3) = -0.2;
  EXPECT_LT((*back[0].calibration.imu->T_cam_imu - expected).norm(), 1e-12);
}

}  // namespace
}  // namespace anchora
