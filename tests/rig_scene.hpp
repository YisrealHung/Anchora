// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
// A camera rig walking about in a room, for the tests: ideal tracks, depths and IMU samples.
#pragma once

#include "anchora/evaluation/trajectory.hpp"
#include "anchora/geometry/rotation.hpp"
#include "anchora/odometry/monocular_odometry.hpp"

#include <Eigen/Geometry>

#include <cmath>
#include <functional>
#include <random>
#include <utility>
#include <vector>

namespace anchora::scene {

inline constexpr double kRigFocal = 500.0;

inline Pose yawed(double deg, const Eigen::Vector3d& ref_from_cam_t) {
  const Eigen::Matrix3d R = Eigen::AngleAxisd(deg * M_PI / 180.0, Eigen::Vector3d::UnitY()).toRotationMatrix();
  return {R.transpose(), -(R.transpose() * ref_from_cam_t)};
}

// Front, back, left and right, a few centimeters apart; every camera with its own focal length.
inline RigGeometry fourCameras() {
  RigGeometry rig;
  const double yaw[] = {0.0, 180.0, -90.0, 90.0};
  const Eigen::Vector3d at[] = {{0, 0, 0}, {0.02, 0.01, -0.2}, {-0.1, 0, -0.1}, {0.1, 0, -0.1}};
  const double focal[] = {kRigFocal, 450.0, 520.0, 480.0};
  for (int c = 0; c < 4; ++c) rig.cameras.push_back({yawed(yaw[c], at[c]), focal[c], 0.0012, 0.0016});
  return rig;
}

inline RigGeometry firstOf(RigGeometry rig, size_t n) {
  rig.cameras.resize(n);
  return rig;
}

// Points on the walls, floor and furniture around a camera that stays within 1 m of the middle.
inline std::vector<Eigen::Vector3d> room(uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> azimuth(-M_PI, M_PI), range(2.0, 3.6), y(-1.2, 1.2);
  std::vector<Eigen::Vector3d> points;
  for (int i = 0; i < 2400; ++i) {
    const double a = azimuth(rng), r = range(rng);
    points.emplace_back(r * std::sin(a), y(rng), r * std::cos(a));
  }
  return points;
}

inline StampedPose walkAt(double s) {
  StampedPose p;
  p.timestamp_ns = 1'000'000'000LL + std::llround(s * 1e9);
  p.p = Eigen::Vector3d(0.8 * std::sin(0.5 * s), 0.05 * std::sin(1.3 * s), 0.5 * std::sin(0.35 * s));
  p.R = Eigen::AngleAxisd(0.6 * std::sin(0.4 * s), Eigen::Vector3d::UnitY()).toRotationMatrix();
  return p;
}

inline StampedPose walk(int i) { return walkAt(i / 30.0); }

// An IMU somewhere on the camera, with biases and noise, at 200 Hz.
struct SyntheticImu {
  ImuCalibration calibration;
  ImuBias bias{{0.01, -0.02, 0.015}, {0.08, -0.05, 0.1}};
  Eigen::Vector3d gravity{0.5, 9.6, -1.9};  // the camera of the first pose is not level
  Pose cam_from_imu{Eigen::AngleAxisd(1.2, Eigen::Vector3d(1, 2, 3).normalized()).toRotationMatrix(), {0.03, -0.02, 0.05}};
  std::function<StampedPose(double)> path;

  explicit SyntheticImu(std::function<StampedPose(double)> camera_path) : path(std::move(camera_path)) {
    gravity *= 9.81 / gravity.norm();
    calibration.noise = ImuNoise{200.0, 0.0002, 0.00002, 0.002, 0.0003};
    Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
    T.topLeftCorner<3, 3>() = cam_from_imu.R;
    T.topRightCorner<3, 1>() = cam_from_imu.t;
    calibration.T_cam_imu = T;
  }
  Eigen::Vector3d position(double s) const {
    const StampedPose p = path(s);
    return p.p + p.R * cam_from_imu.t;
  }
  Eigen::Vector3d velocity(double s) const { return (position(s + 1e-4) - position(s - 1e-4)) / 2e-4; }
  ImuSample exact(double s) const {
    const double h = 1e-3;
    const Eigen::Matrix3d R = path(s).R * cam_from_imu.R;
    ImuSample m;
    m.timestamp_ns = path(s).timestamp_ns;
    m.gyro = logSO3((path(s - h).R * cam_from_imu.R).transpose() * (path(s + h).R * cam_from_imu.R)) / (2 * h);
    m.acc = R.transpose() * ((position(s + h) - 2 * position(s) + position(s - h)) / (h * h) - gravity);
    return m;
  }
  ImuSample at(double s, std::mt19937& rng) const {
    std::normal_distribution<double> n(0.0, 1.0);
    const double root = std::sqrt(200.0);
    ImuSample m = exact(s);
    m.gyro += bias.gyro + 0.0002 * root * Eigen::Vector3d(n(rng), n(rng), n(rng));
    m.acc += bias.acc + 0.002 * root * Eigen::Vector3d(n(rng), n(rng), n(rng));
    return m;
  }
};

inline Pose camFromWorld(const StampedPose& p) { return {p.R.transpose(), -(p.R.transpose() * p.p)}; }

inline StampedPose worldFromCam(int64_t t, const Pose& cam_from_world) {
  StampedPose p;
  p.timestamp_ns = t;
  p.R = cam_from_world.R.transpose();
  p.p = -p.R * cam_from_world.t;
  return p;
}

struct RigRun {
  TrajectorySegment estimate, truth;
  std::vector<Pose> poses;
  int lost = 0, last_segment = 0, inertial = 0, wheels = 0;
};

// An ideal front end for every camera of `rig`; `blank(camera, frame)`: that camera sees a white wall.
// `imu`: the odometry also gets the samples of an IMU on that path, `wheels`: what wheels measure at a time.
// `late`: how many seconds after their time the wheels' poses arrive, by frame.
// `stuck`: so many points of a white wall seem to be tracked, but only stay where they are in the image.
inline RigRun run(const RigGeometry& rig, bool set_rig, int frames, const std::function<bool(int, int)>& blank,
           const SyntheticImu* imu = nullptr, const OdometryConfig& base = {},
           const std::function<StampedPose(double)>& wheels = nullptr, int stuck = 0,
           const std::function<double(int)>& late = nullptr) {
  const std::vector<Eigen::Vector3d> points = room(5);
  std::mt19937 rng(9);
  OdometryConfig config = base;
  config.synchronous_ba = true;
  MonocularOdometry odometry(config, InitializerConfig{}, rig.cameras[0].focal_px);
  DepthCalibration depth;
  depth.noise_a = 0.0012;
  depth.noise_b = 0.0016;
  odometry.enableDepth(depth);
  if (set_rig) odometry.setRig(rig);
  if (imu) odometry.setImu(imu->calibration);
  if (wheels) odometry.useWheels();
  double imu_s = -0.01, wheels_s = -0.01;
  // A point that comes back into view, or back after the wall, is a new track.
  std::vector<std::vector<int64_t>> track(rig.cameras.size(), std::vector<int64_t>(points.size(), -1));
  int64_t next_id = 0;
  constexpr int64_t kStuckIds = 1'000'000;
  RigRun out;
  for (int i = 0; i < frames; ++i) {
    TrackedFrame f;
    f.timestamp_ns = walk(i).timestamp_ns;
    for (size_t c = 0; c < rig.cameras.size(); ++c) {
      const Pose cam = rig.camFromWorld(static_cast<int>(c), camFromWorld(walk(i)));
      std::normal_distribution<double> noise(0.0, 0.3 / rig.cameras[c].focal_px);
      for (size_t k = 0; k < points.size(); ++k) {
        const Eigen::Vector3d X = cam.apply(points[k]);
        const double nx = X.x() / X.z() + noise(rng), ny = X.y() / X.z() + noise(rng);
        if (blank(static_cast<int>(c), i) || X.z() < 0.5 || std::abs(nx) > 0.6 || std::abs(ny) > 0.45) {
          track[c][k] = -1;
          continue;
        }
        if (track[c][k] < 0) track[c][k] = next_id++;
        TrackedFeature t;
        t.id = rigTrackId(static_cast<int>(c), track[c][k]);
        t.normalized = {static_cast<float>(nx), static_cast<float>(ny)};
        t.has_normalized = true;
        std::normal_distribution<double> depth_noise(0.0, 0.0012 + 0.0016 * X.z() * X.z());
        t.depth_m = static_cast<float>(X.z() + depth_noise(rng));
        f.features.push_back(t);
      }
      for (int k = 0; k < stuck && blank(static_cast<int>(c), i); ++k) {
        TrackedFeature t;
        t.id = rigTrackId(static_cast<int>(c), kStuckIds + k);
        t.normalized = {static_cast<float>(-0.5 + 0.13 * (k % 8) + noise(rng)), static_cast<float>(-0.35 + 0.07 * (k / 8) + noise(rng))};
        t.has_normalized = true;
        t.depth_m = 2.0f;
        f.features.push_back(t);
      }
    }
    for (; imu && imu_s < i / 30.0 + 0.02; imu_s += 0.005) odometry.addImu(imu->at(imu_s, rng));
    for (; wheels && wheels_s < i / 30.0 + 0.01 - (late ? late(i) : 0.0); wheels_s += 0.02) {
      const StampedPose p = wheels(wheels_s);
      odometry.addWheels(p.timestamp_ns, camFromWorld(p));
    }
    const OdometryResult r = odometry.process(f);
    out.wheels += r.wheels_only ? 1 : 0;
    out.inertial += r.inertial_only ? 1 : 0;
    if (r.event == OdometryEvent::TrackingLost) ++out.lost;
    out.last_segment = r.segment;
    if (!r.has_pose) continue;
    out.poses.push_back(r.cam_from_world);
    out.estimate.push_back(worldFromCam(r.timestamp_ns, r.cam_from_world));
    out.truth.push_back(walk(i));
  }
  return out;
}

inline double rigidAte(const RigRun& r) {
  EvaluationOptions rigid;
  rigid.with_scale = false;
  return evaluateSegment(r.estimate, r.truth, rigid).ate_rmse_m;
}

inline const auto kNoWall = [](int, int) { return false; };
inline const auto kFrontWall = [](int camera, int frame) { return camera == 0 && frame >= 100 && frame < 190; };

}  // namespace anchora::scene
