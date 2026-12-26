// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
// Several synchronized RGB-D cameras (docs/design/17_multi_rgbd.md).
#include "rig_scene.hpp"

#include "anchora/calibration/rig_io.hpp"
#include "anchora/evaluation/trajectory.hpp"
#include "anchora/frontend/rig_tracker.hpp"
#include "anchora/io/rig_source.hpp"
#include "anchora/odometry/monocular_odometry.hpp"
#include "anchora/odometry/rig_pnp.hpp"
#include "anchora/optimization/global_ba.hpp"

#include <Eigen/Geometry>
#include <gtest/gtest.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace anchora {
namespace {

using namespace scene;

TEST(RigPnp, FindsThePoseFromMatchesOfAllCameras) {
  const RigGeometry rig = fourCameras();
  const std::vector<Eigen::Vector3d> points = room(3);
  const Pose truth = camFromWorld(walk(77));
  std::mt19937 rng(1);
  std::uniform_real_distribution<double> anywhere(-0.5, 0.5), share(0.0, 1.0);
  for (const std::vector<int>& cameras : {std::vector<int>{0, 1, 2, 3}, {1}, {2, 3}}) {
    std::vector<RigMatch> matches;
    size_t good = 0;
    for (const auto& X : points) {
      for (int c : cameras) {
        const Eigen::Vector3d p = rig.camFromWorld(c, truth).apply(X);
        if (p.z() < 0.5 || std::abs(p.x() / p.z()) > 0.6) continue;
        const bool wrong = share(rng) < 0.4;
        matches.push_back({X, wrong ? Eigen::Vector2d(anywhere(rng), anywhere(rng)) : Eigen::Vector2d(p.head<2>() / p.z()), c});
        good += wrong ? 0 : 1;
      }
    }
    const RigPnpResult r = solveRigPnp(matches, rig, 2.0, 200);
    ASSERT_TRUE(r.found);
    EXPECT_GE(r.inliers.size(), good);
    EXPECT_LT((r.ref_from_world.centerInA() - truth.centerInA()).norm(), 1e-4);
    EXPECT_LT(rotationAngleDeg(r.ref_from_world.R, truth.R), 1e-2);
  }
}

TEST(RigPnp, DoesNotFindAPoseInNoise) {
  std::mt19937 rng(1);
  std::uniform_real_distribution<double> u(-0.5, 0.5), x(-3.0, 3.0);
  std::vector<RigMatch> matches;
  for (int i = 0; i < 100; ++i) matches.push_back({{x(rng), x(rng), x(rng)}, {u(rng), u(rng)}, i % 2});
  EXPECT_LT(solveRigPnp(matches, firstOf(fourCameras(), 2), 2.0, 200).inliers.size(), 15u);
  EXPECT_FALSE(solveRigPnp({}, firstOf(fourCameras(), 2), 2.0, 200).found);
}

TEST(RigOdometry, OneCameraIsTheSameWithAndWithoutARig) {
  const RigGeometry one = firstOf(fourCameras(), 1);
  OdometryConfig config;
  config.ba.num_threads = 1;  // the sums of several threads differ in the last digit
  const RigRun with = run(one, true, 120, kNoWall, nullptr, config), without = run(one, false, 120, kNoWall, nullptr, config);
  ASSERT_EQ(with.poses.size(), without.poses.size());
  for (size_t i = 0; i < with.poses.size(); ++i) {
    EXPECT_EQ(with.poses[i].R, without.poses[i].R);
    EXPECT_EQ(with.poses[i].t, without.poses[i].t);
  }
}

TEST(RigOdometry, MoreCamerasAreAtLeastAsAccurate) {
  const double one = rigidAte(run(firstOf(fourCameras(), 1), true, 240, kNoWall));
  for (size_t n : {2u, 3u, 4u}) {
    const RigRun r = run(firstOf(fourCameras(), n), true, 240, kNoWall);
    std::printf("[ rig ] %zu cameras: ATE %.4f m (one camera %.4f m)\n", n, rigidAte(r), one);
    EXPECT_EQ(r.lost, 0);
    EXPECT_EQ(r.poses.size(), 240u);
    EXPECT_LT(rigidAte(r), 1.2 * one);
  }
}

// The reason for a second camera: the first sees a white wall for 3 s.
TEST(RigOdometry, TheBackCameraCarriesTheTrackingPastAWhiteWall) {
  const RigRun one = run(firstOf(fourCameras(), 1), true, 260, kFrontWall);
  EXPECT_GE(one.lost, 1);
  EXPECT_LT(one.poses.size(), 200u);
  const RigRun two = run(firstOf(fourCameras(), 2), true, 260, kFrontWall);
  std::printf("[ rig ] front wall: one camera lost %d times, %zu poses; two lost %d, %zu poses, ATE %.4f m\n", one.lost,
              one.poses.size(), two.lost, two.poses.size(), rigidAte(two));
  EXPECT_EQ(two.lost, 0);
  EXPECT_EQ(two.last_segment, 0);
  EXPECT_EQ(two.poses.size(), 260u);
  EXPECT_LT(rigidAte(two), 0.02);
}

TEST(RigOdometry, RefusesAnImpossibleRig) {
  MonocularOdometry mono(OdometryConfig{}, InitializerConfig{}, kRigFocal);
  EXPECT_THROW(mono.setRig(firstOf(fourCameras(), 2)), std::logic_error);
  mono.enableDepth(DepthCalibration{});
  RigGeometry five = fourCameras();
  five.cameras.push_back(five.cameras.back());
  EXPECT_THROW(mono.setRig(five), std::invalid_argument);
}

TEST(RigGlobalBa, UsesTheObservationsOfAllCameras) {
  const RigGeometry rig = fourCameras();
  const std::vector<Eigen::Vector3d> points = room(3);
  std::map<int64_t, Pose> truth, start;
  std::vector<GlobalBaObservation> observations;
  std::mt19937 rng(2);
  std::normal_distribution<double> n(0.0, 1.0);
  for (int64_t k = 0; k < 6; ++k) {
    truth[k] = camFromWorld(walk(static_cast<int>(25 * k)));
    start[k] = truth[k];
    if (k > 0) {
      start[k].t += 0.02 * Eigen::Vector3d(n(rng), n(rng), n(rng));
      start[k].R = Eigen::AngleAxisd(0.01 * n(rng), Eigen::Vector3d::UnitX()).toRotationMatrix() * start[k].R;
    }
    for (int c = 1; c < 4; ++c) {  // none from the reference
      for (size_t i = 0; i < points.size(); i += 4) {
        const Eigen::Vector3d p = rig.camFromWorld(c, truth[k]).apply(points[i]);
        if (p.z() < 0.5 || std::abs(p.x() / p.z()) > 0.6) continue;
        // A track is of one camera: another one has the same point as another point.
        const int64_t id = rigTrackId(c, static_cast<int64_t>(i));
        observations.push_back({k, id, p.head<2>() / p.z(), p.z(), c});
      }
    }
  }
  GlobalBaConfig config;
  config.focal_px = kRigFocal;
  config.rig = rig;
  const GlobalBaResult r =
      globalBundleAdjustment(start, pointsFromDepth(start, observations, rig), observations, config);
  ASSERT_TRUE(r.stats.success) << r.stats.termination;
  for (const auto& [k, pose] : truth) {
    EXPECT_LT((r.poses.at(k).centerInA() - pose.centerInA()).norm(), 1e-3) << "keyframe " << k;
    EXPECT_LT(rotationAngleDeg(r.poses.at(k).R, pose.R), 0.05) << "keyframe " << k;
  }
}

constexpr const char* kRigYaml = R"(version: 1
rig_name: two
cameras:
  front: {resolution: [320, 240], K: [260, 260, 160, 120], D: [0, 0, 0, 0, 0], T_rig_cam: [1,0,0,0, 0,1,0,0, 0,0,1,0.1, 0,0,0,1]}
  back:
    resolution: [320, 240]
    K: [250, 250, 160, 120]
    D: [0, 0, 0, 0, 0]
    T_rig_cam: [-1,0,0,0, 0,1,0,0, 0,0,-1,-0.1, 0,0,0,1]
    depth: {scale: 0.0002, range: [0.4, 6.0], noise: {a: 0.002, b: 0.003}}
  spare: {resolution: [320, 240], K: [250, 250, 160, 120], D: [0, 0, 0, 0, 0]}
rgbd_cameras: [front, back]
depth: {registered_to: front, scale: 0.001, range: [0.3, 5.0], noise: {a: 0.001, b: 0.002}}
)";

TEST(RigCalibration, ReadsTheCamerasAndWritesThemBack) {
  const Rig rig = parseRig(emitRig(parseRig(kRigYaml)));
  EXPECT_EQ(rig.rgbd_cameras, (std::vector<std::string>{"front", "back"}));
  ResolveOptions options;
  options.mode = Mode::Rgbd;
  const std::vector<RigCameraSetup> cameras = resolveRig(rig, {}, options);
  ASSERT_EQ(cameras.size(), 2u);
  EXPECT_EQ(cameras[0].cam_from_ref.R, Eigen::Matrix3d::Identity());
  EXPECT_EQ(cameras[0].cam_from_ref.t, Eigen::Vector3d::Zero());
  // The front camera is 0.2 m in front of the back one, which looks the other way.
  EXPECT_LT((cameras[1].cam_from_ref.t - Eigen::Vector3d(0, 0, -0.2)).norm(), 1e-12);
  EXPECT_LT((cameras[1].cam_from_ref.R - Eigen::Vector3d(-1, 1, -1).asDiagonal().toDenseMatrix()).norm(), 1e-12);
  EXPECT_EQ(cameras[1].calibration.depth->scale, 0.0002);
  const RigGeometry geometry = rigGeometry(cameras);
  EXPECT_EQ(geometry.cameras[1].focal_px, 250.0);
  EXPECT_EQ(geometry.cameras[1].depth_noise_b, 0.003);
  // The other one as the reference: the opposite pose.
  const std::vector<RigCameraSetup> swapped = resolveRig(rig, {"back", "front"}, options);
  EXPECT_LT((swapped[1].cam_from_ref.t - Eigen::Vector3d(0, 0, -0.2)).norm(), 1e-12);
  EXPECT_EQ(resolveRig(rig, {"back"}, options).size(), 1u);
}

TEST(RigCalibration, SaysWhatIsMissing) {
  ResolveOptions options;
  options.mode = Mode::Rgbd;
  EXPECT_THROW(resolveRig(parseRig(kRigYaml), {"front", "spare"}, options), CalibrationError);  // no pose
  EXPECT_THROW(resolveRig(parseRig(kRigYaml), {"front", "front"}, options), CalibrationError);
  EXPECT_THROW(resolveRig(parseRig(kRigYaml), {"front", "top"}, options), CalibrationError);
  std::string unknown = kRigYaml;
  unknown.replace(unknown.find("[front, back]"), 13, "[front, side]");
  EXPECT_THROW(parseRig(unknown), CalibrationError);
}

// A textured image that moves by a pixel per frame.
cv::Mat texture(int seed, int shift) {
  cv::Mat noise(300, 420, CV_8U), out;
  cv::RNG rng(seed);
  rng.fill(noise, cv::RNG::UNIFORM, 0, 255);
  cv::GaussianBlur(noise, noise, {0, 0}, 2.5);
  cv::normalize(noise, noise, 0, 255, cv::NORM_MINMAX);
  noise(cv::Rect(20 + shift, 20, 320, 240)).copyTo(out);
  return out;
}

TEST(RigTracker, MergesTheFeaturesOfAllCameras) {
  ResolveOptions options;
  options.mode = Mode::Rgbd;
  RigTracker tracker(FrontendConfig{}, resolveRig(parseRig(kRigYaml), {}, options));
  std::vector<ImageFrame> images(2);
  TrackedFrame f;
  int tracked_back = 0;
  for (int i = 0; i < 4; ++i) {
    for (int c = 0; c < 2; ++c) {
      images[static_cast<size_t>(c)].timestamp_ns = i * 33'000'000LL;
      images[static_cast<size_t>(c)].image = texture(c + 1, i);
      images[static_cast<size_t>(c)].depth = cv::Mat(240, 320, CV_16U, cv::Scalar(c == 0 ? 2000 : 7500));
    }
    if (i == 3) images[1] = ImageFrame{};  // a dropped image
    f = tracker.track(images);
    int count[2] = {0, 0};
    tracked_back = 0;
    for (const auto& t : f.features) {
      const int c = cameraOfTrack(t.id);
      ++count[c];
      if (t.depth_m > 0.0f) {
        EXPECT_NEAR(t.depth_m, c == 0 ? 2.0 : 1.5, 1e-6);  // the back camera has its own scale
      }
      if (c == 1 && t.age > i) ++tracked_back;
    }
    EXPECT_GT(count[0], 50);
    if (i < 3) {
      EXPECT_GT(count[1], 50);
      EXPECT_GT(tracked_back, 30);
    } else {
      EXPECT_EQ(count[1], 0);
    }
  }
}

TEST(RigSource, PairsTheImagesByTime) {
  const auto root = std::filesystem::temp_directory_path() / "anchora_rig_source";
  std::filesystem::remove_all(root);
  const auto write = [&](const std::string& camera, const std::vector<std::string>& stamps, int value) {
    std::filesystem::create_directories(root / camera);
    std::ofstream rgb(root / camera / "rgb.txt"), depth(root / camera / "depth.txt");
    for (size_t i = 0; i < stamps.size(); ++i) {
      const std::string n = std::to_string(i);
      cv::imwrite((root / camera / ("c" + n + ".png")).string(), cv::Mat(8, 8, CV_8U, cv::Scalar(value + static_cast<int>(i))));
      cv::imwrite((root / camera / ("d" + n + ".png")).string(), cv::Mat(8, 8, CV_16U, cv::Scalar(1000)));
      rgb << stamps[i] << " c" << n << ".png\n";
      depth << stamps[i] << " d" << n << ".png\n";
    }
  };
  write("a", {"1.000", "1.100", "1.200"}, 10);
  write("b", {"0.900", "1.001", "1.199"}, 50);  // starts earlier and lacks the second
  RigSource source(root.string(), {"a", "b"});
  std::vector<ImageFrame> images;
  const int expected[] = {51, -1, 52};
  for (int i = 0; i < 3; ++i) {
    ASSERT_TRUE(source.next(&images));
    EXPECT_EQ(images[0].image.at<uchar>(0, 0), 10 + i);
    if (expected[i] < 0) {
      EXPECT_TRUE(images[1].image.empty());
    } else {
      ASSERT_FALSE(images[1].image.empty());
      EXPECT_EQ(images[1].image.at<uchar>(0, 0), expected[i]);
      EXPECT_FALSE(images[1].depth.empty());
    }
  }
  EXPECT_FALSE(source.next(&images));
  std::filesystem::remove_all(root);
}

}  // namespace
}  // namespace anchora
