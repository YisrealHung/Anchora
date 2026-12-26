// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/odometry/place_loop.hpp"

#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include <deque>
#include <random>
#include <vector>

namespace anchora {
namespace {

constexpr double kFocal = 500.0;
constexpr int64_t kPlace = 40;  // the keyframes around it saw the place the camera comes back to

// Old landmarks of 30 stretches of the way, 6 m apart, and four keyframes that see the one of keyframe
// 40 again. The map has the camera `drift` away from where it is.
struct Scene {
  std::vector<Descriptor> descriptors;
  std::vector<LoopLandmark> landmarks;
  std::deque<LoopView> recent;
  LoopView current;
  Pose true_cam_from_old;

  // `confirmed`: false if only the current keyframe sees the place, the ones before saw something else.
  Scene(const Eigen::Vector3d& drift, bool confirmed) {
    std::mt19937 rng(7);
    std::uniform_int_distribution<int> byte(0, 255), bit(0, 255), step(-9, 9);
    std::uniform_real_distribution<double> xy(-1.5, 1.5), z(4.0, 6.0);
    std::normal_distribution<double> pixel(0.0, 0.8 / kFocal), map(0.0, 0.01);
    const auto random = [&]() {
      Descriptor d;
      for (uint8_t& b : d) b = static_cast<uint8_t>(byte(rng));
      return d;
    };
    constexpr int kStretches = 30, kEach = 120;
    descriptors.reserve(kStretches * kEach);
    std::vector<Eigen::Vector3d> truth;
    for (int s = 0; s < kStretches; ++s) {
      for (int i = 0; i < kEach; ++i) {
        const Eigen::Vector3d X(6.0 * s + xy(rng), xy(rng), z(rng));
        truth.push_back(X);
        descriptors.push_back(random());
        landmarks.push_back({static_cast<int64_t>(landmarks.size()), X + Eigen::Vector3d(map(rng), map(rng), map(rng)),
                             nullptr, 20 * s + step(rng) + 10});
      }
    }
    for (size_t i = 0; i < landmarks.size(); ++i) landmarks[i].descriptor = &descriptors[i];
    const int stretch = static_cast<int>(kPlace) / 20;
    for (int v = 0; v < 4; ++v) {
      Pose camera;  // in the frame of the old landmarks
      camera.R = Eigen::AngleAxisd(0.02 * v, Eigen::Vector3d::UnitY()).toRotationMatrix();
      camera.t = -camera.R * Eigen::Vector3d(6.0 * stretch - 0.3 + 0.2 * v, 0.05 * v, 0.0);
      LoopView view;
      view.keyframe = 600 + v;
      view.cam_from_world = {camera.R, camera.t - camera.R * drift};
      const bool sees = confirmed || v == 3;
      for (int i = 0; i < kEach; ++i) {
        const size_t l = static_cast<size_t>(stretch * kEach + i);
        const Eigen::Vector3d X = camera.apply(truth[l]);
        // One in three is found again, with some bits changed; the others are new.
        Descriptor d = sees && i % 3 == 0 ? descriptors[l] : random();
        if (sees && i % 3 == 0) {
          for (int b = 0; b < 20; ++b) {
            const int at = bit(rng);
            d[static_cast<size_t>(at / 8)] ^= static_cast<uint8_t>(1 << (at % 8));
          }
        }
        view.descriptors.push_back(d);
        view.normalized.push_back(X.head<2>() / X.z() + Eigen::Vector2d(pixel(rng), pixel(rng)));
        view.depth.push_back(X.z());
        view.keypoint.push_back(static_cast<size_t>(i));
      }
      if (v < 3) {
        recent.push_back(view);
      } else {
        current = view;
        true_cam_from_old = camera;
      }
    }
  }
};

PlaceLoopConfig testConfig() {
  PlaceLoopConfig config;
  config.focal_px = kFocal;
  config.depth_agrees = [](double predicted, double measured) { return std::abs(predicted - measured) < 0.25; };
  return config;
}

TEST(PlaceLoop, FindsThePlaceAfterMoreDriftThanTheOldSearchReaches) {
  const Scene scene(Eigen::Vector3d(1.5, 0.3, -7.0), true);
  // The search around the believed position has nothing to choose from.
  int within_reach = 0;
  for (const LoopLandmark& l : scene.landmarks) {
    within_reach += (l.position - scene.current.cam_from_world.centerInA()).norm() <= 6.0 ? 1 : 0;
  }
  EXPECT_LT(within_reach, 25);

  const PlaceLoop loop = findPlaceLoop(scene.current, scene.recent, scene.landmarks, testConfig());
  ASSERT_TRUE(loop.found);
  const double error = (loop.cam_from_old.centerInA() - scene.true_cam_from_old.centerInA()).norm();
  std::printf("[ place loop ] %d matches, %d views, shift %.2f m, error %.3f m\n",
              static_cast<int>(loop.matches.size()), loop.views, loop.shift_m, error);
  EXPECT_LT(error, 0.05);
  EXPECT_GT(loop.shift_m, 7.0);
  EXPECT_EQ(loop.views, 4);
  EXPECT_LE(std::abs(loop.target_keyframe - 50), 10);  // the stretch the camera sees
  for (const auto& [landmark, entry] : loop.matches) EXPECT_EQ(landmark % 120, entry);
}

TEST(PlaceLoop, OneKeyframeAloneIsNotEnough) {
  // A view that looks like an old place while the keyframes just before it do not fit in there.
  const Scene scene(Eigen::Vector3d(1.5, 0.3, -7.0), false);
  const PlaceLoop loop = findPlaceLoop(scene.current, scene.recent, scene.landmarks, testConfig());
  EXPECT_TRUE(loop.candidate);
  EXPECT_FALSE(loop.found);
}

TEST(PlaceLoop, NoLoopWhereTheMapIsRight) {
  const Scene scene(Eigen::Vector3d::Zero(), true);
  EXPECT_FALSE(findPlaceLoop(scene.current, scene.recent, scene.landmarks, testConfig()).found);
}

TEST(PlaceLoop, NoCorrectionBelowItsOwnError) {
  // 0.25 m, seen from 5 m away.
  const Scene scene(Eigen::Vector3d(0.25, 0.0, 0.0), true);
  PlaceLoopConfig config = testConfig();
  EXPECT_TRUE(findPlaceLoop(scene.current, scene.recent, scene.landmarks, config).found);
  config.noise_ratio = 0.04;
  EXPECT_FALSE(findPlaceLoop(scene.current, scene.recent, scene.landmarks, config).found);
}

TEST(PlaceLoop, NothingToSearch) {
  EXPECT_FALSE(findPlaceLoop(LoopView{}, {}, {}, testConfig()).found);
}

}  // namespace
}  // namespace anchora
