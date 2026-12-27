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
  config.depth_agrees = [](double predicted, double measured, int) { return std::abs(predicted - measured) < 0.25; };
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

// A floor or a shelf whose pattern repeats every 0.6 m: besides what is really there, the map holds the
// neighboring copy of some of the features. `alike`: how many of the 40 features seen again have only
// that copy in the map, because their own landmark was never made.
Scene repeatedPattern(const Eigen::Vector3d& drift, int alike) {
  Scene scene(drift, true);
  const int first = static_cast<int>(kPlace) / 20 * 120;
  for (int i = 0; i < alike; ++i) {
    scene.landmarks[static_cast<size_t>(first + 3 * i)].position += Eigen::Vector3d(0.6, 0.0, 0.0);
  }
  return scene;
}

TEST(PlaceLoop, ARepeatedPatternDoesNotMoveACameraThatIsWhereTheOldLandmarksSayItIs) {
  // The camera is right, or nearly: what little it is off must not hide that most landmarks are at their place.
  for (double off : {0.0, 0.05, 0.09}) {
    const Scene scene = repeatedPattern(Eigen::Vector3d(off, 0.0, 0.0), 18);
    const PlaceLoop loop = findPlaceLoop(scene.current, scene.recent, scene.landmarks, testConfig());
    std::printf("[ pattern ] %.2f m off: %s, shift %.2f m\n", off, loop.found ? "loop" : "no loop", loop.shift_m);
    EXPECT_FALSE(loop.found) << off << " m off";
  }
  // Without the check the map would be moved.
  const Scene scene = repeatedPattern(Eigen::Vector3d(0.09, 0.0, 0.0), 18);
  PlaceLoopConfig config = testConfig();
  config.min_support_ratio = 0.0;
  EXPECT_TRUE(findPlaceLoop(scene.current, scene.recent, scene.landmarks, config).found);
}

TEST(PlaceLoop, ARepeatedPatternDoesNotHideRealDrift) {
  // Off by just one pattern: some features fit where the camera believes to be, but more fit the right place.
  const Scene scene = repeatedPattern(Eigen::Vector3d(0.6, 0.0, 0.0), 12);
  const PlaceLoop loop = findPlaceLoop(scene.current, scene.recent, scene.landmarks, testConfig());
  ASSERT_TRUE(loop.found);
  EXPECT_LT((loop.cam_from_old.centerInA() - scene.true_cam_from_old.centerInA()).norm(), 0.05);
}

TEST(PlaceLoop, ASmallDriftIsStillCorrected) {
  // So small that the landmarks can also be found from the poses as they are: that is the same correction,
  // not an objection to it.
  const Scene scene(Eigen::Vector3d(0.13, 0.0, 0.0), true);
  const PlaceLoop loop = findPlaceLoop(scene.current, scene.recent, scene.landmarks, testConfig());
  ASSERT_TRUE(loop.found);
  EXPECT_LT((loop.cam_from_old.centerInA() - scene.true_cam_from_old.centerInA()).norm(), 0.05);
}

TEST(PlaceLoop, ThePlaceThatExplainsMostWinsNotTheOneWithMostMatchesNow) {
  // A second place holds copies of what the current keyframe sees, shifted by 1 m, and more of them; but the
  // keyframes before it hardly fit there.
  Scene scene(Eigen::Vector3d(0.7, 0.0, 0.3), true);
  const size_t first = static_cast<size_t>(kPlace) / 20 * 120, other = first + 10 * 120;
  // Every view sees the 40 features i % 3 == 0 of the right place again. The other one has half of them too,
  // and 40 more that only the current view sees: 60 matches there now, but 120 in all the views, not 160.
  std::mt19937 rng(3);
  std::uniform_int_distribution<int> byte(0, 255);
  size_t copy = other;
  for (size_t i = 0; i < 120; ++i) {
    const Eigen::Vector3d X = scene.landmarks[first + i].position + Eigen::Vector3d(1.0, 0.0, 0.0);
    if (i % 6 == 3) {
      scene.landmarks[copy].position = X;
      scene.descriptors[copy] = scene.descriptors[first + i];
      ++copy;
    } else if (i % 6 == 1 || i % 6 == 2) {
      scene.landmarks[copy].position = X;
      for (uint8_t& b : scene.descriptors[copy]) b = static_cast<uint8_t>(byte(rng));
      scene.current.descriptors[i] = scene.descriptors[copy];
      ++copy;
    }
  }
  PlaceLoopConfig config = testConfig();
  const PlaceLoop loop = findPlaceLoop(scene.current, scene.recent, scene.landmarks, config);
  ASSERT_TRUE(loop.found);
  std::printf("[ pattern ] two places: %zu matches, support %d, shift %.2f m\n", loop.matches.size(), loop.support,
              loop.shift_m);
  EXPECT_LT((loop.cam_from_old.centerInA() - scene.true_cam_from_old.centerInA()).norm(), 0.05);
}

TEST(PlaceCheck, FindsTheRightCopyOfARepeatedPattern) {
  // Two maps that have nothing to do with each other yet, and a first guess that is off by one pattern.
  const Eigen::Vector3d offset(3.0, 0.4, -2.0), pattern(0.6, 0.0, 0.0);
  const Scene scene = repeatedPattern(offset, 14);
  const auto error = [&](const PlaceFit& f) {
    return (f.cam_from_old.centerInA() - scene.true_cam_from_old.centerInA()).norm();
  };
  Pose wrong = scene.true_cam_from_old;
  wrong.t -= wrong.R * pattern;
  const PlaceFit fit = checkPlace(scene.current, scene.recent, scene.landmarks, wrong, testConfig());
  std::printf("[ place check ] support %d, elsewhere %d, error %.3f m\n", fit.support, fit.rival, error(fit));
  EXPECT_LT(error(fit), 0.03);
  EXPECT_TRUE(fit.moved);
  EXPECT_GT(fit.support, 1.1 * fit.rival);
  EXPECT_GT(fit.rival, 0);
  // The right guess stays, only finer.
  Pose near = scene.true_cam_from_old;
  near.t += Eigen::Vector3d(0.03, 0.0, -0.03);
  const PlaceFit right = checkPlace(scene.current, scene.recent, scene.landmarks, near, testConfig());
  EXPECT_LT(error(right), 0.03);  // from 0.042; the map itself is off by 1 cm
  EXPECT_FALSE(right.moved);
}

TEST(PlaceCheck, TwoPlacesThatLookTheSameAreNotToldApart) {
  Scene scene(Eigen::Vector3d(3.0, 0.4, -2.0), true);
  const size_t first = static_cast<size_t>(kPlace) / 20 * 120, other = first + 10 * 120;
  for (size_t i = 0; i < 120; ++i) {
    scene.landmarks[other + i].position = scene.landmarks[first + i].position + Eigen::Vector3d(30.0, 0.0, 0.0);
    scene.descriptors[other + i] = scene.descriptors[first + i];
  }
  const PlaceFit fit = checkPlace(scene.current, scene.recent, scene.landmarks, scene.true_cam_from_old, testConfig());
  EXPECT_GT(fit.support, 100);
  EXPECT_GT(1.1 * fit.rival, fit.support);
}

// The camera moved by `sideways` and turned so that the landmarks, 5 m away, stay where they are in the image.
Pose turnedAbout(const Pose& cam, double sideways) {
  Pose p = cam;
  const Eigen::Matrix3d R = Eigen::AngleAxisd(-std::atan2(sideways, 5.0), Eigen::Vector3d::UnitY()).toRotationMatrix();
  p.R = R * cam.R;
  p.t = R * (cam.t - Eigen::Vector3d(0.0, 0.0, 5.0)) + Eigen::Vector3d(0.0, 0.0, 5.0);
  return p;
}

TEST(PlaceCheck, FewLandmarksDoNotOverruleTheWheels) {
  Scene scene(Eigen::Vector3d::Zero(), true);
  scene.current.cam_from_world = Pose{};
  const Pose& truth = scene.true_cam_from_old;
  const auto off = [&](const Pose& p) { return (p.centerInA() - truth.centerInA()).norm(); };
  const auto turned = [&](const Pose& p) { return rotationAngleDeg(p.R, truth.R); };
  const Pose start = turnedAbout(truth, 0.10);
  // 15 landmarks in a corner of 1 m, and wheels that are off by 1 cm.
  std::vector<LoopLandmark> few;
  const Eigen::Vector3d corner = scene.landmarks[static_cast<size_t>(kPlace) / 20 * 120].position;
  for (size_t i = 0; i < 120; ++i) {
    const LoopLandmark& l = scene.landmarks[static_cast<size_t>(kPlace) / 20 * 120 + i];
    if ((l.position - corner).head<2>().norm() < 1.0) few.push_back(l);
  }
  ExpectedPose wheels{truth, 0.02, 0.3};
  wheels.cam_from_old.t += Eigen::Vector3d(0.01, 0.0, 0.0);
  int support = 0;
  const Pose a = localizeExpected(scene.current, few, start, wheels, testConfig(), &support);
  ExpectedPose unknown{truth, 10.0, 90.0};
  int alone = 0;
  const Pose b = localizeExpected(scene.current, few, start, unknown, testConfig(), &alone);
  std::printf("[ place check ] %d landmarks and the wheels: %.3f m, %.2f deg off; %d alone: %.3f m, %.2f deg\n", support, off(a),
              turned(a), alone, off(b), turned(b));
  EXPECT_LT(off(a), 0.025);
  EXPECT_LT(turned(a), 0.3);
  EXPECT_GE(support, 5);
  // Many landmarks correct an estimate that may be off by much.
  ExpectedPose drifted{truth, 0.15, 1.0};
  drifted.cam_from_old.t += Eigen::Vector3d(0.12, 0.0, 0.05);
  const Pose c = localizeExpected(scene.current, scene.landmarks, start, drifted, testConfig(), &support);
  std::printf("[ place check ] %d landmarks, expected 13 cm off: %.3f m, %.2f deg off\n", support, off(c), turned(c));
  EXPECT_LT(off(c), 0.035);
  EXPECT_GE(support, 25);
}

TEST(PlaceLoop, NothingToSearch) {
  EXPECT_FALSE(findPlaceLoop(LoopView{}, {}, {}, testConfig()).found);
}

}  // namespace
}  // namespace anchora
