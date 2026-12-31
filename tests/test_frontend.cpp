// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/camera/pinhole_distortion.hpp"
#include "anchora/frontend/orb_features.hpp"
#include "anchora/frontend/feature_tracker.hpp"
#include "anchora/frontend/grid_detector.hpp"
#include "anchora/frontend/outlier_rejection.hpp"

#include <Eigen/Geometry>
#include <gtest/gtest.h>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cstdio>
#include <map>
#include <numeric>
#include <random>
#include <string>

namespace anchora {
namespace {

// Blurred noise: plenty of well-conditioned corners at every scale KLT uses.
cv::Mat texture(int width, int height, uint64_t seed) {
  cv::Mat noise(height, width, CV_8U);
  cv::RNG rng(seed);
  rng.fill(noise, cv::RNG::UNIFORM, 0, 256);
  cv::Mat smooth;
  cv::GaussianBlur(noise, smooth, cv::Size(0, 0), 2.0);
  cv::normalize(smooth, smooth, 0, 255, cv::NORM_MINMAX);
  return smooth;
}

cv::Mat warp(const cv::Mat& image, double dx, double dy, double angle_deg) {
  cv::Mat m = cv::getRotationMatrix2D(cv::Point2f(image.cols / 2.0f, image.rows / 2.0f), angle_deg, 1.0);
  m.at<double>(0, 2) += dx;
  m.at<double>(1, 2) += dy;
  cv::Mat out;
  cv::warpAffine(image, out, m, image.size(), cv::INTER_LINEAR, cv::BORDER_REFLECT_101);
  return out;
}

CameraModelPtr pinhole() {
  return std::make_shared<PinholeDistortion>(640, 480, Eigen::Vector4d(500, 500, 319.5, 239.5),
                                             std::vector<double>(5, 0.0));
}

std::map<int64_t, cv::Point2f> byId(const TrackedFrame& frame) {
  std::map<int64_t, cv::Point2f> m;
  for (const auto& f : frame.features) m[f.id] = f.pixel;
  return m;
}

TEST(FrontendConfig, OnlyOneRgbdCameraTracksMoreFeatures) {
  EXPECT_EQ(rgbdFrontendConfig().max_features, 800);
  EXPECT_EQ(rgbdFrontendConfig().min_distance_px, 7.0);
  EXPECT_EQ(rgbdFrontendConfig(4).max_features, 140);
  EXPECT_EQ(rgbdFrontendConfig(4).min_distance_px, 15.0);
  for (const FrontendConfig& c : {monocularFrontendConfig(), rgbdFrontendConfig(2)}) {
    EXPECT_EQ(c.max_features, 200);
    EXPECT_EQ(c.min_distance_px, 15.0);
  }
}

TEST(FrontendConfig, OnlySeveralCamerasAloneHaveTheOwnFlow) {
  const auto on = [](const FrontendConfig& c) { return c.klt_method == "own" && c.first_patch_half == 9 && c.limit_tracks; };
  const auto off = [](const FrontendConfig& c) { return c.klt_method == "opencv" && c.first_patch_half == 0 && !c.limit_tracks; };
  EXPECT_TRUE(on(rgbdFrontendConfig(2)) && on(rgbdFrontendConfig(4)));
  EXPECT_TRUE(off(rgbdFrontendConfig()) && off(rgbdFrontendConfig(2, true)) && off(monocularFrontendConfig()));
  // The files leave them as they are for the sensors in use.
  const std::string dir = ANCHORA_CONFIG_DIR;
  for (const char* file : {"/frontend.yaml", "/frontend_orbbec.yaml"}) {
    EXPECT_TRUE(on(loadFrontendConfig(dir + file, rgbdFrontendConfig(2))));
    EXPECT_TRUE(off(loadFrontendConfig(dir + file, rgbdFrontendConfig())));
  }
}

TEST(FrontendConfig, TheFileHoldsTheDefaultsOfOneRgbdCamera) {
  const std::string dir = ANCHORA_CONFIG_DIR;
  const FrontendConfig want = rgbdFrontendConfig();
  // From other values, so that a key missing in the file shows as well.
  FrontendConfig other;
  other.max_features = 1;
  other.min_distance_px = 1.0;
  const FrontendConfig file = loadFrontendConfig(dir + "/frontend.yaml", other);
  EXPECT_EQ(file.max_features, want.max_features);
  EXPECT_EQ(file.min_distance_px, want.min_distance_px);
  EXPECT_EQ(file.klt_window, want.klt_window);
  EXPECT_EQ(file.klt_refine_window, want.klt_refine_window);
  EXPECT_EQ(file.klt_levels, want.klt_levels);
  EXPECT_EQ(file.fb_threshold_px, want.fb_threshold_px);
  // The Orbbec file only switches CLAHE on: the number of features follows the number of cameras.
  EXPECT_EQ(loadFrontendConfig(dir + "/frontend_orbbec.yaml", want).max_features, 800);
  EXPECT_EQ(loadFrontendConfig(dir + "/frontend_orbbec.yaml", rgbdFrontendConfig(4)).max_features, 140);
}

// The smaller spacing leaves room for them.
TEST(GridDetector, FindsMoreFeaturesWithTheRgbdDefaults) {
  const cv::Mat image = texture(640, 480, 1);
  const auto plain = detectGridFeatures(image, {}, FrontendConfig{});
  const auto dense = detectGridFeatures(image, {}, rgbdFrontendConfig());
  EXPECT_GT(dense.size(), 3 * plain.size());
  EXPECT_LE(dense.size(), 800u);
}

TEST(GridDetector, SpreadsFeaturesOverEveryCell) {
  const cv::Mat image = texture(640, 480, 1);
  FrontendConfig config;
  const auto points = detectGridFeatures(image, {}, config);
  EXPECT_LE(static_cast<int>(points.size()), config.max_features);
  EXPECT_GE(static_cast<int>(points.size()), static_cast<int>(0.8 * config.max_features));

  std::vector<int> per_cell(static_cast<size_t>(config.grid_cols * config.grid_rows), 0);
  for (const auto& p : points) {
    ++per_cell[static_cast<size_t>(static_cast<int>(p.y / 80) * config.grid_cols + static_cast<int>(p.x / 80))];
  }
  for (int n : per_cell) EXPECT_GE(n, 1);

  // Sub-pixel refinement may move points slightly closer than the selection distance.
  for (size_t i = 0; i < points.size(); ++i) {
    for (size_t j = i + 1; j < points.size(); ++j) {
      EXPECT_GE(cv::norm(points[i] - points[j]), config.min_distance_px - 2.0);
    }
  }
}

TEST(GridDetector, LeavesTexturelessRegionsEmpty) {
  cv::Mat image = texture(640, 480, 2);
  image.colRange(0, 320).setTo(128);
  for (const auto& p : detectGridFeatures(image, {}, FrontendConfig{})) EXPECT_GT(p.x, 316.0f);
}

TEST(GridDetector, RespectsExistingFeatures) {
  const cv::Mat image = texture(640, 480, 3);
  FrontendConfig config;
  const auto first = detectGridFeatures(image, {}, config);
  // Cells already at quota get nothing new, and anything added keeps its distance.
  const auto second = detectGridFeatures(image, first, config);
  EXPECT_LE(second.size(), first.size() / 20);
  for (const auto& p : second) {
    for (const auto& q : first) EXPECT_GE(cv::norm(p - q), config.min_distance_px - 1.0);
  }
}

TEST(CpuKltTracker, FollowsSubpixelTranslationAndKeepsIds) {
  const cv::Mat frame0 = texture(640, 480, 4);
  const cv::Mat frame1 = warp(frame0, 3.3, -2.1, 0.0);
  CpuKltTracker tracker(FrontendConfig{}, pinhole());

  const TrackedFrame t0 = tracker.track({0, frame0});
  const TrackedFrame t1 = tracker.track({33'000'000, frame1});
  const auto before = byId(t0);

  int matched = 0;
  std::vector<double> errors;
  for (const auto& f : t1.features) {
    const auto it = before.find(f.id);
    if (it == before.end()) continue;
    ++matched;
    EXPECT_EQ(f.age, 2);
    errors.push_back(cv::norm(f.pixel - (it->second + cv::Point2f(3.3f, -2.1f))));
  }
  EXPECT_GE(matched, static_cast<int>(0.9 * t0.features.size()));
  std::sort(errors.begin(), errors.end());
  EXPECT_LT(errors[errors.size() / 2], 0.05);
  EXPECT_TRUE(t1.stats.ransac_ran);
  EXPECT_FALSE(t1.stats.ransac_degenerate);
}

TEST(CpuKltTracker, KeepsMostTracksOverASequence) {
  const cv::Mat base = texture(640, 480, 5);
  CpuKltTracker tracker(FrontendConfig{}, pinhole());
  const TrackedFrame first = tracker.track({0, base});
  TrackedFrame last;
  for (int i = 1; i <= 10; ++i) last = tracker.track({i, warp(base, 1.5 * i, 0.8 * i, 0.3 * i)});

  const auto initial = byId(first);
  int survived = 0;
  for (const auto& f : last.features) {
    if (initial.count(f.id)) {
      ++survived;
      EXPECT_EQ(f.age, 11);
    }
  }
  EXPECT_GE(survived, static_cast<int>(0.7 * initial.size()));
  EXPECT_LE(static_cast<int>(last.features.size()), 2 * FrontendConfig{}.max_features);
}

TEST(CpuKltTracker, DropsTracksInAnOccludedRegion) {
  const cv::Mat frame0 = texture(640, 480, 6);
  cv::Mat frame1 = warp(frame0, 2.0, 1.0, 0.0);
  const cv::Rect occluder(200, 150, 200, 150);
  texture(640, 480, 99)(occluder).copyTo(frame1(occluder));

  CpuKltTracker tracker(FrontendConfig{}, pinhole());
  const TrackedFrame t0 = tracker.track({0, frame0});
  const TrackedFrame t1 = tracker.track({1, frame1});
  const auto after = byId(t1);

  const cv::Rect inner(occluder.x + 15, occluder.y + 15, occluder.width - 30, occluder.height - 30);
  int inside = 0, survived = 0;
  for (const auto& f : t0.features) {
    if (!inner.contains(f.pixel)) continue;
    ++inside;
    if (after.count(f.id)) ++survived;
  }
  ASSERT_GT(inside, 5);
  EXPECT_LE(survived, static_cast<int>(0.2 * inside));
}

// Small near objects in front of a static background: everything within 6 px of an object's center
// moves by 3 px, the rest of the KLT window does not move at all.
double foregroundFlow(int refine_window) {
  constexpr int kRadius = 6;
  constexpr float kShift = 3.0f;
  cv::Mat first = texture(640, 480, 21) * 0.5 + 60;
  cv::Mat second = first.clone();
  std::vector<cv::Point2f> centers;
  for (int y = 60; y < 440; y += 60) {
    for (int x = 60; x < 600; x += 60) {
      for (const auto& [image, dx] : {std::make_pair(&first, 0), std::make_pair(&second, static_cast<int>(kShift))}) {
        cv::circle(*image, cv::Point(x + dx, y), kRadius, cv::Scalar(20), cv::FILLED, cv::LINE_AA);
        cv::circle(*image, cv::Point(x + dx, y), 2, cv::Scalar(240), cv::FILLED, cv::LINE_AA);
      }
      centers.emplace_back(static_cast<float>(x), static_cast<float>(y));
    }
  }
  FrontendConfig config;
  config.klt_refine_window = refine_window;
  config.ransac_threshold_px = 100.0;  // the scene is not rigid
  CpuKltTracker tracker(config, nullptr);
  const auto before = byId(tracker.track({0, first}));
  const auto after = byId(tracker.track({33'000'000, second}));
  std::vector<double> flow;
  for (const auto& [id, p] : before) {
    const bool on_object = std::any_of(centers.begin(), centers.end(),
                                       [&, q = p](const cv::Point2f& c) { return cv::norm(q - c) < 4.0; });
    if (on_object && after.count(id)) flow.push_back(after.at(id).x - p.x);
  }
  EXPECT_GE(flow.size(), 15u);
  if (flow.empty()) return 0.0;
  std::sort(flow.begin(), flow.end());
  std::printf("[ klt ] refine window %d: median flow %.3f of %.1f px (%zu tracks)\n", refine_window,
              flow[flow.size() / 2], kShift, flow.size());
  return flow[flow.size() / 2] / kShift;
}

TEST(CpuKltTracker, RefinementRemovesThePullOfTheBackground) {
  EXPECT_LT(foregroundFlow(0), 0.99);  // the effect is there without it
  EXPECT_NEAR(foregroundFlow(FrontendConfig{}.klt_refine_window), 1.0, 0.005);
}

TEST(CpuKltTracker, StaticSceneSkipsRansac) {
  const cv::Mat image = texture(640, 480, 7);
  CpuKltTracker tracker(FrontendConfig{}, pinhole());
  tracker.track({0, image});
  const TrackedFrame t1 = tracker.track({1, image.clone()});
  EXPECT_FALSE(t1.stats.ransac_ran);
  EXPECT_EQ(t1.stats.tracked, t1.stats.previous);
}

TEST(CpuKltTracker, DoesNotAliasTheCallersBuffer) {
  // Capture devices overwrite the same cv::Mat every frame; the tracker must copy.
  const cv::Mat frame0 = texture(640, 480, 8);
  cv::Mat buffer = frame0.clone();
  CpuKltTracker tracker(FrontendConfig{}, pinhole());
  const TrackedFrame t0 = tracker.track({0, buffer});
  warp(frame0, 2.0, 0.0, 0.0).copyTo(buffer);
  const TrackedFrame t1 = tracker.track({1, buffer});
  EXPECT_GE(t1.stats.tracked, static_cast<int>(0.9 * t0.features.size()));
  EXPECT_GT(t1.stats.median_flow_px, 1.5);
}

TEST(CpuKltTracker, ClaheIsForTrackingAndLeavesTheDescriptorImageAlone) {
  cv::Mat image;
  texture(640, 480, 9).convertTo(image, CV_8U, 0.2, 100.0);  // low contrast: CLAHE changes it
  const auto pixels = [](const TrackedFrame& t) {
    std::vector<cv::Point2f> p;
    for (const auto& f : t.features) p.push_back(f.pixel);
    return p;
  };
  FrontendConfig config;
  const TrackedFrame plain = CpuKltTracker(config, pinhole()).track({0, image});
  config.use_clahe = true;
  const TrackedFrame enhanced = CpuKltTracker(config, pinhole()).track({0, image});
  EXPECT_NE(pixels(plain), pixels(enhanced));  // detection does use CLAHE
  EXPECT_EQ(cv::norm(plain.gray, image, cv::NORM_INF), 0.0);
  EXPECT_EQ(cv::norm(enhanced.gray, image, cv::NORM_INF), 0.0);
}

// What the sensor adds to every image. A black image consists of it alone.
cv::Mat withNoise(const cv::Mat& image, uint64_t seed) {
  cv::Mat noise(image.size(), CV_32F), sum;
  cv::RNG rng(seed);
  rng.fill(noise, cv::RNG::NORMAL, 0.0, 1.5);
  image.convertTo(sum, CV_32F);
  sum += noise;
  sum.convertTo(sum, CV_8U);
  return sum;
}

TEST(CpuKltTracker, SeesNothingInTheNoiseOfABlackImage) {
  // Optical flow finds a similar spot in noise too, and the forward-backward check confirms most of them.
  for (bool clahe : {false, true}) {
    FrontendConfig config;
    config.use_clahe = clahe;
    CpuKltTracker tracker(config, pinhole());
    tracker.setBlindCheck(true);
    const cv::Mat scene = texture(640, 480, 21), black(480, 640, CV_8U, cv::Scalar(2));
    int64_t t = 0, last_before = -1;
    for (int i = 0; i < 40; ++i, ++t) {
      const bool dark = i >= 10 && i < 30;
      const TrackedFrame f =
          tracker.track({t * 33'000'000, withNoise(dark ? black : warp(scene, 1.5 * i, 0.5 * i, 0.0),
                                                   static_cast<uint64_t>(100 + i))});
      EXPECT_EQ(f.stats.blind, i >= 10 && i <= 30) << "frame " << i;  // 30: nothing to compare with yet
      if (dark) {
        EXPECT_EQ(f.features.size(), 0u) << "frame " << i << (clahe ? " with CLAHE" : "");
      } else if (i != 30) {
        EXPECT_GT(f.features.size(), 100u) << "frame " << i << (clahe ? " with CLAHE" : "");
      }
      if (i == 9) {
        for (const auto& p : f.features) last_before = std::max(last_before, p.id);
      }
      if (i > 30) {
        for (const auto& p : f.features) EXPECT_GT(p.id, last_before);  // no track goes on through the dark
      }
    }
  }
}

TEST(CpuKltTracker, DimImagesAreNotBlind) {
  // A tenth of the contrast, with the same noise.
  cv::Mat scene;
  texture(640, 480, 22).convertTo(scene, CV_8U, 0.1, 5.0);
  for (bool clahe : {false, true}) {
    FrontendConfig config;
    config.use_clahe = clahe;
    CpuKltTracker tracker(config, pinhole());
    tracker.setBlindCheck(true);
    for (int i = 0; i < 10; ++i) {
      const TrackedFrame f = tracker.track({i * 33'000'000LL, withNoise(warp(scene, 1.5 * i, 0.5 * i, 0.0),
                                                                        static_cast<uint64_t>(200 + i))});
      EXPECT_FALSE(f.stats.blind);
      EXPECT_GT(f.features.size(), 100u);
    }
  }
}

TEST(CpuKltTracker, AWallWithMoreNoiseThanTextureIsNotBlind) {
  // Each window shows three times as much noise as wall, but together the tracks still give the motion.
  cv::Mat wall;
  texture(640, 480, 23).convertTo(wall, CV_32F, 0.022, 150.0);
  FrontendConfig config;
  config.use_clahe = true;
  CpuKltTracker tracker(config, pinhole());
  tracker.setBlindCheck(true);
  std::map<int64_t, cv::Point2f> before;
  std::vector<float> dx, dy;
  for (int i = 0; i < 12; ++i) {
    const TrackedFrame f = tracker.track({i * 33'000'000LL, withNoise(warp(wall, 1.5 * i, 0.5 * i, 0.0),
                                                                      static_cast<uint64_t>(400 + i))});
    EXPECT_FALSE(f.stats.blind) << "frame " << i << ", correlation " << f.stats.median_correlation;
    if (i > 0) {
      EXPECT_LT(f.stats.median_correlation, 0.4);
      EXPECT_GT(f.stats.tracked, 50);
    }
    for (const auto& p : f.features) {
      const auto it = before.find(p.id);
      if (it == before.end()) continue;
      dx.push_back(p.pixel.x - it->second.x);
      dy.push_back(p.pixel.y - it->second.y);
    }
    before = byId(f);
  }
  std::sort(dx.begin(), dx.end());
  std::sort(dy.begin(), dy.end());
  EXPECT_NEAR(dx[dx.size() / 2], 1.5, 0.3);
  EXPECT_NEAR(dy[dy.size() / 2], 0.5, 0.3);
}

TEST(CpuKltTracker, TheBlindCheckIsOnlyForThoseWhoCanGoOnWithoutFeatures) {
  // By default off: a lone camera without an IMU keeps what it has. min_track_correlation: 0 is off as well.
  const cv::Mat black(480, 640, CV_8U, cv::Scalar(2));
  for (bool check : {false, true}) {
    FrontendConfig config;
    if (check) config.min_track_correlation = 0.0;
    CpuKltTracker tracker(config, pinhole());
    if (check) tracker.setBlindCheck(true);
    TrackedFrame f;
    for (int i = 0; i < 5; ++i) f = tracker.track({i * 33'000'000LL, withNoise(black, static_cast<uint64_t>(300 + i))});
    EXPECT_FALSE(f.stats.blind);
    EXPECT_GT(f.features.size(), 100u);
  }
}

TEST(GridDetector, CrowdedCellsGiveUpTheirYoungestTracks) {
  FrontendConfig config;  // 8 x 6 cells of 80 x 80 pixels
  config.max_features = 100;
  std::vector<cv::Point2f> pixels;
  std::vector<int> ages;
  for (int i = 0; i < 300; ++i) {  // all in one cell, older and older
    pixels.emplace_back(5.0f + static_cast<float>(i % 70), 5.0f + static_cast<float>(i / 70));
    ages.push_back(i);
  }
  for (int i = 0; i < 40; ++i) {  // one or two in others
    pixels.emplace_back(100.0f + 13.0f * static_cast<float>(i), 300.0f);
    ages.push_back(0);
  }
  const std::vector<bool> keep = thinCrowdedCells(pixels, ages, cv::Size(640, 480), config);
  EXPECT_EQ(std::count(keep.begin(), keep.end(), true), 100);
  for (size_t i = 0; i < 300; ++i) EXPECT_EQ(keep[i], i >= 240) << i;
  EXPECT_EQ(std::count(keep.begin() + 300, keep.end(), true), 40);
  config.max_features = 340;
  const std::vector<bool> all = thinCrowdedCells(pixels, ages, cv::Size(640, 480), config);
  EXPECT_EQ(std::count(all.begin(), all.end(), true), 340);
}

// Zoom and turn the image slowly around its middle, 60 images: how far the tracks are then from where they should be.
double slippedAfterZoom(const FrontendConfig& config) {
  const cv::Mat scene = texture(640, 480, 21);
  CpuKltTracker tracker(config, pinhole());
  std::map<int64_t, cv::Point2f> first;
  std::vector<double> errors;
  constexpr int kImages = 60;
  for (int i = 0; i < kImages; ++i) {
    const cv::Mat M = cv::getRotationMatrix2D(cv::Point2f(319.5f, 239.5f), 0.15 * i, 1.0 + 0.004 * i);
    ImageFrame image;
    image.timestamp_ns = i * int64_t{33'000'000};
    cv::Mat moved;
    cv::warpAffine(scene, moved, M, scene.size(), cv::INTER_LINEAR, cv::BORDER_REFLECT_101);
    image.image = withNoise(moved, static_cast<uint64_t>(i + 1));
    for (const TrackedFeature& f : tracker.track(image).features) {
      if (i == 0) first[f.id] = f.pixel;
      if (i + 1 < kImages || !first.count(f.id)) continue;
      const cv::Point2f& p = first[f.id];
      const cv::Point2d q(M.at<double>(0, 0) * p.x + M.at<double>(0, 1) * p.y + M.at<double>(0, 2),
                          M.at<double>(1, 0) * p.x + M.at<double>(1, 1) * p.y + M.at<double>(1, 2));
      errors.push_back(std::hypot(f.pixel.x - q.x, f.pixel.y - q.y));
    }
  }
  EXPECT_GT(errors.size(), 100u);
  std::nth_element(errors.begin(), errors.begin() + static_cast<std::ptrdiff_t>(errors.size() / 2), errors.end());
  return errors[errors.size() / 2];
}

TEST(CpuKltTracker, TheFirstPatchKeepsTracksFromSlipping) {
  FrontendConfig config = rgbdFrontendConfig();
  const double without = slippedAfterZoom(config);
  config.first_patch_half = 9;
  const double with = slippedAfterZoom(config);
  std::printf("[ klt ] after 60 images: median slip %.3f px, with the first patch %.3f px\n", without, with);
  EXPECT_LT(with, 0.6 * without);
  EXPECT_LT(with, 0.25);
}

TEST(CpuKltTracker, TheOwnFlowIsAsAccurate) {
  FrontendConfig config = rgbdFrontendConfig();
  const double opencv = slippedAfterZoom(config);
  config.klt_method = "own";
  const double own = slippedAfterZoom(config);
  std::printf("[ klt ] after 60 images: median slip %.3f px with OpenCV, %.3f px with the own flow\n", opencv, own);
  EXPECT_LT(own, 1.2 * opencv + 0.02);
}

// Fraction of the first frame's features that are tracked to where a pure rotation by
// `angle` about y puts them (within 1 px), optionally with the matching motion prior.
// For the local map (docs/design/22_fixed_keyframes.md).
TEST(CpuKltTracker, KeepingTheKeypointsDoesNotChangeTheTracks) {
  constexpr int64_t kFrameNs = 33'000'000;
  const cv::Mat scene = texture(640, 480, 3);
  CpuKltTracker plain(rgbdFrontendConfig(), pinhole()), keeping(rgbdFrontendConfig(), pinhole());
  keeping.setKeepKeypoints(true);
  std::map<int64_t, Descriptor> before;
  for (int i = 0; i < 4; ++i) {
    ImageFrame image;
    image.timestamp_ns = i * kFrameNs;
    image.image = withNoise(warp(scene, 7.0 * i, -4.0 * i, 0.0), static_cast<uint64_t>(i + 1));
    const TrackedFrame a = plain.track(image), b = keeping.track(image);
    EXPECT_TRUE(a.keypoints.empty());
    ASSERT_EQ(a.features.size(), b.features.size());
    ASSERT_EQ(b.keypoints.size(), b.keypoints_normalized.size());
    std::map<int64_t, Descriptor> now;
    int same = 0, compared = 0;
    for (size_t k = 0; k < a.features.size(); ++k) {
      const TrackedFeature& f = b.features[k];
      ASSERT_EQ(a.features[k].id, f.id);
      ASSERT_EQ(a.features[k].pixel, f.pixel);
      EXPECT_EQ(a.features[k].keypoint, -1);
      if (f.keypoint < 0) continue;
      const auto key = static_cast<size_t>(f.keypoint);
      EXPECT_EQ(b.keypoints[key].pixel, f.pixel);
      EXPECT_EQ(b.keypoints_normalized[key], f.normalized);
      now[f.id] = b.keypoints[key].descriptor;
      if (!before.count(f.id)) continue;
      ++compared;
      same += hammingDistance(before[f.id], now[f.id]) <= 80 ? 1 : 0;
    }
    EXPECT_GT(now.size(), 0.8 * static_cast<double>(b.features.size()));
    // A point looks the same in the next image.
    if (i > 0) {
      EXPECT_GT(compared, 100);
    }
    EXPECT_GE(same, 0.95 * compared);
    before = now;
  }
}

double trackedUnderRotation(double angle, bool with_prior) {
  const cv::Mat frame0 = texture(640, 480, 12);
  const Eigen::Matrix3d K = (Eigen::Matrix3d() << 500, 0, 319.5, 0, 500, 239.5, 0, 0, 1).finished();
  const double dt = 1.0 / 30.0;
  const Eigen::Vector3d omega(0.0, angle / dt, 0.0);
  // Bearings rotate by exp(-omega dt) when the camera turns by exp(omega dt).
  const Eigen::Matrix3d H = K * Eigen::AngleAxisd(-angle, Eigen::Vector3d::UnitY()).toRotationMatrix() * K.inverse();
  cv::Mat Hcv(3, 3, CV_64F);
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) Hcv.at<double>(r, c) = H(r, c);
  }
  cv::Mat frame1;
  cv::warpPerspective(frame0, frame1, Hcv, frame0.size(), cv::INTER_LINEAR, cv::BORDER_REFLECT_101);

  CpuKltTracker tracker(FrontendConfig{}, pinhole());
  const TrackedFrame t0 = tracker.track({0, frame0});
  if (with_prior) tracker.setMotionPrior({omega, true});
  const TrackedFrame t1 = tracker.track({33'333'333, frame1});
  const auto after = byId(t1);

  int expected = 0, correct = 0;
  for (const auto& f : t0.features) {
    const Eigen::Vector3d p = H * Eigen::Vector3d(f.pixel.x, f.pixel.y, 1.0);
    const cv::Point2f target(static_cast<float>(p.x() / p.z()), static_cast<float>(p.y() / p.z()));
    if (target.x < 20 || target.y < 20 || target.x > 619 || target.y > 459) continue;  // left the view
    ++expected;
    const auto it = after.find(f.id);
    if (it != after.end() && cv::norm(it->second - target) < 1.0) ++correct;
  }
  return expected ? static_cast<double>(correct) / expected : 0.0;
}

TEST(CpuKltTracker, RotationPriorKeepsTracksUnderLargeMotion) {
  // 0.25 rad in one frame shifts the image by about 125 px, beyond what the pyramid
  // reaches from a zero initial guess.
  const double with_prior = trackedUnderRotation(0.25, true);
  const double without_prior = trackedUnderRotation(0.25, false);
  std::printf("[ rotation ] 125 px rotation: %.0f%% tracked with prior, %.0f%% without\n", 100 * with_prior,
              100 * without_prior);
  EXPECT_GT(with_prior, 0.8);
  EXPECT_LT(without_prior, 0.5);
}

TEST(CpuKltTracker, StaysWithinTheFrameBudget) {
  // 200 frames of 640x480 with steady motion; the design budget is < 10 ms per frame.
  // The assertion is loose so slow CI machines pass, the printout is the measurement.
  const cv::Mat base = texture(900, 700, 10);
  CpuKltTracker tracker(FrontendConfig{}, pinhole());
  std::vector<double> ms;
  double pre = 0, trk = 0, rsc = 0, det = 0;
  int tracked = 0, previous = 0;
  for (int i = 0; i < 200; ++i) {
    const double phase = i * 0.05;
    const cv::Mat view = warp(base, 60 * std::sin(phase), 40 * std::cos(0.7 * phase), 3 * std::sin(0.5 * phase))(
        cv::Rect(130, 110, 640, 480));
    const TrackedFrame t = tracker.track({i, view.clone()});
    if (i > 0) {
      ms.push_back(t.stats.ms_total);
      pre += t.stats.ms_preprocess;
      trk += t.stats.ms_track;
      rsc += t.stats.ms_ransac;
      det += t.stats.ms_detect;
      tracked += t.stats.tracked;
      previous += t.stats.previous;
    }
  }
  std::sort(ms.begin(), ms.end());
  const double mean = std::accumulate(ms.begin(), ms.end(), 0.0) / ms.size();
  const double p95 = ms[static_cast<size_t>(0.95 * ms.size())];
  const double n = static_cast<double>(ms.size());
  std::printf("[ timing   ] front-end 640x480: mean %.2f ms, p95 %.2f ms, tracked ratio %.3f\n", mean, p95,
              static_cast<double>(tracked) / previous);
  std::printf("[ timing   ]   pyramid %.2f, klt %.2f, ransac %.2f, detect %.2f ms\n", pre / n, trk / n, rsc / n,
              det / n);
  EXPECT_LT(mean, 30.0);
  EXPECT_GT(static_cast<double>(tracked) / previous, 0.9);
}

struct EpipolarCounts {
  int outliers = 0, caught = 0, good = 0, wrongly_rejected = 0;
  int worst_rejected_percent = 0;
};

// Two views of 200 points (0.5 px noise at f = 500), 20% of the matches replaced by random
// points, over many seeds: a single seed decides too little (the data also differs between
// standard libraries, whose distributions are implemented differently).
EpipolarCounts epipolarOverSeeds(RobustMethod method, int seeds) {
  EpipolarCounts total;
  for (int seed = 1; seed <= seeds; ++seed) {
    std::mt19937 rng(static_cast<uint32_t>(seed));
    std::uniform_real_distribution<double> xy(-1.0, 1.0), depth(3.0, 6.0), coin(0.0, 1.0);
    std::normal_distribution<double> noise(0.0, 0.5 / 500.0);
    const Eigen::Matrix3d R = Eigen::AngleAxisd(0.09, Eigen::Vector3d::UnitY()).toRotationMatrix();
    const Eigen::Vector3d t(0.3, 0.0, 0.05);
    std::vector<cv::Point2f> a, b;
    std::vector<bool> is_outlier;
    for (int i = 0; i < 200; ++i) {
      const Eigen::Vector3d X(xy(rng) * 2.0, xy(rng) * 1.5, depth(rng));
      const Eigen::Vector3d Y = R * X + t;
      a.emplace_back(static_cast<float>(X.x() / X.z() + noise(rng)), static_cast<float>(X.y() / X.z() + noise(rng)));
      const bool outlier = coin(rng) < 0.2;
      is_outlier.push_back(outlier);
      if (outlier) {
        b.emplace_back(static_cast<float>(xy(rng) * 0.6), static_cast<float>(xy(rng) * 0.45));
      } else {
        b.emplace_back(static_cast<float>(Y.x() / Y.z() + noise(rng)), static_cast<float>(Y.y() / Y.z() + noise(rng)));
      }
    }
    std::vector<uchar> inliers;
    EXPECT_TRUE(epipolarInliers(a, b, EpipolarModel::Essential, 1.5 / 500.0, 0.999, &inliers, 1000, method));
    int good = 0, wrong = 0;
    for (size_t i = 0; i < a.size(); ++i) {
      if (is_outlier[i]) {
        ++total.outliers;
        if (!inliers[i]) ++total.caught;
      } else {
        ++good;
        if (!inliers[i]) ++wrong;
      }
    }
    total.good += good;
    total.wrongly_rejected += wrong;
    total.worst_rejected_percent = std::max(total.worst_rejected_percent, 100 * wrong / good);
  }
  return total;
}

TEST(EpipolarInliers, FindsInjectedOutliers) {
  const EpipolarCounts usac = epipolarOverSeeds(RobustMethod::Usac, 30);
  const EpipolarCounts ransac = epipolarOverSeeds(RobustMethod::Ransac, 30);
  std::printf("[ epipolar ] 30 seeds: USAC catches %.1f%% of outliers, rejects %.1f%% of good matches (worst %d%%); "
              "RANSAC %.1f%%, %.1f%% (worst %d%%)\n",
              100.0 * usac.caught / usac.outliers, 100.0 * usac.wrongly_rejected / usac.good,
              usac.worst_rejected_percent, 100.0 * ransac.caught / ransac.outliers,
              100.0 * ransac.wrongly_rejected / ransac.good, ransac.worst_rejected_percent);
  EXPECT_GE(usac.caught, 0.95 * usac.outliers);
  EXPECT_LE(usac.wrongly_rejected, 0.03 * usac.good);
  EXPECT_LE(usac.worst_rejected_percent, 10);
  // Plain RANSAC finds the outliers too, but its unrefined model throws away more good matches.
  EXPECT_GE(ransac.caught, 0.95 * ransac.outliers);
  EXPECT_LT(usac.wrongly_rejected, ransac.wrongly_rejected);
}

TEST(EpipolarInliers, TooFewPointsKeepsEverything) {
  std::vector<uchar> inliers;
  EXPECT_FALSE(epipolarInliers({{0, 0}, {1, 1}}, {{0, 0}, {1, 1}}, EpipolarModel::Essential, 0.01, 0.99, &inliers));
  EXPECT_EQ(inliers, (std::vector<uchar>{1, 1}));
}

TEST(OrbFeatures, SpreadOverTheImageAndFollowItThroughARotation) {
  const cv::Mat image = texture(640, 480, 17);
  const std::vector<OrbKeypoint> keypoints = detectOrb(image);
  ASSERT_GT(keypoints.size(), 800u);
  // Every grid cell gets keypoints, not just the strongest region (cells on the border lose
  // ORB's 31 px margin, so only the inner ones are compared).
  std::vector<int> per_cell(48, 0);
  for (const auto& k : keypoints) {
    ++per_cell[static_cast<size_t>(static_cast<int>(k.pixel.y / 80) * 8 + static_cast<int>(k.pixel.x / 80))];
  }
  int fewest = 1 << 30;
  for (int r = 1; r < 5; ++r) {
    for (int c = 1; c < 7; ++c) fewest = std::min(fewest, per_cell[static_cast<size_t>(r * 8 + c)]);
  }
  EXPECT_GT(fewest, 10);

  // The same image turned by 30 degrees: most keypoints are found again with a close descriptor.
  const cv::Point2f center(320.0f, 240.0f);
  const cv::Mat M = cv::getRotationMatrix2D(center, 30.0, 1.0);
  cv::Mat turned;
  cv::warpAffine(image, turned, M, image.size(), cv::INTER_LINEAR, cv::BORDER_REFLECT_101);
  const std::vector<OrbKeypoint> other = detectOrb(turned);
  int inner = 0, found = 0;
  for (const auto& k : keypoints) {
    if (cv::norm(k.pixel - center) > 150.0f) continue;
    ++inner;
    const auto row = [&](int r) {
      return static_cast<float>(M.at<double>(r, 0) * k.pixel.x + M.at<double>(r, 1) * k.pixel.y + M.at<double>(r, 2));
    };
    const cv::Point2f moved(row(0), row(1));
    for (const auto& o : other) {
      if (cv::norm(o.pixel - moved) < 2.0f && hammingDistance(o.descriptor, k.descriptor) <= 50) {
        ++found;
        break;
      }
    }
  }
  std::printf("[ orb ] %zu keypoints; after a 30 deg roll %d of %d central ones found again\n", keypoints.size(),
              found, inner);
  EXPECT_GT(found, inner / 2);
}

TEST(OrbFeatures, HammingDistanceCountsTheDifferentBits) {
  cv::RNG rng(7);
  for (int n = 0; n < 200; ++n) {
    Descriptor a, b;
    int want = 0;
    for (size_t i = 0; i < a.size(); ++i) {
      a[i] = static_cast<uint8_t>(rng.uniform(0, 256));
      b[i] = static_cast<uint8_t>(n == 0 ? ~a[i] : n == 1 ? a[i] : rng.uniform(0, 256));
      for (int bit = 0; bit < 8; ++bit) want += ((a[i] ^ b[i]) >> bit) & 1;
    }
    ASSERT_EQ(hammingDistance(a, b), want);
  }
}

}  // namespace
}  // namespace anchora
