// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/camera/pinhole_distortion.hpp"
#include "anchora/frontend/orb_tracker.hpp"

#include <Eigen/Geometry>
#include <gtest/gtest.h>
#include <opencv2/imgproc.hpp>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>

namespace anchora {
namespace {

constexpr int64_t kFrameNs = 33'000'000;

cv::Mat texture(int width, int height, uint64_t seed) {
  cv::Mat noise(height, width, CV_8U);
  cv::RNG rng(seed);
  rng.fill(noise, cv::RNG::UNIFORM, 0, 256);
  cv::Mat smooth;
  cv::GaussianBlur(noise, smooth, cv::Size(0, 0), 2.0);
  cv::normalize(smooth, smooth, 0, 255, cv::NORM_MINMAX);
  return smooth;
}

// The scene moved by (dx, dy), with some sensor noise.
cv::Mat view(const cv::Mat& scene, double dx, double dy, uint64_t seed) {
  const cv::Mat m = (cv::Mat_<double>(2, 3) << 1, 0, dx, 0, 1, dy);
  cv::Mat out, noise(scene.size(), CV_32F);
  cv::warpAffine(scene, out, m, scene.size(), cv::INTER_LINEAR, cv::BORDER_REFLECT_101);
  cv::RNG rng(seed);
  rng.fill(noise, cv::RNG::NORMAL, 0.0, 2.0);
  out.convertTo(out, CV_32F);
  out += noise;
  out.convertTo(out, CV_8U);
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

FrontendConfig orbConfig() {
  FrontendConfig c = rgbdFrontendConfig();
  c.tracker = "orb";
  return c;
}

TEST(OrbTracker, HammingDistanceCountsTheDifferentBits) {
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

TEST(OrbTracker, IsChosenByNameAndOpticalFlowIsTheDefault) {
  EXPECT_EQ(FrontendConfig{}.tracker, "klt");
  EXPECT_NE(dynamic_cast<CpuKltTracker*>(makeFeatureTracker(rgbdFrontendConfig(), pinhole()).get()), nullptr);
  EXPECT_NE(dynamic_cast<OrbTracker*>(makeFeatureTracker(orbConfig(), pinhole()).get()), nullptr);

  const auto path = std::filesystem::temp_directory_path() / "anchora_test_tracker.yaml";
  const auto load = [&](const std::string& text) {
    std::ofstream(path) << text;
    return loadFrontendConfig(path.string());
  };
  EXPECT_EQ(load("tracker: orb\norb_features: 700\n").tracker, "orb");
  EXPECT_EQ(load("tracker: orb\norb_features: 700\n").orb_features, 700);
  EXPECT_THROW(load("tracker: sift\n"), std::runtime_error);
  EXPECT_THROW(load("orb_max_ratio: 1.5\n"), std::runtime_error);
  std::filesystem::remove(path);
}

TEST(OrbTracker, ParallelDetectionSpreadsTheFeaturesLikeTheOther) {
  const cv::Mat image = texture(640, 480, 1);
  const auto parallel = detectOrbParallel(image), plain = detectOrb(image);
  EXPECT_NEAR(static_cast<double>(parallel.size()), static_cast<double>(plain.size()), 0.05 * plain.size());
  std::set<std::pair<int, int>> cells;
  int same = 0;
  for (const OrbKeypoint& p : parallel) {
    cells.insert({static_cast<int>(p.pixel.x) / 80, static_cast<int>(p.pixel.y) / 80});
    for (const OrbKeypoint& q : plain) {
      if (cv::norm(p.pixel - q.pixel) <= 2.0 && std::abs(p.octave - q.octave) <= 1 &&
          hammingDistance(p.descriptor, q.descriptor) <= 50) {
        ++same;
        break;
      }
    }
  }
  std::printf("[ orb      ] %.0f%% of the parallel keypoints are also found by cv::ORB\n", 100.0 * same / parallel.size());
  EXPECT_EQ(cells.size(), 48u);
  EXPECT_GT(same, 0.7 * static_cast<double>(parallel.size()));
  EXPECT_TRUE(detectOrbParallel(cv::Mat()).empty());
  EXPECT_TRUE(detectOrbParallel(cv::Mat(480, 640, CV_8U, cv::Scalar(90))).empty());
  EXPECT_NO_THROW(detectOrbParallel(texture(70, 50, 2)));
}

TEST(OrbTracker, KeepingTheKeypointsDoesNotChangeTheTracks) {
  const cv::Mat scene = texture(640, 480, 3);
  for (const FrontendConfig& config : {rgbdFrontendConfig(), orbConfig()}) {
    const auto plain = makeFeatureTracker(config, pinhole()), keeping = makeFeatureTracker(config, pinhole());
    keeping->setKeepKeypoints(true);
    std::map<int64_t, Descriptor> before;
    for (int i = 0; i < 4; ++i) {
      ImageFrame image;
      image.timestamp_ns = i * kFrameNs;
      image.image = view(scene, 7.0 * i, -4.0 * i, static_cast<uint64_t>(i + 1));
      const TrackedFrame a = plain->track(image), b = keeping->track(image);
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
      if (i > 0) EXPECT_GT(compared, 100);
      EXPECT_GE(same, 0.95 * compared);
      before = now;
    }
  }
}

TEST(OrbTracker, KeepsIdsAndPlaces) {
  const cv::Mat scene = texture(640, 480, 3);
  OrbTracker tracker(orbConfig(), pinhole());
  auto before = byId(tracker.track({0, view(scene, 0, 0, 1)}));
  ASSERT_GT(before.size(), 300u);
  for (int i = 1; i < 6; ++i) {
    const TrackedFrame f = tracker.track({i * kFrameNs, view(scene, 7.0 * i, -4.0 * i, static_cast<uint64_t>(i + 1))});
    EXPECT_GT(f.stats.tracked, 0.5 * f.stats.previous);
    const auto after = byId(f);
    EXPECT_EQ(after.size(), f.features.size());  // no id twice
    int followed = 0, right = 0;
    for (const auto& [id, p] : after) {
      const auto it = before.find(id);
      if (it == before.end()) continue;
      ++followed;
      right += cv::norm(p - it->second - cv::Point2f(7.0f, -4.0f)) < 3.0 ? 1 : 0;
    }
    EXPECT_GT(right, 0.97 * followed);
    before = after;
  }
}

// What optical flow cannot do: a track goes on after images that show nothing.
TEST(OrbTracker, FindsTracksAgainAfterSomeFrames) {
  const cv::Mat scene = texture(640, 480, 4), nothing(480, 640, CV_8U, cv::Scalar(90));
  const auto returning = [&](IFeatureTracker& tracker, int gap) {
    int64_t t = 0;
    const auto before = byId(tracker.track({t, view(scene, 0, 0, 1)}));
    for (int i = 0; i < gap; ++i) {
      t += kFrameNs;
      EXPECT_LT(tracker.track({t, nothing}).features.size(), 10u);
    }
    int same = 0;
    for (const auto& [id, p] : byId(tracker.track({t + kFrameNs, view(scene, 10, 5, 2)}))) {
      const auto it = before.find(id);
      if (it == before.end()) continue;
      EXPECT_LT(cv::norm(p - it->second - cv::Point2f(10.0f, 5.0f)), 6.0);
      ++same;
    }
    return static_cast<double>(same) / static_cast<double>(before.size());
  };
  const FrontendConfig config = orbConfig();
  OrbTracker orb(config, pinhole()), late(config, pinhole());
  CpuKltTracker klt(rgbdFrontendConfig(), pinhole());
  EXPECT_GT(returning(orb, 5), 0.5);
  EXPECT_EQ(returning(late, config.orb_memory_frames + 1), 0.0);
  EXPECT_LT(returning(klt, 5), 0.05);
}

TEST(OrbTracker, TheRotationPriorFindsTracksUnderLargeMotion) {
  // 0.25 rad in one frame: about 125 px, three times the search radius.
  const cv::Mat scene = texture(640, 480, 5);
  const Eigen::Vector3d turn(0.0, 0.25, 0.0);
  const Eigen::Matrix3d R = Eigen::AngleAxisd(-turn.y(), Eigen::Vector3d::UnitY()).toRotationMatrix();
  Eigen::Matrix3d K;
  K << 500, 0, 319.5, 0, 500, 239.5, 0, 0, 1;
  const Eigen::Matrix3d H = K * R * K.inverse();
  const cv::Matx33d Hcv(H(0, 0), H(0, 1), H(0, 2), H(1, 0), H(1, 1), H(1, 2), H(2, 0), H(2, 1), H(2, 2));
  cv::Mat turned;
  cv::warpPerspective(scene, turned, Hcv, scene.size());
  const auto share = [&](bool prior) {
    OrbTracker tracker(orbConfig(), pinhole());
    const TrackedFrame first = tracker.track({0, scene});
    if (prior) tracker.setMotionPrior({turn / (static_cast<double>(kFrameNs) * 1e-9), true});
    const auto after = byId(tracker.track({kFrameNs, turned}));
    int visible = 0, right = 0;
    for (const auto& f : first.features) {
      const Eigen::Vector3d p = H * Eigen::Vector3d(f.pixel.x, f.pixel.y, 1.0);
      const cv::Point2f want(static_cast<float>(p.x() / p.z()), static_cast<float>(p.y() / p.z()));
      if (want.x < 40 || want.y < 40 || want.x > 600 || want.y > 440) continue;
      ++visible;
      const auto it = after.find(f.id);
      right += it != after.end() && cv::norm(it->second - want) < 5.0 ? 1 : 0;
    }
    return static_cast<double>(right) / visible;
  };
  EXPECT_GT(share(true), 0.4);
  EXPECT_LT(share(false), 0.05);
}

TEST(OrbTracker, FollowsNothingInNoise) {
  // The descriptors of noise do not agree from one image to the next: no false tracks, and no blind check needed.
  OrbTracker tracker(orbConfig(), pinhole());
  const cv::Mat dark(480, 640, CV_8U, cv::Scalar(2));
  for (int i = 0; i < 10; ++i) {
    EXPECT_LT(tracker.track({i * kFrameNs, view(dark, 0, 0, static_cast<uint64_t>(i + 1))}).stats.tracked, 10);
  }
  // Strong enough for corners.
  OrbTracker loud(orbConfig(), pinhole());
  int tracked = 0, previous = 0;
  for (int i = 0; i < 10; ++i) {
    cv::Mat noise(480, 640, CV_8U);
    cv::RNG rng(static_cast<uint64_t>(50 + i));
    rng.fill(noise, cv::RNG::NORMAL, 100.0, 20.0);
    const TrackerStats s = loud.track({i * kFrameNs, noise}).stats;
    tracked += s.tracked;
    previous += s.previous;
  }
  EXPECT_LT(tracked, 0.03 * previous);
}

TEST(OrbTracker, DoesNotAliasTheCallersBufferAndForgetsOnReset) {
  cv::Mat image = texture(640, 480, 6);
  OrbTracker tracker(orbConfig(), pinhole());
  const TrackedFrame first = tracker.track({0, image});
  EXPECT_NE(first.gray.data, image.data);
  int64_t last = -1;
  for (const auto& f : first.features) last = std::max(last, f.id);
  tracker.reset();
  for (const auto& f : tracker.track({kFrameNs, image}).features) EXPECT_GT(f.id, last);
}

}  // namespace
}  // namespace anchora
