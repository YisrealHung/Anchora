// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/calibration/mode.hpp"
#include "anchora/calibration/rig_io.hpp"
#include "anchora/depth/depth_image.hpp"
#include "anchora/depth/stereo.hpp"
#include "anchora/frontend/rig_tracker.hpp"
#include "anchora/io/rig_source.hpp"

#include <gtest/gtest.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>

namespace anchora {
namespace {

constexpr int kFine = 8;  // the scenes are drawn this much finer, so that a shift by 1/8 px is exact

cv::Mat scene(int seed) {
  cv::RNG rng(seed);
  cv::Mat fine(240 * kFine, 480 * kFine, CV_8U, cv::Scalar(120));
  for (int i = 0; i < 900; ++i) {
    const cv::Rect box(rng.uniform(0, 470) * kFine, rng.uniform(0, 230) * kFine, rng.uniform(4, 30) * kFine, rng.uniform(4, 30) * kFine);
    cv::rectangle(fine, box, cv::Scalar(rng.uniform(20, 200)), -1);
  }
  cv::GaussianBlur(fine, fine, {0, 0}, 0.5 * kFine);
  return fine;
}

// The 320 x 240 image that starts `shift` px (a multiple of 1/8) from the left of the scene.
cv::Mat view(const cv::Mat& fine, double shift, double gain = 1.0, double offset = 0.0) {
  cv::Mat out;
  cv::resize(fine(cv::Rect(cvRound(shift * kFine), 0, 320 * kFine, 240 * kFine)), out, {320, 240}, 0, 0, cv::INTER_AREA);
  out.convertTo(out, CV_8U, gain, offset);
  cv::Mat noise(out.size(), CV_16S), sum;
  cv::RNG rng(cvRound(shift * 100) + 1);
  rng.fill(noise, cv::RNG::NORMAL, 0, 1.5);
  cv::add(out, noise, sum, cv::noArray(), CV_16S);
  sum.convertTo(out, CV_8U);
  return out;
}

std::vector<cv::Point2f> corners(const cv::Mat& image) {
  std::vector<cv::Point2f> out;
  cv::goodFeaturesToTrack(image, out, 400, 0.01, 7);
  cv::cornerSubPix(image, out, {3, 3}, {-1, -1}, {cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 20, 0.01});
  return out;
}

StereoConfig config() {
  StereoConfig c;
  c.focal_baseline = 30.0;
  c.min_depth = 0.4;  // 75 px
  c.max_depth = 20.0;
  return c;
}

TEST(StereoMatcher, FindsTheDisparityWithoutABias) {
  const cv::Mat fine = scene(3), left = view(fine, 90);
  const std::vector<cv::Point2f> pixels = corners(left);
  for (double disparity : {2.0, 6.25, 10.375, 20.5, 33.75, 60.125}) {
    // The right camera is brighter.
    const std::vector<float> depths = StereoMatcher(config()).depths(left, view(fine, 90 + disparity, 1.15, 6), pixels);
    std::vector<double> errors;
    int wrong = 0, visible = 0;
    for (size_t i = 0; i < pixels.size(); ++i) {
      visible += pixels[i].x > disparity + 12;
      if (depths[i] <= 0.0f) continue;
      errors.push_back(30.0 / depths[i] - disparity);
      wrong += std::abs(errors.back()) > 1.0;
    }
    ASSERT_GT(errors.size(), 0.7 * visible) << disparity;
    std::nth_element(errors.begin(), errors.begin() + static_cast<long>(errors.size() / 2), errors.end());
    EXPECT_NEAR(errors[errors.size() / 2], 0.0, 0.03) << disparity;
    EXPECT_LE(wrong, static_cast<int>(errors.size()) / 100) << disparity;
  }
}

TEST(StereoMatcher, GivesNoDepthWhereItCannotKnow) {
  const cv::Mat fine = scene(4), left = view(fine, 40);
  const std::vector<cv::Point2f> pixels = corners(left);
  const auto found = [&](const cv::Mat& a, const cv::Mat& b, const std::vector<cv::Point2f>& at) {
    const std::vector<float> d = StereoMatcher(config()).depths(a, b, at);
    return std::count_if(d.begin(), d.end(), [](float z) { return z > 0.0f; });
  };
  EXPECT_LT(found(left, view(scene(5), 40), pixels), static_cast<long>(pixels.size()) / 20);  // another scene
  EXPECT_LT(found(left, view(fine, 40 + 100), pixels), static_cast<long>(pixels.size()) / 20);  // nearer than the range
  EXPECT_EQ(found(left, cv::Mat(), pixels), 0);
  std::vector<cv::Point2f> grid;
  for (int y = 20; y < 220; y += 10) {
    for (int x = 100; x < 300; x += 10) grid.emplace_back(static_cast<float>(x), static_cast<float>(y));
  }
  cv::Mat rows(240, 320, CV_8U), columns(240, 320, CV_8U);
  for (int y = 0; y < 240; ++y) {
    for (int x = 0; x < 320; ++x) {
      rows.at<uchar>(y, x) = cv::saturate_cast<uchar>(120 + 80 * std::sin(y * 0.6));      // the same everywhere on a row
      columns.at<uchar>(y, x) = cv::saturate_cast<uchar>(120 + 80 * std::sin(x * 0.6));  // repeats every 10 px
    }
  }
  EXPECT_EQ(found(rows, rows, grid), 0);
  EXPECT_EQ(found(columns, columns, grid), 0);
}

TEST(StereoMatcher, LeavesOutWhatTheRightCameraCannotSee) {
  // A near box in front of a wall hides the wall to its left from the right camera.
  const cv::Mat wall = scene(6), box = scene(7);
  const double far = 6.0, near = 30.0;
  cv::Mat left = view(wall, 90), right = view(wall, 90 + far);
  view(box, 90)(cv::Rect(150, 60, 90, 120)).copyTo(left(cv::Rect(150, 60, 90, 120)));
  view(box, 90)(cv::Rect(150, 60, 90, 120)).copyTo(right(cv::Rect(150 - static_cast<int>(near), 60, 90, 120)));
  const std::vector<cv::Point2f> pixels = corners(left);
  const std::vector<float> depths = StereoMatcher(config()).depths(left, right, pixels);
  int hidden = 0, hidden_found = 0, seen = 0, wrong = 0;
  for (size_t i = 0; i < pixels.size(); ++i) {
    const cv::Point2f& p = pixels[i];
    const bool row = p.y > 70 && p.y < 170;
    if (row && p.x > 150 - (near - far) + 6 && p.x < 150 - 6) {
      ++hidden;
      hidden_found += depths[i] > 0.0f;
    } else if (depths[i] > 0.0f && (p.x < 110 || (row && p.x > 160 && p.x < 230))) {
      ++seen;
      wrong += std::abs(30.0 / depths[i] - (p.x < 110 ? far : near)) > 1.0;
    }
  }
  ASSERT_GT(hidden, 5);
  EXPECT_LE(hidden_found, 1);
  EXPECT_GT(seen, 60);
  EXPECT_LE(wrong, 1);
}

constexpr const char* kYaml = R"(
version: 1
rig_name: two_pairs
cameras:
  front: {resolution: [320, 240], K: [300, 300, 159.5, 119.5], D: [0, 0, 0, 0, 0], T_rig_cam: [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]}
  back: {resolution: [320, 240], K: [300, 300, 159.5, 119.5], D: [0, 0, 0, 0, 0], T_rig_cam: [-1,0,0,0, 0,1,0,0, 0,0,-1,0, 0,0,0,1]}
rgbd_cameras: [front, back]
depth: {stereo_baseline: 0.1, range: [0.4, 8.0]}
)";

ResolveOptions rgbd() {
  ResolveOptions options;
  options.mode = Mode::Rgbd;
  return options;
}

TEST(StereoCalibration, GivesTheNoiseOfTheDepth) {
  const std::vector<RigCameraSetup> cameras = resolveRig(parseRig(emitRig(parseRig(kYaml))), {}, rgbd());
  ASSERT_EQ(cameras.size(), 2u);
  for (const RigCameraSetup& c : cameras) {
    const DepthCalibration& d = *c.calibration.depth;
    EXPECT_TRUE(d.stereo());
    EXPECT_EQ(d.stereo_baseline_m, 0.1);
    EXPECT_EQ(d.focal_px, 300.0);
    EXPECT_NEAR(d.noise_b, 0.3 / 30.0, 1e-12);
  }
  EXPECT_NEAR(rigGeometry(cameras).cameras[1].depth_noise_b, 0.01, 1e-12);
}

TEST(StereoCalibration, RefusesWhatCannotWork) {
  const auto with = [](const std::string& from, const std::string& to) {
    std::string text = kYaml;
    text.replace(text.find(from), from.size(), to);
    return text;
  };
  EXPECT_THROW(resolveRig(parseRig(with("D: [0, 0", "D: [0.1, 0")), {}, rgbd()), CalibrationError);  // not rectified
  EXPECT_THROW(parseRig(with("stereo_baseline: 0.1", "stereo_baseline: -0.1")), CalibrationError);
  EXPECT_THROW(parseRig(with("stereo_baseline: 0.1, ", "")), CalibrationError);  // neither baseline nor scale
}

TEST(StereoRig, EveryCameraGetsItsDepths) {
  const auto root = std::filesystem::temp_directory_path() / "anchora_stereo_rig";
  std::filesystem::remove_all(root);
  const double disparity[2] = {10.0, 20.0};  // 3 m and 1.5 m
  for (int c = 0; c < 2; ++c) {
    const auto dir = root / (c == 0 ? "front" : "back");
    std::filesystem::create_directories(dir);
    std::ofstream rgb(dir / "rgb.txt"), right(dir / "right.txt");
    const cv::Mat fine = scene(10 + c);
    for (int i = 0; i < 3; ++i) {
      const std::string n = std::to_string(i) + ".png";
      cv::imwrite((dir / ("l" + n)).string(), view(fine, 80 + i));
      cv::imwrite((dir / ("r" + n)).string(), view(fine, 80 + i + disparity[c]));
      rgb << "1.0" << i << " l" << n << "\n";
      right << "1.0" << i << " r" << n << "\n";
    }
  }
  const std::vector<RigCameraSetup> cameras = resolveRig(parseRig(kYaml), {}, rgbd());
  RigSource source(root.string(), {"front", "back"}, 0.005, {true, true});
  EXPECT_EQ(source.camera(1).framesWithDepth(), 3u);
  RigTracker tracker(FrontendConfig{}, cameras);
  std::vector<ImageFrame> images;
  int frames = 0;
  while (source.next(&images)) {
    ++frames;
    EXPECT_TRUE(images[0].depth.empty());
    const TrackedFrame f = tracker.track(images);
    int count[2] = {0, 0}, good[2] = {0, 0};
    for (const TrackedFeature& t : f.features) {
      const int c = cameraOfTrack(t.id);
      ++count[c];
      good[c] += t.depth_m > 0.0f && std::abs(30.0 / t.depth_m - disparity[c]) < 0.5;
    }
    for (int c = 0; c < 2; ++c) {
      EXPECT_GT(count[c], 50);
      EXPECT_GT(good[c], count[c] / 2);
    }
    ASSERT_EQ(f.other_cameras.size(), 1u);
    EXPECT_FALSE(f.right.empty());
    EXPECT_FALSE(f.other_cameras[0].right.empty());
    // The way of the landmarks: any pixel of a kept frame.
    const std::vector<double> again =
        DepthSampler(*cameras[1].calibration.depth).sample(f.other_cameras[0], corners(f.other_cameras[0].gray));
    std::vector<double> depths;
    std::copy_if(again.begin(), again.end(), std::back_inserter(depths), [](double z) { return z > 0.0; });
    ASSERT_GT(depths.size(), 50u);
    std::nth_element(depths.begin(), depths.begin() + static_cast<long>(depths.size() / 2), depths.end());
    EXPECT_NEAR(depths[depths.size() / 2], 1.5, 0.02);
  }
  EXPECT_EQ(frames, 3);
  std::filesystem::remove_all(root);
}

}  // namespace
}  // namespace anchora
