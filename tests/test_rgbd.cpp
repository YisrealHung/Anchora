// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/calibration/board.hpp"
#include "anchora/calibration/rgbd_check.hpp"
#include "anchora/camera/pinhole_distortion.hpp"
#include "anchora/depth/depth_image.hpp"
#include "anchora/optimization/window_optimizer.hpp"

#include <Eigen/Geometry>
#include <gtest/gtest.h>
#include <opencv2/imgproc.hpp>

#include <cstdio>
#include <random>

namespace anchora {
namespace {

CameraModelPtr pinhole(int w, int h, double f) {
  return std::make_shared<PinholeDistortion>(w, h, Eigen::Vector4d(f, f, (w - 1) / 2.0, (h - 1) / 2.0),
                                             std::vector<double>(5, 0.0));
}

DepthCalibration kinectLike() {
  DepthCalibration d;
  d.min_range = 0.5;
  d.max_range = 4.0;
  d.noise_a = 0.0012;
  d.noise_b = 0.0016;
  return d;
}

TEST(DepthSampler, RangeAndEdges) {
  const DepthSampler sampler(kinectLike());
  cv::Mat depth(20, 20, CV_32F, cv::Scalar(1.5f));
  depth.colRange(10, 20).setTo(3.0f);  // a depth edge at x = 10
  depth.at<float>(5, 5) = 0.0f;        // a hole
  EXPECT_FLOAT_EQ(static_cast<float>(sampler.sample(depth, {3.0f, 15.0f})), 1.5f);
  EXPECT_EQ(sampler.sample(depth, {9.4f, 15.0f}), 0.0);   // next to the edge: mixed
  EXPECT_EQ(sampler.sample(depth, {5.0f, 6.0f}), 0.0);    // next to the hole
  EXPECT_EQ(sampler.sample(depth, {0.0f, 0.0f}), 0.0);    // image border
  cv::Mat far(20, 20, CV_32F, cv::Scalar(5.0f));
  EXPECT_EQ(sampler.sample(far, {10.0f, 10.0f}), 0.0);    // beyond max_range
  EXPECT_NEAR(sampler.sigma(2.0), 0.0012 + 0.0016 * 4.0, 1e-12);
}

TEST(DepthToMeters, ConvertsUnits) {
  cv::Mat raw(2, 2, CV_16U, cv::Scalar(5000));
  raw.at<uint16_t>(0, 0) = 0;
  const cv::Mat m = depthToMeters(raw, 1.0 / 5000.0);
  EXPECT_FLOAT_EQ(m.at<float>(1, 1), 1.0f);
  EXPECT_FLOAT_EQ(m.at<float>(0, 0), 0.0f);
}

// Analytic depth of a scene seen by a pinhole camera: a wall at 2.5 m with a box (a
// fronto-parallel square) at 1.2 m in front of it, both in the color camera's frame.
double sceneDepth(const Eigen::Vector3d& origin, const Eigen::Vector3d& direction) {
  // Box: z = 1.2, x in [-0.2, 0.2], y in [-0.15, 0.15].
  const double t_box = (1.2 - origin.z()) / direction.z();
  const Eigen::Vector3d p = origin + t_box * direction;
  if (t_box > 0 && std::abs(p.x()) < 0.2 && std::abs(p.y()) < 0.15) return t_box;
  return (2.5 - origin.z()) / direction.z();
}

TEST(DepthRegistration, MovesDepthOntoTheColorGrid) {
  // Depth camera 2.5 cm to the left of the color camera, different resolution and focal.
  const auto color = pinhole(640, 480, 520.0);
  const auto depth_camera = pinhole(320, 240, 290.0);
  Pose color_from_depth;
  color_from_depth.t = Eigen::Vector3d(-0.025, 0.0, 0.0);  // X_color = X_depth - 0.025 x
  const Eigen::Vector3d depth_origin_in_color = color_from_depth.t;

  cv::Mat depth_image(240, 320, CV_32F);
  for (int v = 0; v < 240; ++v) {
    for (int u = 0; u < 320; ++u) {
      Eigen::Vector3d b;
      depth_camera->unproject(Eigen::Vector2d(u, v), &b);
      b /= b.z();
      // Rays in the depth frame; the scene is defined in the color frame (same rotation).
      const double t = sceneDepth(depth_origin_in_color, b);
      depth_image.at<float>(v, u) = static_cast<float>(t * b.z());
    }
  }
  const DepthRegistration registration(depth_camera, color, color_from_depth);
  const cv::Mat registered = registration.apply(depth_image);

  // Compare with the analytic color depth away from the box outline (where coverage and
  // occlusion legitimately differ).
  int compared = 0, wrong = 0;
  for (int v = 5; v < 475; v += 3) {
    for (int u = 5; u < 635; u += 3) {
      const float z = registered.at<float>(v, u);
      if (z == 0.0f) continue;
      Eigen::Vector3d b;
      color->unproject(Eigen::Vector2d(u, v), &b);
      b /= b.z();
      const double truth = sceneDepth(Eigen::Vector3d::Zero(), b);
      const Eigen::Vector3d p = truth * b;
      const bool near_outline = std::abs(std::abs(p.x()) - 0.2 * p.z() / 1.2) < 0.03 * p.z() ||
                                std::abs(std::abs(p.y()) - 0.15 * p.z() / 1.2) < 0.03 * p.z();
      if (near_outline) continue;
      ++compared;
      if (std::abs(z - truth) > 0.01 * truth) ++wrong;
    }
  }
  ASSERT_GT(compared, 5000);
  EXPECT_LT(wrong, compared / 200);  // < 0.5% (rounding to the nearest color pixel)

  // z-buffer: the box is in front of the wall, so around the box center only box depths
  // survive (the color grid is denser, so look at the 3x3 neighborhood).
  int box_pixels = 0;
  for (int dv = -1; dv <= 1; ++dv) {
    for (int du = -1; du <= 1; ++du) {
      const float z = registered.at<float>(240 + dv, 320 + du);
      if (z == 0.0f) continue;
      EXPECT_NEAR(z, 1.2f, 0.01f);
      ++box_pixels;
    }
  }
  EXPECT_GT(box_pixels, 0);
}

// A ChArUco board rendered at a known pose, with the matching depth image.
struct BoardScene {
  BoardConfig config;
  CameraModelPtr camera = pinhole(640, 480, 500.0);
  cv::Mat color;
  cv::Mat depth;
  double margin_m = 0.0;
  double distance_m = 0.0;  // camera to the board's origin (its outer corner)
};

BoardScene renderBoardScene() {
  BoardScene scene;
  const BoardDetector detector(scene.config);
  const int pps = 80, margin_px = 8;
  const cv::Mat flat = detector.render(pps, margin_px);
  const double s = scene.config.square_size;
  scene.margin_m = margin_px * s / pps;

  const Eigen::Matrix3d R = (Eigen::AngleAxisd(0.25, Eigen::Vector3d::UnitY()) *
                             Eigen::AngleAxisd(-0.15, Eigen::Vector3d::UnitX()))
                                .toRotationMatrix();
  const Eigen::Vector3d center(scene.config.squares_x * s / 2, scene.config.squares_y * s / 2, 0.0);
  const Eigen::Vector3d t = Eigen::Vector3d(0.02, -0.01, 0.8) - R * center;
  scene.distance_m = t.norm();
  const Eigen::Matrix3d K = (Eigen::Matrix3d() << 500, 0, 319.5, 0, 500, 239.5, 0, 0, 1).finished();
  // Render pixel (u, v) -> board meters -> image.
  Eigen::Matrix3d A;
  A << s / pps, 0, -margin_px * s / pps, 0, s / pps, -margin_px * s / pps, 0, 0, 1;
  Eigen::Matrix3d M;
  M << R.col(0), R.col(1), t;
  const Eigen::Matrix3d H = K * M * A;
  cv::Mat Hcv(3, 3, CV_64F);
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) Hcv.at<double>(r, c) = H(r, c);
  }
  cv::warpPerspective(flat, scene.color, Hcv, cv::Size(640, 480), cv::INTER_LINEAR, cv::BORDER_CONSTANT,
                      cv::Scalar(110));

  // Depth: the board plane within the printed sheet, a wall at 2 m elsewhere.
  scene.depth = cv::Mat(480, 640, CV_32F);
  const Eigen::Vector3d n = R.col(2);
  const double d = n.dot(t);
  const double x1 = scene.config.squares_x * s, y1 = scene.config.squares_y * s;
  for (int v = 0; v < 480; ++v) {
    for (int u = 0; u < 640; ++u) {
      const Eigen::Vector3d b = K.inverse() * Eigen::Vector3d(u, v, 1.0);
      const double lambda = d / n.dot(b);
      const Eigen::Vector3d on_board = R.transpose() * (lambda * b - t);
      const bool inside = on_board.x() > -scene.margin_m && on_board.x() < x1 + scene.margin_m &&
                          on_board.y() > -scene.margin_m && on_board.y() < y1 + scene.margin_m;
      scene.depth.at<float>(v, u) = static_cast<float>(inside ? lambda : 2.0);
    }
  }
  return scene;
}

RgbdBoardCheck checkScene(const BoardScene& scene, const cv::Mat& depth) {
  const BoardDetector detector(scene.config);
  BoardObservation observation;
  EXPECT_TRUE(detector.detect(scene.color, &observation));
  const DepthSampler sampler(kinectLike());
  return checkRgbdBoard(*scene.camera, scene.config, observation, depth, [&](double z) { return sampler.sigma(z); },
                        scene.margin_m);
}

TEST(RgbdBoardCheck, ConsistentDepthPasses) {
  const BoardScene scene = renderBoardScene();
  const RgbdBoardCheck c = checkScene(scene, scene.depth);
  ASSERT_TRUE(c.ok);
  EXPECT_NEAR(c.distance_m, scene.distance_m, 0.005);
  EXPECT_NEAR(c.scale_ratio, 1.0, 0.003);
  EXPECT_LT(std::abs(c.bias_m), 0.001);
  EXPECT_TRUE(c.offset_observable);
  EXPECT_EQ(c.offset, cv::Point(0, 0));
  EXPECT_TRUE(summarizeRgbdChecks({c}).findings.empty());
}

TEST(RgbdBoardCheck, DetectsAWrongDepthScale) {
  const BoardScene scene = renderBoardScene();
  const RgbdBoardCheck c = checkScene(scene, scene.depth * 1.05);
  ASSERT_TRUE(c.ok);
  EXPECT_NEAR(c.scale_ratio, 1.05, 0.003);
  const RgbdCheckSummary summary = summarizeRgbdChecks({c});
  ASSERT_FALSE(summary.findings.empty());
  EXPECT_EQ(summary.findings.front().rfind("depth scale off by", 0), 0u) << summary.findings.front();
}

TEST(RgbdBoardCheck, DetectsADepthToColorOffset) {
  const BoardScene scene = renderBoardScene();
  // The depth image content sits 4 px to the right of where the color image has it.
  cv::Mat shifted(scene.depth.size(), CV_32F, cv::Scalar(2.0f));
  scene.depth(cv::Rect(0, 0, 636, 480)).copyTo(shifted(cv::Rect(4, 0, 636, 480)));
  const RgbdBoardCheck c = checkScene(scene, shifted);
  ASSERT_TRUE(c.ok);
  EXPECT_TRUE(c.offset_observable);
  EXPECT_EQ(c.offset, cv::Point(4, 0));
}

TEST(WindowOptimizer, DepthFactorsMakeTheWindowMetric) {
  // Two keyframes, only the first fixed: without depth the scale of the second is free;
  // with depth residuals the optimization recovers the true (metric) baseline.
  std::mt19937 rng(9);
  std::uniform_real_distribution<double> u(-1, 1), z(1.5, 3.5);
  std::deque<Keyframe> keyframes(2);
  keyframes[0].index = 0;
  keyframes[1].index = 1;
  keyframes[1].cam_from_world.t = Eigen::Vector3d(-0.3, 0.0, 0.0);  // true baseline 0.3 m
  std::unordered_map<int64_t, MapPoint> map;
  for (int64_t id = 0; id < 150; ++id) {
    const double depth = z(rng);
    const Eigen::Vector3d X(u(rng) * depth * 0.5, u(rng) * depth * 0.4, depth);
    MapPoint p;
    p.position = X * 0.7;  // a map at the wrong scale, as a monocular start would give
    map[id] = p;
    for (auto& kf : keyframes) {
      const Eigen::Vector3d c = kf.cam_from_world.apply(X);
      kf.observations[id] = c.head<2>() / c.z();
      kf.depths[id] = c.z();
    }
  }
  keyframes[1].cam_from_world.t *= 0.7;  // same wrong scale for the pose

  BaConfig config;
  config.use_depth = true;
  config.max_iterations = 50;
  config.depth_noise_a = 0.0012;
  config.depth_noise_b = 0.0016;
  WindowOptimizer optimizer(config, 500.0);
  optimizer.optimize(keyframes, map, {0});
  EXPECT_NEAR(keyframes[1].cam_from_world.t.x(), -0.3, 1e-4);
}

}  // namespace
}  // namespace anchora
