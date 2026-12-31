// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
// Several synchronized RGB-D cameras (docs/design/17_multi_rgbd.md).
#include "rig_scene.hpp"

#include "anchora/calibration/rig_io.hpp"
#include "anchora/camera/pinhole_distortion.hpp"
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

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <set>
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

// A box whose four walls are textured, rendered (image and depth) for every camera of a rig, with ideal
// tracks of points on the walls.
class TexturedBox {
 public:
  explicit TexturedBox(const RigGeometry& rig) : rig_(rig), track_(rig.cameras.size()) {
    cv::RNG rng(77);
    for (cv::Mat& wall : walls_) {
      cv::Mat noise(static_cast<int>(2 * kY * kScale), static_cast<int>(2 * kX * kScale), CV_8U);
      rng.fill(noise, cv::RNG::UNIFORM, 0, 256);
      cv::GaussianBlur(noise, wall, cv::Size(0, 0), 2.0);
      cv::normalize(wall, wall, 0, 255, cv::NORM_MINMAX);
    }
    std::mt19937 points(3);
    std::uniform_real_distribution<double> along(-1.0, 1.0);
    for (int i = 0; i < 9000; ++i) {
      const double a = along(points), y = 0.95 * kY * along(points);
      if (i % 3 == 0) {
        points_.emplace_back(i % 2 ? kX : -kX, y, kZ * a);
      } else {
        points_.emplace_back(kX * a, y, i % 2 ? kZ : -kZ);
      }
    }
    for (auto& t : track_) t.assign(points_.size(), -1);
  }

  // The walls ahead and behind look the same every 4 m.
  void repeatEvery4m() {
    const int period = static_cast<int>(4.0 * kScale);
    for (size_t w : {0u, 1u}) {
      for (int x = period; x < walls_[w].cols; x += period) {
        const int width = std::min(period, walls_[w].cols - x);
        walls_[w].colRange(0, width).copyTo(walls_[w].colRange(x, x + width));
      }
    }
  }

  std::vector<RigImaging> imaging() const {
    std::vector<RigImaging> out;
    for (const RigCamera& c : rig_.cameras) {
      DepthCalibration depth;
      depth.max_range = 9.0;
      depth.noise_a = c.depth_noise_a;
      depth.noise_b = c.depth_noise_b;
      out.push_back({std::make_shared<PinholeDistortion>(640, 480, Eigen::Vector4d(c.focal_px, c.focal_px, 320.0, 240.0),
                                                         std::vector<double>{0.0, 0.0, 0.0, 0.0, 0.0}),
                     depth});
    }
    return out;
  }

  // `blank(camera)`: it sees a white wall. `tracks`: false if the front end lost everything.
  TrackedFrame frame(const StampedPose& pose, const std::function<bool(int)>& blank, bool tracks = true) {
    TrackedFrame f;
    f.timestamp_ns = pose.timestamp_ns;
    for (size_t c = 0; c < rig_.cameras.size(); ++c) {
      const Pose cam = rig_.camFromWorld(static_cast<int>(c), camFromWorld(pose));
      const double focal = rig_.cameras[c].focal_px;
      CameraImages images;
      render(cam, focal, blank(static_cast<int>(c)), &images);
      if (c == 0) {
        f.gray = images.gray;
        f.depth_m = images.depth_m;
      } else {
        f.other_cameras.push_back(images);
      }
      std::normal_distribution<double> noise(0.0, 0.3 / focal);
      for (size_t k = 0; k < points_.size(); ++k) {
        const Eigen::Vector3d X = cam.apply(points_[k]);
        const double nx = X.x() / X.z() + noise(rng_), ny = X.y() / X.z() + noise(rng_);
        if (!tracks || blank(static_cast<int>(c)) || X.z() < 0.5 || std::abs(nx) > 0.6 || std::abs(ny) > 0.44) {
          track_[c][k] = -1;
          continue;
        }
        if (track_[c][k] < 0) track_[c][k] = next_id_++;
        TrackedFeature t;
        t.id = rigTrackId(static_cast<int>(c), track_[c][k]);
        t.normalized = {static_cast<float>(nx), static_cast<float>(ny)};
        t.pixel = {static_cast<float>(nx * focal + 320.0), static_cast<float>(ny * focal + 240.0)};
        t.has_normalized = true;
        std::normal_distribution<double> depth_noise(0.0, 0.0012 + 0.0016 * X.z() * X.z());
        t.depth_m = static_cast<float>(X.z() + depth_noise(rng_));
        f.features.push_back(t);
      }
    }
    return f;
  }

 private:
  void render(const Pose& cam, double focal, bool blank, CameraImages* out) const {
    out->gray = cv::Mat(480, 640, CV_8U, cv::Scalar(200));
    out->depth_m = cv::Mat(480, 640, CV_32F, cv::Scalar(0));
    const Eigen::Matrix3d R = cam.R.transpose();
    const Eigen::Vector3d at = cam.centerInA();
    for (int v = 0; v < 480; ++v) {
      for (int u = 0; u < 640; ++u) {
        const Eigen::Vector3d ray = R * Eigen::Vector3d((u - 320.0) / focal, (v - 240.0) / focal, 1.0);
        const auto reach = [&](int axis, double half) {
          return std::abs(ray[axis]) < 1e-9 ? 1e9 : ((ray[axis] > 0 ? half : -half) - at[axis]) / ray[axis];
        };
        const double tx = reach(0, kX), ty = reach(1, kY), tz = reach(2, kZ), t = std::min({tx, ty, tz});
        out->depth_m.at<float>(v, u) = static_cast<float>(t);
        if (blank || t == ty) continue;  // floor and ceiling are plain
        const Eigen::Vector3d p = at + t * ray;
        const cv::Mat& wall = walls_[t == tz ? (ray.z() > 0 ? 0 : 1) : (ray.x() > 0 ? 2 : 3)];
        const double x = ((t == tz ? p.x() : p.z()) + kX) * kScale, y = (p.y() + kY) * kScale;
        const int x0 = std::clamp(static_cast<int>(x), 0, wall.cols - 2), y0 = std::clamp(static_cast<int>(y), 0, wall.rows - 2);
        const double fx = x - x0, fy = y - y0;
        out->gray.at<uchar>(v, u) = cv::saturate_cast<uchar>(
            (1 - fy) * ((1 - fx) * wall.at<uchar>(y0, x0) + fx * wall.at<uchar>(y0, x0 + 1)) +
            fy * ((1 - fx) * wall.at<uchar>(y0 + 1, x0) + fx * wall.at<uchar>(y0 + 1, x0 + 1)));
      }
    }
  }

  static constexpr double kX = 6.0, kY = 1.6, kZ = 3.0, kScale = 256.0;
  RigGeometry rig_;
  cv::Mat walls_[4];  // ahead (+z), behind, right (+x), left
  std::vector<Eigen::Vector3d> points_;
  std::vector<std::vector<int64_t>> track_;
  int64_t next_id_ = 0;
  std::mt19937 rng_{5};
};

struct BoxRun {
  int lost = 0, relocalized = 0, loops = 0, last_segment = 0;
  double end_error_m = 0.0;  // with the first pose as the origin
  double odom_end_error_m = 0.0;                      // the same for the continuous pose
  double largest_step_m = 0.0, largest_odom_step_m = 0.0;  // error of the motion between two images
  int unknown_motion = 0;    // poses whose continuous one is not connected to the one before
  int merged = 0;            // points found again under a new track
  int seen_by_both = 0;      // landmarks observed by the front and the back camera
};

// What the trackers do with setKeepKeypoints.
void describe(TrackedFrame* frame) {
  for (size_t c = 0; c <= frame->other_cameras.size(); ++c) {
    std::vector<cv::Point2f> pixels;
    std::vector<TrackedFeature*> features;
    for (TrackedFeature& f : frame->features) {
      if (cameraOfTrack(f.id) != static_cast<int>(c)) continue;
      pixels.push_back(f.pixel);
      features.push_back(&f);
    }
    std::vector<bool> ok;
    auto& keypoints = c == 0 ? frame->keypoints : frame->other_cameras[c - 1].keypoints;
    auto& normalized = c == 0 ? frame->keypoints_normalized : frame->other_cameras[c - 1].keypoints_normalized;
    keypoints = describeAt(c == 0 ? frame->gray : frame->other_cameras[c - 1].gray, pixels, &ok);
    normalized.assign(pixels.size(), {NAN, NAN});
    for (size_t i = 0; i < pixels.size(); ++i) {
      if (!ok[i]) continue;
      normalized[i] = features[i]->normalized;
      features[i]->keypoint = static_cast<int>(i);
    }
  }
}

BoxRun runBox(OdometryConfig config, bool rig_landmarks, int frames, const std::function<StampedPose(double)>& path,
              const std::function<bool(int)>& blank, bool repeat = false, int gap_at = -1) {
  config.synchronous_ba = true;
  config.reuse_mode = "anchor";
  config.rig_landmarks = rig_landmarks;
  const RigGeometry rig = firstOf(fourCameras(), 2);
  TexturedBox box(rig);
  if (repeat) box.repeatEvery4m();
  const std::vector<RigImaging> imaging = box.imaging();
  MonocularOdometry odometry(config, InitializerConfig{}, rig.cameras[0].focal_px);
  odometry.enableDepth(imaging[0].depth);
  odometry.setCamera(imaging[0].camera);
  odometry.setRig(rig, imaging);
  BoxRun out;
  int segment = -1;
  std::optional<Pose> first, first_truth, first_odom, last, last_truth, last_odom;
  for (int i = 0; i < frames; ++i) {
    const StampedPose truth = path(i / 30.0);
    TrackedFrame frame = box.frame(truth, blank, gap_at < 0 || i < gap_at || i >= gap_at + 5);
    if (odometry.usesLocalMap()) describe(&frame);
    const OdometryResult r = odometry.process(frame);
    out.merged += r.local_merged;
    out.lost += r.event == OdometryEvent::TrackingLost ? 1 : 0;
    out.relocalized += r.event == OdometryEvent::Relocalized ? 1 : 0;
    out.loops += r.loop_closed ? 1 : 0;
    out.last_segment = r.segment;
    if (!r.has_pose) continue;
    const Pose now = camFromWorld(truth);
    if (!first) {
      first = r.cam_from_world;
      first_truth = now;
      first_odom = r.cam_from_odom;
    }
    const auto moved = [](const Pose& from, const Pose& to) { return Eigen::Vector3d(from.apply(to.centerInA())); };
    out.end_error_m = (moved(*first, r.cam_from_world) - moved(*first_truth, now)).norm();
    out.odom_end_error_m = (moved(*first_odom, r.cam_from_odom) - moved(*first_truth, now)).norm();
    if (last && r.segment == segment) {
      const Eigen::Vector3d step = moved(*last_truth, now);
      out.largest_step_m = std::max(out.largest_step_m, (moved(*last, r.cam_from_world) - step).norm());
      out.largest_odom_step_m = std::max(out.largest_odom_step_m, (moved(*last_odom, r.cam_from_odom) - step).norm());
    }
    out.unknown_motion += r.continuous ? 0 : 1;
    last = r.cam_from_world, last_truth = now, last_odom = r.cam_from_odom, segment = r.segment;
  }
  odometry.finishOptimization();
  std::map<int64_t, std::set<int>> cameras;
  for (const auto& [keyframe, observations] : odometry.storedObservations()) {
    for (const KeyframeObservation& o : observations) {
      if (o.point >= int64_t{1} << 40 && o.point < int64_t{1} << kTrackCameraShift) cameras[o.point].insert(o.camera);
    }
  }
  for (const auto& entry : cameras) out.seen_by_both += entry.second.size() > 1 ? 1 : 0;
  return out;
}

StampedPose standAt(double s, const Eigen::Vector3d& p, double yaw) {
  StampedPose out;
  out.timestamp_ns = 1'000'000'000LL + std::llround(s * 1e9);
  out.p = p;
  out.R = Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitY()).toRotationMatrix();
  return out;
}

const auto kFrontBlank = [](int camera) { return camera == 0; };

TEST(RigLandmarks, TheBackCameraRelocalizesWhenTheFrontSeesAWhiteWall) {
  const auto path = [](double s) { return standAt(s, {-1.0 + 0.5 * s, 0.03 * std::sin(1.1 * s), 0.0}, 0.0); };
  const BoxRun all = runBox({}, true, 160, path, kFrontBlank, false, 100);
  const BoxRun first = runBox({}, false, 160, path, kFrontBlank, false, 100);
  std::printf("[ rig ] gap: relocalized %d, segment %d, end error %.4f m; only the first camera: %d, %d\n",
              all.relocalized, all.last_segment, all.end_error_m, first.relocalized, first.last_segment);
  EXPECT_EQ(all.lost, 1);
  EXPECT_EQ(all.relocalized, 1);
  EXPECT_EQ(all.last_segment, 0);
  EXPECT_LT(all.end_error_m, 0.03);
  EXPECT_EQ(first.relocalized, 0);
}

TEST(RigLandmarks, TheBackCameraFindsLoopsWhenTheFrontSeesAWhiteWall) {
  // Along a wall that repeats itself, without the check against the drift: a loop there is wrong, but it
  // shows that the back camera alone finds the place.
  const auto path = [](double s) {
    return standAt(s, {-2.0 + std::min(0.5 * s, 4.0), 0.03 * std::sin(1.1 * s), 0.0}, 0.0);
  };
  OdometryConfig config;
  config.loop_min_gap = 15;
  config.loop_max_drift_chi2 = 0.0;
  config.loop_noise_ratio = 0.0;
  const BoxRun all = runBox(config, true, 290, path, kFrontBlank, true);
  const BoxRun first = runBox(config, false, 290, path, kFrontBlank, true);
  config.loop_max_drift_chi2 = OdometryConfig{}.loop_max_drift_chi2;
  config.loop_noise_ratio = OdometryConfig{}.loop_noise_ratio;
  const BoxRun checked = runBox(config, true, 290, path, kFrontBlank, true);
  std::printf("[ rig ] lookalike place behind: %d loops, only the first camera %d, with the drift check %d (end "
              "error %.3f m)\n", all.loops, first.loops, checked.loops, checked.end_error_m);
  EXPECT_GT(all.loops, 0);
  EXPECT_EQ(first.loops, 0);
  EXPECT_EQ(checked.loops, 0);
  EXPECT_LT(checked.end_error_m, 0.05);
}

TEST(ContinuousPose, DoesNotJumpWithTheMap) {
  // The wrong loops of the test above, on purpose: they move the map by meters.
  const auto path = [](double s) {
    return standAt(s, {-2.0 + std::min(0.5 * s, 4.0), 0.03 * std::sin(1.1 * s), 0.0}, 0.0);
  };
  OdometryConfig config;
  config.loop_min_gap = 15;
  config.loop_max_drift_chi2 = 0.0;
  config.loop_noise_ratio = 0.0;
  const BoxRun r = runBox(config, true, 290, path, [](int) { return false; }, true);
  std::printf("[ odom ] %d loops: largest step error %.3f m, continuous %.4f m; at the end %.3f m, continuous %.3f m\n",
              r.loops, r.largest_step_m, r.largest_odom_step_m, r.end_error_m, r.odom_end_error_m);
  EXPECT_GT(r.loops, 0);
  EXPECT_GT(r.largest_step_m, 0.5);
  EXPECT_LT(r.largest_odom_step_m, 0.02);
  EXPECT_LT(r.odom_end_error_m, 0.05);
  EXPECT_EQ(r.unknown_motion, 1);  // the first
}

TEST(ContinuousPose, KnowsTheMotionOfAGapOnlyIfTheMapIsFoundAgain) {
  const auto path = [](double s) { return standAt(s, {-1.0 + 0.5 * s, 0.03 * std::sin(1.1 * s), 0.0}, 0.0); };
  const BoxRun found = runBox({}, true, 160, path, kFrontBlank, false, 100);
  const BoxRun lost = runBox({}, false, 160, path, kFrontBlank, false, 100);  // as in the test of the relocalization
  EXPECT_EQ(found.relocalized, 1);
  EXPECT_EQ(found.unknown_motion, 1);
  EXPECT_LT(found.odom_end_error_m, 0.03);
  EXPECT_EQ(lost.last_segment, 1);
  EXPECT_EQ(lost.unknown_motion, 2);
  EXPECT_LT(lost.odom_end_error_m, 0.20);  // at 0.5 m/s, 5 images without tracks and 5 that try to relocalize
}

TEST(RigLandmarks, TheBackCameraRecognizesWhatTheFrontSawOnTheWayThere) {
  // Sideways past the wall ahead, half a turn, and back: now the back camera sees that wall.
  const auto path = [](double s) {
    const double x = s < 3.0 ? 0.5 * s : s < 6.0 ? 1.5 : 1.5 - 0.5 * (s - 6.0);
    return standAt(s, {x, 0.02 * std::sin(1.1 * s), 0.0}, M_PI * std::clamp((s - 3.0) / 3.0, 0.0, 1.0));
  };
  const auto none = [](int) { return false; };
  const BoxRun all = runBox({}, true, 270, path, none);
  const BoxRun first = runBox({}, false, 270, path, none);
  std::printf("[ rig ] way back: %d landmarks seen by both cameras (only the first camera: %d), end error %.4f m "
              "(%.4f m)\n", all.seen_by_both, first.seen_by_both, all.end_error_m, first.end_error_m);
  EXPECT_EQ(all.lost, 0);
  EXPECT_GT(all.seen_by_both, 100);
  EXPECT_EQ(first.seen_by_both, 0);
  EXPECT_LT(all.end_error_m, 0.02);
}

TEST(RigLocalMap, EveryCameraFindsItsPointsAgain) {
  // Sideways and back, without ORB landmarks and loops: only the local map can tell that a point is an old one.
  const auto path = [](double s) { return standAt(s, {s < 3.0 ? 0.6 * s : 1.8 - 0.6 * (s - 3.0), 0.03 * std::sin(1.1 * s), 0.0}, 0.0); };
  const auto run = [&](bool on, const std::function<bool(int)>& blank) {
    OdometryConfig config;
    config.loop_closure = config.global_ba = false;
    config.ba.fast_solver = true;
    config.fixed_older_keyframes = config.local_map_matching = on;
    return runBox(config, false, 180, path, blank);
  };
  const auto none = [](int) { return false; };
  const auto back_blank = [](int camera) { return camera == 1; };
  const BoxRun off = run(false, none), both = run(true, none), front = run(true, back_blank), back = run(true, kFrontBlank);
  std::printf("[ rig ] sideways and back: %d points merged with both cameras, %d with the first, %d with the second; "
              "end error %.4f %.4f %.4f m (off %.4f m)\n", both.merged, front.merged, back.merged, both.end_error_m,
              front.end_error_m, back.end_error_m, off.end_error_m);
  EXPECT_EQ(off.merged, 0);
  EXPECT_EQ(both.lost + front.lost + back.lost, 0);
  EXPECT_GT(front.merged, 100);
  EXPECT_GT(back.merged, 100);
  EXPECT_GT(both.merged, 0.8 * (front.merged + back.merged));
  EXPECT_LT(both.end_error_m, 0.01);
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

TEST(RigTracker, ABlindCameraContributesNothing) {
  // The back camera's lights go out; the front one goes on.
  ResolveOptions options;
  options.mode = Mode::Rgbd;
  RigTracker tracker(FrontendConfig{}, resolveRig(parseRig(kRigYaml), {}, options));
  cv::RNG rng(5);
  for (int i = 0; i < 8; ++i) {
    std::vector<ImageFrame> images(2);
    for (int c = 0; c < 2; ++c) {
      images[static_cast<size_t>(c)].timestamp_ns = i * 33'000'000LL;
      images[static_cast<size_t>(c)].image = texture(c + 1, i);
      images[static_cast<size_t>(c)].depth = cv::Mat(240, 320, CV_16U, cv::Scalar(c == 0 ? 2000 : 7500));
    }
    if (i >= 4) rng.fill(images[1].image, cv::RNG::NORMAL, 2.0, 1.0);
    const TrackedFrame f = tracker.track(images);
    int count[2] = {0, 0};
    for (const auto& t : f.features) ++count[cameraOfTrack(t.id)];
    EXPECT_GT(count[0], 50);
    if (i < 4) {
      EXPECT_GT(count[1], 50);
      EXPECT_FALSE(f.other_cameras[0].gray.empty());
    } else {
      EXPECT_EQ(count[1], 0);
      EXPECT_TRUE(f.other_cameras[0].gray.empty());  // no landmarks from noise either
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
