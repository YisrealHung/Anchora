// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/camera/pinhole_distortion.hpp"
#include "anchora/evaluation/trajectory.hpp"
#include "anchora/odometry/monocular_odometry.hpp"

#include <Eigen/Geometry>
#include <gtest/gtest.h>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <map>
#include <random>
#include <set>
#include <string>
#include <thread>

namespace anchora {
namespace {

constexpr double kFocal = 500.0;
constexpr double kFps = 30.0;

using CameraPath = std::function<StampedPose(int)>;

// 3D points observed by an ideal front end (one track id per point) along a camera path.
class SyntheticSequence {
 public:
  SyntheticSequence(std::vector<Eigen::Vector3d> points, CameraPath path, uint32_t seed)
      : rng_(seed), points_(std::move(points)), path_(std::move(path)) {}

  StampedPose truth(int i) const { return path_(i); }

  // with_depth: features also carry the sensor depth (z), with Kinect-like noise.
  TrackedFrame frame(int i, double noise_px, bool with_depth = false) {
    const StampedPose pose = truth(i);
    std::normal_distribution<double> noise(0.0, noise_px / kFocal);
    TrackedFrame f;
    f.timestamp_ns = pose.timestamp_ns;
    for (size_t id = 0; id < points_.size(); ++id) {
      const Eigen::Vector3d X = pose.R.transpose() * (points_[id] - pose.p);
      if (X.z() < 0.5) continue;
      const double nx = X.x() / X.z() + noise(rng_), ny = X.y() / X.z() + noise(rng_);
      if (std::abs(nx) > 0.62 || std::abs(ny) > 0.46) continue;
      TrackedFeature t;
      t.id = static_cast<int64_t>(id);
      t.normalized = cv::Point2f(static_cast<float>(nx), static_cast<float>(ny));
      t.pixel = cv::Point2f(static_cast<float>(nx * kFocal + 320), static_cast<float>(ny * kFocal + 240));
      t.has_normalized = true;
      if (with_depth && X.z() < 4.0) {
        std::normal_distribution<double> depth_noise(0.0, 0.0012 + 0.0016 * X.z() * X.z());
        t.depth_m = static_cast<float>(X.z() + depth_noise(rng_));
      }
      f.features.push_back(t);
    }
    return f;
  }

 private:
  std::mt19937 rng_;
  std::vector<Eigen::Vector3d> points_;
  CameraPath path_;
};

int64_t stamp(int i) { return 1'000'000'000LL + i * 33'333'333LL; }

// A slab of points in front of the start position.
std::vector<Eigen::Vector3d> slab(uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> x(-3.0, 6.0), y(-1.5, 1.5), z(3.0, 8.0);
  std::vector<Eigen::Vector3d> points;
  for (int i = 0; i < 2500; ++i) points.emplace_back(x(rng), y(rng), z(rng));
  return points;
}

// Points on a wide arc around the start, so the camera can turn far without running out.
std::vector<Eigen::Vector3d> arc(uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> azimuth(-1.0, 2.2), elevation(-0.3, 0.3), range(3.0, 8.0);
  std::vector<Eigen::Vector3d> points;
  for (int i = 0; i < 6000; ++i) {
    const double a = azimuth(rng), e = elevation(rng), r = range(rng);
    points.emplace_back(r * std::sin(a) * std::cos(e), r * std::sin(e), r * std::cos(a) * std::cos(e));
  }
  return points;
}

// Sideways at about 0.4 m/s with a gentle yaw and forward drift.
StampedPose sideways(int i) {
  StampedPose p;
  p.timestamp_ns = stamp(i);
  const double s = i / kFps;
  p.p = Eigen::Vector3d(0.4 * s, 0.05 * std::sin(1.3 * s), 0.1 * s);
  p.R = Eigen::AngleAxisd(0.15 * std::sin(0.8 * s), Eigen::Vector3d::UnitY()).toRotationMatrix();
  return p;
}

// Translate for 3 s, turn in place by 70 degrees over 3 s, translate again.
StampedPose translateTurnTranslate(int i) {
  StampedPose p;
  p.timestamp_ns = stamp(i);
  const double t = i / kFps;
  const double turn = std::clamp((t - 3.0) / 3.0, 0.0, 1.0) * 70.0 * M_PI / 180.0;
  p.R = Eigen::AngleAxisd(turn, Eigen::Vector3d::UnitY()).toRotationMatrix();
  const double before = std::min(t, 3.0), after = std::max(t - 6.0, 0.0);
  p.p = Eigen::Vector3d(0.3 * before, 0.0, 0.0) + p.R * Eigen::Vector3d(0.3 * after, 0.0, 0.0);
  return p;
}

StampedPose worldFromCam(int64_t t, const Pose& cam_from_world) {
  StampedPose p;
  p.timestamp_ns = t;
  p.R = cam_from_world.R.transpose();
  p.p = -p.R * cam_from_world.t;
  return p;
}

struct RunStats {
  TrajectorySegment estimate, truth;
  int initialized = 0, chained = 0, rejected = 0, lost = 0, keyframes = 0, provisional = 0, ba_merges = 0;
  int min_map = 1 << 30;
  std::string events;  // "frame:event" list, for failure messages
};

// Feeds frames [0, frames) except those in `blank` (no features: the front end lost everything).
RunStats run(SyntheticSequence& sequence, const OdometryConfig& config, int frames,
             const std::function<bool(int)>& blank = [](int) { return false; }) {
  MonocularOdometry odometry(config, InitializerConfig{}, kFocal);
  RunStats s;
  for (int i = 0; i < frames; ++i) {
    TrackedFrame f = sequence.frame(i, 0.3);
    if (blank(i)) f.features.clear();
    const OdometryResult r = odometry.process(f);
    if (r.event == OdometryEvent::Initialized) ++s.initialized;
    if (r.chained) ++s.chained;
    if (r.event == OdometryEvent::InitializationRejected) ++s.rejected;
    if (r.event == OdometryEvent::TrackingLost) ++s.lost;
    if (r.event != OdometryEvent::None) {
      s.events += std::to_string(i) + ":" + toString(r.event) + "(" + std::to_string(r.pnp_inliers) + "/" +
                  std::to_string(r.pnp_correspondences) + ") ";
    }
    if (r.keyframe_inserted) ++s.keyframes;
    if (r.ba_ran) ++s.ba_merges;
    s.provisional += r.provisional_points;
    if (r.has_pose) {
      s.estimate.push_back(worldFromCam(r.timestamp_ns, r.cam_from_world));
      s.truth.push_back(sequence.truth(i));
      if (r.event != OdometryEvent::Initialized) s.min_map = std::min(s.min_map, r.map_points);
    }
  }
  return s;
}

OdometryConfig synchronous() {
  OdometryConfig c;
  c.synchronous_ba = true;
  return c;
}

TEST(MonocularOdometry, TracksASyntheticSequence) {
  SyntheticSequence sequence(slab(11), sideways, 11);
  const RunStats s = run(sequence, synchronous(), 240);
  EXPECT_EQ(s.initialized, 1);
  EXPECT_EQ(s.lost + s.rejected, 0);
  EXPECT_GE(s.keyframes, 5);
  EXPECT_GE(s.min_map, 50);
  ASSERT_GT(s.estimate.size(), 150u);

  const SegmentEvaluation e = evaluateSegment(s.estimate, s.truth, EvaluationOptions{});
  std::printf("[ odometry ] sync: %zu poses, path %.2f m, ATE %.4f m (%.2f%%), RPE %.4f m / %.3f deg per s\n",
              s.estimate.size(), e.length_m, e.ate_rmse_m, 100 * e.ate_rmse_m / e.length_m, e.rpe_translation_rmse_m,
              e.rpe_rotation_rmse_deg);
  EXPECT_LT(e.ate_rmse_m, 0.02 * e.length_m);
}

TEST(MonocularOdometry, BackgroundOptimizationMatchesSynchronous) {
  SyntheticSequence sequence(slab(11), sideways, 11);
  const RunStats s = run(sequence, OdometryConfig{}, 240);  // default: background BA
  EXPECT_EQ(s.lost + s.rejected, 0);
  EXPECT_GT(s.ba_merges, 3);
  const SegmentEvaluation e = evaluateSegment(s.estimate, s.truth, EvaluationOptions{});
  std::printf("[ odometry ] async: %zu poses, ATE %.4f m (%.2f%%), %d optimizations merged\n", s.estimate.size(),
              e.ate_rmse_m, 100 * e.ate_rmse_m / e.length_m, s.ba_merges);
  EXPECT_LT(e.ate_rmse_m, 0.02 * e.length_m);
}

TEST(MonocularOdometry, RejectsAMapThatFailsProbation) {
  SyntheticSequence sequence(slab(12), sideways, 12);
  MonocularOdometry odometry(synchronous(), InitializerConfig{}, kFocal);
  int i = 0;
  for (; i < 200; ++i) {
    if (odometry.process(sequence.frame(i, 0.3)).event == OdometryEvent::Initialized) break;
  }
  ASSERT_EQ(odometry.state(), OdometryState::Probation);

  // Scramble which observation belongs to which track: the map no longer explains the image.
  TrackedFrame scrambled = sequence.frame(i + 1, 0.3);
  std::mt19937 rng(5);
  std::vector<cv::Point2f> normalized;
  for (const auto& f : scrambled.features) normalized.push_back(f.normalized);
  std::shuffle(normalized.begin(), normalized.end(), rng);
  for (size_t k = 0; k < normalized.size(); ++k) scrambled.features[k].normalized = normalized[k];

  const OdometryResult r = odometry.process(scrambled);
  EXPECT_EQ(r.event, OdometryEvent::InitializationRejected);
  EXPECT_EQ(odometry.state(), OdometryState::Initializing);
  EXPECT_FALSE(r.has_pose);
  EXPECT_EQ(r.segment, 1);
  EXPECT_TRUE(odometry.map().empty());
}

TEST(MonocularOdometry, ProvisionalPointsCarryTrackingThroughPureRotation) {
  SyntheticSequence sequence(arc(21), translateTurnTranslate, 21);
  const RunStats s = run(sequence, synchronous(), 270);
  EXPECT_EQ(s.initialized, 1) << s.events;
  EXPECT_EQ(s.lost, 0) << s.events;
  EXPECT_GT(s.provisional, 0);

  // Orientation along the whole run, after aligning the estimate to the truth.
  const SegmentEvaluation e = evaluateSegment(s.estimate, s.truth, EvaluationOptions{});
  double worst = 0.0;
  for (size_t k = 0; k < s.estimate.size(); ++k) {
    worst = std::max(worst, rotationAngleDeg(e.alignment.R * s.estimate[k].R, s.truth[k].R));
  }
  std::printf("[ odometry ] rotation run: %zu poses, %d provisional points, worst orientation error %.2f deg\n",
              s.estimate.size(), s.provisional, worst);
  EXPECT_LT(worst, 3.0);
}

TEST(MonocularOdometry, EstimatesTheAngularVelocity) {
  // The turn in translateTurnTranslate runs at 70 deg / 3 s about the camera's y axis.
  SyntheticSequence sequence(arc(22), translateTurnTranslate, 22);
  MonocularOdometry odometry(synchronous(), InitializerConfig{}, kFocal);
  const double rate = 70.0 * M_PI / 180.0 / 3.0;
  int checked = 0;
  for (int i = 0; i < 170; ++i) {
    const OdometryResult r = odometry.process(sequence.frame(i, 0.3));
    const MotionPrior prior = odometry.motionPrior();
    if (i >= 100 && i < 170) {
      ASSERT_TRUE(prior.valid) << "frame " << i << ": " << toString(r.event) << ", " << r.pnp_inliers << "/"
                               << r.pnp_correspondences << " PnP inliers, has_pose " << r.has_pose;
      EXPECT_LT((prior.angular_velocity - Eigen::Vector3d(0, rate, 0)).norm(), 0.05) << "frame " << i;
      ++checked;
    }
  }
  EXPECT_EQ(checked, 70);
}

TEST(MonocularOdometry, WithoutProvisionalPointsPureRotationLosesTracking) {
  // Control for the test above.
  SyntheticSequence sequence(arc(21), translateTurnTranslate, 21);
  OdometryConfig config = synchronous();
  config.provisional_trigger_points = 0;
  config.provisional_trigger_ratio = 0.0;
  config.mono_rescue_min_inliers = 0;  // its keyframe would make provisional points too
  EXPECT_GE(run(sequence, config, 270).lost, 1);
}

// Provisional points that come only after the map is below min_pnp_inliers (25 < 30): the
// count fails first. Keeping the consistent pose on fewer points (mono_rescue_min_inliers)
// gives the keyframe its chance; without it the track is lost.
TEST(MonocularOdometry, KeepsAConsistentPoseOnFewPointsUnderRotation) {
  OdometryConfig late = synchronous();
  late.provisional_trigger_points = 25;
  late.provisional_trigger_ratio = 0.0;
  SyntheticSequence sequence(arc(21), translateTurnTranslate, 21);
  const RunStats kept = run(sequence, late, 270);
  int rescued = 0;
  for (size_t p = kept.events.find("re-anchored"); p != std::string::npos; p = kept.events.find("re-anchored", p + 1)) {
    ++rescued;
  }
  OdometryConfig control = late;
  control.mono_rescue_min_inliers = 0;
  SyntheticSequence same(arc(21), translateTurnTranslate, 21);
  const RunStats lost = run(same, control, 270);
  std::printf("[ odometry ] rotation with late provisional points: %d kept on few points, lost %d; "
              "without: lost %d\n",
              rescued, kept.lost, lost.lost);
  EXPECT_GE(rescued, 1) << kept.events;
  EXPECT_EQ(kept.lost, 0) << kept.events;
  EXPECT_GE(lost.lost, 1) << lost.events;
}

// The turn of translateTurnTranslate with no map to track against (no provisional points, no
// keeping a pose on few points): without rotation-only tracking the camera is lost until the
// translation afterwards allows a new initialization.
struct TurnRun {
  int frames_after_init = 0, posed_after_init = 0, rotation_posed = 0, lost = 0, segment = 0;
  double worst_deg = 0.0;
};

TurnRun runTurnWithoutAMap(bool rotation_only) {
  OdometryConfig config = synchronous();
  config.provisional_trigger_points = 0;
  config.provisional_trigger_ratio = 0.0;
  config.mono_rescue_min_inliers = 0;
  config.rotation_only = rotation_only;
  SyntheticSequence sequence(arc(21), translateTurnTranslate, 21);
  MonocularOdometry odometry(config, InitializerConfig{}, kFocal);
  TurnRun t;
  TrajectorySegment estimate, truth;
  bool initialized = false;
  for (int i = 0; i < 270; ++i) {
    const OdometryResult r = odometry.process(sequence.frame(i, 0.3));
    if (r.event == OdometryEvent::Initialized) initialized = true;
    if (r.event == OdometryEvent::TrackingLost) ++t.lost;
    t.segment = r.segment;
    if (initialized) {
      ++t.frames_after_init;
      if (r.has_pose) ++t.posed_after_init;
    }
    if (r.rotation_only) {
      ++t.rotation_posed;
      EXPECT_TRUE(r.has_pose);
    }
    if (r.has_pose) {
      estimate.push_back(worldFromCam(r.timestamp_ns, r.cam_from_world));
      truth.push_back(sequence.truth(i));
    }
  }
  const SegmentEvaluation e = evaluateSegment(estimate, truth, EvaluationOptions{});
  for (size_t k = 0; k < estimate.size(); ++k) {
    t.worst_deg = std::max(t.worst_deg, rotationAngleDeg(e.alignment.R * estimate[k].R, truth[k].R));
  }
  return t;
}

TEST(MonocularOdometry, RotationOnlyTrackingFollowsATurnWithoutAMap) {
  const TurnRun on = runTurnWithoutAMap(true);
  const TurnRun off = runTurnWithoutAMap(false);
  std::printf("[ odometry ] turn without a map: %d / %d frames posed (%d by rotation only), segment %d, worst "
              "orientation error %.2f deg; without: %d / %d, segment %d\n",
              on.posed_after_init, on.frames_after_init, on.rotation_posed, on.segment, on.worst_deg,
              off.posed_after_init, off.frames_after_init, off.segment);
  ASSERT_GE(off.lost, 1);  // the control loses the camera there
  EXPECT_LT(off.posed_after_init, off.frames_after_init - 10);
  EXPECT_GE(on.lost, 1);   // the loss is still reported
  EXPECT_GE(on.rotation_posed, 10);
  EXPECT_EQ(on.posed_after_init, on.frames_after_init);  // never without a pose
  EXPECT_EQ(on.segment, 0);                              // one frame of reference throughout
  EXPECT_LT(on.worst_deg, 5.0);
}

TEST(MonocularOdometry, RotationOnlyTrackingGivesUpWhenTheMatchesStopAgreeing) {
  // Features that move at random (no rotation explains them): no pose, a new segment as before.
  SyntheticSequence sequence(arc(21), translateTurnTranslate, 21);
  OdometryConfig config = synchronous();
  config.provisional_trigger_points = 0;
  config.provisional_trigger_ratio = 0.0;
  config.mono_rescue_min_inliers = 0;
  MonocularOdometry odometry(config, InitializerConfig{}, kFocal);
  std::mt19937 rng(9);
  std::uniform_real_distribution<double> jitter(-0.2, 0.2);
  int rotation_frames = 0;
  bool lost = false;
  int segment = 0;
  for (int i = 0; i < 230; ++i) {
    TrackedFrame f = sequence.frame(i, 0.3);
    if (lost) {
      for (auto& feature : f.features) {
        feature.normalized.x += static_cast<float>(jitter(rng));
        feature.normalized.y += static_cast<float>(jitter(rng));
      }
    }
    const OdometryResult r = odometry.process(f);
    const bool loss_frame = r.event == OdometryEvent::TrackingLost;
    if (loss_frame) lost = true;
    rotation_frames += r.rotation_only ? 1 : 0;
    segment = r.segment;
  }
  ASSERT_TRUE(lost);
  EXPECT_LE(rotation_frames, 1);  // only the loss frame itself, which still had consistent matches
  EXPECT_GE(segment, 1);          // the rotation tracking ended in a new segment
}

// Points within sensor range so that most features have depth.
std::vector<Eigen::Vector3d> rgbdScene(uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> x(-2.0, 4.0), y(-1.2, 1.2), z(1.5, 3.8);
  std::vector<Eigen::Vector3d> points;
  for (int i = 0; i < 2500; ++i) points.emplace_back(x(rng), y(rng), z(rng));
  return points;
}

DepthCalibration kinectNoise() {
  DepthCalibration depth;
  depth.noise_a = 0.0012;
  depth.noise_b = 0.0016;
  return depth;
}

TEST(MonocularOdometry, RgbdIsMetricAndInitializesWithoutMotion) {
  SyntheticSequence sequence(rgbdScene(41), sideways, 41);

  OdometryConfig config = synchronous();
  MonocularOdometry odometry(config, InitializerConfig{}, kFocal);
  odometry.enableDepth(kinectNoise());

  TrajectorySegment estimate, truth;
  int first_pose = -1, resets = 0;
  for (int i = 0; i < 200; ++i) {
    const OdometryResult r = odometry.process(sequence.frame(i, 0.3, true));
    if (r.event == OdometryEvent::TrackingLost || r.event == OdometryEvent::InitializationRejected) ++resets;
    if (!r.has_pose) continue;
    if (first_pose < 0) first_pose = i;
    estimate.push_back(worldFromCam(r.timestamp_ns, r.cam_from_world));
    truth.push_back(sequence.truth(i));
  }
  EXPECT_EQ(first_pose, 0);  // no motion needed
  EXPECT_EQ(resets, 0);

  // Metric: a rigid (SE(3)) alignment is enough, and a free scale comes out as 1.
  EvaluationOptions rigid;
  rigid.with_scale = false;
  const SegmentEvaluation e = evaluateSegment(estimate, truth, rigid);
  const SegmentEvaluation s = evaluateSegment(estimate, truth, EvaluationOptions{});
  std::printf("[ odometry ] rgbd: %zu poses, path %.2f m, SE(3) ATE %.4f m (%.2f%%), Sim(3) scale %.4f\n",
              estimate.size(), e.length_m, e.ate_rmse_m, 100 * e.ate_rmse_m / e.length_m, s.alignment.scale);
  EXPECT_LT(e.ate_rmse_m, 0.01 * e.length_m);
  EXPECT_NEAR(s.alignment.scale, 1.0, 0.01);
}

struct RgbdRun {
  std::vector<OdometryEvent> events;
  int last_segment = 0;
  TrajectorySegment estimate, truth;
  std::map<int64_t, std::vector<KeyframeObservation>> stored;
};

// RGB-D run where frame `bad` has more than half of its observations moved to random
// places (a blurred frame: the PnP inlier ratio drops under the limit, the pose is still
// determined by the rest). depth_factor scales that frame's depths. jump_m moves the
// camera sideways in that frame.
RgbdRun runWithBadFrame(const OdometryConfig& config, double depth_factor, int bad = 60, double jump_m = 0.0) {
  SyntheticSequence sequence(rgbdScene(43), sideways, 43);
  MonocularOdometry odometry(config, InitializerConfig{}, kFocal);
  odometry.enableDepth(kinectNoise());
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> u(-0.6f, 0.6f), v(-0.45f, 0.45f);
  RgbdRun run;
  for (int i = 0; i < 120; ++i) {
    TrackedFrame f = sequence.frame(i, 0.3, true);
    if (i == bad) {
      for (size_t k = 0; k < f.features.size(); ++k) {
        if (f.features[k].depth_m > 0.0f) f.features[k].normalized.x -= static_cast<float>(jump_m / f.features[k].depth_m);
        if (k % 20 < 11) f.features[k].normalized = cv::Point2f(u(rng), v(rng));
        f.features[k].depth_m *= static_cast<float>(depth_factor);
      }
    }
    const OdometryResult r = odometry.process(f);
    if (r.event != OdometryEvent::None) run.events.push_back(r.event);
    run.last_segment = r.segment;
    if (r.has_pose) {
      run.estimate.push_back(worldFromCam(r.timestamp_ns, r.cam_from_world));
      run.truth.push_back(sequence.truth(i));
    }
  }
  run.stored = odometry.storedObservations();
  return run;
}

// Without the lower inlier ratio for RGB-D, to test what comes after it.
OdometryConfig strictRatio() {
  OdometryConfig config = synchronous();
  config.rgbd_min_inlier_ratio = config.min_inlier_ratio;
  return config;
}

TEST(MonocularOdometry, RgbdKeepsTheMapWhenEnoughTracksAgreeOnThePose) {
  // The depths of the bad frame are off as well, so re-anchoring cannot help.
  const RgbdRun run = runWithBadFrame(synchronous(), 1.3);
  ASSERT_EQ(run.events.size(), 1u);  // initialized, nothing else
  EXPECT_EQ(run.last_segment, 0);
  EXPECT_EQ(run.estimate.size(), 120u);
  EvaluationOptions rigid;
  rigid.with_scale = false;
  const SegmentEvaluation e = evaluateSegment(run.estimate, run.truth, rigid);
  EXPECT_LT(e.ate_rmse_m, 0.01 * e.length_m);
}

TEST(MonocularOdometry, RgbdDoesNotKeepAPoseThatJumped) {
  // The bad frame shows the scene from 0.5 m further on: enough tracks agree, but on a jump.
  const RgbdRun run = runWithBadFrame(synchronous(), 1.3, 60, 0.5);
  ASSERT_GE(run.events.size(), 2u);
  EXPECT_EQ(run.events[1], OdometryEvent::TrackingLost);
}

TEST(MonocularOdometry, RgbdReanchorsInsteadOfStartingANewSegment) {
  const RgbdRun run = runWithBadFrame(strictRatio(), 1.0);
  ASSERT_EQ(run.events.size(), 2u);
  EXPECT_EQ(run.events[0], OdometryEvent::Initialized);
  EXPECT_EQ(run.events[1], OdometryEvent::Reanchored);
  EXPECT_EQ(run.last_segment, 0);
  EXPECT_EQ(run.estimate.size(), 120u);  // the bad frame has a pose too

  EvaluationOptions rigid;
  rigid.with_scale = false;
  const SegmentEvaluation e = evaluateSegment(run.estimate, run.truth, rigid);
  std::printf("[ odometry ] rgbd re-anchor: %zu poses, SE(3) ATE %.4f m (%.2f%%)\n", run.estimate.size(),
              e.ate_rmse_m, 100 * e.ate_rmse_m / e.length_m);
  EXPECT_LT(e.ate_rmse_m, 0.01 * e.length_m);
}

TEST(MonocularOdometry, ReanchoringStoresTheObservationsOfAKeyframeOnce) {
  for (const bool local_map : {false, true}) {
    OdometryConfig config = strictRatio();
    config.local_map_matching = config.fixed_older_keyframes = local_map;
    const RgbdRun run = runWithBadFrame(config, 1.0);
    ASSERT_EQ(run.events.size(), 2u);
    EXPECT_EQ(run.events[1], OdometryEvent::Reanchored);
    size_t stored = 0;
    for (const auto& [index, observations] : run.stored) {
      std::set<int64_t> points;
      for (const KeyframeObservation& o : observations) points.insert(o.point);
      EXPECT_EQ(points.size(), observations.size()) << "keyframe " << index << ", local map " << local_map;
      stored += observations.size();
    }
    EXPECT_GT(stored, 500u);
    EvaluationOptions rigid;
    rigid.with_scale = false;
    const SegmentEvaluation e = evaluateSegment(run.estimate, run.truth, rigid);
    EXPECT_LT(e.ate_rmse_m, 0.01 * e.length_m);
  }
}

TEST(MonocularOdometry, RgbdWithoutReanchoringTheBadFrameStartsANewSegment) {
  // Control for the test above.
  OdometryConfig config = strictRatio();
  config.reanchor_min_inliers = 0;
  const RgbdRun run = runWithBadFrame(config, 1.0);
  ASSERT_GE(run.events.size(), 2u);
  EXPECT_EQ(run.events[1], OdometryEvent::TrackingLost);
  EXPECT_GE(run.last_segment, 1);
}

TEST(MonocularOdometry, RgbdDoesNotReanchorOnDepthsThatContradictThePose) {
  // Depths 30% off on the bad frame: the depth check must refuse the pose.
  const RgbdRun run = runWithBadFrame(strictRatio(), 1.3);
  ASSERT_GE(run.events.size(), 2u);
  EXPECT_EQ(run.events[1], OdometryEvent::TrackingLost);
}

TEST(MonocularOdometry, RgbdWithoutProbationTracksRightAfterInitialization) {
  // Without the probation, a bad frame 3 frames after the start is re-anchored.
  OdometryConfig config = strictRatio();
  config.rgbd_probation = false;
  const RgbdRun run = runWithBadFrame(config, 1.0, 3);
  ASSERT_EQ(run.events.size(), 2u);
  EXPECT_EQ(run.events[1], OdometryEvent::Reanchored);
  EXPECT_EQ(run.last_segment, 0);

  // With the probation (default), the same frame rejects the map.
  const RgbdRun with_probation = runWithBadFrame(synchronous(), 1.0, 3);
  ASSERT_GE(with_probation.events.size(), 2u);
  EXPECT_EQ(with_probation.events[1], OdometryEvent::InitializationRejected);
}

// A textured wall at z = 3 m, rendered (image and depth) for each pose, and points on it seen
// by a front end that gives a point a new track id whenever it comes back into view.
class TexturedWall {
 public:
  explicit TexturedWall(uint32_t seed) {
    setTexture(seed);
    std::mt19937 points(seed);
    std::uniform_real_distribution<double> x(kX0 + 0.1, kX0 + kSize / kScale - 0.1),
        y(kY0 + 0.1, kY0 + kSize / kScale - 0.1);
    for (int i = 0; i < 3000; ++i) points_.emplace_back(x(points), y(points), kZ);
    visits_.assign(points_.size(), 0);
    seen_.assign(points_.size(), false);
  }

  // Same geometry, different appearance.
  void setTexture(uint32_t seed) {
    cv::Mat noise(kSize, kSize, CV_8U);
    cv::RNG rng(seed);
    rng.fill(noise, cv::RNG::UNIFORM, 0, 256);
    cv::GaussianBlur(noise, texture_, cv::Size(0, 0), 2.0);
    cv::normalize(texture_, texture_, 0, 255, cv::NORM_MINMAX);
  }

  // The right half of the wall looks exactly like the left one: the same view again 4 m further.
  void repeatTexture() { texture_.colRange(0, kSize / 2).copyTo(texture_.colRange(kSize / 2, kSize)); }

  TrackedFrame frame(const StampedPose& pose) {
    const Eigen::Matrix3d R = pose.R.transpose();  // cam_from_world
    const Eigen::Vector3d t = -R * pose.p;
    // Texture pixel (u, v) <-> wall point A (u, v, 1); image = K (R A + t e3^T).
    Eigen::Matrix3d A;
    A << 1.0 / kScale, 0.0, kX0, 0.0, 1.0 / kScale, kY0, 0.0, 0.0, kZ;
    Eigen::Matrix3d K;
    K << kFocal, 0.0, 320.0, 0.0, kFocal, 240.0, 0.0, 0.0, 1.0;
    Eigen::Matrix3d M = R * A;
    M.col(2) += t;
    const Eigen::Matrix3d H = K * M;
    cv::Mat Hcv(3, 3, CV_64F);
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) Hcv.at<double>(r, c) = H(r, c);
    }
    TrackedFrame f;
    f.timestamp_ns = pose.timestamp_ns;
    cv::warpPerspective(texture_, f.gray, Hcv, cv::Size(640, 480), cv::INTER_LINEAR, cv::BORDER_CONSTANT);
    // Depth of the wall along each pixel's ray (exact; the sampler only checks ranges).
    f.depth_m = cv::Mat(480, 640, CV_32F);
    for (int v = 0; v < 480; ++v) {
      for (int u = 0; u < 640; ++u) {
        const Eigen::Vector3d ray = pose.R * Eigen::Vector3d((u - 320.0) / kFocal, (v - 240.0) / kFocal, 1.0);
        const double depth = ray.z() > 1e-6 ? (kZ - pose.p.z()) / ray.z() : 0.0;
        f.depth_m.at<float>(v, u) = static_cast<float>(depth > 0.0 ? depth : 0.0);
      }
    }
    std::normal_distribution<double> noise(0.0, 0.3 / kFocal);
    for (size_t i = 0; i < points_.size(); ++i) {
      const Eigen::Vector3d X = R * points_[i] + t;
      const double nx = X.x() / X.z() + noise(rng_), ny = X.y() / X.z() + noise(rng_);
      const bool visible = X.z() > 0.5 && std::abs(nx) < 0.6 && std::abs(ny) < 0.44;
      if (visible && !seen_[i]) ++visits_[i];
      seen_[i] = visible;
      if (!visible) continue;
      TrackedFeature t_f;
      t_f.id = static_cast<int64_t>(i) + 1'000'000LL * visits_[i];
      t_f.normalized = cv::Point2f(static_cast<float>(nx), static_cast<float>(ny));
      t_f.pixel = cv::Point2f(static_cast<float>(nx * kFocal + 320), static_cast<float>(ny * kFocal + 240));
      t_f.has_normalized = true;
      std::normal_distribution<double> depth_noise(0.0, 0.0012 + 0.0016 * X.z() * X.z());
      t_f.depth_m = static_cast<float>(X.z() + depth_noise(rng_));
      f.features.push_back(t_f);
    }
    return f;
  }

 private:
  static constexpr int kSize = 2048;
  static constexpr double kScale = 256.0;  // texture pixels per meter
  static constexpr double kX0 = -3.0, kY0 = -3.0, kZ = 3.0;
  cv::Mat texture_;
  std::vector<Eigen::Vector3d> points_;
  std::vector<int> visits_;
  std::vector<bool> seen_;
  std::mt19937 rng_{5};
};

// Sideways 2 m to the right over 4 s and back over 4 s, with a slight roll on the way back.
StampedPose outAndBack(int i) {
  StampedPose p;
  p.timestamp_ns = stamp(i);
  const double s = i / kFps;
  const double x = s < 4.0 ? 0.5 * s : std::max(0.0, 2.0 - 0.5 * (s - 4.0));
  p.p = Eigen::Vector3d(x, 0.03 * std::sin(1.1 * s), 0.0);
  const double roll = s < 4.0 ? 0.0 : 0.15 * std::sin(0.8 * (s - 4.0));
  p.R = Eigen::AngleAxisd(roll, Eigen::Vector3d::UnitZ()).toRotationMatrix();
  return p;
}

// What a tracker does with setKeepKeypoints.
void describeFeatures(TrackedFrame* frame) {
  std::vector<cv::Point2f> pixels;
  for (const auto& f : frame->features) pixels.push_back(f.pixel);
  std::vector<bool> ok;
  frame->keypoints = describeAt(frame->gray, pixels, &ok);
  frame->keypoints_normalized.assign(pixels.size(), {NAN, NAN});
  for (size_t i = 0; i < pixels.size(); ++i) {
    if (!ok[i]) continue;
    frame->keypoints_normalized[i] = frame->features[i].normalized;
    frame->features[i].keypoint = static_cast<int>(i);
  }
}

struct ReuseRun {
  // By keyframe, as kept for the global bundle adjustment at the end of the run.
  std::map<int64_t, std::vector<KeyframeObservation>> stored;
  std::vector<int64_t> window;           // keyframes still in the window then
  int64_t loop_keyframe = -1;            // where the first loop was closed ...
  int loop_inliers = 0;                  // ... and with how many matches
  GlobalBaStats global_ba;
  bool finishing_again_changes = false;  // finishOptimization() a second time
  TrajectorySegment refined;
  int keyframes = 0, accepted = 0, correct = 0, lost = 0;
  // Accepted for landmarks last seen more than 2 s earlier: found again after leaving the
  // window, not just kept from the previous keyframe.
  int accepted_late = 0, correct_late = 0;
  // Accepted after the texture swap for landmarks last seen before it.
  int stale = 0;
  size_t max_inactive = 0;
  int loops_closed = 0, loops_rejected = 0;
  int merged = 0;                // local_map_matching: points found again under a new track
  int most_older_keyframes = 0;  // fixed_older_keyframes: that held one window
  int online_ended = 0;  // background global bundle adjustments, applied or not
  MonocularOdometry::ReuseCounts counts;
  TrajectorySegment estimate, truth;
};

ReuseRun runWall(OdometryConfig config, const std::function<StampedPose(int)>& path, int frames,
                 int swap_texture_at = -1, bool repeat_texture = false) {
  if (config.reuse_mode == "off") config.reuse_mode = "rgbd";
  TexturedWall wall(51);
  if (repeat_texture) wall.repeatTexture();
  MonocularOdometry odometry(config, InitializerConfig{}, kFocal);
  odometry.enableDepth(kinectNoise());
  odometry.setCamera(std::make_shared<PinholeDistortion>(640, 480, Eigen::Vector4d(kFocal, kFocal, 320.0, 240.0),
                                                         std::vector<double>{0.0, 0.0, 0.0, 0.0, 0.0}));
  std::map<int64_t, StampedPose> truth;  // by timestamp
  int64_t swap_ns = -1;
  ReuseRun run;
  std::vector<OdometryResult> posed;
  for (int i = 0; i < frames; ++i) {
    const StampedPose pose = path(i);
    truth[pose.timestamp_ns] = pose;
    if (i == swap_texture_at) {
      wall.setTexture(52);
      swap_ns = pose.timestamp_ns;
    }
    TrackedFrame frame = wall.frame(pose);
    if (odometry.usesLocalMap()) describeFeatures(&frame);
    const OdometryResult r = odometry.process(frame);
    if (r.event == OdometryEvent::TrackingLost || r.event == OdometryEvent::InitializationRejected) ++run.lost;
    run.merged += r.local_merged;
    run.most_older_keyframes = std::max(run.most_older_keyframes, r.ba.outer_keyframes);
    if (r.has_pose) {
      run.estimate.push_back(worldFromCam(r.timestamp_ns, r.cam_from_world));
      run.truth.push_back(pose);
      posed.push_back(r);
    }
    if (r.loop_closed && run.loop_keyframe < 0) {
      run.loop_keyframe = odometry.keyframes().back().index;
      run.loop_inliers = r.loop_inliers;
    }
    run.max_inactive = std::max(run.max_inactive, odometry.inactiveMap().size());
    run.loops_closed += r.loop_closed ? 1 : 0;
    run.online_ended += r.global_ba_applied || !r.global_ba_discarded.empty() ? 1 : 0;
    run.loops_rejected += r.loop_rejected ? 1 : 0;
    if (!r.reuse_ran) continue;
    ++run.keyframes;
    for (const ReuseMatch& m : r.reuse_matches) {
      if (m.control || !m.accepted) continue;
      ++run.accepted;
      // Correct if the true motion since the landmark's last keyframe puts it on the keypoint.
      const StampedPose& then = truth.at(m.last_timestamp_ns);
      const StampedPose& now = truth.at(m.timestamp_ns);
      const Eigen::Vector3d world = then.R * m.in_last_camera + then.p;
      const Eigen::Vector3d X = now.R.transpose() * (world - now.p);
      const bool correct = (X.head<2>() / X.z() - m.observed).norm() * kFocal < 2.0;
      run.correct += correct ? 1 : 0;
      if ((m.timestamp_ns - m.last_timestamp_ns) * 1e-9 > 2.0) {
        ++run.accepted_late;
        run.correct_late += correct ? 1 : 0;
      }
      if (swap_ns >= 0 && m.timestamp_ns > swap_ns && m.last_timestamp_ns < swap_ns) ++run.stale;
    }
  }
  run.counts = odometry.reuseCounts();
  odometry.finishOptimization();
  run.stored = odometry.storedObservations();
  run.global_ba = odometry.globalBaStats();
  for (const Keyframe& kf : odometry.keyframes()) run.window.push_back(kf.index);
  for (const OdometryResult& r : posed) {
    Pose refined;
    EXPECT_TRUE(odometry.refinedPose(r.reference_keyframe, r.cam_from_reference, &refined));
    run.refined.push_back(worldFromCam(r.timestamp_ns, refined));
  }
  odometry.finishOptimization();
  for (size_t k = 0; k < posed.size(); ++k) {
    Pose again;
    odometry.refinedPose(posed[k].reference_keyframe, posed[k].cam_from_reference, &again);
    if (worldFromCam(0, again).p != run.refined[k].p) run.finishing_again_changes = true;
  }
  return run;
}

TEST(MonocularOdometry, MapReuseFindsLandmarksAgainOnTheWayBack) {
  const ReuseRun run = runWall(synchronous(), outAndBack, 240);
  std::printf("[ odometry ] ORB landmarks out and back: %d keyframes, %d created, %d culled, %d accepted "
              "(%d correct), %d after more than 2 s (%d correct)\n",
              run.keyframes, run.counts.created, run.counts.culled, run.accepted, run.correct, run.accepted_late,
              run.correct_late);
  EXPECT_EQ(run.lost, 0);
  EXPECT_GT(run.accepted_late, 100);  // the way back sees the first half of the wall again
  EXPECT_GE(run.correct, 0.98 * run.accepted);
  EXPECT_GE(run.correct_late, 0.98 * run.accepted_late);
}

TEST(MonocularOdometry, TheLocalMapFindsPointsAgainUnderTheirNewTracks) {
  // Out and back: on the way back every point has a new track. Without the ORB landmarks and loops, only the local map
  // can tell that it is an old one.
  const auto run = [](bool older, bool local, bool fast, int swap = -1) {
    OdometryConfig config = synchronous();
    config.reuse_mode = "rgbd";
    config.loop_closure = config.global_ba = false;
    config.fixed_older_keyframes = older;
    config.local_map_matching = local;
    config.ba.fast_solver = fast;
    const ReuseRun r = runWall(config, outAndBack, 240, swap);
    EvaluationOptions rigid;
    rigid.with_scale = false;
    const double ate = evaluateSegment(r.estimate, r.truth, rigid).ate_rmse_m;
    const double end = (r.estimate.back().p - r.estimate.front().p - (r.truth.back().p - r.truth.front().p)).norm();
    std::printf("[ odometry ] out and back, older keyframes %d, local map %d, fast solver %d: %d points merged, at most %d older "
                "keyframes, ATE %.4f m, end %.4f m, %d lost\n",
                older, local, fast, r.merged, r.most_older_keyframes, ate, end, r.lost);
    EXPECT_EQ(r.lost, 0);
    return std::make_pair(r, ate);
  };
  const auto [plain, plain_ate] = run(false, false, false);
  EXPECT_EQ(plain.merged, 0);
  EXPECT_EQ(plain.most_older_keyframes, 0);
  for (const bool fast : {false, true}) {
    const auto [both, ate] = run(true, true, fast);
    EXPECT_GT(both.merged, 150);
    EXPECT_GT(both.most_older_keyframes, 5);
    EXPECT_LT(ate, std::max(plain_ate, 0.005));
  }
  // With another texture on the way back there is nothing to be found again but what is still in view at the turn.
  const auto [swapped, swapped_ate] = run(true, true, true, 120);
  EXPECT_LT(swapped.merged, 20);
  EXPECT_LT(swapped_ate, 0.02);
}

TEST(MonocularOdometry, TheLocalMapFindsPointsAgainFromMuchCloser) {
  // Out at 3 m from the wall and back at 1.9 m: what was seen on the way out is 1.6 times as large now.
  const auto closer = [](int i) {
    StampedPose p = outAndBack(i);
    const double s = i / kFps;
    p.p.z() = 1.1 * std::clamp((s - 2.5) / 2.0, 0.0, 1.0);
    return p;
  };
  OdometryConfig config = synchronous();
  config.reuse_mode = "rgbd";
  config.loop_closure = config.global_ba = false;
  config.fixed_older_keyframes = config.local_map_matching = config.ba.fast_solver = true;
  const ReuseRun r = runWall(config, closer, 240);
  const ReuseRun swapped = runWall(config, closer, 240, 135);  // another texture once it is closer
  EvaluationOptions rigid;
  rigid.with_scale = false;
  const double ate = evaluateSegment(r.estimate, r.truth, rigid).ate_rmse_m;
  std::printf("[ odometry ] back at 1.9 m instead of 3 m: %d points merged, with another texture %d, ATE %.4f m\n", r.merged,
              swapped.merged, ate);
  EXPECT_EQ(r.lost, 0);
  // The view from closer covers about 60 % of what 3 m would show again; 44 without the smaller image.
  EXPECT_GT(r.merged, 70);
  EXPECT_LT(swapped.merged, r.merged / 5);
  EXPECT_LT(ate, 0.01);
}

TEST(MonocularOdometry, MapReuseDoesNotFindLandmarksWhoseAppearanceChanged) {
  // The wall gets another texture at the turn: the geometry predicts the old landmarks
  // exactly, but their descriptors no longer match the image.
  const ReuseRun run = runWall(synchronous(), outAndBack, 240, 120);
  std::printf("[ odometry ] ORB landmarks after a texture swap: %d accepted, %d of them for landmarks from "
              "before the swap\n",
              run.accepted, run.stale);
  EXPECT_LE(run.stale, 2);
}

TEST(MonocularOdometry, RgbdDoesNotCloseALoopAtAPlaceThatOnlyLooksAlike) {
  // 4 m along a wall whose second half repeats the first: the last views equal the first ones.
  const auto along = [](int i) {
    StampedPose p;
    p.timestamp_ns = stamp(i);
    const double s = i / kFps;
    p.p = Eigen::Vector3d(-1.0 + std::min(0.5 * s, 4.0), 0.03 * std::sin(1.1 * s), 0.0);
    return p;
  };
  const auto run = [&](double max_chi2) {
    OdometryConfig config = synchronous();
    config.loop_min_gap = 15;
    config.loop_max_drift_chi2 = max_chi2;
    // To show the danger, a loop that counts as exact; at its real accuracy it does much less harm.
    if (max_chi2 == 0.0) config.loop_noise_ratio = 0.0;
    const ReuseRun r = runWall(config, along, 300, -1, true);
    EvaluationOptions rigid;
    rigid.with_scale = false;
    const double ate = evaluateSegment(r.estimate, r.truth, rigid).ate_rmse_m;
    std::printf("[ odometry ] lookalike place, max chi2 %.1f: %d keyframes, %d loops closed, %d rejected, ATE %.3f m\n",
                max_chi2, r.keyframes, r.loops_closed, r.loops_rejected, ate);
    return std::make_tuple(r.loops_closed, r.loops_rejected, ate);
  };
  const auto [closed_without, rejected_without, ate_without] = run(0.0);
  EXPECT_GT(closed_without, 0);  // the danger is real: it folds the map without the check
  EXPECT_GT(ate_without, 0.5);
  const auto [closed, rejected, ate] = run(OdometryConfig{}.loop_max_drift_chi2);
  EXPECT_EQ(closed, 0);
  EXPECT_GT(rejected, 0);
  EXPECT_LT(ate, 0.05);
}

constexpr int64_t kFirstLandmarkId = int64_t{1} << 40;

TEST(MonocularOdometry, GlobalBaUsesTheObservationsOfRetiredKeyframes) {
  OdometryConfig config = synchronous();
  config.ba.num_threads = 1;  // reproducible bit for bit
  config.global_ba = config.global_ba_online = false;
  const ReuseRun off = runWall(config, outAndBack, 240);
  EXPECT_TRUE(off.stored.empty());
  EXPECT_FALSE(off.global_ba.ran);
  config.global_ba = true;
  const ReuseRun on = runWall(config, outAndBack, 240);

  // Every keyframe that left the window kept its tracks and its landmarks.
  int retired = 0, both = 0;
  std::map<int64_t, int> landmark_views;
  for (const auto& [index, observations] : on.stored) {
    int tracks = 0, landmarks = 0;
    for (const KeyframeObservation& o : observations) {
      ++(o.point >= kFirstLandmarkId ? landmarks : tracks);
      if (o.point >= kFirstLandmarkId) ++landmark_views[o.point];
    }
    if (std::count(on.window.begin(), on.window.end(), index)) continue;
    ++retired;
    both += tracks > 50 && landmarks > 50 ? 1 : 0;
  }
  const auto seen_again =
      std::count_if(landmark_views.begin(), landmark_views.end(), [](const auto& e) { return e.second >= 2; });
  // The run itself is the same; only the refined trajectory is optimized once more.
  ASSERT_EQ(on.estimate.size(), off.estimate.size());
  double online_change = 0.0;
  for (size_t k = 0; k < on.estimate.size(); ++k) {
    online_change = std::max(online_change, (on.estimate[k].p - off.estimate[k].p).norm());
  }
  EvaluationOptions rigid;
  rigid.with_scale = false;
  const double with = evaluateSegment(on.refined, on.truth, rigid).ate_rmse_m;
  const double without = evaluateSegment(off.refined, off.truth, rigid).ate_rmse_m;
  std::printf("[ odometry ] global BA: %d of %d retired keyframes kept both kinds, %d landmarks seen again, %s, "
              "refined ATE %.5f m (without %.5f m)\n",
              both, retired, static_cast<int>(seen_again), on.global_ba.termination.c_str(), with, without);
  EXPECT_GT(retired, 10);
  EXPECT_EQ(both, retired);
  EXPECT_GT(seen_again, 100);
  EXPECT_EQ(online_change, 0.0);
  EXPECT_TRUE(on.global_ba.success);
  EXPECT_LT(with, without);
  EXPECT_FALSE(on.finishing_again_changes);
}

TEST(MonocularOdometry, GlobalBaKeepsTheMatchesOfAClosedLoop) {
  // The lookalike wall without the drift check closes a (false) loop: what counts here is that the
  // matches behind it became observations of the keyframe that closed it.
  const auto along = [](int i) {
    StampedPose p;
    p.timestamp_ns = stamp(i);
    p.p = Eigen::Vector3d(-1.0 + std::min(0.5 * i / kFps, 4.0), 0.03 * std::sin(1.1 * i / kFps), 0.0);
    return p;
  };
  OdometryConfig config = synchronous();
  config.loop_min_gap = 15;
  config.loop_max_drift_chi2 = 0.0;
  config.global_ba = true;
  const ReuseRun run = runWall(config, along, 300, -1, true);
  ASSERT_GE(run.loop_keyframe, 0);
  std::unordered_set<int64_t> old;
  for (const auto& [index, observations] : run.stored) {
    if (index > run.loop_keyframe - config.loop_min_gap) continue;
    for (const KeyframeObservation& o : observations) old.insert(o.point);
  }
  int across = 0;
  for (const KeyframeObservation& o : run.stored.at(run.loop_keyframe)) {
    across += o.point >= kFirstLandmarkId && old.count(o.point) ? 1 : 0;
  }
  std::printf("[ odometry ] closing keyframe %d observes %d landmarks from before the loop, %d matches closed it\n",
              static_cast<int>(run.loop_keyframe), across, run.loop_inliers);
  EXPECT_GE(across, run.loop_inliers);
}

TEST(MonocularOdometry, GlobalBaObservationsStayWithinTheLimit) {
  OdometryConfig config = synchronous();
  config.global_ba = true;
  config.global_ba_max_observations = 5000;
  const ReuseRun run = runWall(config, outAndBack, 240);
  size_t stored = 0;
  for (const auto& entry : run.stored) stored += entry.second.size();
  std::printf("[ odometry ] limited to 5000 observations: %zu kept, %d poses, %s\n", stored, run.global_ba.poses,
              run.global_ba.termination.c_str());
  EXPECT_LE(stored, 5000u);
  EXPECT_GT(stored, 2500u);
  EXPECT_TRUE(run.global_ba.success);  // keyframes without observations follow their neighbours
}

TEST(MonocularOdometry, GlobalBaThinsOutTheObservationsEvenly) {
  OdometryConfig config = synchronous();
  config.global_ba = true;
  const auto count = [](const ReuseRun& run) {
    size_t n = 0;
    for (const auto& entry : run.stored) n += entry.second.size();
    return n;
  };
  const ReuseRun all = runWall(config, outAndBack, 240);
  config.global_ba_max_observations = static_cast<int>(0.6 * static_cast<double>(count(all)));
  const ReuseRun thinned = runWall(config, outAndBack, 240);
  int64_t longest = 0, last = 0;  // keyframes in a row that lost their observations
  for (const auto& entry : thinned.stored) {
    longest = std::max(longest, entry.first - last - 1);
    last = entry.first;
  }
  std::printf("[ odometry ] thinned out from %zu to %zu observations: %zu of %zu keyframes, at most %d in a row without\n",
              count(all), count(thinned), thinned.stored.size(), all.stored.size(), static_cast<int>(longest));
  EXPECT_LE(count(thinned), static_cast<size_t>(config.global_ba_max_observations));
  EXPECT_LT(thinned.stored.size(), all.stored.size());
  EXPECT_LE(longest, 2);
}

TEST(MonocularOdometry, TheFixedKeyframeSwitchesAreOnForRgbdCamerasAlone) {
  const auto off = [](const OdometryConfig& c) {
    return !c.ba.fast_solver && !c.fixed_older_keyframes && !c.local_map_matching;
  };
  EXPECT_TRUE(off(OdometryConfig{}));
  EXPECT_TRUE(off(monocularOdometryConfig()));
  const OdometryConfig several = rgbdOdometryConfig(4);
  EXPECT_TRUE(several.ba.fast_solver && several.fixed_older_keyframes && several.local_map_matching);
  EXPECT_TRUE(off(rgbdOdometryConfig(2, true)));
  EXPECT_TRUE(off(rgbdOdometryConfig(1, true)));
  const OdometryConfig config = rgbdOdometryConfig();
  EXPECT_TRUE(config.ba.fast_solver && config.fixed_older_keyframes && config.local_map_matching);
  // The file of the defaults leaves them as they are for the sensors in use.
  const std::string defaults = std::string(ANCHORA_CONFIG_DIR) + "/odometry.yaml";
  EXPECT_TRUE(off(loadOdometryConfig(defaults)));
  const OdometryConfig kept = loadOdometryConfig(defaults, rgbdOdometryConfig());
  EXPECT_TRUE(kept.ba.fast_solver && kept.fixed_older_keyframes && kept.local_map_matching);
  const std::string path = ::testing::TempDir() + "fixed_keyframes.yaml";
  std::ofstream(path) << "ba_fast_solver: false\nfixed_older_keyframes: false\nlocal_map_matching: false\n";
  EXPECT_TRUE(off(loadOdometryConfig(path, rgbdOdometryConfig())));

  MonocularOdometry odometry(config, InitializerConfig{}, kFocal);
  EXPECT_FALSE(odometry.usesLocalMap());  // monocular
  odometry.enableDepth(kinectNoise());
  EXPECT_TRUE(odometry.usesLocalMap());
  RigGeometry two;
  two.cameras.resize(2);
  odometry.setRig(two);
  EXPECT_FALSE(odometry.usesLocalMap());
}

TEST(MonocularOdometry, GlobalBaSettingsAreReadFromTheFile) {
  const std::string path = ::testing::TempDir() + "global_ba.yaml";
  std::ofstream(path) << "global_ba: true\nglobal_ba_iterations: 7\n"
                         "global_ba_max_observations: 9\nglobal_ba_max_seconds: 1.5\nglobal_ba_online: false\n";
  const OdometryConfig config = loadOdometryConfig(path);
  EXPECT_FALSE(config.global_ba_online);
  EXPECT_TRUE(config.global_ba);
  EXPECT_EQ(config.global_ba_iterations, 7);
  EXPECT_EQ(config.global_ba_max_observations, 9);
  EXPECT_EQ(config.global_ba_max_seconds, 1.5);
}

TEST(MonocularOdometry, MapReuseDoesNotDuplicateLandmarksOfAStaticView) {
  // The same view for 6 s: later keyframes find the landmarks instead of adding copies.
  const auto still = [](int i) {
    StampedPose p = outAndBack(0);
    p.timestamp_ns = stamp(i);
    return p;
  };
  const ReuseRun run = runWall(synchronous(), still, 180);
  std::printf("[ odometry ] ORB landmarks of a static view: %d keyframes, %d created, %d culled\n", run.keyframes,
              run.counts.created, run.counts.culled);
  EXPECT_GE(run.keyframes, 5);
  EXPECT_LT(run.counts.created, 2 * OdometryConfig{}.reuse_new_landmarks);
}

TEST(MonocularOdometry, MapReuseAnchorsTheWindowWithoutHurtingIt) {
  // Anchor mode on the way back: the found landmarks join the window optimization. The
  // synthetic run hardly drifts, so this checks that anchoring is used and does no harm.
  OdometryConfig anchor = synchronous();
  anchor.reuse_mode = "anchor";
  const ReuseRun anchored = runWall(anchor, outAndBack, 240);
  const ReuseRun reported = runWall(synchronous(), outAndBack, 240);
  EvaluationOptions rigid;
  rigid.with_scale = false;
  const SegmentEvaluation a = evaluateSegment(anchored.estimate, anchored.truth, rigid);
  const SegmentEvaluation r = evaluateSegment(reported.estimate, reported.truth, rigid);
  std::printf("[ odometry ] ORB landmark anchors: %d observations anchored, SE(3) ATE %.5f m (report only %.5f m)\n",
              anchored.counts.anchored, a.ate_rmse_m, r.ate_rmse_m);
  EXPECT_EQ(anchored.lost, 0);
  EXPECT_GT(anchored.counts.anchored, 50);
  EXPECT_LT(a.ate_rmse_m, 1.2 * r.ate_rmse_m + 1e-4);
}

struct GapRun {
  int lost = 0, relocalized = 0, last_segment = 0, landmarks = 0;
  TrajectorySegment estimate, truth;
};

// The out-and-back run with frames 100-104 blank (the front end lost everything) while the
// camera keeps moving, about 8 cm.
GapRun runWithGap(const OdometryConfig& config, bool rgbd = true) {
  TexturedWall wall(51);
  MonocularOdometry odometry(config, InitializerConfig{}, kFocal);
  if (rgbd) odometry.enableDepth(kinectNoise());
  odometry.setCamera(std::make_shared<PinholeDistortion>(640, 480, Eigen::Vector4d(kFocal, kFocal, 320.0, 240.0),
                                                         std::vector<double>{0.0, 0.0, 0.0, 0.0, 0.0}));
  GapRun run;
  for (int i = 0; i < 200; ++i) {
    const StampedPose pose = outAndBack(i);
    TrackedFrame f = wall.frame(pose);
    if (i >= 100 && i < 105) f.features.clear();
    if (!rgbd) {
      f.depth_m = cv::Mat();
      for (auto& feature : f.features) feature.depth_m = 0.0f;
    }
    const OdometryResult r = odometry.process(f);
    if (r.event == OdometryEvent::TrackingLost) ++run.lost;
    if (r.event == OdometryEvent::Relocalized) ++run.relocalized;
    run.last_segment = r.segment;
    if (r.has_pose) {
      run.estimate.push_back(worldFromCam(r.timestamp_ns, r.cam_from_world));
      run.truth.push_back(pose);
    }
  }
  run.landmarks = odometry.reuseCounts().created;
  return run;
}

TEST(MonocularOdometry, RelocalizesAfterAGapInsteadOfStartingASegment) {
  const GapRun found = runWithGap(synchronous());
  OdometryConfig chained_config = synchronous();
  chained_config.relocalize = false;
  const GapRun chained = runWithGap(chained_config);
  EvaluationOptions rigid;
  rigid.with_scale = false;
  const SegmentEvaluation a = evaluateSegment(found.estimate, found.truth, rigid);
  const SegmentEvaluation b = evaluateSegment(chained.estimate, chained.truth, rigid);
  std::printf("[ odometry ] after an 8 cm gap: relocalized %d, segment %d, one-alignment ATE %.4f m; "
              "chained instead: segment %d, ATE %.4f m\n",
              found.relocalized, found.last_segment, a.ate_rmse_m, chained.last_segment, b.ate_rmse_m);
  EXPECT_EQ(found.lost, 1);
  EXPECT_EQ(found.relocalized, 1);
  EXPECT_EQ(found.last_segment, 0);
  EXPECT_EQ(chained.last_segment, 1);
  EXPECT_LT(a.ate_rmse_m, 0.5 * b.ate_rmse_m);  // the gap's motion is recovered, not assumed zero
}

// Without depth images the landmarks come from triangulation, and the camera is found again
// among them just the same (when enabled: off by default, docs/validation/2026-10-30_mono_orb_map.md).
TEST(MonocularOdometry, MonocularRelocalizesAfterAGap) {
  OdometryConfig config = synchronous();
  config.relocalize_monocular = true;
  const GapRun found = runWithGap(config, false);
  EvaluationOptions similarity;
  const SegmentEvaluation e = evaluateSegment(found.estimate, found.truth, similarity);
  std::printf("[ odometry ] monocular, after an 8 cm gap: %d landmarks, relocalized %d, segment %d, "
              "one-alignment ATE %.4f m over %zu poses\n",
              found.landmarks, found.relocalized, found.last_segment, e.ate_rmse_m, found.estimate.size());
  EXPECT_GT(found.landmarks, 200);
  EXPECT_EQ(found.lost, 1);
  EXPECT_EQ(found.relocalized, 1);
  EXPECT_EQ(found.last_segment, 0);
  EXPECT_LT(e.ate_rmse_m, 0.05);
}

TEST(MonocularOdometry, MapReuseKeepsTheLandmarksWithinTheLimit) {
  OdometryConfig config = synchronous();
  config.reuse_max_points = 100;
  const ReuseRun run = runWall(config, outAndBack, 240);
  EXPECT_LE(run.max_inactive, 110u);  // the limit plus the 10% slack before eviction
  EXPECT_GT(run.max_inactive, 90u);
}

// Online and refined (recomposed from the final keyframe poses) trajectories of an RGB-D run.
struct OnlineAndRefined {
  TrajectorySegment online, refined, truth;
};

OnlineAndRefined runOnlineAndRefined(const OdometryConfig& config) {
  SyntheticSequence sequence(rgbdScene(47), sideways, 47);
  MonocularOdometry odometry(config, InitializerConfig{}, kFocal);
  odometry.enableDepth(kinectNoise());
  struct Relative {
    int64_t t, keyframe;
    Pose pose;
    int i;
  };
  std::vector<Relative> relative;
  OnlineAndRefined out;
  for (int i = 0; i < 200; ++i) {
    const OdometryResult r = odometry.process(sequence.frame(i, 0.3, true));
    if (!r.has_pose) continue;
    out.online.push_back(worldFromCam(r.timestamp_ns, r.cam_from_world));
    relative.push_back({r.timestamp_ns, r.reference_keyframe, r.cam_from_reference, i});
  }
  odometry.finishOptimization();
  for (const Relative& r : relative) {
    Pose pose;
    EXPECT_TRUE(odometry.refinedPose(r.keyframe, r.pose, &pose));
    out.refined.push_back(worldFromCam(r.t, pose));
    out.truth.push_back(sequence.truth(r.i));
  }
  return out;
}

TEST(MonocularOdometry, RefinedTrajectoryFollowsTheKeyframes) {
  // Without optimization the keyframes never move: the refined trajectory is the online one.
  OdometryConfig no_ba = synchronous();
  no_ba.ba.enable_ba = false;
  no_ba.global_ba = false;
  const OnlineAndRefined fixed = runOnlineAndRefined(no_ba);
  ASSERT_EQ(fixed.online.size(), fixed.refined.size());
  double largest = 0.0;
  for (size_t k = 0; k < fixed.online.size(); ++k) {
    largest = std::max(largest, (fixed.online[k].p - fixed.refined[k].p).norm());
  }
  EXPECT_LT(largest, 1e-9);

  // With the window optimization the refined trajectory is at least as accurate.
  const OnlineAndRefined optimized = runOnlineAndRefined(synchronous());
  EvaluationOptions rigid;
  rigid.with_scale = false;
  const SegmentEvaluation online = evaluateSegment(optimized.online, optimized.truth, rigid);
  const SegmentEvaluation refined = evaluateSegment(optimized.refined, optimized.truth, rigid);
  std::printf("[ odometry ] rgbd SE(3) ATE online %.5f m, refined %.5f m\n", online.ate_rmse_m, refined.ate_rmse_m);
  EXPECT_LE(refined.ate_rmse_m, 1.05 * online.ate_rmse_m);
}

// Monocular, the out-and-back run over a textured wall with frames 100-149 blank (1.7 s: longer
// than a segment is chained over). The new segment starts in its own frame and scale; the first
// keyframes that find the old landmarks tell where it lies in the old map.
struct LongGapRun {
  int lost = 0, aligned = 0, last_segment = 0, aligned_at = -1;
  double scale = 0.0;
  TrajectorySegment estimate, truth;
  std::vector<int> frame;  // the frame index of each pose
};

// by_tracks: the front end keeps its track ids through the gap (so that the points of the old map
// that are still tracked tie the new map to it); false: the ids start over, only the landmarks'
// descriptors can find the old map.
LongGapRun runWithLongGap(bool align, bool by_tracks = false) {
  OdometryConfig config = synchronous();
  config.align_segments = align;
  config.align_by_tracks = by_tracks;
  TexturedWall wall(51);
  MonocularOdometry odometry(config, InitializerConfig{}, kFocal);
  odometry.setCamera(std::make_shared<PinholeDistortion>(640, 480, Eigen::Vector4d(kFocal, kFocal, 320.0, 240.0),
                                                         std::vector<double>{0.0, 0.0, 0.0, 0.0, 0.0}));
  LongGapRun run;
  for (int i = 0; i < 250; ++i) {
    const StampedPose pose = outAndBack(i);
    TrackedFrame f = wall.frame(pose);
    f.depth_m = cv::Mat();
    for (auto& feature : f.features) feature.depth_m = 0.0f;
    if (i >= 100 && i < 150) f.features.clear();
    const OdometryResult r = odometry.process(f);
    if (r.event == OdometryEvent::TrackingLost) ++run.lost;
    if (r.aligned) {
      ++run.aligned;
      run.aligned_at = i;
      run.scale = r.align_scale;
    }
    run.last_segment = r.segment;
    if (r.has_pose) {
      run.estimate.push_back(worldFromCam(r.timestamp_ns, r.cam_from_world));
      run.truth.push_back(pose);
      run.frame.push_back(i);
    }
  }
  return run;
}

// One alignment over the first segment and the frames from `from` on.
SegmentEvaluation evaluateAcrossTheGap(const LongGapRun& run, int from) {
  TrajectorySegment estimate, truth;
  for (size_t k = 0; k < run.frame.size(); ++k) {
    if (run.frame[k] >= 100 && run.frame[k] < from) continue;
    estimate.push_back(run.estimate[k]);
    truth.push_back(run.truth[k]);
  }
  return evaluateSegment(estimate, truth, EvaluationOptions{});
}

TEST(MonocularOdometry, AlignsANewSegmentToTheLandmarksOfThePreviousOne) {
  const LongGapRun on = runWithLongGap(true);
  const LongGapRun off = runWithLongGap(false);
  ASSERT_EQ(on.lost, 1);
  ASSERT_EQ(off.lost, 1);
  ASSERT_EQ(on.aligned, 1) << "the new segment should find the old landmarks";
  EXPECT_EQ(off.aligned, 0);
  EXPECT_EQ(on.last_segment, 1);  // still a new segment, but in the old map's frame
  // After the alignment the frames fit the ones before the gap with one transform; without it
  // the second segment has its own scale and pose.
  const SegmentEvaluation with = evaluateAcrossTheGap(on, on.aligned_at + 1);
  const SegmentEvaluation without = evaluateAcrossTheGap(off, on.aligned_at + 1);
  std::printf("[ odometry ] after a 1.7 s gap: aligned at frame %d (map scale %.3f), one-alignment ATE %.4f m (%.1f%% of "
              "the path); not aligned: %.4f m\n",
              on.aligned_at, on.scale, with.ate_rmse_m, 100 * with.ate_rmse_m / with.length_m, without.ate_rmse_m);
  EXPECT_LT(with.ate_rmse_m, 0.04 * with.length_m);
  EXPECT_GT(without.ate_rmse_m, 3.0 * with.ate_rmse_m);
}

TEST(MonocularOdometry, AlignsToTheLostMapThroughTheTracksThatGoOn) {
  const LongGapRun on = runWithLongGap(true, true);
  const LongGapRun off = runWithLongGap(false, false);
  ASSERT_EQ(on.lost, 1);
  ASSERT_GE(on.aligned, 1);
  // Right where the new map starts: no waiting for landmarks.
  const SegmentEvaluation with = evaluateAcrossTheGap(on, on.aligned_at);
  const SegmentEvaluation without = evaluateAcrossTheGap(off, on.aligned_at);
  std::printf("[ odometry ] after a 1.7 s gap, tracks go on: aligned at frame %d (map scale %.3f), one-alignment ATE "
              "%.4f m (%.1f%% of the path); not aligned: %.4f m\n",
              on.aligned_at, on.scale, with.ate_rmse_m, 100 * with.ate_rmse_m / with.length_m, without.ate_rmse_m);
  EXPECT_LT(with.ate_rmse_m, 0.04 * with.length_m);
  EXPECT_GT(without.ate_rmse_m, 3.0 * with.ate_rmse_m);
}

TEST(MonocularOdometry, RgbdAlignsNewSegmentWithRotation) {
  auto runRgbd = [](bool align) {
    OdometryConfig config = synchronous();
    config.align_segments = align;
    config.chain_segments = false;  // force the new segment to start at origin, proving SE(3) alignment
    config.relocalize = false;
    TexturedWall wall(51);
    MonocularOdometry odometry(config, InitializerConfig{}, kFocal);
    odometry.setCamera(std::make_shared<PinholeDistortion>(640, 480, Eigen::Vector4d(kFocal, kFocal, 320.0, 240.0),
                                                           std::vector<double>{0.0, 0.0, 0.0, 0.0, 0.0}));
    DepthCalibration depth_cal;
    depth_cal.noise_a = 0.002;
    depth_cal.noise_b = 0.001;
    odometry.enableDepth(depth_cal);
    LongGapRun run;
    for (int i = 0; i < 250; ++i) {
      StampedPose pose = outAndBack(i);
      // Add non-trivial yaw rotation so R_co^T * R_cn != R_co * R_cn^T is exercised.
      const double yaw = 0.12 * std::sin(2.0 * M_PI * i / 180.0);
      pose.R = Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitY()).toRotationMatrix() * pose.R;
      TrackedFrame f = wall.frame(pose);
      if (i >= 100 && i < 120) {
        f.features.clear();
        f.gray = cv::Mat::zeros(480, 640, CV_8UC1);
        f.depth_m = cv::Mat::zeros(480, 640, CV_32FC1);
      }
      const OdometryResult r = odometry.process(f);
      if (r.event == OdometryEvent::TrackingLost) ++run.lost;
      if (r.aligned) {
        ++run.aligned;
        run.aligned_at = i;
        run.scale = r.align_scale;
      }
      run.last_segment = r.segment;
      if (r.has_pose) {
        run.estimate.push_back(worldFromCam(r.timestamp_ns, r.cam_from_world));
        run.truth.push_back(pose);
        run.frame.push_back(i);
      }
    }
    return run;
  };
  const LongGapRun on = runRgbd(true);
  const LongGapRun off = runRgbd(false);
  ASSERT_GE(on.lost, 1);
  ASSERT_EQ(on.aligned, 1);
  EXPECT_DOUBLE_EQ(on.scale, 1.0);
  EXPECT_EQ(off.aligned, 0);

  EvaluationOptions se3;
  se3.with_scale = false;
  auto evalSe3 = [&](const LongGapRun& run, int from) {
    TrajectorySegment est, gt;
    for (size_t k = 0; k < run.frame.size(); ++k) {
      if (run.frame[k] >= 100 && run.frame[k] < from) continue;
      est.push_back(run.estimate[k]);
      gt.push_back(run.truth[k]);
    }
    return evaluateSegment(est, gt, se3);
  };
  const SegmentEvaluation with = evalSe3(on, on.aligned_at + 1);
  const SegmentEvaluation without = evalSe3(off, on.aligned_at + 1);
  std::printf("[ odometry ] rgbd rotated gap: aligned at frame %d, SE(3) ATE %.4f m (unaligned %.4f m)\n",
              on.aligned_at, with.ate_rmse_m, without.ate_rmse_m);
  EXPECT_LT(with.ate_rmse_m, 0.03);
  EXPECT_GT(without.ate_rmse_m, 5.0 * with.ate_rmse_m);
}

// RGB-D over the textured wall along `path`, blind where `blind` says so, every segment starting at
// the origin. The poses are the refined ones at the end, all segments together.
struct ArchiveRun {
  int lost = 0, aligned = 0, last_segment = 0;
  int online_applied = 0;  // after the last map was joined
  int64_t joined_at = -1, online_applied_at = -1;  // the last ones
  size_t outside = 0;  // poses that are not in the final map
  double ate_m = 0.0;
  int64_t last_before_loss = -1, aligned_keyframe = -1;  // the first ones
  std::map<int64_t, std::vector<KeyframeObservation>> stored;
  GlobalBaStats global_ba;
  TrajectorySegment refined;
  std::vector<bool> in_map;
};

ArchiveRun runWithArchive(const OdometryConfig& config, int frames, const std::function<double(int)>& x,
                          const std::function<bool(int)>& blind,
                          const std::function<uint32_t(int)>& texture = [](int) { return 51u; }) {
  TexturedWall wall(51);
  uint32_t shown = 51;
  MonocularOdometry odometry(config, InitializerConfig{}, kFocal);
  odometry.enableDepth(kinectNoise());
  odometry.setCamera(std::make_shared<PinholeDistortion>(640, 480, Eigen::Vector4d(kFocal, kFocal, 320.0, 240.0),
                                                         std::vector<double>{0.0, 0.0, 0.0, 0.0, 0.0}));
  struct Posed {
    StampedPose truth;
    int64_t keyframe;
    Pose cam_from_keyframe;
  };
  std::vector<Posed> posed;
  ArchiveRun run;
  for (int i = 0; i < frames; ++i) {
    StampedPose pose;
    pose.timestamp_ns = stamp(i);
    pose.p = Eigen::Vector3d(x(i), 0.03 * std::sin(0.04 * i), 0.0);
    pose.R = Eigen::AngleAxisd(0.1 * std::sin(0.03 * i), Eigen::Vector3d::UnitY()).toRotationMatrix();
    if (texture(i) != shown) wall.setTexture(shown = texture(i));
    TrackedFrame f = wall.frame(pose);
    if (blind(i)) {
      f.features.clear();
      f.gray = cv::Mat::zeros(480, 640, CV_8UC1);
      f.depth_m = cv::Mat::zeros(480, 640, CV_32FC1);
    }
    const OdometryResult r = odometry.process(f);
    run.lost += r.event == OdometryEvent::TrackingLost ? 1 : 0;
    run.aligned += r.aligned ? 1 : 0;
    run.online_applied = r.aligned ? 0 : run.online_applied + (r.global_ba_applied ? 1 : 0);
    if (r.aligned) run.joined_at = r.reference_keyframe;
    if (r.global_ba_applied) run.online_applied_at = r.reference_keyframe;
    if (r.aligned && run.aligned_keyframe < 0) run.aligned_keyframe = r.reference_keyframe;
    if (r.has_pose && run.lost == 0) run.last_before_loss = r.reference_keyframe;
    run.last_segment = r.segment;
    if (r.has_pose) posed.push_back({pose, r.reference_keyframe, r.cam_from_reference});
  }
  odometry.finishOptimization();
  TrajectorySegment estimate, truth;
  for (const Posed& p : posed) {
    Pose cam_from_world;
    if (!odometry.refinedPose(p.keyframe, p.cam_from_keyframe, &cam_from_world)) continue;
    if (!odometry.inCurrentMap(p.keyframe)) ++run.outside;
    run.in_map.push_back(odometry.inCurrentMap(p.keyframe));
    estimate.push_back(worldFromCam(p.truth.timestamp_ns, cam_from_world));
    truth.push_back(p.truth);
  }
  EvaluationOptions rigid;
  rigid.with_scale = false;
  run.ate_m = evaluateSegment(estimate, truth, rigid).ate_rmse_m;
  run.refined = estimate;
  run.stored = odometry.storedObservations();
  run.global_ba = odometry.globalBaStats();
  return run;
}

OdometryConfig archiveConfig() {
  OdometryConfig config = synchronous();
  config.chain_segments = false;  // nothing but the merge can put the segments in one frame
  config.relocalize = false;
  return config;
}

TEST(MonocularOdometry, RgbdFindsALostMapAgainLongAfterTheLoss) {
  // The new segment first sees another part of the wall for longer than align_max_keyframes, then
  // comes back to where the first one was.
  const auto x = [](int i) { return i < 60 ? -1.2 + 0.01 * i : std::max(-1.1, 3.0 - 0.02 * std::max(0, i - 140)); };
  const auto blind = [](int i) { return i >= 60 && i < 80; };
  OdometryConfig config = archiveConfig();
  config.align_max_keyframes = 5;
  const ArchiveRun kept = runWithArchive(config, 380, x, blind);
  config.max_archived_maps = 0;  // the earlier behaviour
  const ArchiveRun dropped = runWithArchive(config, 380, x, blind);
  std::printf("[ odometry ] lost map found again: ATE %.4f m, without the archive %.4f m\n", kept.ate_m, dropped.ate_m);
  EXPECT_EQ(kept.lost, 1);
  EXPECT_EQ(kept.aligned, 1);
  EXPECT_EQ(kept.outside, 0u);
  EXPECT_LT(kept.ate_m, 0.05);
  EXPECT_EQ(dropped.aligned, 0);
  EXPECT_GT(dropped.ate_m, 0.5);
}

TEST(MonocularOdometry, RgbdFindsALostMapAmongManyOthers) {
  // Six more maps are lost, each of a place that looks different, before the camera comes back to the
  // first one: taking turns alone, a map would come up too rarely to be recognized three times.
  constexpr int kOther = 46, kReturn = 80 + 6 * kOther;
  const auto x = [&](int i) {
    if (i < 60) return -1.2 + 0.005 * i;
    if (i < kReturn) return 0.5 + 0.01 * ((i - 80) % kOther);
    return std::max(-1.1, 3.4 - 0.02 * std::max(0, i - kReturn - 40));
  };
  const auto blind = [&](int i) { return (i >= 60 && i < 80) || (i >= 80 && i < kReturn && (i - 80) % kOther >= 30); };
  const auto texture = [&](int i) { return i < 80 || i >= kReturn - 16 ? 51u : 100u + static_cast<uint32_t>((i - 80) / kOther); };
  OdometryConfig config = archiveConfig();
  config.align_max_keyframes = 2;
  const ArchiveRun run = runWithArchive(config, kReturn + 280, x, blind, texture);
  std::printf("[ odometry ] found among seven lost maps: %d merged, %zu poses outside\n", run.aligned, run.outside);
  EXPECT_EQ(run.lost, 7);
  EXPECT_EQ(run.last_segment, 7);
  EXPECT_EQ(run.aligned, 1);
  EXPECT_LT(run.outside, 6u * 30u + 1u);  // the other maps only
}

TEST(MonocularOdometry, RgbdMergesANewerMapIntoTheOlderFrame) {
  // Maps A and B do not overlap; the third segment starts on A (and joins it), then reaches B: B is
  // newer than the current map and has to move into its frame.
  const auto x = [](int i) {
    if (i < 70) return -1.2 + 0.008 * i;
    if (i < 170) return 3.0 + 0.002 * (i - 90);
    return std::min(3.1, -0.9 + 0.02 * std::max(0, i - 230));
  };
  const auto blind = [](int i) { return (i >= 70 && i < 90) || (i >= 170 && i < 190); };
  const ArchiveRun run = runWithArchive(archiveConfig(), 480, x, blind);
  std::printf("[ odometry ] three segments in one map: ATE %.4f m\n", run.ate_m);
  EXPECT_EQ(run.lost, 2);
  EXPECT_EQ(run.last_segment, 2);
  EXPECT_EQ(run.aligned, 2);
  EXPECT_EQ(run.outside, 0u);
  EXPECT_LT(run.ate_m, 0.05);
}

TEST(MonocularOdometry, GlobalBaTiesMergedMapsAndLeavesTheOthersAlone) {
  // As above: the first map is found again among others that stay lost.
  const auto x = [](int i) { return i < 60 ? -1.2 + 0.01 * i : std::max(-1.1, 3.0 - 0.02 * std::max(0, i - 140)); };
  const auto blind = [](int i) { return i >= 60 && i < 80; };
  OdometryConfig config = archiveConfig();
  config.align_max_keyframes = 5;
  config.global_ba = true;
  const ArchiveRun merged = runWithArchive(config, 380, x, blind);
  ASSERT_EQ(merged.aligned, 1);
  // The keyframe that found the lost map observes its landmarks.
  std::unordered_set<int64_t> old;
  for (const auto& [index, observations] : merged.stored) {
    if (index > merged.last_before_loss) continue;
    for (const KeyframeObservation& o : observations) old.insert(o.point);
  }
  int64_t first = -1;
  int across = 0;
  for (const auto& [index, observations] : merged.stored) {
    if (index <= merged.last_before_loss) continue;
    across = static_cast<int>(std::count_if(observations.begin(), observations.end(), [&](const KeyframeObservation& o) {
      return o.point >= kFirstLandmarkId && old.count(o.point) > 0;
    }));
    if (across == 0) continue;
    first = index;
    break;
  }
  std::printf("[ odometry ] global BA over merged maps: %d old landmarks in keyframe %d, merged at %d, ATE %.4f m, %s\n",
              across, static_cast<int>(first), static_cast<int>(merged.aligned_keyframe), merged.ate_m,
              merged.global_ba.termination.c_str());
  EXPECT_LE(first, merged.aligned_keyframe);
  EXPECT_GE(across, config.align_min_inliers);
  EXPECT_TRUE(merged.global_ba.success);
  EXPECT_EQ(merged.outside, 0u);
  EXPECT_LT(merged.ate_m, 0.05);

  // The camera never comes back: two maps, and only the last one is optimized.
  config.ba.num_threads = 1;  // reproducible bit for bit
  const ArchiveRun on = runWithArchive(config, 150, x, blind);
  config.global_ba = false;
  const ArchiveRun off = runWithArchive(config, 150, x, blind);
  ASSERT_TRUE(on.global_ba.success);
  ASSERT_EQ(on.refined.size(), off.refined.size());
  ASSERT_GT(on.outside, 0u);
  double inside = 0.0, outside = 0.0;
  for (size_t k = 0; k < on.refined.size(); ++k) {
    double& change = on.in_map[k] ? inside : outside;
    change = std::max(change, (on.refined[k].p - off.refined[k].p).norm());
  }
  EXPECT_EQ(outside, 0.0);
  EXPECT_GT(inside, 0.0);
}

// The map in use around a background global bundle adjustment: a lost map is found again and joined.
struct OnlineBaRun {
  int applied = 0, discarded = 0, added_meanwhile = 0;
  int aligned = 0, window_ba_after = 0;  // maps joined; window optimizations since then
  int compared = 0;                      // times that the window could be compared exactly
  double window_change = 0.0;             // of poses relative to the newest keyframe, by applying it
  double window_change_with_ba = 0.0, point_change_with_ba_px = 0.0;
  double pose_jump = 0.0;                 // of the camera relative to the newest keyframe, over that frame
  double point_change_px = 0.0;           // of the tracked points in the newest keyframe
  double error_before_px = 0.0, error_after_px = 0.0;  // landmarks in all keyframes, median
  double moved_m = 0.0;
  double ate_m = 0.0;  // all poses, following their keyframes; no optimization at the end
};

double landmarkErrorPx(const MonocularOdometry& odometry) {
  std::vector<double> errors;
  for (const auto& [index, observations] : odometry.storedObservations()) {
    Pose pose;
    if (!odometry.inCurrentMap(index) || !odometry.keyframePose(index, &pose)) continue;
    for (const KeyframeObservation& o : observations) {
      const auto it = odometry.inactiveMap().find(o.point);
      if (it == odometry.inactiveMap().end()) continue;
      const Eigen::Vector3d X = pose.R * it->second.position + pose.t;
      errors.push_back((X.head<2>() / X.z() - Eigen::Vector2d(o.x, o.y)).norm() * kFocal);
    }
  }
  if (errors.empty()) return 0.0;
  std::nth_element(errors.begin(), errors.begin() + static_cast<long>(errors.size() / 2), errors.end());
  return errors[errors.size() / 2];
}

// Blind from frame 60 to 79, then far away, then back at the start: the first map is found again. There
// the camera goes on moving to and fro.
struct OnlineBaScene {
  explicit OnlineBaScene(const OdometryConfig& config)
      : odometry(std::make_unique<MonocularOdometry>(config, InitializerConfig{}, kFocal)) {
    odometry->enableDepth(kinectNoise());
    odometry->setCamera(std::make_shared<PinholeDistortion>(
        640, 480, Eigen::Vector4d(kFocal, kFocal, 320.0, 240.0), std::vector<double>{0.0, 0.0, 0.0, 0.0, 0.0}));
  }
  static StampedPose pose(int i) {
    StampedPose p;
    p.timestamp_ns = stamp(i);
    const double x = i < 60 ? -1.2 + 0.01 * i : 3.0 - 0.02 * std::max(0, i - 140);
    p.p = Eigen::Vector3d(i < 345 ? x : -0.7 - 0.4 * std::cos(0.05 * (i - 345)), 0.03 * std::sin(0.04 * i), 0.0);
    p.R = Eigen::AngleAxisd(0.1 * std::sin(0.03 * i), Eigen::Vector3d::UnitY()).toRotationMatrix();
    return p;
  }
  TrackedFrame frame(int i, bool blind = false) {
    TrackedFrame f = wall.frame(pose(i));
    if (blind || (i >= 60 && i < 80)) {
      f.features.clear();
      f.gray = cv::Mat::zeros(480, 640, CV_8UC1);
      f.depth_m = cv::Mat::zeros(480, 640, CV_32FC1);
    }
    return f;
  }
  OdometryResult step(int i, bool blind = false) { return odometry->process(frame(i, blind)); }
  // Until a background global bundle adjustment runs; returns the next frame.
  int runUntilGlobalBa() {
    int i = 0;
    for (; i < 600 && !odometry->globalBaRunning(); ++i) {
      step(i);
      std::this_thread::sleep_for(std::chrono::milliseconds(15));  // the background has to keep up
    }
    EXPECT_TRUE(odometry->globalBaRunning());
    return i;
  }

  TexturedWall wall{51};
  std::unique_ptr<MonocularOdometry> odometry;
};

OnlineBaRun runOnlineBa(const OdometryConfig& config) {
  OnlineBaScene scene(config);
  MonocularOdometry& odometry = *scene.odometry;
  const auto relative = [](const Pose& a, const Pose& b) {  // a from b
    return Pose{a.R * b.R.transpose(), a.t - a.R * b.R.transpose() * b.t};
  };
  OnlineBaRun run;
  std::vector<std::pair<StampedPose, OdometryResult>> posed;
  int64_t started_at = -1;
  // In the background: slowly until the maps are joined, then as fast as possible, until it is done.
  for (int i = 0; i < 380 || (odometry.globalBaRunning() && i < 3000); ++i) {
    if (!config.synchronous_ba && run.aligned == 0) std::this_thread::sleep_for(std::chrono::milliseconds(15));
    const StampedPose pose = OnlineBaScene::pose(i);
    const TrackedFrame f = scene.frame(i);
    const std::deque<Keyframe> window = odometry.keyframes();
    const auto points = odometry.map();
    const double error = config.synchronous_ba ? landmarkErrorPx(odometry) : 0.0;
    const OdometryResult r = odometry.process(f);
    if (r.has_pose) posed.push_back({pose, r});
    if (odometry.globalBaRunning() && started_at < 0) started_at = odometry.keyframes().back().index;
    run.aligned += r.aligned ? 1 : 0;
    run.window_ba_after += run.aligned > 0 && r.ba_ran ? 1 : 0;
    run.discarded += r.global_ba_discarded.empty() ? 0 : 1;
    if (!r.global_ba_applied) continue;
    ++run.applied;
    run.moved_m = std::max(run.moved_m, r.global_ba_shift_m);
    if (started_at >= 0) run.added_meanwhile += static_cast<int>(window.back().index - started_at);
    started_at = -1;
    if (config.synchronous_ba) {
      run.error_before_px = error;
      run.error_after_px = landmarkErrorPx(odometry);
    }
    run.compared += r.ba_ran ? 0 : 1;
    // A window optimization collected in the same frame moves things a little as well.
    double& window_change = r.ba_ran ? run.window_change_with_ba : run.window_change;
    double& point_change_px = r.ba_ran ? run.point_change_with_ba_px : run.point_change_px;
    const Keyframe& newest = window.back();
    Pose now;
    EXPECT_TRUE(odometry.keyframePose(newest.index, &now));
    for (const Keyframe& kf : window) {
      Pose moved;
      EXPECT_TRUE(odometry.keyframePose(kf.index, &moved));
      const Pose was = relative(kf.cam_from_world, newest.cam_from_world), is = relative(moved, now);
      window_change = std::max({window_change, (was.t - is.t).norm(), (was.R - is.R).norm()});
    }
    for (const auto& [id, point] : odometry.map()) {
      const auto then = points.find(id);
      if (then == points.end()) continue;  // new in this frame
      const Eigen::Vector3d was = newest.cam_from_world.R * then->second.position + newest.cam_from_world.t;
      const Eigen::Vector3d is = now.R * point.position + now.t;
      point_change_px = std::max(point_change_px, (was.head<2>() / was.z() - is.head<2>() / is.z()).norm() * kFocal);
    }
    const OdometryResult& previous = posed[posed.size() - 2].second;
    const Pose before = relative(previous.cam_from_world, newest.cam_from_world);
    const Pose after = relative(r.cam_from_world, now);
    run.pose_jump = std::max(run.pose_jump, (before.centerInA() - after.centerInA()).norm());
  }
  odometry.finishOptimization();
  EXPECT_FALSE(odometry.globalBaStats().ran);  // none at the end: this is about the map in use
  TrajectorySegment estimate, truth;
  for (const auto& [pose, r] : posed) {
    Pose refined;
    if (!odometry.refinedPose(r.reference_keyframe, r.cam_from_reference, &refined)) continue;
    estimate.push_back(worldFromCam(pose.timestamp_ns, refined));
    truth.push_back(pose);
  }
  EvaluationOptions rigid;
  rigid.with_scale = false;
  run.ate_m = evaluateSegment(estimate, truth, rigid).ate_rmse_m;
  return run;
}

OdometryConfig onlineBaConfig() {
  OdometryConfig config = archiveConfig();
  config.align_max_keyframes = 5;
  config.global_ba = false;
  config.global_ba_online = true;
  config.ba.num_threads = 1;  // reproducible bit for bit
  return config;
}

TEST(MonocularOdometry, OnlineGlobalBaImprovesTheMapInUse) {
  OdometryConfig config = onlineBaConfig();
  const OnlineBaRun on = runOnlineBa(config);
  config.global_ba_online = false;
  const OnlineBaRun off = runOnlineBa(config);
  std::printf("[ odometry ] online global BA: applied %d times, moved by %.4f m; landmarks %.3f -> %.3f px; window changed "
              "by %.1e, tracked points by %.1e px, camera step %.4f m; ATE %.5f m (without %.5f m)\n",
              on.applied, on.moved_m, on.error_before_px, on.error_after_px, on.window_change, on.point_change_px,
              on.pose_jump, on.ate_m, off.ate_m);
  EXPECT_EQ(off.applied, 0);
  EXPECT_EQ(on.applied, on.aligned);
  EXPECT_EQ(on.discarded, 0);
  EXPECT_GT(on.moved_m, 1e-4);
  EXPECT_LT(on.error_after_px, on.error_before_px);
  EXPECT_GE(on.compared, 1);
  EXPECT_LT(on.window_change, 1e-9);
  EXPECT_LT(on.point_change_px, 1e-6);
  EXPECT_LT(on.pose_jump, 0.03);  // the camera moves 2 cm per frame
  EXPECT_LT(on.ate_m, off.ate_m);
}

TEST(MonocularOdometry, OnlineGlobalBaInTheBackgroundKeepsTheWindowTogether) {
  OdometryConfig config = onlineBaConfig();
  config.synchronous_ba = false;
  const OnlineBaRun run = runOnlineBa(config);
  std::printf("[ odometry ] in the background: applied %d times, %d discarded, %d keyframes added meanwhile, moved by "
              "%.4f m, window changed by %.1e / %.4f m, tracked points by %.1e / %.2f px, camera step %.4f m\n",
              run.applied, run.discarded, run.added_meanwhile, run.moved_m, run.window_change,
              run.window_change_with_ba, run.point_change_px, run.point_change_with_ba_px, run.pose_jump);
  ASSERT_GE(run.aligned, 1);
  EXPECT_GE(run.applied, 1);  // also when the frames come faster than the background gets idle
  EXPECT_LT(run.window_change, 1e-9);
  EXPECT_LT(run.point_change_px, 1e-6);
  // 2 cm of camera motion, and the correction itself: how much of it falls on this frame varies.
  EXPECT_LT(run.pose_jump, 0.025 + run.moved_m);
  EXPECT_LT(run.ate_m, 0.05);
}

TEST(MonocularOdometry, OnlineGlobalBaOfAMapThatIsGoneIsDiscarded) {
  // Reset while it runs, or destroyed: no result from the old map, and no waiting for the end.
  OdometryConfig config = onlineBaConfig();
  config.synchronous_ba = false;
  for (const bool destroy : {false, true}) {
    OnlineBaScene scene(config);
    auto& odometry = scene.odometry;
    int i = scene.runUntilGlobalBa();
    if (destroy) {
      const auto start = std::chrono::steady_clock::now();
      odometry.reset();
      const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      std::printf("[ odometry ] destroyed while a global BA was running: %.2f s\n", s);
      EXPECT_LT(s, 2.0);
      continue;
    }
    odometry->reset();
    const int64_t last = i;
    int applied = 0;
    std::string discarded;
    std::map<int64_t, Pose> poses;
    for (int64_t k = 0; k < 1000; ++k) {
      Pose pose;
      if (odometry->keyframePose(k, &pose)) poses[k] = pose;
    }
    for (; i < last + 200 && (odometry->globalBaRunning() || i < last + 5); ++i) {
      const OdometryResult r = scene.step(i);
      applied += r.global_ba_applied ? 1 : 0;
      discarded += r.global_ba_discarded;
    }
    std::printf("[ odometry ] reset while a global BA was running: \"%s\"\n", discarded.c_str());
    EXPECT_EQ(applied, 0);
    EXPECT_EQ(discarded, "the map has changed");
    for (const auto& [k, pose] : poses) {
      Pose now;
      ASSERT_TRUE(odometry->keyframePose(k, &now));
      EXPECT_EQ(now.t, pose.t);
    }
  }
}

TEST(MonocularOdometry, WithoutTheOnlineGlobalBaTheWindowIsOptimizedOnAfterAMerge) {
  OdometryConfig config = onlineBaConfig();
  config.synchronous_ba = false;
  config.global_ba_online = false;
  const OnlineBaRun run = runOnlineBa(config);
  std::printf("[ odometry ] switched off, in the background: %d maps joined, %d window optimizations since\n", run.aligned,
              run.window_ba_after);
  ASSERT_GE(run.aligned, 1);
  EXPECT_EQ(run.applied + run.discarded, 0);
  EXPECT_GE(run.window_ba_after, 3);
}

TEST(MonocularOdometry, OnlineGlobalBaFollowsALoop) {
  // The (false) loop of GlobalBaKeepsTheMatchesOfAClosedLoop: whether the result is taken does not matter.
  const auto along = [](int i) {
    StampedPose p;
    p.timestamp_ns = stamp(i);
    p.p = Eigen::Vector3d(-1.0 + std::min(0.5 * i / kFps, 4.0), 0.03 * std::sin(1.1 * i / kFps), 0.0);
    return p;
  };
  OdometryConfig config = synchronous();
  config.loop_min_gap = 15;
  config.loop_max_drift_chi2 = 0.0;
  config.global_ba = false;
  config.global_ba_online = true;
  const ReuseRun run = runWall(config, along, 300, -1, true);
  std::printf("[ odometry ] %d loops closed, %d online global BAs\n", run.loops_closed, run.online_ended);
  ASSERT_GE(run.loops_closed, 1);
  EXPECT_GE(run.online_ended, 1);
}

TEST(MonocularOdometry, OnlineGlobalBaFollowsAMergeWithANewerMap) {
  // As in RgbdMergesANewerMapIntoTheOlderFrame: the second time the archived map is the one that moves.
  const auto x = [](int i) {
    if (i < 70) return -1.2 + 0.008 * i;
    if (i < 170) return 3.0 + 0.002 * (i - 90);
    return i < 460 ? std::min(3.1, -0.9 + 0.02 * std::max(0, i - 230)) : 3.1 - 0.01 * (i - 460);
  };
  const auto blind = [](int i) { return (i >= 70 && i < 90) || (i >= 170 && i < 190); };
  OdometryConfig config = archiveConfig();
  config.global_ba = false;
  config.global_ba_online = true;
  const ArchiveRun run = runWithArchive(config, 560, x, blind);
  std::printf("[ odometry ] online global BA after a newer map was joined: %d applied, ATE %.4f m\n", run.online_applied,
              run.ate_m);
  EXPECT_EQ(run.aligned, 2);
  EXPECT_GE(run.online_applied, 1);
  EXPECT_GE(run.online_applied_at, run.joined_at + 5);  // not the one that the first merge had asked for
  EXPECT_EQ(run.outside, 0u);
  EXPECT_LT(run.ate_m, 0.05);
}

TEST(MonocularOdometry, OnlineGlobalBaIsDiscardedWhenANewMapStarts) {
  OdometryConfig config = onlineBaConfig();
  config.synchronous_ba = false;
  OnlineBaScene scene(config);
  const int from = scene.runUntilGlobalBa();
  bool lost = false;
  int applied = 0;
  std::string discarded;
  for (int i = from; i < from + 200 && (discarded.empty() || i < from + 10); ++i) {
    const OdometryResult r = scene.step(i, i < from + 2);
    lost = lost || r.event == OdometryEvent::TrackingLost;
    applied += r.global_ba_applied ? 1 : 0;
    if (discarded.empty()) discarded = r.global_ba_discarded;
  }
  EXPECT_TRUE(lost);
  EXPECT_EQ(applied, 0);
  EXPECT_EQ(discarded, "the map has changed");
}

TEST(MonocularOdometry, OnlineGlobalBaStartsAgainAfterARelocalization) {
  // Lost and found again while it runs: the new window hangs on the old landmarks, not on the window that
  // the result would move it with.
  OdometryConfig config = onlineBaConfig();
  config.synchronous_ba = false;
  config.relocalize = true;
  config.relocalize_max_frames = 30;
  OnlineBaScene scene(config);
  const int from = scene.runUntilGlobalBa();
  bool relocalized = false, running = false;
  std::vector<std::string> outcomes;
  for (int i = from; i < from + 1500 && outcomes.size() < 2; ++i) {
    if (relocalized) std::this_thread::sleep_for(std::chrono::milliseconds(15));
    const OdometryResult r = scene.step(i, i < from + 2);
    if (r.event == OdometryEvent::Relocalized) {
      relocalized = true;
      running = outcomes.empty();
    }
    if (r.global_ba_applied) outcomes.push_back("applied");
    if (!r.global_ba_discarded.empty()) outcomes.push_back(r.global_ba_discarded);
  }
  std::printf("[ odometry ] relocalized %s a global BA was running:", running ? "while" : "NOT while");
  for (const std::string& o : outcomes) std::printf(" \"%s\"", o.c_str());
  std::printf("\n");
  ASSERT_TRUE(relocalized);
  ASSERT_TRUE(running);
  EXPECT_EQ(outcomes, (std::vector<std::string>{"the map has changed", "applied"}));
}

TEST(MonocularOdometry, GlobalBaGetsTheLandmarksOfTheLastKeyframe) {
  // The run ends while the background still works on the last keyframe.
  OdometryConfig config;
  config.reuse_mode = "rgbd";
  config.global_ba = true;
  TexturedWall wall(51);
  MonocularOdometry odometry(config, InitializerConfig{}, kFocal);
  odometry.enableDepth(kinectNoise());
  odometry.setCamera(std::make_shared<PinholeDistortion>(640, 480, Eigen::Vector4d(kFocal, kFocal, 320.0, 240.0),
                                                         std::vector<double>{0.0, 0.0, 0.0, 0.0, 0.0}));
  int64_t last = -1;
  for (int i = 0; i < 240 && last < 0; ++i) {
    const OdometryResult r = odometry.process(wall.frame(outAndBack(i)));
    if (i >= 60 && r.keyframe_inserted) last = odometry.keyframes().back().index;
    std::this_thread::sleep_for(std::chrono::milliseconds(last < 0 ? 40 : 0));
  }
  ASSERT_GE(last, 0);
  odometry.finishOptimization();
  ASSERT_TRUE(odometry.storedObservations().count(last));
  const auto& stored = odometry.storedObservations().at(last);
  EXPECT_TRUE(std::any_of(stored.begin(), stored.end(), [](const auto& o) { return o.point >= kFirstLandmarkId; }));
  EXPECT_TRUE(odometry.globalBaStats().success);
}

TEST(MonocularOdometry, DoesNotAlignWithoutAMatchingScene) {
  // The same run, but the new segment sees a different wall (another texture): nothing to find.
  OdometryConfig config = synchronous();
  config.align_by_tracks = false;
  TexturedWall wall(51);
  MonocularOdometry odometry(config, InitializerConfig{}, kFocal);
  odometry.setCamera(std::make_shared<PinholeDistortion>(640, 480, Eigen::Vector4d(kFocal, kFocal, 320.0, 240.0),
                                                         std::vector<double>{0.0, 0.0, 0.0, 0.0, 0.0}));
  int aligned = 0, lost = 0;
  for (int i = 0; i < 250; ++i) {
    if (i == 150) wall.setTexture(77);
    TrackedFrame f = wall.frame(outAndBack(i));
    f.depth_m = cv::Mat();
    for (auto& feature : f.features) feature.depth_m = 0.0f;
    if (i >= 100 && i < 150) f.features.clear();
    const OdometryResult r = odometry.process(f);
    aligned += r.aligned ? 1 : 0;
    lost += r.event == OdometryEvent::TrackingLost ? 1 : 0;
  }
  EXPECT_EQ(lost, 1);
  EXPECT_EQ(aligned, 0);
}

TEST(MonocularOdometry, ChainsTheSegmentAfterALoss) {
  // Two frames without features force a tracking loss in the middle of the run. The tracks go on
  // through it here; `by_tracks` lets them tie the new map to the old one, otherwise the chaining
  // heuristic (last good pose and scene depth) places it.
  const auto blank = [](int i) { return i == 120 || i == 121; };
  const auto runWith = [&](bool chain, bool by_tracks) {
    OdometryConfig config = synchronous();
    config.chain_segments = chain;
    config.align_by_tracks = by_tracks;
    SyntheticSequence sequence(slab(31), sideways, 31);
    return run(sequence, config, 260, blank);
  };
  const RunStats chained = runWith(true, false);
  const RunStats unchained = runWith(false, false);
  const RunStats tracked = runWith(true, true);
  EXPECT_EQ(chained.lost, 1);
  EXPECT_EQ(chained.chained, 1);
  EXPECT_EQ(tracked.chained, 1);

  // One alignment for the whole run: only a chained trajectory stays consistent.
  const SegmentEvaluation c = evaluateSegment(chained.estimate, chained.truth, EvaluationOptions{});
  const SegmentEvaluation u = evaluateSegment(unchained.estimate, unchained.truth, EvaluationOptions{});
  const SegmentEvaluation t = evaluateSegment(tracked.estimate, tracked.truth, EvaluationOptions{});
  std::printf("[ odometry ] after a loss, single alignment: chained ATE %.3f m (%.1f%%), unchained %.3f m, "
              "aligned by the tracks that go on %.3f m (%.1f%%)\n",
              c.ate_rmse_m, 100 * c.ate_rmse_m / c.length_m, u.ate_rmse_m, t.ate_rmse_m,
              100 * t.ate_rmse_m / t.length_m);
  EXPECT_LT(c.ate_rmse_m, 0.03 * c.length_m);
  EXPECT_GT(u.ate_rmse_m, 3.0 * c.ate_rmse_m);
  EXPECT_LT(t.ate_rmse_m, c.ate_rmse_m);  // the measured transform beats the guess
}

}  // namespace
}  // namespace anchora
