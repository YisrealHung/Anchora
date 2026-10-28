// Copyright 2026 MyVO contributors. SPDX-License-Identifier: Apache-2.0
#include "myvo/evaluation/trajectory.hpp"
#include "myvo/odometry/monocular_odometry.hpp"

#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <string>

namespace myvo {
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
  EXPECT_GE(run(sequence, config, 270).lost, 1);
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
};

// RGB-D run where frame `bad` has more than half of its observations moved to random
// places (a blurred frame: the PnP inlier ratio drops under the limit, the pose is still
// determined by the rest). depth_factor scales that frame's depths.
RgbdRun runWithBadFrame(const OdometryConfig& config, double depth_factor, int bad = 60) {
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
  return run;
}

TEST(MonocularOdometry, RgbdReanchorsInsteadOfStartingANewSegment) {
  const RgbdRun run = runWithBadFrame(synchronous(), 1.0);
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

TEST(MonocularOdometry, RgbdWithoutReanchoringTheBadFrameStartsANewSegment) {
  // Control for the test above.
  OdometryConfig config = synchronous();
  config.reanchor_min_inliers = 0;
  const RgbdRun run = runWithBadFrame(config, 1.0);
  ASSERT_GE(run.events.size(), 2u);
  EXPECT_EQ(run.events[1], OdometryEvent::TrackingLost);
  EXPECT_GE(run.last_segment, 1);
}

TEST(MonocularOdometry, RgbdDoesNotReanchorOnDepthsThatContradictThePose) {
  // Depths 30% off on the bad frame: the depth check must refuse the pose.
  const RgbdRun run = runWithBadFrame(synchronous(), 1.3);
  ASSERT_GE(run.events.size(), 2u);
  EXPECT_EQ(run.events[1], OdometryEvent::TrackingLost);
}

TEST(MonocularOdometry, RgbdWithoutProbationTracksRightAfterInitialization) {
  // Without the probation, a bad frame 3 frames after the start is re-anchored.
  OdometryConfig config = synchronous();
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

TEST(MonocularOdometry, ChainsTheSegmentAfterALoss) {
  // Two frames without features force a tracking loss in the middle of the run.
  SyntheticSequence sequence(slab(31), sideways, 31);
  const auto blank = [](int i) { return i == 120 || i == 121; };
  const RunStats chained = run(sequence, synchronous(), 260, blank);
  EXPECT_EQ(chained.lost, 1);
  EXPECT_EQ(chained.chained, 1);

  OdometryConfig unchained_config = synchronous();
  unchained_config.chain_segments = false;
  SyntheticSequence again(slab(31), sideways, 31);
  const RunStats unchained = run(again, unchained_config, 260, blank);

  // One alignment for the whole run: only a chained trajectory stays consistent.
  const SegmentEvaluation c = evaluateSegment(chained.estimate, chained.truth, EvaluationOptions{});
  const SegmentEvaluation u = evaluateSegment(unchained.estimate, unchained.truth, EvaluationOptions{});
  std::printf("[ odometry ] after a loss, single alignment: chained ATE %.3f m (%.1f%%), unchained %.3f m\n",
              c.ate_rmse_m, 100 * c.ate_rmse_m / c.length_m, u.ate_rmse_m);
  EXPECT_LT(c.ate_rmse_m, 0.03 * c.length_m);
  EXPECT_GT(u.ate_rmse_m, 3.0 * c.ate_rmse_m);
}

}  // namespace
}  // namespace myvo
