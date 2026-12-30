// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/optimization/window_optimizer.hpp"

#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace anchora {
namespace {

constexpr double kFocal = 500.0;

// Six keyframes moving sideways; every point is "born" (hosted) at some keyframe and
// observed from there on, like tracks of a real front end.
struct Window {
  std::deque<Keyframe> keyframes;
  std::unordered_map<int64_t, MapPoint> map;
  std::vector<Pose> truth;
  std::unordered_map<int64_t, Eigen::Vector3d> true_points;
};

Window makeWindow(double noise_px, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> u(-1.0, 1.0), depth(3.0, 7.0);
  std::uniform_int_distribution<int> host(0, 3);
  std::normal_distribution<double> noise(0.0, noise_px / kFocal);
  Window w;
  for (int i = 0; i < 6; ++i) {
    Pose cam_from_world;
    cam_from_world.R = Eigen::AngleAxisd(0.03 * i, Eigen::Vector3d::UnitY()).toRotationMatrix();
    const Eigen::Vector3d center(0.15 * i, 0.02 * i, 0.03 * i);
    cam_from_world.t = -cam_from_world.R * center;
    w.truth.push_back(cam_from_world);
    Keyframe kf;
    kf.index = i;
    kf.timestamp_ns = i;
    kf.cam_from_world = cam_from_world;
    w.keyframes.push_back(kf);
  }
  for (int64_t id = 0; id < 240; ++id) {
    const double z = depth(rng);
    const Eigen::Vector3d X(u(rng) * 0.5 * z + 0.4, u(rng) * 0.4 * z, z);
    const int h = host(rng);
    MapPoint point;
    point.position = X;
    point.first_keyframe = h;
    w.map[id] = point;
    w.true_points[id] = X;
    for (int i = h; i < 6; ++i) {
      const Eigen::Vector3d p = w.truth[static_cast<size_t>(i)].apply(X);
      w.keyframes[static_cast<size_t>(i)].observations[id] =
          p.head<2>() / p.z() + Eigen::Vector2d(noise(rng), noise(rng));
    }
  }
  return w;
}

void perturb(Window& w, const std::unordered_set<int64_t>& fixed, double amount, uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<double> n(0.0, amount);
  for (auto& kf : w.keyframes) {
    if (fixed.count(kf.index)) continue;
    Eigen::Matrix<double, 6, 1> v = poseToVector(kf.cam_from_world);
    for (int k = 0; k < 6; ++k) v[k] += n(rng);
    kf.cam_from_world = vectorToPose(v);
  }
  for (auto& [id, point] : w.map) {
    point.position += Eigen::Vector3d(n(rng), n(rng), n(rng)) * 5.0;
  }
}

double poseDistance(const Pose& a, const Pose& b) { return (poseToVector(a) - poseToVector(b)).norm(); }

BaConfig thorough() {
  BaConfig c;
  c.max_iterations = 100;
  c.outlier_px = 1e9;  // keep every observation so the problems stay comparable
  return c;
}

TEST(PoseVector, RoundTrip) {
  Pose p;
  p.R = Eigen::AngleAxisd(0.4, Eigen::Vector3d(1, -2, 0.5).normalized()).toRotationMatrix();
  p.t = Eigen::Vector3d(0.1, -0.2, 0.3);
  const Pose q = vectorToPose(poseToVector(p));
  EXPECT_TRUE(q.R.isApprox(p.R, 1e-12));
  EXPECT_TRUE(q.t.isApprox(p.t, 1e-12));
}

TEST(WindowOptimizer, ConvergesToTheTruthWithoutNoise) {
  Window w = makeWindow(0.0, 1);
  const std::unordered_set<int64_t> fixed = {0, 1};
  perturb(w, fixed, 0.01, 2);
  WindowOptimizer optimizer(thorough(), kFocal);
  const BaStats stats = optimizer.optimize(w.keyframes, w.map, fixed);
  EXPECT_GT(stats.residuals, 500);
  EXPECT_LT(stats.final_cost, 1e-12 + 1e-6 * stats.initial_cost);
  for (size_t i = 0; i < w.keyframes.size(); ++i) EXPECT_LT(poseDistance(w.keyframes[i].cam_from_world, w.truth[i]), 1e-6);
}

TEST(WindowOptimizer, MarginalizationPreservesTheOptimum) {
  // Gauge fixed by the two newest keyframes so the oldest pose itself gets marginalized.
  Window w = makeWindow(0.5, 3);
  const std::unordered_set<int64_t> fixed = {4, 5};
  WindowOptimizer optimizer(thorough(), kFocal);
  optimizer.optimize(w.keyframes, w.map, fixed);
  std::vector<Pose> optimum;
  for (const auto& kf : w.keyframes) optimum.push_back(kf.cam_from_world);

  // Fold keyframe 0 and the points it hosts into a prior, then drop it.
  optimizer.marginalizeOldest(w.keyframes, w.map, fixed);
  const MarginalizationPrior& prior = optimizer.prior();
  ASSERT_EQ(prior.keyframes, (std::vector<int64_t>{1, 2, 3}));
  EXPECT_EQ(prior.J.rows(), 18);  // full rank: the fixed keyframes remove the gauge
  w.keyframes.pop_front();

  // The reduced problem must have the same minimizer for the remaining poses.
  perturb(w, fixed, 0.005, 4);
  optimizer.optimize(w.keyframes, w.map, fixed);
  for (size_t i = 0; i < w.keyframes.size(); ++i) {
    EXPECT_LT(poseDistance(w.keyframes[i].cam_from_world, optimum[i + 1]), 1e-5) << "keyframe " << i + 1;
  }
}

TEST(WindowOptimizer, MarginalizationPreservesTheOptimumThroughAHalfTurn) {
  // The rotation vector jumps from +pi to -pi where the camera has turned by half a turn from
  // the first view (walking back along a corridor): the prior must not see that as motion.
  // The world is turned so that keyframe `at` is half a turn (or 1.5 rad, the control) from it:
  // the perturbation then takes that keyframe across the jump.
  for (const auto& [turn, at] : std::vector<std::pair<double, size_t>>{{1.5, 2}, {M_PI, 1}, {M_PI, 2}, {M_PI, 3}}) {
    Window w = makeWindow(0.5, 3);
    const Eigen::Matrix3d world =
        Eigen::AngleAxisd(turn, Eigen::Vector3d(0.02, 1.0, -0.03).normalized()).toRotationMatrix() * w.truth[at].R;
    for (auto& kf : w.keyframes) kf.cam_from_world.R = kf.cam_from_world.R * world.transpose();
    for (auto& entry : w.map) entry.second.position = world * entry.second.position;
    const std::unordered_set<int64_t> fixed = {4, 5};
    WindowOptimizer optimizer(thorough(), kFocal);
    optimizer.optimize(w.keyframes, w.map, fixed);
    std::vector<Pose> optimum;
    for (const auto& kf : w.keyframes) optimum.push_back(kf.cam_from_world);

    // Twice, so that a prior is also folded into the next one.
    for (int64_t gone = 0; gone < 2; ++gone) {
      optimizer.marginalizeOldest(w.keyframes, w.map, fixed);
      w.keyframes.pop_front();
      perturb(w, fixed, 0.005, 4);
      optimizer.optimize(w.keyframes, w.map, fixed);
      for (size_t i = 0; i < w.keyframes.size(); ++i) {
        const Pose& expected = optimum[i + static_cast<size_t>(gone) + 1];
        const Pose& actual = w.keyframes[i].cam_from_world;
        // The second time the first prior is no longer at its linearization point: looser.
        const double tolerance = gone == 0 ? 1e-5 : 1e-3;
        EXPECT_LT(Eigen::AngleAxisd(expected.R.transpose() * actual.R).angle(), tolerance)
            << "turn " << turn << " at " << at << ", keyframe " << w.keyframes[i].index;
        EXPECT_LT((expected.t - actual.t).norm(), tolerance)
            << "turn " << turn << " at " << at << ", keyframe " << w.keyframes[i].index;
      }
    }
  }
}

TEST(WindowOptimizer, MarginalizationPreservesTheOptimumWhenTheWorldMoves) {
  Window w = makeWindow(0.5, 3);
  const std::unordered_set<int64_t> fixed = {4, 5};
  WindowOptimizer optimizer(thorough(), kFocal);
  optimizer.optimize(w.keyframes, w.map, fixed);
  optimizer.marginalizeOldest(w.keyframes, w.map, fixed);
  w.keyframes.pop_front();

  const Eigen::Matrix3d R = Eigen::AngleAxisd(0.4, Eigen::Vector3d(0.3, 1.0, -0.2).normalized()).toRotationMatrix();
  const Eigen::Vector3d t(2.0, -1.0, 3.0);
  for (auto& kf : w.keyframes) {
    kf.cam_from_world.R = kf.cam_from_world.R * R.transpose();
    kf.cam_from_world.t -= kf.cam_from_world.R * t;
  }
  for (auto& entry : w.map) entry.second.position = R * entry.second.position + t;
  optimizer.moveWorld(R, t);
  std::vector<Pose> optimum;
  for (const auto& kf : w.keyframes) optimum.push_back(kf.cam_from_world);

  perturb(w, fixed, 0.005, 4);
  optimizer.optimize(w.keyframes, w.map, fixed);
  for (size_t i = 0; i < w.keyframes.size(); ++i) {
    EXPECT_LT(poseDistance(w.keyframes[i].cam_from_world, optimum[i]), 1e-5) << "keyframe " << i + 1;
  }
}

TEST(WindowOptimizer, WithoutThePriorTheOptimumMoves) {
  // Control for the test above: dropping keyframe 0 instead of marginalizing it loses
  // information, so the remaining poses settle somewhere else.
  Window w = makeWindow(0.5, 3);
  const std::unordered_set<int64_t> fixed = {4, 5};
  WindowOptimizer optimizer(thorough(), kFocal);
  optimizer.optimize(w.keyframes, w.map, fixed);
  std::vector<Pose> optimum;
  for (const auto& kf : w.keyframes) optimum.push_back(kf.cam_from_world);
  w.keyframes.pop_front();
  optimizer.optimize(w.keyframes, w.map, fixed);
  double moved = 0.0;
  for (size_t i = 0; i < w.keyframes.size(); ++i) {
    moved = std::max(moved, poseDistance(w.keyframes[i].cam_from_world, optimum[i + 1]));
  }
  EXPECT_GT(moved, 1e-4);
}

TEST(WindowOptimizer, MarginalizationRetiresUsedObservations) {
  Window w = makeWindow(0.0, 5);
  const std::unordered_set<int64_t> fixed = {0, 1};
  WindowOptimizer optimizer(BaConfig{}, kFocal);
  optimizer.marginalizeOldest(w.keyframes, w.map, fixed);
  for (const auto& [id, point] : w.map) {
    // Points seen by keyframe 0 had all their window observations folded into the prior.
    EXPECT_EQ(point.marginalized_until, point.first_keyframe == 0 ? 5 : -1) << id;
  }
  // Keyframe 0 was fixed, so only points were marginalized: keyframe 1 is fixed too and
  // the prior covers keyframes 2..5.
  EXPECT_EQ(optimizer.prior().keyframes, (std::vector<int64_t>{2, 3, 4, 5}));
}

TEST(WindowOptimizer, PointsStayVariableAfterTheirHostLeaves) {
  // A point marginalized with keyframe 0 becomes a variable again once two newer
  // keyframes observe it.
  Window w = makeWindow(0.0, 7);
  const std::unordered_set<int64_t> fixed = {0, 1};
  WindowOptimizer optimizer(thorough(), kFocal);
  optimizer.marginalizeOldest(w.keyframes, w.map, fixed);
  w.keyframes.pop_front();
  int64_t id = -1;
  for (const auto& [pid, point] : w.map) {
    if (point.marginalized_until == 5) id = pid;
  }
  ASSERT_GE(id, 0);
  const Eigen::Vector3d truth = w.true_points.at(id);
  for (int i = 6; i < 8; ++i) {
    Keyframe kf;
    kf.index = i;
    kf.cam_from_world.t = Eigen::Vector3d(-0.15 * i, 0, 0);
    const Eigen::Vector3d p = kf.cam_from_world.apply(truth);
    kf.observations[id] = p.head<2>() / p.z();
    w.keyframes.push_back(kf);
  }
  w.map.at(id).position += Eigen::Vector3d(0.05, -0.05, 0.1);
  optimizer.optimize(w.keyframes, w.map, {1, 6, 7});
  EXPECT_LT((w.map.at(id).position - truth).norm(), 1e-6);
}

// Keyframe 1 shares no tracked points with the fixed keyframe 0: only landmarks from the
// older map (anchors) say where it is.
double anchoredKeyframeError(double prior_weight, bool fixed) {
  std::mt19937 rng(8);
  std::uniform_real_distribution<double> u(-1.0, 1.0), depth(1.5, 3.5);
  std::deque<Keyframe> keyframes(2);
  keyframes[0].index = 0;
  keyframes[1].index = 1;
  Pose truth;
  truth.R = Eigen::AngleAxisd(0.1, Eigen::Vector3d::UnitY()).toRotationMatrix();
  truth.t = Eigen::Vector3d(-0.3, 0.02, 0.05);
  std::unordered_map<int64_t, LandmarkAnchor> anchors;
  for (int64_t id = 0; id < 60; ++id) {
    const double z = depth(rng);
    const Eigen::Vector3d X(u(rng) * 0.5 * z, u(rng) * 0.4 * z, z);
    LandmarkAnchor a;
    a.position = X;
    a.information = prior_weight * Eigen::Matrix3d::Identity() * 1e4;  // about 1 cm
    a.fixed = fixed;
    anchors[id] = a;
    const Eigen::Vector3d p = truth.apply(X);
    keyframes[1].landmark_observations[id] = p.head<2>() / p.z();
    keyframes[1].landmark_depths[id] = p.z();
  }
  keyframes[1].cam_from_world = truth;
  keyframes[1].cam_from_world.t += Eigen::Vector3d(0.05, -0.03, 0.04);  // drifted by about 7 cm
  BaConfig config;
  config.use_depth = true;
  config.max_iterations = 50;
  WindowOptimizer optimizer(config, kFocal);
  std::unordered_map<int64_t, MapPoint> map;
  const BaStats stats = optimizer.optimize(keyframes, map, {0}, &anchors);
  EXPECT_EQ(stats.landmark_residuals, 120);
  return (keyframes[1].cam_from_world.t - truth.t).norm();
}

TEST(WindowOptimizer, LandmarkAnchorsPullADriftedKeyframeBack) {
  EXPECT_LT(anchoredKeyframeError(1.0, false), 1e-3);
  EXPECT_LT(anchoredKeyframeError(0.0, true), 1e-6);  // frozen landmarks: exact
}

// A camera that turns about in front of a wall, with few tracks that end soon. The window slides over
// `steps` keyframes, `from_origin` away from the origin of the world. Returns the poses the keyframes left with
// (or have at the end), relative to the first, and in `largest_shift` the most an optimization moved the newest one.
std::vector<Pose> slideWindow(double from_origin, int steps, double* largest_shift) {
  std::mt19937 rng(21);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  std::normal_distribution<double> noise(0.0, 1.0);
  const Eigen::Vector3d offset = from_origin * Eigen::Vector3d(0.8, 0.1, -0.6).normalized();
  const auto truthAt = [&](int i) {
    Pose p;
    p.R = Eigen::AngleAxisd(0.06 * i, Eigen::Vector3d::UnitY()).toRotationMatrix().transpose();
    p.t = -(p.R * (Eigen::Vector3d(0.3 * std::sin(0.1 * i), 0.0, 0.3 * std::cos(0.1 * i)) + offset));
    return p;
  };
  BaConfig config;
  config.use_depth = true;
  WindowOptimizer optimizer(config, kFocal);
  std::deque<Keyframe> window;
  std::unordered_map<int64_t, MapPoint> map;
  std::unordered_map<int64_t, Eigen::Vector3d> alive;  // the true points still tracked
  std::unordered_set<int64_t> fixed = {0};
  std::vector<Pose> out(static_cast<size_t>(steps));
  int64_t next_id = 0;
  *largest_shift = 0.0;
  for (int i = 0; i < steps; ++i) {
    const Pose truth = truthAt(i);
    Keyframe kf;
    kf.index = i;
    kf.cam_from_world = truth;
    if (i > 0) {  // the motion since the last keyframe, on top of its estimate
      const Pose before = truthAt(i - 1), estimate = window.back().cam_from_world;
      const Eigen::Matrix3d R = truth.R * before.R.transpose();
      kf.cam_from_world = {R * estimate.R, R * (estimate.t - before.t) + truth.t};
    }
    const auto observe = [&](int64_t id, const Eigen::Vector3d& X) {
      const Eigen::Vector3d p = truth.apply(X);
      const Eigen::Vector2d n = p.head<2>() / p.z();
      if (p.z() < 0.5 || std::abs(n.x()) > 0.6 || std::abs(n.y()) > 0.45) return false;
      kf.observations[id] = n + 0.5 / kFocal * Eigen::Vector2d(noise(rng), noise(rng));
      kf.depths[id] = p.z() + (0.0015 + 0.0019 * p.z() * p.z()) * noise(rng);
      return true;
    };
    for (auto it = alive.begin(); it != alive.end();) it = observe(it->first, it->second) ? std::next(it) : alive.erase(it);
    while (alive.size() < 50) {
      const double z = 1.8 + 0.6 * u(rng);
      const Eigen::Vector3d X = truth.R.transpose() * (Eigen::Vector3d(0.6 * u(rng) * z, 0.45 * u(rng) * z, z) - truth.t);
      const int64_t id = next_id++;
      if (!observe(id, X)) continue;
      alive[id] = X;
      const Eigen::Vector3d seen = Eigen::Vector3d(kf.observations[id].x(), kf.observations[id].y(), 1.0) * kf.depths[id];
      MapPoint point;
      point.position = kf.cam_from_world.R.transpose() * (seen - kf.cam_from_world.t);
      point.first_keyframe = i;
      map[id] = point;
    }
    window.push_back(kf);
    const Eigen::Vector3d before = window.back().cam_from_world.centerInA();
    optimizer.optimize(window, map, fixed);
    if (i > 0) *largest_shift = std::max(*largest_shift, (window.back().cam_from_world.centerInA() - before).norm());
    if (window.size() > 8) {
      optimizer.marginalizeOldest(window, map, fixed);
      fixed.erase(window.front().index);
      out[static_cast<size_t>(window.front().index)] = window.front().cam_from_world;
      window.pop_front();
    }
  }
  for (const Keyframe& kf : window) out[static_cast<size_t>(kf.index)] = kf.cam_from_world;
  for (Pose& p : out) p.t += p.R * offset;
  return out;
}

TEST(WindowOptimizer, TheOriginOfTheWorldMayBeFarAway) {
  // After a walk of 40 m the window is far from the origin. That changes nothing about what it sees.
  double near_shift = 0.0, far_shift = 0.0;
  const std::vector<Pose> near = slideWindow(0.0, 120, &near_shift), far = slideWindow(40.0, 120, &far_shift);
  EXPECT_LT(near_shift, 0.03);
  EXPECT_LT(far_shift, 0.03);
  double apart = 0.0;
  for (size_t i = 0; i < near.size(); ++i) apart = std::max(apart, (near[i].centerInA() - far[i].centerInA()).norm());
  EXPECT_LT(apart, 0.01);
  std::printf("[ window  ] largest shift %.3f m at the origin, %.3f m far away; the paths are %.3f m apart\n", near_shift,
              far_shift, apart);
}

// Sensor depths for every observation of the window, `scale` times the true ones.
void addDepths(Window& w, double scale = 1.0) {
  std::mt19937 rng(77);
  std::normal_distribution<double> noise(0.0, 1.0);
  for (size_t i = 0; i < w.keyframes.size(); ++i) {
    for (const auto& entry : w.keyframes[i].observations) {
      const double z = w.truth[i].apply(w.true_points.at(entry.first)).z();
      w.keyframes[i].depths[entry.first] = scale * z + (0.0015 + 0.0019 * z * z) * noise(rng);
    }
  }
}

// The first `n` keyframes leave the window and become older ones that hold what they saw.
OuterKeyframes leave(Window& w, int n) {
  OuterKeyframes outer;
  for (int k = 0; k < n; ++k) {
    const Keyframe& kf = w.keyframes.front();
    outer.poses[kf.index] = kf.cam_from_world;
    for (const auto& [id, x] : kf.observations) {
      const auto depth = kf.depths.find(id);
      outer.views.push_back({id, kf.index, static_cast<float>(x.x()), static_cast<float>(x.y()),
                             depth != kf.depths.end() ? static_cast<float>(depth->second) : 0.0f});
    }
    w.keyframes.pop_front();
  }
  return outer;
}

// Every other point becomes one of the second camera, with the same noise as before.
void moveToSecondCamera(Window& w, const Pose& second) {
  for (int64_t id = 1; id < 240; id += 2) {
    const int64_t to = rigTrackId(1, id);
    const Eigen::Vector3d X = w.true_points.at(id);
    w.map[to] = w.map.at(id);
    w.true_points[to] = X;
    w.map.erase(id);
    w.true_points.erase(id);
    for (size_t i = 0; i < w.keyframes.size(); ++i) {
      Keyframe& kf = w.keyframes[i];
      const auto it = kf.observations.find(id);
      if (it == kf.observations.end()) continue;
      const Eigen::Vector3d p = w.truth[i].apply(X), q = second.apply(p);
      const Eigen::Vector2d noise = it->second - p.head<2>() / p.z();
      kf.observations.erase(it);
      kf.observations[to] = q.head<2>() / q.z() + noise;
      const auto depth = kf.depths.find(id);
      if (depth == kf.depths.end()) continue;
      const double noise_z = depth->second - p.z();
      kf.depths.erase(depth);
      kf.depths[to] = q.z() + noise_z;
    }
  }
}

TEST(WindowOptimizer, TheFastSolverFindsTheOptimumOfCeres) {
  // Everything the cost can hold: depths, outliers, a fixed keyframe or the prior, landmarks with and without a prior,
  // and older keyframes.
  // The same with every other point seen by the second camera of a rig, which has another lens.
  RigGeometry rig;
  rig.cameras.resize(2);
  rig.cameras[0].focal_px = kFocal;
  rig.cameras[1].focal_px = 400.0;
  rig.cameras[1].cam_from_ref.R = Eigen::AngleAxisd(0.3, Eigen::Vector3d(0.2, 1.0, 0.1).normalized()).toRotationMatrix();
  rig.cameras[1].cam_from_ref.t = Eigen::Vector3d(0.1, -0.05, 0.2);
  for (const int cameras : {1, 2})
  for (const bool depth : {false, true}) {
    for (const char* extra : {"fixed", "prior", "landmarks", "older"}) {
      Window w = makeWindow(0.5, 3);
      if (depth) addDepths(w);
      const auto track = [&](int64_t id) { return cameras > 1 && id % 2 == 1 ? rigTrackId(1, id) : id; };
      if (cameras > 1) moveToSecondCamera(w, rig.cameras[1].cam_from_ref);
      for (int64_t id = 0; id < 240; id += 30) w.keyframes.back().observations.at(id) += Eigen::Vector2d(0.04, -0.03);
      const std::string kind = extra;
      BaConfig config = thorough();
      config.use_depth = depth;
      WindowOptimizer ceres(config, kFocal);
      config.fast_solver = true;
      WindowOptimizer fast(config, kFocal);
      if (cameras > 1) ceres.setRig(rig), fast.setRig(rig);
      std::unordered_set<int64_t> fixed = {4, 5};
      std::unordered_map<int64_t, LandmarkAnchor> anchors;
      OuterKeyframes outer;
      if (kind == "prior") {
        for (WindowOptimizer* o : {&ceres, &fast}) {
          Window copy = w;
          o->marginalizeOldest(copy.keyframes, copy.map, fixed);
          if (o == &fast) w = copy;
        }
        w.keyframes.pop_front();
      } else if (kind == "landmarks") {
        for (int64_t id = 0; id < 40; ++id) {
          LandmarkAnchor a;
          a.position = w.true_points.at(track(id)) + Eigen::Vector3d(0.004, -0.003, 0.005);
          a.information = Eigen::Vector3d(4e4, 4e4, 1e4).asDiagonal();
          a.fixed = id % 4 == 0;
          anchors[id] = a;
          for (auto& kf : w.keyframes) {
            const auto it = kf.observations.find(track(id));
            if (it == kf.observations.end()) continue;
            kf.landmark_observations[id] = it->second;
            if (cameras > 1) kf.landmark_cameras[id] = cameraOfTrack(track(id));
            if (depth) kf.landmark_depths[id] = kf.depths.at(track(id));
            kf.observations.erase(it);
            kf.depths.erase(track(id));
          }
        }
      } else if (kind == "older") {
        outer = leave(w, 2);
        fixed.clear();
      }
      perturb(w, fixed, 0.005, 4);
      Window v = w;
      OuterKeyframes outer_v = outer;
      const BaStats a = ceres.optimize(w.keyframes, w.map, fixed, &anchors, &outer);
      const BaStats b = fast.optimize(v.keyframes, v.map, fixed, &anchors, &outer_v);
      double pose = 0.0, point = 0.0;
      for (size_t i = 0; i < w.keyframes.size(); ++i) {
        pose = std::max(pose, poseDistance(w.keyframes[i].cam_from_world, v.keyframes[i].cam_from_world));
      }
      for (const auto& [id, p] : w.map) point = std::max(point, (p.position - v.map.at(id).position).norm());
      std::printf("[ window   ] %d camera(s), %s%s: %d residuals, cost %.6f -> %.6f (Ceres %.6f), poses differ by %.1e, points by %.1e, "
                  "%.1f ms (Ceres %.1f ms)\n",
                  cameras, extra, depth ? " with depth" : "", b.residuals, b.initial_cost, b.final_cost, a.final_cost, pose, point,
                  b.ms, a.ms);
      EXPECT_EQ(a.residuals, b.residuals);
      EXPECT_EQ(a.variable_points, b.variable_points);
      EXPECT_EQ(a.landmark_residuals, b.landmark_residuals);
      EXPECT_EQ(a.outer_residuals, b.outer_residuals);
      EXPECT_EQ(b.outer_keyframes, kind == "older" ? 2 : 0);
      EXPECT_NEAR(b.initial_cost, a.initial_cost, 1e-9 * a.initial_cost);
      EXPECT_NEAR(b.final_cost, a.final_cost, 1e-5 * a.final_cost);
      EXPECT_LT(b.final_cost, 0.2 * b.initial_cost);
      EXPECT_LT(pose, 1e-4);
      if (depth) EXPECT_LT(point, 1e-3);  // without it the cost is nearly flat along the ray
    }
  }
}

TEST(WindowOptimizer, OlderKeyframesHoldTheWindow) {
  for (const bool fast : {false, true}) {
    BaConfig config;
    config.use_depth = true;
    config.max_iterations = 50;
    config.fast_solver = fast;
    Window w = makeWindow(0.5, 3);
    addDepths(w);
    OuterKeyframes outer = leave(w, 2);
    const OuterKeyframes before = outer;
    // The whole window has drifted. Nothing in it can tell, only the older keyframes.
    const Eigen::Vector3d drift(0.05, -0.02, 0.03);
    for (auto& kf : w.keyframes) kf.cam_from_world.t -= kf.cam_from_world.R * drift;
    for (auto& entry : w.map) entry.second.position += drift;
    // One observation of an older keyframe that belongs to another point.
    const int64_t wrong = outer.views.front().point;
    outer.views.front().x += 0.1f;
    outer.views.front().depth = 0.0f;
    Window alone = w;
    WindowOptimizer(config, kFocal).optimize(alone.keyframes, alone.map, {alone.keyframes.front().index});
    const BaStats stats = WindowOptimizer(config, kFocal).optimize(w.keyframes, w.map, {}, nullptr, &outer);
    const auto error = [](const Window& x) {
      return (x.keyframes.back().cam_from_world.centerInA() - x.truth.back().centerInA()).norm();
    };
    std::printf("[ window   ] drift of 6.2 cm: %.4f m left with %d observations by %d older keyframes, %.4f m without them\n",
                error(w), stats.outer_residuals, stats.outer_keyframes, error(alone));
    EXPECT_GT(error(alone), 0.05);
    EXPECT_LT(error(w), 0.005);
    EXPECT_EQ(stats.outer_keyframes, 2);
    EXPECT_EQ(std::count_if(outer.rejected.begin(), outer.rejected.end(),
                            [&](const OuterView& v) { return v.point == wrong && v.keyframe == before.views.front().keyframe; }),
              1);
    EXPECT_LT(outer.rejected.size(), 5u);
  }
}

// One point that ended up behind a camera must not stop the whole optimization.
TEST(WindowOptimizer, APointBehindTheCameraDoesNotStopTheSolve) {
  for (const bool fast : {false, true}) {
    Window w = makeWindow(0.0, 6);
    perturb(w, {0, 1}, 0.002, 7);
    w.map.begin()->second.position.z() = -2.0;
    BaConfig config = thorough();
    config.fast_solver = fast;
    WindowOptimizer optimizer(config, kFocal);
    const BaStats stats = optimizer.optimize(w.keyframes, w.map, {0, 1});
    EXPECT_LT(stats.final_cost, stats.initial_cost);
    EXPECT_GE(stats.removed_observations, 1);
    for (size_t i = 0; i < w.keyframes.size(); ++i)
      EXPECT_LT(poseDistance(w.keyframes[i].cam_from_world, w.truth[i]), 1e-3) << "fast " << fast << " keyframe " << i;
  }
}

TEST(WindowOptimizer, RemovesGrossOutliers) {
  Window w = makeWindow(0.0, 6);
  w.keyframes[3].observations.begin()->second += Eigen::Vector2d(0.05, 0.0);  // 25 px off
  WindowOptimizer optimizer(BaConfig{}, kFocal);
  const BaStats stats = optimizer.optimize(w.keyframes, w.map, {0, 1});
  EXPECT_EQ(stats.removed_observations, 1);
}

}  // namespace
}  // namespace anchora
