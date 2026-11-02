// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/geometry/rotation.hpp"

#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include <random>

namespace anchora {
namespace {

TEST(SO3, ExpLogRoundTrip) {
  const Eigen::Vector3d w(0.3, -0.2, 0.5);
  EXPECT_LT((logSO3(expSO3(w)) - w).norm(), 1e-12);
  EXPECT_TRUE(expSO3(Eigen::Vector3d::Zero()).isIdentity());
}

TEST(SO3, AngularVelocityInTheCameraFrame) {
  const Eigen::Matrix3d R_wc0 = Eigen::AngleAxisd(0.7, Eigen::Vector3d(1, 1, 0).normalized()).toRotationMatrix();
  const Eigen::Vector3d omega(0.4, 1.5, -0.3);  // rad/s
  const double dt = 1.0 / 30.0;
  const Eigen::Matrix3d R_wc1 = R_wc0 * expSO3(omega * dt);
  EXPECT_LT((angularVelocity(R_wc0, R_wc1, dt) - omega).norm(), 1e-9);
}

TEST(RollingShutter, RecoversTheCenterTimeBearing) {
  // Camera at the origin turning at omega; row v is exposed at t(v). A world direction
  // is imaged at the row where its projection at that row's time lands.
  const double f = 500, cy = 239.5, readout = 0.03;
  const int height = 480;
  const Eigen::Vector3d omega(0.5, 2.0, 0.3);
  const Eigen::Vector3d direction = Eigen::Vector3d(0.2, -0.25, 1.0).normalized();
  double row = cy;
  Eigen::Vector3d seen;
  for (int i = 0; i < 50; ++i) {
    const double t = (row - (height - 1) / 2.0) / height * readout;
    seen = expSO3(omega * t).transpose() * direction;  // bearing in the row's camera
    row = f * seen.y() / seen.z() + cy;
  }
  const Eigen::Vector3d corrected = rollingShutterCorrect(seen, row, height, readout, omega);
  EXPECT_LT((corrected.normalized() - direction).norm(), 1e-9);
  // Without correction the bearing is off by roughly omega * t.
  EXPECT_GT((seen.normalized() - direction).norm(), 1e-3);
}

TEST(RollingShutter, GlobalShutterIsUnchanged) {
  const Eigen::Vector3d b(0.1, 0.2, 1.0);
  EXPECT_EQ(rollingShutterCorrect(b, 10.0, 480, 0.0, Eigen::Vector3d(1, 2, 3)), b);
}

// Points at random depths seen before and after a rotation about the camera center, with
// pixel noise and a share of wrong matches.
struct RotatedPoints {
  std::vector<Eigen::Vector2d> ref, cur;
  Eigen::Matrix3d R;
};

RotatedPoints rotatedPoints(const Eigen::Vector3d& w, int count, int wrong, double noise_px, double focal,
                            uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> x(-0.6, 0.6), y(-0.45, 0.45), noise(-noise_px, noise_px);
  RotatedPoints p;
  p.R = expSO3(w);
  for (int i = 0; i < count; ++i) {
    const Eigen::Vector3d b(x(rng), y(rng), 1.0);
    const Eigen::Vector3d c = p.R * b;
    p.ref.emplace_back(b.x(), b.y());
    Eigen::Vector2d observed(c.x() / c.z() + noise(rng) / focal, c.y() / c.z() + noise(rng) / focal);
    if (i < wrong) observed = Eigen::Vector2d(x(rng), y(rng));
    p.cur.push_back(observed);
  }
  return p;
}

TEST(EstimateRotation, RecoversTheRotationFromNoisyMatchesWithOutliers) {
  const double focal = 500.0;
  const Eigen::Vector3d w(0.05, -0.18, 0.04);  // about 11 degrees
  const RotatedPoints p = rotatedPoints(w, 200, 50, 0.5, focal, 7);
  const RotationFit fit = estimateRotation(p.ref, p.cur, focal, 2.0);
  ASSERT_TRUE(fit.success);
  EXPECT_LT(logSO3(fit.R_cur_from_ref.transpose() * p.R).norm() * 180.0 / M_PI, 0.1);
  EXPECT_GE(fit.inliers, 140);
  EXPECT_LE(fit.inliers, 160);
  for (int i = 0; i < 50; ++i) EXPECT_EQ(fit.inlier[static_cast<size_t>(i)], 0) << i;  // the wrong matches
  EXPECT_LT(fit.rms_px, 1.0);
  // Deterministic.
  EXPECT_EQ(estimateRotation(p.ref, p.cur, focal, 2.0).R_cur_from_ref, fit.R_cur_from_ref);
}

TEST(EstimateRotation, RejectsTranslationParallax) {
  // A camera that translates 0.5 m in front of a scene 1-2 m away: no single rotation fits.
  const double focal = 500.0;
  std::mt19937 rng(3);
  std::uniform_real_distribution<double> x(-0.6, 0.6), y(-0.45, 0.45), depth(1.0, 2.0);
  std::vector<Eigen::Vector2d> ref, cur;
  for (int i = 0; i < 200; ++i) {
    const double d = depth(rng);
    const Eigen::Vector3d X = Eigen::Vector3d(x(rng), y(rng), 1.0) * d;
    ref.emplace_back(X.x() / X.z(), X.y() / X.z());
    const Eigen::Vector3d C = X - Eigen::Vector3d(0.5, 0.0, 0.0);
    cur.emplace_back(C.x() / C.z(), C.y() / C.z());
  }
  const RotationFit fit = estimateRotation(ref, cur, focal, 2.0);
  EXPECT_LT(fit.inliers, 100);
}

TEST(EstimateRotation, NeedsTwoPoints) {
  const RotationFit fit = estimateRotation({Eigen::Vector2d(0, 0)}, {Eigen::Vector2d(0, 0)}, 500.0, 2.0);
  EXPECT_FALSE(fit.success);
}

}  // namespace
}  // namespace anchora
