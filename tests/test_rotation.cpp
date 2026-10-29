// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/geometry/rotation.hpp"

#include <Eigen/Geometry>
#include <gtest/gtest.h>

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

}  // namespace
}  // namespace anchora
