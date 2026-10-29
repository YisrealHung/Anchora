// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/geometry/two_view.hpp"

#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include <cmath>

namespace anchora {
namespace {

Pose sideways() {
  Pose p;
  p.R = (Eigen::AngleAxisd(0.05, Eigen::Vector3d::UnitY()) * Eigen::AngleAxisd(0.02, Eigen::Vector3d::UnitX()))
            .toRotationMatrix();
  p.t = Eigen::Vector3d(0.4, 0.05, 0.1);
  return p;
}

Eigen::Vector2d project(const Eigen::Vector3d& X) { return X.head<2>() / X.z(); }

Eigen::Matrix3d skew(const Eigen::Vector3d& v) {
  Eigen::Matrix3d m;
  m << 0, -v.z(), v.y(), v.z(), 0, -v.x(), -v.y(), v.x(), 0;
  return m;
}

TEST(Triangulation, RecoversExactPoint) {
  const Pose pose = sideways();
  const Eigen::Vector3d X(0.7, -0.3, 4.2);
  Eigen::Vector3d estimate;
  ASSERT_TRUE(triangulateDlt(project(X), project(pose.apply(X)), pose, &estimate));
  EXPECT_LT((estimate - X).norm(), 1e-9);
}

TEST(Triangulation, PointAtInfinityUnderPureRotation) {
  Pose rotation = sideways();
  rotation.t.setZero();
  const Eigen::Vector3d X(0.7, -0.3, 4.2);
  Eigen::Vector3d estimate;
  EXPECT_FALSE(triangulateDlt(project(X), project(rotation.apply(X)), rotation, &estimate));
}

TEST(Parallax, MatchesGeometry) {
  Pose pose;
  pose.t = Eigen::Vector3d(-1.0, 0.0, 0.0);  // camera B one unit to the right
  // A point straight ahead of A at distance 1: rays differ by 45 degrees.
  EXPECT_NEAR(parallaxDeg({0, 0, 1}, pose), 45.0, 1e-9);
  const Eigen::Vector3d X(0.2, 0.1, 3.0);
  EXPECT_NEAR(rotationCompensatedParallaxDeg(project(X), project(pose.apply(X)), pose.R), parallaxDeg(X, pose), 1e-9);
}

TEST(RotationCompensatedParallax, ZeroUnderPureRotation) {
  Pose rotation = sideways();
  rotation.t.setZero();
  const Eigen::Vector3d X(-0.5, 0.4, 2.0);
  EXPECT_NEAR(rotationCompensatedParallaxDeg(project(X), project(rotation.apply(X)), rotation.R), 0.0, 1e-9);
}

TEST(EpipolarErrors, ZeroForConsistentModels) {
  const Pose pose = sideways();
  const Eigen::Matrix3d E = skew(pose.t) * pose.R;
  const Eigen::Vector3d X(0.3, 0.2, 5.0);
  EXPECT_NEAR(sampsonErrorSq(E, project(X), project(pose.apply(X))), 0.0, 1e-20);
  // The baseline is mostly along x, so epipolar lines run roughly horizontally:
  // a vertical offset moves the point off its line.
  EXPECT_GT(sampsonErrorSq(E, project(X), project(pose.apply(X)) + Eigen::Vector2d(0, 0.01)), 1e-5);

  // Plane z = 5 in A: H = R + t n^T / d with n = (0, 0, 1), d = 5.
  const Eigen::Matrix3d H = pose.R + pose.t * Eigen::Vector3d(0, 0, 1).transpose() / 5.0;
  EXPECT_NEAR(homographyTransferErrorSq(H, project(X), project(pose.apply(X))), 0.0, 1e-20);
}

TEST(Gric, PrefersSimplerModelWhenResidualsAreEqual) {
  const std::vector<double> small(200, 0.5);
  // Same residuals: the homography (d = 2) is cheaper than the essential matrix (d = 3).
  EXPECT_LT(gric(small, 1.0, 2, 8), gric(small, 1.0, 3, 5));
  // Large homography residuals flip the decision.
  const std::vector<double> large(200, 20.0);
  EXPECT_GT(gric(large, 1.0, 2, 8), gric(small, 1.0, 3, 5));
}

TEST(Gric, OutliersAreCapped) {
  std::vector<double> errors(100, 0.1);
  const double clean = gric(errors, 1.0, 3, 5);
  errors[0] = 1e9;
  EXPECT_NEAR(gric(errors, 1.0, 3, 5) - clean, 2.0 * (4 - 3) - 0.1, 1e-9);
}

TEST(RotationAngle, KnownAngle) {
  const Eigen::Matrix3d R = Eigen::AngleAxisd(0.1, Eigen::Vector3d::UnitZ()).toRotationMatrix();
  EXPECT_NEAR(rotationAngleDeg(R, Eigen::Matrix3d::Identity()), 0.1 * 180.0 / M_PI, 1e-6);
}

}  // namespace
}  // namespace anchora
