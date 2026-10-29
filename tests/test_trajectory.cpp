// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/common/time.hpp"
#include "anchora/evaluation/trajectory.hpp"

#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <random>

namespace anchora {
namespace {

TrajectorySegment wavyPath(int n) {
  TrajectorySegment path;
  for (int i = 0; i < n; ++i) {
    StampedPose p;
    p.timestamp_ns = 1'000'000'000LL + i * 33'000'000LL;
    const double s = 0.05 * i;
    p.p = Eigen::Vector3d(s, 0.3 * std::sin(s), 0.2 * std::cos(0.7 * s));
    p.R = Eigen::AngleAxisd(0.2 * std::sin(s), Eigen::Vector3d::UnitY()).toRotationMatrix();
    path.push_back(p);
  }
  return path;
}

// The same motion seen in another frame and at another scale: x' = s R x + t.
TrajectorySegment transformed(const TrajectorySegment& path, double s, const Eigen::Matrix3d& R,
                              const Eigen::Vector3d& t) {
  TrajectorySegment out = path;
  for (auto& p : out) {
    p.p = s * R * p.p + t;
    p.R = R * p.R;
  }
  return out;
}

TEST(Time, FormatsAndParsesNanoseconds) {
  EXPECT_EQ(formatNsAsSeconds(1305031102175304000LL), "1305031102.175304000");
  EXPECT_EQ(parseSecondsToNs(formatNsAsSeconds(42)), 42);
}

TEST(Alignment, RecoversASimilarity) {
  std::mt19937 rng(3);
  std::uniform_real_distribution<double> u(-2, 2);
  const Eigen::Matrix3d R = Eigen::AngleAxisd(0.7, Eigen::Vector3d(1, 2, 3).normalized()).toRotationMatrix();
  const Eigen::Vector3d t(0.5, -1.0, 2.0);
  std::vector<Eigen::Vector3d> source, target;
  for (int i = 0; i < 50; ++i) {
    source.emplace_back(u(rng), u(rng), u(rng));
    target.push_back(2.5 * R * source.back() + t);
  }
  const Similarity s = alignTrajectories(source, target, true);
  EXPECT_NEAR(s.scale, 2.5, 1e-9);
  EXPECT_TRUE(s.R.isApprox(R, 1e-9));
  EXPECT_TRUE(s.t.isApprox(t, 1e-9));
}

TEST(EvaluateSegment, ZeroErrorUpToSimilarity) {
  const TrajectorySegment truth = wavyPath(200);
  const Eigen::Matrix3d R = Eigen::AngleAxisd(-0.4, Eigen::Vector3d::UnitZ()).toRotationMatrix();
  const TrajectorySegment estimate = transformed(truth, 0.25, R, Eigen::Vector3d(3, 1, 0));
  const SegmentEvaluation e = evaluateSegment(estimate, truth, EvaluationOptions{});
  EXPECT_EQ(e.matched, 200);
  EXPECT_NEAR(e.alignment.scale, 4.0, 1e-9);
  EXPECT_LT(e.ate_rmse_m, 1e-9);
  EXPECT_GT(e.rpe_pairs, 100);
  EXPECT_LT(e.rpe_translation_rmse_m, 1e-9);
  EXPECT_LT(e.rpe_rotation_rmse_deg, 1e-6);
}

TEST(EvaluateSegment, MeasuresAKnownOffset) {
  const TrajectorySegment truth = wavyPath(200);
  TrajectorySegment estimate = truth;
  // Alternate +-1 cm along y: the best alignment cannot remove it.
  for (size_t i = 0; i < estimate.size(); ++i) estimate[i].p.y() += (i % 2 ? 0.01 : -0.01);
  EvaluationOptions options;
  options.with_scale = false;
  const SegmentEvaluation e = evaluateSegment(estimate, truth, options);
  EXPECT_NEAR(e.ate_rmse_m, 0.01, 1e-3);
}

TEST(EvaluateSegment, SkipsUnmatchedTimestamps) {
  const TrajectorySegment truth = wavyPath(100);
  TrajectorySegment estimate = truth;
  for (auto& p : estimate) p.timestamp_ns += 500'000'000LL;  // shifted by 0.5 s, beyond max_dt
  estimate.resize(10);
  for (auto& p : estimate) p.timestamp_ns += 100'000'000'000LL;
  EXPECT_LT(evaluateSegment(estimate, truth, EvaluationOptions{}).matched, 3);
}

TEST(TumTrajectory, RoundTripWithSegments) {
  const auto path = std::filesystem::temp_directory_path() / "anchora_traj_test.txt";
  const TrajectorySegment a = wavyPath(5), b = wavyPath(3);
  {
    std::ofstream out(path, std::ios::binary);
    out << "# header\n# segment 0\n";
    for (const auto& p : a) writeTumPose(out, p);
    out << "# segment 3\n";
    for (const auto& p : b) writeTumPose(out, p);
  }
  const auto segments = readTumTrajectory(path.string());
  ASSERT_EQ(segments.size(), 2u);
  ASSERT_EQ(segments[0].size(), 5u);
  ASSERT_EQ(segments[1].size(), 3u);
  EXPECT_EQ(segments[0][4].timestamp_ns, a[4].timestamp_ns);
  EXPECT_TRUE(segments[0][4].p.isApprox(a[4].p, 1e-8));
  EXPECT_TRUE(segments[0][4].R.isApprox(a[4].R, 1e-8));
}

}  // namespace
}  // namespace anchora
