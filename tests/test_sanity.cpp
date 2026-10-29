// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/calibration/sanity.hpp"
#include "anchora/camera/pinhole_distortion.hpp"

#include <gtest/gtest.h>

#include <algorithm>

namespace anchora {
namespace {

int count(const std::vector<Finding>& findings, Severity severity) {
  return static_cast<int>(std::count_if(findings.begin(), findings.end(),
                                        [&](const Finding& f) { return f.severity == severity; }));
}

TEST(Sanity, TypicalWebcamIsClean) {
  const PinholeDistortion camera(640, 480, Eigen::Vector4d(610, 612, 318, 242), {0.1, -0.2, 0.001, 0.0, 0.05});
  const auto findings = checkCamera(camera);
  EXPECT_EQ(count(findings, Severity::Warning), 0);
  EXPECT_EQ(count(findings, Severity::Error), 0);
}

TEST(Sanity, WarnsOnNonSquarePixels) {
  const PinholeDistortion camera(640, 480, Eigen::Vector4d(600, 700, 320, 240), std::vector<double>(5, 0.0));
  EXPECT_EQ(count(checkCamera(camera), Severity::Warning), 1);
}

TEST(Sanity, WarnsOnOffCenterPrincipalPoint) {
  const PinholeDistortion camera(640, 480, Eigen::Vector4d(600, 600, 450, 240), std::vector<double>(5, 0.0));
  EXPECT_EQ(count(checkCamera(camera), Severity::Warning), 1);
}

TEST(Sanity, FlagsDistortionThatFoldsOver) {
  // A strongly negative k1 on a wide field of view makes the radial mapping
  // non-monotonic, so border pixels have no inverse.
  const PinholeDistortion camera(640, 480, Eigen::Vector4d(250, 250, 320, 240), {-1.5, 0.0, 0.0, 0.0, 0.0});
  const auto findings = checkCamera(camera);
  EXPECT_TRUE(hasErrors(findings));
  EXPECT_GE(count(findings, Severity::Warning), 1);  // |k1| > 1
}

}  // namespace
}  // namespace anchora
