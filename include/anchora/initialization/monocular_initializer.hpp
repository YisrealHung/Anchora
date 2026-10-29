// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "anchora/frontend/feature_tracker.hpp"
#include "anchora/geometry/two_view.hpp"

#include <Eigen/Core>

#include <cstdint>
#include <string>
#include <vector>

namespace anchora {

// See docs/design/05_monocular_initialization.md for each parameter.
struct InitializerConfig {
  int min_features = 100;
  double min_track_ratio = 0.5;
  double min_disparity_px = 30.0;
  double sigma_px = 1.0;
  double ransac_threshold_px = 2.0;
  double max_reprojection_px = 2.0;
  double min_point_parallax_deg = 0.5;
  double min_median_parallax_deg = 2.5;
  int min_triangulated = 50;
  double max_ambiguity_ratio = 0.7;
};

// Reads the keys present in a YAML file over the defaults; unknown keys are an error.
InitializerConfig loadInitializerConfig(const std::string& path);

enum class InitFailure {
  None,
  NotEnoughCorrespondences,
  ModelEstimationFailed,
  LowParallax,   // the motion is (close to) a pure rotation
  TooFewPoints,  // not enough points pass the depth / reprojection / parallax checks
  Ambiguous,     // two pose hypotheses explain the data almost equally well
};
const char* toString(InitFailure failure);

enum class TwoViewModel { None, Essential, Homography };
const char* toString(TwoViewModel model);

struct Correspondence {
  int64_t id = 0;
  Eigen::Vector2d ref;  // normalized coordinates in the reference frame
  Eigen::Vector2d cur;  // normalized coordinates in the current frame
};

struct Landmark {
  int64_t id = 0;
  Eigen::Vector3d position;  // in the reference frame
  double parallax_deg = 0.0;
};

struct InitializationResult {
  bool success = false;
  InitFailure failure = InitFailure::None;
  TwoViewModel model = TwoViewModel::None;
  Pose cur_from_ref;                // translation scaled so the median landmark depth is 1
  std::vector<Landmark> landmarks;  // only on success

  // Diagnostics, filled as far as the attempt got.
  int correspondences = 0;
  int essential_inliers = 0;
  int homography_inliers = 0;
  double gric_essential = 0.0;
  double gric_homography = 0.0;
  double compensated_parallax_deg = 0.0;  // median, rotation removed
  int triangulated = 0;                   // points passing every check (best hypothesis)
  double ambiguity = 0.0;                 // second-best / best triangulated count
  double median_parallax_deg = 0.0;       // of the accepted landmarks
  double ms = 0.0;
};

// Two-view initialization: E and H by RANSAC, GRIC model selection, pose hypotheses
// checked by triangulation. `focal_px` converts normalized residuals to pixels.
InitializationResult initializeTwoView(const std::vector<Correspondence>& correspondences, double focal_px,
                                       const InitializerConfig& config);

struct InitializerStatus {
  bool attempted = false;        // two-view initialization ran this frame
  bool reference_changed = false;
  int common = 0;                // tracks shared with the reference frame
  double disparity_px = 0.0;     // median pixel displacement since the reference
  InitializationResult result;   // valid when attempted
  int64_t reference_timestamp_ns = 0;
};

// Chooses the reference frame and decides when to attempt initialization.
class MonocularInitializer {
 public:
  MonocularInitializer(const InitializerConfig& config, double focal_px);

  // Feed every tracked frame (from a tracker with a camera model) in order.
  InitializerStatus addFrame(const TrackedFrame& frame);
  void reset() { has_reference_ = false; }
  bool hasReference() const { return has_reference_; }
  const TrackedFrame& reference() const { return reference_; }

 private:
  InitializerConfig config_;
  double focal_px_;
  bool has_reference_ = false;
  TrackedFrame reference_;
};

}  // namespace anchora
