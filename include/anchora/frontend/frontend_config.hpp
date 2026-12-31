// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <string>

namespace anchora {

// Front-end tracking parameters; defaults are tuned for 640x480. The number and spacing of the features
// differ for one RGB-D camera: see rgbdFrontendConfig().
// See docs/design/04_frontend_tracking.md for what each one controls.
struct FrontendConfig {
  // Detection
  int max_features = 200;
  int grid_cols = 8;
  int grid_rows = 6;
  double min_distance_px = 15.0;
  double quality_level = 0.01;
  double min_response = 1e-5;
  int border_px = 8;

  // KLT
  int klt_window = 21;
  // Second pass at full resolution with this smaller window, starting from the first pass's result:
  // removes the pull of the background on features at depth edges. 0 disables it.
  int klt_refine_window = 9;
  // Each feature is also compared with the patch it was found in, this many pixels to each side, so that the errors
  // from image to image do not add up. 0: off.
  int first_patch_half = 0;
  double first_patch_max_shift_px = 1.0;
  double first_patch_min_correlation = 0.8;
  // Tracks on which the two windows disagree are dropped only if at least this many others remain.
  int klt_refine_min_tracks = 140;
  int klt_levels = 3;
  int klt_iterations = 30;
  double klt_epsilon = 0.01;
  double fb_threshold_px = 1.0;
  // Median correlation of the tracked windows between two frames below which the image is blind (the lights
  // are off): just above what optical flow reaches in pure noise with klt_window 21. No features then, until
  // tracks agree again. Used only with an IMU or several cameras, which can go on without them. 0: no check.
  double min_track_correlation = 0.17;

  // Outlier rejection
  double ransac_threshold_px = 1.0;
  double ransac_confidence = 0.999;
  double min_flow_for_ransac_px = 0.5;
  double max_ransac_reject_ratio = 0.5;
  // The epipolar check only removes gross outliers (PnP and BA are robust on their own),
  // so its iteration count is capped to bound the worst-case time.
  int ransac_max_iterations = 250;
  // "usac" (local optimization of the best model: far fewer good tracks thrown away, and
  // faster through earlier termination) or "ransac" (docs/validation/2026-10-29_usac.md).
  std::string ransac_method = "usac";

  // Re-detection: only when tracks fell below this share of max_features, or at least
  // every redetect_max_interval frames (to refill cells that emptied out).
  double redetect_ratio = 0.85;
  int redetect_max_interval = 5;

  // Tracks move from cell to cell, so they can become many more than max_features: with a camera that looks back,
  // everything gathers in the middle while the border is filled again. Then the most crowded cells give up their
  // youngest tracks.
  bool limit_tracks = false;

  // "opencv", or "own": patch_flow.hpp, with fewer pixels.
  std::string klt_method = "opencv";

  // Preprocessing
  bool use_clahe = false;
};

// The defaults for monocular odometry: a wider KLT window and a looser forward-backward check,
// so that tracks survive the fast, blurred motion where the map has no depth to fall back on
// (docs/validation/2026-11-02_frontend_klt.md). RGB-D keeps the plain KLT settings, which are
// better for it.
FrontendConfig monocularFrontendConfig();

// The defaults for RGB-D odometry with this many cameras. One camera tracks 800 features, 7 px apart: with
// 200, too few have depth in a fast turn and tracking is lost (docs/validation/2026-12-28_more_features_tum6.md).
// Several cameras keep 200 each: they have more features together, and four of them leave no time to spare.
// Several cameras without an IMU or wheels also have the own optical flow, the comparison with the first patch and the
// limit of the tracks (docs/validation/2026-12-31_rig_backend_and_flow.md). One camera does not: with them it closed
// a wrong loop on one of the test paths, where the old flow did not.
FrontendConfig rgbdFrontendConfig(size_t cameras = 1, bool imu_or_wheels = false);

// Reads the keys present in a YAML file over `defaults`; unknown keys are an error.
FrontendConfig loadFrontendConfig(const std::string& path, const FrontendConfig& defaults = FrontendConfig{});

}  // namespace anchora
