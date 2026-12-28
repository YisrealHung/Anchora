// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <string>

namespace anchora {

// Front-end tracking parameters; defaults are tuned for 640x480. The number and spacing of the features
// differ for one RGB-D camera: see rgbdFrontendConfig().
// See docs/design/04_frontend_tracking.md for what each one controls.
struct FrontendConfig {
  // How features are found again in the next frame: "klt" follows them with optical flow, "orb" matches ORB
  // descriptors with those of the last frames (docs/design/21_orb_tracker.md).
  std::string tracker = "klt";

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

  // Preprocessing (klt)
  bool use_clahe = false;

  // tracker "orb": of the parameters above it uses border_px and those of the outlier rejection.
  int orb_features = 1000;     // per frame
  int orb_memory_frames = 10;  // how long a track that is not found is searched for
  int orb_max_hamming = 50;    // of 256 bits
  double orb_max_ratio = 0.8;  // of the best distance to the second best
  double orb_search_px = 40.0;  // around the place the rotation predicts
  double orb_refine_px = 12.0;  // around the place corrected with the first matches
};

// The defaults for monocular odometry: a wider KLT window and a looser forward-backward check,
// so that tracks survive the fast, blurred motion where the map has no depth to fall back on
// (docs/validation/2026-11-02_frontend_klt.md). RGB-D keeps the plain KLT settings, which are
// better for it.
FrontendConfig monocularFrontendConfig();

// The defaults for RGB-D odometry with this many cameras. One camera tracks 800 features, 7 px apart: with
// 200, too few have depth in a fast turn and tracking is lost (docs/validation/2026-12-28_more_features_tum6.md).
// Several cameras keep 200 each: they have more features together, and four of them leave no time to spare.
FrontendConfig rgbdFrontendConfig(size_t cameras = 1);

// Reads the keys present in a YAML file over `defaults`; unknown keys are an error.
FrontendConfig loadFrontendConfig(const std::string& path, const FrontendConfig& defaults = FrontendConfig{});

}  // namespace anchora
