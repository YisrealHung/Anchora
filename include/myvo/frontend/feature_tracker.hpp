// Copyright 2026 MyVO contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "myvo/camera/camera_model.hpp"
#include "myvo/frontend/frontend_config.hpp"
#include "myvo/frontend/grid_detector.hpp"
#include "myvo/io/image_source.hpp"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <cstdint>
#include <vector>

namespace myvo {

struct TrackedFeature {
  int64_t id = 0;
  cv::Point2f pixel;
  // Undistorted normalized coordinates (x/z, y/z); valid only when has_normalized.
  cv::Point2f normalized;
  bool has_normalized = false;
  int age = 1;  // number of frames this feature has been observed in
};

struct TrackerStats {
  int previous = 0;      // features entering this frame
  int tracked = 0;       // survived every check
  int lost_klt = 0;      // optical flow did not converge
  int lost_fb = 0;       // forward-backward error too large
  int lost_border = 0;   // left the image or the camera model's domain
  int lost_ransac = 0;   // epipolar outlier
  int detected = 0;      // new features this frame
  bool ransac_ran = false;
  bool ransac_degenerate = false;  // rejection ratio too high; result not applied
  double median_flow_px = 0.0;
  double ms_preprocess = 0.0;
  double ms_track = 0.0;
  double ms_ransac = 0.0;
  double ms_detect = 0.0;
  double ms_total = 0.0;
};

struct TrackedFrame {
  int64_t timestamp_ns = 0;
  std::vector<TrackedFeature> features;
  // Where rejected tracks ended up in this frame, for visualization.
  std::vector<cv::Point2f> rejected;
  TrackerStats stats;
};

// Front-end tracker interface. Implementations for other compute targets (NEON,
// CUDA) plug in here; see docs/design/04_frontend_tracking.md.
class IFeatureTracker {
 public:
  virtual ~IFeatureTracker() = default;
  // Call once per frame, in time order.
  virtual TrackedFrame track(const ImageFrame& frame) = 0;
  // Forget all tracks (e.g. after tracking failure).
  virtual void reset() = 0;
};

// Pyramidal KLT with forward-backward check, epipolar RANSAC and grid detection.
class CpuKltTracker : public IFeatureTracker {
 public:
  // `camera` may be null: RANSAC then uses the fundamental matrix in pixels.
  CpuKltTracker(const FrontendConfig& config, CameraModelPtr camera);

  TrackedFrame track(const ImageFrame& frame) override;
  void reset() override;

 private:
  cv::Mat toGray(const cv::Mat& image) const;
  bool normalize(const cv::Point2f& pixel, cv::Point2f* xy) const;

  FrontendConfig config_;
  CameraModelPtr camera_;
  cv::Ptr<cv::CLAHE> clahe_;
  std::vector<cv::Mat> previous_pyramid_;
  std::vector<TrackedFeature> previous_features_;
  GridDetectorState detector_state_;
  int64_t next_id_ = 0;
};

}  // namespace myvo
