// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "anchora/camera/camera_model.hpp"
#include "anchora/frontend/frontend_config.hpp"
#include "anchora/frontend/grid_detector.hpp"
#include "anchora/frontend/orb_features.hpp"
#include "anchora/io/image_source.hpp"

#include <Eigen/Core>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <cstdint>
#include <memory>
#include <vector>

namespace anchora {

struct TrackedFeature {
  int64_t id = 0;
  cv::Point2f pixel;
  // Undistorted normalized coordinates (x/z, y/z); valid only when has_normalized.
  cv::Point2f normalized;
  bool has_normalized = false;
  int age = 1;  // number of frames this feature has been observed in
  // Sensor depth in meters at this feature (RGB-D only; 0 = none). Filled after
  // tracking by fillFeatureDepths (docs/design/10_rgbd.md).
  float depth_m = 0.0f;
  int keypoint = -1;  // index in TrackedFrame::keypoints, with setKeepKeypoints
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
  bool predicted = false;          // KLT started from rotation-predicted positions
  double median_flow_px = 0.0;
  double median_correlation = 0.0;  // of the tracked windows with the frame before; 0 = not measured
  bool blind = false;               // the image shows nothing but noise: no features, no gray image
  double ms_preprocess = 0.0;
  double ms_track = 0.0;
  double ms_ransac = 0.0;
  double ms_detect = 0.0;
  double ms_total = 0.0;
};

// What another camera of the rig saw (docs/design/17_multi_rgbd.md); empty if its image is missing.
struct CameraImages {
  cv::Mat gray;     // as TrackedFrame::gray
  cv::Mat depth_m;  // as TrackedFrame::depth_m
};

struct TrackedFrame {
  int64_t timestamp_ns = 0;
  std::vector<TrackedFeature> features;
  // Where rejected tracks ended up in this frame, for visualization.
  std::vector<cv::Point2f> rejected;
  TrackerStats stats;
  // The 8-bit image for descriptors at keyframes, without CLAHE: it amplifies noise, which makes
  // descriptors differ between visits. Read-only; shares the tracker's buffer when CLAHE is off.
  // Empty if the image shows nothing but noise (TrackerStats::blind).
  cv::Mat gray;
  // RGB-D: depth in meters on the color image grid (CV_32F, 0 = none), set together with
  // the features' depth_m (fillFeatureDepths); for keypoints other than the tracked ones.
  cv::Mat depth_m;
  // With setKeepKeypoints: the features with their descriptors (klt) or every keypoint of the image (orb), to find
  // points of the local map in.
  std::vector<OrbKeypoint> keypoints;
  std::vector<cv::Point2f> keypoints_normalized;  // NaN: outside the camera model's domain
  std::vector<CameraImages> other_cameras;  // cameras 1, 2, ... of a rig
};

// Predicted camera rotation for the next frame (docs/design/09_fast_rotation.md).
struct MotionPrior {
  Eigen::Vector3d angular_velocity = Eigen::Vector3d::Zero();  // rad/s, camera frame
  bool valid = false;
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
  // Rotation expected until the next frame; used to predict feature positions and to
  // correct rolling shutter distortion. Cleared after each track() call.
  virtual void setMotionPrior(const MotionPrior& prior) = 0;
  // Rolling shutter readout of the camera (0 = global shutter, no correction).
  virtual void setRollingShutterReadout(double seconds) = 0;
  // Give no features while the image shows nothing but noise (FrontendConfig::min_track_correlation). Only
  // where something else can go on, an IMU or another camera: without that, the tracking would be lost.
  virtual void setBlindCheck(bool on) = 0;
  // Fill TrackedFrame::keypoints (MonocularOdometry::usesLocalMap). Off by default; the tracks are the same.
  virtual void setKeepKeypoints(bool on) = 0;
};

// The tracker that config.tracker names.
std::unique_ptr<IFeatureTracker> makeFeatureTracker(const FrontendConfig& config, CameraModelPtr camera);

// What the trackers share: the camera, its rotation and its rolling shutter.
class CameraTracker : public IFeatureTracker {
 public:
  void setMotionPrior(const MotionPrior& prior) override { prior_ = prior; }
  void setRollingShutterReadout(double seconds) override { readout_s_ = seconds; }
  void setBlindCheck(bool on) override { blind_check_ = on; }
  void setKeepKeypoints(bool on) override { keep_keypoints_ = on; }

 protected:
  explicit CameraTracker(CameraModelPtr camera) : camera_(std::move(camera)) {}
  // An 8-bit image of its own: capture devices reuse theirs for the next frame.
  static cv::Mat toGray(const cv::Mat& image);
  // Normalized coordinates of a pixel, corrected to the frame-center time when the
  // camera has a rolling shutter and the angular velocity is known.
  bool normalize(const cv::Point2f& pixel, int height, cv::Point2f* xy) const;
  // Where a feature at `pixel` should appear after rotating by the prior for dt seconds.
  bool predict(const cv::Point2f& pixel, double dt, cv::Point2f* predicted) const;

  CameraModelPtr camera_;
  MotionPrior prior_;
  double readout_s_ = 0.0;
  bool blind_check_ = false;
  bool keep_keypoints_ = false;
};

// Pyramidal KLT with forward-backward check, epipolar RANSAC and grid detection.
class CpuKltTracker : public CameraTracker {
 public:
  // `camera` may be null: RANSAC then uses the fundamental matrix in pixels.
  CpuKltTracker(const FrontendConfig& config, CameraModelPtr camera);

  TrackedFrame track(const ImageFrame& frame) override;
  void reset() override;

 private:
  FrontendConfig config_;
  cv::Ptr<cv::CLAHE> clahe_;
  std::vector<cv::Mat> previous_pyramid_;
  std::vector<TrackedFeature> previous_features_;
  GridDetectorState detector_state_;
  int64_t next_id_ = 0;
  int64_t previous_timestamp_ns_ = 0;
  int frames_since_detection_ = 0;
  bool blind_ = false;  // see TrackerStats::blind
  double previous_contrast_ = 0.0;  // standard deviation of the image before; 0 = not known
};

}  // namespace anchora
