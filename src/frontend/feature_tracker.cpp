// Copyright 2026 MyVO contributors. SPDX-License-Identifier: Apache-2.0
#include "myvo/frontend/feature_tracker.hpp"

#include "myvo/frontend/grid_detector.hpp"
#include "myvo/frontend/outlier_rejection.hpp"

#include <opencv2/video/tracking.hpp>

#include <algorithm>
#include <chrono>

namespace myvo {

namespace {

using Clock = std::chrono::steady_clock;

double millisecondsSince(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

double median(std::vector<double> values) {
  if (values.empty()) return 0.0;
  const auto middle = values.begin() + static_cast<std::ptrdiff_t>(values.size() / 2);
  std::nth_element(values.begin(), middle, values.end());
  return *middle;
}

}  // namespace

CpuKltTracker::CpuKltTracker(const FrontendConfig& config, CameraModelPtr camera)
    : config_(config), camera_(std::move(camera)) {
  if (config_.use_clahe) clahe_ = cv::createCLAHE(2.0, cv::Size(8, 8));
}

void CpuKltTracker::reset() {
  previous_pyramid_.clear();
  previous_features_.clear();
  detector_state_ = GridDetectorState{};
}

cv::Mat CpuKltTracker::toGray(const cv::Mat& image) const {
  cv::Mat gray;
  if (image.channels() == 3) {
    cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
  } else if (image.channels() == 4) {
    cv::cvtColor(image, gray, cv::COLOR_BGRA2GRAY);
  } else {
    gray = image;
  }
  if (gray.depth() == CV_16U) {
    gray.convertTo(gray, CV_8U, 1.0 / 256.0);
  } else if (gray.data == image.data) {
    // Never alias the caller's buffer: capture devices reuse it for the next frame.
    gray = gray.clone();
  }
  if (clahe_) clahe_->apply(gray, gray);
  return gray;
}

bool CpuKltTracker::normalize(const cv::Point2f& pixel, cv::Point2f* xy) const {
  Eigen::Vector2d n;
  if (!camera_ || !camera_->unprojectNormalized(Eigen::Vector2d(pixel.x, pixel.y), &n)) return false;
  *xy = cv::Point2f(static_cast<float>(n.x()), static_cast<float>(n.y()));
  return true;
}

TrackedFrame CpuKltTracker::track(const ImageFrame& frame) {
  const auto start = Clock::now();
  TrackedFrame out;
  out.timestamp_ns = frame.timestamp_ns;
  TrackerStats& stats = out.stats;

  const cv::Mat gray = toGray(frame.image);
  const cv::Size window(config_.klt_window, config_.klt_window);
  std::vector<cv::Mat> pyramid;
  cv::buildOpticalFlowPyramid(gray, pyramid, window, config_.klt_levels, true, cv::BORDER_REFLECT_101,
                              cv::BORDER_CONSTANT, false);
  stats.ms_preprocess = millisecondsSince(start);

  // --- Track existing features: forward KLT, backward KLT, border / model domain.
  std::vector<TrackedFeature> kept;
  stats.previous = static_cast<int>(previous_features_.size());
  if (!previous_features_.empty() && !previous_pyramid_.empty()) {
    const auto track_start = Clock::now();
    std::vector<cv::Point2f> previous_points, current_points, back_points;
    for (const auto& f : previous_features_) previous_points.push_back(f.pixel);
    std::vector<uchar> status, back_status;
    std::vector<float> error;
    const cv::TermCriteria criteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, config_.klt_iterations,
                                    config_.klt_epsilon);
    cv::calcOpticalFlowPyrLK(previous_pyramid_, pyramid, previous_points, current_points, status, error, window,
                             config_.klt_levels, criteria);
    cv::calcOpticalFlowPyrLK(pyramid, previous_pyramid_, current_points, back_points, back_status, error, window,
                             config_.klt_levels, criteria);

    const float border = static_cast<float>(config_.border_px);
    std::vector<double> flow;
    for (size_t i = 0; i < previous_features_.size(); ++i) {
      const cv::Point2f& p = current_points[i];
      if (!status[i]) {
        ++stats.lost_klt;
        continue;
      }
      if (!back_status[i] || cv::norm(back_points[i] - previous_points[i]) > config_.fb_threshold_px) {
        ++stats.lost_fb;
        out.rejected.push_back(p);
        continue;
      }
      TrackedFeature f = previous_features_[i];
      f.pixel = p;
      const bool inside = p.x >= border && p.y >= border && p.x <= gray.cols - 1 - border &&
                          p.y <= gray.rows - 1 - border;
      f.has_normalized = camera_ && normalize(p, &f.normalized);
      if (!inside || (camera_ && !f.has_normalized)) {
        ++stats.lost_border;
        continue;
      }
      ++f.age;
      flow.push_back(cv::norm(p - previous_points[i]));
      kept.push_back(f);
    }
    stats.median_flow_px = median(flow);
    stats.ms_track = millisecondsSince(track_start);

    // --- Epipolar RANSAC, skipped when the camera barely moved (degenerate).
    if (kept.size() >= 8 && stats.median_flow_px >= config_.min_flow_for_ransac_px) {
      const auto ransac_start = Clock::now();
      std::vector<cv::Point2f> a, b;
      // Previous positions: look them up by id in the previous frame's features.
      std::vector<const TrackedFeature*> previous_by_kept;
      size_t j = 0;
      for (const auto& f : kept) {
        while (previous_features_[j].id != f.id) ++j;  // kept preserves the previous order
        previous_by_kept.push_back(&previous_features_[j]);
      }
      const bool calibrated = camera_ != nullptr;
      double threshold = config_.ransac_threshold_px;
      for (size_t i = 0; i < kept.size(); ++i) {
        if (calibrated) {
          a.push_back(previous_by_kept[i]->normalized);
          b.push_back(kept[i].normalized);
        } else {
          a.push_back(previous_by_kept[i]->pixel);
          b.push_back(kept[i].pixel);
        }
      }
      if (calibrated) threshold /= camera_->fx();

      std::vector<uchar> inliers;
      stats.ransac_ran = epipolarInliers(a, b, calibrated ? EpipolarModel::Essential : EpipolarModel::Fundamental,
                                         threshold, config_.ransac_confidence, &inliers);
      const auto rejected = static_cast<int>(std::count(inliers.begin(), inliers.end(), 0));
      if (stats.ransac_ran && rejected > config_.max_ransac_reject_ratio * static_cast<double>(kept.size())) {
        stats.ransac_degenerate = true;
      } else if (stats.ransac_ran) {
        std::vector<TrackedFeature> inlier_features;
        for (size_t i = 0; i < kept.size(); ++i) {
          if (inliers[i]) {
            inlier_features.push_back(kept[i]);
          } else {
            out.rejected.push_back(kept[i].pixel);
          }
        }
        stats.lost_ransac = rejected;
        kept.swap(inlier_features);
      }
      stats.ms_ransac = millisecondsSince(ransac_start);
    }
  }
  stats.tracked = static_cast<int>(kept.size());

  // --- Top up empty grid cells with new features.
  const auto detect_start = Clock::now();
  std::vector<cv::Point2f> existing;
  for (const auto& f : kept) existing.push_back(f.pixel);
  for (const auto& p : detectGridFeatures(gray, existing, config_, &detector_state_)) {
    TrackedFeature f;
    f.pixel = p;
    f.has_normalized = camera_ && normalize(p, &f.normalized);
    if (camera_ && !f.has_normalized) continue;
    f.id = next_id_++;
    kept.push_back(f);
    ++stats.detected;
  }
  stats.ms_detect = millisecondsSince(detect_start);

  out.features = kept;
  previous_features_ = std::move(kept);
  previous_pyramid_ = std::move(pyramid);
  stats.ms_total = millisecondsSince(start);
  return out;
}

}  // namespace myvo
