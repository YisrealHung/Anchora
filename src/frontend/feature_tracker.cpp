// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/frontend/feature_tracker.hpp"

#include "anchora/frontend/grid_detector.hpp"
#include "anchora/geometry/rotation.hpp"
#include "anchora/frontend/outlier_rejection.hpp"
#include "anchora/frontend/patch_flow.hpp"

#include <opencv2/core/utility.hpp>
#include <opencv2/video/tracking.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>

namespace anchora {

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

// The window around a feature often covers surfaces at different depths, which move differently
// in the image. KLT assumes one motion for the whole window, so the background pulls the feature
// back, and the camera seems to move less than it does (docs/validation/2026-12-25_klt_window_bias.md).
// The large window is still needed to find the feature; a small one then settles its position.
void refineTracks(bool own, const std::vector<cv::Mat>& previous_pyramid, const std::vector<cv::Mat>& pyramid, int window,
                  const std::vector<cv::Point2f>& previous_points, const std::vector<uchar>& status,
                  double max_correction_px, std::vector<cv::Point2f>* current_points) {
  std::vector<cv::Point2f> fine = *current_points;
  std::vector<uchar> fine_status;
  std::vector<float> error;
  if (own) {
    patchFlow(previous_pyramid, pyramid, previous_points, kSmallPatch, 0, &fine, &fine_status);
  } else {
    cv::calcOpticalFlowPyrLK(previous_pyramid, pyramid, previous_points, fine, fine_status, error,
                             cv::Size(window, window), 0,
                             cv::TermCriteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 30, 0.003),
                             cv::OPTFLOW_USE_INITIAL_FLOW);
  }
  for (size_t i = 0; i < fine.size(); ++i) {
    if (status[i] && fine_status[i] && cv::norm(fine[i] - (*current_points)[i]) <= max_correction_px) {
      (*current_points)[i] = fine[i];
    }
  }
}

// How alike the windows around the tracked features are in the two images: median of the normalized
// correlation, of at most 100 features. In pure noise optical flow still finds a spot that fits a little, and
// the forward-backward check agrees with it; only the correlation tells, 0.11 to 0.14. A wall with three
// times more noise than texture has 0.21 to 0.25, and all its tracks together still give the motion.
double medianCorrelation(const cv::Mat& previous, const cv::Mat& current, const std::vector<cv::Point2f>& before,
                         const std::vector<cv::Point2f>& after, int window) {
  const size_t step = before.size() / 100 + 1;
  std::vector<double> correlation;
  cv::Mat a, b;
  for (size_t i = 0; i < before.size(); i += step) {
    cv::getRectSubPix(previous, cv::Size(window, window), before[i], a, CV_32F);
    cv::getRectSubPix(current, cv::Size(window, window), after[i], b, CV_32F);
    a -= cv::mean(a);
    b -= cv::mean(b);
    const double scale = std::sqrt(a.dot(a) * b.dot(b));
    correlation.push_back(scale > 0.0 ? a.dot(b) / scale : 0.0);
  }
  return median(std::move(correlation));
}

}  // namespace

CpuKltTracker::CpuKltTracker(const FrontendConfig& config, CameraModelPtr camera)
    : config_(config), camera_(std::move(camera)) {
  if (config_.use_clahe) clahe_ = cv::createCLAHE(2.0, cv::Size(8, 8));
}

void CpuKltTracker::reset() {
  previous_pyramid_.clear();
  previous_features_.clear();
  first_patches_.clear();
  frames_since_detection_ = 0;
  blind_ = false;
  previous_contrast_ = 0.0;
  detector_state_ = GridDetectorState{};
}

cv::Mat CpuKltTracker::toGray(const cv::Mat& image) {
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
  return gray;
}

bool CpuKltTracker::normalize(const cv::Point2f& pixel, int height, cv::Point2f* xy) const {
  Eigen::Vector3d bearing;
  if (!camera_ || !camera_->unproject(Eigen::Vector2d(pixel.x, pixel.y), &bearing)) return false;
  if (readout_s_ > 0.0 && prior_.valid) {
    bearing = rollingShutterCorrect(bearing, pixel.y, height, readout_s_, prior_.angular_velocity);
  }
  if (bearing.z() <= 1e-9) return false;
  *xy = cv::Point2f(static_cast<float>(bearing.x() / bearing.z()), static_cast<float>(bearing.y() / bearing.z()));
  return true;
}

bool CpuKltTracker::predict(const cv::Point2f& pixel, double dt, cv::Point2f* predicted) const {
  Eigen::Vector3d bearing;
  if (!camera_ || !camera_->unproject(Eigen::Vector2d(pixel.x, pixel.y), &bearing)) return false;
  // The camera turns by exp(w dt), so a fixed direction appears rotated by exp(-w dt).
  Eigen::Vector2d p;
  if (!camera_->project(expSO3(-prior_.angular_velocity * dt) * bearing, &p)) return false;
  *predicted = cv::Point2f(static_cast<float>(p.x()), static_cast<float>(p.y()));
  return true;
}

TrackedFrame CpuKltTracker::track(const ImageFrame& frame) {
  const auto start = Clock::now();
  TrackedFrame out;
  out.timestamp_ns = frame.timestamp_ns;
  TrackerStats& stats = out.stats;

  const cv::Mat original = toGray(frame.image);
  cv::Mat gray = original;  // what the features are tracked in
  if (clahe_) {
    gray = cv::Mat();  // a buffer of its own: descriptors need the original
    clahe_->apply(original, gray);
  }
  const cv::Size window(config_.klt_window, config_.klt_window);
  std::vector<cv::Mat> pyramid;
  const bool own = config_.klt_method == "own";
  cv::buildOpticalFlowPyramid(gray, pyramid, window, config_.klt_levels, !own, cv::BORDER_REFLECT_101,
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
    // With a rotation prior, start KLT where the rotation says each feature went, so it
    // only has to correct the prediction error instead of the whole motion.
    int flags = 0;
    const double dt = static_cast<double>(frame.timestamp_ns - previous_timestamp_ns_) * 1e-9;
    if (prior_.valid && camera_ && dt > 0.0 && dt < 0.5) {
      current_points.resize(previous_points.size());
      for (size_t i = 0; i < previous_points.size(); ++i) {
        if (!predict(previous_points[i], dt, &current_points[i])) current_points[i] = previous_points[i];
      }
      flags = cv::OPTFLOW_USE_INITIAL_FLOW;
      stats.predicted = true;
    }
    if (own) {
      if (!stats.predicted) current_points = previous_points;
      patchFlow(previous_pyramid_, pyramid, previous_points, kLargePatch, config_.klt_levels, &current_points, &status);
    } else {
      cv::calcOpticalFlowPyrLK(previous_pyramid_, pyramid, previous_points, current_points, status, error, window,
                               config_.klt_levels, criteria, flags);
    }
    // The backward pass must not start at the original positions (that would bias the
    // forward-backward check toward passing): it starts from the tracked positions, moved
    // back by the inverse rotation when a prior exists.
    const auto trackBack = [&]() {
      back_points = current_points;
      if (flags == cv::OPTFLOW_USE_INITIAL_FLOW) {
        for (size_t i = 0; i < current_points.size(); ++i) {
          if (!predict(current_points[i], -dt, &back_points[i])) back_points[i] = current_points[i];
        }
      }
      if (own) {
        patchFlow(pyramid, previous_pyramid_, current_points, kLargePatch, config_.klt_levels, &back_points, &back_status);
      } else {
        cv::calcOpticalFlowPyrLK(pyramid, previous_pyramid_, current_points, back_points, back_status, error, window,
                                 config_.klt_levels, criteria, cv::OPTFLOW_USE_INITIAL_FLOW);
      }
    };
    if (config_.klt_refine_window > 0) {
      // Refined first, then checked with the large window: a track on which the two windows disagree
      // sits on a depth edge and is dropped. Blurred frames have few tracks and the small window is
      // less reliable there; then every track the large window follows is kept.
      constexpr double kMaxCorrectionPx = 2.0, kMaxCorrectionFewTracksPx = 1.0;
      const std::vector<cv::Point2f> coarse = current_points;
      refineTracks(own, previous_pyramid_, pyramid, config_.klt_refine_window, previous_points, status, kMaxCorrectionPx,
                   &current_points);
      trackBack();
      int consistent = 0;
      for (size_t i = 0; i < current_points.size(); ++i) {
        consistent += (status[i] && back_status[i] &&
                       cv::norm(back_points[i] - previous_points[i]) <= config_.fb_threshold_px) ? 1 : 0;
      }
      if (consistent < config_.klt_refine_min_tracks) {
        current_points = coarse;
        trackBack();
        refineTracks(own, previous_pyramid_, pyramid, config_.klt_refine_window, previous_points, status,
                     kMaxCorrectionFewTracksPx, &current_points);
      }
    } else {
      trackBack();
    }

    if (config_.first_patch_half > 0) {
      std::vector<FirstPatch*> patches(current_points.size(), nullptr);
      for (size_t i = 0; i < current_points.size(); ++i) {
        const bool tracked = status[i] && back_status[i] && cv::norm(back_points[i] - previous_points[i]) <= config_.fb_threshold_px;
        const auto first = tracked ? first_patches_.find(previous_features_[i].id) : first_patches_.end();
        if (first != first_patches_.end()) patches[i] = &first->second;
      }
      cv::parallel_for_(cv::Range(0, static_cast<int>(patches.size())), [&](const cv::Range& range) {
        for (auto i = static_cast<size_t>(range.start); i < static_cast<size_t>(range.end); ++i) {
          if (patches[i]) {
            patches[i]->refine(original, config_.first_patch_max_shift_px, config_.first_patch_min_correlation, &current_points[i]);
          }
        }
      });
    }

    const float border = static_cast<float>(config_.border_px);
    std::vector<double> flow;
    std::vector<cv::Point2f> kept_from, kept_to;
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
      f.has_normalized = camera_ && normalize(p, gray.rows, &f.normalized);
      if (!inside || (camera_ && !f.has_normalized)) {
        ++stats.lost_border;
        continue;
      }
      ++f.age;
      flow.push_back(cv::norm(p - previous_points[i]));
      kept_from.push_back(previous_points[i]);
      kept_to.push_back(p);
      kept.push_back(f);
    }
    if (blind_check_ && config_.min_track_correlation > 0.0) {
      // Fewer tracks than this say nothing about the image. If they all end at once, it was a fast motion,
      // unless the contrast went with them.
      constexpr size_t kMinToJudge = 20;
      constexpr double kLightsOut = 0.25;
      cv::Scalar mean, contrast;
      cv::meanStdDev(original, mean, contrast);
      if (kept.size() >= kMinToJudge) {
        stats.median_correlation =
            medianCorrelation(previous_pyramid_[0], pyramid[0], kept_from, kept_to, config_.klt_window);
        blind_ = stats.median_correlation < config_.min_track_correlation;
      } else if (previous_features_.size() >= kMinToJudge && contrast[0] < kLightsOut * previous_contrast_) {
        blind_ = true;
      }
      previous_contrast_ = contrast[0];
      if (blind_) kept.clear();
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
                                         threshold, config_.ransac_confidence, &inliers, config_.ransac_max_iterations,
                                         config_.ransac_method == "usac" ? RobustMethod::Usac : RobustMethod::Ransac);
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
  if (config_.limit_tracks && kept.size() > static_cast<size_t>(std::max(0, config_.max_features))) {
    std::vector<cv::Point2f> pixels;
    std::vector<int> ages;
    for (const auto& f : kept) {
      pixels.push_back(f.pixel);
      ages.push_back(f.age);
    }
    const std::vector<bool> keep = thinCrowdedCells(pixels, ages, gray.size(), config_);
    std::vector<TrackedFeature> fewer;
    for (size_t i = 0; i < kept.size(); ++i) {
      if (keep[i]) fewer.push_back(kept[i]);
    }
    kept.swap(fewer);
  }
  stats.tracked = static_cast<int>(kept.size());

  // --- Top up empty grid cells with new features, when enough tracks were lost or a
  // few frames went by (detection is the most expensive step of a frame).
  const auto detect_start = Clock::now();
  ++frames_since_detection_;
  const bool detect = previous_features_.empty() || static_cast<double>(kept.size()) < config_.redetect_ratio * config_.max_features ||
                      frames_since_detection_ >= config_.redetect_max_interval;
  std::vector<cv::Point2f> existing;
  for (const auto& f : kept) existing.push_back(f.pixel);
  if (detect) frames_since_detection_ = 0;
  const std::vector<cv::Point2f> added =
      detect ? detectGridFeatures(gray, existing, config_, &detector_state_) : std::vector<cv::Point2f>{};
  for (const auto& p : added) {
    TrackedFeature f;
    f.pixel = p;
    f.has_normalized = camera_ && normalize(p, gray.rows, &f.normalized);
    if (camera_ && !f.has_normalized) continue;
    f.id = next_id_++;
    kept.push_back(f);
    ++stats.detected;
  }
  stats.ms_detect = millisecondsSince(detect_start);

  // New features of a blind image wait inside until the next one confirms them: they may be noise as well.
  stats.blind = blind_;
  if (!blind_) {
    out.features = kept;
    out.gray = original;
    if (keep_keypoints_ && camera_) {
      std::vector<cv::Point2f> pixels;
      for (const auto& f : out.features) pixels.push_back(f.pixel);
      std::vector<bool> ok;
      out.keypoints = describeAt(original, pixels, &ok);
      out.keypoints_normalized.assign(pixels.size(), {NAN, NAN});  // no descriptor: not to be matched
      for (size_t i = 0; i < pixels.size(); ++i) {
        if (!ok[i]) continue;
        out.keypoints_normalized[i] = out.features[i].normalized;
        out.features[i].keypoint = static_cast<int>(i);
      }
    }
  }
  if (config_.first_patch_half > 0) {
    std::unordered_map<int64_t, FirstPatch> patches;
    std::vector<std::pair<FirstPatch*, cv::Point2f>> fresh;
    for (const auto& f : kept) {
      auto& patch = patches[f.id];
      const auto old = first_patches_.find(f.id);
      if (old != first_patches_.end()) patch = std::move(old->second);
      if (!patch.valid()) fresh.emplace_back(&patch, f.pixel);
    }
    cv::parallel_for_(cv::Range(0, static_cast<int>(fresh.size())), [&](const cv::Range& range) {
      for (auto i = static_cast<size_t>(range.start); i < static_cast<size_t>(range.end); ++i) {
        fresh[i].first->start(original, fresh[i].second, config_.first_patch_half);
      }
    });
    first_patches_ = std::move(patches);
  }
  previous_features_ = std::move(kept);
  previous_pyramid_ = std::move(pyramid);
  previous_timestamp_ns_ = frame.timestamp_ns;
  prior_ = MotionPrior{};
  stats.ms_total = millisecondsSince(start);
  return out;
}

}  // namespace anchora
