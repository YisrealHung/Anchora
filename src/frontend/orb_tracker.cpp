// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/frontend/orb_tracker.hpp"

#include "anchora/frontend/outlier_rejection.hpp"

#include <opencv2/calib3d.hpp>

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

// The keypoints by image cell, to look only at those near a place.
class KeypointGrid {
 public:
  KeypointGrid(const std::vector<OrbKeypoint>& keypoints, const cv::Size& size)
      : cols_(size.width / kCell + 1), rows_(size.height / kCell + 1), cells_(static_cast<size_t>(cols_ * rows_)) {
    for (size_t k = 0; k < keypoints.size(); ++k) {
      const int x = std::clamp(static_cast<int>(keypoints[k].pixel.x) / kCell, 0, cols_ - 1);
      const int y = std::clamp(static_cast<int>(keypoints[k].pixel.y) / kCell, 0, rows_ - 1);
      cells_[static_cast<size_t>(y * cols_ + x)].push_back(static_cast<int>(k));
    }
  }
  // Calls visit(k) for every keypoint of the cells that a square of `radius` around p touches.
  template <typename Visit>
  void near(const cv::Point2f& p, float radius, const Visit& visit) const {
    const auto cell = [](float v) { return static_cast<int>(std::floor(v / kCell)); };
    for (int y = std::max(0, cell(p.y - radius)); y <= std::min(rows_ - 1, cell(p.y + radius)); ++y) {
      for (int x = std::max(0, cell(p.x - radius)); x <= std::min(cols_ - 1, cell(p.x + radius)); ++x) {
        for (int k : cells_[static_cast<size_t>(y * cols_ + x)]) visit(k);
      }
    }
  }

 private:
  static constexpr int kCell = 20;
  int cols_, rows_;
  std::vector<std::vector<int>> cells_;
};

}  // namespace

OrbTracker::OrbTracker(const FrontendConfig& config, CameraModelPtr camera)
    : CameraTracker(std::move(camera)), config_(config) {}

void OrbTracker::reset() { tracks_.clear(); }

std::vector<int> OrbTracker::match(const std::vector<OrbKeypoint>& keypoints, const cv::Size& size) {
  constexpr float kSameCornerPx = 4.0f;  // the same corner on another level is no competitor
  const KeypointGrid grid(keypoints, size);
  std::vector<int> found(tracks_.size(), -1);
  std::vector<int> owner(keypoints.size(), -1), distance(keypoints.size(), 257);
  const auto search = [&](double radius_px) {
    const float radius = static_cast<float>(radius_px);
    for (size_t i = 0; i < tracks_.size(); ++i) {
      if (found[i] >= 0) continue;
      const Track& t = tracks_[i];
      int best = 257, second = 257, at = -1;
      grid.near(t.expected, radius, [&](int k) {
        const OrbKeypoint& q = keypoints[static_cast<size_t>(k)];
        if (std::abs(q.octave - t.octave) > 1 || cv::norm(q.pixel - t.expected) > radius) return;
        const int d = hammingDistance(q.descriptor, t.descriptor);
        const bool other = at < 0 || cv::norm(keypoints[static_cast<size_t>(at)].pixel - q.pixel) > kSameCornerPx;
        if (d < best) {
          if (other) second = best;
          best = d;
          at = k;
        } else if (d < second && other) {
          second = d;
        }
      });
      if (at < 0 || best > config_.orb_max_hamming || best > config_.orb_max_ratio * second) continue;
      // One keypoint shows one track: the more similar one.
      const size_t k = static_cast<size_t>(at);
      if (best >= distance[k]) continue;
      if (owner[k] >= 0) found[static_cast<size_t>(owner[k])] = -1;
      owner[k] = static_cast<int>(i);
      distance[k] = best;
      found[i] = at;
    }
  };
  search(config_.orb_search_px);

  // What the prediction missed, mostly a change of the rotation, is nearly an affine motion of the image. The tracks
  // not found yet are searched for again around the corrected places, where fewer keypoints compete.
  std::vector<cv::Point2f> from, to;
  for (size_t i = 0; i < tracks_.size(); ++i) {
    if (found[i] < 0) continue;
    from.push_back(tracks_[i].expected);
    to.push_back(keypoints[static_cast<size_t>(found[i])].pixel);
  }
  constexpr size_t kMinMatches = 12;
  constexpr int kMinInliers = 10;
  if (from.size() < kMinMatches) return found;
  cv::Mat inliers;
  const cv::Mat A = cv::estimateAffine2D(from, to, inliers, cv::RANSAC, 6.0, 200, 0.99, 5);
  if (A.empty() || cv::countNonZero(inliers) < kMinInliers) return found;
  const cv::Matx23d M = A;
  for (Track& t : tracks_) {
    const cv::Vec2d p = M * cv::Vec3d(t.expected.x, t.expected.y, 1.0);
    t.expected = cv::Point2f(static_cast<float>(p[0]), static_cast<float>(p[1]));
  }
  search(config_.orb_refine_px);
  return found;
}

TrackedFrame OrbTracker::track(const ImageFrame& frame) {
  const auto start = Clock::now();
  TrackedFrame out;
  out.timestamp_ns = frame.timestamp_ns;
  TrackerStats& stats = out.stats;
  const cv::Mat gray = toGray(frame.image);
  out.gray = gray;
  stats.ms_preprocess = millisecondsSince(start);

  const auto detect_start = Clock::now();
  OrbConfig orb;
  orb.features = config_.orb_features;
  std::vector<OrbKeypoint> keypoints = detectOrbParallel(gray, orb);
  refineOrb(gray, &keypoints);
  stats.ms_detect = millisecondsSince(detect_start);

  // --- Find the tracks again, from where the rotation says each one went.
  const auto track_start = Clock::now();
  const double dt = static_cast<double>(frame.timestamp_ns - previous_timestamp_ns_) * 1e-9;
  stats.predicted = !tracks_.empty() && prior_.valid && camera_ && dt > 0.0 && dt < 0.5;
  for (Track& t : tracks_) {
    if (t.unseen == 0) ++stats.previous;
    cv::Point2f p;
    if (stats.predicted && predict(t.expected, dt, &p)) t.expected = p;
  }
  std::vector<int> found = match(keypoints, gray.size());

  const float border = static_cast<float>(config_.border_px);
  const auto usable = [&](const cv::Point2f& p, TrackedFeature* f) {
    f->pixel = p;
    f->depth_m = 0.0f;
    f->has_normalized = normalize(p, gray.rows, &f->normalized);
    return p.x >= border && p.y >= border && p.x <= gray.cols - 1 - border && p.y <= gray.rows - 1 - border &&
           (f->has_normalized || !camera_);
  };
  std::vector<bool> taken(keypoints.size(), false);  // shows a track, even if a wrong one
  std::vector<TrackedFeature> now(tracks_.size());
  std::vector<size_t> consecutive;  // tracks seen in the previous frame as well
  std::vector<double> flow;
  for (size_t i = 0; i < tracks_.size(); ++i) {
    if (found[i] < 0) continue;
    now[i] = tracks_[i].feature;
    if (!usable(keypoints[static_cast<size_t>(found[i])].pixel, &now[i])) {
      ++stats.lost_border;
      found[i] = -1;
      continue;
    }
    taken[static_cast<size_t>(found[i])] = true;
    now[i].keypoint = keep_keypoints_ ? found[i] : -1;
    ++now[i].age;
    if (tracks_[i].unseen > 0) continue;
    consecutive.push_back(i);
    flow.push_back(cv::norm(now[i].pixel - tracks_[i].feature.pixel));
  }
  stats.median_flow_px = median(flow);
  stats.ms_track = millisecondsSince(track_start);

  // --- Epipolar RANSAC, skipped when the camera barely moved (degenerate).
  if (consecutive.size() >= 8 && stats.median_flow_px >= config_.min_flow_for_ransac_px) {
    const auto ransac_start = Clock::now();
    // ORB keypoints lie on the pixels of their level, less exact than optical flow.
    const double threshold_px = 2.0 * config_.ransac_threshold_px;
    std::vector<cv::Point2f> a, b;
    for (size_t i : consecutive) {
      a.push_back(camera_ ? tracks_[i].feature.normalized : tracks_[i].feature.pixel);
      b.push_back(camera_ ? now[i].normalized : now[i].pixel);
    }
    std::vector<uchar> inliers;
    stats.ransac_ran = epipolarInliers(a, b, camera_ ? EpipolarModel::Essential : EpipolarModel::Fundamental,
                                       camera_ ? threshold_px / camera_->fx() : threshold_px, config_.ransac_confidence,
                                       &inliers, config_.ransac_max_iterations,
                                       config_.ransac_method == "usac" ? RobustMethod::Usac : RobustMethod::Ransac);
    const auto rejected = static_cast<int>(std::count(inliers.begin(), inliers.end(), 0));
    if (stats.ransac_ran && rejected > config_.max_ransac_reject_ratio * static_cast<double>(consecutive.size())) {
      stats.ransac_degenerate = true;
    } else if (stats.ransac_ran) {
      stats.lost_ransac = rejected;
      for (size_t k = 0; k < consecutive.size(); ++k) {
        if (inliers[k]) continue;
        out.rejected.push_back(now[consecutive[k]].pixel);
        found[consecutive[k]] = -1;
      }
    }
    stats.ms_ransac = millisecondsSince(ransac_start);
  }

  // --- The tracks for the next frame, and a new one for every keypoint that shows none. One corner found on
  // several levels gives one feature.
  constexpr int kSeparationPx = 3;
  cv::Mat occupied = cv::Mat::zeros(gray.size(), CV_8U);
  const auto occupy = [&](const cv::Point2f& p) { cv::circle(occupied, p, kSeparationPx, cv::Scalar(255), cv::FILLED); };
  const cv::Rect2f around(-60.0f, -60.0f, static_cast<float>(gray.cols) + 120.0f, static_cast<float>(gray.rows) + 120.0f);
  std::vector<Track> next;
  for (size_t i = 0; i < tracks_.size(); ++i) {
    Track t = tracks_[i];
    if (found[i] >= 0) {
      const OrbKeypoint& k = keypoints[static_cast<size_t>(found[i])];
      t = {now[i], k.descriptor, k.octave, 0, k.pixel};
      occupy(k.pixel);
      out.features.push_back(t.feature);
      ++stats.tracked;
    } else {
      if (t.unseen == 0) ++stats.lost_klt;
      if (++t.unseen > config_.orb_memory_frames || !around.contains(t.expected)) continue;
    }
    next.push_back(t);
  }
  for (size_t k = 0; k < keypoints.size(); ++k) {
    Track t;
    if (taken[k] || !usable(keypoints[k].pixel, &t.feature)) continue;
    const cv::Point2f& p = keypoints[k].pixel;
    if (occupied.at<uchar>(static_cast<int>(p.y), static_cast<int>(p.x))) continue;
    t.feature.keypoint = keep_keypoints_ ? static_cast<int>(k) : -1;
    t.feature.id = next_id_++;
    t.descriptor = keypoints[k].descriptor;
    t.octave = keypoints[k].octave;
    t.expected = p;
    occupy(p);
    out.features.push_back(t.feature);
    next.push_back(t);
    ++stats.detected;
  }
  tracks_ = std::move(next);
  if (keep_keypoints_) {
    out.keypoints_normalized.resize(keypoints.size());
    for (size_t k = 0; k < keypoints.size(); ++k) {
      if (!normalize(keypoints[k].pixel, gray.rows, &out.keypoints_normalized[k])) out.keypoints_normalized[k] = {NAN, NAN};
    }
    out.keypoints = std::move(keypoints);
  }
  previous_timestamp_ns_ = frame.timestamp_ns;
  prior_ = MotionPrior{};
  stats.ms_total = millisecondsSince(start);
  return out;
}

}  // namespace anchora
