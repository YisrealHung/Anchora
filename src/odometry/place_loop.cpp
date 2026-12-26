// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/odometry/place_loop.hpp"

#include "anchora/geometry/rotation.hpp"

#include <Eigen/Cholesky>
#include <opencv2/calib3d.hpp>
#include <opencv2/core/hal/hal.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <unordered_map>

namespace anchora {
namespace {

// The bits of two descriptors that differ. A loop search compares some ten million pairs.
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
__attribute__((target("popcnt")))
#endif
int differingBits(const Descriptor& a, const Descriptor& b) {
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
  std::array<uint64_t, 4> x, y;
  std::memcpy(x.data(), a.data(), 32);
  std::memcpy(y.data(), b.data(), 32);
  return __builtin_popcountll(x[0] ^ y[0]) + __builtin_popcountll(x[1] ^ y[1]) + __builtin_popcountll(x[2] ^ y[2]) +
         __builtin_popcountll(x[3] ^ y[3]);
#else
  return cv::hal::normHamming(a.data(), b.data(), 32);
#endif
}

using Matches = std::vector<std::pair<size_t, size_t>>;  // (landmark, entry of the view)

// What the current pose explains (the places just passed) is no evidence of drift.
constexpr double kExplainedPx = 10.0;
constexpr double kNearM = 0.2;

// Nearest landmark by descriptor for every keypoint, unless the current pose explains the match. Not
// cv::BFMatcher: that uses OpenCV's thread pool, which the tracking needs.
Matches matchByDescriptor(const LoopView& view, const std::vector<LoopLandmark>& landmarks, int max_hamming,
                          float max_ratio, double explained, size_t step = 1) {
  Matches out;
  if (landmarks.size() < 2 || view.descriptors.empty()) return out;
  for (size_t entry = 0; entry < view.descriptors.size(); entry += step) {
    int first = 257, second = 257;
    size_t landmark = 0;
    for (size_t l = 0; l < landmarks.size(); ++l) {
      const int distance = differingBits(view.descriptors[entry], *landmarks[l].descriptor);
      if (distance < first) {
        second = first;
        first = distance;
        landmark = l;
      } else if (distance < second) {
        second = distance;
      }
    }
    if (first > max_hamming || static_cast<float>(first) >= max_ratio * static_cast<float>(second)) continue;
    const Eigen::Vector3d X = view.cam_from_world.apply(landmarks[landmark].position);
    if (X.z() > 0.0 && (X.head<2>() / X.z() - view.normalized[entry]).norm() <= explained) continue;
    out.emplace_back(landmark, entry);
  }
  return out;
}

// The keyframes around which most of the matched landmarks were created, best first.
std::vector<int64_t> votedPlaces(const Matches& matches, const std::vector<LoopLandmark>& landmarks, int half_width,
                                 int max_places) {
  constexpr int kMinVotes = 5;
  int64_t last = 0;
  for (const auto& m : matches) last = std::max(last, landmarks[m.first].created_keyframe);
  std::vector<int> votes(static_cast<size_t>(last + 1), 0);
  for (const auto& m : matches) ++votes[static_cast<size_t>(std::max<int64_t>(landmarks[m.first].created_keyframe, 0))];
  std::vector<int64_t> places;
  for (int n = 0; n < max_places; ++n) {
    int64_t best = -1;
    int best_sum = kMinVotes - 1, sum = 0;
    for (int64_t k = -half_width; k <= last; ++k) {  // sliding sum over [k - half_width, k + half_width]
      if (k + half_width <= last) sum += votes[static_cast<size_t>(k + half_width)];
      if (k - half_width - 1 >= 0) sum -= votes[static_cast<size_t>(k - half_width - 1)];
      if (k >= 0 && sum > best_sum) {
        best_sum = sum;
        best = k;
      }
    }
    if (best < 0) break;
    places.push_back(best);
    for (int64_t k = std::max<int64_t>(best - half_width, 0); k <= std::min(best + half_width, last); ++k) {
      votes[static_cast<size_t>(k)] = 0;
    }
  }
  return places;
}

// The current camera among the landmarks of one place.
bool localize(const LoopView& view, const std::vector<LoopLandmark>& place, const PlaceLoopConfig& config,
              Pose* cam_from_old) {
  const Matches matches =
      matchByDescriptor(view, place, config.max_hamming, 0.8f, kExplainedPx / config.focal_px);
  if (static_cast<int>(matches.size()) < std::max(config.min_inliers, 6)) return false;
  std::vector<cv::Point3d> object;
  std::vector<cv::Point2d> image;
  for (const auto& [landmark, entry] : matches) {
    const Eigen::Vector3d& X = place[landmark].position;
    object.emplace_back(X.x(), X.y(), X.z());
    image.emplace_back(view.normalized[entry].x(), view.normalized[entry].y());
  }
  const cv::Mat identity = cv::Mat::eye(3, 3, CV_64F);
  cv::Mat rvec, tvec;
  std::vector<int> inliers;
  try {
    if (!cv::solvePnPRansac(object, image, identity, cv::noArray(), rvec, tvec, false, 300,
                            static_cast<float>(config.threshold_px / config.focal_px), 0.999, inliers,
                            cv::SOLVEPNP_SQPNP) ||
        static_cast<int>(inliers.size()) < config.min_inliers) {
      return false;
    }
    std::vector<cv::Point3d> inlier_object;
    std::vector<cv::Point2d> inlier_image;
    for (int i : inliers) {
      inlier_object.push_back(object[static_cast<size_t>(i)]);
      inlier_image.push_back(image[static_cast<size_t>(i)]);
    }
    cv::solvePnPRefineLM(inlier_object, inlier_image, identity, cv::noArray(), rvec, tvec);
  } catch (const cv::Exception&) {
    return false;
  }
  cv::Mat R;
  cv::Rodrigues(rvec, R);
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) cam_from_old->R(r, c) = R.at<double>(r, c);
    cam_from_old->t[r] = tvec.at<double>(r);
  }
  return true;
}

Pose compose(const Pose& a, const Pose& b) { return {a.R * b.R, a.R * b.t + a.t}; }
Pose inverse(const Pose& a) { return {a.R.transpose(), a.centerInA()}; }

// Landmarks and keypoints that belong together if the camera is at `cam_from_old`: closest descriptors
// first, one to one.
Matches matchByProjection(const LoopView& view, const std::vector<LoopLandmark>& place, const Pose& cam_from_old,
                          double radius, const PlaceLoopConfig& config) {
  struct Pair {
    int distance;
    size_t landmark, entry;
  };
  std::vector<Pair> pairs;
  for (size_t l = 0; l < place.size(); ++l) {
    const Eigen::Vector3d X = cam_from_old.apply(place[l].position);
    if (X.z() < kNearM) continue;
    const Eigen::Vector2d projected = X.head<2>() / X.z();
    for (size_t k = 0; k < view.normalized.size(); ++k) {
      if ((view.normalized[k] - projected).squaredNorm() > radius * radius) continue;
      if (view.depth[k] > 0.0 && config.depth_agrees && !config.depth_agrees(X.z(), view.depth[k])) continue;
      const int distance = differingBits(*place[l].descriptor, view.descriptors[k]);
      if (distance <= config.max_hamming) pairs.push_back({distance, l, k});
    }
  }
  std::stable_sort(pairs.begin(), pairs.end(), [](const Pair& a, const Pair& b) { return a.distance < b.distance; });
  std::vector<bool> landmark_taken(place.size(), false), entry_taken(view.normalized.size(), false);
  Matches out;
  for (const Pair& p : pairs) {
    if (landmark_taken[p.landmark] || entry_taken[p.entry]) continue;
    landmark_taken[p.landmark] = entry_taken[p.entry] = true;
    out.emplace_back(p.landmark, p.entry);
  }
  return out;
}

// Gauss-Newton on `world_from_old`, the one motion that takes the old landmarks to where all the views
// see them. Huber loss.
void refine(const std::vector<const LoopView*>& views, const std::vector<Matches>& matches,
            const std::vector<LoopLandmark>& place, double huber, Pose* world_from_old) {
  Eigen::Vector3d center = Eigen::Vector3d::Zero();  // turn about the landmarks, not a far origin
  for (const LoopLandmark& l : place) center += l.position / static_cast<double>(place.size());
  for (int iteration = 0; iteration < 10; ++iteration) {
    const Eigen::Vector3d pivot = world_from_old->apply(center);
    Eigen::Matrix<double, 6, 6> H = Eigen::Matrix<double, 6, 6>::Zero();
    Eigen::Matrix<double, 6, 1> g = Eigen::Matrix<double, 6, 1>::Zero();
    for (size_t v = 0; v < views.size(); ++v) {
      const Pose& camera = views[v]->cam_from_world;
      for (const auto& [landmark, entry] : matches[v]) {
        const Eigen::Vector3d world = world_from_old->apply(place[landmark].position);
        const Eigen::Vector3d X = camera.apply(world);
        if (X.z() < kNearM) continue;
        const Eigen::Vector2d residual = X.head<2>() / X.z() - views[v]->normalized[entry];
        const double norm = residual.norm(), weight = norm <= huber ? 1.0 : huber / norm;
        Eigen::Matrix<double, 2, 3> projection;
        projection << 1.0 / X.z(), 0.0, -X.x() / (X.z() * X.z()), 0.0, 1.0 / X.z(), -X.y() / (X.z() * X.z());
        const Eigen::Vector3d arm = world - pivot;
        Eigen::Matrix<double, 3, 6> motion;  // (rotation, translation)
        motion << 0.0, arm.z(), -arm.y(), 1.0, 0.0, 0.0,  //
            -arm.z(), 0.0, arm.x(), 0.0, 1.0, 0.0,        //
            arm.y(), -arm.x(), 0.0, 0.0, 0.0, 1.0;
        const Eigen::Matrix<double, 2, 6> J = projection * camera.R * motion;
        H += weight * J.transpose() * J;
        g += weight * J.transpose() * residual;
      }
    }
    H.diagonal() += 1e-9 * Eigen::Matrix<double, 6, 1>::Ones() + 1e-6 * H.diagonal();
    const Eigen::Matrix<double, 6, 1> step = -H.ldlt().solve(g);
    if (!step.allFinite()) return;
    const Eigen::Matrix3d R = expSO3(step.head<3>());
    world_from_old->t = R * (world_from_old->t - pivot) + pivot + step.tail<3>();
    world_from_old->R = R * world_from_old->R;
    if (step.norm() < 1e-7) return;
  }
}

}  // namespace

PlaceLoop findPlaceLoop(const LoopView& current, const std::deque<LoopView>& recent,
                        const std::vector<LoopLandmark>& old, const PlaceLoopConfig& config) {
  PlaceLoop best;
  if (static_cast<int>(old.size()) < config.min_inliers || static_cast<int>(current.descriptors.size()) < config.min_inliers) {
    return best;
  }
  // Loose ratio: a landmark may have been created twice, and the votes sort out the rest. Every other
  // keypoint is enough to vote.
  const Matches votes = matchByDescriptor(current, old, config.max_hamming, 0.9f, kExplainedPx / config.focal_px, 2);

  std::vector<const LoopView*> views{&current};
  for (const LoopView& v : recent) views.push_back(&v);

  for (int64_t center : votedPlaces(votes, old, config.place_keyframes, config.max_places)) {
    std::vector<LoopLandmark> place;
    std::vector<size_t> index;  // in `old`
    for (size_t i = 0; i < old.size(); ++i) {
      if (std::abs(old[i].created_keyframe - center) > config.place_keyframes) continue;
      place.push_back(old[i]);
      index.push_back(i);
    }
    Pose cam_from_old;
    if (!localize(current, place, config, &cam_from_old)) continue;
    best.candidate = true;

    Pose world_from_old = compose(inverse(current.cam_from_world), cam_from_old);
    std::vector<Matches> matches(views.size());
    const auto search = [&](double radius_px) {
      for (size_t v = 0; v < views.size(); ++v) {
        matches[v] = matchByProjection(*views[v], place, compose(views[v]->cam_from_world, world_from_old),
                                       radius_px / config.focal_px, config);
      }
    };
    for (double radius_px : {5.0, 10.0 / 3.0, 2.0, 4.0 / 3.0}) {
      search(radius_px * config.threshold_px);
      // A view with a handful of matches does not see the place: they are chance.
      constexpr size_t kMinPerView = 5;
      for (Matches& m : matches) {
        if (m.size() < kMinPerView) m.clear();
      }
      refine(views, matches, place, 2.0 / 3.0 * config.threshold_px / config.focal_px, &world_from_old);
    }
    search(config.threshold_px);

    PlaceLoop loop;
    for (const Matches& m : matches) loop.views += static_cast<int>(m.size()) >= config.min_inliers ? 1 : 0;
    if (static_cast<int>(matches[0].size()) < config.min_inliers || loop.views < config.min_views) continue;
    loop.cam_from_old = compose(current.cam_from_world, world_from_old);
    loop.shift_m = (loop.cam_from_old.centerInA() - current.cam_from_world.centerInA()).norm();
    std::vector<double> distances;
    for (const auto& m : matches[0]) distances.push_back(loop.cam_from_old.apply(place[m.first].position).norm());
    std::nth_element(distances.begin(), distances.begin() + static_cast<std::ptrdiff_t>(distances.size() / 2),
                     distances.end());
    loop.distance_m = distances[distances.size() / 2];
    if (loop.shift_m < std::max(config.min_shift_m, 1.5 * config.noise_ratio * loop.distance_m) ||
        matches[0].size() <= best.matches.size()) {
      continue;
    }
    loop.candidate = loop.found = true;
    std::unordered_map<int64_t, int> created;
    int most = 0;
    for (const auto& [landmark, entry] : matches[0]) {
      const int count = ++created[place[landmark].created_keyframe];
      if (count > most) {
        most = count;
        loop.target_keyframe = place[landmark].created_keyframe;
      }
      loop.matches.emplace_back(index[landmark], entry);
    }
    best = std::move(loop);
  }
  return best;
}

}  // namespace anchora
