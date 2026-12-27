// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/odometry/place_loop.hpp"

#include "anchora/geometry/rotation.hpp"
#include "anchora/odometry/rig_pnp.hpp"

#include <Eigen/Cholesky>
#include <opencv2/calib3d.hpp>
#include <opencv2/core/hal/hal.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <initializer_list>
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

int cameraOf(const LoopView& view, size_t entry) { return view.camera.empty() ? 0 : view.camera[entry]; }

double focalOf(const PlaceLoopConfig& config, int camera) {
  return camera == 0 ? config.focal_px : config.rig.cameras[static_cast<size_t>(camera)].focal_px;
}

// The poses of all cameras for one of the reference.
std::vector<Pose> cameraPoses(const PlaceLoopConfig& config, const Pose& reference) {
  std::vector<Pose> poses{reference};
  for (size_t c = 1; c < config.rig.cameras.size(); ++c) {
    poses.push_back(config.rig.camFromWorld(static_cast<int>(c), reference));
  }
  return poses;
}

// Nearest landmark by descriptor for every keypoint, unless the current pose explains the match. Not
// cv::BFMatcher: that uses OpenCV's thread pool, which the tracking needs.
Matches matchByDescriptor(const LoopView& view, const std::vector<LoopLandmark>& landmarks,
                          const PlaceLoopConfig& config, float max_ratio, size_t step = 1, bool skip_explained = true) {
  Matches out;
  const std::vector<Pose> cameras = cameraPoses(config, view.cam_from_world);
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
    if (first > config.max_hamming || static_cast<float>(first) >= max_ratio * static_cast<float>(second)) continue;
    const int camera = cameraOf(view, entry);
    const Eigen::Vector3d X = cameras[static_cast<size_t>(camera)].apply(landmarks[landmark].position);
    if (skip_explained && X.z() > 0.0 &&
        (X.head<2>() / X.z() - view.normalized[entry]).norm() <= kExplainedPx / focalOf(config, camera)) {
      continue;
    }
    out.emplace_back(landmark, entry);
  }
  return out;
}

// Every landmark that a keypoint resembles about as much as the most similar one: places that look the same all
// get their votes, where matchByDescriptor would find none of them distinct.
Matches allAlike(const LoopView& view, const std::vector<LoopLandmark>& landmarks, const PlaceLoopConfig& config,
                 size_t step) {
  constexpr int kAsGood = 8;  // bits
  Matches out;
  std::vector<int> distance(landmarks.size());
  for (size_t entry = 0; entry < view.descriptors.size(); entry += step) {
    int first = 257;
    for (size_t l = 0; l < landmarks.size(); ++l) {
      distance[l] = differingBits(view.descriptors[entry], *landmarks[l].descriptor);
      first = std::min(first, distance[l]);
    }
    if (first > config.max_hamming) continue;
    for (size_t l = 0; l < landmarks.size(); ++l) {
      if (distance[l] <= std::min(first + kAsGood, config.max_hamming)) out.emplace_back(l, entry);
    }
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
              Pose* cam_from_old, bool skip_explained = true) {
  const Matches matches = matchByDescriptor(view, place, config, 0.8f, 1, skip_explained);
  if (static_cast<int>(matches.size()) < std::max(config.min_inliers, 6)) return false;
  if (!config.rig.single()) {
    std::vector<RigMatch> rig_matches;
    for (const auto& [landmark, entry] : matches) {
      rig_matches.push_back({place[landmark].position, view.normalized[entry], cameraOf(view, entry)});
    }
    const RigPnpResult solved = solveRigPnp(rig_matches, config.rig, config.threshold_px, 300);
    *cam_from_old = solved.ref_from_world;
    return solved.found && static_cast<int>(solved.inliers.size()) >= config.min_inliers;
  }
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
                          double radius_px, const PlaceLoopConfig& config) {
  struct Pair {
    int distance;
    size_t landmark, entry;
  };
  std::vector<Pair> pairs;
  const std::vector<Pose> cameras = cameraPoses(config, cam_from_old);
  // The keypoints of every camera from left to right, to look only at those near a landmark.
  std::vector<std::vector<std::pair<double, size_t>>> columns(cameras.size());
  for (size_t k = 0; k < view.normalized.size(); ++k) {
    const size_t c = static_cast<size_t>(cameraOf(view, k));
    if (c < columns.size()) columns[c].emplace_back(view.normalized[k].x(), k);
  }
  for (auto& column : columns) std::sort(column.begin(), column.end());
  std::vector<size_t> near;
  for (size_t c = 0; c < cameras.size(); ++c) {
    const int camera = static_cast<int>(c);
    const double radius = radius_px / focalOf(config, camera);
    for (size_t l = 0; l < place.size(); ++l) {
      const Eigen::Vector3d X = cameras[c].apply(place[l].position);
      if (X.z() < kNearM) continue;
      const Eigen::Vector2d projected = X.head<2>() / X.z();
      near.clear();
      for (auto it = std::lower_bound(columns[c].begin(), columns[c].end(), std::make_pair(projected.x() - radius, size_t{0}));
           it != columns[c].end() && it->first <= projected.x() + radius; ++it) {
        if ((view.normalized[it->second] - projected).squaredNorm() <= radius * radius) near.push_back(it->second);
      }
      std::sort(near.begin(), near.end());
      for (size_t k : near) {
        if (view.depth[k] > 0.0 && config.depth_agrees && !config.depth_agrees(X.z(), view.depth[k], camera)) continue;
        const int distance = differingBits(*place[l].descriptor, view.descriptors[k]);
        if (distance <= config.max_hamming) pairs.push_back({distance, l, k});
      }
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
            const std::vector<LoopLandmark>& place, const PlaceLoopConfig& config, double huber, Pose* world_from_old,
            const ExpectedPose* expected = nullptr) {
  Eigen::Vector3d center = Eigen::Vector3d::Zero();  // turn about the landmarks, not a far origin
  for (const LoopLandmark& l : place) center += l.position / static_cast<double>(place.size());
  for (int iteration = 0; iteration < 10; ++iteration) {
    const Eigen::Vector3d pivot = world_from_old->apply(center);
    Eigen::Matrix<double, 6, 6> H = Eigen::Matrix<double, 6, 6>::Zero();
    Eigen::Matrix<double, 6, 1> g = Eigen::Matrix<double, 6, 1>::Zero();
    for (size_t v = 0; v < views.size(); ++v) {
      const std::vector<Pose> cameras = cameraPoses(config, views[v]->cam_from_world);
      for (const auto& [landmark, entry] : matches[v]) {
        const Eigen::Vector3d world = world_from_old->apply(place[landmark].position);
        const int c = cameraOf(*views[v], entry);
        const Pose& camera = cameras[static_cast<size_t>(c)];
        const double scale = focalOf(config, c) / config.focal_px;  // errors count in pixels
        const Eigen::Vector3d X = camera.apply(world);
        if (X.z() < kNearM) continue;
        const Eigen::Vector2d residual = scale * (X.head<2>() / X.z() - views[v]->normalized[entry]);
        const double norm = residual.norm(), weight = norm <= huber ? 1.0 : huber / norm;
        Eigen::Matrix<double, 2, 3> projection;
        projection << 1.0 / X.z(), 0.0, -X.x() / (X.z() * X.z()), 0.0, 1.0 / X.z(), -X.y() / (X.z() * X.z());
        const Eigen::Vector3d arm = world - pivot;
        Eigen::Matrix<double, 3, 6> motion;  // (rotation, translation)
        motion << 0.0, arm.z(), -arm.y(), 1.0, 0.0, 0.0,  //
            -arm.z(), 0.0, arm.x(), 0.0, 1.0, 0.0,        //
            arm.y(), -arm.x(), 0.0, 0.0, 0.0, 1.0;
        const Eigen::Matrix<double, 2, 6> J = scale * projection * camera.R * motion;
        H += weight * J.transpose() * J;
        g += weight * J.transpose() * residual;
      }
    }
    if (expected) {
      // Of the first view: how far its camera is from where it was expected, in units of what one landmark says.
      const Pose cam = compose(views[0]->cam_from_world, *world_from_old);
      const Eigen::Matrix3d world_from_cam = views[0]->cam_from_world.R.transpose();
      const Eigen::Vector3d there = expected->cam_from_old.centerInA();
      const Eigen::Vector3d away = world_from_cam * cam.apply(there);
      const Eigen::Vector3d turn = world_from_cam * logSO3(cam.R * expected->cam_from_old.R.transpose());
      const Eigen::Vector3d arm = world_from_old->apply(there) - pivot;
      Eigen::Matrix<double, 3, 6> motion;
      motion << 0.0, arm.z(), -arm.y(), 1.0, 0.0, 0.0,  //
          -arm.z(), 0.0, arm.x(), 0.0, 1.0, 0.0,        //
          arm.y(), -arm.x(), 0.0, 0.0, 0.0, 1.0;
      const double by_way = std::pow(huber / expected->meters, 2), by_turn = std::pow(huber / (expected->degrees * M_PI / 180.0), 2);
      H += by_way * motion.transpose() * motion;
      g += by_way * motion.transpose() * away;
      H.topLeftCorner<3, 3>().diagonal().array() += by_turn;
      g.head<3>() += by_turn * turn;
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

// The motion near `world_from_old` that explains the most of what the views see of `place`, and what it
// explains in each of them. `radii`: of the search, one after the other, times the threshold.
std::vector<Matches> fit(const std::vector<const LoopView*>& views, const std::vector<LoopLandmark>& place,
                         const PlaceLoopConfig& config, std::initializer_list<double> radii, Pose* world_from_old) {
  std::vector<Matches> matches(views.size());
  const auto search = [&](double radius_px) {
    for (size_t v = 0; v < views.size(); ++v) {
      matches[v] = matchByProjection(*views[v], place, compose(views[v]->cam_from_world, *world_from_old), radius_px,
                                     config);
    }
  };
  for (double radius : radii) {
    search(radius * config.threshold_px);
    // A view with a handful of matches does not see the place: they are chance.
    constexpr size_t kMinPerView = 5;
    for (Matches& m : matches) {
      if (m.size() < kMinPerView) m.clear();
    }
    refine(views, matches, place, config, 2.0 / 3.0 * config.threshold_px / config.focal_px, world_from_old);
  }
  search(config.threshold_px);
  return matches;
}

// How many of `landmarks` all the views together see where `world_from_old` puts them.
int explained(const std::vector<const LoopView*>& views, const std::vector<LoopLandmark>& landmarks,
              const Pose& world_from_old, const PlaceLoopConfig& config) {
  size_t n = 0;
  for (const LoopView* v : views) {
    n += matchByProjection(*v, landmarks, compose(v->cam_from_world, world_from_old), config.threshold_px, config).size();
  }
  return static_cast<int>(n);
}

// The old landmarks that a view has at most `radius_px` from where `world_from_old` puts them; no others can
// speak for it.
std::vector<LoopLandmark> landmarksInPlace(const std::vector<const LoopView*>& views,
                                           const std::vector<LoopLandmark>& old, const Pose& world_from_old,
                                           double radius_px, const PlaceLoopConfig& config) {
  std::vector<bool> use(old.size(), false);
  for (const LoopView* view : views) {
    for (const auto& m : matchByProjection(*view, old, compose(view->cam_from_world, world_from_old), radius_px, config)) use[m.first] = true;
  }
  std::vector<LoopLandmark> out;
  for (size_t i = 0; i < old.size(); ++i) {
    if (use[i]) out.push_back(old[i]);
  }
  return out;
}

// Landmarks with the keypoint that is clearly the most alike near where they should be. Among the many keypoints
// of a textured image one within a few pixels resembles the landmark by chance; seldom so the best of a wide area.
constexpr double kClearRadius = 10.0;  // times the threshold
Matches clearMatches(const LoopView& view, const std::vector<LoopLandmark>& landmarks, const Pose& cam_from_old,
                     double radius_px, const PlaceLoopConfig& config) {
  Matches out;
  const std::vector<Pose> cameras = cameraPoses(config, cam_from_old);
  std::vector<std::vector<std::pair<double, size_t>>> columns(cameras.size());
  for (size_t k = 0; k < view.normalized.size(); ++k) columns[static_cast<size_t>(cameraOf(view, k))].emplace_back(view.normalized[k].x(), k);
  for (auto& column : columns) std::sort(column.begin(), column.end());
  std::vector<std::pair<int, size_t>> taken(view.normalized.size(), {257, 0});  // by keypoint: distance, landmark
  for (size_t c = 0; c < cameras.size(); ++c) {
    const double radius = radius_px / focalOf(config, static_cast<int>(c));
    const double close = config.threshold_px / focalOf(config, static_cast<int>(c));
    for (size_t l = 0; l < landmarks.size(); ++l) {
      const Eigen::Vector3d X = cameras[c].apply(landmarks[l].position);
      if (X.z() < kNearM) continue;
      const Eigen::Vector2d projected = X.head<2>() / X.z();
      int first = 257, second = 257;
      size_t best = 0;
      for (auto it = std::lower_bound(columns[c].begin(), columns[c].end(), std::make_pair(projected.x() - radius, size_t{0}));
           it != columns[c].end() && it->first <= projected.x() + radius; ++it) {
        const size_t k = it->second;
        if ((view.normalized[k] - projected).squaredNorm() > radius * radius) continue;
        const int distance = differingBits(*landmarks[l].descriptor, view.descriptors[k]);
        // The same corner on another pyramid level is no other candidate.
        const bool twin = first < 257 && (view.normalized[k] - view.normalized[best]).norm() <= close;
        if (distance < first) {
          if (!twin) second = first;
          first = distance;
          best = k;
        } else if (distance < second && !twin) {
          second = distance;
        }
      }
      if (first > config.max_hamming || first >= 0.8 * second || first >= taken[best].first) continue;
      if (view.depth[best] > 0.0 && config.depth_agrees && !config.depth_agrees(X.z(), view.depth[best], static_cast<int>(c))) continue;
      taken[best] = {first, l};
    }
  }
  for (size_t k = 0; k < taken.size(); ++k) {
    if (taken[k].first < 257) out.emplace_back(taken[k].second, k);
  }
  return out;
}

int clearlyExplained(const std::vector<const LoopView*>& views, const std::vector<LoopLandmark>& landmarks,
                     const Pose& world_from_old, const PlaceLoopConfig& config) {
  int n = 0;
  for (const LoopView* v : views) {
    const Pose pose = compose(v->cam_from_world, world_from_old);
    const std::vector<Pose> cameras = cameraPoses(config, pose);
    for (const auto& [landmark, entry] : clearMatches(*v, landmarks, pose, kClearRadius * config.threshold_px, config)) {
      const int c = cameraOf(*v, entry);
      const Eigen::Vector3d X = cameras[static_cast<size_t>(c)].apply(landmarks[landmark].position);
      n += (X.head<2>() / X.z() - v->normalized[entry]).norm() * focalOf(config, c) <= config.threshold_px ? 1 : 0;
    }
  }
  return n;
}

void fitClearly(const std::vector<const LoopView*>& views, const std::vector<LoopLandmark>& landmarks,
                const PlaceLoopConfig& config, Pose* world_from_old) {
  std::vector<Matches> matches(views.size());
  for (double radius : {kClearRadius, 5.0, 10.0 / 3.0, 2.0}) {
    for (size_t v = 0; v < views.size(); ++v) {
      matches[v] = clearMatches(*views[v], landmarks, compose(views[v]->cam_from_world, *world_from_old),
                                radius * config.threshold_px, config);
    }
    refine(views, matches, landmarks, config, 2.0 / 3.0 * config.threshold_px / config.focal_px, world_from_old);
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
  const Matches votes = matchByDescriptor(current, old, config, 0.9f, 2);

  // Patterns that repeat (shelves, tiles) fit in several places. What tells them apart is how many of all the
  // old landmarks a place explains in all the keyframes, not the matches of the current one with the place.
  const bool check_support = config.min_support_ratio > 0.0;
  const auto tooSmall = [&](const PlaceLoop& loop) {
    return loop.shift_m < std::max(config.min_shift_m, 1.5 * config.noise_ratio * loop.distance_m);
  };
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
    const std::vector<Matches> matches = fit(views, place, config, {5.0, 10.0 / 3.0, 2.0, 4.0 / 3.0}, &world_from_old);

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
    if (check_support) {
      loop.support = explained(views, old, world_from_old, config);
      if (loop.support <= best.support) continue;
    } else if (tooSmall(loop) || matches[0].size() <= best.matches.size()) {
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
  if (!best.found || !check_support) return best;
  if (tooSmall(best)) {  // the best explanation is that nothing has to be corrected
    best.candidate = best.found = false;
    return best;
  }
  // A camera that is where the old landmarks say it is sees most of them in place, and the search above has
  // left out just these. Do they speak against the loop?
  constexpr double kInPlaceRadius = 10.0;
  const std::vector<LoopLandmark> near = landmarksInPlace(views, old, Pose{}, kInPlaceRadius * config.threshold_px, config);
  Pose in_place;
  fit(views, near, config, {kInPlaceRadius, 5.0, 10.0 / 3.0, 2.0, 4.0 / 3.0}, &in_place);
  best.support_in_place = explained(views, near, in_place, config);
  // Drift so small that the landmarks are found this way too leads to the same place as the loop.
  const Eigen::Vector3d stays = compose(current.cam_from_world, in_place).centerInA();
  const bool same = (stays - best.cam_from_old.centerInA()).norm() <= 0.5 * best.shift_m;
  if (!same && best.support <= config.min_support_ratio * best.support_in_place) best.candidate = best.found = false;
  return best;
}

Pose localizeExpected(const LoopView& view, const std::vector<LoopLandmark>& old, const Pose& start,
                      const ExpectedPose& expected, const PlaceLoopConfig& config, int* support) {
  const std::vector<const LoopView*> views{&view};
  std::vector<Matches> matches(1);
  Pose world_from_old = compose(inverse(view.cam_from_world), start);
  const double noise = 2.0 / 3.0 * config.threshold_px / config.focal_px;  // of a landmark, map and keypoint together
  for (double radius : {kClearRadius, 5.0, 10.0 / 3.0, 2.0}) {
    matches[0] = clearMatches(view, old, compose(view.cam_from_world, world_from_old), radius * config.threshold_px, config);
    refine(views, matches, old, config, noise, &world_from_old, &expected);
  }
  *support = clearlyExplained(views, old, world_from_old, config);
  return compose(view.cam_from_world, world_from_old);
}

PlaceFit checkPlace(const LoopView& current, const std::deque<LoopView>& recent, const std::vector<LoopLandmark>& old,
                    const Pose& cam_from_old, const PlaceLoopConfig& config) {
  std::vector<const LoopView*> views{&current};
  for (const LoopView& v : recent) views.push_back(&v);
  // Every keyframe says where it could be, on its own: among the landmarks of one place at a time, where a
  // pattern that repeats elsewhere does not hide the matches.
  std::vector<Pose> hypotheses{compose(inverse(current.cam_from_world), cam_from_old)};
  for (const LoopView* view : views) {
    const Matches votes = allAlike(*view, old, config, 2);
    for (int64_t center : votedPlaces(votes, old, config.place_keyframes, config.max_places)) {
      std::vector<LoopLandmark> place;
      for (const LoopLandmark& l : old) {
        if (std::abs(l.created_keyframe - center) <= config.place_keyframes) place.push_back(l);
      }
      Pose pose;
      if (localize(*view, place, config, &pose, false)) hypotheses.push_back(compose(inverse(view->cam_from_world), pose));
    }
  }
  constexpr double kSamePlaceM = 0.10, kSamePlaceDeg = 2.0;
  const auto same = [&](const Pose& a, const Pose& b) {
    return (a.centerInA() - b.centerInA()).norm() < kSamePlaceM && rotationAngleDeg(a.R, b.R) < kSamePlaceDeg;
  };
  std::vector<std::pair<int, Pose>> places;  // support, the current keyframe
  for (Pose& h : hypotheses) {
    fitClearly(views, old, config, &h);
    places.emplace_back(clearlyExplained(views, old, h, config), compose(current.cam_from_world, h));
  }
  const auto most = std::max_element(places.begin(), places.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
  PlaceFit out;
  out.support = most->first;
  out.cam_from_old = most->second;
  out.moved = !same(most->second, places.front().second);
  for (const auto& [support, pose] : places) {
    if (!same(pose, most->second)) out.rival = std::max(out.rival, support);
  }
  return out;
}

}  // namespace anchora
