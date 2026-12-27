// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "anchora/camera/rig_geometry.hpp"
#include "anchora/geometry/two_view.hpp"
#include "anchora/odometry/map.hpp"

#include <Eigen/Core>

#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <utility>
#include <vector>

namespace anchora {

// Loop search by place (docs/validation/2026-12-26_loop_by_place.md). Two things make a loop hard to
// find after a long way: the drift puts the old landmarks far from where the camera believes to be, and
// one keyframe seen from a few meters measures the correction only to some decimeters.
// So the old landmarks are searched without regard to distance: the matches vote for the stretch of
// keyframes that created them, and only that stretch is matched again. Then one correction has to
// explain several recent keyframes at once, which ties it down and shows that it is no coincidence.

// ORB keypoints of a keyframe with its pose in the current (drifted) map.
struct LoopView {
  int64_t keyframe = 0;
  Pose cam_from_world;
  std::vector<Descriptor> descriptors;
  std::vector<Eigen::Vector2d> normalized;
  std::vector<double> depth;     // m, 0 = none
  std::vector<size_t> keypoint;  // index in the keyframe's own list
  std::vector<uint8_t> camera;   // of the rig; empty: all of camera 0
};

struct LoopLandmark {
  int64_t id = 0;
  Eigen::Vector3d position;  // where the map has it
  const Descriptor* descriptor = nullptr;
  int64_t created_keyframe = 0;
};

struct PlaceLoopConfig {
  double focal_px = 500.0;
  RigGeometry rig;           // with several cameras; the poses are those of camera 0
  int place_keyframes = 10;  // a place: landmarks created up to this many keyframes before or after
  int max_places = 3;        // tried per keyframe, most votes first
  int max_hamming = 60;
  double threshold_px = 3.0;
  int min_inliers = 15;       // in the current keyframe ...
  int min_views = 2;          // ... and in this many keyframes altogether
  double min_shift_m = 0.10;  // smaller corrections are not worth it
  // Error of the measured camera position per meter of distance to the landmarks. The old landmarks are
  // off themselves, so it is far larger than the matches suggest. A correction must exceed 1.5 times that.
  double noise_ratio = 0.0;
  // The place that explains most of all the old landmarks wins, and it has to explain more than this many
  // times what the poses explain as they are. 0: the one with most matches in the current keyframe, no check.
  double min_support_ratio = 1.0;
  std::function<bool(double predicted, double measured, int camera)> depth_agrees;  // unset: no depth check
};

struct PlaceLoop {
  bool candidate = false;  // the current keyframe alone fits an old place
  bool found = false;      // and the recent keyframes confirm it
  int64_t target_keyframe = -1;
  Pose cam_from_old;  // the current keyframe in the map of the old landmarks
  double shift_m = 0.0;
  double distance_m = 0.0;  // median distance of the matched landmarks
  int views = 0;  // keyframes that confirm it
  // Old landmarks explained in all the keyframes: by the loop, and by the poses as they are.
  int support = 0, support_in_place = 0;
  std::vector<std::pair<size_t, size_t>> matches;  // (landmark, entry of the current view)
};

// `recent`: the keyframes before the current one, oldest first, in the same map coordinates.
PlaceLoop findPlaceLoop(const LoopView& current, const std::deque<LoopView>& recent,
                        const std::vector<LoopLandmark>& old, const PlaceLoopConfig& config);

// Where a camera is among landmarks of another map (relocalization, joining maps), checked against the other
// places that look alike.
struct PlaceFit {
  Pose cam_from_old;  // the place that explains the most, refined
  int support = 0;    // old landmarks that it explains in all the keyframes
  int rival = 0;      // and the best place elsewhere
  bool moved = false;  // it is not the place that was asked about
};

// Where the wheels or the IMU say the camera is, and by how much they may be off.
struct ExpectedPose {
  Pose cam_from_old;
  double meters = 0.0, degrees = 0.0;
};

// One view among the old landmarks, from `start`: what they say and what was expected, each as much as it is worth.
// A few landmarks in one corner of the image fit poses many centimeters and degrees apart. `support`: the landmarks
// that agree with the result.
Pose localizeExpected(const LoopView& view, const std::vector<LoopLandmark>& old, const Pose& start,
                      const ExpectedPose& expected, const PlaceLoopConfig& config, int* support);

// `cam_from_old`: where the current keyframe seems to be. The poses of the views are in a map of their own.
PlaceFit checkPlace(const LoopView& current, const std::deque<LoopView>& recent, const std::vector<LoopLandmark>& old,
                    const Pose& cam_from_old, const PlaceLoopConfig& config);

}  // namespace anchora
