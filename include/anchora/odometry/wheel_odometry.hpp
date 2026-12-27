// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
// The motion that the wheels measured, for the time when the images give none. See docs/design/20_wheel_odometry.md.
#pragma once

#include "anchora/geometry/two_view.hpp"

#include <cstdint>
#include <deque>

namespace anchora {

class WheelOdometry {
 public:
  // Pose of the reference camera in the frame of the wheels' own odometry. One that is not later than the last
  // is ignored.
  void add(int64_t timestamp_ns, const Pose& cam_from_odom);
  // The motion of the camera between two times, interpolated. False if the samples do not reach that far (up to
  // kMaxAheadNs after the last one the motion is taken to go on) or have a gap of more than kMaxGapNs.
  bool motion(int64_t from_ns, int64_t to_ns, Pose* to_from_from) const;

  // The pose at a time, interpolated, or a little after the last sample.
  bool at(int64_t timestamp_ns, Pose* cam_from_odom) const;

  static constexpr int64_t kMaxGapNs = 200'000'000;
  static constexpr int64_t kMaxAheadNs = 200'000'000;  // messages may be held up on their way
  static constexpr int64_t kKeepNs = 60'000'000'000;

 private:
  struct Sample {
    int64_t timestamp_ns = 0;
    Pose cam_from_odom;
  };
  std::deque<Sample> samples_;
};

}  // namespace anchora
