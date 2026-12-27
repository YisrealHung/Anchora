// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/odometry/wheel_odometry.hpp"

#include <Eigen/Geometry>

#include <algorithm>

namespace anchora {

void WheelOdometry::add(int64_t timestamp_ns, const Pose& cam_from_odom) {
  if (!samples_.empty() && timestamp_ns <= samples_.back().timestamp_ns) return;
  samples_.push_back({timestamp_ns, cam_from_odom});
  while (samples_.back().timestamp_ns - samples_.front().timestamp_ns > kKeepNs) samples_.pop_front();
}

bool WheelOdometry::at(int64_t timestamp_ns, Pose* cam_from_odom) const {
  if (samples_.size() < 2 || timestamp_ns < samples_.front().timestamp_ns ||
      timestamp_ns > samples_.back().timestamp_ns + kMaxAheadNs) {
    return false;
  }
  auto after = std::lower_bound(samples_.begin(), samples_.end(), timestamp_ns,
                                [](const Sample& s, int64_t t) { return s.timestamp_ns < t; });
  if (after == samples_.end()) --after;  // a little later than the last: the same motion goes on
  if (after == samples_.begin()) ++after;
  const Sample &a = *std::prev(after), &b = *after;
  if (b.timestamp_ns - a.timestamp_ns > kMaxGapNs) return false;
  const double s = static_cast<double>(timestamp_ns - a.timestamp_ns) / static_cast<double>(b.timestamp_ns - a.timestamp_ns);
  const Eigen::AngleAxisd turn(b.cam_from_odom.R * a.cam_from_odom.R.transpose());
  const Eigen::Vector3d center = (1.0 - s) * a.cam_from_odom.centerInA() + s * b.cam_from_odom.centerInA();
  cam_from_odom->R = Eigen::AngleAxisd(s * turn.angle(), turn.axis()).toRotationMatrix() * a.cam_from_odom.R;
  cam_from_odom->t = -cam_from_odom->R * center;
  return true;
}

bool WheelOdometry::motion(int64_t from_ns, int64_t to_ns, Pose* to_from_from) const {
  Pose from, to;
  if (to_ns < from_ns || !at(from_ns, &from) || !at(to_ns, &to)) return false;
  for (size_t i = 1; i < samples_.size(); ++i) {
    if (samples_[i].timestamp_ns <= from_ns || samples_[i - 1].timestamp_ns >= to_ns) continue;
    if (samples_[i].timestamp_ns - samples_[i - 1].timestamp_ns > kMaxGapNs) return false;
  }
  to_from_from->R = to.R * from.R.transpose();
  to_from_from->t = to.t - to_from_from->R * from.t;
  return true;
}

}  // namespace anchora
