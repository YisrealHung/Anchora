// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/imu/preintegration.hpp"

#include "anchora/geometry/rotation.hpp"

#include <algorithm>
#include <cmath>
#include <iterator>

namespace anchora {

Eigen::Matrix3d crossMatrix(const Eigen::Vector3d& v) {
  Eigen::Matrix3d m;
  m << 0.0, -v.z(), v.y(), v.z(), 0.0, -v.x(), -v.y(), v.x(), 0.0;
  return m;
}

namespace {

Eigen::Matrix3d rightJacobian(const Eigen::Vector3d& w) {
  const double a = w.norm();
  const Eigen::Matrix3d W = crossMatrix(w);
  if (a < 1e-6) return Eigen::Matrix3d::Identity() - 0.5 * W;
  return Eigen::Matrix3d::Identity() - (1.0 - std::cos(a)) / (a * a) * W + (a - std::sin(a)) / (a * a * a) * W * W;
}

ImuSample between(const ImuSample& a, const ImuSample& b, int64_t t) {
  const double u = static_cast<double>(t - a.timestamp_ns) / static_cast<double>(b.timestamp_ns - a.timestamp_ns);
  return {t, a.gyro + u * (b.gyro - a.gyro), a.acc + u * (b.acc - a.acc)};
}

}  // namespace

void Preintegration::step(const Eigen::Vector3d& gyro, const Eigen::Vector3d& acc, double seconds,
                          const ImuNoise& noise) {
  const double h = seconds;
  const Eigen::Vector3d turn = gyro * h;
  const Eigen::Matrix3d R_mid = dR * expSO3(0.5 * turn);
  const Eigen::Matrix3d R_step = expSO3(turn);
  const Eigen::Matrix3d Jr = rightJacobian(turn);
  const Eigen::Matrix3d R_acc = R_mid * crossMatrix(acc);

  Eigen::Matrix<double, 9, 9> A = Eigen::Matrix<double, 9, 9>::Identity();
  A.block<3, 3>(0, 0) = R_step.transpose();
  A.block<3, 3>(3, 0) = -R_acc * h;
  A.block<3, 3>(6, 0) = -0.5 * R_acc * h * h;
  A.block<3, 3>(6, 3) = Eigen::Matrix3d::Identity() * h;
  Eigen::Matrix<double, 9, 6> B = Eigen::Matrix<double, 9, 6>::Zero();
  B.block<3, 3>(0, 0) = Jr * h;
  B.block<3, 3>(3, 3) = R_mid * h;
  B.block<3, 3>(6, 3) = 0.5 * R_mid * h * h;
  Eigen::Matrix<double, 6, 1> variance;  // of the mean over the step
  variance << Eigen::Vector3d::Constant(noise.gyro_noise * noise.gyro_noise / h),
      Eigen::Vector3d::Constant(noise.acc_noise * noise.acc_noise / h);
  covariance = A * covariance * A.transpose() + B * variance.asDiagonal() * B.transpose();

  dp_dba += dv_dba * h - 0.5 * R_mid * h * h;
  dp_dbg += dv_dbg * h - 0.5 * R_acc * dR_dbg * h * h;
  dv_dba -= R_mid * h;
  dv_dbg -= R_acc * dR_dbg * h;
  dR_dbg = R_step.transpose() * dR_dbg - Jr * h;

  dp += dv * h + 0.5 * R_mid * acc * h * h;
  dv += R_mid * acc * h;
  dR = dR * R_step;
  dt += h;
}

void ImuBuffer::add(const ImuSample& sample) {
  if (!sample.gyro.allFinite() || !sample.acc.allFinite()) return;
  if (!samples_.empty() && sample.timestamp_ns <= samples_.back().timestamp_ns) return;
  samples_.push_back(sample);
}

void ImuBuffer::dropBefore(int64_t timestamp_ns) {
  // The last one before it stays: the start of an interval lies between two samples.
  while (samples_.size() > 1 && samples_[1].timestamp_ns <= timestamp_ns) samples_.pop_front();
}

bool ImuBuffer::integrate(int64_t from_ns, int64_t to_ns, const ImuBias& bias, const ImuNoise& noise,
                          Preintegration* out) const {
  *out = Preintegration{};
  if (samples_.empty() || to_ns < from_ns || samples_.front().timestamp_ns > from_ns ||
      samples_.back().timestamp_ns < to_ns) {
    return false;
  }
  auto b = std::upper_bound(samples_.begin(), samples_.end(), from_ns,
                            [](int64_t t, const ImuSample& s) { return t < s.timestamp_ns; });
  ImuSample last;
  if (b == samples_.end()) return to_ns == from_ns;
  last = between(*std::prev(b), *b, from_ns);
  if (b->timestamp_ns - std::prev(b)->timestamp_ns > kMaxGapNs) return false;
  while (last.timestamp_ns < to_ns) {
    if (b != samples_.begin() && b->timestamp_ns - std::prev(b)->timestamp_ns > kMaxGapNs) return false;
    const ImuSample next = b->timestamp_ns <= to_ns ? *b : between(*std::prev(b), *b, to_ns);
    const double h = static_cast<double>(next.timestamp_ns - last.timestamp_ns) * 1e-9;
    if (h > 0.0) out->step(0.5 * (last.gyro + next.gyro) - bias.gyro, 0.5 * (last.acc + next.acc) - bias.acc, h, noise);
    last = next;
    ++b;
  }
  return true;
}

}  // namespace anchora
