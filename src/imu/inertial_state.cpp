// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/imu/inertial_state.hpp"

#include "anchora/geometry/rotation.hpp"

#include <Eigen/Cholesky>
#include <Eigen/LU>

#include <cmath>
#include <stdexcept>

namespace anchora {

namespace {

constexpr double kGravity = 9.81;
// Biases beyond four sigma are not biases: a wrong T_cam_imu or time offset hides in them.
constexpr double kMaxBiasSigmas = 4.0;
// What is known without the images.
constexpr double kGyroBiasSigma = 0.03, kAccBiasSigma = 0.2;            // rad/s, m/s^2, at the start
constexpr double kGyroBiasStep = 0.003, kAccBiasStep = 0.02;            // against the last fit
constexpr double kGravityStep = 0.05;                                   // m/s^2, against the last fit
constexpr double kPoseSigmaDeg = 0.15, kPoseSigmaM = 0.005;             // of a camera pose
constexpr double kMinSpanS = 0.8, kMaxVelocitySigma = 0.15, kMaxFitError = 3.0;

}  // namespace

InertialState::InertialState(const ImuCalibration& calibration) {
  if (!calibration.noise || !calibration.T_cam_imu) throw std::invalid_argument("the IMU needs its noise and T_cam_imu");
  noise_ = *calibration.noise;
  cam_from_imu_ = {calibration.T_cam_imu->topLeftCorner<3, 3>(), calibration.T_cam_imu->topRightCorner<3, 1>()};
  offset_ns_ = static_cast<int64_t>(std::llround(calibration.time_offset_s * 1e9));
}

void InertialState::add(const ImuSample& sample) {
  ImuSample s = sample;
  s.timestamp_ns -= offset_ns_;
  buffer_.add(s);
}

bool InertialState::fit(const std::vector<TimedPose>& poses) {
  if (poses.size() < 4) return false;
  const double span = static_cast<double>(poses.back().timestamp_ns - poses.front().timestamp_ns) * 1e-9;
  if (span < kMinSpanS) return false;
  buffer_.dropBefore(poses.front().timestamp_ns);

  const int n = static_cast<int>(poses.size());
  std::vector<Eigen::Matrix3d> R(poses.size());  // world from IMU
  std::vector<Eigen::Vector3d> p(poses.size());
  for (size_t i = 0; i < poses.size(); ++i) {
    const Pose& c = poses[i].cam_from_world;
    R[i] = c.R.transpose() * cam_from_imu_.R;
    p[i] = c.R.transpose() * (cam_from_imu_.t - c.t);
  }

  ImuBias bias = bias_;
  Eigen::Vector3d gravity;
  const bool known = has_gravity_;
  const Eigen::Vector3d gravity_before = poses.back().cam_from_world.R.transpose() * gravity_cam_;
  if (known) {
    gravity = gravity_before;
  } else {
    // At rest the specific force is -g; over a while its mean is.
    Preintegration all;
    if (!buffer_.integrate(poses.front().timestamp_ns, poses.back().timestamp_ns, bias, noise_, &all)) return false;
    gravity = -(R[0] * all.dv);
    if (gravity.norm() < 1e-3) return false;
    gravity *= kGravity / gravity.norm();
  }

  // Unknowns: gyro bias, accelerometer bias, gravity (changes), then the velocity at every pose.
  const int size = 9 + 3 * n;
  Eigen::VectorXd velocities = Eigen::VectorXd::Zero(3 * n);
  const double bg_sigma = has_bias_ ? kGyroBiasStep : kGyroBiasSigma, ba_sigma = has_bias_ ? kAccBiasStep : kAccBiasSigma;
  const ImuBias bias_before = bias_;
  Eigen::MatrixXd H;
  double error = 0.0;
  for (int iteration = 0; iteration < 4; ++iteration) {
    H = Eigen::MatrixXd::Zero(size, size);
    Eigen::VectorXd b = Eigen::VectorXd::Zero(size);
    error = 0.0;
    for (int i = 0; i + 1 < n; ++i) {
      const auto a = static_cast<size_t>(i);
      Preintegration m;
      if (!buffer_.integrate(poses[a].timestamp_ns, poses[a + 1].timestamp_ns, bias, noise_, &m)) return false;
      const Eigen::Matrix3d Rt = R[a].transpose();
      const Eigen::Vector3d vi = velocities.segment<3>(3 * i), vj = velocities.segment<3>(3 * i + 3);
      Eigen::Matrix<double, 9, 1> r;
      r.segment<3>(0) = logSO3(m.dR.transpose() * Rt * R[a + 1]);
      r.segment<3>(3) = Rt * (vj - vi - gravity * m.dt) - m.dv;
      r.segment<3>(6) = Rt * (p[a + 1] - p[a] - vi * m.dt - 0.5 * gravity * m.dt * m.dt) - m.dp;
      // Columns: bg, ba, g, v_i, v_j.
      Eigen::Matrix<double, 9, 15> J = Eigen::Matrix<double, 9, 15>::Zero();
      J.block<3, 3>(0, 0) = -m.dR_dbg;  // small residuals: the inverse right Jacobian is about 1
      J.block<3, 3>(3, 0) = -m.dv_dbg;
      J.block<3, 3>(3, 3) = -m.dv_dba;
      J.block<3, 3>(3, 6) = -Rt * m.dt;
      J.block<3, 3>(3, 9) = -Rt;
      J.block<3, 3>(3, 12) = Rt;
      J.block<3, 3>(6, 0) = -m.dp_dbg;
      J.block<3, 3>(6, 3) = -m.dp_dba;
      J.block<3, 3>(6, 6) = -0.5 * Rt * m.dt * m.dt;
      J.block<3, 3>(6, 9) = -Rt * m.dt;
      Eigen::Matrix<double, 9, 9> covariance = m.covariance;
      const double rot = kPoseSigmaDeg * M_PI / 180.0;
      covariance.diagonal().segment<3>(0).array() += 2.0 * rot * rot;
      // A tilted start turns the change of velocity and position along with it.
      const Eigen::Vector3d turned_v = m.dv, turned_p = m.dp;
      covariance.block<3, 3>(3, 3) += rot * rot * crossMatrix(turned_v) * crossMatrix(turned_v).transpose();
      covariance.block<3, 3>(6, 6) += rot * rot * crossMatrix(turned_p) * crossMatrix(turned_p).transpose();
      covariance.diagonal().segment<3>(3).array() += 1e-6;
      covariance.diagonal().segment<3>(6).array() += 2.0 * kPoseSigmaM * kPoseSigmaM;
      const Eigen::Matrix<double, 9, 9> information = covariance.inverse();
      const Eigen::Matrix<double, 15, 15> JtJ = J.transpose() * information * J;
      const Eigen::Matrix<double, 15, 1> Jtr = J.transpose() * information * r;
      const int at[2] = {0, 9 + 3 * i}, from[2] = {0, 9}, length[2] = {9, 6};
      for (int k = 0; k < 2; ++k) {
        b.segment(at[k], length[k]) += Jtr.segment(from[k], length[k]);
        for (int l = 0; l < 2; ++l) {
          H.block(at[k], at[l], length[k], length[l]) += JtJ.block(from[k], from[l], length[k], length[l]);
        }
      }
      error += r.dot(information * r);
    }
    const auto prior = [&](int at, const Eigen::Vector3d& residual, double sigma) {
      const double w = 1.0 / (sigma * sigma);
      H.diagonal().segment<3>(at).array() += w;
      b.segment<3>(at) += w * residual;
    };
    prior(0, bias.gyro - bias_before.gyro, bg_sigma);
    prior(3, bias.acc - bias_before.acc, ba_sigma);
    if (known) prior(6, gravity - gravity_before, kGravityStep);
    // Its length is known.
    const Eigen::Vector3d up = gravity.normalized();
    H.block<3, 3>(6, 6) += 1e4 * up * up.transpose();
    b.segment<3>(6) += 1e4 * (gravity.norm() - kGravity) * up;

    const Eigen::VectorXd step = H.ldlt().solve(-b);
    if (!step.allFinite()) return false;
    bias.gyro += step.segment<3>(0);
    bias.acc += step.segment<3>(3);
    gravity += step.segment<3>(6);
    velocities += step.tail(3 * n);
    if (step.norm() < 1e-7) break;
  }
  fit_error_ = std::sqrt(error / (9.0 * (n - 1)));
  const Eigen::MatrixXd covariance = H.ldlt().solve(Eigen::MatrixXd::Identity(size, size));
  velocity_sigma_ = std::sqrt(covariance.diagonal().tail<3>().maxCoeff());
  if (!(bias.gyro.norm() <= kMaxBiasSigmas * kGyroBiasSigma) || !(bias.acc.norm() <= kMaxBiasSigmas * kAccBiasSigma)) {
    return false;
  }
  if (!(fit_error_ <= kMaxFitError) || !(velocity_sigma_ <= kMaxVelocitySigma)) return false;

  bias_ = bias;
  has_bias_ = true;
  gravity_ = gravity;
  gravity_cam_ = poses.back().cam_from_world.R * gravity;
  has_gravity_ = true;
  velocity_ = velocities.tail<3>();
  fit_end_ns_ = poses.back().timestamp_ns;
  valid_ = true;
  return true;
}

bool InertialState::predict(const TimedPose& from, int64_t to_ns, Pose* cam_from_world) const {
  if (!valid_ || from.timestamp_ns < fit_end_ns_ || to_ns < from.timestamp_ns) return false;
  Preintegration before, m;
  if (!buffer_.integrate(fit_end_ns_, from.timestamp_ns, bias_, noise_, &before) ||
      !buffer_.integrate(from.timestamp_ns, to_ns, bias_, noise_, &m)) {
    return false;
  }
  const Pose& c = from.cam_from_world;
  const Eigen::Matrix3d R = c.R.transpose() * cam_from_imu_.R;
  const Eigen::Vector3d p = c.R.transpose() * (cam_from_imu_.t - c.t);
  // The rotation at the end of the fit, seen from here.
  const Eigen::Vector3d v = velocity_ + gravity_ * before.dt + R * before.dR.transpose() * before.dv;
  const Eigen::Matrix3d R_to = R * m.dR;
  const Eigen::Vector3d p_to = p + v * m.dt + 0.5 * gravity_ * m.dt * m.dt + R * m.dp;
  const Eigen::Matrix3d cam_R = cam_from_imu_.R * R_to.transpose();
  *cam_from_world = {cam_R, cam_from_imu_.t - cam_R * p_to};
  return true;
}

bool InertialState::angularVelocity(int64_t from_ns, int64_t to_ns, Eigen::Vector3d* rate) const {
  Preintegration m;
  if (to_ns <= from_ns || !buffer_.integrate(from_ns, to_ns, bias_, noise_, &m)) return false;
  *rate = cam_from_imu_.R * logSO3(m.dR) / m.dt;
  return true;
}

}  // namespace anchora
