// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
// Residuals shared by the window optimization, the pose graph and the global bundle adjustment.
#pragma once

#include "anchora/geometry/two_view.hpp"

#include <Eigen/Core>
#include <ceres/ceres.h>
#include <ceres/rotation.h>

namespace anchora {

// An observation closer than this (or behind the camera) cannot be right, and the reprojection
// residual is undefined behind the camera: one at the start would make the whole solve fail.
constexpr double kMinDepthM = 0.1;

// Pixel reprojection error of a world point in a keyframe; pose = [angle-axis, t].
struct ReprojectionError {
  ReprojectionError(const Eigen::Vector2d& observed, double focal) : observed_(observed), focal_(focal) {}

  template <typename T>
  bool operator()(const T* pose, const T* point, T* residual) const {
    T p[3];
    ceres::AngleAxisRotatePoint(pose, point, p);
    p[0] += pose[3];
    p[1] += pose[4];
    p[2] += pose[5];
    if (p[2] < T(1e-6)) return false;
    residual[0] = T(focal_) * (p[0] / p[2] - T(observed_.x()));
    residual[1] = T(focal_) * (p[1] / p[2] - T(observed_.y()));
    return true;
  }

  static ceres::CostFunction* create(const Eigen::Vector2d& observed, double focal) {
    return new ceres::AutoDiffCostFunction<ReprojectionError, 2, 6, 3>(new ReprojectionError(observed, focal));
  }

  Eigen::Vector2d observed_;
  double focal_;
};

// Depth of a world point in a keyframe against the sensor measurement, in standard
// deviations of the measurement (the reprojection residual is in pixels, i.e. in
// standard deviations of a 1 px feature error, so the two add up consistently).
struct DepthError {
  DepthError(double measured, double sigma) : measured_(measured), sigma_(sigma) {}

  template <typename T>
  bool operator()(const T* pose, const T* point, T* residual) const {
    T p[3];
    ceres::AngleAxisRotatePoint(pose, point, p);
    residual[0] = (p[2] + pose[5] - T(measured_)) / T(sigma_);
    return true;
  }

  static ceres::CostFunction* create(double measured, double sigma) {
    return new ceres::AutoDiffCostFunction<DepthError, 1, 6, 3>(new DepthError(measured, sigma));
  }

  double measured_;
  double sigma_;
};

// The same two for a point seen by another camera of a rig: `pose` is that of the reference camera.
struct RigReprojectionError {
  RigReprojectionError(const Eigen::Vector2d& observed, double focal, const Pose& cam_from_ref)
      : observed_(observed), focal_(focal), cam_from_ref_(cam_from_ref) {}

  template <typename T>
  bool operator()(const T* pose, const T* point, T* residual) const {
    Eigen::Matrix<T, 3, 1> in_ref;
    ceres::AngleAxisRotatePoint(pose, point, in_ref.data());
    in_ref += Eigen::Map<const Eigen::Matrix<T, 3, 1>>(pose + 3);
    const Eigen::Matrix<T, 3, 1> p = cam_from_ref_.R.cast<T>() * in_ref + cam_from_ref_.t.cast<T>();
    if (p[2] < T(1e-6)) return false;
    residual[0] = T(focal_) * (p[0] / p[2] - T(observed_.x()));
    residual[1] = T(focal_) * (p[1] / p[2] - T(observed_.y()));
    return true;
  }

  static ceres::CostFunction* create(const Eigen::Vector2d& observed, double focal, const Pose& cam_from_ref) {
    return new ceres::AutoDiffCostFunction<RigReprojectionError, 2, 6, 3>(
        new RigReprojectionError(observed, focal, cam_from_ref));
  }

  Eigen::Vector2d observed_;
  double focal_;
  Pose cam_from_ref_;
};

struct RigDepthError {
  RigDepthError(double measured, double sigma, const Pose& cam_from_ref)
      : measured_(measured), sigma_(sigma), axis_(cam_from_ref.R.row(2).transpose()), offset_(cam_from_ref.t.z()) {}

  template <typename T>
  bool operator()(const T* pose, const T* point, T* residual) const {
    Eigen::Matrix<T, 3, 1> in_ref;
    ceres::AngleAxisRotatePoint(pose, point, in_ref.data());
    in_ref += Eigen::Map<const Eigen::Matrix<T, 3, 1>>(pose + 3);
    residual[0] = (axis_.cast<T>().dot(in_ref) + T(offset_ - measured_)) / T(sigma_);
    return true;
  }

  static ceres::CostFunction* create(double measured, double sigma, const Pose& cam_from_ref) {
    return new ceres::AutoDiffCostFunction<RigDepthError, 1, 6, 3>(new RigDepthError(measured, sigma, cam_from_ref));
  }

  double measured_;
  double sigma_;
  Eigen::Vector3d axis_;
  double offset_;
};

// 6-DoF relative SE(3) residual between cam_from_world poses of `from` (i) and `to` (j):
//   R_ji_pred = R_j * R_i^T
//   t_ji_pred = t_j - R_ji_pred * t_i
//   r_rot     = rot_weight   * log_SO3(R_meas^T * R_ji_pred)
//   r_trans   = trans_weight * (t_ji_pred - t_meas)
struct RelativePoseResidual {
  RelativePoseResidual(const Pose& to_from_from, double rot_weight, double trans_weight)
      : R_meas_T_(to_from_from.R.transpose()),
        t_meas_(to_from_from.t),
        rot_weight_(rot_weight),
        trans_weight_(trans_weight) {}

  template <typename T>
  bool operator()(const T* const pose_i, const T* const pose_j, T* residual) const {
    T R_i_arr[9], R_j_arr[9];
    ceres::AngleAxisToRotationMatrix(pose_i, R_i_arr);
    ceres::AngleAxisToRotationMatrix(pose_j, R_j_arr);
    // Ceres uses column-major storage, matching Eigen::Matrix<T, 3, 3>.
    const Eigen::Map<const Eigen::Matrix<T, 3, 3>> R_i(R_i_arr);
    const Eigen::Map<const Eigen::Matrix<T, 3, 3>> R_j(R_j_arr);
    const Eigen::Map<const Eigen::Matrix<T, 3, 1>> t_i(pose_i + 3);
    const Eigen::Map<const Eigen::Matrix<T, 3, 1>> t_j(pose_j + 3);

    const Eigen::Matrix<T, 3, 3> R_ji = R_j * R_i.transpose();
    const Eigen::Matrix<T, 3, 1> t_ji = t_j - R_ji * t_i;

    const Eigen::Matrix<T, 3, 3> R_err = R_meas_T_.cast<T>() * R_ji;
    T aa_err[3];
    ceres::RotationMatrixToAngleAxis(R_err.data(), aa_err);

    const T rw = T(rot_weight_);
    const T tw = T(trans_weight_);
    residual[0] = rw * aa_err[0];
    residual[1] = rw * aa_err[1];
    residual[2] = rw * aa_err[2];
    residual[3] = tw * (t_ji[0] - T(t_meas_[0]));
    residual[4] = tw * (t_ji[1] - T(t_meas_[1]));
    residual[5] = tw * (t_ji[2] - T(t_meas_[2]));
    return true;
  }

  static ceres::CostFunction* create(const Pose& to_from_from, double rot_weight, double trans_weight) {
    return new ceres::AutoDiffCostFunction<RelativePoseResidual, 6, 6, 6>(
        new RelativePoseResidual(to_from_from, rot_weight, trans_weight));
  }

  Eigen::Matrix3d R_meas_T_;
  Eigen::Vector3d t_meas_;
  double rot_weight_;
  double trans_weight_;
};

}  // namespace anchora
