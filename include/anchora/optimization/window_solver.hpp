// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "anchora/optimization/window_optimizer.hpp"

#include <Eigen/Core>

#include <utility>
#include <vector>

namespace anchora {

// Levenberg-Marquardt for the sliding window of one camera or a rig, on the same cost as the Ceres problem of WindowOptimizer:
// reprojection and depth errors with a Huber loss each, point priors, and the marginalization prior. Analytic
// derivatives; every point is eliminated by its own 3x3 block and the poses that are left are solved densely, which
// takes a fraction of Ceres' time for ten poses and a few thousand points (docs/design/22_fixed_keyframes.md).
class WindowSolver {
 public:
  using Vector6d = Eigen::Matrix<double, 6, 1>;
  struct View {
    int pose = 0;            // from addPose
    double x = 0.0, y = 0.0;  // normalized coordinates
    double depth = 0.0;
    double inv_sigma = 0.0;  // of the depth; 0: no depth
    int camera = 0;          // of the rig
  };
  struct Point {
    Eigen::Vector3d* position = nullptr;  // start value and result
    bool constant = false;
    bool has_prior = false;
    Eigen::Vector3d prior_position = Eigen::Vector3d::Zero();
    Eigen::Matrix3d prior_information = Eigen::Matrix3d::Zero();
    std::vector<View> views;
  };
  struct Summary {
    int iterations = 0;
    double initial_cost = 0.0, final_cost = 0.0;
  };

  // `rig` may be empty: one camera. It must outlive solve().
  WindowSolver(double focal_px, double huber_px, const RigGeometry* rig = nullptr)
      : focal_(focal_px), huber_(huber_px), rig_(rig) {}

  // Angle-axis and translation (poseToVector), start value and result. Returns its index for View::pose.
  int addPose(Vector6d* pose, bool constant);
  void addPoint(Point point) { points_.push_back(std::move(point)); }
  // `poses`: the index of each of the prior's keyframes, in its order. The prior must outlive solve().
  void setPrior(const MarginalizationPrior* prior, std::vector<int> poses);
  Summary solve(int max_iterations);

 private:
  struct State {
    Eigen::Matrix3d R;
    Eigen::Vector3d t;
  };
  double weight(double squared_error) const;
  double loss(double squared_error) const;
  double cost(const std::vector<State>& poses, const std::vector<Eigen::Vector3d>& positions) const;
  Eigen::VectorXd priorResidual(const std::vector<State>& poses, Eigen::MatrixXd* jacobian) const;

  double focal_, huber_;
  const RigGeometry* rig_;
  std::vector<Vector6d*> poses_;
  std::vector<int> column_;  // of each pose among the variable ones; -1: constant
  int variable_poses_ = 0;
  std::vector<Point> points_;
  const MarginalizationPrior* prior_ = nullptr;
  std::vector<int> prior_poses_;
};

}  // namespace anchora
