// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
// Sliding-window bundle adjustment with Schur-complement marginalization.
// See docs/design/07_sliding_window_ba.md.
#pragma once

#include "anchora/camera/rig_geometry.hpp"
#include "anchora/odometry/map.hpp"

#include <Eigen/Core>

#include <cstdint>
#include <deque>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ceres {
class CostFunction;
}

namespace anchora {

struct BaConfig {
  bool enable_ba = true;
  double huber_px = 2.0;
  int max_iterations = 10;
  double outlier_px = 4.0;
  bool enable_marginalization = true;
  // Ceres threads; the optimization runs beside the tracking thread, so it competes with it.
  int num_threads = 2;
  // One camera: the window's own solver instead of Ceres (window_solver.hpp). Same cost, several times faster.
  bool fast_solver = false;
  // RGB-D: depth residuals (z_pred - z_meas) / sigma(z_meas), sigma(z) = a + b z^2.
  bool use_depth = false;
  double depth_noise_a = 0.0015;
  double depth_noise_b = 0.0019;
};

// Gaussian prior on keyframe poses left by marginalization:
// cost = 1/2 || J d + r0 ||^2 with d = [log(R R0^T), t - t0] per keyframe; x0 holds [omega0, t0]
// (cam_from_world). d is not a difference of rotation vectors: those jump at half a turn.
struct MarginalizationPrior {
  std::vector<int64_t> keyframes;  // keyframe indices, 6 columns each in this order
  Eigen::VectorXd x0;
  Eigen::MatrixXd J;
  Eigen::VectorXd r0;
  bool empty() const { return keyframes.empty(); }
};

// Keyframes that have left the window but saw points of it: their observations count, their poses are held fixed
// (docs/design/22_fixed_keyframes.md).
struct OuterView {
  int64_t point = 0;
  int64_t keyframe = 0;
  float x = 0.0f, y = 0.0f, depth = 0.0f;  // normalized coordinates; sensor depth (m), 0 = none
};
struct OuterKeyframes {
  std::unordered_map<int64_t, Pose> poses;
  std::vector<OuterView> views;
  std::vector<OuterView> rejected;  // out: the optimized map contradicts them (outlier_px)
};

struct BaStats {
  int keyframes = 0;
  int variable_points = 0;
  int residuals = 0;
  int iterations = 0;
  double initial_cost = 0.0;
  double final_cost = 0.0;
  int removed_observations = 0;
  int landmark_residuals = 0;  // of `residuals`, from landmark observations
  int outer_residuals = 0;     // of `residuals`, from keyframes outside the window
  int outer_keyframes = 0;
  double ms = 0.0;
};

// 6-vector [angle-axis, translation] <-> Pose.
Eigen::Matrix<double, 6, 1> poseToVector(const Pose& pose);
Pose vectorToPose(const Eigen::Matrix<double, 6, 1>& v);

class WindowOptimizer {
 public:
  WindowOptimizer(const BaConfig& config, double focal_px);

  // Jointly refines the window's keyframe poses and points. Keyframes in `fixed` stay
  // constant (gauge before the first marginalization). Observations whose error after
  // the optimization exceeds outlier_px are removed from their keyframe.
  // `anchors`: ORB landmarks observed in the keyframes' landmark_observations; each is a
  // variable with its prior (or fixed), not written back.
  // `outer`: older keyframes that hold the points they saw.
  BaStats optimize(std::deque<Keyframe>& keyframes, std::unordered_map<int64_t, MapPoint>& map,
                   const std::unordered_set<int64_t>& fixed,
                   const std::unordered_map<int64_t, LandmarkAnchor>* anchors = nullptr,
                   OuterKeyframes* outer = nullptr);

  // Folds the oldest keyframe (and the points it hosts) into the prior. Call before
  // removing keyframes.front(). The used observations of the hosted points are retired
  // (MapPoint::marginalized_until); newer observations keep the points variable.
  void marginalizeOldest(const std::deque<Keyframe>& keyframes, std::unordered_map<int64_t, MapPoint>& map,
                         const std::unordered_set<int64_t>& fixed);

  void reset() { prior_ = MarginalizationPrior{}; }
  // The world has moved as a whole, X_new = R X_old + t, and the keyframes with it: so does the prior.
  void moveWorld(const Eigen::Matrix3d& R, const Eigen::Vector3d& t);
  void setConfig(const BaConfig& config) { config_ = config; }
  // Several cameras: a point belongs to the camera in its track id, the poses are the reference's.
  void setRig(const RigGeometry& rig) { rig_ = rig; }
  const MarginalizationPrior& prior() const { return prior_; }  // its poses are relative to origin()
  const Eigen::Vector3d& origin() const { return origin_; }

 private:
  struct Window;
  void solveWithCeres(Window* window, BaStats* stats) const;
  void solveFast(Window* window, BaStats* stats) const;
  // The window is solved in a world shifted to a place near it. A pose is R and t = -R c, so far from the
  // origin a small rotation comes with a large t: what the prior neglects as second order then moves the
  // whole window, by decimeters at 40 m.
  void moveOriginTo(const Eigen::Vector3d& near);
  Pose toLocal(const Pose& pose) const { return {pose.R, pose.t + pose.R * origin_}; }
  Pose toWorld(const Pose& pose) const { return {pose.R, pose.t - pose.R * origin_}; }
  void movePrior(const Eigen::Matrix3d& R, const Eigen::Vector3d& t);
  double depthSigma(double z, int camera) const;
  ceres::CostFunction* reprojectionCost(int camera, const Eigen::Vector2d& observed) const;
  ceres::CostFunction* depthCost(int camera, double measured) const;

  BaConfig config_;
  double focal_px_;
  RigGeometry rig_;
  MarginalizationPrior prior_;
  Eigen::Vector3d origin_ = Eigen::Vector3d::Zero();
};

}  // namespace anchora
