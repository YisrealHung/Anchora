// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/optimization/pose_graph.hpp"

#include "anchora/optimization/window_optimizer.hpp"

#include <ceres/ceres.h>
#include <ceres/rotation.h>

#include <algorithm>
#include <chrono>
#include <limits>
#include <map>

namespace anchora {

namespace {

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

  Eigen::Matrix3d R_meas_T_;
  Eigen::Vector3d t_meas_;
  double rot_weight_;
  double trans_weight_;
};

}  // namespace

PoseGraphStats optimizePoseGraph(std::unordered_map<int64_t, Pose>& poses,
                                 const std::vector<PoseGraphEdge>& edges,
                                 const std::unordered_set<int64_t>& fixed,
                                 const PoseGraphConfig& config) {
  const auto start = std::chrono::steady_clock::now();
  PoseGraphStats stats;
  if (poses.size() < 2 || edges.empty()) return stats;

  // Use ordered map so parameter block ordering is deterministic.
  std::map<int64_t, Eigen::Matrix<double, 6, 1>> vars;
  for (const auto& [id, pose] : poses) vars[id] = poseToVector(pose);

  ceres::Problem problem;
  for (auto& [id, vec] : vars) problem.AddParameterBlock(vec.data(), 6);

  int added_edges = 0;
  int added_loops = 0;
  for (const auto& edge : edges) {
    auto it_from = vars.find(edge.from);
    auto it_to = vars.find(edge.to);
    if (it_from == vars.end() || it_to == vars.end() || edge.from == edge.to) continue;
    auto* cost = new ceres::AutoDiffCostFunction<RelativePoseResidual, 6, 6, 6>(
        new RelativePoseResidual(edge.to_from_from, edge.rot_weight, edge.trans_weight));
    ceres::LossFunction* loss = nullptr;
    if (edge.is_loop && config.loop_huber > 0.0) {
      loss = new ceres::HuberLoss(config.loop_huber);
    }
    problem.AddResidualBlock(cost, loss, it_from->second.data(), it_to->second.data());
    ++added_edges;
    if (edge.is_loop) ++added_loops;
  }
  if (added_edges == 0) return stats;

  bool any_fixed = false;
  for (int64_t id : fixed) {
    auto it = vars.find(id);
    if (it != vars.end()) {
      problem.SetParameterBlockConstant(it->second.data());
      any_fixed = true;
    }
  }
  if (!any_fixed) {
    problem.SetParameterBlockConstant(vars.begin()->second.data());
  }

  ceres::Solver::Options options;
  options.max_num_iterations = config.max_iterations;
  options.num_threads = std::max(config.num_threads, 1);
  options.minimizer_progress_to_stdout = false;
  options.dense_linear_algebra_library_type = ceres::EIGEN;
  if (vars.size() <= 120) {
    options.linear_solver_type = ceres::DENSE_NORMAL_CHOLESKY;
  } else {
    options.linear_solver_type = ceres::CGNR;
    options.preconditioner_type = ceres::JACOBI;
    options.max_linear_solver_iterations = 80;
  }

  ceres::Solver::Summary summary;
  ceres::Solve(options, &problem, &summary);

  for (const auto& [id, vec] : vars) poses[id] = vectorToPose(vec);

  stats.nodes = static_cast<int>(vars.size());
  stats.edges = added_edges;
  stats.loop_edges = added_loops;
  stats.iterations = static_cast<int>(summary.iterations.size()) - 1;
  stats.initial_cost = summary.initial_cost;
  stats.final_cost = summary.final_cost;
  stats.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  return stats;
}

}  // namespace anchora
