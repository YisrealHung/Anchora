// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/optimization/pose_graph.hpp"

#include "anchora/optimization/window_optimizer.hpp"
#include "ba_residuals.hpp"

#include <ceres/ceres.h>
#include <ceres/rotation.h>

#include <algorithm>
#include <chrono>
#include <limits>
#include <map>

namespace anchora {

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
    auto* cost = RelativePoseResidual::create(edge.to_from_from, edge.rot_weight, edge.trans_weight);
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
