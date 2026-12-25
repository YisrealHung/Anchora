// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/optimization/pose_graph.hpp"

#include "anchora/optimization/window_optimizer.hpp"
#include "ba_residuals.hpp"

#include <ceres/ceres.h>
#include <ceres/rotation.h>
#include <Eigen/SparseCholesky>

#include <algorithm>
#include <chrono>
#include <limits>
#include <map>

namespace anchora {

namespace {

// Levenberg-Marquardt with a sparse Cholesky factorization. The graph is a long chain with a few
// loops, which factorizes with almost no fill-in: an exact step costs less than the evaluation. Our
// Ceres has no sparse solver, and its iterative one does not converge on a chain of hundreds of nodes.
void solveSparse(ceres::Problem& problem, const std::vector<double*>& blocks, const PoseGraphConfig& config,
                 PoseGraphStats* stats) {
  using Sparse = Eigen::SparseMatrix<double>;
  ceres::Problem::EvaluateOptions options;
  options.parameter_blocks = blocks;
  options.num_threads = std::max(config.num_threads, 1);
  const Eigen::Index n = static_cast<Eigen::Index>(blocks.size()) * 6;

  double cost = 0.0;
  std::vector<double> gradient;
  ceres::CRSMatrix crs;
  if (!problem.Evaluate(options, &cost, nullptr, &gradient, &crs)) return;
  stats->initial_cost = stats->final_cost = cost;

  Eigen::SimplicialLDLT<Sparse> solver;
  bool analyzed = false;
  double damping = 1e-4;
  Eigen::VectorXd before(n);
  while (stats->iterations < config.max_iterations) {
    const Eigen::Map<const Eigen::SparseMatrix<double, Eigen::RowMajor>> jacobian(
        crs.num_rows, crs.num_cols, static_cast<Eigen::Index>(crs.values.size()), crs.rows.data(), crs.cols.data(),
        crs.values.data());
    const Sparse columns = jacobian;
    const Sparse hessian = columns.transpose() * columns;
    const Eigen::Map<const Eigen::VectorXd> g(gradient.data(), n);
    if (g.lpNorm<Eigen::Infinity>() < 1e-10) return;
    for (Eigen::Index i = 0; i < static_cast<Eigen::Index>(blocks.size()); ++i) {
      before.segment<6>(6 * i) = Eigen::Map<const Eigen::Matrix<double, 6, 1>>(blocks[static_cast<size_t>(i)]);
    }
    const auto set = [&](const Eigen::VectorXd& x) {
      for (Eigen::Index i = 0; i < static_cast<Eigen::Index>(blocks.size()); ++i) {
        Eigen::Map<Eigen::Matrix<double, 6, 1>> block(blocks[static_cast<size_t>(i)]);
        block = x.segment<6>(6 * i);
      }
    };

    // More damping until the cost goes down.
    bool improved = false;
    double decrease = 0.0;
    while (!improved && stats->iterations < config.max_iterations) {
      ++stats->iterations;
      Sparse damped = hessian;
      for (Eigen::Index i = 0; i < n; ++i) damped.coeffRef(i, i) += damping * std::max(hessian.coeff(i, i), 1e-6);
      if (!analyzed) solver.analyzePattern(damped);
      analyzed = true;
      solver.factorize(damped);
      double next = std::numeric_limits<double>::infinity();
      if (solver.info() == Eigen::Success) {
        const Eigen::VectorXd step = solver.solve(-g);
        if (step.allFinite()) {
          set(before + step);
          if (!problem.Evaluate(options, &next, nullptr, nullptr, nullptr)) {
            next = std::numeric_limits<double>::infinity();
          }
        }
      }
      improved = next < cost;
      if (improved) {
        decrease = cost - next;
        cost = next;
        damping = std::max(damping * 0.1, 1e-12);
      } else {
        set(before);
        damping *= 10.0;
        if (damping > 1e8) return;
      }
    }
    if (!improved) return;
    stats->final_cost = cost;
    if (decrease <= 1e-6 * cost) return;
    if (!problem.Evaluate(options, &cost, nullptr, &gradient, &crs)) return;
  }
}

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

  std::vector<double*> free_blocks;
  bool any_fixed = false;
  for (int64_t id : fixed) any_fixed = any_fixed || vars.count(id) > 0;
  for (auto& [id, vec] : vars) {
    if (any_fixed ? fixed.count(id) > 0 : id == vars.begin()->first) {
      problem.SetParameterBlockConstant(vec.data());
    } else {
      free_blocks.push_back(vec.data());
    }
  }
  if (free_blocks.empty()) return stats;
  solveSparse(problem, free_blocks, config, &stats);

  for (const auto& [id, vec] : vars) poses[id] = vectorToPose(vec);

  stats.nodes = static_cast<int>(vars.size());
  stats.edges = added_edges;
  stats.loop_edges = added_loops;
  stats.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  return stats;
}

}  // namespace anchora
