// Copyright 2026 MyVO contributors. SPDX-License-Identifier: Apache-2.0
#include "myvo/optimization/window_optimizer.hpp"

#include <Eigen/Dense>
#include <ceres/ceres.h>
#include <ceres/rotation.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <map>

namespace myvo {

namespace {

using Vector6d = Eigen::Matrix<double, 6, 1>;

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

// Linear prior r = J (x - x0) + r0 over a list of 6-dimensional pose blocks.
class PriorCost : public ceres::CostFunction {
 public:
  explicit PriorCost(const MarginalizationPrior& prior) : prior_(prior) {
    set_num_residuals(static_cast<int>(prior_.J.rows()));
    for (size_t i = 0; i < prior_.keyframes.size(); ++i) mutable_parameter_block_sizes()->push_back(6);
  }

  bool Evaluate(double const* const* parameters, double* residuals, double** jacobians) const override {
    const Eigen::Index rows = prior_.J.rows();
    Eigen::VectorXd dx(prior_.x0.size());
    for (size_t i = 0; i < prior_.keyframes.size(); ++i) {
      const auto k = static_cast<Eigen::Index>(6 * i);
      dx.segment<6>(k) = Eigen::Map<const Vector6d>(parameters[i]) - prior_.x0.segment<6>(k);
    }
    Eigen::Map<Eigen::VectorXd>(residuals, rows) = prior_.J * dx + prior_.r0;
    if (jacobians) {
      for (size_t i = 0; i < prior_.keyframes.size(); ++i) {
        if (!jacobians[i]) continue;
        Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, 6, Eigen::RowMajor>>(jacobians[i], rows, 6) =
            prior_.J.middleCols(static_cast<Eigen::Index>(6 * i), 6);
      }
    }
    return true;
  }

 private:
  MarginalizationPrior prior_;
};

bool usable(const Keyframe& kf, const MapPoint& point) { return kf.index > point.marginalized_until; }

double pixelError(const Vector6d& pose, const Eigen::Vector3d& point, const Eigen::Vector2d& observed, double focal) {
  const ReprojectionError f(observed, focal);
  double residual[2];
  if (!f(pose.data(), point.data(), residual)) return 1e9;
  return std::hypot(residual[0], residual[1]);
}

}  // namespace

Vector6d poseToVector(const Pose& pose) {
  Vector6d v;
  const Eigen::Matrix3d R = pose.R;  // column-major, as ceres expects
  ceres::RotationMatrixToAngleAxis(R.data(), v.data());
  v.tail<3>() = pose.t;
  return v;
}

Pose vectorToPose(const Vector6d& v) {
  Pose pose;
  ceres::AngleAxisToRotationMatrix(v.data(), pose.R.data());
  pose.t = v.tail<3>();
  return pose;
}

WindowOptimizer::WindowOptimizer(const BaConfig& config, double focal_px) : config_(config), focal_px_(focal_px) {}

BaStats WindowOptimizer::optimize(std::deque<Keyframe>& keyframes, std::unordered_map<int64_t, MapPoint>& map,
                                  const std::unordered_set<int64_t>& fixed) {
  const auto start = std::chrono::steady_clock::now();
  BaStats stats;
  stats.keyframes = static_cast<int>(keyframes.size());
  if (keyframes.size() < 2) return stats;

  std::map<int64_t, Vector6d> poses;
  for (const auto& kf : keyframes) poses[kf.index] = poseToVector(kf.cam_from_world);

  // Usable observations per point decide whether the point can move this time.
  std::unordered_map<int64_t, int> count;
  for (const auto& kf : keyframes) {
    for (const auto& entry : kf.observations) {
      const auto it = map.find(entry.first);
      if (it != map.end() && usable(kf, it->second)) ++count[entry.first];
    }
  }
  std::unordered_map<int64_t, Eigen::Vector3d> points;
  for (const auto& entry : count) points[entry.first] = map.at(entry.first).position;

  ceres::Problem problem;
  for (const auto& kf : keyframes) {
    for (const auto& [id, observed] : kf.observations) {
      const auto it = points.find(id);
      if (it == points.end() || !usable(kf, map.at(id))) continue;
      problem.AddResidualBlock(ReprojectionError::create(observed, focal_px_), new ceres::HuberLoss(config_.huber_px),
                               poses[kf.index].data(), it->second.data());
      ++stats.residuals;
    }
  }
  if (stats.residuals == 0) return stats;

  for (auto& [id, position] : points) {
    if (count[id] < 2) {
      problem.SetParameterBlockConstant(position.data());
    } else {
      ++stats.variable_points;
    }
  }
  for (auto& [index, pose] : poses) {
    if (problem.HasParameterBlock(pose.data()) && fixed.count(index)) problem.SetParameterBlockConstant(pose.data());
  }
  const bool prior_usable =
      !prior_.empty() && std::all_of(prior_.keyframes.begin(), prior_.keyframes.end(), [&](int64_t k) {
        return poses.count(k) && problem.HasParameterBlock(poses[k].data());
      });
  if (prior_usable) {
    std::vector<double*> blocks;
    for (int64_t k : prior_.keyframes) blocks.push_back(poses[k].data());
    problem.AddResidualBlock(new PriorCost(prior_), nullptr, blocks);
  }

  ceres::Solver::Options options;
  options.linear_solver_type = ceres::DENSE_SCHUR;
  options.max_num_iterations = config_.max_iterations;
  // Run time is bounded by the iteration cap; tight tolerances let a converging solve
  // actually reach the optimum (the marginalization prior is linearized there).
  options.function_tolerance = 1e-10;
  options.gradient_tolerance = 1e-12;
  options.parameter_tolerance = 1e-10;
  options.num_threads = 2;
  options.logging_type = ceres::SILENT;
  ceres::Solver::Summary summary;
  ceres::Solve(options, &problem, &summary);
  stats.iterations = static_cast<int>(summary.iterations.size());
  stats.initial_cost = summary.initial_cost;
  stats.final_cost = summary.final_cost;

  // Write back, then drop observations the optimized model cannot explain.
  for (auto& kf : keyframes) {
    if (!fixed.count(kf.index)) kf.cam_from_world = vectorToPose(poses[kf.index]);
  }
  for (const auto& [id, position] : points) {
    if (count[id] >= 2) map.at(id).position = position;
  }
  for (auto& kf : keyframes) {
    std::vector<int64_t> bad;
    for (const auto& [id, observed] : kf.observations) {
      const auto it = points.find(id);
      if (it == points.end() || !usable(kf, map.at(id))) continue;
      if (pixelError(poses[kf.index], it->second, observed, focal_px_) > config_.outlier_px) bad.push_back(id);
    }
    for (int64_t id : bad) kf.observations.erase(id);
    stats.removed_observations += static_cast<int>(bad.size());
  }
  stats.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  return stats;
}

void WindowOptimizer::marginalizeOldest(const std::deque<Keyframe>& keyframes,
                                        std::unordered_map<int64_t, MapPoint>& map,
                                        const std::unordered_set<int64_t>& fixed) {
  if (keyframes.size() < 2) return;
  const Keyframe& oldest = keyframes.front();
  const bool oldest_fixed = fixed.count(oldest.index) > 0;

  // Points hosted by the leaving keyframe: every point it still observes with an unused
  // observation (it is the oldest keyframe, so nobody saw them earlier in the window).
  std::unordered_map<int64_t, int> hosted;
  for (const auto& entry : oldest.observations) {
    const auto it = map.find(entry.first);
    if (it != map.end() && usable(oldest, it->second)) hosted[entry.first] = 0;
  }
  for (const auto& kf : keyframes) {
    for (const auto& entry : kf.observations) {
      const auto it = hosted.find(entry.first);
      if (it != hosted.end() && usable(kf, map.at(entry.first))) ++it->second;
    }
  }

  std::map<int64_t, Vector6d> poses;
  for (const auto& kf : keyframes) poses[kf.index] = poseToVector(kf.cam_from_world);
  std::unordered_map<int64_t, Eigen::Vector3d> points;

  ceres::Problem problem;
  // Every unused residual of the hosted points (a single observation carries no depth
  // information and would make H_mm singular, so such points are simply dropped).
  for (const auto& kf : keyframes) {
    for (const auto& [id, observed] : kf.observations) {
      const auto it = hosted.find(id);
      if (it == hosted.end() || it->second < 2 || !usable(kf, map.at(id))) continue;
      if (!points.count(id)) points[id] = map.at(id).position;
      problem.AddResidualBlock(ReprojectionError::create(observed, focal_px_), new ceres::HuberLoss(config_.huber_px),
                               poses[kf.index].data(), points[id].data());
    }
  }
  if (!prior_.empty()) {
    std::vector<double*> blocks;
    for (int64_t k : prior_.keyframes) blocks.push_back(poses[k].data());
    problem.AddResidualBlock(new PriorCost(prior_), nullptr, blocks);
  }
  for (auto& [index, pose] : poses) {
    if (problem.HasParameterBlock(pose.data()) && fixed.count(index)) problem.SetParameterBlockConstant(pose.data());
  }

  // From now on only observations from future keyframes may be used for these points.
  for (const auto& entry : hosted) map.at(entry.first).marginalized_until = keyframes.back().index;

  // Column order: marginalized blocks first, then the poses that stay.
  std::vector<double*> blocks;
  const bool marginalize_pose = !oldest_fixed && problem.HasParameterBlock(poses[oldest.index].data());
  if (marginalize_pose) blocks.push_back(poses[oldest.index].data());
  for (auto& entry : points) blocks.push_back(entry.second.data());
  const auto marginalized_dim = static_cast<Eigen::Index>((marginalize_pose ? 6 : 0) + 3 * points.size());
  std::vector<int64_t> kept;
  for (auto& [index, pose] : poses) {
    if (index == oldest.index || fixed.count(index) || !problem.HasParameterBlock(pose.data())) continue;
    blocks.push_back(pose.data());
    kept.push_back(index);
  }
  if (marginalized_dim == 0 || kept.empty() || problem.NumResidualBlocks() == 0) {
    // Nothing to fold in, or nothing left to carry the information: keep only what
    // still refers to poses that remain.
    if (marginalized_dim > 0 || kept.empty()) prior_ = MarginalizationPrior{};
    return;
  }

  ceres::Problem::EvaluateOptions evaluate;
  evaluate.parameter_blocks = blocks;
  evaluate.apply_loss_function = true;
  std::vector<double> residuals;
  ceres::CRSMatrix crs;
  problem.Evaluate(evaluate, nullptr, &residuals, nullptr, &crs);

  Eigen::MatrixXd J = Eigen::MatrixXd::Zero(crs.num_rows, crs.num_cols);
  for (int r = 0; r < crs.num_rows; ++r) {
    for (int k = crs.rows[r]; k < crs.rows[r + 1]; ++k) J(r, crs.cols[k]) = crs.values[k];
  }
  const Eigen::VectorXd r = Eigen::Map<Eigen::VectorXd>(residuals.data(), static_cast<Eigen::Index>(residuals.size()));
  const Eigen::MatrixXd H = J.transpose() * J;
  const Eigen::VectorXd b = J.transpose() * r;

  // Schur complement onto the kept poses.
  const Eigen::Index m = marginalized_dim, k = H.rows() - m;
  Eigen::MatrixXd H_mm = H.topLeftCorner(m, m);
  H_mm.diagonal().array() += 1e-8 * std::max(1.0, H_mm.diagonal().maxCoeff());
  const Eigen::LDLT<Eigen::MatrixXd> solver(H_mm);
  const Eigen::MatrixXd H_mk = H.topRightCorner(m, k);
  Eigen::MatrixXd H_prior = H.bottomRightCorner(k, k) - H_mk.transpose() * solver.solve(H_mk);
  const Eigen::VectorXd b_prior = b.tail(k) - H_mk.transpose() * solver.solve(b.head(m));
  H_prior = 0.5 * (H_prior + H_prior.transpose());

  // H = J^T J and b = J^T r0 with J = sqrt(S) V^T over the significant eigenvalues.
  const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigen(H_prior);
  const Eigen::VectorXd S = eigen.eigenvalues();
  const double threshold = 1e-8 * std::max(S.maxCoeff(), 1e-12);
  std::vector<Eigen::Index> keep;
  for (Eigen::Index i = 0; i < S.size(); ++i) {
    if (S[i] > threshold) keep.push_back(i);
  }
  MarginalizationPrior prior;
  prior.keyframes = kept;
  prior.J.resize(static_cast<Eigen::Index>(keep.size()), k);
  prior.r0.resize(static_cast<Eigen::Index>(keep.size()));
  for (size_t row = 0; row < keep.size(); ++row) {
    const auto i = keep[row];
    const double s = std::sqrt(S[i]);
    prior.J.row(static_cast<Eigen::Index>(row)) = s * eigen.eigenvectors().col(i).transpose();
    prior.r0[static_cast<Eigen::Index>(row)] = eigen.eigenvectors().col(i).dot(b_prior) / s;
  }
  prior.x0.resize(k);
  for (size_t i = 0; i < kept.size(); ++i) prior.x0.segment<6>(static_cast<Eigen::Index>(6 * i)) = poses[kept[i]];
  prior_ = std::move(prior);
}

}  // namespace myvo
