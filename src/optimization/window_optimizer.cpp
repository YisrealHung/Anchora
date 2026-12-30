// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/optimization/window_optimizer.hpp"

#include "anchora/optimization/window_solver.hpp"

#include "ba_residuals.hpp"
#include "tangent.hpp"

#include <Eigen/Dense>
#include <ceres/ceres.h>
#include <ceres/rotation.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <map>
#include <memory>

namespace anchora {

namespace {

// Gaussian prior on a point: r = U (X - X0) with U^T U the information.
struct PositionPrior {
  PositionPrior(const Eigen::Vector3d& position, const Eigen::Matrix3d& sqrt_information)
      : position_(position), sqrt_information_(sqrt_information) {}

  template <typename T>
  bool operator()(const T* point, T* residual) const {
    T d[3];
    for (int i = 0; i < 3; ++i) d[i] = point[i] - T(position_[i]);
    for (int r = 0; r < 3; ++r) {
      residual[r] = T(sqrt_information_(r, 0)) * d[0] + T(sqrt_information_(r, 1)) * d[1] +
                    T(sqrt_information_(r, 2)) * d[2];
    }
    return true;
  }

  static ceres::CostFunction* create(const Eigen::Vector3d& position, const Eigen::Matrix3d& information) {
    // Upper factor of the information: information = L L^T, U = L^T.
    const Eigen::Matrix3d U = information.llt().matrixL().transpose();
    return new ceres::AutoDiffCostFunction<PositionPrior, 3, 3>(new PositionPrior(position, U));
  }

  Eigen::Vector3d position_;
  Eigen::Matrix3d sqrt_information_;
};

// Prior r = J d + r0 over a list of pose blocks, d = poseDifference(x, x0) per block.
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
      dx.segment<6>(k) = poseDifference(Eigen::Map<const Vector6d>(parameters[i]), prior_.x0.segment<6>(k));
    }
    Eigen::Map<Eigen::VectorXd>(residuals, rows) = prior_.J * dx + prior_.r0;
    if (jacobians) {
      for (size_t i = 0; i < prior_.keyframes.size(); ++i) {
        if (!jacobians[i]) continue;
        const auto k = static_cast<Eigen::Index>(6 * i);
        Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, 6, Eigen::RowMajor>> J(jacobians[i], rows, 6);
        J = prior_.J.middleCols(k, 6);
        // The solver's variable is the rotation vector itself: d(difference) / d(omega).
        const Eigen::Vector3d omega = Eigen::Map<const Eigen::Vector3d>(parameters[i]);
        J.leftCols<3>() = prior_.J.middleCols(k, 3) * leftJacobianInverse(dx.segment<3>(k)) * leftJacobian(omega);
      }
    }
    return true;
  }

 private:
  MarginalizationPrior prior_;
};

bool usable(const Keyframe& kf, const MapPoint& point) { return kf.index > point.marginalized_until; }

double pixelError(const ceres::CostFunction& cost, const Vector6d& pose, const Eigen::Vector3d& point) {
  const double* parameters[] = {pose.data(), point.data()};
  double residual[2];
  if (!cost.Evaluate(parameters, residual, nullptr)) return 1e9;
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

double WindowOptimizer::depthSigma(double z, int camera) const {
  if (camera == 0) return config_.depth_noise_a + config_.depth_noise_b * z * z;
  const RigCamera& c = rig_.cameras.at(static_cast<size_t>(camera));
  return c.depth_noise_a + c.depth_noise_b * z * z;
}

ceres::CostFunction* WindowOptimizer::reprojectionCost(int camera, const Eigen::Vector2d& observed) const {
  if (camera == 0) return ReprojectionError::create(observed, focal_px_);
  const RigCamera& c = rig_.cameras.at(static_cast<size_t>(camera));
  return RigReprojectionError::create(observed, c.focal_px, c.cam_from_ref);
}

ceres::CostFunction* WindowOptimizer::depthCost(int camera, double measured) const {
  const double sigma = depthSigma(measured, camera);
  if (camera == 0) return DepthError::create(measured, sigma);
  return RigDepthError::create(measured, sigma, rig_.cameras.at(static_cast<size_t>(camera)).cam_from_ref);
}

// One optimization: the poses and points in the world shifted by origin_, start values and results.
struct WindowOptimizer::Window {
  const std::deque<Keyframe>& keyframes;
  const std::unordered_map<int64_t, MapPoint>& map;
  const std::unordered_set<int64_t>& fixed;
  const std::unordered_map<int64_t, LandmarkAnchor>* anchors;
  const OuterKeyframes* outer;
  std::map<int64_t, Vector6d> poses, outer_poses;
  std::unordered_map<int64_t, int> count;  // measurements of each point; it moves from two on
  std::unordered_map<int64_t, Eigen::Vector3d> points;
};

void WindowOptimizer::solveWithCeres(Window* window, BaStats* stats) const {
  auto& poses = window->poses;
  auto& points = window->points;
  ceres::Problem problem;
  for (const auto& kf : window->keyframes) {
    for (const auto& [id, observed] : kf.observations) {
      const auto it = points.find(id);
      if (it == points.end() || !usable(kf, window->map.at(id))) continue;
      const int camera = cameraOfTrack(id);
      problem.AddResidualBlock(reprojectionCost(camera, observed), new ceres::HuberLoss(config_.huber_px),
                               poses[kf.index].data(), it->second.data());
      ++stats->residuals;
      const auto depth = config_.use_depth ? kf.depths.find(id) : kf.depths.end();
      if (depth != kf.depths.end()) {
        problem.AddResidualBlock(depthCost(camera, depth->second), new ceres::HuberLoss(config_.huber_px), poses[kf.index].data(), it->second.data());
        ++stats->residuals;
      }
    }
  }

  // Older keyframes: observations of the window's points from poses that do not move.
  if (window->outer) {
    std::unordered_set<int64_t> used;
    for (const OuterView& v : window->outer->views) {
      const auto it = points.find(v.point);
      const auto pose = window->outer_poses.find(v.keyframe);
      if (it == points.end() || pose == window->outer_poses.end()) continue;
      const int camera = cameraOfTrack(v.point);
      problem.AddResidualBlock(reprojectionCost(camera, Eigen::Vector2d(v.x, v.y)), new ceres::HuberLoss(config_.huber_px),
                               pose->second.data(), it->second.data());
      ++stats->outer_residuals;
      if (config_.use_depth && v.depth > 0.0f) {
        problem.AddResidualBlock(depthCost(camera, v.depth), new ceres::HuberLoss(config_.huber_px), pose->second.data(), it->second.data());
        ++stats->outer_residuals;
      }
      if (used.insert(v.keyframe).second) problem.SetParameterBlockConstant(pose->second.data());
    }
    stats->outer_keyframes = static_cast<int>(used.size());
    stats->residuals += stats->outer_residuals;
  }

  // ORB landmarks from the older map: observed like points, held near their old position by
  // their prior (docs/design/12_orb_keyframe_map.md §3.1 A). They are not written back.
  std::unordered_map<int64_t, Eigen::Vector3d> landmarks;
  if (window->anchors) {
    const auto& anchors = *window->anchors;
    for (const auto& kf : window->keyframes) {
      for (const auto& [id, observed] : kf.landmark_observations) {
        const auto anchor = anchors.find(id);
        if (anchor == anchors.end()) continue;
        const auto it = landmarks.emplace(id, anchor->second.position - origin_).first;
        const auto seen_by = kf.landmark_cameras.find(id);
        const int camera = seen_by != kf.landmark_cameras.end() ? seen_by->second : 0;
        problem.AddResidualBlock(reprojectionCost(camera, observed), new ceres::HuberLoss(config_.huber_px),
                                 poses[kf.index].data(), it->second.data());
        ++stats->landmark_residuals;
        const auto depth = config_.use_depth ? kf.landmark_depths.find(id) : kf.landmark_depths.end();
        if (depth != kf.landmark_depths.end()) {
          problem.AddResidualBlock(depthCost(camera, depth->second), new ceres::HuberLoss(config_.huber_px), poses[kf.index].data(), it->second.data());
          ++stats->landmark_residuals;
        }
      }
    }
    for (auto& [id, position] : landmarks) {
      const LandmarkAnchor& anchor = anchors.at(id);
      if (anchor.fixed) {
        problem.SetParameterBlockConstant(position.data());
      } else {
        problem.AddResidualBlock(PositionPrior::create(anchor.position - origin_, anchor.information), nullptr, position.data());
      }
    }
    stats->residuals += stats->landmark_residuals;
  }
  if (stats->residuals == 0) return;

  for (auto& [id, position] : points) {
    if (window->count[id] < 2) problem.SetParameterBlockConstant(position.data());
  }
  for (auto& [index, pose] : poses) {
    if (problem.HasParameterBlock(pose.data()) && window->fixed.count(index)) problem.SetParameterBlockConstant(pose.data());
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
  options.num_threads = config_.num_threads;
  options.logging_type = ceres::SILENT;
  ceres::Solver::Summary summary;
  ceres::Solve(options, &problem, &summary);
  stats->iterations = static_cast<int>(summary.iterations.size());
  stats->initial_cost = summary.initial_cost;
  stats->final_cost = summary.final_cost;
}

void WindowOptimizer::solveFast(Window* window, BaStats* stats) const {
  WindowSolver solver(focal_px_, config_.huber_px, &rig_);
  std::unordered_map<int64_t, int> slot, outer_slot;
  for (auto& [index, pose] : window->poses) slot[index] = solver.addPose(&pose, window->fixed.count(index) > 0);
  for (auto& [index, pose] : window->outer_poses) outer_slot[index] = solver.addPose(&pose, true);

  // In the order of the ids, so that the result does not depend on the hash map.
  std::unordered_map<int64_t, size_t> at;
  std::vector<int64_t> order;
  for (const auto& entry : window->points) order.push_back(entry.first);
  std::sort(order.begin(), order.end());
  std::vector<WindowSolver::Point> points(order.size());
  for (size_t i = 0; i < order.size(); ++i) {
    at[order[i]] = i;
    points[i].position = &window->points.at(order[i]);
    points[i].constant = window->count.at(order[i]) < 2;
  }
  const auto view = [&](int pose, int camera, double x, double y, double depth) {
    const bool measured = config_.use_depth && depth > 0.0;
    return WindowSolver::View{pose, x, y, depth, measured ? 1.0 / depthSigma(depth, camera) : 0.0, camera};
  };
  const auto residuals = [](const WindowSolver::View& v) { return v.inv_sigma > 0.0 ? 2 : 1; };
  for (const auto& kf : window->keyframes) {
    for (const auto& [id, observed] : kf.observations) {
      const auto it = at.find(id);
      if (it == at.end() || !usable(kf, window->map.at(id))) continue;
      const auto depth = kf.depths.find(id);
      const auto v = view(slot.at(kf.index), cameraOfTrack(id), observed.x(), observed.y(), depth != kf.depths.end() ? depth->second : 0.0);
      points[it->second].views.push_back(v);
      stats->residuals += residuals(v);
    }
  }
  if (window->outer) {
    std::unordered_set<int64_t> used;
    for (const OuterView& o : window->outer->views) {
      const auto it = at.find(o.point);
      const auto pose = outer_slot.find(o.keyframe);
      if (it == at.end() || pose == outer_slot.end()) continue;
      const auto v = view(pose->second, cameraOfTrack(o.point), o.x, o.y, o.depth);
      points[it->second].views.push_back(v);
      stats->outer_residuals += residuals(v);
      used.insert(o.keyframe);
    }
    stats->outer_keyframes = static_cast<int>(used.size());
    stats->residuals += stats->outer_residuals;
  }
  std::map<int64_t, Eigen::Vector3d> landmarks;
  if (window->anchors) {
    std::map<int64_t, std::vector<WindowSolver::View>> seen;
    for (const auto& kf : window->keyframes) {
      for (const auto& [id, observed] : kf.landmark_observations) {
        if (!window->anchors->count(id)) continue;
        const auto depth = kf.landmark_depths.find(id);
        const auto seen_by = kf.landmark_cameras.find(id);
        const int camera = seen_by != kf.landmark_cameras.end() ? seen_by->second : 0;
        const auto v = view(slot.at(kf.index), camera, observed.x(), observed.y(), depth != kf.landmark_depths.end() ? depth->second : 0.0);
        seen[id].push_back(v);
        stats->landmark_residuals += residuals(v);
      }
    }
    stats->residuals += stats->landmark_residuals;
    for (auto& [id, views] : seen) {
      const LandmarkAnchor& anchor = window->anchors->at(id);
      WindowSolver::Point p;
      p.position = &landmarks.emplace(id, anchor.position - origin_).first->second;
      p.constant = anchor.fixed;
      p.has_prior = !anchor.fixed;
      p.prior_position = anchor.position - origin_;
      p.prior_information = anchor.information;
      p.views = std::move(views);
      points.push_back(std::move(p));
    }
  }
  if (stats->residuals == 0) return;
  for (auto& p : points) solver.addPoint(std::move(p));

  if (!prior_.empty() && std::all_of(prior_.keyframes.begin(), prior_.keyframes.end(), [&](int64_t k) { return slot.count(k) > 0; })) {
    std::vector<int> prior_poses;
    for (int64_t k : prior_.keyframes) prior_poses.push_back(slot.at(k));
    solver.setPrior(&prior_, std::move(prior_poses));
  }
  const WindowSolver::Summary summary = solver.solve(config_.max_iterations);
  stats->iterations = summary.iterations;
  stats->initial_cost = summary.initial_cost;
  stats->final_cost = summary.final_cost;
}

BaStats WindowOptimizer::optimize(std::deque<Keyframe>& keyframes, std::unordered_map<int64_t, MapPoint>& map,
                                  const std::unordered_set<int64_t>& fixed,
                                  const std::unordered_map<int64_t, LandmarkAnchor>* anchors, OuterKeyframes* outer) {
  const auto start = std::chrono::steady_clock::now();
  BaStats stats;
  stats.keyframes = static_cast<int>(keyframes.size());
  if (keyframes.size() < 2) return stats;

  moveOriginTo(keyframes.back().cam_from_world.centerInA());
  Window window{keyframes, map, fixed, anchors, outer, {}, {}, {}, {}};
  auto& poses = window.poses;
  auto& count = window.count;
  auto& points = window.points;
  for (const auto& kf : keyframes) poses[kf.index] = poseToVector(toLocal(kf.cam_from_world));

  // An observation of a point behind its camera cannot be right. With Ceres one of them makes the whole solve
  // fail, with the fast solver it pulls at the poses.
  const auto behind = [&](int camera, const Pose& pose, const Eigen::Vector3d& point) {
    return !(rig_.camFromWorld(camera, pose).apply(point).z() >= kMinDepthM);
  };
  for (auto& kf : keyframes) {
    for (auto it = kf.observations.begin(); it != kf.observations.end();) {
      const auto point = map.find(it->first);
      if (point != map.end() && usable(kf, point->second) &&
          behind(cameraOfTrack(it->first), kf.cam_from_world, point->second.position)) {
        kf.depths.erase(it->first);
        it = kf.observations.erase(it);
        ++stats.removed_observations;
      } else {
        ++it;
      }
    }
    for (auto it = kf.landmark_observations.begin(); anchors && it != kf.landmark_observations.end();) {
      const auto anchor = anchors->find(it->first);
      const auto camera = kf.landmark_cameras.find(it->first);
      if (anchor != anchors->end() && behind(camera != kf.landmark_cameras.end() ? camera->second : 0, kf.cam_from_world,
                                             anchor->second.position)) {
        kf.landmark_depths.erase(it->first);
        it = kf.landmark_observations.erase(it);
        ++stats.removed_observations;
      } else {
        ++it;
      }
    }
  }
  if (outer) {
    const auto wrong = std::stable_partition(outer->views.begin(), outer->views.end(), [&](const OuterView& v) {
      const auto point = map.find(v.point);
      const auto pose = outer->poses.find(v.keyframe);
      return point == map.end() || pose == outer->poses.end() ||
             !behind(cameraOfTrack(v.point), pose->second, point->second.position);
    });
    outer->rejected.insert(outer->rejected.end(), wrong, outer->views.end());
    outer->views.erase(wrong, outer->views.end());
  }

  // Usable observations per point decide whether the point can move this time.
  for (const auto& kf : keyframes) {
    for (const auto& entry : kf.observations) {
      const auto it = map.find(entry.first);
      if (it != map.end() && usable(kf, it->second)) {
        ++count[entry.first];
        // A depth measurement fixes the point along its ray: one view is then enough.
        if (config_.use_depth && kf.depths.count(entry.first)) ++count[entry.first];
      }
    }
  }
  if (outer) {
    for (const OuterView& v : outer->views) {
      const auto it = count.find(v.point);
      if (it != count.end()) it->second += config_.use_depth && v.depth > 0.0f ? 2 : 1;
    }
    for (const auto& [index, pose] : outer->poses) window.outer_poses[index] = poseToVector(toLocal(pose));
  }
  for (const auto& entry : count) points[entry.first] = map.at(entry.first).position - origin_;

  if (config_.fast_solver) {
    solveFast(&window, &stats);
  } else {
    solveWithCeres(&window, &stats);
  }
  if (stats.residuals == 0) return stats;
  for (const auto& entry : count) stats.variable_points += entry.second >= 2 ? 1 : 0;

  // Write back, then drop observations the optimized model cannot explain.
  for (auto& kf : keyframes) {
    if (!fixed.count(kf.index)) kf.cam_from_world = toWorld(vectorToPose(poses[kf.index]));
  }
  for (const auto& [id, position] : points) {
    if (count[id] >= 2) map.at(id).position = position + origin_;
  }
  if (outer) {
    for (const OuterView& v : outer->views) {
      const auto it = points.find(v.point);
      const auto pose = window.outer_poses.find(v.keyframe);
      if (it == points.end() || pose == window.outer_poses.end()) continue;
      const std::unique_ptr<ceres::CostFunction> cost(reprojectionCost(cameraOfTrack(v.point), Eigen::Vector2d(v.x, v.y)));
      if (pixelError(*cost, pose->second, it->second) > config_.outlier_px) outer->rejected.push_back(v);
    }
  }
  for (auto& kf : keyframes) {
    std::vector<int64_t> bad;
    for (const auto& [id, observed] : kf.observations) {
      const auto it = points.find(id);
      if (it == points.end() || !usable(kf, map.at(id))) continue;
      const std::unique_ptr<ceres::CostFunction> cost(reprojectionCost(cameraOfTrack(id), observed));
      if (pixelError(*cost, poses[kf.index], it->second) > config_.outlier_px) bad.push_back(id);
    }
    for (int64_t id : bad) kf.observations.erase(id);
    stats.removed_observations += static_cast<int>(bad.size());
    // Depth measurements the optimized map disagrees with (outlier_px standard deviations).
    std::vector<int64_t> bad_depth;
    for (const auto& [id, measured] : kf.depths) {
      const auto it = points.find(id);
      if (it == points.end() || !kf.observations.count(id) || !usable(kf, map.at(id))) continue;
      const int camera = cameraOfTrack(id);
      const double z = rig_.camFromWorld(camera, vectorToPose(poses[kf.index])).apply(it->second).z();
      if (std::abs(z - measured) > config_.outlier_px * depthSigma(measured, camera)) bad_depth.push_back(id);
    }
    for (int64_t id : bad_depth) kf.depths.erase(id);
    stats.removed_observations += static_cast<int>(bad_depth.size());
  }
  stats.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  return stats;
}

void WindowOptimizer::moveOriginTo(const Eigen::Vector3d& near) {
  constexpr double kNear = 1.0;
  if ((near - origin_).norm() <= kNear) return;
  movePrior(Eigen::Matrix3d::Identity(), origin_ - near);
  origin_ = near;
}

void WindowOptimizer::moveWorld(const Eigen::Matrix3d& R, const Eigen::Vector3d& t) {
  movePrior(R, Eigen::Vector3d::Zero());  // the origin moves along
  origin_ = R * origin_ + t;
}

void WindowOptimizer::movePrior(const Eigen::Matrix3d& R, const Eigen::Vector3d& t) {
  for (size_t i = 0; i < prior_.keyframes.size(); ++i) {
    const auto k = static_cast<Eigen::Index>(6 * i);
    Pose pose = vectorToPose(prior_.x0.segment<6>(k));
    const Eigen::Vector3d a = pose.R * R.transpose() * t;  // the camera translation loses R_new t
    pose = Pose{pose.R * R.transpose(), pose.t - a};
    prior_.x0.segment<6>(k) = poseToVector(pose);
    // A rotation w about the new x0 turns that part along: t_old - t0_old = t_new - t0_new + w x a.
    Eigen::Matrix3d a_cross;
    a_cross << 0.0, -a.z(), a.y(), a.z(), 0.0, -a.x(), -a.y(), a.x(), 0.0;
    prior_.J.middleCols(k, 3) -= prior_.J.middleCols(k + 3, 3) * a_cross;
  }
}

void WindowOptimizer::marginalizeOldest(const std::deque<Keyframe>& keyframes,
                                        std::unordered_map<int64_t, MapPoint>& map,
                                        const std::unordered_set<int64_t>& fixed) {
  if (keyframes.size() < 2) return;
  const Keyframe& oldest = keyframes.front();
  const bool marginalize_pose = !fixed.count(oldest.index);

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
      if (it != hosted.end() && usable(kf, map.at(entry.first))) {
        ++it->second;
        if (config_.use_depth && kf.depths.count(entry.first)) ++it->second;
      }
    }
  }

  // Pose system over every variable keyframe, the leaving one first. Each reprojection
  // residual touches one pose and one point, so the information is accumulated block by
  // block and every point is eliminated with its own 3x3 inverse: memory and time grow
  // linearly with the number of points (a dense Jacobian would not fit for thousands).
  std::vector<int64_t> order;
  if (marginalize_pose) order.push_back(oldest.index);
  for (const auto& kf : keyframes) {
    if (kf.index != oldest.index && !fixed.count(kf.index)) order.push_back(kf.index);
  }
  std::unordered_map<int64_t, Eigen::Index> slot;
  for (size_t i = 0; i < order.size(); ++i) slot[order[i]] = static_cast<Eigen::Index>(6 * i);
  const auto dim = static_cast<Eigen::Index>(6 * order.size());
  Eigen::MatrixXd H = Eigen::MatrixXd::Zero(dim, dim);
  Eigen::VectorXd b = Eigen::VectorXd::Zero(dim);

  moveOriginTo(keyframes.back().cam_from_world.centerInA());
  std::unordered_map<int64_t, Vector6d> poses;
  for (const auto& kf : keyframes) poses[kf.index] = poseToVector(toLocal(kf.cam_from_world));

  // The system is in the tangent space of the current poses (see poseDifference), which
  // become the new prior's x0. Jacobians with respect to the rotation vector are converted.
  std::unordered_map<int64_t, Eigen::Matrix3d> omega_from_tangent;
  for (const auto& [index, pose] : poses) omega_from_tangent[index] = leftJacobianInverse(pose.head<3>());

  // The current prior, evaluated at the current estimate.
  if (!prior_.empty()) {
    Eigen::VectorXd dx(prior_.x0.size());
    Eigen::MatrixXd J_prior = prior_.J;
    for (size_t i = 0; i < prior_.keyframes.size(); ++i) {
      const auto k = static_cast<Eigen::Index>(6 * i);
      dx.segment<6>(k) = poseDifference(poses.at(prior_.keyframes[i]), prior_.x0.segment<6>(k));
      J_prior.middleCols(k, 3) = prior_.J.middleCols(k, 3) * leftJacobianInverse(dx.segment<3>(k));
    }
    const Eigen::VectorXd r = prior_.J * dx + prior_.r0;
    for (size_t i = 0; i < prior_.keyframes.size(); ++i) {
      const auto si = slot.find(prior_.keyframes[i]);
      if (si == slot.end()) continue;
      const auto Ji = J_prior.middleCols(static_cast<Eigen::Index>(6 * i), 6);
      b.segment<6>(si->second) += Ji.transpose() * r;
      for (size_t j = 0; j < prior_.keyframes.size(); ++j) {
        const auto sj = slot.find(prior_.keyframes[j]);
        if (sj == slot.end()) continue;
        H.block<6, 6>(si->second, sj->second) +=
            Ji.transpose() * J_prior.middleCols(static_cast<Eigen::Index>(6 * j), 6);
      }
    }
  }

  // Hosted points: accumulate, then eliminate each one (Schur complement).
  const double delta2 = config_.huber_px * config_.huber_px;
  for (const auto& [id, count] : hosted) {
    if (count < 2) continue;  // a single observation carries no depth information
    const Eigen::Vector3d point = map.at(id).position - origin_;
    Eigen::Matrix3d H_ll = Eigen::Matrix3d::Zero();
    Eigen::Vector3d b_l = Eigen::Vector3d::Zero();
    std::vector<std::pair<Eigen::Index, Eigen::Matrix<double, 6, 3>>> H_pl;
    for (const auto& kf : keyframes) {
      const auto obs = kf.observations.find(id);
      if (obs == kf.observations.end() || !usable(kf, map.at(id))) continue;
      const std::unique_ptr<ceres::CostFunction> cost(reprojectionCost(cameraOfTrack(id), obs->second));
      const Vector6d& pose = poses.at(kf.index);
      const double* parameters[] = {pose.data(), point.data()};
      Eigen::Vector2d r;
      Eigen::Matrix<double, 2, 6, Eigen::RowMajor> J_p;
      Eigen::Matrix<double, 2, 3, Eigen::RowMajor> J_l;
      double* jacobians[] = {J_p.data(), J_l.data()};
      if (!cost->Evaluate(parameters, r.data(), jacobians)) continue;
      J_p.leftCols<3>() = (J_p.leftCols<3>() * omega_from_tangent.at(kf.index)).eval();
      // Huber as iteratively reweighted least squares: w = rho'(s).
      const double s = r.squaredNorm();
      const double w = s > delta2 ? std::sqrt(delta2 / s) : 1.0;
      H_ll += w * J_l.transpose() * J_l;
      b_l += w * J_l.transpose() * r;
      const auto ps = slot.find(kf.index);
      if (ps == slot.end()) continue;  // fixed pose: constant
      H.block<6, 6>(ps->second, ps->second) += w * J_p.transpose() * J_p;
      b.segment<6>(ps->second) += w * J_p.transpose() * r;
      H_pl.emplace_back(ps->second, w * J_p.transpose() * J_l);
    }
    // Depth residuals of the same point, accumulated the same way.
    for (const auto& kf : keyframes) {
      if (!config_.use_depth || !kf.observations.count(id) || !usable(kf, map.at(id))) continue;
      const auto depth = kf.depths.find(id);
      if (depth == kf.depths.end()) continue;
      const std::unique_ptr<ceres::CostFunction> cost(depthCost(cameraOfTrack(id), depth->second));
      const Vector6d& pose = poses.at(kf.index);
      const double* parameters[] = {pose.data(), point.data()};
      double r = 0.0;
      Eigen::Matrix<double, 1, 6> J_p;
      Eigen::Matrix<double, 1, 3> J_l;
      double* jacobians[] = {J_p.data(), J_l.data()};
      if (!cost->Evaluate(parameters, &r, jacobians)) continue;
      J_p.leftCols<3>() = (J_p.leftCols<3>() * omega_from_tangent.at(kf.index)).eval();
      const double w = r * r > delta2 ? std::sqrt(delta2 / (r * r)) : 1.0;
      H_ll += w * J_l.transpose() * J_l;
      b_l += w * J_l.transpose() * r;
      const auto ps = slot.find(kf.index);
      if (ps == slot.end()) continue;
      H.block<6, 6>(ps->second, ps->second) += w * J_p.transpose() * J_p;
      b.segment<6>(ps->second) += w * J_p.transpose() * r;
      H_pl.emplace_back(ps->second, w * J_p.transpose() * J_l);
    }
    // Kept with the point: how well its position was known (given the poses), for when it
    // is found again after leaving the window (docs/design/11_local_map_reuse.md).
    map.at(id).information = H_ll;
    const Eigen::Matrix3d H_ll_inv =
        (H_ll + 1e-9 * std::max(1.0, H_ll.trace()) * Eigen::Matrix3d::Identity()).inverse();
    for (const auto& [si, A] : H_pl) {
      const Eigen::Matrix<double, 6, 3> A_inv = A * H_ll_inv;
      b.segment<6>(si) -= A_inv * b_l;
      for (const auto& [sj, B] : H_pl) H.block<6, 6>(si, sj) -= A_inv * B.transpose();
    }
  }

  // From now on only observations from future keyframes may be used for these points.
  for (const auto& entry : hosted) map.at(entry.first).marginalized_until = keyframes.back().index;

  // Eliminate the leaving pose, if it is a variable.
  const Eigen::Index m = marginalize_pose ? 6 : 0;
  const Eigen::Index k = dim - m;
  if (k == 0) {
    prior_ = MarginalizationPrior{};
    return;
  }
  Eigen::MatrixXd H_prior = H.bottomRightCorner(k, k);
  Eigen::VectorXd b_prior = b.tail(k);
  if (m > 0) {
    Eigen::Matrix<double, 6, 6> H_mm = H.topLeftCorner<6, 6>();
    H_mm.diagonal().array() += 1e-9 * std::max(1.0, H_mm.diagonal().maxCoeff());
    const Eigen::LDLT<Eigen::Matrix<double, 6, 6>> solver(H_mm);
    const Eigen::MatrixXd H_mk = H.topRightCorner(6, k);
    H_prior -= H_mk.transpose() * solver.solve(H_mk);
    b_prior -= H_mk.transpose() * solver.solve(b.head<6>());
  }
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
  prior.keyframes.assign(order.begin() + (marginalize_pose ? 1 : 0), order.end());
  prior.J.resize(static_cast<Eigen::Index>(keep.size()), k);
  prior.r0.resize(static_cast<Eigen::Index>(keep.size()));
  for (size_t row = 0; row < keep.size(); ++row) {
    const auto i = keep[row];
    const double sq = std::sqrt(S[i]);
    prior.J.row(static_cast<Eigen::Index>(row)) = sq * eigen.eigenvectors().col(i).transpose();
    prior.r0[static_cast<Eigen::Index>(row)] = eigen.eigenvectors().col(i).dot(b_prior) / sq;
  }
  prior.x0.resize(k);
  for (size_t i = 0; i < prior.keyframes.size(); ++i) {
    prior.x0.segment<6>(static_cast<Eigen::Index>(6 * i)) = poses.at(prior.keyframes[i]);
  }
  prior_ = std::move(prior);
}

}  // namespace anchora
