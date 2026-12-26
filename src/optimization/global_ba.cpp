// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/optimization/global_ba.hpp"

#include "anchora/optimization/window_optimizer.hpp"
#include "ba_residuals.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iterator>
#include <memory>
#include <set>
#include <unordered_map>
#include <utility>

namespace anchora {

namespace {

using Vector6d = Eigen::Matrix<double, 6, 1>;

// An observation closer than this (or behind the camera) cannot be right, and the reprojection
// residual is undefined behind the camera: one at the start would make the whole solve fail.
constexpr double kMinDepthM = 0.1;
// Neighbouring keyframes that share fewer points than this are tied by their current relative pose.
// The tie is soft: it only has to keep poses from floating, the measurements should decide.
constexpr int kMinSharedPoints = 15;
constexpr double kEdgeSigmaM = 0.05, kEdgeSigmaDeg = 2.0;
// Enough to undo most of the bending, so that errors tell outliers from drift.
constexpr int kFirstRoundIterations = 5;

class CancelCallback : public ceres::IterationCallback {
 public:
  explicit CancelCallback(const std::atomic<bool>* cancel) : cancel_(cancel) {}
  ceres::CallbackReturnType operator()(const ceres::IterationSummary&) override {
    return cancel_ && *cancel_ ? ceres::SOLVER_ABORT : ceres::SOLVER_CONTINUE;
  }

 private:
  const std::atomic<bool>* cancel_;
};

struct State {
  std::map<int64_t, Vector6d> poses;
  std::map<int64_t, Eigen::Vector3d> points;
};

// Focal length and depth noise of the camera behind an observation.
double focalOf(const GlobalBaConfig& config, int camera) {
  return camera == 0 ? config.focal_px : config.rig.cameras.at(static_cast<size_t>(camera)).focal_px;
}
double depthSigma(const GlobalBaConfig& config, const GlobalBaObservation& o) {
  if (o.camera == 0) return config.depth_noise_a + config.depth_noise_b * o.depth * o.depth;
  const RigCamera& c = config.rig.cameras.at(static_cast<size_t>(o.camera));
  return c.depth_noise_a + c.depth_noise_b * o.depth * o.depth;
}

Eigen::Vector3d inCamera(const RigGeometry& rig, int camera, const Vector6d& pose, const Eigen::Vector3d& point) {
  Eigen::Vector3d p;
  ceres::AngleAxisRotatePoint(pose.data(), point.data(), p.data());
  p += pose.tail<3>();
  return camera == 0 ? p : rig.cameras.at(static_cast<size_t>(camera)).cam_from_ref.apply(p);
}

double pixelError(const Eigen::Vector3d& p, const GlobalBaObservation& o, double focal) {
  return focal * (p.head<2>() / p.z() - o.observed).norm();
}

// A point seen from one keyframe only moves with it and says nothing about the poses.
void dropSingleViews(std::vector<GlobalBaObservation>* observations) {
  std::unordered_map<int64_t, int> views;
  for (const auto& o : *observations) ++views[o.point];
  observations->erase(std::remove_if(observations->begin(), observations->end(),
                                     [&](const GlobalBaObservation& o) { return views[o.point] < 2; }),
                      observations->end());
}

// Removes the observations, or only their depths, that the state cannot explain. Returns how many.
int dropOutliers(const State& state, const GlobalBaConfig& config, std::vector<GlobalBaObservation>* observations) {
  int removed = 0;
  std::vector<GlobalBaObservation> kept;
  for (GlobalBaObservation o : *observations) {
    const Eigen::Vector3d p = inCamera(config.rig, o.camera, state.poses.at(o.keyframe), state.points.at(o.point));
    if (!(p.z() >= kMinDepthM) || !(pixelError(p, o, focalOf(config, o.camera)) <= config.outlier_px)) {
      ++removed;
      continue;
    }
    if (o.depth > 0.0 && std::abs(p.z() - o.depth) > config.outlier_px * depthSigma(config, o)) {
      o.depth = 0.0;
      ++removed;
    }
    kept.push_back(o);
  }
  *observations = std::move(kept);
  return removed;
}

// The problem refers to the numbers in `state`. Returns the number of relative-pose edges.
int buildProblem(const std::map<int64_t, Pose>& input, const std::vector<GlobalBaObservation>& observations,
                 const GlobalBaConfig& config, State* state, ceres::Problem* problem,
                 ceres::ParameterBlockOrdering* ordering) {
  std::map<int64_t, std::set<int64_t>> seen;
  for (auto& [index, pose] : state->poses) {
    problem->AddParameterBlock(pose.data(), 6);
    ordering->AddElementToGroup(pose.data(), 1);
    seen[index];
  }
  for (const auto& o : observations) {
    double* pose = state->poses.at(o.keyframe).data();
    double* point = state->points.at(o.point).data();
    const Pose* extrinsic = o.camera == 0 ? nullptr : &config.rig.cameras.at(static_cast<size_t>(o.camera)).cam_from_ref;
    const double focal = focalOf(config, o.camera);
    problem->AddResidualBlock(extrinsic ? RigReprojectionError::create(o.observed, focal, *extrinsic)
                                        : ReprojectionError::create(o.observed, focal),
                              new ceres::HuberLoss(config.huber_px), pose, point);
    ordering->AddElementToGroup(point, 0);  // the points are eliminated first
    if (o.depth > 0.0) {
      const double sigma = depthSigma(config, o);
      problem->AddResidualBlock(extrinsic ? RigDepthError::create(o.depth, sigma, *extrinsic)
                                          : DepthError::create(o.depth, sigma),
                                new ceres::HuberLoss(config.huber_px), pose, point);
    }
    seen[o.keyframe].insert(o.point);
  }
  int edges = 0;
  for (auto it = seen.begin(); std::next(it) != seen.end(); ++it) {
    const auto next = std::next(it);
    const auto shared = std::count_if(it->second.begin(), it->second.end(),
                                      [&](int64_t point) { return next->second.count(point) > 0; });
    if (shared >= kMinSharedPoints) continue;
    const Pose& from = input.at(it->first);
    const Pose& to = input.at(next->first);
    const Eigen::Matrix3d R = to.R * from.R.transpose();
    problem->AddResidualBlock(RelativePoseResidual::create({R, to.t - R * from.t}, 180.0 / M_PI / kEdgeSigmaDeg,
                                                           1.0 / kEdgeSigmaM),
                              nullptr, state->poses.at(it->first).data(), state->poses.at(next->first).data());
    ++edges;
  }
  problem->SetParameterBlockConstant(state->poses.begin()->second.data());
  return edges;
}

void measure(const State& state, const std::vector<GlobalBaObservation>& observations, const GlobalBaConfig& config,
             double* rms_px, double* depth_bias) {
  double squares = 0.0, bias = 0.0;
  int depths = 0;
  for (const auto& o : observations) {
    const Eigen::Vector3d p = inCamera(config.rig, o.camera, state.poses.at(o.keyframe), state.points.at(o.point));
    const double e = pixelError(p, o, focalOf(config, o.camera));
    squares += e * e;
    if (o.depth <= 0.0) continue;
    bias += p.z() - o.depth;
    ++depths;
  }
  *rms_px = std::sqrt(squares / static_cast<double>(std::max<size_t>(observations.size(), 1)));
  *depth_bias = bias / std::max(depths, 1);
}

}  // namespace

GlobalBaResult globalBundleAdjustment(const std::map<int64_t, Pose>& poses,
                                      const std::map<int64_t, Eigen::Vector3d>& points,
                                      const std::vector<GlobalBaObservation>& observations,
                                      const GlobalBaConfig& config, const std::atomic<bool>* cancel) {
  const auto start = std::chrono::steady_clock::now();
  GlobalBaResult result;
  GlobalBaStats& stats = result.stats;
  stats.ran = true;
  const auto fail = [&](const std::string& why) {
    stats.termination = why;
    stats.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return result;
  };

  std::vector<GlobalBaObservation> used;
  std::set<std::pair<int64_t, int64_t>> seen;
  for (const auto& o : observations) {
    const auto pose = poses.find(o.keyframe);
    const auto point = points.find(o.point);
    if (pose == poses.end() || point == points.end() || !seen.insert({o.keyframe, o.point}).second) continue;
    if (!o.observed.allFinite() || !std::isfinite(o.depth)) continue;
    if (!(config.rig.camFromWorld(o.camera, pose->second).apply(point->second).z() >= kMinDepthM)) {
      ++stats.removed;
      continue;
    }
    used.push_back(o);
  }
  const auto stopped = [&]() { return cancel && *cancel; };
  if (stopped()) return fail("cancelled");
  dropSingleViews(&used);
  stats.poses = static_cast<int>(poses.size());
  if (poses.size() < 2 || used.empty()) return fail("too few observations");

  State initial;
  for (const auto& [index, pose] : poses) initial.poses[index] = poseToVector(pose);
  initial.points = points;
  State state = initial;

  ceres::Solver::Options options;
  // Faster than the dense solver from a few hundred keyframes on. A loop's correction has to travel
  // through the whole chain of keyframes: many linear iterations, cheap with the explicit complement.
  options.linear_solver_type = ceres::ITERATIVE_SCHUR;
  options.preconditioner_type = ceres::SCHUR_JACOBI;
  options.use_explicit_schur_complement = true;
  options.max_linear_solver_iterations = 500;
  options.eta = 1e-2;
  options.num_threads = std::max(config.num_threads, 1);
  options.function_tolerance = 1e-7;
  options.logging_type = ceres::SILENT;
  CancelCallback cancelled(cancel);
  options.callbacks.push_back(&cancelled);

  for (const bool last : {false, true}) {
    if (last) {
      stats.removed += dropOutliers(state, config, &used);
      dropSingleViews(&used);
      if (used.empty()) return fail("too few observations");
    }
    ceres::Problem problem;
    options.linear_solver_ordering = std::make_shared<ceres::ParameterBlockOrdering>();
    stats.pose_edges = buildProblem(poses, used, config, &state, &problem, options.linear_solver_ordering.get());
    if (stopped()) return fail("cancelled");
    options.max_num_iterations = last ? config.iterations : kFirstRoundIterations;
    const double spent = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    options.max_solver_time_in_seconds = std::max(config.max_seconds - spent, 1.0);
    ceres::Solver::Summary summary;
    ceres::Solve(options, &problem, &summary);
    stats.iterations += static_cast<int>(summary.iterations.size());
    stats.termination = ceres::TerminationTypeToString(summary.termination_type);
    if (stopped()) return fail("cancelled");
    if (!summary.IsSolutionUsable()) return fail(stats.termination);
    if (!last) continue;

    // The result against the input, on the same observations.
    stats.final_cost = summary.final_cost;
    measure(state, used, config, &stats.rms_after_px, &stats.depth_bias_after_m);
    const State solved = state;
    for (auto& [index, pose] : state.poses) pose = initial.poses.at(index);  // the problem points at these
    for (auto& [id, point] : state.points) point = initial.points.at(id);
    problem.Evaluate(ceres::Problem::EvaluateOptions(), &stats.initial_cost, nullptr, nullptr, nullptr);
    measure(state, used, config, &stats.rms_before_px, &stats.depth_bias_before_m);
    state = solved;
  }

  stats.observations = static_cast<int>(used.size());
  for (const auto& o : used) result.points[o.point] = state.points.at(o.point);
  stats.points = static_cast<int>(result.points.size());
  for (const auto& [index, pose] : state.poses) result.poses[index] = vectorToPose(pose);
  const bool finite =
      std::all_of(state.poses.begin(), state.poses.end(), [](const auto& e) { return e.second.allFinite(); }) &&
      std::all_of(result.points.begin(), result.points.end(), [](const auto& e) { return e.second.allFinite(); });
  if (!finite || !(stats.final_cost < stats.initial_cost)) {
    result.poses.clear();
    result.points.clear();
    return fail(finite ? "cost not lowered" : "not finite");
  }
  stats.success = true;
  stats.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  return result;
}

std::map<int64_t, Eigen::Vector3d> pointsFromDepth(const std::map<int64_t, Pose>& poses,
                                                   const std::vector<GlobalBaObservation>& observations,
                                                   const RigGeometry& rig) {
  std::map<int64_t, Eigen::Vector3d> points;
  for (const auto& o : observations) {
    if (o.depth <= 0.0 || points.count(o.point)) continue;
    const auto pose = poses.find(o.keyframe);
    if (pose == poses.end()) continue;
    const Eigen::Vector3d in_camera = Eigen::Vector3d(o.observed.x(), o.observed.y(), 1.0) * o.depth;
    const Pose cam_from_world = rig.camFromWorld(o.camera, pose->second);
    points[o.point] = cam_from_world.R.transpose() * (in_camera - cam_from_world.t);
  }
  return points;
}

}  // namespace anchora
