// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/initialization/monocular_initializer.hpp"

#include "anchora/calibration/importers.hpp"

#include <opencv2/calib3d.hpp>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <chrono>
#include <functional>
#include <map>
#include <stdexcept>
#include <unordered_map>

namespace anchora {

namespace {

double median(std::vector<double> values) {
  if (values.empty()) return 0.0;
  const auto middle = values.begin() + static_cast<std::ptrdiff_t>(values.size() / 2);
  std::nth_element(values.begin(), middle, values.end());
  return *middle;
}

Eigen::Matrix3d toEigen3(const cv::Mat& m) {
  cv::Mat d;
  m.convertTo(d, CV_64F);
  Eigen::Matrix3d e;
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) e(r, c) = d.at<double>(r, c);
  }
  return e;
}

Eigen::Vector3d toEigenVec(const cv::Mat& m) {
  cv::Mat d;
  m.reshape(1, 3).convertTo(d, CV_64F);
  return {d.at<double>(0), d.at<double>(1), d.at<double>(2)};
}

struct Hypothesis {
  Pose pose;
  std::vector<Landmark> good;  // pass depth, reprojection and parallax checks
  int consistent = 0;          // pass depth and reprojection only
};

// Triangulates the inliers under one pose hypothesis and keeps the trustworthy points.
Hypothesis evaluate(const Pose& pose, const std::vector<Correspondence>& matches, const std::vector<uchar>& inliers,
                    double focal_px, const InitializerConfig& config) {
  Hypothesis h;
  h.pose = pose;
  const double max_error = config.max_reprojection_px / focal_px;
  for (size_t i = 0; i < matches.size(); ++i) {
    if (!inliers[i]) continue;
    const Correspondence& m = matches[i];
    Eigen::Vector3d X;
    if (!triangulateDlt(m.ref, m.cur, pose, &X)) continue;
    const Eigen::Vector3d Xb = pose.apply(X);
    if (X.z() <= 0.0 || Xb.z() <= 0.0) continue;
    if ((X.head<2>() / X.z() - m.ref).norm() > max_error) continue;
    if ((Xb.head<2>() / Xb.z() - m.cur).norm() > max_error) continue;
    ++h.consistent;
    const double parallax = parallaxDeg(X, pose);
    if (parallax < config.min_point_parallax_deg) continue;
    h.good.push_back({m.id, X, parallax});
  }
  return h;
}

}  // namespace

InitializerConfig loadInitializerConfig(const std::string& path) {
  InitializerConfig c;
  const std::map<std::string, std::function<void(const YAML::Node&)>> fields = {
      {"min_features", [&](const YAML::Node& n) { c.min_features = n.as<int>(); }},
      {"min_track_ratio", [&](const YAML::Node& n) { c.min_track_ratio = n.as<double>(); }},
      {"min_disparity_px", [&](const YAML::Node& n) { c.min_disparity_px = n.as<double>(); }},
      {"sigma_px", [&](const YAML::Node& n) { c.sigma_px = n.as<double>(); }},
      {"ransac_threshold_px", [&](const YAML::Node& n) { c.ransac_threshold_px = n.as<double>(); }},
      {"max_reprojection_px", [&](const YAML::Node& n) { c.max_reprojection_px = n.as<double>(); }},
      {"min_point_parallax_deg", [&](const YAML::Node& n) { c.min_point_parallax_deg = n.as<double>(); }},
      {"min_median_parallax_deg", [&](const YAML::Node& n) { c.min_median_parallax_deg = n.as<double>(); }},
      {"min_triangulated", [&](const YAML::Node& n) { c.min_triangulated = n.as<int>(); }},
      {"max_ambiguity_ratio", [&](const YAML::Node& n) { c.max_ambiguity_ratio = n.as<double>(); }},
  };
  YAML::Node root;
  try {
    root = YAML::Load(readTextFile(path));
  } catch (const YAML::Exception& e) {
    throw std::runtime_error(path + " is not valid YAML: " + e.what());
  }
  if (!root.IsMap()) throw std::runtime_error(path + ": expected a map of initializer parameters");
  for (const auto& entry : root) {
    const std::string key = entry.first.as<std::string>();
    const auto field = fields.find(key);
    if (field == fields.end()) throw std::runtime_error(path + ": unknown initializer parameter '" + key + "'");
    try {
      field->second(entry.second);
    } catch (const YAML::Exception&) {
      throw std::runtime_error(path + ": bad value for '" + key + "'");
    }
  }
  return c;
}

const char* toString(InitFailure failure) {
  switch (failure) {
    case InitFailure::None: return "none";
    case InitFailure::NotEnoughCorrespondences: return "not enough correspondences";
    case InitFailure::ModelEstimationFailed: return "model estimation failed";
    case InitFailure::LowParallax: return "low parallax (rotation only?)";
    case InitFailure::TooFewPoints: return "too few triangulated points";
    case InitFailure::Ambiguous: return "ambiguous pose";
  }
  return "?";
}

const char* toString(TwoViewModel model) {
  switch (model) {
    case TwoViewModel::None: return "none";
    case TwoViewModel::Essential: return "essential";
    case TwoViewModel::Homography: return "homography";
  }
  return "?";
}

InitializationResult initializeTwoView(const std::vector<Correspondence>& matches, double focal_px,
                                       const InitializerConfig& config) {
  const auto start = std::chrono::steady_clock::now();
  InitializationResult result;
  result.correspondences = static_cast<int>(matches.size());
  auto finish = [&](InitFailure failure) {
    result.failure = failure;
    result.success = failure == InitFailure::None;
    result.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return result;
  };
  if (result.correspondences < std::max(8, config.min_triangulated)) {
    return finish(InitFailure::NotEnoughCorrespondences);
  }

  std::vector<cv::Point2d> ref, cur;
  for (const auto& m : matches) {
    ref.emplace_back(m.ref.x(), m.ref.y());
    cur.emplace_back(m.cur.x(), m.cur.y());
  }
  const double threshold = config.ransac_threshold_px / focal_px;

  // --- Both models by robust estimation. USAC_ACCURATE adds local optimization and a
  //     final refinement on all inliers; plain RANSAC returns a minimal-sample model.
  cv::Mat mask_e, mask_h;
  cv::Mat E =
      cv::findEssentialMat(ref, cur, 1.0, cv::Point2d(0, 0), cv::USAC_ACCURATE, 0.999, threshold, 1000, mask_e);
  cv::Mat H = cv::findHomography(ref, cur, cv::USAC_ACCURATE, threshold, mask_h, 2000, 0.999);
  const bool has_e = !E.empty() && E.rows >= 3;
  const bool has_h = !H.empty();
  if (!has_e && !has_h) return finish(InitFailure::ModelEstimationFailed);

  // --- GRIC over all correspondences, residuals in pixels.
  const double f2 = focal_px * focal_px;
  std::vector<double> errors;
  if (has_e) {
    E = E.rowRange(0, 3);  // the five-point solver may stack several solutions
    const Eigen::Matrix3d e = toEigen3(E);
    errors.clear();
    for (const auto& m : matches) errors.push_back(sampsonErrorSq(e, m.ref, m.cur) * f2);
    result.gric_essential = gric(errors, config.sigma_px, 3, 5);
    result.essential_inliers = cv::countNonZero(mask_e);
  }
  if (has_h) {
    const Eigen::Matrix3d h = toEigen3(H);
    errors.clear();
    // Strictly, GRIC wants the 4D geometric error (as the Sampson error approximates it for E),
    // about half this transfer error, so the homography is penalized and a plane with 1-sigma
    // noise goes to E. Halving it was tried and not adopted: on TUM fr1 it picks H more often,
    // which initializes later and worse (docs/validation/2026-12-15_mono_initializer.md).
    for (const auto& m : matches) errors.push_back(homographyTransferErrorSq(h, m.ref, m.cur) * f2);
    result.gric_homography = gric(errors, config.sigma_px, 2, 8);
    result.homography_inliers = cv::countNonZero(mask_h);
  }
  const bool use_h = has_h && (!has_e || result.gric_homography < result.gric_essential);
  result.model = use_h ? TwoViewModel::Homography : TwoViewModel::Essential;

  // --- Pose hypotheses of the selected model.
  std::vector<Pose> poses;
  if (use_h) {
    std::vector<cv::Mat> rotations, translations, normals;
    cv::decomposeHomographyMat(H, cv::Mat::eye(3, 3, CV_64F), rotations, translations, normals);
    for (size_t i = 0; i < rotations.size(); ++i) poses.push_back({toEigen3(rotations[i]), toEigenVec(translations[i])});
  } else {
    cv::Mat R1, R2, t;
    cv::decomposeEssentialMat(E, R1, R2, t);
    const Eigen::Vector3d tv = toEigenVec(t);
    for (const cv::Mat& R : {R1, R2}) {
      poses.push_back({toEigen3(R), tv});
      poses.push_back({toEigen3(R), -tv});
    }
  }
  // Hypotheses are scored on the union of both models' inliers. A homography decomposes
  // into two physically valid poses that explain the on-plane points equally well; points
  // off the dominant plane (E inliers that H rejects) are what tell them apart.
  std::vector<uchar> inliers(matches.size(), 0);
  for (size_t i = 0; i < matches.size(); ++i) {
    const int k = static_cast<int>(i);
    inliers[i] = ((has_e && mask_e.at<uchar>(k)) || (has_h && mask_h.at<uchar>(k))) ? 1 : 0;
  }

  std::vector<Hypothesis> hypotheses;
  for (const auto& pose : poses) hypotheses.push_back(evaluate(pose, matches, inliers, focal_px, config));
  std::sort(hypotheses.begin(), hypotheses.end(), [](const Hypothesis& a, const Hypothesis& b) {
    return a.good.size() != b.good.size() ? a.good.size() > b.good.size() : a.consistent > b.consistent;
  });
  const Hypothesis& best = hypotheses.front();
  result.triangulated = static_cast<int>(best.good.size());
  result.ambiguity = hypotheses.size() > 1 && !best.good.empty()
                         ? static_cast<double>(hypotheses[1].good.size()) / best.good.size()
                         : 0.0;

  // --- Acceptance: enough well-conditioned points, a clear winner among the hypotheses,
  //     and enough parallax among the accepted points. The translation parallax of all
  //     inliers (rotation removed) only names the failure: it includes distant points that
  //     the per-point check already leaves out, so as a gate it rejected scenes whose near
  //     points initialize well. Under a pure rotation it is ~0 and explains the failure.
  std::vector<double> compensated;
  for (size_t i = 0; i < matches.size(); ++i) {
    if (inliers[i]) compensated.push_back(rotationCompensatedParallaxDeg(matches[i].ref, matches[i].cur, best.pose.R));
  }
  result.compensated_parallax_deg = median(compensated);
  const bool low_translation = result.compensated_parallax_deg < config.min_median_parallax_deg;
  if (result.triangulated < config.min_triangulated) {
    return finish(low_translation ? InitFailure::LowParallax : InitFailure::TooFewPoints);
  }
  if (result.ambiguity > config.max_ambiguity_ratio) {
    return finish(low_translation ? InitFailure::LowParallax : InitFailure::Ambiguous);
  }

  std::vector<double> parallax, depth;
  for (const auto& l : best.good) {
    parallax.push_back(l.parallax_deg);
    depth.push_back(l.position.z());
  }
  result.median_parallax_deg = median(parallax);
  if (result.median_parallax_deg < config.min_median_parallax_deg) return finish(InitFailure::LowParallax);

  // --- Fix the arbitrary monocular scale: median landmark depth = 1.
  const double scale = 1.0 / median(depth);
  result.cur_from_ref = {best.pose.R, best.pose.t * scale};
  result.landmarks = best.good;
  for (auto& l : result.landmarks) l.position *= scale;
  return finish(InitFailure::None);
}

MonocularInitializer::MonocularInitializer(const InitializerConfig& config, double focal_px)
    : config_(config), focal_px_(focal_px) {}

InitializerStatus MonocularInitializer::addFrame(const TrackedFrame& frame) {
  InitializerStatus status;
  auto make_reference = [&]() {
    reference_ = frame;
    has_reference_ = static_cast<int>(frame.features.size()) >= config_.min_features;
    status.reference_changed = has_reference_;
  };
  if (!has_reference_) {
    make_reference();
    status.reference_timestamp_ns = reference_.timestamp_ns;
    return status;
  }

  std::unordered_map<int64_t, const TrackedFeature*> in_reference;
  for (const auto& f : reference_.features) {
    if (f.has_normalized) in_reference[f.id] = &f;
  }
  std::vector<Correspondence> matches;
  std::vector<double> disparity;
  for (const auto& f : frame.features) {
    if (!f.has_normalized) continue;
    const auto it = in_reference.find(f.id);
    if (it == in_reference.end()) continue;
    const TrackedFeature& r = *it->second;
    matches.push_back({f.id, Eigen::Vector2d(r.normalized.x, r.normalized.y),
                       Eigen::Vector2d(f.normalized.x, f.normalized.y)});
    disparity.push_back(cv::norm(f.pixel - r.pixel));
  }
  status.common = static_cast<int>(matches.size());
  status.disparity_px = median(disparity);

  // Too few tracks survive from the reference: start over from this frame.
  if (status.common < config_.min_features ||
      status.common < config_.min_track_ratio * static_cast<double>(reference_.features.size())) {
    make_reference();
    status.reference_timestamp_ns = reference_.timestamp_ns;
    return status;
  }
  status.reference_timestamp_ns = reference_.timestamp_ns;
  if (status.disparity_px < config_.min_disparity_px) return status;

  status.attempted = true;
  status.result = initializeTwoView(matches, focal_px_, config_);
  return status;
}

}  // namespace anchora
