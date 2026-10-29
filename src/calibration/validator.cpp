// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/calibration/validator.hpp"

#include <opencv2/calib3d.hpp>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace anchora {

ViewValidation validateView(const CameraModel& camera, const BoardObservation& observation) {
  ViewValidation result;
  std::vector<cv::Point3d> object;
  std::vector<cv::Point2d> normalized;
  std::vector<Eigen::Vector2d> measured;
  for (size_t i = 0; i < observation.object.size(); ++i) {
    const Eigen::Vector2d pixel(observation.image[i].x, observation.image[i].y);
    Eigen::Vector2d xy;
    if (!camera.unprojectNormalized(pixel, &xy)) continue;
    object.emplace_back(observation.object[i].x, observation.object[i].y, observation.object[i].z);
    normalized.emplace_back(xy.x(), xy.y());
    measured.push_back(pixel);
  }
  result.corners = static_cast<int>(object.size());
  if (object.size() < 6) return result;

  // The points are already undistorted and normalized, so PnP runs with K = I.
  const cv::Mat identity = cv::Mat::eye(3, 3, CV_64F);
  cv::Mat rvec, tvec;
  if (!cv::solvePnP(object, normalized, identity, cv::noArray(), rvec, tvec, false, cv::SOLVEPNP_IPPE)) {
    return result;
  }
  cv::solvePnPRefineLM(object, normalized, identity, cv::noArray(), rvec, tvec);

  cv::Mat R;
  cv::Rodrigues(rvec, R);
  double sum_squared = 0.0;
  for (size_t i = 0; i < object.size(); ++i) {
    Eigen::Vector3d p;
    for (int r = 0; r < 3; ++r) {
      p[r] = R.at<double>(r, 0) * object[i].x + R.at<double>(r, 1) * object[i].y +
             R.at<double>(r, 2) * object[i].z + tvec.at<double>(r);
    }
    Eigen::Vector2d pixel;
    if (!camera.project(p, &pixel)) return result;
    const double error = (pixel - measured[i]).norm();
    sum_squared += error * error;
    result.max_px = std::max(result.max_px, error);
  }
  result.rms_px = std::sqrt(sum_squared / static_cast<double>(object.size()));
  result.distance_m = cv::norm(tvec);
  result.ok = true;
  return result;
}

const char* toString(Verdict verdict) {
  switch (verdict) {
    case Verdict::Pass: return "PASS";
    case Verdict::Warn: return "WARN";
    case Verdict::Fail: return "FAIL";
  }
  return "?";
}

ValidationSummary summarizeValidation(const std::vector<ViewValidation>& views, double coverage) {
  ValidationSummary summary;
  summary.coverage = coverage;
  std::vector<double> rms;
  for (const auto& view : views) {
    if (view.ok) rms.push_back(view.rms_px);
  }
  summary.views = static_cast<int>(rms.size());
  if (rms.empty()) {
    summary.verdict = Verdict::Fail;
    summary.notes.push_back("no usable board views");
    return summary;
  }
  std::sort(rms.begin(), rms.end());
  summary.median_rms_px = rms[rms.size() / 2];
  summary.worst_rms_px = rms.back();

  if (summary.median_rms_px < 0.5) {
    summary.verdict = Verdict::Pass;
  } else if (summary.median_rms_px < 1.0) {
    summary.verdict = Verdict::Warn;
    summary.notes.push_back("median reprojection error is between 0.5 and 1.0 px");
  } else {
    summary.verdict = Verdict::Fail;
    summary.notes.push_back("median reprojection error is above 1.0 px; the intrinsics do not fit this camera");
  }

  auto at_most_warn = [&](const std::string& note) {
    summary.notes.push_back(note);
    if (summary.verdict == Verdict::Pass) summary.verdict = Verdict::Warn;
  };
  if (summary.views < 5) at_most_warn("fewer than 5 views checked");
  if (coverage < 0.5) {
    std::ostringstream note;
    note << "board covered only " << std::fixed << std::setprecision(0) << coverage * 100
         << "% of the image; the border region was not checked";
    at_most_warn(note.str());
  }
  return summary;
}

}  // namespace anchora
