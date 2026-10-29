// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/calibration/calibrator.hpp"

#include "anchora/calibration/rig_io.hpp"

#include <Eigen/Core>
#include <opencv2/calib3d.hpp>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace anchora {

namespace {

std::string percent(double fraction) {
  std::ostringstream text;
  text << std::fixed << std::setprecision(0) << fraction * 100 << "%";
  return text.str();
}

std::string pixels(double value) {
  std::ostringstream text;
  text << std::fixed << std::setprecision(3) << value << " px";
  return text.str();
}

}  // namespace

double boardCoverage(const std::vector<BoardObservation>& views, cv::Size image_size, int grid_x, int grid_y,
                     cv::Mat* cells) {
  cv::Mat counts = cv::Mat::zeros(grid_y, grid_x, CV_32S);
  for (const auto& view : views) {
    for (const auto& p : view.image) {
      const int cx = std::clamp(static_cast<int>(p.x / image_size.width * grid_x), 0, grid_x - 1);
      const int cy = std::clamp(static_cast<int>(p.y / image_size.height * grid_y), 0, grid_y - 1);
      ++counts.at<int>(cy, cx);
    }
  }
  if (cells) counts.convertTo(*cells, CV_8U);
  return static_cast<double>(cv::countNonZero(counts)) / (grid_x * grid_y);
}

CalibrationResult calibrateFromViews(const std::vector<BoardObservation>& views, cv::Size image_size,
                                     const std::string& model) {
  if (views.size() < 3) {
    throw CalibrationError("need at least 3 board views, got " + std::to_string(views.size()));
  }
  std::vector<std::vector<cv::Point3f>> object;
  std::vector<std::vector<cv::Point2f>> image;
  for (const auto& view : views) {
    object.push_back(view.object);
    image.push_back(view.image);
  }

  cv::Mat K, D;
  std::vector<cv::Mat> rvecs, tvecs;
  const cv::TermCriteria criteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 200, 1e-12);
  size_t num_coefficients = 0;
  if (model == "kannala_brandt4") {
    const int flags = cv::fisheye::CALIB_RECOMPUTE_EXTRINSIC | cv::fisheye::CALIB_FIX_SKEW;
    cv::fisheye::calibrate(object, image, image_size, K, D, rvecs, tvecs, flags, criteria);
    num_coefficients = 4;
  } else if (model == "pinhole_radtan" || model == "pinhole_rational") {
    const bool rational = model == "pinhole_rational";
    cv::calibrateCamera(object, image, image_size, K, D, rvecs, tvecs, rational ? cv::CALIB_RATIONAL_MODEL : 0,
                        criteria);
    num_coefficients = rational ? 8 : 5;
  } else {
    throw CalibrationError("cannot calibrate model '" + model + "'");
  }
  K.convertTo(K, CV_64F);
  D = D.reshape(1, 1);
  D.convertTo(D, CV_64F);

  CalibrationResult result;
  CameraCalibration& camera = result.camera;
  camera.model = model;
  camera.width = image_size.width;
  camera.height = image_size.height;
  camera.K = Eigen::Vector4d(K.at<double>(0, 0), K.at<double>(1, 1), K.at<double>(0, 2), K.at<double>(1, 2));
  for (size_t i = 0; i < num_coefficients; ++i) {
    camera.D.push_back(i < static_cast<size_t>(D.cols) ? D.at<double>(0, static_cast<int>(i)) : 0.0);
  }
  camera.source = "anchora_calib";

  // Recompute the reprojection error with Anchora's camera model rather than trusting
  // OpenCV's number, so a mismatch between the two models shows up here.
  const auto camera_model = camera.makeModel();
  double sum_squared = 0.0;
  size_t count = 0;
  for (size_t v = 0; v < views.size(); ++v) {
    cv::Mat R;
    cv::Rodrigues(rvecs[v], R);
    R.convertTo(R, CV_64F);
    cv::Mat t = tvecs[v].reshape(1, 3);
    t.convertTo(t, CV_64F);
    double view_sum = 0.0;
    size_t view_count = 0;
    for (size_t i = 0; i < views[v].object.size(); ++i) {
      const cv::Point3f& X = views[v].object[i];
      Eigen::Vector3d p;
      for (int r = 0; r < 3; ++r) {
        p[r] = R.at<double>(r, 0) * X.x + R.at<double>(r, 1) * X.y + R.at<double>(r, 2) * X.z + t.at<double>(r);
      }
      Eigen::Vector2d pixel;
      if (!camera_model->project(p, &pixel)) continue;
      const double dx = pixel.x() - views[v].image[i].x;
      const double dy = pixel.y() - views[v].image[i].y;
      view_sum += dx * dx + dy * dy;
      ++view_count;
    }
    result.per_view_rms_px.push_back(view_count ? std::sqrt(view_sum / view_count) : 0.0);
    sum_squared += view_sum;
    count += view_count;
  }
  result.rms_px = count ? std::sqrt(sum_squared / count) : 0.0;
  result.coverage = boardCoverage(views, image_size, 8, 6);

  if (views.size() < 15) {
    result.warnings.push_back("only " + std::to_string(views.size()) + " views; 15-40 are recommended");
  }
  if (result.coverage < 0.7) {
    result.warnings.push_back("board corners cover only " + percent(result.coverage) +
                              " of the image; move the board into the corners and edges");
  }
  if (result.rms_px > 0.5) {
    result.warnings.push_back("RMS reprojection error " + pixels(result.rms_px) +
                              " is above 0.5 px; remove blurry views or recapture");
  }
  std::vector<double> sorted = result.per_view_rms_px;
  std::nth_element(sorted.begin(), sorted.begin() + static_cast<std::ptrdiff_t>(sorted.size() / 2), sorted.end());
  const double median = sorted[sorted.size() / 2];
  for (size_t v = 0; v < result.per_view_rms_px.size(); ++v) {
    if (result.per_view_rms_px[v] > 3.0 * median && result.per_view_rms_px[v] > 0.3) {
      result.warnings.push_back("view " + std::to_string(v) + " has RMS " + pixels(result.per_view_rms_px[v]) +
                                " (3x the median; blurry or misdetected?)");
    }
  }
  return result;
}

}  // namespace anchora
