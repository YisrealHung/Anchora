// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/calibration/opencv_import.hpp"

#include "anchora/calibration/importers.hpp"
#include "anchora/calibration/rig_io.hpp"

#include <opencv2/core.hpp>

namespace anchora {

namespace {

cv::Mat readMatrix(const cv::FileStorage& fs, const std::string& name, const std::string& alias) {
  cv::Mat m;
  fs[name] >> m;
  if (m.empty() && !alias.empty()) fs[alias] >> m;
  if (!m.empty()) m.convertTo(m, CV_64F);
  return m;
}

}  // namespace

Rig importOpenCv(const std::string& path, const std::string& camera_name) {
  cv::FileStorage fs;
  try {
    fs.open(path, cv::FileStorage::READ);
  } catch (const cv::Exception& e) {
    throw CalibrationError(path + ": " + e.what());
  }
  if (!fs.isOpened()) throw CalibrationError("cannot open " + path);

  const cv::Mat K = readMatrix(fs, "camera_matrix", "K");
  cv::Mat D = readMatrix(fs, "distortion_coefficients", "D");
  if (K.rows != 3 || K.cols != 3) throw CalibrationError(path + ": camera_matrix must be 3x3");
  if (fs["image_width"].empty() || fs["image_height"].empty()) {
    throw CalibrationError(path + ": image_width / image_height are required");
  }

  CameraCalibration camera;
  camera.width = static_cast<int>(fs["image_width"]);
  camera.height = static_cast<int>(fs["image_height"]);
  camera.K = Eigen::Vector4d(K.at<double>(0, 0), K.at<double>(1, 1), K.at<double>(0, 2), K.at<double>(1, 2));

  std::vector<double> d;
  if (!D.empty()) {
    D = D.reshape(1, 1);
    d.assign(D.ptr<double>(), D.ptr<double>() + D.cols);
  }
  std::string model;
  if (!fs["distortion_model"].empty()) model = static_cast<std::string>(fs["distortion_model"]);
  if (model == "fisheye" || model == "equidistant") {
    if (d.size() != 4) throw CalibrationError(path + ": fisheye model needs 4 coefficients");
    camera.model = "kannala_brandt4";
  } else if (d.size() <= 5) {
    d.resize(5, 0.0);
    camera.model = "pinhole_radtan";
  } else if (d.size() == 8) {
    camera.model = "pinhole_rational";
  } else {
    throw CalibrationError(path + ": " + std::to_string(d.size()) +
                           " distortion coefficients (thin prism / tilted models) are not supported");
  }
  camera.D = d;
  camera.source = "opencv";
  try {
    camera.makeModel();
  } catch (const std::invalid_argument& e) {
    throw CalibrationError(path + ": " + e.what());
  }

  Rig rig;
  rig.cameras[camera_name] = camera;
  return rig;
}

Rig importAnyCalibration(const std::string& path, const std::string& camera) {
  if (detectCalibrationFormat(path) == CalibrationFormat::OpenCv) return importOpenCv(path, camera);
  return importCalibrationFile(path, camera);
}

}  // namespace anchora
