// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/calibration/importers.hpp"

#include "anchora/calibration/rig_io.hpp"
#include "yaml_helpers.hpp"

#include <yaml-cpp/yaml.h>

#include <fstream>
#include <sstream>

namespace anchora {

namespace {

YAML::Node loadYaml(const std::string& text, const std::string& what) {
  try {
    return YAML::Load(text);
  } catch (const YAML::Exception& e) {
    throw CalibrationError(what + " is not valid YAML: " + e.what());
  }
}

// Turns yaml-cpp conversion errors (wrong type, missing scalar) into CalibrationError.
template <typename F>
Rig guarded(const std::string& what, F&& parse) {
  try {
    return parse();
  } catch (const YAML::Exception& e) {
    throw CalibrationError(what + ": " + e.what());
  }
}

void validate(const CameraCalibration& camera, const std::string& where) {
  try {
    camera.makeModel();
  } catch (const std::invalid_argument& e) {
    throw CalibrationError(where + ": " + e.what());
  }
}

std::string rosModelName(const std::string& model) {
  if (model == "pinhole_radtan") return "plumb_bob";
  if (model == "pinhole_rational") return "rational_polynomial";
  if (model == "kannala_brandt4") return "equidistant";
  throw CalibrationError("model " + model + " has no ROS camera_info equivalent");
}

Rig parseRos(const std::string& yaml_text, const std::string& camera_name) {
  const YAML::Node root = loadYaml(yaml_text, "ROS camera_info");
  const std::string where = "ROS camera_info";
  if (!root.IsMap() || !root["image_width"] || !root["image_height"]) {
    throw CalibrationError(where + ": missing image_width / image_height");
  }
  CameraCalibration camera;
  camera.width = root["image_width"].as<int>();
  camera.height = root["image_height"].as<int>();

  const auto k = yaml::readNumbers(root, "camera_matrix", where, 9);
  camera.K = Eigen::Vector4d(k[0], k[4], k[2], k[5]);

  if (!root["distortion_model"]) throw CalibrationError(where + ": missing distortion_model");
  const std::string model = root["distortion_model"].as<std::string>();
  std::vector<double> d = root["distortion_coefficients"]
                              ? yaml::readNumbers(root, "distortion_coefficients", where, -1)
                              : std::vector<double>{};
  if (model == "plumb_bob") {
    // Some drivers publish an empty or 4-element D for an undistorted camera.
    if (d.size() > 5) throw CalibrationError(where + ": plumb_bob expects at most 5 coefficients");
    d.resize(5, 0.0);
    camera.model = "pinhole_radtan";
  } else if (model == "rational_polynomial") {
    if (d.size() != 8) throw CalibrationError(where + ": rational_polynomial expects 8 coefficients");
    camera.model = "pinhole_rational";
  } else if (model == "equidistant" || model == "fisheye") {
    if (d.size() != 4) throw CalibrationError(where + ": equidistant expects 4 coefficients");
    camera.model = "kannala_brandt4";
  } else {
    throw CalibrationError(where + ": unsupported distortion_model '" + model + "'");
  }
  camera.D = d;

  if (root["projection_matrix"]) {
    const auto p = yaml::readNumbers(root, "projection_matrix", where, 12);
    // An all-zero P means "not set" in camera_info.
    if (p[0] > 0) camera.P = yaml::toMatrix<3, 4>(p);
  }
  if (root["rectification_matrix"]) {
    camera.R = yaml::toMatrix<3, 3>(yaml::readNumbers(root, "rectification_matrix", where, 9));
  }
  camera.source = "ros_camera_calibration";
  validate(camera, where);

  Rig rig;
  if (root["camera_name"]) rig.name = root["camera_name"].as<std::string>();
  rig.cameras[camera_name] = camera;
  return rig;
}

Rig parseKalibr(const std::string& yaml_text, const std::string& camera_name) {
  const YAML::Node root = loadYaml(yaml_text, "Kalibr camchain");
  const std::string where = "Kalibr cam0";
  if (!root.IsMap() || !root["cam0"]) throw CalibrationError("Kalibr camchain: missing cam0");
  const YAML::Node cam0 = root["cam0"];

  CameraCalibration camera;
  const std::string projection = cam0["camera_model"] ? cam0["camera_model"].as<std::string>() : "pinhole";
  if (projection != "pinhole") {
    throw CalibrationError(where + ": camera_model '" + projection + "' is not supported (only pinhole)");
  }
  const auto k = yaml::readNumbers(cam0, "intrinsics", where, 4);
  camera.K = Eigen::Vector4d(k[0], k[1], k[2], k[3]);
  const auto resolution = yaml::readNumbers(cam0, "resolution", where, 2);
  camera.width = static_cast<int>(resolution[0]);
  camera.height = static_cast<int>(resolution[1]);

  if (!cam0["distortion_model"]) throw CalibrationError(where + ": missing distortion_model");
  const std::string model = cam0["distortion_model"].as<std::string>();
  const auto d = yaml::readNumbers(cam0, "distortion_coeffs", where, 4);
  if (model == "radtan") {
    camera.model = "pinhole_radtan";
    camera.D = {d[0], d[1], d[2], d[3], 0.0};
  } else if (model == "equidistant") {
    camera.model = "kannala_brandt4";
    camera.D = d;
  } else {
    throw CalibrationError(where + ": unsupported distortion_model '" + model + "'");
  }
  camera.source = "kalibr";
  validate(camera, where);

  Rig rig;
  rig.cameras[camera_name] = camera;
  if (cam0["T_cam_imu"]) {
    ImuCalibration imu;
    imu.T_cam_imu = yaml::toMatrix<4, 4>(yaml::readNumbers(cam0, "T_cam_imu", where, 16));
    if (cam0["timeshift_cam_imu"]) imu.time_offset_s = yaml::readNumber(cam0, "timeshift_cam_imu", where);
    imu.source = "kalibr";
    rig.imu = imu;
  }
  return rig;
}

Rig parseKalibrImu(const std::string& yaml_text) {
  const YAML::Node root = loadYaml(yaml_text, "Kalibr IMU");
  const std::string where = "Kalibr IMU";
  ImuNoise noise;
  noise.acc_noise = yaml::readNumber(root, "accelerometer_noise_density", where);
  noise.acc_walk = yaml::readNumber(root, "accelerometer_random_walk", where);
  noise.gyro_noise = yaml::readNumber(root, "gyroscope_noise_density", where);
  noise.gyro_walk = yaml::readNumber(root, "gyroscope_random_walk", where);
  noise.rate_hz = yaml::readNumber(root, "update_rate", where);

  Rig rig;
  rig.imu = ImuCalibration{};
  rig.imu->noise = noise;
  rig.imu->source = "kalibr";
  return rig;
}

}  // namespace

std::string toString(CalibrationFormat format) {
  switch (format) {
    case CalibrationFormat::Native: return "rig.yaml";
    case CalibrationFormat::Ros: return "ROS camera_info";
    case CalibrationFormat::OpenCv: return "OpenCV FileStorage";
    case CalibrationFormat::Kalibr: return "Kalibr camchain";
    case CalibrationFormat::KalibrImu: return "Kalibr IMU";
    case CalibrationFormat::Unknown: break;
  }
  return "unknown";
}

std::string readTextFile(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) throw CalibrationError("cannot open " + path);
  std::ostringstream text;
  text << file.rdbuf();
  return text.str();
}

CalibrationFormat detectCalibrationFormat(const std::string& path) {
  const std::string text = readTextFile(path);
  if (text.rfind("%YAML:", 0) == 0) return CalibrationFormat::OpenCv;
  try {
    const YAML::Node root = YAML::Load(text);
    if (!root.IsMap()) return CalibrationFormat::Unknown;
    if (root["cameras"]) return CalibrationFormat::Native;
    if (root["camera_matrix"] && root["distortion_model"]) return CalibrationFormat::Ros;
    if (root["cam0"]) return CalibrationFormat::Kalibr;
    if (root["accelerometer_noise_density"]) return CalibrationFormat::KalibrImu;
  } catch (const YAML::Exception&) {
  }
  return CalibrationFormat::Unknown;
}

Rig importRos(const std::string& yaml_text, const std::string& camera) {
  return guarded("ROS camera_info", [&] { return parseRos(yaml_text, camera); });
}

Rig importKalibr(const std::string& yaml_text, const std::string& camera) {
  return guarded("Kalibr camchain", [&] { return parseKalibr(yaml_text, camera); });
}

Rig importKalibrImu(const std::string& yaml_text) {
  return guarded("Kalibr IMU", [&] { return parseKalibrImu(yaml_text); });
}

Rig importCalibrationFile(const std::string& path, const std::string& camera) {
  switch (detectCalibrationFormat(path)) {
    case CalibrationFormat::Native: return loadRig(path);
    case CalibrationFormat::Ros: return importRos(readTextFile(path), camera);
    case CalibrationFormat::Kalibr: return importKalibr(readTextFile(path), camera);
    case CalibrationFormat::KalibrImu: return importKalibrImu(readTextFile(path));
    case CalibrationFormat::OpenCv:
      throw CalibrationError(path + " is an OpenCV FileStorage file; import it with anchora_calib");
    case CalibrationFormat::Unknown: break;
  }
  throw CalibrationError(path + ": unrecognized calibration format");
}

std::string exportRos(const CameraCalibration& camera, const std::string& camera_name) {
  const Eigen::Matrix3d R = camera.R.value_or(Eigen::Matrix3d::Identity());
  Eigen::Matrix<double, 3, 4> P;
  if (camera.P) {
    P = *camera.P;
  } else {
    P << camera.K[0], 0, camera.K[2], 0,  //
        0, camera.K[1], camera.K[3], 0,   //
        0, 0, 1, 0;
  }
  const std::vector<double> K = {camera.K[0], 0, camera.K[2], 0, camera.K[1], camera.K[3], 0, 0, 1};

  auto matrix = [](YAML::Emitter& out, const std::string& key, int rows, int cols,
                   const std::vector<double>& data) {
    out << YAML::Key << key << YAML::Value << YAML::BeginMap;
    out << YAML::Key << "rows" << YAML::Value << rows;
    out << YAML::Key << "cols" << YAML::Value << cols;
    yaml::emitNumbers(out, "data", data);
    out << YAML::EndMap;
  };

  YAML::Emitter out;
  out.SetDoublePrecision(15);
  out << YAML::BeginMap;
  out << YAML::Key << "image_width" << YAML::Value << camera.width;
  out << YAML::Key << "image_height" << YAML::Value << camera.height;
  out << YAML::Key << "camera_name" << YAML::Value << camera_name;
  matrix(out, "camera_matrix", 3, 3, K);
  out << YAML::Key << "distortion_model" << YAML::Value << rosModelName(camera.model);
  matrix(out, "distortion_coefficients", 1, static_cast<int>(camera.D.size()), camera.D);
  matrix(out, "rectification_matrix", 3, 3, yaml::fromMatrix(R));
  matrix(out, "projection_matrix", 3, 4, yaml::fromMatrix(P));
  out << YAML::EndMap;
  return std::string(out.c_str()) + "\n";
}

}  // namespace anchora
