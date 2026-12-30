// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/calibration/rig_io.hpp"

#include "anchora/calibration/importers.hpp"
#include "yaml_helpers.hpp"

#include <yaml-cpp/yaml.h>

#include <fstream>

namespace anchora {

namespace {

DepthCalibration parseDepth(const YAML::Node& node, const std::string& where) {
  DepthCalibration depth;
  if (node["registered_to"]) depth.registered_to = node["registered_to"].as<std::string>();
  if (node["stereo_baseline"]) {
    depth.stereo_baseline_m = yaml::readNumber(node, "stereo_baseline", where);
    if (node["disparity_noise_px"]) depth.disparity_noise_px = yaml::readNumber(node, "disparity_noise_px", where);
    if (depth.stereo_baseline_m <= 0.0 || depth.disparity_noise_px <= 0.0) {
      throw CalibrationError(where + ": stereo_baseline and disparity_noise_px must be > 0");
    }
  }
  if (!depth.stereo() || node["scale"]) depth.scale = yaml::readNumber(node, "scale", where);
  if (node["range"]) {
    const auto range = yaml::readNumbers(node, "range", where, 2);
    depth.min_range = range[0];
    depth.max_range = range[1];
  }
  if (const YAML::Node noise = node["noise"]) {
    depth.noise_a = yaml::readNumber(noise, "a", where + ".noise");
    depth.noise_b = yaml::readNumber(noise, "b", where + ".noise");
  }
  if (node["T_color_depth"]) {
    depth.T_color_depth = yaml::toMatrix<4, 4>(yaml::readNumbers(node, "T_color_depth", where, 16));
  }
  if (node["source"]) depth.source = node["source"].as<std::string>();
  if (depth.scale <= 0 || depth.min_range < 0 || depth.max_range <= depth.min_range) {
    throw CalibrationError(where + ": scale must be > 0 and range must satisfy 0 <= min < max");
  }
  return depth;
}

CameraCalibration parseCamera(const YAML::Node& node, const std::string& name) {
  const std::string where = "cameras." + name;
  CameraCalibration camera;
  camera.model = node["model"] ? node["model"].as<std::string>() : "pinhole_radtan";
  const auto resolution = yaml::readNumbers(node, "resolution", where, 2);
  camera.width = static_cast<int>(resolution[0]);
  camera.height = static_cast<int>(resolution[1]);
  const auto k = yaml::readNumbers(node, "K", where, 4);
  camera.K = Eigen::Vector4d(k[0], k[1], k[2], k[3]);
  camera.D = yaml::readNumbers(node, "D", where, -1);
  if (node["P"]) camera.P = yaml::toMatrix<3, 4>(yaml::readNumbers(node, "P", where, 12));
  if (node["R"]) camera.R = yaml::toMatrix<3, 3>(yaml::readNumbers(node, "R", where, 9));
  if (node["rolling_shutter"]) camera.rolling_shutter = node["rolling_shutter"].as<bool>();
  if (node["readout_s"]) camera.readout_s = yaml::readNumber(node, "readout_s", where);
  if (camera.readout_s < 0.0 || camera.readout_s > 0.2) throw CalibrationError(where + ": readout_s must be in [0, 0.2]");
  if (node["T_rig_cam"]) camera.T_rig_cam = yaml::toMatrix<4, 4>(yaml::readNumbers(node, "T_rig_cam", where, 16));
  if (node["depth"]) {
    camera.depth = parseDepth(node["depth"], where + ".depth");
    if (!node["depth"]["registered_to"]) camera.depth->registered_to = name;
  }
  if (node["source"]) camera.source = node["source"].as<std::string>();
  try {
    camera.makeModel();
  } catch (const std::invalid_argument& e) {
    throw CalibrationError(where + ": " + e.what());
  }
  return camera;
}

ImuCalibration parseImu(const YAML::Node& node) {
  ImuCalibration imu;
  if (node["rate_hz"]) {
    ImuNoise noise;
    noise.rate_hz = yaml::readNumber(node, "rate_hz", "imu");
    noise.gyro_noise = yaml::readNumber(node, "gyro_noise", "imu");
    noise.gyro_walk = yaml::readNumber(node, "gyro_walk", "imu");
    noise.acc_noise = yaml::readNumber(node, "acc_noise", "imu");
    noise.acc_walk = yaml::readNumber(node, "acc_walk", "imu");
    imu.noise = noise;
  }
  if (node["T_cam_imu"]) {
    imu.T_cam_imu = yaml::toMatrix<4, 4>(yaml::readNumbers(node, "T_cam_imu", "imu", 16));
    if (node["time_offset_s"]) imu.time_offset_s = yaml::readNumber(node, "time_offset_s", "imu");
  }
  if (node["source"]) imu.source = node["source"].as<std::string>();
  return imu;
}

void emitDepth(YAML::Emitter& out, const DepthCalibration& d) {
  out << YAML::Key << "depth" << YAML::Value << YAML::BeginMap;
  out << YAML::Key << "registered_to" << YAML::Value << d.registered_to;
  if (d.stereo()) {
    out << YAML::Key << "stereo_baseline" << YAML::Value << d.stereo_baseline_m;
    out << YAML::Key << "disparity_noise_px" << YAML::Value << d.disparity_noise_px;
  } else {
    out << YAML::Key << "scale" << YAML::Value << d.scale;
  }
  yaml::emitNumbers(out, "range", {d.min_range, d.max_range});
  out << YAML::Key << "noise" << YAML::Value << YAML::Flow << YAML::BeginMap;
  out << YAML::Key << "a" << YAML::Value << d.noise_a << YAML::Key << "b" << YAML::Value << d.noise_b;
  out << YAML::EndMap;
  if (d.T_color_depth) yaml::emitNumbers(out, "T_color_depth", yaml::fromMatrix(*d.T_color_depth));
  out << YAML::Key << "source" << YAML::Value << d.source;
  out << YAML::EndMap;
}

}  // namespace

Rig parseRig(const std::string& yaml_text) {
  YAML::Node root;
  try {
    root = YAML::Load(yaml_text);
  } catch (const YAML::Exception& e) {
    throw CalibrationError(std::string("rig.yaml is not valid YAML: ") + e.what());
  }
  if (!root.IsMap() || !root["cameras"]) {
    throw CalibrationError("rig.yaml: missing 'cameras' section");
  }

  Rig rig;
  try {
    rig.version = root["version"] ? root["version"].as<int>() : 1;
    if (rig.version != 1) throw CalibrationError("rig.yaml: unsupported version " + std::to_string(rig.version));
    if (root["rig_name"]) rig.name = root["rig_name"].as<std::string>();
    for (const auto& entry : root["cameras"]) {
      const std::string name = entry.first.as<std::string>();
      rig.cameras[name] = parseCamera(entry.second, name);
    }
    if (root["rgbd_cameras"]) {
      rig.rgbd_cameras = root["rgbd_cameras"].as<std::vector<std::string>>();
      for (const std::string& name : rig.rgbd_cameras) {
        if (!rig.cameras.count(name)) throw CalibrationError("rgbd_cameras: there is no cameras." + name);
      }
    }
    if (root["depth"]) rig.depth = parseDepth(root["depth"], "depth");
    if (root["imu"]) rig.imu = parseImu(root["imu"]);
  } catch (const YAML::Exception& e) {
    throw CalibrationError(std::string("rig.yaml: ") + e.what());
  }
  return rig;
}

Rig loadRig(const std::string& path) { return parseRig(readTextFile(path)); }

std::string emitRig(const Rig& rig) {
  YAML::Emitter out;
  out.SetDoublePrecision(15);
  out << YAML::Comment("Anchora rig calibration, see docs/design/02_calibration.md");
  out << YAML::BeginMap;
  out << YAML::Key << "version" << YAML::Value << rig.version;
  out << YAML::Key << "rig_name" << YAML::Value << rig.name;

  out << YAML::Key << "cameras" << YAML::Value << YAML::BeginMap;
  for (const auto& [name, camera] : rig.cameras) {
    out << YAML::Key << name << YAML::Value << YAML::BeginMap;
    out << YAML::Key << "model" << YAML::Value << camera.model;
    yaml::emitNumbers(out, "resolution", {static_cast<double>(camera.width), static_cast<double>(camera.height)});
    yaml::emitNumbers(out, "K", {camera.K[0], camera.K[1], camera.K[2], camera.K[3]});
    yaml::emitNumbers(out, "D", camera.D);
    if (camera.P) yaml::emitNumbers(out, "P", yaml::fromMatrix(*camera.P));
    if (camera.R) yaml::emitNumbers(out, "R", yaml::fromMatrix(*camera.R));
    out << YAML::Key << "rolling_shutter" << YAML::Value << camera.rolling_shutter;
    if (camera.readout_s > 0.0) out << YAML::Key << "readout_s" << YAML::Value << camera.readout_s;
    if (camera.T_rig_cam) yaml::emitNumbers(out, "T_rig_cam", yaml::fromMatrix(*camera.T_rig_cam));
    if (camera.depth) emitDepth(out, *camera.depth);
    out << YAML::Key << "source" << YAML::Value << camera.source;
    out << YAML::EndMap;
  }
  out << YAML::EndMap;

  if (!rig.rgbd_cameras.empty()) {
    out << YAML::Key << "rgbd_cameras" << YAML::Value << YAML::Flow << rig.rgbd_cameras;
  }
  if (rig.depth) emitDepth(out, *rig.depth);

  if (rig.imu) {
    const ImuCalibration& imu = *rig.imu;
    out << YAML::Key << "imu" << YAML::Value << YAML::BeginMap;
    if (imu.noise) {
      out << YAML::Key << "rate_hz" << YAML::Value << imu.noise->rate_hz;
      out << YAML::Key << "gyro_noise" << YAML::Value << imu.noise->gyro_noise;
      out << YAML::Key << "gyro_walk" << YAML::Value << imu.noise->gyro_walk;
      out << YAML::Key << "acc_noise" << YAML::Value << imu.noise->acc_noise;
      out << YAML::Key << "acc_walk" << YAML::Value << imu.noise->acc_walk;
    }
    if (imu.T_cam_imu) {
      yaml::emitNumbers(out, "T_cam_imu", yaml::fromMatrix(*imu.T_cam_imu));
      out << YAML::Key << "time_offset_s" << YAML::Value << imu.time_offset_s;
    }
    out << YAML::Key << "source" << YAML::Value << imu.source;
    out << YAML::EndMap;
  }
  out << YAML::EndMap;
  return std::string(out.c_str()) + "\n";
}

void saveRig(const Rig& rig, const std::string& path) {
  std::ofstream file(path, std::ios::binary);
  if (!file) throw CalibrationError("cannot write " + path);
  file << emitRig(rig);
}

}  // namespace anchora
