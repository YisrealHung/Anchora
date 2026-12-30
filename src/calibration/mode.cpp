// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/calibration/mode.hpp"

#include "anchora/calibration/rig_io.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>

namespace anchora {

namespace {

bool needsDepth(Mode mode) { return mode == Mode::Rgbd || mode == Mode::RgbdImu; }
bool needsImu(Mode mode) { return mode == Mode::MonoImu || mode == Mode::RgbdImu; }

std::string resolution(int width, int height) { return std::to_string(width) + "x" + std::to_string(height); }

}  // namespace

Mode parseMode(const std::string& text) {
  if (text == "mono") return Mode::Mono;
  if (text == "rgbd") return Mode::Rgbd;
  if (text == "mono_imu") return Mode::MonoImu;
  if (text == "rgbd_imu") return Mode::RgbdImu;
  throw CalibrationError("unknown mode '" + text + "' (expected mono, rgbd, mono_imu or rgbd_imu)");
}

std::string toString(Mode mode) {
  switch (mode) {
    case Mode::Mono: return "mono";
    case Mode::Rgbd: return "rgbd";
    case Mode::MonoImu: return "mono_imu";
    case Mode::RgbdImu: return "rgbd_imu";
  }
  return "?";
}

ImageType parseImageType(const std::string& text) {
  if (text == "raw") return ImageType::Raw;
  if (text == "rectified") return ImageType::Rectified;
  throw CalibrationError("unknown image_type '" + text + "' (expected raw or rectified)");
}

std::string toString(ImageType type) { return type == ImageType::Raw ? "raw" : "rectified"; }

ResolvedCalibration resolveCalibration(const Rig& rig, const ResolveOptions& options) {
  const std::string cam = "cameras." + options.camera;
  const std::string mode = toString(options.mode);

  // Collect every missing field first so the user can fix them in one go.
  std::vector<std::string> missing;
  const auto camera_it = rig.cameras.find(options.camera);
  const CameraCalibration* camera = camera_it == rig.cameras.end() ? nullptr : &camera_it->second;
  if (!camera) {
    missing.push_back(cam + " -> anchora_calib import ost.yaml -o rig.yaml, or anchora_calib calibrate");
  } else if (options.image_type == ImageType::Rectified && !camera->P) {
    missing.push_back(cam + ".P (needed for image_type rectified) -> import a calibration that has a "
                            "projection matrix, or use image_type raw");
  }
  if (needsDepth(options.mode) && !rig.depth) {
    missing.push_back("depth -> add a depth section (scale, range) or import the sensor's factory calibration");
  }
  if (needsImu(options.mode)) {
    if (!rig.imu || !rig.imu->noise) {
      missing.push_back("imu noise -> anchora_calib import imu.yaml (Kalibr IMU file) -o rig.yaml");
    }
    if (!rig.imu || !rig.imu->T_cam_imu) {
      missing.push_back("imu.T_cam_imu -> anchora_calib import camchain-imucam.yaml (Kalibr) -o rig.yaml");
    }
  }
  if (!missing.empty()) {
    std::ostringstream message;
    message << "mode " << mode << " needs fields that rig.yaml does not have:";
    for (const auto& m : missing) message << "\n  - " << m;
    throw CalibrationError(message.str());
  }

  ResolvedCalibration result;
  UsageReport& report = result.report;

  std::unique_ptr<CameraModel> model;
  try {
    if (options.image_type == ImageType::Raw) {
      model = camera->makeModel();
      report.used.push_back(cam + ".K, " + cam + ".D (" + camera->model + ", " +
                            resolution(camera->width, camera->height) + ")");
      if (camera->P) report.ignored.push_back(cam + ".P (image_type is raw)");
    } else {
      const auto& P = *camera->P;
      const Eigen::Vector4d k(P(0, 0), P(1, 1), P(0, 2), P(1, 2));
      model = makeCameraModel("pinhole_radtan", camera->width, camera->height, k, std::vector<double>(5, 0.0));
      report.used.push_back(cam + ".P (rectified, zero distortion, " +
                            resolution(camera->width, camera->height) + ")");
      report.ignored.push_back(cam + ".K, " + cam + ".D (image_type is rectified)");
    }
  } catch (const std::invalid_argument& e) {
    throw CalibrationError(cam + ": " + e.what());
  }

  if (options.runtime_width > 0 && options.runtime_height > 0 &&
      (options.runtime_width != camera->width || options.runtime_height != camera->height)) {
    const std::string calibrated = resolution(camera->width, camera->height);
    const std::string runtime = resolution(options.runtime_width, options.runtime_height);
    if (!options.allow_rescale) {
      throw CalibrationError("the sensor delivers " + runtime + " but " + cam + " was calibrated at " +
                             calibrated +
                             ". Calibrate at " + runtime +
                             ", or set allow_rescale if the camera only resizes (no cropping).");
    }
    const double aspect_calibrated = static_cast<double>(camera->width) / camera->height;
    const double aspect_runtime = static_cast<double>(options.runtime_width) / options.runtime_height;
    if (std::abs(aspect_calibrated / aspect_runtime - 1.0) > 0.01) {
      throw CalibrationError("cannot rescale " + calibrated + " to " + runtime +
                             ": the aspect ratio differs, so the camera crops. Calibrate at " + runtime + ".");
    }
    model = model->scaled(options.runtime_width, options.runtime_height);
    report.notes.push_back("intrinsics rescaled from " + calibrated + " to " + runtime + " (allow_rescale)");
  }

  for (const auto& entry : rig.cameras) {
    if (entry.first != options.camera) report.ignored.push_back("cameras." + entry.first + " (not selected)");
  }

  if (rig.depth) {
    if (needsDepth(options.mode)) {
      if (rig.depth->registered_to != options.camera) {
        // A separate depth camera: Anchora aligns the depth itself (docs/design/10_rgbd.md),
        // which needs that camera's intrinsics and its pose relative to the color camera.
        const auto depth_camera = rig.cameras.find(rig.depth->registered_to);
        if (depth_camera == rig.cameras.end() || !rig.depth->T_color_depth) {
          throw CalibrationError("depth is in camera '" + rig.depth->registered_to + "', not '" + options.camera +
                                 "': aligning it needs cameras." + rig.depth->registered_to +
                                 " and depth.T_color_depth in rig.yaml");
        }
        try {
          result.depth_camera = depth_camera->second.makeModel();
        } catch (const std::invalid_argument& e) {
          throw CalibrationError("cameras." + rig.depth->registered_to + ": " + e.what());
        }
        report.used.push_back("cameras." + rig.depth->registered_to + ", depth.T_color_depth (depth aligned by Anchora)");
        report.ignored.erase(std::remove(report.ignored.begin(), report.ignored.end(),
                                         "cameras." + rig.depth->registered_to + " (not selected)"),
                             report.ignored.end());
      }
      result.depth = rig.depth;
      std::ostringstream text;
      if (rig.depth->stereo()) {
        if (result.depth_camera) throw CalibrationError("depth.stereo_baseline: the pair must be that of " + cam);
        if (options.image_type == ImageType::Raw &&
            std::any_of(camera->D.begin(), camera->D.end(), [](double d) { return d != 0.0; })) {
          throw CalibrationError("depth.stereo_baseline needs rectified images: " + cam + ".D must be 0");
        }
        DepthCalibration& d = *result.depth;
        d.focal_px = model->fx();
        if (d.noise_a <= 0.0 && d.noise_b <= 0.0) {
          d.noise_a = 0.002;  // what is left of the calibration
          d.noise_b = d.disparity_noise_px / (d.focal_px * d.stereo_baseline_m);
        }
        text << "stereo (baseline " << d.stereo_baseline_m << " m, range " << d.min_range << "-" << d.max_range << " m)";
      } else {
      text << "depth (scale " << rig.depth->scale << ", range " << rig.depth->min_range << "-"
           << rig.depth->max_range << " m)";
      }
      report.used.push_back(text.str());
    } else {
      report.ignored.push_back("depth.* (mode " + mode + " does not use depth)");
    }
  }

  if (rig.imu) {
    if (needsImu(options.mode)) {
      result.imu = rig.imu;
      report.used.push_back("imu (noise, T_cam_imu, time offset " + std::to_string(rig.imu->time_offset_s) + " s)");
    } else {
      report.ignored.push_back("imu.* (mode " + mode + " does not use the IMU)");
    }
  }

  if (camera->readout_s > 0.0) {
    result.readout_s = camera->readout_s;
    report.used.push_back(cam + ".readout_s (rolling shutter " + std::to_string(camera->readout_s * 1000.0).substr(0, 5) +
                          " ms)");
  }
  report.checks = checkCamera(*model);
  result.camera = std::move(model);
  return result;
}

void printUsageReport(std::ostream& out, const Rig& rig, const ResolveOptions& options,
                      const ResolvedCalibration& resolved) {
  out << "[calib] rig: " << (rig.name.empty() ? "(unnamed)" : rig.name) << "   mode: " << toString(options.mode)
      << "   image_type: " << toString(options.image_type) << "\n";
  for (const auto& line : resolved.report.used) out << "[calib] + used     " << line << "\n";
  for (const auto& line : resolved.report.ignored) out << "[calib] - ignored  " << line << "\n";
  for (const auto& line : resolved.report.notes) out << "[calib] * note     " << line << "\n";
  for (const auto& finding : resolved.report.checks) {
    const char* marker = finding.severity == Severity::Info ? "+" : finding.severity == Severity::Warning ? "!" : "x";
    out << "[calib] " << marker << " check    " << toString(finding.severity) << ": " << finding.message << "\n";
  }
}

}  // namespace anchora
