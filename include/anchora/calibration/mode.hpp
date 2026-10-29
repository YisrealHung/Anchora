// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "anchora/calibration/rig.hpp"
#include "anchora/calibration/sanity.hpp"

#include <optional>
#include <ostream>
#include <string>
#include <vector>

namespace anchora {

enum class Mode { Mono, Rgbd, MonoImu, RgbdImu };
// Raw: images straight from the sensor (use K + D).
// Rectified: images already undistorted by a driver (use P, zero distortion).
enum class ImageType { Raw, Rectified };

Mode parseMode(const std::string& text);
std::string toString(Mode mode);
ImageType parseImageType(const std::string& text);
std::string toString(ImageType type);

struct ResolveOptions {
  Mode mode = Mode::Mono;
  ImageType image_type = ImageType::Raw;
  std::string camera = "color";
  // Resolution delivered by the sensor at runtime; 0 skips the check.
  int runtime_width = 0;
  int runtime_height = 0;
  // Accept a different runtime resolution as a pure resize of the calibrated one.
  bool allow_rescale = false;
};

struct UsageReport {
  std::vector<std::string> used;
  std::vector<std::string> ignored;
  std::vector<std::string> notes;
  std::vector<Finding> checks;
};

struct ResolvedCalibration {
  CameraModelPtr camera;
  double readout_s = 0.0;  // rolling shutter readout of the selected camera (0 = none)
  std::optional<DepthCalibration> depth;
  // Set when the depth comes from a separate camera that Anchora has to align.
  CameraModelPtr depth_camera;
  std::optional<ImuCalibration> imu;
  UsageReport report;
};

// Picks the fields `options.mode` needs from the rig. Throws CalibrationError listing
// every missing field together with the command that provides it.
ResolvedCalibration resolveCalibration(const Rig& rig, const ResolveOptions& options);

void printUsageReport(std::ostream& out, const Rig& rig, const ResolveOptions& options,
                      const ResolvedCalibration& resolved);

}  // namespace anchora
