// Copyright 2026 MyVO contributors. SPDX-License-Identifier: Apache-2.0
// Opening image sources and the camera model from command line options; shared by
// the tools that process sequences (myvo_track, myvo_run).
#pragma once

#include "app_common.hpp"

#include "myvo/calibration/mode.hpp"
#include "myvo/calibration/rig_io.hpp"
#include "myvo/io/euroc_source.hpp"
#include "myvo/io/tum_source.hpp"
#include "myvo/io/webcam_source.hpp"

#include <iostream>
#include <memory>

namespace myvo::app {

constexpr const char* kSourceUsage = R"(Sources:
  --camera N              webcam index (--width 640 --height 480 --fps 30)
  --euroc DIR             EuRoC dataset or myvo_record folder (--cam cam0)
  --tum DIR               TUM RGB-D sequence (color images listed in rgb.txt)
)";

inline bool hasSource(const Args& args) { return args.has("camera") || args.has("euroc") || args.has("tum"); }

inline std::unique_ptr<ImageSource> openSource(const Args& args) {
  if (args.has("tum")) {
    auto tum = std::make_unique<TumSource>(args.get("tum"));
    std::cout << "TUM sequence " << args.get("tum") << ": " << tum->size() << " frames\n";
    return tum;
  }
  if (args.has("euroc")) {
    auto euroc = std::make_unique<EurocSource>(args.get("euroc"), args.get("cam", "cam0"));
    std::cout << "sequence " << args.get("euroc") << ": " << euroc->size() << " frames\n";
    return euroc;
  }
  WebcamOptions options;
  options.index = args.getInt("camera", 0);
  options.width = args.getInt("width", 640);
  options.height = args.getInt("height", 480);
  options.fps = args.getDouble("fps", 30.0);
  auto webcam = std::make_unique<WebcamSource>(options);
  if (!webcam->isOpened()) throw std::runtime_error("cannot open camera " + std::to_string(options.index));
  for (const auto& w : webcam->warnings()) std::cout << "warning: " << w << "\n";
  return webcam;
}

// Resolves --rig for monocular use at the source's resolution and prints the usage report.
// `readout_s` (optional) receives the camera's rolling shutter readout time.
inline CameraModelPtr loadCamera(const Args& args, const ImageSource& source, double* readout_s = nullptr) {
  const Rig rig = loadRig(args.require("rig"));
  ResolveOptions options;
  options.camera = args.get("camera-name", "color");
  options.runtime_width = source.width();
  options.runtime_height = source.height();
  options.allow_rescale = args.has("allow-rescale");
  const ResolvedCalibration resolved = resolveCalibration(rig, options);
  printUsageReport(std::cout, rig, options, resolved);
  if (readout_s) *readout_s = resolved.readout_s;
  return resolved.camera;
}

}  // namespace myvo::app
