// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
// Opening image sources and the camera model from command line options; shared by
// the tools that process sequences (anchora_track, anchora_run).
#pragma once

#include "app_common.hpp"

#include "anchora/calibration/mode.hpp"
#include "anchora/calibration/rig_io.hpp"
#include "anchora/io/euroc_source.hpp"
#include "anchora/io/tum_source.hpp"
#include "anchora/io/webcam_source.hpp"
#ifdef ANCHORA_HAS_ORBBEC
#include "anchora/io/orbbec_source.hpp"
#endif

#include <iostream>
#include <memory>

namespace anchora::app {

constexpr const char* kSourceUsage = R"(Sources:
  --orbbec                live Orbbec RGB-D camera (--width 640 --height 480 --fps 30)
  --camera N              webcam index (--width 640 --height 480 --fps 30)
  --euroc DIR             EuRoC dataset or anchora_record folder (--cam cam0)
  --tum DIR               TUM RGB-D sequence (color from rgb.txt, depth from depth.txt)
)";

inline bool hasSource(const Args& args) {
  return args.has("orbbec") || args.has("camera") || args.has("euroc") || args.has("tum");
}

// `with_depth` loads the depth stream where the source has one (Orbbec, TUM), `stereo` the right images instead (TUM).
inline std::unique_ptr<ImageSource> openSource(const Args& args, bool with_depth = false, bool stereo = false) {
  if (stereo && !args.has("tum")) throw std::runtime_error("a stereo pair (depth.stereo_baseline) needs --tum or --rig-dir");
  if (args.has("orbbec")) {
#ifdef ANCHORA_HAS_ORBBEC
    OrbbecOptions options;
    options.width = args.getInt("width", 640);
    options.height = args.getInt("height", 480);
    options.fps = args.getInt("fps", 30);
    options.align_depth_to_color = true;
    auto ob = std::make_unique<OrbbecSource>(options);
    std::cout << "Orbbec " << ob->deviceName() << " (SN " << ob->serialNumber() << ", FW " << ob->firmwareVersion()
              << "): " << ob->width() << "x" << ob->height() << ", depth scale " << ob->depthScaleMeters()
              << " m/unit, aligned=" << (ob->alignedToColor() ? "yes" : "no") << "\n";
    return ob;
#else
    throw std::runtime_error("built without Orbbec support (reconfigure with -DANCHORA_WITH_ORBBEC=ON)");
#endif
  }
  if (args.has("tum")) {
    auto tum = std::make_unique<TumSource>(args.get("tum"), with_depth, stereo ? 0.005 : 0.02, stereo);
    std::cout << "TUM sequence " << args.get("tum") << ": " << tum->size() << " frames";
    if (with_depth) std::cout << ", " << tum->framesWithDepth() << (stereo ? " with a right image" : " with depth");
    std::cout << "\n";
    return tum;
  }
  if (with_depth) throw std::runtime_error("depth input requires --orbbec or --tum");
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

// Resolves --rig for `mode` at the source's resolution and prints the usage report.
inline ResolvedCalibration loadCalibration(const Args& args, const ImageSource& source, Mode mode) {
  const Rig rig = loadRig(args.require("rig"));
  ResolveOptions options;
  options.mode = mode;
  options.camera = args.get("camera-name", "color");
  options.runtime_width = source.width();
  options.runtime_height = source.height();
  options.allow_rescale = args.has("allow-rescale");
  ResolvedCalibration resolved = resolveCalibration(rig, options);
  printUsageReport(std::cout, rig, options, resolved);
  return resolved;
}

// Monocular camera model; `readout_s` (optional) receives the rolling shutter readout time.
inline CameraModelPtr loadCamera(const Args& args, const ImageSource& source, double* readout_s = nullptr) {
  const ResolvedCalibration resolved = loadCalibration(args, source, Mode::Mono);
  if (readout_s) *readout_s = resolved.readout_s;
  return resolved.camera;
}

}  // namespace anchora::app
