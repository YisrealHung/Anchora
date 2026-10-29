// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
// anchora_calib: import, create, check and export camera calibrations (rig.yaml).
// See docs/design/02_calibration.md.
#include "app_common.hpp"

#include "anchora/calibration/board.hpp"
#include "anchora/calibration/calibrator.hpp"
#include "anchora/calibration/importers.hpp"
#include "anchora/calibration/mode.hpp"
#include "anchora/calibration/opencv_import.hpp"
#include "anchora/calibration/rig_io.hpp"
#include "anchora/calibration/sanity.hpp"
#include "anchora/calibration/rgbd_check.hpp"
#include "anchora/calibration/validator.hpp"
#include "anchora/depth/depth_image.hpp"
#include "anchora/io/tum_source.hpp"
#include "anchora/io/webcam_source.hpp"

#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>

namespace fs = std::filesystem;
using namespace anchora;
using app::Args;

namespace {

constexpr const char* kUsage = R"(anchora_calib <command> [options]

Commands:
  import FILE... -o rig.yaml [--camera-name color] [--name RIG]
      Merge calibrations into rig.yaml. Detects ROS camera_info (ost.yaml),
      OpenCV FileStorage, Kalibr camchain / imu.yaml and rig.yaml by content.

  board --board board.yaml [-o board.png] [--pps 120] [--margin 60]
      Render a printable board. Writes a default ChArUco config if board.yaml is missing.

  calibrate --board board.yaml -o rig.yaml (--camera N | --images DIR)
            [--model pinhole_radtan|pinhole_rational|kannala_brandt4]
            [--width 640 --height 480 --fps 30] [--min-views 15]
            [--camera-name color] [--ros-out ost.yaml] [--save-images DIR]
      Live keys: SPACE capture, A toggle auto-capture, C calibrate, Q quit.

  validate --rig rig.yaml --board board.yaml (--camera N | --images DIR)
           [--camera-name color] [--width W --height H] [--allow-rescale]
      Check intrinsics on board views they were not estimated from.
      Live keys: A toggle auto-capture, SPACE capture, Q finish.

  report --rig rig.yaml [--mode mono|rgbd|mono_imu|rgbd_imu] [--image-type raw|rectified]
         [--width W --height H] [--allow-rescale] [--camera-name color]
      Print which calibration fields a mode uses, ignores or misses.

  export-ros --rig rig.yaml -o ost.yaml [--camera-name color]

  validate-rgbd --rig rig.yaml --board board.yaml --tum DIR [--every N] [--camera-name color]
                [--board-margin M]   white border around the squares in meters, if known
      Check the depth calibration against the board seen in the color images: depth scale,
      bias and noise against the board plane, and the depth-to-color pixel offset.
      Write a camera as ROS camera_info YAML.
)";

void printFindings(const std::vector<Finding>& findings) {
  for (const auto& f : findings) {
    const char* marker = f.severity == Severity::Info ? "+" : f.severity == Severity::Warning ? "!" : "x";
    std::cout << "  " << marker << " " << toString(f.severity) << ": " << f.message << "\n";
  }
}

void printCamera(const std::string& name, const CameraCalibration& camera) {
  std::cout << std::setprecision(10) << "cameras." << name << ": " << camera.model << " " << camera.width << "x"
            << camera.height << "\n  K = [" << camera.K[0] << ", " << camera.K[1] << ", " << camera.K[2] << ", "
            << camera.K[3] << "]\n  D = [";
  for (size_t i = 0; i < camera.D.size(); ++i) std::cout << (i ? ", " : "") << camera.D[i];
  std::cout << "]\n";
}

Rig loadOrEmpty(const std::string& path) { return fs::exists(path) ? loadRig(path) : Rig{}; }

double nowSeconds() { return static_cast<double>(monotonicNowNs()) * 1e-9; }

int cmdImport(const Args& args) {
  args.allowOnly({"out", "camera-name", "name"});
  if (args.positional().empty()) throw std::runtime_error("import: give at least one calibration file");
  const std::string out = args.require("out");
  const std::string camera = args.get("camera-name", "color");

  Rig rig = loadOrEmpty(out);
  for (const auto& file : args.positional()) {
    const CalibrationFormat format = detectCalibrationFormat(file);
    const Rig part = importAnyCalibration(file, camera);
    std::cout << "imported " << file << " (" << toString(format) << "):";
    for (const auto& entry : part.cameras) std::cout << " cameras." << entry.first;
    if (part.depth) std::cout << " depth";
    if (part.imu && part.imu->noise) std::cout << " imu.noise";
    if (part.imu && part.imu->T_cam_imu) std::cout << " imu.T_cam_imu";
    std::cout << "\n";
    rig.merge(part);
  }
  if (args.has("name")) rig.name = args.get("name");
  saveRig(rig, out);
  std::cout << "wrote " << out << "\n";

  for (const auto& [name, camera_calibration] : rig.cameras) {
    printCamera(name, camera_calibration);
    printFindings(checkCamera(*camera_calibration.makeModel()));
  }
  return 0;
}

int cmdBoard(const Args& args) {
  args.allowOnly({"board", "out", "pps", "margin"});
  const std::string board_path = args.require("board");
  if (!fs::exists(board_path)) {
    saveBoardConfig(BoardConfig{}, board_path);
    std::cout << "wrote default ChArUco config to " << board_path << "\n";
  }
  const BoardDetector detector(loadBoardConfig(board_path));
  const std::string out = args.get("out", "board.png");
  const cv::Mat image = detector.render(args.getInt("pps", 120), args.getInt("margin", 60));
  if (!cv::imwrite(out, image)) throw std::runtime_error("cannot write " + out);
  std::cout << "wrote " << out << " (" << image.cols << "x" << image.rows << " px)\n"
            << "Print it at 100% scale on flat, rigid material, measure one square in meters and\n"
            << "update square_size (and marker_size) in " << board_path << ".\n";
  return 0;
}

// Collects board views either from a directory or interactively from a webcam.
// Returns the views and the image size.
std::vector<BoardObservation> collectViews(const Args& args, const BoardDetector& detector, cv::Size* size,
                                           int min_views, const std::string& title) {
  std::vector<BoardObservation> views;
  if (args.has("images")) {
    for (const auto& file : app::listImages(args.get("images"))) {
      const cv::Mat image = cv::imread(file, cv::IMREAD_UNCHANGED);
      if (image.empty()) throw std::runtime_error("cannot read " + file);
      if (size->area() == 0) *size = image.size();
      if (image.size() != *size) throw std::runtime_error(file + " has a different resolution");
      BoardObservation observation;
      if (detector.detect(image, &observation)) {
        views.push_back(observation);
      } else {
        std::cout << "  no board: " << file << "\n";
      }
    }
    std::cout << views.size() << " views with a board\n";
    return views;
  }

  WebcamOptions options;
  options.index = args.getInt("camera", 0);
  options.width = args.getInt("width", 640);
  options.height = args.getInt("height", 480);
  options.fps = args.getDouble("fps", 30.0);
  WebcamSource source(options);
  if (!source.isOpened()) throw std::runtime_error("cannot open camera " + std::to_string(options.index));
  for (const auto& w : source.warnings()) std::cout << "warning: " << w << "\n";
  *size = cv::Size(source.width(), source.height());
  std::cout << "camera " << options.index << " via " << source.backend() << ", " << size->width << "x"
            << size->height << "\n";

  const std::string save_dir = args.get("save-images");
  if (!save_dir.empty()) fs::create_directories(save_dir);

  app::CaptureGate gate(*size);
  bool auto_capture = true;
  ImageFrame frame;
  while (source.next(&frame)) {
    BoardObservation observation;
    const bool found = detector.detect(frame.image, &observation);
    const double now = nowSeconds();
    bool capture = found && auto_capture && gate.shouldCapture(observation, now);

    cv::Mat canvas = app::toBgr(frame.image);
    cv::Mat cells;
    boardCoverage(views, *size, 8, 6, &cells);
    app::drawCoverage(canvas, cells);
    if (found) app::drawObservation(canvas, observation, {0, 255, 255});
    app::drawText(canvas, title + "  views: " + std::to_string(views.size()) + "/" + std::to_string(min_views) +
                              "  auto: " + (auto_capture ? "on" : "off"),
                  0);
    app::drawText(canvas, "SPACE capture  A auto  C done  Q quit", 1, {200, 200, 200});
    cv::imshow("anchora_calib", canvas);

    const int key = cv::waitKey(1) & 0xFF;
    if (key == 'q' || key == 27) {
      cv::destroyAllWindows();
      return {};
    }
    if (key == 'a') auto_capture = !auto_capture;
    if (key == ' ' && found) {
      capture = true;
      gate.markCaptured(observation, now);
    }
    if (key == 'c') break;
    if (capture) {
      views.push_back(observation);
      if (!save_dir.empty()) {
        cv::imwrite((fs::path(save_dir) / (std::to_string(frame.timestamp_ns) + ".png")).string(), frame.image);
      }
      std::cout << "  captured view " << views.size() << " (" << observation.image.size() << " corners)\n";
    }
  }
  cv::destroyAllWindows();
  return views;
}

int cmdCalibrate(const Args& args) {
  args.allowOnly({"board", "out", "camera", "images", "model", "width", "height", "fps", "min-views",
                  "camera-name", "ros-out", "save-images"});
  const BoardDetector detector(loadBoardConfig(args.require("board")));
  const std::string out = args.require("out");
  const std::string model = args.get("model", "pinhole_radtan");
  const std::string camera_name = args.get("camera-name", "color");
  const int min_views = args.getInt("min-views", 15);

  cv::Size size;
  const auto views = collectViews(args, detector, &size, min_views, "calibrate");
  if (views.empty()) {
    std::cout << "cancelled\n";
    return 1;
  }
  if (static_cast<int>(views.size()) < min_views) {
    std::cout << "warning: " << views.size() << " views is below --min-views " << min_views << "\n";
  }

  const CalibrationResult result = calibrateFromViews(views, size, model);
  printCamera(camera_name, result.camera);
  std::cout << std::fixed << std::setprecision(3) << "RMS reprojection error: " << result.rms_px << " px over "
            << views.size() << " views, coverage " << std::setprecision(0) << result.coverage * 100 << "%\n";
  for (const auto& w : result.warnings) std::cout << "warning: " << w << "\n";
  printFindings(checkCamera(*result.camera.makeModel()));

  Rig rig = loadOrEmpty(out);
  rig.cameras[camera_name] = result.camera;
  saveRig(rig, out);
  std::cout << "wrote " << out << "\n";

  if (args.has("ros-out")) {
    std::ofstream ros(args.get("ros-out"), std::ios::binary);
    ros << exportRos(result.camera, camera_name);
    std::cout << "wrote " << args.get("ros-out") << "\n";
  }
  std::cout << "Next: check the result on new views with  anchora_calib validate --rig " << out << " --board ...\n";
  return 0;
}

int cmdValidate(const Args& args) {
  args.allowOnly({"rig", "board", "camera", "images", "camera-name", "width", "height", "fps", "allow-rescale"});
  const Rig rig = loadRig(args.require("rig"));
  const BoardDetector detector(loadBoardConfig(args.require("board")));

  ResolveOptions options;
  options.camera = args.get("camera-name", "color");
  options.allow_rescale = args.has("allow-rescale");

  cv::Size size;
  const std::vector<BoardObservation> views = collectViews(args, detector, &size, 10, "validate");
  options.runtime_width = size.width;
  options.runtime_height = size.height;
  const ResolvedCalibration resolved = resolveCalibration(rig, options);
  printUsageReport(std::cout, rig, options, resolved);

  std::vector<ViewValidation> results;
  for (size_t i = 0; i < views.size(); ++i) {
    results.push_back(validateView(*resolved.camera, views[i]));
    const auto& r = results.back();
    std::cout << std::fixed << std::setprecision(3) << "  view " << i << ": "
              << (r.ok ? "rms " + std::to_string(r.rms_px) + " px, max " + std::to_string(r.max_px) +
                             " px, distance " + std::to_string(r.distance_m) + " m"
                       : std::string("pose could not be solved"))
              << "\n";
  }
  const ValidationSummary summary = summarizeValidation(results, boardCoverage(views, size, 8, 6));
  std::cout << std::fixed << std::setprecision(3) << "\n"
            << toString(summary.verdict) << ": " << summary.views << " views, median RMS " << summary.median_rms_px
            << " px, worst " << summary.worst_rms_px << " px, coverage " << std::setprecision(0)
            << summary.coverage * 100 << "%\n";
  for (const auto& note : summary.notes) std::cout << "  - " << note << "\n";
  return summary.verdict == Verdict::Fail ? 2 : 0;
}

int cmdReport(const Args& args) {
  args.allowOnly({"rig", "mode", "image-type", "width", "height", "allow-rescale", "camera-name"});
  const Rig rig = loadRig(args.require("rig"));
  ResolveOptions options;
  options.mode = parseMode(args.get("mode", "mono"));
  options.image_type = parseImageType(args.get("image-type", "raw"));
  options.camera = args.get("camera-name", "color");
  options.runtime_width = args.getInt("width", 0);
  options.runtime_height = args.getInt("height", 0);
  options.allow_rescale = args.has("allow-rescale");
  try {
    const ResolvedCalibration resolved = resolveCalibration(rig, options);
    printUsageReport(std::cout, rig, options, resolved);
    return hasErrors(resolved.report.checks) ? 1 : 0;
  } catch (const CalibrationError& e) {
    std::cout << "[calib] x " << e.what() << "\n";
    return 1;
  }
}

int cmdValidateRgbd(const Args& args) {
  args.allowOnly({"rig", "board", "tum", "every", "camera-name", "board-margin"});
  const Rig rig = loadRig(args.require("rig"));
  const BoardConfig board = loadBoardConfig(args.require("board"));
  const BoardDetector detector(board);
  TumSource source(args.require("tum"), true);

  ResolveOptions options;
  options.mode = Mode::Rgbd;
  options.camera = args.get("camera-name", "color");
  options.runtime_width = source.width();
  options.runtime_height = source.height();
  const ResolvedCalibration resolved = resolveCalibration(rig, options);
  printUsageReport(std::cout, rig, options, resolved);
  const DepthSampler sampler(*resolved.depth);
  std::unique_ptr<DepthRegistration> registration;
  if (resolved.depth_camera) {
    const Eigen::Matrix4d& T = *resolved.depth->T_color_depth;
    registration = std::make_unique<DepthRegistration>(resolved.depth_camera, resolved.camera,
                                                       Pose{T.topLeftCorner<3, 3>(), T.topRightCorner<3, 1>()});
  }

  const int every = std::max(1, args.getInt("every", 10));
  std::vector<RgbdBoardCheck> checks;
  ImageFrame frame;
  for (int i = 0; source.next(&frame); ++i) {
    if (i % every != 0 || frame.depth.empty()) continue;
    BoardObservation observation;
    if (!detector.detect(frame.image, &observation)) continue;
    cv::Mat depth_m = depthToMeters(frame.depth, resolved.depth->scale);
    if (registration) depth_m = registration->apply(depth_m);
    const RgbdBoardCheck c =
        checkRgbdBoard(*resolved.camera, board, observation, depth_m, [&](double z) { return sampler.sigma(z); },
                       args.getDouble("board-margin", 0.0));
    if (!c.ok) continue;
    checks.push_back(c);
    std::cout << std::fixed << std::setprecision(3) << "  frame " << i << ": distance " << c.distance_m
              << " m, scale " << std::setprecision(4) << c.scale_ratio << ", bias " << std::setprecision(1)
              << c.bias_m * 1000 << " mm, noise " << c.noise_m * 1000 << " mm, offset ";
    if (c.offset_observable) {
      std::cout << "(" << c.offset.x << ", " << c.offset.y << ") px\n";
    } else {
      std::cout << "not observable\n";
    }
  }
  const RgbdCheckSummary summary = summarizeRgbdChecks(checks);
  std::cout << std::fixed << "\n" << summary.views << " views: depth scale ratio " << std::setprecision(4)
            << summary.scale_ratio << ", bias " << std::setprecision(1) << summary.bias_m * 1000 << " mm, noise "
            << summary.noise_m * 1000 << " mm";
  if (summary.offset_views > 0) {
    std::cout << ", offset (" << summary.offset.x << ", " << summary.offset.y << ") px over " << summary.offset_views
              << " views";
  }
  std::cout << "\n";
  for (const auto& f : summary.findings) std::cout << "  ! " << f << "\n";
  if (summary.findings.empty()) std::cout << "  depth calibration consistent with the color calibration\n";
  return summary.views > 0 && summary.findings.empty() ? 0 : 2;
}

int cmdExportRos(const Args& args) {
  args.allowOnly({"rig", "out", "camera-name"});
  const Rig rig = loadRig(args.require("rig"));
  const std::string camera_name = args.get("camera-name", "color");
  const auto it = rig.cameras.find(camera_name);
  if (it == rig.cameras.end()) throw std::runtime_error("rig has no camera '" + camera_name + "'");
  const std::string out = args.require("out");
  std::ofstream file(out, std::ios::binary);
  if (!file) throw std::runtime_error("cannot write " + out);
  file << exportRos(it->second, camera_name);
  std::cout << "wrote " << out << "\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2 || std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h") {
    std::cout << kUsage;
    return argc < 2 ? 1 : 0;
  }
  const std::string command = argv[1];
  try {
    const app::Args args(argc, argv, 2);
    if (command == "import") return cmdImport(args);
    if (command == "board") return cmdBoard(args);
    if (command == "calibrate") return cmdCalibrate(args);
    if (command == "validate") return cmdValidate(args);
    if (command == "report") return cmdReport(args);
    if (command == "export-ros") return cmdExportRos(args);
    if (command == "validate-rgbd") return cmdValidateRgbd(args);
    std::cerr << "unknown command '" << command << "'\n\n" << kUsage;
    return 1;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
}
