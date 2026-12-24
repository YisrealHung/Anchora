// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
// anchora_record: record a webcam (EuRoC layout) or Orbbec RGB-D camera (TUM layout) for offline replay.
#include "app_common.hpp"

#include "anchora/calibration/rig_io.hpp"
#include "anchora/io/recorder.hpp"
#include "anchora/io/webcam_source.hpp"
#ifdef ANCHORA_HAS_ORBBEC
#include "anchora/io/orbbec_source.hpp"
#endif

#include <opencv2/highgui.hpp>

#include <ctime>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>

using namespace anchora;

namespace {

constexpr const char* kUsage = R"(anchora_record (--orbbec | --camera 0) [--width 640 --height 480 --fps 30] [-o DIR]
                 [--keep-autofocus] [--headless --max-frames N] [--dump-rig rig.yaml]
Shows a preview (unless --headless). Keys: R start/stop recording, Q quit.
  --orbbec    record RGB-D (+ IMU if present) in TUM layout: DIR/rgb.txt, DIR/depth.txt
  --camera N  record webcam in EuRoC layout: DIR/mav0/cam0/data.csv
Default DIR: recordings/<date>_<time>
)";

std::string defaultDirectory() {
  const std::time_t now = std::time(nullptr);
  std::tm local{};
#ifdef _WIN32
  localtime_s(&local, &now);
#else
  localtime_r(&now, &local);
#endif
  std::ostringstream name;
  name << "recordings/" << std::put_time(&local, "%Y%m%d_%H%M%S");
  return name.str();
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const app::Args args(argc, argv, 1);
    if (args.has("help")) {
      std::cout << kUsage;
      return 0;
    }
    args.allowOnly({"orbbec", "camera", "width", "height", "fps", "out", "keep-autofocus", "headless", "max-frames",
                    "dump-rig", "help"});

    const std::string out = args.get("out", defaultDirectory());
    const bool headless = args.has("headless");
    const int max_frames = args.getInt("max-frames", 0);

    if (args.has("orbbec")) {
#ifndef ANCHORA_HAS_ORBBEC
      throw std::runtime_error("built without Orbbec support (reconfigure with -DANCHORA_WITH_ORBBEC=ON)");
#else
      OrbbecOptions options;
      options.width = args.getInt("width", 640);
      options.height = args.getInt("height", 480);
      options.fps = args.getInt("fps", 30);
      options.enable_imu = true;
      OrbbecSource source(options);
      std::cout << "Orbbec " << source.deviceName() << " (SN " << source.serialNumber() << "), " << source.width()
                << "x" << source.height() << ", depth scale " << source.depthScaleMeters()
                << " m/unit, imu=" << (source.hasImu() ? "yes" : "no") << "\n";
      if (args.has("dump-rig")) {
        saveRig(source.factoryRig(), args.get("dump-rig"));
        std::cout << "wrote factory rig to " << args.get("dump-rig") << "\n";
      }

      std::unique_ptr<TumRecorder> recorder;
      if (headless) {
        recorder = std::make_unique<TumRecorder>(out);
        std::cout << "recording RGB-D to " << out << "\n";
      }
      ImageFrame frame;
      std::vector<ImuSample> imu_batch;
      int64_t first_ns = 0;
      while (source.next(&frame)) {
        if (recorder) {
          if (first_ns == 0) first_ns = frame.timestamp_ns;
          recorder->write(frame);
          if (source.hasImu()) {
            imu_batch.clear();
            source.drainImu(&imu_batch);
            recorder->writeImu(imu_batch);
          }
          if (max_frames > 0 && static_cast<int>(recorder->count()) >= max_frames) break;
        }
        if (headless) continue;
        cv::Mat canvas = app::toBgr(frame.image);
        if (recorder) {
          const double seconds = static_cast<double>(frame.timestamp_ns - first_ns) * 1e-9;
          std::ostringstream status;
          status << "REC " << recorder->count() << " frames, " << std::fixed << std::setprecision(1) << seconds << " s";
          cv::circle(canvas, {canvas.cols - 20, 20}, 8, {0, 0, 255}, cv::FILLED);
          app::drawText(canvas, status.str(), 0, {80, 80, 255});
        } else {
          app::drawText(canvas, "R record RGB-D  Q quit", 0);
        }
        cv::imshow("anchora_record", canvas);
        const int key = cv::waitKey(1) & 0xFF;
        if (key == 'q' || key == 27) break;
        if (key == 'r') {
          if (recorder) break;
          recorder = std::make_unique<TumRecorder>(out);
          first_ns = frame.timestamp_ns;
          std::cout << "recording RGB-D to " << out << "\n";
        }
      }
      if (recorder) {
        std::cout << "stopped: " << recorder->count() << " rgb, " << recorder->depthCount() << " depth, "
                  << recorder->imuCount() << " imu in " << out << "\n";
      }
      if (!headless) cv::destroyAllWindows();
      return 0;
#endif
    }

    WebcamOptions options;
    options.index = args.getInt("camera", 0);
    options.width = args.getInt("width", 640);
    options.height = args.getInt("height", 480);
    options.fps = args.getDouble("fps", 30.0);
    options.disable_autofocus = !args.has("keep-autofocus");

    WebcamSource source(options);
    if (!source.isOpened()) throw std::runtime_error("cannot open camera " + std::to_string(options.index));
    for (const auto& w : source.warnings()) std::cout << "warning: " << w << "\n";
    std::cout << "camera " << options.index << " via " << source.backend() << ", " << source.width() << "x"
              << source.height() << "\n";

    std::unique_ptr<Recorder> recorder;
    ImageFrame frame;
    int64_t first_ns = 0;
    while (source.next(&frame)) {
      if (recorder) recorder->write(frame);

      cv::Mat canvas = app::toBgr(frame.image);
      if (recorder) {
        const double seconds = static_cast<double>(frame.timestamp_ns - first_ns) * 1e-9;
        std::ostringstream status;
        status << "REC " << recorder->count() << " frames, " << std::fixed << std::setprecision(1) << seconds << " s";
        cv::circle(canvas, {canvas.cols - 20, 20}, 8, {0, 0, 255}, cv::FILLED);
        app::drawText(canvas, status.str(), 0, {80, 80, 255});
      } else {
        app::drawText(canvas, "R record  Q quit", 0);
      }
      cv::imshow("anchora_record", canvas);

      const int key = cv::waitKey(1) & 0xFF;
      if (key == 'q' || key == 27) break;
      if (key == 'r') {
        if (recorder) {
          std::cout << "stopped: " << recorder->count() << " frames in " << out << "\n";
          recorder.reset();
          break;
        }
        recorder = std::make_unique<Recorder>(out);
        first_ns = frame.timestamp_ns;
        std::cout << "recording to " << out << "\n";
      }
    }
    if (recorder) std::cout << "stopped: " << recorder->count() << " frames in " << out << "\n";
    cv::destroyAllWindows();
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n" << kUsage;
    return 1;
  }
}
