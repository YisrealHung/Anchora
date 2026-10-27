// Copyright 2026 MyVO contributors. SPDX-License-Identifier: Apache-2.0
// myvo_track: run the front-end tracker (and optionally monocular initialization) on a
// webcam or a recorded sequence and show or summarize the result.
// See docs/design/04_frontend_tracking.md and 05_monocular_initialization.md.
#include "app_common.hpp"

#include "myvo/calibration/mode.hpp"
#include "myvo/calibration/rig_io.hpp"
#include "myvo/frontend/feature_tracker.hpp"
#include "myvo/initialization/monocular_initializer.hpp"
#include "myvo/io/euroc_source.hpp"
#include "myvo/io/tum_source.hpp"
#include "myvo/io/webcam_source.hpp"

#include <opencv2/highgui.hpp>

#include <algorithm>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <sstream>
#include <unordered_map>

using namespace myvo;
using app::Args;

namespace {

constexpr const char* kUsage = R"(myvo_track (--camera N | --euroc DIR | --tum DIR) [options]

Sources:
  --camera N              webcam index (--width 640 --height 480 --fps 30)
  --euroc DIR             EuRoC dataset or myvo_record folder (--cam cam0)
  --tum DIR               TUM RGB-D sequence (color images listed in rgb.txt)
Calibration (optional; without it RANSAC uses the fundamental matrix in pixels):
  --rig rig.yaml          [--camera-name color] [--allow-rescale]
Other:
  --config frontend.yaml  front-end parameters (see config/frontend.yaml)
  --headless              no window; print a summary at the end
  --max-frames N          stop after N frames
  --csv FILE              per-frame statistics
  --trail N               track trail length in frames (default 12)
Monocular initialization (needs --rig):
  --init                  try two-view initialization; landmarks are colored by depth
  --ply FILE              write the initial map and both camera centers as a PLY point cloud
  --init-log FILE         CSV of every successful initialization (timestamps, model, R, t),
                          for scripts/eval_init_tum.py
  --init-repeat           after a success, log it and start a new initialization
  --init-config FILE      initializer parameters (see config/initializer.yaml)
Keys: Q quit, SPACE pause, G toggle grid, R restart initialization.
)";

// Initial map as an ASCII PLY: landmarks in gray, reference camera red, current camera green.
void writePly(const std::string& path, const InitializationResult& init) {
  std::ofstream ply(path, std::ios::binary);
  if (!ply) throw std::runtime_error("cannot write " + path);
  ply << "ply\nformat ascii 1.0\nelement vertex " << init.landmarks.size() + 2
      << "\nproperty float x\nproperty float y\nproperty float z\n"
         "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n";
  for (const auto& l : init.landmarks) {
    ply << l.position.x() << " " << l.position.y() << " " << l.position.z() << " 200 200 200\n";
  }
  const Eigen::Vector3d c = init.cur_from_ref.centerInA();
  ply << "0 0 0 255 0 0\n" << c.x() << " " << c.y() << " " << c.z() << " 0 255 0\n";
}

// Near points red, far points blue (depth relative to the median depth of 1).
cv::Scalar colorForDepth(double depth) {
  const double t = std::clamp((depth - 0.5) / 1.5, 0.0, 1.0);
  return cv::Scalar(255 * t, 80, 255 * (1.0 - t));
}

void printAttempt(const InitializerStatus& s) {
  const InitializationResult& r = s.result;
  std::cout << std::fixed << std::setprecision(1) << "[init] " << (r.success ? "OK  " : "fail") << " model "
            << toString(r.model) << ", " << s.common << " tracks, disparity " << s.disparity_px << " px, inliers E/H "
            << r.essential_inliers << "/" << r.homography_inliers << ", GRIC E/H " << std::setprecision(0)
            << r.gric_essential << "/" << r.gric_homography << std::setprecision(2) << ", parallax "
            << r.compensated_parallax_deg << " deg, points " << r.triangulated << ", ambiguity " << r.ambiguity;
  if (!r.success) std::cout << " -> " << toString(r.failure);
  std::cout << std::setprecision(1) << " (" << r.ms << " ms)\n";
}

struct Summary {
  int frames = 0;
  double features = 0, tracked_ratio = 0, ms_total = 0;
  int ratio_frames = 0;
  std::vector<double> ms;
  std::vector<int> lifetimes;  // ages of tracks when they ended
};

void writeCsvHeader(std::ostream& csv) {
  csv << "timestamp_ns,features,previous,tracked,lost_klt,lost_fb,lost_border,lost_ransac,detected,"
         "ransac_ran,ransac_degenerate,median_flow_px,ms_preprocess,ms_track,ms_ransac,ms_detect,ms_total\n";
}

void writeCsvRow(std::ostream& csv, const TrackedFrame& f) {
  const TrackerStats& s = f.stats;
  csv << f.timestamp_ns << "," << f.features.size() << "," << s.previous << "," << s.tracked << "," << s.lost_klt
      << "," << s.lost_fb << "," << s.lost_border << "," << s.lost_ransac << "," << s.detected << ","
      << s.ransac_ran << "," << s.ransac_degenerate << "," << s.median_flow_px << "," << s.ms_preprocess << ","
      << s.ms_track << "," << s.ms_ransac << "," << s.ms_detect << "," << s.ms_total << "\n";
}

cv::Scalar colorForAge(int age) {
  // Young tracks orange, established tracks green.
  const double t = std::min(1.0, (age - 1) / 10.0);
  return cv::Scalar(0, 140 + 115 * t, 255 * (1.0 - t));
}

void drawGrid(cv::Mat& canvas, const FrontendConfig& config) {
  for (int i = 1; i < config.grid_cols; ++i) {
    const int x = canvas.cols * i / config.grid_cols;
    cv::line(canvas, {x, 0}, {x, canvas.rows - 1}, {90, 90, 90}, 1);
  }
  for (int i = 1; i < config.grid_rows; ++i) {
    const int y = canvas.rows * i / config.grid_rows;
    cv::line(canvas, {0, y}, {canvas.cols - 1, y}, {90, 90, 90}, 1);
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Args args(argc, argv, 1);
    if (args.has("help") || (!args.has("camera") && !args.has("euroc") && !args.has("tum"))) {
      std::cout << kUsage;
      return args.has("help") ? 0 : 1;
    }
    args.allowOnly({"camera", "width", "height", "fps", "euroc", "cam", "tum", "rig", "camera-name",
                    "allow-rescale", "config", "headless", "max-frames", "csv", "trail", "init", "ply", "init-log",
                    "init-repeat", "init-config", "help"});
    if (args.has("init") && !args.has("rig")) throw std::runtime_error("--init needs a calibration (--rig)");

    std::unique_ptr<ImageSource> source;
    if (args.has("tum")) {
      auto tum = std::make_unique<TumSource>(args.get("tum"));
      std::cout << "TUM sequence " << args.get("tum") << ": " << tum->size() << " frames\n";
      source = std::move(tum);
    } else if (args.has("euroc")) {
      auto euroc = std::make_unique<EurocSource>(args.get("euroc"), args.get("cam", "cam0"));
      std::cout << "sequence " << args.get("euroc") << ": " << euroc->size() << " frames\n";
      source = std::move(euroc);
    } else {
      WebcamOptions options;
      options.index = args.getInt("camera", 0);
      options.width = args.getInt("width", 640);
      options.height = args.getInt("height", 480);
      options.fps = args.getDouble("fps", 30.0);
      auto webcam = std::make_unique<WebcamSource>(options);
      if (!webcam->isOpened()) throw std::runtime_error("cannot open camera " + std::to_string(options.index));
      for (const auto& w : webcam->warnings()) std::cout << "warning: " << w << "\n";
      source = std::move(webcam);
    }
    std::cout << "resolution " << source->width() << "x" << source->height() << "\n";

    CameraModelPtr camera;
    if (args.has("rig")) {
      const Rig rig = loadRig(args.get("rig"));
      ResolveOptions options;
      options.camera = args.get("camera-name", "color");
      options.runtime_width = source->width();
      options.runtime_height = source->height();
      options.allow_rescale = args.has("allow-rescale");
      const ResolvedCalibration resolved = resolveCalibration(rig, options);
      printUsageReport(std::cout, rig, options, resolved);
      camera = resolved.camera;
    } else {
      std::cout << "no --rig: outlier rejection uses the fundamental matrix in pixels\n";
    }

    const FrontendConfig config = args.has("config") ? loadFrontendConfig(args.get("config")) : FrontendConfig{};
    CpuKltTracker tracker(config, camera);

    const bool use_init = args.has("init");
    std::unique_ptr<MonocularInitializer> initializer;
    if (use_init) {
      const InitializerConfig init_config =
          args.has("init-config") ? loadInitializerConfig(args.get("init-config")) : InitializerConfig{};
      initializer = std::make_unique<MonocularInitializer>(init_config, camera->fx());
    }
    bool initialized = false;
    InitializationResult initial_map;
    std::unordered_map<int64_t, Eigen::Vector3d> landmark_by_id;
    int init_attempts = 0, init_frame = -1, init_successes = 0;
    std::map<std::string, int> init_failures;
    const bool init_repeat = args.has("init-repeat");
    std::ofstream init_log;
    if (args.has("init-log")) {
      init_log.open(args.get("init-log"), std::ios::binary);
      if (!init_log) throw std::runtime_error("cannot write " + args.get("init-log"));
      init_log << "ref_ns,cur_ns,model,points,median_parallax_deg,r00,r01,r02,r10,r11,r12,r20,r21,r22,t0,t1,t2\n";
    }

    const bool headless = args.has("headless");
    const int max_frames = args.getInt("max-frames", 0);
    const size_t trail = static_cast<size_t>(args.getInt("trail", 12));
    std::ofstream csv;
    if (args.has("csv")) {
      csv.open(args.get("csv"), std::ios::binary);
      if (!csv) throw std::runtime_error("cannot write " + args.get("csv"));
      writeCsvHeader(csv);
    }

    std::unordered_map<int64_t, std::deque<cv::Point2f>> trails;
    std::unordered_map<int64_t, int> last_age;
    Summary summary;
    bool paused = false, show_grid = true;
    double fps = 0.0;
    int64_t last_wall_ns = monotonicNowNs();
    ImageFrame frame;

    while (!paused ? source->next(&frame) : true) {
      if (!paused) {
        const TrackedFrame result = tracker.track(frame);
        if (csv) writeCsvRow(csv, result);

        if (use_init && !initialized) {
          const InitializerStatus status = initializer->addFrame(result);
          if (status.attempted) {
            ++init_attempts;
            printAttempt(status);
            if (status.result.success) {
              ++init_successes;
              if (init_log) {
                const Pose& p = status.result.cur_from_ref;
                init_log << status.reference_timestamp_ns << "," << result.timestamp_ns << ","
                         << toString(status.result.model) << "," << status.result.landmarks.size() << ","
                         << std::setprecision(10) << status.result.median_parallax_deg;
                for (int r = 0; r < 3; ++r) {
                  for (int c = 0; c < 3; ++c) init_log << "," << p.R(r, c);
                }
                init_log << "," << p.t.x() << "," << p.t.y() << "," << p.t.z() << "\n";
              }
              initialized = !init_repeat;
              if (init_repeat) initializer->reset();
              if (init_frame < 0) init_frame = summary.frames;
              initial_map = status.result;
              landmark_by_id.clear();
              for (const auto& l : initial_map.landmarks) landmark_by_id[l.id] = l.position;
              if (args.has("ply")) {
                writePly(args.get("ply"), initial_map);
                std::cout << "[init] wrote " << args.get("ply") << "\n";
              }
            } else {
              ++init_failures[toString(status.result.failure)];
            }
          }
        }

        // Bookkeeping for the summary: track lifetimes end when an id disappears.
        std::unordered_map<int64_t, int> ages;
        for (const auto& f : result.features) ages[f.id] = f.age;
        for (const auto& [id, age] : last_age) {
          if (!ages.count(id)) summary.lifetimes.push_back(age);
        }
        last_age.swap(ages);
        ++summary.frames;
        summary.features += static_cast<double>(result.features.size());
        summary.ms.push_back(result.stats.ms_total);
        if (result.stats.previous > 0) {
          summary.tracked_ratio += static_cast<double>(result.stats.tracked) / result.stats.previous;
          ++summary.ratio_frames;
        }

        if (!headless) {
          for (auto it = trails.begin(); it != trails.end();) {
            it = last_age.count(it->first) ? std::next(it) : trails.erase(it);
          }
          for (const auto& f : result.features) {
            auto& t = trails[f.id];
            t.push_back(f.pixel);
            while (t.size() > trail) t.pop_front();
          }

          const int64_t now = monotonicNowNs();
          const double instant = 1e9 / static_cast<double>(std::max<int64_t>(now - last_wall_ns, 1));
          fps = fps == 0.0 ? instant : 0.9 * fps + 0.1 * instant;
          last_wall_ns = now;

          cv::Mat canvas = app::toBgr(frame.image);
          if (canvas.depth() != CV_8U) canvas.convertTo(canvas, CV_8U, 1.0 / 256.0);
          if (show_grid) drawGrid(canvas, config);
          for (const auto& f : result.features) {
            const auto& t = trails[f.id];
            for (size_t i = 1; i < t.size(); ++i) cv::line(canvas, t[i - 1], t[i], colorForAge(f.age), 1, cv::LINE_AA);
            if (f.age == 1) {
              cv::circle(canvas, f.pixel, 3, {255, 160, 0}, 1, cv::LINE_AA);
            } else {
              cv::circle(canvas, f.pixel, 2, colorForAge(f.age), cv::FILLED, cv::LINE_AA);
            }
          }
          for (const auto& p : result.rejected) {
            cv::drawMarker(canvas, p, {0, 0, 255}, cv::MARKER_TILTED_CROSS, 7, 1, cv::LINE_AA);
          }
          if (initialized) {
            // Landmarks from the initial map, colored by depth in the reference frame.
            for (const auto& f : result.features) {
              const auto it = landmark_by_id.find(f.id);
              if (it != landmark_by_id.end()) {
                cv::circle(canvas, f.pixel, 5, colorForDepth(it->second.z()), 2, cv::LINE_AA);
              }
            }
          }

          const TrackerStats& s = result.stats;
          std::ostringstream line1, line2;
          line1 << "features " << result.features.size() << "  tracked " << s.tracked << "/" << s.previous
                << "  new " << s.detected << "  flow " << std::fixed << std::setprecision(1) << s.median_flow_px
                << " px  " << std::setprecision(0) << fps << " fps";
          line2 << "lost klt " << s.lost_klt << "  fb " << s.lost_fb << "  border " << s.lost_border << "  ransac "
                << s.lost_ransac << (s.ransac_degenerate ? " (degenerate, skipped)" : "") << "   " << std::setprecision(1)
                << s.ms_total << " ms (trk " << s.ms_track << ", rsc " << s.ms_ransac << ", det " << s.ms_detect << ")";
          app::drawText(canvas, line1.str(), 0);
          app::drawText(canvas, line2.str(), 1, {200, 200, 200});
          if (use_init) {
            std::ostringstream line3;
            if (initialized) {
              line3 << "INITIALIZED (" << toString(initial_map.model) << "): " << initial_map.landmarks.size()
                    << " points, parallax " << std::fixed << std::setprecision(1) << initial_map.median_parallax_deg
                    << " deg   R restart";
              app::drawText(canvas, line3.str(), 2, {80, 255, 80});
            } else {
              line3 << "initializing: move the camera sideways (not just rotate)";
              app::drawText(canvas, line3.str(), 2, {80, 200, 255});
            }
          }
          cv::imshow("myvo_track", canvas);
        }
        if (max_frames > 0 && summary.frames >= max_frames) break;
      }

      if (!headless) {
        const int key = cv::waitKey(paused ? 30 : 1) & 0xFF;
        if (key == 'q' || key == 27) break;
        if (key == ' ') paused = !paused;
        if (key == 'g') show_grid = !show_grid;
        if (key == 'r' && use_init) {
          initialized = false;
          landmark_by_id.clear();
          initializer->reset();
          std::cout << "[init] restarted\n";
        }
      }
    }
    if (!headless) cv::destroyAllWindows();

    // Tracks still alive at the end count with their current age.
    for (const auto& [id, age] : last_age) summary.lifetimes.push_back(age);
    if (summary.frames == 0) {
      std::cout << "no frames\n";
      return 1;
    }
    std::vector<double> ms = summary.ms;
    std::sort(ms.begin(), ms.end());
    const double mean_ms = std::accumulate(ms.begin(), ms.end(), 0.0) / ms.size();
    const double p95_ms = ms[std::min(ms.size() - 1, static_cast<size_t>(0.95 * ms.size()))];
    const double mean_life = summary.lifetimes.empty()
                                 ? 0.0
                                 : std::accumulate(summary.lifetimes.begin(), summary.lifetimes.end(), 0.0) /
                                       summary.lifetimes.size();
    std::cout << std::fixed << std::setprecision(2) << "\nframes " << summary.frames << "\n"
              << "mean features per frame   " << summary.features / summary.frames << "\n"
              << "mean tracked ratio        "
              << (summary.ratio_frames ? summary.tracked_ratio / summary.ratio_frames : 0.0) << "\n"
              << "mean track length         " << mean_life << " frames\n"
              << "front-end time mean / p95 " << mean_ms << " / " << p95_ms << " ms\n";
    if (use_init) {
      std::cout << "initialization attempts    " << init_attempts << "\n";
      if (init_successes > 0) {
        std::cout << "successes                  " << init_successes << "\n"
                  << "first success at frame     " << init_frame << "\n";
      } else {
        std::cout << "not initialized\n";
      }
      for (const auto& [reason, count] : init_failures) std::cout << "  failed: " << reason << " x" << count << "\n";
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
}
