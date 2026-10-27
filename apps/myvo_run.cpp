// Copyright 2026 MyVO contributors. SPDX-License-Identifier: Apache-2.0
// myvo_run: monocular visual odometry on a webcam or a recorded sequence. Writes the
// camera trajectory in TUM format; see docs/design/06_tracking_and_keyframes.md.
#include "app_sources.hpp"

#include "myvo/evaluation/trajectory.hpp"
#include "myvo/frontend/feature_tracker.hpp"
#include "myvo/odometry/monocular_odometry.hpp"

#include <opencv2/highgui.hpp>

#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <unordered_set>

using namespace myvo;
using app::Args;

namespace {

constexpr const char* kUsage = R"(myvo_run (--camera N | --euroc DIR | --tum DIR) --rig rig.yaml [options]

%SOURCES%Calibration:
  --rig rig.yaml          [--camera-name color] [--allow-rescale]
  --readout-s S           override the rolling shutter readout time from rig.yaml
  --no-motion-prior       no rotation prediction / rolling shutter correction (comparison)
Parameters:
  --config frontend.yaml  --init-config initializer.yaml  --odometry-config odometry.yaml
Output:
  --trajectory FILE       camera poses (TUM format; '# segment N' separates segments)
  --csv FILE              per-frame statistics
  --headless              no window; print a summary at the end
  --max-frames N          stop after N frames
Keys: Q quit, SPACE pause, R reset.
)";

StampedPose worldFromCam(int64_t timestamp_ns, const Pose& cam_from_world) {
  StampedPose p;
  p.timestamp_ns = timestamp_ns;
  p.R = cam_from_world.R.transpose();
  p.p = -p.R * cam_from_world.t;
  return p;
}

// Top-down view (x right, z up) of the current segment's camera path and keyframes.
cv::Mat drawTopView(const std::vector<Eigen::Vector3d>& path, const std::deque<Keyframe>& keyframes, int size) {
  cv::Mat view(size, size, CV_8UC3, cv::Scalar(30, 30, 30));
  if (path.empty()) return view;
  double min_x = path.front().x(), max_x = min_x, min_z = path.front().z(), max_z = min_z;
  for (const auto& p : path) {
    min_x = std::min(min_x, p.x());
    max_x = std::max(max_x, p.x());
    min_z = std::min(min_z, p.z());
    max_z = std::max(max_z, p.z());
  }
  const double span = std::max({max_x - min_x, max_z - min_z, 0.5});
  const double scale = 0.8 * size / span;
  const double cx = (min_x + max_x) / 2, cz = (min_z + max_z) / 2;
  auto to_px = [&](const Eigen::Vector3d& p) {
    return cv::Point(static_cast<int>(size / 2 + (p.x() - cx) * scale), static_cast<int>(size / 2 - (p.z() - cz) * scale));
  };
  for (size_t i = 1; i < path.size(); ++i) cv::line(view, to_px(path[i - 1]), to_px(path[i]), {0, 200, 255}, 1, cv::LINE_AA);
  for (const auto& kf : keyframes) cv::circle(view, to_px(kf.cam_from_world.centerInA()), 3, {255, 160, 0}, cv::FILLED);
  cv::circle(view, to_px(path.back()), 5, {0, 255, 0}, 2, cv::LINE_AA);
  app::drawText(view, "top view (x-z), scale " + std::to_string(span).substr(0, 4) + " map units", 0, {200, 200, 200});
  return view;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Args args(argc, argv, 1);
    std::string usage = kUsage;
    usage.replace(usage.find("%SOURCES%"), 9, app::kSourceUsage);
    if (args.has("help") || !app::hasSource(args) || !args.has("rig")) {
      std::cout << usage;
      return args.has("help") ? 0 : 1;
    }
    args.allowOnly({"camera", "width", "height", "fps", "euroc", "cam", "tum", "rig", "camera-name", "allow-rescale",
                    "config", "init-config", "odometry-config", "trajectory", "csv", "headless", "max-frames",
                    "readout-s", "no-motion-prior", "help"});

    const std::unique_ptr<ImageSource> source = app::openSource(args);
    double readout_s = 0.0;
    const CameraModelPtr camera = app::loadCamera(args, *source, &readout_s);
    if (args.has("readout-s")) readout_s = args.getDouble("readout-s", 0.0);
    const bool use_motion_prior = !args.has("no-motion-prior");
    std::cout << "rolling shutter readout " << readout_s * 1000.0 << " ms, motion prior "
              << (use_motion_prior ? "on" : "off") << "\n";
    CpuKltTracker tracker(args.has("config") ? loadFrontendConfig(args.get("config")) : FrontendConfig{}, camera);
    tracker.setRollingShutterReadout(readout_s);
    MonocularOdometry odometry(
        args.has("odometry-config") ? loadOdometryConfig(args.get("odometry-config")) : OdometryConfig{},
        args.has("init-config") ? loadInitializerConfig(args.get("init-config")) : InitializerConfig{}, camera->fx());

    std::ofstream trajectory, csv;
    if (args.has("trajectory")) {
      trajectory.open(args.get("trajectory"), std::ios::binary);
      if (!trajectory) throw std::runtime_error("cannot write " + args.get("trajectory"));
      trajectory << "# MyVO monocular trajectory: timestamp tx ty tz qx qy qz qw (world_from_cam)\n";
    }
    if (args.has("csv")) {
      csv.open(args.get("csv"), std::ios::binary);
      if (!csv) throw std::runtime_error("cannot write " + args.get("csv"));
      csv << "timestamp_ns,state,event,segment,has_pose,features,pnp_correspondences,pnp_inliers,map_points,"
             "keyframe,new_points,ms_frontend,ms_odometry\n";
    }

    const bool headless = args.has("headless");
    const int max_frames = args.getInt("max-frames", 0);
    int frames = 0, posed = 0, keyframes = 0, rejected = 0, lost = 0, initialized = 0, provisional = 0, upgraded = 0;
    std::vector<double> ms_total;
    std::vector<Eigen::Vector3d> path;
    int written_segment = -1;
    bool paused = false;
    ImageFrame frame;
    TrackedFrame tracked;
    OdometryResult result;

    while (paused || source->next(&frame)) {
      if (!paused) {
        if (use_motion_prior) tracker.setMotionPrior(odometry.motionPrior());
        tracked = tracker.track(frame);
        result = odometry.process(tracked);
        ++frames;
        ms_total.push_back(tracked.stats.ms_total + result.ms);

        if (result.event == OdometryEvent::Initialized) ++initialized;
        if (result.event == OdometryEvent::InitializationRejected) ++rejected;
        if (result.event == OdometryEvent::TrackingLost) ++lost;
        if (result.event != OdometryEvent::None) {
          std::cout << "[vo] frame " << frames - 1 << ": " << toString(result.event);
          if (result.event == OdometryEvent::Initialized) {
            std::cout << " (" << toString(result.init.result.model) << ", " << result.map_points << " points"
                      << (result.chained ? ", continues the previous segment" : "") << ")";
          } else {
            std::cout << " (" << result.pnp_inliers << "/" << result.pnp_correspondences << " PnP inliers)";
          }
          std::cout << ", segment " << result.segment << "\n";
        }
        if (result.keyframe_inserted) ++keyframes;
        provisional += result.provisional_points;
        upgraded += result.upgraded_points;
        // A chained segment continues in the same frame, so the drawn path continues too.
        if (result.event == OdometryEvent::Initialized && !result.chained) path.clear();

        if (result.has_pose) {
          ++posed;
          if (trajectory) {
            if (written_segment != result.segment) {
              trajectory << "# segment " << result.segment << "\n";
              written_segment = result.segment;
            }
            if (result.reference_pose_emitted) {
              writeTumPose(trajectory, worldFromCam(result.reference_timestamp_ns, result.reference_cam_from_world));
            }
            writeTumPose(trajectory, worldFromCam(result.timestamp_ns, result.cam_from_world));
          }
          if (result.reference_pose_emitted) path.push_back(result.reference_cam_from_world.centerInA());
          path.push_back(result.cam_from_world.centerInA());
        }
        if (csv) {
          csv << result.timestamp_ns << "," << toString(result.state) << "," << toString(result.event) << ","
              << result.segment << "," << result.has_pose << "," << tracked.features.size() << ","
              << result.pnp_correspondences << "," << result.pnp_inliers << "," << result.map_points << ","
              << result.keyframe_inserted << "," << result.new_points << "," << tracked.stats.ms_total << ","
              << result.ms << "\n";
        }

        if (!headless) {
          cv::Mat canvas = app::toBgr(frame.image);
          if (canvas.depth() != CV_8U) canvas.convertTo(canvas, CV_8U, 1.0 / 256.0);
          const std::unordered_set<int64_t> inliers(result.inlier_ids.begin(), result.inlier_ids.end());
          for (const auto& f : tracked.features) {
            if (inliers.count(f.id)) {
              cv::circle(canvas, f.pixel, 3, {0, 255, 0}, cv::FILLED, cv::LINE_AA);
            } else if (odometry.map().count(f.id)) {
              cv::circle(canvas, f.pixel, 3, {255, 160, 0}, 1, cv::LINE_AA);  // new landmark
            } else {
              cv::circle(canvas, f.pixel, 1, {160, 160, 160}, cv::FILLED);
            }
          }
          std::ostringstream line1, line2;
          line1 << toString(result.state) << "  segment " << result.segment << "  PnP " << result.pnp_inliers << "/"
                << result.pnp_correspondences << "  map " << result.map_points << "  keyframes "
                << odometry.keyframes().size();
          line2 << std::fixed << std::setprecision(1) << "frontend " << tracked.stats.ms_total << " ms  odometry "
                << result.ms << " ms";
          app::drawText(canvas, line1.str(), 0, result.state == OdometryState::Tracking ? cv::Scalar(80, 255, 80)
                                                                                         : cv::Scalar(80, 200, 255));
          app::drawText(canvas, line2.str(), 1, {200, 200, 200});
          if (result.state == OdometryState::Initializing) {
            app::drawText(canvas, "initializing: move the camera sideways", 2, {80, 200, 255});
          }
          cv::Mat top = drawTopView(path, odometry.keyframes(), canvas.rows);
          cv::Mat both;
          cv::hconcat(canvas, top, both);
          cv::imshow("myvo_run", both);
        }
        if (max_frames > 0 && frames >= max_frames) break;
      }
      if (!headless) {
        const int key = cv::waitKey(paused ? 30 : 1) & 0xFF;
        if (key == 'q' || key == 27) break;
        if (key == ' ') paused = !paused;
        if (key == 'r') {
          odometry.reset();
          path.clear();
          std::cout << "[vo] reset by user\n";
        }
      }
    }
    if (!headless) cv::destroyAllWindows();
    if (frames == 0) {
      std::cout << "no frames\n";
      return 1;
    }

    std::sort(ms_total.begin(), ms_total.end());
    const double mean = std::accumulate(ms_total.begin(), ms_total.end(), 0.0) / ms_total.size();
    const double p95 = ms_total[std::min(ms_total.size() - 1, static_cast<size_t>(0.95 * ms_total.size()))];
    std::cout << std::fixed << std::setprecision(1) << "\nframes                 " << frames << "\n"
              << "frames with a pose     " << posed << " (" << 100.0 * posed / frames << "%)\n"
              << "initializations        " << initialized << " (rejected in probation " << rejected
              << ", tracking lost " << lost << ")\n"
              << "keyframes inserted     " << keyframes << "\n"
              << "provisional points     " << provisional << " (upgraded later " << upgraded << ")\n"
              << "time per frame mean / p95  " << mean << " / " << p95 << " ms\n";
    if (trajectory) std::cout << "trajectory written to " << args.get("trajectory") << "\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
}
