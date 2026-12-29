// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
// anchora_run: monocular visual odometry on a webcam or a recorded sequence. Writes the
// camera trajectory in TUM format; see docs/design/06_tracking_and_keyframes.md.
#include "app_sources.hpp"
#include "prefetch.hpp"

#include "anchora/common/time.hpp"
#include "anchora/depth/depth_image.hpp"
#include "anchora/evaluation/trajectory.hpp"
#include "anchora/frontend/feature_tracker.hpp"
#include "anchora/frontend/rig_tracker.hpp"
#include "anchora/io/imu_file.hpp"
#include "anchora/io/rig_source.hpp"
#include "anchora/odometry/monocular_odometry.hpp"

#include <opencv2/highgui.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <numeric>
#include <sstream>
#include <thread>
#include <unordered_set>

using namespace anchora;
using app::Args;

namespace {

constexpr const char* kUsage = R"(anchora_run (--camera N | --euroc DIR | --tum DIR | --rig-dir DIR) --rig rig.yaml [options]

%SOURCES%Calibration:
  --rig rig.yaml          [--camera-name color] [--allow-rescale]
  --readout-s S           override the rolling shutter readout time from rig.yaml
  --tracker klt|orb       how features are found again: optical flow, or matching ORB descriptors (RGB-D);
                          default: `tracker` in the frontend settings, klt
  --no-motion-prior       no rotation prediction / rolling shutter correction (comparison)
Several RGB-D cameras (docs/design/17_multi_rgbd.md):
  --rig-dir DIR           instead of --tum: DIR/<camera>/ is a TUM RGB-D sequence for each of the
                          rgbd_cameras in rig.yaml, taken at the same times
  --cameras a,b           use these cameras only, the first one as the reference
Mode:
  --mode rgbd|rgbd_imu|mono  default: rgbd (needs a depth section in rig.yaml and a depth stream)
                          rgbd_imu: with an IMU as well (docs/design/18_rgbd_imu.md)
  --imu FILE              its samples, "timestamp gx gy gz ax ay az" per line; default: imu.txt in the
                          directory of the sequence
  --wheels [FILE]         rgbd and rgbd_imu: with the odometry of the wheels as well (docs/design/20_wheel_odometry.md):
                          its poses of the reference camera, in TUM format; default: wheel_odometry.txt in
                          the directory of the sequence
  --depth-check           mono mode: compare map depths with sensor depths at every keyframe
                          (checks the depth scale without a board; docs/design/10_rgbd.md)
Parameters:
  --config frontend.yaml  --init-config initializer.yaml  --odometry-config odometry.yaml
Output:
  --trajectory FILE       camera poses (TUM format; '# segment N' separates segments)
  --refined-trajectory FILE  the same poses after the fact: each recomposed from its reference
                          keyframe's final (most refined) pose, as offline systems report them
  --continuous-trajectory FILE  the poses without the corrections of the map: they never jump but drift
                          ('# segment N': the motion since the pose before is unknown)
  --csv FILE              per-frame statistics
  --reuse-log FILE        map reuse matches at keyframes (reuse_mode in odometry.yaml)
  --headless              no window; print a summary at the end
  --max-frames N          stop after N frames
  --realtime              as fast as recorded: the background gets the time that it has with a camera. The files
                          are read ahead; the summary tells how far the tracking fell behind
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

// Board-free depth scale check (docs/design/10_rgbd.md, 6.2): at every keyframe, the
// ratio of sensor depth to map depth for features that have both. A correct depth scale
// gives one constant ratio k across depths; k equals the metric scale of the map, which
// the Sim(3) alignment of the same trajectory to ground truth reports independently.
struct DepthCheck {
  struct Sample {
    double sensor_m;
    double ratio;
    int64_t timestamp_ns;
  };
  std::vector<Sample> samples;
  int segment = -1;

  void add(const TrackedFrame& frame, const OdometryResult& result, const MonocularOdometry& odometry) {
    // Monocular segments have unrelated scales: only the longest-running (latest) one counts.
    if (result.segment != segment) {
      samples.clear();
      segment = result.segment;
    }
    for (const auto& f : frame.features) {
      if (f.depth_m <= 0.0f) continue;
      const auto it = odometry.map().find(f.id);
      if (it == odometry.map().end() || it->second.provisional) continue;
      const double z = result.cam_from_world.apply(it->second.position).z();
      if (z > 0.0) samples.push_back({f.depth_m, f.depth_m / z, frame.timestamp_ns});
    }
  }

  static double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2), v.end());
    return v[v.size() / 2];
  }

  void print() const {
    std::vector<double> ratios;
    for (const auto& s : samples) ratios.push_back(s.ratio);
    const double k = median(ratios);
    std::vector<double> deviations;
    for (double r : ratios) deviations.push_back(std::abs(r - k));
    const double spread = 1.4826 * median(deviations) / std::max(k, 1e-12);
    std::cout << std::fixed << std::setprecision(4) << "\ndepth check (segment " << segment << ", " << samples.size()
              << " samples)\n"
              << "  sensor / map depth ratio k   " << k << "  (= meters per map unit if the depth scale is right)\n"
              << "  robust relative spread       " << std::setprecision(1) << 100.0 * spread << " %\n"
              << "  by sensor depth (linearity):\n";
    const double edges[] = {0.0, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 10.0};
    for (size_t b = 0; b + 1 < std::size(edges); ++b) {
      std::vector<double> bin;
      for (const auto& s : samples) {
        if (s.sensor_m >= edges[b] && s.sensor_m < edges[b + 1]) bin.push_back(s.ratio);
      }
      if (bin.size() < 20) continue;
      std::cout << "    " << std::setprecision(2) << edges[b] << "-" << edges[b + 1] << " m: k = " << std::setprecision(4)
                << median(bin) << " (" << bin.size() << ")\n";
    }
    // Monocular scale drifts: k per time window shows it (compare with anchora_eval --from/--to).
    if (samples.empty()) return;
    const int64_t t0 = samples.front().timestamp_ns;
    std::cout << "  by time (scale drift), seconds from " << formatNsAsSeconds(t0) << ":\n";
    for (double from = 0.0;; from += 5.0) {
      std::vector<double> window;
      bool later = false;
      for (const auto& s : samples) {
        const double t = static_cast<double>(s.timestamp_ns - t0) * 1e-9;
        if (t >= from + 5.0) later = true;
        if (t >= from && t < from + 5.0) window.push_back(s.ratio);
      }
      if (window.size() >= 20) {
        std::cout << "    " << std::setprecision(0) << from << "-" << from + 5.0 << " s: k = " << std::setprecision(4)
                  << median(window) << " (" << window.size() << ")\n";
      }
      if (!later) break;
    }
  }
};

}  // namespace

int main(int argc, char** argv) {
  try {
    const Args args(argc, argv, 1);
    std::string usage = kUsage;
    usage.replace(usage.find("%SOURCES%"), 9, app::kSourceUsage);
    if (args.has("help") || !(app::hasSource(args) || args.has("rig-dir")) || !args.has("rig")) {
      std::cout << usage;
      return args.has("help") ? 0 : 1;
    }
    args.allowOnly({"orbbec", "camera", "width", "height", "fps", "euroc", "cam", "tum", "rig", "camera-name",
                    "allow-rescale", "config", "init-config", "odometry-config", "trajectory", "refined-trajectory", "continuous-trajectory",
                    "csv", "reuse-log", "headless", "max-frames", "realtime", "readout-s", "tracker", "no-motion-prior", "mode",
                    "depth-check", "rig-dir", "cameras", "imu", "wheels", "help"});

    // With an IMU the rest is as without.
    const Mode with_sensors = parseMode(args.get("mode", "rgbd"));
    if (with_sensors == Mode::MonoImu) throw std::runtime_error("anchora_run supports --mode mono, rgbd or rgbd_imu");
    const bool use_imu = with_sensors == Mode::RgbdImu;
    const Mode mode = use_imu ? Mode::Rgbd : with_sensors;
    std::vector<ImuSample> imu;
    size_t next_imu = 0;
    if (use_imu) {
      if (!args.has("imu") && !args.has("tum") && !args.has("rig-dir")) throw std::runtime_error("no IMU data: --imu FILE");
      imu = loadImuFile(args.get("imu", args.get("rig-dir", args.get("tum", ""))  + (args.has("imu") ? "" : "/imu.txt")));
      std::cout << "IMU: " << imu.size() << " samples\n";
    }
    TrajectorySegment wheels;
    size_t next_wheels = 0;
    const bool use_wheels = args.has("wheels");
    if (use_wheels) {
      if (mode != Mode::Rgbd) throw std::runtime_error("--wheels needs --mode rgbd or rgbd_imu");
      const bool given = args.get("wheels") != "true";
      if (!given && !args.has("tum") && !args.has("rig-dir")) throw std::runtime_error("no wheel odometry: --wheels FILE");
      for (const auto& s : readTumTrajectory(
               given ? args.get("wheels") : args.get("rig-dir", args.get("tum", "")) + "/wheel_odometry.txt")) {
        wheels.insert(wheels.end(), s.begin(), s.end());
      }
      std::cout << "wheels: " << wheels.size() << " poses\n";
    }
    const bool depth_check = args.has("depth-check");
    if (depth_check && mode != Mode::Mono) throw std::runtime_error("--depth-check is for --mode mono");
    const bool use_depth = mode == Mode::Rgbd || depth_check;

    // Several cameras: a source and a front end of their own; calibration, image and depth below are those of
    // the first one.
    std::unique_ptr<RigSource> rig_source;
    std::vector<RigCameraSetup> rig_cameras;
    std::unique_ptr<ImageSource> source;
    ResolvedCalibration calibration;
    if (args.has("rig-dir")) {
      if (mode != Mode::Rgbd) throw std::runtime_error("--rig-dir needs --mode rgbd");
      const Rig rig = loadRig(args.get("rig"));
      std::vector<std::string> names = rig.rgbd_cameras;
      if (args.has("cameras")) {
        names.clear();
        std::istringstream list(args.get("cameras"));
        for (std::string name; std::getline(list, name, ',');) names.push_back(name);
      }
      if (names.empty()) throw std::runtime_error("no cameras: rgbd_cameras in rig.yaml or --cameras");
      ResolveOptions options;
      options.mode = with_sensors;
      rig_cameras = resolveRig(rig, names, options);
      rig_source = std::make_unique<RigSource>(args.get("rig-dir"), names);
      for (size_t i = 0; i < names.size(); ++i) {
        const TumSource& s = rig_source->camera(i);
        const CameraModel& model = *rig_cameras[i].calibration.camera;
        if (s.width() != model.width() || s.height() != model.height()) {
          throw std::runtime_error("camera " + names[i] + ": the images are not of the calibrated size");
        }
        std::cout << "camera " << names[i] << ": " << s.size() << " frames, " << s.framesWithDepth() << " with depth"
                  << (i == 0 ? " (reference)" : "") << "\n";
      }
      calibration = rig_cameras[0].calibration;
    } else {
      source = app::openSource(args, use_depth);
      calibration = app::loadCalibration(args, *source, use_imu ? Mode::RgbdImu : use_depth ? Mode::Rgbd : Mode::Mono);
    }
    const CameraModelPtr camera = calibration.camera;
    double readout_s = calibration.readout_s;
    if (args.has("readout-s")) readout_s = args.getDouble("readout-s", 0.0);
    std::unique_ptr<DepthSampler> sampler;
    std::unique_ptr<DepthRegistration> registration;
    if (use_depth) {
      sampler = std::make_unique<DepthSampler>(*calibration.depth);
      if (calibration.depth_camera) {
        const Eigen::Matrix4d& T = *calibration.depth->T_color_depth;
        registration = std::make_unique<DepthRegistration>(calibration.depth_camera, camera,
                                                           Pose{T.topLeftCorner<3, 3>(), T.topRightCorner<3, 1>()});
      }
    }
    DepthCheck check;
    const bool use_motion_prior = !args.has("no-motion-prior");
    std::cout << "rolling shutter readout " << readout_s * 1000.0 << " ms, motion prior "
              << (use_motion_prior ? "on" : "off") << "\n";
    const FrontendConfig frontend_defaults =
        mode == Mode::Mono ? monocularFrontendConfig() : rgbdFrontendConfig(rig_cameras.size());
    FrontendConfig frontend_config =
        args.has("config") ? loadFrontendConfig(args.get("config"), frontend_defaults) : frontend_defaults;
    if (args.has("tracker")) frontend_config.tracker = args.get("tracker");
    if (frontend_config.tracker != "klt" && frontend_config.tracker != "orb") {
      throw std::runtime_error("--tracker: klt or orb");
    }
    if (frontend_config.tracker == "orb" && mode != Mode::Rgbd) throw std::runtime_error("--tracker orb needs --mode rgbd or rgbd_imu");
    std::cout << "tracker " << frontend_config.tracker << "\n";
    const std::unique_ptr<IFeatureTracker> tracker = makeFeatureTracker(frontend_config, camera);
    std::unique_ptr<RigTracker> rig_tracker;
    if (rig_source) rig_tracker = std::make_unique<RigTracker>(frontend_config, rig_cameras);
    std::vector<ImageFrame> rig_images;
    tracker->setRollingShutterReadout(readout_s);
    const OdometryConfig odometry_defaults = mode == Mode::Mono ? monocularOdometryConfig() : OdometryConfig{};
    MonocularOdometry odometry(
        args.has("odometry-config") ? loadOdometryConfig(args.get("odometry-config"), odometry_defaults)
                                    : odometry_defaults,
        args.has("init-config") ? loadInitializerConfig(args.get("init-config")) : InitializerConfig{}, camera->fx());
    if (mode == Mode::Rgbd) odometry.enableDepth(*calibration.depth);
    if (rig_cameras.size() > 1) odometry.setRig(rigGeometry(rig_cameras), rigImaging(rig_cameras));
    if (use_wheels) odometry.useWheels();
    if (use_imu) {
      odometry.setImu(*calibration.imu);
      tracker->setBlindCheck(true);
      if (rig_tracker) rig_tracker->setBlindCheck(true);
    }
    odometry.setCamera(camera);
    tracker->setKeepKeypoints(odometry.usesLocalMap());
    if (rig_tracker) rig_tracker->setKeepKeypoints(odometry.usesLocalMap());

    std::ofstream trajectory, continuous, csv, reuse_log;
    int continuous_segment = 0;
    if (args.has("continuous-trajectory")) {
      continuous.open(args.get("continuous-trajectory"), std::ios::binary);
      if (!continuous) throw std::runtime_error("cannot write " + args.get("continuous-trajectory"));
      continuous << "# Anchora " << toString(mode)
                 << " continuous trajectory: timestamp tx ty tz qx qy qz qw (odom_from_cam)\n";
    }
    // Frame poses relative to their reference keyframes, written as a refined trajectory at the end.
    struct RelativePose {
      int64_t timestamp_ns;
      int segment;
      int64_t keyframe;
      Pose cam_from_keyframe;
    };
    std::vector<RelativePose> relative_poses;
    if (args.has("trajectory")) {
      trajectory.open(args.get("trajectory"), std::ios::binary);
      if (!trajectory) throw std::runtime_error("cannot write " + args.get("trajectory"));
      trajectory << "# Anchora " << toString(mode) << " trajectory: timestamp tx ty tz qx qy qz qw (world_from_cam)"
                 << (mode == Mode::Rgbd ? ", meters" : ", arbitrary monocular scale") << "\n";
    }
    if (args.has("csv")) {
      csv.open(args.get("csv"), std::ios::binary);
      if (!csv) throw std::runtime_error("cannot write " + args.get("csv"));
      csv << "timestamp_ns,state,event,segment,has_pose,features,pnp_correspondences,pnp_inliers,map_points,"
             "keyframe,new_points,ms_frontend,ms_depth,ms_odometry,ms_merge,ms_pnp,ms_keyframe,ba_ran,"
             "ms_preprocess,ms_track,ms_ransac,ms_detect,rotation_only,inertial_only,"
             "local_matches,local_inliers,local_merged,local_saved,ms_local,ba_outer_residuals,ba_outer_keyframes\n";
    }
    if (args.has("reuse-log")) {
      reuse_log.open(args.get("reuse-log"), std::ios::binary);
      if (!reuse_log) throw std::runtime_error("cannot write " + args.get("reuse-log"));
      reuse_log << "timestamp_ns,last_timestamp_ns,keyframe_gap,last_x,last_y,last_z,obs_x,obs_y,depth_m,error_px,"
                   "hamming,octave,depth_check,accepted,control\n";
    }
    // Map reuse totals over the keyframes that searched.
    int reuse_keyframes = 0, reuse_matches = 0, reuse_accepted = 0;
    double reuse_inactive = 0.0, reuse_visible = 0.0, reuse_new_tracks = 0.0;
    std::vector<double> ms_reuse;

    const bool headless = args.has("headless");
    const int max_frames = args.getInt("max-frames", 0);
    int frames = 0, posed = 0, keyframes = 0, rejected = 0, lost = 0, reanchored = 0, relocalized = 0;
    int initialized = 0;
    int provisional = 0, upgraded = 0;
    int rotation_posed = 0;  // frames whose pose is from the rotation alone
    int inertial_posed = 0;  // ... and from the IMU alone
    int wheels_posed = 0;    // ... and from the wheels
    int aligned = 0;         // new segments moved onto the previous map
    int global_ba_applied = 0;  // in the background, while the map was in use
    int loops_closed = 0;    // SE(3) loop closures (RGB-D)
    std::vector<double> ms_total;
    std::vector<Eigen::Vector3d> path;
    int written_segment = -1;
    bool paused = false;
    ImageFrame frame;
    TrackedFrame tracked;
    OdometryResult result;
    const bool realtime = args.has("realtime");
    std::chrono::steady_clock::time_point first_at;
    int64_t first_ns = -1;

    std::vector<double> ms_behind;  // the camera, at the start of every frame

    const auto read = [&](std::vector<ImageFrame>* images) {
      if (rig_source) return rig_source->next(images);
      images->assign(1, ImageFrame{});
      return source->next(&images->front());
    };
    // After what `read` uses: its thread ends first.
    std::unique_ptr<app::Prefetch<std::vector<ImageFrame>>> ahead;
    if (realtime && !args.has("camera") && !args.has("orbbec")) {
      ahead = std::make_unique<app::Prefetch<std::vector<ImageFrame>>>(read);
      ahead->fill();
    }
    const auto next = [&]() {
      if (!(ahead ? ahead->next(&rig_images) : read(&rig_images))) return false;
      frame = rig_images[0];
      return true;
    };
    while (paused || next()) {
      if (!paused) {
        if (first_ns < 0) {
          first_ns = frame.timestamp_ns;
          first_at = std::chrono::steady_clock::now();
        }
        if (realtime) {
          const auto due = first_at + std::chrono::nanoseconds(frame.timestamp_ns - first_ns);
          std::this_thread::sleep_until(due);
          ms_behind.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - due).count());
        }
        // The sample after the frame as well: the motion ends between two of them.
        const int64_t imu_until =
            frame.timestamp_ns + (use_imu ? std::llround((calibration.imu->time_offset_s + 0.02) * 1e9) : 0);
        for (; next_imu < imu.size() && imu[next_imu].timestamp_ns <= imu_until; ++next_imu) odometry.addImu(imu[next_imu]);
        for (; next_wheels < wheels.size() && wheels[next_wheels].timestamp_ns <= frame.timestamp_ns + 20'000'000; ++next_wheels) {
          const StampedPose& w = wheels[next_wheels];
          odometry.addWheels(w.timestamp_ns, {w.R.transpose(), -(w.R.transpose() * w.p)});
        }
        if (rig_tracker) {
          if (use_motion_prior) rig_tracker->setMotionPrior(odometry.motionPrior(frame.timestamp_ns));
          const auto rig_start = std::chrono::steady_clock::now();
          tracked = rig_tracker->track(rig_images);  // the depths as well
          tracked.stats.ms_total =
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - rig_start).count();
        } else {
          if (use_motion_prior) tracker->setMotionPrior(odometry.motionPrior(frame.timestamp_ns));
          tracked = tracker->track(frame);
        }
        const auto depth_start = std::chrono::steady_clock::now();
        if (!rig_tracker && use_depth && !frame.depth.empty()) {
          cv::Mat depth_m = depthToMeters(frame.depth, calibration.depth->scale);
          if (registration) depth_m = registration->apply(depth_m);
          fillFeatureDepths(&tracked, depth_m, *sampler);
        }
        const double ms_depth =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - depth_start).count();
        result = odometry.process(tracked);
        if (depth_check && result.keyframe_inserted && result.has_pose) check.add(tracked, result, odometry);
        ++frames;
        ms_total.push_back(tracked.stats.ms_total + ms_depth + result.ms);

        if (result.event == OdometryEvent::Initialized) ++initialized;
        if (result.event == OdometryEvent::InitializationRejected) ++rejected;
        if (result.event == OdometryEvent::TrackingLost) ++lost;
        if (result.event == OdometryEvent::Reanchored) ++reanchored;
        if (result.event == OdometryEvent::Relocalized) ++relocalized;
        if (result.event != OdometryEvent::None) {
          std::cout << "[vo] frame " << frames - 1 << ": " << toString(result.event);
          if (result.event == OdometryEvent::Initialized) {
            std::cout << " (" << (odometry.rgbd() ? "depth" : toString(result.init.result.model)) << ", "
                      << result.map_points << " points"
                      << (result.chained ? ", continues the previous segment" : "") << ")";
          } else {
            std::cout << " (" << result.pnp_inliers << "/" << result.pnp_correspondences << " PnP inliers";
            if (result.depth_agreement >= 0.0) std::cout << ", depth agreement " << result.depth_agreement;
            std::cout << ")";
          }
          std::cout << ", segment " << result.segment << "\n";
        }
        if (result.keyframe_inserted) ++keyframes;
        if (result.reuse_ran) {
          ++reuse_keyframes;
          reuse_inactive += result.reuse_inactive;
          reuse_visible += result.reuse_visible;
          reuse_new_tracks += result.reuse_new_tracks;
          ms_reuse.push_back(result.ms_reuse);
          for (const ReuseMatch& m : result.reuse_matches) {
            if (!m.control) ++reuse_matches;
            if (!m.control && m.accepted) ++reuse_accepted;
            if (reuse_log) {
              reuse_log << m.timestamp_ns << "," << m.last_timestamp_ns << "," << m.keyframe_gap << ","
                        << m.in_last_camera.x() << "," << m.in_last_camera.y() << "," << m.in_last_camera.z() << ","
                        << m.observed.x() << "," << m.observed.y() << "," << m.depth_m << "," << m.error_px << ","
                        << m.hamming << "," << m.octave << "," << m.depth_check << "," << m.accepted << ","
                        << m.control << "\n";
            }
          }
        }
        provisional += result.provisional_points;
        upgraded += result.upgraded_points;
        if (result.rotation_only) ++rotation_posed;
        if (result.inertial_only) ++inertial_posed;
        if (result.wheels_only) ++wheels_posed;
        if (result.global_ba_applied) {
          ++global_ba_applied;
          std::cout << "[vo] frame " << frames - 1 << ": global BA taken into the map (moved by " << std::fixed
                    << std::setprecision(3) << result.global_ba_shift_m << " m, merge " << result.ms_merge << " ms)\n";
        }
        if (!result.global_ba_discarded.empty()) {
          std::cout << "[vo] frame " << frames - 1 << ": global BA discarded: " << result.global_ba_discarded << "\n";
        }
        if (result.aligned) {
          ++aligned;
          std::cout << "[vo] frame " << frames - 1 << ": segment aligned to the previous map (scale " << result.align_scale
                    << ", " << result.align_inliers << "/" << result.align_matches << " landmark matches), segment "
                    << result.segment << "\n";
        }
        if (result.loop_closed) {
          ++loops_closed;
          std::cout << "[vo] frame " << frames - 1 << ": loop closed (" << result.loop_inliers << " PnP inliers, "
                    << result.loop_keyframes << " keyframes, shift " << std::fixed << std::setprecision(3)
                    << result.loop_shift_m << " m, drift chi2 " << result.loop_drift_chi2 << ")\n";
        }
        if (result.loop_rejected) {
          std::cout << "[vo] frame " << frames - 1 << ": loop rejected (" << result.loop_inliers
                    << " PnP inliers, shift " << std::fixed << std::setprecision(3) << result.loop_shift_m
                    << " m, drift chi2 " << result.loop_drift_chi2 << ")\n";
        }
        // A chained segment continues in the same frame, so the drawn path continues too.
        if (result.event == OdometryEvent::Initialized && !result.chained) path.clear();

        if (result.has_pose && args.has("refined-trajectory")) {
          if (result.reference_pose_emitted) {
            relative_poses.push_back(
                {result.reference_timestamp_ns, result.segment, result.reference_frame_keyframe, Pose{}});
          }
          relative_poses.push_back({result.timestamp_ns, result.segment, result.reference_keyframe,
                                    result.cam_from_reference});
        }
        if (result.has_pose) {
          ++posed;
          if (continuous) {
            if (!result.continuous) continuous << "# segment " << continuous_segment++ << "\n";
            writeTumPose(continuous, worldFromCam(result.timestamp_ns, result.cam_from_odom));
          }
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
              << ms_depth << ","
              << result.ms << "," << result.ms_merge << "," << result.ms_pnp << "," << result.ms_keyframe << ","
              << result.ba_ran << "," << tracked.stats.ms_preprocess << "," << tracked.stats.ms_track << ","
              << tracked.stats.ms_ransac << "," << tracked.stats.ms_detect << "," << result.rotation_only << ","
              << result.inertial_only << "," << result.local_matches << "," << result.local_inliers << ","
              << result.local_merged << "," << result.local_saved << "," << result.ms_local << ","
              << result.ba.outer_residuals << "," << result.ba.outer_keyframes << "\n";
        }

        if (!headless) {
          cv::Mat canvas = app::toBgr(frame.image);
          if (canvas.depth() != CV_8U) canvas.convertTo(canvas, CV_8U, 1.0 / 256.0);
          const std::unordered_set<int64_t> inliers(result.inlier_ids.begin(), result.inlier_ids.end());
          for (const auto& f : tracked.features) {
            if (cameraOfTrack(f.id) != 0) continue;  // only the first camera is drawn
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
          cv::imshow("anchora_run", both);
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
              << ", tracking lost " << lost << ", re-anchored " << reanchored << ", relocalized " << relocalized << ")\n"
              << "  of which rotation only " << rotation_posed << "\n"
              << (use_imu ? "  of which IMU only      " + std::to_string(inertial_posed) + "\n" : "")
              << (use_wheels ? "  of which wheels only   " + std::to_string(wheels_posed) + "\n" : "")
              << "segments aligned       " << aligned << "\n"
              << "global BA in the map   " << global_ba_applied << "\n"
              << "loops closed           " << loops_closed << "\n"
              << "keyframes inserted     " << keyframes << "\n"
              << "provisional points     " << provisional << " (upgraded later " << upgraded << ")\n"
              << "time per frame mean / p95  " << mean << " / " << p95 << " ms\n";
    if (!ms_behind.empty()) {
      std::sort(ms_behind.begin(), ms_behind.end());
      const auto late = ms_behind.end() - std::upper_bound(ms_behind.begin(), ms_behind.end(), 33.3);
      std::cout << "behind the camera p95 / max  " << ms_behind[ms_behind.size() * 95 / 100] << " / " << ms_behind.back()
                << " ms, " << late << " frames by more than 33 ms\n";
    }
    if (reuse_keyframes > 0) {
      std::sort(ms_reuse.begin(), ms_reuse.end());
      const double k = reuse_keyframes;
      std::cout << "map reuse (report only) " << reuse_keyframes << " keyframes: landmarks " << reuse_inactive / k
                << ", visible " << reuse_visible / k << ", ORB keypoints " << reuse_new_tracks / k
                << " per keyframe; matches " << reuse_matches << " (accepted " << reuse_accepted << "), "
                << "worker time mean / max " << std::accumulate(ms_reuse.begin(), ms_reuse.end(), 0.0) / k << " / "
                << ms_reuse.back() << " ms\n";
      odometry.finishOptimization();  // the counts belong to a running landmark update until then
      const auto counts = odometry.reuseCounts();
      std::cout << "ORB landmarks          " << counts.created << " created, " << counts.culled
                << " culled as rarely found, " << counts.skipped
                << " keyframes skipped (busy), " << counts.anchored
                << " landmark observations anchoring the window\n";
    }
    if (trajectory) std::cout << "trajectory written to " << args.get("trajectory") << "\n";
    if (mode == Mode::Rgbd && !relative_poses.empty()) {
      odometry.finishOptimization();
      const auto in_map = std::count_if(relative_poses.begin(), relative_poses.end(),
                                        [&](const RelativePose& p) { return odometry.inCurrentMap(p.keyframe); });
      std::cout << "frames in the final map " << in_map << " (" << 100.0 * static_cast<double>(in_map) / frames << "%)\n";
    }
    if (args.has("refined-trajectory")) {
      std::ofstream refined(args.get("refined-trajectory"), std::ios::binary);
      if (!refined) throw std::runtime_error("cannot write " + args.get("refined-trajectory"));
      refined << "# Anchora " << toString(mode)
              << " refined trajectory: timestamp tx ty tz qx qy qz qw (world_from_cam)\n";
      odometry.finishOptimization();
      int segment = -1;
      for (const RelativePose& r : relative_poses) {
        Pose cam_from_world;
        if (!odometry.refinedPose(r.keyframe, r.cam_from_keyframe, &cam_from_world)) continue;
        if (r.segment != segment) {
          refined << "# segment " << r.segment << "\n";
          if (mode == Mode::Rgbd) refined << "# final map " << odometry.inCurrentMap(r.keyframe) << "\n";
          segment = r.segment;
        }
        writeTumPose(refined, worldFromCam(r.timestamp_ns, cam_from_world));
      }
      std::cout << "refined trajectory written to " << args.get("refined-trajectory") << "\n";
    }
    if (odometry.globalBaStats().ran) {
      const GlobalBaStats& g = odometry.globalBaStats();
      std::cout << "global BA              " << (g.success ? "applied" : "FAILED, not applied") << " (" << g.termination
                << "), " << g.iterations << " iterations, cost " << std::setprecision(1) << g.initial_cost << " -> "
                << g.final_cost << ", " << g.poses << " poses, " << g.points << " points, "
                << g.observations << " observations (" << g.removed << " removed), " << g.pose_edges
                << " pose edges, reprojection RMS " << std::setprecision(3) << g.rms_before_px << " -> "
                << g.rms_after_px << " px, mean depth residual " << 1000.0 * g.depth_bias_before_m << " -> "
                << 1000.0 * g.depth_bias_after_m << " mm, " << std::setprecision(0) << g.ms << " ms\n";
    }
    if (depth_check) check.print();
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
}
