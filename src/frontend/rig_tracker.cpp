// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/frontend/rig_tracker.hpp"

#include "anchora/calibration/rig_io.hpp"

#include <Eigen/LU>
#include <opencv2/core/utility.hpp>

#include <algorithm>
#include <future>
#include <stdexcept>

namespace anchora {

std::vector<RigCameraSetup> resolveRig(const Rig& rig, const std::vector<std::string>& names,
                                       const ResolveOptions& options) {
  const std::vector<std::string>& use = names.empty() ? rig.rgbd_cameras : names;
  if (use.empty()) throw CalibrationError("rig.yaml has no rgbd_cameras list");
  if (use.size() > static_cast<size_t>(kMaxRigCameras)) {
    throw CalibrationError("at most " + std::to_string(kMaxRigCameras) + " RGB-D cameras");
  }
  std::vector<RigCameraSetup> cameras;
  Pose ref_from_rig;
  for (const std::string& name : use) {
    if (std::count(use.begin(), use.end(), name) > 1) throw CalibrationError("camera " + name + " is listed twice");
    const auto camera = rig.cameras.find(name);
    if (camera == rig.cameras.end()) throw CalibrationError("rig.yaml has no cameras." + name);
    if (use.size() > 1 && !camera->second.T_rig_cam) {
      throw CalibrationError("cameras." + name + ".T_rig_cam is missing: its pose is needed with several cameras");
    }
    // The camera's own depth section, or the common one, taken as aligned to this camera.
    Rig one = rig;
    if (camera->second.depth) {
      one.depth = camera->second.depth;
    } else if (one.depth) {
      one.depth->registered_to = name;
      one.depth->T_color_depth.reset();
    }
    ResolveOptions o = options;
    o.camera = name;
    RigCameraSetup setup{name, resolveCalibration(one, o), Pose{}};
    if (use.size() > 1) {
      const Eigen::Matrix4d& T = *camera->second.T_rig_cam;
      const Pose rig_from_cam{T.topLeftCorner<3, 3>(), T.topRightCorner<3, 1>()};
      if ((rig_from_cam.R.transpose() * rig_from_cam.R - Eigen::Matrix3d::Identity()).norm() > 1e-3 ||
          rig_from_cam.R.determinant() < 0.0) {
        throw CalibrationError("cameras." + name + ".T_rig_cam is not a rigid motion");
      }
      if (cameras.empty()) {
        ref_from_rig = {rig_from_cam.R.transpose(), -(rig_from_cam.R.transpose() * rig_from_cam.t)};
      } else {
        const Pose ref_from_cam{ref_from_rig.R * rig_from_cam.R, ref_from_rig.apply(rig_from_cam.t)};
        setup.cam_from_ref = {ref_from_cam.R.transpose(), -(ref_from_cam.R.transpose() * ref_from_cam.t)};
      }
    }
    cameras.push_back(std::move(setup));
  }
  // T_cam_imu is that of the rig's own reference.
  std::optional<ImuCalibration>& imu = cameras[0].calibration.imu;
  const std::string own = rig.rgbd_cameras.empty() ? use[0] : rig.rgbd_cameras[0];
  if (imu && imu->T_cam_imu && own != use[0]) {
    const auto& T_rig_own = rig.cameras.at(own).T_rig_cam;
    const auto& T_rig_ref = rig.cameras.at(use[0]).T_rig_cam;
    if (!T_rig_own || !T_rig_ref) throw CalibrationError("the pose of the IMU in camera " + use[0] + " needs T_rig_cam");
    imu->T_cam_imu = T_rig_ref->inverse() * *T_rig_own * *imu->T_cam_imu;
  }
  return cameras;
}

RigGeometry rigGeometry(const std::vector<RigCameraSetup>& cameras) {
  RigGeometry rig;
  for (const RigCameraSetup& c : cameras) {
    RigCamera camera;
    camera.cam_from_ref = c.cam_from_ref;
    camera.focal_px = c.calibration.camera->fx();
    if (c.calibration.depth && (c.calibration.depth->noise_a > 0.0 || c.calibration.depth->noise_b > 0.0)) {
      camera.depth_noise_a = c.calibration.depth->noise_a;
      camera.depth_noise_b = c.calibration.depth->noise_b;
    }
    rig.cameras.push_back(camera);
  }
  return rig;
}

std::vector<RigImaging> rigImaging(const std::vector<RigCameraSetup>& cameras) {
  std::vector<RigImaging> out;
  for (const RigCameraSetup& c : cameras) {
    if (!c.calibration.depth) throw std::invalid_argument("camera " + c.name + " has no depth");
    out.push_back({c.calibration.camera, *c.calibration.depth});
  }
  return out;
}

RigTracker::RigTracker(const FrontendConfig& config, const std::vector<RigCameraSetup>& cameras) {
  for (const RigCameraSetup& c : cameras) {
    if (!c.calibration.depth) throw std::invalid_argument("camera " + c.name + " has no depth");
    Camera camera;
    camera.tracker = std::make_unique<CpuKltTracker>(config, c.calibration.camera);
    camera.tracker->setRollingShutterReadout(c.calibration.readout_s);
    camera.sampler = std::make_unique<DepthSampler>(*c.calibration.depth);
    if (c.calibration.depth_camera) {
      const Eigen::Matrix4d& T = *c.calibration.depth->T_color_depth;
      camera.registration = std::make_unique<DepthRegistration>(
          c.calibration.depth_camera, c.calibration.camera, Pose{T.topLeftCorner<3, 3>(), T.topRightCorner<3, 1>()});
    }
    camera.depth_scale = c.calibration.depth->scale;
    camera.R_cam_ref = c.cam_from_ref.R;
    cameras_.push_back(std::move(camera));
  }
  setBlindCheck(cameras_.size() > 1);
  // Every camera has a thread of its own. OpenCV's would only compete with them, most of all while they wait for work.
  // With two there is still room for both.
  if (cameras_.size() > 2) cv::setNumThreads(1);
}

TrackedFrame RigTracker::track(const std::vector<ImageFrame>& images) {
  if (images.size() != cameras_.size() || images.empty() || images[0].image.empty()) {
    throw std::invalid_argument("RigTracker: one image per camera, and one of the first camera");
  }
  const auto one = [&](size_t i) {
    TrackedFrame frame;
    Camera& camera = cameras_[i];
    if (images[i].image.empty()) {
      camera.tracker->reset();
      return frame;
    }
    frame = camera.tracker->track(images[i]);
    if (!images[i].depth.empty()) {
      cv::Mat depth_m = depthToMeters(images[i].depth, camera.depth_scale);
      if (camera.registration) depth_m = camera.registration->apply(depth_m);
      fillFeatureDepths(&frame, depth_m, *camera.sampler);
    } else if (!images[i].right.empty() && camera.sampler->stereo()) {
      fillStereoDepths(&frame, images[i].right, *camera.sampler);
    }
    return frame;
  };
  std::vector<std::future<TrackedFrame>> others;
  for (size_t i = 1; i < cameras_.size(); ++i) others.push_back(std::async(std::launch::async, one, i));
  TrackedFrame merged = one(0);
  for (size_t i = 1; i < cameras_.size(); ++i) {
    TrackedFrame frame = others[i - 1].get();
    for (TrackedFeature& f : frame.features) {
      f.id = rigTrackId(static_cast<int>(i), f.id);
      merged.features.push_back(f);
    }
    merged.other_cameras.push_back({frame.gray, frame.depth_m, frame.right, std::move(frame.keypoints),
                                    std::move(frame.keypoints_normalized)});
    merged.stats.ms_total = std::max(merged.stats.ms_total, frame.stats.ms_total);
  }
  return merged;
}

void RigTracker::reset() {
  for (Camera& c : cameras_) c.tracker->reset();
}

void RigTracker::setBlindCheck(bool on) {
  for (Camera& c : cameras_) c.tracker->setBlindCheck(on);
}

void RigTracker::setKeepKeypoints(bool on) {
  for (Camera& c : cameras_) c.tracker->setKeepKeypoints(on);
}

void RigTracker::setMotionPrior(const MotionPrior& prior) {
  for (Camera& c : cameras_) {
    MotionPrior in_camera = prior;
    in_camera.angular_velocity = c.R_cam_ref * prior.angular_velocity;
    c.tracker->setMotionPrior(in_camera);
  }
}

}  // namespace anchora
