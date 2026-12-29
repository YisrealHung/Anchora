// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
// Front end for several synchronized RGB-D cameras: one tracker per camera, in parallel, and one frame
// out of all their features. See docs/design/17_multi_rgbd.md.
#pragma once

#include "anchora/calibration/mode.hpp"
#include "anchora/camera/rig_geometry.hpp"
#include "anchora/depth/depth_image.hpp"
#include "anchora/frontend/feature_tracker.hpp"

#include <memory>
#include <string>
#include <vector>

namespace anchora {

struct RigCameraSetup {
  std::string name;
  ResolvedCalibration calibration;
  Pose cam_from_ref;
};

// The cameras of `rig` named in `names` (default: rig.rgbd_cameras), the first one as the reference.
// Throws CalibrationError if one lacks its pose or its depth.
std::vector<RigCameraSetup> resolveRig(const Rig& rig, const std::vector<std::string>& names,
                                       const ResolveOptions& options);
RigGeometry rigGeometry(const std::vector<RigCameraSetup>& cameras);
// How each camera sees, for MonocularOdometry::setRig.
std::vector<RigImaging> rigImaging(const std::vector<RigCameraSetup>& cameras);

class RigTracker {
 public:
  RigTracker(const FrontendConfig& config, const std::vector<RigCameraSetup>& cameras);

  // One image per camera. One without an image (a dropped frame) loses its tracks; the first must have one.
  // The frame's image, depth image and statistics are the first camera's, times are those of the slowest.
  TrackedFrame track(const std::vector<ImageFrame>& images);
  void reset();
  void setMotionPrior(const MotionPrior& prior);  // in the reference camera
  void setBlindCheck(bool on);  // default: on with several cameras (IFeatureTracker::setBlindCheck)
  void setKeepKeypoints(bool on);  // of the first camera (IFeatureTracker::setKeepKeypoints)

 private:
  struct Camera {
    std::unique_ptr<IFeatureTracker> tracker;
    std::unique_ptr<DepthSampler> sampler;
    std::unique_ptr<DepthRegistration> registration;
    double depth_scale = 0.001;
    Eigen::Matrix3d R_cam_ref = Eigen::Matrix3d::Identity();
  };
  std::vector<Camera> cameras_;
};

}  // namespace anchora
