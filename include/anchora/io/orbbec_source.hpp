// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "anchora/calibration/rig.hpp"
#include "anchora/io/image_source.hpp"
#include "anchora/io/imu_sample.hpp"

#include <memory>
#include <string>
#include <vector>

namespace anchora {

struct OrbbecOptions {
  int width = 640;
  int height = 480;
  int fps = 30;
  // Align depth onto the color pixel grid inside OrbbecSDK (tries HW D2C, falls back to SW D2C).
  bool align_depth_to_color = true;
  bool enable_frame_sync = true;
  // Open gyro/accel streams if the connected camera exposes a built-in IMU.
  bool enable_imu = false;
  int timeout_ms = 2000;
};

// Live RGB-D (and optional IMU) stream from an Orbbec camera via OrbbecSDK v1.
class OrbbecSource : public ImageSource {
 public:
  explicit OrbbecSource(const OrbbecOptions& options = {});
  ~OrbbecSource() override;

  OrbbecSource(const OrbbecSource&) = delete;
  OrbbecSource& operator=(const OrbbecSource&) = delete;

  bool next(ImageFrame* frame) override;
  int width() const override { return width_; }
  int height() const override { return height_; }

  const std::string& deviceName() const { return device_name_; }
  const std::string& serialNumber() const { return serial_number_; }
  const std::string& firmwareVersion() const { return firmware_version_; }
  // Meters per raw 16-bit depth unit (typically 0.001 for 1 mm units).
  double depthScaleMeters() const { return depth_scale_m_; }
  bool alignedToColor() const { return aligned_to_color_; }
  bool hasImu() const { return has_imu_; }

  // Moves any buffered IMU samples (sorted by timestamp) into `out`. Empty if !hasImu().
  void drainImu(std::vector<ImuSample>* out);

  // Builds a Rig populated with the camera's factory color intrinsics and depth settings.
  Rig factoryRig() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  int width_ = 0;
  int height_ = 0;
  double depth_scale_m_ = 0.001;
  bool aligned_to_color_ = false;
  bool has_imu_ = false;
  std::string device_name_;
  std::string serial_number_;
  std::string firmware_version_;
};

}  // namespace anchora
