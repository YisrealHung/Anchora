// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "anchora/io/image_source.hpp"
#include "anchora/io/imu_sample.hpp"

#include <fstream>
#include <string>
#include <vector>

namespace anchora {

// Writes frames in the EuRoC layout read by EurocSource, as lossless PNG.
class Recorder {
 public:
  Recorder(const std::string& root, const std::string& camera = "cam0");

  void write(const ImageFrame& frame);
  size_t count() const { return count_; }
  const std::string& directory() const { return data_dir_; }

 private:
  std::string data_dir_;
  std::ofstream index_;
  size_t count_ = 0;
};

// Writes RGB-D (and optional IMU) streams in the TUM layout read by TumSource:
//   root/rgb/<sec>.png, root/rgb.txt
//   root/depth/<sec>.png (CV_16UC1), root/depth.txt
//   root/imu.csv (created on first writeImu call)
class TumRecorder {
 public:
  explicit TumRecorder(const std::string& root);

  void write(const ImageFrame& frame);
  void writeImu(const std::vector<ImuSample>& samples);
  size_t count() const { return count_; }
  size_t depthCount() const { return depth_count_; }
  size_t imuCount() const { return imu_count_; }
  const std::string& root() const { return root_; }

 private:
  std::string root_;
  std::string rgb_dir_;
  std::string depth_dir_;
  std::ofstream rgb_list_;
  std::ofstream depth_list_;
  std::ofstream imu_csv_;
  size_t count_ = 0;
  size_t depth_count_ = 0;
  size_t imu_count_ = 0;
};

}  // namespace anchora
