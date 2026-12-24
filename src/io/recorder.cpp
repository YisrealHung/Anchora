// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/io/recorder.hpp"

#include "anchora/common/time.hpp"

#include <opencv2/imgcodecs.hpp>

#include <filesystem>
#include <iomanip>
#include <stdexcept>

namespace anchora {

Recorder::Recorder(const std::string& root, const std::string& camera) {
  const std::filesystem::path dir = std::filesystem::path(root) / "mav0" / camera;
  std::filesystem::create_directories(dir / "data");
  data_dir_ = (dir / "data").string();
  index_.open(dir / "data.csv", std::ios::binary);
  if (!index_) throw std::runtime_error("cannot write " + (dir / "data.csv").string());
  index_ << "#timestamp [ns],filename\n";
}

void Recorder::write(const ImageFrame& frame) {
  const std::string name = std::to_string(frame.timestamp_ns) + ".png";
  if (!cv::imwrite(data_dir_ + "/" + name, frame.image)) {
    throw std::runtime_error("cannot write " + data_dir_ + "/" + name);
  }
  // Flush per frame so a crash or Ctrl+C keeps the index consistent with the images.
  index_ << frame.timestamp_ns << "," << name << "\n" << std::flush;
  ++count_;
}

TumRecorder::TumRecorder(const std::string& root) : root_(root) {
  const std::filesystem::path base(root);
  std::filesystem::create_directories(base / "rgb");
  std::filesystem::create_directories(base / "depth");
  rgb_dir_ = (base / "rgb").string();
  depth_dir_ = (base / "depth").string();
  rgb_list_.open(base / "rgb.txt", std::ios::binary);
  depth_list_.open(base / "depth.txt", std::ios::binary);
  if (!rgb_list_ || !depth_list_) throw std::runtime_error("cannot write TUM index files in " + root);
  rgb_list_ << "# color images\n# timestamp filename\n";
  depth_list_ << "# depth maps\n# timestamp filename\n";
}

void TumRecorder::write(const ImageFrame& frame) {
  const std::string stamp = formatNsAsSeconds(frame.timestamp_ns);
  const std::string name = stamp + ".png";
  if (!cv::imwrite(rgb_dir_ + "/" + name, frame.image)) {
    throw std::runtime_error("cannot write " + rgb_dir_ + "/" + name);
  }
  rgb_list_ << stamp << " rgb/" << name << "\n" << std::flush;
  ++count_;

  if (!frame.depth.empty()) {
    if (frame.depth.type() != CV_16UC1) {
      throw std::runtime_error("TumRecorder expects CV_16UC1 depth images");
    }
    if (!cv::imwrite(depth_dir_ + "/" + name, frame.depth)) {
      throw std::runtime_error("cannot write " + depth_dir_ + "/" + name);
    }
    depth_list_ << stamp << " depth/" << name << "\n" << std::flush;
    ++depth_count_;
  }
}

void TumRecorder::writeImu(const std::vector<ImuSample>& samples) {
  if (samples.empty()) return;
  if (!imu_csv_.is_open()) {
    const std::filesystem::path path = std::filesystem::path(root_) / "imu.csv";
    imu_csv_.open(path, std::ios::binary);
    if (!imu_csv_) throw std::runtime_error("cannot write " + path.string());
    imu_csv_ << "#timestamp [ns],w_x [rad/s],w_y [rad/s],w_z [rad/s],a_x [m/s^2],a_y [m/s^2],a_z [m/s^2]\n";
  }
  imu_csv_ << std::fixed << std::setprecision(9);
  for (const auto& s : samples) {
    imu_csv_ << s.timestamp_ns << "," << s.gyro.x() << "," << s.gyro.y() << "," << s.gyro.z() << "," << s.accel.x()
             << "," << s.accel.y() << "," << s.accel.z() << "\n";
    ++imu_count_;
  }
  imu_csv_ << std::flush;
}

}  // namespace anchora
