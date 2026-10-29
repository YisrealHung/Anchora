// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/io/recorder.hpp"

#include <opencv2/imgcodecs.hpp>

#include <filesystem>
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

}  // namespace anchora
