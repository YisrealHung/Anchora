// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "anchora/io/image_source.hpp"

#include <fstream>
#include <string>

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

}  // namespace anchora
