// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "anchora/io/image_source.hpp"

#include <string>
#include <vector>

namespace anchora {

// Reads one camera of a EuRoC-format sequence: <root>/mav0/<camera>/data.csv and
// <root>/mav0/<camera>/data/<file>. Recordings from Recorder use the same layout.
class EurocSource : public ImageSource {
 public:
  EurocSource(const std::string& root, const std::string& camera = "cam0");

  size_t size() const { return entries_.size(); }

  bool next(ImageFrame* frame) override;
  int width() const override { return width_; }
  int height() const override { return height_; }

 private:
  struct Entry {
    int64_t timestamp_ns;
    std::string path;
  };
  std::vector<Entry> entries_;
  size_t cursor_ = 0;
  int width_ = 0;
  int height_ = 0;
};

}  // namespace anchora
