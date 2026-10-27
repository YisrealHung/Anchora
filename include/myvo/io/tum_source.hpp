// Copyright 2026 MyVO contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "myvo/io/image_source.hpp"

#include <string>
#include <vector>

namespace myvo {

// Reads the color stream of a TUM RGB-D sequence: <root>/rgb.txt ("timestamp filename",
// timestamps in seconds since the Unix epoch) and the PNG files it lists.
class TumSource : public ImageSource {
 public:
  explicit TumSource(const std::string& root);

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

// "1305031102.175304" -> 1305031102175304000, parsed as text so no digits are lost.
int64_t parseSecondsToNs(const std::string& text);

}  // namespace myvo
