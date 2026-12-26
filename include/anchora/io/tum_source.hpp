// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "anchora/common/time.hpp"
#include "anchora/io/image_source.hpp"

#include <string>
#include <vector>

namespace anchora {

// Reads the color stream of a TUM RGB-D sequence: <root>/rgb.txt ("timestamp filename",
// timestamps in seconds since the Unix epoch) and the PNG files it lists. With
// load_depth, each color frame also gets the depth image from depth.txt nearest in time
// (none when more than max_depth_dt_s away).
class TumSource : public ImageSource {
 public:
  explicit TumSource(const std::string& root, bool load_depth = false, double max_depth_dt_s = 0.02);
  size_t framesWithDepth() const { return with_depth_; }

  size_t size() const { return entries_.size(); }

  bool next(ImageFrame* frame) override;
  // The image nearest to a time; false, and `frame` left alone, if there is none within max_dt_ns.
  bool nearest(int64_t timestamp_ns, int64_t max_dt_ns, ImageFrame* frame) const;
  int width() const override { return width_; }
  int height() const override { return height_; }

 private:
  struct Entry {
    int64_t timestamp_ns;
    std::string path;
    std::string depth_path;  // empty: no depth for this frame
  };
  static void read(const Entry& entry, ImageFrame* frame);
  size_t with_depth_ = 0;
  std::vector<Entry> entries_;
  size_t cursor_ = 0;
  int width_ = 0;
  int height_ = 0;
};

}  // namespace anchora
