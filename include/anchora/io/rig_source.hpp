// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "anchora/io/tum_source.hpp"

#include <memory>
#include <string>
#include <vector>

namespace anchora {

// A recorded sequence of several RGB-D cameras: <root>/<camera>/ is a TUM RGB-D sequence each. The first
// camera sets the pace; the others give their image nearest in time, none if that is over max_dt_s away.
class RigSource {
 public:
  // `stereo`: for every camera, whether it has a right image instead of depth (default: none has).
  RigSource(const std::string& root, const std::vector<std::string>& cameras, double max_dt_s = 0.005,
            const std::vector<bool>& stereo = {});
  bool next(std::vector<ImageFrame>* images);
  const TumSource& camera(size_t i) const { return *cameras_[i]; }

 private:
  std::vector<std::unique_ptr<TumSource>> cameras_;
  int64_t max_dt_ns_;
};

}  // namespace anchora
