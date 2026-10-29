// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "anchora/calibration/rig.hpp"

#include <stdexcept>
#include <string>

namespace anchora {

class CalibrationError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// Native rig.yaml (docs/design/02_calibration.md). Errors throw CalibrationError.
Rig parseRig(const std::string& yaml_text);
Rig loadRig(const std::string& path);
std::string emitRig(const Rig& rig);
void saveRig(const Rig& rig, const std::string& path);

}  // namespace anchora
