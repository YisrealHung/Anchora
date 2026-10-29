// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "anchora/camera/camera_model.hpp"

#include <string>
#include <vector>

namespace anchora {

enum class Severity { Info, Warning, Error };

struct Finding {
  Severity severity;
  std::string message;
};

const char* toString(Severity severity);
bool hasErrors(const std::vector<Finding>& findings);

// Plausibility checks run whenever a calibration is loaded; see
// docs/design/02_calibration.md for the thresholds.
std::vector<Finding> checkCamera(const CameraModel& camera);

// Largest pixel error of unproject() followed by project() over a grid that includes
// the image border. Sets *failures to the number of grid points that could not be
// mapped at all.
double maxRoundTripError(const CameraModel& camera, int steps, int* failures);

}  // namespace anchora
