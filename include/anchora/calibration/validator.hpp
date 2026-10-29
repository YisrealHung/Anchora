// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "anchora/calibration/board.hpp"
#include "anchora/camera/camera_model.hpp"

#include <string>
#include <vector>

namespace anchora {

struct ViewValidation {
  bool ok = false;
  int corners = 0;
  double rms_px = 0.0;
  double max_px = 0.0;
  double distance_m = 0.0;  // camera to board origin
};

// Checks a calibration against a board image it was not estimated from: corners are
// unprojected with `camera`, the board pose is solved by PnP, and the corners are
// projected back. Large errors mean the intrinsics or the model are wrong.
ViewValidation validateView(const CameraModel& camera, const BoardObservation& observation);

enum class Verdict { Pass, Warn, Fail };
const char* toString(Verdict verdict);

struct ValidationSummary {
  int views = 0;
  double median_rms_px = 0.0;
  double worst_rms_px = 0.0;
  double coverage = 0.0;
  Verdict verdict = Verdict::Fail;
  std::vector<std::string> notes;
};

// Thresholds: median RMS < 0.5 px passes, < 1.0 px warns, else fails; low coverage warns.
ValidationSummary summarizeValidation(const std::vector<ViewValidation>& views, double coverage);

}  // namespace anchora
