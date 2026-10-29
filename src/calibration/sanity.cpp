// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/calibration/sanity.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace anchora {

const char* toString(Severity severity) {
  switch (severity) {
    case Severity::Info: return "ok";
    case Severity::Warning: return "warning";
    case Severity::Error: return "error";
  }
  return "?";
}

bool hasErrors(const std::vector<Finding>& findings) {
  return std::any_of(findings.begin(), findings.end(),
                     [](const Finding& f) { return f.severity == Severity::Error; });
}

double maxRoundTripError(const CameraModel& camera, int steps, int* failures) {
  double worst = 0.0;
  int failed = 0;
  for (int i = 0; i <= steps; ++i) {
    for (int j = 0; j <= steps; ++j) {
      const Eigen::Vector2d pixel((camera.width() - 1) * static_cast<double>(i) / steps,
                                  (camera.height() - 1) * static_cast<double>(j) / steps);
      Eigen::Vector3d bearing;
      Eigen::Vector2d reprojected;
      if (!camera.unproject(pixel, &bearing) || !camera.project(bearing, &reprojected)) {
        ++failed;
        continue;
      }
      worst = std::max(worst, (reprojected - pixel).norm());
    }
  }
  if (failures) *failures = failed;
  return worst;
}

std::vector<Finding> checkCamera(const CameraModel& camera) {
  std::vector<Finding> findings;
  auto add = [&](Severity severity, const std::ostringstream& text) {
    findings.push_back({severity, text.str()});
  };

  {
    const double ratio = camera.fx() / camera.fy();
    std::ostringstream text;
    text << std::fixed << std::setprecision(3) << "fx/fy = " << ratio;
    if (std::abs(ratio - 1.0) > 0.05) {
      text << " (more than 5% apart; webcams normally have square pixels)";
      add(Severity::Warning, text);
    } else {
      add(Severity::Info, text);
    }
  }
  {
    const double dx = std::abs(camera.cx() - (camera.width() - 1) / 2.0) / camera.width();
    const double dy = std::abs(camera.cy() - (camera.height() - 1) / 2.0) / camera.height();
    std::ostringstream text;
    text << std::fixed << std::setprecision(1) << "principal point offset " << dx * 100 << "% / " << dy * 100
         << "% of the image size";
    if (dx > 0.10 || dy > 0.10) {
      text << " (more than 10%; check the calibration or the resolution)";
      add(Severity::Warning, text);
    } else {
      add(Severity::Info, text);
    }
  }
  if (camera.type() != "kannala_brandt4") {
    const double k1 = camera.distortion().at(0);
    if (std::abs(k1) > 1.0) {
      std::ostringstream text;
      text << "k1 = " << k1 << " is very large; a wide-angle lens may need kannala_brandt4";
      add(Severity::Warning, text);
    }
  }
  {
    constexpr int kSteps = 20;
    int failures = 0;
    const double error = maxRoundTripError(camera, kSteps, &failures);
    std::ostringstream text;
    if (failures > 0) {
      text << failures << " of " << (kSteps + 1) * (kSteps + 1)
           << " test pixels cannot be unprojected; the distortion likely folds over near the image border";
      add(Severity::Error, text);
    } else if (error > 1e-3) {
      text << std::scientific << std::setprecision(1) << "projection round trip error " << error
           << " px exceeds 1e-3 px";
      add(Severity::Error, text);
    } else {
      text << std::scientific << std::setprecision(1) << "projection round trip error " << error << " px";
      add(Severity::Info, text);
    }
  }
  return findings;
}

}  // namespace anchora
