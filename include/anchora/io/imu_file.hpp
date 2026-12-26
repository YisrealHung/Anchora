// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "anchora/imu/preintegration.hpp"

#include <string>
#include <vector>

namespace anchora {

// Lines "timestamp gx gy gz ax ay az" (s, rad/s, m/s^2), in time order; '#' starts a comment. Throws
// std::runtime_error if the file is missing, has a bad line or no sample.
std::vector<ImuSample> loadImuFile(const std::string& path);

}  // namespace anchora
