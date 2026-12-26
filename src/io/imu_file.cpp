// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/io/imu_file.hpp"

#include "anchora/common/time.hpp"

#include <fstream>
#include <sstream>
#include <stdexcept>

namespace anchora {

std::vector<ImuSample> loadImuFile(const std::string& path) {
  std::ifstream file(path);
  if (!file) throw std::runtime_error("cannot open " + path);
  std::vector<ImuSample> samples;
  std::string line;
  for (int number = 1; std::getline(file, line); ++number) {
    if (line.find_first_not_of(" \t\r") == std::string::npos || line[0] == '#') continue;
    std::istringstream fields(line);
    std::string stamp;
    ImuSample s;
    if (!(fields >> stamp >> s.gyro.x() >> s.gyro.y() >> s.gyro.z() >> s.acc.x() >> s.acc.y() >> s.acc.z())) {
      throw std::runtime_error(path + ":" + std::to_string(number) + ": expected timestamp gx gy gz ax ay az");
    }
    s.timestamp_ns = parseSecondsToNs(stamp);
    if (!samples.empty() && s.timestamp_ns <= samples.back().timestamp_ns) {
      throw std::runtime_error(path + ":" + std::to_string(number) + ": not later than the line before");
    }
    samples.push_back(s);
  }
  if (samples.empty()) throw std::runtime_error(path + " has no samples");
  return samples;
}

}  // namespace anchora
