// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/common/time.hpp"

#include <cctype>
#include <cstdio>
#include <stdexcept>

namespace anchora {

int64_t parseSecondsToNs(const std::string& text) {
  const auto dot = text.find('.');
  const std::string whole = text.substr(0, dot);
  std::string fraction = dot == std::string::npos ? "" : text.substr(dot + 1);
  if (whole.empty() || fraction.size() > 9) throw std::runtime_error("bad timestamp '" + text + "'");
  for (char c : whole + fraction) {
    if (!std::isdigit(static_cast<unsigned char>(c))) throw std::runtime_error("bad timestamp '" + text + "'");
  }
  fraction.resize(9, '0');
  return std::stoll(whole) * 1'000'000'000LL + std::stoll(fraction);
}

std::string formatNsAsSeconds(int64_t ns) {
  char buffer[32];
  std::snprintf(buffer, sizeof(buffer), "%lld.%09lld", static_cast<long long>(ns / 1'000'000'000LL),
                static_cast<long long>(ns % 1'000'000'000LL));
  return buffer;
}

}  // namespace anchora
