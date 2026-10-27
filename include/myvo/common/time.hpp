// Copyright 2026 MyVO contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <string>

namespace myvo {

// "1305031102.175304" -> 1305031102175304000, parsed as text so no digits are lost.
int64_t parseSecondsToNs(const std::string& text);

// 1305031102175304000 -> "1305031102.175304000"
std::string formatNsAsSeconds(int64_t ns);

}  // namespace myvo
