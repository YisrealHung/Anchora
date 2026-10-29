// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

namespace anchora {

// Lowers the calling thread's scheduling priority for its lifetime and restores it after,
// so that background work (window optimization, map updates) yields the CPU to the
// tracking thread when cores are scarce. Does nothing when `enabled` is false or the
// platform does not allow it. Safe on pooled threads (std::async on MSVC): the previous
// priority comes back when the guard goes away.
class ScopedLowPriority {
 public:
  explicit ScopedLowPriority(bool enabled);
  ~ScopedLowPriority();
  ScopedLowPriority(const ScopedLowPriority&) = delete;
  ScopedLowPriority& operator=(const ScopedLowPriority&) = delete;

 private:
  bool changed_ = false;
  int previous_ = 0;
};

}  // namespace anchora
