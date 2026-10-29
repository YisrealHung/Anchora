// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#include "anchora/common/thread_priority.hpp"

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace anchora {

#ifdef _WIN32

ScopedLowPriority::ScopedLowPriority(bool enabled) {
  if (!enabled) return;
  previous_ = GetThreadPriority(GetCurrentThread());
  if (previous_ == THREAD_PRIORITY_ERROR_RETURN) return;
  changed_ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) != 0;
}

ScopedLowPriority::~ScopedLowPriority() {
  if (changed_) SetThreadPriority(GetCurrentThread(), previous_);
}

#else

// Linux: a thread's nice value is per thread (setpriority on its tid). Raising it back may
// be refused without privileges; std::async starts a new thread per call there, so the
// lowered value dies with the thread.
ScopedLowPriority::ScopedLowPriority(bool enabled) {
  if (!enabled) return;
#ifdef SYS_gettid
  const id_t tid = static_cast<id_t>(syscall(SYS_gettid));
  previous_ = getpriority(PRIO_PROCESS, tid);
  changed_ = setpriority(PRIO_PROCESS, tid, previous_ + 5) == 0;
#endif
}

ScopedLowPriority::~ScopedLowPriority() {
#ifdef SYS_gettid
  if (changed_) setpriority(PRIO_PROCESS, static_cast<id_t>(syscall(SYS_gettid)), previous_);
#endif
}

#endif

}  // namespace anchora
