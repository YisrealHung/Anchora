// Copyright 2026 Anchora contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>

namespace anchora::app {

// Reads a recording ahead in a thread of its own. Files take longer to decode than a camera takes to deliver its
// images: read in between, they slow the replay down and give the background work time that it does not have live.
template <typename T>
class Prefetch {
 public:
  // `read` fills its argument, false at the end of the recording.
  explicit Prefetch(std::function<bool(T*)> read, size_t ahead = 16) : read_(std::move(read)), ahead_(ahead) {
    thread_ = std::thread([this]() { run(); });
  }
  ~Prefetch() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
    }
    changed_.notify_all();
    thread_.join();
  }
  Prefetch(const Prefetch&) = delete;
  Prefetch& operator=(const Prefetch&) = delete;

  // Until some are waiting, so that a replay does not begin with an empty queue.
  void fill() {
    std::unique_lock<std::mutex> lock(mutex_);
    changed_.wait(lock, [this]() { return queue_.size() >= ahead_ || done_; });
  }

  bool next(T* item) {
    std::unique_lock<std::mutex> lock(mutex_);
    changed_.wait(lock, [this]() { return !queue_.empty() || done_; });
    if (queue_.empty()) {
      if (error_) std::rethrow_exception(error_);
      return false;
    }
    *item = std::move(queue_.front());
    queue_.pop_front();
    changed_.notify_all();
    return true;
  }

 private:
  void run() {
    while (true) {
      T item{};
      bool more = false;
      std::exception_ptr error;
      try {
        more = read_(&item);
      } catch (...) {
        error = std::current_exception();
      }
      std::unique_lock<std::mutex> lock(mutex_);
      if (!more) {
        error_ = error;
        done_ = true;
        changed_.notify_all();
        return;
      }
      changed_.wait(lock, [this]() { return queue_.size() < ahead_ || stop_; });
      if (stop_) return;
      queue_.push_back(std::move(item));
      changed_.notify_all();
    }
  }

  std::function<bool(T*)> read_;
  size_t ahead_;
  std::mutex mutex_;
  std::condition_variable changed_;
  std::deque<T> queue_;
  std::exception_ptr error_;
  bool done_ = false, stop_ = false;
  std::thread thread_;
};

}  // namespace anchora::app
