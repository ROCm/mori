// Copyright © Advanced Micro Devices, Inc. All rights reserved.
//
// MIT License
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#pragma once

#include <pthread.h>

#include <chrono>
#include <ctime>
#include <mutex>
#include <shared_mutex>
#include <thread>

namespace mori::umbp::standalone {

// A shared mutex that can let whoever wants it exclusively go first. With glibc's default
// the data calls of a few busy engines, which overlap without end, keep the others
// waiting for good: a client that attaches again and configures the KV Indexer, or one
// that clears the store.
//
// It goes first for half a second at a time. Behind one that waits nobody gets in,
// and it may wait for a data call that takes long, such as one to a slow node: the
// other engines' calls then go on in between. One waits like that at a time: the turns of
// several would follow each other without a gap.
class WriterFirstMutex {
 public:
  // Without `writers_first` it is a std::shared_mutex: for data calls that are writers.
  explicit WriterFirstMutex(bool writers_first) : writers_first_(writers_first) {
    if (!writers_first) return;
    pthread_rwlockattr_t attributes;
    pthread_rwlockattr_init(&attributes);
    pthread_rwlockattr_setkind_np(&attributes, PTHREAD_RWLOCK_PREFER_WRITER_NONRECURSIVE_NP);
    auto* lock = static_cast<pthread_rwlock_t*>(mutex_.native_handle());
    pthread_rwlock_destroy(lock);
    pthread_rwlock_init(lock, &attributes);
    pthread_rwlockattr_destroy(&attributes);
  }

  void lock() {
    if (!writers_first_) return mutex_.lock();
    const std::lock_guard<std::mutex> only_one(waiting_);
    constexpr auto kTurn = std::chrono::milliseconds(500);
    auto* lock = static_cast<pthread_rwlock_t*>(mutex_.native_handle());
    while (true) {
      const auto end = (std::chrono::system_clock::now() + kTurn).time_since_epoch();
      const auto seconds = std::chrono::duration_cast<std::chrono::seconds>(end);
      const timespec until{seconds.count(), std::chrono::nanoseconds(end - seconds).count()};
      if (pthread_rwlock_timedwrlock(lock, &until) == 0) return;
      std::this_thread::sleep_for(kTurn);
    }
  }
  void unlock() { mutex_.unlock(); }
  void lock_shared() { mutex_.lock_shared(); }
  void unlock_shared() { mutex_.unlock_shared(); }

 private:
  std::shared_mutex mutex_;
  std::mutex waiting_;
  const bool writers_first_;
};

}  // namespace mori::umbp::standalone
