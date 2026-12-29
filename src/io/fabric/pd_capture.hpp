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

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <new>
#include <sstream>
#include <string>
#include <utility>

#include "mori/io/common.hpp"
#include "src/io/fabric/pd_shared.hpp"

// Diagnostic for the dedicated ATOM PAGE producer sessions. No extra event query,
// synchronization, per-batch file I/O, or change to the public session/status ABI.
// The native query reads published entries with acquire loads. All clocks are host clocks.
namespace mori::io::fabric::pd {

// No borrowed TransferStatus, device pointer, or session lifetime in a completion.
struct Observation {
  Entry* e{nullptr};

  void Submit(Path path) const noexcept {
    if (!e) return;
    e->path = path;
    e->submittedNs = Now();
  }

  void Settle(Result result) const noexcept {
    Word expected = 0;
    if (e && e->result.compare_exchange_strong(expected, kPublishing, std::memory_order_relaxed)) {
      e->finishedNs = Now();
      e->result.store(static_cast<Word>(result), std::memory_order_release);
    }
  }
};

struct Scope {
  Observation observation;
  ~Scope() {
    if (auto* e = observation.e) {
      // An exception after queuing work can be ambiguous. Never report completion
      // for a call which neither installed callbacks nor returned a terminal result.
      if (!e->submittedNs) observation.Settle(Result::Unknown);
      e->returnedNs.store(Now(), std::memory_order_release);
    }
  }
};

struct Route {
  File* file{nullptr};
  Word src{}, dst{};
  pid_t owner{};

  Observation Begin(const SizeVec& sizes, TransferUniqueId id) const noexcept {
    if (!file || owner != getpid()) return {};
    const Word idx = file->attempts.fetch_add(1, std::memory_order_acq_rel);
    if (idx >= kCapacity) return {};
    Entry* e = &file->entries[idx];
    const Word begin = Now();
    e->beginNs.store(begin, std::memory_order_release);
    // Bound clock-anchor error at sampled points without polling device status.
    if ((idx & 63) == 0) {
      const Word wall = std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::system_clock::now().time_since_epoch())
                            .count();
      const Word end = Now(), offset = file->unixNs - (file->before + file->after) / 2;
      if (wall + 1000000 < begin + offset || wall > end + offset + 1000000)
        file->invalid.fetch_add(1, std::memory_order_relaxed);
    }
    e->src = src;
    e->dst = dst;
    e->uid = id;
    e->segments = sizes.size();
    Word total = 0;
    for (size_t size : sizes) {
      if (size > std::numeric_limits<Word>::max() - total) {
        file->invalid.fetch_add(1, std::memory_order_relaxed);
        return {};
      }
      total += size;
    }
    e->bytes = total;
    return {e};
  }
};

struct Peer {
  std::string prefix, pci, incarnation;
  uint32_t descriptor{};

  bool Matches(const MemoryDesc& desc) const {
    // ATOM uses a fresh random suffix for every process. Pin the first incarnation
    // in memory and invalidate reports if a peer is replaced under its alias.
    const auto& key = desc.engineKey;
    return desc.loc == MemoryLocationType::GPU && desc.id == descriptor &&
           desc.deviceBusId == pci && key.size() == prefix.size() + 8 &&
           key.compare(0, prefix.size(), prefix) == 0 &&
           key.find_first_not_of("0123456789abcdef", prefix.size()) == std::string::npos &&
           (incarnation.empty() || incarnation == key);
  }
};

class Capture {
 public:
  explicit Capture(const char* dir) noexcept {
    if (!dir || dir[0] != '/') return;
    try {
      Initialize(dir);
    } catch (...) {
      // Never let a configuration error abort transport startup.
    }
  }

  Route Select(const EngineKey& engine, const MemoryDesc& local,
               const MemoryDesc& remote) noexcept {
    if (!file_ || owner_ != getpid()) return {};
    try {
      std::lock_guard<std::mutex> lock(mu_);
      if (engine == local.engineKey && engine != remote.engineKey) {
        for (Word p = 0; p < 2; ++p) {
          if (!peers_[p].Matches(local)) continue;
          for (Word d = 0; d < 4; ++d) {
            if (!peers_[2 + d].Matches(remote)) continue;
            peers_[p].incarnation = local.engineKey;
            peers_[2 + d].incarnation = remote.engineKey;
            return {file_, p, d, owner_};
          }
        }
      }
      file_->skippedSessions.fetch_add(1, std::memory_order_relaxed);
    } catch (...) {
      file_->invalid.fetch_add(1, std::memory_order_relaxed);
    }
    return {};
  }

 private:
  struct Fd {
    int value;
    ~Fd() {
      if (value >= 0) close(value);
    }
  };

  void Initialize(const std::string& dir) {
    // Bind reads and exclusive output creation to the checked directory.
    Fd root{open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW)};
    struct stat st{};
    if (root.value < 0 || fstat(root.value, &st) || st.st_uid != geteuid() ||
        (st.st_mode & 07777) != 0700)
      return;
    Fd config{openat(root.value, "peers", O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK)};
    std::array<char, 4096> data{};
    if (config.value < 0 || fstat(config.value, &st) || !S_ISREG(st.st_mode) ||
        st.st_uid != geteuid() || st.st_nlink != 1 || (st.st_mode & 07777) != 0600 ||
        st.st_size <= 0 || static_cast<size_t>(st.st_size) >= data.size() ||
        read(config.value, data.data(), data.size()) != st.st_size ||
        std::memchr(data.data(), 0, st.st_size))
      return;
    std::istringstream in(std::string(data.data(), st.st_size));
    std::string run;
    if (!(in >> run) || !ValidRun(run)) return;
    std::string label, host, tp, dp, id;
    for (size_t i = 0; i < peers_.size(); ++i) {
      Peer& p = peers_[i];
      if (!(in >> label >> host >> tp >> dp >> p.pci >> id)) return;
      auto parsed = std::from_chars(id.data(), id.data() + id.size(), p.descriptor);
      if (parsed.ec != std::errc{} || parsed.ptr != id.data() + id.size()) return;
      const auto want = i < 2 ? "PP" + std::to_string(i) : "DP" + std::to_string(i - 2);
      if (label != want || host.find('+') != std::string::npos || tp != "0" ||
          dp != std::to_string(i < 2 ? 0 : i - 2))
        return;
      p.prefix = "atom:ip:" + host + "+tp:" + tp + "+dp:" + dp + "+";
      for (size_t j = 0; j < i; ++j) {
        if (peers_[j].prefix == p.prefix && peers_[j].pci == p.pci) return;
      }
    }
    if (in >> label) return;

    // Bounded file, one per producer process. Keep the mapping alive to process exit:
    // the session may disappear before an outstanding host completion callback.
    const auto name = "pd-" + std::to_string(Now());
    Fd fd{
        openat(root.value, name.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600)};
    if (fd.value < 0) return;
    void* mem = MAP_FAILED;
    if (posix_fallocate(fd.value, 0, sizeof(File)) == 0)
      mem = mmap(nullptr, sizeof(File), PROT_WRITE | PROT_READ, MAP_SHARED, fd.value, 0);
    if (mem == MAP_FAILED) {
      unlinkat(root.value, name.c_str(), 0);
      return;
    }
    owner_ = getpid();
    file_ = new (mem) File{};
    std::memcpy(file_->run.data(), run.data(), run.size());
    file_->version.store(kFormat, std::memory_order_release);
  }

  std::mutex mu_;
  std::array<Peer, 6> peers_;
  pid_t owner_{};
  File* file_{nullptr};
};

inline Route Select(const EngineKey& engine, const MemoryDesc& local,
                    const MemoryDesc& remote) noexcept {
  static Capture capture(std::getenv("MORI_IO_PD_CAPTURE_DIR"));
  return capture.Select(engine, local, remote);
}

}  // namespace mori::io::fabric::pd
