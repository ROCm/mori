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

// Lets the owner of GPU memory stop a peer on the same node from copying into it.
//
// The peer writes through its own IPC mapping of the memory. Neither HIP nor the kernel lets
// the owner revoke that mapping, so the two sides share a page (the gate) instead:
//
//   peer, for each transfer:   ++inFlight; if (closed) { --inFlight; refuse; }
//                              submit; --inFlight once the GPU has finished it
//   owner, to fence:           closed = 1; safe once inFlight == 0
//
// Both sides' accesses are sequentially consistent, so either the peer sees the gate closed or
// the owner sees the transfer. A peer that is stopped anywhere in this sequence and resumes
// later cannot slip a copy past the owner. A peer that is stopped with a transfer counted
// leaves the owner without an answer. That one is safe only once the kernel has destroyed the
// peer's GPU queues, which the owner sees by the peer's KFD process entry disappearing.
//
// No HIP here, so that this can be tested without a GPU.

#include <sys/types.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace mori {
namespace io {
namespace xgmi {

// Names one XgmiBackend instance, and is the address of its gate server. Drawn at random.
using GateId = std::array<uint8_t, 16>;

// The part of a gate both sides touch. Lives in a page of a memfd the owner creates.
struct GatePage {
  static constexpr uint32_t kMagic = 0x4d584754;  // "MXGT"
  static constexpr uint32_t kVersion = 1;

  uint32_t magic{kMagic};
  uint32_t version{kVersion};
  // Set by the owner: new transfers are refused.
  std::atomic<uint32_t> closed{0};
  // Set by the peer: it goes through this gate from now on, for every transfer.
  std::atomic<uint32_t> attached{0};
  // Set by the peer: it has closed its mappings and will not use this gate again.
  std::atomic<uint32_t> detached{0};
  // Transfers the peer admitted and has not yet seen finish on the GPU.
  alignas(64) std::atomic<uint64_t> inFlight{0};

  // Counts a transfer in. False, with nothing counted, when the gate is closed.
  bool Enter() {
    inFlight.fetch_add(1, std::memory_order_seq_cst);
    if (closed.load(std::memory_order_seq_cst) == 0) return true;
    Leave();
    return false;
  }
  void Leave() { inFlight.fetch_sub(1, std::memory_order_seq_cst); }
  bool Closed() const { return closed.load(std::memory_order_seq_cst) != 0; }
  // Only an answer once the gate is closed.
  bool Drained() const { return inFlight.load(std::memory_order_seq_cst) == 0; }
};
static_assert(std::atomic<uint32_t>::is_always_lock_free);
static_assert(std::atomic<uint64_t>::is_always_lock_free);

// Where KFD lists the processes that use a GPU, one directory per host pid.
constexpr const char* kKfdProcDir = "/sys/class/kfd/kfd/proc";

// Watches one process's KFD entry. The kernel removes the entry last: after it has unmapped the
// process's queues from the hardware and, if that failed, after the GPU reset it schedules then.
// It does not look whether that reset succeeded. The exit of the process itself is no proof: since
// Linux 6.x its queues are destroyed by a kernel worker some time after that.
class KfdProcessWatch {
 public:
  // Nullopt when the entry cannot be seen.
  static std::optional<KfdProcessWatch> Open(const std::string& kfdProcDir, pid_t hostPid);

  // True once the entry is gone, also when the pid has a new one. False when unsure.
  bool Gone() const;
  pid_t HostPid() const { return hostPid_; }

 private:
  std::string kfdProcDir_;
  pid_t hostPid_{0};
  uint64_t inode_{0};
};

// The owner's side: hands a gate to each peer that asks for one, and answers whether a peer
// can still reach this engine's memory.
class GateServer {
 public:
  explicit GateServer(std::string kfdProcDir = kKfdProcDir);
  ~GateServer();
  GateServer(const GateServer&) = delete;
  GateServer& operator=(const GateServer&) = delete;

  const GateId& Id() const { return id_; }
  // False when no peer can attach; every fence then reports its peer as not cut off.
  bool Running() const { return listenFd_ >= 0; }

  // Closes the peer's gates, and every gate it is given until Open.
  void Close(const std::string& peerKey);
  void Open(const std::string& peerKey);

  // Whether the peer ever took a gate and may still use it.
  bool HasAttached(const std::string& peerKey);

  struct Verdict {
    bool safe{false};
    // Gates of the peer that let nothing through any more.
    int gatesClosed{0};
    // Gates of the peer that still may.
    int gatesFailed{0};
    // Whether waiting may make it safe: transfers through its gates are all that is missing.
    bool canChange{true};
    // Why it is not safe.
    std::string reason;
  };
  // Whether the peer can no longer reach this engine's memory: neither through a gate it was
  // given nor, for those of `incarnations`, without one. An incarnation without an id is one that
  // knows no gates. Not safe for a peer that has neither. Meaningful after Close.
  Verdict Check(const std::string& peerKey, const std::vector<std::optional<GateId>>& incarnations);

 private:
  struct Attachment {
    GateId peer{};
    std::shared_ptr<GatePage> page;
    std::optional<KfdProcessWatch> process;
    bool gone{false};
  };
  struct Peer {
    std::vector<Attachment> attachments;
    // Incarnations that never copy without a gate: they were seen to go through one, which
    // they keep to, or their process is gone.
    std::set<GateId> settledIds;
  };

  void Serve();
  void HandleConnection(int fd);
  // Whether nothing can come through this gate any more.
  static bool IsSafe(Attachment* attachment);

  const std::string kfdProcDir_;
  GateId id_{};
  int listenFd_{-1};
  int stopFd_{-1};
  std::thread thread_;

  std::mutex mu_;
  std::unordered_map<std::string, Peer> peers_;
  std::unordered_set<std::string> closedKeys_;
};

// The descriptor bytes that tell peers a backend's gate id, and their inverse. Nullopt for a
// backend that knows no gates.
std::vector<uint8_t> EncodeGateBlob(const GateId& id);
std::optional<GateId> DecodeGateBlob(const std::vector<uint8_t>& blob);

// The peer's side: asks the owner `server` for a gate, for the backend `self` of engine
// `selfKey`. Waits for the owner to answer, so call it with no lock held. The owner counts on the
// gate once the caller sets `attached`, which it does when every later transfer to the owner goes
// through it; a gate that is not taken may just be dropped. Null, with the reason in `error`,
// when there is none. `unreachable` then tells whether no such server
// exists in this network namespace, as opposed to one that did not answer this time.
std::shared_ptr<GatePage> AttachGate(const GateId& server, const GateId& self,
                                     const std::string& selfKey, std::string* error,
                                     bool* unreachable = nullptr);

}  // namespace xgmi
}  // namespace io
}  // namespace mori
