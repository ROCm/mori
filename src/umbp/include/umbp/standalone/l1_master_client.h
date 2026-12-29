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

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "umbp/l1/l1_pool.h"

namespace mori::umbp::standalone {

// A server's side of the master's L1 directory (doc/design-l1-master.md).
//
// One thread hands the master what the pools queued for it
// (`PoolManager::TakeMasterEvents`) and applies what it answers
// (`ApplyMasterReply`), a batch at a time: every `interval` while nothing
// happens, every `busy_interval` while something does, and at once while
// either side has more than one batch carries. A batch that gets no answer
// is said again; after `lost_after` without one the pools are told the master
// is gone (`MasterLost`: they write every last copy themselves), and the
// master is only probed until it answers again, when a new session starts
// from what the pools hold. A master that does not know the call is probed
// at a longer interval.
//
// Two calls are made on other threads: `Locate` on a fetch's, and `Duplicates`
// on the one the store evicts on. Neither waits longer than its deadline or is
// made while the master does not answer, and each is left alone for a while
// after it failed.
class L1MasterClient final : public l1::MasterApi {
 public:
  struct Config {
    std::string master_address;
    std::string node_id;
    // Where the other servers reach this one's L1 service, and theirs as this
    // server lists them (UMBP_L1_PEERS, in `PoolManager::ConfigurePeers`
    // order): the master names holders by these.
    std::string l1_address;
    std::vector<std::string> peer_addresses;
    // A last copy no other server has ever held is not written: on a decode
    // server, what it generated.
    bool skips_unshared = false;
    std::chrono::milliseconds interval{50};
    std::chrono::milliseconds busy_interval{5};
    std::chrono::milliseconds call_deadline{1000};
    std::chrono::milliseconds lost_after{2000};
    std::chrono::milliseconds probe_interval{1000};
    std::chrono::milliseconds unsupported_interval{30000};
    std::chrono::milliseconds stop_deadline{200};
    std::chrono::milliseconds locate_deadline{200};
    std::chrono::milliseconds locate_retry{5000};
    // How long this node's store keeps what was looked up or read in it: what
    // the master names it is at least as long in a pool, or in the store.
    std::chrono::milliseconds duplicate_age{5000};
    std::chrono::milliseconds duplicates_deadline{200};
    std::chrono::milliseconds duplicates_retry{1000};
  };

  // `pools` must outlive the client's thread: `Stop` before it goes.
  L1MasterClient(Config config, l1::PoolManager* pools);
  ~L1MasterClient() override;

  L1MasterClient(const L1MasterClient&) = delete;
  L1MasterClient& operator=(const L1MasterClient&) = delete;

  void Start();
  // Ends the thread, and the session: the master takes back at once what it
  // left to others on this server's account, and the pools write every last
  // copy themselves again.
  void Stop();

  bool Locate(const std::string& space, const std::vector<std::string>& keys,
              std::vector<uint32_t>* holders, uint32_t* unknown) override;
  bool Duplicates(size_t max_keys, l1::StoreMedium medium,
                  std::vector<l1::MasterReply::Keys>* named) override;

  // Whether the last batch was answered, and how many have been: for tests
  // and logs.
  bool Connected() const { return connected_.load(std::memory_order_relaxed); }
  uint64_t Answered() const { return answered_.load(std::memory_order_relaxed); }

 private:
  void Run();
  // Whether to go on: false once stopped. Waits `time` unless woken.
  bool Wait(std::chrono::milliseconds time);

  const Config config_;
  l1::PoolManager* const pools_;
  std::shared_ptr<void> stub_;  // ::umbp::UMBPMaster::Stub
  // By address: the places it has in `peer_addresses`, a bit each.
  std::unordered_map<std::string, uint32_t> peer_bits_;
  std::atomic<bool> connected_{false};
  std::atomic<uint64_t> answered_{0};
  std::atomic<int64_t> locate_not_before_ns_{0};
  std::atomic<int64_t> duplicates_not_before_ns_{0};
  std::mutex mutex_;
  std::condition_variable wake_;
  bool stopping_ = false;
  std::thread thread_;
};

}  // namespace mori::umbp::standalone
