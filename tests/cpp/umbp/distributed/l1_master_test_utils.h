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

// What the tests of the L1 master share (test_l1_master, test_l1_master_rpc):
// pools over host bytes that pass for FABRIC memory, a store every server
// writes to, and a peer that is another pool manager in the same process.
#pragma once

#include <atomic>
#include <chrono>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "umbp/l1/l1_pool.h"

namespace mori::umbp::l1 {

inline constexpr uint32_t kSlots = 8;
inline constexpr uint64_t kBytes = 160;
inline const Layout kLayout{kSlots, {{0, 16}, {128, 4}}};
using Arenas = std::map<std::string, std::vector<unsigned char>>;

// A FABRIC descriptor as the pools check it; no HIP handle is ever opened.
inline std::string Descriptor(unsigned char token, uint64_t bytes) {
  std::string out = "L1FBR001";
  out.append(64, static_cast<char>(token));
  for (uint64_t field : {bytes, uint64_t{0}, bytes, uint64_t{2}, uint64_t{4}})
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<char>(field >> (8 * i)));
  out += "test";
  return out;
}

class TestMemory final : public MemoryApi {
 public:
  explicit TestMemory(std::shared_ptr<Arenas> arenas) : arenas_(std::move(arenas)) {}
  bool SupportsFabric() const override { return true; }
  bool Allocate(int, uint64_t, void**, ExportedMemory*, std::string*) override { return false; }
  void Free(int, void*, uint64_t) override {}
  bool Import(int, const std::string& handle, uint64_t offset, void** base, void** mapped,
              std::string* error) override {
    if (arenas_->count(handle) == 0) {
      *error = "unknown handle";
      return false;
    }
    *mapped = arenas_->at(handle).data();
    *base = static_cast<unsigned char*>(*mapped) + offset;
    return true;
  }
  void Unimport(int, void*) override {
    if (on_unimport) on_unimport();
  }
  bool Copy(int, void* dst, int, const void* src, uint64_t bytes, std::string*) override {
    std::memcpy(dst, src, bytes);
    return true;
  }
  bool Synchronize(int, std::string*) override { return true; }
  // Called while a pool's memory is being given back, with no lock held.
  std::function<void()> on_unimport;

 private:
  std::shared_ptr<Arenas> arenas_;
};

// The store every server writes to and reads from.
class SharedStore final : public BackingStore {
 public:
  bool AddMemory(void*, uint64_t, int, std::string*, const ExternalMemory* = nullptr) override {
    return true;
  }
  void RemoveMemory(void*) override {}
  std::vector<bool> Write(const std::string&, const std::vector<Block>& blocks) override {
    while (hold_writes) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    std::vector<bool> out;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      for (const auto& block : blocks) {
        ++offers_[block.key];
        out.push_back(!refuse);
        if (refuse || (unheard_.count(block.key) != 0 && !evicting)) continue;
        keys_.insert(block.key);
      }
    }
    while (hold_answers) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    return out;
  }
  std::vector<bool> Read(const std::string&, const std::vector<Block>& blocks) override {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<bool> out;
    for (const auto& block : blocks) {
      out.push_back(keys_.count(block.key) != 0);
      if (!out.back()) continue;
      for (const auto& fragment : block.fragments)
        std::memset(fragment.address, 91, fragment.bytes);
    }
    return out;
  }
  std::vector<bool> Contains(const std::string&, const std::vector<std::string>& keys) override {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<bool> out;
    for (const auto& key : keys) out.push_back(keys_.count(key) != 0);
    return out;
  }
  // Load and remove: the store gives the copy up.
  std::vector<bool> Remove(const std::string&, const std::vector<std::string>& keys) override {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<bool> out;
    for (const auto& key : keys) {
      out.push_back(keys_.erase(key) != 0);
      if (!out.back()) continue;
      removed_.push_back(key);
      if (index_lags) ++unheard_[key];
    }
    return out;
  }
  // The keys given up at a server's request since the last call: what the
  // node that had the copy reports to the master with its next heartbeat.
  std::vector<std::string> TakeRemoved() {
    std::lock_guard<std::mutex> lock(mutex_);
    return std::exchange(removed_, {});
  }
  bool Has(const std::string& key) {
    std::lock_guard<std::mutex> lock(mutex_);
    return keys_.count(key) != 0;
  }
  // A copy another server wrote.
  void Seed(const std::string& key) {
    std::lock_guard<std::mutex> lock(mutex_);
    keys_.insert(key);
  }
  // As another node's eviction: the copy goes and this process hears nothing.
  void Erase(const std::string& key) {
    std::lock_guard<std::mutex> lock(mutex_);
    keys_.erase(key);
  }
  // The master has not heard yet that the copy is gone: its index has the key,
  // and a write is answered "already there" without storing anything.
  void EraseUnheard(const std::string& key) {
    std::lock_guard<std::mutex> lock(mutex_);
    keys_.erase(key);
    ++unheard_[key];
  }
  void Heard(const std::string& key) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto drops = unheard_.find(key);
    if (drops != unheard_.end() && --drops->second == 0) unheard_.erase(drops);
  }
  int Offers(const std::string& key) {
    std::lock_guard<std::mutex> lock(mutex_);
    return offers_[key];
  }
  std::atomic<bool> refuse{false};
  std::atomic<bool> hold_writes{false};   // a write waits in the store until this is cleared
  std::atomic<bool> hold_answers{false};  // and so does what the store says of one it has done
  // Writes store what they are given, whatever the index says: an eviction that
  // cannot wait for the master to hear is the known window.
  std::atomic<bool> evicting{false};
  std::atomic<bool> index_lags{false};  // a key given up by `Remove` is unheard of as well

 private:
  std::mutex mutex_;
  std::set<std::string> keys_;
  std::map<std::string, int> unheard_;  // drops of the key the index has not heard of
  std::map<std::string, int> offers_;
  std::vector<std::string> removed_;
};

// A peer that holds nothing: a server reads from somebody, as every server
// that takes part does, without the test caring whom.
class NoPeer final : public PeerApi {
 public:
  PeerProbeResult Probe(const std::string&, const std::vector<std::string>&,
                        const std::vector<uint64_t>&, const std::string& = "") override {
    return {};
  }
  PeerReadResult AcquireRead(const PeerReadRequest&) override {
    PeerReadResult result;
    result.status = Status::Error("no such peer");
    return result;
  }
  PeerReleaseResult ReleaseRead(const std::string&, const std::string&, bool) override {
    return {};
  }
};

// Another server of this process, and how often it was called.
class LoopPeer final : public PeerApi {
 public:
  explicit LoopPeer(PoolManager* owner) : owner(owner) {}
  PeerProbeResult Probe(const std::string& group, const std::vector<std::string>& keys,
                        const std::vector<uint64_t>& units,
                        const std::string& layout = "") override {
    ++probes;
    if (down) return {Status::Error("unreachable")};
    if (takes_less && keys.size() > 128) {
      return {Status::Error("oversized request"), owner->Incarnation()};
    }
    auto result = owner->Probe(group, keys, units, layout);
    if (takes_less) result.max_keys = 0;
    return result;
  }
  PeerReadResult AcquireRead(const PeerReadRequest& request) override {
    ++reads;
    if (down) return {Status::Error("unreachable")};
    if (takes_less && request.keys.size() > 128) {
      return {Status::Error("oversized request"), owner->Incarnation()};
    }
    return owner->AcquireRead(request);
  }
  PeerReleaseResult ReleaseRead(const std::string& op, const std::string& incarnation,
                                bool drained) override {
    if (down) return {Status::Error("unreachable"), {}};
    return {owner->ReleaseRead(op, incarnation, drained), owner->Incarnation()};
  }
  PoolManager* owner;
  std::atomic<int> probes{0};
  std::atomic<int> reads{0};
  std::atomic<bool> down{false};
  // A server from before it said how many keys it takes: it takes 128.
  std::atomic<bool> takes_less{false};
};

}  // namespace mori::umbp::l1
