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

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "umbp/common/pool_clock.h"
#include "umbp/distributed/peer/backend/medium_backend.h"
#include "umbp/distributed/pool/peer_pool.h"
#include "umbp/distributed/transfer/transfer_engine.h"

namespace mori::umbp {

// UMBP's own pool code as a fast model of one node's store, for playing
// recorded traffic against a tier layout and a rule table: a PeerPool over the
// simulator's backends (DRAM/HBM pages, the segment-log SSD), with
//   * no payload: keys and sizes only, every copy is done at once;
//   * a clock the caller moves (SetTime), read by the pool, its rules and
//     every backend alike;
//   * no thread: eviction, queued tier moves and the backends' reapers run
//     when the caller says so (Settle).
// What is stored where, what is evicted, demoted, declined or dropped, and the
// per-class counters are decided by the code a server runs.  What a server
// adds on top is not modelled: transfer and device time, the lag of its
// background threads, a master, other nodes, the L1 pool.
//
// One thread at a time.  An instance holds no file and shares nothing with
// another one, so it can be forked and each copy played on.
class PoolReplay {
 public:
  struct Tier {
    std::string name;
    TierType medium = TierType::DRAM;  // DRAM, HBM or SSD
    uint64_t bytes = 0;
    double high_watermark = 0.95;  // local eviction starts here ...
    double low_watermark = 0.90;   // ... and frees down to here
  };
  struct Config {
    // Hottest first.  The first tier takes the puts; each tier offloads to the
    // next when it evicts, and the last one drops.
    std::vector<Tier> tiers;
    uint64_t page_size = 65536;
    uint64_t ssd_segment_bytes = 0;  // 0: UMBPSsdConfig's default
  };
  // What became of one key of a Put.
  enum PutResult : int {
    kNotStored = 0,  // no room, or the store failed
    kStored = 1,
    kDeclined = 2,      // the class's rule does not admit it
    kAlreadyThere = 3,  // stored before: not written again, recency unchanged
  };
  struct TierUsage {
    std::string name;
    uint64_t capacity_bytes = 0;
    uint64_t used_bytes = 0;
  };

  // Every call that rejects its input throws std::invalid_argument with the
  // reason the pool gave.
  explicit PoolReplay(const Config& config);
  ~PoolReplay();

  // Seconds since the replay began.  Time does not go back: an earlier value
  // is ignored.  Moving it on runs the backends' reapers, which work by time
  // alone; eviction waits for Settle.
  void SetTime(double seconds);
  double Now() const;

  // Stores `keys` as a client's batch put does (allocate, then commit).
  // `sizes` and `tags` hold one value per key or one for all; `labels` one per
  // key or none.  An empty `pool` stores the keys without a class.  An empty
  // `tier` is the entry tier, overflowing to the next as the pool lets it; a
  // tier's name places the keys from that tier on.
  std::vector<int> Put(const std::vector<std::string>& keys, const std::vector<uint64_t>& sizes,
                       const std::string& pool = {}, const std::vector<uint32_t>& tags = {0},
                       const std::vector<uint64_t>& labels = {}, const std::string& tier = {});
  // Reads `keys` as a local reader does: each one found is counted for its
  // class and made the most recent, and nothing is held once the call returns.
  // Per key the index of the tier that served it, -1 for a key not stored.
  std::vector<int> Read(const std::vector<std::string>& keys);
  // The hottest tier holding each key, -1 for none.  Changes nothing.
  std::vector<int> Where(const std::vector<std::string>& keys) const;
  // How many leading keys are stored.  Changes nothing.
  size_t ExistsPrefix(const std::vector<std::string>& keys) const;
  // PoolRules::Retag; returns the keys now in the class.
  size_t Retag(const std::string& pool, const std::vector<std::string>& keys,
               const std::vector<uint32_t>& tags, const std::vector<uint64_t>& labels = {});
  // Drops `keys` from every tier; returns how many were stored.
  size_t Remove(const std::vector<std::string>& keys);

  // Replaces `pool`'s rule table (doc/pool-rules.md).
  void SetRules(const std::string& pool, const std::string& table_json);
  void SetWatermarks(const std::string& tier, double high_watermark, double low_watermark);
  // The document a server's GetPoolRulesState returns.
  std::string State() const;
  std::vector<TierUsage> Usage() const;

  // What a server's background threads would have done by now: the reapers,
  // eviction down to the low watermarks and the moves it queued, until nothing
  // more moves.  Returns the evictions and moves carried out.
  size_t Settle();

 private:
  ManualPoolClock clock_;
  std::unique_ptr<TransferEngine> engine_;  // moves nothing; outlives the backends
  // One backend a tier, registered hottest first: a backend's id is its
  // tier's index.
  BackendRegistry registry_;
  // A put reaches the pool in batches of at most this many pages: what the
  // smallest SSD staging arena takes at once.
  uint64_t put_batch_pages_ = UINT64_MAX;
  std::unique_ptr<PeerPool> pool_;
};

}  // namespace mori::umbp
