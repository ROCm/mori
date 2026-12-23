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

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace mori::umbp {

enum class TierType : int {
  UNKNOWN = 0,
  HBM = 1,
  DRAM = 2,
  SSD = 3,
};

// Upper bound on live storage backends per peer.
//
// Lives here, not on BackendRegistry, because both layers that key on a
// backend id need it and neither may depend on the other: medium_backend.h
// already includes transfer_engine.h, so the transfer layer cannot include the
// backend layer back.  types.h is the shared vocabulary both sides already use.
//
// A backend id is the other half of a buffer address (see BufferMemoryDescBytes)
// and the registry hands them out densely from 0, so this is also the width of
// the reader's per-backend buffer shelves.
//
// Sized for the topology a logical tier policy expands into rather than for one
// backend per TierType: an 8-GPU node whose HBM is declared once expands to
// eight instances, and a policy that also names hot and warm DRAM plus a pair of
// SSDs lands at twelve.  The shelves are vectors, so unused ids cost a pointer
// triple each.
inline constexpr uint32_t kMaxBackendsPerPeer = 16;

// Object bytes [offset, offset + length) a reader will touch; length 0 = all.
struct ObjectExtent {
  uint64_t offset = 0;
  uint64_t length = 0;
  // The bytes of the ranges inside it, where they leave gaps (fewer than `length`); 0: all
  // of it.  What the read takes back; a medium makes the extent readable, less a hole it skips.
  uint64_t ranged_bytes = 0;
  // hole_length != 0: bytes [hole_offset, +hole_length), strictly inside the
  // extent, that the reader does not touch.  A medium may skip them.
  uint64_t hole_offset = 0;
  uint64_t hole_length = 0;
};

// Whether [hole_offset, +hole_length) is nonempty and lies strictly inside
// [offset, +length), leaving bytes on both sides: the only hole a medium may skip
// and a reader may map ranges around.
inline bool HoleStrictlyInside(uint64_t offset, uint64_t length, uint64_t hole_offset,
                               uint64_t hole_length) {
  return hole_length != 0 && hole_offset > offset && hole_length < length &&
         hole_offset - offset < length - hole_length;
}

// [first byte, last byte) of a key's nonempty ranges, plus the widest gap
// between them as its hole (SGLang's packed draft layer sits at the far end of
// the object from layer 0, so their covering window is the whole object).  An
// empty extent means no ranges, or ranges that overflow: let the medium decide.
inline ObjectExtent ReadExtent(const std::vector<size_t>& sizes,
                               const std::vector<size_t>& offsets) {
  thread_local std::vector<std::pair<uint64_t, uint64_t>> spans;  // [begin, end)
  spans.clear();
  bool sorted = true;
  uint64_t bytes = 0;
  for (size_t r = 0; r < sizes.size() && r < offsets.size(); ++r) {
    if (sizes[r] == 0) continue;
    const uint64_t begin = offsets[r];
    if (sizes[r] > std::numeric_limits<uint64_t>::max() - begin) return ObjectExtent{};
    if (!spans.empty() && begin < spans.back().first) sorted = false;
    spans.emplace_back(begin, begin + sizes[r]);
    bytes += sizes[r];
  }
  if (spans.empty()) return ObjectExtent{};
  if (!sorted) std::sort(spans.begin(), spans.end());

  ObjectExtent extent;
  uint64_t covered_end = spans.front().second;
  for (size_t i = 1; i < spans.size(); ++i) {
    if (spans[i].first > covered_end && spans[i].first - covered_end > extent.hole_length) {
      extent.hole_offset = covered_end;
      extent.hole_length = spans[i].first - covered_end;
    }
    covered_end = std::max(covered_end, spans[i].second);
  }
  extent.offset = spans.front().first;
  extent.length = covered_end - extent.offset;
  extent.ranged_bytes = bytes < extent.length ? bytes : 0;
  return extent;
}

struct TierCapacity {
  uint64_t total_bytes = 0;
  uint64_t available_bytes = 0;
  // Largest single value the tier can currently admit. Zero means
  // available_bytes for backward-compatible single-backend reports.
  uint64_t max_allocatable_bytes = 0;
  // Hard limit for one value: the free bytes, the capacity and the staging buffer
  // of one backend.  It does not count the largest free range.  So a value over
  // max_allocatable_bytes but not over this limit can fit after the owner evicts.
  // For a tier with more than one backend, it is the limit of the largest one.
  // Zero means "not reported".
  uint64_t object_limit_bytes = 0;
  // The backend refused a write of this size and needs a free range this large.
  // PeerPool runs one eviction pass for it, also under the high watermark.
  // 0 means no need.  This value stays on the peer.  The master does not get it.
  uint64_t contiguous_need_bytes = 0;
};

// Slots to reserve in a per-key index over a paged tier.  A key takes at least a
// page, so this bounds the index and a rehash of millions of keys never runs
// under the index's lock.  The cap spares a fine-grained pool from paying for
// keys it will not hold.
inline uint64_t KeyIndexReserve(uint64_t total_bytes, uint64_t page_size) {
  constexpr uint64_t kMaxReservedKeys = 64ULL << 20;
  if (page_size == 0) return 0;
  const uint64_t pages = total_bytes / page_size;
  return pages < kMaxReservedKeys ? pages : kMaxReservedKeys;
}

struct LogicalTierCapacity {
  TierType representative_tier = TierType::UNKNOWN;
  TierCapacity capacity;
  bool put_eligible = false;
  // What the watermark comparison actually reads: the highest utilization among
  // this tier's own backends. `capacity` aggregates instead, and for the entry
  // tier it aggregates every tier reachable by offload, so neither of its
  // ratios can be checked against this tier's watermarks.
  double peak_member_utilization = 0.0;
  // Smaller objects would land only on members whose min_object_size they are under.
  uint64_t min_object_bytes = 0;
};

struct TierTransitionMetrics {
  uint64_t attempted = 0;
  uint64_t succeeded = 0;
  uint64_t failed = 0;
  uint64_t dropped = 0;         // evicted copies whose demotion never landed (lost keys)
  uint64_t retried = 0;         // eviction demotions re-queued after a retryable failure
  uint64_t promote_failed = 0;  // of `failed`, promotions (the read stays on the source)
  uint64_t offloaded_bytes = 0;
  uint64_t promoted_bytes = 0;
  std::map<std::string, uint64_t> read_bytes;   // read off each source medium, by TierTypeName
  std::map<std::string, uint64_t> write_bytes;  // committed into each target medium
};

// Local watermark eviction counters; bytes freed are counted by
// InstrumentedBackend.
struct LocalEvictionMetrics {
  uint64_t rounds = 0;        // passes that found a backend over its high watermark
  uint64_t keys = 0;          // keys dropped or queued for demotion
  uint64_t no_candidate = 0;  // passes where every key was leased or pinned
  uint64_t stalled = 0;       // batches that freed nothing; the next wake retries
  uint64_t master_keys = 0;   // of `keys`, those the candidate source ranked
};

// The eviction watermarks in force for one locally evicting backend, the pair
// it started with, and how many times the pair has been replaced since
// (SetEvictionWatermarks): 0 = as started.
struct EvictionWatermarks {
  std::string backend;
  TierType tier = TierType::UNKNOWN;
  double high = 0.0;
  double low = 0.0;
  double high_at_start = 0.0;
  double low_at_start = 0.0;
  uint64_t version = 0;
};

// One stored object of a pool-rules class, as ListPoolObjects gives it: 32 bytes,
// little-endian, no key and no content.
struct PoolObjectRecord {
  uint64_t label;    // the name its caller gave it with its class (BatchSetKeyClass); 0 = none
  uint64_t bytes;    // what it occupies
  uint32_t tag;      // its class
  uint32_t idle_ms;  // since its last use; saturates
  uint32_t age_ms;   // since it was stored; saturates
  uint16_t reads;    // since it was stored; saturates
  uint8_t pool;      // index into PoolObjectPage::pools; 255 = a pool past the 255th, not named
  uint8_t tier;      // TierType
};
static_assert(sizeof(PoolObjectRecord) == 32, "the listing's record is 32 bytes");

// One step of a listing of the stored objects (IUMBPClient::ListPoolObjects).
struct PoolObjectPage {
  std::string records;             // PoolObjectRecord x n
  uint64_t cursor = 0;             // where the next call goes on
  uint64_t epoch = 0;              // the shape of the key table this listing walks
  bool done = false;               // the walk reached the end
  bool restarted = false;          // the table was rebuilt: `records` starts over from here
  std::vector<std::string> pools;  // pool names, by PoolObjectRecord::pool: the first 255
  double now_unix_s = 0;           // when the last slice was taken
  uint64_t max_hold_ns = 0;        // the longest one slice held the rules lock
  uint64_t slices = 0;             // lock holds this page took
};

struct ExternalKvHitCountEntry {
  std::string hash;
  uint64_t hit_count_total = 0;
};

// In the master-as-advisor design, Location is a (node_id, tier) handle.
// The peer is the canonical owner of every per-key page set; master holds
// no per-key page state, so location_id is gone.  `size` is carried so
// the read path can size its RDMA buffer without a separate Resolve.
struct Location {
  std::string node_id;
  uint64_t size = 0;
  TierType tier = TierType::UNKNOWN;
  std::string logical_tier;

  bool operator==(const Location& other) const {
    return node_id == other.node_id && size == other.size && tier == other.tier &&
           logical_tier == other.logical_tier;
  }
};

// Eviction and overload accounting use a separate capacity bucket for each node and tier.
struct NodeTierKey {
  std::string node_id;
  TierType tier;
  bool operator<(const NodeTierKey& o) const {
    if (node_id != o.node_id) return node_id < o.node_id;
    return tier < o.tier;
  }
  bool operator==(const NodeTierKey& o) const { return node_id == o.node_id && tier == o.tier; }
};

// Number of *distinct* hashes across tier buckets (size of the union): a hash
// held on both HBM and DRAM counts once.  Shared by every match-result type.
inline size_t CountDistinctHashes(
    const std::map<TierType, std::vector<std::string>>& hashes_by_tier) {
  std::unordered_set<std::string_view> seen;
  for (const auto& [tier, hashes] : hashes_by_tier) {
    for (const auto& h : hashes) seen.insert(h);
  }
  return seen.size();
}

// One node's external-KV match result, grouped by tier.  A single hash may
// appear in MORE THAN ONE tier bucket when a node holds multiple physical
// copies (e.g. HBM + DRAM mirror).  std::map iterates in sorted TierType
// order, so the first non-empty bucket is the fastest available tier.
struct NodeMatch {
  std::string node_id;
  std::map<TierType, std::vector<std::string>> hashes_by_tier;

  size_t MatchedHashCount() const { return CountDistinctHashes(hashes_by_tier); }
};

enum class ClientStatus : int {
  UNKNOWN = 0,
  ALIVE = 1,
  EXPIRED = 2,
};

// Per-key inspection snapshot. The master stores recency and access count atomically.
struct BlockMetrics {
  std::chrono::system_clock::time_point created_at;
  std::chrono::system_clock::time_point last_accessed_at;
  uint64_t access_count = 0;
};

// The metadata store enumerates eligible copies for MasterEvictStrategy.
struct EvictionCandidate {
  std::string key;
  Location location;
  std::chrono::system_clock::time_point last_accessed_at;
  uint64_t size;
};

// One master eviction decision: free `key`'s copy on the `tier` medium.
struct EvictionVictim {
  std::string key;
  TierType tier = TierType::UNKNOWN;

  bool operator==(const EvictionVictim& other) const {
    return key == other.key && tier == other.tier;
  }
};

// A key offered for local eviction, with the bytes it frees as its medium charges them
// (whole pages on a page medium; a record of a file or whole blocks of a device on an SSD).
struct EvictionOffer {
  std::string key;
  uint64_t bytes = 0;
  // Milliseconds since the key was last used, or -1 when the medium does not
  // keep that (its order then stands as offered).
  int64_t idle_ms = -1;

  bool operator==(const EvictionOffer& other) const {
    return key == other.key && bytes == other.bytes;
  }
};

/// The class of the keys in one put (doc/pool-rules.md): a pool, a name of the
/// caller's choosing, and one opaque tag per key or a single tag for all of
/// them.  UMBP interprets neither; it applies the pool's rule for the tag.  An
/// empty pool gives the keys no class: they are stored and managed as they
/// are without pool rules.
struct KeyClasses {
  std::string pool;
  std::vector<uint32_t> tags;
  // One 64-bit name per key, or none: kept with the key and given back by
  // ListPoolObjects.  UMBP never reads it.  Labels that do not fit the batch
  // (another count than its keys) are ignored whole, as BatchSetKeyClass
  // ignores them.  Not carried by a put the master routes to another node.
  std::vector<uint64_t> labels;

  bool Any() const { return !pool.empty(); }
  // Whether the tags fit a put of `keys` keys.
  bool Fits(size_t keys) const { return pool.empty() || tags.size() == 1 || tags.size() == keys; }
  uint32_t TagAt(size_t i) const { return tags.size() == 1 ? tags[0] : tags[i]; }
  // Key `i`'s label in a put of `keys` keys; 0 when the labels do not fit it.
  uint64_t LabelAt(size_t i, size_t keys) const { return labels.size() == keys ? labels[i] : 0; }
};

/// What a process that keeps a faster cache of its own above this node's store
/// (the L1 GPU pools of the standalone server) asks of the store's eviction on
/// this node.  The store stays the one that decides when it evicts and does
/// the evicting; these only let it choose better victims and say what it took.
/// Every hook is called from the store's eviction threads with none of the
/// store's locks held, and may be called from several threads at once.
struct LocalEvictionHooks {
  /// Keys the store should drop first when it has to free `bytes` of `tier`:
  /// objects the caller still holds in its own cache, so nothing is lost with
  /// them.  They are dropped, not moved to a lower tier, and not asked for while
  /// that has room and the moves keep up.  One that is on another medium is
  /// passed over.
  /// The hottest first; fewer than asked for, or none, is fine -- the store's
  /// own order covers the rest.  Empty function: the store's own order only.
  /// Asked on the store's eviction thread, each time the last answer runs out:
  /// it must answer in bounded time, a fraction of a second at most (the L1
  /// pools may ask the master what other servers hold).
  std::function<std::vector<EvictionOffer>(TierType tier, uint64_t bytes)> candidates;
  /// The store is about to drop `keys` from this node (they may still be
  /// readable until `dropped` comes).
  std::function<void(const std::vector<std::string>& keys)> will_drop;
  /// What became of the keys last named to `will_drop`, and of keys a failed
  /// demotion dropped: gone[i] says no copy of keys[i] is left on this node.
  std::function<void(const std::vector<std::string>& keys, const std::vector<bool>& gone)> dropped;
  /// Everything stored on this node was removed (`Clear`).
  std::function<void()> cleared;
};

// Ordering hint for IMasterMetadataStore::EnumerateEvictionCandidates.  This is
// a performance affordance, NOT eviction policy: it only tells the store what
// order to return rows in, so it can return the cheapest top-N rows instead of
// every candidate.  The actual victim decision belongs to MasterEvictStrategy.
enum class EvictionOrder : int {
  kNone = 0,                   // no ordering guarantee; store returns in any order
  kLeastRecentlyAccessed = 1,  // oldest last_accessed_at first
};

// What a RegisterMemory call is asking for.
//
// Registering is not only about pinning: it is also what lets a range be
// described by its region's base instead of its own address, which is what
// collapses a batch of ranges into one transfer plan rather than one per range.
// A region that will only ever be copied locally still wants that, but has no
// use for an RDMA MR — and for an IPC-imported ROCm mapping the dmabuf fallback
// is unsafe — so the two halves are separable.
enum class MemoryRegistration : int {
  kPinned = 0,         // record it and export it to the IO engine
  kLocalCopyOnly = 1,  // record it only; no MR, no dmabuf export
};

// Structured form of one (buffer_index, page_index) slot.  Used by the
// peer DRAM/HBM allocator to describe which page slot a write should
// land in, and by ResolveKey responses to tell readers where to RDMA
// from.  Master never sees this type — it's a peer-internal handle.
struct PageLocation {
  uint32_t buffer_index = 0;
  uint32_t page_index = 0;

  bool operator==(const PageLocation& other) const {
    return buffer_index == other.buffer_index && page_index == other.page_index;
  }
  bool operator!=(const PageLocation& other) const { return !(*this == other); }
  bool operator<(const PageLocation& other) const {
    if (buffer_index != other.buffer_index) return buffer_index < other.buffer_index;
    return page_index < other.page_index;
  }
};

// One peer-side buffer's RDMA MemoryDesc bytes plus the address it lives at.
// Returned by the backends and the peer service in AllocateSlot / ResolveKey /
// GetPeerInfo responses so the Client can hydrate its peer-side
// (backend_id, buffer_index) -> MemoryDesc cache in a single batch.
//
// BACKENDS LEAVE backend_id AT 0 AND MUST NOT SET IT.  Every backend numbers
// its buffers from 0 and knows nothing of its peers; the peer service stamps
// the owning backend on the way out (see BufferMemoryDesc in umbp.proto for why
// buffer_index alone is not an address).  Keeping the stamp at the wire
// boundary is what lets a new backend be correct by construction.
struct BufferMemoryDescBytes {
  uint32_t buffer_index = 0;
  std::vector<uint8_t> desc_bytes;
  uint32_t backend_id = 0;
};

// One mutation in a peer's owned-key set, shipped via Heartbeat.  Mirrors
// the wire-level umbp::KvEvent — kept as a plain C++ struct so the peer
// allocator (and its unit tests) do not have to depend on the generated
// proto headers.
struct KvEvent {
  enum class Kind : int { ADD = 0, REMOVE = 1 };
  Kind kind = Kind::ADD;
  std::string key;
  TierType tier = TierType::UNKNOWN;
  uint64_t size = 0;  // ADD only; REMOVE leaves this 0
  std::string logical_tier;
};

struct EventBundle {
  uint64_t seq = 0;
  std::vector<KvEvent> events;
};

// Master-side snapshot of one peer node.  In the master-as-advisor design
// master holds no allocator state — capacity is whatever the peer most
// recently reported.  `last_applied_seq` is the last heartbeat sequence
// number whose events have been applied to the index; used to detect
// gaps and trigger a full sync.
struct ClientRecord {
  std::string node_id;
  std::string node_address;
  ClientStatus status = ClientStatus::UNKNOWN;
  std::chrono::system_clock::time_point last_heartbeat;
  std::chrono::system_clock::time_point registered_at;
  std::map<TierType, TierCapacity> tier_capacities;
  std::map<std::string, LogicalTierCapacity> logical_tier_capacities;

  std::string peer_address;
  std::vector<uint8_t> engine_desc_bytes;

  uint64_t last_applied_seq = 0;

  // Opaque key=value labels supplied at registration (e.g. "sgl_role=prefill").
  // Attached to all metrics reported by this node so Prometheus queries can
  // filter/group by role or other client attributes.
  std::vector<std::string> tags;
};

// Input to IMasterMetadataStore::RegisterClient. Deliberately omits
// last_heartbeat / registered_at / status / last_applied_seq: those are owned
// by the store and derived from the `now` argument the caller passes alongside
// this struct. Keeping them off the input removes the "did the caller bother to
// set these?" ambiguity.
struct ClientRegistration {
  std::string node_id;
  std::string node_address;
  std::map<TierType, TierCapacity> tier_capacities;
  std::map<std::string, LogicalTierCapacity> logical_tier_capacities;
  std::string peer_address;
  std::vector<uint8_t> engine_desc_bytes;
  std::vector<std::string> tags;
};

// Result of IMasterMetadataStore::ApplyHeartbeat. APPLIED = events accepted,
// registry updated, acked_seq advanced to the request's seq. SEQ_GAP = peer's
// seq is not last_applied_seq + 1; caller responds with a full-sync request and
// acked_seq echoes the previously applied seq so the peer reships. UNKNOWN = no
// record for node_id (peer must re-register).
struct HeartbeatResult {
  enum Status { APPLIED, SEQ_GAP, UNKNOWN };
  Status status;
  uint64_t acked_seq;  // meaningful for APPLIED and SEQ_GAP
};

// Helpers for logging
inline const char* TierTypeName(TierType t) {
  switch (t) {
    case TierType::HBM:
      return "HBM";
    case TierType::DRAM:
      return "DRAM";
    case TierType::SSD:
      return "SSD";
    default:
      return "UNKNOWN";
  }
}

// Stable name used when legacy one-backend configuration is lowered into the
// named multi-backend model.
inline const char* DefaultBackendInstanceName(TierType t) {
  switch (t) {
    case TierType::HBM:
      return "hbm";
    case TierType::DRAM:
      return "dram";
    case TierType::SSD:
      return "ssd";
    default:
      return "unknown";
  }
}

inline const char* ClientStatusName(ClientStatus s) {
  switch (s) {
    case ClientStatus::ALIVE:
      return "ALIVE";
    case ClientStatus::EXPIRED:
      return "EXPIRED";
    default:
      return "UNKNOWN";
  }
}

}  // namespace mori::umbp
