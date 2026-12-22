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

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

#include "mori/io/enum.hpp"
#include "umbp/common/config.h"
#include "umbp/distributed/types.h"

namespace mori::io {
struct MemoryDesc;
}

namespace mori::umbp {

enum class UMBPDeploymentMode : int {
  // No client reports Local any more: the local backend is gone and an
  // embedded deployment is a DistributedClient with no master, which reports
  // Distributed (config alone decides what a process is -- an embedded store
  // is not a different implementation).  The value is kept, and kept at 0, so
  // an out-of-tree consumer that names it still compiles and so the
  // STANDALONE_BACKEND_LOCAL wire value keeps its meaning; treat receiving it
  // as "a server older than this change".
  Local = 0,
  StandaloneProcess = 1,
  Distributed = 2,
};

/// Abstract interface for UMBP storage clients.
///
/// Two implementations exist behind this interface:
///   - DistributedClient: this node's medium, plus master-led global routing
///     and an RDMA data plane WHEN a master address is configured.  With none,
///     the same class is an embedded, single-process store: same backends,
///     same transfer engine, no routing, no registration, no heartbeat.
///   - StandaloneProcessClient: gRPC forwarding to a standalone server, which
///     runs a DistributedClient of its own (with or without a master).
///
/// Use CreateUMBPClient to select the implementation for a UMBPConfig.
class IUMBPClient {
 public:
  virtual ~IUMBPClient() = default;

  /// Opt in once per storage owner; RPCs run asynchronously after DRAM changes.
  virtual void ConfigureKvIndexer(const KvIndexerConfig&) {
    throw std::logic_error("KV Indexer reporting is unsupported by this client");
  }
  /// Supply canonical metadata; hold the returned pin through the write.
  virtual KvMetadataPin RegisterKvBlock(const KvBlockMetadata&) {
    throw std::logic_error("KV Indexer metadata is unsupported by this client");
  }

  // ---- Core KV Operations ----

  /// Write `size` bytes from address `src` into the store under `key`.
  virtual bool Put(const std::string& key, uintptr_t src, size_t size) = 0;

  /// Read stored value for `key` into address `dst`.
  virtual bool Get(const std::string& key, uintptr_t dst, size_t size) = 0;

  /// Check whether `key` exists in the store.
  virtual bool Exists(const std::string& key) const = 0;

  // ---- Batch Operations ----

  virtual std::vector<bool> BatchPut(const std::vector<std::string>& keys,
                                     const std::vector<uintptr_t>& srcs,
                                     const std::vector<size_t>& sizes) = 0;

  /// Depth hints are accepted for compatibility. They currently have no effect on eviction.
  virtual std::vector<bool> BatchPutWithDepth(const std::vector<std::string>& keys,
                                              const std::vector<uintptr_t>& srcs,
                                              const std::vector<size_t>& sizes,
                                              const std::vector<int>& depths) = 0;

  virtual std::vector<bool> BatchGet(const std::vector<std::string>& keys,
                                     const std::vector<uintptr_t>& dsts,
                                     const std::vector<size_t>& sizes) = 0;

  /// Read byte ranges of stored objects into scattered user buffers. Shape
  /// errors fail the whole batch; data errors are reported per key.
  virtual std::vector<bool> BatchGetRanges(const std::vector<std::string>& keys,
                                           const std::vector<std::vector<uintptr_t>>& dsts,
                                           const std::vector<std::vector<size_t>>& sizes,
                                           const std::vector<std::vector<size_t>>& src_offsets) = 0;

  /// Atomically publish objects assembled from scattered buffers. The ranges
  /// for each key must exactly tile [0, object_sizes[i]).
  virtual std::vector<bool> BatchPutRanges(const std::vector<std::string>& keys,
                                           const std::vector<size_t>& object_sizes,
                                           const std::vector<std::vector<uintptr_t>>& srcs,
                                           const std::vector<std::vector<size_t>>& sizes,
                                           const std::vector<std::vector<size_t>>& dst_offsets) = 0;

  /// BatchPutRanges that also says which keys it answered true for without
  /// copying anything.  `duplicates`, when given, comes back sized like
  /// `keys`: true where the object was stored already -- on the word of the
  /// master's index, or of the node the key was routed to -- or where another
  /// writer's put of the same key was in flight.  Such a put moves nothing in
  /// any eviction order, and an index's word can be older than the copy; a
  /// caller that needs the copy behind it asks the node (BatchRefresh).  A
  /// client that cannot tell says false for every key.
  virtual std::vector<bool> BatchPutRangesNotingDuplicates(
      const std::vector<std::string>& keys, const std::vector<size_t>& object_sizes,
      const std::vector<std::vector<uintptr_t>>& srcs,
      const std::vector<std::vector<size_t>>& sizes,
      const std::vector<std::vector<size_t>>& dst_offsets, std::vector<bool>* duplicates) {
    if (duplicates != nullptr) duplicates->assign(keys.size(), false);
    return BatchPutRanges(keys, object_sizes, srcs, sizes, dst_offsets);
  }

  /// BatchPutRanges onto THIS node's medium, without asking a master where
  /// the objects belong or whether they exist: for a caller that was told a
  /// key is stored already (BatchPutRangesNotingDuplicates) and then heard
  /// from the node said to hold it that it is not (BatchRefresh).  The master
  /// would only repeat what its index says until that node's report reaches
  /// it, so the copy is made here, where this client answers for itself; the
  /// master hears of it as of any put on this node, on the next heartbeat.
  /// result[i]: keys[i] is committed on this node now -- a committed copy
  /// this node already had counts. A pending reservation returns false so
  /// the caller can retry after it completes. Also false where this node
  /// has no room, and for every key from a client with no store of its own
  /// (the default).
  virtual std::vector<bool> BatchPutRangesHere(
      const std::vector<std::string>& keys, const std::vector<size_t>& /*object_sizes*/,
      const std::vector<std::vector<uintptr_t>>& /*srcs*/,
      const std::vector<std::vector<size_t>>& /*sizes*/,
      const std::vector<std::vector<size_t>>& /*dst_offsets*/) {
    return std::vector<bool>(keys.size(), false);
  }

  /// Reports whether each key exists anywhere in the pool. Outside master eviction mode,
  /// local-first probes can lease local DRAM and HBM hits for UMBP_LOOKUP_LEASE_MS.
  virtual std::vector<bool> BatchExists(const std::vector<std::string>& keys) const = 0;

  /// The same answer as BatchExists, but changes nothing: no lease, no
  /// recency.  For callers that check existence without reading next, or that
  /// read at once in the same call, such as an L1 pool asking its backing
  /// store.  A client that forwards to a server answers with BatchExists.
  virtual std::vector<bool> BatchContains(const std::vector<std::string>& keys) const {
    return BatchExists(keys);
  }

  /// Returns the number of keys that exist consecutively from index 0.
  /// Stops at the first key that does not exist (early-stop).
  virtual size_t BatchExistsConsecutive(const std::vector<std::string>& keys) const = 0;

  /// Hint that these keys are about to be read: copy this node's SSD-resident
  /// ones into DRAM and pull other nodes' into this node's DRAM in the
  /// background. Returns the keys copied or queued; 0 where unsupported.
  virtual size_t BatchPrefetch(const std::vector<std::string>& /*keys*/) { return 0; }

  /// Recency hint for objects the caller served from a faster cache of its
  /// own, so never read here: counted as just used, as a read would be, but
  /// nothing is read or leased, and keys not stored are skipped.  This node's
  /// paged media move them in the order given, the last ending up the most
  /// recent, and its SSD tier counts them as just accessed.  In the master
  /// eviction modes the master also hears of them, wherever they are placed,
  /// on the next heartbeat, unordered; otherwise copies on other nodes are
  /// unaffected.  Returns the copies moved on this node, a duplicate key
  /// counted each time: 0 where no medium here moves them (DRAM in the
  /// `master` mode), or from an older server.
  virtual size_t BatchTouch(const std::vector<std::string>& /*keys*/) { return 0; }

  /// Whether each object is still stored, asked of the node that holds it,
  /// and a recency hint for the ones that are: for a caller that keeps the
  /// content in a faster cache of its own, is about to let go of it there,
  /// and needs to know that the stored copy is still behind it (the L1 pools,
  /// before the last L1 copy of a block goes).  result[i]: keys[i] is stored,
  /// on this node or on the node the master placed it on.  That node answers
  /// for its own copy -- the master only says which node to ask -- and counts
  /// a copy it has as just used in its eviction order, as BatchTouch does
  /// here.  Nothing is read and nothing is leased on any node, so a refreshed
  /// object is as evictable afterwards as before, only last in line; the
  /// master's index holds a routed key for its own lease
  /// (UMBP_LEASE_DURATION_SEC), which keeps it off the master's victim lists
  /// and stops no eviction.  False also for a key whose node cannot be asked
  /// (the master or that node does not answer, or runs a build without this
  /// call): the caller cannot count on that copy.
  ///
  /// The default is for a client with no store of its own to ask: BatchContains,
  /// then BatchTouch for what it found.  Through a client that forwards to a
  /// server that is a lookup, which leases there; only a client that hosts
  /// the store gives the no-lease guarantee.
  virtual std::vector<bool> BatchRefresh(const std::vector<std::string>& keys) {
    std::vector<bool> found = BatchContains(keys);
    found.resize(keys.size(), false);
    std::vector<std::string> held;
    for (size_t i = 0; i < keys.size(); ++i) {
      if (found[i]) held.push_back(keys[i]);
    }
    if (!held.empty()) BatchTouch(held);
    return found;
  }

  /// Drop objects the caller knows it will never read again, so they stop
  /// taking capacity from ones it will: every copy on this node's media, and
  /// only without a master, whose index would still name them.  Best effort:
  /// a copy under a read lease or pin, or moving between tiers right now, is
  /// kept and left to eviction.  Returns the keys that had a copy freed, for
  /// monitoring: 0 where unsupported, or from an older server.
  virtual size_t BatchRemove(const std::vector<std::string>& /*keys*/) { return 0; }

  /// Give up objects whose content the caller holds a copy of elsewhere (the
  /// L1 pools, for a block they have just loaded): free every copy on this
  /// node, and, with a master, the copy on the node that holds it.  Unlike
  /// BatchRemove this works with a master: the freeing node reports the
  /// removal on its next heartbeat.  Best effort: a copy under a read lease,
  /// pinned or in flight is kept.  result[i]: keys[i] had a copy freed.
  virtual std::vector<bool> BatchDiscard(const std::vector<std::string>& keys) {
    return std::vector<bool>(keys.size(), false);
  }

  /// Install (or, with empty functions, remove) the hooks above on this
  /// node's store.  False where there is no store in this process to hook: a
  /// client that forwards to a server.  The functions must stay callable
  /// until they are replaced or the client is closed.
  virtual bool SetLocalEvictionHooks(LocalEvictionHooks /*hooks*/) { return false; }

  // ---- Pool rules (doc/pool-rules.md) ----

  /// The puts above, naming the keys' class: `classes` holds a pool (a name
  /// of the caller's choosing) and one opaque tag per key, or a single tag for
  /// all of them.  UMBP interprets neither; the node that stores a key applies
  /// its rule for that pool and tag.  An object whose rule does not admit it is
  /// not stored and reports false, like any put that did not store.  A key
  /// that is already stored keeps the class it has.  Tags that do not fit the
  /// batch fail it whole.  An empty pool is the plain put; a client or server
  /// without pool rules stores the keys without a class.
  virtual bool Put(const std::string& key, uintptr_t src, size_t size,
                   const KeyClasses& /*classes*/) {
    return Put(key, src, size);
  }
  virtual std::vector<bool> BatchPut(const std::vector<std::string>& keys,
                                     const std::vector<uintptr_t>& srcs,
                                     const std::vector<size_t>& sizes,
                                     const KeyClasses& /*classes*/) {
    return BatchPut(keys, srcs, sizes);
  }
  virtual std::vector<bool> BatchPutWithDepth(const std::vector<std::string>& keys,
                                              const std::vector<uintptr_t>& srcs,
                                              const std::vector<size_t>& sizes,
                                              const std::vector<int>& depths,
                                              const KeyClasses& /*classes*/) {
    return BatchPutWithDepth(keys, srcs, sizes, depths);
  }
  virtual std::vector<bool> BatchPutRanges(const std::vector<std::string>& keys,
                                           const std::vector<size_t>& object_sizes,
                                           const std::vector<std::vector<uintptr_t>>& srcs,
                                           const std::vector<std::vector<size_t>>& sizes,
                                           const std::vector<std::vector<size_t>>& dst_offsets,
                                           const KeyClasses& /*classes*/) {
    return BatchPutRanges(keys, object_sizes, srcs, sizes, dst_offsets);
  }

  /// Change the class of keys that are stored with one, as their role
  /// changes: they join `pool` under the given tags (one per key, or a single
  /// tag for all) and keep their recency.  A key that is not stored, or was
  /// stored without a class, is left as it is.  Applies to this node's media
  /// only.  Returns the number of keys now in the class: 0 from a client or
  /// server without pool rules.
  /// `labels`, one per key or none: a 64-bit name of the caller's for each
  /// object (a hash of what it holds, say), kept with the key and given back
  /// by ListPoolObjects.  UMBP never reads it; a server without it ignores it.
  /// A put gives its keys their labels the same way (KeyClasses::labels).
  virtual size_t BatchSetKeyClass(const std::string& /*pool*/,
                                  const std::vector<std::string>& /*keys*/,
                                  const std::vector<uint32_t>& /*tags*/,
                                  const std::vector<uint64_t>& /*labels*/ = {}) {
    return 0;
  }

  /// One step of a listing of the objects this node stores under a class:
  /// label, class, tier, size, time since the last use and since the put
  /// (PoolObjectRecord), no key and no content.  Call it with cursor and epoch
  /// 0, then with page->cursor and page->epoch of the call before, until
  /// page->done; when page->restarted is set, drop the records of the earlier
  /// calls.  It appends at most `max_objects` records to page->records; 0 asks
  /// for the default, a slice's worth.
  ///
  /// The listing never holds the lock of the put and get decisions for the
  /// whole table: it takes it in slices of about `slice_us` microseconds
  /// (1..1000) and, where one call takes several slices, sleeps `gap_us`
  /// between them.  What it gives is therefore not one instant.  False when
  /// unsupported.
  virtual bool ListPoolObjects(uint64_t /*cursor*/, uint64_t /*epoch*/, uint32_t /*max_objects*/,
                               uint32_t /*slice_us*/, uint32_t /*gap_us*/,
                               PoolObjectPage* /*page*/) {
    return false;
  }

  /// Replace `pool`'s rule table (JSON, see PoolRuleTable) while the store
  /// runs.  Stored bytes are untouched; the next decision uses the new table.
  /// False, with the reason in *error, when the table is malformed or pool
  /// rules are unsupported.
  virtual bool SetPoolRules(const std::string& /*pool*/, const std::string& /*table_json*/,
                            std::string* error = nullptr) {
    if (error != nullptr) *error = "pool rules are unsupported by this client";
    return false;
  }

  /// Every pool's table and per-class counters as JSON; "" when unsupported.
  /// The document also carries the eviction watermarks in force.
  virtual std::string GetPoolRulesState() { return {}; }

  /// Replace, while the store runs, the eviction watermarks of this node's
  /// `tier`: every backend of a medium ("HBM", "DRAM" or "SSD"), or the one
  /// backend "backend:<name>", named as GetPoolRulesState lists it.  At
  /// `high_watermark` of capacity the coldest keys leave until usage is back
  /// at `low_watermark`.  Lowering the pair evicts down to the new low at
  /// once, so move it in small steps.  Not persisted: a restart returns to the
  /// configured pair.  One call is one commit: it changes every pair it names
  /// or, returning false with the reason in *error, none.  It is refused
  /// unless 0 < low < high <= 1 and a named backend evicts here, and when it
  /// names only some members of a tier that offloads by watermark (such a tier
  /// has one pair for all of them).
  virtual bool SetEvictionWatermarks(const std::string& /*tier*/, double /*high_watermark*/,
                                     double /*low_watermark*/, std::string* error = nullptr) {
    if (error != nullptr) *error = "eviction watermarks are unsupported by this client";
    return false;
  }

  // ---- Lifecycle ----

  /// Remove all stored entries.  Returns true when the empty state is
  /// reached: vacuously so when the client is uninitialised or already
  /// closed, otherwise only after the underlying convergence (e.g. a
  /// distributed full-sync) has been acknowledged.  Returns false only
  /// when a synchronous convergence attempt actually failed; callers
  /// should treat that as incomplete. Indexer withdrawal is asynchronous;
  /// call Flush() to await its current snapshot.
  virtual bool Clear() = 0;

  /// Persist pending data and synchronize Indexer residency when configured.
  /// Returns false on a synchronous Indexer failure; background retries continue.
  virtual bool Flush() = 0;

  /// Graceful one-time shutdown.  Flushes pending data, stops background
  /// threads, and releases resources.  Also called by the destructor of
  /// concrete implementations.  Calling Close() more than once is safe.
  virtual void Close() = 0;

  // ---- Introspection ----

  /// Identifies DistributedClient, including embedded deployments without a master.
  virtual bool IsDistributed() const = 0;

  /// Returns the concrete deployment mode behind this client.
  virtual UMBPDeploymentMode GetDeploymentMode() const {
    return IsDistributed() ? UMBPDeploymentMode::Distributed
                           : UMBPDeploymentMode::StandaloneProcess;
  }

  /// Returns the backend behind a forwarding client. For direct clients this
  /// equals GetDeploymentMode(); StandaloneProcessClient overrides it with the
  /// mode reported by the server's Ping response.
  virtual UMBPDeploymentMode GetBackendMode() const { return GetDeploymentMode(); }

  /// Whether this concrete backend implements ranged multi-buffer I/O.
  virtual bool SupportsRangedIO() const { return false; }

  // ---- Optional zero-copy hooks ----
  //
  // Override when registration is required, including standalone IPC, and surface any false result
  // to the caller.
  /// `loc`/`device` describe the CALLER's allocation (CPU or a GPU ordinal),
  /// not any storage medium — a GPU-resident src/dst (e.g. sglang HiCache
  /// device-resident KV pages) must be registered as such so the transfer
  /// layer picks HbmCopyEngine instead of assuming host memory.
  /// `mode` picks whether the region is pinned and exported to the IO engine
  /// or merely recorded for engine selection; see MemoryRegistration. A backend
  /// with nothing to pin may ignore it.
  virtual bool RegisterMemory(
      uintptr_t /*ptr*/, size_t /*size*/,
      mori::io::MemoryLocationType /*loc*/ = mori::io::MemoryLocationType::CPU, int /*device*/ = -1,
      MemoryRegistration /*mode*/ = MemoryRegistration::kPinned) {
    return true;
  }
  virtual bool RegisterFabricMemory(uintptr_t, size_t, int, const mori::io::MemoryDesc&) {
    return false;
  }
  virtual void DeregisterMemory(uintptr_t /*ptr*/) {}

  // ---- External KV Events (for unmanaged L1/L2 cache blocks) ----

  /// Report externally-owned HiCache hashes for this node at the specified
  /// tier. These synchronous RPC-backed placements are advisory for
  /// MatchExternalKv and are not servable by UMBP ResolveKey.
  virtual bool ReportExternalKvBlocks(const std::vector<std::string>& hashes, TierType tier) = 0;

  /// Revoke `hashes` from a single external tier on this node. Other tiers
  /// for the same hashes are untouched.
  virtual bool RevokeExternalKvBlocks(const std::vector<std::string>& hashes, TierType tier) = 0;

  /// Bulk-revoke every externally-owned hash currently bound at `tier`.
  virtual bool RevokeAllExternalKvBlocksAtTier(TierType tier) = 0;

  struct ExternalKvMatch {
    std::string node_id;
    std::string peer_address;
    // Matched hashes grouped by every tier they currently live on for this
    // node.  A single hash MAY appear in multiple tier buckets when the
    // node holds physical copies on more than one tier (e.g. write_through
    // created a CPU mirror while the GPU copy is still alive).  std::map
    // keys iterate in sorted TierType order, so the first non-empty bucket
    // is the fastest tier currently available on this node.
    std::map<TierType, std::vector<std::string>> hashes_by_tier;

    // Number of *distinct* matched hashes (size of the union across tiers).
    // A hash present on HBM+DRAM still counts once.
    size_t MatchedHashCount() const { return CountDistinctHashes(hashes_by_tier); }
  };

  using ExternalKvHitCountEntry = mori::umbp::ExternalKvHitCountEntry;

  /// Query which nodes hold any of the given hashes. Set count_as_hit=true
  /// only for real user-request routing queries; diagnostic callers should
  /// keep the default false value.
  virtual std::vector<ExternalKvMatch> MatchExternalKv(const std::vector<std::string>& hashes,
                                                       bool count_as_hit = false) = 0;

  /// Sparse lookup of cumulative per-hash routing-hit counters.
  virtual std::vector<ExternalKvHitCountEntry> GetExternalKvHitCounts(
      const std::vector<std::string>& /*hashes*/) {
    return {};
  }

 protected:
  std::vector<KvMetadataPin> PrepareKvMetadata(const std::vector<std::string>& keys) {
    std::vector<KvMetadataPin> pins;
    if (kv_metadata_provider_)
      for (const auto& block : kv_metadata_provider_(keys)) pins.push_back(RegisterKvBlock(block));
    return pins;
  }
  decltype(KvIndexerConfig::metadata_provider) kv_metadata_provider_;
};

/// Fill in an embedded (in-process, no master, no networking) distributed
/// block for a config that names no deployment, and return the result.
///
/// For a masterless pool, supply identity defaults and disable heartbeats. Fit the page size only
/// for private pools without a backend policy or shared page sizes.
///
/// Two configs are returned unchanged: one naming `standalone_process` (a
/// different client entirely -- the pool lives in the server process) and one
/// whose `master_config.master_address` is non-empty (a cluster member, whose
/// settings belong to the deployment rather than to us).
UMBPConfig WithEmbeddedDefaults(const UMBPConfig& config);

/// Factory: creates the appropriate IUMBPClient implementation.
/// StandaloneProcessClient when config.standalone_process is set; otherwise a
/// DistributedClient over WithEmbeddedDefaults(config), which covers a cluster
/// member, a self-configured masterless node and a bare config alike.
std::unique_ptr<IUMBPClient> CreateUMBPClient(const UMBPConfig& config = UMBPConfig{});

}  // namespace mori::umbp
