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
/// There is deliberately no third, local-only implementation.  "Local" is a
/// property of a deployment -- no master address -- not a separate client, so
/// embedded and distributed, standalone-process and in-process, are the same
/// code path with different configuration.
///
/// Use CreateUMBPClient() to obtain the appropriate implementation based on
/// UMBPConfig. All methods are zero-copy and pointer-based, designed for
/// sglang's HostKVCache page buffer model.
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

  /// Depth-aware batch put.  depths[i] is the radix-tree chain depth for
  /// keys[i].  Standalone uses depth for local eviction priority; Distributed
  /// forwards it to the Master for global eviction decisions.
  /// Empty depths vector or depth == -1 falls back to plain LRU.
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
  /// result[i]: keys[i] is stored on this node now -- a copy this node
  /// already had counts.  False where this node has no room, and for every
  /// key from a client with no store of its own (the default).
  virtual std::vector<bool> BatchPutRangesHere(
      const std::vector<std::string>& keys, const std::vector<size_t>& /*object_sizes*/,
      const std::vector<std::vector<uintptr_t>>& /*srcs*/,
      const std::vector<std::vector<size_t>>& /*sizes*/,
      const std::vector<std::vector<size_t>>& /*dst_offsets*/) {
    return std::vector<bool>(keys.size(), false);
  }

  /// A lookup, for keys the caller means to read: whether each exists anywhere
  /// in the pool.  This node leases the keys it holds for UMBP_LOOKUP_LEASE_MS
  /// so the read that follows still finds them (see runtime-env-vars.md).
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

  /// Install (or, with empty functions, remove) the hooks above on this
  /// node's store.  False where there is no store in this process to hook: a
  /// client that forwards to a server.  The functions must stay callable
  /// until they are replaced or the client is closed.
  virtual bool SetLocalEvictionHooks(LocalEvictionHooks /*hooks*/) { return false; }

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

  /// Returns true when the client operates in distributed (master-led) mode.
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
  // Register a host buffer for zero-copy RDMA transfers.  Standalone
  // mode needs no registration (CPU-local memcpy), so the default
  // implementation is a no-op returning true.  DistributedClient
  // overrides to pin + export the buffer through IOEngine.  Implementers
  // that *do* require registration MUST override; callers may treat a
  // `true` return as "registered or not-needed", and `false` as a hard
  // failure that must be surfaced.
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
/// This is what makes "no configuration" mean "a private store in this
/// process" now that there is no separate local client: the medium comes from
/// the top-level dram/ssd blocks, identity is synthesized, and everything that
/// needs a peer -- master address, IO engine host, peer service port -- is left
/// empty so no socket is opened and no thread is started for a cluster this
/// process is not part of.
///
/// Being embedded (in this process) and having a master are independent: a
/// `distributed` block does NOT mean "not embedded", it means "I have opinions
/// about some fields". Such a config keeps every value it sets and only has its
/// blanks filled -- identity, and `dram_page_size` when it is 0 -- so a caller
/// wanting one field need not hand-build the whole struct. The one value that
/// is adjusted rather than merely filled is that page size, and only for a pool
/// no peer shares (`peer_service_port == 0`): a page larger than the pool
/// yields zero pages and makes every put fail with NO_SPACE silently, so an
/// impossible size is shrunk to fit and warned about whether it was defaulted
/// or asked for. The full set of embedded choices above is applied only
/// when no `distributed` block was given at all, since only then is there no
/// choice of the caller's to overwrite.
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
