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
#include <deque>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace mori::umbp::l1 {

// Pool parts share one slot table and eviction order. Each part owns or imports a device
// allocation and reports progress independently. Group copies pair named regions by identity and
// unnamed regions by position.
//
// The default backing policy writes the last L1 copy on eviction and reads missing keys from the
// store. See BackingStoreOptions for earlier writes and removal after a load.
// Store callbacks invalidate the stored flag on eviction. ReleaseToStore identifies keys that
// still have an L1 copy.
// Nothing here knows what a slot holds. A slot is `sum(region.unit_bytes)`
// bytes, spread over the pool's regions; a key is opaque bytes.
//
// Ownership model: every state change of a pool is requested by that pool's
// owner (Allocate / Apply / Fetch / Clear). Another pool's Fetch only reads a
// slot, and pins it for the duration of the copy. That is what lets the owner
// keep an exact local view of its own pool without a notification channel.
//
// Settling: an owner decides what a slot holds before its device has finished
// writing it -- an engine publishes a block when the forward that fills it is
// issued. Inside the owner that is safe, because its own readers queue behind
// its own writers. This process is not in that queue. So publishes and
// releases carry a stamp, the owner reports how far its device has got
// (Commit), and a slot is touched from outside -- read as a fetch source or
// filled as a fetch destination -- only once it has settled.

struct Region {
  uint64_t offset = 0;
  uint64_t unit_bytes = 0;
  // Optional stable identity (including semantic format). Named regions are
  // ordered by identity across all parts, independent of physical partition.
  // Every region of a pool must be named, or none of them.
  std::string identity;
};

struct Layout {
  uint32_t num_slots = 0;
  std::vector<Region> regions;
};

struct ExportedMemory {
  std::string kind;    // "hip_ipc" or "host"
  std::string handle;  // opaque bytes the mapping process opens
};

// The device operations, injectable so the slot logic is testable on CPU.
struct CopyOutcome {
  bool ok = false;
  bool drained = false;  // no previously submitted write can still touch the destination
  std::string error;
};

class MemoryApi {
 public:
  virtual ~MemoryApi() = default;
  virtual bool SupportsFabric() const { return false; }
  // Allocate `bytes` zero-filled on `device` and export it for another process.
  virtual bool Allocate(int device, uint64_t bytes, void** base, ExportedMemory* exported,
                        std::string* error) = 0;
  virtual void Free(int device, void* base, uint64_t bytes) = 0;
  // Map memory another process allocated and exported (`handle`) on `device`;
  // the pool starts `offset` bytes into it. `*mapped` is what Unimport takes.
  virtual bool Import(int device, const std::string& handle, uint64_t offset, void** base,
                      void** mapped, std::string* error) = 0;
  // Returning confirms the mapping is gone. On exception, retain its allocation.
  virtual void Unimport(int device, void* mapped) = 0;
  // Copy `bytes`. The bytes are only guaranteed visible at `dst` after a
  // Synchronize of the destination device.
  virtual bool Copy(int dst_device, void* dst, int src_device, const void* src, uint64_t bytes,
                    std::string* error) = 0;
  // Wait until every copy issued on `device` has landed.
  virtual bool Synchronize(int device, std::string* error) = 0;

  struct Fragment {
    void* dst;
    const void* src;
    uint64_t bytes;
    int src_device;
  };
  // Copy every fragment onto `dst_device` and return once all have landed.
  // Fragments must not overlap. By default one Copy each, then Synchronize.
  virtual bool CopyBatch(int dst_device, const std::vector<Fragment>& fragments,
                         std::string* error);
  virtual CopyOutcome CopyBatchTracked(int dst_device, const std::vector<Fragment>& fragments);
};

// Backing store calls may move data directly to or from pool memory.
// Every call may come from several threads at once, and none is made with the
// pool manager's lock held.
// A store operation may still access its source or destination memory.
// False results are clean misses/failures; this exception requires retaining it.
class BackingStoreCompletionUnknown : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

struct ExternalMemory;

class BackingStore {
 public:
  struct Fragment {
    void* address = nullptr;
    uint64_t bytes = 0;
  };
  // Pools sharing a space serialize named fragments by identity and unnamed fragments by part and
  // region.
  struct Block {
    std::string key;
    std::vector<Fragment> fragments;
  };

  virtual ~BackingStore() = default;
  // An allocation of a pool, on `device`, that later blocks point into. Called
  // once when a pool attaches the memory, never on the copy path.
  virtual bool AddMemory(void* base, uint64_t bytes, int device, std::string* error,
                         const ExternalMemory* external = nullptr) = 0;
  virtual void RemoveMemory(void* base) = 0;
  // Store every block under (`space`, key) and return once its bytes are out
  // of the pool. result[i]: block i is stored; a key already there counts.
  virtual std::vector<bool> Write(const std::string& space, const std::vector<Block>& blocks) = 0;
  // Fill every block's fragments with what is stored under (`space`, key);
  // the bytes have landed when this returns. result[i]: block i was filled.
  virtual std::vector<bool> Read(const std::string& space, const std::vector<Block>& blocks) = 0;
  // result[i]: keys[i] is stored under `space`. A hint: the store may drop a
  // key before it is read. Changes nothing in the store: a fetch asks it and
  // reads at once.
  virtual std::vector<bool> Contains(const std::string& space,
                                     const std::vector<std::string>& keys) = 0;
  // Contains, for keys a caller may read later (a probe that reports what a
  // fetch would find): the store may keep them for that read, as a lookup of
  // its own clients does.
  virtual std::vector<bool> Lookup(const std::string& space, const std::vector<std::string>& keys) {
    return Contains(space, keys);
  }
  // Give up what is stored under (`space`, key): the caller holds the content
  // in a pool. result[i]: keys[i] had a copy freed. Best effort: a store may
  // keep a key a reader still leases, and one that cannot remove keeps all.
  virtual std::vector<bool> Remove(const std::string& /*space*/,
                                   const std::vector<std::string>& keys) {
    return std::vector<bool>(keys.size(), false);
  }
  // What the store's calls are waiting for right now, in a few words, for the
  // report of a call that does not come back. Must not block.
  virtual std::string Describe() { return {}; }
};

std::shared_ptr<MemoryApi> MakeHipMemoryApi();
// Host memory; the exported handle is not openable by another process.
std::shared_ptr<MemoryApi> MakeHostMemoryApi();

struct Status {
  bool ok = true;
  std::string error;
  static Status Error(std::string message) { return Status{false, std::move(message)}; }
};

enum class OpKind : uint32_t { kHold = 0, kRelease = 1, kPublish = 2 };

struct Op {
  OpKind kind = OpKind::kHold;
  uint32_t slot = 0;
  std::string key;  // kPublish only
};

// Memory a pool adopts rather than allocates (`PoolManager::Attach`).
struct ExternalMemory {
  std::string handle;  // empty: the server allocates
  uint64_t offset = 0;
  std::string kind;  // empty / hip_ipc, or hip_fabric for direct native L1
};

// Which part of a pool an Attach brings, and how many the pool has. Every
// part of a pool names the same count.
struct PartSpec {
  uint32_t index = 0;
  uint32_t count = 1;
};

// How the pools use their backing store (`PoolManager::SetBackingStore`).
struct BackingStoreOptions {
  // Fraction of slots whose coldest last copies should be written ahead of eviction. Zero disables
  // write-ahead.
  double ahead = 0.0;
  // Whether an eviction writes a last copy that was not written ahead before
  // it hands the slot out. Off, the engine never waits for the store: such
  // content is lost (and counted), which is the trade when the write is slow.
  bool write_at_eviction = true;
  // Write settled publications newest first, once per key across holders. When enabled,
  // write-ahead and eviction can retry missed writes.
  bool write_at_publish = false;
  // Store calls one write-back or load is split over, side by side: the store
  // copies one call's blocks on the calling thread.
  uint32_t threads = 4;
  // Writers side by side (UMBP_L1_DRAM_AHEAD_WRITERS): with one, the pools of
  // a server wait for each other's batches, and a pool whose slots go fast
  // reaches its unwritten ones.
  uint32_t ahead_writers = 1;
  // Whether `ReleaseToStore` names anything: a store that has to evict is
  // offered the keys the pools still hold, to drop before its own coldest.
  // Off, the store evicts in its own order alone (the pools are still told
  // what it dropped).
  bool release_held = true;
  // UMBP_L1_DRAM_LOAD_REMOVE requests delayed best-effort removal while an L1 copy is pinned. It
  // requires write_at_eviction to restore the last copy.
  bool remove_on_load = false;
  // How long after the load the removal is asked for: the store leases what
  // it has just served to its reader and frees nothing under a lease.
  // (UMBP_L1_DRAM_LOAD_REMOVE_DELAY_MS, default 3000)
  uint32_t remove_delay_ms = 3000;
  // Peer last copy: a last copy here that a peer server's pools also hold is
  // not this server's to write. The writer ahead asks the peers
  // (`PeerApi::Holds`) about the last copies it is about to write, leaves
  // alone the ones a peer holds, and remembers that answer with the slot; an
  // eviction asks nobody, and drops without a write a slot whose answer is
  // younger than `peer_last_copy_ttl_ms`. The peer is then the one that
  // writes the block when its own last copy goes, and says so only for what
  // it will write (`PoolManager::Holds`): a peer without a store, one that
  // does not write at eviction, or one with this switched on itself holds
  // nothing as far as the asker is told. With `ahead` 0 nobody is asked and
  // nothing changes. (UMBP_L1_PEER_LAST_COPY, default 0)
  bool peer_last_copy = false;
  // How long an eviction believes such an answer; the writer ahead asks again
  // once it is half as old. (UMBP_L1_PEER_LAST_COPY_TTL_MS, default 10000)
  uint32_t peer_last_copy_ttl_ms = 10000;
  // Whether the store under the pools is one the peer servers read and write
  // too (a master places the keys of all of them). Without that a block left
  // to a peer ends up where this server cannot read it: `peer_last_copy` is
  // switched off, and `Holds` answers that nothing is held. The standalone
  // server sets it from whether it has a master.
  bool store_shared = true;
  // Adaptive mode overrides write_at_publish. Keep copies on both publish
  // and load until the store first needs space. From then until a store
  // clear, use the configured ahead, eviction and load-removal policies.
  bool adaptive = false;
};
// From UMBP_L1_DRAM_AHEAD, UMBP_L1_DRAM_WRITE_AT_EVICTION, UMBP_L1_DRAM_THREADS,
// UMBP_L1_DRAM_WRITE (`ahead`, the default, `publish`, or `adaptive`),
// UMBP_L1_STORE_EVICT_HELD (default 1), UMBP_L1_DRAM_LOAD_REMOVE,
// UMBP_L1_DRAM_LOAD_REMOVE_DELAY_MS, UMBP_L1_PEER_LAST_COPY and
// UMBP_L1_PEER_LAST_COPY_TTL_MS.
BackingStoreOptions BackingStoreOptionsFromEnv();

struct AttachResult {
  Status status;
  std::string incarnation;
  ExportedMemory memory;
  uint64_t bytes = 0;
  bool created = false;
};

struct OpenResult {
  Status status;
  uint32_t num_slots = 0;
  std::string memory_kind;
  std::string incarnation;
};

struct AllocateResult {
  Status status;
  std::vector<uint32_t> slots;
  std::vector<std::string> evicted_keys;
  // Only Reserve returns a ticket. The owner must wait before overwriting
  // or releasing any of the slots in pending_slots.
  uint64_t reservation = 0;
  std::vector<uint32_t> pending_slots;
};

// How a Fetch places what it copies (`PoolManager::Fetch`).
struct FetchOptions {
  // Copy key i into dst_slots[i], an unindexed slot the caller holds, rather
  // than into free slots: nothing here is evicted or indexed; the caller publishes.
  // Regranted destinations must be settled (their old owner's writes
  // committed). An unsettled destination ends the returned leading prefix;
  // every supplied destination remains held by the caller, copied or not.
  std::vector<uint32_t> dst_slots;
  // Copy nothing; count the leading keys the group could supply.
  bool probe_only = false;
};

struct FetchResult {
  Status status;
  bool completion_unknown = false;  // caller must retain all supplied destinations
  std::vector<uint32_t> slots;
  std::vector<std::string> evicted_keys;
  uint32_t copied_slots = 0;
  uint64_t copied_bytes = 0;
  uint64_t copy_micros = 0;
  uint32_t available = 0;
};

// Direct native-HBM peer protocol. A read names a run of keys and is granted a leading part of it.
// A grant pins the original slots until an explicit drained ReleaseRead; no TTL.
struct PeerProbeResult {
  Status status;
  std::string incarnation;
  uint32_t available = 0;
  uint64_t read_epoch = 0;  // Owner-issued admission epoch, not a lease on active pins.
  std::string layout;       // Echo the complete logical schema; empty for legacy single-part pools.
  uint32_t max_keys = 0;    // Keys one Probe or AcquireRead may name; 0: a peer that does not say.
};
struct PeerReadRequest {
  std::string operation_id;
  std::string expected_incarnation;
  std::string group;
  std::vector<std::string> keys;
  std::vector<uint64_t> unit_bytes;
  std::string layout;
};
// Slot 0 of a region of one of the owner's pools; slot i is i * bytes further on.
struct PeerReadRegion {
  uint32_t handle_index = 0;  // Zero-based index into PeerReadResult::handles.
  uint64_t offset = 0;
  uint64_t bytes = 0;
};
struct PeerReadSlot {
  uint32_t source = 0;  // Zero-based index into PeerReadResult::sources.
  uint32_t slot = 0;
};
struct PeerReadResult {
  Status status;
  std::string incarnation;
  uint32_t available = 0;
  // The pools read from, each as its regions in region order, and where each key is.
  std::vector<std::vector<PeerReadRegion>> sources;
  std::vector<PeerReadSlot> slots;
  // Own the descriptors: a returned/replayed result can outlive its read grant.
  std::vector<std::string> handles;
  std::string layout;
};
struct PeerReleaseResult {
  Status status;
  std::string incarnation;  // Only a received owner reply may establish a restart.
};
struct PeerHoldsResult {
  Status status;
  std::vector<bool> held;  // One per key, in request order; only with status.ok.
};
class PeerApi {
 public:
  virtual ~PeerApi() = default;
  virtual PeerProbeResult Probe(const std::string& group, const std::vector<std::string>& keys,
                                const std::vector<uint64_t>& unit_bytes,
                                const std::string& layout = "") = 0;
  virtual PeerReadResult AcquireRead(const PeerReadRequest& request) = 0;
  virtual PeerReleaseResult ReleaseRead(const std::string& operation_id,
                                        const std::string& expected_incarnation, bool drained) = 0;
  // Which of `keys` the peer will write to the store itself when its own
  // last copy goes (`PoolManager::Holds`): a copy a fetch could read, in pools
  // with a store under them, not yet in the store, on a server that writes at
  // eviction and does not leave its last copies to its peers. `generation` is
  // the asker's store generation of the group: a peer in another one writes
  // where the asker does not look, and answers that it holds nothing. Pins
  // nothing and promises nothing: the answer is stale once given. Not pure: a
  // peer that predates the call fails it, which its caller must read as
  // "holds none".
  virtual PeerHoldsResult Holds(const std::string& /*group*/,
                                const std::vector<std::string>& /*keys*/,
                                const std::vector<uint64_t>& /*unit_bytes*/,
                                const std::string& /*layout*/ = "", uint64_t /*generation*/ = 0) {
    return {Status::Error("native L1 peer does not answer Holds"), {}};
  }
};

// Which medium of a node's store has to make room (`ReleaseToStore`).
enum class StoreMedium : uint8_t { kMemory, kSsd };

// The master's answer to a batch (`PoolManager::ApplyMasterReply`).
struct MasterReply {
  struct Keys {
    std::string space;
    std::vector<std::string> keys;
  };
  std::vector<bool> granted;  // one per kAsk key of the batch, in its order
  uint32_t unshared = 0;      // of those granted, the ones no other server has ever held
  // Keys left to another server that are this one's again. Applied after
  // `granted`: a key granted and taken back in one answer is taken back.
  std::vector<Keys> taken_back;
  std::vector<Keys> store_dropped;  // keys held here whose store copy is gone
  // Keys held here whose store copy is about to go: `store_dropped` follows
  // when it has. Applied before `store_dropped`.
  std::vector<Keys> store_dropping;
};

// The L1 master (doc/design-l1-master.md): the master's directory of what
// every server's pools hold. A server writes the last copy of a key it holds
// unless the master has left the key to another server that holds it.
//
// What the pools tell the master and what it answers goes through
// `PoolManager::TakeMasterEvents` and `ApplyMasterReply`, which the master's
// client calls from one thread, one batch at a time: the pools make no call
// for it. The two calls they do make are on the path of a fetch and on that
// of an eviction of the store, neither with a lock held.
class MasterApi {
 public:
  virtual ~MasterApi() = default;
  // Which of the peers, in the order given to `ConfigurePeers`, hold each key
  // of `space`: bit p of (*holders)[i] says peer p holds keys[i]. A hint: the
  // read that follows finds out what the peer has. Bit p of `*unknown` says
  // the master does not answer for peer p (it has no session there, or is
  // still being told what that server holds): such a peer is probed as without
  // the master. False: the master could not be asked, and every peer is probed.
  virtual bool Locate(const std::string& space, const std::vector<std::string>& keys,
                      std::vector<uint32_t>* holders, uint32_t* unknown) = 0;
  // What this node's store can give up first: at most `max_keys` keys it has
  // on `medium` that a pool of some server holds too and that server will
  // write again when its copy cools, the most recently taken or used first.
  // Every server that holds one has been told that the store is about to drop
  // it, so a key named here is to be dropped now. Waits for them, a fraction
  // of a second at most. False: the master could not be asked.
  virtual bool Duplicates(size_t max_keys, StoreMedium medium,
                          std::vector<MasterReply::Keys>* named) = 0;
};

// What happened in the pools since the last batch, in order
// (`PoolManager::TakeMasterEvents`).
struct MasterEvents {
  enum class Kind : uint8_t {
    // This server's pools have a copy of the key that another server could
    // read; or the copy, asked about already, was taken for a request again.
    kHold,
    kDrop,  // they have none any more
    kAsk,   // may its last copy here go unwritten?
  };
  // Keys of one key space to which the same thing happened.
  struct Run {
    Kind kind = Kind::kHold;
    std::string space;
    std::vector<std::string> keys;
    // kAsk: which question each key is, for the manager that asked: an
    // answer is only for the copy it was asked about. Not sent.
    std::vector<uint32_t> asks;
  };
  // Nothing said before this batch stands: it opens a new session with the
  // master, and what the pools hold follows in this batch and the next ones.
  bool restart = false;
  // Whether a key can be left to this server: it writes its own last copies
  // at their eviction and its pools can be read by the other servers.
  bool takes_keys = false;
  // Everything the pools held when the session started has been said, in
  // this batch at the latest.
  bool complete = false;
  // How many events the master has had with this batch. Not sent.
  uint32_t taken = 0;
  // The pools hold blocks of a group they cannot name to the master.
  bool unnamed = false;
  // Which session of this manager the batch belongs to: what the master
  // answers to a batch of an earlier one is not applied.
  uint64_t session = 0;
  std::vector<Run> runs;
  // More is waiting: the next batch is worth taking at once.
  bool more = false;
};

struct PoolStats {
  std::string pool_id;
  std::string group;
  int device = -1;     // of part 0
  uint64_t bytes = 0;  // over every part
  uint32_t parts = 1;
  uint32_t num_slots = 0;
  uint32_t held = 0;
  uint32_t cached = 0;
  uint32_t vacant = 0;
  uint64_t evicted = 0;
  uint64_t fetched_in_slots = 0;
  uint64_t fetched_in_bytes = 0;
  uint64_t served_out_slots = 0;
  uint64_t copy_micros = 0;
  // Backing store: slots of this pool written to it at eviction and ahead of
  // it (write-through counts as ahead), slots filled from it, and evictions
  // of a last copy it did not get.
  uint64_t written_back_slots = 0;
  uint64_t written_ahead_slots = 0;
  uint64_t loaded_slots = 0;
  uint64_t lost_slots = 0;
  // Time this pool's calls spent in the store: lookups, writes and loads.
  // What the store holds and has room for is in the store's own metrics.
  uint64_t tier_micros = 0;
  // Blocks this pool's owner published, and blocks of this pool offered to
  // the store by any of the three paths (taken or refused).
  uint64_t published_slots = 0;
  uint64_t offered_slots = 0;
  // Now: slots of this pool whose key the store has not been given, by this
  // pool or another. With write-through this is the writer's backlog (plus
  // what has not settled yet); otherwise it is mostly copies that are not
  // last copies and are not meant to be written.
  uint64_t unstored_slots = 0;
  // The store's own eviction. Keys this pool held that it named to a store
  // that had to evict (`ReleaseToStore`): named, not necessarily dropped, and
  // a key named in two walks is counted twice; keys the store dropped while
  // this pool held the newest
  // L1 copy of them (each key once: nothing was lost with these); and every
  // key of this pool's key space the store said it dropped, held by a pool
  // or not -- a count of the group, the same in each of its pools.
  uint64_t store_released_slots = 0;
  uint64_t store_dropped_held_slots = 0;
  uint64_t store_dropped_keys = 0;
  uint64_t dropped_queued_slots = 0;  // intentional subset of lost_slots
  // Peer last copy (`BackingStoreOptions::peer_last_copy`; all 0 without it).
  // Slots of this pool the writer ahead left unwritten because a peer said it
  // holds their key (a slot counts once while that stays so); evictions of a
  // last copy dropped without a write on such an answer -- not in
  // `lost_slots`, and lost all the same if the peer does not write the block
  // when its own copy goes; and the Holds calls made for this pool and the
  // keys they named.
  uint64_t peer_held_ahead_slots = 0;
  uint64_t peer_held_evictions = 0;
  uint64_t peer_holds_calls = 0;
  uint64_t peer_holds_keys = 0;
  // The L1 master (`PoolManager::SetMaster`; all 0 without it). Last copies of
  // this pool the master was asked about; of those, the ones it left to
  // another server (not written ahead); evictions of a last copy that went
  // without a write because it was left -- not in `lost_slots`; and keys the
  // master gave back to this server (the other server's copy went), which are
  // written here as any last copy is.
  uint64_t master_asked_keys = 0;
  uint64_t left_to_peer_slots = 0;
  uint64_t left_to_peer_evictions = 0;
  uint64_t taken_back_slots = 0;
};

// What the always-on stall diagnostics have seen (`PoolManager::Diagnostics`).
struct StallDiagnostics {
  uint64_t slow_calls = 0;   // store calls and pool copies that took over a second
  uint64_t stuck_calls = 0;  // of those, reported while still in flight
  std::string last;          // the last line logged
};

class PoolManager {
 public:
  using Clock = std::chrono::steady_clock;
  explicit PoolManager(std::shared_ptr<MemoryApi> api,
                       std::function<Clock::time_point()> now = Clock::now);
  ~PoolManager();

  PoolManager(const PoolManager&) = delete;
  PoolManager& operator=(const PoolManager&) = delete;

  // Reuse requires matching group, part count, device, size and external memory identity. A
  // mismatch replaces the pool. The owner retains external allocations. Parts may attach in any
  // order and serve once all are bound.
  AttachResult Attach(const std::string& pool_id, const std::string& group, int device,
                      uint64_t bytes, const ExternalMemory& external = {},
                      const PartSpec& part = {});
  // All parts of a pool share a slot count. Across a group, region sizes must match by identity
  // for named layouts or by part and region position otherwise.
  Status BindLayout(const std::string& pool_id, const Layout& layout, uint32_t part = 0);
  // Reset every slot to vacant and drop the pool's keys.
  OpenResult Open(const std::string& pool_id);
  // Up to `count` slots: vacant ones first (lowest id), then — only until
  // `min_count` slots are produced — the least recently released cached slot.
  // A vacant slot the owner's device may still be writing (released since its
  // last Commit) comes last of all, and never beyond `min_count`: a fetch
  // into it would wait for that device. Returned slots are held by the owner
  // and carry no key.
  AllocateResult Allocate(const std::string& pool_id, uint32_t count,
                          uint32_t min_count = kAllRequired);
  // Same ownership and eviction order as Allocate. The slot IDs are final,
  // but dirty victims remain pinned for background writeback.
  AllocateResult Reserve(const std::string& pool_id, uint32_t count,
                         uint32_t min_count = kAllRequired);
  // Wait for a subset of one reservation. A completed ticket remains valid
  // until release. This fence covers eviction reads, not device Commit.
  // If drop_queued, discard only the specified victims that the worker
  // has not claimed. A source already being read stays pinned as usual.
  Status WaitWritable(const std::string& pool_id, uint64_t reservation,
                      const std::vector<uint32_t>& slots, bool drop_queued = false);
  static constexpr uint32_t kAllRequired = UINT32_MAX;
  // More parts than a pool has devices to put them on is a caller's mistake.
  static constexpr uint32_t kMaxParts = 64;
  // `stamp` marks the slots these ops publish or release as unsettled until a
  // Commit at or past it; 0 means they are settled already.
  Status Apply(const std::string& pool_id, const std::vector<Op>& ops, uint64_t stamp = 0);
  // Every write the owner's device was issued before `committed` has landed.
  // A pool of several parts has got as far as its slowest part.
  Status Commit(const std::string& pool_id, uint64_t committed, uint32_t part = 0);
  // Return the leading prefix available locally or copied into settled free slots from a group
  // pool or the backing store.
  //
  // With dst_slots, copy from outside this pool into caller-held unindexed slots. Allocation and
  // apply may continue during the copy. Probes count the readable prefix across enabled sources
  // without copying.
  FetchResult Fetch(const std::string& pool_id, const std::vector<std::string>& keys,
                    const FetchOptions& options = {});
  Status Clear(const std::string& pool_id);
  Status Detach(const std::string& pool_id);
  // For memory that a process attaches of its own: to be held from before it does for as long
  // as the process lives.
  std::shared_ptr<void> Own(const std::string& pool_id, uint32_t part,
                            const ExternalMemory& external);
  // Detaches the pool if it has that memory and nobody owns it any more. An error means that
  // it has to be tried again, as with Detach. A quarantined pool stays as it is.
  Status DetachUnowned(const std::string& pool_id, uint32_t part, const ExternalMemory& external);
  // Calls that last as long as their caller wait here. False once StopWaits was called, which
  // is for a server that is about to stop: it waits for its calls.
  bool Wait(std::chrono::milliseconds time);
  void StopWaits();
  std::vector<PoolStats> Stats() const;

  // Prefer the least recently released spare. With keep_copies=N, a copy is spare if at least N
  // other pools still hold copies used more recently through publish, fetch or owner access. Fall
  // back to protected copies when necessary. UMBP_L1_KEEP_COPIES defaults to 1. Set it to 0 for
  // plain release order.
  void SetEvictionPolicy(uint32_t keep_copies);
  // Put a store under the pools. Before any pool is attached: a pool's
  // memory is made known to the store as it attaches, and a pool attached
  // earlier does not use the store.
  void SetBackingStore(std::shared_ptr<BackingStore> store,
                       const BackingStoreOptions& options = {});
  // Stop writing to and reading from the store, and wait for the writer
  // ahead. For the store's owner, before it closes the store; the pools'
  // memory is still taken out of it as they go.
  void StopBackingStore();
  bool HasPendingCopies() const;

  // A store key space and keys in it, as the pools name them.
  struct StoreKeys {
    std::string space;
    uint64_t key_bytes = 0;  // of one key's content
    std::vector<std::string> keys;
  };
  // The key spaces the pools write under now: what a store key is matched
  // against to find the pools' key in it.
  std::vector<std::string> StoreSpaces() const;
  // The store is about to drop `keys` of `space`: none of them counts as
  // stored from here on, and none is offered to the store again before
  // `StoreDropped` names it. A last L1 copy of one evicted in between is
  // counted lost. A write or a load of one of them that is in flight does not
  // mark it stored; one of any other key does.
  void StoreWillDrop(const std::string& space, const std::vector<std::string>& keys);
  // What became of keys named to `StoreWillDrop` (or dropped without notice):
  // gone[i] says the store no longer has keys[i]. A key it kept is offered to
  // it again when its turn comes, which costs the store a lookup.
  void StoreDropped(const std::string& space, const std::vector<std::string>& keys,
                    const std::vector<bool>& gone);
  // The store dropped everything it held.
  void StoreCleared();
  // For a store that has to free `bytes`: keys it was given that a pool still
  // holds, the most recently used first, at most `max_keys` of them. Naming a
  // key changes nothing: it counts as stored until the store reports its drop
  // (`StoreWillDrop`), so a key named and not dropped needs no correction.
  // Each pool is walked from its most recently used slot on, a slice at a time
  // and from where the last call stopped, so a key is named once in a walk of
  // its pool; a call looks at a bounded number of slots however large the
  // pools are, and gives the lock up between slices and between pools. Never
  // named: a key inside the share of a pool the writer ahead keeps written
  // (the next to be evicted from L1), one being written or dropped, one a copy
  // is reading, and -- where copies are kept in order of use -- a key through
  // any copy but its newest. Nothing with `release_held` off.
  // With the L1 master the pools of every server are asked first, through it
  // (`MasterApi::Duplicates`); the walk of this server's own follows for what
  // that leaves wanting. Not for an SSD: the pools do not know what medium a
  // key is on, the master does.
  // Whether it ever names any: not with `release_held` off.
  bool NamesHeldKeys() const;
  static constexpr size_t kReleaseKeys = 65536;
  std::vector<StoreKeys> ReleaseToStore(uint64_t bytes, size_t max_keys = kReleaseKeys,
                                        StoreMedium medium = StoreMedium::kMemory);
  // How long a pool whose walk has reached its end is left alone before it is
  // walked again from its most recently used slot. 5 s; settable for tests.
  void SetReleaseRest(std::chrono::milliseconds rest);
  // The slots one hold of the lock looks at, and the holds one call makes
  // over all pools (eight times as many while it has found no key). 2,048
  // and 96; settable for tests.
  void SetReleaseWalkLimits(size_t slice_slots, size_t call_slices);
  // Slots `ReleaseToStore` has looked at since the manager was made, and the
  // most it looked at in one hold of the lock. For tests and diagnostics.
  struct ReleaseWalk {
    uint64_t slots = 0;
    uint64_t longest_hold = 0;
  };
  ReleaseWalk ReleaseWalked() const;
  // Whether a grant passes over vacant slots their owner's device may still
  // be writing, evicting cold content instead, until nothing else is free.
  // Read from UMBP_L1_GRANT_SETTLED_FIRST at construction (default 1). Set
  // before any pool is in use.
  void SetGrantSettledFirst(bool on);
  // Whether a pool's content may be copied out of it into another pool: a
  // Fetch's source. Off, the pools of a group share nothing but the backing
  // store: a Fetch or a probe finds a key this pool does not hold in the
  // store or not at all, never in another pool. A copy another pool holds
  // then protects nothing, so every copy is written to the store as a last
  // copy is (at its eviction and ahead of it, once: the store's having it is
  // remembered with the key), and eviction takes the least recently released
  // slot whatever `keep_copies` says. For measuring what the exchange between
  // pools adds over the shared store, on one binary. Read from
  // UMBP_L1_PEER_SOURCE at construction (default 1). Set before any pool is
  // in use.
  void SetPeerSource(bool on);

  // A store call (Write, Read, Contains) or a copy between pools that takes
  // longer than `slow` is logged when it returns, with its pool, slots, bytes
  // and duration; one still in flight after `stuck` is logged once, with
  // what else is in flight and whether the pool manager's lock can be had.
  // 1 s and 10 s; settable for tests.
  void SetStallThresholds(std::chrono::milliseconds slow, std::chrono::milliseconds stuck);
  StallDiagnostics Diagnostics() const;

  // Configure once, before attaching pools. Peer discovery is static in this version.
  void ConfigurePeers(std::vector<std::shared_ptr<PeerApi>> peers);
  const std::string& Incarnation() const { return incarnation_; }
  PeerProbeResult Probe(const std::string& group, const std::vector<std::string>& keys,
                        const std::vector<uint64_t>& unit_bytes, const std::string& layout = "");
  PeerReadResult AcquireRead(const PeerReadRequest& request);
  Status ReleaseRead(const std::string& operation_id, const std::string& expected_incarnation,
                     bool drained);
  // `PeerApi::Holds`, answered for this manager's pools: Probe's lookup for
  // each key on its own, counted only when this server is the one that will
  // write the key when its last copy here goes. Takes no read reference and
  // no admission epoch.
  PeerHoldsResult Holds(const std::string& group, const std::vector<std::string>& keys,
                        const std::vector<uint64_t>& unit_bytes, const std::string& layout = "",
                        uint64_t generation = 0);

  // The L1 master (doc/design-l1-master.md). Set once, before any pool is
  // attached, on a server whose store the master places. From then on the
  // pools queue what they gain and lose for it, the writer ahead asks it
  // about a last copy before writing it, and a fetch asks it which peers hold
  // what this server lacks. Until a batch has been answered the pools behave
  // as without it: every last copy is written here, every peer is probed.
  void SetMaster(std::shared_ptr<MasterApi> master);
  // The next batch for the master, of at most `max_keys` keys. The first one
  // after `SetMaster`, after `MasterLost`, and after anything that makes what
  // was said before useless (a `Clear`, a pool that can no longer be written
  // from) opens a new session: every grant is forgotten, what was queued for
  // the old session is dropped, and what the pools hold is sent again, a
  // slice per batch.
  MasterEvents TakeMasterEvents(size_t max_keys = 16384);
  // The master's answer to `sent`. Grants and keys taken back are applied
  // only within the session `sent` was taken in, and a grant only to the copy
  // that was asked about. The answer to the batch that completed a session's
  // account of what the pools hold also makes every `stored` mark forgotten:
  // what the store dropped on another node while the master did not know
  // this server held the block was not heard of, so it is offered again (the
  // store answers "already there" for what it still has).
  void ApplyMasterReply(const MasterEvents& sent, const MasterReply& reply);
  // The master does not answer, or does not know this server's session:
  // every grant is forgotten at once and every last copy is written here,
  // until a batch opens a new session. A grant is not believed either once
  // the master has not been heard from for two seconds, whoever notices.
  void MasterLost();

 private:
  enum class SlotState : uint8_t { kVacant, kCached, kHeld, kFilling };

  struct Pool;

  struct Holder {
    Pool* pool = nullptr;
    uint32_t slot = 0;
  };

  // The slots that hold one key, oldest first: nearly always one or two, so
  // they sit in the index entry itself.
  class Holders {
   public:
    size_t size() const { return size_; }
    bool empty() const { return size_ == 0; }
    Holder* begin() { return more_.empty() ? inline_ : more_.data(); }
    Holder* end() { return begin() + size_; }
    const Holder* begin() const { return more_.empty() ? inline_ : more_.data(); }
    const Holder* end() const { return begin() + size_; }
    Holder& operator[](size_t i) { return begin()[i]; }
    const Holder& operator[](size_t i) const { return begin()[i]; }
    void push_back(const Holder& holder);
    // Drop element `i`, keeping the others' order.
    void erase(size_t i);
    // Make element `i` the newest.
    void move_to_back(size_t i);
    // The element for `pool`, or size().
    size_t find(const Pool* pool) const;

    // The backing store was given this key's content (written ahead, or it
    // was loaded from there): its last copy needs no write when evicted.
    bool stored = false;
    // A write of this key's content to the store is in flight.
    bool writing = false;
    // Drops of this key the store has announced and not yet reported the
    // outcome of (more than one when two of its evictions overlap): not
    // offered to the store, and not marked stored, meanwhile.
    uint8_t dropping = 0;
    // One of those drops was reported as carried out: the key is gone,
    // whatever a report still to come says it saw before that.
    bool drop_gone = false;
    // The master has said that a store is about to drop the block, and not yet
    // that it has: whoever writes it waits for that (`Duty::kDropped`), so also
    // a server the key comes back to meanwhile, and no answer of the store that
    // it has the block counts until then.
    bool drop_told = false;
    // The L1 master: who writes this key when its last copy here goes
    // (`Duty`), and the session of the master that was said in. Read through
    // `DutyLocked`: in any other session the key has not been asked about.
    // While the master is being asked, `ask` is which question it is: the
    // answer to another one (of a copy of this key since evicted) is not this
    // copy's. For a key taken back at a store drop here, when that was, and
    // then when the master told of the drop (`MasterMillisLocked`).
    uint8_t duty = 0;
    uint32_t duty_session = 0;
    // The number of the last HOLD of the key among the events for the master.
    uint32_t said_event = 0;
    // The session the master was told in that this server holds the key; 0: in
    // none. Read through `SaidLocked`.
    uint32_t said_session = 0;
    uint32_t ask = 0;

   private:
    static constexpr size_t kInline = 3;
    Holder inline_[kInline];
    uint32_t size_ = 0;
    std::vector<Holder> more_;  // every element, once there are more than kInline
  };

  // A group's content index: key -> who holds it. An entry never moves, so a
  // slot points at the entry of the key it holds and reaches its holders
  // without a lookup.
  using Content = std::unordered_map<std::string, Holders>;
  using ContentEntry = Content::value_type;

  static constexpr uint32_t kNoSlot = UINT32_MAX;

  struct PendingWrite;
  using WriteQueue = std::list<PendingWrite>;

  struct Slot {
    SlotState state = SlotState::kVacant;
    bool writeback_pending = false;
    // A direct link keeps a demand fence proportional to its requested IDs.
    // The worker invalidates it under mutex_ before reading any source.
    uint32_t queued_index = kNoSlot;
    WriteQueue::iterator queued_batch{};
    uint64_t reservation = 0;  // retained through completion, invalidated on release
    // A cached slot stands in `Pool::lru`, or in `Pool::kept` when `kept`.
    bool kept = false;
    uint32_t pins = 0;     // in-flight copies reading this slot
    uint32_t writers = 0;  // held destinations may not be released or published while writing
    // Its neighbours in that list.
    uint32_t prev = kNoSlot;
    uint32_t next = kNoSlot;
    // Each settles once the pool's `committed` reaches it. A slot may be read
    // from outside when its content has landed, and filled from outside when
    // its owner has stopped using it; releasing a published slot does not
    // unsettle what it holds.
    uint64_t written = 0;
    uint64_t released = 0;
    // The key this slot holds, as its entry in the group's index; null: none.
    ContentEntry* content = nullptr;
    // Peer last copy: a peer said it holds the key this slot holds now, and
    // when it was asked. Cleared whenever `content` changes, so the answer
    // never outlives the key it was given for.
    bool peer_held = false;
    Clock::time_point peer_held_at{};
    // Peer last copy: when what a peer said about this slot's key stopped
    // standing (`WithdrawPeerAnswerLocked`): the store gave the key up or is
    // dropping it, or the group moved to another key space. A peer's answer
    // asked up to then may rest on a write of its own that the store answered
    // with the copy now gone, or be for the key space left behind.
    Clock::time_point peer_withdrawn_at = Clock::time_point::min();
  };

  // Slots linked through `Slot::prev` / `Slot::next`.
  struct SlotList {
    uint32_t head = kNoSlot;
    uint32_t tail = kNoSlot;
    uint32_t size = 0;
  };

  struct Group;

  struct PeerHint {
    // One proved prefix from probe_only; AcquireRead must still resolve and pin it.
    std::vector<std::string> keys;
    std::shared_ptr<PeerApi> peer;
    std::string incarnation;
    uint64_t read_epoch = 0;
    uint32_t max_keys = 0;  // as in PeerProbeResult
  };

  // One allocation of a pool, on one device.
  struct Part {
    bool attached = false;
    int device = -1;
    void* base = nullptr;
    uint64_t bytes = 0;
    ExportedMemory exported;
    bool external = false;   // adopted, not allocated: unmap, never free
    void* mapped = nullptr;  // what Import returned, for Unimport
    std::string external_handle;
    std::string external_kind;
    uint64_t external_offset = 0;
    bool registered = false;  // known to the backing store (`AddMemory`)
    Layout layout;
    bool bound = false;
    uint64_t committed = 0;  // how far this part's device has got

    bool Positional() const { return bound && layout.regions.front().identity.empty(); }
  };

  struct Pool {
    std::string id;
    // Tells this pool from a later one attached under the same id.
    uint64_t serial = 0;
    std::string group;
    Group* content_group = nullptr;  // set once every part is bound
    std::vector<Part> parts;
    // Logical slot order. Legacy layouts retain part/region order; named
    // layouts sort by identity, so PP and DP can address the same bytes.
    std::vector<std::pair<uint32_t, uint32_t>> region_order;
    std::vector<std::pair<std::string, uint64_t>> schema;
    std::string peer_layout;
    // Every part attached and bound: the pool has slots and can be opened.
    bool bound = false;
    // Every part is known to the backing store: evicted last copies go there.
    bool backed = false;
    bool quarantined = false;  // Copy or unmap completion has not been confirmed.
    bool unmapping = false;    // A detach is still releasing the parts outside mutex_.
    bool unowned = false;      // Its process has ended: see DetachUnowned.
    // Names the group and how its slots are cut, for the store's key space.
    std::string space_prefix;
    uint32_t num_slots = 0;
    std::vector<Slot> slots;
    std::set<uint32_t> vacant;
    // Vacant slots their owner's device may still be writing, by the stamp
    // that settles each: handed out only when nothing else can be
    // (`settled_first_`), and moved to `vacant` once `committed` passes them.
    std::set<std::pair<uint64_t, uint32_t>> unsettled;
    SlotList lru;  // cached slots, coldest first
    // Cached slots an eviction passed over as last copies (`keep_copies`),
    // oldest first. Evicted from only when `lru` has nothing to take.
    SlotList kept;
    PeerHint probe_hint;
    uint32_t held = 0;
    uint32_t busy = 0;       // in-flight copies into or out of this pool
    uint64_t committed = 0;  // how far the owner's devices have got: the slowest part
    uint64_t evicted = 0;
    uint64_t evicted_spare = 0;  // of those, evictions that left another pool holding the key
    uint64_t fetched_in_slots = 0;
    uint64_t fetched_in_bytes = 0;
    uint64_t served_out_slots = 0;
    uint64_t copy_micros = 0;
    uint64_t written_back_slots = 0;
    uint64_t reserved_victims = 0;
    uint64_t drained_victims = 0;  // completed or cancelled
    uint64_t dropped_queued_slots = 0;
    uint64_t reservation_waits = 0;
    uint64_t reservation_wait_micros = 0;
    uint64_t written_ahead_slots = 0;
    uint64_t loaded_slots = 0;
    uint64_t lost_slots = 0;
    uint64_t tier_micros = 0;
    uint64_t published_slots = 0;
    uint64_t offered_slots = 0;
    // Slots holding a key the store has not been given (`Holders::stored`).
    uint64_t unstored = 0;
    uint64_t store_released_slots = 0;
    uint64_t store_dropped_held_slots = 0;
    uint64_t peer_held_ahead_slots = 0;
    uint64_t peer_held_evictions = 0;
    uint64_t peer_holds_calls = 0;
    uint64_t peer_holds_keys = 0;
    uint64_t master_asked_keys = 0;
    uint64_t left_to_peer_slots = 0;
    uint64_t left_to_peer_evictions = 0;
    uint64_t taken_back_slots = 0;
    // `ReleaseToStore` leaves a pool whose walk reached its end alone until then.
    std::chrono::steady_clock::time_point release_not_before{};
    // Where `ReleaseToStore` has got to in this pool's cached slots, from the
    // most recently used on: `lru` backwards, then `kept` backwards.
    struct ReleasePass {
      bool active = false;        // a walk is under way
      bool in_kept = false;       // which list `cursor` is in: `lru`, then `kept`
      uint32_t cursor = kNoSlot;  // the next slot to look at; kNoSlot: the list's end
      uint32_t last = kNoSlot;    // the slot looked at before it; kNoSlot: none in this list
      size_t budget = 0;          // slots the walk may still look at before the kept share
      uint64_t evicted_seen = 0;  // `evicted` when the budget was last brought up to date
      std::chrono::steady_clock::time_point at{};  // when a slice of it was last walked
    } release;
    // Write-through: slots published and not yet looked at, in the order they
    // were published -- which is the order they settle in -- and those whose
    // content has landed, waiting for the writer, which takes the newest.
    std::deque<uint32_t> fresh;
    std::deque<uint32_t> ready;
    // The L1 master: slots published whose content had not landed then, and
    // the stamp it was to land with. Said to be held here once it has.
    std::deque<std::pair<uint32_t, uint64_t>> unsaid;
    // Where the writer ahead has got to in this pool's cached slots: it walks
    // them a slice at a time, never the whole pool under the lock.
    struct AheadPass {
      uint64_t sweep = 0;         // the sweep this pool was last walked in
      bool active = false;        // a walk is under way
      bool in_lru = false;        // which list `cursor` is in: `kept`, then `lru`
      uint32_t cursor = kNoSlot;  // the next slot to look at; kNoSlot: the list's end
      size_t budget = 0;          // last copies the walk may still look at
    } ahead;
  };

  // A slot whose content goes to the backing store.
  struct StoreSlot {
    uint32_t slot = 0;
    std::string key;
  };

  // What a store call made without the lock needs: taken under it.
  struct StoreCall {
    std::shared_ptr<BackingStore> store;  // null: the pool has no store
    std::string space;
    uint64_t generation = 0;
    uint32_t threads = 1;
  };

  // All source slots are held and pinned. One busy reference keeps the pool
  // and its layout alive for this entire batch, including time on the queue.
  struct PendingWrite {
    Pool* pool;
    StoreCall call;
    std::vector<StoreSlot> slots;
    size_t remaining = 0;
  };

  struct Group {
    // Per part index, the slot size of each region; empty until a pool of the
    // group binds that part.
    std::vector<std::vector<uint64_t>> unit_bytes;
    size_t positional_parts = 0;  // Includes bound parts of a pool still assembling.
    std::vector<std::pair<std::string, uint64_t>> schema;
    Content content;
    uint64_t slots = 0;  // of every pool bound so far: what `content` is sized for
    // Part of the store's key space. A Clear moves the group to a new one:
    // what it wrote before can no longer be found.
    uint64_t generation = 0;
    // Keys of this group the store said it dropped, and those of them a pool
    // still held.
    uint64_t store_dropped_keys = 0;
    uint64_t store_dropped_held_keys = 0;
    // The L1 master: how this group's pools are cut (`Pool::space_prefix`),
    // which with the generation names its keys to the master as to the
    // store. A group whose pools are cut in more than one way has no one
    // name for a key, and is left out of the master's directory.
    std::string space_prefix;
    bool mixed_cut = false;
  };

  struct CopyStep {
    Pool* src = nullptr;  // null: from the backing store
    uint32_t src_slot = 0;
    uint32_t dst_slot = 0;
    size_t key_index = 0;
  };

  struct ReadGrant {
    PeerReadRequest request;
    PeerReadResult result;
    std::vector<Holder> sources;
    bool released = false;
  };
  struct PendingRelease {
    std::shared_ptr<PeerApi> peer;
    std::string incarnation;
    bool ready = false;  // Set only after no submission or a confirmed drain.
    Clock::time_point retry_at;
    unsigned attempts = 0;
  };
  uint64_t ReadEpochLocked();
  bool ReserveRelease(const std::string& operation, std::shared_ptr<PeerApi> peer,
                      const std::string& incarnation);
  void FinishRelease(const std::string& operation, const PeerReleaseResult& result);
  void RetryReleases();
  FetchResult FetchLocal(const std::string& pool_id, const std::vector<std::string>& keys,
                         const FetchOptions& options, bool allow_store = false);
  FetchResult FetchPeers(const std::string& pool_id, const std::vector<std::string>& keys,
                         const FetchOptions& options);
  // Makes one batch a part, side by side: the parts are on different devices.
  // Returns when none is running any more, or cannot be told to have ended.
  std::vector<CopyOutcome> CopyParts(
      const Pool& pool, const std::vector<std::vector<MemoryApi::Fragment>>& fragments);
  // The copy of a granted read into the first of `dst_slots`, a batch per part
  // in the order of the destination addresses. Every range is checked against
  // the view it lies in. What was mapped for it is in `mappings`, also when
  // this fails.
  bool PlanPeerCopy(const Pool& pool, const PeerReadResult& read, const uint32_t* dst_slots,
                    std::vector<std::pair<int, void*>>* mappings,
                    std::vector<std::vector<MemoryApi::Fragment>>* fragments, std::string* error);
  // `same`: the pool last found to have `layout`, for a caller with many keys:
  // the string names every region, and is compared once instead of per key.
  const Holder* PeerSourceLocked(const std::string& group, const std::string& key,
                                 const std::string& layout, const Pool** same = nullptr);
  bool PeerShapeLocked(const std::string& group, const std::vector<uint64_t>& units,
                       const std::string& layout) const;
  static std::vector<uint64_t> Units(const Pool& pool);
  Pool* FindLocked(const std::string& pool_id);
  static void PushBack(Pool* pool, SlotList* list, uint32_t slot);
  static void PushFront(Pool* pool, SlotList* list, uint32_t slot);
  static void Unlink(Pool* pool, SlotList* list, uint32_t slot);
  // Stop advertising `slot`'s key. The slot keeps its state.
  void UnindexLocked(Pool* pool, uint32_t slot);
  // Take a cached slot off whichever list it stands in.
  void UncacheLocked(Pool* pool, uint32_t slot);
  // Whether evicting `slot` leaves `keep_copies_` newer copies of its key in
  // the group (or it has no key).
  bool IsSpareLocked(const Pool* pool, uint32_t slot) const;
  // A key gained a holder, its newest: the copy this pushes out of the newest
  // `keep_copies_` is spare, and the coldest spare copy of its pool.
  void HolderAddedLocked(Holders* holders);
  // The owner took `slot` for a request: its copy is the newest of its key.
  void HolderUsedLocked(Pool* pool, uint32_t slot);
  void ResetSlotsLocked(Pool* pool);
  // `slot` becomes vacant / a vacant slot is taken by its owner.
  void VacateLocked(Pool* pool, uint32_t slot);
  void UnvacateLocked(Pool* pool, uint32_t slot);
  // A free slot for new content, or false. Appends the key it destroyed; with
  // `evicted` null only a vacant slot is taken. `settled_only` is for a taker
  // other than the owner, which must not write where the owner still may.
  // With `victims`, an evicted slot whose content is the group's last L1 copy
  // and not yet in the backing store is appended: the caller writes it back
  // before anything writes the slot.
  bool TakeFreeLocked(Pool* pool, uint32_t* slot, std::vector<std::string>* evicted,
                      bool settled_only = false, std::vector<StoreSlot>* victims = nullptr);
  // The pool's store call; `.store` is null when the pool has none.
  StoreCall StoreCallLocked(const Pool* pool) const;
  // The key space of a group's blocks in the store, and its name at the
  // master: how the pools are cut (`Pool::space_prefix`) and the generation.
  // `L1Directory::Locate` takes the generation off again by this form.
  static std::string SpaceName(const std::string& prefix, uint64_t generation) {
    return prefix + "/" + std::to_string(generation);
  }
  // What a slot of `pool` weighs, over all its parts.
  static uint64_t SlotBytes(const Pool& pool);
  bool BackedLocked(const Pool* pool) const {
    return store_on_ && pool->backed && !pool->quarantined;
  }
  // Whether `slot`'s content is the last a fetch could reach in L1: no other
  // pool of the group holds its key in a copy that can be read, or pools are
  // not each other's sources.
  bool LastCopyLocked(const Slot& slot) const;
  // How many copies of a key eviction keeps: none to speak of when no pool
  // can read another's.
  uint32_t KeepCopiesLocked() const { return peer_source_ ? keep_copies_ : 0; }
  // Whether `slot`'s content is the group's last L1 copy and the backing
  // store has not been given it.
  bool NeedsWriteBackLocked(const Pool* pool, const Slot& slot) const;
  // Write `slots` of `pool` to the backing store. The caller keeps the slots
  // from changing (it holds them, or has pinned them) and holds `busy` on the
  // pool; called without the lock. result[i]: slots[i] is stored.
  std::vector<bool> WriteBack(Pool* pool, const std::vector<StoreSlot>& slots,
                              const StoreCall& call, bool ahead);
  // The fragments of `slot`, in the order every pool of its shape names them.
  static void AppendFragments(const Pool& pool, uint32_t slot,
                              std::vector<BackingStore::Fragment>* out);
  // One Write (or Read) of `blocks`, split over `call.threads` store calls.
  static std::vector<bool> StoreBlocks(const StoreCall& call,
                                       std::vector<BackingStore::Block> blocks, bool write);
  void StoreWorker();
  AllocateResult Grant(const std::string& pool_id, uint32_t count, uint32_t min_count,
                       bool defer_writeback);
  void ReservationWorker();
  void DropQueuedLocked(Pool* pool, Slot& slot);
  // What one round of a writer did.
  struct WriterRound {
    int written = -1;        // slots the store took; -1: none were offered
    bool sweep_done = true;  // (ahead) every pool has been walked to its end
  };
  // Write-through: the newest settled published blocks of one pool.
  WriterRound WriteFresh();
  // Ahead of eviction: one slice of one pool's coldest last copies.
  WriterRound WriteAhead();
  // Pin `slots` of `pool` and write them outside the lock (which `lock`
  // holds on entry and on return); mark what the store took as stored.
  int WritePinnedLocked(std::unique_lock<std::mutex>& lock, Pool* pool,
                        const std::vector<StoreSlot>& slots);
  // Whether the peers are asked before a last copy is written ahead.
  bool PeerLastCopyLocked() const {
    return store_options_.peer_last_copy && peer_source_ && !peers_.empty();
  }
  // Whether a peer said it holds `slot`'s key recently enough for an eviction
  // to believe it.
  bool PeerHeldLocked(const Slot& slot) const;
  // Whether this server will write `key` to the store when its last copy
  // here goes: what `Holds` answers a peer that would otherwise write it.
  // The promise is kept by the eviction in `TakeFreeLocked`: a change to what
  // that writes has to change this too.
  bool WritesLastCopyLocked(const std::string& group, const std::string& key,
                            const std::string& layout);
  // Peer last copy: what a peer said about `holders`' key, or about every key
  // of `group`, no longer stands. The slots lose the answer and are asked
  // about again; an answer still on its way is not believed. Returns whether
  // a slot had one. `at` is the time of the event, read once by a caller that
  // withdraws for many keys.
  bool WithdrawPeerAnswerLocked(const Holders& holders);
  static bool WithdrawPeerAnswerLocked(const Holders& holders, Clock::time_point at);
  bool WithdrawPeerAnswersLocked(Group* group);
  // Peer last copy: ask the peers which of `slots`' keys they hold, outside
  // the lock (which `lock` holds on entry and on return) and without pinning
  // anything. A slot a peer holds is stamped and taken out of `slots`; so is
  // one that no longer holds the key asked for, or can no longer be written.
  void AskPeersLocked(std::unique_lock<std::mutex>& lock, Pool* pool,
                      std::vector<StoreSlot>* slots);
  // ---- The L1 master (doc/design-l1-master.md) ----
  // Who writes a key when its last copy here goes.
  enum class Duty : uint8_t {
    kUnasked,  // this server; the master has not been asked
    kAsking,   // this server, until the master answers
    kMine,     // this server: the master said so, or took the key back
    kDropped,  // this server: a store copy went here or is about to go anywhere, of which the
               // master is still to tell
    kTold,     // this server: the master has told of that drop; asked again in a moment
    kLeft,     // another server that holds the key: nothing is written here
  };
  enum class MasterState : uint8_t {
    kOff,      // no master: nothing below does anything
    kDown,     // no session: nothing is queued, asked or believed
    kSyncing,  // a session, still sending what the pools hold: nothing asked yet
    kReady,
  };
  struct MasterEvent {
    MasterEvents::Kind kind;
    const Group* group;
    std::string key;
    uint32_t ask = 0;  // kAsk: `Holders::ask` of the copy asked about
  };
  bool SessionLocked() const { return master_state_ >= MasterState::kSyncing; }
  Duty DutyLocked(const Holders& holders) const {
    if (master_state_ == MasterState::kOff) return Duty::kUnasked;
    const Duty duty = static_cast<Duty>(holders.duty);
    // A store copy that went here did so in whatever session: the wait for
    // the master to tell of it outlives one, and stands while there is none.
    // Asked in a new session before that, the master would again leave the key
    // to a server whose mark is as stale as the copy.
    if (duty == Duty::kDropped || duty == Duty::kTold) return duty;
    return SessionLocked() && holders.duty_session == static_cast<uint32_t>(master_session_)
               ? duty
               : Duty::kUnasked;
  }
  // Whether the master has been told that this server holds the key, and not
  // since that it does not.
  bool SaidLocked(const Holders& holders) const {
    return master_state_ >= MasterState::kSyncing &&
           holders.said_session == static_cast<uint32_t>(master_session_);
  }
  // `slot` has content. The master is told that the key is held here with the
  // first copy of it that another server could read: one whose content has
  // landed. A server that was left the key before that would have nothing to
  // read here, and nothing would be written if this one's owner died.
  void SayHeldLocked(Pool* pool, uint32_t slot);
  // Whether the master has answered the call that told it: from then on it
  // tells this server of every drop of the block, whatever node's store it was.
  bool HeardLocked(const Holders& holders) const {
    return SaidLocked(holders) && static_cast<int32_t>(holders.said_event - master_answered_) <= 0;
  }
  // The same once the content has landed; what has since then: at most
  // `max_slots`, and whether that was all.
  void SayOnceLandedLocked(Pool* pool, uint32_t slot);
  bool SayLandedLocked(size_t max_slots);
  // A copy of the key went here. The master is told once none is left that
  // could be read, and what it said of the key goes with that.
  void SayGoneLocked(const Pool* pool, const std::string& key, Holders* holders);
  void SetDutyLocked(Holders* holders, Duty duty) const {
    holders->duty = static_cast<uint8_t>(duty);
    holders->duty_session = static_cast<uint32_t>(master_session_);
  }
  // Whether a group's keys are named to the master.
  static bool MasterNamesLocked(const Group* group) {
    return group != nullptr && !group->mixed_cut && !group->space_prefix.empty();
  }
  static std::string MasterSpaceLocked(const Group& group) {
    return SpaceName(group.space_prefix, group.generation);
  }
  // Whether the writer ahead asks the master before it writes a last copy of
  // `pool`.
  bool MasterAsksLocked(const Pool* pool) const;
  // Queues the question about `key`, held by `holders`. False: no room.
  bool AskMasterLocked(Pool* pool, const std::string& key, Holders* holders);
  // Whether a key can be left to this server: it writes its own last copies
  // at their eviction, and its pools can be read by the other servers.
  bool MasterTakesKeysLocked() const;
  // Whether `holders`' key is another server's to write: the master left it
  // to one, and was heard from recently enough to have said so if that
  // server's copy had gone.
  bool LeftLocked(const Holders& holders) const;
  // The master took a key back: it is this server's to write. Returns
  // whether a slot the writer ahead was passing over is its to write now.
  bool TakeBackLocked(Holders* holders);
  // The owner took `slot` for a request. What the master said of its key when
  // the copy was among the next to go no longer stands: the key is this
  // server's again, the master hears that the copy is in use (its block in
  // the store is one too many from now on, and others may rely on it), and is
  // asked again once it has cooled.
  void UsedAgainLocked(Pool* pool, uint32_t slot);
  // `ReleaseToStore`: what the master names, which is what the pools of every
  // server hold. Gives the lock up for the call. False: it was not answered.
  bool AskDuplicatesLocked(std::unique_lock<std::mutex>& lock, StoreMedium medium,
                           uint64_t* wanted_bytes, size_t* wanted_keys,
                           std::vector<StoreKeys>* out);
  // A store copy another server may count on is going, on this node or at
  // this server's request (load and remove): the key is this server's until
  // the master, which hears of the drop later, has told every server that
  // holds the block. Its notice reaches this server too, and a moment after
  // it the key is asked about again.
  void DroppedHereLocked(Holders* holders);
  // The manager's clock in milliseconds, for the two waits of a key taken
  // back at a store drop (kept in `Holders::ask`, which a question uses
  // otherwise). Wraps; only differences are used.
  uint32_t MasterMillisLocked() const {
    return static_cast<uint32_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(now_().time_since_epoch()).count());
  }
  // `StoreDropped`, for a drop by this node's own store (`here`) or one on
  // another node that the master told of.
  void StoreDroppedAt(bool here, const std::string& space, const std::vector<std::string>& keys,
                      const std::vector<bool>& gone);
  // Queues what happened to a key of `pool`'s group.
  void MasterNoteLocked(MasterEvents::Kind kind, const Pool* pool, const std::string& key);
  // Nothing the master was told or said stands any more.
  void MasterLostLocked();
  // A pool of `group` was bound or went: how the group's pools are cut, and
  // with it the name of its keys at the master, may have changed.
  void NameGroupLocked(Group* group);

  // The periodic line of a pool's store counters.
  void LogStoreLocked(const Pool* pool) const;
  void StopStoreWorker();
  // A key gained or is about to lose `pool` as a holder; the store was given
  // a key; nothing a group wrote can be found any more.
  static void HolderGainedLocked(Pool* pool, const Holders& holders);
  static void HolderLostLocked(Pool* pool, const Holders& holders);
  static void MarkStoredLocked(Holders* holders);
  static void ClearStoredLocked(Holders* holders);
  // A store write or load of `keys` under `call` starts (takes the lock) /
  // has ended: what `EndStoreFlightLocked` returns says, per key, whether the
  // store reported a drop of it in between.
  void BeginStoreFlight(const StoreCall& call, const std::vector<std::string>& keys);
  std::vector<bool> EndStoreFlightLocked(const StoreCall& call,
                                         const std::vector<std::string>& keys);
  // The store reported a drop of `key` of `space`, or (`key` null) of all.
  void NoteStoreDropLocked(const std::string& space, const std::string* key);
  // One slice of `ReleaseToStore`'s walk of `pool`: at most `want` keys are
  // appended to `keys`. Returns the slots looked at; `*more` says whether the
  // pool's walk goes on.
  size_t ReleaseSliceLocked(Pool* pool, size_t want, std::chrono::steady_clock::time_point now,
                            std::vector<std::string>* keys, bool* more);
  static void ForgetStoredLocked(Group* group);
  // The group whose pools write under `space` now, or null.
  Group* GroupOfSpaceLocked(const std::string& space);
  // Whether the store may be offered `holders`' key: not there already, no
  // write of it in flight, and not about to be dropped.
  static bool OfferableLocked(const Holders& holders) {
    return !holders.stored && !holders.writing && !holders.dropping;
  }

  // A store call or a copy between pools in flight, for the stall reports.
  class Flight;
  struct FlightRecord {
    const char* what = "";
    std::string pool;
    size_t slots = 0;
    uint64_t bytes = 0;
    std::chrono::steady_clock::time_point since;
    bool reported = false;
  };
  uint64_t BeginFlight(const char* what, const std::string& pool, size_t slots, uint64_t bytes);
  void EndFlight(uint64_t id);
  void Watchdog();
  // Calls inside the pool manager, by kind, for the same reports.
  enum CallKind {
    kAttach,
    kBindLayout,
    kOpen,
    kAllocate,
    kApply,
    kCommit,
    kFetch,
    kClear,
    kDetach,
    kCallKinds
  };
  class CallScope;
  static bool Readable(const Pool& pool, const Slot& slot) {
    return !pool.quarantined && !pool.unowned && slot.writers == 0 &&
           slot.written <= pool.committed;
  }
  static bool Fillable(const Pool& pool, const Slot& slot) {
    return slot.released <= pool.committed && slot.written <= pool.committed;
  }
  bool HasPinnedFreeLocked(const Pool* pool) const;
  bool HasPendingAttachLocked(const std::string& pool_id) const;
  Status WaitIdleLocked(std::unique_lock<std::mutex>& lock, const std::string& pool_id,
                        const char* operation, bool detaching = false);
  // Waits, without the lock, for the pool's copies to finish. Destroys nothing
  // if the pool was detached or replaced under its id in the meantime.
  Status DestroyLocked(std::unique_lock<std::mutex>& lock, Pool* pool);
  // Take a part's memory out of the backing store, then unmap it if adopted
  // or free it if allocated. Without the lock: the store may make this wait
  // for its calls in flight.
  Status ReleasePart(Part& part);
  // Whether a slot of `src` can be copied into `dst`: the same parts, each
  // with the same regions.
  static bool SameShape(const Pool& src, const Pool& dst);

  std::shared_ptr<MemoryApi> api_;
  uint32_t keep_copies_ = 0;
  std::shared_ptr<BackingStore> store_;
  // Off once the store's owner is closing it: `store_` then only takes the
  // pools' memory back.
  bool store_on_ = false;
  BackingStoreOptions store_options_;
  // Protected by mutex_. A pressure notification applies to the whole store.
  bool store_pressure_ = false;
  void NoteStorePressureLocked();
  bool WriteAtPublishLocked() const {
    return store_options_.adaptive ? !store_pressure_ : store_options_.write_at_publish;
  }
  bool RemoveOnLoadLocked() const {
    return store_options_.remove_on_load && (!store_options_.adaptive || store_pressure_);
  }
  // The writers: write-through and ahead of eviction (`ahead_writers` of them,
  // each a batch of its own at a time).
  std::vector<std::thread> store_workers_;
  std::condition_variable store_wake_;
  std::thread reservation_worker_;
  std::condition_variable reservation_wake_;
  WriteQueue pending_writes_;
  uint64_t next_reservation_ = 1;
  bool stopping_ = false;
  // Load and remove: keys just loaded from the store, to be given up there
  // once its read lease on them has run out.
  struct PendingRemove {
    std::string space;
    std::string key;
    std::chrono::steady_clock::time_point ready;
    uint8_t tries = 0;
  };
  std::deque<PendingRemove> pending_removes_;
  std::thread remove_worker_;
  std::condition_variable remove_wake_;
  // Cleared when the manager is destroyed from inside the remover's own store
  // call (the store reports the drop on the calling thread, through a hook
  // that may hold the manager's last reference): the remover then returns
  // without touching the manager again.
  std::shared_ptr<std::atomic<bool>> remove_alive_ = std::make_shared<std::atomic<bool>>(true);
  uint64_t removes_done_ = 0;  // the store freed its copy; the block is written again at eviction
  uint64_t removes_kept_ = 0;  // the store kept it (leased, in flight): it stays marked stored
  uint64_t removes_skipped_ = 0;  // no pool held it any more, or it was being written or dropped
  void RemoveWorker();
  // The writer ahead's sweep over the pools, the pool it walked last, and
  // when it may walk again: it leaves the lock alone nine tenths of the time.
  uint64_t ahead_sweep_ = 1;
  uint64_t ahead_last_serial_ = 0;
  std::chrono::steady_clock::time_point ahead_not_before_{};
  uint64_t fresh_last_serial_ = 0;
  // The keys of the store writes and loads in flight ("space\0key"), and
  // whether the store reported a drop of that key meanwhile: such a write or
  // load does not mark its key stored -- the store may have dropped it since
  // it took or supplied it. A drop of another key changes nothing for it.
  struct StoreFlight {
    uint32_t flights = 0;
    bool dropped = false;
  };
  std::unordered_map<std::string, StoreFlight> store_flights_;
  // Where `ReleaseToStore` left off: the pools take turns.
  uint64_t release_last_serial_ = 0;
  std::chrono::milliseconds release_rest_{5000};
  size_t release_slice_ = 2048;
  size_t release_call_slices_ = 96;
  uint64_t release_walked_slots_ = 0;
  uint64_t release_longest_hold_ = 0;
  // A grant prefers evicting cold content to handing out a slot whose owner's
  // writes have not landed (UMBP_L1_GRANT_SETTLED_FIRST, default on).
  bool settled_first_ = true;
  // Pools are each other's fetch sources (UMBP_L1_PEER_SOURCE, default on).
  bool peer_source_ = true;
  const std::string incarnation_;
  uint64_t next_read_ = 0;
  std::vector<std::shared_ptr<PeerApi>> peers_;
  // What a peer said of itself when it was last probed, in the order of
  // `peers_`: what a read of it has to name, so that one on the master's word
  // needs no probe. Good until the peer restarts or its read epoch ends.
  struct PeerIdentity {
    std::string incarnation;
    uint64_t read_epoch = 0;
    Clock::time_point at{};
    uint32_t max_keys = 0;  // as in PeerProbeResult; no epoch ends it
  };
  std::vector<PeerIdentity> peer_identities_;
  // Peer last copy: per peer, when it may be asked again after a Holds call
  // of it failed (an old or unreachable peer is not asked every round).
  std::vector<Clock::time_point> peer_holds_retry_;
  // Holds calls answered "nothing held" because the asker is in another store
  // generation of the group, for a log line now and then.
  uint64_t holds_other_generation_ = 0;
  // The L1 master. `master_session_` counts this manager's sessions with it
  // and steps whenever the grants of the current one stop standing, which is
  // what makes every key's `duty` unasked again at once.
  std::shared_ptr<MasterApi> master_;
  MasterState master_state_ = MasterState::kOff;
  uint64_t master_session_ = 0;
  bool master_takes_keys_ = false;  // what the current session told the master
  // The current session has not yet had the answer to its last slice of what
  // the pools hold: the `stored` marks are forgotten when it comes.
  bool master_forget_pending_ = false;
  // When the master last answered a batch of the current session.
  Clock::time_point master_heard_at_{};
  std::deque<MasterEvent> master_outbox_;
  // Events queued so far, handed over, and answered by the master.
  uint32_t master_events_ = 0;
  uint32_t master_taken_ = 0;
  uint32_t master_answered_ = 0;
  uint32_t master_asks_ = 0;        // questions put so far: the next one's number
  uint64_t master_duplicates_ = 0;  // keys the master named to `ReleaseToStore`
  uint64_t master_unshared_ = 0;    // keys left unwritten that no other server has ever held
  // Where the current session has got to in sending what the pools hold: the
  // pool being walked (by serial) and the next slot of it.
  uint64_t master_walk_serial_ = 0;
  uint32_t master_walk_slot_ = 0;
  std::unordered_map<std::string, ReadGrant> read_grants_;
  std::function<Clock::time_point()> now_;
  uint64_t read_epoch_ = 1;
  Clock::time_point epoch_expires_;
  std::mutex releases_mutex_;
  std::condition_variable releases_changed_;
  std::unordered_map<std::string, PendingRelease> pending_releases_;
  bool stop_releases_ = false;
  std::thread release_thread_;

  std::mutex waits_mutex_;
  std::condition_variable waits_stopped_;
  bool stop_waits_ = false;

  mutable std::mutex mutex_;
  std::condition_variable idle_;
  std::unordered_map<std::string, std::unique_ptr<Pool>> pools_;
  // See Own: by pool, part, handle and offset.
  std::map<std::tuple<std::string, uint32_t, std::string, uint64_t>, std::weak_ptr<void>> owners_;
  // Rejected mappings whose unmap failed and which belong to no live pool.
  std::vector<Part> retained_parts_;
  std::unordered_map<std::string, Group> groups_;
  // "pool id#part" of each part being allocated or mapped outside the lock
  std::unordered_set<std::string> attaching_;
  uint64_t next_serial_ = 1;

  // Stall diagnostics. Their own lock: a report must come out when the pool
  // manager's is the thing that is stuck.
  mutable std::mutex flights_mutex_;
  std::unordered_map<uint64_t, FlightRecord> flights_;
  uint64_t next_flight_ = 1;
  std::chrono::milliseconds slow_call_{1000};
  std::chrono::milliseconds stuck_call_{10000};
  StallDiagnostics diagnostics_;
  std::condition_variable watchdog_wake_;
  bool watchdog_stop_ = false;
  std::thread watchdog_;
  std::atomic<int> calls_[kCallKinds] = {};
};

}  // namespace mori::umbp::l1
