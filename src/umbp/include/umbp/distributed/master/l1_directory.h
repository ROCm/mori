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
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace mori::umbp {

// The master's directory of the L1 pools (doc/design-l1-master.md): for every
// key some server's pools hold, the servers that hold it, and which of them
// were left it to another.
//
// It decides who writes a block. A server writes the last copy of a key it
// holds unless this directory left the key to another server: an ASK is
// granted when a server the asker reads from holds the key, was not left it
// itself, takes keys (it writes its last copies and its pools can be read),
// has heard everything it was told about the key, and holds a copy it has not
// written yet. A copy counts as written from the moment its server is told
// the key is its own: it writes it at the next pass of its writer, and from
// then on the asker's own offer is what the store answers ("already there").
// It no longer counts as written once the store has dropped the block, or the
// server has used it again: its server then asks again before it writes. For
// as long as anybody holds a key, at least one holder that was not left it
// remains: when the last such holder goes, one the key was left to is made
// responsible again and told so. A server that was told something about a
// key -- that it took it back, that the store dropped the block -- does not
// count for anybody else until it has heard: it may still act on what it
// believed before.
//
// And it says what a store can give up first (`Duplicates`): the blocks of a
// node's store that a pool of some server holds too, and will write again
// when its copy cools. A block is then in the store or in a pool, not in
// both, whichever server's pool and whichever node's store that is.
//
// It also knows what no server can see by itself: whether a block was ever in
// more than one server. What a decode server generated was not, unless a later
// request asked for it. Such a server can ask not to write that
// (`skips_unshared`): where a request does not bring back what the last one
// generated, the blocks would only take the room of others.
//
// Everything a server says arrives through `Sync`, one call of a server at a
// time, in the order things happened there. Thread-safe; nothing is kept
// across a restart.
class L1Directory {
 public:
  using Clock = std::chrono::steady_clock;
  // Servers the directory has room for at one time. A server keeps its place
  // while its session lives; the place of one that is gone is given to the
  // next new one once every place has been taken.
  static constexpr uint32_t kMaxNodes = 4096;

  // A node whose store has a block, and on which medium.
  struct StoredAt {
    std::string node_id;
    bool ssd = false;  // or in memory
  };

  struct Options {
    // A server that has not called for this long is gone: its holdings are
    // dropped and what was left to others on its account is taken back.
    std::chrono::milliseconds session_ttl{5000};
    std::function<Clock::time_point()> now = [] { return Clock::now(); };
    // The nodes whose store has a block, by the name the pools give it there.
    // Called without a lock of the directory held. Null: `Duplicates` names
    // nothing.
    std::function<std::vector<StoredAt>(const std::string& store_key)> stored_on;
    // How long after a block was taken into a pool, or stored, it is first
    // named by `Duplicates`: a store does not evict what was looked up or
    // read a moment ago (the leases of both are over by then).
    std::chrono::milliseconds duplicate_after{5000};
    // How long `Duplicates` waits for the servers that hold what it is about
    // to name to have heard of it, and how long it looks for more to name.
    std::chrono::milliseconds duplicate_wait{100};
    std::chrono::milliseconds duplicate_look{50};
    // How long what the holders were told of a drop to come stands. They wait
    // for that drop before they offer the block to a store again, 10 s at most
    // (`PoolManager`): one that has stopped waiting may count it as stored once
    // more. Past this they are told again before the block is named.
    std::chrono::milliseconds duplicate_told{5000};
    // How long after `Duplicates` has gone through every entry, for want of
    // notes, it does so again.
    std::chrono::milliseconds duplicate_scan{30000};
  };

  // kHold: the server's pools hold the key now. Said again of a key it has
  // asked about: the copy was used since, so it is no longer about to go.
  // kStoreDropping: a store is about to drop the block; kStoreDropped follows
  // when it has.
  enum class RunKind : uint8_t {
    kHold,
    kDrop,
    kAsk,
    kTakenBack,
    kStoreDropped,
    kStoreDropping,
  };
  // Keys of one key space of the pools to which the same thing happened.
  struct Run {
    RunKind kind = RunKind::kHold;
    std::string space;
    std::vector<std::string> keys;
  };

  struct SyncRequest {
    std::string node_id;
    // A session starts with seq 1 and from nothing; every later call carries
    // the next seq, and the same seq again is answered with the same reply.
    uint64_t session = 0;
    uint64_t seq = 0;
    // Where other servers reach this one's L1 service, and the servers it
    // reads from, as it names them (their `l1_address`).
    std::string l1_address;
    std::vector<std::string> peers;
    // Whether a key can be left to this server: it writes its own last copies
    // at their eviction and its pools can be read by other servers.
    bool takes_keys = false;
    // Everything the server held when the session started has been said.
    bool complete = false;
    // It holds blocks of a group it cannot name: `Locate` does not answer for it.
    bool unnamed = false;
    // The last copy of a block that no other server has ever held need not be
    // written: an ASK about one is granted.
    bool skips_unshared = false;
    std::vector<Run> runs;  // kHold, kDrop and kAsk, in order
  };
  struct SyncReply {
    bool restart = false;       // unknown session or a missed call: start a new session
    std::vector<bool> granted;  // one per kAsk key, in request order
    uint32_t unshared = 0;      // of those granted, the ones no other server has ever held
    // kTakenBack, kStoreDropping and kStoreDropped, in this order. A key both
    // asked about in the request and taken back here was granted and then
    // taken back: it is the server's.
    std::vector<Run> runs;
    bool more = false;  // more is waiting for this server than one reply carries
  };

  explicit L1Directory(Options options);
  L1Directory() : L1Directory(Options{}) {}
  ~L1Directory();

  L1Directory(const L1Directory&) = delete;
  L1Directory& operator=(const L1Directory&) = delete;

  SyncReply Sync(const SyncRequest& request);

  // Where a fetch of `node_id` may find `keys`. `servers` are the ones the
  // directory can answer for: alive, done saying what they held, and with no
  // key of this group in another key space; bit i of holders[k] says
  // servers[i] holds keys[k]. A server not listed is not known not to hold a
  // key: the asker probes it as without the directory. A hint: a holder may
  // have gone since, and a key published within a server's last call
  // interval is not known yet; the read itself finds out.
  struct Located {
    std::vector<std::string> servers;  // L1 addresses
    std::vector<uint32_t> holders;
  };
  Located Locate(const std::string& node_id, const std::string& space,
                 const std::vector<std::string>& keys);
  // The nodes whose servers hold `key`, by name: for tests and logs.
  std::vector<std::string> HeldBy(const std::string& space, const std::string& key);

  // Whether a server has a session: nothing below does anything without one.
  bool Active() const { return active_sessions_.load(std::memory_order_relaxed) != 0; }
  // Ends the session of every server that has not called for the session
  // TTL. Looked at on every call of a server, at most every quarter of the
  // TTL; the master's reaper calls it too, for when no server calls any
  // more.
  void ExpireStale();
  // The node left the master, so its server is gone, and comes back as another node: the
  // session ends now, and what its store had is forgotten. One that was given up on by
  // mistake is told to start a new session.
  void NodeLeft(const std::string& node_id);
  // No node stores `store_keys` any more (as the pools name a block to the
  // store; other keys are passed over): every server that holds one of them
  // in L1 is told.
  void StoreDropped(const std::vector<std::string>& store_keys);
  // `node_id`'s store has `store_keys` now, in memory or on its SSD: those a
  // pool holds, and is not about to let go of, are among its `Duplicates`.
  void Stored(const std::string& node_id, const std::vector<std::string>& store_keys,
              bool ssd = false);

  // What the store of `node_id` can give up first: keys it has in memory, or
  // on its SSD (`ssd`), that a server holds in L1 too and will write again
  // itself, the copy still in use there (it has not asked about it since it
  // was taken or last used). At most
  // `max_keys`, the most recently taken first. Every server that holds one is
  // told that the store is about to drop it, and only what all of them have
  // heard is named: from then on each writes its copy before that goes. The
  // call waits for them for `duplicate_wait`; what is not heard by then is
  // named by a later call. A key the store keeps after all is named again
  // later. A key is not named twice for one use: once dropped and written
  // again, by a server that does not ask, it stays.
  // `min_age`: in place of `duplicate_after`, from a store whose leases are
  // shorter or longer than that; 0: that.
  std::vector<Run> Duplicates(const std::string& node_id, size_t max_keys,
                              std::chrono::milliseconds min_age = std::chrono::milliseconds(0),
                              bool ssd = false);

  struct Stats {
    size_t sessions = 0;  // alive
    size_t entries = 0;
    uint64_t asked = 0;
    uint64_t granted = 0;
    uint64_t unshared = 0;  // of those, the ones no other server has ever held
    uint64_t taken_back = 0;
    uint64_t store_dropped = 0;  // notices queued
    uint64_t duplicates = 0;     // keys named by `Duplicates`
  };
  Stats GetStats() const;

 private:
  static constexpr size_t kShards = 64;
  static constexpr uint16_t kNoNode = UINT16_MAX;

  struct Holder {
    uint16_t node = 0;
    bool left = false;  // the key was left to another server: this one need not write it
    // A notice about the key is on its way to this server (it took the key
    // back, the store dropped the block): it may be the one responsible, but
    // nobody else is left the key on its account until it has heard.
    // `notice` is the last one queued for this holder: only the call that
    // confirms that one clears the bit, so neither an earlier notice of two
    // nor one about a copy this server has since dropped does.
    bool unheard = false;
    uint32_t notice = 0;
    // This server was told the key is its own to write (its ask was not
    // granted, or it took the key back): its copy is written, or is at the
    // next pass of its writer. Nobody is left the key on the account of such
    // a copy: a server that asks later offers its own, as it does when a
    // peer answers `PeerHolds` for a copy that is in the store already. Until
    // the store drops the block or the server uses its copy again: then it
    // asks again before it writes.
    bool wrote = false;
    // This server has asked about the key since it took it or last used it:
    // its copy is among the next to go, whoever writes it.
    bool cold = false;
  };
  // The servers that hold one key: nearly always one or two.
  class Holders {
   public:
    size_t size() const { return size_; }
    bool empty() const { return size_ == 0; }
    Holder& operator[](size_t i) { return more_ ? (*more_)[i] : inline_[i]; }
    void push_back(Holder holder);
    void erase(size_t i);
    // The element for `node`, or size().
    size_t find(uint16_t node);

    // The store has dropped the block since a server last took it or used it:
    // a copy that is there again was written by a server that does not ask,
    // and would be at once if it were dropped again (`Duplicates`).
    bool dropped = false;
    // Its holders have been told that a store is about to drop it, from its
    // memory or (`[1]`) from its SSD, and nobody has taken or used it since:
    // whoever does has not been told, and may count it as stored. It is not
    // told of again through a second note of the key there, only when the
    // store turns out to have kept it.
    bool named[2] = {false, false};
    // Two servers have held it at one time: the one had it from the other. Or a
    // store has had it: the one it came from wrote it, and let its copy go
    // before the other had said that it holds it. Or it is not known: held
    // since before its server said what it holds.
    bool shared = false;

   private:
    static constexpr size_t kInline = 2;
    Holder inline_[kInline];
    uint16_t size_ = 0;
    std::unique_ptr<std::vector<Holder>> more_;  // every element, once there are more
  };
  struct Shard {
    std::mutex mutex;
    std::unordered_map<std::string, Holders> entries;  // by space id and key
  };
  struct Notice {
    uint32_t space = 0;
    std::string key;
    uint32_t id = 0;     // counted per session
    bool ahead = false;  // of a store drop: said before it (kStoreDropping)
  };
  // A key that was held and stored at one time: `Duplicates` looks again.
  struct Duplicate {
    uint32_t space = 0;
    std::string key;
    Clock::time_point at;  // when it was noted; once its holders were told, when that was
    bool again = false;    // named before: looked at once more, for a store that kept it
  };
  // What one medium of a node's store may give up first: `recent` in the order
  // it came; what has been there for `duplicate_after`, taken from its end;
  // and what its holders have been told of, to be named once all have heard.
  struct Notes {
    std::deque<Duplicate> recent;
    std::deque<Duplicate> duplicates;
    std::vector<Duplicate> told;
    // Where `ScanForDuplicates` has got to (kShards: nowhere), and when the
    // next round may start.
    size_t scan_shard = kShards;
    size_t scan_bucket = 0;
    Clock::time_point scan_not_before{};
  };
  struct Session {
    Session(std::string id, uint16_t at) : node_id(std::move(id)), index(at) {}
    // Whose slot this is. Changed only when the slot of a server that is
    // gone is given to another, with `table_mutex_` and `call_mutex` held.
    std::string node_id;
    const uint16_t index;
    // One call of a node at a time; guards the fields down to `alive`.
    std::mutex call_mutex;
    uint64_t session = 0;
    uint64_t seq = 0;
    SyncReply last_reply;
    // The entries this node stands in, by their keys: an entry stays where it
    // is for as long as a node stands in it. What ends a session goes through
    // these, not through everything every server holds.
    std::unordered_set<const std::string*> held;
    // The nodes it reads from, as far as they are known. Set by its own call
    // and read by it freely; by others (`Locate`, a take-back) under `mutex`.
    std::vector<uint16_t> peers;
    std::vector<Notice> to_confirm;  // told in the last reply: heard with the next call
    bool warned_peers = false;       // said once that a peer it lists is unknown
    std::atomic<bool> alive{false};
    std::atomic<bool> takes_keys{false};
    std::atomic<bool> complete{false};
    // It has called since it said `complete`, so it has the reply to that
    // call: a server forgets the `stored` marks from before the session when
    // it gets it. Until then it would not write a block it wrongly believes
    // stored, and nobody is left a key on its account.
    std::atomic<bool> settled{false};
    std::atomic<bool> unnamed{false};
    std::atomic<bool> skips_unshared{false};
    std::atomic<int64_t> last_call_ns{0};
    // What other nodes' calls leave for this one, and what they read of it.
    std::mutex mutex;
    std::string l1_address;
    std::vector<std::string> peer_addresses;
    std::vector<uint32_t> spaces;  // the key spaces it holds keys of
    std::deque<Notice> taken_back;
    std::deque<Notice> store_dropped;
    uint32_t notices = 0;  // queued so far in this slot: the next one's number
    // The last notice of a store drop in the last reply, and the last one the
    // server is known to have heard: it has called since.
    uint32_t confirming = 0;
    std::atomic<uint32_t> heard{0};
    Notes notes[2];  // of this node's memory, and of its SSD
  };

  static std::string EntryKey(uint32_t space, const std::string& key);
  Shard& ShardOf(const std::string& entry_key);
  // The id of `space`; with `create`, a new one for a space not seen before.
  bool SpaceId(const std::string& space, bool create, uint32_t* id);
  Session* SessionOf(const std::string& node_id, bool create);
  // `node` is found under no address any more. With `table_mutex_` held.
  void ForgetAddressesLocked(uint16_t node);
  // Whether a key can be left to another server on `holder`'s account.
  bool Counts(const Holder& holder) const;
  bool Alive(uint16_t node) const;
  // Queues a notice of `kind` for `node`'s server and returns its number.
  uint32_t Notify(uint16_t node, RunKind kind, uint32_t space, const std::string& key);
  // Notice `id` about the key is on its way to `holder`'s server.
  static void Told(Holder* holder, uint32_t id) {
    holder->unheard = true;
    holder->notice = id;
  }
  // After a holder of the key went, or was left it: every server the key is
  // left to that no longer reads from a responsible holder is made
  // responsible again and told.
  void KeepWriterLocked(Holders* holders, uint32_t space, const std::string& key);
  void Hold(Session* session, uint32_t space, const std::string& key, bool stored);
  void Drop(Session* session, uint32_t space, const std::string& key);
  // `unshared`: counts what is granted because no other server has ever held it.
  bool Ask(Session* session, uint32_t space, const std::string& key, uint32_t* unshared);
  // The server has heard `notices`.
  void Confirm(Session* session, const std::vector<Notice>& notices);
  // Take `session`'s node out of every entry. With its call lock held.
  void DropNode(Session* session);
  void EndSession(Session* session);
  // What the node's store has, as noted for `Duplicates`. With its call lock held.
  static void ForgetStore(Session* session);
  void TakeNotices(Session* session, SyncReply* reply);
  bool SplitStoreKey(const std::string& store_key, uint32_t* space, std::string* key);
  // Whether a store copy of `holder`'s key is one too many: the server writes
  // the block itself, and not soon.
  bool Keeps(const Holder& holder) const;
  // The key is held here and stored there: that store may drop it.
  void NoteDuplicate(const StoredAt& at, uint32_t space, const std::string& key);
  // Notes what no event did: blocks held and stored since before the node's
  // server or its holders had a session. A slice of a shard at a time, until
  // `until`; a round starts when `Duplicates` runs out of notes, at most every
  // `duplicate_scan`.
  void ScanForDuplicates(Session* session, const StoredAt& at, Clock::time_point until);
  // Whether that store has the block.
  bool StoredOn(const StoredAt& at, const Duplicate& duplicate);
  // Whether `duplicate` is one still; then its holders are told of the drop to
  // come, from the store's memory or its SSD, and `waiting` has the number of
  // the notice for each.
  bool TellDuplicate(const Duplicate& duplicate, bool ssd,
                     std::unordered_map<uint16_t, uint32_t>* waiting);
  // Whether it is one still (`stored`: the node's store has it) and every
  // server that holds it has been told (kUntold: one has it anew) and has
  // heard.
  enum class Verdict : uint8_t { kNo, kUntold, kNotYet, kYes };
  Verdict NameDuplicate(const Duplicate& duplicate, bool ssd, bool stored);

  const Options options_;
  std::mutex table_mutex_;  // node ids, L1 addresses and the making of sessions
  std::unordered_map<std::string, uint16_t> node_index_;
  std::unordered_map<std::string, uint16_t> address_index_;
  // Never moved or freed before the directory is: read without a lock below
  // `session_count_`.
  std::unique_ptr<Session> sessions_[kMaxNodes];
  std::atomic<uint32_t> session_count_{0};
  std::atomic<bool> spaces_full_said_{false};
  std::atomic<uint32_t> active_sessions_{0};
  mutable std::shared_mutex spaces_mutex_;
  std::vector<std::string> space_names_;
  std::unordered_map<std::string, uint32_t> space_ids_;
  Shard shards_[kShards];
  std::mutex expire_mutex_;
  Clock::time_point last_expiry_{};
  std::atomic<uint64_t> asked_{0};
  std::atomic<uint64_t> granted_{0};
  std::atomic<uint64_t> unshared_{0};
  std::atomic<uint64_t> taken_back_{0};
  std::atomic<uint64_t> store_dropped_{0};
  std::atomic<uint64_t> duplicates_{0};
};

}  // namespace mori::umbp
