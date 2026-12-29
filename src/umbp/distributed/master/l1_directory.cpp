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
#include "umbp/distributed/master/l1_directory.h"

#include <algorithm>
#include <cstring>
#include <iterator>
#include <thread>

#include "mori/utils/mori_log.hpp"
#include "umbp/standalone/l1_backing_store.h"

namespace mori::umbp {

namespace {

// Key spaces the directory names: a group, a cut of its slots and a store
// generation each, so a handful, plus one per `Clear` since the master started.
constexpr size_t kMaxSpaces = 1 << 16;
// Keys one reply carries at most: a server that held much for others takes
// what was left to them back over several calls, not in one message.
constexpr size_t kReplyKeys = 16384;
// Keys kept per node for `Duplicates`: past it the oldest is forgotten, and
// leaves the store in the store's own order.
constexpr size_t kMaxDuplicates = 1 << 18;
// Keys `Duplicates` looks at in one go, between two looks at the clock.
constexpr size_t kDuplicateBatch = 256;
// Entries a scan for duplicates goes through under a shard's lock at a time.
constexpr size_t kScanSlice = 1024;

int64_t Nanos(L1Directory::Clock::time_point at) {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(at.time_since_epoch()).count();
}

}  // namespace

void L1Directory::Holders::push_back(Holder holder) {
  if (!more_ && size_ < kInline) {
    inline_[size_++] = holder;
    return;
  }
  if (!more_) more_ = std::make_unique<std::vector<Holder>>(inline_, inline_ + size_);
  more_->push_back(holder);
  ++size_;
}

void L1Directory::Holders::erase(size_t i) {
  if (more_) {
    more_->erase(more_->begin() + static_cast<std::ptrdiff_t>(i));
  } else {
    for (size_t j = i; j + 1 < size_; ++j) inline_[j] = inline_[j + 1];
  }
  --size_;
}

size_t L1Directory::Holders::find(uint16_t node) {
  for (size_t i = 0; i < size_; ++i) {
    if ((*this)[i].node == node) return i;
  }
  return size_;
}

L1Directory::L1Directory(Options options) : options_(std::move(options)) {}

L1Directory::~L1Directory() = default;

std::string L1Directory::EntryKey(uint32_t space, const std::string& key) {
  std::string out;
  out.reserve(sizeof(space) + key.size());
  out.append(reinterpret_cast<const char*>(&space), sizeof(space));
  out.append(key);
  return out;
}

L1Directory::Shard& L1Directory::ShardOf(const std::string& entry_key) {
  return shards_[std::hash<std::string>{}(entry_key) % kShards];
}

bool L1Directory::SpaceId(const std::string& space, bool create, uint32_t* id) {
  {
    std::shared_lock<std::shared_mutex> lock(spaces_mutex_);
    const auto found = space_ids_.find(space);
    if (found != space_ids_.end()) {
      *id = found->second;
      return true;
    }
  }
  if (!create) return false;
  std::unique_lock<std::shared_mutex> lock(spaces_mutex_);
  const auto found = space_ids_.find(space);
  if (found != space_ids_.end()) {
    *id = found->second;
    return true;
  }
  if (space_names_.size() >= kMaxSpaces) {
    if (!spaces_full_said_.exchange(true)) {
      MORI_UMBP_ERROR(
          "[L1Directory] {} key spaces have been named since this master started (a Clear of a "
          "group makes one): no room for {}; keys of further spaces are not kept, so nothing of "
          "them is left to a peer and no store drop of them is passed on, until the master "
          "restarts",
          kMaxSpaces, space);
    }
    return false;
  }
  *id = static_cast<uint32_t>(space_names_.size());
  space_names_.push_back(space);
  space_ids_.emplace(space, *id);
  return true;
}

void L1Directory::ForgetAddressesLocked(uint16_t node) {
  for (auto address = address_index_.begin(); address != address_index_.end();) {
    address = address->second == node ? address_index_.erase(address) : std::next(address);
  }
}

L1Directory::Session* L1Directory::SessionOf(const std::string& node_id, bool create) {
  std::lock_guard<std::mutex> lock(table_mutex_);
  const auto found = node_index_.find(node_id);
  if (found != node_index_.end()) return sessions_[found->second].get();
  if (!create) return nullptr;
  const uint32_t count = session_count_.load(std::memory_order_relaxed);
  if (count < kMaxNodes) {
    sessions_[count] = std::make_unique<Session>(node_id, static_cast<uint16_t>(count));
    node_index_.emplace(node_id, static_cast<uint16_t>(count));
    session_count_.store(count + 1, std::memory_order_release);
    return sessions_[count].get();
  }
  // Every slot has had a server. One whose server is gone -- its session
  // ended, so it stands in no entry -- is given to the new one. A call of
  // the old server that already has the slot in hand finds another name on
  // it (`Sync`) and looks again.
  for (uint32_t i = 0; i < count; ++i) {
    Session* session = sessions_[i].get();
    if (session->alive.load(std::memory_order_relaxed)) continue;
    std::unique_lock<std::mutex> call(session->call_mutex, std::try_to_lock);
    if (!call.owns_lock() || session->alive.load(std::memory_order_relaxed) ||
        !session->held.empty()) {
      continue;
    }
    node_index_.erase(session->node_id);
    ForgetAddressesLocked(static_cast<uint16_t>(i));
    session->node_id = node_id;
    session->session = 0;
    session->seq = 0;
    ForgetStore(session);
    node_index_.emplace(node_id, static_cast<uint16_t>(i));
    return session;
  }
  return nullptr;
}

bool L1Directory::Alive(uint16_t node) const {
  return node < session_count_.load(std::memory_order_acquire) &&
         sessions_[node]->alive.load(std::memory_order_relaxed);
}

bool L1Directory::Counts(const Holder& holder) const {
  return !holder.left && !holder.unheard && !holder.wrote && Alive(holder.node) &&
         sessions_[holder.node]->settled.load(std::memory_order_relaxed) &&
         sessions_[holder.node]->takes_keys.load(std::memory_order_relaxed);
}

bool L1Directory::Keeps(const Holder& holder) const {
  // (A key is left to another server only when its holder asks: it is cold.)
  if (holder.cold || !Alive(holder.node)) return false;
  const Session* session = sessions_[holder.node].get();
  return session->settled.load(std::memory_order_relaxed) &&
         session->takes_keys.load(std::memory_order_relaxed);
}

uint32_t L1Directory::Notify(uint16_t node, RunKind kind, uint32_t space, const std::string& key) {
  Session* session = sessions_[node].get();
  std::lock_guard<std::mutex> lock(session->mutex);
  const uint32_t id = ++session->notices;
  (kind == RunKind::kTakenBack ? session->taken_back : session->store_dropped)
      .push_back(Notice{space, key, id, kind == RunKind::kStoreDropping});
  return id;
}

void L1Directory::KeepWriterLocked(Holders* holders, uint32_t space, const std::string& key) {
  // Responsible: not left the key, alive, a server that writes, and one that
  // has had the answer to its account of what it held (until then it may
  // still believe the block stored). One that has not heard yet that it took
  // the key back is responsible all the same: it will, and writes then.
  const auto responsible = [this](const Holder& holder) {
    if (holder.left || !Alive(holder.node)) return false;
    const Session* session = sessions_[holder.node].get();
    return session->takes_keys.load(std::memory_order_relaxed) &&
           session->settled.load(std::memory_order_relaxed);
  };
  // Every server the key was left to needs such a holder among the servers
  // it reads from, for as long as it is left the key and not only when it
  // asked: left to a server it cannot read, the block would be out of its
  // reach until that server wrote it. One that has none takes the key back
  // and is told. It may then be the one the next relies on, so the servers
  // that take keys come first.
  for (const bool takers : {true, false}) {
    for (size_t i = 0; i < holders->size(); ++i) {
      Holder& holder = (*holders)[i];
      if (!holder.left || !Alive(holder.node)) continue;
      Session* session = sessions_[holder.node].get();
      if (session->takes_keys.load(std::memory_order_relaxed) != takers) continue;
      bool kept = false;
      {
        std::lock_guard<std::mutex> lock(session->mutex);
        for (size_t j = 0; j < holders->size() && !kept; ++j) {
          kept = j != i && responsible((*holders)[j]) &&
                 std::find(session->peers.begin(), session->peers.end(), (*holders)[j].node) !=
                     session->peers.end();
        }
      }
      if (kept) continue;
      holder.left = false;
      holder.wrote = true;  // it writes the key now: no later asker is spared its own offer
      Told(&holder, Notify(holder.node, RunKind::kTakenBack, space, key));
      taken_back_.fetch_add(1, std::memory_order_relaxed);
    }
  }
}

void L1Directory::Hold(Session* session, uint32_t space, const std::string& key, bool stored) {
  const std::string entry_key = EntryKey(space, key);
  Shard& shard = ShardOf(entry_key);
  std::lock_guard<std::mutex> lock(shard.mutex);
  const auto entry = shard.entries.try_emplace(entry_key).first;
  Holders& holders = entry->second;
  holders.dropped = false;
  holders.named[0] = holders.named[1] = false;
  const size_t own = holders.find(session->index);
  if (own != holders.size()) {
    // Used again, after its writer had come to it: what was said of the copy
    // then no longer stands. It is the server's to write, some time later,
    // and can be relied on by the others until then. (A new session says some
    // keys twice before it asks about any: nothing changes.)
    holders[own].left = false;
    holders[own].wrote = false;
    holders[own].cold = false;
    return;
  }
  if (stored || !holders.empty() || !session->complete.load(std::memory_order_relaxed)) {
    holders.shared = true;
  }
  Holder holder;
  holder.node = session->index;
  holders.push_back(holder);
  session->held.insert(&entry->first);
}

void L1Directory::Drop(Session* session, uint32_t space, const std::string& key) {
  const std::string entry_key = EntryKey(space, key);
  Shard& shard = ShardOf(entry_key);
  std::lock_guard<std::mutex> lock(shard.mutex);
  const auto entry = shard.entries.find(entry_key);
  if (entry == shard.entries.end()) return;
  Holders& holders = entry->second;
  const size_t own = holders.find(session->index);
  if (own == holders.size()) return;
  holders.erase(own);
  session->held.erase(&entry->first);
  if (holders.empty()) {
    shard.entries.erase(entry);
    return;
  }
  KeepWriterLocked(&holders, space, key);
}

bool L1Directory::Ask(Session* session, uint32_t space, const std::string& key,
                      uint32_t* unshared) {
  asked_.fetch_add(1, std::memory_order_relaxed);
  const std::string entry_key = EntryKey(space, key);
  Shard& shard = ShardOf(entry_key);
  std::lock_guard<std::mutex> lock(shard.mutex);
  const auto entry = shard.entries.find(entry_key);
  if (entry == shard.entries.end()) return false;
  Holders& holders = entry->second;
  const size_t own = holders.find(session->index);
  if (own == holders.size()) return false;
  holders[own].cold = true;  // its writer has come to it: this copy goes soon
  // Left to the asker only while a server it can read the block from stays
  // responsible, has heard what it was told about the key and holds a copy
  // it has not written yet (`Counts`). Decided under
  // the entry's lock: of two servers asking about each other's copy, the
  // second finds the first already left. A server with a notice of its own to
  // hear is not left the key by asking.
  if (!holders[own].unheard) {
    for (size_t i = 0; i < holders.size(); ++i) {
      if (i == own || !Counts(holders[i])) continue;
      if (std::find(session->peers.begin(), session->peers.end(), holders[i].node) ==
          session->peers.end()) {
        continue;
      }
      // Asked again by one it is still left to: the same answer.
      if (!holders[own].left) granted_.fetch_add(1, std::memory_order_relaxed);
      holders[own].left = true;
      // The asker was responsible until now: a server the key was left to on
      // its account, and that reads from none of the others, takes it back.
      KeepWriterLocked(&holders, space, key);
      return true;
    }
  }
  // Nobody else has ever had it, and nobody has asked for it: the server does
  // without it. Marked as left all the same: a server that takes the block
  // from this one while the copy is still there is not left the key.
  if (!holders.shared && session->skips_unshared.load(std::memory_order_relaxed)) {
    if (!holders[own].left) {
      granted_.fetch_add(1, std::memory_order_relaxed);
      unshared_.fetch_add(1, std::memory_order_relaxed);
      ++*unshared;
    }
    holders[own].left = true;
    return true;
  }
  // The asker's to write. So also for one that had been left the key and
  // asks again (a store copy went on its node, and it took the key back): it
  // is responsible again. It writes the key at the next pass of its writer,
  // so the next server to ask is not left the key on its account: that
  // server's offer finds the block in the store, or puts it back.
  holders[own].left = false;
  holders[own].wrote = true;
  return false;
}

void L1Directory::Confirm(Session* session, const std::vector<Notice>& notices) {
  for (const Notice& notice : notices) {
    const std::string entry_key = EntryKey(notice.space, notice.key);
    Shard& shard = ShardOf(entry_key);
    std::lock_guard<std::mutex> lock(shard.mutex);
    const auto entry = shard.entries.find(entry_key);
    if (entry == shard.entries.end()) continue;
    const size_t own = entry->second.find(session->index);
    if (own == entry->second.size()) continue;
    // The last notice this holder was sent, not an earlier one, and not one
    // about a copy of the key the server has dropped since.
    Holder& holder = entry->second[own];
    if (holder.unheard && holder.notice == notice.id) holder.unheard = false;
  }
}

void L1Directory::DropNode(Session* session) {
  std::unordered_set<const std::string*> held;
  held.swap(session->held);
  for (const std::string* const entry_key : held) {
    // Read before its lock is had: nobody else takes the entry away while
    // this node stands in it.
    Shard& shard = ShardOf(*entry_key);
    std::lock_guard<std::mutex> lock(shard.mutex);
    const auto entry = shard.entries.find(*entry_key);
    Holders& holders = entry->second;
    holders.erase(holders.find(session->index));
    if (holders.empty()) {
      shard.entries.erase(entry);
      continue;
    }
    uint32_t space = 0;
    std::memcpy(&space, entry->first.data(), sizeof(space));
    KeepWriterLocked(&holders, space, entry->first.substr(sizeof(space)));
  }
}

void L1Directory::EndSession(Session* session) {
  if (session->alive.exchange(false, std::memory_order_relaxed)) {
    active_sessions_.fetch_sub(1, std::memory_order_relaxed);
  }
  session->complete.store(false, std::memory_order_relaxed);
  session->settled.store(false, std::memory_order_relaxed);
  session->unnamed.store(false, std::memory_order_relaxed);
  DropNode(session);
  session->to_confirm.clear();
  std::lock_guard<std::mutex> lock(session->mutex);
  session->taken_back.clear();
  session->store_dropped.clear();
  session->spaces.clear();
  // Nobody waits for it to hear what went with the session.
  session->confirming = session->notices;
  session->heard.store(session->notices, std::memory_order_relaxed);
  // What its store has outlives the session, but not the node (`NodeLeft`); a
  // server that gets the slot has a store of its own (`SessionOf`).
}

void L1Directory::ForgetStore(Session* session) {
  std::lock_guard<std::mutex> lock(session->mutex);
  for (Notes& notes : session->notes) notes = Notes{};
}

void L1Directory::NodeLeft(const std::string& node_id) {
  Session* session = SessionOf(node_id, /*create=*/false);
  if (session == nullptr) return;
  std::lock_guard<std::mutex> call(session->call_mutex);
  if (session->node_id != node_id) return;  // the slot is another server's by now
  EndSession(session);
  ForgetStore(session);
}

void L1Directory::ExpireStale() {
  std::unique_lock<std::mutex> lock(expire_mutex_, std::try_to_lock);
  if (!lock.owns_lock()) return;
  const auto now = options_.now();
  if (now - last_expiry_ < options_.session_ttl / 4) return;
  last_expiry_ = now;
  const int64_t cutoff = Nanos(now - options_.session_ttl);
  const uint32_t count = session_count_.load(std::memory_order_acquire);
  for (uint32_t i = 0; i < count; ++i) {
    Session* session = sessions_[i].get();
    const auto stale = [&] {
      return session->alive.load(std::memory_order_relaxed) &&
             session->last_call_ns.load(std::memory_order_relaxed) <= cutoff;
    };
    if (!stale()) continue;
    // A call of it in flight right now says it is alive.
    std::unique_lock<std::mutex> call(session->call_mutex, std::try_to_lock);
    if (!call.owns_lock() || !stale()) continue;
    const size_t held = session->held.size();
    EndSession(session);
    MORI_UMBP_WARN(
        "[L1Directory] {} has not called for {} ms: its {} keys are dropped, and what was left "
        "to others on its account is theirs to write again",
        session->node_id, options_.session_ttl.count(), held);
  }
}

void L1Directory::TakeNotices(Session* session, SyncReply* reply) {
  std::vector<Notice> taken_back;
  std::vector<Notice> store_dropped;
  {
    std::lock_guard<std::mutex> lock(session->mutex);
    const auto take = [](std::deque<Notice>* from, std::vector<Notice>* to, size_t most) {
      const size_t count = std::min(from->size(), most);
      to->assign(std::make_move_iterator(from->begin()),
                 std::make_move_iterator(from->begin() + static_cast<std::ptrdiff_t>(count)));
      from->erase(from->begin(), from->begin() + static_cast<std::ptrdiff_t>(count));
    };
    take(&session->taken_back, &taken_back, kReplyKeys);
    take(&session->store_dropped, &store_dropped, kReplyKeys - taken_back.size());
    reply->more = !session->taken_back.empty() || !session->store_dropped.empty();
    if (!store_dropped.empty()) session->confirming = store_dropped.back().id;
  }
  // Heard once the server calls again: until then it does not count for
  // anybody else that asks about these keys.
  session->to_confirm = taken_back;
  session->to_confirm.insert(session->to_confirm.end(), store_dropped.begin(), store_dropped.end());
  std::shared_lock<std::shared_mutex> lock(spaces_mutex_);
  const auto append = [&](RunKind kind, std::vector<Notice>* notices) {
    // Notices of different keys are independent: gathered by space.
    std::stable_sort(notices->begin(), notices->end(),
                     [](const Notice& a, const Notice& b) { return a.space < b.space; });
    for (Notice& notice : *notices) {
      if (reply->runs.empty() || reply->runs.back().kind != kind ||
          reply->runs.back().space != space_names_[notice.space]) {
        reply->runs.push_back(Run{kind, space_names_[notice.space], {}});
      }
      reply->runs.back().keys.push_back(std::move(notice.key));
    }
  };
  append(RunKind::kTakenBack, &taken_back);
  // What a store is about to drop first: the report of the same drop follows.
  const auto done = std::stable_partition(store_dropped.begin(), store_dropped.end(),
                                          [](const Notice& notice) { return notice.ahead; });
  std::vector<Notice> dropped(std::make_move_iterator(done),
                              std::make_move_iterator(store_dropped.end()));
  store_dropped.erase(done, store_dropped.end());
  append(RunKind::kStoreDropping, &store_dropped);
  append(RunKind::kStoreDropped, &dropped);
}

L1Directory::SyncReply L1Directory::Sync(const SyncRequest& request) {
  SyncReply reply;
  if (request.node_id.empty() || request.session == 0 || request.seq == 0) {
    reply.restart = true;
    return reply;
  }
  ExpireStale();
  Session* session = nullptr;
  std::unique_lock<std::mutex> call;
  // The slot may have been given to another server between finding it and
  // having it: then this server looks for its own again.
  for (int tries = 0; tries < 4; ++tries) {
    session = SessionOf(request.node_id, /*create=*/true);
    if (session == nullptr) break;
    call = std::unique_lock<std::mutex>(session->call_mutex);
    if (session->node_id == request.node_id) break;
    call.unlock();
    session = nullptr;
  }
  if (session == nullptr) {
    MORI_UMBP_ERROR(
        "[L1Directory] no room for another server ({} that are alive or were a moment ago): {} "
        "is not served",
        kMaxNodes, request.node_id);
    reply.restart = true;
    return reply;
  }
  const bool known =
      session->alive.load(std::memory_order_relaxed) && session->session == request.session;
  // A call the server stopped waiting for, overtaken here by its own repeat
  // and by what followed: nobody reads the answer, and the session stands.
  if (known && request.seq < session->seq) return reply;
  if (request.seq == 1 && !known) {
    // A new session: from nothing. What the node stood for goes first, so
    // that whatever was left to others on its account is taken back.
    const size_t held = session->held.size();
    EndSession(session);
    {
      std::lock_guard<std::mutex> lock(session->mutex);
      session->l1_address = request.l1_address;
      session->peer_addresses = request.peers;
    }
    {
      // An address it announced before is not its any more: a server that
      // still lists that one is left nothing on this one's account.
      std::lock_guard<std::mutex> lock(table_mutex_);
      ForgetAddressesLocked(session->index);
      if (!request.l1_address.empty()) address_index_[request.l1_address] = session->index;
    }
    session->session = request.session;
    session->seq = 0;
    session->warned_peers = false;
    session->last_reply = SyncReply{};
    session->takes_keys.store(request.takes_keys, std::memory_order_relaxed);
    session->skips_unshared.store(request.skips_unshared, std::memory_order_relaxed);
    session->alive.store(true, std::memory_order_relaxed);
    active_sessions_.fetch_add(1, std::memory_order_relaxed);
    MORI_UMBP_INFO(
        "[L1Directory] session of {} started (l1 address {}, {} peers, takes keys: {}; {} keys "
        "of an earlier session dropped)",
        request.node_id, request.l1_address.empty() ? "none" : request.l1_address,
        request.peers.size(), request.takes_keys ? "yes" : "no", held);
  } else if (!known) {
    reply.restart = true;
    return reply;
  }
  session->last_call_ns.store(Nanos(options_.now()), std::memory_order_relaxed);
  if (request.seq == session->seq) return session->last_reply;  // said again: the same answer
  if (request.seq != session->seq + 1 ||
      request.takes_keys != session->takes_keys.load(std::memory_order_relaxed)) {
    // A call was missed, or the server changed what it does within a
    // session: what the directory has for it cannot be trusted any more.
    MORI_UMBP_WARN("[L1Directory] session of {} ended at seq {} (got {}): it starts a new one",
                   request.node_id, session->seq, request.seq);
    EndSession(session);
    reply.restart = true;
    return reply;
  }
  session->seq = request.seq;
  // It has the last reply. If that answered the call that completed what it
  // held, it has forgotten what it believed stored before the session.
  if (session->complete.load(std::memory_order_relaxed)) {
    session->settled.store(true, std::memory_order_relaxed);
  }
  // And what that reply told it about keys, it knows of.
  Confirm(session, session->to_confirm);
  session->to_confirm.clear();
  {
    std::lock_guard<std::mutex> lock(session->mutex);
    session->heard.store(session->confirming, std::memory_order_relaxed);
  }
  // The servers it reads from, by node: one that registered since its last
  // call is found now.
  std::string unknown_peers;
  {
    std::vector<uint16_t> peers;
    std::lock_guard<std::mutex> lock(table_mutex_);
    std::lock_guard<std::mutex> own(session->mutex);
    for (const std::string& address : session->peer_addresses) {
      const auto peer = address_index_.find(address);
      if (peer != address_index_.end()) {
        peers.push_back(peer->second);
      } else {
        unknown_peers += (unknown_peers.empty() ? "" : ", ") + address;
      }
    }
    // Read by other threads under the session's lock (`Locate`, a take-back).
    session->peers.swap(peers);
  }
  // Said once per session, when it first asks: a peer is found by the L1
  // address it announces, letter for letter as its readers list it.
  if (!unknown_peers.empty() && !session->warned_peers &&
      std::any_of(request.runs.begin(), request.runs.end(),
                  [](const Run& run) { return run.kind == RunKind::kAsk; })) {
    session->warned_peers = true;
    MORI_UMBP_WARN(
        "[L1Directory] {} reads from {}, which no server with a session announces as its L1 "
        "address (UMBP_L1_PEER_ADDRESS, or the address it serves on): no key is left to such a "
        "peer",
        request.node_id, unknown_peers);
  }
  for (const Run& run : request.runs) {
    uint32_t space = 0;
    const bool named = SpaceId(run.space, /*create=*/run.kind == RunKind::kHold, &space);
    if (named && run.kind == RunKind::kHold && !run.keys.empty()) {
      std::lock_guard<std::mutex> lock(session->mutex);
      if (std::find(session->spaces.begin(), session->spaces.end(), space) ==
          session->spaces.end()) {
        session->spaces.push_back(space);
      }
    }
    for (const std::string& key : run.keys) {
      switch (run.kind) {
        case RunKind::kHold:
          if (!named) break;
          if (options_.stored_on) {
            const auto stored = options_.stored_on(standalone::L1StoreKey(run.space, key));
            Hold(session, space, key, !stored.empty());
            for (const StoredAt& at : stored) NoteDuplicate(at, space, key);
          } else {
            Hold(session, space, key, /*stored=*/false);
          }
          break;
        case RunKind::kDrop:
          if (named) Drop(session, space, key);
          break;
        case RunKind::kAsk:
          reply.granted.push_back(named && Ask(session, space, key, &reply.unshared));
          break;
        default:
          break;
      }
    }
  }
  // Everything it held is in: answered for from here on (`Locate`), unless
  // it holds what it cannot name, which has to be seen first.
  session->unnamed.store(request.unnamed, std::memory_order_relaxed);
  if (request.complete) session->complete.store(true, std::memory_order_release);
  TakeNotices(session, &reply);
  session->last_reply = reply;
  return reply;
}

L1Directory::Located L1Directory::Locate(const std::string& node_id, const std::string& space,
                                         const std::vector<std::string>& keys) {
  Located out;
  out.holders.assign(keys.size(), 0);
  uint32_t space_id = 0;
  if (!SpaceId(space, /*create=*/false, &space_id)) return out;
  Session* asker = SessionOf(node_id, /*create=*/false);
  // Not a server with a session: it probes whom it reads from, as before.
  if (asker == nullptr) return out;
  // The servers this answer is good for, of those the asker reads from. A
  // server that has not finished saying what it held, or holds what it
  // cannot name, may hold a key the directory does not know of; so may one
  // with keys of this group under another generation, which a probe of it
  // would still find. None of these is listed, so the asker probes them
  // itself.
  std::vector<uint16_t> peers;
  {
    std::lock_guard<std::mutex> lock(asker->mutex);
    peers = asker->peers;
  }
  // (`PoolManager::SpaceName`: "<group>/<generation>".)
  const auto group_of = [](const std::string& name) { return name.substr(0, name.rfind('/')); };
  std::vector<uint16_t> nodes;
  {
    std::shared_lock<std::shared_mutex> spaces(spaces_mutex_);
    const std::string group = group_of(space_names_[space_id]);
    for (const uint16_t peer : peers) {
      if (nodes.size() == 32) break;
      if (peer == asker->index || std::find(nodes.begin(), nodes.end(), peer) != nodes.end()) {
        continue;
      }
      Session* session = sessions_[peer].get();
      if (!session->alive.load(std::memory_order_relaxed) ||
          !session->complete.load(std::memory_order_acquire) ||
          session->unnamed.load(std::memory_order_relaxed)) {
        continue;
      }
      std::lock_guard<std::mutex> lock(session->mutex);
      if (session->l1_address.empty()) continue;
      const bool elsewhere =
          std::any_of(session->spaces.begin(), session->spaces.end(), [&](uint32_t other) {
            return other != space_id && group_of(space_names_[other]) == group;
          });
      if (elsewhere) continue;
      nodes.push_back(peer);
      out.servers.push_back(session->l1_address);
    }
  }
  for (size_t k = 0; k < keys.size(); ++k) {
    const std::string entry_key = EntryKey(space_id, keys[k]);
    Shard& shard = ShardOf(entry_key);
    std::lock_guard<std::mutex> lock(shard.mutex);
    const auto entry = shard.entries.find(entry_key);
    if (entry == shard.entries.end()) continue;
    Holders& holders = entry->second;
    for (size_t i = 0; i < holders.size(); ++i) {
      const size_t bit = std::find(nodes.begin(), nodes.end(), holders[i].node) - nodes.begin();
      if (bit != nodes.size()) out.holders[k] |= uint32_t{1} << bit;
    }
  }
  return out;
}

bool L1Directory::SplitStoreKey(const std::string& store_key, uint32_t* space, std::string* key) {
  // By name: the cost does not grow with the spaces there have been.
  std::string name;
  if (!standalone::SplitL1StoreKey(
          store_key, [this](const std::string& other) { return space_ids_.count(other) != 0; },
          &name, key)) {
    return false;
  }
  *space = space_ids_.at(name);
  return true;
}

void L1Directory::StoreDropped(const std::vector<std::string>& store_keys) {
  if (!Active()) return;
  std::shared_lock<std::shared_mutex> spaces(spaces_mutex_);
  uint32_t space = 0;
  std::string key;
  for (const std::string& store_key : store_keys) {
    if (!SplitStoreKey(store_key, &space, &key)) continue;
    const std::string entry_key = EntryKey(space, key);
    Shard& shard = ShardOf(entry_key);
    std::lock_guard<std::mutex> lock(shard.mutex);
    const auto entry = shard.entries.find(entry_key);
    if (entry == shard.entries.end()) continue;
    Holders& holders = entry->second;
    for (size_t i = 0; i < holders.size(); ++i) {
      if (!Alive(holders[i].node)) continue;
      // Until it has heard, its mark may still say the block is stored: it
      // would not write it, so nobody is left the key on its account. Once it
      // has, the copy is unwritten: it is asked about again before it goes.
      Told(&holders[i], Notify(holders[i].node, RunKind::kStoreDropped, space, key));
      holders[i].wrote = false;
      store_dropped_.fetch_add(1, std::memory_order_relaxed);
    }
    holders.dropped = true;
    holders.shared = true;  // a store has had it
  }
}

void L1Directory::NoteDuplicate(const StoredAt& at, uint32_t space, const std::string& key) {
  Session* session = SessionOf(at.node_id, /*create=*/false);
  if (session == nullptr || !session->alive.load(std::memory_order_relaxed)) return;
  const auto now = options_.now();
  std::lock_guard<std::mutex> lock(session->mutex);
  std::deque<Duplicate>& recent = session->notes[at.ssd].recent;
  recent.push_back(Duplicate{space, key, now, false});
  if (recent.size() > kMaxDuplicates) recent.pop_front();
}

void L1Directory::Stored(const std::string& node_id, const std::vector<std::string>& store_keys,
                         bool ssd) {
  if (!Active() || !options_.stored_on) return;
  const StoredAt at{node_id, ssd};
  uint32_t space = 0;
  std::string key;
  for (const std::string& store_key : store_keys) {
    if (!standalone::IsL1StoreKey(store_key)) continue;
    {
      std::shared_lock<std::shared_mutex> spaces(spaces_mutex_);
      if (!SplitStoreKey(store_key, &space, &key)) continue;
    }
    bool held = false;
    {
      const std::string entry_key = EntryKey(space, key);
      Shard& shard = ShardOf(entry_key);
      std::lock_guard<std::mutex> lock(shard.mutex);
      const auto entry = shard.entries.find(entry_key);
      if (entry == shard.entries.end() || entry->second.dropped) continue;
      Holders& holders = entry->second;
      holders.shared = true;
      for (size_t i = 0; i < holders.size() && !held; ++i) held = Keeps(holders[i]);
    }
    if (held) NoteDuplicate(at, space, key);
  }
}

bool L1Directory::StoredOn(const StoredAt& at, const Duplicate& duplicate) {
  std::string space_name;
  {
    std::shared_lock<std::shared_mutex> spaces(spaces_mutex_);
    space_name = space_names_[duplicate.space];
  }
  const std::vector<StoredAt> places =
      options_.stored_on(standalone::L1StoreKey(space_name, duplicate.key));
  return std::any_of(places.begin(), places.end(), [&](const StoredAt& place) {
    return place.ssd == at.ssd && place.node_id == at.node_id;
  });
}

bool L1Directory::TellDuplicate(const Duplicate& duplicate, bool ssd,
                                std::unordered_map<uint16_t, uint32_t>* waiting) {
  const std::string entry_key = EntryKey(duplicate.space, duplicate.key);
  Shard& shard = ShardOf(entry_key);
  std::lock_guard<std::mutex> lock(shard.mutex);
  const auto entry = shard.entries.find(entry_key);
  if (entry == shard.entries.end() || entry->second.dropped) return false;
  Holders& holders = entry->second;
  if (holders.named[ssd] && !duplicate.again) return false;
  bool kept = false;
  for (size_t i = 0; i < holders.size() && !kept; ++i) kept = Keeps(holders[i]);
  if (!kept) return false;
  holders.named[ssd] = true;
  for (size_t i = 0; i < holders.size(); ++i) {
    const uint16_t node = holders[i].node;
    if (!Alive(node)) continue;
    const uint32_t id = Notify(node, RunKind::kStoreDropping, duplicate.space, duplicate.key);
    Told(&holders[i], id);
    (*waiting)[node] = id;
  }
  return true;
}

L1Directory::Verdict L1Directory::NameDuplicate(const Duplicate& duplicate, bool ssd, bool stored) {
  const std::string entry_key = EntryKey(duplicate.space, duplicate.key);
  Shard& shard = ShardOf(entry_key);
  std::lock_guard<std::mutex> lock(shard.mutex);
  const auto entry = shard.entries.find(entry_key);
  if (entry == shard.entries.end() || entry->second.dropped) return Verdict::kNo;
  Holders& holders = entry->second;
  if (stored && !holders.named[ssd]) return Verdict::kUntold;
  bool kept = false;
  for (size_t i = 0; stored && i < holders.size(); ++i) {
    // One that has not heard may let its copy go in the belief that the block
    // is stored.
    if (Alive(holders[i].node) && holders[i].unheard) return Verdict::kNotYet;
    kept = kept || Keeps(holders[i]);
  }
  // Not one after all (the store let it go by itself, its copies have cooled):
  // should it become one again, the note of that counts.
  if (!kept) holders.named[ssd] = false;
  return kept ? Verdict::kYes : Verdict::kNo;
}

void L1Directory::ScanForDuplicates(Session* session, const StoredAt& at, Clock::time_point until) {
  const auto now = options_.now();
  Notes& notes = session->notes[at.ssd];
  size_t shard = 0;
  size_t bucket = 0;
  {
    std::lock_guard<std::mutex> lock(session->mutex);
    if (notes.scan_shard != kShards) {
      shard = notes.scan_shard;
      bucket = notes.scan_bucket;
    } else if (now < notes.scan_not_before) {
      return;
    }
  }
  // By bucket: every server's calls need the lock, and an iterator would not
  // outlive its being given up. A table that has grown in between has moved
  // its entries: one may be looked at twice, or not before the next round.
  do {
    std::vector<Duplicate> found;
    {
      std::lock_guard<std::mutex> lock(shards_[shard].mutex);
      auto& entries = shards_[shard].entries;
      const size_t buckets = entries.bucket_count();
      for (size_t looked = 0; bucket < buckets && looked < kScanSlice; ++bucket, ++looked) {
        for (auto entry = entries.begin(bucket); entry != entries.end(bucket); ++entry, ++looked) {
          Holders& holders = entry->second;
          if (holders.dropped || holders.named[at.ssd]) continue;
          bool kept = false;
          for (size_t i = 0; i < holders.size() && !kept; ++i) kept = Keeps(holders[i]);
          if (!kept) continue;
          Duplicate duplicate;
          std::memcpy(&duplicate.space, entry->first.data(), sizeof(duplicate.space));
          duplicate.key = entry->first.substr(sizeof(duplicate.space));
          found.push_back(std::move(duplicate));
        }
      }
      if (bucket >= buckets) {
        ++shard;
        bucket = 0;
      }
    }
    for (const Duplicate& duplicate : found) {
      if (StoredOn(at, duplicate)) NoteDuplicate(at, duplicate.space, duplicate.key);
    }
  } while (shard < kShards && Clock::now() < until);
  std::lock_guard<std::mutex> lock(session->mutex);
  notes.scan_shard = shard;
  notes.scan_bucket = bucket;
  if (shard == kShards) notes.scan_not_before = now + options_.duplicate_scan;
}

std::vector<L1Directory::Run> L1Directory::Duplicates(const std::string& node_id, size_t max_keys,
                                                      std::chrono::milliseconds min_age, bool ssd) {
  std::vector<Run> out;
  if (!options_.stored_on || max_keys == 0) return out;
  Session* session = SessionOf(node_id, /*create=*/false);
  if (session == nullptr || !session->alive.load(std::memory_order_relaxed)) return out;
  const StoredAt at{node_id, ssd};
  Notes& notes = session->notes[ssd];
  const auto now = options_.now();
  const auto look_until = Clock::now() + options_.duplicate_look;
  const auto after = min_age.count() > 0 ? min_age : options_.duplicate_after;
  // First what an earlier call has told the holders of, then more: the newest
  // of what has been noted for long enough, as many as are asked for.
  std::vector<Duplicate> told;
  {
    std::lock_guard<std::mutex> lock(session->mutex);
    for (Duplicate& duplicate : notes.told) {
      if (now - duplicate.at < options_.duplicate_told) {
        told.push_back(std::move(duplicate));
        continue;
      }
      duplicate.again = true;  // the store has not asked for long: told once more first
      notes.duplicates.push_back(std::move(duplicate));
    }
    notes.told.clear();
    while (!notes.recent.empty() && now - notes.recent.front().at >= after) {
      notes.duplicates.push_back(std::move(notes.recent.front()));
      notes.recent.pop_front();
      if (notes.duplicates.size() > kMaxDuplicates) notes.duplicates.pop_front();
    }
  }
  std::unordered_map<uint16_t, uint32_t> waiting;
  while (told.size() < max_keys) {
    std::vector<Duplicate> batch;
    {
      std::lock_guard<std::mutex> lock(session->mutex);
      const size_t want = std::min(kDuplicateBatch, max_keys - told.size());
      while (!notes.duplicates.empty() && batch.size() < want) {
        batch.push_back(std::move(notes.duplicates.back()));
        notes.duplicates.pop_back();
      }
    }
    if (batch.empty()) {
      ScanForDuplicates(session, at, look_until);
      break;
    }
    for (Duplicate& duplicate : batch) {
      if (!StoredOn(at, duplicate) || !TellDuplicate(duplicate, ssd, &waiting)) continue;
      duplicate.at = now;
      told.push_back(std::move(duplicate));
    }
    if (Clock::now() >= look_until) break;  // the store waits: the rest is for the next call
  }
  // Every one of them calls within milliseconds while there is something to
  // tell it, and has heard when it calls once more.
  const auto all_heard = [&] {
    return std::all_of(waiting.begin(), waiting.end(), [&](const auto& told_node) {
      return !Alive(told_node.first) || static_cast<int32_t>(sessions_[told_node.first]->heard.load(
                                                                 std::memory_order_relaxed) -
                                                             told_node.second) >= 0;
    });
  };
  for (const auto until = Clock::now() + options_.duplicate_wait;
       !all_heard() && Clock::now() < until;) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  std::vector<Duplicate> again;
  std::vector<Duplicate> later;
  size_t named = 0;
  for (Duplicate& duplicate : told) {
    const Verdict verdict = NameDuplicate(duplicate, ssd, StoredOn(at, duplicate));
    if (verdict == Verdict::kNo) continue;
    if (verdict == Verdict::kUntold) {
      if (!TellDuplicate(duplicate, ssd, &waiting)) continue;
      duplicate.at = now;
      later.push_back(std::move(duplicate));
      continue;
    }
    if (verdict == Verdict::kNotYet) {
      // For the next call: a server hears, or its session ends.
      later.push_back(std::move(duplicate));
      continue;
    }
    std::string space_name;
    {
      std::shared_lock<std::shared_mutex> spaces(spaces_mutex_);
      space_name = space_names_[duplicate.space];
    }
    auto run = std::find_if(out.begin(), out.end(),
                            [&](const Run& other) { return other.space == space_name; });
    if (run == out.end()) {
      out.push_back(Run{RunKind::kStoreDropping, std::move(space_name), {}});
      run = std::prev(out.end());
    }
    run->keys.push_back(duplicate.key);
    ++named;
    again.push_back(std::move(duplicate));
  }
  {
    // A store that keeps one after all (a reader has it) is named it again
    // later; one it drops is no duplicate then.
    std::lock_guard<std::mutex> lock(session->mutex);
    for (Duplicate& duplicate : again) {
      duplicate.at = now;
      duplicate.again = true;
      notes.recent.push_back(std::move(duplicate));
      if (notes.recent.size() > kMaxDuplicates) notes.recent.pop_front();
    }
    std::move(later.begin(), later.end(), std::back_inserter(notes.told));
  }
  duplicates_.fetch_add(named, std::memory_order_relaxed);
  return out;
}

std::vector<std::string> L1Directory::HeldBy(const std::string& space, const std::string& key) {
  std::vector<uint16_t> nodes;
  uint32_t space_id = 0;
  if (SpaceId(space, /*create=*/false, &space_id)) {
    const std::string entry_key = EntryKey(space_id, key);
    Shard& shard = ShardOf(entry_key);
    std::lock_guard<std::mutex> lock(shard.mutex);
    const auto entry = shard.entries.find(entry_key);
    if (entry != shard.entries.end()) {
      for (size_t i = 0; i < entry->second.size(); ++i) nodes.push_back(entry->second[i].node);
    }
  }
  std::vector<std::string> names;
  std::lock_guard<std::mutex> lock(table_mutex_);
  for (const uint16_t node : nodes) names.push_back(sessions_[node]->node_id);
  std::sort(names.begin(), names.end());
  return names;
}

L1Directory::Stats L1Directory::GetStats() const {
  Stats stats;
  stats.sessions = active_sessions_.load(std::memory_order_relaxed);
  for (const Shard& shard : shards_) {
    std::lock_guard<std::mutex> lock(const_cast<Shard&>(shard).mutex);
    stats.entries += shard.entries.size();
  }
  stats.asked = asked_.load(std::memory_order_relaxed);
  stats.granted = granted_.load(std::memory_order_relaxed);
  stats.unshared = unshared_.load(std::memory_order_relaxed);
  stats.taken_back = taken_back_.load(std::memory_order_relaxed);
  stats.store_dropped = store_dropped_.load(std::memory_order_relaxed);
  stats.duplicates = duplicates_.load(std::memory_order_relaxed);
  return stats;
}

}  // namespace mori::umbp
