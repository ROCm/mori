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

// The master's L1 directory on its own (doc/design-l1-master.md): who is left
// a key, who gets it back, what a session is, and what the store's drops
// reach.
#include <gtest/gtest.h>

#include <atomic>
#include <map>
#include <mutex>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "umbp/distributed/master/l1_directory.h"
#include "umbp/standalone/l1_backing_store.h"

namespace mori::umbp {
namespace {

using Kind = L1Directory::RunKind;
using Keys = std::vector<std::string>;
const char kSpace[] = "g/named-v1-0123456789abcdef/0";

// One server's side of the stream. By default it reads from every other
// server of the test, takes keys, has said everything it held (nothing), and
// has had the answer to that, as a server has long before its pools hold
// anything: `settled = false` for one that has not called yet.
struct Server {
  Server(L1Directory* directory, std::string node, bool takes_keys = true, bool settled = true)
      : directory(directory), node(std::move(node)), takes_keys(takes_keys) {
    for (const char* other : {"a", "b", "c", "lazy", "n0", "n1", "n2", "n3"}) {
      peers.push_back(std::string(other) + ":1");
    }
    if (settled) {
      Call();
      Call();
    }
  }

  L1Directory::SyncReply Call(std::vector<L1Directory::Run> runs = {}) {
    L1Directory::SyncRequest request;
    request.node_id = node;
    request.session = session;
    request.seq = ++seq;
    request.l1_address = address;
    request.peers = peers;
    request.takes_keys = takes_keys;
    request.complete = complete;
    request.unnamed = unnamed;
    request.skips_unshared = skips_unshared;
    request.runs = std::move(runs);
    last = request;
    return directory->Sync(request);
  }
  L1Directory::SyncReply Hold(const Keys& keys, const std::string& space = kSpace) {
    return Call({{Kind::kHold, space, keys}});
  }
  L1Directory::SyncReply Drop(const Keys& keys, const std::string& space = kSpace) {
    return Call({{Kind::kDrop, space, keys}});
  }
  std::vector<bool> Ask(const Keys& keys, const std::string& space = kSpace) {
    return Call({{Kind::kAsk, space, keys}}).granted;
  }
  void NewSession() {
    ++session;
    seq = 0;
  }

  L1Directory* directory;
  std::string node;
  std::string address = node + ":1";
  bool takes_keys;
  bool complete = true;
  bool unnamed = false;
  bool skips_unshared = false;
  std::vector<std::string> peers;
  uint64_t session = 7;
  uint64_t seq = 0;
  L1Directory::SyncRequest last;
};

// The keys of the runs of `kind` in a reply, in order.
Keys Of(const L1Directory::SyncReply& reply, Kind kind) {
  Keys keys;
  for (const auto& run : reply.runs) {
    if (run.kind == kind) keys.insert(keys.end(), run.keys.begin(), run.keys.end());
  }
  return keys;
}

class L1DirectoryTest : public ::testing::Test {
 protected:
  L1DirectoryTest() : directory(Options()) {}
  L1Directory::Options Options() {
    L1Directory::Options options;
    options.session_ttl = std::chrono::milliseconds(5000);
    options.now = [this] { return L1Directory::Clock::time_point(std::chrono::milliseconds(ms)); };
    options.stored_on = [this](const std::string& store_key) {
      const auto at = stored.find(store_key);
      return at == stored.end() ? std::vector<L1Directory::StoredAt>{} : at->second;
    };
    options.duplicate_after = std::chrono::milliseconds(1000);
    // One thread here: the servers call between two calls of a store.
    options.duplicate_wait = std::chrono::milliseconds(0);
    return options;
  }
  // The index: `keys` are in the store of `node`, and the directory hears it
  // with the node's heartbeat.
  void Store(const std::string& node, const Keys& keys, bool ssd = false) {
    Keys store_keys;
    for (const std::string& key : keys) {
      store_keys.push_back(standalone::L1StoreKey(kSpace, key));
      stored[store_keys.back()].push_back({node, ssd});
    }
    directory.Stored(node, store_keys, ssd);
  }
  // The store lost `keys`, on every node.
  void Lose(const Keys& keys) {
    Keys store_keys;
    for (const std::string& key : keys) {
      store_keys.push_back(standalone::L1StoreKey(kSpace, key));
      stored.erase(store_keys.back());
    }
    directory.StoreDropped(store_keys);
  }
  // What the directory names to the store of `node` in one call.
  Keys Named(const std::string& node, size_t max_keys = 100, bool ssd = false) {
    Keys keys;
    for (const auto& run :
         directory.Duplicates(node, max_keys, std::chrono::milliseconds(0), ssd)) {
      EXPECT_EQ(run.space, kSpace);
      keys.insert(keys.end(), run.keys.begin(), run.keys.end());
    }
    return keys;
  }
  // And in the next one, `holders` having been told in between and having
  // called once more since.
  Keys NamedOnceHeard(const std::string& node, const std::vector<Server*>& holders,
                      size_t max_keys = 100, bool ssd = false) {
    EXPECT_EQ(Named(node, max_keys, ssd), Keys{});
    for (Server* holder : holders) {
      holder->Call();
      holder->Call();
    }
    return Named(node, max_keys, ssd);
  }
  int64_t ms = 1000000;
  std::map<std::string, std::vector<L1Directory::StoredAt>> stored;
  L1Directory directory;
};

TEST_F(L1DirectoryTest, AKeyIsLeftOnlyToAServerThatHoldsItWhileAnotherStaysResponsible) {
  Server a(&directory, "a"), b(&directory, "b");
  a.Hold({"k", "only-a"});
  b.Hold({"k"});
  // "k": b holds it and writes. "only-a": nobody else. "unknown": a does not
  // hold it as far as the directory was told.
  EXPECT_EQ(a.Ask({"k", "only-a", "unknown"}), (std::vector<bool>{true, false, false}));
  // Asked again, the same answer; nothing was taken back meanwhile.
  EXPECT_EQ(a.Ask({"k"}), (std::vector<bool>{true}));
  // b is the one responsible now: it is not left the key in turn.
  EXPECT_EQ(b.Ask({"k"}), (std::vector<bool>{false}));
  const auto stats = directory.GetStats();
  EXPECT_EQ(stats.sessions, 2u);
  EXPECT_EQ(stats.entries, 2u);
  EXPECT_EQ(stats.granted, 1u);
  EXPECT_EQ(stats.taken_back, 0u);
}

TEST_F(L1DirectoryTest, AKeyIsLeftOnlyOnTheAccountOfACopyThatHasNotBeenWritten) {
  Server a(&directory, "a"), b(&directory, "b"), c(&directory, "c");
  a.Hold({"k"});
  // Nobody else holds it: a's own, and a writes it at the next pass of its
  // writer.
  EXPECT_EQ(a.Ask({"k"}), (std::vector<bool>{false}));
  // b comes to hold the key. a's copy is written by now, or about to be: b is
  // not left the key, and its own offer is what the store answers. As a peer
  // answers `PeerHolds`: only for a key it will still write itself.
  b.Hold({"k"});
  EXPECT_EQ(b.Ask({"k"}), (std::vector<bool>{false}));
  EXPECT_EQ(directory.GetStats().granted, 0u);
  // a's copy goes and a holds the key anew: a copy like any other that has
  // not been written.
  a.Drop({"k"});
  a.Hold({"k"});
  c.Hold({"k"});
  EXPECT_EQ(c.Ask({"k"}), (std::vector<bool>{true}));
  EXPECT_EQ(directory.GetStats().taken_back, 0u);
}

TEST_F(L1DirectoryTest, ACopyThatWasWrittenCountsAgainOnceTheStoreHasDroppedTheBlock) {
  Server a(&directory, "a"), b(&directory, "b");
  a.Hold({"k", "m"});
  b.Hold({"k", "m"});
  ASSERT_EQ(a.Ask({"k", "m"}), (std::vector<bool>{true, true}));
  // b's writer comes to "k": b's own, since a was left it.
  ASSERT_EQ(b.Ask({"k"}), (std::vector<bool>{false}));
  // The store loses both blocks. Both servers hear, and a, which took the
  // keys back on its node, asks again.
  directory.StoreDropped(
      {standalone::L1StoreKey(kSpace, "k"), standalone::L1StoreKey(kSpace, "m")});
  a.Call();
  a.Call();
  b.Call();
  b.Call();
  // b wrote "k" before the drop: that copy is unwritten again, and b knows
  // it. It will write it, as it will "m", which it never wrote: a need not
  // write either.
  EXPECT_EQ(a.Ask({"k", "m"}), (std::vector<bool>{true, true}));
  // b's writer comes to "k" once more: b's own.
  EXPECT_EQ(b.Ask({"k"}), (std::vector<bool>{false}));
  // Its copy goes: a, which was left the key, has it back.
  b.Drop({"k"});
  EXPECT_EQ(Of(a.Call(), Kind::kTakenBack), Keys{"k"});
}

TEST_F(L1DirectoryTest, AServerNotLeftAKeyItHadBeenLeftIsResponsibleAgain) {
  Server a(&directory, "a"), b(&directory, "b");
  a.Hold({"k"});
  b.Hold({"k"});
  ASSERT_EQ(a.Ask({"k"}), (std::vector<bool>{true}));
  // The store loses the block. a hears and asks again before b has heard: the
  // key is a's to write now.
  directory.StoreDropped({standalone::L1StoreKey(kSpace, "k")});
  a.Call();
  a.Call();
  EXPECT_EQ(a.Ask({"k"}), (std::vector<bool>{false}));
  // When b's copy goes there is nothing to take back, and a is told nothing.
  b.Drop({"k"});
  EXPECT_TRUE(a.Call().runs.empty());
  EXPECT_EQ(directory.GetStats().taken_back, 0u);
}

TEST_F(L1DirectoryTest, ACopyUsedAgainIsReliedOnAgain) {
  Server a(&directory, "a"), b(&directory, "b");
  a.Hold({"k", "m"});
  b.Hold({"m"});
  // a's writer comes to both: "k" is a's to write, "m" is left to b.
  ASSERT_EQ(a.Ask({"k", "m"}), (std::vector<bool>{false, true}));
  // An engine of a takes both copies for a request: they are not about to go
  // any more, and what was said of them before does not stand.
  a.Hold({"k", "m"});
  b.Hold({"k"});
  EXPECT_EQ(b.Ask({"k", "m"}), (std::vector<bool>{true, true}));
  // b is left "m" now, so a is not when its writer comes to it again.
  EXPECT_EQ(a.Ask({"m"}), (std::vector<bool>{false}));
  EXPECT_EQ(directory.GetStats().taken_back, 0u);
}

TEST_F(L1DirectoryTest, AStoreIsNamedWhatAPoolOfAnyServerHoldsToo) {
  Server a(&directory, "a"), b(&directory, "b");
  Store("a", {"k1", "k2", "k3", "cold"});
  Store("b", {"on-b"});
  // b loads three blocks of a's store, one of its own, and one that is not
  // stored.
  b.Hold({"k1", "k2", "on-b", "fresh"});
  ms += 10;
  b.Hold({"k3"});
  // Not yet: what was read a moment ago the store does not evict.
  ms += 990;
  // a's store asks for one. b is told that it is about to go, and it is named
  // once b has heard, which is when b calls again.
  EXPECT_EQ(Named("a", 1), Keys{});
  EXPECT_EQ(Of(b.Call(), Kind::kStoreDropping), Keys{"k2"});
  EXPECT_EQ(Named("a", 1), Keys{});
  b.Call();
  EXPECT_EQ(Named("a", 1), Keys{"k2"});
  ms += 10;
  // The most recently taken first, only what is in a's own store, and never
  // "cold", which no pool holds.
  EXPECT_EQ(NamedOnceHeard("a", {&b}), (Keys{"k3", "k1"}));
  EXPECT_EQ(NamedOnceHeard("b", {&b}), Keys{"on-b"});
  EXPECT_EQ(Named("nobody"), Keys{});
  EXPECT_TRUE(a.Call().runs.empty());
  EXPECT_EQ(directory.GetStats().duplicates, 4u);
  // And they are gone. b hears that too.
  Lose({"k1", "k2", "k3", "on-b"});
  EXPECT_EQ(Of(b.Call(), Kind::kStoreDropped), (Keys{"k1", "k2", "k3", "on-b"}));
  ms += 2000;
  EXPECT_EQ(NamedOnceHeard("a", {&b}), Keys{});
  EXPECT_EQ(NamedOnceHeard("b", {&b}), Keys{});
}

TEST_F(L1DirectoryTest, EachMediumOfAStoreIsNamedWhatItHasItself) {
  Server b(&directory, "b");
  Server a(&directory, "a");
  Store("a", {"m1", "m2", "moved"});
  Store("a", {"s1", "s2"}, /*ssd=*/true);
  b.Hold({"m1", "s1", "m2", "s2", "moved"});
  ms += 1000;
  // The one that asks first does not use up what the other could be named.
  EXPECT_EQ(NamedOnceHeard("a", {&b}, 2), (Keys{"moved", "m2"}));
  EXPECT_EQ(NamedOnceHeard("a", {&b}, 100, /*ssd=*/true), (Keys{"s2", "s1"}));
  EXPECT_EQ(NamedOnceHeard("a", {&b}), Keys{"m1"});
  // The memory kept one after all and moves it down: from then on it is the
  // SSD that can give it up, though nobody has used it since it was named.
  Lose({"m1", "m2", "s1", "s2"});
  stored[standalone::L1StoreKey(kSpace, "moved")].clear();
  Store("a", {"moved"}, /*ssd=*/true);
  ms += 1000;
  b.Call();
  EXPECT_EQ(NamedOnceHeard("a", {&b}, 100, /*ssd=*/true), Keys{"moved"});
  EXPECT_EQ(NamedOnceHeard("a", {&b}), Keys{});
}

TEST_F(L1DirectoryTest, ABlockHeldSinceBeforeTheNodeHadASessionIsFoundOnItsSsdToo) {
  // (No note of it: the directory goes through what it has.)
  Server b(&directory, "b");
  Store("a", {"s"}, /*ssd=*/true);
  Store("a", {"m"});
  b.Hold({"s", "m"});
  Server a(&directory, "a");
  ms += 1000;
  EXPECT_EQ(Named("a", 100, /*ssd=*/true), Keys{});  // looked for, and noted
  ms += 1000;
  EXPECT_EQ(NamedOnceHeard("a", {&b}, 100, /*ssd=*/true), Keys{"s"});
}

TEST_F(L1DirectoryTest, WhatNoOtherServerHasEverHeldNeedNotBeWritten) {
  Server p(&directory, "a");
  Server d(&directory, "b", /*takes_keys=*/true, /*settled=*/false);
  d.skips_unshared = true;
  d.Call();
  d.Call();
  // d has the prompt from p, whose copy has gone since; the answer it
  // generated.
  p.Hold({"prompt"});
  d.Hold({"prompt", "answer"});
  p.Drop({"prompt"});
  auto reply = d.Call({{Kind::kAsk, kSpace, {"prompt", "answer"}}});
  EXPECT_EQ(reply.granted, (std::vector<bool>{false, true}));
  EXPECT_EQ(reply.unshared, 1u);
  // Asked again: the same answer, counted once.
  reply = d.Call({{Kind::kAsk, kSpace, {"answer"}}});
  EXPECT_EQ(reply.granted, std::vector<bool>{true});
  EXPECT_EQ(reply.unshared, 0u);
  EXPECT_EQ(directory.GetStats().unshared, 1u);
  EXPECT_EQ(directory.GetStats().granted, 1u);
  // A server that has not said so writes what it alone has.
  p.Hold({"own"});
  reply = p.Call({{Kind::kAsk, kSpace, {"own"}}});
  EXPECT_EQ(reply.granted, std::vector<bool>{false});
  EXPECT_EQ(reply.unshared, 0u);
}

// The server it came from had written it and let it go before d said that it has it.
TEST_F(L1DirectoryTest, WhatAStoreHasWasNotGeneratedHere) {
  Server p(&directory, "a");
  Server d(&directory, "b", /*takes_keys=*/true, /*settled=*/false);
  d.skips_unshared = true;
  d.Call();
  d.Call();
  p.Hold({"early", "late"});
  Store("a", {"early"});
  p.Drop({"early", "late"});
  d.Hold({"early", "late", "answer"});
  Store("a", {"late"});  // the word of the write comes last
  EXPECT_EQ(d.Ask({"early", "late", "answer"}), (std::vector<bool>{false, false, true}));
  // Nor what a store has dropped, if that is all that is heard of it.
  p.Hold({"gone"});
  p.Drop({"gone"});
  d.Hold({"gone"});
  directory.StoreDropped({standalone::L1StoreKey(kSpace, "gone")});
  d.Call();
  EXPECT_EQ(d.Ask({"gone"}), std::vector<bool>{false});
}

TEST_F(L1DirectoryTest, AGeneratedBlockThatALaterRequestTookIsWritten) {
  Server p(&directory, "a");
  Server d(&directory, "b", /*takes_keys=*/true, /*settled=*/false);
  d.skips_unshared = true;
  d.Call();
  d.Call();
  d.Hold({"answer", "other"});
  EXPECT_EQ(d.Ask({"answer", "other"}), (std::vector<bool>{true, true}));
  // The next request brings it back: p reads it from d. d is not going to
  // write it, so p is not left it on d's account.
  p.Hold({"answer"});
  EXPECT_EQ(p.Ask({"answer"}), std::vector<bool>{false});
  // p's copy goes: d's is the last one, of a block that was used twice.
  p.Drop({"answer"});
  EXPECT_EQ(Of(d.Call(), Kind::kTakenBack), Keys{"answer"});
  EXPECT_EQ(d.Ask({"answer", "other"}), (std::vector<bool>{false, true}));
}

TEST_F(L1DirectoryTest, WhereABlockCameFromBeforeTheSessionIsNotKnownSoItIsWritten) {
  Server d(&directory, "b", /*takes_keys=*/true, /*settled=*/false);
  d.skips_unshared = true;
  d.complete = false;
  d.Hold({"before"});
  d.complete = true;
  d.Hold({"with the last"});
  d.Hold({"after"});
  EXPECT_EQ(d.Ask({"before", "with the last", "after"}), (std::vector<bool>{false, false, true}));
}

TEST_F(L1DirectoryTest, HowOldABlockMustBeToBeNamedIsTheStoresToSay) {
  Server b(&directory, "b");
  Server a(&directory, "a");
  Store("a", {"k1", "k2"});
  b.Hold({"k1"});
  ms += 200;
  b.Hold({"k2"});
  ms += 100;
  // A store that keeps what was looked up in it for a quarter of a second.
  const auto named = [&](int age) {
    Keys keys;
    for (const auto& run : directory.Duplicates("a", 100, std::chrono::milliseconds(age))) {
      keys.insert(keys.end(), run.keys.begin(), run.keys.end());
    }
    return keys;
  };
  EXPECT_EQ(named(250), Keys{});
  EXPECT_EQ(Of(b.Call(), Kind::kStoreDropping), Keys{"k1"});
  b.Call();
  EXPECT_EQ(named(250), Keys{"k1"});
  // One that does not say: a second, as this directory was set up.
  ms += 600;
  EXPECT_EQ(Named("a"), Keys{});
  EXPECT_TRUE(b.Call().runs.empty());
  ms += 400;
  EXPECT_EQ(Named("a"), Keys{});
  EXPECT_EQ(Of(b.Call(), Kind::kStoreDropping), (Keys{"k1", "k2"}));
}

TEST_F(L1DirectoryTest, WhatIsAboutToGoIsSaidBeforeWhatHasGone) {
  Server a(&directory, "a"), b(&directory, "b");
  Store("a", {"k", "j"});
  b.Hold({"k", "j"});
  ms += 1000;
  EXPECT_EQ(Named("a", 1), Keys{});  // "j" is about to go
  Lose({"k", "j"});                  // the store has been quicker
  const auto reply = b.Call();
  ASSERT_EQ(reply.runs.size(), 2u);
  EXPECT_EQ(reply.runs[0].kind, Kind::kStoreDropping);
  EXPECT_EQ(reply.runs[0].keys, Keys{"j"});
  EXPECT_EQ(reply.runs[1].kind, Kind::kStoreDropped);
  EXPECT_EQ(reply.runs[1].keys, (Keys{"k", "j"}));
  b.Call();
  EXPECT_EQ(Named("a"), Keys{});
}

TEST_F(L1DirectoryTest, AStoreIsNotNamedABlockNobodyWillWriteAgain) {
  Server a(&directory, "a"), b(&directory, "b"), c(&directory, "c");
  Server lazy(&directory, "lazy", /*takes_keys=*/false);
  Server late(&directory, "n0", /*takes_keys=*/true, /*settled=*/false);
  late.complete = false;
  Store("a", {"asked", "left", "lazy", "gone", "moved", "used", "late"});
  b.Hold({"asked", "left", "gone", "moved", "used"});
  c.Hold({"left"});
  lazy.Hold({"lazy"});
  // Still saying what its pools hold: it believes what it believed before.
  late.Hold({"late"});
  ms += 1000;
  // b's writer has come to it: the copy goes soon, and is written for that.
  ASSERT_EQ(b.Ask({"asked", "used"}), (std::vector<bool>{false, false}));
  // Left to c, whose copy is next to go as well.
  ASSERT_EQ(b.Ask({"left"}), (std::vector<bool>{true}));
  ASSERT_EQ(c.Ask({"left"}), (std::vector<bool>{false}));
  b.Drop({"gone"});
  stored[standalone::L1StoreKey(kSpace, "moved")] = {{"b"}};
  EXPECT_EQ(Named("a"), Keys{});
  // Nobody is told that one of them goes.
  for (Server* server : {&b, &c, &lazy, &late}) EXPECT_TRUE(server->Call().runs.empty());
  EXPECT_EQ(NamedOnceHeard("a", {&b, &c, &lazy, &late}), Keys{});
  EXPECT_EQ(directory.GetStats().duplicates, 0u);
  // Done, and answered: its copy counts from then on.
  late.complete = true;
  late.Call();
  late.Call();
  late.Hold({"late"});
  // Taken for a request again: in the store and in use.
  b.Hold({"used"});
  ms += 1000;
  EXPECT_EQ(NamedOnceHeard("a", {&b, &late}), (Keys{"used", "late"}));
}

TEST_F(L1DirectoryTest, ACopyThatIsAskedAboutBeforeItsServerHasHeardIsNotNamed) {
  Server a(&directory, "a"), b(&directory, "b"), c(&directory, "c");
  Store("a", {"k", "j"});
  b.Hold({"k", "j"});
  c.Hold({"j"});
  ms += 1000;
  EXPECT_EQ(Named("a"), Keys{});
  // b's copy of both cools meanwhile. "k": nobody else has it, it goes soon.
  // "j": c still uses its own.
  b.Ask({"k", "j"});
  b.Call();
  c.Call();
  c.Call();
  EXPECT_EQ(Named("a"), Keys{"j"});
}

TEST_F(L1DirectoryTest, ABlockWrittenWhileAnotherServerUsesItIsNamed) {
  Server a(&directory, "a"), b(&directory, "b");
  a.Hold({"k", "j"});
  b.Hold({"j"});
  // Somebody writes both without asking: a's copies are in use.
  Store("b", {"k", "j", "unheld"});
  ms += 1000;
  EXPECT_EQ(Named("b"), Keys{});
  EXPECT_EQ(Of(a.Call(), Kind::kStoreDropping), (Keys{"j", "k"}));
  EXPECT_EQ(Of(b.Call(), Kind::kStoreDropping), Keys{"j"});
  a.Call();
  // b holds "j" too and has not called again.
  EXPECT_EQ(Named("b"), Keys{"k"});
  b.Call();
  EXPECT_EQ(Named("b"), Keys{"j"});
}

TEST_F(L1DirectoryTest, ABlockTheStoreKeptIsNamedAgainAndOneWrittenAgainIsNot) {
  Server a(&directory, "a"), b(&directory, "b");
  Store("a", {"kept", "again"});
  b.Hold({"kept", "again"});
  ms += 1000;
  EXPECT_EQ(NamedOnceHeard("a", {&b}), (Keys{"again", "kept"}));
  // The store drops one of the two; a reader has the other.
  Lose({"again"});
  // A server that does not ask puts the first back while b's copy is in use:
  // dropped once more it would only be written once more.
  Store("a", {"again"});
  EXPECT_EQ(NamedOnceHeard("a", {&b}), Keys{});
  ms += 1000;
  EXPECT_EQ(Named("a"), Keys{});
  EXPECT_EQ(Of(b.Call(), Kind::kStoreDropping), Keys{"kept"});
  b.Call();
  EXPECT_EQ(Named("a"), Keys{"kept"});
  // Used again: one more time.
  Lose({"kept"});
  b.Hold({"again"});
  ms += 1000;
  EXPECT_EQ(NamedOnceHeard("a", {&b}), Keys{"again"});
}

TEST_F(L1DirectoryTest, ABlockTakenSinceItsHoldersWereToldIsToldOfAgainBeforeItIsNamed) {
  // Whoever takes it has not been told of the drop to come, and may count the
  // block as stored: another server, or one of the holders in a new session,
  // which may not have heard the end of the last.
  Server a(&directory, "a"), b(&directory, "b"), c(&directory, "c");
  Store("a", {"k", "j"});
  b.Hold({"k", "j"});
  ms += 1000;
  EXPECT_EQ(Named("a"), Keys{});
  b.Call();
  b.Call();
  c.Hold({"k"});
  EXPECT_EQ(Named("a"), Keys{"j"});
  EXPECT_EQ(Of(c.Call(), Kind::kStoreDropping), Keys{"k"});
  EXPECT_EQ(Of(b.Call(), Kind::kStoreDropping), Keys{"k"});
  c.Call();
  b.Call();
  EXPECT_EQ(Named("a"), Keys{"k"});

  Store("a", {"m"});
  b.Hold({"m"});
  ms += 1000;
  EXPECT_EQ(Named("a"), Keys{});
  // The notice goes with the session it was meant for.
  b.NewSession();
  b.Hold({"m"});
  b.Call();
  EXPECT_EQ(Named("a"), Keys{});
  EXPECT_EQ(Of(b.Call(), Kind::kStoreDropping), Keys{"m"});
  b.Call();
  EXPECT_EQ(Named("a"), Keys{"m"});
}

TEST_F(L1DirectoryTest, WhatWasToldOfLongAgoIsToldOfAgainBeforeItIsNamed) {
  // A server waits for a drop it was told of for so long and no longer, and
  // may count the block as stored again after that.
  Server a(&directory, "a"), b(&directory, "b");
  Store("a", {"k"});
  b.Hold({"k"});
  ms += 1000;
  EXPECT_EQ(Named("a"), Keys{});
  EXPECT_EQ(Of(b.Call(), Kind::kStoreDropping), Keys{"k"});
  b.Call();
  // The store finds room without it for a while.
  for (int i = 0; i < 6; ++i) {
    ms += 1000;
    a.Call();
    b.Call();
  }
  EXPECT_EQ(Named("a"), Keys{});
  EXPECT_EQ(Of(b.Call(), Kind::kStoreDropping), Keys{"k"});
  b.Call();
  EXPECT_EQ(Named("a"), Keys{"k"});
}

TEST_F(L1DirectoryTest, ABlockToldOfButNotNamedIsNamedOnceItIsADuplicateAgain) {
  Server a(&directory, "a"), b(&directory, "b");
  Store("a", {"k"});
  b.Hold({"k"});
  ms += 1000;
  EXPECT_EQ(Named("a"), Keys{});  // b is told of the drop to come
  // Before b has heard, a's store lets its copy go by itself; another node
  // has one.
  stored[standalone::L1StoreKey(kSpace, "k")] = {{"b"}};
  b.Call();
  b.Call();
  EXPECT_EQ(Named("a"), Keys{});
  // a's store gets the block again, while b uses the copy it has had all along.
  Store("a", {"k"});
  ms += 1000;
  EXPECT_EQ(NamedOnceHeard("a", {&b}), Keys{"k"});
}

TEST_F(L1DirectoryTest, AServerThatIsGoneIsNotWaitedFor) {
  Server a(&directory, "a"), b(&directory, "b"), c(&directory, "c");
  Store("a", {"k", "j"});
  b.Hold({"k", "j"});
  c.Hold({"k"});
  ms += 1000;
  EXPECT_EQ(Named("a"), Keys{});
  // c hears; b never does: its session ends, and with it what it held.
  c.Call();
  c.Call();
  b.NewSession();
  b.Call();
  EXPECT_EQ(Named("a"), Keys{"k"});
}

TEST_F(L1DirectoryTest, ANamedBlockIsReliedOnOnceItsHoldersHaveHeard) {
  Server a(&directory, "a"), b(&directory, "b");
  Store("a", {"k"});
  a.Hold({"k"});
  b.Hold({"k"});
  ms += 1000;
  EXPECT_EQ(Named("a"), Keys{});
  a.Call();  // a hears; b has not called
  // b could let its copy go in the belief that the block is stored: a is not
  // left the key on its account.
  EXPECT_EQ(a.Ask({"k"}), (std::vector<bool>{false}));
  b.Call();
  b.Call();
  a.Hold({"k"});
  EXPECT_EQ(a.Ask({"k"}), (std::vector<bool>{true}));
}

TEST_F(L1DirectoryTest, WhatWasHeldBeforeTheNodeHadASessionIsFoundAllTheSame) {
  Server b(&directory, "b");
  Store("a", {"k", "j"});
  b.Hold({"k", "j"});
  b.Ask({"j"});  // next to go
  // The server of the node whose store has both starts only now, as after a
  // restart of the master: no note could be taken for it.
  Server a(&directory, "a");
  EXPECT_EQ(NamedOnceHeard("a", {&b}), Keys{});  // looked through every entry
  ms += 1000;
  EXPECT_EQ(NamedOnceHeard("a", {&b}), Keys{"k"});
  Lose({"k"});
  // Not at every call: a note that nobody took is found with the next round.
  stored[standalone::L1StoreKey(kSpace, "m")] = {{"b"}};
  b.Hold({"m"});
  stored[standalone::L1StoreKey(kSpace, "m")] = {{"a"}};
  EXPECT_EQ(NamedOnceHeard("a", {&b}), Keys{});
  ms += 1000;
  EXPECT_EQ(NamedOnceHeard("a", {&b}), Keys{});
  for (int i = 0; i < 30; ++i) {
    ms += 1000;
    a.Call();
    b.Call();
  }
  EXPECT_EQ(NamedOnceHeard("a", {&b}), Keys{});
  ms += 1000;
  EXPECT_EQ(NamedOnceHeard("a", {&b}), Keys{"m"});
}

TEST_F(L1DirectoryTest, ALongSearchForDuplicatesIsMadeASliceAtATime) {
  // Every server's calls need the locks it takes, and the store waits.
  size_t lookups = 0;
  auto options = Options();
  options.duplicate_look = std::chrono::milliseconds(0);
  options.stored_on = [&, index = options.stored_on](const std::string& store_key) {
    ++lookups;
    return index(store_key);
  };
  L1Directory large(options);
  Server b(&large, "b");
  const size_t count = 150000;  // over 2,000 in each part of the directory
  Keys keys;
  for (size_t i = 0; i < count; ++i) {
    keys.push_back("k" + std::to_string(i));
    stored[standalone::L1StoreKey(kSpace, keys.back())] = {{"a"}};
  }
  b.Hold(keys);
  Server a(&large, "a");
  std::set<std::string> named;
  for (int call = 0; call < 2000 && named.size() < count; ++call) {
    lookups = 0;
    Keys gone;
    for (const auto& run : large.Duplicates("a", 1 << 20)) {
      for (const std::string& key : run.keys) {
        EXPECT_TRUE(named.insert(key).second) << key;
        gone.push_back(standalone::L1StoreKey(run.space, key));
        stored.erase(gone.back());
      }
    }
    ASSERT_LT(lookups, 2000u) << "call " << call;
    large.StoreDropped(gone);
    a.Call();
    b.Call();
    ms += 1000;
  }
  // Each call went on from where the one before had stopped.
  EXPECT_EQ(named.size(), count);
}

TEST(L1DirectoryThreadsTest, AStoreThatAsksWaitsForTheHoldersToHear) {
  std::atomic<bool> stored{true};
  L1Directory::Options options;
  options.duplicate_after = std::chrono::milliseconds(0);
  options.duplicate_wait = std::chrono::seconds(20);
  options.session_ttl = std::chrono::hours(1);
  options.stored_on = [&](const std::string&) -> std::vector<L1Directory::StoredAt> {
    if (stored) return {{"a"}};
    return {};
  };
  L1Directory directory(options);
  Server a(&directory, "a"), b(&directory, "b");
  b.Hold({"k"});
  std::atomic<bool> stop{false};
  std::thread caller([&] {
    while (!stop) {
      b.Call();
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
  });
  const auto before = std::chrono::steady_clock::now();
  const auto named = directory.Duplicates("a", 10);
  EXPECT_LT(std::chrono::steady_clock::now() - before, std::chrono::seconds(10));
  stop = true;
  caller.join();
  ASSERT_EQ(named.size(), 1u);
  EXPECT_EQ(named[0].keys, Keys{"k"});
}

TEST_F(L1DirectoryTest, AStoreKeyIsReadWhateverSlashesItHas) {
  // The space of a group named like the end of another's, and a key that
  // looks like the start of one.
  const std::string outer = "g/s/h/0";
  const std::string inner = "g";
  Server a(&directory, "a");
  a.Hold({"k/s/x", "plain"}, outer);
  a.Hold({"h/0/s/k/s/x"}, inner);
  directory.StoreDropped({standalone::L1StoreKey(outer, "k/s/x"),
                          standalone::L1StoreKey("unknown", "plain"), "not/of/the/pools"});
  // (Two keys can have one name in the store; then the longer space's is told.)
  EXPECT_EQ(Of(a.Call(), Kind::kStoreDropped), Keys{"k/s/x"});
  a.Hold({std::string("\x01\x02", 2)}, outer);
  directory.StoreDropped({standalone::L1StoreKey(outer, std::string("\x01\x02", 2))});
  EXPECT_EQ(Of(a.Call(), Kind::kStoreDropped), Keys{std::string("\x01\x02", 2)});
}

TEST_F(L1DirectoryTest, WithoutAnIndexNothingIsNamed) {
  L1Directory::Options options;
  options.duplicate_after = std::chrono::milliseconds(0);
  L1Directory blind(options);
  Server a(&blind, "a");
  a.Hold({"k"});
  blind.Stored("a", {standalone::L1StoreKey(kSpace, "k")});
  EXPECT_TRUE(blind.Duplicates("a", 10).empty());
}

TEST_F(L1DirectoryTest, OfTwoServersAskingAboutEachOtherOneIsLeftTheKey) {
  // Every server holds every key and all ask at once: each key keeps exactly
  // one server that was not left it.
  constexpr int kServers = 4;
  constexpr int kKeys = 500;
  Keys keys;
  for (int k = 0; k < kKeys; ++k) keys.push_back("k" + std::to_string(k));
  std::vector<Server> servers;
  for (int s = 0; s < kServers; ++s) servers.emplace_back(&directory, "n" + std::to_string(s));
  for (Server& server : servers) server.Hold(keys);
  std::vector<std::vector<bool>> granted(kServers);
  std::vector<std::thread> threads;
  for (int s = 0; s < kServers; ++s) {
    threads.emplace_back([&, s] { granted[s] = servers[s].Ask(keys); });
  }
  for (std::thread& thread : threads) thread.join();
  for (int k = 0; k < kKeys; ++k) {
    int left = 0;
    for (int s = 0; s < kServers; ++s) left += granted[s][k] ? 1 : 0;
    EXPECT_EQ(left, kServers - 1) << keys[k];
  }
}

TEST(L1DirectoryThreadsTest, StoresAskWhileServersCallAndNodesReport) {
  // Every call at once, as on a master under load: servers that take, use, ask
  // about and drop keys, nodes that report what their stores gain, and stores
  // that ask what to drop and drop it.
  constexpr int kServers = 3;
  constexpr int kKeys = 200;
  constexpr int kSteps = 4000;
  std::mutex index_mutex;
  std::map<std::string, std::string> index;  // store key -> the node that has it
  L1Directory::Options options;
  options.duplicate_after = std::chrono::milliseconds(0);
  options.session_ttl = std::chrono::hours(1);
  options.stored_on = [&](const std::string& store_key) -> std::vector<L1Directory::StoredAt> {
    std::lock_guard<std::mutex> lock(index_mutex);
    const auto at = index.find(store_key);
    if (at == index.end()) return {};
    return {{at->second}};
  };
  L1Directory directory(options);
  std::vector<Server> servers;
  for (int s = 0; s < kServers; ++s) servers.emplace_back(&directory, "n" + std::to_string(s));
  std::vector<std::set<std::string>> held(kServers);
  std::atomic<int> running{kServers};
  std::atomic<uint64_t> named{0};
  std::vector<std::thread> threads;
  for (int s = 0; s < kServers; ++s) {
    threads.emplace_back([&, s] {
      std::mt19937 random(static_cast<uint32_t>(s) + 1);
      // Until the stores have had their turn as well: on a busy machine they
      // may not run before all of this is over.
      for (int step = 0; step < kSteps || (named.load() == 0 && step < 100 * kSteps); ++step) {
        const std::string key = "k" + std::to_string(random() % kKeys);
        const uint32_t op = random() % 10;
        if (op < 5) {
          servers[s].Hold({key});  // taken, or used again
          held[s].insert(key);
        } else if (op < 8) {
          servers[s].Ask({key});
        } else {
          servers[s].Drop({key});
          held[s].erase(key);
        }
      }
      --running;
    });
  }
  threads.emplace_back([&] {
    std::mt19937 random(99);
    while (running.load() != 0) {
      const std::string node = "n" + std::to_string(random() % kServers);
      const std::string store_key =
          standalone::L1StoreKey(kSpace, "k" + std::to_string(random() % kKeys));
      {
        std::lock_guard<std::mutex> lock(index_mutex);
        index[store_key] = node;
      }
      directory.Stored(node, {store_key});
    }
  });
  for (int s = 0; s < 2; ++s) {
    threads.emplace_back([&, s] {
      const std::string node = "n" + std::to_string(s);
      while (running.load() != 0) {
        for (const auto& run : directory.Duplicates(node, 16)) {
          EXPECT_EQ(run.space, kSpace);
          named += run.keys.size();
          Keys store_keys;
          for (const std::string& key : run.keys) {
            store_keys.push_back(standalone::L1StoreKey(kSpace, key));
            std::lock_guard<std::mutex> lock(index_mutex);
            index.erase(store_keys.back());
          }
          directory.StoreDropped(store_keys);
        }
      }
    });
  }
  for (std::thread& thread : threads) thread.join();
  EXPECT_GT(named.load(), 0u);
  EXPECT_EQ(directory.GetStats().duplicates, named.load());
  // Nothing was mislaid on the way: the directory has what the servers hold.
  std::set<std::string> all;
  for (const auto& keys : held) all.insert(keys.begin(), keys.end());
  EXPECT_EQ(directory.GetStats().entries, all.size());
}

TEST_F(L1DirectoryTest, AKeyIsNotLeftOnTheAccountOfAServerTheAskerDoesNotReadFrom) {
  Server a(&directory, "a", true, /*settled=*/false), b(&directory, "b");
  // a reads from nobody that holds the key: left to b, the block would be out
  // of a's reach until b wrote it.
  a.peers = {"c:1"};
  a.Call();
  a.Hold({"k", "j"});
  b.Hold({"k", "j"});
  EXPECT_EQ(a.Ask({"k"}), (std::vector<bool>{false}));
  // b does read from a: it is left a key a has not been told to write.
  EXPECT_EQ(b.Ask({"k", "j"}), (std::vector<bool>{false, true}));
  // A server that starts later is found by the name its readers list.
  Server c(&directory, "c");
  c.Hold({"q"});
  a.Hold({"q"});
  EXPECT_EQ(a.Ask({"q"}), (std::vector<bool>{true}));
}

TEST_F(L1DirectoryTest, AServerStillSayingWhatItHeldCountsForNobody) {
  Server a(&directory, "a"), b(&directory, "b", true, /*settled=*/false);
  // b has a new session and is saying what its pools hold. What it believed
  // stored before the session it still believes: a drop while it had no
  // session was told to nobody. It would not write such a block.
  b.complete = false;
  b.Hold({"k"});
  a.Hold({"k"});
  EXPECT_EQ(a.Ask({"k"}), (std::vector<bool>{false}));
  // b has said everything; the answer to that call is what makes it forget.
  b.complete = true;
  b.Call();
  EXPECT_EQ(a.Ask({"k"}), (std::vector<bool>{false}));
  // Its next call says it has that answer.
  b.Call();
  EXPECT_EQ(a.Ask({"k"}), (std::vector<bool>{true}));
  // And again after b starts over.
  b.NewSession();
  b.Hold({"k"});
  Server c(&directory, "c");
  c.Hold({"k"});
  EXPECT_EQ(c.Ask({"k"}), (std::vector<bool>{false}));
}

TEST_F(L1DirectoryTest, AServerLeftAKeyTakesItBackWhenNoServerItReadsFromStaysResponsible) {
  // a reads from b alone; b and c read from everybody.
  Server a(&directory, "a", true, /*settled=*/false), b(&directory, "b"), c(&directory, "c");
  a.peers = {"b:1"};
  a.Call();
  a.Call();
  a.Hold({"k", "m"});
  b.Hold({"k", "m"});
  c.Hold({"k", "m"});
  ASSERT_EQ(a.Ask({"k", "m"}), (std::vector<bool>{true, true}));  // on b's account
  // "m": c's copy goes. b, which a reads from, is still responsible.
  c.Drop({"m"});
  EXPECT_TRUE(a.Call().runs.empty());
  // "k": b's copy goes. c still holds the key and writes it, but a cannot
  // read c's pools: left to c, the block would be out of a's reach until c
  // wrote it. a takes the key back.
  b.Drop({"k"});
  EXPECT_EQ(Of(a.Call(), Kind::kTakenBack), Keys{"k"});
  EXPECT_EQ(directory.GetStats().taken_back, 1u);
  // a writes the key now. c reads from a, but is not left the key on the
  // account of a copy that is written at a's next pass: it offers its own.
  a.Call();
  EXPECT_EQ(c.Ask({"k"}), (std::vector<bool>{false}));
}

TEST_F(L1DirectoryTest, AGrantTakesTheKeyBackForAServerThatCannotReadWhoIsLeftResponsible) {
  // a reads from b alone; b and c read from everybody.
  Server a(&directory, "a", true, /*settled=*/false), b(&directory, "b"), c(&directory, "c");
  a.peers = {"b:1"};
  a.Call();
  a.Call();
  a.Hold({"k"});
  b.Hold({"k"});
  c.Hold({"k"});
  ASSERT_EQ(a.Ask({"k"}), (std::vector<bool>{true}));  // on b's account
  // b is left the key in turn, on c's account. That leaves a relying on c,
  // which it cannot read: a takes the key back.
  ASSERT_EQ(b.Ask({"k"}), (std::vector<bool>{true}));
  EXPECT_EQ(Of(a.Call(), Kind::kTakenBack), Keys{"k"});
  EXPECT_TRUE(b.Call().runs.empty());
}

TEST_F(L1DirectoryTest, AServerStillSayingWhatItHeldIsNotTheWriterAnotherReliesOn) {
  Server a(&directory, "a"), c(&directory, "c");
  a.Hold({"k"});
  c.Hold({"k"});
  ASSERT_EQ(a.Ask({"k"}), (std::vector<bool>{true}));  // on c's account
  // b has a new session and holds the key too, with whatever it believed
  // stored before. When c's copy goes, b is no writer to rely on yet.
  Server b(&directory, "b", true, /*settled=*/false);
  b.complete = false;
  b.Hold({"k"});
  EXPECT_TRUE(a.Call().runs.empty());  // a reads from b, and the master knows by now
  c.Drop({"k"});
  EXPECT_EQ(Of(a.Call(), Kind::kTakenBack), Keys{"k"});
}

TEST_F(L1DirectoryTest, ANoticeAboutACopySinceDroppedDoesNotCountAsHearingALaterOne) {
  Server a(&directory, "a"), b(&directory, "b");
  a.Hold({"k"});
  b.Hold({"k"});
  const std::string k = standalone::L1StoreKey(kSpace, "k");
  // The store loses the block; before b hears, its copy goes and it holds
  // the key anew. The call that says so brings it the first notice.
  directory.StoreDropped({k});
  EXPECT_EQ(
      Of(b.Call({{Kind::kDrop, kSpace, {"k"}}, {Kind::kHold, kSpace, {"k"}}}), Kind::kStoreDropped),
      Keys{"k"});
  // The store loses the block again. b's next call says it has the first
  // notice, and brings it the second: of that one it has not heard.
  directory.StoreDropped({k});
  a.Call();
  a.Call();
  EXPECT_EQ(Of(b.Call(), Kind::kStoreDropped), Keys{"k"});
  EXPECT_EQ(a.Ask({"k"}), (std::vector<bool>{false}));
  b.Call();
  EXPECT_EQ(a.Ask({"k"}), (std::vector<bool>{true}));
}

TEST_F(L1DirectoryTest, WhenTheResponsibleServersCopyGoesAServerTheKeyWasLeftToGetsItBack) {
  Server a(&directory, "a"), b(&directory, "b"), c(&directory, "c");
  a.Hold({"k"});
  b.Hold({"k"});
  c.Hold({"k"});
  EXPECT_EQ(a.Ask({"k"}), (std::vector<bool>{true}));
  EXPECT_EQ(b.Ask({"k"}), (std::vector<bool>{true}));  // c stays responsible
  EXPECT_EQ(c.Ask({"k"}), (std::vector<bool>{false}));
  // c's copy goes: exactly one of the two is responsible again, and told so
  // on its next call.
  EXPECT_TRUE(c.Drop({"k"}).runs.empty());
  const Keys back_a = Of(a.Call(), Kind::kTakenBack);
  const Keys back_b = Of(b.Call(), Kind::kTakenBack);
  EXPECT_EQ(back_a.size() + back_b.size(), 1u);
  Server& took = back_a.empty() ? b : a;
  Server& other = back_a.empty() ? a : b;
  // Told once.
  EXPECT_TRUE(took.Call().runs.empty());
  // The one that took it back is not left it again by asking.
  EXPECT_EQ(took.Ask({"k"}), (std::vector<bool>{false}));
  // And when that one goes too, the last holder gets it.
  took.Drop({"k"});
  EXPECT_EQ(Of(other.Call(), Kind::kTakenBack), Keys{"k"});
  EXPECT_EQ(directory.GetStats().taken_back, 2u);
  // The last holder's drop ends the entry; nobody is told anything.
  other.Drop({"k"});
  EXPECT_EQ(directory.GetStats().entries, 0u);
}

TEST_F(L1DirectoryTest, NobodyIsLeftAKeyOnTheAccountOfAServerThatTookItBack) {
  Server a(&directory, "a"), b(&directory, "b"), c(&directory, "c"), d(&directory, "n0");
  a.Hold({"k"});
  b.Hold({"k"});
  ASSERT_EQ(a.Ask({"k"}), (std::vector<bool>{true}));
  // b's copy goes: a is responsible again, but still believes the key left.
  b.Drop({"k"});
  // c comes to hold the key and asks. Left to c on a's account now, the block
  // would have nobody to write it if a's copy went before a heard.
  c.Hold({"k"});
  EXPECT_EQ(c.Ask({"k"}), (std::vector<bool>{false}));
  // a's next call carries the notice; it has heard once it calls again, and
  // writes the key at the next pass of its writer. Nobody is left the key on
  // the account of that copy either.
  ASSERT_EQ(Of(a.Call(), Kind::kTakenBack), Keys{"k"});
  a.Call();
  d.Hold({"k"});
  EXPECT_EQ(d.Ask({"k"}), (std::vector<bool>{false}));
  // The server that took the key back is not left it again by asking.
  EXPECT_EQ(a.Ask({"k"}), (std::vector<bool>{false}));
}

TEST_F(L1DirectoryTest, ADropByAServerTheKeyWasLeftToChangesNothingForTheOthers) {
  Server a(&directory, "a"), b(&directory, "b");
  a.Hold({"k"});
  b.Hold({"k"});
  ASSERT_EQ(a.Ask({"k"}), (std::vector<bool>{true}));
  a.Drop({"k"});
  EXPECT_TRUE(b.Call().runs.empty());
  EXPECT_EQ(directory.GetStats().taken_back, 0u);
  // It publishes the key again: a holder like any other, not left the key.
  a.Hold({"k"});
  EXPECT_EQ(b.Ask({"k"}), (std::vector<bool>{true}));
  EXPECT_EQ(a.Ask({"k"}), (std::vector<bool>{false}));
}

TEST_F(L1DirectoryTest, AServerThatDoesNotTakeKeysCountsForNothing) {
  Server a(&directory, "a"), lazy(&directory, "lazy", /*takes_keys=*/false), c(&directory, "c");
  a.Hold({"k", "j"});
  lazy.Hold({"k", "j"});
  // The only other holder would not write the block: not left to it.
  EXPECT_EQ(a.Ask({"j"}), (std::vector<bool>{false}));
  // It may leave its own copy to one that does.
  EXPECT_EQ(lazy.Ask({"k"}), (std::vector<bool>{true}));
  // Taking back prefers a server that takes keys: c is left the key, then a
  // goes.
  c.Hold({"k"});
  EXPECT_EQ(c.Ask({"k"}), (std::vector<bool>{true}));
  a.Drop({"k"});
  EXPECT_EQ(Of(c.Call(), Kind::kTakenBack), Keys{"k"});
  EXPECT_TRUE(lazy.Call().runs.empty());
  // With only the lazy one left, it is the one told.
  c.Drop({"k"});
  EXPECT_EQ(Of(lazy.Call(), Kind::kTakenBack), Keys{"k"});
}

TEST_F(L1DirectoryTest, WhatAServerSaysTwiceIsTakenAsOnce) {
  Server a(&directory, "a"), b(&directory, "b");
  // A new session sends what it holds beside the events of the meantime.
  a.Hold({"k", "k"});
  a.Hold({"k"});
  b.Hold({"k"});
  EXPECT_EQ(directory.GetStats().entries, 1u);
  ASSERT_EQ(a.Ask({"k"}), (std::vector<bool>{true}));
  EXPECT_EQ(b.Ask({"k"}), (std::vector<bool>{false}));
  // Dropping what the directory never had, or has no more, is nothing.
  a.Drop({"never"});
  a.Drop({"k"});
  a.Drop({"k"});
  EXPECT_EQ(directory.GetStats().entries, 1u);
}

TEST_F(L1DirectoryTest, ARepeatedCallGetsTheSameReplyAndIsNotAppliedTwice) {
  Server a(&directory, "a"), b(&directory, "b");
  a.Hold({"k"});
  b.Hold({"k"});
  ASSERT_EQ(a.Ask({"k"}), (std::vector<bool>{true}));
  // b's copy goes; a's next call carries the notice. Its reply is lost, the
  // call is made again: the notice is in it again.
  b.Drop({"k"});
  const auto first = a.Call();
  ASSERT_EQ(Of(first, Kind::kTakenBack), Keys{"k"});
  const auto again = directory.Sync(a.last);
  EXPECT_EQ(Of(again, Kind::kTakenBack), Keys{"k"});
  EXPECT_FALSE(again.restart);
  // A repeated ASK is answered as it was, without being counted again.
  const uint64_t asked = directory.GetStats().asked;
  const auto answer = a.Ask({"k"});
  EXPECT_EQ(directory.Sync(a.last).granted, answer);
  EXPECT_EQ(directory.GetStats().asked, asked + 1);
}

TEST_F(L1DirectoryTest, ALateRepeatOfACallAlreadyAnsweredLeavesTheSessionAlone) {
  Server a(&directory, "a", true, /*settled=*/false), b(&directory, "b");
  a.Hold({"k"});  // the first call of a's session
  const L1Directory::SyncRequest first = a.last;
  ASSERT_EQ(first.seq, 1u);
  a.Call();
  const L1Directory::SyncRequest second = a.last;
  b.Hold({"k"});
  ASSERT_EQ(b.Ask({"k"}), (std::vector<bool>{true}));
  a.Call();
  // The server gave up waiting for an early call and went on; the call
  // arrives all the same, after its repeat and what followed. Whether it is
  // the session's first or a later one, it ends nothing and says nothing.
  for (const L1Directory::SyncRequest* late : {&first, &second}) {
    const auto reply = directory.Sync(*late);
    EXPECT_FALSE(reply.restart);
    EXPECT_TRUE(reply.runs.empty());
  }
  EXPECT_FALSE(a.Call().restart);
  EXPECT_EQ(directory.GetStats().sessions, 2u);
  EXPECT_EQ(directory.GetStats().taken_back, 0u);
  EXPECT_TRUE(b.Call().runs.empty());  // what was left to b on a's account stands
}

TEST_F(L1DirectoryTest, AnUnknownSessionOrAMissedCallStartsANewOne) {
  Server a(&directory, "a"), b(&directory, "b");
  // Never started: the master knows nothing of it (it restarted, say).
  a.seq = 5;
  EXPECT_TRUE(a.Call().restart);
  a.NewSession();
  EXPECT_FALSE(a.Hold({"k"}).restart);
  a.Call();
  b.Hold({"k"});
  ASSERT_EQ(b.Ask({"k"}), (std::vector<bool>{true}));
  // A call of a's is lost for good (the next one skips a number): the
  // directory can no longer tell what a holds. Its session ends, and what
  // was left to b on its account is b's again.
  ++a.seq;
  EXPECT_TRUE(a.Call().restart);
  EXPECT_EQ(Of(b.Call(), Kind::kTakenBack), Keys{"k"});
  EXPECT_EQ(directory.GetStats().sessions, 1u);
  // Until it starts a new session, every call of a is answered the same way.
  EXPECT_TRUE(a.Call().restart);
  a.NewSession();
  EXPECT_FALSE(a.Hold({"k"}).restart);
  EXPECT_EQ(directory.GetStats().sessions, 2u);
  // Calls without a node, a session or a number are not sessions.
  L1Directory::SyncRequest bad;
  EXPECT_TRUE(directory.Sync(bad).restart);
}

TEST_F(L1DirectoryTest, ANewSessionStartsFromNothing) {
  Server a(&directory, "a"), b(&directory, "b");
  a.Hold({"k", "x"});
  b.Hold({"k"});
  ASSERT_EQ(b.Ask({"k"}), (std::vector<bool>{true}));
  // a restarts (or lost contact and came back): what it held is forgotten,
  // b is told at once, and a says again what it holds now.
  a.NewSession();
  EXPECT_TRUE(a.Hold({"x"}).runs.empty());
  EXPECT_EQ(Of(b.Call(), Kind::kTakenBack), Keys{"k"});
  EXPECT_EQ(directory.GetStats().entries, 2u);  // "k" of b, "x" of a
  // A server that changes whether it takes keys says so with a new session.
  a.takes_keys = false;
  EXPECT_TRUE(a.Call().restart);
}

TEST_F(L1DirectoryTest, AServerIsNotFoundUnderAnAddressItNoLongerAnnounces) {
  Server a(&directory, "a"), b(&directory, "b");
  a.Hold({"k"});
  b.Hold({"k"});
  ASSERT_EQ(b.Ask({"k"}), (std::vector<bool>{true}));
  // a comes back under another address. b still reads from the old one, where
  // nobody is any more: it is left nothing on a's account.
  a.address = "a:2";
  a.NewSession();
  a.Hold({"k"});
  a.Call();
  EXPECT_EQ(Of(b.Call(), Kind::kTakenBack), Keys{"k"});
  b.Call();
  EXPECT_EQ(b.Ask({"k"}), (std::vector<bool>{false}));
  // Once b lists the new one, it is.
  b.peers.push_back("a:2");
  b.NewSession();
  b.Hold({"k"});
  b.Call();
  EXPECT_EQ(b.Ask({"k"}), (std::vector<bool>{true}));
}

TEST_F(L1DirectoryTest, TheEndOfASessionTakesTheEntriesItsServerStandsInAndNoOthers) {
  // What ends a session goes through the entries its server is known to stand
  // in: against a plain account of who holds what, through everything that
  // adds to them and takes from them.
  std::mt19937 random(11);
  std::vector<std::unique_ptr<Server>> servers;
  for (const char* name : {"a", "b", "c"}) {
    servers.push_back(std::make_unique<Server>(&directory, name));
  }
  std::vector<std::set<std::string>> holds(servers.size());
  Keys keys;
  for (int i = 0; i < 40; ++i) keys.push_back("k" + std::to_string(i));
  for (int step = 0; step < 3000; ++step) {
    const size_t s = random() % servers.size();
    const std::string& key = keys[random() % keys.size()];
    const uint32_t op = random() % 100;
    if (op < 50) {
      servers[s]->Hold({key});
      holds[s].insert(key);
    } else if (op < 85) {
      servers[s]->Drop({key});
      holds[s].erase(key);
    } else if (op < 95) {
      servers[s]->Ask({key});
    } else {
      servers[s]->NewSession();
      servers[s]->Call();
      servers[s]->Call();
      holds[s].clear();
    }
    std::set<std::string> held;
    for (const auto& each : holds) held.insert(each.begin(), each.end());
    ASSERT_EQ(directory.GetStats().entries, held.size()) << "step " << step;
    if (step % 50 != 0) continue;
    for (size_t asker = 0; asker < servers.size(); ++asker) {
      servers[asker]->Call();  // finds the servers it reads from
      const auto located = directory.Locate(servers[asker]->node, kSpace, keys);
      ASSERT_EQ(located.servers.size(), servers.size() - 1);
      for (size_t i = 0; i < located.servers.size(); ++i) {
        const size_t other = static_cast<size_t>(located.servers[i][0] - 'a');
        for (size_t k = 0; k < keys.size(); ++k) {
          ASSERT_EQ((located.holders[k] >> i) & 1, holds[other].count(keys[k]))
              << "step " << step << ", " << keys[k] << " at " << located.servers[i];
        }
      }
    }
  }
}

TEST_F(L1DirectoryTest, AServerThatStopsCallingIsDropped) {
  Server a(&directory, "a"), b(&directory, "b");
  a.Hold({"k"});
  b.Hold({"k"});
  ASSERT_EQ(a.Ask({"k"}), (std::vector<bool>{true}));
  // b goes silent. Inside the time it is given nothing changes.
  ms += 4000;
  EXPECT_TRUE(a.Call().runs.empty());
  ms += 2000;
  // Past it: b's keys are dropped and a is responsible for "k" again.
  EXPECT_EQ(Of(a.Call(), Kind::kTakenBack), Keys{"k"});
  EXPECT_EQ(directory.GetStats().sessions, 1u);
  EXPECT_EQ(directory.GetStats().entries, 1u);
  // b comes back with its old session: unknown.
  EXPECT_TRUE(b.Call().restart);
  b.NewSession();
  EXPECT_FALSE(b.Hold({"k"}).restart);
  // A server that keeps calling is never dropped, however little it says.
  for (int i = 0; i < 10; ++i) {
    ms += 3000;
    EXPECT_FALSE(a.Call().restart);
    EXPECT_FALSE(b.Call().restart);
  }
  EXPECT_EQ(directory.GetStats().sessions, 2u);
}

TEST_F(L1DirectoryTest, AStoreDropReachesEveryServerThatHoldsTheBlock) {
  Server a(&directory, "a"), b(&directory, "b"), c(&directory, "c");
  const std::string other = "h/2x00000000000000ff/0";
  const std::string binary("\x01\x02\xff", 3);
  a.Hold({"k", binary});
  b.Hold({"k"});
  c.Hold({"k"}, other);
  const std::string k = standalone::L1StoreKey(kSpace, "k");
  const std::string bin = standalone::L1StoreKey(kSpace, binary);
  const std::string unheld = standalone::L1StoreKey(kSpace, "nobody");
  // Whatever the store lost: keys nobody holds, keys of no pool, keys of a
  // space nobody named, are passed over.
  directory.StoreDropped({k, unheld, "some-other-object", "l1/unknown-space/s/k", bin});
  // By space and key, as the pools name them; c holds "k" of another space.
  const auto to_a = a.Call();
  ASSERT_EQ(to_a.runs.size(), 1u);
  EXPECT_EQ(to_a.runs[0].kind, Kind::kStoreDropped);
  EXPECT_EQ(to_a.runs[0].space, kSpace);
  EXPECT_EQ(to_a.runs[0].keys, (Keys{"k", binary}));
  EXPECT_EQ(Of(b.Call(), Kind::kStoreDropped), Keys{"k"});
  EXPECT_TRUE(c.Call().runs.empty());
  EXPECT_TRUE(a.Call().runs.empty());  // told once
  EXPECT_EQ(directory.GetStats().store_dropped, 3u);
  // A drop changes nothing about who holds the key.
  EXPECT_EQ(directory.GetStats().entries, 3u);
}

TEST_F(L1DirectoryTest, AServerThatHasNotHeardOfAStoreDropCountsForNobody) {
  Server a(&directory, "a"), b(&directory, "b");
  a.Hold({"k"});
  b.Hold({"k"});
  // The store lost the block. Until b has heard, its mark may still say
  // "stored": it would not write the block, so a is not left the key.
  directory.StoreDropped({standalone::L1StoreKey(kSpace, "k")});
  EXPECT_EQ(Of(a.Call(), Kind::kStoreDropped), Keys{"k"});
  EXPECT_EQ(a.Ask({"k"}), (std::vector<bool>{false}));
  // Told, but its next call, which says it has the reply, is still to come.
  EXPECT_EQ(Of(b.Call(), Kind::kStoreDropped), Keys{"k"});
  EXPECT_EQ(a.Ask({"k"}), (std::vector<bool>{false}));
  b.Call();
  EXPECT_EQ(a.Ask({"k"}), (std::vector<bool>{true}));
}

TEST_F(L1DirectoryTest, AServerWithANoticeOfItsOwnToHearIsNotLeftTheKey) {
  Server a(&directory, "a"), b(&directory, "b");
  a.Hold({"k"});
  b.Hold({"k"});
  directory.StoreDropped({standalone::L1StoreKey(kSpace, "k")});
  a.Call();
  a.Call();
  // a has heard and counts. b asks in the very call that brings it the
  // notice: what it does with the two answers is one thing too many to rely
  // on, so it is not left the key by this call.
  const auto reply = b.Call({{Kind::kAsk, kSpace, {"k"}}});
  EXPECT_EQ(reply.granted, (std::vector<bool>{false}));
  EXPECT_EQ(Of(reply, Kind::kStoreDropped), Keys{"k"});
  // By its next it has heard.
  EXPECT_EQ(b.Ask({"k"}), (std::vector<bool>{true}));
}

TEST_F(L1DirectoryTest, AServerLeftAKeyThatAsksAgainIsLeftItOnlyWhileTheOtherHasHeard) {
  Server a(&directory, "a"), b(&directory, "b");
  a.Hold({"k", "m"});
  b.Hold({"k", "m"});
  ASSERT_EQ(a.Ask({"k", "m"}), (std::vector<bool>{true, true}));
  // A store copy of both went on a's node: a took the keys back there, and
  // asks again once the master has told of the drop.
  directory.StoreDropped(
      {standalone::L1StoreKey(kSpace, "k"), standalone::L1StoreKey(kSpace, "m")});
  a.Call();
  // "k": b has not heard yet. a is not left it again, and is the one
  // responsible from here on.
  EXPECT_EQ(a.Ask({"k"}), (std::vector<bool>{false}));
  b.Call();
  b.Call();
  // "m": b has heard by now, and a is left it as before.
  EXPECT_EQ(a.Ask({"m"}), (std::vector<bool>{true}));
  EXPECT_EQ(directory.GetStats().granted, 2u);  // the same grant, not a third
  // a was told "k" is its own and writes it: b is not left it on the account
  // of that copy. Nor "m", which a was left.
  EXPECT_EQ(b.Ask({"k", "m"}), (std::vector<bool>{false, false}));
  EXPECT_EQ(a.Ask({"k"}), (std::vector<bool>{false}));
}

TEST_F(L1DirectoryTest, TwoNoticesAboutOneKeyAreBothToBeHeard) {
  Server a(&directory, "a"), b(&directory, "b"), c(&directory, "c");
  a.Hold({"k"});
  b.Hold({"k"});
  ASSERT_EQ(a.Ask({"k"}), (std::vector<bool>{true}));
  // b's copy goes: a takes the key back, and is told.
  b.Drop({"k"});
  ASSERT_EQ(Of(a.Call(), Kind::kTakenBack), Keys{"k"});
  // Then the store loses the block, and c comes to hold the key.
  directory.StoreDropped({standalone::L1StoreKey(kSpace, "k")});
  c.Hold({"k"});
  // a's next call says it has the first notice and brings it the second: of
  // that one it has not heard, so it is not left the key by this call, though
  // c holds a copy it would write.
  const auto reply = a.Call({{Kind::kAsk, kSpace, {"k"}}});
  EXPECT_EQ(reply.granted, (std::vector<bool>{false}));
  EXPECT_EQ(Of(reply, Kind::kStoreDropped), Keys{"k"});
  // By its next it has heard both.
  EXPECT_EQ(a.Ask({"k"}), (std::vector<bool>{true}));
}

TEST_F(L1DirectoryTest, ThePlaceOfAServerThatIsGoneIsGivenToANewOneOnceAllAreTaken) {
  // Every place taken by a server that is alive: there is none for another.
  std::vector<std::unique_ptr<Server>> crowd;
  for (uint32_t i = 0; i < L1Directory::kMaxNodes; ++i) {
    crowd.push_back(std::make_unique<Server>(&directory, "s" + std::to_string(i), true, false));
    crowd.back()->peers.push_back("late:1");
    ASSERT_FALSE(crowd.back()->Call().restart) << i;
  }
  Server late(&directory, "late", true, /*settled=*/false);
  EXPECT_TRUE(late.Call().restart);
  // They stop calling, all but two, and are dropped.
  for (int i = 0; i < 3; ++i) {
    ms += 2000;
    crowd[7]->Call();
    crowd[8]->Hold({"k"});
  }
  EXPECT_EQ(directory.GetStats().sessions, 2u);
  // Now there is room, in the place of one that is gone; the two that are
  // alive keep theirs, and the directory works across the change.
  late.NewSession();
  EXPECT_FALSE(late.Call().restart);
  late.Call();
  late.Hold({"k"});
  EXPECT_EQ(directory.GetStats().sessions, 3u);
  EXPECT_EQ(crowd[8]->Ask({"k"}), (std::vector<bool>{true}));
  EXPECT_FALSE(crowd[7]->Call().restart);
  // One that was dropped and comes back is a new server like any other.
  EXPECT_TRUE(crowd[3]->Call().restart);
  crowd[3]->NewSession();
  EXPECT_FALSE(crowd[3]->Call().restart);
  EXPECT_EQ(directory.GetStats().sessions, 4u);
  // And many more than there are places can come and go.
  for (uint32_t i = 0; i < 2 * L1Directory::kMaxNodes; ++i) {
    if (i % 512 == 0) {
      ms += 6000;
      crowd[7]->Call();
      crowd[8]->Call();
      late.Call();
    }
    Server passing(&directory, "passing" + std::to_string(i), true, false);
    ASSERT_FALSE(passing.Call().restart) << i;
  }
}

TEST_F(L1DirectoryTest, TheSessionOfANodeThatLeftEndsAtOnce) {
  Server a(&directory, "a"), b(&directory, "b");
  a.Hold({"k"});
  b.Hold({"k"});
  ASSERT_EQ(a.Ask({"k"}), (std::vector<bool>{true}));
  directory.NodeLeft("b");
  directory.NodeLeft("never-seen");
  EXPECT_EQ(Of(a.Call(), Kind::kTakenBack), Keys{"k"});
  EXPECT_EQ(directory.HeldBy(kSpace, "k"), Keys{"a"});
  // It starts again as another node, at the same address, and is relied on again.
  Server next(&directory, "b-2", /*takes_keys=*/true, /*settled=*/false);
  next.address = b.address;
  next.Call();
  next.Hold({"k"});
  a.Hold({"k"});
  EXPECT_EQ(a.Ask({"k"}), (std::vector<bool>{true}));
  // One that was given up on by mistake starts a new session.
  directory.NodeLeft("a");
  EXPECT_TRUE(a.Call().restart);
  a.NewSession();
  EXPECT_FALSE(a.Hold({"k"}).restart);
  EXPECT_EQ(directory.HeldBy(kSpace, "k"), (Keys{"a", "b-2"}));
}

TEST_F(L1DirectoryTest, WhenTheLastServerHasGoneSilentItsSessionEndsWithoutAnotherCall) {
  Server a(&directory, "a");
  a.Hold({"k"});
  EXPECT_TRUE(directory.Active());
  // It stops calling, and there is no other server whose call would notice:
  // the master's reaper looks.
  ms += 6000;
  directory.ExpireStale();
  EXPECT_FALSE(directory.Active());
  EXPECT_EQ(directory.GetStats().entries, 0u);
}

TEST_F(L1DirectoryTest, WithoutASessionTheStoresSideDoesNothing) {
  EXPECT_FALSE(directory.Active());
  directory.StoreDropped({standalone::L1StoreKey(kSpace, "k")});
  Server a(&directory, "a");
  a.Hold({"k"});
  EXPECT_TRUE(directory.Active());
  // Nothing from before its session reaches it.
  EXPECT_TRUE(a.Call().runs.empty());
}

TEST_F(L1DirectoryTest, AReplyCarriesSoManyNoticesAndSaysThereAreMore) {
  Server a(&directory, "a");
  Keys keys;
  std::vector<std::string> store_keys;
  for (int k = 0; k < 40000; ++k) {
    keys.push_back("k" + std::to_string(k));
    store_keys.push_back(standalone::L1StoreKey(kSpace, keys.back()));
  }
  a.Hold(keys);
  directory.StoreDropped(store_keys);
  size_t told = 0;
  int calls = 0;
  for (bool more = true; more; ++calls) {
    const auto reply = a.Call();
    const size_t in_reply = Of(reply, Kind::kStoreDropped).size();
    EXPECT_LE(in_reply, 16384u);
    told += in_reply;
    more = reply.more;
    ASSERT_LT(calls, 10);
  }
  EXPECT_EQ(told, keys.size());
  EXPECT_EQ(calls, 3);
}

TEST_F(L1DirectoryTest, LocateNamesTheServersItAnswersForAndWhatTheyHold) {
  Server a(&directory, "a"), b(&directory, "b"), c(&directory, "c");
  a.Hold({"k0", "k1"});
  b.Hold({"k1", "k2"});
  c.Hold({"k2"});
  // b was left "k1": its copy is still there to be read.
  ASSERT_EQ(b.Ask({"k1"}), (std::vector<bool>{true}));
  const auto located = directory.Locate("c", kSpace, {"k0", "k1", "k2", "k3"});
  ASSERT_EQ(located.holders.size(), 4u);
  Keys servers = located.servers;
  std::sort(servers.begin(), servers.end());
  EXPECT_EQ(servers, (Keys{"a:1", "b:1"}));  // not the asker itself
  const auto holders = [&](const L1Directory::Located& found, size_t key) {
    Keys out;
    for (size_t bit = 0; bit < found.servers.size(); ++bit) {
      if ((found.holders[key] >> bit) & 1) out.push_back(found.servers[bit]);
    }
    std::sort(out.begin(), out.end());
    return out;
  };
  EXPECT_EQ(holders(located, 0), Keys{"a:1"});
  EXPECT_EQ(holders(located, 1), (Keys{"a:1", "b:1"}));
  EXPECT_EQ(holders(located, 2), Keys{"b:1"});
  EXPECT_EQ(holders(located, 3), Keys{});
  // A space nobody named: no server is answered for.
  EXPECT_TRUE(directory.Locate("c", "other/x/0", {"k0"}).servers.empty());
  // Only servers the asker reads from are answered for, however many there
  // are besides: what the others hold is of no use to it.
  Server narrow(&directory, "n0", true, /*settled=*/false);
  narrow.peers = {"b:1"};
  narrow.Call();
  const auto for_narrow = directory.Locate("n0", kSpace, {"k0", "k2"});
  EXPECT_EQ(for_narrow.servers, Keys{"b:1"});
  EXPECT_EQ(for_narrow.holders, (std::vector<uint32_t>{0, 1}));
  // And a server without a session is answered for nobody.
  EXPECT_TRUE(directory.Locate("stranger", kSpace, {"k0"}).servers.empty());
  // A server that is gone is not answered for.
  for (int i = 0; i < 2; ++i) {
    ms += 3000;
    a.Call();
    c.Call();
  }
  const auto later = directory.Locate("c", kSpace, {"k1", "k2"});
  EXPECT_EQ(later.servers, Keys{"a:1"});
  EXPECT_EQ(later.holders, (std::vector<uint32_t>{1, 0}));
}

TEST_F(L1DirectoryTest, LocateDoesNotAnswerForAServerItCannotVouchFor) {
  Server a(&directory, "a"), b(&directory, "b", true, /*settled=*/false);
  a.Hold({"k"});
  // b is still saying what it held: it may hold a key the directory does
  // not know of yet.
  b.complete = false;
  b.Hold({"other"});
  Server c(&directory, "c");
  EXPECT_EQ(directory.Locate("c", kSpace, {"k"}).servers, Keys{"a:1"});
  b.complete = true;
  b.Call();
  EXPECT_EQ(directory.Locate("c", kSpace, {"k"}).servers.size(), 2u);
  // b holds blocks of a group it cannot name: what it has of those the
  // directory was not told.
  b.unnamed = true;
  b.Call();
  EXPECT_EQ(directory.Locate("c", kSpace, {"k"}).servers, Keys{"a:1"});
  b.unnamed = false;
  b.Call();
  EXPECT_EQ(directory.Locate("c", kSpace, {"k"}).servers.size(), 2u);
  // a clears a pool: its group moves to a key space of its own, where a probe
  // of a still finds what the directory no longer names under this one.
  a.NewSession();
  a.Hold({"k"}, "g/named-v1-0123456789abcdef/1766400000000000000");
  const auto located = directory.Locate("c", kSpace, {"k"});
  EXPECT_EQ(located.servers, Keys{"b:1"});
  EXPECT_EQ(located.holders, (std::vector<uint32_t>{0}));
  // Another group's spaces do not matter.
  b.Hold({"z"}, "h/named-v1-0123456789abcdef/5");
  EXPECT_EQ(directory.Locate("c", kSpace, {"k"}).servers, Keys{"b:1"});
}

}  // namespace
}  // namespace mori::umbp
