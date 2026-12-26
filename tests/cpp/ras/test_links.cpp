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
#include <fcntl.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <functional>
#include <memory>
#include <set>
#include <string>
#include <thread>

#include "src/ras/heartbeat.hpp"
#include "src/ras/runtime.hpp"
#include "tests/cpp/ras/fake_peer.hpp"
#include "tests/cpp/ras/ras_test_util.hpp"

using namespace mori::ras;
using ras_test::FakePeer;
using ras_test::WaitFor;
namespace proto = mori::ras::proto;

namespace {

// Heartbeats every 50 ms; handshakes time out after 250 ms; reconnects back off from 50 ms.
std::unique_ptr<RasCore> StartCore(const std::string& name) {
  CoreParams p;
  p.config.enable = true;
  p.config.heartbeatMs = 50;
  p.config.timeoutFactor = 0.05;
  p.nodeId = "node-" + name;
  p.hostname = "host-" + name;
  p.host = "127.0.0.1";
  p.pid = getpid();
  auto core = std::make_unique<RasCore>(std::move(p));
  std::string error;
  EXPECT_TRUE(core->Start(&error)) << error;
  return core;
}

PeerAdded Registration(const std::string& local, const std::string& remote,
                       const RasEndpoint& endpoint) {
  PeerAdded e;
  e.localEngine = local;
  e.remoteEngine = remote;
  e.remoteHostname = "remote-host";
  e.remotePid = 1;
  e.endpoint = endpoint;
  return e;
}

void Register(RasCore& from, const std::string& local, const std::string& remote,
              const RasEndpoint& endpoint) {
  ASSERT_TRUE(from.Enqueue(Registration(local, remote, endpoint)));
}

std::optional<LinkInfo> Link(const RasCore& core, const RuntimeUuid& peer) {
  for (const LinkInfo& l : core.Snapshot().links) {
    if (l.peer == peer) return l;
  }
  return std::nullopt;
}

bool WaitLink(const RasCore& core, const RuntimeUuid& peer,
              const std::function<bool(const LinkInfo&)>& pred, int timeoutMs = 3000) {
  return WaitFor(
      [&] {
        std::optional<LinkInfo> l = Link(core, peer);
        return l.has_value() && pred(*l);
      },
      timeoutMs);
}

bool Connected(const LinkInfo& l) { return l.state == LinkState::kConnected; }

bool Saw(const LinkInfo& l, LinkError e) {
  for (const LinkTransition& t : l.transitions) {
    if (t.error == e) return true;
  }
  return false;
}

RuntimeUuid UuidBeside(const RuntimeUuid& u, bool lower) {
  // Same hi, so the order depends only on lo, which keeps its variant bits.
  return RuntimeUuid{u.hi, lower ? u.lo - 1 : u.lo + 1};
}

// A runtime's links without its thread. The test runs the loop, so it decides what is already
// waiting when the loop next looks. The identity has a topology, whatever the test host has.
struct HandDrivenLinks {
  HandDrivenLinks() {
    self.uuid = NewRuntimeUuid();
    self.nodeId = "node-m";
    self.hostname = "host-m";
    self.host = "127.0.0.1";
    self.pid = getpid();
    self.bootId = "boot-m";
    self.topology.rack = "r1";
    self.topology.leaf = "leaf-1";
    self.topology.source = "sysfs,file,lldp";
    self.topology.nics = {
        {"ionic_0", 1, "enp9s0", "10.3.0.7", "10.3.0.0/24", "leaf-1", "Ethernet7"}};
    LinkManager::Options o;
    o.uuid = self.uuid;
    o.token = token;
    links = std::make_unique<LinkManager>(std::move(o));
    std::string error;
    EXPECT_TRUE(links->Listen("127.0.0.1", &error) && links->InitLoop(&error)) << error;
    links->SetIdentity(self);
  }

  RasEndpoint Endpoint() const { return RasEndpoint{"127.0.0.1", links->Port(), token, self.uuid}; }

  // Runs the loop until `fake` can read the answer to the HELLO it sent on `fd`.
  std::optional<proto::Hello> Answer(FakePeer& fake, int fd) {
    std::optional<proto::Frame> f;
    for (int i = 0; i < 200 && !f; ++i) {
      links->RunOnce(10);
      f = fake.Recv(fd, 10);
    }
    if (!f || !std::holds_alternative<proto::Hello>(f->message)) return std::nullopt;
    return std::get<proto::Hello>(f->message);
  }

  RasProcessId self;
  std::string token = NewToken();
  std::unique_ptr<LinkManager> links;
};

}  // namespace

TEST(RasLinks, TwoRuntimesThatRegisterEachOtherShareOneLinkAndExchangeHeartbeats) {
  auto a = StartCore("a");
  auto b = StartCore("b");
  RasEndpoint ea = a->Endpoint(), eb = b->Endpoint();
  Register(*a, "engine-a", "engine-b", eb);
  Register(*b, "engine-b", "engine-a", ea);

  auto flowing = [](const LinkInfo& l) {
    return Connected(l) && l.heartbeatsReceived >= 3 && l.acksReceived >= 3 && l.hasTiming;
  };
  ASSERT_TRUE(WaitLink(*a, eb.uuid, flowing));
  ASSERT_TRUE(WaitLink(*b, ea.uuid, flowing));
  LinkInfo la = *Link(*a, eb.uuid), lb = *Link(*b, ea.uuid);
  // One TCP connection, and both sides agree on who opened it.
  EXPECT_NE(la.outbound, lb.outbound);
  EXPECT_EQ(la.connects, 1u);
  EXPECT_EQ(lb.connects, 1u);
  EXPECT_EQ(la.version, 1);
  EXPECT_EQ(la.relations, 1u);
  EXPECT_EQ(la.peerHostname, "host-b");
  EXPECT_EQ(lb.peerHostname, "host-a");
  EXPECT_FALSE(la.peerDegraded);
  // Same host, same clock: the estimate must contain an offset of zero.
  EXPECT_GT(la.rttNs, 0);
  EXPECT_LT(la.rttNs, 100000000);
  EXPECT_LE(std::llabs(la.offsetNs), la.offsetBoundNs);
  EXPECT_LE(std::llabs(lb.offsetNs), lb.offsetBoundNs);
  EXPECT_GE(la.lastRxAgeMs, 0);
  EXPECT_LT(la.lastRxAgeMs, 1000);
}

TEST(RasLinks, AHigherUuidThatAloneRegisteredStillOpensTheLink) {
  // MORI-IO's initiator must register its target, but the target needn't register back, so
  // "the lower UUID connects" alone would leave this link unopened whenever the target is lower.
  auto x = StartCore("x");
  auto y = StartCore("y");
  RasCore& higher = x->Endpoint().uuid < y->Endpoint().uuid ? *y : *x;
  RasCore& lower = &higher == x.get() ? *y : *x;
  Register(higher, "initiator", "target", lower.Endpoint());

  ASSERT_TRUE(WaitLink(higher, lower.Endpoint().uuid, [](const LinkInfo& l) {
    return Connected(l) && l.outbound && l.acksReceived >= 2;
  }));
  ASSERT_TRUE(WaitLink(lower, higher.Endpoint().uuid, [](const LinkInfo& l) {
    return Connected(l) && !l.outbound && l.relations == 0 && l.acksReceived >= 2;
  }));
}

TEST(RasLinks, CrossingConnectionsKeepTheOneTheLowerUuidOpened) {
  for (bool fakeIsLower : {true, false}) {
    SCOPED_TRACE(fakeIsLower ? "the fake peer has the lower UUID" : "the core has the lower UUID");
    auto core = StartCore("c");
    RasEndpoint ec = core->Endpoint();
    FakePeer fake(UuidBeside(ec.uuid, fakeIsLower), "fake-token");
    // The core connects to the fake, which accepts but holds back its HELLO reply...
    Register(*core, "engine-c", "engine-f", fake.Endpoint());
    int fromCore = fake.Accept(2000);
    ASSERT_GE(fromCore, 0);
    std::optional<proto::Frame> request = fake.Recv(fromCore, 2000);
    ASSERT_TRUE(request.has_value());
    // ...and meanwhile opens its own connection to the core: the two cross.
    int toCore = fake.Connect(ec.port);
    ASSERT_GE(toCore, 0);
    ASSERT_TRUE(fake.Send(toCore, 1, fake.RequestTo(ec)));
    std::optional<proto::Frame> reply = fake.Recv(toCore, 2000);
    ASSERT_TRUE(reply.has_value());
    const proto::Hello& hello = std::get<proto::Hello>(reply->message);
    EXPECT_EQ(hello.role, proto::HelloRole::kReply);
    if (fakeIsLower) {
      // The fake's connection wins; the core drops its own.
      EXPECT_EQ(hello.status, proto::HelloStatus::kOk);
      EXPECT_TRUE(FakePeer::WaitClosed(fromCore, 2000));
      EXPECT_TRUE(WaitLink(*core, fake.identity.uuid,
                           [](const LinkInfo& l) { return Connected(l) && !l.outbound; }));
    } else {
      // The core keeps its own connection and refuses the fake's.
      EXPECT_EQ(hello.status, proto::HelloStatus::kRejectedDuplicate);
      EXPECT_TRUE(FakePeer::WaitClosed(toCore, 2000));
      ASSERT_TRUE(fake.Send(fromCore, 1, fake.Reply(proto::HelloStatus::kOk)));
      EXPECT_TRUE(WaitLink(*core, fake.identity.uuid,
                           [](const LinkInfo& l) { return Connected(l) && l.outbound; }));
    }
  }
}

TEST(RasLinks, ATokenMismatchIsRejectedAndNotRetried) {
  auto a = StartCore("a");
  auto b = StartCore("b");
  RasEndpoint wrong = b->Endpoint();
  wrong.token = "00000000000000000000000000000000";
  Register(*a, "engine-a", "engine-b", wrong);
  ASSERT_TRUE(WaitLink(*a, wrong.uuid, [](const LinkInfo& l) {
    return l.state == LinkState::kGaveUp && l.lastError == LinkError::kTokenMismatch;
  }));
  // That runtime's token can't change, so a retry could only be rejected again.
  std::this_thread::sleep_for(std::chrono::milliseconds(400));
  LinkInfo l = *Link(*a, wrong.uuid);
  EXPECT_EQ(l.state, LinkState::kGaveUp);
  EXPECT_EQ(l.connectAttempts, 1u);
  EXPECT_EQ(l.heartbeatsReceived, 0u);
  EXPECT_EQ(l.connects, 0u);
  EXPECT_EQ(b->Snapshot().inboundRejected, 1u);
  EXPECT_FALSE(Link(*b, a->Endpoint().uuid).has_value());
  // A new registration is new information: with the right token, the link comes up.
  Register(*a, "engine-a", "engine-b", b->Endpoint());
  EXPECT_TRUE(WaitLink(*a, wrong.uuid, Connected));
}

TEST(RasLinks, AnEndpointNowHeldByAnotherRuntimeIsReported) {
  auto a = StartCore("a");
  auto b = StartCore("b");
  // A stale EngineDesc: the port and token are B's, the UUID a runtime that is gone.
  RasEndpoint stale = b->Endpoint();
  stale.uuid = UuidBeside(stale.uuid, true);
  Register(*a, "engine-a", "engine-old", stale);
  ASSERT_TRUE(WaitLink(
      *a, stale.uuid, [](const LinkInfo& l) { return l.lastError == LinkError::kEndpointReused; }));
  // The runtime it names can't come back on an endpoint another one holds.
  std::this_thread::sleep_for(std::chrono::milliseconds(400));
  EXPECT_EQ(Link(*a, stale.uuid)->state, LinkState::kGaveUp);
  EXPECT_EQ(Link(*a, stale.uuid)->connectAttempts, 1u);
}

TEST(RasLinks, ANewerOnlyPeerIsRejectedForItsVersion) {
  auto core = StartCore("v");
  RasEndpoint ec = core->Endpoint();
  FakePeer fake(UuidBeside(ec.uuid, true), "fake-token");

  // Inbound: a HELLO from a peer that speaks only versions 2 and 3.
  int fd = fake.Connect(ec.port);
  proto::Hello request = fake.RequestTo(ec);
  request.minVersion = 2;
  request.maxVersion = 3;
  ASSERT_TRUE(fake.Send(fd, 1, request, /*version=*/2));
  std::optional<proto::Frame> reply = fake.Recv(fd, 2000);
  ASSERT_TRUE(reply.has_value());
  const proto::Hello& hello = std::get<proto::Hello>(reply->message);
  EXPECT_EQ(hello.status, proto::HelloStatus::kRejectedVersion);
  EXPECT_EQ(hello.minVersion, 1);
  EXPECT_EQ(hello.maxVersion, 1);
  EXPECT_TRUE(FakePeer::WaitClosed(fd, 2000));

  // Outbound: an acceptor that answers with the same rejection, in its own version.
  Register(*core, "engine-v", "engine-f", fake.Endpoint());
  int fromCore = fake.Accept(2000);
  ASSERT_GE(fromCore, 0);
  ASSERT_TRUE(fake.Recv(fromCore, 2000).has_value());
  proto::Hello rejection = fake.Reply(proto::HelloStatus::kRejectedVersion);
  rejection.minVersion = 2;
  rejection.maxVersion = 3;
  ASSERT_TRUE(fake.Send(fromCore, 1, rejection, /*version=*/2));
  EXPECT_TRUE(WaitLink(*core, fake.identity.uuid, [](const LinkInfo& l) {
    return l.lastError == LinkError::kVersionMismatch && l.state == LinkState::kGaveUp;
  }));
}

// A peer that is refused may be a stranger, such as one holding another job's stale EngineDesc.
// It learns which runtime answered, so it can tell a reused endpoint, and nothing else.
TEST(RasLinks, ARefusedPeerLearnsOnlyTheRuntimesUuid) {
  HandDrivenLinks a;
  const Labels labels{{"role", "decode"}};
  ASSERT_TRUE(a.links->SetLabels(labels));
  const RasEndpoint ea = a.Endpoint();
  FakePeer fake(UuidBeside(ea.uuid, true), "fake-token");
  RasProcessId onlyUuid;
  onlyUuid.uuid = ea.uuid;

  struct Case {
    const char* what;
    proto::HelloStatus status;
    uint16_t headerVersion;
    std::function<void(proto::Hello&)> spoil;
  };
  const Case cases[] = {
      {"wrong token", proto::HelloStatus::kRejectedToken, 1,
       [](proto::Hello& h) { h.token = "wrong"; }},
      {"stale endpoint", proto::HelloStatus::kRejectedNotMe, 1,
       [](proto::Hello& h) { h.expectedPeer.lo ^= 4; }},
      {"no common capability", proto::HelloStatus::kRejectedCapability, 1,
       [](proto::Hello& h) { h.capabilities = 0; }},
      {"no common version", proto::HelloStatus::kRejectedVersion, 1,
       [](proto::Hello& h) { h.minVersion = h.maxVersion = 2; }},
      // Refused from its header alone, on a path of its own.
      {"newer header", proto::HelloStatus::kRejectedVersion, 2, [](proto::Hello&) {}},
  };
  for (const Case& c : cases) {
    SCOPED_TRACE(c.what);
    int fd = fake.Connect(ea.port);
    ASSERT_GE(fd, 0);
    proto::Hello request = fake.RequestTo(ea);
    c.spoil(request);
    ASSERT_TRUE(fake.Send(fd, 1, request, c.headerVersion));
    std::optional<proto::Hello> reply = a.Answer(fake, fd);
    ASSERT_TRUE(reply.has_value());
    EXPECT_EQ(reply->status, c.status);
    EXPECT_TRUE(reply->identity.topology == Topology{}) << reply->identity.topology.rack;
    EXPECT_TRUE(reply->identity.labels.empty());
    EXPECT_TRUE(reply->identity == onlyUuid);
  }

  // The same peer with a valid HELLO gets the whole identity.
  int fd = fake.Connect(ea.port);
  ASSERT_TRUE(fake.Send(fd, 1, fake.RequestTo(ea)));
  std::optional<proto::Hello> reply = a.Answer(fake, fd);
  ASSERT_TRUE(reply.has_value());
  EXPECT_EQ(reply->status, proto::HelloStatus::kOk);
  RasProcessId whole = a.self;
  whole.labels = labels;
  EXPECT_TRUE(reply->identity == whole);
}

// SetLabels can return while a connection still waits for its HELLO. Here that HELLO is queued
// before the loop next runs, so the loop reads it ahead of anything else it has to do.
TEST(RasLinks, AHelloAnsweredAfterSetLabelsCarriesTheNewLabels) {
  HandDrivenLinks a;
  ASSERT_TRUE(a.links->SetLabels({{"role", "old"}}));
  const RasEndpoint ea = a.Endpoint();
  FakePeer fake(UuidBeside(ea.uuid, true), "fake-token");
  int fd = fake.Connect(ea.port);
  ASSERT_GE(fd, 0);
  auto runUntil = [&](const std::function<bool(const RuntimeSnapshot&)>& pred) {
    return WaitFor(
        [&] {
          a.links->RunOnce(10);
          return pred(a.links->Snapshot());
        },
        2000);
  };
  ASSERT_TRUE(runUntil([](const RuntimeSnapshot& s) { return s.inboundAccepted == 1; }));

  const Labels updated{{"role", "new"}};
  ASSERT_TRUE(a.links->SetLabels(updated));
  ASSERT_TRUE(fake.Send(fd, 1, fake.RequestTo(ea)));
  std::optional<proto::Hello> reply = a.Answer(fake, fd);
  ASSERT_TRUE(reply.has_value());
  EXPECT_EQ(reply->status, proto::HelloStatus::kOk);
  EXPECT_EQ(reply->identity.labels, updated);
  EXPECT_TRUE(runUntil([&](const RuntimeSnapshot& s) { return s.self.labels == updated; }));
}

TEST(RasLinks, GarbageAndSilenceAreDroppedWithoutHurtingTheRuntime) {
  auto a = StartCore("a");
  RasEndpoint ea = a->Endpoint();
  FakePeer fake(UuidBeside(ea.uuid, true), "fake-token");

  // An HTTP probe, long enough to fill a header: rejected as soon as it is read.
  int http = fake.Connect(ea.port);
  std::string get = "GET / HTTP/1.1\r\nHost: x\r\nUser-Agent: probe/1.0\r\n\r\n";
  ASSERT_GT(get.size(), proto::kHeaderSize);
  ASSERT_TRUE(FakePeer::SendRaw(http, std::vector<uint8_t>(get.begin(), get.end())));
  EXPECT_TRUE(FakePeer::WaitClosed(http, 200));

  // Half a header, then nothing: closed at the 250 ms handshake timeout.
  int silent = fake.Connect(ea.port);
  ASSERT_TRUE(FakePeer::SendRaw(silent, {0x01, 0x00, 0x01}));
  auto start = std::chrono::steady_clock::now();
  EXPECT_TRUE(FakePeer::WaitClosed(silent, 3000));
  EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::milliseconds(2000));

  // A well-formed HELLO that is out of sequence.
  int outOfSequence = fake.Connect(ea.port);
  ASSERT_TRUE(fake.Send(outOfSequence, 5, fake.RequestTo(ea)));
  EXPECT_TRUE(FakePeer::WaitClosed(outOfSequence, 2000));

  EXPECT_TRUE(WaitFor([&] { return a->Snapshot().protocolErrors >= 2; }, 2000));
  // The runtime still links normally.
  auto b = StartCore("b");
  Register(*b, "engine-b", "engine-a", ea);
  EXPECT_TRUE(WaitLink(*b, ea.uuid, [](const LinkInfo& l) { return l.acksReceived >= 1; }));
}

TEST(RasLinks, ARefusedConnectIsRasEndpointUnavailableAndRetriedWithBackoff) {
  auto a = StartCore("a");
  int held = -1;
  uint16_t port = ras_test::HoldPort("127.0.0.1", &held);
  close(held);  // nothing listens there now
  RasEndpoint dead{"127.0.0.1", port, "0123456789abcdef0123456789abcdef",
                   UuidBeside(a->Endpoint().uuid, true)};
  Register(*a, "engine-a", "engine-dead", dead);
  ASSERT_TRUE(WaitLink(*a, dead.uuid, [](const LinkInfo& l) {
    return l.lastError == LinkError::kRasEndpointUnavailable && l.connectAttempts >= 3;
  }));
  // Backoff doubles from 50 ms toward 1.5 s, so a second holds a handful of attempts.
  uint64_t before = Link(*a, dead.uuid)->connectAttempts;
  std::this_thread::sleep_for(std::chrono::seconds(1));
  uint64_t after = Link(*a, dead.uuid)->connectAttempts;
  EXPECT_LE(after - before, 4u);
  EXPECT_NE(Link(*a, dead.uuid)->state, LinkState::kConnected);
}

// RAS keeps its listener open while its process lives, so reconnects refused for the
// peer-gone timeout, 60 s scaled by StartCore's 0.05 to 3 s, mean the process is gone. A
// framework that never deregisters the peer, as SGLang doesn't, would otherwise keep retrying
// for the life of the process.
TEST(RasLinks, ALinkRefusedForThePeerGoneTimeoutGivesUp) {
  auto a = StartCore("a");
  int held = -1;
  uint16_t port = ras_test::HoldPort("127.0.0.1", &held);
  close(held);
  RasEndpoint dead{"127.0.0.1", port, "0123456789abcdef0123456789abcdef",
                   UuidBeside(a->Endpoint().uuid, true)};
  auto registered = std::chrono::steady_clock::now();
  Register(*a, "engine-a", "engine-dead", dead);
  ASSERT_TRUE(WaitLink(
      *a, dead.uuid, [](const LinkInfo& l) { return l.state == LinkState::kGaveUp; }, 8000));
  EXPECT_GE(std::chrono::steady_clock::now() - registered, std::chrono::milliseconds(2900));
  LinkInfo l = *Link(*a, dead.uuid);
  EXPECT_EQ(l.lastError, LinkError::kRasEndpointUnavailable);
  EXPECT_EQ(l.relations, 1u);                            // kept for STATUS
  std::this_thread::sleep_for(std::chrono::seconds(2));  // past the 1.5 s backoff cap
  EXPECT_EQ(Link(*a, dead.uuid)->connectAttempts, l.connectAttempts);
}

TEST(RasLinks, OnlyTheNewestRetiredLinksAreKept) {
  auto a = StartCore("a");
  auto b = StartCore("b");
  // Stale EngineDescs naming runtimes that are gone, all at B's endpoint: each link gives up
  // at its first reply, as ENDPOINT_REUSED, and keeps its relation.
  constexpr uint64_t kStale = 70;
  RasEndpoint eb = b->Endpoint();
  for (uint64_t i = 1; i <= kStale; ++i) {
    RasEndpoint stale = eb;
    stale.uuid.lo += 2 * i;
    Register(*a, "engine-a", "engine-old-" + std::to_string(i), stale);
  }
  ASSERT_TRUE(WaitFor([&] { return b->Snapshot().inboundRejected >= kStale; }, 5000));
  EXPECT_TRUE(WaitFor(
      [&] {
        RuntimeSnapshot s = a->Snapshot();
        return s.links.size() == 64 &&
               std::all_of(s.links.begin(), s.links.end(),
                           [](const LinkInfo& l) { return l.state == LinkState::kGaveUp; });
      },
      2000));
}

TEST(RasLinks, LeaveAtStopRetiresThePeer) {
  auto a = StartCore("a");
  auto b = StartCore("b");
  RasEndpoint eb = b->Endpoint();
  Register(*a, "engine-a", "engine-b", eb);
  Register(*b, "engine-b", "engine-a", a->Endpoint());
  ASSERT_TRUE(WaitLink(*a, eb.uuid, Connected));
  b->Stop(/*sendLeave=*/true);
  ASSERT_TRUE(
      WaitLink(*a, eb.uuid, [](const LinkInfo& l) { return l.state == LinkState::kPeerLeft; }));
  // A runtime that left is gone for good: no reconnects.
  uint64_t attempts = Link(*a, eb.uuid)->connectAttempts;
  std::this_thread::sleep_for(std::chrono::milliseconds(400));
  EXPECT_EQ(Link(*a, eb.uuid)->connectAttempts, attempts);
  EXPECT_EQ(Link(*a, eb.uuid)->state, LinkState::kPeerLeft);
}

TEST(RasLinks, AnAbruptCloseIsRetriedAtOnceAndThenRefused) {
  auto a = StartCore("a");
  auto b = StartCore("b");
  RasEndpoint eb = b->Endpoint();
  Register(*a, "engine-a", "engine-b", eb);
  ASSERT_TRUE(WaitLink(*a, eb.uuid, Connected));
  b->Stop(/*sendLeave=*/false);  // sockets close with no LEAVE, as when a process is killed
  ASSERT_TRUE(WaitLink(*a, eb.uuid, [](const LinkInfo& l) {
    return l.lastError == LinkError::kRasEndpointUnavailable;
  }));
  LinkInfo l = *Link(*a, eb.uuid);
  EXPECT_NE(l.state, LinkState::kConnected);  // between retries, or in one
  EXPECT_EQ(l.disconnects, 1u);
  // The history shows the close and then the refused reconnect.
  ASSERT_GE(l.transitions.size(), 2u);
  bool closedThenRefused = false;
  for (size_t i = 1; i < l.transitions.size(); ++i) {
    if (l.transitions[i - 1].error == LinkError::kLinkClosed &&
        l.transitions[i].error == LinkError::kRasEndpointUnavailable) {
      closedThenRefused = true;
    }
  }
  EXPECT_TRUE(closedThenRefused);
}

// As when the peer died while a child it forked without exec holds its sockets: the link
// never closes, so only the heartbeat timeout ends it, 20 s scaled by StartCore's 0.05 to 1 s.
TEST(RasLinks, APeerThatGoesSilentWithTheLinkOpenTimesOutAndIsRetried) {
  auto core = StartCore("s");
  FakePeer fake(UuidBeside(core->Endpoint().uuid, false), "fake-token");
  Register(*core, "engine-s", "engine-fake", fake.Endpoint());
  int fd = fake.Accept(2000);
  ASSERT_GE(fd, 0);
  ASSERT_TRUE(fake.Recv(fd, 2000).has_value());  // the core's HELLO request
  ASSERT_TRUE(fake.Send(fd, 1, fake.Reply(proto::HelloStatus::kOk)));
  ASSERT_TRUE(WaitLink(*core, fake.identity.uuid, Connected));
  // The fake sends nothing more and keeps its socket open.
  auto silent = std::chrono::steady_clock::now();
  ASSERT_TRUE(WaitLink(
      *core, fake.identity.uuid,
      [](const LinkInfo& l) { return Saw(l, LinkError::kHeartbeatTimeout); }, 4000));
  auto took = std::chrono::steady_clock::now() - silent;
  EXPECT_GE(took, std::chrono::milliseconds(900));
  EXPECT_LT(took, std::chrono::milliseconds(3000));
  EXPECT_FALSE(Saw(*Link(*core, fake.identity.uuid), LinkError::kLinkClosed));
  // The core closed its end, and reconnects at once.
  EXPECT_TRUE(FakePeer::WaitClosed(fd, 1000));
  EXPECT_GE(fake.Accept(2000), 0);
}

TEST(RasLinks, EveryLinkSocketIsCloseOnExec) {
  std::set<int> before = ras_test::SocketLikeFds();
  auto a = StartCore("a");
  auto b = StartCore("b");
  Register(*a, "engine-a", "engine-b", b->Endpoint());
  ASSERT_TRUE(WaitLink(*a, b->Endpoint().uuid, Connected));
  ASSERT_TRUE(WaitLink(*b, a->Endpoint().uuid, Connected));
  int checked = 0;
  for (int fd : ras_test::SocketLikeFds()) {
    if (before.count(fd) != 0) continue;
    int flags = fcntl(fd, F_GETFD);
    if (flags < 0) continue;  // a short-lived one, closed since
    EXPECT_TRUE(flags & FD_CLOEXEC) << "fd " << fd;
    ++checked;
  }
  EXPECT_GE(checked, 8);  // per core a listener, an epoll fd and an eventfd; the link's two ends
}

TEST(RasLinks, ReleasingTheLastRelationSendsLeaveAndARegisteredPeerReconnects) {
  auto a = StartCore("a");
  auto b = StartCore("b");
  RasEndpoint ea = a->Endpoint(), eb = b->Endpoint();
  // Only A registers: releasing it removes the link on both sides.
  Register(*a, "engine-a", "engine-b", eb);
  ASSERT_TRUE(WaitLink(*b, ea.uuid, Connected));
  ASSERT_TRUE(a->Enqueue(PeerRemoved{"engine-a", "engine-b"}));
  EXPECT_TRUE(WaitFor([&] { return !Link(*a, eb.uuid) && !Link(*b, ea.uuid); }, 2000));

  // Both register, then A's engine goes away. B still needs the link: if A had opened it, A
  // releases it and B reopens it; if B had, A keeps it. Either way B ends up the opener.
  Register(*a, "engine-a", "engine-b", eb);
  Register(*b, "engine-b", "engine-a", ea);
  ASSERT_TRUE(WaitLink(*a, eb.uuid, Connected));
  ASSERT_TRUE(WaitLink(*b, ea.uuid, Connected));
  ASSERT_TRUE(a->Enqueue(EngineUnregistered{"engine-a"}));
  ASSERT_TRUE(WaitLink(*b, ea.uuid, [&](const LinkInfo& l) {
    return Connected(l) && l.outbound && l.acksReceived >= 1;
  }));
  EXPECT_TRUE(WaitLink(*a, eb.uuid, [](const LinkInfo& l) {
    return Connected(l) && !l.outbound && l.relations == 0;
  }));
}

TEST(RasLinks, ADegradedRuntimeSaysSoInHelloAndInHeartbeats) {
  auto a = StartCore("a");
  auto b = StartCore("b");
  auto c = StartCore("c");
  b->AddDegraded(kDegradedForTest);
  Register(*a, "engine-a", "engine-b", b->Endpoint());
  ASSERT_TRUE(WaitLink(*a, b->Endpoint().uuid,
                       [](const LinkInfo& l) { return Connected(l) && l.peerDegraded; }));
  // A runtime that degrades after the handshake reports it in its next heartbeat.
  Register(*a, "engine-a", "engine-c", c->Endpoint());
  ASSERT_TRUE(WaitLink(*a, c->Endpoint().uuid,
                       [](const LinkInfo& l) { return Connected(l) && !l.peerDegraded; }));
  c->AddDegraded(kDegradedForTest);
  EXPECT_TRUE(WaitLink(*a, c->Endpoint().uuid, [](const LinkInfo& l) { return l.peerDegraded; }));
}

TEST(RasLinks, TheNewerOfTwoConnectionsAPeerOpenedWins) {
  auto core = StartCore("n");
  RasEndpoint ec = core->Endpoint();
  FakePeer fake(UuidBeside(ec.uuid, false), "fake-token");
  int first = fake.Connect(ec.port);
  ASSERT_TRUE(fake.Send(first, 1, fake.RequestTo(ec)));
  ASSERT_TRUE(fake.Recv(first, 2000).has_value());
  // The fake gave up on its first connection without closing it, and opens another.
  int second = fake.Connect(ec.port);
  ASSERT_TRUE(fake.Send(second, 1, fake.RequestTo(ec)));
  std::optional<proto::Frame> reply = fake.Recv(second, 2000);
  ASSERT_TRUE(reply.has_value());
  EXPECT_EQ(std::get<proto::Hello>(reply->message).status, proto::HelloStatus::kOk);
  EXPECT_TRUE(FakePeer::WaitClosed(first, 2000));
}

TEST(RasLinks, HeartbeatsAreAnsweredAtOnceAndSentOnSchedule) {
  auto core = StartCore("h");
  RasEndpoint ec = core->Endpoint();
  FakePeer fake(UuidBeside(ec.uuid, true), "fake-token");
  int fd = fake.Connect(ec.port);
  ASSERT_TRUE(fake.Send(fd, 1, fake.RequestTo(ec)));
  std::optional<proto::Frame> reply = fake.Recv(fd, 2000);
  ASSERT_TRUE(reply.has_value());
  ASSERT_EQ(std::get<proto::Hello>(reply->message).status, proto::HelloStatus::kOk);

  uint64_t seq = 2;
  int heartbeatsFromCore = 0;
  for (int i = 0; i < 5; ++i) {
    uint64_t sent = MonoNowNs();
    ASSERT_TRUE(fake.Send(fd, seq++, proto::Heartbeat{sent, 0}));
    for (;;) {
      std::optional<proto::Frame> f = fake.Recv(fd, 1000);
      ASSERT_TRUE(f.has_value());
      if (std::holds_alternative<proto::Heartbeat>(f->message)) {
        ++heartbeatsFromCore;
        // Answer the core's own heartbeats, so it can measure the link too.
        ASSERT_TRUE(fake.Send(fd, seq++,
                              MakeAck(std::get<proto::Heartbeat>(f->message), MonoNowNs(),
                                      MonoNowNs(), WallNowNs())));
        continue;
      }
      ASSERT_TRUE(std::holds_alternative<proto::HeartbeatAck>(f->message));
      const auto& ack = std::get<proto::HeartbeatAck>(f->message);
      EXPECT_EQ(ack.echoSendMonoNs, sent);
      EXPECT_LT(ack.holdNs, 20000000u);           // held for well under 20 ms
      EXPECT_LT(MonoNowNs() - sent, 100000000u);  // answered within 100 ms
      EXPECT_LE(std::llabs(ack.sendWallNs - WallNowNs()), 1000000000ll);
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(60));
  }
  EXPECT_GE(heartbeatsFromCore, 3);  // every 50 ms
  EXPECT_TRUE(WaitLink(*core, fake.identity.uuid,
                       [](const LinkInfo& l) { return l.hasTiming && l.heartbeatsReceived >= 5; }));
}

// The peer's clock can move while the link is down, so a reconnect starts its timing over, and
// a link that is down reports no timing.
TEST(RasLinks, AReconnectStartsItsTimingOver) {
  constexpr int64_t kSkewNs = 50000000;  // the fake's wall clock moves 50 ms while it's down
  auto core = StartCore("t");
  FakePeer fake(UuidBeside(core->Endpoint().uuid, false), "fake-token");
  const RuntimeUuid peer = fake.identity.uuid;
  Register(*core, "engine-t", "engine-fake", fake.Endpoint());

  // Accepts the core's connection and answers its heartbeats `delay` late, with the fake's wall
  // clock `skewNs` ahead, until `done` holds for the core's view of the link. A connection that
  // goes quiet, one the core already gave up on, is dropped for the next.
  auto serve = [&](int64_t skewNs, std::chrono::milliseconds delay,
                   const std::function<bool(const LinkInfo&)>& done) {
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (std::chrono::steady_clock::now() < deadline) {
      int fd = fake.Accept(1000);
      if (fd < 0 || !fake.Recv(fd, 1000) ||
          !fake.Send(fd, 1, fake.Reply(proto::HelloStatus::kOk))) {
        continue;
      }
      uint64_t seq = 2;
      auto quietUntil = std::chrono::steady_clock::now() + std::chrono::seconds(1);
      while (std::chrono::steady_clock::now() < std::min(deadline, quietUntil)) {
        std::optional<proto::Frame> f = fake.Recv(fd, 20);
        if (f && std::holds_alternative<proto::Heartbeat>(f->message)) {
          std::this_thread::sleep_for(delay);
          fake.Send(fd, seq++,
                    MakeAck(std::get<proto::Heartbeat>(f->message), MonoNowNs(), MonoNowNs(),
                            WallNowNs() + skewNs));
          quietUntil = std::chrono::steady_clock::now() + std::chrono::seconds(1);
        }
        std::optional<LinkInfo> l = Link(*core, peer);
        if (l && done(*l)) return fd;
      }
    }
    return -1;
  };

  // Prompt ACKs that fill the timing window with tight bounds.
  int first = serve(0, std::chrono::milliseconds(0), [](const LinkInfo& l) {
    return Connected(l) && l.hasTiming && l.acksReceived >= 2 * HeartbeatTracker::kWindow;
  });
  ASSERT_GE(first, 0);
  LinkInfo before = *Link(*core, peer);
  EXPECT_LE(std::llabs(before.offsetNs), before.offsetBoundNs);
  shutdown(first, SHUT_RDWR);  // the link goes down, and the core reconnects at once
  ASSERT_TRUE(WaitLink(*core, peer, [](const LinkInfo& l) { return !Connected(l); }));
  EXPECT_FALSE(Link(*core, peer)->hasTiming);

  // Every offset the reconnected link reports comes from the new connection, 50 ms ahead. Its
  // ACKs come 2 ms late, so any sample left from before, with its tighter bound, would win.
  int fresh = 0, stale = 0;
  int second = serve(kSkewNs, std::chrono::milliseconds(2), [&](const LinkInfo& l) {
    if (!Connected(l) || !l.hasTiming) return false;
    if (std::llabs(l.offsetNs - kSkewNs) <= l.offsetBoundNs) {
      ++fresh;
    } else {
      ++stale;
    }
    return fresh >= 5;
  });
  ASSERT_GE(second, 0);
  EXPECT_EQ(stale, 0);
}
