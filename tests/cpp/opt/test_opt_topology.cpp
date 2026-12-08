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

// libmori_opt's topology on the host: the snapshot's canonical form and fingerprint,
// group views built from member records, and agreement over an in-process channel
// whose members run on their own threads.

#include <gtest/gtest.h>

#include <condition_variable>
#include <cstring>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "mori/opt/topology/agreement.hpp"
#include "mori/opt/topology/group_view.hpp"
#include "mori/opt/topology/snapshot.hpp"

using namespace mori::opt;

namespace {

LocalSnapshot Host(const std::string& id) {
  LocalSnapshot s;
  s.hostId = id;
  s.gpus = {{3, "0000:05:00.0", 0}, {5, "0000:15:00.0", 0}, {2, "0000:75:00.0", 1}};
  s.nics = {{"rdma1", "0000:16:00.0", 0, 400}, {"rdma0", "0000:06:00.0", 0, 400}};
  return s;
}

// `nodes` hosts of `perNode` ranks, every rank with its own NIC unless `nicsPerNode`
// is smaller, when consecutive ranks share one.
std::vector<MemberRecord> Group(int nodes, int perNode, int nicsPerNode, uint64_t planning = 7) {
  std::vector<MemberRecord> members;
  for (int node = 0; node < nodes; ++node) {
    const LocalSnapshot s = Host("host" + std::to_string(node));
    for (int local = 0; local < perNode; ++local) {
      MemberRecord m;
      m.host = HostKey(s.hostId);
      m.snapshot = Fingerprint(s);
      m.planning = planning;
      m.kfdNode = 2 + local;
      m.lsaStart = node * perNode;
      m.lsaSize = perNode;
      EXPECT_TRUE(SetNic(&m, "rdma" + std::to_string(local * nicsPerNode / perNode)));
      members.push_back(m);
    }
  }
  return members;
}

}  // namespace

TEST(OptSnapshot, CanonicalFormIgnoresDiscoveryOrder) {
  LocalSnapshot a = Host("h");
  LocalSnapshot b = a;
  std::swap(b.gpus[0], b.gpus[2]);
  std::swap(b.nics[0], b.nics[1]);
  EXPECT_EQ(CanonicalForm(a), CanonicalForm(b));
  EXPECT_EQ(Fingerprint(a), Fingerprint(b));
  EXPECT_EQ(CanonicalForm(a),
            "mori-opt-snapshot-v1\nhost h\n"
            "gpu 2 0000:75:00.0 1\ngpu 3 0000:05:00.0 0\ngpu 5 0000:15:00.0 0\n"
            "nic rdma0 0000:06:00.0 0 400000\nnic rdma1 0000:16:00.0 0 400000\n");
}

TEST(OptSnapshot, EveryFieldReachesTheFingerprint) {
  const LocalSnapshot base = Host("h");
  std::set<uint64_t> prints{Fingerprint(base)};
  auto vary = [&](auto mutate) {
    LocalSnapshot s = base;
    mutate(s);
    prints.insert(Fingerprint(s));
  };
  vary([](LocalSnapshot& s) { s.hostId = "h2"; });
  vary([](LocalSnapshot& s) { s.gpus[1].kfdNode = 9; });
  vary([](LocalSnapshot& s) { s.gpus[1].pciBdf = "0000:16:00.0"; });
  vary([](LocalSnapshot& s) { s.gpus[1].numa = 1; });
  vary([](LocalSnapshot& s) { s.gpus.pop_back(); });
  vary([](LocalSnapshot& s) { s.nics[0].name = "rdma7"; });
  vary([](LocalSnapshot& s) { s.nics[0].gbps = 200; });
  vary([](LocalSnapshot& s) { s.nics.clear(); });
  EXPECT_EQ(prints.size(), 9u);
}

TEST(OptGroupView, TwoNodesWithANicPerRank) {
  GroupView v;
  ASSERT_TRUE(BuildGroupView(Group(2, 4, 4), &v).ok());
  EXPECT_EQ(v.size, 8);
  ASSERT_EQ(v.lsaDomains.size(), 2u);
  EXPECT_EQ(v.lsaDomains[1].start, 4);
  EXPECT_EQ(v.lsaDomains[1].size, 4);
  EXPECT_EQ(v.ranksPerDomain, 4);
  // The same NIC name on two hosts is two NICs.
  EXPECT_EQ(v.nicOfRank, (std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7}));
  EXPECT_EQ(v.planning, 7u);
  EXPECT_EQ(v.snapshots.size(), 8u);
}

TEST(OptGroupView, RanksSharingANicShareAnId) {
  GroupView v;
  ASSERT_TRUE(BuildGroupView(Group(2, 4, 2), &v).ok());
  EXPECT_EQ(v.nicOfRank, (std::vector<int>{0, 0, 1, 1, 2, 2, 3, 3}));
}

TEST(OptGroupView, ARankWithoutANicLeavesTheMapEmpty) {
  std::vector<MemberRecord> members = Group(1, 4, 4);
  SetNic(&members[2], "");
  GroupView v;
  ASSERT_TRUE(BuildGroupView(members, &v).ok());
  EXPECT_TRUE(v.nicOfRank.empty());
}

TEST(OptGroupView, UnequalDomainsHaveNoRanksPerDomain) {
  std::vector<MemberRecord> members = Group(1, 8, 8);
  for (int r = 0; r < 8; ++r) {
    members[r].lsaStart = r < 3 ? 0 : 3;
    members[r].lsaSize = r < 3 ? 3 : 5;
  }
  GroupView v;
  ASSERT_TRUE(BuildGroupView(members, &v).ok());
  ASSERT_EQ(v.lsaDomains.size(), 2u);
  EXPECT_EQ(v.ranksPerDomain, 0);
}

TEST(OptGroupView, ContradictionsNameTheirRanks) {
  GroupView v;
  std::vector<MemberRecord> members = Group(2, 4, 4);
  members[5].planning = 8;
  Status s = BuildGroupView(members, &v);
  EXPECT_EQ(s.code, StatusCode::kInvalidArgument);
  EXPECT_NE(s.message.find("ranks 0 and 5 differ in their planning inputs"), std::string::npos)
      << s.message;
  // A caller names what its digest covers.
  s = BuildGroupView(members, &v, "attach settings");
  EXPECT_NE(s.message.find("ranks 0 and 5 differ in their attach settings"), std::string::npos)
      << s.message;

  members = Group(2, 4, 4);
  members[6].lsaStart = 0;  // claims the first node's domain
  s = BuildGroupView(members, &v);
  EXPECT_NE(s.message.find("rank 6 reports the LSA domain [0, 4), which does not hold it"),
            std::string::npos)
      << s.message;

  members = Group(2, 4, 4);
  for (int r : {4, 5}) members[r].lsaSize = 2;  // a node that splits in two for some
  s = BuildGroupView(members, &v);
  EXPECT_NE(s.message.find("ranks 6 and 4 disagree on their LSA domain: [4, 8) and [4, 6)"),
            std::string::npos)
      << s.message;

  EXPECT_FALSE(BuildGroupView({}, &v).ok());
}

TEST(OptGroupView, FingerprintCoversTheView) {
  GroupView a, b;
  ASSERT_TRUE(BuildGroupView(Group(2, 4, 4), &a).ok());
  ASSERT_TRUE(BuildGroupView(Group(2, 4, 4), &b).ok());
  EXPECT_EQ(a.fingerprint, b.fingerprint);
  std::set<uint64_t> prints{a.fingerprint};
  auto vary = [&](std::vector<MemberRecord> members) {
    GroupView v;
    ASSERT_TRUE(BuildGroupView(members, &v).ok());
    prints.insert(v.fingerprint);
  };
  vary(Group(2, 4, 2));     // NIC sharing
  vary(Group(4, 2, 2));     // domains
  vary(Group(2, 4, 4, 9));  // planning
  std::vector<MemberRecord> m = Group(2, 4, 4);
  m[3].snapshot ^= 1;  // one rank's snapshot
  vary(m);
  EXPECT_EQ(prints.size(), 5u);
}

TEST(OptGroupView, NicNamesMustFit) {
  MemberRecord m;
  EXPECT_TRUE(SetNic(&m, std::string(63, 'n')));
  EXPECT_FALSE(SetNic(&m, std::string(64, 'n')));
}

namespace {

// Members on their own threads, gathering through shared memory.
class LocalGroup {
 public:
  explicit LocalGroup(int size) : size_(size), slots_(size) {}

  class Channel final : public AgreementChannel {
   public:
    Channel(LocalGroup* g, int rank) : g_(g), rank_(rank) {}
    int Rank() const override { return rank_; }
    int Size() const override { return g_->size_; }
    Status AllGather(const void* mine, size_t bytes, void* all) override {
      if (g_->failRank_ == rank_) return Status::Unavailable("injected transport failure");
      std::unique_lock<std::mutex> lock(g_->mu_);
      g_->slots_[rank_].assign(static_cast<const char*>(mine),
                               static_cast<const char*>(mine) + bytes);
      Wait(lock);
      for (int r = 0; r < g_->size_; ++r) {
        std::memcpy(static_cast<char*>(all) + r * bytes, g_->slots_[r].data(), bytes);
      }
      Wait(lock);  // nobody refills a slot before everyone has read it
      return Status::Ok();
    }

   private:
    void Wait(std::unique_lock<std::mutex>& lock) {
      const int generation = g_->generation_;
      if (++g_->arrived_ == g_->size_) {
        g_->arrived_ = 0;
        ++g_->generation_;
        g_->cv_.notify_all();
      } else {
        g_->cv_.wait(lock, [&] { return g_->generation_ != generation; });
      }
    }
    LocalGroup* g_;
    int rank_;
  };

  // Runs AgreeOnGroupView on every member at once.
  std::vector<Status> Agree(const std::vector<MemberRecord>& records, std::vector<GroupView>* views,
                            int failRank = -1) {
    failRank_ = failRank;
    std::vector<Status> status(size_);
    views->assign(size_, GroupView{});
    std::vector<std::thread> threads;
    for (int r = 0; r < size_; ++r) {
      threads.emplace_back([&, r] {
        Channel ch(this, r);
        status[r] = AgreeOnGroupView(ch, records[r], &(*views)[r]);
      });
    }
    for (auto& t : threads) t.join();
    return status;
  }

 private:
  int size_;
  int failRank_ = -1;
  std::mutex mu_;
  std::condition_variable cv_;
  std::vector<std::vector<char>> slots_;
  int arrived_ = 0;
  int generation_ = 0;
};

}  // namespace

TEST(OptAgreement, EveryMemberBuildsTheSameView) {
  LocalGroup group(8);
  std::vector<GroupView> views;
  const std::vector<Status> status = group.Agree(Group(2, 4, 4), &views);
  for (int r = 0; r < 8; ++r) {
    ASSERT_TRUE(status[r].ok()) << r << ": " << status[r].message;
    EXPECT_EQ(views[r].fingerprint, views[0].fingerprint);
    EXPECT_EQ(views[r].nicOfRank, views[0].nicOfRank);
  }
  EXPECT_EQ(views[0].ranksPerDomain, 4);
}

TEST(OptAgreement, AnInjectedMismatchFailsEveryMemberAlike) {
  LocalGroup group(8);
  std::vector<GroupView> views;
  // One rank's snapshot sees its node split in two: its LSA domain disagrees with its
  // neighbours'.
  std::vector<MemberRecord> records = Group(2, 4, 4);
  records[5].lsaStart = 4;
  records[5].lsaSize = 2;
  std::vector<Status> status = group.Agree(records, &views);
  for (int r = 0; r < 8; ++r) {
    EXPECT_EQ(status[r].code, StatusCode::kInvalidArgument) << r;
    EXPECT_EQ(status[r].message, status[0].message) << r;
  }
  EXPECT_NE(status[0].message.find("disagree on their LSA domain"), std::string::npos)
      << status[0].message;
  // And one rank attaching with another configuration.
  records = Group(2, 4, 4);
  records[2].planning = 99;
  status = group.Agree(records, &views);
  for (int r = 0; r < 8; ++r) EXPECT_EQ(status[r].message, status[0].message) << r;
  EXPECT_NE(status[0].message.find("ranks 0 and 2 differ in their planning inputs"),
            std::string::npos)
      << status[0].message;
}

TEST(OptAgreement, ATransportFailureIsUnavailable) {
  LocalGroup group(1);
  std::vector<GroupView> views;
  const std::vector<Status> status = group.Agree(Group(1, 1, 1), &views, /*failRank=*/0);
  EXPECT_EQ(status[0].code, StatusCode::kUnavailable);
}
