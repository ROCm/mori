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
// The LSA-team grouping rule (src/cco/cco_lsa_grouping.hpp); host only.

#include <gtest/gtest.h>

#include <cstring>
#include <vector>

#include "cco_lsa_grouping.hpp"

using namespace mori::cco;

namespace {

constexpr unsigned char kPpodA = 0x27, kPpodB = 0x51;

CcoLsaKey Fabric(int host, int vpod, unsigned char ppod = kPpodA) {
  CcoLsaKey k{};
  k.mode = CCO_LSA_FABRIC;
  k.vpodId = vpod;
  k.ppodId[0] = ppod;
  k.hostLead = host;
  k.ualinkPresent = 1;
  return k;
}

CcoLsaKey NotReady(int host, bool ualink = true) {
  CcoLsaKey k{};
  k.mode = CCO_LSA_HOST;
  k.hostLead = host;
  k.ualinkPresent = ualink;
  return k;
}

CcoLsaKey Disabled(int host) {
  CcoLsaKey k = NotReady(host);
  k.fabricDisabled = 1;
  return k;
}

CcoLsaKey Manual(int host, int vpod) {
  CcoLsaKey k{};
  k.mode = CCO_LSA_MANUAL;
  k.vpodId = vpod;
  k.hostLead = host;
  return k;
}

// The hosts' ranks in rank order. Each key's hostLead must be the first rank of its host.
std::vector<CcoLsaKey> Hosts(std::vector<std::vector<CcoLsaKey>> perHost) {
  std::vector<CcoLsaKey> keys;
  for (auto& h : perHost) keys.insert(keys.end(), h.begin(), h.end());
  return keys;
}

}  // namespace

TEST(CcoLsaGrouping, OneVpodAcrossHostsIsOneTeam) {
  auto keys = Hosts({{Fabric(0, 2), Fabric(0, 2), Fabric(0, 2), Fabric(0, 2)},
                     {Fabric(4, 2), Fabric(4, 2), Fabric(4, 2), Fabric(4, 2)}});
  auto d = CcoDecideLsaGrouping(keys);
  EXPECT_EQ(d.grouping, CcoLsaGrouping::kVpod);
  EXPECT_TRUE(d.spansHosts);
  EXPECT_TRUE(d.notReady.empty());
}

TEST(CcoLsaGrouping, LinkDownInsideAVpodThatSpansHostsFails) {
  auto keys = Hosts({{Fabric(0, 2), Fabric(0, 2), Fabric(0, 2), Fabric(0, 2)},
                     {NotReady(4), Fabric(4, 2), Fabric(4, 2), Fabric(4, 2)}});
  auto d = CcoDecideLsaGrouping(keys);
  EXPECT_EQ(d.grouping, CcoLsaGrouping::kBrokenVpod);
  EXPECT_EQ(d.notReady, std::vector<int>{4});
  EXPECT_EQ(d.fabricCnt, 7);
  EXPECT_EQ(keys[d.vpodRank].vpodId, 2);
}

TEST(CcoLsaGrouping, HostOutsideTheVpodFallsBackToHostTeams) {
  // A tray rebooted out of its vPOD (UALink present, not ready), or one with no UALink at all:
  // no vPOD joins two hosts, so each host is a team and RDMA connects them.
  for (bool ualink : {true, false}) {
    auto keys = Hosts(
        {{Fabric(0, 2), Fabric(0, 2), Fabric(0, 2), Fabric(0, 2)},
         {NotReady(4, ualink), NotReady(4, ualink), NotReady(4, ualink), NotReady(4, ualink)}});
    auto d = CcoDecideLsaGrouping(keys);
    EXPECT_EQ(d.grouping, CcoLsaGrouping::kHost) << "ualink " << ualink;
    EXPECT_EQ(d.notReady, (std::vector<int>{4, 5, 6, 7}));
  }
}

TEST(CcoLsaGrouping, ReadyHostsInDifferentVpodsGroupByVpod) {
  auto keys = Hosts({{Fabric(0, 2), Fabric(0, 2)}, {Fabric(2, 3), Fabric(2, 3)}});
  EXPECT_EQ(CcoDecideLsaGrouping(keys).grouping, CcoLsaGrouping::kVpod);
}

TEST(CcoLsaGrouping, PartialFabricInDifferentVpodsFallsBack) {
  // Ready ranks on both hosts, but no vPOD (or ppod) is shared across them.
  auto byVpod = Hosts({{Fabric(0, 2), NotReady(0)}, {Fabric(2, 3), Fabric(2, 3)}});
  EXPECT_EQ(CcoDecideLsaGrouping(byVpod).grouping, CcoLsaGrouping::kHost);
  auto byPpod =
      Hosts({{Fabric(0, 2, kPpodA), NotReady(0)}, {Fabric(2, 2, kPpodB), Fabric(2, 2, kPpodB)}});
  EXPECT_EQ(CcoDecideLsaGrouping(byPpod).grouping, CcoLsaGrouping::kHost);
}

TEST(CcoLsaGrouping, ThreeHostsWithOneOffTheFabricFallBack) {
  // vPOD 2 joins hosts 0 and 2; host 4 has no UALink, or is out of the vPOD.
  for (bool ualink : {false, true}) {
    auto keys = Hosts({{Fabric(0, 2), Fabric(0, 2)},
                       {Fabric(2, 2), Fabric(2, 2)},
                       {NotReady(4, ualink), NotReady(4, ualink)}});
    auto d = CcoDecideLsaGrouping(keys);
    EXPECT_EQ(d.grouping, CcoLsaGrouping::kHost) << "ualink " << ualink;
    EXPECT_EQ(d.notReady, (std::vector<int>{4, 5}));
  }
}

TEST(CcoLsaGrouping, ThreeHostsLinkDownInsideTheVpodFails) {
  // Only the rank on a host of the vPOD is reported, not host 4, which has no UALink.
  auto keys = Hosts({{Fabric(0, 2), NotReady(0)},
                     {Fabric(2, 2), Fabric(2, 2)},
                     {NotReady(4, false), NotReady(4, false)}});
  auto d = CcoDecideLsaGrouping(keys);
  EXPECT_EQ(d.grouping, CcoLsaGrouping::kBrokenVpod);
  EXPECT_EQ(d.notReady, std::vector<int>{1});
  EXPECT_EQ(d.vpodRank, 0);
}

TEST(CcoLsaGrouping, FourHostsTwoVpods) {
  // vPOD 2 = hosts 0 and 2, healthy; vPOD 3 = hosts 4 and 6.
  auto hostOut = Hosts({{Fabric(0, 2), Fabric(0, 2)},
                        {Fabric(2, 2), Fabric(2, 2)},
                        {Fabric(4, 3), Fabric(4, 3)},
                        {NotReady(6), NotReady(6)}});
  EXPECT_EQ(CcoDecideLsaGrouping(hostOut).grouping, CcoLsaGrouping::kHost);

  auto linkDown = Hosts({{Fabric(0, 2), Fabric(0, 2)},
                         {Fabric(2, 2), Fabric(2, 2)},
                         {Fabric(4, 3), Fabric(4, 3)},
                         {Fabric(6, 3), NotReady(6)}});
  auto d = CcoDecideLsaGrouping(linkDown);
  EXPECT_EQ(d.grouping, CcoLsaGrouping::kBrokenVpod);
  EXPECT_EQ(d.notReady, std::vector<int>{7});
  EXPECT_EQ(linkDown[d.vpodRank].vpodId, 3);
}

TEST(CcoLsaGrouping, SingleHostWithALinkDownUsesHostLsa) {
  auto keys = Hosts({{NotReady(0), Fabric(0, 2), Fabric(0, 2), Fabric(0, 2)}});
  auto d = CcoDecideLsaGrouping(keys);
  EXPECT_EQ(d.grouping, CcoLsaGrouping::kHost);
  EXPECT_FALSE(d.spansHosts);
  EXPECT_EQ(d.notReady, std::vector<int>{0});
}

TEST(CcoLsaGrouping, FabricDisableOnAnyRankUsesHostLsa) {
  auto keys = Hosts({{Fabric(0, 2), Fabric(0, 2)}, {Disabled(2), Fabric(2, 2)}});
  auto d = CcoDecideLsaGrouping(keys);
  EXPECT_EQ(d.grouping, CcoLsaGrouping::kHost);
  EXPECT_EQ(d.disabledCnt, 1);
}

TEST(CcoLsaGrouping, NoFabricAnywhereUsesHostLsa) {
  auto keys =
      Hosts({{NotReady(0, false), NotReady(0, false)}, {NotReady(2, false), NotReady(2, false)}});
  auto d = CcoDecideLsaGrouping(keys);
  EXPECT_EQ(d.grouping, CcoLsaGrouping::kHost);
  EXPECT_TRUE(d.notReady.empty());
  EXPECT_EQ(d.ualinkCnt, 0);
}

TEST(CcoLsaGrouping, ManualVpodIsAllOrNone) {
  auto all = Hosts({{Manual(0, 1), Manual(0, 1)}, {Manual(2, 1), Manual(2, 1)}});
  EXPECT_EQ(CcoDecideLsaGrouping(all).grouping, CcoLsaGrouping::kVpod);
  auto some = Hosts({{Manual(0, 1), Manual(0, 1)}, {Fabric(2, 1), Fabric(2, 1)}});
  EXPECT_EQ(CcoDecideLsaGrouping(some).grouping, CcoLsaGrouping::kManualPartial);
}

TEST(CcoLsaGrouping, NamesAndRankList) {
  CcoLsaKey k = Fabric(0, 2);
  k.ppodId[1] = 0xec;
  EXPECT_EQ(CcoLsaKeyName(k), "ppod 27ec0000... vpod 2");
  EXPECT_EQ(CcoLsaKeyName(Manual(0, 3)), "manual vPOD 3");
  std::vector<CcoLsaKey> keys(10, NotReady(0));
  for (auto& key : keys) {
    std::strcpy(key.host, "h");
    std::strcpy(key.bdf, "0001:01:00.0");
    std::strcpy(key.ualink, "UALoE/down");
  }
  EXPECT_EQ(CcoLsaRankList(keys, {4}), "rank 4 (h GPU 0001:01:00.0: UALoE/down)");
  std::vector<int> nine{0, 1, 2, 3, 4, 5, 6, 7, 8};
  auto list = CcoLsaRankList(keys, nine);
  EXPECT_NE(list.find("rank 7 ("), std::string::npos);
  EXPECT_EQ(list.find("rank 8 ("), std::string::npos);
  EXPECT_EQ(list.substr(list.size() - 5), ", ...");
}
