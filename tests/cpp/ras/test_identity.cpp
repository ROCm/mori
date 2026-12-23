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
#include <arpa/inet.h>
#include <gtest/gtest.h>
#include <sys/stat.h>

#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <vector>

#include "mori/application/transport/rdma/gid_rank.hpp"
#include "src/ras/identity.hpp"
#include "src/ras/protocol.hpp"

using namespace mori::ras;
using mori::application::GidType;

namespace {

// A scratch sysfs tree, removed when the fixture goes away. The test host may have no RDMA
// NIC, so the inventory is read from here.
class FixtureTree {
 public:
  FixtureTree() {
    char tmpl[] = "/tmp/mori_ras_identity_XXXXXX";
    root_ = mkdtemp(tmpl);
  }
  ~FixtureTree() { std::filesystem::remove_all(root_); }
  const std::string& Root() const { return root_; }

  void Write(const std::string& rel, const std::string& content) {
    std::filesystem::path path = root_ + "/" + rel;
    std::filesystem::create_directories(path.parent_path());
    std::ofstream(path) << content;
  }
  // One RDMA port with GIDs given as {index, gid, type, ndev}.
  struct Gid {
    int index;
    std::string gid;
    std::string type;
    std::string ndev;
  };
  void Port(const std::string& dev, int port, const std::string& linkLayer,
            const std::vector<Gid>& gids) {
    std::string base = "sys/class/infiniband/" + dev + "/ports/" + std::to_string(port) + "/";
    Write(base + "link_layer", linkLayer + "\n");
    Write(base + "state", "4: ACTIVE\n");
    for (const Gid& g : gids) {
      Write(base + "gids/" + std::to_string(g.index), g.gid + "\n");
      Write(base + "gid_attrs/types/" + std::to_string(g.index), g.type + "\n");
      Write(base + "gid_attrs/ndevs/" + std::to_string(g.index), g.ndev + "\n");
    }
  }

 private:
  std::string root_;
};

TopologySources FixtureSources(const FixtureTree& t) {
  TopologySources s;
  s.sysRoot = t.Root() + "/sys";
  s.prefixLength = [](const std::string& netdev, const std::string& address) {
    if (netdev == "enp9s0" && address == "10.3.0.7") return 24;
    if (netdev == "enp10s0" && address == "fd00:4::7") return 64;
    if (netdev == "enp15s0" && address == "169.254.10.9") return 16;
    return -1;
  };
  return s;
}

void BuildNics(FixtureTree& t) {
  const std::string zero = "0000:0000:0000:0000:0000:0000:0000:0000";
  t.Port("ionic_0", 1, "Ethernet",
         {{0, "fe80:0000:0000:0000:0262:0bff:fe12:3456", "IB/RoCE v1", "enp9s0"},
          {1, "fe80:0000:0000:0000:0262:0bff:fe12:3456", "RoCE v2", "enp9s0"},
          {2, "0000:0000:0000:0000:0000:ffff:0a03:0007", "IB/RoCE v1", "enp9s0"},
          {3, "0000:0000:0000:0000:0000:ffff:0a03:0007", "RoCE v2", "enp9s0"},
          {4, zero, "RoCE v2", "enp9s0"}});
  t.Port("ionic_1", 1, "Ethernet",
         {{0, "fe80:0000:0000:0000:0262:0bff:fe12:3457", "RoCE v2", "enp10s0"},
          {1, "fd00:0004:0000:0000:0000:0000:0000:0007", "RoCE v2", "enp10s0"}});
  t.Port("mlx5_0", 1, "InfiniBand", {{0, "fe80:0000:0000:0000:0002:c903:00ab:cdef", "", ""}});
}

const NicAttachment* FindNic(const std::vector<NicAttachment>& nics, const std::string& dev) {
  for (const auto& n : nics) {
    if (n.device == dev) return &n;
  }
  return nullptr;
}

}  // namespace

TEST(RasIdentity, ParsesTheStartTimeAfterTheLastParenthesis) {
  // The comm field holds spaces and parentheses; parsing must start after the last ')'.
  std::string stat = "4242 (my (odd) proc) S 1 4242 4242 0 -1 4194560 100 0 0 0 1 2 0 0 20 0 3 0 ";
  stat += "987654321 1000000 100 18446744073709551615 0 0 0 0 0 0 0 0 0 17 5 0 0 0 0 0";
  EXPECT_EQ(StartTimeFromStat(stat), 987654321u);
  EXPECT_EQ(StartTimeFromStat("4242 (short) S 1 2 3"), 0u);
  EXPECT_EQ(StartTimeFromStat(""), 0u);
}

TEST(RasIdentity, ParsesThePidNamespaceInode) {
  EXPECT_EQ(InodeFromNsLink("pid:[4026532111]"), 4026532111u);
  EXPECT_EQ(InodeFromNsLink("net:[4026532111]"), 0u);
  EXPECT_EQ(InodeFromNsLink(""), 0u);
}

TEST(RasIdentity, ReadsTheLiveProcess) {
  ProcessFacts f = ReadProcessFacts();
  struct stat ns{};
  ASSERT_EQ(stat("/proc/self/ns/pid", &ns), 0);
  EXPECT_EQ(f.pidNamespace, ns.st_ino);
  EXPECT_NE(f.startTimeTicks, 0u);
  EXPECT_EQ(f.bootId.size(), 36u);
}

TEST(RasIdentity, CollectsTheEngineFieldsAndProcessFacts) {
  RuntimeUuid uuid{0x1234, 0x8000000000005678ull};
  RasProcessId id = CollectIdentity("node-1", "host-1", "10.0.0.1", 77, uuid);
  EXPECT_EQ(id.uuid, uuid);
  EXPECT_EQ(id.nodeId, "node-1");
  EXPECT_EQ(id.hostname, "host-1");
  EXPECT_EQ(id.host, "10.0.0.1");
  EXPECT_EQ(id.pid, 77);
  ProcessFacts f = ReadProcessFacts();
  EXPECT_EQ(id.startTimeTicks, f.startTimeTicks);
  EXPECT_EQ(id.pidNamespace, f.pidNamespace);
  EXPECT_EQ(id.bootId, f.bootId);
  EXPECT_TRUE(id.labels.empty());
}

TEST(RasIdentity, ReadsRoceAndInfinibandPorts) {
  FixtureTree t;
  BuildNics(t);
  std::vector<NicAttachment> nics = ReadNicInventory(FixtureSources(t));
  ASSERT_EQ(nics.size(), 3u);

  const NicAttachment* v4 = FindNic(nics, "ionic_0");
  ASSERT_NE(v4, nullptr);
  EXPECT_EQ(v4->port, 1u);
  EXPECT_EQ(v4->address, "10.3.0.7");  // the RoCEv2 IPv4-mapped GID, not the link-local one
  EXPECT_EQ(v4->netdev, "enp9s0");
  EXPECT_EQ(v4->rail, "10.3.0.0/24");

  const NicAttachment* v6 = FindNic(nics, "ionic_1");
  ASSERT_NE(v6, nullptr);
  EXPECT_EQ(v6->address, "fd00:4::7");  // the global RoCEv2 GID, skipping fe80::
  EXPECT_EQ(v6->netdev, "enp10s0");
  EXPECT_EQ(v6->rail, "fd00:4::/64");

  const NicAttachment* ib = FindNic(nics, "mlx5_0");
  ASSERT_NE(ib, nullptr);
  EXPECT_EQ(ib->address, "fe80::2:c903:ab:cdef");
  EXPECT_EQ(ib->rail, "");  // an InfiniBand subnet prefix says nothing about rails
}

TEST(RasIdentity, FiltersNicsLikeMoriRdmaDevices) {
  FixtureTree t;
  BuildNics(t);
  TopologySources s = FixtureSources(t);
  s.rdmaDevices = "ionic_1";
  std::vector<NicAttachment> only = ReadNicInventory(s);
  ASSERT_EQ(only.size(), 1u);
  EXPECT_EQ(only[0].device, "ionic_1");

  s.rdmaDevices = "^ionic_1, mlx5_0";
  std::vector<NicAttachment> rest = ReadNicInventory(s);
  ASSERT_EQ(rest.size(), 1u);
  EXPECT_EQ(rest[0].device, "ionic_0");

  s.rdmaDevices = "no_such_device";
  EXPECT_TRUE(ReadNicInventory(s).empty());
  s.sysRoot = t.Root() + "/missing";
  s.rdmaDevices.clear();
  EXPECT_TRUE(ReadNicInventory(s).empty());
}

// The rank RAS shares with MORI-IO's AutoSelectGidIndex.
TEST(RasIdentity, RanksGidsTheWayMoriIoPicksThem) {
  auto gid = [](const char* text) {
    std::array<uint8_t, 16> g{};
    EXPECT_EQ(inet_pton(AF_INET6, text, g.data()), 1) << text;
    return g;
  };
  auto score = [](const std::array<uint8_t, 16>& g, GidType type, int index) {
    return mori::application::ScoreGid(g.data(), type, index);
  };
  auto v4 = gid("::ffff:10.3.0.7"), v6 = gid("fd00:4::7"), ll = gid("fe80::1"), zero = gid("::");
  // The type first, then IPv4 over global IPv6 over link-local, then the lower index.
  EXPECT_GT(score(v4, GidType::kRoceV2, 3), score(v6, GidType::kRoceV2, 1));
  EXPECT_GT(score(v6, GidType::kRoceV2, 1), score(ll, GidType::kRoceV2, 0));
  EXPECT_GT(score(ll, GidType::kRoceV2, 9), score(v4, GidType::kRoceV1, 0));
  EXPECT_GT(score(v4, GidType::kRoceV1, 9), score(v4, GidType::kIb, 0));
  EXPECT_GT(score(v4, GidType::kRoceV2, 2), score(v4, GidType::kRoceV2, 3));
  EXPECT_EQ(score(zero, GidType::kRoceV2, 0), INT_MIN);

  EXPECT_EQ(mori::application::ParseSysfsGidType("RoCE v2"), GidType::kRoceV2);
  EXPECT_EQ(mori::application::ParseSysfsGidType("IB/RoCE v1"), GidType::kRoceV1);
  EXPECT_EQ(mori::application::ParseSysfsGidType("IB"), GidType::kIb);
  EXPECT_FALSE(mori::application::ParseSysfsGidType("").has_value());
}

TEST(RasIdentity, ReportsTheGidMoriIoUses) {
  FixtureTree t;
  BuildNics(t);
  const std::string zero = "0000:0000:0000:0000:0000:0000:0000:0000";
  // Only link-local GIDs: MORI-IO falls back to the RoCE v2 one, which names no rail.
  t.Port("ionic_2", 1, "Ethernet",
         {{0, "fe80:0000:0000:0000:0262:0bff:fe12:3458", "RoCE v2", "enp11s0"},
          {1, "fe80:0000:0000:0000:0262:0bff:fe12:3458", "IB/RoCE v1", "enp11s0"}});
  // Only RoCE v1.
  t.Port("ionic_3", 1, "Ethernet",
         {{0, "0000:0000:0000:0000:0000:ffff:0a09:0007", "IB/RoCE v1", "enp12s0"}});
  // Nothing but zeros: MORI-IO's fallback, entry 0, has no address to report.
  t.Port("ionic_4", 1, "Ethernet", {{0, zero, "RoCE v2", "enp13s0"}});
  // A tie between an IPv4 GID at 150 and a global IPv6 one at 50 goes to the lower index, as
  // AutoSelectGidIndex scans; in name order "150" would come first.
  t.Port("ionic_5", 1, "Ethernet",
         {{150, "0000:0000:0000:0000:0000:ffff:0a05:0007", "RoCE v2", "enp14s0"},
          {50, "fd00:0005:0000:0000:0000:0000:0000:0007", "RoCE v2", "enp14s0"}});
  // An IPv4 link-local address ranks as IPv4, but every such link shares 169.254.0.0/16.
  t.Port("ionic_6", 1, "Ethernet",
         {{0, "0000:0000:0000:0000:0000:ffff:a9fe:0a09", "RoCE v2", "enp15s0"}});
  // InfiniBand prefers a GID with a global subnet prefix over the default fe80 one.
  t.Port("mlx5_1", 1, "InfiniBand",
         {{0, "fe80:0000:0000:0000:0002:c903:00ab:cdf0", "", ""},
          {1, "fec0:0000:0000:0007:0002:c903:00ab:cdf0", "", ""}});
  TopologySources s = FixtureSources(t);
  std::vector<NicAttachment> nics = ReadNicInventory(s);

  EXPECT_EQ(FindNic(nics, "ionic_2")->address, "fe80::262:bff:fe12:3458");
  EXPECT_EQ(FindNic(nics, "ionic_2")->netdev, "enp11s0");
  EXPECT_EQ(FindNic(nics, "ionic_2")->rail, "");
  EXPECT_EQ(FindNic(nics, "ionic_3")->address, "10.9.0.7");
  EXPECT_EQ(FindNic(nics, "ionic_3")->netdev, "enp12s0");
  EXPECT_EQ(FindNic(nics, "ionic_4")->address, "");
  EXPECT_EQ(FindNic(nics, "ionic_5")->address, "fd00:5::7");
  EXPECT_EQ(FindNic(nics, "ionic_6")->address, "169.254.10.9");
  EXPECT_EQ(FindNic(nics, "ionic_6")->netdev, "enp15s0");
  EXPECT_EQ(FindNic(nics, "ionic_6")->rail, "");
  EXPECT_EQ(FindNic(nics, "mlx5_1")->address, "fec0::7:2:c903:ab:cdf0");
  EXPECT_EQ(FindNic(nics, "mlx5_1")->rail, "");

  // MORI_IB_GID_INDEX picks the entry outright, even a link-local one, as it does for MORI-IO.
  s.gidIndex = 1;
  nics = ReadNicInventory(s);
  const NicAttachment* chosen = FindNic(nics, "ionic_0");
  EXPECT_EQ(chosen->address, "fe80::262:bff:fe12:3456");
  EXPECT_EQ(chosen->netdev, "enp9s0");
  EXPECT_EQ(chosen->rail, "");
  EXPECT_EQ(FindNic(nics, "ionic_1")->address, "fd00:4::7");
  // An index the port doesn't have leaves MORI-IO with no GID there, and RAS with no address.
  EXPECT_EQ(FindNic(nics, "ionic_3")->address, "");

  // It is for RoCE only. MORI-IO addresses InfiniBand by LID, so those ports keep their own GID,
  // even one that doesn't have the entry.
  s.gidIndex = 3;
  nics = ReadNicInventory(s);
  EXPECT_EQ(FindNic(nics, "ionic_0")->address, "10.3.0.7");
  EXPECT_EQ(FindNic(nics, "mlx5_0")->address, "fe80::2:c903:ab:cdef");
  EXPECT_EQ(FindNic(nics, "mlx5_1")->address, "fec0::7:2:c903:ab:cdf0");
}

TEST(RasIdentity, AppliesTheTopologyFile) {
  Topology topo;
  topo.nics = {{"ionic_0", 1, "enp9s0", "10.3.0.7", "10.3.0.0/24", "", ""},
               {"ionic_1", 1, "enp10s0", "fd00:4::7", "fd00:4::/64", "", ""},
               {"mlx5_0", 1, "", "fe80::1", "", "", ""}};
  const std::string file =
      "# written by the job prolog\n"
      "rack = r12\n"
      "leaf=leaf-r12-a\n"
      "rail.enp9s0=rail-3\n"
      "rail.mlx5_0=ib-plane-0\n"
      "this line is not key=value? it is, but the key is unknown\n"
      "garbage without an equals sign\n"
      "\n"
      "lldp.enp9s0.via=LLDP\n"
      "lldp.enp9s0.chassis.name=sw-r12-a\n"
      "lldp.enp9s0.port.descr=Ethernet7 to host\n"
      "lldp.enp9s0.port.ifname=Ethernet7\n"
      "lldp.enp10s0.chassis.name=sw-r12-b\n"
      "lldp.enp10s0.port.mac=00:11:22:33:44:55\n"
      "lldp.enp11s0.chassis.name=not-a-rdma-port\n";
  ApplyTopologyFile(file, &topo);
  EXPECT_EQ(topo.rack, "r12");
  EXPECT_EQ(topo.leaf, "leaf-r12-a");
  EXPECT_EQ(topo.nics[0].rail, "rail-3");
  EXPECT_EQ(topo.nics[0].switchName, "sw-r12-a");
  EXPECT_EQ(topo.nics[0].switchPort, "Ethernet7");  // port.ifname beats port.descr
  EXPECT_EQ(topo.nics[1].rail, "fd00:4::/64");
  EXPECT_EQ(topo.nics[1].switchName, "sw-r12-b");
  EXPECT_EQ(topo.nics[1].switchPort, "00:11:22:33:44:55");
  EXPECT_EQ(topo.nics[2].rail, "ib-plane-0");
  EXPECT_EQ(topo.source, "file,lldp");
}

// lldpcli prints a record per neighbor, each starting with `via`, and one interface can have
// several neighbors. A switch from one and a port from another is a cable that doesn't exist.
TEST(RasIdentity, TakesTheSwitchAndPortFromOneLldpNeighbor) {
  auto attachment = [](const std::string& lldp) {
    Topology topo;
    topo.nics = {{"ionic_0", 1, "eth0", "10.3.0.7", "10.3.0.0/24", "", ""}};
    ApplyTopologyFile(lldp, &topo);
    return topo.nics[0].switchName + "|" + topo.nics[0].switchPort + "|" + topo.source;
  };
  auto neighbor = [](int rid, const std::string& name, const std::string& port) {
    std::string r = "lldp.eth0.via=LLDP\nlldp.eth0.rid=" + std::to_string(rid) + "\n";
    r += "lldp.eth0.age=0 day, 00:00:20\nlldp.eth0.chassis.mac=00:11:22:33:44:55\n";
    if (!name.empty()) r += "lldp.eth0.chassis.name=" + name + "\n";
    return r + port;
  };
  const std::string one =
      neighbor(1, "SW1", "lldp.eth0.port.mac=00:11:22:33:44:01\nlldp.eth0.port.descr=Ethernet1\n");
  const std::string two = neighbor(2, "SW2", "lldp.eth0.port.ifname=Ethernet2\n");

  EXPECT_EQ(attachment(one), "SW1|Ethernet1|lldp");  // the best port name in the record
  EXPECT_EQ(attachment(two), "SW2|Ethernet2|lldp");
  // Two neighbors: which one the cable leads to is unknown, in either order.
  EXPECT_EQ(attachment(one + two), "||");
  EXPECT_EQ(attachment(two + one), "||");
  // The same neighbor twice, as when a prolog appends the output again.
  EXPECT_EQ(attachment(one + one), "SW1|Ethernet1|lldp");
  // A neighbor that sends no name must not lend its port to the one that does.
  EXPECT_EQ(attachment(neighbor(3, "", "lldp.eth0.port.ifname=swp9\n") + one), "||");
  // Lines written by hand may leave `via` out: a key that repeats starts the next neighbor.
  const std::string byHand = "lldp.eth0.chassis.name=SW1\nlldp.eth0.port.ifname=Ethernet1\n";
  EXPECT_EQ(attachment(byHand), "SW1|Ethernet1|lldp");
  EXPECT_EQ(attachment(byHand + "lldp.eth0.chassis.name=SW2\n"
                                "lldp.eth0.port.ifname=Ethernet2\n"),
            "||");
  // Another interface's neighbors change nothing here.
  EXPECT_EQ(attachment(one + "lldp.eth0.100.via=LLDP\nlldp.eth0.100.chassis.name=SW3\n"),
            "SW1|Ethernet1|lldp");
}

TEST(RasIdentity, TakesTheLeafFromSlurmUnlessTheFileNamesOne) {
  Topology topo;
  ApplySlurmTopology("spine1.leaf7.node12", "switch.switch.node", &topo);
  EXPECT_EQ(topo.leaf, "leaf7");
  EXPECT_EQ(topo.source, "slurm");

  Topology fromFile;
  ApplyTopologyFile("leaf=leaf-from-file\n", &fromFile);
  ApplySlurmTopology("spine1.leaf7.node12", "switch.switch.node", &fromFile);
  EXPECT_EQ(fromFile.leaf, "leaf-from-file");
  EXPECT_EQ(fromFile.source, "file");

  Topology mismatched;
  ApplySlurmTopology("leaf7.node12", "switch.switch.node", &mismatched);
  EXPECT_EQ(mismatched.leaf, "");
  ApplySlurmTopology("", "", &mismatched);
  EXPECT_EQ(mismatched.source, "");
}

TEST(RasIdentity, CollectsEveryTopologySource) {
  FixtureTree t;
  BuildNics(t);
  t.Write("topology", "rack=r1\nlldp.enp9s0.chassis.name=sw1\nlldp.enp9s0.port.local=7\n");
  TopologySources s = FixtureSources(t);
  s.topologyFile = t.Root() + "/topology";
  s.slurmTopologyAddr = "s0.l3.n1";
  s.slurmTopologyPattern = "switch.switch.node";

  std::string problem;
  Topology topo = CollectTopology(s, &problem);
  EXPECT_EQ(problem, "");
  EXPECT_EQ(topo.rack, "r1");
  EXPECT_EQ(topo.leaf, "l3");
  EXPECT_EQ(topo.nics.size(), 3u);
  EXPECT_EQ(FindNic(topo.nics, "ionic_0")->switchName, "sw1");
  EXPECT_EQ(FindNic(topo.nics, "ionic_0")->switchPort, "7");
  EXPECT_EQ(topo.source, "sysfs,file,lldp,slurm");

  // A named topology file that can't be used is skipped, and the problem says why.
  s.topologyFile = t.Root() + "/does-not-exist";
  Topology noFile = CollectTopology(s, &problem);
  EXPECT_EQ(problem, "MORI_RAS_TOPOLOGY_FILE=" + s.topologyFile + " can't be read");
  EXPECT_EQ(noFile.rack, "");
  EXPECT_EQ(noFile.source, "sysfs,slurm");

  t.Write("huge", "rack=r2\n" + std::string(64 * 1024, '#'));
  s.topologyFile = t.Root() + "/huge";
  problem.clear();
  Topology huge = CollectTopology(s, &problem);
  EXPECT_EQ(problem, "MORI_RAS_TOPOLOGY_FILE=" + s.topologyFile + " is over 64 KiB");
  EXPECT_EQ(huge.rack, "");

  // Exactly 64 KiB is still a topology file.
  std::string atLimit = "rack=r3\n#";
  atLimit += std::string(64 * 1024 - atLimit.size(), '#');
  t.Write("at-limit", atLimit);
  s.topologyFile = t.Root() + "/at-limit";
  problem.clear();
  EXPECT_EQ(CollectTopology(s, &problem).rack, "r3");
  EXPECT_EQ(problem, "");
}

// Labels that SetLabels accepts must always fit in a HELLO, so a topology file may use only the
// room the largest labels leave. Grows the file across that limit, a byte at a time at the end.
TEST(RasIdentity, AnyTopologyLeavesRoomForAnyLabelsInAHello) {
  FixtureTree t;
  std::vector<std::string> netdevs;
  for (size_t i = 0; i < proto::kMaxNics; ++i) {
    // As long as the kernel allows, with an address that has no zeros to elide.
    std::string device = "ionic_" + std::to_string(i) + "_", netdev = "eth" + std::to_string(i);
    device.resize(63, 'd');
    netdev.resize(15, 'e');
    t.Port(device, 1, "Ethernet",
           {{0, "fd00:1111:2222:3333:4444:5555:6666:7777", "RoCE v2", netdev}});
    netdevs.push_back(netdev);
  }
  // Every other field as large as a HELLO can carry it.
  const std::string longest(proto::kMaxIdentityString, 's');
  proto::Hello hello;
  hello.token.assign(proto::kMaxTokenBytes, 't');
  hello.expectedPeer = RuntimeUuid{~0ull, ~0ull};
  hello.identity = CollectIdentity(longest, longest, longest, INT32_MAX, hello.expectedPeer);
  hello.identity.bootId = longest;
  for (size_t i = 0; i < proto::kMaxLabels; ++i) {
    std::string key = std::to_string(i) + "_";
    key.resize(proto::kMaxLabelKey, 'k');
    hello.identity.labels[key].assign(proto::kMaxLabelValue, 'v');
  }
  ASSERT_TRUE(ValidLabels(hello.identity.labels));

  TopologySources s;
  s.sysRoot = t.Root() + "/sys";
  s.topologyFile = t.Root() + "/topology";
  size_t largest = 0;
  // Sends a HELLO whose topology file has rail, switch, and port names of `width` bytes and a
  // rack of `rack`. True if the file was used and the HELLO decodes to what was sent. A file
  // that is skipped must say so, and leave a HELLO that decodes too.
  auto usedAndSent = [&](size_t width, size_t rack) {
    const std::string name(width, 'n');
    std::string file = "rack=" + std::string(rack, 'r') + "\n";
    for (const std::string& dev : netdevs) {
      file += "rail." + dev + "=" + name + "\n";
      file += "lldp." + dev + ".chassis.name=" + name + "\n";
      file += "lldp." + dev + ".port.ifname=" + name + "\n";
    }
    t.Write("topology", file);
    std::string problem;
    hello.identity.topology = CollectTopology(s, &problem);
    EXPECT_EQ(hello.identity.topology.nics.size(), proto::kMaxNics);
    bool used = hello.identity.topology.rack.size() == rack;
    EXPECT_EQ(used, problem.empty()) << problem;

    std::vector<uint8_t> frame = proto::EncodeFrame(proto::LinkHeader(1, 1, 1), hello);
    size_t payload = frame.size() - proto::kHeaderSize;
    proto::Frame decoded;
    proto::DecodeStatus status = proto::DecodeFrame(frame.data(), frame.size(), {1, 1}, &decoded);
    EXPECT_EQ(status, proto::DecodeStatus::kOk)
        << proto::ToString(status) << ": a " << file.size() << "-byte topology file and a "
        << payload << "-byte payload";
    if (status != proto::DecodeStatus::kOk) return false;
    EXPECT_TRUE(std::get<proto::Hello>(decoded.message) == hello);
    largest = std::max(largest, payload);
    return used;
  };
  size_t width = 200;
  ASSERT_TRUE(usedAndSent(width, 1));
  while (width < proto::kMaxIdentityString && usedAndSent(width + 1, 1)) ++width;
  // A byte more of width is 192 bytes of topology, so a longer rack finds the exact limit.
  size_t rack = 1;
  while (rack < proto::kMaxIdentityString && usedAndSent(width, rack + 1)) ++rack;
  EXPECT_LT(rack, proto::kMaxIdentityString) << "no file was too large";
  EXPECT_GT(largest, proto::kMaxPayload - 1024) << "the limit wastes room";
}

TEST(RasIdentity, RuntimeUuidsAreRandomVersion4) {
  std::set<std::pair<uint64_t, uint64_t>> seen;
  for (int i = 0; i < 1000; ++i) {
    RuntimeUuid u = NewRuntimeUuid();
    EXPECT_EQ((u.hi >> 12) & 0xf, 4u);  // version 4
    EXPECT_EQ(u.lo >> 62, 2u);          // RFC 4122 variant
    EXPECT_NE(u.lo, 0u);
    EXPECT_TRUE(seen.insert({u.hi, u.lo}).second);
  }
  RuntimeUuid u{0x0123456789abcdefull, 0x8edcba9876543210ull};
  EXPECT_EQ(u.ToString(), "01234567-89ab-cdef-8edc-ba9876543210");
}

TEST(RasIdentity, TokensAre128RandomBits) {
  std::set<std::string> seen;
  for (int i = 0; i < 1000; ++i) {
    std::string tok = NewToken();
    ASSERT_EQ(tok.size(), 32u);
    EXPECT_EQ(tok.find_first_not_of("0123456789abcdef"), std::string::npos);
    EXPECT_TRUE(seen.insert(tok).second);
  }
}

TEST(RasIdentity, LabelLimitsMatchWhatPeersAccept) {
  EXPECT_TRUE(ValidLabels({}));
  EXPECT_TRUE(ValidLabels({{"role", "prefill"}}));
  Labels many;
  for (size_t i = 0; i < proto::kMaxLabels; ++i) many["k" + std::to_string(i)] = "v";
  EXPECT_TRUE(ValidLabels(many));
  many["one-more"] = "v";
  EXPECT_FALSE(ValidLabels(many));
  EXPECT_FALSE(ValidLabels({{std::string(proto::kMaxLabelKey + 1, 'k'), "v"}}));
  EXPECT_FALSE(ValidLabels({{"k", std::string(proto::kMaxLabelValue + 1, 'v')}}));
  EXPECT_FALSE(ValidLabels({{"", "v"}}));
}
