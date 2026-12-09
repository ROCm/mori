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

// What local copies of remote ranged reads cost and buy, on two in-process
// nodes and one in-process master (RDMA over the NIC's loopback).  One JSON
// line per run.
//
//   --scenario=capacity   two nodes, keys written to each in turn, node A
//                         re-reading recent keys and some older ones whole:
//                         how many distinct keys the two pools keep, and how
//                         many reads find nothing.
//   --scenario=tp_whole   eight threads on A read the same remote keys whole
//                         at once (vLLM, TP-replicated KV): pulls per key.
//   --scenario=tp_partial eight threads on A read the same remote keys a
//                         layer group at a time (sglang's layer-wise reader):
//                         bytes on the wire per key.
//
//   --mode=none|whole_only|whole_and_partial   cache_remote_range_fetches of node A
//   --single_flight=0|1         remote_single_flight of node A

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "umbp/distributed/config.h"
#include "umbp/distributed/master/master_client.h"
#include "umbp/distributed/master/master_server.h"
#include "umbp/distributed/peer/backend/medium_backend.h"
#include "umbp/distributed/pool_client.h"

using namespace mori::umbp;

namespace {

struct Args {
  std::string scenario = "capacity";
  std::string mode = "whole_and_partial";
  bool single_flight = true;
  size_t page = 64 * 1024;
  size_t object_pages = 16;      // 1 MiB objects
  size_t capacity_objects = 64;  // per node, capacity scenario
  size_t steps = 400;
  size_t window = 8;
  double old_read_p = 0.3;
  size_t keys = 256;  // tp scenarios
  size_t batch = 16;
  size_t threads = 8;
  size_t groups = 8;
  unsigned seed = 7;

  size_t ObjectBytes() const { return page * object_pages; }
};

bool Flag(const std::string& arg, const char* name, std::string* out) {
  const std::string prefix = std::string("--") + name + "=";
  if (arg.rfind(prefix, 0) != 0) return false;
  *out = arg.substr(prefix.size());
  return true;
}

Args Parse(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    std::string v;
    if (Flag(arg, "scenario", &v)) a.scenario = v;
    if (Flag(arg, "mode", &v)) a.mode = v;
    if (Flag(arg, "single_flight", &v)) a.single_flight = v != "0";
    if (Flag(arg, "capacity_objects", &v)) a.capacity_objects = std::stoul(v);
    if (Flag(arg, "steps", &v)) a.steps = std::stoul(v);
    if (Flag(arg, "window", &v)) a.window = std::stoul(v);
    if (Flag(arg, "old_read_p", &v)) a.old_read_p = std::stod(v);
    if (Flag(arg, "keys", &v)) a.keys = std::stoul(v);
    if (Flag(arg, "batch", &v)) a.batch = std::stoul(v);
    if (Flag(arg, "threads", &v)) a.threads = std::stoul(v);
    if (Flag(arg, "groups", &v)) a.groups = std::stoul(v);
    if (Flag(arg, "object_pages", &v)) a.object_pages = std::stoul(v);
    if (Flag(arg, "seed", &v)) a.seed = static_cast<unsigned>(std::stoul(v));
  }
  return a;
}

CacheRemoteRangeFetches ParseMode(const std::string& mode) {
  CacheRemoteRangeFetches out = CacheRemoteRangeFetches::kWholeAndPartial;
  if (!ParseCacheRemoteRangeFetches(mode, &out)) {
    std::fprintf(stderr, "unknown --mode=%s\n", mode.c_str());
    std::exit(2);
  }
  return out;
}

class Cluster {
 public:
  explicit Cluster(const Args& args) : args_(args) {
    MasterServerConfig cfg;
    cfg.listen_address = "0.0.0.0:0";
    cfg.registry_config.heartbeat_ttl = std::chrono::seconds(30);
    master_ = std::make_unique<MasterServer>(std::move(cfg));
    thread_ = std::thread([this] { master_->Run(); });
    for (int i = 0; i < 200 && master_->GetBoundPort() == 0; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    address_ = "localhost:" + std::to_string(master_->GetBoundPort());
  }

  ~Cluster() {
    for (auto& node : nodes_) node->client->Shutdown();
    nodes_.clear();
    master_->Shutdown();
    thread_.join();
  }

  PoolClient* Add(const std::string& id, size_t capacity_bytes, CacheRemoteRangeFetches mode,
                  bool single_flight, double evict_high, double evict_low) {
    auto node = std::make_unique<Node>();
    const size_t scratch = args_.ObjectBytes() * args_.threads;
    node->get.resize(scratch);
    node->put.resize(scratch);
    PoolClientConfig cfg;
    cfg.master_config.node_id = id;
    cfg.master_config.node_address = "127.0.0.1";
    cfg.master_config.master_address = address_;
    cfg.io_engine.host = "0.0.0.0";
    cfg.io_engine.port = 0;
    cfg.auto_peer_service_port = true;
    cfg.dram_page_size = args_.page;
    cfg.staging_buffer_size = 1024;
    cfg.dram.buffer_sizes = {capacity_bytes};
    cfg.ranged_get_scratch = {
        {node->get.data(), node->get.size(), /*numa_node=*/-1, /*shards=*/args_.threads}};
    cfg.ranged_put_scratch = {{node->put.data(), node->put.size(), -1, args_.threads}};
    cfg.cache_remote_fetches = false;
    cfg.cache_remote_range_fetches = mode;
    cfg.remote_single_flight = single_flight;
    cfg.local_evict_high_watermark = evict_high;
    cfg.local_evict_low_watermark = evict_low;
    node->client = std::make_unique<PoolClient>(std::move(cfg));
    if (!node->client->Init()) {
      std::fprintf(stderr, "Init failed for %s\n", id.c_str());
      std::exit(1);
    }
    node->client->RegisterMemory(node->get.data(), node->get.size());
    node->client->RegisterMemory(node->put.data(), node->put.size());
    nodes_.push_back(std::move(node));
    return nodes_.back()->client.get();
  }

 private:
  struct Node {
    std::vector<char> get, put;
    std::unique_ptr<PoolClient> client;
  };
  const Args& args_;
  std::unique_ptr<MasterServer> master_;
  std::thread thread_;
  std::string address_;
  std::vector<std::unique_ptr<Node>> nodes_;
};

// An object `node` holds for itself, committed straight into its medium.
bool PutOn(PoolClient* node, const std::string& key, const std::vector<char>& bytes) {
  auto* backend = node->Backends().Get(TierType::DRAM);
  auto alloc = backend->BatchAllocate({AllocateRequest{key, bytes.size()}}).front();
  if (alloc.outcome != AllocateOutcome::kSuccessAllocated) return false;
  size_t done = 0;
  for (const auto& page : alloc.pages) {
    TransferRef buf = backend->BufferRef(page.buffer_index);
    const size_t n = std::min<size_t>(alloc.page_size, bytes.size() - done);
    std::memcpy(static_cast<char*>(buf.host_ptr) + page.page_index * alloc.page_size,
                bytes.data() + done, n);
    done += n;
  }
  return backend->BatchCommit({CommitRequest{alloc.slot_id, key}}).front().success;
}

std::vector<char> Object(size_t bytes, size_t id) {
  std::vector<char> out(bytes);
  for (size_t i = 0; i < bytes; i += 512) out[i] = static_cast<char>((id * 131 + i) & 0xff);
  return out;
}

std::string Key(const char* prefix, size_t i) { return std::string(prefix) + std::to_string(i); }

// Reads `keys` whole into `out` in one call; true per key that came back.
std::vector<bool> ReadWhole(PoolClient* node, const std::vector<std::string>& keys,
                            size_t object_bytes, std::vector<std::vector<char>>* out) {
  out->resize(keys.size());
  std::vector<std::vector<void*>> ptrs;
  std::vector<std::vector<size_t>> sizes, offsets;
  for (auto& buf : *out) {
    buf.resize(object_bytes);
    ptrs.push_back({buf.data()});
    sizes.push_back({object_bytes});
    offsets.push_back({0});
  }
  return node->BatchGetRanges(keys, ptrs, sizes, offsets);
}

size_t CountHeld(PoolClient* node, const std::vector<std::string>& keys) {
  size_t n = 0;
  for (bool held : node->Backends().Get(TierType::DRAM)->BatchContains(keys)) n += held ? 1 : 0;
  return n;
}

void PrintStats(const char* prefix, PoolClient* node) {
  const RangedReadActivity r = node->RangedReadStats();
  const SingleFlightActivity s = node->RemoteSingleFlightStats();
  std::printf(
      "%s\"remote_whole\":%llu,\"remote_whole_bytes\":%llu,\"remote_partial\":%llu,"
      "\"remote_partial_bytes\":%llu,\"copied\":%llu,\"prefetch_queued\":%llu,"
      "\"prefetch_pulled\":%llu,\"prefetch_pulled_bytes\":%llu,\"sf_lead\":%llu,"
      "\"sf_joined\":%llu,\"sf_local\":%llu,\"sf_refetched\":%llu",
      prefix, (unsigned long long)r.remote_whole, (unsigned long long)r.remote_whole_bytes,
      (unsigned long long)r.remote_partial, (unsigned long long)r.remote_partial_bytes,
      (unsigned long long)(r.copied_from_slot + r.copied_from_arena),
      (unsigned long long)r.prefetch_queued, (unsigned long long)r.prefetch_pulled,
      (unsigned long long)r.prefetch_pulled_bytes, (unsigned long long)s.lead,
      (unsigned long long)s.joined, (unsigned long long)s.served_local,
      (unsigned long long)s.refetched);
}

int Capacity(const Args& a) {
  Cluster cluster(a);
  const size_t capacity = a.capacity_objects * a.ObjectBytes();
  PoolClient* reader = cluster.Add("bench-a", capacity, ParseMode(a.mode), a.single_flight,
                                   /*evict_high=*/0.85, /*evict_low=*/0.75);
  PoolClient* other =
      cluster.Add("bench-b", capacity, CacheRemoteRangeFetches::kNone, a.single_flight, 0.85, 0.75);
  std::mt19937 rng(a.seed);
  std::vector<std::string> keys;
  size_t reads = 0, misses = 0, put_failures = 0;
  std::vector<std::vector<char>> out;
  const auto start = std::chrono::steady_clock::now();
  for (size_t t = 0; t < a.steps; ++t) {
    keys.push_back(Key("cap-", t));
    PoolClient* owner = (t % 2 == 0) ? reader : other;
    // A full pool refuses the put until local eviction frees room; an engine
    // retries its stores the same way.
    bool stored = false;
    for (int attempt = 0;
         attempt < 200 && !(stored = PutOn(owner, keys.back(), Object(a.ObjectBytes(), t)));
         ++attempt) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    if (!stored) ++put_failures;
    owner->Master().FlushHeartbeat();
    // The reader's next request: the recent keys it just used, and now and
    // then one it used long ago.
    std::vector<std::string> batch;
    for (size_t r = 1; r <= a.window && r <= t; ++r) batch.push_back(keys[t - r]);
    if (t > a.window && std::uniform_real_distribution<double>(0, 1)(rng) < a.old_read_p) {
      batch.push_back(keys[std::uniform_int_distribution<size_t>(0, t - a.window - 1)(rng)]);
    }
    if (batch.empty()) continue;
    const auto got = ReadWhole(reader, batch, a.ObjectBytes(), &out);
    reads += batch.size();
    for (bool ok : got) misses += ok ? 0 : 1;
    // Let local eviction keep pace with the writes, as it does between steps
    // of a real engine.
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(500));
  const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  const auto on_a = reader->Backends().Get(TierType::DRAM)->BatchContains(keys);
  const auto on_b = other->Backends().Get(TierType::DRAM)->BatchContains(keys);
  size_t unique = 0, both = 0, a_count = 0, b_count = 0;
  for (size_t i = 0; i < keys.size(); ++i) {
    unique += (on_a[i] || on_b[i]) ? 1 : 0;
    both += (on_a[i] && on_b[i]) ? 1 : 0;
    a_count += on_a[i] ? 1 : 0;
    b_count += on_b[i] ? 1 : 0;
  }
  std::printf(
      "{\"scenario\":\"capacity\",\"mode\":\"%s\",\"capacity_objects\":%zu,\"steps\":%zu,"
      "\"reads\":%zu,\"misses\":%zu,\"put_failures\":%zu,\"unique_resident\":%zu,"
      "\"duplicates\":%zu,\"resident_a\":%zu,\"resident_b\":%zu,\"seconds\":%.2f,",
      a.mode.c_str(), a.capacity_objects, a.steps, reads, misses, put_failures, unique, both,
      a_count, b_count, seconds);
  PrintStats("", reader);
  std::printf("}\n");
  return 0;
}

int Tp(const Args& a, bool partial) {
  Cluster cluster(a);
  const size_t big = (a.keys + 8) * a.ObjectBytes();
  PoolClient* reader = cluster.Add("bench-a", big, ParseMode(a.mode), a.single_flight, 0.99, 0.98);
  PoolClient* holder =
      cluster.Add("bench-b", big, CacheRemoteRangeFetches::kNone, true, 0.99, 0.98);
  std::vector<std::string> keys;
  for (size_t k = 0; k < a.keys; ++k) {
    keys.push_back(Key(partial ? "tpp-" : "tpw-", k));
    PutOn(holder, keys.back(), Object(a.ObjectBytes(), k));
  }
  holder->Master().FlushHeartbeat();
  reader->Master().FlushHeartbeat();
  for (int i = 0; i < 500 && !reader->Exists(keys.back()); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }

  const size_t object = a.ObjectBytes();
  const size_t slice = object / a.groups;
  std::atomic<size_t> failures{0};
  const auto start = std::chrono::steady_clock::now();
  for (size_t first = 0; first < keys.size(); first += a.batch) {
    const std::vector<std::string> batch(keys.begin() + first,
                                         keys.begin() + std::min(keys.size(), first + a.batch));
    std::atomic<size_t> ready{0};
    std::vector<std::thread> ranks;
    for (size_t r = 0; r < a.threads; ++r) {
      ranks.emplace_back([&] {
        std::vector<std::vector<char>> out(batch.size(), std::vector<char>(object));
        ready.fetch_add(1);
        while (ready.load() < a.threads) std::this_thread::yield();
        if (!partial) {
          for (bool ok : ReadWhole(reader, batch, object, &out)) failures += ok ? 0 : 1;
          return;
        }
        // One call per layer group over every key of the batch.
        for (size_t g = 0; g < a.groups; ++g) {
          std::vector<std::vector<void*>> ptrs;
          std::vector<std::vector<size_t>> sizes, offsets;
          for (auto& buf : out) {
            ptrs.push_back({buf.data() + g * slice});
            sizes.push_back({slice});
            offsets.push_back({g * slice});
          }
          for (bool ok : reader->BatchGetRanges(batch, ptrs, sizes, offsets)) {
            failures += ok ? 0 : 1;
          }
        }
      });
    }
    for (auto& rank : ranks) rank.join();
  }
  const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  std::this_thread::sleep_for(std::chrono::milliseconds(500));
  std::printf(
      "{\"scenario\":\"%s\",\"mode\":\"%s\",\"single_flight\":%d,\"keys\":%zu,\"threads\":%zu,"
      "\"object_bytes\":%zu,\"failures\":%zu,\"resident_copies\":%zu,\"seconds\":%.3f,",
      partial ? "tp_partial" : "tp_whole", a.mode.c_str(), a.single_flight ? 1 : 0, a.keys,
      a.threads, object, failures.load(), CountHeld(reader, keys), seconds);
  PrintStats("", reader);
  std::printf("}\n");
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  const Args args = Parse(argc, argv);
  if (args.scenario == "capacity") return Capacity(args);
  if (args.scenario == "tp_whole") return Tp(args, /*partial=*/false);
  if (args.scenario == "tp_partial") return Tp(args, /*partial=*/true);
  std::fprintf(stderr, "unknown --scenario=%s\n", args.scenario.c_str());
  return 2;
}
