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
#include <unistd.h>

#include <atomic>
#include <cstdlib>
#include <string>

#include "mori/utils/mori_log.hpp"
#include "umbp/distributed/distributed_client.h"
#include "umbp/standalone/standalone_process_client.h"
#include "umbp/umbp_client.h"

namespace mori::umbp {

namespace {

// Identity for a client that will never register with anyone.  It still has to
// be unique and stable within the process, because it is what a route result is
// compared against to decide "this key is mine" -- and, more practically,
// because it is the string every log line from this client carries.  Several
// clients per process is the normal case (one per rank), hence the counter.
std::string EmbeddedNodeId() {
  static std::atomic<uint64_t> counter{0};
  char host[256] = {0};
  if (gethostname(host, sizeof(host) - 1) != 0) host[0] = '\0';
  const std::string hostname = host[0] != '\0' ? host : "localhost";
  return "embedded-" + hostname + "-" + std::to_string(static_cast<long>(getpid())) + "-" +
         std::to_string(counter.fetch_add(1, std::memory_order_relaxed));
}

// A small default reduces wasted space for embedded values that occupy a whole page.
uint64_t EmbeddedPageSize() {
  // Use 64 KiB pages to limit wasted space when the caller has supplied no object size.
  constexpr uint64_t kDefault = 64ULL * 1024;
  const char* raw = std::getenv("UMBP_EMBEDDED_DRAM_PAGE_SIZE");
  if (raw == nullptr || raw[0] == '\0') return kDefault;
  char* end = nullptr;
  const unsigned long long parsed = std::strtoull(raw, &end, 10);
  if (end == raw || parsed == 0) {
    MORI_UMBP_WARN("[UMBP] ignoring UMBP_EMBEDDED_DRAM_PAGE_SIZE='{}' (not a positive integer)",
                   raw);
    return kDefault;
  }
  return static_cast<uint64_t>(parsed);
}

// Oversized pages can leave the pool empty and make every put fail with NO_SPACE.
uint64_t FitPageSizeToPool(uint64_t requested, uint64_t capacity_bytes) {
  constexpr uint64_t kMinPages = 8;  // a pool that holds fewer is not a cache
  constexpr uint64_t kMinPageSize = 4096;
  if (capacity_bytes == 0 || requested <= capacity_bytes / kMinPages) return requested;

  uint64_t fitted = kMinPageSize;
  while (fitted * 2 <= capacity_bytes / kMinPages) fitted *= 2;
  if (fitted >= requested) return requested;
  MORI_UMBP_WARN(
      "[UMBP] embedded page size {} KiB does not fit a {} MiB pool; using {} KiB "
      "so the pool holds at least {} pages. Size the pool for the page (or set "
      "UMBP_EMBEDDED_DRAM_PAGE_SIZE) to choose deliberately.",
      requested / 1024, capacity_bytes / (1024 * 1024), fitted / 1024, kMinPages);
  return fitted;
}

}  // namespace

UMBPConfig WithEmbeddedDefaults(const UMBPConfig& config) {
  // A standalone deployment is a different client entirely -- the pool lives in
  // the server process -- so there is nothing here to fill in for it.
  if (config.standalone_process.has_value()) return config;

  const bool synthesized = !config.distributed.has_value();
  UMBPConfig out = config;
  UMBPDistributedConfig dist = synthesized ? UMBPDistributedConfig{} : config.distributed.value();
  if (!dist.master_config.master_address.empty()) return config;

  if (dist.master_config.node_id.empty()) dist.master_config.node_id = EmbeddedNodeId();
  // Non-empty because Validate() requires it.  Nothing reads it: it is only
  // ever used to build the peer address this client would advertise, and with
  // no master it advertises nothing.
  if (dist.master_config.node_address.empty()) dist.master_config.node_address = "127.0.0.1";
  dist.master_config.auto_heartbeat = false;

  // Only for a pool no peer shares, though: peers in one tier must agree on
  // page_size (see UMBPDistributedConfig::dram_page_size), and a value derived
  // from THIS node's capacity would disagree with a peer sized differently, so
  // an agreed size must survive untouched.  peer_service_port == 0 means no
  // gRPC peer service is bound, hence no peers to disagree with.
  // A shared page_size is explicit and stays unchanged. A policy defines its
  // own capacities, so fitting to config.dram.capacity_bytes would be incorrect.
  if (dist.peer_service_port == 0 && !config.page_size.has_value()) {
    const uint64_t requested = dist.dram_page_size > 0 ? dist.dram_page_size : EmbeddedPageSize();
    dist.dram_page_size = config.backend_policy_path.empty() && dist.backend_policy_path.empty()
                              ? FitPageSizeToPool(requested, out.dram.capacity_bytes)
                              : requested;
  }

  if (synthesized) {
    // Leave network endpoints unset for a private store.
    dist.io_engine.host.clear();
    dist.peer_service_port = 0;

    // Default to DRAM because ssd.enabled defaults to true and cannot signal a choice of medium.
    dist.medium = UMBPMedium::DRAM;
    // An explicit backend policy takes precedence over this default medium.

    dist.ranged_scratch_size = 0;
    dist.cache_remote_fetches = false;
    dist.cache_remote_range_fetches = CacheRemoteRangeFetches::kNone;
    dist.local_first = true;
  }

  if (synthesized && out.ssd.enabled && out.backend_policy_path.empty()) {
    MORI_UMBP_WARN(
        "[UMBP] embedded deployment serves DRAM only; the configured SSD tier "
        "(dir='{}', {} MiB) is NOT served. A node serves one medium: set "
        "distributed.medium = SSD for an SSD node, or use a standalone server. "
        "DRAM+SSD tiering on one node returns with the multi-backend work.",
        out.ssd.storage_dir, out.ssd.capacity_bytes / (1024 * 1024));
  }

  MORI_UMBP_INFO("[UMBP] embedded deployment: node_id='{}' DRAM={} MiB page={} KiB (no master)",
                 dist.master_config.node_id, out.dram.capacity_bytes / (1024 * 1024),
                 config.page_size.value_or(dist.dram_page_size) / 1024);

  out.distributed = dist;
  return out;
}

std::unique_ptr<IUMBPClient> CreateUMBPClient(const UMBPConfig& config) {
  std::unique_ptr<IUMBPClient> client;
  if (config.standalone_process.has_value()) {
    client = std::make_unique<standalone::StandaloneProcessClient>(config);
  } else {
    // Fill embedded defaults only when no master-led deployment is configured.
    client = std::make_unique<DistributedClient>(WithEmbeddedDefaults(config));
  }
  if (config.kv_indexer) client->ConfigureKvIndexer(*config.kv_indexer);
  return client;
}

}  // namespace mori::umbp
