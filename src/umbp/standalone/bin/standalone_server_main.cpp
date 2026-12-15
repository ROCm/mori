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
// Copyright © Advanced Micro Devices, Inc. All rights reserved.
//
// MIT License
#include <google/protobuf/struct.pb.h>
#include <google/protobuf/util/json_util.h>
#include <pthread.h>
#include <unistd.h>

#include <atomic>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <exception>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "mori/utils/mori_log.hpp"
#include "umbp/common/env_time.h"
#include "umbp/common/fd_limit.h"
#include "umbp/common/hsa_batch_copy.h"
#include "umbp/distributed/transfer/hbm_copy_engine.h"
#include "umbp/standalone/ipc.h"
#include "umbp/standalone/standalone_server.h"

namespace {

std::optional<std::string> EnvString(const char* name) {
  const char* value = std::getenv(name);
  if (!value || value[0] == '\0') return std::nullopt;
  return std::string(value);
}

bool ParseSizeEnv(const char* name, size_t* out, std::string* error) {
  auto raw = EnvString(name);
  if (!raw.has_value()) return true;
  try {
    *out = static_cast<size_t>(std::stoull(*raw));
    return true;
  } catch (const std::exception& exc) {
    *error = std::string("invalid ") + name + ": " + exc.what();
    return false;
  }
}

bool ParseUint16Env(const char* name, uint16_t* out, std::string* error) {
  auto raw = EnvString(name);
  if (!raw.has_value()) return true;
  try {
    unsigned long value = std::stoul(*raw);
    if (value > 65535) {
      *error = std::string(name) + " must be <= 65535";
      return false;
    }
    *out = static_cast<uint16_t>(value);
    return true;
  } catch (const std::exception& exc) {
    *error = std::string("invalid ") + name + ": " + exc.what();
    return false;
  }
}

bool ParseIntEnv(const char* name, int* out, std::string* error) {
  auto raw = EnvString(name);
  if (!raw.has_value()) return true;
  try {
    *out = std::stoi(*raw);
    return true;
  } catch (const std::exception& exc) {
    *error = std::string("invalid ") + name + ": " + exc.what();
    return false;
  }
}

bool ParseBoolEnv(const char* name, bool* out, std::string* error) {
  auto raw = EnvString(name);
  if (!raw.has_value()) return true;
  std::string value = *raw;
  for (char& ch : value) ch = static_cast<char>(std::tolower(ch));
  if (value == "1" || value == "true" || value == "yes" || value == "on") {
    *out = true;
    return true;
  }
  if (value == "0" || value == "false" || value == "no" || value == "off") {
    *out = false;
    return true;
  }
  *error = std::string("invalid boolean ") + name + "=" + *raw;
  return false;
}

// Identity for a masterless server: unique enough to tell two of them apart in
// a log, and never published anywhere.
std::string DefaultNodeId() {
  char host[256] = {0};
  if (gethostname(host, sizeof(host) - 1) != 0) host[0] = '\0';
  const std::string hostname = host[0] != '\0' ? host : "localhost";
  return "umbp-server-" + hostname + "-" + std::to_string(static_cast<long>(getpid()));
}

bool AnyEnv(const std::vector<const char*>& names) {
  for (const char* name : names) {
    if (EnvString(name).has_value()) return true;
  }
  return false;
}

// UMBP_STANDALONE_TENANT_DRAM_BUDGETS='{"blue":"8388608","green":"4194304"}'.
// Unset or an empty object leaves the pool shared and keys unscoped.
bool ParseTenantDramBudgetsFromEnv(std::map<std::string, uint64_t>* budgets, std::string* error) {
  constexpr char kEnv[] = "UMBP_STANDALONE_TENANT_DRAM_BUDGETS";
  const char* raw = std::getenv(kEnv);
  if (!raw) return true;

  google::protobuf::Struct object;
  const auto status = google::protobuf::util::JsonStringToMessage(raw, &object);
  if (!status.ok()) {
    *error = std::string(kEnv) + ": " + status.ToString();
    return false;
  }

  for (const auto& [tenant_id, value] : object.fields()) {
    if (tenant_id.empty()) {
      *error = std::string(kEnv) + ": tenant_id must not be empty";
      return false;
    }
    // Limits are decimal strings: a JSON number is a double and cannot hold
    // every uint64_t.
    const auto& text = value.string_value();
    uint64_t bytes;
    const char* end = text.data() + text.size();
    const auto [ptr, ec] = std::from_chars(text.data(), end, bytes);
    if (ec != std::errc{} || ptr != end) {
      *error =
          std::string(kEnv) + ": expected a uint64 decimal string for tenant '" + tenant_id + "'";
      return false;
    }
    budgets->emplace(tenant_id, bytes);
  }
  return true;
}

bool ApplyDistributedBackendConfigFromEnv(mori::umbp::UMBPConfig* config,
                                          bool* distributed_requested, std::string* error) {
  // Any one of these asks for an explicitly configured backend.  Selecting the
  // medium counts: a pure-SSD server is configured by naming SSD and nothing
  // else, which is the whole command for a node that serves storage locally.
  static const std::vector<const char*> kDistributedSelectorEnv = {
      "UMBP_MASTER_ADDRESS",
      "UMBP_NODE_ADDRESS",
      "UMBP_NODE_ID",
      "UMBP_IO_ENGINE_HOST",
      "UMBP_DISTRIBUTED_MEDIUM",
      "UMBP_BACKEND_POLICY",
      "UMBP_DISTRIBUTED_DRAM_PAGE_SIZE",
  };

  *distributed_requested = AnyEnv(kDistributedSelectorEnv);
  if (!*distributed_requested) {
    // Nothing configured: the factory fills in an embedded DRAM deployment.
    // Refuse the one case where that would silently do the wrong thing --
    // someone who explicitly asked for SSD and would otherwise get DRAM.
    const char* ssd_enabled = std::getenv("UMBP_SSD_ENABLED");
    if (ssd_enabled != nullptr && ssd_enabled[0] != '\0' && ssd_enabled[0] != '0') {
      *error =
          "UMBP_SSD_ENABLED is set but no medium was selected. A node serves one "
          "medium: set UMBP_DISTRIBUTED_MEDIUM=SSD (with UMBP_SSD_DIR / "
          "UMBP_SSD_CAPACITY) to serve storage, or unset UMBP_SSD_ENABLED to "
          "serve DRAM.";
      return false;
    }
    config->distributed.reset();
    return true;
  }

  auto master_address = EnvString("UMBP_MASTER_ADDRESS");
  auto node_address = EnvString("UMBP_NODE_ADDRESS");
  auto node_id = EnvString("UMBP_NODE_ID");
  auto io_engine_host = EnvString("UMBP_IO_ENGINE_HOST");

  // With a master this node is a cluster member: peers reach it at an address
  // it must state, and identity is how master tells it apart, so all three are
  // required.  Without one, none of them has a consumer -- there is no
  // registration, no routing and therefore no peer that could dial in -- so
  // they are optional and an omitted IO engine host means no RDMA engine is
  // constructed at all.
  const bool has_master = master_address.has_value() && !master_address->empty();
  if (has_master) {
    std::vector<const char*> missing;
    if (!node_address.has_value()) missing.push_back("UMBP_NODE_ADDRESS");
    if (!node_id.has_value()) missing.push_back("UMBP_NODE_ID");
    if (!io_engine_host.has_value()) missing.push_back("UMBP_IO_ENGINE_HOST");
    if (!missing.empty()) {
      std::ostringstream oss;
      oss << "master-backed standalone server requested but missing required env:";
      for (const char* name : missing) oss << " " << name;
      *error = oss.str();
      return false;
    }
  }

  mori::umbp::UMBPDistributedConfig dist;
  dist.master_config.master_address = master_address.value_or("");
  dist.master_config.node_address = node_address.value_or("127.0.0.1");
  dist.master_config.node_id = node_id.value_or(DefaultNodeId());
  dist.io_engine.host = io_engine_host.value_or("");

  if (!ParseUint16Env("UMBP_IO_ENGINE_PORT", &dist.io_engine.port, error)) return false;
  if (!ParseUint16Env("UMBP_PEER_SERVICE_PORT", &dist.peer_service_port, error)) return false;
  if (!ParseSizeEnv("UMBP_DISTRIBUTED_STAGING_BUFFER_SIZE", &dist.staging_buffer_size, error))
    return false;
  if (!ParseSizeEnv("UMBP_DISTRIBUTED_RANGED_SCRATCH_BYTES", &dist.ranged_scratch_size, error))
    return false;
  if (!ParseBoolEnv("UMBP_DISTRIBUTED_RANGED_SCRATCH_USE_HUGEPAGES",
                    &dist.ranged_scratch_use_hugepages, error)) {
    return false;
  }
  if (!ParseSizeEnv("UMBP_DISTRIBUTED_RANGED_SCRATCH_HUGEPAGE_SIZE",
                    &dist.ranged_scratch_hugepage_size, error)) {
    return false;
  }
  // Every GPU on the node shares this server's arenas.
  dist.ranged_scratch_numa_layout = true;
  if (!ParseBoolEnv("UMBP_DISTRIBUTED_RANGED_SCRATCH_NUMA", &dist.ranged_scratch_numa_layout,
                    error)) {
    return false;
  }
  if (!ParseIntEnv("UMBP_DISTRIBUTED_SSD_STAGING_BUFFER_SLOTS", &dist.ssd_staging_buffer_slots,
                   error)) {
    return false;
  }
  if (dist.ssd_staging_buffer_slots < 0) {
    *error = "UMBP_DISTRIBUTED_SSD_STAGING_BUFFER_SLOTS must be >= 0 (0 = the preset)";
    return false;
  }
  if (!ParseBoolEnv("UMBP_DISTRIBUTED_SSD_STAGING_USE_HUGEPAGES", &dist.ssd_staging_use_hugepages,
                    error)) {
    return false;
  }
  if (!ParseSizeEnv("UMBP_DISTRIBUTED_SSD_STAGING_HUGEPAGE_SIZE", &dist.ssd_staging_hugepage_size,
                    error)) {
    return false;
  }
  // The one medium this node serves.  Selecting SSD here is the whole opt-in
  // for a storage node — there is no separate "pure-SSD mode" flag.  Unknown
  // values are rejected rather than silently defaulting to DRAM, since serving
  // the wrong medium is not something a node should discover at runtime.
  if (const char* medium_env = std::getenv("UMBP_DISTRIBUTED_MEDIUM")) {
    const std::string m(medium_env);
    if (m == "DRAM" || m == "dram") {
      dist.medium = mori::umbp::UMBPMedium::DRAM;
    } else if (m == "HBM" || m == "hbm") {
      dist.medium = mori::umbp::UMBPMedium::HBM;
    } else if (m == "SSD" || m == "ssd") {
      dist.medium = mori::umbp::UMBPMedium::SSD;
    } else {
      *error = "UMBP_DISTRIBUTED_MEDIUM must be one of: DRAM, HBM, SSD";
      return false;
    }
  }
  if (!ParseBoolEnv("UMBP_DISTRIBUTED_CACHE_REMOTE_FETCHES", &dist.cache_remote_fetches, error))
    return false;
  if (!ParseBoolEnv("UMBP_DISTRIBUTED_RANGED_LOCALITY_PREFETCH", &dist.ranged_locality_prefetch,
                    error)) {
    return false;
  }
  const auto range_fetches = EnvString("UMBP_DISTRIBUTED_CACHE_REMOTE_RANGE_FETCHES");
  if (range_fetches.has_value() &&
      !mori::umbp::ParseCacheRemoteRangeFetches(*range_fetches, &dist.cache_remote_range_fetches)) {
    *error =
        "UMBP_DISTRIBUTED_CACHE_REMOTE_RANGE_FETCHES must be one of: none, whole_only, "
        "whole_and_partial";
    return false;
  }
  // Recipes written for builds that had a separate switch for whole-object
  // copies set this to 0 to keep no copy at all; it still means exactly that.
  bool whole_object_copies = true;
  if (!ParseBoolEnv("UMBP_DISTRIBUTED_RANGED_WHOLE_OBJECT_CACHE", &whole_object_copies, error)) {
    return false;
  }
  const bool legacy_set = EnvString("UMBP_DISTRIBUTED_RANGED_WHOLE_OBJECT_CACHE").has_value() ||
                          EnvString("UMBP_DISTRIBUTED_RANGED_LOCALITY_PREFETCH").has_value();
  if (range_fetches.has_value()) {
    // The new name decides alone, so a recipe can keep the deprecated ones
    // for older builds, which do not read it.
    dist.ranged_locality_prefetch = true;
    if (legacy_set) {
      MORI_UMBP_WARN(
          "[StandaloneServer] UMBP_DISTRIBUTED_CACHE_REMOTE_RANGE_FETCHES={} is set, so the "
          "deprecated "
          "UMBP_DISTRIBUTED_RANGED_LOCALITY_PREFETCH and "
          "UMBP_DISTRIBUTED_RANGED_WHOLE_OBJECT_CACHE are ignored",
          *range_fetches);
    }
  } else {
    if (EnvString("UMBP_DISTRIBUTED_RANGED_WHOLE_OBJECT_CACHE").has_value()) {
      MORI_UMBP_WARN(
          "[StandaloneServer] UMBP_DISTRIBUTED_RANGED_WHOLE_OBJECT_CACHE is deprecated; set "
          "UMBP_DISTRIBUTED_CACHE_REMOTE_RANGE_FETCHES=none (or whole_only/whole_and_partial) "
          "instead");
    }
    if (!whole_object_copies)
      dist.cache_remote_range_fetches = mori::umbp::CacheRemoteRangeFetches::kNone;
  }
  if (!ParseBoolEnv("UMBP_DISTRIBUTED_LOCAL_FIRST", &dist.local_first, error)) {
    return false;
  }
  if (!ParseBoolEnv("UMBP_DISTRIBUTED_REMOTE_SINGLE_FLIGHT", &dist.remote_single_flight, error)) {
    return false;
  }
  size_t single_flight_wait_ms = dist.remote_single_flight_wait_ms;
  if (!ParseSizeEnv("UMBP_DISTRIBUTED_REMOTE_SINGLE_FLIGHT_WAIT_MS", &single_flight_wait_ms,
                    error)) {
    return false;
  }
  if (single_flight_wait_ms > std::numeric_limits<uint32_t>::max()) {
    *error = "UMBP_DISTRIBUTED_REMOTE_SINGLE_FLIGHT_WAIT_MS is out of range";
    return false;
  }
  dist.remote_single_flight_wait_ms = static_cast<uint32_t>(single_flight_wait_ms);
  if (!ParseSizeEnv("UMBP_DISTRIBUTED_PREFETCH_BUDGET_BYTES", &dist.prefetch_budget_bytes, error))
    return false;
  size_t dram_page_size = static_cast<size_t>(dist.dram_page_size);
  if (!ParseSizeEnv("UMBP_DISTRIBUTED_DRAM_PAGE_SIZE", &dram_page_size, error)) return false;
  dist.dram_page_size = static_cast<uint64_t>(dram_page_size);
  // Local pools can use MORI's default. Cluster members must agree on a page size.
  if (has_master && dist.dram_page_size == 0) {
    *error = "UMBP_DISTRIBUTED_DRAM_PAGE_SIZE must be explicitly set to > 0";
    return false;
  }
  if (auto policy = EnvString("UMBP_BACKEND_POLICY"); policy.has_value()) {
    dist.backend_policy_path = *policy;
  }

  config->distributed = dist;
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  // The SDMA batch copy (UMBP_HBM_COPY_HSA) needs the ROCr mode for this GPU (back-to-back
  // on gfx9, fan-out over the engines on gfx1250), which ROCr reads once when it
  // initialises: this has to run before the process makes its first HIP call.  The engine
  // decides by the same test, so ROCr is not left in that mode when the batch copy is off.
  if (mori::umbp::HsaBatchCopyRequested()) {
    ::setenv("HSA_SDMA_LINEAR_B2B", mori::umbp::HsaSdmaLinearB2bValue(), /*overwrite=*/0);
  }

  // Backend and GPU initialization create threads. They must inherit the mask
  // so SIGTERM reaches the waiter and shutdown can withdraw Indexer residency.
  sigset_t signal_set;
  sigemptyset(&signal_set);
  sigaddset(&signal_set, SIGINT);
  sigaddset(&signal_set, SIGTERM);
  const int block_rc = pthread_sigmask(SIG_BLOCK, &signal_set, nullptr);
  if (block_rc != 0) {
    MORI_UMBP_ERROR("[StandaloneServer] failed to block signals: {}", std::strerror(block_rc));
    return 1;
  }

  mori::umbp::RaiseOpenFileLimit();
  mori::umbp::UMBPConfig config = mori::umbp::UMBPConfig::FromEnvironment();
  config.standalone_process.reset();

  bool distributed_requested = false;
  std::string config_error;
  if (!ApplyDistributedBackendConfigFromEnv(&config, &distributed_requested, &config_error)) {
    MORI_UMBP_ERROR("[StandaloneServer] {}", config_error);
    return 1;
  }
  std::map<std::string, uint64_t> tenant_dram_budgets;
  if (!config.Validate(&config_error) ||
      !ParseTenantDramBudgetsFromEnv(&tenant_dram_budgets, &config_error)) {
    MORI_UMBP_ERROR("[StandaloneServer] invalid backend config: {}", config_error);
    return 1;
  }

  std::string address;
  if (argc > 1 && argv[1] && argv[1][0] != '\0') {
    address = argv[1];
  } else if (const char* env = std::getenv("UMBP_STANDALONE_ADDRESS")) {
    address = env;
  } else {
    address = mori::umbp::standalone::DefaultStandaloneAddress();
  }

  // Before the server exists: registering its host pool, which carries on in
  // the background, would slow each queue creation here to about a second.
  // 8 covers the peak number of concurrent gathers per GPU under TP8 serving;
  // 0 turns the prewarm off.
  if (!config.sim.enabled) {
    mori::umbp::HbmCopyEngine::Prewarm(
        mori::umbp::GetEnvUint32("UMBP_HBM_GATHER_PREWARM_STREAMS", 8));
  }

  std::unique_ptr<mori::umbp::standalone::StandaloneServer> server;
  try {
    server = std::make_unique<mori::umbp::standalone::StandaloneServer>(
        config, address, std::move(tenant_dram_budgets));
  } catch (const std::exception& exc) {
    MORI_UMBP_ERROR("[StandaloneServer] backend initialization failed: {}", exc.what());
    return 1;
  }

  if (!server->Start()) {
    MORI_UMBP_ERROR("[StandaloneServer] failed to start on {}", address);
    return 1;
  }

  std::atomic<bool> stop_signal_waiter{false};
  std::thread signal_waiter([server = server.get(), &signal_set, &stop_signal_waiter]() {
    while (!stop_signal_waiter.load()) {
      timespec timeout{};
      timeout.tv_sec = 1;
      timeout.tv_nsec = 0;
      const int signum = sigtimedwait(&signal_set, nullptr, &timeout);
      if (signum == SIGINT || signum == SIGTERM) {
        MORI_UMBP_INFO("[StandaloneServer] caught signal {}, shutting down", signum);
        server->Shutdown();
        return;
      }
      if (signum == -1 && errno != EAGAIN && errno != EINTR) {
        MORI_UMBP_ERROR("[StandaloneServer] sigtimedwait failed: {}", std::strerror(errno));
        return;
      }
    }
  });

  MORI_UMBP_INFO("[StandaloneServer] running on {} backend={}", address,
                 distributed_requested ? "configured" : "embedded (DRAM, no master)");
  server->Run();

  stop_signal_waiter = true;
  signal_waiter.join();
  MORI_UMBP_INFO("[StandaloneServer] exited cleanly");
  return 0;
}
