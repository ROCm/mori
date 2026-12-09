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

// Read-only operator view of a running master (admin HTTP API, which the
// `mori umbp` CLI also reads). See src/umbp/doc/admin-http-cli.md.
//
// Read-only by construction: MasterAdmin holds the metadata store by const
// reference, so it can reach only the store's const (pure-read) methods. Key
// inspection goes through InspectBlock, never the RouteGet lookups, so it
// grants no lease and does not move the key in eviction order.

#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <string>
#include <string_view>

#include "umbp/distributed/config.h"
#include "umbp/distributed/master/master_metadata_store.h"

namespace mori::umbp {

struct AdminResponse {
  int status = 200;
  std::string body;   // JSON
  std::string allow;  // the Allow header a 405 carries; empty otherwise
};

class MasterAdmin {
 public:
  // `registry` is the master's own liveness settings, which classify heartbeat
  // freshness and give the interval and expiry the node view reports.
  MasterAdmin(const IMasterMetadataStore& store, const ClientRegistryConfig& registry)
      : store_(store), registry_(registry) {}

  // Serves the /admin/v1 routes:
  //   GET /admin/v1/key?key=<key>          where a key lives and its state
  //   GET /admin/v1/node?node_id=<node>    one node's health, capacity, heartbeat
  //   GET /admin/v1/nodes                  every ALIVE node
  //   GET /admin/v1                        route index
  // Returns false (leaving *out alone) when `target` is not under /admin/.
  bool Handle(std::string_view method, std::string_view target,
              std::chrono::system_clock::time_point now, AdminResponse* out) const;

  // The route bodies; `*found` reports whether the key / node exists.
  std::string KeyJson(const std::string& key, std::chrono::system_clock::time_point now,
                      bool* found) const;
  std::string NodeJson(const std::string& node_id, std::chrono::system_clock::time_point now,
                       bool* found) const;
  std::string NodesJson(std::chrono::system_clock::time_point now) const;

  // "HEALTHY" | "STALE" | "EXPIRED" | "UNKNOWN" (see admin-http-cli.md).
  const char* NodeHealth(const ClientRecord& record,
                         std::chrono::system_clock::time_point now) const;

  // Percent-decodes one query-string component ('+' is a space). Exposed for tests.
  static std::string UrlDecode(std::string_view s);

 private:
  const IMasterMetadataStore& store_;
  const ClientRegistryConfig registry_;
};

}  // namespace mori::umbp
