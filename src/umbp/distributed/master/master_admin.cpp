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
#include "umbp/distributed/master/master_admin.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <optional>
#include <unordered_map>
#include <vector>

namespace mori::umbp {

namespace {

using Clock = std::chrono::system_clock;

int64_t EpochMs(Clock::time_point tp) {
  return std::chrono::duration_cast<std::chrono::milliseconds>(tp.time_since_epoch()).count();
}

int64_t Ms(Clock::duration d) {
  return std::chrono::duration_cast<std::chrono::milliseconds>(d).count();
}

// Length of the well-formed UTF-8 sequence at s[i], or 0 if there is none
// (RFC 3629: no overlong forms, no surrogates, nothing above U+10FFFF).
size_t Utf8SequenceLength(std::string_view s, size_t i) {
  const auto at = [&](size_t k) { return static_cast<unsigned char>(s[k]); };
  const unsigned char c = at(i);
  size_t len;
  unsigned char lo = 0x80, hi = 0xBF;  // allowed range of the second byte
  if (c >= 0xC2 && c <= 0xDF) {
    len = 2;
  } else if (c >= 0xE0 && c <= 0xEF) {
    len = 3;
    if (c == 0xE0) lo = 0xA0;
    if (c == 0xED) hi = 0x9F;
  } else if (c >= 0xF0 && c <= 0xF4) {
    len = 4;
    if (c == 0xF0) lo = 0x90;
    if (c == 0xF4) hi = 0x8F;
  } else {
    return 0;
  }
  if (i + len > s.size() || at(i + 1) < lo || at(i + 1) > hi) return 0;
  for (size_t k = 2; k < len; ++k) {
    if (at(i + k) < 0x80 || at(i + k) > 0xBF) return 0;
  }
  return len;
}

// JSON string literal. Keys are bytes: well-formed UTF-8 passes through, so a
// UTF-8 key stays readable, and every other byte >= 0x80 becomes U+FFFD, so
// the answer is valid JSON. Control characters are \u-escaped.
void AppendString(std::string* out, std::string_view s) {
  out->push_back('"');
  for (size_t i = 0; i < s.size();) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (c >= 0x80) {
      const size_t len = Utf8SequenceLength(s, i);
      if (len == 0) {
        out->append("\\ufffd");
        ++i;
      } else {
        out->append(s.substr(i, len));
        i += len;
      }
      continue;
    }
    switch (c) {
      case '"':
        out->append("\\\"");
        break;
      case '\\':
        out->append("\\\\");
        break;
      case '\n':
        out->append("\\n");
        break;
      case '\r':
        out->append("\\r");
        break;
      case '\t':
        out->append("\\t");
        break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out->append(buf);
        } else {
          out->push_back(static_cast<char>(c));
        }
    }
    ++i;
  }
  out->push_back('"');
}

// Minimal JSON object writer: Key() then exactly one value.
class Json {
 public:
  Json& Begin() {
    Sep();
    out_.push_back('{');
    first_ = true;
    return *this;
  }
  Json& End() {
    out_.push_back('}');
    first_ = false;
    return *this;
  }
  Json& BeginArray() {
    Sep();
    out_.push_back('[');
    first_ = true;
    return *this;
  }
  Json& EndArray() {
    out_.push_back(']');
    first_ = false;
    return *this;
  }
  Json& Key(std::string_view k) {
    Sep();
    AppendString(&out_, k);
    out_.push_back(':');
    first_ = true;  // the value that follows takes no comma
    return *this;
  }
  Json& Str(std::string_view v) {
    Sep();
    AppendString(&out_, v);
    return *this;
  }
  Json& Int(int64_t v) {
    Sep();
    out_.append(std::to_string(v));
    return *this;
  }
  Json& Uint(uint64_t v) {
    Sep();
    out_.append(std::to_string(v));
    return *this;
  }
  Json& Double(double v) {
    if (!std::isfinite(v)) return Null();  // nan/inf are not JSON
    Sep();
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.6g", v);
    out_.append(buf);
    return *this;
  }
  Json& Bool(bool v) {
    Sep();
    out_.append(v ? "true" : "false");
    return *this;
  }
  Json& Null() {
    Sep();
    out_.append("null");
    return *this;
  }
  std::string Take() { return std::move(out_); }

 private:
  void Sep() {
    if (!first_) out_.push_back(',');
    first_ = false;
  }
  std::string out_;
  bool first_ = true;
};

void WriteCapacity(Json& j, const TierCapacity& cap) {
  const uint64_t used =
      cap.total_bytes >= cap.available_bytes ? cap.total_bytes - cap.available_bytes : 0;
  j.Key("total_bytes").Uint(cap.total_bytes);
  j.Key("available_bytes").Uint(cap.available_bytes);
  j.Key("used_bytes").Uint(used);
  j.Key("utilization")
      .Double(cap.total_bytes > 0 ? static_cast<double>(used) / static_cast<double>(cap.total_bytes)
                                  : 0.0);
  j.Key("max_allocatable_bytes").Uint(AllocatableBytes(cap));
}

std::string ErrorJson(std::string_view error) {
  Json j;
  j.Begin().Key("error").Str(error).End();
  return j.Take();
}

// Splits "a=1&b=2" into decoded pairs; a repeated name keeps its first value.
std::unordered_map<std::string, std::string> ParseQuery(std::string_view query) {
  std::unordered_map<std::string, std::string> out;
  while (!query.empty()) {
    const size_t amp = query.find('&');
    const std::string_view part = query.substr(0, amp);
    query = amp == std::string_view::npos ? std::string_view{} : query.substr(amp + 1);
    if (part.empty()) continue;
    const size_t eq = part.find('=');
    std::string name = MasterAdmin::UrlDecode(part.substr(0, eq));
    std::string value =
        eq == std::string_view::npos ? std::string{} : MasterAdmin::UrlDecode(part.substr(eq + 1));
    out.emplace(std::move(name), std::move(value));
  }
  return out;
}

}  // namespace

std::string MasterAdmin::UrlDecode(std::string_view s) {
  auto hex = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
  };
  std::string out;
  out.reserve(s.size());
  for (size_t i = 0; i < s.size(); ++i) {
    const char c = s[i];
    if (c == '+') {
      out.push_back(' ');
    } else if (c == '%' && i + 2 < s.size() && hex(s[i + 1]) >= 0 && hex(s[i + 2]) >= 0) {
      out.push_back(static_cast<char>(hex(s[i + 1]) * 16 + hex(s[i + 2])));
      i += 2;
    } else {
      out.push_back(c);
    }
  }
  return out;
}

const char* MasterAdmin::NodeHealth(const ClientRecord& record, Clock::time_point now) const {
  if (record.status == ClientStatus::EXPIRED) return "EXPIRED";
  if (record.status != ClientStatus::ALIVE) return "UNKNOWN";  // status not decodable
  if (now - record.last_heartbeat > registry_.heartbeat_ttl) return "STALE";
  return "HEALTHY";
}

std::string MasterAdmin::KeyJson(const std::string& key, Clock::time_point now, bool* found) const {
  const std::optional<BlockInspection> block = store_.InspectBlock(key);
  *found = block.has_value();

  Json j;
  j.Begin();
  j.Key("key").Str(key);
  j.Key("found").Bool(*found);
  j.Key("observed_at_ms").Int(EpochMs(now));
  if (!block) {
    j.Key("state").Str("ABSENT");
    j.Key("locations").BeginArray().EndArray();
    j.End();
    return j.Take();
  }

  const bool leased = block->lease_expiry > now;
  j.Key("state").Str(leased ? "LEASED" : "RESIDENT");

  // Each location's node, looked up once per distinct node.
  std::unordered_map<std::string, std::optional<ClientRecord>> nodes;
  bool routable = false;
  j.Key("locations").BeginArray();
  for (const auto& loc : block->locations) {
    auto it = nodes.find(loc.node_id);
    if (it == nodes.end()) it = nodes.emplace(loc.node_id, store_.GetClient(loc.node_id)).first;
    const std::optional<ClientRecord>& node = it->second;
    const bool alive = node && node->status == ClientStatus::ALIVE;
    routable = routable || alive;
    j.Begin();
    j.Key("node_id").Str(loc.node_id);
    j.Key("peer_address").Str(node ? node->peer_address : "");
    j.Key("node_status").Str(node ? ClientStatusName(node->status) : "UNKNOWN");
    j.Key("tier").Str(TierTypeName(loc.tier));
    j.Key("logical_tier").Str(loc.logical_tier);
    j.Key("size_bytes").Uint(loc.size);
    j.End();
  }
  j.EndArray();
  j.Key("routable").Bool(routable);

  j.Key("lease").Begin();
  j.Key("leased").Bool(leased);
  j.Key("expires_at_ms").Int(EpochMs(block->lease_expiry));
  j.Key("remaining_ms").Int(leased ? Ms(block->lease_expiry - now) : 0);
  j.End();

  j.Key("access").Begin();
  j.Key("created_at_ms").Int(EpochMs(block->metrics.created_at));
  j.Key("last_accessed_at_ms").Int(EpochMs(block->metrics.last_accessed_at));
  j.Key("access_count").Uint(block->metrics.access_count);
  j.End();
  j.End();
  return j.Take();
}

namespace {

void WriteNode(Json& j, const ClientRecord& record, const ClientRegistryConfig& registry,
               const char* health, Clock::time_point now) {
  const int64_t ttl_ms = Ms(registry.heartbeat_ttl);
  const int64_t age_ms = Ms(now - record.last_heartbeat);

  j.Begin();
  j.Key("node_id").Str(record.node_id);
  j.Key("status").Str(ClientStatusName(record.status));
  j.Key("health").Str(health);
  j.Key("node_address").Str(record.node_address);
  j.Key("peer_address").Str(record.peer_address);
  j.Key("tags").BeginArray();
  for (const auto& tag : record.tags) j.Str(tag);
  j.EndArray();
  j.Key("registered_at_ms").Int(EpochMs(record.registered_at));

  j.Key("heartbeat").Begin();
  j.Key("last_at_ms").Int(EpochMs(record.last_heartbeat));
  j.Key("age_ms").Int(age_ms);
  j.Key("interval_ms").Int(Ms(registry.HeartbeatInterval()));
  j.Key("ttl_ms").Int(ttl_ms);
  j.Key("expires_after_ms").Int(Ms(registry.ExpiryDuration()));
  j.Key("last_applied_seq").Uint(record.last_applied_seq);
  j.End();

  // Capacity is what the node sent with its registration or its last applied
  // heartbeat. A keepalive or a heartbeat that hit a sequence gap refreshes
  // heartbeat.age_ms but not these figures, so they can be older than that.
  j.Key("capacity_reported").Bool(!record.tier_capacities.empty());
  j.Key("tiers").BeginArray();
  for (const auto& [tier, cap] : record.tier_capacities) {
    j.Begin();
    j.Key("tier").Str(TierTypeName(tier));
    WriteCapacity(j, cap);
    j.End();
  }
  j.EndArray();
  j.Key("logical_tiers").BeginArray();
  for (const auto& [name, logical] : record.logical_tier_capacities) {
    j.Begin();
    j.Key("name").Str(name);
    j.Key("tier").Str(TierTypeName(logical.representative_tier));
    WriteCapacity(j, logical.capacity);
    j.Key("put_eligible").Bool(logical.put_eligible);
    j.Key("peak_member_utilization").Double(logical.peak_member_utilization);
    j.End();
  }
  j.EndArray();
  j.End();
}

}  // namespace

std::string MasterAdmin::NodeJson(const std::string& node_id, Clock::time_point now,
                                  bool* found) const {
  const std::optional<ClientRecord> record = store_.GetClient(node_id);
  *found = record.has_value();
  Json j;
  if (!record) {
    j.Begin();
    j.Key("node_id").Str(node_id);
    j.Key("found").Bool(false);
    j.Key("observed_at_ms").Int(EpochMs(now));
    j.End();
    return j.Take();
  }
  j.Begin();
  j.Key("found").Bool(true);
  j.Key("observed_at_ms").Int(EpochMs(now));
  j.Key("node");
  WriteNode(j, *record, registry_, NodeHealth(*record, now), now);
  j.End();
  return j.Take();
}

std::string MasterAdmin::NodesJson(Clock::time_point now) const {
  std::vector<ClientRecord> records = store_.ListAliveClients();
  std::sort(records.begin(), records.end(),
            [](const ClientRecord& a, const ClientRecord& b) { return a.node_id < b.node_id; });
  Json j;
  j.Begin();
  j.Key("observed_at_ms").Int(EpochMs(now));
  j.Key("count").Uint(records.size());
  j.Key("nodes").BeginArray();
  for (const auto& record : records) {
    WriteNode(j, record, registry_, NodeHealth(record, now), now);
  }
  j.EndArray();
  j.End();
  return j.Take();
}

bool MasterAdmin::Handle(std::string_view method, std::string_view target, Clock::time_point now,
                         AdminResponse* out) const {
  constexpr std::string_view kPrefix = "/admin";
  if (target.substr(0, kPrefix.size()) != kPrefix ||
      (target.size() > kPrefix.size() && target[kPrefix.size()] != '/' &&
       target[kPrefix.size()] != '?')) {
    return false;
  }
  const size_t qpos = target.find('?');
  std::string_view path = target.substr(0, qpos);
  const auto query =
      ParseQuery(qpos == std::string_view::npos ? std::string_view{} : target.substr(qpos + 1));
  while (path.size() > 1 && path.back() == '/') path.remove_suffix(1);

  if (method != "GET") {
    out->status = 405;
    out->allow = "GET";
    out->body = ErrorJson("the admin API is read-only; use GET");
    return true;
  }

  if (path == "/admin" || path == "/admin/v1") {
    out->status = 200;
    out->body = R"({"endpoints":["/admin/v1/key?key=<key>","/admin/v1/node?node_id=<node_id>",)"
                R"("/admin/v1/nodes"]})";
    return true;
  }
  if (path == "/admin/v1/key") {
    auto it = query.find("key");
    if (it == query.end() || it->second.empty()) {
      out->status = 400;
      out->body = ErrorJson("missing query parameter: key");
      return true;
    }
    bool found = false;
    out->body = KeyJson(it->second, now, &found);
    out->status = found ? 200 : 404;
    return true;
  }
  if (path == "/admin/v1/node") {
    auto it = query.find("node_id");
    if (it == query.end() || it->second.empty()) {
      out->status = 400;
      out->body = ErrorJson("missing query parameter: node_id");
      return true;
    }
    bool found = false;
    out->body = NodeJson(it->second, now, &found);
    out->status = found ? 200 : 404;
    return true;
  }
  if (path == "/admin/v1/nodes") {
    out->status = 200;
    out->body = NodesJson(now);
    return true;
  }
  out->status = 404;
  out->body = ErrorJson("unknown admin route; see GET /admin/v1");
  return true;
}

}  // namespace mori::umbp
