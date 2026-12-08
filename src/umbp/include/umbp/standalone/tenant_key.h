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

#pragma once

#include <charconv>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

namespace mori::umbp::standalone {

// In tenant mode the pool's string key is <tenant byte count>:<tenant><key>.
// Legacy mode uses its original keys and never decodes them as tenant keys.
struct TenantKey {
  std::string_view tenant_id;
  std::string_view key;

  // The part shared by every key of one tenant: what a tenant clear matches.
  // No other tenant's keys start with it, because the length comes first.
  static std::string Prefix(std::string_view tenant_id) {
    if (tenant_id.empty()) throw std::invalid_argument("tenant key requires a nonempty tenant_id");
    std::string result = std::to_string(tenant_id.size());
    result.push_back(':');
    result.append(tenant_id);
    return result;
  }

  std::string Encode() const { return Prefix(tenant_id).append(key); }

  // Both views borrow from storage_key.
  static std::optional<TenantKey> Decode(std::string_view storage_key) {
    const auto separator = storage_key.find(':');
    if (separator == std::string_view::npos || separator == 0 || storage_key.front() == '0')
      return std::nullopt;

    std::size_t tenant_size = 0;
    const char* end = storage_key.data() + separator;
    const auto parsed = std::from_chars(storage_key.data(), end, tenant_size);
    storage_key.remove_prefix(separator + 1);
    if (parsed.ec != std::errc{} || parsed.ptr != end || tenant_size > storage_key.size())
      return std::nullopt;

    return TenantKey{storage_key.substr(0, tenant_size), storage_key.substr(tenant_size)};
  }
};

}  // namespace mori::umbp::standalone
