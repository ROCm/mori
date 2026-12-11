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

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "umbp/distributed/metrics/component_metrics.h"
#include "umbp/distributed/peer/backend/dram_quota.h"
#include "umbp/standalone/tenant_key.h"

namespace mori::umbp::standalone {

// Fixed per-deployment DRAM budgets for a standalone server.
//
// The server encodes each request's (tenant_id, key) as a TenantKey before it
// reaches storage, and the pool hands that storage key back to Reserve(). This
// round trip keeps the pool tenant-agnostic; it is also why a key that does not
// decode is refused rather than charged to nobody.
class TenantQuotaManager final : public DramQuota {
  struct Account {
    Account(std::string_view id, uint64_t budget)
        : key_prefix(TenantKey::Prefix(id)), budget_bytes(budget) {}
    const std::string key_prefix;
    const uint64_t budget_bytes;
    mutable std::mutex mutex;
    uint64_t charged_bytes = 0;  // Guarded by mutex.
    uint64_t rejections = 0;     // Guarded by mutex.
  };

  // One reservation follows a slot through commit and any outstanding reads.
  struct Reservation {
    Reservation(std::shared_ptr<Account> account, uint64_t bytes)
        : account(std::move(account)), bytes(bytes) {}
    Reservation(const Reservation&) = delete;
    Reservation& operator=(const Reservation&) = delete;
    ~Reservation() {
      std::lock_guard<std::mutex> lock(account->mutex);
      account->charged_bytes -= bytes;
    }
    const std::shared_ptr<Account> account;
    const uint64_t bytes;
  };

 public:
  explicit TenantQuotaManager(std::map<std::string, uint64_t> budgets)
      : budgets_(std::move(budgets)) {
    for (const auto& [id, bytes] : budgets_) {
      accounts_.emplace(id, std::make_shared<Account>(id, bytes));
    }
  }

  // Budgets share the aggregate usable pages. Each object must still fit on one backend.
  void ValidateCapacity(uint64_t usable_dram_bytes, uint64_t page_bytes) const {
    if (page_bytes == 0) throw std::invalid_argument("tenant budgets require a DRAM page size");
    for (const auto& [id, bytes] : budgets_) {
      if (bytes % page_bytes != 0) {
        throw std::invalid_argument("DRAM budget of tenant '" + id + "' (" + std::to_string(bytes) +
                                    " bytes) is not a multiple of the " +
                                    std::to_string(page_bytes) + "-byte page size");
      }
      if (bytes > usable_dram_bytes)
        throw std::invalid_argument("tenant budgets exceed usable DRAM capacity");
      usable_dram_bytes -= bytes;
    }
  }

  const std::string* FindKeyPrefix(std::string_view tenant_id) const {
    const auto it = accounts_.find(tenant_id);
    return it == accounts_.end() ? nullptr : &it->second->key_prefix;
  }

  const std::map<std::string, uint64_t>& Budgets() const { return budgets_; }

  Charge Reserve(const std::string& storage_key, uint64_t page_bytes) const override {
    const auto scoped = TenantKey::Decode(storage_key);
    return scoped ? TryReserve(scoped->tenant_id, page_bytes) : nullptr;
  }

  // The budget check and the increment share the tenant's lock, so two
  // writers cannot both claim its last page.
  [[nodiscard]] Charge TryReserve(std::string_view tenant_id, uint64_t page_bytes) const {
    const auto it = accounts_.find(tenant_id);
    if (it == accounts_.end() || page_bytes == 0) return nullptr;
    const auto& account = it->second;
    std::lock_guard<std::mutex> lock(account->mutex);
    if (page_bytes > account->budget_bytes - account->charged_bytes) {
      ++account->rejections;
      return nullptr;
    }
    auto reservation = std::make_shared<Reservation>(account, page_bytes);
    account->charged_bytes += page_bytes;
    return reservation;
  }

  uint64_t ChargedBytes(std::string_view tenant_id) const {
    const auto it = accounts_.find(tenant_id);
    if (it == accounts_.end()) return 0;
    std::lock_guard<std::mutex> lock(it->second->mutex);
    return it->second->charged_bytes;
  }

  std::vector<MetricSample> SampleMetrics() const override {
    std::vector<MetricSample> out;
    out.reserve(3 * accounts_.size());
    for (const auto& [id, account] : accounts_) {
      uint64_t charged = 0;
      uint64_t rejections = 0;
      {
        std::lock_guard<std::mutex> lock(account->mutex);
        charged = account->charged_bytes;
        rejections = account->rejections;
      }
      const MetricLabels labels = {{"tenant", id}};
      out.push_back(MetricSample{MORI_UMBP_METRIC_TENANT_DRAM_BUDGET_BYTES,
                                 MORI_UMBP_METRIC_TENANT_DRAM_BUDGET_BYTES_HELP, labels,
                                 account->budget_bytes, MetricKind::kGauge});
      out.push_back(MetricSample{MORI_UMBP_METRIC_TENANT_DRAM_CHARGED_BYTES,
                                 MORI_UMBP_METRIC_TENANT_DRAM_CHARGED_BYTES_HELP, labels, charged,
                                 MetricKind::kGauge});
      out.push_back(MetricSample{MORI_UMBP_METRIC_TENANT_DRAM_REJECTIONS_TOTAL,
                                 MORI_UMBP_METRIC_TENANT_DRAM_REJECTIONS_TOTAL_HELP, labels,
                                 rejections});
    }
    return out;
  }

 private:
  const std::map<std::string, uint64_t> budgets_;
  std::map<std::string, std::shared_ptr<Account>, std::less<>> accounts_;
};

}  // namespace mori::umbp::standalone
