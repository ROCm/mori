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
#include <memory>
#include <string>

#include "umbp/distributed/metrics/component_metrics.h"

namespace mori::umbp {

// Admission control for a DRAM pool whose pages are divided between owners.
//
// The pool knows only storage keys. The quota decides which owner a key
// belongs to (standalone tenants encode it in the key; see
// standalone::TenantKey), so this layer stays owner-agnostic. Every page a
// quota-managed pool allocates is charged, which is what lets the owners'
// limits partition the pool.
class DramQuota : public MetricSource {
 public:
  // Keeps the reserved bytes charged for as long as any copy is held. The
  // backend stores it as the committed slot's reader hold, so the bytes are
  // released only once the pages can be reused, not when the key disappears.
  using Charge = std::shared_ptr<const void>;

  // Reserve `page_bytes` (whole pages) for `key`; null denies the allocation.
  // Called under the backend's lock: it must not reenter the backend. The
  // charge may be released on any thread, including a reader's.
  virtual Charge Reserve(const std::string& key, uint64_t page_bytes) const = 0;
};

}  // namespace mori::umbp
