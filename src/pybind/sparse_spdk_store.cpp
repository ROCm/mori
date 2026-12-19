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
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <mutex>

#include "src/pybind/mori.hpp"
#include "umbp/local/tiers/spdk_proxy_tier.h"
#include "umbp/storage/spdk/proxy/spdk_proxy_protocol.h"

namespace mori {
namespace {
namespace py = pybind11;
constexpr size_t kPage = 4096;
using Pages = py::array_t<uint8_t, py::array::c_style>;

class SparseSpdkStore {
 public:
  SparseSpdkStore(const std::string& shm_name, uint32_t tenant_id) {
    if (shm_name.empty()) throw std::invalid_argument("SPDK proxy SHM name is required");
    umbp::UMBPSsdConfig config;
    config.spdk_proxy_shm_name = shm_name;
    config.spdk_proxy_tenant_id = tenant_id;
    tier_ = std::make_unique<umbp::SpdkProxyTier>(config);
    if (!tier_->IsValid()) throw std::runtime_error("SPDK proxy is not ready for this tenant");
  }

  static void CheckKeys(const std::vector<std::string>& keys) {
    for (const auto& key : keys)
      if (key.empty() || key.size() >= ::umbp::proxy::kMaxKeyLen)
        throw std::invalid_argument("invalid SPDK page key");
  }

  std::vector<bool> Transfer(const std::vector<std::string>& keys, Pages data, bool write) {
    CheckKeys(keys);
    if (data.ndim() != 2 || data.shape(1) != kPage ||
        static_cast<size_t>(data.shape(0)) != keys.size() || (!write && !data.writeable()))
      throw std::invalid_argument("SPDK requires one 4096-byte row per key");
    auto* first = data.data();
    py::gil_scoped_release release;
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<size_t> sizes(keys.size(), kPage);
    if (write) {
      std::vector<const void*> ptrs;
      for (size_t i = 0; i < keys.size(); ++i) ptrs.push_back(first + i * kPage);
      return tier_->BatchWrite(keys, ptrs, sizes);
    }
    std::vector<uintptr_t> ptrs;
    for (size_t i = 0; i < keys.size(); ++i)
      ptrs.push_back(reinterpret_cast<uintptr_t>(first + i * kPage));
    return tier_->BatchReadIntoPtr(keys, ptrs, sizes);
  }

  std::vector<bool> Remove(const std::vector<std::string>& keys) {
    CheckKeys(keys);
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<bool> result;
    for (const auto& key : keys) result.push_back(tier_->EvictIfPresent(key));
    return result;
  }

 private:
  std::unique_ptr<umbp::SpdkProxyTier> tier_;
  std::mutex mutex_;
};
}  // namespace

void RegisterSparseSpdkStore(pybind11::module_& m) {
  pybind11::class_<SparseSpdkStore>(m, "SparseSpdkStore")
      .def(pybind11::init<const std::string&, uint32_t>(), pybind11::arg("shm_name"),
           pybind11::arg("tenant_id"))
      .def("transfer", &SparseSpdkStore::Transfer, pybind11::arg("keys"),
           pybind11::arg("data").noconvert(), pybind11::arg("write"))
      .def("remove", &SparseSpdkStore::Remove,
           pybind11::call_guard<pybind11::gil_scoped_release>());
}
}  // namespace mori
