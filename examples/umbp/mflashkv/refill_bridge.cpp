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
// Build with the same HIP fork / queue depth as the provisioned links.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <cstring>
#include <mflashkv/hip.hpp>
#include <mflashkv/hip_direct.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

static void Check(int rc) {
  if (rc) throw std::runtime_error("MFlashKV link error " + std::to_string(rc));
}

// Only borrow QIDs assigned by the dedicated target. The target operator
// grants an exclusive block range before this process opens its link.
class DirectLink {
 public:
  void Open(const std::string& target, uint32_t target_index, uint32_t qid, uint64_t first,
            uint64_t count, int gpu, uintptr_t scratch, size_t size) {
    namespace io = mflashkv::hip::direct;
    if (context_ || target.empty() || !qid || !count || !size || scratch % 4096)
      throw std::invalid_argument("invalid dedicated target or registration");
    io::ContextOptions options{};
    options.gpu = gpu;
    options.target = target.c_str();
    options.target_index = target_index;
    options.queue_id = qid;
    Check(io::create_context(options, &context_));
    Check(io::register_buffer(context_, reinterpret_cast<void*>(scratch), size, &buffer_));
    io::LinkOptions extent{};
    extent.first_block = first;
    extent.block_count = count;
    Check(io::prepare_link(context_, extent, &link_));
    Check(io::activate_link(&link_));
  }
  uintptr_t Device() const { return reinterpret_cast<uintptr_t>(link_.device); }
  uint32_t Key() const { return buffer_.view.lkey; }
  void Close() {
    if (context_) Check(mflashkv::hip::direct::close_context(&context_));
  }

 private:
  mflashkv::hip::direct::IoContext* context_ = nullptr;
  mflashkv::hip::direct::IoLink link_{};
  mflashkv::hip::direct::IoBuffer buffer_{};
};

class RemoteLink {
 public:
  py::bytes Prepare(const std::string& hca, const std::string& endpoint, uint64_t first,
                    uint64_t count, int gpu, uintptr_t scratch, size_t size, uint32_t rd_atomic) {
    namespace io = mflashkv::hip;
    io::LinkOptions options{};
    if (context_ || endpoint.size() != sizeof(options.endpoint) || !count || !size ||
        scratch % 4096)
      throw std::invalid_argument("invalid remote endpoint or registration");
    std::memcpy(&options.endpoint, endpoint.data(), sizeof(options.endpoint));
    options.first_block = first;
    options.block_count = count;
    io::ContextOptions ctx{};
    ctx.gpu = gpu;
    ctx.hca = hca.c_str();
    ctx.rd_atomic = rd_atomic;
    Check(io::create_context(ctx, &context_));
    mflashkv_endpoint peer{};
    Check(io::prepare_link(context_, options, &link_, &peer));
    Check(io::register_buffer(context_, reinterpret_cast<void*>(scratch), size, &buffer_));
    return py::bytes(reinterpret_cast<const char*>(&peer), sizeof(peer));
  }
  void Activate() { Check(mflashkv::hip::activate_link(&link_)); }
  uintptr_t Device() const { return reinterpret_cast<uintptr_t>(link_.device); }
  uint32_t Key() const { return buffer_.view.lkey; }
  void Close() {
    if (context_) Check(mflashkv::hip::close_context(&context_));
  }

 private:
  mflashkv::hip::IoContext* context_ = nullptr;
  mflashkv::hip::IoLink link_{};
  mflashkv::hip::IoBuffer buffer_{};
};

PYBIND11_MODULE(mori_mflashkv_hip, m) {
  using namespace mflashkv;
  py::class_<RemoteLink>(m, "RemoteLink")
      .def(py::init<>())
      .def("prepare", &RemoteLink::Prepare, py::arg("hca"), py::arg("endpoint"), py::arg("first"),
           py::arg("count"), py::arg("gpu"), py::arg("scratch"), py::arg("size"),
           py::arg("rd_atomic") = 1)
      .def("activate", &RemoteLink::Activate)
      .def_property_readonly("device_link", &RemoteLink::Device)
      .def_property_readonly("lkey", &RemoteLink::Key)
      .def("close", &RemoteLink::Close);
  py::class_<DirectLink>(m, "DirectLink")
      .def(py::init<>())
      .def("open", &DirectLink::Open)
      .def_property_readonly("device_link", &DirectLink::Device)
      .def_property_readonly("lkey", &DirectLink::Key)
      .def("close", &DirectLink::Close);
  m.attr("status_bytes") = sizeof(IoStatus);
  m.attr("success") = static_cast<uint32_t>(IoCode::Success);
  m.attr("transport_error") = static_cast<uint32_t>(IoCode::TransportError);
  m.def("requests", [](const std::vector<uint64_t>& pages, uintptr_t base, uint32_t lkey) {
    std::vector<IoRequest> items(pages.size());
    for (size_t i = 0; i < pages.size(); ++i)
      items[i] = {pages[i], reinterpret_cast<uint8_t*>(base + i * kBlockBytes), lkey};
    return py::bytes(reinterpret_cast<const char*>(items.data()), items.size() * sizeof(IoRequest));
  });
  m.def("batch",
        [](uintptr_t link, uintptr_t items, uintptr_t count, uint32_t capacity, uintptr_t results) {
          IoBatch batch{reinterpret_cast<IoLinkDevice*>(link),
                        {reinterpret_cast<const IoRequest*>(items),
                         reinterpret_cast<const uint32_t*>(count), capacity},
                        reinterpret_cast<IoStatus*>(results)};
          return py::bytes(reinterpret_cast<const char*>(&batch), sizeof(batch));
        });
  m.def("submit", [](bool direct, uintptr_t batch, uintptr_t stream, bool write) {
    const auto* b = reinterpret_cast<const IoBatch*>(batch);
    auto s = reinterpret_cast<hipStream_t>(stream);
    auto op = write ? Operation::Write : Operation::Read;
    return direct ? mflashkv::hip::direct::submit_batches(b, 1, s, op)
                  : mflashkv::hip::submit_batches(b, 1, s, op);
  });
  m.def("finish", [](bool direct, uintptr_t batch, uintptr_t stream) {
    const auto* b = reinterpret_cast<const IoBatch*>(batch);
    auto s = reinterpret_cast<hipStream_t>(stream);
    return direct ? mflashkv::hip::direct::finish_batches(b, 1, s)
                  : mflashkv::hip::finish_batches(b, 1, s);
  });
}
