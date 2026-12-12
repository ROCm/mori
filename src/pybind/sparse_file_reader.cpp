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

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>

#include "src/pybind/linux_aio_page_reader.hpp"
#include "src/pybind/mori.hpp"
#include "umbp/storage/io/storage_io_driver.h"

#ifdef MORI_SPARSE_CCO_PROXY
#include <hip/hip_runtime.h>

#include "mori/cco/proxy/queue/queue.hpp"
#endif

namespace mori {
namespace {
namespace py = pybind11;
constexpr size_t kPage = 4096;

#ifdef MORI_SPARSE_CCO_PROXY
using Queue = cco::proxy::queue::SPSCD2HQueue;
constexpr unsigned kWave = 64;
struct ReadWave {
  uint64_t page[kWave];
  unsigned count;
};

__global__ void PostReadWave(Queue::DeviceHandle queue, ReadWave batch) {
  unsigned lane = threadIdx.x;
  queue.push_lane_masked(batch.page[lane], sizeof(uint64_t), lane, lane < batch.count);
}

void CheckHip(hipError_t status) {
  if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}
#endif

class SparseFileReader {
 public:
  SparseFileReader(bool proxy, bool use_ring)
      : SparseFileReader(proxy, std::string(use_ring ? "io_uring" : "posix")) {}
  SparseFileReader(bool proxy, const std::string& driver) {
    if (driver == "linux_aio") {
      aio_ = std::make_unique<LinuxAioPageReader>();
    } else {
      if (driver != "posix" && driver != "io_uring")
        throw std::invalid_argument("unknown sparse file reader: " + driver);
      io_ = driver == "io_uring" ? umbp::CreateRequiredIoUringStorageIoDriver(128)
                                 : umbp::CreateStorageIoDriver(umbp::UMBPIoBackend::Posix, 128);
    }
    if (proxy) {
#ifdef MORI_SPARSE_CCO_PROXY
      CheckHip(hipGetDevice(&device_));
      hipDeviceProp_t props{};
      CheckHip(hipGetDeviceProperties(&props, device_));
      std::string arch(props.gcnArchName);
      arch = arch.substr(0, arch.find(':'));
      if ((arch != "gfx942" && arch != "gfx950") || props.warpSize != kWave)
        throw std::runtime_error("sparse CCO host proxy requires gfx942 or gfx950");
      queue_ = std::make_unique<Queue>(kWave);
#else
      throw std::runtime_error("sparse CCO host proxy requires BUILD_CCO_PROXY");
#endif
    }
  }

  void Read(int fd, uint64_t size, const std::vector<uint64_t>& pages,
            py::array_t<uint8_t, py::array::c_style> dst) {
    if (!dst.writeable() || dst.ndim() != 2 || dst.shape(1) != kPage ||
        static_cast<size_t>(dst.shape(0)) != pages.size())
      throw std::invalid_argument("expected writable [page_count, 4096] uint8 storage");
    if (size > std::numeric_limits<int64_t>::max())
      throw std::invalid_argument("invalid sealed file size");
    for (auto page : pages)
      if (page >= size / kPage) throw std::out_of_range("page outside sealed file");
    auto* data = dst.mutable_data();
    py::gil_scoped_release release;
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<umbp::IoReadOp> ops;
    ops.reserve(pages.size());
#ifdef MORI_SPARSE_CCO_PROXY
    if (queue_) {
      int current;
      CheckHip(hipGetDevice(&current));
      if (current != device_) throw std::runtime_error("CCO queue device mismatch");
      if (failed_) throw std::runtime_error("CCO storage queue is unhealthy");
      // A wave fits in the drained ring. A launch failure cannot strand a polling host.
      for (size_t i = 0; i < pages.size();) {
        ReadWave batch{};
        batch.count = std::min<size_t>(kWave, pages.size() - i);
        std::copy_n(pages.data() + i, batch.count, batch.page);
        failed_ = true;
        PostReadWave<<<1, kWave, 0, hipStreamPerThread>>>(queue_->device_handle(), batch);
        CheckHip(hipGetLastError());
        CheckHip(hipStreamSynchronize(hipStreamPerThread));
        for (unsigned j = 0; j < batch.count; ++j) {
          std::array<uint8_t, cco::proxy::queue::kMaxMessageBytes> payload;
          uint32_t slot;
          size_t bytes;
          if (!queue_->pop(payload.data(), &slot, &bytes) || slot != j || bytes != sizeof(uint64_t))
            throw std::runtime_error("incomplete CCO storage descriptor");
          uint64_t page;
          std::memcpy(&page, payload.data(), sizeof(page));
          if (page != pages[i + slot]) throw std::runtime_error("unexpected CCO storage page");
          ops.push_back({fd, data + (i + slot) * kPage, kPage, page * kPage});
        }
        failed_ = false;
        i += batch.count;
      }
    } else
#endif
    {
      for (size_t i = 0; i < pages.size(); ++i)
        ops.push_back({fd, data + i * kPage, kPage, pages[i] * kPage});
    }
    if (aio_) {
      try {
        aio_->Read(ops);
      } catch (const LinuxAioPageReader::PendingIo&) {
        // Quarantine this one allocation until process exit if even io_destroy
        // fails. Outstanding reads must never write into a recycled tensor.
        (void)dst.release();
        throw;
      }
      return;
    }
    auto status = io_->ReadBatch(ops);
    if (!status.ok()) throw std::runtime_error(status.message());
  }

 private:
  std::unique_ptr<umbp::StorageIoDriver> io_;
  std::unique_ptr<LinuxAioPageReader> aio_;
  std::mutex mutex_;
#ifdef MORI_SPARSE_CCO_PROXY
  int device_ = -1;
  bool failed_ = false;
  std::unique_ptr<Queue> queue_;
#endif
};
}  // namespace

void RegisterSparseFileReader(pybind11::module_& m) {
  pybind11::class_<SparseFileReader>(m, "SparseFileReader")
      .def(pybind11::init<bool, const std::string&>(), pybind11::arg("via_cco"),
           pybind11::arg("driver"))
      .def(pybind11::init<bool, bool>(), pybind11::arg("via_cco"), pybind11::arg("use_ring"))
      .def("read", &SparseFileReader::Read, pybind11::arg("fd"), pybind11::arg("size"),
           pybind11::arg("pages"), pybind11::arg("destination").noconvert());
}
}  // namespace mori
