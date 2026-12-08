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

// Python bindings of MORI M2N (RFC #952): the planner's layout check and the executor
// (attach, reshard, groups, prepare/bind/execute, check, detach). Torch-free: tensors
// arrive as raw device pointers and streams as hipStream_t values; mori.m2n wraps them
// for torch tensors.

#include <hip/hip_runtime.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "src/m2n/executor/executor.hpp"
#include "src/m2n/planner/layout.hpp"
#include "src/m2n/planner/planner.hpp"

namespace py = pybind11;
using mori::m2n::Binding;
using mori::m2n::Communicator;
using mori::m2n::Config;
using mori::m2n::Plan;
using mori::m2n::Result;
namespace planner = mori::m2n::planner;

namespace {

// A prepared plan is immutable and shared (the executor's bindings hold it too).
struct PyPlan {
  std::shared_ptr<const Plan> plan;
};

// Raises the Python exception for a result: ValueError for invalid arguments,
// NotImplementedError for unsupported cases, RuntimeError for the rest.
void Raise(Result r) {
  if (r == Result::kSuccess) return;
  const std::string msg = mori::m2n::LastError();
  switch (r) {
    case Result::kInvalidArgument:
      throw py::value_error(msg);
    case Result::kUnsupported:
      PyErr_SetString(PyExc_NotImplementedError, msg.c_str());
      throw py::error_already_set();
    case Result::kInvalidUsage:
      throw std::runtime_error("invalid usage: " + msg);
    case Result::kRemoteError:
      throw std::runtime_error("remote error: " + msg);
    default:
      throw std::runtime_error(msg);
  }
}

void Raise(const planner::Status& s) {
  if (s.ok()) return;
  if (s.code == planner::StatusCode::kUnsupported) {
    PyErr_SetString(PyExc_NotImplementedError, s.message.c_str());
    throw py::error_already_set();
  }
  throw py::value_error(s.message);
}

planner::TensorLayout MakeLayout(std::vector<uint64_t> localShape, uint32_t elementBytes,
                                 std::vector<int> meshDims, int startRank,
                                 std::vector<int> placements) {
  planner::TensorLayout t;
  t.localShape = std::move(localShape);
  t.elementBytes = elementBytes;
  t.mesh.dims = std::move(meshDims);
  t.mesh.startRank = startRank;
  t.placements = std::move(placements);
  return t;
}

}  // namespace

PYBIND11_MODULE(libmori_m2n_pybinds, m) {
  m.doc() = "MORI M2N: mesh-to-mesh tensor resharding over MORI-CCO (experimental)";
  m.attr("REPLICATE") = planner::kReplicate;
  m.attr("MAX_TENSOR_DIMS") = planner::kMaxTensorDims;
  m.attr("MAX_MESH_DIMS") = planner::kMaxMeshDims;

  py::class_<planner::TensorLayout>(
      m, "TensorLayout",
      "One side of a reshard: this rank's tile shape, the element "
      "width, the mesh (ranks [start_rank, start_rank + prod(mesh_dims)) "
      "row-major) and one placement per mesh axis (REPLICATE or the "
      "tensor dimension it shards).")
      .def(py::init(&MakeLayout), py::kw_only(), py::arg("local_shape"), py::arg("element_bytes"),
           py::arg("mesh_dims"), py::arg("start_rank"), py::arg("placements"))
      .def_readonly("local_shape", &planner::TensorLayout::localShape)
      .def_readonly("element_bytes", &planner::TensorLayout::elementBytes)
      .def_readonly("placements", &planner::TensorLayout::placements)
      .def_property_readonly("mesh_dims",
                             [](const planner::TensorLayout& t) { return t.mesh.dims; })
      .def_property_readonly("start_rank",
                             [](const planner::TensorLayout& t) { return t.mesh.startRank; })
      .def("__repr__", [](const planner::TensorLayout& t) {
        std::string s = "TensorLayout(local_shape=[";
        for (size_t i = 0; i < t.localShape.size(); ++i) {
          s += (i ? ", " : "") + std::to_string(t.localShape[i]);
        }
        s += "], element_bytes=" + std::to_string(t.elementBytes) + ", mesh_dims=[";
        for (size_t i = 0; i < t.mesh.dims.size(); ++i) {
          s += (i ? ", " : "") + std::to_string(t.mesh.dims[i]);
        }
        s += "], start_rank=" + std::to_string(t.mesh.startRank) + ", placements=[";
        for (size_t i = 0; i < t.placements.size(); ++i) {
          s += (i ? ", " : "") + std::to_string(t.placements[i]);
        }
        return s + "])";
      });

  // The local check: geometry and limits only. It cannot see what other ranks pass,
  // nor the capacity of buffers; the runtime stays authoritative for those.
  m.def(
      "check_layout",
      [](const planner::TensorLayout& src, const planner::TensorLayout& dst, int commSize) {
        std::shared_ptr<const planner::SetGeometry> g;
        Raise(planner::BuildGeometry({{src, dst}}, commSize, &g));
        planner::LogicalReshardPlan plan;
        Raise(planner::AssignOwners(g, {}, nullptr, &plan));
        std::vector<uint64_t> recv(static_cast<size_t>(commSize), 0);
        for (const planner::Fragment& f : g->fragments) recv[f.dstRank] += f.region.Bytes();
        py::dict d;
        d["fragments"] = g->fragments.size();
        d["bytes"] = g->totalBytes;
        d["send_bytes"] = planner::SendBytesPerRank(plan);
        d["recv_bytes"] = recv;
        d["global_shape"] =
            std::vector<uint64_t>(g->src[0].global, g->src[0].global + g->src[0].ndims);
        return d;
      },
      py::arg("src"), py::arg("dst"), py::arg("comm_size"),
      "Validates one reshard locally. Returns fragments, total bytes, per-rank send and receive "
      "bytes and the canonical global shape; raises ValueError for malformed or mismatched "
      "layouts and NotImplementedError beyond the planner's limits.");

  py::enum_<mori::m2n::executor::Transport>(m, "Transport")
      .value("LSA", mori::m2n::executor::kTransportLsa)
      .value("SDMA", mori::m2n::executor::kTransportSdma)
      .value("GDA", mori::m2n::executor::kTransportGda);

  py::class_<Config>(m, "Config")
      .def(py::init<>())
      .def_readwrite("chunk_bytes", &Config::chunkBytes)
      .def_readwrite("slots", &Config::slots)
      .def_readwrite("channels", &Config::channels)
      .def_readwrite("timeout_ms", &Config::timeoutMs)
      .def_readwrite("transport", &Config::transport);

  py::class_<PyPlan>(m, "Plan",
                     "A set of reshards prepared once from its layouts (Communicator.prepare); "
                     "bind it to tiles, then execute the binding.")
      .def("__len__", [](const PyPlan& p) { return p.plan->size(); })
      .def_property_readonly("send_bytes", [](const PyPlan& p) { return p.plan->sendBytes(); })
      .def_property_readonly("recv_bytes", [](const PyPlan& p) { return p.plan->recvBytes(); });

  py::class_<Communicator, std::unique_ptr<Communicator>>(m, "Communicator")
      .def_static(
          "attach",
          [](uintptr_t comm, int rank, int worldSize, const Config& config) {
            std::unique_ptr<Communicator> c;
            Result r;
            {
              // Collective: every rank's thread must be able to run while this one waits.
              py::gil_scoped_release release;
              r = Communicator::Attach(reinterpret_cast<mori::cco::ccoComm*>(comm), rank, worldSize,
                                       config, &c);
            }
            Raise(r);
            return c;
          },
          py::arg("comm"), py::arg("rank"), py::arg("world_size"), py::arg("config"),
          "Collective: attach to a CCO communicator (its ccoComm* as an int).")
      .def(
          "reshard",
          [](Communicator& c, const planner::TensorLayout& src, uintptr_t srcPtr,
             const planner::TensorLayout& dst, uintptr_t dstPtr, uintptr_t stream) {
            Result r;
            {
              py::gil_scoped_release release;
              r = c.Reshard({src, reinterpret_cast<void*>(srcPtr)},
                            {dst, reinterpret_cast<void*>(dstPtr)},
                            reinterpret_cast<hipStream_t>(stream));
            }
            Raise(r);
          },
          py::arg("src"), py::arg("src_ptr"), py::arg("dst"), py::arg("dst_ptr"), py::arg("stream"),
          "Stream-ordered reshard of one tensor; recorded instead inside a group.")
      .def(
          "prepare",
          [](Communicator& c,
             const std::vector<std::pair<planner::TensorLayout, planner::TensorLayout>>& entries) {
            std::vector<planner::ReshardEntry> set;
            set.reserve(entries.size());
            for (const auto& e : entries) set.push_back({e.first, e.second});
            std::shared_ptr<const Plan> plan;
            Result r;
            {
              py::gil_scoped_release release;
              r = c.Prepare(std::move(set), &plan);
            }
            Raise(r);
            return PyPlan{std::move(plan)};
          },
          py::arg("entries"),
          "Plans a set of (src, dst) layouts once, without tensors. Local: no traffic. Every "
          "rank prepares the same set.")
      .def(
          "bind",
          [](Communicator& c, const PyPlan& plan, const std::vector<uintptr_t>& srcPtrs,
             const std::vector<uintptr_t>& dstPtrs) {
            std::vector<const void*> srcs(srcPtrs.size());
            std::vector<void*> dsts(dstPtrs.size());
            for (size_t i = 0; i < srcs.size(); ++i)
              srcs[i] = reinterpret_cast<const void*>(srcPtrs[i]);
            for (size_t i = 0; i < dsts.size(); ++i) dsts[i] = reinterpret_cast<void*>(dstPtrs[i]);
            Binding* b = nullptr;
            Result r;
            {
              py::gil_scoped_release release;
              r = c.Bind(plan.plan, srcs, dsts, &b);
            }
            Raise(r);
            return reinterpret_cast<uintptr_t>(b);
          },
          py::arg("plan"), py::arg("src_ptrs"), py::arg("dst_ptrs"),
          "Builds and uploads the plan's tables for these tiles (device pointers, 0 where this "
          "rank holds none); returns the binding's handle.")
      .def(
          "execute",
          [](Communicator& c, uintptr_t binding, uintptr_t stream) {
            Result r;
            {
              py::gil_scoped_release release;
              r = c.Execute(reinterpret_cast<Binding*>(binding),
                            reinterpret_cast<hipStream_t>(stream));
            }
            Raise(r);
          },
          py::arg("binding"), py::arg("stream"),
          "Stream-ordered: one launch of a bound plan. Not inside a group.")
      .def(
          "unbind",
          [](Communicator& c, uintptr_t binding) {
            Result r;
            {
              py::gil_scoped_release release;
              r = c.Unbind(reinterpret_cast<Binding*>(binding));
            }
            Raise(r);
          },
          py::arg("binding"), "Waits for the binding's executions, then releases its tables.")
      .def(
          "check",
          [](Communicator& c) {
            Result r;
            {
              py::gil_scoped_release release;
              r = c.Check();
            }
            Raise(r);
          },
          "After the streams synchronized: raises RuntimeError if a kernel recorded a failure.")
      .def(
          "detach",
          [](Communicator& c) {
            Result r;
            {
              py::gil_scoped_release release;
              r = c.Detach();
            }
            Raise(r);
          },
          "Collective: release the staging window and the DevComm.")
      .def_property_readonly("rank", &Communicator::rank)
      .def_property_readonly("world_size", &Communicator::worldSize)
      .def_property_readonly("window_bytes",
                             [](const Communicator& c) { return c.layout().totalBytes; });

  m.def("group_start", [] { Raise(mori::m2n::GroupStart()); });
  m.def("group_end", [] {
    Result r;
    {
      py::gil_scoped_release release;
      r = mori::m2n::GroupEnd();
    }
    Raise(r);
  });
  m.def("group_abort", [] { Raise(mori::m2n::GroupAbort()); });
  m.def("last_error", [] { return std::string(mori::m2n::LastError()); });
}
