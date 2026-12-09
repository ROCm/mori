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

// Python client for UMBP L1 block pools. Its own module, with only the L1
// proto in it, so an engine process loads nothing else of UMBP.

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "umbp/l1/l1_fabric.h"
#include "umbp/l1/l1_service.h"

namespace py = pybind11;
using namespace mori::umbp::l1;

namespace {

class FetchInDoubtError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

void Check(const Status& status) {
  if (!status.ok) throw std::runtime_error(status.error);
}

py::list BytesList(const std::vector<std::string>& values) {
  py::list out;
  for (const std::string& value : values) out.append(py::bytes(value));
  return out;
}

}  // namespace

PYBIND11_MODULE(mori_umbp_l1, m) {
  m.doc() = "Client for UMBP-owned L1 (GPU) KV block pools";
  m.attr("OP_HOLD") = static_cast<uint32_t>(OpKind::kHold);
  m.attr("OP_RELEASE") = static_cast<uint32_t>(OpKind::kRelease);
  m.attr("OP_PUBLISH") = static_cast<uint32_t>(OpKind::kPublish);
  // Deprecated, and not to be changed again. MORI reads neither number:
  // `mori.umbp_l1.require_native_l1_support` tests for `export_fabric_memory`,
  // and `bind_layout` reads the second only as a flag (present and nonzero:
  // identities are forwarded). Delete both once no caller compares them.
  //
  // The first one is 2 because that is what ATOM main compares it with, for
  // equality. #1119 had raised it to 3 for multipart pools and named layouts,
  // which only added keyword arguments to the interface of 2, and ATOM main
  // with `transport: fabric` stopped starting. A caller that compares it with
  // 3 has to drop that check.
  m.attr("NATIVE_L1_FABRIC_VERSION") = 2;
  m.attr("NATIVE_L1_NAMED_LAYOUT_VERSION") = 1;
  py::register_exception<FetchInDoubtError>(m, "FetchInDoubtError", PyExc_RuntimeError);

  py::class_<L1Client>(m, "L1Client")
      .def(py::init<const std::string&>(), py::arg("address"))
      .def(
          "attach",
          [](L1Client& client, const std::string& pool_id, const std::string& group, int device,
             uint64_t bytes, const py::bytes& external_handle, uint64_t external_offset,
             uint32_t part, uint32_t num_parts, const std::string& external_kind) {
            ExternalMemory external{std::string(external_handle), external_offset, external_kind};
            const PartSpec spec{part, num_parts};
            AttachResult result;
            {
              py::gil_scoped_release release;
              result = client.Attach(pool_id, group, device, bytes, external, spec);
            }
            Check(result.status);
            return py::make_tuple(result.memory.kind, py::bytes(result.memory.handle), result.bytes,
                                  result.created);
          },
          py::arg("pool_id"), py::arg("group"), py::arg("device"), py::arg("bytes"),
          py::arg("external_handle") = py::bytes(), py::arg("external_offset") = 0,
          py::arg("part") = 0, py::arg("num_parts") = 1, py::arg("external_kind") = "",
          "Create or re-attach a pool. Returns (handle_kind, handle, bytes, created). With "
          "`external_handle` (a hip_ipc handle of the caller's allocation; on the host test "
          "server, its 8-byte address) the pool adopts that memory at `external_offset` "
          "instead of allocating: the server neither zeroes nor frees it. With `num_parts` > 1 "
          "this is part `part` of a pool over several allocations that share one slot table. "
          "FABRIC callers pass external_kind='hip_fabric' and an "
          "export_fabric_memory descriptor; multipart FABRIC supports named layouts.")
      .def(
          "bind_layout",
          [](L1Client& client, const std::string& pool_id, uint32_t num_slots,
             const std::vector<std::pair<uint64_t, uint64_t>>& regions, uint32_t part,
             const std::vector<std::string>& identities) {
            Layout layout;
            layout.num_slots = num_slots;
            if (!identities.empty() && identities.size() != regions.size())
              throw py::value_error("one identity is required for every region");
            for (size_t i = 0; i < regions.size(); ++i) {
              layout.regions.push_back(Region{regions[i].first, regions[i].second,
                                              identities.empty() ? "" : identities[i]});
            }
            Status status;
            {
              py::gil_scoped_release release;
              status = client.BindLayout(pool_id, layout, part);
            }
            Check(status);
          },
          py::arg("pool_id"), py::arg("num_slots"), py::arg("regions"), py::arg("part") = 0,
          py::arg("identities") = std::vector<std::string>{},
          "Declare the slot layout of a part as (offset, unit_bytes) regions.")
      .def(
          "open",
          [](L1Client& client, const std::string& pool_id) {
            OpenResult result;
            {
              py::gil_scoped_release release;
              result = client.Open(pool_id);
            }
            Check(result.status);
            return result.num_slots;
          },
          py::arg("pool_id"), "Take over slot management; every slot becomes vacant.")
      .def(
          "allocate",
          [](L1Client& client, const std::string& pool_id, uint32_t count, uint32_t min_count) {
            AllocateResult result;
            {
              py::gil_scoped_release release;
              result = client.Allocate(pool_id, count, min_count);
            }
            Check(result.status);
            return py::make_tuple(result.slots, BytesList(result.evicted_keys));
          },
          py::arg("pool_id"), py::arg("count"), py::arg("min_count"),
          "Up to count slots, evicting cached content only to reach min_count. "
          "Returns (slots, evicted_keys).")
      .def(
          "reserve",
          [](L1Client& client, const std::string& pool_id, uint32_t count, uint32_t min_count) {
            AllocateResult result;
            {
              py::gil_scoped_release release;
              result = client.Reserve(pool_id, count, min_count);
            }
            Check(result.status);
            return py::make_tuple(result.slots, BytesList(result.evicted_keys), result.reservation,
                                  result.pending_slots);
          },
          py::arg("pool_id"), py::arg("count"), py::arg("min_count"),
          "Return (slots, evicted_keys, reservation, pending_slots). Call wait_writable "
          "before overwriting or releasing any pending slot.")
      .def(
          "wait_writable",
          [](L1Client& client, const std::string& pool_id, uint64_t reservation,
             const std::vector<uint32_t>& slots, bool drop_queued) {
            Status status;
            {
              py::gil_scoped_release release;
              status = client.WaitWritable(pool_id, reservation, slots, drop_queued);
            }
            Check(status);
          },
          py::arg("pool_id"), py::arg("reservation"), py::arg("slots"),
          py::arg("drop_queued") = false,
          "For immediate reuse, drop_queued can skip unstarted victim saves. Always wait for "
          "in-flight reads. On error keep the slots held and untouched.")
      .def(
          "apply",
          [](L1Client& client, const std::string& pool_id, const std::vector<uint32_t>& kinds,
             const std::vector<uint32_t>& slots, const std::vector<std::string>& keys,
             uint64_t stamp) {
            if (kinds.size() != slots.size()) {
              throw std::invalid_argument("kinds and slots differ in length");
            }
            std::vector<Op> ops;
            ops.reserve(kinds.size());
            size_t next_key = 0;
            for (size_t i = 0; i < kinds.size(); ++i) {
              Op op;
              op.kind = static_cast<OpKind>(kinds[i]);
              op.slot = slots[i];
              if (op.kind == OpKind::kPublish) {
                if (next_key >= keys.size()) throw std::invalid_argument("a publish has no key");
                op.key = keys[next_key++];
              }
              ops.push_back(std::move(op));
            }
            Status status;
            {
              py::gil_scoped_release release;
              status = client.Apply(pool_id, ops, stamp);
            }
            Check(status);
          },
          py::arg("pool_id"), py::arg("kinds"), py::arg("slots"), py::arg("keys"),
          py::arg("stamp") = 0,
          "Apply hold / release / publish ops in order; keys has one entry per publish. "
          "Slots published or released stay unsettled until commit(stamp or later).")
      .def(
          "commit",
          [](L1Client& client, const std::string& pool_id, uint64_t committed, uint32_t part,
             uint32_t timeout_ms) {
            Status status;
            {
              py::gil_scoped_release release;
              status = client.Commit(pool_id, committed, part, timeout_ms);
            }
            Check(status);
          },
          py::arg("pool_id"), py::arg("committed"), py::arg("part") = 0,
          py::arg("timeout_ms") = 120000,
          "The device of part `part` has finished every write before `committed`. "
          "timeout_ms bounds RPC waiting; a timeout does not establish cancellation or drain.")
      .def(
          "fetch",
          [](L1Client& client, const std::string& pool_id, const std::vector<std::string>& keys,
             const std::vector<uint32_t>& dst_slots, bool probe_only) {
            FetchOptions options;
            options.dst_slots = dst_slots;
            options.probe_only = probe_only;
            FetchResult result;
            {
              py::gil_scoped_release release;
              result = client.Fetch(pool_id, keys, options);
            }
            if (result.completion_unknown) throw FetchInDoubtError(result.status.error);
            Check(result.status);
            return py::make_tuple(result.slots, BytesList(result.evicted_keys), result.copied_slots,
                                  result.copied_bytes, result.copy_micros, result.available);
          },
          py::arg("pool_id"), py::arg("keys"), py::arg("dst_slots") = std::vector<uint32_t>{},
          py::arg("probe_only") = false,
          "Returns (slots, evicted_keys, copied_slots, copied_bytes, copy_micros, available). "
          "With `dst_slots` keys land in those held slots and nothing is evicted or "
          "indexed; with `probe_only` nothing is copied and `available` counts the "
          "leading keys the group holds.")
      .def(
          "clear",
          [](L1Client& client, const std::string& pool_id) {
            Status status;
            {
              py::gil_scoped_release release;
              status = client.Clear(pool_id);
            }
            Check(status);
          },
          py::arg("pool_id"))
      .def(
          "detach",
          [](L1Client& client, const std::string& pool_id) {
            Status status;
            {
              py::gil_scoped_release release;
              status = client.Detach(pool_id);
            }
            Check(status);
          },
          py::arg("pool_id"))
      .def("stats", [](L1Client& client) {
        std::vector<PoolStats> pools;
        Status status;
        {
          py::gil_scoped_release release;
          status = client.Stats(&pools);
        }
        Check(status);
        py::list out;
        for (const PoolStats& stats : pools) {
          py::dict d;
          d["pool_id"] = stats.pool_id;
          d["group"] = stats.group;
          d["device"] = stats.device;
          d["bytes"] = stats.bytes;
          d["parts"] = stats.parts;
          d["num_slots"] = stats.num_slots;
          d["held"] = stats.held;
          d["cached"] = stats.cached;
          d["vacant"] = stats.vacant;
          d["evicted"] = stats.evicted;
          d["fetched_in_slots"] = stats.fetched_in_slots;
          d["fetched_in_bytes"] = stats.fetched_in_bytes;
          d["served_out_slots"] = stats.served_out_slots;
          d["copy_micros"] = stats.copy_micros;
          d["written_back_slots"] = stats.written_back_slots;
          d["written_ahead_slots"] = stats.written_ahead_slots;
          d["loaded_slots"] = stats.loaded_slots;
          d["lost_slots"] = stats.lost_slots;
          d["dropped_queued_slots"] = stats.dropped_queued_slots;
          d["tier_micros"] = stats.tier_micros;
          d["published_slots"] = stats.published_slots;
          d["offered_slots"] = stats.offered_slots;
          d["unstored_slots"] = stats.unstored_slots;
          d["store_released_slots"] = stats.store_released_slots;
          d["store_dropped_held_slots"] = stats.store_dropped_held_slots;
          d["store_dropped_keys"] = stats.store_dropped_keys;
          d["peer_held_ahead_slots"] = stats.peer_held_ahead_slots;
          d["peer_held_evictions"] = stats.peer_held_evictions;
          d["peer_holds_calls"] = stats.peer_holds_calls;
          d["peer_holds_keys"] = stats.peer_holds_keys;
          d["store_rechecked_slots"] = stats.store_rechecked_slots;
          d["store_recheck_missing_slots"] = stats.store_recheck_missing_slots;
          d["store_recheck_touched_slots"] = stats.store_recheck_touched_slots;
          d["store_rechecked_at_eviction_slots"] = stats.store_rechecked_at_eviction_slots;
          d["store_unchecked_evictions"] = stats.store_unchecked_evictions;
          d["store_dedup_slots"] = stats.store_dedup_slots;
          d["store_dedup_refreshed_slots"] = stats.store_dedup_refreshed_slots;
          d["store_dedup_rewritten_slots"] = stats.store_dedup_rewritten_slots;
          d["store_dedup_unconfirmed_slots"] = stats.store_dedup_unconfirmed_slots;
          out.append(std::move(d));
        }
        return out;
      });

  // A server over host memory, for tests that exercise a client without a GPU.
  py::class_<L1Server>(m, "HostTestServer")
      .def(py::init([](const std::string& address) {
             return std::make_unique<L1Server>(address, MakeHostMemoryApi());
           }),
           py::arg("address"))
      .def("ok", &L1Server::ok);

  m.def(
      "export_fabric_memory",
      [](uintptr_t ptr, uint64_t bytes, int device) {
        ExportedMemory exported;
        std::string error;
        bool ok;
        {
          py::gil_scoped_release release;
          ok = ExportFabricMemory(device, reinterpret_cast<void*>(ptr), bytes, &exported, &error);
        }
        if (!ok) throw std::runtime_error(error);
        return py::bytes(exported.handle);
      },
      py::arg("ptr"), py::arg("bytes"), py::arg("device"),
      "Export native HBM allocated with mori.io.make_fabric_mem_pool; caller retains ownership.");

  m.def(
      "start_fabric_server",
      [](const std::string& address, const std::vector<std::string>& peers,
         const std::string& kernel_path) {
        py::gil_scoped_release release;
        auto server = std::make_unique<L1Server>(address, MakeFabricMemoryApi(kernel_path), peers);
        if (!server->ok()) throw std::runtime_error("could not start native L1 FABRIC server");
        return server;
      },
      py::arg("address"), py::arg("peers") = std::vector<std::string>{},
      py::arg("kernel_path") = "",
      "Start the L1-only FABRIC service; retain the returned server for its lifetime.");
}
