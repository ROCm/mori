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
#include <pybind11/operators.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>

#include "mori/io/io.hpp"
#include "src/pybind/mori.hpp"

namespace py = pybind11;

namespace mori {
namespace io {
// Fabric allocation helpers (defined in src/io/fabric/backend_impl.cpp).
// Forward-declared here to avoid pulling internal backend headers into pybind.
void* FabricMalloc(size_t size, int device);
void FabricFree(void* ptr);
namespace sim {
// Defined in src/io/sim/backend_impl.cpp.
bool IsEnabled();
std::map<std::string, double> ProfileValues(BackendType type);
}  // namespace sim
}  // namespace io

void RegisterMoriIo(pybind11::module_& m) {
  m.def("set_log_level", &mori::io::SetLogLevel);
  m.def("io_sim_enabled", &mori::io::sim::IsEnabled);
  m.def("io_sim_profile", &mori::io::sim::ProfileValues, py::arg("backend_type"));

  py::enum_<mori::io::BackendType>(m, "BackendType")
      .value("Unknown", mori::io::BackendType::Unknown)
      .value("XGMI", mori::io::BackendType::XGMI)
      .value("RDMA", mori::io::BackendType::RDMA)
      .value("TCP", mori::io::BackendType::TCP)
      .value("FABRIC", mori::io::BackendType::FABRIC)
      .value("OFI", mori::io::BackendType::OFI)
      .export_values();

  py::enum_<mori::io::MemoryLocationType>(m, "MemoryLocationType")
      .value("Unknown", mori::io::MemoryLocationType::Unknown)
      .value("CPU", mori::io::MemoryLocationType::CPU)
      .value("GPU", mori::io::MemoryLocationType::GPU)
      .export_values();

  py::enum_<mori::io::StatusCode>(m, "StatusCode")
      .value("SUCCESS", mori::io::StatusCode::SUCCESS)
      .value("INIT", mori::io::StatusCode::INIT)
      .value("IN_PROGRESS", mori::io::StatusCode::IN_PROGRESS)
      .value("ERR_INVALID_ARGS", mori::io::StatusCode::ERR_INVALID_ARGS)
      .value("ERR_NOT_FOUND", mori::io::StatusCode::ERR_NOT_FOUND)
      .value("ERR_RDMA_OP", mori::io::StatusCode::ERR_RDMA_OP)
      .value("ERR_BAD_STATE", mori::io::StatusCode::ERR_BAD_STATE)
      .value("ERR_GPU_OP", mori::io::StatusCode::ERR_GPU_OP)
      .export_values();

  py::enum_<mori::io::PollCqMode>(m, "PollCqMode")
      .value("POLLING", mori::io::PollCqMode::POLLING)
      .value("EVENT", mori::io::PollCqMode::EVENT);

  py::enum_<mori::io::PeerFailureReason>(m, "PeerFailureReason")
      .value("UNKNOWN", mori::io::PeerFailureReason::UNKNOWN)
      .value("PEER_UNREACHABLE", mori::io::PeerFailureReason::PEER_UNREACHABLE)
      .value("LOCAL_QP_ERROR", mori::io::PeerFailureReason::LOCAL_QP_ERROR)
      .value("LOCAL_PORT_DOWN", mori::io::PeerFailureReason::LOCAL_PORT_DOWN)
      .value("LOCAL_DEVICE_FATAL", mori::io::PeerFailureReason::LOCAL_DEVICE_FATAL)
      .value("LOCAL_CQ_ERROR", mori::io::PeerFailureReason::LOCAL_CQ_ERROR)
      .export_values();

  py::class_<mori::io::PeerFailureEvent>(m, "PeerFailureEvent")
      .def(py::init<>())
      .def_readonly("remote_engine_key", &mori::io::PeerFailureEvent::remoteEngineKey)
      .def_readonly("reason", &mori::io::PeerFailureEvent::reason)
      .def_readonly("qp_num", &mori::io::PeerFailureEvent::qpNum)
      .def_readonly("port_num", &mori::io::PeerFailureEvent::portNum)
      .def_readonly("device_name", &mori::io::PeerFailureEvent::deviceName)
      .def_readonly("detail", &mori::io::PeerFailureEvent::detail);

  py::class_<mori::io::FenceResult>(m, "FenceResult")
      .def(py::init<>())
      .def_readonly("supported", &mori::io::FenceResult::supported)
      .def_readonly("endpoints_fenced", &mori::io::FenceResult::endpointsFenced)
      .def_readonly("endpoints_failed", &mori::io::FenceResult::endpointsFailed)
      .def_readonly("transfers_failed", &mori::io::FenceResult::transfersFailed)
      .def_readonly("peer_known", &mori::io::FenceResult::peerKnown)
      .def_readonly("message", &mori::io::FenceResult::message)
      .def_property_readonly("ok", &mori::io::FenceResult::Ok);

  py::class_<mori::io::BackendConfig>(m, "BackendConfig");

  py::class_<mori::io::RdmaBackendConfig, mori::io::BackendConfig>(m, "RdmaBackendConfig")
      .def(py::init<int, int, int, mori::io::PollCqMode, bool, uint32_t, bool, size_t, int, int>(),
           py::arg("qp_per_transfer") = 1, py::arg("post_batch_size") = -1,
           py::arg("num_worker_threads") = -1,
           py::arg("poll_cq_mode") = mori::io::PollCqMode::POLLING,
           py::arg("enable_notification") = true, py::arg("notif_per_qp") = 1024,
           py::arg("enable_transfer_chunking") = false, py::arg("chunk_bytes") = 65536,
           py::arg("max_chunks_per_transfer") = 64, py::arg("num_nics_per_transfer") = 1)
      .def_readwrite("qp_per_transfer", &mori::io::RdmaBackendConfig::qpPerTransfer)
      .def_readwrite("post_batch_size", &mori::io::RdmaBackendConfig::postBatchSize)
      .def_readwrite("num_worker_threads", &mori::io::RdmaBackendConfig::numWorkerThreads)
      .def_readwrite("poll_cq_mode", &mori::io::RdmaBackendConfig::pollCqMode)
      .def_readwrite("enable_notification", &mori::io::RdmaBackendConfig::enableNotification)
      .def_readwrite("notif_per_qp", &mori::io::RdmaBackendConfig::notifPerQp)
      .def_readwrite("enable_transfer_chunking",
                     &mori::io::RdmaBackendConfig::enableTransferChunking)
      .def_readwrite("chunk_bytes", &mori::io::RdmaBackendConfig::chunkBytes)
      .def_readwrite("max_chunks_per_transfer", &mori::io::RdmaBackendConfig::maxChunksPerTransfer)
      .def_readwrite("num_nics_per_transfer", &mori::io::RdmaBackendConfig::numNicsPerTransfer)
      .def_readwrite("max_send_wr", &mori::io::RdmaBackendConfig::maxSendWr)
      .def_readwrite("max_cqe_num", &mori::io::RdmaBackendConfig::maxCqeNum)
      .def_readwrite("max_msg_sge", &mori::io::RdmaBackendConfig::maxMsgSge);

  py::enum_<mori::io::XgmiSdmaCopy>(m, "XgmiSdmaCopy")
      .value("OFF", mori::io::XgmiSdmaCopy::OFF)
      .value("PREFER", mori::io::XgmiSdmaCopy::PREFER)
      .value("REQUIRE", mori::io::XgmiSdmaCopy::REQUIRE);

  py::class_<mori::io::XgmiBackendConfig, mori::io::BackendConfig>(m, "XgmiBackendConfig")
      .def(py::init<int, int, mori::io::XgmiSdmaCopy, bool>(), py::arg("num_streams") = 64,
           py::arg("num_events") = 64, py::arg("sdma_copy") = mori::io::XgmiSdmaCopy::OFF,
           py::arg("sdma_relay") = false)
      .def_readwrite("sdma_relay", &mori::io::XgmiBackendConfig::sdmaRelay)
      .def_readwrite("sdma_copy", &mori::io::XgmiBackendConfig::sdmaCopy)
      .def_readwrite("num_streams", &mori::io::XgmiBackendConfig::numStreams)
      .def_readwrite("num_events", &mori::io::XgmiBackendConfig::numEvents);

  py::class_<mori::io::TcpBackendConfig, mori::io::BackendConfig>(m, "TcpBackendConfig")
      .def(py::init<>());

  py::class_<mori::io::FabricBackendConfig, mori::io::BackendConfig>(m, "FabricBackendConfig")
      .def(py::init<int, int>(), py::arg("num_streams") = 64, py::arg("num_events") = 64)
      .def_readwrite("num_streams", &mori::io::FabricBackendConfig::numStreams)
      .def_readwrite("num_events", &mori::io::FabricBackendConfig::numEvents);

  py::class_<mori::io::OfiBackendConfig, mori::io::BackendConfig>(m, "OfiBackendConfig")
      .def(py::init<>())
      .def(py::init<const std::string&, int>(), py::arg("provider"), py::arg("cq_batch") = 64)
      .def_readwrite("provider_hint", &mori::io::OfiBackendConfig::providerHint)
      .def_readwrite("cq_read_batch", &mori::io::OfiBackendConfig::cqReadBatch)
      .def_readwrite("mr_access_flags", &mori::io::OfiBackendConfig::mrAccessFlags);

  // Allocate/free GPU memory that is exportable over a UALink super-node fabric.
  // Returns the device pointer as an integer, suitable for register_memory().
  m.def(
      "fabric_alloc",
      [](size_t size, int device) -> uintptr_t {
        return reinterpret_cast<uintptr_t>(mori::io::FabricMalloc(size, device));
      },
      py::arg("size"), py::arg("device"));
  m.def(
      "fabric_free", [](uintptr_t ptr) { mori::io::FabricFree(reinterpret_cast<void*>(ptr)); },
      py::arg("ptr"));

  py::class_<mori::io::IOEngineConfig>(m, "IOEngineConfig")
      .def(py::init<std::string, uint16_t>(), py::arg("host") = "", py::arg("port") = 0)
      .def_readwrite("host", &mori::io::IOEngineConfig::host)
      .def_readwrite("port", &mori::io::IOEngineConfig::port);

  py::class_<mori::io::TransferStatus>(m, "TransferStatus")
      .def(py::init<>())
      .def("Code", &mori::io::TransferStatus::Code)
      .def("Message", &mori::io::TransferStatus::Message)
      .def("Update", &mori::io::TransferStatus::Update)
      .def("Init", &mori::io::TransferStatus::Init)
      .def("InProgress", &mori::io::TransferStatus::InProgress)
      .def("Succeeded", &mori::io::TransferStatus::Succeeded)
      .def("Failed", &mori::io::TransferStatus::Failed)
      .def("SetCode", &mori::io::TransferStatus::SetCode)
      .def("SetMessage", &mori::io::TransferStatus::SetMessage)
      .def("Wait", &mori::io::TransferStatus::Wait, py::call_guard<py::gil_scoped_release>())
      .def("WaitFor", &mori::io::TransferStatus::WaitFor, py::arg("timeout_ms") = -1,
           py::call_guard<py::gil_scoped_release>());

  py::class_<mori::io::EngineDesc>(m, "EngineDesc")
      .def_readonly("key", &mori::io::EngineDesc::key)
      .def_readonly("node_id", &mori::io::EngineDesc::nodeId)
      .def_readonly("hostname", &mori::io::EngineDesc::hostname)
      .def_readonly("host", &mori::io::EngineDesc::host)
      .def_readonly("port", &mori::io::EngineDesc::port)
      .def_readonly("pid", &mori::io::EngineDesc::pid)
      .def_readonly("incarnation", &mori::io::EngineDesc::incarnation)
      .def_property_readonly("backend_descs",
                             [](const mori::io::EngineDesc& d) {
                               py::dict out;
                               for (const auto& [type, blob] : d.backendDescs) {
                                 out[py::int_(static_cast<uint32_t>(type))] = py::bytes(
                                     reinterpret_cast<const char*>(blob.data()), blob.size());
                               }
                               return out;
                             })
      .def(pybind11::self == pybind11::self)
      .def("pack",
           [](const mori::io::EngineDesc& d) {
             msgpack::sbuffer buf;
             msgpack::pack(buf, d);
             return py::bytes(buf.data(), buf.size());
           })
      .def_static("unpack", [](const py::bytes& b) {
        Py_ssize_t len = PyBytes_Size(b.ptr());
        const char* data = PyBytes_AsString(b.ptr());
        auto out = msgpack::unpack(data, len);
        return out.get().as<mori::io::EngineDesc>();
      });

  py::class_<mori::io::MemoryDesc>(m, "MemoryDesc")
      .def(py::init<>())
      .def_readonly("engine_key", &mori::io::MemoryDesc::engineKey)
      .def_readonly("id", &mori::io::MemoryDesc::id)
      .def_readonly("device_id", &mori::io::MemoryDesc::deviceId)
      .def_readonly("device_bus_id", &mori::io::MemoryDesc::deviceBusId)
      .def_readonly("numa_node", &mori::io::MemoryDesc::numaNode)
      .def_property_readonly("data",
                             [](const mori::io::MemoryDesc& desc) -> uintptr_t {
                               return reinterpret_cast<uintptr_t>(desc.data);
                             })
      .def_readonly("size", &mori::io::MemoryDesc::size)
      .def_readonly("loc", &mori::io::MemoryDesc::loc)
      .def_property_readonly("ipc_handle",
                             [](const mori::io::MemoryDesc& desc) {
                               return py::bytes(desc.ipcHandle.data(), desc.ipcHandle.size());
                             })
      .def_property_readonly("fabric_handle",
                             [](const mori::io::MemoryDesc& desc) {
                               if (std::all_of(desc.fabricHandle.begin(), desc.fabricHandle.end(),
                                               [](char c) { return c == 0; })) {
                                 return py::bytes();
                               }
                               return py::bytes(desc.fabricHandle.data(), desc.fabricHandle.size());
                             })
      .def_readonly("vpod_id", &mori::io::MemoryDesc::vpodId)
      .def_readonly("vpod_ppod_id", &mori::io::MemoryDesc::vpodPpodId)
      .def_readonly("fabric_offset", &mori::io::MemoryDesc::fabricOffset)
      .def_readonly("fabric_alloc_size", &mori::io::MemoryDesc::fabricAllocSize)
      .def_readonly("fabric_reason", &mori::io::MemoryDesc::fabricReason)
      .def(pybind11::self == pybind11::self)
      .def("pack",
           [](const mori::io::MemoryDesc& d) {
             msgpack::sbuffer buf;
             msgpack::pack(buf, d);
             return py::bytes(buf.data(), buf.size());
           })
      .def_static("unpack", [](const py::bytes& b) {
        Py_ssize_t len = PyBytes_Size(b.ptr());
        const char* data = PyBytes_AsString(b.ptr());
        auto out = msgpack::unpack(data, len);
        return out.get().as<mori::io::MemoryDesc>();
      });

  // Engine and session calls can wait on a peer or on another thread, so none holds the GIL.
  py::class_<mori::io::IOEngineSession>(m, "IOEngineSession")
      .def("AllocateTransferUniqueId", &mori::io::IOEngineSession::AllocateTransferUniqueId,
           py::call_guard<py::gil_scoped_release>())
      .def("Read", &mori::io::IOEngineSession::Read, py::call_guard<py::gil_scoped_release>())
      .def("BatchRead", &mori::io::IOEngineSession::BatchRead,
           py::call_guard<py::gil_scoped_release>())
      .def("Write", &mori::io::IOEngineSession::Write, py::call_guard<py::gil_scoped_release>())
      .def("BatchWrite", &mori::io::IOEngineSession::BatchWrite,
           py::call_guard<py::gil_scoped_release>())
      .def("Alive", &mori::io::IOEngineSession::Alive, py::call_guard<py::gil_scoped_release>());

  py::class_<mori::io::IOEngine>(m, "IOEngine")
      .def(py::init<const mori::io::EngineKey&, const mori::io::IOEngineConfig&>(),
           py::call_guard<py::gil_scoped_release>())
      .def("GetEngineDesc", &mori::io::IOEngine::GetEngineDesc,
           py::call_guard<py::gil_scoped_release>())
      .def("CreateBackend", &mori::io::IOEngine::CreateBackend,
           py::call_guard<py::gil_scoped_release>())
      .def("RemoveBackend", &mori::io::IOEngine::RemoveBackend,
           py::call_guard<py::gil_scoped_release>())
      .def("RegisterRemoteEngine", &mori::io::IOEngine::RegisterRemoteEngine,
           py::call_guard<py::gil_scoped_release>())
      .def("DeregisterRemoteEngine", &mori::io::IOEngine::DeregisterRemoteEngine,
           py::call_guard<py::gil_scoped_release>())
      .def("RegisterMemory", &mori::io::IOEngine::RegisterMemory,
           py::call_guard<py::gil_scoped_release>())
      .def("DeregisterMemory", &mori::io::IOEngine::DeregisterMemory,
           py::call_guard<py::gil_scoped_release>())
      .def("AllocateTransferUniqueId", &mori::io::IOEngine::AllocateTransferUniqueId,
           py::call_guard<py::gil_scoped_release>())
      .def("Read", &mori::io::IOEngine::Read, py::call_guard<py::gil_scoped_release>())
      .def("BatchRead", &mori::io::IOEngine::BatchRead, py::call_guard<py::gil_scoped_release>())
      .def("BatchReadStrided", &mori::io::IOEngine::BatchReadStrided,
           py::call_guard<py::gil_scoped_release>())
      .def("Write", &mori::io::IOEngine::Write, py::call_guard<py::gil_scoped_release>())
      .def("BatchWrite", &mori::io::IOEngine::BatchWrite, py::call_guard<py::gil_scoped_release>())
      .def("CreateSession", &mori::io::IOEngine::CreateSession,
           py::call_guard<py::gil_scoped_release>())
      .def(
          "PopPeerFailure",
          [](mori::io::IOEngine& self) -> std::optional<mori::io::PeerFailureEvent> {
            mori::io::PeerFailureEvent event;
            if (!self.PopPeerFailure(&event)) return std::nullopt;
            return event;
          },
          py::call_guard<py::gil_scoped_release>())
      .def("FenceRemoteEngine", &mori::io::IOEngine::FenceRemoteEngine,
           py::call_guard<py::gil_scoped_release>())
      .def("UnfenceRemoteEngine", &mori::io::IOEngine::UnfenceRemoteEngine,
           py::call_guard<py::gil_scoped_release>())
      .def("PopInboundTransferStatus", &mori::io::IOEngine::PopInboundTransferStatus,
           py::call_guard<py::gil_scoped_release>())
      .def("WaitAll", &mori::io::IOEngine::WaitAll, py::arg("statuses"), py::arg("timeout_ms") = -1,
           py::call_guard<py::gil_scoped_release>())
      .def("LoadScatterGatherModule", &mori::io::IOEngine::LoadScatterGatherModule,
           py::call_guard<py::gil_scoped_release>())
      .def("LoadFabricCopyModule", &mori::io::IOEngine::LoadFabricCopyModule,
           py::call_guard<py::gil_scoped_release>());
}

}  // namespace mori
