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
#include "src/io/sim/backend_impl.hpp"

#include <arpa/inet.h>
#include <netinet/tcp.h>
#include <sys/epoll.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <msgpack.hpp>
#include <set>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <utility>

#include "mori/application/transport/rdma/rdma.hpp"
#include "mori/io/env.hpp"
#include "mori/io/logging.hpp"
#include "mori/utils/env_utils.hpp"
#include "mori/utils/flat_yaml.hpp"
#include "src/io/rdma/backend_impl.hpp"

namespace mori {
namespace io {

namespace {

std::optional<double> ParseNonNegativeDouble(const char* raw) {
  errno = 0;
  char* end = nullptr;
  double v = std::strtod(raw, &end);
  if (errno != 0 || end == raw || *end != '\0' || !std::isfinite(v) || v < 0) return std::nullopt;
  return v;
}

std::optional<double> ParsePositiveDouble(const char* raw) {
  auto v = ParseNonNegativeDouble(raw);
  if (!v.has_value() || *v == 0) return std::nullopt;
  return v;
}

std::optional<BackendType> ParseSimBackendType(const char* raw) {
  using mori::env::detail::EqualsIgnoreCase;
  if (EqualsIgnoreCase(raw, "rdma")) return BackendType::RDMA;
  if (EqualsIgnoreCase(raw, "tcp")) return BackendType::TCP;
  if (EqualsIgnoreCase(raw, "xgmi")) return BackendType::XGMI;
  return std::nullopt;
}

/* ---------------------------------------------------------------------------------------------- */
/*                                     Simulated control plane                                    */
/* ---------------------------------------------------------------------------------------------- */
// Frame: 1-byte type, 4-byte big-endian body length, msgpack body. Both ends are SimBackends.
enum class SimMsgType : uint8_t {
  AskMemory = 1,
  AskMemoryReply = 2,
  Notif = 3,
  // Reply to AskMemory from an engine that has fenced the asker, as RdmaBackend's Fenced.
  Fenced = 4,
};

struct SimAskMemory {
  EngineKey asker;
  MemoryUniqueId id{0};
  MSGPACK_DEFINE(asker, id);
};

struct SimAskMemoryReply {
  MemoryUniqueId id{0};
  bool found{false};
  uint64_t size{0};
  MSGPACK_DEFINE(id, found, size);
};

struct SimNotif {
  EngineKey sender;
  TransferUniqueId id{0};
  int totalNum{1};
  MSGPACK_DEFINE(sender, id, totalNum);
};

constexpr uint32_t kMaxSimMsgBytes = 1 << 20;
constexpr size_t kMaxPendingFailures = 1024;

class SimPeerClosed : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// The peer answered with Fenced: it refuses this engine until it unfences it.
class SimFencedByPeer : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// Nagle would hold a message back until the peer acknowledges the one before, up to 40 ms.
void SendAtOnce(int fd) {
  const int one = 1;
  setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
}

template <typename T>
void WriteSimMsg(int fd, SimMsgType type, const T& body) {
  msgpack::sbuffer buf;
  msgpack::pack(buf, body);
  std::vector<char> frame(5 + buf.size());
  frame[0] = static_cast<char>(type);
  uint32_t len = htonl(static_cast<uint32_t>(buf.size()));
  std::memcpy(frame.data() + 1, &len, sizeof(len));
  std::memcpy(frame.data() + 5, buf.data(), buf.size());
  application::TCPEndpoint ep({fd, {}});
  if (ep.Send(frame.data(), frame.size()) != 0) {
    throw std::system_error(errno, std::generic_category(), "sim control-plane send");
  }
}

std::pair<SimMsgType, std::vector<char>> ReadSimMsg(int fd) {
  application::TCPEndpoint ep({fd, {}});
  char hdr[5];
  size_t got = 0;
  int rc = ep.Recv(hdr, sizeof(hdr), &got);
  if (rc == 1 && got == 0) throw SimPeerClosed("peer closed the connection");
  if (rc != 0) throw std::system_error(errno, std::generic_category(), "sim control-plane recv");
  uint32_t len = 0;
  std::memcpy(&len, hdr + 1, sizeof(len));
  len = ntohl(len);
  if (len > kMaxSimMsgBytes) {
    throw std::runtime_error("sim control-plane message of " + std::to_string(len) +
                             " bytes exceeds limit");
  }
  std::vector<char> body(len);
  if (len > 0 && ep.Recv(body.data(), len) != 0) {
    throw std::system_error(errno, std::generic_category(), "sim control-plane recv body");
  }
  return {static_cast<SimMsgType>(hdr[0]), std::move(body)};
}

template <typename T>
T UnpackSimMsg(const std::vector<char>& body) {
  auto out = msgpack::unpack(body.data(), body.size());
  return out.get().as<T>();
}

bool InBounds(size_t offset, size_t size, size_t limit) {
  return offset <= limit && size <= limit - offset;
}

std::chrono::nanoseconds ToNs(double ns) {
  return std::chrono::nanoseconds(static_cast<int64_t>(std::llround(ns)));
}

}  // namespace

namespace sim {

bool IsEnabled() { return mori::env::IsEnvVarEnabled("MORI_IO_SIM_ENABLE"); }

BackendType ResolveBackendType(BackendType requested) {
  // Only the RDMA request is remapped: it is the one inference engines make for KV transfer.
  if (requested != BackendType::RDMA) return requested;
  BackendType type = requested;
  env::Override("MORI_IO_SIM_BACKEND", type, ParseSimBackendType);
  return type;
}

std::string BackendTypeName(BackendType type) {
  switch (type) {
    case BackendType::XGMI:
      return "XGMI";
    case BackendType::RDMA:
      return "RDMA";
    case BackendType::TCP:
      return "TCP";
    case BackendType::FABRIC:
      return "FABRIC";
    case BackendType::OFI:
      return "OFI";
    default:
      return "Unknown";
  }
}

namespace {

const std::set<std::string> kCatalogKeys = {"backend", "gpu", "nic", "bandwidth_gbps", "latency_us",
                                            "per_segment_ns", "per_op_us", "qp_per_transfer",
                                            "num_worker_threads", "post_on_host",
                                            // Free text.
                                            "hardware", "measured", "notes"};

struct ProfileEntry {
  double gbps, latencyUs, segmentNs, opUs;
  int qpPerTransfer, numWorkerThreads;
  std::string source;
  bool postOnHost{false};
};

// XGMI timing belongs to a GPU, RDMA and TCP timing to a NIC.
std::string HardwareKey(const std::string& backend) { return backend == "xgmi" ? "gpu" : "nic"; }

// (backend, GPU or NIC name) -> timing.
using Catalog = std::map<std::pair<std::string, std::string>, ProfileEntry>;

// Validates every entry; an entry replaces one with the same backend and hardware from an
// earlier source.
void AddToCatalog(Catalog& catalog, const std::vector<yaml::FlatMap>& entries,
                  const std::string& source) {
  std::set<std::pair<std::string, std::string>> seen;
  for (size_t i = 0; i < entries.size(); ++i) {
    const yaml::FlatMap& e = entries[i];
    const std::string where = source + ": entry " + std::to_string(i + 1);
    yaml::CheckKeys(e, kCatalogKeys, where);
    std::string backend = yaml::GetString(e, "backend");
    if (backend != "rdma" && backend != "tcp" && backend != "xgmi") {
      throw std::runtime_error(where + ": backend must be rdma, tcp or xgmi, got '" + backend +
                               "'");
    }
    const std::string key = HardwareKey(backend);
    const std::string otherKey = key == "gpu" ? "nic" : "gpu";
    if (e.count(otherKey)) {
      throw std::runtime_error(where + ": a " + backend + " entry names a " + key + ", not a " +
                               otherKey);
    }
    std::string hardware = yaml::GetString(e, key);
    if (hardware.empty()) throw std::runtime_error(where + ": missing " + key);
    for (const char* field : {"bandwidth_gbps", "latency_us", "per_segment_ns", "per_op_us"}) {
      if (e.count(field) == 0) throw std::runtime_error(where + ": missing " + field);
    }
    ProfileEntry p{yaml::GetDouble(e, "bandwidth_gbps", 0, where),
                   yaml::GetDouble(e, "latency_us", 0, where),
                   yaml::GetDouble(e, "per_segment_ns", 0, where),
                   yaml::GetDouble(e, "per_op_us", 0, where),
                   static_cast<int>(yaml::GetInt(e, "qp_per_transfer", -1, where)),
                   static_cast<int>(yaml::GetInt(e, "num_worker_threads", -1, where)),
                   source};
    p.postOnHost = yaml::GetInt(e, "post_on_host", 0, where) != 0;
    if (!(p.gbps > 0) || p.latencyUs < 0 || p.segmentNs < 0 || p.opUs < 0) {
      throw std::runtime_error(where + ": bandwidth must be positive and costs non-negative");
    }
    if (!seen.emplace(backend, hardware).second) {
      throw std::runtime_error(where + ": second " + backend + " entry for " + key + " " +
                               hardware);
    }
    catalog[{backend, hardware}] = p;
  }
}

Catalog LoadCatalog() {
  Catalog catalog;
  std::stringstream paths(mori::env::GetString("MORI_IO_SIM_CATALOG").value_or(""));
  for (std::string path; std::getline(paths, path, ',');) {
    if (!path.empty()) AddToCatalog(catalog, yaml::LoadFlatList(path), path);
  }
  return catalog;
}

std::string KnownHardware(const Catalog& catalog, const std::string& key) {
  std::set<std::string> names;
  for (const auto& item : catalog) {
    if (HardwareKey(item.first.first) == key) names.insert(item.first.second);
  }
  std::string list;
  for (const std::string& name : names) list += (list.empty() ? "" : ", ") + name;
  return list.empty() ? "none" : list;
}

}  // namespace

LinkProfile LoadLinkProfile(BackendType type) {
  // Uncalibrated guesses, for hardware the catalog does not have: a 400G RoCE NIC, kernel TCP on
  // a 100G NIC, one MI3xx XGMI link.
  ProfileEntry p{45.0, 5.0, 20.0, 0.0, -1, -1, ""};
  if (type == BackendType::TCP) {
    p = {10.0, 30.0, 200.0, 0.0, -1, -1, ""};
  } else if (type == BackendType::XGMI) {
    p = {50.0, 10.0, 0.0, 0.0, -1, -1, ""};
  }
  LinkProfile out;

  std::string backend = BackendTypeName(type);
  std::transform(backend.begin(), backend.end(), backend.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  const std::string key = HardwareKey(backend);
  const std::string var = key == "gpu" ? "MORI_IO_SIM_GPU" : "MORI_IO_SIM_NIC";
  Catalog catalog = LoadCatalog();
  std::string hardware = mori::env::GetString(var.c_str()).value_or("");
  if (hardware.empty()) {
    out.source = "uncalibrated defaults: " + var + " is not set (the catalog has " +
                 KnownHardware(catalog, key) + ")";
  } else if (auto it = catalog.find({backend, hardware}); it != catalog.end()) {
    p = it->second;
    out.calibrated = true;
    out.source = key + " " + hardware + " (" + p.source + ")";
  } else {
    bool known = false;
    for (const auto& item : catalog) {
      known |= HardwareKey(item.first.first) == key && item.first.second == hardware;
    }
    if (!known) {
      throw std::runtime_error(var + "=" + hardware + " is not in MORI_IO_SIM_CATALOG, which has " +
                               KnownHardware(catalog, key));
    }
    out.source = "uncalibrated defaults: the catalog has no " + backend + " entry for " + key +
                 " " + hardware;
  }

  const std::string prefix = "MORI_IO_SIM_" + BackendTypeName(type);
  std::optional<double> gbps;
  env::Override((prefix + "_BW_GBPS").c_str(), gbps, ParsePositiveDouble);
  out.bandwidthGiven = out.calibrated || gbps.has_value();
  p.gbps = gbps.value_or(p.gbps);
  env::Override((prefix + "_LATENCY_US").c_str(), p.latencyUs, ParseNonNegativeDouble);
  env::Override((prefix + "_SEGMENT_NS").c_str(), p.segmentNs, ParseNonNegativeDouble);
  env::Override((prefix + "_OP_US").c_str(), p.opUs, ParseNonNegativeDouble);
  env::Override((prefix + "_POST_ON_HOST").c_str(), p.postOnHost, mori::env::detail::ParseBool);

  out.bytesPerNs = p.gbps;
  out.latency = ToNs(p.latencyUs * 1000.0);
  out.perSegment = ToNs(p.segmentNs);
  out.perOp = ToNs(p.opUs * 1000.0);
  out.postOnHost = p.postOnHost;
  out.measuredQpPerTransfer = p.qpPerTransfer;
  out.measuredNumWorkerThreads = p.numWorkerThreads;
  return out;
}

std::map<std::string, double> ProfileValues(BackendType type) {
  LinkProfile p = LoadLinkProfile(type);
  return {{"bw_gbps", p.bytesPerNs},
          {"latency_us", p.latency.count() / 1e3},
          {"per_segment_ns", static_cast<double>(p.perSegment.count())},
          {"per_op_us", p.perOp.count() / 1e3},
          {"post_on_host", p.postOnHost ? 1.0 : 0.0}};
}

namespace {

// backendDescs key of the place, which belongs to no backend.
constexpr BackendType kPlace = BackendType::Unknown;

uint64_t PlaceOf(const MemoryDesc& desc) {
  uint64_t place = 0;
  auto it = desc.backendDescs.find(kPlace);
  if (it != desc.backendDescs.end() && it->second.size() == sizeof(place)) {
    std::memcpy(&place, it->second.data(), sizeof(place));
  }
  return place;
}

// The posting time that the calling thread has not slept off yet.
struct PostClock {
  std::chrono::steady_clock::time_point until{};  // posted by then, on hardware
  std::chrono::nanoseconds late{0};               // how much too long the last sleep took
};
thread_local PostClock tPost;

}  // namespace

void PlaceMemory(MemoryDesc& desc) {
  const auto links = SimLinks::Get();
  if (!links) return;
  const bool gpu = desc.loc == MemoryLocationType::GPU;
  const uint64_t place =
      links->Place(gpu ? MORI_SIM_GPU : MORI_SIM_HOST, gpu ? desc.deviceId : desc.numaNode,
                   reinterpret_cast<const void*>(desc.data));
  if (place == 0) return;
  DescBlob blob(sizeof(place));
  std::memcpy(blob.data(), &place, sizeof(place));
  desc.backendDescs[kPlace] = std::move(blob);
}

PostTimeScope::~PostTimeScope() {
  // Short calls return at once: the time adds up until it is worth a system call.
  constexpr std::chrono::nanoseconds kSleepMin = std::chrono::microseconds(200);
  if (tPost.until == std::chrono::steady_clock::time_point{} ||
      tPost.until - std::chrono::steady_clock::now() <= kSleepMin) {
    return;
  }
  const int slack = prctl(PR_GET_TIMERSLACK);
  prctl(PR_SET_TIMERSLACK, 1UL, 0UL, 0UL, 0UL);
  std::this_thread::sleep_until(tPost.until);
  if (slack > 0) prctl(PR_SET_TIMERSLACK, static_cast<unsigned long>(slack), 0UL, 0UL, 0UL);
  tPost.late = std::clamp<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - tPost.until,
                                                    std::chrono::nanoseconds(0), kSleepMin);
}

}  // namespace sim

/* ---------------------------------------------------------------------------------------------- */
/*                                        SimBackendSession                                       */
/* ---------------------------------------------------------------------------------------------- */
void SimBackendSession::ReadWrite(size_t localOffset, size_t remoteOffset, size_t size,
                                  TransferStatus* status, TransferUniqueId id, bool isRead) {
  sim::PostTimeScope postTime;
  backend_->Submit(local_, {localOffset}, remote_, {remoteOffset}, {size}, status, id, isRead);
}

void SimBackendSession::BatchReadWrite(const SizeVec& localOffsets, const SizeVec& remoteOffsets,
                                       const SizeVec& sizes, TransferStatus* status,
                                       TransferUniqueId id, bool isRead) {
  sim::PostTimeScope postTime;
  backend_->Submit(local_, localOffsets, remote_, remoteOffsets, sizes, status, id, isRead);
}

bool SimBackendSession::Alive() const { return backend_->PeerAlive(remote_.engineKey); }

/* ---------------------------------------------------------------------------------------------- */
/*                                           SimBackend                                           */
/* ---------------------------------------------------------------------------------------------- */
SimBackend::SimBackend(BackendType type, const EngineDesc& self, const IOEngineConfig& engConfig,
                       bool enableNotification)
    : type_(type),
      self_(self),
      // XGMI never notifies the remote side, matching XgmiBackend.
      enableNotification_(enableNotification && type != BackendType::XGMI),
      profile_(sim::LoadLinkProfile(type)) {
  // Runs this many times faster.
  env::Override("MORI_IO_SIM_TIME_SCALE", timeScale_, ParsePositiveDouble);
  links_ = SimLinks::Get();
  if (!application::ReadIoTrafficClassDisableEnv()) {  // as the QPs of the RDMA backend
    auto tc = application::ReadIoTrafficClassEnv();
    if (!tc) tc = application::ReadRdmaTrafficClassEnv();
    if (tc) trafficClass_ = *tc;
  }

  if (HasControlPlane()) {
    ctx_ = std::make_unique<application::TCPContext>(engConfig.host, engConfig.port);
    ctx_->Listen();
    epfd_ = epoll_create1(EPOLL_CLOEXEC);
    if (epfd_ < 0) throw std::system_error(errno, std::generic_category(), "epoll_create1");
    epoll_event ev{};
    ev.events = EPOLLIN;
    ev.data.fd = ctx_->GetListenFd();
    if (epoll_ctl(epfd_, EPOLL_CTL_ADD, ctx_->GetListenFd(), &ev) != 0) {
      throw std::system_error(errno, std::generic_category(), "epoll_ctl(listen fd)");
    }
    serverRunning_.store(true);
    serverThd_ = std::thread([this] { ServerLoop(); });
  }
  timerThd_ = std::thread([this] { TimerLoop(); });

  MORI_IO_INFO(
      "SimBackend({}) created for engine {}: profile {}, bw {} GB/s latency {} ns segment {} ns "
      "op {} ns post_on_host {} time_scale {} notification {} port {}",
      sim::BackendTypeName(type_), self_.key, profile_.source, profile_.bytesPerNs,
      profile_.latency.count(), profile_.perSegment.count(), profile_.perOp.count(),
      profile_.postOnHost, timeScale_, enableNotification_,
      ctx_ ? static_cast<int>(ctx_->GetPort()) : -1);
  if (!profile_.calibrated) {
    MORI_IO_WARN("SimBackend({}) uses {}", sim::BackendTypeName(type_), profile_.source);
  }
  if (links_) {
    MORI_IO_INFO("SimBackend({}) takes the links from {}{}", sim::BackendTypeName(type_),
                 links_->Path(),
                 profile_.bandwidthGiven ? ", at most the profile's bandwidth" : "");
  }
}

SimBackend::~SimBackend() {
  {
    std::lock_guard<std::mutex> lock(timerMu_);
    stopping_ = true;
  }
  timerCv_.notify_all();
  if (timerThd_.joinable()) timerThd_.join();
  for (; !timerQ_.empty(); timerQ_.pop()) {
    if (links_) links_->Cancel(timerQ_.top().shared);
  }

  serverRunning_.store(false);
  if (serverThd_.joinable()) serverThd_.join();
  if (epfd_ >= 0) close(epfd_);
  // TCPContext::Close also closes the peer connections it opened in Connect.
  ctx_.reset();
}

std::optional<uint16_t> SimBackend::GetListenPort() const {
  if (!ctx_) return std::nullopt;
  return ctx_->GetPort();
}

void SimBackend::RegisterRemoteEngine(const EngineDesc& rdesc) {
  std::lock_guard<std::mutex> lock(peersMu_);
  // As XgmiBackend: once seen on this node, always.
  bool& onThisNode = peerOnThisNodeSeen_[rdesc.key];
  onThisNode = onThisNode ||
               (!self_.nodeId.empty() && !rdesc.nodeId.empty() ? rdesc.nodeId == self_.nodeId
                                                               : rdesc.hostname == self_.hostname);
  auto& peer = peers_[rdesc.key];
  if (peer && peer->desc == rdesc) return;
  if (peer) RetirePeerLocked(rdesc.key, peer);
  peer = std::make_shared<Peer>();
  peer->desc = rdesc;
}

void SimBackend::DeregisterRemoteEngine(const EngineDesc& rdesc) {
  // In-flight transfers keep their Peer alive and run on. The RDMA backend differs: it cuts
  // the engine's QPs and fails them.
  std::lock_guard<std::mutex> lock(peersMu_);
  auto it = peers_.find(rdesc.key);
  if (it == peers_.end()) return;
  RetirePeerLocked(rdesc.key, it->second);
  peers_.erase(it);
}

void SimBackend::RetirePeerLocked(const EngineKey& remote, const std::shared_ptr<Peer>& peer) {
  auto& retired = retiredPeers_[remote];
  retired.erase(std::remove_if(retired.begin(), retired.end(),
                               [](const std::weak_ptr<Peer>& p) { return p.expired(); }),
                retired.end());
  retired.push_back(peer);
}

std::vector<std::shared_ptr<SimBackend::Peer>> SimBackend::PeerIncarnations(
    const EngineKey& remote) const {
  std::vector<std::shared_ptr<Peer>> out;
  std::lock_guard<std::mutex> lock(peersMu_);
  auto it = peers_.find(remote);
  if (it != peers_.end()) out.push_back(it->second);
  auto retired = retiredPeers_.find(remote);
  if (retired != retiredPeers_.end()) {
    for (const auto& weak : retired->second) {
      if (auto peer = weak.lock()) out.push_back(std::move(peer));
    }
  }
  return out;
}

void SimBackend::RegisterMemory(MemoryDesc& desc) {
  std::lock_guard<std::mutex> lock(memsMu_);
  mems_[desc.id] = desc;
  // As XgmiBackend, which only handles GPU memory.
  if (desc.loc == MemoryLocationType::GPU) exportedMemory_.store(true, std::memory_order_release);
}

void SimBackend::DeregisterMemory(const MemoryDesc& desc) {
  std::lock_guard<std::mutex> lock(memsMu_);
  mems_.erase(desc.id);
}

void SimBackend::ReadWrite(const MemoryDesc& localDest, size_t localOffset,
                           const MemoryDesc& remoteSrc, size_t remoteOffset, size_t size,
                           TransferStatus* status, TransferUniqueId id, bool isRead) {
  Submit(localDest, {localOffset}, remoteSrc, {remoteOffset}, {size}, status, id, isRead);
}

void SimBackend::BatchReadWrite(const MemoryDesc& localDest, const SizeVec& localOffsets,
                                const MemoryDesc& remoteSrc, const SizeVec& remoteOffsets,
                                const SizeVec& sizes, TransferStatus* status, TransferUniqueId id,
                                bool isRead) {
  Submit(localDest, localOffsets, remoteSrc, remoteOffsets, sizes, status, id, isRead);
}

BackendSession* SimBackend::CreateSession(const MemoryDesc& local, const MemoryDesc& remote) {
  if (HasControlPlane()) {
    // RdmaBackend raises the same way when it would have to build a connection.
    if (IsFenced(remote.engineKey)) {
      throw std::runtime_error("SimBackend::CreateSession: engine " + remote.engineKey +
                               " is fenced; connections are refused until it is unfenced");
    }
    auto peer = GetPeer(remote.engineKey);
    if (!peer) {
      throw std::runtime_error("SimBackend::CreateSession: remote engine " + remote.engineKey +
                               " is not registered");
    }
    EnsurePeerReady(peer, remote);
  }
  return new SimBackendSession(this, local, remote);
}

bool SimBackend::PopInboundTransferStatus(EngineKey remote, TransferUniqueId id,
                                          TransferStatus* status) {
  std::lock_guard<std::mutex> lock(notifMu_);
  auto engineIt = notifPool_.find(remote);
  if (engineIt == notifPool_.end()) return false;
  auto it = engineIt->second.find(id);
  if (it == engineIt->second.end() || it->second != 0) return false;
  status->SetCode(StatusCode::SUCCESS);
  return true;
}

bool SimBackend::PopPeerFailure(PeerFailureEvent* out) {
  std::lock_guard<std::mutex> lock(failuresMu_);
  if (failures_.empty()) return false;
  *out = std::move(failures_.front());
  failures_.pop_front();
  return true;
}

FenceResult SimBackend::FenceRemoteEngine(const EngineKey& remote) {
  if (!HasControlPlane()) {
    // As XgmiBackend: once memory was exported, any peer not known to sit on another node
    // keeps a path this engine cannot cut.
    if (remote == self_.key || !exportedMemory_.load(std::memory_order_acquire)) {
      return FenceResult{};
    }
    {
      std::lock_guard<std::mutex> lock(peersMu_);
      auto it = peerOnThisNodeSeen_.find(remote);
      if (it != peerOnThisNodeSeen_.end() && !it->second) return FenceResult{};
    }
    return UncutPath(remote, "XGMI", "the IPC mapping of our memory it holds cannot be revoked");
  }
  FenceResult result;
  result.supported = true;
  {
    std::lock_guard<std::mutex> lock(peersMu_);
    fencedPeers_.insert(remote);
  }
  // The peer's connections into our control plane carry its notifications, so cutting them is
  // what moving its QPs to Error is for RdmaBackend. The server thread drops them on EOF.
  {
    std::lock_guard<std::mutex> lock(serverConnKeysMu_);
    for (const auto& [fd, key] : serverConnKeys_) {
      if (key != remote) continue;
      result.peerKnown = true;
      if (shutdown(fd, SHUT_RDWR) == 0) ++result.endpointsFenced;
    }
  }
  // Our own connections to the peer, and transfers still in flight on them, including those of
  // an incarnation deregistered or replaced while they were.
  const auto incarnations = PeerIncarnations(remote);
  result.peerKnown = result.peerKnown || !incarnations.empty();
  for (const auto& peer : incarnations) {
    std::lock_guard<std::mutex> lock(peer->mu);
    peer->fenceEpoch.fetch_add(1);
    result.transfersFailed += peer->inFlight.load();
    if (peer->ep.has_value()) {
      ctx_->CloseEndpointNoThrow(*peer->ep);
      peer->ep.reset();
      ++result.endpointsFenced;
    }
    peer->verifiedMems.clear();
  }
  // Fail the queued ones now, as RdmaBackend's FailAll does, not at their simulated deadline.
  // Taking them out of the queue makes them ours; one the timer thread has already taken
  // fails in Complete on the epoch.
  std::vector<Completion> cancelled;
  {
    std::lock_guard<std::mutex> lock(timerMu_);
    std::vector<Completion> kept;
    while (!timerQ_.empty()) {
      Completion c = timerQ_.top();
      timerQ_.pop();
      const bool fenced =
          c.peer && c.peer->desc.key == remote && c.peer->fenceEpoch.load() != c.fenceEpoch;
      (fenced ? cancelled : kept).push_back(std::move(c));
    }
    for (auto& c : kept) timerQ_.push(std::move(c));
  }
  for (auto& c : cancelled) {
    if (links_) links_->Cancel(c.shared);
    c.peer->inFlight.fetch_sub(1);
    c.status->Update(StatusCode::ERR_RDMA_OP,
                     "peer " + c.peer->desc.key + " was fenced; its connection was shut down");
  }
  MORI_IO_INFO("SimBackend({}) fenced engine {}: {} connection(s), {} transfer(s) in flight",
               sim::BackendTypeName(type_), remote, result.endpointsFenced, result.transfersFailed);
  return result;
}

bool SimBackend::UnfenceRemoteEngine(const EngineKey& remote) {
  std::lock_guard<std::mutex> lock(peersMu_);
  return fencedPeers_.erase(remote) != 0;
}

bool SimBackend::IsFenced(const EngineKey& remote) const {
  std::lock_guard<std::mutex> lock(peersMu_);
  return fencedPeers_.count(remote) != 0;
}

bool SimBackend::CanHandle(const MemoryDesc& local, const MemoryDesc& remote) const {
  if (type_ == BackendType::XGMI) {
    return local.loc == MemoryLocationType::GPU && remote.loc == MemoryLocationType::GPU &&
           IsSameNode(remote.engineKey);
  }
  auto peer = GetPeer(remote.engineKey);
  return peer && peer->desc.port != internal::kXgmiOnlyFallbackPlaceholderPort;
}

bool SimBackend::IsSameNode(const EngineKey& remote) const {
  if (remote == self_.key) return true;
  auto peer = GetPeer(remote);
  if (!peer) return false;
  if (!self_.nodeId.empty() && !peer->desc.nodeId.empty()) {
    return self_.nodeId == peer->desc.nodeId;
  }
  return self_.hostname == peer->desc.hostname;
}

std::shared_ptr<SimBackend::Peer> SimBackend::GetPeer(const EngineKey& remote) const {
  std::lock_guard<std::mutex> lock(peersMu_);
  auto it = peers_.find(remote);
  return it == peers_.end() ? nullptr : it->second;
}

bool SimBackend::PeerAlive(const EngineKey& remote) const {
  if (!HasControlPlane()) return true;
  auto peer = GetPeer(remote);
  return peer && !peer->dead.load();
}

void SimBackend::EnsurePeerReady(const std::shared_ptr<Peer>& peer, const MemoryDesc& remote) {
  std::lock_guard<std::mutex> lock(peer->mu);
  if (peer->dead.load() || peer->verifiedMems.count(remote.id) != 0) return;

  const EngineKey& ekey = peer->desc.key;
  SimAskMemoryReply reply;
  bool fenced = false;
  // A connection made earlier may have been cut since, by a fence of the peer's: if asking
  // over it fails, ask once more over a new one. Only a peer nothing listens for is dead.
  for (bool retried = false;; retried = true) {
    const bool reused = peer->ep.has_value();
    if (!reused) {
      try {
        peer->ep = ctx_->Connect(peer->desc.host, peer->desc.port);
        SendAtOnce(peer->ep->fd);
      } catch (const std::exception& e) {
        // Nothing listens there any more: the peer is gone. The caller fails the transfer.
        MarkPeerDead(*peer, e.what());
        return;
      }
      ++peer->connGen;
      MORI_IO_INFO("SimBackend({}) connected engine {} to {} at {}:{}", sim::BackendTypeName(type_),
                   self_.key, ekey, peer->desc.host, peer->desc.port);
    }
    try {
      WriteSimMsg(peer->ep->fd, SimMsgType::AskMemory, SimAskMemory{self_.key, remote.id});
      auto [type, body] = ReadSimMsg(peer->ep->fd);
      if (type == SimMsgType::Fenced) {
        fenced = true;
      } else if (type != SimMsgType::AskMemoryReply) {
        throw std::runtime_error("unexpected reply type " + std::to_string(static_cast<int>(type)));
      } else {
        reply = UnpackSimMsg<SimAskMemoryReply>(body);
      }
      break;
    } catch (const std::exception& e) {
      if (reused && !retried) {
        peer->verifiedMems.clear();
        ctx_->CloseEndpointNoThrow(*peer->ep);
        peer->ep.reset();
        continue;
      }
      DropPeerConnectionLocked(*peer, e.what());
      throw std::runtime_error("SimBackend: control plane to engine " + ekey +
                               " failed: " + e.what());
    }
  }
  if (fenced) {
    // The peer refused us on purpose; it closes this connection, and the next transfer
    // after it unfences us connects again.
    ctx_->CloseEndpointNoThrow(*peer->ep);
    peer->ep.reset();
    throw SimFencedByPeer("engine " + ekey +
                          " has fenced this engine and refuses it until it unfences it");
  }

  // Same failure RdmaBackend::CreateSession raises when the fetched MR length differs.
  if (!reply.found || reply.size != remote.size) {
    std::stringstream ss;
    ss << "SimBackend::CreateSession: remote memory size mismatch for engine " << ekey
       << " memId=" << remote.id << " expected=" << remote.size
       << " got=" << (reply.found ? reply.size : 0);
    throw std::runtime_error(ss.str());
  }
  peer->verifiedMems[remote.id] = reply.size;
}

bool SimBackend::PeerSocketClosedLocked(Peer& peer) {
  if (!peer.ep.has_value()) return true;
  char b;
  ssize_t n = recv(peer.ep->fd, &b, 1, MSG_PEEK | MSG_DONTWAIT);
  if (n == 0) return true;
  return n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR;
}

void SimBackend::MarkPeerDead(Peer& peer, const std::string& detail) {
  if (peer.dead.exchange(true)) return;
  ReportPeerUnreachable(peer, detail);
}

void SimBackend::DropPeerConnectionLocked(Peer& peer, const std::string& detail) {
  peer.verifiedMems.clear();
  // Report a loss once; other transfers that were on the same connection find it gone.
  if (!peer.ep.has_value()) return;
  ctx_->CloseEndpointNoThrow(*peer.ep);
  peer.ep.reset();
  ReportPeerUnreachable(peer, detail);
}

void SimBackend::ReportPeerUnreachable(const Peer& peer, const std::string& detail) {
  MORI_IO_WARN("SimBackend({}) peer {} unreachable: {}", sim::BackendTypeName(type_), peer.desc.key,
               detail);
  PeerFailureEvent ev;
  ev.remoteEngineKey = peer.desc.key;
  ev.reason = PeerFailureReason::PEER_UNREACHABLE;
  ev.deviceName = "sim";
  ev.detail = detail;
  std::lock_guard<std::mutex> lock(failuresMu_);
  if (failures_.size() < kMaxPendingFailures) failures_.push_back(std::move(ev));
}

void SimBackend::Submit(const MemoryDesc& local, const SizeVec& localOffsets,
                        const MemoryDesc& remote, const SizeVec& remoteOffsets,
                        const SizeVec& sizes, TransferStatus* status, TransferUniqueId id,
                        bool isRead) {
  if (localOffsets.size() != sizes.size() || remoteOffsets.size() != sizes.size()) {
    status->Update(StatusCode::ERR_INVALID_ARGS, "offset and size vectors differ in length");
    return;
  }
  if (sizes.empty()) {
    status->SetCode(StatusCode::SUCCESS);
    return;
  }

  // A real NIC or DMA engine rejects out-of-range access; catch it here as there is no copy.
  size_t bytes = 0;
  for (size_t i = 0; i < sizes.size(); ++i) {
    if (!InBounds(localOffsets[i], sizes[i], local.size) ||
        !InBounds(remoteOffsets[i], sizes[i], remote.size)) {
      std::stringstream ss;
      ss << "simulated transfer " << id << " segment " << i << " out of bounds: local "
         << localOffsets[i] << "+" << sizes[i] << "/" << local.size << ", remote "
         << remoteOffsets[i] << "+" << sizes[i] << "/" << remote.size;
      status->Update(StatusCode::ERR_INVALID_ARGS, ss.str());
      return;
    }
    bytes += sizes[i];
  }

  std::shared_ptr<Peer> peer;
  uint64_t fenceEpoch = 0;
  uint64_t connGen = 0;
  if (HasControlPlane()) {
    peer = GetPeer(remote.engineKey);
    if (!peer) {
      status->Update(StatusCode::ERR_BAD_STATE,
                     "remote engine " + remote.engineKey + " is not registered");
      return;
    }
    // Read the epoch before checking the fence, which bumps it after marking the peer fenced:
    // a transfer that slips past the check still carries the old epoch and fails on completion.
    fenceEpoch = peer->fenceEpoch.load();
    if (IsFenced(remote.engineKey)) {
      status->Update(StatusCode::ERR_RDMA_OP, "remote engine " + remote.engineKey +
                                                  " is fenced; transfers are refused until it "
                                                  "is unfenced");
      return;
    }
    try {
      EnsurePeerReady(peer, remote);
    } catch (const SimFencedByPeer& e) {
      // As RdmaBackend with a failed session: an error status, not an exception.
      status->Update(StatusCode::ERR_RDMA_OP, e.what());
      return;
    }
    if (peer->dead.load()) {
      status->Update(StatusCode::ERR_RDMA_OP,
                     "simulated peer " + remote.engineKey + " is unreachable");
      return;
    }
    // The connection this transfer goes out on, taken together with its admission to it.
    std::lock_guard<std::mutex> lock(peer->mu);
    if (!peer->ep.has_value()) {
      status->Update(StatusCode::ERR_RDMA_OP,
                     "the connection to " + remote.engineKey + " was lost while posting");
      return;
    }
    connGen = peer->connGen;
    peer->inFlight.fetch_add(1);
  }

  status->SetCode(StatusCode::IN_PROGRESS);
  Completion done = ReserveLink(local, remote, isRead, bytes, sizes.size());
  if (profile_.postOnHost) {
    // The caller builds and posts the work requests, while the link reserved above moves the bytes.
    // PostTimeScope makes it wait; a call after a wait of its own starts from now again.
    auto& post = sim::tPost;
    const auto start = std::chrono::steady_clock::now() - post.late;
    post.late = std::chrono::nanoseconds(0);
    post.until = std::max(post.until, start) +
                 ToNs((static_cast<double>(sizes.size()) * profile_.perSegment.count() +
                       profile_.perOp.count()) /
                      timeScale_);
    done.deadline = std::max(done.deadline, post.until + done.latency);
  }
  {
    std::lock_guard<std::mutex> lock(timerMu_);
    // A fence that ran since the check above bumped the epoch before draining the queue, so
    // this transfer would miss the drain: fail it here, as the fence would have.
    if (peer && peer->fenceEpoch.load() != fenceEpoch) {
      peer->inFlight.fetch_sub(1);
      status->Update(StatusCode::ERR_RDMA_OP,
                     "peer " + peer->desc.key + " was fenced; its connection was shut down");
      if (links_) links_->Cancel(done.shared);
      return;
    }
    done.seq = timerSeq_++;
    done.status = status;
    done.id = id;
    done.peer = std::move(peer);
    done.fenceEpoch = fenceEpoch;
    done.connGen = connGen;
    timerQ_.push(std::move(done));
  }
  timerCv_.notify_one();
  MORI_IO_TRACE("SimBackend({}) transfer {} {} {} bytes in {} segments to {}",
                sim::BackendTypeName(type_), id, isRead ? "read" : "write", bytes, sizes.size(),
                remote.engineKey);
}

static int Transport(BackendType type) {
  return type == BackendType::XGMI  ? MORI_SIM_XGMI
         : type == BackendType::TCP ? MORI_SIM_TCP
                                    : MORI_SIM_RDMA;
}

double SimBackend::Bandwidth(const MemoryDesc& local, const MemoryDesc& remote, bool isRead) {
  if (!links_) return profile_.bytesPerNs;
  const uint64_t here = sim::PlaceOf(local), there = sim::PlaceOf(remote);
  std::optional<double> rate;
  if (here != 0 && there != 0) {
    rate = links_->Rate(isRead ? there : here, isRead ? here : there, Transport(type_));
  }
  if (rate) return profile_.bandwidthGiven ? std::min(profile_.bytesPerNs, *rate) : *rate;
  const auto warn = [&](unsigned reason, const std::string& what) {
    if (warnedMisses_.fetch_or(reason) & reason) return;
    MORI_IO_WARN("SimBackend({}): {}: the profile's bandwidth", sim::BackendTypeName(type_), what);
  };
  if (here == 0) warn(1, "the link model does not place memory of " + self_.key);
  if (there == 0) {
    warn(2, "memory of " + remote.engineKey +
                " has no place: no MORI_SIM_LINK_LIB in its process, or a library that does not "
                "place it");
  }
  if (here != 0 && there != 0) {
    warn(4, "the link model has no path between " + self_.key + " and " + remote.engineKey);
  }
  return profile_.bytesPerNs;
}

SimBackend::Link SimBackend::LinkOf(const MemoryDesc& local, const MemoryDesc& remote,
                                    bool isRead) const {
  if (type_ == BackendType::TCP) return {isRead, "", ""};
  if (type_ == BackendType::XGMI) {
    return {false, isRead ? remote.deviceBusId : local.deviceBusId,
            isRead ? local.deviceBusId : remote.deviceBusId};
  }
  return {isRead,
          local.loc == MemoryLocationType::GPU ? local.deviceBusId
                                               : "numa" + std::to_string(local.numaNode),
          ""};
}

SimBackend::Completion SimBackend::ReserveLink(const MemoryDesc& local, const MemoryDesc& remote,
                                               bool isRead, size_t bytes, size_t segments) {
  // postOnHost: the per-segment / per-op costs are paid by the caller (Submit), not the link.
  const double postNs =
      profile_.postOnHost
          ? 0.0
          : static_cast<double>(segments) * profile_.perSegment.count() + profile_.perOp.count();
  auto busy =
      ToNs((static_cast<double>(bytes) / Bandwidth(local, remote, isRead) + postNs) / timeScale_);
  Completion c{};
  c.latency = ToNs(profile_.latency.count() / timeScale_);
  std::lock_guard<std::mutex> lock(linkMu_);
  auto& freeAt = linkFreeAt_[LinkOf(local, remote, isRead)];
  const auto start = std::max(std::chrono::steady_clock::now(), freeAt);
  freeAt = c.linkEnd = start + busy;
  c.deadline = c.linkEnd + c.latency;
  // (Another time scale has no rates that could be shared.)
  if (links_ && links_->Shares() && timeScale_ == 1.0) {
    const uint64_t here = sim::PlaceOf(local), there = sim::PlaceOf(remote);
    mori_sim_transfer_t t{};
    t.transport = Transport(type_);
    t.src = isRead ? there : here;
    t.dst = isRead ? here : there;
    t.bytes = bytes;
    t.queue = reinterpret_cast<uintptr_t>(&freeAt);
    t.read = isRead;
    t.traffic_class = type_ == BackendType::RDMA ? trafficClass_ : -1;
    c.shared = links_->Begin(t, start, c.linkEnd);
  }
  return c;
}

bool SimBackend::Later(Completion& c) const {
  if (c.shared == 0) return false;
  const auto now = std::chrono::steady_clock::now();
  c.linkEnd = links_->Finish(c.shared, c.linkEnd);
  if (c.linkEnd <= now) c.shared = 0;
  c.deadline = std::max(c.deadline, c.linkEnd + c.latency);
  return c.shared != 0 || c.deadline > now;
}

void SimBackend::TimerLoop() {
  // The default 50 us timer slack would make every simulated transfer complete that much late.
  prctl(PR_SET_TIMERSLACK, 1UL, 0UL, 0UL, 0UL);
  std::unique_lock<std::mutex> lock(timerMu_);
  while (!stopping_) {
    if (timerQ_.empty()) {
      timerCv_.wait(lock);
      continue;
    }
    auto deadline = timerQ_.top().deadline;
    if (std::chrono::steady_clock::now() < deadline) {
      timerCv_.wait_until(lock, deadline);
      continue;
    }
    Completion c = timerQ_.top();
    timerQ_.pop();
    if (Later(c)) {
      timerQ_.push(std::move(c));
      continue;
    }
    lock.unlock();
    Complete(c);
    lock.lock();
  }
}

void SimBackend::Complete(Completion& c) {
  if (c.peer) {
    std::string err;
    {
      std::lock_guard<std::mutex> lock(c.peer->mu);
      c.peer->inFlight.fetch_sub(1);
      // Fenced after this transfer was submitted: its connection was cut, but the peer is fine.
      if (c.peer->fenceEpoch.load() != c.fenceEpoch) {
        c.status->Update(StatusCode::ERR_RDMA_OP,
                         "peer " + c.peer->desc.key + " was fenced; its connection was shut down");
        return;
      }
      if (c.peer->dead.load()) {
        err = "peer marked unreachable";
      } else if (c.peer->connGen != c.connGen) {
        // Its connection broke and a later transfer opened a new one; this one is lost with
        // the old, and the new connection is fine.
        err = "its connection was lost";
      } else if (PeerSocketClosedLocked(*c.peer)) {
        err = "control-plane connection closed";
        DropPeerConnectionLocked(*c.peer, err);
      } else if (enableNotification_) {
        try {
          WriteSimMsg(c.peer->ep->fd, SimMsgType::Notif, SimNotif{self_.key, c.id, 1});
        } catch (const std::exception& e) {
          err = e.what();
          DropPeerConnectionLocked(*c.peer, err);
        }
      }
    }
    if (!err.empty()) {
      c.status->Update(StatusCode::ERR_RDMA_OP,
                       "simulated transfer to " + c.peer->desc.key + " failed: " + err);
      return;
    }
  }
  c.status->Update(StatusCode::SUCCESS, "");
}

void SimBackend::ServerLoop() {
  constexpr int kMaxEvents = 64;
  epoll_event events[kMaxEvents];
  while (serverRunning_.load()) {
    int nfds = epoll_wait(epfd_, events, kMaxEvents, 5 /*ms*/);
    for (int i = 0; i < nfds; ++i) {
      int fd = events[i].data.fd;
      if (fd == ctx_->GetListenFd()) {
        for (auto& ep : ctx_->Accept()) {
          epoll_event ev{};
          ev.events = EPOLLIN;
          ev.data.fd = ep.fd;
          if (epoll_ctl(epfd_, EPOLL_CTL_ADD, ep.fd, &ev) != 0) {
            ctx_->CloseEndpointNoThrow(ep);
            continue;
          }
          SendAtOnce(ep.fd);
          serverConns_[ep.fd] = ep;
        }
        continue;
      }
      if (!HandleServerMessage(fd)) DropServerConn(fd);
    }
  }
  {
    std::lock_guard<std::mutex> lock(serverConnKeysMu_);
    serverConnKeys_.clear();
  }
  for (auto& [fd, ep] : serverConns_) ctx_->CloseEndpointNoThrow(ep);
  serverConns_.clear();
}

bool SimBackend::HandleServerMessage(int fd) {
  // Remembers whose connection this is, so a fence can cut it, and refuses a fenced engine:
  // nothing it sends is acted on, as a fenced peer's QP delivers nothing in RdmaBackend.
  auto admit = [&](const EngineKey& sender) {
    {
      std::lock_guard<std::mutex> lock(serverConnKeysMu_);
      serverConnKeys_[fd] = sender;
    }
    return !IsFenced(sender);
  };
  try {
    // Drain every message already buffered so notification bursts cost one wakeup.
    char b;
    do {
      auto [type, body] = ReadSimMsg(fd);
      switch (type) {
        case SimMsgType::AskMemory: {
          auto req = UnpackSimMsg<SimAskMemory>(body);
          if (!admit(req.asker)) {
            // Tell the asker why, so it retries later instead of taking us for dead.
            WriteSimMsg(fd, SimMsgType::Fenced, SimAskMemoryReply{req.id, false, 0});
            return false;
          }
          SimAskMemoryReply reply{req.id, false, 0};
          {
            std::lock_guard<std::mutex> lock(memsMu_);
            auto it = mems_.find(req.id);
            if (it != mems_.end()) {
              reply.found = true;
              reply.size = it->second.size;
            }
          }
          WriteSimMsg(fd, SimMsgType::AskMemoryReply, reply);
          break;
        }
        case SimMsgType::Notif: {
          auto msg = UnpackSimMsg<SimNotif>(body);
          if (!admit(msg.sender)) return false;
          std::lock_guard<std::mutex> lock(notifMu_);
          auto& pool = notifPool_[msg.sender];
          auto it = pool.try_emplace(msg.id, msg.totalNum).first;
          it->second -= 1;
          MORI_IO_TRACE("SimBackend({}) notif from {} id {} remaining {}",
                        sim::BackendTypeName(type_), msg.sender, msg.id, it->second);
          break;
        }
        default:
          throw std::runtime_error("unsupported sim control-plane message type " +
                                   std::to_string(static_cast<int>(type)));
      }
    } while (recv(fd, &b, 1, MSG_PEEK | MSG_DONTWAIT) > 0);
    return true;
  } catch (const SimPeerClosed&) {
    return false;
  } catch (const std::exception& e) {
    MORI_IO_WARN("SimBackend({}) control-plane fd {} failed: {}; dropping connection",
                 sim::BackendTypeName(type_), fd, e.what());
    return false;
  }
}

void SimBackend::DropServerConn(int fd) noexcept {
  {
    // Before the close, so a fence never shuts down a reused fd number.
    std::lock_guard<std::mutex> lock(serverConnKeysMu_);
    serverConnKeys_.erase(fd);
  }
  epoll_ctl(epfd_, EPOLL_CTL_DEL, fd, nullptr);
  serverConns_.erase(fd);
  ctx_->CloseEndpointNoThrow(fd);
}

}  // namespace io
}  // namespace mori
