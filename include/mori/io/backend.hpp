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

#include <cstddef>

#include "mori/io/common.hpp"
#include "mori/io/enum.hpp"

namespace mori {
namespace io {

class IOEngineConfig;

/* ---------------------------------------------------------------------------------------------- */
/*                                          BackendConfig                                         */
/* ---------------------------------------------------------------------------------------------- */
struct BackendConfig {
  BackendConfig(BackendType t) : type(t) {}
  ~BackendConfig() = default;

  BackendType Type() const { return type; }

 private:
  BackendType type;
};

struct RdmaBackendConfig : public BackendConfig {
  RdmaBackendConfig() : BackendConfig(BackendType::RDMA) {}
  RdmaBackendConfig(int qpPerTransfer_, int postBatchSize_, int numWorkerThreads_,
                    PollCqMode pollCqMode_, bool enableNotification_, uint32_t notifPerQp_ = 1024,
                    bool enableTransferChunking_ = false, size_t chunkBytes_ = 65536,
                    int maxChunksPerTransfer_ = 64, int numNicsPerTransfer_ = 1)
      : BackendConfig(BackendType::RDMA),
        qpPerTransfer(qpPerTransfer_),
        postBatchSize(postBatchSize_),
        numWorkerThreads(numWorkerThreads_),
        pollCqMode(pollCqMode_),
        enableNotification(enableNotification_),
        notifPerQp(notifPerQp_),
        enableTransferChunking(enableTransferChunking_),
        chunkBytes(chunkBytes_),
        maxChunksPerTransfer(maxChunksPerTransfer_),
        numNicsPerTransfer(numNicsPerTransfer_) {}

  int qpPerTransfer{1};
  int postBatchSize{-1};
  int numWorkerThreads{1};
  PollCqMode pollCqMode{PollCqMode::POLLING};
  bool enableNotification{true};  // Enable/disable notification mechanism for transfer completion
  uint32_t notifPerQp{1024};      // Pre-posted RECV WRs per QP; defines the Zone A boundary
  bool enableTransferChunking{false};
  size_t chunkBytes{65536};
  int maxChunksPerTransfer{64};
  int numNicsPerTransfer{1};

  int maxSendWr{0};
  int maxCqeNum{0};
  int maxMsgSge{0};
};

inline std::ostream& operator<<(std::ostream& os, const RdmaBackendConfig& c) {
  return os << "qpPerTransfer[" << c.qpPerTransfer << "] postBatchSize[" << c.postBatchSize
            << "] numWorkerThreads[" << c.numWorkerThreads << "] enableNotification["
            << c.enableNotification << "] notifPerQp[" << c.notifPerQp
            << "] enableTransferChunking[" << c.enableTransferChunking << "] chunkBytes["
            << c.chunkBytes << "] maxChunksPerTransfer[" << c.maxChunksPerTransfer
            << "] numNicsPerTransfer[" << c.numNicsPerTransfer << "] maxSendWr[" << c.maxSendWr
            << "] maxCqeNum[" << c.maxCqeNum << "] maxMsgSge[" << c.maxMsgSge << "]";
}

struct OfiBackendConfig : public BackendConfig {
  OfiBackendConfig() : BackendConfig(BackendType::OFI) {}

  // OFI provider hint, e.g. "cxi" for Slingshot, "verbs" for IB, "tcp" for dev/test.
  // Empty string → let libfabric auto-select.
  std::string providerHint{""};
  // fi_cq polling: completions per fi_cq_read call.
  int cqReadBatch{64};
  // Pre-posted MR access flags (remote read + write).
  uint64_t mrAccessFlags{0};  // 0 = auto-set in constructor

  OfiBackendConfig(const std::string& provider, int cqBatch = 64)
      : BackendConfig(BackendType::OFI), providerHint(provider), cqReadBatch(cqBatch) {}
};

inline std::ostream& operator<<(std::ostream& os, const OfiBackendConfig& c) {
  return os << "providerHint[" << c.providerHint << "] cqReadBatch[" << c.cqReadBatch << "]";
}

// Whether XGMI transfers run on the SDMA copy engines, posted by the CPU: no compute unit is used.
enum class XgmiSdmaCopy : uint32_t {
  OFF = 0,      // hipMemcpyPeerAsync, which copies small segments with a kernel
  PREFER = 1,   // SDMA; a transfer SDMA cannot start goes the OFF way, with a warning
  REQUIRE = 2,  // SDMA; a transfer SDMA cannot start fails
};

struct XgmiBackendConfig : public BackendConfig {
  XgmiBackendConfig() : BackendConfig(BackendType::XGMI) {}
  XgmiBackendConfig(int numStreams_, int numEvents_, XgmiSdmaCopy sdmaCopy_ = XgmiSdmaCopy::OFF,
                    bool sdmaRelay_ = false)
      : BackendConfig(BackendType::XGMI),
        numStreams(numStreams_),
        numEvents(numEvents_),
        sdmaCopy(sdmaCopy_),
        sdmaRelay(sdmaRelay_) {}

  int numStreams{64};
  int numEvents{64};
  XgmiSdmaCopy sdmaCopy{XgmiSdmaCopy::OFF};
  // With SDMA copies: an engine-level batch call sends part of what its busiest links carry through
  // other GPUs' engines.
  bool sdmaRelay{false};
};

inline std::ostream& operator<<(std::ostream& os, const XgmiBackendConfig& c) {
  return os << "numStreams[" << c.numStreams << "] numEvents[" << c.numEvents << "] sdmaCopy["
            << static_cast<uint32_t>(c.sdmaCopy) << "] sdmaRelay[" << c.sdmaRelay << "]";
}

// Only creatable in simulation mode (MORI_IO_SIM_ENABLE=1); there is no hardware TCP backend.
struct TcpBackendConfig : public BackendConfig {
  TcpBackendConfig() : BackendConfig(BackendType::TCP) {}
};

struct FabricBackendConfig : public BackendConfig {
  FabricBackendConfig() : BackendConfig(BackendType::FABRIC) {}
  FabricBackendConfig(int numStreams_, int numEvents_)
      : BackendConfig(BackendType::FABRIC), numStreams(numStreams_), numEvents(numEvents_) {}

  int numStreams{64};
  int numEvents{64};
};

inline std::ostream& operator<<(std::ostream& os, const FabricBackendConfig& c) {
  return os << "numStreams[" << c.numStreams << "] numEvents[" << c.numEvents << "]";
}

/* ---------------------------------------------------------------------------------------------- */
/*                                         BackendSession                                         */
/* ---------------------------------------------------------------------------------------------- */
class BackendSession {
 public:
  BackendSession() = default;
  virtual ~BackendSession() = default;

  virtual void ReadWrite(size_t localOffset, size_t remoteOffset, size_t size,
                         TransferStatus* status, TransferUniqueId id, bool isRead) = 0;
  inline void Write(size_t localOffset, size_t remoteOffset, size_t size, TransferStatus* status,
                    TransferUniqueId id) {
    ReadWrite(localOffset, remoteOffset, size, status, id, false);
  }
  inline void Read(size_t localOffset, size_t remoteOffset, size_t size, TransferStatus* status,
                   TransferUniqueId id) {
    ReadWrite(localOffset, remoteOffset, size, status, id, true);
  }

  virtual void BatchReadWrite(const SizeVec& localOffsets, const SizeVec& remoteOffsets,
                              const SizeVec& sizes, TransferStatus* status, TransferUniqueId id,
                              bool isRead) = 0;
  inline void BatchWrite(const SizeVec& localOffsets, const SizeVec& remoteOffsets,
                         const SizeVec& sizes, TransferStatus* status, TransferUniqueId id) {
    BatchReadWrite(localOffsets, remoteOffsets, sizes, status, id, false);
  }
  inline void BatchRead(const SizeVec& localOffsets, const SizeVec& remoteOffsets,
                        const SizeVec& sizes, TransferStatus* status, TransferUniqueId id) {
    BatchReadWrite(localOffsets, remoteOffsets, sizes, status, id, true);
  }
  virtual bool Alive() const = 0;
};

// One transfer of an engine-level batch call. The caller owns what it points to.
struct BatchTransfer {
  const MemoryDesc* local;
  const SizeVec* localOffsets;
  const MemoryDesc* remote;
  const SizeVec* remoteOffsets;
  const SizeVec* sizes;
  TransferStatus* status;
  TransferUniqueId id;
};

/* ---------------------------------------------------------------------------------------------- */
/*                                             Backend                                            */
/* ---------------------------------------------------------------------------------------------- */
class Backend {
 public:
  Backend() = default;
  virtual ~Backend() = default;

  virtual void RegisterRemoteEngine(const EngineDesc&) = 0;
  virtual void DeregisterRemoteEngine(const EngineDesc&) = 0;

  virtual void RegisterMemory(MemoryDesc& desc) = 0;
  virtual void DeregisterMemory(const MemoryDesc& desc) = 0;

  virtual void ReadWrite(const MemoryDesc& localDest, size_t localOffset,
                         const MemoryDesc& remoteSrc, size_t remoteOffset, size_t size,
                         TransferStatus* status, TransferUniqueId id, bool isRead) = 0;
  inline void Write(const MemoryDesc& localSrc, size_t localOffset, const MemoryDesc& remoteDest,
                    size_t remoteOffset, size_t size, TransferStatus* status, TransferUniqueId id) {
    ReadWrite(localSrc, localOffset, remoteDest, remoteOffset, size, status, id, false);
  }
  inline void Read(const MemoryDesc& localDest, size_t localOffset, const MemoryDesc& remoteSrc,
                   size_t remoteOffset, size_t size, TransferStatus* status, TransferUniqueId id) {
    ReadWrite(localDest, localOffset, remoteSrc, remoteOffset, size, status, id, true);
  }

  virtual void BatchReadWrite(const MemoryDesc& localDest, const SizeVec& localOffsets,
                              const MemoryDesc& remoteSrc, const SizeVec& remoteOffsets,
                              const SizeVec& sizes, TransferStatus* status, TransferUniqueId id,
                              bool isRead) = 0;
  inline void BatchWrite(const MemoryDesc& localSrc, const SizeVec& localOffsets,
                         const MemoryDesc& remoteDest, const SizeVec& remoteOffsets,
                         const SizeVec& sizes, TransferStatus* status, TransferUniqueId id) {
    BatchReadWrite(localSrc, localOffsets, remoteDest, remoteOffsets, sizes, status, id, false);
  }
  inline void BatchRead(const MemoryDesc& localDest, const SizeVec& localOffsets,
                        const MemoryDesc& remoteSrc, const SizeVec& remoteOffsets,
                        const SizeVec& sizes, TransferStatus* status, TransferUniqueId id) {
    BatchReadWrite(localDest, localOffsets, remoteSrc, remoteOffsets, sizes, status, id, true);
  }

  // Whether the backend wants the transfers of an engine-level batch call together, in
  // BatchReadWriteTogether, instead of one by one.
  virtual bool PlansBatches() const { return false; }
  virtual void BatchReadWriteTogether(const std::vector<BatchTransfer>& transfers, bool isRead) {
    for (const BatchTransfer& t : transfers) {
      BatchReadWrite(*t.local, *t.localOffsets, *t.remote, *t.remoteOffsets, *t.sizes, t.status,
                     t.id, isRead);
    }
  }

  // Entry i is rows[i] rows of sizes[i] bytes, localPitches[i] / remotePitches[i] bytes apart
  // on each side. Backends without a strided copy transfer each row as its own entry.
  virtual void BatchReadWriteStrided(const MemoryDesc& localDest, const SizeVec& localOffsets,
                                     const MemoryDesc& remoteSrc, const SizeVec& remoteOffsets,
                                     const SizeVec& sizes, const SizeVec& rows,
                                     const SizeVec& localPitches, const SizeVec& remotePitches,
                                     TransferStatus* status, TransferUniqueId id, bool isRead) {
    SizeVec lo, ro, sz;
    for (size_t i = 0; i < sizes.size(); ++i) {
      if (sizes[i] == 0) continue;  // as XGMI and the engine's range check do
      for (size_t r = 0; r < rows[i]; ++r) {
        lo.push_back(localOffsets[i] + r * localPitches[i]);
        ro.push_back(remoteOffsets[i] + r * remotePitches[i]);
        sz.push_back(sizes[i]);
      }
    }
    BatchReadWrite(localDest, lo, remoteSrc, ro, sz, status, id, isRead);
  }

  virtual BackendSession* CreateSession(const MemoryDesc& local, const MemoryDesc& remote) = 0;

  virtual bool PopInboundTransferStatus(EngineKey remote, TransferUniqueId id,
                                        TransferStatus* status) = 0;

  // Takes the oldest pending peer failure, if the backend can detect them.
  // Backends over a local interconnect have no peer to lose and report none.
  virtual bool PopPeerFailure(PeerFailureEvent* /*out*/) { return false; }

  // Revokes `remote`'s ability to write into this engine, and fails local transfers
  // that were using the same connections. A backend with no path from the peer returns
  // the default (unsupported); one with a path it cannot cut returns UncutPath().
  virtual FenceResult FenceRemoteEngine(const EngineKey& /*remote*/) { return FenceResult{}; }
  // Lets a fenced peer connect again. Returns whether it was fenced.
  virtual bool UnfenceRemoteEngine(const EngineKey& /*remote*/) { return false; }

  virtual bool CanHandle(const MemoryDesc& local, const MemoryDesc& remote) const { return true; }

  // Empty means this backend can handle the pair. Reasons exclude memory ids.
  virtual std::string RejectReason(const MemoryDesc& local, const MemoryDesc& remote) const {
    return CanHandle(local, remote) ? "" : "cannot handle this memory pair";
  }

  // Backend-specific descriptor bytes advertised to peers via EngineDesc.
  // Default is empty; backends override to publish their own metadata.
  virtual DescBlob GetEngineDescBlob() const { return {}; }
};

}  // namespace io
}  // namespace mori
