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

#include <hip/hip_runtime_api.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <mutex>
#include <optional>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

#include "mori/application/transport/rdma/providers/dv_loader.hpp"
#include "mori/application/transport/rdma/providers/ionic/ionic_dv.h"
#include "mori/application/transport/rdma/rdma.hpp"
#include "mori/core/transport/rdma/providers/ionic/ionic_defs.hpp"
#include "mori/core/transport/rdma/providers/ionic/ionic_fw.h"

namespace mori {
namespace application {
// BNXT UDP sport configuration constants
static constexpr uint32_t IONIC_UDP_SPORT_ARRAY_SIZE = 4;

/* ---------------------------------------------------------------------------------------------- */
/*                                        Firmware Version                                        */
/* ---------------------------------------------------------------------------------------------- */
// An ionic (AINIC) firmware version: "1.117.5-a-58" is (1, 117, 5, 58), and
// versions compare in that order.
using IonicFwVersion = std::tuple<int, int, int, int>;

// Parse "1.117.5-a-58" or "1.117.5-a58"; nullopt for anything else.
std::optional<IonicFwVersion> ParseIonicFwVersion(const char* fw_ver);

// The firmware version RDMA device `dev_name` reports in sysfs.
std::optional<IonicFwVersion> ReadIonicFwVersion(const char* dev_name);

// When a READ is retransmitted while its QP keeps several in flight, 1.117.5 firmware can
// report it complete before all of its data is written, or move the QP to the error state
// without failing a work request. Seen on a-45, a-77 and a-196; until a build with the fix
// is known, every later 1.117.5 build counts (Known Issues in docs/MORI-IO-GUIDE.md).
bool HasIonicReadIssue(const IonicFwVersion& fw);

/* ---------------------------------------------------------------------------------------------- */
/*                                        Device Attributes                                       */
/* ---------------------------------------------------------------------------------------------- */
static size_t GetIonicCqeSize() { return sizeof(struct ionic_v1_cqe); }

/* ---------------------------------------------------------------------------------------------- */
/*                                 Device Data Structure Container                                */
/* ---------------------------------------------------------------------------------------------- */
// TODO: refactor IonicCqContainer so its structure is similar to IonicQpContainer
class IonicCqContainer {
 public:
  IonicCqContainer(ibv_context* context, const RdmaEndpointConfig& config, ibv_pd* pd);
  ~IonicCqContainer();

 public:
  RdmaEndpointConfig config;
  uint32_t cqeNum;

 public:
  uint32_t cqn{0};
  void* cqUmemAddr{nullptr};
  void* cqDbrUmemAddr{nullptr};
  void* cqUmem{nullptr};
  void* cqDbrUmem{nullptr};
  void* cqUar{nullptr};
  void* cqUarPtr{nullptr};
  ibv_cq* cq{nullptr};
};

class IonicDeviceContext;  // Forward declaration

typedef struct device_agent {
  hsa_agent_t agent;
  hsa_amd_memory_pool_t pool;
} device_agent_t;

class IonicQpContainer {
 public:
  IonicQpContainer(ibv_context* context, const RdmaEndpointConfig& config, ibv_cq* cq, ibv_pd* pd,
                   IonicDeviceContext* device_context);
  ~IonicQpContainer();

  void ModifyRst2Init();
  void ModifyInit2Rtr(const RdmaEndpointHandle& local_handle,
                      const RdmaEndpointHandle& remote_handle, const ibv_port_attr& portAttr,
                      uint32_t qpn = 0);
  void ModifyRtr2Rts(const RdmaEndpointHandle& local_handle,
                     const RdmaEndpointHandle& remote_handle);

  void* GetSqAddress();
  void* GetMsntblAddress();
  void* GetRqAddress();

  IonicDeviceContext* GetDeviceContext() { return device_context; }

 private:
  void DestroyQueuePair();

 public:
  ibv_context* context;
  IonicDeviceContext* device_context;

 public:
  RdmaEndpointConfig config;

 public:
  size_t qpn{0};
  uint16_t wqeNum{0};
  char dev_name[24];
  ionic_dv_ctx dvctx;
  ibv_qp* qp{nullptr};
  void* gpu_db_page{nullptr};
  bool dbPageLocked{false};
  uint64_t* db_page_u64{nullptr};
  uint64_t* gpu_db_page_u64{nullptr};
  uint64_t* gpu_db_ptr{nullptr};
  uint64_t* gpu_db_cq{nullptr};
  uint64_t* gpu_db_sq{nullptr};
  uint64_t* gpu_db_rq{nullptr};

  ionic_dv_cq dvcq;
  uint64_t* cq_dbreg{nullptr};
  uint64_t cq_dbval{0};
  uint64_t cq_mask{0};
  struct ionic_v1_cqe* ionic_cq_buf{nullptr};
  ionic_dv_qp dvqp;
  uint64_t* sq_dbreg{nullptr};
  uint64_t sq_dbval{0};
  uint64_t sq_mask{0};
  struct ionic_v1_wqe* ionic_sq_buf{nullptr};

  uint64_t* rq_dbreg{nullptr};
  uint64_t rq_dbval{0};
  uint64_t rq_mask{0};
  struct ionic_v1_wqe* ionic_rq_buf{nullptr};

  // Atomic internal buffer fields
  void* atomicIbufAddr{nullptr};
  size_t atomicIbufSize{0};
  ibv_mr* atomicIbufMr{nullptr};
};

/* ---------------------------------------------------------------------------------------------- */
/*                                       IonicDeviceContext                                       */
/* ---------------------------------------------------------------------------------------------- */
class IonicDeviceContext : public RdmaDeviceContext {
 public:
  IonicDeviceContext(RdmaDevice* rdma_device, ibv_context* context, ibv_pd* inPd);
  ~IonicDeviceContext();

  virtual RdmaEndpoint CreateRdmaEndpoint(const RdmaEndpointConfig&) override;
  virtual void ConnectEndpoint(const RdmaEndpointHandle& local, const RdmaEndpointHandle& remote,
                               uint32_t qpn = 0) override;
  bool DestroyRdmaEndpointNoThrow(const RdmaEndpoint&) noexcept override;
  bool SupportsEndpointDestroy() const override { return true; }
  static void pd_release(ibv_pd* pd, void* pd_context, void* ptr, uint64_t resource_type);
  static void* pd_alloc_device_uncached(ibv_pd* pd, void* pd_context, size_t size, size_t alignment,
                                        uint64_t resource_type);
  // Descriptor-ring allocators handing the provider a dmabuf fd instead of a bare VA, so the
  // CQ/SQ/RQ rings are registered the same way the data path registers user buffers.
  static int pd_alloc_dmabuf(ibv_pd* pd, void* pd_context, size_t size, uint64_t resource_type,
                             struct ionic_dmabuf_alloc_result* result);
  static void pd_free_dmabuf(ibv_pd* pd, void* pd_context, int fd, uint64_t offset,
                             uint64_t resource_type);
  void create_parent_domain(ibv_context* context, struct ibv_pd* pd_orig);

 private:
  // Exported device chunks that pd_alloc_dmabuf carves CQ/SQ/RQ rings from, keyed by the
  // chunk's dma-buf fd. (fd, offset) is all pd_free_dmabuf gets back, so it names one ring.
  // Slices are not reused; a chunk is freed with its last ring.
  struct DmabufChunk {
    void* base{nullptr};
    size_t size{0};
    uint64_t exportOffset{0};
    int device{-1};
    int fd{-1};
    size_t used{0};
    std::unordered_set<uint64_t> live;
  };
  std::mutex dmabufRingsMutex;
  std::unordered_map<int, DmabufChunk> dmabufChunks;
  bool dmabufRingsEnabled{false};

  uint32_t pdn;
  struct ibv_pd* pd_uxdma[2]{};

  std::unordered_map<uint32_t, IonicCqContainer*> cqPool;
  std::unordered_map<uint32_t, IonicQpContainer*> qpPool;
};

class IonicDevice : public RdmaDevice {
 public:
  IonicDevice(ibv_device* device);
  ~IonicDevice();

  RdmaDeviceContext* CreateRdmaDeviceContext() override;
};
}  // namespace application
}  // namespace mori
