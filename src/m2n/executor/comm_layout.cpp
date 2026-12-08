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

// Attach needs the node layout before it registers its window, which comes before the
// device communicator that also carries it, and the group view before either.
#include "src/m2n/executor/comm_layout.hpp"

#include <limits.h>
#include <unistd.h>

#include <exception>
#include <string>

#include "mori/application/application.hpp"
#include "mori/application/topology/process_topology.hpp"
#include "mori/utils/host_utils.hpp"

namespace mori::m2n::executor {

namespace {

class Bootstrap final : public opt::AgreementChannel {
 public:
  explicit Bootstrap(mori::cco::ccoComm* comm) : comm_(comm) {}
  int Rank() const override { return comm_->rank; }
  int Size() const override { return comm_->worldSize; }
  opt::Status AllGather(const void* mine, size_t bytes, void* all) override {
    try {
      comm_->bootNet->Allgather(const_cast<void*>(mine), all, bytes);
    } catch (const std::exception& e) {
      return opt::Status::Unavailable(std::string("the bootstrap allgather failed: ") + e.what());
    }
    return opt::Status::Ok();
  }

 private:
  mori::cco::ccoComm* comm_;
};

}  // namespace

void CommNodeLayout(const mori::cco::ccoComm* comm, int* lsaSize, int* nodeStart) {
  *lsaSize = comm->lsaSize;
  *nodeStart = comm->myNodeStart;
}

opt::MemberRecord LocalRecord(const mori::cco::ccoComm* comm, int device, uint64_t planning) {
  opt::MemberRecord m;
  char hostname[HOST_NAME_MAX + 1] = {};
  gethostname(hostname, HOST_NAME_MAX);
  m.host = opt::HostKey(mori::ResolveNodeId(hostname));
  m.kfdNode = application::KfdNodeOfHipDevice(device);
  m.lsaStart = comm->myNodeStart;
  m.lsaSize = comm->lsaSize;
  m.planning = planning;
  // The NIC CCO's context picked for this rank's GDA traffic. A name too long for the
  // record leaves it empty, which leaves the group without a NIC map, as if unknown.
  if (comm->ctx) {
    if (application::RdmaDeviceContext* rdma = comm->ctx->GetRdmaDeviceContext()) {
      (void)opt::SetNic(&m, rdma->GetRdmaDevice()->Name());
    }
  }
  return m;
}

std::unique_ptr<opt::AgreementChannel> BootstrapChannel(mori::cco::ccoComm* comm) {
  return std::make_unique<Bootstrap>(comm);
}

}  // namespace mori::m2n::executor
