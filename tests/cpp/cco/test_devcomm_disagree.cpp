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
//
// The first DevComm of a one-node comm, with ranks that disagree on the ccoProxy connection
// type. Only the ranks that ask for FULL open their NIC, so nothing before the check of the
// request may be collective: every rank has to get -1, and the comm has to stay usable.
// Then a DevComm all ranks ask for alike, after which every rank knows every NIC.

#include <cstdio>
#include <cstdlib>

// Host-only on purpose: ccoComm is a complete type only in host translation units.
#include "cco_test_harness.hpp"
#include "mori/application/context/context.hpp"

using namespace mori::cco;

int run_test(int rank, int nranks, const ccoUniqueId& uid) {
  g_rank = rank;
  int numDevices = 0;
  HIP_CHECK(hipGetDeviceCount(&numDevices));
  HIP_CHECK(hipSetDevice(rank % numDevices));

  ccoComm* comm = nullptr;
  if (ccoCommCreate(uid, nranks, rank, 256ULL << 20, &comm) != 0) {
    fprintf(stderr, "[rank %d] CommCreate failed\n", rank);
    return 1;
  }

  int fails = 0;
  ccoDevCommRequirements reqs = CCO_DEV_COMM_REQUIREMENTS_INITIALIZER;
  reqs.gdaConnectionType = CCO_GDA_CONNECTION_NONE;
  reqs.gdaSignalCount = 8;
  reqs.proxySpscQueueCount = 1;
  reqs.proxyThreadCount = 1;
  reqs.proxyConnectionType = rank == 0 ? CCO_GDA_CONNECTION_FULL : CCO_GDA_CONNECTION_CROSSNODE;
  ccoDevComm dc{};
  if (const int rc = ccoDevCommCreate(comm, &reqs, &dc); rc != -1) {
    fprintf(stderr, "[rank %d] DevCommCreate returned %d, want -1\n", rank, rc);
    fails++;
  }
  ccoBarrierAll(comm);

  // Runners without intranode cross-rail RDMA cannot connect FULL.
  if (getenv("MORI_CCO_SKIP_GDA_FULL") == nullptr) {
    ccoDevCommRequirements full = CCO_DEV_COMM_REQUIREMENTS_INITIALIZER;
    full.gdaConnectionType = CCO_GDA_CONNECTION_FULL;
    ccoDevComm fullDc{};
    if (ccoDevCommCreate(comm, &full, &fullDc) != 0) {
      fprintf(stderr, "[rank %d] FULL DevCommCreate failed\n", rank);
      fails++;
    } else {
      const auto& ids = comm->ctx->PeIdentities();
      for (int r = 0; fullDc.gdaConnType == CCO_GDA_CONNECTION_FULL && r < nranks; r++) {
        if (!ids[r].ibdev.empty()) continue;
        fprintf(stderr, "[rank %d] rank %d has no NIC in the identity table\n", rank, r);
        fails++;
      }
      ccoDevCommDestroy(comm, &fullDc);
    }
  }
  ccoCommDestroy(comm);
  printf("[rank %d] %s\n", rank, fails == 0 ? "PASSED" : "FAILED");
  fflush(stdout);  // the harness leaves a rank through _exit
  return fails == 0 ? 0 : 1;
}

int main(int argc, char** argv) {
  return ccoTestMain(argc, argv, "CCO DevComm disagreement", "/tmp/cco_devcomm_disagree_uid",
                     19895);
}
