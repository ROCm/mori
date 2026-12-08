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

// M2N attach agreeing on the group view, one process per GPU (the CCO test harness).
// Ranks that attach alike agree on one view, which their prepared plans record; one
// rank attaching with another configuration, an invalid one, or with MORI_M2N_CHECKSUM
// set alone, fails every rank's attach with the same message and leaves nothing to
// undo, so a matching attach still works after it. Each rank writes what it saw to a
// file, and after a barrier every rank checks that all of them saw the same.
//   test_m2n_attach [nranks]        fork mode on this node

#include <hip/hip_runtime.h>
#include <sys/stat.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "cco_test_harness.hpp"
#include "src/m2n/executor/executor.hpp"
#include "tests/cpp/m2n/m2n_test_util.hpp"

using namespace mori::cco;
using namespace mori::m2n;
using namespace m2n_test;

namespace {

std::string Dir() { return "/tmp/m2n_attach_" + std::to_string(getppid()); }

void Write(const std::string& name, int rank, const std::string& text) {
  mkdir(Dir().c_str(), 0700);
  std::ofstream(Dir() + "/" + name + "." + std::to_string(rank)) << text;
}

std::string Read(const std::string& name, int rank) {
  std::ifstream f(Dir() + "/" + name + "." + std::to_string(rank));
  std::stringstream s;
  s << f.rdbuf();
  return s.str();
}

// Whether every rank wrote what this one did.
bool AllSaw(ccoComm* comm, const std::string& name, int rank, int nranks, const std::string& mine) {
  Write(name, rank, mine);
  if (ccoBarrierAll(comm) != 0) return false;
  bool same = true;
  for (int r = 0; r < nranks; ++r) {
    const std::string theirs = Read(name, r);
    if (theirs != mine) {
      printf("[rank %d] %s: rank %d saw \"%s\", this rank \"%s\"\n", rank, name.c_str(), r,
             theirs.c_str(), mine.c_str());
      same = false;
    }
  }
  return ccoBarrierAll(comm) == 0 && same;
}

// Attaches with `config` (this rank's own), records what happened, and detaches.
bool Attempt(ccoComm* comm, int rank, int nranks, const char* name, const Config& config,
             bool wantSuccess, const char* wantText) {
  std::unique_ptr<Communicator> m2n;
  const auto t0 = std::chrono::steady_clock::now();
  const Result r = Communicator::Attach(comm, rank, nranks, config, &m2n);
  const double ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  bool ok = (r == Result::kSuccess) == wantSuccess;
  std::string seen;
  if (r == Result::kSuccess) {
    const mori::opt::GroupView& v = m2n->groupView();
    ok = ok && v.size == nranks && v.lsaDomains.size() == 1 && v.ranksPerDomain == nranks;
    // A prepared plan records the view it was planned under. A [4 * half, 64] tensor in
    // row tiles on the first half of the ranks, column tiles on the second.
    const int half = nranks / 2;
    const uint64_t rows = 4 * static_cast<uint64_t>(half), cols = 64 / static_cast<uint64_t>(half);
    const std::vector<planner::ReshardEntry> set = {
        {Layout({4, 64}, 2, {half}, 0, {0}), Layout({rows, cols}, 2, {half}, half, {1})}};
    std::shared_ptr<const Plan> plan;
    ok = ok && m2n->Prepare(set, &plan) == Result::kSuccess &&
         plan->groupFingerprint() == v.fingerprint && plan->topologyEpoch() == 0;
    seen = "attached " + std::to_string(v.fingerprint) + " domains " +
           std::to_string(v.lsaDomains.size()) + " nics " + std::to_string(v.nicOfRank.size());
    ok = m2n->Detach() == Result::kSuccess && ok;
  } else {
    seen = "refused (" + std::to_string(static_cast<int>(r)) + "): " + LastError();
    ok = ok && r == Result::kInvalidArgument && seen.find(wantText) != std::string::npos;
  }
  const bool alike = AllSaw(comm, name, rank, nranks, seen);
  if (rank == 0 || !ok || !alike) {
    printf("[rank %d] %s: %s (%.1f ms) -> %s\n", rank, name, seen.c_str(), ms,
           ok && alike ? "PASSED" : "FAILED");
    fflush(stdout);
  }
  return ok && alike;
}

}  // namespace

int run_test(int rank, int nranks, const ccoUniqueId& uid) {
  g_rank = rank;
  int numDevices = 0;
  HIP_CHECK(hipGetDeviceCount(&numDevices));
  HIP_CHECK(hipSetDevice(rank % numDevices));
  if (nranks < 2 || nranks % 2 != 0) {
    printf("[rank %d] needs an even number of ranks, not %d: SKIP\n", rank, nranks);
    return 0;
  }
  ccoComm* comm = nullptr;
  if (ccoCommCreate(uid, nranks, rank, 0, &comm) != 0) {
    fprintf(stderr, "[rank %d] ccoCommCreate failed\n", rank);
    _exit(1);
  }
  int failed = 0;
  const Config same;
  failed += !Attempt(comm, rank, nranks, "matching", same, true, "");

  Config odd = same;
  if (rank == nranks - 1) odd.chunkBytes = 512 << 10;
  failed += !Attempt(comm, rank, nranks, "one-rank-chunk-size", odd, false,
                     "differ in their M2N planning inputs");

  if (rank == 1) setenv("MORI_M2N_CHECKSUM", "1", 1);
  failed += !Attempt(comm, rank, nranks, "one-rank-checksum", same, false,
                     "differ in their M2N planning inputs");
  unsetenv("MORI_M2N_CHECKSUM");

  // A configuration only one rank passes, which its own checks refuse: every rank
  // learns of it, instead of the others waiting for that rank in a collective.
  Config invalid = same;
  if (rank == 2) invalid.slots = 0;
  failed += !Attempt(comm, rank, nranks, "one-rank-invalid-config", invalid, false,
                     "differ in their M2N planning inputs");

  failed += !Attempt(comm, rank, nranks, "matching-again", same, true, "");

  ccoBarrierAll(comm);
  if (rank == 0) {
    for (const char* name : {"matching", "one-rank-chunk-size", "one-rank-checksum",
                             "one-rank-invalid-config", "matching-again"}) {
      for (int r = 0; r < nranks; ++r)
        unlink((Dir() + "/" + name + "." + std::to_string(r)).c_str());
    }
    rmdir(Dir().c_str());
  }
  ccoCommDestroy(comm);
  printf("[rank %d] %d cases failed -> %s\n", rank, failed, failed ? "FAILED" : "PASSED");
  fflush(stdout);
  return failed ? 1 : 0;
}

int main(int argc, char** argv) {
  return ccoTestMain(argc, argv, "M2N attach agreement", "/tmp/m2n_attach_uid", 0);
}
