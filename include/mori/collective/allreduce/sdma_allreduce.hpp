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

#include <hip/hip_runtime.h>

#include "mori/collective/collective_pub.hpp"
#include "mori/collective/core/wall_time.hpp"
#include "twoshot_sdma_kernel.hpp"

namespace mori {
namespace collective {

template <typename T>
double Allreduce_sdma(T* input, T* output, size_t total_count, hipStream_t stream) {
  int myPe = shmem::ShmemMyPe();
  int npes = shmem::ShmemNPes();
  size_t dtype_size = sizeof(T);

  // Register input buffer (elementCount elements per rank)
  application::SymmMemObjPtr inPutBuffObj =
      shmem::ShmemSymmetricRegister(static_cast<void*>(input), total_count * dtype_size);

  // Compute the padded shard size to determine transit buffer size.
  // This mirrors the kernel's elementCountPerRank calculation.
  // We don't know pack_size here at compile time for all T, so over-allocate
  // conservatively: npes * (total_count / npes + 16) * dtype_size.
  size_t ecpr_approx = (total_count / npes + 16);  // generous upper bound
  size_t transit_size = npes * ecpr_approx * dtype_size;

  // Allocate transit buffer (dstMemObj) for intermediate gather + reduce + allgather
  void* transit = shmem::ShmemMalloc(transit_size);
  if (transit == nullptr) {
    return -1;
  }
  application::SymmMemObjPtr transitObj = shmem::ShmemSymmetricRegister(transit, transit_size);

  // Allocate flags
  int flagsSize = npes * sizeof(uint64_t);
  void* flags = shmem::ShmemMalloc(flagsSize);
  if (flags == nullptr) {
    return -1;
  }
  ZeroDevice(flags, flagsSize);
  application::SymmMemObjPtr flagsObj = shmem::ShmemQueryMemObjPtr(flags);

  // Allocate and register barrier signal for start_sync
  size_t barrierSize = sizeof(RSBarrierSignal);
  void* barrierMem = shmem::ShmemMalloc(barrierSize);
  if (barrierMem == nullptr) {
    return -1;
  }
  application::SymmMemObjPtr barrierObj = shmem::ShmemSymmetricRegister(barrierMem, barrierSize);
  hipMemset(barrierMem, 0, barrierSize);

  // Local barrier token for AllGather generation signaling.
  void* agBarrierMem = shmem::ShmemMalloc(sizeof(CrossPeBarrier));
  if (agBarrierMem == nullptr) {
    return -1;
  }
  hipMemset(agBarrierMem, 0, sizeof(CrossPeBarrier));
  CrossPeBarrier* agBarrier = reinterpret_cast<CrossPeBarrier*>(agBarrierMem);

  assert(inPutBuffObj.IsValid());
  assert(transitObj.IsValid());
  assert(flagsObj.IsValid());
  assert(barrierObj.IsValid());

  constexpr int pack_size = packed_t<T>::P::size;
  constexpr int kMaxBlocks = 80;
  int threads = 512;
  int packedSize = static_cast<int>(total_count) / pack_size;
  int threadsPerRank = threads / npes;
  int partSize = packedSize / npes;
  int blocks = std::min(kMaxBlocks, (partSize + threadsPerRank - 1) / threadsPerRank);
  if (blocks < 1) blocks = 1;

  double start = CollectiveWallTime();
  ReduceScatterKernel<T><<<blocks, threads, 0, stream>>>(myPe, npes, inPutBuffObj, transitObj,
                                                         barrierObj, total_count);
  const size_t slotStrideElements = static_cast<size_t>(partSize) * pack_size;
  AllGatherSdmaKernel<T><<<1, 512, 0, stream>>>(myPe, npes, transitObj, transitObj, flagsObj,
                                                agBarrier, total_count, slotStrideElements, 0);

  // Synchronize GPU to ensure kernel completion
  hipError_t sync_err;
  if (stream != nullptr) {
    sync_err = hipStreamSynchronize(stream);
  } else {
    sync_err = hipDeviceSynchronize();
  }

  if (sync_err != hipSuccess) {
    fprintf(stderr, "PE %d: Failed to synchronize: %s\n", myPe, hipGetErrorString(sync_err));
    return -1.0;
  }

  double end = CollectiveWallTime();

  // Copy result from transit buffer to user output (first total_count elements)
  hipError_t copy_err =
      hipMemcpy(output, transit, total_count * dtype_size, hipMemcpyDeviceToDevice);
  if (copy_err != hipSuccess) {
    fprintf(stderr, "PE %d: Failed to copy result: %s\n", myPe, hipGetErrorString(copy_err));
    return -1.0;
  }

  shmem::ShmemFree(barrierMem);
  shmem::ShmemFree(agBarrierMem);

  return end - start;
}

}  // namespace collective
}  // namespace mori
