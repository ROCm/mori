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

// compile_genco does not inherit CMake definitions. The host inbox still checks
// that the communicator has connected SDMA queues before launching anything.
#ifndef BUILD_CCO_SDMA
#define BUILD_CCO_SDMA 1
#endif

#include "ops/cco_sdma/all_gather.hpp"
#include "ops/cco_sdma/inbox.hpp"
#include "ops/cco_sdma/onehop.hpp"
#include "ops/cco_sdma/reduce_scatter.hpp"

using mori::cco::ccoDevComm;
using mori::cco::ccoWindow_t;
namespace sdma = mori::ops::cco_sdma;

extern "C" __global__ void cco_sdma_init_kernel(ccoWindow_t win, const ccoDevComm* comm,
                                                int32_t* ok_flag) {
  sdma::init_kernel(win, comm, ok_flag);
}

extern "C" __global__ __launch_bounds__(64) void cco_sdma_rs_post_and_wait_kernel(
    ccoWindow_t win, const ccoDevComm* comm, const uint8_t* input, size_t capacity, size_t bytes) {
  sdma::post_and_wait(win, comm, input, capacity, bytes, bytes);
}

#define CCO_SDMA_REDUCE(symbol, T)                                                              \
  extern "C" __global__ void symbol(ccoWindow_t win, const ccoDevComm* comm, const char* input, \
                                    T* output, size_t capacity, size_t packs) {                 \
    sdma::reduce_and_release_kernel<T>(win, comm, input, output, capacity, packs);              \
  }
CCO_SDMA_REDUCE(cco_sdma_rs_reduce_and_release_bf16, hip_bfloat16)
CCO_SDMA_REDUCE(cco_sdma_rs_reduce_and_release_fp16, __half)
CCO_SDMA_REDUCE(cco_sdma_rs_reduce_and_release_fp32, float)
#undef CCO_SDMA_REDUCE

extern "C" __global__ __launch_bounds__(64) void cco_sdma_ag_post_and_wait_kernel(
    ccoWindow_t win, const ccoDevComm* comm, const uint8_t* input, size_t capacity, size_t bytes) {
  sdma::post_and_wait(win, comm, input, capacity, bytes, 0);
}

extern "C" __global__ void cco_sdma_ag_copy_and_release_kernel(ccoWindow_t win,
                                                               const ccoDevComm* comm,
                                                               const char* input, char* output,
                                                               size_t capacity, size_t bytes) {
  sdma::ag_copy_and_release_kernel(win, comm, input, output, capacity, bytes);
}

extern "C" __global__ void cco_sdma_onehop_init_kernel(ccoWindow_t ctrl_win, const ccoDevComm* comm,
                                                       int32_t* ok_flag) {
  sdma::onehop_init_kernel(ctrl_win, comm, ok_flag);
}

extern "C" __global__ __launch_bounds__(64) void cco_sdma_onehop_post_kernel(
    ccoWindow_t ctrl_win, ccoWindow_t data_win, const ccoDevComm* comm, const char* input,
    size_t capacity, size_t bytes) {
  sdma::onehop_post_kernel(ctrl_win, data_win, comm, input, capacity, bytes);
}

extern "C" __global__ void cco_sdma_onehop_self_copy_kernel(ccoWindow_t ctrl_win,
                                                            ccoWindow_t data_win, int rank,
                                                            int ranks, const char* input,
                                                            size_t capacity, size_t bytes) {
  sdma::onehop_self_copy_kernel(ctrl_win, data_win, rank, ranks, input, capacity, bytes);
}

extern "C" __global__ __launch_bounds__(64) void cco_sdma_onehop_wait_kernel(
    ccoWindow_t ctrl_win, const ccoDevComm* comm) {
  sdma::onehop_wait_kernel(ctrl_win, comm);
}

extern "C" __global__ __launch_bounds__(64) void cco_sdma_onehop_release_credit_kernel(
    ccoWindow_t ctrl_win, const ccoDevComm* comm) {
  sdma::onehop_release_credit_kernel(ctrl_win, comm);
}
