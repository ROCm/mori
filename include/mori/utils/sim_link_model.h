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
#ifndef MORI_UTILS_SIM_LINK_MODEL_H
#define MORI_UTILS_SIM_LINK_MODEL_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// The links of the simulated hardware, from a library outside mori. MORI-IO and UMBP load the
// library that MORI_SIM_LINK_LIB names in their simulation modes and call its
// mori_sim_link_model(). Any thread may call the functions, and mori keeps the rates it gets. The
// library is loaded into processes that have no HIP runtime, such as a UMBP server.
#define MORI_SIM_LINK_MODEL_VERSION 1

#define MORI_SIM_HOST 0  // memory
#define MORI_SIM_GPU 1

#define MORI_SIM_PCIE 0  // what carries the bytes
#define MORI_SIM_XGMI 1
#define MORI_SIM_RDMA 2
#define MORI_SIM_TCP 3

// A transfer, for a model whose transfers share the links.
typedef struct mori_sim_transfer_t {
  uint32_t size;  // sizeof(mori_sim_transfer_t)
  int transport;
  uint64_t src, dst;  // places
  uint64_t bytes;
  // The transfers of one queue go one after another, in the order of begin. A number of this
  // process; 0 = no queue.
  uint64_t queue;
  // CLOCK_MONOTONIC: from when to when it holds its queue, fixed costs included, with the links to
  // itself.
  int64_t start_ns, end_ns;
  int read;           // the side that posts it reads
  int traffic_class;  // of RDMA, -1 = not set
} mori_sim_transfer_t;

typedef struct mori_sim_link_model_t {
  uint32_t version, size;  // MORI_SIM_LINK_MODEL_VERSION, sizeof(mori_sim_link_model_t)
  // Where memory of this process is, in the library's own numbering; 0 = unknown. index: the GPU's
  // ordinal or the NUMA node, -1 = unknown; addr may be NULL. The number goes to the peers that get
  // the memory's descriptor, so it has to be valid in every process that loads the library.
  uint64_t (*place)(int memory, int index, const void* addr);
  // The bytes per second that one transfer from src to dst gets alone. INFINITY: no link limits it;
  // 0: there is no such path.
  double (*rate)(uint64_t src, uint64_t dst, int transport);

  // Optional: the three are NULL, or `size` ends before them, when each transfer is alone. mori
  // holds locks when it calls them, to keep the order of a queue: they have to return at once. A
  // transfer starts: a number for it, or 0 when it shares nothing.
  uint64_t (*begin)(const mori_sim_transfer_t* transfer);
  // When it is over (CLOCK_MONOTONIC), as known now: at end_ns, or later by what the others on its
  // links take. The time can still move while it is ahead, so mori asks again then, or after a
  // second when it is further away. A time that has passed is final and frees the number.
  int64_t (*finish)(uint64_t transfer);
  void (*cancel)(uint64_t transfer);
} mori_sim_link_model_t;

const mori_sim_link_model_t* mori_sim_link_model(void);

#ifdef __cplusplus
}
#endif
#endif
