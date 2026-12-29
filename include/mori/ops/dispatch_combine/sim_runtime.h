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
#ifndef MORI_OPS_DISPATCH_COMBINE_SIM_RUNTIME_H
#define MORI_OPS_DISPATCH_COMBINE_SIM_RUNTIME_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// What a simulated HIP runtime gives the GPU-free EP ops (MORI_EP_SIM_ENABLE=1). The runtime runs
// no kernel: for each launch and graph replay of a registered kernel it calls mori's handler, and
// it times the op from the rows the handler posts. It exports mori_sim_runtime(); mori looks the
// symbol up in the process and links nothing.
#define MORI_SIM_RUNTIME_VERSION 1

// One handler call.
typedef struct mori_sim_call {
  uint32_t version, size;  // MORI_SIM_RUNTIME_VERSION, sizeof(mori_sim_call)
  const char* kernel;
  const void* args;  // the packed kernel arguments
  size_t args_size;
  uint32_t grid[3], block[3];
  void* stream;
  int phase;  // 0 eager launch, 2 graph replay
  int kernel_time;
  uint64_t graph;
  uint32_t node;
  void* user;
  int (*readable)(const void* p, size_t n);  // host-accessible
  void (*wrote)(void* p, size_t n);          // reports a host write of device memory
} mori_sim_call;

// This rank's part of an all-to-all op.
typedef struct mori_sim_a2a {
  uint64_t group;
  const uint32_t* rows_to;  // rows sent to each rank; NULL with transpose_of
  // > 0: the rows of that earlier op, one of the last nslot (a2a_info), sent back (combine)
  uint64_t transpose_of;
  double row_bytes;
  const void* payload;  // readable by the peers until each releases the op
  size_t payload_len;
  // > 0: a rank takes this many rows of the op at most, those of the lower ranks first. The others
  // are not sent, nor sent back.
  uint32_t recv_cap;
} mori_sim_a2a;

typedef int (*mori_sim_handler)(mori_sim_call*);  // 0 handled, 1 not ours, < 0 error
typedef void (*mori_sim_read_hook)(void* user, const void* p, size_t n, int block);

#define MORI_SIM_HANDLER_PREFIX 1u  // the name is a prefix
#define MORI_SIM_HANDLER_COMM 2u    // the handler may post

typedef struct mori_sim_runtime_t {
  uint32_t version, size;  // MORI_SIM_RUNTIME_VERSION, sizeof(mori_sim_runtime_t)
  int (*register_handler)(const char* kernel, unsigned flags, mori_sim_handler fn, void* user);
  // called before the host reads device memory (block = 1) and at syncs (p = NULL)
  int (*register_read_hook)(mori_sim_read_hook hook, void* user);
  // The all-to-all group `key`; 0 = refused. node: any number, the same for the ranks of one node.
  uint64_t (*a2a_open)(const char* key, int members, int me, int node, size_t payload_cap);
  int (*a2a_post)(mori_sim_call* c, const mori_sim_a2a* m, uint64_t* seq);  // 0 = posted as op seq
  const void* (*a2a_payload)(uint64_t group, uint64_t seq, int member, size_t* len, int block);
  int (*a2a_ready)(uint64_t group, uint64_t seq);  // every member posted op seq
  void (*a2a_release)(uint64_t group, uint64_t seq);
  // a member must release op s - nslot before it posts op s; an argument may be NULL
  int (*a2a_info)(uint64_t group, int* members, int* me, uint64_t* posted, uint32_t* nslot);
  // Optional (NULL): a host write outside a handler, values that kernel times depend on, counters.
  void (*host_wrote)(void* p, size_t n);
  int (*value_register)(const char* name, const void* p, uint32_t count, int type);
  int (*a2a_stats)(uint64_t* v, int n);
  const char* (*a2a_stat_name)(int i);
} mori_sim_runtime_t;

const mori_sim_runtime_t* mori_sim_runtime(void);

#ifdef __cplusplus
}
#endif
#endif
