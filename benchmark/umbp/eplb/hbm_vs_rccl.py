# Copyright © Advanced Micro Devices, Inc. All rights reserved.
#
# MIT License
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

# EPLB expert move rank 0 (GPU 0) -> rank 1 (GPU 1), two processes, DSv4.1-Flash experts.
# RCCL: batch_isend_irecv, one P2POp per tensor x expert (SGLang's way).
# HBM copy: rank 1 opens rank 0's weights by CUDA IPC and pulls them with
# mori.umbp.UMBPHbmCopy.batch_copy, directly or over relay GPUs 2..N-1.
# Median of 20 calls after 5 warm-up; time = slowest rank for RCCL, the puller for HBM copy.
import os
import statistics
import time

import torch
import torch.distributed as dist
from torch.distributed import P2POp
from torch.multiprocessing.reductions import reduce_tensor

from mori.umbp import UMBPHbmCopy as H

SIZES = [11796480, 5898240, 737280, 368640]
K = 48
COUNTS = [1, 2, 8, 48]
WARM, ITERS = 5, 20

rank = int(os.environ["RANK"])
torch.cuda.set_device(rank)
dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
ngpu = torch.cuda.device_count()
relays_all = list(range(2, ngpu))
if rank == 1:
    H.enable_peer_access([0, 1] + relays_all)

w = [
    torch.full((K, s), 0x5A + i if rank == 0 else 0, dtype=torch.uint8, device="cuda")
    for i, s in enumerate(SIZES)
]
torch.cuda.synchronize()

# rank 0 hands its weights to rank 1 by CUDA IPC handle (not a pickled copy)

objs = [[reduce_tensor(t) for t in w] if rank == 0 else None]
dist.broadcast_object_list(objs, src=0)
peer_w = [fn(*args) for fn, args in objs[0]] if rank == 1 else None
if rank == 1:
    assert all(p.device.index == 0 for p in peer_w), [p.device for p in peer_w]


def rccl(ne):
    ops = [
        P2POp(dist.isend if rank == 0 else dist.irecv, t[e], 1 - rank)
        for e in range(ne)
        for t in w
    ]
    ts = []
    for it in range(WARM + ITERS):
        dist.barrier()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for r in dist.batch_isend_irecv(ops):
            r.wait()
        torch.cuda.synchronize()
        if it >= WARM:
            ts.append(time.perf_counter() - t0)
    t = torch.tensor([statistics.median(ts)], device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return t.item()


def hbm(ne, relays):
    ts = []
    if rank == 1:
        src = [t[e].data_ptr() for e in range(ne) for t in peer_w]
        dst = [t[e].data_ptr() for e in range(ne) for t in w]
        sz = [t[e].nbytes for e in range(ne) for t in w]
    for it in range(WARM + ITERS):
        dist.barrier()
        if rank == 1:
            t0 = time.perf_counter()
            H.batch_copy(0, 1, src, dst, sz, relays=relays)
            if it >= WARM:
                ts.append(time.perf_counter() - t0)
    t = torch.tensor([statistics.median(ts) if ts else 0.0], device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return t.item()


def check(ne):
    ok = torch.tensor(
        [
            (
                1
                if rank == 0
                else int(all(bool((t[:ne] == 0x5A + i).all()) for i, t in enumerate(w)))
            )
        ],
        device="cuda",
    )
    dist.all_reduce(ok, op=dist.ReduceOp.MIN)
    return bool(ok.item())


def reset():
    if rank == 1:
        for t in w:
            t.zero_()
        torch.cuda.synchronize()


for ne in COUNTS:
    mib = sum(SIZES) * ne / 2**20
    row = {}
    reset()
    row["rccl"] = (rccl(ne), check(ne))
    reset()
    row["hbm"] = (hbm(ne, []), check(ne))
    reset()
    row[f"hbm+{len(relays_all)}relay"] = (hbm(ne, relays_all), check(ne))
    if rank == 0:
        cells = "  ".join(
            f"{k}={v[0]*1e6:8.1f}us {sum(SIZES)*ne/v[0]/1e9:6.1f}GB/s ok={int(v[1])}"
            for k, v in row.items()
        )
        print(f"experts={ne:2d} MiB={mib:7.1f}  {cells}", flush=True)
dist.destroy_process_group()
