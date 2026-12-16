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
"""Transport probe: the all-gather poster hook moving a blockscale-shaped payload.

    MORI_SOCKET_IFNAME=lo MORI_ENABLE_SDMA=1 \\
    torchrun --standalone --nproc_per_node=8 examples/cco/ir/fusion_segments_probe.py

ag_gemm is ptpc only, because a K-block-major A scale (blockscale, mxfp8) is
strided per row band and its poster pushed one run per band. The poster hook
takes the payload as segments instead (``mori.cco.device.fusion``), and a
strided band is a 2D segment. This probe checks exactly that, with no GEMM:
every rank posts its rows (a 1D segment) and its blockscale-shaped scales (a 2D
segment: ``rows*4`` bytes per K block, ``M*4`` bytes apart) through
``cco_fusion_ag_gemm_post``, then checks every byte of the gathered rows, every
cell of the gathered scale matrix and every band flag.

``--negative`` describes the scales as one contiguous run instead, which must
fail the check: the control that keeps the check from passing vacuously.
"""

import argparse
import json
import os

import torch
import torch.distributed as dist
import triton

from mori.cco import (
    GDA_CONNECTION_NONE,
    CCODevCommRequirements,
    Communicator,
    UniqueId,
)
from mori.cco.device.fusion import Segment, segment_args
from mori.ir.triton import cco
from mori.tensor_utils import from_gpu_ptr

MAX_CHUNKS = 8
EPOCH = 7


@triton.jit
def _post(
    dc,
    win,
    rank,
    ws,
    epoch,
    chunks,
    flag_off,
    max_chunks,
    queues,
    a0,
    a1,
    a2,
    a3,
    a4,
    a5,
    a6,
    b0,
    b1,
    b2,
    b3,
    b4,
    b5,
    b6,
):
    cco.fusion_ag_gemm_post(
        dc=dc,
        win=win,
        rank=rank,
        ws=ws,
        epoch=epoch,
        chunks=chunks,
        flag_off=flag_off,
        max_chunks=max_chunks,
        queues=queues,
        s0_src=a0,
        s0_src_peer=a1,
        s0_dst=a2,
        s0_chunk=a3,
        s0_width=a4,
        s0_height=a5,
        s0_pitch=a6,
        s1_src=b0,
        s1_src_peer=b1,
        s1_dst=b2,
        s1_chunk=b3,
        s1_width=b4,
        s1_height=b5,
        s1_pitch=b6,
    )


def _align(x, a=4096):
    return (x + a - 1) // a * a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", type=int, default=512, help="rows per rank")
    ap.add_argument("-k", type=int, default=1024, help="row bytes (fp8 K)")
    ap.add_argument("--k-block", type=int, default=128)
    ap.add_argument("--chunks", type=int, default=2)
    ap.add_argument("--negative", action="store_true")
    args = ap.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="cpu:gloo,cuda:nccl")
    rank, ws = dist.get_rank(), dist.get_world_size()
    payload = [bytes(Communicator.get_unique_id()) if rank == 0 else None]
    dist.broadcast_object_list(payload, src=0)
    uid = UniqueId.from_bytes(payload[0])

    m_local, row_bytes, kb = args.m, args.k, args.k // args.k_block
    m_total, rows_chunk = ws * m_local, args.m // args.chunks
    data_off = 0
    scale_off = _align(data_off + m_total * row_bytes)
    flag_off = _align(scale_off + kb * m_total * 4)
    window_bytes = _align(flag_off + ws * MAX_CHUNKS * 4)

    def rows_of(r):
        i = torch.arange(m_local, device="cuda").view(-1, 1)
        j = torch.arange(row_bytes, device="cuda").view(1, -1)
        return ((r * 131 + i * 7 + j) % 251).to(torch.uint8)

    def scales_of(r):
        # Exactly representable: < 2^24.
        kk = torch.arange(kb, device="cuda").view(-1, 1)
        i = torch.arange(m_local, device="cuda").view(1, -1)
        return (r * 1_000_000 + kk * 10_000 + i).to(torch.float32)

    result = {}
    with Communicator.init(
        ws, rank, uid, per_rank_vmm=2 * window_bytes + (512 << 20)
    ) as comm:
        mem = comm.alloc_mem(window_bytes)
        win = comm.register_window(mem.ptr, mem.size)
        from_gpu_ptr(mem.ptr, (window_bytes,), torch.uint8).zero_()
        data = from_gpu_ptr(mem.ptr + data_off, (m_total, row_bytes), torch.uint8)
        scale = from_gpu_ptr(mem.ptr + scale_off, (kb, m_total), torch.float32)
        flags = from_gpu_ptr(mem.ptr + flag_off, (ws, MAX_CHUNKS), torch.int32)
        data[rank * m_local : (rank + 1) * m_local] = rows_of(rank)
        scale[:, rank * m_local : (rank + 1) * m_local] = scales_of(rank)
        torch.cuda.synchronize()

        reqs = CCODevCommRequirements()
        reqs.gda_connection_type = GDA_CONNECTION_NONE
        reqs.gda_signal_count = 0
        reqs.gda_counter_count = 0
        reqs.sdma_queue_count = 1
        dc = comm.create_dev_comm(reqs)

        rows = Segment(
            src=data_off + rank * m_local * row_bytes,
            dst=data_off + rank * m_local * row_bytes,
            chunk=rows_chunk * row_bytes,
            width=rows_chunk * row_bytes,
        )
        if args.negative:
            # Wrong on purpose: the band's scales as one contiguous run.
            scales = Segment(
                src=scale_off + rank * m_local * 4,
                dst=scale_off + rank * m_local * 4,
                chunk=rows_chunk * 4,
                width=rows_chunk * 4 * kb,
            )
        else:
            # A blockscale band: rows_chunk*4 bytes per K block, m_total*4 apart.
            scales = Segment(
                src=scale_off + rank * m_local * 4,
                dst=scale_off + rank * m_local * 4,
                chunk=rows_chunk * 4,
                width=rows_chunk * 4,
                height=kb,
                pitch=m_total * 4,
            )
        comm.barrier()
        _post[(1,)](
            dc.ptr,
            win.handle,
            rank,
            ws,
            EPOCH,
            args.chunks,
            flag_off,
            MAX_CHUNKS,
            1,
            *segment_args(rows, scales),
            num_warps=1,
            extern_libs=cco.get_extern_libs(),
        )
        torch.cuda.synchronize()
        comm.barrier()
        torch.cuda.synchronize()

        bad_rows = bad_scales = 0
        flags_ok = True
        for p in range(ws):
            got = data[p * m_local : (p + 1) * m_local]
            bad_rows += int((got != rows_of(p)).sum().item())
            got_s = scale[:, p * m_local : (p + 1) * m_local]
            bad_scales += int((got_s != scales_of(p)).sum().item())
            if p != rank:
                f = flags[p, : args.chunks]
                flags_ok = flags_ok and bool((f == EPOCH).all().item())
        ok = bad_rows == 0 and bad_scales == 0 and flags_ok
        oks = [None] * ws
        dist.all_gather_object(oks, (ok, bad_rows, bad_scales, flags_ok))
        if rank == 0:
            result = {
                "probe": "fusion_segments",
                "negative": args.negative,
                "world_size": ws,
                "m_local": m_local,
                "k_blocks": kb,
                "chunks": args.chunks,
                "validated": all(o[0] for o in oks),
                "bad_rows": sum(o[1] for o in oks),
                "bad_scales": sum(o[2] for o in oks),
                "flags_ok": all(o[3] for o in oks),
                "us": 0.0,
            }
            print("RESULT_JSON " + json.dumps(result, sort_keys=True), flush=True)
        comm.barrier()
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
