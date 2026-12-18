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
"""``warmup()`` coverage on the big path: after ``warmup()``, uneven calls at ``max_tokens`` across the early GEMM2
spans, the early floor, the pass size and ``None`` compile no new build.

torchrun, one node: ``torchrun --nproc_per_node=<4|8> mm_warm_check.py <net> <fp8|bf16> <m_max>`` (``net``: a
``mega_moe_bench.NETS`` key). Prints ``WCHK PASS`` / ``WCHK FAIL``. Needs ``mega_moe_bench.py`` next to this file.
"""

import os
import sys

import torch
import torch.distributed as dist

import mega_moe_bench as mb
from mori.cco import Communicator, UniqueId
from mori.ops.mega_moe import MegaMoeOp


def main():
    net_name, rows, m_max = sys.argv[1], sys.argv[2], int(sys.argv[3])
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    dist.init_process_group(backend="cpu:gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    payload = [bytes(Communicator.get_unique_id()) if rank == 0 else None]
    dist.broadcast_object_list(payload, src=0)
    uid = UniqueId.from_bytes(payload[0])
    net = dict(mb.NETS[net_name])
    model = mb.Model(net, rank, world, seed=1)
    kw = dict(
        experts=net["experts"],
        topk=net["topk"],
        hidden=net["hidden"],
        m_max=m_max,
        small=0,
        comb_rows=rows,
    )
    vmm = MegaMoeOp.vmm_bytes_for(world, **kw) + (512 << 20)
    E, k = net["experts"], net["topk"]
    with Communicator.init(world, rank, uid, per_rank_vmm=vmm) as comm:
        op = MegaMoeOp(
            comm,
            inter=net["inter"],
            swiglu_limit=net["swiglu_limit"],
            act=net["act"],
            swiglu_alpha=net["swiglu_alpha"],
            expert_weights=model.packed,
            **kw,
        )
        op.warmup()
        warm = set(op._builds)
        top = min(op.m_max, op.max_tok)
        edges = "1 2 64 256 257 512 513 640 641 768 769 1000 1023 1024 1025 1152 1500 1537 1538 1791 1792 2000"
        edges += " 2047 2048 2049 2560 3000 3072 3073 4095 4096 4097"
        mts = {int(v) for v in edges.split()} | {top - 1, top, top + 1, m_max}
        for a, b, *_ in op._g1_spans:
            mts |= {a - 1, a, a + 1, b, b + 1}
        mts |= {op._g1_early_min - 1, op._g1_early_min, op._g1_early_min + 1}
        mts = sorted(m for m in mts if 1 <= m <= m_max)
        g = torch.Generator(device="cuda").manual_seed(7 + rank)
        n = 0
        for mt in mts + [None]:
            mx = m_max if mt is None else mt
            for pat in range(3):
                fr = [
                    (1.0, 0.5, 0.0, 0.03),
                    (1.0, 1.0, 0.25, 0.75),
                    (0.01, 1.0, 0.6, 0.0),
                ][pat][rank % 4]
                t = mx if rank == pat % world else min(mx, int(mx * fr))
                if mt is None and pat:
                    t = min((600, 1500)[pat - 1], m_max)
                ids = torch.argsort(
                    torch.rand((t, E), device="cuda", generator=g), dim=1
                )[:, :k].to(torch.int32)
                wts = torch.rand((t, k), device="cuda", generator=g)
                x = torch.randn((t, net["hidden"]), device="cuda", generator=g).to(
                    torch.bfloat16
                )
                y = op(x, wts, ids, max_tokens=mt)
                if not bool(torch.isfinite(y).all()):
                    print(
                        f"rank {rank} non-finite output at T {t} max_tokens {mt}",
                        flush=True,
                    )
                n += 1
        torch.cuda.synchronize()
        new = set(op._builds) - warm
        bad = torch.tensor([len(new)], dtype=torch.int64)
        dist.all_reduce(bad)
        if new:
            print(
                f"rank {rank} new builds after warmup: {sorted(map(str, new))[:4]}",
                flush=True,
            )
        if rank == 0:
            print(
                f"WCHK {net_name} {rows} m_max {m_max} world {world}: warm builds {len(warm)} calls {n} "
                f"new {int(bad)} (all ranks)",
                flush=True,
            )
            print("WCHK PASS" if int(bad) == 0 else "WCHK FAIL", flush=True)
        dist.barrier()


if __name__ == "__main__":
    main()
