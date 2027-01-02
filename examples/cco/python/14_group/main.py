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
"""One Group for the three collective ops of a MoE layer.

A layer sums its attention output over the ranks (a GEMM fused with its all-reduce), gathers
the KV of all ranks, and sends tokens to their experts and back. Each op used to need a
communicator of its own. In a Group they share one, so the ranks meet once, and one ``close``
ends them in the right order.

Single node, one GPU per rank:

    MORI_ENABLE_SDMA=1 torchrun --standalone --nproc_per_node=8 main.py
"""

import os

import torch
import torch.distributed as dist
from mori.group import Group
from mori.ops.dispatch_combine_v2 import EpDispatchCombineConfig, EpDispatchCombineOp
from mori.ops.gemm_ar import GemmAllReduceOp
from mori.ops.sdma_allgather import SdmaAllGatherOp

HIDDEN, TOKENS, EXPERTS_PER_RANK, TOPK = 1024, 512, 8, 4


def make_ep(comm):
    # A factory takes the rank and the number of ranks from the communicator it is given.
    cfg = EpDispatchCombineConfig(
        rank=comm.rank,
        world_size=comm.nranks,
        hidden_dim=HIDDEN,
        max_num_inp_token_per_rank=TOKENS,
        num_experts_per_rank=EXPERTS_PER_RANK,
        num_experts_per_token=TOPK,
        data_type=torch.bfloat16,
        combine_mode="gather",
    )
    return EpDispatchCombineOp(cfg, comm)


def moe(ep, x):
    """Every token to TOPK experts and back; each expert here returns what it gets."""
    experts = ep.cfg.world_size * EXPERTS_PER_RANK
    ids = torch.randint(0, experts, (len(x), TOPK), device="cuda", dtype=torch.int32)
    weights = torch.full((len(x), TOPK), 1.0 / TOPK, device="cuda")
    received, *_, routing = ep.dispatch(x, weights, None, ids, return_routing=True)
    out, _ = ep.combine(received, routing=routing)
    # A token goes once to each rank that has one of its experts.
    ranks = (ids // EXPERTS_PER_RANK).sort(dim=1).values
    copies = 1 + (ranks[:, 1:] != ranks[:, :-1]).sum(dim=1, keepdim=True)
    assert torch.equal(out, (copies * x.float()).to(out.dtype))
    return out


def main():
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("gloo")

    with Group.from_torch() as group:
        o_proj = group.build(
            "o_proj",
            lambda comm: GemmAllReduceOp(
                comm, n=4096, k=1024, m_max=1024, quant="bf16"
            ),
        )
        kv = group.build("kv", lambda comm: SdmaAllGatherOp(comm, 1 << 20))
        ep = group.build("ep", make_ep)

        for _ in range(4):
            o_proj.op.self_test()
            kv.op.self_test()
            moe(ep.op, torch.randn(TOKENS, HIDDEN, device="cuda").to(torch.bfloat16))
        if group.rank == 0:
            print(f"PASS: {group}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
