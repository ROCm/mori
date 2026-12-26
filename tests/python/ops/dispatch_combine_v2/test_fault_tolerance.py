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
"""Peer-wait timeout, fault mask and recovery of the v2 intranode EP kernels
(flydsl backend).

Run under pytest, this launches itself on 8 ranks with torchrun. The last rank
sits out two steps: its peers must time out and mask it, and run the next step
with no wait left to time out. It then runs one late step alone, and after
recover() on every rank the op must give correct results again.
"""
import os
import subprocess
import sys
import time

import pytest
import torch
import torch.distributed as dist

_NPROC = 8
_TIMEOUT_MS = 2000
_HIDDEN, _TOKENS, _EPR, _TOPK = 4096, 64, 32, 4


def _worker():
    from mori.cco import Communicator
    from mori.ops.dispatch_combine_v2 import (
        EpDispatchCombineConfig,
        EpDispatchCombineOp,
        EpDispatchRoutingHandle,
    )

    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    dist.init_process_group(backend="gloo")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dev = torch.device("cuda")
    uid = [Communicator.get_unique_id() if rank == 0 else None]
    dist.broadcast_object_list(uid, src=0)

    g = torch.Generator().manual_seed(1234 + rank)
    inp = torch.randn(_TOKENS, _HIDDEN, generator=g).to(torch.bfloat16).to(dev)
    wts = torch.rand(_TOKENS, _TOPK, generator=g).to(dev)
    # Each token goes to _TOPK different ranks, so no slot is dropped as a duplicate.
    pes = torch.stack(
        [torch.randperm(world, generator=g)[:_TOPK] for _ in range(_TOKENS)]
    )
    idx = pes * _EPR + torch.randint(0, _EPR, pes.shape, generator=g)
    idx = idx.to(torch.int32).to(dev)
    # Identity experts: combine sums a token's _TOPK copies.
    expected = (_TOPK * inp.float()).cpu()
    faulty = world - 1
    # With the faulty rank masked, its copy is left out.
    kept = (pes != faulty).sum(dim=1, keepdim=True)
    expected_masked = (kept * inp.float().cpu()).float()

    cfg = EpDispatchCombineConfig(
        rank=rank,
        world_size=world,
        hidden_dim=_HIDDEN,
        max_num_inp_token_per_rank=_TOKENS,
        num_experts_per_rank=_EPR,
        num_experts_per_token=_TOPK,
        data_type=torch.bfloat16,
        combine_mode=os.environ["COMBINE"],
        kernel_backend="flydsl",
        peer_wait_timeout_ms=_TIMEOUT_MS,
    )
    mask = torch.zeros(world, dtype=torch.int32, device=dev)

    def step(snapshot=False):
        start = time.monotonic()
        recv_x, _, _, _, _, routing = op.dispatch(
            inp, wts, None, idx, return_routing=True, snapshot=snapshot
        )
        torch.cuda.synchronize()
        out, _ = op.combine(recv_x, wts, routing=routing)
        torch.cuda.synchronize()
        return out.float().cpu(), time.monotonic() - start, routing

    def matches(out, want):
        return torch.allclose(out.view(_TOKENS, _HIDDEN), want, atol=5e-2, rtol=5e-2)

    def checked_step(snapshot=False):
        dist.barrier()
        out, _, routing = step(snapshot)
        assert matches(out, expected)
        return routing

    def query_mask():
        op.query_mask_buffer(mask)
        return mask.tolist()

    with Communicator.init(world, rank, uid[0], per_rank_vmm=4 << 30) as comm:
        with EpDispatchCombineOp(cfg, comm) as op:
            comm.barrier()
            # A routing handle from before the fault (scatter has no snapshot).
            handle = checked_step(snapshot=os.environ["COMBINE"] == "gather")
            assert query_mask() == [0] * world
            assert not op.any_peer_masked()
            dist.barrier()

            # reset() keeps the mask.
            neighbour = (rank + 1) % world
            op.update_mask_buffer(neighbour)
            op.reset()
            assert query_mask() == [int(r == neighbour) for r in range(world)]
            op.clean_mask_buffer()
            dist.barrier()

            if rank != faulty:
                assert step()[1] >= _TIMEOUT_MS / 1000
                assert query_mask() == [int(r == faulty) for r in range(world)]
                assert op.any_peer_masked()
                # The masked step returns the answer without the masked rank.
                out, elapsed, masked_handle = step()
                assert elapsed < _TIMEOUT_MS / 1000
                assert matches(out, expected_masked)
                # A handle from before the fault would still route to the
                # masked rank; one made under the mask replays.
                with pytest.raises(RuntimeError, match="routing replay refused"):
                    op.dispatch(inp, wts, None, idx, routing=handle)
                recv_x = op.dispatch(inp, wts, None, idx, routing=masked_handle)[0]
                torch.cuda.synchronize()
                out, _ = op.combine(recv_x, wts, routing=masked_handle)
                torch.cuda.synchronize()
                assert matches(out.float().cpu(), expected_masked)
                # Rebuilt from its tensors, the handle replays only with its mask.
                rebuilt = dict(
                    cur_rank_num_token=_TOKENS,
                    max_num_inp_token_across_ranks=(
                        masked_handle.max_num_inp_token_across_ranks
                    ),
                )
                tensors = masked_handle.tensors()
                with pytest.raises(RuntimeError, match="routing replay refused"):
                    op.dispatch(
                        inp,
                        wts,
                        None,
                        idx,
                        routing=EpDispatchRoutingHandle.from_tensors(
                            tensors, **rebuilt
                        ),
                    )
                op.dispatch(
                    inp,
                    wts,
                    None,
                    idx,
                    routing=EpDispatchRoutingHandle.from_tensors(
                        tensors,
                        peer_fault_mask=masked_handle.peer_fault_mask,
                        **rebuilt,
                    ),
                )
                torch.cuda.synchronize()
                assert query_mask() == [int(r == faulty) for r in range(world)]
            dist.barrier()
            if rank == faulty:
                # A late step: launched after its peers gave up, and finished
                # before any rank recovers.
                step()
            dist.barrier()

            op.recover()
            op.clean_mask_buffer()
            dist.barrier()

            for _ in range(2):
                checked_step()
            assert query_mask() == [0] * world
            dist.barrier()
    if rank == 0:
        print("# FT PASS", flush=True)


@pytest.mark.skipif(torch.cuda.device_count() < _NPROC, reason=f"needs {_NPROC} GPUs")
@pytest.mark.parametrize("combine_mode", ("gather", "scatter"))
def test_fault_recovery(combine_mode):
    pytest.importorskip("flydsl")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={_NPROC}",
            os.path.abspath(__file__),
        ],
        env={**os.environ, "COMBINE": combine_mode},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=900,
    )
    assert proc.returncode == 0 and "# FT PASS" in proc.stdout, proc.stdout


if __name__ == "__main__":
    _worker()
