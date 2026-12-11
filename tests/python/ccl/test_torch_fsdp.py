#!/usr/bin/env python3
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
"""FSDP2 training with ``MoriSdmaAllGather`` must match the default all-gather
bitwise: losses and updated parameters, for zero-copy (with and without a
pool), rank-major, and a block whose splits are not 4-byte aligned.
"""

import copy
import os

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn

import mori.shmem as shmem

from tests.python.utils import TorchDistContext, get_free_port

torch_fsdp = pytest.importorskip("mori.ccl.torch_fsdp")
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard  # noqa: E402

pytestmark = [
    pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires >=2 GPUs"),
    pytest.mark.skipif(
        os.environ.get("MORI_ENABLE_SDMA", "").strip().lower()
        not in ("1", "true", "yes", "on"),
        reason="requires MORI_ENABLE_SDMA=1",
    ),
]

_STEPS = 3


class _Block(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.up = nn.Linear(dim, hidden)
        self.down = nn.Linear(hidden, dim)

    def forward(self, x):
        return x + self.down(torch.relu(self.up(x)))


def _make_model(dim: int) -> nn.Module:
    torch.manual_seed(0)
    # The 33-wide block has odd shards, which bf16 cannot send as u32 lanes.
    blocks = [_Block(dim, 128), _Block(dim, 33), _Block(dim, 256), _Block(dim, 128)]
    return nn.Sequential(nn.Linear(dim, dim), *blocks, nn.Linear(dim, dim))


def _shard(model: nn.Module, dtype: torch.dtype) -> list[nn.Module]:
    mp = MixedPrecisionPolicy(param_dtype=dtype, reduce_dtype=dtype)
    blocks = [m for m in model if isinstance(m, _Block)]
    for block in blocks:
        fully_shard(block, mp_policy=mp, reshard_after_forward=True)
    fully_shard(model, mp_policy=mp, reshard_after_forward=False)
    return blocks


def _train(model, steps, device, rank):
    optim = torch.optim.AdamW(model.parameters(), lr=1e-2)
    gen = torch.Generator(device=device).manual_seed(100 + rank)
    losses = []
    for _ in range(steps):
        x = torch.randn(8, 64, device=device, generator=gen)
        loss = model(x).float().pow(2).mean()
        loss.backward()
        optim.step()
        optim.zero_grad(set_to_none=True)
        losses.append(loss.detach())
    return torch.stack(losses), [p.full_tensor() for p in model.parameters()]


def _install(model, blocks, zero_copy, use_pool, device):
    if not use_pool:
        comm = torch_fsdp.MoriSdmaAllGather(zero_copy_output=zero_copy)
        for m in [*blocks, model]:
            m.set_custom_all_gather(comm)
        return
    nbytes = 4 * sum(p.numel() + 16 for p in model.parameters())
    pool = torch_fsdp.MoriSdmaAllGatherPool([nbytes] * 3, device=device)
    for i, block in enumerate(blocks):
        block.set_custom_all_gather(
            torch_fsdp.MoriSdmaAllGather(
                zero_copy_output=zero_copy, output_pool=pool, buffer_index=i % 2
            )
        )
    model.set_custom_all_gather(
        torch_fsdp.MoriSdmaAllGather(
            zero_copy_output=zero_copy, output_pool=pool, buffer_index=2
        )
    )


_CONFIGS = [
    # (zero_copy, use_pool, dtype)
    (True, False, torch.bfloat16),
    (True, True, torch.bfloat16),
    (False, False, torch.bfloat16),
    (True, False, torch.float32),
]


def _worker(rank: int, world_size: int, port: int) -> None:
    with TorchDistContext(rank=rank, world_size=world_size, master_port=port):
        shmem.shmem_torch_process_group_init("default")
        device = torch.device("cuda", rank)
        # Registered outputs must outlive the MORI handle that registered them.
        keep = []
        try:
            for zero_copy, use_pool, dtype in _CONFIGS:
                base = _make_model(64).to(device)
                ref = copy.deepcopy(base)
                _shard(ref, dtype)
                ref_losses, ref_params = _train(ref, _STEPS, device, rank)

                model = copy.deepcopy(base)
                blocks = _shard(model, dtype)
                _install(model, blocks, zero_copy, use_pool, device)
                losses, params = _train(model, _STEPS, device, rank)
                keep.append(model)

                label = f"zero_copy={zero_copy} pool={use_pool} dtype={dtype}"
                assert torch.equal(
                    losses, ref_losses
                ), f"{label}: losses {losses.tolist()} != {ref_losses.tolist()}"
                for i, (got, want) in enumerate(zip(params, ref_params)):
                    assert torch.equal(got, want), f"{label}: parameter {i} differs"
                dist.barrier()
        finally:
            torch.cuda.synchronize()
            dist.barrier()
            shmem.shmem_finalize()


def test_torch_fsdp_matches_default_all_gather() -> None:
    world_size = min(8, torch.cuda.device_count())
    torch.multiprocessing.spawn(
        _worker, args=(world_size, get_free_port()), nprocs=world_size, join=True
    )
