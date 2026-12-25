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
"""Ranks for ``test_ulysses_a2a_op.py``: back-to-back calls, each of another shape and
group count. In each, one rank starts late and another one attends slowly.

Every int32 of the operands is different, and the stand-in for attention mixes q, k and
v and reverses the tokens, so a late, stale or misplaced copy changes the result.
"""

import os

import torch
import torch.distributed as dist

from mori.cco import Communicator, UniqueId
from mori.ops.ulysses_a2a import UlyssesA2AOp

ROWS, HEADS_PER_RANK, HEAD_DIM = 8192, 8, 32
DELAY = 5_000_000  # cycles, a few ms


def _attend(q, k, v):
    return (q * 3 + k * 5 - v * 7).flip(0)


def _slow_attend(q, k, v):
    on_side = torch.cuda.current_stream() != torch.cuda.default_stream()
    torch.cuda._sleep(DELAY * (1 + on_side))  # the op's two streams end apart
    return _attend(q, k, v)


def main():
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(backend="gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    uid = [bytes(Communicator.get_unique_id()) if rank == 0 else None]
    dist.broadcast_object_list(uid, src=0)
    heads = HEADS_PER_RANK * world

    calls, want = [], []
    for call in range(4 * world):
        rows, groups = (ROWS // 2, ROWS)[call % 2], (1, 2, 4, 8)[call % 4]
        shape = (3, world * rows, heads, HEAD_DIM)
        qkv = torch.arange(torch.Size(shape).numel(), dtype=torch.int32, device="cuda")
        qkv = qkv.view(shape) + call * 1_000_003
        mine = slice(rank * rows, (rank + 1) * rows)
        # k and v stay slices of one tensor, as models pass them: rows are apart.
        q, k, v = qkv[:, mine].transpose(0, 1).contiguous().unbind(1)
        calls.append(((q.contiguous(), k, v), groups))
        want.append(_attend(*qkv)[mine].clone())

    with Communicator.init(world, rank, UniqueId.from_bytes(uid[0])) as comm:
        with UlyssesA2AOp(comm, operand_bytes=ROWS * heads * HEAD_DIM * 4) as op:
            got = []
            for call, (qkv, groups) in enumerate(calls):
                if rank == call // 4:  # each rank once with every group count
                    torch.cuda._sleep(DELAY)
                slow = rank == (call // 4 + 1) % world
                got.append(op(*qkv, _slow_attend if slow else _attend, groups))
                torch.full_like(got[-1], -1)  # reuses memory that the call let go
            wrong = [i for i, (a, b) in enumerate(zip(got, want)) if not a.equal(b)]
    assert not wrong, f"rank {rank}: wrong bytes in calls {wrong}"
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
