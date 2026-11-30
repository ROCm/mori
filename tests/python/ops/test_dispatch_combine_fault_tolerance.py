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
"""Peer-wait timeout, fault mask and recovery of the intranode EP kernels."""

import time

import pytest
import torch
import torch.distributed as dist

import mori
from tests.python.ops.dispatch_combine_test_utils import (
    EpDispatchCombineTestCase,
    assert_worker_results,
)

TIMEOUT_MS = 2000


def _test_fault_recovery(rank, world_size, kernel_type_name):
    config = mori.ops.EpDispatchCombineConfig(
        data_type=torch.bfloat16,
        rank=rank,
        world_size=world_size,
        hidden_dim=4096,
        scale_dim=0,
        scale_type_size=1,
        max_num_inp_token_per_rank=64,
        num_experts_per_rank=32,
        num_experts_per_token=8,
        max_token_type_size=4,
        block_num=64,
        warp_num_per_block=4,
        kernel_type=getattr(mori.ops.EpDispatchCombineKernelType, kernel_type_name),
    )
    op = mori.ops.EpDispatchCombineOp(config)
    op.set_peer_wait_timeout(TIMEOUT_MS)
    test_case = EpDispatchCombineTestCase(config)
    faulty = world_size - 1
    mask = torch.zeros(world_size, dtype=torch.int32, device="cuda")

    def query_mask():
        op.query_mask_buffer(mask)
        torch.cuda.synchronize()
        return mask.tolist()

    # Every rank draws the same data each round, including the one sitting out.
    test_case.run_test_once(op, test_case.gen_test_data(use_max_token_num=True))
    assert query_mask() == [0] * world_size
    dist.barrier()

    def run_alone():
        # run_test_once() syncs with a collective barrier, which the rank that
        # sits out never joins.
        _, indices, inputs, weights, scales = test_case.gen_test_data(
            use_max_token_num=True
        )
        start = time.monotonic()
        dispatch_output, dispatch_weights, _, _, recv_num_token = op.dispatch(
            inputs[rank], weights[rank], scales[rank], indices[rank]
        )
        torch.cuda.synchronize()
        combine_input = test_case._get_combine_input(
            op, dispatch_output, num_token=recv_num_token[0].item()
        )
        op.combine(combine_input, dispatch_weights, indices[rank], call_reset=False)
        torch.cuda.synchronize()
        return time.monotonic() - start

    # The faulty rank skips two steps: its peers must time out and mask it,
    # then run on with no wait left to time out.
    if rank != faulty:
        assert run_alone() >= TIMEOUT_MS / 1000
        assert query_mask() == [int(r == faulty) for r in range(world_size)]
        assert run_alone() < TIMEOUT_MS / 1000
    else:
        for _ in range(2):
            test_case.gen_test_data(use_max_token_num=True)
    dist.barrier()

    op.recover()
    op.clean_mask_buffer()
    torch.cuda.synchronize()
    dist.barrier()

    for _ in range(2):
        test_case.run_test_once(op, test_case.gen_test_data(use_max_token_num=True))
    assert query_mask() == [0] * world_size


@pytest.mark.parametrize("world_size", (8,))
@pytest.mark.parametrize("kernel_type", ("IntraNode", "IntraNodeLL"))
def test_fault_recovery(torch_dist_process_manager, world_size, kernel_type):
    for _ in range(world_size):
        torch_dist_process_manager.task_queue.put(
            (_test_fault_recovery, [world_size, kernel_type])
        )
    assert_worker_results(torch_dist_process_manager, world_size)
