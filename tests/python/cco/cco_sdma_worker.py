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
"""Ranks for ``test_cco_sdma.py``: rank 0 prints one ``RESULT_JSON`` line per case."""

import json
import os
from unittest import mock

import pytest
import torch
import torch.distributed as dist
from mori.cco import Communicator, UniqueId
from mori.ops.cco_sdma import CcoSdmaInbox

CAPACITY = 4 << 20


def case_setup_fault(comm, stream, agree):
    """Fail after all ranks have opened their peer IPC handles and voted."""
    baseline = len(comm._resources)
    last = comm.rank == comm.nranks - 1
    expected = "injected" if last else "CCO SDMA setup failed on another rank"

    def fail(self, queues):
        raise RuntimeError("injected")

    with mock.patch.object(CcoSdmaInbox, "_init", fail if last else CcoSdmaInbox._init):
        with pytest.raises(RuntimeError, match=f"^{expected}$"):
            CcoSdmaInbox(comm, CAPACITY, agree=agree, stream=stream)
    assert len(comm._resources) == baseline
    assert comm.is_valid
    return {"ok": True}


def case_lifecycle(comm, stream, agree):
    # Reject setup during capture even when the target stream is idle.
    idle = torch.cuda.Stream()
    with pytest.raises(RuntimeError, match="outside graph capture"):
        with torch.cuda.graph(torch.cuda.CUDAGraph(), stream=stream):
            CcoSdmaInbox(comm, CAPACITY, agree=agree, stream=idle)
    assert not comm._resources

    inbox = CcoSdmaInbox(comm, CAPACITY, agree=agree, stream=stream, cached=False)
    assert inbox.uncached
    with pytest.raises(KeyError, match="boom"), inbox:
        raise KeyError("boom")
    with pytest.raises(RuntimeError, match="inbox is tainted"), inbox:
        raise AssertionError("tainted inbox was reopened")
    dist.barrier()
    inbox.close()
    assert len(comm._resources) == 0
    dist.barrier()

    inbox = CcoSdmaInbox(comm, CAPACITY, agree=agree, stream=stream, cached=True)
    assert not inbox.uncached
    dist.barrier()
    comm.close_all_resources()
    with pytest.raises(RuntimeError, match="inbox is closed"), inbox:
        raise AssertionError("invalidated inbox was reopened")
    inbox.close()
    assert len(comm._resources) == 0 and comm.is_valid
    return {"ok": True}


def print_case(name, result):
    per_rank = [None] * dist.get_world_size()
    dist.all_gather_object(per_rank, result)
    if dist.get_rank() == 0:
        print(
            "RESULT_JSON " + json.dumps({"case": name, "ranks": per_rank}), flush=True
        )


def main():
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    dist.init_process_group(backend="cpu:gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    uid = [bytes(Communicator.get_unique_id()) if rank == 0 else None]
    dist.broadcast_object_list(uid, src=0)
    comm = Communicator.init(
        world,
        rank,
        UniqueId.from_bytes(uid[0]),
        per_rank_vmm=CcoSdmaInbox.per_rank_vmm(CAPACITY, world),
    )

    def agree(ok):
        flag = torch.tensor([int(ok)])
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
        return bool(flag.item())

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        print_case("setup_fault", case_setup_fault(comm, stream, agree))
        print_case("lifecycle", case_lifecycle(comm, stream, agree))
    dist.barrier()
    comm.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
