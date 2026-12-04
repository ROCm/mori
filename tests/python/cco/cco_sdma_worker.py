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
"""Ranks for ``test_cco_sdma.py``: rank 0 prints one ``RESULT_JSON`` line per case.

The eager and graph cases share an inbox, checking that reduce-scatter and
all-gather advance the same epoch and credit timeline.
"""

import json
import os
from unittest import mock

import pytest
import torch
import torch.distributed as dist
from mori.cco import Communicator, UniqueId
from mori.ops.cco_sdma import (
    RS_DTYPES,
    CcoSdmaAllGather,
    CcoSdmaInbox,
    CcoSdmaReduceScatter,
)

CAPACITY = 4 << 20
SHARD_BYTES = (16, (64 << 10) + 16, CAPACITY)
AG_DTYPES = (torch.int32, torch.float16, torch.uint8)
GRAPH_EPOCHS = 10


def _rs_input(rank, world, n, dtype, salt):
    """Small integers, so the sum over ranks is exact in every dtype."""
    idx = torch.arange(world * n, device="cuda").view(world, n)
    return ((idx * 7 + rank * 3 + salt) % 13 - 6).to(dtype)


def _rs_want(rank, world, n, dtype, salt):
    total = sum(_rs_input(r, world, n, torch.float32, salt)[rank] for r in range(world))
    return total.view(1, n).to(dtype)


def _ag_input(rank, n, dtype, salt):
    return ((torch.arange(n, device="cuda") + rank * n + salt) % 251).to(dtype)


def _ag_want(world, n, dtype, salt):
    return ((torch.arange(world * n, device="cuda") + salt) % 251).to(dtype)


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


def case_validation(rs, ag, stream):
    """Bad buffers raise before a launch: the cases after this one still pair up."""
    world, rank = rs.inbox.world_size, rs.inbox.rank
    good = torch.zeros(world, 4, device="cuda")
    bad = [
        lambda: rs.reduce_scatter(torch.zeros(2, 4, device="cuda"), good),
        lambda: rs.reduce_scatter(good[rank].view(1, 4).int(), good.int()),
        lambda: rs.reduce_scatter(torch.zeros(1, 4), good),
        lambda: rs.reduce_scatter(good[rank].view(1, 4), good, torch.cuda.Stream()),
        lambda: ag.all_gather(good, torch.zeros(2, 4, device="cuda")),
        lambda: ag.all_gather(good, good[(rank + 1) % world].view(1, 4)),
        lambda: ag.all_gather(
            torch.zeros(world, CAPACITY // 4 + 4, device="cuda"),
            torch.zeros(1, CAPACITY // 4 + 4, device="cuda"),
        ),
        lambda: ag.all_gather(good, good[rank].view(1, 4), torch.cuda.Stream()),
    ]
    raised = 0
    for call in bad:
        try:
            call()
        except ValueError:
            raised += 1
    # Unforked capture on another stream must fail instead of silently escaping.
    unforked_ok = False
    try:
        with torch.cuda.graph(torch.cuda.CUDAGraph()):
            rs.reduce_scatter(good[rank].view(1, 4), good)
    except ValueError:
        unforked_ok = True
    return {"ok": raised == len(bad) and unforked_ok, "raised": raised}


def case_eager(rs, ag, stream):
    """Every dtype at one pack, an uneven size and the full capacity."""
    world, rank = rs.inbox.world_size, rs.inbox.rank
    bad = []
    salt = 0
    for nbytes in SHARD_BYTES:
        for dtype in RS_DTYPES:
            salt += 1
            n = nbytes // dtype.itemsize
            src = _rs_input(rank, world, n, dtype, salt)
            out = torch.empty(1, n, dtype=dtype, device="cuda")
            rs.reduce_scatter(out, src, stream)
            stream.synchronize()
            if not torch.equal(out, _rs_want(rank, world, n, dtype, salt)):
                bad.append(("rs", nbytes, str(dtype)))
        for dtype in AG_DTYPES:
            salt += 1
            n = nbytes // dtype.itemsize
            src = _ag_input(rank, n, dtype, salt)
            out = torch.empty(world * n, dtype=dtype, device="cuda")
            ag.all_gather(out, src, stream)
            stream.synchronize()
            if not torch.equal(out, _ag_want(world, n, dtype, salt)):
                bad.append(("ag", nbytes, str(dtype)))
    if world >= 4:
        # Narrow BF16 accumulation rounds 256 + 1 back to 256 before cancellation.
        value = (256.0, 1.0, -256.0)[rank] if rank < 3 else 0.0
        src = torch.full((world, 8), value, dtype=torch.bfloat16, device="cuda")
        out = torch.empty_like(src[:1])
        rs.reduce_scatter(out, src, stream)
        stream.synchronize()
        if not torch.equal(out, torch.ones_like(out)):
            bad.append(("rs", "BF16 FP32 accumulation"))
    # In place: the output is the local input shard / the input is the local slice.
    n = 4096
    src = _rs_input(rank, world, n, torch.float32, 99)
    rs.reduce_scatter(src[rank].view(1, n), src)
    out = torch.empty(world, n, dtype=torch.int32, device="cuda")
    out[rank].copy_(_ag_input(rank, n, torch.int32, 99))
    ag.all_gather(out.view(-1), out[rank])
    stream.synchronize()
    if not torch.equal(src[rank].view(1, n), _rs_want(rank, world, n, src.dtype, 99)):
        bad.append(("rs", "in place"))
    if not torch.equal(out.view(-1), _ag_want(world, n, torch.int32, 99)):
        bad.append(("ag", "in place"))
    return {"ok": not bad, "bad": bad}


def case_graph(rs, ag, stream):
    """Both collectives captured once: replayed on new data, then back to back."""
    world, rank = rs.inbox.world_size, rs.inbox.rank
    n = 64 << 10
    rs_in = torch.zeros(world, n, dtype=torch.bfloat16, device="cuda")
    rs_out = torch.zeros(1, n, dtype=torch.bfloat16, device="cuda")
    ag_in = torch.zeros(n, dtype=torch.int32, device="cuda")
    ag_out = torch.zeros(world * n, dtype=torch.int32, device="cuda")
    rs_acc = torch.zeros(1, n, dtype=torch.float32, device="cuda")
    ag_acc = torch.zeros(world * n, dtype=torch.int64, device="cuda")
    graph = torch.cuda.CUDAGraph()
    stream.synchronize()
    with torch.cuda.graph(graph, stream=stream):
        rs.reduce_scatter(rs_out, rs_in)
        ag.all_gather(ag_out, ag_in)
        rs_acc.add_(rs_out)
        ag_acc.add_(ag_out)
    stream.synchronize()

    fresh = True
    for salt in range(GRAPH_EPOCHS):
        rs_in.copy_(_rs_input(rank, world, n, rs_in.dtype, salt))
        ag_in.copy_(_ag_input(rank, n, ag_in.dtype, salt))
        graph.replay()
        stream.synchronize()
        fresh &= torch.equal(rs_out, _rs_want(rank, world, n, rs_out.dtype, salt))
        fresh &= torch.equal(ag_out, _ag_want(world, n, ag_out.dtype, salt))

    # No host sync between replays: only the device credits pace the slots.
    salt = GRAPH_EPOCHS - 1
    rs_acc.zero_()
    ag_acc.zero_()
    for _ in range(GRAPH_EPOCHS):
        graph.replay()
    stream.synchronize()
    rs_want = _rs_want(rank, world, n, torch.float32, salt) * GRAPH_EPOCHS
    ag_want = _ag_want(world, n, torch.int64, salt) * GRAPH_EPOCHS
    queued = torch.equal(rs_acc, rs_want) and torch.equal(ag_acc, ag_want)
    return {"ok": fresh and queued, "fresh": fresh, "queued": queued}


def case_interleaved(rs, ag, stream):
    """Eager reduce-scatter and all-gather alternate with no host sync between."""
    world, rank = rs.inbox.world_size, rs.inbox.rank
    held = []
    for salt in range(12):
        n = 1024 * (1 + salt % 3)
        if salt % 3 == 2:  # two of a kind in a row, too
            src = _ag_input(rank, n, torch.int32, salt)
            out = torch.empty(world * n, dtype=torch.int32, device="cuda")
            ag.all_gather(out, src)
            held.append((out, src, _ag_want(world, n, torch.int32, salt)))
        dtype = RS_DTYPES[salt % 3]
        src = _rs_input(rank, world, n, dtype, salt)
        out = torch.empty(1, n, dtype=dtype, device="cuda")
        rs.reduce_scatter(out, src)
        held.append((out, src, _rs_want(rank, world, n, dtype, salt)))
        src = _ag_input(rank, n, torch.uint8, salt)
        out = torch.empty(world * n, dtype=torch.uint8, device="cuda")
        ag.all_gather(out, src)
        held.append((out, src, _ag_want(world, n, torch.uint8, salt)))
    stream.synchronize()
    bad = [i for i, (out, _, want) in enumerate(held) if not torch.equal(out, want)]
    return {"ok": not bad, "bad": bad}


def case_lifecycle_cached(comm, stream, agree):
    """Run six cached epochs and verify closing one op leaves its sibling usable."""
    rank, world = comm.rank, comm.nranks
    bad = []

    n = 16 << 10
    inbox = CcoSdmaInbox(comm, CAPACITY, agree=agree, stream=stream, cached=True)
    if inbox.uncached:
        bad.append("cached_reported_uncached")
    rs_a = CcoSdmaReduceScatter(comm, inbox=inbox)
    rs_b = CcoSdmaReduceScatter(comm, inbox=inbox)
    for salt in range(6):
        src = _rs_input(rank, world, n, torch.bfloat16, 200 + salt)
        out = torch.empty(1, n, dtype=torch.bfloat16, device="cuda")
        (rs_a if salt % 2 == 0 else rs_b).reduce_scatter(out, src, stream)
        stream.synchronize()
        if not torch.equal(out, _rs_want(rank, world, n, torch.bfloat16, 200 + salt)):
            bad.append(("cached_epoch", salt))
    stream.synchronize()
    dist.barrier()

    # Closing one borrowed op leaves the shared inbox open for the sibling op.
    rs_a.close()
    try:
        rs_a.reduce_scatter(out, src, stream)
        bad.append("closed_op_accepted")
    except RuntimeError:
        pass
    out.zero_()
    rs_b.reduce_scatter(out, src, stream)
    stream.synchronize()
    if not torch.equal(out, _rs_want(rank, world, n, torch.bfloat16, 205)):
        bad.append("sibling_after_close")
    dist.barrier()

    rs_b.close()
    inbox.close()
    if len(comm._resources) != 0:
        bad.append(("leaked_resources", len(comm._resources)))
    return {"ok": not bad, "bad": bad}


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
        inbox = CcoSdmaInbox(comm, CAPACITY, agree=agree, stream=stream)
        rs = CcoSdmaReduceScatter(comm, inbox=inbox)
        ag = CcoSdmaAllGather(comm, inbox=inbox, record_streams=False)
        for name, case in [
            ("validation", case_validation),
            ("eager", case_eager),
            ("graph", case_graph),
            ("interleaved", case_interleaved),
        ]:
            print_case(name, case(rs, ag, stream))
            # Every rank drains before any rank frees what the case's graphs captured.
            stream.synchronize()
            dist.barrier()
        rs.close()
        ag.close()
        inbox.close()
        dist.barrier()
        print_case("lifecycle_cached", case_lifecycle_cached(comm, stream, agree))
        closed_ok = comm.is_valid
    dist.barrier()
    comm.destroy()
    dist.destroy_process_group()
    if not closed_ok:
        raise SystemExit("closing an op destroyed the communicator")


if __name__ == "__main__":
    main()
