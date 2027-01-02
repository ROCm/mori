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
"""Ranks for ``test_group_ops.py``: four kinds of op on one :class:`mori.group.Group`.
Rank 0 prints one ``RESULT_JSON`` line per case."""

import functools
import json
import os
import threading
import time
from unittest import mock

import torch
import torch.distributed as dist
from mori.cco import Communicator
from mori.group import Group
from mori.ops.dispatch_combine_v2 import EpDispatchCombineConfig, EpDispatchCombineOp
from mori.ops.gemm_ag import GemmAgOp
from mori.ops.gemm_ar import GemmAllReduceOp
from mori.ops.sdma_allgather import SdmaAllGatherOp

HIDDEN, TOKENS, EXPERTS_PER_RANK, TOPK = 1024, 64, 8, 2


# The EP v2 kernel families: four of one node, three across nodes.
EP_KINDS = {
    "hip": {"kernel_backend": "hip"},
    "flydsl": {"kernel_backend": "flydsl"},
    "async_ll": {"kernel_backend": "hip", "async_ll": True},
    # without early notification, gfx942's default
    "async_ll_late": {"kernel_backend": "hip", "async_ll": True},
    "v2_sdma": {"kernel_backend": "hip", "v2_sdma": True},
    "nodes_v2": {"kernel_backend": "hip", "internode_kernel": "v2"},
    "nodes_v2_ll": {"kernel_backend": "hip", "internode_kernel": "v2_ll"},
    "nodes_async_ll": {"kernel_backend": "hip", "async_ll": True},
}
ONE_NODE = [kind for kind in EP_KINDS if not kind.startswith("nodes_")]


def make_ep(comm, kind="hip"):
    return EpDispatchCombineOp(
        EpDispatchCombineConfig(
            rank=comm.rank,
            world_size=comm.nranks,
            hidden_dim=HIDDEN,
            max_num_inp_token_per_rank=TOKENS,
            num_experts_per_rank=EXPERTS_PER_RANK,
            num_experts_per_token=TOPK,
            data_type=torch.bfloat16,
            gpu_per_node=comm.lsa_size,
            combine_mode="gather",
            **EP_KINDS[kind],
        ),
        comm,
    )


# all_gather asks for one SDMA queue per peer and gemm_ag for four.
FACTORIES = {
    "all_gather": lambda c: SdmaAllGatherOp(c, 1 << 20),
    "gemm_ag": lambda c: GemmAgOp(c, n=1024, k=512, m_max=1024, in_dtype="bf16"),
    "gemm_ar": lambda c: GemmAllReduceOp(c, n=4096, k=1024, m_max=1024, quant="bf16"),
    "ep": make_ep,
}


def ep_inputs(op, seed):
    """Tokens, expert ids and weights of one step."""
    rank, world = op.cfg.rank, op.cfg.world_size
    g = torch.Generator(device="cuda").manual_seed(seed * 100 + rank)
    x = torch.randn(TOKENS, HIDDEN, generator=g, device="cuda").to(torch.bfloat16)
    idx = torch.randint(
        0, world * EXPERTS_PER_RANK, (TOKENS, TOPK), generator=g, device="cuda"
    )
    return x, idx.to(torch.int32), torch.full((TOKENS, TOPK), 1.0 / TOPK, device="cuda")


def ep_run(op, inputs, before_combine=None):
    """Queue one step with an identity expert. Returns a function giving this rank's error: a
    token comes back once from each rank it went to, except those in ``gone``."""
    x, idx, w = inputs
    recv, _, _, _, _, routing = op.dispatch(x, w, None, idx, return_routing=True)
    if before_combine is not None:
        before_combine()
    out, _ = op.combine(recv, routing=routing)
    out = out.clone()

    def error(gone=()):
        went = torch.zeros(TOKENS, op.cfg.world_size, device="cuda")
        went.scatter_(1, idx.long() // EXPERTS_PER_RANK, 1.0)
        went[:, list(gone)] = 0
        copies = went.sum(dim=1, keepdim=True)
        return (out.float() - copies * x.float()).abs().max().item()

    return error


def ep_step(op, seed, before_combine=None):
    return ep_run(op, ep_inputs(op, seed), before_combine)


def check_ep(op, seed):
    err = ep_step(op, seed)()
    if err != 0:
        raise RuntimeError(f"EP is off by {err}")


def check(handles, seed):
    for h in handles:
        check_ep(h.op, seed) if h.name == "ep" else h.op.self_test()


def case_order(order):
    made = []
    init = Communicator.init.__func__

    def counted(cls, *a, **k):
        made.append(1)
        return init(cls, *a, **k)

    with mock.patch.object(Communicator, "init", classmethod(counted)):
        with Group.from_torch() as g:
            handles = []
            for i, name in enumerate(order):
                handles.append(g.build(name, FACTORIES[name]))
                check(handles, i)  # the earlier ops still work beside the new one
            mine = ["x"] * g.rank  # another length on every rank
            assert g.comm.exchange(mine) == [["x"] * r for r in range(g.world_size)]
            check(reversed(handles), len(order))
    return {"comms": len(made)}


def case_mismatch():
    names = ["ep", "all_gather"]
    if dist.get_rank() == dist.get_world_size() - 1:
        names.reverse()
    with Group.from_torch() as g:
        try:
            for n in names:
                g.build(n, FACTORIES[n])
        except RuntimeError as e:
            return {"error": str(e)}
    return {"error": None}


def case_refused():
    """A HIP call that fails raises on every rank, and the process goes on."""
    try:
        with Group.from_torch(
            per_rank_vmm=1 << 56
        ) as g:  # beyond the GPU's address space
            g.comm
        error = None
    except RuntimeError as e:
        error = str(e)
    with Group.from_torch() as g:
        check([g.build("ep", make_ep)], 3)
    return {"error": error}


def case_shared():
    """A twin process group over the same ranks gives the same group; a subset does not."""
    twin = dist.new_group(list(range(dist.get_world_size())))
    sub = [
        dist.new_group([0, 1]),
        dist.new_group(list(range(2, dist.get_world_size()))),
    ]
    mine = sub[0] if dist.get_rank() < 2 else sub[1]
    with Group.from_torch() as g, Group.from_torch(mine) as s:
        same = Group.from_torch(twin) is g
        check([g.build("ep", make_ep)], 1)
        check([s.build("all_gather", FACTORIES["all_gather"])], 2)
        return {"same": same, "sub": s.world_size}


LATE, LIMIT = 3, 1.0  # the rank that is late, and the wait limit in seconds


class FaultyGroup:
    """A group with one EP op that has run already, so no first compile adds to the times."""

    def __init__(self, kind):
        self.group = Group.from_torch()
        self.handle = self.group.build("ep", lambda c: make_ep(c, kind))
        self.late = dist.get_rank() == LATE
        self.runs_right()

    @property
    def ep(self):
        return self.handle.op  # another one after a reset() that had to build it again

    def runs_right(self):
        """Right results from here on, and no fault."""
        for seed in range(3):
            check_ep(self.ep, 50 + seed)
        return self.fault() is None

    def fault(self):
        torch.cuda.synchronize()
        f = self.group.fault
        return f and [f.kind, f.peer, f.where]

    def recovers(self):
        self.group.set_wait_timeout(None)
        self.group.reset()
        return self.runs_right()


def case_late_dispatch(t):
    """One rank enters a step after the others gave up on it, with 40 more calls queued: none
    may write past a peer's buffers. Twice, so also after a reset."""
    out = []
    for _ in range(2):
        t.group.set_wait_timeout(LIMIT)
        dist.barrier()
        if t.late:
            time.sleep(3 * LIMIT)
        start = time.monotonic()
        for seed in range(20):
            ep_step(t.ep, seed)
        fault = t.fault()
        took = time.monotonic() - start
        received = int(t.ep.total_recv.item())
        out.append(
            {
                "fault": fault,
                "took": took,
                "received": received,
                "recovers": t.recovers(),
            }
        )
    return out


def case_late_combine(t):
    """One rank reaches combine after the others gave up on it and went on to later steps. They
    had sent it all of this step before, so its result is right; the next step it gives up.
    """

    def sleep():
        torch.cuda.synchronize()
        time.sleep(3 * LIMIT)

    t.group.set_wait_timeout(LIMIT)
    dist.barrier()
    first = ep_step(t.ep, 7, before_combine=sleep if t.late else None)
    faults = [t.fault()] if t.late else []
    for seed in range(5):
        ep_step(t.ep, 8 + seed)
    faults.append(t.fault())
    return {"err": first(), "faults": faults, "recovers": t.recovers()}


def case_abort(t):
    """No limit is set; another thread ends the wait."""
    dist.barrier()
    took = 0.0
    if not t.late:
        timer = threading.Timer(1.0, t.group.abort)
        timer.start()
        start = time.monotonic()
        ep_step(t.ep, 7)
        torch.cuda.synchronize()
        took = time.monotonic() - start
        timer.join()
    return {"fault": t.fault(), "took": took, "recovers": t.recovers()}


def case_old_routing(t):
    """A routing handle that outlives its round names rows on a rank that is skipped later. They
    are stale by then, so the handle is refused; a new dispatch works."""

    def among(pg):
        def exchange(obj):
            out = [None] * dist.get_world_size(pg)
            dist.all_gather_object(out, obj, group=pg)
            return out

        return exchange

    everyone = range(dist.get_world_size())
    rest = dist.new_group([r for r in everyone if r != LATE])
    x, idx, w = ep_inputs(t.ep, 7)
    recv, *_, handle = t.ep.dispatch(
        x, w, None, idx, return_routing=True, snapshot=True
    )
    t.ep.combine(recv, routing=handle)
    refused, error = 0, 0.0
    if not t.late:
        t.group.skip([LATE], among(rest))
        for use in (
            lambda: t.ep.combine(recv, routing=handle),
            lambda: t.ep.dispatch(x, w, None, idx, routing=handle),
        ):
            try:
                use()
            except ValueError as e:
                refused += "skip_ranks" in str(e)
        error = ep_step(t.ep, 9)((LATE,))
        torch.cuda.synchronize()
    dist.barrier()
    t.group.rebuild(dist.get_rank(), len(everyone), among(None))
    return {"refused": refused, "error": error, "recovers": t.runs_right()}


def run_faulty(case, kind):
    if kind == "async_ll_late":
        os.environ["MORI_ASYNCLL_EARLY_NOTIFY"] = "0"
    try:
        t = FaultyGroup(kind)
        with t.group:
            return case(t)
    finally:
        os.environ.pop("MORI_ASYNCLL_EARLY_NOTIFY", None)


def main():
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("gloo")
    names = list(FACTORIES)
    cases = {
        "order": lambda: case_order(names),
        "reversed": lambda: case_order(names[::-1]),
        "mismatch": case_mismatch,
        "refused": case_refused,
        "shared": case_shared,
    }
    for kind in ONE_NODE:
        for case in (case_late_dispatch, case_late_combine, case_abort):
            name = f"{case.__name__.removeprefix('case_')}-{kind}"
            cases[name] = functools.partial(run_faulty, case, kind)
    for kind in ("hip", "flydsl"):  # those that can skip ranks
        cases[f"old_routing-{kind}"] = functools.partial(
            run_faulty, case_old_routing, kind
        )
    for name, run in cases.items():
        ranks = [None] * dist.get_world_size()
        dist.all_gather_object(ranks, run())
        if dist.get_rank() == 0:
            print(
                "RESULT_JSON " + json.dumps({"case": name, "ranks": ranks}), flush=True
            )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
