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
"""One seat of an elastic EP job. test_elastic_ops.py and elastic_internode.py start and kill these
processes, and run the store and the coordinator. Every line of output is a JSON object.

LATE="<seat>:<step>": that seat sleeps before that step for longer than the others wait.
SKIP=1: after a loss go on with the same ops (skip_lost). GRAPH=1: a graph of a step is recorded
once a generation, and every step replays it as well. DIE="<seat>:<ranks>": that seat is killed
while an op is built for so many ranks. QUIT="<seat>": that seat is killed in its first step, once
it has sent what it had to send.
"""

import json
import os
import signal
import time
from datetime import timedelta

import torch
import torch.distributed as dist
from group_worker import ep_inputs, ep_run, ep_step, make_ep
from mori.group import ElasticGroup
from mori.ops.sdma_allgather import SdmaAllGatherOp


class Canary:
    """Memory allocated after a generation's windows were freed, as a model's would be. It has to
    keep its contents: stale cache lines of the old windows must not land on it."""

    def __init__(self):
        self.tensors = []

    def check(self):
        for i, t in enumerate(self.tensors):
            if not bool((t == i + 1).all()):
                raise RuntimeError(f"memory of canary {i} was overwritten")

    def add(self):
        value = len(self.tensors) + 1
        block = torch.full((256 << 20,), value, dtype=torch.uint8, device="cuda")
        self.tensors.append(block)


def record(op):
    """One EP step in a CUDA graph. A replay has to leave out the ranks that are gone by then."""
    inputs, graph = ep_inputs(op, 0), torch.cuda.CUDAGraph()
    ep_run(op, inputs)()  # builds whatever a first call builds
    with torch.cuda.graph(graph):
        error = ep_run(op, inputs)

    def replay():
        graph.replay()
        return error

    return replay


LAYERS = 4
WAIT = 5.0  # seconds; the limit of a wait inside the kernels


def say(**row):
    print(json.dumps(row), flush=True)


def main():
    seat, kind = int(os.environ["SEAT"]), os.environ["EP_KIND"]
    torch.cuda.set_device(seat % int(os.environ.get("GPUS_PER_NODE", 8)))
    host, port = os.environ.get("MASTER_ADDR", "127.0.0.1"), os.environ["MASTER_PORT"]
    store = dist.TCPStore(
        host, int(port), is_master=False, timeout=timedelta(seconds=60)
    )
    skip, use_graph = (os.environ.get(k) == "1" for k in ("SKIP", "GRAPH"))
    group = ElasticGroup(store, seat, wait_timeout=WAIT, beat=0.2, skip_lost=skip)
    die = [int(x) for x in os.environ.get("DIE", "-1:0").split(":")]

    def build_ep(comm):
        if die == [seat, comm.nranks]:
            comm.alloc_mem(1 << 20)  # part of a build, so that some resources exist
            os.kill(os.getpid(), signal.SIGKILL)
        return make_ep(comm, kind)

    ep = group.build("ep", build_ep)
    ag = None
    if not skip and not kind.startswith("nodes_"):
        ag = group.build("all_gather", lambda c: SdmaAllGatherOp(c, 1 << 20))
    late = [int(x) for x in os.environ.get("LATE", "-1:0").split(":")]
    step, replay = 0, None

    def hand_over(g):
        nonlocal step, replay
        step = max(g.exchange(step))
        if ag is not None:
            ag.op.self_test()
        if use_graph:
            replay = record(ep.op)

    def join():
        gen, start = group.view and group.view.gen, time.monotonic()
        view = group.join(hand_over)
        took = time.monotonic() - start
        say(joined=view.seats, gen=view.gen, rebuilt=view.gen != gen, took=took)

    canary = Canary()
    join()
    if os.environ.get("QUIT") == str(seat):
        ep_step(ep.op, 0)  # queued; the combine waits for the late seat
        time.sleep(3)
        os.kill(os.getpid(), signal.SIGKILL)
    canary.add()
    last = None
    while last is None or step < last:
        if late == [seat, step]:
            late = None
            time.sleep(2 * WAIT)
        start = time.monotonic()
        gone = group.skipped
        errors = [ep_step(ep.op, step * LAYERS + i) for i in range(LAYERS)]
        if replay is not None:
            errors.append(replay())
        counts = group.settle()
        took = time.monotonic() - start
        error = max(e(gone) for e in errors) if counts else None
        say(step=step, counts=counts, error=error, gen=group.view.gen, took=took)
        if counts:
            step += 1
        if group.changed:
            join()
            canary.check()
            canary.add()
        if group.rank == 0:
            store.set("step", str(step))
        if last is None and step % 10 == 0 and store.check(["last"]):
            last = int(store.get("last"))  # far enough ahead for every seat to read it
    canary.check()
    group.close()
    canary.check()


if __name__ == "__main__":
    main()
