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
"""A rank is killed while all ranks run EP steps. The others must see the fault within the wait
limit, close the group, and still have a working GPU. Started by test_group_ops.py, without
torchrun, which would end every rank with the first."""

import json
import os
import signal
import threading
import time

import torch
import torch.distributed as dist
from group_worker import ep_step, make_ep
from mori.group import Group

VICTIM, LIMIT = 5, 2.0


def main():
    rank = int(os.environ["RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("gloo")
    group = Group.from_torch()
    ep = group.build("ep", lambda c: make_ep(c, os.environ["EP_KIND"])).op
    for seed in range(3):
        ep_step(ep, seed)()
    group.set_wait_timeout(LIMIT)
    dist.barrier()
    if rank == VICTIM:
        threading.Timer(1.0, os.kill, (os.getpid(), signal.SIGKILL)).start()
    start = time.monotonic()
    while group.fault is None and time.monotonic() - start < 60:
        for seed in range(10):
            ep_step(ep, seed)
        torch.cuda.synchronize()
    seen = time.monotonic() - start
    f = group.fault
    start = time.monotonic()
    group.close()
    closed = time.monotonic() - start
    x = torch.arange(1 << 20, device="cuda")
    row = {
        "rank": rank,
        "fault": f and [f.kind, f.peer, f.where],
        "seen": seen,
        "closed": closed,
        "gpu_ok": int(x.sum().item()) == (1 << 20) * ((1 << 20) - 1) // 2,
    }
    print("RESULT_JSON " + json.dumps(row), flush=True)
    os._exit(0)  # the process group has lost a member


if __name__ == "__main__":
    main()
