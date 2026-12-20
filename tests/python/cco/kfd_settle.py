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
"""Run a multi-rank launch and return once KFD has released its processes.

A rank's SDMA queues are freed when KFD tears its process down, which can lag the
process exit, so a launch started right after the previous one can find the
engines full (anvil.cpp). Waiting for the launch's own KFD processes to go away
replaces a fixed sleep before every launch.
"""

import os
import subprocess
import sys
import time

_KFD_PROC = "/sys/class/kfd/kfd/proc"
#: SDMA queues of the previous launch are not always reclaimed at once (anvil.cpp): the one failure worth a retry
QUEUE_EXHAUSTED = "anvil.cpp"
SETTLE_SECONDS = 20


def kfd_pids():
    try:
        return set(os.listdir(_KFD_PROC))
    except OSError:
        return set()


def run(cmd, settle_timeout=20, **kwargs):
    """subprocess.run, then wait up to settle_timeout s for its KFD processes to go."""
    before = kfd_pids()
    result = subprocess.run(cmd, **kwargs)
    deadline = time.monotonic() + settle_timeout
    while kfd_pids() - before and time.monotonic() < deadline:
        time.sleep(0.1)
    return result


def torchrun(script, *args, world, env=None, timeout=1200, cwd=None):
    """``script`` on ``world`` local ranks (``torch.distributed.run``, loopback sockets, SDMA on unless ``env``
    says otherwise), retried once after an anvil.cpp failure; returns stdout + stderr. A failed launch raises
    AssertionError with the output's tail."""
    env = {**os.environ, **(env or {})}
    env.setdefault("MORI_SOCKET_IFNAME", "lo")
    env.setdefault("MORI_ENABLE_SDMA", "1")
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc_per_node={world}",
        str(script),
        *args,
    ]
    for last in (False, True):
        result = run(
            cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout
        )
        output = result.stdout + result.stderr
        if result.returncode == 0:
            return output
        if last or QUEUE_EXHAUSTED not in output:
            raise AssertionError(output[-4000:])
        time.sleep(SETTLE_SECONDS * 3)


def need_gpus(world):
    """A pytest mark: skip without ``world`` GPUs."""
    import pytest
    import torch

    return pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.device_count() < world,
        reason=f"needs {world} GPUs",
    )
