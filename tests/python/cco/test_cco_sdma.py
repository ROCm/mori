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
"""CCO SDMA collectives on 2, 4 and 8 ranks, one torchrun spawn per world size."""

import json
import os
import re
import sys
import time
from pathlib import Path

import pytest
import torch

from . import kfd_settle

WORKER = Path(__file__).with_name("cco_sdma_worker.py")
KERNEL_SOURCE = (
    Path(__file__).resolve().parents[3] / "src/ops/kernels/cco_sdma_collectives.hip"
)
KERNELS = {
    "cco_sdma_ag_post_and_wait_kernel",
    "cco_sdma_ag_copy_and_release_kernel",
    "cco_sdma_init_kernel",
    "cco_sdma_onehop_init_kernel",
    "cco_sdma_onehop_post_kernel",
    "cco_sdma_onehop_self_copy_kernel",
    "cco_sdma_onehop_wait_kernel",
    "cco_sdma_onehop_release_credit_kernel",
    "cco_sdma_rs_post_and_wait_kernel",
    "cco_sdma_rs_reduce_and_release_bf16",
    "cco_sdma_rs_reduce_and_release_fp16",
    "cco_sdma_rs_reduce_and_release_fp32",
}
# One retry if KFD has not reclaimed the previous ranks' SDMA queues yet.
_QUEUE_EXHAUSTED = "anvil.cpp"
_QUEUE_RETRY_SECONDS = 45


def test_layout_and_exports():
    from mori.ops import cco_sdma

    assert set(cco_sdma.__all__) == {
        "API_VERSION",
        "MAX_WORLD",
        "MAX_SHARD_BYTES",
        "ONEHOP_CTRL_BYTES",
        "RS_DTYPES",
        "CcoSdmaAllGather",
        "CcoSdmaInbox",
        "CcoSdmaReduceScatter",
        "CcoSdmaOneHopAllGather",
        "CcoSdmaCollectives",
        "create_collectives",
        "per_rank_vmm",
    }
    assert (cco_sdma.API_VERSION, cco_sdma.MAX_WORLD) == (1, 8)
    assert cco_sdma.layout.STATE_BYTES == 256
    assert cco_sdma.MAX_SHARD_BYTES == cco_sdma.layout.MAX_SHARD_BYTES == 0x3FFFFFE0
    assert cco_sdma.layout.window_bytes(8, 512 << 20) == (8 << 30) + 256
    assert cco_sdma.layout.per_rank_vmm(16, 2) == 4 << 30
    assert cco_sdma.CcoSdmaInbox.per_rank_vmm(512 << 20, 8) == 12 << 30
    assert set(re.findall(r"\bcco_sdma_\w+", KERNEL_SOURCE.read_text())) == KERNELS


def _spawn(world, last=False):
    env = os.environ.copy()
    env.setdefault("MORI_SOCKET_IFNAME", "lo")
    env.setdefault("MORI_ENABLE_SDMA", "1")
    result = kfd_settle.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={world}",
            str(WORKER),
        ],
        check=False,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    out = result.stdout + result.stderr
    if result.returncode != 0 and _QUEUE_EXHAUSTED in out and not last:
        time.sleep(_QUEUE_RETRY_SECONDS)
        return _spawn(world, last=True)
    assert result.returncode == 0, out[-8000:]
    prefix = "RESULT_JSON "
    records = (
        json.loads(line.removeprefix(prefix))
        for line in out.splitlines()
        if line.startswith(prefix)
    )
    return {r["case"]: r["ranks"] for r in records}


@pytest.fixture(scope="module", params=[2, 4, 8])
def cases(request):
    world = request.param
    if torch.version.hip is None or torch.cuda.device_count() < world:
        pytest.skip(f"requires {world} ROCm GPUs")
    return world, _spawn(world)


@pytest.mark.parametrize(
    "case",
    [
        "setup_fault",
        "create",
        "validation",
        "eager",
        "graph",
        "interleaved",
        "onehop",
        "three_ops_interleaved",
    ],
)
def test_worker_case_passes_on_every_rank(cases, case):
    world, records = cases
    ranks = records[case]
    assert len(ranks) == world and all(rank["ok"] for rank in ranks), ranks
