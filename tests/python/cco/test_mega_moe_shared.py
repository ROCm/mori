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
"""MegaMoeOp(shared_inter=) on the small path (MiniMax M3, DeepSeek V4.1 Flash, V4 Pro): routed + shared expert in
one launch, bit for bit against the routed-only op plus ATOM's dense shared expert (M3: ``mm_atom_ref``; DeepSeek V4:
ATOM's Expert on block-scaled weights), with ``routed.add_(shared)``.

Every case runs ``mm_shared_check.py --part check`` (one torchrun): eager calls at the decode token counts and every
GEMM1 K split, per-rank token counts with empty ranks and mixed splits, a late rank, back-to-back graph replays with
fresh inputs, back-to-back calls with a late rank, the routed-only fallback with ``shared_dense``, and the arguments
the constructor and a call refuse.
"""

from __future__ import annotations

import os
import pathlib
import sys
import time

import pytest

from . import kfd_settle

torch = pytest.importorskip("torch")
pytest.importorskip("flydsl")
pytest.importorskip("triton")

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
WORKER = pathlib.Path(__file__).with_name("mm_shared_check.py")
_QUEUE_EXHAUSTED = "anvil.cpp"
_SETTLE_SECONDS = 20
#: the layouts' small-path keys (world, experts a rank, hidden, inter, topk) by net and world
_LAYOUTS = {
    ("m3", 8): (8, 16, 6144, 3072, 4),
    ("m3", 4): (4, 32, 6144, 3072, 4),
    ("flash", 8): (8, 48, 5120, 2304, 6),
    ("flash", 4): (4, 96, 5120, 2304, 6),
    ("v4_pro", 8): (8, 48, 7168, 3072, 6),
    ("v4_pro", 4): (4, 96, 7168, 3072, 6),
}


def _gpus(world):
    return pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.device_count() < world,
        reason=f"needs {world} GPUs",
    )


def _spawn(world, *args, last=False):
    env = {**os.environ}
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
            *args,
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=1800,
    )
    output = result.stdout + result.stderr
    if result.returncode != 0:
        if _QUEUE_EXHAUSTED in output and not last:
            return None
        raise AssertionError(output[-4000:])
    return output


def _check(world, net="m3"):
    small = pytest.importorskip("mori.ops.mega_moe.small")
    if _LAYOUTS[(net, world)] not in getattr(small, "LAYOUTS", (small.LAYOUT,)):
        pytest.skip(f"the small path has no {net} EP{world} layout")
    if net != "m3":
        pytest.importorskip("aiter")
    args = (
        "--part",
        "check",
        "--net",
        net,
        "--cases",
        "eager,uneven,late,graph,skew,fallback,rule,reject",
    )
    out = _spawn(world, *args)
    if out is None:
        time.sleep(_SETTLE_SECONDS * 3)
        out = _spawn(world, *args, last=True)
    lines = [ln for ln in out.splitlines() if ln.startswith("CHECK")]
    done = [ln for ln in lines if ln.startswith("CHECK_DONE")]
    assert done, out[-4000:]
    bad = [ln for ln in lines if " DIFF " in ln or " BAD " in ln]
    assert not bad and done[-1] == "CHECK_DONE bad_cases=0", "\n".join(bad or lines)
    eager = [ln for ln in lines if ln.startswith("CHECK eager")]
    assert len(eager) >= 14, lines
    return lines


@_gpus(8)
def test_shared_mode_ep8_matches_the_dense_shared_expert():
    """EP8 (16 experts a rank): every case bit-identical to routed-only + ATOM's dense shared expert."""
    _check(8)


@_gpus(4)
def test_shared_mode_ep4_matches_the_dense_shared_expert():
    """EP4 (32 experts a rank), when the small path supports the layout."""
    _check(4)


@_gpus(8)
@pytest.mark.parametrize("net", ["flash", "v4_pro"])
def test_dsv4_shared_mode_ep8_matches_the_dense_shared_expert(net):
    """DeepSeek V4.1 Flash (32x32 blocks, K splits 1 / 2 / 4) and V4 Pro (128x128 blocks, group-128 quants) at EP8."""
    _check(8, net)


@_gpus(4)
@pytest.mark.parametrize("net", ["flash", "v4_pro"])
def test_dsv4_shared_mode_ep4_matches_the_dense_shared_expert(net):
    """DeepSeek V4.1 Flash and V4 Pro at EP4 (96 experts a rank)."""
    _check(4, net)
