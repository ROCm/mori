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
"""GemmAllReduceDecodeOp: the per-M plan and the constraints without a GPU, the
kernels' build, then the op on real ranks: its all-reduce and quant with the GEMM stubbed
out (gemm_ar_decode_ar_worker.py), and the whole op with aiter's GEMM
(gemm_ar_decode_worker.py)."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
from mori.ops.gemm_ar_decode import (  # noqa: E402
    GEMM_TABLES,
    plan,
    shape_constraint,
    supports,
)
from mori.ops.gemm_ar_decode import op as decode_op  # noqa: E402

WO_B = dict(n=5120, k=2048)  # DeepSeek-V4.1-Flash wo_b per rank at TP4


@pytest.mark.parametrize(
    "m,ar,blocks,u,uncached",
    [
        (1, "oneshot", 0, 0, False),
        (6, "oneshot", 0, 0, False),
        (7, "twoshot", 0, 0, False),
        (102, "twoshot", 0, 0, False),
        (103, "two_stage", 64, 2, False),
        (383, "two_stage", 64, 2, False),
        (384, "two_stage", 48, 1, True),
        (768, "two_stage", 48, 1, True),
        (769, "two_stage", 80, 1, True),
    ],
)
def test_plan_boundaries(m, ar, blocks, u, uncached):
    p = plan(m, **WO_B)
    assert (p.ar, p.blocks, p.packs_per_thread, p.uncached) == (ar, blocks, u, uncached)


def test_oneshot_needs_a_small_message():
    # 6 rows of N=8192 are 96 KiB, above the one-shot's 64 KiB inbox.
    assert plan(6, n=8192, k=2048).ar == "twoshot"


def test_gemm_table_rows_and_fallback():
    table = GEMM_TABLES[(5120, 2048)]
    assert [plan(m, **WO_B).gemm for m in (1, 6, 7, 48, 49, 96, 97, 768, 1000)] == [
        table[0][1],
        table[0][1],
        table[1][1],
        table[1][1],
        "aiter",
        "aiter",
        table[3][1],
        table[5][1],
        table[5][1],
    ]
    assert plan(48, n=4096, k=2048).gemm == "aiter"  # no table for this shape
    assert plan(48, gemm_table=(), **WO_B).gemm == "aiter"
    assert plan(48, gemm_table=[(8, "x"), (64, "y")], **WO_B).gemm == "y"


@pytest.mark.parametrize(
    "world,kw,match",
    [
        (8, WO_B, "world_size"),
        (2, WO_B, "world_size"),
        (4, dict(n=5120 + 64, k=2048), "N="),
        (4, dict(n=5120, k=2048 + 16), "K="),
    ],
)
def test_shape_constraint_rejects(world, kw, match):
    reason = shape_constraint(kw["n"], kw["k"], world, m_max=768)
    assert reason is not None and match in reason
    assert supports(kw["n"], kw["k"], world, m_max=768) is False


def test_supports_accepts_wo_b():
    assert shape_constraint(WO_B["n"], WO_B["k"], 4, m_max=768) is None
    assert supports(WO_B["n"], WO_B["k"], 4, m_max=768) is True


@pytest.mark.skipif(shutil.which("hipcc") is None, reason="needs hipcc")
def test_kernels_build(tmp_path):
    """ar_quant.hip compiles for 4 ranks and exports the ABI op.py binds."""
    out = tmp_path / "libarq.so"
    flags = ["-O3", f"--offload-arch={decode_op.ARCH}", "-DNG=4", "-shared", "-fPIC"]
    subprocess.run(["hipcc", *flags, str(decode_op._SRC), "-o", str(out)], check=True)
    import ctypes

    lib = ctypes.CDLL(str(out))
    for name in (
        "arq_world",
        "arq_sig_bytes",
        "arq_launch_lamport",
        "arq_launch_two_stage",
        "arq_twoshot_occupancy",
        "arq_quant",
        "arq_ipc_handle",
        "arq_ipc_open",
    ):
        assert hasattr(lib, name), name
    assert lib.arq_world() == 4


# ── the op on real ranks ─────────────────────────────────────────────────────

_HERE = Path(__file__).resolve().parent


def _run_ranks(worker, timeout):
    """``worker`` on 4 ranks through torchrun; it prints RESULT_JSON and exits 0 on
    success."""
    import torch

    if torch.cuda.device_count() < 4:
        pytest.skip("needs 4 GPUs")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx950":
        pytest.skip("needs gfx950")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node=4",
            str(_HERE / worker),
        ],
        cwd=_HERE,
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output[-4000:]
    assert "RESULT_JSON " in output, output[-4000:]


@pytest.mark.gpu_group
def test_decode_all_reduce_on_real_ranks():
    """The all-reduce and the quant with the GEMM stubbed out, so no aiter: every plan
    against a per-element bound from its wire, aiter's MX quant formula on y, rank
    agreement, new data each call (repeated, graph replay, after a counter wrap), garbage
    padding rows, and the two-shot's inbox edges called back to back."""
    _run_ranks("gemm_ar_decode_ar_worker.py", timeout=600)


@pytest.mark.gpu_group
def test_decode_worker_on_real_ranks():
    """Accuracy against fp32 math, aiter's quant bit for bit, rank agreement, repeated
    calls, graph replay, garbage padding rows and a counter wrap, at every plan."""
    pytest.importorskip("aiter")
    _run_ranks("gemm_ar_decode_worker.py", timeout=1200)
