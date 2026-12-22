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
fresh inputs, back-to-back calls with a late rank, the routed-only fallback with ``shared_dense``, a routed op with
``shared_dense`` (its routed sum plus it), and the arguments the constructor and a call refuse. The big path of every
layout (m_max 4096): eager calls up to m_max, per-rank token counts with empty ranks, graph replays, a late rank and
the split-K row counts with ``shared_dense``.

MiniMax M3's MXFP4 checkpoint (``--fp4``, inputs with a power of two per 1x32 group) against ATOM's dense FP4 chain:
bit for bit at the token counts where AITER's two dense FP4 GEMMs accumulate K in ascending order (checked first
against the K-ascending kernel, else skipped); elsewhere bit for bit with that chain on the K-ascending kernel and,
against ATOM's, a small share of BF16 values off, each by a small share of its row's largest value.
"""

from __future__ import annotations

import pathlib

import pytest

from . import kfd_settle

torch = pytest.importorskip("torch")
pytest.importorskip("flydsl")
pytest.importorskip("triton")

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
WORKER = pathlib.Path(__file__).with_name("mm_shared_check.py")
_gpus = kfd_settle.need_gpus


def _check(
    world,
    net="m3",
    cases="eager,uneven,late,graph,skew,fallback,rule,routed,reject",
    m_max=512,
    fp4=False,
):
    pytest.importorskip("aiter")
    out = kfd_settle.torchrun(
        WORKER,
        "--part",
        "check",
        "--net",
        net,
        "--cases",
        cases,
        "--m-max",
        str(m_max),
        *(["--fp4"] if fp4 else []),
        world=world,
        timeout=1800,
        cwd=REPO_ROOT,
    )
    lines = [ln for ln in out.splitlines() if ln.startswith("CHECK")]
    done = [ln for ln in lines if ln.startswith("CHECK_DONE")]
    assert done, out[-4000:]
    bad = [ln for ln in lines if " DIFF " in ln or " BAD " in ln]
    assert not bad and done[-1] == "CHECK_DONE bad_cases=0", "\n".join(bad or lines)
    if "eager" in cases.split(","):
        assert len([ln for ln in lines if ln.startswith("CHECK eager")]) >= 14, lines
    skipped = [ln for ln in lines if "SKIP_EXACT" in ln]
    if skipped:
        pytest.skip("exact cases not checked: " + "; ".join(skipped))
    return lines


@_gpus(8)
def test_shared_mode_ep8_matches_the_dense_shared_expert():
    """EP8 (16 experts a rank): every case bit-identical to routed-only + ATOM's dense shared expert."""
    _check(8)


@_gpus(4)
def test_shared_mode_ep4_matches_the_dense_shared_expert():
    """EP4 (32 experts a rank)."""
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


@_gpus(8)
@pytest.mark.parametrize("net", ["m3", "flash", "v4_pro"])
def test_shared_big_path_ep8_matches_the_dense_shared_expert(net):
    """Big path (m_max 4096): routed + shared in the fused prefill launch, bit-identical at EP8."""
    lines = _check(8, net, cases="big", m_max=4096)
    assert len([ln for ln in lines if ln.startswith("CHECK big_eager")]) >= 6, lines


@_gpus(4)
@pytest.mark.parametrize("net", ["m3", "flash", "v4_pro"])
def test_shared_big_path_ep4_matches_the_dense_shared_expert(net):
    """MiniMax M3, DeepSeek V4.1 Flash and V4 Pro big path at EP4."""
    lines = _check(4, net, cases="big", m_max=4096)
    assert len([ln for ln in lines if ln.startswith("CHECK big_eager")]) >= 6, lines


@_gpus(8)
def test_mxfp4_shared_mode_ep8_matches_the_dense_shared_expert():
    """MiniMax M3's MXFP4 shared expert on the small path at EP8: every decode T bit for bit."""
    _check(8, fp4=True)


@_gpus(4)
def test_mxfp4_shared_mode_ep4_matches_the_dense_shared_expert():
    """The MXFP4 shared expert on the small path at EP4."""
    _check(4, fp4=True)


@_gpus(8)
def test_mxfp4_shared_big_path_ep8_matches_the_dense_shared_expert():
    """The big path at EP8 (m_max 4096): bit for bit at T <= 640 and 1000 - 1024, else within the tolerance."""
    lines = _check(8, cases="big", m_max=4096, fp4=True)
    assert len([ln for ln in lines if ln.startswith("CHECK big_eager")]) >= 6, lines


@_gpus(4)
def test_mxfp4_shared_big_path_ep4_matches_the_dense_shared_expert():
    """The MXFP4 shared expert on the big path at EP4."""
    lines = _check(4, cases="big", m_max=4096, fp4=True)
    assert len([ln for ln in lines if ln.startswith("CHECK big_eager")]) >= 6, lines
