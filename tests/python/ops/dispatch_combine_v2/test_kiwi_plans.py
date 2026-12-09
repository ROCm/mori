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
"""The kiwi plans: registered, gated by MakeEpKiwiCfg, and compilable.

describe() resolves the Cfg without a GPU, so the gate is checked for every arch;
constructing a plan compiles it for the local device, which needs one.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

try:
    from mori.ops.dispatch_combine_v2 import ep_plans as cb
except OSError as e:
    pytest.skip(f"libmori_ops_v2.so not available: {e}", allow_module_level=True)

_BASE = dict(
    worldSize=16,
    hiddenDim=7168,
    scaleDim=0,
    scaleTypeSize=0,
    maxTokenTypeSize=2,
    maxNumInpTokenPerRank=128,
    numExpertPerRank=16,
    numExpertPerToken=8,
    maxTotalRecvTokens=0,
    gpuPerNode=8,
    numQpPerPe=1,
    quantType="none",
    dtype="bf16",
    blockNum=64,
    warpPerBlock=16,
)


def _request(name, **over):
    req = dict(_BASE, **over)
    if name == "combine":
        req.update(dtype="bf16", scaleDim=0, scaleTypeSize=0)
    return req


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
@pytest.mark.parametrize("name", cb.KIWI_PASSES)
def test_describe_resolves_on_supported_archs(arch, name):
    info = cb.kiwi_plan(name).describe(arch=arch, **_request(name))
    assert info["warpPerBlock"] == 16
    assert info["rdmaBlockNum"] == 0


@pytest.mark.parametrize("name", cb.KIWI_PASSES)
def test_gfx1250_is_refused(name):
    with pytest.raises(Exception, match="kiwi"):
        cb.kiwi_plan(name).describe(arch="gfx1250", **_request(name))


def test_fields_kiwi_ignores_do_not_change_the_cfg():
    plan = cb.kiwi_plan("dispatch")
    pinned = plan.describe(arch="gfx950", **_request("dispatch"))
    moved = plan.describe(
        arch="gfx950",
        **_request("dispatch", numQpPerPe=4, rdmaBlockNum=8, noRdmaAtomics=True),
    )
    assert pinned == moved


@pytest.mark.parametrize(
    "over",
    [
        dict(warpPerBlock=8),
        dict(numExpertPerToken=17),
        dict(dtype="fp4"),
        dict(worldSize=8),
        dict(maxTotalRecvTokens=100),
        dict(quantType="fp8blockwisequant"),
    ],
    ids=["warp8", "topk17", "fp4", "single_node", "recv_cap", "quant"],
)
def test_gate_refuses_what_the_kernels_do_not_handle(over):
    with pytest.raises(Exception, match="kiwi"):
        cb.kiwi_plan("dispatch").describe(arch="gfx950", **_request("dispatch", **over))


def test_combine_is_bf16_only():
    req = dict(_BASE, dtype="fp8_ocp")
    with pytest.raises(Exception, match="bf16"):
        cb.kiwi_plan("combine")(**req)


_LOCAL_ARCH = (
    getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").split(":")[0]
    if torch.cuda.is_available()
    else ""
)


@pytest.mark.skipif(
    _LOCAL_ARCH not in ("gfx942", "gfx950"), reason="needs a gfx942/gfx950 device"
)
@pytest.mark.parametrize(
    "over",
    [
        {},
        dict(dtype="fp8_ocp", scaleDim=56, scaleTypeSize=4),
        dict(worldSize=32, numExpertPerToken=16, numExpertPerRank=8),
    ],
    ids=["bf16", "fp8_scales", "topk16_ep32"],
)
@pytest.mark.parametrize("name", cb.KIWI_PASSES)
def test_plans_compile_for_the_local_device(name, over):
    plan = cb.kiwi_plan(name)(**_request(name, **over))
    plan.close()
