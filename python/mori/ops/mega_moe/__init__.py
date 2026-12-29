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
#
# The MegaMoE layer (EP dispatch, GEMM1 + activation, GEMM2, combine) in one kernel launch over cco,
# gfx950. See README.md. `weights` is plain torch and stays eagerly importable; the op needs
# FlyDSL and resolves on first access, as in mori.ops.gemm_ar.
import importlib

from .weights import (
    MegaMoeSharedWeights,
    MegaMoeWeights,
    preshuffle_shared_weights,
    preshuffle_weights,
)

_LAZY = {
    "AsyncExpertMigrator": "async_eplb",
    "LplbPolicy": "route_state",
    "MegaMoeInternodeOp": "internode.op",
    "MegaMoeOp": "op",
    "fast_eplb_route": "route_state",
    "get_lplb_policy": "route_state",
    "make_route_state": "route_state",
    "make_route_state_from_phy2log": "route_state",
    "route_state_ema": "route_state",
    "route_state_lut": "route_state",
    "set_lplb_policy": "route_state",
    "update_route_state_placement": "route_state",
}

__all__ = [
    "AsyncExpertMigrator",
    "LplbPolicy",
    "MegaMoeInternodeOp",
    "MegaMoeOp",
    "MegaMoeSharedWeights",
    "MegaMoeWeights",
    "fast_eplb_route",
    "get_lplb_policy",
    "make_route_state",
    "make_route_state_from_phy2log",
    "preshuffle_shared_weights",
    "preshuffle_weights",
    "route_state_ema",
    "route_state_lut",
    "set_lplb_policy",
    "update_route_state_placement",
]


def __getattr__(name: str):
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(f".{module}", __name__), name)


def __dir__():
    return sorted(set(globals()) | set(_LAZY))
