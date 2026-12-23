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
# The MegaMoE layer (EP dispatch, GEMM1 + SiLU, GEMM2, combine) in one persistent kernel over cco
# SDMA, gfx950. See README.md. `weights` is plain torch and stays eagerly importable; the op needs
# FlyDSL and resolves on first access, as in mori.ops.gemm_ar.
import importlib

from .eplb_straggler import (
    GpuStragglerRecorder,
    SchedulerStragglerInput,
    SlowRank,
    StageTiming,
    StragglerMetrics,
)
from .route_state import (
    LPLB_ALGO_DECODE,
    LPLB_ALGO_OFF,
    LPLB_ALGO_PREFILL,
    ROUTE_LUT_SLOTS,
    ROUTE_STATE_HDR,
    LplbPolicy,
    compile_fast_eplb_kernel,
    compile_fast_eplb_route_kernel,
    compile_route_state_update,
    fast_eplb_decode_update_device,
    fast_eplb_lds_ints,
    fast_eplb_prefill_update_device,
    fast_eplb_resolve_id,
    fast_eplb_route,
    fast_eplb_step,
    fast_eplb_update_device,
    get_lplb_policy,
    hash_route_slot,
    make_route_state,
    route_state_ema,
    route_state_lut,
    set_lplb_policy,
    update_route_state_placement,
)
from .telemetry import (
    AsyncTelemetryReporter,
    CallTelemetry,
    DetectorConfig,
    JsonlSink,
    RankDiagnosis,
    StragglerDetector,
    StragglerKind,
    StragglerReport,
)
from .weights import MegaMoeWeights, preshuffle_weights

_LAZY = {
    "MegaMoeOp": "op",
}

__all__ = [
    "AsyncTelemetryReporter",
    "CallTelemetry",
    "DetectorConfig",
    "GpuStragglerRecorder",
    "LPLB_ALGO_DECODE",
    "LPLB_ALGO_OFF",
    "LPLB_ALGO_PREFILL",
    "LplbPolicy",
    "ROUTE_LUT_SLOTS",
    "ROUTE_STATE_HDR",
    "SchedulerStragglerInput",
    "SlowRank",
    "StageTiming",
    "StragglerMetrics",
    "JsonlSink",
    "MegaMoeOp",
    "MegaMoeWeights",
    "RankDiagnosis",
    "StragglerDetector",
    "StragglerKind",
    "StragglerReport",
    "compile_fast_eplb_kernel",
    "compile_fast_eplb_route_kernel",
    "compile_route_state_update",
    "fast_eplb_decode_update_device",
    "fast_eplb_lds_ints",
    "fast_eplb_prefill_update_device",
    "fast_eplb_resolve_id",
    "fast_eplb_route",
    "fast_eplb_step",
    "fast_eplb_update_device",
    "get_lplb_policy",
    "hash_route_slot",
    "make_route_state",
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
