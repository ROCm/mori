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
from .fast_route import (
    ROUTE_LUT_SLOTS,
    FastReplicaRouter,
    build_route_lut,
    hash_route_slot,
    predict_next_layer_rank_weights_gpu,
    update_rank_weights_from_telemetry_gpu,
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
    "FastReplicaRouter",
    "GpuStragglerRecorder",
    "ROUTE_LUT_SLOTS",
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
    "build_route_lut",
    "hash_route_slot",
    "predict_next_layer_rank_weights_gpu",
    "preshuffle_weights",
    "update_rank_weights_from_telemetry_gpu",
]


def __getattr__(name: str):
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(f".{module}", __name__), name)


def __dir__():
    return sorted(set(globals()) | set(_LAZY))
