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
import importlib

from .dispatch_combine import (
    EpDispatchCombineKernelType,
    EpDispatchCombineConfig,
    EpDispatchCombineOp,
)
from .local_expert_count import (
    launch_local_expert_count,
)

if importlib.import_module("os").environ.get("MORI_SMALL_LL", "0").lower() in ("1", "true", "on"):
    # Opt-in: InterNodeV1LL handles over more than one node become SmallLLEpOp (small-token
    # kernels up to MORI_SMALL_LL_MAX_TOKENS per rank, InterNodeV1LL above); dispatch then needs
    # max_tokens_across_ranks (see mori/ops/small_ll.py).
    from .small_ll import small_ll_op_factory as _small_ll_op_factory

    EpDispatchCombineOp = _small_ll_op_factory(EpDispatchCombineOp)

# dispatch_combine_v2, gemm_ar, gemm_a2a, a2a_gemm, gemm_ag, ag_gemm and
# sdma_allgather (FlyDSL) require the optional `flydsl` dependency, and
# dispatch_combine_kiwi requires a BUILD_OPS_KIWI build, so they are imported
# lazily: `import mori.ops` stays usable without them, and each submodule
# resolves on first access.
_LAZY_SUBMODULES = {
    "a2a_gemm",
    "ag_gemm",
    "dispatch_combine_kiwi",
    "dispatch_combine_v2",
    "gemm_a2a",
    "gemm_ag",
    "gemm_ar",
    "sdma_allgather",
}


def __getattr__(name: str):
    if name in _LAZY_SUBMODULES:
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return list(globals().keys()) + sorted(_LAZY_SUBMODULES)
