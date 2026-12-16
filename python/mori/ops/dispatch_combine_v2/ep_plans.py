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
"""EP kernels' JIT plans.

The only EP-specific part of the C++/JIT binding: load ``libmori_ops_v2.so`` so
its kernels register into the shared JIT registry, then expose the Plan classes:
the intranode ``EpDispatchPlan`` / ``EpCombinePlan``, the local kernels through
``local_plan()``, plus the seven internode passes in ``EP_INTERNODE_PLANS``. Everything else -- the ABI, the Plan factory,
schema-driven arg structs -- is generic and lives in ``mori.jit.v2.plan_api``.

Importing this module loads the library (raising OSError if it is not built),
which is what lets the binding test skip cleanly when the .so is absent.
``MORI_V2_LIB_DIR`` points at a build tree; the package dir is the fallback.
"""

from __future__ import annotations

import os
import sys
import warnings
import weakref

from mori.jit.v2 import plan_api

# EP naming/library live here; the generic layer stays op-agnostic.
_LIB_NAME = "libmori_ops_v2.so"
DTYPES = plan_api.DTYPES
make_plan = plan_api.make_plan
arena_regions = plan_api.arena_regions
registered_plans = plan_api.registered_plans
precompile = plan_api.precompile
library_path = plan_api.library_path


def _extra_dirs() -> list[str]:
    env = os.environ.get("MORI_V2_LIB_DIR")
    return [env] if env else []


plan_api.load_library(_LIB_NAME, extra_dirs=_extra_dirs())

_EpDispatchJitPlan = make_plan("ep_dispatch")

# Staging for unbound dispatch plans, per device and layout; held by its plans.
_FALLBACK_STAGING = weakref.WeakValueDictionary()

# A warning about a caller's plan points at the first frame outside these.
_BINDING_DIRS = tuple(
    os.path.join(os.path.dirname(f), "") for f in (plan_api.__file__, __file__)
)


class EpDispatchPlan(_EpDispatchJitPlan):
    # gfx125x: staging_base defaults to a buffer shared per layout until bound (#703).
    __doc__ = _EpDispatchJitPlan.__doc__

    def __init__(self, **kwargs):
        _check_lsa_covers_world("ep_dispatch", kwargs)
        self._staging = None
        super().__init__(**kwargs)
        self._fallback_staging = None
        info = self.info
        # Only the gfx125x body stages; EpDispatchSpec::LaunchRaw tests the same.
        if info["sharedBytes"]:
            self.bind(staging_base=_FallbackStaging(self, info))

    def bind(self, **args) -> None:
        # A staging tensor is checked against info["stagingBytes"], bound by
        # address, and held once the bind succeeds. An int address is taken on
        # trust, and any other object with data_ptr() -- the fallback below among
        # them -- is read at each launch, as before.
        staging = None
        for key in ("staging_base", "stagingBase"):
            buf = args.get(key)
            if hasattr(buf, "untyped_storage"):
                args[key] = self._checked_staging(buf)
                staging = buf
        super().bind(**args)
        if staging is not None:
            self._staging = staging

    def _checked_staging(self, buf) -> int:
        import torch

        need = self.info["stagingBytes"]
        if buf.device.type != "cuda" or buf.device.index != torch.cuda.current_device():
            raise ValueError(
                f"ep_dispatch: staging_base is on {buf.device}, the plan launches on "
                f"cuda:{torch.cuda.current_device()}"
            )
        # The tensor's own extent: a short slice of a larger buffer is still short.
        if not buf.is_contiguous():
            raise ValueError("ep_dispatch: staging_base must be contiguous")
        have = buf.numel() * buf.element_size()
        if have < need:
            raise ValueError(
                f"ep_dispatch: staging_base has {have} bytes, the plan needs {need} "
                "(info['stagingBytes'])"
            )
        if buf.data_ptr() % 128:
            raise ValueError("ep_dispatch: staging_base must be 128 B aligned")
        return buf.data_ptr()

    def close(self) -> None:
        super().close()
        self._fallback_staging = None
        self._staging = None


class _FallbackStaging:
    """The staging_base an EpDispatchPlan starts with; resolved at its first launch."""

    __slots__ = ("_plan", "_info")

    def __init__(self, plan, info):
        self._plan = weakref.ref(plan)
        self._info = info

    def data_ptr(self) -> int:
        buf = _fallback_staging(self._info)
        plan = self._plan()
        if plan is not None:
            plan._fallback_staging = buf
            # An int from here on: the launch struct caches it like a caller's.
            plan.bind(staging_base=buf.data_ptr())
        return buf.data_ptr()

    def group_key(self):
        # What a launch group compares, without allocating: the buffer's address
        # once its layout has one, the layout until then.
        key = _staging_key(self._info)
        buf = _FALLBACK_STAGING.get(key)
        return buf.data_ptr() if buf is not None else ("fallback", *key)


def _staging_key(info: dict) -> tuple:
    import torch

    # The cap EpMaxRecv resolves, so maxRecv=0 and its resolved value share.
    max_recv = info["maxRecv"]
    recv = max_recv if max_recv > 0 else info["worldSize"] * info["maxTokPerRank"]
    return (
        torch.cuda.current_device(),
        info["worldSize"],
        recv,
        info["scaleBytes"],
        info["maxTokPerRank"],
        bool(info["aggReserve"]),
        info["callTokMax"],
    )


def _fallback_staging(info: dict):
    import torch

    key = _staging_key(info)
    device = key[0]
    buf = _FALLBACK_STAGING.get(key)
    if buf is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "ep_dispatch: staging_base is not bound, and the buffer it falls back "
                "to cannot be allocated inside a graph capture; bind one "
                "(info['stagingBytes']) or launch once before capturing"
            )
        nbytes = info["stagingBytes"]
        buf = _FALLBACK_STAGING[key] = torch.zeros(
            nbytes, dtype=torch.uint8, device=device
        )
        warnings.warn(
            f"ep_dispatch: staging_base is not bound; allocated {nbytes:,} bytes for "
            "it. Allocate info['stagingBytes'] bytes once (EpDispatchPlan.describe "
            "gives it before the plan exists), keep them alive, and "
            "bind(staging_base=buf) on every dispatch plan "
            "(ROCm/mori#703); this fallback will be removed.",
            FutureWarning,
            stacklevel=_caller_stacklevel(),
        )
    return buf


def _caller_stacklevel() -> int:
    # The caller's warnings.warn stacklevel for the first frame outside mori.
    level, frame = 1, sys._getframe(1)
    while frame is not None and frame.f_code.co_filename.startswith(_BINDING_DIRS):
        level, frame = level + 1, frame.f_back
    return level


_EpCombineJitPlan = make_plan("ep_combine")


class EpCombinePlan(_EpCombineJitPlan):
    __doc__ = _EpCombineJitPlan.__doc__

    def __init__(self, **kwargs):
        _check_lsa_covers_world("ep_combine", kwargs)
        super().__init__(**kwargs)


def _check_lsa_covers_world(kernel: str, kwargs: dict) -> None:
    """Refuse a cco window whose flat VA (the LSA team) misses a rank of the plan."""
    handle = int(getattr(kwargs.get("arena"), "handle", 0) or 0)
    world = kwargs.get("world_size", kwargs.get("worldSize"))
    if not handle or world is None:
        return
    from mori.cco.communicator import communicator_of_window

    comm = communicator_of_window(handle)
    if comm is None:
        return
    world, lsa = int(world), comm.lsa_size
    if lsa < world:
        raise ValueError(
            f"{kernel}: the window maps only the {lsa} ranks of this rank's LSA team, "
            f"not all {world}; ranks on other hosts join it only on a ready UALink vPOD, "
            "else use the internode path"
        )


# The local kernels (local_expert_count, the StdMoE converts), made on first use so
# a library built without them still serves dispatch and combine.
LOCAL_PLANS = ("ep_local_expert_count", "ep_convert_dispatch", "ep_convert_combine")
_local_plans = {}


def local_plan(name):
    """The Plan class of local kernel `name`, or None if the library lacks it."""
    if name not in _local_plans:
        _local_plans[name] = make_plan(name) if name in registered_plans() else None
    return _local_plans[name]


# The internode sequence. Seven plans rather than two: its dispatch and combine
# are several passes each, and each pass is its own module. Both name tables must
# match the C++ enums, which are now v2's own -- EpInterNodeDType and
# EpQuantType, both in ep_internode_cfg.hpp.
INTERNODE_DTYPES = {"bf16": 0, "f32": 1, "fp8_fnuz": 2, "fp8_ocp": 3, "fp4": 4}
INTERNODE_QUANT_TYPES = {
    "none": 0,
    "fp8blockwisequant": 2,
    "fp4blockwisequant": 3,
}
_INTERNODE_ENUMS = {"dtype": INTERNODE_DTYPES, "quantType": INTERNODE_QUANT_TYPES}

# Keyed by pass name: a caller drives them as a sequence.
EP_INTERNODE_PLANS = {
    name: make_plan(f"ep_internode_{name}", enums=_INTERNODE_ENUMS)
    for name in (
        "copystaging",
        "dispatch",
        "dispatch_ll",
        "combinesync",
        "combine",
        "combine_ll",
        "combineall",
    )
}

# AsyncLL. Same Request and Args schema as the internode passes -- it is
# specialised on the same shape and launched against the same struct -- so the
# same enum map applies. Nine passes: five for dispatch (three of them the send
# half, two the recv half) and four for combine.
EP_ASYNCLL_PLANS = {
    name: make_plan(f"ep_asyncll_{name}", enums=_INTERNODE_ENUMS)
    for name in (
        "dispatch_slotassign",
        "dispatch_sendcopy",
        "dispatch_sendtransfer",
        "dispatch_recvtransfer",
        "dispatch_recvcopy",
        "combine_sendcopy",
        "combine_sendtransfer",
        "combine_recvtransfer",
        "combine_recvcopy",
        # The LSA transport's transfer passes. Same protocol, peer stores instead
        # of the copy engine; the op picks one set or the other at build time.
        # dispatch_sendcopy_lsa replaces the sendcopy/sendtransfer PAIR: with no
        # engine to feed there is no reason to stage, so the gather lands in the
        # peer and one pass over the payload disappears.
        "dispatch_sendcopy_lsa",
        "dispatch_sendtransfer_lsa",
        "dispatch_recvtransfer_lsa",
        "combine_sendtransfer_lsa",
        "combine_recvtransfer_lsa",
    )
}

# The segmented passes (EpDispatchCombineConfig.async_ll_recv_layout), made on first
# use so a host library built without them still serves every other op.
_ASYNCLL_SEG_PASSES = frozenset(
    {
        "dispatch_sendcopy_seg",
        "dispatch_sendtransfer_seg",
        "dispatch_recvfinalize_seg",
        "combine_sendtransfer_seg",
        "combine_recvcopy_seg",
    }
)
_asyncll_seg_plans = {}


def asyncll_plan(name):
    """The Plan class of AsyncLL pass `name`."""
    if name not in _ASYNCLL_SEG_PASSES:
        return EP_ASYNCLL_PLANS[name]
    plan = _asyncll_seg_plans.get(name)
    if plan is None:
        plan = make_plan(f"ep_asyncll_{name}", enums=_INTERNODE_ENUMS)
        _asyncll_seg_plans[name] = plan
    return plan


# Kiwi (internode_kernel="kiwi"): the internode Request and Args schema again,
# one dispatch and one combine pass plus the construction-time transport probe.
# Made on first use, like the segmented passes.
KIWI_PASSES = ("dispatch", "combine", "probe")
EP_KIWI_PLANS = {}


def kiwi_plan(name):
    """The Plan class of kiwi pass `name`."""
    if name not in KIWI_PASSES:
        raise KeyError(f"no kiwi pass {name!r}; expected one of {KIWI_PASSES}")
    plan = EP_KIWI_PLANS.get(name)
    if plan is None:
        plan = make_plan(f"ep_kiwi_{name}", enums=_INTERNODE_ENUMS)
        EP_KIWI_PLANS[name] = plan
    return plan


# v2_sdma passes (ep_v2sdma_spec.cpp, internode Args schema), made on first use.
V2SDMA_PASSES = (
    "dispatch",
    "dispatch_small",
    "dispatch_dual",
    "combine_send",
    "combine_send_fold",
    "combine_recv",
    "combine_recv_fold",
    "combine_stream",
    "combine_stream_fold",
)
_v2sdma_plans = {}


def v2sdma_plan(name):
    """The Plan class of v2_sdma pass `name` (V2SDMA_PASSES)."""
    if name not in V2SDMA_PASSES:
        raise KeyError(f"unknown v2_sdma pass {name!r}; have {V2SDMA_PASSES}")
    plan = _v2sdma_plans.get(name)
    if plan is None:
        plan = make_plan(f"ep_v2sdma_{name}", enums=_INTERNODE_ENUMS)
        _v2sdma_plans[name] = plan
    return plan
