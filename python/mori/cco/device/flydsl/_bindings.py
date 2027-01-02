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
# Copyright © Advanced Micro Devices, Inc. All rights reserved.
#
# MIT License
"""FlyDSL FFI prototypes for ``src/cco/device/cco_device_wrapper.cpp``.

The wrapper MONOMORPHIZES each template axis into a distinct ``extern "C"``
symbol (one per valid Coop / ThreadMode / RemoteAction / doorbell mode
combination), so there is no runtime dispatch: the OO handles in :mod:`.handles`
pick the symbol by name from the compile-time arguments and emit one direct call.

All arguments are scalars (FlyDSL FFI is scalar-only): handles (``ccoDevComm*`` /
``ccoWindow_t``) are ``uint64`` intptrs; signal id/value are ``int32`` / ``uint64``.

Symbol tags (must match the wrapper):
  * data path (``put`` / ``put_value`` / ``get``): ``(ThreadMode, Coop)`` tag —
    ``it`` indep+thread, ``iw`` indep+warp, ``ib`` indep+block, ``at`` aggr+thread
    (aggregate is only valid with thread coop).
  * ``signal`` / ``wait_signal`` / ``wait_counter`` / ``flush_async`` / ``wait``:
    coop-only tag ``thread`` / ``warp`` / ``block``; ``flush`` / ``flush_peer`` /
    ``counter``: ``warp`` / ``block``.
  * ``put`` / ``put_value`` / ``signal`` also carry a signal-op tag
    ``none`` / ``inc`` / ``add`` / ``wadd`` (``signal`` has no ``none``); args per
    ``GDA_SIGNAL_ARGS``.
  * the handle's doorbell mode ends the data-path tag (``__deferred`` /
    ``__caller_ordered``) and the flush / counter tag (``__caller_ordered``);
    see ``GDA_DOORBELL_TAG``.

The fusion hooks (``cco_fusion_*``) take keyword arguments instead, named as the
C++ parameters in snake_case (:class:`FusionHook`).
"""

import types

from mori.cco.device.fusion_abi import HOOKS as _FUSION_HOOKS
from mori.cco.device.fusion_abi import bind as _bind_fusion
from mori.cco.device.fusion_abi import check_bitcode as _check_fusion_bitcode
from mori.cco.device.ops import (
    CCO_DEVICE_FUNCTIONS,
    COOP_TAGS,
    FUSION_ABI_VERSION,
)

from ._internal import _ffi, fx


def _make(meta):
    return _ffi(
        meta["symbol"],
        meta["args"],
        meta["ret"],
        pure=meta.get("pure", False),
    )


# Every registered function, keyed like CCO_DEVICE_FUNCTIONS; the tables below
# are views of it, so a registered function always has a binding.
ALL = {name: _make(meta) for name, meta in CCO_DEVICE_FUNCTIONS.items()}


def _binding(name):
    return ALL[name]


def _by_tag(family):
    return {
        meta["tag"]: ALL[name]
        for name, meta in CCO_DEVICE_FUNCTIONS.items()
        if meta["family"] == family
    }


# ── monomorphized op tables (keyed by tag) ──
PUT = _by_tag("gda_put")  # "<tc>__<sig><doorbell>"
PUT_VALUE = _by_tag("gda_put_value")
GET = _by_tag("gda_get")  # "<tc><doorbell>"
SIGNAL = _by_tag("gda_signal")  # "<coop>__<sig>"
WAIT_SIGNAL = {c: _binding(f"gda_wait_signal_{c}") for c in COOP_TAGS}
COUNTER = _by_tag("gda_counter")  # "<coop><flush doorbell>"
WAIT_COUNTER = {c: _binding(f"gda_wait_counter_{c}") for c in COOP_TAGS}
FLUSH = _by_tag("gda_flush")  # "<coop><flush doorbell>"
FLUSH_PEER = _by_tag("gda_flush_peer")
FLUSH_ASYNC = _by_tag("gda_flush_async")
WAIT = {c: _binding(f"gda_wait_{c}") for c in COOP_TAGS}

# ── SDMA ──

SDMA_XFER = {
    f"{op}__{s}": _binding(f"sdma_{op}_{s}")
    for op in ("put", "get")
    # coop tag, plus "_ns" (no-signal / fire-and-forget) variants.
    for s in ("thread", "warp", "block", "thread_ns", "warp_ns", "block_ns")
}

SDMA_XFER2D = {
    f"{op}2d__{s}": _binding(f"sdma_{op}2d_{s}")
    for op in ("put", "get")
    for s in ("thread", "warp", "block", "thread_ns", "warp_ns", "block_ns")
}

SDMA_QUIET = {s: _binding(f"sdma_quiet_{s}") for s in ("thread", "warp", "block")}
SDMA_COMMIT = {s: _binding(f"sdma_commit_{s}") for s in ("thread", "warp", "block")}
cco_sdma_quiet_queue = _binding("sdma_quiet_queue")
cco_sdma_kick_queue = _binding("sdma_kick_queue")
# ccoSdma::putPtr / getPtr by coop tag; the last argument is SdmaFlags.
SDMA_PUT_PTR = {s: _binding(f"sdma_put_ptr_{s}") for s in ("thread", "warp", "block")}
SDMA_GET_PTR = {s: _binding(f"sdma_get_ptr_{s}") for s in ("thread", "warp", "block")}
# ccoSdma::put2dPtr / get2dPtr by coop tag; the last argument is SdmaFlags.
SDMA_PUT2D_PTR = {
    s: _binding(f"sdma_put2d_ptr_{s}") for s in ("thread", "warp", "block")
}
SDMA_GET2D_PTR = {
    s: _binding(f"sdma_get2d_ptr_{s}") for s in ("thread", "warp", "block")
}
cco_sdma_wait_signal = _binding("sdma_wait_signal")
cco_sdma_put_ptr_rsig_thread = _binding("sdma_put_ptr_rsig_thread")
cco_sdma_signal_slot = _binding("sdma_signal_slot")
# ccoSdma::postWaitMem / postWaitSignal / putBroadcast by coop tag.
SDMA_POST_WAIT_MEM = {
    s: _binding(f"sdma_post_wait_mem_{s}") for s in ("thread", "warp", "block")
}
SDMA_POST_WAIT_SIGNAL = {
    s: _binding(f"sdma_post_wait_signal_{s}") for s in ("thread", "warp", "block")
}
SDMA_PUT_BROADCAST = {
    s: _binding(f"sdma_put_broadcast_{s}") for s in ("thread", "warp", "block")
}
cco_sdma_post_wait_mem_put_ptr_thread = _binding("sdma_post_wait_mem_put_ptr_thread")

# ── axis-free symbols ──
# cco_lsa_ptr(window, peerLsaRank, offset) -> peer's load/store-accessible VA.
cco_lsa_ptr = _binding("lsa_ptr")
# Window geometry: one global_load each, for callers that take it once.
cco_lsa_win_base = _binding("lsa_win_base")
cco_lsa_stride = _binding("lsa_stride")
cco_local_ptr = _binding("local_ptr")
cco_system_fence = _binding("system_fence")
# Bounded waits on a communicator (ccoWaitUntil).
cco_wait_i32 = _binding("wait_i32")
cco_wait_i64 = _binding("wait_i64")
cco_comm_tripped = _binding("comm_tripped")
cco_comm_skipped = _binding("comm_skipped")

# ── compute-communication fusion hooks ──


class FusionHook:
    """A fusion hook, called with keyword arguments only.

    The keywords are the C++ parameter names in snake_case
    (:mod:`mori.cco.device.fusion_abi`), plus ``seg0`` / ``seg1`` (a Segment)
    and ``plan`` (a chunk plan's sizes). Each value is a Python int or a kernel
    value; it goes to the hook as ``fx.Int32`` or ``fx.Int64``, by the
    parameter's type. Before the first call links the bitcode, the hook checks
    that it carries this ABI version.
    """

    def __init__(self, spec, *, prefix="", bitcode=None, version=FUSION_ABI_VERSION):
        self.spec = spec
        self.__name__ = prefix + spec.symbol
        self.__doc__ = f"Keyword-only FlyDSL call of {spec.describe()}."
        self._extern = _ffi(
            self.__name__,
            spec.types,
            spec.ret,
            pure=spec.pure,
            bitcode=bitcode,
            on_link=lambda path: _check_fusion_bitcode(
                path, prefix=prefix, version=version
            ),
        )

    def __call__(self, *args, **kwargs):
        if args:
            raise TypeError(
                f"{self.__name__} takes keyword arguments only: {self.spec.describe()}"
            )
        values = _bind_fusion(self.spec, kwargs)
        return self._extern(
            *(
                fx.Int32(v) if t == "int32" else fx.Int64(v)
                for v, t in zip(values, self.spec.types)
            )
        )

    def __repr__(self):
        return f"FusionHook({self.spec.describe()})"


def fusion_namespace(hooks, *, prefix="", bitcode=None, version=FUSION_ABI_VERSION):
    """``cco_fusion_<name>`` for every hook in ``hooks`` ({name: HookSpec}),
    calling ``prefix + cco_fusion_<name>`` in ``bitcode`` (None: the cco device
    bitcode), as one namespace: what ``mori.cco.device.fusion.compile_hooks``
    hands a FlyDSL kernel in place of this module."""
    return types.SimpleNamespace(
        **{
            f"cco_fusion_{name}": FusionHook(
                spec, prefix=prefix, bitcode=bitcode, version=version
            )
            for name, spec in hooks.items()
        }
    )


def _fusion(name):
    return FusionHook(_FUSION_HOOKS[name])


# One set per fused op; see ops.py and docs/fused-hooks.md.
cco_fusion_gemm_ar_tile_m = _fusion("gemm_ar_tile_m")
cco_fusion_gemm_ar_tile_n = _fusion("gemm_ar_tile_n")
cco_fusion_gemm_ar_tile_done = _fusion("gemm_ar_tile_done")
cco_fusion_rowmajor_tile_m = _fusion("rowmajor_tile_m")
cco_fusion_rowmajor_tile_n = _fusion("rowmajor_tile_n")
cco_fusion_credit_begin = _fusion("credit_begin")
cco_fusion_gemm_ag_tile_done = _fusion("gemm_ag_tile_done")
cco_fusion_gemm_a2a_tile_m = _fusion("gemm_a2a_tile_m")
cco_fusion_gemm_a2a_tile_n = _fusion("gemm_a2a_tile_n")
cco_fusion_sched_code = _fusion("sched_code")
cco_fusion_gemm_a2a_tile_done = _fusion("gemm_a2a_tile_done")
cco_fusion_ag_gemm_epoch = _fusion("ag_gemm_epoch")
cco_fusion_ag_gemm_post = _fusion("ag_gemm_post")
cco_fusion_ag_gemm_tile_m = _fusion("ag_gemm_tile_m")
cco_fusion_ag_gemm_tile_n = _fusion("ag_gemm_tile_n")
cco_fusion_ag_gemm_wait_tile = _fusion("ag_gemm_wait_tile")
cco_fusion_a2a_gemm_post = _fusion("a2a_gemm_post")
cco_fusion_a2a_gemm_tile_m = _fusion("a2a_gemm_tile_m")
cco_fusion_a2a_gemm_tile_n = _fusion("a2a_gemm_tile_n")
cco_fusion_a2a_gemm_wait_band = _fusion("a2a_gemm_wait_band")
cco_fusion_a2a_gemm_wait_tile = _fusion("a2a_gemm_wait_tile")
cco_fusion_a2a_gemm_drain = _fusion("a2a_gemm_drain")

cco_devcomm_rank = _binding("devcomm_rank")
cco_devcomm_world_size = _binding("devcomm_world_size")
cco_devcomm_lsa_rank = _binding("devcomm_lsa_rank")
cco_devcomm_lsa_size = _binding("devcomm_lsa_size")

cco_gda_read_signal = _binding("gda_read_signal")
cco_gda_reset_signal = _binding("gda_reset_signal")
cco_gda_read_counter = _binding("gda_read_counter")
cco_gda_reset_counter = _binding("gda_reset_counter")
cco_gda_rank = _binding("gda_rank")
cco_gda_n_ranks = _binding("gda_n_ranks")
cco_gda_world_peer = _binding("gda_world_peer")
