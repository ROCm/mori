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
"""Backend-agnostic base + entry point for the v2 EP op.

Two backends live beside this module -- FlyDSL (``flydsl_backend``) and HIP/JIT
(``hip_backend``) -- behind one class. ``EpDispatchCombineOp(cfg, comm)`` returns
whichever ``cfg.kernel_backend`` (or ``MORI_V2_KERNEL_BACKEND``) names, defaulting
to hip on gfx125x and flydsl elsewhere; ``EpDispatchCombineOpHip(cfg, comm)`` is
the explicit form, and ``isinstance(op, EpDispatchCombineOp)`` holds either way.

Neither backend is imported here. Selecting one imports only that one, so the HIP
backend works on a machine with no flydsl.

A subclass supplies four hooks -- two with no default, two with one::

    _regions(cfg)              -> [(name, nbytes)]   arena layout it needs
    _build_kernels(cfg, arena) -> KernelSet          bound, ready-to-launch kernels
    _unsupported(cfg)          -> (reason, ...)      why it cannot serve this cfg;
                                                     empty tuple = it can serve it
    _region(name)              -> name               arena region a shared view reads

That is the HIP backend's route. The FlyDSL one overrides ``__init__`` and builds
its own arena and KernelSet there, so ``_unsupported`` is the only hook it defines.

The shared dispatch/combine body and lifecycle live here. HIP overrides _pick()
to select its KernelConfig keys; the default selector serves FlyDSL's B/W keys.
KernelSet flags describe in-kernel staging, optional capabilities and why a config
cannot be served.
"""

from __future__ import annotations

import contextlib
import importlib
import logging
import os
from dataclasses import dataclass
from typing import Callable

import torch

from mori.tensor_utils import from_gpu_ptr
from mori.jit.config import detect_wave_size

from . import _call_record
from .quant_types import (
    QUANT_TYPES,
    is_gfx125x,
    is_gfx125x_arch,
    names_for,
    quant_element,
    quant_group,
    resolve_quant_type,
)

logger = logging.getLogger(__name__)

WAVE = detect_wave_size()

# Where each backend lives. Imported lazily, on selection only.
_BACKEND_MODULES = {"flydsl": "flydsl_backend", "hip": "hip_backend"}


def _gfx125x() -> bool:
    try:
        from mori.jit.core import _FASTPATH_ARCH_PREFIX, _target_arch

        return _target_arch().startswith(_FASTPATH_ARCH_PREFIX)
    except Exception:
        return False


def _default_backend() -> str:
    return "hip" if _gfx125x() else "flydsl"


def _backend_for(cfg) -> str:
    """The backend a config names, else hip for v2_sdma, else
    MORI_V2_KERNEL_BACKEND, else the default."""
    return (
        getattr(cfg, "kernel_backend", None)
        or ("hip" if getattr(cfg, "v2_sdma", False) else None)
        or os.environ.get("MORI_V2_KERNEL_BACKEND")
        or _default_backend()
    )


# The LDS a gfx125x dispatch block can give its token-row slabs: ep_cfg.hpp's
# Ep1250xLdsBytes less EpDispatch1250xStaticLdsBytes.
_DISPATCH_SLAB_LDS_1250 = 327680 - 4096


def _dispatch_warp_cap(token_nbytes: int) -> int:
    """Most warps, a power of two, a gfx125x dispatch block holds for this token row.

    Each warp stages a whole row in LDS; more warps than fit launch and never run.
    The same bound as MakeEpCfg, which halves its default of 16 until the slabs fit.
    """
    cap = 1
    while cap * 2 * token_nbytes <= _DISPATCH_SLAB_LDS_1250:
        cap *= 2
    return cap


_QUANT_TYPES = QUANT_TYPES
_FP4_QUANT_TYPES = ("fp4_blockwise_1x32", "fp4_blockwise_1x128")
# The quant types the hip backend runs as its gfx125x push combine: the sender
# quantizes into the destination's landing rows and the destination reduces them.
_PUSH_QUANT_TYPES = _FP4_QUANT_TYPES + ("fp8_blockwise_1x32",)
# Removed quant types and their replacement, named in the error.
_REMOVED_QUANT_TYPES = {"fp8_direct_cast": "fp8_blockwise"}

_INTERNODE_KERNELS = ("auto", "v2", "v2_ll")

_UNKNOWN_PEAK = object()

_DT = {
    torch.bfloat16: 2,
    torch.float32: 4,
    torch.float8_e4m3fnuz: 1,
    torch.float8_e4m3fn: 1,
}
_FP8_DTYPES = (torch.float8_e4m3fnuz, torch.float8_e4m3fn)


@dataclass
class EpDispatchCombineConfig:
    rank: int
    world_size: int
    hidden_dim: int
    max_num_inp_token_per_rank: int
    num_experts_per_rank: int
    num_experts_per_token: int
    # Base token dtype; dispatch_data_type / combine_data_type override it per-op
    # (None => data_type). Asymmetric (fp8 dispatch -> bf16 combine) fits an expert
    # op that converts dtype between the two. gather mode only.
    data_type: torch.dtype = torch.bfloat16
    dispatch_data_type: torch.dtype = None
    combine_data_type: torch.dtype = None
    # Per-token quant scales forwarded verbatim to dest out_scales (0 disables).
    scale_dim: int = 0
    scale_type_size: int = 0
    # "gather" (UseP2PRead) or "scatter" (mori _nop2p, fp8 compression home).
    combine_mode: str = "gather"
    # Combine wire quant: "none", an explicit fp{8,4}_blockwise_1x{32,128}, or
    # fp8_blockwise / fp4_blockwise for the arch's default group (see
    # quant_types.py). Holds the explicit name after construction.
    quant_type: str = "none"
    # Geometry: None => the tuned schedule for this device/shape/dtype; pin any of
    # these to opt out. Combine keeps its own warp count -- its K-deep per-lane MLP
    # saturates sooner than dispatch's copy.
    #
    # Pinning is per FIELD, not all-or-nothing: on the internode path a pinned
    # field overrides the tuning table for every token bucket while the fields
    # left None stay tuned, so you can fix one knob without hand-writing the
    # other five. MORI_EP_DISP_GEOM / MORI_EP_COMB_GEOM override a leg's whole
    # geometry in every bucket, table and pinned fields included: block,rdma,warp,
    # plus an optional fourth field for the active QP count that also beats
    # active_qps.
    dispatch_block_num: int = None
    combine_block_num: int = None
    warp_num_per_block: int = None
    combine_warp_num_per_block: int = None
    # Optional per-token plan: tuple of (max_tok_inclusive | None, disp_block,
    # disp_warp, comb_block, comb_warp) buckets. When set, the op precompiles the
    # distinct (block, warp) variants and picks one at runtime from
    # cur_rank_num_token. None => auto (from tuning_configs) or single-shot fallback.
    schedule: tuple = None
    # Which hip tuning table an intranode auto schedule comes from: "peak" (fastest
    # within ~3%) or "capped" (no grid over 64 blocks, leaving CUs to the expert
    # GEMMs). None = MORI_EP_TUNING_PROFILE, else capped on gfx125x and peak elsewhere;
    # resolved in _resolve_geometry. AsyncLL sizes its grids from the CU count instead.
    tuning_profile: str = None
    enable_std_moe: bool = False
    # Recv slots a rank holds (mori maxTotalRecvTokens); 0 = the worst case ws*M.
    # The capacity is effective_max_recv: this rounded up to a multiple of
    # world_size, at most ws*M. One pool per receiving rank, first come first
    # served: a slot past it is dropped (null in the dest map, adds nothing to
    # combine), and total_recv = min(demand, capacity); equal means full.
    max_total_recv_tokens: int = 0
    # --- internode -----------------------------------------------------------
    # GPUs per physical node. None => one node (== world_size), which is what
    # every intranode config is and keeps their behaviour unchanged. Setting it
    # smaller is what selects the internode path: it is EP's own idea of a node
    # and must agree with the communicator's LSA team, which the op checks at
    # construction rather than assuming.
    gpu_per_node: int = None
    # Allocated QPs per peer on the RDMA leg, fixed for this op's lifetime.
    # The intranode path does not use QPs. How many a kernel sends on -- the
    # active count, a compile-time constant of each kernel -- is chosen per
    # phase and per token bucket by the tuning table, within this allocation.
    num_qp_per_pe: int = 8
    # Pin the active count for every bucket and both phases, over the table.
    # None: the table's count, else min(2, num_qp_per_pe).
    active_qps: int = None
    # Extra active counts compiled for every bucket geometry, so that
    # op.set_active_qps() can switch to any of them without compiling.
    active_qp_counts: tuple = None
    # Widest transported element, which is what sizes the staging buffers. None
    # => max over the two legs, which is what the buffers actually have to hold.
    max_token_type_size: int = None
    # RDMA-block split of the grid, per phase. Runtime, never compiled in:
    # dispatch and combine are deliberately tuned to DIFFERENT values (see
    # hip_tuning_configs), so one compiled-in value cannot serve both.
    # Pinnable like the block/warp fields above, and clamped to < block_num.
    dispatch_rdma_block_num: int = None
    combine_rdma_block_num: int = None
    # Which of the two internode kernel families runs. "v2" and "v2_ll" are
    # SEPARATE kernels -- separate JIT modules, entry symbols and cache keys, not
    # two branches of one body -- so naming one here compiles only that one.
    #   "v2"     the general path: chunked, deduplicating, sized for wide tokens.
    #   "v2_ll"  low latency: no dedup across expert slots, one entry per node
    #            per token, which wins while the wire is not the bottleneck.
    #   "auto"   compile BOTH and pick per launch from max_num_inp_token_across_ranks,
    #            at internode_auto_ll_max_tokens ("v2" without it). The only mode that
    #            switches at runtime, and the only one that pays for both compiles.
    internode_kernel: str = "auto"
    # The "auto" crossover. Compared against the max_num_inp_token_across_ranks
    # this call's dispatch is given -- its combine reuses it -- so one op
    # alternates between the families as the batch changes; it is not a property
    # of the shape. Unrelated to max_num_inp_token_per_rank, which is the
    # capacity. Read only when internode_kernel == "auto".
    internode_auto_ll_max_tokens: int = 512
    # Which kernel backend serves this op: "flydsl" (default except on gfx125x,
    # full intranode feature set) or "hip" (HIP/JIT: gather, the quantized combine,
    # and on gfx942/gfx950 the recv cap, routing replay, the unquantized scatter,
    # local_expert_count and bf16 StdMoE; dispatch transports bf16/fp32/fp8/fp4
    # and combine reduces in bf16/fp32). "hip" is the only backend with an
    # internode path -- flydsl's
    # _unsupported rejects any config whose gpu_per_node < world_size -- so a
    # multi-node config must name it. None = MORI_V2_KERNEL_BACKEND, else the
    # default. Only consulted when constructing the BASE class; naming a
    # subclass directly wins.
    kernel_backend: str = None
    # Opt in to the AsyncLL kernel family (hip backend only). It is not a member
    # of internode_kernel because it is not an internode-only choice: AsyncLL runs
    # on one node too, which is where it is validated, and hanging it off a field
    # named "internode" would say otherwise.
    #
    # What it buys is the send/recv split -- dispatch_send/dispatch_recv and
    # combine_send/combine_recv become separate launches, so the caller can run
    # its own work in the seam while the transfers drain. Every other family does
    # send and recv in one kernel and has no such seam.
    #
    # Intranode it moves tokens with ccoSdma, the copy engine, rather than with
    # peer stores: that is the v1 AsyncLL protocol transcribed onto cco, and it is
    # what the cross-node leg will reuse. It is therefore NOT the fastest way to
    # dispatch on a single node -- the ordinary v2 intranode kernels are, by about
    # 2x on MI355X -- and it is off by default for that reason.
    async_ll: bool = False
    # How AsyncLL's transfer passes move bytes between same-node peers.
    #
    #   "sdma" (default) -- ccoSdma, the copy engine. The transfer occupies no
    #       CUs, so it can drain under whatever the caller runs in the send/recv
    #       seam, and it is the shape the cross-node (ccoGda) leg will reuse.
    #   "lsa" -- peer stores over the flat symmetric VA. Faster only at small
    #       batch; it spends the grid on the copy, so there is nothing left to
    #       overlap and it contends with its own HBM traffic.
    #
    # Measured on an idle reserved MI355X node, EP8, hidden 7168, bf16,
    # dispatch+combine as a graph, two sweeps agreeing within 0.3pp:
    #
    #   tok/rank      64     128     256     512    1024    2048   (us)
    #   sdma       102.0   136.8   194.3   292.1   523.1   982.0
    #   lsa         97.7   138.9   201.5   320.3   581.4  1094.2
    #
    # So "lsa" wins by ~4% at 64 tokens and loses by up to ~11% from 128 up,
    # which is why "sdma" is the default. Neither closes the gap to the ordinary
    # v2 intranode kernels (62.5 / 856.9 us at the ends): AsyncLL stages each
    # payload through an extra buffer so an RDMA leg can reuse the protocol, and
    # that cost is the same for both transports.
    #
    # Pick "lsa" for a small-batch, empty-seam call; keep "sdma" otherwise, when
    # the point is the overlap, or when this op will later run across nodes.
    async_ll_transport: str = "sdma"
    # Give this op its own SDMA queue per peer instead of the shared one (sdma
    # transport only). Set it when two ops interleave on one stream, e.g.
    # single-stream two-batch overlap: a recv then no longer waits for the other
    # op's send. With the ops on separate streams, a two-op microbenchmark is
    # slower but DeepSeek-V4 prefill was still faster, so measure that case.
    async_ll_own_sdma_queue: bool = False
    # Receive layout of async_ll over "sdma" on one node: "compact" (default),
    # "segmented" or "auto".
    #
    # "compact" copies every source's rows into a dense prefix [0, total_recv) of
    # the recv views. On an op built "segmented", a dispatch with
    # segment_stride=S instead lands source s's rows at [s * S, s * S + n_s) and
    # the recv views are that landing region (world_size * S rows): no receive
    # compaction, and combine sends the expert output from the same layout. A
    # dispatch without segment_stride still runs a compact round on that op
    # (e.g. under CUDA graphs).
    #
    # Contract of a segmented round:
    #   * all world_size * S rows are input rows, and total_recv reads that count
    #     (pass it as e.g. aiter fused_moe num_local_tokens; do not truncate the
    #     views). Rows outside the valid ranges (holes, often most of them) carry
    #     a non-local expert with weight 0 and zeroed scales, so expert_mask drops
    #     them; their hidden bytes are stale, so never reduce hidden states across
    #     rows (per-tensor scale, global absmax). segment_counts() has the n_s.
    #   * write the expert output into combine_in_view(); any other tensor is
    #     copied there first.
    #   * S must be the same on every rank, so compute it from values every rank
    #     shares (e.g. the max token count after the DP all-gather); so must the
    #     choice of segmented or compact. S is at least every rank's token count
    #     and at most effective_max_recv_per_rank.
    #       - S past that cap is refused on the host before launch. On every rank
    #         that is fine; a rank that alone passes one leaves the others
    #         waiting for it.
    #       - The other violations do not hang; they are counted
    #         (segment_error_counts()). S below a rank's rows for a peer drops the
    #         rest and counts an overflow on that rank only; a stride or mode that
    #         differs between ranks counts a mismatch on every rank.
    #       - So the error flags differ between ranks: reduce them across ranks
    #         before acting on them (e.g. falling back to compact).
    #   * the views' row count follows S, so a CUDA graph needs a fixed S.
    #
    # "segmented" is refused on a config that does not support it; "auto" picks
    # it exactly when supported, and cfg.async_ll_recv_layout reads the outcome.
    #
    # On gfx950 a "compact" op without a quant_type runs compact reserve
    # (MORI_ASYNCLL_COMPACT_RESERVE, on by default there): it keeps the compact
    # contract -- the dense prefix [0, total_recv), each row's origin in the
    # reverse map -- but each source reserves its rows' range in the receiver's
    # views and the copy engines place them there, so nothing is copied on receive.
    # Sources then appear in arrival order, not rank order (each one's rows stay
    # contiguous, in its slot order), and since peers write the views, they hold
    # until this rank's combine_send: consume or clone them before it. A combine
    # input inside them (an expert run in place) is copied to combine_in_view()
    # first.
    async_ll_recv_layout: str = "compact"
    # The v2_sdma kernel family (hip backend): every byte between ranks moves by
    # SDMA into the v2 intranode recv views. An op-level switch like async_ll, as
    # it owns a device communicator with SDMA queues. Needs one gfx942/gfx950 node,
    # MORI_ENABLE_SDMA=1 (process-wide), a gather combine, no quant_type or StdMoE;
    # the block/warp fields stay unset except combine_warp_num_per_block (the pair
    # receive's width). Every rank must pass the same max_num_inp_token_across_ranks:
    # it picks the round's kernels. See docs/api/communication.rst.
    v2_sdma: bool = False
    # v2_sdma: this op's own SDMA queues per peer, e.g. for two ops on one stream.
    v2_sdma_own_queue: bool = False
    # v2_sdma: SDMA queues per peer to ask cco for, 1..8. None =
    # MORI_SDMA_NUM_CHANNELS, else 2 (4 with v2_sdma_own_queue). The first device
    # communicator on a communicator that asks fixes the count for all of them.
    v2_sdma_queue_count: int | None = None
    low_latency: bool | None = None

    @property
    def async_ll_segmented(self) -> bool:
        """Whether this op can run segmented rounds (async_ll_recv_layout)."""
        return self.async_ll_recv_layout == "segmented"

    def __post_init__(self):
        # Node grouping first: is_internode gates checks further down, and the
        # derived defaults below are cheaper to reason about once it is fixed.
        if self.gpu_per_node is None:
            self.gpu_per_node = self.world_size
        if self.gpu_per_node <= 0 or self.world_size % self.gpu_per_node:
            raise ValueError(
                f"world_size ({self.world_size}) must be a positive multiple of "
                f"gpu_per_node ({self.gpu_per_node}); EP addresses a peer as "
                "node * gpu_per_node + local rank and a partial node has no such "
                "encoding"
            )
        # 64 is kCombineBarrierMarkerTotal (ep_internode_cfg.hpp): QP 0 carries
        # the remainder of that fixed per-combine total, so it caps how many QPs
        # a kernel may send on, and so the most worth allocating.
        if type(self.num_qp_per_pe) is not int or not 1 <= self.num_qp_per_pe <= 64:
            raise ValueError(
                f"num_qp_per_pe must be an integer in [1, 64], got {self.num_qp_per_pe}"
            )
        if self.active_qps is not None:
            if (
                type(self.active_qps) is not int
                or not 1 <= self.active_qps <= self.num_qp_per_pe
            ):
                raise ValueError(
                    "active_qps must be an integer between 1 and num_qp_per_pe"
                )
            if not self.is_internode:
                raise ValueError("active_qps is only supported by the internode path")
        if self.active_qp_counts is not None:
            counts = tuple(self.active_qp_counts)
            if not counts or any(
                type(count) is not int or not 1 <= count <= self.num_qp_per_pe
                for count in counts
            ):
                raise ValueError(
                    "active_qp_counts must contain integers in "
                    f"[1, num_qp_per_pe={self.num_qp_per_pe}]"
                )
            self.active_qp_counts = tuple(sorted(set(counts)))
            if not self.is_internode:
                raise ValueError(
                    "active_qp_counts is only supported by the internode path"
                )
        if self.async_ll_recv_layout not in ("compact", "segmented", "auto"):
            raise ValueError(
                "async_ll_recv_layout must be 'compact', 'segmented' or 'auto', "
                f"got {self.async_ll_recv_layout!r}"
            )
        if self.async_ll_recv_layout == "auto" and not self.async_ll:
            self.async_ll_recv_layout = "compact"
        if self.async_ll_recv_layout == "segmented" and not self.async_ll:
            raise ValueError("async_ll_recv_layout='segmented' needs async_ll=True")

        # all-or-none: setting only one silently defaults the other to data_type.
        if (self.dispatch_data_type is None) != (self.combine_data_type is None):
            raise ValueError(
                "dispatch_data_type / combine_data_type must be set together "
                "(all-or-none): got dispatch_data_type="
                f"{self.dispatch_data_type}, combine_data_type={self.combine_data_type}. "
                "Set data_type alone for a symmetric op, or set both explicitly for "
                "asymmetric dispatch/combine dtypes."
            )
        if self.quant_type in _REMOVED_QUANT_TYPES:
            raise ValueError(
                f"quant_type {self.quant_type!r} was removed; use "
                f"{_REMOVED_QUANT_TYPES[self.quant_type]!r}"
            )
        self.quant_type = resolve_quant_type(self.quant_type, is_gfx125x())
        if self.is_internode and self.max_num_inp_token_per_rank % WAVE:
            # The internode send buffer is addressed as
            # pe * max_num_inp_token_per_rank + slot, but slots are handed out in
            # whole wavefronts: the largest index a full last chunk produces is
            # ceil(capacity / WAVE) * WAVE - 1, which exceeds the capacity
            # whenever the capacity is not a multiple of WAVE. Rounding the
            # capacity up makes the two agree by construction, without changing
            # the layout the kernel and the region table both assume. (Inherited
            # from v1, which computes the same stride and the same chunk count.)
            self.max_num_inp_token_per_rank = (
                (self.max_num_inp_token_per_rank + WAVE - 1) // WAVE
            ) * WAVE
        if self.internode_kernel not in _INTERNODE_KERNELS:
            raise ValueError(
                f"internode_kernel must be one of {_INTERNODE_KERNELS}, got "
                f"{self.internode_kernel!r}"
            )
        if self.internode_auto_ll_max_tokens < 0:
            raise ValueError(
                "internode_auto_ll_max_tokens must be >= 0, got "
                f"{self.internode_auto_ll_max_tokens}"
            )
        if self.low_latency is not None:
            if type(self.low_latency) is not bool:
                raise ValueError(
                    "low_latency must be True, False or None, got "
                    f"{self.low_latency!r}"
                )
            if self.is_internode:
                family = "v2_ll" if self.low_latency else "v2"
                if self.internode_kernel not in ("auto", family):
                    raise ValueError(
                        f"low_latency={self.low_latency} conflicts with "
                        f"internode_kernel={self.internode_kernel!r}"
                    )
                self.internode_kernel = family
        if self.combine_mode not in ("gather", "scatter"):
            raise ValueError(
                f"combine_mode must be gather|scatter, got {self.combine_mode!r}"
            )
        for name in ("v2_sdma", "v2_sdma_own_queue"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(
                    f"{name} must be True or False, got {getattr(self, name)!r}"
                )
        if self.v2_sdma:
            bad = []
            if self.is_internode:
                bad.append("one node (gpu_per_node == world_size)")
            if self.async_ll:
                bad.append("async_ll=False (it is its own kernel family)")
            if self.async_ll_own_sdma_queue:
                bad.append(
                    "async_ll_own_sdma_queue=False (v2_sdma_own_queue gives it its "
                    "own queues)"
                )
            if self.async_ll_transport != "sdma":
                bad.append("async_ll_transport left at its default (AsyncLL only)")
            if self.kernel_backend not in (None, "hip"):
                bad.append("kernel_backend='hip' or unset")
            if self.quant_type != "none":
                bad.append("quant_type='none'")
            if self.combine_mode != "gather":
                bad.append("combine_mode='gather'")
            if self.enable_std_moe:
                bad.append("enable_std_moe=False")
            if self.low_latency:
                bad.append("low_latency unset or False (it has no low-latency kernels)")
            if bad:
                raise ValueError("v2_sdma needs " + ", ".join(bad))
        elif self.v2_sdma_own_queue or self.v2_sdma_queue_count is not None:
            raise ValueError(
                "v2_sdma_own_queue and v2_sdma_queue_count need v2_sdma=True"
            )
        if self.v2_sdma_queue_count is not None and (
            type(self.v2_sdma_queue_count) is not int
            or not 1 <= self.v2_sdma_queue_count <= 8
        ):
            raise ValueError(
                "v2_sdma_queue_count must be an integer in [1, 8], got "
                f"{self.v2_sdma_queue_count!r}"
            )
        # A quantised combine scatters: each destination writes its own partial
        # back. That is intranode-only, and it is what kept quant off the
        # internode path -- the backend would accept the quant type and then
        # reject the scatter this rule had just set. The internode combine is
        # unquantized, so reject here rather than rely on the scatter rule.
        # AsyncLL quantizes inside its own gather combine; the backend checks it.
        if self.quant_type != "none" and not self.async_ll:
            if self.is_internode:
                raise ValueError(
                    f"quant_type={self.quant_type!r} is not supported on the "
                    "internode path (world_size > gpu_per_node): the internode "
                    "combine is unquantized. "
                    "Use quant_type='none', or an intranode config."
                )
            self.combine_mode = "scatter"
        # Token copy moves whole 16 B (vec4) chunks; a non-16 B-aligned per-token
        # size would over-read/write a few dwords past the token.
        if self.token_nbytes % 16 != 0:
            raise ValueError(
                f"per-token transport bytes must be 16 B aligned (vec4 copy); "
                f"hidden_dim={self.hidden_dim}, dispatch_dtype={self.dispatch_dtype} -> "
                f"token_nbytes={self.token_nbytes}"
            )
        if self.is_asymmetric_dtype:
            # dispatch output (disp_out, dispatch dtype) and combine staging
            # (out_tok, combine dtype) are separate buffers. gather/non-quant/
            # non-StdMoE only (the asymmetric path is implemented for gather).
            quant = self.quant_type != "none"
            if (self.combine_mode != "gather" and not quant) or self.enable_std_moe:
                raise ValueError(
                    "combine_data_type (asymmetric dtype) requires combine_mode=gather "
                    "or a quantized combine, and enable_std_moe=False"
                )
            # fp4 dispatch + bf16 combine (the SGLang/aiter fp4-asym path) is
            # supported; fp4 on the combine side is not.
            if self.combine_dtype == torch.float4_e2m1fn_x2:
                raise ValueError(
                    "asymmetric combine dtype does not support fp4 (fp4 dispatch "
                    "+ bf16 combine is supported; fp4 combine is not)"
                )
            if self.combine_token_nbytes % 16 != 0:
                raise ValueError(
                    f"combine per-token bytes must be 16 B aligned; combine_data_type="
                    f"{self.combine_data_type} -> {self.combine_token_nbytes}"
                )
        # The staging buffers hold whichever leg is wider, so that is the default.
        # Left settable because v1 configs pass it explicitly and the two must
        # agree for the arena sizes to match.
        widest = max(self.elem_size, self.combine_elem_size)
        if self.max_token_type_size is None:
            self.max_token_type_size = widest
        elif self.max_token_type_size < widest:
            # It sizes every staging region the kernel writes and is compiled into
            # the kernel as the transport stride, so a value below the widest leg
            # does not fail -- it silently writes past the region into whatever
            # the arena put next.
            raise ValueError(
                f"max_token_type_size={self.max_token_type_size} is smaller than "
                f"the widest transported element ({widest} bytes: dispatch "
                f"{self.elem_size}, combine {self.combine_elem_size}); it sizes "
                "the staging regions, so a smaller value corrupts them"
            )

        # What the CALLER pinned, captured before _resolve_geometry() fills the
        # rest: afterwards every field holds a number and the two are
        # indistinguishable. The internode backend overlays these on top of its
        # tuning table, so a pinned field wins and an unpinned one is tuned.
        self._pinned_geometry = frozenset(
            field_name
            for field_name in (
                "dispatch_block_num",
                "combine_block_num",
                "warp_num_per_block",
                "combine_warp_num_per_block",
                "dispatch_rdma_block_num",
                "combine_rdma_block_num",
            )
            if getattr(self, field_name) is not None
        )

        from .hip_tuning_configs import PROFILES

        if self.tuning_profile not in (None, *PROFILES):
            raise ValueError(
                f"tuning_profile {self.tuning_profile!r}: want one of {PROFILES}"
            )
        self._resolve_geometry()

    def _resolve_geometry(self):
        """Fill defaults and the intranode schedule for the selected backend.

        Internode only gets fallback values here. Its backend builds the full
        schedule via hip_tuning_configs.resolve_schedule(), retaining any
        fields the caller pinned in _pinned_geometry.
        """
        pinned = self.schedule is not None or any(
            g is not None
            for g in (
                self.dispatch_block_num,
                self.combine_block_num,
                self.warp_num_per_block,
                self.combine_warp_num_per_block,
            )
        )
        if self.is_internode:
            # cfg.schedule describes intranode block/warp pairs only. Internode
            # needs an independent RDMA split for each phase as well.
            self.schedule = None
            if self.dispatch_block_num is None:
                self.dispatch_block_num = 96
            if self.combine_block_num is None:
                self.combine_block_num = 96
            if self.warp_num_per_block is None:
                self.warp_num_per_block = 8
            if self.combine_warp_num_per_block is None:
                self.combine_warp_num_per_block = 8
            if self.dispatch_rdma_block_num is None:
                self.dispatch_rdma_block_num = 64
            if self.combine_rdma_block_num is None:
                self.combine_rdma_block_num = 64
            return
        if self.v2_sdma:
            # Fixed per kernel (ep_v2sdma_spec.cpp); a pin equal to it is accepted so
            # dataclasses.replace() on a built config works.
            fixed = {
                "dispatch_block_num": self.world_size,
                "combine_block_num": self.world_size,
                "warp_num_per_block": 4,
            }
            bad = [
                f"{name}={getattr(self, name)} (it runs {value})"
                for name, value in fixed.items()
                if getattr(self, name) not in (None, value)
            ]
            if self.schedule is not None:
                bad.append("schedule (it has one geometry)")
            if bad:
                raise ValueError(
                    "v2_sdma fixes its launch geometry; leave these unset: "
                    + ", ".join(bad)
                )
            for name, value in fixed.items():
                setattr(self, name, value)
            if self.combine_warp_num_per_block is None:
                self.combine_warp_num_per_block = 16
            return
        # The gfx125x dispatch stages a token row a warp in LDS, so the warps a block
        # holds depend on the row (_dispatch_warp_cap) -- MakeEpCfg bounds its own
        # default the same way. The tables cannot do this themselves: they are keyed
        # by the transported dtype, which calls fp32 "bf16", and not by what a row
        # takes. Every warp count below is one we pick, a tuned row or a single-shot
        # default; one the caller pinned is left alone.
        warp_cap = _dispatch_warp_cap(self.token_nbytes) if _gfx125x() else None
        if not pinned:
            backend = _backend_for(self)
            if backend == "hip":
                from .hip_tuning_configs import default_profile, lookup, tuning_profile

                if not self.async_ll:
                    self.tuning_profile = tuning_profile(
                        self.tuning_profile, default=default_profile()
                    )
                # hip keys on the expert count too: it sizes dispatch's per-block
                # expert counters, so it can move the geometry. FlyDSL's table has no
                # such axis, hence the split call rather than a shared kwarg.
                t = lookup(
                    self.world_size,
                    self.hidden_dim,
                    self.num_experts_per_token,
                    dtype=self.dispatch_dtype_str,
                    experts_per_rank=self.num_experts_per_rank,
                    quant_type=self.quant_type,
                    dispatch_dtype=self.dispatch_dtype,
                    combine_dtype=self.combine_dtype,
                    profile="peak" if self.async_ll else self.tuning_profile,
                    scatter=self.is_scatter,
                )
            else:
                from .tuning_configs import lookup

                t = lookup(
                    self.world_size,
                    self.hidden_dim,
                    self.num_experts_per_token,
                    dtype=self.dtype_str,
                    quant=self.quant_type != "none",
                )
            self.dispatch_block_num = t["dispatch_block_num"]
            self.combine_block_num = t["combine_block_num"]
            self.warp_num_per_block = t["warp_num_per_block"]
            self.combine_warp_num_per_block = t["combine_warp_num_per_block"]
            self.schedule = t["schedule"]
            if warp_cap is not None:
                self.warp_num_per_block = min(self.warp_num_per_block, warp_cap)
                if self.schedule:
                    self.schedule = tuple(
                        (edge, db, min(dw, warp_cap), cbn, cw)
                        for edge, db, dw, cbn, cw in self.schedule
                    )
        else:
            # explicit geometry: fill any unset field with the single-shot default
            if self.dispatch_block_num is None:
                self.dispatch_block_num = 64
            if self.combine_block_num is None:
                self.combine_block_num = 80
            if self.warp_num_per_block is None:
                # Unset beside a field that was pinned: still ours to choose.
                self.warp_num_per_block = 16 if warp_cap is None else min(16, warp_cap)
            if self.combine_warp_num_per_block is None:
                self.combine_warp_num_per_block = 4

        # Precise world_size check against the resolved geometry.  The combine
        # xdb barrier polls with `tid < npes`, so every schedule bucket must
        # have blockDim (= comb_warp * WAVE) >= world_size.
        if self.schedule:
            min_comb_warp = min(bucket[4] for bucket in self.schedule)
        else:
            min_comb_warp = self.combine_warp_num_per_block
        max_peers = min_comb_warp * WAVE
        if self.world_size > max_peers:
            raise ValueError(
                f"world_size ({self.world_size}) exceeds the smallest combine "
                f"blockDim in the schedule ({min_comb_warp} warps × {WAVE}-wide "
                f"wave = {max_peers} threads); the `tid < npes` barrier requires "
                f"world_size <= blockDim"
            )

    @property
    def nodes(self):
        """Physical nodes this op spans. 1 for every intranode config."""
        return self.world_size // self.gpu_per_node

    @property
    def is_internode(self):
        """True when some peer is not reachable over the flat LSA VA.

        This is the whole selector: there is no kernel_type enum on the v2 side.
        A config whose world fits in one node takes the intranode kernels even if
        gpu_per_node was passed explicitly.
        """
        return self.nodes > 1

    @property
    def is_scatter(self):
        return self.combine_mode == "scatter"

    @property
    def quant_element(self):
        """ "fp8" / "fp4" on a quantized combine wire, else None."""
        return quant_element(self.quant_type)

    @property
    def quant_group(self):
        """Elements per combine scale (32 or 128), 0 when unquantized."""
        return quant_group(self.quant_type)

    @property
    def fp8_blockwise(self):
        """An fp8 combine wire, whatever its group."""
        return self.quant_element == "fp8"

    @property
    def combine_scale_dim(self):
        """Per-token scale count of the fp8 combine wire."""
        return self.hidden_dim // self.quant_group if self.fp8_blockwise else 0

    @property
    def combine_scale_bytes(self):
        """Per-token scale bytes of the fp8 combine wire: one E8M0 byte per 1x32
        group, one f32 per 1x128 block, rounded up to a dword."""
        size = 1 if self.quant_group == 32 else 4
        return (self.combine_scale_dim * size + 3) // 4 * 4

    @property
    def dispatch_wire_nbytes(self):
        """Bytes of one row that dispatch sends: tokens, scales, and the weights, expert
        ids and source of the row."""
        scales = self.scale_dim * self.scale_type_size
        return self.token_nbytes + scales + self.num_experts_per_token * 8 + 4

    @property
    def combine_wire_nbytes(self):
        """Bytes of one row that combine moves: tokens, the scales of the fp8 wire, and
        the forwarded weights."""
        tokens = (
            self.hidden_dim * self.wire_elem_size + self.combine_scale_bytes
            if self.is_scatter
            else self.combine_token_nbytes
        )
        return tokens + self.num_experts_per_token * 4

    def combine_moved_nbytes(self, weights):
        """Bytes a token costs combine on the links: its elements in the format they travel in,
        their scales, and the expert weights when they are folded too."""
        if (self.is_scatter or self.async_ll) and self.quant_element:
            elements = self.hidden_dim // (2 if self.quant_element == "fp4" else 1)
            # an E8M0 byte for 32 elements, or an f32 for 128
            row = elements + self.hidden_dim // 32
        else:
            row = self.combine_token_nbytes
        return row + (self.num_experts_per_token * 4 if weights else 0)

    @property
    def wire_elem_size(self):
        """comb_inp transport element size: 1 byte for fp8_blockwise, else elem_size."""
        return 1 if self.fp8_blockwise else self.elem_size

    @property
    def dispatch_dtype(self):
        """Dispatch transport dtype (== data_type unless dispatch_data_type set)."""
        return (
            self.dispatch_data_type
            if self.dispatch_data_type is not None
            else self.data_type
        )

    @property
    def is_fp4(self):
        return self.dispatch_dtype == torch.float4_e2m1fn_x2

    @property
    def is_fp8(self):
        return self.dispatch_dtype in _FP8_DTYPES

    @property
    def elem_size(self):
        # fp4 is 0.5 B/elem; return a nominal 1 (kernels use the fp4 flag +
        # token_nbytes for actual sizing, never elem_size for fp4 token buffers).
        return 1 if self.is_fp4 else _DT[self.dispatch_dtype]

    @property
    def token_nbytes(self):
        """Per-token transport bytes (fp4 packs 2 e2m1/byte -> hidden/2)."""
        return self.hidden_dim // 2 if self.is_fp4 else self.hidden_dim * self.elem_size

    @property
    def combine_dtype(self):
        """Combine transport dtype (== data_type unless combine_data_type set)."""
        return (
            self.combine_data_type
            if self.combine_data_type is not None
            else self.data_type
        )

    @property
    def combine_elem_size(self):
        cdt = self.combine_dtype
        return 1 if cdt == torch.float4_e2m1fn_x2 else _DT[cdt]

    @property
    def combine_token_nbytes(self):
        cdt = self.combine_dtype
        return (
            self.hidden_dim // 2
            if cdt == torch.float4_e2m1fn_x2
            else self.hidden_dim * self.combine_elem_size
        )

    @property
    def is_asymmetric_dtype(self):
        return self.dispatch_dtype != self.combine_dtype

    @property
    def dispatch_dtype_str(self):
        """What dispatch transports, "fp4" / "fp8" / "bf16": hip_tuning_configs' key.

        HIP tunes dispatch and combine apart, and its combine half is picked by
        quant_type, so the combine dtype has no place in this key.
        """
        if self.is_fp4:
            return "fp4"
        if self.is_fp8:
            return "fp8"
        return "bf16"

    @property
    def dtype_str(self):
        """FlyDSL's tuning key (tuning_configs.lookup), which names both halves."""
        if self.is_fp4:
            # fp4 dispatch + non-fp4 combine (asymmetric) moves 2 B/elem on the
            # combine side, so it needs the bf16 combine geometry, not the
            # fp4-combine one -> its own "fp4_disp_bf16_comb" tuning key.
            if self.combine_dtype != torch.float4_e2m1fn_x2:
                return "fp4_disp_bf16_comb"
            return "fp4"
        if self.is_fp8:
            return "fp8"
        return "bf16"

    @property
    def max_recv(self):
        """The worst-case recv count ws*M. The dest-map null is
        ws*effective_max_recv, not this."""
        return self.world_size * self.max_num_inp_token_per_rank

    @property
    def effective_max_recv_per_rank(self):
        if self.max_total_recv_tokens <= 0:
            return self.max_num_inp_token_per_rank
        per = (self.max_total_recv_tokens + self.world_size - 1) // self.world_size
        return min(per, self.max_num_inp_token_per_rank)

    @property
    def effective_max_recv(self):
        """Recv-slot cap passed to the kernels as max_recv (mori MaxNumTokensToRecv)."""
        return self.world_size * self.effective_max_recv_per_rank


@dataclass
class KernelSet:
    """What a backend hands back: the kernels, plus how it wants to be driven.

    The flags exist so the shared op body can branch on *data* instead of the
    base calling overridable hooks for every small difference. Adding a backend
    with a new quirk adds a flag here, not a method to every subclass.
    """

    # Backend selection key -> callable. HIP uses KernelConfig; FlyDSL uses
    # (block_num, warp_num). _pick() returns keys from these same maps.
    dispatch: dict[tuple, Callable]
    combine: dict[tuple, Callable]
    # Replay-routing dispatch. None = this backend has no replay.
    dispatch_replay: dict[tuple, Callable] | None = None

    # Local kernels over the last dispatch's recv rows; None = not served, and the
    # capability follows. The base owns the methods and buffers; each callable
    # takes total_recv= (local_expert_count also out=), on the current stream.
    local_expert_count: Callable | None = None
    convert_dispatch: Callable | None = None
    convert_combine: Callable | None = None

    # The AsyncLL split (HIP only). Each is keyed like `dispatch` (KernelConfig),
    # but launches only half the pass sequence, so the caller can put its own work
    # between the two. None = this backend runs send and recv in one launch and
    # has no seam to expose.
    dispatch_send: dict[tuple, Callable] | None = None
    dispatch_recv: dict[tuple, Callable] | None = None
    combine_send: dict[tuple, Callable] | None = None
    combine_recv: dict[tuple, Callable] | None = None

    # True  -> combine's kernel stages the caller's tokens into out_tok itself.
    # False -> the op must copy them in on the host first (one extra torch kernel).
    stages_in_kernel: bool = False
    # True -> each dispatch pairs with the next combine (their signal words are per
    # round), so the call order is checked as for async_ll and snapshot=True refused.
    paired_rounds: bool = False

    # Advertised feature names, for callers that want to probe before asking.
    capabilities: frozenset[str] = frozenset()
    # Non-empty => this backend cannot serve the config it was built for. The op
    # raises with these at construction, so a caller never holds an object that
    # will fail later.
    unsupported: tuple[str, ...] = ()


class EpDispatchRoutingHandle:
    """Per-call routing (mori EpDispatchRoutingHandle parity).

    Lifetime: by default the handle ALIASES op-owned buffers -- its
    disp_dest_tok_id_map is the op's routing_dest_map and its total_recv_token_num
    is the op's total_recv -- so it is valid only until the next
    dispatch(return_routing=True) on the same op, which overwrites both. That keeps
    the serving path (dispatch -> experts -> combine) free of allocations. A caller
    that holds several handles at once (one per MoE layer, then the backward in
    reverse) passes dispatch(..., snapshot=True): the handle then owns its dest map
    and count, and combine / replay with it stay correct after later dispatches.

    Either way only the routing is the handle's. What dispatch delivered into the
    arena (recv tokens, weights, indices, scales, and the reverse map below until
    its first access clones it) is overwritten by the next dispatch. Combine
    re-stages the tokens from its `input`, but the weight fold
    (combine(..., weights=...)) reads the forwarded weights straight from the
    arena, so the caller must make sure the arena holds this handle's: a weighted
    combine is valid with the handle of the latest dispatch, or after a replay
    dispatch(..., routing=handle), which rewrites them at the handle's slots.

    disp_dest_tok_id_map: forward (src_tok,k)->dest flat slot (v2 tok_map).
    disp_tok_id_to_src_tok_id_local: reverse recv-slot->src token (v2 tis).
    inter_node_*: empty placeholders on every path, internode included. v2's
    combine takes its routing from disp_dest_tok_id_map alone; the internode
    kernels keep their own send/dest maps in the arena and never hand one back,
    so there is nothing to put here. Kept for 5-tensor shape parity with v1 so
    downstream unpacking works.

    The reverse map (disp_tok_id_to_src_tok_id_local) is materialized LAZILY on
    first access. recv_to_src_token is written into this rank's arena by peers via
    P2P during dispatch and, per the mori contract, is only visible after the
    caller's post-dispatch comm.barrier(). Cloning it eagerly inside dispatch()
    (before that barrier) races those P2P writes and captures stale entries on
    high-CU parts (seen flaky on MI355X at high occupancy). Deferring the clone to
    first access lets it run after the barrier; it also skips the copy entirely for
    the common combine path, which never reads the reverse map.
    """

    def __init__(
        self,
        disp_dest_tok_id_map,
        inter_node_disp_dest_tok_id_map,
        inter_node_disp_send_map,
        total_recv_token_num,
        disp_tok_id_to_src_tok_id_local=None,
        cur_rank_num_token=None,
        *,
        reverse_src_view=None,
        reverse_encode=None,
        recv_maps=None,
        max_num_inp_token_across_ranks=_UNKNOWN_PEAK,
        call=None,
    ):
        # For the traffic metrics: (layer_id, number of the open dispatch) of the dispatch that
        # made this handle; its combine is counted with it.
        if call is not None and not 0 <= call[1] <= 127:
            raise ValueError(
                f"call={call}: pass on the attribute of the dispatch's handle"
            )
        self.call = call
        self.disp_dest_tok_id_map = disp_dest_tok_id_map
        self.recv_maps = recv_maps
        self.inter_node_disp_dest_tok_id_map = inter_node_disp_dest_tok_id_map
        self.inter_node_disp_send_map = inter_node_disp_send_map
        self.total_recv_token_num = total_recv_token_num
        # None = not recorded: combine then picks as for 0, and replay refuses.
        self.count_known = cur_rank_num_token is not None
        self.cur_rank_num_token = cur_rank_num_token or 0
        self.max_num_inp_token_across_ranks = max_num_inp_token_across_ranks
        # Either an already-materialized reverse map (from_tensors round-trip) or
        # a live arena view to clone on first access (dispatch()).
        self._reverse_cache = disp_tok_id_to_src_tok_id_local
        self._reverse_src_view = reverse_src_view
        self._reverse_encode = reverse_encode

    @property
    def disp_tok_id_to_src_tok_id_local(self):
        if self._reverse_cache is None:
            # First access (post-barrier): clone off the arena so it survives the
            # next dispatch overwriting the region.
            src = self._reverse_src_view
            encode = self._reverse_encode
            self._reverse_cache = src.clone() if encode is None else encode(src)
        return self._reverse_cache

    def tensors(self):
        return (
            self.disp_dest_tok_id_map,
            self.inter_node_disp_dest_tok_id_map,
            self.inter_node_disp_send_map,
            self.total_recv_token_num,
            self.disp_tok_id_to_src_tok_id_local,
        )

    @classmethod
    def from_tensors(
        cls,
        tensors,
        cur_rank_num_token=None,
        max_num_inp_token_across_ranks=_UNKNOWN_PEAK,
        call=None,
    ):
        """Rebuild a handle from tensors(). Pass cur_rank_num_token (the token count
        of the dispatch that made the tensors) to replay it: replay walks that many
        rows of the dest map, so it refuses a handle without one. Pass call, the handle's
        attribute, for the traffic metrics to count its combine with the right dispatch.
        """
        return cls(
            *tensors,
            cur_rank_num_token=cur_rank_num_token,
            max_num_inp_token_across_ranks=max_num_inp_token_across_ranks,
            call=call,
        )


def supported_quant_types(backend=None, arch=None) -> dict[str, str]:
    """The quant_type names `backend` serves intranode on `arch`, each mapped to
    the explicit format it resolves to there. Any other name is refused when the
    op is built. Defaults: this machine's arch, and the backend an op would pick
    (MORI_V2_KERNEL_BACKEND, else hip on gfx125x and flydsl elsewhere). Shape
    limits (a hidden size, a combine dtype) are checked at construction only.
    """
    if arch is None:
        from mori.jit.core import _target_arch

        arch = _target_arch()
    gfx125x = is_gfx125x_arch(arch)
    name = (
        backend
        or os.environ.get("MORI_V2_KERNEL_BACKEND")
        or ("hip" if gfx125x else "flydsl")
    )
    cls = EpDispatchCombineOp._resolve_backend(name)
    return names_for(cls._quant_formats(arch), gfx125x)


class EpDispatchCombineOp:
    """Base + backend selector. Instantiating this picks a subclass."""

    _BACKENDS: dict[str, type] = {}
    backend_name: str | None = None

    # What the AsyncLL recv halves need from their send halves. Class-level so
    # every backend has them whether or not it implements the split, and so a
    # recv without a send raises rather than hitting a missing attribute.
    _async_pending_dispatch_tokens = None
    _async_pending_dispatch_input = None
    _async_pending_dispatch_scales = None
    _async_pending_dispatch_map = None
    _async_pending_combine = None

    # Of the call being launched, for its record: (layer_id, number of the open dispatch; 0: the
    # op's buffers). And the last number given to a snapshot dispatch.
    _call = (0, 0)
    _call_open = 0
    _unknown_call_warned = False
    _traffic_stats = None
    _stats_samples = 0

    _snapshot_zeroes_count = False

    # -- registration / selection -----------------------------------------

    def __init_subclass__(cls, backend: str | None = None, **kw):
        super().__init_subclass__(**kw)
        if backend:
            cls.backend_name = backend
            EpDispatchCombineOp._BACKENDS[backend] = cls

    @staticmethod
    def _resolve_backend(name: str) -> type:
        if name not in EpDispatchCombineOp._BACKENDS:
            mod = _BACKEND_MODULES.get(name)
            if mod is None:
                raise ValueError(
                    f"unknown kernel backend {name!r}; "
                    f"known: {sorted(_BACKEND_MODULES)}"
                )
            try:
                importlib.import_module("." + mod, __package__)
            except ImportError as e:
                raise ImportError(
                    f"kernel backend {name!r} is not available: importing {mod!r} "
                    f"failed with {e}. Pick another backend with "
                    f"MORI_V2_KERNEL_BACKEND or cfg.kernel_backend."
                ) from e
            if name not in EpDispatchCombineOp._BACKENDS:
                raise ImportError(
                    f"module {mod!r} imported but registered no {name!r} backend"
                )
        return EpDispatchCombineOp._BACKENDS[name]

    def __new__(cls, cfg=None, comm=None, *a, **kw):
        # Only the base dispatches; instantiating a subclass directly is honoured.
        if cls is EpDispatchCombineOp:
            cls = EpDispatchCombineOp._resolve_backend(_backend_for(cfg))
        return super().__new__(cls)

    @classmethod
    def available_backends(cls) -> list[str]:
        """Backends that actually import on this machine."""
        out = []
        for name in _BACKEND_MODULES:
            try:
                cls._resolve_backend(name)
                out.append(name)
            except (ImportError, ValueError):
                pass
        return out

    @classmethod
    def per_rank_vmm(cls, cfg, n_ops=1, arch=None) -> int:
        """Bytes of ``Communicator.init(per_rank_vmm=...)`` that ``n_ops`` ops built
        from ``cfg`` need on one communicator (cco rounds it up to 4 GiB).

        Resolved the way the op's constructor resolves it: the backend, the
        "auto" receive layout and the environment switches that size the arena.
        ``arch`` defaults to the current device's.
        """
        backend = cls
        if cls is EpDispatchCombineOp:
            backend = cls._resolve_backend(_backend_for(cfg))
        return backend._per_rank_vmm(cfg, n_ops, arch)

    @classmethod
    def _per_rank_vmm(cls, cfg, n_ops, arch) -> int:
        raise NotImplementedError(
            f"the {cls.backend_name} backend does not size its arena from the "
            "config alone; size per_rank_vmm from a built op's arena instead"
        )

    # -- hooks a subclass must supply --------------------------------------
    #
    # Arena layout, kernel construction, supported features and region names.
    # Dispatch/combine and lifecycle are shared. HIP also overrides _pick() for
    # its unified intra/inter kernel configuration keys.

    def _regions(self, cfg) -> list[tuple[str, int]]:
        """[(region_name, nbytes)] this backend needs carved out of the arena.

        The subclass maps region names to its own offset parameters itself; the
        base never passes offsets around. That is deliberate -- FlyDSL's
        `off_out_tok` means "disp_out" to make_dispatch and "out_tok" to
        make_combine, so any shared offset-passing path silently wires one of
        them to the wrong buffer.
        """
        raise NotImplementedError

    def _build_kernels(self, cfg, arena) -> KernelSet:
        """Compile/bind every variant and describe how they want to be driven.

        The callables in the returned KernelSet MUST accept these keyword
        arguments and nothing else -- the base calls them uniformly, so each
        backend adapts its own convention here rather than the base learning
        both:

            dispatch(input, indices, weights, scales, dest_map, num_tokens)
            combine (input, dest_map, total_recv, num_tokens)

        Everything else a kernel needs (the window handle, counters, barriers,
        rank, stream, output buffers) is backend-internal state the closure
        captures. Compilation happens HERE and only here: `_pick` must never be
        able to trigger one, or a capture would fork a compiler mid-graph.
        """
        raise NotImplementedError

    def _unsupported(self, cfg) -> tuple[str, ...]:
        """Reasons this backend cannot serve `cfg`. Empty = it can."""
        return ()

    @classmethod
    def _quant_formats(cls, arch: str) -> tuple[str, ...]:
        """Explicit quant types this backend's intranode combine serves on `arch`."""
        return ()

    @classmethod
    def _quant_refusal(cls, cfg, arch: str) -> tuple[str, ...]:
        """Why `cfg.quant_type` is refused on `arch`; empty if it is served."""
        formats = cls._quant_formats(arch)
        if cfg.quant_type == "none" or cfg.quant_type in formats:
            return ()
        return (
            f"quant_type={cfg.quant_type!r} on {arch or 'this GPU'} (the "
            f"{cls.backend_name} backend serves {', '.join(formats) or 'none'})",
        )

    def _set_segment_stride(self, stride, num_tokens, peak=None):
        """Record this round's segment stride (None or 0 = compact) and the
        max_num_inp_token_across_ranks it was given (`peak`, None if not). Only
        the hip backend's AsyncLL has the segmented layout."""
        if stride:
            raise NotImplementedError(
                f"the {self.backend_name} backend has no segmented dispatch"
            )

    def _peak_picks_paths_only(self):
        """Whether max_num_inp_token_across_ranks only picks code paths here, so a
        value below this rank's token count is safe (v2_sdma)."""
        return False

    def _check_replay_handle(self, routing):
        """Refuse, before the launch, a handle this op cannot replay; only on what
        every rank shares, as a rank that alone raises leaves its peers waiting."""

    def _tag_routing_handle(self, handle):
        """Mark a handle dispatch(return_routing=True) returns, for
        _check_replay_handle."""

    # A refusal only this rank sees: the launch still runs so no peer waits, then
    # the call raises with the op state moved on as for a good call.
    _error_after_launch = None

    def _raise_after_launch(self):
        msg, self._error_after_launch = self._error_after_launch, None
        if msg:
            raise ValueError(msg)

    def hint_mismatches(self):
        """v2_sdma: rounds in which a source's round hint differed from this
        rank's (see the hip backend). 0 on every other op."""
        return 0

    # The segmented layout's introspection (see async_ll_recv_layout). Backends
    # without it report nothing.
    def segment_error_counts(self):
        return (0, 0)

    def segment_error_flags(self, clear=False):
        return 0

    def segment_counts(self):
        return None

    def _region(self, name):
        """Arena region a shared view should read.

        Identity by default -- one layout, one set of names. A backend that
        serves more than one layout (the HIP one does: intranode and internode
        arenas hold the same things under different names) overrides this so the
        views stay a single contract instead of branching at every call site.
        """
        return name

    # -- shared: capability gate -------------------------------------------

    def _gate_subject(self) -> str:
        """What refuses a config in _gate's message: the backend, or a kernel
        family whose limits are its own."""
        return f"{self.backend_name} backend"

    def _gate(self, kernels: KernelSet) -> None:
        if kernels.unsupported:
            raise ValueError(
                f"{self._gate_subject()} cannot serve this config:\n  "
                + "\n  ".join(kernels.unsupported)
            )

    @property
    def capabilities(self) -> frozenset[str]:
        k = self._kernels
        derived = {"local_expert_count"} if k.local_expert_count else set()
        if k.convert_dispatch and k.convert_combine:
            derived.add("std_moe")
        return k.capabilities | derived

    def scale_stride_bytes(self) -> int:
        """Bytes between consecutive out_scales rows, 0 when off.

        A backend may lay them down wider than the row it was handed (the HIP one
        pads to 128 B). On the base so a consumer never branches on the backend;
        the default is the row unchanged, which is right for one that does not pad.
        """
        return self._scale_row_bytes()

    def _scale_row_bytes(self) -> int:
        """The caller's row in bytes, dword-rounded. 0 when the transport is off."""
        n = self.cfg.scale_dim * self.cfg.scale_type_size
        return ((n + 3) // 4) * 4 if n else 0

    # -- shared: variant selection -----------------------------------------

    def _pick(self, num_tokens, snapshot=False, max_tokens=None):
        """((disp_block, disp_warp), (comb_block, comb_warp)) for a runtime token
        count via the per-token schedule; falls back to the single-shot specs
        otherwise. Clamped to variants that were actually built, so the hot path
        can never trigger a compile."""
        schedule = self.cfg.schedule
        disp_spec = comb_spec = None
        if schedule:
            for bucket in schedule:
                max_tok = bucket[0]
                if max_tok is None or num_tokens <= max_tok:
                    disp_spec, comb_spec = (bucket[1], bucket[2]), (
                        bucket[3],
                        bucket[4],
                    )
                    break
            if disp_spec is None:
                last = schedule[-1]
                disp_spec, comb_spec = (last[1], last[2]), (last[3], last[4])
        else:
            disp_spec, comb_spec = self._dispatch_specs[0], self._combine_specs[0]
        if disp_spec not in self._kernels.dispatch:
            disp_spec = self._dispatch_specs[-1]
        if comb_spec not in self._kernels.combine:
            comb_spec = self._combine_specs[-1]
        return disp_spec, comb_spec

    _warned_no_peak = False

    def _peak_limit(self, snapshot):
        return None

    def _check_no_peak(self, snapshot):
        limit = self._peak_limit(snapshot)
        if limit is None:
            return
        if self.cfg.low_latency:
            raise ValueError(
                "low_latency=True needs max_num_inp_token_across_ranks on this op: "
                f"its low-latency kernels serve calls of at most {limit} tokens per "
                "rank, and every rank must take the same kernels in a call. Pass the "
                "largest token count across ranks."
            )
        if self.cfg.rank == 0 and not self._warned_no_peak:
            self._warned_no_peak = True
            logger.warning(
                "dispatch() without max_num_inp_token_across_ranks runs this op's "
                "regular kernels. Pass the largest token count across ranks to run "
                "calls of at most %d tokens per rank on its low-latency kernels, or "
                "set low_latency=False to keep the regular ones.",
                limit,
            )

    def _routing_peak(self, routing, snapshot):
        peak = getattr(routing, "max_num_inp_token_across_ranks", _UNKNOWN_PEAK)
        if peak is not _UNKNOWN_PEAK:
            return peak
        if self._peak_limit(snapshot) is not None:
            raise ValueError(
                "this routing handle does not carry the "
                "max_num_inp_token_across_ranks its dispatch was given, and this op "
                "picks the combine kernels from it. Pass it to "
                "EpDispatchRoutingHandle.from_tensors (None if the dispatch was given "
                "none)."
            )
        return None

    def _warn_unused_low_latency(self):
        if self.cfg.low_latency and self.cfg.rank == 0:
            logger.warning(
                "low_latency=True has no effect on this op: the %s backend has no "
                "low-latency kernels for this shape, dtype and device.",
                self.backend_name,
            )

    @staticmethod
    def _specs_from(cfg):
        """The (block, warp) variants to build, de-duplicated from the schedule."""
        # A plain scatter keeps one combine geometry; the gather's buckets are not
        # tuned for it. A quantized one takes the buckets lookup(quant=True) gave.
        if cfg.schedule and (not cfg.is_scatter or cfg.quant_type != "none"):
            disp = sorted({(db, dw) for (_, db, dw, _, _) in cfg.schedule})
            comb = sorted({(cb, cw) for (_, _, _, cb, cw) in cfg.schedule})
        elif cfg.schedule:
            disp = sorted({(db, dw) for (_, db, dw, _, _) in cfg.schedule})
            comb = [(cfg.combine_block_num, cfg.combine_warp_num_per_block)]
        else:
            disp = [(cfg.dispatch_block_num, cfg.warp_num_per_block)]
            comb = [(cfg.combine_block_num, cfg.combine_warp_num_per_block)]
        return disp, comb

    # -- shared: lifecycle --------------------------------------------------

    def close(self):
        """Free this op's symmetric arena window. Call (or use as a context
        manager) when the op is discarded but its Communicator lives on."""
        if getattr(self, "_closed", False):
            return
        self._closed = True
        # HIP's free calls do not wait for kernels that are still queued.
        torch.cuda.synchronize(self.dev)
        self._close_backend()
        # After the plans: their kernels add to the statistics block.
        self._traffic_stats = None
        self.arena.close()

    # -- shared: traffic statistics -----------------------------------------

    def _make_traffic_stats(self, cfg, comm, kernel, folds_weights=False):
        """The counter block this op's kernels add to; None when metrics are off.
        `folds_weights`: every combine of this backend moves the expert weights."""
        self._traffic_stats, self._stats_samples = None, 0
        from mori import cpp as mori_cpp

        if not mori_cpp.metrics_enabled():
            return None
        raw = getattr(comm, "_raw", None)
        peers = raw.pe_identities() if hasattr(raw, "pe_identities") else []
        topk = cfg.num_experts_per_token
        self._stats_samples = mori_cpp.metrics_ep_tokens()
        stats = mori_cpp.EpTrafficStats(
            rank=cfg.rank,
            world_size=cfg.world_size,
            gpu_per_node=cfg.gpu_per_node,
            impl=f"v2-{self.backend_name}",
            kernel=kernel,
            peers=peers,
            topk=topk,
            sampled_tokens=self._stats_samples,
        )
        if not stats.device_ptr:
            return None
        scale = cfg.scale_dim * cfg.scale_type_size
        # dispatch: the token, its expert ids, its weights, its source slot, its scales
        stats.set_bytes_per_token(0, cfg.token_nbytes + topk * 4 + topk * 4 + 4 + scale)
        self._traffic_stats = stats
        self._stats_folds_weights = None
        self._note_combine_weights(folds_weights)
        return stats

    def _note_combine_weights(self, folds):
        """Tells the statistics whether the combine being launched moves the weights."""
        if self._traffic_stats is None or folds == self._stats_folds_weights:
            return
        self._stats_folds_weights = folds
        self._traffic_stats.set_bytes_per_token(1, self.cfg.combine_moved_nbytes(folds))

    def call_records(self, since=0):
        """The latest finished dispatch and combine calls, oldest first, as a dict of numpy
        columns; ``None`` unless this op counts. ``since``: only calls after this ``seq``.

        A row a call: ``seq``, ``op`` (0 dispatch, 1 combine), ``layer`` (what ``layer_id``
        said), ``tokens``, ``start_us``, ``us``, ``sent`` and ``recv`` (tokens by peer),
        ``arrive_us`` (when each peer's data was in, from the start), ``ready_us`` (when this
        rank's was out; NaN both where the kernels do not note them, across nodes for one) and, with MORI_METRICS_EP_TOKENS=n, ``experts``: the expert ids of n
        tokens of a dispatch. Reads host memory only, so it may be called at any time; a call is
        there once the next one has started."""
        stats = getattr(self, "_traffic_stats", None)
        if stats is None:
            return None
        cfg = self.cfg
        return _call_record.columns(
            stats.records(since),
            cfg.world_size,
            cfg.num_experts_per_token,
            self._stats_samples,
            stats.ticks_per_second,
        )

    def _warn_unknown_call(self):
        if self._traffic_stats is not None and not self._unknown_call_warned:
            self._unknown_call_warned = True
            logger.warning(
                "traffic metrics: a combine has a routing handle rebuilt without call=, so it "
                "is counted with the op's latest dispatch that was not a snapshot"
            )

    def get_traffic_stats(self):
        """Cumulative per-peer token counts (int64 tensors by peer rank), call counts
        and kernel seconds as a dict; ``None`` unless this op counts."""
        stats = getattr(self, "_traffic_stats", None)
        if stats is None:
            return None
        out = {}
        for key, value in stats.read().items():
            if isinstance(value, list):
                dtype = torch.float64 if key.endswith("seconds") else torch.int64
                out[key] = torch.tensor(value, dtype=dtype)
            else:
                out[key] = value if isinstance(value, float) else int(value)
        return out

    def _close_backend(self):
        """Release backend-owned handles BEFORE the arena goes away. The C++
        plans hold the cco window and their kernels dereference it, so the order
        is not cosmetic -- reversed, a late launch faults on freed device memory."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # -- shared: scratch the base's own methods use -------------------------

    @property
    def _empty_i32(self):
        """Inter-node placeholders in the routing handle. Owned here because the
        base's dispatch() is what puts them in the handle."""
        cache = getattr(self, "_empty_i32_cache", None)
        if cache is None:
            cache = self._empty_i32_cache = torch.empty(
                0, dtype=torch.int32, device=self.dev
            )
        return cache

    def _snapshot_recv_views(self, disp_spec):
        return None

    def _reverse_source(self, disp_spec):
        reverse = getattr(self, "_reverse_view", None)
        if reverse is None:
            reverse = from_gpu_ptr(
                self.arena.local_ptr(self._region("recv_to_src_token")),
                (self._recv_cap,),
                torch.int32,
            )
            self._reverse_view = reverse
        return reverse, None

    # -- shared: the local kernels ------------------------------------------

    def _alloc_local_buffers(self, cfg):
        """The local kernels' op-owned outputs: the count, and StdMoE's packed layout."""
        dev = self.dev
        epr = cfg.num_experts_per_rank
        self._local_expert_count_buf = torch.zeros(epr, dtype=torch.int32, device=dev)
        if not cfg.enable_std_moe:
            return
        bucket = cfg.world_size * cfg.max_num_inp_token_per_rank
        self._max_tok_per_expert = bucket
        self.packed_x = torch.zeros(
            epr * bucket * cfg.hidden_dim, dtype=cfg.dispatch_dtype, device=dev
        )
        self.packed_count = torch.zeros(epr, dtype=torch.int32, device=dev)
        self.packed_src = torch.zeros(epr * bucket, dtype=torch.int32, device=dev)
        self.slot_map = torch.full(
            (self._recv_cap * cfg.num_experts_per_token,),
            -1,
            dtype=torch.int64,
            device=dev,
        )
        self._packed_x_view = self.packed_x.view(epr, bucket, cfg.hidden_dim)

    def local_expert_count(self):
        """[num_experts_per_rank] int32: how many (row, k) of the last dispatch's
        recv_indices()[:total_recv] name each of this rank's experts. Other ranks',
        negative and out-of-range ids are skipped; a repeated id counts twice.

        Valid after a dispatch until the next one (call it before combine to stay
        backend independent). Returns one persistent buffer, rewritten by every
        call. No host sync and no allocation, so it can be graph-captured.
        """
        kern = self._kernels.local_expert_count
        if kern is None:
            raise NotImplementedError(
                f"the {self.backend_name} backend has no local_expert_count for this op"
            )
        out = self._local_expert_count_buf
        out.zero_()
        kern(total_recv=self.total_recv, out=out)
        return out

    def convert_dispatch_output(self):
        """StdMoE: pack the last dispatch's recv rows per local expert.

        Returns (packed_x [num_experts_per_rank, world_size * max_tokens, hidden],
        packed_count [num_experts_per_rank] int32, packed_src [num_experts_per_rank *
        world_size * max_tokens] int32 = src_rank * max_tokens + src_token). The
        expert GEMM writes over packed_x in place. Row order within a bucket is not
        deterministic. Persistent buffers, rewritten by every call.
        """
        kern = self._std_moe_kernel("convert_dispatch")
        self.packed_count.zero_()
        self.slot_map.fill_(-1)
        kern(total_recv=self.total_recv)
        return self._packed_x_view, self.packed_count, self.packed_src

    def convert_combine_input(self, routing):
        """StdMoE: weighted-reduce packed_x back into the combine input,
        combine_in_view()[r] = sum over the local k of w[r, k] * packed_x[row of
        (r, k)], with the forwarded weights. combine() then ignores its `input`."""
        kern = self._std_moe_kernel("convert_combine")
        kern(total_recv=routing.total_recv_token_num)

    def _std_moe_kernel(self, name):
        if not self.cfg.enable_std_moe:
            raise ValueError("op built without enable_std_moe")
        kern = getattr(self._kernels, name)
        if kern is None:
            raise NotImplementedError(
                f"the {self.backend_name} backend has no StdMoE for this op"
            )
        return kern

    # -- shared: the ops ---------------------------------------------------

    def dispatch(
        self,
        input,
        weights,
        scales,
        indices,
        *,
        routing=None,
        return_routing=False,
        snapshot=False,
        segment_stride=None,
        max_num_inp_token_across_ranks=None,
        layer_id=None,
    ):
        """mori-parity dispatch. input [n_tok,hidden], weights [n_tok,topk] f32,
        scales [n_tok,scale_dim] (or None), indices [n_tok,topk] i32. An id < 0
        or >= world_size * num_experts_per_rank drops its slot (-1 on padding
        rows): a row of only such ids reaches no rank and combines to zeros.

        routing=: replay a prior handle (reuse the cached dest-slot layout, skip
        atomic routing). return_routing=: also return the handle. Mutually
        exclusive. Returns (out, out_weights, out_scales, out_indices,
        total_recv[, routing]); out == arena disp_out, safe to read without
        .clone() because combine stages into a separate out_tok buffer.

        snapshot=: with return_routing=True, give the handle its own dest map
        (the kernel writes it directly, no copy) and its own copy of total_recv,
        so it outlives later return_routing dispatches on this op. Without it the
        handle is valid only until the next one; see EpDispatchRoutingHandle.
        Intranode gather combine without StdMoE only: the internode and scatter
        combines also read routing state the op keeps in the arena, and StdMoE's
        convert reads the op's slot map and forwarded weights.

        max_num_inp_token_across_ranks=: the largest input.shape[0] any rank
        passes to this call. It picks LL128 on a gfx125x op whose capacity is
        above the LL128 limit, and the family under internode "auto"; without
        it those ops run their regular kernels (with low_latency=True the
        gfx125x one raises). With v2_sdma it also picks the round's copy queues
        and combine (from max_num_inp_token_per_rank, with a warning, when not
        given), and may be below this rank's n. Pass the same value on every rank:
        only n <= value <= capacity is checked (value <= capacity on v2_sdma), and
        ranks that pass different values, or pass it on some ranks only, can pick
        different kernels and hang. The returned handle keeps it for combine.

        out_scales is [max_recv, scale_dim_i32] on both backends but is not always
        CONTIGUOUS -- a backend may lay the rows down wider and return a strided
        view. Read by pointer, stride by scale_stride_bytes(), not by this shape.

        total_recv is a DEVICE tensor. Reading it on the host is a full sync that
        costs more than the kernel and makes the op uncapturable, so neither
        backend does it.

        segment_stride=S runs a segmented round on an op built with
        async_ll_recv_layout="segmented"; the returned views then have
        world_size * S rows and total_recv reads world_size * S. See
        EpDispatchCombineConfig.async_ll_recv_layout for the contract.

        layer_id: a number for this dispatch and its combine in call_records(); a replay
        without one takes that of its handle.
        """
        with self._asyncll_call("dispatch"):
            return self._dispatch_impl(
                input,
                weights,
                scales,
                indices,
                routing=routing,
                return_routing=return_routing,
                kernels=self._kernels.dispatch,
                snapshot=snapshot,
                segment_stride=segment_stride,
                max_num_inp_token_across_ranks=max_num_inp_token_across_ranks,
                layer_id=layer_id,
            )

    def _dispatch_impl(
        self,
        input,
        weights,
        scales,
        indices,
        *,
        routing,
        return_routing,
        kernels,
        snapshot=False,
        segment_stride=None,
        max_num_inp_token_across_ranks=None,
        layer_id=None,
    ):
        """The body of dispatch(), parameterised by which kernel table runs.

        dispatch() passes the whole-phase table; dispatch_send() passes the send
        half. Everything else -- the capacity check, the replay choice, the views
        returned -- is identical, which is why this is one function and not two
        that drift.
        """
        if routing is not None and return_routing:
            raise ValueError(
                "pass either routing= (replay) or return_routing=True, not both"
            )
        if snapshot and not return_routing:
            raise ValueError(
                "snapshot=True applies to the handle return_routing=True returns"
            )
        if snapshot and (
            self.cfg.is_internode or self.cfg.is_scatter or self.cfg.enable_std_moe
        ):
            raise ValueError(
                "snapshot=True is intranode gather without StdMoE only: the internode "
                "and scatter combines and StdMoE's convert also read state the op "
                "keeps in the arena"
            )
        # AsyncLL's combine reads dispReceiverIdxMap, which every dispatch's
        # RecvCopy rewrites, so a handle cannot outlive the next dispatch however
        # its dest map is held. The pattern snapshot exists for -- dispatch A,
        # dispatch B, then combine A -- is also exactly what AsyncLL's call-order
        # check refuses, because its signal slots pair each dispatch with the
        # combine that follows it.
        if snapshot and (self.cfg.async_ll or self._kernels.paired_rounds):
            raise ValueError(
                "snapshot=True does not apply to async_ll or v2_sdma: they pair "
                "every dispatch with the next combine (their "
                "recv counts and slot map are per round), so a routing handle is "
                "only ever used by that combine"
            )
        if self.cfg.enable_std_moe and weights is None:
            raise ValueError(
                "enable_std_moe: dispatch needs weights, convert_combine_input folds "
                "the forwarded ones"
            )
        n = input.shape[0]
        cap = self.cfg.max_num_inp_token_per_rank
        if n > cap:
            raise ValueError(f"{n} tokens exceeds max_num_inp_token_per_rank={cap}")
        # Replay reads n * topk entries of the handle's dest map, and only the handle's
        # own tokens were written.
        if routing is not None:
            if not getattr(routing, "count_known", True):
                raise ValueError(
                    "routing replay needs the handle's token count: rebuild it with "
                    "EpDispatchRoutingHandle.from_tensors(..., cur_rank_num_token=n)"
                )
            ct = routing.cur_rank_num_token
            if n != ct:
                raise ValueError(
                    f"routing replay needs the handle's {ct} tokens, got {n}"
                )
        peak = max_num_inp_token_across_ranks
        # When the peak only picks code paths, check just peak <= cap (n differs by
        # rank, and a rank that alone raises leaves its peers waiting).
        low = 0 if self._peak_picks_paths_only() else n
        if peak is not None and not low <= peak <= cap:
            raise ValueError(
                f"max_num_inp_token_across_ranks={peak} must be at least this "
                f"rank's {n} tokens and at most max_num_inp_token_per_rank={cap}"
            )
        if peak is None:
            self._check_no_peak(snapshot)
        if routing is not None:
            self._check_replay_handle(routing)
        disp_spec, _ = self._pick(n, snapshot, peak)

        recv_views = None
        if routing is not None:
            if getattr(self, "_sim_rt", False):
                raise NotImplementedError(
                    "MORI_EP_SIM_ENABLE does not simulate routing replay"
                )
            table = self._kernels.dispatch_replay
            if table is None:
                raise NotImplementedError(
                    f"the {self.backend_name} backend has no routing replay"
                )
            kern, dest_map = table[disp_spec], routing.disp_dest_tok_id_map
        else:
            kern = kernels[disp_spec]
            if snapshot:
                # No fill: dispatch writes every (tok, k) entry below n, and
                # nothing reads past n.
                dest_map = torch.empty_like(self.routing_dest_map)
                recv_views = self._snapshot_recv_views(disp_spec)
            elif return_routing:
                dest_map = self.routing_dest_map
            else:
                dest_map = self.token_dest_map

        # Last check before the launch, so a refused stride leaves no state behind.
        self._set_segment_stride(segment_stride, n, peak)
        # For the launch's record: its layer, and which of the open dispatches it is, so that a
        # combine is matched with its own. 0: the op's buffers.
        layer, opened = getattr(routing, "call", None) or (0, 0)
        if snapshot:
            opened = self._call_open = self._call_open % 127 + 1
        self._call = (layer if layer_id is None else int(layer_id), opened)
        kern(
            input=input,
            indices=indices,
            weights=weights,
            scales=scales,
            dest_map=dest_map,
            num_tokens=n,
        )
        recv_maps = None if recv_views is None else tuple(v.clone() for v in recv_views)
        # What dispatch_recv() needs to launch the other half -- recorded only
        # when this WAS the send half. Recording it for a plain dispatch() was not
        # harmless bookkeeping: it kept the previous round's input activations
        # alive until the next call, for every kernel family. dispatch_recv()
        # drops the references again once it has launched.
        if kernels is not self._kernels.dispatch:
            self._async_pending_dispatch_tokens = n
            self._async_pending_dispatch_input = input
            # With direct sources the copy engines read the scale rows in place too,
            # until dispatch_recv drains them: keep the caller's tensor from being reused.
            self._async_pending_dispatch_scales = scales
            self._async_pending_dispatch_map = dest_map

        count = self.total_recv.clone() if snapshot else self.total_recv
        if snapshot and self._snapshot_zeroes_count:
            self.total_recv.zero_()
        base = (
            self.recv_tokens(),
            self.recv_weights(),
            self.recv_scales(),
            self.recv_indices(),
            count,
        )
        if not return_routing:
            return base

        reverse, encode = self._reverse_source(disp_spec)
        own = recv_maps is not None and encode is None
        handle = EpDispatchRoutingHandle(
            disp_dest_tok_id_map=dest_map,
            inter_node_disp_dest_tok_id_map=self._empty_i32,
            inter_node_disp_send_map=self._empty_i32,
            total_recv_token_num=count,
            disp_tok_id_to_src_tok_id_local=recv_maps[0] if own else None,
            cur_rank_num_token=n,
            reverse_src_view=reverse if recv_maps is None else recv_maps[0],
            reverse_encode=encode,
            recv_maps=recv_maps,
            max_num_inp_token_across_ranks=peak,
        )
        handle.call = self._call
        self._tag_routing_handle(handle)
        return base + (handle,)

    def pair_combine_rows(self, pair_size: int) -> int:
        """The most rows a pair combine takes (see combine), or 0 if this op has none.
        It then needs a dispatch whose max_num_inp_token_across_ranks is at most this.
        """
        return 0

    def combine(
        self,
        input,
        weights=None,
        indices=None,
        *,
        routing,
        pair_size=0,
        pair_indices=None,
    ):
        """mori-parity combine. input [<=max_recv,hidden] post-expert tokens.
        indices are accepted for API parity but unused; routing carries the mapping.

        `weights` is a REQUEST, not an input: passing it asks for the weight fold,
        whose values come from the forwarded out_wts, not from this argument, so
        they must be this routing's (see EpDispatchRoutingHandle). The fold is for
        training backward (mori a668e25e) and costs more than the whole token
        payload on gfx1250, so inference passes None -- as v1 does, gating on the
        same null pointer.

        `pair_size` > 1 is a pair combine: ranks [r - r % pair_size, +pair_size) hold the
        same rows and each dispatched its slice of them, split in rank order as divmod
        does. Every one of them gets all the rows back, so the group needs no gather after
        combine. `pair_indices` [rows,topk] are the expert ids of the whole rows and must
        be equal on the whole group; pair_size must be equal on every rank of the op.
        See pair_combine_rows for when it runs.

        Returns (out [ct,hidden], out_weights [ct,topk] or None); a pair combine returns
        [rows,hidden] and no weights."""
        self._asyncll_check_weight_fold(weights)
        with self._asyncll_call("combine"):
            out = self._combine_impl(
                input,
                weights,
                indices,
                routing=routing,
                kernels=self._kernels.combine,
                pair_size=pair_size,
                pair_indices=pair_indices,
            )
        self._raise_after_launch()
        return out

    def _check_pair(self, pair_size, pair_indices, peak, ct, weights):
        """Checks a pair combine's arguments and returns the group's row count."""
        limit = self.pair_combine_rows(pair_size)
        topk = self.cfg.num_experts_per_token
        if limit == 0 or peak is None or peak > limit:
            raise ValueError(
                f"a pair combine of {pair_size} ranks takes up to {limit} rows on this op, and "
                f"its dispatch needs max_num_inp_token_across_ranks within that; got {peak}"
            )
        if weights is not None:
            raise ValueError("a pair combine folds no weights")
        if (
            pair_indices is None
            or pair_indices.dtype != torch.int32
            or pair_indices.dim() != 2
            or pair_indices.shape[1] != topk
            or not pair_indices.is_contiguous()
        ):
            raise ValueError(
                f"pair_indices must be contiguous int32 [rows, {topk}] expert ids"
            )
        rows = pair_indices.shape[0]
        base, extra = divmod(rows, pair_size)
        if rows > limit or ct != base + int(self.cfg.rank % pair_size < extra):
            raise ValueError(
                f"rank {self.cfg.rank} dispatched {ct} rows, not its slice of the group's "
                f"{rows} (at most {limit})"
            )
        return rows

    def _combine_impl(
        self,
        input,
        weights,
        indices,
        *,
        routing,
        kernels,
        pair_size=0,
        pair_indices=None,
    ):
        """The body of combine(), parameterised by which kernel table runs. See
        _dispatch_impl."""
        ct = routing.cur_rank_num_token
        snapshot = routing.total_recv_token_num is not self.total_recv
        peak = self._routing_peak(routing, snapshot)
        _, comb_spec = self._pick(ct, snapshot, peak)
        dest_map = routing.disp_dest_tok_id_map
        if pair_size > 1:
            ct = self._check_pair(pair_size, pair_indices, peak, ct, weights)
            dest_map = pair_indices

        if self.cfg.enable_std_moe:
            # convert_combine_input already wrote the combine input to out_tok; a
            # kernel that stages `input` itself must be pointed at it.
            if self._kernels.stages_in_kernel:
                input = self.combine_in_view()
        elif not self._kernels.stages_in_kernel:
            out_tok_ptr = self.arena.local_ptr(self._region("out_tok"))
            if input.data_ptr() != out_tok_ptr:
                dst = self.combine_in_view().view(-1)[: input.numel()]
                dst.copy_(input.reshape(-1))
        # No combine_barrier.zero_(): the cross-device barrier clears it itself.
        # No combine_out.zero_(): the kernel reduce-then-stores every token in
        # [0, ct), so the prior contents of the returned slice never leak.

        self._call = getattr(routing, "call", None) or (0, 0)
        if self._call_open and routing is not None and routing.call is None:
            self._warn_unknown_call()
        want_weights = weights is not None
        maps = getattr(routing, "recv_maps", None)
        own = {} if maps is None else dict(recv_to_src=maps[0], recv_idx=maps[1])
        if pair_size > 1:
            own["pair_size"] = pair_size
        kernels[comb_spec](
            input=input,
            dest_map=dest_map,
            total_recv=routing.total_recv_token_num,
            num_tokens=ct,
            want_weights=want_weights,
            **own,
        )
        # Same rule as dispatch: only the send half leaves anything for later.
        if kernels is not self._kernels.combine:
            self._async_pending_combine = (
                input,
                routing.disp_dest_tok_id_map,
                ct,
                want_weights,
            )

        cdt = self.cfg.combine_dtype
        hidden = self.cfg.hidden_dim
        topk = self.cfg.num_experts_per_token
        cols = (
            hidden // 2 if cdt == torch.float4_e2m1fn_x2 else hidden
        )  # fp4 packs 2/elem
        out = self.combine_out[: ct * cols].view(cdt).view(ct, cols)
        # None rather than a stale buffer when the fold was not asked for: the
        # kernel leaves combine_out_weights untouched, so returning it would hand
        # back the previous call's values.
        outw = (
            self.combine_out_weights[: ct * topk].view(ct, topk)
            if want_weights
            else None
        )
        return out, outw

    # -- the AsyncLL seam ------------------------------------------------
    #
    # dispatch() and combine() above run a whole phase in one call. On the
    # AsyncLL family each splits in two, and the point of the split is what the
    # caller does in between:
    #
    #     out, ..., routing = op.dispatch_send(x, w, s, idx, return_routing=True)
    #     ...                       # anything; the SDMA copies drain under it
    #     op.dispatch_recv()        # now the tokens are in `out`
    #
    # The send half returns the same tuple dispatch() does, but the output buffers
    # are NOT populated until the matching recv call has run. Reading them in the
    # seam reads stale data: the previous round's on a compact round, and on a
    # segmented round (async_ll_recv_layout) or with MORI_ASYNCLL_COMPACT_RESERVE
    # bytes the engines are still writing, since those views are where they land.

    # The AsyncLL protocol's call order, as a state machine. What each call is
    # allowed to see, and what it leaves behind:
    #
    #   idle --dispatch_send--> sent --dispatch_recv--> dispatched
    #   dispatched --combine_send--> combining --combine_recv--> idle
    #
    # with dispatch() and combine() taking both steps of their half at once.
    #
    # This is not API tidiness; the protocol's signal slots carry the coupling
    # and an unpaired call leaves state the NEXT call misreads:
    #
    #   * dispatch twice, no combine between: the recv counts are cleared only by
    #     combine's send leg, so the second RecvTransfer finds the previous
    #     round's non-zero count and its "0 means not arrived" wait passes at
    #     once -- it then reads a payload that may still be in flight. Observed
    #     on 8xMI308X and 8xMI355X, both transports, as wrong received counts
    #     (560 against 548) and wrong combine output, in 1-2 of 6 attempts.
    #   * dispatch_send twice: the slot counter keeps climbing past
    #     MaxNumTokensToSendPerRank unchecked and writes into the next PE's slice.
    #   * combine twice: the count is already 0, so the biased read underflows.
    #     The kernels now skip instead of faulting, but the round is still wrong.
    #   * cross-node combine twice: the epoch is an add of 1 per combine while
    #     crossDeviceBarrierFlag moves once per dispatch, so one unpaired call
    #     shifts them permanently and the wait never matches again -- a hang that
    #     only reset() clears.
    #
    # Hence an error at the call rather than a diagnosis three kernels later. It
    # is host-side bookkeeping on a path that already launches nine kernels, and
    # it is only armed for async_ll: no other family couples its calls this way.
    _ASYNCLL_ORDER = {
        "dispatch": ("idle", "dispatched"),
        "dispatch_send": ("idle", "sent"),
        "dispatch_recv": ("sent", "dispatched"),
        "combine": ("dispatched", "idle"),
        "combine_send": ("dispatched", "combining"),
        "combine_recv": ("combining", "idle"),
    }
    _asyncll_state = "idle"

    def _asyncll_check_weight_fold(self, weights):
        """Refuse an AsyncLL combine weight fold at the CALL, not three layers in.

        The backend raises this too, but from inside the kernel wrapper -- after
        _combine_impl has already staged `input` into the out_tok region, and
        after the call-order check below has advanced the state. Both are wrong
        places to find out: a caller that catches the error is left with a
        half-written staging buffer and a state machine that has moved on.
        """
        if weights is not None and getattr(self.cfg, "async_ll", False):
            raise NotImplementedError(
                "AsyncLL combine does not produce output weights: its combine "
                "payload carries no per-token metadata (v1's AsyncLL is the "
                "same). Call combine() with weights=None, or use a non-AsyncLL "
                "kernel family if you need the fold."
            )

    @contextlib.contextmanager
    def _asyncll_call(self, call):
        """Refuse `call` if it is out of order; advance only once it has run.

        Advancing at the top -- before the body -- meant a call that then failed
        its own argument checks (too many tokens, snapshot=True on async_ll,
        routing= together with return_routing=) left the state moved on for a
        launch that never happened, and the caller's next, correct call was
        refused as out of order. So the check is up front and the advance is on
        the way out: an exception from the body leaves the state where it was.
        No-op unless async_ll or the backend pairs rounds (KernelSet.paired_rounds).
        """
        kernels = getattr(self, "_kernels", None)
        paired = getattr(kernels, "paired_rounds", False)
        if not (getattr(self.cfg, "async_ll", False) or paired):
            yield
            return
        if call not in ("dispatch", "combine") and getattr(kernels, call, None) is None:
            self._async_half(call)  # raises: this op has no split calls
        want, nxt = self._ASYNCLL_ORDER[call]
        if self._asyncll_state != want:
            family = "AsyncLL" if self.cfg.async_ll else "this op"
            raise RuntimeError(
                f"{call}() is not valid here: {family} is {self._asyncll_state!r} "
                f"and this call needs {want!r}. The order is dispatch_send -> "
                "dispatch_recv -> combine_send -> combine_recv (dispatch() and "
                "combine() take both steps of their half). An unpaired call "
                "leaves the recv counts and the combine epoch out of step, which "
                "shows up as wrong data or a hang in a LATER round, not here. "
                "Call reset() if you need to start over."
            )
        yield
        self._asyncll_state = nxt

    def _async_half(self, which):
        table = getattr(self._kernels, which)
        if table is None:
            if getattr(self.cfg, "v2_sdma", False):
                raise NotImplementedError(
                    f"{which}() is refused with v2_sdma: each phase is one launch "
                    "there; call dispatch() and combine()"
                )
            raise NotImplementedError(
                f"the {self.backend_name} backend has no {which}: it runs send and "
                "recv in one launch. Build the op with async_ll=True (hip backend) "
                "to get the split."
            )
        return table

    def dispatch_send(
        self,
        input,
        weights,
        scales,
        indices,
        *,
        routing=None,
        return_routing=False,
        segment_stride=None,
    ):
        """Enqueue the send half of a dispatch and return immediately.

        Same arguments and same return as :meth:`dispatch`. The returned views are
        only valid after :meth:`dispatch_recv`. With direct sources (MORI_ASYNCLL_DIRECT;
        on by default on gfx950 without a quant_type, in either layout) the copy
        engines read ``input`` and ``scales`` until then, so do not write either in
        between.
        """
        with self._asyncll_call("dispatch_send"):
            return self._dispatch_impl(
                input,
                weights,
                scales,
                indices,
                routing=routing,
                return_routing=return_routing,
                kernels=self._async_half("dispatch_send"),
                segment_stride=segment_stride,
            )

    def dispatch_recv(self):
        """Run the recv half of the dispatch the last :meth:`dispatch_send` began."""
        with self._asyncll_call("dispatch_recv"):
            n = self._async_pending_dispatch_tokens
            if n is None:
                raise RuntimeError("dispatch_recv without a preceding dispatch_send")
            self._async_pending_dispatch_tokens = None
            spec, _ = self._pick(n)
            self._async_half("dispatch_recv")[spec](
                input=self._async_pending_dispatch_input,
                dest_map=self._async_pending_dispatch_map,
                num_tokens=n,
            )
            # Launched, so nothing reads these again; holding them would keep the
            # caller's input alive until the next round. combine_recv already drops
            # its whole tuple the same way.
            self._async_pending_dispatch_input = None
            self._async_pending_dispatch_scales = None
            self._async_pending_dispatch_map = None

    def combine_send(self, input, weights=None, indices=None, *, routing):
        """Enqueue the send half of a combine and return immediately.

        With direct sources the copy engines read ``input`` until
        :meth:`combine_recv`, so do not write it in between."""
        self._asyncll_check_weight_fold(weights)
        with self._asyncll_call("combine_send"):
            return self._combine_impl(
                input,
                weights,
                indices,
                routing=routing,
                kernels=self._async_half("combine_send"),
            )

    def combine_recv(self):
        """Run the recv half of the combine the last :meth:`combine_send` began."""
        with self._asyncll_call("combine_recv"):
            state = self._async_pending_combine
            if state is None:
                raise RuntimeError("combine_recv without a preceding combine_send")
            self._async_pending_combine = None
            inp, dest_map, ct, want_weights = state
            _, spec = self._pick(ct)
            self._async_half("combine_recv")[spec](
                input=inp,
                dest_map=dest_map,
                total_recv=None,
                num_tokens=ct,
                want_weights=want_weights,
            )

    def reset(self):
        """Zero the arena staging + per-rank counters (mori LaunchReset). The
        kernels self-reset their counters already; this forces a clean slate.

        Collective, like every other call here: cross_device_flag is the local
        half of the cross-device barrier and arena.zero() has just wiped the peer
        half, so one rank resetting alone would leave the two disagreeing."""
        # This is the one way out of a half-finished exchange, and it is what the
        # call-order error tells a caller to use: the counts and the epoch it
        # zeroes below are exactly the state that order was protecting.
        self._asyncll_state = "idle"
        self.arena.zero()
        self.token_dest_map.fill_(-1)
        self.routing_dest_map.fill_(self._null_flat)
        if self.dest_pe_counter is not None:  # None on a v2 / v2_ll op
            self.dest_pe_counter.zero_()
        self.dispatch_barrier.zero_()
        self.combine_barrier.zero_()
        self.total_recv.zero_()
        # The two backends seed this differently -- intranode starts the epoch at
        # 1, internode at 0 (see the two constructors in hip_backend) -- so a
        # single literal here silently desynchronises one of them from its peers.
        self.cross_device_flag.fill_(0 if self.cfg.is_internode else 1)
        # The docstring above says the kernels self-reset their counters. That is
        # true of dest_pe_counter and the two grid barriers, and NOT of the
        # internode chunk-slot allocator: only EpCombineAll clears
        # blockFlagCounter, so a reset taken between a dispatch and its combine
        # would leave it advanced and the next dispatch would address slots past
        # its node's slice of the send buffer.
        for name in ("block_flag_counter", "inter_blocks_barrier"):
            counter = getattr(self, name, None)
            if counter is not None:
                counter.zero_()
        # A peer's next call writes into the state zeroed above, so, as when the op
        # is built, every rank finishes its zeroes before any rank goes on.
        torch.cuda.synchronize()
        comm = getattr(self, "comm", None)
        if comm is not None:
            comm.barrier()

    def __repr__(self):
        return (
            f"{type(self).__name__}(backend={self.backend_name}, "
            f"rank={self.cfg.rank}/{self.cfg.world_size}, "
            f"hidden={self.cfg.hidden_dim}, topk={self.cfg.num_experts_per_token})"
        )
